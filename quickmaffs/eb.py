"""QuickMAFFS v1.2 robust empirical-Bayes & TREAT entry points (C99-dispatched).

This module hosts the native-dispatched wrappers owned by the Lane 1 C99 port:

- ``fit_f_dist_robustly``: Phipson-Smyth (2016) robust empirical-Bayes
  scaled-F variance moderation.  The winsorised log-F moment fit dispatches to
  the pure-C99 OpenMP kernel ``qm_fit_f_dist_robustly_c``
  (``native/quickmaffs_robust_eb.c``) by default, falling back to the pure-NumPy
  reference (``huber_nb.phipson_smyth_eb_parameters``) when
  ``native/libquickmaffs_robust_eb.so`` is absent.  An optional abundance
  ``covariate`` adds a limma-style LOWESS trend on the bias-corrected
  log-variances; the trend itself stays in NumPy while the EB fit on the
  detrended ratios still dispatches to the C99 kernel.

- ``mccarthy_smyth_treat_p``: McCarthy-Smyth (2009) composite-null TREAT
  p-values.  The exact ``gamma_scale == 0`` Student-t path dispatches to
  ``qm_mccarthy_smyth_treat_p_c`` / ``qm_mccarthy_smyth_treat_p_batch_c``;
  the analytical Gaussian scale-uncertainty convolution (``gamma_scale > 0``)
  delegates to the reference implementation in ``continuous.py``.

Parity note: the C99 kernel reproduces the CPython reference bit-for-bit
except for numpy's vectorised ``exp``/``log``/``expm1``, which on AVX-512
hosts dispatch to bundled Intel SVML routines that differ from libm by at most
1 ulp on a small fraction of inputs (numpy 2.5 dispatches float64 exp/log to
SVML; CPython's ``math.lgamma`` is likewise a custom Lanczos implementation,
which the C99 kernel reproduces exactly).  Accumulated parity vs the Python
reference is typically < 1e-14 relative; rare ill-conditioned branches of the
reference algorithm (heterogeneous-df tail-quantile inversion) can amplify
1-ulp input noise, which the test suite documents explicitly.

Zero SciPy imports anywhere in this module.
"""
from __future__ import annotations

import math

import numpy as np

from ._native_robust_eb import (
    fit_f_dist_robustly_native,
    mccarthy_smyth_treat_p_native,
    mccarthy_smyth_treat_p_scalar_native,
)

__all__ = ["fit_f_dist_robustly", "mccarthy_smyth_treat_p"]


def _moderated_s2_post(s2: np.ndarray, df: np.ndarray, d0_eff: np.ndarray,
                       s02, valid: np.ndarray) -> np.ndarray:
    """Moderated posterior variance ``(d0_eff*s02 + df*s2) / (d0_eff + df)``.

    ``d0_eff == inf`` (chi-squared branch) moderates fully to the prior scale
    ``s02``; invalid entries (non-finite ``s2``/``df`` or ``df <= 1e-6``) give
    NaN, mirroring the kernel's input filter.
    """
    s2 = np.asarray(s2, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)
    d0_eff = np.asarray(d0_eff, dtype=np.float64)
    s02_arr = np.asarray(s02, dtype=np.float64)
    out = np.full(s2.shape, np.nan, dtype=np.float64)
    if s02_arr.ndim == 0:
        s02_b = np.full(s2.shape, float(s02_arr), dtype=np.float64)
    else:
        s02_b = np.broadcast_to(s02_arr, s2.shape)
    fin = valid & np.isfinite(d0_eff)
    infm = valid & np.isinf(d0_eff)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        denom = d0_eff[fin] + df[fin]
        out[fin] = (d0_eff[fin] * s02_b[fin] + df[fin] * s2[fin]) / denom
    out[infm] = s02_b[infm]
    return out


def fit_f_dist_robustly(
    s2,
    df,
    covariate=None,
    winsor_tail_p: tuple[float, float] = (0.05, 0.10),
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
    use_native: bool = True,
) -> dict:
    """Phipson-Smyth (2016) robust EB scaled-F variance moderation.

    Fits the winsorised log-F moment model of Phipson, Lee, Majewski,
    Alexander & Smyth (2016, *Ann. Appl. Stat.* 10(2):946-963) to per-feature
    variances ``s2`` with residual degrees of freedom ``df``, returning the
    global prior df ``d0``, prior scale ``s0^2``, per-feature robust posterior
    prior df ``d0_eff`` (a.k.a. ``df2_shrunk``), moderated posterior variances
    ``s2_post`` and per-feature outlier probabilities.

    Parameters
    ----------
    s2 : array_like
        Per-feature observed variances (non-negative; non-finite or negative
        entries are excluded exactly as in the reference implementation).
    df : array_like
        Per-feature residual degrees of freedom (same length as ``s2``).
    covariate : array_like, optional
        Abundance covariate for a limma-style trend.  When supplied, a
        tricube-weighted local-linear LOWESS trend (``frac=0.35``, one
        bisquare robustness pass) is fitted to the bias-corrected
        log-variances ``z = log(s2) - digamma(df/2) + log(df/2)`` and the EB
        fit runs on the detrended ratios ``exp(z - trend)``; the per-feature
        prior scale becomes ``s02 * exp(trend)``.  When ``None`` (default) the
        fit runs directly on ``s2``.
    winsor_tail_p : (float, float)
        Lower/upper winsor tail probabilities (default ``(0.05, 0.10)``).
    prior_lo, prior_hi : float
        Clip bounds for the prior scale ``s0^2``.
    use_native : bool
        Dispatch to the C99 OpenMP kernel when the shared library is
        available (default True); otherwise use the pure-NumPy reference.

    Returns
    -------
    dict with keys
        ``d0``          global prior df (may be ``inf`` on the chi-squared branch),
        ``s02``         prior scale s0^2 (scalar, or per-feature array when
                        ``covariate`` is supplied),
        ``d0_eff``      per-feature robust posterior prior df (``df2_shrunk``),
        ``df2_shrunk``  alias of ``d0_eff``,
        ``s2_post``     per-feature moderated posterior variance,
        ``prob_outlier`` per-feature outlier probability,
        ``trend``       per-feature log-scale trend (``None`` without covariate),
        ``native``      whether the C99 kernel produced the fit.
    """
    s2_arr = np.asarray(s2, dtype=np.float64).ravel()
    df_arr = np.asarray(df, dtype=np.float64).ravel()
    if s2_arr.size != df_arr.size:
        raise ValueError(
            f"s2 (len={s2_arr.size}) and df (len={df_arr.size}) must have equal length."
        )
    n = s2_arr.size
    p_lo, p_hi = float(winsor_tail_p[0]), float(winsor_tail_p[1])

    if covariate is None:
        x_fit = s2_arr
        df_fit = df_arr
        trend = None
    else:
        from .plugins.cross_cohort import _lowess_1d_trend
        from ._special import digamma

        cov_arr = np.asarray(covariate, dtype=np.float64).ravel()
        if cov_arr.size != n:
            raise ValueError(
                f"covariate (len={cov_arr.size}) must have the same length as s2 (len={n})."
            )
        valid_cov = (
            np.isfinite(s2_arr) & (s2_arr > 0.0)
            & np.isfinite(df_arr) & (df_arr > 0.0)
            & np.isfinite(cov_arr)
        )
        trend = np.full(n, np.nan, dtype=np.float64)
        x_fit = s2_arr.copy()
        df_fit = df_arr.copy()
        if int(np.sum(valid_cov)) >= 3:
            half_d = 0.5 * np.maximum(df_arr[valid_cov], 1.0)
            z_bc = (
                np.log(np.maximum(s2_arr[valid_cov], 1e-300))
                - np.asarray(digamma(half_d), dtype=np.float64)
                + np.log(half_d)
            )
            tr = _lowess_1d_trend(cov_arr[valid_cov], z_bc, frac=0.35)
            trend[valid_cov] = tr
            rel = np.exp(np.clip(z_bc - tr, -700.0, 700.0))
            x_fit = np.where(valid_cov, 1.0, s2_arr)
            x_fit[valid_cov] = rel
            df_fit = df_arr.copy()
        # features without a valid covariate keep their raw variance and are
        # excluded from the trend fit but still moderated with the global fit

    native_used = False
    d0 = s02 = d0_eff = prob_out = None
    if use_native:
        try:
            res = fit_f_dist_robustly_native(
                x_fit, df_fit, (p_lo, p_hi), prior_lo, prior_hi
            )
        except Exception:
            res = None
        if res is not None:
            d0, s02, d0_eff, prob_out = res
            native_used = True
    if d0 is None:
        from .huber_nb import phipson_smyth_eb_parameters

        d0, s02, d0_eff, prob_out = phipson_smyth_eb_parameters(
            x_fit, df_fit, (p_lo, p_hi), prior_lo, prior_hi, use_native=False
        )

    d0_eff = np.asarray(d0_eff, dtype=np.float64)
    prob_out = np.asarray(prob_out, dtype=np.float64)

    if covariate is None:
        s02_out = float(s02)
        s02_for_post = s02_out
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            s02_out = float(s02) * np.exp(np.clip(trend, -700.0, 700.0))
        s02_out = np.where(np.isfinite(trend), s02_out, float(s02))
        s02_for_post = s02_out

    valid = (
        np.isfinite(s2_arr) & (s2_arr >= 0.0)
        & np.isfinite(df_arr) & (df_arr > 1e-6)
    )
    if covariate is not None:
        valid = valid & np.isfinite(trend)
    s2_post = _moderated_s2_post(s2_arr, df_arr, d0_eff, s02_for_post, valid)

    return {
        "d0": float(d0),
        "s02": s02_out,
        "d0_eff": d0_eff,
        "df2_shrunk": d0_eff,
        "s2_post": s2_post,
        "prob_outlier": prob_out,
        "trend": trend,
        "native": native_used,
    }


def mccarthy_smyth_treat_p(
    lfc_log2,
    se_log2,
    df,
    lfc_threshold: float = 0.0,
    *,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    n_threads: int = 0,
    use_native: bool = True,
):
    """Exact McCarthy & Smyth (2009) composite-null TREAT p-value for H0: |theta| <= tau.

    Computes::

        p_treat = P(s * T_df + gamma * Z >= |theta| - tau)
                + P(s * T_df + gamma * Z >= |theta| + tau)

    where ``theta = lfc_log2 + mu_scale_shift`` and ``tau = lfc_threshold >= 0``.
    Signature, validation, edge cases and return conventions match
    ``continuous.mccarthy_smyth_treat_p`` exactly.  The exact
    ``gamma_scale == 0`` Student-t path dispatches to the C99 OpenMP kernel
    (scalar inputs use ``qm_mccarthy_smyth_treat_p_c``, arrays use the batch
    kernel); ``gamma_scale > 0`` (Gaussian scale-uncertainty convolution) and
    missing native library delegate to the reference implementation.
    """
    tau = float(lfc_threshold)
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"lfc_threshold must be finite and >= 0, got {lfc_threshold!r}.")
    gam = float(gamma_scale)
    if math.isnan(gam) or gam < 0.0:
        raise ValueError(f"gamma_scale must be non-negative (not NaN), got {gamma_scale!r}.")
    mu_sh = float(mu_scale_shift)
    if not math.isfinite(mu_sh):
        raise ValueError(f"mu_scale_shift must be finite, got {mu_scale_shift!r}.")

    is_scalar = np.ndim(lfc_log2) == 0 and np.ndim(se_log2) == 0 and np.ndim(df) == 0

    if use_native and gam == 0.0:
        try:
            if is_scalar:
                val = mccarthy_smyth_treat_p_scalar_native(
                    float(lfc_log2), float(se_log2), float(df), tau, mu_sh
                )
                if val is not None:
                    return val
            else:
                lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
                se_arr = np.asarray(se_log2, dtype=np.float64)
                df_arr = np.asarray(df, dtype=np.float64)
                shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_arr.shape)
                if int(np.prod(shape)) == 0:
                    return np.empty(shape, dtype=np.float64)
                lfc_f = np.broadcast_to(lfc_arr, shape).ravel()
                se_f = np.broadcast_to(se_arr, shape).ravel()
                df_f = np.broadcast_to(df_arr, shape).ravel()
                out = mccarthy_smyth_treat_p_native(
                    lfc_f, se_f, df_f, tau, mu_sh, n_threads=n_threads
                )
                if out is not None:
                    return out.reshape(shape)
        except Exception:
            pass

    from .continuous import mccarthy_smyth_treat_p as _treat_reference

    return _treat_reference(
        lfc_log2, se_log2, df, lfc_threshold,
        gamma_scale=gamma_scale, mu_scale_shift=mu_scale_shift,
        n_threads=n_threads, use_native=use_native,
    )
