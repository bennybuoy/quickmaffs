"""QuickMAFFS v1.1 Sandwich-Moderated Quasi-Deviance F-Test (QL-HC2).

Zero-SciPy quasi-likelihood negative binomial profile deviance F-test with:
1. Exact GL(F)- and contrast-scale-invariant nested NB profile deviance
   reduction for arbitrary full-rank linear contrasts c in R^F via column-
   equilibrated orthonormal subspace projection and exact Newton-Raphson NB
   IRLS with strictly monotone backtracking line search.
2. Exact KKT-verified recession-cone separation detector distinguishing
   boundary-zero faces (Lun & Smyth 2017 gene-specific residual df
   d_g = |I_g| - rank(X_{I_g})) from contrast-affecting separation (so empty
   nuisance arms never disable variance guards on estimable contrasts).
3. Exact Pearson-guarded quasi-dispersion s2_ql = max(s2_pearson, s2_dev, 1e-4)
   with tie-aware robust LOWESS abundance trend and exact Winsorized log-F
   empirical Bayes moderation (Phipson et al. 2016 moment matching) with
   continuous upper-tail hyper-variable attenuation.
4. Smooth low-mean Poisson quantization floor when allow_underdispersion=True.
5. Profile-matched HC2 sandwich variance ratio and Bell-McCaffrey/Satterthwaite
   degrees-of-freedom guard on non-contrast-separated genes, paired with a
   Gamma-shape df cap on high-dispersion boundary-separated genes.

Note:
    This engine is designed for unclustered small-N and spectral-count assays
    (e.g. DDA proteomics SpC, small-replicate RNA-seq). For clustered /
    donor-replicated designs, use ``quickmaffs.run_de(..., clusters=...)``.
    SciPy-free execution relies on the compiled native QuickMAFFS backend
    (``libquickmaffs_core.so``) for the base dispersion fit.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._identifiers import _validate_fit_params, _validate_unit_ids
from ._special import digamma as _digamma_np, f_sf, trigamma as _trigamma_np
from .huber_nb import fit_huber_nb_glm
from .ihw import ihw_adjust, independent_abundance_covariate
from .inference import bh_adjust
from .native_backend import has_core_symbol, ql_profile_native, ql_profile_v2_native
from .scale import dispersion_unbiased_size_factors

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)

# 6-point Gauss-Legendre nodes & weights on [0, 1] for cancellation-free
# near-equality NB deviance quadrature (exact up to degree 11 polynomials).
_GL6_X = np.array(
    [
        0.033765242898423986,
        0.16939530676686774,
        0.38069040695840155,
        0.6193095930415985,
        0.8306046932331323,
        0.966234757101576,
    ],
    dtype=np.float64,
)
_GL6_W = np.array(
    [
        0.08566224618958517,
        0.1803807865240693,
        0.23395696728634552,
        0.23395696728634552,
        0.1803807865240693,
        0.08566224618958517,
    ],
    dtype=np.float64,
)

# 32-point Gauss-Legendre nodes & weights on [-1, 1] for exact Winsorized log-F moments.
_GL32_T, _GL32_W = np.polynomial.legendre.leggauss(32)


# ---------------------------------------------------------------------------
# Pure-Math Special Helpers (Zero SciPy)
# ---------------------------------------------------------------------------


def _norm_ppf_scalar(p: float) -> float:
    """Standard normal quantile Phi^{-1}(p) for p in (0, 1) to ~1e-16 (zero SciPy)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be strictly in (0, 1), got {p!r}.")
    # Symmetrize upper tail through lower tail so 1 - p precision is preserved.
    if p > 0.5:
        return -_norm_ppf_scalar(1.0 - p)
    # Acklam rational approximation (< 1.15e-9 error), followed by 2 Halley steps.
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        x /= (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        x /= ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0

    # Two Halley refinement steps using exact stdlib math.erfc on the lower tail.
    for _ in range(2):
        err = 0.5 * math.erfc(-x / _SQRT_2) - p
        pdf = _INV_SQRT_2PI * math.exp(-0.5 * x * x)
        if pdf <= 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _winsorized_normal_moments(p_lo: float, p_hi: float) -> tuple[float, float]:
    """Exact mean and variance of a standard normal Winsorized at (p_lo, 1 - p_hi)."""
    z_lo = _norm_ppf_scalar(p_lo)
    z_hi = _norm_ppf_scalar(1.0 - p_hi)
    phi_lo = _INV_SQRT_2PI * math.exp(-0.5 * z_lo * z_lo)
    phi_hi = _INV_SQRT_2PI * math.exp(-0.5 * z_hi * z_hi)
    mean_w = p_lo * z_lo + p_hi * z_hi + (phi_lo - phi_hi)
    ex2_w = (
        p_lo * z_lo * z_lo
        + p_hi * z_hi * z_hi
        + (1.0 - p_lo - p_hi)
        + z_lo * phi_lo
        - z_hi * phi_hi
    )
    var_w = max(ex2_w - mean_w * mean_w, 1e-12)
    return mean_w, var_w


def _f_sf_safe(
    x: np.ndarray | float,
    df1: float,
    df2: np.ndarray | float,
    *,
    n_threads: int = 0,
) -> np.ndarray:
    """F survival function via consolidated zero-SciPy native-dispatched ``quickmaffs._special.f_sf``."""
    return np.asarray(f_sf(x, df1, df2, n_threads=n_threads), dtype=np.float64)


def _log_f_quantile_scalar(prob: float, d1: float, d2: float) -> float:
    """Exact quantile z of Z = log(F(d1, d2)) with P(Z <= z) = prob via bisection (zero SciPy)."""
    target_sf = 1.0 - prob
    # Bracket z in [lo, hi] where f_sf(exp(lo)) > target_sf > f_sf(exp(hi))
    lo, hi = -2.0, 2.0
    while float(f_sf(math.exp(lo), d1, d2)) < target_sf and lo > -600.0:
        lo *= 2.0
    while float(f_sf(math.exp(hi), d1, d2)) > target_sf and hi < 600.0:
        hi *= 2.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if float(f_sf(math.exp(mid), d1, d2)) > target_sf:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def _winsorized_log_f_moments(
    d1: float,
    d2: float,
    p_lo: float,
    p_hi: float,
) -> tuple[float, float]:
    """Exact mean and variance of Z = log(F(d1, d2)) Winsorized at (p_lo, 1 - p_hi).

    Uses exact log-F quantiles and 32-point Gauss-Legendre quadrature on the
    smooth interior density f_Z(z) (relative accuracy < 1e-12, zero SciPy).
    """
    z_lo = _log_f_quantile_scalar(p_lo, d1, d2)
    z_hi = _log_f_quantile_scalar(1.0 - p_hi, d1, d2)

    half_w = 0.5 * (z_hi - z_lo)
    mid = 0.5 * (z_hi + z_lo)
    z = mid + half_w * _GL32_T
    w = half_w * _GL32_W

    a = 0.5 * d1
    b = 0.5 * d2
    log_norm = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(d1 / d2)
    )
    # log(1 + (d1/d2) * exp(z)) = logaddexp(0, log(d1/d2) + z)
    u = math.log(d1 / d2) + z
    log_1pu = np.logaddexp(0.0, u)
    log_pdf = log_norm + a * z - (a + b) * log_1pu
    pdf = np.exp(np.clip(log_pdf, -745.0, 700.0))

    int_z = float(np.sum(w * z * pdf))
    int_z2 = float(np.sum(w * z * z * pdf))

    mean_w = p_lo * z_lo + p_hi * z_hi + int_z
    ex2_w = p_lo * z_lo * z_lo + p_hi * z_hi * z_hi + int_z2
    var_w = max(ex2_w - mean_w * mean_w, 1e-12)
    return mean_w, var_w


# ---------------------------------------------------------------------------
# Input Validation & Subspace Construction
# ---------------------------------------------------------------------------


def _reject_nested_masked_or_bool(obj: object, name: str) -> None:
    """Recursively reject MaskedArrays and boolean elements inside Python sequences."""
    if isinstance(obj, np.ma.MaskedArray) or np.ma.is_masked(obj):
        raise ValueError(f"{name} must not be a masked array or contain masked values.")
    if isinstance(obj, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")
    if isinstance(obj, (list, tuple)):
        for elem in obj:
            if isinstance(elem, (np.ma.MaskedArray, bool, np.bool_)):
                if isinstance(elem, np.ma.MaskedArray):
                    raise ValueError(f"{name} must not contain masked arrays.")
                raise ValueError(f"{name} must be numeric, not boolean.")
            if isinstance(elem, (list, tuple)):
                _reject_nested_masked_or_bool(elem, name)


def _as_real_array(arr: object, name: str) -> np.ndarray:
    """Validate and convert an array-like input to float64, rejecting masked/bool/complex/timedelta."""
    _reject_nested_masked_or_bool(arr, name)
    raw = np.asarray(arr)
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must be numeric, not boolean.")
    if raw.dtype.kind == "c":
        raise ValueError(f"{name} must be real-valued, not complex.")
    if raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be real numeric (int/uint/float), got dtype {raw.dtype}.")
    return np.asarray(raw, dtype=np.float64)


def _householder_null_basis(v: np.ndarray) -> np.ndarray:
    """Deterministic orthonormal basis Q0 (F x (F - 1)) of ker(v^T) via Householder reflection."""
    vec = np.asarray(v, dtype=np.float64).ravel()
    f_dim = vec.size
    if f_dim <= 1:
        return np.zeros((f_dim, 0), dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    u = vec / max(norm, 1e-300)
    u = u.copy()
    u[0] += 1.0 if u[0] >= 0.0 else -1.0
    tau = 2.0 / max(float(np.dot(u, u)), 1e-300)
    h_mat = np.eye(f_dim, dtype=np.float64) - tau * np.outer(u, u)
    return h_mat[:, 1:]


def _build_nested_orthonormal_bases(
    X: np.ndarray,
    contrast: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float, np.ndarray, np.ndarray]:
    """Construct exact GL(F)- and unit-scale-invariant orthonormal bases Q_full and Q_null.

    Equilibrates columns of X before rank assessment so badly scaled units
    (e.g. column scaled by 1e-15 with matching dual contrast) preserve full
    rank and exact subspace invariance. Returns:
      - Q_full : (N, F) orthonormal basis of col(X) with Q_full = [Q_null, u_dir]
      - Q_null : (N, F-1) orthonormal basis of {X beta : c^T beta = 0}
      - rank_x : int == F
      - alpha_c : float = ||X (X^T X)^{-1} c||_2 (overflow-safe contrast scale)
      - X_eq : (N, F) column-equilibrated design matrix
      - c_canon_eq : (F,) unit-predictor dual contrast in X_eq coordinates
        (so ||X_eq (X_eq^T X_eq)^{-1} c_canon_eq||_2 == 1 and
        c^T beta == alpha_c * (c_canon_eq^T beta_eq) == alpha_c * (Q_full[:, -1]^T X beta)
        for all F >= 1 with exact sign orientation).
    """
    n_samples, f_dim = X.shape

    # Overflow-safe column equilibration: X_eq = X / col_scales, c_eq = c / col_scales
    col_max = np.max(np.abs(X), axis=0)
    if np.any(~np.isfinite(col_max)) or np.any(col_max == 0.0):
        raise ValueError("Design matrix X must have nonzero, finite columns (full column rank).")
    X_tmp = X / col_max[None, :]
    col_l2 = np.linalg.norm(X_tmp, axis=0)
    col_scales = col_max * col_l2
    if np.any(~np.isfinite(col_scales)) or np.any(col_scales <= 0.0):
        raise ValueError("Design matrix X column scaling failed (non-finite or zero column).")
    X_eq = X_tmp / col_l2[None, :]

    u_svd, s_svd, vt_svd = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s_svd[0]) if s_svd.size > 0 else 0.0
    if not (np.isfinite(s_max) and s_max > 0.0):
        raise ValueError("Design matrix X must be nonzero and full column rank.")
    tol_rank = max(n_samples, f_dim) * np.finfo(np.float64).eps * s_max
    rank_x = int(np.sum(s_svd > tol_rank))
    if rank_x < f_dim:
        raise ValueError(
            f"Design matrix X must have full column rank (rank={rank_x} < F={f_dim})."
        )
    if n_samples <= rank_x:
        raise ValueError(
            f"Design matrix X must have N > rank(X) residual df (got N={n_samples}, rank={rank_x})."
        )

    # Overflow/underflow-safe dual contrast normalization in equilibrated coordinates:
    # c_eq = c / col_scales; scale c first by max_abs(c) to avoid intermediate overflow/underflow.
    c_max = float(np.max(np.abs(contrast)))
    if not (np.isfinite(c_max) and c_max > 0.0):
        raise ValueError("Contrast vector must be finite and nonzero.")
    c_unit = contrast / c_max
    # Scale col_scales by geometric mean to prevent underflow/overflow when dividing c_unit / col_scales
    log_cs = np.log(col_scales)
    log_cs_shift = float(np.mean(log_cs))
    rel_cs = np.exp(log_cs - log_cs_shift)
    c_eq_scaled = c_unit / rel_cs  # equals (c / col_scales) * exp(log_cs_shift) / c_max
    c_eq_max = float(np.max(np.abs(c_eq_scaled)))
    if not (np.isfinite(c_eq_max) and c_eq_max > 0.0):
        raise ValueError("Contrast vector is numerically zero in design coordinates.")
    c_eq_normed = c_eq_scaled / c_eq_max

    w_normed = (vt_svd @ c_eq_normed) / s_svd
    w_normed_l2 = float(np.linalg.norm(w_normed))
    if not (np.isfinite(w_normed_l2) and w_normed_l2 > 0.0):
        raise ValueError("Contrast vector must be nonzero and estimable in row-space(X).")
    w_hat = w_normed / w_normed_l2

    # Exact log of alpha_c = ||X (X^T X)^{-1} c||_2 = c_max * exp(-log_cs_shift) * c_eq_max * w_normed_l2
    log_alpha_c = math.log(c_max) - log_cs_shift + math.log(c_eq_max) + math.log(w_normed_l2)
    alpha_c = math.exp(log_alpha_c) if log_alpha_c < 709.0 else float("inf")

    # Unit-predictor contrast in X_eq coordinates: ||X_eq (X_eq^T X_eq)^{-1} c_canon_eq||_2 == 1.0
    c_canon_eq = c_eq_normed / w_normed_l2

    u_dir = u_svd @ w_hat
    if f_dim == 1:
        q_null = np.zeros((n_samples, 0), dtype=np.float64)
        q_full = u_dir[:, None].copy()
        return q_full, q_null, rank_x, alpha_c, X_eq, c_canon_eq

    q0 = _householder_null_basis(w_hat)
    q_null = u_svd @ q0
    q_full = np.column_stack([q_null, u_dir])
    return q_full, q_null, rank_x, alpha_c, X_eq, c_canon_eq


# ---------------------------------------------------------------------------
# Exact Cancellation-Free & Overflow-Safe NB Deviance
# ---------------------------------------------------------------------------


def _nb_deviance_elementwise(
    y: np.ndarray,
    mu: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """Exact cancellation-free, overflow-safe NB deviance d_NB(y, mu; phi) >= 0.

    Handles every numerical regime to ~14-15 digits:
      - Exact equality (y == mu) -> 0.0 directly (no subnormal distortion).
      - Zero counts (y == 0) -> 2 * log1p(phi * mu) / phi with log-domain
        safeguard when phi * mu would overflow and Taylor series as phi*mu -> 0.
      - Near equality (|y - mu| <= 0.1 * min(y, mu)) -> 6-point Gauss-Legendre
        quadrature of the strictly positive integral
        2 * (y - mu)^2 * int_0^1 (1 - s) / [m_s * (1 + phi * m_s)] ds,
        eliminating catastrophic cancellation even at y = 1e12 + 1, mu = 1e12.
      - General positive counts -> rearranged identity
        2 * [y * log1p((y - mu) / (mu * (1 + phi * y))) - (1/phi) * log((1 + phi*y)/(1 + phi*mu))]
        with log-space evaluation when products/ratios are extreme, eliminating
        cancellation at y = 2e16, mu = 1e16, phi = 1 and overflow at y=1e10, mu=1e-300.
    """
    y_b, mu_b, phi_b = np.broadcast_arrays(
        np.asarray(y, dtype=np.float64),
        np.asarray(mu, dtype=np.float64),
        np.maximum(np.asarray(phi, dtype=np.float64), 0.0),
    )
    out = np.zeros(y_b.shape, dtype=np.float64)

    eq = y_b == mu_b
    y_zero = (~eq) & (y_b <= 0.0) & (mu_b > 0.0)
    pos = (~eq) & (y_b > 0.0) & (mu_b > 0.0)

    # Branch 1: y == 0, mu > 0 -> 2 * (1/phi) * log(1 + phi * mu)
    if np.any(y_zero):
        mz = mu_b[y_zero]
        pz = phi_b[y_zero]
        res_z = np.empty_like(mz)
        is_pois = pz <= 0.0
        res_z[is_pois] = 2.0 * mz[is_pois]
        nzp = ~is_pois
        if np.any(nzp):
            m1 = mz[nzp]
            p1 = pz[nzp]
            log_pm = np.log(p1) + np.log(m1)
            r1 = np.empty_like(m1)
            # Small phi * mu: smooth Taylor series without dividing by phi
            small = log_pm < -9.21  # phi * mu < 1e-4
            if np.any(small):
                t = p1[small] * m1[small]
                r1[small] = 2.0 * m1[small] * (
                    1.0 + t * (-0.5 + t * (1.0 / 3.0 + t * (-0.25 + 0.2 * t)))
                )
            # Huge phi * mu (> exp(500)): log(1 + phi*mu) == log(phi) + log(mu) in float64
            huge = log_pm > 500.0
            if np.any(huge):
                r1[huge] = 2.0 * log_pm[huge] / p1[huge]
            mid = (~small) & (~huge)
            if np.any(mid):
                r1[mid] = 2.0 * np.log1p(p1[mid] * m1[mid]) / p1[mid]
            res_z[nzp] = r1
        out[y_zero] = np.maximum(res_z, 0.0)

    # Branch 2: y > 0, mu > 0, y != mu
    if np.any(pos):
        yp = y_b[pos]
        mp = mu_b[pos]
        pp = phi_b[pos]
        diff = yp - mp
        min_ym = np.minimum(yp, mp)

        # Sub-branch 2a: Near equality |y - mu| <= 0.1 * min(y, mu) -> exact 6-pt GL quadrature
        near = np.abs(diff) <= 0.1 * min_ym
        res_p = np.empty_like(yp)
        if np.any(near):
            yn = yp[near]
            mn = mp[near]
            pn = pp[near]
            dn = diff[near]
            # Evaluate integrand at 6 nodes: (1 - s) / [m_s * (1 + phi * m_s)]
            # Scale by mn to prevent overflow/underflow in m_s^2 when mn ~ 1e200 or 1e-200
            ms = mn[:, None] + _GL6_X[None, :] * dn[:, None]
            # Log-safe evaluation: dn^2 / (ms * (1 + pn * ms))
            log_abs_dn = np.log(np.abs(dn))[:, None]
            log_ms = np.log(ms)
            log_1p_pm = np.where(
                pn[:, None] > 0.0,
                np.logaddexp(0.0, np.log(np.where(pn[:, None] > 0.0, pn[:, None], 1.0)) + log_ms),
                0.0,
            )
            log_term = 2.0 * log_abs_dn - log_ms - log_1p_pm
            integrand = np.exp(np.clip(log_term, -745.0, 709.0)) * (1.0 - _GL6_X[None, :])
            res_p[near] = 2.0 * np.sum(_GL6_W[None, :] * integrand, axis=1)

        # Sub-branch 2b: Away from equality -> rearranged cancellation-free identity
        far = ~near
        if np.any(far):
            yf = yp[far]
            mf = mp[far]
            pf = pp[far]
            df = diff[far]
            log_y = np.log(yf)
            log_m = np.log(mf)
            res_f = np.empty_like(yf)

            is_pois_f = pf <= 0.0
            if np.any(is_pois_f):
                # Poisson: 2 * (y * (log(y) - log(mu)) - (y - mu))
                res_f[is_pois_f] = 2.0 * (
                    yf[is_pois_f] * (log_y[is_pois_f] - log_m[is_pois_f]) - df[is_pois_f]
                )

            nb_f = ~is_pois_f
            if np.any(nb_f):
                y1 = yf[nb_f]
                m1 = mf[nb_f]
                p1 = pf[nb_f]
                d1 = df[nb_f]
                ly1 = log_y[nb_f]
                lm1 = log_m[nb_f]
                lp1 = np.log(p1)

                # Log-space factors log(1 + phi*y) and log(1 + phi*mu) without overflow
                log_1py = np.logaddexp(0.0, lp1 + ly1)
                log_1pm = np.logaddexp(0.0, lp1 + lm1)

                # Term A: y * log( (y * (1 + phi*mu)) / (mu * (1 + phi*y)) )
                # Write arg = (y - mu) / (mu * (1 + phi * y)) = sign(d1) * exp(log|d1| - log(mu) - log(1+phi*y))
                log_abs_t1 = np.log(np.abs(d1)) - lm1 - log_1py
                tiny_t1 = log_abs_t1 < -40.0  # |t1| < 4.2e-18 -> log1p(t1) == t1; evaluate y*t1 in log space
                small_t1 = (~tiny_t1) & (log_abs_t1 < -2.3)  # |t1| < 0.1
                t1_val = np.where(
                    small_t1,
                    np.sign(d1) * np.exp(np.clip(log_abs_t1, -745.0, 0.0)),
                    0.0,
                )
                log_prod_a = ly1 + log_abs_t1
                term_a_tiny = np.where(
                    log_prod_a < -745.0,
                    0.0,
                    np.sign(d1) * np.exp(np.clip(log_prod_a, -745.0, 709.0)),
                )
                log_factor_a = np.where(
                    small_t1,
                    np.log1p(t1_val),
                    (ly1 - lm1) + (log_1pm - log_1py),
                )
                term_a = np.where(tiny_t1, term_a_tiny, y1 * log_factor_a)

                # Term B: (1/phi) * log((1 + phi*y) / (1 + phi*mu))
                # Write u = phi * (y - mu) / (1 + phi * mu)
                log_abs_u = lp1 + np.log(np.abs(d1)) - log_1pm
                small_u = log_abs_u < -9.21  # |u| < 1e-4
                tiny_u = log_abs_u < -40.0
                u_val = np.where(
                    small_u & (~tiny_u),
                    np.sign(d1) * np.exp(np.clip(log_abs_u, -745.0, 0.0)),
                    0.0,
                )
                # When small_u: (1/phi)*log1p(u) = (d1 / (1 + phi*mu)) * (1 - u/2 + u^2/3 - u^3/4 + u^4/5)
                denom_inv = np.exp(-log_1pm)
                term_b = np.where(
                    small_u,
                    (d1 * denom_inv)
                    * (1.0 + u_val * (-0.5 + u_val * (1.0 / 3.0 + u_val * (-0.25 + 0.2 * u_val)))),
                    (log_1py - log_1pm) / p1,
                )
                res_f[nb_f] = 2.0 * (term_a - term_b)

            res_p[far] = res_f
        out[pos] = np.maximum(res_p, 0.0)

    return out


# ---------------------------------------------------------------------------
# Vectorized Exact Newton-Raphson NB IRLS with Strictly Monotone Line Search
# ---------------------------------------------------------------------------


def _nb_score_and_weight_np(
    y: np.ndarray,
    mu: np.ndarray,
    phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Overflow-safe exact NB score, Newton weight, HC2 weight, and score-scale term."""
    y_b, mu_b, phi_b = np.broadcast_arrays(y, mu, np.maximum(phi, 0.0))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pm = phi_b * mu_b
        py = phi_b * y_b
        safe_pm = (phi_b <= 0.0) | (np.isfinite(pm) & (pm < 1e150))
        denom = np.where(safe_pm, 1.0 + np.where(safe_pm, pm, 0.0), 1.0)
        w_mu_s = mu_b / denom
        resid_s = (y_b - mu_b) / denom
        scale_s = (y_b + mu_b) / denom
        safe_py = safe_pm & (np.isfinite(py) & (py < 1e150))
        w_nr_s = np.where(
            safe_py,
            w_mu_s * ((1.0 + np.where(safe_py, py, 0.0)) / denom),
            w_mu_s * ((1.0 / denom) + (phi_b / denom) * y_b),
        )

        # Overflow branch: phi * mu >= 1e150 -> 1 + phi*mu == phi*mu in float64
        if np.all(safe_pm):
            return resid_s, w_nr_s, w_mu_s, scale_s

        inv_phi = np.where(phi_b > 0.0, 1.0 / np.where(phi_b > 0.0, phi_b, 1.0), 0.0)
        phi_ge_mu = phi_b >= mu_b
        safe_mu = np.where(mu_b > 0.0, mu_b, 1.0)
        y_over_pm = (y_b * inv_phi) / safe_mu
        y_over_m = y_b / safe_mu
        resid_hi = np.where(phi_ge_mu, y_over_pm - inv_phi, (y_over_m - 1.0) * inv_phi)
        scale_hi = np.where(phi_ge_mu, y_over_pm + inv_phi, (y_over_m + 1.0) * inv_phi)
        t1 = np.where(np.isfinite(pm) & (pm > 0.0), inv_phi / np.where(np.isfinite(pm) & (pm > 0.0), pm, 1.0), 0.0)
        w_nr_hi = t1 + np.where(phi_ge_mu, y_over_pm, y_over_m * inv_phi)
        return (
            np.where(safe_pm, resid_s, resid_hi),
            np.where(safe_pm, w_nr_s, w_nr_hi),
            np.where(safe_pm, w_mu_s, inv_phi),
            np.where(safe_pm, scale_s, scale_hi),
        )


def _fit_nb_irls_orthonormal(
    Y: np.ndarray,
    Q: np.ndarray,
    O: np.ndarray,
    phi: np.ndarray,
    *,
    eta_init_alt: np.ndarray | None = None,
    gamma_init_alt: np.ndarray | None = None,
    max_iter: int = 80,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact Newton-Raphson NB MLE with strictly monotone backtracking.

    Uses the exact positive-definite NB negative Hessian
        w_nr = mu * (1 + phi * y) / (1 + phi * mu)^2 > 0
    for quadratic convergence even under extreme exposure offsets, supports
    per-observation dispersion matrices ``phi`` of shape (G, N) or (G, 1), and
    returns explicit per-gene convergence flags.
    """
    n_genes, n_samples = Y.shape
    k_dim = Q.shape[1]
    phi_arr = np.maximum(np.asarray(phi, dtype=np.float64), 0.0)
    if phi_arr.ndim == 1:
        phi_mat = phi_arr[:, None]
    else:
        phi_mat = phi_arr

    if n_genes == 0:
        return (
            np.zeros((0, k_dim), dtype=np.float64),
            np.zeros((0, n_samples), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=bool),
        )

    # Wide overflow-safe predictor bounds (never clips ordinary offsets up to +/-450)
    eta_lo, eta_hi = -500.0, 500.0

    if k_dim == 0:
        eta = np.clip(O, eta_lo, eta_hi)
        mu = np.exp(eta)
        dev = np.sum(_nb_deviance_elementwise(Y, mu, phi_mat), axis=1)
        conv = np.isfinite(dev) & np.all((O >= eta_lo) & (O <= eta_hi), axis=1)
        return np.zeros((n_genes, 0), dtype=np.float64), mu, dev, conv

    # Scale-aware log initialization: handle tiny fractional counts (e.g. 1e-12) without
    # adding a huge 0.5 pseudocount relative to the gene scale.
    y_max = np.max(Y, axis=1, keepdims=True)
    pseudo = np.minimum(0.5, 0.1 * np.maximum(y_max, 1e-30))
    gamma = (np.log(Y + pseudo) - O) @ Q
    eta = np.clip(O + gamma @ Q.T, eta_lo, eta_hi)
    mu = np.exp(eta)
    dev = np.sum(_nb_deviance_elementwise(Y, mu, phi_mat), axis=1)

    if eta_init_alt is not None and gamma_init_alt is not None:
        eta_a = np.clip(eta_init_alt, eta_lo, eta_hi)
        mu_a = np.exp(eta_a)
        dev_a = np.sum(_nb_deviance_elementwise(Y, mu_a, phi_mat), axis=1)
        use_alt = np.isfinite(dev_a) & ((dev_a <= dev) | (~np.isfinite(dev)))
        if np.any(use_alt):
            gamma[use_alt] = gamma_init_alt[use_alt]
            eta[use_alt] = eta_a[use_alt]
            mu[use_alt] = mu_a[use_alt]
            dev[use_alt] = dev_a[use_alt]

    active = np.isfinite(dev)
    converged = np.zeros(n_genes, dtype=bool)
    eye_k = np.eye(k_dim, dtype=np.float64)
    n_iters = max(int(max_iter), 80)

    for _ in range(n_iters):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        y_a = Y[idx]
        o_a = O[idx]
        phi_a = phi_mat[idx] if phi_mat.shape[0] == n_genes else phi_mat
        gamma_a = gamma[idx]
        mu_a = mu[idx]
        dev_a = dev[idx]

        # Exact score, negative Hessian, and NB score scale (strictly overflow-safe)
        resid, w_nr, _, scale_terms = _nb_score_and_weight_np(y_a, mu_a, phi_a)
        sc_a = np.maximum(np.sum(scale_terms, axis=1), 1e-30)

        grad = resid @ Q  # (M, K)
        grad_norm = np.max(np.abs(grad), axis=1)

        # Already at exact stationary point (e.g. warm start from exact null)
        already_opt = grad_norm <= 1e-11 * sc_a
        if np.any(already_opt):
            converged[idx[already_opt]] = True
            active[idx[already_opt]] = False
            keep = ~already_opt
            if not np.any(keep):
                break
            idx = idx[keep]
            y_a, o_a, gamma_a, mu_a, dev_a, sc_a = (
                y_a[keep],
                o_a[keep],
                gamma_a[keep],
                mu_a[keep],
                dev_a[keep],
                sc_a[keep],
            )
            phi_a = phi_a[keep] if phi_a.shape[0] > 1 else phi_a
            w_nr, grad, grad_norm = w_nr[keep], grad[keep], grad_norm[keep]

        h_mat = np.einsum("mn,ni,nj->mij", w_nr, Q, Q)
        # Scale-aware isotropic damping (proportional to max_i w_nr so tiny counts are unbiased)
        max_w = np.maximum(np.max(w_nr, axis=1), 1e-300)
        ridge = 1e-12 * max_w
        h_mat += ridge[:, None, None] * eye_k[None, :, :]

        try:
            delta = np.linalg.solve(h_mat, grad[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            delta = np.empty_like(grad)
            for m_i in range(idx.size):
                try:
                    delta[m_i] = np.linalg.solve(h_mat[m_i], grad[m_i])
                except np.linalg.LinAlgError:
                    delta[m_i] = np.linalg.lstsq(h_mat[m_i], grad[m_i], rcond=None)[0]

        # Non-finite step -> mark failed (NOT converged) and stop updating this gene
        bad_step = ~np.all(np.isfinite(delta), axis=1)
        if np.any(bad_step):
            active[idx[bad_step]] = False
            delta[bad_step] = 0.0

        # Ensure ascent direction in log-likelihood (descent in deviance)
        newton_dec = np.sum(grad * delta, axis=1)
        non_desc = (~bad_step) & (newton_dec < 0.0)
        if np.any(non_desc):
            # Fallback to steepest ascent direction scaled by curvature
            delta[non_desc] = grad[non_desc] / np.maximum(max_w[non_desc, None], 1e-300)
            newton_dec[non_desc] = np.sum(grad[non_desc] * delta[non_desc], axis=1)

        # Orthonormally invariant step cap in linear-predictor space: max_i |(Q delta)_i| <= 6.0
        deta = delta @ Q.T
        max_deta = np.max(np.abs(deta), axis=1)
        over = max_deta > 6.0
        if np.any(over):
            scale = 6.0 / max_deta[over]
            delta[over] *= scale[:, None]
            deta[over] *= scale[:, None]
            max_deta[over] = 6.0
            newton_dec[over] *= scale

        # Strictly monotone backtracking line search on NB deviance
        step = np.ones(idx.size, dtype=np.float64)
        gamma_new = gamma_a + delta
        eta_new = np.clip(o_a + gamma_new @ Q.T, eta_lo, eta_hi)
        mu_new = np.exp(eta_new)
        dev_new = np.sum(_nb_deviance_elementwise(y_a, mu_new, phi_a), axis=1)

        # Allow final quadratic-convergence polishing step within 1e-11 rel tol of dev if score drops >=10x
        dev_polish_lim = dev_a + 1e-11 * np.maximum(dev_a, 1.0)
        polish_cand = (~bad_step) & (dev_new > dev_a) & np.isfinite(dev_new) & (dev_new <= dev_polish_lim)
        polish_ok = np.zeros(idx.size, dtype=bool)
        if np.any(polish_cand):
            pc = np.flatnonzero(polish_cand)
            phi_pc = phi_a[pc] if phi_a.shape[0] > 1 else phi_a
            rn_pc, _, _, _ = _nb_score_and_weight_np(y_a[pc], mu_new[pc], phi_pc)
            gn_pc = np.max(np.abs(rn_pc @ Q), axis=1)
            polish_ok[pc] = np.isfinite(gn_pc) & (gn_pc <= 0.1 * grad_norm[pc])

        need_bt = (~bad_step) & (~polish_ok) & ((dev_new > dev_a) | (~np.isfinite(dev_new)))
        for _bt in range(18):
            bt_idx = np.flatnonzero(need_bt)
            if bt_idx.size == 0:
                break
            step[bt_idx] *= 0.5
            g_try = gamma_a[bt_idx] + step[bt_idx, None] * delta[bt_idx]
            e_try = np.clip(o_a[bt_idx] + g_try @ Q.T, eta_lo, eta_hi)
            m_try = np.exp(e_try)
            phi_bt = phi_a[bt_idx] if phi_a.shape[0] > 1 else phi_a
            d_try = np.sum(_nb_deviance_elementwise(y_a[bt_idx], m_try, phi_bt), axis=1)
            gamma_new[bt_idx] = g_try
            eta_new[bt_idx] = e_try
            mu_new[bt_idx] = m_try
            dev_new[bt_idx] = d_try
            need_bt[bt_idx] = (d_try > dev_a[bt_idx]) | (~np.isfinite(d_try))

        accepted = (~bad_step) & (~need_bt) & np.isfinite(dev_new) & (polish_ok | (dev_new <= dev_a))
        eff_step_deta = np.where(accepted, step * max_deta, 0.0)

        acc_idx = idx[accepted]
        if acc_idx.size > 0:
            gamma[acc_idx] = gamma_new[accepted]
            eta[acc_idx] = eta_new[accepted]
            mu[acc_idx] = mu_new[accepted]
            dev[acc_idx] = np.minimum(dev_a[accepted], dev_new[accepted])

        # Re-evaluate score at new point for exact stationarity / boundary convergence check
        resid_n, _, _, scale_terms_n = _nb_score_and_weight_np(y_a, mu_new, phi_a)
        sc_new = np.maximum(np.sum(scale_terms_n, axis=1), 1e-30)
        grad_new = resid_n @ Q
        grad_new_norm = np.max(np.abs(grad_new), axis=1)

        # Converged iff step accepted AND (full small predictor step, OR small score, OR boundary optimum)
        at_opt = accepted & (
            ((step == 1.0) & (eff_step_deta < tol))
            | (grad_new_norm <= 1e-12 * sc_new)
            | (
                (newton_dec <= 1e-13 * np.maximum(dev_a, sc_new * 1e-12))
                & (grad_new_norm <= 1e-11 * sc_new)
            )
        )
        # Stalled line search at an already tiny score -> boundary/roundoff convergence;
        # stalled at a large score -> genuine failure (converged stays False).
        stalled = (~accepted) & (~bad_step)
        stalled_ok = stalled & (grad_norm <= 1e-6 * sc_a)

        done_conv = at_opt | stalled_ok
        converged[idx[done_conv]] = True
        active[idx[done_conv | stalled]] = False

    return gamma, mu, dev, converged


# ---------------------------------------------------------------------------
# Exact KKT-Verified Recession Cone & Boundary Residual DF (Lun & Smyth 2017)
# ---------------------------------------------------------------------------


def _nnls_small(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Active-set Lawson-Hanson NNLS solving min_{u >= 0} ||A u - b||_2 (pure NumPy)."""
    m_rows, n_cols = A.shape
    if n_cols == 0:
        return np.zeros(0, dtype=np.float64)
    u = np.zeros(n_cols, dtype=np.float64)
    passive = np.zeros(n_cols, dtype=bool)
    tol = np.finfo(np.float64).eps * max(m_rows, n_cols) * max(float(np.linalg.norm(A, ord=1)), 1.0)
    for _ in range(max(3 * n_cols, 10)):
        resid = b - A @ u
        grad = A.T @ resid
        grad_masked = np.where(passive, -np.inf, grad)
        j = int(np.argmax(grad_masked))
        if grad_masked[j] <= tol:
            break
        passive[j] = True
        while np.any(passive):
            s = np.zeros(n_cols, dtype=np.float64)
            s[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if np.all(s[passive] > tol):
                u = s
                break
            neg = passive & (s <= tol)
            denom = u[neg] - s[neg]
            valid_d = denom > 0.0
            if not np.any(valid_d):
                u[neg] = 0.0
                passive[neg] = False
                break
            alpha = float(np.min(u[neg][valid_d] / denom[valid_d]))
            u = u + alpha * (s - u)
            passive &= u > tol
            u[~passive] = 0.0
    return u


def _analyze_boundary_pattern(
    Q_full: np.ndarray,
    pos_mask: np.ndarray,
) -> tuple[np.ndarray, int, bool]:
    """Exact recession-cone analysis for a single sparsity pattern ``pos_mask = (y > 0)``.

    Uses exact KKT optimality of NNLS on the null space of Q_full[pos_mask] to find:
      1. ``boundary_zero`` : boolean mask (N,) of rows driven to mu -> 0+ on the boundary.
      2. ``df_g`` : exact Lun & Smyth (2017) residual df = |I_g| - rank(Q_full[I_g])
         where I_g = ~boundary_zero are the informative (positive-fitted-mean) rows.
      3. ``is_contrast_sep`` : True iff some feasible recession direction has a
         nonzero projection onto the tested contrast direction Q_full[:, -1].
    """
    n_samples, f_dim = Q_full.shape
    boundary_zero = np.zeros(n_samples, dtype=bool)
    if np.all(pos_mask):
        return boundary_zero, n_samples - f_dim, False

    q_pos = Q_full[pos_mask]
    # Full right-singular matrix to extract exact null space of Q_full[pos_mask]
    _, s_p, vt_p = np.linalg.svd(q_pos, full_matrices=True)
    tol_p = max(n_samples, f_dim) * np.finfo(np.float64).eps * (float(s_p[0]) if s_p.size else 1.0)
    rank_pos = int(np.sum(s_p > tol_p))
    if rank_pos >= f_dim:
        # Positive rows span all F dimensions -> no recession direction exists
        return boundary_zero, n_samples - f_dim, False

    # Orthonormal basis N_pos (F x m) of ker(Q_full[pos_mask])
    n_pos = vt_p[rank_pos:].T  # (F, m)
    z_idx = np.flatnonzero(~pos_mask)
    R = Q_full[z_idx] @ n_pos  # (|Z|, m)
    row_norms = np.linalg.norm(R, axis=1)
    nz_z = row_norms > 1e-12
    if not np.any(nz_z):
        return boundary_zero, n_samples - f_dim, False

    R_act = R[nz_z] / row_norms[nz_z, None]  # unit rows, shape (K, m)
    z_act = z_idx[nz_z]
    k_act = R_act.shape[0]
    certified = np.zeros(k_act, dtype=bool)
    witnesses: list[np.ndarray] = []

    for i in range(k_act):
        if certified[i]:
            continue
        r_i = R_act[i]
        # Test whether -r_i lies in cone({r_j : j != i}) via NNLS: min_{u>=0} ||R_{-i}^T u + r_i||_2
        if k_act == 1:
            v = r_i.copy()
        else:
            other = np.arange(k_act) != i
            u_opt = _nnls_small(R_act[other].T, -r_i)
            v = r_i + R_act[other].T @ u_opt
        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-8:
            # Verify primal witness: R_act @ v >= -tol and (R_act @ v)[i] > 0
            proj = R_act @ (v / v_norm)
            if proj[i] > 1e-7 and float(np.min(proj)) >= -1e-7:
                certified |= proj > 1e-7
                witnesses.append(v / v_norm)

    if not witnesses:
        return boundary_zero, n_samples - f_dim, False

    boundary_zero[z_act[certified]] = True

    # Contrast separation: tested contrast direction in Q_full coordinates is e_{F-1},
    # whose projection onto ker(Q_full[pos]) is n_pos[-1, :] (shape (m,)).
    # Any feasible recession direction alpha is a nonnegative combination of the witnesses
    # plus the lineality space {alpha : R_act @ alpha == 0}; since Q_full has full column rank,
    # ker(R) == {0}, so contrast is separated iff any witness has nonzero dot with n_pos[-1, :].
    v_dir = n_pos[-1, :]
    is_contrast_sep = any(abs(float(np.dot(v_dir, w))) > 1e-7 for w in witnesses)

    # Exact Lun & Smyth (2017) boundary residual df on informative rows I_g = ~boundary_zero
    info_mask = ~boundary_zero
    n_info = int(np.sum(info_mask))
    if n_info == 0:
        return boundary_zero, 0, True
    s_info = np.linalg.svd(Q_full[info_mask], compute_uv=False)
    tol_i = max(n_info, f_dim) * np.finfo(np.float64).eps * (float(s_info[0]) if s_info.size else 1.0)
    rank_info = int(np.sum(s_info > tol_i))
    df_g = max(n_info - rank_info, 0)
    return boundary_zero, df_g, is_contrast_sep


def _analyze_all_boundaries(
    Y: np.ndarray,
    Q_full: np.ndarray,
    testable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicated recession-cone boundary analysis across all testable genes.

    Returns
    -------
    boundary_mask : bool ndarray (G, N)
    df_resid_g : float64 ndarray (G,)
    has_boundary : bool ndarray (G,)
    is_contrast_sep : bool ndarray (G,)
    """
    n_genes, n_samples = Y.shape
    f_dim = Q_full.shape[1]
    base_df = float(max(n_samples - f_dim, 1))

    boundary_mask = np.zeros((n_genes, n_samples), dtype=bool)
    df_resid_g = np.full(n_genes, base_df, dtype=np.float64)
    has_boundary = np.zeros(n_genes, dtype=bool)
    is_contrast_sep = np.zeros(n_genes, dtype=bool)

    cand = np.flatnonzero(testable & np.any(Y == 0.0, axis=1))
    if cand.size == 0:
        return boundary_mask, df_resid_g, has_boundary, is_contrast_sep

    pos_mat = Y[cand] > 0.0
    uniq_patterns, inv = np.unique(pos_mat, axis=0, return_inverse=True)
    n_pat = uniq_patterns.shape[0]
    pat_bmask = np.zeros((n_pat, n_samples), dtype=bool)
    pat_df = np.full(n_pat, base_df, dtype=np.float64)
    pat_has_b = np.zeros(n_pat, dtype=bool)
    pat_csep = np.zeros(n_pat, dtype=bool)

    for k in range(n_pat):
        bm, df_k, csep_k = _analyze_boundary_pattern(Q_full, uniq_patterns[k])
        pat_bmask[k] = bm
        pat_df[k] = float(df_k)
        pat_has_b[k] = bool(np.any(bm))
        pat_csep[k] = bool(csep_k)

    boundary_mask[cand] = pat_bmask[inv]
    df_resid_g[cand] = pat_df[inv]
    has_boundary[cand] = pat_has_b[inv]
    is_contrast_sep[cand] = pat_csep[inv]
    return boundary_mask, df_resid_g, has_boundary, is_contrast_sep


# ---------------------------------------------------------------------------
# Profile-Matched HC2 Sandwich Variance & Bell-McCaffrey DF (Zero Ridge Bias)
# ---------------------------------------------------------------------------


def _profile_hc2_variance_and_df(
    Y_t: np.ndarray,
    mu_t: np.ndarray,
    phi_t: np.ndarray,
    Q_full: np.ndarray,
    boundary_t: np.ndarray,
    is_csep_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact unmoderated HC2 ratio r_hc2 = V_HC2 / V_model, V_model, and df_hc2
    directly from the profiled NB MLE on each gene's informative rows I_g.

    Completely scale-free (canonical unit-predictor contrast u_dir = Q_full[:, -1]),
    GL(F) invariant, and rank-aware when nuisance boundary arms are dropped.
    """
    m_genes, n_samples = Y_t.shape
    f_dim = Q_full.shape[1]
    r_hc2 = np.full(m_genes, np.nan, dtype=np.float64)
    v_model = np.full(m_genes, np.nan, dtype=np.float64)
    df_hc2 = np.full(m_genes, np.nan, dtype=np.float64)

    phi_mat = np.maximum(phi_t[:, None] if phi_t.ndim == 1 else phi_t, 0.0)
    u_all, _, w_all, _ = _nb_score_and_weight_np(Y_t, mu_t, phi_mat)

    # Fast vectorized path for interior genes (no boundary-zero rows)
    interior = (~is_csep_t) & (~np.any(boundary_t, axis=1))
    int_idx = np.flatnonzero(interior)
    if int_idx.size > 0:
        w_i = w_all[int_idx]  # (K, N)
        u_i = u_all[int_idx]  # (K, N)
        h_mat = np.einsum("kn,na,nb->kab", w_i, Q_full, Q_full)
        e_last = np.zeros((int_idx.size, f_dim, 1), dtype=np.float64)
        e_last[:, -1, 0] = 1.0

        # Exact unregularized solve with conditioning check
        for pos_k, g_k in enumerate(int_idx):
            H = h_mat[pos_k]
            H = 0.5 * (H + H.T)
            eig, vec = np.linalg.eigh(H)
            e_max = float(eig[-1])
            if not (np.isfinite(e_max) and e_max > 0.0) or float(eig[0]) <= 1e-12 * e_max:
                continue
            H_inv = (vec / eig[None, :]) @ vec.T
            v_vec = H_inv[:, -1]
            v_mod = float(v_vec[-1])
            if not (np.isfinite(v_mod) and v_mod > 0.0):
                continue

            wg = w_i[pos_k]
            ug = u_i[pos_k]
            a_g = Q_full @ v_vec  # contrast influence weights (N,)
            # Hat matrix H_hat_ij = sqrt(w_i w_j) q_i^T H^{-1} q_j
            QH_inv = Q_full @ H_inv
            h_diag = np.clip(wg * np.sum(QH_inv * Q_full, axis=1), 0.0, 1.0 - 1e-12)
            inv_1mh = 1.0 / (1.0 - h_diag)
            v_hc2 = float(np.sum((a_g * a_g) * (ug * ug) * inv_1mh))

            # Exact Bell-McCaffrey / Satterthwaite df = tr(A)^2 / tr(A^2)
            # where A = M diag(g^2) M, g_i = a_i * sqrt(w_i / (1 - h_i)), M = I - H_hat.
            # Using H_hat = Z Z^T with Z = diag(sw) Q U Lambda^{-1/2} (N x F, Z^T Z = I_F):
            #   tr(A) = sum_i d_i (1 - h_i)
            #   tr(A^2) = sum_i d_i^2 (1 - h_i)^2 + (||Z^T diag(d) Z||_F^2 - sum_i d_i^2 h_i^2)
            # O(N F^2 + F^3) time and O(N F) RAM (mathematically identical to dense N x N BB^T).
            sw = np.sqrt(np.maximum(wg, 0.0))
            g_w = a_g * sw * np.sqrt(inv_1mh)
            d_w = g_w * g_w
            Z = (sw[:, None] * Q_full) @ (vec / np.sqrt(eig)[None, :])
            h_raw = np.sum(Z * Z, axis=1)
            one_m_h = np.maximum(1.0 - h_raw, 0.0)
            S_D = (Z.T * d_w[None, :]) @ Z
            tr_a = float(np.sum(d_w * one_m_h))
            off_sq = max(float(np.sum(S_D * S_D)) - float(np.sum((d_w * h_raw) ** 2)), 0.0)
            tr_a2 = float(np.sum((d_w * one_m_h) ** 2)) + off_sq
            if tr_a > 0.0 and tr_a2 > 0.0:
                v_model[g_k] = v_mod
                r_hc2[g_k] = v_hc2 / v_mod
                df_hc2[g_k] = max((tr_a * tr_a) / tr_a2, 1.0)

    # Nuisance-boundary path: non-contrast-separated genes with boundary-zero rows dropped
    nuis_idx = np.flatnonzero((~is_csep_t) & np.any(boundary_t, axis=1))
    for g_k in nuis_idx:
        info = ~boundary_t[g_k]
        if int(np.sum(info)) < 2:
            continue
        Q_sub = Q_full[info]
        # Reduce Q_sub to full-rank orthonormal basis of row subspace on informative rows
        u_s, s_s, vt_s = np.linalg.svd(Q_sub, full_matrices=False)
        s_max = float(s_s[0]) if s_s.size else 0.0
        if s_max <= 0.0:
            continue
        rk = int(np.sum(s_s > max(Q_sub.shape) * np.finfo(np.float64).eps * s_max))
        if rk == 0 or int(np.sum(info)) <= rk:
            continue
        # Contrast e_{F-1} must lie in row-space(Q_sub) (guaranteed since not contrast-separated)
        c_sub = vt_s[:rk, -1] / s_s[:rk]
        U_sub = u_s[:, :rk]
        wg = w_all[g_k, info]
        ug = u_all[g_k, info]
        H = (U_sub.T * wg[None, :]) @ U_sub
        H = 0.5 * (H + H.T)
        eig, vec = np.linalg.eigh(H)
        e_max = float(eig[-1])
        if not (np.isfinite(e_max) and e_max > 0.0) or float(eig[0]) <= 1e-12 * e_max:
            continue
        H_inv = (vec / eig[None, :]) @ vec.T
        v_vec = H_inv @ c_sub
        v_mod = float(np.dot(c_sub, v_vec))
        if not (np.isfinite(v_mod) and v_mod > 0.0):
            continue
        a_g = U_sub @ v_vec
        UH_inv = U_sub @ H_inv
        h_diag = np.clip(wg * np.sum(UH_inv * U_sub, axis=1), 0.0, 1.0 - 1e-12)
        inv_1mh = 1.0 / (1.0 - h_diag)
        v_hc2 = float(np.sum((a_g * a_g) * (ug * ug) * inv_1mh))

        sw = np.sqrt(np.maximum(wg, 0.0))
        g_w = a_g * sw * np.sqrt(inv_1mh)
        d_w = g_w * g_w
        Z = (sw[:, None] * U_sub) @ (vec / np.sqrt(eig)[None, :])
        h_raw = np.sum(Z * Z, axis=1)
        one_m_h = np.maximum(1.0 - h_raw, 0.0)
        S_D = (Z.T * d_w[None, :]) @ Z
        tr_a = float(np.sum(d_w * one_m_h))
        off_sq = max(float(np.sum(S_D * S_D)) - float(np.sum((d_w * h_raw) ** 2)), 0.0)
        tr_a2 = float(np.sum((d_w * one_m_h) ** 2)) + off_sq
        if tr_a > 0.0 and tr_a2 > 0.0:
            v_model[g_k] = v_mod
            r_hc2[g_k] = v_hc2 / v_mod
            df_hc2[g_k] = max((tr_a * tr_a) / tr_a2, 1.0)

    return r_hc2, v_model, df_hc2


def _hc2_df_from_basis_weights(
    U: np.ndarray,
    c_sub: np.ndarray,
    wg: np.ndarray,
) -> float:
    """Scale-invariant Bell-McCaffrey / Satterthwaite df_quasi for basis U and weights wg."""
    if not np.all(np.isfinite(wg)):
        return float("nan")
    w_max = float(np.max(wg)) if wg.size > 0 else 0.0
    if not (np.isfinite(w_max) and w_max > 0.0):
        return float("nan")
    wn = np.maximum(wg, 0.0) / w_max
    H = (U.T * wn[None, :]) @ U
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        return float("nan")
    eig, vec = np.linalg.eigh(H)
    e_max = float(eig[-1])
    if not (np.isfinite(e_max) and e_max > 0.0) or float(eig[0]) <= 1e-12 * e_max:
        return float("nan")
    H_inv = (vec / eig[None, :]) @ vec.T
    v_vec = H_inv @ c_sub
    a_g = U @ v_vec
    UH_inv = U @ H_inv
    raw_h = wn * np.sum(UH_inv * U, axis=1)
    h_diag = np.clip(raw_h, 0.0, 1.0 - 1e-12)
    inv_1mh = 1.0 / (1.0 - h_diag)
    sw = np.sqrt(wn)
    g_w = a_g * sw * np.sqrt(inv_1mh)
    d_w = g_w * g_w
    Z = (sw[:, None] * U) @ (vec / np.sqrt(eig)[None, :])
    h_raw = np.sum(Z * Z, axis=1)
    one_m_h = np.maximum(1.0 - h_raw, 0.0)
    S_D = (Z.T * d_w[None, :]) @ Z
    tr_a = float(np.sum(d_w * one_m_h))
    off_sq = max(float(np.sum(S_D * S_D)) - float(np.sum((d_w * h_raw) ** 2)), 0.0)
    tr_a2 = float(np.sum((d_w * one_m_h) ** 2)) + off_sq
    if np.isfinite(tr_a) and tr_a > 0.0 and np.isfinite(tr_a2) and tr_a2 > 0.0:
        return max((tr_a * tr_a) / tr_a2, 1.0)
    return float("nan")


def _profile_hc2_variance_and_df_v2(
    Y_t: np.ndarray,
    mu_full_t: np.ndarray,
    mu_null_t: np.ndarray,
    phi_t: np.ndarray,
    Q_full: np.ndarray,
    boundary_t: np.ndarray,
    is_csep_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute profile-matched HC2 ratio, model variance, full df_hc2, and null-weighted df_hc2_null."""
    r_hc2, v_model, df_hc2 = _profile_hc2_variance_and_df(
        Y_t, mu_full_t, phi_t, Q_full, boundary_t, is_csep_t
    )
    m_genes = Y_t.shape[0]
    f_dim = Q_full.shape[1]
    df_hc2_null = np.full(m_genes, np.nan, dtype=np.float64)

    phi_mat = np.maximum(phi_t[:, None] if phi_t.ndim == 1 else phi_t, 0.0)
    _, _, w_null_all, _ = _nb_score_and_weight_np(Y_t, mu_null_t, phi_mat)
    e_last = np.zeros(f_dim, dtype=np.float64)
    e_last[-1] = 1.0

    interior = (~is_csep_t) & (~np.any(boundary_t, axis=1)) & np.isfinite(v_model)
    for g_k in np.flatnonzero(interior):
        dfn = _hc2_df_from_basis_weights(Q_full, e_last, w_null_all[g_k])
        df_hc2_null[g_k] = dfn if np.isfinite(dfn) else df_hc2[g_k]

    nuis = (~is_csep_t) & np.any(boundary_t, axis=1) & np.isfinite(v_model)
    for g_k in np.flatnonzero(nuis):
        info = ~boundary_t[g_k]
        if int(np.sum(info)) < 2:
            continue
        Q_sub = Q_full[info]
        u_s, s_s, vt_s = np.linalg.svd(Q_sub, full_matrices=False)
        s_max = float(s_s[0]) if s_s.size else 0.0
        if s_max <= 0.0:
            continue
        rk = int(np.sum(s_s > max(Q_sub.shape) * np.finfo(np.float64).eps * s_max))
        if rk == 0 or int(np.sum(info)) <= rk:
            continue
        c_sub = vt_s[:rk, -1] / s_s[:rk]
        U_sub = u_s[:, :rk]
        dfn = _hc2_df_from_basis_weights(U_sub, c_sub, w_null_all[g_k, info])
        df_hc2_null[g_k] = dfn if np.isfinite(dfn) else df_hc2[g_k]

    return r_hc2, v_model, df_hc2, df_hc2_null


# ---------------------------------------------------------------------------
# Tie-Aware Pure-NumPy Robust LOWESS & Exact Winsorized log-F Empirical Bayes
# ---------------------------------------------------------------------------


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Exact weighted median for nonnegative weights."""
    pos = weights > 0.0
    if not np.any(pos):
        return float(np.median(values))
    v = values[pos]
    w = weights[pos]
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    return float(v_s[min(idx, v_s.size - 1)])


def _lowess_trend_pure(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_eval: np.ndarray,
    *,
    frac: float = 0.5,
    n_rob_iter: int = 2,
) -> np.ndarray:
    """Smooth tie-aware pure-NumPy Cleveland robust LOWESS evaluated on quantile knots.

    Linearly interpolates between interior knots and clamps constantly outside
    the boundary quantiles [q_0.02, q_0.98]. Handles heavy x/y ties without
    allowing isolated outliers to survive MAD collapse or local weight extinction.
    """
    m = x_fit.size
    if m < 20:
        return np.zeros_like(x_eval, dtype=np.float64)

    n_knots = min(40, max(8, m // 25))
    q_probs = np.linspace(0.02, 0.98, n_knots)
    x_knots = np.unique(np.quantile(x_fit, q_probs))
    if x_knots.size < 2:
        return np.full_like(x_eval, float(np.median(y_fit)), dtype=np.float64)

    k_nn = max(10, min(m, int(math.ceil(frac * m))))
    rob_w = np.ones(m, dtype=np.float64)
    y_knots = np.empty(x_knots.size, dtype=np.float64)

    # Precompute bandwidth h_j for each knot once in O(m) peak memory (no K x M matrix allocation)
    h_vec = np.empty(x_knots.size, dtype=np.float64)
    for j in range(x_knots.size):
        dist = np.abs(x_fit - x_knots[j])
        if k_nn < m:
            hj = float(np.partition(dist, k_nn - 1)[k_nn - 1])
        else:
            hj = float(np.max(dist))
        h_vec[j] = max(hj, 1e-9)

    for _it in range(n_rob_iter + 1):
        for j in range(x_knots.size):
            dx = x_fit - x_knots[j]
            u = np.abs(dx) / h_vec[j]
            mask = u < 1.0
            if not np.any(mask):
                y_knots[j] = float(np.median(y_fit))
                continue
            um = u[mask]
            tri = (1.0 - um * um * um) ** 3
            w = tri * rob_w[mask]
            sw = float(np.sum(w))
            if sw <= 1e-12:
                # Local robust support collapsed -> use tricube-weighted median (never un-robust mean)
                y_knots[j] = _weighted_median(y_fit[mask], tri)
                continue
            dxm = dx[mask]
            ym = y_fit[mask]
            wdx = w * dxm
            sx = float(np.sum(wdx))
            sxx = float(np.dot(wdx, dxm))
            sy = float(np.dot(w, ym))
            sxy = float(np.dot(wdx, ym))
            det = sw * sxx - sx * sx
            if det > 1e-12 * sw * max(sxx, 1.0):
                y_knots[j] = (sxx * sy - sx * sxy) / det
            else:
                # All locally weighted x are tied at xk -> robust weighted center
                y_knots[j] = _weighted_median(ym, w)

        if _it < n_rob_iter:
            y_hat = np.interp(x_fit, x_knots, y_knots)
            abs_resid = np.abs(y_fit - y_hat)
            scale = float(np.median(abs_resid))
            if scale <= 1e-12:
                # Tie-aware scale fallback: use median of strictly positive absolute residuals
                nz = abs_resid[abs_resid > 1e-12]
                if nz.size == 0:
                    break
                scale = float(np.median(nz))
            s_rob = abs_resid / (6.0 * scale)
            rob_w = np.where(s_rob < 1.0, (1.0 - s_rob * s_rob) ** 2, 0.0)

    return np.interp(x_eval, x_knots, y_knots)


def _smyth_eb_robust(
    s2_ql: np.ndarray,
    trend: np.ndarray,
    fit_mask: np.ndarray,
    df_resid_g: np.ndarray,
    *,
    eb_robust: bool = True,
    winsor_tail_p: tuple[float, float] = (0.05, 0.10),
    d0_cap: float = 50.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Trended Smyth (2004) / exact Winsorized log-F (Phipson et al. 2016) empirical Bayes.

    When ``eb_robust=True`` and ``n_fit >= 10``:
      1. Winsorizes detrended ``z_g = log(s2_ql_g) - trend_g`` at ``(p_lo, 1 - p_hi)``.
      2. Matches the empirical Winsorized variance to the **exact** Winsorized
         variance of ``log(F(df_fit, d0))`` via 32-point Gauss-Legendre quadrature
         (fixing normal-approximation bias at small df such as df=1, 2).
      3. Recovers ``log(s0_rel) = mean(z_win) - E_win[log(F(df_fit, d0))]``.
      4. Smoothly attenuates per-gene ``d0_g`` toward 0 for upper-tail
         hyper-variable genes where ``P(F(df_g, d0) >= s2_ql_g / prior_ql_g) < 0.05``
         (continuous attenuation rule ``d0_g = d0 * (p_upper / 0.05)``).

    When ``eb_robust=False`` (or ``3 <= n_fit < 10``), uses exact Smyth (2004)
    digamma/trigamma moment matching supporting heterogeneous gene-specific df.
    """
    n_genes = s2_ql.size
    fit_ok = fit_mask & np.isfinite(s2_ql) & (s2_ql > 0.0) & np.isfinite(df_resid_g) & (df_resid_g >= 1.0)
    n_fit = int(np.sum(fit_ok))
    if n_fit < 3:
        return 0.0, np.zeros(n_genes, dtype=np.float64), np.ones(n_genes, dtype=np.float64)

    z_fit = np.log(np.maximum(s2_ql[fit_ok], 1e-12)) - trend[fit_ok]
    df_fit = df_resid_g[fit_ok]
    d0_min = 0.1
    d0_max = float(d0_cap)

    if eb_robust and n_fit >= 10:
        p_lo, p_hi = winsor_tail_p
        # Exact Winsorized log-F moment matching on common df (non-boundary fit genes share df_base)
        d_ref = float(np.median(df_fit))
        q_lo = float(np.quantile(z_fit, p_lo))
        q_hi = float(np.quantile(z_fit, 1.0 - p_hi))
        z_win = np.clip(z_fit, q_lo, q_hi)
        emp_var = float(np.var(z_win, ddof=1))
        emp_mean = float(np.mean(z_win))

        m_min, v_min = _winsorized_log_f_moments(d_ref, d0_min, p_lo, p_hi)
        m_max, v_max = _winsorized_log_f_moments(d_ref, d0_max, p_lo, p_hi)

        if emp_var <= v_max:
            d0_global = d0_max
            exp_mean = m_max
        elif emp_var >= v_min:
            d0_global = d0_min
            exp_mean = m_min
        else:
            lo_l = math.log(d0_min)
            hi_l = math.log(d0_max)
            exp_mean = 0.5 * (m_min + m_max)
            for _ in range(44):
                mid_l = 0.5 * (lo_l + hi_l)
                mid_d = math.exp(mid_l)
                m_mid, v_mid = _winsorized_log_f_moments(d_ref, mid_d, p_lo, p_hi)
                exp_mean = m_mid
                if v_mid > emp_var:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
                if hi_l - lo_l <= 1e-10:
                    break
            d0_global = math.exp(0.5 * (lo_l + hi_l))
            exp_mean, _ = _winsorized_log_f_moments(d_ref, d0_global, p_lo, p_hi)

        log_s0 = emp_mean - exp_mean
    else:
        half_d = 0.5 * df_fit
        e_fit = z_fit - _digamma_np(half_d) + np.log(half_d)
        mean_e = float(np.mean(e_fit))
        var_e = float(np.var(e_fit, ddof=1))
        exp_var = float(np.mean(_trigamma_np(half_d)))
        excess_var = var_e - exp_var

        trig_min = float(_trigamma_np(0.5 * d0_min))
        trig_max = float(_trigamma_np(0.5 * d0_max))
        if excess_var <= trig_max:
            d0_global = d0_max
        elif excess_var >= trig_min:
            d0_global = d0_min
        else:
            lo_l = math.log(d0_min)
            hi_l = math.log(d0_max)
            for _ in range(52):
                mid_l = 0.5 * (lo_l + hi_l)
                mid_d = math.exp(mid_l)
                if float(_trigamma_np(0.5 * mid_d)) > excess_var:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
            d0_global = math.exp(0.5 * (lo_l + hi_l))

        half_d0 = 0.5 * d0_global
        log_s0 = mean_e + float(_digamma_np(half_d0)) - math.log(half_d0)

    s0_rel = float(np.clip(math.exp(np.clip(log_s0, -20.0, 20.0)), 0.01, 100.0))
    prior_ql = np.exp(np.clip(trend, -20.0, 20.0)) * s0_rel
    d0_vec = np.full(n_genes, d0_global, dtype=np.float64)

    if eb_robust and d0_global > 0.0:
        ratio = s2_ql / np.maximum(prior_ql, 1e-12)
        valid_r = np.isfinite(ratio) & np.isfinite(df_resid_g) & (df_resid_g >= 1.0)
        if np.any(valid_r):
            p_upper = np.asarray(f_sf(ratio[valid_r], df_resid_g[valid_r], d0_global), dtype=np.float64)
            hyper_sub = np.isfinite(p_upper) & (p_upper < 0.05)
            if np.any(hyper_sub):
                idx_h = np.flatnonzero(valid_r)[hyper_sub]
                d0_vec[idx_h] = d0_global * np.clip(p_upper[hyper_sub] / 0.05, 0.0, 1.0)

    return float(d0_global), d0_vec, prior_ql


# ---------------------------------------------------------------------------
# Main Public Entry Point
# ---------------------------------------------------------------------------


def run_ql_deviance_de(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    log_offset: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    c_huber: float = 2.5,
    allow_underdispersion: bool = True,
    eb_mode: str = "two_sided",
    eb_trend: bool = True,
    eb_robust: bool = True,
    underdisp_floor: float = 0.05,
    fdr_method: str = "bh",
    use_sample_weights: bool = True,
    max_iter: int = 25,
    tol: float = 1e-6,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, Any]:
    """Run the QuickMAFFS v1.1 Sandwich-Moderated Quasi-Deviance F-Test (QL-HC2).

    Designed for unclustered small-N and spectral-count proteomics / count assays.
    Clustered or donor-replicated designs are not supported here; use
    ``quickmaffs.run_de(..., clusters=...)`` for clustered designs.

    Parameters
    ----------
    counts : ndarray of shape (G, N)
        Nonnegative finite count matrix (genes/proteins by samples).
    X : ndarray of shape (N, F)
        Full-rank design matrix with ``N > rank(X)``.
    contrast : ndarray of shape (F,)
        Nonzero linear contrast vector ``c`` testing ``H_0: c^T beta = 0``.
        Arbitrary full-rank contrasts are supported with exact GL(F) and
        contrast-unit scaling invariance.
    log_offset : ndarray of shape (N,) or (G, N), optional
        Log exposure offsets. If ``None``, computed via
        ``np.log(dispersion_unbiased_size_factors(counts))``.
    groups : ndarray of shape (N,), optional
        Optional group labels passed to the base QuickMAFFS dispersion estimator
        and used for group-specific NB dispersion profiling.
    c_huber : float, default=2.5
        Huber tuning constant for base QuickMAFFS dispersion & HC2 estimation.
    allow_underdispersion : bool, default=True
        If ``True``, allows sub-Poisson quasi-dispersion above the smooth
        low-mean quantization floor ``max(underdisp_floor, 1/(1+(mean_mu/2)^2))``.
        If ``False``, enforces a strict Poisson floor ``s2_ql_post >= 1.0``.
    eb_mode : {'two_sided', 'upward_safe'}, default='two_sided'
        Empirical Bayes quasi-dispersion moderation mode.
    eb_trend : bool, default=True
        Fit a tie-aware pure-NumPy robust LOWESS abundance trend on ``log(s2_ql)``
        vs ``log1p(mean_mu)`` using non-boundary testable genes with ``mean_mu >= 0.5``.
    eb_robust : bool, default=True
        Use exact Winsorized log-F moment matching (Phipson et al. 2016) with
        continuous per-gene upper-tail hyper-variable attenuation.
    underdisp_floor : float, default=0.05
        Asymptotic lower floor on ``s2_ql_post`` when ``allow_underdispersion=True``.
    fdr_method : {'bh', 'ihw'}, default='bh'
        Multiple-testing adjustment method (Benjamini-Hochberg or cross-fitted IHW).
        If the tested contrast is not orthogonal to the grand mean (e.g. an
        intercept-only F=1 design where marginal abundance is dependent on the
        null test statistic), ``fdr_method='ihw'`` safely falls back to BH.
    use_sample_weights : bool, default=True
        Pass sample quality weights to base QuickMAFFS fit.
    max_iter : int, default=25
        Maximum IRLS iterations for the base QuickMAFFS fit (>= 1; nested profile
        Newton-Raphson uses at least 80 iterations).
    tol : float, default=1e-6
        Convergence tolerance.
    n_threads : int, default=0
        Thread count forwarded to the native QuickMAFFS core (0 = auto).
    use_native : bool, default=True
        Use the compiled C++17 OpenMP native profile deviance & HC2 kernel
        (``quickmaffs_ql_profile_f64``) when available; falls back seamlessly to
        the exact pure-NumPy implementation if ``False`` or unavailable.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``lfc_log2`` (signed profile contrast matching
        ``p_raw``), ``se_log2``, ``lfc_huber_log2``, ``se_huber_log2``,
        ``delta_deviance``, ``s2_ql_raw``, ``s2_ql_post``, ``f_stat``,
        ``df_eff``, ``p_raw``, ``q_fdr``, ``testable``, ``converged``, ``phi``,
        ``eb_d0``, ``eb_d0_global``, and ``base_result``.
    """
    # --- Strict input validation ---
    Y = _as_real_array(counts, "counts")
    if Y.ndim != 2:
        raise ValueError(f"counts must be a 2D array (G, N), got shape {Y.shape}.")
    n_genes, n_samples = Y.shape
    if n_samples == 0:
        raise ValueError("counts must have at least one sample (N > 0).")
    if not np.all(np.isfinite(Y)) or np.any(Y < 0.0):
        raise ValueError("counts must be finite and nonnegative.")

    X_arr = _as_real_array(X, "X")
    if X_arr.ndim != 2 or X_arr.shape[0] != n_samples or X_arr.shape[1] == 0:
        raise ValueError(
            f"X must be a 2D array of shape ({n_samples}, F) with F >= 1, got {X_arr.shape}."
        )
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Design matrix X must contain only finite values.")
    f_dim = X_arr.shape[1]

    c_arr = _as_real_array(contrast, "contrast")
    if c_arr.ndim != 1 or c_arr.shape[0] != f_dim:
        raise ValueError(f"contrast must be a 1D vector of length {f_dim}, got shape {c_arr.shape}.")
    if not np.all(np.isfinite(c_arr)) or float(np.max(np.abs(c_arr))) == 0.0:
        raise ValueError("contrast must be finite and nonzero.")

    # Validate full-rank X, N > rank(X), and construct GL(F)- & unit-invariant bases
    Q_full, Q_null, rank_x, alpha_c, X_eq, c_canon_eq = _build_nested_orthonormal_bases(X_arr, c_arr)

    groups_clean = None
    if groups is not None:
        groups_clean = _validate_unit_ids(groups, "groups")
        if groups_clean.shape != (n_samples,):
            raise ValueError(f"groups length ({groups_clean.shape[0]}) must match N={n_samples}.")

    if not isinstance(eb_mode, str) or eb_mode not in ("two_sided", "upward_safe"):
        raise ValueError(f"eb_mode must be 'two_sided' or 'upward_safe', got {eb_mode!r}.")
    for b_name, b_val in (
        ("allow_underdispersion", allow_underdispersion),
        ("eb_trend", eb_trend),
        ("eb_robust", eb_robust),
        ("use_sample_weights", use_sample_weights),
        ("use_native", use_native),
    ):
        if not isinstance(b_val, (bool, np.bool_)):
            raise TypeError(f"{b_name} must be a bool, got {type(b_val).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    eb_trend = bool(eb_trend)
    eb_robust = bool(eb_robust)
    use_sample_weights = bool(use_sample_weights)
    use_native = bool(use_native)

    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "ihw"):
        raise ValueError(f"fdr_method must be 'bh' or 'ihw', got {fdr_method!r}.")

    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}.")
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")

    if isinstance(underdisp_floor, (bool, np.bool_)) or not isinstance(
        underdisp_floor, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"underdisp_floor must be a float in (0, 1], got {underdisp_floor!r}.")
    ufloor = float(underdisp_floor)
    if not np.isfinite(ufloor) or not (0.0 < ufloor <= 1.0):
        raise ValueError(f"underdisp_floor must be strictly in (0, 1], got {underdisp_floor!r}.")

    sf_auto = None
    off_1d_equiv: np.ndarray | None = None
    if log_offset is None:
        sf_auto = dispersion_unbiased_size_factors(Y)
        log_sf = np.log(sf_auto)
        log_sf -= float(np.mean(log_sf))
        off_arr = log_sf
        off_1d_equiv = log_sf
        O_mat = np.broadcast_to(log_sf[None, :], (n_genes, n_samples))
    else:
        off_arr = _as_real_array(log_offset, "log_offset")
        if off_arr.shape == (n_samples,):
            if not np.all(np.isfinite(off_arr)):
                raise ValueError("log_offset must contain only finite values.")
            off_1d_equiv = off_arr
            O_mat = np.broadcast_to(off_arr[None, :], (n_genes, n_samples))
        elif off_arr.shape == (n_genes, n_samples):
            if not np.all(np.isfinite(off_arr)):
                raise ValueError("log_offset must contain only finite values.")
            O_mat = off_arr
            if n_genes > 0 and bool(np.all(off_arr == off_arr[0:1, :])):
                off_1d_equiv = off_arr[0]
        else:
            raise ValueError(
                f"log_offset must have shape ({n_samples},) or ({n_genes}, {n_samples}), "
                f"got {off_arr.shape}."
            )

    # Graceful empty-gene return
    if n_genes == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        return {
            "lfc_log2": empty_f.copy(),
            "se_log2": empty_f.copy(),
            "lfc_huber_log2": empty_f.copy(),
            "se_huber_log2": empty_f.copy(),
            "delta_deviance": empty_f.copy(),
            "s2_ql_raw": empty_f.copy(),
            "s2_ql_post": empty_f.copy(),
            "f_stat": empty_f.copy(),
            "df_eff": empty_f.copy(),
            "p_raw": empty_f.copy(),
            "q_fdr": empty_f.copy(),
            "testable": empty_b.copy(),
            "converged": empty_b.copy(),
            "phi": empty_f.copy(),
            "eb_d0": empty_f.copy(),
            "eb_d0_global": 0.0,
            "base_result": None,
        }

    # --- Step 1: Base QuickMAFFS Fit in Canonical Unit-Predictor Coordinates ---
    # Passing (X_eq, c_canon_eq) guarantees exact GL(F) & contrast-unit invariance!
    base = fit_huber_nb_glm(
        counts=Y,
        X=X_eq,
        log_offset=off_arr,
        contrast=c_canon_eq,
        groups=groups_clean,
        clusters=None,
        c_huber=float(c_huber),
        use_sample_weights=use_sample_weights,
        max_iter=int(max_iter),
        tol=tol_f,
        allow_underdispersion=allow_underdispersion,
        eb_mode=eb_mode,
        n_threads=int(n_threads),
    )

    phi_group = np.asarray(base["phi_group"], dtype=np.float64)
    if phi_group.ndim == 2:
        phi_valid = np.all(np.isfinite(phi_group), axis=1)
        phi_group_safe = np.where(np.isfinite(phi_group) & (phi_group > 0.0), phi_group, 0.0)
        phi_g = np.median(phi_group_safe, axis=1)
    else:
        phi_valid = np.isfinite(phi_group.reshape(n_genes))
        phi_group_safe = np.where(
            np.isfinite(phi_group.reshape(n_genes)) & (phi_group.reshape(n_genes) > 0.0),
            phi_group.reshape(n_genes),
            0.0,
        )[:, None]
        phi_g = phi_group_safe[:, 0]

    lfc_huber_canon = np.asarray(base["lfc_log2"], dtype=np.float64).copy()
    se_huber_canon = np.asarray(base["se_log2"], dtype=np.float64).copy()
    df_base = np.asarray(base["df_eff"], dtype=np.float64).copy()

    # --- Step 2: Exact Recession-Cone Analysis & Stabilized NB Profile Deviance ---
    has_pos_count = np.any(Y > 0.0, axis=1)
    testable = np.asarray(base["testable"], dtype=bool) & has_pos_count & phi_valid
    boundary_mask, df_resid_g, has_boundary, is_contrast_sep = _analyze_all_boundaries(
        Y, Q_full, testable
    )

    # Empirical-Bayes stabilization of per-group NB dispersion toward cohort group median
    # (Lun, Chen & Smyth 2016): prevents small-N gene-wise phi collapse AND ensures gene-level
    # dispersion heterogeneity remains visible in s2_ql_raw for Smyth EB & GOF diagnostics.
    eb_phi_mask = testable & (~has_boundary) & (~is_contrast_sep) & (df_resid_g >= 1.0)
    if int(np.sum(eb_phi_mask)) >= 10:
        g_med_phi = np.median(phi_group_safe[eb_phi_mask], axis=0)
        df_w_phi = np.where(df_resid_g >= 1.0, df_resid_g, 0.0)[:, None]
        phi_group_prof = (df_w_phi * phi_group_safe + 20.0 * g_med_phi[None, :]) / (df_w_phi + 20.0)
    else:
        phi_group_prof = phi_group_safe

    if groups_clean is not None and phi_group_prof.shape[1] > 1:
        phi_profile_mat = phi_group_prof[:, groups_clean]
        phi_eff_g = np.mean(phi_profile_mat, axis=1)
    else:
        phi_eff_g = np.median(phi_group_prof, axis=1)
        phi_profile_mat = phi_eff_g[:, None]

    delta_dev = np.zeros(n_genes, dtype=np.float64)
    dev_full = np.full(n_genes, np.nan, dtype=np.float64)
    s2_pearson = np.full(n_genes, np.nan, dtype=np.float64)
    mean_mu = np.zeros(n_genes, dtype=np.float64)
    sum_mu_info = np.zeros(n_genes, dtype=np.float64)
    sum_y_info = np.sum(np.where(~boundary_mask, Y, 0.0), axis=1)
    lfc_profile_canon = np.full(n_genes, np.nan, dtype=np.float64)
    converged = np.zeros(n_genes, dtype=bool)
    r_hc2_prof = np.full(n_genes, np.nan, dtype=np.float64)
    v_model_prof = np.full(n_genes, np.nan, dtype=np.float64)
    df_hc2_prof = np.full(n_genes, np.nan, dtype=np.float64)
    df_hc2_null = np.full(n_genes, np.nan, dtype=np.float64)

    inv_ln2 = 1.0 / math.log(2.0)
    test_idx = np.flatnonzero(testable)
    if test_idx.size > 0:
        Y_t = Y[test_idx]
        bmask_t = boundary_mask[test_idx]
        csep_t = is_contrast_sep[test_idx]
        df_t = df_resid_g[test_idx]
        prof_max_iter = max(int(max_iter), 80)
        prof_tol = min(tol_f, 1e-12)

        if use_native and has_core_symbol("quickmaffs_ql_profile_v2_f64"):
            off_in = off_1d_equiv if off_1d_equiv is not None else O_mat[test_idx]
            phi_in = (
                phi_profile_mat[test_idx, 0]
                if phi_profile_mat.shape[1] == 1
                else phi_profile_mat[test_idx]
            )
            nat = ql_profile_v2_native(
                Y_t,
                Q_full,
                Q_null if f_dim > 1 else None,
                off_in,
                phi_in,
                bmask_t,
                csep_t,
                df_t,
                max_iter=prof_max_iter,
                tol=prof_tol,
                n_threads=int(n_threads),
            )
            prof_ok_t = nat["converged"]
            converged[test_idx] = prof_ok_t
            delta_dev[test_idx] = nat["delta_dev"]
            dev_full[test_idx] = nat["dev_full"]
            s2_pearson[test_idx] = nat["s2_pearson"]
            mean_mu[test_idx] = nat["mean_mu"]
            sum_mu_info[test_idx] = nat["sum_mu_info"]
            lfc_mle = nat["lfc_mle"]
            r_hc2_prof[test_idx] = nat["r_hc2_prof"]
            v_model_prof[test_idx] = nat["v_model_prof"]
            df_hc2_prof[test_idx] = nat["df_hc2_prof"]
            df_hc2_null[test_idx] = nat["df_hc2_null"]
        else:
            O_t = np.ascontiguousarray(O_mat[test_idx])
            phi_t = phi_profile_mat[test_idx]

            # Fit null model first in orthonormal basis Q_null
            gamma_null, mu_null_t, dev_null_t, conv_null_t = _fit_nb_irls_orthonormal(
                Y_t, Q_null, O_t, phi_t, max_iter=prof_max_iter, tol=prof_tol
            )

            # Embed null fit into Q_full = [Q_null, u_dir] as guaranteed feasible warm start
            k_null = Q_null.shape[1]
            gamma_warm = np.zeros((test_idx.size, f_dim), dtype=np.float64)
            if k_null > 0:
                gamma_warm[:, :k_null] = gamma_null
                eta_warm = O_t + gamma_null @ Q_null.T
            else:
                eta_warm = O_t

            gamma_full, mu_full_t, dev_full_t, conv_full_t = _fit_nb_irls_orthonormal(
                Y_t,
                Q_full,
                O_t,
                phi_t,
                eta_init_alt=eta_warm,
                gamma_init_alt=gamma_warm,
                max_iter=prof_max_iter,
                tol=prof_tol,
            )

            prof_ok_t = conv_null_t & conv_full_t & np.isfinite(dev_null_t) & np.isfinite(dev_full_t)
            converged[test_idx] = prof_ok_t

            delta_dev[test_idx] = np.where(prof_ok_t, np.maximum(dev_null_t - dev_full_t, 0.0), np.nan)
            dev_full[test_idx] = np.where(prof_ok_t, dev_full_t, np.nan)
            mean_mu[test_idx] = np.mean(mu_full_t, axis=1)
            sum_mu_info[test_idx] = np.sum(np.where(~bmask_t, mu_full_t, 0.0), axis=1)
            lfc_mle = gamma_full[:, -1] * inv_ln2

            # Exact overflow-safe NB Pearson statistic on informative (non-boundary) rows using Lun & Smyth df_g
            resid_full, _, _, _ = _nb_score_and_weight_np(Y_t, mu_full_t, phi_t)
            safe_mu_p = np.where(mu_full_t > 1e-300, mu_full_t, 1.0)
            pear_terms = np.where(
                (~bmask_t) & (mu_full_t > 1e-300),
                ((Y_t - mu_full_t) / safe_mu_p) * resid_full,
                0.0,
            )
            has_df_t = df_t >= 1.0
            s2_pearson[test_idx] = np.where(
                has_df_t, np.sum(pear_terms, axis=1) / np.where(has_df_t, df_t, 1.0), np.nan
            )

            # Profile-matched unmoderated HC2 sandwich ratio & mean-decoupled null-weighted df_quasi
            r_h, v_m, df_h, df_n = _profile_hc2_variance_and_df_v2(
                Y_t, mu_full_t, mu_null_t, phi_t, Q_full, bmask_t, csep_t
            )
            r_hc2_prof[test_idx] = r_h
            v_model_prof[test_idx] = v_m
            df_hc2_prof[test_idx] = df_h
            df_hc2_null[test_idx] = df_n

        # Signed profile contrast in canonical unit-predictor log2 units:
        # for finite non-contrast-separated genes, gamma_full[:, -1] / ln(2) is the exact MLE!
        # For contrast-separated empty-arm genes (where MLE -> +/-inf), retain finite Firth
        # magnitude from base while verifying sign matches gamma_full[:, -1].
        lfc_sep_finite = np.where(
            np.isfinite(lfc_huber_canon[test_idx]) & (lfc_huber_canon[test_idx] != 0.0),
            np.copysign(np.abs(lfc_huber_canon[test_idx]), np.where(lfc_mle != 0.0, lfc_mle, lfc_huber_canon[test_idx])),
            lfc_mle,
        )
        lfc_profile_canon[test_idx] = np.where(csep_t, lfc_sep_finite, lfc_mle)

        # Withhold inference on any gene whose profile fit failed numerically
        if not np.all(prof_ok_t):
            testable[test_idx[~prof_ok_t]] = False

    # --- Step 3: Unbiased Dispersion-Calibrated Quasi-Dispersion & Exact Winsorized log-F EB ---
    # Smooth convex blend from exact unbiased Pearson (at phi -> 0, avoiding small-mean deviance
    # upward bias) to exact NB deviance (at high phi >= 0.15, avoiding high-phi Pearson collapse),
    # eliminating the upward bias of pointwise max(s2_pearson, s2_dev).
    has_df = df_resid_g >= 1.0
    s2_dev = np.where(has_df, dev_full / np.where(has_df, df_resid_g, 1.0), np.nan)
    phi_r2 = (phi_eff_g / 0.10) ** 2
    w_nb = phi_r2 / (1.0 + phi_r2)
    s2_blend = (1.0 - w_nb) * s2_pearson + w_nb * s2_dev
    s2_ql_raw = np.full(n_genes, np.nan, dtype=np.float64)
    has_raw_s2 = testable & has_df & np.isfinite(s2_blend)
    if np.any(has_raw_s2):
        s2_ql_raw[has_raw_s2] = np.maximum(s2_blend[has_raw_s2], 1e-4)

    # Keep boundary/separated genes strictly out of EB prior and trend training
    eb_base = testable & (~has_boundary) & (~is_contrast_sep) & np.isfinite(s2_ql_raw) & has_df
    eb_hi = eb_base & (mean_mu >= 0.5)
    if int(np.sum(eb_hi)) >= 20:
        eb_fit_mask = eb_hi
    elif int(np.sum(eb_base)) >= 3:
        eb_fit_mask = eb_base
    else:
        eb_fit_mask = np.zeros(n_genes, dtype=bool)

    x_abund = np.log1p(np.maximum(mean_mu, 0.0))
    if eb_trend and int(np.sum(eb_fit_mask)) >= 20:
        trend_all = _lowess_trend_pure(
            x_abund[eb_fit_mask],
            np.log(s2_ql_raw[eb_fit_mask]),
            x_abund,
        )
    else:
        trend_all = np.zeros(n_genes, dtype=np.float64)

    d0_global, d0_vec, prior_ql = _smyth_eb_robust(
        s2_ql_raw,
        trend_all,
        eb_fit_mask,
        df_resid_g,
        eb_robust=eb_robust,
        winsor_tail_p=(0.05, 0.10),
        d0_cap=50.0,
    )

    # Posterior quasi-dispersion using gene-specific informative df_resid_g (including df_g == 0 -> pure prior)
    df_eff_raw = np.where(has_df, df_resid_g, 0.0)
    s2_safe = np.where(np.isfinite(s2_ql_raw), s2_ql_raw, prior_ql)
    denom_eb = df_eff_raw + d0_vec
    can_mod = testable & (denom_eb > 0.0)
    posterior_sym = np.where(
        can_mod,
        (df_eff_raw * s2_safe + d0_vec * prior_ql) / np.where(can_mod, denom_eb, 1.0),
        np.nan,
    )

    if eb_mode == "two_sided":
        s2_ql_post = posterior_sym
        df_ql_post = np.where(can_mod, denom_eb, np.nan)
    else:
        # Upward-safe moderation: pull below-prior variances up, never shrink above-prior down,
        # and only add prior df when the prior actually participates (conservative baseline df_g).
        use_prior = np.isfinite(s2_ql_raw) & (posterior_sym >= s2_ql_raw)
        no_raw = (~has_df) & (d0_vec > 0.0)
        s2_ql_post = np.where(use_prior | no_raw, posterior_sym, s2_ql_raw)
        df_ql_post = np.where(use_prior | no_raw, denom_eb, df_eff_raw)

    # Active-row total expected count floor M_{I_g} = sum_{i in I_g} mu_{gi}
    if not allow_underdispersion:
        s2_ql_post = np.maximum(s2_ql_post, 1.0)
    else:
        eff_floor = np.maximum(
            ufloor,
            np.minimum(1.0, prior_ql) / (1.0 + (sum_mu_info / 4.0) ** 2),
        )
        s2_ql_post = np.maximum(s2_ql_post, eff_floor)

    # --- Step 4: Mean-Decoupled Profile-HC2 Sandwich Guard & Gamma-Shape Law (v2, zero pm_b) ---
    # 4a. Non-contrast-separated genes: evaluate profile-HC2 with mean-decoupled null-weighted
    #   Satterthwaite df_quasi (w_i^{(0)} = mu_i^{(0)} / (1 + phi_i * mu_i^{(0)})), retaining
    #   full Behrens-Fisher heteroskedasticity protection via structural imbalance attenuation
    #   and empirical upper-F tail attenuation when r_hc2 / prior_ql lies in the upper F tail.
    valid_prof_sand = (
        testable
        & (~is_contrast_sep)
        & np.isfinite(r_hc2_prof)
        & np.isfinite(v_model_prof)
        & (v_model_prof > 0.0)
        & np.isfinite(df_hc2_null)
        & (df_hc2_null > 0.0)
    )

    r_prof_vec = np.full(n_genes, np.nan, dtype=np.float64)
    df_prof_vec = np.full(n_genes, np.nan, dtype=np.float64)
    if np.any(valid_prof_sand):
        # Cohort prior goodness-of-fit weight: under Smyth's unimodal Inverse-Gamma prior
        # s2_g / prior_g ~ F(df_g, d0), log(s2_g) - trend is strictly left-skewed (r_skew < 1)
        # and P(p_var < 0.005) == 0.005. Heavy right-tail contamination (e.g. a 5-30% mixed-
        # dispersion heteroskedastic subpopulation) violates both, smoothly attenuating HC2
        # prior-df borrowing without affecting homogeneous/unimodal cohorts.
        bf_w_prior = 1.0
        n_eb_gof = int(np.sum(eb_fit_mask))
        if n_eb_gof >= 100 and d0_global > 0.0:
            s2_eb = s2_ql_raw[eb_fit_mask]
            pr_eb = np.maximum(prior_ql[eb_fit_mask], 1e-12)
            df_eb = np.maximum(df_resid_g[eb_fit_mask], 1.0)
            p_var_eb = _f_sf_safe(s2_eb / pr_eb, df_eb, d0_global, n_threads=int(n_threads))
            pi_005 = float(np.mean(p_var_eb < 0.005))
            z_res_eb = np.log(s2_eb) - trend_all[eb_fit_mask]
            q10, q50, q90 = np.percentile(z_res_eb, [10.0, 50.0, 90.0])
            r_skew = float((q90 - q50) / max(q50 - q10, 1e-6))
            w_tail = float(np.clip((0.024 - pi_005) / 0.012, 0.0, 1.0))
            w_skew = float(np.clip((1.12 - r_skew) / 0.17, 0.0, 1.0))
            bf_w_prior = w_tail * w_skew

        d_h = df_hc2_null[valid_prof_sand]
        r_raw_p = r_hc2_prof[valid_prof_sand]
        d0_p = np.where(np.isfinite(d0_vec[valid_prof_sand]), d0_vec[valid_prof_sand], 0.0)
        df_res_p = np.maximum(df_resid_g[valid_prof_sand], 1.0)
        bf_frac = np.clip(d_h / df_res_p, 0.0, 1.0)
        bf_w_struct = np.clip((bf_frac - 0.45) / 0.35, 0.0, 1.0) ** 2
        if d0_global > 0.0:
            ratio_hc2 = r_raw_p / np.maximum(prior_ql[valid_prof_sand], 1e-12)
            p_upper_hc2 = _f_sf_safe(ratio_hc2, d_h, d0_global, n_threads=int(n_threads))
            bf_w_emp = np.where(
                np.isfinite(p_upper_hc2),
                np.clip(p_upper_hc2 / 0.05, 0.0, 1.0),
                1.0,
            )
        else:
            bf_w_emp = np.ones_like(d_h)
        bf_w = bf_w_struct * bf_w_emp * bf_w_prior
        r_sym = (d_h * r_raw_p + d0_p * prior_ql[valid_prof_sand]) / np.maximum(d_h + d0_p, 1e-12)
        if eb_mode == "upward_safe":
            r_prof_mod = np.maximum(r_raw_p, r_sym)
            df_prof_vec[valid_prof_sand] = d_h
        else:
            r_prof_mod = np.maximum(r_sym, (1.0 - bf_w) * r_raw_p)
            df_prof_vec[valid_prof_sand] = d_h + bf_w * d0_p
        r_prof_vec[valid_prof_sand] = r_prof_mod

    denom = s2_ql_post.copy()
    df_eff = df_ql_post.copy()

    # 4b. Finite-sample Gamma-Poisson log-link kurtosis & df law (all testable genes):
    t_idx_all = np.flatnonzero(testable)
    if t_idx_all.size > 0:
        u_dir = Q_full[:, -1]
        u_energy = float(np.dot(u_dir, u_dir))
        if groups_clean is not None and phi_group_safe.shape[1] > 1:
            n_grp = phi_group_safe.shape[1]
            grp_counts = np.bincount(groups_clean, minlength=n_grp).astype(np.float64)
            if np.any(eb_base):
                grp_prior = np.median(phi_group_safe[eb_base], axis=0)
            else:
                grp_prior = np.median(phi_group_safe[t_idx_all], axis=0)
            phi_eff_arm = np.maximum(phi_group_safe[t_idx_all], grp_prior[None, :])
            k_shape_all = np.min(
                grp_counts[None, :] / np.maximum(phi_eff_arm, 1e-4),
                axis=1,
            )
            mu_eff_g = np.maximum(mean_mu[t_idx_all], 0.1)
            k_arm_min = np.min(
                grp_counts[None, :] / np.maximum(phi_eff_arm + 1.0 / mu_eff_g[:, None], 1e-4),
                axis=1,
            )
        else:
            arm_sizes = []
            for side in (np.maximum(u_dir, 0.0), np.maximum(-u_dir, 0.0)):
                se2 = float(np.dot(side, side))
                if se2 > 1e-12 * u_energy:
                    arm_sizes.append((float(np.sum(side)) ** 2) / se2)
            small_arm = min(arm_sizes) if arm_sizes else float(n_samples) * 0.5
            phi_prior_all = (
                float(np.median(phi_g[eb_base]))
                if np.any(eb_base)
                else float(np.median(phi_g[t_idx_all]))
            )
            phi_eff_all = np.maximum(phi_g[t_idx_all], phi_prior_all)
            k_shape_all = small_arm / np.maximum(phi_eff_all, 1e-4)
            k_arm_min = k_shape_all

        # Smooth exact Gamma-log kurtosis scaling for k < 100.0 (completely inactive on SpC where k >> 100)
        small_k = k_shape_all < 100.0
        if np.any(small_k):
            ref_100 = 100.0 * float(_trigamma_np(100.0))
            sk_idx = t_idx_all[small_k]
            k_val = np.maximum(k_shape_all[small_k], 0.25)
            kurt_scale = np.maximum(1.0, (k_val * _trigamma_np(k_val)) / ref_100)
            denom[sk_idx] = denom[sk_idx] * kurt_scale
            # Smooth df cap when biological dispersion creates heavy Gamma tails (k < 20)
            k_df_mask = k_val < 20.0
            if np.any(k_df_mask):
                kd_idx = sk_idx[k_df_mask]
                kv_d = k_val[k_df_mask]
                k_df = np.maximum(k_arm_min[small_k][k_df_mask], 0.25)
                df_kurt_cap = np.where(kv_d < 5.0, np.maximum(1.0, 1.5 * k_df), 4.0 + 3.0 * kv_d)
                df_eff[kd_idx] = np.minimum(df_eff[kd_idx], df_kurt_cap)
                very_heavy = (kv_d < 5.0) & np.isfinite(df_base[kd_idx]) & (df_base[kd_idx] > 0.0)
                if np.any(very_heavy):
                    vh_idx = kd_idx[very_heavy]
                    df_eff[vh_idx] = np.minimum(df_eff[vh_idx], df_base[vh_idx])

    # --- Exact F-Test & Final Unified Testable Mask ---
    f_stat = np.full(n_genes, np.nan, dtype=np.float64)
    p_raw = np.full(n_genes, np.nan, dtype=np.float64)

    final_ok = (
        testable
        & np.isfinite(delta_dev)
        & np.isfinite(denom)
        & (denom > 0.0)
        & np.isfinite(df_eff)
        & (df_eff > 0.0)
    )
    ok_idx = np.flatnonzero(final_ok)
    if ok_idx.size > 0:
        d_ok = delta_dev[ok_idx]
        # Exact worst-case p-value across QL, contrast-active small-count lattice guard, and
        # profile-HC2 (strictly GL(F)-invariant, monotone non-decreasing in underdisp_floor,
        # and smooth in Y on interior faces with exact Lun & Smyth 2017 recession-cone df).
        kurt_mult = np.ones(n_genes, dtype=np.float64)
        kurt_mult[ok_idx] = np.maximum(denom[ok_idx] / np.maximum(s2_ql_post[ok_idx], 1e-300), 1.0)
        f_ok = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(denom[ok_idx], 1e-300))
        p_ok = _f_sf_safe(f_ok, 1.0, df_eff[ok_idx], n_threads=int(n_threads))
        df_win = df_eff[ok_idx].copy()
        f_win = f_ok.copy()
        den_win = denom[ok_idx].copy()

        # Contrast-active small-count lattice & continuity guard when allow_underdispersion=True:
        # restricts strictly to samples participating in the tested contrast (|u_dir_i| > 0, so
        # orthogonal nuisance arms never switch off the guard) and guards both tiny total count
        # S_act < 16 AND binary/sub-unit per-sample lattice splits (mu_act <= 1 at any N, e.g.
        # 8v8 [0]*8|[1]*8 where integer lattice variance >= mu*(1-mu) forbids sub-Poisson s2).
        if allow_underdispersion:
            u_dir_act = Q_full[:, -1]
            u_max_act = float(np.max(np.abs(u_dir_act)))
            act_cols = np.abs(u_dir_act) > 1e-12 * max(u_max_act, 1e-300)
            n_act = max(float(np.sum(act_cols)), 1.0)
            Y_act = Y[ok_idx][:, act_cols]
            s_y = np.sum(Y_act, axis=1)
            mu_act = s_y / n_act
            q_bin = np.sum(Y_act * Y_act, axis=1) / np.maximum(s_y, 1e-12)
            t_win = np.clip((s_y - 10.0) / 6.0, 0.0, 1.0)
            win_16 = 1.0 - 3.0 * t_win * t_win + 2.0 * t_win * t_win * t_win
            w_s = (1.0 / (1.0 + (s_y / 5.9) ** 4)) * win_16
            # Binary {0,1} lattice floor: when all positive contrast-active counts are 1
            # (q_bin = sum(Y^2)/sum(Y) == 1) and mu_act <= 0.5, integer lattice variance
            # forbids sub-Poisson s2 at ANY sample size N (e.g. 8v8 [0]*8|[1]*8).
            t_lat = np.clip((mu_act - 0.50) / 0.15, 0.0, 1.0)
            win_lat = 1.0 - 3.0 * t_lat * t_lat + 2.0 * t_lat * t_lat * t_lat
            t_bin = np.clip((q_bin - 1.0) / 0.35, 0.0, 1.0)
            win_bin = 1.0 - 3.0 * t_bin * t_bin + 2.0 * t_bin * t_bin * t_bin
            w_lat = 0.85 * win_lat * win_bin
            w_guard = np.maximum(w_s, w_lat)
            has_sc = w_guard > 0.0
            if np.any(has_sc):
                si = np.flatnonzero(has_sc)
                gi = ok_idx[si]
                dd_cc = (
                    np.maximum(
                        np.sqrt(np.maximum(d_ok[si], 0.0))
                        - 0.72 * w_s[si] / np.sqrt(np.maximum(s_y[si], 1.0)),
                        0.0,
                    )
                    ** 2
                )
                den_sc = np.maximum(s2_ql_post[gi], w_guard[si]) * kurt_mult[gi]
                f_sc = np.where(dd_cc <= 0.0, 0.0, dd_cc / np.maximum(den_sc, 1e-300))
                p_sc = _f_sf_safe(f_sc, 1.0, df_eff[gi], n_threads=int(n_threads))
                take_sc = p_sc > p_ok[si]
                if np.any(take_sc):
                    sel = si[take_sc]
                    p_ok[sel] = p_sc[take_sc]
                    f_win[sel] = f_sc[take_sc]
                    den_win[sel] = den_sc[take_sc]

        pm_p = valid_prof_sand[ok_idx] & np.isfinite(r_prof_vec[ok_idx]) & (r_prof_vec[ok_idx] > 0.0)
        if np.any(pm_p):
            idx_p = ok_idx[pm_p]
            den_p = r_prof_vec[idx_p] * kurt_mult[idx_p]
            df_p = np.minimum(df_prof_vec[idx_p], df_eff[idx_p])
            f_p = np.where(d_ok[pm_p] <= 0.0, 0.0, d_ok[pm_p] / np.maximum(den_p, 1e-300))
            p_p = _f_sf_safe(f_p, 1.0, df_p, n_threads=int(n_threads))
            take_p = p_p > p_ok[pm_p]
            if np.any(take_p):
                sel = np.flatnonzero(pm_p)[take_p]
                p_ok[sel] = p_p[take_p]
                f_win[sel] = f_p[take_p]
                df_win[sel] = df_p[take_p]
                den_win[sel] = den_p[take_p]

        f_stat[ok_idx] = f_win
        df_eff[ok_idx] = df_win
        denom[ok_idx] = den_win
        p_ok = np.where(d_ok <= 0.0, 1.0, p_ok)
        p_ok = np.clip(p_ok, 0.0, 1.0)
        p_raw[ok_idx] = p_ok
        bad_p = ~np.isfinite(p_ok)
        if np.any(bad_p):
            final_ok[ok_idx[bad_p]] = False

    testable = final_ok

    # Restore original contrast magnitude ONLY for reported effect sizes and SEs
    with np.errstate(over="ignore", invalid="ignore"):
        lfc_out = lfc_profile_canon * alpha_c
        se_prof_canon = np.where(
            np.isfinite(v_model_prof) & (v_model_prof > 0.0) & np.isfinite(denom) & (denom > 0.0),
            np.sqrt(v_model_prof * denom) * inv_ln2,
            se_huber_canon,
        )
        se_out = np.where(is_contrast_sep, se_huber_canon * alpha_c, se_prof_canon * alpha_c)
        lfc_huber_out = lfc_huber_canon * alpha_c
        se_huber_out = se_huber_canon * alpha_c

    # Cleanly mark all untestable rows consistently
    untest = ~testable
    if np.any(untest):
        delta_dev[untest] = 0.0
        s2_ql_raw[untest] = np.nan
        s2_ql_post[untest] = np.nan
        df_eff[untest] = np.nan
        d0_vec[untest] = np.nan
        f_stat[untest] = np.nan
        p_raw[untest] = np.nan
        lfc_out[untest] = np.nan
        se_out[untest] = np.nan

    # --- Multiple-Testing FDR Adjustment ---
    # Verify abundance independence for automatic IHW: marginal abundance is valid only
    # when the constant vector 1_N lies in col(Q_null) (i.e. tested contrast does not
    # directly test the overall abundance / intercept level).
    ones_n = np.ones(n_samples, dtype=np.float64)
    if Q_null.shape[1] > 0:
        ones_resid = ones_n - Q_null @ (Q_null.T @ ones_n)
        abund_independent = float(np.linalg.norm(ones_resid)) <= 1e-8 * math.sqrt(float(n_samples))
    else:
        abund_independent = False

    if fdr_method == "ihw" and abund_independent:
        if sf_auto is not None:
            cov_ihw = independent_abundance_covariate(Y, size_factors=sf_auto)
        elif off_1d_equiv is not None:
            off_c = off_1d_equiv - float(np.mean(off_1d_equiv))
            sf_eff = np.exp(np.clip(off_c, -700.0, 700.0))
            cov_ihw = independent_abundance_covariate(Y, size_factors=sf_eff)
        else:
            off_shift = off_arr - float(np.mean(off_arr))
            if float(np.max(np.abs(off_shift))) < 500.0:
                norm_mean = np.mean(Y * np.exp(-off_shift), axis=1)
                cov_ihw = np.log1p(np.maximum(norm_mean, 0.0))
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_y = np.where(Y > 0.0, np.log(np.where(Y > 0.0, Y, 1.0)) - off_shift, -np.inf)
                max_l = np.max(log_y, axis=1)
                has_pos = np.isfinite(max_l)
                cov_ihw = np.full(n_genes, -np.inf, dtype=np.float64)
                if np.any(has_pos):
                    cov_ihw[has_pos] = max_l[has_pos] + np.log(
                        np.mean(np.exp(log_y[has_pos] - max_l[has_pos, None]), axis=1)
                    )
                if np.any(~has_pos):
                    floor_cov = float(np.min(cov_ihw[has_pos])) - 1.0 if np.any(has_pos) else -1.0
                    cov_ihw[~has_pos] = floor_cov
        q_fdr = ihw_adjust(p_raw, cov_ihw, testable=testable)["q_ihw"]
    else:
        q_fdr = bh_adjust(p_raw)

    return {
        "lfc_log2": lfc_out,
        "se_log2": se_out,
        "lfc_huber_log2": lfc_huber_out,
        "se_huber_log2": se_huber_out,
        "delta_deviance": delta_dev,
        "s2_ql_raw": s2_ql_raw,
        "s2_ql_post": s2_ql_post,
        "f_stat": f_stat,
        "df_eff": df_eff,
        "p_raw": p_raw,
        "q_fdr": q_fdr,
        "testable": testable,
        "converged": converged,
        "phi": phi_g,
        "eb_d0": d0_vec,
        "eb_d0_global": float(d0_global),
        "base_result": base,
    }
