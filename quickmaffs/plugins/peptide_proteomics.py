"""Peptide-to-Protein Huber Summarizer & Mixture MNAR+MCAR Left-Censored Tobit-EB Proteomics.

Pure NumPy + stdlib ``math`` + existing ``quickmaffs`` helpers (ZERO SciPy dependency).

Implements two QuickMAFFS v1.2 proteomics primitives:
1. ``summarize_peptides_huber``:
   - MSstats/MaxLFQ-style Huberized additive model per protein:
     ``y_{k, i} = alpha_k + mu_i + eps_{k, i}``, eliminating missing-peptide dropout
     artifacts that distort raw sum-of-areas aggregation.
   - Detects disconnected bipartite peptide-sample graphs via BFS, retains the largest
     connected component (with peptide-order-invariant tie-breaking), and masks runs in
     disconnected components to ``NaN`` (reported in ``n_disconnected_runs_masked``) so
     unidentifiable relative levels between non-overlapping peptide sets are never fabricated.
   - Uses exact ``min(K, N) x min(K, N)`` Schur-complement Laplacian solves inside
     bounded-influence Huber IRLS with DF-corrected MAD scale, restoring overall abundance
     on the original log2 scale.
2. ``run_tobit_mnar_de``:
   - Step 1 (Part 2: observed both-arms proteins): delegates to ``run_tmt_plex_proteomics``
     (C++-accelerated adaptive Huber + HC3/HC2 + trended robust Smyth EB).
   - Step 2 (one-arm absent & partial-dropout singleton-arm proteins): runs a unified
     Mixture MNAR+MCAR Left-Censored Tobit EM with exact stratum-wise profile likelihood
     ratio test (LRT) against ``F(1, df_obs + df_prior)`` for both pure one-arm absent
     (``0 vs m``, ``m >= 3``) and singleton-arm partial-dropout (``1 vs m``, ``m >= 3``)
     patterns:
     ``P(miss_j | mu_j, sigma) = p_mcar + (1 - p_mcar) * Phi((L_j - mu_j) / sigma)``.
   - Empirically estimates ``p_mcar`` from the top 25% most abundant proteins when
     ``p_mcar="auto"``, enforces exact ``GL(F)`` & contrast-unit invariance via unit-scaled
     SVD/projector orthonormalization and ``binary_contrast_arm``, verifies exact null-subspace
     equality with block strata, guards against below-LOD noise via a strict zero-excess check,
     and supports both ``"bh"`` and ``"ihw"`` FDR control.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any, Sequence

import numpy as np

from .._design import binary_contrast_arm, explicit_intercept
from .._identifiers import _validate_bool_mask, factor_ids
from .._special import norm_sf as _norm_sf_special
from ..exact_inference import (
    DonorEvidence,
    gh_mnar_loglik_eval,
    gh_mnar_newton_batch,
    gh_mnar_null_fisher_native,
    has_exact_native,
    has_exact_symbol,
)
from ..ihw import ihw_adjust
from ..inference import bh_adjust
from ..multicontrast import f_sf
from ..native_backend import (
    has_core_symbol,
    precursor_huber_native,
    tobit_em_1d_batch_native,
)
from ..scale import _hsm_sorted, _shortest_fraction_width, mode_center_log2
from .cross_cohort import (
    _digamma_np,
    _estimate_stratified_interaction_var,
    _eval_2d_ak_eb_surface,
    _extract_binary_strata_design,
    _fit_2d_ak_eb_surface,
    _is_full_binary_contrast,
    _lowess_1d_trend,
    _mix_log_f_winsor_moments,
    _obs_svd_basis,
    _pava_nonincreasing,
    _phipson_arm_attenuation,
    _phipson_tail_ratio,
    _smyth_eb_parameters_pure,
    _smyth_eb_robust,
    _two_sided_student_p,
    run_tmt_plex_proteomics,
)

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Internal Input Validation & Exact Normal Tail Primitives (Zero SciPy)
# ---------------------------------------------------------------------------


def _as_real_2d_float(raw: Any, name: str) -> np.ndarray:
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not be a masked array.")
    if hasattr(raw, "tocsr") and hasattr(raw, "toarray") and getattr(raw, "ndim", None) == 2:
        arr = np.asarray(raw.toarray())
    else:
        arr = np.asarray(raw)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not boolean.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex.")
    if not (np.issubdtype(arr.dtype, np.number) or arr.size == 0):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {out.shape}.")
    return out


def _as_real_1d_float(raw: Any, name: str) -> np.ndarray:
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not be a masked array.")
    arr = np.asarray(raw)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not boolean.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex.")
    if not (np.issubdtype(arr.dtype, np.number) or arr.size == 0):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}.")
    return out


def _safe_median(x: np.ndarray) -> float:
    """Overflow-safe 1D median (handles even-length averages near float64 max)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return float("nan")
    peak = float(np.max(np.abs(arr)))
    if peak > 1e150:
        return 2.0 * float(np.median(0.5 * arr))
    return float(np.median(arr))


def _safe_nanmedian_axis(mat: np.ndarray, axis: int) -> np.ndarray:
    """Overflow-safe nanmedian along axis (handles values near float64 max)."""
    fin = np.isfinite(mat)
    if not np.any(fin):
        return np.full(mat.shape[1 - axis], np.nan, dtype=np.float64)
    peak = float(np.max(np.abs(mat[fin])))
    if peak > 1e150:
        return 2.0 * np.nanmedian(0.5 * mat, axis=axis)
    return np.nanmedian(mat, axis=axis)


def _sigmoid_vec(eta: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic sigmoid 1 / (1 + exp(-eta))."""
    z = np.asarray(eta, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0.0
    if np.any(pos):
        zp = np.minimum(z[pos], 500.0)
        out[pos] = 1.0 / (1.0 + np.exp(-zp))
    neg = ~pos
    if np.any(neg):
        zn = np.maximum(z[neg], -500.0)
        ez = np.exp(zn)
        out[neg] = ez / (1.0 + ez)
    return out


def _laplace_mills_cf(t: np.ndarray) -> np.ndarray:
    """Evaluate cf(t) = 1/(t + 2/(t + 3/(t + ...))) so R(t) = 1/(t + cf(t)) for t >= 8."""
    cf = np.zeros_like(t, dtype=np.float64)
    for k in range(24, 0, -1):
        cf = float(k) / (t + cf)
    return cf


def _norm_log_cdf(z: np.ndarray | float) -> np.ndarray:
    """Overflow/underflow-safe log standard normal CDF ``log Phi(z)`` (zero SciPy).

    Uses Laplace's continued fraction for the Mills ratio at ``z < -8`` (achieving
    ``< 1e-14`` accuracy down to arbitrary deep negative tails such as ``z = -50``),
    exact ``log(0.5 * erfc(-z / sqrt(2)))`` on ``[-8, 4]``, and cancellation-free
    ``log1p(-0.5 * erfc(z / sqrt(2)))`` for ``z > 4``.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    orig_shape = z_arr.shape
    zf = np.atleast_1d(z_arr).ravel()
    out = np.empty(zf.size, dtype=np.float64)

    nan_m = np.isnan(zf)
    pos_inf = np.isposinf(zf)
    neg_inf = np.isneginf(zf)
    out[nan_m] = np.nan
    out[pos_inf] = 0.0
    out[neg_inf] = -np.inf

    fin = ~(nan_m | pos_inf | neg_inf)
    if np.any(fin):
        deep = fin & (zf < -8.0)
        if np.any(deep):
            t = -zf[deep]
            cf = _laplace_mills_cf(t)
            with np.errstate(over="ignore"):
                out[deep] = -0.5 * t * t - _HALF_LOG_2PI - np.log(t + cf)

        mid = fin & (zf >= -8.0) & (zf <= 4.0)
        if np.any(mid):
            out[mid] = np.fromiter(
                (math.log(0.5 * math.erfc(-float(v) * _INV_SQRT_2)) for v in zf[mid]),
                dtype=np.float64,
                count=int(np.sum(mid)),
            )

        hi = fin & (zf > 4.0)
        if np.any(hi):
            out[hi] = np.fromiter(
                (math.log1p(-0.5 * math.erfc(float(v) * _INV_SQRT_2)) for v in zf[hi]),
                dtype=np.float64,
                count=int(np.sum(hi)),
            )

    return out.reshape(orig_shape)


def _inv_mills_lower(z: np.ndarray | float) -> np.ndarray:
    """Overflow/underflow-safe lower-tail inverse Mills ratio ``phi(z) / Phi(z)`` (zero SciPy).

    Equals ``-E[Z | Z <= z]`` for ``Z ~ N(0, 1)``. Uses Laplace's continued fraction
    ``phi(-t) / Phi(-t) = t + cf(t)`` for ``z < -8`` (exact to ``< 1e-14`` at ``z = -50``),
    direct ratio on ``[-8, 35]``, and ``phi(z)`` for ``z > 35``.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    orig_shape = z_arr.shape
    zf = np.atleast_1d(z_arr).ravel()
    out = np.empty(zf.size, dtype=np.float64)

    nan_m = np.isnan(zf)
    pos_inf = np.isposinf(zf)
    neg_inf = np.isneginf(zf)
    out[nan_m] = np.nan
    out[pos_inf] = 0.0
    out[neg_inf] = np.inf

    fin = ~(nan_m | pos_inf | neg_inf)
    if np.any(fin):
        deep = fin & (zf < -8.0)
        if np.any(deep):
            t = -zf[deep]
            out[deep] = t + _laplace_mills_cf(t)

        mid = fin & (zf >= -8.0) & (zf <= 35.0)
        if np.any(mid):
            zm = zf[mid]
            cdf_m = np.fromiter(
                (0.5 * math.erfc(-float(v) * _INV_SQRT_2) for v in zm),
                dtype=np.float64,
                count=zm.size,
            )
            out[mid] = (_INV_SQRT_2PI * np.exp(-0.5 * zm * zm)) / cdf_m

        hi = fin & (zf > 35.0)
        if np.any(hi):
            zh = zf[hi]
            out[hi] = np.where(zh > 40.0, 0.0, _INV_SQRT_2PI * np.exp(-0.5 * zh * zh))

    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Part 2A: Huber Additive Peptide-to-Protein Summarizer
# ---------------------------------------------------------------------------


def _largest_bipartite_component(
    Y_sub: np.ndarray,
    obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Find the largest connected component of the (K, N) peptide-sample incidence graph.

    Returns ``(kept_peptides, kept_samples, n_disconnected_runs_masked)``.
    Ties between disconnected components are broken deterministically and peptide-order-
    invariantly by ``(n_samples, n_obs, n_peptides, median_intensity, -first_sample_idx)``.
    """
    K, N = obs.shape
    pep_obs_cnt = np.sum(obs, axis=1)
    samp_obs_cnt = np.sum(obs, axis=0)
    total_obs_runs = int(np.sum(samp_obs_cnt > 0))
    if total_obs_runs == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), 0

    obs_peps = np.flatnonzero(pep_obs_cnt > 0)
    obs_samps = np.flatnonzero(samp_obs_cnt > 0)
    if obs_peps.size == 1 or obs_samps.size == 1:
        return obs_peps, obs_samps, 0

    pep_neighbors = [np.flatnonzero(obs[k]) for k in range(K)]
    samp_neighbors = [np.flatnonzero(obs[:, j]) for j in range(N)]

    visited_p = np.zeros(K, dtype=bool)
    visited_s = np.zeros(N, dtype=bool)
    components: list[tuple[np.ndarray, np.ndarray, int]] = []

    for p0 in obs_peps:
        if visited_p[p0]:
            continue
        comp_p: list[int] = [int(p0)]
        comp_s: list[int] = []
        visited_p[p0] = True
        q: deque[tuple[bool, int]] = deque([(True, int(p0))])
        n_edges = 0
        while q:
            is_pep, node = q.popleft()
            if is_pep:
                nbrs = pep_neighbors[node]
                n_edges += int(nbrs.size)
                for s_idx in nbrs:
                    si = int(s_idx)
                    if not visited_s[si]:
                        visited_s[si] = True
                        comp_s.append(si)
                        q.append((False, si))
            else:
                for p_idx in samp_neighbors[node]:
                    pi = int(p_idx)
                    if not visited_p[pi]:
                        visited_p[pi] = True
                        comp_p.append(pi)
                        q.append((True, pi))
        components.append(
            (np.sort(np.asarray(comp_p, dtype=np.intp)), np.sort(np.asarray(comp_s, dtype=np.intp)), n_edges)
        )

    if len(components) == 1:
        return components[0][0], components[0][1], 0

    best_key: tuple[int, int, int, float, int] | None = None
    best_comp = components[0]
    for cp, cs, n_e in components:
        sub_y = Y_sub[np.ix_(cp, cs)]
        sub_m = obs[np.ix_(cp, cs)]
        med_y = _safe_median(sub_y[sub_m])
        key = (int(cs.size), int(n_e), int(cp.size), med_y, -int(cs[0]))
        if best_key is None or key > best_key:
            best_key = key
            best_comp = (cp, cs, n_e)

    n_disc = total_obs_runs - int(best_comp[1].size)
    return best_comp[0], best_comp[1], int(n_disc)


def _solve_additive_wls(
    Y_shift: np.ndarray,
    W: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact weighted least squares for ``y_{k, i} = alpha_k + mu_i`` on a connected graph.

    Eliminates the larger dimension via exact Schur complement so the linear solve has
    size ``min(K, N) x min(K, N)``, with a rank-1 gauge term enforcing ``sum(mu) == 0``.
    """
    K, N = Y_shift.shape
    WY = W * Y_shift
    d_alpha = np.sum(W, axis=1)
    d_mu = np.sum(W, axis=0)
    r_alpha = np.sum(WY, axis=1)
    r_mu = np.sum(WY, axis=0)

    if N <= K:
        inv_da = 1.0 / np.maximum(d_alpha, 1e-300)
        W_scaled = W * inv_da[:, None]
        L_off = -(W.T @ W_scaled)
        L_off = 0.5 * (L_off + L_off.T)
        np.fill_diagonal(L_off, 0.0)
        L = L_off.copy()
        np.fill_diagonal(L, -np.sum(L_off, axis=1))
        if K * N * N <= 1_000_000:
            diff_y = Y_shift[:, :, None] - Y_shift[:, None, :]
            rhs = np.einsum("ki,kj,kij->i", W_scaled, W, diff_y)
        else:
            rhs = np.sum(W_scaled * (Y_shift * (d_alpha[:, None] - W) - (r_alpha[:, None] - WY)), axis=0)
        reg = max(float(np.trace(L)) / float(N), 1e-12)
        L_reg = L + (reg / float(N)) * np.ones((N, N), dtype=np.float64)
        try:
            mu = np.linalg.solve(L_reg, rhs)
        except np.linalg.LinAlgError:
            mu = np.linalg.lstsq(L_reg, rhs, rcond=None)[0]
        mu = mu - float(np.mean(mu))
        alpha = (r_alpha - W @ mu) * inv_da
        return alpha, mu

    inv_dm = 1.0 / np.maximum(d_mu, 1e-300)
    W_scaled = W * inv_dm[None, :]
    L_off = -(W @ W_scaled.T)
    L_off = 0.5 * (L_off + L_off.T)
    np.fill_diagonal(L_off, 0.0)
    L_a = L_off.copy()
    np.fill_diagonal(L_a, -np.sum(L_off, axis=1))
    if N * K * K <= 1_000_000:
        diff_y = Y_shift[:, None, :] - Y_shift[None, :, :]
        rhs_a = np.einsum("aj,bj,abj->a", W_scaled, W, diff_y)
    else:
        rhs_a = np.sum(W_scaled * (Y_shift * (d_mu[None, :] - W) - (r_mu[None, :] - WY)), axis=1)
    reg = max(float(np.trace(L_a)) / float(K), 1e-12)
    L_reg = L_a + (reg / float(K)) * np.ones((K, K), dtype=np.float64)
    try:
        alpha = np.linalg.solve(L_reg, rhs_a)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(L_reg, rhs_a, rcond=None)[0]
    mu = (r_mu - W.T @ alpha) * inv_dm
    mu_mean = float(np.mean(mu))
    mu = mu - mu_mean
    alpha = alpha + mu_mean
    return alpha, mu


def _huber_kappa2(c_huber: float) -> float:
    """Exact Gaussian consistency factor E[psi_c(Z)^2] for Huber M-scale (1.0 when c == inf)."""
    if math.isinf(c_huber) or c_huber > 38.0:
        return 1.0
    if c_huber < 1e-3:
        k2 = c_huber * c_huber * (1.0 - (2.0 / 3.0) * _INV_SQRT_2PI * c_huber)
    else:
        k2 = (
            math.erf(c_huber * _INV_SQRT_2)
            - 2.0 * c_huber * _INV_SQRT_2PI * math.exp(-0.5 * c_huber * c_huber)
            + c_huber * c_huber * math.erfc(c_huber * _INV_SQRT_2)
        )
    return k2 if k2 > 0.0 else float(np.finfo(np.float64).tiny)


def _unweighted_laplacian_pinv(
    obs_sub: np.ndarray,
    kept_s: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray | None:
    """Exact Schur-complement Laplacian pseudoinverse on multi-run peptides (unweighted or weighted).

    Single-run peptides (row degree < 2) contribute identically zero to the Schur complement
    ``L = D_mu - W^T D_alpha^{-1} W`` and are excluded so they cannot manufacture fake precision.
    """
    n_c = int(kept_s.size)
    if n_c <= 1:
        return None
    M_c = obs_sub[:, kept_s]
    row_deg = np.sum(M_c, axis=1)
    multi = row_deg >= 2
    if not np.any(multi):
        return None
    if weights is not None:
        om = np.asarray(weights, dtype=np.float64)[multi]
        om = np.where(np.isfinite(om) & (om > 0.0), om, 1.0)
        om_med = float(np.median(om))
        if om_med > 0.0:
            om = np.clip(om / om_med, 0.20, 5.0)
        W = np.where(M_c[multi], om[:, None], 0.0)
        d_alpha = np.sum(W, axis=1)
    else:
        W = M_c[multi].astype(np.float64)
        d_alpha = row_deg[multi].astype(np.float64)
    inv_da = 1.0 / np.maximum(d_alpha, 1e-300)
    L_off = -(W.T @ (W * inv_da[:, None]))
    L_off = 0.5 * (L_off + L_off.T)
    np.fill_diagonal(L_off, 0.0)
    L_mu = L_off.copy()
    np.fill_diagonal(L_mu, -np.sum(L_off, axis=1))
    ev, Q_l = np.linalg.eigh(L_mu)
    max_ev = float(ev[-1]) if ev.size > 0 else 0.0
    if max_ev > 0.0:
        pos_ev = ev > 1e-12 * max_ev
        L_pinv = (Q_l[:, pos_ev] / ev[pos_ev][None, :]) @ Q_l[:, pos_ev].T
    else:
        L_pinv = np.zeros((n_c, n_c), dtype=np.float64)
    L_pinv = 0.5 * (L_pinv + L_pinv.T)
    rm = np.mean(L_pinv, axis=1, keepdims=True)
    L_pinv = L_pinv - rm - rm.T + float(np.mean(rm))
    return L_pinv


def _fit_protein_huber_additive(
    Y_c: np.ndarray,
    M_c: np.ndarray,
    *,
    c_huber: float,
    max_iter: int,
    tol: float,
    compute_cov: bool = False,
) -> tuple[np.ndarray, float, float, np.ndarray | None]:
    """Fit bounded-influence Huberized additive model ``y_{k, i} = alpha_k + mu_i`` on a connected component.

    Returns ``(mu_log2, tau2, df_pep, cov_meas_c)`` where ``cov_meas_c`` is ``tau2 * L_{mu,mu}^+``
    of shape ``(N_c, N_c)`` when ``compute_cov=True`` and ``df_pep > 0`` (else ``None``).
    """
    K_c, N_c = Y_c.shape
    if K_c == 1:
        return Y_c[0].copy(), float("nan"), 0.0, None
    if N_c == 1:
        return np.array([_safe_median(Y_c[M_c[:, 0], 0])], dtype=np.float64), float("nan"), 0.0, None

    y_obs_vals = Y_c[M_c]
    y0 = _safe_median(y_obs_vals)
    Y_shift = np.where(M_c, Y_c - y0, 0.0)
    n_obs = int(y_obs_vals.size)
    df = n_obs - (K_c + N_c - 1)
    df_pep = float(df) if df > 0 else 0.0

    W = M_c.astype(np.float64)
    if df <= 0 or math.isinf(c_huber):
        alpha, mu = _solve_additive_wls(Y_shift, W)
    else:
        # Robust initialization via overflow-safe alternating median polish
        Y_nan = np.where(M_c, Y_c - y0, np.nan)
        mu = _safe_nanmedian_axis(Y_nan, axis=0)
        mu = mu - _safe_median(mu)
        alpha = np.zeros(K_c, dtype=np.float64)
        for _ in range(8):
            alpha = _safe_nanmedian_axis(Y_nan - mu[None, :], axis=1)
            mu = _safe_nanmedian_axis(Y_nan - alpha[:, None], axis=0)
            mu_med = _safe_median(mu)
            mu = mu - mu_med
            alpha = alpha + mu_med

        # Bounded-influence scale floor (IQR of centered intensities; immune to single outliers!)
        y_shift_obs = Y_shift[M_c]
        y_iqr = float(np.quantile(y_shift_obs, 0.75) - np.quantile(y_shift_obs, 0.25))
        zero_mad_sigma = 1e-12 * max(y_iqr, 1.0)

        # Huber IRLS with DF-corrected MAD scale + exact Schur-complement WLS updates
        scale_df = math.sqrt(float(n_obs) / float(df))
        prev_mu = mu.copy()
        for _it in range(max_iter):
            resid = Y_shift - alpha[:, None] - mu[None, :]
            r_obs = resid[M_c]
            r_peak = float(np.max(np.abs(r_obs)))
            if r_peak <= 1e-12:
                break
            mad = 1.4826 * _safe_median(np.abs(r_obs))
            sigma = (mad * scale_df) if mad > 0.0 else zero_mad_sigma
            u = np.abs(resid) / max(sigma, 1e-300)
            # True bounded-influence Huber weight w = c / u for u > c (no large constant floor!)
            with np.errstate(divide="ignore", invalid="ignore"):
                w_raw = np.where(u <= c_huber, 1.0, c_huber / np.maximum(u, 1e-300))
            W = np.where(M_c, np.maximum(w_raw, 1e-300), 0.0)
            alpha, mu = _solve_additive_wls(Y_shift, W)
            step = float(np.max(np.abs(mu - prev_mu)))
            prev_mu = mu.copy()
            if step <= tol:
                break

    # Restore exact original log2 scale: shift gauge to median(mu) == 0, level = y0 + median(alpha)
    mu_med = _safe_median(mu)
    mu_c = mu - mu_med
    alpha_c = alpha + mu_med
    level = y0 + _safe_median(alpha_c)
    mu_out = mu_c + level

    tau2 = float("nan")
    cov_c: np.ndarray | None = None
    if df > 0:
        resid_fin = (Y_shift - alpha[:, None] - mu[None, :])[M_c]
        if not np.all(np.isfinite(resid_fin)):
            tau2 = float("nan")
        else:
            abs_r = np.abs(resid_fin)
            r_peak_fin = float(np.max(abs_r)) if abs_r.size > 0 else 0.0
            mad_fin = _safe_median(abs_r) if abs_r.size > 0 else 0.0
            struct_zero_mad = (
                (not math.isinf(c_huber))
                and (mad_fin == 0.0)
                and (r_peak_fin > 1e-12)
                and (2 * df < n_obs)
            )
            if struct_zero_mad:
                tau2 = float("nan")
            else:
                wr = W[M_c] * resid_fin
                if not np.all(np.isfinite(wr)):
                    tau2 = float("nan")
                else:
                    max_wr = float(np.max(np.abs(wr))) if wr.size > 0 else 0.0
                    if max_wr == 0.0:
                        tau2 = 0.0
                    elif math.isfinite(max_wr):
                        z_wr = wr / max_wr
                        kappa2 = _huber_kappa2(c_huber)
                        tau2 = max_wr * (max_wr * (float(np.dot(z_wr, z_wr)) / (kappa2 * float(df))))
        if compute_cov and math.isfinite(tau2) and tau2 > 0.0:
            d_alpha = np.sum(W, axis=1)
            inv_da = 1.0 / np.maximum(d_alpha, 1e-300)
            L_off = -(W.T @ (W * inv_da[:, None]))
            L_off = 0.5 * (L_off + L_off.T)
            np.fill_diagonal(L_off, 0.0)
            L_mu = L_off.copy()
            np.fill_diagonal(L_mu, -np.sum(L_off, axis=1))
            L_pinv = np.linalg.pinv(L_mu, rcond=1e-12)
            L_pinv = 0.5 * (L_pinv + L_pinv.T)
            # Enforce exact nullspace 1 projection
            rm = np.mean(L_pinv, axis=1, keepdims=True)
            L_pinv = L_pinv - rm - rm.T + float(np.mean(rm))
            cov_c = tau2 * L_pinv

    return mu_out, tau2, df_pep, cov_c


def summarize_peptides_huber(
    log2_precursors: np.ndarray,
    protein_ids: np.ndarray | Sequence[Any],
    *,
    c_huber: float = 1.345,
    max_iter: int = 20,
    tol: float = 1e-6,
    mode_normalize: bool = False,
    use_native: bool = True,
    n_threads: int = 0,
    return_cov_meas: bool = False,
) -> dict[str, Any]:
    """MSstats/MaxLFQ-style Huberized additive peptide-to-protein summarizer (C++17 OpenMP + zero SciPy).

    Fits ``y_{k, i} = alpha_k + mu_i + eps_{k, i}`` per protein across observed precursor
    intensities to eliminate missing-peptide dropout bias and resist outlier peptides.
    Automatically detects disconnected peptide-sample bipartite components, retains only
    the largest connected component, and masks runs in disconnected components to ``NaN``
    so arbitrary unidentifiable fold-changes are never fabricated.

    Also returns exact within-protein residual variance ``tau2``, residual degrees of freedom
    ``df_pep``, and (when ``return_cov_meas=True``) run-level measurement covariance
    ``cov_meas = tau2 * L_{mu,mu}^+`` (shape ``(G, N, N)`` for ``N <= 256``, diagonal
    ``(G, N)`` fallback for ``N > 256``).
    """
    Y = _as_real_2d_float(log2_precursors, "log2_precursors")
    P, N = Y.shape

    if isinstance(c_huber, (bool, np.bool_, str, bytes)):
        raise ValueError(f"c_huber must be a positive float or inf, got {c_huber!r}.")
    try:
        c_val = float(c_huber)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"c_huber must be a positive float or inf, got {c_huber!r}.") from exc
    if math.isnan(c_val) or c_val <= 0.0:
        raise ValueError(f"c_huber must be > 0 or inf, got {c_huber!r}.")

    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    max_iter_i = int(max_iter)

    if isinstance(tol, (bool, np.bool_, str, bytes)):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
    try:
        tol_f = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.") from exc
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")

    if not isinstance(mode_normalize, (bool, np.bool_)):
        raise ValueError(f"mode_normalize must be a bool, got {mode_normalize!r}.")
    if not isinstance(use_native, (bool, np.bool_)):
        raise ValueError(f"use_native must be a bool, got {use_native!r}.")
    if not isinstance(return_cov_meas, (bool, np.bool_)):
        raise ValueError(f"return_cov_meas must be a bool, got {return_cov_meas!r}.")
    if isinstance(n_threads, (bool, np.bool_)) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 0:
        raise ValueError(f"n_threads must be an integer >= 0, got {n_threads!r}.")
    n_threads_i = int(n_threads)

    # Fast path for pure non-empty string sequences / arrays (exact parity with factor_ids)
    fast_factored = False
    if (
        isinstance(protein_ids, np.ndarray)
        and (not isinstance(protein_ids, np.ma.MaskedArray))
        and protein_ids.ndim == 1
        and protein_ids.dtype.kind in ("U", "S")
    ):
        if protein_ids.size != P:
            raise ValueError(f"protein_ids length ({protein_ids.size}) must match log2_precursors rows ({P}).")
        empty_tok = b"" if protein_ids.dtype.kind == "S" else ""
        if P > 0 and np.any(np.char.strip(protein_ids) == empty_tok):
            raise ValueError("protein_ids must not contain empty or whitespace-only string identifiers.")
        unique_prots, inv = np.unique(protein_ids, return_inverse=True)
        fast_factored = True
    elif isinstance(protein_ids, (list, tuple)) or (
        isinstance(protein_ids, np.ndarray)
        and (not isinstance(protein_ids, np.ma.MaskedArray))
        and protein_ids.ndim == 1
        and protein_ids.dtype == object
    ):
        seq_p = protein_ids.tolist() if isinstance(protein_ids, np.ndarray) else protein_ids
        if len(seq_p) == P and P > 0 and all((type(s) is str and len(s) > 0 and not s.isspace()) for s in seq_p):
            uniq_sorted = sorted(set(seq_p))
            lut = {k: i for i, k in enumerate(uniq_sorted)}
            unique_prots = np.asarray(uniq_sorted)
            inv = np.fromiter((lut[s] for s in seq_p), dtype=np.int64, count=P)
            fast_factored = True
    if not fast_factored:
        unique_prots, inv = factor_ids(protein_ids, "protein_ids")
        if inv.size != P:
            raise ValueError(f"protein_ids length ({inv.size}) must match log2_precursors rows ({P}).")

    G = int(unique_prots.size)
    n_pep = np.bincount(inv, minlength=G).astype(np.int64) if G > 0 else np.zeros(0, dtype=np.int64)

    if G == 0 or N == 0:
        out_empty: dict[str, Any] = {
            "protein_ids": unique_prots,
            "log2_abundance": np.full((G, N), np.nan, dtype=np.float64),
            "tau2": np.full(G, np.nan, dtype=np.float64),
            "df_pep": np.zeros(G, dtype=np.float64),
            "n_peptides": n_pep,
            "n_peptides_used": np.zeros(G, dtype=np.int64),
            "n_disconnected_runs_masked": np.zeros(G, dtype=np.int64),
            "mode_shifts": np.zeros(N, dtype=np.float64),
        }
        if return_cov_meas:
            cov_is_full = N <= 256
            out_empty["cov_meas"] = (
                np.zeros((G, N, N), dtype=np.float64) if cov_is_full else np.zeros((G, N), dtype=np.float64)
            )
            out_empty["cov_meas_is_full"] = cov_is_full
        return out_empty

    # Group precursor indices by protein in O(P log P)
    order = np.argsort(inv, kind="mergesort").astype(np.int64, copy=False)
    prot_offsets = np.empty(G + 1, dtype=np.int64)
    prot_offsets[0] = 0
    np.cumsum(n_pep, out=prot_offsets[1:])

    cov_meas: np.ndarray | None = None
    cov_is_full = N <= 256

    if bool(use_native) and has_core_symbol("quickmaffs_precursor_huber_f64"):
        nat = precursor_huber_native(
            Y,
            prot_offsets,
            order,
            c_huber=c_val,
            max_iter=max_iter_i,
            tol=tol_f,
            compute_cov_meas=bool(return_cov_meas),
            n_threads=n_threads_i,
        )
        M_prot = np.asarray(nat["log2_abundance"], dtype=np.float64)
        tau2_arr = np.asarray(nat["tau2"], dtype=np.float64)
        df_pep_arr = np.asarray(nat["df_pep"], dtype=np.float64)
        n_pep_used = np.asarray(nat["n_peptides_used"], dtype=np.int64)
        n_disc = np.asarray(nat["n_disconnected_runs_masked"], dtype=np.int64)
        if return_cov_meas:
            cov_meas = np.asarray(nat["cov_meas"], dtype=np.float64)
            cov_is_full = bool(nat["cov_meas_is_full"])
    else:
        M_prot = np.full((G, N), np.nan, dtype=np.float64)
        tau2_arr = np.full(G, np.nan, dtype=np.float64)
        df_pep_arr = np.zeros(G, dtype=np.float64)
        n_pep_used = np.zeros(G, dtype=np.int64)
        n_disc = np.zeros(G, dtype=np.int64)
        if return_cov_meas:
            cov_meas = (
                np.zeros((G, N, N), dtype=np.float64) if cov_is_full else np.zeros((G, N), dtype=np.float64)
            )

        for p_id in range(G):
            start = int(prot_offsets[p_id])
            stop = int(prot_offsets[p_id + 1])
            if stop <= start:
                continue
            rows = order[start:stop]
            Y_sub = Y[rows]
            obs_sub = np.isfinite(Y_sub)
            if not np.any(obs_sub):
                continue

            kept_p, kept_s, disc_cnt = _largest_bipartite_component(Y_sub, obs_sub)
            n_pep_used[p_id] = int(kept_p.size)
            n_disc[p_id] = int(disc_cnt)
            if kept_p.size == 0 or kept_s.size == 0:
                continue

            Y_c = Y_sub[np.ix_(kept_p, kept_s)]
            M_c = obs_sub[np.ix_(kept_p, kept_s)]
            mu_c, t2_g, df_g, cov_c = _fit_protein_huber_additive(
                Y_c,
                M_c,
                c_huber=c_val,
                max_iter=max_iter_i,
                tol=tol_f,
                compute_cov=bool(return_cov_meas),
            )
            M_prot[p_id, kept_s] = mu_c
            tau2_arr[p_id] = t2_g
            df_pep_arr[p_id] = df_g
            if return_cov_meas and cov_c is not None and cov_meas is not None:
                if cov_is_full:
                    cov_meas[p_id][np.ix_(kept_s, kept_s)] = cov_c
                else:
                    cov_meas[p_id, kept_s] = np.diag(cov_c)

    mode_shifts = np.zeros(N, dtype=np.float64)
    if mode_normalize:
        M_before = M_prot
        M_prot = mode_center_log2(M_before)
        fin_m = np.isfinite(M_before) & np.isfinite(M_prot)
        for j in range(N):
            idx_j = np.flatnonzero(fin_m[:, j])
            if idx_j.size > 0:
                mode_shifts[j] = float(M_before[idx_j[0], j] - M_prot[idx_j[0], j])

    out: dict[str, Any] = {
        "protein_ids": unique_prots,
        "log2_abundance": M_prot,
        "tau2": tau2_arr,
        "df_pep": df_pep_arr,
        "n_peptides": n_pep,
        "n_peptides_used": n_pep_used,
        "n_disconnected_runs_masked": n_disc,
        "mode_shifts": mode_shifts,
    }
    if return_cov_meas and cov_meas is not None:
        out["cov_meas"] = cov_meas
        out["cov_meas_is_full"] = cov_is_full
    return out


# ---------------------------------------------------------------------------
# Part 2B: Mixture MNAR+MCAR Left-Censored Tobit-EB Differential Expression
# ---------------------------------------------------------------------------


def _reduce_design_invariant(
    X: np.ndarray,
    contrast: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """GL(F)- and contrast-scale-invariant SVD reduction returning (Q_full, Q_null, w_dual_u, c_q_u, c_scale).

    Normalizes ``contrast`` by ``c_scale = max(|contrast|)`` before SVD and estimability checks so
    arbitrary contrast rescalings (from ``1e-150`` to ``1e+160``) never alter eligibility or overflow.
    """
    N, F = X.shape
    if N < 2 or F < 1:
        raise ValueError(f"X must have shape (N >= 2, F >= 1), got {X.shape}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")
    if contrast.shape != (F,):
        raise ValueError(f"contrast length ({contrast.shape[0]}) must match X columns ({F}).")
    if not np.all(np.isfinite(contrast)):
        raise ValueError("contrast must contain only finite values.")
    c_scale = float(np.max(np.abs(contrast)))
    if not (math.isfinite(c_scale) and c_scale > 0.0):
        raise ValueError("contrast must be a non-zero vector.")
    c_unit = contrast.astype(np.float64, copy=True) / c_scale

    # Handle implicit intercepts cleanly before column centering
    X_c, c_c, _ = explicit_intercept(X.astype(np.float64, copy=True), c_unit)
    X_c = X_c.astype(np.float64, copy=True)
    c_c = c_c.astype(np.float64, copy=True)

    col_ptp = np.ptp(X_c, axis=0)
    const_cols = np.flatnonzero((col_ptp == 0.0) & (np.abs(X_c[0]) > 0.0))
    if const_cols.size > 0:
        j0 = int(const_cols[0])
        val0 = float(X_c[0, j0])
        for j in range(F):
            if j == j0 or col_ptp[j] == 0.0:
                continue
            mu_j = float(np.mean(X_c[:, j]))
            if mu_j != 0.0:
                ratio = mu_j / val0
                X_c[:, j] -= ratio * X_c[:, j0]
                c_c[j] -= ratio * c_c[j0]

    col_rms = np.sqrt(np.mean(X_c * X_c, axis=0))
    # Reject ANY strictly nonzero contrast weight on an identically zero column
    zero_cols = col_rms == 0.0
    if np.any(zero_cols) and np.any(c_c[zero_cols] != 0.0):
        raise ValueError("contrast is not estimable in the row space of X.")

    scale = np.where(col_rms > 0.0, col_rms, 1.0)
    X_eq = X_c / scale[None, :]
    c_eq = c_c / scale

    c_eq_peak = float(np.max(np.abs(c_eq)))
    if not (math.isfinite(c_eq_peak) and c_eq_peak > 0.0):
        raise ValueError("contrast is not estimable in the row space of X.")
    c_eq_norm = c_eq_peak * float(np.linalg.norm(c_eq / c_eq_peak))

    u, s, vt = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s.max(initial=0.0))
    if s_max <= 0.0:
        raise ValueError("X has numerical rank 0.")
    tol = s_max * max(N, F) * np.finfo(np.float64).eps
    keep = s > tol
    r = int(np.sum(keep))
    if r == 0:
        raise ValueError("X has numerical rank 0.")

    Q_full = u[:, keep]  # (N, r)
    s_k = s[keep]
    v_k = vt[keep]  # (r, F)
    vc = v_k @ c_eq
    proj_c = v_k.T @ vc
    if float(np.linalg.norm(proj_c - c_eq)) > 1e-6 * c_eq_norm:
        raise ValueError("contrast is not estimable in the row space of X.")

    c_q_u = vc / s_k  # unit-scaled dual coordinates in Q_full
    w_dual_u = Q_full @ c_q_u

    if r > 1:
        cq_peak = float(np.max(np.abs(c_q_u)))
        c_dir = (c_q_u / cq_peak) / float(np.linalg.norm(c_q_u / cq_peak))
        _, _, vt_c = np.linalg.svd(c_dir[None, :], full_matrices=True)
        Q_null = Q_full @ vt_c[1:, :].T  # (N, r - 1), orthonormal
    else:
        Q_null = np.zeros((N, 0), dtype=np.float64)

    return Q_full, Q_null, w_dual_u, c_q_u, c_scale


def _extract_binary_strata(
    Q_full: np.ndarray,
    Q_null: np.ndarray,
    w_dual_u: np.ndarray,
    c_q_u: np.ndarray,
    c_scale: float,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Verify strict unstratified or block-stratified binary two-arm contrast (GL(F)-invariant).

    Requires exact equality between ``col(Q_null)`` and the discrete stratum indicator subspace
    (``n_strata == Q_null.shape[1] >= 1``) so numeric linear covariates (e.g. ``z in {0, 1, 2}``)
    are never silently replaced with unrestricted stratum means.

    Returns ``(is_binary_two_arm, case_mask, ctrl_mask, strata, n_strata, contrast_unit)``.
    """
    N = Q_full.shape[0]
    empty_b = np.zeros(N, dtype=bool)
    empty_s = np.zeros(N, dtype=np.int64)

    # Require at least an intercept / stratum nuisance subspace (r >= 2)
    r_null = int(Q_null.shape[1])
    if r_null < 1:
        return False, empty_b, empty_b, empty_s, 0, 0.0

    pos_w_sum = float(np.sum(w_dual_u[w_dual_u > 0.0]))
    neg_w_sum = float(-np.sum(w_dual_u[w_dual_u < 0.0]))
    bin_arm = None
    if pos_w_sum > 0.0 and math.isfinite(pos_w_sum):
        bin_arm = binary_contrast_arm(Q_full, c_q_u / pos_w_sum)
    if bin_arm is None and neg_w_sum > 0.0 and math.isfinite(neg_w_sum):
        bin_arm = binary_contrast_arm(Q_full, -c_q_u / neg_w_sum)
    if bin_arm is None:
        bin_arm = binary_contrast_arm(Q_full, c_q_u)
    if bin_arm is None:
        return False, empty_b, empty_b, empty_s, 0, 0.0

    # Derive strata invariantly from the orthogonal projector P_null = Q_null @ Q_null.T
    P_null = Q_null @ Q_null.T
    diag_p = np.diag(P_null)
    strata = np.full(N, -1, dtype=np.int64)
    n_strata = 0
    for i in range(N):
        if strata[i] >= 0:
            continue
        d2 = diag_p[i] + diag_p - 2.0 * P_null[i]
        same = (strata < 0) & (d2 <= 1e-12)
        strata[same] = n_strata
        n_strata += 1

    # Strict subspace-equality check: span(stratum indicators) == col(Q_null) iff n_strata == r_null
    # (rejects e.g. linear nuisance z in {0, 1, 2} where r_null == 2 but n_strata == 3!)
    if n_strata != r_null:
        return False, empty_b, empty_b, empty_s, 0, 0.0

    # Verify w_dual_u is strictly collinear with the stratified two-arm Mantel-Haenszel weights
    w_strat = np.zeros(N, dtype=np.float64)
    for s in range(n_strata):
        sm1 = (strata == s) & (bin_arm > 0.5)
        sm0 = (strata == s) & (bin_arm <= 0.5)
        n1_s = int(np.sum(sm1))
        n0_s = int(np.sum(sm0))
        if n1_s > 0 and n0_s > 0:
            h_s = (float(n1_s) * float(n0_s)) / float(n1_s + n0_s)
            w_strat[sm1] = h_s / float(n1_s)
            w_strat[sm0] = -h_s / float(n0_s)

    ws_norm = float(np.linalg.norm(w_strat))
    wd_norm = float(np.linalg.norm(w_dual_u))
    if ws_norm <= 1e-12 or wd_norm <= 1e-12:
        return False, empty_b, empty_b, empty_s, 0, 0.0

    ws_u = w_strat / ws_norm
    wd_u = w_dual_u / wd_norm
    sgn = 1.0 if float(np.dot(ws_u, wd_u)) >= 0.0 else -1.0
    if float(np.linalg.norm(ws_u - sgn * wd_u)) > 1e-7:
        return False, empty_b, empty_b, empty_s, 0, 0.0

    case_mask = w_strat > 0.0
    ctrl_mask = w_strat < 0.0
    a_unit = np.where(case_mask, 1.0, 0.0)
    contrast_unit_u = float(np.dot(w_dual_u, a_unit))
    if not (math.isfinite(contrast_unit_u) and abs(contrast_unit_u) > 1e-12):
        return False, empty_b, empty_b, empty_s, 0, 0.0
    return True, case_mask, ctrl_mask, strata, n_strata, contrast_unit_u * c_scale


def _tobit_loglik(
    y: np.ndarray,
    obs: np.ndarray,
    lod: np.ndarray,
    eta: np.ndarray,
    sigma: float,
    log_p_mcar: float,
    log_1m_p_mcar: float,
) -> float:
    """Exact Mixture MNAR+MCAR left-censored Tobit log-likelihood up to additive constants."""
    ll = 0.0
    if np.any(obs):
        r = (y[obs] - eta[obs]) / sigma
        with np.errstate(over="ignore"):
            ll += -0.5 * float(np.dot(r, r))
    miss = ~obs
    if np.any(miss):
        with np.errstate(over="ignore"):
            z = (lod[miss] - eta[miss]) / sigma
        log_mnar = log_1m_p_mcar + _norm_log_cdf(z)
        ll += float(np.sum(np.logaddexp(log_p_mcar, log_mnar)))
    return ll


def _tobit_em_fit(
    y: np.ndarray,
    obs: np.ndarray,
    lod: np.ndarray,
    Q_basis: np.ndarray,
    sigma: float,
    log_p_mcar: float,
    log_1m_p_mcar: float,
    eta_init: np.ndarray,
    *,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    """Monotone Mixture MNAR+MCAR Left-Censored Tobit EM on orthonormal design ``Q_basis``."""
    eta = Q_basis @ (Q_basis.T @ eta_init)
    ll = _tobit_loglik(y, obs, lod, eta, sigma, log_p_mcar, log_1m_p_mcar)
    miss = ~obs
    has_miss = bool(np.any(miss))

    for _ in range(max_iter):
        y_tilde = y.copy()
        if has_miss:
            with np.errstate(over="ignore"):
                z = (lod[miss] - eta[miss]) / sigma
            log_mnar = log_1m_p_mcar + _norm_log_cdf(z)
            w_mnar = _sigmoid_vec(log_mnar - log_p_mcar)
            lam = _inv_mills_lower(z)
            # Zero out 0 * inf cleanly when w_mnar == 0 at deep negative z
            step_m = np.where(w_mnar > 0.0, w_mnar * sigma * lam, 0.0)
            y_tilde[miss] = eta[miss] - step_m
        eta_new = Q_basis @ (Q_basis.T @ y_tilde)
        ll_new = _tobit_loglik(y, obs, lod, eta_new, sigma, log_p_mcar, log_1m_p_mcar)
        if not math.isfinite(ll_new) or ll_new < ll - 1e-12:
            break
        diff = ll_new - ll
        eta = eta_new
        ll = max(ll, ll_new)
        if diff < tol:
            break

    return eta, ll


def _tobit_em_1d_centered(
    y_obs_c: np.ndarray,
    lod_miss_c: np.ndarray,
    sigma: float,
    log_p_mcar: float,
    log_1m_p_mcar: float,
    *,
    max_iter: int,
    tol: float,
    extra_starts: Sequence[float] = (),
) -> tuple[float, float]:
    """Exact multi-start 1D Mixture MNAR+MCAR Tobit EM in centered coordinates (zero precision loss).

    Optimizes scalar mean ``mu`` over ``n_obs`` observed values ``y_obs_c`` and ``n_miss``
    left-censored observations with LODs ``lod_miss_c``. Returns ``(mu_best, ll_best)``.
    """
    n_obs = int(y_obs_c.size)
    n_miss = int(lod_miss_c.size)
    n_tot = float(n_obs + n_miss)
    if n_tot <= 0.0:
        return 0.0, 0.0

    sum_obs = float(np.sum(y_obs_c)) if n_obs > 0 else 0.0
    mu_obs = (sum_obs / float(n_obs)) if n_obs > 0 else 0.0

    def _eval_ll(mu_val: float) -> float:
        ll = 0.0
        if n_obs > 0:
            r = (y_obs_c - mu_val) / sigma
            with np.errstate(over="ignore"):
                ll += -0.5 * float(np.dot(r, r))
        if n_miss > 0:
            with np.errstate(over="ignore"):
                z = (lod_miss_c - mu_val) / sigma
            log_mnar = log_1m_p_mcar + _norm_log_cdf(z)
            ll += float(np.sum(np.logaddexp(log_p_mcar, log_mnar)))
        return ll

    if n_miss == 0:
        return mu_obs, _eval_ll(mu_obs)

    # Coarse multimodal scan guarantees global optimum even for spread/heterogeneous LODs
    lod_fin = lod_miss_c[np.isfinite(lod_miss_c)]
    cand_grid: list[float] = [
        mu_obs,
        (sum_obs + float(np.sum(lod_miss_c - sigma))) / n_tot,
    ]
    if lod_fin.size > 0:
        lo_lod = float(np.min(lod_fin))
        hi_lod = float(np.max(lod_fin))
        cand_grid.extend([_safe_median(lod_fin) - sigma, lo_lod - sigma, hi_lod - sigma])
        uniq_lods = np.unique(lod_fin)
        if uniq_lods.size > 16:
            uniq_lods = np.quantile(lod_fin, np.linspace(0.0, 1.0, 16))
        for lv in uniq_lods:
            lv_f = float(lv)
            cand_grid.append(lv_f)
            cand_grid.append(lv_f - 0.5 * sigma)
            cand_grid.append(0.5 * (mu_obs + lv_f))
        lo_scan = min(mu_obs, lo_lod) - 2.0 * sigma
        hi_scan = max(mu_obs, hi_lod) + 0.5 * sigma
        if math.isfinite(lo_scan) and math.isfinite(hi_scan) and hi_scan > lo_scan:
            span = hi_scan - lo_scan
            # Dense coarse scan around observed/LOD support (capped span avoids overflow)
            if span <= 80.0 * sigma:
                cand_grid.extend(float(v) for v in np.linspace(lo_scan, hi_scan, 33))
            else:
                cand_grid.extend(float(v) for v in np.linspace(mu_obs - 20.0 * sigma, mu_obs + 2.0 * sigma, 25))
                cand_grid.extend(float(v) for v in np.linspace(lo_lod - 2.0 * sigma, hi_lod + 2.0 * sigma, 17))
    for st in extra_starts:
        if math.isfinite(st):
            cand_grid.append(float(st))

    cand_arr = np.unique(np.asarray([c for c in cand_grid if math.isfinite(c)], dtype=np.float64))
    ll_grid = np.array([_eval_ll(float(c)) for c in cand_arr], dtype=np.float64)

    # Always include mu_obs, extra_starts, and all local maxima of the sorted scan
    seeds: list[float] = [mu_obs]
    for st in extra_starts:
        if math.isfinite(st):
            seeds.append(float(st))
    n_g = cand_arr.size
    if n_g > 0:
        for idx_g in range(n_g):
            v_cur = ll_grid[idx_g]
            if not math.isfinite(v_cur):
                continue
            left_ok = (idx_g == 0) or (v_cur >= ll_grid[idx_g - 1])
            right_ok = (idx_g == n_g - 1) or (v_cur >= ll_grid[idx_g + 1])
            if left_ok and right_ok:
                seeds.append(float(cand_arr[idx_g]))
        # Also include overall best coarse candidate
        best_g = int(np.nanargmax(ll_grid))
        seeds.append(float(cand_arr[best_g]))

    # Deduplicate close starts to avoid redundant EM sweeps
    uniq_starts: list[float] = []
    for st in seeds:
        if not math.isfinite(st):
            continue
        if all(abs(st - u) > 0.05 * sigma for u in uniq_starts):
            uniq_starts.append(st)

    best_mu = mu_obs
    best_ll = _eval_ll(mu_obs)
    em_iters = max(int(max_iter), 1)
    for mu0 in uniq_starts:
        mu = mu0
        ll = _eval_ll(mu)
        for _ in range(em_iters):
            with np.errstate(over="ignore"):
                z = (lod_miss_c - mu) / sigma
            log_mnar = log_1m_p_mcar + _norm_log_cdf(z)
            w_mnar = _sigmoid_vec(log_mnar - log_p_mcar)
            lam = _inv_mills_lower(z)
            step_m = np.where(w_mnar > 0.0, w_mnar * sigma * lam, 0.0)
            mu_new = (sum_obs + float(np.sum(mu - step_m))) / n_tot
            ll_new = _eval_ll(mu_new)
            if not math.isfinite(ll_new) or ll_new < ll - 1e-12:
                break
            diff = ll_new - ll
            mu = mu_new
            ll = max(ll, ll_new)
            if diff < tol:
                break
        if ll > best_ll:
            best_ll = ll
            best_mu = mu

    return best_mu, best_ll


def _tobit_em_stratified_1vm(
    strata_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    mu_null_list: list[float],
    ll_null_tot: float,
    sigma: float,
    log_p_mcar: float,
    log_1m_p_mcar: float,
    delta_starts: Sequence[float],
    *,
    max_iter: int,
    tol: float,
) -> tuple[float, float]:
    """Exact monotone multi-stratum Mixture MNAR+MCAR Tobit EM for shared shift `delta`.

    Each stratum tuple is ``(y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c)`` in centered
    coordinates where ``obs_arm`` has mean ``mu_s`` and ``sparse_arm`` has mean ``mu_s - delta``.
    Returns ``(delta_best, ll_best)`` with ``ll_best >= ll_null_tot``.
    """
    n_s = len(strata_data)
    n_o_list = [int(yo.size + lo.size) for yo, lo, _, _ in strata_data]
    n_sp_list = [int(ys.size + ls.size) for _, _, ys, ls in strata_data]
    h_list = [
        (float(no) * float(nsp)) / float(no + nsp)
        for no, nsp in zip(n_o_list, n_sp_list)
    ]
    h_sum = sum(h_list)
    if h_sum <= 0.0:
        return 0.0, ll_null_tot

    def _eval_full_ll(mus: list[float], delta_val: float) -> float:
        tot = 0.0
        for s_i, (yo, lo, ys, ls) in enumerate(strata_data):
            mu_s = mus[s_i]
            mu_sp_s = mu_s - delta_val
            if yo.size > 0:
                r = (yo - mu_s) / sigma
                with np.errstate(over="ignore"):
                    tot += -0.5 * float(np.dot(r, r))
            if lo.size > 0:
                with np.errstate(over="ignore"):
                    z = (lo - mu_s) / sigma
                tot += float(np.sum(np.logaddexp(log_p_mcar, log_1m_p_mcar + _norm_log_cdf(z))))
            if ys.size > 0:
                r = (ys - mu_sp_s) / sigma
                with np.errstate(over="ignore"):
                    tot += -0.5 * float(np.dot(r, r))
            if ls.size > 0:
                with np.errstate(over="ignore"):
                    z = (ls - mu_sp_s) / sigma
                tot += float(np.sum(np.logaddexp(log_p_mcar, log_1m_p_mcar + _norm_log_cdf(z))))
        return tot

    def _init_mus_for_delta(delta_val: float) -> list[float]:
        return [
            0.0 if yo.size > 0 else float(delta_val)
            for yo, _, _, _ in strata_data
        ]

    # Build multimodal candidate delta scan covering heterogeneous LOD modes across strata
    d_cands: list[float] = [0.0]
    for ds in delta_starts:
        if math.isfinite(ds):
            d_cands.append(float(ds))
    lod_sp_all: list[float] = []
    lod_ob_sp_only: list[float] = []
    for yo, lo, ys, ls in strata_data:
        if yo.size > 0 and ls.size > 0:
            fin_ls = ls[np.isfinite(ls)]
            if fin_ls.size > 0:
                lod_sp_all.extend(float(v) for v in fin_ls)
        elif yo.size == 0 and lo.size > 0:
            fin_lo = lo[np.isfinite(lo)]
            if fin_lo.size > 0:
                lod_ob_sp_only.extend(float(v) for v in fin_lo)
    if lod_sp_all:
        arr_ls = np.unique(np.asarray(lod_sp_all, dtype=np.float64))
        if arr_ls.size > 12:
            arr_ls = np.quantile(arr_ls, np.linspace(0.0, 1.0, 12))
        for lv in arr_ls:
            dv = -float(lv)
            d_cands.extend([dv, dv + 0.5 * sigma, dv - 0.5 * sigma, 0.5 * dv])
    if lod_ob_sp_only:
        arr_lo = np.unique(np.asarray(lod_ob_sp_only, dtype=np.float64))
        if arr_lo.size > 8:
            arr_lo = np.quantile(arr_lo, np.linspace(0.0, 1.0, 8))
        for lv in arr_lo:
            d_cands.extend([float(lv), float(lv) - 0.5 * sigma])
    finite_ds = [d for d in d_cands if math.isfinite(d)]
    if finite_ds:
        d_lo = max(min(finite_ds) - 2.0 * sigma, -30.0 * sigma)
        d_hi = min(max(finite_ds) + 2.0 * sigma, 30.0 * sigma)
        if d_hi > d_lo:
            d_cands.extend(float(v) for v in np.linspace(d_lo, d_hi, 25))

    d_arr = np.unique(np.asarray([d for d in d_cands if math.isfinite(d)], dtype=np.float64))
    ll_scan = np.array([_eval_full_ll(_init_mus_for_delta(float(d)), float(d)) for d in d_arr], dtype=np.float64)

    # Always warm-start from null (exact nesting) + caller starts + scan local maxima
    starts: list[tuple[list[float], float]] = [(list(mu_null_list), 0.0)]
    seen_d = [0.0]
    seed_ds: list[float] = [float(ds) for ds in delta_starts if math.isfinite(ds)]
    n_d = d_arr.size
    if n_d > 0:
        loc_max_idx: list[int] = []
        for idx_d in range(n_d):
            v_cur = ll_scan[idx_d]
            if not math.isfinite(v_cur):
                continue
            left_ok = (idx_d == 0) or (v_cur >= ll_scan[idx_d - 1])
            right_ok = (idx_d == n_d - 1) or (v_cur >= ll_scan[idx_d + 1])
            if left_ok and right_ok:
                loc_max_idx.append(idx_d)
        loc_max_idx.sort(key=lambda i: ll_scan[i], reverse=True)
        for i_m in loc_max_idx[:8]:
            seed_ds.append(float(d_arr[i_m]))
        seed_ds.append(float(d_arr[int(np.nanargmax(ll_scan))]))

    for ds in seed_ds:
        if all(abs(ds - prev) > 0.05 * sigma for prev in seen_d):
            seen_d.append(ds)
            starts.append((_init_mus_for_delta(ds), ds))

    best_delta = 0.0
    best_ll = ll_null_tot
    em_iters = max(int(max_iter), 1)
    em_ll_tol = min(tol * 1e-3, 1e-9)
    for mus0, d0 in starts:
        mus = list(mus0)
        delta = d0
        ll = _eval_full_ll(mus, delta)
        for _ in range(em_iters):
            mean_o = [0.0] * n_s
            mean_sp = [0.0] * n_s
            for s_i, (yo, lo, ys, ls) in enumerate(strata_data):
                mu_s = mus[s_i]
                mu_sp_s = mu_s - delta
                sum_o = float(np.sum(yo)) if yo.size > 0 else 0.0
                if lo.size > 0:
                    with np.errstate(over="ignore"):
                        z = (lo - mu_s) / sigma
                    log_mnar = log_1m_p_mcar + _norm_log_cdf(z)
                    w_mnar = _sigmoid_vec(log_mnar - log_p_mcar)
                    lam = _inv_mills_lower(z)
                    step = np.where(w_mnar > 0.0, w_mnar * sigma * lam, 0.0)
                    sum_o += float(np.sum(mu_s - step))
                mean_o[s_i] = sum_o / float(n_o_list[s_i])

                sum_sp = float(np.sum(ys)) if ys.size > 0 else 0.0
                if ls.size > 0:
                    with np.errstate(over="ignore"):
                        z = (ls - mu_sp_s) / sigma
                    log_mnar = log_1m_p_mcar + _norm_log_cdf(z)
                    w_mnar = _sigmoid_vec(log_mnar - log_p_mcar)
                    lam = _inv_mills_lower(z)
                    step = np.where(w_mnar > 0.0, w_mnar * sigma * lam, 0.0)
                    sum_sp += float(np.sum(mu_sp_s - step))
                mean_sp[s_i] = sum_sp / float(n_sp_list[s_i])

            # Exact closed-form complete-data M-step for (delta, mu_1, ..., mu_S)
            delta_new = sum(
                h_s * (mo - msp) for h_s, mo, msp in zip(h_list, mean_o, mean_sp)
            ) / h_sum
            mus_new = [
                (float(no) * mo + float(nsp) * (msp + delta_new)) / float(no + nsp)
                for no, nsp, mo, msp in zip(n_o_list, n_sp_list, mean_o, mean_sp)
            ]
            ll_new = _eval_full_ll(mus_new, delta_new)
            if not math.isfinite(ll_new) or ll_new < ll - 1e-12:
                break
            diff = ll_new - ll
            d_step = abs(delta_new - delta)
            mus = mus_new
            delta = delta_new
            ll = max(ll, ll_new)
            if diff < em_ll_tol and d_step < 1e-8 * max(sigma, 1.0):
                break
        if ll > best_ll:
            best_ll = ll
            best_delta = delta

    return best_delta, best_ll


def run_tobit_mnar_de(
    log2_abundance: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    lod_quantile: float = 0.05,
    lod_values: np.ndarray | None = None,
    p_mcar: float | str = "auto",
    variance_estimator: str = "hc3",
    c_huber: float | str = "adaptive",
    eb_mode: str = "two_sided",
    eb_trend: bool = True,
    eb_robust: bool = True,
    lod_variance_inflation: float = 1.5,
    fdr_method: str = "bh",
    max_iter: int = 40,
    tol: float = 1e-6,
    use_native: bool = True,
    n_threads: int = 0,
    precursor_counts: np.ndarray | None = None,
    mnar_engine: str = "tobit",
    normalization: str = "none",
    anchor_mask: np.ndarray | None = None,
    gh_link: str = "probit",
    tau_beta: float = 6.0,
    return_evidence: bool = False,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    clusters: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Unified Part-2 Huber-EB + Mixture MNAR+MCAR Left-Censored Tobit-EB Differential Expression.

    Step 1 delegates all proteins observed in both arms to ``run_tmt_plex_proteomics``
    (C++-accelerated adaptive Huber + HC3/HC2 + trended robust Smyth EB).
    Step 2 rescues pure one-arm absent proteins under verified unstratified or block-stratified
    binary two-arm designs via an exact monotone stratum-wise Mixture MNAR+MCAR Left-Censored
    Tobit EM profile likelihood ratio test evaluated at the exact separated-arm boundary against
    ``F(1, df_obs + df_prior)``. For Tobit-rescued proteins, ``lfc_log2`` reports the signed,
    contrast-scaled conservative empirical-LOD lower bound (continuous at ``0.0`` across the
    zero-excess guard) and ``se_log2`` reports the implied profile-LRT scale ``|lfc_log2| / sqrt(F)``.
    Zero SciPy dependency.

    Parameters
    ----------
    log2_abundance : ndarray of shape (G, N)
        Continuous log2 protein abundance matrix (``NaN`` marks missing values).
    X : ndarray of shape (N, F)
        Sample design matrix.
    contrast : ndarray of shape (F,)
        Linear contrast vector.
    lod_quantile : float, default 0.05
        Per-sample empirical LOD quantile used when ``lod_values`` is None.
    lod_values : ndarray of shape (N,) or None, default None
        Optional explicit per-sample limit of detection on the log2 scale.
    p_mcar : float or "auto", default "auto"
        MCAR random-dropout probability in ``[1e-6, 0.50]``, or ``"auto"`` to estimate
        empirically from the top 25% most abundant proteins (clipped to ``[1e-4, 0.50]``).
    variance_estimator : {"hc3", "hc2", "moderated_hc2"}, default "hc3"
    c_huber : float or "adaptive", default "adaptive"
    eb_mode : {"two_sided", "upward_safe"}, default "two_sided"
    eb_trend : bool, default True
    eb_robust : bool, default True
    lod_variance_inflation : float, default 1.5
        Conservative variance multiplier applied to the Tobit low-abundance posterior variance.
    fdr_method : {"bh", "ihw"}, default "bh"
        Multiple-testing adjustment method (Benjamini-Hochberg or cross-fitted IHW).
        When ``"ihw"`` is selected, Tobit-rescued rows receive neutral imputed covariate
        so detected-arm intensity never leaks into IHW weight learning.
    max_iter : int, default 40
        Maximum Tobit EM iterations per stratum fit.
    tol : float, default 1e-6
        EM log-likelihood convergence tolerance.
    use_native : bool, default True
    n_threads : int, default 0

    Returns
    -------
    dict with keys:
        - ``lfc_log2``: ndarray of shape ``(G,)``
        - ``se_log2``: ndarray of shape ``(G,)``
        - ``p_raw``: ndarray of shape ``(G,)``
        - ``q_fdr``: ndarray of shape ``(G,)``
        - ``testable``: bool ndarray of shape ``(G,)``
        - ``is_tobit_rescued``: bool ndarray of shape ``(G,)``
        - ``p_mcar_est``: float
        - ``lod_per_sample``: ndarray of shape ``(N,)``
        - ``base_result``: dict returned by ``run_tmt_plex_proteomics``
    """
    if not isinstance(mnar_engine, str) or mnar_engine.strip().lower() not in ("tobit", "gh_mnar"):
        raise ValueError(f"mnar_engine must be 'tobit' or 'gh_mnar', got {mnar_engine!r}.")
    mnar_mode = mnar_engine.strip().lower()
    if not isinstance(normalization, str) or normalization.strip().lower() not in (
        "none",
        "mode",
        "monotone_mode_drift",
    ):
        raise ValueError(
            f"normalization must be 'none', 'mode', or 'monotone_mode_drift', got {normalization!r}."
        )
    norm_mode = normalization.strip().lower()

    if mnar_mode == "gh_mnar":
        gh_res = run_proteomics_gh_mnar_de(
            log2_abundance,
            X,
            contrast,
            normalization=norm_mode,
            anchor_mask=anchor_mask,
            precursor_counts=precursor_counts,
            gh_link=gh_link,
            p_mcar=p_mcar,
            tau_beta=tau_beta,
            lod_variance_inflation=lod_variance_inflation,
            variance_estimator=variance_estimator,
            c_huber=c_huber,
            eb_mode=eb_mode,
            eb_trend=eb_trend,
            eb_robust=eb_robust,
            fdr_method=fdr_method,
            max_iter=max_iter,
            tol=tol,
            use_native=use_native,
            n_threads=n_threads,
            feature_ids=feature_ids,
            sample_ids=sample_ids,
            clusters=clusters,
            return_evidence=bool(return_evidence),
        )
        Y_tmp = _as_real_2d_float(log2_abundance, "log2_abundance")
        obs_tmp = np.isfinite(Y_tmp)
        if lod_values is not None:
            lod_compat = _as_real_1d_float(lod_values, "lod_values").copy()
        elif np.any(obs_tmp):
            g_lod = float(np.quantile(Y_tmp[obs_tmp], float(lod_quantile)))
            lod_compat = np.array(
                [
                    float(np.quantile(Y_tmp[obs_tmp[:, j], j], float(lod_quantile)))
                    if int(np.sum(obs_tmp[:, j])) >= 5
                    else g_lod
                    for j in range(Y_tmp.shape[1])
                ],
                dtype=np.float64,
            )
        else:
            lod_compat = np.full(Y_tmp.shape[1], np.nan, dtype=np.float64)
        gh_res["lod_per_sample"] = lod_compat
        return gh_res

    Y_raw_in = _as_real_2d_float(log2_abundance, "log2_abundance")
    drift_det_t: dict[str, Any] | None = None
    mode_sh_t: np.ndarray | None = None
    if norm_mode == "monotone_mode_drift":
        drift_det_t = mode_spline_drift_normalize(Y_raw_in, anchor_mask=anchor_mask, return_details=True)
        Y = np.asarray(drift_det_t["normalized_log2"], dtype=np.float64)
    elif norm_mode == "mode":
        Y, mode_sh_t = mode_center_log2(Y_raw_in, return_shifts=True)
        Y = np.asarray(Y, dtype=np.float64)
    else:
        Y = Y_raw_in
    X_arr = _as_real_2d_float(X, "X")
    c_arr = _as_real_1d_float(contrast, "contrast")
    G, N = Y.shape
    if X_arr.shape[0] != N:
        raise ValueError(f"X rows ({X_arr.shape[0]}) must match log2_abundance columns ({N}).")

    if not isinstance(eb_trend, (bool, np.bool_)):
        raise ValueError(f"eb_trend must be a bool, got {eb_trend!r}.")
    if not isinstance(eb_robust, (bool, np.bool_)):
        raise ValueError(f"eb_robust must be a bool, got {eb_robust!r}.")
    if not isinstance(use_native, (bool, np.bool_)):
        raise ValueError(f"use_native must be a bool, got {use_native!r}.")

    if isinstance(lod_quantile, (bool, np.bool_, str, bytes)):
        raise ValueError(f"lod_quantile must be a float in (0, 1), got {lod_quantile!r}.")
    try:
        lod_q = float(lod_quantile)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"lod_quantile must be a float in (0, 1), got {lod_quantile!r}.") from exc
    if not math.isfinite(lod_q) or not (0.0 < lod_q < 1.0):
        raise ValueError(f"lod_quantile must be strictly in (0, 1), got {lod_quantile!r}.")

    if lod_values is not None:
        lod_arr = _as_real_1d_float(lod_values, "lod_values")
        if lod_arr.shape != (N,):
            raise ValueError(f"lod_values length ({lod_arr.size}) must match N={N}.")
        if not np.all(np.isfinite(lod_arr)):
            raise ValueError("lod_values must contain only finite values.")
    else:
        lod_arr = None

    if isinstance(p_mcar, str):
        if p_mcar.strip().lower() != "auto":
            raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.")
        p_mcar_auto = True
        p_mcar_fixed = 0.0
    elif isinstance(p_mcar, (bool, np.bool_, bytes)):
        raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.")
    else:
        try:
            p_mcar_fixed = float(p_mcar)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.") from exc
        if not math.isfinite(p_mcar_fixed) or not (1e-6 <= p_mcar_fixed <= 0.50):
            raise ValueError(f"p_mcar must be in [1e-6, 0.50], got {p_mcar!r}.")
        p_mcar_auto = False

    if isinstance(lod_variance_inflation, (bool, np.bool_, str, bytes)):
        raise ValueError(
            f"lod_variance_inflation must be a positive finite float, got {lod_variance_inflation!r}."
        )
    try:
        lvi = float(lod_variance_inflation)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"lod_variance_inflation must be a positive finite float, got {lod_variance_inflation!r}."
        ) from exc
    if not math.isfinite(lvi) or lvi <= 0.0:
        raise ValueError(f"lod_variance_inflation must be finite and > 0, got {lod_variance_inflation!r}.")

    if not isinstance(fdr_method, str) or fdr_method.strip().lower() not in ("bh", "ihw"):
        raise ValueError(f"fdr_method must be 'bh' or 'ihw', got {fdr_method!r}.")
    fdr_mode = fdr_method.strip().lower()

    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    max_iter_i = int(max_iter)

    if isinstance(tol, (bool, np.bool_, str, bytes)):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
    try:
        tol_f = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.") from exc
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")

    prec_counts_arr: np.ndarray | None = None
    if precursor_counts is not None:
        prec_counts_arr = _as_real_1d_float(precursor_counts, "precursor_counts")
        if prec_counts_arr.shape != (G,):
            raise ValueError(
                f"precursor_counts length ({prec_counts_arr.size}) must match G={G}."
            )

    # GL(F)- & contrast-scale-invariant design reduction (also validates X & contrast)
    Q_full, Q_null, w_dual_u, c_q_u, c_scale = _reduce_design_invariant(X_arr, c_arr)

    # Step 1: Part 2 observed both-arms differential expression via v1.1 C++ Huber-EB engine
    # Disable continuous singleton-arm backstop here so 1-vs-m partial-dropout rows stay in
    # Step 2's monotone left-censored MNAR+MCAR Tobit profile LRT.
    base_res = run_tmt_plex_proteomics(
        Y,
        X_arr,
        c_arr,
        plex_ids=None,
        c_huber=c_huber,
        variance_estimator=variance_estimator,
        eb_mode=eb_mode,
        eb_trend=bool(eb_trend),
        eb_robust=bool(eb_robust),
        use_native=bool(use_native),
        n_threads=n_threads,
        precursor_counts=prec_counts_arr,
        singleton_arm_backstop=False,
        mode_shift_warn_threshold=None,
    )

    p2_valid = np.asarray(base_res["valid_protein"], dtype=bool)
    p2_conv = np.asarray(base_res["converged"], dtype=bool)
    p2_p = np.asarray(base_res["p_raw"], dtype=np.float64)
    p2_lfc = np.asarray(base_res["lfc_log2"], dtype=np.float64)
    p2_se = np.asarray(base_res["se_log2"], dtype=np.float64)
    p2_t = np.asarray(base_res["t_stat"], dtype=np.float64)
    unrep = (p2_se == 1e6) & (p2_t == 0.0) & (p2_p == 1.0)
    valid_part2 = (
        p2_valid
        & p2_conv
        & (~unrep)
        & np.isfinite(p2_p)
        & np.isfinite(p2_lfc)
        & np.isfinite(p2_se)
    )

    lfc_out = np.full(G, np.nan, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    p_out = np.full(G, np.nan, dtype=np.float64)
    is_tobit_rescued = np.zeros(G, dtype=bool)

    lfc_out[valid_part2] = p2_lfc[valid_part2]
    se_out[valid_part2] = p2_se[valid_part2]
    p_out[valid_part2] = np.clip(p2_p[valid_part2], 0.0, 1.0)

    obs = np.isfinite(Y)
    n_obs_row = np.sum(obs, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        mean_abund = np.divide(
            np.sum(np.where(obs, Y, 0.0), axis=1),
            np.maximum(n_obs_row, 1),
            out=np.full(G, np.nan, dtype=np.float64),
            where=n_obs_row > 0,
        )

    # Sample-specific LOD (transformed onto the same normalized scale as Y when drift/mode enabled)
    if lod_arr is not None:
        if norm_mode == "monotone_mode_drift" and drift_det_t is not None:
            lod_per_sample = _apply_drift_map_to_matrix(lod_arr[None, :], drift_det_t)[0]
        elif norm_mode == "mode" and mode_sh_t is not None:
            lod_per_sample = lod_arr - mode_sh_t
        else:
            lod_per_sample = lod_arr.copy()
    elif np.any(obs):
        global_lod = float(np.quantile(Y[obs], lod_q))
        lod_per_sample = np.full(N, global_lod, dtype=np.float64)
        for j in range(N):
            col_vals = Y[obs[:, j], j]
            if col_vals.size >= 5:
                lod_per_sample[j] = float(np.quantile(col_vals, lod_q))
    else:
        lod_per_sample = np.full(N, np.nan, dtype=np.float64)

    # Empirical p_mcar estimation from top 25% most abundant proteins
    if p_mcar_auto:
        has_obs = n_obs_row > 0
        if np.any(has_obs):
            ab_obs = mean_abund[has_obs]
            fin_ab = np.isfinite(ab_obs)
            if np.any(fin_ab):
                q75 = float(np.quantile(ab_obs[fin_ab], 0.75))
                top25 = has_obs & np.isfinite(mean_abund) & (mean_abund >= q75)
                emp_miss = 1.0 - float(np.mean(obs[top25]))
                p_mcar_est = float(np.clip(emp_miss, 1e-4, 0.50))
            else:
                p_mcar_est = 1e-2
        else:
            p_mcar_est = 1e-2
    else:
        p_mcar_est = p_mcar_fixed

    # Step 2: Mixture MNAR+MCAR Left-Censored Tobit EM + Profile LRT on pure one-arm absent proteins
    is_bin, case_mask, ctrl_mask, strata, n_strata, contrast_unit = _extract_binary_strata(
        Q_full, Q_null, w_dual_u, c_q_u, c_scale
    )

    if is_bin and G > 0 and np.all(np.isfinite(lod_per_sample)):
        # Moderated low-abundance prior variance s2_low & df_prior from bottom 25% of Part-2 valid proteins
        s2_low = 0.25
        df_prior = 3.0
        has_bg_var = False
        tobit_k_meta: dict[str, Any] | None = None
        a_strata_ref: np.ndarray | None = None

        if int(np.sum(valid_part2)) >= 8:
            sig_p2 = np.asarray(base_res["sigma_robust"], dtype=np.float64)[valid_part2]
            fin_sig = np.isfinite(sig_p2) & (sig_p2 > 0.0)
            if int(np.sum(fin_sig)) >= 8:
                idx_p2 = np.flatnonzero(valid_part2)[fin_sig]
                s2_p2 = np.maximum(sig_p2[fin_sig] ** 2, 1e-6)
                if n_strata >= 2:
                    # Exact additive stratum-adjusted abundance (lab-offset invariant even with missing labs!)
                    g_p2 = idx_p2.size
                    m_gs = np.full((g_p2, n_strata), np.nan, dtype=np.float64)
                    for s_i in range(n_strata):
                        sm_s = strata == s_i
                        obs_s = obs[idx_p2][:, sm_s]
                        cnt_s = np.sum(obs_s, axis=1)
                        sum_s = np.sum(np.where(obs_s, Y[idx_p2][:, sm_s], 0.0), axis=1)
                        m_gs[:, s_i] = np.divide(
                            sum_s,
                            np.maximum(cnt_s, 1),
                            out=np.full(g_p2, np.nan, dtype=np.float64),
                            where=cnt_s > 0,
                        )
                    has_gs = np.isfinite(m_gs)
                    n_gs = np.sum(has_gs, axis=1)
                    L_mat = np.zeros((n_strata, n_strata), dtype=np.float64)
                    rhs_v = np.zeros(n_strata, dtype=np.float64)
                    for row_i in np.flatnonzero(n_gs >= 2):
                        ih = has_gs[row_i].astype(np.float64)
                        ng_f = float(n_gs[row_i])
                        mv = np.where(has_gs[row_i], m_gs[row_i], 0.0)
                        mbar = float(np.sum(mv)) / ng_f
                        L_mat += np.diag(ih) - np.outer(ih, ih) / ng_f
                        rhs_v += ih * (mv - mbar)
                    a_strata = np.linalg.pinv(L_mat) @ rhs_v
                    a_strata_ref = a_strata.copy()
                    adj_gs = np.where(has_gs, m_gs - a_strata[None, :], 0.0)
                    ab_p2 = np.divide(
                        np.sum(adj_gs, axis=1),
                        np.maximum(n_gs, 1),
                        out=np.full(g_p2, np.nan, dtype=np.float64),
                        where=n_gs > 0,
                    )
                else:
                    a_strata_ref = None
                    ab_p2 = mean_abund[idx_p2]
                fin_ab_p2 = np.isfinite(ab_p2)
                if np.any(fin_ab_p2):
                    q25 = float(np.quantile(ab_p2[fin_ab_p2], 0.25))
                    low_m = fin_ab_p2 & (ab_p2 <= q25)
                    med_low = float(np.median(s2_p2[low_m])) if np.any(low_m) else float(np.median(s2_p2))
                else:
                    med_low = float(np.median(s2_p2))
                s2_low = max(med_low, float(np.median(s2_p2)))
                has_bg_var = True

                # Exact per-protein observed stratum rank for residual df (handles missing labs!)
                obs_p2 = obs[idx_p2]
                n_obs_strata = np.zeros(idx_p2.size, dtype=np.float64)
                for s in range(n_strata):
                    sm_s = strata == s
                    n_obs_strata += np.any(obs_p2[:, sm_s], axis=1).astype(np.float64)
                r_obs_p2 = np.minimum(n_obs_strata + 1.0, float(Q_full.shape[1]))
                df_p2_eb = np.maximum(
                    np.asarray(base_res["n_obs"], dtype=np.float64)[idx_p2] - r_obs_p2,
                    1.0,
                )
                d0_est, _, _ = _smyth_eb_robust_fast(
                    s2_p2 / max(s2_low, 1e-12),
                    df_p2_eb,
                    robust=True,
                    d0_cap=10.0,
                    compute_per_gene_d0=False,
                )
                df_prior = float(np.clip(d0_est, 3.0, 10.0))
                if prec_counts_arr is not None and idx_p2.size >= 30:
                    _, _, _, tobit_k_meta = _fit_2d_ak_eb_surface(
                        np.log(s2_p2),
                        df_p2_eb,
                        ab_p2,
                        ab_p2,
                        prec_counts_arr[idx_p2],
                        prec_counts_arr[idx_p2],
                        eb_trend=bool(eb_trend),
                        eb_robust=True,
                        d0_cap=10.0,
                        d0_combine="min",
                        d0_k_cap=10.0,
                    )

        if not has_bg_var:
            # Small-panel fallback: strictly within-(stratum, arm)-cell pooled variance (block-offset invariant!)
            row_vars: list[float] = []
            for g_bg in np.flatnonzero(n_obs_row >= 2):
                rss_bg = 0.0
                df_bg = 0
                for s in range(n_strata):
                    sm_s = strata == s
                    for arm_m in (case_mask, ctrl_mask):
                        m_cell = obs[g_bg] & sm_s & arm_m
                        cnt_c = int(np.sum(m_cell))
                        if cnt_c >= 2:
                            vals = Y[g_bg, m_cell]
                            v0 = float(np.mean(vals))
                            if math.isfinite(v0):
                                d_v = vals - v0
                                rss_bg += float(np.dot(d_v, d_v))
                                df_bg += cnt_c - 1
                if df_bg >= 1 and math.isfinite(rss_bg):
                    row_vars.append(rss_bg / float(df_bg))
            if row_vars:
                s2_low = float(np.median(row_vars))
                has_bg_var = True

        # Continuous variance floor when empirical background variance exists (zero discontinuity!)
        if (not has_bg_var) or (not math.isfinite(s2_low)):
            s2_low = 0.25
        else:
            s2_low = max(s2_low, 1e-4)

        log_p_mcar = math.log(p_mcar_est)
        log_1m_p_mcar = math.log1p(-p_mcar_est)

        candidates = np.flatnonzero((~valid_part2) & (n_obs_row >= 3))
        for g in candidates:
            obs_g = obs[g]
            k_case = int(np.sum(obs_g & case_mask))
            k_ctrl = int(np.sum(obs_g & ctrl_mask))
            if k_case > k_ctrl:
                obs_arm = case_mask
                miss_arm = ctrl_mask
                obs_is_case = True
            elif k_ctrl > k_case:
                obs_arm = ctrl_mask
                miss_arm = case_mask
                obs_is_case = False
            else:
                continue

            # Identify active strata containing BOTH arms in the design AND >= 1 detection in either arm
            active_strata_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            rss_obs = 0.0
            df_obs = 0
            n_obs_act = 0
            n_sp_obs_act = 0
            max_sp_det_s = 0
            n_sp_miss_act = 0
            n_sp_tot_act = 0
            w_mh_sum = 0.0
            delta_lod_num = 0.0
            y_sp_singleton_c = float("nan")
            for s in range(n_strata):
                sm_s = strata == s
                sm_obs_all = sm_s & obs_arm
                sm_obs_det = sm_obs_all & obs_g
                sm_obs_miss = sm_obs_all & (~obs_g)
                sm_sp_all = sm_s & miss_arm
                sm_sp_det = sm_sp_all & obs_g
                sm_sp_miss = sm_sp_all & (~obs_g)
                k_o = int(np.sum(sm_obs_det))
                k_sp_det = int(np.sum(sm_sp_det))
                k_sp_mis = int(np.sum(sm_sp_miss))
                n_o_s = int(np.sum(sm_obs_all))
                n_sp_s = int(np.sum(sm_sp_all))
                if (k_o + k_sp_det) >= 1 and n_o_s >= 1 and n_sp_s >= 1:
                    if k_o >= 1:
                        y_o = Y[g, sm_obs_det]
                        # Overflow-safe within-stratum centering around median of observed detections
                        y_anchor = _safe_median(y_o)
                        y_o_rel = y_o - y_anchor
                        mu_rel = float(np.mean(y_o_rel))
                        mu_o = y_anchor + mu_rel
                        y_o_c = y_o_rel - mu_rel
                        if k_o >= 2:
                            with np.errstate(over="ignore"):
                                rss_obs += float(np.dot(y_o_c, y_o_c))
                            df_obs += k_o - 1
                        lod_obs_miss_c = lod_per_sample[sm_obs_miss] - mu_o
                        y_sp_c = (
                            (Y[g, sm_sp_det] - y_anchor) - mu_rel
                            if k_sp_det > 0
                            else np.empty(0, dtype=np.float64)
                        )
                        lod_sp_miss_c = lod_per_sample[sm_sp_miss] - mu_o
                        if k_sp_det == 1:
                            y_sp_singleton_c = float(y_sp_c[0])
                        lod_sp_all_c = lod_per_sample[sm_sp_all] - mu_o
                        diff_s = -float(np.mean(lod_sp_all_c))
                        h_s = (float(k_o) * float(n_sp_s)) / float(k_o + n_sp_s)
                        w_mh_sum += h_s
                        delta_lod_num += h_s * diff_s
                    else:
                        # Stratum with sparse-arm detection(s) only: retain in shared-shift likelihood!
                        y_sp_raw = Y[g, sm_sp_det]
                        y_anchor = _safe_median(y_sp_raw)
                        y_sp_rel = y_sp_raw - y_anchor
                        mu_rel = float(np.mean(y_sp_rel))
                        mu_sp_anc = y_anchor + mu_rel
                        y_o_c = np.empty(0, dtype=np.float64)
                        lod_obs_miss_c = lod_per_sample[sm_obs_miss] - mu_sp_anc
                        y_sp_c = y_sp_rel - mu_rel
                        lod_sp_miss_c = lod_per_sample[sm_sp_miss] - mu_sp_anc
                    n_obs_act += k_o
                    n_sp_obs_act += k_sp_det
                    if k_sp_det > max_sp_det_s:
                        max_sp_det_s = k_sp_det
                    n_sp_miss_act += k_sp_mis
                    n_sp_tot_act += n_sp_s
                    active_strata_data.append((y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c))

            n_act_s = len(active_strata_data)
            # Rescue pure one-arm absent (0 vs m, m >= 3) AND singleton-per-stratum partial-dropout (1 vs m)
            if (
                n_act_s == 0
                or n_obs_act < 3
                or max_sp_det_s > 1
                or n_sp_miss_act < 1
                or df_obs < 1
                or w_mh_sum <= 0.0
            ):
                continue
            if not math.isfinite(rss_obs):
                continue

            s2_prior_g = s2_low
            df_prior_g = df_prior
            if tobit_k_meta is not None and prec_counts_arr is not None:
                if a_strata_ref is not None:
                    ab_parts: list[float] = []
                    for s_q in range(n_strata):
                        sm_q = obs_g & (strata == s_q)
                        if np.any(sm_q):
                            ab_parts.append(float(np.mean(Y[g, sm_q])) - float(a_strata_ref[s_q]))
                    ab_g_val = float(np.mean(ab_parts)) if ab_parts else float(tobit_k_meta["ab_med"])
                else:
                    ab_g_val = float(mean_abund[g]) if math.isfinite(mean_abund[g]) else float(tobit_k_meta["ab_med"])
                ab_q = np.array([ab_g_val], dtype=np.float64)
                k_q = np.array([float(prec_counts_arr[g])], dtype=np.float64)
                ls0_q, d0_q = _eval_2d_ak_eb_surface(ab_q, k_q, tobit_k_meta)
                if math.isfinite(float(ls0_q[0])):
                    s2_prior_g = max(s2_low, math.exp(min(float(ls0_q[0]), 700.0)))
                if math.isfinite(float(d0_q[0])) and float(d0_q[0]) > 0.0:
                    df_prior_g = float(np.clip(float(d0_q[0]), 2.0, df_prior))
            s2_post = (rss_obs + df_prior_g * s2_prior_g) / (float(df_obs) + df_prior_g)
            sigma_tobit = math.sqrt(max(lvi * s2_post, 1e-8))
            df_tobit = float(df_obs) + df_prior_g
            delta_lod = delta_lod_num / w_mh_sum

            if n_sp_obs_act == 0:
                # Pure 0 vs m branch (identical to v1.2 boundary profile LRT)
                if (not math.isfinite(delta_lod)) or delta_lod <= 0.0:
                    is_tobit_rescued[g] = True
                    lfc_out[g] = 0.0
                    se_out[g] = abs(contrast_unit) * sigma_tobit * math.sqrt(
                        1.0 / float(n_obs_act) + 1.0 / float(n_sp_tot_act)
                    )
                    p_out[g] = 1.0
                    continue

                ll_null_tot = 0.0
                ll_full_tot = 0.0
                for y_o_c, lod_obs_miss_c, _, lod_sp_miss_c in active_strata_data:
                    lod_all_miss_c = (
                        np.concatenate([lod_obs_miss_c, lod_sp_miss_c])
                        if lod_obs_miss_c.size > 0
                        else lod_sp_miss_c
                    )
                    mu_null_s, ll_null_s = _tobit_em_1d_centered(
                        y_o_c,
                        lod_all_miss_c,
                        sigma_tobit,
                        log_p_mcar,
                        log_1m_p_mcar,
                        max_iter=max_iter_i,
                        tol=tol_f,
                    )
                    if lod_obs_miss_c.size == 0:
                        with np.errstate(over="ignore"):
                            ll_full_s = -0.5 * float(np.dot(y_o_c / sigma_tobit, y_o_c / sigma_tobit))
                    else:
                        _, ll_full_s = _tobit_em_1d_centered(
                            y_o_c,
                            lod_obs_miss_c,
                            sigma_tobit,
                            log_p_mcar,
                            log_1m_p_mcar,
                            max_iter=max_iter_i,
                            tol=tol_f,
                            extra_starts=(mu_null_s,),
                        )
                    ll_null_tot += ll_null_s
                    ll_full_tot += max(ll_full_s, ll_null_s)
                delta_hat = delta_lod
            else:
                # Monotone 1 vs m branch (exact Mixture MNAR+MCAR Tobit profile LRT with singleton obs)
                ll_null_tot = 0.0
                mu_null_list: list[float] = []
                for y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c in active_strata_data:
                    y_all_s = np.concatenate([y_o_c, y_sp_c]) if y_sp_c.size > 0 else y_o_c
                    lod_all_s = (
                        np.concatenate([lod_obs_miss_c, lod_sp_miss_c])
                        if lod_obs_miss_c.size > 0
                        else lod_sp_miss_c
                    )
                    mu_null_s, ll_null_s = _tobit_em_1d_centered(
                        y_all_s,
                        lod_all_s,
                        sigma_tobit,
                        log_p_mcar,
                        log_1m_p_mcar,
                        max_iter=max_iter_i,
                        tol=tol_f,
                    )
                    mu_null_list.append(mu_null_s)
                    ll_null_tot += ll_null_s

                if n_act_s == 1:
                    y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c = active_strata_data[0]
                    mu_null_0 = mu_null_list[0]
                    if lod_obs_miss_c.size == 0:
                        mu_obs_hat = 0.0
                        with np.errstate(over="ignore"):
                            ll_obs_hat = -0.5 * float(np.dot(y_o_c / sigma_tobit, y_o_c / sigma_tobit))
                    else:
                        mu_obs_hat, ll_obs_hat = _tobit_em_1d_centered(
                            y_o_c,
                            lod_obs_miss_c,
                            sigma_tobit,
                            log_p_mcar,
                            log_1m_p_mcar,
                            max_iter=max_iter_i,
                            tol=tol_f,
                            extra_starts=(mu_null_0, 0.0),
                        )
                    mu_sp_hat, ll_sp_hat = _tobit_em_1d_centered(
                        y_sp_c,
                        lod_sp_miss_c,
                        sigma_tobit,
                        log_p_mcar,
                        log_1m_p_mcar,
                        max_iter=max_iter_i,
                        tol=tol_f,
                        extra_starts=(mu_null_0, float(y_sp_c[0])),
                    )
                    ll_full_tot = max(ll_obs_hat + ll_sp_hat, ll_null_tot)
                    delta_hat = mu_obs_hat - mu_sp_hat
                else:
                    d_sp = -y_sp_singleton_c if math.isfinite(y_sp_singleton_c) else 0.0
                    d_lod_pos = max(0.0, delta_lod) if math.isfinite(delta_lod) else 0.0
                    delta_hat, ll_full_tot = _tobit_em_stratified_1vm(
                        active_strata_data,
                        mu_null_list,
                        ll_null_tot,
                        sigma_tobit,
                        log_p_mcar,
                        log_1m_p_mcar,
                        delta_starts=(
                            d_sp,
                            d_lod_pos,
                            max(d_sp, d_lod_pos) + sigma_tobit,
                            min(d_sp, 0.0) - sigma_tobit,
                        ),
                        max_iter=max_iter_i,
                        tol=tol_f,
                    )

            f_stat = max(2.0 * (ll_full_tot - ll_null_tot), 0.0)
            p_tobit = float(f_sf(f_stat, 1.0, df_tobit))
            if not math.isfinite(p_tobit):
                p_tobit = 1.0
            p_tobit = min(1.0, max(0.0, p_tobit))

            with np.errstate(over="ignore"):
                lfc_g = (
                    (contrast_unit if obs_is_case else -contrast_unit) * delta_hat
                    if math.isfinite(delta_hat)
                    else 0.0
                )
                if f_stat > 0.0 and abs(lfc_g) > 0.0:
                    se_g = abs(lfc_g) / math.sqrt(f_stat)
                else:
                    se_g = abs(contrast_unit) * sigma_tobit * math.sqrt(
                        1.0 / float(n_obs_act) + 1.0 / float(n_sp_tot_act)
                    )

            is_tobit_rescued[g] = True
            lfc_out[g] = lfc_g
            se_out[g] = se_g
            p_out[g] = p_tobit

    testable = (valid_part2 | is_tobit_rescued) & np.isfinite(p_out)

    if fdr_mode == "ihw":
        # Mask Tobit-rescued rows from IHW abundance stratification so detected-arm intensity
        # cannot leak into IHW weight learning; ihw_adjust assigns them neutral median-bin weights.
        cov_ihw = np.where(is_tobit_rescued, np.nan, mean_abund)
        ihw_res = ihw_adjust(p_out, covariate=cov_ihw, testable=testable)
        q_out = np.asarray(ihw_res["q_ihw"], dtype=np.float64)
    else:
        q_out = bh_adjust(p_out)

    out_tobit: dict[str, Any] = {
        "lfc_log2": lfc_out,
        "se_log2": se_out,
        "p_raw": p_out,
        "q_fdr": q_out,
        "testable": testable,
        "is_tobit_rescued": is_tobit_rescued,
        "p_mcar_est": p_mcar_est,
        "lod_per_sample": lod_per_sample,
        "base_result": base_res,
    }
    if return_evidence and G > 0 and N > 0:
        out_tobit["donor_evidence"] = build_proteomics_donor_evidence(
            Y,
            X_arr,
            c_arr,
            feature_ids=feature_ids,
            sample_ids=sample_ids,
            clusters=clusters,
            sigma_per_protein=np.asarray(base_res["sigma_robust"], dtype=np.float64),
        )
    return out_tobit


# ---------------------------------------------------------------------------
# Part 2C: Hierarchical Variance-Component Precursor Huber-Tobit-CR2 DE
# ---------------------------------------------------------------------------


def _mix_log_f_winsor_moments_vec(
    bin_dfs: np.ndarray,
    bin_ws: np.ndarray,
    d0_try: float,
    lo_q: float,
    hi_q: float,
    n_pts: int = 160,
) -> tuple[float, float]:
    """Vectorized exact Winsorized mean & variance of bias-centered log-F mixture (zero Python bin loop)."""
    ab = 0.5 * bin_dfs[:, None]  # (B, 1)
    a_min = float(np.min(ab))
    b_val = 0.5 * float(d0_try)
    # Fast exact scalar digamma/trigamma on b_val and a_min
    mu0 = float(_digamma_np(np.array([b_val]))[0]) - math.log(b_val)
    tri_a = float(1.0 / max(a_min, 1e-6) + 0.5 / max(a_min * a_min, 1e-12))
    tri_b = float(1.0 / max(b_val, 1e-6) + 0.5 / max(b_val * b_val, 1e-12))
    sd_max = math.sqrt(max(tri_a + tri_b, 1e-12))
    z_lo = -mu0 - max(10.0 * sd_max, 22.0 / max(a_min, 0.25))
    z_hi = -mu0 + max(10.0 * sd_max, 22.0 / max(b_val, 0.25))
    z_grid = np.linspace(z_lo, z_hi, n_pts)
    dz = z_grid[1] - z_grid[0]

    dig_ab = _digamma_np(ab[:, 0])[:, None]
    t_b = z_grid[None, :] - (math.log(b_val) - dig_ab)
    lp = ab * t_b - (ab + b_val) * np.logaddexp(0.0, t_b)
    lp -= np.max(lp, axis=1, keepdims=True)
    w_b = np.exp(lp)
    w_sum = np.sum(w_b, axis=1, keepdims=True)
    w_norm = np.divide(w_b, w_sum, out=np.zeros_like(w_b), where=w_sum > 0.0)
    p_mix = bin_ws @ w_norm
    tot_p = float(np.sum(p_mix))
    if tot_p <= 0.0:
        return 0.0, 0.0
    p_mix /= tot_p
    cdf_hi = np.cumsum(p_mix)
    edges = np.empty(n_pts + 1, dtype=np.float64)
    edges[0] = z_grid[0] - 0.5 * dz
    edges[1:] = z_grid + 0.5 * dz
    cdf_edges = np.empty(n_pts + 1, dtype=np.float64)
    cdf_edges[0] = 0.0
    cdf_edges[1:] = cdf_hi
    zl = float(np.interp(lo_q, cdf_edges, edges))
    zh = float(np.interp(1.0 - hi_q, cdf_edges, edges))
    zw = np.clip(z_grid, zl, zh)
    m_w = float(np.dot(p_mix, zw))
    v_w = float(np.dot(p_mix, (zw - m_w) ** 2))
    return m_w, v_w


def _smyth_eb_robust_fast(
    s2: np.ndarray,
    df: np.ndarray,
    *,
    robust: bool = True,
    winsor_tail: tuple[float, float] = (0.05, 0.10),
    d0_cap: float = 50.0,
    compute_per_gene_d0: bool = True,
) -> tuple[float, float, np.ndarray]:
    """Exact Smyth (2004) + Phipson (2016) Winsorized log-F EB with vectorized OpenMP F-tail bisection."""
    s2_arr = np.asarray(s2, dtype=np.float64).ravel()
    df_arr = np.asarray(df, dtype=np.float64).ravel()
    n = s2_arr.size
    if n == 0:
        return 0.0, 1.0, np.empty(0, dtype=np.float64)
    valid = np.isfinite(s2_arr) & (s2_arr > 0.0) & np.isfinite(df_arr) & (df_arr > 0.0)
    nv = int(np.sum(valid))
    if nv < 2:
        return 0.0, 1.0, np.zeros(n, dtype=np.float64)

    s2_v = s2_arr[valid]
    df_v = np.maximum(df_arr[valid], 1.0)
    if (not robust) or nv < 30:
        d0, s0, _ = _smyth_eb_parameters_pure(s2_v, df_v)
        d0_c = min(float(d0), float(d0_cap))
        return d0_c, float(s0), np.where(valid, d0_c, 0.0)

    lo_q, hi_q = float(winsor_tail[0]), float(winsor_tail[1])
    log_s2 = np.log(np.maximum(s2_v, 1e-300))
    half_d = 0.5 * df_v
    z_v = log_s2 - _digamma_np(half_d) + np.log(half_d)
    lo_v = float(np.quantile(z_v, lo_q))
    hi_v = float(np.quantile(z_v, 1.0 - hi_q))
    zw = np.clip(z_v, lo_v, hi_v)
    emp_mu = float(np.mean(zw))
    emp_var = float(np.var(zw, ddof=1))

    df_med = float(np.median(df_v))
    if float(np.max(df_v) - np.min(df_v)) <= 1e-8 * max(df_med, 1.0):
        bin_dfs = np.array([df_med], dtype=np.float64)
        bin_ws = np.array([1.0], dtype=np.float64)
    else:
        chunks = np.array_split(np.sort(df_v), 8)
        bin_dfs = np.array([float(np.median(ch)) for ch in chunks if ch.size > 0], dtype=np.float64)
        bin_ws = np.array([float(ch.size) / float(nv) for ch in chunks if ch.size > 0], dtype=np.float64)

    _, v_inf = _mix_log_f_winsor_moments_vec(bin_dfs, bin_ws, 1e6, lo_q, hi_q)
    _, v_min = _mix_log_f_winsor_moments_vec(bin_dfs, bin_ws, 1e-2, lo_q, hi_q)
    if emp_var <= v_inf + 1e-9:
        d0 = 1e6
    elif emp_var >= v_min:
        d0 = 1e-2
    else:
        lo_l, hi_l = math.log(1e-2), math.log(1e6)
        for _ in range(26):
            mid_l = 0.5 * (lo_l + hi_l)
            _, vm = _mix_log_f_winsor_moments_vec(bin_dfs, bin_ws, math.exp(mid_l), lo_q, hi_q)
            if vm > emp_var:
                lo_l = mid_l
            else:
                hi_l = mid_l
        d0 = math.exp(0.5 * (lo_l + hi_l))

    mu_th, _ = _mix_log_f_winsor_moments_vec(bin_dfs, bin_ws, d0, lo_q, hi_q)
    s0 = float(np.clip(math.exp(np.clip(emp_mu - mu_th, -700.0, 700.0)), 0.01, 100.0))
    d0_c = min(float(d0), float(d0_cap))
    if not compute_per_gene_d0:
        return d0_c, s0, np.where(valid, d0_c, 0.0)

    # Vectorized Phipson (2016) empirical tail-rank outlier reduction (20 vectorized OpenMP f_sf calls)
    # Use exact average midranks for ties so results are strictly invariant to feature order
    f_stat = np.maximum(s2_v / max(s0, 1e-300), 1e-12)
    p_upper = np.asarray(f_sf(f_stat, df_v, np.full(nv, max(d0_c, 1e-3))), dtype=np.float64)
    order_desc = np.argsort(p_upper, kind="mergesort")
    p_sorted = p_upper[order_desc]
    change = np.empty(nv + 1, dtype=bool)
    change[0] = True
    change[nv] = True
    if nv > 1:
        change[1:nv] = ~(p_sorted[1:] == p_sorted[:-1])
    starts = np.flatnonzero(change[:-1])
    ends = np.flatnonzero(change[1:]) + 1
    mid_vals = (0.5 * (starts + ends - 1) + 0.5) / float(nv)
    ranks_desc = np.empty(nv, dtype=np.float64)
    ranks_desc[order_desc] = np.repeat(mid_vals, ends - starts)
    d0_v = np.full(nv, d0_c, dtype=np.float64)
    out_idx = np.flatnonzero(np.isfinite(p_upper) & (f_stat > 1.0) & (p_upper < ranks_desc) & (p_upper < 0.05))
    if out_idx.size > 0:
        fi = f_stat[out_idx]
        dfi = df_v[out_idx]
        target_p = ranks_desc[out_idx]
        p_lo_end = np.asarray(f_sf(fi, dfi, np.full(out_idx.size, 1e-3)), dtype=np.float64)
        zero_out = p_lo_end <= target_p
        d0_sub = np.zeros(out_idx.size, dtype=np.float64)
        active = ~zero_out
        if np.any(active):
            fa = fi[active]
            dfa = dfi[active]
            tpa = target_p[active]
            lo_o = np.full(fa.size, math.log(1e-3), dtype=np.float64)
            hi_o = np.full(fa.size, math.log(max(d0_c, 1e-3)), dtype=np.float64)
            for _ in range(20):
                mid_o = 0.5 * (lo_o + hi_o)
                pm = np.asarray(f_sf(fa, dfa, np.exp(mid_o)), dtype=np.float64)
                lo_o = np.where(pm > tpa, mid_o, lo_o)
                hi_o = np.where(pm > tpa, hi_o, mid_o)
            d0_sub[active] = np.exp(0.5 * (lo_o + hi_o))
        d0_v[out_idx] = d0_sub

    out_d0 = np.zeros(n, dtype=np.float64)
    out_d0[valid] = d0_v
    return d0_c, s0, out_d0


def _solve_bio_variance_prior(
    log_s2_run: np.ndarray,
    df_run: np.ndarray,
    s2_meas: np.ndarray,
    winsor_tail: tuple[float, float] = (0.05, 0.10),
) -> tuple[float, float]:
    """Solve scale-invariantly for proteome-wide biological variance prior ``b* = sigma_{0,bio}^2 >= 0``.

    Finds the unique root ``b* >= 0`` such that the Winsorized mean of the df-debiased log-ratio
    ``log(s2_run) - log(max(b + s2_meas, eps)) - psi(df/2) + log(df/2)`` equals zero.
    Returns ``(b_star, eps_floor)``.
    """
    valid = (
        np.isfinite(log_s2_run)
        & np.isfinite(df_run)
        & (df_run > 0.0)
        & np.isfinite(s2_meas)
        & (s2_meas >= 0.0)
    )
    if int(np.sum(valid)) < 2:
        return 0.0, 1e-12

    ls2 = log_s2_run[valid]
    df_v = np.maximum(df_run[valid], 1.0)
    sm = s2_meas[valid]
    half_d = 0.5 * df_v
    y_bc = ls2 - _digamma_np(half_d) + np.log(half_d)
    med_ybc = float(np.median(y_bc))
    # Dimensionless scaling around log_ref so extreme scales (1e-250 to 1e+250) never clip or overflow
    pos_sm = sm > 0.0
    max_log_sm = float(np.max(np.log(sm[pos_sm]))) if np.any(pos_sm) else -np.inf
    log_ref = max(med_ybc, max_log_sm) if math.isfinite(max_log_sm) else med_ybc
    if not math.isfinite(log_ref):
        return 0.0, 1e-12
    y_bc_n = y_bc - log_ref
    sm_n = np.where(pos_sm, np.exp(np.clip(np.log(np.where(pos_sm, sm, 1.0)) - log_ref, -700.0, 700.0)), 0.0)
    eps_n = 1e-12
    eps_floor = math.exp(float(np.clip(log_ref + math.log(eps_n), -745.0, 709.0)))

    lo_q, hi_q = float(winsor_tail[0]), float(winsor_tail[1])

    def _obj(b_norm: float) -> float:
        r = y_bc_n - np.log(np.maximum(b_norm + sm_n, eps_n))
        if r.size >= 10:
            ql = float(np.quantile(r, lo_q))
            qh = float(np.quantile(r, 1.0 - hi_q))
            return float(np.mean(np.clip(r, ql, qh)))
        return float(np.mean(r))

    if np.any(pos_sm) and _obj(0.0) <= 0.0:
        return 0.0, eps_floor

    lo = 0.0
    hi = 4.0
    for _ in range(120):
        if _obj(hi) <= 0.0 or hi >= 1e150:
            break
        hi *= 4.0
    if _obj(hi) > 0.0:
        b_star = math.exp(float(np.clip(log_ref + math.log(hi), -745.0, 709.0)))
        return b_star, eps_floor

    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if (hi - lo) <= 1e-12 * max(hi, eps_n):
            break
        if _obj(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    b_n_star = 0.5 * (lo + hi)
    if b_n_star <= 0.0:
        return 0.0, eps_floor
    b_star = math.exp(float(np.clip(log_ref + math.log(b_n_star), -745.0, 709.0)))
    return b_star, eps_floor


def _eb_moderate_tau2(
    tau2_raw: np.ndarray,
    df_pep: np.ndarray,
    n_pep_used: np.ndarray,
    mean_abund: np.ndarray,
    *,
    eb_trend: bool,
    eb_robust: bool,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Empirical Bayes moderation of within-protein peptide variance ``tau_g^2`` using genuine ``df_pep``.

    Excludes structural zero-MAD artifacts (e.g. ``df_pep == 1`` where >50% of residuals have
    leverage 1) when estimating the proteome-wide peptide variance prior, stabilizes low-df
    multi-peptide proteins toward the intensity-trended peptide noise prior, and assigns
    1-peptide proteins (``df_pep == 0``) the intensity-predicted single-peptide noise prior.

    Returns ``(tau2_mod, d0_tau, clean_mod_mask)``.
    """
    G = tau2_raw.size
    tau2_mod = np.zeros(G, dtype=np.float64)
    has_pos = (df_pep >= 1.0) & np.isfinite(tau2_raw) & (tau2_raw > 0.0)
    if not np.any(has_pos):
        return tau2_mod, 0.0, np.zeros(G, dtype=bool)

    # Use upper-decile reference scale so even majority-sparse panels never collapse the floor
    ref_raw = float(np.quantile(tau2_raw[has_pos], 0.90))
    clean_floor = 1e-10 * ref_raw
    clean_mod = has_pos & (tau2_raw > clean_floor)
    clean_fit = (df_pep >= 2.0) & clean_mod
    if int(np.sum(clean_fit)) < 10:
        clean_fit = clean_mod
    n_fit = int(np.sum(clean_fit))
    if n_fit < 10:
        med_use = float(np.median(tau2_raw[clean_mod])) if np.any(clean_mod) else float(np.median(tau2_raw[has_pos]))
        tau2_mod = np.where(clean_mod, tau2_raw, np.where(n_pep_used >= 1, med_use, 0.0))
        return tau2_mod, 0.0, clean_mod

    df_t = np.maximum(df_pep[clean_fit], 1.0)
    lt2 = np.log(np.maximum(tau2_raw[clean_fit], 1e-300))
    if eb_trend and np.any(np.isfinite(mean_abund[clean_fit])):
        half_d = 0.5 * df_t
        z_bc = lt2 - _digamma_np(half_d) + np.log(half_d)
        ab_t = mean_abund[clean_fit]
        fin_ab = np.isfinite(ab_t)
        if int(np.sum(fin_ab)) >= 20:
            ab_med = float(np.median(ab_t[fin_ab]))
            ab_t_fill = np.where(fin_ab, ab_t, ab_med)
            trend_t = _lowess_1d_trend(ab_t_fill, z_bc, frac=0.35)
            ord_ab = np.argsort(ab_t_fill, kind="mergesort")
            trend_all = np.interp(
                np.where(np.isfinite(mean_abund), mean_abund, ab_med),
                ab_t_fill[ord_ab],
                trend_t[ord_ab],
            )
        else:
            med_l = float(np.median(lt2))
            trend_t = np.full(n_fit, med_l, dtype=np.float64)
            trend_all = np.full(G, med_l, dtype=np.float64)
    else:
        med_l = float(np.median(lt2))
        trend_t = np.full(n_fit, med_l, dtype=np.float64)
        trend_all = np.full(G, med_l, dtype=np.float64)

    rel_t = np.exp(np.clip(lt2 - trend_t, -700.0, 700.0))
    d0_tau, s0_rel, _ = _smyth_eb_robust_fast(
        rel_t, df_t, robust=eb_robust, d0_cap=50.0, compute_per_gene_d0=False
    )
    prior_all = np.exp(np.clip(math.log(max(float(s0_rel), 1e-300)) + trend_all, -700.0, 700.0))

    # Apply Smyth shrinkage to all clean multi-peptide proteins
    if np.any(clean_mod):
        df_m = np.maximum(df_pep[clean_mod], 1.0)
        tau2_mod[clean_mod] = (df_m * tau2_raw[clean_mod] + d0_tau * prior_all[clean_mod]) / (df_m + d0_tau)
    # 1-peptide proteins and zero-MAD sparse-leverage artifacts inherit intensity-matched prior
    fallback_m = (~clean_mod) & (n_pep_used >= 1)
    if np.any(fallback_m):
        tau2_mod[fallback_m] = prior_all[fallback_m]

    return tau2_mod, float(d0_tau), clean_mod


def _solve_tobit_em_1d_batch(
    y_obs_list: list[np.ndarray],
    lod_miss_list: list[np.ndarray],
    sigmas: list[float],
    log_p_mcar: float,
    log_1m_p_mcar: float,
    *,
    extra_starts_list: list[tuple[float, ...]] | None = None,
    max_iter: int,
    tol: float,
    use_native: bool,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch batch 1D Mixture MNAR+MCAR Tobit EM to C++17 OpenMP or pure-NumPy fallback."""
    n_t = len(y_obs_list)
    if n_t == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if use_native and has_core_symbol("quickmaffs_tobit_em_1d_batch_f64"):
        ext_arrs = (
            [np.asarray(es, dtype=np.float64) for es in extra_starts_list]
            if extra_starts_list is not None
            else None
        )
        return tobit_em_1d_batch_native(
            y_obs_list,
            lod_miss_list,
            np.asarray(sigmas, dtype=np.float64),
            log_p_mcar,
            log_1m_p_mcar,
            extra_starts_list=ext_arrs,
            max_iter=max_iter,
            tol=tol,
            n_threads=n_threads,
        )
    out_mu = np.empty(n_t, dtype=np.float64)
    out_ll = np.empty(n_t, dtype=np.float64)
    for i in range(n_t):
        es = extra_starts_list[i] if extra_starts_list is not None else ()
        mu_i, ll_i = _tobit_em_1d_centered(
            y_obs_list[i],
            lod_miss_list[i],
            sigmas[i],
            log_p_mcar,
            log_1m_p_mcar,
            max_iter=max_iter,
            tol=tol,
            extra_starts=es,
        )
        out_mu[i] = mu_i
        out_ll[i] = ll_i
    return out_mu, out_ll


def run_precursor_huber_tobit_de(
    log2_precursors: np.ndarray,
    protein_ids: np.ndarray | Sequence[Any],
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    c_huber_precursor: float = 1.345,
    max_iter_precursor: int = 20,
    tol_precursor: float = 1e-6,
    mode_normalize: bool = True,
    lod_quantile: float = 0.05,
    lod_values: np.ndarray | None = None,
    p_mcar: float | str = "auto",
    variance_estimator: str = "moderated_hc2",
    c_huber: float | str = "adaptive",
    eb_mode: str = "two_sided",
    eb_trend: bool = True,
    eb_robust: bool = True,
    eb_small_n_threshold: float = 30.0,
    lod_variance_inflation: float = 1.5,
    fdr_method: str = "bh",
    max_iter: int = 40,
    tol: float = 1e-6,
    use_native: bool = True,
    n_threads: int = 0,
    use_precursor_count_eb: bool = True,
) -> dict[str, Any]:
    """Single-Pass C++17 OpenMP Precursor Huber-Tobit-CR2 Differential Expression (QuickMAFFS v1.3).

    Unifies precursor-level Huber summarization with hierarchical variance-component run-level
    inference in a single pipeline (zero SciPy):

    1. Runs C++17 OpenMP ``quickmaffs_precursor_huber_f64`` (with pure-NumPy fallback) to extract
       run-level protein abundances ``M_prot``, exact within-protein residual variance ``tau2``,
       genuine within-protein residual ``df_pep``, and run-level measurement covariance
       ``C_meas = tau2 * L_{mu,mu}^+`` (masking disconnected peptide-sample components to ``NaN``).
    2. Stabilizes ``tau2`` via intensity-trended robust Smyth EB using genuine ``df_pep``
       (assigning 1-peptide proteins the intensity-matched single-peptide noise prior) and
       computes exact contrast measurement variance ``v_meas = a_g^T C_meas_tilde a_g`` and
       average per-run measurement variance ``c_bar_meas``.
    3. Decomposes observed run-level variance into biological + measurement components
       ``s_{0,tot,g}^2 = s_{0,bio}^2 + s_{meas,g}^2`` (with optional residual abundance trend)
       for Part-2 observed both-arms proteins under ``"moderated_hc2"`` (per-arm Behrens-Fisher
       attenuation) or ``"hc3"``/``"hc2"``, strictly preserving run-level sandwich robustness
       and run-level degrees of freedom (**zero pseudo-replication** regardless of peptide count).
    4. Propagates protein-specific total prior variance ``s_{0,bio,low}^2 + c_bar_meas_g``
       directly into the monotone Mixture MNAR+MCAR Left-Censored Tobit-EB profile LRT for
       one-arm absent (``0 vs m``) and singleton partial-dropout (``1 vs m``) proteins.
    """
    ve_norm = variance_estimator.strip().lower() if isinstance(variance_estimator, str) else ""
    if ve_norm not in ("moderated_hc2", "hc3", "hc2"):
        raise ValueError(
            f"variance_estimator must be 'moderated_hc2', 'hc3', or 'hc2', got {variance_estimator!r}."
        )
    if not isinstance(eb_mode, str) or eb_mode not in ("two_sided", "upward_safe"):
        raise ValueError(f"eb_mode must be 'two_sided' or 'upward_safe', got {eb_mode!r}.")
    if not isinstance(eb_trend, (bool, np.bool_)):
        raise ValueError(f"eb_trend must be a bool, got {eb_trend!r}.")
    if not isinstance(eb_robust, (bool, np.bool_)):
        raise ValueError(f"eb_robust must be a bool, got {eb_robust!r}.")
    if not isinstance(use_native, (bool, np.bool_)):
        raise ValueError(f"use_native must be a bool, got {use_native!r}.")
    if not isinstance(mode_normalize, (bool, np.bool_)):
        raise ValueError(f"mode_normalize must be a bool, got {mode_normalize!r}.")
    if not isinstance(use_precursor_count_eb, (bool, np.bool_)):
        raise ValueError(
            f"use_precursor_count_eb must be a bool, got {use_precursor_count_eb!r}."
        )
    use_k_eb = bool(use_precursor_count_eb)

    if isinstance(lod_quantile, (bool, np.bool_, str, bytes)):
        raise ValueError(f"lod_quantile must be a float in (0, 1), got {lod_quantile!r}.")
    lod_q = float(lod_quantile)
    if not math.isfinite(lod_q) or not (0.0 < lod_q < 1.0):
        raise ValueError(f"lod_quantile must be strictly in (0, 1), got {lod_quantile!r}.")

    if isinstance(p_mcar, str):
        if p_mcar.strip().lower() != "auto":
            raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.")
        p_mcar_auto = True
        p_mcar_fixed = 0.0
    elif isinstance(p_mcar, (bool, np.bool_, bytes)):
        raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.")
    else:
        p_mcar_fixed = float(p_mcar)
        if not math.isfinite(p_mcar_fixed) or not (1e-6 <= p_mcar_fixed <= 0.50):
            raise ValueError(f"p_mcar must be in [1e-6, 0.50], got {p_mcar!r}.")
        p_mcar_auto = False

    if isinstance(lod_variance_inflation, (bool, np.bool_, str, bytes)):
        raise ValueError(f"lod_variance_inflation must be finite and > 0, got {lod_variance_inflation!r}.")
    lvi = float(lod_variance_inflation)
    if not math.isfinite(lvi) or lvi <= 0.0:
        raise ValueError(f"lod_variance_inflation must be finite and > 0, got {lod_variance_inflation!r}.")

    if not isinstance(fdr_method, str) or fdr_method.strip().lower() not in ("bh", "ihw"):
        raise ValueError(f"fdr_method must be 'bh' or 'ihw', got {fdr_method!r}.")
    fdr_mode = fdr_method.strip().lower()

    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    max_iter_i = int(max_iter)

    if isinstance(tol, (bool, np.bool_, str, bytes)):
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")

    X_arr = _as_real_2d_float(X, "X")
    c_arr = _as_real_1d_float(contrast, "contrast")

    # Overflow/underflow-free power-of-2 global response prescaling for extreme inputs (e.g. 1e155 / 1e-160)
    Y_prec_in = _as_real_2d_float(log2_precursors, "log2_precursors")
    fin_prec = np.isfinite(Y_prec_in)
    y_glob_scale = 1.0
    log_yg = 0.0
    if np.any(fin_prec):
        y_peak_in = float(np.max(np.abs(Y_prec_in[fin_prec])))
        if math.isfinite(y_peak_in) and (y_peak_in > 1e50 or (0.0 < y_peak_in < 1e-50)):
            y_glob_scale = math.ldexp(1.0, int(round(math.log2(y_peak_in))))
            log_yg = math.log(y_glob_scale)
    Y_prec_work = (Y_prec_in / y_glob_scale) if y_glob_scale != 1.0 else Y_prec_in

    # Stage 1: Single-pass C++17 OpenMP precursor Huber summarization + measurement covariance
    summ = summarize_peptides_huber(
        Y_prec_work,
        protein_ids,
        c_huber=c_huber_precursor,
        max_iter=max_iter_precursor,
        tol=tol_precursor,
        mode_normalize=bool(mode_normalize),
        use_native=bool(use_native),
        n_threads=n_threads,
        return_cov_meas=True,
    )
    unique_prots = summ["protein_ids"]
    Y = np.asarray(summ["log2_abundance"], dtype=np.float64)
    tau2_raw = np.asarray(summ["tau2"], dtype=np.float64)
    df_pep = np.asarray(summ["df_pep"], dtype=np.float64)
    n_pep = np.asarray(summ["n_peptides"], dtype=np.int64)
    n_pep_used = np.asarray(summ["n_peptides_used"], dtype=np.int64)
    n_disc = np.asarray(summ["n_disconnected_runs_masked"], dtype=np.int64)
    mode_shifts = np.asarray(summ["mode_shifts"], dtype=np.float64)
    cov_meas_raw = np.asarray(summ["cov_meas"], dtype=np.float64)
    cov_is_full = bool(summ["cov_meas_is_full"])

    G, N = Y.shape
    if X_arr.shape[0] != N:
        raise ValueError(f"X rows ({X_arr.shape[0]}) must match precursor sample count ({N}).")

    if lod_values is not None:
        lod_arr = _as_real_1d_float(lod_values, "lod_values")
        if lod_arr.shape != (N,):
            raise ValueError(f"lod_values length ({lod_arr.size}) must match N={N}.")
        if not np.all(np.isfinite(lod_arr)):
            raise ValueError("lod_values must contain only finite values.")
        if y_glob_scale != 1.0:
            lod_arr = lod_arr / y_glob_scale
    else:
        lod_arr = None

    Q_full, Q_null, w_dual_u, c_q_u, c_scale = _reduce_design_invariant(X_arr, c_arr)
    c_u = c_arr.astype(np.float64, copy=True) / c_scale
    log_c_scale2 = 2.0 * math.log(c_scale)

    obs = np.isfinite(Y)
    n_obs_row = np.sum(obs, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        mean_abund = np.divide(
            np.sum(np.where(obs, Y, 0.0), axis=1),
            np.maximum(n_obs_row, 1),
            out=np.full(G, np.nan, dtype=np.float64),
            where=n_obs_row > 0,
        )

    # Stage 2: Empirical Bayes moderation of within-protein peptide variance tau_g^2
    tau2_mod, d0_tau, clean_tau_mask = _eb_moderate_tau2(
        tau2_raw,
        df_pep,
        n_pep_used,
        mean_abund,
        eb_trend=bool(eb_trend),
        eb_robust=bool(eb_robust),
    )

    # Exact unweighted Schur-Laplacian pseudoinverse for fallback multi-peptide proteins
    # (so single-run peptides contribute exact 0 precision) + exact disconnected-run mask
    fallback_multi_mask = (~clean_tau_mask) & (n_pep_used >= 2) & (n_obs_row >= 2)
    need_raw_groups = bool(np.any(fallback_multi_mask) or np.any(n_disc > 0))
    fallback_pinv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    disconn_runs_map: dict[int, np.ndarray] = {}
    if need_raw_groups and G > 0 and N > 0:
        Y_prec_raw = _as_real_2d_float(log2_precursors, "log2_precursors")
        if (
            isinstance(protein_ids, np.ndarray)
            and (not isinstance(protein_ids, np.ma.MaskedArray))
            and protein_ids.ndim == 1
            and protein_ids.dtype.kind in ("U", "S")
        ):
            _, inv_raw = np.unique(protein_ids, return_inverse=True)
        elif isinstance(protein_ids, (list, tuple)) or (
            isinstance(protein_ids, np.ndarray)
            and (not isinstance(protein_ids, np.ma.MaskedArray))
            and protein_ids.ndim == 1
            and protein_ids.dtype == object
        ):
            seq_p = protein_ids.tolist() if isinstance(protein_ids, np.ndarray) else protein_ids
            if len(seq_p) == Y_prec_raw.shape[0] and all(
                (type(s) is str and len(s) > 0 and not s.isspace()) for s in seq_p
            ):
                lut_raw = {k: i for i, k in enumerate(unique_prots.tolist())}
                inv_raw = np.fromiter((lut_raw[s] for s in seq_p), dtype=np.int64, count=len(seq_p))
            else:
                _, inv_raw = factor_ids(protein_ids, "protein_ids")
        else:
            _, inv_raw = factor_ids(protein_ids, "protein_ids")
        ord_raw = np.argsort(inv_raw, kind="mergesort")
        off_raw = np.empty(G + 1, dtype=np.int64)
        off_raw[0] = 0
        np.cumsum(n_pep, out=off_raw[1:])

        for g_fb in np.flatnonzero(fallback_multi_mask):
            g_i = int(g_fb)
            rows_g = ord_raw[int(off_raw[g_i]) : int(off_raw[g_i + 1])]
            obs_sub_g = np.isfinite(Y_prec_raw[rows_g])
            kept_s_g = np.flatnonzero(obs[g_i])
            L_pinv_g = _unweighted_laplacian_pinv(obs_sub_g, kept_s_g)
            if L_pinv_g is not None:
                fallback_pinv[g_i] = (kept_s_g, L_pinv_g)

        for g_dc in np.flatnonzero(n_disc > 0):
            g_i = int(g_dc)
            rows_g = ord_raw[int(off_raw[g_i]) : int(off_raw[g_i + 1])]
            raw_obs_g = np.any(np.isfinite(Y_prec_raw[rows_g]), axis=0)
            disconn_runs_map[g_i] = raw_obs_g & (~obs[g_i])

    # Average per-run measurement variance c_bar_meas_g and exact effective precursor count K_g^eff
    c_bar_meas = np.zeros(G, dtype=np.float64)
    k_eff = np.full(G, np.nan, dtype=np.float64)
    if G > 0 and N > 0:
        if cov_is_full:
            tr_cov = np.einsum("gii->g", cov_meas_raw)
        else:
            tr_cov = np.sum(cov_meas_raw, axis=1)
        has_cov = clean_tau_mask & (n_obs_row >= 2)
        if np.any(has_cov):
            sf_c = tau2_mod[has_cov] / tau2_raw[has_cov]
            c_bar_meas[has_cov] = np.maximum(
                sf_c * tr_cov[has_cov] / np.maximum(n_obs_row[has_cov].astype(np.float64) - 1.0, 1.0),
                0.0,
            )
            tr_pinv_hc = tr_cov[has_cov] / np.maximum(tau2_raw[has_cov], 1e-300)
            k_eff[has_cov] = np.where(
                tr_pinv_hc > 0.0,
                np.minimum(
                    (n_obs_row[has_cov].astype(np.float64) - 1.0) / np.maximum(tr_pinv_hc, 1e-300),
                    np.maximum(n_pep_used[has_cov].astype(np.float64), 1.0),
                ),
                1.0,
            )
        one_pep_m = (n_pep_used == 1) & (n_obs_row >= 1)
        if np.any(one_pep_m):
            c_bar_meas[one_pep_m] = np.maximum(tau2_mod[one_pep_m], 0.0)
            k_eff[one_pep_m] = 1.0
        fallback_multi = (~has_cov) & (n_pep_used >= 2)
        if np.any(fallback_multi):
            for g_fb in np.flatnonzero(fallback_multi):
                g_i = int(g_fb)
                if g_i in fallback_pinv:
                    kept_s_g, L_pinv_g = fallback_pinv[g_i]
                    tr_lp = float(np.trace(L_pinv_g))
                    c_bar_meas[g_i] = max(
                        float(tau2_mod[g_i]) * tr_lp / max(float(kept_s_g.size - 1), 1.0),
                        0.0,
                    )
                    if tr_lp > 0.0 and kept_s_g.size >= 2:
                        k_eff[g_i] = float(
                            min(
                                float(kept_s_g.size - 1) / tr_lp,
                                float(max(int(n_pep_used[g_i]), 1)),
                            )
                        )
                    else:
                        k_eff[g_i] = 1.0
                else:
                    c_bar_meas[g_i] = max(float(tau2_mod[g_i]), 0.0)
                    if n_obs_row[g_i] >= 1:
                        k_eff[g_i] = 1.0

    # Stage 3: Raw run-level regression (C++17 OpenMP quickmaffs_fit_tmt_cr2_f64_v3, no blind EB yet)
    # Precursor-summarized proteins carry heterogeneous per-run measurement variance Cov_meas, so
    # moderated_hc2 uses jackknife HC3 leverage (1/(1-h)^2) to prevent s2_hc2 < s2_meas collapse.
    raw_ve = "hc3" if ve_norm == "moderated_hc2" else ve_norm
    base_res = run_tmt_plex_proteomics(
        Y,
        X_arr,
        c_arr,
        plex_ids=None,
        c_huber=c_huber,
        variance_estimator=raw_ve,
        eb_small_n_threshold=0.0,
        eb_mode=eb_mode,
        eb_trend=False,
        eb_robust=False,
        use_native=bool(use_native),
        n_threads=n_threads,
        singleton_arm_backstop=False,
        mode_shift_warn_threshold=None,
    )

    p2_valid = np.asarray(base_res["valid_protein"], dtype=bool)
    p2_conv = np.asarray(base_res["converged"], dtype=bool)
    p2_beta = np.asarray(base_res["beta"], dtype=np.float64)
    p2_lfc = np.asarray(base_res["lfc_log2"], dtype=np.float64)
    p2_se = np.asarray(base_res["se_log2"], dtype=np.float64).copy()
    p2_se_mod = np.asarray(base_res["se_model_log2"], dtype=np.float64)
    p2_t = np.asarray(base_res["t_stat"], dtype=np.float64).copy()
    p2_df = np.asarray(base_res["df_eff"], dtype=np.float64).copy()
    p2_p = np.asarray(base_res["p_raw"], dtype=np.float64).copy()
    p2_sig = np.asarray(base_res["sigma_robust"], dtype=np.float64)
    unrep = (p2_se == 1e6) & (p2_t == 0.0) & (p2_p == 1.0)
    valid_part2 = (
        p2_valid
        & p2_conv
        & (~unrep)
        & np.isfinite(p2_p)
        & np.isfinite(p2_lfc)
        & np.isfinite(p2_se)
    )

    # Stage 4: Exact contrast measurement variance + hierarchical 2D (A_g, log K_g^eff) EB (Part 2)
    v_meas_contrast = np.full(G, np.nan, dtype=np.float64)
    s2_meas_equiv = np.full(G, np.nan, dtype=np.float64)
    s2_bio_prior = 0.0
    eps_bio_prior = 1e-12
    eb_surf_meta: dict[str, Any] | None = None
    omh_w_sum = 0.0
    omh_n_sum = 0.0

    cand_idx = np.flatnonzero(valid_part2)
    M_c = int(cand_idx.size)
    if M_c > 0:
        is_bin_full = _is_full_binary_contrast(X_arr, c_arr)
        is_bin_s, case_m_s, ctrl_m_s, strata_s, n_strata_s, n_both_s, log_c_unit2_s = (
            _extract_binary_strata_design(X_arr, c_arr)
        )
        is_stratified_multi = bool(is_bin_s and (n_both_s >= 2))
        is_adaptive_h = isinstance(c_huber, str) and c_huber.strip().lower() == "adaptive"
        c_num_h = 1.8 if is_adaptive_h else float(c_huber)
        # HC3 divides residuals by (1 - h)^2; track active-leverage factor for Tobit conversion
        lev_is_hc3 = ve_norm in ("moderated_hc2", "hc3")

        df_bm_arr = np.full(M_c, np.nan, dtype=np.float64)
        log_s2_hc2 = np.full(M_c, np.nan, dtype=np.float64)
        log_v_des = np.full(M_c, np.nan, dtype=np.float64)
        s2_meas_c = np.zeros(M_c, dtype=np.float64)
        use_arm = np.zeros(M_c, dtype=bool)
        w0_arr = np.zeros(M_c, dtype=np.float64)
        w1_arr = np.zeros(M_c, dtype=np.float64)
        df0_arr = np.ones(M_c, dtype=np.float64)
        df1_arr = np.ones(M_c, dtype=np.float64)
        rho01_arr = np.zeros(M_c, dtype=np.float64)
        log_s2_0_arr = np.full(M_c, -np.inf, dtype=np.float64)
        log_s2_1_arr = np.full(M_c, -np.inf, dtype=np.float64)
        mean_abund_c = np.full(M_c, np.nan, dtype=np.float64)
        ok_c = np.zeros(M_c, dtype=bool)

        pat_groups: dict[bytes, list[int]] = {}
        for pos, g in enumerate(cand_idx):
            key = obs[g].tobytes()
            pat_groups.setdefault(key, []).append(pos)

        for pos_list in pat_groups.values():
            g0 = int(cand_idx[pos_list[0]])
            obs_m = obs[g0]
            m = int(np.sum(obs_m))
            X_o = X_arr[obs_m]
            svd_info = _obs_svd_basis(X_o, c_u)
            if svd_info is None:
                continue
            Q, c_q_unit, rank, log_v_des_ols_u = svd_info
            cq_u_norm2 = float(np.dot(c_q_unit, c_q_unit))
            log_cq_scale2 = log_v_des_ols_u - math.log(cq_u_norm2)
            a_u = Q @ c_q_unit
            a_u_norm2 = float(np.dot(a_u, a_u))
            if not (math.isfinite(a_u_norm2) and a_u_norm2 > 0.0):
                continue
            # Unit-norm contrast direction in observed run space (scale-invariant!)
            a_dir = a_u / math.sqrt(a_u_norm2)
            a_dir_cent_norm2 = max(1.0 - (float(np.sum(a_dir)) ** 2) / float(m), 0.0)
            log_v_des_blk = log_v_des_ols_u + log_c_scale2

            pos_arr = np.asarray(pos_list, dtype=np.intp)
            g_arr = cand_idx[pos_arr]
            # Vectorized exact contrast measurement variance per protein in this pattern block:
            # s2_meas_g = (a_dir^T C_meas_tilde_g a_dir) = v_meas_g / v_des_g
            df_blk = df_pep[g_arr]
            t2r_blk = tau2_raw[g_arr]
            t2m_blk = tau2_mod[g_arr]
            npu_blk = n_pep_used[g_arr]
            sm_blk = np.zeros(pos_arr.size, dtype=np.float64)

            has_cov_blk = clean_tau_mask[g_arr]
            if np.any(has_cov_blk):
                g_hc = g_arr[has_cov_blk]
                sf_hc = t2m_blk[has_cov_blk] / t2r_blk[has_cov_blk]
                if cov_is_full:
                    obs_idx = np.flatnonzero(obs_m)
                    C_sub = cov_meas_raw[g_hc][:, obs_idx, :][:, :, obs_idx]
                    quad = np.einsum("i,gij,j->g", a_dir, C_sub, a_dir)
                else:
                    diag_corr = (float(m) / float(max(m - 1, 1))) * a_dir_cent_norm2
                    quad = (cov_meas_raw[g_hc][:, obs_m] @ (a_dir * a_dir)) * diag_corr
                sm_blk[has_cov_blk] = np.maximum(sf_hc * quad, 0.0)

            one_p_blk = (~has_cov_blk) & (npu_blk == 1)
            if np.any(one_p_blk):
                sm_blk[one_p_blk] = np.maximum(t2m_blk[one_p_blk] * a_dir_cent_norm2, 0.0)

            ztau_blk = (~has_cov_blk) & (npu_blk >= 2)
            if np.any(ztau_blk):
                for loc_z in np.flatnonzero(ztau_blk):
                    g_z = int(g_arr[loc_z])
                    if g_z in fallback_pinv:
                        _, L_pinv_z = fallback_pinv[g_z]
                        quad_z = float(a_dir @ (L_pinv_z @ a_dir))
                        sm_blk[loc_z] = max(float(t2m_blk[loc_z]) * quad_z, 0.0)
                    else:
                        sm_blk[loc_z] = max(float(t2m_blk[loc_z]) * a_dir_cent_norm2, 0.0)

            s2_meas_c[pos_arr] = sm_blk
            s2_meas_equiv[g_arr] = sm_blk
            # Combine log(s2_meas) + log(v_des) + 2*log(y_glob_scale) in log-space before exp (zero intermediate under/overflow)
            vm_blk = np.zeros(pos_arr.size, dtype=np.float64)
            pos_sm = sm_blk > 0.0
            if np.any(pos_sm):
                log_vm = np.log(sm_blk[pos_sm]) + log_v_des_blk + 2.0 * log_yg
                vm_blk[pos_sm] = np.where(
                    log_vm > 709.78,
                    np.inf,
                    np.where(log_vm < -745.0, 0.0, np.exp(np.clip(log_vm, -745.0, 709.0))),
                )
            v_meas_contrast[g_arr] = vm_blk

            if lev_is_hc3:
                h_blk = np.sum(Q * Q, axis=1)
                act_blk = np.abs(a_dir) > 1e-10
                if np.any(act_blk):
                    omh_w_sum += float(pos_arr.size) * float(np.mean(np.maximum(1.0 - h_blk[act_blk], 1e-12)))
                    omh_n_sum += float(pos_arr.size)

            Y_grp = Y[g_arr][:, obs_m]
            mean_abund_c[pos_arr] = np.mean(Y_grp, axis=1)

            if ve_norm != "moderated_hc2":
                log_v_des[pos_arr] = log_v_des_ols_u + log_c_scale2
                df_bm_arr[pos_arr] = p2_df[g_arr]
                se_blk = p2_se[g_arr]
                log_s2_hc2[pos_arr] = np.where(
                    se_blk > 0.0,
                    2.0 * np.log(np.maximum(se_blk, np.finfo(float).tiny)) - (log_v_des_ols_u + log_c_scale2),
                    np.nan,
                )
                ok_c[pos_arr] = True
                continue

            # Exact scale-free Working-df_BM HC2 decomposition (matches _apply_moderated_hc2_eb)
            ones_m = np.ones(m, dtype=np.float64)
            has_const_col = float(np.linalg.norm(ones_m - Q @ (Q.T @ ones_m))) <= 1e-10 * math.sqrt(float(m))
            is_huber_pat = math.isfinite(c_num_h) and ((not is_adaptive_h) or ((m - rank) > 6))
            if has_const_col:
                y_med = np.median(Y_grp, axis=1)
                Y_c = Y_grp - y_med[:, None]
            else:
                y_med = np.zeros(pos_arr.size, dtype=np.float64)
                Y_c = Y_grp
            row_scale = np.max(np.abs(Y_c), axis=1)
            Y_n = np.divide(Y_c, row_scale[:, None], out=np.zeros_like(Y_c), where=row_scale[:, None] > 0.0)
            log_rscale2 = np.where(
                row_scale > 0.0, 2.0 * np.log(np.maximum(row_scale, np.finfo(float).tiny)), -np.inf
            )

            if not is_huber_pat:
                a_scale = float(np.max(np.abs(a_u)))
                if not (math.isfinite(a_scale) and a_scale > 0.0):
                    continue
                a_n = a_u / a_scale
                h = np.sum(Q * Q, axis=1)
                omh = np.maximum(1.0 - h, 1e-12)
                omh_p = omh * omh
                active_m = np.abs(a_n) > 1e-10
                if np.any(active_m & (h >= 1.0 - 1e-10)):
                    continue
                M_mat = np.eye(m, dtype=np.float64) - (Q @ Q.T)
                M2 = M_mat * M_mat
                d_vec = np.where(active_m, (a_n * a_n) / omh_p, 0.0)
                tr_k = float(np.sum(d_vec * omh))
                tr_k2 = float(d_vec @ (M2 @ d_vec))
                v_des_n = float(np.sum(np.where(active_m, a_n * a_n, 0.0)))
                if tr_k <= 1e-24 or tr_k2 <= 1e-30 * tr_k * tr_k or v_des_n <= 1e-24:
                    continue
                df_bm_p = float(np.clip((tr_k * tr_k) / tr_k2, 1.0, float(m - rank)))

                pos_m = a_n > 1e-10
                neg_m = a_n < -1e-10
                zero_m = ~active_m
                arm_ok = False
                w0_p = w1_p = df0_p = df1_p = rho_p = 0.0
                if np.any(pos_m) and np.any(neg_m):
                    two_level_a = (
                        float(np.max(np.abs(a_n[pos_m] - a_n[pos_m][0]))) <= 1e-8
                        and float(np.max(np.abs(a_n[neg_m] - a_n[neg_m][0]))) <= 1e-8
                    )
                    zero_orth = (not np.any(zero_m)) or (
                        float(np.max(np.abs(M_mat[np.ix_(active_m, zero_m)]))) <= 1e-10
                    )
                    if (is_bin_full or two_level_a) and zero_orth:
                        d0_v = np.where(neg_m, d_vec, 0.0)
                        d1_v = np.where(pos_m, d_vec, 0.0)
                        tr0 = float(np.sum(d0_v * omh))
                        tr1 = float(np.sum(d1_v * omh))
                        tr0_2 = float(d0_v @ (M2 @ d0_v))
                        tr1_2 = float(d1_v @ (M2 @ d1_v))
                        if tr0 > 1e-24 and tr1 > 1e-24 and tr0_2 > 0.0 and tr1_2 > 0.0:
                            df0_c = (tr0 * tr0) / tr0_2
                            df1_c = (tr1 * tr1) / tr1_2
                            if df0_c >= 1.0 - 1e-6 and df1_c >= 1.0 - 1e-6:
                                tr01 = float(d0_v @ (M2 @ d1_v))
                                w0_p = tr0 / (tr0 + tr1)
                                w1_p = tr1 / (tr0 + tr1)
                                df0_p = max(df0_c, 1.0)
                                df1_p = max(df1_c, 1.0)
                                rho_p = float(np.clip(tr01 / math.sqrt(tr0_2 * tr1_2), 0.0, 1.0))
                                arm_ok = True

                R_n = Y_n @ M_mat.T
                z2_n = (R_n * R_n) * d_vec[None, :]
                s2_n = np.sum(z2_n, axis=1) / v_des_n
                nz_s2 = (row_scale > 0.0) & (s2_n > 1e-24)
                df_bm_arr[pos_arr] = df_bm_p
                log_v_des[pos_arr] = log_v_des_ols_u + log_c_scale2
                log_s2_hc2[pos_arr] = np.where(
                    nz_s2, log_rscale2 + np.log(np.maximum(s2_n, 1e-300)), np.nan
                )
                ok_c[pos_arr] = True
                if arm_ok:
                    use_arm[pos_arr] = True
                    w0_arr[pos_arr] = w0_p
                    w1_arr[pos_arr] = w1_p
                    df0_arr[pos_arr] = df0_p
                    df1_arr[pos_arr] = df1_p
                    rho01_arr[pos_arr] = rho_p
                    s2_0_n = np.sum(z2_n[:, neg_m], axis=1) / (w0_p * v_des_n)
                    s2_1_n = np.sum(z2_n[:, pos_m], axis=1) / (w1_p * v_des_n)
                    log_s2_0_arr[pos_arr] = np.where(
                        (row_scale > 0.0) & (s2_0_n > 1e-24),
                        log_rscale2 + np.log(np.maximum(s2_0_n, 1e-300)),
                        -np.inf,
                    )
                    log_s2_1_arr[pos_arr] = np.where(
                        (row_scale > 0.0) & (s2_1_n > 1e-24),
                        log_rscale2 + np.log(np.maximum(s2_1_n, 1e-300)),
                        -np.inf,
                    )
                continue

            # Huber branch (df_resid > 6 with finite c_huber)
            for loc_i, pos in enumerate(pos_list):
                g = int(cand_idx[pos])
                rs_g = float(row_scale[loc_i])
                sig_g = float(p2_sig[g])
                if not (math.isfinite(rs_g) and rs_g > 0.0 and math.isfinite(sig_g) and sig_g > 0.0):
                    continue
                y_n_loc = Y_n[loc_i]
                r_ols_loc = y_n_loc - (Q @ (Q.T @ y_n_loc))
                if float(np.dot(r_ols_loc, r_ols_loc)) <= 1e-24:
                    a_s0 = float(np.max(np.abs(a_u)))
                    if math.isfinite(a_s0) and a_s0 > 0.0:
                        a_n0 = a_u / a_s0
                        h0 = np.sum(Q * Q, axis=1)
                        omh0 = np.maximum(1.0 - h0, 1e-12)
                        act0 = np.abs(a_n0) > 1e-10
                        if not np.any(act0 & (h0 >= 1.0 - 1e-10)):
                            M0 = np.eye(m, dtype=np.float64) - (Q @ Q.T)
                            d0v = np.where(act0, (a_n0 * a_n0) / (omh0 * omh0), 0.0)
                            tk0 = float(np.sum(d0v * omh0))
                            tk02 = float(d0v @ ((M0 * M0) @ d0v))
                            if tk0 > 1e-24 and tk02 > 1e-30 * tk0 * tk0:
                                df_bm_arr[pos] = float(np.clip((tk0 * tk0) / tk02, 1.0, float(m - rank)))
                                log_v_des[pos] = log_v_des_ols_u + log_c_scale2
                                ok_c[pos] = True
                    continue
                r_n = (Y_grp[loc_i] - (X_o @ p2_beta[g])) / rs_g
                sig_n = sig_g / rs_g
                u_g = r_n / sig_n
                psi_u = np.clip(u_g, -c_num_h, c_num_h)
                w_jac = (np.abs(u_g) <= c_num_h).astype(np.float64)
                H_w = Q.T @ (w_jac[:, None] * Q)
                ev_w = np.linalg.eigvalsh(H_w)
                if ev_w[0] <= 1e-6 * max(float(ev_w[-1]), 1e-12) or ev_w[0] <= 1e-10:
                    w_jac = np.maximum(w_jac, 0.05)
                    H_w = Q.T @ (w_jac[:, None] * Q)
                try:
                    B_w = np.linalg.inv(H_w)
                except np.linalg.LinAlgError:
                    B_w = np.linalg.pinv(H_w)
                v_q = B_w @ c_q_unit
                v_des_u = float(np.dot(c_q_unit, v_q))
                if not (math.isfinite(v_des_u) and v_des_u > 0.0):
                    continue
                a_w = Q @ v_q
                a_scale = float(np.max(np.abs(a_w)))
                if not (math.isfinite(a_scale) and a_scale > 0.0):
                    continue
                a_n = a_w / a_scale
                QB = Q @ B_w
                h_w = w_jac * np.sum(QB * Q, axis=1)
                omh = np.maximum(1.0 - h_w, 1e-12)
                omh_p = omh * omh
                active_m = np.abs(a_n) > 1e-10
                if np.any(active_m & (h_w >= 1.0 - 1e-10)):
                    continue
                M_w = np.eye(m, dtype=np.float64) - (QB @ (Q.T * w_jac[None, :]))
                G_mat = M_w.T @ M_w
                G2 = G_mat * G_mat
                g_diag = np.maximum(np.diag(G_mat), 0.0)
                d_vec = np.where(active_m, (a_n * a_n) / omh_p, 0.0)
                tr_k = float(np.dot(d_vec, g_diag))
                tr_k2 = float(d_vec @ (G2 @ d_vec))
                if tr_k <= 1e-24 or tr_k2 <= 1e-30 * tr_k * tr_k:
                    continue
                df_bm_p = float(np.clip((tr_k * tr_k) / tr_k2, 1.0, float(m - rank)))
                e_eff_n = sig_n * psi_u
                z2_u = ((a_w * e_eff_n) ** 2) / omh_p
                s2_n = float(np.sum(z2_u)) / v_des_u
                df_bm_arr[pos] = df_bm_p
                log_v_des[pos] = math.log(v_des_u) + log_cq_scale2 + log_c_scale2
                log_s2_hc2[pos] = float(log_rscale2[loc_i]) + math.log(s2_n) if s2_n > 1e-24 else np.nan
                ok_c[pos] = True

                pos_m = a_n > 1e-10
                neg_m = a_n < -1e-10
                zero_m = ~active_m
                if np.any(pos_m) and np.any(neg_m):
                    two_level_a = (
                        float(np.max(np.abs(a_n[pos_m] - a_n[pos_m][0]))) <= 1e-8
                        and float(np.max(np.abs(a_n[neg_m] - a_n[neg_m][0]))) <= 1e-8
                    )
                    g_scale = max(float(np.max(g_diag)), 1.0)
                    zero_orth = (not np.any(zero_m)) or (
                        float(np.max(np.abs(G_mat[np.ix_(active_m, zero_m)]))) <= 1e-10 * g_scale
                    )
                    if (is_bin_full or two_level_a) and zero_orth:
                        d0_v = np.where(neg_m, d_vec, 0.0)
                        d1_v = np.where(pos_m, d_vec, 0.0)
                        tr0 = float(np.dot(d0_v, g_diag))
                        tr1 = float(np.dot(d1_v, g_diag))
                        tr0_2 = float(d0_v @ (G2 @ d0_v))
                        tr1_2 = float(d1_v @ (G2 @ d1_v))
                        if tr0 > 1e-24 and tr1 > 1e-24 and tr0_2 > 0.0 and tr1_2 > 0.0:
                            df0_c = (tr0 * tr0) / tr0_2
                            df1_c = (tr1 * tr1) / tr1_2
                            if df0_c >= 1.0 - 1e-6 and df1_c >= 1.0 - 1e-6:
                                tr01 = float(d0_v @ (G2 @ d1_v))
                                w0_p = tr0 / (tr0 + tr1)
                                w1_p = tr1 / (tr0 + tr1)
                                use_arm[pos] = True
                                w0_arr[pos] = w0_p
                                w1_arr[pos] = w1_p
                                df0_arr[pos] = max(df0_c, 1.0)
                                df1_arr[pos] = max(df1_c, 1.0)
                                rho01_arr[pos] = float(np.clip(tr01 / math.sqrt(tr0_2 * tr1_2), 0.0, 1.0))
                                s2_0_n = float(np.sum(z2_u[neg_m])) / (w0_p * v_des_u)
                                s2_1_n = float(np.sum(z2_u[pos_m])) / (w1_p * v_des_u)
                                log_s2_0_arr[pos] = (
                                    float(log_rscale2[loc_i]) + math.log(s2_0_n) if s2_0_n > 1e-24 else -np.inf
                                )
                                log_s2_1_arr[pos] = (
                                    float(log_rscale2[loc_i]) + math.log(s2_1_n) if s2_1_n > 1e-24 else -np.inf
                                )

        # Hierarchical Stage A: decompose s_run^2 into s_{0,bio}^2 + s_{meas,g}^2 + 2D (A_g, log K_g^eff) EB
        fit_ok = ok_c & np.isfinite(log_s2_hc2) & np.isfinite(df_bm_arr) & (df_bm_arr > 0.0)
        n_eb = int(np.sum(fit_ok))
        do_eb = (
            n_eb >= 10
            and (math.isfinite(eb_small_n_threshold) or math.isinf(eb_small_n_threshold))
            and eb_small_n_threshold > 0.0
            and float(np.median(df_bm_arr[fit_ok])) < eb_small_n_threshold
        )

        d0_global = 0.0
        d0_all = np.zeros(M_c, dtype=np.float64)
        d0_vec_hc = np.zeros(M_c, dtype=np.float64)
        log_s0_all = np.zeros(M_c, dtype=np.float64)
        if do_eb:
            df_eb = df_bm_arr[fit_ok]
            ls2_eb = log_s2_hc2[fit_ok]
            sm_eb = s2_meas_c[fit_ok]
            s2_bio_prior, eps_b = _solve_bio_variance_prior(ls2_eb, df_eb, sm_eb)
            eps_bio_prior = float(eps_b)
            log_vc_eb = np.log(np.maximum(s2_bio_prior + sm_eb, eps_b))
            log_vc_all = np.log(np.maximum(s2_bio_prior + s2_meas_c, eps_b))

            if use_k_eb:
                k_cand = k_eff[cand_idx]
                log_s0_all, d0_all, d0_global, eb_surf_meta = _fit_2d_ak_eb_surface(
                    ls2_eb,
                    df_eb,
                    mean_abund_c[fit_ok],
                    mean_abund_c,
                    k_cand[fit_ok],
                    k_cand,
                    log_base_fit=log_vc_eb,
                    log_base_all=log_vc_all,
                    eb_trend=bool(eb_trend),
                    eb_robust=bool(eb_robust),
                    d0_cap=50.0,
                    d0_combine=("geom" if ve_norm == "moderated_hc2" else "winsor"),
                    d0_k_cap=15.0,
                    cap_d0_at_global=(ve_norm != "moderated_hc2"),
                )
                if ve_norm != "moderated_hc2":
                    if eb_robust:
                        r_hc = np.exp(np.clip(ls2_eb - log_s0_all[fit_ok], -700.0, 700.0))
                        d0_vec_hc[fit_ok] = d0_all[fit_ok] * _phipson_arm_attenuation(
                            r_hc, df_eb, d0_all[fit_ok]
                        )
                    else:
                        d0_vec_hc[fit_ok] = d0_all[fit_ok]
            else:
                if eb_trend:
                    half_d = 0.5 * np.maximum(df_eb, 1.0)
                    z_res = (ls2_eb - log_vc_eb) - _digamma_np(half_d) + np.log(half_d)
                    ab_fit = mean_abund_c[fit_ok]
                    fin_ab = np.isfinite(ab_fit)
                    if int(np.sum(fin_ab)) >= 20:
                        ab_med = float(np.median(ab_fit[fin_ab]))
                        ab_fill = np.where(fin_ab, ab_fit, ab_med)
                        trend_fit = _lowess_1d_trend(ab_fill, z_res, frac=0.35)
                        ord_ab = np.argsort(ab_fill, kind="mergesort")
                        trend_all = np.interp(
                            np.where(np.isfinite(mean_abund_c), mean_abund_c, ab_med),
                            ab_fill[ord_ab],
                            trend_fit[ord_ab],
                        )
                    else:
                        trend_fit = np.zeros(n_eb, dtype=np.float64)
                        trend_all = np.zeros(M_c, dtype=np.float64)
                else:
                    trend_fit = np.zeros(n_eb, dtype=np.float64)
                    trend_all = np.zeros(M_c, dtype=np.float64)

                log_base_eb = log_vc_eb + trend_fit
                log_base_all = log_vc_all + trend_all
                rel_eb = np.exp(np.clip(ls2_eb - log_base_eb, -700.0, 700.0))
                d0_win, s0_rel, d0_v_eb = _smyth_eb_robust_fast(
                    rel_eb,
                    df_eb,
                    robust=bool(eb_robust),
                    d0_cap=50.0,
                    compute_per_gene_d0=(ve_norm != "moderated_hc2"),
                )
                log_s0_all = math.log(max(float(s0_rel), 1e-300)) + log_base_all
                if ve_norm == "moderated_hc2":
                    if eb_robust:
                        d0_smyth, _, _ = _smyth_eb_parameters_pure(rel_eb, df_eb)
                        d0_global = max(
                            0.0, min(math.sqrt(max(float(d0_win), 0.0) * max(float(d0_smyth), 0.0)), 50.0)
                        )
                    else:
                        d0_global = max(0.0, min(float(d0_win), 50.0))
                    d0_all = np.full(M_c, d0_global, dtype=np.float64)
                else:
                    d0_global = float(d0_win)
                    d0_all = np.full(M_c, d0_global, dtype=np.float64)
                    d0_vec_hc[fit_ok] = d0_v_eb

        # Stratified multi-block interaction variance component (exact 0 when S < 2 or do_eb is False)
        if ve_norm == "moderated_hc2" and is_stratified_multi and do_eb:
            log_v_int_all, df_int_eff_all, is_out_dom_all, log_v_w_eb_all, df_w_eb_all = (
                _estimate_stratified_interaction_var(
                    Y,
                    obs,
                    cand_idx,
                    case_m_s,
                    ctrl_m_s,
                    strata_s,
                    n_strata_s,
                    log_c_unit2_s,
                    log_s0_all,
                    d0_global,
                    do_eb,
                )
            )
        else:
            log_v_int_all = np.full(M_c, -np.inf, dtype=np.float64)
            df_int_eff_all = np.ones(M_c, dtype=np.float64)
            is_out_dom_all = np.zeros(M_c, dtype=bool)
            log_v_w_eb_all = np.full(M_c, -np.inf, dtype=np.float64)
            df_w_eb_all = np.ones(M_c, dtype=np.float64)

        # Hierarchical Stage B: Apply EB moderation while strictly preserving run-level df & sandwich
        if ve_norm == "moderated_hc2":
            ok_pos = np.flatnonzero(ok_c)
            arm_pos = ok_pos[use_arm[ok_pos]]
            gen_pos = ok_pos[~use_arm[ok_pos]]

            def _fin_pos(pos_idx: np.ndarray, log_se_new: np.ndarray, df_new: np.ndarray) -> None:
                if pos_idx.size == 0:
                    return
                g_idx = cand_idx[pos_idx]
                se_orig = p2_se[g_idx]
                t_orig = p2_t[g_idx]
                lfc_orig = p2_lfc[g_idx]
                has_s2 = np.isfinite(log_s2_hc2[pos_idx])
                se_mod = p2_se_mod[g_idx]
                log_se_floor = np.where(
                    np.isfinite(se_mod) & (se_mod > 0.0),
                    np.log(np.maximum(se_mod, np.finfo(float).tiny)) + 0.5 * math.log(1e-6),
                    -745.0,
                )
                log_se_use = np.maximum(log_se_new, log_se_floor)
                df_post = np.where(np.isfinite(df_new), np.maximum(df_new, 1.0), df_bm_arr[pos_idx])

                # Fold in non-negative stratified interaction variance component in log-space
                lvi_pos = log_v_int_all[pos_idx]
                has_vi = np.isfinite(lvi_pos)
                if np.any(has_vi):
                    log_se_use = log_se_use.copy()
                    df_post = df_post.copy()
                    out_pos = has_vi & is_out_dom_all[pos_idx]
                    glob_pos = has_vi & (~out_pos)
                    if np.any(glob_pos):
                        log_vb = 2.0 * log_se_use[glob_pos]
                        log_vi = lvi_pos[glob_pos]
                        log_vt = np.logaddexp(log_vb, log_vi)
                        pb = np.exp(np.clip(log_vb - log_vt, -700.0, 0.0))
                        pi = np.exp(np.clip(log_vi - log_vt, -700.0, 0.0))
                        den_ws = (pb * pb) / np.maximum(df_post[glob_pos], 1.0) + (pi * pi) / np.maximum(
                            df_int_eff_all[pos_idx[glob_pos]], 1.0
                        )
                        log_se_use[glob_pos] = 0.5 * log_vt
                        df_post[glob_pos] = np.maximum(1.0 / np.maximum(den_ws, 1e-300), 1.0)
                    if np.any(out_pos):
                        idx_o = pos_idx[out_pos]
                        log_vb_o = 2.0 * log_se_use[out_pos]
                        log_vw_o = log_v_w_eb_all[idx_o]
                        df_w_o = df_w_eb_all[idx_o]
                        log_vi_o = lvi_pos[out_pos]
                        df_i_o = df_int_eff_all[idx_o]
                        has_vw = np.isfinite(log_vw_o)
                        log_vre = np.where(has_vw, np.logaddexp(log_vw_o, log_vi_o), log_vi_o)
                        pw_o = np.where(
                            has_vw,
                            np.exp(np.clip(np.where(has_vw, log_vw_o - log_vre, -700.0), -700.0, 0.0)),
                            0.0,
                        )
                        pi_o = np.exp(np.clip(log_vi_o - log_vre, -700.0, 0.0))
                        den_re = (pw_o * pw_o) / np.maximum(df_w_o, 1.0) + (pi_o * pi_o) / np.maximum(df_i_o, 1.0)
                        df_re = np.maximum(1.0 / np.maximum(den_re, 1e-300), 1.0)
                        use_re = log_vre > log_vb_o
                        log_se_use[out_pos] = np.where(use_re, 0.5 * log_vre, log_se_use[out_pos])
                        df_post[out_pos] = np.where(use_re, df_re, df_post[out_pos])

                se_post = np.exp(np.clip(log_se_use, -745.0, 709.0))
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    has_ratio = has_s2 & (se_orig > 0.0) & np.isfinite(t_orig)
                    log_se_orig = np.where(has_ratio, np.log(np.maximum(se_orig, np.finfo(float).tiny)), 0.0)
                    t_ratio = t_orig * np.exp(np.clip(log_se_orig - log_se_use, -700.0, 700.0))
                    t_direct = np.where(
                        lfc_orig == 0.0,
                        0.0,
                        np.where(se_post > 0.0, lfc_orig / se_post, np.copysign(np.inf, lfc_orig)),
                    )
                    t_post = np.where(t_orig == 0.0, 0.0, np.where(has_ratio, t_ratio, t_direct))
                p2_se[g_idx] = se_post
                p2_t[g_idx] = t_post
                p2_df[g_idx] = df_post
                p2_p[g_idx] = np.asarray(f_sf(t_post * t_post, 1.0, df_post), dtype=np.float64)

            if arm_pos.size > 0:
                w0 = w0_arr[arm_pos]
                w1 = w1_arr[arm_pos]
                log_w0 = np.log(w0)
                log_w1 = np.log(w1)
                df0 = df0_arr[arm_pos]
                df1 = df1_arr[arm_pos]
                rho = rho01_arr[arm_pos]
                ls2_0 = log_s2_0_arr[arm_pos]
                ls2_1 = log_s2_1_arr[arm_pos]
                lv_des = log_v_des[arm_pos]
                d0_arm = d0_all[arm_pos]

                if np.any(d0_arm > 0.0):
                    ls0 = log_s0_all[arm_pos]
                    dl0 = np.where(np.isfinite(ls2_0), ls2_0 - ls0, -np.inf)
                    dl1 = np.where(np.isfinite(ls2_1), ls2_1 - ls0, -np.inf)
                    r0 = np.where(np.isfinite(dl0), np.exp(np.clip(dl0, -700.0, 700.0)), 0.0)
                    r1 = np.where(np.isfinite(dl1), np.exp(np.clip(dl1, -700.0, 700.0)), 0.0)
                    ap0 = _phipson_arm_attenuation(r0, df0, d0_arm)
                    ap1 = _phipson_arm_attenuation(r1, df1, d0_arm)
                    uncoupled = rho < (1.0 - 1e-6)
                    st1 = np.maximum((df1 * r1 + d0_arm) / np.maximum(df1 + d0_arm, 1e-300), 1e-300)
                    st0 = np.maximum((df0 * r0 + d0_arm) / np.maximum(df0 + d0_arm, 1e-300), 1e-300)
                    p_h0 = np.where(
                        uncoupled & (r0 > 0.0) & (d0_arm > 0.0),
                        np.asarray(f_sf(r0 / st1, df0, np.maximum(df1 + d0_arm, 1e-6)), dtype=np.float64),
                        1.0,
                    )
                    p_h1 = np.where(
                        uncoupled & (r1 > 0.0) & (d0_arm > 0.0),
                        np.asarray(f_sf(r1 / st0, df1, np.maximum(df0 + d0_arm, 1e-6)), dtype=np.float64),
                        1.0,
                    )
                    a0 = np.minimum(ap0, _phipson_tail_ratio(p_h0))
                    a1 = np.minimum(ap1, _phipson_tail_ratio(p_h1))
                    if not is_stratified_multi:
                        small_df_p = (df0 <= 2.0 + 1e-6) & (df1 <= 2.0 + 1e-6) & (rho < 1e-6)
                        if np.any(small_df_p):
                            bf = np.isfinite(ls2_0) & np.isfinite(ls2_1)
                            af = np.isfinite(ls2_0) | np.isfinite(ls2_1)
                            d_ls_p = np.abs(np.where(bf, ls2_0, 0.0) - np.where(bf, ls2_1, 0.0))
                            f_hi_p = np.where(bf, np.exp(np.clip(d_ls_p, 0.0, 700.0)), np.where(af, np.inf, 1.0))
                            ge0_p = np.where(bf, ls2_0 >= ls2_1, np.isfinite(ls2_0))
                            p_f2_p = np.where(
                                bf,
                                np.minimum(
                                    1.0,
                                    2.0 * np.asarray(f_sf(f_hi_p, np.where(ge0_p, df0, df1), np.where(ge0_p, df1, df0)), dtype=np.float64),
                                ),
                                np.where(af, 0.0, 1.0),
                            )
                            use_pool_p = small_df_p & (p_f2_p >= 1e-3) & (np.minimum(p_h0, p_h1) >= 1e-4)
                            if np.any(use_pool_p):
                                df_tot_p = df0 + df1
                                r_pool_p = (df0 * r0 + df1 * r1) / np.maximum(df_tot_p, 1e-300)
                                ap_pool_p = _phipson_arm_attenuation(r_pool_p, df_tot_p, d0_arm)
                                a0 = np.where(use_pool_p, ap_pool_p, a0)
                                a1 = np.where(use_pool_p, ap_pool_p, a1)
                    d00 = w0 * d0_arm * a0
                    d01 = w1 * d0_arm * a1
                    rt0 = (df0 * r0 + d00) / np.maximum(df0 + d00, 1e-300)
                    rt1 = (df1 * r1 + d01) / np.maximum(df1 + d01, 1e-300)
                    if eb_mode == "upward_safe":
                        rt0 = np.maximum(r0, rt0)
                        rt1 = np.maximum(r1, rt1)
                        df0_p = np.where(
                            r0 <= 1.0, df0 + d00, df0 + d00 * np.minimum(1.0, 1.0 / np.maximum(r0, 1e-30))
                        )
                        df1_p = np.where(
                            r1 <= 1.0, df1 + d01, df1 + d01 * np.minimum(1.0, 1.0 / np.maximum(r1, 1e-30))
                        )
                    else:
                        df0_p = df0 + d00
                        df1_p = df1 + d01
                    log_rt0 = np.where(dl0 > 300.0, dl0, np.log(np.maximum(rt0, 1e-300)))
                    log_rt1 = np.where(dl1 > 300.0, dl1, np.log(np.maximum(rt1, 1e-300)))
                    log_v0 = log_w0 + log_rt0
                    log_v1 = log_w1 + log_rt1
                    m_v = np.maximum(log_v0, log_v1)
                    u0 = np.where(np.isfinite(log_v0), np.exp(np.clip(log_v0 - m_v, -700.0, 0.0)), 0.0)
                    u1 = np.where(np.isfinite(log_v1), np.exp(np.clip(log_v1 - m_v, -700.0, 0.0)), 0.0)
                    u_sum = u0 + u1
                    p0 = np.divide(u0, u_sum, out=np.full_like(u0, 0.5), where=u_sum > 0.0)
                    p1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
                    log_se_arm = 0.5 * (lv_des + ls0 + m_v + np.log(np.maximum(u_sum, 1e-300)))
                else:
                    df0_p = df0
                    df1_p = df1
                    log_v0 = log_w0 + ls2_0
                    log_v1 = log_w1 + ls2_1
                    both_zero = (~np.isfinite(log_v0)) & (~np.isfinite(log_v1))
                    m_v = np.where(both_zero, -np.inf, np.maximum(log_v0, log_v1))
                    m_v_safe = np.where(both_zero, 0.0, m_v)
                    d_v0 = np.where(np.isfinite(log_v0), log_v0 - m_v_safe, -700.0)
                    d_v1 = np.where(np.isfinite(log_v1), log_v1 - m_v_safe, -700.0)
                    u0 = np.where(np.isfinite(log_v0), np.exp(np.clip(d_v0, -700.0, 0.0)), 0.0)
                    u1 = np.where(np.isfinite(log_v1), np.exp(np.clip(d_v1, -700.0, 0.0)), 0.0)
                    u_sum = u0 + u1
                    p0 = np.divide(u0, u_sum, out=np.full_like(u0, 0.5), where=u_sum > 0.0)
                    p1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
                    log_se_arm = np.where(
                        both_zero,
                        -745.0,
                        0.5 * (lv_des + m_v + np.log(np.maximum(u_sum, 1e-300))),
                    )

                cross_term = (
                    2.0
                    * rho
                    * (p0 / np.sqrt(df0_p))
                    * (p1 / np.sqrt(df1_p))
                    * np.sqrt(df0 / df0_p)
                    * np.sqrt(df1 / df1_p)
                )
                den = (p0 * p0) / df0_p + (p1 * p1) / df1_p + cross_term
                df_arm = np.where(
                    (u_sum > 0.0) & (den > 0.0),
                    1.0 / np.maximum(den, 1e-300),
                    df_bm_arr[arm_pos],
                )
                _fin_pos(arm_pos, log_se_arm, df_arm)

            if gen_pos.size > 0:
                df_g = df_bm_arr[gen_pos]
                ls2_g = log_s2_hc2[gen_pos]
                lv_des = log_v_des[gen_pos]
                d0_gen = d0_all[gen_pos]
                if np.any(d0_gen > 0.0):
                    ls0 = log_s0_all[gen_pos]
                    dlg = np.where(np.isfinite(ls2_g), ls2_g - ls0, -np.inf)
                    r_g = np.where(np.isfinite(dlg), np.exp(np.clip(dlg, -700.0, 700.0)), 0.0)
                    a_g = _phipson_arm_attenuation(r_g, df_g, d0_gen)
                    d0_g = d0_gen * a_g
                    rt_raw = (df_g * r_g + d0_g) / np.maximum(df_g + d0_g, 1e-300)
                    rt_g = np.maximum(r_g, rt_raw)
                    df_gen = np.where(
                        r_g <= 1.0,
                        df_g + d0_g,
                        df_g + d0_g * np.minimum(1.0, 1.0 / np.maximum(r_g, 1e-30)),
                    )
                    log_rt_g = np.where(dlg > 300.0, dlg, np.log(np.maximum(rt_g, 1e-300)))
                    log_se_gen = 0.5 * (lv_des + ls0 + log_rt_g)
                else:
                    df_gen = df_g
                    log_se_gen = np.where(np.isfinite(ls2_g), 0.5 * (lv_des + ls2_g), -745.0)
                _fin_pos(gen_pos, log_se_gen, df_gen)
        elif do_eb:
            # HC3 / HC2 hierarchical variance-component EB moderation (log-space, scale-invariant)
            eb_pos = np.flatnonzero(fit_ok)
            g_eb = cand_idx[eb_pos]
            d_eb = df_bm_arr[eb_pos]
            d0_v = d0_vec_hc[eb_pos]
            log_prior_ratio = log_s0_all[eb_pos] - log_s2_hc2[eb_pos]
            log_ratio = np.zeros(eb_pos.size, dtype=np.float64)
            d0_pos = d0_v > 0.0
            if np.any(d0_pos):
                dp = d_eb[d0_pos]
                d0p = d0_v[d0_pos]
                lpr = log_prior_ratio[d0_pos]
                log_ratio[d0_pos] = np.logaddexp(np.log(dp), np.log(d0p) + lpr) - np.log(dp + d0p)
            if eb_mode == "two_sided":
                delta_lv = log_ratio
                df_add = d0_v
            else:
                delta_lv = np.maximum(0.0, log_ratio)
                df_add = np.where(
                    log_prior_ratio >= 0.0,
                    d0_v,
                    np.minimum(d0_v, d_eb * np.exp(np.minimum(0.0, log_ratio))),
                )
            half_d = 0.5 * delta_lv
            se_ok = p2_se[g_eb]
            t_ok = p2_t[g_eb]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                log_se_post = np.where(
                    se_ok > 0.0,
                    np.log(np.maximum(se_ok, np.finfo(float).tiny)) + half_d,
                    -np.inf,
                )
                se_post = np.exp(np.clip(log_se_post, -745.0, 709.0))
                t_post = np.where(
                    t_ok == 0.0,
                    0.0,
                    np.where(np.isfinite(t_ok), t_ok * np.exp(np.clip(-half_d, -700.0, 700.0)), t_ok),
                )
            df_post = d_eb + df_add
            p2_se[g_eb] = se_post
            p2_t[g_eb] = t_post
            p2_df[g_eb] = df_post
            p2_p[g_eb] = np.asarray(f_sf(t_post * t_post, 1.0, df_post), dtype=np.float64)

    # Assemble Part-2 outputs
    lfc_out = np.full(G, np.nan, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    t_out = np.full(G, np.nan, dtype=np.float64)
    df_out = np.full(G, np.nan, dtype=np.float64)
    p_out = np.full(G, np.nan, dtype=np.float64)
    is_tobit_rescued = np.zeros(G, dtype=bool)

    lfc_out[valid_part2] = p2_lfc[valid_part2]
    se_out[valid_part2] = p2_se[valid_part2]
    t_out[valid_part2] = p2_t[valid_part2]
    df_out[valid_part2] = p2_df[valid_part2]
    p_out[valid_part2] = np.clip(p2_p[valid_part2], 0.0, 1.0)

    # Sample-specific LOD (shift user-supplied LODs by mode_shifts when mode_normalize=True)
    if lod_arr is not None:
        lod_per_sample = (lod_arr - mode_shifts) if mode_normalize else lod_arr.copy()
    elif np.any(obs):
        global_lod = float(np.quantile(Y[obs], lod_q))
        lod_per_sample = np.full(N, global_lod, dtype=np.float64)
        for j in range(N):
            col_vals = Y[obs[:, j], j]
            if col_vals.size >= 5:
                lod_per_sample[j] = float(np.quantile(col_vals, lod_q))
    else:
        lod_per_sample = np.full(N, np.nan, dtype=np.float64)

    # Empirical p_mcar estimation from top 25% most abundant proteins
    if p_mcar_auto:
        has_obs = n_obs_row > 0
        if np.any(has_obs):
            ab_obs = mean_abund[has_obs]
            fin_ab = np.isfinite(ab_obs)
            if np.any(fin_ab):
                q75 = float(np.quantile(ab_obs[fin_ab], 0.75))
                top25 = has_obs & np.isfinite(mean_abund) & (mean_abund >= q75)
                emp_miss = 1.0 - float(np.mean(obs[top25]))
                p_mcar_est = float(np.clip(emp_miss, 1e-4, 0.50))
            else:
                p_mcar_est = 1e-2
        else:
            p_mcar_est = 1e-2
    else:
        p_mcar_est = p_mcar_fixed

    # Stage 5: Hierarchical Variance-Component Mixture MNAR+MCAR Tobit-EB Rescue
    is_bin, case_mask, ctrl_mask, strata, n_strata, contrast_unit = _extract_binary_strata(
        Q_full, Q_null, w_dual_u, c_q_u, c_scale
    )

    if is_bin and G > 0 and np.all(np.isfinite(lod_per_sample)):
        s2_low = 0.25
        s2_bio_low = float(s2_bio_prior)
        df_prior = 3.0
        has_bg_var = False

        if int(np.sum(valid_part2)) >= 8:
            sig_p2 = p2_sig[valid_part2]
            fin_sig = np.isfinite(sig_p2) & (sig_p2 > 0.0)
            if int(np.sum(fin_sig)) >= 8:
                idx_p2 = np.flatnonzero(valid_part2)[fin_sig]
                s2_p2 = np.maximum(sig_p2[fin_sig] ** 2, 1e-6)
                ab_p2 = mean_abund[idx_p2]
                fin_ab_p2 = np.isfinite(ab_p2)
                if np.any(fin_ab_p2):
                    q25 = float(np.quantile(ab_p2[fin_ab_p2], 0.25))
                    low_m = fin_ab_p2 & (ab_p2 <= q25)
                    med_low = float(np.median(s2_p2[low_m])) if np.any(low_m) else float(np.median(s2_p2))
                    s2_bio_exc = np.maximum(s2_p2 - np.where(np.isfinite(s2_meas_equiv[idx_p2]), s2_meas_equiv[idx_p2], 0.0), 0.0)
                    bio_low_emp = float(np.median(s2_bio_exc[low_m])) if np.any(low_m) else float(np.median(s2_bio_exc))
                else:
                    med_low = float(np.median(s2_p2))
                    bio_low_emp = float(s2_bio_prior)
                s2_low = max(med_low, float(np.median(s2_p2)))
                s2_bio_low = max(float(s2_bio_prior), bio_low_emp, 0.0)
                has_bg_var = True

                obs_p2 = obs[idx_p2]
                n_obs_strata = np.zeros(idx_p2.size, dtype=np.float64)
                for s in range(n_strata):
                    sm_s = strata == s
                    n_obs_strata += np.any(obs_p2[:, sm_s], axis=1).astype(np.float64)
                r_obs_p2 = np.minimum(n_obs_strata + 1.0, float(Q_full.shape[1]))
                df_p2_eb = np.maximum(
                    np.asarray(base_res["n_obs"], dtype=np.float64)[idx_p2] - r_obs_p2,
                    1.0,
                )
                d0_est, _, _ = _smyth_eb_robust_fast(
                    s2_p2 / max(s2_low, 1e-12),
                    df_p2_eb,
                    robust=True,
                    d0_cap=10.0,
                    compute_per_gene_d0=False,
                )
                df_prior = float(np.clip(d0_est, 3.0, 10.0))

        if (not has_bg_var) or (not math.isfinite(s2_low)):
            s2_low = 0.25
            s2_bio_low = 0.25
        else:
            s2_low = max(s2_low, 1e-4)
            s2_bio_low = max(s2_bio_low, 0.0)

        has_tau_prior = bool(np.any(clean_tau_mask))
        tobit_hc_conv = (
            1.0
            if ve_norm == "hc2"
            else ((omh_w_sum / omh_n_sum) if omh_n_sum > 0.0 else (2.0 / 3.0))
        )
        log_p_mcar = math.log(p_mcar_est)
        log_1m_p_mcar = math.log1p(-p_mcar_est)

        candidates = np.flatnonzero((~valid_part2) & (n_obs_row >= 3))
        cand_records: list[dict[str, Any]] = []
        null_y_tasks: list[np.ndarray] = []
        null_l_tasks: list[np.ndarray] = []
        null_sig_tasks: list[float] = []

        for g in candidates:
            g_i = int(g)
            obs_g = obs[g_i]
            disc_g = disconn_runs_map.get(g_i, None)
            k_case = int(np.sum(obs_g & case_mask))
            k_ctrl = int(np.sum(obs_g & ctrl_mask))
            if k_case > k_ctrl:
                obs_arm = case_mask
                miss_arm = ctrl_mask
                obs_is_case = True
            elif k_ctrl > k_case:
                obs_arm = ctrl_mask
                miss_arm = case_mask
                obs_is_case = False
            else:
                continue

            active_strata_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            rss_obs = 0.0
            df_obs = 0
            n_obs_act = 0
            n_sp_obs_act = 0
            max_sp_det_s = 0
            n_sp_miss_act = 0
            n_sp_tot_act = 0
            w_mh_sum = 0.0
            delta_lod_num = 0.0
            y_sp_singleton_c = float("nan")
            for s in range(n_strata):
                sm_s = strata == s
                sm_eff = sm_s if disc_g is None else (sm_s & (~disc_g))
                sm_obs_all = sm_eff & obs_arm
                sm_obs_det = sm_obs_all & obs_g
                sm_obs_miss = sm_obs_all & (~obs_g)
                sm_sp_all = sm_eff & miss_arm
                sm_sp_det = sm_sp_all & obs_g
                sm_sp_miss = sm_sp_all & (~obs_g)
                k_o = int(np.sum(sm_obs_det))
                k_sp_det = int(np.sum(sm_sp_det))
                k_sp_mis = int(np.sum(sm_sp_miss))
                n_o_s = int(np.sum(sm_obs_all))
                n_sp_s = int(np.sum(sm_sp_all))
                if (k_o + k_sp_det) >= 1 and n_o_s >= 1 and n_sp_s >= 1:
                    if k_o >= 1:
                        y_o = Y[g, sm_obs_det]
                        y_anchor = _safe_median(y_o)
                        y_o_rel = y_o - y_anchor
                        mu_rel = float(np.mean(y_o_rel))
                        mu_o = y_anchor + mu_rel
                        y_o_c = y_o_rel - mu_rel
                        if k_o >= 2:
                            with np.errstate(over="ignore"):
                                rss_obs += float(np.dot(y_o_c, y_o_c))
                            df_obs += k_o - 1
                        lod_obs_miss_c = lod_per_sample[sm_obs_miss] - mu_o
                        y_sp_c = (
                            (Y[g, sm_sp_det] - y_anchor) - mu_rel
                            if k_sp_det > 0
                            else np.empty(0, dtype=np.float64)
                        )
                        lod_sp_miss_c = lod_per_sample[sm_sp_miss] - mu_o
                        if k_sp_det == 1:
                            y_sp_singleton_c = float(y_sp_c[0])
                        lod_sp_all_c = lod_per_sample[sm_sp_all] - mu_o
                        diff_s = -float(np.mean(lod_sp_all_c))
                        h_s = (float(k_o) * float(n_sp_s)) / float(k_o + n_sp_s)
                        w_mh_sum += h_s
                        delta_lod_num += h_s * diff_s
                    else:
                        y_sp_raw = Y[g, sm_sp_det]
                        y_anchor = _safe_median(y_sp_raw)
                        y_sp_rel = y_sp_raw - y_anchor
                        mu_rel = float(np.mean(y_sp_rel))
                        mu_sp_anc = y_anchor + mu_rel
                        y_o_c = np.empty(0, dtype=np.float64)
                        lod_obs_miss_c = lod_per_sample[sm_obs_miss] - mu_sp_anc
                        y_sp_c = y_sp_rel - mu_rel
                        lod_sp_miss_c = lod_per_sample[sm_sp_miss] - mu_sp_anc
                    n_obs_act += k_o
                    n_sp_obs_act += k_sp_det
                    if k_sp_det > max_sp_det_s:
                        max_sp_det_s = k_sp_det
                    n_sp_miss_act += k_sp_mis
                    n_sp_tot_act += n_sp_s
                    active_strata_data.append((y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c))

            n_act_s = len(active_strata_data)
            if (
                n_act_s == 0
                or n_obs_act < 3
                or max_sp_det_s > 1
                or n_sp_miss_act < 1
                or df_obs < 1
                or w_mh_sum <= 0.0
            ):
                continue
            if not math.isfinite(rss_obs):
                continue

            c_m_g = float(c_bar_meas[g])
            if has_tau_prior and math.isfinite(c_m_g):
                s2_prior_g = max(s2_bio_low + max(c_m_g, 0.0), 1e-4)
            else:
                s2_prior_g = s2_low
            df_prior_g = df_prior
            if use_k_eb and eb_surf_meta is not None and eb_surf_meta["has_k_var"]:
                ab_q = np.array(
                    [float(mean_abund[g]) if math.isfinite(mean_abund[g]) else float(eb_surf_meta["ab_med"])],
                    dtype=np.float64,
                )
                k_q = np.array(
                    [float(k_eff[g]) if math.isfinite(k_eff[g]) else 1.0],
                    dtype=np.float64,
                )
                lb_q = np.array(
                    [math.log(max(s2_bio_prior + (max(c_m_g, 0.0) if math.isfinite(c_m_g) else 0.0), eps_bio_prior))],
                    dtype=np.float64,
                )
                ls0_q, d0_q = _eval_2d_ak_eb_surface(ab_q, k_q, eb_surf_meta, log_base_q=lb_q)
                if math.isfinite(float(ls0_q[0])):
                    # Convert HC3 training surface to unweighted run-variance scale via exact active leverage (1 - h)
                    s2_2d_q = math.exp(min(float(ls0_q[0]), 700.0)) * tobit_hc_conv
                    s2_prior_g = max(s2_prior_g, s2_2d_q)
                if math.isfinite(float(d0_q[0])) and float(d0_q[0]) > 0.0:
                    df_prior_g = float(np.clip(float(d0_q[0]), 2.0, df_prior))

            s2_post = (rss_obs + df_prior_g * s2_prior_g) / (float(df_obs) + df_prior_g)
            sigma_tobit = math.sqrt(max(lvi * s2_post, 1e-8))
            df_tobit = float(df_obs) + df_prior_g
            delta_lod = delta_lod_num / w_mh_sum

            if n_sp_obs_act == 0 and ((not math.isfinite(delta_lod)) or delta_lod <= 0.0):
                is_tobit_rescued[g] = True
                lfc_out[g] = 0.0
                se_out[g] = abs(contrast_unit) * sigma_tobit * math.sqrt(
                    1.0 / float(n_obs_act) + 1.0 / float(n_sp_tot_act)
                )
                t_out[g] = 0.0
                df_out[g] = df_tobit
                p_out[g] = 1.0
                continue

            null_start = len(null_y_tasks)
            for y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c in active_strata_data:
                y_all_s = np.concatenate([y_o_c, y_sp_c]) if (n_sp_obs_act > 0 and y_sp_c.size > 0) else y_o_c
                lod_all_s = (
                    np.concatenate([lod_obs_miss_c, lod_sp_miss_c])
                    if lod_obs_miss_c.size > 0
                    else lod_sp_miss_c
                )
                null_y_tasks.append(y_all_s)
                null_l_tasks.append(lod_all_s)
                null_sig_tasks.append(sigma_tobit)

            cand_records.append(
                {
                    "g": int(g),
                    "obs_is_case": obs_is_case,
                    "n_obs_act": n_obs_act,
                    "n_sp_obs_act": n_sp_obs_act,
                    "n_sp_tot_act": n_sp_tot_act,
                    "sigma_tobit": sigma_tobit,
                    "df_tobit": df_tobit,
                    "delta_lod": delta_lod,
                    "y_sp_singleton_c": y_sp_singleton_c,
                    "strata_data": active_strata_data,
                    "null_slice": (null_start, len(null_y_tasks)),
                }
            )

        if cand_records:
            null_mus, null_lls = _solve_tobit_em_1d_batch(
                null_y_tasks,
                null_l_tasks,
                null_sig_tasks,
                log_p_mcar,
                log_1m_p_mcar,
                max_iter=max_iter_i,
                tol=tol_f,
                use_native=bool(use_native),
                n_threads=n_threads,
            )

            full_y_tasks: list[np.ndarray] = []
            full_l_tasks: list[np.ndarray] = []
            full_sig_tasks: list[float] = []
            full_ext_tasks: list[tuple[float, ...]] = []
            rec_full_map: list[dict[str, Any]] = []

            for rec in cand_records:
                ns0, ns1 = rec["null_slice"]
                sigma_t = rec["sigma_tobit"]
                sdata = rec["strata_data"]
                n_act_s = len(sdata)
                if rec["n_sp_obs_act"] == 0:
                    obs_task_ids: list[int] = []
                    for s_i, (y_o_c, lod_obs_miss_c, _, _) in enumerate(sdata):
                        if lod_obs_miss_c.size > 0:
                            obs_task_ids.append(len(full_y_tasks))
                            full_y_tasks.append(y_o_c)
                            full_l_tasks.append(lod_obs_miss_c)
                            full_sig_tasks.append(sigma_t)
                            full_ext_tasks.append((float(null_mus[ns0 + s_i]),))
                        else:
                            obs_task_ids.append(-1)
                    rec_full_map.append({"kind": "0vm", "obs_ids": obs_task_ids})
                elif n_act_s == 1:
                    y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c = sdata[0]
                    mu_null_0 = float(null_mus[ns0])
                    if lod_obs_miss_c.size > 0:
                        obs_tid = len(full_y_tasks)
                        full_y_tasks.append(y_o_c)
                        full_l_tasks.append(lod_obs_miss_c)
                        full_sig_tasks.append(sigma_t)
                        full_ext_tasks.append((mu_null_0, 0.0))
                    else:
                        obs_tid = -1
                    sp_tid = len(full_y_tasks)
                    full_y_tasks.append(y_sp_c)
                    full_l_tasks.append(lod_sp_miss_c)
                    full_sig_tasks.append(sigma_t)
                    full_ext_tasks.append((mu_null_0, float(y_sp_c[0])))
                    rec_full_map.append({"kind": "1vm_1s", "obs_tid": obs_tid, "sp_tid": sp_tid})
                else:
                    rec_full_map.append({"kind": "1vm_ms"})

            full_mus, full_lls = _solve_tobit_em_1d_batch(
                full_y_tasks,
                full_l_tasks,
                full_sig_tasks,
                log_p_mcar,
                log_1m_p_mcar,
                extra_starts_list=full_ext_tasks,
                max_iter=max_iter_i,
                tol=tol_f,
                use_native=bool(use_native),
                n_threads=n_threads,
            )

            n_rec = len(cand_records)
            f_stats_rec = np.zeros(n_rec, dtype=np.float64)
            df_rec = np.zeros(n_rec, dtype=np.float64)
            delta_rec = np.zeros(n_rec, dtype=np.float64)

            for r_i, (rec, fmap) in enumerate(zip(cand_records, rec_full_map)):
                ns0, ns1 = rec["null_slice"]
                sigma_t = rec["sigma_tobit"]
                sdata = rec["strata_data"]
                ll_null_tot = float(np.sum(null_lls[ns0:ns1]))

                if fmap["kind"] == "0vm":
                    ll_full_tot = 0.0
                    for s_i, (y_o_c, _, _, _) in enumerate(sdata):
                        ll_n_s = float(null_lls[ns0 + s_i])
                        tid = fmap["obs_ids"][s_i]
                        if tid < 0:
                            with np.errstate(over="ignore"):
                                ll_f_s = -0.5 * float(np.dot(y_o_c / sigma_t, y_o_c / sigma_t))
                        else:
                            ll_f_s = float(full_lls[tid])
                        ll_full_tot += max(ll_f_s, ll_n_s)
                    delta_hat = rec["delta_lod"]
                elif fmap["kind"] == "1vm_1s":
                    y_o_c = sdata[0][0]
                    obs_tid = fmap["obs_tid"]
                    if obs_tid < 0:
                        mu_obs_hat = 0.0
                        with np.errstate(over="ignore"):
                            ll_obs_hat = -0.5 * float(np.dot(y_o_c / sigma_t, y_o_c / sigma_t))
                    else:
                        mu_obs_hat = float(full_mus[obs_tid])
                        ll_obs_hat = float(full_lls[obs_tid])
                    sp_tid = fmap["sp_tid"]
                    mu_sp_hat = float(full_mus[sp_tid])
                    ll_sp_hat = float(full_lls[sp_tid])
                    ll_full_tot = max(ll_obs_hat + ll_sp_hat, ll_null_tot)
                    delta_hat = mu_obs_hat - mu_sp_hat
                else:
                    mu_null_list = [float(v) for v in null_mus[ns0:ns1]]
                    y_sp_sing = rec["y_sp_singleton_c"]
                    d_sp = -y_sp_sing if math.isfinite(y_sp_sing) else 0.0
                    d_lod_pos = max(0.0, rec["delta_lod"]) if math.isfinite(rec["delta_lod"]) else 0.0
                    delta_hat, ll_full_tot = _tobit_em_stratified_1vm(
                        sdata,
                        mu_null_list,
                        ll_null_tot,
                        sigma_t,
                        log_p_mcar,
                        log_1m_p_mcar,
                        delta_starts=(
                            d_sp,
                            d_lod_pos,
                            max(d_sp, d_lod_pos) + sigma_t,
                            min(d_sp, 0.0) - sigma_t,
                        ),
                        max_iter=max_iter_i,
                        tol=tol_f,
                    )

                f_stats_rec[r_i] = max(2.0 * (ll_full_tot - ll_null_tot), 0.0)
                df_rec[r_i] = rec["df_tobit"]
                delta_rec[r_i] = delta_hat

            p_tobit_vec = np.asarray(f_sf(f_stats_rec, 1.0, df_rec), dtype=np.float64)
            p_tobit_vec = np.where(np.isfinite(p_tobit_vec), np.clip(p_tobit_vec, 0.0, 1.0), 1.0)

            for r_i, rec in enumerate(cand_records):
                g = rec["g"]
                f_stat = float(f_stats_rec[r_i])
                delta_hat = float(delta_rec[r_i])
                sigma_t = rec["sigma_tobit"]
                with np.errstate(over="ignore"):
                    lfc_g = (
                        (contrast_unit if rec["obs_is_case"] else -contrast_unit) * delta_hat
                        if math.isfinite(delta_hat)
                        else 0.0
                    )
                    if f_stat > 0.0 and abs(lfc_g) > 0.0:
                        se_g = abs(lfc_g) / math.sqrt(f_stat)
                        t_g = math.copysign(math.sqrt(f_stat), lfc_g)
                    else:
                        se_g = abs(contrast_unit) * sigma_t * math.sqrt(
                            1.0 / float(rec["n_obs_act"]) + 1.0 / float(rec["n_sp_tot_act"])
                        )
                        t_g = 0.0
                is_tobit_rescued[g] = True
                lfc_out[g] = lfc_g
                se_out[g] = se_g
                t_out[g] = t_g
                df_out[g] = rec["df_tobit"]
                p_out[g] = float(p_tobit_vec[r_i])

    testable = (valid_part2 | is_tobit_rescued) & np.isfinite(p_out)

    if fdr_mode == "ihw":
        cov_ihw = np.where(is_tobit_rescued, np.nan, mean_abund)
        ihw_res = ihw_adjust(p_out, covariate=cov_ihw, testable=testable)
        q_out = np.asarray(ihw_res["q_ihw"], dtype=np.float64)
    else:
        q_out = bh_adjust(p_out)

    if y_glob_scale != 1.0:
        def _scale_pos_log(arr: np.ndarray, log_fac: float) -> np.ndarray:
            out_a = arr.copy()
            pos_m = np.isfinite(out_a) & (out_a > 0.0)
            if np.any(pos_m):
                lv = np.log(out_a[pos_m]) + log_fac
                out_a[pos_m] = np.where(
                    lv > 709.78,
                    np.inf,
                    np.where(lv < -745.0, 0.0, np.exp(np.clip(lv, -745.0, 709.0))),
                )
            return out_a

        Y = Y * y_glob_scale
        lfc_out = lfc_out * y_glob_scale
        se_out = _scale_pos_log(se_out, log_yg)
        tau2_raw = _scale_pos_log(tau2_raw, 2.0 * log_yg)
        tau2_mod = _scale_pos_log(tau2_mod, 2.0 * log_yg)
        s2_meas_equiv = _scale_pos_log(s2_meas_equiv, 2.0 * log_yg)
        c_bar_meas = _scale_pos_log(c_bar_meas, 2.0 * log_yg)
        lod_per_sample = lod_per_sample * y_glob_scale
        if s2_bio_prior > 0.0 and math.isfinite(s2_bio_prior):
            lb = math.log(s2_bio_prior) + 2.0 * log_yg
            s2_bio_prior = math.inf if lb > 709.78 else (0.0 if lb < -745.0 else math.exp(lb))

    return {
        "protein_ids": unique_prots,
        "log2_abundance": Y,
        "lfc_log2": lfc_out,
        "se_log2": se_out,
        "t_stat": t_out,
        "df_eff": df_out,
        "p_raw": p_out,
        "q_fdr": q_out,
        "testable": testable,
        "is_tobit_rescued": is_tobit_rescued,
        "tau2": tau2_raw,
        "tau2_moderated": tau2_mod,
        "df_pep": df_pep,
        "k_eff": k_eff,
        "d0_tau": d0_tau,
        "v_meas_contrast": v_meas_contrast,
        "s2_meas_equiv": s2_meas_equiv,
        "s2_bio_prior": float(s2_bio_prior),
        "c_bar_meas": c_bar_meas,
        "n_peptides": n_pep,
        "n_peptides_used": n_pep_used,
        "n_disconnected_runs_masked": n_disc,
        "p_mcar_est": p_mcar_est,
        "lod_per_sample": lod_per_sample,
        "base_result": base_res,
        "summarization": summ,
    }


# ---------------------------------------------------------------------------
# Part 2C: 1-Stage Precursor Huber-Tobit LMM (Exact Python Fallback & Pipeline)
# ---------------------------------------------------------------------------


def _factor_protein_ids_csr(
    protein_ids: np.ndarray | Sequence[Any],
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Factor protein_ids into deterministic CSR grouping (unique_prots, offsets, row_order, counts)."""
    if (
        isinstance(protein_ids, np.ndarray)
        and (not isinstance(protein_ids, np.ma.MaskedArray))
        and protein_ids.ndim == 1
        and protein_ids.dtype.kind in ("U", "S")
    ):
        if protein_ids.size != n_rows:
            raise ValueError(f"protein_ids length ({protein_ids.size}) must match precursor rows ({n_rows}).")
        unique_prots, inv = np.unique(protein_ids, return_inverse=True)
    elif isinstance(protein_ids, (list, tuple)) or (
        isinstance(protein_ids, np.ndarray)
        and (not isinstance(protein_ids, np.ma.MaskedArray))
        and protein_ids.ndim == 1
        and protein_ids.dtype == object
    ):
        seq_p = protein_ids.tolist() if isinstance(protein_ids, np.ndarray) else list(protein_ids)
        if len(seq_p) != n_rows:
            raise ValueError(f"protein_ids length ({len(seq_p)}) must match precursor rows ({n_rows}).")
        if all((type(s) is str and len(s) > 0 and not s.isspace()) for s in seq_p):
            uniq_list = sorted(set(seq_p))
            unique_prots = np.asarray(uniq_list, dtype=object)
            lut = {k: i for i, k in enumerate(uniq_list)}
            inv = np.fromiter((lut[s] for s in seq_p), dtype=np.int64, count=n_rows)
        else:
            unique_prots, inv = factor_ids(protein_ids, "protein_ids")
    else:
        unique_prots, inv = factor_ids(protein_ids, "protein_ids")
        if inv.size != n_rows:
            raise ValueError(f"protein_ids length ({inv.size}) must match precursor rows ({n_rows}).")

    G = int(unique_prots.size)
    counts = np.bincount(inv, minlength=G).astype(np.int64)
    offsets = np.empty(G + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    row_order = np.argsort(inv, kind="mergesort").astype(np.int64)
    return unique_prots, offsets, row_order, counts


def _precursor_lmm_tobit_python(
    y: np.ndarray,
    prot_offsets: np.ndarray,
    row_order: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    c_huber: float = 1.345,
    max_iter: int = 25,
    tol: float = 1e-6,
    compute_cov_meas: bool = True,
    precursor_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray | bool]:
    """Exact pure-NumPy mirror of C++17 `quickmaffs_precursor_lmm_tobit_f64` (zero SciPy).

    When ``precursor_weights`` (fixed-baseline ``a_{gk}`` reliability weights ``omega_{gk} > 0``)
    is provided, implements the Carbon Spec 02.2.2 weighted Schur-complement Huber-LMM with
    ``W_{gki} = R_{gki} * omega_{gk} * w_{gki}^H`` and exact weighted residual variance.
    """
    Y_in = np.asarray(y, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    c_in = np.asarray(contrast, dtype=np.float64).reshape(-1)
    offs = np.asarray(prot_offsets, dtype=np.int64)
    rord = np.asarray(row_order, dtype=np.int64)
    pw_in = None if precursor_weights is None else np.asarray(precursor_weights, dtype=np.float64).reshape(-1)

    P, N = Y_in.shape
    F = int(X_in.shape[1])
    G = int(offs.size - 1)

    out_mu = np.full((G, N), np.nan, dtype=np.float64)
    out_mu_blup = np.full((G, N), np.nan, dtype=np.float64)
    out_lfc_lmm = np.full(G, np.nan, dtype=np.float64)
    out_se_lmm_model = np.full(G, np.nan, dtype=np.float64)
    out_run_resid = np.full((G, N), np.nan, dtype=np.float64)
    out_sigma2_run = np.full(G, np.nan, dtype=np.float64)
    out_sigma2_pep = np.full(G, np.nan, dtype=np.float64)
    out_df_pep = np.zeros(G, dtype=np.float64)
    out_df_run = np.zeros(G, dtype=np.float64)
    out_k_eff = np.full(G, np.nan, dtype=np.float64)
    out_n_pep_used = np.zeros(G, dtype=np.int64)
    out_n_disconn = np.zeros(G, dtype=np.int64)

    cov_is_full = False
    out_cov: np.ndarray | None = None
    if compute_cov_meas:
        if N <= 256:
            cov_is_full = True
            out_cov = np.zeros((G, N, N), dtype=np.float64)
        else:
            cov_is_full = False
            out_cov = np.zeros((G, N), dtype=np.float64)

    kappa2 = _huber_kappa2(float(c_huber))
    inv_phi = 0.6180339887498948482
    inv_phi2 = 0.3819660112501051518
    des_cache: dict[bytes, tuple[int, bool, float, np.ndarray, np.ndarray, int, np.ndarray]] = {}

    for g in range(G):
        r0 = int(offs[g])
        r1 = int(offs[g + 1])
        if r1 <= r0 or N == 0:
            continue
        rows_g = rord[r0:r1]
        Y_sub = Y_in[rows_g]
        obs_sub = np.isfinite(Y_sub)
        if not np.any(obs_sub):
            continue

        best_p, best_s, n_disc = _largest_bipartite_component(Y_sub, obs_sub)
        k_c = int(best_p.size)
        n_c = int(best_s.size)
        out_n_pep_used[g] = k_c
        out_n_disconn[g] = n_disc
        if k_c == 0 or n_c == 0:
            continue

        if n_c == 1:
            sj = int(best_s[0])
            vals = Y_sub[best_p, sj]
            mv = _safe_median(vals[np.isfinite(vals)])
            out_mu[g, sj] = mv
            out_mu_blup[g, sj] = mv
            out_run_resid[g, sj] = 0.0
            out_k_eff[g] = 1.0
            continue

        # 2. GL(F)- & contrast-scale-invariant orthonormal basis Q_cent for centered X_c (cached by best_s)
        s_key = best_s.tobytes()
        cached_des = des_cache.get(s_key)
        if cached_des is not None:
            r_cent, contrast_ok, c_scale_tot, Q_cent, c_q, d_run, P_perp = cached_des
        else:
            r_cent = 0
            contrast_ok = False
            c_scale_tot = 0.0
            Q_cent = np.zeros((n_c, 0), dtype=np.float64)
            c_q = np.zeros(0, dtype=np.float64)
            if F > 0:
                X_c_raw = X_in[best_s]
                abs_max_f = np.max(np.abs(X_c_raw), axis=0)
                X_cent = X_c_raw - np.mean(X_c_raw, axis=0, keepdims=True)
                mx_f = np.max(np.abs(X_cent), axis=0)
                col_sc = np.where((abs_max_f > 0.0) & (mx_f > 1e-14 * abs_max_f), mx_f, 0.0)
                bad_zero_c = bool(np.any((col_sc == 0.0) & (c_in != 0.0)))
                active_f = col_sc > 0.0
                X_eq = np.zeros((n_c, F), dtype=np.float64)
                c_eq = np.zeros(F, dtype=np.float64)
                if np.any(active_f):
                    X_eq[:, active_f] = X_cent[:, active_f] / col_sc[None, active_f]
                    c_eq[active_f] = c_in[active_f] / col_sc[active_f]
                c_eq_peak = float(np.max(np.abs(c_eq))) if F > 0 else 0.0
                if (not bad_zero_c) and c_eq_peak > 0.0 and math.isfinite(c_eq_peak):
                    c_scale_tot = c_eq_peak
                    c_eq = c_eq / c_eq_peak
                G_x = X_eq.T @ X_eq
                G_x = 0.5 * (G_x + G_x.T)
                gx_val, gx_vec = np.linalg.eigh(G_x)
                max_gev = float(np.max(gx_val)) if gx_val.size > 0 else 0.0
                gev_cut = 1e-12 * max_gev * float(max(n_c, F))
                keep_m = [f_i for f_i in range(F - 1, -1, -1) if max_gev > 0.0 and gx_val[f_i] > gev_cut]
                r_cent = len(keep_m)
                if r_cent > 0:
                    Q_cent = np.zeros((n_c, r_cent), dtype=np.float64)
                    for m_i, ev_idx in enumerate(keep_m):
                        q_col = (X_eq @ gx_vec[:, ev_idx]) / math.sqrt(float(gx_val[ev_idx]))
                        q_col = q_col - float(np.mean(q_col))
                        qn = float(np.linalg.norm(q_col))
                        if qn > 0.0:
                            q_col = q_col / qn
                        Q_cent[:, m_i] = q_col
                    if (not bad_zero_c) and c_scale_tot > 0.0:
                        c_norm2 = float(np.dot(c_eq, c_eq))
                        V_keep = gx_vec[:, keep_m]
                        vc = V_keep.T @ c_eq
                        proj_norm2 = float(np.dot(vc, vc))
                        resid2 = max(0.0, c_norm2 - proj_norm2)
                        if resid2 <= 1e-12 * max(c_norm2, 1e-30):
                            c_q = vc / np.sqrt(gx_val[keep_m])
                            contrast_ok = True
            d_run = max(n_c - 1 - r_cent, 0)
            P_perp = np.eye(n_c, dtype=np.float64) - np.full((n_c, n_c), 1.0 / float(n_c), dtype=np.float64)
            if r_cent > 0:
                P_perp = P_perp - (Q_cent @ Q_cent.T)
            des_cache[s_key] = (r_cent, contrast_ok, c_scale_tot, Q_cent, c_q, d_run, P_perp)
        out_df_run[g] = float(d_run)

        # 3. Single-peptide fast path (k_c == 1, n_c >= 2)
        if k_c == 1:
            y_v = Y_sub[int(best_p[0]), best_s]
            out_mu[g, best_s] = y_v
            out_mu_blup[g, best_s] = y_v
            out_k_eff[g] = 1.0
            y0 = _safe_median(y_v)
            mu_c = y_v - y0
            mu_c = mu_c - float(np.mean(mu_c))
            m_peak = float(np.max(np.abs(mu_c)))
            if r_cent > 0:
                gamma_lmm = Q_cent.T @ mu_c
                if contrast_ok:
                    out_lfc_lmm[g] = c_scale_tot * float(np.dot(c_q, gamma_lmm))
                run_res = mu_c - (Q_cent @ gamma_lmm)
            else:
                run_res = mu_c.copy()
            out_run_resid[g, best_s] = run_res
            if d_run >= 1:
                if m_peak > 0.0 and math.isfinite(m_peak):
                    z_r = run_res / m_peak
                    s2_run = m_peak * (m_peak * (float(np.dot(z_r, z_r)) / float(d_run)))
                else:
                    s2_run = 0.0
                out_sigma2_run[g] = s2_run
                if contrast_ok:
                    cq2 = float(np.dot(c_q, c_q))
                    out_se_lmm_model[g] = c_scale_tot * math.sqrt(max(s2_run, 0.0) * cq2)
            continue

        # 4. Multi-peptide connected component (k_c >= 2, n_c >= 2)
        Y_c = Y_sub[np.ix_(best_p, best_s)]
        M_c = obs_sub[np.ix_(best_p, best_s)]
        n_obs = int(np.sum(M_c))
        y0 = _safe_median(Y_c[M_c])
        Y_shift = np.where(M_c, Y_c - y0, 0.0)
        if pw_in is not None:
            omega_c = pw_in[rows_g[best_p]]
            omega_c = np.where(np.isfinite(omega_c) & (omega_c > 0.0), omega_c, 1.0)
            omega_med = float(np.median(omega_c))
            if omega_med > 0.0:
                omega_c = np.clip(omega_c / omega_med, 0.20, 5.0)
            sqrt_omega_c = np.sqrt(omega_c)
            W_base = np.where(M_c, omega_c[:, None], 0.0)
        else:
            omega_c = None
            sqrt_omega_c = None
            W_base = M_c.astype(np.float64)
        W = W_base.copy()
        W_h = M_c.astype(np.float64)
        y_sh_obs = Y_shift[M_c]
        pk_sh = float(np.max(np.abs(y_sh_obs))) if y_sh_obs.size > 0 else 0.0
        if pk_sh > 1e150:
            y_iqr = 2.0 * float(np.quantile(0.5 * y_sh_obs, 0.75) - np.quantile(0.5 * y_sh_obs, 0.25))
        else:
            y_iqr = float(np.quantile(y_sh_obs, 0.75) - np.quantile(y_sh_obs, 0.25))
        y_span = y_iqr if y_iqr > 0.0 else pk_sh
        r_eps = 1e-12 * y_span

        df_i = n_obs - (k_c + n_c - 1)
        out_df_pep[g] = float(df_i) if df_i > 0 else 0.0

        if df_i <= 1 or math.isinf(float(c_huber)):
            alpha, mu = _solve_additive_wls(Y_shift, W)
        else:
            if bool(np.all(M_c)) and pk_sh <= 1e150:
                mu = np.median(Y_shift, axis=0)
                mu = mu - _safe_median(mu)
                alpha = np.zeros(k_c, dtype=np.float64)
                for _ in range(8):
                    alpha = np.median(Y_shift - mu[None, :], axis=1)
                    mu = np.median(Y_shift - alpha[:, None], axis=0)
                    mm = _safe_median(mu)
                    mu = mu - mm
                    alpha = alpha + mm
            else:
                Y_nan = np.where(M_c, Y_shift, np.nan)
                mu = _safe_nanmedian_axis(Y_nan, axis=0)
                mu = mu - _safe_median(mu)
                alpha = np.zeros(k_c, dtype=np.float64)
                for _ in range(8):
                    alpha = _safe_nanmedian_axis(Y_nan - mu[None, :], axis=1)
                    mu = _safe_nanmedian_axis(Y_nan - alpha[:, None], axis=0)
                    mm = _safe_median(mu)
                    mu = mu - mm
                    alpha = alpha + mm
            zero_mad_sigma = (1e-12 * y_span) if y_span > 0.0 else 0.0
            tol_eff = float(tol) * y_span
            scale_df = math.sqrt(float(n_obs) / float(df_i))
            prev_mu = mu.copy()
            for _ in range(int(max_iter)):
                R = np.where(M_c, Y_shift - alpha[:, None] - mu[None, :], 0.0)
                R_sc = R * sqrt_omega_c[:, None] if sqrt_omega_c is not None else R
                abs_r = np.abs(R_sc[M_c])
                r_peak = float(np.max(abs_r)) if abs_r.size > 0 else 0.0
                if r_peak <= r_eps:
                    break
                mad = 1.4826 * _safe_median(abs_r)
                if not (mad > 0.0) and (2 * df_i < n_obs):
                    nz_r = abs_r[abs_r > r_eps]
                    if nz_r.size > 0:
                        mad = 1.4826 * _safe_median(nz_r)
                sigma = (mad * scale_df) if mad > 0.0 else zero_mad_sigma
                denom_sig = max(sigma, 1e-300)
                U = np.abs(R_sc) / denom_sig
                W_raw = np.where(U <= float(c_huber), 1.0, float(c_huber) / np.maximum(U, 1e-300))
                W_h = np.where(M_c, np.maximum(W_raw, 1e-300), 0.0)
                W = W_base * W_h
                alpha, mu = _solve_additive_wls(Y_shift, W)
                step = float(np.max(np.abs(mu - prev_mu)))
                prev_mu = mu.copy()
                if step <= tol_eff:
                    break

        mu_med = _safe_median(mu)
        level = y0 + _safe_median(alpha + mu_med)
        out_mu[g, best_s] = (mu - mu_med) + level

        mu_mean0 = float(np.mean(mu))
        mu = mu - mu_mean0
        alpha_c = alpha + mu_mean0

        # Huber-consistent within-run peptide variance tau2_pep
        tau2_pep = float("nan")
        if df_i > 0:
            R_fin = np.where(M_c, Y_shift - alpha_c[:, None] - mu[None, :], 0.0)
            R_fin_sc = R_fin * sqrt_omega_c[:, None] if sqrt_omega_c is not None else R_fin
            r_obs = R_fin_sc[M_c]
            if np.all(np.isfinite(r_obs)):
                abs_r_fin = np.abs(r_obs)
                r_peak_fin = float(np.max(abs_r_fin)) if abs_r_fin.size > 0 else 0.0
                mad_fin = _safe_median(abs_r_fin)
                wr_obs = np.abs(W_h[M_c] * r_obs)
                struct_zero_mad = (
                    (not math.isinf(float(c_huber)))
                    and (mad_fin == 0.0)
                    and (r_peak_fin > r_eps)
                    and (2 * df_i < n_obs)
                )
                if (not struct_zero_mad) and np.all(np.isfinite(wr_obs)):
                    max_wr = float(np.max(wr_obs)) if wr_obs.size > 0 else 0.0
                    if max_wr > 0.0 and math.isfinite(max_wr):
                        z_w = wr_obs / max_wr
                        eff_kappa2 = 1.0 if df_i <= 1 else kappa2
                        tau2_pep = max_wr * (max_wr * (float(np.dot(z_w, z_w)) / (eff_kappa2 * float(df_i))))
                    elif math.isfinite(max_wr):
                        tau2_pep = 0.0

        # 5. Schur-complement Laplacian L_mu, spectral L_mu^+, and exact K_eff
        d_alpha = np.sum(W, axis=1)
        inv_da = 1.0 / np.maximum(d_alpha, 1e-300)
        L_off = -(W.T @ (W * inv_da[:, None]))
        L_off = 0.5 * (L_off + L_off.T)
        np.fill_diagonal(L_off, 0.0)
        L_mu = L_off.copy()
        np.fill_diagonal(L_mu, -np.sum(L_off, axis=1))

        l_val, l_vec = np.linalg.eigh(L_mu)
        max_lev = float(np.max(l_val)) if l_val.size > 0 else 0.0
        l_cut = 1e-12 * max_lev
        pos_l = (l_val > l_cut) if max_lev > 0.0 else np.zeros(n_c, dtype=bool)
        n_pos_l = int(np.sum(pos_l))
        if n_pos_l > 0:
            inv_lev = 1.0 / l_val[pos_l]
            tr_pinv = float(np.sum(inv_lev))
            L_pinv = (l_vec[:, pos_l] * inv_lev[None, :]) @ l_vec[:, pos_l].T
            L_pinv = 0.5 * (L_pinv + L_pinv.T)
        else:
            tr_pinv = 0.0
            L_pinv = np.zeros((n_c, n_c), dtype=np.float64)

        if n_pos_l == n_c - 1 and tr_pinv > 0.0 and math.isfinite(tr_pinv):
            k_eff_cap = float(np.sum(omega_c)) if omega_c is not None else float(k_c)
            k_eff_g = float(min(float(n_c - 1) / tr_pinv, k_eff_cap))
            if k_eff_g <= 0.0:
                k_eff_g = 1.0
        else:
            k_eff_g = 1.0
        out_k_eff[g] = k_eff_g

        # 6. Scale-normalized 1D profile Harville REML for (sigma2_run, sigma2_pep) >= 0
        mu_peak = float(np.max(np.abs(mu)))
        tau_rt = math.sqrt(tau2_pep) if (math.isfinite(tau2_pep) and tau2_pep > 0.0) else 0.0
        y_scale = max(mu_peak, tau_rt)

        sig2_pep_hat = tau2_pep
        sig2_run_hat = float("nan")
        rho_hat = 0.0
        rho_is_inf = False

        if d_run >= 1 and max_lev > 0.0:
            A_mat = P_perp @ L_pinv @ P_perp
            A_mat = 0.5 * (A_mat + A_mat.T)
            a_val, a_vec = np.linalg.eigh(A_mat)
            max_aev = float(np.max(a_val)) if a_val.size > 0 else 0.0
            mu_n = (mu / y_scale) if y_scale > 0.0 else np.zeros(n_c, dtype=np.float64)
            lam_list: list[float] = []
            u2_list: list[float] = []
            if max_aev > 0.0:
                a_cut = 1e-12 * max_aev
                for r_i in range(n_c - 1, -1, -1):
                    if len(lam_list) >= d_run or a_val[r_i] <= a_cut:
                        break
                    u_r = float(np.dot(a_vec[:, r_i], mu_n))
                    lam_list.append(float(a_val[r_i]))
                    u2_list.append(u_r * u_r)
            d_eff_run = len(lam_list)
            if d_eff_run >= 1:
                lam_arr = np.asarray(lam_list, dtype=np.float64)
                u2_arr = np.asarray(u2_list, dtype=np.float64)
                if df_i <= 0 or not math.isfinite(tau2_pep):
                    sig2_pep_hat = float("nan")
                    sig2_run_hat = y_scale * (y_scale * (float(np.sum(u2_arr)) / float(d_eff_run)))
                    rho_is_inf = True
                elif y_scale == 0.0:
                    sig2_pep_hat = 0.0
                    sig2_run_hat = 0.0
                    rho_hat = 0.0
                else:
                    tau2_n = (tau2_pep / y_scale) / y_scale
                    df_p_d = float(df_i)
                    rss_pep_n = df_p_d * tau2_n
                    if not (rss_pep_n > 0.0):
                        sig2_pep_hat = 0.0
                        sig2_run_hat = y_scale * (y_scale * (float(np.sum(u2_arr)) / float(d_eff_run)))
                        rho_is_inf = sig2_run_hat > 0.0
                    else:
                        n_reml = df_p_d + float(d_eff_run)
                        lam_bar = float(np.mean(lam_arr))
                        lam_t = lam_arr.tolist()
                        u2_t = u2_arr.tolist()
                        d_len = len(lam_t)

                        def _eval_nll(rv: float) -> float:
                            q_s = rss_pep_n
                            ld = 0.0
                            for i_l in range(d_len):
                                den_i = rv + lam_t[i_l]
                                q_s += u2_t[i_l] / den_i
                                ld += math.log(den_i)
                            return n_reml * math.log(q_s / n_reml) + ld

                        def _eval_grad(rv: float) -> float:
                            q_s = rss_pep_n
                            s1 = 0.0
                            s2 = 0.0
                            for i_l in range(d_len):
                                inv_d = 1.0 / (rv + lam_t[i_l])
                                s1 += inv_d
                                u_inv = u2_t[i_l] * inv_d
                                q_s += u_inv
                                s2 += u_inv * inv_d
                            return s1 - (n_reml / q_s) * s2

                        n_grid = 66
                        r_grid = np.empty(n_grid, dtype=np.float64)
                        r_grid[0] = 0.0
                        r_grid[1:] = lam_bar * (10.0 ** np.linspace(-8.0, 8.0, n_grid - 1))
                        den_g = r_grid[:, None] + lam_arr[None, :]
                        q_g = rss_pep_n + np.sum(u2_arr[None, :] / den_g, axis=1)
                        f_grid = n_reml * np.log(q_g / n_reml) + np.sum(np.log(den_g), axis=1)
                        best_idx = int(np.argmin(f_grid))
                        if best_idx == 0:
                            lo, hi = 0.0, float(r_grid[1])
                        elif best_idx < n_grid - 1:
                            lo, hi = float(r_grid[best_idx - 1]), float(r_grid[best_idx + 1])
                        else:
                            lo, hi = float(r_grid[n_grid - 2]), float(r_grid[n_grid - 1])
                            f_hi = float(f_grid[n_grid - 1])
                            for _ in range(24):
                                next_hi = hi * 10.0
                                if not math.isfinite(next_hi):
                                    break
                                f_next = _eval_nll(next_hi)
                                if f_next < f_hi:
                                    lo = hi
                                    hi = next_hi
                                    f_hi = f_next
                                else:
                                    hi = next_hi
                                    break

                        g_lo = _eval_grad(lo)
                        g_hi = _eval_grad(hi)
                        if best_idx == 0 and g_lo >= 0.0 and g_hi >= 0.0:
                            rho_opt = 0.0
                        elif g_lo <= 0.0 and g_hi >= 0.0:
                            a_b, b_b = lo, hi
                            for _ in range(60):
                                mid_b = 0.5 * (a_b + b_b)
                                if _eval_grad(mid_b) <= 0.0:
                                    a_b = mid_b
                                else:
                                    b_b = mid_b
                            rho_opt = 0.5 * (a_b + b_b)
                        else:
                            a_gs, b_gs = lo, hi
                            c_gs = a_gs + inv_phi2 * (b_gs - a_gs)
                            d_gs = a_gs + inv_phi * (b_gs - a_gs)
                            fc = _eval_nll(c_gs)
                            fd = _eval_nll(d_gs)
                            for _ in range(64):
                                if fc <= fd:
                                    b_gs, d_gs, fd = d_gs, c_gs, fc
                                    c_gs = a_gs + inv_phi2 * (b_gs - a_gs)
                                    fc = _eval_nll(c_gs)
                                else:
                                    a_gs, c_gs, fc = c_gs, d_gs, fd
                                    d_gs = a_gs + inv_phi * (b_gs - a_gs)
                                    fd = _eval_nll(d_gs)
                            rho_opt = 0.5 * (a_gs + b_gs)
                        if float(f_grid[0]) <= _eval_nll(rho_opt):
                            rho_opt = 0.0
                        rho_hat = max(rho_opt, 0.0)
                        q_opt = rss_pep_n + float(np.sum(u2_arr / (rho_hat + lam_arr)))
                        s2p_n = q_opt / n_reml
                        sig2_pep_hat = y_scale * (y_scale * s2p_n)
                        sig2_run_hat = rho_hat * sig2_pep_hat

        out_sigma2_pep[g] = sig2_pep_hat
        out_sigma2_run[g] = sig2_run_hat

        if out_cov is not None and math.isfinite(sig2_pep_hat) and sig2_pep_hat > 0.0:
            if cov_is_full:
                out_cov[g][np.ix_(best_s, best_s)] = sig2_pep_hat * L_pinv
            else:
                out_cov[g, best_s] = sig2_pep_hat * np.diag(L_pinv)

        # 7. Exact scale-normalized M_tilde(rho) = (1 + rho) M(rho) GLS beta_LMM, model SE, and BLUP
        blup_fac = 0.0
        if rho_is_inf:
            blup_fac = 1.0
            M_rho = np.eye(n_c, dtype=np.float64) - np.full((n_c, n_c), 1.0 / float(n_c), dtype=np.float64)
        elif np.any(pos_l):
            ev_p = l_val[pos_l]
            if rho_hat > 1.0:
                inv_rho = 1.0 / rho_hat
                blup_fac = 1.0 / (1.0 + inv_rho)
                w_ev = ((1.0 + inv_rho) * ev_p) / (inv_rho + ev_p)
            else:
                blup_fac = rho_hat / (1.0 + rho_hat)
                w_ev = ((1.0 + rho_hat) * ev_p) / (1.0 + rho_hat * ev_p)
            M_rho = (l_vec[:, pos_l] * w_ev[None, :]) @ l_vec[:, pos_l].T
            M_rho = 0.5 * (M_rho + M_rho.T)
        else:
            M_rho = np.zeros((n_c, n_c), dtype=np.float64)

        mu_fix = np.zeros(n_c, dtype=np.float64)
        use_ols_gls = rho_is_inf or (n_pos_l < n_c - 1)
        if r_cent > 0 and max_lev > 0.0:
            did_gls = False
            if not use_ols_gls:
                M_Q = M_rho @ Q_cent
                H_gls = Q_cent.T @ M_Q
                H_gls = 0.5 * (H_gls + H_gls.T)
                rhs_gls = M_Q.T @ mu
                ev_h = np.linalg.eigvalsh(H_gls)
                if ev_h.size > 0 and float(ev_h[-1]) > 1e-12 and float(ev_h[0]) > 1e-10 * float(ev_h[-1]):
                    try:
                        L_h = np.linalg.cholesky(H_gls)
                        y_h = np.linalg.solve(L_h, rhs_gls)
                        gamma_lmm = np.linalg.solve(L_h.T, y_h)
                        did_gls = True
                        if contrast_ok:
                            out_lfc_lmm[g] = c_scale_tot * float(np.dot(c_q, gamma_lmm))
                            sig2_tot_hat = (sig2_pep_hat + sig2_run_hat) if rho_hat > 0.0 else sig2_pep_hat
                            if math.isfinite(sig2_tot_hat) and sig2_tot_hat >= 0.0:
                                vc_y = np.linalg.solve(L_h, c_q)
                                var_u = max(float(np.dot(vc_y, vc_y)), 0.0)
                                out_se_lmm_model[g] = c_scale_tot * math.sqrt(max(sig2_tot_hat * var_u, 0.0))
                        mu_fix = Q_cent @ gamma_lmm
                    except np.linalg.LinAlgError:
                        did_gls = False
            if not did_gls:
                gamma_lmm = Q_cent.T @ mu
                if contrast_ok:
                    out_lfc_lmm[g] = c_scale_tot * float(np.dot(c_q, gamma_lmm))
                    if math.isfinite(sig2_run_hat) and sig2_run_hat >= 0.0:
                        out_se_lmm_model[g] = c_scale_tot * math.sqrt(sig2_run_hat * float(np.dot(c_q, c_q)))
                mu_fix = Q_cent @ gamma_lmm

        run_res = mu - mu_fix
        out_run_resid[g, best_s] = run_res
        if rho_is_inf:
            out_mu_blup[g, best_s] = out_mu[g, best_s]
        else:
            b_hat = (blup_fac * (M_rho @ run_res)) if blup_fac > 0.0 else np.zeros(n_c, dtype=np.float64)
            mu_blup_c = mu_fix + b_hat
            out_mu_blup[g, best_s] = (mu_blup_c + mu_mean0 - mu_med) + level

    res: dict[str, np.ndarray | bool] = {
        "log2_abundance": out_mu,
        "log2_abundance_blup": out_mu_blup,
        "lfc_lmm": out_lfc_lmm,
        "se_lmm_model": out_se_lmm_model,
        "run_resid": out_run_resid,
        "sigma2_run": out_sigma2_run,
        "sigma2_pep": out_sigma2_pep,
        "df_pep": out_df_pep,
        "df_run": out_df_run,
        "k_eff": out_k_eff,
        "n_peptides_used": out_n_pep_used,
        "n_disconnected_runs_masked": out_n_disconn,
    }
    if compute_cov_meas and out_cov is not None:
        res["cov_meas"] = out_cov
        res["cov_meas_is_full"] = cov_is_full
    return res


def run_precursor_lmm_tobit_de(
    log2_precursors: np.ndarray,
    protein_ids: np.ndarray | Sequence[Any],
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    c_huber_precursor: float = 1.345,
    max_iter_precursor: int = 25,
    tol_precursor: float = 1e-6,
    mode_normalize: bool = True,
    normalization: str | None = None,
    anchor_mask: np.ndarray | None = None,
    eta_max: float = 0.35,
    precursor_weighting: bool = False,
    mnar_engine: str = "tobit",
    gh_link: str = "probit",
    tau_beta: float = 6.0,
    lod_quantile: float = 0.05,
    lod_values: np.ndarray | None = None,
    p_mcar: float | str = "auto",
    variance_estimator: str = "moderated_hc2",
    c_huber: float | str = "adaptive",
    eb_mode: str = "two_sided",
    eb_trend: bool = True,
    eb_robust: bool = True,
    use_precursor_count_eb: bool = True,
    eb_small_n_threshold: float = 30.0,
    lod_variance_inflation: float = 1.5,
    fdr_method: str = "bh",
    max_iter: int = 40,
    tol: float = 1e-6,
    use_native: bool = True,
    n_threads: int = 0,
    return_evidence: bool = False,
    sample_ids: Sequence[Any] | None = None,
    clusters: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """1-Stage C++17 OpenMP Precursor Huber-LMM + 2D (A_g, log K_g^eff) Smyth EB + Tobit MNAR Rescue (QuickMAFFS v2.0).

    Fits observed log2 precursor intensities directly in a 1-stage Huber linear mixed model
    ``y_{g,k,i} = alpha_{g,k} + x_i^T beta_g + b_{g,i} + eps_{g,k,i}`` using exact O(K_{g,i})
    Sherman-Morrison run covariance inversion (reduced to the compact N_c x N_c Schur-complement
    Laplacian), Harville REML variance components ``(sigma^2_{run,g}, sigma^2_{pep,g}) >= 0``
    (with 0-df peptide blocks attributed to ``sigma^2_{run,g}``), exact effective precursor count
    ``K_g^eff = (N_c - 1) / tr(L_mu^+)``, 2D ``(A_g, log K_g^eff)`` monotone-non-increasing Smyth
    Empirical Bayes moderation paired with unshrunk run-level CR2/HC2/HC3 sandwich variance
    (zero pseudo-replication), and monotone 1-vs-m / 0-vs-m left-censored Tobit-EB profile LRT
    rescue for low-abundance MNAR proteins failing the continuous run-level test. Zero SciPy.
    """
    ve_norm = variance_estimator.strip().lower() if isinstance(variance_estimator, str) else ""
    if ve_norm not in ("moderated_hc2", "hc3", "hc2"):
        raise ValueError(
            f"variance_estimator must be 'moderated_hc2', 'hc3', or 'hc2', got {variance_estimator!r}."
        )
    if not isinstance(eb_mode, str) or eb_mode not in ("two_sided", "upward_safe"):
        raise ValueError(f"eb_mode must be 'two_sided' or 'upward_safe', got {eb_mode!r}.")
    if not isinstance(eb_trend, (bool, np.bool_)):
        raise ValueError(f"eb_trend must be a bool, got {eb_trend!r}.")
    if not isinstance(eb_robust, (bool, np.bool_)):
        raise ValueError(f"eb_robust must be a bool, got {eb_robust!r}.")
    if not isinstance(use_precursor_count_eb, (bool, np.bool_)):
        raise ValueError(f"use_precursor_count_eb must be a bool, got {use_precursor_count_eb!r}.")
    if not isinstance(use_native, (bool, np.bool_)):
        raise ValueError(f"use_native must be a bool, got {use_native!r}.")
    if not isinstance(mode_normalize, (bool, np.bool_)):
        raise ValueError(f"mode_normalize must be a bool, got {mode_normalize!r}.")
    if normalization is None:
        norm_mode = "mode" if bool(mode_normalize) else "none"
    elif isinstance(normalization, str) and normalization.strip().lower() in (
        "none",
        "mode",
        "monotone_mode_drift",
    ):
        norm_mode = normalization.strip().lower()
    else:
        raise ValueError(
            f"normalization must be None, 'none', 'mode', or 'monotone_mode_drift', got {normalization!r}."
        )
    if not isinstance(precursor_weighting, (bool, np.bool_)):
        raise ValueError(f"precursor_weighting must be a bool, got {precursor_weighting!r}.")
    if not isinstance(mnar_engine, str) or mnar_engine.strip().lower() not in ("tobit", "gh_mnar"):
        raise ValueError(f"mnar_engine must be 'tobit' or 'gh_mnar', got {mnar_engine!r}.")
    mnar_mode = mnar_engine.strip().lower()
    if not isinstance(gh_link, str) or gh_link.strip().lower() not in ("probit", "logistic"):
        raise ValueError(f"gh_link must be 'probit' or 'logistic', got {gh_link!r}.")
    gh_link_mode = gh_link.strip().lower()
    tb_f = float(tau_beta)
    tb_sq = tb_f * tb_f
    if not math.isfinite(tb_f) or tb_f <= 0.0 or tb_sq <= 0.0 or not math.isfinite(1.0 / tb_sq):
        raise ValueError(f"tau_beta must be finite and > 0 (with finite inverse square), got {tau_beta!r}.")
    if isinstance(lod_quantile, (bool, np.bool_, str, bytes)):
        raise ValueError(f"lod_quantile must be a float in (0, 1), got {lod_quantile!r}.")
    lod_q = float(lod_quantile)
    if not math.isfinite(lod_q) or not (0.0 < lod_q < 1.0):
        raise ValueError(f"lod_quantile must be strictly in (0, 1), got {lod_quantile!r}.")
    if isinstance(p_mcar, str):
        if p_mcar.strip().lower() != "auto":
            raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.")
        p_mcar_auto = True
        p_mcar_fixed = 0.0
    elif isinstance(p_mcar, (bool, np.bool_, bytes)):
        raise ValueError(f"p_mcar must be 'auto' or a float in [1e-6, 0.50], got {p_mcar!r}.")
    else:
        p_mcar_fixed = float(p_mcar)
        if not math.isfinite(p_mcar_fixed) or not (1e-6 <= p_mcar_fixed <= 0.50):
            raise ValueError(f"p_mcar must be in [1e-6, 0.50], got {p_mcar!r}.")
        p_mcar_auto = False
    if isinstance(lod_variance_inflation, (bool, np.bool_, str, bytes)):
        raise ValueError(f"lod_variance_inflation must be finite and > 0, got {lod_variance_inflation!r}.")
    lvi = float(lod_variance_inflation)
    if not math.isfinite(lvi) or lvi <= 0.0:
        raise ValueError(f"lod_variance_inflation must be finite and > 0, got {lod_variance_inflation!r}.")
    if not isinstance(fdr_method, str) or fdr_method.strip().lower() not in ("bh", "ihw"):
        raise ValueError(f"fdr_method must be 'bh' or 'ihw', got {fdr_method!r}.")
    fdr_mode = fdr_method.strip().lower()
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    max_iter_i = int(max_iter)
    if isinstance(tol, (bool, np.bool_, str, bytes)):
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}.")

    c_p_val = float(c_huber_precursor)
    if math.isnan(c_p_val) or c_p_val <= 0.0:
        raise ValueError(f"c_huber_precursor must be > 0 or inf, got {c_huber_precursor!r}.")
    max_it_p = int(max_iter_precursor)
    if max_it_p < 1:
        raise ValueError(f"max_iter_precursor must be >= 1, got {max_iter_precursor!r}.")
    tol_p = float(tol_precursor)
    if not math.isfinite(tol_p) or tol_p <= 0.0:
        raise ValueError(f"tol_precursor must be finite and > 0, got {tol_precursor!r}.")
    use_k_eb = bool(use_precursor_count_eb)

    X_arr = _as_real_2d_float(X, "X")
    c_arr = _as_real_1d_float(contrast, "contrast")
    Y_prec_in = _as_real_2d_float(log2_precursors, "log2_precursors")
    P, N = Y_prec_in.shape
    if X_arr.shape[0] != N:
        raise ValueError(f"X rows ({X_arr.shape[0]}) must match precursor sample count ({N}).")

    # Overflow/underflow-free power-of-2 global response prescaling (exact scale invariance across 1e-160..1e155)
    fin_prec = np.isfinite(Y_prec_in)
    y_glob_scale = 1.0
    log_yg = 0.0
    if np.any(fin_prec):
        y_peak_in = float(np.max(np.abs(Y_prec_in[fin_prec])))
        if math.isfinite(y_peak_in) and (y_peak_in > 1e4 or (0.0 < y_peak_in < 1e-3)):
            y_glob_scale = math.ldexp(1.0, int(round(math.log2(y_peak_in))))
            log_yg = math.log(y_glob_scale)
    Y_prec_work = (Y_prec_in / y_glob_scale) if y_glob_scale != 1.0 else Y_prec_in

    if lod_values is not None:
        lod_arr = _as_real_1d_float(lod_values, "lod_values")
        if lod_arr.shape != (N,):
            raise ValueError(f"lod_values length ({lod_arr.size}) must match N={N}.")
        if not np.all(np.isfinite(lod_arr)):
            raise ValueError("lod_values must contain only finite values.")
        if y_glob_scale != 1.0:
            lod_arr = lod_arr / y_glob_scale
    else:
        lod_arr = None

    Q_full, Q_null, w_dual_u, c_q_u, c_scale = _reduce_design_invariant(X_arr, c_arr)
    c_u = c_arr.astype(np.float64, copy=True) / c_scale
    log_c_scale2 = 2.0 * math.log(c_scale)

    unique_prots, prot_offsets, row_order, n_pep = _factor_protein_ids_csr(protein_ids, P)
    G = int(unique_prots.size)

    # Check native availability once
    use_nat_lmm = False
    use_nat_hub = False
    if bool(use_native):
        from ..native_backend import has_core_symbol, precursor_huber_native, precursor_lmm_tobit_native

        use_nat_lmm = has_core_symbol("quickmaffs_precursor_lmm_tobit_f64")
        use_nat_hub = has_core_symbol("quickmaffs_precursor_huber_f64")

    # Stage 1: Optional protein-level normalization (HSM scalar or v3 monotone mode drift)
    #          + optional v3 fixed-baseline (a_{gk}) precursor variance weighting + 1-stage Precursor LMM
    mode_shifts = np.zeros(N, dtype=np.float64)
    drift_details: dict[str, Any] | None = None
    Y_prec_fit = Y_prec_work
    Y_pre_mu: np.ndarray | None = None
    df_pre_pep: np.ndarray | None = None

    if (norm_mode != "none" or bool(precursor_weighting)) and G > 0 and N >= 2:
        if use_nat_hub:
            pre_s = precursor_huber_native(
                Y_prec_work,
                prot_offsets,
                row_order,
                c_huber=c_p_val,
                max_iter=max_it_p,
                tol=tol_p,
                compute_cov_meas=False,
                n_threads=int(n_threads),
            )
            Y_pre_mu = np.asarray(pre_s["log2_abundance"], dtype=np.float64)
            df_pre_pep = np.asarray(pre_s["df_pep"], dtype=np.float64)
        else:
            pre_s = summarize_peptides_huber(
                Y_prec_work,
                protein_ids,
                c_huber=c_p_val,
                max_iter=max_it_p,
                tol=tol_p,
                mode_normalize=False,
                use_native=False,
                n_threads=int(n_threads),
                return_cov_meas=False,
            )
            Y_pre_mu = np.asarray(pre_s["log2_abundance"], dtype=np.float64)
            df_pre_pep = np.asarray(pre_s["df_pep"], dtype=np.float64)

        if norm_mode == "monotone_mode_drift":
            drift_details = mode_spline_drift_normalize(
                Y_pre_mu,
                anchor_mask=anchor_mask,
                eta_max=eta_max,
                return_details=True,
            )
            mode_shifts = np.asarray(drift_details["delta_0"], dtype=np.float64)
            Y_prec_fit = _apply_drift_map_to_matrix(Y_prec_work, drift_details)
            Y_pre_mu = np.asarray(drift_details["normalized_log2"], dtype=np.float64)
        elif norm_mode == "mode":
            mc_out = mode_center_log2(Y_pre_mu)
            if isinstance(mc_out, dict):
                mode_shifts = np.asarray(mc_out.get("shifts", np.zeros(N, dtype=np.float64)), dtype=np.float64)
            elif isinstance(mc_out, tuple) and len(mc_out) >= 2:
                mode_shifts = np.asarray(mc_out[1], dtype=np.float64)
            else:
                arr_mc = np.asarray(mc_out, dtype=np.float64)
                if arr_mc.shape == Y_pre_mu.shape:
                    diff_mc = Y_pre_mu - arr_mc
                    mode_shifts = np.array(
                        [float(np.nanmedian(diff_mc[:, j])) if np.any(np.isfinite(diff_mc[:, j])) else 0.0 for j in range(N)],
                        dtype=np.float64,
                    )
            if np.all(np.isfinite(mode_shifts)) and np.any(mode_shifts != 0.0):
                Y_prec_fit = Y_prec_work - mode_shifts[None, :]
                Y_pre_mu = Y_pre_mu - mode_shifts[None, :]

    prec_weights: np.ndarray | None = None
    if bool(precursor_weighting) and G > 0 and N >= 2 and Y_pre_mu is not None and df_pre_pep is not None:
        prec_weights, _ = _estimate_precursor_variance_weights(
            Y_prec_fit, prot_offsets, row_order, Y_pre_mu, df_pre_pep
        )

    if use_nat_lmm and prec_weights is None:
        lmm_res = precursor_lmm_tobit_native(
            Y_prec_fit,
            prot_offsets,
            row_order,
            X_arr,
            c_arr,
            c_huber=c_p_val,
            max_iter=max_it_p,
            tol=tol_p,
            compute_cov_meas=True,
            n_threads=int(n_threads),
        )
    else:
        lmm_res = _precursor_lmm_tobit_python(
            Y_prec_fit,
            prot_offsets,
            row_order,
            X_arr,
            c_arr,
            c_huber=c_p_val,
            max_iter=max_it_p,
            tol=tol_p,
            compute_cov_meas=True,
            precursor_weights=prec_weights,
        )

    Y = np.asarray(lmm_res["log2_abundance"], dtype=np.float64)
    Y_blup = np.asarray(lmm_res["log2_abundance_blup"], dtype=np.float64)
    lfc_lmm = np.asarray(lmm_res["lfc_lmm"], dtype=np.float64)
    se_lmm_model = np.asarray(lmm_res["se_lmm_model"], dtype=np.float64)
    run_resid = np.asarray(lmm_res["run_resid"], dtype=np.float64)
    sigma2_run = np.asarray(lmm_res["sigma2_run"], dtype=np.float64)
    tau2_raw = np.asarray(lmm_res["sigma2_pep"], dtype=np.float64)
    df_pep = np.asarray(lmm_res["df_pep"], dtype=np.float64)
    df_run = np.asarray(lmm_res["df_run"], dtype=np.float64)
    k_eff = np.asarray(lmm_res["k_eff"], dtype=np.float64)
    n_pep_used = np.asarray(lmm_res["n_peptides_used"], dtype=np.int64)
    n_disc = np.asarray(lmm_res["n_disconnected_runs_masked"], dtype=np.int64)
    cov_meas_raw = np.asarray(lmm_res["cov_meas"], dtype=np.float64)
    cov_is_full = bool(lmm_res["cov_meas_is_full"])

    obs = np.isfinite(Y)
    n_obs_row = np.sum(obs, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        mean_abund = np.divide(
            np.sum(np.where(obs, Y, 0.0), axis=1),
            np.maximum(n_obs_row, 1),
            out=np.full(G, np.nan, dtype=np.float64),
            where=n_obs_row > 0,
        )

    # Stage 2: Empirical Bayes moderation of within-protein peptide variance sigma^2_{pep,g}
    tau2_mod, d0_tau, clean_tau_mask = _eb_moderate_tau2(
        tau2_raw,
        df_pep,
        n_pep_used,
        mean_abund,
        eb_trend=bool(eb_trend),
        eb_robust=bool(eb_robust),
    )

    fallback_multi_mask = (~clean_tau_mask) & (n_pep_used >= 2) & (n_obs_row >= 2)
    fallback_pinv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    disconn_runs_map: dict[int, np.ndarray] = {}
    if G > 0 and N > 0:
        for g_fb in np.flatnonzero(fallback_multi_mask):
            g_i = int(g_fb)
            rows_g = row_order[int(prot_offsets[g_i]) : int(prot_offsets[g_i + 1])]
            obs_sub_g = np.isfinite(Y_prec_fit[rows_g])
            kept_s_g = np.flatnonzero(obs[g_i])
            L_pinv_g = _unweighted_laplacian_pinv(
                obs_sub_g,
                kept_s_g,
                weights=(prec_weights[rows_g] if prec_weights is not None else None),
            )
            if L_pinv_g is not None:
                fallback_pinv[g_i] = (kept_s_g, L_pinv_g)
        for g_dc in np.flatnonzero(n_disc > 0):
            g_i = int(g_dc)
            rows_g = row_order[int(prot_offsets[g_i]) : int(prot_offsets[g_i + 1])]
            raw_obs_g = np.any(np.isfinite(Y_prec_fit[rows_g]), axis=0)
            disconn_runs_map[g_i] = raw_obs_g & (~obs[g_i])

    c_bar_meas = np.zeros(G, dtype=np.float64)
    if G > 0 and N > 0:
        tr_cov = np.einsum("gii->g", cov_meas_raw) if cov_is_full else np.sum(cov_meas_raw, axis=1)
        has_cov = clean_tau_mask & (n_obs_row >= 2)
        if np.any(has_cov):
            sf_c = tau2_mod[has_cov] / tau2_raw[has_cov]
            c_bar_meas[has_cov] = np.maximum(
                sf_c * tr_cov[has_cov] / np.maximum(n_obs_row[has_cov].astype(np.float64) - 1.0, 1.0),
                0.0,
            )
        one_pep_m = (n_pep_used == 1) & (n_obs_row >= 1)
        if np.any(one_pep_m):
            c_bar_meas[one_pep_m] = np.maximum(tau2_mod[one_pep_m], 0.0)
        for g_fb in np.flatnonzero((~has_cov) & (n_pep_used >= 2)):
            g_i = int(g_fb)
            if g_i in fallback_pinv:
                kept_s_g, L_pinv_g = fallback_pinv[g_i]
                c_bar_meas[g_i] = max(
                    float(tau2_mod[g_i]) * float(np.trace(L_pinv_g)) / max(float(kept_s_g.size - 1), 1.0),
                    0.0,
                )
            else:
                c_bar_meas[g_i] = max(float(tau2_mod[g_i]), 0.0)

    # Stage 3: Raw unshrunk run-level regression for CR2/HC2/HC3 sandwich + 1-stage LMM GLS contrast
    raw_ve = "hc3" if ve_norm == "moderated_hc2" else ve_norm
    base_res = run_tmt_plex_proteomics(
        Y,
        X_arr,
        c_arr,
        plex_ids=None,
        c_huber=c_huber,
        variance_estimator=raw_ve,
        eb_small_n_threshold=0.0,
        eb_mode=eb_mode,
        eb_trend=False,
        eb_robust=False,
        use_native=bool(use_native),
        n_threads=n_threads,
        singleton_arm_backstop=False,
        mode_shift_warn_threshold=None,
    )

    p2_valid = np.asarray(base_res["valid_protein"], dtype=bool)
    p2_conv = np.asarray(base_res["converged"], dtype=bool)
    p2_beta = np.asarray(base_res["beta"], dtype=np.float64)
    p2_lfc = np.asarray(base_res["lfc_log2"], dtype=np.float64).copy()
    p2_se = np.asarray(base_res["se_log2"], dtype=np.float64).copy()
    p2_se_mod = np.asarray(base_res["se_model_log2"], dtype=np.float64)
    p2_t = np.asarray(base_res["t_stat"], dtype=np.float64).copy()
    p2_df = np.asarray(base_res["df_eff"], dtype=np.float64).copy()
    p2_p = np.asarray(base_res["p_raw"], dtype=np.float64).copy()
    p2_sig = np.asarray(base_res["sigma_robust"], dtype=np.float64)
    unrep = (p2_se == 1e6) & (p2_t == 0.0) & (p2_p == 1.0)
    valid_part2 = (
        p2_valid
        & p2_conv
        & (~unrep)
        & np.isfinite(p2_p)
        & np.isfinite(p2_lfc)
        & np.isfinite(p2_se)
    )

    # Stage 4: Exact contrast measurement variance + 2D (A_g, log K_g^eff) Hierarchical Smyth EB
    v_meas_contrast = np.full(G, np.nan, dtype=np.float64)
    s2_meas_equiv = np.full(G, np.nan, dtype=np.float64)
    d0_prior_full = np.full(G, np.nan, dtype=np.float64)
    log_s0_prior_full = np.full(G, np.nan, dtype=np.float64)
    s2_bio_prior = 0.0
    eps_bio_prior = 1e-12
    eb_surf_meta: dict[str, Any] | None = None
    omh_w_sum = 0.0
    omh_n_sum = 0.0

    cand_idx = np.flatnonzero(valid_part2)
    M_c = int(cand_idx.size)
    if M_c > 0:
        is_bin_full = _is_full_binary_contrast(X_arr, c_arr)
        is_bin_s, case_m_s, ctrl_m_s, strata_s, n_strata_s, n_both_s, log_c_unit2_s = (
            _extract_binary_strata_design(X_arr, c_arr)
        )
        is_stratified_multi = bool(is_bin_s and (n_both_s >= 2))
        is_adaptive_h = isinstance(c_huber, str) and c_huber.strip().lower() == "adaptive"
        c_num_h = 1.8 if is_adaptive_h else float(c_huber)
        # HC3 divides residuals by (1 - h)^2; track active-leverage factor for Tobit conversion
        lev_is_hc3 = ve_norm in ("moderated_hc2", "hc3")

        df_bm_arr = np.full(M_c, np.nan, dtype=np.float64)
        log_s2_hc2 = np.full(M_c, np.nan, dtype=np.float64)
        log_v_des = np.full(M_c, np.nan, dtype=np.float64)
        s2_meas_c = np.zeros(M_c, dtype=np.float64)
        use_arm = np.zeros(M_c, dtype=bool)
        w0_arr = np.zeros(M_c, dtype=np.float64)
        w1_arr = np.zeros(M_c, dtype=np.float64)
        df0_arr = np.ones(M_c, dtype=np.float64)
        df1_arr = np.ones(M_c, dtype=np.float64)
        rho01_arr = np.zeros(M_c, dtype=np.float64)
        log_s2_0_arr = np.full(M_c, -np.inf, dtype=np.float64)
        log_s2_1_arr = np.full(M_c, -np.inf, dtype=np.float64)
        mean_abund_c = np.full(M_c, np.nan, dtype=np.float64)
        ok_c = np.zeros(M_c, dtype=bool)

        pat_groups: dict[bytes, list[int]] = {}
        for pos, g in enumerate(cand_idx):
            key = obs[g].tobytes()
            pat_groups.setdefault(key, []).append(pos)

        for pos_list in pat_groups.values():
            g0 = int(cand_idx[pos_list[0]])
            obs_m = obs[g0]
            m = int(np.sum(obs_m))
            X_o = X_arr[obs_m]
            svd_info = _obs_svd_basis(X_o, c_u)
            if svd_info is None:
                continue
            Q, c_q_unit, rank, log_v_des_ols_u = svd_info
            cq_u_norm2 = float(np.dot(c_q_unit, c_q_unit))
            log_cq_scale2 = log_v_des_ols_u - math.log(cq_u_norm2)
            a_u = Q @ c_q_unit
            a_u_norm2 = float(np.dot(a_u, a_u))
            if not (math.isfinite(a_u_norm2) and a_u_norm2 > 0.0):
                continue
            a_dir = a_u / math.sqrt(a_u_norm2)
            a_dir_cent_norm2 = max(1.0 - (float(np.sum(a_dir)) ** 2) / float(m), 0.0)
            log_v_des_blk = log_v_des_ols_u + log_c_scale2

            pos_arr = np.asarray(pos_list, dtype=np.intp)
            g_arr = cand_idx[pos_arr]
            t2r_blk = tau2_raw[g_arr]
            t2m_blk = tau2_mod[g_arr]
            npu_blk = n_pep_used[g_arr]
            sm_blk = np.zeros(pos_arr.size, dtype=np.float64)

            has_cov_blk = clean_tau_mask[g_arr]
            if np.any(has_cov_blk):
                g_hc = g_arr[has_cov_blk]
                sf_hc = t2m_blk[has_cov_blk] / t2r_blk[has_cov_blk]
                if cov_is_full:
                    obs_idx = np.flatnonzero(obs_m)
                    C_sub = cov_meas_raw[g_hc][:, obs_idx, :][:, :, obs_idx]
                    quad = np.einsum("i,gij,j->g", a_dir, C_sub, a_dir)
                else:
                    diag_corr = (float(m) / float(max(m - 1, 1))) * a_dir_cent_norm2
                    quad = (cov_meas_raw[g_hc][:, obs_m] @ (a_dir * a_dir)) * diag_corr
                sm_blk[has_cov_blk] = np.maximum(sf_hc * quad, 0.0)

            one_p_blk = (~has_cov_blk) & (npu_blk == 1)
            if np.any(one_p_blk):
                sm_blk[one_p_blk] = np.maximum(t2m_blk[one_p_blk] * a_dir_cent_norm2, 0.0)

            fb_blk = (~has_cov_blk) & (npu_blk >= 2)
            if np.any(fb_blk):
                for loc_f in np.flatnonzero(fb_blk):
                    gf = int(g_arr[loc_f])
                    if gf in fallback_pinv:
                        _, L_pinv_g = fallback_pinv[gf]
                        quad_fb = float(a_dir @ (L_pinv_g @ a_dir))
                        sm_blk[loc_f] = max(float(t2m_blk[loc_f]) * quad_fb, 0.0)
                    else:
                        sm_blk[loc_f] = max(float(t2m_blk[loc_f]) * a_dir_cent_norm2, 0.0)

            s2_meas_c[pos_arr] = sm_blk
            s2_meas_equiv[g_arr] = sm_blk
            vm_blk = np.zeros(pos_arr.size, dtype=np.float64)
            pos_sm = sm_blk > 0.0
            if np.any(pos_sm):
                log_vm = np.log(sm_blk[pos_sm]) + log_v_des_blk + 2.0 * log_yg
                vm_blk[pos_sm] = np.where(
                    log_vm > 709.78,
                    np.inf,
                    np.where(log_vm < -745.0, 0.0, np.exp(np.clip(log_vm, -745.0, 709.0))),
                )
            v_meas_contrast[g_arr] = vm_blk
            if lev_is_hc3:
                h_blk = np.sum(Q * Q, axis=1)
                act_blk = np.abs(a_dir) > 1e-10
                if np.any(act_blk):
                    omh_w_sum += float(pos_arr.size) * float(np.mean(np.maximum(1.0 - h_blk[act_blk], 1e-12)))
                    omh_n_sum += float(pos_arr.size)

            ones_m = np.ones(m, dtype=np.float64)
            has_const_col = float(np.linalg.norm(ones_m - Q @ (Q.T @ ones_m))) <= 1e-10 * math.sqrt(float(m))
            is_huber_pat = math.isfinite(c_num_h) and ((not is_adaptive_h) or ((m - rank) > 6))
            Y_grp = Y[g_arr][:, obs_m]
            mean_abund_c[pos_arr] = np.mean(Y_grp, axis=1)
            if is_stratified_multi:
                st_o = strata_s[obs_m]
                Y_c = Y_grp.copy()
                for s_u in np.unique(st_o):
                    sm_u = st_o == s_u
                    Ys_u = Y_grp[:, sm_u]
                    med_u = np.median(Ys_u, axis=1)
                    Y_c[:, sm_u] = Ys_u - med_u[:, None]
            elif has_const_col:
                y_med = np.median(Y_grp, axis=1)
                Y_c = Y_grp - y_med[:, None]
            else:
                Y_c = Y_grp
            row_scale = np.max(np.abs(Y_c), axis=1)
            Y_n = np.divide(Y_c, row_scale[:, None], out=np.zeros_like(Y_c), where=row_scale[:, None] > 0.0)
            log_rscale2 = np.where(
                row_scale > 0.0, 2.0 * np.log(np.maximum(row_scale, np.finfo(float).tiny)), -np.inf
            )

            if not is_huber_pat:
                a_scale = float(np.max(np.abs(a_u)))
                if not (math.isfinite(a_scale) and a_scale > 0.0):
                    continue
                a_n = a_u / a_scale
                h = np.sum(Q * Q, axis=1)
                omh = np.maximum(1.0 - h, 1e-12)
                omh_p = omh * omh if ve_norm in ("moderated_hc2", "hc3") else omh
                active_m = np.abs(a_n) > 1e-10
                if np.any(active_m & (h >= 1.0 - 1e-10)):
                    continue
                M_mat = np.eye(m, dtype=np.float64) - (Q @ Q.T)
                M2 = M_mat * M_mat
                d_vec = np.where(active_m, (a_n * a_n) / omh_p, 0.0)
                tr_k = float(np.sum(d_vec * omh))
                tr_k2 = float(d_vec @ (M2 @ d_vec))
                v_des_n = float(np.sum(np.where(active_m, a_n * a_n, 0.0)))
                if tr_k <= 1e-24 or tr_k2 <= 1e-30 * tr_k * tr_k or v_des_n <= 1e-24:
                    continue
                df_bm_p = float(np.clip((tr_k * tr_k) / tr_k2, 1.0, float(m - rank)))

                pos_m = a_n > 1e-10
                neg_m = a_n < -1e-10
                zero_m = ~active_m
                arm_ok = False
                w0_p = w1_p = df0_p = df1_p = rho_p = 0.0
                if np.any(pos_m) and np.any(neg_m):
                    two_level_a = (
                        float(np.max(np.abs(a_n[pos_m] - a_n[pos_m][0]))) <= 1e-8
                        and float(np.max(np.abs(a_n[neg_m] - a_n[neg_m][0]))) <= 1e-8
                    )
                    zero_orth = (not np.any(zero_m)) or (
                        float(np.max(np.abs(M_mat[np.ix_(active_m, zero_m)]))) <= 1e-10
                    )
                    if (is_bin_full or two_level_a) and zero_orth:
                        d0_v = np.where(neg_m, d_vec, 0.0)
                        d1_v = np.where(pos_m, d_vec, 0.0)
                        tr0 = float(np.sum(d0_v * omh))
                        tr1 = float(np.sum(d1_v * omh))
                        tr0_2 = float(d0_v @ (M2 @ d0_v))
                        tr1_2 = float(d1_v @ (M2 @ d1_v))
                        if tr0 > 1e-24 and tr1 > 1e-24 and tr0_2 > 0.0 and tr1_2 > 0.0:
                            df0_c = (tr0 * tr0) / tr0_2
                            df1_c = (tr1 * tr1) / tr1_2
                            if df0_c >= 1.0 - 1e-6 and df1_c >= 1.0 - 1e-6:
                                tr01 = float(d0_v @ (M2 @ d1_v))
                                w0_p = tr0 / (tr0 + tr1)
                                w1_p = tr1 / (tr0 + tr1)
                                df0_p = max(df0_c, 1.0)
                                df1_p = max(df1_c, 1.0)
                                rho_p = float(np.clip(tr01 / math.sqrt(tr0_2 * tr1_2), 0.0, 1.0))
                                arm_ok = True

                # Pair 1-stage LMM GLS contrast lfc_lmm with its own LMM residuals (only on non-Huber patterns
                # so run-level Huber M-estimator SEs are never paired with an un-downweighted LMM numerator)
                R_n = Y_n @ M_mat.T
                rr_blk = run_resid[g_arr][:, obs_m]
                lmm_ok_blk = np.isfinite(lfc_lmm[g_arr]) & np.all(np.isfinite(rr_blk), axis=1)
                if np.any(lmm_ok_blk):
                    g_lmm = g_arr[lmm_ok_blk]
                    p2_lfc[g_lmm] = lfc_lmm[g_lmm]
                    rs_lmm = row_scale[lmm_ok_blk]
                    R_n[lmm_ok_blk] = np.divide(
                        rr_blk[lmm_ok_blk],
                        rs_lmm[:, None],
                        out=np.zeros_like(rr_blk[lmm_ok_blk]),
                        where=rs_lmm[:, None] > 0.0,
                    )
                z2_n = (R_n * R_n) * d_vec[None, :]
                s2_n = np.sum(z2_n, axis=1) / v_des_n
                nz_s2 = (row_scale > 0.0) & (s2_n > 1e-24)
                lv_blk = log_v_des_ols_u + log_c_scale2
                ls2_blk = np.where(nz_s2, log_rscale2 + np.log(np.maximum(s2_n, 1e-300)), np.nan)
                df_bm_arr[pos_arr] = df_bm_p
                log_v_des[pos_arr] = lv_blk
                log_s2_hc2[pos_arr] = ls2_blk
                ok_c[pos_arr] = True
                if np.any(lmm_ok_blk):
                    # Keep raw unmoderated SE/t/df/p strictly paired with lfc_lmm even if EB is disabled
                    g_lmm = g_arr[lmm_ok_blk]
                    ls2_l = ls2_blk[lmm_ok_blk]
                    se_l = np.where(
                        np.isfinite(ls2_l),
                        np.exp(np.clip(0.5 * (lv_blk + ls2_l), -745.0, 709.0)),
                        0.0,
                    )
                    p2_se[g_lmm] = se_l
                    p2_df[g_lmm] = df_bm_p
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        t_l = np.where(
                            p2_lfc[g_lmm] == 0.0,
                            0.0,
                            np.where(se_l > 0.0, p2_lfc[g_lmm] / se_l, np.copysign(np.inf, p2_lfc[g_lmm])),
                        )
                        p2_t[g_lmm] = t_l
                        p2_p[g_lmm] = np.asarray(f_sf(t_l * t_l, 1.0, df_bm_p), dtype=np.float64)
                if arm_ok:
                    use_arm[pos_arr] = True
                    w0_arr[pos_arr] = w0_p
                    w1_arr[pos_arr] = w1_p
                    df0_arr[pos_arr] = df0_p
                    df1_arr[pos_arr] = df1_p
                    rho01_arr[pos_arr] = rho_p
                    s2_0_n = np.sum(z2_n[:, neg_m], axis=1) / (w0_p * v_des_n)
                    s2_1_n = np.sum(z2_n[:, pos_m], axis=1) / (w1_p * v_des_n)
                    log_s2_0_arr[pos_arr] = np.where(
                        (row_scale > 0.0) & (s2_0_n > 1e-24),
                        log_rscale2 + np.log(np.maximum(s2_0_n, 1e-300)),
                        -np.inf,
                    )
                    log_s2_1_arr[pos_arr] = np.where(
                        (row_scale > 0.0) & (s2_1_n > 1e-24),
                        log_rscale2 + np.log(np.maximum(s2_1_n, 1e-300)),
                        -np.inf,
                    )
                continue

            # Huber branch (df_resid > 6 with finite c_huber)
            for loc_i, pos in enumerate(pos_list):
                g = int(cand_idx[pos])
                rs_g = float(row_scale[loc_i])
                sig_g = float(p2_sig[g])
                if not (math.isfinite(rs_g) and rs_g > 0.0 and math.isfinite(sig_g) and sig_g > 0.0):
                    continue
                y_n_loc = Y_n[loc_i]
                r_ols_loc = y_n_loc - (Q @ (Q.T @ y_n_loc))
                if float(np.dot(r_ols_loc, r_ols_loc)) <= 1e-24:
                    a_s0 = float(np.max(np.abs(a_u)))
                    if math.isfinite(a_s0) and a_s0 > 0.0:
                        a_n0 = a_u / a_s0
                        h0 = np.sum(Q * Q, axis=1)
                        omh0 = np.maximum(1.0 - h0, 1e-12)
                        act0 = np.abs(a_n0) > 1e-10
                        if not np.any(act0 & (h0 >= 1.0 - 1e-10)):
                            M0 = np.eye(m, dtype=np.float64) - (Q @ Q.T)
                            d0v = np.where(act0, (a_n0 * a_n0) / (omh0 * omh0), 0.0)
                            tk0 = float(np.sum(d0v * omh0))
                            tk02 = float(d0v @ ((M0 * M0) @ d0v))
                            if tk0 > 1e-24 and tk02 > 1e-30 * tk0 * tk0:
                                df_bm_arr[pos] = float(np.clip((tk0 * tk0) / tk02, 1.0, float(m - rank)))
                                log_v_des[pos] = log_v_des_ols_u + log_c_scale2
                                ok_c[pos] = True
                    continue
                r_n = (Y_grp[loc_i] - (X_o @ p2_beta[g])) / rs_g
                sig_n = sig_g / rs_g
                u_g = r_n / sig_n
                psi_u = np.clip(u_g, -c_num_h, c_num_h)
                w_jac = (np.abs(u_g) <= c_num_h).astype(np.float64)
                H_w = Q.T @ (w_jac[:, None] * Q)
                ev_w = np.linalg.eigvalsh(H_w)
                if ev_w[0] <= 1e-6 * max(float(ev_w[-1]), 1e-12) or ev_w[0] <= 1e-10:
                    w_jac = np.maximum(w_jac, 0.05)
                    H_w = Q.T @ (w_jac[:, None] * Q)
                try:
                    B_w = np.linalg.inv(H_w)
                except np.linalg.LinAlgError:
                    B_w = np.linalg.pinv(H_w)
                v_q = B_w @ c_q_unit
                v_des_u = float(np.dot(c_q_unit, v_q))
                if not (math.isfinite(v_des_u) and v_des_u > 0.0):
                    continue
                a_w = Q @ v_q
                a_scale = float(np.max(np.abs(a_w)))
                if not (math.isfinite(a_scale) and a_scale > 0.0):
                    continue
                a_n = a_w / a_scale
                QB = Q @ B_w
                h_w = w_jac * np.sum(QB * Q, axis=1)
                omh = np.maximum(1.0 - h_w, 1e-12)
                omh_p = omh * omh
                active_m = np.abs(a_n) > 1e-10
                if np.any(active_m & (h_w >= 1.0 - 1e-10)):
                    continue
                M_w = np.eye(m, dtype=np.float64) - (QB @ (Q.T * w_jac[None, :]))
                G_mat = M_w.T @ M_w
                G2 = G_mat * G_mat
                g_diag = np.maximum(np.diag(G_mat), 0.0)
                d_vec = np.where(active_m, (a_n * a_n) / omh_p, 0.0)
                tr_k = float(np.dot(d_vec, g_diag))
                tr_k2 = float(d_vec @ (G2 @ d_vec))
                if tr_k <= 1e-24 or tr_k2 <= 1e-30 * tr_k * tr_k:
                    continue
                df_bm_p = float(np.clip((tr_k * tr_k) / tr_k2, 1.0, float(m - rank)))
                e_eff_n = sig_n * psi_u
                z2_u = ((a_w * e_eff_n) ** 2) / omh_p
                s2_n = float(np.sum(z2_u)) / v_des_u
                df_bm_arr[pos] = df_bm_p
                log_v_des[pos] = math.log(v_des_u) + log_cq_scale2 + log_c_scale2
                log_s2_hc2[pos] = float(log_rscale2[loc_i]) + math.log(s2_n) if s2_n > 1e-24 else np.nan
                ok_c[pos] = True

                pos_m = a_n > 1e-10
                neg_m = a_n < -1e-10
                zero_m = ~active_m
                if np.any(pos_m) and np.any(neg_m):
                    two_level_a = (
                        float(np.max(np.abs(a_n[pos_m] - a_n[pos_m][0]))) <= 1e-8
                        and float(np.max(np.abs(a_n[neg_m] - a_n[neg_m][0]))) <= 1e-8
                    )
                    g_scale = max(float(np.max(g_diag)), 1.0)
                    zero_orth = (not np.any(zero_m)) or (
                        float(np.max(np.abs(G_mat[np.ix_(active_m, zero_m)]))) <= 1e-10 * g_scale
                    )
                    if (is_bin_full or two_level_a) and zero_orth:
                        d0_v = np.where(neg_m, d_vec, 0.0)
                        d1_v = np.where(pos_m, d_vec, 0.0)
                        tr0 = float(np.dot(d0_v, g_diag))
                        tr1 = float(np.dot(d1_v, g_diag))
                        tr0_2 = float(d0_v @ (G2 @ d0_v))
                        tr1_2 = float(d1_v @ (G2 @ d1_v))
                        if tr0 > 1e-24 and tr1 > 1e-24 and tr0_2 > 0.0 and tr1_2 > 0.0:
                            df0_c = (tr0 * tr0) / tr0_2
                            df1_c = (tr1 * tr1) / tr1_2
                            if df0_c >= 1.0 - 1e-6 and df1_c >= 1.0 - 1e-6:
                                tr01 = float(d0_v @ (G2 @ d1_v))
                                w0_p = tr0 / (tr0 + tr1)
                                w1_p = tr1 / (tr0 + tr1)
                                use_arm[pos] = True
                                w0_arr[pos] = w0_p
                                w1_arr[pos] = w1_p
                                df0_arr[pos] = max(df0_c, 1.0)
                                df1_arr[pos] = max(df1_c, 1.0)
                                rho01_arr[pos] = float(np.clip(tr01 / math.sqrt(tr0_2 * tr1_2), 0.0, 1.0))
                                s2_0_n = float(np.sum(z2_u[neg_m])) / (w0_p * v_des_u)
                                s2_1_n = float(np.sum(z2_u[pos_m])) / (w1_p * v_des_u)
                                log_s2_0_arr[pos] = (
                                    float(log_rscale2[loc_i]) + math.log(s2_0_n) if s2_0_n > 1e-24 else -np.inf
                                )
                                log_s2_1_arr[pos] = (
                                    float(log_rscale2[loc_i]) + math.log(s2_1_n) if s2_1_n > 1e-24 else -np.inf
                                )

        # Hierarchical 2D (A_g, log K_g^eff) Smyth EB surface
        fit_ok = ok_c & np.isfinite(log_s2_hc2) & np.isfinite(df_bm_arr) & (df_bm_arr > 0.0)
        n_eb = int(np.sum(fit_ok))
        do_eb = (
            n_eb >= 10
            and (math.isfinite(eb_small_n_threshold) or math.isinf(eb_small_n_threshold))
            and eb_small_n_threshold > 0.0
            and float(np.median(df_bm_arr[fit_ok])) < eb_small_n_threshold
        )

        d0_global = 0.0
        d0_all = np.zeros(M_c, dtype=np.float64)
        d0_vec_hc = np.zeros(M_c, dtype=np.float64)
        log_s0_all = np.zeros(M_c, dtype=np.float64)
        if do_eb:
            df_eb = df_bm_arr[fit_ok]
            ls2_eb = log_s2_hc2[fit_ok]
            sm_eb = s2_meas_c[fit_ok]
            s2_bio_prior, eps_b = _solve_bio_variance_prior(ls2_eb, df_eb, sm_eb)
            eps_bio_prior = float(eps_b)
            log_vc_eb = np.log(np.maximum(s2_bio_prior + sm_eb, eps_b))
            log_vc_all = np.log(np.maximum(s2_bio_prior + s2_meas_c, eps_b))

            k_cand = k_eff[cand_idx] if use_k_eb else None
            log_s0_all, d0_all, d0_global, eb_surf_meta = _fit_2d_ak_eb_surface(
                ls2_eb,
                df_eb,
                mean_abund_c[fit_ok],
                mean_abund_c,
                k_cand[fit_ok] if k_cand is not None else None,
                k_cand,
                log_base_fit=log_vc_eb,
                log_base_all=log_vc_all,
                eb_trend=bool(eb_trend),
                eb_robust=bool(eb_robust),
                d0_cap=50.0,
                d0_combine="min",
                d0_k_cap=12.0,
                cap_d0_at_global=True,
                smyth_mean_adjust=(1.0 if use_k_eb else 0.0),
            )
            d0_prior_full[cand_idx] = d0_all
            log_s0_prior_full[cand_idx] = log_s0_all
            if ve_norm != "moderated_hc2":
                if eb_robust:
                    r_hc = np.exp(np.clip(ls2_eb - log_s0_all[fit_ok], -700.0, 700.0))
                    d0_vec_hc[fit_ok] = d0_all[fit_ok] * _phipson_arm_attenuation(r_hc, df_eb, d0_all[fit_ok])
                else:
                    d0_vec_hc[fit_ok] = d0_all[fit_ok]

        # Stratified multi-block interaction variance component
        if ve_norm == "moderated_hc2" and is_stratified_multi and do_eb:
            log_v_int_all, df_int_eff_all, is_out_dom_all, log_v_w_eb_all, df_w_eb_all = (
                _estimate_stratified_interaction_var(
                    Y,
                    obs,
                    cand_idx,
                    case_m_s,
                    ctrl_m_s,
                    strata_s,
                    n_strata_s,
                    log_c_unit2_s,
                    log_s0_all,
                    d0_global,
                    do_eb,
                )
            )
        else:
            log_v_int_all = np.full(M_c, -np.inf, dtype=np.float64)
            df_int_eff_all = np.ones(M_c, dtype=np.float64)
            is_out_dom_all = np.zeros(M_c, dtype=bool)
            log_v_w_eb_all = np.full(M_c, -np.inf, dtype=np.float64)
            df_w_eb_all = np.ones(M_c, dtype=np.float64)

        if ve_norm == "moderated_hc2":
            ok_pos = np.flatnonzero(ok_c)
            arm_pos = ok_pos[use_arm[ok_pos]]
            gen_pos = ok_pos[~use_arm[ok_pos]]

            def _fin_pos_lmm(pos_idx: np.ndarray, log_se_new: np.ndarray, df_new: np.ndarray) -> None:
                if pos_idx.size == 0:
                    return
                g_idx = cand_idx[pos_idx]
                lfc_orig = p2_lfc[g_idx]
                se_mod = p2_se_mod[g_idx]
                log_se_floor = np.where(
                    np.isfinite(se_mod) & (se_mod > 0.0),
                    np.log(np.maximum(se_mod, np.finfo(float).tiny)) + 0.5 * math.log(1e-6),
                    -745.0,
                )
                sm_pos = s2_meas_c[pos_idx]
                lv_pos = log_v_des[pos_idx]
                log_se_meas_floor = np.where(
                    np.isfinite(sm_pos) & (sm_pos > 0.0) & np.isfinite(lv_pos),
                    0.5 * (np.log(np.maximum(sm_pos, np.finfo(float).tiny)) + lv_pos),
                    -np.inf,
                )
                log_se_use = np.maximum(np.maximum(log_se_new, log_se_floor), log_se_meas_floor)
                df_post = np.where(np.isfinite(df_new), np.maximum(df_new, 1.0), df_bm_arr[pos_idx])

                lvi_pos = log_v_int_all[pos_idx]
                has_vi = np.isfinite(lvi_pos)
                if np.any(has_vi):
                    log_se_use = log_se_use.copy()
                    df_post = df_post.copy()
                    out_pos = has_vi & is_out_dom_all[pos_idx]
                    glob_pos = has_vi & (~out_pos)
                    if np.any(glob_pos):
                        log_vb = 2.0 * log_se_use[glob_pos]
                        log_vi = lvi_pos[glob_pos]
                        log_vt = np.logaddexp(log_vb, log_vi)
                        pb = np.exp(np.clip(log_vb - log_vt, -700.0, 0.0))
                        pi = np.exp(np.clip(log_vi - log_vt, -700.0, 0.0))
                        den_ws = (pb * pb) / np.maximum(df_post[glob_pos], 1.0) + (pi * pi) / np.maximum(
                            df_int_eff_all[pos_idx[glob_pos]], 1.0
                        )
                        log_se_use[glob_pos] = 0.5 * log_vt
                        df_post[glob_pos] = np.maximum(1.0 / np.maximum(den_ws, 1e-300), 1.0)
                    if np.any(out_pos):
                        idx_o = pos_idx[out_pos]
                        log_vb_o = 2.0 * log_se_use[out_pos]
                        log_vw_o = log_v_w_eb_all[idx_o]
                        df_w_o = df_w_eb_all[idx_o]
                        log_vi_o = lvi_pos[out_pos]
                        df_i_o = df_int_eff_all[idx_o]
                        has_vw = np.isfinite(log_vw_o)
                        log_vre = np.where(has_vw, np.logaddexp(log_vw_o, log_vi_o), log_vi_o)
                        pw_o = np.where(
                            has_vw,
                            np.exp(np.clip(np.where(has_vw, log_vw_o - log_vre, -700.0), -700.0, 0.0)),
                            0.0,
                        )
                        pi_o = np.exp(np.clip(log_vi_o - log_vre, -700.0, 0.0))
                        den_re = (pw_o * pw_o) / np.maximum(df_w_o, 1.0) + (pi_o * pi_o) / np.maximum(df_i_o, 1.0)
                        df_re = np.maximum(1.0 / np.maximum(den_re, 1e-300), 1.0)
                        use_re = log_vre > log_vb_o
                        log_se_use[out_pos] = np.where(use_re, 0.5 * log_vre, log_se_use[out_pos])
                        df_post[out_pos] = np.where(use_re, df_re, df_post[out_pos])

                se_post = np.exp(np.clip(log_se_use, -745.0, 709.0))
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    abs_l = np.abs(lfc_orig)
                    t_mag = np.where(
                        abs_l > 0.0,
                        np.exp(np.clip(np.log(np.maximum(abs_l, np.finfo(float).tiny)) - log_se_use, -745.0, 709.0)),
                        0.0,
                    )
                    t_post = np.where(lfc_orig == 0.0, 0.0, np.copysign(t_mag, lfc_orig))
                p2_se[g_idx] = se_post
                p2_t[g_idx] = t_post
                p2_df[g_idx] = df_post
                p2_p[g_idx] = np.asarray(f_sf(t_post * t_post, 1.0, df_post), dtype=np.float64)

            if arm_pos.size > 0:
                w0 = w0_arr[arm_pos]
                w1 = w1_arr[arm_pos]
                log_w0 = np.log(w0)
                log_w1 = np.log(w1)
                df0 = df0_arr[arm_pos]
                df1 = df1_arr[arm_pos]
                rho = rho01_arr[arm_pos]
                ls2_0 = log_s2_0_arr[arm_pos]
                ls2_1 = log_s2_1_arr[arm_pos]
                lv_des = log_v_des[arm_pos]
                d0_arm = d0_all[arm_pos]

                if np.any(d0_arm > 0.0):
                    ls0 = log_s0_all[arm_pos]
                    dl0 = np.where(np.isfinite(ls2_0), ls2_0 - ls0, -np.inf)
                    dl1 = np.where(np.isfinite(ls2_1), ls2_1 - ls0, -np.inf)
                    r0 = np.where(np.isfinite(dl0), np.exp(np.clip(dl0, -700.0, 700.0)), 0.0)
                    r1 = np.where(np.isfinite(dl1), np.exp(np.clip(dl1, -700.0, 700.0)), 0.0)
                    ap0 = _phipson_arm_attenuation(r0, df0, d0_arm)
                    ap1 = _phipson_arm_attenuation(r1, df1, d0_arm)
                    uncoupled = rho < (1.0 - 1e-6)
                    st1 = np.maximum((df1 * r1 + d0_arm) / np.maximum(df1 + d0_arm, 1e-300), 1e-300)
                    st0 = np.maximum((df0 * r0 + d0_arm) / np.maximum(df0 + d0_arm, 1e-300), 1e-300)
                    p_h0 = np.where(
                        uncoupled & (r0 > 0.0) & (d0_arm > 0.0),
                        np.asarray(f_sf(r0 / st1, df0, np.maximum(df1 + d0_arm, 1e-6)), dtype=np.float64),
                        1.0,
                    )
                    p_h1 = np.where(
                        uncoupled & (r1 > 0.0) & (d0_arm > 0.0),
                        np.asarray(f_sf(r1 / st0, df1, np.maximum(df0 + d0_arm, 1e-6)), dtype=np.float64),
                        1.0,
                    )
                    a0 = np.minimum(ap0, _phipson_tail_ratio(p_h0))
                    a1 = np.minimum(ap1, _phipson_tail_ratio(p_h1))
                    d00 = w0 * d0_arm * a0
                    d01 = w1 * d0_arm * a1
                    rt0 = (df0 * r0 + d00) / np.maximum(df0 + d00, 1e-300)
                    rt1 = (df1 * r1 + d01) / np.maximum(df1 + d01, 1e-300)
                    if eb_mode == "upward_safe":
                        rt0 = np.maximum(r0, rt0)
                        rt1 = np.maximum(r1, rt1)
                        df0_p = np.where(
                            r0 <= 1.0, df0 + d00, df0 + d00 * np.minimum(1.0, 1.0 / np.maximum(r0, 1e-30))
                        )
                        df1_p = np.where(
                            r1 <= 1.0, df1 + d01, df1 + d01 * np.minimum(1.0, 1.0 / np.maximum(r1, 1e-30))
                        )
                    else:
                        df0_p = df0 + d00
                        df1_p = df1 + d01
                    log_rt0 = np.where(dl0 > 300.0, dl0, np.log(np.maximum(rt0, 1e-300)))
                    log_rt1 = np.where(dl1 > 300.0, dl1, np.log(np.maximum(rt1, 1e-300)))
                    log_v0 = log_w0 + log_rt0
                    log_v1 = log_w1 + log_rt1
                    m_v = np.maximum(log_v0, log_v1)
                    u0 = np.where(np.isfinite(log_v0), np.exp(np.clip(log_v0 - m_v, -700.0, 0.0)), 0.0)
                    u1 = np.where(np.isfinite(log_v1), np.exp(np.clip(log_v1 - m_v, -700.0, 0.0)), 0.0)
                    u_sum = u0 + u1
                    p0 = np.divide(u0, u_sum, out=np.full_like(u0, 0.5), where=u_sum > 0.0)
                    p1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
                    log_se_arm = 0.5 * (lv_des + ls0 + m_v + np.log(np.maximum(u_sum, 1e-300)))
                else:
                    df0_p = df0
                    df1_p = df1
                    log_v0 = log_w0 + ls2_0
                    log_v1 = log_w1 + ls2_1
                    both_zero = (~np.isfinite(log_v0)) & (~np.isfinite(log_v1))
                    m_v = np.where(both_zero, -np.inf, np.maximum(log_v0, log_v1))
                    m_v_safe = np.where(both_zero, 0.0, m_v)
                    d_v0 = np.where(np.isfinite(log_v0), log_v0 - m_v_safe, -700.0)
                    d_v1 = np.where(np.isfinite(log_v1), log_v1 - m_v_safe, -700.0)
                    u0 = np.where(np.isfinite(log_v0), np.exp(np.clip(d_v0, -700.0, 0.0)), 0.0)
                    u1 = np.where(np.isfinite(log_v1), np.exp(np.clip(d_v1, -700.0, 0.0)), 0.0)
                    u_sum = u0 + u1
                    p0 = np.divide(u0, u_sum, out=np.full_like(u0, 0.5), where=u_sum > 0.0)
                    p1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
                    log_se_arm = np.where(
                        both_zero, -745.0, 0.5 * (lv_des + m_v + np.log(np.maximum(u_sum, 1e-300)))
                    )

                cross_term = (
                    2.0
                    * rho
                    * (p0 / np.sqrt(df0_p))
                    * (p1 / np.sqrt(df1_p))
                    * np.sqrt(df0 / df0_p)
                    * np.sqrt(df1 / df1_p)
                )
                den = (p0 * p0) / df0_p + (p1 * p1) / df1_p + cross_term
                df_arm = np.where(
                    (u_sum > 0.0) & (den > 0.0),
                    1.0 / np.maximum(den, 1e-300),
                    df_bm_arr[arm_pos],
                )
                _fin_pos_lmm(arm_pos, log_se_arm, df_arm)

            if gen_pos.size > 0:
                df_g = df_bm_arr[gen_pos]
                ls2_g = log_s2_hc2[gen_pos]
                lv_des = log_v_des[gen_pos]
                d0_gen = d0_all[gen_pos]
                if np.any(d0_gen > 0.0):
                    ls0 = log_s0_all[gen_pos]
                    dlg = np.where(np.isfinite(ls2_g), ls2_g - ls0, -np.inf)
                    r_g = np.where(np.isfinite(dlg), np.exp(np.clip(dlg, -700.0, 700.0)), 0.0)
                    a_g = _phipson_arm_attenuation(r_g, df_g, d0_gen)
                    d0_g = d0_gen * a_g
                    rt_raw = (df_g * r_g + d0_g) / np.maximum(df_g + d0_g, 1e-300)
                    rt_g = np.maximum(r_g, rt_raw)
                    df_gen = np.where(
                        r_g <= 1.0,
                        df_g + d0_g,
                        df_g + d0_g * np.minimum(1.0, 1.0 / np.maximum(r_g, 1e-30)),
                    )
                    log_rt_g = np.where(dlg > 300.0, dlg, np.log(np.maximum(rt_g, 1e-300)))
                    log_se_gen = 0.5 * (lv_des + ls0 + log_rt_g)
                else:
                    df_gen = df_g
                    log_se_gen = np.where(np.isfinite(ls2_g), 0.5 * (lv_des + ls2_g), -745.0)
                _fin_pos_lmm(gen_pos, log_se_gen, df_gen)
        elif do_eb:
            eb_pos = np.flatnonzero(fit_ok)
            g_eb = cand_idx[eb_pos]
            d_eb = df_bm_arr[eb_pos]
            d0_v = d0_vec_hc[eb_pos]
            log_prior_ratio = log_s0_all[eb_pos] - log_s2_hc2[eb_pos]
            log_ratio = np.zeros(eb_pos.size, dtype=np.float64)
            d0_pos = d0_v > 0.0
            if np.any(d0_pos):
                dp = d_eb[d0_pos]
                d0p = d0_v[d0_pos]
                lpr = log_prior_ratio[d0_pos]
                log_ratio[d0_pos] = np.logaddexp(np.log(dp), np.log(d0p) + lpr) - np.log(dp + d0p)
            if eb_mode == "two_sided":
                delta_lv = log_ratio
                df_add = d0_v
            else:
                delta_lv = np.maximum(0.0, log_ratio)
                df_add = np.where(
                    log_prior_ratio >= 0.0,
                    d0_v,
                    np.minimum(d0_v, d_eb * np.exp(np.minimum(0.0, log_ratio))),
                )
            half_d = 0.5 * delta_lv
            se_ok = p2_se[g_eb]
            t_ok = p2_t[g_eb]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                log_se_post = np.where(
                    se_ok > 0.0, np.log(np.maximum(se_ok, np.finfo(float).tiny)) + half_d, -np.inf
                )
                se_post = np.exp(np.clip(log_se_post, -745.0, 709.0))
                t_post = np.where(
                    t_ok == 0.0,
                    0.0,
                    np.where(np.isfinite(t_ok), t_ok * np.exp(np.clip(-half_d, -700.0, 700.0)), t_ok),
                )
            df_post = d_eb + df_add
            p2_se[g_eb] = se_post
            p2_t[g_eb] = t_post
            p2_df[g_eb] = df_post
            p2_p[g_eb] = np.asarray(f_sf(t_post * t_post, 1.0, df_post), dtype=np.float64)

    # Assemble Part-2 outputs
    lfc_out = np.full(G, np.nan, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    t_out = np.full(G, np.nan, dtype=np.float64)
    df_out = np.full(G, np.nan, dtype=np.float64)
    p_out = np.full(G, np.nan, dtype=np.float64)
    is_tobit_rescued = np.zeros(G, dtype=bool)

    lfc_out[valid_part2] = p2_lfc[valid_part2]
    se_out[valid_part2] = p2_se[valid_part2]
    t_out[valid_part2] = p2_t[valid_part2]
    df_out[valid_part2] = p2_df[valid_part2]
    p_out[valid_part2] = np.clip(p2_p[valid_part2], 0.0, 1.0)

    # Sample-specific LOD (mapped through the exact same normalization as Y_prec_fit)
    if lod_arr is not None:
        if norm_mode == "monotone_mode_drift" and drift_details is not None:
            lod_per_sample = _apply_drift_map_to_matrix(lod_arr[None, :], drift_details)[0]
        elif norm_mode == "mode":
            lod_per_sample = lod_arr - mode_shifts
        else:
            lod_per_sample = lod_arr.copy()
    elif np.any(obs):
        global_lod = float(np.quantile(Y[obs], lod_q))
        lod_per_sample = np.full(N, global_lod, dtype=np.float64)
        for j in range(N):
            col_vals = Y[obs[:, j], j]
            if col_vals.size >= 5:
                lod_per_sample[j] = float(np.quantile(col_vals, lod_q))
    else:
        lod_per_sample = np.full(N, np.nan, dtype=np.float64)

    # Empirical p_mcar estimation from top 25% most abundant proteins
    if p_mcar_auto:
        has_obs = n_obs_row > 0
        if np.any(has_obs):
            ab_obs = mean_abund[has_obs]
            fin_ab = np.isfinite(ab_obs)
            if np.any(fin_ab):
                q75 = float(np.quantile(ab_obs[fin_ab], 0.75))
                top25 = has_obs & np.isfinite(mean_abund) & (mean_abund >= q75)
                emp_miss = 1.0 - float(np.mean(obs[top25]))
                p_mcar_est = float(np.clip(emp_miss, 1e-4, 0.50))
            else:
                p_mcar_est = 1e-2
        else:
            p_mcar_est = 1e-2
    else:
        p_mcar_est = p_mcar_fixed

    # Stage 5: MNAR Rescue (v2 Tobit EM or v3 Joint GH-16 MNAR Composite Quasi-Likelihood)
    is_bin, case_mask, ctrl_mask, strata, n_strata, contrast_unit = _extract_binary_strata(
        Q_full, Q_null, w_dual_u, c_q_u, c_scale
    )
    gh_pi0_s: np.ndarray | None = None
    gh_alpha_s: np.ndarray | None = None
    gh_beta_s: np.ndarray | None = None
    null_scores_gn_lmm: np.ndarray | None = np.zeros((G, N), dtype=np.float64) if return_evidence else None

    if mnar_mode == "gh_mnar" and G > 0 and N >= 2:
        gh_pi0_s, gh_alpha_s, gh_beta_s, p_mcar_est = _fit_run_detection_curves(
            Y, link=gh_link_mode, p_mcar=("auto" if p_mcar_auto else p_mcar_fixed)
        )
        wd_n = float(np.linalg.norm(w_dual_u))
        c_unit_eff = float(contrast_unit) if (is_bin and abs(float(contrast_unit)) > 0.0) else float(c_scale)
        v_c = (w_dual_u / wd_n) * (c_unit_eff / (c_scale * wd_n))
        gh_backend = "auto" if bool(use_native) else "python"

        # Background 2D (A_g, log K_g^eff) prior variance & df from valid_part2 proteins
        s2_low = 0.25
        s2_bio_low = float(s2_bio_prior)
        df_prior = 3.0
        has_bg_var = False
        if int(np.sum(valid_part2)) >= 8:
            sig_p2 = p2_sig[valid_part2]
            fin_sig = np.isfinite(sig_p2) & (sig_p2 > 0.0)
            if int(np.sum(fin_sig)) >= 8:
                idx_p2 = np.flatnonzero(valid_part2)[fin_sig]
                s2_p2 = np.maximum(sig_p2[fin_sig] ** 2, 1e-6)
                ab_p2 = mean_abund[idx_p2]
                fin_ab_p2 = np.isfinite(ab_p2)
                if np.any(fin_ab_p2):
                    q25 = float(np.quantile(ab_p2[fin_ab_p2], 0.25))
                    low_m = fin_ab_p2 & (ab_p2 <= q25)
                    med_low = float(np.median(s2_p2[low_m])) if np.any(low_m) else float(np.median(s2_p2))
                    s2_bio_exc = np.maximum(
                        s2_p2 - np.where(np.isfinite(s2_meas_equiv[idx_p2]), s2_meas_equiv[idx_p2], 0.0), 0.0
                    )
                    bio_low_emp = float(np.median(s2_bio_exc[low_m])) if np.any(low_m) else float(np.median(s2_bio_exc))
                else:
                    med_low = float(np.median(s2_p2))
                    bio_low_emp = float(s2_bio_prior)
                s2_low = max(med_low, float(np.median(s2_p2)))
                s2_bio_low = max(float(s2_bio_prior), bio_low_emp, 0.0)
                has_bg_var = True
                df_p2_eb = np.maximum(
                    np.asarray(base_res["n_obs"], dtype=np.float64)[idx_p2] - float(Q_full.shape[1]), 1.0
                )
                d0_est, _, _ = _smyth_eb_robust_fast(
                    s2_p2 / max(s2_low, 1e-12), df_p2_eb, robust=True, d0_cap=12.0, compute_per_gene_d0=False
                )
                df_prior = float(np.clip(d0_est, 3.0, 12.0))
        if (not has_bg_var) or (not math.isfinite(s2_low)):
            s2_low = 0.25
            s2_bio_low = 0.25
        else:
            s2_low = max(s2_low, 1e-4)
            s2_bio_low = max(s2_bio_low, 0.0)

        has_tau_prior = bool(np.any(clean_tau_mask))
        tobit_hc_conv = (
            1.0
            if ve_norm == "hc2"
            else ((omh_w_sum / omh_n_sum) if omh_n_sum > 0.0 else (2.0 / 3.0))
        )
        is_adaptive_h = isinstance(c_huber, str) and c_huber.strip().lower() == "adaptive"
        c_h_num = 1.8 if is_adaptive_h else float(c_huber)

        candidates_gh = np.flatnonzero((~valid_part2) & (n_obs_row >= 2))
        cand_list_g: list[int] = []
        cand_sig: list[float] = []
        cand_dfp: list[float] = []
        cand_ch: list[float] = []
        cand_has_disc = False
        cand_disc_rows: list[np.ndarray | None] = []

        for g in candidates_gh:
            g_i = int(g)
            obs_g = obs[g_i]
            disc_g = disconn_runs_map.get(g_i, None)
            if is_bin:
                n0 = int(np.sum(obs_g & ctrl_mask))
                n1 = int(np.sum(obs_g & case_mask))
                if min(n0, n1) == 0 and max(n0, n1) < 2:
                    continue
                rss_obs = 0.0
                df_obs = 0
                for s_i in range(n_strata):
                    sm_eff = (strata == s_i) if disc_g is None else ((strata == s_i) & (~disc_g))
                    for am in (ctrl_mask, case_mask):
                        yv = Y[g_i, obs_g & sm_eff & am]
                        if yv.size >= 2:
                            rss_obs += float(np.sum((yv - float(np.mean(yv))) ** 2))
                            df_obs += int(yv.size) - 1
            else:
                Xg = X_arr[obs_g]
                yg = Y[g_i, obs_g]
                u_x, s_x, _ = np.linalg.svd(Xg, full_matrices=False)
                rk = int(np.sum(s_x > 1e-10 * float(s_x[0]))) if s_x.size > 0 else 0
                df_obs = max(int(np.sum(obs_g)) - rk, 0)
                if df_obs >= 1:
                    qx = u_x[:, :rk]
                    res = yg - qx @ (qx.T @ yg)
                    rss_obs = float(np.dot(res, res))
                else:
                    rss_obs = 0.0

            c_m_g = float(c_bar_meas[g_i])
            if has_tau_prior and math.isfinite(c_m_g):
                s2_prior_g = max(s2_bio_low + max(c_m_g, 0.0), 1e-4)
            else:
                s2_prior_g = s2_low
            df_prior_g = df_prior
            if use_k_eb and eb_surf_meta is not None and eb_surf_meta["has_k_var"]:
                ab_q = np.array(
                    [float(mean_abund[g_i]) if math.isfinite(mean_abund[g_i]) else float(eb_surf_meta["ab_med"])],
                    dtype=np.float64,
                )
                k_q = np.array([float(k_eff[g_i]) if math.isfinite(k_eff[g_i]) else 1.0], dtype=np.float64)
                lb_q = np.array(
                    [math.log(max(s2_bio_prior + (max(c_m_g, 0.0) if math.isfinite(c_m_g) else 0.0), eps_bio_prior))],
                    dtype=np.float64,
                )
                ls0_q, d0_q = _eval_2d_ak_eb_surface(ab_q, k_q, eb_surf_meta, log_base_q=lb_q)
                if math.isfinite(float(ls0_q[0])):
                    conv_lmm = tobit_hc_conv if ve_norm == "hc3" else 1.0
                    s2_prior_g = max(s2_prior_g, math.exp(min(float(ls0_q[0]), 700.0)) * conv_lmm)
                if math.isfinite(float(d0_q[0])) and float(d0_q[0]) > 0.0:
                    df_prior_g = float(np.clip(float(d0_q[0]), 2.0, df_prior))

            if df_obs >= 1:
                r_g = (rss_obs / float(df_obs)) / max(s2_prior_g, 1e-12)
                a_p = float(_phipson_arm_attenuation(np.array([r_g]), np.array([float(df_obs)]), np.array([df_prior_g]))[0])
                d0_eff = 0.0 if (a_p < 1e-4 and r_g > 1.0) else (df_prior_g * a_p)
            else:
                d0_eff = df_prior_g

            s2_post = lvi * ((rss_obs + d0_eff * s2_prior_g) / max(float(df_obs) + d0_eff, 1e-6))
            sig_g = math.sqrt(max(s2_post, 1e-8))
            df_post = max(float(df_obs) + d0_eff, 1.0)
            c_h_eff = math.inf if (is_adaptive_h and df_obs <= 6) else c_h_num

            cand_list_g.append(g_i)
            cand_sig.append(sig_g)
            cand_dfp.append(df_post)
            cand_ch.append(c_h_eff)
            cand_disc_rows.append(disc_g)
            if disc_g is not None:
                cand_has_disc = True

        n_cgh = len(cand_list_g)
        if n_cgh > 0:
            cand_idx_arr = np.asarray(cand_list_g, dtype=np.int64)
            cand_sig_arr = np.asarray(cand_sig, dtype=np.float64)
            cand_dfp_arr = np.asarray(cand_dfp, dtype=np.float64)
            cand_ch_arr = np.asarray(cand_ch, dtype=np.float64)
            use_nat_gh = bool(use_native) and has_exact_symbol("quickmaffs_gh_mnar_newton_f64")
            if use_nat_gh:
                disc_mat = None
                if cand_has_disc:
                    disc_mat = np.zeros((n_cgh, N), dtype=np.uint8)
                    for ci_r, dr in enumerate(cand_disc_rows):
                        if dr is not None:
                            disc_mat[ci_r] = dr.astype(np.uint8)
                bat_res = gh_mnar_newton_batch(
                    Y[cand_idx_arr],
                    cand_sig_arr,
                    Q_null,
                    v_c,
                    gh_alpha_s,
                    gh_beta_s,
                    gh_pi0_s,
                    disconnected_mask=disc_mat,
                    c_huber_eff=cand_ch_arr,
                    tau_beta=tb_f,
                    link=gh_link_mode,
                    null_only=False,
                    max_iter=max_iter_i,
                    tol=tol_f,
                    n_threads=int(n_threads),
                    backend="native",
                )
                ok_b = bat_res["ok"]
                if np.any(ok_b):
                    sel_ok = np.flatnonzero(ok_b)
                    g_ok = cand_idx_arr[sel_ok]
                    d_ok = bat_res["delta_hat"][sel_ok]
                    f_ok = bat_res["f_lrt"][sel_ok]
                    df_ok = cand_dfp_arr[sel_ok]
                    sig_ok = cand_sig_arr[sel_ok]
                    p_ok = np.asarray(f_sf(f_ok, 1.0, df_ok), dtype=np.float64)
                    p_ok = np.where(np.isfinite(p_ok), np.clip(p_ok, 0.0, 1.0), 1.0)
                    lfc_ok = np.where(np.isfinite(d_ok), d_ok * c_unit_eff, 0.0)
                    pos_fl = (f_ok > 0.0) & (np.abs(lfc_ok) > 0.0)
                    se_ok = np.where(
                        pos_fl,
                        np.abs(lfc_ok) / np.sqrt(np.maximum(f_ok, 1e-300)),
                        abs(c_unit_eff) * sig_ok * np.sqrt(2.0 / np.maximum(n_obs_row[g_ok].astype(np.float64), 1.0)),
                    )
                    t_ok = np.where(pos_fl, np.copysign(np.sqrt(np.maximum(f_ok, 0.0)), lfc_ok), 0.0)
                    is_tobit_rescued[g_ok] = True
                    lfc_out[g_ok] = lfc_ok
                    se_out[g_ok] = se_ok
                    t_out[g_ok] = t_ok
                    df_out[g_ok] = df_ok
                    p_out[g_ok] = p_ok
                    if null_scores_gn_lmm is not None:
                        null_scores_gn_lmm[g_ok] = bat_res["null_scores"][sel_ok]
            else:
                for ci_r in range(n_cgh):
                    g_i = cand_list_g[ci_r]
                    sig_g = cand_sig[ci_r]
                    df_post = cand_dfp[ci_r]
                    c_h_eff = cand_ch[ci_r]
                    disc_g = cand_disc_rows[ci_r]
                    d_hat, f_val, _, _, gm_null, ok_fit = _fit_gh_mnar_protein_row(
                        Y[g_i],
                        Q_null,
                        v_c,
                        np.full(N, sig_g, dtype=np.float64),
                        gh_alpha_s,
                        gh_beta_s,
                        gh_pi0_s,
                        disconnected_mask=disc_g,
                        c_huber_eff=c_h_eff,
                        tau_beta=tb_f,
                        link=gh_link_mode,
                        max_iter=max_iter_i,
                        tol=tol_f,
                        backend=gh_backend,
                    )
                    if not ok_fit:
                        continue
                    p_g = float(f_sf(f_val, 1.0, df_post))
                    if not math.isfinite(p_g):
                        p_g = 1.0
                    p_g = min(1.0, max(0.0, p_g))
                    lfc_g = float(d_hat * c_unit_eff) if math.isfinite(d_hat) else 0.0
                    if f_val > 0.0 and abs(lfc_g) > 0.0:
                        se_g = abs(lfc_g) / math.sqrt(f_val)
                        t_g = math.copysign(math.sqrt(f_val), lfc_g)
                    else:
                        se_g = abs(c_unit_eff) * sig_g * math.sqrt(2.0 / max(float(n_obs_row[g_i]), 1.0))
                        t_g = 0.0
                    is_tobit_rescued[g_i] = True
                    lfc_out[g_i] = lfc_g
                    se_out[g_i] = se_g
                    t_out[g_i] = t_g
                    df_out[g_i] = df_post
                    p_out[g_i] = p_g
                    if null_scores_gn_lmm is not None:
                        null_scores_gn_lmm[g_i] = gm_null

    elif is_bin and G > 0 and np.all(np.isfinite(lod_per_sample)):
        s2_low = 0.25
        s2_bio_low = float(s2_bio_prior)
        df_prior = 3.0
        has_bg_var = False

        if int(np.sum(valid_part2)) >= 8:
            sig_p2 = p2_sig[valid_part2]
            fin_sig = np.isfinite(sig_p2) & (sig_p2 > 0.0)
            if int(np.sum(fin_sig)) >= 8:
                idx_p2 = np.flatnonzero(valid_part2)[fin_sig]
                s2_p2 = np.maximum(sig_p2[fin_sig] ** 2, 1e-6)
                ab_p2 = mean_abund[idx_p2]
                fin_ab_p2 = np.isfinite(ab_p2)
                if np.any(fin_ab_p2):
                    q25 = float(np.quantile(ab_p2[fin_ab_p2], 0.25))
                    low_m = fin_ab_p2 & (ab_p2 <= q25)
                    med_low = float(np.median(s2_p2[low_m])) if np.any(low_m) else float(np.median(s2_p2))
                    s2_bio_exc = np.maximum(
                        s2_p2 - np.where(np.isfinite(s2_meas_equiv[idx_p2]), s2_meas_equiv[idx_p2], 0.0), 0.0
                    )
                    bio_low_emp = float(np.median(s2_bio_exc[low_m])) if np.any(low_m) else float(np.median(s2_bio_exc))
                else:
                    med_low = float(np.median(s2_p2))
                    bio_low_emp = float(s2_bio_prior)
                s2_low = max(med_low, float(np.median(s2_p2)))
                s2_bio_low = max(float(s2_bio_prior), bio_low_emp, 0.0)
                has_bg_var = True

                obs_p2 = obs[idx_p2]
                n_obs_strata = np.zeros(idx_p2.size, dtype=np.float64)
                for s in range(n_strata):
                    sm_s = strata == s
                    n_obs_strata += np.any(obs_p2[:, sm_s], axis=1).astype(np.float64)
                r_obs_p2 = np.minimum(n_obs_strata + 1.0, float(Q_full.shape[1]))
                df_p2_eb = np.maximum(
                    np.asarray(base_res["n_obs"], dtype=np.float64)[idx_p2] - r_obs_p2, 1.0
                )
                d0_est, _, _ = _smyth_eb_robust_fast(
                    s2_p2 / max(s2_low, 1e-12),
                    df_p2_eb,
                    robust=True,
                    d0_cap=10.0,
                    compute_per_gene_d0=False,
                )
                df_prior = float(np.clip(d0_est, 3.0, 10.0))

        if (not has_bg_var) or (not math.isfinite(s2_low)):
            s2_low = 0.25
            s2_bio_low = 0.25
        else:
            s2_low = max(s2_low, 1e-4)
            s2_bio_low = max(s2_bio_low, 0.0)

        has_tau_prior = bool(np.any(clean_tau_mask))
        tobit_hc_conv = (
            1.0
            if ve_norm == "hc2"
            else ((omh_w_sum / omh_n_sum) if omh_n_sum > 0.0 else (2.0 / 3.0))
        )
        log_p_mcar = math.log(p_mcar_est)
        log_1m_p_mcar = math.log1p(-p_mcar_est)

        candidates = np.flatnonzero((~valid_part2) & (n_obs_row >= 3))
        cand_records: list[dict[str, Any]] = []
        null_y_tasks: list[np.ndarray] = []
        null_l_tasks: list[np.ndarray] = []
        null_sig_tasks: list[float] = []

        for g in candidates:
            g_i = int(g)
            obs_g = obs[g_i]
            disc_g = disconn_runs_map.get(g_i, None)
            k_case = int(np.sum(obs_g & case_mask))
            k_ctrl = int(np.sum(obs_g & ctrl_mask))
            if k_case > k_ctrl:
                obs_arm = case_mask
                miss_arm = ctrl_mask
                obs_is_case = True
            elif k_ctrl > k_case:
                obs_arm = ctrl_mask
                miss_arm = case_mask
                obs_is_case = False
            else:
                continue

            active_strata_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            rss_obs = 0.0
            df_obs = 0
            n_obs_act = 0
            n_sp_obs_act = 0
            max_sp_det_s = 0
            n_sp_miss_act = 0
            n_sp_tot_act = 0
            w_mh_sum = 0.0
            delta_lod_num = 0.0
            y_sp_singleton_c = float("nan")
            for s in range(n_strata):
                sm_s = strata == s
                sm_eff = sm_s if disc_g is None else (sm_s & (~disc_g))
                sm_obs_all = sm_eff & obs_arm
                sm_obs_det = sm_obs_all & obs_g
                sm_obs_miss = sm_obs_all & (~obs_g)
                sm_sp_all = sm_eff & miss_arm
                sm_sp_det = sm_sp_all & obs_g
                sm_sp_miss = sm_sp_all & (~obs_g)
                k_o = int(np.sum(sm_obs_det))
                k_sp_det = int(np.sum(sm_sp_det))
                k_sp_mis = int(np.sum(sm_sp_miss))
                n_o_s = int(np.sum(sm_obs_all))
                n_sp_s = int(np.sum(sm_sp_all))
                if (k_o + k_sp_det) >= 1 and n_o_s >= 1 and n_sp_s >= 1:
                    if k_o >= 1:
                        y_o = Y[g, sm_obs_det]
                        y_anchor = _safe_median(y_o)
                        y_o_rel = y_o - y_anchor
                        mu_rel = float(np.mean(y_o_rel))
                        mu_o = y_anchor + mu_rel
                        y_o_c = y_o_rel - mu_rel
                        if k_o >= 2:
                            with np.errstate(over="ignore"):
                                rss_obs += float(np.dot(y_o_c, y_o_c))
                            df_obs += k_o - 1
                        lod_obs_miss_c = lod_per_sample[sm_obs_miss] - mu_o
                        y_sp_c = (
                            (Y[g, sm_sp_det] - y_anchor) - mu_rel
                            if k_sp_det > 0
                            else np.empty(0, dtype=np.float64)
                        )
                        lod_sp_miss_c = lod_per_sample[sm_sp_miss] - mu_o
                        if k_sp_det == 1:
                            y_sp_singleton_c = float(y_sp_c[0])
                        lod_sp_all_c = lod_per_sample[sm_sp_all] - mu_o
                        diff_s = -float(np.mean(lod_sp_all_c))
                        h_s = (float(k_o) * float(n_sp_s)) / float(k_o + n_sp_s)
                        w_mh_sum += h_s
                        delta_lod_num += h_s * diff_s
                    else:
                        y_sp_raw = Y[g, sm_sp_det]
                        y_anchor = _safe_median(y_sp_raw)
                        y_sp_rel = y_sp_raw - y_anchor
                        mu_rel = float(np.mean(y_sp_rel))
                        mu_sp_anc = y_anchor + mu_rel
                        y_o_c = np.empty(0, dtype=np.float64)
                        lod_obs_miss_c = lod_per_sample[sm_obs_miss] - mu_sp_anc
                        y_sp_c = y_sp_rel - mu_rel
                        lod_sp_miss_c = lod_per_sample[sm_sp_miss] - mu_sp_anc
                    n_obs_act += k_o
                    n_sp_obs_act += k_sp_det
                    if k_sp_det > max_sp_det_s:
                        max_sp_det_s = k_sp_det
                    n_sp_miss_act += k_sp_mis
                    n_sp_tot_act += n_sp_s
                    active_strata_data.append((y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c))

            n_act_s = len(active_strata_data)
            if (
                n_act_s == 0
                or n_obs_act < 3
                or max_sp_det_s > 1
                or n_sp_miss_act < 1
                or df_obs < 1
                or w_mh_sum <= 0.0
            ):
                continue
            if not math.isfinite(rss_obs):
                continue

            c_m_g = float(c_bar_meas[g])
            if has_tau_prior and math.isfinite(c_m_g):
                s2_prior_g = max(s2_bio_low + max(c_m_g, 0.0), 1e-4)
            else:
                s2_prior_g = s2_low
            df_prior_g = df_prior
            if use_k_eb and eb_surf_meta is not None and eb_surf_meta["has_k_var"]:
                ab_q = np.array(
                    [float(mean_abund[g]) if math.isfinite(mean_abund[g]) else float(eb_surf_meta["ab_med"])],
                    dtype=np.float64,
                )
                k_q = np.array([float(k_eff[g]) if math.isfinite(k_eff[g]) else 1.0], dtype=np.float64)
                lb_q = np.array(
                    [math.log(max(s2_bio_prior + (max(c_m_g, 0.0) if math.isfinite(c_m_g) else 0.0), eps_bio_prior))],
                    dtype=np.float64,
                )
                ls0_q, d0_q = _eval_2d_ak_eb_surface(ab_q, k_q, eb_surf_meta, log_base_q=lb_q)
                if math.isfinite(float(ls0_q[0])):
                    conv_lmm = tobit_hc_conv if ve_norm == "hc3" else 1.0
                    s2_2d_q = math.exp(min(float(ls0_q[0]), 700.0)) * conv_lmm
                    s2_prior_g = max(s2_prior_g, s2_2d_q)
                if math.isfinite(float(d0_q[0])) and float(d0_q[0]) > 0.0:
                    df_prior_g = float(np.clip(float(d0_q[0]), 2.0, df_prior))

            s2_post = (rss_obs + df_prior_g * s2_prior_g) / (float(df_obs) + df_prior_g)
            sigma_tobit = math.sqrt(max(lvi * s2_post, 1e-8))
            df_tobit = float(df_obs) + df_prior_g
            delta_lod = delta_lod_num / w_mh_sum

            if n_sp_obs_act == 0 and ((not math.isfinite(delta_lod)) or delta_lod <= 0.0):
                is_tobit_rescued[g] = True
                lfc_out[g] = 0.0
                se_out[g] = abs(contrast_unit) * sigma_tobit * math.sqrt(
                    1.0 / float(n_obs_act) + 1.0 / float(n_sp_tot_act)
                )
                t_out[g] = 0.0
                df_out[g] = df_tobit
                p_out[g] = 1.0
                continue

            null_start = len(null_y_tasks)
            for y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c in active_strata_data:
                y_all_s = np.concatenate([y_o_c, y_sp_c]) if (n_sp_obs_act > 0 and y_sp_c.size > 0) else y_o_c
                lod_all_s = (
                    np.concatenate([lod_obs_miss_c, lod_sp_miss_c])
                    if lod_obs_miss_c.size > 0
                    else lod_sp_miss_c
                )
                null_y_tasks.append(y_all_s)
                null_l_tasks.append(lod_all_s)
                null_sig_tasks.append(sigma_tobit)

            cand_records.append(
                {
                    "g": int(g),
                    "obs_is_case": obs_is_case,
                    "n_obs_act": n_obs_act,
                    "n_sp_obs_act": n_sp_obs_act,
                    "n_sp_tot_act": n_sp_tot_act,
                    "sigma_tobit": sigma_tobit,
                    "df_tobit": df_tobit,
                    "delta_lod": delta_lod,
                    "y_sp_singleton_c": y_sp_singleton_c,
                    "strata_data": active_strata_data,
                    "null_slice": (null_start, len(null_y_tasks)),
                }
            )

        if cand_records:
            null_mus, null_lls = _solve_tobit_em_1d_batch(
                null_y_tasks,
                null_l_tasks,
                null_sig_tasks,
                log_p_mcar,
                log_1m_p_mcar,
                max_iter=max_iter_i,
                tol=tol_f,
                use_native=bool(use_native),
                n_threads=n_threads,
            )

            full_y_tasks: list[np.ndarray] = []
            full_l_tasks: list[np.ndarray] = []
            full_sig_tasks: list[float] = []
            full_ext_tasks: list[tuple[float, ...]] = []
            rec_full_map: list[dict[str, Any]] = []

            for rec in cand_records:
                ns0, ns1 = rec["null_slice"]
                sigma_t = rec["sigma_tobit"]
                sdata = rec["strata_data"]
                n_act_s = len(sdata)
                if rec["n_sp_obs_act"] == 0:
                    obs_task_ids: list[int] = []
                    for s_i, (y_o_c, lod_obs_miss_c, _, _) in enumerate(sdata):
                        if lod_obs_miss_c.size > 0:
                            obs_task_ids.append(len(full_y_tasks))
                            full_y_tasks.append(y_o_c)
                            full_l_tasks.append(lod_obs_miss_c)
                            full_sig_tasks.append(sigma_t)
                            full_ext_tasks.append((float(null_mus[ns0 + s_i]),))
                        else:
                            obs_task_ids.append(-1)
                    rec_full_map.append({"kind": "0vm", "obs_ids": obs_task_ids})
                elif n_act_s == 1:
                    y_o_c, lod_obs_miss_c, y_sp_c, lod_sp_miss_c = sdata[0]
                    mu_null_0 = float(null_mus[ns0])
                    if lod_obs_miss_c.size > 0:
                        obs_tid = len(full_y_tasks)
                        full_y_tasks.append(y_o_c)
                        full_l_tasks.append(lod_obs_miss_c)
                        full_sig_tasks.append(sigma_t)
                        full_ext_tasks.append((mu_null_0, 0.0))
                    else:
                        obs_tid = -1
                    sp_tid = len(full_y_tasks)
                    full_y_tasks.append(y_sp_c)
                    full_l_tasks.append(lod_sp_miss_c)
                    full_sig_tasks.append(sigma_t)
                    full_ext_tasks.append((mu_null_0, float(y_sp_c[0])))
                    rec_full_map.append({"kind": "1vm_1s", "obs_tid": obs_tid, "sp_tid": sp_tid})
                else:
                    rec_full_map.append({"kind": "1vm_ms"})

            full_mus, full_lls = _solve_tobit_em_1d_batch(
                full_y_tasks,
                full_l_tasks,
                full_sig_tasks,
                log_p_mcar,
                log_1m_p_mcar,
                extra_starts_list=full_ext_tasks,
                max_iter=max_iter_i,
                tol=tol_f,
                use_native=bool(use_native),
                n_threads=n_threads,
            )

            n_rec = len(cand_records)
            f_stats_rec = np.zeros(n_rec, dtype=np.float64)
            df_rec = np.zeros(n_rec, dtype=np.float64)
            delta_rec = np.zeros(n_rec, dtype=np.float64)

            for r_i, (rec, fmap) in enumerate(zip(cand_records, rec_full_map)):
                ns0, ns1 = rec["null_slice"]
                sigma_t = rec["sigma_tobit"]
                sdata = rec["strata_data"]
                ll_null_tot = float(np.sum(null_lls[ns0:ns1]))

                if fmap["kind"] == "0vm":
                    ll_full_tot = 0.0
                    for s_i, (y_o_c, _, _, _) in enumerate(sdata):
                        ll_n_s = float(null_lls[ns0 + s_i])
                        tid = fmap["obs_ids"][s_i]
                        if tid < 0:
                            with np.errstate(over="ignore"):
                                ll_f_s = -0.5 * float(np.dot(y_o_c / sigma_t, y_o_c / sigma_t))
                        else:
                            ll_f_s = float(full_lls[tid])
                        ll_full_tot += max(ll_f_s, ll_n_s)
                    delta_hat = rec["delta_lod"]
                elif fmap["kind"] == "1vm_1s":
                    y_o_c = sdata[0][0]
                    obs_tid = fmap["obs_tid"]
                    if obs_tid < 0:
                        mu_obs_hat = 0.0
                        with np.errstate(over="ignore"):
                            ll_obs_hat = -0.5 * float(np.dot(y_o_c / sigma_t, y_o_c / sigma_t))
                    else:
                        mu_obs_hat = float(full_mus[obs_tid])
                        ll_obs_hat = float(full_lls[obs_tid])
                    sp_tid = fmap["sp_tid"]
                    mu_sp_hat = float(full_mus[sp_tid])
                    ll_sp_hat = float(full_lls[sp_tid])
                    ll_full_tot = max(ll_obs_hat + ll_sp_hat, ll_null_tot)
                    delta_hat = mu_obs_hat - mu_sp_hat
                else:
                    mu_null_list = [float(v) for v in null_mus[ns0:ns1]]
                    y_sp_sing = rec["y_sp_singleton_c"]
                    d_sp = -y_sp_sing if math.isfinite(y_sp_sing) else 0.0
                    d_lod_pos = max(0.0, rec["delta_lod"]) if math.isfinite(rec["delta_lod"]) else 0.0
                    delta_hat, ll_full_tot = _tobit_em_stratified_1vm(
                        sdata,
                        mu_null_list,
                        ll_null_tot,
                        sigma_t,
                        log_p_mcar,
                        log_1m_p_mcar,
                        delta_starts=(
                            d_sp,
                            d_lod_pos,
                            max(d_sp, d_lod_pos) + sigma_t,
                            min(d_sp, 0.0) - sigma_t,
                        ),
                        max_iter=max_iter_i,
                        tol=tol_f,
                    )

                f_stats_rec[r_i] = max(2.0 * (ll_full_tot - ll_null_tot), 0.0)
                df_rec[r_i] = rec["df_tobit"]
                delta_rec[r_i] = delta_hat

            p_tobit_vec = np.asarray(f_sf(f_stats_rec, 1.0, df_rec), dtype=np.float64)
            p_tobit_vec = np.where(np.isfinite(p_tobit_vec), np.clip(p_tobit_vec, 0.0, 1.0), 1.0)

            for r_i, rec in enumerate(cand_records):
                g = rec["g"]
                f_stat = float(f_stats_rec[r_i])
                delta_hat = float(delta_rec[r_i])
                sigma_t = rec["sigma_tobit"]
                with np.errstate(over="ignore"):
                    lfc_g = (
                        (contrast_unit if rec["obs_is_case"] else -contrast_unit) * delta_hat
                        if math.isfinite(delta_hat)
                        else 0.0
                    )
                    if f_stat > 0.0 and abs(lfc_g) > 0.0:
                        se_g = abs(lfc_g) / math.sqrt(f_stat)
                        t_g = math.copysign(math.sqrt(f_stat), lfc_g)
                    else:
                        se_g = abs(contrast_unit) * sigma_t * math.sqrt(
                            1.0 / float(rec["n_obs_act"]) + 1.0 / float(rec["n_sp_tot_act"])
                        )
                        t_g = 0.0
                is_tobit_rescued[g] = True
                lfc_out[g] = lfc_g
                se_out[g] = se_g
                t_out[g] = t_g
                df_out[g] = rec["df_tobit"]
                p_out[g] = float(p_tobit_vec[r_i])

    testable = (valid_part2 | is_tobit_rescued) & np.isfinite(p_out)

    if fdr_mode == "ihw":
        cov_ihw = np.where(is_tobit_rescued, np.nan, mean_abund)
        ihw_res = ihw_adjust(p_out, covariate=cov_ihw, testable=testable)
        q_out = np.asarray(ihw_res["q_ihw"], dtype=np.float64)
    else:
        q_out = bh_adjust(p_out)

    if y_glob_scale != 1.0:
        def _scale_pos_log(arr: np.ndarray, log_fac: float) -> np.ndarray:
            out_a = arr.copy()
            pos_m = np.isfinite(out_a) & (out_a > 0.0)
            if np.any(pos_m):
                lv = np.log(out_a[pos_m]) + log_fac
                out_a[pos_m] = np.where(lv > 709.78, np.inf, np.where(lv < -745.0, 0.0, np.exp(np.clip(lv, -745.0, 709.78))))
            return out_a

        Y = Y * y_glob_scale
        Y_blup = Y_blup * y_glob_scale
        run_resid = run_resid * y_glob_scale
        lfc_out = lfc_out * y_glob_scale
        lfc_lmm = lfc_lmm * y_glob_scale
        se_out = _scale_pos_log(se_out, log_yg)
        se_lmm_model = _scale_pos_log(se_lmm_model, log_yg)
        sigma2_run = _scale_pos_log(sigma2_run, 2.0 * log_yg)
        tau2_raw = _scale_pos_log(tau2_raw, 2.0 * log_yg)
        tau2_mod = _scale_pos_log(tau2_mod, 2.0 * log_yg)
        s2_meas_equiv = _scale_pos_log(s2_meas_equiv, 2.0 * log_yg)
        c_bar_meas = _scale_pos_log(c_bar_meas, 2.0 * log_yg)
        lod_per_sample = lod_per_sample * y_glob_scale
        mode_shifts = mode_shifts * y_glob_scale
        fin_ls0 = np.isfinite(log_s0_prior_full)
        log_s0_prior_full[fin_ls0] = log_s0_prior_full[fin_ls0] + 2.0 * log_yg
        if s2_bio_prior > 0.0 and math.isfinite(s2_bio_prior):
            lb = math.log(s2_bio_prior) + 2.0 * log_yg
            s2_bio_prior = math.inf if lb > 709.78 else (0.0 if lb < -745.0 else math.exp(lb))

    res_lmm_out: dict[str, Any] = {
        "protein_ids": unique_prots,
        "log2_abundance": Y,
        "log2_abundance_blup": Y_blup,
        "lfc_log2": lfc_out,
        "lfc_lmm": lfc_lmm,
        "se_log2": se_out,
        "se_lmm_model": se_lmm_model,
        "run_resid": run_resid,
        "t_stat": t_out,
        "df_eff": df_out,
        "p_raw": p_out,
        "q_fdr": q_out,
        "testable": testable,
        "is_tobit_rescued": is_tobit_rescued,
        "sigma2_run": sigma2_run,
        "sigma2_pep": tau2_raw,
        "tau2": tau2_raw,
        "tau2_moderated": tau2_mod,
        "df_pep": df_pep,
        "df_run": df_run,
        "k_eff": k_eff,
        "d0_tau": d0_tau,
        "d0_prior_vec": d0_prior_full,
        "log_s0_prior_vec": log_s0_prior_full,
        "v_meas_contrast": v_meas_contrast,
        "s2_meas_equiv": s2_meas_equiv,
        "s2_bio_prior": float(s2_bio_prior),
        "c_bar_meas": c_bar_meas,
        "n_peptides": n_pep,
        "n_peptides_used": n_pep_used,
        "n_disconnected_runs_masked": n_disc,
        "mode_shifts": mode_shifts,
        "p_mcar_est": p_mcar_est,
        "lod_per_sample": lod_per_sample,
        "base_result": base_res,
    }
    if drift_details is not None:
        res_lmm_out["drift_details"] = drift_details
    if prec_weights is not None:
        res_lmm_out["precursor_weights"] = prec_weights
    if mnar_mode == "gh_mnar":
        res_lmm_out["is_gh_mnar_rescued"] = is_tobit_rescued
        res_lmm_out["pi0_per_run"] = gh_pi0_s
        res_lmm_out["alpha_det_per_run"] = gh_alpha_s
        res_lmm_out["beta_det_per_run"] = gh_beta_s
    if return_evidence and G > 0 and N > 0:
        if null_scores_gn_lmm is not None:
            gh_be_ev = "auto" if bool(use_native) else "python"
            has_gh_det = (gh_alpha_s is not None) and (gh_beta_s is not None) and (gh_pi0_s is not None)
            # Fill valid_part2 rows with joint null-fitted score derivatives (zero nuisance sum)
            idx_p2_ev = np.flatnonzero(valid_part2)
            if idx_p2_ev.size > 0 and has_gh_det and bool(use_native) and has_exact_symbol("quickmaffs_gh_mnar_newton_f64"):
                sig_p2_v = np.where(np.isfinite(p2_sig[idx_p2_ev]) & (p2_sig[idx_p2_ev] > 0.0), p2_sig[idx_p2_ev], 0.5)
                ns_bat = gh_mnar_newton_batch(
                    Y[idx_p2_ev],
                    sig_p2_v,
                    Q_null,
                    None,
                    gh_alpha_s,
                    gh_beta_s,
                    gh_pi0_s,
                    link=gh_link_mode,
                    null_only=True,
                    max_iter=15,
                    tol=1e-9,
                    n_threads=int(n_threads),
                    backend="native",
                )
                null_scores_gn_lmm[idx_p2_ev] = ns_bat["null_scores"]
            else:
                for g in idx_p2_ev:
                    sig_g = float(p2_sig[g]) if (math.isfinite(float(p2_sig[g])) and float(p2_sig[g]) > 0.0) else 0.5
                    null_scores_gn_lmm[g] = _fit_joint_null_scores_row(
                        Y[g],
                        Q_null,
                        sig_g,
                        gh_alpha_s if has_gh_det else None,
                        gh_beta_s if has_gh_det else None,
                        gh_pi0_s if has_gh_det else None,
                        link=gh_link_mode,
                        backend=gh_be_ev,
                    )
            # For default v2 Tobit rescues when return_evidence=True, populate exact Tobit null scores
            if mnar_mode == "tobit" and np.any(is_tobit_rescued) and np.all(np.isfinite(lod_per_sample)):
                for g in np.flatnonzero(is_tobit_rescued):
                    sig_g = float(se_out[g]) * math.sqrt(max(float(n_obs_row[g]) / 2.0, 1.0)) if (math.isfinite(float(se_out[g])) and float(se_out[g]) > 0.0) else 0.5
                    sig_g = max(sig_g, 1e-2)
                    # Hard-LOD Tobit equivalent: beta_tobit = 1 / sig_g, alpha_tobit = -lod / sig_g (exact probit CDF!)
                    # Use closed-form exact normal CDF via large beta (sharp probit branch -> exact Phi((L - mu)/sig))
                    # Actually exact Tobit missingness integral with hard threshold L is Phi((L - mu)/sig) = probit with beta -> inf,
                    # equivalently alpha = -L / (1e-6), beta = 1e6, so sqrt(1 + (beta*sig)^2) = beta*sig -> -(alpha + beta*mu)/(beta*sig) = (L - mu)/sig!
                    b_tob = np.full(N, 1e4 / sig_g, dtype=np.float64)
                    a_tob = -lod_per_sample * b_tob
                    p0_tob = np.full(N, float(p_mcar_est), dtype=np.float64)
                    null_scores_gn_lmm[g] = _fit_joint_null_scores_row(
                        Y[g], Q_null, sig_g, a_tob, b_tob, p0_tob, link="probit", backend="python"
                    )
        res_lmm_out["donor_evidence"] = build_proteomics_donor_evidence(
            Y,
            X_arr,
            c_arr,
            feature_ids=unique_prots.tolist(),
            sample_ids=sample_ids,
            clusters=clusters,
            null_run_scores=null_scores_gn_lmm,
            sigma_per_protein=p2_sig,
            alpha_s=gh_alpha_s,
            beta_s=gh_beta_s,
            pi0_s=gh_pi0_s,
            gh_link=gh_link_mode,
        )
    return res_lmm_out


# ---------------------------------------------------------------------------
# QuickMAFFS v3.0: Monotone Dynamic-Range Drift, Weighted Precursor LMM,
#               Joint GH-16 MNAR Composite Quasi-Likelihood & DonorEvidence
# ---------------------------------------------------------------------------


def _pava_nondecreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact O(B) weighted Pool Adjacent Violators for monotone non-decreasing fit."""
    return -_pava_nonincreasing(-np.asarray(values, dtype=np.float64), weights)


def _active_set_slope_bounded_qp(
    a: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    s_lo: float,
    s_hi: float,
    x_init: np.ndarray | None = None,
) -> np.ndarray:
    """Exact O(B)-per-step primal active-set solver for weighted 1D slope-bounded QP (zero SciPy)."""
    B = int(a.size)
    if B <= 1:
        return u.copy()
    da = np.diff(a)
    l_b = s_lo * da
    r_b = s_hi * da
    tol_p = 1e-12 * np.maximum(1.0, da)

    # Build a strictly primal-feasible starting point x_cur and initial active set state in {-1, 0, +1}
    base_x = u if x_init is None else x_init
    dx0 = np.clip(np.diff(base_x), l_b, r_b)
    o0 = np.empty(B, dtype=np.float64)
    o0[0] = 0.0
    o0[1:] = np.cumsum(dx0)
    t0 = float(np.dot(w, u - o0) / np.sum(w))
    x_cur = t0 + o0

    state = np.zeros(B - 1, dtype=np.int8)
    for j in range(B - 1):
        if dx0[j] <= l_b[j] + tol_p[j]:
            state[j] = -1
        elif dx0[j] >= r_b[j] - tol_p[j]:
            state[j] = 1

    max_as_iter = max(128, 12 * B)
    for _ in range(max_as_iter):
        # Closed-form equality-constrained QP solve for current working set (O(B) per block)
        x_star = np.empty(B, dtype=np.float64)
        blk_start = 0
        while blk_start < B:
            blk_end = blk_start
            while blk_end < B - 1 and state[blk_end] != 0:
                blk_end += 1
            m_blk = blk_end - blk_start + 1
            o_blk = np.empty(m_blk, dtype=np.float64)
            o_blk[0] = 0.0
            for k in range(m_blk - 1):
                e_idx = blk_start + k
                o_blk[k + 1] = o_blk[k] + (r_b[e_idx] if state[e_idx] > 0 else l_b[e_idx])
            w_blk = w[blk_start : blk_end + 1]
            u_blk = u[blk_start : blk_end + 1]
            t_blk = float(np.dot(w_blk, u_blk - o_blk) / np.sum(w_blk))
            x_star[blk_start : blk_end + 1] = t_blk + o_blk
            blk_start = blk_end + 1

        # Check feasibility of step d = x_star - x_cur on all inactive edges
        d = x_star - x_cur
        alpha = 1.0
        block_j = -1
        block_dir = 0
        for j in range(B - 1):
            if state[j] != 0:
                continue
            cur_diff = float(x_cur[j + 1] - x_cur[j])
            dd = float(d[j + 1] - d[j])
            if dd > 1e-15 and cur_diff + dd > float(r_b[j]) + 1e-14 * max(1.0, float(da[j])):
                a_j = max(0.0, (float(r_b[j]) - cur_diff) / dd)
                if a_j < alpha:
                    alpha = a_j
                    block_j = j
                    block_dir = 1
            elif dd < -1e-15 and cur_diff + dd < float(l_b[j]) - 1e-14 * max(1.0, float(da[j])):
                a_j = max(0.0, (float(l_b[j]) - cur_diff) / dd)
                if a_j < alpha:
                    alpha = a_j
                    block_j = j
                    block_dir = -1

        if block_j >= 0:
            x_cur = x_cur + alpha * d
            state[block_j] = block_dir
            continue

        x_cur = x_star
        # Exact chain Lagrange multipliers nu_j = sum_{i=0}^j w_i (x_i - u_i);
        # scale dual tol by actual gradient norm sum(|g|) so one huge weight cannot mask violations!
        g = w * (x_cur - u)
        nu = np.cumsum(g[:-1])
        tol_d = 1e-12 * max(1.0, float(np.sum(np.abs(g))))
        j_drop = -1
        max_viol = tol_d
        for j in range(B - 1):
            if state[j] == 0:
                continue
            # Need nu_j >= 0 when state[j] == +1 (upper active), nu_j <= 0 when state[j] == -1 (lower active)
            viol = -float(state[j]) * float(nu[j])
            if viol > max_viol:
                max_viol = viol
                j_drop = j
        if j_drop < 0:
            break
        state[j_drop] = 0

    return x_cur


def _dykstra_slope_bounded_qp(
    a_knots: np.ndarray,
    u_target: np.ndarray,
    weights: np.ndarray,
    *,
    eta_max: float = 0.35,
    max_iter: int = 500,
    tol: float = 1e-12,
) -> np.ndarray:
    """Solve the strictly convex weighted slope-bounded QP via Dykstra's alternating PAVA
    with exact primal/dual KKT verification and exact active-set fallback.

    Minimizes ``sum_b w_b (u'_b - u_b)^2`` subject to
    ``(1 - eta_max) * (a_b - a_{b-1}) <= u'_b - u'_{b-1} <= (1 + eta_max) * (a_b - a_{b-1})``
    to ``max_b |du'_b| <= tol`` with zero SciPy.
    """
    a_raw = np.asarray(a_knots, dtype=np.float64).ravel()
    u_raw = np.asarray(u_target, dtype=np.float64).ravel()
    w = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 1e-12)
    B = int(a_raw.size)
    if B <= 1:
        return u_raw.copy()

    # Exact translation centering makes convergence tolerances strictly invariant to constant offsets
    a = a_raw - float(a_raw[0])
    u_shift = float(u_raw[int(np.argmax(w))])
    u = u_raw - u_shift

    s_lo = 1.0 - float(eta_max)
    s_hi = 1.0 + float(eta_max)
    da = np.diff(a)
    l_b = s_lo * da
    r_b = s_hi * da
    lo_a = s_lo * a
    hi_a = s_hi * a

    x = u.copy()
    p = np.zeros(B, dtype=np.float64)
    q = np.zeros(B, dtype=np.float64)
    scale_u = max(1.0, float(np.max(np.abs(u))))
    tol_eff = float(tol) * scale_u
    dykstra_conv = False
    for _ in range(int(max_iter)):
        p_prev = p
        q_prev = q
        # Orthogonal projection in w-norm onto C1: u'_b - u'_{b-1} >= (1 - eta_max) * da_b
        y = _pava_nondecreasing((x + p) - lo_a, w) + lo_a
        p = (x + p) - y
        # Orthogonal projection in w-norm onto C2: u'_b - u'_{b-1} <= (1 + eta_max) * da_b
        x_new = _pava_nonincreasing((y + q) - hi_a, w) + hi_a
        q = (y + q) - x_new

        step_x = float(np.max(np.abs(x_new - x)))
        step_p = float(np.max(np.abs(p - p_prev)))
        step_q = float(np.max(np.abs(q - q_prev)))
        x = x_new
        if max(step_x, step_p, step_q) <= tol_eff:
            slopes = np.diff(x) / np.maximum(da, 1e-300)
            if float(np.min(slopes)) >= s_lo - 1e-10 and float(np.max(slopes)) <= s_hi + 1e-10:
                dykstra_conv = True
                break

    # Verify exact primal/dual KKT residuals using actual gradient norm sum(|g|);
    # fall back to exact active-set QP if unconverged or any KKT violation remains.
    dx = np.diff(x)
    primal_viol = max(
        0.0,
        float(np.max(l_b - dx)),
        float(np.max(dx - r_b)),
    )
    g = w * (x - u)
    nu = np.cumsum(g[:-1])
    sum_g = abs(float(np.sum(g)))
    scale_g = max(1.0, float(np.sum(np.abs(g))))
    tol_p_chk = max(1e-10, 100.0 * float(tol)) * max(1.0, float(np.max(da)))
    tol_d_chk = max(1e-10, 100.0 * float(tol)) * scale_g
    dual_viol = sum_g
    for j in range(B - 1):
        if float(dx[j]) < float(r_b[j]) - tol_p_chk and float(nu[j]) > dual_viol:
            dual_viol = float(nu[j])
        if float(dx[j]) > float(l_b[j]) + tol_p_chk and -float(nu[j]) > dual_viol:
            dual_viol = -float(nu[j])

    if (not dykstra_conv) or primal_viol > tol_p_chk or dual_viol > tol_d_chk:
        x = _active_set_slope_bounded_qp(a, u, w, s_lo, s_hi, x_init=x)
    return x + u_shift


def _pchip_clamped_slopes(
    a_knots: np.ndarray,
    u_knots: np.ndarray,
    *,
    eta_max: float = 0.35,
) -> np.ndarray:
    """Fritsch-Carlson monotone cubic Hermite slopes guaranteeing strict monotonicity g'(a) > 0.

    Each knot derivative satisfies ``d_b in [1 - eta_max, 1 + eta_max]`` AND
    ``d_b <= 2.0 * min(m_{b-1}, m_b)`` (Fritsch-Carlson alpha_i, beta_i <= 2 => alpha_i^2 + beta_i^2 <= 8 < 9),
    which guarantees ``g'(a) >= m_i / 3 > 0`` strictly on every interval for all ``eta_max in (0, 1)``.
    """
    a = np.asarray(a_knots, dtype=np.float64)
    u = np.asarray(u_knots, dtype=np.float64)
    B = int(a.size)
    if B <= 1:
        return np.ones(B, dtype=np.float64)
    h = np.diff(a)
    m = np.diff(u) / h
    s_lo = 1.0 - float(eta_max)
    s_hi = 1.0 + float(eta_max)
    d = np.empty(B, dtype=np.float64)
    d[0] = float(np.clip(m[0], s_lo, min(s_hi, 2.0 * max(float(m[0]), 1e-12))))
    d[-1] = float(np.clip(m[-1], s_lo, min(s_hi, 2.0 * max(float(m[-1]), 1e-12))))
    for i in range(1, B - 1):
        w1 = 2.0 * h[i] + h[i - 1]
        w2 = h[i] + 2.0 * h[i - 1]
        d_i = (w1 + w2) / (w1 / max(float(m[i - 1]), 1e-12) + w2 / max(float(m[i]), 1e-12))
        upper_i = min(s_hi, 2.0 * min(max(float(m[i - 1]), 1e-12), max(float(m[i]), 1e-12)))
        d[i] = float(np.clip(d_i, min(s_lo, upper_i), upper_i))
    return d


def _eval_monotone_forward_map(
    x: np.ndarray,
    a_knots: np.ndarray,
    u_knots: np.ndarray,
    *,
    interp: str = "linear",
    slopes: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate strictly order-preserving forward map g(a) with unit slope outside [a_0, a_{B-1}]."""
    xv = np.asarray(x, dtype=np.float64)
    a = np.asarray(a_knots, dtype=np.float64)
    u = np.asarray(u_knots, dtype=np.float64)
    B = int(a.size)
    if B == 0:
        return xv.copy()
    if B == 1:
        return xv + (float(u[0]) - float(a[0]))

    out = np.full(xv.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(xv)
    if not np.any(fin):
        return out
    xf = xv[fin]
    y_out = np.empty_like(xf)
    lo_m = xf < a[0]
    hi_m = xf > a[-1]
    mid_m = (~lo_m) & (~hi_m)
    if np.any(lo_m):
        y_out[lo_m] = xf[lo_m] + (u[0] - a[0])
    if np.any(hi_m):
        y_out[hi_m] = xf[hi_m] + (u[-1] - a[-1])
    if np.any(mid_m):
        xm = xf[mid_m]
        if interp == "linear" or slopes is None:
            y_out[mid_m] = np.interp(xm, a, u)
        else:
            idx = np.clip(np.searchsorted(a, xm, side="right") - 1, 0, B - 2)
            h = a[idx + 1] - a[idx]
            t = (xm - a[idx]) / h
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            y_out[mid_m] = h00 * u[idx] + h10 * h * slopes[idx] + h01 * u[idx + 1] + h11 * h * slopes[idx + 1]
    out[fin] = y_out
    return out


def _invert_monotone_forward_map(
    y: np.ndarray,
    a_knots: np.ndarray,
    u_knots: np.ndarray,
    *,
    interp: str = "linear",
    slopes: np.ndarray | None = None,
) -> np.ndarray:
    """Exact O(K log B) inverse recovery g^{-1}(y) of a strictly increasing forward drift map."""
    yv = np.asarray(y, dtype=np.float64)
    a = np.asarray(a_knots, dtype=np.float64)
    u = np.asarray(u_knots, dtype=np.float64)
    B = int(a.size)
    if B == 0:
        return yv.copy()
    if B == 1:
        return yv - (float(u[0]) - float(a[0]))

    out = np.full(yv.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(yv)
    if not np.any(fin):
        return out
    yf = yv[fin]
    x_out = np.empty_like(yf)
    lo_m = yf < u[0]
    hi_m = yf > u[-1]
    mid_m = (~lo_m) & (~hi_m)
    if np.any(lo_m):
        x_out[lo_m] = yf[lo_m] - (u[0] - a[0])
    if np.any(hi_m):
        x_out[hi_m] = yf[hi_m] - (u[-1] - a[-1])
    if np.any(mid_m):
        ym = yf[mid_m]
        if interp == "linear" or slopes is None:
            x_out[mid_m] = np.interp(ym, u, a)
        else:
            idx = np.clip(np.searchsorted(u, ym, side="right") - 1, 0, B - 2)
            a0 = a[idx]
            h = a[idx + 1] - a0
            u0 = u[idx]
            u1 = u[idx + 1]
            d0 = slopes[idx]
            d1 = slopes[idx + 1]
            t_lo = np.zeros_like(ym)
            t_hi = np.ones_like(ym)
            t = np.clip((ym - u0) / np.maximum(u1 - u0, 1e-300), 0.0, 1.0)
            for _ in range(8):
                t2 = t * t
                t3 = t2 * t
                f_val = (
                    (2.0 * t3 - 3.0 * t2 + 1.0) * u0
                    + (t3 - 2.0 * t2 + t) * h * d0
                    + (-2.0 * t3 + 3.0 * t2) * u1
                    + (t3 - t2) * h * d1
                    - ym
                )
                fp_val = (
                    (6.0 * t2 - 6.0 * t) * (u0 - u1)
                    + (3.0 * t2 - 4.0 * t + 1.0) * h * d0
                    + (3.0 * t2 - 2.0 * t) * h * d1
                )
                t_lo = np.where(f_val < 0.0, t, t_lo)
                t_hi = np.where(f_val > 0.0, t, t_hi)
                exact = np.abs(f_val) <= 1e-14 * np.maximum(np.abs(u1 - u0), 1.0)
                t_new = np.where(exact, t, t - f_val / np.maximum(fp_val, 1e-12))
                in_brk = exact | ((t_new > t_lo) & (t_new < t_hi))
                t = np.where(in_brk, t_new, 0.5 * (t_lo + t_hi))
            x_out[mid_m] = a0 + h * t
    out[fin] = x_out
    return out


def _shorth_mean_sorted(x_sorted: np.ndarray) -> float:
    """50%-breakdown shortest-half-sample mode (shorth mean) with exact sign-symmetry tie-breaking."""
    n = int(x_sorted.size)
    if n == 0:
        return 0.0
    if n <= 3:
        return float(np.median(x_sorted))
    h = (n + 1) // 2
    widths = x_sorted[h - 1 :] - x_sorted[: n - h + 1]
    min_w = float(np.min(widths))
    tol_w = 1e-12 * max(float(x_sorted[-1] - x_sorted[0]), 1.0)
    ties = np.flatnonzero(widths <= min_w + tol_w)
    if ties.size == 1:
        j = int(ties[0])
        return float(np.mean(x_sorted[j : j + h]))
    return float(np.mean([float(np.mean(x_sorted[int(j) : int(j) + h])) for j in ties]))


def mode_spline_drift_normalize(
    log2_intensities: np.ndarray,
    *,
    anchor_mask: np.ndarray | None = None,
    eta_max: float = 0.35,
    n_bins: int | None = None,
    min_obs_frac: float = 0.70,
    min_bin_count: int = 5,
    interp: str = "linear",
    modal_sharpness_lock: bool = True,
    min_kappa_mode: float = 0.15,
    robust_anchor_filter: bool = True,
    return_details: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Strictly label-blind mode-anchored monotone dynamic-range drift normalization (Spec 02.2.1).

    Fits an order-preserving, slope-bounded forward drift map ``g_s(a) = a + delta_s(a)``
    with ``0 < 1 - eta_max <= g'_s(a) <= 1 + eta_max`` per MS run ``s`` using stratified
    Half-Sample Mode (HSM) bin anchors and Dykstra's alternating weighted PAVA quadratic
    program, then recovers normalized intensities by exact closed-form inversion
    ``Y_norm_{k,s} = g_s^{-1}(Y_{k,s})`` (eliminating ``O(k^2)`` axis-mismatch bias).

    Never accesses design matrix ``X`` or contrast ``c``. Includes the Proposition 02.1
    per-bin modal-sharpness ``kappa_mode,b`` preflight lock (reverting to global scalar HSM
    centering whenever ``min_b kappa_mode,b < min_kappa_mode`` without ``anchor_mask``).
    Zero SciPy dependency.
    """
    Y = _as_real_2d_float(log2_intensities, "log2_intensities")
    K, N = Y.shape

    if isinstance(eta_max, (bool, np.bool_, str, bytes)):
        raise ValueError(f"eta_max must be a float in (0, 1), got {eta_max!r}.")
    eta_f = float(eta_max)
    if not math.isfinite(eta_f) or not (0.0 < eta_f < 1.0):
        raise ValueError(f"eta_max must be strictly in (0, 1), got {eta_max!r}.")

    if isinstance(min_obs_frac, (bool, np.bool_, str, bytes)):
        raise ValueError(f"min_obs_frac must be in (0, 1], got {min_obs_frac!r}.")
    mof = float(min_obs_frac)
    if not math.isfinite(mof) or not (0.0 < mof <= 1.0):
        raise ValueError(f"min_obs_frac must be in (0, 1], got {min_obs_frac!r}.")

    if isinstance(min_bin_count, (bool, np.bool_)) or not isinstance(min_bin_count, (int, np.integer)) or int(min_bin_count) < 2:
        raise ValueError(f"min_bin_count must be an integer >= 2, got {min_bin_count!r}.")
    mbc = int(min_bin_count)

    if n_bins is not None:
        if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 2:
            raise ValueError(f"n_bins must be None or an integer >= 2, got {n_bins!r}.")
        n_bins_req: int | None = int(n_bins)
    else:
        n_bins_req = None

    if not isinstance(interp, str) or interp.strip().lower() not in ("linear", "pchip", "hermite"):
        raise ValueError(f"interp must be 'linear' or 'pchip', got {interp!r}.")
    interp_mode = "pchip" if interp.strip().lower() in ("pchip", "hermite") else "linear"

    if not isinstance(modal_sharpness_lock, (bool, np.bool_)):
        raise ValueError(f"modal_sharpness_lock must be a bool, got {modal_sharpness_lock!r}.")
    if not isinstance(robust_anchor_filter, (bool, np.bool_)):
        raise ValueError(f"robust_anchor_filter must be a bool, got {robust_anchor_filter!r}.")
    if not isinstance(return_details, (bool, np.bool_)):
        raise ValueError(f"return_details must be a bool, got {return_details!r}.")

    mk_f = float(min_kappa_mode)
    if not math.isfinite(mk_f) or not (0.0 <= mk_f <= 1.0):
        raise ValueError(f"min_kappa_mode must be in [0, 1], got {min_kappa_mode!r}.")

    if anchor_mask is not None:
        am_bool = _validate_bool_mask(anchor_mask, "anchor_mask", K)
    else:
        am_bool = None

    def _pack_trivial(Y_triv: np.ndarray, d0: np.ndarray, locked: bool = False, min_k: float = 1.0) -> Any:
        if not return_details:
            return Y_triv
        return {
            "normalized_log2": Y_triv,
            "knots_a": np.empty(0, dtype=np.float64),
            "mapped_knots_u": [np.empty(0, dtype=np.float64) for _ in range(N)],
            "knots_a_per_run": [np.empty(0, dtype=np.float64) for _ in range(N)],
            "slopes_per_run": [None for _ in range(N)],
            "delta_0": d0,
            "bin_shifts": np.empty((0, N), dtype=np.float64),
            "bin_weights": np.empty((0, N), dtype=np.float64),
            "kappa_mode_per_bin": np.empty(0, dtype=np.float64),
            "min_kappa_mode_obs": float(min_k),
            "preflight_locked": bool(locked),
            "gamma_scale_recommended": float(0.50 * (1.0 - min_k)) if locked else 0.02,
            "eta_max": eta_f,
            "interp": interp_mode,
        }

    if K == 0 or N <= 1:
        return _pack_trivial(Y.copy(), np.zeros(N, dtype=np.float64))

    obs = np.isfinite(Y)
    n_obs_row = np.sum(obs, axis=1)
    min_obs_k = min(N, max(2, int(math.ceil(mof * N))))

    if am_bool is not None:
        ref_mask = am_bool & (n_obs_row >= min_obs_k)
        if int(np.sum(ref_mask)) < max(2 * mbc, 10):
            ref_mask = am_bool & (n_obs_row >= 2)
    else:
        ref_mask = n_obs_row >= min_obs_k
        if int(np.sum(ref_mask)) < max(2 * mbc, 20):
            ref_mask = n_obs_row >= 2

    # Step 0: Global HSM pre-centering (guarantees exact constant-run-shift invariance)
    if am_bool is not None and np.any(ref_mask):
        _, delta_0 = mode_center_log2(Y[ref_mask], min_obs_frac=min(mof, 2.0 / float(N)), return_shifts=True)
        Y_m0 = Y - delta_0[None, :]
    else:
        Y_m0, delta_0 = mode_center_log2(Y, min_obs_frac=mof, return_shifts=True)

    n_ref = int(np.sum(ref_mask))
    if n_ref < max(2 * mbc, 16):
        return _pack_trivial(Y_m0, delta_0)

    # Step 1: Canonical row-sorted permutation-invariant reference abundance a_k
    Y_ref = Y_m0[ref_mask]
    obs_ref = obs[ref_mask]
    n_obs_ref = np.sum(obs_ref, axis=1).astype(np.float64)
    Y_ref_sorted = np.ascontiguousarray(np.sort(np.where(obs_ref, Y_ref, np.inf), axis=1))
    a_ref = np.sum(np.ascontiguousarray(np.where(np.isfinite(Y_ref_sorted), Y_ref_sorted, 0.0)), axis=1) / n_obs_ref

    # Step 1b: Optional strictly label-blind dispersion-invariant anchor pruning (when anchor_mask is None)
    # Strips strongly shifted asymmetric spike-in subpopulations while retaining entire tied dispersion
    # blocks at cutoff boundaries so feature-row and run permutations are strictly invariant.
    if am_bool is None and bool(robust_anchor_filter) and n_ref >= 40:
        sq_diff_sorted = np.ascontiguousarray(np.sort(np.where(obs_ref, (Y_ref - a_ref[:, None]) ** 2, 0.0), axis=1))
        row_sd = np.sqrt(np.sum(sq_diff_sorted, axis=1) / np.maximum(n_obs_ref - 1.0, 1.0))
        med_sd = float(np.median(row_sd))
        if math.isfinite(med_sd) and med_sd > 1e-12:
            B_pre = min(12, max(4, n_ref // 200)) if n_bins_req is None else n_bins_req
            pre_edges = np.quantile(a_ref, np.linspace(0.0, 1.0, B_pre + 1))
            keep_disp = np.zeros(n_ref, dtype=bool)
            sd_cut = 1.30 * med_sd
            tol_sd_cut = 1e-12 * max(1.0, abs(sd_cut))
            for b in range(B_pre):
                if b == B_pre - 1:
                    bm = (a_ref >= pre_edges[b]) & (a_ref <= pre_edges[b + 1])
                else:
                    bm = (a_ref >= pre_edges[b]) & (a_ref < pre_edges[b + 1])
                idx_b = np.flatnonzero(bm)
                if idx_b.size == 0:
                    continue
                sd_b = row_sd[idx_b]
                ok_b = idx_b[sd_b <= sd_cut + tol_sd_cut]
                min_keep_b = max(mbc, int(math.ceil(0.45 * idx_b.size)))
                if ok_b.size >= min_keep_b:
                    keep_disp[ok_b] = True
                else:
                    # Retain the ENTIRE tied dispersion block at the cutoff (feature-order invariant!)
                    sd_sorted = np.sort(sd_b)
                    cut_val = float(sd_sorted[min(min_keep_b, idx_b.size) - 1])
                    tol_cut = 1e-12 * max(1.0, abs(cut_val))
                    keep_disp[idx_b[sd_b <= cut_val + tol_cut]] = True
            if int(np.sum(keep_disp)) >= max(2 * mbc, 20):
                Y_ref = Y_ref[keep_disp]
                obs_ref = obs_ref[keep_disp]
                a_ref = a_ref[keep_disp]
                n_ref = int(a_ref.size)

    # Step 2: Equal-count quantile bins with tie-merging (Delta a_b > 1e-8)
    B_bin = min(8, max(4, n_ref // 400)) if n_bins_req is None else n_bins_req
    B_bin = min(B_bin, max(2, n_ref // max(mbc, 2)))
    if B_bin < 2:
        return _pack_trivial(Y_m0, delta_0)

    edges = np.quantile(a_ref, np.linspace(0.0, 1.0, B_bin + 1))
    bin_indices: list[np.ndarray] = []
    bin_knots: list[float] = []
    for b in range(B_bin):
        if b == B_bin - 1:
            bm = (a_ref >= edges[b]) & (a_ref <= edges[b + 1])
        else:
            bm = (a_ref >= edges[b]) & (a_ref < edges[b + 1])
        idx_b = np.flatnonzero(bm)
        if idx_b.size < mbc:
            continue
        knot_b = float(np.median(a_ref[idx_b]))
        if bin_knots and (knot_b - bin_knots[-1]) <= 1e-8:
            # Merge tied / near-tied adjacent bins
            merged = np.concatenate([bin_indices[-1], idx_b])
            bin_indices[-1] = merged
            bin_knots[-1] = float(np.median(a_ref[merged]))
        else:
            bin_indices.append(idx_b)
            bin_knots.append(knot_b)

    B_eff = len(bin_knots)
    if B_eff < 2:
        return _pack_trivial(Y_m0, delta_0)
    a_knots = np.asarray(bin_knots, dtype=np.float64)

    # Within each active bin b and run s, compute HSM shift m_{b,s}, precision weight omega_{b,s},
    # and Proposition 02.1 modal sharpness kappa_{mode,b}.
    m_mat = np.full((B_eff, N), np.nan, dtype=np.float64)
    w_mat = np.zeros((B_eff, N), dtype=np.float64)
    kappa_bins = np.ones(B_eff, dtype=np.float64)

    for b, idx_b in enumerate(bin_indices):
        Yb = Y_ref[idx_b]
        ob = obs_ref[idx_b]
        ab = a_ref[idx_b]
        kap_s_list: list[float] = []
        for s in range(N):
            ms = ob[:, s]
            ns = int(np.sum(ms))
            if ns < mbc:
                continue
            r_s = np.sort(Yb[ms, s] - ab[ms])
            m_mat[b, s] = _shorth_mean_sorted(r_s)
            w50 = _shortest_fraction_width(r_s, 0.50)
            w_mat[b, s] = float(ns) / max(w50 * w50, 1e-4)
            if ns >= 12:
                w25 = _shortest_fraction_width(r_s, 0.25)
                q25, q75 = np.quantile(r_s, [0.25, 0.75])
                iqr = float(q75 - q25)
                if w50 > 1e-12:
                    r_sharp = w25 / w50
                    r_mix = iqr / w50
                    w60 = _shortest_fraction_width(r_s, 0.60)
                    r_bim = w60 / w50
                    s_peak = float(np.clip((0.500 - r_sharp) / 0.100, 0.0, 1.0))
                    s_mix = float(np.clip((r_mix - 1.08) / 0.22, 0.0, 1.0))
                    bim_ok = float(np.clip((2.50 - r_bim) / 0.80, 0.0, 1.0))
                    kap_s_list.append(max(s_peak, s_mix) * bim_ok)
                else:
                    kap_s_list.append(1.0)
        if kap_s_list:
            kappa_bins[b] = float(np.median(kap_s_list))

    min_kappa_obs = float(np.min(kappa_bins)) if B_eff > 0 else 1.0
    # Proposition 02.1 Preflight Lock (without anchor_mask)
    if am_bool is None and bool(modal_sharpness_lock) and min_kappa_obs < mk_f:
        return _pack_trivial(Y_m0, delta_0, locked=True, min_k=min_kappa_obs)

    # Step 3: Center raw bin shifts across runs at each knot, solve Dykstra QP per run, and invert!
    m_tilde = np.full_like(m_mat, np.nan)
    for b in range(B_eff):
        fin_b = np.isfinite(m_mat[b])
        if np.any(fin_b):
            med_b = float(np.median(m_mat[b, fin_b]))
            m_tilde[b, fin_b] = m_mat[b, fin_b] - med_b

    Y_norm = np.full((K, N), np.nan, dtype=np.float64)
    knots_a_per_run: list[np.ndarray] = []
    mapped_knots_u: list[np.ndarray] = []
    slopes_per_run: list[np.ndarray | None] = []

    for s in range(N):
        act_b = np.isfinite(m_tilde[:, s]) & (w_mat[:, s] > 0.0)
        if int(np.sum(act_b)) < 2:
            Y_norm[:, s] = Y_m0[:, s]
            knots_a_per_run.append(np.empty(0, dtype=np.float64))
            mapped_knots_u.append(np.empty(0, dtype=np.float64))
            slopes_per_run.append(None)
            continue
        a_s = a_knots[act_b]
        u_target_s = a_s + m_tilde[act_b, s]
        w_s = w_mat[act_b, s]
        u_fit_s = _dykstra_slope_bounded_qp(a_s, u_target_s, w_s, eta_max=eta_f)
        # Total forward map knots from latent a to raw Y_{k,s}: u_tot = u_fit_s + delta_0[s]
        u_tot_s = u_fit_s + float(delta_0[s])
        sl_s = _pchip_clamped_slopes(a_s, u_tot_s, eta_max=eta_f) if interp_mode == "pchip" else None
        Y_norm[:, s] = _invert_monotone_forward_map(Y[:, s], a_s, u_tot_s, interp=interp_mode, slopes=sl_s)
        knots_a_per_run.append(a_s)
        mapped_knots_u.append(u_tot_s)
        slopes_per_run.append(sl_s)

    if not return_details:
        return Y_norm
    return {
        "normalized_log2": Y_norm,
        "knots_a": a_knots,
        "knots_a_per_run": knots_a_per_run,
        "mapped_knots_u": mapped_knots_u,
        "slopes_per_run": slopes_per_run,
        "delta_0": delta_0,
        "bin_shifts": m_tilde,
        "bin_weights": w_mat,
        "kappa_mode_per_bin": kappa_bins,
        "min_kappa_mode_obs": min_kappa_obs,
        "preflight_locked": False,
        "gamma_scale_recommended": 0.02,
        "eta_max": eta_f,
        "interp": interp_mode,
    }


def _apply_drift_map_to_matrix(Y_target: np.ndarray, drift_details: dict[str, Any]) -> np.ndarray:
    """Apply a fitted forward drift map's exact inverse g_s^{-1} to a precursor or protein matrix."""
    Y = np.asarray(Y_target, dtype=np.float64)
    P, N = Y.shape
    out = np.full((P, N), np.nan, dtype=np.float64)
    if drift_details.get("preflight_locked", False):
        d0 = np.asarray(drift_details["delta_0"], dtype=np.float64)
        return Y - d0[None, :]
    interp_mode = str(drift_details.get("interp", "linear"))
    ka_list = drift_details["knots_a_per_run"]
    ku_list = drift_details["mapped_knots_u"]
    sl_list = drift_details["slopes_per_run"]
    d0 = np.asarray(drift_details["delta_0"], dtype=np.float64)
    for s in range(N):
        a_s = ka_list[s]
        u_s = ku_list[s]
        if a_s.size >= 2:
            out[:, s] = _invert_monotone_forward_map(Y[:, s], a_s, u_s, interp=interp_mode, slopes=sl_list[s])
        else:
            out[:, s] = Y[:, s] - float(d0[s])
    return out


def _estimate_precursor_variance_weights(
    Y_prec: np.ndarray,
    prot_offsets: np.ndarray,
    row_order: np.ndarray,
    mu_prelim: np.ndarray,
    df_pep_prelim: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Label-blind fixed-baseline (a_{gk}) PAVA-LOWESS precursor variance trend & weights (Spec 02.2.2).

    Evaluates reliability weights strictly at each precursor's fixed median baseline ``a_{gk}``
    (never at single noisy observations ``Y_{gki}``), returning ``(omega_gk, v_pep_hat)`` of shape ``(P,)``.
    """
    P, N = Y_prec.shape
    G = int(prot_offsets.size - 1)
    if P == 0 or N <= 1 or G == 0:
        return np.ones(P, dtype=np.float64), np.ones(P, dtype=np.float64)

    obs = np.isfinite(Y_prec)
    # Map every precursor row back to its protein index
    prot_of_row = np.empty(P, dtype=np.int64)
    counts = np.diff(prot_offsets)
    prot_of_row[row_order] = np.repeat(np.arange(G, dtype=np.int64), counts)

    # Fixed precursor baseline a_{gk} = median_{i: R_{gki}=1} Y_{gki}
    a_gk = np.full(P, np.nan, dtype=np.float64)
    has_obs = np.any(obs, axis=1)
    if np.any(has_obs):
        a_gk[has_obs] = _safe_nanmedian_axis(Y_prec[has_obs], axis=1)

    # Preliminary centered precursor residuals r_{gki}^{(0)} = Y_{gki} - alpha_{gk}^{(0)} - mu_{gi}^{(0)}
    mu_row = mu_prelim[prot_of_row]
    both_fin = obs & np.isfinite(mu_row)
    diff = np.where(both_fin, Y_prec - mu_row, np.nan)
    n_both = np.sum(both_fin, axis=1)
    has_2 = n_both >= 2
    alpha_0 = np.full(P, np.nan, dtype=np.float64)
    if np.any(has_2):
        alpha_0[has_2] = _safe_nanmedian_axis(diff[has_2], axis=1)
    resid = np.where(both_fin & np.isfinite(alpha_0)[:, None], diff - alpha_0[:, None], 0.0)
    ss_k = np.sum(resid * resid, axis=1)

    # DF-adjusted per-precursor variance estimate on proteins with df_pep >= 2
    df_row = df_pep_prelim[prot_of_row]
    # Per-protein total observed cells for DF correction factor n_obs_g / df_pep_g
    n_obs_g = np.bincount(prot_of_row, weights=n_both.astype(np.float64), minlength=G)
    df_scale_row = np.where(df_row >= 2.0, n_obs_g[prot_of_row] / np.maximum(df_row, 1.0), 1.0)
    fit_m = has_2 & (df_row >= 2.0) & np.isfinite(a_gk) & (ss_k > 1e-12)

    if int(np.sum(fit_m)) < 30:
        return np.ones(P, dtype=np.float64), np.ones(P, dtype=np.float64)

    v_raw = (ss_k[fit_m] / np.maximum(n_both[fit_m].astype(np.float64) - 1.0, 1.0)) * df_scale_row[fit_m]
    log_v_raw = np.log(np.maximum(v_raw, 1e-8))
    a_fit = a_gk[fit_m]

    # LOWESS trend on log variance + PAVA monotone non-increasing projection on sorted unique grid
    low_fit = _lowess_1d_trend(a_fit, log_v_raw, frac=0.35, n_grid=64)
    ord_a = np.argsort(a_fit, kind="mergesort")
    a_sorted = a_fit[ord_a]
    low_sorted = low_fit[ord_a]
    # Bin onto 64-point monotone PAVA grid for fast exact interpolation
    n_g = min(64, int(a_sorted.size))
    edges = np.linspace(0, a_sorted.size, n_g + 1, dtype=np.int64)
    gx_list: list[float] = []
    gy_list: list[float] = []
    gw_list: list[float] = []
    for bi in range(n_g):
        i0, i1 = int(edges[bi]), int(edges[bi + 1])
        if i1 <= i0:
            continue
        gx_list.append(float(np.median(a_sorted[i0:i1])))
        gy_list.append(float(np.mean(low_sorted[i0:i1])))
        gw_list.append(float(i1 - i0))
    gx = np.asarray(gx_list, dtype=np.float64)
    gy_pava = _pava_nonincreasing(np.asarray(gy_list, dtype=np.float64), np.asarray(gw_list, dtype=np.float64))

    # Evaluate v_pep_hat(a_{gk}) at fixed baseline a_{gk} for every precursor
    med_lv = float(np.median(gy_pava))
    log_v_hat = np.full(P, med_lv, dtype=np.float64)
    fin_a = np.isfinite(a_gk)
    if np.any(fin_a) and gx.size >= 2:
        log_v_hat[fin_a] = np.interp(a_gk[fin_a], gx, gy_pava)
    v_pep_hat = np.maximum(np.exp(np.clip(log_v_hat, -14.0, 20.0)), 1e-6)

    # Normalize weights within each protein so median_{k' in K_g} omega_{gk'} == 1, clipped to [0.20, 5.0]
    omega = np.ones(P, dtype=np.float64)
    for g in range(G):
        r0, r1 = int(prot_offsets[g]), int(prot_offsets[g + 1])
        if r1 - r0 <= 1:
            continue
        rows_g = row_order[r0:r1]
        vg = v_pep_hat[rows_g]
        v_med = float(np.median(vg))
        omega[rows_g] = np.clip(v_med / np.maximum(vg, 1e-6), 0.20, 5.0)
    return omega, v_pep_hat


def _fit_run_detection_curves(
    Y: np.ndarray,
    *,
    link: str = "probit",
    p_mcar: float | str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Strictly label-blind run-specific probabilistic detection curve d_s(y) (Spec 02.2.3).

    Fits ``d_s(y) = (1 - pi_{0,s}) * G_link(alpha_s + beta_s * y)`` via 1D monotone IRLS
    of ``R_{gs}`` on leave-one-run-out observed protein abundance ``y_{g,-s}`` with
    Carbon's guarded slope bounds ``beta_s in [0.25 / max(IQR, 0.1), 8.0 / max(MAD, 0.05)]``.
    Returns ``(pi0_s, alpha_s, beta_s, pi0_global)``.
    """
    obs = np.isfinite(Y)
    G, N = Y.shape
    if G == 0 or N == 0 or not np.any(obs):
        pi0_val = 0.01 if isinstance(p_mcar, str) else float(p_mcar)
        return (
            np.full(N, pi0_val, dtype=np.float64),
            np.zeros(N, dtype=np.float64),
            np.ones(N, dtype=np.float64),
            pi0_val,
        )

    n_obs_row = np.sum(obs, axis=1)
    has_obs = n_obs_row > 0
    # Canonical C-contiguous row-sorted summation guarantees 0-ULP run-permutation invariance
    Y_sorted_f = np.ascontiguousarray(np.sort(np.where(obs, Y, np.inf), axis=1))
    sum_sorted = np.sum(np.ascontiguousarray(np.where(np.isfinite(Y_sorted_f), Y_sorted_f, 0.0)), axis=1)
    mean_y = np.divide(
        sum_sorted,
        np.maximum(n_obs_row, 1),
        out=np.full(G, np.nan, dtype=np.float64),
        where=has_obs,
    )
    fin_m = has_obs & np.isfinite(mean_y)

    if isinstance(p_mcar, str):
        # Strictly label-blind top-25% MCAR estimation: restrict candidate pool to features
        # observed in > N/2 runs (when >= 20 such features exist) so one-arm-only MNAR DE
        # proteins cannot masquerade as high-abundance MCAR dropouts.
        # Retain entire tied boundary blocks (q75 - tol_q) for strict permutation invariance.
        cand_mcar = fin_m & (n_obs_row > (N // 2))
        pool_mcar = cand_mcar if int(np.sum(cand_mcar)) >= 20 else fin_m
        if np.any(pool_mcar):
            q75 = float(np.quantile(mean_y[pool_mcar], 0.75))
            tol_q = 1e-12 * max(1.0, abs(q75))
            top25 = pool_mcar & (mean_y >= q75 - tol_q)
            pi0_glob = float(np.clip(1.0 - float(np.mean(obs[top25])), 1e-4, 0.50))
            n_top = int(np.sum(top25))
            pi0_s = np.empty(N, dtype=np.float64)
            for s in range(N):
                n_miss_top = float(np.sum(~obs[top25, s]))
                pi0_s[s] = float(np.clip((n_miss_top + 10.0 * pi0_glob) / (float(n_top) + 10.0), 1e-4, 0.50))
        else:
            pi0_glob = 1e-2
            pi0_s = np.full(N, pi0_glob, dtype=np.float64)
    else:
        pi0_glob = float(np.clip(float(p_mcar), 1e-6, 0.50))
        pi0_s = np.full(N, pi0_glob, dtype=np.float64)

    y_all_obs = Y[obs]
    y_med_all = float(np.median(y_all_obs))
    iqr_y = max(float(np.quantile(y_all_obs, 0.75) - np.quantile(y_all_obs, 0.25)), 0.1)
    mad_y = max(1.4826 * float(np.median(np.abs(y_all_obs - y_med_all))), 0.05)
    beta_lo = 0.25 / iqr_y
    beta_hi = 8.0 / mad_y
    q05_glob = float(np.quantile(y_all_obs, 0.05))

    try:
        from ..native_backend import norm_sf_native as _norm_sf_nat_fn
        _has_core_norm_sf = has_core_symbol("quickmaffs_norm_sf_f64")
    except Exception:
        _norm_sf_nat_fn = None
        _has_core_norm_sf = False

    def _fit_1d_irls(yv: np.ndarray, rv: np.ndarray, pi0_val: float) -> tuple[float, float]:
        if yv.size < 4 or not np.any(rv < 0.5) or not np.any(rv > 0.5):
            b_def = float(np.clip(1.0 / iqr_y, beta_lo, beta_hi))
            return -b_def * q05_glob, b_def
        # Canonical lexsort guarantees 0-ULP invariance under run and feature permutations
        ord_canon = np.lexsort((rv, yv))
        yv = yv[ord_canon]
        rv = rv[ord_canon]
        y_med = float(np.median(yv))
        y_sc = max(float(np.quantile(yv, 0.75) - np.quantile(yv, 0.25)), 0.1)
        z_y = (yv - y_med) / y_sc
        a_p = 0.0
        b_p = float(np.clip(1.0, beta_lo * y_sc, beta_hi * y_sc))
        is_probit = link == "probit"
        for _ in range(30):
            eta = np.clip(a_p + b_p * z_y, -12.0, 12.0)
            if is_probit:
                gp_v = _INV_SQRT_2PI * np.exp(-0.5 * eta * eta)
                if _has_core_norm_sf and _norm_sf_nat_fn is not None:
                    g_v = _norm_sf_nat_fn(-eta, n_threads=1)
                else:
                    g_v = np.asarray(_norm_sf_special(-eta), dtype=np.float64)
            else:
                g_v = _sigmoid_vec(eta)
                gp_v = g_v * (1.0 - g_v)
            d = (1.0 - pi0_val) * g_v
            p_m = np.maximum(1.0 - d, 1e-15)
            g_eta = np.where(
                rv > 0.5,
                gp_v / np.maximum(g_v, 1e-15),
                -(1.0 - pi0_val) * gp_v / p_m,
            )
            w_eta = np.where(
                rv > 0.5,
                (gp_v * gp_v) / np.maximum(g_v * (1.0 - g_v), 1e-12),
                (((1.0 - pi0_val) * gp_v) ** 2) / np.maximum(p_m * d, 1e-12),
            )
            w_eta = np.clip(w_eta, 1e-6, 10.0)
            g0 = float(np.sum(g_eta))
            g1 = float(np.sum(g_eta * z_y))
            h00 = float(np.sum(w_eta)) + 1e-3
            h01 = float(np.sum(w_eta * z_y))
            h11 = float(np.sum(w_eta * z_y * z_y)) + 1e-3
            det_h = h00 * h11 - h01 * h01
            if det_h <= 1e-15:
                break
            da = float(np.clip((h11 * g0 - h01 * g1) / det_h, -2.0, 2.0))
            db = float(np.clip((-h01 * g0 + h00 * g1) / det_h, -2.0, 2.0))
            a_p += da
            b_p = float(np.clip(b_p + db, beta_lo * y_sc, beta_hi * y_sc))
            if max(abs(da), abs(db)) < 1e-7:
                break
        beta_v = float(np.clip(b_p / y_sc, beta_lo, beta_hi))
        alpha_v = a_p - beta_v * y_med
        return float(alpha_v), float(beta_v)

    sum_all = sum_sorted
    y_loo_list: list[np.ndarray] = []
    r_loo_list: list[np.ndarray] = []
    ys_pool: list[np.ndarray] = []
    rs_pool: list[np.ndarray] = []
    for s in range(N):
        cnt_o = n_obs_row - obs[:, s].astype(np.int64)
        ok_g = cnt_o >= 1
        if np.any(ok_g):
            y_loo = (sum_all[ok_g] - np.where(obs[ok_g, s], Y[ok_g, s], 0.0)) / cnt_o[ok_g].astype(np.float64)
            r_loo = obs[ok_g, s].astype(np.float64)
        else:
            y_loo = np.empty(0, dtype=np.float64)
            r_loo = np.empty(0, dtype=np.float64)
        y_loo_list.append(y_loo)
        r_loo_list.append(r_loo)
        if y_loo.size > 0:
            ys_pool.append(y_loo)
            rs_pool.append(r_loo)

    if ys_pool:
        a_glob, b_glob = _fit_1d_irls(np.concatenate(ys_pool), np.concatenate(rs_pool), pi0_glob)
    else:
        b_glob = float(np.clip(1.0 / iqr_y, beta_lo, beta_hi))
        a_glob = -b_glob * q05_glob

    alpha_s = np.empty(N, dtype=np.float64)
    beta_s = np.empty(N, dtype=np.float64)
    for s in range(N):
        rv = r_loo_list[s]
        if int(np.sum(rv < 0.5)) >= 15 and int(np.sum(rv > 0.5)) >= 15:
            alpha_s[s], beta_s[s] = _fit_1d_irls(y_loo_list[s], rv, float(pi0_s[s]))
        else:
            alpha_s[s] = a_glob
            beta_s[s] = b_glob
    return pi0_s, alpha_s, beta_s, pi0_glob


_GL64_NODES, _GL64_WEIGHTS = np.polynomial.legendre.leggauss(64)


def _eval_gh_mnar_mix(
    mu_v: np.ndarray,
    sig_v: np.ndarray,
    alp_v: np.ndarray,
    bet_v: np.ndarray,
    pi0_v: np.ndarray,
    *,
    link: str = "probit",
    backend: str = "auto",
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate log[pi0_s + (1 - pi0_s) * int (1 - G(alpha_s + beta_s * y)) N(y; mu, sigma^2) dy]
    and its exact analytical d/d(mu).

    Uses the exact analytical closed-form probit convolution for ALL probit slopes, and
    retains 16-point Gauss-Hermite quadrature (plus 64-pt Gauss-Legendre + analytical tails
    when ``beta * sigma > 1.2``) for the logistic link.
    """
    if link == "probit":
        zero_b = bet_v == 0.0
        bs = np.where(zero_b, 0.0, bet_v * sig_v)
        d = np.hypot(1.0, bs)
        b_til = np.where(zero_b, 0.0, bet_v / d)
        z_sh = np.where(zero_b, -alp_v, -(alp_v / d + b_til * mu_v))
        ll_mn = _norm_log_cdf(z_sh)
        dm_mn = np.where(zero_b, 0.0, -b_til * _inv_mills_lower(z_sh))
    else:
        gh = gh_mnar_loglik_eval(
            mu_v,
            sig_v,
            alp_v,
            bet_v,
            link=link,
            p_mcar=0.0,
            n_threads=n_threads,
            backend=backend,
        )
        ll_mn = gh["loglik"]
        dm_mn = gh["d_mu"]

        # For sharp logistic detection regimes (beta * sigma > 1.2), prevent GH-16 node aliasing:
        # split around transition y0 = -alpha/beta using 64-pt Gauss-Legendre + exact normal tails
        bs = bet_v * sig_v
        sharp = np.isfinite(bs) & (bs > 1.2)
        if np.any(sharp):
            ll_mn = ll_mn.copy()
            dm_mn = dm_mn.copy()
            for idx_s in np.flatnonzero(sharp):
                mu_i = float(mu_v[idx_s])
                sig_i = max(float(sig_v[idx_s]), 1e-12)
                alp_i = float(alp_v[idx_s])
                bet_i = max(float(bet_v[idx_s]), 1e-12)
                y0_i = -alp_i / bet_i
                half_w = 20.0 / bet_i
                y_lo = y0_i - half_w
                y_hi = y0_i + half_w
                # Exact lower tail over (-inf, y_lo]
                z_lo = (y_lo - mu_i) / sig_i
                log_tail_lo = float(_norm_log_cdf(np.array([z_lo]))[0])
                # 64-pt Gauss-Legendre over [y_lo, y_hi]
                ys = 0.5 * (y_hi + y_lo) + 0.5 * (y_hi - y_lo) * _GL64_NODES
                jac = 0.5 * (y_hi - y_lo)
                z_q = (ys - mu_i) / sig_i
                log_phi = -0.5 * z_q * z_q - math.log(sig_i) - 0.5 * math.log(2.0 * math.pi)
                phi_q = np.where(log_phi > -700.0, np.exp(np.maximum(log_phi, -700.0)), 0.0)
                eta_q = alp_i + bet_i * ys
                one_minus_g = _sigmoid_vec(-eta_q)
                g_q = _sigmoid_vec(eta_q)
                gp_q = g_q * one_minus_g
                p_mid = float(jac * np.sum(_GL64_WEIGHTS * one_minus_g * phi_q))
                dp_mid = float(np.sum(_GL64_WEIGHTS * (bet_i * gp_q) * phi_q))
                log_p_mid = math.log(p_mid) if p_mid > 0.0 else -math.inf
                # Exact closed-form upper tail over (y_hi, +inf): 1 - sigmoid(a + b y) ~ exp(-(a + b y))
                z_up = (mu_i - bet_i * sig_i * sig_i - y_hi) / sig_i
                lc_up = float(_norm_log_cdf(np.array([z_up]))[0])
                log_tail_up = -alp_i - bet_i * mu_i + 0.5 * (bet_i * sig_i) ** 2 + lc_up
                log_tot = float(np.logaddexp(np.logaddexp(log_tail_lo, log_p_mid), log_tail_up))
                if math.isfinite(log_tot) and log_tot > -1e300:
                    ll_mn[idx_s] = log_tot
                    w_mid = math.exp(max(log_p_mid - log_tot, -745.0)) if math.isfinite(log_p_mid) else 0.0
                    w_up = math.exp(max(log_tail_up - log_tot, -745.0)) if math.isfinite(log_tail_up) else 0.0
                    term_mid = (w_mid * (-jac * dp_mid / p_mid)) if p_mid > 0.0 else 0.0
                    dm_mn[idx_s] = term_mid - bet_i * w_up
                else:
                    z_eff = (y0_i - mu_i) / sig_i
                    ll_mn[idx_s] = float(_norm_log_cdf(np.array([z_eff]))[0])
                    dm_mn[idx_s] = -float(_inv_mills_lower(np.array([z_eff]))[0]) / sig_i

    pos_p = pi0_v > 0.0
    if not np.any(pos_p):
        return ll_mn, dm_mn
    log_p = np.where(pos_p, np.log(np.maximum(pi0_v, 1e-300)), -np.inf)
    log_1mp = np.where(pos_p, np.log1p(-np.minimum(pi0_v, 1.0 - 1e-15)), 0.0)
    log_mnar = log_1mp + ll_mn
    log_mix = np.logaddexp(log_p, log_mnar)
    w_mnar = np.where(
        np.isfinite(log_mix) & np.isfinite(log_mnar),
        np.exp(np.clip(log_mnar - log_mix, -700.0, 0.0)),
        0.0,
    )
    return log_mix, w_mnar * dm_mn


def _fit_gh_mnar_protein_row(
    y_row: np.ndarray,
    Q_null: np.ndarray,
    v_c: np.ndarray,
    sigma_runs: np.ndarray,
    alpha_s: np.ndarray,
    beta_s: np.ndarray,
    pi0_s: np.ndarray,
    *,
    disconnected_mask: np.ndarray | None = None,
    c_huber_eff: float = math.inf,
    tau_beta: float = 6.0,
    link: str = "probit",
    max_iter: int = 40,
    tol: float = 1e-7,
    backend: str = "auto",
) -> tuple[float, float, float, float, np.ndarray, bool]:
    """Fit joint GH-16 MNAR composite quasi-likelihood under H0 and H1 for one protein (Spec 02.2.3).

    Returns ``(delta_hat, f_lrt, ll_null, ll_full, null_run_scores, converged)``.
    ``null_run_scores`` has shape ``(N,)`` with finite per-run null-model score derivatives
    ``d(ell_s)/d(mu_s)`` evaluated at ``mu_hat^(0)`` (zero on inactive/disconnected runs).
    """
    N = int(y_row.size)
    obs = np.isfinite(y_row)
    if disconnected_mask is not None:
        obs = obs & (~disconnected_mask)
        miss = (~np.isfinite(y_row)) & (~disconnected_mask)
    else:
        miss = ~obs

    # Prune nuisance directions unsupported by observed runs (full_matrices=True captures right nullspace
    # even when n_obs < r_null, e.g. 2 observed runs across a 3-stratum design!)
    if Q_null.shape[1] > 0:
        Qn_obs = Q_null[obs]
        r_n = int(Q_null.shape[1])
        _, s_q, vt_q = np.linalg.svd(Qn_obs, full_matrices=True)
        s_max = float(s_q[0]) if s_q.size > 0 else 0.0
        keep_q = np.zeros(r_n, dtype=bool)
        if s_q.size > 0:
            keep_q[: s_q.size] = s_q > 1e-10 * max(s_max, 1.0)
        if not np.all(keep_q):
            null_dirs = vt_q[~keep_q]
            unobs_proj = Q_null @ null_dirs.T
            active_run = np.sum(unobs_proj * unobs_proj, axis=1) < 1e-8
            Qn_act = Q_null @ vt_q[keep_q].T if np.any(keep_q) else np.empty((N, 0), dtype=np.float64)
        else:
            active_run = np.ones(N, dtype=bool)
            Qn_act = Q_null
    else:
        active_run = np.ones(N, dtype=bool)
        Qn_act = Q_null

    obs_a = obs & active_run
    miss_a = miss & active_run
    if int(np.sum(obs_a)) < 2:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(N, dtype=np.float64), False

    # Verify contrast is active on active_run
    vc_act = v_c[active_run]
    if float(np.max(np.abs(vc_act))) <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(N, dtype=np.float64), False

    r0 = int(Qn_act.shape[1])
    X_full = np.column_stack([Qn_act, v_c]) if r0 > 0 else v_c[:, None]
    sig_o = np.maximum(sigma_runs[obs_a], 1e-4)
    inv_so = 1.0 / sig_o
    inv_so2 = inv_so * inv_so
    inv_t2 = 1.0 / (float(tau_beta) * float(tau_beta))
    use_huber = math.isfinite(c_huber_eff)
    k2 = _huber_kappa2(c_huber_eff) if use_huber else 1.0

    has_miss = bool(np.any(miss_a))
    if has_miss:
        sig_m = np.maximum(sigma_runs[miss_a], 1e-4)
        alp_m = alpha_s[miss_a]
        bet_m = beta_s[miss_a]
        pi0_m = pi0_s[miss_a]
    else:
        sig_m = np.empty(0, dtype=np.float64)
        alp_m = sig_m
        bet_m = sig_m
        pi0_m = sig_m

    def _eval_obj(par: np.ndarray, fixed_delta: bool) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        if fixed_delta:
            mu = (Qn_act @ par) if r0 > 0 else np.zeros(N, dtype=np.float64)
            delta = 0.0
            X_cur = Qn_act
        else:
            mu = X_full @ par
            delta = float(par[-1])
            X_cur = X_full

        u_obs = (y_row[obs_a] - mu[obs_a]) * inv_so
        if use_huber:
            au = np.abs(u_obs)
            rho = np.where(au <= c_huber_eff, 0.5 * u_obs * u_obs, c_huber_eff * (au - 0.5 * c_huber_eff))
            psi = np.clip(u_obs, -c_huber_eff, c_huber_eff)
            w_h = np.where(au <= c_huber_eff, 1.0, c_huber_eff / np.maximum(au, 1e-12))
            ll = -float(np.sum(rho)) / k2 - 0.5 * inv_t2 * delta * delta
            g_obs = (psi * inv_so) / k2
            w_obs = (w_h * inv_so2) / k2
        else:
            ll = -0.5 * float(np.dot(u_obs, u_obs)) - 0.5 * inv_t2 * delta * delta
            g_obs = u_obs * inv_so
            w_obs = inv_so2

        g_mu = np.zeros(N, dtype=np.float64)
        w_mu = np.zeros(N, dtype=np.float64)
        g_mu[obs_a] = g_obs
        w_mu[obs_a] = w_obs
        if has_miss:
            lm, dm = _eval_gh_mnar_mix(
                mu[miss_a], sig_m, alp_m, bet_m, pi0_m, link=link, backend=backend
            )
            ll += float(np.sum(lm))
            g_mu[miss_a] = dm
            eps_c = 1e-4
            _, dm_p = _eval_gh_mnar_mix(
                mu[miss_a] + eps_c, sig_m, alp_m, bet_m, pi0_m, link=link, backend=backend
            )
            w_mu[miss_a] = np.maximum(-(dm_p - dm) / eps_c, 0.0) + 1e-4

        grad = X_cur.T @ g_mu
        H = X_cur.T @ (w_mu[:, None] * X_cur)
        if not fixed_delta:
            grad[-1] -= delta * inv_t2
            H[-1, -1] += inv_t2
        return ll, grad, H, g_mu

    def _solve_nr(par0: np.ndarray, fixed_delta: bool) -> tuple[np.ndarray, float, np.ndarray, bool]:
        par = par0.copy()
        if par.size == 0:
            ll0, _, _, gm0 = _eval_obj(par, fixed_delta)
            return par, ll0, gm0, math.isfinite(ll0)
        conv = False
        ll_cur, grad, H, g_mu = _eval_obj(par, fixed_delta)
        if not math.isfinite(ll_cur):
            return par, ll_cur, g_mu, False
        dim = int(par.size)
        eye_d = np.eye(dim, dtype=np.float64)
        for _ in range(int(max_iter)):
            max_grad = float(np.max(np.abs(grad)))
            if not math.isfinite(max_grad):
                break
            if max_grad <= tol:
                conv = True
                break
            H_reg = 0.5 * (H + H.T) + 1e-6 * eye_d
            try:
                step = np.linalg.solve(H_reg, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H_reg, grad, rcond=None)[0]
            if not np.all(np.isfinite(step)):
                break
            mx_unclamped = float(np.max(np.abs(step)))
            dir_deriv = float(np.dot(grad, step))
            if mx_unclamped < tol:
                conv = True
                break
            mx = mx_unclamped
            if mx > 2.5:
                step = step * (2.5 / mx)
                mx = 2.5
            al = 1.0
            moved = False
            ll_tol = 1e-12 * max(1.0, abs(ll_cur))
            while al >= 1e-8:
                par_try = par + al * step
                ll_try, g_try, H_try, gm_try = _eval_obj(par_try, fixed_delta)
                if math.isfinite(ll_try) and ll_try >= ll_cur - ll_tol:
                    par = par_try
                    ll_cur, grad, H, g_mu = ll_try, g_try, H_try, gm_try
                    moved = True
                    break
                al *= 0.5
            if not moved:
                max_h_diag = max(1.0, float(np.max(np.abs(np.diag(H)))))
                if max_grad <= 1e-6 * max_h_diag or dir_deriv <= 1e-12 * max_h_diag or mx_unclamped <= max(tol, 1e-7):
                    conv = True
                break
            if al * mx < tol:
                mg_new = float(np.max(np.abs(grad)))
                max_h_new = max(1.0, float(np.max(np.abs(np.diag(H)))))
                if mg_new <= 1e-5 * max_h_new or mx_unclamped < 10.0 * tol:
                    conv = True
                    break
        if (not conv) and math.isfinite(ll_cur):
            mg_fin = float(np.max(np.abs(grad)))
            max_h_fin = max(1.0, float(np.max(np.abs(np.diag(H)))))
            if math.isfinite(mg_fin) and mg_fin <= 1e-6 * max_h_fin:
                conv = True
        return par, ll_cur, g_mu, conv

    # Precision-weighted WLS start for H0 (matches native quickmaffs_gh_mnar_newton_f64)
    if r0 > 0:
        g0_ols = np.linalg.lstsq(Qn_act[obs_a] * inv_so[:, None], y_row[obs_a] * inv_so, rcond=None)[0]
    else:
        g0_ols = np.empty(0, dtype=np.float64)

    # Multi-start H0 optimization when missing runs exist so H0 cannot get trapped on an MCAR plateau
    h0_starts: list[np.ndarray] = [g0_ols]
    y_lod_med = 0.0
    sig_med_m = 0.0
    if has_miss:
        lod_m = -alp_m / np.maximum(bet_m, 1e-6)
        y_lod_med = float(np.median(lod_m))
        y_lod_min = float(np.min(lod_m))
        y_lod_max = float(np.max(lod_m))
        sig_med_m = float(np.median(sig_m))
        if r0 > 0:
            y_obs_min = float(np.min(y_row[obs_a]))
            y_obs_mean = float(np.mean(y_row[obs_a]))
            act_all = obs_a | miss_a
            Qn_all = Qn_act[act_all]

            def _proj_h0(target_vec: np.ndarray) -> np.ndarray | None:
                cand = np.linalg.lstsq(Qn_all, target_vec, rcond=None)[0]
                return cand if np.all(np.isfinite(cand)) else None

            n_act_all = int(np.sum(act_all))
            for c_val in (
                y_lod_med,
                0.5 * (y_obs_mean + y_lod_med),
                min(y_obs_min, y_lod_min) - 2.0 * sig_med_m,
            ):
                p_c = _proj_h0(np.full(n_act_all, c_val, dtype=np.float64))
                if p_c is not None:
                    h0_starts.append(p_c)
            y_pseudo_h0 = np.where(obs_a, y_row, y_lod_med - 2.0 * sig_med_m)[act_all]
            p_ps = _proj_h0(y_pseudo_h0)
            if p_ps is not None:
                h0_starts.append(p_ps)
            if y_lod_min < y_lod_med - 0.5 * sig_med_m:
                p_lo = _proj_h0(np.full(n_act_all, y_lod_min, dtype=np.float64))
                if p_lo is not None:
                    h0_starts.append(p_lo)
            if y_lod_max > y_lod_med + 0.5 * sig_med_m:
                p_hi = _proj_h0(np.full(n_act_all, y_lod_max, dtype=np.float64))
                if p_hi is not None:
                    h0_starts.append(p_hi)

    g0_hat = g0_ols
    ll_null = -math.inf
    g_mu_null = np.zeros(N, dtype=np.float64)
    conv_null = False
    for st0 in h0_starts:
        gh_c, ll0_c, gm0_c, ok0_c = _solve_nr(st0, fixed_delta=True)
        if not math.isfinite(ll0_c):
            continue
        tie_tol = 1e-12 * max(1.0, abs(ll_null if math.isfinite(ll_null) else ll0_c))
        if (not math.isfinite(ll_null)) or ll0_c > ll_null + tie_tol or (abs(ll0_c - ll_null) <= tie_tol and ok0_c and (not conv_null)):
            g0_hat, ll_null, g_mu_null, conv_null = gh_c, ll0_c, gm0_c, ok0_c

    if not math.isfinite(ll_null):
        return 0.0, 0.0, 0.0, 0.0, np.zeros(N, dtype=np.float64), False

    # Multi-start H1 optimization guaranteeing ll_full >= ll_null
    starts: list[np.ndarray] = [np.append(g0_hat, 0.0)]
    if r0 > 0 and has_miss and float(np.max(np.abs(g0_ols - g0_hat))) > 1e-6:
        starts.append(np.append(g0_ols, 0.0))
    pos_vc = obs_a & (v_c > 1e-12)
    neg_vc = obs_a & (v_c < -1e-12)
    if np.any(pos_vc) and np.any(neg_vc):
        p_ols = np.linalg.lstsq(X_full[obs_a], y_row[obs_a], rcond=None)[0]
        if np.all(np.isfinite(p_ols)):
            p_ols[-1] = float(np.clip(p_ols[-1], -2.0 * tau_beta, 2.0 * tau_beta))
            starts.append(p_ols)
    else:
        sgn = 1.0 if float(np.sum(v_c[obs_a])) >= 0.0 else -1.0
        starts.append(np.append(g0_hat, 2.0 * sgn))
    if has_miss:
        y_lod_t = y_lod_med - 2.0 * sig_med_m
        y_pseudo = np.where(obs_a, y_row, y_lod_t)
        act_all = obs_a | miss_a
        p_lod = np.linalg.lstsq(X_full[act_all], y_pseudo[act_all], rcond=None)[0]
        if np.all(np.isfinite(p_lod)):
            p_lod[-1] = float(np.clip(p_lod[-1], -2.0 * tau_beta, 2.0 * tau_beta))
            starts.append(p_lod)

    best_ll = -math.inf
    best_par = np.append(g0_hat, 0.0)
    conv_full = False
    for st in starts:
        ph, ll_f, _, ok_f = _solve_nr(st, fixed_delta=False)
        if not math.isfinite(ll_f):
            continue
        tie_tol = 1e-12 * max(1.0, abs(best_ll if math.isfinite(best_ll) else ll_f))
        if (not math.isfinite(best_ll)) or ll_f > best_ll + tie_tol or (abs(ll_f - best_ll) <= tie_tol and ok_f and (not conv_full)):
            best_ll = ll_f
            best_par = ph
            conv_full = ok_f

    if math.isfinite(best_ll) and math.isfinite(ll_null) and best_ll < ll_null:
        best_ll = ll_null
        best_par = np.append(g0_hat, 0.0)
        conv_full = conv_null

    ok_both = bool(
        conv_null and conv_full and math.isfinite(best_ll) and math.isfinite(ll_null) and math.isfinite(float(best_par[-1]))
    )
    f_lrt = max(2.0 * (best_ll - ll_null), 0.0) if (math.isfinite(best_ll) and math.isfinite(ll_null)) else 0.0
    return float(best_par[-1]), f_lrt, ll_null, best_ll, g_mu_null, ok_both


def _fit_joint_null_scores_row(
    y_row: np.ndarray,
    Q_null: np.ndarray,
    sig_g: float,
    alpha_s: np.ndarray | None,
    beta_s: np.ndarray | None,
    pi0_s: np.ndarray | None,
    *,
    link: str = "probit",
    backend: str = "auto",
) -> np.ndarray:
    """Compute exact joint null-model per-run score derivatives d(ell_s)/d(mu_s) at mu_hat^(0).

    When missing runs are present alongside a detection curve, fits the joint observed + missing
    null MLE ``g0`` so ``Q_null^T g_mu_null = 0`` to machine precision.
    """
    N = int(y_row.size)
    og = np.isfinite(y_row)
    if int(np.sum(og)) < 1:
        return np.zeros(N, dtype=np.float64)
    sig_eff = max(float(sig_g), 1e-4)
    inv_s2 = 1.0 / (sig_eff * sig_eff)
    r0 = int(Q_null.shape[1])

    if r0 > 0:
        Qn_obs = Q_null[og]
        _, s_q, vt_q = np.linalg.svd(Qn_obs, full_matrices=True)
        s_max = float(s_q[0]) if s_q.size > 0 else 0.0
        keep_q = np.zeros(r0, dtype=bool)
        if s_q.size > 0:
            keep_q[: s_q.size] = s_q > 1e-10 * max(s_max, 1.0)
        if not np.all(keep_q):
            unobs_proj = Q_null @ vt_q[~keep_q].T
            active_run = np.sum(unobs_proj * unobs_proj, axis=1) < 1e-8
            Qn_act = Q_null @ vt_q[keep_q].T if np.any(keep_q) else np.empty((N, 0), dtype=np.float64)
        else:
            active_run = np.ones(N, dtype=bool)
            Qn_act = Q_null
    else:
        active_run = np.ones(N, dtype=bool)
        Qn_act = Q_null

    obs_a = og & active_run
    miss_a = (~og) & active_run
    r_act = int(Qn_act.shape[1])
    if r_act > 0:
        g0 = np.linalg.lstsq(Qn_act[obs_a], y_row[obs_a], rcond=None)[0]
    else:
        g0 = np.empty(0, dtype=np.float64)

    has_det = (alpha_s is not None) and (beta_s is not None) and (pi0_s is not None)
    if (not np.any(miss_a)) or (not has_det):
        mu0 = (Qn_act @ g0) if r_act > 0 else np.zeros(N, dtype=np.float64)
        g_mu = np.zeros(N, dtype=np.float64)
        g_mu[obs_a] = (y_row[obs_a] - mu0[obs_a]) * inv_s2
        return g_mu

    assert alpha_s is not None and beta_s is not None and pi0_s is not None
    sig_m = np.full(int(np.sum(miss_a)), sig_eff, dtype=np.float64)
    alp_m = alpha_s[miss_a]
    bet_m = beta_s[miss_a]
    pi0_m = pi0_s[miss_a]
    eye_r = np.eye(r_act, dtype=np.float64)

    def _eval_n(par: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        mu = (Qn_act @ par) if r_act > 0 else np.zeros(N, dtype=np.float64)
        diff_o = y_row[obs_a] - mu[obs_a]
        ll = -0.5 * float(np.dot(diff_o, diff_o)) * inv_s2
        g_mu = np.zeros(N, dtype=np.float64)
        w_mu = np.zeros(N, dtype=np.float64)
        g_mu[obs_a] = diff_o * inv_s2
        w_mu[obs_a] = inv_s2
        lm, dm = _eval_gh_mnar_mix(mu[miss_a], sig_m, alp_m, bet_m, pi0_m, link=link, backend=backend)
        ll += float(np.sum(lm))
        g_mu[miss_a] = dm
        if r_act > 0:
            eps_c = 1e-4
            _, dm_p = _eval_gh_mnar_mix(mu[miss_a] + eps_c, sig_m, alp_m, bet_m, pi0_m, link=link, backend=backend)
            w_mu[miss_a] = np.maximum(-(dm_p - dm) / eps_c, 0.0) + 1e-4
            grad = Qn_act.T @ g_mu
            H = Qn_act.T @ (w_mu[:, None] * Qn_act)
        else:
            grad = np.empty(0, dtype=np.float64)
            H = np.empty((0, 0), dtype=np.float64)
        return ll, grad, H, g_mu

    def _solve_null_one(st0: np.ndarray) -> tuple[float, np.ndarray]:
        g_cur = st0.copy()
        ll_c, grad, H, g_mu = _eval_n(g_cur)
        if r_act > 0 and math.isfinite(ll_c):
            for _ in range(35):
                if float(np.max(np.abs(grad))) <= 1e-11:
                    break
                H_r = 0.5 * (H + H.T) + 1e-8 * eye_r
                try:
                    step = np.linalg.solve(H_r, grad)
                except np.linalg.LinAlgError:
                    break
                if not np.all(np.isfinite(step)):
                    break
                mx = float(np.max(np.abs(step)))
                if mx < 1e-11:
                    break
                if mx > 2.5:
                    step = step * (2.5 / mx)
                    mx = 2.5
                al = 1.0
                moved = False
                ll_tol = 1e-12 * max(1.0, abs(ll_c))
                while al >= 1e-8:
                    g_try = g_cur + al * step
                    ll_t, gr_t, H_t, gm_t = _eval_n(g_try)
                    if math.isfinite(ll_t) and ll_t >= ll_c - ll_tol:
                        g_cur, ll_c, grad, H, g_mu = g_try, ll_t, gr_t, H_t, gm_t
                        moved = True
                        break
                    al *= 0.5
                if not moved or al * mx < 1e-11:
                    break
        return ll_c, g_mu

    null_starts: list[np.ndarray] = [g0]
    if r_act > 0:
        lod_m = -alp_m / np.maximum(bet_m, 1e-6)
        y_lod_med = float(np.median(lod_m))
        y_lod_min = float(np.min(lod_m))
        y_lod_max = float(np.max(lod_m))
        y_obs_min = float(np.min(y_row[obs_a]))
        y_obs_mean = float(np.mean(y_row[obs_a]))
        act_all = obs_a | miss_a
        Qn_all = Qn_act[act_all]
        n_act_all = int(np.sum(act_all))
        for c_val in (
            y_lod_med,
            0.5 * (y_obs_mean + y_lod_med),
            min(y_obs_min, y_lod_min) - 2.0 * sig_eff,
        ):
            cand = np.linalg.lstsq(Qn_all, np.full(n_act_all, c_val, dtype=np.float64), rcond=None)[0]
            if np.all(np.isfinite(cand)):
                null_starts.append(cand)
        y_pseudo_n = np.where(obs_a, y_row, y_lod_med - 2.0 * sig_eff)[act_all]
        cand_ps = np.linalg.lstsq(Qn_all, y_pseudo_n, rcond=None)[0]
        if np.all(np.isfinite(cand_ps)):
            null_starts.append(cand_ps)
        if y_lod_min < y_lod_med - 0.5 * sig_eff:
            cand_lo = np.linalg.lstsq(Qn_all, np.full(n_act_all, y_lod_min, dtype=np.float64), rcond=None)[0]
            if np.all(np.isfinite(cand_lo)):
                null_starts.append(cand_lo)
        if y_lod_max > y_lod_med + 0.5 * sig_eff:
            cand_hi = np.linalg.lstsq(Qn_all, np.full(n_act_all, y_lod_max, dtype=np.float64), rcond=None)[0]
            if np.all(np.isfinite(cand_hi)):
                null_starts.append(cand_hi)

    best_ll_n = -math.inf
    best_gm_n = np.zeros(N, dtype=np.float64)
    for st_n in null_starts:
        ll_n, gm_n = _solve_null_one(st_n)
        if math.isfinite(ll_n) and ll_n > best_ll_n:
            best_ll_n = ll_n
            best_gm_n = gm_n
    return best_gm_n


def build_proteomics_donor_evidence(
    Y: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    clusters: Sequence[Any] | None = None,
    null_run_scores: np.ndarray | None = None,
    sigma_per_protein: np.ndarray | None = None,
    beta_per_protein: np.ndarray | None = None,
    alpha_s: np.ndarray | None = None,
    beta_s: np.ndarray | None = None,
    pi0_s: np.ndarray | None = None,
    gh_link: str = "probit",
) -> DonorEvidence:
    """Construct a Layer 2 ``DonorEvidence`` tensor (SoA ``(P, G)``) for proteomics features.

    For unstratified two-arm designs without explicit clusters, emits ``design_type="two_arm"``
    with finite per-run null-model score contributions (combining observed residuals and
    GH-16 MNAR missingness score derivatives) and binary ``arm_labels``. For stratified,
    continuous, or plex/donor-clustered designs, emits ``design_type="signflip"`` with
    contrast-loaded, CR2-orthogonalized per-unit score contributions summing to the contrast score.
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    G, N = Y_arr.shape

    Q_full, Q_null, w_dual_u, c_q_u, c_scale = _reduce_design_invariant(X_arr, c_arr)
    is_bin, case_m, ctrl_m, strata, n_strata, c_unit = _extract_binary_strata(
        Q_full, Q_null, w_dual_u, c_q_u, c_scale
    )
    wd_n = float(np.linalg.norm(w_dual_u))
    c_unit_eff = float(c_unit) if (is_bin and abs(float(c_unit)) > 0.0) else float(c_scale)
    v_c = (w_dual_u / wd_n) * (c_unit_eff / (c_scale * wd_n))

    # Build (N, G) finite null-model per-run score derivative matrix if not supplied
    if null_run_scores is not None:
        r_mat = np.asarray(null_run_scores, dtype=np.float64)
        if r_mat.shape == (G, N):
            r_ng = r_mat.T.copy()
        elif r_mat.shape == (N, G):
            r_ng = r_mat.copy()
        else:
            raise ValueError(f"null_run_scores shape {r_mat.shape} incompatible with (G, N)=({G}, {N}).")
    else:
        obs = np.isfinite(Y_arr)
        r_ng = np.zeros((N, G), dtype=np.float64)
        has_det = (alpha_s is not None) and (beta_s is not None) and (pi0_s is not None)
        if not has_det:
            # Fast exact vectorized OLS null-score path grouped by missingness pattern
            # (eliminates O(G) per-protein Python SVDs on complete-case matrices).
            pat_groups: dict[bytes, list[int]] = {}
            n_obs_g = np.sum(obs, axis=1)
            for g in np.flatnonzero(n_obs_g >= 2):
                pat_groups.setdefault(obs[int(g)].tobytes(), []).append(int(g))
            r0 = int(Q_null.shape[1])
            for g_list in pat_groups.values():
                g_arr = np.asarray(g_list, dtype=np.intp)
                og = obs[g_list[0]]
                if r0 > 0:
                    Qn_obs = Q_null[og]
                    _, s_q, vt_q = np.linalg.svd(Qn_obs, full_matrices=(Qn_obs.shape[0] < r0))
                    s_max = float(s_q[0]) if s_q.size > 0 else 0.0
                    keep_q = np.zeros(r0, dtype=bool)
                    if s_q.size > 0:
                        keep_q[: s_q.size] = s_q > 1e-10 * max(s_max, 1.0)
                    if not np.all(keep_q):
                        unobs_proj = Q_null @ vt_q[~keep_q].T
                        active_run = np.sum(unobs_proj * unobs_proj, axis=1) < 1e-8
                        Qn_act = (
                            Q_null @ vt_q[keep_q].T
                            if np.any(keep_q)
                            else np.empty((N, 0), dtype=np.float64)
                        )
                    else:
                        active_run = np.ones(N, dtype=bool)
                        Qn_act = Q_null
                else:
                    active_run = np.ones(N, dtype=bool)
                    Qn_act = Q_null
                obs_a = og & active_run
                if not np.any(obs_a):
                    continue
                Y_sub = Y_arr[g_arr][:, obs_a]  # (K, n_a)
                if sigma_per_protein is not None:
                    sig_raw = np.asarray(sigma_per_protein, dtype=np.float64)[g_arr]
                    sig_std = np.maximum(np.std(Y_arr[g_arr][:, og], axis=1), 1e-2)
                    sig_vec = np.where(np.isfinite(sig_raw) & (sig_raw > 0.0), sig_raw, sig_std)
                else:
                    sig_vec = np.maximum(np.std(Y_arr[g_arr][:, og], axis=1), 1e-2)
                sig_eff = np.maximum(sig_vec, 1e-4)
                inv_s2 = 1.0 / (sig_eff * sig_eff)
                r_act = int(Qn_act.shape[1])
                if r_act > 0:
                    Qa_obs = Qn_act[obs_a]
                    g0_mat, _, _, _ = np.linalg.lstsq(Qa_obs, Y_sub.T, rcond=None)
                    resid_mat = Y_sub.T - (Qa_obs @ g0_mat)
                else:
                    resid_mat = Y_sub.T
                r_ng[np.ix_(obs_a, g_arr)] = resid_mat * inv_s2[None, :]
        else:
            sig_fallback_arr: np.ndarray | None = None
            if sigma_per_protein is None:
                assert alpha_s is not None and beta_s is not None and pi0_s is not None
                sig_fallback_arr = compute_gh_mnar_null_fisher_info(
                    Y_arr, alpha_s, beta_s, pi0_s, link=gh_link
                )["sigma0"]
            for g in range(G):
                og = obs[g]
                if int(np.sum(og)) < 2:
                    continue
                if sigma_per_protein is not None and math.isfinite(float(sigma_per_protein[g])) and float(sigma_per_protein[g]) > 0.0:
                    sig_g = float(sigma_per_protein[g])
                elif sig_fallback_arr is not None and math.isfinite(float(sig_fallback_arr[g])) and float(sig_fallback_arr[g]) > 0.0:
                    sig_g = float(sig_fallback_arr[g])
                else:
                    sig_g = max(float(np.std(Y_arr[g, og])), 1e-2)
                r_ng[:, g] = _fit_joint_null_scores_row(
                    Y_arr[g],
                    Q_null,
                    sig_g,
                    alpha_s,
                    beta_s,
                    pi0_s,
                    link=gh_link,
                )

    fids = tuple(f"protein_{g}" for g in range(G)) if feature_ids is None else tuple(str(f) for f in feature_ids)
    obs_mat = np.isfinite(Y_arr)

    if clusters is not None:
        uniq_cl, inv_cl = factor_ids(clusters, "clusters")
        if inv_cl.size != N:
            raise ValueError(f"clusters length ({inv_cl.size}) must match N={N}.")
        P_cl = int(uniq_cl.size)
        scores_pg = np.zeros((P_cl, G), dtype=np.float64)
        n_obs_pg = np.zeros((P_cl, G), dtype=np.int64)
        r0_cl = int(Q_null.shape[1])
        for d in range(P_cl):
            dm = inv_cl == d
            idx_d = np.flatnonzero(dm)
            nd = int(idx_d.size)
            w_d = v_c[idx_d]
            if r0_cl == 0:
                eff_w = w_d
            elif nd == 1:
                q_row = Q_null[idx_d[0]]
                h_d = float(np.dot(q_row, q_row))
                eff_w = w_d / math.sqrt(max(1.0 - h_d, 1e-4))
            else:
                # Exact thin-SVD rank-r0 identity for (I_nd - Q_d Q_d^T)^{-1/2}:
                # avoids O(nd^3) eigh and O(N^2) H0_mat on large clusters (e.g. nd=763, r0=1).
                Q_d = Q_null[idx_d]
                U_d, s_d, _ = np.linalg.svd(Q_d, full_matrices=False)
                k_m = s_d > 1e-12
                if np.any(k_m):
                    Uk = U_d[:, k_m]
                    sk = s_d[k_m]
                    delta_ev = (1.0 / np.sqrt(np.maximum(1.0 - sk * sk, 1e-4))) - 1.0
                    eff_w = w_d + ((w_d @ Uk) * delta_ev) @ Uk.T
                else:
                    eff_w = w_d
            scores_pg[d] = eff_w @ r_ng[idx_d]
            n_obs_pg[d] = np.sum(obs_mat[:, dm], axis=1)
        return DonorEvidence(
            donor_ids=tuple(str(u) for u in uniq_cl.tolist()),
            orth_scores=scores_pg,
            feature_ids=fids,
            n_obs=n_obs_pg,
            design_type="signflip",
            modality="proteomics",
            metadata={"n_runs": N, "n_strata": int(n_strata), "contrast_unit": float(c_unit_eff)},
        )

    dids = tuple(f"run_{i}" for i in range(N)) if sample_ids is None else tuple(str(s) for s in sample_ids)
    if len(dids) != N:
        raise ValueError(f"sample_ids length ({len(dids)}) must match N={N}.")
    n_obs_ng = obs_mat.T.astype(np.int64)

    if is_bin and n_strata == 1:
        arm_labels = case_m.astype(np.uint8)
        return DonorEvidence(
            donor_ids=dids,
            orth_scores=r_ng,
            feature_ids=fids,
            n_obs=n_obs_ng,
            arm_labels=arm_labels,
            design_type="two_arm",
            modality="proteomics",
            metadata={"n_runs": N, "contrast_unit": float(c_unit_eff)},
        )

    # Stratified / continuous design: signed contrast-loaded run score contributions
    h0 = np.sum(Q_null * Q_null, axis=1) if Q_null.shape[1] > 0 else np.zeros(N, dtype=np.float64)
    cr2_scale = 1.0 / np.sqrt(np.maximum(1.0 - h0, 1e-4))
    scores_ng = (v_c * cr2_scale)[:, None] * r_ng
    return DonorEvidence(
        donor_ids=dids,
        orth_scores=scores_ng,
        feature_ids=fids,
        n_obs=n_obs_ng,
        design_type="signflip",
        modality="proteomics",
        metadata={"n_runs": N, "n_strata": int(n_strata), "contrast_unit": float(c_unit_eff)},
    )


def _eval_gh_mnar_curv_py(
    mu: float,
    sig: float,
    alp: float,
    bet: float,
    pi0: float,
    *,
    link: str = "probit",
) -> float:
    """Pure-Python Spec 07.3 missing-run GH-16 curvature kappa_miss_s(mu) >= 0 (zero SciPy)."""
    if link == "probit":
        if bet == 0.0:
            return 0.0
        bs = bet * sig
        d = math.hypot(1.0, bs)
        b_til = bet / d
        z = -(alp / d + b_til * mu)
        lc = float(_norm_log_cdf(np.array([z]))[0])
        lam = float(_inv_mills_lower(np.array([z]))[0])
        if pi0 > 0.0:
            log_p = math.log(max(pi0, 1e-300))
            log_1mp = math.log1p(-min(pi0, 1.0 - 1e-15))
            log_mn = log_1mp + lc
            log_mix = float(np.logaddexp(log_p, log_mn))
            w_mn = math.exp(max(min(log_mn - log_mix, 0.0), -700.0)) if (math.isfinite(log_mix) and math.isfinite(log_mn)) else 0.0
        else:
            w_mn = 1.0
        inner = w_mn * lam + z
        if not (inner > 0.0) or not (w_mn > 0.0):
            return 0.0
        val = (b_til * b_til) * w_mn * lam * inner
        return val if (math.isfinite(val) and val > 0.0) else 0.0

    # Logistic link
    bs = bet * sig
    if math.isfinite(bs) and bs > 1.2:
        eps = 1e-4
        _, dm_p = _eval_gh_mnar_mix(
            np.array([mu + eps]), np.array([sig]), np.array([alp]), np.array([bet]), np.array([pi0]),
            link="logistic", backend="python",
        )
        _, dm_m = _eval_gh_mnar_mix(
            np.array([mu - eps]), np.array([sig]), np.array([alp]), np.array([bet]), np.array([pi0]),
            link="logistic", backend="python",
        )
        curv = -float(dm_p[0] - dm_m[0]) / (2.0 * eps)
        return curv if (math.isfinite(curv) and curv > 0.0) else 0.0

    from ..exact_inference import _GH16_LOG_W, _GH16_X

    z_nodes = (alp + bet * mu) + (bet * math.sqrt(2.0) * sig) * _GH16_X
    pk = _sigmoid_vec(z_nodes)
    om_pk = _sigmoid_vec(-z_nodes)
    log_ompk = np.where(z_nodes <= 0.0, -np.log1p(np.exp(np.minimum(z_nodes, 0.0))), -z_nodes - np.log1p(np.exp(-np.maximum(z_nodes, 0.0))))
    if pi0 > 0.0:
        log_p0 = math.log(max(pi0, 1e-300))
        log_1mp = math.log1p(-min(pi0, 1.0 - 1e-15))
        log_mk = np.logaddexp(log_p0, log_1mp + log_ompk)
    else:
        log_mk = log_ompk
    ell = _GH16_LOG_W + log_mk
    max_ell = float(np.max(ell))
    if not math.isfinite(max_ell):
        return 0.0
    w_post = np.exp(ell - max_ell)
    sw = float(np.sum(w_post))
    if not (sw > 0.0):
        return 0.0
    gam = w_post / sw
    omp = 1.0 - pi0
    mk = pi0 + omp * om_pk
    gm = np.where(mk > 1e-300, -(bet * omp * pk * om_pk) / np.maximum(mk, 1e-300), -bet * pk)
    mean_gm = float(np.dot(gam, gm))
    mean_m2 = float(np.dot(gam, gm * bet * (1.0 - 2.0 * pk)))
    curv = mean_gm * mean_gm - mean_m2
    return curv if (math.isfinite(curv) and curv > 0.0) else 0.0


def compute_gh_mnar_null_fisher_info(
    Y: np.ndarray,
    alpha_s: np.ndarray,
    beta_s: np.ndarray,
    pi0_s: np.ndarray,
    *,
    link: str = "probit",
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, Any]:
    """Spec 07.3 Strictly Label-Blind Arm-Free GH-16 Null Fisher Information I_{0,g}.

    Never accesses design matrix X or contrast c. Strictly invariant under all N! run permutations.
    Combines:
      1. Contrast-protected capped monotone-PAVA MAD baseline scale sigma_{0,g}^2.
      2. Globally bracketed 1D GH-16 null mode mu_hat_{0,g} (closed-form Y_bar when M_g empty).
      3. Exact probit closed-form / logistic GH-16 missing-run curvature kappa_{miss,s}(mu_hat_{0,g}).
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    G, N = Y_arr.shape
    alp_a = np.asarray(alpha_s, dtype=np.float64).reshape(N)
    bet_a = np.asarray(beta_s, dtype=np.float64).reshape(N)
    pi0_a = np.asarray(pi0_s, dtype=np.float64).reshape(N)

    if G == 0 or N == 0:
        return {
            "info0": np.zeros(G, dtype=np.float64),
            "mu0": np.full(G, np.nan, dtype=np.float64),
            "sigma0": np.full(G, 0.5, dtype=np.float64),
            "s0_bg2": 0.25,
        }

    obs = np.isfinite(Y_arr)
    Y_clean = np.where(obs, Y_arr, np.nan)
    n_obs_row = np.sum(obs, axis=1)
    # Canonical C-contiguous row-sorted summation guarantees 0-ULP invariance under all N! run permutations
    Y_sorted_f = np.ascontiguousarray(np.sort(np.where(obs, Y_arr, np.inf), axis=1))
    sum_sorted = np.sum(np.ascontiguousarray(np.where(np.isfinite(Y_sorted_f), Y_sorted_f, 0.0)), axis=1)
    mean_y = np.divide(
        sum_sorted,
        np.maximum(n_obs_row, 1),
        out=np.full(G, np.nan, dtype=np.float64),
        where=n_obs_row > 0,
    )

    # Step 1: Contrast-protected label-blind capped monotone-PAVA MAD baseline scale sigma_{0,g}^2
    ge4_idx = np.flatnonzero(n_obs_row >= 4)
    if ge4_idx.size >= 4:
        Y_ge4 = Y_clean[ge4_idx]
        med_g = np.nanmedian(Y_ge4, axis=1)
        mad_g = 1.4826 * np.nanmedian(np.abs(Y_ge4 - med_g[:, None]), axis=1)
        pos_mad = np.isfinite(mad_g) & (mad_g > 1e-4)
        if np.any(pos_mad):
            s0_bg2 = max(float(np.median(mad_g[pos_mad] ** 2)), 1e-4)
            v_clip = np.clip(np.where(np.isfinite(mad_g), mad_g * mad_g, s0_bg2), 0.25 * s0_bg2, 2.0 * s0_bg2)
            a_ge4 = mean_y[ge4_idx]
            ord_a = np.argsort(a_ge4, kind="mergesort")
            a_s = a_ge4[ord_a]
            v_s = v_clip[ord_a]
            # Merge tied/near-tied abundance positions (within 1e-12 rel tol) before monotone PAVA
            u_a_l: list[float] = []
            v_u_l: list[float] = []
            cnt_u_l: list[float] = []
            i_u = 0
            n_u = int(a_s.size)
            while i_u < n_u:
                a0_u = float(a_s[i_u])
                tol_u = 1e-12 * max(1.0, abs(a0_u))
                j_u = i_u + 1
                while j_u < n_u and (float(a_s[j_u]) - a0_u) <= tol_u:
                    j_u += 1
                u_a_l.append(float(np.mean(a_s[i_u:j_u])))
                v_u_l.append(float(np.mean(v_s[i_u:j_u])))
                cnt_u_l.append(float(j_u - i_u))
                i_u = j_u
            u_a = np.asarray(u_a_l, dtype=np.float64)
            v_u = np.asarray(v_u_l, dtype=np.float64)
            cnt_a = np.asarray(cnt_u_l, dtype=np.float64)
            v_pava = _pava_nonincreasing(v_u, cnt_a)
            if u_a.size >= 2:
                a_eval = np.where(np.isfinite(mean_y), np.clip(mean_y, float(u_a[0]), float(u_a[-1])), float(np.median(u_a)))
                v0_blind = np.interp(a_eval, u_a, v_pava)
            else:
                v0_blind = np.full(G, float(v_pava[0]), dtype=np.float64)
        else:
            s0_bg2 = 0.25
            v0_blind = np.full(G, s0_bg2, dtype=np.float64)
    else:
        s0_bg2 = 0.25
        v0_blind = np.full(G, s0_bg2, dtype=np.float64)

    sigma0 = np.sqrt(np.maximum(v0_blind, 1e-4))

    use_nat = (backend in ("auto", "native")) and has_exact_symbol("quickmaffs_gh_mnar_null_fisher_f64")
    if use_nat:
        mu0, info0 = gh_mnar_null_fisher_native(
            Y_arr, sigma0, alp_a, bet_a, pi0_a, link=link, n_threads=int(n_threads), backend="native"
        )
        return {"info0": info0, "mu0": mu0, "sigma0": sigma0, "s0_bg2": float(s0_bg2)}

    # Pure-Python reference implementation (matches native < 1e-12)
    y50_all = -alp_a / np.maximum(bet_a, 1e-12)
    y50_med = float(np.median(y50_all))
    min_beta_safe = max(float(np.min(bet_a)), 0.1)
    mu0 = np.full(G, np.nan, dtype=np.float64)
    info0 = np.zeros(G, dtype=np.float64)

    for g in range(G):
        og = obs[g]
        n_o = int(np.sum(og))
        if n_o < 2:
            continue
        sig_g = max(float(sigma0[g]), 1e-2)
        inv_s2 = 1.0 / (sig_g * sig_g)
        # Canonical sorted ordering guarantees 0-ULP S_N run-permutation invariance
        y_o = np.sort(Y_arr[g, og])
        y_bar = float(np.sum(y_o)) / float(n_o)
        obs_prec = float(n_o) * inv_s2
        mg = ~og
        if not np.any(mg):
            mu0[g] = y_bar
            info0[g] = obs_prec
            continue

        m_idx = np.flatnonzero(mg)
        miss_tuples = sorted(
            (float(y50_all[s]), float(alp_a[s]), float(bet_a[s]), float(pi0_a[s]))
            for s in m_idx
        )
        n_m = len(miss_tuples)
        y50_m = np.array([t[0] for t in miss_tuples], dtype=np.float64)
        alp_m = np.array([t[1] for t in miss_tuples], dtype=np.float64)
        bet_m = np.array([t[2] for t in miss_tuples], dtype=np.float64)
        pi0_m = np.array([t[3] for t in miss_tuples], dtype=np.float64)
        sig_m = np.full(n_m, sig_g, dtype=np.float64)

        y50_min_g = float(y50_m[0])
        y50_max_g = float(y50_m[-1])
        sum_beta_m = float(np.sum(bet_m))
        y_min_o = float(y_o[0])
        y_max_o = float(y_o[-1])
        mu_lo = min(y_min_o, y50_min_g) - 6.0 * sig_g - 10.0 / min_beta_safe
        mu_hi = max(y_max_o, y50_max_g) + 6.0 * sig_g + (sig_g * sig_g / float(n_o)) * sum_beta_m

        def _eval_1d_py(mu_v: float) -> tuple[float, float, float]:
            diff_o = y_o - mu_v
            ll = -0.5 * float(np.sum(diff_o * diff_o)) * inv_s2
            d1 = (y_bar - mu_v) * obs_prec
            nd2 = obs_prec
            lm, dm = _eval_gh_mnar_mix(
                np.full(n_m, mu_v, dtype=np.float64), sig_m, alp_m, bet_m, pi0_m, link=link, backend="python"
            )
            ll += float(np.sum(lm))
            d1 += float(np.sum(dm))
            for k_m in range(n_m):
                nd2 += _eval_gh_mnar_curv_py(mu_v, sig_g, float(alp_m[k_m]), float(bet_m[k_m]), float(pi0_m[k_m]), link=link)
            return ll, d1, nd2

        # Build sorted S_N-invariant candidate grid bracketing ALL individual missing-run
        # detection transitions (-alpha_s / beta_s) and MCAR-vs-MNAR switch points.
        mid_anc = 0.5 * (y_bar + y50_med)
        span_lo = min(y_min_o, y50_min_g)
        span_hi = max(y_max_o, y50_max_g)
        grid_l: list[float] = [mu_lo, mu_hi, y_bar, y_min_o, y_max_o, y50_med, mid_anc]
        g_lo = max(mu_lo, span_lo - 2.0 * sig_g)
        g_hi = min(mu_hi, span_hi + 2.0 * sig_g)
        for k_g in range(25):
            grid_l.append(g_lo + (float(k_g) / 24.0) * (g_hi - g_lo))

        uniq_tr: list[tuple[float, float, float, float]] = []
        for mt in miss_tuples:
            if not uniq_tr:
                uniq_tr.append(mt)
            else:
                prev = uniq_tr[-1]
                if (
                    abs(mt[0] - prev[0]) > 1e-9 * max(1.0, abs(mt[0]))
                    or abs(mt[2] - prev[2]) > 1e-9 * max(1.0, abs(mt[2]))
                    or abs(mt[3] - prev[3]) > 1e-9
                ):
                    uniq_tr.append(mt)
        n_ut = len(uniq_tr)
        n_pick = min(n_ut, 64)
        uniq_y50: list[float] = []
        for i_u in range(n_pick):
            idx_u = i_u if n_pick == n_ut else ((i_u * (n_ut - 1)) // (n_pick - 1))
            y50_t, _, bet_t, pi0_t = uniq_tr[idx_u]
            uniq_y50.append(y50_t)
            bs_t = bet_t * sig_g
            b_til = (bet_t / math.sqrt(1.0 + bs_t * bs_t)) if link == "probit" else bet_t
            sig_eff = 1.0 / max(b_til, 0.1)
            grid_l.extend([y50_t, y50_t - sig_eff, y50_t + sig_eff])
            if 0.0 < pi0_t < 1.0:
                delta_sw = (
                    (math.sqrt(2.0 * math.log(1.0 / max(pi0_t, 1e-12))) / max(b_til, 0.1))
                    if link == "probit"
                    else (math.log((1.0 - pi0_t) / max(pi0_t, 1e-12)) / max(bet_t, 0.1))
                )
                grid_l.extend([y50_t + 0.5 * delta_sw, y50_t + delta_sw, y50_t + 1.5 * delta_sw])
        for i_u in range(1, len(uniq_y50)):
            grid_l.append(0.5 * (uniq_y50[i_u - 1] + uniq_y50[i_u]))

        grid_clamped = sorted(min(mu_hi, max(mu_lo, v)) for v in grid_l)
        # Deduplicate relative to local scale (translation-invariant even when |mu| ~ 1e11)
        pt_tol = 1e-9 * max(sig_g, 1e-3, 1e-6 * (span_hi - span_lo))
        pts: list[float] = []
        for v in grid_clamped:
            if (not pts) or (v - pts[-1]) > pt_tol:
                pts.append(v)

        n_pts = len(pts)
        ll_pts = [0.0] * n_pts
        d1_pts = [0.0] * n_pts
        nd2_pts = [0.0] * n_pts
        best_mu = y_bar
        best_ll = -math.inf
        for k_p in range(n_pts):
            ll_p, d1_p, nd2_p = _eval_1d_py(pts[k_p])
            ll_pts[k_p], d1_pts[k_p], nd2_pts[k_p] = ll_p, d1_p, nd2_p
            if math.isfinite(ll_p) and ll_p > best_ll:
                best_ll = ll_p
                best_mu = pts[k_p]

        # Solve EVERY positive-to-negative score crossing strictly inside its bracket [pts[k], pts[k+1]]
        any_crossing = False
        for k_p in range(n_pts - 1):
            if not (math.isfinite(d1_pts[k_p]) and math.isfinite(d1_pts[k_p + 1])):
                continue
            if not (d1_pts[k_p] >= 0.0 and d1_pts[k_p + 1] <= 0.0):
                continue
            any_crossing = True
            lo_b, hi_b = pts[k_p], pts[k_p + 1]
            if ll_pts[k_p] >= ll_pts[k_p + 1]:
                mu_c, ll_c, d1_c, nd2_c = lo_b, ll_pts[k_p], d1_pts[k_p], nd2_pts[k_p]
            else:
                mu_c, ll_c, d1_c, nd2_c = hi_b, ll_pts[k_p + 1], d1_pts[k_p + 1], nd2_pts[k_p + 1]

            if abs(d1_c) > 1e-12:
                mu_m = 0.5 * (lo_b + hi_b)
                ll_m, d1_m, nd2_m = _eval_1d_py(mu_m)
                if math.isfinite(d1_m):
                    if d1_m > 0.0:
                        lo_b = mu_m
                    else:
                        hi_b = mu_m
                    mu_c, ll_c, d1_c, nd2_c = mu_m, ll_m, d1_m, nd2_m

            for _ in range(45):
                if (not math.isfinite(d1_c)) or abs(d1_c) <= 1e-12:
                    break
                if hi_b - lo_b <= max(1e-13 * max(sig_g, 1.0), 8e-16 * abs(mu_c)):
                    break
                mu_try = 0.5 * (lo_b + hi_b)
                if nd2_c > 1e-12:
                    step = float(np.clip(d1_c / nd2_c, -(hi_b - lo_b), hi_b - lo_b))
                    mu_nr = mu_c + step
                    if lo_b < mu_nr < hi_b:
                        mu_try = mu_nr
                ll_t, d1_t, nd2_t = _eval_1d_py(mu_try)
                if not math.isfinite(d1_t):
                    mu_try = 0.5 * (lo_b + hi_b)
                    ll_t, d1_t, nd2_t = _eval_1d_py(mu_try)
                    if not math.isfinite(d1_t):
                        break
                if d1_t > 0.0:
                    lo_b = mu_try
                else:
                    hi_b = mu_try
                mu_c, ll_c, d1_c, nd2_c = mu_try, ll_t, d1_t, nd2_t

            if math.isfinite(ll_c) and ll_c > best_ll:
                best_ll = ll_c
                best_mu = mu_c

        if not any_crossing:
            lo_b, hi_b = mu_lo, mu_hi
            mu_c = best_mu
            ll_c, d1_c, nd2_c = _eval_1d_py(mu_c)
            for _ in range(35):
                if (not math.isfinite(d1_c)) or abs(d1_c) <= 1e-12:
                    break
                if d1_c > 0.0 and mu_c > lo_b:
                    lo_b = mu_c
                if d1_c < 0.0 and mu_c < hi_b:
                    hi_b = mu_c
                step_r = (d1_c / nd2_c) if nd2_c > 1e-8 else (0.5 * ((hi_b - mu_c) if d1_c > 0.0 else (lo_b - mu_c)))
                mu_try = mu_c + float(np.clip(step_r, -4.0 * sig_g - 2.0, 4.0 * sig_g + 2.0))
                if mu_try <= lo_b or mu_try >= hi_b:
                    mu_try = 0.5 * (lo_b + hi_b)
                ll_t, d1_t, nd2_t = _eval_1d_py(mu_try)
                if math.isfinite(ll_t) and ll_t >= ll_c - 1e-12:
                    mu_c, ll_c, d1_c, nd2_c = mu_try, ll_t, d1_t, nd2_t
                else:
                    break
                if hi_b - lo_b <= max(1e-13 * max(sig_g, 1.0), 8e-16 * abs(mu_c)):
                    break
            if math.isfinite(ll_c) and ll_c > best_ll:
                best_ll = ll_c
                best_mu = mu_c

        info_g = obs_prec
        for k_m in range(n_m):
            info_g += _eval_gh_mnar_curv_py(best_mu, sig_g, float(alp_m[k_m]), float(bet_m[k_m]), float(pi0_m[k_m]), link=link)
        mu0[g] = best_mu
        info0[g] = info_g if (math.isfinite(info_g) and info_g > 0.0) else 0.0

    return {"info0": info0, "mu0": mu0, "sigma0": sigma0, "s0_bg2": float(s0_bg2)}


def _project_box_simplex_fold(
    w_bins: np.ndarray,
    bin_ids_fold: np.ndarray,
    lo: float = 0.10,
    hi: float = 4.0,
) -> np.ndarray:
    """Solve w_b* = clip(w_b + gamma, lo, hi) so fold-mean weight == 1.0 and lo <= w_b* <= hi."""
    n_fold = int(bin_ids_fold.size)
    if n_fold == 0:
        return np.empty(0, dtype=np.float64)
    n_b = int(w_bins.size)
    cnts = np.bincount(bin_ids_fold, minlength=n_b).astype(np.float64)
    pi_f = cnts / float(n_fold)
    w_b = np.where(np.isfinite(w_bins), np.maximum(w_bins, 0.0), 1.0)
    act_b = cnts > 0.0
    if not np.any(act_b):
        return np.ones(n_fold, dtype=np.float64)
    g_lo = float(lo - np.max(w_b[act_b])) - 1.0
    g_hi = float(hi - np.min(w_b[act_b])) + 1.0
    for _ in range(64):
        mid = 0.5 * (g_lo + g_hi)
        mean_m = float(np.dot(pi_f, np.clip(w_b + mid, lo, hi)))
        if abs(mean_m - 1.0) <= 1e-14:
            g_lo = g_hi = mid
            break
        if mean_m < 1.0:
            g_lo = mid
        else:
            g_hi = mid
    w_proj_b = np.clip(w_b + 0.5 * (g_lo + g_hi), lo, hi)
    return w_proj_b[bin_ids_fold]


def _box_simplex_ihw_adjust(
    p_values: np.ndarray,
    covariate: np.ndarray,
    *,
    alpha: float = 0.05,
    n_folds: int = 5,
    min_bin_size: int = 250,
    weight_bounds: tuple[float, float] = (0.10, 4.0),
    testable: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Spec 07.3 5-fold cross-fitted IHW with exact [lo, hi] box-simplex fold weight projection."""
    from ..ihw import (
        _ETA_GRID,
        _assign_covariate_bins,
        _count_bh_rejections,
        _grenander_lcm_segments,
        _stratified_fold_partition,
        _weighted_pvalues,
    )
    from ..splicing_backend import grenander_lcm_native, splicing_native_available

    _use_nat_gren = bool(splicing_native_available())

    def _waterfill_fast(p_tr_v: np.ndarray, b_tr_v: np.ndarray, nb: int, alp: float) -> np.ndarray:
        n_tr = int(p_tr_v.size)
        if nb < 2 or n_tr == 0:
            return np.ones(max(nb, 1), dtype=np.float64)
        counts_b = np.bincount(b_tr_v, minlength=nb).astype(np.float64)
        if np.any(counts_b <= 0.0):
            return np.ones(nb, dtype=np.float64)
        pi = counts_b / float(n_tr)
        y0_bins = np.zeros(nb, dtype=np.float64)
        seg_b_list: list[np.ndarray] = []
        seg_dx_list: list[np.ndarray] = []
        seg_dg_list: list[np.ndarray] = []
        seg_feas_list: list[np.ndarray] = []
        seg_s_list: list[np.ndarray] = []
        for b in range(nb):
            pb = p_tr_v[b_tr_v == b]
            res_g = grenander_lcm_native(pb) if _use_nat_gren else None
            if res_g is not None:
                y0_b, dx_b, dy_b, s_b = res_g
            else:
                y0_b, dx_b, dy_b, s_b = _grenander_lcm_segments(pb)
            y0_bins[b] = y0_b
            seg_b_list.append(np.full(dx_b.size, b, dtype=np.int64))
            seg_dx_list.append(dx_b)
            margin_b = alp * dy_b - dx_b
            seg_dg_list.append(pi[b] * margin_b)
            seg_feas_list.append(margin_b >= 0.0)
            seg_s_list.append(s_b)
        seg_b = np.concatenate(seg_b_list)
        seg_dx = np.concatenate(seg_dx_list)
        seg_dg = np.concatenate(seg_dg_list)
        seg_feas = np.concatenate(seg_feas_list)
        seg_s = np.concatenate(seg_s_list)
        order = np.lexsort((-seg_s, (~seg_feas).astype(np.int8)))
        seg_b = seg_b[order]
        seg_dx = seg_dx[order]
        seg_dg = seg_dg[order]
        seg_feas = seg_feas[order]
        seg_s = seg_s[order]
        R0 = float(np.dot(pi, y0_bins))
        if R0 <= 0.0 and not bool(seg_feas[0]):
            return np.ones(nb, dtype=np.float64)
        t_bin = np.zeros(nb, dtype=np.float64)
        g = alp * R0
        n_seg = int(seg_s.size)
        idx = 0
        while idx < n_seg:
            s0 = float(seg_s[idx])
            f0 = bool(seg_feas[idx])
            end = idx + 1
            while end < n_seg and bool(seg_feas[end]) == f0 and float(seg_s[end]) == s0:
                end += 1
            grp_b = seg_b[idx:end]
            grp_dx = seg_dx[idx:end]
            dg_grp = float(np.sum(seg_dg[idx:end]))
            if f0:
                np.add.at(t_bin, grp_b, grp_dx)
                g += max(0.0, dg_grp)
            else:
                if g <= 0.0:
                    break
                loss = -dg_grp
                if loss <= g:
                    np.add.at(t_bin, grp_b, grp_dx)
                    g -= loss
                else:
                    theta = float(np.clip(g / loss, 0.0, 1.0))
                    np.add.at(t_bin, grp_b, theta * grp_dx)
                    break
            idx = end
        t_bin = np.clip(t_bin, 0.0, 1.0)
        T_star = float(np.dot(pi, t_bin))
        if not math.isfinite(T_star) or T_star <= 0.0:
            return np.ones(nb, dtype=np.float64)
        if R0 > 0.0:
            zero_mass_unweighted = (y0_bins > 0.0) & (t_bin <= 0.0)
            if np.any(zero_mass_unweighted):
                t_bin[zero_mass_unweighted] = 1e-15 * T_star
                T_star = float(np.dot(pi, t_bin))
        w_raw = np.maximum(t_bin / T_star, 0.0)
        mean_w = float(np.dot(pi, w_raw))
        return w_raw / mean_w if (math.isfinite(mean_w) and mean_w > 0.0) else np.ones(nb, dtype=np.float64)

    p_arr = np.asarray(p_values, dtype=np.float64).ravel()
    cov_arr = np.asarray(covariate, dtype=np.float64).ravel()
    G = int(p_arr.size)
    act = np.isfinite(p_arr)
    if testable is not None:
        act = act & np.asarray(testable, dtype=bool).ravel()

    q_out = np.full(G, np.nan, dtype=np.float64)
    w_out = np.full(G, np.nan, dtype=np.float64)
    pw_out = np.full(G, np.nan, dtype=np.float64)
    bin_out = np.full(G, -1, dtype=np.int64)
    n_act = int(np.sum(act))

    def _fb() -> dict[str, Any]:
        if n_act > 0:
            w_out[act] = 1.0
            pw_out[act] = p_arr[act]
            q_out[act] = bh_adjust(p_arr[act])
            bin_out[act] = 0
        return {
            "q_ihw": q_out,
            "weights": w_out,
            "rejected": np.isfinite(q_out) & (q_out <= alpha),
            "p_weighted": pw_out,
            "bin_ids": bin_out,
            "n_bins": 1 if n_act > 0 else 0,
            "used_fallback": True,
        }

    if n_act < 2 * min_bin_size:
        return _fb()

    p_act = p_arr[act]
    cov_act = cov_arr[act].copy()
    fin_c = np.isfinite(cov_act)
    if not np.any(fin_c):
        return _fb()
    if not np.all(fin_c):
        cov_act[~fin_c] = float(np.median(cov_act[fin_c]))

    bin_act, n_bins = _assign_covariate_bins(cov_act, n_bins=None, min_bin_size=min_bin_size, n_folds=n_folds)
    if n_bins < 2:
        return _fb()

    w_lo, w_hi = float(weight_bounds[0]), float(weight_bounds[1])
    rng = np.random.default_rng(int(seed))
    fold_ids = _stratified_fold_partition(bin_act, n_bins, n_folds, rng)

    w_act = np.ones(n_act, dtype=np.float64)
    pair_cache: dict[tuple[int, int], np.ndarray] = {}
    n_eta = len(_ETA_GRID)

    for k in range(n_folds):
        hold_m = fold_ids == k
        train_m = ~hold_m
        p_tr = p_act[train_m]
        b_tr = bin_act[train_m]
        other_f = [j for j in range(n_folds) if j != k]
        f_tr_orig = fold_ids[train_m]
        inner_f = np.where(f_tr_orig < k, f_tr_orig, f_tr_orig - 1)

        w_oof = np.empty((n_eta, p_tr.size), dtype=np.float64)
        for j_idx in range(n_folds - 1):
            val_m = inner_f == j_idx
            orig_j = other_f[j_idx]
            key = (k, orig_j) if k < orig_j else (orig_j, k)
            w_raw_j = pair_cache.get(key)
            if w_raw_j is None:
                w_raw_j = _waterfill_fast(p_tr[~val_m], b_tr[~val_m], n_bins, alpha)
                pair_cache[key] = w_raw_j
            b_val = b_tr[val_m]
            for e_idx, eta in enumerate(_ETA_GRID):
                if eta == 1.0:
                    w_oof[e_idx, val_m] = 1.0
                else:
                    w_reg_j = (1.0 - eta) * w_raw_j + eta
                    w_oof[e_idx, val_m] = _project_box_simplex_fold(w_reg_j, b_val, lo=w_lo, hi=w_hi)

        best_eta = 1.0
        best_rej = -1
        for e_idx in range(n_eta - 1, -1, -1):
            eta = _ETA_GRID[e_idx]
            rej = _count_bh_rejections(_weighted_pvalues(p_tr, w_oof[e_idx]), alpha)
            if rej > best_rej:
                best_rej = rej
                best_eta = eta

        if best_eta == 1.0:
            w_act[hold_m] = 1.0
        else:
            w_raw_k = _waterfill_fast(p_tr, b_tr, n_bins, alpha)
            w_reg_k = (1.0 - best_eta) * w_raw_k + best_eta
            w_act[hold_m] = _project_box_simplex_fold(w_reg_k, bin_act[hold_m], lo=w_lo, hi=w_hi)

    pw_act = _weighted_pvalues(p_act, w_act)
    q_act = bh_adjust(pw_act)
    w_out[act] = w_act
    pw_out[act] = pw_act
    q_out[act] = q_act
    bin_out[act] = bin_act
    return {
        "q_ihw": q_out,
        "weights": w_out,
        "rejected": np.isfinite(q_out) & (q_out <= alpha),
        "p_weighted": pw_out,
        "bin_ids": bin_out,
        "n_bins": n_bins,
        "used_fallback": False,
    }


_GH24_X, _gh24_w_raw = np.polynomial.hermite.hermgauss(24)
_GH24_X = np.ascontiguousarray(_GH24_X, dtype=np.float64)
_GH24_LOG_W = np.ascontiguousarray(np.log(_gh24_w_raw) - 0.5 * math.log(math.pi), dtype=np.float64)
_GH24_PRIOR_BASE = np.ascontiguousarray(_GH24_LOG_W + (_GH24_X * _GH24_X), dtype=np.float64)
del _gh24_w_raw


def _eval_mnar_channel_vec(
    mu_grid: np.ndarray,
    sig_eps: float,
    alp_grid: np.ndarray,
    bet_grid: np.ndarray,
    pi0_grid: np.ndarray,
    *,
    link: str = "probit",
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized channel-level MNAR log-likelihood, d/d(mu), and signed -d^2/d(mu)^2 (zero SciPy)."""
    if link == "probit":
        bs = bet_grid * sig_eps
        d = np.hypot(1.0, bs)
        b_til = bet_grid / d
        z = -(alp_grid / d + b_til * mu_grid)
        shp = z.shape
        zf = z.ravel()
        lc = np.full_like(zf, np.nan)
        lam = np.full_like(zf, np.nan)
        pos_inf = np.isposinf(zf)
        neg_inf = np.isneginf(zf)
        if np.any(pos_inf):
            lc[pos_inf] = 0.0
            lam[pos_inf] = 0.0
        if np.any(neg_inf):
            lc[neg_inf] = -np.inf
            lam[neg_inf] = np.inf

        fin_z = np.isfinite(zf)
        deep = fin_z & (zf < -8.0)
        if np.any(deep):
            t = -zf[deep]
            cf = _laplace_mills_cf(t)
            t_cf = t + cf
            lc[deep] = -0.5 * t * t - _HALF_LOG_2PI - np.log(t_cf)
            lam[deep] = t_cf

        mid = fin_z & (zf >= -8.0) & (zf <= 4.0)
        if np.any(mid):
            zm = zf[mid]
            cdf_m = np.maximum(_norm_sf_special(-zm), 1e-300)
            lc[mid] = np.log(cdf_m)
            lam[mid] = (_INV_SQRT_2PI * np.exp(-0.5 * zm * zm)) / cdf_m

        hi = fin_z & (zf > 4.0)
        if np.any(hi):
            zh = zf[hi]
            sf_h = _norm_sf_special(zh)
            lc[hi] = np.log1p(-np.minimum(sf_h, 1.0 - 1e-300))
            cdf_h = np.maximum(1.0 - sf_h, 1e-300)
            lam[hi] = np.where(zh > 40.0, 0.0, (_INV_SQRT_2PI * np.exp(-0.5 * zh * zh)) / cdf_h)

        lc = lc.reshape(shp)
        lam = lam.reshape(shp)
        pos_p = pi0_grid > 0.0
        if np.any(pos_p):
            lp = np.where(pos_p, np.log(np.maximum(pi0_grid, 1e-300)), -np.inf)
            l1mp = np.where(pos_p, np.log1p(-np.minimum(pi0_grid, 1.0 - 1e-15)), 0.0)
            lmn = l1mp + lc
            lmix = np.where(pos_p, np.logaddexp(lp, lmn), lc)
            w_mn = np.where(
                pos_p,
                np.where(
                    np.isfinite(lmix) & np.isfinite(lmn),
                    np.exp(np.clip(lmn - lmix, -700.0, 0.0)),
                    0.0,
                ),
                1.0,
            )
        else:
            lmix = lc
            w_mn = np.ones_like(z)
        dm = -b_til * w_mn * lam
        inner = w_mn * lam + z
        # Exact signed negative second derivative -d^2(lmix)/d(mu)^2 (may be < 0 across MCAR transition)
        curv = np.where(
            (w_mn > 0.0) & (bet_grid != 0.0),
            (b_til * b_til) * w_mn * lam * inner,
            0.0,
        )
        curv = np.where(np.isfinite(curv), curv, 0.0)
        return lmix, dm, curv

    # Vectorized exact 16-pt GH logistic evaluation (analytic lm, dm, signed curv for beta*sig <= 1.2)
    # Note: _GH16_LOG_W already stores log(w_k / sqrt(pi)), summing to 1.0!
    from ..exact_inference import _GH16_LOG_W, _GH16_X

    shp = mu_grid.shape
    mf = np.ascontiguousarray(mu_grid, dtype=np.float64).ravel()
    af = np.ascontiguousarray(np.broadcast_to(alp_grid, shp), dtype=np.float64).ravel()
    bf = np.ascontiguousarray(np.broadcast_to(bet_grid, shp), dtype=np.float64).ravel()
    pf = np.ascontiguousarray(np.broadcast_to(pi0_grid, shp), dtype=np.float64).ravel()
    n_tot = mf.size
    lm_out = np.empty(n_tot, dtype=np.float64)
    dm_out = np.empty(n_tot, dtype=np.float64)
    cv_out = np.empty(n_tot, dtype=np.float64)

    bs_l = bf * float(sig_eps)
    sharp = (~np.isfinite(bs_l)) | (bs_l > 1.2)
    smooth = ~sharp
    if np.any(smooth):
        ms = mf[smooth]
        as_ = af[smooth]
        bs_v = bf[smooth]
        ps = pf[smooth]
        z_nodes = (as_ + bs_v * ms)[:, None] + (bs_v * (math.sqrt(2.0) * float(sig_eps)))[:, None] * _GH16_X[None, :]
        pk = _sigmoid_vec(z_nodes)
        log_ompk = np.where(
            z_nodes <= 0.0,
            -np.log1p(np.exp(np.minimum(z_nodes, 0.0))),
            -z_nodes - np.log1p(np.exp(-np.maximum(z_nodes, 0.0))),
        )
        ell_mn = _GH16_LOG_W[None, :] + log_ompk
        max_ell = np.max(ell_mn, axis=1)
        w_mn_k = np.exp(ell_mn - max_ell[:, None])
        sw_mn = np.sum(w_mn_k, axis=1)
        lm_mn = max_ell + np.log(np.maximum(sw_mn, 1e-300))
        gam_mn = w_mn_k / np.maximum(sw_mn[:, None], 1e-300)
        mean_pk = np.sum(gam_mn * pk, axis=1)
        dm_mn = -bs_v * mean_pk
        pos_p = ps > 0.0
        if np.any(pos_p):
            lp = np.where(pos_p, np.log(np.maximum(ps, 1e-300)), -np.inf)
            l1mp = np.where(pos_p, np.log1p(-np.minimum(ps, 1.0 - 1e-15)), 0.0)
            lmn = l1mp + lm_mn
            lm_s = np.where(pos_p, np.logaddexp(lp, lmn), lm_mn)
            w_mix = np.where(
                pos_p,
                np.where(np.isfinite(lm_s) & np.isfinite(lmn), np.exp(np.clip(lmn - lm_s, -700.0, 0.0)), 0.0),
                1.0,
            )
        else:
            lm_s = lm_mn
            w_mix = np.ones_like(ms)
        dm_s = w_mix * dm_mn
        mean_pk2 = np.sum(gam_mn * (pk * pk), axis=1)
        curv_mn = (bs_v * bs_v) * (mean_pk - 2.0 * mean_pk2 + mean_pk * mean_pk)
        curv_s = w_mix * curv_mn - w_mix * (1.0 - w_mix) * (dm_mn * dm_mn)
        lm_out[smooth] = lm_s
        dm_out[smooth] = dm_s
        cv_out[smooth] = np.where(np.isfinite(curv_s), curv_s, 0.0)

    if np.any(sharp):
        sf_s = np.full(int(np.sum(sharp)), float(sig_eps), dtype=np.float64)
        lm_sh, dm_sh = _eval_gh_mnar_mix(
            mf[sharp], sf_s, af[sharp], bf[sharp], pf[sharp], link="logistic", backend=backend
        )
        eps_c = 1e-4
        _, dm_shp = _eval_gh_mnar_mix(
            mf[sharp] + eps_c, sf_s, af[sharp], bf[sharp], pf[sharp], link="logistic", backend=backend
        )
        _, dm_shm = _eval_gh_mnar_mix(
            mf[sharp] - eps_c, sf_s, af[sharp], bf[sharp], pf[sharp], link="logistic", backend=backend
        )
        cv_sh = -(dm_shp - dm_shm) / (2.0 * eps_c)
        lm_out[sharp] = lm_sh
        dm_out[sharp] = dm_sh
        cv_out[sharp] = np.where(np.isfinite(cv_sh), cv_sh, 0.0)

    return lm_out.reshape(shp), dm_out.reshape(shp), cv_out.reshape(shp)


def _estimate_cluster_variance_components(
    Y: np.ndarray,
    X: np.ndarray,
    valid_part2: np.ndarray,
    mean_abund: np.ndarray,
    cl_inv: np.ndarray,
    P_cl: int,
    *,
    p_mcar: float | str = "auto",
    pi0_glob: float = 0.01,
    s2_fallback: float = 0.25,
) -> tuple[float, float, float]:
    """Order-invariant Baltagi within/between ANOVA for ``(sig_b, sig_eps)`` and anchor-matched ``pi_plex``."""
    G, N = Y.shape
    obs = np.isfinite(Y)
    cl_sizes = np.bincount(cl_inv, minlength=P_cl)
    if G == 0 or N == 0 or int(np.max(cl_sizes)) <= 1:
        return 0.0, math.sqrt(max(float(s2_fallback), 1e-4)), 0.0

    # Strictly label-blind top-25% block MCAR using the exact same >N/2 anchor pool as _fit_run_detection_curves
    n_obs_row = np.sum(obs, axis=1)
    fin_m = (n_obs_row > 0) & np.isfinite(mean_abund)
    cand_mcar = fin_m & (n_obs_row > (N // 2))
    pool_mcar = cand_mcar if int(np.sum(cand_mcar)) >= 20 else fin_m
    pi_plex_raw = 0.0
    tot_cl_cnt = 0
    if int(np.sum(pool_mcar)) >= 12:
        q75 = float(np.quantile(mean_abund[pool_mcar], 0.75))
        tol_q = 1e-12 * max(1.0, abs(q75))
        top_g = np.flatnonzero(pool_mcar & (mean_abund >= q75 - tol_q))
        all_miss_cnt = 0
        obs_top = obs[top_g]
        for p in range(P_cl):
            if int(cl_sizes[p]) >= 2:
                cm = cl_inv == p
                all_miss_cnt += int(np.sum(~np.any(obs_top[:, cm], axis=1)))
                tot_cl_cnt += int(top_g.size)
        if tot_cl_cnt > 0:
            pi_plex_raw = float(all_miss_cnt) / float(tot_cl_cnt)

    # Block MCAR cannot exceed run-level MCAR (every all-missing cluster contributes missing runs)
    pi0_cap = float(np.clip(pi0_glob, 0.0, 0.50))
    if isinstance(p_mcar, str):
        if tot_cl_cnt > 0:
            pi_plex = float(np.clip(min(pi_plex_raw, pi0_cap), 0.0, 0.50))
            if pi_plex == 0.0 and pi0_cap > 0.0:
                pi_plex = min(1e-4, pi0_cap)
        else:
            pi_plex = min(1e-2, pi0_cap)
    else:
        pm_f = float(p_mcar)
        if pm_f <= 0.0:
            pi_plex = 0.0
        else:
            pi_plex = float(min(max(pi_plex_raw, 0.0), pm_f))

    # Exact feature-order-invariant within-cluster fixed-effects (y_w ~ X_w) & between-cluster
    # mean regression (y_bar_p ~ X_cl_m), vectorized by observation pattern (zero stride subsampling!).
    # Prefer high-completeness anchors (n_obs_row > N//2) matching _fit_run_detection_curves so
    # left-truncated low-abundance MNAR rows do not bias sig_b downward.
    anc_vp2 = valid_part2 & (n_obs_row > (N // 2))
    if int(np.sum(anc_vp2)) >= 20:
        idx_src = np.flatnonzero(anc_vp2)
    else:
        idx_src = np.flatnonzero(valid_part2)
        if idx_src.size < 8:
            idx_src = np.flatnonzero(n_obs_row >= 4)

    s2_w_list: list[float] = []
    s2_b_list: list[float] = []
    if idx_src.size > 0:
        packed_src = np.packbits(obs[idx_src], axis=1)
        by_pat: dict[bytes, list[int]] = {}
        for loc_i in range(idx_src.size):
            by_pat.setdefault(packed_src[loc_i].tobytes(), []).append(int(idx_src[loc_i]))

        F_dim = X.shape[1]
        if F_dim > 0:
            x_rms = np.sqrt(np.mean(X * X, axis=0))
            x_keep = np.isfinite(x_rms) & (x_rms > 0.0)
            X_eq = (X[:, x_keep] / x_rms[x_keep][None, :]) if np.any(x_keep) else np.empty((N, 0), dtype=np.float64)
        else:
            X_eq = np.empty((N, 0), dtype=np.float64)
        F_eq = int(X_eq.shape[1])
        for g_list in by_pat.values():
            g_arr = np.asarray(g_list, dtype=np.int64)
            og = obs[g_arr[0]]
            n_o = int(np.sum(og))
            if n_o < 4:
                continue
            obs_cols = np.flatnonzero(og)
            cl_o = cl_inv[obs_cols]
            cnt_p = np.bincount(cl_o, minlength=P_cl)
            obs_p_idx = np.flatnonzero(cnt_p >= 1)
            k_cl = int(obs_p_idx.size)
            if k_cl < 1:
                continue

            # Map observed clusters to contiguous 0..(k_cl-1)
            remap = np.full(P_cl, -1, dtype=np.int64)
            remap[obs_p_idx] = np.arange(k_cl, dtype=np.int64)
            cl_loc = remap[cl_o]
            cn_f = cnt_p[obs_p_idx].astype(np.float64)
            inv_cn = 1.0 / cn_f

            # Cluster indicator matrix D (k_cl, n_o) for fast batched cluster means
            D_cl = np.zeros((k_cl, n_o), dtype=np.float64)
            D_cl[cl_loc, np.arange(n_o)] = 1.0
            Xg = X_eq[obs_cols]  # (n_o, F_eq)
            X_cl_m = (D_cl @ Xg) * inv_cn[:, None]  # (k_cl, F_eq)
            X_w = Xg - X_cl_m[cl_loc]  # (n_o, F_eq) within-cluster demeaned design

            # Within-cluster fixed-effects orthonormal basis Q_w (eliminates b_p identically!)
            if n_o - k_cl >= 2 and F_eq > 0:
                uw, sw, _ = np.linalg.svd(X_w, full_matrices=False)
                s_w_max = float(sw[0]) if sw.size > 0 else 0.0
                rk_w = int(np.sum(sw > 1e-10 * s_w_max)) if (sw.size > 0 and s_w_max > 1e-12) else 0
                df_w = n_o - k_cl - rk_w
            elif n_o - k_cl >= 2:
                df_w = n_o - k_cl
                rk_w = 0
                uw = np.empty((n_o, 0), dtype=np.float64)
            else:
                df_w = 0
                rk_w = 0
                uw = np.empty((n_o, 0), dtype=np.float64)

            if df_w < 2:
                continue

            Yg = Y[np.ix_(g_arr, obs_cols)]  # (m_g, n_o)
            Y_cl_m = (Yg @ D_cl.T) * inv_cn[None, :]  # (m_g, k_cl)
            Y_w = Yg - Y_cl_m[:, cl_loc]
            if rk_w > 0:
                qw = uw[:, :rk_w]
                res_w = Y_w - (Y_w @ qw) @ qw.T
            else:
                res_w = Y_w
            ss_w_v = np.sum(res_w * res_w, axis=1)
            s2_w_v = ss_w_v / float(df_w)
            ok_w = np.isfinite(s2_w_v) & (s2_w_v >= 0.0)
            if not np.any(ok_w):
                continue
            s2_w_list.extend(s2_w_v[ok_w].tolist())

            # Between-cluster mean regression: Y_cl_m ~ X_cl_m (with explicit intercept if not in col(X_cl_m))
            if k_cl >= 3:
                if F_eq > 0:
                    xb_rms = np.sqrt(np.mean(X_cl_m * X_cl_m, axis=0))
                    xb_keep = np.isfinite(xb_rms) & (xb_rms > 1e-12)
                    if np.any(xb_keep):
                        X_b_des = np.column_stack([np.ones(k_cl, dtype=np.float64), X_cl_m[:, xb_keep] / xb_rms[xb_keep][None, :]])
                    else:
                        X_b_des = np.ones((k_cl, 1), dtype=np.float64)
                else:
                    X_b_des = np.ones((k_cl, 1), dtype=np.float64)
                ub, sb_s, _ = np.linalg.svd(X_b_des, full_matrices=False)
                rk_b = int(np.sum(sb_s > 1e-10 * float(sb_s[0]))) if sb_s.size > 0 else 0
                df_b = k_cl - rk_b
                if df_b >= 1:
                    qb = ub[:, :rk_b]
                    Yb_ok = Y_cl_m[ok_w]
                    res_b = Yb_ok - (Yb_ok @ qb) @ qb.T
                    ms_b_v = np.sum(res_b * res_b, axis=1) / float(df_b)
                    # Exact expectation of ms_b under Y_cl_m = mu_b + b_p + ebar_p:
                    # E[res_b^T res_b / df_b] = sig_b^2 + sig_eps^2 * tr((I - P_b) diag(1/n_p)) / df_b
                    diag_proj_b = 1.0 - np.sum(qb * qb, axis=1)
                    eff_inv_n = float(np.dot(diag_proj_b, inv_cn)) / float(df_b)
                    s2_b_v = np.maximum(ms_b_v - s2_w_v[ok_w] * eff_inv_n, 0.0)
                    ok_b = np.isfinite(s2_b_v)
                    if np.any(ok_b):
                        s2_b_list.extend(s2_b_v[ok_b].tolist())

    if s2_w_list:
        sig_eps = math.sqrt(max(float(np.median(s2_w_list)), 1e-4))
    else:
        sig_eps = math.sqrt(max(float(s2_fallback), 1e-4))
    sig_b = math.sqrt(max(float(np.median(s2_b_list)), 0.0)) if s2_b_list else 0.0
    return sig_b, sig_eps, pi_plex


def _fit_hier_gh_mnar_clustered_row(
    y_row: np.ndarray,
    Q_null: np.ndarray,
    v_c: np.ndarray,
    cl_inv: np.ndarray,
    P_cl: int,
    C_cl: np.ndarray | None,
    sig_b: float,
    sig_eps: float,
    alp_s: np.ndarray,
    bet_s: np.ndarray,
    pi0_ch: np.ndarray,
    pi_plex: float,
    *,
    tau_beta: float = 6.0,
    link: str = "probit",
    max_iter: int = 40,
    tol: float = 1e-7,
    backend: str = "auto",
) -> dict[str, float] | None:
    """Fit exact hierarchical 24-pt GH MNAR cluster marginal likelihood + Bell-McCaffrey CR2 dispersion.

    Integrates out the cluster random effect ``b_p ~ N(0, sig_b^2)`` inside each cluster ``p``
    using importance-shifted 24-point Gauss-Hermite quadrature (exact normalization with zero
    double-``sqrt(pi)`` factor and exact moving-node chain-rule gradient), combines with the
    cluster-block MCAR mixture ``pi_plex`` on all-missing active clusters, enforces strict cluster
    replication and leverage identifiability at BOTH ``M_cl_id`` and ``M_cl_h1``, and computes
    contrast-specific + full-space Bell-McCaffrey CR2 overdispersion and Satterthwaite df.
    """
    N = int(y_row.size)
    og = np.isfinite(y_row)

    # Prune nuisance directions unsupported by observed runs (matches _fit_gh_mnar_protein_row)
    if Q_null.shape[1] > 0:
        Qn_obs = Q_null[og]
        r_n = int(Q_null.shape[1])
        _, s_q, vt_q = np.linalg.svd(Qn_obs, full_matrices=True)
        s_max = float(s_q[0]) if s_q.size > 0 else 0.0
        keep_q = np.zeros(r_n, dtype=bool)
        if s_q.size > 0:
            keep_q[: s_q.size] = s_q > 1e-10 * max(s_max, 1.0)
        if not np.all(keep_q):
            unobs_proj = Q_null @ vt_q[~keep_q].T
            active_run = np.sum(unobs_proj * unobs_proj, axis=1) < 1e-8
            Qn_act = Q_null @ vt_q[keep_q].T if np.any(keep_q) else np.empty((N, 0), dtype=np.float64)
        else:
            active_run = np.ones(N, dtype=bool)
            Qn_act = Q_null
    else:
        active_run = np.ones(N, dtype=bool)
        Qn_act = Q_null

    obs_a = og & active_run
    miss_a = (~og) & active_run
    if int(np.sum(obs_a)) < 2:
        return None
    if float(np.max(np.abs(v_c[active_run]))) <= 1e-12:
        return None

    act_f = active_run.astype(np.float64)
    obs_f = obs_a.astype(np.float64)
    n_act_cl = np.bincount(cl_inv, weights=act_f, minlength=P_cl)
    n_obs_cl_v = np.bincount(cl_inv, weights=obs_f, minlength=P_cl)
    if int(np.sum(n_obs_cl_v > 0.5)) < 2:
        return None
    act_cl = n_act_cl > 0.5
    n_act_clusters = int(np.sum(act_cl))
    if n_act_clusters < 2:
        return None
    all_miss_cl = act_cl & (n_obs_cl_v < 0.5)

    r0 = int(Qn_act.shape[1])
    X_full = np.column_stack([Qn_act, v_c]) if r0 > 0 else v_c[:, None]
    X_full = np.where(active_run[:, None], X_full, 0.0)
    F_a = int(X_full.shape[1])
    inv_t2 = 1.0 / (float(tau_beta) * float(tau_beta))

    se_eff = max(float(sig_eps), 1e-4)
    inv_se = 1.0 / se_eff
    inv_se2 = inv_se * inv_se
    const_obs_ll = _HALF_LOG_2PI + math.log(se_eff)
    has_re = float(sig_b) > 1e-4
    sb_eff = float(sig_b) if has_re else 0.0
    inv_sb2 = (1.0 / (sb_eff * sb_eff)) if has_re else 0.0
    lp_px = math.log(max(pi_plex, 1e-300)) if pi_plex > 0.0 else -math.inf
    l1m_px = math.log1p(-min(pi_plex, 1.0 - 1e-15)) if pi_plex > 0.0 else 0.0

    sqrt2 = math.sqrt(2.0)
    if has_re:
        prec_post_p = np.where(n_obs_cl_v > 0.5, inv_sb2 + n_obs_cl_v * inv_se2, inv_sb2)
        s_post_p = 1.0 / np.sqrt(prec_post_p)
        log_sp_sb_p = np.log(s_post_p / sb_eff)
        K_gh = 24
    else:
        prec_post_p = np.ones(P_cl, dtype=np.float64)
        s_post_p = np.zeros(P_cl, dtype=np.float64)
        log_sp_sb_p = np.zeros(P_cl, dtype=np.float64)
        K_gh = 1

    obs_idx = np.flatnonzero(obs_a)
    miss_idx = np.flatnonzero(miss_a)
    act_idx = np.flatnonzero(active_run)
    cl_obs = cl_inv[obs_idx]
    cl_miss = cl_inv[miss_idx]
    cl_act_idx = cl_inv[act_idx]
    y_obs = y_row[obs_idx]
    alp_m = alp_s[miss_idx]
    bet_m = bet_s[miss_idx]
    pi0_m = pi0_ch[miss_idx]

    use_blas = C_cl is not None
    C_obs = C_cl[:, obs_idx] if (use_blas and obs_idx.size > 0) else None
    C_miss = C_cl[:, miss_idx] if (use_blas and miss_idx.size > 0) else None
    C_act = C_cl[:, act_idx] if use_blas else None

    def _eval_vec(
        par: np.ndarray,
        fixed_delta: bool,
        return_clusters: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        if fixed_delta:
            mu = (Qn_act @ par) if r0 > 0 else np.zeros(N, dtype=np.float64)
            X_cur = Qn_act
            dim = r0
            delta = 0.0
        else:
            mu = X_full @ par
            X_cur = X_full
            dim = F_a
            delta = float(par[-1])

        if has_re:
            resid_o0 = y_obs - mu[obs_idx]
            if use_blas and C_obs is not None:
                sum_r_p = C_obs @ resid_o0
            else:
                sum_r_p = np.bincount(cl_obs, weights=resid_o0, minlength=P_cl)
            b_center_p = np.where(n_obs_cl_v > 0.5, (sum_r_p * inv_se2) / prec_post_p, 0.0)
            b_nodes_pk = b_center_p[:, None] + (sqrt2 * s_post_p[:, None]) * _GH24_X[None, :]
            ll_pk = _GH24_PRIOR_BASE[None, :] + log_sp_sb_p[:, None] - 0.5 * (b_nodes_pk * b_nodes_pk) * inv_sb2
        else:
            b_nodes_pk = np.zeros((P_cl, 1), dtype=np.float64)
            ll_pk = np.zeros((P_cl, 1), dtype=np.float64)

        dm_ik = np.zeros((N, K_gh), dtype=np.float64)
        cv_ik_signed = np.zeros((N, K_gh), dtype=np.float64)
        if obs_idx.size > 0:
            diff_ok = (y_obs - mu[obs_idx])[:, None] - b_nodes_pk[cl_obs]
            ll_ok = -0.5 * (diff_ok * diff_ok) * inv_se2 - const_obs_ll
            dm_ok = diff_ok * inv_se2
            cv_ok = np.full_like(diff_ok, inv_se2)
            if use_blas and C_obs is not None:
                ll_pk = ll_pk + (C_obs @ ll_ok)
            else:
                np.add.at(ll_pk, cl_obs, ll_ok)
            dm_ik[obs_idx] = dm_ok
            cv_ik_signed[obs_idx] = cv_ok

        if miss_idx.size > 0:
            mu_mk = mu[miss_idx][:, None] + b_nodes_pk[cl_miss]
            lm_mk, dm_mk, cv_mk = _eval_mnar_channel_vec(
                mu_mk, se_eff, alp_m[:, None], bet_m[:, None], pi0_m[:, None], link=link, backend=backend
            )
            if use_blas and C_miss is not None:
                ll_pk = ll_pk + (C_miss @ lm_mk)
            else:
                np.add.at(ll_pk, cl_miss, lm_mk)
            dm_ik[miss_idx] = dm_mk
            cv_ik_signed[miss_idx] = cv_mk

        max_lk = np.max(ll_pk, axis=1)
        w_pk = np.exp(ll_pk - max_lk[:, None])
        sw_p = np.sum(w_pk, axis=1)
        ll_mnar_p = max_lk + np.log(np.maximum(sw_p, 1e-300))
        gam_pk = w_pk / np.maximum(sw_p[:, None], 1e-300)

        if pi_plex > 0.0 and np.any(all_miss_cl):
            l_mn = l1m_px + ll_mnar_p
            ll_mix = np.logaddexp(lp_px, l_mn)
            ll_p = np.where(all_miss_cl, ll_mix, ll_mnar_p)
            w_px_p = np.where(
                all_miss_cl,
                np.where(
                    np.isfinite(ll_mix) & np.isfinite(l_mn),
                    np.exp(np.clip(l_mn - ll_mix, -700.0, 0.0)),
                    0.0,
                ),
                1.0,
            )
        else:
            ll_p = ll_mnar_p
            w_px_p = np.ones(P_cl, dtype=np.float64)

        ll_tot = float(np.sum(ll_p[act_cl])) - 0.5 * inv_t2 * delta * delta
        if dim == 0:
            return ll_tot, np.empty(0, dtype=np.float64), np.empty((0, 0), dtype=np.float64), None, None

        Xa_c = X_cur[act_idx]  # (n_act, dim)
        dm_act = dm_ik[act_idx]  # (n_act, K_gh)
        if use_blas and C_act is not None:
            g_pkf = (C_act @ (dm_act[:, :, None] * Xa_c[:, None, :]).reshape(act_idx.size, K_gh * dim)).reshape(
                P_cl, K_gh, dim
            )
        else:
            g_pkf = np.zeros((P_cl, K_gh, dim), dtype=np.float64)
            np.add.at(g_pkf, cl_act_idx, dm_act[:, :, None] * Xa_c[:, None, :])

        g_mnar_p = np.einsum("pk,pkf->pf", gam_pk, g_pkf)

        # Exact finite-quadrature moving-node chain-rule correction on partially observed clusters:
        # d(ll_mnar_p)/d(theta) includes E_post[d(ll_pk)/d(b_k)] * d(b_center_p)/d(theta),
        # matching centered finite differences of ll_tot to machine precision!
        if has_re and obs_idx.size > 0:
            if use_blas and C_act is not None:
                sum_dm_pk = C_act @ dm_act  # (P_cl, K_gh)
            else:
                sum_dm_pk = np.zeros((P_cl, K_gh), dtype=np.float64)
                np.add.at(sum_dm_pk, cl_act_idx, dm_act)
            dll_db_pk = -b_nodes_pk * inv_sb2 + sum_dm_pk
            r_quad_p = np.sum(gam_pk * dll_db_pk, axis=1)  # (P_cl,)
            if use_blas and C_obs is not None:
                sum_x_obs_p = C_obs @ X_cur[obs_idx]  # (P_cl, dim)
            else:
                sum_x_obs_p = np.zeros((P_cl, dim), dtype=np.float64)
                np.add.at(sum_x_obs_p, cl_obs, X_cur[obs_idx])
            g_mnar_p = g_mnar_p - ((inv_se2 / prec_post_p) * r_quad_p)[:, None] * sum_x_obs_p

        g_cl_p = w_px_p[:, None] * g_mnar_p
        grad = np.sum(g_cl_p[act_cl], axis=0)

        # Signed exact curvature for Newton Hessian; PSD curvature for cluster Fisher info M_cl_p
        cv_signed_bar = np.sum(gam_pk[cl_act_idx] * cv_ik_signed[act_idx], axis=1)
        cv_psd_bar = np.sum(gam_pk[cl_act_idx] * np.maximum(cv_ik_signed[act_idx], 0.0), axis=1)
        xx_exact = (cv_signed_bar[:, None, None] * Xa_c[:, :, None]) * Xa_c[:, None, :]
        xx_psd = (cv_psd_bar[:, None, None] * Xa_c[:, :, None]) * Xa_c[:, None, :]
        if use_blas and C_act is not None:
            E_curv_exact = (C_act @ xx_exact.reshape(act_idx.size, dim * dim)).reshape(P_cl, dim, dim)
            E_curv_psd = (C_act @ xx_psd.reshape(act_idx.size, dim * dim)).reshape(P_cl, dim, dim)
        else:
            E_curv_exact = np.zeros((P_cl, dim, dim), dtype=np.float64)
            E_curv_psd = np.zeros((P_cl, dim, dim), dtype=np.float64)
            np.add.at(E_curv_exact, cl_act_idx, xx_exact)
            np.add.at(E_curv_psd, cl_act_idx, xx_psd)

        g_mnar_raw = np.einsum("pk,pkf->pf", gam_pk, g_pkf)
        dg_pkf = g_pkf - g_mnar_raw[:, None, :]
        Cov_g_p = np.einsum("pk,pkf,pkg->pfg", gam_pk, dg_pkf, dg_pkf)

        Hp_exact_raw = E_curv_exact - Cov_g_p
        Hp_exact_mnar = 0.5 * (Hp_exact_raw + np.swapaxes(Hp_exact_raw, 1, 2))

        Hp_psd_raw = E_curv_psd - Cov_g_p
        Hp_psd_sym = 0.5 * (Hp_psd_raw + np.swapaxes(Hp_psd_raw, 1, 2))
        ev_p, evec_p = np.linalg.eigh(Hp_psd_sym)
        Hp_psd = np.einsum("pfi,pi,pgi->pfg", evec_p, np.maximum(ev_p, 0.0), evec_p)
        M_cl_p = w_px_p[:, None, None] * Hp_psd

        mix_sub = (w_px_p * (1.0 - w_px_p))[:, None, None] * np.einsum("pf,pg->pfg", g_mnar_p, g_mnar_p)
        H_exact = np.sum((w_px_p[:, None, None] * Hp_exact_mnar - mix_sub)[act_cl], axis=0)
        H_exact = 0.5 * (H_exact + H_exact.T)
        if not fixed_delta:
            grad[-1] -= delta * inv_t2
            H_exact[-1, -1] += inv_t2
        ev_h, evec_h = np.linalg.eigh(H_exact)
        H = (evec_h * np.maximum(ev_h, 1e-4)[None, :]) @ evec_h.T

        if return_clusters:
            return ll_tot, grad, H, g_cl_p, M_cl_p
        return ll_tot, grad, H, None, None

    def _solve(par0: np.ndarray, fixed_delta: bool) -> tuple[np.ndarray, float, bool]:
        par = par0.copy()
        dim = int(par.size)
        ll, grad, H, _, _ = _eval_vec(par, fixed_delta)
        if dim == 0 or not math.isfinite(ll):
            return par, ll, math.isfinite(ll)
        X_cur_act = Qn_act[act_idx] if fixed_delta else X_full[act_idx]
        eye_d = np.eye(dim, dtype=np.float64)
        conv = False
        for _ in range(int(max_iter)):
            mg = float(np.max(np.abs(grad)))
            if not math.isfinite(mg):
                break
            if mg <= tol:
                conv = True
                break
            H_r = 0.5 * (H + H.T) + 1e-5 * eye_d
            try:
                step = np.linalg.solve(H_r, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H_r, grad, rcond=None)[0]
            if not np.all(np.isfinite(step)):
                break
            # Scale- and N-invariant step norm in linear-predictor space (max |X_cur @ step|)
            dmu_unclamped = float(np.max(np.abs(X_cur_act @ step)))
            if not math.isfinite(dmu_unclamped):
                break
            if dmu_unclamped < tol:
                conv = True
                break
            dmu = dmu_unclamped
            if dmu > 3.0:
                step = step * (3.0 / dmu)
                dmu = 3.0
            al = 1.0
            moved = False
            ll_tol = 1e-11 * max(1.0, abs(ll))
            while al >= 1e-6:
                par_try = par + al * step
                lt, gt, Ht, _, _ = _eval_vec(par_try, fixed_delta)
                if math.isfinite(lt) and lt >= ll - ll_tol:
                    par = par_try
                    ll, grad, H = lt, gt, Ht
                    moved = True
                    break
                al *= 0.5
            if not moved:
                max_h = max(1.0, float(np.max(np.abs(np.diag(H)))))
                if mg <= 1e-5 * max_h or dmu_unclamped <= max(tol, 1e-7):
                    conv = True
                break
            if al * dmu < tol:
                max_h = max(1.0, float(np.max(np.abs(np.diag(H)))))
                if float(np.max(np.abs(grad))) <= 1e-5 * max_h or dmu_unclamped < 10.0 * tol:
                    conv = True
                    break
        if (not conv) and math.isfinite(ll):
            max_h = max(1.0, float(np.max(np.abs(np.diag(H)))))
            if float(np.max(np.abs(grad))) <= 1e-5 * max_h:
                conv = True
        return par, ll, conv

    # Multi-start H0 optimization (escapes MCAR plateaus cleanly)
    y50_med = float(np.median(-alp_s / np.maximum(bet_s, 1e-6)))
    sig_tot = math.hypot(sb_eff, se_eff)
    h0_starts: list[np.ndarray] = []
    if r0 > 0:
        g0_ols = np.linalg.lstsq(Qn_act[obs_a], y_obs, rcond=None)[0]
        if np.all(np.isfinite(g0_ols)):
            h0_starts.append(g0_ols)
        y_obs_mean = float(np.mean(y_obs))
        for cv in (y50_med, 0.5 * (y_obs_mean + y50_med), y50_med - 1.5 * sig_tot):
            cand = np.linalg.lstsq(Qn_act[act_idx], np.full(act_idx.size, cv, dtype=np.float64), rcond=None)[0]
            if np.all(np.isfinite(cand)):
                if not any(float(np.max(np.abs(cand - s0))) < 1e-3 for s0 in h0_starts):
                    h0_starts.append(cand)
        if not h0_starts:
            h0_starts.append(np.zeros(r0, dtype=np.float64))
    else:
        h0_starts.append(np.empty(0, dtype=np.float64))

    best_ll0 = -math.inf
    g0_hat = h0_starts[0]
    conv0 = False
    for st0 in h0_starts:
        p0, l0, ok0 = _solve(st0, True)
        if not math.isfinite(l0):
            continue
        tie_tol = 1e-11 * max(1.0, abs(best_ll0 if math.isfinite(best_ll0) else l0))
        if (not math.isfinite(best_ll0)) or l0 > best_ll0 + tie_tol or (abs(l0 - best_ll0) <= tie_tol and ok0 and (not conv0)):
            best_ll0, g0_hat, conv0 = l0, p0, ok0
    if not math.isfinite(best_ll0):
        return None

    theta0 = np.append(g0_hat, 0.0)
    _, _, _, _, M_cl_h0 = _eval_vec(theta0, False, return_clusters=True)
    if M_cl_h0 is None:
        return None

    # Multi-start H1 optimization guaranteeing ll1 >= ll0
    h1_starts: list[np.ndarray] = [theta0]
    pos_vc = obs_a & (v_c > 1e-12)
    neg_vc = obs_a & (v_c < -1e-12)
    if np.any(pos_vc) and np.any(neg_vc):
        p_ols = np.linalg.lstsq(X_full[obs_a], y_obs, rcond=None)[0]
        if np.all(np.isfinite(p_ols)):
            p_ols[-1] = float(np.clip(p_ols[-1], -2.0 * tau_beta, 2.0 * tau_beta))
            h1_starts.append(p_ols)
    else:
        sgn = 1.0 if float(np.sum(v_c[obs_a])) >= 0.0 else -1.0
        h1_starts.append(np.append(g0_hat, 2.0 * sgn))
    y_pseudo = np.where(obs_a, y_row, y50_med - 2.0 * sig_tot)
    p_lod = np.linalg.lstsq(X_full[act_idx], y_pseudo[act_idx], rcond=None)[0]
    if np.all(np.isfinite(p_lod)):
        p_lod[-1] = float(np.clip(p_lod[-1], -2.0 * tau_beta, 2.0 * tau_beta))
        if not any(float(np.max(np.abs(p_lod - s1))) < 1e-3 for s1 in h1_starts):
            h1_starts.append(p_lod)

    best_ll1 = best_ll0
    theta1 = theta0.copy()
    conv1 = conv0
    for st1 in h1_starts:
        p1, l1, ok1 = _solve(st1, False)
        if not math.isfinite(l1):
            continue
        tie_tol = 1e-11 * max(1.0, abs(best_ll1))
        if l1 > best_ll1 + tie_tol or (abs(l1 - best_ll1) <= tie_tol and ok1 and (not conv1)):
            best_ll1, theta1, conv1 = l1, p1, ok1

    if not (conv0 and conv1 and math.isfinite(best_ll1) and math.isfinite(float(theta1[-1]))):
        return None
    f_lrt = max(2.0 * (best_ll1 - best_ll0), 0.0)
    delta_hat = float(theta1[-1])

    # Evaluate exact cluster scores & info at H1 and midpoint for identifiability
    _, _, _, g_cl_h1, M_cl_h1 = _eval_vec(theta1, False, return_clusters=True)
    if g_cl_h1 is None or M_cl_h1 is None:
        return None
    if abs(delta_hat) > 1e-6:
        _, _, _, _, M_cl_mid = _eval_vec(0.5 * (theta0 + theta1), False, return_clusters=True)
        M_cl_id = (M_cl_h0 + M_cl_h1 + (M_cl_mid if M_cl_mid is not None else M_cl_h1)) / 3.0
    else:
        M_cl_id = 0.5 * (M_cl_h0 + M_cl_h1)

    # Identifiability & cluster-replication guard on unpenalized combined Fisher info M_cl_id:
    # rescues giant 0vK biomarkers (where H0 sits on MCAR plateau but H1/mid are MNAR)
    # while rejecting high-abundance pure-MCAR 1vK traps and unreplicated single-cluster designs!
    c_a = np.zeros(F_a, dtype=np.float64)
    c_a[-1] = 1.0
    act_cl_idx = np.flatnonzero(act_cl)
    H_id = np.sum(M_cl_id[act_cl_idx], axis=0)
    H_id = 0.5 * (H_id + H_id.T)
    eig_id, U_id = np.linalg.eigh(H_id)
    dmax_id = float(np.max(eig_id))
    if not (dmax_id > 1e-12 and math.isfinite(dmax_id)):
        return None
    pos_id = eig_id > 1e-10 * dmax_id
    if float(np.sum((U_id.T @ c_a)[~pos_id] ** 2)) > 1e-8:
        return None
    inv_sq_id = np.where(pos_id, 1.0 / np.sqrt(np.maximum(eig_id, 1e-300)), 0.0)
    B_id = (U_id * inv_sq_id[None, :]) @ U_id.T
    vw_id = B_id @ c_a
    vn2_id = float(np.dot(vw_id, vw_id))
    if not (vn2_id > 1e-30 and math.isfinite(vn2_id)):
        return None

    n_info_cl = 0
    tr_k0 = 0.0
    sab2 = 0.0
    sabb2 = 0.0
    gsum0 = np.zeros((F_a, F_a), dtype=np.float64)
    for p in act_cl_idx:
        Mp = M_cl_id[p]
        Sp = B_id @ Mp @ B_id
        Sp = 0.5 * (Sp + Sp.T)
        lp, Qp = np.linalg.eigh(Sp)
        vt = Qp.T @ vw_id
        is_u = lp >= 1.0 - 1e-5
        if float(np.sum(vt[is_u] ** 2)) > 1e-6 * vn2_id:
            return None
        cl_info = float(np.sum(np.maximum(lp, 0.0) * (vt * vt)))
        if cl_info > 1e-6 * vn2_id:
            n_info_cl += 1
        lj = np.clip(lp, 0.0, 1.0 - 1e-12)
        at = np.where(is_u, 0.0, vt / np.sqrt(1.0 - lj))
        bt = lj * at
        ab = float(np.dot(at, bt))
        b2 = float(np.dot(bt, bt))
        tr_k0 += ab - b2
        sab2 += ab * ab
        sabb2 += ab * b2
        bp = Qp @ bt
        gsum0 += np.outer(bp, bp)

    if n_info_cl < 2:
        return None
    trk02 = max(sab2 - 2.0 * sabb2 + float(np.sum(gsum0 * gsum0)), 0.0)
    df_bm_id = (tr_k0 * tr_k0) / trk02 if (tr_k0 > 1e-30 and trk02 > 1e-30) else 0.0
    if df_bm_id < 1.0 - 1e-5:
        return None
    df_bm_id = min(max(df_bm_id, 1.0), max(1.0, float(n_act_clusters - 1)))

    # Exact Bell-McCaffrey CR2 at H1:
    # (1) Enforce strict H1 unit-leverage cluster replication guard on contrast direction vw1 = B1 @ c_a
    #     (rejects single-observed-plex arms whose missing peers sit on the MCAR plateau at H1!).
    # (2) Compute BOTH contrast-specific Pustejovsky-Tipton CR2 dispersion (deff_c, df_bm_c) AND
    #     full-space trace CR2 dispersion (deff_trace, df_h1), taking max(deff_c, deff_trace) and
    #     min(df_bm_c, df_h1, df_bm_id) so unbalanced heteroscedastic contrasts (4v12) and 0vK
    #     boundary proteins are BOTH exact and protected!
    H_d1 = np.sum(M_cl_h1[act_cl_idx], axis=0)
    H_d1 = 0.5 * (H_d1 + H_d1.T)
    eig1, U1 = np.linalg.eigh(H_d1)
    dmax1 = float(np.max(eig1))
    pos1 = eig1 > 1e-10 * max(dmax1, 1e-30)
    inv1 = np.where(pos1, 1.0 / np.maximum(eig1, 1e-300), 0.0)
    inv_sq1 = np.where(pos1, 1.0 / np.sqrt(np.maximum(eig1, 1e-300)), 0.0)
    H_d1_pinv = (U1 * inv1[None, :]) @ U1.T
    B1 = (U1 * inv_sq1[None, :]) @ U1.T
    adj1 = H_d1_pinv @ np.sum(g_cl_h1[act_cl_idx], axis=0)

    c_in_h1 = (dmax1 > 1e-12) and (float(np.sum((U1.T @ c_a)[~pos1] ** 2)) <= 1e-8)
    vw1 = (B1 @ c_a) if c_in_h1 else np.zeros(F_a, dtype=np.float64)
    vn2_1 = float(np.dot(vw1, vw1)) if c_in_h1 else 0.0
    c_in_h1 = c_in_h1 and (vn2_1 > 1e-30) and math.isfinite(vn2_1)

    Q_val = 0.0
    tr_mq = 0.0
    sum_s2 = 0.0
    sum_b2 = 0.0
    B_sum = np.zeros((F_a, F_a), dtype=np.float64)

    sum_z2_c = 0.0
    tr_k_c = 0.0
    sab2_c = 0.0
    sabb2_c = 0.0
    gsum_c = np.zeros((F_a, F_a), dtype=np.float64)
    n_info_cl_h1 = 0
    n_h1_nonunit = 0

    for p in act_cl_idx:
        Mp = M_cl_h1[p]
        gp_res = g_cl_h1[p] - Mp @ adj1
        bg = B1 @ gp_res
        Sp = B1 @ Mp @ B1
        Sp = 0.5 * (Sp + Sp.T)
        lp, Qp = np.linalg.eigh(Sp)
        is_u_strict = lp >= 1.0 - 1e-5
        if c_in_h1:
            vt1 = Qp.T @ vw1
            # Reject any protein whose H1 contrast direction is dominated by a unit-leverage cluster!
            if float(np.sum(vt1[is_u_strict] ** 2)) > 1e-6 * vn2_1:
                return None
            if float(np.sum(np.maximum(lp, 0.0) * (vt1 * vt1))) > 1e-6 * vn2_1:
                n_info_cl_h1 += 1

        is_u = lp >= 1.0 - 1e-6
        lj = np.clip(lp, 0.0, 1.0 - 1e-12)
        non_u = (~is_u) & (lj > 1e-12)
        bg_t = Qp.T @ bg
        if np.any(non_u):
            n_h1_nonunit += 1
            inv_oml = np.where(non_u, 1.0 / (1.0 - lj), 0.0)
            Q_val += float(np.sum(inv_oml * (bg_t * bg_t)))
            lj_nu = np.where(non_u, lj, 0.0)
            tr_mq += float(np.sum(lj_nu))
            sum_s2 += float(np.sum(lj_nu * lj_nu))
            bp_eig = lj_nu * lj_nu * inv_oml
            sum_b2 += float(np.sum(bp_eig * bp_eig))
            B_sum += (Qp * bp_eig[None, :]) @ Qp.T

        if c_in_h1:
            at1 = np.where(is_u, 0.0, vt1 / np.sqrt(1.0 - lj))
            bt1 = lj * at1
            zp1 = float(np.dot(at1, bg_t))
            sum_z2_c += zp1 * zp1
            ab1 = float(np.dot(at1, bt1))
            b21 = float(np.dot(bt1, bt1))
            tr_k_c += ab1 - b21
            sab2_c += ab1 * ab1
            sabb2_c += ab1 * b21
            bp1 = Qp @ bt1
            gsum_c += np.outer(bp1, bp1)

    if c_in_h1 and n_info_cl_h1 < 2:
        return None
    if (not c_in_h1) and n_h1_nonunit < 2:
        return None

    tr_mq2 = max(sum_s2 - sum_b2 + float(np.sum(B_sum * B_sum)), 0.0)
    if tr_mq > 1e-12 and tr_mq2 > 1e-18:
        deff_trace = Q_val / tr_mq
        df_h1 = min(max((tr_mq * tr_mq) / tr_mq2, 1.0), max(1.0, float(n_act_clusters - 1)))
    else:
        deff_trace = 1.0
        df_h1 = 1.0

    deff_h1 = deff_trace
    df_raw = min(df_h1, df_bm_id)
    if c_in_h1:
        trk2_c = max(sab2_c - 2.0 * sabb2_c + float(np.sum(gsum_c * gsum_c)), 0.0)
        if tr_k_c > 1e-12 and trk2_c > 1e-18:
            deff_c = sum_z2_c / tr_k_c
            df_bm_c = min(max((tr_k_c * tr_k_c) / trk2_c, 1.0), max(1.0, float(n_act_clusters - 1)))
            deff_h1 = max(deff_c, deff_trace)
            df_raw = min(df_raw, df_bm_c)

    return {
        "delta_hat": delta_hat,
        "f_lrt": f_lrt,
        "deff_h1": deff_h1,
        "df_raw": df_raw,
        "vn2_id": vn2_id,
    }


def run_proteomics_gh_mnar_de(
    log2_abundance: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    normalization: str = "none",
    anchor_mask: np.ndarray | None = None,
    eta_max: float = 0.35,
    precursor_counts: np.ndarray | None = None,
    gh_link: str = "probit",
    p_mcar: float | str = "auto",
    tau_beta: float = 6.0,
    lod_variance_inflation: float = 1.0,
    variance_estimator: str = "moderated_hc2",
    c_huber: float | str = "adaptive",
    eb_mode: str = "two_sided",
    eb_trend: bool = True,
    eb_robust: bool = True,
    fdr_method: str = "bh",
    info_weighting: str = "auto",
    alpha_fdr: float = 0.05,
    max_iter: int = 40,
    tol: float = 1e-7,
    use_native: bool = True,
    n_threads: int = 0,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    clusters: Sequence[Any] | None = None,
    return_evidence: bool = True,
) -> dict[str, Any]:
    """QuickMAFFS v3.0 Joint Gauss-Hermite 16-Point MNAR Composite Quasi-Likelihood Proteomics DE.

    Combines:
    1. Optional strictly label-blind normalization (``"none"``, ``"mode"``, or
       ``"monotone_mode_drift"`` via ``mode_spline_drift_normalize``).
    2. Observed both-arms inference via ``run_tmt_plex_proteomics`` (C++-accelerated
       adaptive Huber + exact Bell-McCaffrey CR2 across ``clusters`` when provided, or
       moderated HC2/HC3 when ``clusters is None``, with 2D ``(A_g, log K_g)`` Smyth EB).
    3. Run-specific probabilistic detection curve ``d_s(y) = (1 - pi_{0,s}) G_link(alpha_s + beta_s y)``
       fitted strictly label-blind, paired with 16-point Gauss-Hermite MNAR integration
       and a weak zero-centered contrast ridge prior ``-(c^T beta)^2 / (2 tau_beta^2)`` to
       rescue boundary/sparse-arm proteins while marking ultra-sparse (``n_obs < 2``, ``0v1``,
       or ``< 2`` informative/replicated clusters when ``clusters`` is supplied) untestable.
       When ``clusters`` is provided, Step 3 integrates out cluster-level random effects via
       importance-shifted 16-pt GH cluster marginal likelihoods with cluster-block MCAR
       mixtures and Bell-McCaffrey CR2 cluster overdispersion + Satterthwaite degrees of
       freedom (preserving exact bit-for-bit parity when ``clusters is None``).
    4. Layer 2 ``DonorEvidence`` emission so ``quickmaffs.receipts.generate_feature_receipt`` works
       directly on any protein call. Zero SciPy dependency.
    """
    Y_in = _as_real_2d_float(log2_abundance, "log2_abundance")
    X_arr = _as_real_2d_float(X, "X")
    c_arr = _as_real_1d_float(contrast, "contrast")
    G, N = Y_in.shape
    if X_arr.shape[0] != N:
        raise ValueError(f"X rows ({X_arr.shape[0]}) must match log2_abundance columns ({N}).")

    if not isinstance(normalization, str) or normalization.strip().lower() not in (
        "none",
        "mode",
        "monotone_mode_drift",
    ):
        raise ValueError(
            f"normalization must be 'none', 'mode', or 'monotone_mode_drift', got {normalization!r}."
        )
    norm_mode = normalization.strip().lower()

    if not isinstance(gh_link, str) or gh_link.strip().lower() not in ("probit", "logistic"):
        raise ValueError(f"gh_link must be 'probit' or 'logistic', got {gh_link!r}.")
    link_mode = gh_link.strip().lower()

    tb_f = float(tau_beta)
    tb_sq = tb_f * tb_f
    if not math.isfinite(tb_f) or tb_f <= 0.0 or tb_sq <= 0.0 or not math.isfinite(1.0 / tb_sq):
        raise ValueError(f"tau_beta must be finite and > 0 (with finite inverse square), got {tau_beta!r}.")
    lvi_f = float(lod_variance_inflation)
    if not math.isfinite(lvi_f) or lvi_f <= 0.0:
        raise ValueError(f"lod_variance_inflation must be finite and > 0, got {lod_variance_inflation!r}.")
    if not isinstance(fdr_method, str) or fdr_method.strip().lower() not in ("bh", "ihw", "fi_ihw"):
        raise ValueError(f"fdr_method must be 'bh', 'ihw', or 'fi_ihw', got {fdr_method!r}.")
    fdr_mode = fdr_method.strip().lower()
    if not isinstance(info_weighting, str) or info_weighting.strip().lower() not in ("auto", "grw", "ihw", "none"):
        raise ValueError(f"info_weighting must be 'auto', 'grw', 'ihw', or 'none', got {info_weighting!r}.")
    iw_mode = info_weighting.strip().lower()
    alpha_f = float(alpha_fdr)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha_fdr must be in (0, 1), got {alpha_fdr!r}.")

    prec_counts_arr: np.ndarray | None = None
    if precursor_counts is not None:
        prec_counts_arr = _as_real_1d_float(precursor_counts, "precursor_counts")
        if prec_counts_arr.shape != (G,):
            raise ValueError(f"precursor_counts length ({prec_counts_arr.size}) must match G={G}.")

    cl_inv: np.ndarray | None = None
    P_cl = N
    if clusters is not None:
        cl_uniq, cl_inv = factor_ids(clusters, "clusters")
        if cl_inv.size != N:
            raise ValueError(f"clusters length ({cl_inv.size}) must match log2_abundance columns ({N}).")
        P_cl = int(cl_uniq.size)
        if P_cl < 2:
            raise ValueError(f"clusters must contain at least 2 unique clusters, got {P_cl}.")

    # Validate X & contrast via GL(F)- and contrast-scale-invariant reduction
    Q_full, Q_null, w_dual_u, c_q_u, c_scale = _reduce_design_invariant(X_arr, c_arr)
    is_bin, case_m, ctrl_m, strata, n_strata, c_unit = _extract_binary_strata(
        Q_full, Q_null, w_dual_u, c_q_u, c_scale
    )
    wd_n = float(np.linalg.norm(w_dual_u))
    c_unit_eff = float(c_unit) if (is_bin and abs(float(c_unit)) > 0.0) else float(c_scale)
    v_c = (w_dual_u / wd_n) * (c_unit_eff / (c_scale * wd_n))

    # Step 0: Optional strictly label-blind normalization
    drift_details: dict[str, Any] | None = None
    if norm_mode == "monotone_mode_drift":
        drift_details = mode_spline_drift_normalize(
            Y_in,
            anchor_mask=anchor_mask,
            eta_max=eta_max,
            return_details=True,
        )
        Y = np.asarray(drift_details["normalized_log2"], dtype=np.float64)
    elif norm_mode == "mode":
        Y = np.asarray(mode_center_log2(Y_in), dtype=np.float64)
    else:
        Y = Y_in

    # Step 1: Observed both-arms proteins via v1.1/v2.0 C++ Huber-EB engine
    base_res = run_tmt_plex_proteomics(
        Y,
        X_arr,
        c_arr,
        plex_ids=cl_inv,
        c_huber=c_huber,
        variance_estimator=variance_estimator,
        eb_mode=eb_mode,
        eb_trend=bool(eb_trend),
        eb_robust=bool(eb_robust),
        use_native=bool(use_native),
        n_threads=int(n_threads),
        precursor_counts=prec_counts_arr,
        singleton_arm_backstop=False,
        mode_shift_warn_threshold=None,
    )

    p2_valid = np.asarray(base_res["valid_protein"], dtype=bool)
    p2_conv = np.asarray(base_res["converged"], dtype=bool)
    p2_p = np.asarray(base_res["p_raw"], dtype=np.float64)
    p2_lfc = np.asarray(base_res["lfc_log2"], dtype=np.float64)
    p2_se = np.asarray(base_res["se_log2"], dtype=np.float64)
    p2_t = np.asarray(base_res["t_stat"], dtype=np.float64)
    p2_df = np.asarray(base_res["df_eff"], dtype=np.float64)
    p2_sig = np.asarray(base_res["sigma_robust"], dtype=np.float64)
    unrep = (p2_se == 1e6) & (p2_t == 0.0) & (p2_p == 1.0)
    valid_part2 = (
        p2_valid
        & p2_conv
        & (~unrep)
        & np.isfinite(p2_p)
        & np.isfinite(p2_lfc)
        & np.isfinite(p2_se)
    )

    lfc_out = np.full(G, np.nan, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    t_out = np.full(G, np.nan, dtype=np.float64)
    df_out = np.full(G, np.nan, dtype=np.float64)
    p_out = np.full(G, np.nan, dtype=np.float64)
    is_gh_rescued = np.zeros(G, dtype=bool)
    sigma_used = np.full(G, np.nan, dtype=np.float64)
    null_scores_gn = np.zeros((G, N), dtype=np.float64)

    lfc_out[valid_part2] = p2_lfc[valid_part2]
    se_out[valid_part2] = p2_se[valid_part2]
    t_out[valid_part2] = p2_t[valid_part2]
    df_out[valid_part2] = p2_df[valid_part2]
    p_out[valid_part2] = np.clip(p2_p[valid_part2], 0.0, 1.0)
    sigma_used[valid_part2] = p2_sig[valid_part2]

    # Step 2: Strictly label-blind run-specific detection curves d_s(y)
    pi0_s, alpha_s, beta_s, pi0_glob = _fit_run_detection_curves(Y, link=link_mode, p_mcar=p_mcar)

    obs = np.isfinite(Y)
    n_obs_row = np.sum(obs, axis=1)
    Y_sorted_ab = np.ascontiguousarray(np.sort(np.where(obs, Y, np.inf), axis=1))
    mean_abund = np.divide(
        np.sum(np.ascontiguousarray(np.where(np.isfinite(Y_sorted_ab), Y_sorted_ab, 0.0)), axis=1),
        np.maximum(n_obs_row, 1),
        out=np.full(G, np.nan, dtype=np.float64),
        where=n_obs_row > 0,
    )

    # Fit 2D (A_g, log K_g) EB prior on exact OLS residual variances of valid_part2 proteins
    s2_ols_list: list[float] = []
    df_ols_list: list[float] = []
    ab_ols_list: list[float] = []
    k_ols_list: list[float] = []
    tau2_int_glob = 0.0

    idx_p2 = np.flatnonzero(valid_part2)
    if idx_p2.size >= 8:
        # Vectorized OLS residual variance extraction grouped by identical observation patterns
        obs_p2 = obs[idx_p2]
        packed_p2 = np.packbits(obs_p2, axis=1)
        by_pat: dict[bytes, list[int]] = {}
        for loc_i in range(idx_p2.size):
            by_pat.setdefault(packed_p2[loc_i].tobytes(), []).append(int(idx_p2[loc_i]))
        for g_list in by_pat.values():
            g_arr = np.asarray(g_list, dtype=np.int64)
            og = obs[g_arr[0]]
            Xg = X_arr[og]
            u_x, s_x, _ = np.linalg.svd(Xg, full_matrices=False)
            rk = int(np.sum(s_x > 1e-10 * float(s_x[0]))) if s_x.size > 0 else 0
            df_g = int(np.sum(og)) - rk
            if df_g >= 1:
                qx = u_x[:, :rk]
                Yg = Y[np.ix_(g_arr, np.flatnonzero(og))]
                res_g = Yg - (Yg @ qx) @ qx.T
                rss_v = np.sum(res_g * res_g, axis=1)
                ok_r = np.isfinite(rss_v) & (rss_v > 1e-12)
                if np.any(ok_r):
                    g_ok = g_arr[ok_r]
                    s2_ols_list.extend((rss_v[ok_r] / float(df_g)).tolist())
                    df_ols_list.extend([float(df_g)] * int(g_ok.size))
                    ab_ols_list.extend(np.mean(Yg[ok_r], axis=1).tolist())
                    if prec_counts_arr is not None:
                        k_ols_list.extend(prec_counts_arr[g_ok].tolist())
                    else:
                        k_ols_list.extend([1.0] * int(g_ok.size))

        # Estimate global between-stratum condition-interaction variance when stratified (n_strata >= 2)
        if is_bin and n_strata >= 2:
            excess_vars: list[float] = []
            for g in idx_p2:
                og = obs[g]
                d_s_list: list[float] = []
                v_s_list: list[float] = []
                for s_i in range(n_strata):
                    sm = strata == s_i
                    y0 = Y[g, og & sm & ctrl_m]
                    y1 = Y[g, og & sm & case_m]
                    if y0.size >= 2 and y1.size >= 2:
                        d_s_list.append(float(np.mean(y1) - np.mean(y0)))
                        s2_c = (float(np.sum((y0 - np.mean(y0)) ** 2)) + float(np.sum((y1 - np.mean(y1)) ** 2))) / float(
                            y0.size + y1.size - 2
                        )
                        v_s_list.append(s2_c * (1.0 / float(y0.size) + 1.0 / float(y1.size)))
                if len(d_s_list) >= 2:
                    excess_vars.append(max(float(np.var(d_s_list, ddof=1)) - float(np.mean(v_s_list)), 0.0))
            if excess_vars:
                tau2_int_glob = float(np.median(excess_vars))

    if len(s2_ols_list) >= 8:
        s2_ols_a = np.asarray(s2_ols_list, dtype=np.float64)
        df_ols_a = np.asarray(df_ols_list, dtype=np.float64)
        ab_ols_a = np.asarray(ab_ols_list, dtype=np.float64)
        k_ols_a = np.asarray(k_ols_list, dtype=np.float64)
        s2_med_bg = float(np.median(s2_ols_a))
        q25_ab = float(np.quantile(ab_ols_a, 0.25))
        low_ab_m = ab_ols_a <= q25_ab
        s2_low_floor = max(float(np.median(s2_ols_a[low_ab_m])) if np.any(low_ab_m) else s2_med_bg, s2_med_bg)
        ls0_all, d0_all, d0_glob, _ = _fit_2d_ak_eb_surface(
            np.log(np.maximum(s2_ols_a, 1e-12)),
            df_ols_a,
            ab_ols_a,
            mean_abund,
            k_ols_a if prec_counts_arr is not None else None,
            prec_counts_arr,
            eb_trend=bool(eb_trend),
            eb_robust=bool(eb_robust),
            d0_cap=50.0,
            d0_combine="min",
            d0_k_cap=12.0,
        )
    else:
        # Small-panel fallback: within-(stratum, arm) pooled variance
        row_vars: list[float] = []
        for g_bg in np.flatnonzero(n_obs_row >= 2):
            og = obs[g_bg]
            if is_bin:
                rss_bg = 0.0
                df_bg = 0
                for s_i in range(n_strata):
                    sm = strata == s_i
                    for am in (ctrl_m, case_m):
                        yv = Y[g_bg, og & sm & am]
                        if yv.size >= 2:
                            rss_bg += float(np.sum((yv - float(np.mean(yv))) ** 2))
                            df_bg += int(yv.size) - 1
                if df_bg >= 1:
                    row_vars.append(rss_bg / float(df_bg))
            else:
                yv = Y[g_bg, og]
                if yv.size >= 2:
                    row_vars.append(float(np.var(yv, ddof=1)))
        s2_med_bg = max(float(np.median(row_vars)) if row_vars else 0.25, 1e-4)
        s2_low_floor = s2_med_bg
        ls0_all = np.full(G, math.log(s2_med_bg), dtype=np.float64)
        d0_all = np.full(G, 3.0, dtype=np.float64)
        d0_glob = 3.0

    # Step 2b: Strictly arm-blind Spec 07.3 null Fisher info & baseline scale sigma0_null_blind
    gh_backend = "auto" if bool(use_native) else "python"
    use_nat_gh = bool(use_native) and has_exact_symbol("quickmaffs_gh_mnar_newton_f64")
    fi_res = compute_gh_mnar_null_fisher_info(
        Y, alpha_s, beta_s, pi0_s, link=link_mode, backend=gh_backend, n_threads=int(n_threads)
    )
    info0 = np.asarray(fi_res["info0"], dtype=np.float64)
    mu0_blind = np.asarray(fi_res["mu0"], dtype=np.float64)
    sig0_blind = np.asarray(fi_res["sigma0"], dtype=np.float64)
    s0_bg2 = float(fi_res["s0_bg2"])

    # Exported DonorEvidence randomization ledger uses strictly arm-blind sigma0_null_blind
    # and the restricted Gaussian null model Q_null uniformly across ALL testable/observed proteins
    # (never full-model p2_sig or arm-specific sig_a), guaranteeing exact finite-sample super-uniformity.
    if return_evidence and G > 0 and N > 0:
        idx_ev = np.flatnonzero(n_obs_row >= 2)
        if idx_ev.size > 0:
            ev_max_iter = max(int(max_iter), 35)
            ev_tol = min(float(tol), 1e-11)
            if use_nat_gh:
                ns_bat = gh_mnar_newton_batch(
                    Y[idx_ev],
                    sig0_blind[idx_ev],
                    Q_null,
                    None,
                    alpha_s,
                    beta_s,
                    pi0_s,
                    link=link_mode,
                    null_only=True,
                    max_iter=ev_max_iter,
                    tol=ev_tol,
                    n_threads=int(n_threads),
                    backend="native",
                )
                null_scores_gn[idx_ev] = ns_bat["null_scores"]
            else:
                for g in idx_ev:
                    null_scores_gn[g] = _fit_joint_null_scores_row(
                        Y[g], Q_null, float(sig0_blind[g]), alpha_s, beta_s, pi0_s, link=link_mode, backend=gh_backend
                    )

    # Step 3: Joint GH-16 MNAR composite quasi-likelihood rescue on boundary / sparse-arm proteins
    # Spec 02.3: ultra-sparse n_obs < 2 or 0 vs 1 marked untestable; 0v2, 0v3, 1v2, 1v3 rescued!
    is_adaptive_h = isinstance(c_huber, str) and c_huber.strip().lower() == "adaptive"
    c_h_num = 1.8 if is_adaptive_h else float(c_huber)

    candidates = np.flatnonzero((~valid_part2) & (n_obs_row >= 2))
    if cl_inv is not None:
        # Clustered Step 3: exact hierarchical 24-pt GH MNAR cluster marginal likelihood
        # + contrast-specific & full-space Bell-McCaffrey CR2 cluster overdispersion + panel-wide Phipson EB.
        if candidates.size > 0:
            sig_b_est, sig_eps_est, pi_plex_est = _estimate_cluster_variance_components(
                Y,
                Q_full,
                valid_part2,
                mean_abund,
                cl_inv,
                P_cl,
                p_mcar=p_mcar,
                pi0_glob=pi0_glob,
                s2_fallback=s2_low_floor,
            )
            lvi_sqrt = math.sqrt(lvi_f)
            sig_b_use = sig_b_est * lvi_sqrt
            sig_eps_use = sig_eps_est * lvi_sqrt
            if pi_plex_est > 0.0:
                pi0_ch = np.clip((pi0_s - pi_plex_est) / max(1.0 - pi_plex_est, 1e-6), 0.0, 1.0 - 1e-6)
            else:
                pi0_ch = pi0_s.copy()

            # Dimensionless GL(F)- & contrast-scale-invariant predictor scaling for non-binary contrasts
            if is_bin:
                v_c_fit = v_c
                lfc_scale_cl = c_unit_eff
            else:
                v_rms = math.sqrt(float(np.mean(v_c * v_c))) if v_c.size > 0 else 0.0
                if v_rms > 0.0 and math.isfinite(v_rms):
                    v_c_fit = v_c / v_rms
                    lfc_scale_cl = c_unit_eff / v_rms
                else:
                    v_c_fit = v_c
                    lfc_scale_cl = c_unit_eff

            C_cl_mat: np.ndarray | None = None
            if P_cl <= 512:
                C_cl_mat = np.zeros((P_cl, N), dtype=np.float64)
                C_cl_mat[cl_inv, np.arange(N)] = 1.0

            cl_rescued: list[tuple[int, dict[str, float]]] = []
            for g in candidates:
                g_i = int(g)
                og = obs[g_i]
                n_obs_cl_g = int(np.sum(np.bincount(cl_inv[og], minlength=P_cl) > 0))
                if n_obs_cl_g < 2:
                    continue
                rg = _fit_hier_gh_mnar_clustered_row(
                    Y[g_i],
                    Q_null,
                    v_c_fit,
                    cl_inv,
                    P_cl,
                    C_cl_mat,
                    sig_b_use,
                    sig_eps_use,
                    alpha_s,
                    beta_s,
                    pi0_ch,
                    pi_plex_est,
                    tau_beta=tb_f,
                    link=link_mode,
                    max_iter=int(max_iter),
                    tol=float(tol),
                    backend=gh_backend,
                )
                if rg is not None:
                    cl_rescued.append((g_i, rg))

            if cl_rescued:
                n_res_cl = len(cl_rescued)
                deffs_cl = np.asarray([max(float(rg["deff_h1"]), 1e-4) for _, rg in cl_rescued], dtype=np.float64)
                dfs_cl = np.asarray([max(float(rg["df_raw"]), 1.0) for _, rg in cl_rescued], dtype=np.float64)
                pos_d = np.isfinite(deffs_cl) & (deffs_cl > 1e-6)
                if int(np.sum(pos_d)) >= 10:
                    d0_cl, s0_cl, _ = _smyth_eb_robust(
                        deffs_cl[pos_d], dfs_cl[pos_d], robust=bool(eb_robust), d0_cap=20.0
                    )
                    s0_cl = max(float(s0_cl), 1.0)
                    d0_cl = max(float(d0_cl), 0.0)
                else:
                    d0_cl = 0.0
                    s0_cl = 1.0

                # Vectorized panel-wide Phipson empirical midrank attenuation across all rescued proteins
                if d0_cl > 0.0:
                    if eb_robust:
                        r_rat_all = deffs_cl / s0_cl
                        att_all = np.asarray(
                            _phipson_arm_attenuation(r_rat_all, dfs_cl, d0_cl), dtype=np.float64
                        )
                        d0_eff_all = np.where((att_all < 1e-4) & (r_rat_all > 1.0), 0.0, d0_cl * att_all)
                    else:
                        d0_eff_all = np.full(n_res_cl, d0_cl, dtype=np.float64)
                else:
                    d0_eff_all = np.zeros(n_res_cl, dtype=np.float64)

                sig_tot_cl = math.hypot(sig_b_use, sig_eps_use)
                for loc_k, (g_i, rg) in enumerate(cl_rescued):
                    dh = float(deffs_cl[loc_k])
                    df1 = float(dfs_cl[loc_k])
                    d0_eff = float(d0_eff_all[loc_k])
                    if d0_cl > 0.0:
                        dh_2s = max((df1 * dh + d0_eff * s0_cl) / max(df1 + d0_eff, 1e-6), 1.0)
                        if eb_mode == "two_sided":
                            dh_post = dh_2s
                            df_post = df1 + d0_eff
                        else:
                            dh_post = max(dh, dh_2s, 1.0)
                            df_post = df1 + (
                                d0_eff
                                if s0_cl >= dh
                                else min(d0_eff, df1 * (dh_2s / max(dh, 1e-12)))
                            )
                    else:
                        dh_post = max(dh, 1.0)
                        df_post = df1

                    f_adj = max(float(rg["f_lrt"]) / dh_post, 0.0)
                    p_g = float(f_sf(f_adj, 1.0, df_post))
                    if not math.isfinite(p_g):
                        p_g = 1.0
                    p_g = min(1.0, max(0.0, p_g))
                    d_hat = float(rg["delta_hat"])
                    lfc_g = float(d_hat * lfc_scale_cl) if math.isfinite(d_hat) else 0.0
                    if f_adj > 0.0 and abs(lfc_g) > 0.0:
                        se_g = abs(lfc_g) / math.sqrt(f_adj)
                        t_g = math.copysign(math.sqrt(f_adj), lfc_g)
                    else:
                        se_g = abs(lfc_scale_cl) * math.sqrt(max(dh_post * float(rg["vn2_id"]), 1e-18))
                        t_g = 0.0

                    is_gh_rescued[g_i] = True
                    lfc_out[g_i] = lfc_g
                    se_out[g_i] = se_g
                    t_out[g_i] = t_g
                    df_out[g_i] = df_post
                    p_out[g_i] = p_g
                    sigma_used[g_i] = sig_tot_cl
    else:
        cand_g_list: list[int] = []
        cand_rss_list: list[float] = []
        cand_dfo_list: list[float] = []
        cand_s0_list: list[float] = []
        cand_d0_list: list[float] = []
        cand_mpen_list: list[float] = []

        for g in candidates:
            g_i = int(g)
            og = obs[g_i]
            n_o_tot = int(np.sum(og))
            if n_o_tot < 2:
                continue
            if is_bin:
                n0 = int(np.sum(og & ctrl_m))
                n1 = int(np.sum(og & case_m))
                if min(n0, n1) == 0 and max(n0, n1) < 2:
                    continue
                rss_o = 0.0
                df_o = 0
                n_act_strata = 0
                for s_i in range(n_strata):
                    sm = strata == s_i
                    if np.any(og & sm):
                        n_act_strata += 1
                    for am in (ctrl_m, case_m):
                        yv = Y[g_i, og & sm & am]
                        if yv.size >= 2:
                            rss_o += float(np.sum((yv - float(np.mean(yv))) ** 2))
                            df_o += int(yv.size) - 1
                if n_strata >= 2 and (n_act_strata == 1 or min(n0, n1) == 1):
                    multilab_pen = max(tau2_int_glob, 0.5 * s2_low_floor) if min(n0, n1) >= 1 else (
                        tau2_int_glob / max(float(n_act_strata), 1.0)
                    )
                else:
                    multilab_pen = (tau2_int_glob / max(float(n_act_strata), 1.0)) if (n_strata >= 2 and tau2_int_glob > 0.0) else 0.0
            else:
                Xg = X_arr[og]
                yg = Y[g_i, og]
                u_x, s_x, _ = np.linalg.svd(Xg, full_matrices=False)
                rk = int(np.sum(s_x > 1e-10 * float(s_x[0]))) if s_x.size > 0 else 0
                df_o = max(n_o_tot - rk, 0)
                if df_o >= 1:
                    qx = u_x[:, :rk]
                    res = yg - qx @ (qx.T @ yg)
                    rss_o = float(np.dot(res, res))
                else:
                    rss_o = 0.0
                multilab_pen = 0.0
                n_act_strata = 1

            s0_g = math.exp(float(ls0_all[g_i])) if math.isfinite(float(ls0_all[g_i])) else s2_low_floor
            s0_g = max(s0_g, s2_low_floor)
            d0_g = float(d0_all[g_i]) if (math.isfinite(float(d0_all[g_i])) and float(d0_all[g_i]) > 0.0) else max(float(d0_glob), 3.0)
            if is_bin and n_strata >= 2 and n_act_strata == 1:
                d0_g = min(d0_g, 6.0)

            cand_g_list.append(g_i)
            cand_rss_list.append(rss_o)
            cand_dfo_list.append(float(df_o))
            cand_s0_list.append(s0_g)
            cand_d0_list.append(d0_g)
            cand_mpen_list.append(multilab_pen)

        n_cand = len(cand_g_list)
        if n_cand > 0:
            cand_idx = np.asarray(cand_g_list, dtype=np.int64)
            rss_a = np.asarray(cand_rss_list, dtype=np.float64)
            dfo_a = np.asarray(cand_dfo_list, dtype=np.float64)
            s0_a = np.asarray(cand_s0_list, dtype=np.float64)
            d0_a = np.asarray(cand_d0_list, dtype=np.float64)
            mpen_a = np.asarray(cand_mpen_list, dtype=np.float64)

            d0_eff_a = d0_a.copy()
            has_dfo = dfo_a >= 1.0
            if np.any(has_dfo):
                r_a = (rss_a[has_dfo] / dfo_a[has_dfo]) / np.maximum(s0_a[has_dfo], 1e-12)
                a_p_v = np.asarray(_phipson_arm_attenuation(r_a, dfo_a[has_dfo], d0_a[has_dfo]), dtype=np.float64)
                d0_eff_a[has_dfo] = np.where((a_p_v < 1e-4) & (r_a > 1.0), 0.0, d0_a[has_dfo] * a_p_v)

            s2_post_a = lvi_f * ((rss_a + d0_eff_a * s0_a) / np.maximum(dfo_a + d0_eff_a, 1e-6)) + mpen_a
            sig_a = np.sqrt(np.maximum(s2_post_a, 1e-8))
            df_post_a = np.maximum(dfo_a + d0_eff_a, 1.0)
            ch_a = np.where((dfo_a <= 6.0) & is_adaptive_h, math.inf, c_h_num)

            if use_nat_gh:
                bat = gh_mnar_newton_batch(
                    Y[cand_idx],
                    sig_a,
                    Q_null,
                    v_c,
                    alpha_s,
                    beta_s,
                    pi0_s,
                    c_huber_eff=ch_a,
                    tau_beta=tb_f,
                    link=link_mode,
                    null_only=False,
                    max_iter=int(max_iter),
                    tol=float(tol),
                    n_threads=int(n_threads),
                    backend="native",
                )
                ok_b = bat["ok"]
                if np.any(ok_b):
                    sel = np.flatnonzero(ok_b)
                    g_ok = cand_idx[sel]
                    d_ok = bat["delta_hat"][sel]
                    f_ok = bat["f_lrt"][sel]
                    df_ok = df_post_a[sel]
                    sig_ok = sig_a[sel]
                    p_ok = np.asarray(f_sf(f_ok, 1.0, df_ok), dtype=np.float64)
                    p_ok = np.where(np.isfinite(p_ok), np.clip(p_ok, 0.0, 1.0), 1.0)
                    lfc_ok = np.where(np.isfinite(d_ok), d_ok * c_unit_eff, 0.0)
                    pos_fl = (f_ok > 0.0) & (np.abs(lfc_ok) > 0.0)
                    se_ok = np.where(
                        pos_fl,
                        np.abs(lfc_ok) / np.sqrt(np.maximum(f_ok, 1e-300)),
                        abs(c_unit_eff) * sig_ok * np.sqrt(2.0 / np.maximum(n_obs_row[g_ok].astype(np.float64), 1.0)),
                    )
                    t_ok = np.where(pos_fl, np.copysign(np.sqrt(np.maximum(f_ok, 0.0)), lfc_ok), 0.0)

                    is_gh_rescued[g_ok] = True
                    lfc_out[g_ok] = lfc_ok
                    se_out[g_ok] = se_ok
                    t_out[g_ok] = t_ok
                    df_out[g_ok] = df_ok
                    p_out[g_ok] = p_ok
                    sigma_used[g_ok] = sig_ok
            else:
                for ci_r in range(n_cand):
                    g_i = int(cand_idx[ci_r])
                    sig_g = float(sig_a[ci_r])
                    df_post = float(df_post_a[ci_r])
                    c_h_eff = float(ch_a[ci_r])
                    delta_hat, f_val, _, _, g_mu_null, ok_fit = _fit_gh_mnar_protein_row(
                        Y[g_i],
                        Q_null,
                        v_c,
                        np.full(N, sig_g, dtype=np.float64),
                        alpha_s,
                        beta_s,
                        pi0_s,
                        c_huber_eff=c_h_eff,
                        tau_beta=tb_f,
                        link=link_mode,
                        max_iter=int(max_iter),
                        tol=float(tol),
                        backend=gh_backend,
                    )
                    if not ok_fit:
                        continue
                    p_g = float(f_sf(f_val, 1.0, df_post))
                    if not math.isfinite(p_g):
                        p_g = 1.0
                    p_g = min(1.0, max(0.0, p_g))
                    lfc_g = float(delta_hat * c_unit_eff) if math.isfinite(delta_hat) else 0.0
                    if f_val > 0.0 and abs(lfc_g) > 0.0:
                        se_g = abs(lfc_g) / math.sqrt(f_val)
                        t_g = math.copysign(math.sqrt(f_val), lfc_g)
                    else:
                        se_g = abs(c_unit_eff) * sig_g * math.sqrt(2.0 / max(float(n_obs_row[g_i]), 1.0))
                        t_g = 0.0

                    is_gh_rescued[g_i] = True
                    lfc_out[g_i] = lfc_g
                    se_out[g_i] = se_g
                    t_out[g_i] = t_g
                    df_out[g_i] = df_post
                    p_out[g_i] = p_g
                    sigma_used[g_i] = sig_g

    # Step 4: Spec 07.3 Null-Ancillary Fisher-Information GRW / Box-Simplex IHW Weighting
    testable = (valid_part2 | is_gh_rescued) & np.isfinite(p_out)
    q_bh = bh_adjust(p_out)

    # Determine effective weighting regime (preserve legacy v3 fdr_method="ihw" when info_weighting="none")
    eff_iw = iw_mode
    if fdr_mode == "fi_ihw" and eff_iw == "none":
        eff_iw = "auto"

    w_info = np.where(testable, 1.0, np.nan)
    iw_used = "none"
    q_out = q_bh.copy()

    act_fi = testable & np.isfinite(p_out) & np.isfinite(info0) & (info0 > 0.0)
    g_act = int(np.sum(act_fi))

    if fdr_mode == "ihw" and eff_iw == "none":
        # Exact v3 backwards compatibility: legacy abundance-covariate IHW
        obs_y_f = np.isfinite(Y)
        n_obs_f = np.sum(obs_y_f, axis=1)
        mean_abund_v3 = np.divide(
            np.sum(np.where(obs_y_f, Y, 0.0), axis=1),
            np.maximum(n_obs_f, 1),
            out=np.full(G, np.nan, dtype=np.float64),
            where=n_obs_f > 0,
        )
        cov_v3 = np.where(is_gh_rescued, np.nan, mean_abund_v3)
        ihw_v3 = ihw_adjust(p_out, covariate=cov_v3, alpha=alpha_f, testable=testable)
        q_out = np.asarray(ihw_v3["q_ihw"], dtype=np.float64)
        w_info = np.asarray(ihw_v3["weights"], dtype=np.float64)
        iw_used = "none"
    elif eff_iw != "none" and g_act >= 100:
        i_knee = min(2.5, 0.15 * float(N)) / max(s0_bg2, 1e-4)
        i_act = info0[act_fi]
        w_raw_act = (i_act * i_act) / (i_act * i_act + i_knee * i_knee)
        mean_wr = float(np.mean(w_raw_act))
        w_prior_act = (w_raw_act / mean_wr) if (math.isfinite(mean_wr) and mean_wr > 0.0) else np.ones(g_act, dtype=np.float64)
        w_spread = float(np.max(w_prior_act) - np.min(w_prior_act))

        if w_spread >= 1e-3:
            use_ihw_branch = (eff_iw == "ihw") or (eff_iw == "auto" and g_act >= 2500)
            if use_ihw_branch and g_act >= 2500:
                log_i0 = np.where(act_fi, np.log(np.maximum(info0, 1e-300)), np.nan)
                ihw_res = _box_simplex_ihw_adjust(
                    p_out,
                    log_i0,
                    alpha=alpha_f,
                    n_folds=5,
                    min_bin_size=250,
                    weight_bounds=(0.10, 4.0),
                    testable=testable,
                    seed=0,
                )
                q_out = np.asarray(ihw_res["q_ihw"], dtype=np.float64)
                w_info = np.asarray(ihw_res["weights"], dtype=np.float64)
                iw_used = "none" if bool(ihw_res["used_fallback"]) else "ihw"
            elif eff_iw in ("auto", "grw") or (eff_iw == "ihw" and g_act < 2500):
                # Spec 07.3 p-value-blind GRW saturating Hill prior (100 <= G_act < 2,500)
                w_info_all = np.where(testable, 1.0, np.nan)
                w_info_all[act_fi] = w_prior_act
                p_w = np.full(G, np.nan, dtype=np.float64)
                p_w[testable] = np.minimum(1.0, p_out[testable] / np.maximum(w_info_all[testable], 1e-300))
                q_out = bh_adjust(p_w)
                w_info = w_info_all
                iw_used = "grw"

    evidence_obj: DonorEvidence | None = None
    if return_evidence and G > 0 and N > 0:
        evidence_obj = build_proteomics_donor_evidence(
            Y,
            X_arr,
            c_arr,
            feature_ids=feature_ids,
            sample_ids=sample_ids,
            clusters=clusters,
            null_run_scores=null_scores_gn,
            sigma_per_protein=sig0_blind,
            alpha_s=alpha_s,
            beta_s=beta_s,
            pi0_s=pi0_s,
            gh_link=link_mode,
        )

    out_res: dict[str, Any] = {
        "lfc_log2": lfc_out,
        "se_log2": se_out,
        "t_stat": t_out,
        "df_eff": df_out,
        "p_raw": p_out,
        "q_bh": q_bh,
        "q_fdr": q_out,
        "testable": testable,
        "is_gh_mnar_rescued": is_gh_rescued,
        "is_tobit_rescued": is_gh_rescued,
        "fisher_info_null": info0,
        "mu0_null_blind": mu0_blind,
        "sigma0_null_blind": sig0_blind,
        "info_weights": w_info,
        "info_weighting_used": iw_used,
        "p_mcar_est": pi0_glob,
        "pi0_per_run": pi0_s,
        "alpha_det_per_run": alpha_s,
        "beta_det_per_run": beta_s,
        "gh_link": link_mode,
        "tau_beta": tb_f,
        "normalization": norm_mode,
        "drift_details": drift_details,
        "base_result": base_res,
        "donor_evidence": evidence_obj,
    }
    return out_res


__all__ = [
    "summarize_peptides_huber",
    "run_tobit_mnar_de",
    "run_precursor_huber_tobit_de",
    "run_precursor_lmm_tobit_de",
    "mode_spline_drift_normalize",
    "compute_gh_mnar_null_fisher_info",
    "run_proteomics_gh_mnar_de",
    "build_proteomics_donor_evidence",
]
