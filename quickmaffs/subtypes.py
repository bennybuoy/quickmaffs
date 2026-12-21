"""Wave 3A: Hidden Responder Subpopulation Discovery, Unified Location-Scale
Joint Screening, and Conditional Driver Selection via Model-X Knockoffs.

All routines are pure NumPy + standard library (ZERO SciPy dependency):
1. ``discover_responder_subpopulations``:
   Exact SVD-dual excess-covariance spectral test with arm-label-blind gene
   selection, per-permutation covariate/arm residualization and re-standardization,
   Huber clipping, refitted leave-one-unit-out (patient or donor) outlier
   protection, and cluster-aware finite-sample label randomization calibration.
2. ``test_location_scale``:
   Joint location-scale screen combining mean-shift and mean-decoupled
   dispersion p-values via the Liu & Xie (2020) Cauchy Combination Test with
   overflow-free and cancellation-free tail arithmetic, partitioning genes into
   mutually exclusive biological categories.
3. ``knockoff_select``:
   Pure-NumPy second-order Gaussian Model-X knockoffs (Candès et al. 2018)
   with exact duplicate/collinearity protection, analytical Ledoit-Wolf
   shrinkage, log-barrier interior-point SDP optimization, KKT-verified
   swap-antisymmetric FISTA Huber-Lasso importance statistics, exact
   Barber-Candès knockoff+ / knockoff thresholds, and Ren & Barber (2024)
   e-value derandomization for ``n_knockoffs > 1``.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from ._identifiers import _validate_bool_mask, _validate_unit_ids
from .inference import bh_adjust
from .scale import (
    dispersion_unbiased_size_factors,
    library_size_factors,
    median_of_ratios_size_factors,
    normalize_norm_method,
)

_MAD_SCALE: float = 1.482602218505602
_IQR_SCALE: float = 1.3489795003921634


# ---------------------------------------------------------------------------
# Internal validation and linear-algebra helpers
# ---------------------------------------------------------------------------


def _validate_positive_float(val: object, name: str, *, allow_inf: bool = False) -> float:
    if isinstance(val, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a positive float, got {val!r}.")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive float, got {val!r}.") from exc
    if math.isnan(out) or out <= 0.0 or (not allow_inf and not math.isfinite(out)):
        raise ValueError(
            f"{name} must be strictly positive{' (or inf)' if allow_inf else ' and finite'}, got {val!r}."
        )
    return out


def _validate_unit_interval_open(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a float strictly in (0, 1), got {val!r}.")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float strictly in (0, 1), got {val!r}.") from exc
    if not math.isfinite(out) or not (0.0 < out < 1.0):
        raise ValueError(f"{name} must be strictly in (0, 1), got {val!r}.")
    return out


def _validate_int_ge(val: object, name: str, minimum: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}.")
    out = int(val)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}.")
    return out


def _orthonormal_basis(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return thin orthonormal column basis V (N x r) of M via column-scaled SVD.

    Scaling nonzero columns to unit L2 norm before SVD ensures extreme covariate
    units (e.g. 1e12) never drown out intercept or indicator columns.
    """
    if M.size == 0:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    col_norms = np.linalg.norm(M, axis=0)
    nz = col_norms > 0.0
    if not np.any(nz):
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    M_scaled = M[:, nz] / col_norms[None, nz]
    u, s, _ = np.linalg.svd(M_scaled, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    rank = int(np.sum(s > tol * s[0]))
    return np.ascontiguousarray(u[:, :rank], dtype=np.float64)


def _extract_nuisance_covariates(X_act: np.ndarray, is_case_act: np.ndarray) -> np.ndarray:
    """Extract columns of X_act not collinear with [1, is_case_act], scaled to unit norm.

    Returned matrix X_nuis is strictly label-independent so that nuisance
    projection and gene filtering never leak observed arm labels.
    """
    n_act = X_act.shape[0]
    if X_act.shape[1] == 0:
        return np.zeros((n_act, 0), dtype=np.float64)
    V_arm = _orthonormal_basis(
        np.column_stack([np.ones(n_act, dtype=np.float64), is_case_act.astype(np.float64)])
    )
    keep_cols: list[np.ndarray] = []
    for j in range(X_act.shape[1]):
        col = X_act[:, j]
        norm_c = float(np.linalg.norm(col))
        if norm_c <= 0.0:
            continue
        col_u = col / norm_c
        resid = col_u - V_arm @ (V_arm.T @ col_u)
        if float(np.linalg.norm(resid)) > 1e-8:
            keep_cols.append(col_u)
    if not keep_cols:
        return np.zeros((n_act, 0), dtype=np.float64)
    return np.column_stack(keep_cols)


def _huber_residualize(
    L: np.ndarray,
    V_M: np.ndarray,
    *,
    huber_k: float = 2.5,
    n_iter: int = 4,
) -> np.ndarray:
    """Robustly project out span(V_M) from each row of L (G x N) via Huber IRLS."""
    r = V_M.shape[1]
    if r == 0:
        return L.copy()

    R = L - (L @ V_M) @ V_M.T
    if not math.isfinite(huber_k) or n_iter <= 0:
        return R

    med = np.median(R, axis=1, keepdims=True)
    mad = _MAD_SCALE * np.median(np.abs(R - med), axis=1, keepdims=True)
    sd = np.std(R, axis=1, keepdims=True)
    scale = np.where(mad > 1e-6 * sd, mad, sd)
    active_genes = np.flatnonzero(
        (scale[:, 0] > 1e-12) & np.any(np.abs(R) > huber_k * scale, axis=1)
    )
    if active_genes.size == 0:
        return R

    R_out = R.copy()
    L_sub = L[active_genes]
    R_sub = R_out[active_genes]
    s_sub = np.maximum(scale[active_genes, 0], 1e-12)
    reg = 1e-10 * np.eye(r, dtype=np.float64)

    for _ in range(n_iter):
        u = np.abs(R_sub) / s_sub[:, None]
        w = np.where(u <= huber_k, 1.0, huber_k / np.maximum(u, 1e-12))
        A = np.einsum("ni,gn,nj->gij", V_M, w, V_M, optimize=True) + reg[None, :, :]
        rhs = np.einsum("ni,gn->gi", V_M, w * L_sub, optimize=True)
        try:
            beta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break
        R_sub = L_sub - beta @ V_M.T
        med_s = np.median(R_sub, axis=1, keepdims=True)
        mad_s = _MAD_SCALE * np.median(np.abs(R_sub - med_s), axis=1, keepdims=True)
        s_new = np.where(mad_s[:, 0] > 1e-12, mad_s[:, 0], s_sub)
        s_sub = np.maximum(s_new, 1e-12)

    R_out[active_genes] = R_sub
    return R_out


def _robust_row_scale(U: np.ndarray) -> np.ndarray:
    """Compute arm-label-blind robust scale per row of U (G x N) with IQR/SD fallbacks."""
    med = np.median(U, axis=1, keepdims=True)
    mad = _MAD_SCALE * np.median(np.abs(U - med), axis=1)
    q75, q25 = np.percentile(U, [75.0, 25.0], axis=1)
    iqr = (q75 - q25) / _IQR_SCALE
    sd = np.std(U, axis=1)
    return np.where(mad > 1e-6 * sd, mad, np.where(iqr > 1e-6 * sd, iqr, sd))


def _arm_effective_df(
    idx: np.ndarray,
    lev_w: np.ndarray,
    one_minus_h: np.ndarray,
    V_M: np.ndarray,
) -> float:
    """Exact OLS trace tr(C_A K_AA) for subset idx with K = diag(w) (I - V_M V_M^T) diag(w).

    Handles both uncapped (w_i^2 (1 - h_i) = 1) and leverage-capped samples
    exact-to-machine-precision:
        tr(C_A K_AA) = sum_{i in A} w_i^2 (1 - h_i) - (1/m) * (||w_A||^2 - ||V_{M,A}^T w_A||^2).
    """
    m = int(idx.size)
    if m <= 1:
        return 1.0
    w_a = lev_w[idx]
    diag_trace = float(np.sum((w_a * w_a) * one_minus_h[idx]))
    v_w = V_M[idx].T @ w_a
    quad = max(0.0, float(np.dot(w_a, w_a) - np.dot(v_w, v_w)))
    df = diag_trace - quad / float(m)
    return max(df, 1e-6)


def _factor_gram(K_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor symmetric PSD Gram matrix K_raw = Z^T Z = F^T F with F (r x N).

    Provided as an exact dual helper for G x G excess-covariance verification.
    """
    gamma, U_G = np.linalg.eigh(K_raw)
    g_max = float(gamma[-1]) if gamma.size else 0.0
    if not math.isfinite(g_max) or g_max <= 1e-14:
        n = K_raw.shape[0]
        return np.zeros((0, n), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
    keep = gamma > (1e-14 * g_max)
    g_pos = gamma[keep]
    U_pos = U_G[:, keep]
    sqrt_g = np.sqrt(g_pos)
    F = sqrt_g[:, None] * U_pos.T
    W_basis = U_pos * (1.0 / sqrt_g)[None, :]
    return np.ascontiguousarray(F, dtype=np.float64), np.ascontiguousarray(W_basis, dtype=np.float64)


def _factor_matrix_svd(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Economy SVD factor Z = Q_0 @ F with Q_0 orthonormal (G x r) and F (r x N).

    Avoids squaring the condition number (keeps singular values down to 1e-12 * s_max,
    i.e., eigenvalues down to 1e-24 * g_max).
    """
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    if s.size == 0 or not math.isfinite(float(s[0])) or float(s[0]) <= 1e-15:
        return np.zeros((Z.shape[0], 0), dtype=np.float64), np.zeros((0, Z.shape[1]), dtype=np.float64)
    keep = s > (1e-12 * float(s[0]))
    Q_0 = np.ascontiguousarray(u[:, keep], dtype=np.float64)
    F = np.ascontiguousarray(s[keep, None] * vt[keep, :], dtype=np.float64)
    return Q_0, F


def _excess_operator_from_F(
    F: np.ndarray,
    case_idx: np.ndarray,
    ctrl_idx: np.ndarray,
    df_case: float,
    df_ctrl: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact r x r symmetric excess covariance operator M = (1/df1) F1 F1^T - (1/df0) F0 F0^T."""
    F1 = F[:, case_idx]
    F1_c = F1 - np.mean(F1, axis=1, keepdims=True)
    F0 = F[:, ctrl_idx]
    F0_c = F0 - np.mean(F0, axis=1, keepdims=True)
    M = (F1_c @ F1_c.T) / float(df_case) - (F0_c @ F0_c.T) / float(df_ctrl)
    M = 0.5 * (M + M.T)
    return M, F1_c


def _gram_dual_excess_eigh(
    K_raw: np.ndarray,
    case_idx: np.ndarray,
    ctrl_idx: np.ndarray,
    df_case: float,
    df_ctrl: float,
    *,
    return_vectors: bool = False,
    n_components: int = 1,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact Gram-dual eigendecomposition of DeltaSigma = (1/df1) Z1 Z1^T - (1/df0) Z0 Z0^T.

    Returns only strictly positive eigenpairs (padding remaining slots with 0.0).
    """
    n1 = int(case_idx.size)
    n0 = int(ctrl_idx.size)
    if n1 < 2 or n0 < 2:
        zeros = np.zeros(max(1, n_components), dtype=np.float64)
        return zeros, None, None

    F, W_basis = _factor_gram(K_raw)
    if F.shape[0] == 0:
        zeros = np.zeros(max(1, n_components), dtype=np.float64)
        return zeros, None, None

    M_sym, F1_c = _excess_operator_from_F(F, case_idx, ctrl_idx, df_case, df_ctrl)
    evals, evecs = np.linalg.eigh(M_sym)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]

    lam1 = float(evals[0]) if evals.size else 0.0
    if not math.isfinite(lam1) or lam1 <= 0.0:
        zeros = np.zeros(max(1, n_components), dtype=np.float64)
        return zeros, None, None

    case_scores_1 = F1_c.T @ evecs[:, 0]
    if not return_vectors:
        return np.array([lam1], dtype=np.float64), case_scores_1, None

    k = min(int(n_components), int(evals.size))
    top_evals = np.zeros(k, dtype=np.float64)
    W_E = np.zeros((W_basis.shape[0], k), dtype=np.float64)
    pos = evals[:k] > 0.0
    if np.any(pos):
        top_evals[pos] = evals[:k][pos]
        W_E[:, pos] = W_basis @ evecs[:, :k][:, pos]
    return top_evals, case_scores_1, W_E


def _otsu_1d_split(values: np.ndarray, min_group: int = 2) -> tuple[float, float]:
    """Compute exact 1D Otsu threshold maximizing between-class variance with min_group >= 2."""
    n = int(values.size)
    if n < 2 * min_group:
        return float(np.inf), 0.0
    s = np.sort(values)
    total_var = float(np.var(s))
    if total_var <= 1e-18:
        return float(np.inf), 0.0

    csum = np.cumsum(s)
    total_sum = float(csum[-1])
    best_between = -1.0
    best_thresh = float(np.inf)

    for k in range(min_group, n - min_group + 1):
        if s[k] <= s[k - 1] + 1e-14:
            continue
        w0 = float(k) / float(n)
        w1 = float(n - k) / float(n)
        m0 = float(csum[k - 1]) / float(k)
        m1 = (total_sum - float(csum[k - 1])) / float(n - k)
        between = w0 * w1 * (m1 - m0) ** 2
        if between > best_between:
            best_between = between
            best_thresh = 0.5 * (float(s[k - 1]) + float(s[k]))

    if best_between < 0.0:
        return float(np.inf), 0.0
    return best_thresh, float(best_between / total_var)


def _fit_split_excess(
    L_sel: np.ndarray,
    X_nuis: np.ndarray,
    case_idx: np.ndarray,
    ctrl_idx: np.ndarray,
    clip_val: float,
    *,
    return_full_decomp: bool = False,
    n_components: int = 1,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Fit arm/nuisance Huber residualization, scaling, clipping, and exact SVD excess spectrum
    for a single (case_idx, ctrl_idx) subset of samples.

    Returns (top_evals, case_scores_1, raw_case_norms, Z_clip, Q_0, top_evecs).
    """
    n1 = int(case_idx.size)
    n0 = int(ctrl_idx.size)
    n_sub = n1 + n0
    k_ret = max(1, int(n_components))
    if n1 < 2 or n0 < 2:
        return np.zeros(k_ret, dtype=np.float64), None, None, None, None, None

    order = np.concatenate([case_idx, ctrl_idx])
    L_sub = L_sel[:, order]
    is_c = np.zeros(n_sub, dtype=np.float64)
    is_c[:n1] = 1.0

    # Build column-scaled orthonormal basis for [1, is_c, X_nuis]
    if X_nuis.shape[1] > 0:
        M_sub = np.column_stack([np.ones(n_sub, dtype=np.float64), is_c, X_nuis[order]])
    else:
        M_sub = np.column_stack([np.ones(n_sub, dtype=np.float64), is_c])
    V_M = _orthonormal_basis(M_sub)
    if n_sub - V_M.shape[1] < 2:
        return np.zeros(k_ret, dtype=np.float64), None, None, None, None, None

    hat_diag = np.sum(V_M * V_M, axis=1)
    one_minus_h = np.maximum(1.0 - hat_diag, 0.0)
    if np.any(one_minus_h <= 1e-6):
        return np.zeros(k_ret, dtype=np.float64), None, None, None, None, None
    lev_w = 1.0 / np.sqrt(np.maximum(one_minus_h, 0.1))

    R_sub = _huber_residualize(L_sub, V_M, huber_k=2.5, n_iter=4)
    U_sub = R_sub * lev_w[None, :]
    s_pool = _robust_row_scale(U_sub)
    valid = np.isfinite(s_pool) & (s_pool > 1e-8)
    if not np.any(valid):
        return np.zeros(k_ret, dtype=np.float64), None, None, None, None, None

    Z_std = np.zeros_like(U_sub)
    Z_std[valid] = U_sub[valid] / s_pool[valid, None]
    raw_case_norms = np.linalg.norm(Z_std[:, :n1], axis=0)
    Z_clip = np.clip(Z_std, -clip_val, clip_val) if math.isfinite(clip_val) else Z_std

    Q_0, F = _factor_matrix_svd(Z_clip)
    if F.shape[0] == 0:
        return np.zeros(k_ret, dtype=np.float64), None, raw_case_norms, Z_clip, None, None

    c_loc = np.arange(n1, dtype=np.intp)
    t_loc = np.arange(n1, n_sub, dtype=np.intp)
    df_c = _arm_effective_df(c_loc, lev_w, one_minus_h, V_M)
    df_0 = _arm_effective_df(t_loc, lev_w, one_minus_h, V_M)
    M_sym, F1_c = _excess_operator_from_F(F, c_loc, t_loc, df_c, df_0)

    evals, evecs = np.linalg.eigh(M_sym)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]

    lam1 = float(evals[0]) if evals.size else 0.0
    if not math.isfinite(lam1) or lam1 <= 0.0:
        return np.zeros(k_ret, dtype=np.float64), None, raw_case_norms, Z_clip, None, None

    case_scores_1 = F1_c.T @ evecs[:, 0]
    if not return_full_decomp:
        return np.array([lam1], dtype=np.float64), case_scores_1, raw_case_norms, None, None, None

    k_avail = min(k_ret, int(evals.size))
    top_evals = np.zeros(k_ret, dtype=np.float64)
    pos = evals[:k_avail] > 0.0
    top_evals[:k_avail][pos] = evals[:k_avail][pos]
    top_evecs = np.zeros((evecs.shape[0], k_ret), dtype=np.float64)
    if np.any(pos):
        top_evecs[:, :k_avail][:, pos] = evecs[:, :k_avail][:, pos]
    return top_evals, case_scores_1, raw_case_norms, Z_clip, Q_0, top_evecs


def _candidate_loo_units(
    L_sel: np.ndarray,
    case_idx: np.ndarray,
    case_scores: np.ndarray,
    raw_case_norms: np.ndarray,
    cluster_codes: np.ndarray | None,
) -> list[np.ndarray]:
    """Identify up to 3 deduplicated candidate case units to delete for refitted
    leave-one-unit-out outlier protection:
    1. Highest clipped-score leverage unit (``case_scores``)
    2. Highest pre-clipping residual-norm unit (``raw_case_norms``)
    3. Highest covariate-free raw expression deviation from case median (catches
       high-leverage X+Y masking outliers where OLS/IRLS fits through the outlier).

    Each returned item is the array of active-sample indices to remove (an entire
    donor/cluster across both arms when ``cluster_codes`` is provided).
    """
    abs_s = np.abs(case_scores)
    L_case = L_sel[:, case_idx]
    expr_dev_norms = np.linalg.norm(L_case - np.median(L_case, axis=1, keepdims=True), axis=0)

    if cluster_codes is not None:
        cl_case = cluster_codes[case_idx]
        uniq_cl = np.unique(cl_case)
        if uniq_cl.size < 3:
            return []
        best_s_cl = uniq_cl[0]
        best_s_val = -1.0
        best_r_cl = uniq_cl[0]
        best_r_val = -1.0
        best_e_cl = uniq_cl[0]
        best_e_val = -1.0
        for cl in uniq_cl:
            m_cl = cl_case == cl
            s_val = float(np.mean(abs_s[m_cl] ** 2))
            r_val = float(np.mean(raw_case_norms[m_cl] ** 2))
            e_val = float(np.mean(expr_dev_norms[m_cl] ** 2))
            if s_val > best_s_val:
                best_s_val = s_val
                best_s_cl = cl
            if r_val > best_r_val:
                best_r_val = r_val
                best_r_cl = cl
            if e_val > best_e_val:
                best_e_val = e_val
                best_e_cl = cl
        cands: list[int] = []
        for cl in (best_s_cl, best_r_cl, best_e_cl):
            if int(cl) not in cands:
                cands.append(int(cl))
        return [np.flatnonzero(cluster_codes == cl) for cl in cands]

    if case_idx.size < 3:
        return []
    cands_i: list[int] = []
    for pos in (
        int(np.argmax(abs_s)),
        int(np.argmax(raw_case_norms)),
        int(np.argmax(expr_dev_norms)),
    ):
        idx_val = int(case_idx[pos])
        if idx_val not in cands_i:
            cands_i.append(idx_val)
    return [np.array([i], dtype=np.intp) for i in cands_i]


def _eval_split_full_and_loo(
    L_sel: np.ndarray,
    X_nuis: np.ndarray,
    case_idx: np.ndarray,
    ctrl_idx: np.ndarray,
    clip_val: float,
    cluster_codes: np.ndarray | None,
) -> tuple[float, float]:
    """Compute (lambda_full, lambda_loo) with full per-split & per-deletion refitting."""
    ev_full, sc_1, raw_n, _, _, _ = _fit_split_excess(
        L_sel, X_nuis, case_idx, ctrl_idx, clip_val, return_full_decomp=False, n_components=1
    )
    lam_full = float(ev_full[0])
    if lam_full <= 0.0 or sc_1 is None or raw_n is None:
        return lam_full, 0.0

    drop_sets = _candidate_loo_units(L_sel, case_idx, sc_1, raw_n, cluster_codes)
    if not drop_sets:
        return lam_full, lam_full

    lam_loo = math.inf
    n_evaluated = 0
    for drop_ids in drop_sets:
        c_loo = case_idx[~np.isin(case_idx, drop_ids)]
        t_loo = ctrl_idx[~np.isin(ctrl_idx, drop_ids)]
        if c_loo.size < 2 or t_loo.size < 2:
            continue
        ev_d, _, _, _, _, _ = _fit_split_excess(
            L_sel, X_nuis, c_loo, t_loo, clip_val, return_full_decomp=False, n_components=1
        )
        lam_loo = min(lam_loo, float(ev_d[0]))
        n_evaluated += 1

    if n_evaluated == 0:
        return lam_full, 0.0
    return lam_full, lam_loo


def _permute_split(
    rng: np.random.Generator,
    n_act: int,
    n_case: int,
    is_case_obs: np.ndarray,
    cluster_codes: np.ndarray | None,
    within_cluster_var: bool,
    cl_members: list[np.ndarray] | None,
    cl_is_case: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one cluster-respecting permutation of (case_idx, ctrl_idx) in 0..n_act-1."""
    if cluster_codes is None:
        perm = rng.permutation(n_act)
        return perm[:n_case], perm[n_case:]

    assert cl_members is not None and cl_is_case is not None
    if within_cluster_var:
        is_case_perm = np.zeros(n_act, dtype=bool)
        for mem in cl_members:
            arm_vals = is_case_obs[mem]
            if np.any(arm_vals) and not np.all(arm_vals):
                is_case_perm[mem] = rng.permutation(arm_vals)
            else:
                is_case_perm[mem] = arm_vals
        return np.flatnonzero(is_case_perm), np.flatnonzero(~is_case_perm)

    p_cl = len(cl_members)
    perm_cl_case = rng.permutation(cl_is_case)
    is_case_perm = np.zeros(n_act, dtype=bool)
    for idx_c in range(p_cl):
        if perm_cl_case[idx_c]:
            is_case_perm[cl_members[idx_c]] = True
    return np.flatnonzero(is_case_perm), np.flatnonzero(~is_case_perm)


# ---------------------------------------------------------------------------
# 1. Hidden Responder Subpopulation Discovery
# ---------------------------------------------------------------------------


def discover_responder_subpopulations(
    counts: np.ndarray,
    X: np.ndarray | None,
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    *,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    top_genes: int = 2000,
    n_components: int = 3,
    n_perm: int = 200,
    huber_clip: float = 3.0,
    clusters: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Detect a hidden patient responder subpopulation activating a coordinated
    multi-gene transcriptional program inside ``case_mask`` relative to ``ctrl_mask``.

    Uses an exact SVD-dual excess-covariance spectral test with:
    - Arm-label-blind log-domain normalization and top-variance gene filtering
      (on nuisance-only residuals, zero observed-label leakage)
    - Full per-permutation refitting of arm-mean/nuisance Huber residualization,
      leverage normalization, pooled-MAD scaling, and Huber clipping (exact
      finite-sample randomization calibration under the exchangeable sharp null,
      and strictly invariant to additive shifts on the log2-normalized scale)
    - Refitted leave-one-unit-out (single patient or entire donor/cluster across
      both arms) outlier protection evaluated identically on observed and
      permuted assignments.

    Parameters
    ----------
    counts : np.ndarray, shape (G, N)
        Non-negative expression count matrix (genes x samples).
    X : np.ndarray, shape (N, P), optional
        Design / covariate matrix (arm-collinear columns are removed when
        extracting label-independent nuisance covariates, and re-projected per
        split alongside the split arm indicator).
    case_mask, ctrl_mask : array-like of bool or {0, 1}, length N
        Disjoint masks identifying case and control samples (>= 3 each).
    size_factors : array-like of float, length N, optional
        Pre-computed strictly positive size factors. If None, estimated via
        ``norm_method`` across the active ``case_mask | ctrl_mask`` samples.
    norm_method : str, default "unbiased"
        Size-factor method ("unbiased", "mor", or "library_size").
    top_genes : int, default 2000
        Maximum number of highest pooled-variance genes (arm-label-blind).
    n_components : int, default 3
        Number of leading positive excess-covariance components to extract.
    n_perm : int, default 200
        Number of label permutations for empirical calibration.
    huber_clip : float, default 3.0
        Symmetric Huber z-score clipping threshold (> 0, or inf to disable).
    clusters : array-like, length N, optional
        Cluster / donor identifiers for cluster-aware permutation and whole-donor
        leave-one-out deletion (requires >= 3 case clusters for multi-sample
        clusters).
    seed : int, default 0
        Random seed for reproducible permutation calibration.

    Returns
    -------
    dict[str, object]
        Dictionary containing ``p_subtype``, ``p_full``, ``lambda_obs``,
        ``lambda_loo``, ``eigenvalues``, ``perm_lambdas``, ``perm_lambdas_full``,
        ``outlier_ratio``, ``outlier_flagged``, ``patient_scores``,
        ``component_scores``, ``responder_mask``, ``gene_loadings``,
        ``component_loadings``, ``selected_genes``, ``ranked_genes``,
        ``n_case``, ``n_ctrl``, ``n_genes_used``, ``n_perm``.
    """
    Y = np.asarray(counts, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[0] < 1 or Y.shape[1] < 6:
        raise ValueError("counts must be a 2D array (G >= 1, N >= 6).")
    G, N = Y.shape
    if not np.all(np.isfinite(Y)) or np.any(Y < 0.0):
        raise ValueError("counts must contain finite non-negative values.")

    if X is None:
        X_in = np.ones((N, 1), dtype=np.float64)
    else:
        X_in = np.asarray(X, dtype=np.float64)
        if X_in.ndim == 1:
            X_in = X_in[:, None]
        if X_in.ndim != 2 or X_in.shape[0] != N:
            raise ValueError(f"X must have shape (N={N}, P), got {X_in.shape}.")
        if not np.all(np.isfinite(X_in)):
            raise ValueError("X must contain only finite values.")

    case_m = _validate_bool_mask(case_mask, "case_mask", N)
    ctrl_m = _validate_bool_mask(ctrl_mask, "ctrl_mask", N)
    if np.any(case_m & ctrl_m):
        raise ValueError("case_mask and ctrl_mask must be disjoint.")

    n_case = int(np.sum(case_m))
    n_ctrl = int(np.sum(ctrl_m))
    if n_case < 3 or n_ctrl < 3:
        raise ValueError(
            f"Need at least 3 case and 3 control samples; got n_case={n_case}, n_ctrl={n_ctrl}."
        )

    top_genes_i = _validate_int_ge(top_genes, "top_genes", 1)
    n_comp_i = _validate_int_ge(n_components, "n_components", 1)
    n_perm_i = _validate_int_ge(n_perm, "n_perm", 1)
    clip_val = _validate_positive_float(huber_clip, "huber_clip", allow_inf=True)
    nm = normalize_norm_method(norm_method)

    active_mask = case_m | ctrl_m
    active_idx = np.flatnonzero(active_mask)
    n_act = int(active_idx.size)
    is_case_act = case_m[active_idx]
    case_local = np.flatnonzero(is_case_act)
    ctrl_local = np.flatnonzero(~is_case_act)

    cluster_codes: np.ndarray | None = None
    within_cluster_var = False
    cl_members: list[np.ndarray] | None = None
    cl_is_case: np.ndarray | None = None
    if clusters is not None:
        cl_all = _validate_unit_ids(clusters, "clusters")
        if len(cl_all) != N:
            raise ValueError(f"clusters length ({len(cl_all)}) must match N={N}.")
        _, cluster_codes = np.unique(cl_all[active_idx], return_inverse=True)
        n_cl = int(cluster_codes.max()) + 1
        cl_members = [np.flatnonzero(cluster_codes == c) for c in range(n_cl)]
        n_mixed = 0
        cl_case_flags = np.zeros(n_cl, dtype=bool)
        for c_i, mem in enumerate(cl_members):
            has_case = bool(np.any(is_case_act[mem]))
            has_ctrl = bool(np.any(~is_case_act[mem]))
            if has_case and has_ctrl:
                n_mixed += 1
            cl_case_flags[c_i] = has_case
        if n_mixed > 0:
            within_cluster_var = True
            if int(np.unique(cluster_codes[case_local]).size) < 3:
                raise ValueError(
                    "Clustered responder discovery requires at least 3 case clusters for whole-donor LOO."
                )
        else:
            n_cl_case = int(np.sum(cl_case_flags))
            n_cl_ctrl = n_cl - n_cl_case
            if n_cl_case < 3 or n_cl_ctrl < 2:
                raise ValueError(
                    "Between-cluster responder discovery requires at least 3 case clusters and 2 control clusters."
                )
        cl_is_case = cl_case_flags

    # Size factors (computed arm-label-blind on active samples if not supplied)
    Y_act = Y[:, active_idx]
    if size_factors is not None:
        sf_in = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_in.shape != (N,):
            raise ValueError(f"size_factors length ({sf_in.shape[0]}) must match N={N}.")
        if not np.all(np.isfinite(sf_in)) or np.any(sf_in <= 0.0):
            raise ValueError("size_factors must be finite and strictly positive.")
        sf_act = sf_in[active_idx].copy()
    elif nm == "mor":
        sf_act = median_of_ratios_size_factors(Y_act)
    elif nm == "library_size":
        sf_act = library_size_factors(Y_act)
    else:
        sf_act = dispersion_unbiased_size_factors(Y_act)

    # Overflow-free log-domain transform: log2(Y / sf + 0.5)
    log_sf = np.log(sf_act)
    log_sf = log_sf - float(np.mean(log_sf))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_y = np.where(Y_act > 0.0, np.log(Y_act), -np.inf)
        L = np.logaddexp(log_y - log_sf[None, :], math.log(0.5)) / math.log(2.0)
    if not np.all(np.isfinite(L)):
        raise ValueError(
            "Non-finite values encountered in log-normalized counts; check counts and size_factors scale."
        )

    # Extract strictly label-independent nuisance covariates X_nuis
    X_nuis = _extract_nuisance_covariates(X_in[active_idx], is_case_act)
    M_obs_check = (
        np.column_stack([np.ones(n_act, dtype=np.float64), is_case_act.astype(np.float64), X_nuis])
        if X_nuis.shape[1] > 0
        else np.column_stack([np.ones(n_act, dtype=np.float64), is_case_act.astype(np.float64)])
    )
    V_obs_check = _orthonormal_basis(M_obs_check)
    if n_act - V_obs_check.shape[1] < 3:
        raise ValueError(
            f"Insufficient residual degrees of freedom ({n_act - V_obs_check.shape[1]}) after projecting covariates."
        )
    if np.any((1.0 - np.sum(V_obs_check * V_obs_check, axis=1)) <= 1e-6):
        raise ValueError("Covariate design leaves at least one active sample with zero residual leverage.")

    # Arm-label-blind gene selection on nuisance-only residuals (independent of arm labels!)
    M_nuis = (
        np.column_stack([np.ones(n_act, dtype=np.float64), X_nuis])
        if X_nuis.shape[1] > 0
        else np.ones((n_act, 1), dtype=np.float64)
    )
    V_nuis = _orthonormal_basis(M_nuis)
    R_nuis = L - (L @ V_nuis) @ V_nuis.T
    s_nuis = _robust_row_scale(R_nuis)
    valid_indices = np.flatnonzero(np.isfinite(s_nuis) & (s_nuis > 1e-8))

    # Consistent component output dimension across expressed and all-zero paths
    k_eff = min(n_comp_i, max(1, min(n_case - 1, G)))
    if valid_indices.size == 0:
        return {
            "p_subtype": 1.0,
            "p_full": 1.0,
            "lambda_obs": 0.0,
            "lambda_loo": 0.0,
            "eigenvalues": np.zeros(k_eff, dtype=np.float64),
            "perm_lambdas": np.zeros(n_perm_i, dtype=np.float64),
            "perm_lambdas_full": np.zeros(n_perm_i, dtype=np.float64),
            "outlier_ratio": 1.0,
            "outlier_flagged": False,
            "patient_scores": np.full(N, np.nan, dtype=np.float64),
            "component_scores": np.full((N, k_eff), np.nan, dtype=np.float64),
            "responder_mask": np.zeros(N, dtype=bool),
            "gene_loadings": np.zeros(G, dtype=np.float64),
            "component_loadings": np.zeros((G, k_eff), dtype=np.float64),
            "selected_genes": np.zeros(G, dtype=bool),
            "ranked_genes": np.zeros(0, dtype=np.intp),
            "n_case": n_case,
            "n_ctrl": n_ctrl,
            "n_genes_used": 0,
            "n_perm": n_perm_i,
        }

    # Exact deterministic tie-breaking by ascending gene index BEFORE truncation
    if valid_indices.size > top_genes_i:
        pooled_var = np.mean(R_nuis[valid_indices] ** 2, axis=1)
        order_all = np.lexsort((valid_indices, -pooled_var))
        sel_idx = valid_indices[order_all[:top_genes_i]]
    else:
        sel_idx = valid_indices

    n_genes_used = int(sel_idx.size)
    selected_genes = np.zeros(G, dtype=bool)
    selected_genes[sel_idx] = True
    L_sel = L[sel_idx]

    # Observed decomposition + refitted LOO statistic
    k_eff = min(n_comp_i, max(1, min(n_case - 1, n_genes_used)))
    top_evals, sc_obs_1, raw_obs_n, Z_clip_obs, Q_0_obs, evecs_obs = _fit_split_excess(
        L_sel,
        X_nuis,
        case_local,
        ctrl_local,
        clip_val,
        return_full_decomp=True,
        n_components=k_eff,
    )
    lam_obs = float(top_evals[0])
    if lam_obs > 0.0 and sc_obs_1 is not None and raw_obs_n is not None:
        drop_obs = _candidate_loo_units(L_sel, case_local, sc_obs_1, raw_obs_n, cluster_codes)
        if not drop_obs:
            lam_loo = lam_obs
        else:
            lam_loo = math.inf
            n_eval = 0
            for d_ids in drop_obs:
                c_l = case_local[~np.isin(case_local, d_ids)]
                t_l = ctrl_local[~np.isin(ctrl_local, d_ids)]
                if c_l.size < 2 or t_l.size < 2:
                    continue
                ev_d, _, _, _, _, _ = _fit_split_excess(
                    L_sel, X_nuis, c_l, t_l, clip_val, return_full_decomp=False, n_components=1
                )
                lam_loo = min(lam_loo, float(ev_d[0]))
                n_eval += 1
            if n_eval == 0:
                lam_loo = 0.0
    else:
        lam_loo = 0.0

    # Full per-permutation refit (exact randomization calibration, bounded O(G_sel * N) memory)
    rng = np.random.default_rng(seed)
    perm_lambdas = np.zeros(n_perm_i, dtype=np.float64)
    perm_lambdas_full = np.zeros(n_perm_i, dtype=np.float64)
    for b in range(n_perm_i):
        c_b, t_b = _permute_split(
            rng, n_act, n_case, is_case_act, cluster_codes, within_cluster_var, cl_members, cl_is_case
        )
        lf_b, ll_b = _eval_split_full_and_loo(L_sel, X_nuis, c_b, t_b, clip_val, cluster_codes)
        perm_lambdas_full[b] = lf_b
        perm_lambdas[b] = ll_b

    p_subtype = float((1 + int(np.sum(perm_lambdas >= lam_loo - 1e-12))) / float(1 + n_perm_i))
    p_full = float((1 + int(np.sum(perm_lambdas_full >= lam_obs - 1e-12))) / float(1 + n_perm_i))

    outlier_ratio = float(lam_obs / max(lam_loo, 1e-12)) if lam_obs > 0.0 else 1.0
    loo_null_q95 = float(np.quantile(perm_lambdas, 0.95)) if n_perm_i > 0 else 0.0
    outlier_flagged = bool(
        (n_perm_i >= 20)
        and (outlier_ratio > 1.5)
        and (p_subtype >= 0.10)
        and (lam_obs > max(loo_null_q95, 1e-12))
    )

    # Reconstruct strictly positive unit eigenpairs in R^G and control-centered sample scores
    comp_loadings = np.zeros((G, k_eff), dtype=np.float64)
    comp_scores = np.full((N, k_eff), np.nan, dtype=np.float64)
    comp_scores[active_idx, :] = 0.0

    if Z_clip_obs is not None and Q_0_obs is not None and evecs_obs is not None and lam_obs > 0.0:
        pos_comp = top_evals > 0.0
        V_sel = np.zeros((n_genes_used, k_eff), dtype=np.float64)
        if np.any(pos_comp):
            V_pos = Q_0_obs @ evecs_obs[:, pos_comp]
            norms = np.linalg.norm(V_pos, axis=0)
            ok = norms > 1e-12
            V_pos[:, ok] /= norms[ok]
            V_pos[:, ~ok] = 0.0
            V_sel[:, pos_comp] = V_pos

        # Z_clip_obs columns are ordered [case_local, ctrl_local]
        ctrl_mean = np.mean(Z_clip_obs[:, n_case:], axis=1, keepdims=True)
        Z_rel = Z_clip_obs - ctrl_mean
        scores_ord = Z_rel.T @ V_sel  # (n_act, k_eff)

        # Canonical sign orientation: minority bimodal group (or positive skew tail) is POSITIVE
        for j in range(k_eff):
            if not pos_comp[j]:
                continue
            sc_c = scores_ord[:n_case, j]
            t_o, sep_o = _otsu_1d_split(sc_c, min_group=2)
            n_hi = int(np.sum(sc_c >= t_o)) if math.isfinite(t_o) else 0
            n_lo = n_case - n_hi
            if sep_o >= 0.72 and n_hi >= 2 and n_lo >= 2 and n_hi != n_lo:
                # Orient so the smaller (minority) Otsu cluster sits on the POSITIVE side
                flip = n_lo < n_hi
            else:
                sc_centered = sc_c - float(np.mean(sc_c))
                sd_c = float(np.std(sc_centered))
                skew = float(np.mean(sc_centered ** 3)) / (sd_c ** 3) if sd_c > 1e-12 else 0.0
                if abs(skew) > 0.15:
                    flip = skew < 0.0
                else:
                    flip = float(np.sum(V_sel[:, j])) < 0.0
            if flip:
                V_sel[:, j] = -V_sel[:, j]
                scores_ord[:, j] = -scores_ord[:, j]

        # Scatter scores back to active_idx order
        scores_act = np.zeros((n_act, k_eff), dtype=np.float64)
        scores_act[case_local, :] = scores_ord[:n_case, :]
        scores_act[ctrl_local, :] = scores_ord[n_case:, :]
        comp_loadings[sel_idx, :] = V_sel
        comp_scores[active_idx, :] = scores_act

    gene_loadings = comp_loadings[:, 0].copy()
    patient_scores = comp_scores[:, 0].copy()

    # Inferential responder flagging: strictly gated on global p_subtype < 0.05
    responder_mask = np.zeros(N, dtype=bool)
    if lam_obs > 0.0 and p_subtype < 0.05 and not outlier_flagged:
        s_case = patient_scores[case_m]
        med_c = float(np.median(s_case))
        mad_c = float(_MAD_SCALE * np.median(np.abs(s_case - med_c)))
        if mad_c <= 1e-12:
            sd_c = float(np.std(s_case))
            mad_c = sd_c if sd_c > 1e-12 else 1.0
        z_rob = (s_case - med_c) / mad_c

        t_otsu, otsu_sep = _otsu_1d_split(s_case, min_group=2)
        cand_otsu = s_case >= t_otsu
        n_otsu = int(np.sum(cand_otsu))

        if (
            otsu_sep >= 0.72
            and n_otsu >= 2
            and (n_case - n_otsu) >= 2
            and float(np.min(z_rob[cand_otsu])) >= 2.0
        ):
            resp_local = cand_otsu
        else:
            resp_local = z_rob >= 2.5

        # Require >= 2 independent units (samples or distinct donors when clustered)
        n_units_flagged = (
            int(np.unique(cluster_codes[case_local[resp_local]]).size)
            if (cluster_codes is not None and np.any(resp_local))
            else int(np.sum(resp_local))
        )
        if n_units_flagged >= 2:
            responder_mask[np.flatnonzero(case_m)[resp_local]] = True

    abs_load = np.abs(gene_loadings[sel_idx])
    rank_ord = np.lexsort((sel_idx, -abs_load))
    ranked_genes = sel_idx[rank_ord]

    return {
        "p_subtype": p_subtype,
        "p_full": p_full,
        "lambda_obs": lam_obs,
        "lambda_loo": lam_loo,
        "eigenvalues": top_evals,
        "perm_lambdas": perm_lambdas,
        "perm_lambdas_full": perm_lambdas_full,
        "outlier_ratio": outlier_ratio,
        "outlier_flagged": outlier_flagged,
        "patient_scores": patient_scores,
        "component_scores": comp_scores,
        "responder_mask": responder_mask,
        "gene_loadings": gene_loadings,
        "component_loadings": comp_loadings,
        "selected_genes": selected_genes,
        "ranked_genes": ranked_genes,
        "n_case": n_case,
        "n_ctrl": n_ctrl,
        "n_genes_used": n_genes_used,
        "n_perm": n_perm_i,
    }


# ---------------------------------------------------------------------------
# 2. Unified Location-Scale Joint Screen (Cauchy Combination Test)
# ---------------------------------------------------------------------------


def _extract_result_testable(res: Mapping[str, object], n_genes: int) -> np.ndarray:
    """Extract optional boolean testable mask from a run_de / dispersion_test dict."""
    if "testable" in res and res["testable"] is not None:
        return _validate_bool_mask(res["testable"], "testable", n_genes)
    fit = res.get("fit")
    if isinstance(fit, Mapping) and "testable" in fit and fit["testable"] is not None:
        return _validate_bool_mask(fit["testable"], "fit['testable']", n_genes)
    return np.ones(n_genes, dtype=bool)


def _cct_pair_scalar(a: float, b: float) -> tuple[float, float]:
    """Overflow-free, cancellation-free two-component equal-weight Cauchy Combination Test.

    Uses exact trigonometric identities:
    - Both tiny (< 1e-15): overflow-free harmonic mean p = 2ab/(a+b) (exact even for subnormals).
    - One tiny (< 1e-15), one interior: p = 2a / (1 + pi*a*cot(pi*b)).
    - Near-complementary (a near 0, b near 1 or vice versa): exact identity
      T = -sin(pi*(a - (1 - b))) / (2 sin(pi*a) sin(pi*(1 - b))) avoiding cancellation.
    - Endpoint convention (ACAT / Liu et al. 2019): exact p == 1.0 paired with p < 1.0
      maps the point-mass 1.0 term to 0.5 (tan(0) = 0) so discrete zero-statistic
      p == 1.0 never cancels a strong hit in the other arm; any p == 0.0 yields 0.0.
    """
    if a == 0.0 or b == 0.0:
        return 0.0, math.inf
    if a >= 1.0 and b >= 1.0:
        return 1.0, -math.inf
    if a >= 1.0:
        a = 0.5
    if b >= 1.0:
        b = 0.5

    if a < 1e-15 and b < 1e-15:
        lo, hi = (a, b) if a <= b else (b, a)
        p_out = 2.0 * lo / (1.0 + lo / hi)
        t_out = (1.0 / (math.pi * p_out)) if p_out > 1e-305 else math.inf
        return min(1.0, max(0.0, p_out)), t_out

    if a < 1e-15 and (1.0 - b) >= 1e-15:
        cot_b = math.tan((0.5 - b) * math.pi)
        p_out = (2.0 * a) / (1.0 + math.pi * a * cot_b)
        t_out = (1.0 / (math.pi * p_out)) if p_out > 1e-305 else math.inf
        return min(1.0, max(0.0, p_out)), t_out

    if b < 1e-15 and (1.0 - a) >= 1e-15:
        cot_a = math.tan((0.5 - a) * math.pi)
        p_out = (2.0 * b) / (1.0 + math.pi * b * cot_a)
        t_out = (1.0 / (math.pi * p_out)) if p_out > 1e-305 else math.inf
        return min(1.0, max(0.0, p_out)), t_out

    if (a < 1e-6 and b > 1.0 - 1e-6) or (b < 1e-6 and a > 1.0 - 1e-6):
        small, large = (a, b) if a < b else (b, a)
        one_minus_large = 1.0 - large
        delta = small - one_minus_large
        num = -math.sin(math.pi * delta)
        den = 2.0 * math.sin(math.pi * small) * math.sin(math.pi * one_minus_large)
        if den == 0.0:
            return (0.0, math.inf) if delta < 0.0 else (1.0, -math.inf)
        t_val = num / den
        p_out = (math.atan(1.0 / t_val) / math.pi) if t_val > 0.0 else (0.5 - math.atan(t_val) / math.pi)
        return min(1.0, max(0.0, p_out)), t_val

    def _term(x: float) -> float:
        if x < 1e-15:
            return 1.0 / (math.pi * x)
        if 1.0 - x < 1e-15:
            return -1.0 / (math.pi * (1.0 - x))
        return math.tan((0.5 - x) * math.pi)

    t_val = 0.5 * _term(a) + 0.5 * _term(b)
    p_out = (math.atan(1.0 / t_val) / math.pi) if t_val > 0.0 else (0.5 - math.atan(t_val) / math.pi)
    return min(1.0, max(0.0, p_out)), t_val


def _cauchy_combine_pair(
    p1: np.ndarray,
    p2: np.ndarray,
    valid1: np.ndarray,
    valid2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized wrapper for exact two-component Cauchy Combination Test."""
    G = p1.shape[0]
    p_joint = np.full(G, np.nan, dtype=np.float64)
    t_stat = np.full(G, np.nan, dtype=np.float64)

    only1 = valid1 & (~valid2)
    only2 = valid2 & (~valid1)
    both = valid1 & valid2

    for mask, src in ((only1, p1), (only2, p2)):
        if np.any(mask):
            p_joint[mask] = np.clip(src[mask], 0.0, 1.0)
            for g in np.flatnonzero(mask):
                pf = float(p_joint[g])
                if pf <= 0.0:
                    t_stat[g] = math.inf
                elif pf >= 1.0:
                    t_stat[g] = -math.inf
                elif pf < 1e-15:
                    t_stat[g] = (1.0 / (math.pi * pf)) if pf > 1e-305 else math.inf
                elif 1.0 - pf < 1e-15:
                    t_stat[g] = -1.0 / (math.pi * (1.0 - pf))
                else:
                    t_stat[g] = math.tan((0.5 - pf) * math.pi)

    if np.any(both):
        idx_b = np.flatnonzero(both)
        a = p1[idx_b]
        b = p2[idx_b]
        # Fast vectorized path for ordinary interior pairs away from extreme tails/endpoints
        ordinary = (a >= 1e-6) & (a <= 1.0 - 1e-6) & (b >= 1e-6) & (b <= 1.0 - 1e-6)
        if np.any(ordinary):
            ao = a[ordinary]
            bo = b[ordinary]
            tr = 0.5 * np.tan((0.5 - ao) * math.pi) + 0.5 * np.tan((0.5 - bo) * math.pi)
            pr = np.where(
                tr > 0.0,
                np.arctan(1.0 / np.where(tr > 0.0, tr, 1.0)) / math.pi,
                0.5 - np.arctan(tr) / math.pi,
            )
            idx_o = idx_b[ordinary]
            p_joint[idx_o] = np.clip(pr, 0.0, 1.0)
            t_stat[idx_o] = tr

        if np.any(~ordinary):
            for pos in np.flatnonzero(~ordinary):
                g = int(idx_b[pos])
                p_joint[g], t_stat[g] = _cct_pair_scalar(float(a[pos]), float(b[pos]))

    return p_joint, t_stat


def test_location_scale(
    de_result: Mapping[str, object],
    disp_result: Mapping[str, object],
    *,
    use_scale_p: bool = False,
    alpha: float = 0.05,
) -> dict[str, object]:
    """Unified location-scale joint screen combining mean-shift and
    mean-decoupled differential dispersion via the Liu & Xie (2020) Cauchy
    Combination Test (tail-exact under bivariate normal / weak dependence, and
    exact under independence).

    Note on multiplicity and categories:
    - ``joint_sig = (q_joint < alpha)`` is the single BH-controlled omnibus
      discovery set across all testable genes.
    - The four positive biological categories (``pure_mean``, ``pure_variance``,
      ``joint_location_scale``, ``joint_only``) partition the union of marginal
      and joint rejections (``mean_sig | disp_sig | joint_sig``), while
      ``unchanged`` and ``untestable`` partition the remainder.

    Parameters
    ----------
    de_result : Mapping[str, object]
        Output dictionary from ``run_de(...)`` containing ``p_comp`` (and
        ``p_scale`` when ``use_scale_p=True``).
    disp_result : Mapping[str, object]
        Output dictionary from ``test_differential_dispersion(...)`` containing
        ``p_disp``.
    use_scale_p : bool, default False
        If True, use scale-uncertainty-propagated ``p_scale`` / ``q_scale`` from
        ``de_result`` instead of compositional ``p_comp`` / ``q_comp``.
    alpha : float, default 0.05
        FDR significance threshold strictly in (0, 1) for biological categories.

    Returns
    -------
    dict[str, object]
        Dictionary with ``p_mean``, ``q_mean``, ``p_disp``, ``q_disp``,
        ``p_joint``, ``q_joint``, ``cauchy_stat``, ``category``, ``counts``,
        ``mean_sig``, ``disp_sig``, ``joint_sig``, ``testable``,
        ``both_testable``, ``mean_testable``, ``disp_testable``, ``alpha``,
        and ``use_scale_p``.
    """
    if not isinstance(de_result, Mapping):
        raise TypeError("de_result must be a mapping (e.g. output of run_de).")
    if not isinstance(disp_result, Mapping):
        raise TypeError("disp_result must be a mapping (e.g. output of test_differential_dispersion).")
    if not isinstance(use_scale_p, (bool, np.bool_)):
        raise TypeError(f"use_scale_p must be a bool, got {type(use_scale_p).__name__}.")
    use_scale = bool(use_scale_p)
    alpha_f = _validate_unit_interval_open(alpha, "alpha")

    p_mean_key = "p_scale" if use_scale else "p_comp"
    q_mean_key = "q_scale" if use_scale else "q_comp"
    if p_mean_key not in de_result:
        raise KeyError(f"de_result is missing required key {p_mean_key!r}.")
    if "p_disp" not in disp_result:
        raise KeyError("disp_result is missing required key 'p_disp'.")

    p_mean = np.asarray(de_result[p_mean_key], dtype=np.float64)
    p_disp = np.asarray(disp_result["p_disp"], dtype=np.float64)
    if p_mean.ndim != 1 or p_disp.ndim != 1 or p_mean.shape != p_disp.shape:
        raise ValueError(
            f"p_mean ({p_mean.shape}) and p_disp ({p_disp.shape}) must be 1D arrays of equal length."
        )
    G = int(p_mean.shape[0])

    for arr, nm in ((p_mean, p_mean_key), (p_disp, "p_disp")):
        fin = np.isfinite(arr)
        if np.any(fin & ((arr < 0.0) | (arr > 1.0))):
            raise ValueError(f"Finite values in {nm} must lie in [0, 1].")

    t_mean = _extract_result_testable(de_result, G)
    t_disp = _extract_result_testable(disp_result, G)

    mean_valid = t_mean & np.isfinite(p_mean)
    disp_valid = t_disp & np.isfinite(p_disp)

    p_mean_clean = np.where(mean_valid, p_mean, np.nan)
    p_disp_clean = np.where(disp_valid, p_disp, np.nan)

    if q_mean_key in de_result and de_result[q_mean_key] is not None:
        q_mean_in = np.asarray(de_result[q_mean_key], dtype=np.float64)
        if q_mean_in.shape != (G,):
            raise ValueError(f"{q_mean_key} shape {q_mean_in.shape} does not match G={G}.")
        if np.any(np.isfinite(q_mean_in) & ((q_mean_in < 0.0) | (q_mean_in > 1.0))):
            raise ValueError(f"Finite values in {q_mean_key} must lie in [0, 1].")
        if np.any(mean_valid & (~np.isfinite(q_mean_in))):
            raise ValueError(f"{q_mean_key} contains non-finite values on testable genes.")
        q_mean = np.where(mean_valid, q_mean_in, np.nan)
    else:
        q_mean = bh_adjust(p_mean_clean)

    if "q_disp" in disp_result and disp_result["q_disp"] is not None:
        q_disp_in = np.asarray(disp_result["q_disp"], dtype=np.float64)
        if q_disp_in.shape != (G,):
            raise ValueError(f"q_disp shape {q_disp_in.shape} does not match G={G}.")
        if np.any(np.isfinite(q_disp_in) & ((q_disp_in < 0.0) | (q_disp_in > 1.0))):
            raise ValueError("Finite values in q_disp must lie in [0, 1].")
        if np.any(disp_valid & (~np.isfinite(q_disp_in))):
            raise ValueError("q_disp contains non-finite values on testable genes.")
        q_disp = np.where(disp_valid, q_disp_in, np.nan)
    else:
        q_disp = bh_adjust(p_disp_clean)

    p_joint, cauchy_stat = _cauchy_combine_pair(p_mean_clean, p_disp_clean, mean_valid, disp_valid)
    q_joint = bh_adjust(p_joint)

    joint_testable = mean_valid | disp_valid
    both_testable = mean_valid & disp_valid

    mean_sig = mean_valid & np.isfinite(q_mean) & (q_mean < alpha_f)
    disp_sig = disp_valid & np.isfinite(q_disp) & (q_disp < alpha_f)
    joint_sig = joint_testable & np.isfinite(q_joint) & (q_joint < alpha_f)

    category = np.full(G, "unchanged", dtype="<U20")
    category[~joint_testable] = "untestable"
    category[mean_sig & (~disp_sig)] = "pure_mean"
    category[(~mean_sig) & disp_sig] = "pure_variance"
    category[mean_sig & disp_sig] = "joint_location_scale"
    category[(~mean_sig) & (~disp_sig) & joint_sig] = "joint_only"

    cat_names = (
        "pure_mean",
        "pure_variance",
        "joint_location_scale",
        "joint_only",
        "unchanged",
        "untestable",
    )
    counts = {name: int(np.sum(category == name)) for name in cat_names}

    return {
        "p_mean": p_mean_clean,
        "q_mean": q_mean,
        "p_disp": p_disp_clean,
        "q_disp": q_disp,
        "p_joint": p_joint,
        "q_joint": q_joint,
        "cauchy_stat": cauchy_stat,
        "category": category,
        "counts": counts,
        "mean_sig": mean_sig,
        "disp_sig": disp_sig,
        "joint_sig": joint_sig,
        "testable": joint_testable,
        "both_testable": both_testable,
        "mean_testable": mean_valid,
        "disp_testable": disp_valid,
        "alpha": alpha_f,
        "use_scale_p": use_scale,
    }


# Prevent pytest from collecting public API function as a test case when imported.
test_location_scale.__test__ = False


# ---------------------------------------------------------------------------
# 3. Conditional Driver Selection via Model-X Second-Order Knockoffs
# ---------------------------------------------------------------------------


def _detect_exact_collinear_features(X_std: np.ndarray) -> np.ndarray:
    """Identify features deterministically determined by other columns of X_std.

    For exact duplicates (|r_jk| > 1 - 1e-8) or (when N > p) features participating
    in a rank-deficient linear dependence of the sample correlation matrix S,
    true Model-X conditional variance is 0, so their knockoff must satisfy s_j = 0
    (X_tilde_j = X_j, W_j = 0) to prevent artificial shrinkage-induced false positives.
    """
    N, p = X_std.shape
    if p <= 1:
        return np.zeros(p, dtype=bool)
    S = (X_std.T @ X_std) / float(N)
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 1.0)

    # Pairwise exact duplicates (valid for any N, p)
    S_off = np.abs(S.copy())
    np.fill_diagonal(S_off, 0.0)
    collinear = np.any(S_off > 1.0 - 1e-8, axis=1)

    # Full linear-dependence nullspace check when N > p
    if N > p:
        evals, evecs = np.linalg.eigh(S)
        null_mask = evals <= 1e-8
        if np.any(null_mask):
            null_proj = np.sum(evecs[:, null_mask] ** 2, axis=1)
            collinear |= null_proj > 1e-6
    return collinear


def _ledoit_wolf_corr(X_std: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf (2004) linear shrinkage of unit-variance correlation matrix."""
    N, p = X_std.shape
    S = (X_std.T @ X_std) / float(N)
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 1.0)
    if p <= 1:
        return np.ones((p, p), dtype=np.float64), 0.0

    diff = S - np.eye(p, dtype=np.float64)
    d2 = float(np.sum(diff * diff)) / float(p)
    if d2 <= 1e-14:
        return np.eye(p, dtype=np.float64), 1.0

    row_sq = np.sum(X_std * X_std, axis=1)
    b2_bar = (float(np.sum(row_sq * row_sq)) - float(N) * float(np.sum(S * S))) / (
        float(N) * float(N) * float(p)
    )
    b2 = min(max(b2_bar, 0.0), d2)
    delta = float(np.clip(b2 / d2, 1e-4, 1.0))

    sigma_hat = (1.0 - delta) * S + delta * np.eye(p, dtype=np.float64)
    sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)
    np.fill_diagonal(sigma_hat, 1.0)
    return sigma_hat, delta


def _solve_knockoff_s(sigma_hat: np.ndarray, *, margin: float = 1e-4) -> tuple[np.ndarray, float]:
    """Compute strictly feasible knockoff diagonal vector s in (0, 1]^p via a
    permutation-equivariant log-barrier interior-point SDP solver maximizing sum(s_j)
    subject to 2*Sigma - diag(s) >= tau * I_p and 0 < s <= 1.

    Returns (s, joint_min_eig) where joint_min_eig = min(eig(2*Sigma - diag(s)), min(s)).
    """
    p = sigma_hat.shape[0]
    if p == 1:
        return np.array([1.0], dtype=np.float64), 1.0

    evals = np.linalg.eigvalsh(sigma_hat)
    lam_min = float(evals[0])
    if lam_min <= 1e-10:
        raise ValueError("Shrunk covariance matrix is not strictly positive definite.")

    tau = min(margin, 0.25 * lam_min)
    s_init = min(1.0 - 1e-4, max(1e-6, 1.5 * lam_min - tau))
    s = np.full(p, s_init, dtype=np.float64)
    eye_p = np.eye(p, dtype=np.float64)

    # Interior-point Newton path maximizing sum(s) + mu*logdet(2*Sigma - diag(s) - tau*I)
    # + mu*sum(log(1 - s) + log(s))
    for mu in (0.5, 0.1, 0.02, 0.004):
        for _ in range(6):
            A = 2.0 * sigma_hat - np.diag(s) - tau * eye_p
            A = 0.5 * (A + A.T)
            e_a, v_a = np.linalg.eigh(A)
            if float(e_a[0]) <= 1e-12:
                break
            P = (v_a * (1.0 / e_a)[None, :]) @ v_a.T
            p_diag = np.diag(P)
            rem = np.maximum(1.0 - s, 1e-12)
            s_safe = np.maximum(s, 1e-12)
            grad = 1.0 - mu * p_diag - mu / rem + mu / s_safe
            H = mu * (P * P) + np.diag(mu / (rem * rem) + mu / (s_safe * s_safe)) + 1e-10 * eye_p
            try:
                ds = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            if float(np.max(np.abs(ds))) <= 1e-7:
                break

            alpha = 1.0
            for _ls in range(25):
                s_try = s + alpha * ds
                if np.all(s_try > 1e-8) and np.all(s_try < 1.0 - 1e-8):
                    A_try = 2.0 * sigma_hat - np.diag(s_try) - tau * eye_p
                    if float(np.linalg.eigvalsh(0.5 * (A_try + A_try.T))[0]) > 1e-10:
                        s = s_try
                        break
                alpha *= 0.5
            else:
                break

    for _ in range(12):
        schur_eig = float(np.linalg.eigvalsh(2.0 * sigma_hat - np.diag(s))[0])
        if schur_eig > 1e-8:
            break
        s *= 0.98

    e_sum = float(np.linalg.eigvalsh(2.0 * sigma_hat - np.diag(s))[0])
    e_diff = float(np.min(s))
    return s, min(e_sum, e_diff)


def _estimate_cluster_icc_per_feature(X_std: np.ndarray, cluster_codes: np.ndarray) -> np.ndarray:
    """Estimate per-feature intra-class correlation in [0, 1] across clusters."""
    N, p = X_std.shape
    uniq, counts = np.unique(cluster_codes, return_counts=True)
    if uniq.size <= 1 or np.all(counts <= 1):
        return np.zeros(p, dtype=np.float64)

    ss_between = np.zeros(p, dtype=np.float64)
    ss_within = np.zeros(p, dtype=np.float64)
    for cl, cnt in zip(uniq, counts):
        Xm = X_std[cluster_codes == cl]
        mean_c = np.mean(Xm, axis=0)
        ss_between += float(cnt) * (mean_c * mean_c)
        diff = Xm - mean_c[None, :]
        ss_within += np.sum(diff * diff, axis=0)

    df_b = float(uniq.size - 1)
    df_w = float(N - uniq.size)
    if df_b <= 0.0 or df_w <= 0.0:
        return np.zeros(p, dtype=np.float64)
    ms_b = ss_between / df_b
    ms_w = ss_within / df_w
    n0 = (float(N) - float(np.sum(counts * counts)) / float(N)) / df_b
    if n0 <= 1e-12:
        return np.zeros(p, dtype=np.float64)
    var_b = np.maximum(0.0, (ms_b - ms_w) / n0)
    denom = var_b + ms_w
    icc = np.where(denom > 1e-12, var_b / np.maximum(denom, 1e-12), 0.0)
    return np.clip(icc, 0.0, 1.0)


def _sample_gaussian_knockoff(
    X_std: np.ndarray,
    sigma_hat: np.ndarray,
    s: np.ndarray,
    Q_Z: np.ndarray,
    rng: np.random.Generator,
    *,
    cluster_codes: np.ndarray | None = None,
    cluster_icc: np.ndarray | None = None,
) -> np.ndarray:
    """Sample a second-order Gaussian Model-X knockoff matrix X_tilde (N x p)
    with symmetric unit-variance column matching.
    """
    N, p = X_std.shape
    inv_sig_s = np.linalg.solve(sigma_hat, np.diag(s))
    mu_ko = X_std - X_std @ inv_sig_s

    V = 2.0 * np.diag(s) - s[:, None] * inv_sig_s
    V = 0.5 * (V + V.T)
    try:
        L_V = np.linalg.cholesky(V)
    except np.linalg.LinAlgError:
        ev, ec = np.linalg.eigh(V)
        ev = np.maximum(ev, 0.0)
        L_V = ec * np.sqrt(ev)[None, :]

    if cluster_codes is not None and cluster_icc is not None and np.any(cluster_icc > 1e-6):
        n_cl = int(cluster_codes.max()) + 1
        u_cl = rng.standard_normal((n_cl, p))
        w_i = rng.standard_normal((N, p))
        E = np.sqrt(cluster_icc)[None, :] * u_cl[cluster_codes] + np.sqrt(1.0 - cluster_icc)[None, :] * w_i
    else:
        E = rng.standard_normal((N, p))

    r_z = Q_Z.shape[1]
    if r_z > 0 and N > r_z:
        E = E - Q_Z @ (Q_Z.T @ E)
        E *= math.sqrt(float(N) / float(N - r_z))

    X_tilde = mu_ko + E @ L_V.T
    # Match exact zero projection on Z and unit sample variance symmetrically with X_std
    if r_z > 0:
        X_tilde = X_tilde - Q_Z @ (Q_Z.T @ X_tilde)
    sd_t = np.sqrt(np.mean(X_tilde * X_tilde, axis=0))
    ok = sd_t > 1e-12
    X_tilde[:, ok] /= sd_t[None, ok]
    return X_tilde


def _huber_loss_and_grad_factor(r: np.ndarray, c_huber: float) -> tuple[float, np.ndarray]:
    """Return (mean Huber loss, psi_c(r)) for residual vector r."""
    if not math.isfinite(c_huber):
        return float(0.5 * np.mean(r * r)), r
    ar = np.abs(r)
    quad = ar <= c_huber
    loss = np.where(quad, 0.5 * r * r, c_huber * ar - 0.5 * c_huber * c_huber)
    psi = np.clip(r, -c_huber, c_huber)
    return float(np.mean(loss)), psi


def _kkt_residual(grad: np.ndarray, beta: np.ndarray, lam: float) -> float:
    """Exact L-infinity KKT subgradient violation for min f(beta) + lam * ||beta||_1."""
    nz = beta != 0.0
    viol = np.zeros_like(beta)
    if np.any(nz):
        viol[nz] = np.abs(grad[nz] + lam * np.sign(beta[nz]))
    if np.any(~nz):
        viol[~nz] = np.maximum(0.0, np.abs(grad[~nz]) - lam)
    return float(np.max(viol)) if viol.size else 0.0


def _fista_huber_lasso(
    A: np.ndarray,
    y: np.ndarray,
    lam: float,
    c_huber: float,
    lip: float,
    *,
    beta_init: np.ndarray | None = None,
    max_iter: int = 2000,
    tol: float = 1e-6,
) -> tuple[np.ndarray, bool]:
    """Swap-equivariant FISTA solver with adaptive gradient restart and exact KKT
    optimality check for min_beta (1/N) sum rho_c(y_i - (A beta)_i) + lam ||beta||_1.

    Returns (beta_hat, converged).
    """
    N, d = A.shape
    inv_N = 1.0 / float(N)
    step = 1.0 / max(lip, 1e-12)
    thresh = lam * step

    beta = np.zeros(d, dtype=np.float64) if beta_init is None else beta_init.copy()
    z = beta.copy()
    t = 1.0
    converged = False

    for it in range(max_iter):
        r = y - A @ z
        psi = r if not math.isfinite(c_huber) else np.clip(r, -c_huber, c_huber)
        grad_z = -(inv_N * (A.T @ psi))
        u = z - step * grad_z
        beta_new = np.sign(u) * np.maximum(np.abs(u) - thresh, 0.0)

        diff = beta_new - beta
        max_diff = float(np.max(np.abs(diff)))
        # Check exact KKT residual when iterate step is small or periodically
        if (max_diff <= 0.1 * tol * (1.0 + float(np.max(np.abs(beta_new))))) or ((it + 1) % 50 == 0):
            r_b = y - A @ beta_new
            psi_b = r_b if not math.isfinite(c_huber) else np.clip(r_b, -c_huber, c_huber)
            grad_b = -(inv_N * (A.T @ psi_b))
            kkt_scale = max(1.0, lam)
            if _kkt_residual(grad_b, beta_new, lam) <= tol * kkt_scale:
                return beta_new, True

        if float(np.dot(z - beta_new, diff)) > 0.0:
            t_new = 1.0
            z = beta_new.copy()
        else:
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            z = beta_new + ((t - 1.0) / t_new) * diff

        beta = beta_new
        t = t_new

    # Final KKT check at iteration cap
    r_f = y - A @ beta
    psi_f = r_f if not math.isfinite(c_huber) else np.clip(r_f, -c_huber, c_huber)
    grad_f = -(inv_N * (A.T @ psi_f))
    converged = _kkt_residual(grad_f, beta, lam) <= tol * max(1.0, lam)
    return beta, converged


def _build_cv_folds(N: int, n_folds: int, cluster_codes: np.ndarray | None) -> list[np.ndarray]:
    """Deterministic sample- or cluster-grouped folds (independent of feature columns)."""
    if cluster_codes is None:
        k = min(n_folds, N)
        idx = np.arange(N, dtype=np.intp)
        return [idx[f::k] for f in range(k)]

    uniq = np.unique(cluster_codes)
    if uniq.size < 2:
        raise ValueError("Clustered knockoff selection requires at least 2 unique clusters.")
    k = min(n_folds, int(uniq.size))
    folds: list[list[np.ndarray]] = [[] for _ in range(k)]
    for i, cl in enumerate(uniq):
        folds[i % k].append(np.flatnonzero(cluster_codes == cl))
    return [np.concatenate(parts) for parts in folds if parts]


def _cv_huber_lasso_knockoff(
    A: np.ndarray,
    y: np.ndarray,
    c_huber: float,
    folds: list[np.ndarray],
    *,
    n_lambda: int = 20,
) -> tuple[np.ndarray, float, bool]:
    """Cross-validated Huber-Lasso on augmented design A = [X, X_tilde] (swap-invariant)."""
    N, d = A.shape
    psi_0 = y if not math.isfinite(c_huber) else np.clip(y, -c_huber, c_huber)
    lam_max = float(np.max(np.abs(A.T @ psi_0))) / float(N)
    if not math.isfinite(lam_max) or lam_max <= 1e-12:
        return np.zeros(d, dtype=np.float64), 0.0, True

    lam_ratio = 0.01 if N > d else 0.05
    # Include exact lam_max at top of grid so CV can choose the all-zero null fit
    lam_grid = lam_max * np.geomspace(1.0, lam_ratio, n_lambda)

    def _lip(M: np.ndarray) -> float:
        m_r, m_c = M.shape
        G_m = (M @ M.T) if m_r <= m_c else (M.T @ M)
        G_m = 0.5 * (G_m + G_m.T)
        ev_max = float(np.linalg.eigvalsh(G_m)[-1])
        return max(ev_max / float(m_r), 1e-12)

    cv_losses = np.zeros(n_lambda, dtype=np.float64)
    n_folds_used = len(folds)
    all_idx = np.arange(N, dtype=np.intp)

    for val_idx in folds:
        tr_mask = np.ones(N, dtype=bool)
        tr_mask[val_idx] = False
        tr_idx = all_idx[tr_mask]
        if tr_idx.size < 2 or val_idx.size < 1:
            continue
        A_tr, y_tr = A[tr_idx], y[tr_idx]
        A_va, y_va = A[val_idx], y[val_idx]
        lip_tr = _lip(A_tr)
        beta_warm = np.zeros(d, dtype=np.float64)
        for j, lam in enumerate(lam_grid):
            beta_warm, _ = _fista_huber_lasso(
                A_tr, y_tr, float(lam), c_huber, lip_tr, beta_init=beta_warm, max_iter=800, tol=1e-4
            )
            val_loss, _ = _huber_loss_and_grad_factor(y_va - A_va @ beta_warm, c_huber)
            cv_losses[j] += val_loss / float(n_folds_used)

    best_j = int(np.argmin(cv_losses))
    lam_best = float(lam_grid[best_j])

    lip_full = _lip(A)
    beta_full = np.zeros(d, dtype=np.float64)
    converged = True
    for j in range(best_j + 1):
        tol_step = 1e-6 if j == best_j else 1e-4
        max_it = 3000 if j == best_j else 500
        beta_full, converged = _fista_huber_lasso(
            A, y, float(lam_grid[j]), c_huber, lip_full, beta_init=beta_full, max_iter=max_it, tol=tol_step
        )
    return beta_full, lam_best, converged


def _knockoff_threshold(W: np.ndarray, q: float, *, offset: int) -> float:
    """Exact Barber-Candes knockoff (offset=0) or knockoff+ (offset=1) threshold (zero slack)."""
    abs_w = np.abs(W)
    pos_vals = np.unique(abs_w[abs_w > 0.0])
    if pos_vals.size == 0:
        return math.inf
    for t in pos_vals:
        n_neg = int(np.sum(W <= -t))
        n_pos = int(np.sum(W >= t))
        fdp_hat = float(offset + n_neg) / float(max(1, n_pos))
        if fdp_hat <= q:
            return float(t)
    return math.inf


def _ebh_select(e_values: np.ndarray, q: float) -> np.ndarray:
    """Exact e-BH procedure (Wang & Ramdas 2022) at FDR level q (zero slack)."""
    p = int(e_values.size)
    selected = np.zeros(p, dtype=bool)
    if p == 0:
        return selected
    order = np.argsort(e_values)[::-1]
    e_sorted = e_values[order]
    ranks = np.arange(1, p + 1, dtype=np.float64)
    thresholds = float(p) / (q * ranks)
    passing = np.flatnonzero(e_sorted >= thresholds)
    if passing.size > 0:
        k_star = int(passing[-1]) + 1
        selected[order[:k_star]] = True
    return selected


def knockoff_select(
    X_features: np.ndarray,
    y_outcome: np.ndarray,
    *,
    Z_confounders: np.ndarray | None = None,
    fdr: float = 0.10,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    n_knockoffs: int = 1,
    seed: int = 0,
) -> dict[str, object]:
    """Select conditionally associated features (Y not-indep X_j | X_{-j}, Z) via
    second-order Gaussian Model-X Knockoffs (Candès et al. 2018, JRSS-B) with
    pure-NumPy KKT-verified Huber-Lasso importance statistics.

    Note: As a second-order plug-in Gaussian knockoff procedure, FDR control is
    exact under the Gaussian feature law with known covariance and approximate
    under plug-in Ledoit-Wolf estimation or non-Gaussian features. Exact
    duplicate / linearly dependent columns automatically receive s_j = 0
    (X_tilde_j = X_j, W_j = 0) so shrinkage never creates spurious discoveries.
    Confounders ``Z_confounders`` are adjusted linearly via FWL projection.

    Parameters
    ----------
    X_features : np.ndarray, shape (N, p)
        Candidate predictor / module / regulator matrix (samples x features).
    y_outcome : np.ndarray, shape (N,)
        Continuous clinical or biological outcome vector.
    Z_confounders : np.ndarray, shape (N, q) or (N,), optional
        Nuisance confounders to condition on linearly via FWL projection.
    fdr : float, default 0.10
        Target False Discovery Rate strictly in (0, 1).
    clusters : array-like, length N, optional
        Cluster / donor identifiers (>= 2 unique clusters) for cluster-grouped
        CV folds and per-feature cluster ICC knockoff sampling.
    c_huber : float, default 1.8
        Huber loss cutoff (> 0, or inf for standard squared-loss Lasso).
    n_knockoffs : int, default 1
        Number of knockoff realizations. When ``n_knockoffs == 1``, uses exact
        Barber-Candès knockoff+ selection; when ``n_knockoffs > 1``, aggregates
        via Ren & Barber (2024) e-values + e-BH.
    seed : int, default 0
        Random seed for reproducible knockoff sampling.

    Returns
    -------
    dict[str, object]
        Dictionary with ``selected``, ``selected_knockoff``, ``W``, ``W_copies``,
        ``beta_orig``, ``beta_knockoff``, ``threshold_plus``, ``threshold``,
        ``thresholds_plus``, ``e_values``, ``selection_freq``,
        ``selection_freq_knockoff``, ``active_features``, ``n_active_features``,
        ``sigma_hat``, ``s_diag``, ``shrinkage``, ``joint_min_eig`` (full 2p x 2p
        joint covariance minimum eigenvalue), ``active_joint_min_eig`` (active
        non-collinear block minimum eigenvalue), ``lambda_cv``, ``converged``,
        ``fdr``, ``n_knockoffs``.
    """
    X_in = np.asarray(X_features, dtype=np.float64)
    if X_in.ndim != 2 or X_in.shape[0] < 6 or X_in.shape[1] < 1:
        raise ValueError("X_features must be a 2D array with N >= 6 samples and p >= 1 features.")
    N, p = X_in.shape
    if not np.all(np.isfinite(X_in)):
        raise ValueError("X_features must contain only finite values.")

    y_in = np.asarray(y_outcome, dtype=np.float64).reshape(-1)
    if y_in.shape != (N,):
        raise ValueError(f"y_outcome length ({y_in.shape[0]}) must match N={N}.")
    if not np.all(np.isfinite(y_in)):
        raise ValueError("y_outcome must contain only finite values.")

    fdr_f = _validate_unit_interval_open(fdr, "fdr")
    c_val = _validate_positive_float(c_huber, "c_huber", allow_inf=True)
    n_ko = _validate_int_ge(n_knockoffs, "n_knockoffs", 1)

    if Z_confounders is not None:
        Z_in = np.asarray(Z_confounders, dtype=np.float64)
        if Z_in.ndim == 1:
            Z_in = Z_in[:, None]
        if Z_in.ndim != 2 or Z_in.shape[0] != N:
            raise ValueError(f"Z_confounders must have shape (N={N}, q), got {Z_in.shape}.")
        if not np.all(np.isfinite(Z_in)):
            raise ValueError("Z_confounders must contain only finite values.")
        Z_aug = np.column_stack([np.ones(N, dtype=np.float64), Z_in])
    else:
        Z_aug = np.ones((N, 1), dtype=np.float64)

    Q_Z = _orthonormal_basis(Z_aug)
    if N - Q_Z.shape[1] < 4:
        raise ValueError("Insufficient residual degrees of freedom after conditioning on Z_confounders.")

    cluster_codes: np.ndarray | None = None
    if clusters is not None:
        cl_ids = _validate_unit_ids(clusters, "clusters")
        if len(cl_ids) != N:
            raise ValueError(f"clusters length ({len(cl_ids)}) must match N={N}.")
        uniq_cl, cluster_codes = np.unique(cl_ids, return_inverse=True)
        if uniq_cl.size < 2:
            raise ValueError("clusters must contain at least 2 unique clusters.")

    # Linear FWL residualization of X and y on [1, Z_confounders]
    X_perp = X_in - Q_Z @ (Q_Z.T @ X_in)
    y_perp = y_in - Q_Z @ (Q_Z.T @ y_in)

    # Scale-aware non-degeneracy check (catches huge constant columns with projection roundoff)
    col_rms_orig = np.sqrt(np.mean(X_in * X_in, axis=0))
    col_sd = np.sqrt(np.mean(X_perp * X_perp, axis=0))
    nonconst_mask = (col_sd > 1e-12) & (col_sd > 1e-8 * np.maximum(col_rms_orig, 1.0))

    y_rms_orig = float(np.sqrt(np.mean(y_in * y_in)))
    y_sd = float(np.std(y_perp))
    y_mad = float(_MAD_SCALE * np.median(np.abs(y_perp - float(np.median(y_perp)))))
    y_scale = y_mad if y_mad > 0.1 * y_sd else y_sd
    y_degenerate = (y_scale <= 1e-12) or (y_sd <= 1e-8 * max(y_rms_orig, 1.0))

    def _empty_result(
        active_mask: np.ndarray,
        sigma_full: np.ndarray,
        s_full: np.ndarray,
        shrinkage_val: float,
    ) -> dict[str, object]:
        return {
            "selected": np.zeros(p, dtype=bool),
            "selected_knockoff": np.zeros(p, dtype=bool),
            "W": np.zeros(p, dtype=np.float64),
            "W_copies": np.zeros((n_ko, p), dtype=np.float64),
            "beta_orig": np.zeros(p, dtype=np.float64),
            "beta_knockoff": np.zeros(p, dtype=np.float64),
            "threshold_plus": math.inf,
            "threshold": math.inf,
            "thresholds_plus": np.full(n_ko, math.inf, dtype=np.float64),
            "e_values": np.zeros(p, dtype=np.float64),
            "selection_freq": np.zeros(p, dtype=np.float64),
            "selection_freq_knockoff": np.zeros(p, dtype=np.float64),
            "active_features": active_mask,
            "n_active_features": int(np.sum(active_mask)),
            "sigma_hat": sigma_full,
            "s_diag": s_full,
            "shrinkage": shrinkage_val,
            "joint_min_eig": 0.0,
            "active_joint_min_eig": 0.0,
            "lambda_cv": 0.0,
            "converged": True,
            "fdr": fdr_f,
            "n_knockoffs": n_ko,
        }

    nonconst_idx = np.flatnonzero(nonconst_mask)
    if nonconst_idx.size == 0 or y_degenerate:
        return _empty_result(np.zeros(p, dtype=bool), np.eye(p, dtype=np.float64), np.zeros(p, dtype=np.float64), 1.0)

    X_nc = X_perp[:, nonconst_idx] / col_sd[None, nonconst_idx]
    # Detect exact duplicates / exact linear dependencies -> s_j = 0 (X_tilde_j = X_j, W_j = 0)
    collinear_nc = _detect_exact_collinear_features(X_nc)
    active_local = ~collinear_nc
    active_cols = nonconst_idx[active_local]
    active_mask = np.zeros(p, dtype=bool)
    active_mask[active_cols] = True

    if active_cols.size == 0:
        S_nc = (X_nc.T @ X_nc) / float(N)
        S_nc = 0.5 * (S_nc + S_nc.T)
        np.fill_diagonal(S_nc, 1.0)
        sigma_full = np.eye(p, dtype=np.float64)
        sigma_full[np.ix_(nonconst_idx, nonconst_idx)] = S_nc
        return _empty_result(active_mask, sigma_full, np.zeros(p, dtype=np.float64), 0.0)

    X_act = X_nc[:, active_local]
    y_std = y_perp / y_scale
    p_act = int(active_cols.size)

    # Ledoit-Wolf shrunk correlation matrix and log-barrier SDP knockoff s-vector on active block
    sigma_act, shrinkage = _ledoit_wolf_corr(X_act)
    s_act, active_joint_min_eig = _solve_knockoff_s(sigma_act)
    cluster_icc = (
        _estimate_cluster_icc_per_feature(X_act, cluster_codes) if cluster_codes is not None else None
    )

    folds = _build_cv_folds(N, 5, cluster_codes)
    rng = np.random.default_rng(seed)

    W_copies = np.zeros((n_ko, p), dtype=np.float64)
    beta_o_copies = np.zeros((n_ko, p), dtype=np.float64)
    beta_k_copies = np.zeros((n_ko, p), dtype=np.float64)
    t_plus_arr = np.full(n_ko, math.inf, dtype=np.float64)
    t_zero_arr = np.full(n_ko, math.inf, dtype=np.float64)
    sel_plus_copies = np.zeros((n_ko, p), dtype=bool)
    sel_zero_copies = np.zeros((n_ko, p), dtype=bool)
    e_copies = np.zeros((n_ko, p), dtype=np.float64)
    lam_cvs = np.zeros(n_ko, dtype=np.float64)
    all_converged = True

    # Collinear non-constant columns (if any) stay in the design as exact copies X_tilde_j = X_j
    collinear_cols = nonconst_idx[collinear_nc]
    X_col = X_nc[:, collinear_nc]
    p_col = int(collinear_cols.size)

    for m in range(n_ko):
        X_tilde_act = _sample_gaussian_knockoff(
            X_act, sigma_act, s_act, Q_Z, rng, cluster_codes=cluster_codes, cluster_icc=cluster_icc
        )
        if p_col > 0:
            # Include collinear columns identically on both sides so W_j = 0 and active features
            # still condition on them in the Lasso regression.
            A_aug = np.hstack([X_act, X_col, X_tilde_act, X_col])
            p_reg = p_act + p_col
        else:
            A_aug = np.hstack([X_act, X_tilde_act])
            p_reg = p_act

        beta_hat, lam_cv, conv_m = _cv_huber_lasso_knockoff(A_aug, y_std, c_val, folds)
        all_converged = all_converged and conv_m
        lam_cvs[m] = lam_cv

        b_orig_act = beta_hat[:p_act]
        b_ko_act = beta_hat[p_reg : p_reg + p_act]
        w_act = np.abs(b_orig_act) - np.abs(b_ko_act)
        # Clean numerical zero policy: suppress floating-point roundoff signs
        w_zero_tol = 1e-12 * max(1.0, float(np.max(np.abs(beta_hat))))
        w_act = np.where(np.abs(w_act) <= w_zero_tol, 0.0, w_act)

        W_copies[m, active_cols] = w_act
        beta_o_copies[m, active_cols] = b_orig_act
        beta_k_copies[m, active_cols] = b_ko_act
        if p_col > 0:
            beta_o_copies[m, collinear_cols] = beta_hat[p_act:p_reg]
            beta_k_copies[m, collinear_cols] = beta_hat[p_reg + p_act :]

        t_plus = _knockoff_threshold(w_act, fdr_f, offset=1)
        t_zero = _knockoff_threshold(w_act, fdr_f, offset=0)
        t_plus_arr[m] = t_plus
        t_zero_arr[m] = t_zero

        if math.isfinite(t_plus):
            sel_plus_copies[m, active_cols] = w_act >= t_plus
        if math.isfinite(t_zero):
            sel_zero_copies[m, active_cols] = w_act >= t_zero

        # Ren & Barber (2024) exact knockoff e-values scaled by full p so full-vector
        # _ebh_select(e_values, fdr) reproduces internal selection identically.
        t_e = t_plus if n_ko == 1 else _knockoff_threshold(w_act, 0.5 * fdr_f, offset=0)
        if math.isfinite(t_e):
            n_neg_e = int(np.sum(w_act <= -t_e))
            denom = float(1 + n_neg_e)
            e_copies[m, active_cols] = np.where(w_act >= t_e, float(p) / denom, 0.0)

    e_mean = np.mean(e_copies, axis=0)
    sel_freq = np.mean(sel_plus_copies, axis=0)
    sel_freq_ko = np.mean(sel_zero_copies, axis=0)

    if n_ko == 1:
        selected = sel_plus_copies[0].copy()
        selected_knockoff = sel_zero_copies[0].copy()
        t_plus_out = float(t_plus_arr[0])
        t_zero_out = float(t_zero_arr[0])
    else:
        selected = _ebh_select(e_mean, fdr_f)
        selected[~active_mask] = False
        selected_knockoff = sel_freq_ko >= 0.5
        t_plus_out = float(np.median(t_plus_arr))
        t_zero_out = float(np.median(t_zero_arr))

    sigma_full = np.eye(p, dtype=np.float64)
    sigma_full[np.ix_(active_cols, active_cols)] = sigma_act
    s_full = np.zeros(p, dtype=np.float64)
    s_full[active_cols] = s_act

    # Exact minimum eigenvalue of the returned full 2p x 2p joint covariance matrix:
    # equals active_joint_min_eig iff all p features are active; 0.0 when any s_j == 0.
    full_joint_min_eig = active_joint_min_eig if p_act == p else 0.0

    return {
        "selected": selected,
        "selected_knockoff": selected_knockoff,
        "W": np.mean(W_copies, axis=0),
        "W_copies": W_copies,
        "beta_orig": np.mean(beta_o_copies, axis=0),
        "beta_knockoff": np.mean(beta_k_copies, axis=0),
        "threshold_plus": t_plus_out,
        "threshold": t_zero_out,
        "thresholds_plus": t_plus_arr,
        "e_values": e_mean,
        "selection_freq": sel_freq,
        "selection_freq_knockoff": sel_freq_ko,
        "active_features": active_mask,
        "n_active_features": p_act,
        "sigma_hat": sigma_full,
        "s_diag": s_full,
        "shrinkage": shrinkage,
        "joint_min_eig": full_joint_min_eig,
        "active_joint_min_eig": active_joint_min_eig,
        "lambda_cv": float(np.mean(lam_cvs)),
        "converged": all_converged,
        "fdr": fdr_f,
        "n_knockoffs": n_ko,
    }
