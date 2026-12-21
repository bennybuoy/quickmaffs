"""Multivariate Adaptive Shrinkage for CR2/QuickMAFFS effect matrices (`mash_cr2`).

Implements empirical-Bayes multivariate adaptive shrinkage (Urbut et al. 2019,
Nature Genetics) upgraded for small-df Student-t CR2 standard errors, optional
scale-uncertainty propagation (`gamma_scale`), missing/untestable condition
marginalization, and residual correlation estimation — 100% pure NumPy / native
C-ABI with zero SciPy dependency.
"""
from __future__ import annotations

import math

import numpy as np

from ._identifiers import _validate_bool_mask
from .native_backend import has_core_symbol, norm_isf_native
from .scale import (
    _pure_lgamma_vec,
    _pure_log_student_sf_ratio,
    _pure_norm_sf,
    _pure_student_sf_pos,
)

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_2PI: float = math.log(2.0 * math.pi)


def _norm_isf_scalar_pure(p: float) -> float:
    """Exact inverse standard normal survival function Phi^{-1}(1 - p) to < 1e-14 (zero SciPy)."""
    if math.isnan(p) or p < 0.0 or p > 1.0:
        return math.nan
    if p == 0.0:
        return math.inf
    if p == 1.0:
        return -math.inf
    if p == 0.5:
        return 0.0

    sign = 1.0
    q = p
    if q > 0.5:
        sign = -1.0
        q = 1.0 - q
    if q < 1e-300:
        q = 1e-300

    if q >= 0.02425:
        r = 0.5 - q
        r2 = r * r
        num = (
            ((((-3.969683028665376e01 * r2 + 2.209460984245205e02) * r2
               - 2.759285104469687e02) * r2 + 1.383577518672690e02) * r2
             - 3.066479806614716e01) * r2 + 2.506628277459239e00
        ) * r
        den = (
            ((((-5.447609879822406e01 * r2 + 1.615858368580409e02) * r2
               - 1.556989798598866e02) * r2 + 6.680131188771972e01) * r2
             - 1.328068155288572e01) * r2 + 1.0
        )
        x = num / den
    elif q >= 1e-15:
        r = math.sqrt(-2.0 * math.log(q))
        num = (
            ((((-7.784894002430293e-03 * r - 3.223964580411365e-01) * r
               - 2.400758277161838e00) * r - 2.549732539343734e00) * r
             + 4.374664141464968e00) * r + 2.938163982698783e00
        )
        den = (
            (((7.784695709041462e-03 * r + 3.224671290700398e-01) * r
              + 2.445134137142996e00) * r + 3.754408661907416e00) * r + 1.0
        )
        x = -num / den
    else:
        u = -2.0 * math.log(q)
        x = math.sqrt(max(u - math.log(math.pi * u), 1.0))

    for _ in range(5):
        sf = 0.5 * math.erfc(x * _INV_SQRT_2)
        if sf == 0.0:
            break
        err = sf - q
        if abs(err) <= 1e-15 * q:
            break
        pdf = _INV_SQRT_2PI * math.exp(-0.5 * x * x)
        if pdf == 0.0:
            break
        u_step = err / pdf
        denom = 1.0 - 0.5 * x * u_step
        x += (u_step / denom) if denom > 0.1 else u_step
    return sign * x


def _norm_isf(p: np.ndarray) -> np.ndarray:
    """Exact inverse standard normal survival function Phi^{-1}(1 - p), zero SciPy."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float64)
    if has_core_symbol("quickmaffs_norm_isf_f64"):
        flat = arr.ravel()
        out = np.empty_like(flat)
        valid = np.isfinite(flat) & (flat > 0.0) & (flat < 1.0)
        if np.any(valid):
            out[valid] = norm_isf_native(flat[valid])
        if not np.all(valid):
            rest = flat[~valid]
            out[~valid] = np.where(
                rest == 0.0,
                np.inf,
                np.where(rest == 1.0, -np.inf, np.nan),
            )
        return out.reshape(arr.shape)
    flat = arr.ravel()
    out = np.fromiter(
        (_norm_isf_scalar_pure(float(v)) for v in flat),
        dtype=np.float64,
        count=flat.size,
    )
    return out.reshape(arr.shape)


def _student_zero_density_ratio(nu: np.ndarray) -> np.ndarray:
    """Compute c(nu) = f_{T_nu}(0) / f_Z(0) = sqrt(2/nu) * Gamma((nu+1)/2) / Gamma(nu/2) in (0, 1]."""
    n_arr = np.asarray(nu, dtype=np.float64)
    out = np.empty_like(n_arr)
    large = n_arr >= 1e3
    tiny = n_arr < 1e-15
    mid = (~large) & (~tiny)
    if np.any(large):
        nl = n_arr[large]
        inv_n = 1.0 / nl
        out[large] = 1.0 - 0.25 * inv_n + (1.0 / 32.0) * inv_n * inv_n
    if np.any(mid):
        nm = n_arr[mid]
        log_c = (
            0.5 * np.log(2.0 / nm)
            + _pure_lgamma_vec(0.5 * (nm + 1.0))
            - _pure_lgamma_vec(0.5 * nm)
        )
        out[mid] = np.exp(log_c)
    if np.any(tiny):
        # Gamma(0.5) = sqrt(pi), Gamma(nu/2) ~ 2 / nu => c(nu) ~ sqrt(pi/2) * sqrt(nu)
        nt = np.maximum(n_arr[tiny], 1e-300)
        out[tiny] = math.sqrt(0.5 * math.pi) * np.sqrt(nt)
    return np.clip(out, 1e-150, 1.0)


def _invert_log_norm_sf(log_p: np.ndarray) -> np.ndarray:
    """Accurate asymptotic inversion of log P(Z >= z) = log_p for deep tails (log_p < -650)."""
    lp = np.asarray(log_p, dtype=np.float64)
    u = np.maximum(-2.0 * lp, 100.0)
    z = np.sqrt(np.maximum(u - np.log(math.pi * u), 1.0))
    for _ in range(5):
        inv_z2 = 1.0 / np.maximum(z * z, 1.0)
        # Asymptotic Mills ratio: sf(z) = phi(z)/z * (1 - 1/z^2 + 3/z^4 - 15/z^6)
        series = np.maximum(1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - 15.0 * inv_z2)), 0.5)
        rhs = u - _LOG_2PI - 2.0 * np.log(np.maximum(z, 1.0)) + 2.0 * np.log(series)
        z = np.sqrt(np.maximum(rhs, 1.0))
    return z


def _calibrate_student_se(
    b_obs: np.ndarray,
    s_obs: np.ndarray,
    df_obs: np.ndarray,
) -> np.ndarray:
    """Exact null-tail-calibrated effective Gaussian SE for Student-t CR2 estimates.

    Maps each observed `(b, s, df)` to `s_eff >= s` such that `b / s_eff` has the
    exact same two-sided null tail probability under N(0, 1) as `b / s` under T_df:
        z_eq = Phi^{-1}(1 - P(T_df >= |b|/s)),   s_eff = |b| / z_eq.
    As `|b|/s -> 0`, uses the exact continuous density-ratio limit `s / c(df) > s`.
    Under H_0: b ~ s * T_df, the calibrated z-score `b / s_eff` is exactly N(0, 1)
    for every df > 0. This is a Gaussian working-likelihood calibration (matching
    marginal null tails), not exact Student-t posterior quadrature.
    """
    b = np.asarray(b_obs, dtype=np.float64)
    s = np.asarray(s_obs, dtype=np.float64)
    nu = np.asarray(df_obs, dtype=np.float64)
    out = s.copy()

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        t_all = np.abs(b) / s
        gauss = np.isposinf(nu) | ((nu >= 1e12) & ((t_all ** 4) / (4.0 * nu) < 1e-11))
    finite_df = ~gauss
    if not np.any(finite_df):
        return out

    bf = np.abs(b[finite_df])
    sf = s[finite_df]
    nf = nu[finite_df]
    t_abs = bf / sf
    se_cal = sf.copy()

    small_t = t_abs <= 1e-6
    if np.any(small_t):
        c_ratio = _student_zero_density_ratio(nf[small_t])
        se_cal[small_t] = np.maximum(sf[small_t], sf[small_t] / c_ratio)

    reg_t = ~small_t
    if np.any(reg_t):
        tr = t_abs[reg_t]
        br = bf[reg_t]
        sr = sf[reg_t]
        nr = nf[reg_t]
        p1 = _pure_student_sf_pos(tr, nr)
        z_eq = np.empty_like(tr)
        in_range = (p1 > 1e-300) & (p1 < 0.5)
        at_half = p1 >= 0.5
        deep = p1 <= 1e-300
        if np.any(in_range):
            z_eq[in_range] = _norm_isf(p1[in_range])
        if np.any(deep):
            log_p1 = _pure_log_student_sf_ratio(br[deep], sr[deep], nr[deep])
            z_eq[deep] = _invert_log_norm_sf(log_p1)
        if np.any(at_half):
            # Extremely tiny df where P(T_df >= t) rounds to 0.5: bound via zero-density ratio
            z_eq[at_half] = 0.0

        se_r = sr.copy()
        valid_z = np.isfinite(z_eq) & (z_eq > 0.0)
        if np.any(valid_z):
            se_r[valid_z] = np.maximum(sr[valid_z], br[valid_z] / z_eq[valid_z])
        if np.any(~valid_z):
            # Fallback for rounded-to-0.5 ultra-heavy tails: inflate by exact density ratio (never shrink to raw s!)
            c_fallback = _student_zero_density_ratio(nr[~valid_z])
            se_r[~valid_z] = np.maximum(sr[~valid_z], sr[~valid_z] / c_fallback)
        se_cal[reg_t] = se_r

    out[finite_df] = se_cal
    return out


def _project_corr_pd(C: np.ndarray, min_eig: float = 1e-3) -> np.ndarray:
    """Project a symmetric matrix to a strictly positive-definite correlation matrix."""
    S = 0.5 * (C + C.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals = np.maximum(eigvals, float(min_eig))
    P = (eigvecs * eigvals[None, :]) @ eigvecs.T
    P = 0.5 * (P + P.T)
    d = np.sqrt(np.maximum(np.diag(P), 1e-12))
    P = P / (d[:, None] * d[None, :])
    P = 0.5 * (P + P.T)
    np.fill_diagonal(P, 1.0)
    return P


def _resolve_v_corr(
    V_corr: np.ndarray | str | None,
    B_hat: np.ndarray,
    S_comp_eff: np.ndarray,
    obs_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate or robustly estimate the R x R residual correlation matrix and pairwise counts."""
    R = int(B_hat.shape[1])
    pair_counts = np.zeros((R, R), dtype=np.int64)
    if V_corr is None:
        return np.eye(R, dtype=np.float64), pair_counts

    if isinstance(V_corr, str):
        if V_corr.strip().lower() != "estimate":
            raise ValueError(f"V_corr string option must be 'estimate', got {V_corr!r}.")
        Z = np.zeros_like(B_hat, dtype=np.float64)
        Z[obs_mask] = B_hat[obs_mask] / S_comp_eff[obs_mask]
        # Pairwise trimmed correlation on |z_i| < 2.5 & |z_j| < 2.5 rows (dimension-invariant in R)
        weak_entry = obs_mask & (np.abs(Z) < 2.5)
        min_pair = 20
        C = np.eye(R, dtype=np.float64)
        for i in range(R):
            pair_counts[i, i] = int(np.sum(weak_entry[:, i]))
            for j in range(i + 1, R):
                both = weak_entry[:, i] & weak_entry[:, j]
                n_b = int(np.sum(both))
                pair_counts[i, j] = n_b
                pair_counts[j, i] = n_b
                if n_b >= min_pair:
                    zi = Z[both, i]
                    zj = Z[both, j]
                    zi = zi - float(np.mean(zi))
                    zj = zj - float(np.mean(zj))
                    denom = float(np.sqrt(np.dot(zi, zi) * np.dot(zj, zj)))
                    if denom > 1e-12:
                        rho = float(np.clip(np.dot(zi, zj) / denom, -0.95, 0.95))
                        C[i, j] = rho
                        C[j, i] = rho
        return _project_corr_pd(C, min_eig=1e-3), pair_counts

    if np.ma.is_masked(V_corr):
        raise ValueError("V_corr contains masked entries.")
    V = np.asarray(V_corr, dtype=np.float64)
    if V.shape != (R, R):
        raise ValueError(f"V_corr must have shape ({R}, {R}), got {V.shape}.")
    if not np.all(np.isfinite(V)):
        raise ValueError("V_corr must contain only finite entries.")
    if not np.allclose(V, V.T, atol=1e-6, rtol=1e-6):
        raise ValueError("V_corr must be symmetric.")
    V = 0.5 * (V + V.T)
    if not np.allclose(np.diag(V), 1.0, atol=1e-4):
        raise ValueError("V_corr must be a correlation matrix with unit diagonal.")
    eigvals = np.linalg.eigvalsh(V)
    if float(np.min(eigvals)) <= 1e-10:
        raise ValueError(
            f"V_corr must be strictly positive definite (min eigenvalue={float(np.min(eigvals)):.3e})."
        )
    return V, pair_counts


def _normalize_psd(U: np.ndarray) -> np.ndarray | None:
    """Symmetrize, scale-invariantly project onto PSD cone, and normalize max diagonal to 1.0."""
    S = 0.5 * (np.asarray(U, dtype=np.float64) + np.asarray(U, dtype=np.float64).T)
    if not np.all(np.isfinite(S)):
        return None
    peak = float(np.max(np.abs(S)))
    if not np.isfinite(peak) or peak <= 0.0:
        return None
    S_unit = S / peak
    eigvals, eigvecs = np.linalg.eigh(S_unit)
    eigvals = np.maximum(eigvals, 0.0)
    P = (eigvecs * eigvals[None, :]) @ eigvecs.T
    P = 0.5 * (P + P.T)
    max_diag = float(np.max(np.diag(P)))
    if not np.isfinite(max_diag) or max_diag <= 1e-12:
        return None
    P = P / max_diag
    P = 0.5 * (P + P.T)
    return P


def _safe_batched_cholesky(M: np.ndarray) -> np.ndarray:
    """Batched Cholesky for (B, r, r) SPD matrices; retries ONLY failing slices if needed."""
    try:
        return np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        B, r, _ = M.shape
        out = np.empty_like(M)
        eye_r = np.eye(r, dtype=np.float64)
        for i in range(B):
            Mi = M[i]
            try:
                out[i] = np.linalg.cholesky(Mi)
                continue
            except np.linalg.LinAlgError:
                pass
            Si = 0.5 * (Mi + Mi.T)
            tr = max(float(np.trace(Si)) / float(r), 1e-300)
            factored = False
            for eps in (1e-10, 1e-8, 1e-6):
                try:
                    out[i] = np.linalg.cholesky(Si + (eps * tr) * eye_r)
                    factored = True
                    break
                except np.linalg.LinAlgError:
                    continue
            if not factored:
                ev, evec = np.linalg.eigh(Si)
                ev = np.maximum(ev, 1e-10 * max(float(np.max(ev)), 1e-300))
                out[i] = np.linalg.cholesky((evec * ev[None, :]) @ evec.T)
        return out


def _group_obs_patterns(obs_mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group row indices (among rows with >= 1 observed entry) by observed condition subset."""
    groups: dict[bytes, list[int]] = {}
    G = int(obs_mask.shape[0])
    for g in range(G):
        row = obs_mask[g]
        if not np.any(row):
            continue
        key = row.tobytes()
        if key not in groups:
            groups[key] = [g]
        else:
            groups[key].append(g)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for _, idx_list in groups.items():
        rows = np.asarray(idx_list, dtype=np.int64)
        obs_idx = np.flatnonzero(obs_mask[rows[0]])
        out.append((rows, obs_idx))
    return out


def _build_V_for_rows(
    rows: np.ndarray,
    obs_idx: np.ndarray,
    S_comp_eff: np.ndarray,
    gamma_mat: np.ndarray,
    V_corr: np.ndarray,
) -> np.ndarray:
    """Build exact (B, r_p, r_p) observation noise covariance matrices for a pattern group."""
    sc = S_comp_eff[rows][:, obs_idx]
    gm = gamma_mat[rows][:, obs_idx]
    Vc = V_corr[np.ix_(obs_idx, obs_idx)]
    V = (sc[:, :, None] * sc[:, None, :]) * Vc[None, :, :]
    if np.any(gm > 0.0):
        idx = np.arange(obs_idx.size)
        V[:, idx, idx] += gm * gm
    return V


def _extreme_deconvolution_em(
    B_strong: np.ndarray,
    S_comp_strong: np.ndarray,
    gamma_strong: np.ndarray,
    obs_strong: np.ndarray,
    V_corr: np.ndarray,
    init_covs: list[np.ndarray],
    max_iter: int = 20,
    tol: float = 1e-4,
) -> list[np.ndarray]:
    """Refine data-driven prior covariances on strong rows via Extreme Deconvolution EM.

    Operates in unit-scaled coordinates, handles missing entries via exact marginalization
    over observed subsets O_g, and guarantees symmetric PSD covariance matrices.
    """
    Gs, R = B_strong.shape
    M = len(init_covs)
    if Gs == 0 or M == 0:
        return []

    U_list = [0.5 * (U + U.T) for U in init_covs]
    weights = np.full(M, 1.0 / float(M), dtype=np.float64)
    patterns = _group_obs_patterns(obs_strong)
    if not patterns:
        return []

    pat_data = []
    for rows, obs_idx in patterns:
        b_p = B_strong[rows][:, obs_idx]
        V_p = _build_V_for_rows(rows, obs_idx, S_comp_strong, gamma_strong, V_corr)
        pat_data.append((rows, obs_idx, b_p, V_p))

    prev_ll = -np.inf
    for _ in range(max_iter):
        loglik = np.full((Gs, M), -np.inf, dtype=np.float64)
        for rows, obs_idx, b_p, V_p in pat_data:
            r_p = obs_idx.size
            for m in range(M):
                U_oo = U_list[m][np.ix_(obs_idx, obs_idx)]
                if r_p == 1:
                    var_m = np.maximum(V_p[:, 0, 0] + U_oo[0, 0], 1e-300)
                    with np.errstate(over="ignore", invalid="ignore"):
                        quad = (b_p[:, 0] ** 2) / var_m
                    loglik[rows, m] = -0.5 * (_LOG_2PI + np.log(var_m) + quad)
                else:
                    M_mat = V_p + U_oo[None, :, :]
                    L_c = _safe_batched_cholesky(M_mat)
                    logdet = 2.0 * np.sum(
                        np.log(np.maximum(np.diagonal(L_c, axis1=-2, axis2=-1), 1e-300)),
                        axis=-1,
                    )
                    z = np.linalg.solve(L_c, b_p[:, :, None])[:, :, 0]
                    with np.errstate(over="ignore", invalid="ignore"):
                        quad = np.sum(z * z, axis=-1)
                    loglik[rows, m] = -0.5 * (float(r_p) * _LOG_2PI + logdet + quad)

        # Shifted responsibility normalization (immune to large negative lmax cancellation)
        log_w = np.where(weights > 0.0, np.log(np.maximum(weights, 1e-300)), -np.inf)
        lw = loglik + log_w[None, :]
        lmax = np.max(lw, axis=1, keepdims=True)
        valid_r = np.isfinite(lmax[:, 0])
        if not np.any(valid_r):
            break
        shifted = lw[valid_r] - lmax[valid_r]
        exp_s = np.exp(shifted)
        row_sum = np.sum(exp_s, axis=1, keepdims=True)
        cur_ll = float(np.sum(lmax[valid_r, 0] + np.log(row_sum[:, 0])))

        resp = np.zeros((Gs, M), dtype=np.float64)
        resp[valid_r] = exp_s / row_sum
        w_sum = np.sum(resp, axis=0)
        weights = np.maximum(w_sum / float(np.sum(valid_r)), 1e-12)
        weights /= np.sum(weights)

        U_num = [np.zeros((R, R), dtype=np.float64) for _ in range(M)]
        for rows, obs_idx, b_p, V_p in pat_data:
            r_p = obs_idx.size
            for m in range(M):
                if w_sum[m] <= 1e-12:
                    continue
                q_p = resp[rows, m]
                if not np.any(q_p > 1e-15):
                    continue
                U_m = U_list[m]
                U_oo = U_m[np.ix_(obs_idx, obs_idx)]
                U_o_all = U_m[obs_idx, :]
                if r_p == 1:
                    inv_m = 1.0 / np.maximum(V_p[:, 0, 0] + U_oo[0, 0], 1e-300)
                    scale_b = b_p[:, 0] * inv_m
                    u_vec = U_o_all[0, :]
                    c_bb = float(np.sum(q_p * (scale_b * scale_b)))
                    c_inv = float(np.sum(q_p * inv_m))
                    q_tot = float(np.sum(q_p))
                    U_num[m] += q_tot * U_m + (c_bb - c_inv) * np.outer(u_vec, u_vec)
                else:
                    M_mat = V_p + U_oo[None, :, :]
                    L_c = _safe_batched_cholesky(M_mat)
                    rhs_u = np.broadcast_to(U_o_all[None, :, :], (rows.size, r_p, R))
                    Y = np.linalg.solve(L_c, rhs_u)
                    z = np.linalg.solve(L_c, b_p[:, :, None])[:, :, 0]
                    mu = np.einsum("gir,gi->gr", Y, z)
                    q_tot = float(np.sum(q_p))
                    bb_term = np.einsum("g,gr,gs->rs", q_p, mu, mu)
                    yy_term = np.einsum("g,gir,gis->rs", q_p, Y, Y)
                    U_num[m] += q_tot * U_m + bb_term - yy_term

        for m in range(M):
            if w_sum[m] > 1e-12 and np.all(np.isfinite(U_num[m])):
                U_new = 0.5 * (U_num[m] + U_num[m].T) / w_sum[m]
                ev, evec = np.linalg.eigh(U_new)
                ev = np.maximum(ev, 0.0)
                U_list[m] = (evec * ev[None, :]) @ evec.T
                U_list[m] = 0.5 * (U_list[m] + U_list[m].T)

        if np.isfinite(prev_ll) and abs(cur_ll - prev_ll) <= tol * (1.0 + abs(prev_ll)):
            break
        prev_ll = cur_ll

    return U_list


def _build_prior_library(
    B_work: np.ndarray,
    S_comp_work: np.ndarray,
    S_work: np.ndarray,
    gamma_work: np.ndarray,
    obs_mask: np.ndarray,
    V_corr: np.ndarray,
    n_data_cov: int,
) -> tuple[list[np.ndarray], list[str]]:
    """Construct normalized canonical + Extreme-Deconvolution data-driven prior covariances."""
    R = int(B_work.shape[1])
    U_list: list[np.ndarray] = []
    names: list[str] = []

    def _add_unique(mat: np.ndarray | None, label: str) -> None:
        if mat is None:
            return
        normed = _normalize_psd(mat)
        if normed is None:
            return
        for existing in U_list:
            if float(np.linalg.norm(normed - existing)) < 1e-4 * math.sqrt(float(R)):
                return
        U_list.append(normed)
        names.append(label)

    # 1. Canonical covariance library
    eye_R = np.eye(R, dtype=np.float64)
    ones_R = np.ones((R, R), dtype=np.float64)
    _add_unique(eye_R, "identity")
    _add_unique(ones_R, "equal_effects")
    for r in range(R):
        e_r = np.zeros((R, R), dtype=np.float64)
        e_r[r, r] = 1.0
        _add_unique(e_r, f"singleton_{r}")
    for rho in (0.25, 0.5, 0.75):
        _add_unique((1.0 - rho) * eye_R + rho * ones_R, f"simple_het_{rho:.2f}")

    # 2. Data-driven covariance library via SVD + Extreme Deconvolution EM on strong rows
    if n_data_cov > 0:
        Z = np.zeros_like(B_work, dtype=np.float64)
        Z[obs_mask] = B_work[obs_mask] / S_work[obs_mask]
        obs_cnt = np.sum(obs_mask, axis=1)
        max_abs_z = np.max(np.where(obs_mask, np.abs(Z), 0.0), axis=1)
        # Exclude rows with extreme overflow-prone effects from ED covariance seeding
        finite_sq = np.all(np.where(obs_mask, np.abs(B_work) < 1e100, True), axis=1)
        strong_idx = np.flatnonzero((obs_cnt >= 1) & (max_abs_z > 2.5) & finite_sq)
        if strong_idx.size >= max(5, R):
            if strong_idx.size > 1000:
                top_order = np.argsort(max_abs_z[strong_idx])[::-1][:1000]
                strong_idx = strong_idx[top_order]
            B_s = B_work[strong_idx]
            S_s = S_comp_work[strong_idx]
            G_s = gamma_work[strong_idx]
            M_s = obs_mask[strong_idx]
            B_imp = np.where(M_s, B_s, 0.0)

            C_emp = np.zeros((R, R), dtype=np.float64)
            for i in range(R):
                for j in range(i, R):
                    both = M_s[:, i] & M_s[:, j]
                    n_b = int(np.sum(both))
                    if n_b > 0:
                        val = float(np.dot(B_s[both, i], B_s[both, j])) / float(n_b)
                        C_emp[i, j] = val
                        C_emp[j, i] = val
            ev_e, evec_e = np.linalg.eigh(0.5 * (C_emp + C_emp.T))
            ev_e = np.maximum(ev_e, 0.0)
            C_emp = (evec_e * ev_e[None, :]) @ evec_e.T
            scale_emp = max(float(np.trace(C_emp)) / float(R), 1e-12)

            _, d_s, Vt_s = np.linalg.svd(B_imp, full_matrices=False)
            n_s_f = float(strong_idx.size)
            seeds: list[np.ndarray] = [C_emp + 1e-4 * scale_emp * eye_R]
            if n_data_cov >= 2 and d_s.size >= 1 and d_s[0] > 0.0:
                v0 = Vt_s[0]
                u_r1 = ((d_s[0] * d_s[0]) / n_s_f) * np.outer(v0, v0)
                seeds.append(u_r1 + 1e-3 * scale_emp * eye_R)
            if n_data_cov >= 3 and d_s.size >= 2 and d_s[1] > 0.0:
                u_r2 = (
                    ((d_s[0] * d_s[0]) / n_s_f) * np.outer(Vt_s[0], Vt_s[0])
                    + ((d_s[1] * d_s[1]) / n_s_f) * np.outer(Vt_s[1], Vt_s[1])
                )
                seeds.append(u_r2 + 1e-3 * scale_emp * eye_R)
            for j in range(1, min(int(n_data_cov) - 1, d_s.size)):
                if len(seeds) >= int(n_data_cov):
                    break
                if d_s[j] > 0.0:
                    vj = Vt_s[j]
                    seeds.append(
                        ((d_s[j] * d_s[j]) / n_s_f) * np.outer(vj, vj) + 1e-3 * scale_emp * eye_R
                    )

            ed_covs = _extreme_deconvolution_em(
                B_s, S_s, G_s, M_s, V_corr, seeds, max_iter=20, tol=1e-4
            )
            added_dd = 0
            if ed_covs and added_dd < int(n_data_cov):
                ev_ed, evec_ed = np.linalg.eigh(ed_covs[0])
                if float(ev_ed[-1]) > 0.0:
                    v_top = evec_ed[:, -1]
                    n_before = len(U_list)
                    _add_unique(np.outer(v_top, v_top), "ed_rank1")
                    if len(U_list) > n_before:
                        added_dd += 1
            for idx_ed, U_ed in enumerate(ed_covs):
                if added_dd >= int(n_data_cov):
                    break
                n_before = len(U_list)
                _add_unique(U_ed, f"ed_{idx_ed}")
                if len(U_list) > n_before:
                    added_dd += 1

    return U_list, names


def _vdm_line_search(
    pi: np.ndarray,
    denom: np.ndarray,
    a_col: np.ndarray,
    idx_star: int,
    const_ll: float,
) -> tuple[np.ndarray, float]:
    """Exact 1D concave maximization of log-likelihood along (1 - eta) * pi + eta * e_{idx_star}."""
    diff = a_col - denom
    # Concave f(eta) = sum_g log(denom_g + eta * diff_g) on [0, 1]
    # f'(eta) = sum_g diff_g / (denom_g + eta * diff_g), f''(eta) = -sum_g (diff_g / (...))^2 <= 0
    lo, hi = 0.0, 1.0
    # Check endpoint eta=1
    d1 = np.maximum(a_col, 1e-300)
    g1 = float(np.sum(diff / d1))
    if g1 >= 0.0:
        eta = 1.0
    else:
        eta = 0.05
        for _ in range(18):
            cur_d = np.maximum(denom + eta * diff, 1e-300)
            ratio = diff / cur_d
            fp = float(np.sum(ratio))
            if fp > 0.0:
                lo = max(lo, eta)
            else:
                hi = min(hi, eta)
            if hi - lo <= 1e-12:
                break
            fpp = -float(np.sum(ratio * ratio))
            if fpp < -1e-30:
                cand = eta - fp / fpp
                if lo < cand < hi:
                    eta = cand
                    continue
            eta = 0.5 * (lo + hi)
    pi_new = (1.0 - eta) * pi
    pi_new[idx_star] += eta
    pi_new = np.maximum(pi_new, 0.0)
    pi_new /= float(np.sum(pi_new))
    ll_new = const_ll + float(np.sum(np.log(np.maximum(denom + eta * diff, 1e-300))))
    return pi_new, ll_new


def _fit_mixture_em_squarem(
    loglik_mat: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float, np.ndarray, int, bool]:
    """Fit mixture weights pi on the simplex via monotone SQUAREM + VDM KKT safeguard."""
    G_obs, L = loglik_mat.shape
    row_max = np.max(loglik_mat, axis=1)
    A = np.exp(loglik_mat - row_max[:, None])  # (G_obs, L), max entry per row == 1.0
    const_ll = float(np.sum(row_max))

    pi = np.empty(L, dtype=np.float64)
    if L == 1:
        pi[0] = 1.0
        return pi, const_ll, np.array([const_ll], dtype=np.float64), 0, True

    pi[0] = 0.5
    pi[1:] = 0.5 / float(L - 1)

    def _eval_ll(p: np.ndarray) -> float:
        denom = np.maximum(A @ p, 1e-300)
        return const_ll + float(np.sum(np.log(denom)))

    def _em_step(p: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        denom = np.maximum(A @ p, 1e-300)
        ll = const_ll + float(np.sum(np.log(denom)))
        grad = ((1.0 / denom) @ A) / float(G_obs)
        p_new = p * grad
        p_new = np.maximum(p_new, 0.0)
        s = float(np.sum(p_new))
        if s > 0.0:
            p_new /= s
        else:
            p_new = np.full(L, 1.0 / float(L), dtype=np.float64)
        return p_new, ll, grad

    cur_ll = _eval_ll(pi)
    trace = [cur_ll]
    converged = False
    n_iter = 0
    kkt_tol = max(1e-4, 10.0 * float(tol))

    for it in range(1, max_iter + 1):
        n_iter = it
        pi1, _, _ = _em_step(pi)
        pi2, _, _ = _em_step(pi1)
        ll2 = _eval_ll(pi2)

        r = pi1 - pi
        v = (pi2 - pi1) - r
        norm_r = float(np.linalg.norm(r))
        norm_v = float(np.linalg.norm(v))

        best_pi = pi2
        best_ll = ll2
        if norm_v > 1e-15 and norm_r > 1e-15:
            alpha = -norm_r / norm_v
            if alpha > -1.0:
                alpha = -1.0
            elif alpha < -100.0:
                alpha = -100.0
            pi_ext = pi - 2.0 * alpha * r + (alpha * alpha) * v
            pi_ext = np.maximum(pi_ext, 0.0)
            s_ext = float(np.sum(pi_ext))
            if s_ext > 0.0:
                pi_ext /= s_ext
                pi_cand, _, _ = _em_step(pi_ext)
                ll_cand = _eval_ll(pi_cand)
                if ll_cand > best_ll:
                    best_pi = pi_cand
                    best_ll = ll_cand

        # Strict monotonicity safeguard (never hide a decrease with max())
        if best_ll < cur_ll:
            ll1 = _eval_ll(pi1)
            if ll1 >= cur_ll:
                best_pi = pi1
                best_ll = ll1
            else:
                best_pi = pi
                best_ll = cur_ll

        # Exact KKT check: resurrect any excluded/suppressed component with grad > 1
        denom_best = np.maximum(A @ best_pi, 1e-300)
        grad_best = ((1.0 / denom_best) @ A) / float(G_obs)
        idx_star = int(np.argmax(grad_best))
        kkt_gap = float(grad_best[idx_star]) - 1.0

        if kkt_gap > kkt_tol and best_pi[idx_star] < 1e-3:
            pi_vdm, ll_vdm = _vdm_line_search(
                best_pi, denom_best, A[:, idx_star], idx_star, const_ll
            )
            if ll_vdm > best_ll:
                # One stabilizing EM step after VDM re-entry
                pi_vdm_em, _, _ = _em_step(pi_vdm)
                ll_vdm_em = _eval_ll(pi_vdm_em)
                if ll_vdm_em >= ll_vdm:
                    best_pi, best_ll = pi_vdm_em, ll_vdm_em
                else:
                    best_pi, best_ll = pi_vdm, ll_vdm
                denom_best = np.maximum(A @ best_pi, 1e-300)
                grad_best = ((1.0 / denom_best) @ A) / float(G_obs)
                kkt_gap = float(np.max(grad_best)) - 1.0

        diff_ll = best_ll - cur_ll
        diff_pi = float(np.max(np.abs(best_pi - pi)))
        pi = best_pi
        cur_ll = best_ll
        trace.append(cur_ll)

        if abs(diff_ll) <= tol * (1.0 + abs(cur_ll)) and diff_pi <= tol and kkt_gap <= kkt_tol:
            converged = True
            break

    return pi, cur_ll, np.asarray(trace, dtype=np.float64), n_iter, converged


def _cumulative_mfdr_1d(lfsr_1d: np.ndarray) -> np.ndarray:
    """Compute tie-invariant monotone cumulative posterior expected tail-FDR (mFDR) from 1D lfsr.

    For each finite entry ``i``, evaluates:
        ``q_mfdr[i] = mean({lfsr[j] : lfsr[j] <= lfsr[i]})``
    which is non-decreasing in ``lfsr``, exact at every threshold ``t`` (all tied entries
    share the end-of-tie cumulative mean so row permutations are strictly equivariant),
    and preserves ``NaN`` wherever ``lfsr`` is non-finite.
    """
    arr = np.asarray(lfsr_1d, dtype=np.float64).ravel()
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    if not np.any(fin):
        return out
    vf = np.clip(arr[fin], 0.0, 1.0)
    order = np.argsort(vf, kind="mergesort")
    sv = vf[order]
    n = sv.size
    cmean = np.cumsum(sv, dtype=np.float64) / np.arange(1, n + 1, dtype=np.float64)
    # Cumulative mean of sorted non-decreasing values is mathematically <= sv[k];
    # clamping protects exact tie-groups (e.g. [0.05, 0.05, 0.05]) from upward rounding.
    cmean = np.minimum(cmean, sv)
    cmean = np.clip(np.maximum.accumulate(cmean), 0.0, 1.0)
    # Broadcast end-of-tie-group cumulative mean across identical lfsr values
    if n > 1:
        tie_end = np.empty(n, dtype=bool)
        tie_end[:-1] = sv[:-1] != sv[1:]
        tie_end[-1] = True
        end_idx = np.flatnonzero(tie_end)
        starts = np.r_[0, end_idx[:-1] + 1]
        cmean = np.repeat(cmean[end_idx], end_idx - starts + 1)
    q_fin = np.empty(n, dtype=np.float64)
    q_fin[order] = cmean
    out[fin] = q_fin
    return out


def _compute_q_mfdr(lfsr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-condition ``q_mfdr`` and all-entry ``q_mfdr_global`` of shape (G, R)."""
    G, R = lfsr.shape
    q_cond = np.full((G, R), np.nan, dtype=np.float64)
    for r in range(R):
        q_cond[:, r] = _cumulative_mfdr_1d(lfsr[:, r])
    q_glob = _cumulative_mfdr_1d(lfsr.ravel()).reshape(G, R)
    return q_cond, q_glob


def mash_cr2(
    B_hat: np.ndarray,
    S_hat: np.ndarray,
    *,
    df: np.ndarray | None = None,
    V_corr: np.ndarray | str | None = None,
    gamma_scale: float | np.ndarray = 0.0,
    n_data_cov: int = 3,
    max_iter: int = 100,
    tol: float = 1e-6,
    testable: np.ndarray | None = None,
) -> dict[str, object]:
    """Multivariate Adaptive Shrinkage for multi-condition / multi-cell-type CR2 summaries.

    Borrows strength across R >= 2 conditions (cell types, doses, tissues, contrasts)
    using a mixture of zero, canonical (identity, equal-effects, singletons, simple
    equal-correlation), and Extreme-Deconvolution data-driven prior covariances across
    a multi-scale grid.

    Key upgrades for CR2 / QuickMAFFS inputs:
      - Exact null-tail Student-t-to-Gaussian SE calibration when `df` is supplied
        (mapping marginal null z-scores `b / s_eff` to exact N(0, 1) as a Gaussian
        working-likelihood approximation for calibrated null FSR control under
        heavy-tailed small-df CR2 errors).
      - Compositional scale uncertainty propagation (`gamma_scale`, scalar, (R,), or (G, R)).
      - Exact marginalization over missing / untestable `(g, r)` entries without dropping genes.
      - Optional residual correlation matrix `V_corr` (explicit (R, R) or `"estimate"`).
      - Dimensionless internal unit scaling for exact scale equivariance.
      - 100% pure NumPy / native C-ABI with zero SciPy dependency.
    """
    for name, val in (
        ("B_hat", B_hat),
        ("S_hat", S_hat),
        ("df", df),
        ("gamma_scale", gamma_scale),
        ("testable", testable),
    ):
        if val is not None and np.ma.is_masked(val):
            raise ValueError(f"{name} contains masked entries; pass NaN or an explicit boolean testable mask.")

    B_in = np.asarray(B_hat, dtype=np.float64)
    S_in = np.asarray(S_hat, dtype=np.float64)
    if B_in.ndim != 2 or S_in.ndim != 2 or B_in.shape != S_in.shape:
        raise ValueError(
            f"B_hat and S_hat must be 2D arrays of matching shape (G, R), got {B_in.shape} and {S_in.shape}."
        )
    G, R = B_in.shape
    if G == 0 or R < 2:
        raise ValueError(f"mash_cr2 requires G >= 1 and R >= 2 conditions, got shape ({G}, {R}).")

    if (
        isinstance(n_data_cov, (bool, np.bool_))
        or not isinstance(n_data_cov, (int, np.integer))
        or int(n_data_cov) < 0
    ):
        raise ValueError(f"n_data_cov must be a non-negative integer, got {n_data_cov!r}.")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or int(max_iter) < 1
    ):
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    if isinstance(tol, (bool, np.bool_)) or not np.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")

    # Validate gamma_scale (scalar, (R,), or (G, R))
    if isinstance(gamma_scale, (bool, np.bool_, str, bytes)):
        raise ValueError(f"gamma_scale must be non-negative float or array, got {gamma_scale!r}.")
    g_arr = np.asarray(gamma_scale, dtype=np.float64)
    if g_arr.ndim == 0:
        gamma_mat = np.full((G, R), float(g_arr), dtype=np.float64)
    elif g_arr.shape == (R,):
        gamma_mat = np.broadcast_to(g_arr[None, :], (G, R)).copy()
    elif g_arr.shape == (G, R):
        gamma_mat = g_arr.copy()
    else:
        raise ValueError(
            f"gamma_scale must be a scalar, shape ({R},), or shape ({G}, {R}), got {g_arr.shape}."
        )
    if not np.all(np.isfinite(gamma_mat)) or np.any(gamma_mat < 0.0):
        raise ValueError("gamma_scale entries must be finite and >= 0.")

    # Observation mask
    obs_mask = np.isfinite(B_in) & np.isfinite(S_in) & (S_in > 0.0)
    if testable is not None:
        raw_t = np.asarray(testable)
        if raw_t.shape != (G, R):
            raise ValueError(f"testable shape {raw_t.shape} must match (G, R) = ({G}, {R}).")
        obs_mask &= _validate_bool_mask(raw_t, "testable", G * R).reshape(G, R)

    df_mat: np.ndarray | None = None
    if df is not None:
        df_arr = np.asarray(df, dtype=np.float64)
        if df_arr.ndim == 0:
            df_mat = np.full((G, R), float(df_arr), dtype=np.float64)
        elif df_arr.shape == (R,):
            df_mat = np.broadcast_to(df_arr[None, :], (G, R)).copy()
        elif df_arr.shape == (G, R):
            df_mat = df_arr.copy()
        else:
            raise ValueError(f"df must be scalar, shape ({R},), or shape ({G}, {R}), got {df_arr.shape}.")
        obs_mask &= (~np.isnan(df_mat)) & (df_mat > 0.0)

    # Calibrate Student-t CR2 SEs to exact null-tail-equivalent Gaussian SEs
    S_comp_eff = np.full((G, R), np.nan, dtype=np.float64)
    if np.any(obs_mask):
        if df_mat is not None:
            S_comp_eff[obs_mask] = _calibrate_student_se(
                B_in[obs_mask], S_in[obs_mask], df_mat[obs_mask]
            )
        else:
            S_comp_eff[obs_mask] = S_in[obs_mask]

    S_eff = np.full((G, R), np.nan, dtype=np.float64)
    if np.any(obs_mask):
        with np.errstate(over="ignore"):
            S_eff[obs_mask] = np.hypot(S_comp_eff[obs_mask], gamma_mat[obs_mask])
        obs_mask &= np.isfinite(S_eff) & (S_eff > 0.0)

    V_corr_mat, v_pair_counts = _resolve_v_corr(V_corr, B_in, S_comp_eff, obs_mask)

    obs_rows = np.flatnonzero(np.any(obs_mask, axis=1))
    G_obs = int(obs_rows.size)
    nan_gr = np.full((G, R), np.nan, dtype=np.float64)
    nan_g = np.full(G, np.nan, dtype=np.float64)
    if G_obs == 0:
        return {
            "pm": nan_gr.copy(),
            "psd": nan_gr.copy(),
            "lfsr": nan_gr.copy(),
            "lfdr": nan_gr.copy(),
            "q_mfdr": nan_gr.copy(),
            "q_mfdr_global": nan_gr.copy(),
            "p_any_nonnull": nan_g.copy(),
            "pi": np.array([1.0], dtype=np.float64),
            "loglik": 0.0,
            "loglik_trace": np.array([0.0], dtype=np.float64),
            "V_corr": V_corr_mat,
            "V_corr_pair_counts": v_pair_counts,
            "S_eff": S_eff,
            "U_list": [],
            "cov_names": ["null"],
            "grid": np.zeros(0, dtype=np.float64),
            "n_iter": 0,
            "converged": True,
        }

    # Dimensionless internal unit scaling (exact scale equivariance across arbitrary units)
    unit_scale = float(np.median(S_eff[obs_mask]))
    if not np.isfinite(unit_scale) or unit_scale <= 0.0:
        unit_scale = 1.0
    B_work = B_in / unit_scale
    S_comp_work = S_comp_eff / unit_scale
    gamma_work = gamma_mat / unit_scale
    S_work = S_eff / unit_scale

    # Build canonical + data-driven prior covariance library in dimensionless coordinates
    U_list, u_names = _build_prior_library(
        B_work, S_comp_work, S_work, gamma_work, obs_mask, V_corr_mat, int(n_data_cov)
    )

    # Adaptive scale grid in dimensionless units (s0_work == 1.0)
    omega_list = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    b_obs_w = B_work[obs_mask]
    s_obs_w = S_work[obs_mask]
    fin_b = np.abs(b_obs_w) < 1e100
    if np.any(fin_b):
        with np.errstate(over="ignore"):
            excess_var = np.maximum(b_obs_w[fin_b] ** 2 - s_obs_w[fin_b] ** 2, 0.0)
        max_sig = float(np.sqrt(np.max(excess_var))) if excess_var.size > 0 else 0.0
    else:
        max_sig = 0.0
    max_se_w = float(np.max(s_obs_w)) if s_obs_w.size > 0 else 1.0
    target_max = min(max(max_sig, max_se_w), 1e12)
    extra = 0
    while target_max > omega_list[-1] and extra < 40:
        omega_list.append(omega_list[-1] * 2.0)
        extra += 1
    grid_work = np.asarray(omega_list, dtype=np.float64)
    grid_out = grid_work * unit_scale

    # Full mixture covariance list in dimensionless space: component 0 is exact null 0_{R x R}
    Sigma_list: list[np.ndarray] = [np.zeros((R, R), dtype=np.float64)]
    comp_names: list[str] = ["null"]
    for U_k, u_name in zip(U_list, u_names):
        for w_sd_w, w_sd_out in zip(grid_work, grid_out):
            Sigma_list.append((w_sd_w * w_sd_w) * U_k)
            comp_names.append(f"{u_name}@{w_sd_out:.4g}")
    L = len(Sigma_list)

    # Work on observed rows only for EM and posterior
    B_sub = B_work[obs_rows]
    S_comp_sub = S_comp_work[obs_rows]
    gamma_sub = gamma_work[obs_rows]
    obs_sub = obs_mask[obs_rows]
    patterns = _group_obs_patterns(obs_sub)

    # Step 1: Exact batched multivariate normal log-likelihood matrix (G_obs, L)
    loglik_mat = np.empty((G_obs, L), dtype=np.float64)
    chunk_size = 2048
    for rows, obs_idx in patterns:
        r_p = obs_idx.size
        n_pat = rows.size
        for start in range(0, n_pat, chunk_size):
            end = min(start + chunk_size, n_pat)
            c_rows = rows[start:end]
            b_c = B_sub[c_rows][:, obs_idx]
            V_c = _build_V_for_rows(c_rows, obs_idx, S_comp_sub, gamma_sub, V_corr_mat)
            if r_p == 1:
                v0 = V_c[:, 0, 0]
                with np.errstate(over="ignore", invalid="ignore"):
                    b0_sq = b_c[:, 0] ** 2
                for l in range(L):
                    m0 = np.maximum(v0 + Sigma_list[l][obs_idx[0], obs_idx[0]], 1e-300)
                    with np.errstate(over="ignore", invalid="ignore"):
                        loglik_mat[c_rows, l] = -0.5 * (_LOG_2PI + np.log(m0) + b0_sq / m0)
            else:
                for l in range(L):
                    Sig_oo = Sigma_list[l][np.ix_(obs_idx, obs_idx)]
                    if l == 0:
                        L_c = _safe_batched_cholesky(V_c)
                        logdet = 2.0 * np.sum(
                            np.log(np.maximum(np.diagonal(L_c, axis1=-2, axis2=-1), 1e-300)),
                            axis=-1,
                        )
                        z = np.linalg.solve(L_c, b_c[:, :, None])[:, :, 0]
                        with np.errstate(over="ignore", invalid="ignore"):
                            quad = np.sum(z * z, axis=-1)
                        loglik_mat[c_rows, l] = -0.5 * (float(r_p) * _LOG_2PI + logdet + quad)
                    else:
                        v_min = float(np.min(np.diagonal(V_c, axis1=-2, axis2=-1)))
                        sig_max = float(np.max(np.diag(Sig_oo)))
                        if sig_max > 1e6 * max(v_min, 1e-300):
                            # Cancellation-free whitened eigendecomposition: V + Sigma = L_v Q (I + Lambda) Q^T L_v^T
                            L_v = _safe_batched_cholesky(V_c)
                            logdet_v = 2.0 * np.sum(
                                np.log(np.maximum(np.diagonal(L_v, axis1=-2, axis2=-1), 1e-300)),
                                axis=-1,
                            )
                            rhs_sig = np.broadcast_to(Sig_oo[None, :, :], (c_rows.size, r_p, r_p))
                            # T = L_v^{-1} Sig_oo, S_w = L_v^{-1} Sig_oo L_v^{-T} = (L_v^{-1} T^T)^T
                            T_w = np.linalg.solve(L_v, rhs_sig)
                            S_w = np.linalg.solve(L_v, np.swapaxes(T_w, -1, -2))
                            S_w = 0.5 * (S_w + np.swapaxes(S_w, -1, -2))
                            lam, Q = np.linalg.eigh(S_w)
                            lam = np.maximum(lam, 0.0)
                            logdet = logdet_v + np.sum(np.log1p(lam), axis=-1)
                            b_w = np.linalg.solve(L_v, b_c[:, :, None])[:, :, 0]
                            u_w = np.einsum("gji,gj->gi", Q, b_w)
                            with np.errstate(over="ignore", invalid="ignore"):
                                quad = np.sum((u_w * u_w) / (1.0 + lam), axis=-1)
                            loglik_mat[c_rows, l] = -0.5 * (float(r_p) * _LOG_2PI + logdet + quad)
                        else:
                            M_c = V_c + Sig_oo[None, :, :]
                            L_c = _safe_batched_cholesky(M_c)
                            logdet = 2.0 * np.sum(
                                np.log(np.maximum(np.diagonal(L_c, axis1=-2, axis2=-1), 1e-300)),
                                axis=-1,
                            )
                            z = np.linalg.solve(L_c, b_c[:, :, None])[:, :, 0]
                            with np.errstate(over="ignore", invalid="ignore"):
                                quad = np.sum(z * z, axis=-1)
                            loglik_mat[c_rows, l] = -0.5 * (float(r_p) * _LOG_2PI + logdet + quad)

    # Filter out any rows whose log-likelihood overflowed to -inf/NaN across ALL components
    row_max_all = np.max(loglik_mat, axis=1)
    finite_ll = np.isfinite(row_max_all)
    if not np.any(finite_ll):
        return {
            "pm": nan_gr.copy(),
            "psd": nan_gr.copy(),
            "lfsr": nan_gr.copy(),
            "lfdr": nan_gr.copy(),
            "q_mfdr": nan_gr.copy(),
            "q_mfdr_global": nan_gr.copy(),
            "p_any_nonnull": nan_g.copy(),
            "pi": np.eye(1, L, dtype=np.float64)[0],
            "loglik": float("nan"),
            "loglik_trace": np.array([float("nan")], dtype=np.float64),
            "V_corr": V_corr_mat,
            "V_corr_pair_counts": v_pair_counts,
            "S_eff": S_eff,
            "U_list": U_list,
            "cov_names": comp_names,
            "grid": grid_out,
            "n_iter": 0,
            "converged": False,
        }

    # Step 2: Fit mixture weights pi via monotone SQUAREM + VDM EM on finite-likelihood rows
    pi, final_ll_w, ll_trace_w, n_iter, converged = _fit_mixture_em_squarem(
        loglik_mat[finite_ll], max_iter=int(max_iter), tol=float(tol)
    )
    n_obs_entries_fin = float(np.sum(obs_sub[finite_ll]))
    jacobian_shift = n_obs_entries_fin * math.log(unit_scale)
    final_ll = final_ll_w - jacobian_shift
    ll_trace = ll_trace_w - jacobian_shift

    # Step 3: Exact posterior weights w_{gl} normalized purely in shifted coordinates
    W = np.full((G_obs, L), np.nan, dtype=np.float64)
    log_pi = np.where(pi > 0.0, np.log(np.maximum(pi, 1e-300)), -np.inf)
    lw_fin = loglik_mat[finite_ll] + log_pi[None, :]
    lmax_fin = np.max(lw_fin, axis=1, keepdims=True)
    ok_w = np.isfinite(lmax_fin[:, 0])
    if np.any(ok_w):
        fin_indices = np.flatnonzero(finite_ll)[ok_w]
        shifted = lw_fin[ok_w] - lmax_fin[ok_w]
        exp_s = np.exp(shifted)
        W[fin_indices] = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    valid_post_row = np.all(np.isfinite(W), axis=1)

    # Step 4: Exact cancellation-free multivariate mixture posterior summaries
    pm_sub = np.full((G_obs, R), np.nan, dtype=np.float64)
    psd_sub = np.full((G_obs, R), np.nan, dtype=np.float64)
    lfdr_sub = np.full((G_obs, R), np.nan, dtype=np.float64)
    lfsr_sub = np.full((G_obs, R), np.nan, dtype=np.float64)
    p_any_sub = np.full(G_obs, np.nan, dtype=np.float64)

    p_any_sub[valid_post_row] = np.clip(1.0 - W[valid_post_row, 0], 0.0, 1.0)
    active_comps = [l for l in range(1, L) if pi[l] > 0.0]

    for rows, obs_idx in patterns:
        rows_ok = rows[valid_post_row[rows]]
        if rows_ok.size == 0:
            continue
        r_p = obs_idx.size
        n_pat = rows_ok.size
        for start in range(0, n_pat, chunk_size):
            end = min(start + chunk_size, n_pat)
            c_rows = rows_ok[start:end]
            B_c = c_rows.size
            b_c = B_sub[c_rows][:, obs_idx]
            V_c = _build_V_for_rows(c_rows, obs_idx, S_comp_sub, gamma_sub, V_corr_mat)

            w0_c = W[c_rows, 0:1]
            pm_c = np.zeros((B_c, R), dtype=np.float64)
            p_zero_c = w0_c.repeat(R, axis=1)
            p_pos_c = np.zeros((B_c, R), dtype=np.float64)
            p_neg_c = np.zeros((B_c, R), dtype=np.float64)
            comp_moments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

            for l in active_comps:
                w_l = W[c_rows, l]
                if not np.any(w_l > 1e-15):
                    continue
                Sig_l = Sigma_list[l]
                sig_diag = np.diag(Sig_l)
                Sig_o_all = Sig_l[obs_idx, :]
                Sig_oo = Sig_l[np.ix_(obs_idx, obs_idx)]

                if r_p == 1:
                    o0 = obs_idx[0]
                    v0 = V_c[:, 0, 0]
                    s00 = Sig_oo[0, 0]
                    inv_m = 1.0 / np.maximum(v0 + s00, 1e-300)
                    u_row = Sig_o_all[0, :]
                    mu = (b_c[:, 0] * inv_m)[:, None] * u_row[None, :]
                    var = np.maximum(sig_diag[None, :] - inv_m[:, None] * (u_row * u_row)[None, :], 0.0)
                    # Exact cancellation-free observed variance: v0 * s00 / (v0 + s00)
                    var[:, o0] = np.maximum((v0 * s00) * inv_m, 0.0)
                else:
                    v_diag_o = np.diagonal(V_c, axis1=-2, axis2=-1)
                    sig_diag_o = sig_diag[obs_idx]
                    if float(np.max(sig_diag_o)) > 1e6 * max(float(np.min(v_diag_o)), 1e-300):
                        # Exact cancellation-free whitened posterior for extreme prior-to-noise ratio:
                        # V_oo = L_v L_v^T, L_v^{-1} Sig_oo L_v^{-T} = Q Lambda Q^T
                        L_v = _safe_batched_cholesky(V_c)
                        rhs_sig = np.broadcast_to(Sig_oo[None, :, :], (B_c, r_p, r_p))
                        T_w = np.linalg.solve(L_v, rhs_sig)
                        S_w = np.linalg.solve(L_v, np.swapaxes(T_w, -1, -2))
                        S_w = 0.5 * (S_w + np.swapaxes(S_w, -1, -2))
                        lam, Q = np.linalg.eigh(S_w)
                        lam = np.maximum(lam, 0.0)
                        shrink_f = lam / (1.0 + lam)  # exact in [0, 1) even at lam=1e30!
                        b_w = np.linalg.solve(L_v, b_c[:, :, None])[:, :, 0]
                        u_w = np.einsum("gji,gj->gi", Q, b_w)
                        # Observed coordinates: mu_o = L_v Q (shrink_f * u_w),
                        # Sigma_post_oo = L_v Q diag(shrink_f) Q^T L_v^T (ZERO subtraction!)
                        LQ = np.matmul(L_v, Q)  # (B_c, r_p, r_p)
                        mu_o = np.einsum("gij,gj->gi", LQ, shrink_f * u_w)
                        var_o = np.sum((LQ * LQ) * shrink_f[:, None, :], axis=-1)
                        mu = np.zeros((B_c, R), dtype=np.float64)
                        var = np.zeros((B_c, R), dtype=np.float64)
                        mu[:, obs_idx] = mu_o
                        var[:, obs_idx] = np.maximum(var_o, 0.0)
                        if r_p < R:
                            miss_idx = np.setdiff1d(np.arange(R, dtype=np.int64), obs_idx, assume_unique=True)
                            Sig_om = Sig_l[np.ix_(obs_idx, miss_idx)]  # (r_p, R - r_p)
                            rhs_m = np.broadcast_to(Sig_om[None, :, :], (B_c, r_p, miss_idx.size))
                            # C = Q^T L_v^{-1} Sig_om  (B_c, r_p, m)
                            C_m = np.einsum("gji,gjk->gik", Q, np.linalg.solve(L_v, rhs_m))
                            mu[:, miss_idx] = np.einsum("gik,gi->gk", C_m, u_w / (1.0 + lam))
                            var[:, miss_idx] = np.maximum(
                                sig_diag[miss_idx][None, :]
                                - np.sum((C_m * C_m) / (1.0 + lam)[:, :, None], axis=1),
                                0.0,
                            )
                    else:
                        M_c = V_c + Sig_oo[None, :, :]
                        L_c = _safe_batched_cholesky(M_c)
                        rhs_s = np.broadcast_to(Sig_o_all[None, :, :], (B_c, r_p, R))
                        Y = np.linalg.solve(L_c, rhs_s)
                        z = np.linalg.solve(L_c, b_c[:, :, None])[:, :, 0]
                        mu = np.einsum("gir,gi->gr", Y, z)
                        var = np.maximum(sig_diag[None, :] - np.sum(Y * Y, axis=1), 0.0)
                        sig_diag_o_b = sig_diag_o[None, :]
                        if np.any(sig_diag_o_b > v_diag_o):
                            W_v = np.linalg.solve(L_c, V_c)
                            var_vform = np.maximum(v_diag_o - np.sum(W_v * W_v, axis=1), 0.0)
                            var[:, obs_idx] = np.where(sig_diag_o_b > v_diag_o, var_vform, var[:, obs_idx])

                w_col = w_l[:, None]
                pm_c += w_col * mu
                comp_moments.append((w_col, mu, var))

                zero_prior = sig_diag <= 0.0
                z_cols = np.flatnonzero(zero_prior)
                if z_cols.size > 0:
                    p_zero_c[:, z_cols] += w_col

                nz_cols = np.flatnonzero(~zero_prior)
                if nz_cols.size > 0:
                    mu_nz = mu[:, nz_cols]
                    var_nz = var[:, nz_cols]
                    # Scale-relative variance floor (safe in dimensionless unit-scaled space)
                    var_floor = 1e-30 * np.maximum(sig_diag[nz_cols][None, :], 1e-30)
                    pos_var = var_nz > var_floor
                    if np.all(pos_var):
                        z_post = mu_nz / np.sqrt(var_nz)
                        p_pos_c[:, nz_cols] += w_col * _pure_norm_sf(-z_post)
                        p_neg_c[:, nz_cols] += w_col * _pure_norm_sf(z_post)
                    else:
                        p_p = np.zeros_like(mu_nz)
                        p_n = np.zeros_like(mu_nz)
                        p_z = np.zeros_like(mu_nz)
                        if np.any(pos_var):
                            zp = mu_nz[pos_var] / np.sqrt(var_nz[pos_var])
                            p_p[pos_var] = _pure_norm_sf(-zp)
                            p_n[pos_var] = _pure_norm_sf(zp)
                        det = ~pos_var
                        if np.any(det):
                            p_p[det] = np.where(mu_nz[det] > 0.0, 1.0, 0.0)
                            p_n[det] = np.where(mu_nz[det] < 0.0, 1.0, 0.0)
                            p_z[det] = np.where(mu_nz[det] == 0.0, 1.0, 0.0)
                        p_pos_c[:, nz_cols] += w_col * p_p
                        p_neg_c[:, nz_cols] += w_col * p_n
                        p_zero_c[:, nz_cols] += w_col * p_z

            # Cancellation-free posterior variance around final pm_c (including null component l=0!)
            post_var_c = w0_c * (pm_c * pm_c)
            for w_col, mu_l, var_l in comp_moments:
                diff_l = mu_l - pm_c
                post_var_c += w_col * (var_l + diff_l * diff_l)

            pm_sub[c_rows] = pm_c * unit_scale
            psd_sub[c_rows] = np.sqrt(np.maximum(post_var_c, 0.0)) * unit_scale
            lfdr_sub[c_rows] = np.clip(p_zero_c, 0.0, 1.0)
            lfsr_sub[c_rows] = np.clip(p_zero_c + np.minimum(p_pos_c, p_neg_c), 0.0, 1.0)

    pm_out = nan_gr.copy()
    psd_out = nan_gr.copy()
    lfsr_out = nan_gr.copy()
    lfdr_out = nan_gr.copy()
    p_any_out = nan_g.copy()

    pm_out[obs_rows] = pm_sub
    psd_out[obs_rows] = psd_sub
    lfsr_out[obs_rows] = lfsr_sub
    lfdr_out[obs_rows] = lfdr_sub
    p_any_out[obs_rows] = p_any_sub
    q_mfdr_out, q_mfdr_global_out = _compute_q_mfdr(lfsr_out)

    return {
        "pm": pm_out,
        "psd": psd_out,
        "lfsr": lfsr_out,
        "lfdr": lfdr_out,
        "q_mfdr": q_mfdr_out,
        "q_mfdr_global": q_mfdr_global_out,
        "p_any_nonnull": p_any_out,
        "pi": pi,
        "loglik": float(final_ll),
        "loglik_trace": ll_trace,
        "V_corr": V_corr_mat,
        "V_corr_pair_counts": v_pair_counts,
        "S_eff": S_eff,
        "U_list": U_list,
        "cov_names": comp_names,
        "grid": grid_out,
        "n_iter": int(n_iter),
        "converged": bool(converged),
    }
