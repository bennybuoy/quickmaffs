"""Multi-Contrast / Nonlinear Trajectory Omnibus CR2 (`run_multicontrast_cr2`),
B-Spline Basis Helper (`spline_basis`), and Automatic Latent-Cluster Correlation
Diagnostic (`detect_latent_clusters`).

Pure NumPy + stdlib math + existing `quickmaffs` helpers (ZERO SciPy dependency).

Statistical Design:
1. Single-Pass Joint Omnibus Test (Pustejovsky & Tipton 2018, JBES):
   - Fits the Fisher-consistent Huberized NB GLM ONCE via `fit_huber_nb_glm` (or reuses a
     pre-fitted `fit` dict), eliminating q redundant GLM fits.
   - Reduces any rank-deficient contrast matrix C (q x F) to its independent row space
     of rank q_eff via SVD while verifying full-row-space estimability against ker(X).
   - Computes the exact O(P F^2 + F^3) score-space Bell-McCaffrey CR2 (or HC2) q x q
     sandwich covariance matrix V_g with full Stefanski-Boos dispersion-coupling adjustment.
   - Computes exact Pustejovsky-Tipton (2018) HTZ Satterthwaite degrees of freedom eta_g
     via an exact O(P (F q)^2) 4-index Gram contraction (O(N (F q)^2) for HC2), matching
     the Frobenius variance of the standardized Wishart approximation E[||V_tilde - I_q||_F^2]
     = q(q + 1) / eta_g. Reduces identically to 1-D Bell-McCaffrey df_BM when q = 1, and
     is strictly invariant under C -> M C for any invertible M in GL(q).
   - Applies optional GL(q)-invariant matrix Smyth (2004) EB covariance moderation in
     generalized-eigenvalue (Loewner) coordinates and enforces the exact Loewner Poisson
     covariance floor `(0.05 if allow_underdispersion else 1.0) * V_poisson` so V_g is
     strictly SPD.
   - Evaluates the exact HTZ F-statistic:
         F_HTZ = ((eta - q + 1) / (eta * q)) * (C beta)^T V^{-1} (C beta) ~ F(q, eta - q + 1)
     using a pure-Python/math DiDonato-Morris (TOMS 708) continued-fraction regularized
     incomplete beta survival function `f_sf` accurate to < 1e-12 vs SciPy.
   - In the same single pass, evaluates exact 1-D per-contrast results (`contrast_lfc_log2`,
     `contrast_se_log2`, `contrast_t_stat`, `contrast_df_eff`, `contrast_p_raw`,
     `contrast_q_fdr`) for every row of the supplied contrast matrix.
2. Automatic Latent-Cluster Correlation Diagnostic (`detect_latent_clusters`):
   - Projects out the supplied design matrix X from log-normalized counts or residuals,
     computes exact projection-null expected correlation R_0 = (I - P_X) / sqrt(diag),
     excess sample-sample correlation dR = R - R_0, whitened residual spectrum against
     the Marchenko-Pastur upper edge, effective sample size n_eff, and connected-component
     suspected sample blocks, flagging hidden batch/lab/donor correlation while remaining
     silent on independent null designs.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .native_backend import (
    eval_multicontrast_1d_native as _eval_multicontrast_1d_native,
    eval_sep_fisher_h_native as _eval_sep_fisher_h_native,
    eval_sep_null_1d_native as _eval_sep_null_1d_native,
    eval_v_prior_1d_native as _eval_v_prior_1d_native,
    native_multicontrast_1d_available as _native_multicontrast_1d_available,
    native_sep_helpers_available as _native_sep_helpers_available,
    native_v_prior_1d_available as _native_v_prior_1d_available,
)
from ._design import empty_arm_direction, explicit_intercept, predictor_basis
from ._identifiers import _validate_fit_params
from ._special import (
    _betainc_zw,
    _gammainc_p_q_scalar,
    chi2_sf as _chi2_sf,
    digamma as _digamma_np,
    f_sf as _f_sf_special,
    t_sf_two_sided as _student_t_two_sided_p,
    trigamma as _trigamma_np,
)


def f_sf(x, df1, df2):
    """F survival function P(F_{df1, df2} >= x), handling extreme finite df2 >= 1e15 via chi2_sf."""
    x_a, d1_a, d2_a = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(df1, dtype=np.float64),
        np.asarray(df2, dtype=np.float64),
    )
    large_d2 = np.isfinite(d1_a) & (d1_a > 0.0) & ((d2_a >= 1e15) | np.isposinf(d2_a)) & np.isfinite(x_a) & (x_a >= 0.0)
    if not np.any(large_d2):
        return _f_sf_special(x, df1, df2)
    out = np.empty(x_a.shape, dtype=np.float64)
    if np.any(~large_d2):
        out[~large_d2] = np.asarray(
            _f_sf_special(x_a[~large_d2], d1_a[~large_d2], d2_a[~large_d2]),
            dtype=np.float64,
        )
    out[large_d2] = np.asarray(
        _chi2_sf(d1_a[large_d2] * x_a[large_d2], d1_a[large_d2]),
        dtype=np.float64,
    )
    return float(out) if np.ndim(x) == 0 and np.ndim(df1) == 0 and np.ndim(df2) == 0 else out
from .huber_nb import (
    _CR2_UNIT_LEV_CUTOFF,
    _build_cluster_csr_layout,
    _cr2_single_gene_firth,
    _cr2_single_gene_firth_from_cache,
    _cr2_single_gene_firth_prepare,
    _detach_large_origin,
    _donor_icc,
    _has_per_gene_exact_copies,
    _infer_discrete_contrast_groups,
    _mallows_leverage_weights,
    _resolve_groups_arg,
    _separation_null,
    _separation_null_diag_batch,
    _shift_contrast_for_origin,
    _verify_firth_converged_at_beta,
    _warn_continuous_heteroskedasticity,
    fit_huber_nb_glm,
)
from .ihw import (
    compute_ortho_multi_features,
    ihw_adjust,
    independent_abundance_covariate,
    np_lfdr_adjust,
)
from .inference import bh_adjust
from .native_backend import (
    _validate_unit_ids,
    has_core_symbol,
    native_available,
    nb_huber_moments_ext_native,
    nb_huber_moments_native,
)
from .scale import (
    dispersion_unbiased_size_factors,
    library_size_factors,
    median_of_ratios_size_factors,
    normalize_norm_method,
)

_INV_LN2: float = 1.0 / math.log(2.0)
_C_DISP: float = 2.5
_PRIOR_DF: float = 4.0


# ---------------------------------------------------------------------------
# Pure-NumPy / stdlib math special functions (delegated to quickmaffs._special)
# ---------------------------------------------------------------------------


def _smyth_eb_parameters_pure(
    ratio_sm: np.ndarray,
    df_eff: np.ndarray,
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
) -> tuple[float, float, bool]:
    """Pure-NumPy exact Smyth (2004) §6.2 empirical Bayes scaled-F parameters (zero SciPy)."""
    r_v = np.asarray(ratio_sm, dtype=np.float64).ravel()
    df_v = np.maximum(np.asarray(df_eff, dtype=np.float64).ravel(), 1.0)
    if r_v.size < 2:
        return 1e6, 1.0, True

    half_d = 0.5 * df_v
    e_g = np.log(r_v) - _digamma_np(half_d) + np.log(half_d)
    mean_e = float(np.mean(e_g))
    var_e = float(np.var(e_g, ddof=1))
    exp_var = float(np.mean(_trigamma_np(half_d)))
    excess_var = var_e - exp_var

    if excess_var <= 2e-6:
        prior_ratio = float(np.clip(math.exp(mean_e), prior_lo, prior_hi))
        return 1e6, prior_ratio, True

    d0_min = 1e-3
    d0_max = 1e6
    if float(_trigamma_np(0.5 * d0_min)) <= excess_var:
        d0 = d0_min
    elif float(_trigamma_np(0.5 * d0_max)) >= excess_var:
        d0 = d0_max
    else:
        lo_l = math.log(d0_min)
        hi_l = math.log(d0_max)
        for _ in range(48):
            mid_l = 0.5 * (lo_l + hi_l)
            mid_d = math.exp(mid_l)
            if float(_trigamma_np(0.5 * mid_d)) > excess_var:
                lo_l = mid_l
            else:
                hi_l = mid_l
        d0 = math.exp(0.5 * (lo_l + hi_l))

    half_d0 = 0.5 * d0
    log_s0 = mean_e + float(_digamma_np(half_d0)) - math.log(half_d0)
    prior_ratio = float(np.clip(math.exp(log_s0), prior_lo, prior_hi))
    return d0, prior_ratio, False


# ---------------------------------------------------------------------------
# Zero-SciPy NB Huber Moments (Native C++ fast path + pure-math fallback)
# ---------------------------------------------------------------------------


def _disp_c_eff(mu: np.ndarray, c_disp: float = _C_DISP) -> np.ndarray:
    mu_s = np.maximum(mu, 1e-12)
    return np.maximum(c_disp, (2.5 - mu_s) / np.sqrt(mu_s))


def _nb_moments_ext_pure_scalar(
    mu_v: float, ph_v: float, c_v: float
) -> tuple[float, float, float, float, float]:
    """Exact pure-math Stein-identity NB Huber moments (a, m, q2, r1m, r2m) without SciPy."""
    if math.isnan(mu_v) or math.isnan(ph_v) or math.isnan(c_v):
        return math.nan, math.nan, math.nan, math.nan, math.nan
    if mu_v <= 0.0 or c_v <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    if not math.isfinite(c_v):
        return 0.0, 1.0, 1.0, 0.0, 1.0

    ph_v = max(ph_v, 0.0)
    v = mu_v + ph_v * mu_v * mu_v
    sd = math.sqrt(v)
    lo_d = mu_v - c_v * sd
    hi_d = mu_v + c_v * sd
    q2_cap = min(1.0, c_v * c_v)
    m_cap = min(1.0, c_v)

    if mu_v > 1e8 or hi_d > 1e15:
        if ph_v >= 1e-8:
            th = 1.0 / ph_v
            sdg = math.sqrt(ph_v)
            x1 = max(0.0, 1.0 - c_v * sdg)
            x2 = 1.0 + c_v * sdg
            p_l = _gammainc_p_q_scalar(th, th * x1)[0] if x1 > 0.0 else 0.0
            p_u = _gammainc_p_q_scalar(th, th * x2)[1]
            p_m = max(0.0, min(1.0, 1.0 - p_l - p_u))
            lg_th = math.lgamma(th)
            lp1 = (th * math.log(th) - lg_th + th * math.log(x1) - th * x1) if x1 > 0.0 else -1e9
            lp2 = th * math.log(th) - lg_th + th * math.log(x2) - th * x2
            b1 = math.exp(lp1) if lp1 > -740.0 else 0.0
            b2 = math.exp(lp2) if lp2 > -740.0 else 0.0
            r1m = sdg * (b1 - b2)
            a_val = c_v * (p_u - p_l) + r1m
            r2m = max(0.0, p_m + (ph_v + x1 - 1.0) * b1 - (ph_v + x2 - 1.0) * b2)
            q2 = min(q2_cap, max(0.0, (c_v * c_v) * (p_l + p_u) + r2m))
            m_val = min(m_cap, max(q2, c_v * sdg * (b1 + b2) + r2m))
            return a_val, m_val, q2, r1m, min(r2m, q2)
        inv_s2 = 0.70710678118654752440
        tail = math.erfc(c_v * inv_s2)
        r2m = _gammainc_p_q_scalar(1.5, 0.5 * c_v * c_v)[0]
        q2 = min(q2_cap, max(0.0, r2m + (c_v * c_v) * tail))
        m_val = min(m_cap, max(q2, math.erf(c_v * inv_s2)))
        return 0.0, m_val, q2, 0.0, min(r2m, q2)

    if hi_d < 1.0:
        pm = ph_v * mu_v
        log_p0 = -math.log1p(pm) / ph_v if pm > 1e-15 else -mu_v
        p0 = math.exp(log_p0)
        p_u = max(0.0, min(1.0, -math.expm1(log_p0)))
        r0_abs = mu_v / sd
        r0_sq = (mu_v * mu_v) / v
        if lo_d <= 0.0:
            r1m = -p0 * r0_abs
            r2m = p0 * r0_sq
            a_val = r1m + c_v * p_u
            q2 = min(q2_cap, max(0.0, r2m + (c_v * c_v) * p_u))
            m_val = min(m_cap, max(0.0, r2m + c_v * p0 * r0_abs))
            return a_val, m_val, q2, r1m, min(r2m, q2)
        return (
            c_v * (p_u - p0),
            min(m_cap, 2.0 * c_v * p0 * r0_abs),
            min(q2_cap, c_v * c_v),
            0.0,
            0.0,
        )

    def _eval_bd(k_int: int) -> tuple[float, float, float]:
        if k_int < 0:
            return 0.0, 1.0, 0.0
        kf = float(k_int)
        if ph_v * mu_v < 1e-8:
            sf0, f0 = _gammainc_p_q_scalar(kf + 1.0, mu_v)
            lpmf = -mu_v + kf * math.log(mu_v) - math.lgamma(kf + 1.0)
            b_val = math.exp(lpmf) if lpmf > -740.0 else 0.0
            return f0, sf0, b_val
        th = 1.0 / ph_v
        denom = 1.0 + ph_v * mu_v
        p = 1.0 / denom
        q = (ph_v * mu_v) / denom
        f0 = _betainc_zw(th, kf + 1.0, p, q)
        sf0 = _betainc_zw(kf + 1.0, th, q, p)
        if th > 1e6:
            inc = (th + kf - 0.5) * math.log1p(kf / th) - kf - (kf / th) / (12.0 * (th + kf))
            lpmf = (
                inc
                - math.lgamma(kf + 1.0)
                + kf * math.log(mu_v)
                - (th + kf) * math.log1p(ph_v * mu_v)
            )
        else:
            lpmf = (
                math.lgamma(kf + th)
                - math.lgamma(kf + 1.0)
                - math.lgamma(th)
                + th * (-math.log1p(ph_v * mu_v))
                + kf * math.log(max(q, 1e-300))
            )
        pmf = math.exp(lpmf) if lpmf > -740.0 else 0.0
        return f0, sf0, (1.0 + ph_v * kf) * pmf

    k2 = int(math.floor(hi_d))
    j1 = int(math.ceil(lo_d)) if lo_d > 0.0 else 0
    k1 = j1 - 1
    f0_2, sf0_2, b2 = _eval_bd(k2)
    f0_1, _, b1 = _eval_bd(k1)
    if k1 < 0 and sf0_2 == 0.0 and b2 == 0.0:
        return 0.0, m_cap, q2_cap, 0.0, min(1.0, q2_cap)

    p_l = f0_1
    p_u = sf0_2
    p_m = max(0.0, min(1.0, f0_2 - f0_1))
    r1m = (mu_v / sd) * (b1 - b2)
    a_val = c_v * (p_u - p_l) + r1m
    k2f = float(k2)
    k1f = float(max(k1, 0))
    t2_2 = (1.0 + mu_v * (k2f - mu_v) / v) * b2
    t2_1 = (1.0 + mu_v * (k1f - mu_v) / v) * b1 if k1 >= 0 else 0.0
    r2m = max(0.0, p_m - t2_2 + t2_1)
    q2 = min(q2_cap, max(0.0, (c_v * c_v) * (p_l + p_u) + r2m))
    m_val = min(m_cap, max(0.0, c_v * (mu_v / sd) * (b1 + b2) + r2m))
    return a_val, m_val, q2, r1m, min(r2m, q2)


def _nb_moments_ext_zero_scipy(
    mu: np.ndarray,
    phi: np.ndarray,
    c: float | np.ndarray,
    *,
    need_r12: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-SciPy vectorized NB Huber moments (a, m, q2, r1m, r2m).

    Uses C++ native SIMD `nb_huber_moments_native` for scalar `c` (and for interior ranges of
    array-valued `c` when large) with exact pure-math Stein-identity fallback.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    shape = np.broadcast_shapes(mu_arr.shape, phi_arr.shape, c_arr.shape)
    mu_b = np.broadcast_to(mu_arr, shape)
    phi_b = np.broadcast_to(phi_arr, shape)
    c_b = np.broadcast_to(c_arr, shape)
    n_tot = mu_b.size

    if n_tot == 0:
        z = np.empty(shape, dtype=np.float64)
        return z, z.copy(), z.copy(), z.copy(), z.copy()

    use_native = native_available()
    is_scalar_c = c_arr.ndim == 0 or (n_tot > 0 and float(np.ptp(c_b)) == 0.0)
    if use_native and is_scalar_c and not need_r12:
        c_val = float(c_b.ravel()[0])
        if math.isfinite(c_val) and c_val > 0.0:
            a0, m0, q20 = nb_huber_moments_native(mu_b, phi_b, c_val)
            z = np.zeros(shape, dtype=np.float64)
            return a0, m0, q20, z, z

    # Exact C++17 OpenMP Stein-identity kernel for arbitrary scalar or per-element c (zero grid approx, bounded RAM)
    if use_native and has_core_symbol("quickmaffs_nb_huber_moments_ext_vec_c_f64"):
        return nb_huber_moments_ext_native(mu_arr, phi_arr, c_arr, need_r12=need_r12)

    if use_native and is_scalar_c:
        c_val = float(c_b.ravel()[0])
        if math.isfinite(c_val) and c_val > 0.0:
            a0, m0, q20 = nb_huber_moments_native(mu_b, phi_b, c_val)
            eps = 1e-6 * max(c_val, 1.0)
            ap, _, q2p = nb_huber_moments_native(mu_b, phi_b, c_val + eps)
            am, _, q2m = nb_huber_moments_native(mu_b, phi_b, max(c_val - eps, 1e-12))
            denom = (c_val + eps) - max(c_val - eps, 1e-12)
            r1m = a0 - c_val * ((ap - am) / denom)
            r2m = np.clip(q20 - 0.5 * c_val * ((q2p - q2m) / denom), 0.0, q20)
            return a0, m0, q20, r1m, r2m

    # Fast native path when most entries share a constant cutoff (e.g. c == 2.5 for mu >= 0.57)
    if use_native and n_tot > 4000:
        mf = mu_b.ravel()
        pf = phi_b.ravel()
        cf = c_b.ravel()
        out_a = np.empty(n_tot, dtype=np.float64)
        out_m = np.empty(n_tot, dtype=np.float64)
        out_q2 = np.empty(n_tot, dtype=np.float64)
        out_r1 = np.empty(n_tot, dtype=np.float64)
        out_r2 = np.empty(n_tot, dtype=np.float64)

        # Handle exact mode cutoff (e.g. c == 2.5) in a single C++ SIMD pass
        done = np.zeros(n_tot, dtype=bool)
        c_mode = float(np.median(cf[np.isfinite(cf)])) if np.any(np.isfinite(cf)) else math.nan
        if math.isfinite(c_mode) and c_mode > 0.0:
            at_mode = cf == c_mode
            if int(np.sum(at_mode)) > 256:
                a0, m0, q20 = nb_huber_moments_native(mf[at_mode], pf[at_mode], c_mode)
                out_a[at_mode] = a0
                out_m[at_mode] = m0
                out_q2[at_mode] = q20
                if need_r12:
                    eps = 1e-6 * max(c_mode, 1.0)
                    ap, _, q2p = nb_huber_moments_native(mf[at_mode], pf[at_mode], c_mode + eps)
                    am, _, q2m = nb_huber_moments_native(
                        mf[at_mode], pf[at_mode], max(c_mode - eps, 1e-12)
                    )
                    denom = (c_mode + eps) - max(c_mode - eps, 1e-12)
                    out_r1[at_mode] = a0 - c_mode * ((ap - am) / denom)
                    out_r2[at_mode] = np.clip(q20 - 0.5 * c_mode * ((q2p - q2m) / denom), 0.0, q20)
                else:
                    out_r1[at_mode] = 0.0
                    out_r2[at_mode] = 0.0
                done[at_mode] = True

        in_band = (~done) & np.isfinite(cf) & (cf >= 1.0) & (cf <= 2.6)
        if np.any(in_band):
            mi = mf[in_band]
            pi = pf[in_band]
            ci = cf[in_band]
            n_grid = 25
            c_grid = np.linspace(1.0, 2.6, n_grid)
            dc = float(c_grid[1] - c_grid[0])
            tab_a = np.empty((n_grid, mi.size), dtype=np.float64)
            tab_m = np.empty((n_grid, mi.size), dtype=np.float64)
            tab_q2 = np.empty((n_grid, mi.size), dtype=np.float64)
            for j, cj in enumerate(c_grid):
                aj, mj, qj = nb_huber_moments_native(mi, pi, float(cj))
                tab_a[j] = aj
                tab_m[j] = mj
                tab_q2[j] = qj
            pos = (ci - 1.0) / dc
            idx0 = np.clip(pos.astype(np.int64), 0, n_grid - 2)
            frac = pos - idx0
            ar = np.arange(mi.size)
            a0 = (1.0 - frac) * tab_a[idx0, ar] + frac * tab_a[idx0 + 1, ar]
            m0 = (1.0 - frac) * tab_m[idx0, ar] + frac * tab_m[idx0 + 1, ar]
            q0 = (1.0 - frac) * tab_q2[idx0, ar] + frac * tab_q2[idx0 + 1, ar]
            out_a[in_band] = a0
            out_m[in_band] = m0
            out_q2[in_band] = q0
            if need_r12:
                da = (tab_a[idx0 + 1, ar] - tab_a[idx0, ar]) / dc
                dq2 = (tab_q2[idx0 + 1, ar] - tab_q2[idx0, ar]) / dc
                out_r1[in_band] = a0 - ci * da
                out_r2[in_band] = np.clip(q0 - 0.5 * ci * dq2, 0.0, q0)
            else:
                out_r1[in_band] = 0.0
                out_r2[in_band] = 0.0
            done[in_band] = True
        out_idx = np.flatnonzero(~done)
        for idx in out_idx:
            av, mv, qv, r1v, r2v = _nb_moments_ext_pure_scalar(
                float(mf[idx]), float(pf[idx]), float(cf[idx])
            )
            out_a[idx] = av
            out_m[idx] = mv
            out_q2[idx] = qv
            out_r1[idx] = r1v
            out_r2[idx] = r2v
        return (
            out_a.reshape(shape),
            out_m.reshape(shape),
            out_q2.reshape(shape),
            out_r1.reshape(shape),
            out_r2.reshape(shape),
        )

    # Exact pure-math scalar fallback
    mf = mu_b.ravel()
    pf = phi_b.ravel()
    cf = c_b.ravel()
    out_a = np.empty(n_tot, dtype=np.float64)
    out_m = np.empty(n_tot, dtype=np.float64)
    out_q2 = np.empty(n_tot, dtype=np.float64)
    out_r1 = np.empty(n_tot, dtype=np.float64)
    out_r2 = np.empty(n_tot, dtype=np.float64)
    for i in range(n_tot):
        av, mv, qv, r1v, r2v = _nb_moments_ext_pure_scalar(
            float(mf[i]), float(pf[i]), float(cf[i])
        )
        out_a[i] = av
        out_m[i] = mv
        out_q2[i] = qv
        out_r1[i] = r1v
        out_r2[i] = r2v
    return (
        out_a.reshape(shape),
        out_m.reshape(shape),
        out_q2.reshape(shape),
        out_r1.reshape(shape),
        out_r2.reshape(shape),
    )


# ---------------------------------------------------------------------------
# B-Spline Basis Helper (Pure NumPy Cox-de Boor Recursion)
# ---------------------------------------------------------------------------


def spline_basis(
    x: np.ndarray,
    df: int = 3,
    degree: int = 3,
    *,
    include_intercept: bool = False,
) -> np.ndarray:
    """Construct a B-spline basis matrix of shape `(N, df)` via exact Cox-de Boor recursion.

    Matches R's `splines::bs(x, df=df, degree=degree, intercept=include_intercept)` convention:
    clamped boundary knots at `[min(x), max(x)]` and interior knots placed at interior quantiles
    of `x` (deduplicated strictly inside `(min(x), max(x))` for discrete time/dose grids).
    With `include_intercept=False` (default), the first basis function is dropped so the
    resulting `(N, df)` matrix can be combined directly with an intercept column without
    collinearity: `X = np.column_stack([np.ones(N), spline_basis(t, df=3)])`.
    """
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    n = xv.size
    if n < 2:
        raise ValueError("spline_basis requires at least 2 observations.")
    if not np.all(np.isfinite(xv)):
        raise ValueError("spline_basis input x must be finite.")
    x_min = float(np.min(xv))
    x_max = float(np.max(xv))
    if not (x_max > x_min):
        raise ValueError("spline_basis input x must not be constant.")

    if isinstance(df, bool) or not isinstance(df, (int, np.integer)):
        raise TypeError("df must be an integer.")
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TypeError("degree must be an integer.")
    df_int = int(df)
    deg_in = int(degree)
    if df_int < 1:
        raise ValueError(f"df must be >= 1, got {df_int}.")
    if deg_in < 1:
        raise ValueError(f"degree must be >= 1, got {deg_in}.")

    if include_intercept:
        if df_int == 1:
            return np.ones((n, 1), dtype=np.float64)
        deg = min(deg_in, df_int - 1)
        n_int = df_int - deg - 1
    else:
        deg = min(deg_in, df_int)
        n_int = df_int - deg

    if n_int > 0:
        probs = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
        interior = np.quantile(xv, probs)
        # Ensure strictly interior unique knots even when x has discrete ties
        eps_k = 1e-12 * (x_max - x_min)
        valid_int = (
            (interior > x_min + eps_k)
            & (interior < x_max - eps_k)
        )
        if not np.all(valid_int) or np.unique(interior).size < n_int:
            uniq_x = np.unique(xv)
            if uniq_x.size >= n_int + 2:
                interior = np.quantile(uniq_x, probs)
            else:
                interior = np.linspace(x_min, x_max, n_int + 2)[1:-1]
            interior = np.clip(interior, x_min + eps_k, x_max - eps_k)
    else:
        interior = np.empty(0, dtype=np.float64)

    knots = np.concatenate(
        [
            np.full(deg + 1, x_min, dtype=np.float64),
            interior,
            np.full(deg + 1, x_max, dtype=np.float64),
        ]
    )
    n_basis = deg + 1 + n_int

    # Order 0 B-splines
    m0 = knots.size - 1
    B = np.zeros((n, m0), dtype=np.float64)
    for i in range(m0):
        B[:, i] = ((xv >= knots[i]) & (xv < knots[i + 1])).astype(np.float64)
    # Right-endpoint closure: x == x_max activates the last non-degenerate interval
    at_max = xv >= x_max
    if np.any(at_max):
        B[at_max, :] = 0.0
        B[at_max, n_basis - 1] = 1.0

    # Cox-de Boor recursion up to degree `deg`
    for k in range(1, deg + 1):
        mk = m0 - k
        B_next = np.zeros((n, mk), dtype=np.float64)
        for i in range(mk):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            if d1 > 0.0:
                B_next[:, i] += ((xv - knots[i]) / d1) * B[:, i]
            if d2 > 0.0:
                B_next[:, i] += ((knots[i + k + 1] - xv) / d2) * B[:, i + 1]
        B = B_next

    return B if include_intercept else B[:, 1:]


# ---------------------------------------------------------------------------
# Public API 0: Inverse-Wishart Matrix-EB-CR2 (`matrix_eb_cr2`)
# ---------------------------------------------------------------------------


def matrix_eb_cr2(
    V_cr2: np.ndarray,
    V_model: np.ndarray,
    eta: np.ndarray,
    *,
    mean_abundance: np.ndarray | None = None,
    cluster_scores: np.ndarray | None = None,
    score_gram: np.ndarray | None = None,
    score_gram_diag_norm: float | None = None,
    eb_mask: np.ndarray | None = None,
    n_clusters: int | None = None,
    nu_cap: float = 20.0,
    allow_downward: bool = False,
    max_cluster_leverage: float | np.ndarray | None = None,
) -> dict[str, object]:
    """Inverse-Wishart Matrix Empirical Bayes moderation for small-cluster CR2/HC2 covariances.

    Moderates per-gene ``q x q`` Bell-McCaffrey CR2 (or HC2) sandwich covariances
    ``V_cr2`` against working model covariances ``V_model`` under a conjugate
    Wishart / Inverse-Wishart hierarchy in strictly ``GL(q)``-invariant whitened
    coordinates ``S_tilde_g = V_model_g^{-1/2} V_cr2_g V_model_g^{-1/2}``.

    Key safeguards against small-``P`` false-positive inflation:
      1. Abundance-trended, Winsorized ``GL(q)``-invariant log-determinant moment
         matching for the prior scale ``omega_0(mu_g)`` and prior degrees of freedom
         ``nu_0`` (using empirical-CDF quantiles and variance for exact ``K``-fold
         gene-duplication invariance).
      2. Strictly ``K``-fold gene-duplication-invariant donor-eigenvalue effective
         module count ``g_eff_star`` and monotone saturation rank cap
         ``nu_max(P, g_eff_star)`` estimated from the ``GL(q)``-invariant average
         cluster-score Gram ``M_avg = (1/G_k) sum_g Z_g Z_g^T`` (either computed
         from ``cluster_scores`` or passed directly via ``score_gram`` and optional
         ``score_gram_diag_norm`` for ``O(P^2)`` streaming callers), preventing
         shared donor/batch factors from inflating prior degrees of freedom without
         suffering ``O(1/G_k)`` collapse at large ``G_k``.
      3. Strict Loewner upward-safe covariance floor (``V_post >= V_cr2`` when
         ``allow_downward=False``) paired with smooth marginal upper-``F`` tail and
         variance-ratio outlier attenuation ``nu_{0,g} -> 0`` whenever
         ``lambda_max(S_tilde_g / omega_0) > 1``, preventing downward shrinkage or
         spurious df lift on heteroskedastic or bimodal donor-flip outlier genes.
    """
    if isinstance(nu_cap, (bool, np.bool_)) or not math.isfinite(float(nu_cap)) or float(nu_cap) < 0.0:
        raise ValueError(f"nu_cap must be a finite non-negative float, got {nu_cap!r}.")
    if not isinstance(allow_downward, (bool, np.bool_)):
        raise TypeError(f"allow_downward must be a bool, got {type(allow_downward).__name__}.")
    max_cl_lev_f: float | None = None
    max_cl_lev_arr: np.ndarray | None = None
    if max_cluster_leverage is not None:
        if isinstance(max_cluster_leverage, (bool, np.bool_)):
            raise ValueError(
                f"max_cluster_leverage must be a finite float or 1-D array in [0, 1], got {max_cluster_leverage!r}."
            )
        lev_np = np.asarray(max_cluster_leverage, dtype=np.float64)
        if lev_np.ndim == 0:
            max_cl_lev_f = float(lev_np)
            if not (math.isfinite(max_cl_lev_f) and 0.0 <= max_cl_lev_f <= 1.0 + 1e-9):
                raise ValueError(
                    f"max_cluster_leverage must be a finite float in [0, 1], got {max_cluster_leverage!r}."
                )
            max_cl_lev_f = min(max(max_cl_lev_f, 0.0), 1.0)
        elif lev_np.ndim == 1:
            if not (np.all(np.isfinite(lev_np)) and np.all((lev_np >= 0.0) & (lev_np <= 1.0 + 1e-9))):
                raise ValueError("max_cluster_leverage array values must be finite and in [0, 1].")
            max_cl_lev_arr = np.clip(lev_np, 0.0, 1.0)
        else:
            raise ValueError(
                f"max_cluster_leverage must be a scalar or 1-D array, got shape {lev_np.shape}."
            )
    if cluster_scores is not None and score_gram is not None:
        raise ValueError("Pass at most one of cluster_scores or score_gram.")
    if score_gram_diag_norm is not None:
        if score_gram is None:
            raise ValueError("score_gram_diag_norm requires score_gram to be provided.")
        if (
            isinstance(score_gram_diag_norm, (bool, np.bool_))
            or not math.isfinite(float(score_gram_diag_norm))
            or float(score_gram_diag_norm) <= 0.0
        ):
            raise ValueError(
                f"score_gram_diag_norm must be a finite strictly positive float, got {score_gram_diag_norm!r}."
            )
    score_gram_in: np.ndarray | None = None
    if score_gram is not None:
        score_gram_in = np.asarray(score_gram, dtype=np.float64)
        if (
            score_gram_in.ndim != 2
            or score_gram_in.shape[0] != score_gram_in.shape[1]
            or score_gram_in.shape[0] < 2
            or not np.all(np.isfinite(score_gram_in))
        ):
            raise ValueError(
                f"score_gram must be a finite square 2-D (P, P) array with P >= 2, got shape {score_gram_in.shape}."
            )
    nu_cap_f = float(nu_cap)
    allow_down = bool(allow_downward)

    V_in = np.asarray(V_cr2, dtype=np.float64)
    Vm_in = np.asarray(V_model, dtype=np.float64)
    eta_in = np.asarray(eta, dtype=np.float64).reshape(-1)

    scalar_input = V_in.ndim == 1
    if scalar_input:
        if Vm_in.ndim != 1 or Vm_in.shape != V_in.shape:
            raise ValueError(f"V_model shape {Vm_in.shape} must match 1-D V_cr2 shape {V_in.shape}.")
        G = V_in.shape[0]
        q = 1
        Vc = V_in[:, None, None].copy()
        Vm = Vm_in[:, None, None].copy()
    elif V_in.ndim == 3 and V_in.shape[1] == V_in.shape[2] and V_in.shape[1] >= 1:
        if Vm_in.shape != V_in.shape:
            raise ValueError(f"V_model shape {Vm_in.shape} must match 3-D V_cr2 shape {V_in.shape}.")
        G, q, _ = V_in.shape
        Vc = 0.5 * V_in + 0.5 * np.swapaxes(V_in, 1, 2)
        Vm = 0.5 * Vm_in + 0.5 * np.swapaxes(Vm_in, 1, 2)
    else:
        raise ValueError(f"V_cr2 must have shape (G,) or (G, q, q), got {V_in.shape}.")

    if eta_in.shape != (G,):
        raise ValueError(f"eta must have shape ({G},), got {eta_in.shape}.")
    if max_cl_lev_arr is not None and max_cl_lev_arr.shape != (G,):
        raise ValueError(f"max_cluster_leverage must have shape ({G},), got {max_cl_lev_arr.shape}.")

    if eb_mask is not None:
        from ._identifiers import _validate_bool_mask
        eb_apply = _validate_bool_mask(eb_mask, "eb_mask", G)
    else:
        eb_apply = np.ones(G, dtype=bool)
    eb_apply = (
        eb_apply
        & np.isfinite(eta_in)
        & (eta_in >= float(q) - 1e-5)
        & np.all(np.isfinite(Vc), axis=(1, 2))
        & np.all(np.isfinite(Vm), axis=(1, 2))
    )

    V_final = Vc.copy()
    eta_post = eta_in.copy()
    nu0_gene = np.zeros(G, dtype=np.float64)
    omega_0 = np.ones(G, dtype=np.float64)

    n_apply = int(np.sum(eb_apply))
    if G == 0 or n_apply < 2 or nu_cap_f <= 0.0:
        return {
            "V_post": V_final[:, 0, 0] if scalar_input else V_final,
            "eta_post": eta_post,
            "df2_post": np.maximum(eta_post - float(q) + 1.0, 1.0),
            "nu0_gene": nu0_gene,
            "omega0": omega_0,
            "nu0_raw": 0.0,
            "nu_max": 0.0,
            "nu0_eff": 0.0,
            "g_eff": float(n_apply),
            "g_eff_star": float(n_apply),
            "pr_ratio": 1.0,
        }

    # Scale-equivariant global normalization so tiny/huge contrast scales never hit absolute floors
    Vc_safe = np.where(eb_apply[:, None, None], Vc, np.eye(q, dtype=np.float64)[None, :, :])
    Vm_safe = np.where(eb_apply[:, None, None], Vm, np.eye(q, dtype=np.float64)[None, :, :])
    diag_vm_pos = np.diagonal(Vm_safe[eb_apply], axis1=1, axis2=2)
    pos_d = diag_vm_pos[diag_vm_pos > 0.0]
    s_global = float(np.median(pos_d)) if pos_d.size > 0 else 1.0
    if not (math.isfinite(s_global) and s_global > 0.0):
        s_global = 1.0
    Vc_scaled = np.where(eb_apply[:, None, None], Vc_safe / s_global, np.eye(q, dtype=np.float64)[None, :, :])
    Vm_scaled = np.where(eb_apply[:, None, None], Vm_safe / s_global, np.eye(q, dtype=np.float64)[None, :, :])
    Vm_scaled[:, np.arange(q), np.arange(q)] = np.maximum(
        Vm_scaled[:, np.arange(q), np.arange(q)], 1e-18
    )

    # 1. Working design-ICC covariance Sigma_{0,g} = V_model_g + Sigma_cluster_0 (strictly GL(q)-equivariant)
    # Captures shared additive between-cluster/random-effect variance floor when cell/spot-level
    # V_model understates cluster-level CR2 variance (reduces to V_model when median excess <= 0).
    V0_safe = Vm_scaled.copy()
    idx_apply = np.flatnonzero(eb_apply)
    if idx_apply.size >= 2:
        _, _, eig_vm = _spd_inv_sqrt(Vm_scaled[idx_apply])
        ld_vm = np.sum(np.log(np.maximum(eig_vm, 1e-300)), axis=1)
        lo_d, hi_d = np.quantile(ld_vm, [0.10, 0.90], method="averaged_inverted_cdf")
        mid_m = (ld_vm >= lo_d) & (ld_vm <= hi_d)
        V_bar = np.mean(Vm_scaled[idx_apply[mid_m]] if np.any(mid_m) else Vm_scaled[idx_apply], axis=0)
        V_bar_sq, V_bar_ih, _ = _spd_inv_sqrt(V_bar[None, :, :])
        V_bar_sq_0, V_bar_ih_0 = V_bar_sq[0], V_bar_ih[0]
        E_wh = np.einsum("ab,gbc,cd->gad", V_bar_ih_0, Vc_scaled[idx_apply] - Vm_scaled[idx_apply], V_bar_ih_0)
        E_wh = 0.5 * E_wh + 0.5 * np.swapaxes(E_wh, 1, 2)
        if q == 1:
            t0 = np.array([[float(np.median(E_wh[:, 0, 0]))]], dtype=np.float64)
        else:
            # Strictly O(q)-equivariant Weiszfeld geometric median in Frobenius norm
            fnorm = np.sqrt(np.sum(E_wh * E_wh, axis=(1, 2)))
            in_q = fnorm <= float(np.quantile(fnorm, 0.75, method="averaged_inverted_cdf"))
            t0 = np.mean(E_wh[in_q] if np.any(in_q) else E_wh, axis=0)
            scale_e = max(float(np.median(fnorm)), 1e-12)
            eps_w2 = (1e-10 * scale_e) ** 2
            for _ in range(60):
                diff = E_wh - t0[None, :, :]
                dist = np.sqrt(np.sum(diff * diff, axis=(1, 2)) + eps_w2)
                w_m = 1.0 / dist
                t_next = np.sum(E_wh * w_m[:, None, None], axis=0) / float(np.sum(w_m))
                step = float(np.linalg.norm(t_next - t0, ord="fro"))
                t0 = t_next
                if step <= 1e-10 * max(scale_e, float(np.linalg.norm(t0, ord="fro"))):
                    break
        e_t, u_t = np.linalg.eigh(0.5 * (t0 + t0.T))
        e_t = np.maximum(e_t, 0.0)
        if np.any(e_t > 0.0):
            T0_pos = (u_t * e_t[None, :]) @ u_t.T
            Sig_cl = V_bar_sq_0 @ T0_pos @ V_bar_sq_0
            Sig_cl = 0.5 * (Sig_cl + Sig_cl.T)
            V0_safe[eb_apply] = Vm_scaled[eb_apply] + Sig_cl[None, :, :]

    # Exact GL(q)-invariant whitening: S_tilde_g = Sigma_{0,g}^{-1/2} V_cr2 Sigma_{0,g}^{-1/2}
    V0_sq, V0_ih, _ = _spd_inv_sqrt(V0_safe)
    S_tilde = np.matmul(np.matmul(V0_ih, Vc_scaled), V0_ih)
    S_tilde = 0.5 * S_tilde + 0.5 * np.swapaxes(S_tilde, 1, 2)
    lam_s, U_s = np.linalg.eigh(S_tilde)
    lam_s = np.maximum(lam_s, 1e-18)

    tr_ratio = np.mean(lam_s, axis=1)
    eb_fit = eb_apply & (eta_in >= float(q) - 1e-5)
    clean = eb_fit & (tr_ratio > 1e-4) & (tr_ratio < 1e6)
    if int(np.sum(clean)) >= 2 and float(np.mean(clean[eb_fit])) >= 0.5:
        eb_fit = clean
    n_fit = int(np.sum(eb_fit))
    if n_fit < 2:
        return {
            "V_post": V_final[:, 0, 0] if scalar_input else V_final,
            "eta_post": eta_post,
            "df2_post": np.maximum(eta_post - float(q) + 1.0, 1.0),
            "nu0_gene": nu0_gene,
            "omega0": omega_0,
            "nu0_raw": 0.0,
            "nu_max": 0.0,
            "nu0_eff": 0.0,
            "g_eff": float(n_fit),
            "g_eff_star": float(n_fit),
            "pr_ratio": 1.0,
        }

    # 2. GL(q)-invariant Winsorized log-determinant Inverse-Wishart moment matching
    eta_safe = np.where(eb_apply, np.maximum(eta_in, float(q) + 1e-3), float(q) + 1.0)
    log_det = np.sum(np.log(lam_s), axis=1)
    psi_sum = np.zeros(G, dtype=np.float64)
    trig_sum = np.zeros(G, dtype=np.float64)
    for j in range(1, q + 1):
        arg = np.maximum(0.5 * (eta_safe + 1.0 - float(j)), 0.25)
        psi_sum += np.asarray(_digamma_np(arg), dtype=np.float64)
        trig_sum += np.asarray(_trigamma_np(arg), dtype=np.float64)
    z_g = (log_det - psi_sum + float(q) * np.log(0.5 * eta_safe)) / float(q)
    v_samp_g = trig_sum / float(q * q)

    if mean_abundance is not None:
        ma = np.asarray(mean_abundance, dtype=np.float64).reshape(-1)
        if ma.shape != (G,):
            raise ValueError(f"mean_abundance must have shape ({G},), got {ma.shape}.")
        ma_ok = np.isfinite(ma)
        if bool(np.all(ma_ok[eb_fit])):
            lm = np.log1p(np.maximum(np.where(ma_ok, ma, 0.0), 0.0))
            n_uniq_ab = int(np.unique(lm[eb_fit]).size)
            n_bins = min(10, max(1, n_uniq_ab // 50))
            if n_bins > 1:
                edges = np.quantile(lm[eb_fit], np.arange(1, n_bins) / n_bins, method="averaged_inverted_cdf")
                strata = np.searchsorted(edges, lm)
            else:
                strata = np.zeros(G, dtype=np.int64)
        else:
            n_bins = 1
            strata = np.zeros(G, dtype=np.int64)
    else:
        n_bins = 1
        strata = np.zeros(G, dtype=np.int64)

    def _winsor_stats(vals: np.ndarray, lo_q: float, hi_q: float, norm_var_factor: float) -> tuple[float, float]:
        if vals.size < 2:
            return float(np.mean(vals)) if vals.size else 0.0, 0.0
        ql, qh = np.quantile(vals, [lo_q, hi_q], method="averaged_inverted_cdf")
        w = np.clip(vals, ql, qh)
        return float(np.mean(w)), float(np.var(w, ddof=0)) / norm_var_factor

    z_global_mean, _ = _winsor_stats(z_g[eb_fit], 0.05, 0.95, 0.7797)
    z_bar_bin = np.full(n_bins, z_global_mean, dtype=np.float64)
    for b in range(n_bins):
        mb = eb_fit & (strata == b)
        if np.any(mb):
            z_bar_bin[b] = _winsor_stats(z_g[mb], 0.05, 0.95, 0.7797)[0]
    z_trend = z_bar_bin[strata]
    z_resid = z_g[eb_fit] - z_trend[eb_fit]

    # Winsorized [2.5%, 97.5%] variance corrected by exact N(0,1) Winsorized variance 0.9129724773
    _, var_z_win = _winsor_stats(z_resid, 0.025, 0.975, 0.9129724773)
    exp_var = float(np.mean(v_samp_g[eb_fit]))
    excess_var = var_z_win - exp_var

    def _prior_var_iw(nu_val: float) -> float:
        s_val = 0.0
        for m in range(q):
            s_val += float(_trigamma_np(0.5 * (nu_val + float(m))))
        return s_val / float(q * q)

    if excess_var <= 2e-6:
        nu0_raw = 1e6
    else:
        nu_lo, nu_hi = 1e-2, 1e6
        if _prior_var_iw(nu_lo) <= excess_var:
            nu0_raw = nu_lo
        elif _prior_var_iw(nu_hi) >= excess_var:
            nu0_raw = nu_hi
        else:
            lo_l, hi_l = math.log(nu_lo), math.log(nu_hi)
            for _ in range(48):
                mid_l = 0.5 * (lo_l + hi_l)
                if _prior_var_iw(math.exp(mid_l)) > excess_var:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
            nu0_raw = math.exp(0.5 * (lo_l + hi_l))

    iw_bias = 0.0
    if nu0_raw < 1e5:
        for m in range(q):
            iw_bias += float(_digamma_np(0.5 * (nu0_raw + float(m))))
        iw_bias = iw_bias / float(q) - math.log(0.5 * nu0_raw)
    omega_0 = np.clip(np.exp(np.clip(z_trend + iw_bias, -14.0, 14.0)), 1e-4, 1e6)

    # 3. Strictly K-fold duplication-invariant & GL(q)-invariant Donor-Eigenvalue Effective-Rank Cap
    med_eta = float(np.median(eta_safe[eb_fit]))
    g_eff_star = float(n_fit)
    pr_ratio = 1.0

    def _apply_gram_spectrum(
        eigs_raw: np.ndarray,
        P_dim: int,
        diag_norm_raw: float | None,
        validate_diag: bool = False,
    ) -> tuple[float, float]:
        eigs_pos = np.maximum(eigs_raw, 0.0)
        tr_m = float(np.sum(eigs_pos))
        if not (math.isfinite(tr_m) and tr_m > 0.0):
            return 1.0, 0.0
        tr_m2 = float(np.sum(eigs_pos * eigs_pos))
        tr_m2_unit = tr_m2 / (tr_m * tr_m)
        d_cl = max(min(med_eta, float(P_dim - 1)), 1.0)
        pr = 1.0 / max(tr_m2_unit, 1e-30)
        pr_r = min(pr / d_cl, 1.0)
        if diag_norm_raw is not None:
            if validate_diag:
                tr_sq = tr_m * tr_m
                lb_diag = max(tr_m2, tr_sq / float(q))
                tol_d = 1e-6 * max(tr_sq, 1e-300)
                if diag_norm_raw < lb_diag - tol_d or diag_norm_raw > tr_sq + tol_d:
                    raise ValueError(
                        "score_gram_diag_norm must satisfy "
                        "max(tr(score_gram^2), tr(score_gram)^2 / q) <= score_gram_diag_norm <= tr(score_gram)^2 "
                        "(exact equality tr(score_gram)^2 when q == 1)."
                    )
            bar_d2_unit = min(max(diag_norm_raw / (tr_m * tr_m), max(tr_m2_unit, 1.0 / float(q))), 1.0)
        elif q == 1:
            bar_d2_unit = 1.0
        else:
            bar_d2_unit = max(1.0 / float(q), tr_m2_unit)
        if P_dim <= 2 or d_cl <= 1.0 + 1e-9 or bar_d2_unit <= (1.0 / d_cl) + 1e-12:
            g_star = 1.0
        else:
            b_exc = (tr_m2_unit - 1.0 / d_cl) / (bar_d2_unit - 1.0 / d_cl)
            g_star = 1.0 / max(b_exc, 1.0 / (d_cl * (d_cl + 2.0)))
        return g_star, pr_r

    if score_gram_in is not None:
        P_sc = int(score_gram_in.shape[0])
        M_sym = 0.5 * (score_gram_in + score_gram_in.T)
        s_gram = float(np.max(np.abs(M_sym)))
        if not (math.isfinite(s_gram) and s_gram > 0.0):
            g_eff_star, pr_ratio = 1.0, 0.0
        else:
            M_unit = M_sym / s_gram
            raw_eigs = np.linalg.eigvalsh(M_unit)
            max_eig = float(np.max(raw_eigs)) if raw_eigs.size else 0.0
            if raw_eigs.size and float(np.min(raw_eigs)) < -1e-6 * max(max_eig, 1e-30):
                raise ValueError("score_gram must be positive semidefinite.")
            diag_scaled = (
                (float(score_gram_diag_norm) / (s_gram * s_gram))
                if score_gram_diag_norm is not None
                else None
            )
            g_eff_star, pr_ratio = _apply_gram_spectrum(
                raw_eigs,
                P_sc,
                diag_scaled,
                validate_diag=True,
            )
    elif cluster_scores is not None:
        Z_in = np.asarray(cluster_scores, dtype=np.float64)
        if Z_in.ndim == 2 and q == 1 and Z_in.shape[0] == G:
            Z_3d = Z_in[:, :, None]
        elif Z_in.ndim == 3 and Z_in.shape[0] == G and Z_in.shape[2] == q:
            Z_3d = Z_in
        else:
            raise ValueError(
                f"cluster_scores must have shape ({G}, P) (when q=1) or ({G}, P, {q}), got {Z_in.shape}."
            )
        P_sc = int(Z_3d.shape[1])
        if P_sc < 2:
            g_eff_star = 1.0
            pr_ratio = 0.0
        else:
            # Whiten scores by Sigma_{0,g}^{-1/2} so cluster Gram K_g = Z_w_g Z_w_g^T is strictly GL(q)-invariant!
            Z_sub = Z_3d[eb_fit]  # (n_fit, P_sc, q)
            Z_wh = np.einsum("gqr,gpr->gpq", V0_ih[eb_fit], Z_sub)
            Z_wh = Z_wh - np.mean(Z_wh, axis=1, keepdims=True)
            frob2 = np.sum(Z_wh * Z_wh, axis=(1, 2))
            fin_f2 = frob2[np.isfinite(frob2)]
            max_f2 = float(np.max(fin_f2)) if fin_f2.size > 0 else 0.0
            ok_z = np.isfinite(frob2) & (frob2 > 0.0) & (frob2 > 1e-24 * max_f2)
            Gk = int(np.sum(ok_z))
            if Gk == 0:
                g_eff_star = 1.0
                pr_ratio = 0.0
            else:
                Zu = Z_wh[ok_z] / np.sqrt(frob2[ok_z])[:, None, None]  # ||Zu_g||_F == 1
                # M_avg = (1/Gk) sum_g Zu_g Zu_g^T (P_sc x P_sc), trace(M_avg) == 1 (strictly duplication-invariant!)
                Zu_mat = np.transpose(Zu, (0, 2, 1)).reshape(Gk * q, P_sc)
                if P_sc <= Gk * q:
                    M_avg = (Zu_mat.T @ Zu_mat) / float(Gk)
                    M_avg = 0.5 * M_avg + 0.5 * M_avg.T
                    raw_eigs = np.linalg.eigvalsh(M_avg)
                else:
                    K_avg = (Zu_mat @ Zu_mat.T) / float(Gk)
                    K_avg = 0.5 * K_avg + 0.5 * K_avg.T
                    raw_eigs = np.linalg.eigvalsh(K_avg)
                if q == 1:
                    bar_d2 = 1.0
                else:
                    G_qq = np.einsum("gpq,gpr->gqr", Zu, Zu)
                    bar_d2 = float(np.mean(np.sum(G_qq * G_qq, axis=(1, 2))))
                g_eff_star, pr_ratio = _apply_gram_spectrum(raw_eigs, P_sc, bar_d2, validate_diag=False)

    p_cap = nu_cap_f
    if n_clusters is not None and int(n_clusters) < 10:
        p_cap = min(p_cap, max(12.0, 3.0 * float(n_clusters)))
    nu_rank_cap = min(
        max(g_eff_star - 1.0, 0.0) * med_eta / (4.0 + med_eta),
        p_cap * max(0.0, g_eff_star - 2.0) / (g_eff_star + p_cap),
    ) * (pr_ratio * pr_ratio)
    # Guard against inflating df_post over a dominant/high-leverage cluster df_bm.
    # Balanced P >= 4 clusters have max_cluster_leverage <= 0.50 (attenuation == 1.0);
    # dominant mega-clusters with leverage >= 0.75 suppress prior df lift to 0.0 (per-gene when array).
    if max_cl_lev_f is not None and max_cl_lev_f > 0.55:
        lev_att = max(0.0, min(1.0, (0.75 - max_cl_lev_f) / 0.20)) ** 2
        nu_rank_cap *= lev_att
    nu_max = max(0.0, min(p_cap, nu_rank_cap))
    nu0_eff = min(nu0_raw, nu_max)

    # 4. Per-gene Loewner upward-safe posterior + smooth upper-F tail outlier attenuation
    if nu0_eff > 1e-6:
        w_eig = lam_s / omega_0[:, None]
        w_max = np.max(w_eig, axis=1)
        df1_m = np.maximum(eta_safe - float(q) + 1.0, 1.0)
        p_upper = np.asarray(f_sf(w_max, df1_m, nu0_eff), dtype=np.float64)
        p_upper = np.where(np.isfinite(p_upper), p_upper, 0.0)

        att_tail = np.clip(p_upper / 0.15, 0.0, 1.0) ** 2
        if max_cl_lev_arr is not None:
            lev_att_g = np.where(
                max_cl_lev_arr > 0.55,
                np.clip((0.75 - max_cl_lev_arr) / 0.20, 0.0, 1.0) ** 2,
                1.0,
            )
            att_tail = att_tail * lev_att_g
        nu0_g = np.where(eb_apply, nu0_eff * att_tail, 0.0)

        lam_post = (eta_safe[:, None] * lam_s + nu0_g[:, None] * omega_0[:, None]) / (
            eta_safe[:, None] + nu0_g[:, None]
        )

        T_eb = np.matmul(V0_sq, U_s)
        if allow_down:
            V_eb = np.matmul(T_eb * lam_post[:, None, :], np.swapaxes(T_eb, 1, 2)) * s_global
        else:
            # Additive PSD update guarantees V_post - V_cr2 >= 0 to machine precision even when ill-conditioned
            delta_lam = np.maximum(lam_post - lam_s, 0.0)
            V_delta = np.matmul(T_eb * delta_lam[:, None, :], np.swapaxes(T_eb, 1, 2)) * s_global
            V_eb = Vc + V_delta
        V_eb = 0.5 * V_eb + 0.5 * np.swapaxes(V_eb, 1, 2)
        V_final[eb_apply] = V_eb[eb_apply]
        eta_post[eb_apply] = eta_in[eb_apply] + nu0_g[eb_apply]
        nu0_gene = nu0_g

    return {
        "V_post": V_final[:, 0, 0] if scalar_input else V_final,
        "eta_post": eta_post,
        "df2_post": np.maximum(eta_post - float(q) + 1.0, 1.0),
        "nu0_gene": nu0_gene,
        "omega0": omega_0,
        "nu0_raw": float(nu0_raw),
        "nu_max": float(nu_max),
        "nu0_eff": float(nu0_eff),
        "g_eff": float(g_eff_star),
        "g_eff_star": float(g_eff_star),
        "pr_ratio": float(pr_ratio),
    }


# ---------------------------------------------------------------------------
# Internal Linear-Algebra & CR2/HTZ Helpers
# ---------------------------------------------------------------------------


def _spd_inv_sqrt(M: np.ndarray, floor_rel: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched symmetric eigendecomposition returning (M_sqrt, M_inv_sqrt, eigvals) for (..., q, q)."""
    Msym = 0.5 * (M + np.swapaxes(M, -1, -2))
    eig, U = np.linalg.eigh(Msym)
    dmax = np.maximum(np.max(eig, axis=-1, keepdims=True), 1e-300)
    eig_safe = np.maximum(eig, floor_rel * dmax)
    sq = np.sqrt(eig_safe)
    inv_sq = 1.0 / sq
    U_t = np.swapaxes(U, -1, -2)
    M_sqrt = np.matmul(U * sq[..., None, :], U_t)
    M_inv_sqrt = np.matmul(U * inv_sq[..., None, :], U_t)
    return M_sqrt, M_inv_sqrt, eig


def _weighted_gram_batch(
    w: np.ndarray,
    X: np.ndarray,
    *,
    X_c: np.ndarray | None = None,
    Xt_c: np.ndarray | None = None,
) -> np.ndarray:
    """Compute `(G, F, F)` batch Gram matrices `X^T diag(w[g]) X` via one contiguous BLAS DGEMM."""
    G_w, N_w = w.shape
    F_w = X.shape[1]
    if G_w == 0 or N_w == 0 or F_w == 0:
        return np.zeros((G_w, F_w, F_w), dtype=np.float64)
    xc = np.ascontiguousarray(X, dtype=np.float64) if X_c is None else X_c
    xtc = np.ascontiguousarray(xc.T) if Xt_c is None else Xt_c
    return ((xtc[None, :, :] * w[:, None, :]).reshape(G_w * F_w, N_w) @ xc).reshape(G_w, F_w, F_w)


def _hat_score_gradient(X, bw, bx, h, group, r2_inlier, group_weights=None):
    """Derivative of the group's mean clipped squared residual via h w.r.t. log weights."""
    adj = np.where(h[:, group] < 0.75, r2_inlier / np.maximum(1.0 - h[:, group], 0.25), 0.0)
    if group_weights is None:
        adj /= len(group)
    else:
        adj *= group_weights[None, :]
    bx_g = bx[:, group]  # (G, nk, F)
    w_bx = (adj * bw[:, group])[:, :, None] * bx_g  # (G, nk, F)
    influence = np.matmul(np.swapaxes(w_bx, 1, 2), bx_g)  # (G, F, F)
    tmp = np.matmul(influence, X.T)  # (G, F, N)
    gradient = -bw * np.sum(tmp * X.T[None, :, :], axis=1)
    gradient[:, group] += adj * h[:, group]
    return gradient


def _log_eb_jacobian(moderated: np.ndarray, raw: np.ndarray, w_prior: float) -> np.ndarray:
    interior = (raw > 1e-4) & (raw < 20.0)
    return np.divide(
        (1.0 - w_prior) * moderated,
        raw,
        out=np.zeros_like(moderated),
        where=interior,
    )


def _recover_phi_raw_group(
    Y: np.ndarray,
    phi_group: np.ndarray,
    mu: np.ndarray,
    stud_f_all: np.ndarray,
    grp_inv: np.ndarray,
    valid_gene: np.ndarray,
    obs_weights: np.ndarray | None = None,
    global_med_phi: np.ndarray | None = None,
) -> np.ndarray:
    """Solve unmoderated studentized dispersion phi_raw_group directly from (Y, mu, stud_f_all) (zero SciPy)."""
    G, K = phi_group.shape
    phi_raw = phi_group.copy()
    if not np.any(valid_gene):
        return phi_raw

    vg_idx = np.flatnonzero(valid_gene)
    obs_w_arr = None if obs_weights is None else np.asarray(obs_weights, dtype=np.float64).reshape(-1)
    for k in range(K):
        idx = np.where(grp_inv == k)[0]
        nk = len(idx)
        if nk == 0:
            continue
        if _PRIOR_DF <= 0.0:
            continue
        if obs_w_arr is None:
            wk_norm = None
            n_eff_k = float(nk)
        else:
            wk_raw = np.maximum(obs_w_arr[idx], 0.0)
            wk_sum = float(np.sum(wk_raw))
            if wk_sum > 0.0:
                wk_norm = wk_raw / wk_sum
                wk_sq = float(np.sum(wk_norm * wk_norm))
                n_eff_k = (1.0 / wk_sq) if wk_sq > 0.0 else float(nk)
            else:
                wk_norm = None
                n_eff_k = float(nk)
        # When n_eff_k >= 100, small-n EB moderation did not run (w_prior == 0.0), so phi_group IS phi_raw.
        if n_eff_k >= 100.0:
            continue

        yk = np.maximum(Y[vg_idx][:, idx], 0.0)
        muk = np.maximum(mu[vg_idx][:, idx], 1e-6)
        sfk = stud_f_all[vg_idx][:, idx]
        ck = _disp_c_eff(muk, _C_DISP)

        def _eval_u(sub_mask: np.ndarray, phi_vals: np.ndarray) -> np.ndarray:
            ys = yk[sub_mask]
            ms = muk[sub_mask]
            sfs = sfk[sub_mask]
            cs = ck[sub_mask]
            sd = np.sqrt(ms + phi_vals[:, None] * ms * ms)
            r_sq = np.clip(sfs * (ys - ms) / sd, -cs, cs) ** 2
            eq2 = _nb_moments_ext_zero_scipy(ms, phi_vals[:, None], cs, need_r12=False)[2]
            if wk_norm is None:
                return np.mean(r_sq, axis=1) - np.mean(eq2, axis=1)
            return np.sum(wk_norm[None, :] * (r_sq - eq2), axis=1)

        if wk_norm is not None:
            # Deterministic left-to-right 12-point log-grid scan + golden-section tangency search
            # matching huber_nb._estimate_group_dispersions_with_raw exactly.
            grid_pts = np.array(
                [1e-4, 5e-4, 3e-3, 1.5e-2, 6e-2, 0.2, 0.6, 1.5, 3.5, 7.0, 12.0, 20.0],
                dtype=np.float64,
            )
            gr_c = 0.6180339887498949
            sol = np.full(vg_idx.size, 0.1, dtype=np.float64)

            def _solve_w_bracket(
                b_idx_in: np.ndarray,
                lo_in: np.ndarray,
                ul_in: np.ndarray,
                hi_in: np.ndarray,
                uh_in: np.ndarray,
            ) -> np.ndarray:
                lo_l = lo_in.copy()
                ul = ul_in.copy()
                hi_l = hi_in.copy()
                uh = uh_in.copy()
                ul_s = ul.copy()
                uh_s = uh.copy()
                last_s = np.zeros(b_idx_in.size, dtype=np.int8)
                u_tol_w = 1e-12 * np.maximum(np.maximum(np.abs(ul), np.abs(uh)), 1e-30)
                done_b = np.zeros(b_idx_in.size, dtype=bool)
                for it in range(50):
                    todo = (~done_b) & ((hi_l - lo_l) >= 1e-11)
                    if not np.any(todo):
                        break
                    ti = np.flatnonzero(todo)
                    ll_t, lh_t = lo_l[ti], hi_l[ti]
                    ul_t, uh_t = ul_s[ti], uh_s[ti]
                    l_mid = 0.5 * (ll_t + lh_t)
                    if it % 5 != 4:
                        du = ul_t - uh_t
                        ok_s = du > 0.0
                        frac = np.where(ok_s, ul_t / np.where(ok_s, du, 1.0), 0.5)
                        use_s = ok_s & (frac > 0.05) & (frac < 0.95)
                        l_mid = np.where(use_s, ll_t + (lh_t - ll_t) * frac, l_mid)
                    u_mid = _eval_u(b_idx_in[ti], np.exp(l_mid))
                    pos = u_mid > 0.0
                    lo_l[ti] = np.where(pos, l_mid, ll_t)
                    ul[ti] = np.where(pos, u_mid, ul[ti])
                    hi_l[ti] = np.where(~pos, l_mid, lh_t)
                    uh[ti] = np.where(~pos, u_mid, uh[ti])
                    ps = last_s[ti]
                    ul_s[ti] = np.where(pos, u_mid, np.where(ps == -1, 0.5 * ul_t, ul_t))
                    uh_s[ti] = np.where(~pos, u_mid, np.where(ps == 1, 0.5 * uh_t, uh_t))
                    last_s[ti] = np.where(pos, 1, -1)
                    hit_b = np.abs(u_mid) <= u_tol_w[ti]
                    lo_l[ti[hit_b]] = l_mid[hit_b]
                    hi_l[ti[hit_b]] = l_mid[hit_b]
                    done_b[ti[hit_b]] = True
                l_est = 0.5 * (lo_l + hi_l)
                br_ok = (~done_b) & (ul > 0.0) & (uh <= 0.0) & (ul > uh)
                if np.any(br_ok):
                    frac_f = np.clip(ul[br_ok] / (ul[br_ok] - uh[br_ok]), 0.0, 1.0)
                    l_est[br_ok] = lo_l[br_ok] + (hi_l[br_ok] - lo_l[br_ok]) * frac_f
                return np.clip(np.exp(l_est), 1e-4, 20.0)

            rem = np.arange(vg_idx.size, dtype=np.int64)
            u_prev = _eval_u(rem, np.full(rem.size, grid_pts[0], dtype=np.float64))
            hit0 = u_prev <= 0.0
            sol[rem[hit0]] = 1e-4
            rem = rem[~hit0]
            u_prev = u_prev[~hit0]
            min_u = u_prev.copy()
            min_idx = np.zeros(rem.size, dtype=np.int64)
            br_idx_list: list[np.ndarray] = []
            br_ll_list: list[np.ndarray] = []
            br_ul_list: list[np.ndarray] = []
            br_lh_list: list[np.ndarray] = []
            br_uh_list: list[np.ndarray] = []
            for j_g in range(1, grid_pts.size):
                if rem.size == 0:
                    break
                u_cur = _eval_u(rem, np.full(rem.size, grid_pts[j_g], dtype=np.float64))
                cross = u_cur <= 0.0
                if np.any(cross):
                    br_idx_list.append(rem[cross])
                    br_ll_list.append(np.full(int(np.sum(cross)), math.log(grid_pts[j_g - 1]), dtype=np.float64))
                    br_ul_list.append(u_prev[cross])
                    br_lh_list.append(np.full(int(np.sum(cross)), math.log(grid_pts[j_g]), dtype=np.float64))
                    br_uh_list.append(u_cur[cross])
                still = ~cross
                rem = rem[still]
                u_cur = u_cur[still]
                min_u = min_u[still]
                min_idx = min_idx[still]
                if rem.size == 0:
                    break
                better = u_cur < min_u
                min_u = np.where(better, u_cur, min_u)
                min_idx = np.where(better, j_g, min_idx)
                if j_g == grid_pts.size - 1:
                    turned = (~better) & (u_cur > min_u + 1e-4)
                    if np.any(turned):
                        for ti_g in np.flatnonzero(turned):
                            gi_loc = int(rem[ti_g])
                            g_arr = np.array([gi_loc], dtype=np.int64)
                            a_l = math.log(grid_pts[max(int(min_idx[ti_g]) - 1, 0)])
                            b_l = math.log(grid_pts[min(int(min_idx[ti_g]) + 1, j_g)])
                            ua = float(_eval_u(g_arr, np.array([math.exp(a_l)]))[0])
                            c_pt = b_l - gr_c * (b_l - a_l)
                            d_pt = a_l + gr_c * (b_l - a_l)
                            fc = float(_eval_u(g_arr, np.array([math.exp(c_pt)]))[0])
                            fd = float(_eval_u(g_arr, np.array([math.exp(d_pt)]))[0])
                            hit_gs = False
                            for _ in range(14):
                                if fc <= 0.0:
                                    sol[gi_loc] = float(
                                        _solve_w_bracket(
                                            g_arr, np.array([a_l]), np.array([ua]), np.array([c_pt]), np.array([fc])
                                        )[0]
                                    )
                                    hit_gs = True
                                    break
                                if fd <= 0.0:
                                    sol[gi_loc] = float(
                                        _solve_w_bracket(
                                            g_arr, np.array([a_l]), np.array([ua]), np.array([d_pt]), np.array([fd])
                                        )[0]
                                    )
                                    hit_gs = True
                                    break
                                if fc < fd:
                                    b_l, d_pt, fd = d_pt, c_pt, fc
                                    c_pt = b_l - gr_c * (b_l - a_l)
                                    fc = float(_eval_u(g_arr, np.array([math.exp(c_pt)]))[0])
                                else:
                                    a_l, ua, c_pt, fc = c_pt, fc, d_pt, fd
                                    d_pt = a_l + gr_c * (b_l - a_l)
                                    fd = float(_eval_u(g_arr, np.array([math.exp(d_pt)]))[0])
                            if not hit_gs:
                                sol[gi_loc] = float(np.clip(math.exp(0.5 * (a_l + b_l)), 1e-4, 20.0))
                        rem = rem[~turned]
                        u_cur = u_cur[~turned]
                u_prev = u_cur
            if rem.size > 0:
                sol[rem] = 20.0
            if br_idx_list:
                b_idx = np.concatenate(br_idx_list)
                sol[b_idx] = _solve_w_bracket(
                    b_idx,
                    np.concatenate(br_ll_list),
                    np.concatenate(br_ul_list),
                    np.concatenate(br_lh_list),
                    np.concatenate(br_uh_list),
                )
            phi_raw[vg_idx, k] = sol
            continue

        all_v = np.ones(vg_idx.size, dtype=bool)
        u_lo = _eval_u(all_v, np.full(vg_idx.size, 1e-4, dtype=np.float64))
        u_hi = _eval_u(all_v, np.full(vg_idx.size, 20.0, dtype=np.float64))

        sol = np.full(vg_idx.size, 0.1, dtype=np.float64)
        at_lo = u_lo <= 0.0
        at_hi = (~at_lo) & (u_hi >= 0.0)
        sol[at_lo] = 1e-4
        sol[at_hi] = 20.0

        inter = (~at_lo) & (~at_hi)
        if np.any(inter):
            lo_l = np.full(int(np.sum(inter)), math.log(1e-4), dtype=np.float64)
            hi_l = np.full(int(np.sum(inter)), math.log(20.0), dtype=np.float64)
            ul = u_lo[inter].copy()
            uh = u_hi[inter].copy()
            # Warm-start first probe from log-EB inverse of converged phi_group
            w_prior = (
                (_PRIOR_DF / (_PRIOR_DF + max(n_eff_k - 1.0, 1.0)))
                if (n_eff_k < 100.0 and _PRIOR_DF > 0.0)
                else 0.0
            )
            pk_v = np.maximum(phi_group[vg_idx, k], 1e-4)
            if w_prior > 0.0 and w_prior < 1.0 - 1e-12:
                med_p = (
                    float(global_med_phi[k])
                    if global_med_phi is not None
                    else float(np.median(pk_v))
                )
                log_guess = (np.log(pk_v[inter]) - w_prior * math.log(max(med_p, 1e-4))) / (1.0 - w_prior)
            else:
                log_guess = np.log(pk_v[inter])
            l_mid = np.clip(log_guess, math.log(1e-4) + 1e-4, math.log(20.0) - 1e-4)

            inter_idx = np.flatnonzero(inter)
            active = np.ones(inter_idx.size, dtype=bool)
            for it in range(14):
                act_loc = np.flatnonzero(active)
                if act_loc.size == 0:
                    break
                u_mid = _eval_u(inter_idx[act_loc], np.exp(l_mid[act_loc]))
                pos = u_mid > 0.0
                lo_l[act_loc] = np.where(pos, l_mid[act_loc], lo_l[act_loc])
                ul[act_loc] = np.where(pos, u_mid, ul[act_loc])
                hi_l[act_loc] = np.where(~pos, l_mid[act_loc], hi_l[act_loc])
                uh[act_loc] = np.where(~pos, u_mid, uh[act_loc])
                still = (hi_l[act_loc] - lo_l[act_loc]) >= 1e-10
                active[act_loc] = still
                if not np.any(still):
                    break
                next_loc = act_loc[still]
                mid_bis = 0.5 * (lo_l[next_loc] + hi_l[next_loc])
                if it % 3 != 2:
                    du = ul[next_loc] - uh[next_loc]
                    ok_sec = du > 1e-12
                    frac = np.where(ok_sec, ul[next_loc] / np.where(ok_sec, du, 1.0), 0.5)
                    use_sec = ok_sec & (frac > 0.1) & (frac < 0.9)
                    l_mid[next_loc] = np.where(
                        use_sec, lo_l[next_loc] + (hi_l[next_loc] - lo_l[next_loc]) * frac, mid_bis
                    )
                else:
                    l_mid[next_loc] = mid_bis
            sol[inter] = np.clip(np.exp(0.5 * (lo_l + hi_l)), 1e-4, 20.0)

        phi_raw[vg_idx, k] = sol
    return phi_raw


def _transform_design_and_contrasts(
    X: np.ndarray,
    C_orig: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the exact design reparameterization of `fit_huber_nb_glm` to X and multi-row C.

    Returns:
      X_work: (N, F) orthonormalized predictor basis Q
      C_work: (q_orig, F) dual contrasts in Q-coordinates
      row_estimable: (q_orig,) bool indicating whether each row lies in row(X)
      beta_to_work: helper mapping original beta -> beta_work so C_work @ beta_work == C_orig @ beta
    """
    N, F = X.shape
    q_orig = C_orig.shape[0]
    C_cur = C_orig.astype(np.float64, copy=True)

    # Apply explicit_intercept identically across all rows of C
    X_cur, c0_tmp, implicit = explicit_intercept(X, C_cur[0].copy() if q_orig > 0 else np.zeros(F))
    if implicit is not None:
        k_imp, u_imp = implicit
        C_cur[:, k_imp] = C_cur @ u_imp

    const = np.flatnonzero((np.ptp(X_cur, axis=0) == 0) & (X_cur[0] != 0))
    shift_ratio = np.zeros(F, dtype=np.float64)
    intercept_idx = -1
    if const.size:
        intercept_idx = int(const[0])
        shift = np.where(np.ptp(X_cur, axis=0) > 0, np.min(X_cur, axis=0), 0.0)
        shift_ratio = shift / X_cur[0, intercept_idx]
        X_cur = X_cur - shift
        C_cur = C_cur - C_cur[:, intercept_idx : intercept_idx + 1] * shift_ratio[None, :]

    col_scale = np.max(np.abs(X_cur), axis=0)
    col_scale[col_scale == 0.0] = 1.0
    X_cur = X_cur / col_scale
    C_cur = C_cur / col_scale[None, :]

    Q, transform = predictor_basis(X_cur)
    row_estimable = np.ones(q_orig, dtype=bool)
    if not np.all(np.any(Q, axis=0)):
        _, sv, vt = np.linalg.svd(X_cur, full_matrices=N < F)
        rank = int(np.count_nonzero(sv > sv.max(initial=0.0) * np.finfo(float).eps * max(N, F)))
        null_vectors = vt[rank:].T
        row_max = np.max(np.abs(C_cur), axis=1)
        row_scale = np.where(row_max > 0.0, row_max, 1.0)
        C_scaled_rows = C_cur / row_scale[:, None]
        c_norms = np.linalg.norm(C_scaled_rows, axis=1)
        null_norms = np.linalg.norm(C_scaled_rows @ null_vectors, axis=1)
        row_estimable = np.where(row_max > 0.0, null_norms <= 1e-8 * np.maximum(c_norms, 1e-30), True)

    C_work = C_cur @ transform
    return Q, C_work, row_estimable, transform, col_scale, (
        np.array([intercept_idx], dtype=np.int64),
        shift_ratio,
        implicit,
    )


def _check_design_cluster_replicated_multi(
    X: np.ndarray,
    C_red: np.ndarray,
    clusters: np.ndarray,
) -> bool:
    """Exact GL(q)-invariant structural Matrix-CR2 replication check for q x F contrast C_red."""
    C_arr = np.asarray(C_red, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    q = C_arr.shape[0]
    if q == 0:
        return False
    cl_uniq, cl_inv = np.unique(clusters, return_inverse=True)
    P = len(cl_uniq)
    if P < q + 1:
        return False

    # Spec 08.1 (N2): Equilibrate contrast rows onto an exact orthonormal basis of rowspace(C)
    # using overflow/underflow-safe max-abs scaling (handles e.g. [0, 1e-180, 0] and diag(1, 1e-15)*C)
    # before null-space, Omega = C B C^T conditioning, and cluster-replication checks.
    if not np.all(np.isfinite(C_arr)):
        return False
    row_max = np.max(np.abs(C_arr), axis=1)
    if np.any(row_max <= 0.0):
        return False
    C_m = C_arr / row_max[:, None]
    unit_n = np.linalg.norm(C_m, axis=1)
    if not np.all(np.isfinite(unit_n)) or np.any(unit_n <= 0.0):
        return False
    C_eq = C_m / unit_n[:, None]
    _, s_c, Vt_c = np.linalg.svd(C_eq, full_matrices=False)
    if s_c.size < q or not np.all(np.isfinite(s_c)) or float(s_c[-1]) <= 1e-12 * max(float(s_c[0]), 1e-30):
        return False
    C_orth = Vt_c[:q, :]  # (q, F), C_orth @ C_orth.T == I_q

    H = X.T @ X
    H = 0.5 * (H + H.T)
    eig_h, U_h = np.linalg.eigh(H)
    d_max = float(np.max(eig_h))
    if not (d_max > 1e-30 and np.isfinite(d_max)):
        return False
    tol_rank = 1e-12 * d_max
    pos_h = eig_h > tol_rank
    c_proj = C_orth @ U_h  # (q, F)
    c_null2 = float(np.sum(np.where(~pos_h[None, :], c_proj * c_proj, 0.0)))
    c_norm2 = max(float(q), 1e-30)
    if c_null2 > 1e-16 * c_norm2:
        return False

    inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    B_half = (U_h * inv_sq[None, :]) @ U_h.T
    Vw = C_orth @ B_half  # (q, F)
    Om = Vw @ Vw.T
    Om = 0.5 * (Om + Om.T)
    eo, Uo = np.linalg.eigh(Om)
    if float(np.min(eo)) <= 1e-12 * max(float(np.max(eo)), 1e-30) or float(np.min(eo)) <= 1e-30:
        return False
    Vtw = ((Uo * (1.0 / np.sqrt(eo))[None, :]) @ Uo.T) @ Vw  # (q, F), Vtw @ Vtw.T == I_q

    # Fast exact vectorized path when all P == N clusters are singletons and q == 1
    N = X.shape[0]
    if P == N and q == 1:
        Z = X @ B_half  # (N, F)
        h = np.sum(Z * Z, axis=1)  # (N,)
        z_vtw = Z @ Vtw[0]  # (N,)
        act = h > 1e-14
        vt_sq = np.where(act, (z_vtw * z_vtw) / np.where(act, h, 1.0), 0.0)
        if np.any((h >= _CR2_UNIT_LEV_CUTOFF) & (vt_sq > 1e-8)):
            return False
        n_act = int(np.count_nonzero(act & ((z_vtw * z_vtw) > 1e-30)))
        return n_act >= 2

    n_act = 0
    check_sub = q >= 2
    if check_sub:
        # 2 deterministic fixed-seed Schwartz-Zippel probes catch subspace-deficient replication
        # (e.g., a 2-D contrast subspace supported by only 2 clusters -> structural rank 1 < 2).
        rng_pr = np.random.default_rng(20180101)
        E_pr = rng_pr.standard_normal((2, N))
        B_all_u = B_half @ B_half
        res_pr = E_pr - (E_pr @ X @ B_all_u) @ X.T  # (2, N)
        V_pr = np.zeros((2, q, q), dtype=np.float64)

    F = X.shape[1]
    order_cl = np.argsort(cl_inv, kind="stable")
    starts_cl = np.r_[0, np.flatnonzero(np.diff(cl_inv[order_cl])) + 1, N]

    for p_idx in range(P):
        idx = order_cl[starts_cl[p_idx] : starts_cl[p_idx + 1]]
        m_p = int(idx.size)
        if m_p == 0:
            continue
        Xp = X[idx]
        if m_p == 1:
            # Exact rank-1 closed form (zero F x F eigh!)
            z_p = Xp[0] @ B_half  # (F,)
            lam_s = float(z_p @ z_p)
            if lam_s > 1e-14:
                inv_n = 1.0 / math.sqrt(lam_s)
                v_unit = z_p * inv_n
                vt = Vtw @ v_unit  # (q,)
                vt_sq = float(vt @ vt)
                is_u = lam_s >= _CR2_UNIT_LEV_CUTOFF
                if is_u and vt_sq > 1e-8 * q:
                    return False
                if lam_s * vt_sq > 1e-30 * q:
                    n_act += 1
                if check_sub:
                    lj = min(max(lam_s, 0.0), 1.0 - 1e-12)
                    inv_s = 0.0 if is_u else (1.0 / math.sqrt(1.0 - lj))
                    bgp = (res_pr[:, idx] @ Xp) @ B_half  # (2, F)
                    bgt = bgp @ v_unit  # (2,)
                    zp = bgp @ Vtw.T + ((inv_s - 1.0) * bgt)[:, None] * vt[None, :]
                    V_pr += zp[:, :, None] * zp[:, None, :]
            elif check_sub:
                bgp = (res_pr[:, idx] @ Xp) @ B_half
                zp = bgp @ Vtw.T
                V_pr += zp[:, :, None] * zp[:, None, :]
        elif 2 * m_p < F:
            # Exact low-rank m_p x m_p Woodbury eigendecomposition of S_p = Z_p^T Z_p
            Zp = Xp @ B_half  # (m_p, F)
            Kp = Zp @ Zp.T  # (m_p, m_p)
            Kp = 0.5 * (Kp + Kp.T)
            lam_raw, Up = np.linalg.eigh(Kp)
            act_m = lam_raw > 1e-14
            inv_sq_l = np.where(act_m, 1.0 / np.sqrt(np.maximum(lam_raw, 1e-300)), 0.0)
            Vp = Zp.T @ (Up * inv_sq_l[None, :])  # (F, m_p)
            lam = np.where(act_m, lam_raw, 0.0)
            vt = Vtw @ Vp  # (q, m_p)
            is_unit = act_m & (lam_raw >= _CR2_UNIT_LEV_CUTOFF)
            if float(np.sum(np.where(is_unit[None, :], vt * vt, 0.0))) > 1e-8 * q:
                return False
            cl_info = float(np.sum(np.maximum(lam, 0.0)[None, :] * (vt * vt)))
            if cl_info > 1e-30 * q:
                n_act += 1
            if check_sub:
                lj = np.where(act_m, np.clip(lam_raw, 0.0, 1.0 - 1e-12), 0.0)
                inv_s = np.where(act_m, np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj)), 1.0)
                bgp = (res_pr[:, idx] @ Xp) @ B_half  # (2, F)
                bgt = bgp @ Vp  # (2, m_p)
                zp = bgp @ Vtw.T + (bgt * (inv_s - 1.0)[None, :]) @ vt.T
                V_pr += zp[:, :, None] * zp[:, None, :]
        else:
            Sp = B_half @ (Xp.T @ Xp) @ B_half
            Sp = 0.5 * (Sp + Sp.T)
            lam, Qp = np.linalg.eigh(Sp)
            vt = Vtw @ Qp  # (q, F)
            is_unit = lam >= _CR2_UNIT_LEV_CUTOFF
            if float(np.sum(np.where(is_unit[None, :], vt * vt, 0.0))) > 1e-8 * q:
                return False
            cl_info = float(np.sum(np.maximum(lam, 0.0)[None, :] * (vt * vt)))
            if cl_info > 1e-30 * q:
                n_act += 1
            if check_sub:
                lj = np.clip(lam, 0.0, 1.0 - 1e-12)
                inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
                gp = res_pr[:, idx] @ Xp  # (2, F)
                bgp = gp @ B_half  # (2, F)
                bgt = bgp @ Qp  # (2, F)
                zp = (bgt * inv_s[None, :]) @ vt.T  # (2, q)
                V_pr += zp[:, :, None] * zp[:, None, :]

    if n_act < q + 1:
        return False
    if check_sub:
        V_pr = 0.5 * (V_pr + np.swapaxes(V_pr, 1, 2))
        ev_pr = np.linalg.eigvalsh(V_pr)  # (2, q)
        ratios = ev_pr[:, 0] / np.maximum(ev_pr[:, -1], 1e-30)
        if float(np.max(ratios)) <= 1e-10:
            return False
    return True


_MAX_CHUNK_BYTES = 128 * 1024 * 1024


def _compute_gene_chunk_size(
    G: int,
    N: int,
    F: int,
    max_q: int = 1,
    *,
    clustered: bool = False,
    chunk_size: int | None = None,
) -> int:
    """Adaptive gene-chunk size bounding peak sandwich working memory (min=1, q-aware)."""
    if chunk_size is not None:
        return max(1, min(int(chunk_size), max(int(G), 1)))
    q_eff = max(int(max_q), 1)
    fq = F * q_eff
    # Account for ~10*(F,F) + ~4*(N,F) context tensors plus simultaneous Stage-1 (N,q)/(F,q)/cross-term buffers.
    ctx_words = 10 * F * F + 4 * N * F + 4 * N * q_eff + 4 * fq
    if not clustered:
        stage_words = min(N * N, N * fq + fq * fq)
    else:
        stage_words = fq * fq if fq <= N else N * fq
    bytes_per_gene = max(8 * (ctx_words + min(stage_words, 4 * 1024 * 1024)), 1)
    return int(np.clip(_MAX_CHUNK_BYTES // bytes_per_gene, 1, max(int(G), 1)))


def _detect_post_firth_kkt_separation(
    Y_safe: np.ndarray,
    X_work: np.ndarray,
    mu: np.ndarray,
    phi_mat: np.ndarray,
    r_nb: np.ndarray,
    psi_adj: np.ndarray,
    m_f: np.ndarray,
    u_scalar: np.ndarray,
    B_all: np.ndarray,
    unit_w: np.ndarray,
    cand_mask: np.ndarray,
    c_huber: float,
    *,
    unconverged_firth_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Detect post-Firth quasi-separated genes in legacy/reused fits missing `is_separated`.

    On a non-separated gene, `beta` solves the unpenalized Huber-NB score equation (`||step_unpen|| ~ 0`).
    On a Firth-refitted quasi-separated gene, the Jeffreys penalty shifts `beta` off the unpenalized
    root so `||step_unpen|| >> 1e-3` while `||step_firth|| << ||step_unpen||`.
    """
    G, N = Y_safe.shape
    F = X_work.shape[1]
    flagged = np.zeros(G, dtype=bool)
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0 or N == 0 or F == 0:
        return flagged

    # Fast vectorized screen: check unpenalized Newton step at returned beta (0 normal converged genes pass)
    unpen_grad = np.einsum("gn,nf->gf", u_scalar[cand_idx], X_work)
    unpen_delta = np.einsum("gij,gj->gi", B_all[cand_idx], unpen_grad)
    unpen_step = np.max(np.abs(unpen_delta @ X_work.T), axis=1)
    check_idx = cand_idx[(~np.isfinite(unpen_step)) | (unpen_step > 1e-3)]
    if check_idx.size == 0:
        return flagged

    eye_reg = 1e-10 * np.eye(F, dtype=np.float64)
    for g_np in check_idx:
        g = int(g_np)
        mu_1 = mu[g]
        phi_f = phi_mat[g]
        denom_1 = 1.0 + phi_f * mu_1
        sd_1 = np.sqrt(mu_1 * denom_1)
        w_fish = unit_w * (mu_1 / denom_1)
        H_fish = (X_work.T * w_fish[None, :]) @ X_work
        B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
        h_1 = np.clip(w_fish * np.sum((X_work @ B_fish) * X_work, axis=1), 0.0, 1.0)
        psi_1 = psi_adj[g] if np.isfinite(c_huber) else r_nb[g]
        m_1 = m_f[g] if np.isfinite(c_huber) else np.ones(N, dtype=np.float64)

        g_unpen = (unit_w * (mu_1 / sd_1) * psi_1) @ X_work
        g_firth = (unit_w * (mu_1 / sd_1) * psi_1 + 0.5 * h_1 / denom_1) @ X_work
        bw_1 = unit_w * (mu_1 / denom_1) * m_1
        H_b = (X_work.T * bw_1[None, :]) @ X_work + eye_reg
        try:
            d_u = np.linalg.solve(H_b, g_unpen)
            d_f = np.linalg.solve(H_b, g_firth)
        except np.linalg.LinAlgError:
            d_u = np.linalg.lstsq(H_b, g_unpen, rcond=None)[0]
            d_f = np.linalg.lstsq(H_b, g_firth, rcond=None)[0]
        if not (np.all(np.isfinite(d_u)) and np.all(np.isfinite(d_f))):
            continue
        s_u = float(np.max(np.abs(X_work @ d_u)))
        s_f = float(np.max(np.abs(X_work @ d_f)))
        allow_unconv = unconverged_firth_mask is not None and bool(unconverged_firth_mask[g])
        if math.isfinite(s_u) and s_u > 1e-3 and (
            allow_unconv or (math.isfinite(s_f) and s_f < 0.1 * s_u)
        ):
            flagged[g] = True
    return flagged


def _replay_firth_convergence(
    Y_safe: np.ndarray,
    O_safe: np.ndarray,
    X_work: np.ndarray,
    phi_safe: np.ndarray,
    grp_inv: np.ndarray,
    unit_w: np.ndarray,
    sep_verify_mask: np.ndarray,
    nonsep_mask: np.ndarray,
    mean_mu: np.ndarray,
    c_huber: float,
    *,
    sample_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Replay exact bounded 2-stage Firth (20-iter pilot + 25-iter final) for legacy/reused fits missing `firth_converged`.

    Matches `fit_huber_nb_glm` lines 4195-4352 exactly so borderline failed Firth fits never flip
    to `True` from taking an extra Newton step past the 25-iteration convergence budget.
    """
    G = Y_safe.shape[0]
    N, F = X_work.shape
    out = np.ones(G, dtype=bool)
    sep_idx = np.flatnonzero(sep_verify_mask)
    if sep_idx.size == 0 or N == 0 or F == 0:
        return out

    # Exact across-gene abundance-dispersion trend lookup matching fit_huber_nb_glm
    if np.any(nonsep_mask):
        ns_lm = np.log1p(np.maximum(mean_mu[nonsep_mask], 1e-4))
        ns_phi = np.median(phi_safe[nonsep_mask], axis=1)
        n_ns = int(np.sum(nonsep_mask))
        n_bins = min(10, max(1, n_ns // 50))
        med_all_phi = float(np.median(ns_phi))
        if n_bins > 1:
            t_qs = np.quantile(ns_lm, np.linspace(0.0, 1.0, n_bins + 1))
            t_qs[0] -= 1e-6
            t_qs[-1] += 1e-6
            t_meds = np.full(n_bins, med_all_phi, dtype=np.float64)
            for b in range(n_bins):
                bm = (ns_lm >= t_qs[b]) & (ns_lm <= t_qs[b + 1])
                if np.any(bm):
                    t_meds[b] = float(np.median(ns_phi[bm]))
        else:
            t_qs = None
            t_meds = np.array([med_all_phi], dtype=np.float64)
    else:
        t_qs = None
        t_meds = np.array([0.1], dtype=np.float64)
        med_all_phi = 0.1

    def _lookup_trend(mu_val: float) -> float:
        if t_qs is None or len(t_meds) <= 1:
            return float(t_meds[0])
        lm = math.log1p(max(mu_val, 1e-4))
        if lm <= t_qs[0]:
            return float(t_meds[0])
        if lm >= t_qs[-1]:
            return float(t_meds[-1])
        for b in range(len(t_meds)):
            if t_qs[b] <= lm <= t_qs[b + 1]:
                return float(t_meds[b])
        return float(med_all_phi)

    XtX_inv = np.linalg.pinv(X_work.T @ X_work, hermitian=True)
    eye_reg = 1e-10 * np.eye(F, dtype=np.float64)
    finite_c = bool(np.isfinite(c_huber))

    def _fit_firth_bounded(
        y_g: np.ndarray,
        o_g: np.ndarray,
        b_init: np.ndarray,
        phi_f: np.ndarray,
        max_it: int,
    ) -> tuple[np.ndarray, bool]:
        b = b_init.copy()
        firth_ok = False
        for _ in range(max_it):
            mu_1 = np.exp(np.clip(o_g + X_work @ b, -20.0, 40.0))
            denom_1 = 1.0 + phi_f * mu_1
            v_1 = mu_1 * denom_1
            sd_1 = np.sqrt(v_1)
            w_fish = unit_w * (mu_1 / denom_1)
            H_fish = (X_work.T * w_fish[None, :]) @ X_work
            B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
            h_1 = np.clip(w_fish * np.sum((X_work @ B_fish) * X_work, axis=1), 0.0, 1.0)
            r_1 = (y_g - mu_1) / sd_1
            if finite_c:
                a_1, m_1, _, _, _ = _nb_moments_ext_zero_scipy(
                    mu_1[None, :], phi_f[None, :], float(c_huber), need_r12=False
                )
                psi_1 = np.clip(r_1, -c_huber, c_huber) - a_1[0]
                m_1 = np.maximum(m_1[0], 1e-8)
            else:
                psi_1 = r_1
                m_1 = np.ones(N, dtype=np.float64)
            g_sc = unit_w * (mu_1 / sd_1) * psi_1 + 0.5 * h_1 / denom_1
            grad = g_sc @ X_work
            bw_1 = unit_w * (mu_1 / denom_1) * m_1
            H_b = (X_work.T * bw_1[None, :]) @ X_work + eye_reg
            try:
                delta = np.linalg.solve(H_b, grad)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(H_b, grad, rcond=None)[0]
            ms = float(np.max(np.abs(X_work @ delta)))
            if ms > 2.0:
                delta *= 2.0 / ms
            b = b + delta
            max_app = min(ms, 2.0)
            if math.isfinite(max_app) and max_app < 1e-6:
                firth_ok = True
                break
        if not bool(np.all(np.isfinite(b))):
            firth_ok = False
        return b, firth_ok

    for g_np in sep_idx:
        g = int(g_np)
        y_g = Y_safe[g] if sample_idx is None else Y_safe[g, sample_idx]
        o_g = O_safe[g] if sample_idx is None else O_safe[g, sample_idx]
        phi_f = phi_safe[g, grp_inv]
        if not (
            np.all(np.isfinite(y_g))
            and np.all(y_g >= 0.0)
            and np.all(np.isfinite(o_g))
            and np.all(np.isfinite(phi_f))
            and np.all(phi_f >= 0.0)
        ):
            out[g] = False
            continue
        b_init = ((np.log(y_g + 0.5) - o_g) @ X_work) @ XtX_inv.T
        pilot = float(np.clip(_lookup_trend(float(np.mean(y_g))), 1e-4, 20.0))
        b_p, _ = _fit_firth_bounded(y_g, o_g, b_init, np.full(N, pilot, dtype=np.float64), 20)
        _, ok_g = _fit_firth_bounded(y_g, o_g, b_p, phi_f, 25)
        out[g] = bool(ok_g)
    return out


def _prep_donor_icc_design(
    X: np.ndarray,
    cl_inv: np.ndarray,
    sizes: np.ndarray,
) -> dict[str, Any] | None:
    """Precompute X/cluster projection terms of `_donor_icc(..., per_gene=True)` once per layout."""
    n, _ = X.shape
    p = len(sizes)
    if p == n:
        return None
    cl_masks = [np.flatnonzero(cl_inv == j) for j in range(p)]
    centers = np.stack([X[m].mean(axis=0) for m in cl_masks])
    sqrt_sizes = np.sqrt(sizes.astype(np.float64))
    weighted = centers * sqrt_sizes[:, None]
    eig, directions = np.linalg.eigh(weighted.T @ weighted)
    active = eig > 1e-12 * eig[-1]
    rank = int(np.count_nonzero(active))
    if p <= rank:
        return None
    basis = ((directions[:, active] / eig[active]) @ directions[:, active].T) @ weighted.T
    leverage = (weighted * basis.T).sum(axis=1)
    effective_size = float(np.dot(1.0 - leverage, sizes) / (p - rank))
    return {
        "n": n,
        "p": p,
        "rank": rank,
        "cl_inv": cl_inv,
        "sqrt_sizes": sqrt_sizes,
        "weighted": weighted,
        "basis": basis,
        "effective_size": effective_size,
        "cl_masks": cl_masks,
    }


def _donor_icc_per_gene_fast(
    residuals: np.ndarray,
    icc_des: dict[str, Any] | None,
) -> np.ndarray:
    """Exact per-gene `(between - within, denom)` rows matching `huber_nb._donor_icc(..., per_gene=True)`."""
    if icc_des is None or residuals.shape[0] == 0:
        return np.zeros((residuals.shape[0], 2), dtype=np.float64)
    n = icc_des["n"]
    p = icc_des["p"]
    rank = icc_des["rank"]
    cl_inv = icc_des["cl_inv"]
    means = np.stack([residuals[:, m].mean(axis=1) for m in icc_des["cl_masks"]], axis=1)
    within = np.sum((residuals - means[:, cl_inv]) ** 2, axis=1) / (n - p)
    donor_scores = means * icc_des["sqrt_sizes"]
    err = donor_scores - (donor_scores @ icc_des["basis"].T) @ icc_des["weighted"].T
    between = np.sum(err * err, axis=1) / (p - rank)
    denom = between + (icc_des["effective_size"] - 1.0) * within
    return np.column_stack((between - within, denom))


def _prep_layout_design_invariants(
    X_work: np.ndarray,
    grp_inv: np.ndarray,
    K_grp: int,
    clusters_eff: np.ndarray | None,
    sample_w: np.ndarray,
    cl_w: np.ndarray | None,
    *,
    need_q_svd: bool = False,
) -> dict[str, Any]:
    """Precompute all gene-independent design, leverage, group, and cluster structures ONCE per layout."""
    N, F = X_work.shape
    h_w = _mallows_leverage_weights(X_work)
    sw_hw_base = sample_w * h_w
    sw_hw = sw_hw_base if cl_w is None else (sw_hw_base * cl_w)
    X_pinv = np.linalg.pinv(X_work)
    design_hat = np.sum(X_work * X_pinv.T, axis=1)
    rank_x = int(round(float(np.sum(design_hat))))
    q_svd = np.linalg.svd(X_work, full_matrices=False)[0][:, :rank_x] if need_q_svd else None
    grp_masks = [np.flatnonzero(grp_inv == k) for k in range(K_grp)]
    if clusters_eff is not None:
        cl_labels, cl_inv = np.unique(clusters_eff, return_inverse=True)
        P = len(cl_labels)
        cl_sizes = np.bincount(cl_inv)
        cl_order = np.argsort(cl_inv, kind="stable")
        cl_starts = np.r_[0, np.flatnonzero(np.diff(cl_inv[cl_order])) + 1]
        cl_masks = [np.flatnonzero(cl_inv == p_idx) for p_idx in range(P)]
        cl_layout = _build_cluster_csr_layout(cl_inv, P, F)
        icc_des = _prep_donor_icc_design(X_work, cl_inv, cl_sizes)
    else:
        cl_inv = None
        P = N
        cl_sizes = None
        cl_order = None
        cl_starts = None
        cl_masks = None
        cl_layout = None
        icc_des = None
    return {
        "h_w": h_w,
        "sw_hw_base": sw_hw_base,
        "sw_hw": sw_hw,
        "X_pinv": X_pinv,
        "design_hat": design_hat,
        "rank_x": rank_x,
        "q_svd": q_svd,
        "grp_masks": grp_masks,
        "cl_inv": cl_inv,
        "P": P,
        "cl_sizes": cl_sizes,
        "cl_order": cl_order,
        "cl_starts": cl_starts,
        "cl_masks": cl_masks,
        "cl_layout": cl_layout,
        "icc_des": icc_des,
    }


def _compute_valid_gene_mask(
    Y_safe: np.ndarray,
    cl_order: np.ndarray | None,
    cl_starts: np.ndarray | None,
    invalid_input: np.ndarray,
    *,
    sample_idx: np.ndarray | None = None,
    row_indices: np.ndarray | None = None,
    chunk_rows: int = 4096,
) -> np.ndarray:
    """Compute `(nnz_clusters >= 2) & (~invalid_input)` in bounded-memory row slices."""
    if row_indices is not None:
        n_rows = int(row_indices.size)
        nnz_g = np.empty(n_rows, dtype=np.int64)
        step = max(int(chunk_rows), 1)
        for p0 in range(0, n_rows, step):
            sub_r = row_indices[p0 : p0 + step]
            y_sub = Y_safe[sub_r] if sample_idx is None else Y_safe[sub_r][:, sample_idx]
            if cl_order is not None and cl_starts is not None:
                nnz_g[p0 : p0 + sub_r.size] = np.logical_or.reduceat(
                    y_sub[:, cl_order] > 0.0, cl_starts, axis=1
                ).sum(axis=1)
            else:
                nnz_g[p0 : p0 + sub_r.size] = np.sum(y_sub > 0.0, axis=1)
        return (nnz_g >= 2) & (~invalid_input[row_indices])

    G = Y_safe.shape[0]
    nnz_g = np.empty(G, dtype=np.int64)
    step = max(int(chunk_rows), 1)
    for g0 in range(0, G, step):
        g1 = min(g0 + step, G)
        y_sub = Y_safe[g0:g1] if sample_idx is None else Y_safe[g0:g1][:, sample_idx]
        if cl_order is not None and cl_starts is not None:
            nnz_g[g0:g1] = np.logical_or.reduceat(
                y_sub[:, cl_order] > 0.0, cl_starts, axis=1
            ).sum(axis=1)
        else:
            nnz_g[g0:g1] = np.sum(y_sub > 0.0, axis=1)
    return (nnz_g >= 2) & (~invalid_input)


def _empty_contrast_block_result(G: int, q: int, invalid_input: np.ndarray) -> dict[str, Any]:
    """Return canonical non-estimable / zero-rank contrast block result."""
    F_zero = np.where(invalid_input, np.nan, 0.0)
    p_one = np.where(invalid_input, np.nan, 1.0)
    df2_one = np.where(invalid_input, np.nan, 1.0)
    return {
        "F_stat": F_zero,
        "df1": np.where(invalid_input, np.nan, float(q)),
        "df2": df2_one,
        "eta_htz": df2_one.copy(),
        "p_omnibus": p_one,
        "testable": np.zeros(G, dtype=bool),
        "V_final": np.zeros((G, q, q), dtype=np.float64),
        "V_mod": np.zeros((G, q, q), dtype=np.float64),
        "effect_nat": np.zeros((G, q), dtype=np.float64),
        "matrix_eb_info": None,
    }


def _prepare_contrast_block_design(
    X: np.ndarray,
    C_block: np.ndarray,
    clusters: np.ndarray | None,
    *,
    X_pinv: np.ndarray | None = None,
    design_hat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute contrast-block design replication, leverage loads, and subspace probe once per block."""
    N = X.shape[0]
    q = C_block.shape[0]
    units = np.arange(N) if clusters is None else clusters
    design_rep = _check_design_cluster_replicated_multi(X, C_block, units)
    if X_pinv is None:
        X_pinv = np.linalg.pinv(X)
    if design_hat is None:
        design_hat = np.sum(X * X_pinv.T, axis=1)
    L_des = X_pinv.T @ C_block.T  # (N, q)
    Om_des = L_des.T @ L_des  # (q, q)
    _, Om_des_ih, eo_des = _spd_inv_sqrt(Om_des)
    if float(np.min(eo_des)) <= 1e-12 * max(float(np.max(eo_des)), 1e-30):
        design_rep = False
        p_lev = np.zeros(N, dtype=np.float64)
    else:
        L_tilde = L_des @ Om_des_ih  # (N, q), L_tilde.T @ L_tilde == I_q
        p_lev = np.sum(L_tilde * L_tilde, axis=1)  # (N,), sum = q, GL(q)-invariant!
        dominant = (design_hat > 0.99) & (p_lev > 0.5)
        design_rep = design_rep and (not bool(np.any(dominant)))
    E_pr = (
        np.random.default_rng(20180101).standard_normal((2, N))
        if (clusters is not None and q >= 2)
        else None
    )
    return {
        "design_rep": design_rep,
        "X_pinv": X_pinv,
        "design_hat": design_hat,
        "L_des": L_des,
        "p_lev": p_lev,
        "E_pr": E_pr,
    }


def _evaluate_contrast_block_stage1(
    *,
    C_block: np.ndarray,
    C_orig_block: np.ndarray,
    beta_orig: np.ndarray,
    X: np.ndarray,
    mu: np.ndarray,
    clusters: np.ndarray | None,
    cl_inv: np.ndarray | None,
    P: int,
    valid_gene: np.ndarray,
    within_range: np.ndarray,
    rank_x: int,
    c_huber: float,
    eb_mode: str,
    design_rep: bool,
    u_scalar: np.ndarray,
    bread_w: np.ndarray,
    meat_model_w: np.ndarray,
    B_all: np.ndarray,
    B_half: np.ndarray,
    H_half: np.ndarray,
    U_h: np.ndarray,
    pos_h: np.ndarray,
    d_max_h: np.ndarray,
    h_raw_all: np.ndarray,
    A_tilde: np.ndarray | None,
    a_bp_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    pois_sv: np.ndarray,
    pois_vt: np.ndarray,
    cluster_cache: list[tuple[Any, ...]] | None,
    At_T_inv: np.ndarray | None = None,
    At_T_inv_ok: np.ndarray | None = None,
    K_g_cached: np.ndarray | None = None,
    E_pr: np.ndarray | None = None,
) -> dict[str, Any]:
    """Strictly per-gene Stage 1: exact CR2/HC2 sandwich, HTZ df, Loewner floor, and Poisson covariance.

    Returns only compact `(G_c, q, q)` / `(G_c, q)` / `(G_c,)` tensors (plus `(G_c, P, q)` when
    `eb_mode == 'matrix_eb'`), allowing arbitrary gene-chunked streaming with < 400 MB peak RAM.
    """
    G, N = mu.shape
    F = X.shape[1]
    q = C_block.shape[0]
    q_idx = np.arange(q)

    # Effect vector theta_g = C_orig_block @ beta_orig_g  (exact in original parameterization!)
    theta_g = np.einsum("qf,gf->gq", C_orig_block, beta_orig)  # (G, q)

    # Full bread contrast map V_g = B_all @ C^T  (G, F, q)
    V_g = np.einsum("gij,qj->giq", B_all, C_block)  # (G, F, q)
    XV_g = np.einsum("nf,gfq->gnq", X, V_g)  # (G, N, q)
    V_mod = np.einsum("gn,gnr,gns->grs", meat_model_w, XV_g, XV_g)
    V_mod = 0.5 * (V_mod + np.swapaxes(V_mod, 1, 2))
    V_mod[:, q_idx, q_idx] = np.maximum(V_mod[:, q_idx, q_idx], 1e-18)

    # Full-row-space identifiability & whitened contrast V_w = C @ B_half (G, q, F)
    c_proj = np.einsum("qf,gfi->gqi", C_block, U_h)  # (G, q, F)
    c_null2 = np.sum(np.where(~pos_h[:, None, :], c_proj * c_proj, 0.0), axis=(1, 2))
    c_norm2 = max(float(np.sum(C_block * C_block)), 1e-30)
    replicated = (d_max_h > 1e-30) & np.isfinite(d_max_h) & (c_null2 <= 1e-16 * c_norm2)

    Vw = np.einsum("qf,gfj->gqj", C_block, B_half)  # (G, q, F)
    Omega = np.einsum("gqf,grf->gqr", Vw, Vw)  # (G, q, q) = C B_g C^T
    Omega = 0.5 * (Omega + np.swapaxes(Omega, 1, 2))
    Om_sq, Om_ih, eo_g = _spd_inv_sqrt(Omega)
    eo_min = np.min(eo_g, axis=1)
    eo_max = np.max(eo_g, axis=1)
    replicated &= (eo_min > 1e-12 * np.maximum(eo_max, 1e-30)) & (eo_min > 1e-30)
    Vtw = np.einsum("gqr,grf->gqf", Om_ih, Vw)

    # Stefanski-Boos solve for V_tilde = A_tilde^{-T} C^T (G, F, q)
    V_tilde = V_g.copy()
    sb_active = np.zeros(G, dtype=bool)
    if np.isfinite(c_huber) and A_tilde is not None:
        C_wh = np.einsum("gqr,rf->gqf", Om_ih, C_block)  # (G, q, F)
        V_g_wh = np.einsum("gij,gqj->giq", B_all, C_wh)  # (G, F, q)
        rhs_wh = np.swapaxes(C_wh, 1, 2)  # (G, F, q)
        vt_wh_cand = np.empty_like(V_g_wh)
        solved_mask = np.zeros(G, dtype=bool)
        if At_T_inv is not None and At_T_inv_ok is not None:
            vt_wh_cand = np.matmul(At_T_inv, rhs_wh)
            fin_vt = At_T_inv_ok & np.all(np.isfinite(vt_wh_cand), axis=(1, 2))
            nv_g = np.sum(V_g_wh * V_g_wh, axis=(1, 2))
            nv_t = np.sum(vt_wh_cand * vt_wh_cand, axis=(1, 2))
            solved_mask = fin_vt & (nv_t <= 100.0 * np.maximum(nv_g, 1e-24))
        else:
            At_T = np.swapaxes(A_tilde, 1, 2)
            try:
                vt_wh_cand = np.linalg.solve(At_T, rhs_wh)
                fin_vt = np.all(np.isfinite(vt_wh_cand), axis=(1, 2))
                nv_g = np.sum(V_g_wh * V_g_wh, axis=(1, 2))
                nv_t = np.sum(vt_wh_cand * vt_wh_cand, axis=(1, 2))
                solved_mask = fin_vt & (nv_t <= 100.0 * np.maximum(nv_g, 1e-24))
            except np.linalg.LinAlgError:
                for g in range(G):
                    if not valid_gene[g]:
                        continue
                    try:
                        vt_g = np.linalg.solve(At_T[g], rhs_wh[g])
                        if np.all(np.isfinite(vt_g)) and float(np.sum(vt_g * vt_g)) <= 100.0 * max(
                            float(np.sum(V_g_wh[g] * V_g_wh[g])), 1e-24
                        ):
                            vt_wh_cand[g] = vt_g
                            solved_mask[g] = True
                    except np.linalg.LinAlgError:
                        pass
        if np.any(solved_mask):
            V_tilde[solved_mask] = np.einsum(
                "gfq,gqr->gfr", vt_wh_cand[solved_mask], Om_sq[solved_mask]
            )
            sb_active = solved_mask.copy()

    # Exact CR2 / HC2 sandwich covariance V_sand (G, q, q) and HTZ Satterthwaite df eta_raw (G,)
    cluster_replicated = np.full(G, design_rep, dtype=bool) & replicated
    Z_cluster_scores: np.ndarray | None = None
    max_cl_lev = np.zeros(G, dtype=np.float64)
    if clusters is None:
        h_raw = h_raw_all
        max_cl_lev = np.max(h_raw, axis=1) if N > 0 else np.zeros(G, dtype=np.float64)
        denom_sq = np.maximum(1.0 - h_raw, 1e-6)
        denom = np.sqrt(denom_sq)

        XV_t = np.einsum("nf,gfq->gnq", X, V_tilde)  # (G, N, q)
        u_joint = u_scalar[:, :, None] * XV_t  # (G, N, q)
        if np.isfinite(c_huber) and a_bp_list:
            for idx_k, A_bp_k, s_k, psi_phi_k, wk_n in a_bp_list:
                nk = len(idx_k)
                if nk < 2:
                    continue
                vt_dot_abp = np.einsum("gfq,gf->gq", V_tilde, A_bp_k)  # (G, q)
                if wk_n is None:
                    coef = np.where(sb_active & (s_k > 0.0), (-s_k / float(nk)), 0.0)
                    u_joint[:, idx_k, :] += (coef[:, None] * psi_phi_k)[:, :, None] * vt_dot_abp[:, None, :]
                else:
                    coef = np.where(sb_active & (s_k > 0.0), -s_k, 0.0)
                    u_joint[:, idx_k, :] += ((coef[:, None] * wk_n[None, :]) * psi_phi_k)[:, :, None] * vt_dot_abp[:, None, :]

        z_hc2 = u_joint / denom[:, :, None]  # (G, N, q)
        if eb_mode == "matrix_eb":
            Z_cluster_scores = z_hc2
        V_sand = np.einsum("gnr,gns->grs", z_hc2, z_hc2)
        V_sand = 0.5 * (V_sand + np.swapaxes(V_sand, 1, 2))

        if K_g_cached is not None:
            K_g = K_g_cached
        else:
            sq_bw = np.sqrt(np.maximum(bread_w, 0.0))
            K_g = sq_bw[:, :, None] * np.einsum("nf,gfj->gnj", X, B_half)  # (G, N, F)
        n_ident = np.sum(pos_h, axis=1)
        full_rk_hc2 = (n_ident == F) & valid_gene & replicated
        if np.any(full_rk_hc2):
            # Align full-rank unclustered HC2 onto consistent B_reg = (H + 1e-8 I)^-1
            # (matching h_raw_all, huber_nb._sandwich_inputs, and C++ Path A/B to <1e-13).
            K_g = K_g.copy()
            Vtw_use = Vtw.copy()
            idx_fr = np.flatnonzero(full_rk_hc2)
            B_fr = 0.5 * (B_all[idx_fr] + np.swapaxes(B_all[idx_fr], 1, 2))
            try:
                L_fr = np.linalg.cholesky(B_fr)
            except np.linalg.LinAlgError:
                L_fr = None
            if L_fr is not None:
                sq_bw_fr = np.sqrt(np.maximum(bread_w[idx_fr], 0.0))
                K_g[idx_fr] = sq_bw_fr[:, :, None] * np.einsum("nf,gfj->gnj", X, L_fr)
                Vw_fr = np.einsum("qf,gfj->gqj", C_block, L_fr)
                Om_fr = np.einsum("gqf,grf->gqr", Vw_fr, Vw_fr)
                Om_fr = 0.5 * (Om_fr + np.swapaxes(Om_fr, 1, 2))
                _, Om_ih_fr, _ = _spd_inv_sqrt(Om_fr)
                Vtw_use[idx_fr] = np.einsum("gqr,grf->gqf", Om_ih_fr, Vw_fr)
            Gamma_g = np.einsum("gnf,gqf->gnq", K_g, Vtw_use)  # (G, N, q)
        else:
            Gamma_g = np.einsum("gnf,gqf->gnq", K_g, Vtw)  # (G, N, q)
        g2_i = np.sum(Gamma_g * Gamma_g, axis=2)  # (G, N)

        act_i = g2_i > 1e-30
        a_i_sq = np.where(act_i, 1.0 / denom_sq, 0.0)
        a_i = np.sqrt(a_i_sq)
        one_m_h = np.maximum(1.0 - h_raw, 0.0)

        e_w = a_i_sq * one_m_h  # (G, N)
        E_V = np.einsum("gn,gnr,gns->grs", e_w, Gamma_g, Gamma_g)
        tr_EV = np.einsum("gii->g", E_V)
        tr_EV2 = np.sum(E_V * E_V, axis=(1, 2))
        num_htz = tr_EV * tr_EV + tr_EV2

        diag_term = 2.0 * np.sum(
            (a_i_sq * a_i_sq) * (one_m_h * one_m_h - h_raw * h_raw) * (g2_i * g2_i), axis=1
        )
        # Bound cross-term working memory to <= 32 MB regardless of (N, F, q)
        if N <= F * q:
            if G * N * N * 8 <= 32 * 1024 * 1024:
                KK = np.matmul(K_g, np.swapaxes(K_g, 1, 2))
                GG = np.matmul(Gamma_g, np.swapaxes(Gamma_g, 1, 2))
                aa = a_i_sq[:, :, None] * a_i_sq[:, None, :]
                cross_term = 2.0 * np.sum(aa * (KK * KK) * (GG * GG), axis=(1, 2))
            else:
                sub_g = max(1, (32 * 1024 * 1024) // max(8 * N * N, 1))
                cross_term = np.empty(G, dtype=np.float64)
                for sg0 in range(0, G, sub_g):
                    sg1 = min(sg0 + sub_g, G)
                    K_s = K_g[sg0:sg1]
                    Gm_s = Gamma_g[sg0:sg1]
                    KK_s = np.matmul(K_s, np.swapaxes(K_s, 1, 2))
                    GG_s = np.matmul(Gm_s, np.swapaxes(Gm_s, 1, 2))
                    aa_s = a_i_sq[sg0:sg1, :, None] * a_i_sq[sg0:sg1, None, :]
                    cross_term[sg0:sg1] = 2.0 * np.sum(aa_s * (KK_s * KK_s) * (GG_s * GG_s), axis=(1, 2))
        else:
            fq = F * q
            if G * max(N * fq, fq * fq) * 8 <= 32 * 1024 * 1024:
                D_flat = (a_i[:, :, None, None] * K_g[:, :, :, None] * Gamma_g[:, :, None, :]).reshape(
                    G, N, fq
                )
                Gram = np.matmul(np.swapaxes(D_flat, 1, 2), D_flat)
                cross_term = 2.0 * np.sum(Gram * Gram, axis=(1, 2))
            else:
                sub_g = max(1, (32 * 1024 * 1024) // max(8 * max(N * fq, fq * fq), 1))
                cross_term = np.empty(G, dtype=np.float64)
                for sg0 in range(0, G, sub_g):
                    sg1 = min(sg0 + sub_g, G)
                    Df_s = (
                        a_i[sg0:sg1, :, None, None]
                        * K_g[sg0:sg1, :, :, None]
                        * Gamma_g[sg0:sg1, :, None, :]
                    ).reshape(sg1 - sg0, N, fq)
                    Gr_s = np.matmul(np.swapaxes(Df_s, 1, 2), Df_s)
                    cross_term[sg0:sg1] = 2.0 * np.sum(Gr_s * Gr_s, axis=(1, 2))

        S_htz = np.maximum(diag_term + cross_term, 1e-30)
        eta_raw = np.where(num_htz > 1e-30, num_htz / S_htz, 0.0)

        unit_obs = ((h_raw >= _CR2_UNIT_LEV_CUTOFF) & (g2_i > 1e-8)) | ((h_raw > 0.99) & (g2_i > 0.5))
        n_ident = np.sum(pos_h, axis=1)
        cluster_replicated &= (
            (eta_raw >= float(q) - 1e-5)
            & (n_ident < N)
            & (~np.any(unit_obs, axis=1))
        )
        eta_eff = np.where(
            cluster_replicated,
            np.clip(eta_raw, float(q), max(float(q), float(N - rank_x))),
            float(q),
        )
    else:
        assert cl_inv is not None and cluster_cache is not None
        V_sb = np.where(
            sb_active[:, None, None],
            np.einsum("gfq,gfj->gqj", V_tilde, H_half),
            Vw,
        )  # (G, q, F)

        V_sand = np.zeros((G, q, q), dtype=np.float64)
        E_V = np.zeros((G, q, q), dtype=np.float64)
        diag_part = np.zeros(G, dtype=np.float64)
        fq = F * q
        D_all_q1 = np.empty((G, P, F), dtype=np.float64) if q == 1 else None
        # Bound G4_mat memory for high-F multi-row omnibus (q >= 2)
        g4_direct = (q > 1) and (G * fq * fq * 8 <= 32 * 1024 * 1024)
        g4_via_dall = (q > 1) and (not g4_direct) and (G * P * fq * 8 <= 96 * 1024 * 1024)
        G4_mat = np.zeros((G, fq, fq), dtype=np.float64) if g4_direct else None
        D_all_q = np.empty((G, P, fq), dtype=np.float64) if g4_via_dall else None
        D_p_store: list[np.ndarray] | None = [] if (q > 1 and not g4_direct and not g4_via_dall) else None
        n_active_cl = np.zeros(G, dtype=np.int64)
        if eb_mode == "matrix_eb":
            Z_cluster_scores = np.zeros((G, P, q), dtype=np.float64)

        check_subspace = q >= 2
        if check_subspace:
            E_pr_use = np.random.default_rng(20180101).standard_normal((2, N)) if E_pr is None else E_pr
            sq_bw_cl = np.sqrt(np.maximum(bread_w, 0.0))  # (G, N)
            u_pr = sq_bw_cl[None, :, :] * E_pr_use[:, None, :]  # (2, G, N)
            g_tot_pr = np.einsum("mgn,nf->mgf", u_pr, X)  # (2, G, F)
            b_pr = np.einsum("gij,mgj->mgi", B_all, g_tot_pr)  # (2, G, F)
            res_pr = u_pr - bread_w[None, :, :] * np.einsum("mgf,nf->mgn", b_pr, X)  # (2, G, N)
            V_pr_g = np.zeros((2, G, q, q), dtype=np.float64)

        for p_idx in range(P):
            entry = cluster_cache[p_idx]
            if len(entry) == 10:
                is_lr, has_w, lam_p, Q_p, bg_p, bg_t, is_unit, lj, inv_s, c_mask = entry
            elif len(entry) == 9:
                is_lr = False
                has_w, lam_p, Q_p, bg_p, bg_t, is_unit, lj, inv_s, c_mask = entry
            else:
                is_lr = False
                has_w, lam_p, Q_p, bg_p, c_mask = entry
                bg_t = np.einsum("gfi,gf->gi", Q_p, bg_p)
                is_unit = lam_p >= _CR2_UNIT_LEV_CUTOFF
                lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
                inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            vt = np.matmul(Vtw, Q_p)
            vsb_t = np.matmul(V_sb, Q_p)

            coupled_p = np.sum(vt * vt, axis=1) > 1e-8 * float(q)
            eig_c_p = np.max(np.where(coupled_p, np.maximum(lam_p, 0.0), 0.0), axis=1)
            max_cl_lev = np.maximum(max_cl_lev, eig_c_p)

            proj_unit_sq = np.sum(np.where(is_unit[:, None, :], vt * vt, 0.0), axis=(1, 2))
            cluster_replicated &= (~has_w) | (proj_unit_sq <= 1e-8 * q)

            cl_info = np.sum(np.maximum(lam_p, 0.0)[:, None, :] * (vt * vt), axis=(1, 2))
            cluster_replicated &= ~((eig_c_p > 0.99) & (cl_info > 0.5 * q))
            n_active_cl += (has_w & (cl_info > 1e-30 * q)).astype(np.int64)

            d_sb = np.where(is_unit, np.where(sb_active[:, None], 1.0, 0.0), inv_s)
            z_p_now = np.sum(V_sb * bg_p[:, None, :], axis=2)
            if is_lr:
                z_p_w = z_p_now + np.sum(vsb_t * ((d_sb - 1.0) * bg_t)[:, None, :], axis=2)
            else:
                z_p_w = np.sum(vsb_t * (d_sb * bg_t)[:, None, :], axis=2)
            z_p = np.where(has_w[:, None], z_p_w, z_p_now)
            if Z_cluster_scores is not None:
                Z_cluster_scores[:, p_idx, :] = z_p
            V_sand += z_p[:, :, None] * z_p[:, None, :]

            if check_subspace:
                gp_pr = np.einsum("mgn,nf->mgf", res_pr[:, :, c_mask], X[c_mask])
                bgp_pr = np.einsum("gij,mgj->mgi", B_half, gp_pr)
                bgt_pr = np.einsum("gfi,mgf->mgi", Q_p, bgp_pr)
                if is_lr:
                    zp_pr = (
                        np.einsum("gqf,mgf->mgq", Vtw, bgp_pr)
                        + np.einsum("gqf,mgf->mgq", vt, (inv_s - 1.0)[None, :, :] * bgt_pr)
                    )
                else:
                    zp_pr = np.einsum("gqf,mgf->mgq", vt, inv_s[None, :, :] * bgt_pr)
                zp_pr = np.where(has_w[None, :, None], zp_pr, 0.0)
                V_pr_g += zp_pr[:, :, :, None] * zp_pr[:, :, None, :]

            a_t = np.where(has_w[:, None, None], inv_s[:, None, :] * vt, 0.0)
            b_t = lj[:, None, :] * a_t
            M_p = np.matmul(a_t, np.swapaxes(b_t, 1, 2))
            DtD_p = np.matmul(b_t, np.swapaxes(b_t, 1, 2))
            E_V += M_p - DtD_p

            trM = np.einsum("gii->g", M_p)
            trDtD = np.einsum("gii->g", DtD_p)
            diag_part += (
                trM * trM
                - 2.0 * trM * trDtD
                + np.sum(M_p * M_p, axis=(1, 2))
                - 2.0 * np.sum(M_p * DtD_p, axis=(1, 2))
            )

            D_p = np.matmul(Q_p, np.swapaxes(b_t, 1, 2))  # (G, F, q)
            if D_all_q1 is not None:
                D_all_q1[:, p_idx, :] = D_p[:, :, 0]
            elif G4_mat is not None:
                D_flat = D_p.reshape(G, fq)
                G4_mat += D_flat[:, :, None] * D_flat[:, None, :]
            elif D_all_q is not None:
                D_all_q[:, p_idx, :] = D_p.reshape(G, fq)
            else:
                assert D_p_store is not None
                D_p_store.append(D_p.reshape(G, fq))

        V_sand = 0.5 * (V_sand + np.swapaxes(V_sand, 1, 2))
        if D_all_q1 is not None:
            G4_q1 = np.matmul(np.swapaxes(D_all_q1, 1, 2), D_all_q1)  # (G, F, F)
            cross_1 = np.sum(G4_q1 * G4_q1, axis=(1, 2))
            cross_2 = cross_1
        elif G4_mat is not None:
            G4 = G4_mat.reshape(G, F, q, F, q)
            cross_1 = np.sum(G4 * G4, axis=(1, 2, 3, 4))
            cross_2 = np.sum(G4 * np.swapaxes(G4, 2, 4), axis=(1, 2, 3, 4))
        elif D_all_q is not None:
            sub_g = max(1, (16 * 1024 * 1024) // max(8 * fq * fq, 1))
            cross_1 = np.zeros(G, dtype=np.float64)
            cross_2 = np.zeros(G, dtype=np.float64)
            for sg0 in range(0, G, sub_g):
                sg1 = min(sg0 + sub_g, G)
                n_sg = sg1 - sg0
                D_s = D_all_q[sg0:sg1]
                if 8 * n_sg * fq * fq <= 16 * 1024 * 1024:
                    G4_s = np.matmul(np.swapaxes(D_s, 1, 2), D_s).reshape(n_sg, F, q, F, q)
                    cross_1[sg0:sg1] = np.sum(G4_s * G4_s, axis=(1, 2, 3, 4))
                    cross_2[sg0:sg1] = np.sum(G4_s * np.swapaxes(G4_s, 2, 4), axis=(1, 2, 3, 4))
                else:
                    D_4d = D_s.reshape(n_sg, P, F, q)
                    b_f1 = max(1, min(F, (16 * 1024 * 1024) // max(8 * n_sg * q * fq, 1)))
                    b_f2 = max(1, min(F, (16 * 1024 * 1024) // max(8 * n_sg * b_f1 * q * q, 1)))
                    c1_sg = np.zeros(n_sg, dtype=np.float64)
                    c2_sg = np.zeros(n_sg, dtype=np.float64)
                    for f1_0 in range(0, F, b_f1):
                        f1_1 = min(f1_0 + b_f1, F)
                        nf1 = f1_1 - f1_0
                        D_l = np.ascontiguousarray(D_4d[:, :, f1_0:f1_1, :]).reshape(n_sg, P, nf1 * q)
                        D_lt = np.swapaxes(D_l, 1, 2)
                        if b_f2 >= F:
                            G4_b = np.matmul(D_lt, D_s).reshape(n_sg, nf1, q, F, q)
                            c1_sg += np.sum(G4_b * G4_b, axis=(1, 2, 3, 4))
                            c2_sg += np.sum(G4_b * np.swapaxes(G4_b, 2, 4), axis=(1, 2, 3, 4))
                        else:
                            for f2_0 in range(0, F, b_f2):
                                f2_1 = min(f2_0 + b_f2, F)
                                nf2 = f2_1 - f2_0
                                D_r = np.ascontiguousarray(D_4d[:, :, f2_0:f2_1, :]).reshape(n_sg, P, nf2 * q)
                                G4_b = np.matmul(D_lt, D_r).reshape(n_sg, nf1, q, nf2, q)
                                c1_sg += np.sum(G4_b * G4_b, axis=(1, 2, 3, 4))
                                c2_sg += np.sum(G4_b * np.swapaxes(G4_b, 2, 4), axis=(1, 2, 3, 4))
                    cross_1[sg0:sg1] = c1_sg
                    cross_2[sg0:sg1] = c2_sg
        else:
            assert D_p_store is not None
            sub_g = max(1, (16 * 1024 * 1024) // max(8 * fq * fq, 1))
            cross_1 = np.zeros(G, dtype=np.float64)
            cross_2 = np.zeros(G, dtype=np.float64)
            for sg0 in range(0, G, sub_g):
                sg1 = min(sg0 + sub_g, G)
                n_sg = sg1 - sg0
                b_f1 = max(1, min(F, (16 * 1024 * 1024) // max(8 * n_sg * q * fq, 1)))
                b_f2 = max(1, min(F, (16 * 1024 * 1024) // max(8 * n_sg * b_f1 * q * q, 1)))
                c1_sg = np.zeros(n_sg, dtype=np.float64)
                c2_sg = np.zeros(n_sg, dtype=np.float64)
                for f1_0 in range(0, F, b_f1):
                    f1_1 = min(f1_0 + b_f1, F)
                    nf1 = f1_1 - f1_0
                    for f2_0 in range(0, F, b_f2):
                        f2_1 = min(f2_0 + b_f2, F)
                        nf2 = f2_1 - f2_0
                        G4_acc = np.zeros((n_sg, nf1 * q, nf2 * q), dtype=np.float64)
                        for df_p in D_p_store:
                            df_4 = df_p[sg0:sg1].reshape(n_sg, F, q)
                            dl_p = df_4[:, f1_0:f1_1, :].reshape(n_sg, nf1 * q)
                            dr_p = df_4[:, f2_0:f2_1, :].reshape(n_sg, nf2 * q)
                            G4_acc += dl_p[:, :, None] * dr_p[:, None, :]
                        G4_b = G4_acc.reshape(n_sg, nf1, q, nf2, q)
                        c1_sg += np.sum(G4_b * G4_b, axis=(1, 2, 3, 4))
                        c2_sg += np.sum(G4_b * np.swapaxes(G4_b, 2, 4), axis=(1, 2, 3, 4))
                cross_1[sg0:sg1] = c1_sg
                cross_2[sg0:sg1] = c2_sg
        S_htz = np.maximum(diag_part + cross_1 + cross_2, 0.0)
        tr_EV = np.einsum("gii->g", E_V)
        tr_EV2 = np.sum(E_V * E_V, axis=(1, 2))
        num_htz = tr_EV * tr_EV + tr_EV2
        eta_raw = np.where((num_htz > 1e-30) & (S_htz > 1e-30), num_htz / np.maximum(S_htz, 1e-30), 0.0)

        cluster_replicated &= (n_active_cl >= q + 1) & (eta_raw >= float(q) - 1e-5)
        if check_subspace:
            V_pr_g = 0.5 * (V_pr_g + np.swapaxes(V_pr_g, 2, 3))
            ev_pr_g = np.linalg.eigvalsh(V_pr_g)
            ratio_pr = ev_pr_g[:, :, 0] / np.maximum(ev_pr_g[:, :, -1], 1e-30)
            cluster_replicated &= np.max(ratio_pr, axis=0) > 1e-10
        eta_eff = np.where(
            cluster_replicated,
            np.clip(eta_raw, float(q), max(float(q), float(P - 1))),
            float(q),
        )

    cluster_replicated &= valid_gene & within_range

    # Floor V_sand at 1e-6 * V_mod in exact Loewner sense (GL(q)-invariant; exact match at q=1!)
    V_mod_sq, V_mod_ih, _ = _spd_inv_sqrt(V_mod)
    S_wh = np.matmul(np.matmul(V_mod_ih, V_sand), V_mod_ih)
    S_wh = 0.5 * (S_wh + np.swapaxes(S_wh, 1, 2))
    lam_s, U_s = np.linalg.eigh(S_wh)
    lam_s = np.maximum(lam_s, 1e-6)
    T_s = np.matmul(V_mod_sq, U_s)
    V_sand = np.matmul(T_s * lam_s[:, None, :], np.swapaxes(T_s, 1, 2))
    V_sand = 0.5 * (V_sand + np.swapaxes(V_sand, 1, 2))

    # Compact per-gene Poisson covariance matrix V_pois (G, q, q) so pois_vt need not survive across chunks
    sv_max = np.maximum(pois_sv[:, 0:1], 1e-300)
    sv_keep = pois_sv > 1e-14 * sv_max
    inv_sv = np.where(sv_keep, 1.0 / np.maximum(pois_sv, 1e-300), 0.0)
    CV_pois = np.einsum("qf,gkf->gqk", C_block, pois_vt) * inv_sv[:, None, :]
    V_pois = np.matmul(CV_pois, np.swapaxes(CV_pois, 1, 2))
    V_pois = 0.5 * (V_pois + np.swapaxes(V_pois, 1, 2))
    V_pois[:, q_idx, q_idx] = np.maximum(V_pois[:, q_idx, q_idx], 1e-18)

    mean_mu = np.mean(mu, axis=1)
    return {
        "theta_g": theta_g,
        "V_sand": V_sand,
        "V_mod": V_mod,
        "V_pois": V_pois,
        "eta_eff": eta_eff,
        "cluster_replicated": cluster_replicated,
        "mean_mu": mean_mu,
        "max_cl_lev": max_cl_lev,
        "Z_cluster_scores": Z_cluster_scores,
    }


def _compute_v_prior_and_ratio(
    *,
    C_block: np.ndarray,
    X: np.ndarray,
    mu: np.ndarray,
    phi_group: np.ndarray,
    grp_inv: np.ndarray,
    sw_hw: np.ndarray,
    clusters: np.ndarray | None,
    V_sand: np.ndarray,
    V_mod: np.ndarray,
    mean_mu: np.ndarray,
    eb_apply: np.ndarray,
    n_apply: int,
    med_df: float,
    eb_small_n_threshold: float,
    owned: np.ndarray | None = None,
    sample_idx: np.ndarray | None = None,
    vp_chunk_size: int | None = None,
    C_orig_block: np.ndarray | None = None,
    X_raw: np.ndarray | None = None,
    backend: str = "auto",
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute small-N abundance-binned model prior V_prior (chunked to <= 32 MB) and ratio_sm."""
    N, F = X.shape
    q = C_block.shape[0]
    diag_idx = np.arange(F)
    q_idx = np.arange(q)
    V_prior = V_mod.copy()

    if clusters is None and n_apply > 1 and med_df < eb_small_n_threshold:
        abundance = np.log1p(mean_mu[eb_apply])
        bins = min(10, max(1, n_apply // 50))
        edges = np.quantile(abundance, np.arange(1, bins) / bins)
        strata = np.searchsorted(edges, np.log1p(mean_mu))
        use_native_vp = (
            (q == 1)
            and (backend != "python")
            and _native_v_prior_1d_available(backend)
        )
        if use_native_vp:
            c_vp_w = np.ascontiguousarray(C_block[0], dtype=np.float64)
            use_raw_vp = (
                X_raw is not None
                and C_orig_block is not None
                and X_raw.shape == X.shape
                and C_orig_block.shape == C_block.shape
            )
            X_raw_vp = X_raw if use_raw_vp else None
            c_raw_vp = C_orig_block[0] if use_raw_vp else None
            bin_trends = np.empty((bins, phi_group.shape[1]), dtype=np.float64)
            for j in range(bins):
                rows_j = eb_apply & (strata == j)
                if np.any(rows_j):
                    bin_trends[j] = np.median(phi_group[rows_j], axis=0)
            all_rows_idx = np.flatnonzero(eb_apply if owned is None else (eb_apply & owned))
            if all_rows_idx.size > 0:
                bytes_per_row = 8 * N if bins == 1 else 16 * N
                max_rows_nat = max(1, (32 * 1024 * 1024) // max(bytes_per_row, 1))
                vp_chunk_nat = (
                    min(max_rows_nat, max(int(vp_chunk_size), 1))
                    if vp_chunk_size is not None
                    else max_rows_nat
                )
                bin_trends_s = bin_trends[:, grp_inv]
                for rs0 in range(0, all_rows_idx.size, vp_chunk_nat):
                    sub_idx = all_rows_idx[rs0 : rs0 + vp_chunk_nat]
                    mu_sub = mu[sub_idx] if sample_idx is None else mu[sub_idx][:, sample_idx]
                    tr_sub = bin_trends_s[0] if bins == 1 else bin_trends_s[strata[sub_idx]]
                    V_prior[sub_idx, 0, 0] = _eval_v_prior_1d_native(
                        X,
                        mu_sub,
                        sw_hw,
                        tr_sub,
                        c_vp_w,
                        X_raw=X_raw_vp,
                        c_raw=c_raw_vp,
                        n_threads=n_threads,
                        backend=backend,
                    )
        else:
            max_rows_mem = max(1, (32 * 1024 * 1024) // max(8 * (F * F + N * F), 1))
            vp_chunk = (
                min(max_rows_mem, max(int(vp_chunk_size), 1))
                if vp_chunk_size is not None
                else max_rows_mem
            )
            X_c = np.ascontiguousarray(X, dtype=np.float64)
            Xt_c = np.ascontiguousarray(X_c.T)
            for j in range(bins):
                rows = eb_apply & (strata == j)
                if not np.any(rows):
                    continue
                trend = np.median(phi_group[rows], axis=0)
                rows_eval = rows if owned is None else (rows & owned)
                rows_idx = np.flatnonzero(rows_eval)
                if rows_idx.size == 0:
                    continue
                trend_by_sample = trend[grp_inv][None, :]
                for rs0 in range(0, rows_idx.size, vp_chunk):
                    sub_idx = rows_idx[rs0 : rs0 + vp_chunk]
                    mu_sub = mu[sub_idx] if sample_idx is None else mu[sub_idx][:, sample_idx]
                    w_tr = sw_hw[None, :] * mu_sub / (1.0 + trend_by_sample * mu_sub)
                    gram = _weighted_gram_batch(w_tr, X_c, X_c=X_c, Xt_c=Xt_c)
                    gram[:, diag_idx, diag_idx] += 1e-8
                    rhs_c = np.broadcast_to(C_block.T, (sub_idx.size, F, q))
                    try:
                        sol_c = np.linalg.solve(gram, rhs_c)
                    except np.linalg.LinAlgError:
                        sol_c = np.empty((sub_idx.size, F, q), dtype=np.float64)
                        for k_s in range(sub_idx.size):
                            try:
                                sol_c[k_s] = np.linalg.solve(gram[k_s], C_block.T)
                            except np.linalg.LinAlgError:
                                sol_c[k_s] = np.linalg.pinv(gram[k_s]) @ C_block.T
                    Vp_j = np.einsum("qf,gfr->gqr", C_block, sol_c)
                    Vp_j = 0.5 * (Vp_j + np.swapaxes(Vp_j, 1, 2))
                    Vp_j[:, q_idx, q_idx] = np.maximum(Vp_j[:, q_idx, q_idx], 1e-18)
                    V_prior[sub_idx] = Vp_j

    # Generalized variance ratio r_g = tr(V_sand @ V_prior^{-1}) / q (strictly GL(q)-invariant!)
    if owned is not None:
        G = V_mod.shape[0]
        ratio_sm = np.ones(G, dtype=np.float64)
        o_idx = np.flatnonzero(owned)
        if o_idx.size > 0:
            _, V_pr_ih_o, _ = _spd_inv_sqrt(V_prior[o_idx])
            R_mat_o = np.einsum("gij,gjk,gkl->gil", V_pr_ih_o, V_sand[o_idx], V_pr_ih_o)
            R_mat_o = 0.5 * (R_mat_o + np.swapaxes(R_mat_o, 1, 2))
            lam_r_o = np.maximum(np.linalg.eigvalsh(R_mat_o), 1e-18)
            r_o = np.mean(lam_r_o, axis=1)
            if clusters is not None:
                r_o = np.clip(r_o, 1e-4, 1e4)
            ratio_sm[o_idx] = r_o
    else:
        _, V_pr_ih, _ = _spd_inv_sqrt(V_prior)
        R_mat = np.einsum("gij,gjk,gkl->gil", V_pr_ih, V_sand, V_pr_ih)
        R_mat = 0.5 * (R_mat + np.swapaxes(R_mat, 1, 2))
        lam_r = np.maximum(np.linalg.eigvalsh(R_mat), 1e-18)
        ratio_sm = np.mean(lam_r, axis=1)
        if clusters is not None:
            ratio_sm = np.clip(ratio_sm, 1e-4, 1e4)
    return V_prior, ratio_sm


def _build_unclustered_sep_fast_cache(
    *,
    sep_ok_idx: np.ndarray,
    Y_safe: np.ndarray,
    O_safe: np.ndarray,
    off_1d: np.ndarray | None,
    X_work: np.ndarray,
    X_in: np.ndarray,
    beta_work: np.ndarray,
    phi_safe: np.ndarray,
    grp_inv: np.ndarray,
    unit_w_s: np.ndarray,
    c_huber: float,
    eval_blocks: list[tuple[str | int, np.ndarray, np.ndarray]],
    n_threads: int,
    backend: str,
) -> dict[str, Any] | None:
    """Build compact unclustered separated-gene cache (d_s, ql, mvar[G_sep, Q_1d], rw[G_sep, N]) via one OpenMP C++20 pass."""
    c1_w_list: list[np.ndarray] = []
    c1_o_list: list[np.ndarray] = []
    blk_col: dict[int, int] = {}
    for bi, (_, C_blk, C_orig_blk) in enumerate(eval_blocks):
        if C_blk.shape[0] == 1:
            c_norm = float(np.max(np.abs(C_blk[0]))) or 1.0
            blk_col[bi] = len(c1_w_list)
            c1_w_list.append(C_blk[0] / c_norm)
            c1_o_list.append(C_orig_blk[0] / c_norm)
    if not c1_w_list or sep_ok_idx.size == 0:
        return None

    C_w_1d = np.ascontiguousarray(np.vstack(c1_w_list), dtype=np.float64)
    C_o_1d = np.ascontiguousarray(np.vstack(c1_o_list), dtype=np.float64)
    X_raw_arg = X_in if X_in.shape == X_work.shape else None
    C_raw_arg = C_o_1d if X_raw_arg is not None else None

    n_sep = int(sep_ok_idx.size)
    N = int(X_work.shape[0])
    Q_1d = int(C_w_1d.shape[0])
    d_s_arr = np.empty(n_sep, dtype=np.float64)
    ql_arr = np.empty(n_sep, dtype=np.float64)
    mvar_arr = np.empty((n_sep, Q_1d), dtype=np.float64)
    rw_arr = np.empty((n_sep, N), dtype=np.float64)

    chunk_s = max(1, (32 * 1024 * 1024) // max(8 * 10 * N, 1))
    for s0 in range(0, n_sep, chunk_s):
        s1 = min(s0 + chunk_s, n_sep)
        g_sub = sep_ok_idx[s0:s1]
        Y_c = Y_safe[g_sub]
        O_c = off_1d[None, :] if off_1d is not None else O_safe[g_sub]
        B_c = beta_work[g_sub]
        phi_c = phi_safe[g_sub][:, grp_inv]
        mu_c = np.exp(np.clip(O_c + B_c @ X_work.T, -20.0, 40.0))
        den_c = 1.0 + phi_c * mu_c
        sd_c = np.sqrt(mu_c * den_c)
        r_c = (Y_c - mu_c) / sd_c
        if np.isfinite(c_huber):
            a_c, m_c, q2_c, _, _ = _nb_moments_ext_zero_scipy(mu_c, phi_c, c_huber, need_r12=False)
            m_c = np.maximum(m_c, 1e-8)
            vpsi_c = np.maximum(q2_c - a_c * a_c, 1e-12)
            rw_c = unit_w_s[None, :] * np.minimum(1.0, c_huber / np.maximum(np.abs(r_c), 1e-15))
        else:
            m_c = np.ones_like(mu_c)
            vpsi_c = np.ones_like(mu_c)
            rw_c = np.broadcast_to(unit_w_s[None, :], mu_c.shape).copy()
        mu_over_sd = mu_c / sd_c
        w_fish_c = unit_w_s[None, :] * (mu_c / den_c)
        bw_c = unit_w_s[None, :] * (mu_over_sd * mu_over_sd) * m_c
        mw_c = ((unit_w_s[None, :] * mu_over_sd) ** 2) * vpsi_c
        hf_c, mv_c = _eval_sep_fisher_h_native(
            X_work,
            w_fish_c,
            X_raw=X_raw_arg,
            bw=bw_c,
            mw=mw_c,
            contrasts_work=C_w_1d,
            contrasts_raw=C_raw_arg,
            need_h=True,
            n_threads=n_threads,
            backend=backend,
        )
        assert hf_c is not None and mv_c is not None
        ds_c = np.maximum(np.sum(1.0 - hf_c, axis=1), 1.0)
        d_s_arr[s0:s1] = ds_c
        ql_arr[s0:s1] = np.sum(np.minimum(r_c * r_c, _C_DISP * _C_DISP), axis=1) / ds_c
        mvar_arr[s0:s1] = mv_c
        rw_arr[s0:s1] = rw_c

    return {
        "multiplicity": np.ones(N, dtype=np.float64),
        "rho": 1.0,
        "unit_w": unit_w_s,
        "cl_layout": None,
        "per_gene": None,
        "uncl_fast": {
            "sep_idx": sep_ok_idx,
            "d_s": d_s_arr,
            "ql": ql_arr,
            "mvar": mvar_arr,
            "rw": rw_arr,
            "blk_col": blk_col,
        },
        "is_diag_des": False,
        "X_sep": X_work,
        "Q_rot": None,
        "beta_sep": beta_work,
    }


def _evaluate_contrast_block_stage2(
    *,
    C_block: np.ndarray,
    beta_work: np.ndarray,
    Y_safe: np.ndarray,
    O_safe: np.ndarray,
    X: np.ndarray,
    mu: np.ndarray,
    phi_group: np.ndarray,
    grp_inv: np.ndarray,
    clusters: np.ndarray | None,
    cl_inv: np.ndarray | None,
    P: int,
    sw_hw: np.ndarray,
    valid_gene: np.ndarray,
    within_range: np.ndarray,
    is_separated: np.ndarray,
    design_rep: bool,
    L_des: np.ndarray,
    p_lev: np.ndarray,
    c_huber: float,
    eb_small_n_threshold: float,
    eb_mode: str,
    allow_underdispersion: bool,
    invalid_input: np.ndarray,
    # Compact Stage-1 tensors
    theta_g: np.ndarray,
    V_sand: np.ndarray,
    V_mod: np.ndarray,
    V_pois: np.ndarray,
    eta_eff: np.ndarray,
    cluster_replicated: np.ndarray,
    mean_mu: np.ndarray,
    max_cl_lev: np.ndarray,
    Z_cluster_scores: np.ndarray | None = None,
    # Optional global/layout helpers
    r_nb: np.ndarray | None = None,
    icc_per_gene: np.ndarray | None = None,
    sw_hw_base: np.ndarray | None = None,
    fit_converged: np.ndarray | None = None,
    firth_converged: np.ndarray | None = None,
    sep_gene_cache: dict[str, Any] | None = None,
    X_od: np.ndarray | None = None,
    Q_rot: np.ndarray | None = None,
    beta_od: np.ndarray | None = None,
    pool: Any = None,
    owned: np.ndarray | None = None,
    canonical_cl_inv: np.ndarray | None = None,
    precomputed_v_prior: np.ndarray | None = None,
    precomputed_ratio_sm: np.ndarray | None = None,
    sample_idx: np.ndarray | None = None,
    vp_chunk_size: int | None = None,
    cl_layout: dict[str, Any] | None = None,
    C_orig_block: np.ndarray | None = None,
    X_raw: np.ndarray | None = None,
    off_1d: np.ndarray | None = None,
    contrast_pos: int | None = None,
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, Any]:
    """Global Stage 2 on compact `(G, q, q)` Stage-1 tensors: EB moderation, Loewner Poisson floor, HTZ F, and separation recovery."""
    G = beta_work.shape[0]
    N, F = X.shape
    q = C_block.shape[0]

    # Checkpoint 1 (legacy _PopulationFit wrapper compatibility)
    if pool is not None:
        if (
            eb_mode == "matrix_eb"
            and clusters is None
            and Z_cluster_scores is not None
            and canonical_cl_inv is not None
        ):
            Z_canon = np.empty_like(Z_cluster_scores)
            Z_canon[:, canonical_cl_inv, :] = Z_cluster_scores
            Z_cluster_scores = Z_canon
        if eb_mode == "matrix_eb" and Z_cluster_scores is not None:
            (
                V_sand,
                V_mod,
                eta_eff,
                cluster_replicated,
                mean_mu,
                is_separated,
                within_range,
                valid_gene,
                max_cl_lev,
                Z_cluster_scores,
            ) = pool(
                V_sand,
                V_mod,
                eta_eff,
                cluster_replicated,
                mean_mu,
                is_separated,
                within_range,
                valid_gene,
                max_cl_lev,
                Z_cluster_scores,
            )
        else:
            (
                V_sand,
                V_mod,
                eta_eff,
                cluster_replicated,
                mean_mu,
                is_separated,
                within_range,
                valid_gene,
                max_cl_lev,
            ) = pool(
                V_sand,
                V_mod,
                eta_eff,
                cluster_replicated,
                mean_mu,
                is_separated,
                within_range,
                valid_gene,
                max_cl_lev,
            )

    irl_ok = np.ones(G, dtype=bool) if fit_converged is None else fit_converged
    fth_ok = np.ones(G, dtype=bool) if firth_converged is None else firth_converged
    conv_ok = np.where(is_separated, fth_ok, irl_ok)
    eb_apply = valid_gene & cluster_replicated & (~is_separated) & conv_ok
    n_apply = int(np.sum(eb_apply))
    med_df = float(np.median(eta_eff[eb_apply])) if n_apply else float(q)

    if precomputed_v_prior is not None and precomputed_ratio_sm is not None:
        V_prior = precomputed_v_prior
        ratio_sm = precomputed_ratio_sm
        V_pr_sq, V_pr_ih, _ = _spd_inv_sqrt(V_prior)
        R_mat = np.einsum("gij,gjk,gkl->gil", V_pr_ih, V_sand, V_pr_ih)
        R_mat = 0.5 * (R_mat + np.swapaxes(R_mat, 1, 2))
        lam_r, U_r = np.linalg.eigh(R_mat)
        lam_r = np.maximum(lam_r, 1e-18)
    elif pool is None or not pool.cached():
        V_prior, ratio_sm = _compute_v_prior_and_ratio(
            C_block=C_block,
            X=X,
            mu=mu,
            phi_group=phi_group,
            grp_inv=grp_inv,
            sw_hw=sw_hw,
            clusters=clusters,
            V_sand=V_sand,
            V_mod=V_mod,
            mean_mu=mean_mu,
            eb_apply=eb_apply,
            n_apply=n_apply,
            med_df=med_df,
            eb_small_n_threshold=eb_small_n_threshold,
            owned=(owned if pool is not None else None),
            sample_idx=sample_idx,
            vp_chunk_size=vp_chunk_size,
            C_orig_block=C_orig_block,
            X_raw=X_raw,
            backend=backend,
            n_threads=n_threads,
        )
        if pool is not None:
            ratio_sm, V_prior = pool(ratio_sm, V_prior)
        V_pr_sq, V_pr_ih, _ = _spd_inv_sqrt(V_prior)
        R_mat = np.einsum("gij,gjk,gkl->gil", V_pr_ih, V_sand, V_pr_ih)
        R_mat = 0.5 * (R_mat + np.swapaxes(R_mat, 1, 2))
        lam_r, U_r = np.linalg.eigh(R_mat)
        lam_r = np.maximum(lam_r, 1e-18)
    else:
        ratio_sm, V_prior = pool()
        V_pr_sq, V_pr_ih, _ = _spd_inv_sqrt(V_prior)
        R_mat = np.einsum("gij,gjk,gkl->gil", V_pr_ih, V_sand, V_pr_ih)
        R_mat = 0.5 * (R_mat + np.swapaxes(R_mat, 1, 2))
        lam_r, U_r = np.linalg.eigh(R_mat)
        lam_r = np.maximum(lam_r, 1e-18)

    eb_fit = eb_apply.copy()
    if n_apply > 20:
        eb_fit &= (ratio_sm > 1e-3) & (ratio_sm < 1e3)
        if int(np.sum(eb_fit)) < 2:
            eb_fit = eb_apply.copy()

    # Effective arm support per dispersion group (exact huber_nb formula at q=1; GL(q)-invariant for q>=2!)
    K_grp = phi_group.shape[1]
    arm_eff = np.full(K_grp, np.inf, dtype=np.float64)
    asymmetric = False
    if q == 1:
        design_load = L_des[:, 0]
        load_energy = float(design_load @ design_load)
        dl_pos = np.maximum(design_load, 0.0)
        dl_neg = np.maximum(-design_load, 0.0)
        total_pos_e = float(dl_pos @ dl_pos)
        total_neg_e = float(dl_neg @ dl_neg)
        side_thresh = 1e-12 * load_energy
        support = [
            float(a.sum()) ** 2 / float(a @ a)
            for a in (dl_pos, dl_neg)
            if float(a @ a) > side_thresh
        ]
        small_arm = min(support, default=float(N))
        asymmetric = small_arm <= 3.000001 and max(support, default=0.0) > small_arm * (1.5 + 1e-9)
        for k_idx in range(K_grp):
            km = grp_inv == k_idx
            if not np.any(km):
                continue
            dp, dn = dl_pos[km], dl_neg[km]
            ep, en = float(dp @ dp), float(dn @ dn)
            ak = np.inf
            if ep > 0.0 and total_pos_e > side_thresh:
                share = ep / total_pos_e
                ak = min(ak, (float(dp.sum()) ** 2) / (ep * share))
            if en > 0.0 and total_neg_e > side_thresh:
                share = en / total_neg_e
                ak = min(ak, (float(dn.sum()) ** 2) / (en * share))
            arm_eff[k_idx] = ak
        if not np.any(np.isfinite(arm_eff)):
            arm_eff[:] = small_arm
    else:
        sqrt_p = np.sqrt(np.maximum(p_lev, 0.0))
        if K_grp >= 2:
            for k_idx in range(K_grp):
                km = grp_inv == k_idx
                if not np.any(km):
                    continue
                ek = float(np.sum(p_lev[km]))
                if ek > 1e-12 * q:
                    arm_eff[k_idx] = (float(np.sum(sqrt_p[km])) ** 2) / ek
            fin_arms = arm_eff[np.isfinite(arm_eff)]
            small_arm = float(np.min(fin_arms)) if fin_arms.size else float(N) / (q + 1.0)
            if not np.any(np.isfinite(arm_eff)):
                arm_eff[:] = small_arm
            asymmetric = (
                fin_arms.size >= 2
                and small_arm <= 3.000001
                and float(np.max(fin_arms)) > small_arm * (1.5 + 1e-9)
            )
        else:
            p_max = float(np.max(p_lev)) if p_lev.size else 1.0
            eff_tot = (float(np.sum(sqrt_p)) ** 2) / max(float(np.sum(p_lev)), 1e-12)
            small_arm = min(eff_tot / float(q + 1), 1.0 / max(p_max, 1e-12))
            arm_eff[0] = small_arm

    gene_shape = np.full(G, np.inf, dtype=np.float64)
    for k_idx in range(K_grp):
        if np.isfinite(arm_eff[k_idx]):
            gene_shape = np.minimum(gene_shape, arm_eff[k_idx] / np.maximum(phi_group[:, k_idx], 1e-4))
    gene_shape = np.where(np.isfinite(gene_shape), gene_shape, small_arm / 0.1)
    typ_shape = small_arm / 0.1

    V_final = V_sand.copy()
    eta_post = eta_eff.copy()
    eb_ran = False
    eb_d0 = 0.0
    two_sided_eb = eb_mode == "two_sided"
    matrix_eb_active = eb_mode == "matrix_eb"
    matrix_eb_info: dict[str, object] | None = None

    if med_df < eb_small_n_threshold and int(np.sum(eb_fit)) > 1:
        eb_ran = True
        typ_shape = np.inf
        for k_idx in range(K_grp):
            med_phi_k = float(np.median(phi_group[eb_fit, k_idx]))
            if np.isfinite(arm_eff[k_idx]):
                typ_shape = min(typ_shape, arm_eff[k_idx] / max(med_phi_k, 1e-4))
        if not np.isfinite(typ_shape):
            typ_shape = small_arm / 0.1

        if matrix_eb_active:
            meb = matrix_eb_cr2(
                V_sand,
                V_mod,
                eta_eff,
                mean_abundance=mean_mu,
                cluster_scores=Z_cluster_scores,
                eb_mask=eb_apply,
                n_clusters=P if clusters is not None else None,
                max_cluster_leverage=(max_cl_lev if clusters is not None else None),
            )
            V_final[eb_apply] = np.asarray(meb["V_post"], dtype=np.float64)[eb_apply]
            eta_post[eb_apply] = np.asarray(meb["eta_post"], dtype=np.float64)[eb_apply]
            eb_d0 = float(meb["nu0_eff"])
            matrix_eb_info = {
                "nu0_raw": float(meb["nu0_raw"]),
                "nu_max": float(meb["nu_max"]),
                "nu0_eff": float(meb["nu0_eff"]),
                "g_eff": float(meb["g_eff"]),
                "g_eff_star": float(meb["g_eff_star"]),
                "pr_ratio": float(meb["pr_ratio"]),
                "nu0_gene": meb["nu0_gene"],
                "omega0": meb["omega0"],
            }
        else:
            eb_d0_chi, eb_prior_ratio, _ = _smyth_eb_parameters_pure(
                ratio_sm[eb_fit], float(q) * eta_eff[eb_fit], 0.01, 100.0
            )
            eb_d0 = eb_d0_chi / float(q)
            prior_ratio = np.full(G, eb_prior_ratio, dtype=np.float64)
            if clusters is not None:
                n_bins = min(10, max(1, int(np.sum(eb_fit)) // 50))
                edges = np.quantile(mean_mu[eb_fit], np.arange(1, n_bins) / n_bins)
                strata = np.searchsorted(edges, mean_mu)
                for j in range(n_bins):
                    train = eb_fit & (strata == j)
                    if int(np.sum(train)) >= 2:
                        prior_ratio[strata == j] = _smyth_eb_parameters_pure(
                            ratio_sm[train], float(q) * eta_eff[train]
                        )[1]

            if two_sided_eb:
                prior_df = min(eb_d0, 50.0)
                lam_post = (eta_eff[:, None] * lam_r + prior_df * prior_ratio[:, None]) / (
                    eta_eff[:, None] + prior_df
                )
                lam_fin = lam_post
                eta_post[eb_apply] = eta_eff[eb_apply] + prior_df
            elif clusters is not None:
                prior_df = min(eb_d0, 50.0, typ_shape)
                weight = np.minimum(eta_eff, prior_df)
                lam_post = (eta_eff[:, None] * lam_r + weight[:, None] * prior_ratio[:, None]) / (
                    eta_eff[:, None] + weight[:, None]
                )
                lam_fin = np.maximum(lam_r, lam_post)
            else:
                prior_df = min(eb_d0, 50.0, 4.0 + 3.0 * typ_shape)
                limited = (small_arm <= 3.000001) | (eta_eff < small_arm - 1.0 - 1e-6)
                cap_gene = np.minimum(prior_df, 4.0 + 3.0 * gene_shape)
                weight = np.where(limited, np.minimum(1.0, cap_gene), cap_gene)
                lam_post = (eta_eff[:, None] * lam_r + weight[:, None] * prior_ratio[:, None]) / (
                    eta_eff[:, None] + weight[:, None]
                )
                lam_fin = np.maximum(lam_r, lam_post)
                min_ratio = np.min(lam_post / np.maximum(lam_r, 1e-18), axis=1)
                effective = np.where(
                    np.all(lam_post >= lam_r, axis=1),
                    weight,
                    np.minimum(weight, eta_eff * min_ratio),
                )
                shape_eff = np.minimum(gene_shape, typ_shape)
                eta_post[eb_apply] += np.minimum(effective, 4.0 + 3.0 * shape_eff)[eb_apply]
                if asymmetric:
                    eta_post[eb_apply] = np.minimum(
                        eta_post[eb_apply], np.maximum(eta_eff[eb_apply], small_arm)
                    )

            T_eb = np.matmul(V_pr_sq, U_r)
            V_eb = np.matmul(T_eb * lam_fin[:, None, :], np.swapaxes(T_eb, 1, 2))
            V_eb = 0.5 * (V_eb + np.swapaxes(V_eb, 1, 2))
            V_final[eb_apply] = V_eb[eb_apply]

    # Exact Loewner Poisson covariance floor (uses compact precomputed V_pois!)
    alpha_floor = 0.05 if allow_underdispersion else 1.0
    F_floor = alpha_floor * V_pois
    F_sq, F_ih, _ = _spd_inv_sqrt(F_floor)
    V_in_F = np.matmul(np.matmul(F_ih, V_final), F_ih)
    V_in_F = 0.5 * (V_in_F + np.swapaxes(V_in_F, 1, 2))
    gam_f, U_f = np.linalg.eigh(V_in_F)
    gam_f = np.maximum(gam_f, 1.0)
    T_f = np.matmul(F_sq, U_f)
    V_final = np.matmul(T_f * gam_f[:, None, :], np.swapaxes(T_f, 1, 2))
    V_final = 0.5 * (V_final + np.swapaxes(V_final, 1, 2))

    # Log-Gamma excess-kurtosis bound (clusters is None, matching huber_nb.py!)
    if clusters is None:
        ref_20 = 20.0 * float(_trigamma_np(20.0))
        use_kurtosis_bound = eb_ran or (n_apply > 1 and med_df >= 20.0)
        if not (two_sided_eb and eb_ran):
            if use_kurtosis_bound:
                shape = np.maximum(np.minimum(gene_shape, typ_shape) if eb_ran else gene_shape, 0.25)
                small = shape < 20.0
                if np.any(small):
                    k = shape[small]
                    scale_k = np.maximum(1.0, k * _trigamma_np(k) / ref_20)
                    V_final[small] *= scale_k[:, None, None]
                    eta_post[small] = np.minimum(eta_post[small], np.maximum(float(q), 4.0 + 3.0 * k))
            else:
                cv2 = np.zeros(G, dtype=np.float64)
                for k_idx in range(K_grp):
                    km = grp_inv == k_idx
                    if np.any(km) and np.isfinite(arm_eff[k_idx]) and arm_eff[k_idx] > 0.0:
                        mu_k = (
                            np.mean(mu[:, km], axis=1)
                            if sample_idx is None
                            else np.mean(mu[:, sample_idx[km]], axis=1)
                        )
                        w_k = small_arm / arm_eff[k_idx]
                        cv2 = np.maximum(cv2, w_k * (1.0 / np.maximum(mu_k, 1e-4) + phi_group[:, k_idx]))
                shape = np.maximum(max(small_arm - 1.0, 1.0) / np.maximum(cv2, 1e-4), 0.25)
                small = shape < 20.0
                if np.any(small):
                    k = shape[small]
                    scale_k = np.maximum(1.0, k * _trigamma_np(k) / ref_20)
                    V_final[small] *= scale_k[:, None, None]
                    eta_post[small] = np.minimum(eta_post[small], np.maximum(float(q), k))

    # Exact HTZ Hotelling T^2 -> F(q, eta_post - q + 1)
    Vf_eig, Vf_U = np.linalg.eigh(V_final)
    Vf_eig_safe = np.maximum(Vf_eig, 1e-18)
    proj_th = np.einsum("gik,gi->gk", Vf_U, theta_g)
    T2 = np.sum((proj_th * proj_th) / Vf_eig_safe, axis=1)

    df2 = eta_post - float(q) + 1.0
    testable = (
        valid_gene
        & cluster_replicated
        & conv_ok
        & np.isfinite(eta_post)
        & (df2 >= 1.0 - 1e-5)
        & np.isfinite(T2)
    )
    df2_safe = np.where(testable, np.maximum(df2, 1.0), 1.0)
    eta_safe = np.where(testable, np.maximum(eta_post, float(q)), float(q))

    F_stat = np.where(testable, (df2_safe / (eta_safe * float(q))) * T2, 0.0)
    p_omnibus = np.ones(G, dtype=np.float64)
    t_idx = np.flatnonzero(testable)
    if t_idx.size > 0:
        p_omnibus[t_idx] = np.asarray(
            f_sf(F_stat[t_idx], float(q), df2_safe[t_idx]), dtype=np.float64
        )

    # Exact q = 1 separation-specific profile deviance recovery (matches huber_nb.py, zero SciPy!)
    sep_all_mask = is_separated & valid_gene & conv_ok
    if q == 1 and np.any(sep_all_mask):
        c_vec = C_block[0]
        c_vec_norm = float(np.max(np.abs(c_vec))) or 1.0
        c_unit = c_vec / c_vec_norm
        use_raw_sep = (
            X_raw is not None
            and C_orig_block is not None
            and X_raw.shape == X.shape
            and C_orig_block.shape == C_block.shape
        )
        X_raw_sep = X_raw if use_raw_sep else None
        c_raw_unit = (C_orig_block[0] / c_vec_norm) if use_raw_sep else None
        nonsep = valid_gene & irl_ok & (~is_separated)
        med_all_phi = float(np.median(phi_group[nonsep])) if np.any(nonsep) else 0.1
        group_prior = (
            np.median(phi_group[nonsep], axis=0)
            if np.any(nonsep)
            else np.full(K_grp, med_all_phi, dtype=np.float64)
        )
        typical_phi_k = np.zeros(K_grp, dtype=np.float64)
        if eb_ran and np.any(eb_fit):
            for k_idx in range(K_grp):
                typical_phi_k[k_idx] = float(np.median(phi_group[eb_fit, k_idx]))

        multiplicity = np.ones(N, dtype=np.float64)
        rho = 1.0
        cl_layout_sep: dict[str, Any] | None = None
        per_gene_sep: dict[int, tuple[Any, ...]] | None = None
        uncl_fast: dict[str, Any] | None = None
        if sep_gene_cache is not None:
            multiplicity = sep_gene_cache["multiplicity"]
            rho = float(sep_gene_cache["rho"])
            unit_w = sep_gene_cache["unit_w"]
            cl_layout_sep = sep_gene_cache["cl_layout"]
            per_gene_sep = sep_gene_cache.get("per_gene")
            uncl_fast = sep_gene_cache.get("uncl_fast")
            is_diag_des = bool(sep_gene_cache["is_diag_des"])
            X_sep_use = sep_gene_cache["X_sep"]
            Q_rot_sep = sep_gene_cache["Q_rot"]
            beta_sep_use = sep_gene_cache["beta_sep"]
            c_sep_use = (Q_rot_sep @ c_unit) if Q_rot_sep is not None else c_unit
        else:
            if clusters is not None and cl_inv is not None:
                multiplicity = np.bincount(cl_inv)[cl_inv].astype(np.float64)
                if pool is None and np.any(nonsep):
                    if icc_per_gene is not None:
                        icc_num, icc_den = np.sum(icc_per_gene[nonsep], axis=0)
                        rho = float(np.clip(icc_num / icc_den, 0.0, 1.0)) if icc_den > 0.0 else 1.0
                    elif r_nb is not None:
                        resid_clip = np.clip(r_nb[nonsep], -_C_DISP, _C_DISP)
                        rho = _donor_icc(X, resid_clip, cl_inv, np.bincount(cl_inv))
                cl_layout_sep = (
                    cl_layout if cl_layout is not None else _build_cluster_csr_layout(cl_inv, P, F)
                )
            unit_w = (sw_hw if sw_hw_base is None else sw_hw_base) / multiplicity
            if X_od is not None and Q_rot is not None and beta_od is not None:
                X_sep_use = X_od
                c_sep_use = Q_rot @ c_unit
                beta_sep_use = beta_od
                is_diag_des = True
            else:
                X_sep_use = X
                c_sep_use = c_unit
                beta_sep_use = beta_work
                is_diag_des = bool(np.all(np.count_nonzero(X, axis=1) <= 1))

        # Checkpoint 3 (per-gene exact-copy pooling): pool within-donor ICC across clustered layouts
        if pool is not None:
            if not pool.cached():
                icc_sep = np.zeros((G, 2), dtype=np.float64)
                if clusters is not None and cl_inv is not None:
                    train_icc = nonsep if owned is None else (nonsep & owned)
                    if np.any(train_icc):
                        if icc_per_gene is not None:
                            icc_sep[train_icc] = icc_per_gene[train_icc]
                        elif r_nb is not None:
                            resid_clip = np.clip(r_nb[train_icc], -_C_DISP, _C_DISP)
                            icc_sep[train_icc] = _donor_icc(
                                X, resid_clip, cl_inv, np.bincount(cl_inv), per_gene=True
                            )
                (icc_sep,) = pool(icc_sep)
            else:
                (icc_sep,) = pool()
            icc_num, icc_den = np.sum(icc_sep, axis=0)
            rho = float(np.clip(icc_num / icc_den, 0.0, 1.0)) if icc_den > 0.0 else 1.0
        elif owned is not None and icc_per_gene is not None:
            icc_num, icc_den = np.sum(icc_per_gene[nonsep], axis=0)
            rho = float(np.clip(icc_num / icc_den, 0.0, 1.0)) if icc_den > 0.0 else 1.0

        ref_20_sep = 20.0 * float(_trigamma_np(20.0))
        sep_eval_mask = sep_all_mask if owned is None else (sep_all_mask & owned)
        sep_ok_idx = np.flatnonzero(sep_eval_mask)

        use_native_sep = (
            (not is_diag_des)
            and (backend != "python")
            and _native_sep_helpers_available(backend)
        )
        use_uncl_fast = (
            clusters is None
            and uncl_fast is not None
            and contrast_pos is not None
            and contrast_pos in uncl_fast["blk_col"]
            and (not is_diag_des)
        )

        if use_uncl_fast and sep_ok_idx.size > 0:
            assert uncl_fast is not None and contrast_pos is not None
            ok_range = within_range[sep_ok_idx] if design_rep else np.zeros(sep_ok_idx.size, dtype=bool)
            bad_g = sep_ok_idx[~ok_range]
            if bad_g.size > 0:
                testable[bad_g] = False
                F_stat[bad_g] = 0.0
                df2_safe[bad_g] = 1.0
                eta_safe[bad_g] = 1.0
                p_omnibus[bad_g] = 1.0
            rep_g_arr = sep_ok_idx[ok_range]
            if rep_g_arr.size > 0:
                uf_idx = uncl_fast["sep_idx"]
                uf_pos = np.searchsorted(uf_idx, rep_g_arr)
                col_c = uncl_fast["blk_col"][contrast_pos]
                d_s_v = uncl_fast["d_s"][uf_pos]
                ql_v = uncl_fast["ql"][uf_pos]
                mvar_v = uncl_fast["mvar"][uf_pos, col_c]

                d0_s = min(eb_d0, 50.0) if (eb_ran and small_arm > 3.000001) else 0.0
                var_v = mvar_v * np.maximum(1.0, (d_s_v * ql_v + d0_s) / (d_s_v + d0_s))
                if asymmetric:
                    df_sep_v = np.full(rep_g_arr.size, max(1.0, small_arm - 1.0), dtype=np.float64)
                else:
                    df_sep_v = d_s_v + d0_s

                k_sh_v = np.full(rep_g_arr.size, np.inf, dtype=np.float64)
                for k_idx in range(K_grp):
                    if np.isfinite(arm_eff[k_idx]):
                        typ_k = float(typical_phi_k[k_idx]) if eb_ran else 0.0
                        ph_b = np.maximum(np.maximum(phi_group[rep_g_arr, k_idx], typ_k), 1e-4)
                        k_sh_v = np.minimum(k_sh_v, float(arm_eff[k_idx]) / ph_b)
                small_k = np.isfinite(k_sh_v) & (k_sh_v < 20.0)
                if np.any(small_k):
                    ks_sub = k_sh_v[small_k]
                    var_v[small_k] *= np.maximum(1.0, ks_sub * _trigamma_np(ks_sub) / ref_20_sep)
                    df_sep_v[small_k] = np.minimum(df_sep_v[small_k], np.maximum(1.0, ks_sub))

                design_load = L_des[:, 0]
                load_energy = float(design_load @ design_load)
                side_list = [
                    s_arr
                    for s_arr in (np.maximum(design_load, 0.0), np.maximum(-design_load, 0.0))
                    if float(s_arr @ s_arr) > 1e-12 * load_energy
                ]
                slab_sz = 2048
                for r0 in range(0, rep_g_arr.size, slab_sz):
                    r1 = min(r0 + slab_sz, rep_g_arr.size)
                    g_sl = rep_g_arr[r0:r1]
                    p_sl = uf_pos[r0:r1]
                    Y_sl = Y_safe[g_sl] if sample_idx is None else Y_safe[g_sl][:, sample_idx]
                    if off_1d is not None:
                        O_sl_null = off_1d
                        O_sl_2d: np.ndarray | None = None
                    else:
                        O_sl_2d = O_safe[g_sl] if sample_idx is None else O_safe[g_sl][:, sample_idx]
                        O_sl_null = O_sl_2d
                    phi_sl = phi_group[g_sl][:, grp_inv]
                    B_sl = beta_sep_use[g_sl]
                    rw_sl = uncl_fast["rw"][p_sl]

                    if use_native_sep:
                        mu0_sl, nc_sl = _eval_sep_null_1d_native(
                            X_sep_use,
                            c_sep_use,
                            Y_sl,
                            O_sl_null,
                            phi_sl,
                            B_sl,
                            rw_sl,
                            X_raw=X_raw_sep,
                            c_raw=c_raw_unit,
                            n_threads=n_threads,
                            backend=backend,
                        )
                    else:
                        mu0_sl = np.empty((g_sl.size, N), dtype=np.float64)
                        nc_sl = np.zeros(g_sl.size, dtype=bool)
                        for li in range(g_sl.size):
                            o_row = off_1d if off_1d is not None else O_sl_2d[li]  # type: ignore[index]
                            mu0_sl[li], nc_sl[li] = _separation_null(
                                X_sep_use, c_sep_use, o_row, Y_sl[li], phi_sl[li], B_sl[li], rw_sl[li],
                                _is_diag_design=False,
                            )

                    fail_sl = g_sl[~nc_sl]
                    if fail_sl.size > 0:
                        testable[fail_sl] = False
                        F_stat[fail_sl] = 0.0
                        df2_safe[fail_sl] = 1.0
                        eta_safe[fail_sl] = 1.0
                        p_omnibus[fail_sl] = 1.0

                    ok_loc = np.flatnonzero(nc_sl)
                    if ok_loc.size == 0:
                        continue
                    g_ok = g_sl[ok_loc]
                    Y_ok = Y_sl[ok_loc]
                    phi_ok = phi_sl[ok_loc]
                    mu0_ok = mu0_sl[ok_loc]
                    rw_ok = rw_sl[ok_loc]
                    if off_1d is not None:
                        mu_ok = np.exp(np.clip(off_1d[None, :] + B_sl[ok_loc] @ X_sep_use.T, -20.0, 40.0))
                    else:
                        assert O_sl_2d is not None
                        mu_ok = np.exp(np.clip(O_sl_2d[ok_loc] + B_sl[ok_loc] @ X_sep_use.T, -20.0, 40.0))

                    change_ok = 2.0 * (
                        Y_ok * np.log(mu_ok / mu0_ok)
                        - (Y_ok + 1.0 / phi_ok) * np.log1p(phi_ok * (mu_ok - mu0_ok) / (1.0 + phi_ok * mu0_ok))
                    )
                    dev_ok = np.maximum(np.sum(rw_ok * change_ok, axis=1), 0.0)

                    eff_arm_ok = np.full(ok_loc.size, small_arm, dtype=np.float64)
                    for s_arr in side_list:
                        lw = rw_ok * s_arr[None, :]
                        lw_sum = np.sum(lw, axis=1)
                        lw_sq = np.sum(lw * lw, axis=1)
                        eff_arm_ok = np.minimum(eff_arm_ok, (lw_sum * lw_sum) / np.maximum(lw_sq, 1e-30))
                    arm_ratio_ok = (eff_arm_ok / small_arm) if small_arm > 0.0 else np.ones(ok_loc.size, dtype=np.float64)

                    shape_sep_ok = np.full(ok_loc.size, np.inf, dtype=np.float64)
                    for k_idx in range(K_grp):
                        if np.isfinite(arm_eff[k_idx]):
                            pb_ok = np.maximum(np.maximum(float(group_prior[k_idx]), phi_group[g_ok, k_idx]), 1e-4)
                            shape_sep_ok = np.minimum(shape_sep_ok, (arm_ratio_ok * float(arm_eff[k_idx])) / pb_ok)

                    df_ok = df_sep_v[r0:r1][ok_loc].copy()
                    fin_sh = np.isfinite(shape_sep_ok)
                    if np.any(fin_sh):
                        df_ok[fin_sh] = np.minimum(df_ok[fin_sh], np.maximum(1.0, shape_sep_ok[fin_sh]))
                    df_ok = np.maximum(df_ok, 1.0)

                    mvar_ok = mvar_v[r0:r1][ok_loc]
                    var_ok = var_v[r0:r1][ok_loc]
                    F_ok = np.maximum(dev_ok * mvar_ok / np.maximum(var_ok, 1e-18), 0.0)
                    p_ok = np.asarray(f_sf(F_ok, 1.0, df_ok), dtype=np.float64)

                    var_sc_ok = var_ok * (c_vec_norm * c_vec_norm)
                    th_ok = theta_g[g_ok, 0]
                    nz_f = (F_ok >= 1e-24) & (th_ok != 0.0)
                    if np.any(nz_f):
                        var_sc_ok[nz_f] = np.maximum(var_sc_ok[nz_f], (th_ok[nz_f] * th_ok[nz_f]) / F_ok[nz_f])

                    testable[g_ok] = True
                    F_stat[g_ok] = F_ok
                    df2_safe[g_ok] = df_ok
                    eta_safe[g_ok] = df_ok
                    p_omnibus[g_ok] = p_ok
                    V_final[g_ok, 0, 0] = var_sc_ok
        else:
            X_sep_sq = (X_sep_use * X_sep_use) if is_diag_des else None
            uncached_map: dict[int, int] = {}
            hf_u_all: np.ndarray | None = None
            mvar_u_all: np.ndarray | None = None
            mvar_c_map: dict[int, float] = {}
            if sep_ok_idx.size > 0:
                uncached_list = [
                    int(g) for g in sep_ok_idx if (per_gene_sep is None or int(g) not in per_gene_sep)
                ]
                if uncached_list:
                    u_idx = np.asarray(uncached_list, dtype=np.int64)
                    Y_u_s = Y_safe[u_idx] if sample_idx is None else Y_safe[u_idx][:, sample_idx]
                    if off_1d is not None:
                        O_u_s = off_1d[None, :]
                    else:
                        O_u_s = O_safe[u_idx] if sample_idx is None else O_safe[u_idx][:, sample_idx]
                    B_u_s = beta_sep_use[u_idx]
                    phi_u_s = phi_group[u_idx][:, grp_inv]
                    mu_u_s = np.exp(np.clip(O_u_s + B_u_s @ X_sep_use.T, -20.0, 40.0))
                    den_u_s = 1.0 + phi_u_s * mu_u_s
                    sd_u_s = np.sqrt(mu_u_s * den_u_s)
                    r_u_s = (Y_u_s - mu_u_s) / sd_u_s
                    if np.isfinite(c_huber):
                        a_u_s, m_u_s, q2_u_s, _, _ = _nb_moments_ext_zero_scipy(
                            mu_u_s, phi_u_s, c_huber, need_r12=False
                        )
                        psi_u_s = np.clip(r_u_s, -c_huber, c_huber) - a_u_s
                        m_u_s = np.maximum(m_u_s, 1e-8)
                        vpsi_u_s = np.maximum(q2_u_s - a_u_s * a_u_s, 1e-12)
                        rw_u_s = unit_w[None, :] * np.minimum(1.0, c_huber / np.maximum(np.abs(r_u_s), 1e-15))
                    else:
                        psi_u_s = r_u_s
                        m_u_s = np.ones_like(mu_u_s)
                        vpsi_u_s = np.ones_like(mu_u_s)
                        rw_u_s = np.broadcast_to(unit_w[None, :], mu_u_s.shape).copy()
                    bw_u_s = unit_w[None, :] * ((mu_u_s / sd_u_s) ** 2) * m_u_s
                    mw_u_s = multiplicity[None, :] * ((unit_w[None, :] * mu_u_s / sd_u_s) ** 2) * vpsi_u_s
                    sc_u_s = unit_w[None, :] * (mu_u_s / sd_u_s) * psi_u_s
                    uncached_map = {g_val: pos_i for pos_i, g_val in enumerate(uncached_list)}
                    if clusters is None and use_native_sep:
                        n_u = u_idx.size
                        w_fish_u = unit_w[None, :] * (mu_u_s / den_u_s)
                        hf_u_all = np.empty((n_u, N), dtype=np.float64)
                        mvar_u_all = np.empty(n_u, dtype=np.float64)
                        ch_u = max(1, (32 * 1024 * 1024) // max(8 * 4 * N, 1))
                        for u0 in range(0, n_u, ch_u):
                            u1 = min(u0 + ch_u, n_u)
                            hf_c, mv_c = _eval_sep_fisher_h_native(
                                X_sep_use,
                                w_fish_u[u0:u1],
                                X_raw=X_raw_sep,
                                bw=bw_u_s[u0:u1],
                                mw=mw_u_s[u0:u1],
                                contrasts_work=c_sep_use,
                                contrasts_raw=c_raw_unit,
                                need_h=True,
                                n_threads=n_threads,
                                backend=backend,
                            )
                            assert hf_c is not None and mv_c is not None
                            hf_u_all[u0:u1] = hf_c
                            mvar_u_all[u0:u1] = mv_c
                if clusters is None and use_native_sep and per_gene_sep is not None and design_rep:
                    cached_g_list = [
                        int(g) for g in sep_ok_idx if int(g) in per_gene_sep and within_range[int(g)]
                    ]
                    if cached_g_list:
                        n_c = len(cached_g_list)
                        ch_c = max(1, (32 * 1024 * 1024) // max(8 * 4 * N, 1))
                        for c0 in range(0, n_c, ch_c):
                            c1 = min(c0 + ch_c, n_c)
                            g_sl_c = cached_g_list[c0:c1]
                            bw_sl_c = np.stack([per_gene_sep[g_v][4] for g_v in g_sl_c], axis=0)
                            mw_sl_c = np.stack([per_gene_sep[g_v][5] for g_v in g_sl_c], axis=0)
                            _, mv_sl_c = _eval_sep_fisher_h_native(
                                X_sep_use,
                                None,
                                X_raw=X_raw_sep,
                                bw=bw_sl_c,
                                mw=mw_sl_c,
                                contrasts_work=c_sep_use,
                                contrasts_raw=c_raw_unit,
                                need_h=False,
                                n_threads=n_threads,
                                backend=backend,
                            )
                            assert mv_sl_c is not None
                            for ci, g_v in enumerate(g_sl_c):
                                mvar_c_map[g_v] = float(mv_sl_c[ci])

            rep_records: list[tuple[int, np.ndarray, np.ndarray, float, float, float, np.ndarray, np.ndarray, np.ndarray]] = []
            for g_np in sep_ok_idx:
                g = int(g_np)
                if not (design_rep and within_range[g]):
                    testable[g] = False
                    F_stat[g] = 0.0
                    df2_safe[g] = 1.0
                    eta_safe[g] = 1.0
                    p_omnibus[g] = 1.0
                    continue
                if per_gene_sep is not None and g in per_gene_sep:
                    phi_f, mu_f, h_f, r, bw, mw, score, robust_w, cr2_g_cache = per_gene_sep[g]
                    ui = -1
                else:
                    ui = uncached_map[g]
                    phi_f = phi_u_s[ui]
                    mu_f = mu_u_s[ui]
                    r = r_u_s[ui]
                    bw = bw_u_s[ui]
                    mw = mw_u_s[ui]
                    score = sc_u_s[ui]
                    robust_w = rw_u_s[ui]
                    if clusters is not None and cl_inv is not None:
                        h_f = None
                    elif hf_u_all is not None:
                        h_f = hf_u_all[ui]
                    else:
                        w_fish = unit_w * (mu_f / den_u_s[ui])
                        if is_diag_des:
                            assert X_sep_sq is not None
                            hd = w_fish @ X_sep_sq
                            abs_hd = np.abs(hd)
                            dm = float(np.max(abs_hd)) if abs_hd.size else 0.0
                            keep_hd = abs_hd > 1e-12 * dm
                            bd = np.where(keep_hd, 1.0 / np.where(keep_hd, hd, 1.0), 0.0)
                            h_f = np.clip(w_fish * (X_sep_sq @ bd), 0.0, 1.0)
                        else:
                            H_fish = (X_sep_use.T * w_fish[None, :]) @ X_sep_use
                            B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
                            h_f = np.clip(w_fish * np.sum((X_sep_use @ B_fish) * X_sep_use, axis=1), 0.0, 1.0)
                    cr2_g_cache = None

                if clusters is not None and cl_inv is not None:
                    if cr2_g_cache is not None:
                        rep, vcr, mvar, df_sep = _cr2_single_gene_firth_from_cache(
                            X_sep_use, c_sep_use, mw, cr2_g_cache
                        )
                    else:
                        rep, vcr, mvar, df_sep = _cr2_single_gene_firth(
                            X_sep_use, c_sep_use, cl_inv, P, bw, score, mw,
                            cl_layout=cl_layout_sep, need_var=True, is_diag_X=is_diag_des,
                        )
                    variance = max(vcr, mvar)
                else:
                    rep = True
                    if ui >= 0 and mvar_u_all is not None:
                        mvar = float(mvar_u_all[ui])
                    elif g in mvar_c_map:
                        mvar = mvar_c_map[g]
                    else:
                        if is_diag_des:
                            assert X_sep_sq is not None
                            v_sol = c_sep_use / ((bw @ X_sep_sq) + 1e-8)
                        else:
                            v_sol = np.linalg.solve((X_sep_use.T * bw) @ X_sep_use + 1e-8 * np.eye(F), c_sep_use)
                        mvar = max(float(np.sum(mw * ((X_sep_use @ v_sol) ** 2))), 1e-18)
                    assert h_f is not None
                    d_s = max(float(np.sum(1.0 - h_f)), 1.0)
                    ql = float(np.sum(np.minimum(r * r, _C_DISP * _C_DISP))) / d_s
                    d0_s = min(eb_d0, 50.0) if (eb_ran and small_arm > 3.000001) else 0.0
                    variance = mvar * max(1.0, (d_s * ql + d0_s) / (d_s + d0_s))
                    df_sep = max(1.0, small_arm - 1.0) if asymmetric else (d_s + d0_s)

                    k_sh = np.inf
                    for k_idx in range(K_grp):
                        if np.isfinite(arm_eff[k_idx]):
                            ph_b = max(
                                float(phi_group[g, k_idx]),
                                float(typical_phi_k[k_idx]) if eb_ran else 0.0,
                                1e-4,
                            )
                            k_sh = min(k_sh, float(arm_eff[k_idx]) / ph_b)
                    if np.isfinite(k_sh) and k_sh < 20.0:
                        variance *= max(1.0, k_sh * float(_trigamma_np(k_sh)) / ref_20_sep)
                        df_sep = min(df_sep, max(1.0, k_sh))

                if not rep:
                    testable[g] = False
                    F_stat[g] = 0.0
                    df2_safe[g] = 1.0
                    eta_safe[g] = 1.0
                    p_omnibus[g] = 1.0
                    continue
                rep_records.append((g, phi_f, mu_f, mvar, variance, df_sep, robust_w, score, mw))

            if rep_records:
                n_rep_sep = len(rep_records)
                rep_g_arr = np.array([rec[0] for rec in rep_records], dtype=np.int64)
                if is_diag_des:
                    O_rep_s = O_safe[rep_g_arr] if sample_idx is None else O_safe[rep_g_arr][:, sample_idx]
                    Y_rep_s = Y_safe[rep_g_arr] if sample_idx is None else Y_safe[rep_g_arr][:, sample_idx]
                    phi_rep_s = np.stack([rec[1] for rec in rep_records], axis=0)
                    B_rep_s = beta_sep_use[rep_g_arr]
                    rw_rep_s = np.stack([rec[6] for rec in rep_records], axis=0)
                    mu0_all, null_conv_all = _separation_null_diag_batch(
                        X_sep_use, c_sep_use, O_rep_s, Y_rep_s, phi_rep_s, B_rep_s, rw_rep_s
                    )
                elif use_native_sep:
                    mu0_all = np.empty((n_rep_sep, N), dtype=np.float64)
                    null_conv_all = np.zeros(n_rep_sep, dtype=bool)
                    slab_sz = 2048
                    for r0 in range(0, n_rep_sep, slab_sz):
                        r1 = min(r0 + slab_sz, n_rep_sep)
                        g_sl = rep_g_arr[r0:r1]
                        Y_sl = Y_safe[g_sl] if sample_idx is None else Y_safe[g_sl][:, sample_idx]
                        if off_1d is not None:
                            O_sl = off_1d
                        else:
                            O_sl = O_safe[g_sl] if sample_idx is None else O_safe[g_sl][:, sample_idx]
                        phi_sl = np.stack([rep_records[i][1] for i in range(r0, r1)], axis=0)
                        B_sl = beta_sep_use[g_sl]
                        rw_sl = np.stack([rep_records[i][6] for i in range(r0, r1)], axis=0)
                        mu0_sl, nc_sl = _eval_sep_null_1d_native(
                            X_sep_use,
                            c_sep_use,
                            Y_sl,
                            O_sl,
                            phi_sl,
                            B_sl,
                            rw_sl,
                            X_raw=X_raw_sep,
                            c_raw=c_raw_unit,
                            n_threads=n_threads,
                            backend=backend,
                        )
                        mu0_all[r0:r1] = mu0_sl
                        null_conv_all[r0:r1] = nc_sl
                else:
                    mu0_all = np.empty((n_rep_sep, N), dtype=np.float64)
                    null_conv_all = np.zeros(n_rep_sep, dtype=bool)
                    for loc_r, rec in enumerate(rep_records):
                        g = rec[0]
                        o_g = O_safe[g] if sample_idx is None else O_safe[g, sample_idx]
                        y_g = Y_safe[g] if sample_idx is None else Y_safe[g, sample_idx]
                        mu0_r, nc_r = _separation_null(
                            X_sep_use, c_sep_use, o_g, y_g, rec[1], beta_sep_use[g], rec[6],
                            _is_diag_design=False,
                        )
                        mu0_all[loc_r] = mu0_r
                        null_conv_all[loc_r] = nc_r

                slope0_all: np.ndarray | None = None
                if clusters is not None and cl_inv is not None and np.any(null_conv_all):
                    if np.isfinite(c_huber):
                        ok_nc = np.flatnonzero(null_conv_all)
                        phi_ok_s = np.stack([rep_records[i][1] for i in ok_nc], axis=0)
                        slope0_all = np.ones((n_rep_sep, N), dtype=np.float64)
                        slope0_all[ok_nc] = np.maximum(
                            _nb_moments_ext_zero_scipy(mu0_all[ok_nc], phi_ok_s, c_huber, need_r12=False)[1],
                            1e-8,
                        )
                    else:
                        slope0_all = np.ones((n_rep_sep, N), dtype=np.float64)

                deff = 1.0 + (multiplicity - 1.0) * rho
                mult_over_deff = multiplicity / deff

                for loc_r, (g, phi_f, mu_f, mvar, variance, df_sep, robust_w, score, mw) in enumerate(rep_records):
                    if not bool(null_conv_all[loc_r]):
                        testable[g] = False
                        F_stat[g] = 0.0
                        df2_safe[g] = 1.0
                        eta_safe[g] = 1.0
                        p_omnibus[g] = 1.0
                        continue
                    y_g = Y_safe[g] if sample_idx is None else Y_safe[g, sample_idx]
                    mu0 = mu0_all[loc_r]
                    change = 2.0 * (
                        y_g * np.log(mu_f / mu0)
                        - (y_g + 1.0 / phi_f) * np.log1p(phi_f * (mu_f - mu0) / (1.0 + phi_f * mu0))
                    )
                    dev = max(float(np.sum(robust_w * mult_over_deff * change)), 0.0)

                    if clusters is not None and cl_inv is not None:
                        assert slope0_all is not None
                        den0 = 1.0 + phi_f * mu0
                        w0 = unit_w * (mu0 / den0) * slope0_all[loc_r]
                        rep0, _, _, df_sep = _cr2_single_gene_firth(
                            X_sep_use, c_sep_use, cl_inv, P, w0, score, mw,
                            cl_layout=cl_layout_sep, need_var=False, is_diag_X=is_diag_des,
                        )
                        if not rep0:
                            testable[g] = False
                            F_stat[g] = 0.0
                            df2_safe[g] = 1.0
                            eta_safe[g] = 1.0
                            p_omnibus[g] = 1.0
                            continue
                    else:
                        design_load = L_des[:, 0]
                        load_energy = float(design_load @ design_load)
                        effective_arm = small_arm
                        for side in (np.maximum(design_load, 0.0), np.maximum(-design_load, 0.0)):
                            if float(side @ side) > 1e-12 * load_energy:
                                load_w = side * robust_w
                                effective_arm = min(
                                    effective_arm, float(load_w.sum()) ** 2 / max(float(load_w @ load_w), 1e-30)
                                )
                        arm_ratio = (effective_arm / small_arm) if small_arm > 0.0 else 1.0
                        shape_sep = np.inf
                        for k_idx in range(K_grp):
                            if np.isfinite(arm_eff[k_idx]):
                                pb = max(float(group_prior[k_idx]), float(phi_group[g, k_idx]), 1e-4)
                                shape_sep = min(shape_sep, (arm_ratio * float(arm_eff[k_idx])) / pb)
                        if np.isfinite(shape_sep):
                            df_sep = min(df_sep, max(1.0, shape_sep))

                    F_sep = max(dev * mvar / max(variance, 1e-18), 0.0)
                    df_sep = max(float(df_sep), 1.0)
                    testable[g] = True
                    F_stat[g] = F_sep
                    df2_safe[g] = df_sep
                    eta_safe[g] = df_sep
                    p_omnibus[g] = float(f_sf(F_sep, 1.0, df_sep))
                    var_scaled = variance * (c_vec_norm * c_vec_norm)
                    if F_sep >= 1e-24 and theta_g[g, 0] != 0.0:
                        var_scaled = max(var_scaled, (theta_g[g, 0] ** 2) / F_sep)
                    V_final[g, 0, 0] = var_scaled

    df1_arr = np.full(G, float(q), dtype=np.float64)

    if np.any(invalid_input):
        F_stat[invalid_input] = np.nan
        df1_arr[invalid_input] = np.nan
        df2_safe[invalid_input] = np.nan
        eta_safe[invalid_input] = np.nan
        p_omnibus[invalid_input] = np.nan
        testable[invalid_input] = False

    return {
        "F_stat": F_stat,
        "df1": df1_arr,
        "df2": df2_safe,
        "eta_htz": eta_safe,
        "p_omnibus": p_omnibus,
        "testable": testable,
        "V_final": V_final,
        "V_mod": V_mod,
        "effect_nat": theta_g,
        "matrix_eb_info": matrix_eb_info,
    }


def _evaluate_contrast_block(
    *,
    C_block: np.ndarray,
    beta_orig: np.ndarray,
    beta_work: np.ndarray,
    C_orig_block: np.ndarray,
    Y_safe: np.ndarray,
    O_safe: np.ndarray,
    X: np.ndarray,
    mu: np.ndarray,
    r_nb: np.ndarray,
    phi_group: np.ndarray,
    grp_inv: np.ndarray,
    clusters: np.ndarray | None,
    cl_inv: np.ndarray | None,
    P: int,
    sw_hw: np.ndarray,
    valid_gene: np.ndarray,
    within_range: np.ndarray,
    is_separated: np.ndarray,
    design_estimable: bool,
    rank_x: int,
    c_huber: float,
    eb_small_n_threshold: float,
    eb_mode: str,
    allow_underdispersion: bool,
    # Precomputed shared GLM quantities (computed ONCE for all contrasts!)
    u_scalar: np.ndarray,
    bread_w: np.ndarray,
    meat_model_w: np.ndarray,
    H_all: np.ndarray,
    B_all: np.ndarray,
    B_half: np.ndarray,
    H_half: np.ndarray,
    eig_h: np.ndarray,
    U_h: np.ndarray,
    pos_h: np.ndarray,
    d_max_h: np.ndarray,
    h_raw_all: np.ndarray,
    A_tilde: np.ndarray | None,
    a_bp_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    pois_sv: np.ndarray,
    pois_vt: np.ndarray,
    cluster_cache: list[tuple[Any, ...]] | None,
    invalid_input: np.ndarray,
    cluster_rho: float = 0.0,
    sw_hw_base: np.ndarray | None = None,
    fit_converged: np.ndarray | None = None,
    firth_converged: np.ndarray | None = None,
    X_pinv: np.ndarray | None = None,
    design_hat: np.ndarray | None = None,
    At_T_inv: np.ndarray | None = None,
    At_T_inv_ok: np.ndarray | None = None,
    K_g_cached: np.ndarray | None = None,
    sep_gene_cache: dict[str, Any] | None = None,
    X_od: np.ndarray | None = None,
    Q_rot: np.ndarray | None = None,
    beta_od: np.ndarray | None = None,
    pool: Any = None,
    owned: np.ndarray | None = None,
    canonical_cl_inv: np.ndarray | None = None,
    X_raw: np.ndarray | None = None,
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, Any]:
    """Evaluate exact Pustejovsky-Tipton (2018) HTZ CR2/HC2 F-test for a full-row-rank (q x F) contrast block.

    Strictly invariant under C_block -> M @ C_block for any invertible M in GL(q), and
    reduces identically to 1-D `fit_huber_nb_glm` inference when q == 1.
    """
    G = mu.shape[0]
    q = C_block.shape[0]
    if q == 0 or not design_estimable:
        return _empty_contrast_block_result(G, q, invalid_input)

    des = _prepare_contrast_block_design(
        X, C_block, clusters, X_pinv=X_pinv, design_hat=design_hat
    )
    s1 = _evaluate_contrast_block_stage1(
        C_block=C_block,
        C_orig_block=C_orig_block,
        beta_orig=beta_orig,
        X=X,
        mu=mu,
        clusters=clusters,
        cl_inv=cl_inv,
        P=P,
        valid_gene=valid_gene,
        within_range=within_range,
        rank_x=rank_x,
        c_huber=c_huber,
        eb_mode=eb_mode,
        design_rep=des["design_rep"],
        u_scalar=u_scalar,
        bread_w=bread_w,
        meat_model_w=meat_model_w,
        B_all=B_all,
        B_half=B_half,
        H_half=H_half,
        U_h=U_h,
        pos_h=pos_h,
        d_max_h=d_max_h,
        h_raw_all=h_raw_all,
        A_tilde=A_tilde,
        a_bp_list=a_bp_list,
        pois_sv=pois_sv,
        pois_vt=pois_vt,
        cluster_cache=cluster_cache,
        At_T_inv=At_T_inv,
        At_T_inv_ok=At_T_inv_ok,
        K_g_cached=K_g_cached,
        E_pr=des["E_pr"],
    )
    return _evaluate_contrast_block_stage2(
        C_block=C_block,
        beta_work=beta_work,
        Y_safe=Y_safe,
        O_safe=O_safe,
        X=X,
        mu=mu,
        phi_group=phi_group,
        grp_inv=grp_inv,
        clusters=clusters,
        cl_inv=cl_inv,
        P=P,
        sw_hw=sw_hw,
        valid_gene=valid_gene,
        within_range=within_range,
        is_separated=is_separated,
        design_rep=des["design_rep"],
        L_des=des["L_des"],
        p_lev=des["p_lev"],
        c_huber=c_huber,
        eb_small_n_threshold=eb_small_n_threshold,
        eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion,
        invalid_input=invalid_input,
        theta_g=s1["theta_g"],
        V_sand=s1["V_sand"],
        V_mod=s1["V_mod"],
        V_pois=s1["V_pois"],
        eta_eff=s1["eta_eff"],
        cluster_replicated=s1["cluster_replicated"],
        mean_mu=s1["mean_mu"],
        max_cl_lev=s1["max_cl_lev"],
        Z_cluster_scores=s1["Z_cluster_scores"],
        r_nb=r_nb,
        sw_hw_base=sw_hw_base,
        fit_converged=fit_converged,
        firth_converged=firth_converged,
        sep_gene_cache=sep_gene_cache,
        X_od=X_od,
        Q_rot=Q_rot,
        beta_od=beta_od,
        pool=pool,
        owned=owned,
        canonical_cl_inv=canonical_cl_inv,
        C_orig_block=C_orig_block,
        X_raw=X_raw,
        backend=backend,
        n_threads=n_threads,
    )


def _build_shared_sandwich_context(
    *,
    Y_safe: np.ndarray,
    O_safe: np.ndarray,
    X_in: np.ndarray,
    X_work: np.ndarray,
    beta_safe: np.ndarray,
    beta_work: np.ndarray,
    phi_safe: np.ndarray,
    grp_inv: np.ndarray,
    clusters_eff: np.ndarray | None,
    sample_w: np.ndarray,
    cl_w: np.ndarray | None,
    cl_rho: float,
    invalid_input: np.ndarray,
    c_huber: float,
    q_orig: int,
    fit_conv: np.ndarray | None,
    fit_firth_conv: np.ndarray | None,
    fit_is_separated: np.ndarray | None = None,
    fast_moments: bool | None = None,
    backend: str = "auto",
    X_od: np.ndarray | None = None,
    Q_rot: np.ndarray | None = None,
    beta_od: np.ndarray | None = None,
    owned_mask: np.ndarray | None = None,
    canonical_cl_inv: np.ndarray | None = None,
    design_invariants: dict[str, Any] | None = None,
    global_med_phi: np.ndarray | None = None,
    gene_indices: np.ndarray | None = None,
    compute_icc_per_gene: bool = False,
    defer_firth_verify: bool = False,
    build_sep_cache: bool = True,
    phi_raw_group_pre: np.ndarray | None = None,
    n_threads: int = 0,
) -> dict[str, Any]:
    """Precompute shared Step-2 GLM sandwich, Stefanski-Boos, cluster CR2, and separation caches for one layout (or gene chunk)."""
    G, N = Y_safe.shape
    F = X_work.shape[1]
    K_grp = phi_safe.shape[1]
    diag_idx = np.arange(F)

    if design_invariants is not None:
        h_w = design_invariants["h_w"]
        sw_hw_base = design_invariants["sw_hw_base"]
        sw_hw = design_invariants["sw_hw"]
        X_pinv_shared = design_invariants["X_pinv"]
        design_hat_shared = design_invariants["design_hat"]
        rank_x = int(design_invariants["rank_x"])
        q_svd_pre = design_invariants["q_svd"]
        grp_masks = design_invariants["grp_masks"]
        cl_inv = design_invariants["cl_inv"]
        P = int(design_invariants["P"])
        cl_sizes = design_invariants["cl_sizes"]
        cl_order = design_invariants["cl_order"]
        cl_starts = design_invariants["cl_starts"]
        cl_masks = design_invariants["cl_masks"]
        cl_layout_pre = design_invariants["cl_layout"]
        icc_des_pre = design_invariants["icc_des"]
    else:
        h_w = _mallows_leverage_weights(X_work)
        sw_hw_base = sample_w * h_w
        sw_hw = sw_hw_base if cl_w is None else (sw_hw_base * cl_w)
        X_pinv_shared = np.linalg.pinv(X_work)
        design_hat_shared = np.sum(X_work * X_pinv_shared.T, axis=1)
        rank_x = int(round(float(np.sum(design_hat_shared))))
        q_svd_pre = None
        grp_masks = [np.flatnonzero(grp_inv == k) for k in range(K_grp)]
        if clusters_eff is not None:
            cl_labels, cl_inv = np.unique(clusters_eff, return_inverse=True)
            P = len(cl_labels)
            cl_sizes = np.bincount(cl_inv)
            cl_order = np.argsort(cl_inv, kind="stable")
            cl_starts = np.r_[0, np.flatnonzero(np.diff(cl_inv[cl_order])) + 1]
            cl_masks = [np.flatnonzero(cl_inv == p_idx) for p_idx in range(P)]
            cl_layout_pre = None
            icc_des_pre = None
        else:
            cl_inv = None
            P = N
            cl_sizes = None
            cl_order = None
            cl_starts = None
            cl_masks = None
            cl_layout_pre = None
            icc_des_pre = None

    if clusters_eff is not None and cl_order is not None and cl_starts is not None:
        nnz_g = np.logical_or.reduceat(Y_safe[:, cl_order] > 0.0, cl_starts, axis=1).sum(axis=1)
    else:
        nnz_g = np.sum(Y_safe > 0.0, axis=1)
    valid_gene = (nnz_g >= 2) & (~invalid_input)

    eta_lin = O_safe + beta_work @ X_work.T
    within_range = np.all(eta_lin <= 40.0, axis=1)
    mu = np.exp(np.clip(eta_lin, -20.0, 40.0))
    phi_mat = phi_safe[:, grp_inv]

    V_nb = mu + phi_mat * mu * mu
    sd_nb = np.sqrt(V_nb)
    r_nb = (Y_safe - mu) / sd_nb

    if np.isfinite(c_huber):
        a_f, m_f, q2_f, r1m_f, _ = _nb_moments_ext_zero_scipy(mu, phi_mat, c_huber, need_r12=True)
        psi_adj = np.clip(r_nb, -c_huber, c_huber) - a_f
        m_f = np.maximum(m_f, 1e-8)
        var_psi_f = np.maximum(q2_f - a_f * a_f, 1e-12)
    else:
        psi_adj = r_nb
        m_f = np.ones_like(mu)
        var_psi_f = np.ones_like(mu)
        r1m_f = np.zeros_like(mu)

    u_scalar = sw_hw[None, :] * (mu / sd_nb) * psi_adj
    bread_w = sw_hw[None, :] * (mu * mu / V_nb) * m_f
    meat_model_w = (sw_hw[None, :] ** 2) * (mu * mu / V_nb) * var_psi_f

    X_work_c = np.ascontiguousarray(X_work, dtype=np.float64)
    X_work_tc = np.ascontiguousarray(X_work_c.T)
    H_all = _weighted_gram_batch(bread_w, X_work_c, X_c=X_work_c, Xt_c=X_work_tc)
    H_sym = 0.5 * (H_all + np.swapaxes(H_all, 1, 2))
    H_reg = H_sym.copy()
    H_reg[:, diag_idx, diag_idx] += 1e-8
    try:
        B_all = np.linalg.inv(H_reg)
    except np.linalg.LinAlgError:
        B_all = np.empty_like(H_reg)
        for g in range(G):
            try:
                B_all[g] = np.linalg.inv(H_reg[g])
            except np.linalg.LinAlgError:
                B_all[g] = np.linalg.pinv(H_reg[g])

    eig_h, U_h = np.linalg.eigh(H_sym)
    d_max_h = np.max(eig_h, axis=1)
    tol_rank = 1e-12 * np.maximum(d_max_h, 0.0)
    pos_h = eig_h > tol_rank[:, None]
    inv_sq_h = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    sq_h = np.where(pos_h, np.sqrt(np.maximum(eig_h, 0.0)), 0.0)
    U_h_t = np.swapaxes(U_h, 1, 2)
    B_half = np.matmul(U_h * inv_sq_h[:, None, :], U_h_t)
    H_half = np.matmul(U_h * sq_h[:, None, :], U_h_t)

    BX_all = np.matmul(X_work_c[None, :, :], np.swapaxes(B_all, 1, 2))
    h_raw_all = np.clip(bread_w * np.sum(BX_all * X_work[None, :, :], axis=2), 0.0, 1.0)
    stud_f_all = 1.0 / np.sqrt(np.maximum(1.0 - np.minimum(h_raw_all, 0.75), 0.25))

    # Shared Stefanski-Boos dispersion coupling matrix A_tilde (G, F, F) & a_bp_list
    A_tilde: np.ndarray | None = None
    a_bp_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = []
    if np.isfinite(c_huber):
        if phi_raw_group_pre is not None:
            phi_raw_group = phi_raw_group_pre
        else:
            phi_raw_group = _recover_phi_raw_group(
                Y_safe,
                phi_safe,
                mu,
                stud_f_all,
                grp_inv,
                valid_gene,
                obs_weights=cl_w,
                global_med_phi=global_med_phi,
            )
        A_tilde = H_reg.copy()
        direct_beta = np.zeros((G, K_grp, F), dtype=np.float64)
        coupling: dict[int, np.ndarray] = {}
        step = 1e-4

        def _log_weight(m_v: np.ndarray, p_v: np.ndarray) -> np.ndarray:
            slope = np.maximum(
                _nb_moments_ext_zero_scipy(m_v, p_v, c_huber, need_r12=False)[1], 1e-8
            )
            return np.log(m_v * slope / (1.0 + m_v * p_v))

        dlogw_eta = (
            _log_weight(mu * math.exp(step), phi_mat) - _log_weight(mu * math.exp(-step), phi_mat)
        ) / (2.0 * step)
        dlogw_phi = (
            _log_weight(mu, phi_mat * math.exp(step)) - _log_weight(mu, phi_mat * math.exp(-step))
        ) / (2.0 * step * phi_mat)

        for k in range(K_grp):
            idx_k = grp_masks[k]
            nk = len(idx_k)
            if nk < 2:
                a_bp_list.append((idx_k, np.zeros((G, F)), np.zeros(G), np.zeros((G, nk)), None))
                continue
            if cl_w is None:
                wk_norm = None
                n_eff_k = float(nk)
            else:
                wk_raw = np.maximum(cl_w[idx_k], 0.0)
                wk_sum = float(np.sum(wk_raw))
                if wk_sum > 0.0:
                    wk_norm = wk_raw / wk_sum
                    wk_sq = float(np.sum(wk_norm * wk_norm))
                    n_eff_k = (1.0 / wk_sq) if wk_sq > 0.0 else float(nk)
                else:
                    wk_norm = None
                    n_eff_k = float(nk)
            muk = mu[:, idx_k]
            pk = phi_safe[:, k]
            pk_raw = phi_raw_group[:, k]
            denom_p = 1.0 + pk[:, None] * muk
            vk = muk * denom_p
            sdk = np.sqrt(vk)
            rk_raw = r_nb[:, idx_k]
            sfk = stud_f_all[:, idx_k]
            rk_disp = sfk * rk_raw

            dp = np.maximum(1e-3 * pk, 1e-5)
            p_hi = pk + dp
            p_lo = np.maximum(pk - dp, 1e-6)
            inv_d2 = 1.0 / (p_hi - p_lo)
            w_emp = n_eff_k / (n_eff_k + 20.0)
            w_nb = 1.0 - w_emp

            a_hi = _nb_moments_ext_zero_scipy(muk, p_hi[:, None], c_huber, need_r12=False)[0]
            a_lo = _nb_moments_ext_zero_scipy(muk, p_lo[:, None], c_huber, need_r12=False)[0]
            da_dphi = (a_hi - a_lo) * inv_d2[:, None]
            in_b = (np.abs(rk_raw) <= c_huber).astype(np.float64)
            r1_blend = w_nb * r1m_f[:, idx_k] + w_emp * (in_b * rk_raw + psi_adj[:, idx_k])
            abp_sc = sw_hw[None, idx_k] * (muk / sdk) * ((muk / (2.0 * denom_p)) * r1_blend + da_dphi)
            A_bp_k = np.einsum("gn,nf->gf", abp_sc, X_work[idx_k])

            ck = _disp_c_eff(muk, _C_DISP)
            q2_d = _nb_moments_ext_zero_scipy(muk, pk[:, None], ck, need_r12=False)[2]
            q2_hi = _nb_moments_ext_zero_scipy(muk, p_hi[:, None], ck, need_r12=False)[2]
            q2_lo = _nb_moments_ext_zero_scipy(muk, p_lo[:, None], ck, need_r12=False)[2]
            dq2_dphi = (q2_hi - q2_lo) * inv_d2[:, None]
            in_d = (np.abs(rk_disp) <= ck).astype(np.float64)
            r2_obs = in_d * rk_disp * rk_disp

            _, _, cut_q2, r1m_d, r2m_d = _nb_moments_ext_zero_scipy(
                muk, pk[:, None], ck / sfk, need_r12=True
            )
            r2m_d = r2m_d * (sfk * sfk)
            if wk_norm is None:
                H_pp_nb = np.mean((muk / denom_p) * r2m_d + dq2_dphi, axis=1)
                H_pp_emp = np.mean((muk / denom_p) * r2_obs + dq2_dphi, axis=1)
            else:
                H_pp_nb = np.sum(wk_norm[None, :] * ((muk / denom_p) * r2m_d + dq2_dphi), axis=1)
                H_pp_emp = np.sum(wk_norm[None, :] * ((muk / denom_p) * r2_obs + dq2_dphi), axis=1)
            H_pp_blend = w_nb * H_pp_nb + w_emp * H_pp_emp
            H_pp = np.where(H_pp_nb > 1e-4, np.maximum(H_pp_blend, 0.20 * H_pp_nb), 0.0)

            mu_hi, mu_lo = muk * math.exp(step), muk * math.exp(-step)
            c_hi, c_lo = _disp_c_eff(mu_hi, _C_DISP), _disp_c_eff(mu_lo, _C_DISP)
            dq_eta = (
                _nb_moments_ext_zero_scipy(mu_hi, pk[:, None], c_hi, need_r12=False)[2]
                - _nb_moments_ext_zero_scipy(mu_lo, pk[:, None], c_lo, need_r12=False)[2]
            ) / (2.0 * step)
            dc_eta = (c_hi - c_lo) / (2.0 * step)
            fac = (1.0 + 2.0 * pk[:, None] * muk) / denom_p
            cut_q2 = cut_q2 * (sfk * sfk)
            p_out = np.clip((cut_q2 - r2m_d) / (ck * ck), 0.0, 1.0)
            apb_nb = 2.0 * (muk / sdk) * (sfk * sfk) * r1m_d + fac * r2m_d + dq_eta - 2.0 * ck * dc_eta * p_out
            apb_emp = (
                2.0 * (muk / sdk) * sfk * in_d * rk_disp
                + fac * r2_obs
                + dq_eta
                - 2.0 * ck * dc_eta * (1.0 - in_d)
            )
            hat_grad = _hat_score_gradient(
                X_work, bread_w, BX_all, h_raw_all, idx_k, r2_obs, group_weights=wk_norm
            )
            apb_mix = w_nb * apb_nb + w_emp * apb_emp
            if wk_norm is None:
                direct_beta[:, k] = (
                    np.einsum("gn,nf->gf", apb_mix, X_work[idx_k]) / float(nk)
                    - np.einsum("gn,nf->gf", hat_grad * dlogw_eta, X_work)
                )
            else:
                direct_beta[:, k] = (
                    np.einsum("gn,nf->gf", wk_norm[None, :] * apb_mix, X_work[idx_k])
                    - np.einsum("gn,nf->gf", hat_grad * dlogw_eta, X_work)
                )
            coupling[k] = np.stack(
                [-np.sum((hat_grad * dlogw_phi)[:, grp_masks[j]], axis=1) for j in range(K_grp)],
                axis=1,
            )

            w_prior = (
                (_PRIOR_DF / (_PRIOR_DF + max(n_eff_k - 1.0, 1.0)))
                if (n_eff_k < 100.0 and _PRIOR_DF > 0.0)
                else 0.0
            )
            bnd_ok = (H_pp_nb > 1e-3) & (H_pp > 1e-6)
            jac = _log_eb_jacobian(pk, pk_raw, w_prior)
            s_k = np.where(bnd_ok, jac / np.maximum(H_pp, 1e-6), 0.0)

            rk_d = np.clip(rk_disp, -ck, ck)
            psi_phi_k = rk_d * rk_d - q2_d
            if wk_norm is None:
                psi_phi_k -= np.mean(psi_phi_k, axis=1, keepdims=True)
            else:
                psi_phi_k -= np.sum(wk_norm[None, :] * psi_phi_k, axis=1, keepdims=True)
            a_bp_list.append((idx_k, A_bp_k, s_k, psi_phi_k, wk_norm))

        # Solve across all coupled groups consistently across chunks (exact chunk-invariant LU dimension)
        all_k = list(coupling.keys())
        if all_k and any(bool(np.any(a_bp_list[k][2])) for k in all_k):
            S_mat = np.stack([a_bp_list[k][2] for k in all_k], axis=1)
            L_mat = np.stack([coupling[k][:, all_k] for k in all_k], axis=1)
            system = np.eye(len(all_k))[None, :, :] + S_mat[:, :, None] * L_mat
            cross = np.stack([a_bp_list[k][1] for k in all_k], axis=1)
            try:
                adjusted = np.linalg.solve(system.transpose(0, 2, 1), cross)
            except np.linalg.LinAlgError:
                adjusted = np.empty_like(cross)
                for g in range(G):
                    try:
                        adjusted[g] = np.linalg.solve(system[g].T, cross[g])
                    except np.linalg.LinAlgError:
                        adjusted[g] = np.linalg.lstsq(system[g].T, cross[g], rcond=None)[0]
            for j, k in enumerate(all_k):
                idx_k, _, sens, score, wk_n = a_bp_list[k]
                abp = adjusted[:, j]
                a_bp_list[k] = (idx_k, abp, sens, score, wk_n)
                A_tilde -= sens[:, None, None] * np.einsum("gi,gj->gij", abp, direct_beta[:, k])

    # Precompute cluster eigendecompositions (S_p, lam_p, Q_p, bg_p, bg_t, is_unit, lj, inv_s) ONCE if clustered!
    cluster_cache: list[tuple[Any, ...]] | None = None
    if clusters_eff is not None and cl_inv is not None and cl_masks is not None:
        psi_phi_full = np.zeros((G, N), dtype=np.float64)
        wk_sb_full = np.zeros(N, dtype=np.float64)
        for idx_k, _, _, psi_phi_k, wk_n in a_bp_list:
            if len(idx_k) >= 2:
                psi_phi_full[:, idx_k] = psi_phi_k
                wk_sb_full[idx_k] = (1.0 / float(len(idx_k))) if wk_n is None else wk_n

        cluster_cache = []
        for p_idx in range(P):
            c_mask = cl_masks[p_idx]
            w_p = bread_w[:, c_mask]
            X_p = X_work[c_mask]
            has_w = np.any(w_p > 0.0, axis=1)
            g_p = np.einsum("gn,nf->gf", u_scalar[:, c_mask], X_p)
            if np.isfinite(c_huber) and a_bp_list:
                grp_p = grp_inv[c_mask]
                psi_p = psi_phi_full[:, c_mask]
                wkp_all = wk_sb_full[c_mask]
                for k_idx, (idx_k, A_bp_k, s_k, _, _) in enumerate(a_bp_list):
                    nk = len(idx_k)
                    if nk < 2:
                        continue
                    in_gk = grp_p == k_idx
                    if not np.any(in_gk):
                        continue
                    cl_psi_k = np.sum(wkp_all[None, in_gk] * psi_p[:, in_gk], axis=1)
                    fac = np.where(s_k > 0.0, -s_k * cl_psi_k, 0.0)
                    g_p = g_p + fac[:, None] * A_bp_k
            bg_p = np.einsum("gij,gj->gi", B_half, g_p)
            n_p = int(c_mask.size)
            if n_p == 1:
                X_p_Bh = np.einsum("f,gfj->gj", X_p[0], B_half)
                w_p0 = np.maximum(w_p[:, 0], 0.0)
                x_norm2 = np.sum(X_p_Bh * X_p_Bh, axis=1)
                lam_raw = w_p0 * x_norm2
                act_m = (has_w & (lam_raw > 1e-14))[:, None]
                inv_sq_x = np.where(act_m[:, 0], 1.0 / np.sqrt(np.maximum(x_norm2, 1e-300)), 0.0)
                V_p = (X_p_Bh * inv_sq_x[:, None])[:, :, None]
                lam_p = np.where(act_m, lam_raw[:, None], 0.0)
                bg_t = np.einsum("gfm,gf->gm", V_p, bg_p)
                is_unit = act_m & (lam_raw[:, None] >= _CR2_UNIT_LEV_CUTOFF)
                lj = np.where(act_m, np.clip(lam_raw[:, None], 0.0, 1.0 - 1e-12), 0.0)
                inv_s = np.where(act_m, np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj)), 1.0)
                cluster_cache.append((True, has_w, lam_p, V_p, bg_p, bg_t, is_unit, lj, inv_s, c_mask))
            elif 0 < n_p and 2 * n_p < F:
                X_p_Bh = np.einsum("mf,gfj->gmj", X_p, B_half)
                w_pos = np.maximum(w_p, 0.0)
                Z_p = np.sqrt(w_pos)[:, :, None] * X_p_Bh
                K_p = np.matmul(Z_p, np.swapaxes(Z_p, 1, 2))
                K_p = 0.5 * (K_p + np.swapaxes(K_p, 1, 2))
                diag_k = np.arange(n_p)
                K_p[:, diag_k, diag_k] = w_pos * np.sum(X_p_Bh * X_p_Bh, axis=2)
                lam_raw, U_p = np.linalg.eigh(K_p)
                act_m = has_w[:, None] & (lam_raw > 1e-14)
                inv_sq_l = np.where(act_m, 1.0 / np.sqrt(np.maximum(lam_raw, 1e-300)), 0.0)
                V_p = np.matmul(np.swapaxes(Z_p, 1, 2), U_p * inv_sq_l[:, None, :])
                lam_p = np.where(act_m, lam_raw, 0.0)
                bg_t = np.einsum("gfm,gf->gm", V_p, bg_p)
                is_unit = act_m & (lam_raw >= _CR2_UNIT_LEV_CUTOFF)
                lj = np.where(act_m, np.clip(lam_raw, 0.0, 1.0 - 1e-12), 0.0)
                inv_s = np.where(act_m, np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj)), 1.0)
                cluster_cache.append((True, has_w, lam_p, V_p, bg_p, bg_t, is_unit, lj, inv_s, c_mask))
            else:
                M_p = _weighted_gram_batch(w_p, X_p)
                S_p = np.matmul(np.matmul(B_half, M_p), B_half)
                S_p = 0.5 * (S_p + np.swapaxes(S_p, 1, 2))
                lam_p, Q_p = np.linalg.eigh(S_p)
                bg_t = np.einsum("gfi,gf->gi", Q_p, bg_p)
                is_unit = lam_p >= _CR2_UNIT_LEV_CUTOFF
                lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
                inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
                cluster_cache.append((False, has_w, lam_p, Q_p, bg_p, bg_t, is_unit, lj, inv_s, c_mask))

    # Shared Poisson Fisher spectrum: fast O(G N F^2) eigh for normal dynamic range,
    # exact SVD of sqrt(mu)*X for extreme dynamic range (e.g. mu = (10, 20, 1e16)).
    mu_pos = np.maximum(mu, 0.0)
    mu_max_g = np.max(mu_pos, axis=1) if N > 0 else np.zeros(G, dtype=np.float64)
    mu_min_g = np.min(mu_pos, axis=1) if N > 0 else np.zeros(G, dtype=np.float64)
    ext_pois = mu_max_g > 1e8 * np.maximum(mu_min_g, 1e-12)
    pois_sv = np.zeros((G, min(N, F)), dtype=np.float64)
    pois_vt = np.zeros((G, min(N, F), F), dtype=np.float64)
    if np.any(~ext_pois) and N >= F:
        idx_fp = np.flatnonzero(~ext_pois)
        H_p = _weighted_gram_batch(mu_pos[idx_fp], X_work_c, X_c=X_work_c, Xt_c=X_work_tc)
        H_p = 0.5 * (H_p + np.swapaxes(H_p, 1, 2))
        eig_p, U_p = np.linalg.eigh(H_p)
        pois_sv[idx_fp] = np.sqrt(np.maximum(eig_p[:, ::-1], 0.0))
        pois_vt[idx_fp] = np.swapaxes(U_p[:, :, ::-1], 1, 2)
        ext_mask = ext_pois
    else:
        ext_mask = np.ones(G, dtype=bool)
    if np.any(ext_mask):
        idx_ep = np.flatnonzero(ext_mask)
        A_pois = np.sqrt(mu_pos[idx_ep])[:, :, None] * X_work[None, :, :]
        _, sv_e, vt_e = np.linalg.svd(A_pois, full_matrices=False)
        pois_sv[idx_ep] = sv_e
        pois_vt[idx_ep] = vt_e

    mult_chk = (
        cl_sizes[cl_inv].astype(np.float64)
        if (clusters_eff is not None and cl_inv is not None and cl_sizes is not None)
        else np.ones(N, dtype=np.float64)
    )
    unit_w_chk = (sw_hw if sw_hw_base is None else sw_hw_base) / mult_chk

    irl_ok_s = np.ones(G, dtype=bool) if fit_conv is None else fit_conv

    if fit_is_separated is not None:
        is_separated = valid_gene & within_range & fit_is_separated
    else:
        predictor_variance = np.sum(BX_all * X_work[None, :, :], axis=2)
        is_separated = valid_gene & np.any(
            (Y_safe == 0.0) & (mu < 1e-3) & (predictor_variance > 12.0), axis=1
        )
        has_zero = np.any(Y_safe == 0.0, axis=1)
        sep_cand = valid_gene & (~is_separated) & has_zero
        if owned_mask is not None:
            sep_cand = sep_cand & owned_mask
        if np.any(sep_cand):
            q_svd = (
                q_svd_pre
                if q_svd_pre is not None
                else np.linalg.svd(X_work, full_matrices=False)[0][:, :rank_x]
            )
            for g in np.flatnonzero(sep_cand):
                is_separated[g] = empty_arm_direction(q_svd, Y_safe[g] > 0.0) is not None
        # Post-Firth KKT fingerprint catches quasi-separated genes whose post-Firth beta pulled pv <= 12
        # (including unconverged failed-Firth fits when fit_firth_conv is omitted!)
        kkt_cand = valid_gene & within_range & (~is_separated) & has_zero
        if owned_mask is not None:
            kkt_cand = kkt_cand & owned_mask
        if np.any(kkt_cand):
            is_separated |= _detect_post_firth_kkt_separation(
                Y_safe,
                X_work,
                mu,
                phi_mat,
                r_nb,
                psi_adj,
                m_f,
                u_scalar,
                B_all,
                unit_w_chk,
                kkt_cand,
                c_huber,
                unconverged_firth_mask=(irl_ok_s if fit_firth_conv is None else None),
            )
        if fit_firth_conv is not None:
            is_separated = is_separated | (valid_gene & (~fit_firth_conv))
        is_separated &= within_range

    if fit_firth_conv is not None:
        fth_ok_eff = fit_firth_conv
    elif defer_firth_verify:
        fth_ok_eff = np.ones(G, dtype=bool)
    else:
        sep_verify_mask = is_separated & valid_gene
        if owned_mask is not None:
            sep_verify_mask = sep_verify_mask & owned_mask
        if np.any(sep_verify_mask):
            nonsep_local = valid_gene & irl_ok_s & (~is_separated)
            fth_ok_eff = _replay_firth_convergence(
                Y_safe,
                O_safe,
                X_work,
                phi_safe,
                grp_inv,
                unit_w_chk,
                sep_verify_mask,
                nonsep_local,
                np.mean(mu, axis=1),
                c_huber,
            )
        else:
            fth_ok_eff = np.ones(G, dtype=bool)

    icc_per_gene_out: np.ndarray | None = None
    if compute_icc_per_gene and clusters_eff is not None and cl_inv is not None and cl_sizes is not None:
        icc_per_gene_out = np.zeros((G, 2), dtype=np.float64)
        nonsep_icc = valid_gene & irl_ok_s & (~is_separated)
        if owned_mask is not None:
            nonsep_icc = nonsep_icc & owned_mask
        if np.any(nonsep_icc):
            icc_des_use = (
                icc_des_pre
                if icc_des_pre is not None
                else _prep_donor_icc_design(X_work, cl_inv, cl_sizes)
            )
            icc_per_gene_out[nonsep_icc] = _donor_icc_per_gene_fast(
                np.clip(r_nb[nonsep_icc], -_C_DISP, _C_DISP), icc_des_use
            )

    At_T_inv_shared: np.ndarray | None = None
    At_T_inv_ok_shared: np.ndarray | None = None
    if np.isfinite(c_huber) and A_tilde is not None and (q_orig > 1):
        At_T_s = np.swapaxes(A_tilde, 1, 2)
        At_T_inv_shared = np.zeros_like(At_T_s)
        At_T_inv_ok_shared = np.zeros(G, dtype=bool)
        try:
            cand_inv = np.linalg.inv(At_T_s)
            ok_inv = np.all(np.isfinite(cand_inv), axis=(1, 2))
            At_T_inv_shared[ok_inv] = cand_inv[ok_inv]
            At_T_inv_ok_shared = ok_inv
        except np.linalg.LinAlgError:
            for g in range(G):
                if not valid_gene[g]:
                    continue
                try:
                    ci = np.linalg.inv(At_T_s[g])
                    if np.all(np.isfinite(ci)):
                        At_T_inv_shared[g] = ci
                        At_T_inv_ok_shared[g] = True
                except np.linalg.LinAlgError:
                    pass
    K_g_shared: np.ndarray | None = None
    if clusters_eff is None and q_orig > 1:
        sq_bw_s = np.sqrt(np.maximum(bread_w, 0.0))
        K_g_shared = sq_bw_s[:, :, None] * np.matmul(X_work_c[None, :, :], B_half)

    # Precompute contrast-independent per-separated-gene full-fit CR2 caches ONCE across Q contrasts!
    sep_gene_cache_shared: dict[str, Any] | None = None
    fth_ok_s = fth_ok_eff
    sep_mask_s = is_separated & valid_gene & fth_ok_s
    if owned_mask is not None:
        sep_mask_s = sep_mask_s & owned_mask
    sep_indices = np.flatnonzero(sep_mask_s)
    if build_sep_cache and sep_indices.size > 0 and q_orig > 1:
        nonsep_s = valid_gene & irl_ok_s & (~is_separated)
        mult_s = mult_chk
        rho_s = 1.0
        cl_layout_s: dict[str, Any] | None = None
        if clusters_eff is not None and cl_inv is not None and cl_sizes is not None:
            if (not compute_icc_per_gene) and owned_mask is None and np.any(nonsep_s):
                resid_clip_s = np.clip(r_nb[nonsep_s], -_C_DISP, _C_DISP)
                rho_s = _donor_icc(X_work, resid_clip_s, cl_inv, cl_sizes)
            cl_layout_s = (
                cl_layout_pre if cl_layout_pre is not None else _build_cluster_csr_layout(cl_inv, P, F)
            )
        unit_w_s = unit_w_chk
        if X_od is not None and Q_rot is not None and beta_od is not None:
            X_sep_s = X_od
            beta_sep_s = beta_od
            Q_rot_s: np.ndarray | None = Q_rot
            is_diag_s = True
        else:
            X_sep_s = X_work
            beta_sep_s = beta_work
            Q_rot_s = None
            is_diag_s = bool(np.all(np.count_nonzero(X_work, axis=1) <= 1))
        X_sq_s = (X_sep_s * X_sep_s) if is_diag_s else None

        Y_sep = Y_safe[sep_indices]
        O_sep = O_safe[sep_indices]
        B_sep = beta_sep_s[sep_indices]
        phi_sep = phi_safe[sep_indices][:, grp_inv]
        mu_sep = np.exp(np.clip(O_sep + B_sep @ X_sep_s.T, -20.0, 40.0))
        den_sep = 1.0 + phi_sep * mu_sep
        sd_sep = np.sqrt(mu_sep * den_sep)
        r_sep = (Y_sep - mu_sep) / sd_sep
        if np.isfinite(c_huber):
            a_sep, m_sep, q2_sep, _, _ = _nb_moments_ext_zero_scipy(mu_sep, phi_sep, c_huber, need_r12=False)
            psi_sep = np.clip(r_sep, -c_huber, c_huber) - a_sep
            m_sep = np.maximum(m_sep, 1e-8)
            vpsi_sep = np.maximum(q2_sep - a_sep * a_sep, 1e-12)
            rw_sep = unit_w_s[None, :] * np.minimum(1.0, c_huber / np.maximum(np.abs(r_sep), 1e-15))
        else:
            psi_sep = r_sep
            m_sep = np.ones_like(mu_sep)
            vpsi_sep = np.ones_like(mu_sep)
            rw_sep = np.broadcast_to(unit_w_s[None, :], mu_sep.shape).copy()
        bw_sep = unit_w_s[None, :] * ((mu_sep / sd_sep) ** 2) * m_sep
        mw_sep = mult_s[None, :] * ((unit_w_s[None, :] * mu_sep / sd_sep) ** 2) * vpsi_sep
        sc_sep = unit_w_s[None, :] * (mu_sep / sd_sep) * psi_sep

        hf_all_nat: np.ndarray | None = None
        if (
            clusters_eff is None
            and (not is_diag_s)
            and (backend != "python")
            and _native_sep_helpers_available(backend)
            and sep_indices.size > 0
        ):
            n_si = int(sep_indices.size)
            w_fish_all = unit_w_s[None, :] * (mu_sep / den_sep)
            hf_all_nat = np.empty((n_si, N), dtype=np.float64)
            ch_si = max(1, (32 * 1024 * 1024) // max(8 * 4 * N, 1))
            X_raw_si = X_in if X_in.shape == X_sep_s.shape else None
            for si0 in range(0, n_si, ch_si):
                si1 = min(si0 + ch_si, n_si)
                hf_sl, _ = _eval_sep_fisher_h_native(
                    X_sep_s,
                    w_fish_all[si0:si1],
                    X_raw=X_raw_si,
                    need_h=True,
                    n_threads=n_threads,
                    backend=backend,
                )
                assert hf_sl is not None
                hf_all_nat[si0:si1] = hf_sl

        per_gene_s: dict[int, tuple[Any, ...]] = {}
        for loc_i, g_loc in enumerate(sep_indices):
            g_key = int(gene_indices[int(g_loc)]) if gene_indices is not None else int(g_loc)
            if clusters_eff is not None:
                hf_i: np.ndarray | None = None
            elif hf_all_nat is not None:
                hf_i = hf_all_nat[loc_i]
            else:
                w_fish_i = unit_w_s * (mu_sep[loc_i] / den_sep[loc_i])
                if is_diag_s:
                    assert X_sq_s is not None
                    hd = w_fish_i @ X_sq_s
                    abs_hd = np.abs(hd)
                    dm = float(np.max(abs_hd)) if abs_hd.size else 0.0
                    keep_hd = abs_hd > 1e-12 * dm
                    bd = np.where(keep_hd, 1.0 / np.where(keep_hd, hd, 1.0), 0.0)
                    hf_i = np.clip(w_fish_i * (X_sq_s @ bd), 0.0, 1.0)
                else:
                    H_fi = (X_sep_s.T * w_fish_i[None, :]) @ X_sep_s
                    B_fi = np.linalg.pinv(H_fi, rcond=1e-12, hermitian=True)
                    hf_i = np.clip(w_fish_i * np.sum((X_sep_s @ B_fi) * X_sep_s, axis=1), 0.0, 1.0)
            cr2_c = (
                _cr2_single_gene_firth_prepare(
                    X_sep_s, cl_layout_s, bw_sep[loc_i], sc_sep[loc_i], is_diag_X=is_diag_s
                )
                if (clusters_eff is not None and cl_layout_s is not None)
                else None
            )
            per_gene_s[g_key] = (
                phi_sep[loc_i],
                mu_sep[loc_i],
                hf_i,
                r_sep[loc_i],
                bw_sep[loc_i],
                mw_sep[loc_i],
                sc_sep[loc_i],
                rw_sep[loc_i],
                cr2_c,
            )
        sep_gene_cache_shared = {
            "multiplicity": mult_s,
            "rho": rho_s,
            "unit_w": unit_w_s,
            "cl_layout": cl_layout_s,
            "per_gene": per_gene_s,
            "is_diag_des": is_diag_s,
            "X_sep": X_sep_s,
            "Q_rot": Q_rot_s,
            "beta_sep": beta_sep_s,
        }

    return {
        "Y_safe": Y_safe,
        "O_safe": O_safe,
        "X": X_work,
        "mu": mu,
        "r_nb": r_nb,
        "phi_mat": phi_mat,
        "grp_inv": grp_inv,
        "clusters": clusters_eff,
        "cl_inv": cl_inv,
        "P": P,
        "sw_hw": sw_hw,
        "sw_hw_base": sw_hw_base,
        "valid_gene": valid_gene,
        "within_range": within_range,
        "is_separated": is_separated,
        "firth_converged": fth_ok_eff,
        "rank_x": rank_x,
        "u_scalar": u_scalar,
        "bread_w": bread_w,
        "meat_model_w": meat_model_w,
        "H_all": H_all,
        "B_all": B_all,
        "B_half": B_half,
        "H_half": H_half,
        "eig_h": eig_h,
        "U_h": U_h,
        "pos_h": pos_h,
        "d_max_h": d_max_h,
        "h_raw_all": h_raw_all,
        "A_tilde": A_tilde,
        "a_bp_list": a_bp_list,
        "pois_sv": pois_sv,
        "pois_vt": pois_vt,
        "cluster_cache": cluster_cache,
        "cluster_rho": cl_rho,
        "X_pinv": X_pinv_shared,
        "design_hat": design_hat_shared,
        "At_T_inv": At_T_inv_shared,
        "At_T_inv_ok": At_T_inv_ok_shared,
        "K_g_cached": K_g_shared,
        "sep_gene_cache": sep_gene_cache_shared,
        "icc_per_gene": icc_per_gene_out,
        "X_od": X_od,
        "Q_rot": Q_rot,
        "beta_od": beta_od,
        "canonical_cl_inv": canonical_cl_inv,
    }


# ---------------------------------------------------------------------------
# Public API 1: run_multicontrast_cr2
# ---------------------------------------------------------------------------


def run_multicontrast_cr2(
    counts: np.ndarray,
    X: np.ndarray,
    contrasts: np.ndarray,
    *,
    log_offset: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    groups: np.ndarray | str | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "upward_safe",
    matrix_eb: bool = False,
    allow_underdispersion: bool = False,
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    ihw_alpha: float = 0.05,
    fit: Mapping[str, np.ndarray] | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    fast_moments: bool | None = None,
    n_threads: int = 0,
    backend: str = "auto",
    _compute_omnibus: bool = True,
    _chunk_size: int | None = None,
) -> dict[str, object]:
    """Single-pass multi-contrast / nonlinear trajectory omnibus CR2/HC2 F-test (Pustejovsky-Tipton 2018 HTZ).

    Fits the Huberized NB GLM ONCE (or reuses a pre-fitted `fit`), then evaluates:
      1. Exact joint omnibus Hotelling T^2 / HTZ CR2 F-test for H_0: C beta_g = 0
         (`F_stat`, `df1`, `df2`, `eta_htz`, `p_omnibus`, `q_omnibus`, `testable`, `q_eff`),
         with automatic rank reduction of rank-deficient `contrasts`, full-row-space
         estimability & cluster-replication guards, GL(q)-invariant EB moderation
         (`eb_mode="upward_safe"`, `"two_sided"`, or `"matrix_eb"` / `matrix_eb=True`), and
         exact Loewner Poisson covariance floor.
      2. Single-pass per-contrast 1-D inference (`contrast_lfc_log2`, `contrast_se_log2`,
         `contrast_t_stat`, `contrast_df_eff`, `contrast_p_raw`, `contrast_q_fdr`,
         `contrast_testable`) of shape `(G, q_orig)` for every row of `contrasts`.
    """
    if not isinstance(matrix_eb, (bool, np.bool_)):
        raise TypeError(f"matrix_eb must be a bool, got {type(matrix_eb).__name__}.")
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(
            f"eb_mode must be 'upward_safe', 'two_sided', or 'matrix_eb', got {eb_mode!r}."
        )
    if bool(matrix_eb):
        if eb_mode == "two_sided":
            raise ValueError("Cannot combine matrix_eb=True with eb_mode='two_sided'.")
        eb_mode = "matrix_eb"
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(
            f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}."
        )
    allow_underdispersion = bool(allow_underdispersion)
    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "ihw", "np_lfdr"):
        raise ValueError(f"fdr_method must be 'bh', 'ihw', or 'np_lfdr', got {fdr_method!r}.")
    if not isinstance(ortho_multi, str) or ortho_multi not in ("off", "auto", "on"):
        raise ValueError(f"ortho_multi must be 'off', 'auto', or 'on', got {ortho_multi!r}.")
    if fdr_method == "ihw" and ortho_multi == "on":
        raise ValueError(
            "ortho_multi='on' cannot be combined with fdr_method='ihw'; "
            "use fdr_method='np_lfdr' or fdr_method='bh'."
        )
    if isinstance(ihw_alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"ihw_alpha must be a float strictly in (0, 1), got {ihw_alpha!r}.")
    try:
        ihw_alpha_f = float(ihw_alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ihw_alpha must be a float strictly in (0, 1), got {ihw_alpha!r}.") from exc
    if not np.isfinite(ihw_alpha_f) or not (0.0 < ihw_alpha_f < 1.0):
        raise ValueError(f"ihw_alpha must be strictly in (0, 1), got {ihw_alpha!r}.")
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)

    Y = np.asarray(counts, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] == 0:
        raise ValueError("counts must be a 2-D array with at least one sample.")
    G, N = Y.shape
    if X_in.ndim != 2 or X_in.shape[0] != N or X_in.shape[1] == 0:
        raise ValueError("X must be a 2-D design matrix of shape (N, F) matching counts.")
    if not np.all(np.isfinite(X_in)):
        raise ValueError("Design matrix X must contain only finite values (no NaN or Inf).")
    F = X_in.shape[1]

    C_in = np.asarray(contrasts, dtype=np.float64)
    if C_in.ndim == 1:
        C_orig = C_in.reshape(1, -1)
    elif C_in.ndim == 2:
        C_orig = C_in.copy()
    else:
        raise ValueError("contrasts must be a 1-D (F,) or 2-D (q, F) array.")
    if C_orig.shape[1] != F or C_orig.shape[0] == 0:
        raise ValueError(f"contrasts must have shape (q, {F}) with q >= 1, got {C_orig.shape}.")
    if not np.all(np.isfinite(C_orig)):
        raise ValueError("contrasts must contain only finite values.")
    q_orig = C_orig.shape[0]

    # Nilpotent origin detachment for design columns with huge common offsets (zero cost on normal designs!)
    origin_det = _detach_large_origin(X_in)
    if origin_det is not None:
        X_eff, s_orig_det, u_orig_det = origin_det
        C_eff = _shift_contrast_for_origin(C_orig, s_orig_det, u_orig_det)
    else:
        X_eff = X_in
        s_orig_det = None
        u_orig_det = None
        C_eff = C_orig

    # Design & contrast reparameterization and per-row estimability upfront (exact parity with fit_huber_nb_glm)
    # so zero or non-estimable rows never contaminate auto-groups, c_dummy, ICC, or heteroskedasticity warnings.
    X_work, C_work_all, row_estimable, _, _, _ = _transform_design_and_contrasts(X_eff, C_eff)
    row_max_orig = np.max(np.abs(C_orig), axis=1) if C_orig.size else np.zeros(0, dtype=np.float64)
    row_max_work = np.max(np.abs(C_work_all), axis=1) if C_work_all.size else np.zeros(0, dtype=np.float64)
    valid_c_rows = row_estimable & (row_max_orig > 0.0) & (row_max_work > 0.0)
    C_valid_orig = C_orig[valid_c_rows]

    groups_in = groups
    auto_groups_used = False
    explicit_pooled = False
    groups_explicit: np.ndarray | None = None
    if isinstance(groups_in, str):
        if groups_in == "pooled":
            explicit_pooled = True
        else:
            raise ValueError(
                f"groups must be None, 'pooled', or a 1-D vector of group identifiers, got {groups_in!r}."
            )
    elif groups_in is not None:
        groups_explicit = _validate_unit_ids(groups_in, "groups")
        if groups_explicit.shape != (N,):
            raise ValueError(f"groups must have shape ({N},).")
    if clusters is not None:
        clusters = _validate_unit_ids(clusters, "clusters")
        if clusters.shape != (N,):
            raise ValueError(f"clusters must have shape ({N},).")
        if len(np.unique(clusters)) < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")

    # Normalization / offsets (identical convention to run_de)
    nm = normalize_norm_method(norm_method, allow_extended=(log_offset is not None or size_factors is not None))
    if size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf.shape != (N,) or (not np.all(np.isfinite(sf))) or np.any(sf <= 0.0):
            raise ValueError("size_factors must be finite, strictly positive, and length N.")
    elif log_offset is None:
        if nm == "mor":
            sf = median_of_ratios_size_factors(Y)
        elif nm == "library_size":
            sf = library_size_factors(Y)
        else:
            sf = dispersion_unbiased_size_factors(Y)
    else:
        sf = np.ones(N, dtype=np.float64)

    if log_offset is not None:
        off = np.asarray(log_offset, dtype=np.float64)
        if off.shape not in ((N,), (G, N)):
            raise ValueError("log_offset must have shape (N,) or (G, N).")
    else:
        log_sf = np.log(sf)
        log_sf = log_sf - log_sf.mean()
        off = log_sf
    O = np.broadcast_to(off[None, :], (G, N)) if off.ndim == 1 else np.asarray(off, dtype=np.float64)

    # Exact whole-panel copy reduction BEFORE automatic dispersion-group inference
    # (preserves bit-for-bit observation-copy invariance through auto-groups, GLM fit, and CR2/HC2 sandwich)
    if fit is None and clusters is not None and G > 0:
        _, cl_inv_pre = np.unique(clusters, return_inverse=True)
        P_pre = int(np.max(cl_inv_pre)) + 1
        if 2 <= P_pre < N:
            from ._nb_copies import _classes, _selection

            fields_mc = [clusters, X_in] if groups_explicit is None else [clusters, X_in, groups_explicit]
            design_ids_mc = _classes(fields_mc)
            if int(np.gcd.reduce(np.bincount(design_ids_mc))) > 1:
                inv_mc = ~np.all(np.isfinite(Y) & (Y >= 0.0) & np.isfinite(O), axis=1)
                joint_mc = design_ids_mc
                for g_i in np.flatnonzero(~inv_mc):
                    joint_mc = _classes((joint_mc, O[g_i], Y[g_i]))
                    if int(np.gcd.reduce(np.bincount(joint_mc))) == 1:
                        break
                keep_u, expand_u = _selection(joint_mc)
                if keep_u is not None:
                    Y_u = np.ascontiguousarray(Y[:, keep_u])
                    O_u = np.ascontiguousarray(off[..., keep_u])
                    if np.any(inv_mc):
                        Y_u = Y_u.copy()
                        Y_u[inv_mc, 0] = np.nan
                    groups_rec: np.ndarray | str | None
                    if groups_in is None:
                        groups_rec = None
                    elif explicit_pooled:
                        groups_rec = "pooled"
                    else:
                        assert groups_explicit is not None
                        groups_rec = np.asarray(groups_explicit)[keep_u]
                    mc_u = run_multicontrast_cr2(
                        counts=Y_u,
                        X=X_in[keep_u],
                        contrasts=C_orig,
                        log_offset=O_u,
                        size_factors=None,
                        groups=groups_rec,
                        clusters=np.asarray(clusters)[keep_u],
                        c_huber=c_huber,
                        use_sample_weights=use_sample_weights,
                        eb_small_n_threshold=eb_small_n_threshold,
                        eb_mode=eb_mode,
                        matrix_eb=False,
                        allow_underdispersion=allow_underdispersion,
                        fdr_method=fdr_method,
                        ortho_multi=ortho_multi,
                        ihw_alpha=ihw_alpha_f,
                        norm_method=norm_method,
                        fit=None,
                        max_iter=max_iter,
                        tol=tol,
                        fast_moments=fast_moments,
                        n_threads=n_threads,
                        backend=backend,
                        _compute_omnibus=_compute_omnibus,
                        _chunk_size=_chunk_size,
                    )
                    if "fit" in mc_u and isinstance(mc_u["fit"], dict):
                        fd = mc_u["fit"]
                        if "sample_weights" in fd and fd["sample_weights"] is not None:
                            fd["sample_weights"] = fd["sample_weights"][..., expand_u]
                        if "cluster_weights" in fd and fd["cluster_weights"] is not None:
                            fd["cluster_weights"] = fd["cluster_weights"][..., expand_u]
                        if "mu" in fd and fd["mu"] is not None:
                            fd["mu"] = fd["mu"][..., expand_u]
                        if "phi_mat" in fd and fd["phi_mat"] is not None:
                            fd["phi_mat"] = fd["phi_mat"][..., expand_u]
                        if "groups_effective" in fd and fd["groups_effective"] is not None:
                            fd["groups_effective"] = np.asarray(fd["groups_effective"], dtype=np.int64)[expand_u]
                        elif groups_explicit is not None:
                            fd["groups_effective"] = np.unique(groups_explicit, return_inverse=True)[1].astype(np.int64)
                    if "sample_weights" in mc_u and mc_u["sample_weights"] is not None:
                        mc_u["sample_weights"] = mc_u["sample_weights"][..., expand_u]
                    if "mu" in mc_u and mc_u["mu"] is not None:
                        mc_u["mu"] = mc_u["mu"][..., expand_u]
                    mc_u["size_factors"] = sf
                    mc_u["log_offset"] = off
                    return mc_u

    if fit is None:
        if groups_in is None and C_valid_orig.shape[0] == 0:
            groups_eff, auto_groups_used, explicit_pooled = None, False, False
        else:
            groups_eff, auto_groups_used, explicit_pooled = _resolve_groups_arg(
                groups_in, X_in, C_valid_orig, c_huber
            )
    else:
        groups_eff = groups_explicit

    # Step 1: Fit Huberized NB GLM ONCE (or reuse pre-fitted `fit`)
    if fit is None:
        c_dummy = C_valid_orig[0] if C_valid_orig.shape[0] > 0 else np.zeros(F, dtype=np.float64)
        icc_c_arg = C_valid_orig if C_valid_orig.shape[0] > 0 else c_dummy.reshape(1, -1)
        fit_dict = fit_huber_nb_glm(
            counts=Y,
            X=X_in,
            log_offset=off,
            contrast=c_dummy,
            groups="pooled" if groups_eff is None else groups_eff,
            clusters=clusters,
            c_huber=c_huber,
            use_sample_weights=use_sample_weights,
            eb_small_n_threshold=eb_small_n_threshold,
            eb_mode="upward_safe" if eb_mode == "matrix_eb" else eb_mode,
            allow_underdispersion=allow_underdispersion,
            max_iter=max_iter,
            tol=tol,
            fast_moments=fast_moments,
            n_threads=n_threads,
            backend=backend,
            return_fitted=True,
            _icc_contrasts=icc_c_arg,
        )
        if groups_eff is not None:
            fit_dict["groups_effective"] = np.unique(groups_eff, return_inverse=True)[1].astype(np.int64)
    else:
        fit_dict = dict(fit)
        for req_key in ("beta", "phi_group", "sample_weights"):
            if req_key not in fit_dict:
                raise ValueError(f"Supplied fit dict is missing required key {req_key!r}.")

    beta_orig = np.asarray(fit_dict["beta"], dtype=np.float64)
    phi_group = np.asarray(fit_dict["phi_group"], dtype=np.float64)
    sample_w = np.asarray(fit_dict["sample_weights"], dtype=np.float64).reshape(-1)
    fit_conv: np.ndarray | None = None
    if "converged" in fit_dict and fit_dict["converged"] is not None:
        fc_arr = np.asarray(fit_dict["converged"], dtype=bool).reshape(-1)
        if fc_arr.shape == (G,):
            fit_conv = fc_arr
    fit_firth_conv: np.ndarray | None = None
    if "firth_converged" in fit_dict and fit_dict["firth_converged"] is not None:
        ffc_arr = np.asarray(fit_dict["firth_converged"], dtype=bool).reshape(-1)
        if ffc_arr.shape == (G,):
            fit_firth_conv = ffc_arr
    fit_is_sep: np.ndarray | None = None
    if "is_separated" in fit_dict and fit_dict["is_separated"] is not None:
        fis_arr = np.asarray(fit_dict["is_separated"], dtype=bool).reshape(-1)
        if fis_arr.shape == (G,):
            fit_is_sep = fis_arr
    if beta_orig.shape != (G, F):
        raise ValueError(f"fit['beta'] shape {beta_orig.shape} does not match ({G}, {F}).")
    if sample_w.shape != (N,):
        raise ValueError(f"fit['sample_weights'] shape {sample_w.shape} does not match ({N},).")

    # Singleton-cluster equivalence (matching fit_huber_nb_glm)
    clusters_eff = clusters
    if clusters_eff is not None and len(np.unique(clusters_eff)) == N:
        clusters_eff = None

    if phi_group.ndim == 1:
        phi_group = phi_group[:, None]
    if fit is not None and groups_in is None and not explicit_pooled:
        if "groups_effective" in fit_dict and fit_dict["groups_effective"] is not None:
            groups_eff = _validate_unit_ids(fit_dict["groups_effective"], "groups")
        elif phi_group.shape[1] > 1:
            raise ValueError(
                f"Reused fit has {phi_group.shape[1]} dispersion groups but no 'groups_effective' metadata; "
                "pass explicit `groups=` matching the original fit."
            )

    grp_arr = np.zeros(N, dtype=np.int64) if groups_eff is None else groups_eff
    _, grp_inv = np.unique(grp_arr, return_inverse=True)
    K_grp = int(np.max(grp_inv)) + 1
    if phi_group.shape != (G, K_grp):
        raise ValueError(f"fit['phi_group'] shape {phi_group.shape} does not match ({G}, {K_grp}).")

    cl_w: np.ndarray | None = None
    cl_rho = 0.0
    if clusters_eff is not None and fit_dict.get("cluster_weights") is not None:
        cl_w_cand = np.asarray(fit_dict["cluster_weights"], dtype=np.float64).reshape(-1)
        if cl_w_cand.shape == (N,) and np.all(np.isfinite(cl_w_cand)) and np.all(cl_w_cand > 0.0):
            cl_w = cl_w_cand
            cl_rho = float(fit_dict.get("cluster_rho", 0.0))

    # Whole-panel exact-copy reduction when reusing a pre-fitted `fit` with constant sample_w across copies
    if fit is not None and clusters_eff is not None and G > 0 and fit_dict.get("cluster_weights") is None:
        from ._nb_copies import _classes, _selection

        fields_pre = [clusters_eff, X_in] if groups_eff is None else [clusters_eff, X_in, groups_eff]
        design_ids_pre = _classes(fields_pre)
        if int(np.gcd.reduce(np.bincount(design_ids_pre))) > 1:
            inv_pre = ~np.all(np.isfinite(Y) & (Y >= 0.0) & np.isfinite(O), axis=1)
            joint_pre = design_ids_pre
            for g_i in np.flatnonzero(~inv_pre):
                joint_pre = _classes((joint_pre, O[g_i], Y[g_i]))
                if int(np.gcd.reduce(np.bincount(joint_pre))) == 1:
                    break
            keep_u, expand_u = _selection(joint_pre)
            if keep_u is not None and bool(np.all(sample_w == sample_w[keep_u][expand_u])):
                Y_u = np.ascontiguousarray(Y[:, keep_u])
                O_u = np.ascontiguousarray(off[..., keep_u])
                if np.any(inv_pre):
                    Y_u = Y_u.copy()
                    Y_u[inv_pre, 0] = np.nan
                fit_u = dict(fit_dict)
                fit_u["sample_weights"] = sample_w[keep_u]
                if "mu" in fit_u and fit_u["mu"] is not None:
                    fit_u["mu"] = np.asarray(fit_u["mu"])[..., keep_u]
                if "phi_mat" in fit_u and fit_u["phi_mat"] is not None:
                    fit_u["phi_mat"] = np.asarray(fit_u["phi_mat"])[..., keep_u]
                if "groups_effective" in fit_u and fit_u["groups_effective"] is not None:
                    fit_u["groups_effective"] = np.asarray(fit_u["groups_effective"])[keep_u]
                mc_u = run_multicontrast_cr2(
                    counts=Y_u,
                    X=X_in[keep_u],
                    contrasts=C_orig,
                    log_offset=O_u,
                    size_factors=None,
                    groups="pooled" if (groups_eff is None) else np.asarray(groups_eff)[keep_u],
                    clusters=np.asarray(clusters_eff)[keep_u],
                    c_huber=c_huber,
                    use_sample_weights=use_sample_weights,
                    eb_small_n_threshold=eb_small_n_threshold,
                    eb_mode=eb_mode,
                    matrix_eb=False,
                    allow_underdispersion=allow_underdispersion,
                    norm_method=norm_method,
                    fit=fit_u,
                    max_iter=max_iter,
                    tol=tol,
                    fast_moments=fast_moments,
                    n_threads=n_threads,
                    backend=backend,
                    _compute_omnibus=_compute_omnibus,
                    _chunk_size=_chunk_size,
                )
                mc_u["fit"] = fit_dict
                mc_u["sample_weights"] = sample_w
                if "mu" in mc_u and mc_u["mu"] is not None:
                    mc_u["mu"] = mc_u["mu"][..., expand_u]
                mc_u["size_factors"] = sf
                mc_u["log_offset"] = off
                return mc_u

    # Valid / invalid genes (exact parity with fit_huber_nb_glm; zero-copy when finite!)
    if off.ndim == 1:
        off_ok = bool(np.all(np.isfinite(off)))
        invalid_input = (
            np.ones(G, dtype=bool)
            if not off_ok
            else (~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1))
        )
    else:
        off_ok = False
        invalid_input = ~np.all(np.isfinite(Y) & (Y >= 0.0) & np.isfinite(O), axis=1)
    off_1d_valid: np.ndarray | None = (
        np.ascontiguousarray(off, dtype=np.float64) if (off.ndim == 1 and off_ok) else None
    )
    has_invalid = bool(np.any(invalid_input))
    if has_invalid:
        Y_safe = np.where(invalid_input[:, None], 0.0, Y)
        O_safe = np.where(invalid_input[:, None], 0.0, O)
    else:
        Y_safe = Y
        O_safe = O
    beta_safe = (
        np.where(invalid_input[:, None], 0.0, np.where(np.isfinite(beta_orig), beta_orig, 0.0))
        if (has_invalid or not bool(np.all(np.isfinite(beta_orig))))
        else beta_orig
    )
    phi_safe = np.where(np.isfinite(phi_group), np.clip(phi_group, 1e-4, 20.0), 0.1)

    fit_phi_raw: np.ndarray | None = None
    if "phi_raw_group" in fit_dict and fit_dict["phi_raw_group"] is not None:
        fpr_arr = np.asarray(fit_dict["phi_raw_group"], dtype=np.float64)
        if fpr_arr.ndim == 1:
            fpr_arr = fpr_arr[:, None]
        if fpr_arr.shape == (G, K_grp):
            valid_rows_fpr = (~invalid_input) & (np.sum(Y_safe > 0.0, axis=1) >= 2)
            if (not np.any(valid_rows_fpr)) or bool(np.all(np.isfinite(fpr_arr[valid_rows_fpr]))):
                fit_phi_raw = np.where(np.isfinite(fpr_arr), np.clip(fpr_arr, 1e-4, 20.0), 0.1)

    # Map beta into lossless O(1) X_eff & X_work coordinates (avoids float64 ULP quantization on huge origins!)
    used_lossless_beta = False
    if origin_det is not None:
        assert s_orig_det is not None and u_orig_det is not None
        osh = fit_dict.get("_origin_shift")
        if isinstance(osh, tuple) and len(osh) == 3:
            s_fit = np.asarray(osh[0], dtype=np.float64).reshape(-1)
            u_fit = np.asarray(osh[1], dtype=np.float64).reshape(-1)
            b_sh_fit = np.asarray(osh[2], dtype=np.float64)
            if (
                s_fit.shape == (F,)
                and u_fit.shape == (F,)
                and b_sh_fit.shape == (G, F)
                and bool(np.all(np.isfinite(s_fit)))
                and bool(np.all(np.isfinite(u_fit)))
                and abs(float(u_fit @ s_fit)) <= 1e-10
            ):
                b_sh_safe = (
                    np.where(invalid_input[:, None], 0.0, np.where(np.isfinite(b_sh_fit), b_sh_fit, 0.0))
                    if (has_invalid or not bool(np.all(np.isfinite(b_sh_fit))))
                    else b_sh_fit
                )
                if np.array_equal(s_fit, s_orig_det) and np.array_equal(u_fit, u_orig_det):
                    beta_eff = b_sh_safe
                    used_lossless_beta = True
                else:
                    err_uf = float(np.max(np.abs(X_in @ u_fit - 1.0)))
                    if math.isfinite(err_uf) and err_uf <= 1e-10 and abs(float(u_fit @ s_orig_det)) <= 1e-10:
                        ds = s_orig_det - s_fit
                        if bool(np.all(np.isfinite(ds))) and float(np.max(np.abs(ds))) <= 1e6:
                            beta_eff = b_sh_safe + (b_sh_safe @ ds)[:, None] * u_fit[None, :]
                            used_lossless_beta = True
        if not used_lossless_beta:
            b_ld = beta_safe.astype(np.longdouble)
            s_ld = s_orig_det.astype(np.longdouble)
            u_ld = u_orig_det.astype(np.longdouble)
            beta_eff = (b_ld + (b_ld @ s_ld)[:, None] * u_ld[None, :]).astype(np.float64)
    else:
        beta_eff = beta_safe

    M_to_work = np.linalg.lstsq(X_work, X_eff, rcond=None)[0]
    if origin_det is not None and not used_lossless_beta:
        beta_work = (
            beta_eff.astype(np.longdouble) @ M_to_work.T.astype(np.longdouble)
        ).astype(np.float64)
    else:
        beta_work = beta_eff @ M_to_work.T

    # Zero-drift orthonormal-diagonal basis X_od for full-rank disjoint cell-means X_eff
    X_od_full: np.ndarray | None = None
    Q_rot_full: np.ndarray | None = None
    beta_od_full: np.ndarray | None = None
    if (
        N > 0
        and F > 0
        and bool(np.all(np.count_nonzero(X_eff, axis=1) <= 1))
        and bool(np.all(np.any(X_eff != 0.0, axis=0)))
    ):
        col_l2 = np.linalg.norm(X_eff, axis=0)
        if bool(np.all(np.isfinite(col_l2))) and bool(np.all(col_l2 > 0.0)):
            X_od_cand = (math.sqrt(float(N)) / col_l2)[None, :] * X_eff
            Q_rot_cand = (X_od_cand.T @ X_work) / float(N)
            err_orth = float(np.max(np.abs(Q_rot_cand.T @ Q_rot_cand - np.eye(F, dtype=np.float64))))
            err_recon = float(np.max(np.abs(X_od_cand @ Q_rot_cand - X_work)))
            x_scale_chk = max(float(np.max(np.abs(X_work))), 1.0)
            if (
                math.isfinite(err_orth)
                and err_orth < 1e-10
                and math.isfinite(err_recon)
                and err_recon <= 1e-10 * x_scale_chk
            ):
                X_od_full = np.ascontiguousarray(X_od_cand)
                Q_rot_full = np.ascontiguousarray(Q_rot_cand)
                beta_od_full = beta_work @ Q_rot_full.T

    # Step 2 (upfront): Rank reduction of C_eff & active contrast blocks so chunked streaming
    # computes the shared GLM sandwich context ONCE per gene chunk across omnibus + all Q contrasts!
    nz_rows = (row_max_orig > 0.0) & (row_max_work > 0.0)
    omnibus_estimable = bool(np.any(nz_rows)) and bool(np.all(row_estimable[nz_rows]))

    single_row_scale: tuple[float, float] | None = None
    if omnibus_estimable:
        C_nz_work = C_work_all[nz_rows]
        C_nz_orig = C_eff[nz_rows]
        rm_w = row_max_work[nz_rows]
        C_w_m = C_nz_work / rm_w[:, None]
        un_w = np.linalg.norm(C_w_m, axis=1)
        C_nz_eq = C_w_m / un_w[:, None]
        U_c, s_c, Vt_c = np.linalg.svd(C_nz_eq, full_matrices=False)
        s_max = float(s_c[0]) if s_c.size else 0.0
        q_eff = int(np.count_nonzero(s_c > 1e-10 * max(s_max, 1e-30)))
        if q_eff > 0:
            C_o_eq = (C_nz_orig / rm_w[:, None]) / un_w[:, None]
            M_unit = (U_c[:, :q_eff] / s_c[None, :q_eff]).T
            C_red_work = Vt_c[:q_eff, :]
            C_red_orig = M_unit @ C_o_eq
            if q_orig == 1 and q_eff == 1 and _compute_omnibus:
                single_row_scale = (float(U_c[0, 0]), float(un_w[0]) / float(s_c[0]))
        else:
            C_red_work = np.zeros((0, F), dtype=np.float64)
            C_red_orig = np.zeros((0, F), dtype=np.float64)
    else:
        q_eff = 0
        C_red_work = np.zeros((0, F), dtype=np.float64)
        C_red_orig = np.zeros((0, F), dtype=np.float64)

    # Enumerate active contrast blocks: key = "omni" or row index r (int)
    eval_blocks: list[tuple[str | int, np.ndarray, np.ndarray]] = []
    if _compute_omnibus and omnibus_estimable and q_eff > 0:
        eval_blocks.append(("omni", C_red_work, C_red_orig))
    row_c_scales = np.zeros(q_orig, dtype=np.float64)
    for r in range(q_orig):
        c_w_r = C_work_all[r : r + 1]
        c_o_r = C_eff[r : r + 1]
        c_scale = float(np.max(np.abs(c_w_r)))
        row_c_scales[r] = c_scale
        if (not row_estimable[r]) or c_scale == 0.0:
            continue
        if q_orig == 1 and single_row_scale is not None:
            continue
        eval_blocks.append((r, c_w_r / c_scale, c_o_r / c_scale))

    max_block_q = max((blk[1].shape[0] for blk in eval_blocks), default=1)
    n_eval_blocks = len(eval_blocks)

    # Step 3: Adaptive gene-chunked Stage-1 sandwich streaming (both standard and per-gene exact copies!)
    P_global = len(np.unique(clusters_eff)) if clusters_eff is not None else N
    use_per_gene_copies = False
    layout_specs: list[dict[str, Any]] = []

    if clusters_eff is not None and cl_w is None and G > 0:
        from ._nb_copies import _classes, _selection

        fields_pg = [clusters_eff, X_in] if groups_eff is None else [clusters_eff, X_in, groups_eff]
        design_ids_pg = _classes(fields_pg)
        if int(np.gcd.reduce(np.bincount(design_ids_pg))) > 1:
            if _has_per_gene_exact_copies(Y_safe, O_safe, design_ids_pg, clusters_eff):
                strata_pg = _classes((design_ids_pg, sample_w))
                if int(np.gcd.reduce(np.bincount(strata_pg))) > 1:
                    all_s = np.arange(N, dtype=np.int64)
                    layout_map: dict[bytes | None, tuple[np.ndarray, list[int]]] = {}
                    for g_i in range(G):
                        if invalid_input[g_i]:
                            key_g = None
                            idx_g = all_s
                        else:
                            keep_g, _ = _selection(_classes((strata_pg, O_safe[g_i], Y_safe[g_i])))
                            if keep_g is None:
                                key_g = None
                                idx_g = all_s
                            else:
                                key_g = keep_g.tobytes()
                                idx_g = keep_g
                        if key_g not in layout_map:
                            layout_map[key_g] = (idx_g, [])
                        layout_map[key_g][1].append(g_i)
                    if len(layout_map) > 1 or (None not in layout_map):
                        use_per_gene_copies = True
                        _, cl_inv_global = np.unique(clusters_eff, return_inverse=True)
                        for idx_l, rows_list in layout_map.values():
                            rows_l = np.asarray(rows_list, dtype=np.int64)
                            owned_l = np.zeros(G, dtype=bool)
                            owned_l[rows_l] = True
                            cl_sub = clusters_eff[idx_l]
                            cl_l = None if len(np.unique(cl_sub)) == idx_l.size else cl_sub
                            canon_cl_l = cl_inv_global[idx_l] if cl_l is None else None
                            X_work_l = np.ascontiguousarray(X_work[idx_l])
                            inv_l = _prep_layout_design_invariants(
                                X_work_l,
                                grp_inv[idx_l],
                                K_grp,
                                cl_l,
                                sample_w[idx_l],
                                None,
                                need_q_svd=(fit_is_sep is None),
                            )
                            layout_specs.append(
                                {
                                    "idx_l": idx_l,
                                    "rows_l": rows_l,
                                    "owned_l": owned_l,
                                    "X_in": X_eff[idx_l],
                                    "X_work": X_work_l,
                                    "grp_inv": grp_inv[idx_l],
                                    "clusters": cl_l,
                                    "sample_w": sample_w[idx_l],
                                    "cl_w": None,
                                    "X_od": None if X_od_full is None else np.ascontiguousarray(X_od_full[idx_l]),
                                    "canon_cl_l": canon_cl_l,
                                    "inv": inv_l,
                                }
                            )

    need_icc_any = (fit_is_sep is None) or bool(np.any(fit_is_sep))

    def _alloc_stage1_buffers(P_buf: int) -> dict[str | int, dict[str, Any]]:
        bufs: dict[str | int, dict[str, Any]] = {}
        for blk_key, C_blk, _ in eval_blocks:
            qb = C_blk.shape[0]
            bufs[blk_key] = {
                "theta_g": np.empty((G, qb), dtype=np.float64),
                "V_sand": np.empty((G, qb, qb), dtype=np.float64),
                "V_mod": np.empty((G, qb, qb), dtype=np.float64),
                "V_pois": np.empty((G, qb, qb), dtype=np.float64),
                "eta_eff": np.empty(G, dtype=np.float64),
                "cluster_replicated": np.zeros(G, dtype=bool),
                "mean_mu": np.empty(G, dtype=np.float64),
                "max_cl_lev": np.zeros(G, dtype=np.float64),
                "Z_cluster_scores": (
                    np.zeros((G, P_buf, qb), dtype=np.float64) if eb_mode == "matrix_eb" else None
                ),
            }
        return bufs

    def _merge_sep_cache(
        dst: dict[str, Any] | None,
        src: dict[str, Any] | None,
        beta_sep_full: np.ndarray,
    ) -> dict[str, Any] | None:
        if src is None:
            return dst
        if dst is None:
            out_c = dict(src)
            out_c["per_gene"] = dict(src["per_gene"])
            out_c["beta_sep"] = beta_sep_full
            return out_c
        dst["per_gene"].update(src["per_gene"])
        return dst

    block_results: dict[str | int, dict[str, Any]] = {}

    if not use_per_gene_copies:
        inv_single = _prep_layout_design_invariants(
            X_work,
            grp_inv,
            K_grp,
            clusters_eff,
            sample_w,
            cl_w,
            need_q_svd=(fit_is_sep is None),
        )
        valid_gene_global = _compute_valid_gene_mask(
            Y_safe, inv_single["cl_order"], inv_single["cl_starts"], invalid_input
        )
        global_med_phi = (
            np.median(np.maximum(phi_safe[valid_gene_global], 1e-4), axis=0)
            if np.any(valid_gene_global)
            else np.full(K_grp, 0.1, dtype=np.float64)
        )
        G_chunk = _compute_gene_chunk_size(
            G, N, F, max_block_q, clustered=(clusters_eff is not None), chunk_size=_chunk_size
        )

        if n_eval_blocks == 0 or G == 0:
            mu_full = np.empty((G, N), dtype=np.float64)
            for g0 in range(0, G, G_chunk):
                g1 = min(g0 + G_chunk, G)
                mu_full[g0:g1] = np.exp(np.clip(O_safe[g0:g1] + beta_work[g0:g1] @ X_work.T, -20.0, 40.0))
            is_separated_global = np.zeros(G, dtype=bool)
            firth_conv_global = np.ones(G, dtype=bool)
        else:
            block_des: dict[str | int, dict[str, Any]] = {
                blk_key: _prepare_contrast_block_design(
                    X_work,
                    C_blk,
                    clusters_eff,
                    X_pinv=inv_single["X_pinv"],
                    design_hat=inv_single["design_hat"],
                )
                for blk_key, C_blk, _ in eval_blocks
            }
            use_icc_single = (clusters_eff is not None) and need_icc_any
            beta_sep_ref = beta_od_full if (X_od_full is not None and Q_rot_full is not None and beta_od_full is not None) else beta_work
            sep_cache_global: dict[str, Any] | None = None
            is_diag_full = (
                (X_od_full is not None and Q_rot_full is not None and beta_od_full is not None)
                or bool(np.all(np.count_nonzero(X_work, axis=1) <= 1))
            )
            use_uncl_fast_sep = (
                (clusters_eff is None)
                and (not is_diag_full)
                and (backend != "python")
                and _native_sep_helpers_available(backend)
                and any(blk[1].shape[0] == 1 for blk in eval_blocks)
            )

            # Check whether all dispersion groups have n_eff_k >= 100 (where phi_raw == phi_group identically)
            all_groups_large_n = True
            if fit_phi_raw is None and np.isfinite(c_huber):
                for k_idx in range(K_grp):
                    idx_k = inv_single["grp_masks"][k_idx]
                    nk = int(idx_k.size)
                    if nk == 0:
                        continue
                    if cl_w is None:
                        n_eff_k = float(nk)
                    else:
                        wk_r = np.maximum(cl_w[idx_k], 0.0)
                        wk_s = float(np.sum(wk_r))
                        if wk_s > 0.0:
                            wk_n = wk_r / wk_s
                            wk_q = float(np.sum(wk_n * wk_n))
                            n_eff_k = (1.0 / wk_q) if wk_q > 0.0 else float(nk)
                        else:
                            n_eff_k = float(nk)
                    if n_eff_k < 100.0:
                        all_groups_large_n = False
                        break

            use_native_mc1d = (
                (not _compute_omnibus)
                and (eb_mode != "matrix_eb")
                and (backend != "python")
                and (_chunk_size is None)
                and (fit_is_sep is not None)
                and (fit_firth_conv is not None)
                and ((fit_phi_raw is not None) or (not np.isfinite(c_huber)) or all_groups_large_n)
                and _native_multicontrast_1d_available(backend)
            )

            if use_native_mc1d:
                # Native OpenMP C++20 multi-contrast 1-D fast path (Schur FE Path A + Dense/Woodbury Path B)
                # Evaluates all non-separated valid genes across Q 1-D contrasts in < 512 KB/thread scratch!
                C_w_eval = np.ascontiguousarray(np.vstack([blk[1] for blk in eval_blocks]), dtype=np.float64)
                C_o_eval = np.ascontiguousarray(np.vstack([blk[2] for blk in eval_blocks]), dtype=np.float64)
                gene_mask_nat = valid_gene_global & (~fit_is_sep)
                off_nat = (
                    (off if off_ok else np.zeros(N, dtype=np.float64))
                    if off.ndim == 1
                    else O_safe
                )
                fm_nat = True if fast_moments is None else bool(fast_moments)
                phi_raw_nat = fit_phi_raw if fit_phi_raw is not None else phi_safe
                nat_out = _eval_multicontrast_1d_native(
                    Y_safe,
                    X_work,
                    off_nat,
                    beta_work,
                    phi_safe,
                    inv_single["sw_hw"],
                    C_w_eval,
                    phi_raw_group=phi_raw_nat,
                    obs_weights=cl_w,
                    groups=(grp_inv if K_grp > 1 else None),
                    clusters=inv_single["cl_inv"],
                    gene_mask=gene_mask_nat,
                    X_raw=(X_eff if clusters_eff is None else None),
                    contrasts_raw=(C_o_eval if clusters_eff is None else None),
                    rank_x=inv_single["rank_x"],
                    c_huber=c_huber,
                    fast_moments=fm_nat,
                    n_threads=n_threads,
                    backend=backend,
                )

                # Compute mu_full in bounded chunks (zero extra copy: returned directly as out_mc["mu"]!)
                mu_full = np.empty((G, N), dtype=np.float64)
                for g0 in range(0, G, 4096):
                    g1 = min(g0 + 4096, G)
                    mu_full[g0:g1] = np.exp(np.clip(O_safe[g0:g1] + beta_work[g0:g1] @ X_work.T, -20.0, 40.0))

                within_range_global = nat_out["within_range"].copy()
                mean_mu_global = nat_out["mean_mu"].copy()
                sep_cand_idx = np.flatnonzero(valid_gene_global & fit_is_sep)
                if sep_cand_idx.size > 0:
                    eta_sep_c = O_safe[sep_cand_idx] + beta_work[sep_cand_idx] @ X_work.T
                    within_range_global[sep_cand_idx] = np.all(eta_sep_c <= 40.0, axis=1)
                    mean_mu_global[sep_cand_idx] = np.mean(mu_full[sep_cand_idx], axis=1)

                is_separated_global = valid_gene_global & within_range_global & fit_is_sep
                firth_conv_global = fit_firth_conv

                # Exact SVD fallback ONLY on rows flagged with NaN in poisson_var (ext_pois / N < F)
                nat_pv = nat_out["poisson_var"]
                ext_rows = np.any(~np.isfinite(nat_pv), axis=1) & gene_mask_nat
                if np.any(ext_rows):
                    ext_idx = np.flatnonzero(ext_rows)
                    sub_e = max(1, (32 * 1024 * 1024) // max(8 * N * F, 1))
                    for ep0 in range(0, ext_idx.size, sub_e):
                        e_sub = ext_idx[ep0 : ep0 + sub_e]
                        mu_ep = np.maximum(mu_full[e_sub], 0.0)
                        A_ep = np.sqrt(mu_ep)[:, :, None] * X_work[None, :, :]
                        _, sv_e, vt_e = np.linalg.svd(A_ep, full_matrices=False)
                        sv_max_e = np.maximum(sv_e[:, 0:1], 1e-300)
                        inv_sv_e = np.where(sv_e > 1e-14 * sv_max_e, 1.0 / np.maximum(sv_e, 1e-300), 0.0)
                        CV_ep = np.einsum("qf,gkf->gqk", C_w_eval, vt_e) * inv_sv_e[:, None, :]
                        nat_pv[e_sub] = np.maximum(np.sum(CV_ep * CV_ep, axis=2), 1e-18)

                # Compute within-donor ICC & separation cache ONLY if converged separated genes exist!
                icc_per_gene_global = None
                sep_ok_idx = np.flatnonzero(is_separated_global & valid_gene_global & firth_conv_global)
                if sep_ok_idx.size > 0:
                    rho_nat = 1.0
                    if clusters_eff is not None and inv_single["cl_inv"] is not None:
                        irl_ok_g = np.ones(G, dtype=bool) if fit_conv is None else fit_conv
                        nonsep_idx = np.flatnonzero(valid_gene_global & irl_ok_g & (~is_separated_global))
                        icc_per_gene_global = np.zeros((G, 2), dtype=np.float64)
                        if nonsep_idx.size > 0:
                            icc_des_n = inv_single["icc_des"]
                            for p0 in range(0, nonsep_idx.size, 2048):
                                sub = nonsep_idx[p0 : p0 + 2048]
                                mu_sub = mu_full[sub]
                                phi_sub = phi_safe[sub][:, grp_inv]
                                r_sub = (Y_safe[sub] - mu_sub) / np.sqrt(mu_sub + phi_sub * mu_sub * mu_sub)
                                icc_per_gene_global[sub] = _donor_icc_per_gene_fast(
                                    np.clip(r_sub, -_C_DISP, _C_DISP), icc_des_n
                                )
                            icc_num, icc_den = np.sum(icc_per_gene_global[nonsep_idx], axis=0)
                            rho_nat = float(np.clip(icc_num / icc_den, 0.0, 1.0)) if icc_den > 0.0 else 1.0
                    if (not use_uncl_fast_sep) and (n_eval_blocks > 1 or q_orig > 1):
                        mult_s = (
                            inv_single["cl_sizes"][inv_single["cl_inv"]].astype(np.float64)
                            if (clusters_eff is not None and inv_single["cl_inv"] is not None and inv_single["cl_sizes"] is not None)
                            else np.ones(N, dtype=np.float64)
                        )
                        unit_w_s = inv_single["sw_hw_base"] / mult_s
                        cl_layout_s = inv_single["cl_layout"]
                        if X_od_full is not None and Q_rot_full is not None and beta_od_full is not None:
                            X_sep_s = X_od_full
                            beta_sep_s = beta_od_full
                            Q_rot_s: np.ndarray | None = Q_rot_full
                            is_diag_s = True
                        else:
                            X_sep_s = X_work
                            beta_sep_s = beta_work
                            Q_rot_s = None
                            is_diag_s = bool(np.all(np.count_nonzero(X_work, axis=1) <= 1))
                        X_sq_s = (X_sep_s * X_sep_s) if is_diag_s else None

                        Y_sep = Y_safe[sep_ok_idx]
                        O_sep = off_1d_valid[None, :] if off_1d_valid is not None else O_safe[sep_ok_idx]
                        B_sep = beta_sep_s[sep_ok_idx]
                        phi_sep = phi_safe[sep_ok_idx][:, grp_inv]
                        mu_sep = np.exp(np.clip(O_sep + B_sep @ X_sep_s.T, -20.0, 40.0))
                        den_sep = 1.0 + phi_sep * mu_sep
                        sd_sep = np.sqrt(mu_sep * den_sep)
                        r_sep = (Y_sep - mu_sep) / sd_sep
                        if np.isfinite(c_huber):
                            a_sep, m_sep, q2_sep, _, _ = _nb_moments_ext_zero_scipy(
                                mu_sep, phi_sep, c_huber, need_r12=False
                            )
                            psi_sep = np.clip(r_sep, -c_huber, c_huber) - a_sep
                            m_sep = np.maximum(m_sep, 1e-8)
                            vpsi_sep = np.maximum(q2_sep - a_sep * a_sep, 1e-12)
                            rw_sep = unit_w_s[None, :] * np.minimum(1.0, c_huber / np.maximum(np.abs(r_sep), 1e-15))
                        else:
                            psi_sep = r_sep
                            m_sep = np.ones_like(mu_sep)
                            vpsi_sep = np.ones_like(mu_sep)
                            rw_sep = np.broadcast_to(unit_w_s[None, :], mu_sep.shape).copy()
                        bw_sep = unit_w_s[None, :] * ((mu_sep / sd_sep) ** 2) * m_sep
                        mw_sep = mult_s[None, :] * ((unit_w_s[None, :] * mu_sep / sd_sep) ** 2) * vpsi_sep
                        sc_sep = unit_w_s[None, :] * (mu_sep / sd_sep) * psi_sep

                        per_gene_s: dict[int, tuple[Any, ...]] = {}
                        for loc_i, g_abs in enumerate(sep_ok_idx):
                            if clusters_eff is not None:
                                hf_i: np.ndarray | None = None
                            else:
                                w_fish_i = unit_w_s * (mu_sep[loc_i] / den_sep[loc_i])
                                if is_diag_s:
                                    assert X_sq_s is not None
                                    hd = w_fish_i @ X_sq_s
                                    abs_hd = np.abs(hd)
                                    dm = float(np.max(abs_hd)) if abs_hd.size else 0.0
                                    keep_hd = abs_hd > 1e-12 * dm
                                    bd = np.where(keep_hd, 1.0 / np.where(keep_hd, hd, 1.0), 0.0)
                                    hf_i = np.clip(w_fish_i * (X_sq_s @ bd), 0.0, 1.0)
                                else:
                                    H_fi = (X_sep_s.T * w_fish_i[None, :]) @ X_sep_s
                                    B_fi = np.linalg.pinv(H_fi, rcond=1e-12, hermitian=True)
                                    hf_i = np.clip(w_fish_i * np.sum((X_sep_s @ B_fi) * X_sep_s, axis=1), 0.0, 1.0)
                            cr2_c = (
                                _cr2_single_gene_firth_prepare(
                                    X_sep_s, cl_layout_s, bw_sep[loc_i], sc_sep[loc_i], is_diag_X=is_diag_s
                                )
                                if (clusters_eff is not None and cl_layout_s is not None)
                                else None
                            )
                            per_gene_s[int(g_abs)] = (
                                phi_sep[loc_i],
                                mu_sep[loc_i],
                                hf_i,
                                r_sep[loc_i],
                                bw_sep[loc_i],
                                mw_sep[loc_i],
                                sc_sep[loc_i],
                                rw_sep[loc_i],
                                cr2_c,
                            )
                        sep_cache_global = {
                            "multiplicity": mult_s,
                            "rho": rho_nat,
                            "unit_w": unit_w_s,
                            "cl_layout": cl_layout_s,
                            "per_gene": per_gene_s,
                            "is_diag_des": is_diag_s,
                            "X_sep": X_sep_s,
                            "Q_rot": Q_rot_s,
                            "beta_sep": beta_sep_s,
                        }

                # Assemble Stage-1 compact views per contrast block (exact Stage 1 semantics!)
                nat_vs = nat_out["var_sand"]
                nat_mv = nat_out["model_var"]
                nat_df = nat_out["df_eff"]
                nat_ml = nat_out["max_cl_lev"]
                nat_rep = nat_out["cluster_replicated"]
                theta_all = beta_eff @ C_o_eval.T  # (G, Q_eval)
                stage1_map = {}
                for bi, (blk_key, _, _) in enumerate(eval_blocks):
                    des_b = block_des[blk_key]
                    rep_b = (
                        nat_rep[:, bi]
                        & bool(des_b["design_rep"])
                        & valid_gene_global
                        & within_range_global
                    )
                    eta_b = np.where(rep_b, nat_df[:, bi], 1.0)
                    stage1_map[blk_key] = {
                        "theta_g": theta_all[:, bi : bi + 1],
                        "V_sand": nat_vs[:, bi].reshape(G, 1, 1),
                        "V_mod": nat_mv[:, bi].reshape(G, 1, 1),
                        "V_pois": nat_pv[:, bi].reshape(G, 1, 1),
                        "eta_eff": eta_b,
                        "cluster_replicated": rep_b,
                        "mean_mu": mean_mu_global,
                        "max_cl_lev": nat_ml[:, bi],
                        "Z_cluster_scores": None,
                    }
            elif G_chunk >= G:
                # Single-chunk fast path: zero scatter overhead!
                ctx_s = _build_shared_sandwich_context(
                    Y_safe=Y_safe,
                    O_safe=O_safe,
                    X_in=X_eff,
                    X_work=X_work,
                    beta_safe=beta_eff,
                    beta_work=beta_work,
                    phi_safe=phi_safe,
                    grp_inv=grp_inv,
                    clusters_eff=clusters_eff,
                    sample_w=sample_w,
                    cl_w=cl_w,
                    cl_rho=cl_rho,
                    invalid_input=invalid_input,
                    c_huber=c_huber,
                    q_orig=q_orig,
                    fit_conv=fit_conv,
                    fit_firth_conv=fit_firth_conv,
                    fit_is_separated=fit_is_sep,
                    fast_moments=fast_moments,
                    backend=backend,
                    X_od=X_od_full,
                    Q_rot=Q_rot_full,
                    beta_od=beta_od_full,
                    design_invariants=inv_single,
                    global_med_phi=global_med_phi,
                    compute_icc_per_gene=use_icc_single,
                    defer_firth_verify=(fit_firth_conv is None),
                    build_sep_cache=((not use_uncl_fast_sep) and (n_eval_blocks > 1 or q_orig > 1)),
                    phi_raw_group_pre=fit_phi_raw,
                    n_threads=n_threads,
                )
                mu_full = ctx_s["mu"]
                valid_gene_global = ctx_s["valid_gene"]
                within_range_global = ctx_s["within_range"]
                is_separated_global = ctx_s["is_separated"]
                firth_conv_global = ctx_s["firth_converged"]
                icc_per_gene_global = ctx_s["icc_per_gene"]
                sep_cache_global = _merge_sep_cache(None, ctx_s["sep_gene_cache"], beta_sep_ref)
                stage1_map: dict[str | int, dict[str, Any]] = {}
                for blk_key, C_blk, C_orig_blk in eval_blocks:
                    des_b = block_des[blk_key]
                    stage1_map[blk_key] = _evaluate_contrast_block_stage1(
                        C_block=C_blk,
                        C_orig_block=C_orig_blk,
                        beta_orig=beta_eff,
                        X=X_work,
                        mu=mu_full,
                        clusters=clusters_eff,
                        cl_inv=inv_single["cl_inv"],
                        P=inv_single["P"],
                        valid_gene=valid_gene_global,
                        within_range=within_range_global,
                        rank_x=inv_single["rank_x"],
                        c_huber=c_huber,
                        eb_mode=eb_mode,
                        design_rep=des_b["design_rep"],
                        u_scalar=ctx_s["u_scalar"],
                        bread_w=ctx_s["bread_w"],
                        meat_model_w=ctx_s["meat_model_w"],
                        B_all=ctx_s["B_all"],
                        B_half=ctx_s["B_half"],
                        H_half=ctx_s["H_half"],
                        U_h=ctx_s["U_h"],
                        pos_h=ctx_s["pos_h"],
                        d_max_h=ctx_s["d_max_h"],
                        h_raw_all=ctx_s["h_raw_all"],
                        A_tilde=ctx_s["A_tilde"],
                        a_bp_list=ctx_s["a_bp_list"],
                        pois_sv=ctx_s["pois_sv"],
                        pois_vt=ctx_s["pois_vt"],
                        cluster_cache=ctx_s["cluster_cache"],
                        At_T_inv=ctx_s["At_T_inv"],
                        At_T_inv_ok=ctx_s["At_T_inv_ok"],
                        K_g_cached=ctx_s["K_g_cached"],
                        E_pr=des_b["E_pr"],
                    )
                del ctx_s
            else:
                # Bounded-RAM gene-chunked streaming path (< ~128 MB working context per chunk!)
                mu_full = np.empty((G, N), dtype=np.float64)
                within_range_global = np.zeros(G, dtype=bool)
                is_separated_global = np.zeros(G, dtype=bool)
                firth_conv_global = np.ones(G, dtype=bool)
                icc_per_gene_global = (
                    np.zeros((G, 2), dtype=np.float64) if use_icc_single else None
                )
                stage1_map = _alloc_stage1_buffers(inv_single["P"])
                for g0 in range(0, G, G_chunk):
                    g1 = min(g0 + G_chunk, G)
                    g_ids = np.arange(g0, g1, dtype=np.int64)
                    ctx_c = _build_shared_sandwich_context(
                        Y_safe=Y_safe[g0:g1],
                        O_safe=O_safe[g0:g1],
                        X_in=X_eff,
                        X_work=X_work,
                        beta_safe=beta_eff[g0:g1],
                        beta_work=beta_work[g0:g1],
                        phi_safe=phi_safe[g0:g1],
                        grp_inv=grp_inv,
                        clusters_eff=clusters_eff,
                        sample_w=sample_w,
                        cl_w=cl_w,
                        cl_rho=cl_rho,
                        invalid_input=invalid_input[g0:g1],
                        c_huber=c_huber,
                        q_orig=q_orig,
                        fit_conv=(None if fit_conv is None else fit_conv[g0:g1]),
                        fit_firth_conv=(None if fit_firth_conv is None else fit_firth_conv[g0:g1]),
                        fit_is_separated=(None if fit_is_sep is None else fit_is_sep[g0:g1]),
                        fast_moments=fast_moments,
                        backend=backend,
                        X_od=X_od_full,
                        Q_rot=Q_rot_full,
                        beta_od=(None if beta_od_full is None else beta_od_full[g0:g1]),
                        design_invariants=inv_single,
                        global_med_phi=global_med_phi,
                        gene_indices=g_ids,
                        compute_icc_per_gene=use_icc_single,
                        defer_firth_verify=(fit_firth_conv is None),
                        build_sep_cache=((not use_uncl_fast_sep) and (n_eval_blocks > 1 or q_orig > 1)),
                        phi_raw_group_pre=(None if fit_phi_raw is None else fit_phi_raw[g0:g1]),
                        n_threads=n_threads,
                    )
                    mu_full[g0:g1] = ctx_c["mu"]
                    valid_gene_global[g0:g1] = ctx_c["valid_gene"]
                    within_range_global[g0:g1] = ctx_c["within_range"]
                    is_separated_global[g0:g1] = ctx_c["is_separated"]
                    firth_conv_global[g0:g1] = ctx_c["firth_converged"]
                    if icc_per_gene_global is not None and ctx_c["icc_per_gene"] is not None:
                        icc_per_gene_global[g0:g1] = ctx_c["icc_per_gene"]
                    sep_cache_global = _merge_sep_cache(
                        sep_cache_global, ctx_c["sep_gene_cache"], beta_sep_ref
                    )
                    for blk_key, C_blk, C_orig_blk in eval_blocks:
                        des_b = block_des[blk_key]
                        s1_c = _evaluate_contrast_block_stage1(
                            C_block=C_blk,
                            C_orig_block=C_orig_blk,
                            beta_orig=beta_eff[g0:g1],
                            X=X_work,
                            mu=ctx_c["mu"],
                            clusters=clusters_eff,
                            cl_inv=inv_single["cl_inv"],
                            P=inv_single["P"],
                            valid_gene=ctx_c["valid_gene"],
                            within_range=ctx_c["within_range"],
                            rank_x=inv_single["rank_x"],
                            c_huber=c_huber,
                            eb_mode=eb_mode,
                            design_rep=des_b["design_rep"],
                            u_scalar=ctx_c["u_scalar"],
                            bread_w=ctx_c["bread_w"],
                            meat_model_w=ctx_c["meat_model_w"],
                            B_all=ctx_c["B_all"],
                            B_half=ctx_c["B_half"],
                            H_half=ctx_c["H_half"],
                            U_h=ctx_c["U_h"],
                            pos_h=ctx_c["pos_h"],
                            d_max_h=ctx_c["d_max_h"],
                            h_raw_all=ctx_c["h_raw_all"],
                            A_tilde=ctx_c["A_tilde"],
                            a_bp_list=ctx_c["a_bp_list"],
                            pois_sv=ctx_c["pois_sv"],
                            pois_vt=ctx_c["pois_vt"],
                            cluster_cache=ctx_c["cluster_cache"],
                            At_T_inv=ctx_c["At_T_inv"],
                            At_T_inv_ok=ctx_c["At_T_inv_ok"],
                            K_g_cached=ctx_c["K_g_cached"],
                            E_pr=des_b["E_pr"],
                        )
                        dst_b = stage1_map[blk_key]
                        dst_b["theta_g"][g0:g1] = s1_c["theta_g"]
                        dst_b["V_sand"][g0:g1] = s1_c["V_sand"]
                        dst_b["V_mod"][g0:g1] = s1_c["V_mod"]
                        dst_b["V_pois"][g0:g1] = s1_c["V_pois"]
                        dst_b["eta_eff"][g0:g1] = s1_c["eta_eff"]
                        dst_b["cluster_replicated"][g0:g1] = s1_c["cluster_replicated"]
                        dst_b["mean_mu"][g0:g1] = s1_c["mean_mu"]
                        dst_b["max_cl_lev"][g0:g1] = s1_c["max_cl_lev"]
                        if dst_b["Z_cluster_scores"] is not None and s1_c["Z_cluster_scores"] is not None:
                            dst_b["Z_cluster_scores"][g0:g1] = s1_c["Z_cluster_scores"]
                    del ctx_c

            # Global R2-2 bounded Firth replay when reused/legacy fit omitted `firth_converged`
            if fit_firth_conv is None:
                sep_verify_g = is_separated_global & valid_gene_global
                if np.any(sep_verify_g):
                    irl_ok_g = np.ones(G, dtype=bool) if fit_conv is None else fit_conv
                    nonsep_g = valid_gene_global & irl_ok_g & (~is_separated_global)
                    mult_g = (
                        inv_single["cl_sizes"][inv_single["cl_inv"]].astype(np.float64)
                        if (clusters_eff is not None and inv_single["cl_inv"] is not None and inv_single["cl_sizes"] is not None)
                        else np.ones(N, dtype=np.float64)
                    )
                    unit_w_g = inv_single["sw_hw_base"] / mult_g
                    first_blk = eval_blocks[0][0]
                    firth_conv_global = _replay_firth_convergence(
                        Y_safe,
                        O_safe,
                        X_work,
                        phi_safe,
                        grp_inv,
                        unit_w_g,
                        sep_verify_g,
                        nonsep_g,
                        stage1_map[first_blk]["mean_mu"],
                        c_huber,
                    )

            # Build compact native unclustered separated-gene cache ONCE across all 1-D contrasts
            if use_uncl_fast_sep:
                sep_ok_idx_uf = np.flatnonzero(is_separated_global & valid_gene_global & firth_conv_global)
                if sep_ok_idx_uf.size > 0:
                    sep_cache_global = _build_unclustered_sep_fast_cache(
                        sep_ok_idx=sep_ok_idx_uf,
                        Y_safe=Y_safe,
                        O_safe=O_safe,
                        off_1d=off_1d_valid,
                        X_work=X_work,
                        X_in=X_eff,
                        beta_work=beta_work,
                        phi_safe=phi_safe,
                        grp_inv=grp_inv,
                        unit_w_s=inv_single["sw_hw_base"],
                        c_huber=c_huber,
                        eval_blocks=eval_blocks,
                        n_threads=n_threads,
                        backend=backend,
                    )

            # Finalize global within-donor ICC into sep_cache_global (identical to unchunked!)
            if sep_cache_global is not None and icc_per_gene_global is not None:
                irl_ok_g = np.ones(G, dtype=bool) if fit_conv is None else fit_conv
                nonsep_g = valid_gene_global & irl_ok_g & (~is_separated_global)
                if np.any(nonsep_g):
                    icc_num, icc_den = np.sum(icc_per_gene_global[nonsep_g], axis=0)
                    sep_cache_global["rho"] = (
                        float(np.clip(icc_num / icc_den, 0.0, 1.0)) if icc_den > 0.0 else 1.0
                    )

            # Global Stage 2 on compact Stage-1 tensors (once per active contrast block!)
            for bi, (blk_key, C_blk, C_orig_blk) in enumerate(eval_blocks):
                des_b = block_des[blk_key]
                s1_b = stage1_map[blk_key]
                block_results[blk_key] = _evaluate_contrast_block_stage2(
                    C_block=C_blk,
                    beta_work=beta_work,
                    Y_safe=Y_safe,
                    O_safe=O_safe,
                    X=X_work,
                    mu=mu_full,
                    phi_group=phi_safe,
                    grp_inv=grp_inv,
                    clusters=clusters_eff,
                    cl_inv=inv_single["cl_inv"],
                    P=inv_single["P"],
                    sw_hw=inv_single["sw_hw"],
                    valid_gene=valid_gene_global,
                    within_range=within_range_global,
                    is_separated=is_separated_global,
                    design_rep=des_b["design_rep"],
                    L_des=des_b["L_des"],
                    p_lev=des_b["p_lev"],
                    c_huber=c_huber,
                    eb_small_n_threshold=eb_small_n_threshold,
                    eb_mode=eb_mode,
                    allow_underdispersion=allow_underdispersion,
                    invalid_input=invalid_input,
                    theta_g=s1_b["theta_g"],
                    V_sand=s1_b["V_sand"],
                    V_mod=s1_b["V_mod"],
                    V_pois=s1_b["V_pois"],
                    eta_eff=s1_b["eta_eff"],
                    cluster_replicated=s1_b["cluster_replicated"],
                    mean_mu=s1_b["mean_mu"],
                    max_cl_lev=s1_b["max_cl_lev"],
                    Z_cluster_scores=s1_b["Z_cluster_scores"],
                    icc_per_gene=icc_per_gene_global,
                    sw_hw_base=inv_single["sw_hw_base"],
                    fit_converged=fit_conv,
                    firth_converged=firth_conv_global,
                    sep_gene_cache=sep_cache_global,
                    X_od=X_od_full,
                    Q_rot=Q_rot_full,
                    beta_od=beta_od_full,
                    vp_chunk_size=_chunk_size,
                    cl_layout=inv_single["cl_layout"],
                    C_orig_block=C_orig_blk,
                    X_raw=X_eff,
                    off_1d=off_1d_valid,
                    contrast_pos=bi,
                    backend=backend,
                    n_threads=n_threads,
                )
    else:
        # Per-gene exact-copy streaming with exact 3-checkpoint population pooling (bounded RAM!)
        valid_gene_global = np.zeros(G, dtype=bool)
        for spec in layout_specs:
            inv_l = spec["inv"]
            rows_l = spec["rows_l"]
            valid_gene_global[rows_l] = _compute_valid_gene_mask(
                Y_safe,
                inv_l["cl_order"],
                inv_l["cl_starts"],
                invalid_input,
                sample_idx=spec["idx_l"],
                row_indices=rows_l,
            )
        global_med_phi = (
            np.median(np.maximum(phi_safe[valid_gene_global], 1e-4), axis=0)
            if np.any(valid_gene_global)
            else np.full(K_grp, 0.1, dtype=np.float64)
        )
        G_chunk_mu = _compute_gene_chunk_size(
            G, N, F, max_block_q, clustered=True, chunk_size=_chunk_size
        )
        mu_full = np.empty((G, N), dtype=np.float64)
        for g0 in range(0, G, G_chunk_mu):
            g1 = min(g0 + G_chunk_mu, G)
            mu_full[g0:g1] = np.exp(np.clip(O_safe[g0:g1] + beta_work[g0:g1] @ X_work.T, -20.0, 40.0))

        within_range_global = np.zeros(G, dtype=bool)
        is_separated_global = np.zeros(G, dtype=bool)
        firth_conv_global = np.ones(G, dtype=bool)
        icc_per_gene_pooled = np.zeros((G, 2), dtype=np.float64)

        if n_eval_blocks > 0 and G > 0:
            mixed_layouts = len(layout_specs) > 1
            stage1_pooled = _alloc_stage1_buffers(P_global)
            layout_block_des: list[dict[str | int, dict[str, Any]]] = []
            layout_sep_caches: list[dict[str, Any] | None] = []

            for spec in layout_specs:
                idx_l = spec["idx_l"]
                rows_l = spec["rows_l"]
                inv_l = spec["inv"]
                cl_l = spec["clusters"]
                canon_cl_l = spec["canon_cl_l"]
                X_work_l = spec["X_work"]
                X_in_l = spec["X_in"]
                grp_inv_l = spec["grp_inv"]
                X_od_l = spec["X_od"]
                beta_sep_l = beta_od_full if (X_od_l is not None and Q_rot_full is not None and beta_od_full is not None) else beta_work

                des_l: dict[str | int, dict[str, Any]] = {
                    blk_key: _prepare_contrast_block_design(
                        X_work_l,
                        C_blk,
                        cl_l,
                        X_pinv=inv_l["X_pinv"],
                        design_hat=inv_l["design_hat"],
                    )
                    for blk_key, C_blk, _ in eval_blocks
                }
                layout_block_des.append(des_l)

                G_chunk_l = _compute_gene_chunk_size(
                    rows_l.size,
                    idx_l.size,
                    F,
                    max_block_q,
                    clustered=(cl_l is not None),
                    chunk_size=_chunk_size,
                )
                sep_cache_l: dict[str, Any] | None = None
                for p0 in range(0, rows_l.size, G_chunk_l):
                    sub_rows = rows_l[p0 : p0 + G_chunk_l]
                    Y_sub = np.ascontiguousarray(Y_safe[sub_rows][:, idx_l])
                    O_sub = np.ascontiguousarray(O_safe[sub_rows][:, idx_l])
                    ctx_c = _build_shared_sandwich_context(
                        Y_safe=Y_sub,
                        O_safe=O_sub,
                        X_in=X_in_l,
                        X_work=X_work_l,
                        beta_safe=beta_eff[sub_rows],
                        beta_work=beta_work[sub_rows],
                        phi_safe=phi_safe[sub_rows],
                        grp_inv=grp_inv_l,
                        clusters_eff=cl_l,
                        sample_w=spec["sample_w"],
                        cl_w=None,
                        cl_rho=cl_rho,
                        invalid_input=invalid_input[sub_rows],
                        c_huber=c_huber,
                        q_orig=q_orig,
                        fit_conv=(None if fit_conv is None else fit_conv[sub_rows]),
                        fit_firth_conv=(None if fit_firth_conv is None else fit_firth_conv[sub_rows]),
                        fit_is_separated=(None if fit_is_sep is None else fit_is_sep[sub_rows]),
                        fast_moments=fast_moments,
                        backend=backend,
                        X_od=X_od_l,
                        Q_rot=Q_rot_full,
                        beta_od=(None if beta_od_full is None else beta_od_full[sub_rows]),
                        design_invariants=inv_l,
                        global_med_phi=global_med_phi,
                        gene_indices=sub_rows,
                        compute_icc_per_gene=(cl_l is not None and need_icc_any),
                        defer_firth_verify=(fit_firth_conv is None),
                        build_sep_cache=(n_eval_blocks > 1 or q_orig > 1),
                        phi_raw_group_pre=(None if fit_phi_raw is None else fit_phi_raw[sub_rows]),
                        n_threads=n_threads,
                    )
                    valid_gene_global[sub_rows] = ctx_c["valid_gene"]
                    within_range_global[sub_rows] = ctx_c["within_range"]
                    is_separated_global[sub_rows] = ctx_c["is_separated"]
                    firth_conv_global[sub_rows] = ctx_c["firth_converged"]
                    if ctx_c["icc_per_gene"] is not None:
                        icc_per_gene_pooled[sub_rows] = ctx_c["icc_per_gene"]
                    sep_cache_l = _merge_sep_cache(sep_cache_l, ctx_c["sep_gene_cache"], beta_sep_l)

                    # Checkpoint 1 (pooled across layouts directly in single-pass Stage 1!)
                    for blk_key, C_blk, C_orig_blk in eval_blocks:
                        des_b = des_l[blk_key]
                        s1_c = _evaluate_contrast_block_stage1(
                            C_block=C_blk,
                            C_orig_block=C_orig_blk,
                            beta_orig=beta_eff[sub_rows],
                            X=X_work_l,
                            mu=ctx_c["mu"],
                            clusters=cl_l,
                            cl_inv=inv_l["cl_inv"],
                            P=inv_l["P"],
                            valid_gene=ctx_c["valid_gene"],
                            within_range=ctx_c["within_range"],
                            rank_x=inv_l["rank_x"],
                            c_huber=c_huber,
                            eb_mode=eb_mode,
                            design_rep=des_b["design_rep"],
                            u_scalar=ctx_c["u_scalar"],
                            bread_w=ctx_c["bread_w"],
                            meat_model_w=ctx_c["meat_model_w"],
                            B_all=ctx_c["B_all"],
                            B_half=ctx_c["B_half"],
                            H_half=ctx_c["H_half"],
                            U_h=ctx_c["U_h"],
                            pos_h=ctx_c["pos_h"],
                            d_max_h=ctx_c["d_max_h"],
                            h_raw_all=ctx_c["h_raw_all"],
                            A_tilde=ctx_c["A_tilde"],
                            a_bp_list=ctx_c["a_bp_list"],
                            pois_sv=ctx_c["pois_sv"],
                            pois_vt=ctx_c["pois_vt"],
                            cluster_cache=ctx_c["cluster_cache"],
                            At_T_inv=ctx_c["At_T_inv"],
                            At_T_inv_ok=ctx_c["At_T_inv_ok"],
                            K_g_cached=ctx_c["K_g_cached"],
                            E_pr=des_b["E_pr"],
                        )
                        dst_b = stage1_pooled[blk_key]
                        dst_b["theta_g"][sub_rows] = s1_c["theta_g"]
                        dst_b["V_sand"][sub_rows] = s1_c["V_sand"]
                        dst_b["V_mod"][sub_rows] = s1_c["V_mod"]
                        dst_b["V_pois"][sub_rows] = s1_c["V_pois"]
                        dst_b["eta_eff"][sub_rows] = s1_c["eta_eff"]
                        dst_b["cluster_replicated"][sub_rows] = s1_c["cluster_replicated"]
                        dst_b["mean_mu"][sub_rows] = s1_c["mean_mu"]
                        dst_b["max_cl_lev"][sub_rows] = s1_c["max_cl_lev"]
                        if dst_b["Z_cluster_scores"] is not None and s1_c["Z_cluster_scores"] is not None:
                            if cl_l is None and canon_cl_l is not None:
                                dst_b["Z_cluster_scores"][sub_rows[:, None], canon_cl_l[None, :], :] = (
                                    s1_c["Z_cluster_scores"]
                                )
                            else:
                                dst_b["Z_cluster_scores"][sub_rows] = s1_c["Z_cluster_scores"]
                    del ctx_c
                layout_sep_caches.append(sep_cache_l)

            # Global R2-2 bounded Firth replay per layout if `firth_converged` was omitted
            if fit_firth_conv is None:
                sep_verify_g = is_separated_global & valid_gene_global
                if np.any(sep_verify_g):
                    irl_ok_g = np.ones(G, dtype=bool) if fit_conv is None else fit_conv
                    nonsep_g = valid_gene_global & irl_ok_g & (~is_separated_global)
                    first_blk = eval_blocks[0][0]
                    for spec in layout_specs:
                        inv_l = spec["inv"]
                        cl_l = spec["clusters"]
                        mask_l = sep_verify_g & spec["owned_l"]
                        if not np.any(mask_l):
                            continue
                        mult_l = (
                            inv_l["cl_sizes"][inv_l["cl_inv"]].astype(np.float64)
                            if (cl_l is not None and inv_l["cl_inv"] is not None and inv_l["cl_sizes"] is not None)
                            else np.ones(spec["idx_l"].size, dtype=np.float64)
                        )
                        unit_w_l = inv_l["sw_hw_base"] / mult_l
                        fc_l = _replay_firth_convergence(
                            Y_safe,
                            O_safe,
                            spec["X_work"],
                            phi_safe,
                            spec["grp_inv"],
                            unit_w_l,
                            mask_l,
                            nonsep_g,
                            stage1_pooled[first_blk]["mean_mu"],
                            c_huber,
                            sample_idx=spec["idx_l"],
                        )
                        firth_conv_global[mask_l] = fc_l[mask_l]

            # Checkpoint 3 (pooled within-donor ICC across all layouts)
            irl_ok_g = np.ones(G, dtype=bool) if fit_conv is None else fit_conv
            nonsep_g = valid_gene_global & irl_ok_g & (~is_separated_global)
            icc_num_p, icc_den_p = np.sum(icc_per_gene_pooled[nonsep_g], axis=0) if np.any(nonsep_g) else (0.0, 0.0)
            rho_pooled = float(np.clip(icc_num_p / icc_den_p, 0.0, 1.0)) if icc_den_p > 0.0 else 1.0
            for sc_l in layout_sep_caches:
                if sc_l is not None:
                    sc_l["rho"] = rho_pooled

            # Stage 2 per contrast block (Checkpoint 2 pooled across layouts when mixed!)
            fth_ok_g = firth_conv_global
            conv_ok_g = np.where(is_separated_global, fth_ok_g, irl_ok_g)
            for blk_key, C_blk, C_orig_blk in eval_blocks:
                s1_b = stage1_pooled[blk_key]
                qb = C_blk.shape[0]
                if not mixed_layouts:
                    spec0 = layout_specs[0]
                    inv0 = spec0["inv"]
                    des0 = layout_block_des[0][blk_key]
                    off_1d_0 = (
                        None
                        if off_1d_valid is None
                        else np.ascontiguousarray(off_1d_valid[spec0["idx_l"]])
                    )
                    block_results[blk_key] = _evaluate_contrast_block_stage2(
                        C_block=C_blk,
                        beta_work=beta_work,
                        Y_safe=Y_safe,
                        O_safe=O_safe,
                        X=spec0["X_work"],
                        mu=mu_full,
                        phi_group=phi_safe,
                        grp_inv=spec0["grp_inv"],
                        clusters=spec0["clusters"],
                        cl_inv=inv0["cl_inv"],
                        P=inv0["P"],
                        sw_hw=inv0["sw_hw"],
                        valid_gene=valid_gene_global,
                        within_range=within_range_global,
                        is_separated=is_separated_global,
                        design_rep=des0["design_rep"],
                        L_des=des0["L_des"],
                        p_lev=des0["p_lev"],
                        c_huber=c_huber,
                        eb_small_n_threshold=eb_small_n_threshold,
                        eb_mode=eb_mode,
                        allow_underdispersion=allow_underdispersion,
                        invalid_input=invalid_input,
                        theta_g=s1_b["theta_g"],
                        V_sand=s1_b["V_sand"],
                        V_mod=s1_b["V_mod"],
                        V_pois=s1_b["V_pois"],
                        eta_eff=s1_b["eta_eff"],
                        cluster_replicated=s1_b["cluster_replicated"],
                        mean_mu=s1_b["mean_mu"],
                        max_cl_lev=s1_b["max_cl_lev"],
                        Z_cluster_scores=s1_b["Z_cluster_scores"],
                        icc_per_gene=icc_per_gene_pooled,
                        sw_hw_base=inv0["sw_hw_base"],
                        fit_converged=fit_conv,
                        firth_converged=firth_conv_global,
                        sep_gene_cache=layout_sep_caches[0],
                        X_od=spec0["X_od"],
                        Q_rot=Q_rot_full,
                        beta_od=beta_od_full,
                        sample_idx=spec0["idx_l"],
                        vp_chunk_size=_chunk_size,
                        cl_layout=inv0["cl_layout"],
                        C_orig_block=C_orig_blk,
                        X_raw=spec0["X_in"],
                        off_1d=off_1d_0,
                        backend=backend,
                        n_threads=n_threads,
                    )
                    continue

                # Checkpoint 2: pool V_prior and ratio_sm across mixed layouts
                eb_apply_b = (
                    valid_gene_global & s1_b["cluster_replicated"] & (~is_separated_global) & conv_ok_g
                )
                n_apply_b = int(np.sum(eb_apply_b))
                med_df_b = float(np.median(s1_b["eta_eff"][eb_apply_b])) if n_apply_b else float(qb)
                V_prior_pooled = np.empty_like(s1_b["V_mod"])
                ratio_sm_pooled = np.empty(G, dtype=np.float64)
                for spec in layout_specs:
                    inv_l = spec["inv"]
                    rows_l = spec["rows_l"]
                    Vp_l, rsm_l = _compute_v_prior_and_ratio(
                        C_block=C_blk,
                        X=spec["X_work"],
                        mu=mu_full,
                        phi_group=phi_safe,
                        grp_inv=spec["grp_inv"],
                        sw_hw=inv_l["sw_hw"],
                        clusters=spec["clusters"],
                        V_sand=s1_b["V_sand"],
                        V_mod=s1_b["V_mod"],
                        mean_mu=s1_b["mean_mu"],
                        eb_apply=eb_apply_b,
                        n_apply=n_apply_b,
                        med_df=med_df_b,
                        eb_small_n_threshold=eb_small_n_threshold,
                        owned=spec["owned_l"],
                        sample_idx=spec["idx_l"],
                        vp_chunk_size=_chunk_size,
                        C_orig_block=C_orig_blk,
                        X_raw=spec["X_in"],
                        backend=backend,
                        n_threads=n_threads,
                    )
                    V_prior_pooled[rows_l] = Vp_l[rows_l]
                    ratio_sm_pooled[rows_l] = rsm_l[rows_l]

                merged_b: dict[str, Any] = {}
                meb_merged: dict[str, Any] | None = None
                for li, spec in enumerate(layout_specs):
                    inv_l = spec["inv"]
                    rows_l = spec["rows_l"]
                    des_b = layout_block_des[li][blk_key]
                    off_1d_l = (
                        None
                        if off_1d_valid is None
                        else np.ascontiguousarray(off_1d_valid[spec["idx_l"]])
                    )
                    res_l = _evaluate_contrast_block_stage2(
                        C_block=C_blk,
                        beta_work=beta_work,
                        Y_safe=Y_safe,
                        O_safe=O_safe,
                        X=spec["X_work"],
                        mu=mu_full,
                        phi_group=phi_safe,
                        grp_inv=spec["grp_inv"],
                        clusters=spec["clusters"],
                        cl_inv=inv_l["cl_inv"],
                        P=inv_l["P"],
                        sw_hw=inv_l["sw_hw"],
                        valid_gene=valid_gene_global,
                        within_range=within_range_global,
                        is_separated=is_separated_global,
                        design_rep=des_b["design_rep"],
                        L_des=des_b["L_des"],
                        p_lev=des_b["p_lev"],
                        c_huber=c_huber,
                        eb_small_n_threshold=eb_small_n_threshold,
                        eb_mode=eb_mode,
                        allow_underdispersion=allow_underdispersion,
                        invalid_input=invalid_input,
                        theta_g=s1_b["theta_g"],
                        V_sand=s1_b["V_sand"],
                        V_mod=s1_b["V_mod"],
                        V_pois=s1_b["V_pois"],
                        eta_eff=s1_b["eta_eff"],
                        cluster_replicated=s1_b["cluster_replicated"],
                        mean_mu=s1_b["mean_mu"],
                        max_cl_lev=s1_b["max_cl_lev"],
                        Z_cluster_scores=s1_b["Z_cluster_scores"],
                        icc_per_gene=icc_per_gene_pooled,
                        sw_hw_base=inv_l["sw_hw_base"],
                        fit_converged=fit_conv,
                        firth_converged=firth_conv_global,
                        sep_gene_cache=layout_sep_caches[li],
                        X_od=spec["X_od"],
                        Q_rot=Q_rot_full,
                        beta_od=beta_od_full,
                        owned=spec["owned_l"],
                        precomputed_v_prior=V_prior_pooled,
                        precomputed_ratio_sm=ratio_sm_pooled,
                        sample_idx=spec["idx_l"],
                        vp_chunk_size=_chunk_size,
                        cl_layout=inv_l["cl_layout"],
                        C_orig_block=C_orig_blk,
                        X_raw=spec["X_in"],
                        off_1d=off_1d_l,
                        backend=backend,
                        n_threads=n_threads,
                    )
                    for key_r, val_r in res_l.items():
                        if key_r == "matrix_eb_info":
                            if val_r is not None:
                                if meb_merged is None:
                                    meb_merged = dict(val_r)
                                    for mk in ("nu0_gene", "omega0"):
                                        if mk in val_r and val_r[mk] is not None:
                                            meb_merged[mk] = np.empty_like(val_r[mk])
                                for mk in ("nu0_gene", "omega0"):
                                    if mk in val_r and val_r[mk] is not None and meb_merged is not None:
                                        meb_merged[mk][rows_l] = val_r[mk][rows_l]
                            continue
                        if key_r not in merged_b:
                            merged_b[key_r] = np.empty_like(val_r)
                        merged_b[key_r][rows_l] = val_r[rows_l]
                merged_b["matrix_eb_info"] = meb_merged
                block_results[blk_key] = merged_b

    if _compute_omnibus:
        omni = (
            block_results["omni"]
            if "omni" in block_results
            else _empty_contrast_block_result(G, q_eff, invalid_input)
        )
        omni_tm = np.asarray(omni["testable"], dtype=bool)
        omni_p = np.asarray(omni["p_omnibus"], dtype=np.float64)
        q_omnibus = np.where(
            (~omni_tm) & np.isfinite(omni_p),
            1.0,
            bh_adjust(np.where(omni_tm, omni_p, np.nan)),
        )
    else:
        omni = {
            "F_stat": np.where(invalid_input, np.nan, 0.0),
            "df1": np.where(invalid_input, np.nan, float(q_eff)),
            "df2": np.where(invalid_input, np.nan, 1.0),
            "eta_htz": np.where(invalid_input, np.nan, 1.0),
            "p_omnibus": np.where(invalid_input, np.nan, 1.0),
            "testable": np.zeros(G, dtype=bool),
            "matrix_eb_info": None,
        }
        q_omnibus = np.where(invalid_input, np.nan, 1.0)
        single_row_scale = None

    # Step 4: Single-pass per-contrast 1-D results (G, q_orig) reusing all shared quantities!
    contrast_lfc_log2 = np.zeros((G, q_orig), dtype=np.float64)
    contrast_se_log2 = np.full((G, q_orig), 1e6, dtype=np.float64)
    contrast_t_stat = np.zeros((G, q_orig), dtype=np.float64)
    contrast_df_eff = np.ones((G, q_orig), dtype=np.float64)
    contrast_p_raw = np.ones((G, q_orig), dtype=np.float64)
    contrast_q_fdr = np.ones((G, q_orig), dtype=np.float64)
    contrast_testable = np.zeros((G, q_orig), dtype=bool)
    use_np_any = (fdr_method == "np_lfdr") or (fdr_method == "bh" and ortho_multi == "on")
    use_ihw_any = fdr_method == "ihw"
    cov_ihw_mc = (
        independent_abundance_covariate(
            np.where(invalid_input[:, None], 0.0, Y),
            size_factors=sf if (log_offset is None or (off.ndim == 1 and off_ok)) else None,
        )
        if use_ihw_any
        else None
    )
    if cov_ihw_mc is not None and has_invalid:
        cov_ihw_mc = np.where(invalid_input, np.nan, cov_ihw_mc)
    ortho_multi_info_list: list[dict[str, object] | None] = [None] * q_orig
    np_lfdr_info_list: list[dict[str, object] | None] = [None] * q_orig

    for r in range(q_orig):
        c_scale = float(row_c_scales[r])
        if (not row_estimable[r]) or c_scale == 0.0:
            if has_invalid:
                contrast_lfc_log2[invalid_input, r] = np.nan
                contrast_se_log2[invalid_input, r] = np.nan
                contrast_t_stat[invalid_input, r] = np.nan
                contrast_df_eff[invalid_input, r] = np.nan
                contrast_p_raw[invalid_input, r] = np.nan
                contrast_q_fdr[invalid_input, r] = np.nan
            continue

        if q_orig == 1 and single_row_scale is not None:
            # Exact GL(1) reuse of `omni` avoids duplicate contrast-block CR2/EB evaluation!
            s_sign, u_fac = single_row_scale
            tm_r = omni["testable"]
            eff_unit = (s_sign * u_fac) * omni["effect_nat"][:, 0] * _INV_LN2
            se_unit = u_fac * np.sqrt(np.maximum(omni["V_final"][:, 0, 0], 1e-18)) * _INV_LN2
            res_r = omni
        else:
            res_r = (
                block_results[r]
                if r in block_results
                else _empty_contrast_block_result(G, 1, invalid_input)
            )
            tm_r = res_r["testable"]
            eff_unit = res_r["effect_nat"][:, 0] * _INV_LN2
            se_unit = np.sqrt(np.maximum(res_r["V_final"][:, 0, 0], 1e-18)) * _INV_LN2
        t_wald = np.where(tm_r, eff_unit / np.maximum(se_unit, 1e-12), 0.0)
        # Preserve exact profile-deviance t_stat magnitude on separated genes
        t_r = np.where(
            tm_r & is_separated_global,
            np.sign(eff_unit) * np.sqrt(np.maximum(res_r["F_stat"], 0.0)),
            t_wald,
        )
        eff_r = eff_unit * c_scale
        se_r = se_unit * c_scale
        df_r = res_r["df2"]
        p_r = res_r["p_omnibus"]

        contrast_lfc_log2[:, r] = np.where(tm_r, eff_r, 0.0)
        contrast_se_log2[:, r] = np.where(tm_r, se_r, 1e6)
        contrast_t_stat[:, r] = t_r
        contrast_df_eff[:, r] = df_r
        contrast_p_raw[:, r] = p_r
        contrast_testable[:, r] = tm_r
        if has_invalid:
            contrast_lfc_log2[invalid_input, r] = np.nan
            contrast_se_log2[invalid_input, r] = np.nan
            contrast_t_stat[invalid_input, r] = np.nan
            contrast_df_eff[invalid_input, r] = np.nan
            contrast_p_raw[invalid_input, r] = np.nan

        if use_np_any:
            om_r = compute_ortho_multi_features(
                Y,
                X_in,
                C_orig[r],
                log_offset=off,
                clusters=clusters_eff,
                ortho_multi=ortho_multi,
                valid_mask=~invalid_input,
            )
            if fdr_method == "bh" and not bool(om_r["active"]):
                # Exact 0.0-ULP no-op on 2-group / zero-off-target contrasts
                contrast_q_fdr[:, r] = np.where(
                    (~tm_r) & np.isfinite(contrast_p_raw[:, r]),
                    1.0,
                    bh_adjust(np.where(tm_r, contrast_p_raw[:, r], np.nan)),
                )
                ortho_multi_info_list[r] = {
                    "active": False,
                    "r_aux": 0,
                    "ortho_overlap": False,
                    "max_beta_norm": 0.0,
                    "null_budget": 1.0,
                    "directional_active": False,
                    "mode": ortho_multi,
                }
            else:
                np_r = np_lfdr_adjust(
                    contrast_t_stat[:, r],
                    contrast_df_eff[:, r],
                    contrast_p_raw[:, r],
                    blind_se=om_r["blind_se"],
                    covariates=om_r["cov_base"],
                    ortho_U=om_r["U"],
                    ortho_valid=om_r["om_valid"],
                    alpha=ihw_alpha_f,
                    high_disp=float(om_r["high_disp"]),
                    testable=tm_r,
                )
                contrast_q_fdr[:, r] = np.where(
                    (~tm_r) & np.isfinite(contrast_p_raw[:, r]),
                    1.0,
                    np_r["q_np"],
                )
                np_lfdr_info_list[r] = np_r
                ortho_multi_info_list[r] = {
                    "active": bool(om_r["active"]),
                    "r_aux": int(om_r["r_aux"]),
                    "ortho_overlap": bool(om_r["ortho_overlap"]),
                    "max_beta_norm": float(np_r["max_beta_norm"]),
                    "null_budget": float(np_r["null_budget"]),
                    "directional_active": bool(np_r["directional_active"]),
                    "mode": ortho_multi,
                }
        elif use_ihw_any:
            assert cov_ihw_mc is not None
            ihw_r = ihw_adjust(contrast_p_raw[:, r], cov_ihw_mc, alpha=ihw_alpha_f, testable=tm_r)
            contrast_q_fdr[:, r] = np.where(
                (~tm_r) & np.isfinite(contrast_p_raw[:, r]),
                1.0,
                ihw_r["q_ihw"],
            )
        else:
            contrast_q_fdr[:, r] = np.where(
                (~tm_r) & np.isfinite(contrast_p_raw[:, r]),
                1.0,
                bh_adjust(np.where(tm_r, contrast_p_raw[:, r], np.nan)),
            )

    if (
        fit is None
        and groups_in is None
        and groups_eff is None
        and not explicit_pooled
        and np.isfinite(c_huber)
        and C_valid_orig.shape[0] > 0
    ):
        conv_mc = np.asarray(fit_dict.get("converged", valid_gene_global), dtype=bool)
        phi_mat_warn = np.broadcast_to(phi_safe[:, 0:1], (G, N)) if K_grp == 1 else phi_safe[:, grp_inv]
        _warn_continuous_heteroskedasticity(
            Y_safe, mu_full, phi_mat_warn, X_in, C_valid_orig, valid_gene_global, conv_mc, c_huber
        )

    mu_out = mu_full
    if has_invalid:
        mu_out = mu_full.copy()
        mu_out[invalid_input] = np.nan

    out_mc = {
        "F_stat": omni["F_stat"],
        "df1": omni["df1"],
        "df2": omni["df2"],
        "eta_htz": omni["eta_htz"],
        "p_omnibus": omni["p_omnibus"],
        "q_omnibus": q_omnibus,
        "testable": omni["testable"],
        "q_eff": int(q_eff),
        "contrast_lfc_log2": contrast_lfc_log2,
        "contrast_se_log2": contrast_se_log2,
        "contrast_t_stat": contrast_t_stat,
        "contrast_df_eff": contrast_df_eff,
        "contrast_p_raw": contrast_p_raw,
        "contrast_q_fdr": contrast_q_fdr,
        "contrast_testable": contrast_testable,
        "beta": beta_orig,
        "mu": mu_out,
        "phi_group": phi_group,
        "sample_weights": sample_w,
        "size_factors": sf,
        "log_offset": off,
        "n_clusters": int(P_global),
        "fit": fit_dict,
    }
    if use_np_any:
        out_mc["ortho_multi_info"] = ortho_multi_info_list
        out_mc["np_lfdr_info"] = np_lfdr_info_list
    if eb_mode == "matrix_eb":
        out_mc["matrix_eb_info"] = omni["matrix_eb_info"]
    return out_mc


# ---------------------------------------------------------------------------
# Public API 2: detect_latent_clusters
# ---------------------------------------------------------------------------


def _solve_hetero_sample_variances(M0: np.ndarray, v_obs: np.ndarray) -> np.ndarray:
    """Solve (M0 * M0) @ d = v_obs subject to d >= 0 for heteroskedastic independent-sample null."""
    A = M0 * M0
    N = A.shape[0]
    try:
        d_ols = np.linalg.solve(A + 1e-12 * np.eye(N, dtype=np.float64), v_obs)
        if np.all(np.isfinite(d_ols)) and np.all(d_ols >= 0.0):
            return d_ols
    except np.linalg.LinAlgError:
        pass
    d_vec = np.maximum(v_obs.copy(), 1e-8)
    Atv = A.T @ v_obs
    AtA = A.T @ A
    for _ in range(300):
        denom = AtA @ d_vec + 1e-15
        d_new = d_vec * (Atv / denom)
        if float(np.max(np.abs(d_new - d_vec))) <= 1e-10 * max(float(np.max(d_vec)), 1.0):
            d_vec = d_new
            break
        d_vec = d_new
    return np.maximum(d_vec, 0.0)


def _connected_components(adj: np.ndarray) -> tuple[list[list[int]], np.ndarray]:
    """Deterministic connected components of a symmetric boolean adjacency matrix."""
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    comps: list[list[int]] = []
    labels = np.empty(n, dtype=np.int64)
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(int(u))
            for v in np.flatnonzero(adj[u]):
                vi = int(v)
                if not visited[vi]:
                    visited[vi] = True
                    stack.append(vi)
        comp.sort()
        cid = len(comps)
        comps.append(comp)
        for u in comp:
            labels[u] = cid
    return comps, labels


def detect_latent_clusters(
    residuals_or_counts: np.ndarray,
    X: np.ndarray,
    *,
    size_factors: np.ndarray | None = None,
    top_genes: int = 2000,
    corr_threshold: float = 0.25,
) -> dict[str, object]:
    """Detect unmodeled sample-sample correlation / hidden replicate clusters after projecting out X.

    Distinguishes genuine hidden sample clustering (e.g. unmodeled lab, TMT plex, donor,
    or batch blocks) from both:
      1. Projection-induced negative correlation R_0 = (I - P_X) / sqrt(diag) on small designs, and
      2. Mild gene-gene co-expression or finite-gene Wishart sampling noise on genuinely
         independent samples.

    Returns a diagnostic dict containing `warning`, `message`, `n_eff`, `n_eff_ratio`,
    `max_offdiag_corr`, `p95_offdiag_corr`, `max_excess_corr`, `p95_excess_corr`,
    `max_eigenvalue`, `mp_upper_edge`, `suspected_clusters`, `cluster_labels`,
    `n_suspected_blocks`, `corr_matrix`, and `excess_corr_matrix`.
    """
    arr = np.asarray(residuals_or_counts, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("residuals_or_counts must be a 2-D array with at least 2 samples.")
    G, N = arr.shape
    if X_in.ndim != 2 or X_in.shape[0] != N or X_in.shape[1] == 0:
        raise ValueError(f"X must have shape ({N}, F) with F >= 1.")
    if corr_threshold <= 0.0 or corr_threshold >= 1.0:
        raise ValueError(f"corr_threshold must be in (0, 1), got {corr_threshold}.")
    if top_genes < 1:
        raise ValueError(f"top_genes must be >= 1, got {top_genes}.")

    finite_rows = np.all(np.isfinite(arr), axis=1)
    if not np.any(finite_rows):
        eye = np.eye(N, dtype=np.float64)
        return {
            "warning": False,
            "message": "No finite features available for latent-cluster correlation audit.",
            "n_samples": int(N),
            "residual_df": 0,
            "n_eff": float(N),
            "n_eff_ratio": 1.0,
            "max_offdiag_corr": 0.0,
            "p95_offdiag_corr": 0.0,
            "max_excess_corr": 0.0,
            "p95_excess_corr": 0.0,
            "max_eigenvalue": 1.0,
            "mp_upper_edge": 1.0,
            "suspected_clusters": [[i] for i in range(N)],
            "cluster_labels": np.arange(N, dtype=np.int64),
            "n_suspected_blocks": 0,
            "n_genes_used": 0,
            "corr_matrix": eye,
            "excess_corr_matrix": np.zeros((N, N), dtype=np.float64),
        }

    A = arr[finite_rows]
    # Detect whether input is nonnegative counts vs already-centered residuals
    is_counts = size_factors is not None or (
        bool(np.all(A >= 0.0)) and float(np.max(A)) > 5.0
    )
    if is_counts:
        if size_factors is not None:
            sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if sf.shape != (N,) or (not np.all(np.isfinite(sf))) or np.any(sf <= 0.0):
                raise ValueError("size_factors must be finite, strictly positive, and length N.")
        else:
            sf = dispersion_unbiased_size_factors(A)
        expr_ok = np.sum(A > 0.0, axis=1) >= max(2, min(N, int(0.1 * N)))
        if np.any(expr_ok):
            A = A[expr_ok]
        Z = np.log1p(A / sf[None, :])
    else:
        Z = A

    # Orthonormal basis Q of col(X), augmenting with constant 1 if missing (prevents gene-mean bleed)
    u_x, s_x, _ = np.linalg.svd(X_in, full_matrices=False)
    r = int(np.count_nonzero(s_x > s_x.max(initial=0.0) * 1e-10))
    Q = u_x[:, :r]
    ones = np.ones(N, dtype=np.float64)
    ones_res = ones - Q @ (Q.T @ ones)
    if float(np.linalg.norm(ones_res)) > 1e-8 * math.sqrt(float(N)):
        Q = np.column_stack([Q, ones_res / float(np.linalg.norm(ones_res))])
        r += 1
    d = N - r

    if d < 2 or Z.shape[0] < 10:
        eye = np.eye(N, dtype=np.float64)
        return {
            "warning": False,
            "message": (
                f"Insufficient residual degrees of freedom (d={d}) or genes (G={Z.shape[0]}) "
                "for latent-cluster correlation audit."
            ),
            "n_samples": int(N),
            "residual_df": int(max(d, 0)),
            "n_eff": float(N),
            "n_eff_ratio": 1.0,
            "max_offdiag_corr": 0.0,
            "p95_offdiag_corr": 0.0,
            "max_excess_corr": 0.0,
            "p95_excess_corr": 0.0,
            "max_eigenvalue": 1.0,
            "mp_upper_edge": 1.0,
            "suspected_clusters": [[i] for i in range(N)],
            "cluster_labels": np.arange(N, dtype=np.int64),
            "n_suspected_blocks": 0,
            "n_genes_used": int(Z.shape[0]),
            "corr_matrix": eye,
            "excess_corr_matrix": np.zeros((N, N), dtype=np.float64),
        }

    # Project out X and select top variable genes
    E = Z - (Z @ Q) @ Q.T
    var_g = np.sum(E * E, axis=1) / float(d)
    keep = np.isfinite(var_g) & (var_g > 1e-8)
    E = E[keep]
    var_g = var_g[keep]
    if E.shape[0] > top_genes:
        top_idx = np.argpartition(var_g, -top_genes)[-top_genes:]
        E = E[top_idx]
        var_g = var_g[top_idx]

    G_sel = int(E.shape[0])
    if G_sel < 10:
        eye = np.eye(N, dtype=np.float64)
        return {
            "warning": False,
            "message": f"Too few variable genes (G={G_sel}) for latent-cluster audit.",
            "n_samples": int(N),
            "residual_df": int(d),
            "n_eff": float(N),
            "n_eff_ratio": 1.0,
            "max_offdiag_corr": 0.0,
            "p95_offdiag_corr": 0.0,
            "max_excess_corr": 0.0,
            "p95_excess_corr": 0.0,
            "max_eigenvalue": 1.0,
            "mp_upper_edge": 1.0,
            "suspected_clusters": [[i] for i in range(N)],
            "cluster_labels": np.arange(N, dtype=np.int64),
            "n_suspected_blocks": 0,
            "n_genes_used": G_sel,
            "corr_matrix": eye,
            "excess_corr_matrix": np.zeros((N, N), dtype=np.float64),
        }

    # Standardize & Winsorize gene residuals so single outlier genes cannot fabricate clusters,
    # then re-project out Q to preserve exact residual orthogonality.
    E_std = np.clip(E / np.sqrt(var_g[:, None]), -4.0, 4.0)
    E_std = E_std - (E_std @ Q) @ Q.T

    # Sample-sample empirical residual covariance/correlation R and exact heteroskedastic
    # independent-sample projection null Sigma_0 = M0 @ diag(d_hat) @ M0 (M0 = I - P_X).
    # Solving (M0 * M0) @ d_hat = diag(S_obs) prevents a single noisy/degraded independent
    # sample from inducing artificial positive correlation among its arm-mates via P_X!
    S_obs = (E_std.T @ E_std) / float(G_sel)
    S_obs = 0.5 * (S_obs + S_obs.T)
    v_obs = np.maximum(np.diag(S_obs), 0.0)
    valid_cols = v_obs > 1e-20
    col_sd = np.sqrt(v_obs)
    denom_r = np.outer(col_sd, col_sd)
    R = np.divide(S_obs, denom_r, out=np.eye(N, dtype=np.float64), where=denom_r > 1e-20)
    R = np.clip(0.5 * (R + R.T), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)

    M0 = np.eye(N, dtype=np.float64) - Q @ Q.T
    d_hat = _solve_hetero_sample_variances(M0, v_obs)
    d_med = float(np.median(d_hat[d_hat > 0.0])) if np.any(d_hat > 0.0) else 1.0
    d_pos = np.maximum(d_hat, 1e-12 * max(d_med, 1e-12))
    Sigma0 = (M0 * d_pos[None, :]) @ M0
    Sigma0 = 0.5 * (Sigma0 + Sigma0.T)
    s0_diag = np.maximum(np.diag(Sigma0), 0.0)
    denom_r0 = np.sqrt(np.outer(s0_diag, s0_diag))
    R0 = np.divide(Sigma0, denom_r0, out=np.eye(N, dtype=np.float64), where=denom_r0 > 1e-20)
    R0 = np.clip(0.5 * (R0 + R0.T), -1.0, 1.0)
    np.fill_diagonal(R0, 1.0)

    dR = R - R0
    np.fill_diagonal(dR, 0.0)
    # Zero out rows/cols for samples with exact leverage 1 (zero residual variance)
    if not np.all(valid_cols):
        zero_mask = ~valid_cols
        dR[zero_mask, :] = 0.0
        dR[:, zero_mask] = 0.0

    # Heteroskedasticity-whitened orthogonal-complement spectrum (exact null covariance == I_d!)
    u_m0, _, _ = np.linalg.svd(M0)
    U_perp = u_m0[:, :d]
    W = E_std @ U_perp  # (G_sel, d)
    S_W = (W.T @ W) / float(G_sel)
    S_W = 0.5 * (S_W + S_W.T)
    Sig_W0 = (U_perp.T * d_pos[None, :]) @ U_perp
    Sig_W0 = 0.5 * (Sig_W0 + Sig_W0.T)
    ew0, Uw0 = np.linalg.eigh(Sig_W0)
    ew0_safe = np.maximum(ew0, 1e-12 * max(float(np.max(ew0)), 1e-12))
    W0_ih = (Uw0 * (1.0 / np.sqrt(ew0_safe))[None, :]) @ Uw0.T
    S_W_wh = W0_ih @ S_W @ W0_ih
    S_W_wh = 0.5 * (S_W_wh + S_W_wh.T)
    tr_sw = float(np.trace(S_W_wh))
    if tr_sw > 1e-12:
        eigs = np.linalg.eigvalsh(S_W_wh * (float(d) / tr_sw))[::-1]
    else:
        eigs = np.ones(d, dtype=np.float64)
    max_eig = float(eigs[0])
    mp_edge = float((1.0 + math.sqrt(float(d) / float(G_sel))) ** 2)
    n_eff_resid = float((np.sum(eigs) ** 2) / max(float(np.sum(eigs * eigs)), 1e-12))
    n_eff = float(np.clip(float(r) + n_eff_resid, float(r), float(N)))
    n_eff_ratio = float(np.clip(n_eff_resid / float(d), 0.0, 1.0))

    iu = np.triu_indices(N, k=1)
    r_off = R[iu]
    dr_off = dR[iu]
    max_corr = float(np.max(r_off)) if r_off.size else 0.0
    p95_corr = float(np.percentile(r_off, 95)) if r_off.size else 0.0
    max_excess = float(np.max(dr_off)) if dr_off.size else 0.0
    p95_excess = float(np.percentile(dr_off, 95)) if dr_off.size else 0.0

    # Bonferroni / Wishart finite-gene null floor on off-diagonal correlation
    n_pairs = max(int(r_off.size), 2)
    wishart_floor = math.sqrt(2.0 * math.log(float(n_pairs) / 0.005) / max(float(G_sel - 3), 1.0))
    eff_thresh = max(float(corr_threshold), wishart_floor)

    # Suspected latent cluster edges require BOTH excess correlation >= eff_thresh AND positive R
    adj = (dR >= eff_thresh) & (R >= 0.5 * float(corr_threshold))
    np.fill_diagonal(adj, False)
    suspected_clusters, cluster_labels = _connected_components(adj)
    n_blocks = sum(1 for comp in suspected_clusters if len(comp) >= 2)

    # Calibrated warning gate: requires genuine positive excess correlation + spectral confirmation
    spectral_excess = max_eig > mp_edge * 1.15
    strong_block = (n_blocks >= 1) and (max_corr >= float(corr_threshold) or p95_excess >= float(corr_threshold))
    warning = bool(strong_block and spectral_excess)

    if warning:
        message = (
            f"Detected {n_blocks} suspected latent sample cluster(s) across N={N} samples "
            f"(n_eff={n_eff:.1f}/{N}, max_corr={max_corr:.3f}, max_excess_corr={max_excess:.3f}, "
            f"p95_excess_corr={p95_excess:.3f}, max_eig={max_eig:.2f} vs MP={mp_edge:.2f}). "
            "Samples are likely non-independent (hidden lab/plex/donor/batch blocks). "
            "Pass `clusters=` / `plex_ids=` (or include the batch factor / `add_pca_be=True`) "
            "to prevent severe false-positive inflation."
        )
    else:
        message = (
            f"No strong latent sample clustering detected across N={N} samples "
            f"(n_eff={n_eff:.1f}/{N}, max_corr={max_corr:.3f}, max_excess_corr={max_excess:.3f}, "
            f"p95_excess_corr={p95_excess:.3f}, max_eig={max_eig:.2f} vs MP={mp_edge:.2f})."
        )

    return {
        "warning": warning,
        "message": message,
        "n_samples": int(N),
        "residual_df": int(d),
        "n_eff": n_eff,
        "n_eff_ratio": n_eff_ratio,
        "max_offdiag_corr": max_corr,
        "p95_offdiag_corr": p95_corr,
        "max_excess_corr": max_excess,
        "p95_excess_corr": p95_excess,
        "max_eigenvalue": max_eig,
        "mp_upper_edge": mp_edge,
        "suspected_clusters": suspected_clusters,
        "cluster_labels": cluster_labels,
        "n_suspected_blocks": int(n_blocks),
        "n_genes_used": G_sel,
        "corr_matrix": R,
        "excess_corr_matrix": dR,
    }


# ---------------------------------------------------------------------------
# Public API 3: Nonlinear Trajectory Shape & Onset/Peak Classification
# ---------------------------------------------------------------------------

_TRAJECTORY_SHAPES = (
    "unchanged",
    "monotone_up",
    "monotone_down",
    "early_transient_up",
    "early_transient_down",
    "late_onset_up",
    "late_onset_down",
    "biphasic",
)


def _find_onset_x(
    x_grid: np.ndarray,
    signed_curve: np.ndarray,
    dom_idx: int,
    amplitude: float,
    frac: float = 0.25,
) -> float:
    """Find first grid position crossing ``frac * amplitude`` on ``[0, dom_idx]`` (linearly interpolated)."""
    if dom_idx <= 0 or amplitude <= 0.0:
        return float(x_grid[0])
    thresh = frac * amplitude
    for k in range(1, dom_idx + 1):
        y_curr = float(signed_curve[k])
        if y_curr >= thresh:
            y_prev = float(signed_curve[k - 1])
            if y_curr > y_prev and y_prev < thresh:
                w = (thresh - y_prev) / (y_curr - y_prev)
                return float(x_grid[k - 1] + w * (x_grid[k] - x_grid[k - 1]))
            return float(x_grid[k])
    return float(x_grid[dom_idx])


def _normalize_grid_coords(xg: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Overflow-safe normalization of ``x_grid`` to ``[0, 1]`` even across ``[-1e308, 1e308]``."""
    x0 = float(xg[0])
    x_end = float(xg[-1])
    x_mid = 0.5 * x0 + 0.5 * x_end
    half_span = 0.5 * x_end - 0.5 * x0
    if not (math.isfinite(half_span) and half_span > 0.0):
        raise ValueError("x_grid span is not representably finite and positive.")
    u = 0.5 + 0.5 * ((xg - x_mid) / half_span)
    u = np.clip(u, 0.0, 1.0)
    u[0] = 0.0
    u[-1] = 1.0
    return u, x_mid, half_span


def classify_trajectories(
    mc_result: Mapping[str, object],
    x_grid: np.ndarray,
    basis_fn_or_grid_X: object,
    *,
    alpha: float = 0.05,
    min_swing_log2: float = 0.25,
    transient_return_frac: float = 0.5,
) -> dict[str, object]:
    """Evaluate fitted nonlinear trajectories on a dense grid and classify temporal shape & onset/peak.

    Evaluates ``f_g(t) = ((X_grid(t) - X_grid(t_0)) @ beta_g) / ln(2)`` in exact log2
    fold-change units relative to the baseline grid point ``t_0 = x_grid[0]`` for every
    feature in ``mc_result`` (from :func:`run_multicontrast_cr2`), extracts peak/trough
    amplitudes, timings, total swing, and first 25%-amplitude onset timing, and classifies
    each valid feature into one of eight mutually exclusive shapes:
    ``"unchanged"``, ``"monotone_up"``, ``"monotone_down"``, ``"early_transient_up"``,
    ``"early_transient_down"``, ``"late_onset_up"``, ``"late_onset_down"``, ``"biphasic"``.

    Notes
    -----
    - ``mc_result["q_omnibus"]`` (or ``"p_omnibus"``) MUST correspond to the joint omnibus
      test of the trajectory basis columns varied across ``x_grid`` (if ``mc_result`` also
      carries ``"contrasts"``, subspace alignment is verified automatically).
    - When ``spline_basis`` was called with interior knots (``df > degree`` for
      ``include_intercept=False``), pass a precomputed ``grid_X`` evaluated on the exact
      training knot vector rather than recomputing quantiles on ``x_grid``.

    Parameters
    ----------
    mc_result : Mapping[str, object]
        Result dictionary from :func:`run_multicontrast_cr2` (must contain ``"beta"`` in
        natural-log units and ``"q_omnibus"`` or ``"p_omnibus"`` in ``[0, 1]``).
    x_grid : ndarray of shape (K,)
        Strictly increasing finite 1D evaluation grid (``K >= 3``), e.g. ``np.linspace(0, 24, 241)``.
    basis_fn_or_grid_X : callable or ndarray
        Either a callable ``f(x_grid) -> ndarray`` or a precomputed design/basis matrix on
        ``x_grid`` of shape ``(K, F)`` (full design columns) or ``(K, F - 1)`` (basis
        columns excluding a leading intercept column).
    alpha : float, default 0.05
        Significance threshold applied to ``q_omnibus`` (or ``p_omnibus`` if absent).
    min_swing_log2 : float, default 0.25
        Minimum peak-to-trough log2 swing required for a non-``"unchanged"`` classification.
    transient_return_frac : float, default 0.5
        Minimum fractional return from the dominant peak back toward baseline by
        ``x_grid[-1]`` to classify a trajectory as ``"early_transient_*"``.

    Returns
    -------
    dict[str, object]
        Dictionary containing ``peak_x``, ``trough_x``, ``peak_lfc_log2``, ``trough_lfc_log2``,
        ``end_lfc_log2``, ``swing_log2``, ``onset_x``, ``shape``, ``shape_counts``,
        ``valid``, ``testable``, ``x_grid``, and ``fitted_curves``.
    """
    from ._identifiers import _validate_bool_mask

    if not isinstance(mc_result, Mapping):
        raise ValueError(f"mc_result must be a mapping, got {type(mc_result).__name__}.")
    if "beta" not in mc_result or mc_result["beta"] is None:
        raise ValueError("mc_result must contain 'beta'.")

    beta = np.asarray(mc_result["beta"], dtype=np.float64)
    if beta.ndim != 2:
        raise ValueError(f"mc_result['beta'] must be 2D of shape (G, F), got {beta.shape}.")
    G, F = beta.shape

    sig_raw = mc_result.get("q_omnibus")
    if sig_raw is None:
        sig_raw = mc_result.get("p_omnibus")
    if sig_raw is None:
        raise ValueError("mc_result must contain 'q_omnibus' (or 'p_omnibus').")
    q_omni = np.asarray(sig_raw, dtype=np.float64)
    if q_omni.ndim != 1 or q_omni.shape != (G,):
        raise ValueError(f"q_omnibus must be 1D of shape ({G},), got {q_omni.shape}.")
    if np.any(np.isfinite(q_omni) & ((q_omni < 0.0) | (q_omni > 1.0))):
        raise ValueError("Finite q_omnibus / p_omnibus values must lie in [0, 1].")

    t_raw = mc_result.get("testable")
    if t_raw is not None:
        testable = _validate_bool_mask(t_raw, "testable", G)
    else:
        testable = np.all(np.isfinite(beta), axis=1) & np.isfinite(q_omni)

    if np.ma.is_masked(x_grid):
        raise ValueError("x_grid must not be a masked array.")
    xg = np.asarray(x_grid, dtype=np.float64)
    if xg.ndim != 1:
        raise ValueError(f"x_grid must be 1D, got shape {xg.shape}.")
    K = int(xg.size)
    if K < 3:
        raise ValueError(f"x_grid must contain at least 3 points, got K={K}.")
    if not np.all(np.isfinite(xg)):
        raise ValueError("x_grid must contain only finite values.")
    if np.any(np.diff(xg) <= 0.0):
        raise ValueError("x_grid must be strictly increasing.")

    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError("alpha must be a finite float in (0, 1].")
    a_val = float(alpha)
    if not math.isfinite(a_val) or a_val <= 0.0 or a_val > 1.0:
        raise ValueError(f"alpha must be finite in (0, 1], got {alpha!r}.")
    if isinstance(min_swing_log2, (bool, np.bool_)):
        raise ValueError("min_swing_log2 must be a finite float >= 0.")
    ms_val = float(min_swing_log2)
    if not math.isfinite(ms_val) or ms_val < 0.0:
        raise ValueError(f"min_swing_log2 must be finite and >= 0, got {min_swing_log2!r}.")
    if isinstance(transient_return_frac, (bool, np.bool_)):
        raise ValueError("transient_return_frac must be a finite float in (0, 1].")
    tr_val = float(transient_return_frac)
    if not math.isfinite(tr_val) or tr_val <= 0.0 or tr_val > 1.0:
        raise ValueError(
            f"transient_return_frac must be finite in (0, 1], got {transient_return_frac!r}."
        )

    if callable(basis_fn_or_grid_X):
        grid_X = np.asarray(basis_fn_or_grid_X(xg), dtype=np.float64)
    else:
        grid_X = np.asarray(basis_fn_or_grid_X, dtype=np.float64)
    if grid_X.ndim == 1:
        grid_X = grid_X[:, None]
    if grid_X.ndim != 2 or grid_X.shape[0] != K:
        raise ValueError(
            f"basis_fn_or_grid_X must evaluate to shape ({K}, F) or ({K}, F-1), got {grid_X.shape}."
        )
    if not np.all(np.isfinite(grid_X)):
        raise ValueError("Evaluated grid design matrix must contain only finite values.")

    if grid_X.shape[1] == F:
        X_eval = grid_X
    elif grid_X.shape[1] == F - 1:
        X_eval = np.column_stack([np.ones(K, dtype=np.float64), grid_X])
    else:
        raise ValueError(
            f"Evaluated grid design has {grid_X.shape[1]} columns, incompatible with beta width F={F}."
        )

    # Center at baseline x_grid[0]: intercepts and constant covariates cancel identically
    D_grid = X_eval - X_eval[0:1, :]  # (K, F)

    # Optional subspace alignment check when mc_result carries the tested contrast matrix
    tested_C = mc_result.get("contrasts")
    if tested_C is not None:
        C_arr = np.asarray(tested_C, dtype=np.float64)
        if C_arr.ndim == 1:
            C_arr = C_arr[None, :]
        if C_arr.ndim == 2 and C_arr.shape[1] == F:
            _, s_c, vt_c = np.linalg.svd(C_arr, full_matrices=False)
            tol_c = float(s_c.max(initial=0.0)) * max(C_arr.shape) * np.finfo(np.float64).eps
            v_c = vt_c[s_c > tol_c]
            d_norm = float(np.linalg.norm(D_grid))
            if d_norm > 0.0:
                proj_d = (D_grid @ v_c.T) @ v_c
                if float(np.linalg.norm(D_grid - proj_d)) > 1e-5 * d_norm:
                    raise ValueError(
                        "Trajectory grid variations D_grid do not lie in the row space of "
                        "mc_result['contrasts']; q_omnibus does not test the evaluated trajectory."
                    )

    finite_beta = np.all(np.isfinite(beta), axis=1)
    beta_safe = np.where(finite_beta[:, None], beta, 0.0)
    curves = (beta_safe @ D_grid.T) * _INV_LN2  # (G, K)
    curves[:, 0] = 0.0
    if not np.all(finite_beta):
        curves[~finite_beta, :] = np.nan

    peak_x = np.full(G, np.nan, dtype=np.float64)
    trough_x = np.full(G, np.nan, dtype=np.float64)
    peak_lfc_log2 = np.full(G, np.nan, dtype=np.float64)
    trough_lfc_log2 = np.full(G, np.nan, dtype=np.float64)
    end_lfc_log2 = np.full(G, np.nan, dtype=np.float64)
    swing_log2 = np.full(G, np.nan, dtype=np.float64)
    onset_x = np.full(G, np.nan, dtype=np.float64)
    shape = np.full(G, "unchanged", dtype="<U24")

    u_grid, x_mid, half_span = _normalize_grid_coords(xg)

    valid_curve = finite_beta & np.all(np.isfinite(curves), axis=1)
    valid_all = valid_curve & testable & np.isfinite(q_omni)

    if np.any(valid_curve):
        v_idx = np.flatnonzero(valid_curve)
        C_v = curves[v_idx]
        idx_pk = np.argmax(C_v, axis=1)
        idx_tr = np.argmin(C_v, axis=1)
        ar = np.arange(v_idx.size)
        pk_v = C_v[ar, idx_pk]
        tr_v = C_v[ar, idx_tr]
        end_v = C_v[:, -1]
        sw_v = pk_v - tr_v

        peak_x[v_idx] = xg[idx_pk]
        trough_x[v_idx] = xg[idx_tr]
        peak_lfc_log2[v_idx] = pk_v
        trough_lfc_log2[v_idx] = tr_v
        end_lfc_log2[v_idx] = end_v
        swing_log2[v_idx] = sw_v

        sig_v = testable[v_idx] & np.isfinite(q_omni[v_idx]) & (q_omni[v_idx] <= a_val) & (sw_v >= ms_val)

        for local_i in np.flatnonzero(sig_v):
            g = int(v_idx[local_i])
            f_g = C_v[local_i]
            ip = int(idx_pk[local_i])
            it = int(idx_tr[local_i])
            pos_amp = max(float(pk_v[local_i]), 0.0)
            neg_amp = max(-float(tr_v[local_i]), 0.0)
            max_amp = max(pos_amp, neg_amp)
            if max_amp <= 0.0:
                continue

            # 1. Biphasic: substantial excursions in BOTH positive and negative directions
            minor_amp = min(pos_amp, neg_amp)
            if minor_amp >= max(0.5 * ms_val, 0.30 * max_amp):
                shape[g] = "biphasic"
                if ip < it:
                    onset_x[g] = _find_onset_x(xg, f_g, ip, pos_amp, frac=0.25)
                else:
                    onset_x[g] = _find_onset_x(xg, -f_g, it, neg_amp, frac=0.25)
                continue

            # 2. Single-direction dominant trajectory
            is_up = pos_amp >= neg_amp
            dom_idx = ip if is_up else it
            dom_amp = pos_amp if is_up else neg_amp
            signed_f = f_g if is_up else -f_g
            signed_end = float(end_v[local_i]) if is_up else -float(end_v[local_i])

            ox = _find_onset_x(xg, signed_f, dom_idx, dom_amp, frac=0.25)
            onset_x[g] = ox
            u_onset = float(np.clip(0.5 + 0.5 * ((ox - x_mid) / half_span), 0.0, 1.0))
            u_ext = float(u_grid[dom_idx])
            ret_frac = (dom_amp - signed_end) / dom_amp

            if u_ext < 0.85 and ret_frac >= tr_val:
                shape[g] = "early_transient_up" if is_up else "early_transient_down"
            elif u_onset >= 0.35 and u_ext >= 0.65:
                shape[g] = "late_onset_up" if is_up else "late_onset_down"
            else:
                shape[g] = "monotone_up" if is_up else "monotone_down"

    # Count only valid, testable trajectories in shape_counts (excluding failed/invalid rows)
    shape_counts = {cat: int(np.sum((shape == cat) & valid_all)) for cat in _TRAJECTORY_SHAPES}

    return {
        "peak_x": peak_x,
        "trough_x": trough_x,
        "peak_lfc_log2": peak_lfc_log2,
        "trough_lfc_log2": trough_lfc_log2,
        "end_lfc_log2": end_lfc_log2,
        "swing_log2": swing_log2,
        "onset_x": onset_x,
        "shape": shape,
        "shape_counts": shape_counts,
        "valid": valid_all,
        "testable": testable.copy(),
        "x_grid": xg.copy(),
        "fitted_curves": curves,
    }


__all__ = [
    "f_sf",
    "spline_basis",
    "run_multicontrast_cr2",
    "detect_latent_clusters",
    "classify_trajectories",
]
