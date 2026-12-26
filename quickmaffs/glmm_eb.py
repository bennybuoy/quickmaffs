"""Small-G Across-Gene Empirical-Bayes Variance-Component Moderation + REML / Kenward-Roger Calibration.

Zero-SciPy random-intercept FWL-REML (exact REML on balanced designs, unbiased Henderson Method 3
method-of-moments on unbalanced designs) + Phipson-Smyth (2016) robust empirical Bayes +
Kenward-Roger (1997) small-sample covariance & Satterthwaite degrees-of-freedom engine.

Key mathematical properties:
1. Exact GL(P)-invariance on (X, c) and exact S_N sample-permutation invariance (< 1e-12)
   via column-equilibrated orthonormal QR reduction.
2. Exact Frisch-Waugh-Lovell orthogonal decomposition into within-cluster (SSW, nu_W) and
   between-cluster (SSB, nu_B, Henderson Method 3 multiplier m_B) unbiased quadratic forms,
   avoiding MLE's (G - p)/G downward bias and eliminating boundary tau^2 = 0 df collapse.
3. Independent scale-invariant Phipson-Smyth (2016) stratified Winsorized log-F empirical Bayes
   moderation for both within-cluster sigma_g^2 and between-cluster V_{B,g} = sigma_g^2 + m_{B,g} tau_g^2
   (with optional df-centered linear trend on log(sigma_g^2) and log(m_{B,g}) and BH-calibrated
   upper-tail outlier protection).
4. Exact Kenward-Roger (1997) variance inflation Phi_KR = Phi + 2 Phi Lambda Phi and linear-scale
   (sigma^2, tau^2) posterior Fisher-information Satterthwaite df with finite-cluster identifiability
   cap (guaranteed strictly positive definite even at tau^2 -> 0 and on extreme unbalanced clusters).
5. Supports arbitrary MAR missingness (NaN), unbalanced cluster sizes, between-cluster contrasts,
   within-cluster paired contrasts, mixed covariates, and pair-specific predictors (Multiome E2G).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._special import digamma, f_sf, t_sf_two_sided, trigamma
from .inference import bh_adjust
from .ql_deviance import _winsorized_log_f_moments


def fit_smyth_eb_robust(
    s2: np.ndarray,
    df: np.ndarray,
    *,
    trend_log: np.ndarray | None = None,
    eb_robust: bool = True,
    winsor_tail_p: tuple[float, float] = (0.05, 0.10),
    d0_cap: float = 50.0,
    d0_min: float = 0.1,
    outlier_fdr_threshold: float = 0.5,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant Phipson-Smyth (2016) Winsorized log-F empirical Bayes variance moderation.

    Parameters
    ----------
    s2 : ndarray of shape (F,)
        Unbiased variance / mean-square estimates (may contain NaN for untestable rows).
    df : ndarray of shape (F,)
        Exact residual degrees of freedom for each feature.
    trend_log : ndarray of shape (F,) or None
        Optional independent log-scale prior location covariate (e.g. linear trend on
        independent within-cluster log variance). Must be statistically independent of ``s2``.
    eb_robust : bool
        If True and ``n_fit >= 10``, uses exact 32-point Gauss-Legendre Winsorized log-F
        moment matching plus BH-calibrated upper-tail outlier attenuation of ``d0_g``.
    winsor_tail_p : tuple[float, float]
        Lower and upper Winsorization tail probabilities (default ``(0.05, 0.10)``).
    d0_cap : float
        Upper cap on prior degrees of freedom ``d0``.
    d0_min : float
        Lower bound on positive prior degrees of freedom ``d0``.
    outlier_fdr_threshold : float
        BH-adjusted upper-tail F-test threshold below which hyper-variable outlier features
        have their gene-specific ``d0_g`` smoothly attenuated toward 0.

    Returns
    -------
    d0_global : float
        Global estimated prior degrees of freedom.
    d0_vec : ndarray of shape (F,)
        Feature-specific prior degrees of freedom (attenuated for upper-tail outliers).
    s2_post : ndarray of shape (F,)
        Posterior moderated variance estimates ``(d0_g * s0_g^2 + df_g * s2_g) / (d0_g + df_g)``.
    prior_sq : ndarray of shape (F,)
        Prior scale ``s0_g^2`` for each feature.
    """
    s2_arr = np.asarray(s2, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    n_feat = s2_arr.size

    ok_fit = np.isfinite(s2_arr) & (s2_arr > 0.0) & np.isfinite(df_arr) & (df_arr >= 1.0)
    ok_nonneg = np.isfinite(s2_arr) & (s2_arr >= 0.0) & np.isfinite(df_arr) & (df_arr >= 1.0)
    n_fit = int(np.sum(ok_fit))
    if n_fit < 3:
        fallback = np.where(ok_fit, s2_arr, np.nan)
        return 0.0, np.zeros(n_feat, dtype=np.float64), fallback, np.where(ok_fit, s2_arr, 1.0)

    s2_ok = s2_arr[ok_fit]
    df_ok = df_arr[ok_fit]
    log_s2 = np.log(np.maximum(s2_arr, 1e-300))

    if trend_log is None:
        base_log = np.full(n_feat, float(np.median(log_s2[ok_fit])), dtype=np.float64)
    else:
        tr_arr = np.asarray(trend_log, dtype=np.float64)
        med_tr = float(np.nanmedian(tr_arr[ok_fit])) if np.any(np.isfinite(tr_arr[ok_fit])) else float(np.median(log_s2[ok_fit]))
        base_log = np.where(np.isfinite(tr_arr), tr_arr, med_tr)

    z_raw = log_s2[ok_fit] - base_log[ok_fit]
    d_ref = float(np.median(df_ok))
    het_df = float(np.max(np.abs(df_ok - d_ref))) > 1e-6
    if het_df:
        e_ref = float(digamma(0.5 * d_ref)) - math.log(0.5 * d_ref)
        e_i = np.asarray(digamma(0.5 * df_ok), dtype=np.float64) - np.log(0.5 * df_ok)
        z_fit = z_raw - (e_i - e_ref)
    else:
        z_fit = z_raw

    d0_lo = max(float(d0_min), 1e-3)
    d0_hi = max(float(d0_cap), d0_lo)

    if eb_robust and n_fit >= 10:
        p_lo, p_hi = winsor_tail_p

        if het_df:
            # Exact within-stratum Winsorized log-F moment matching across df strata:
            # each stratum is Winsorized at its own (p_lo, 1 - p_hi) quantiles so its
            # empirical Winsorized variance matches _winsorized_log_f_moments(dk, d0) exactly.
            u_dfs, u_cnts = np.unique(np.round(df_ok, 4), return_counts=True)
            strata_masks = []
            if u_dfs.size <= 5 and int(np.min(u_cnts)) >= 10:
                for dv in u_dfs:
                    strata_masks.append(np.round(df_ok, 4) == dv)
            else:
                n_bins = min(5, max(1, n_fit // 20))
                edges = np.quantile(df_ok, np.linspace(0.0, 1.0, n_bins + 1))
                for b_i in range(n_bins):
                    m_b = (df_ok >= edges[b_i]) & (df_ok <= edges[b_i + 1] if b_i == n_bins - 1 else df_ok < edges[b_i + 1])
                    if int(np.sum(m_b)) >= 5:
                        strata_masks.append(m_b)
            if not strata_masks:
                strata_masks = [np.ones(n_fit, dtype=bool)]

            strata_df_list, strata_w_list = [], []
            emp_var = 0.0
            emp_mean = 0.0
            tot_cnt = float(sum(int(np.sum(m)) for m in strata_masks))
            for m_b in strata_masks:
                cnt_b = int(np.sum(m_b))
                wk = cnt_b / tot_cnt
                dk = float(np.median(df_ok[m_b]))
                zk = z_fit[m_b]
                ql_k = float(np.quantile(zk, p_lo))
                qh_k = float(np.quantile(zk, 1.0 - p_hi))
                zk_w = np.clip(zk, ql_k, qh_k)
                emp_var += wk * float(np.var(zk_w, ddof=1))
                emp_mean += wk * float(np.mean(zk_w))
                strata_df_list.append(dk)
                strata_w_list.append(wk)
            strata_df = np.asarray(strata_df_list, dtype=np.float64)
            strata_w = np.asarray(strata_w_list, dtype=np.float64)
            ref_off = float(digamma(0.5 * d_ref)) - math.log(0.5 * d_ref)

            def _mix_moments(d0_val: float) -> tuple[float, float]:
                mm = 0.0
                vv = 0.0
                for dk, wk in zip(strata_df, strata_w):
                    mk, vk = _winsorized_log_f_moments(float(dk), d0_val, p_lo, p_hi)
                    dk_off = float(digamma(0.5 * dk)) - math.log(0.5 * dk)
                    mm += float(wk) * (mk - (dk_off - ref_off))
                    vv += float(wk) * vk
                return mm, vv
        else:
            q_lo = float(np.quantile(z_fit, p_lo))
            q_hi = float(np.quantile(z_fit, 1.0 - p_hi))
            z_win = np.clip(z_fit, q_lo, q_hi)
            emp_var = float(np.var(z_win, ddof=1))
            emp_mean = float(np.mean(z_win))

            def _mix_moments(d0_val: float) -> tuple[float, float]:
                return _winsorized_log_f_moments(d_ref, d0_val, p_lo, p_hi)

        m_min, v_min = _mix_moments(d0_lo)
        m_max, v_max = _mix_moments(d0_hi)
        if emp_var <= v_max:
            d0_g, exp_mean = d0_hi, m_max
        elif emp_var >= v_min:
            d0_g, exp_mean = d0_lo, m_min
        else:
            lo_l, hi_l = math.log(d0_lo), math.log(d0_hi)
            for _ in range(44):
                mid_l = 0.5 * (lo_l + hi_l)
                _, v_mid = _mix_moments(math.exp(mid_l))
                if v_mid > emp_var:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
                if hi_l - lo_l <= 1e-10:
                    break
            d0_g = math.exp(0.5 * (lo_l + hi_l))
            exp_mean, _ = _mix_moments(d0_g)
        log_offset = emp_mean - exp_mean
    else:
        half_d = 0.5 * df_ok
        e_fit = z_raw - np.asarray(digamma(half_d), dtype=np.float64) + np.log(half_d)
        excess_var = float(np.var(e_fit, ddof=1)) - float(np.mean(trigamma(half_d)))
        trig_hi = float(trigamma(0.5 * d0_hi))
        trig_lo = float(trigamma(0.5 * d0_lo))
        if excess_var <= trig_hi:
            d0_g = d0_hi
        elif excess_var >= trig_lo:
            d0_g = d0_lo
        else:
            lo_l, hi_l = math.log(d0_lo), math.log(d0_hi)
            for _ in range(52):
                mid_l = 0.5 * (lo_l + hi_l)
                if float(trigamma(0.5 * math.exp(mid_l))) > excess_var:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
            d0_g = math.exp(0.5 * (lo_l + hi_l))
        log_offset = float(np.mean(e_fit)) + float(digamma(0.5 * d0_g)) - math.log(0.5 * d0_g)

    prior_sq = np.exp(np.clip(base_log + log_offset, -100.0, 100.0))
    d0_vec = np.full(n_feat, d0_g, dtype=np.float64)

    if eb_robust and d0_g > 0.0 and outlier_fdr_threshold > 0.0:
        ratio = s2_arr / np.maximum(prior_sq, 1e-300)
        valid = ok_fit & np.isfinite(ratio)
        if np.any(valid):
            p_up = np.asarray(f_sf(ratio[valid], df_arr[valid], d0_g), dtype=np.float64)
            p_clean = np.where(np.isfinite(p_up), np.clip(p_up, 0.0, 1.0), 1.0)
            q_up = bh_adjust(p_clean)
            hyper = np.isfinite(q_up) & (q_up < outlier_fdr_threshold)
            if np.any(hyper):
                idx = np.flatnonzero(valid)[hyper]
                d0_vec[idx] = d0_g * np.clip(q_up[hyper] / outlier_fdr_threshold, 0.0, 1.0)

    # For features with valid non-negative s2 (including 0) and df >= 1, compute posterior.
    # For features with nu < 1 (e.g. missing replicates), fall back cleanly to prior_sq.
    s2_post = np.where(
        ok_nonneg,
        (d0_vec * prior_sq + df_arr * s2_arr) / np.maximum(d0_vec + df_arr, 1e-12),
        prior_sq,
    )
    return float(d0_g), d0_vec, s2_post, prior_sq


def _fit_between_log_trend(
    msb: np.ndarray,
    nu_b: np.ndarray,
    sig2_post: np.ndarray,
    m_B: np.ndarray,
) -> np.ndarray | None:
    """Fit an across-gene Winsorized linear trend of df-centered log(MSB) on log(sig2_post) (and log(m_B)).

    Both predictors come from orthogonal within-cluster SSW and deterministic design/mask
    geometry, and log(MSB) is centered by digamma(nu_b/2) - log(nu_b/2) to remove unequal-df
    log-chi2 mean bias before estimating the global slope across all features.
    """
    ok = (
        np.isfinite(msb)
        & (msb > 0.0)
        & np.isfinite(nu_b)
        & (nu_b >= 1.0)
        & np.isfinite(sig2_post)
        & (sig2_post > 0.0)
        & np.isfinite(m_B)
        & (m_B > 0.0)
    )
    if int(np.sum(ok)) < 20:
        return None

    half_d = 0.5 * nu_b[ok]
    ly = np.log(msb[ok]) - np.asarray(digamma(half_d), dtype=np.float64) + np.log(half_d)
    ql, qh = np.quantile(ly, [0.05, 0.90])
    ly_w = np.clip(ly, ql, qh)
    ly_mean = float(np.mean(ly_w))
    ly_c = ly_w - ly_mean

    lx1_all = np.log(np.maximum(sig2_post, 1e-300))
    lx1 = lx1_all[ok]
    lx1_mean = float(np.mean(lx1))
    lx1_c = lx1 - lx1_mean

    lx2_all = np.log(np.maximum(m_B, 1e-12))
    lx2 = lx2_all[ok]
    use_m_term = float(np.std(lx2)) > 0.05

    if not use_m_term:
        denom = float(np.dot(lx1_c, lx1_c))
        if denom <= 1e-12:
            return None
        slope1 = float(np.clip(np.dot(lx1_c, ly_c) / denom, 0.0, 1.5))
        return ly_mean + slope1 * (lx1_all - lx1_mean)

    lx2_mean = float(np.mean(lx2))
    lx2_c = lx2 - lx2_mean
    # 2x2 normal equations with mild ridge for collinearity stability
    D = np.column_stack([lx1_c, lx2_c])
    G2 = D.T @ D + np.diag([1e-8, 1e-8])
    rhs = D.T @ ly_c
    try:
        beta = np.linalg.solve(G2, rhs)
    except np.linalg.LinAlgError:
        return None
    slope1 = float(np.clip(beta[0], 0.0, 1.5))
    slope2 = float(np.clip(beta[1], 0.0, 1.0))
    return ly_mean + slope1 * (lx1_all - lx1_mean) + slope2 * (lx2_all - lx2_mean)


def _orthonormalize_design(X: np.ndarray, contrast: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Column-equilibrated GL(P)-invariant orthonormal basis Q and unit contrast c_q with scale."""
    n_samples, p_dim = X.shape
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(contrast)):
        raise ValueError("Design matrix and contrast must be finite")
    col_norm = np.linalg.norm(X, axis=0)
    if np.any(col_norm <= 0.0):
        raise ValueError("Design matrix contains an all-zero column (rank deficient)")
    X_eq = X / col_norm[None, :]
    c_eq = contrast / col_norm
    Q, R = np.linalg.qr(X_eq, mode="reduced")
    diag_r = np.abs(np.diag(R))
    r_max = float(np.max(diag_r)) if diag_r.size else 0.0
    tol = max(n_samples, p_dim) * np.finfo(np.float64).eps * 64.0 * max(r_max, 1.0)
    if diag_r.size < p_dim or float(np.min(diag_r)) <= tol:
        raise ValueError("Design matrix is rank deficient")
    w = np.linalg.solve(R.T, c_eq)
    scale = float(np.linalg.norm(w))
    if not (scale > 0.0 and math.isfinite(scale)):
        raise ValueError("Contrast vector must be nonzero")
    c_q = w / scale
    return Q, c_q, scale


def _kr_satterthwaite_batch(
    Q_bar: np.ndarray,
    W_tot: np.ndarray,
    YtQt: np.ndarray,
    Y_bar: np.ndarray,
    m_fc: np.ndarray,
    has_cl: np.ndarray,
    N_obs: np.ndarray,
    G_obs: np.ndarray,
    c_q: np.ndarray,
    scale: np.ndarray | float,
    sig2_post: np.ndarray,
    tau2_post: np.ndarray,
    vb_eff: np.ndarray,
    m_B: np.ndarray,
    d0_w_vec: np.ndarray,
    d0_b_vec: np.ndarray,
    valid_mask: np.ndarray,
    nu_w: np.ndarray,
    nu_b: np.ndarray,
    d0_b_global: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact GLS + Kenward-Roger (1997) SE + posterior Satterthwaite df."""
    F = sig2_post.size
    delta = np.full(F, np.nan, dtype=np.float64)
    se = np.full(F, np.nan, dtype=np.float64)
    df_out = np.full(F, np.nan, dtype=np.float64)
    t_stat = np.full(F, np.nan, dtype=np.float64)
    p_bh = np.ones(F, dtype=np.float64)
    status = np.ones(F, dtype=int)

    idx_ok = np.flatnonzero(valid_mask)
    if idx_ok.size == 0:
        return delta, se, df_out, t_stat, p_bh, status

    sig2_k = sig2_post[idx_ok]
    tau2_k = tau2_post[idx_ok]
    vb_k = vb_eff[idx_ok]
    m_k = m_fc[idx_ok]
    hcl_k = has_cl[idx_ok]
    Qb_k = Q_bar[idx_ok]
    Wt_k = W_tot[idx_ok]
    YtQt_k = YtQt[idx_ok]
    Yb_k = Y_bar[idx_ok]
    N_k = N_obs[idx_ok]
    G_k = G_obs[idx_ok]
    mb_k = m_B[idx_ok]
    d0w_k = d0_w_vec[idx_ok]
    d0b_k = d0_b_vec[idx_ok]
    nuw_k = nu_w[idx_ok]
    nub_k = nu_b[idx_ok]

    is2 = 1.0 / np.maximum(sig2_k, 1e-300)
    vc = sig2_k[:, None] + tau2_k[:, None] * m_k
    ivc = np.where(hcl_k, 1.0 / np.maximum(vc, 1e-300), 0.0)
    ivc2 = ivc * ivc
    ivc3 = ivc2 * ivc

    w1 = ivc * m_k
    w2 = ivc2 * m_k
    w2m = w2 * m_k
    w3 = ivc3 * m_k
    w3m = w3 * m_k
    w3m2 = w3m * m_k

    A = is2[:, None, None] * Wt_k + np.einsum("fg,fgp,fgq->fpq", w1, Qb_k, Qb_k)
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    rhs = is2[:, None] * YtQt_k + np.einsum("fg,fg,fgp->fp", w1, Yb_k, Qb_k)

    # Batched SPD inversion via eigh for rock-solid numerical safety
    eig_a, U_a = np.linalg.eigh(A)
    max_ea = np.maximum(eig_a[:, -1], 1e-30)
    spd = eig_a[:, 0] > (1e-13 * max_ea)
    if not np.any(spd):
        return delta, se, df_out, t_stat, p_bh, status

    if not np.all(spd):
        # Filter to strictly SPD rows
        idx_ok = idx_ok[spd]
        eig_a = eig_a[spd]
        U_a = U_a[spd]
        rhs = rhs[spd]
        sig2_k = sig2_k[spd]
        vb_k = vb_k[spd]
        m_k = m_k[spd]
        Qb_k = Qb_k[spd]
        Wt_k = Wt_k[spd]
        N_k = N_k[spd]
        G_k = G_k[spd]
        mb_k = mb_k[spd]
        d0w_k = d0w_k[spd]
        d0b_k = d0b_k[spd]
        nuw_k = nuw_k[spd]
        nub_k = nub_k[spd]
        is2 = is2[spd]
        ivc2 = ivc2[spd]
        w2 = w2[spd]
        w2m = w2m[spd]
        w3 = w3[spd]
        w3m = w3m[spd]
        w3m2 = w3m2[spd]

    inv_ea = 1.0 / eig_a
    Phi = np.einsum("fpi,fi,fqi->fpq", U_a, inv_ea, U_a)
    gamma = np.einsum("fpq,fq->fp", Phi, rhs)

    if c_q.ndim == 1:
        cq_k = np.broadcast_to(c_q[None, :], (idx_ok.size, c_q.size))
    else:
        cq_k = c_q[idx_ok]
    if np.ndim(scale) == 0:
        sc_k = np.full(idx_ok.size, float(scale), dtype=np.float64)
    else:
        sc_k = np.asarray(scale, dtype=np.float64)[idx_ok]

    delta_k = sc_k * np.einsum("fp,fp->f", gamma, cq_k)
    phi_c = np.einsum("fpq,fq->fp", Phi, cq_k)
    v_wald = np.einsum("fp,fp->f", phi_c, cq_k)

    # Exact Kenward-Roger derivative matrices P_j = -mP_j and Q_{jk}
    mP1 = (is2 * is2)[:, None, None] * Wt_k + np.einsum("fg,fgp,fgq->fpq", w2, Qb_k, Qb_k)
    mP2 = np.einsum("fg,fgp,fgq->fpq", w2m, Qb_k, Qb_k)
    Q11 = (is2 ** 3)[:, None, None] * Wt_k + np.einsum("fg,fgp,fgq->fpq", w3, Qb_k, Qb_k)
    Q12 = np.einsum("fg,fgp,fgq->fpq", w3m, Qb_k, Qb_k)
    Q22 = np.einsum("fg,fgp,fgq->fpq", w3m2, Qb_k, Qb_k)

    Phi_M1 = np.einsum("fpq,fqr->fpr", Phi, mP1)
    Phi_M2 = np.einsum("fpq,fqr->fpr", Phi, mP2)

    # Exact 2x2 REML Expected Fisher Information I_reml(sigma^2, tau^2)
    tr_V2 = (N_k - G_k) * (is2 * is2) + np.sum(ivc2, axis=1)
    tr_V2ZZ = np.sum(w2, axis=1)
    tr_VZZ2 = np.sum(w2m, axis=1)

    I11 = 0.5 * (
        tr_V2
        - 2.0 * np.einsum("fpq,fqp->f", Phi, Q11)
        + np.einsum("fpq,fqp->f", Phi_M1, Phi_M1)
    )
    I12 = 0.5 * (
        tr_V2ZZ
        - 2.0 * np.einsum("fpq,fqp->f", Phi, Q12)
        + np.einsum("fpq,fqp->f", Phi_M1, Phi_M2)
    )
    I22 = 0.5 * (
        tr_VZZ2
        - 2.0 * np.einsum("fpq,fqp->f", Phi, Q22)
        + np.einsum("fpq,fqp->f", Phi_M2, Phi_M2)
    )

    # Add independent Phipson-Smyth EB prior information on sigma^2 and V_B = sigma^2 + m_B * tau^2
    pw = 0.5 * d0w_k / np.maximum(sig2_k * sig2_k, 1e-300)
    pb = 0.5 * d0b_k / np.maximum(vb_k * vb_k, 1e-300)
    J11 = np.maximum(I11, 0.0) + pw + pb
    J12 = I12 + pb * mb_k
    J22 = np.maximum(I22, 0.0) + pb * (mb_k * mb_k)

    # Safe 2x2 inversion of posterior information J (handles pure within-cluster when nu_b=0 & d0_b=0)
    det = J11 * J22 - J12 * J12
    scale_j = np.maximum(J11 * J22, 1e-300)
    well_cond = det > (1e-12 * scale_j)
    W11 = np.where(well_cond, J22 / np.where(well_cond, det, 1.0), np.where(J11 > 0.0, 1.0 / np.maximum(J11, 1e-300), 0.0))
    W12 = np.where(well_cond, -J12 / np.where(well_cond, det, 1.0), 0.0)
    W22 = np.where(well_cond, J11 / np.where(well_cond, det, 1.0), 0.0)

    # Gradient of v_wald wrt (sigma^2, tau^2): g_j = c^T Phi (-P_j) Phi c
    g1 = np.einsum("fp,fpq,fq->f", phi_c, mP1, phi_c)
    g2 = np.einsum("fp,fpq,fq->f", phi_c, mP2, phi_c)

    # Unidentifiable between-cluster variance check: if nu_b < 1 and d0_b == 0 and contrast loads on tau^2
    unident_between = (nub_k < 1.0) & (d0_b_global <= 0.0) & (g2 > 1e-10 * np.maximum(g1, 1e-30))

    # Kenward-Roger (1997) variance inflation: Phi_KR = Phi + 2 Phi Lambda Phi
    P1PhiP1 = np.einsum("fpq,fqr->fpr", mP1, Phi_M1)
    P1PhiP2 = np.einsum("fpq,fqr->fpr", mP1, Phi_M2)
    P2PhiP2 = np.einsum("fpq,fqr->fpr", mP2, Phi_M2)
    Lam = (
        W11[:, None, None] * (Q11 - P1PhiP1)
        + W12[:, None, None] * (2.0 * Q12 - P1PhiP2 - np.swapaxes(P1PhiP2, 1, 2))
        + W22[:, None, None] * (Q22 - P2PhiP2)
    )
    kr_add = 2.0 * np.einsum("fp,fpq,fq->f", phi_c, Lam, phi_c)
    v_kr = v_wald + np.maximum(0.0, kr_add)
    se_k = sc_k * np.sqrt(np.maximum(v_kr, 1e-300))

    # Exact posterior Satterthwaite degrees of freedom on v_kr with finite-cluster identifiability cap:
    # Compute contrast within-cluster variance fraction f_W from pure within-cluster Gram vs total Gram
    # (at unit ICC lambda=1) so extreme unbalanced designs like (2,2,100,100) at tau^2->0 NEVER leak
    # sample-level N - P degrees of freedom onto between-cluster contrasts.
    var_v = W11 * g1 * g1 + 2.0 * W12 * g1 * g2 + W22 * g2 * g2
    w_ref = np.where(hcl_k, m_k / (1.0 + m_k), 0.0) if hcl_k.shape[0] == idx_ok.size else np.where(m_k > 0.5, m_k / (1.0 + m_k), 0.0)
    A_ref = Wt_k + np.einsum("fg,fgp,fgq->fpq", w_ref, Qb_k, Qb_k)
    A_ref = 0.5 * (A_ref + np.swapaxes(A_ref, 1, 2))
    eig_r, U_r = np.linalg.eigh(A_ref)
    Phi_ref = np.einsum("fpi,fi,fqi->fpq", U_r, np.where(eig_r > 1e-13 * np.maximum(eig_r[:, -1:], 1e-30), 1.0 / np.maximum(eig_r, 1e-300), 0.0), U_r)
    pr_c = np.einsum("fpq,fq->fp", Phi_ref, cq_k)
    # Within-cluster precision share of contrast at ICC=0.5: (pr_c^T Wt_k pr_c) / (pr_c^T A_ref pr_c)
    num_w = np.maximum(0.0, np.einsum("fp,fpq,fq->f", pr_c, Wt_k, pr_c))
    den_r = np.maximum(np.einsum("fp,fp->f", pr_c, cq_k), 1e-300)
    f_w = np.clip(num_w / den_r, 0.0, 1.0)
    df_w_cap = np.maximum(1.0, np.maximum(nuw_k, 0.0) + d0w_k)
    df_b_cap = np.maximum(1.0, np.maximum(nub_k, 0.0) + d0b_k)
    ident_df_cap = f_w * df_w_cap + (1.0 - f_w) * df_b_cap
    df_k = np.clip(2.0 * (v_kr * v_kr) / np.maximum(var_v, 1e-300), 1.0, ident_df_cap)

    t_k = delta_k / np.maximum(se_k, 1e-300)
    p_k = np.asarray(t_sf_two_sided(t_k, df_k), dtype=np.float64)

    good = (
        (~unident_between)
        & np.isfinite(delta_k)
        & np.isfinite(se_k)
        & (se_k > 0.0)
        & np.isfinite(df_k)
        & (df_k >= 1.0)
        & np.isfinite(p_k)
    )
    g_idx = idx_ok[good]
    delta[g_idx] = delta_k[good]
    se[g_idx] = se_k[good]
    df_out[g_idx] = df_k[good]
    t_stat[g_idx] = t_k[good]
    p_bh[g_idx] = p_k[good]
    status[g_idx] = 0
    return delta, se, df_out, t_stat, p_bh, status


def _run_glmm_reml_eb_python(
    Y: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    cluster_id: np.ndarray,
    *,
    eb_moderate: bool = True,
    eb_trend: bool = True,
    eb_robust: bool = True,
    d0_cap: float = 50.0,
    require_obs_estimable: bool = False,
    protein_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit per-feature random-intercept LMM via exact FWL-REML + Phipson-Smyth EB + Kenward-Roger.

    Parameters
    ----------
    Y : ndarray of shape (F, N)
        Log2 / continuous response matrix (NaN allowed for missing values; Inf raises ValueError).
    X : ndarray of shape (N, P)
        Full-rank fixed-effect design matrix (1 <= P < N).
    contrast : ndarray of shape (P,)
        Nonzero contrast vector.
    cluster_id : ndarray of shape (N,)
        Integer-encoded or arbitrary cluster identifiers (at least 2 replicated clusters).
    eb_moderate : bool
        If True, apply across-gene Phipson-Smyth empirical Bayes moderation to both within-cluster
        and between-cluster variance components. If False, fit unmoderated REML + Kenward-Roger.
    eb_trend : bool
        If True (and ``eb_moderate=True``), condition between-cluster prior location on
        independent within-cluster variance ``log(sig2_post)`` (and ``log(m_B)`` when unbalanced).
    eb_robust : bool
        If True, use Phipson-Smyth (2016) Winsorized log-F moment matching + BH-calibrated
        upper-tail outlier protection.
    d0_cap : float
        Upper cap on empirical-Bayes prior degrees of freedom.
    require_obs_estimable : bool
        Retained for API parity (observed-row estimability is always enforced).
    protein_ids : ndarray of shape (F,) or None
        Optional feature labels.

    Returns
    -------
    dict
        Result dictionary compatible with ``run_glmm_dataframe()`` and ``generate_glmm_receipt()``.
    """
    _ = require_obs_estimable
    y = np.asarray(Y, dtype=np.float64, order="C")
    x = np.asarray(X, dtype=np.float64, order="C")
    c = np.asarray(contrast, dtype=np.float64, order="C")
    if y.ndim != 2 or not y.size or x.ndim != 2:
        raise ValueError("Expected nonempty Y and design matrices")
    if np.isinf(y).any():
        raise ValueError("Y must not contain infinite values")
    F, N = y.shape
    P = x.shape[1]
    if x.shape[0] != N or c.shape != (P,) or not (1 <= P < N) or P > 64:
        raise ValueError("Expected N by P design and length P contrast (P <= 64, P < N)")

    u_cl, cl_inv = np.unique(cluster_id, return_inverse=True)
    G = len(u_cl)
    cl_counts = np.bincount(cl_inv, minlength=G)
    if G < 2 or int(np.sum(cl_counts >= 2)) < 2:
        raise ValueError("GLMM requires at least 2 clusters with >= 2 observations each")

    Q, c_q, scale = _orthonormalize_design(x, c)

    Z_ind = np.zeros((N, G), dtype=np.float64)
    Z_ind[np.arange(N), cl_inv] = 1.0

    M = np.isfinite(y).astype(np.float64)
    Y0 = np.where(np.isfinite(y), y, 0.0)
    N_obs = np.sum(M, axis=1)
    m_fc = M @ Z_ind  # (F, G)
    has_cl = m_fc > 0.5
    G_obs = np.sum(has_cl, axis=1).astype(np.float64)
    m_safe = np.where(has_cl, m_fc, 1.0)

    # Exact batched Gram matrices
    QQ_flat = (Q[:, :, None] * Q[:, None, :]).reshape(N, P * P)
    G_tot = (M @ QQ_flat).reshape(F, P, P)
    G_tot = 0.5 * (G_tot + np.swapaxes(G_tot, 1, 2))

    Q_sum = np.empty((F, G, P), dtype=np.float64)
    for j in range(P):
        Q_sum[:, :, j] = (M * Q[:, j][None, :]) @ Z_ind
    Q_bar = Q_sum / m_safe[:, :, None]

    Y_sum = Y0 @ Z_ind  # (F, G)
    Y_bar = Y_sum / m_safe

    B_sum = np.einsum("fg,fgp,fgq->fpq", m_fc, Q_bar, Q_bar)
    W_tot = G_tot - B_sum
    W_tot = 0.5 * (W_tot + np.swapaxes(W_tot, 1, 2))

    Yq_tot = Y0 @ Q  # (F, P)
    YtQt = Yq_tot - np.einsum("fg,fg,fgp->fp", m_fc, Y_bar, Q_bar)
    yy_tot = np.sum(Y0 * Y0, axis=1)
    # Compute within-cluster sum of squares directly from centered observations (zero cancellation)
    Y_within = M * (Y0 - Y_bar[:, cl_inv])
    yy_within_raw = np.sum(Y_within * Y_within, axis=1)

    # Eigendecompose G_tot & W_tot for exact rank and FWL residual sums of squares
    eig_g, U_g = np.linalg.eigh(G_tot)
    max_eg = np.maximum(eig_g[:, -1], 1e-30)
    tol_g = max(N, P) * np.finfo(np.float64).eps * 64.0 * max_eg
    full_rank = (eig_g[:, 0] > tol_g) & (N_obs >= P + 4) & (G_obs >= 2.0)

    proj_g = np.einsum("fpi,fp->fi", U_g, Yq_tot)
    inv_eg = np.where(eig_g > tol_g[:, None], 1.0 / np.maximum(eig_g, 1e-300), 0.0)
    sst_res = np.maximum(0.0, yy_tot - np.sum((proj_g * proj_g) * inv_eg, axis=1))

    eig_w, U_w = np.linalg.eigh(W_tot)
    tol_w = max(N, P) * np.finfo(np.float64).eps * 64.0 * max_eg
    pos_w = eig_w > tol_w[:, None]
    rank_w = np.sum(pos_w, axis=1).astype(np.float64)
    proj_w = np.einsum("fpi,fp->fi", U_w, YtQt)
    inv_ew = np.where(pos_w, 1.0 / np.maximum(eig_w, 1e-300), 0.0)
    ssw = np.maximum(0.0, yy_within_raw - np.sum((proj_w * proj_w) * inv_ew, axis=1))
    ssb = np.maximum(0.0, sst_res - ssw)

    nu_w = N_obs - G_obs - rank_w
    nu_b = G_obs + rank_w - P

    # Exact Henderson Method 3 effective cluster size m_B = (N_obs - tr(G_tot^{-1} X_f^T Z_f Z_f^T X_f)) / nu_b
    XZZX = np.einsum("fg,fgp,fgq->fpq", m_fc * m_fc, Q_bar, Q_bar)
    G_inv = np.einsum("fpi,fi,fqi->fpq", U_g, inv_eg, U_g)
    tr_xzzx = np.einsum("fpq,fqp->f", G_inv, XZZX)
    m_fallback = np.maximum(1e-12, N_obs / np.maximum(G_obs, 1.0))
    m_B = np.where(nu_b >= 1.0, np.maximum(1e-12, (N_obs - tr_xzzx) / np.maximum(nu_b, 1.0)), m_fallback)

    msw = np.where(full_rank & (nu_w >= 1.0), ssw / np.maximum(nu_w, 1.0), np.nan)
    msb = np.where(full_rank & (nu_b >= 1.0), ssb / np.maximum(nu_b, 1.0), np.nan)

    if eb_moderate:
        d0_w, d0_w_vec, sig2_post, s0_w = fit_smyth_eb_robust(
            msw, nu_w, eb_robust=eb_robust, d0_cap=d0_cap
        )
        trend_b = _fit_between_log_trend(msb, nu_b, sig2_post, m_B) if eb_trend else None
        d0_b, d0_b_vec, vb_post, s0_b = fit_smyth_eb_robust(
            msb, nu_b, trend_log=trend_b, eb_robust=eb_robust, d0_cap=d0_cap
        )
    else:
        d0_w = 0.0
        d0_b = 0.0
        d0_w_vec = np.zeros(F, dtype=np.float64)
        d0_b_vec = np.zeros(F, dtype=np.float64)
        sig2_post = np.where(np.isfinite(msw) & (msw > 0.0), msw, np.nan)
        vb_post = np.where(np.isfinite(msb) & (msb > 0.0), msb, sig2_post)
        s0_w = np.where(np.isfinite(sig2_post), sig2_post, np.nan)
        s0_b = np.where(np.isfinite(vb_post), vb_post, np.nan)

    valid_var = full_rank & np.isfinite(sig2_post) & (sig2_post > 0.0)
    sig2_clean = np.where(valid_var, sig2_post, 1.0)
    vb_clean = np.where(valid_var & np.isfinite(vb_post) & (vb_post > 0.0), vb_post, sig2_clean)
    # Strict positivity floor (1e-12 * sig2) keeps var_cluster_1 > 0 for Base-R GLS receipts
    tau2_clean = np.maximum(1e-12 * sig2_clean, (vb_clean - sig2_clean) / m_B)
    vb_eff = sig2_clean + m_B * tau2_clean

    delta, se, df_out, t_stat, p_bh, status = _kr_satterthwaite_batch(
        Q_bar=Q_bar,
        W_tot=W_tot,
        YtQt=YtQt,
        Y_bar=Y_bar,
        m_fc=m_fc,
        has_cl=has_cl,
        N_obs=N_obs,
        G_obs=G_obs,
        c_q=c_q,
        scale=scale,
        sig2_post=sig2_clean,
        tau2_post=tau2_clean,
        vb_eff=vb_eff,
        m_B=m_B,
        d0_w_vec=d0_w_vec,
        d0_b_vec=d0_b_vec,
        valid_mask=valid_var,
        nu_w=nu_w,
        nu_b=nu_b,
        d0_b_global=d0_b,
    )

    ok_st = status == 0
    q_bh = bh_adjust(p_bh) if F > 0 else np.ones(0, dtype=np.float64)

    var_residual = np.where(ok_st, sig2_clean, np.nan)
    var_cluster_1 = np.where(ok_st, tau2_clean, np.nan)

    cap = G - 1
    p_fwer = np.where(
        ok_st & (cap > 0),
        np.minimum(1.0, F * np.asarray(t_sf_two_sided(np.where(ok_st, t_stat, 0.0), np.minimum(np.where(ok_st, df_out, 1.0), float(max(cap, 1)))), dtype=np.float64)),
        1.0,
    )

    if protein_ids is None:
        pids = np.arange(F)
    else:
        pids = np.asarray(protein_ids)

    columns = {
        "protein_id": pids,
        "delta": delta,
        "se": se,
        "df": df_out,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "status": status,
        "var_residual": var_residual,
        "var_cluster_1": var_cluster_1,
        "p_fwer": p_fwer,
    }
    try:
        import pandas as pd
        summary: Any = pd.DataFrame(columns)
    except ImportError:
        summary = columns

    prior_cov = np.diag([
        2.0 / max(d0_w, 1e-6) if d0_w > 0 else np.nan,
        2.0 / max(d0_b, 1e-6) if d0_b > 0 else np.nan,
    ])
    diagnostics = {
        "topology": "single",
        "q": 1,
        "masked": int(np.sum(status != 0)),
        "eligible": int(np.sum(full_rank & (nu_w >= 1.0) & (nu_b >= 1.0))),
        "bins": 1,
        "prior_cov": prior_cov,
        "iterations": np.zeros(F, dtype=np.int32),
        "dpc": None,
        "engine": "reml_eb_kr",
        "eb_moderate": bool(eb_moderate),
        "eb_trend": bool(eb_trend),
        "eb_robust": bool(eb_robust),
        "d0_within": float(d0_w),
        "d0_between": float(d0_b),
        "s0_within_median": float(np.nanmedian(s0_w)) if np.any(np.isfinite(s0_w)) else float("nan"),
        "s0_between_median": float(np.nanmedian(s0_b)) if np.any(np.isfinite(s0_b)) else float("nan"),
    }
    return {
        **columns,
        "summary_dict": columns,
        "summary": summary,
        "diagnostics": diagnostics,
    }


def _run_glmm_pair_eb_python(
    Y_pairs: np.ndarray,
    X_pair_pred: np.ndarray,
    W_cov: np.ndarray | None,
    cluster_id: np.ndarray,
    *,
    eb_moderate: bool = True,
    eb_trend: bool = True,
    eb_robust: bool = True,
    d0_cap: float = 50.0,
) -> dict[str, Any]:
    """Vectorized exact REML + Phipson-Smyth EB + Kenward-Roger for pair-specific predictors.

    Designed for Multiome enhancer-to-gene (E2G) cis-linkage or paired continuous regressions:
        y_{k, u} = alpha_{k, 0} + W_u^T alpha_k + beta_k * x_{k, u} + b_{k, cluster(u)} + eps_{k, u}
    where each pair k = 1..K has its own outcome vector y_k (length U) and predictor vector x_k
    (length U), sharing fixed covariates W_cov (U x C) and cluster random intercept cluster_id.
    """
    Y = np.asarray(Y_pairs, dtype=np.float64, order="C")
    Xp = np.asarray(X_pair_pred, dtype=np.float64, order="C")
    if Y.ndim != 2 or Xp.shape != Y.shape:
        raise ValueError("Y_pairs and X_pair_pred must be 2D arrays of identical shape (K, U)")
    if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(Xp)):
        raise ValueError("Y_pairs and X_pair_pred must be finite")
    K, U = Y.shape
    if W_cov is None:
        W_base = np.ones((U, 1), dtype=np.float64)
    else:
        W_arr = np.asarray(W_cov, dtype=np.float64)
        if W_arr.ndim == 1:
            W_arr = W_arr[:, None]
        if W_arr.shape[0] != U:
            raise ValueError("W_cov must have U rows matching Y_pairs.shape[1]")
        if not np.all(np.isfinite(W_arr)):
            raise ValueError("W_cov must contain only finite values (no NaN or Inf)")
        # Ensure intercept is in span(W_base) via column-equilibrated SVD (unit-scale invariant)
        W_raw = np.column_stack([np.ones(U, dtype=np.float64), W_arr])
        w_norms = np.linalg.norm(W_raw, axis=0)
        keep_nz = w_norms > 0.0
        W_eq = W_raw[:, keep_nz] / w_norms[keep_nz][None, :]
        U_s, S_s, _ = np.linalg.svd(W_eq, full_matrices=False)
        tol_s = max(U, W_eq.shape[1]) * np.finfo(np.float64).eps * 64.0 * max(float(S_s[0]), 1.0)
        W_base = U_s[:, S_s > tol_s]
    # Orthonormalize W_base (U x C0)
    Qw, _ = np.linalg.qr(W_base, mode="reduced")
    C0 = Qw.shape[1]
    P = C0 + 1
    if P >= U:
        raise ValueError("Too many covariates relative to unit count U")
    if U < P + 4:
        # Enforce 89fd30a IG_MIN_RESIDUAL_DF = 4 observed residual floor
        nan_k = np.full(K, np.nan, dtype=np.float64)
        ones_k = np.ones(K, dtype=np.float64)
        return {
            "beta": nan_k.copy(),
            "se": nan_k.copy(),
            "df": nan_k.copy(),
            "t_stat": nan_k.copy(),
            "p_bh": ones_k.copy(),
            "q_bh": ones_k.copy(),
            "status": np.ones(K, dtype=int),
            "var_residual": nan_k.copy(),
            "var_cluster": nan_k.copy(),
            "d0_within": 0.0,
            "d0_between": 0.0,
        }

    u_cl, cl_inv = np.unique(cluster_id, return_inverse=True)
    G = len(u_cl)
    Z_ind = np.zeros((U, G), dtype=np.float64)
    Z_ind[np.arange(U), cl_inv] = 1.0
    m_c = np.sum(Z_ind, axis=0)  # (G,)
    if G < 2 or int(np.sum(m_c >= 2)) < 2:
        raise ValueError("Requires at least 2 clusters with >= 2 units each")

    # Purely scale-invariant relative tolerance on orthogonalized predictor norm
    proj_x_w = Xp @ Qw  # (K, C0)
    x_orth = Xp - proj_x_w @ Qw.T  # (K, U)
    x_norm = np.linalg.norm(x_orth, axis=1)  # (K,)
    xp_norm = np.linalg.norm(Xp, axis=1)  # (K,)
    valid_x = (xp_norm > 0.0) & (x_norm > 1e-10 * xp_norm)
    # Unit-norm last column u_k = x_orth / x_norm; then c^T beta_orig = beta_k = (1 / x_norm) * gamma_P!
    u_k = x_orth / np.where(valid_x, x_norm, 1.0)[:, None]  # (K, U)
    scale_k = 1.0 / np.where(valid_x, x_norm, 1.0)  # (K,)
    c_q = np.zeros(P, dtype=np.float64)
    c_q[P - 1] = 1.0

    # Because Q_k = [Qw, u_k] is orthonormal for every valid pair k:
    # G_tot[k] = I_P identically!!
    # Cluster means of Qw (shared across all K pairs):
    Qw_sum = Z_ind.T @ Qw  # (G, C0)
    Qw_bar = Qw_sum / m_c[:, None]  # (G, C0)
    # Cluster means of u_k:
    u_sum = u_k @ Z_ind  # (K, G)
    u_bar = u_sum / m_c[None, :]  # (K, G)

    # Assemble Q_bar (K, G, P)
    Q_bar = np.empty((K, G, P), dtype=np.float64)
    Q_bar[:, :, :C0] = Qw_bar[None, :, :]
    Q_bar[:, :, C0] = u_bar

    # Total Gram is I_P; within-cluster Gram W_tot = I_P - sum_c m_c Q_bar_c^T Q_bar_c
    B_sum = np.einsum("g,kgp,kgq->kpq", m_c, Q_bar, Q_bar)
    W_tot = np.eye(P, dtype=np.float64)[None, :, :] - B_sum
    W_tot = 0.5 * (W_tot + np.swapaxes(W_tot, 1, 2))

    # Y projections
    Y_sum = Y @ Z_ind  # (K, G)
    Y_bar = Y_sum / m_c[None, :]
    Yq_tot = np.empty((K, P), dtype=np.float64)
    Yq_tot[:, :C0] = Y @ Qw
    Yq_tot[:, C0] = np.sum(Y * u_k, axis=1)
    YtQt = Yq_tot - np.einsum("g,kg,kgp->kp", m_c, Y_bar, Q_bar)

    yy_tot = np.sum(Y * Y, axis=1)
    Y_within = Y - Y_bar[:, cl_inv]
    yy_within_raw = np.sum(Y_within * Y_within, axis=1)
    sst_res = np.maximum(0.0, yy_tot - np.sum(Yq_tot * Yq_tot, axis=1))

    # Eigendecompose W_tot for exact FWL SSW, SSB, nu_w, nu_b
    eig_w, U_w = np.linalg.eigh(W_tot)
    tol_w = max(U, P) * np.finfo(np.float64).eps * 64.0
    pos_w = eig_w > tol_w
    rank_w = np.sum(pos_w, axis=1).astype(np.float64)
    proj_w = np.einsum("kpi,kp->ki", U_w, YtQt)
    inv_ew = np.where(pos_w, 1.0 / np.maximum(eig_w, 1e-300), 0.0)
    ssw = np.maximum(0.0, yy_within_raw - np.sum((proj_w * proj_w) * inv_ew, axis=1))
    ssb = np.maximum(0.0, sst_res - ssw)

    nu_w = float(U - G) - rank_w
    nu_b = float(G - P) + rank_w

    # Exact Henderson m_B (since G_tot = I_P, tr(G_tot^{-1} X^T Z Z^T X) = sum_c m_c^2 ||Q_bar_c||^2)
    tr_xzzx = np.sum((m_c * m_c)[None, :] * np.sum(Q_bar * Q_bar, axis=2), axis=1)
    m_B = np.where(nu_b >= 1.0, np.maximum(1e-12, (float(U) - tr_xzzx) / np.maximum(nu_b, 1.0)), float(U) / float(G))

    msw = np.where(valid_x & (nu_w >= 1.0), ssw / np.maximum(nu_w, 1.0), np.nan)
    msb = np.where(valid_x & (nu_b >= 1.0), ssb / np.maximum(nu_b, 1.0), np.nan)

    if eb_moderate:
        d0_w, d0_w_vec, sig2_post, s0_w = fit_smyth_eb_robust(
            msw, nu_w, eb_robust=eb_robust, d0_cap=d0_cap
        )
        trend_b = _fit_between_log_trend(msb, nu_b, sig2_post, m_B) if eb_trend else None
        d0_b, d0_b_vec, vb_post, s0_b = fit_smyth_eb_robust(
            msb, nu_b, trend_log=trend_b, eb_robust=eb_robust, d0_cap=d0_cap
        )
    else:
        d0_w = 0.0
        d0_b = 0.0
        d0_w_vec = np.zeros(K, dtype=np.float64)
        d0_b_vec = np.zeros(K, dtype=np.float64)
        sig2_post = np.where(np.isfinite(msw) & (msw > 0.0), msw, np.nan)
        vb_post = np.where(np.isfinite(msb) & (msb > 0.0), msb, sig2_post)
        s0_w = np.where(np.isfinite(sig2_post), sig2_post, np.nan)
        s0_b = np.where(np.isfinite(vb_post), vb_post, np.nan)

    valid_var = valid_x & np.isfinite(sig2_post) & (sig2_post > 0.0)
    sig2_clean = np.where(valid_var, sig2_post, 1.0)
    vb_clean = np.where(valid_var & np.isfinite(vb_post) & (vb_post > 0.0), vb_post, sig2_clean)
    tau2_clean = np.maximum(1e-12 * sig2_clean, (vb_clean - sig2_clean) / m_B)
    vb_eff = sig2_clean + m_B * tau2_clean

    m_fc = np.broadcast_to(m_c[None, :], (K, G))
    has_cl = np.ones((K, G), dtype=bool)
    N_obs = np.full(K, float(U), dtype=np.float64)
    G_obs = np.full(K, float(G), dtype=np.float64)

    delta, se, df_out, t_stat, p_bh, status = _kr_satterthwaite_batch(
        Q_bar=Q_bar,
        W_tot=W_tot,
        YtQt=YtQt,
        Y_bar=Y_bar,
        m_fc=m_fc,
        has_cl=has_cl,
        N_obs=N_obs,
        G_obs=G_obs,
        c_q=c_q,
        scale=scale_k,
        sig2_post=sig2_clean,
        tau2_post=tau2_clean,
        vb_eff=vb_eff,
        m_B=m_B,
        d0_w_vec=d0_w_vec,
        d0_b_vec=d0_b_vec,
        valid_mask=valid_var,
        nu_w=nu_w,
        nu_b=nu_b,
        d0_b_global=d0_b,
    )

    ok_st = status == 0
    q_bh = bh_adjust(p_bh) if K > 0 else np.ones(0, dtype=np.float64)

    return {
        "beta": delta,
        "se": se,
        "df": df_out,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "status": status,
        "var_residual": np.where(ok_st, sig2_clean, np.nan),
        "var_cluster": np.where(ok_st, tau2_clean, np.nan),
        "d0_within": float(d0_w),
        "d0_between": float(d0_b),
        "s0_within_median": float(np.nanmedian(s0_w)) if np.any(np.isfinite(s0_w)) else float("nan"),
        "s0_between_median": float(np.nanmedian(s0_b)) if np.any(np.isfinite(s0_b)) else float("nan"),
    }


# ---------------------------------------------------------------------------
# Native dispatch (Lane 3: libquickmaffs_glmm_eb.so, pure C99 + OpenMP)
# ---------------------------------------------------------------------------


def _native_enabled() -> bool:
    """True when the C99 native GLMM-EB engine is available and enabled."""
    try:
        from ._native_glmm_eb import native_enabled
    except ImportError:
        return False
    return bool(native_enabled())


def _run_glmm_reml_eb_native(
    y: np.ndarray,
    x: np.ndarray,
    c: np.ndarray,
    cl_inv: np.ndarray,
    G: int,
    F: int,
    P: int,
    *,
    eb_moderate: bool,
    eb_trend: bool,
    eb_robust: bool,
    d0_cap: float,
    protein_ids: np.ndarray | None,
) -> dict[str, Any]:
    """Native C99 path; assembles the exact reference return dict."""
    from ._native_glmm_eb import fit_batch, reml_batch

    stage = reml_batch(y, x, c, cl_inv, G)
    scale_arr = np.full(F, stage["scale"], dtype=np.float64)
    fit = fit_batch(
        stage, F, P, G, scale_arr,
        eb_moderate=eb_moderate, eb_trend=eb_trend, eb_robust=eb_robust,
        d0_cap=d0_cap,
    )
    delta = fit["delta"]
    se = fit["se"]
    df_out = fit["df"]
    t_stat = fit["t_stat"]
    p_bh = fit["p_bh"]
    q_bh = fit["q_bh"]
    status = fit["status"].astype(np.int64)
    ok_st = status == 0

    cap = G - 1
    p_fwer = np.where(
        ok_st & (cap > 0),
        np.minimum(1.0, F * np.asarray(t_sf_two_sided(np.where(ok_st, t_stat, 0.0), np.minimum(np.where(ok_st, df_out, 1.0), float(max(cap, 1)))), dtype=np.float64)),
        1.0,
    )

    if protein_ids is None:
        pids = np.arange(F)
    else:
        pids = np.asarray(protein_ids)

    columns = {
        "protein_id": pids,
        "delta": delta,
        "se": se,
        "df": df_out,
        "t_stat": t_stat,
        "p_bh": p_bh,
        "q_bh": q_bh,
        "status": status,
        "var_residual": fit["var_residual"],
        "var_cluster_1": fit["var_cluster_1"],
        "p_fwer": p_fwer,
    }
    try:
        import pandas as pd
        summary: Any = pd.DataFrame(columns)
    except ImportError:
        summary = columns

    d0_w = fit["d0_within"]
    d0_b = fit["d0_between"]
    s0_w = fit["s0_w"]
    s0_b = fit["s0_b"]
    prior_cov = np.diag([
        2.0 / max(d0_w, 1e-6) if d0_w > 0 else np.nan,
        2.0 / max(d0_b, 1e-6) if d0_b > 0 else np.nan,
    ])
    full_rank = stage["full_rank"].astype(bool)
    diagnostics = {
        "topology": "single",
        "q": 1,
        "masked": int(np.sum(status != 0)),
        "eligible": int(np.sum(full_rank & (stage["nu_w"] >= 1.0) & (stage["nu_b"] >= 1.0))),
        "bins": 1,
        "prior_cov": prior_cov,
        "iterations": np.zeros(F, dtype=np.int32),
        "dpc": None,
        "engine": "reml_eb_kr",
        "eb_moderate": bool(eb_moderate),
        "eb_trend": bool(eb_trend),
        "eb_robust": bool(eb_robust),
        "d0_within": float(d0_w),
        "d0_between": float(d0_b),
        "s0_within_median": float(np.nanmedian(s0_w)) if np.any(np.isfinite(s0_w)) else float("nan"),
        "s0_between_median": float(np.nanmedian(s0_b)) if np.any(np.isfinite(s0_b)) else float("nan"),
    }
    return {
        **columns,
        "summary_dict": columns,
        "summary": summary,
        "diagnostics": diagnostics,
    }


def run_glmm_reml_eb(
    Y: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    cluster_id: np.ndarray,
    *,
    eb_moderate: bool = True,
    eb_trend: bool = True,
    eb_robust: bool = True,
    d0_cap: float = 50.0,
    require_obs_estimable: bool = False,
    protein_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit per-feature random-intercept LMM via exact FWL-REML + Phipson-Smyth EB + Kenward-Roger.

    Dispatches to the pure-C99 OpenMP native engine
    (``libquickmaffs_glmm_eb.so``) when available, falling back to the
    vectorized NumPy reference implementation otherwise.  API, return dict,
    validation order, and error messages are identical on both paths.

    Parameters
    ----------
    Y : ndarray of shape (F, N)
        Log2 / continuous response matrix (NaN allowed for missing values; Inf raises ValueError).
    X : ndarray of shape (N, P)
        Full-rank fixed-effect design matrix (1 <= P < N).
    contrast : ndarray of shape (P,)
        Nonzero contrast vector.
    cluster_id : ndarray of shape (N,)
        Integer-encoded or arbitrary cluster identifiers (at least 2 replicated clusters).
    eb_moderate : bool
        If True, apply across-gene Phipson-Smyth empirical Bayes moderation to both within-cluster
        and between-cluster variance components. If False, fit unmoderated REML + Kenward-Roger.
    eb_trend : bool
        If True (and ``eb_moderate=True``), condition between-cluster prior location on
        independent within-cluster variance ``log(sig2_post)`` (and ``log(m_B)`` when unbalanced).
    eb_robust : bool
        If True, use Phipson-Smyth (2016) Winsorized log-F moment matching + BH-calibrated
        upper-tail outlier protection.
    d0_cap : float
        Upper cap on empirical-Bayes prior degrees of freedom.
    require_obs_estimable : bool
        Retained for API parity (observed-row estimability is always enforced).
    protein_ids : ndarray of shape (F,) or None
        Optional feature labels.

    Returns
    -------
    dict
        Result dictionary compatible with ``run_glmm_dataframe()`` and ``generate_glmm_receipt()``.
    """
    _ = require_obs_estimable
    y = np.asarray(Y, dtype=np.float64, order="C")
    x = np.asarray(X, dtype=np.float64, order="C")
    c = np.asarray(contrast, dtype=np.float64, order="C")
    if y.ndim != 2 or not y.size or x.ndim != 2:
        raise ValueError("Expected nonempty Y and design matrices")
    if np.isinf(y).any():
        raise ValueError("Y must not contain infinite values")
    F, N = y.shape
    P = x.shape[1]
    if x.shape[0] != N or c.shape != (P,) or not (1 <= P < N) or P > 64:
        raise ValueError("Expected N by P design and length P contrast (P <= 64, P < N)")
    u_cl, cl_inv = np.unique(cluster_id, return_inverse=True)
    G = len(u_cl)
    cl_counts = np.bincount(cl_inv, minlength=G)
    if G < 2 or int(np.sum(cl_counts >= 2)) < 2:
        raise ValueError("GLMM requires at least 2 clusters with >= 2 observations each")
    if _native_enabled():
        return _run_glmm_reml_eb_native(
            y, x, c, cl_inv, G, F, P,
            eb_moderate=eb_moderate, eb_trend=eb_trend, eb_robust=eb_robust,
            d0_cap=d0_cap, protein_ids=protein_ids,
        )
    return _run_glmm_reml_eb_python(
        Y, X, contrast, cluster_id,
        eb_moderate=eb_moderate, eb_trend=eb_trend, eb_robust=eb_robust,
        d0_cap=d0_cap, require_obs_estimable=require_obs_estimable,
        protein_ids=protein_ids,
    )


def run_glmm_pair_eb(
    Y_pairs: np.ndarray,
    X_pair_pred: np.ndarray,
    W_cov: np.ndarray | None,
    cluster_id: np.ndarray,
    *,
    eb_moderate: bool = True,
    eb_trend: bool = True,
    eb_robust: bool = True,
    d0_cap: float = 50.0,
) -> dict[str, Any]:
    """Vectorized exact REML + Phipson-Smyth EB + Kenward-Roger for pair-specific predictors.

    Designed for Multiome enhancer-to-gene (E2G) cis-linkage or paired continuous regressions:
        y_{k, u} = alpha_{k, 0} + W_u^T alpha_k + beta_k * x_{k, u} + b_{k, cluster(u)} + eps_{k, u}
    where each pair k = 1..K has its own outcome vector y_k (length U) and predictor vector x_k
    (length U), sharing fixed covariates W_cov (U x C) and cluster random intercept cluster_id.

    Dispatches to the pure-C99 OpenMP native engine when available, falling
    back to the vectorized NumPy reference implementation otherwise.
    """
    Y = np.asarray(Y_pairs, dtype=np.float64, order="C")
    Xp = np.asarray(X_pair_pred, dtype=np.float64, order="C")
    if Y.ndim != 2 or Xp.shape != Y.shape:
        raise ValueError("Y_pairs and X_pair_pred must be 2D arrays of identical shape (K, U)")
    if not np.all(np.isfinite(Y)) or not np.all(np.isfinite(Xp)):
        raise ValueError("Y_pairs and X_pair_pred must be finite")
    K, U = Y.shape
    if W_cov is None:
        W_arr = None
    else:
        W_arr = np.asarray(W_cov, dtype=np.float64)
        if W_arr.ndim == 1:
            W_arr = W_arr[:, None]
        if W_arr.shape[0] != U:
            raise ValueError("W_cov must have U rows matching Y_pairs.shape[1]")
        if not np.all(np.isfinite(W_arr)):
            raise ValueError("W_cov must contain only finite values (no NaN or Inf)")
    if _native_enabled():
        from ._native_glmm_eb import RESIDUAL_FLOOR, pair_batch

        u_cl, cl_inv = np.unique(cluster_id, return_inverse=True)
        G = len(u_cl)
        rc, out = pair_batch(
            Y, Xp, W_arr, cl_inv, G,
            eb_moderate=eb_moderate, eb_trend=eb_trend, eb_robust=eb_robust,
            d0_cap=d0_cap,
        )
        if rc == RESIDUAL_FLOOR:
            # Enforce 89fd30a IG_MIN_RESIDUAL_DF = 4 observed residual floor
            nan_k = np.full(K, np.nan, dtype=np.float64)
            ones_k = np.ones(K, dtype=np.float64)
            return {
                "beta": nan_k.copy(),
                "se": nan_k.copy(),
                "df": nan_k.copy(),
                "t_stat": nan_k.copy(),
                "p_bh": ones_k.copy(),
                "q_bh": ones_k.copy(),
                "status": np.ones(K, dtype=int),
                "var_residual": nan_k.copy(),
                "var_cluster": nan_k.copy(),
                "d0_within": 0.0,
                "d0_between": 0.0,
            }
        status = out["status"].astype(np.int64)
        s0_w = out["s0_w"]
        s0_b = out["s0_b"]
        return {
            "beta": out["beta"],
            "se": out["se"],
            "df": out["df"],
            "t_stat": out["t_stat"],
            "p_bh": out["p_bh"],
            "q_bh": out["q_bh"],
            "status": status,
            "var_residual": out["var_residual"],
            "var_cluster": out["var_cluster"],
            "d0_within": float(out["d0_within"]),
            "d0_between": float(out["d0_between"]),
            "s0_within_median": float(np.nanmedian(s0_w)) if np.any(np.isfinite(s0_w)) else float("nan"),
            "s0_between_median": float(np.nanmedian(s0_b)) if np.any(np.isfinite(s0_b)) else float("nan"),
        }
    return _run_glmm_pair_eb_python(
        Y_pairs, X_pair_pred, W_cov, cluster_id,
        eb_moderate=eb_moderate, eb_trend=eb_trend, eb_robust=eb_robust,
        d0_cap=d0_cap,
    )
