"""Exact Fisher-consistent Huberized Quasi-NB M-estimator with Group Heteroskedasticity & Clustered Sandwich Covariance."""
from __future__ import annotations

from functools import lru_cache, partial
import math
from typing import Any
import warnings

import numpy as np

from ._design import (
    binary_contrast_arm,
    empty_arm_direction,
    exclusive_levels,
    explicit_intercept,
    intercept_weights,
    predictor_basis,
    reduce_observed_design,
)
from ._identifiers import _validate_fit_params, identifier_values
from ._special import (
    _betainc_zw,
    _bfrac_scalar,
    _gammainc_p_q_scalar,
    _log_beta_term,
    chi2_sf,
    digamma,
    f_sf,
    t_sf_two_sided,
    trigamma,
)
from .native_backend import _validate_unit_ids
from .eb import fit_f_dist_robustly
from ._native_robust_eb import (
    contrast_arm_leverage_native as _native_contrast_arm_leverage,
)
def _lgamma_exact_vec(z: np.ndarray) -> np.ndarray:
    """Bit-accurate stdlib math.lgamma over float64 arrays (matches C++ std::lgamma to <1e-15)."""
    arr = np.asarray(z, dtype=np.float64)
    flat = arr.ravel()
    return np.fromiter((math.lgamma(float(v)) for v in flat), dtype=np.float64, count=flat.size).reshape(arr.shape)


def _gammainc_p_q_vec(a: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-SciPy vectorized regularized incomplete gamma (P(a, x), Q(a, x))."""
    a_b, x_b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(x, dtype=np.float64))
    af = a_b.ravel()
    xf = x_b.ravel()
    p_out = np.empty(af.size, dtype=np.float64)
    q_out = np.empty(af.size, dtype=np.float64)
    for i in range(af.size):
        pv, qv = _gammainc_p_q_scalar(float(af[i]), float(xf[i]))
        p_out[i] = pv
        q_out[i] = qv
    return p_out.reshape(a_b.shape), q_out.reshape(a_b.shape)


def _disp_c_eff(mu: np.ndarray, c_disp: float) -> np.ndarray:
    """Adaptive low-mean dispersion clipping constant guaranteeing dU_phi/dphi < 0 everywhere.

    Identically equals c_disp for all mu >= 0.57 (when c_disp = 2.5), while keeping Y in {0, 1, 2}
    unclipped at ultra-low mu so pure Poisson low-mu counts never run away to phi = 20.
    """
    return np.maximum(c_disp, (2.5 - mu) / np.sqrt(mu))


def _nb_huber_moments_ext_vec(
    mu: np.ndarray,
    phi: np.ndarray,
    c: float | np.ndarray = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact cancellation-free Stein-identity NB Huber moments (unfloored mathematical values).

    Returns (a, m, q2, r1M, r2M, m3) where:
      a   = E[psi_c(r)]
      m   = E[psi_c(r) * r]    in [0, 1]
      q2  = E[psi_c(r)^2]      in [0, 1]
      r1M = E[r * 1_{|r|<=c}]
      r2M = E[r^2 * 1_{|r|<=c}]
      m3  = E[psi_c(r)^2 * r]

    Uses exact closed-form j2 == 0 (-expm1) branch, exact Poisson gammainc branch (phi * mu < 1e-8),
    direct q = (phi*mu)/(1 + phi*mu) without 1 - p cancellation, and safe large-c boundary guards.
    Zero SciPy dependency.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    phi_arr = np.asarray(phi, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    orig_shape = np.broadcast_shapes(mu_arr.shape, phi_arr.shape, c_arr.shape)
    mu_raw = np.broadcast_to(mu_arr, orig_shape).ravel()
    phi_raw = np.broadcast_to(phi_arr, orig_shape).ravel()
    c_flat = np.broadcast_to(c_arr, orig_shape).ravel()
    n = mu_raw.size

    out_a = np.zeros(n, dtype=np.float64)
    out_m = np.ones(n, dtype=np.float64)
    out_q2 = np.ones(n, dtype=np.float64)
    out_r1m = np.zeros(n, dtype=np.float64)
    out_r2m = np.ones(n, dtype=np.float64)
    out_m3 = np.zeros(n, dtype=np.float64)

    nan_mask = np.isnan(mu_raw) | np.isnan(phi_raw) | np.isnan(c_flat)
    if np.any(nan_mask):
        out_a[nan_mask] = np.nan
        out_m[nan_mask] = np.nan
        out_q2[nan_mask] = np.nan
        out_r1m[nan_mask] = np.nan
        out_r2m[nan_mask] = np.nan
        out_m3[nan_mask] = np.nan

    zero_mask = (~nan_mask) & ((c_flat <= 0.0) | (mu_raw <= 0.0))
    if np.any(zero_mask):
        out_m[zero_mask] = 0.0
        out_q2[zero_mask] = 0.0
        out_r2m[zero_mask] = 0.0

    act = (~nan_mask) & (~zero_mask)
    if not np.any(act):
        return (
            out_a.reshape(orig_shape),
            out_m.reshape(orig_shape),
            out_q2.reshape(orig_shape),
            out_r1m.reshape(orig_shape),
            out_r2m.reshape(orig_shape),
            out_m3.reshape(orig_shape),
        )

    mu_v = np.maximum(mu_raw[act], 1e-300)
    phi_v = np.maximum(phi_raw[act], 0.0)
    c_v = c_flat[act]
    v = mu_v + phi_v * mu_v * mu_v
    sd = np.sqrt(v)
    gam1 = (1.0 + 2.0 * phi_v * mu_v) / sd

    # Default for infinite / unbounded c: (0, 1, 1, 0, 1, gam1)
    a_v = np.zeros_like(mu_v)
    m_v = np.ones_like(mu_v)
    q2_v = np.ones_like(mu_v)
    r1m_v = np.zeros_like(mu_v)
    r2m_v = np.ones_like(mu_v)
    m3_v = gam1.copy()

    with np.errstate(over="ignore", invalid="ignore"):
        lo_d = mu_v - c_v * sd
        hi_d = mu_v + c_v * sd

    fin_c = np.isfinite(c_v)
    hi_big = (~np.isfinite(hi_d)) | (hi_d > 1e15)
    q2_cap = np.where(fin_c, np.minimum(1.0, c_v * c_v), 1.0)
    m_cap = np.where(fin_c, np.minimum(1.0, c_v), 1.0)

    def _eval_boundary(k_arr: np.ndarray, mu_s: np.ndarray, phi_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f0 = np.zeros_like(mu_s)
        sf0 = np.ones_like(mu_s)
        B = np.zeros_like(mu_s)
        m_pos = k_arr >= 0
        if not np.any(m_pos):
            return f0, sf0, B
        ka = k_arr[m_pos].astype(np.float64)
        mua = mu_s[m_pos]
        pha = phi_s[m_pos]
        pois = pha * mua < 1e-8
        f0a = np.empty_like(mua)
        sf0a = np.empty_like(mua)
        Ba = np.empty_like(mua)
        if np.any(pois):
            kp = ka[pois]
            mup = mua[pois]
            sf_p, f0_p = _gammainc_p_q_vec(kp + 1.0, mup)
            f0a[pois] = f0_p
            sf0a[pois] = sf_p
            lpmf = -mup + kp * np.log(mup) - _lgamma_exact_vec(kp + 1.0)
            Ba[pois] = np.where(lpmf > -740.0, np.exp(np.clip(lpmf, -740.0, 0.0)), 0.0)
        nb = ~pois
        if np.any(nb):
            kn = ka[nb]
            mun = mua[nb]
            phn = pha[nb]
            th = 1.0 / phn
            denom = 1.0 + phn * mun
            p = 1.0 / denom
            q = (phn * mun) / denom
            # Exact cancellation-free I_p(th, k+1) and I_q(k+1, th) passing BOTH (p, q) directly
            f0_nb = np.empty(th.size, dtype=np.float64)
            sf0_nb = np.empty(th.size, dtype=np.float64)
            for idx_b in range(th.size):
                tv = float(th[idx_b])
                kv = float(kn[idx_b]) + 1.0
                pv = float(p[idx_b])
                qv = float(q[idx_b])
                f0_nb[idx_b] = _betainc_zw(tv, kv, pv, qv)
                sf0_nb[idx_b] = _betainc_zw(kv, tv, qv, pv)
            f0a[nb] = f0_nb
            sf0a[nb] = sf0_nb
            log_p = -np.log1p(phn * mun)
            log_q = np.log(np.maximum(q, 1e-300))
            lg_diff = _lgamma_exact_vec(kn + th) - _lgamma_exact_vec(kn + 1.0)
            large = th > 1e6
            # Cancellation-free Stirling difference for large k with moderate th (avoids lgamma(1e8+25)-lgamma(1e8+1) loss)
            large_k = (~large) & (kn > 1e4) & (np.abs(th - 1.0) < 0.25 * kn)
            if np.any(large_k):
                kk = kn[large_k]
                tt = th[large_k]
                dd = tt - 1.0
                kp1 = kk + 1.0
                kp_th = kk + tt
                lg_diff[large_k] = (
                    dd * np.log(kp1)
                    + (kp_th - 0.5) * np.log1p(dd / kp1)
                    - dd
                    - dd / (12.0 * kp_th * kp1)
                    + (1.0 / (360.0 * (kp_th ** 3)) - 1.0 / (360.0 * (kp1 ** 3)))
                )
            lpmf = lg_diff - _lgamma_exact_vec(th) + th * log_p + kn * log_q
            if large.any():
                t, k, h, u = th[large], kn[large], phn[large], mun[large]
                # log Gamma(t+k) - log Gamma(t) - k log(t)
                increment = (t + k - .5) * np.log1p(k/t) - k - (k/t) / (12*(t+k))
                lpmf[large] = (increment - _lgamma_exact_vec(k+1) + k*np.log(u)
                               - (t+k)*np.log1p(h*u))
            pmf = np.where(lpmf > -740.0, np.exp(np.clip(lpmf, -740.0, 0.0)), 0.0)
            Ba[nb] = (1.0 + phn * kn) * pmf
        f0[m_pos] = f0a
        sf0[m_pos] = sf0a
        B[m_pos] = Ba
        return f0, sf0, B

    # Branch A0: extreme mean mu > 1e12 with hi_d > 1e15 -> exact Gamma / Gaussian continuum limit
    continuum = mu_v > 1e8
    b_cont = fin_c & ((hi_big & (mu_v > 1e12)) | continuum)
    if np.any(b_cont):
        ph_c = phi_v[b_cont]
        c_c = c_v[b_cont]
        q2_c_cap = q2_cap[b_cont]
        m_c_cap = m_cap[b_cont]
        a_c = np.zeros_like(ph_c)
        m_c = np.zeros_like(ph_c)
        q2_c = np.zeros_like(ph_c)
        r1m_c = np.zeros_like(ph_c)
        r2m_c = np.zeros_like(ph_c)
        m3_c = np.zeros_like(ph_c)

        is_gam = ph_c >= 1e-8
        if np.any(is_gam):
            phg = ph_c[is_gam]
            cg = c_c[is_gam]
            th = 1.0 / phg
            sdg = np.sqrt(phg)
            g1g = 2.0 * sdg
            x1 = np.maximum(0.0, 1.0 - cg * sdg)
            x2 = 1.0 + cg * sdg
            p_l = np.where(x1 > 0.0, _gammainc_p_q_vec(th, th * x1)[0], 0.0)
            p_u = np.where(np.isfinite(x2), _gammainc_p_q_vec(th, th * x2)[1], 0.0)
            p_m = np.clip(1.0 - p_l - p_u, 0.0, 1.0)
            lg_th = _lgamma_exact_vec(th)
            lp1 = np.where(x1 > 0.0, th * np.log(th) - lg_th + th * np.log(np.maximum(x1, 1e-300)) - th * x1, -1e9)
            lp2 = np.where(np.isfinite(x2) & (x2 > 0.0), th * np.log(th) - lg_th + th * np.log(np.maximum(x2, 1e-300)) - th * x2, -1e9)
            B1 = np.where(lp1 > -740.0, np.exp(np.clip(lp1, -740.0, 700.0)), 0.0)
            B2 = np.where(lp2 > -740.0, np.exp(np.clip(lp2, -740.0, 700.0)), 0.0)
            r1m_g = sdg * (B1 - B2)
            a_g = cg * (p_u - p_l) + r1m_g
            r2m_g = np.maximum(0.0, p_m + (phg + x1 - 1.0) * B1 - (phg + x2 - 1.0) * B2)
            q2_g = np.clip((cg * cg) * (p_l + p_u) + r2m_g, 0.0, q2_c_cap[is_gam])
            m_g = np.clip(cg * sdg * (B1 + B2) + r2m_g, q2_g, m_c_cap[is_gam])
            t3_1 = np.where(x1 > 0.0, (2.0 * phg * sdg + ((x1 - 1.0) ** 2) / sdg + 2.0 * x1 * sdg) * B1, 0.0)
            t3_2 = (2.0 * phg * sdg + ((x2 - 1.0) ** 2) / sdg + 2.0 * x2 * sdg) * B2
            m3_g = (cg * cg) * sdg * (B2 - B1) + g1g * p_m - t3_2 + t3_1
            a_c[is_gam] = a_g
            m_c[is_gam] = m_g
            q2_c[is_gam] = q2_g
            r1m_c[is_gam] = r1m_g
            r2m_c[is_gam] = r2m_g
            m3_c[is_gam] = m3_g

        is_nrm = ~is_gam
        if np.any(is_nrm):
            cn = c_c[is_nrm]
            inv_s2 = 0.70710678118654752440
            scaled_cn = cn * inv_s2
            tail = np.fromiter((math.erfc(float(v)) for v in scaled_cn), dtype=np.float64, count=cn.size)
            erf_v = np.fromiter((math.erf(float(v)) for v in scaled_cn), dtype=np.float64, count=cn.size)
            r2m_n = _gammainc_p_q_vec(np.full_like(cn, 1.5), 0.5 * cn * cn)[0]
            q2_n = np.clip(r2m_n + (cn * cn) * tail, 0.0, q2_c_cap[is_nrm])
            m_n = np.clip(erf_v, q2_n, m_c_cap[is_nrm])
            m_c[is_nrm] = m_n
            q2_c[is_nrm] = q2_n
            r2m_c[is_nrm] = r2m_n

        a_v[b_cont] = a_c
        m_v[b_cont] = m_c
        q2_v[b_cont] = q2_c
        r1m_v[b_cont] = r1m_c
        r2m_v[b_cont] = r2m_c
        m3_v[b_cont] = m3_c

    # Branch A1: large finite hi_d > 1e15 with mu <= 1e12 and out-of-range lo_d
    b_big_other = fin_c & hi_big & (~b_cont) & ((lo_d <= 0.0) | (lo_d > 1e15))
    if np.any(b_big_other):
        q2_v[b_big_other] = q2_cap[b_big_other]
        m_v[b_big_other] = m_cap[b_big_other]
        r2m_v[b_big_other] = np.minimum(1.0, q2_cap[b_big_other])

    # Branch A2: large finite hi_d > 1e15 with finite positive lo_d <= 1e15 (only lower boundary active)
    b_lo_only = fin_c & hi_big & (~b_cont) & (lo_d > 0.0) & (lo_d <= 1e15)
    if np.any(b_lo_only):
        mu_s, ph_s, c_s, v_s, sd_s, g1_s = (
            mu_v[b_lo_only], phi_v[b_lo_only], c_v[b_lo_only], v[b_lo_only], sd[b_lo_only], gam1[b_lo_only]
        )
        k1 = np.ceil(lo_d[b_lo_only]).astype(np.int64) - 1
        f0_1, sf0_1, B1 = _eval_boundary(k1, mu_s, ph_s)
        k1f = np.maximum(k1, 0).astype(np.float64)
        p_l = f0_1
        p_m = sf0_1
        r1m_s = (mu_s / sd_s) * B1
        a_s = np.clip(-c_s * p_l + r1m_s, -c_s, c_s)
        t2_1 = np.where(k1 >= 0, (1.0 + mu_s * (k1f - mu_s) / v_s) * B1, 0.0)
        r2m_s = np.maximum(0.0, p_m + t2_1)
        q2_s = np.clip((c_s * c_s) * p_l + r2m_s, 0.0, q2_cap[b_lo_only])
        m_s = np.clip(c_s * (mu_s / sd_s) * B1 + r2m_s, 0.0, m_cap[b_lo_only])
        t3_1 = np.where(k1 >= 0, (g1_s + (mu_s / sd_s) * (((k1f - mu_s) ** 2) / v_s) + 2.0 * k1f / sd_s) * B1, 0.0)
        m3_s = -(c_s * c_s) * (mu_s / sd_s) * B1 + g1_s * p_m + t3_1
        a_v[b_lo_only] = a_s
        m_v[b_lo_only] = m_s
        q2_v[b_lo_only] = q2_s
        r1m_v[b_lo_only] = r1m_s
        r2m_v[b_lo_only] = r2m_s
        m3_v[b_lo_only] = m3_s

    # Branch B: exact j2 == 0 closed form (hi_d < 1.0)
    b0 = fin_c & (~hi_big) & (hi_d < 1.0)
    if np.any(b0):
        mu0, ph0, c0, v0, sd0, lo0 = mu_v[b0], phi_v[b0], c_v[b0], v[b0], sd[b0], lo_d[b0]
        pm = ph0 * mu0
        log_p0 = np.where(pm > 1e-15, -np.log1p(pm) / np.maximum(ph0, 1e-300), -mu0)
        p0 = np.exp(log_p0)
        p_u = np.clip(-np.expm1(log_p0), 0.0, 1.0)
        r0_abs = mu0 / sd0
        r0_sq = (mu0 * mu0) / v0
        unclip0 = lo0 <= 0.0
        r1m0 = np.where(unclip0, -p0 * r0_abs, 0.0)
        r2m0 = np.where(unclip0, p0 * r0_sq, 0.0)
        a0 = np.where(unclip0, r1m0 + c0 * p_u, c0 * (p_u - p0))
        m0 = np.where(unclip0, r2m0 + c0 * p0 * r0_abs, 2.0 * c0 * p0 * r0_abs)
        q20 = np.where(unclip0, r2m0 + (c0 * c0) * p_u, c0 * c0)
        m30 = np.where(unclip0, (c0 * c0) * r0_abs * p0 - p0 * (r0_sq * r0_abs), 0.0)
        a_v[b0] = a0
        q2_v[b0] = np.clip(q20, 0.0, q2_cap[b0])
        m_v[b0] = np.clip(m0, 0.0, m_cap[b0])
        r1m_v[b0] = r1m0
        r2m_v[b0] = r2m0
        m3_v[b0] = m30

    # Branch C: general j2 >= 1 Stein-identity closed form
    b1 = fin_c & (~b_cont) & (~hi_big) & (hi_d >= 1.0)
    if np.any(b1):
        mu1, ph1, c1, v1, sd1, g1_1 = mu_v[b1], phi_v[b1], c_v[b1], v[b1], sd[b1], gam1[b1]
        k2 = np.floor(hi_d[b1]).astype(np.int64)
        j1 = np.where(lo_d[b1] > 0.0, np.ceil(lo_d[b1]), 0.0).astype(np.int64)
        k1 = j1 - 1

        f0_2, sf0_2, B2 = _eval_boundary(k2, mu1, ph1)
        f0_1, sf0_1, B1 = _eval_boundary(k1, mu1, ph1)

        p_l = f0_1
        p_u = sf0_2
        p_m = np.clip(f0_2 - f0_1, 0.0, 1.0)
        r1m1 = (mu1 / sd1) * (B1 - B2)
        a1 = np.clip(c1 * (p_u - p_l) + r1m1, -c1, c1)

        k2f = k2.astype(np.float64)
        k1f = np.maximum(k1, 0).astype(np.float64)
        t2_2 = (1.0 + mu1 * (k2f - mu1) / v1) * B2
        t2_1 = np.where(k1 >= 0, (1.0 + mu1 * (k1f - mu1) / v1) * B1, 0.0)
        r2m1 = np.maximum(0.0, p_m - t2_2 + t2_1)
        q21 = np.clip((c1 * c1) * (p_l + p_u) + r2m1, 0.0, q2_cap[b1])
        m1 = np.clip(c1 * (mu1 / sd1) * (B1 + B2) + r2m1, 0.0, m_cap[b1])

        t3_2 = (g1_1 + (mu1 / sd1) * (((k2f - mu1) ** 2) / v1) + 2.0 * k2f / sd1) * B2
        t3_1 = np.where(k1 >= 0, (g1_1 + (mu1 / sd1) * (((k1f - mu1) ** 2) / v1) + 2.0 * k1f / sd1) * B1, 0.0)
        m31 = (c1 * c1) * (mu1 / sd1) * (B2 - B1) + g1_1 * p_m - t3_2 + t3_1

        unclipped = (k1 < 0) & (sf0_2 == 0.0) & (B2 == 0.0)
        a_v[b1] = np.where(unclipped, 0.0, a1)
        q2_v[b1] = np.where(unclipped, q2_cap[b1], q21)
        m_v[b1] = np.where(unclipped, m_cap[b1], m1)
        r1m_v[b1] = np.where(unclipped, 0.0, r1m1)
        r2m_v[b1] = np.where(unclipped, np.minimum(1.0, q2_cap[b1]), r2m1)
        m3_v[b1] = np.where(unclipped, g1_1, m31)

    out_a[act] = a_v
    out_m[act] = m_v
    out_q2[act] = q2_v
    out_r1m[act] = r1m_v
    out_r2m[act] = r2m_v
    out_m3[act] = m3_v
    return (
        out_a.reshape(orig_shape),
        out_m.reshape(orig_shape),
        out_q2.reshape(orig_shape),
        out_r1m.reshape(orig_shape),
        out_r2m.reshape(orig_shape),
        out_m3.reshape(orig_shape),
    )


@lru_cache(maxsize=8)
def _native_moment_table(c_table: float):
    """Build and cache the 384x96 NB Huber moment LUT via compiled C++17 OpenMP."""
    from .native_backend import nb_huber_moments_ext_native

    mu0 = np.log(1.5)
    phi0 = np.log(1e-4)
    du = 383.0 / (16.0 - mu0)
    dp = 95.0 / (np.log(20.0) - phi0)
    mu_g = np.exp(mu0 + np.arange(384)[:, None] / du)
    phi_g = np.exp(phi0 + np.arange(96)[None, :] / dp)
    a, m, q2, r1m, r2m = nb_huber_moments_ext_native(mu_g, phi_g, float(c_table), need_r12=True)
    return a, m, q2, r1m, r2m, np.zeros_like(a)


@lru_cache(maxsize=8)
def _python_moment_table(c_table: float):
    """Build and cache the 384x96 NB Huber moment LUT in pure Python/NumPy."""
    mu0 = np.log(1.5)
    phi0 = np.log(1e-4)
    du = 383.0 / (16.0 - mu0)
    dp = 95.0 / (np.log(20.0) - phi0)
    return _nb_huber_moments_ext_vec(
        np.exp(mu0 + np.arange(384)[:, None] / du),
        np.exp(phi0 + np.arange(96) / dp),
        float(c_table),
    )


def _fit_moments(c_table, fast, *, use_native: bool = False):
    """Use the native log-mean/log-dispersion grid, with exact off-grid moments."""
    use_nat_eff = False
    if use_native:
        from .native_backend import has_core_symbol, native_available

        use_nat_eff = native_available() and has_core_symbol("quickmaffs_nb_huber_moments_ext_vec_c_f64")

    def exact(mu, phi, c):
        # At very high counts and near the fitting dispersion floor use the
        # Gaussian score limit. The public NB moment API retains the skew term.
        ph = np.where((mu > 1e8) & (phi < 2e-4), 0., phi)
        if use_nat_eff:
            c_arr = np.asarray(c, dtype=np.float64)
            if np.all(np.isfinite(c_arr)) and np.all(c_arr > 0.0):
                from .native_backend import nb_huber_moments_ext_native

                a, m, q2, r1m, r2m = nb_huber_moments_ext_native(mu, ph, c, need_r12=True)
                return a, m, q2, r1m, r2m, np.zeros_like(a)
        return _nb_huber_moments_ext_vec(mu, ph, c)

    if not fast or not 0 < c_table < 1e6:
        return exact
    mu0 = np.log(1.5)
    phi0 = np.log(1e-4)
    du = 383.0 / (16.0 - mu0)
    dp = 95.0 / (np.log(20.0) - phi0)
    table = _native_moment_table(float(c_table)) if use_nat_eff else _python_moment_table(float(c_table))

    def _eval_cols(mu, phi, c, cols):
        mu, phi, cutoff = np.broadcast_arrays(mu, phi, c)
        inside = ((mu >= 1.5) & (mu <= 8.5e6) & (phi >= 1e-4) & (phi <= 20.0)
                  & (cutoff == c_table))
        if np.all(inside):
            u = (np.log(mu) - mu0) * du
            v = (np.log(phi) - phi0) * dp
            i = np.clip(u.astype(np.intp), 0, 382)
            j = np.clip(v.astype(np.intp), 0, 94)
            u = u - i
            v = v - j
            om_u = 1.0 - u
            om_v = 1.0 - v
            w00 = om_u * om_v
            w01 = om_u * v
            w10 = u * om_v
            w11 = u * v
            return tuple(
                w00 * table[idx][i, j] + w01 * table[idx][i, j + 1]
                + w10 * table[idx][i + 1, j] + w11 * table[idx][i + 1, j + 1]
                for idx in cols
            )
        if not np.any(inside):
            ex = exact(mu, phi, cutoff)
            return tuple(ex[idx] for idx in cols)
        u = (np.log(mu[inside]) - mu0) * du
        v = (np.log(phi[inside]) - phi0) * dp
        i = np.clip(u.astype(np.intp), 0, 382)
        j = np.clip(v.astype(np.intp), 0, 94)
        u = u - i
        v = v - j
        om_u = 1.0 - u
        om_v = 1.0 - v
        w00 = om_u * om_v
        w01 = om_u * v
        w10 = u * om_v
        w11 = u * v
        result = tuple(np.empty(mu.shape, dtype=np.float64) for _ in cols)
        for out, idx in zip(result, cols):
            values = table[idx]
            out[inside] = (w00 * values[i, j] + w01 * values[i, j + 1]
                           + w10 * values[i + 1, j] + w11 * values[i + 1, j + 1])
        outside = exact(mu[~inside], phi[~inside], cutoff[~inside])
        for out, idx in zip(result, cols):
            out[~inside] = outside[idx]
        return result

    def evaluate(mu, phi, c):
        return _eval_cols(mu, phi, c, (0, 1, 2, 3, 4, 5))

    def prepare_q2(mu_mat, c_mat):
        """Precompute log-mu LUT indices once for repeated 1D phi root-finding evaluations."""
        mu_arr = np.asarray(mu_mat, dtype=np.float64)
        c_arr = np.asarray(c_mat, dtype=np.float64)
        in_mu = (mu_arr >= 1.5) & (mu_arr <= 8.5e6) & (c_arr == c_table)
        row_all_in = np.all(in_mu, axis=1)
        u_all = (np.log(np.where(in_mu, mu_arr, 1.5)) - mu0) * du
        i_all = np.clip(u_all.astype(np.intp), 0, 382)
        uf_all = u_all - i_all
        q2_tab = table[2]

        def eval_q2_sub(g_idx: np.ndarray, phi_vals: np.ndarray) -> np.ndarray:
            phi_1d = np.asarray(phi_vals, dtype=np.float64)
            phi_in = (phi_1d >= 1e-4) & (phi_1d <= 20.0)
            ig = i_all[g_idx]
            uf = uf_all[g_idx]
            v_1d = (np.log(np.where(phi_in, phi_1d, 1e-4)) - phi0) * dp
            j_1d = np.clip(v_1d.astype(np.intp), 0, 94)
            vf = (v_1d - j_1d)[:, None]
            j_col = j_1d[:, None]
            q0 = q2_tab[ig, j_col]
            q1 = q2_tab[ig, j_col + 1]
            q_lo = q0 + vf * (q1 - q0)
            q2 = q2_tab[ig + 1, j_col]
            q3 = q2_tab[ig + 1, j_col + 1]
            q_hi = q2 + vf * (q3 - q2)
            out = q_lo + uf * (q_hi - q_lo)
            if not (np.all(phi_in) and np.all(row_all_in[g_idx])):
                mask_in = in_mu[g_idx] & phi_in[:, None]
                if not np.all(mask_in):
                    ms = mu_arr[g_idx]
                    cs = c_arr[g_idx]
                    ph_b = np.broadcast_to(phi_1d[:, None], ms.shape)
                    out[~mask_in] = exact(ms[~mask_in], ph_b[~mask_in], cs[~mask_in])[2]
            return out

        return eval_q2_sub

    evaluate.exact = exact
    evaluate.eval_cols = _eval_cols
    evaluate.prepare_q2 = prepare_q2
    return evaluate


def nb_huber_moments_vec(
    mu: np.ndarray,
    phi: np.ndarray,
    c: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(1) closed-form E_NB[psi_c(r)], E_NB[psi_c(r)*r], and E_NB[psi_c(r)^2]."""
    a, m, q2, _, _, _ = _nb_huber_moments_ext_vec(mu, phi, c)
    return a, m, q2


def _estimate_group_dispersions_with_raw(
    y: np.ndarray,
    mu: np.ndarray,
    groups: np.ndarray | None = None,
    c_disp: float = 2.5,
    prior_df: float = 4.0,
    phi_prev: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    phi_raw_prev: np.ndarray | None = None,
    cap_raw_max: float | None = None,
    hat_h: np.ndarray | None = None,
    moments=_nb_huber_moments_ext_vec,
    valid_gene=None, pool=None,
    obs_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Fisher-consistent outlier-resistant group-specific NB dispersions phi_{g,k}.

    Equates mean_{i in k} psi_{c_i}(r_{gi} / sqrt(max(1 - h_{gi}, 0.25)))^2 to its exact per-observation
    NB expectation mean_{i in k} q2(mu_{gi}, phi_{gk}; c_i) via first-downward-crossing search
    with golden-section fallback at contaminated tangencies (matches native C++ identically).
    Returns (phi_mat, phi_group, phi_raw_group).
    """
    PHI_MIN = 1e-4
    PHI_MAX = 20.0
    GRID = (1e-4, 5e-4, 3e-3, 1.5e-2, 6e-2, 0.2, 0.6, 1.5, 3.5, 7.0, 12.0, 20.0)
    GR = 0.6180339887498949

    G, N = y.shape
    if groups is None:
        groups = np.zeros(N, dtype=np.int64)
    uniq, inv = np.unique(groups, return_inverse=True)
    K = len(uniq)
    phi_group = np.full((G, K), 0.1, dtype=np.float64)
    phi_raw_group = (
        phi_raw_prev.copy() if (phi_raw_prev is not None and phi_raw_prev.shape == (G, K))
        else np.full((G, K), 0.1, dtype=np.float64)
    )
    eligible = np.all(np.isfinite(y) & (y >= 0) & np.isfinite(mu), axis=1) & (np.sum(y > 0, axis=1) >= 2)
    if valid_gene is not None:
        eligible &= valid_gene
    act_genes = eligible if active_mask is None else eligible & active_mask
    if hat_h is None:
        stud_fac = np.ones((G, N), dtype=np.float64)
    else:
        h_arr = np.broadcast_to(np.asarray(hat_h, dtype=np.float64), (G, N))
        stud_fac = 1.0 / np.sqrt(np.maximum(1.0 - np.clip(h_arr, 0.0, 0.75), 0.25))

    def moderate(k, nk, phi_k, mu_bar_k):
        # Small-n empirical Bayes moderation toward group abundance-binned median
        phi_eb = phi_k.copy()
        if nk < 100 and prior_df > 0 and np.any(eligible):
            w_prior = 1.0 if nk <= 1 else prior_df / (prior_df + max(nk - 1.0, 1.0))
            log_mu_g = np.log1p(mu_bar_k)
            n_bins = min(10, max(1, np.count_nonzero(eligible) // 50))
            if n_bins > 1:
                qs = np.quantile(log_mu_g[eligible], np.linspace(0, 1, n_bins + 1))
                qs[0] -= 1e-6
                qs[-1] += 1e-6
                trend = np.full(G, float(np.median(phi_k[eligible])), dtype=np.float64)
                for b in range(n_bins):
                    bm = (log_mu_g >= qs[b]) & (log_mu_g <= qs[b + 1])
                    if np.any(bm & eligible):
                        trend[bm] = np.median(phi_k[bm & eligible])
            else:
                trend = np.full(G, float(np.median(phi_k[eligible])), dtype=np.float64)
            phi_eb = np.exp((1.0 - w_prior) * np.log(phi_k) + w_prior * np.log(np.maximum(trend, 1e-4)))

        phi_group[eligible, k] = phi_eb[eligible]

    mubar_group = np.empty((G, K)) if pool is not None else None
    obs_w_arr = None if obs_weights is None else np.asarray(obs_weights, dtype=np.float64).reshape(-1)
    for k in range(0 if pool is not None and pool.cached() else K):
        idx = np.where(inv == k)[0]
        nk = len(idx)
        if nk == 0:
            continue
        yk = np.maximum(y[:, idx], 0.0)
        muk = np.maximum(mu[:, idx], 1e-6)
        sfk = stud_fac[:, idx]
        ck = _disp_c_eff(muk, c_disp)
        if obs_w_arr is None:
            wk_norm = None
            n_eff_k = float(nk)
            mu_bar_k = np.maximum(np.mean(muk, axis=1), 1e-4)
        else:
            wk_raw = np.maximum(obs_w_arr[idx], 0.0)
            wk_sum = float(np.sum(wk_raw))
            if wk_sum > 0.0:
                wk_norm = wk_raw / wk_sum
                wk_sq = float(np.sum(wk_norm * wk_norm))
                n_eff_k = (1.0 / wk_sq) if wk_sq > 0.0 else float(nk)
                mu_bar_k = np.maximum(np.sum(wk_norm[None, :] * muk, axis=1), 1e-4)
            else:
                wk_norm = None
                n_eff_k = float(nk)
                mu_bar_k = np.maximum(np.mean(muk, axis=1), 1e-4)

        diff_k = sfk * (yk - muk)
        mu_const = (nk > 1) and bool(np.all(muk[:, 1:] == muk[:, :1]))
        prep_q2 = getattr(moments, "prepare_q2", None)
        if mu_const:
            muk0 = muk[:, 0]
            mu2_0 = muk0 * muk0
            ck0 = ck[:, 0]
            eval_q2_k = prep_q2(muk[:, :1], ck[:, :1]) if prep_q2 is not None else None

            def _eval_u_sub(g_idx: np.ndarray, phi_vals: np.ndarray) -> np.ndarray:
                inv_sd = 1.0 / np.sqrt(muk0[g_idx] + phi_vals * mu2_0[g_idx])
                c_col = ck0[g_idx][:, None]
                r_sq = np.clip(diff_k[g_idx] * inv_sd[:, None], -c_col, c_col) ** 2
                if eval_q2_k is not None:
                    eq2_1d = eval_q2_k(g_idx, phi_vals)[:, 0]
                else:
                    _, _, eq2_m, _, _, _ = moments(muk0[g_idx], phi_vals, ck0[g_idx])
                    eq2_1d = eq2_m
                if wk_norm is None:
                    return np.mean(r_sq, axis=1) - eq2_1d
                return (r_sq @ wk_norm) - eq2_1d
        else:
            mu2_k = muk * muk
            eval_q2_k = prep_q2(muk, ck) if prep_q2 is not None else None

            def _eval_u_sub(g_idx: np.ndarray, phi_vals: np.ndarray) -> np.ndarray:
                ms = muk[g_idx]
                cs = ck[g_idx]
                sd = np.sqrt(ms + phi_vals[:, None] * mu2_k[g_idx])
                r_sq = np.clip(diff_k[g_idx] / sd, -cs, cs) ** 2
                if eval_q2_k is not None:
                    eq2 = eval_q2_k(g_idx, phi_vals)
                else:
                    _, _, eq2, _, _, _ = moments(ms, phi_vals[:, None], cs)
                if wk_norm is None:
                    return np.mean(r_sq - eq2, axis=1)
                return (r_sq - eq2) @ wk_norm

        def _solve_bracket_vec(
            g_idx: np.ndarray,
            l_lo: np.ndarray,
            u_lo: np.ndarray,
            l_hi: np.ndarray,
            u_hi: np.ndarray,
        ) -> np.ndarray:
            l_lo = l_lo.copy()
            u_lo = u_lo.copy()
            l_hi = l_hi.copy()
            u_hi = u_hi.copy()
            use_illinois = wk_norm is not None
            u_lo_s = u_lo.copy() if use_illinois else u_lo
            u_hi_s = u_hi.copy() if use_illinois else u_hi
            last_side = np.zeros(len(g_idx), dtype=np.int8) if use_illinois else None
            u_tol = (1e-12 if use_illinois else 1e-10) * np.maximum(np.maximum(np.abs(u_lo), np.abs(u_hi)), 1e-30)
            l_tol = 1e-11 if use_illinois else 1e-9
            n_it_max = 50 if use_illinois else 40
            done = np.zeros(len(g_idx), dtype=bool)
            for it in range(n_it_max):
                todo = (~done) & ((l_hi - l_lo) >= l_tol)
                if not np.any(todo):
                    break
                t_idx = np.where(todo)[0]
                ll = l_lo[t_idx]
                lh = l_hi[t_idx]
                ul = u_lo_s[t_idx]
                uh = u_hi_s[t_idx]
                l_mid = 0.5 * (ll + lh)
                if use_illinois:
                    if it % 5 != 4:
                        denom_u = ul - uh
                        valid_sec = denom_u > 0.0
                        frac = np.where(valid_sec, ul / np.where(valid_sec, denom_u, 1.0), 0.5)
                        use_sec = valid_sec & (frac > 0.05) & (frac < 0.95)
                        l_mid = np.where(use_sec, ll + (lh - ll) * frac, l_mid)
                elif it % 3 != 2:
                    denom_u = ul - uh
                    valid_sec = denom_u > 0.0
                    frac = np.where(valid_sec, ul / np.where(valid_sec, denom_u, 1.0), 0.5)
                    use_sec = valid_sec & (frac > 0.1) & (frac < 0.9)
                    l_mid = np.where(use_sec, ll + (lh - ll) * frac, l_mid)
                u_mid = _eval_u_sub(g_idx[t_idx], np.exp(l_mid))
                pos = u_mid > 0.0
                l_lo[t_idx] = np.where(pos, l_mid, ll)
                u_lo[t_idx] = np.where(pos, u_mid, u_lo[t_idx])
                l_hi[t_idx] = np.where(~pos, l_mid, lh)
                u_hi[t_idx] = np.where(~pos, u_mid, u_hi[t_idx])
                if use_illinois:
                    prev_s = last_side[t_idx]
                    u_lo_s[t_idx] = np.where(pos, u_mid, np.where(prev_s == -1, 0.5 * ul, ul))
                    u_hi_s[t_idx] = np.where(~pos, u_mid, np.where(prev_s == 1, 0.5 * uh, uh))
                    last_side[t_idx] = np.where(pos, 1, -1)
                hit = np.abs(u_mid) <= u_tol[t_idx]
                l_lo[t_idx[hit]] = l_mid[hit]
                l_hi[t_idx[hit]] = l_mid[hit]
                done[t_idx[hit]] = True
            if use_illinois:
                l_est = 0.5 * (l_lo + l_hi)
                br_ok = (~done) & (u_lo > 0.0) & (u_hi <= 0.0) & (u_lo > u_hi)
                if np.any(br_ok):
                    frac_f = np.clip(u_lo[br_ok] / (u_lo[br_ok] - u_hi[br_ok]), 0.0, 1.0)
                    l_est[br_ok] = l_lo[br_ok] + (l_hi[br_ok] - l_lo[br_ok]) * frac_f
                return np.clip(np.exp(l_est), PHI_MIN, PHI_MAX)
            return np.clip(np.exp(0.5 * (l_lo + l_hi)), PHI_MIN, PHI_MAX)

        phi_k = phi_raw_group[:, k].copy()
        rem_g = np.where(act_genes)[0]

        # Deterministic increasing log-grid scan for all active genes
        if len(rem_g) > 0:
            u_prev = _eval_u_sub(rem_g, np.full(len(rem_g), GRID[0]))
            hit0 = u_prev <= 0.0
            phi_k[rem_g[hit0]] = PHI_MIN
            alive = rem_g[~hit0]
            u_prev = u_prev[~hit0]
            min_u = u_prev.copy()
            min_idx = np.zeros(len(alive), dtype=np.int64)
            br_g: list[np.ndarray] = []
            br_llo: list[np.ndarray] = []
            br_ulo: list[np.ndarray] = []
            br_lhi: list[np.ndarray] = []
            br_uhi: list[np.ndarray] = []

            for j in range(1, len(GRID)):
                if len(alive) == 0:
                    break
                u_cur = _eval_u_sub(alive, np.full(len(alive), GRID[j]))
                cross = u_cur <= 0.0
                if np.any(cross):
                    cg = alive[cross]
                    br_g.append(cg)
                    br_llo.append(np.full(len(cg), np.log(GRID[j - 1])))
                    br_ulo.append(u_prev[cross])
                    br_lhi.append(np.full(len(cg), np.log(GRID[j])))
                    br_uhi.append(u_cur[cross])
                still = ~cross
                alive = alive[still]
                u_cur = u_cur[still]
                min_u = min_u[still]
                min_idx = min_idx[still]
                if len(alive) == 0:
                    break

                better = u_cur < min_u
                min_u = np.where(better, u_cur, min_u)
                min_idx = np.where(better, j, min_idx)

                if j == len(GRID) - 1:
                    turned = (~better) & (u_cur > min_u + 1e-4)
                    if np.any(turned):
                        for ti in np.where(turned)[0]:
                            g_i = int(alive[ti])
                            g_arr = np.array([g_i], dtype=np.int64)
                            a_l = float(np.log(GRID[max(int(min_idx[ti]) - 1, 0)]))
                            b_l = float(np.log(GRID[min(int(min_idx[ti]) + 1, j)]))
                            ua = float(_eval_u_sub(g_arr, np.array([np.exp(a_l)]))[0])
                            c_pt = b_l - GR * (b_l - a_l)
                            d_pt = a_l + GR * (b_l - a_l)
                            fc = float(_eval_u_sub(g_arr, np.array([np.exp(c_pt)]))[0])
                            fd = float(_eval_u_sub(g_arr, np.array([np.exp(d_pt)]))[0])
                            hit_gs = False
                            for _ in range(14):
                                if fc <= 0.0:
                                    phi_k[g_i] = float(_solve_bracket_vec(g_arr, np.array([a_l]), np.array([ua]), np.array([c_pt]), np.array([fc]))[0])
                                    hit_gs = True
                                    break
                                if fd <= 0.0:
                                    phi_k[g_i] = float(_solve_bracket_vec(g_arr, np.array([a_l]), np.array([ua]), np.array([d_pt]), np.array([fd]))[0])
                                    hit_gs = True
                                    break
                                if fc < fd:
                                    b_l, d_pt, fd = d_pt, c_pt, fc
                                    c_pt = b_l - GR * (b_l - a_l)
                                    fc = float(_eval_u_sub(g_arr, np.array([np.exp(c_pt)]))[0])
                                else:
                                    a_l, ua, c_pt, fc = c_pt, fc, d_pt, fd
                                    d_pt = a_l + GR * (b_l - a_l)
                                    fd = float(_eval_u_sub(g_arr, np.array([np.exp(d_pt)]))[0])
                            if not hit_gs:
                                phi_k[g_i] = float(np.clip(np.exp(0.5 * (a_l + b_l)), PHI_MIN, PHI_MAX))
                        keep = ~turned
                        alive = alive[keep]
                        u_cur = u_cur[keep]
                        min_u = min_u[keep]
                        min_idx = min_idx[keep]
                u_prev = u_cur

            if br_g:
                all_cg = np.concatenate(br_g)
                phi_k[all_cg] = _solve_bracket_vec(
                    all_cg,
                    np.concatenate(br_llo),
                    np.concatenate(br_ulo),
                    np.concatenate(br_lhi),
                    np.concatenate(br_uhi),
                )

            if len(alive) > 0:
                phi_k[alive] = PHI_MAX

        if cap_raw_max is not None:
            phi_k[act_genes] = np.minimum(phi_k[act_genes], float(cap_raw_max))

        phi_raw_group[:, k] = phi_k

        if pool is None:
            moderate(k, n_eff_k, phi_k, mu_bar_k)
        else:
            mubar_group[:, k] = mu_bar_k

    if pool is not None:
        phi_raw_group, mubar_group, eligible = pool(phi_raw_group, mubar_group, eligible)
        for k, nk in enumerate(np.bincount(inv)):
            if obs_w_arr is not None:
                wk_r = np.maximum(obs_w_arr[inv == k], 0.0)
                ws = float(np.sum(wk_r))
                if ws > 0.0:
                    wn = wk_r / ws
                    wsq = float(np.sum(wn * wn))
                    nk = (1.0 / wsq) if wsq > 0.0 else float(nk)
            moderate(k, nk, phi_raw_group[:, k], mubar_group[:, k])
    phi_mat = phi_group[:, inv]
    return phi_mat, phi_group, phi_raw_group


def estimate_robust_group_dispersions(
    y: np.ndarray,
    mu: np.ndarray,
    groups: np.ndarray | None = None,
    c_disp: float = 2.5,
    prior_df: float = 4.0,
    hat_h: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate Fisher-consistent outlier-resistant group-specific NB dispersions phi_{g,k}."""
    if groups is not None:
        groups = _validate_unit_ids(groups, "groups")
    phi_mat, phi_group, _ = _estimate_group_dispersions_with_raw(
        y, mu, groups=groups, c_disp=c_disp, prior_df=prior_df, hat_h=hat_h
    )
    return phi_mat, phi_group


def smyth_eb_parameters(
    ratio_sm: np.ndarray,
    df_eff: np.ndarray,
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
) -> tuple[float, float, bool]:
    """Exact Smyth (2004) §6.2 empirical Bayes scaled-F variance moderation parameters.

    Computes:
      e_g = log(r_g) - digamma(d_g / 2) + log(d_g / 2)
      excess_var = sample_var(e_g, ddof=1) - mean(trigamma(d_g / 2))
      trigamma(d_0 / 2) = excess_var  (d_0 -> inf cleanly when excess_var <= 0)
      prior_ratio = exp(mean(e_g) + digamma(d_0 / 2) - log(d_0 / 2))

    Returns (d0, prior_ratio, d0_is_inf). Zero SciPy dependency.
    """
    r_v = np.asarray(ratio_sm, dtype=np.float64).ravel()
    df_v = np.maximum(np.asarray(df_eff, dtype=np.float64).ravel(), 1.0)
    if len(r_v) < 2:
        return 1e6, 1.0, True

    half_d = 0.5 * df_v
    e_g = np.log(r_v) - digamma(half_d) + np.log(half_d)
    mean_e = float(np.mean(e_g))
    var_e = float(np.var(e_g, ddof=1))
    exp_var = float(np.mean(trigamma(half_d)))
    excess_var = var_e - exp_var

    if excess_var <= 2e-6:
        prior_ratio = float(np.clip(np.exp(mean_e), prior_lo, prior_hi))
        return 1e6, prior_ratio, True

    D0_MIN = 1e-3
    D0_MAX = 1e6
    if float(trigamma(0.5 * D0_MIN)) <= excess_var:
        d0 = D0_MIN
    elif float(trigamma(0.5 * D0_MAX)) >= excess_var:
        d0 = D0_MAX
    else:
        lo_l = float(np.log(D0_MIN))
        hi_l = float(np.log(D0_MAX))
        for _ in range(48):
            mid_l = 0.5 * (lo_l + hi_l)
            mid_d = float(np.exp(mid_l))
            if float(trigamma(0.5 * mid_d)) > excess_var:
                lo_l = mid_l
            else:
                hi_l = mid_l
        d0 = float(np.exp(0.5 * (lo_l + hi_l)))

    half_d0 = 0.5 * d0
    log_s0 = mean_e + float(digamma(half_d0)) - float(np.log(half_d0))
    prior_ratio = float(np.clip(np.exp(log_s0), prior_lo, prior_hi))
    return d0, prior_ratio, False


# ---------------------------------------------------------------------------
# Zero-SciPy Phipson–Smyth (2016) Robust Empirical Bayes & Small-n Guards
# ---------------------------------------------------------------------------

_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)
_GL64_U = 0.5 * (_GL64_X + 1.0)
_GL64_WU = 0.5 * _GL64_W


def _f_log_sf_scalar(x: float, df1: float, df2: float, *, sf=f_sf) -> float:
    """Accurate log P(F(df1, df2) >= x), handling deep right tails and huge x without overflow/NaN."""
    if not math.isfinite(x):
        return float("-inf") if x > 0.0 else 0.0
    if x <= 0.0:
        return 0.0
    if math.isinf(df2) or df2 > 1e12:
        p = float(chi2_sf(x * df1, df1)) if x < 1e300 / max(df1, 1.0) else 0.0
        if p > 1e-290:
            return math.log(p)
        log_y = math.log(df1) + math.log(x)
        y = math.exp(log_y) if log_y < 700.0 else float("inf")
        a = 0.5 * df1
        return (a - 1.0) * (log_y - math.log(2.0)) - 0.5 * y - math.lgamma(a)
    p = float(sf(x, df1, df2)) if x < 1e290 else 0.0
    if p > 1e-290:
        return math.log(p)
    a = 0.5 * df1
    b = 0.5 * df2
    log_d2 = math.log(df2)
    log_t = math.log(df1) + math.log(x)
    if log_t >= log_d2:
        log_denom = log_t + math.log1p(math.exp(log_d2 - log_t))
    else:
        log_denom = log_d2 + math.log1p(math.exp(log_t - log_d2))
    log_z = log_d2 - log_denom
    log_w = log_t - log_denom
    # Compute exact I_z(b, a) = (z^b w^a / B(b, a)) * bfrac(b, a, z, w) in log space
    z = math.exp(log_z) if log_z > -700.0 else 0.0
    w = math.exp(log_w) if log_w > -700.0 else 0.0
    if z > 1e-290 and w > 1e-290:
        lam = b * w - a * z
        if lam >= 0.0:
            r_cf = _bfrac_scalar(b, a, z, w, lam)
            if r_cf > 0.0 and math.isfinite(r_cf):
                return _log_beta_term(b, a, z, w) + math.log(r_cf)
    # Overflow-safe ultra-deep right tail (z -> 0, w -> 1): I_z(b, a) = z^b w^a / (b B(b, a)) * (1 + O(z))
    log_b_inv = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return log_b_inv + b * log_z + a * log_w - math.log(b)


def _qbeta_scalar(p: float, a: float, b: float) -> float:
    """Invert regularized incomplete beta I_z(a, b) = p for z in (0, 1) to ~1e-12."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    z = a / (a + b)
    log_b_inv = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    for _ in range(60):
        cdf = _betainc_zw(a, b, z, 1.0 - z)
        err = cdf - p
        if err < 0.0:
            lo = z
        else:
            hi = z
        if abs(err) <= 1e-12 * max(p, 1.0 - p, 1e-12) or (hi - lo) <= 1e-13 * max(z, 1e-12):
            break
        if 1e-15 < z < 1.0 - 1e-15:
            lp = log_b_inv + (a - 1.0) * math.log(z) + (b - 1.0) * math.log1p(-z)
            if -600.0 < lp < 600.0:
                zn = z - err / math.exp(lp)
                if lo < zn < hi:
                    z = zn
                    continue
        z = 0.5 * (lo + hi)
    return z


def _qgamma_scalar(p: float, a: float) -> float:
    """Invert regularized lower incomplete gamma P(a, y) = p for y > 0."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return float("inf")
    y = max(a, 0.5)
    lo = 0.0
    hi = y
    while _gammainc_p_q_scalar(a, hi)[0] < p:
        lo = hi
        hi *= 2.0
        if hi > 1e12:
            break
    if lo == 0.0:
        while _gammainc_p_q_scalar(a, y)[0] > p and y > 1e-15:
            hi = y
            y *= 0.5
        lo = y
    lg_a = math.lgamma(a)
    z = 0.5 * (lo + hi)
    for _ in range(60):
        cdf, _ = _gammainc_p_q_scalar(a, z)
        err = cdf - p
        if err < 0.0:
            lo = z
        else:
            hi = z
        if abs(err) <= 1e-12 * max(p, 1.0 - p, 1e-12) or (hi - lo) <= 1e-13 * max(z, 1e-12):
            break
        if z > 1e-30:
            lp = (a - 1.0) * math.log(z) - z - lg_a
            if -600.0 < lp < 600.0:
                zn = z - err / math.exp(lp)
                if lo < zn < hi:
                    z = zn
                    continue
        z = 0.5 * (lo + hi)
    return z


def _qf_scalar(p: float, df1: float, df2: float) -> float:
    """Exact quantile of F(df1, df2) at lower-tail probability p in (0, 1)."""
    if math.isinf(df2) or df2 > 1e12:
        return 2.0 * _qgamma_scalar(p, 0.5 * df1) / df1
    z = _qbeta_scalar(p, 0.5 * df1, 0.5 * df2)
    return (df2 / df1) * (z / max(1.0 - z, 1e-300))


def _winsorized_log_f_moments(df1: float, df2: float, p_lo: float, p_hi: float) -> tuple[float, float]:
    """Exact mean and variance of Winsorized log(F(df1, df2)) with tail probabilities (p_lo, p_hi).

    Uses log-coordinate quadrature (log(y) for chi2/df1, logit(z) = log(z/(1-z)) for Beta(a,b))
    so integrands are smooth and non-singular even for tiny df2 < 1 and one-sided tails (p_lo=0 or p_hi=0).
    """
    eps_p = 1e-12
    p_lo_eff = max(float(p_lo), eps_p)
    p_hi_eff = max(float(p_hi), eps_p)
    if math.isinf(df2) or df2 > 1e12:
        a = 0.5 * df1
        y_lo = max(_qgamma_scalar(p_lo_eff, a), 1e-300)
        y_hi = min(max(_qgamma_scalar(1.0 - p_hi_eff, a), y_lo * (1.0 + 1e-12)), 1e12)
        ly_lo = math.log(y_lo)
        ly_hi = math.log(y_hi)
        ly_nodes = ly_lo + (ly_hi - ly_lo) * _GL64_U
        y_nodes = np.exp(ly_nodes)
        log_f = ly_nodes + math.log(2.0 / df1)
        # In s = log(y), dy = y ds -> pdf(s) = exp(a * s - y - lgamma(a))
        log_pdf = a * ly_nodes - y_nodes - math.lgamma(a)
        w = (ly_hi - ly_lo) * _GL64_WU * np.exp(np.clip(log_pdf, -740.0, 700.0))
        z_lo = ly_lo + math.log(2.0 / df1)
        z_hi = ly_hi + math.log(2.0 / df1)
        m = float(np.sum(w * log_f)) + (z_lo * p_lo if p_lo > 0.0 else 0.0) + (z_hi * p_hi if p_hi > 0.0 else 0.0)
        v = (
            float(np.sum(w * (log_f - m) ** 2))
            + (((z_lo - m) ** 2) * p_lo if p_lo > 0.0 else 0.0)
            + (((z_hi - m) ** 2) * p_hi if p_hi > 0.0 else 0.0)
        )
        return m, v

    a = 0.5 * df1
    b = 0.5 * df2
    z_lo = min(max(_qbeta_scalar(p_lo_eff, a, b), 1e-15), 1.0 - 1e-15)
    z_hi = min(max(_qbeta_scalar(1.0 - p_hi_eff, a, b), z_lo), 1.0 - 1e-15)
    # Logit transform t = log(z / (1 - z)): dz = z(1-z) dt => beta_pdf(z) dz = z^a (1-z)^b / B(a,b) dt
    # Completely smooth with zero endpoint singularity even when a < 1 or b < 1!
    t_lo = math.log(z_lo) - math.log1p(-z_lo)
    t_hi = math.log(z_hi) - math.log1p(-z_hi)
    tn = t_lo + (t_hi - t_lo) * _GL64_U
    # Numerically stable log(sigmoid(t)) = -logaddexp(0, -t), log(1 - sigmoid(t)) = -logaddexp(0, t)
    log_z = -np.logaddexp(0.0, -tn)
    log_1mz = -np.logaddexp(0.0, tn)
    log_b_inv = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    log_pdf = log_b_inv + a * log_z + b * log_1mz
    w = (t_hi - t_lo) * _GL64_WU * np.exp(np.clip(log_pdf, -740.0, 700.0))
    log_ratio = math.log(df2 / df1)
    log_fn = log_ratio + tn
    lf_lo = log_ratio + t_lo
    lf_hi = log_ratio + t_hi
    m = float(np.sum(w * log_fn)) + (lf_lo * p_lo if p_lo > 0.0 else 0.0) + (lf_hi * p_hi if p_hi > 0.0 else 0.0)
    v = (
        float(np.sum(w * (log_fn - m) ** 2))
        + (((lf_lo - m) ** 2) * p_lo if p_lo > 0.0 else 0.0)
        + (((lf_hi - m) ** 2) * p_hi if p_hi > 0.0 else 0.0)
    )
    return m, v


def _tie_averaged_ranks(vals: np.ndarray, rtol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-based tie-averaged ascending ranks and tie-group IDs (grouping within rtol)."""
    n = vals.size
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    ranks = np.empty(n, dtype=np.float64)
    grp_ord = np.empty(n, dtype=np.int64)
    i = 0
    gid = 0
    while i < n:
        j = i + 1
        base = float(sv[i])
        tol = rtol * max(abs(base), 1.0)
        while j < n and abs(float(sv[j]) - base) <= tol:
            j += 1
        avg_r = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_r
        grp_ord[i:j] = gid
        gid += 1
        i = j
    grp_id = np.empty(n, dtype=np.int64)
    grp_id[order] = grp_ord
    return ranks, grp_id


def _solve_outlier_df2(
    max_f: float,
    df1: float,
    d_hi: float,
    log_sf_fn,
) -> float:
    """Solve log P(F_{df1, d} >= max_f) = log(0.5) on [1e-6, min(d_hi, 1e6)] by bisection."""
    lo_d = 1e-6
    hi_d = min(d_hi, 1e6) if math.isfinite(d_hi) else 1e6
    if (not math.isfinite(max_f)) or max_f <= 0.0 or hi_d <= lo_d:
        return lo_d
    target = math.log(0.5)
    f_lo = log_sf_fn(max_f, df1, lo_d)
    if (not math.isfinite(f_lo)) or f_lo <= target:
        return lo_d
    f_hi = log_sf_fn(max_f, df1, hi_d)
    if math.isfinite(f_hi) and f_hi >= target:
        return hi_d
    lo_l = math.log(lo_d)
    hi_l = math.log(hi_d)
    for _ in range(52):
        mid_l = 0.5 * (lo_l + hi_l)
        fm = log_sf_fn(max_f, df1, math.exp(mid_l))
        if math.isfinite(fm) and fm > target:
            lo_l = mid_l
        else:
            hi_l = mid_l
    return math.exp(0.5 * (lo_l + hi_l))


def _pava_monotone_desc_f(
    df2_raw: np.ndarray,
    grp_id: np.ndarray,
) -> np.ndarray:
    """Tie-grouped Pool Adjacent Violators (Barlow et al. 1972), non-decreasing as fstat decreases."""
    n = df2_raw.size
    if n == 0:
        return df2_raw.copy()
    n_groups = int(np.max(grp_id)) + 1
    g_sum = np.zeros(n_groups, dtype=np.float64)
    g_cnt = np.zeros(n_groups, dtype=np.int64)
    g_inf = np.zeros(n_groups, dtype=bool)
    for i in range(n):
        g = int(grp_id[i])
        v = float(df2_raw[i])
        g_cnt[g] += 1
        if math.isinf(v):
            g_inf[g] = True
        else:
            g_sum[g] += v
    blk_val: list[float] = []
    blk_wt: list[int] = []
    blk_cnt: list[int] = []
    for g in range(n_groups - 1, -1, -1):
        w = int(g_cnt[g])
        val = float("inf") if g_inf[g] else (g_sum[g] / float(w))
        blk_val.append(val)
        blk_wt.append(w)
        blk_cnt.append(1)
        while len(blk_val) >= 2 and blk_val[-2] > blk_val[-1]:
            v2, w2, c2 = blk_val.pop(), blk_wt.pop(), blk_cnt.pop()
            v1, w1, c1 = blk_val[-1], blk_wt[-1], blk_cnt[-1]
            w_tot = w1 + w2
            blk_val[-1] = (
                float("inf")
                if (math.isinf(v1) or math.isinf(v2))
                else ((v1 * float(w1) + v2 * float(w2)) / float(w_tot))
            )
            blk_wt[-1] = w_tot
            blk_cnt[-1] = c1 + c2
    g_out = np.empty(n_groups, dtype=np.float64)
    pos = n_groups - 1
    for val, cnt in zip(blk_val, blk_cnt):
        for _ in range(cnt):
            g_out[pos] = val
            pos -= 1
    return g_out[grp_id]


def phipson_smyth_eb_parameters(
    ratio_sm: np.ndarray,
    df_eff: np.ndarray,
    winsor_tail_p: tuple[float, float] = (0.05, 0.10),
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
    *, use_native: bool = True,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Zero-SciPy Phipson-Smyth (2016) robust empirical Bayes scaled-F variance moderation.

    Clean-room implementation of Winsorised log-F moment estimation of ``(d0, s0^2)``
    and gene-specific posterior prior degrees of freedom ``df2_shrunk[g]``
    (Phipson, Lee, Majewski, Alexander & Smyth 2016, *Ann. Appl. Stat.* 10(2):946-963),
    using exact log-space bisection for the outlier prior df median-match equation
    ``P(F_{df1, d0_out} >= F_max) = 0.5`` and tie-grouped Pool Adjacent Violators
    (Barlow et al. 1972) isotonic smoothing. Prior scale is bounded to
    ``[prior_lo, prior_hi] = [0.01, 100.0]`` and downstream pipeline moderation caps
    ``d0`` at ``d0_cap = 50.0``.

    Returns ``(d0, s02, df2_shrunk, prob_outlier)`` where ``df2_shrunk`` and
    ``prob_outlier`` have shape ``(n,)``.
    """
    # A reference fit must not switch tail implementations when core is installed.
    sf = f_sf if use_native else partial(f_sf, use_native=False)
    log_sf = partial(_f_log_sf_scalar, sf=sf)
    x_raw = np.asarray(ratio_sm, dtype=np.float64).ravel()
    df_raw = np.asarray(df_eff, dtype=np.float64).ravel()
    n_orig = x_raw.size
    ok = np.isfinite(x_raw) & (x_raw >= 0.0) & np.isfinite(df_raw) & (df_raw > 1e-6)
    if not np.all(ok):
        if int(np.sum(ok)) < 2:
            return float("inf"), 1.0, np.full(n_orig, float("inf"), dtype=np.float64), np.zeros(n_orig, dtype=np.float64)
        d0_s, s0_s, df2s_s, pout_s = phipson_smyth_eb_parameters(
            x_raw[ok], df_raw[ok], winsor_tail_p=winsor_tail_p, prior_lo=prior_lo, prior_hi=prior_hi, use_native=use_native
        )
        df2_full = np.full(n_orig, d0_s, dtype=np.float64)
        pout_full = np.zeros(n_orig, dtype=np.float64)
        df2_full[ok] = df2s_s
        pout_full[ok] = pout_s
        return d0_s, s0_s, df2_full, pout_full

    x_arr = x_raw.copy()
    df_arr = np.maximum(df_raw, 1.0)
    n = x_arr.size
    if n == 0:
        return float("inf"), 1.0, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    med = float(np.median(x_arr))
    if not math.isfinite(med) or med <= 0.0:
        return float("inf"), 1.0, np.full(n, float("inf"), dtype=np.float64), np.zeros(n, dtype=np.float64)
    x_arr = np.maximum(x_arr, med * 1e-12)

    if n < 3:
        d0, s02, is_inf = smyth_eb_parameters(x_arr, df_arr, prior_lo, prior_hi)
        d0_out = float("inf") if is_inf else d0
        return d0_out, s02, np.full(n, d0_out, dtype=np.float64), np.zeros(n, dtype=np.float64)

    p_lo, p_hi = float(winsor_tail_p[0]), float(winsor_tail_p[1])
    d0_nr, s0_nr, nr_is_inf = smyth_eb_parameters(x_arr, df_arr, prior_lo, prior_hi)

    if p_lo < 1.0 / n and p_hi < 1.0 / n:
        d0_out = float("inf") if nr_is_inf else d0_nr
        return d0_out, s0_nr, np.full(n, d0_out, dtype=np.float64), np.zeros(n, dtype=np.float64)

    df1_max = float(np.max(df_arr))
    df1_min = float(np.min(df_arr))
    x_eq = x_arr.copy()
    if (df1_max - df1_min) > 1e-6 * max(df1_max, 1.0):
        d2_map = float("inf") if nr_is_inf else d0_nr
        f_orig = x_arr / max(s0_nr, 1e-30)
        need = df_arr < (df1_max - 1e-9)
        if np.any(need):
            idx_n = np.flatnonzero(need)
            if math.isinf(d2_map):
                p_up = np.asarray(chi2_sf(f_orig[idx_n] * df_arr[idx_n], df_arr[idx_n]), dtype=np.float64)
            else:
                p_up = np.asarray(sf(f_orig[idx_n], df_arr[idx_n], d2_map), dtype=np.float64)
            q_lo_g = _qf_scalar(1e-12, df1_max, d2_map)
            q_hi_g = _qf_scalar(1.0 - 1e-12, df1_max, d2_map)
            lf_grid = np.linspace(math.log(max(q_lo_g, 1e-30)), math.log(max(q_hi_g, 1e-20)), 256)
            f_grid = np.exp(lf_grid)
            if math.isinf(d2_map):
                sf_grid = np.asarray(chi2_sf(f_grid * df1_max, df1_max), dtype=np.float64)
            else:
                sf_grid = np.asarray(sf(f_grid, df1_max, d2_map), dtype=np.float64)
            sf_inc = sf_grid[::-1]
            lf_rev = lf_grid[::-1]
            is_up = p_up <= 0.5
            f_mapped = np.empty_like(p_up)
            if np.any(is_up):
                pu_sub = p_up[is_up]
                in_g = pu_sub >= float(sf_inc[0])
                fm_up = np.empty_like(pu_sub)
                if np.any(in_g):
                    log_sf_inc = np.log(np.maximum(sf_inc, 1e-300))
                    fm_up[in_g] = np.exp(np.interp(np.log(pu_sub[in_g]), log_sf_inc, lf_rev))
                if np.any(~in_g):
                    up_pos = np.flatnonzero(is_up)
                    for ii in np.flatnonzero(~in_g):
                        g_loc = idx_n[up_pos[ii]]
                        lt_target = log_sf(float(f_orig[g_loc]), float(df_arr[g_loc]), d2_map)
                        lo_b, hi_b = float(lf_grid[-1]), float(lf_grid[-1]) + 2.0
                        while log_sf(math.exp(hi_b), df1_max, d2_map) > lt_target and hi_b < 500.0:
                            lo_b = hi_b
                            hi_b += 4.0
                        for _ in range(40):
                            mid_b = 0.5 * (lo_b + hi_b)
                            if log_sf(math.exp(mid_b), df1_max, d2_map) > lt_target:
                                lo_b = mid_b
                            else:
                                hi_b = mid_b
                        fm_up[ii] = math.exp(0.5 * (lo_b + hi_b))
                f_mapped[is_up] = fm_up
            if np.any(~is_up):
                cdf_grid = np.clip(1.0 - sf_grid, 1e-300, 1.0)
                cdf_sub = np.clip(1.0 - p_up[~is_up], float(cdf_grid[0]), 0.5)
                f_mapped[~is_up] = np.exp(np.interp(np.log(cdf_sub), np.log(cdf_grid), lf_grid))
            x_eq[idx_n] = f_mapped * s0_nr

    z = np.log(x_eq)
    z_sorted = np.sort(z)
    k_trim = int(math.floor(p_hi * n))
    ztrend = float(np.mean(z_sorted[k_trim : n - k_trim])) if (2 * k_trim < n) else float(np.mean(z_sorted))
    zresid = z - ztrend
    q_lo, q_hi = float(np.quantile(zresid, p_lo)), float(np.quantile(zresid, 1.0 - p_hi))
    zwins = np.clip(zresid, q_lo, q_hi)
    zwmean = float(np.mean(zwins))
    zwvar = float(np.var(zwins, ddof=1))

    m_inf, v_inf = _winsorized_log_f_moments(df1_max, float("inf"), p_lo, p_hi)
    if zwvar <= v_inf:
        d0 = float("inf")
        ztrend_corr = ztrend + zwmean - m_inf
        s02 = float(np.clip(math.exp(ztrend_corr), prior_lo, prior_hi))
        fstat = np.exp(z - ztrend_corr)
        tail_p = np.asarray(chi2_sf(fstat * df1_max, df1_max), dtype=np.float64)
        ranks, grp_id = _tie_averaged_ranks(fstat, rtol=1e-12)
        emp_tail = (n - ranks + 0.5) / float(n)
        prob_not_out = np.minimum(tail_p / emp_tail, 1.0)
        prob_out = 1.0 - prob_not_out
        df2_shrunk = np.full(n, float("inf"), dtype=np.float64)
        out_m = prob_out > 0.0
        if np.any(out_m):
            max_f = float(np.max(fstat))
            df2_out = _solve_outlier_df2(max_f, df1_max, 1e6, log_sf)
            df2_shrunk[out_m] = df2_out / prob_out[out_m]
            df2_shrunk = _pava_monotone_desc_f(df2_shrunk, grp_id)
        return d0, s02, df2_shrunk, prob_out

    if nr_is_inf:
        u_lo = 1e-4 / (1.0 + 1e-4)
    else:
        u_lo = d0_nr / (1.0 + d0_nr)
    _, v_lo = _winsorized_log_f_moments(df1_max, u_lo / (1.0 - u_lo), p_lo, p_hi)
    if zwvar >= v_lo:
        d0 = u_lo / (1.0 - u_lo)
    else:
        lo_u, hi_u = u_lo, 1.0 - 1e-10
        for _ in range(42):
            mid_u = 0.5 * (lo_u + hi_u)
            d_mid = mid_u / (1.0 - mid_u)
            _, v_mid = _winsorized_log_f_moments(df1_max, d_mid, p_lo, p_hi)
            if v_mid > zwvar:
                lo_u = mid_u
            else:
                hi_u = mid_u
        u_sol = 0.5 * (lo_u + hi_u)
        d0 = u_sol / (1.0 - u_sol)

    m_sol, _ = _winsorized_log_f_moments(df1_max, d0, p_lo, p_hi)
    ztrend_corr = ztrend + zwmean - m_sol
    s02 = float(np.clip(math.exp(ztrend_corr), prior_lo, prior_hi))
    fstat = np.exp(z - ztrend_corr)

    tail_p = np.asarray(sf(fstat, df1_max, d0), dtype=np.float64)
    log_tail_p = np.empty(n, dtype=np.float64)
    safe = tail_p > 1e-290
    log_tail_p[safe] = np.log(tail_p[safe])
    if np.any(~safe):
        for idx_s in np.flatnonzero(~safe):
            log_tail_p[idx_s] = log_sf(float(fstat[idx_s]), df1_max, d0)

    ranks, grp_id = _tie_averaged_ranks(fstat, rtol=1e-12)
    log_emp_tail = np.log((n - ranks + 0.5) / float(n))
    log_prob_not_out = np.minimum(log_tail_p - log_emp_tail, 0.0)
    prob_not_out = np.exp(log_prob_not_out)
    prob_out = -np.expm1(log_prob_not_out)

    if np.any(log_prob_not_out < 0.0):
        max_f = float(np.max(fstat))
        df2_out = _solve_outlier_df2(max_f, df1_max, d0, log_sf)
        df2_raw = prob_not_out * d0 + prob_out * df2_out
        df2_shrunk = _pava_monotone_desc_f(df2_raw, grp_id)
    else:
        df2_shrunk = np.full(n, d0, dtype=np.float64)

    return d0, s02, df2_shrunk, prob_out


def _max_design_leverage(X: np.ndarray) -> float:
    """Strictly GL(P)- and S_N-invariant max hat-matrix leverage max_i (X (X^T X)^+ X^T)_{ii}."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        return 1.0
    col_s = np.max(np.abs(X_arr), axis=0)
    nz = col_s > 0.0
    if not np.any(nz):
        return 0.0
    X_eq = X_arr[:, nz] / col_s[nz][None, :]
    U, s, _ = np.linalg.svd(X_eq, full_matrices=False)
    tol = float(s.max(initial=0.0)) * np.finfo(np.float64).eps * max(X_eq.shape)
    rank = int(np.count_nonzero(s > tol))
    if rank == 0:
        return 0.0
    Q = U[:, :rank]
    return float(np.max(np.sum(Q * Q, axis=1)))


def _contrast_effective_arm_leverage_py(
    X: np.ndarray,
    contrast: np.ndarray | None = None,
) -> float:
    """Pure-NumPy reference implementation of ``_contrast_effective_arm_leverage``.

    Kept verbatim as the fallback when ``native/libquickmaffs_robust_eb.so`` is
    absent; the public wrapper dispatches to the C99 kernel by default.

    For a contrast dual vector ``d = Q c_q`` (where ``Q`` is an orthonormal basis of ``col(X)``),
    uses the minimum Kish effective sample size across the positive and negative arms of ``d``:
    ``n_arm_eff = min((sum d_+)^2 / ||d_+||^2, (sum d_-)^2 / ||d_-||^2)``, returning
    ``h_c = 1 / n_arm_eff``. Falls back to ``||d||_4^4 / ||d||_2^4`` for one-sided contrasts,
    or whole-design ``_max_design_leverage(X)`` when no valid contrast is supplied.

    On balanced k-per-group designs (even with 8 groups), ``h_c = 1/k`` exactly; on large-N
    cohorts with nuisance continuous covariates (e.g. ``20v20 + age``) or a small off-target
    nuisance batch (e.g. ``50v50 + 2-sample batch``), ``h_c ~ 1/n_arm`` instead of blowing up
    to the worst single-row hat leverage.
    """
    if contrast is None:
        return _max_design_leverage(X)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        return 0.0
    C_arr = np.asarray(contrast, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    if C_arr.shape[0] == 0 or C_arr.shape[1] != X_arr.shape[1]:
        return _max_design_leverage(X_arr)
    col_s = np.max(np.abs(X_arr), axis=0)
    nz = col_s > 0.0
    if not np.any(nz):
        return 0.0
    X_eq = X_arr[:, nz] / col_s[nz][None, :]
    C_eq = C_arr[:, nz] / col_s[nz][None, :]
    U, s, Vt = np.linalg.svd(X_eq, full_matrices=False)
    tol = float(s.max(initial=0.0)) * np.finfo(np.float64).eps * max(X_eq.shape)
    keep = s > tol
    if not np.any(keep):
        return 0.0
    Q = U[:, keep]
    s_k = s[keep]
    Vt_k = Vt[keep, :]
    max_hc = 0.0
    found = False
    for r in range(C_eq.shape[0]):
        cr = C_eq[r]
        if not np.all(np.isfinite(cr)) or float(np.max(np.abs(cr))) == 0.0:
            continue
        if np.any(C_arr[r, ~nz] != 0):
            continue
        cr = cr / np.max(np.abs(cr))
        projected = Vt_k @ cr
        # A difference of squared norms cannot resolve a 1e-20 residual.
        lost = cr - Vt_k.T @ projected
        threshold = 1e-20 * (cr @ cr)
        if projected @ projected <= threshold or lost @ lost > threshold:
            continue
        cq = projected / s_k
        norm_cq = float(np.linalg.norm(cq))
        if not (math.isfinite(norm_cq) and norm_cq > 0.0):
            continue
        d = Q @ (cq / norm_cq)  # unit-norm dual vector, strictly GL(P)/scale invariant
        d_max = float(np.max(np.abs(d)))
        if d_max <= 0.0:
            continue
        dtol = 1e-9 * d_max
        dp = d[d > dtol]
        dn = -d[d < -dtol]
        if dp.size > 0 and dn.size > 0:
            sp1 = float(np.sum(np.sort(dp)))
            sp2 = float(np.sum(np.sort(dp * dp)))
            sn1 = float(np.sum(np.sort(dn)))
            sn2 = float(np.sum(np.sort(dn * dn)))
            n_eff_p = (sp1 * sp1) / max(sp2, 1e-300)
            n_eff_n = (sn1 * sn1) / max(sn2, 1e-300)
            hc = 1.0 / max(min(n_eff_p, n_eff_n), 1.0)
        else:
            d2 = d * d
            s2 = float(np.sum(np.sort(d2)))
            s4 = float(np.sum(np.sort(d2 * d2)))
            hc = s4 / max(s2 * s2, 1e-300)
        found = True
        if hc > max_hc:
            max_hc = hc
    return max_hc if found else _max_design_leverage(X_arr)


def _contrast_effective_arm_leverage(
    X: np.ndarray,
    contrast: np.ndarray | None = None,
    *,
    snap: bool = False,
) -> float:
    """Strictly GL(P)/S_N/contrast-scale-invariant effective arm leverage along tested contrast(s).

    For a contrast dual vector ``d = Q c_q`` (where ``Q`` is an orthonormal basis of ``col(X)``),
    uses the minimum Kish effective sample size across the positive and negative arms of ``d``:
    ``n_arm_eff = min((sum d_+)^2 / ||d_+||^2, (sum d_-)^2 / ||d_-||^2)``, returning
    ``h_c = 1 / n_arm_eff``. Falls back to ``||d||_4^4 / ||d||_2^4`` for one-sided contrasts,
    or whole-design ``_max_design_leverage(X)`` when no valid contrast is supplied.

    Tier selection uses ``snap=True`` for the common 2**-30 grid. Raw diagnostics
    retain their original precision for cross-backend comparisons.
    On balanced k-per-group designs (even with 8 groups), ``h_c = 1/k`` exactly; on large-N
    cohorts with nuisance continuous covariates (e.g. ``20v20 + age``) or a small off-target
    nuisance batch (e.g. ``50v50 + 2-sample batch``), ``h_c ~ 1/n_arm`` instead of blowing up
    to the worst single-row hat leverage.

    Dispatches to the pure-C99 OpenMP kernel ``qm_contrast_arm_leverage_c``
    (``native/libquickmaffs_robust_eb.so``, one-sided Jacobi SVD) when a valid 2-D
    contrast matrix is supplied and the library is available; all pre-checks and
    the ``contrast=None`` path are identical to the pure-NumPy reference
    (``_contrast_effective_arm_leverage_py``), which remains the fallback.
    """
    if contrast is None:
        return _max_design_leverage(X)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        return 0.0
    C_arr = np.asarray(contrast, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    if C_arr.shape[0] == 0 or C_arr.shape[1] != X_arr.shape[1]:
        return _max_design_leverage(X_arr)
    if C_arr.ndim == 2:
        try:
            native = _native_contrast_arm_leverage(X_arr, C_arr)
        except Exception:
            native = None
        if native is not None:
            return _snap_dyadic(native) if snap else native
    raw = _contrast_effective_arm_leverage_py(X_arr, C_arr)
    return _snap_dyadic(raw) if snap else raw


def _small_n_sample_weight_guard(
    use_sample_weights: bool,
    X: np.ndarray,
    clusters: np.ndarray | None,
    contrast: np.ndarray | None = None,
) -> bool:
    """Disable sample-level quality downweighting when unclustered contrast arm support <= 6.

    Prevents sample quality weights from deleting a single biological replicate in tiny
    arms (n_arm_eff <= 6, contrast leverage h_c >= 1/6) across all genes, while leaving
    large-N cohorts with continuous covariates or small off-target batches untouched.
    Strictly GL(P)-, S_N-, and contrast-scale-invariant.
    """
    if not use_sample_weights or clusters is not None:
        return bool(use_sample_weights)
    h_c = _contrast_effective_arm_leverage(X, contrast, snap=True)
    if h_c > (1.0 / 6.25):
        return False
    return True


def _effective_c_huber_for_robust_eb(
    c_huber: float,
    X: np.ndarray,
    clusters: np.ndarray | None,
    contrast: np.ndarray | None = None,
) -> float:
    """Smooth GL(P)/S_N-invariant contrast-leverage-adjusted Huber cutoff c / (1 - min(h_c, 0.5)).

    Relieves finite-sample 1-of-n minority clipping on small tested arms (e.g. n=3 -> 2.70,
    n=4 -> 2.40, n=6 -> 2.16) while converging smoothly to exact c_huber as n_arm -> inf
    without being distorted by nuisance covariates or small off-target batches.
    """
    if clusters is not None or not math.isfinite(float(c_huber)):
        return float(c_huber)
    h_c = _contrast_effective_arm_leverage(X, contrast)
    return float(c_huber) / (1.0 - min(h_c, 0.5))


def _compute_full_design_log_var_ratio(
    Y: np.ndarray,
    X: np.ndarray,
    off: np.ndarray,
    mean_mu: np.ndarray,
    eb_apply: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    """Strictly GL(P)- and S_N-invariant full-design unclipped log-count residual variance ratio.

    Returns ``(r_log, df_resid)`` where ``r_log = s2_log / s2_prior`` across abundance
    strata on ``df_resid = N - rank(X)``. Used by ``eb_mode="robust_two_sided"`` to detect
    bimodal/high-variance genes across all arms even when 2-arm Huber residuals are clipped.
    """
    G, N = Y.shape
    if G == 0 or N == 0 or int(np.sum(eb_apply)) < 3:
        return None, 0
    col_s = np.max(np.abs(X), axis=0)
    nz = col_s > 0.0
    if not np.any(nz):
        rank = 0
        Q = np.zeros((N, 0), dtype=np.float64)
    else:
        X_eq = X[:, nz] / col_s[nz][None, :]
        U, s, _ = np.linalg.svd(X_eq, full_matrices=False)
        tol = float(s.max(initial=0.0)) * np.finfo(np.float64).eps * max(X_eq.shape)
        rank = int(np.count_nonzero(s > tol))
        Q = U[:, :rank]
    df_resid = N - rank
    if df_resid < 2:
        return None, 0
    O = off[None, :] if off.ndim == 1 else off
    log_y = np.log(np.maximum(np.where(np.isfinite(Y), Y, 0.0), 0.0) + 0.5) - np.where(np.isfinite(O), O, 0.0)
    res = log_y - (log_y @ Q) @ Q.T if rank > 0 else log_y
    s2_log = np.sum(res * res, axis=1) / float(df_resid)
    s2_prior = np.ones(G, dtype=np.float64)
    n_app = int(np.sum(eb_apply))
    abundance = np.log1p(np.maximum(mean_mu[eb_apply], 0.0))
    bins = min(10, max(1, n_app // 50))
    edges = np.quantile(abundance, np.arange(1, bins) / bins)
    strata = np.searchsorted(edges, np.log1p(np.maximum(mean_mu, 0.0)))
    for j in range(bins):
        rows = eb_apply & (strata == j)
        if np.any(rows):
            s2_prior[rows] = max(float(np.median(s2_log[rows])), 1e-12)
    return s2_log / np.maximum(s2_prior, 1e-12), df_resid


def _robust_eb_parameters(ratio, df):
    """Dispatch fitted priors while keeping phipson_smyth_eb_parameters as the reference."""
    fit = fit_f_dist_robustly(ratio, df)
    return fit["d0"], fit["s02"], fit["d0_eff"], fit["prob_outlier"]


def _robust_two_sided_eb_posterior(
    var_sand: np.ndarray,
    model_prior: np.ndarray,
    df_eff: np.ndarray,
    eb_apply: np.ndarray,
    mean_mu: np.ndarray,
    *,
    Y: np.ndarray | None = None,
    X: np.ndarray | None = None,
    off: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    d0_cap: float = 50.0,
    precomputed_log_eb: tuple[np.ndarray, float] | None = None,
    log_cache: dict | None = None,
    replay: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Compute Phipson–Smyth robust two-sided EB posterior ``(var_post, df_post, d0, s02, df_prior)``.

    Combines Phipson–Smyth winsorized ``(d0_c, s02_c, df_pr_c)`` on the contrast variance ratio
    ``ratio_sm = var_sand / model_prior`` with full-design unclipped log-residual variance
    outlier shrinkage ``df_pr_l`` (when ``clusters is None`` and ``df_resid >= 2``) via
    ``df_prior[g] = min(df_pr_c[g], df_pr_l[g])``. Outlier/bimodal high-variance genes receive
    sharply reduced gene-specific ``df_prior[g]`` (and ``0`` for extreme upper outliers),
    preventing downward variance shrinkage while giving well-behaved genes full two-sided EB.
    """
    var_sand = np.asarray(var_sand, dtype=np.float64)
    model_prior = np.asarray(model_prior, dtype=np.float64)
    df_eff = np.asarray(df_eff, dtype=np.float64)
    eb_apply = np.asarray(eb_apply, dtype=bool)
    mean_mu = np.asarray(mean_mu, dtype=np.float64)
    G = var_sand.shape[0]
    ratio_sm = var_sand / np.maximum(model_prior, 1e-18)
    if clusters is not None:
        ratio_sm = np.clip(ratio_sm, 1e-4, 1e4)
    n_apply = int(np.sum(eb_apply))
    eb_fit = eb_apply.copy()
    if n_apply > 20:
        eb_fit &= (ratio_sm > 1e-3) & (ratio_sm < 1e3)
        if int(np.sum(eb_fit)) < 2:
            eb_fit = eb_apply.copy()

    d0_c, s02_c, df2s_c, _ = _robust_eb_parameters(ratio_sm[eb_fit], df_eff[eb_fit])
    d0_c_cap = min(d0_c, d0_cap) if math.isfinite(d0_c) else d0_cap
    df_pr_c = np.full(G, d0_c_cap, dtype=np.float64)
    df_pr_c[eb_fit] = np.minimum(df2s_c, d0_cap)
    df_pr_c[eb_apply & (~eb_fit) & (ratio_sm >= 1e3)] = 0.0

    prior_ratio = np.full(G, s02_c, dtype=np.float64)
    if clusters is not None:
        n_bins = min(10, max(1, int(np.sum(eb_fit)) // 50))
        edges = np.quantile(mean_mu[eb_fit], np.arange(1, n_bins) / n_bins)
        strata = np.searchsorted(edges, mean_mu)
        for j in range(n_bins):
            train = eb_fit & (strata == j)
            if int(np.sum(train)) >= 3:
                prior_ratio[strata == j] = _robust_eb_parameters(ratio_sm[train], df_eff[train])[1]
            elif int(np.sum(train)) == 2:
                prior_ratio[strata == j] = smyth_eb_parameters(ratio_sm[train], df_eff[train])[1]

    if replay is not None:
        replay.update(apply=eb_apply, fit=eb_fit, ratio=ratio_sm, df=df_eff,
                      var=var_sand, model=model_prior, strata=None if clusters is None else strata)
    if clusters is None:
        mask_key = eb_apply.tobytes()
        if log_cache is not None and mask_key in log_cache:
            df_pr_l, log_inputs = log_cache[mask_key]
            if df_pr_l is None:
                df_pr_l = df_pr_c
            elif replay is not None:
                replay["log_inputs"] = log_inputs
        elif precomputed_log_eb is not None:
            df_pr_l, _ = precomputed_log_eb
        elif Y is not None and X is not None and off is not None:
            r_log, df_resid = _compute_full_design_log_var_ratio(Y, X, off, mean_mu, eb_apply)
            if r_log is not None:
                log_fit = eb_apply & np.isfinite(r_log) & (r_log > 1e-4) & (r_log < 1e4)
                if int(np.sum(log_fit)) >= 3:
                    d0_l, _, df2s_l, _ = _robust_eb_parameters(
                        r_log[log_fit], np.full(int(np.sum(log_fit)), float(df_resid), dtype=np.float64)
                    )
                    d0_l_cap = min(d0_l, d0_cap) if math.isfinite(d0_l) else d0_cap
                    df_pr_l = np.full(G, d0_l_cap, dtype=np.float64)
                    df_pr_l[log_fit] = np.minimum(df2s_l, d0_cap)
                    df_pr_l[eb_apply & (~log_fit) & (r_log >= 1e4)] = 0.0
                else:
                    df_pr_l = df_pr_c
            else:
                df_pr_l = df_pr_c
            if log_cache is not None:
                log_inputs = None if df_pr_l is df_pr_c else (r_log, df_resid, log_fit)
                log_cache[mask_key] = (None if log_inputs is None else df_pr_l, log_inputs)
                if replay is not None and log_inputs is not None:
                    replay["log_inputs"] = log_inputs
        else:
            df_pr_l = df_pr_c
        df_prior = np.minimum(df_pr_c, df_pr_l)
    else:
        df_prior = df_pr_c

    var_post = var_sand.copy()
    df_post = df_eff.copy()
    post = (df_eff * var_sand + df_prior * prior_ratio * model_prior) / np.maximum(df_eff + df_prior, 1e-12)
    var_post[eb_apply] = post[eb_apply]
    df_post[eb_apply] = df_eff[eb_apply] + df_prior[eb_apply]
    return var_post, df_post, float(d0_c_cap), float(s02_c), df_prior


def _equilibrate_design_for_work(X_arr: np.ndarray, C_arr: np.ndarray):
    """Exact basis transformation & per-row estimability matching _fit_python_nb (GL(P)-invariant)."""
    N, F = X_arr.shape
    X_w, _, implicit = explicit_intercept(X_arr, np.zeros(F))
    C_2d = C_arr.reshape(1, -1).copy() if C_arr.ndim == 1 else C_arr.copy()
    if implicit is not None:
        C_rows = []
        for r in range(C_2d.shape[0]):
            _, cr, _ = explicit_intercept(X_arr, C_2d[r].copy())
            C_rows.append(cr)
        C_2d = np.vstack(C_rows)
    lo, hi = X_w.min(axis=0), X_w.max(axis=0)
    const = np.flatnonzero((lo == hi) & (lo != 0.0))
    if const.size:
        intercept = const[0]
        # Opposite-sign extremes may have no representable range. Equilibrate
        # those columns about zero instead of forming an infinite shear.
        with np.errstate(over="ignore"):
            shift = np.where((hi > lo) & np.isfinite(hi - lo), lo, 0.)
            ratio = shift / X_w[0, intercept]
            ratio[~np.isfinite(ratio)] = 0.
            shift[ratio == 0.] = 0.
            X_w = X_w - shift
            C_2d = C_2d - C_2d[:, intercept : intercept + 1] * ratio[None, :]
    col_scale = np.max(np.abs(X_w), axis=0)
    col_scale[col_scale == 0.0] = 1.0
    X_w = X_w / col_scale
    C_2d = C_2d / col_scale[None, :]
    Q, transform = predictor_basis(X_w)
    _, sv, vt = np.linalg.svd(X_w, full_matrices=N < F)
    rank_x = int(np.count_nonzero(sv > sv.max(initial=0.0) * np.finfo(float).eps * max(N, F)))
    row_est = np.all(np.isfinite(C_2d), axis=1)
    if rank_x < F:
        null_v = vt[rank_x:].T
        for r in range(C_2d.shape[0]):
            if not row_est[r]:
                continue
            peak = float(np.max(np.abs(C_2d[r])))
            row = C_2d[r] / peak if peak else C_2d[r]
            if peak == 0.0 or np.linalg.norm(row @ null_v) > 1e-8 * np.linalg.norm(row):
                row_est[r] = False
    C_q = np.stack([row @ transform for row in np.where(np.isfinite(C_2d), C_2d, 0.0)])
    return Q, C_q, rank_x, row_est, vt[0]


def _snap_dyadic(value: float) -> float:
    """Round once after either raw leverage backend, before any tier decisions."""
    return float(np.ldexp(np.rint(np.ldexp(value, 30)), -30))


def _tier_icc_resolver(Y, X, O, Q, clusters, c_huber, fast_moments, backend):
    """Reuse the between-donor pilot. Saturated donor means need direction-specific ICC."""
    if clusters is None:
        return lambda c, cq: (None, (0.0, None))
    _, inv, sizes = np.unique(clusters, return_inverse=True, return_counts=True)
    if sizes.max() <= 1.5 * sizes.min():
        return lambda c, cq: (None, (0.0, None))
    from .native_backend import native_available

    native = backend != "python" and native_available()
    hm = _fit_moments(c_huber, native if fast_moments is None else fast_moments, use_native=native)
    order = np.argsort(inv, kind="stable")
    means = np.add.reduceat(Q[order], np.r_[0, sizes.cumsum()[:-1]], axis=0) / sizes[:, None]
    saturated = len(sizes) <= np.linalg.matrix_rank(means)
    within = Q - means[inv]
    total_gram, within_gram = Q.T @ Q, within.T @ within
    between = None

    def resolve(c, cq):
        nonlocal between
        if not saturated:
            if _within_cluster_contrast_info_ratio_from_grams(total_gram, within_gram, cq) > 0.05:
                return True, (0.0, None)
            if between is None:
                between = _estimate_working_exchangeable_weights(
                    Y, X, O, c, inv, len(sizes), sizes, c_huber, hm
                )
            return False, between
        rho, weights = _estimate_working_exchangeable_weights(
            Y, X, O, c, inv, len(sizes), sizes, c_huber, hm
        )
        rho = _snap_dyadic(rho)
        if weights is not None:
            weights = 1.0 / (1.0 + (sizes[inv] - 1.0) * rho)
            weights /= weights.mean()
        return rho, (rho, weights)

    return resolve


def _neutral_fit(G, N, F):
    return dict(
        beta=np.zeros((G, F)), phi_group=np.full((G, 1), 0.1), sample_weights=np.ones(N),
        lfc_log2=np.zeros(G), se_log2=np.full(G, 1e6), se_model_log2=np.full(G, 1e6),
        t_stat=np.zeros(G), df_eff=np.ones(G), p_raw=np.ones(G), testable=np.zeros(G, bool),
        is_separated=np.zeros(G, bool), converged=np.ones(G, bool),
        firth_converged=np.ones(G, bool), n_iter=np.zeros(G, np.int64),
    )


def _expand_tier_rows(fit, keep, invalid):
    """Restore masked rows without changing the arithmetic on the fitted panel."""
    for key, fill in (
        ("beta", 0.), ("lfc_log2", 0.), ("se_log2", 1e6), ("se_model_log2", 1e6),
        ("t_stat", 0.), ("df_eff", 1.), ("p_raw", 1.), ("phi_group", .1),
        ("phi_raw_group", .1), ("converged", True), ("firth_converged", True),
        ("testable", False), ("is_separated", False), ("n_iter", 0),
    ):
        if fit.get(key) is None:
            continue
        a = fit[key]
        full = np.full((invalid.size,) + a.shape[1:], fill, dtype=a.dtype)
        full[keep] = a
        if a.dtype.kind == "f":
            full[invalid] = np.nan
        elif key in ("converged", "firth_converged"):
            full[invalid] = False
        fit[key] = full
    for key in ("mu", "phi_mat"):
        if fit.get(key) is not None:
            a = fit[key]
            full = np.full((invalid.size, a.shape[1]), np.nan)
            full[keep] = a
            fit[key] = full
    if fit.get("matrix_eb_info") is not None:
        info = fit["matrix_eb_info"]
        for key, fill in (("nu0_gene", 0.), ("omega0", 1.)):
            if info.get(key) is not None:
                a = np.asarray(info[key])
                full = np.full((invalid.size,) + a.shape[1:], fill)
                full[keep] = a
                info[key] = full
    if "_eb_replay" in fit:
        fit["_eb_replay"]["rows"] = keep


_CONTRAST_FIELDS = ("lfc_log2", "se_log2", "t_stat", "df_eff", "p_raw", "testable")


def run_robust_eb_multicontrast(
    counts: np.ndarray,
    X: np.ndarray,
    contrasts: np.ndarray,
    log_offset: np.ndarray,
    *,
    groups: np.ndarray | str | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    eb_small_n_threshold: float = 30.0,
    allow_underdispersion: bool = False,
    max_iter: int = 50,
    tol: float = 1e-6,
    fast_moments: bool = True,
    n_threads: int = 0,
    backend: str = "auto",
    eb_mode: str = "robust_two_sided",
) -> dict[str, Any]:
    """Partition estimable contrasts by their actual fitting parameters, then evaluate singly."""
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    if eb_mode not in ("robust_two_sided", "upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(f"Unknown eb_mode {eb_mode!r}.")
    if backend not in ("native", "python", "cpp", "auto"):
        raise ValueError(f"Unknown backend {backend!r}.")
    Y = np.asarray(counts, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    C_orig = np.asarray(contrasts, dtype=np.float64)
    if C_orig.ndim == 1:
        C_orig = C_orig.reshape(1, -1)
    G, N = Y.shape
    F = X_in.shape[1]
    Q_cnt = C_orig.shape[0]
    if not Q_cnt or C_orig.shape != (Q_cnt, F) or X_in.shape[0] != N or not F:
        raise ValueError("The design and contrasts must match counts.")
    if groups is not None:
        explicit, _, _ = _resolve_groups_arg(groups, X_in, C_orig, c_huber)
        if explicit is not None and explicit.shape != (N,):
            raise ValueError(f"groups must have shape ({N},).")
    off = np.asarray(log_offset, dtype=np.float64)
    if off.shape not in ((N,), (G, N)):
        raise ValueError("Offsets must match counts or have one value per sample.")
    O = np.broadcast_to(off, (G, N))
    if clusters is not None:
        clusters = _validate_unit_ids(clusters, "clusters")
        if np.shape(clusters) != (N,):
            raise ValueError(f"clusters must have shape ({N},).")
        if len(np.unique(clusters)) < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")

    # 1. Exact nilpotent origin detachment (matches fit_huber_nb_glm & run_multicontrast_cr2)
    origin_det = _detach_large_origin(X_in)
    if origin_det is not None:
        X_sh, s_orig, u_orig = origin_det
        with np.errstate(over="ignore", invalid="ignore"):
            C_sh = np.stack([_shift_contrast_for_origin(c, s_orig, u_orig) for c in C_orig])
        # An unrepresentable shifted row cannot veto detachment for other rows.
        C_sh[~np.all(np.isfinite(C_sh), axis=1)] = 0.
        if np.all(np.isfinite(X_sh)):
            mc_sh = run_robust_eb_multicontrast(
                counts=Y, X=X_sh, contrasts=C_sh, log_offset=off,
                groups=groups, clusters=clusters, c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                eb_small_n_threshold=eb_small_n_threshold,
                allow_underdispersion=allow_underdispersion,
                max_iter=max_iter, tol=tol, fast_moments=fast_moments,
                eb_mode=eb_mode, n_threads=n_threads, backend=backend,
            )
            for fd in [mc_sh["fit"], *mc_sh["fits"]]:
                b_sh = np.asarray(fd["beta"], dtype=np.float64).copy()
                fd["_origin_shift"] = (s_orig, u_orig, b_sh)
                fd["beta"] = _restore_origin_shifted_beta(b_sh, s_orig, u_orig, X_sh)
            return mc_sh

    # 2. Exact whole-panel copy reduction BEFORE auto-group inference (matches fit_huber_nb_glm)
    if clusters is not None and G > 0:
        cl_u_mc, _ = np.unique(clusters, return_inverse=True)
        if 2 <= len(cl_u_mc) < N:
            from ._nb_copies import _classes, _selection

            g_exp = None if (groups is None or isinstance(groups, str)) else _validate_unit_ids(groups, "groups")
            fields_mc = [clusters, X_in] if g_exp is None else [clusters, X_in, g_exp]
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
                    g_rec: Any = "pooled" if isinstance(groups, str) else (None if g_exp is None else np.asarray(g_exp)[keep_u])
                    mc_u = run_robust_eb_multicontrast(
                        counts=Y_u, X=X_in[keep_u], contrasts=C_orig, log_offset=O_u,
                        groups=g_rec, clusters=np.asarray(clusters)[keep_u], c_huber=c_huber,
                        use_sample_weights=use_sample_weights,
                        eb_small_n_threshold=eb_small_n_threshold,
                        allow_underdispersion=allow_underdispersion,
                        max_iter=max_iter, tol=tol, fast_moments=fast_moments,
                        eb_mode=eb_mode, n_threads=n_threads, backend=backend,
                    )
                    for fd in [mc_u["fit"], *mc_u["fits"]]:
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
                        fd["_copy_keep"] = np.asarray(keep_u, dtype=np.int64).copy()
                        fd["_copy_expand"] = np.asarray(expand_u, dtype=np.int64).copy()
                    return mc_u

    # Normalize singleton clusters to unclustered HC2 (matching _fit_python_nb & fit_huber_nb_glm)
    cl_eff = clusters
    if cl_eff is not None and len(np.unique(cl_eff)) == N:
        cl_eff = None

    invalid = ~np.all(np.isfinite(Y) & (Y >= 0.) & np.isfinite(O), axis=1)
    finite_zero = ~invalid & np.all(Y == 0., axis=1)
    keep = np.flatnonzero(~(invalid | finite_zero))
    if keep.size != G:
        Y = np.ascontiguousarray(Y[keep])
        off = off if off.ndim == 1 else np.ascontiguousarray(off[keep])
        O = np.broadcast_to(off, Y.shape)

    X_work, C_raw, rank_x, estimable, c_canon = _equilibrate_design_for_work(X_in, C_orig)
    scales = np.max(np.abs(C_raw), axis=1)
    valid = estimable & np.isfinite(scales) & (scales > 0.)
    resolve_icc = _tier_icc_resolver(Y, X_in, O, X_work, cl_eff, c_huber, fast_moments, backend)
    tiers = {}
    tier_ids = np.full(Q_cnt, -1, dtype=np.int64)
    fits = [None] * Q_cnt
    for r in np.flatnonzero(valid):
        c = C_orig[r:r+1]
        h = _contrast_effective_arm_leverage(X_in, c, snap=True)
        sw = bool(use_sample_weights) and not (cl_eff is None and h > 1.0 / 6.25)
        cutoff = float(c_huber)
        if eb_mode == "robust_two_sided" and cl_eff is None and math.isfinite(cutoff):
            cutoff /= 1.0 - min(h, 0.5)
        grp, _, _ = _resolve_groups_arg(groups, X_in, c, c_huber)
        if grp is not None:
            grp = np.unique(grp, return_inverse=True)[1].astype(np.int64)
        icc_key, pilot = resolve_icc(c, C_raw[r:r+1])
        key = (sw, np.float64(cutoff).tobytes(), None if grp is None else grp.tobytes(), icc_key)
        if key not in tiers:
            tiers[key] = (len(tiers), [], cutoff, grp, pilot)
        tier_id, indices, *_ = tiers[key]
        indices.append(r)
        tier_ids[r] = tier_id

    for (sw, *_), (_, indices, cutoff, grp, pilot) in tiers.items():
        options = dict(groups="pooled" if grp is None else grp, clusters=cl_eff,
                       c_huber=cutoff, use_sample_weights=sw, max_iter=max_iter, tol=tol,
                       allow_underdispersion=allow_underdispersion, n_threads=n_threads,
                       fast_moments=fast_moments, backend=backend)
        shared = fit_huber_nb_glm(
            Y, X_in, off, c_canon, **options, eb_small_n_threshold=0., eb_mode="upward_safe",
            _tier_pilot=pilot, _origin_detached=True,
        )
        shared["c_huber_effective"] = cutoff
        shared["use_sample_weights_effective"] = sw
        layouts = _tier_copy_layouts(Y, X_in, O, grp, cl_eff, shared)
        log_cache = {}
        sep_cache = {}
        evaluated = {}
        for r in indices:
            row_key = C_orig[r].tobytes()
            if row_key not in evaluated:
                args = (Y, X_in, off, C_orig[r], X_work, C_raw[r] / scales[r], scales[r],
                        rank_x, shared, grp, cl_eff, cutoff, eb_small_n_threshold,
                        allow_underdispersion, fast_moments, n_threads, backend)
                if layouts:
                    stats = _evaluate_copy_layouts(layouts, *args, eb_mode)
                else:
                    stats = _evaluate_tier_contrast(*args, log_cache, sep_cache, eb_mode)
                if groups is None and grp is None and np.isfinite(c_huber) and len(Y):
                    mu = np.exp(np.clip(O + shared["beta"] @ X_in.T, -20., 40.))
                    _warn_continuous_heteroskedasticity(
                        Y, mu, np.broadcast_to(shared["phi_group"], Y.shape), X_in,
                        C_orig[r:r+1], stats["testable"], shared["converged"], c_huber,
                    )
                if keep.size != G:
                    _expand_tier_rows(stats, keep, invalid)
                evaluated[row_key] = stats
        if keep.size != G:
            _expand_tier_rows(shared, keep, invalid)
        for r in indices:
            fits[r] = {**shared, **evaluated[C_orig[r].tobytes()]}

    for r in np.flatnonzero(~valid):
        neutral = _neutral_fit(len(keep), N, F)
        if keep.size != G:
            _expand_tier_rows(neutral, keep, invalid)
        fits[r] = neutral
    first = int(np.argmax(valid))
    shared_fit = dict(fits[first], tier_count=len(tiers), contrast_tier_ids=tier_ids)
    return {
        "fit": shared_fit, "fits": fits,
        **{"contrast_" + k: np.column_stack([f[k] for f in fits]) for k in _CONTRAST_FIELDS},
    }


def _moderate_sandwich(
    Y, X, O, contrast, mu, phi_group, grp_inv, sw_hw, clusters, P, eb_apply,
    var_sand, model_var_raw, df_eff, mean_mu, poisson_var, eb_mode, eb_small_n_threshold,
    allow_underdispersion, *, pool=None, z_scores=None, max_cl_lev=None, log_cache=None, replay=None,
):
    """Moderate one contrast in its own replication stratum, then apply the count floor."""
    G, N = Y.shape
    F = X.shape[1]
    diag_idx = np.arange(F)
    design_load = np.linalg.pinv(X).T @ contrast
    load_energy = float(design_load @ design_load)
    # Kish support on each side is the actual arm size in a two-arm design.
    support = [a.sum()**2 / (a @ a) for a in (np.maximum(design_load, 0),
               np.maximum(-design_load, 0)) if a @ a > load_energy * 1e-12]
    small_arm = min(support, default=float(N))
    asymmetric = small_arm <= 3.000001 and max(support, default=0) > small_arm * (1.5 + 1e-9)

    n_apply = int(np.sum(eb_apply))
    med_df = float(np.median(df_eff[eb_apply])) if n_apply else 1.0
    model_prior = model_var_raw.copy()
    if clusters is None and n_apply > 1 and med_df < eb_small_n_threshold:
        abundance = np.log1p(mean_mu[eb_apply])
        bins = min(10, max(1, n_apply // 50))
        edges = np.quantile(abundance, np.arange(1, bins) / bins)
        strata = np.searchsorted(edges, np.log1p(mean_mu))
        for j in range(bins):
            rows = eb_apply & (strata == j)
            if not rows.any():
                continue
            trend = np.median(phi_group[rows], axis=0)
            w = sw_hw * mu[rows] / (1 + trend[grp_inv] * mu[rows])
            gram = np.einsum("gn,ni,nj->gij", w, X, X)
            gram[:, diag_idx, diag_idx] += 1e-8
            model_prior[rows] = np.linalg.solve(gram, np.broadcast_to(contrast, (rows.sum(), F))[..., None])[..., 0] @ contrast
    ratio_sm = var_sand / np.maximum(model_prior, 1e-18)
    if clusters is not None:
        ratio_sm = np.clip(ratio_sm, 1e-4, 1e4)
    if pool is not None:
        ratio_sm, model_prior = pool(ratio_sm, model_prior)
    eb_fit = eb_apply.copy()
    if n_apply > 20:
        eb_fit &= (ratio_sm > 1e-3) & (ratio_sm < 1e3)
        if int(np.sum(eb_fit)) < 2:
            eb_fit = eb_apply.copy()

    var_final = var_sand.copy()
    df_post = df_eff.copy()
    eb_ran = False
    eb_d0 = 0.0
    K_grp = phi_group.shape[1]
    typical_phi_k = np.zeros(K_grp, dtype=np.float64)
    two_sided_eb = (eb_mode == "two_sided")
    robust_two_sided_eb = (eb_mode == "robust_two_sided")
    matrix_eb_active = (eb_mode == "matrix_eb")
    matrix_eb_info: dict[str, object] | None = None

    # Smooth energy-weighted effective arm size per dispersion group (zero cutoff discontinuity)
    dl_pos = np.maximum(design_load, 0.0)
    dl_neg = np.maximum(-design_load, 0.0)
    total_pos_e = float(dl_pos @ dl_pos)
    total_neg_e = float(dl_neg @ dl_neg)
    side_thresh = 1e-12 * load_energy
    arm_eff = np.full(K_grp, np.inf, dtype=np.float64)
    for k_idx in range(K_grp):
        km = (grp_inv == k_idx)
        if not np.any(km):
            continue
        dp = dl_pos[km]
        dn = dl_neg[km]
        ep = float(dp @ dp)
        en = float(dn @ dn)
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

    gene_shape = np.full(G, np.inf, dtype=np.float64)
    for k_idx in range(K_grp):
        if np.isfinite(arm_eff[k_idx]):
            gene_shape = np.minimum(gene_shape, arm_eff[k_idx] / np.maximum(phi_group[:, k_idx], 1e-4))
    gene_shape = np.where(np.isfinite(gene_shape), gene_shape, small_arm / 0.1)
    typ_shape = small_arm / 0.1

    if med_df < eb_small_n_threshold and int(np.sum(eb_fit)) > 1:
        eb_ran = True
        typ_shape = np.inf
        for k_idx in range(K_grp):
            typical_phi_k[k_idx] = float(np.median(phi_group[eb_fit, k_idx]))
            if np.isfinite(arm_eff[k_idx]):
                typ_shape = min(typ_shape, arm_eff[k_idx] / max(typical_phi_k[k_idx], 1e-4))
        if not np.isfinite(typ_shape):
            typ_shape = small_arm / 0.1

        if matrix_eb_active:
            from .multicontrast import matrix_eb_cr2

            meb = matrix_eb_cr2(
                var_sand,
                model_var_raw,
                df_eff,
                mean_abundance=mean_mu,
                cluster_scores=z_scores,
                eb_mask=eb_apply,
                n_clusters=P if clusters is not None else None,
                max_cluster_leverage=(max_cl_lev if clusters is not None else None),
            )
            var_final[eb_apply] = np.asarray(meb["V_post"], dtype=np.float64)[eb_apply]
            df_post[eb_apply] = np.asarray(meb["eta_post"], dtype=np.float64)[eb_apply]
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
        elif robust_two_sided_eb:
            v_post_r, df_post_r, eb_d0, _, _ = _robust_two_sided_eb_posterior(
                var_sand,
                model_prior,
                df_eff,
                eb_apply,
                mean_mu,
                Y=Y,
                X=X,
                off=O,
                clusters=clusters, log_cache=log_cache, replay=replay,
            )
            var_final[eb_apply] = v_post_r[eb_apply]
            df_post[eb_apply] = df_post_r[eb_apply]
        else:
            eb_d0, eb_prior_ratio, _ = smyth_eb_parameters(ratio_sm[eb_fit], df_eff[eb_fit], 0.01, 100.0)
            prior_ratio = np.full(G, eb_prior_ratio)
            if clusters is not None:
                # Between-donor variation scales differently with abundance from
                # within-cell model variance. Fit the ratio in abundance strata.
                n_bins = min(10, max(1, int(eb_fit.sum()) // 50))
                edges = np.quantile(mean_mu[eb_fit], np.arange(1, n_bins) / n_bins)
                strata = np.searchsorted(edges, mean_mu)
                for j in range(n_bins):
                    train = eb_fit & (strata == j)
                    if train.sum() >= 2:
                        prior_ratio[strata == j] = smyth_eb_parameters(ratio_sm[train], df_eff[train])[1]

            if two_sided_eb:
                prior_df = min(eb_d0, 50.0)
                posterior = (df_eff * var_sand + prior_df * prior_ratio * model_prior) / (df_eff + prior_df)
                var_final[eb_apply] = posterior[eb_apply]
                df_post[eb_apply] = df_eff[eb_apply] + prior_df
            elif clusters is not None:
                prior_df = min(eb_d0, 50.0, typ_shape)
                weight = np.minimum(df_eff, prior_df)
                posterior = (df_eff * var_sand + weight * prior_ratio * model_prior) / (df_eff + weight)
                var_final[eb_apply] = np.maximum(var_sand[eb_apply], posterior[eb_apply])
            else:
                # Log-Gamma(k) excess kurtosis ~ 2/k matches Student-t df = 4 + 3*k;
                # retain Behrens-Fisher small-arm guard on asymmetric / severely heteroskedastic genes
                # without starving balanced/multi-arm designs or crushing df_post below measured df_eff.
                prior_df = min(eb_d0, 50.0, 4.0 + 3.0 * typ_shape)
                limited = (small_arm <= 3.000001) | (df_eff < small_arm - 1.0 - 1e-6)
                cap_gene = np.minimum(prior_df, 4.0 + 3.0 * gene_shape)
                weight = np.where(limited, np.minimum(1.0, cap_gene), cap_gene)
                posterior = (df_eff * var_sand + weight * prior_ratio * model_prior) / (df_eff + weight)
                var_final[eb_apply] = np.maximum(var_sand[eb_apply], posterior[eb_apply])
                effective = np.where(posterior >= var_sand, weight,
                                     np.minimum(weight, df_eff * posterior / np.maximum(var_sand, 1e-18)))
                shape_eff = np.minimum(gene_shape, typ_shape)
                df_post[eb_apply] += np.minimum(effective, 4.0 + 3.0 * shape_eff)[eb_apply]
                if asymmetric:
                    df_post[eb_apply] = np.minimum(df_post[eb_apply], np.maximum(df_eff[eb_apply], small_arm))
    var_final = np.maximum(var_final, (0.05 * poisson_var) if allow_underdispersion else poisson_var)

    if clusters is None:
        ref_20 = 20.0 * float(trigamma(20.0))
        use_kurtosis_bound = eb_ran or (n_apply > 1 and med_df >= 20.0)
        if not ((two_sided_eb or robust_two_sided_eb) and eb_ran):
            if use_kurtosis_bound:
                shape = np.maximum(np.minimum(gene_shape, typ_shape) if eb_ran else gene_shape, 0.25)
                small = shape < 20.
                if np.any(small):
                    k = shape[small]
                    var_final[small] *= np.maximum(1., k * trigamma(k) / ref_20)
                    df_post[small] = np.minimum(df_post[small], 4.0 + 3.0 * k)
            else:
                cv2 = np.zeros(G, dtype=np.float64)
                for k_idx in range(K_grp):
                    km = (grp_inv == k_idx)
                    if np.any(km) and np.isfinite(arm_eff[k_idx]) and arm_eff[k_idx] > 0.0:
                        mu_k = np.mean(mu[:, km], axis=1)
                        w_k = small_arm / arm_eff[k_idx]
                        cv2 = np.maximum(cv2, w_k * (1.0 / np.maximum(mu_k, 1e-4) + phi_group[:, k_idx]))
                shape = np.maximum(max(small_arm - 1.0, 1.0) / np.maximum(cv2, 1e-4), 0.25)
                small = shape < 20.
                if np.any(small):
                    k = shape[small]
                    var_final[small] *= np.maximum(1., k * trigamma(k) / ref_20)
                    df_post[small] = np.minimum(df_post[small], np.maximum(1., k))

    sep_info = eb_d0, eb_ran, typical_phi_k, arm_eff, small_arm, asymmetric
    return var_final, df_post, matrix_eb_info, sep_info


def _tier_copy_layouts(Y, X, O, groups, clusters, fit):
    """Freeze the retained samples for each gene using the tier's final weights."""
    if clusters is None or fit.get("cluster_weights") is not None or not len(Y):
        return None
    from ._nb_copies import _classes, _selection

    fields = [clusters, X] if groups is None else [clusters, X, groups]
    design = _classes(fields)
    if (np.gcd.reduce(np.bincount(design)) == 1 or
            not _has_per_gene_exact_copies(Y, O, design, clusters)):
        return None
    strata = _classes((design, fit["sample_weights"]))
    layouts = {}
    for g in range(len(Y)):
        idx, _ = _selection(_classes((strata, O[g], Y[g])))
        key = None if idx is None else idx.tobytes()
        if key not in layouts:
            layouts[key] = (np.arange(Y.shape[1]) if idx is None else idx, [], {}, {})
        layouts[key][1].append(g)
    if len(layouts) == 1 and None in layouts:
        return None
    return layouts.values()


def _evaluate_copy_layouts(layouts, Y, X, off, c, Q, cq, scale, rank, fit, groups, clusters,
                           cutoff, threshold, allow_underdispersion, fast, threads, backend, mode):
    """Pool the sandwich and model prior in gene order without re-running IRLS."""
    from ._nb_copies import _Captured, _PopulationFit

    history = []
    merged = {}
    n_units = len(np.unique(clusters))
    while True:
        collected = []
        for idx, rows, log_local, sep_local in layouts:
            pool = _PopulationFit(history, collected, rows)
            local = dict(fit, sample_weights=fit["sample_weights"][idx])
            units = clusters[idx] if len(idx) > n_units else None
            try:
                result = _evaluate_tier_contrast(
                    np.ascontiguousarray(Y[:, idx]), X[idx], off[..., idx], c, Q[idx], cq,
                    scale, rank, local, None if groups is None else groups[idx], units,
                    cutoff, threshold, allow_underdispersion, fast, threads, backend,
                    log_local, sep_local, mode, pool=pool,
                )
            except _Captured:
                continue
            for key in (*_CONTRAST_FIELDS, "se_model_log2"):
                if key not in merged:
                    merged[key] = np.empty_like(result[key])
                merged[key][rows] = result[key][rows]
            if "_eb_replay" in result:
                replay = merged.setdefault("_eb_replay", {"layouts": {}})
                replay["layouts"].update(dict.fromkeys(rows, result["_eb_replay"]))
            if "matrix_eb_info" in result:
                merged["matrix_eb_info"] = result["matrix_eb_info"]
        if not collected:
            return merged
        history.append(collected)


def _evaluate_tier_contrast(
    Y, X_in, off, c, X_work, cr_w, cs_r, rank_x, shared_fit, groups_eff, cl_eff,
    c_huber_eff, eb_small_n_threshold, allow_underdispersion, fast_moments,
    n_threads, backend, log_cache, sep_cache, eb_mode, *, pool=None,
):
    """One row per native or Python call fixes the reduction order for any contrast set."""
    G, N = Y.shape
    F = X_in.shape[1]
    O = np.broadcast_to(off, Y.shape)
    beta_orig = np.asarray(shared_fit["beta"], dtype=np.float64)
    phi_group = np.asarray(shared_fit["phi_group"], dtype=np.float64)
    phi_raw_group = shared_fit.get("phi_raw_group")
    sample_w = np.asarray(shared_fit["sample_weights"], dtype=np.float64).reshape(-1)
    conv_g = np.asarray(shared_fit["converged"], dtype=bool)
    is_sep_g = np.asarray(shared_fit.get("is_separated", np.zeros(G, dtype=bool)), dtype=bool)
    cl_w = shared_fit.get("cluster_weights")
    cl_rho = float(shared_fit.get("cluster_rho", 0.0))

    Y_safe, O_safe = Y, O
    beta_safe = np.where(np.isfinite(beta_orig), beta_orig, 0.0)
    phi_safe = np.where(np.isfinite(phi_group), phi_group, 0.1)
    phi_raw_safe = (
        np.where(np.isfinite(phi_raw_group), phi_raw_group, 0.1)
        if phi_raw_group is not None
        else phi_safe
    )
    grp_inv = (
        np.zeros(N, dtype=np.int64)
        if groups_eff is None
        else np.unique(groups_eff, return_inverse=True)[1].astype(np.int64)
    )
    beta_work = ((beta_safe @ X_in.T) @ X_work) / float(N)

    h_w = _mallows_leverage_weights(X_work)
    hw_eff = h_w if cl_w is None else (h_w * np.asarray(cl_w, dtype=np.float64).reshape(-1))
    sw_hw = sample_w * hw_eff
    nnz_g = np.sum(Y_safe > 0.0, axis=1)
    if cl_eff is not None:
        _, cl_inv_mc = np.unique(cl_eff, return_inverse=True)
        P_mc = int(np.max(cl_inv_mc)) + 1
        ord_c = np.argsort(cl_inv_mc, kind="stable")
        st_c = np.r_[0, np.flatnonzero(np.diff(cl_inv_mc[ord_c])) + 1]
        nnz_g = np.logical_or.reduceat(Y_safe[:, ord_c] > 0.0, st_c, axis=1).sum(axis=1)
    else:
        cl_inv_mc = None
        P_mc = N
    valid_gene = nnz_g >= 2

    use_nat = False
    if backend in ("auto", "native", "cpp"):
        from .native_backend import eval_multicontrast_1d_native, native_multicontrast_1d_available

        if native_multicontrast_1d_available(backend):
            use_nat = True

    z_scores, max_cl_lev = None, None
    cached = pool is not None and pool.cached()
    if cached:
        vs_r, mv_r, df_r, pv_r, rep_r, mean_mu, within_range, *extra = pool()
        if extra:
            z_scores, max_cl_lev = extra
    elif use_nat and eb_mode != "matrix_eb":
        # Schur evaluates the raw basis directly. It needs the same contrast
        # normalisation as the dense path before the common back-transform.
        with np.errstate(over="ignore"):
            raw_unit = c[None, :] / cs_r
        schur = F > 16 and cl_eff is None and np.isfinite(raw_unit).all()
        ev = eval_multicontrast_1d_native(
            counts=Y_safe,
            X_work=X_work,
            log_offset=O_safe,
            beta_work=beta_work,
            phi_group=phi_safe,
            sw_hw=sw_hw,
            contrasts_work=cr_w[None, :],
            phi_raw_group=phi_raw_safe,
            obs_weights=cl_w,
            groups=groups_eff,
            clusters=cl_eff,
            gene_mask=valid_gene & (~is_sep_g),
            X_raw=X_in if schur else None,
            contrasts_raw=raw_unit if schur else None,
            rank_x=rank_x,
            c_huber=c_huber_eff,
            fast_moments=True if fast_moments is None else bool(fast_moments),
            n_threads=n_threads,
            backend=backend,
        )
        vs_r, mv_r, df_r, pv_r, rep_r = (
            ev[k][:, 0].copy() for k in ("var_sand", "model_var", "df_eff", "poisson_var", "cluster_replicated")
        )
        mean_mu, within_range = ev["mean_mu"], ev["within_range"]
    else:
        # Exact Python fallback using _sandwich_inputs per contrast
        hm = _fit_moments(c_huber_eff, bool(fast_moments), use_native=False)
        dm = _fit_moments(2.5, bool(fast_moments), use_native=False)
        mu_p = np.exp(np.clip(O_safe + beta_work @ X_work.T, -20.0, 40.0))
        poisson_info_p = np.einsum("gn,ni,nj->gij", mu_p, X_work, X_work)
        pinfo_inv_p = np.linalg.pinv(poisson_info_p, hermitian=True)
        units = np.arange(N) if cl_eff is None else cl_eff
        drep = _check_design_cluster_replicated(X_work, cr_w, units)
        if cl_inv_mc is not None and drep:
            drep = _check_cluster_design_leverage(X_work, cr_w, cl_inv_mc, P_mc, obs_w=cl_w)[0]
        stats, _, _, z_scores = _sandwich_inputs(
            Y_safe, X_work, O_safe, beta_work, cr_w, phi_safe, phi_raw_safe,
            grp_inv, cl_eff, cl_inv_mc, P_mc, sw_hw, valid_gene, drep,
            rank_x, c_huber_eff, hm, dm, obs_weights=cl_w, cluster_rho=cl_rho,
            return_scores=(eb_mode == "matrix_eb"),
        )
        vs_r, mv_r, df_r, mean_mu, rep_r, _, within_range, max_cl_lev = stats[:8]
        pv_r = np.einsum("i,gij,j->g", cr_w, pinfo_inv_p, cr_w)

    if pool is not None and not cached:
        extra = (z_scores, max_cl_lev) if z_scores is not None else ()
        pool(vs_r, mv_r, df_r, pv_r, rep_r, mean_mu, within_range, *extra)

    conv_eff = conv_g & within_range
    mu_full = np.exp(np.clip(O_safe + beta_work @ X_work.T, -20.0, 40.0))
    inv_ln2 = 1.0 / math.log(2.0)

    replay = {}
    # Handle NaN poisson_var fallback (extreme dynamic range) cleanly via exact pinv
    nan_pv = valid_gene & (~np.isfinite(pv_r))
    if np.any(nan_pv):
        mu_np = mu_full[nan_pv]
        pi_np = np.einsum("gn,ni,nj->gij", mu_np, X_work, X_work)
        pv_r[nan_pv] = np.einsum("i,gij,j->g", cr_w, np.linalg.pinv(pi_np, hermitian=True), cr_w)

    eb_apply_r = valid_gene & conv_eff & rep_r & (~is_sep_g) & np.isfinite(vs_r) & np.isfinite(df_r)
    vf_r, dfp_r, matrix_info, sep_info = _moderate_sandwich(
        Y, X_work, O, cr_w, mu_full, phi_safe, grp_inv, sw_hw, cl_eff, P_mc, eb_apply_r,
        vs_r, mv_r, df_r, mean_mu, np.where(np.isfinite(pv_r), pv_r, 0.), eb_mode,
        eb_small_n_threshold, allow_underdispersion, z_scores=z_scores, max_cl_lev=max_cl_lev,
        log_cache=log_cache, replay=replay, pool=pool,
    )

    # Strictly contrast-scale-invariant t_stat before multiplying by cs_r!
    lfc_u = (beta_work @ cr_w) * inv_ln2
    se_u = np.sqrt(np.maximum(vf_r, 1e-18)) * inv_ln2
    t_r = lfc_u / np.maximum(se_u, 1e-12)
    p_r = np.asarray(t_sf_two_sided(t_r, dfp_r), dtype=np.float64)
    lfc_r = lfc_u * cs_r
    se_r = se_u * cs_r

    result = dict(
        lfc_log2=np.where(eb_apply_r, lfc_r, 0.),
        se_log2=np.where(eb_apply_r, se_r, 1e6),
        se_model_log2=np.where(eb_apply_r, np.sqrt(np.maximum(mv_r, 1e-18)) * inv_ln2 * cs_r, 1e6),
        t_stat=np.where(eb_apply_r, t_r, 0.),
        df_eff=np.where(eb_apply_r, dfp_r, 1.),
        p_raw=np.where(eb_apply_r, p_r, 1.),
        testable=eb_apply_r.copy(),
    )
    if eb_mode == "matrix_eb":
        result["matrix_eb_info"] = matrix_info
    if replay:
        replay.update(floor=np.where(np.isfinite(pv_r), pv_r, 0.) * (0.05 if allow_underdispersion else 1.),
                      units=cs_r * inv_ln2)
        result["_eb_replay"] = replay
    sep = is_sep_g & valid_gene & np.asarray(shared_fit["firth_converged"], bool)
    if np.any(sep):
        moments = _fit_moments(c_huber_eff, use_nat if fast_moments is None else fast_moments,
                               use_native=use_nat)
        _evaluate_separated_genes(
            result, np.flatnonzero(sep), sep_cache, Y, X_work, O, beta_work, mu_full, phi_safe,
            grp_inv, cl_inv_mc, P_mc, sample_w*h_w, cr_w, cs_r, c_huber_eff, moments,
            valid_gene & conv_g & ~is_sep_g, sep_info, eb_mode == "robust_two_sided",
        )
    return result


def _evaluate_separated_genes(result, indices, cache, Y, X, O, beta, mu, phi, grp,
                              cl_inv, P, sw_hw, c, scale, cutoff, moments, nonsep,
                              sep_info, robust):
    """Share Firth geometry within a tier. Each distinct contrast needs its own null."""
    N, F = X.shape
    clustered = cl_inv is not None
    if not _check_design_cluster_replicated(X, c, cl_inv if clustered else np.arange(N)):
        return
    if not cache:
        mult = np.bincount(cl_inv)[cl_inv] if clustered else np.ones(N)
        unit = sw_hw / mult
        prior = np.median(phi[nonsep], axis=0) if np.any(nonsep) else np.full(phi.shape[1], .1)
        rho = 1.
        if clustered and np.any(nonsep):
            m = mu[nonsep]
            residual = (Y[nonsep] - m) / np.sqrt(m * (1 + phi[nonsep][:, grp] * m))
            rho = _donor_icc(X, np.clip(residual, -2.5, 2.5), cl_inv, np.bincount(cl_inv))
        cache.update(unit=unit, prior=prior, deff=mult / (1 + (mult - 1)*rho),
                     layout=_build_cluster_csr_layout(cl_inv, P, F) if clustered else None)
    unit = cache["unit"]
    d0, ran, typical, arm_eff, small_arm, asymmetric = sep_info
    if robust or not ran:
        d0 = 0.
        typical = np.zeros_like(typical)
    design_load = np.linalg.pinv(X).T @ c
    ln2 = math.log(2.)
    for g in indices:
        y, m, ph = Y[g], mu[g], phi[g, grp]
        if g not in cache:
            sd = np.sqrt(m * (1 + ph*m))
            residual = (y-m) / sd
            a, slope, q2 = moments(m, ph, cutoff)[:3]
            bread = unit * (m/sd)**2 * np.maximum(slope, 1e-8)
            meat = sw_hw * unit * (m/sd)**2 * np.maximum(q2-a*a, 1e-12)
            score = unit * (m/sd) * (np.clip(residual, -cutoff, cutoff) - a)
            weight = unit * np.minimum(1., cutoff / np.maximum(abs(residual), 1e-15))
            if clustered:
                geometry = _cr2_single_gene_firth_prepare(X, cache["layout"], bread, score)
            else:
                fisher = unit * m / (1 + ph*m)
                inv = np.linalg.pinv((X.T*fisher) @ X, rcond=1e-12, hermitian=True)
                hat = np.clip(fisher * np.sum((X @ inv)*X, axis=1), 0., 1.)
                geometry = ((X.T*bread) @ X + 1e-8*np.eye(F), max(float(sum(1.-hat)), 1.),
                            float(np.sum(np.minimum(residual**2, 2.5**2))))
            cache[g] = geometry, weight, meat, score
        geometry, weight, meat, score = cache[g]
        if clustered:
            rep, vcr, model, df = _cr2_single_gene_firth_from_cache(X, c, meat, geometry)
            if not rep:
                continue
            variance = max(model, vcr)
        else:
            gram, d, deviance = geometry
            model = max(float(meat @ (X @ np.linalg.solve(gram, c))**2), 1e-18)
            prior_df = min(d0, 50.) if small_arm > 3.000001 else 0.
            variance = model * max(1., (deviance+prior_df)/(d+prior_df))
            df = max(1., small_arm-1.) if asymmetric else d+prior_df
            shape = np.min(arm_eff / np.maximum(np.maximum(phi[g], typical), 1e-4))
            if shape < 20.:
                variance *= max(1., shape * float(trigamma(shape)) / (20.*float(trigamma(20.))))
                df = min(df, max(1., shape))
        mu0, converged = _separation_null(X, c, O[g], y, ph, beta[g], weight)
        if not converged:
            continue
        change = 2 * (y*np.log(m/mu0) - (y+1/ph)*np.log1p(ph*(m-mu0)/(1+ph*mu0)))
        dev = max(float(np.sum(weight * cache["deff"] * change)), 0.)
        if clustered:
            w0 = unit * mu0 / (1+ph*mu0) * np.maximum(moments(mu0, ph, cutoff)[1], 1e-8)
            rep, _, _, df = _cr2_single_gene_firth(
                X, c, cl_inv, P, w0, score, meat, cl_layout=cache["layout"], need_var=False
            )
            if not rep:
                continue
        else:
            effective = small_arm
            for side in (np.maximum(design_load, 0.), np.maximum(-design_load, 0.)):
                load = side * weight
                if side @ side > 1e-12 * (design_load @ design_load) and load @ load > 0.:
                    effective = min(effective, load.sum()**2 / (load @ load))
            shape = np.min(arm_eff / np.maximum(np.maximum(phi[g], cache["prior"]), 1e-4))
            df = min(df, max(1., effective / small_arm * shape))
        lfc = float(beta[g] @ c) / ln2
        t = np.sign(lfc) * np.sqrt(dev * model / variance)
        se = math.sqrt(variance) / ln2
        if abs(t) >= 1e-12:
            se = max(se, abs(lfc/t))
        result["lfc_log2"][g] = lfc * scale
        result["se_log2"][g] = se * scale
        result["se_model_log2"][g] = math.sqrt(model) * scale / ln2
        result["t_stat"][g] = t
        result["df_eff"][g] = df
        result["p_raw"][g] = float(t_sf_two_sided(float(t), float(df)))
        result["testable"][g] = True


def estimate_sample_quality_weights(
    y: np.ndarray,
    mu: np.ndarray,
    phi_mat: np.ndarray,
    c_w: float = 2.5,
    moments=_nb_huber_moments_ext_vec,
    cl_inv: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate sample-level quality weights w_i (mean 1) from dispersion-normalized Huberized residuals."""
    V = mu + phi_mat * mu * mu
    r = (y - mu) / np.sqrt(np.maximum(V, 1e-8))
    singleton_mask: np.ndarray | None = None
    if cl_inv is not None:
        # Remove cluster-level random effects before scoring cell-level noise so mega-donors
        # with large random effects cannot distort sample quality weights. Scale multi-cell
        # centered residuals by sqrt(m / (m - 1)) so unit-variance noise preserves variance 1
        # regardless of donor size; keep singleton donors neutral (weight 1 before normalization).
        P_cl = int(np.max(cl_inv)) + 1 if cl_inv.size else 0
        if 1 <= P_cl < y.shape[1]:
            order = np.argsort(cl_inv, kind="stable")
            starts = np.r_[0, np.flatnonzero(np.diff(cl_inv[order])) + 1]
            sizes = np.bincount(cl_inv, minlength=P_cl).astype(np.float64)
            cl_mean = np.add.reduceat(r[:, order], starts, axis=1) / np.maximum(sizes[None, :], 1.0)
            m_cell = sizes[cl_inv]
            multi = m_cell >= 2.0
            if np.any(multi):
                scale_m = np.where(multi, np.sqrt(m_cell / np.maximum(m_cell - 1.0, 1.0)), 1.0)
                r = np.where(multi[None, :], (r - cl_mean[:, cl_inv]) * scale_m[None, :], r)
            if np.any(~multi):
                singleton_mask = ~multi
    r_clip = np.clip(r, -c_w, c_w)
    expr_mask = np.mean(mu, axis=1) >= 5.0
    if np.sum(expr_mask) < 20:
        return np.ones(y.shape[1], dtype=np.float64)
    _dm_cols_qw = getattr(moments, "eval_cols", None)
    if _dm_cols_qw is not None:
        exp_q2 = _dm_cols_qw(mu[expr_mask], phi_mat[expr_mask], c_w, (2,))[0]
    else:
        exp_q2 = moments(mu[expr_mask], phi_mat[expr_mask], c_w)[2]
    norm_sq = (r_clip[expr_mask] ** 2) / np.maximum(exp_q2, 0.1)
    sample_var = np.mean(norm_sq, axis=0)
    if singleton_mask is not None and np.any(~singleton_mask):
        med_v = float(np.median(sample_var[~singleton_mask]))
        if not np.isfinite(med_v) or med_v <= 1e-12:
            return np.ones(y.shape[1], dtype=np.float64)
        sample_var = np.where(singleton_mask, med_v, sample_var)
    else:
        med_v = float(np.median(sample_var))
        if not np.isfinite(med_v) or med_v <= 1e-12:
            return np.ones(y.shape[1], dtype=np.float64)
    raw_w = med_v / np.maximum(sample_var, 0.25 * med_v)
    w = np.clip(raw_w, 0.2, 2.5)
    return w / np.mean(w)


def _log_eb_jacobian(moderated, raw, w_prior):
    """Derivative at fixed trend, including the raw estimator's clamp."""
    interior = (raw > 1e-4) & (raw < 20.0)
    return np.divide((1.0 - w_prior) * moderated, raw,
                     out=np.zeros_like(moderated), where=interior)


def _hat_score_gradient(X, bw, bx, h, group, r2_inlier, group_weights=None):
    """Derivative of the group's mean clipped squared residual via h w.r.t. log weights.

    d h_i / d log(w_j) = delta_ij h_i - w_i w_j (x_i' B x_j)^2.
    Contract the second term in coefficient space to avoid an N by N hat matrix.
    """
    adj = np.where(h[:, group] < 0.75, r2_inlier / np.maximum(1 - h[:, group], 0.25), 0.0)
    if group_weights is None:
        adj /= len(group)
    else:
        adj *= group_weights[None, :]
    if group_weights is None and X.shape[0] < 64:
        influence = np.einsum("gi,gif,gij->gfj", adj * bw[:, group], bx[:, group], bx[:, group])
        gradient = -bw * np.einsum("nf,gfj,nj->gn", X, influence, X)
    else:
        w_bx = (adj * bw[:, group])[:, :, None] * bx[:, group]
        influence = np.matmul(np.swapaxes(w_bx, 1, 2), bx[:, group])
        BX_inf = np.matmul(influence, X.T)  # (G, F, N)
        gradient = -bw * np.sum(BX_inf * X.T[None, :, :], axis=1)
    gradient[:, group] += adj * h[:, group]
    return gradient


def _mallows_leverage_weights(X: np.ndarray) -> np.ndarray:
    """Compute Mallows leverage weights h_i in (0, 1] protecting against extreme X leverage points."""
    N = X.shape[0]
    h_ii = np.sum(X * np.linalg.pinv(X).T, axis=1)
    rank = round(float(np.sum(h_ii)))
    thresh = min(0.5, max(3.0 * rank / max(N, 1), 0.025))
    return np.where(h_ii > thresh, np.sqrt(thresh / np.maximum(h_ii, 1e-12)), 1.0)


def _nb_deviance_vec(y: np.ndarray, mu: np.ndarray, phi: float) -> np.ndarray:
    """Cancellation-free per-observation NB deviance d_NB(y, mu; phi) >= 0."""
    mu_s = np.maximum(mu, 1e-12)
    y_s = np.maximum(y, 0.0)
    term1 = np.where(y_s > 0.0, y_s * np.log(np.maximum(y_s, 1e-300) / mu_s), 0.0)
    if phi <= 1e-9:
        d = 2.0 * (term1 - (y_s - mu_s))
    else:
        u = (phi * (y_s - mu_s)) / (1.0 + phi * mu_s)
        d = 2.0 * (term1 - (y_s + 1.0 / phi) * np.log1p(np.maximum(u, -1.0 + 1e-15)))
    return np.maximum(d, 0.0)


def _householder_null_basis(contrast: np.ndarray) -> np.ndarray:
    """Exact deterministic orthonormal basis Q0 (F x (F - 1)) of ker(contrast^T) via Householder reflection."""
    c = np.asarray(contrast, dtype=np.float64).ravel()
    F = len(c)
    if F <= 1:
        return np.zeros((F, 0), dtype=np.float64)
    inv_norm = 1.0 / max(float(np.linalg.norm(c)), 1e-30)
    v = c * inv_norm
    v[0] += 1.0 if v[0] >= 0.0 else -1.0
    tau = 2.0 / max(float(np.dot(v, v)), 1e-30)
    H = np.eye(F) - tau * np.outer(v, v)
    return H[:, 1:]


_CR2_UNIT_LEV_CUTOFF: float = 1.0 - 1e-6 - 64.0 * float(np.finfo(np.float64).eps)


def _check_design_cluster_replicated(X: np.ndarray, contrast: np.ndarray, clusters: np.ndarray) -> bool:
    """Exact structural Matrix-CR2 contrast-replication check on (X, contrast, clusters) with unit weights."""
    cl_uniq, cl_inv = np.unique(clusters, return_inverse=True)
    P = len(cl_uniq)
    H = X.T @ X
    H = 0.5 * (H + H.T)
    eig_h, U_h = np.linalg.eigh(H)
    d_max = float(np.max(eig_h))
    if not (d_max > 1e-30 and np.isfinite(d_max)):
        return False
    tol_rank = 1e-12 * d_max
    pos_h = eig_h > tol_rank
    c_proj = U_h.T @ contrast
    if float(np.sum(np.where(~pos_h, c_proj * c_proj, 0.0))) > 1e-16 * max(float(np.dot(contrast, contrast)), 1e-30):
        return False
    inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    B_half = (U_h * inv_sq[None, :]) @ U_h.T
    v_w = B_half @ contrast
    v_norm2 = float(np.dot(v_w, v_w))
    if not (v_norm2 > 1e-30):
        return False
    n_act = 0
    for p_idx in range(P):
        idx = np.where(cl_inv == p_idx)[0]
        if len(idx) == 0:
            continue
        Xp = X[idx]
        Sp = B_half @ (Xp.T @ Xp) @ B_half
        Sp = 0.5 * (Sp + Sp.T)
        lam, Q = np.linalg.eigh(Sp)
        vt = Q.T @ v_w
        if float(np.sum(np.where(lam >= _CR2_UNIT_LEV_CUTOFF, vt * vt, 0.0))) > 1e-8 * v_norm2:
            return False
        if float(np.sum(np.maximum(lam, 0.0) * vt * vt)) > 1e-30 * v_norm2:
            n_act += 1
    return n_act >= 2


def _build_cluster_csr_layout(cl_inv: np.ndarray, P: int, F: int) -> dict[str, Any]:
    """Precompute O(N + P) CSR cluster layout partitioned into singleton, exact-size low-rank, and full-rank sets."""
    cl_arr = np.asarray(cl_inv, dtype=np.int64).reshape(-1)
    P_i = int(P)
    F_i = int(F)
    order = np.argsort(cl_arr, kind="mergesort").astype(np.int64, copy=False)
    sizes = (
        np.bincount(cl_arr, minlength=P_i).astype(np.int64, copy=False)
        if P_i > 0
        else np.empty(0, dtype=np.int64)
    )
    starts = np.empty(P_i + 1, dtype=np.int64)
    starts[0] = 0
    if P_i > 0:
        np.cumsum(sizes, out=starts[1:])
    cl_single = np.flatnonzero(sizes == 1).astype(np.int64, copy=False)
    idx_single = order[starts[cl_single]] if cl_single.size > 0 else np.empty(0, dtype=np.int64)
    low_buckets: list[tuple[int, np.ndarray, np.ndarray]] = []
    if F_i > 2 and P_i > 0:
        low_mask = (sizes >= 2) & (sizes < F_i)
        if np.any(low_mask):
            for m_val in np.unique(sizes[low_mask]):
                m = int(m_val)
                cl_m = np.flatnonzero(sizes == m).astype(np.int64, copy=False)
                idx_m = order[starts[cl_m, None] + np.arange(m, dtype=np.int64)[None, :]]
                low_buckets.append((m, cl_m, idx_m))
    full_thresh = max(F_i, 2)
    cl_full = np.flatnonzero(sizes >= full_thresh).astype(np.int64, copy=False)
    return {
        "order": order,
        "sizes": sizes,
        "starts": starts,
        "cl_single": cl_single,
        "idx_single": idx_single,
        "low_buckets": low_buckets,
        "cl_full": cl_full,
        "P": P_i,
        "F": F_i,
    }


def _cr2_single_gene_firth_prepare(
    X: np.ndarray,
    cl_layout: dict[str, Any],
    bw: np.ndarray,
    u_sc: np.ndarray,
    *,
    is_diag_X: bool = False,
) -> dict[str, Any]:
    """Precompute contrast-independent CR2 quantities once per separated gene across Q contrasts."""
    F = int(X.shape[1])
    P = int(cl_layout["P"])
    order = cl_layout["order"]
    sizes = cl_layout["sizes"]
    starts = cl_layout["starts"]
    cl_single = cl_layout["cl_single"]
    idx_single = cl_layout["idx_single"]
    low_buckets = cl_layout["low_buckets"]
    cl_full = cl_layout["cl_full"]

    use_diag = bool(is_diag_X)
    b_all_diag: np.ndarray | None = None
    B_all: np.ndarray | None = None
    U_h: np.ndarray | None = None
    B_half: np.ndarray | None = None
    if use_diag:
        h_diag = np.einsum("n,nf->f", bw, X * X)
        reg_diag = h_diag + 1e-8
        if np.all(np.abs(reg_diag) > 1e-15):
            b_all_diag = 1.0 / reg_diag
        else:
            use_diag = False
    if use_diag:
        d_max = float(np.max(h_diag)) if F > 0 else 0.0
        if not (d_max > 1e-30 and np.isfinite(d_max)):
            return {"ok": False, "is_diag_X": True, "b_all_diag": b_all_diag, "B_all": None}
        pos_h = h_diag > 1e-12 * d_max
        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(h_diag, 1e-300)), 0.0)
        X_Bh = X * inv_sq[None, :]
    else:
        H_all = (X.T * bw[None, :]) @ X
        H_sym = 0.5 * (H_all + H_all.T)
        H_reg = H_sym + 1e-8 * np.eye(F)
        try:
            B_all = np.linalg.inv(H_reg)
        except np.linalg.LinAlgError:
            B_all = np.linalg.pinv(H_reg)
        eig_h, U_h = np.linalg.eigh(H_sym)
        d_max = float(np.max(eig_h)) if F > 0 else 0.0
        if not (d_max > 1e-30 and np.isfinite(d_max)):
            return {"ok": False, "is_diag_X": False, "b_all_diag": None, "B_all": B_all}
        pos_h = eig_h > 1e-12 * d_max
        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
        B_half = (U_h * inv_sq[None, :]) @ U_h.T
        X_Bh = X @ B_half  # (N, F)

    nonempty = sizes > 0
    bgp = np.zeros((P, F), dtype=np.float64)
    if np.any(nonempty):
        UX = u_sc[:, None] * X_Bh
        bgp[nonempty] = np.add.reduceat(UX[order], starts[:-1][nonempty], axis=0)

    in_active = np.zeros(P, dtype=bool)

    # 1) Singleton clusters (m == 1): closed-form rank-1, zero sqrt(w)^2, zero eigh
    single_pack = None
    if cl_single.size > 0:
        w1 = bw[idx_single]
        X1 = X_Bh[idx_single]
        z2 = np.sum(X1 * X1, axis=1)
        ok1 = (w1 > 0.0) & (z2 > 0.0)
        if np.any(ok1):
            cl_1a = cl_single[ok1]
            in_active[cl_1a] = True
            w1a = w1[ok1]
            X1a = X1[ok1]
            z2a = z2[ok1]
            lam_1 = w1a * z2a
            u_1 = X1a * (1.0 / np.sqrt(z2a))[:, None]
            bgt_1 = np.sum(u_1 * bgp[cl_1a], axis=1)
            single_pack = (cl_1a, lam_1, u_1, bgt_1)

    # 2) Exact-size low-rank buckets (2 <= m < F): zero padding, exact diagonal, cache V_m (P_m, F, m)
    low_packs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for m, cl_m, idx_m in low_buckets:
        wp = bw[idx_m]  # (P_m, m)
        has_wm = np.any(wp > 0.0, axis=1)
        if not np.any(has_wm):
            continue
        cl_ma = cl_m[has_wm]
        in_active[cl_ma] = True
        wa = np.maximum(wp[has_wm], 0.0)
        Xa = X_Bh[idx_m[has_wm]]  # (P_ma, m, F)
        Za = np.sqrt(wa)[:, :, None] * Xa
        Kp = np.matmul(Za, np.swapaxes(Za, 1, 2))
        Kp = 0.5 * (Kp + np.swapaxes(Kp, 1, 2))
        diag_m = np.arange(m)
        Kp[:, diag_m, diag_m] = wa * np.sum(Xa * Xa, axis=-1)
        lam_a, U_a = np.linalg.eigh(Kp)
        act_m = lam_a > 1e-14
        inv_sq_l = np.where(act_m, 1.0 / np.sqrt(np.maximum(lam_a, 1e-300)), 0.0)
        V_m = np.matmul(np.swapaxes(Za, 1, 2), U_a) * inv_sq_l[:, None, :]  # (P_ma, F, m)
        bgt_a = np.einsum("pfk,pf->pk", V_m, bgp[cl_ma])
        low_packs.append((cl_ma, lam_a, act_m, V_m, bgt_a))

    # 3) Full-rank clusters (m >= max(F, 2)): direct weighted Gram, zero padding, batched eigh
    full_pack = None
    if cl_full.size > 0:
        cl_fa_list: list[int] = []
        Sp_list: list[np.ndarray] = []
        for p_val in cl_full:
            p_i = int(p_val)
            idx_p = order[starts[p_i] : starts[p_i + 1]]
            wp_p = bw[idx_p]
            if not np.any(wp_p > 0.0):
                continue
            Xp_Bh = X_Bh[idx_p]
            Sp = (Xp_Bh.T * wp_p[None, :]) @ Xp_Bh
            Sp = 0.5 * (Sp + Sp.T)
            cl_fa_list.append(p_i)
            Sp_list.append(Sp)
        if Sp_list:
            cl_fa = np.asarray(cl_fa_list, dtype=np.int64)
            in_active[cl_fa] = True
            Sp_arr = np.stack(Sp_list, axis=0)
            lam_f, Q_f = np.linalg.eigh(Sp_arr)
            bgt_f = np.einsum("pfk,pf->pk", Q_f, bgp[cl_fa])
            full_pack = (cl_fa, lam_f, Q_f, bgt_f)

    cl_inactive = np.flatnonzero(~in_active)
    return {
        "ok": True,
        "is_diag_X": use_diag,
        "B_all": B_all,
        "b_all_diag": b_all_diag,
        "U_h": U_h,
        "pos_h": pos_h,
        "B_half": B_half,
        "inv_sq": inv_sq,
        "bgp": bgp,
        "cl_inactive": cl_inactive,
        "single_pack": single_pack,
        "low_packs": low_packs,
        "full_pack": full_pack,
        "P": P,
        "F": F,
    }


def _cr2_single_gene_firth_from_cache(
    X: np.ndarray,
    contrast: np.ndarray,
    mw: np.ndarray,
    cache: dict[str, Any],
) -> tuple[bool, float, float, float]:
    """Evaluate exact single-gene Firth CR2 for one contrast using precomputed per-gene cache."""
    if cache["is_diag_X"]:
        v_g = cache["b_all_diag"] * contrast
    else:
        v_g = cache["B_all"] @ contrast
    xv = X @ v_g
    model_var = max(float(np.sum(mw * xv * xv)), 1e-18)
    if not cache["ok"]:
        return False, 1e12, model_var, 1.0

    pos_h = cache["pos_h"]
    c_norm2 = max(float(np.dot(contrast, contrast)), 1e-30)
    if cache["is_diag_X"]:
        if float(np.sum(np.where(~pos_h, contrast * contrast, 0.0))) > 1e-16 * c_norm2:
            return False, 1e12, model_var, 1.0
        v_w = cache["inv_sq"] * contrast
    else:
        U_h = cache["U_h"]
        c_proj = U_h.T @ contrast
        if float(np.sum(np.where(~pos_h, c_proj * c_proj, 0.0))) > 1e-16 * c_norm2:
            return False, 1e12, model_var, 1.0
        v_w = cache["B_half"] @ contrast
    v_norm2 = float(np.dot(v_w, v_w))
    if not (v_norm2 > 1e-30):
        return False, 1e12, model_var, 1.0

    P = int(cache["P"])
    F = int(cache["F"])
    bgp = cache["bgp"]
    base_sp = bgp @ v_w

    cl_inactive = cache["cl_inactive"]
    sum_z2 = float(np.sum(base_sp[cl_inactive] ** 2)) if cl_inactive.size > 0 else 0.0
    tr_k = 0.0
    sum_ab2 = 0.0
    sum_ab_b2 = 0.0
    n_act = 0
    G_sum = np.zeros((F, F), dtype=np.float64)

    single_pack = cache["single_pack"]
    if single_pack is not None:
        cl_1a, lam_1, u_1, bgt_1 = single_pack
        vt1 = u_1 @ v_w
        is_unit = lam_1 >= _CR2_UNIT_LEV_CUTOFF
        if np.any(is_unit & (vt1 * vt1 > 1e-8 * v_norm2)):
            return False, 1e12, model_var, 1.0
        cl_info = np.maximum(lam_1, 0.0) * (vt1 * vt1)
        n_act += int(np.count_nonzero(cl_info > 1e-30 * v_norm2))
        lj = np.clip(lam_1, 0.0, 1.0 - 1e-12)
        inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
        sp_1 = base_sp[cl_1a] + (inv_s - 1.0) * vt1 * bgt_1
        sum_z2 += float(np.sum(sp_1 * sp_1))
        a1 = inv_s * vt1
        b1 = lj * a1
        ab = a1 * b1
        b2 = b1 * b1
        tr_k += float(np.sum(ab - b2))
        sum_ab2 += float(np.sum(ab * ab))
        sum_ab_b2 += float(np.sum(ab * b2))
        bp_1 = u_1 * b1[:, None]
        G_sum += bp_1.T @ bp_1

    for cl_ma, lam_a, act_m, V_m, bgt_a in cache["low_packs"]:
        vt_a = np.matmul(v_w, V_m)  # (P_ma, m)
        is_unit = act_m & (lam_a >= _CR2_UNIT_LEV_CUTOFF)
        if np.any(np.sum(np.where(is_unit, vt_a * vt_a, 0.0), axis=1) > 1e-8 * v_norm2):
            return False, 1e12, model_var, 1.0
        cl_info = np.sum(np.where(act_m, lam_a, 0.0) * (vt_a * vt_a), axis=1)
        n_act += int(np.count_nonzero(cl_info > 1e-30 * v_norm2))
        lj = np.where(act_m, np.clip(lam_a, 0.0, 1.0 - 1e-12), 0.0)
        inv_s = np.where(act_m, np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj)), 1.0)
        sp_a = base_sp[cl_ma] + np.sum(np.where(act_m, (inv_s - 1.0) * vt_a * bgt_a, 0.0), axis=1)
        sum_z2 += float(np.sum(sp_a * sp_a))
        at = np.where(act_m, inv_s * vt_a, 0.0)
        bt = lj * at
        ab = np.sum(at * bt, axis=1)
        b2 = np.sum(bt * bt, axis=1)
        tr_k += float(np.sum(ab - b2))
        sum_ab2 += float(np.sum(ab * ab))
        sum_ab_b2 += float(np.sum(ab * b2))
        BP = np.matmul(V_m, bt[:, :, None])[:, :, 0]
        G_sum += BP.T @ BP

    full_pack = cache["full_pack"]
    if full_pack is not None:
        _, lam_f, Q_f, bgt_f = full_pack
        vt = np.matmul(v_w, Q_f)  # (P_fa, F)
        is_unit = lam_f >= _CR2_UNIT_LEV_CUTOFF
        if np.any(np.sum(np.where(is_unit, vt * vt, 0.0), axis=1) > 1e-8 * v_norm2):
            return False, 1e12, model_var, 1.0
        cl_info = np.sum(np.maximum(lam_f, 0.0) * (vt * vt), axis=1)
        n_act += int(np.count_nonzero(cl_info > 1e-30 * v_norm2))
        lj = np.clip(lam_f, 0.0, 1.0 - 1e-12)
        inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
        sp_f = np.sum(inv_s * vt * bgt_f, axis=1)
        sum_z2 += float(np.sum(sp_f * sp_f))
        at = inv_s * vt
        bt = lj * at
        ab = np.sum(at * bt, axis=1)
        b2 = np.sum(bt * bt, axis=1)
        tr_k += float(np.sum(ab - b2))
        sum_ab2 += float(np.sum(ab * ab))
        sum_ab_b2 += float(np.sum(ab * b2))
        BP = np.matmul(Q_f, bt[:, :, None])[:, :, 0]
        G_sum += BP.T @ BP

    if n_act < 2:
        return False, 1e12, model_var, 1.0
    g_frob2 = float(np.sum(G_sum * G_sum))
    tr_k2 = max(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
    df_raw = (tr_k * tr_k) / tr_k2 if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
    if not (df_raw >= 1.0 - 1e-5):
        return False, 1e12, model_var, 1.0
    return True, max(sum_z2, 1e-6 * model_var), model_var, float(np.clip(df_raw, 1.0, max(1.0, float(P - 1))))


def _cr2_single_gene_firth(
    X: np.ndarray,
    contrast: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    bw: np.ndarray,
    u_sc: np.ndarray,
    mw: np.ndarray,
    *,
    cl_layout: dict[str, Any] | None = None,
    need_var: bool = True,
    is_diag_X: bool = False,
) -> tuple[bool, float, float, float]:
    """Exact single-gene Matrix-CR2 variance, model variance, and Pustejovsky-Tipton df_BM for Firth fits."""
    F = int(X.shape[1])
    c_norm2 = max(float(np.dot(contrast, contrast)), 1e-30)

    use_diag = bool(is_diag_X)
    if use_diag:
        h_diag = np.einsum("n,nf->f", bw, X * X)
        if need_var:
            reg_diag = h_diag + 1e-8
            if np.all(np.abs(reg_diag) > 1e-15):
                v_g = contrast / reg_diag
                xv = X @ v_g
                model_var = max(float(np.sum(mw * xv * xv)), 1e-18)
            else:
                use_diag = False
        else:
            model_var = 1.0
    if use_diag:
        d_max = float(np.max(h_diag)) if F > 0 else 0.0
        if not (d_max > 1e-30 and np.isfinite(d_max)):
            return False, 1e12, model_var, 1.0
        pos_h = h_diag > 1e-12 * d_max
        if float(np.sum(np.where(~pos_h, contrast * contrast, 0.0))) > 1e-16 * c_norm2:
            return False, 1e12, model_var, 1.0
        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(h_diag, 1e-300)), 0.0)
        v_w = inv_sq * contrast
        v_norm2 = float(np.dot(v_w, v_w))
        if not (v_norm2 > 1e-30):
            return False, 1e12, model_var, 1.0
        X_Bh = X * inv_sq[None, :]
    else:
        H_all = (X.T * bw[None, :]) @ X
        H_sym = 0.5 * (H_all + H_all.T)
        if need_var:
            H_reg = H_sym + 1e-8 * np.eye(F)
            try:
                B_all = np.linalg.inv(H_reg)
            except np.linalg.LinAlgError:
                B_all = np.linalg.pinv(H_reg)
            v_g = B_all @ contrast
            xv = X @ v_g
            model_var = max(float(np.sum(mw * xv * xv)), 1e-18)
        else:
            model_var = 1.0

        eig_h, U_h = np.linalg.eigh(H_sym)
        d_max = float(np.max(eig_h)) if F > 0 else 0.0
        if not (d_max > 1e-30 and np.isfinite(d_max)):
            return False, 1e12, model_var, 1.0
        tol_rank = 1e-12 * d_max
        pos_h = eig_h > tol_rank
        c_proj = U_h.T @ contrast
        if float(np.sum(np.where(~pos_h, c_proj * c_proj, 0.0))) > 1e-16 * c_norm2:
            return False, 1e12, model_var, 1.0
        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
        B_half = (U_h * inv_sq[None, :]) @ U_h.T
        v_w = B_half @ contrast
        v_norm2 = float(np.dot(v_w, v_w))
        if not (v_norm2 > 1e-30):
            return False, 1e12, model_var, 1.0
        X_Bh = X @ B_half  # (N, F)

    if cl_layout is None:
        cl_layout = _build_cluster_csr_layout(cl_inv, P, F)
    order = cl_layout["order"]
    sizes = cl_layout["sizes"]
    starts = cl_layout["starts"]
    cl_single = cl_layout["cl_single"]
    idx_single = cl_layout["idx_single"]
    low_buckets = cl_layout["low_buckets"]
    cl_full = cl_layout["cl_full"]

    if need_var:
        nonempty = sizes > 0
        bgp = np.zeros((P, F), dtype=np.float64)
        if np.any(nonempty):
            UX = u_sc[:, None] * X_Bh
            bgp[nonempty] = np.add.reduceat(UX[order], starts[:-1][nonempty], axis=0)
        base_sp = bgp @ v_w
    else:
        bgp = None
        base_sp = None

    xv_bh = X_Bh @ v_w  # (N,)

    sum_z2 = 0.0
    tr_k = 0.0
    sum_ab2 = 0.0
    sum_ab_b2 = 0.0
    n_act = 0
    G_sum = np.zeros((F, F), dtype=np.float64)

    # 1) Singleton clusters (m == 1): closed-form rank-1, zero sqrt(w)^2, zero eigh
    if cl_single.size > 0:
        w1 = bw[idx_single]
        X1 = X_Bh[idx_single]
        z2 = np.sum(X1 * X1, axis=1)
        ok1 = (w1 > 0.0) & (z2 > 0.0)
        if need_var and np.any(~ok1):
            assert base_sp is not None
            sum_z2 += float(np.sum(base_sp[cl_single[~ok1]] ** 2))
        if np.any(ok1):
            cl_1a = cl_single[ok1]
            idx_1a = idx_single[ok1]
            w1a = w1[ok1]
            X1a = X1[ok1]
            z2a = z2[ok1]
            lam_1 = w1a * z2a
            inv_zn = 1.0 / np.sqrt(z2a)
            vt1 = xv_bh[idx_1a] * inv_zn
            is_unit = lam_1 >= _CR2_UNIT_LEV_CUTOFF
            if np.any(is_unit & (vt1 * vt1 > 1e-8 * v_norm2)):
                return False, 1e12, model_var, 1.0
            cl_info = np.maximum(lam_1, 0.0) * (vt1 * vt1)
            n_act += int(np.count_nonzero(cl_info > 1e-30 * v_norm2))
            lj = np.clip(lam_1, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            if need_var:
                assert bgp is not None and base_sp is not None
                bgt_1 = np.sum(X1a * bgp[cl_1a], axis=1) * inv_zn
                sp_1 = base_sp[cl_1a] + (inv_s - 1.0) * vt1 * bgt_1
                sum_z2 += float(np.sum(sp_1 * sp_1))
            a1 = inv_s * vt1
            b1 = lj * a1
            ab = a1 * b1
            b2 = b1 * b1
            tr_k += float(np.sum(ab - b2))
            sum_ab2 += float(np.sum(ab * ab))
            sum_ab_b2 += float(np.sum(ab * b2))
            bp_1 = X1a * (b1 * inv_zn)[:, None]
            G_sum += bp_1.T @ bp_1

    # 2) Exact-size low-rank buckets (2 <= m < F): zero padding, exact diagonal
    for m, cl_m, idx_m in low_buckets:
        wp = bw[idx_m]  # (P_m, m)
        xv_m = xv_bh[idx_m]  # (P_m, m)
        cl_info_dir = np.sum(np.maximum(wp, 0.0) * (xv_m * xv_m), axis=1)
        act_c = np.any(wp > 0.0, axis=1) & (cl_info_dir > 1e-30 * v_norm2)
        if need_var and np.any(~act_c):
            assert base_sp is not None
            sum_z2 += float(np.sum(base_sp[cl_m[~act_c]] ** 2))
        if not np.any(act_c):
            continue
        cl_a = cl_m[act_c]
        idx_a = idx_m[act_c]
        wa = np.maximum(wp[act_c], 0.0)
        Xa = X_Bh[idx_a]  # (P_ma, m, F)
        sq_w = np.sqrt(wa)
        Za = sq_w[:, :, None] * Xa
        Kp = np.matmul(Za, np.swapaxes(Za, 1, 2))
        Kp = 0.5 * (Kp + np.swapaxes(Kp, 1, 2))
        diag_m = np.arange(m)
        Kp[:, diag_m, diag_m] = wa * np.sum(Xa * Xa, axis=-1)
        lam_a, U_a = np.linalg.eigh(Kp)
        act_m = lam_a > 1e-14
        inv_sq_l = np.where(act_m, 1.0 / np.sqrt(np.maximum(lam_a, 1e-300)), 0.0)
        Zv = sq_w * xv_m[act_c]
        vt_a = np.einsum("pmk,pm->pk", U_a, Zv) * inv_sq_l
        is_unit = act_m & (lam_a >= _CR2_UNIT_LEV_CUTOFF)
        if np.any(np.sum(np.where(is_unit, vt_a * vt_a, 0.0), axis=1) > 1e-8 * v_norm2):
            return False, 1e12, model_var, 1.0
        cl_info = np.sum(np.where(act_m, lam_a, 0.0) * (vt_a * vt_a), axis=1)
        n_act += int(np.count_nonzero(cl_info > 1e-30 * v_norm2))
        lj = np.where(act_m, np.clip(lam_a, 0.0, 1.0 - 1e-12), 0.0)
        inv_s = np.where(act_m, np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj)), 1.0)
        if need_var:
            assert bgp is not None and base_sp is not None
            Zb_a = np.einsum("pmf,pf->pm", Za, bgp[cl_a])
            bgt_a = np.einsum("pmk,pm->pk", U_a, Zb_a) * inv_sq_l
            sp_a = base_sp[cl_a] + np.sum(np.where(act_m, (inv_s - 1.0) * vt_a * bgt_a, 0.0), axis=1)
            sum_z2 += float(np.sum(sp_a * sp_a))
        at = np.where(act_m, inv_s * vt_a, 0.0)
        bt = lj * at
        ab = np.sum(at * bt, axis=1)
        b2 = np.sum(bt * bt, axis=1)
        tr_k += float(np.sum(ab - b2))
        sum_ab2 += float(np.sum(ab * ab))
        sum_ab_b2 += float(np.sum(ab * b2))
        w_bp = np.einsum("pmk,pk->pm", U_a, bt * inv_sq_l)
        BP = np.einsum("pmf,pm->pf", Za, w_bp)
        G_sum += BP.T @ BP

    # 3) Full-rank clusters (m >= max(F, 2)): direct weighted Gram, batched eigh
    if cl_full.size > 0:
        cl_fa_list: list[int] = []
        Sp_list: list[np.ndarray] = []
        for p_val in cl_full:
            p_i = int(p_val)
            idx_p = order[starts[p_i] : starts[p_i + 1]]
            wp_p = bw[idx_p]
            xv_p = xv_bh[idx_p]
            if not np.any(wp_p > 0.0) or float(np.dot(np.maximum(wp_p, 0.0), xv_p * xv_p)) <= 1e-30 * v_norm2:
                if need_var:
                    assert base_sp is not None
                    sum_z2 += float(base_sp[p_i] * base_sp[p_i])
                continue
            Xp_Bh = X_Bh[idx_p]
            Sp = (Xp_Bh.T * wp_p[None, :]) @ Xp_Bh
            Sp = 0.5 * (Sp + Sp.T)
            cl_fa_list.append(p_i)
            Sp_list.append(Sp)
        if Sp_list:
            Sp_arr = np.stack(Sp_list, axis=0)
            lam_f, Q_f = np.linalg.eigh(Sp_arr)
            vt = np.matmul(v_w, Q_f)  # (P_fa, F)
            is_unit = lam_f >= _CR2_UNIT_LEV_CUTOFF
            if np.any(np.sum(np.where(is_unit, vt * vt, 0.0), axis=1) > 1e-8 * v_norm2):
                return False, 1e12, model_var, 1.0
            cl_info = np.sum(np.maximum(lam_f, 0.0) * (vt * vt), axis=1)
            n_act += int(np.count_nonzero(cl_info > 1e-30 * v_norm2))
            lj = np.clip(lam_f, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            if need_var:
                assert bgp is not None
                bgt_f = np.einsum("pfk,pf->pk", Q_f, bgp[np.asarray(cl_fa_list, dtype=np.int64)])
                sp_f = np.sum(inv_s * vt * bgt_f, axis=1)
                sum_z2 += float(np.sum(sp_f * sp_f))
            at = inv_s * vt
            bt = lj * at
            ab = np.sum(at * bt, axis=1)
            b2 = np.sum(bt * bt, axis=1)
            tr_k += float(np.sum(ab - b2))
            sum_ab2 += float(np.sum(ab * ab))
            sum_ab_b2 += float(np.sum(ab * b2))
            BP = np.matmul(Q_f, bt[:, :, None])[:, :, 0]
            G_sum += BP.T @ BP

    g_frob2 = float(np.sum(G_sum * G_sum))
    tr_k2 = max(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
    df_raw = (tr_k * tr_k) / tr_k2 if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
    if not (n_act >= 2 and df_raw >= 1.0 - 1e-5):
        return False, 1e12, model_var, 1.0
    return True, max(sum_z2, 1e-6 * model_var), model_var, float(np.clip(df_raw, 1.0, max(1.0, float(P - 1))))


def _donor_icc(X, residuals, inverse, sizes, per_gene=False):
    """Method-of-moments within-donor correlation of clipped Pearson residuals."""
    n, f = X.shape
    p = len(sizes)
    if p == n or len(residuals) == 0:
        return np.zeros((len(residuals), 2)) if per_gene else 1.0
    centers = np.stack([X[inverse == j].mean(axis=0) for j in range(p)])
    weighted = centers * np.sqrt(sizes[:, None])
    eig, directions = np.linalg.eigh(weighted.T @ weighted)
    active = eig > 1e-12 * eig[-1]
    rank = np.count_nonzero(active)
    if p <= rank:
        return np.zeros((len(residuals), 2)) if per_gene else 1.0
    means = np.stack([residuals[:, inverse == j].mean(axis=1) for j in range(p)], axis=1)
    within = np.sum((residuals - means[:, inverse])**2, axis=1 if per_gene else None) / (n - p)
    basis = ((directions[:, active] / eig[active]) @ directions[:, active].T) @ weighted.T
    donor_scores = means * np.sqrt(sizes)
    err = donor_scores - (donor_scores @ basis.T) @ weighted.T
    between = np.sum(err**2, axis=1 if per_gene else None) / (p - rank)
    leverage = (weighted * basis.T).sum(axis=1)
    effective_size = np.dot(1 - leverage, sizes) / (p - rank)
    denom = between + (effective_size - 1) * within
    if per_gene:
        return np.column_stack((between - within, denom))
    return float(np.clip((between - within) / denom, 0., 1.)) if denom > 0 else 1.0


def _separation_null(X, c, off, y, phi, beta, weights, *, _is_diag_design: bool | None = None):
    """Constrained fit with frozen Huber weights and the full-design Jeffreys score."""
    norm2 = c @ c
    b = beta - c * ((c @ beta) / norm2)
    if _is_diag_design is None:
        # Disjoint column supports (e.g. cell-means `~0 + group`) -> strictly diagonal Fisher info!
        _is_diag_design = bool(np.all(np.count_nonzero(X, axis=1) <= 1))
    X_sq = (X * X) if _is_diag_design else None
    last_step = float("inf")
    for _ in range(80):
        mu = np.exp(np.clip(off + X @ b, -20, 40))
        den = 1 + phi * mu
        info = weights * mu / den
        if _is_diag_design:
            assert X_sq is not None
            h_diag = info @ X_sq  # (F,)
            abs_hd = np.abs(h_diag)
            d_max = float(np.max(abs_hd)) if abs_hd.size else 0.0
            keep_hd = abs_hd > 1e-12 * d_max
            b_diag = np.where(keep_hd, 1.0 / np.where(keep_hd, h_diag, 1.0), 0.0)
            h = np.clip(info * (X_sq @ b_diag), 0.0, 1.0)
            grad = X.T @ ((weights * (y - mu) + 0.5 * h) / den)
            bc = b_diag * c
            delta = b_diag * grad
        else:
            H = (X.T * info) @ X
            H = 0.5 * (H + H.T)
            eig_h, U_h = np.linalg.eigh(H)
            d_max = float(np.max(np.abs(eig_h))) if eig_h.size else 0.0
            inv_e = np.where(np.abs(eig_h) > 1e-12 * d_max, 1.0 / np.where(np.abs(eig_h) > 1e-12 * d_max, eig_h, 1.0), 0.0)
            XU = X @ U_h
            h = np.clip(info * np.sum((XU * XU) * inv_e[None, :], axis=1), 0.0, 1.0)
            grad = X.T @ ((weights * (y - mu) + 0.5 * h) / den)
            bc = U_h @ (inv_e * (U_h.T @ c))
            delta = U_h @ (inv_e * (U_h.T @ grad))
        cb = float(c @ bc)
        cd = float(c @ delta)
        if not (cb > 0.0 and math.isfinite(cb) and math.isfinite(cd)):
            last_step = float("inf")
            break
        delta -= bc * (cd / cb)
        step = float(np.max(abs(X @ delta)))
        last_step = step
        delta /= max(1., step / 2.)
        b += delta
        if math.isfinite(step) and step < 1e-9:
            break
    null_ok = math.isfinite(last_step) and (last_step < 1e-6) and bool(np.all(np.isfinite(b)))
    return np.exp(np.clip(off + X @ b, -20, 40)), null_ok


def _separation_null_diag_batch(
    X_od: np.ndarray,
    c_od: np.ndarray,
    O_sep: np.ndarray,
    Y_sep: np.ndarray,
    phi_sep: np.ndarray,
    B_od: np.ndarray,
    rw_sep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized constrained Firth null solver across Gs separated genes in diagonal X_od coordinates."""
    Y_arr = np.asarray(Y_sep, dtype=np.float64)
    Gs, N = Y_arr.shape
    if Gs == 0:
        return np.empty((0, N), dtype=np.float64), np.empty(0, dtype=bool)
    X_arr = np.asarray(X_od, dtype=np.float64)
    c_arr = np.asarray(c_od, dtype=np.float64).reshape(-1)
    O_arr = (
        np.broadcast_to(np.asarray(O_sep, dtype=np.float64)[None, :], (Gs, N))
        if np.ndim(O_sep) == 1
        else np.asarray(O_sep, dtype=np.float64)
    )
    phi_arr = np.asarray(phi_sep, dtype=np.float64)
    rw_arr = np.asarray(rw_sep, dtype=np.float64)
    B = np.asarray(B_od, dtype=np.float64).copy()

    X_T = X_arr.T
    norm2 = float(c_arr @ c_arr)
    if not (norm2 > 0.0 and math.isfinite(norm2)):
        return np.exp(np.clip(O_arr + B @ X_T, -20.0, 40.0)), np.zeros(Gs, dtype=bool)
    B -= np.outer((B @ c_arr) / norm2, c_arr)

    X_sq = X_arr * X_arr
    X_sq_T = X_sq.T
    active = np.ones(Gs, dtype=bool)
    last_step = np.full(Gs, np.inf, dtype=np.float64)

    for _ in range(80):
        act_idx = np.flatnonzero(active)
        if act_idx.size == 0:
            break
        if act_idx.size == Gs:
            B_a, O_a, Y_a, phi_a, rw_a = B, O_arr, Y_arr, phi_arr, rw_arr
        else:
            B_a = B[act_idx]
            O_a = O_arr[act_idx]
            Y_a = Y_arr[act_idx]
            phi_a = phi_arr[act_idx]
            rw_a = rw_arr[act_idx]

        mu = np.exp(np.clip(O_a + B_a @ X_T, -20.0, 40.0))
        den = 1.0 + phi_a * mu
        info = rw_a * mu / den
        h_diag = info @ X_sq  # (Ga, F)
        abs_hd = np.abs(h_diag)
        d_max = np.max(abs_hd, axis=1, keepdims=True)
        keep_hd = abs_hd > 1e-12 * d_max
        b_diag = np.where(keep_hd, 1.0 / np.where(keep_hd, h_diag, 1.0), 0.0)
        h = np.clip(info * (b_diag @ X_sq_T), 0.0, 1.0)
        grad = ((rw_a * (Y_a - mu) + 0.5 * h) / den) @ X_arr
        bc = b_diag * c_arr[None, :]
        delta = b_diag * grad
        cb = bc @ c_arr
        cd = delta @ c_arr

        bad = ~((cb > 0.0) & np.isfinite(cb) & np.isfinite(cd))
        if np.any(bad):
            last_step[act_idx[bad]] = np.inf
            active[act_idx[bad]] = False
        ok = ~bad
        if not np.any(ok):
            break
        idx_ok = act_idx[ok]
        delta_ok = delta[ok] - bc[ok] * (cd[ok] / cb[ok])[:, None]
        step_ok = np.max(np.abs(delta_ok @ X_T), axis=1)
        last_step[idx_ok] = step_ok
        damp = np.maximum(1.0, step_ok * 0.5)
        delta_ok = delta_ok / damp[:, None]
        B[idx_ok] = B_a[ok] + delta_ok
        done_ok = np.isfinite(step_ok) & (step_ok < 1e-9)
        if np.any(done_ok):
            active[idx_ok[done_ok]] = False

    null_ok = np.isfinite(last_step) & (last_step < 1e-6) & np.all(np.isfinite(B), axis=1)
    return np.exp(np.clip(O_arr + B @ X_T, -20.0, 40.0)), null_ok


def _verify_firth_converged_at_beta(
    Y: np.ndarray,
    O: np.ndarray,
    X_work: np.ndarray,
    beta_work: np.ndarray,
    phi_group: np.ndarray,
    grp_inv: np.ndarray,
    unit_w: np.ndarray,
    is_sep_mask: np.ndarray,
    c_huber: float,
    fast_moments: bool | None = None,
    use_native: bool = True,
) -> np.ndarray:
    """Verify 1-step Jeffreys-penalized Firth Newton convergence at beta_work on separated genes."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    G, N = Y_arr.shape
    out = np.ones(G, dtype=bool)
    sep_mask = np.asarray(is_sep_mask, dtype=bool).reshape(-1)
    sep_idx = np.flatnonzero(sep_mask)
    if sep_idx.size == 0 or N == 0:
        return out

    X_arr = np.asarray(X_work, dtype=np.float64)
    F = int(X_arr.shape[1])
    X_u = X_arr / math.sqrt(float(N))
    O_arr = (
        np.broadcast_to(np.asarray(O, dtype=np.float64)[None, :], (G, N))
        if np.ndim(O) == 1
        else np.asarray(O, dtype=np.float64)
    )
    B_arr = np.asarray(beta_work, dtype=np.float64)
    phi_arr = np.asarray(phi_group, dtype=np.float64)
    if phi_arr.ndim == 1:
        phi_arr = phi_arr[:, None]
    grp_arr = np.asarray(grp_inv, dtype=np.int64).reshape(-1)
    uw = np.asarray(unit_w, dtype=np.float64).reshape(-1)

    finite_c = bool(np.isfinite(c_huber))
    huber_moments = None
    hm_cols = None
    if finite_c:
        fm_eff = (True if fast_moments is None else bool(fast_moments)) if use_native else bool(fast_moments)
        huber_moments = _fit_moments(float(c_huber), fm_eff, use_native=bool(use_native))
        hm_cols = getattr(huber_moments, "eval_cols", None)

    eye_reg = 1e-10 * np.eye(F, dtype=np.float64)
    for g in sep_idx:
        y_g = Y_arr[g]
        o_g = O_arr[g]
        b_g = B_arr[g]
        phi_f = phi_arr[g, grp_arr]
        if not (
            np.all(np.isfinite(y_g))
            and np.all(y_g >= 0.0)
            and np.all(np.isfinite(o_g))
            and np.all(np.isfinite(b_g))
            and np.all(np.isfinite(phi_f))
            and np.all(phi_f >= 0.0)
        ):
            out[g] = False
            continue
        mu_1 = np.exp(np.clip(o_g + X_arr @ b_g, -20.0, 40.0))
        denom_1 = 1.0 + phi_f * mu_1
        v_1 = mu_1 * denom_1
        sd_1 = np.sqrt(v_1)
        w_fish = uw * (mu_1 / denom_1)
        H_fish = (X_u.T * w_fish[None, :]) @ X_u
        B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
        h_1 = np.clip(w_fish * np.sum((X_u @ B_fish) * X_u, axis=1), 0.0, 1.0)
        r_1 = (y_g - mu_1) / sd_1
        if finite_c:
            assert huber_moments is not None
            if hm_cols is not None:
                a_1, m_1 = hm_cols(mu_1, phi_f, float(c_huber), (0, 1))
            else:
                res_m = huber_moments(mu_1, phi_f, float(c_huber))
                a_1, m_1 = res_m[0], res_m[1]
            psi_1 = np.clip(r_1, -c_huber, c_huber) - a_1
            m_1 = np.maximum(m_1, 1e-8)
        else:
            psi_1 = r_1
            m_1 = np.ones(N, dtype=np.float64)
        g_sc = uw * (mu_1 / sd_1) * psi_1 + 0.5 * h_1 / denom_1
        grad = g_sc @ X_u
        bw_1 = uw * (mu_1 / denom_1) * m_1
        H_b = (X_u.T * bw_1[None, :]) @ X_u + eye_reg
        try:
            delta = np.linalg.solve(H_b, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H_b, grad, rcond=None)[0]
        if not np.all(np.isfinite(delta)):
            out[g] = False
            continue
        ms = float(np.max(np.abs(X_u @ delta)))
        out[g] = bool(math.isfinite(ms) and ms < 1e-6)
    return out


def _replay_firth_converged_bounded(
    Y: np.ndarray,
    O: np.ndarray,
    X_work: np.ndarray,
    phi_group: np.ndarray,
    grp_inv: np.ndarray,
    unit_w: np.ndarray,
    is_sep_mask: np.ndarray,
    nonsep_mask: np.ndarray,
    mean_mu: np.ndarray,
    c_huber: float,
    fast_moments: bool | None = None,
    use_native: bool = True,
) -> np.ndarray:
    """Replay exact bounded 2-stage Firth (20-iter pilot + 25-iter final) for legacy v6/v5/v4 fits.

    Matches `_fit_python_nb` / C++ `fit_nb_layout` exactly so borderline failed Firth fits
    never flip to `True` by taking an extra Newton step past the 25-iteration budget.
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    G, N = Y_arr.shape
    out = np.ones(G, dtype=bool)
    sep_idx = np.flatnonzero(np.asarray(is_sep_mask, dtype=bool).reshape(-1))
    X_arr = np.asarray(X_work, dtype=np.float64)
    F = int(X_arr.shape[1])
    if sep_idx.size == 0 or N == 0 or F == 0:
        return out

    O_arr = np.broadcast_to(O[None, :], (G, N)) if O.ndim == 1 else np.asarray(O, dtype=np.float64)
    phi_arr = np.asarray(phi_group, dtype=np.float64)
    if phi_arr.ndim == 1:
        phi_arr = phi_arr[:, None]
    grp_i = np.asarray(grp_inv, dtype=np.int64).reshape(-1)
    uw = np.asarray(unit_w, dtype=np.float64).reshape(-1)

    nonsep_m = np.asarray(nonsep_mask, dtype=bool).reshape(-1)
    if np.any(nonsep_m):
        ns_lm = np.log1p(np.maximum(np.asarray(mean_mu, dtype=np.float64)[nonsep_m], 1e-4))
        ns_phi = np.median(phi_arr[nonsep_m], axis=1)
        n_ns = int(np.sum(nonsep_m))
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

    fm_eff = (True if fast_moments is None else bool(fast_moments)) if use_native else bool(fast_moments)
    finite_c = bool(np.isfinite(c_huber))
    huber_moments = _fit_moments(c_huber, fm_eff, use_native=use_native) if finite_c else None
    eval_cols = getattr(huber_moments, "eval_cols", None) if huber_moments is not None else None
    XtX_inv = np.linalg.pinv(X_arr.T @ X_arr, hermitian=True)
    eye_reg = 1e-10 * np.eye(F, dtype=np.float64)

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
            mu_1 = np.exp(np.clip(o_g + X_arr @ b, -20.0, 40.0))
            denom_1 = 1.0 + phi_f * mu_1
            v_1 = mu_1 * denom_1
            sd_1 = np.sqrt(v_1)
            w_fish = uw * (mu_1 / denom_1)
            H_fish = (X_arr.T * w_fish[None, :]) @ X_arr
            B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
            h_1 = np.clip(w_fish * np.sum((X_arr @ B_fish) * X_arr, axis=1), 0.0, 1.0)
            r_1 = (y_g - mu_1) / sd_1
            if finite_c and huber_moments is not None:
                if eval_cols is not None:
                    a_1, m_1 = eval_cols(mu_1, phi_f, c_huber, (0, 1))
                else:
                    a_1, m_1 = huber_moments(mu_1, phi_f, c=c_huber)[:2]
                psi_1 = np.clip(r_1, -c_huber, c_huber) - a_1
                m_1 = np.maximum(m_1, 1e-8)
            else:
                psi_1 = r_1
                m_1 = np.ones(N, dtype=np.float64)
            g_sc = uw * (mu_1 / sd_1) * psi_1 + 0.5 * h_1 / denom_1
            grad = g_sc @ X_arr
            bw_1 = uw * (mu_1 / denom_1) * m_1
            H_b = (X_arr.T * bw_1[None, :]) @ X_arr + eye_reg
            try:
                delta = np.linalg.solve(H_b, grad)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(H_b, grad, rcond=None)[0]
            ms = float(np.max(np.abs(X_arr @ delta)))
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
        y_g = Y_arr[g]
        o_g = O_arr[g]
        phi_f = phi_arr[g, grp_i]
        if not (
            np.all(np.isfinite(y_g))
            and np.all(y_g >= 0.0)
            and np.all(np.isfinite(o_g))
            and np.all(np.isfinite(phi_f))
            and np.all(phi_f >= 0.0)
        ):
            out[g] = False
            continue
        b_init = ((np.log(y_g + 0.5) - o_g) @ X_arr) @ XtX_inv.T
        pilot = float(np.clip(_lookup_trend(float(np.mean(y_g))), 1e-4, 20.0))
        b_p, _ = _fit_firth_bounded(y_g, o_g, b_init, np.full(N, pilot, dtype=np.float64), 20)
        _, ok_g = _fit_firth_bounded(y_g, o_g, b_p, phi_f, 25)
        out[g] = bool(ok_g)
    return out


def _cluster_rows_discrete_ext(
    M: np.ndarray,
    max_groups: int = 32,
    min_per_group: int = 3,
    tol: float = 1e-7,
    row_counts: np.ndarray | None = None,
    *,
    check_exceeded: bool = True,
) -> tuple[np.ndarray | None, int | None]:
    """Partition rows of M into 2..max_groups canonical discrete classes with >= min_per_group rows each.

    Returns ``(labels, exceeded_k)`` where ``exceeded_k`` is the detected discrete group count
    (> ``max_groups``) when every detected discrete group satisfies ``min_per_group`` (and
    ``check_exceeded`` is True), else ``None``.
    """
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    N = arr.shape[0]
    if arr.shape[1] == 0 or N == 0:
        return None, None
    rc = None if row_counts is None else np.asarray(row_counts, dtype=np.int64).reshape(-1)
    n_tot = int(np.sum(rc)) if rc is not None else N
    if n_tot < 2 * min_per_group:
        return None, None
    scale = float(np.max(np.abs(arr)))
    if not (math.isfinite(scale) and scale > 0.0):
        return None, None
    M_s = arr / scale

    max_possible_k = n_tot // max(min_per_group, 1)

    # Exact O(N log N) 1-D fast path: preserves exact first-occurrence greedy clustering
    # whenever sorted tol-separated components each have diameter <= tol (100% of real
    # discrete factors and continuous columns), falling back cleanly on chained intervals.
    if M_s.shape[1] == 1:
        v = M_s[:, 0]
        order = np.argsort(v, kind="mergesort")
        v_s = v[order]
        diffs = np.diff(v_s)
        # Triangle-inequality lower bound: gaps > 2*tol cannot share any tol-center.
        if (not check_exceeded) and int(np.count_nonzero(diffs > 2.0 * tol)) >= max_groups:
            return None, None
        splits = np.flatnonzero(diffs > tol) + 1
        starts = np.empty(splits.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = splits
        ends = np.empty(splits.size + 1, dtype=np.int64)
        ends[:-1] = splits - 1
        ends[-1] = N - 1
        if bool(np.all((v_s[ends] - v_s[starts]) <= tol)):
            n_comp = int(starts.size)
            if n_comp < 2:
                return None, None
            comp_lens = ends - starts + 1
            counts_c = np.add.reduceat(rc[order], starts) if rc is not None else comp_lens
            if int(np.min(counts_c)) < min_per_group:
                return None, None
            if n_comp > max_groups:
                if check_exceeded and (max_possible_k > max_groups):
                    return None, n_comp
                return None, None
            first_pos = np.minimum.reduceat(order, starts)
            canon = np.argsort(first_pos, kind="mergesort")
            remap = np.empty(n_comp, dtype=np.int64)
            remap[canon] = np.arange(n_comp, dtype=np.int64)
            lbl_out = np.empty(N, dtype=np.int64)
            lbl_out[order] = np.repeat(remap, comp_lens)
            return lbl_out, None

    # Fast exact-tol deduplication: quantize at tol*0.1 (<= 1e-8) in [-1, 1] into int64 buckets,
    # then merge buckets within exact infinity-norm tol in deterministic first-occurrence order.
    inv_q = 1.0 / max(tol * 0.1, 1e-12)
    q_keys = np.round(M_s * inv_q).astype(np.int64)
    _, first_idx, inv_q_idx = np.unique(q_keys, axis=0, return_index=True, return_inverse=True)
    inv_q_flat = np.asarray(inv_q_idx, dtype=np.int64).ravel()
    u_order = np.argsort(first_idx, kind="mergesort")
    u_reps = M_s[first_idx[u_order]]
    inv_remap = np.empty(u_order.size, dtype=np.int64)
    inv_remap[u_order] = np.arange(u_order.size, dtype=np.int64)
    u_inv = inv_remap[inv_q_flat]
    if rc is not None:
        u_cnts = np.bincount(u_inv, weights=rc, minlength=u_order.size).astype(np.int64)
    else:
        u_cnts = np.bincount(u_inv, minlength=u_order.size).astype(np.int64)

    check_exc = (
        bool(check_exceeded)
        and (max_possible_k > max_groups)
        and (u_order.size <= max(max_possible_k * 4, max_groups + 256))
    )
    cap_k = min(max_possible_k, max(max_groups + 64, 512)) if check_exc else max_groups

    centers_arr = np.empty((cap_k, M_s.shape[1]), dtype=np.float64)
    n_centers = 0
    u_lbl = np.empty(u_order.size, dtype=np.int64)
    for ui in range(u_order.size):
        row = u_reps[ui]
        if n_centers > 0:
            row_diffs = np.max(np.abs(centers_arr[:n_centers] - row), axis=1)
            matches = np.flatnonzero(row_diffs <= tol)
            found = int(matches[0]) if matches.size > 0 else -1
        else:
            found = -1
        if found >= 0:
            u_lbl[ui] = found
        else:
            if n_centers >= cap_k:
                if n_centers >= max_groups and check_exc and int(np.min(u_cnts)) >= min_per_group:
                    return None, int(u_order.size)
                return None, None
            u_lbl[ui] = n_centers
            centers_arr[n_centers] = row
            n_centers += 1

    k_found = n_centers
    if k_found < 2:
        return None, None
    counts = np.bincount(u_lbl, weights=u_cnts, minlength=k_found).astype(np.int64)
    if int(np.min(counts)) < min_per_group:
        return None, None
    if k_found > max_groups:
        return None, k_found
    return u_lbl[u_inv], None


def _cluster_rows_discrete(
    M: np.ndarray,
    max_groups: int = 32,
    min_per_group: int = 3,
    tol: float = 1e-7,
) -> np.ndarray | None:
    """Partition rows of M into 2..max_groups canonical discrete classes with >= min_per_group rows each."""
    lbl, _ = _cluster_rows_discrete_ext(
        M,
        max_groups=max_groups,
        min_per_group=min_per_group,
        tol=tol,
        check_exceeded=False,
    )
    return lbl


def _infer_discrete_contrast_groups(
    X: np.ndarray,
    C: np.ndarray,
    *,
    min_per_group: int = 3,
    max_groups: int = 32,
) -> np.ndarray | None:
    """Auto-detect discrete factor/treatment arms implied by (X, C) for heteroskedastic Huber NB.

    Returns a canonical int64 group-index vector (values 0..K-1 with 2 <= K <= max_groups and
    >= min_per_group samples per group), or None if the contrast is purely continuous / under-sampled.
    Emits a UserWarning when a discrete factor has K > max_groups arms and falls back to pooled dispersion.
    Invariant to invertible design reparameterizations (X -> X A, C -> M C A) and contrast scaling.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    if X_arr.ndim != 2 or C_arr.ndim != 2 or X_arr.shape[1] != C_arr.shape[1]:
        return None
    N, F = X_arr.shape
    if N < 2 * min_per_group or F == 0 or C_arr.shape[0] == 0:
        return None
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(C_arr))):
        return None

    # Apply shift- and scale-invariant design conditioning before SVD (matches fit_huber_nb_glm)
    X_c, _, imp = explicit_intercept(X_arr, C_arr[0].copy())
    C_c = C_arr.copy()
    if imp is not None:
        k_imp, u_imp = imp
        C_c[:, k_imp] = C_c @ u_imp
    const = np.flatnonzero((np.ptp(X_c, axis=0) == 0.0) & (X_c[0] != 0.0))
    if const.size:
        ic = int(const[0])
        sh = np.where(np.ptp(X_c, axis=0) > 0.0, np.min(X_c, axis=0), 0.0)
        X_c = X_c - sh
        C_c = C_c - C_c[:, ic : ic + 1] * (sh / X_c[0, ic])[None, :]
    col_sc = np.max(np.abs(X_c), axis=0)
    col_sc[col_sc == 0.0] = 1.0
    X_arr = X_c / col_sc
    C_arr = C_c / col_sc[None, :]

    U, d, Vt = np.linalg.svd(X_arr, full_matrices=False)
    d_max = float(d.max(initial=0.0))
    if not (d_max > 0.0 and math.isfinite(d_max)):
        return None
    keep = d > d_max * max(N, F) * np.finfo(float).eps
    if not np.any(keep):
        return None
    U_r, d_r, Vt_r = U[:, keep], d[keep], Vt[keep]

    c_nz_rows: list[np.ndarray] = []
    for row in C_arr:
        peak = float(np.max(np.abs(row)))
        if peak <= 0.0:
            continue
        r_s = row / peak
        proj = Vt_r.T @ (Vt_r @ r_s)
        if float(np.linalg.norm(proj - r_s)) > 1e-8 * max(float(np.linalg.norm(r_s)), 1e-30):
            return None
        c_nz_rows.append(r_s)
    if not c_nz_rows:
        return None
    C_nz = np.vstack(c_nz_rows)

    L = U_r @ ((Vt_r @ C_nz.T) / d_r[:, None])  # (N, q_nz)
    Q_L, s_L, _ = np.linalg.svd(L, full_matrices=False)
    s_L_max = float(s_L.max(initial=0.0))
    if not (s_L_max > 0.0 and math.isfinite(s_L_max)):
        return None
    keep_L = s_L > 1e-10 * s_L_max
    if not np.any(keep_L):
        return None
    Q_L = Q_L[:, keep_L]
    q_L = Q_L.shape[1]

    # Step 1: Discrete contrast-active design columns + full mutually exclusive sibling factor recovery.
    # Runs ahead of binary_contrast_arm so >=3-arm treatment-coded designs testing a 1-df pairwise
    # contrast never pool the reference arm with heteroskedastic bystander arms.
    disc_cols: list[int] = []
    active_disc: list[int] = []
    rounded_bin: dict[int, np.ndarray] = {}
    for j in range(F):
        col = X_arr[:, j]
        peak = float(np.max(np.abs(col)))
        if peak <= 0.0 or float(np.ptp(col)) <= 1e-12 * max(peak, 1.0):
            continue
        col_lbl = _cluster_rows_discrete(col[:, None], max_groups=max_groups, min_per_group=1)
        if col_lbl is not None:
            disc_cols.append(j)
            if int(np.max(col_lbl)) == 1:
                rounded_bin[j] = col_lbl
            col_n = float(np.linalg.norm(col))
            if col_n > 0.0 and float(np.linalg.norm(Q_L.T @ col)) > 1e-8 * col_n:
                active_disc.append(j)
    if active_disc:
        sel_with_sibs = list(active_disc)
        for j_a in active_disc:
            r_a = rounded_bin.get(j_a)
            if r_a is None:
                continue
            for j_b in disc_cols:
                if j_b in sel_with_sibs:
                    continue
                r_b = rounded_bin.get(j_b)
                if r_b is None:
                    continue
                if any(True for _ in exclusive_levels(r_a, r_b)):
                    sel_with_sibs.append(j_b)
        if len(sel_with_sibs) > len(active_disc):
            g_sib, exc_sib = _cluster_rows_discrete_ext(
                X_arr[:, sel_with_sibs], max_groups=max_groups, min_per_group=min_per_group
            )
            if g_sib is not None:
                return g_sib
            if exc_sib is not None:
                warnings.warn(
                    f"Detected {exc_sib} discrete contrast arms (> max_groups={max_groups}); "
                    "falling back to pooled dispersion. Pass explicit groups=... for group-specific dispersion.",
                    UserWarning,
                    stacklevel=3,
                )
                return None
        g_act, exc_act = _cluster_rows_discrete_ext(
            X_arr[:, active_disc], max_groups=max_groups, min_per_group=min_per_group
        )
        if g_act is not None:
            return g_act
        if exc_act is not None:
            warnings.warn(
                f"Detected {exc_act} discrete contrast arms (> max_groups={max_groups}); "
                "falling back to pooled dispersion. Pass explicit groups=... for group-specific dispersion.",
                UserWarning,
                stacklevel=3,
            )
            return None

    # Step 2: Exact 2-level discrete contrast loading (handles sheared 2-arm, cell-means, balanced covariates)
    g2 = _cluster_rows_discrete(Q_L, max_groups=2, min_per_group=min_per_group)
    if g2 is not None:
        return g2

    # Step 3: Exact binary contrast arm in col(X) for q=1 (handles sheared continuous/unbalanced covariates)
    if q_L == 1:
        w = Q_L[:, 0]
        for c_try in (C_arr[0], C_nz[0]):
            if float(np.max(np.abs(c_try))) <= 0.0:
                continue
            arm_b = binary_contrast_arm(X_arr, c_try)
            if arm_b is not None:
                lbl = (arm_b >= 0.5).astype(np.int64)
                if int(np.min(np.bincount(lbl, minlength=2))) >= min_per_group:
                    return np.unique(lbl, return_inverse=True)[1].astype(np.int64)
        for tau in ((float(w.min()) + float(w.max())) * 0.5, 0.0, float(np.median(w)), float(np.mean(w))):
            arm = (w > tau).astype(np.float64)
            for _ in range(8):
                if float(np.ptp(arm)) == 0.0:
                    break
                proj = U_r @ (U_r.T @ arm)
                if float(np.max(np.abs(proj - arm))) < 1e-5:
                    n_arm = float(np.linalg.norm(arm))
                    if n_arm > 0.0 and abs(float(w @ arm)) > 1e-6 * n_arm:
                        lbl = (arm >= 0.5).astype(np.int64)
                        if int(np.min(np.bincount(lbl, minlength=2))) >= min_per_group:
                            return np.unique(lbl, return_inverse=True)[1].astype(np.int64)
                    break
                nxt = (proj >= 0.5).astype(np.float64)
                if np.array_equal(nxt, arm):
                    break
                arm = nxt

    # Step 3b: Shear- and GL(q)-invariant K=(q_L+1)-arm one-hot partition recovery in col(X)
    if 2 <= q_L <= max_groups - 1:
        K_try = q_L + 1
        # Deterministic rotation-invariant farthest-point seeding in Q_L
        q_norms = np.sum(Q_L * Q_L, axis=1)
        seeds = [int(np.argmax(q_norms))]
        min_d2 = np.sum((Q_L - Q_L[seeds[0]]) ** 2, axis=1)
        for _ in range(1, K_try):
            nxt_s = int(np.argmax(min_d2))
            if min_d2[nxt_s] <= 1e-24:
                break
            seeds.append(nxt_s)
            d2 = np.sum((Q_L - Q_L[nxt_s]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)
        if len(seeds) == K_try:
            centers = Q_L[seeds]  # (K_try, q_L)
            # 3 Lloyd refinements in Q_L (purely Euclidean -> O(q)-invariant)
            for _ in range(3):
                d2_mat = np.sum((Q_L[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                lbl_k = np.argmin(d2_mat, axis=1)
                new_c = centers.copy()
                for kk in range(K_try):
                    mk = lbl_k == kk
                    if np.any(mk):
                        new_c[kk] = np.mean(Q_L[mk], axis=0)
                centers = new_c
            d2_mat = np.sum((Q_L[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            lbl_k = np.argmin(d2_mat, axis=1)
            E_mat = np.zeros((N, K_try), dtype=np.float64)
            E_mat[np.arange(N), lbl_k] = 1.0
            for _ in range(12):
                proj_e = U_r @ (U_r.T @ E_mat)
                if float(np.max(np.abs(proj_e - E_mat))) < 1e-5:
                    e_norm = float(np.linalg.norm(E_mat))
                    if e_norm > 0.0 and float(np.linalg.norm(Q_L.T @ E_mat)) > 1e-6 * e_norm:
                        cnts = np.bincount(lbl_k, minlength=K_try)
                        if int(np.min(cnts)) >= min_per_group:
                            # Canonicalize labels by first occurrence for determinism
                            _, first_idx = np.unique(lbl_k, return_index=True)
                            order_lbl = lbl_k[np.sort(first_idx)]
                            remap = np.empty(K_try, dtype=np.int64)
                            remap[order_lbl] = np.arange(K_try, dtype=np.int64)
                            return remap[lbl_k]
                    break
                nxt_lbl = np.argmax(proj_e, axis=1)
                if np.array_equal(nxt_lbl, lbl_k):
                    break
                lbl_k = nxt_lbl
                E_mat.fill(0.0)
                E_mat[np.arange(N), lbl_k] = 1.0

    # Step 4: General 2..max_groups discrete partition of contrast loading Q_L (e.g. discrete spline knots)
    g_q, exc_q = _cluster_rows_discrete_ext(Q_L, max_groups=max_groups, min_per_group=min_per_group)
    if g_q is not None:
        return g_q
    if exc_q is not None and U_r.shape[1] > max_groups:
        warnings.warn(
            f"Detected {exc_q} discrete contrast arms (> max_groups={max_groups}); "
            "falling back to pooled dispersion. Pass explicit groups=... for group-specific dispersion.",
            UserWarning,
            stacklevel=3,
        )
    return None


def _resolve_groups_arg(
    groups: np.ndarray | str | None,
    X: np.ndarray,
    C: np.ndarray,
    c_huber: float,
) -> tuple[np.ndarray | None, bool, bool]:
    """Resolve user `groups` into (groups_eff, auto_inferred, explicit_pooled)."""
    if isinstance(groups, str):
        if groups == "pooled":
            return None, False, True
        raise ValueError(
            f"groups must be None, 'pooled', or a 1-D vector of group identifiers, got {groups!r}."
        )
    if groups is not None:
        return _validate_unit_ids(groups, "groups"), False, False
    if np.isfinite(c_huber):
        g_auto = _infer_discrete_contrast_groups(X, C)
        if g_auto is not None:
            return g_auto, True, False
    return None, False, False


@lru_cache(maxsize=2)
def _q2_c4_lut(use_native: bool) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Cached (128x48 NB + 128 Poisson) q2(mu, phi, c=4.0) LUT for continuous-heteroskedasticity audit."""
    n_mu, n_phi = 128, 48
    mu0 = math.log(1.0)
    mu1 = math.log(1e7)
    du = (n_mu - 1) / (mu1 - mu0)
    phi0 = math.log(1e-6)
    phi1 = math.log(50.0)
    dp = (n_phi - 1) / (phi1 - phi0)
    mu_grid = np.exp(mu0 + np.arange(n_mu, dtype=np.float64) / du)
    phi_grid = np.exp(phi0 + np.arange(n_phi, dtype=np.float64) / dp)
    if use_native:
        from .native_backend import nb_huber_moments_ext_native

        q2_2d = nb_huber_moments_ext_native(mu_grid[:, None], phi_grid[None, :], 4.0, need_r12=False)[2]
        q2_p0 = nb_huber_moments_ext_native(mu_grid, np.zeros_like(mu_grid), 4.0, need_r12=False)[2]
    else:
        q2_2d = _nb_huber_moments_ext_vec(mu_grid[:, None], phi_grid[None, :], 4.0)[2]
        q2_p0 = _nb_huber_moments_ext_vec(mu_grid, np.zeros_like(mu_grid), 4.0)[2]
    return q2_2d, q2_p0, mu0, du, phi0, dp


def _eval_q2_c4_fast(mue: np.ndarray, phie: np.ndarray, *, use_lut: bool) -> np.ndarray:
    """Evaluate q2(mu, phi, c=4.0) where mu >= 1.0 (0.0 elsewhere) using native/LUT fast paths."""
    from .native_backend import has_core_symbol, native_available, nb_huber_moments_ext_native

    use_nat = native_available() and has_core_symbol("quickmaffs_nb_huber_moments_ext_vec_c_f64")
    G_e, N = mue.shape
    out = np.zeros((G_e, N), dtype=np.float64)
    ge1 = mue >= 1.0
    if not np.any(ge1):
        return out

    if not use_lut:
        ph_b = np.broadcast_to(phie, (G_e, N))
        if use_nat:
            out[ge1] = nb_huber_moments_ext_native(mue[ge1], ph_b[ge1], 4.0, need_r12=False)[2]
        else:
            out[ge1] = _nb_huber_moments_ext_vec(mue[ge1], ph_b[ge1], 4.0)[2]
        return out

    q2_2d, q2_p0, mu0, du, phi0, dp = _q2_c4_lut(use_nat)
    n_mu, n_phi = q2_2d.shape
    phi_1d = (
        phie[:, 0]
        if phie.shape[1] == 1
        else (phie[:, 0] if bool(np.all(phie == phie[:, :1])) else None)
    )
    if phi_1d is not None:
        in_mu = ge1 & (mue <= 1e7)
        g_2d = (phi_1d >= 1e-6) & (phi_1d <= 50.0)
        g_p0 = phi_1d < 1e-6
        if np.any(g_2d):
            m_2d = in_mu[g_2d]
            u = (np.log(np.where(m_2d, mue[g_2d], 1.0)) - mu0) * du
            i = np.clip(u.astype(np.intp), 0, n_mu - 2)
            u -= i
            v = (np.log(phi_1d[g_2d]) - phi0) * dp
            j = np.clip(v.astype(np.intp), 0, n_phi - 2)
            v -= j
            jc = j[:, None]
            vc = v[:, None]
            q_lo = (1.0 - vc) * q2_2d[i, jc] + vc * q2_2d[i, jc + 1]
            q_hi = (1.0 - vc) * q2_2d[i + 1, jc] + vc * q2_2d[i + 1, jc + 1]
            out[g_2d] = np.where(m_2d, q_lo + u * (q_hi - q_lo), 0.0)
        if np.any(g_p0):
            m_p0 = in_mu[g_p0]
            u = (np.log(np.where(m_p0, mue[g_p0], 1.0)) - mu0) * du
            i = np.clip(u.astype(np.intp), 0, n_mu - 2)
            u -= i
            out[g_p0] = np.where(m_p0, q2_p0[i] + u * (q2_p0[i + 1] - q2_p0[i]), 0.0)
        rem = ge1 & (~(in_mu & (g_2d | g_p0)[:, None]))
        if np.any(rem):
            ph_b = np.broadcast_to(phi_1d[:, None], (G_e, N))
            if use_nat:
                out[rem] = nb_huber_moments_ext_native(mue[rem], ph_b[rem], 4.0, need_r12=False)[2]
            else:
                out[rem] = _nb_huber_moments_ext_vec(mue[rem], ph_b[rem], 4.0)[2]
        return out

    ph_b = np.broadcast_to(phie, (G_e, N))
    mu_v = mue[ge1]
    phi_v = ph_b[ge1]
    res = np.empty_like(mu_v)
    in_mu_v = mu_v <= 1e7
    in_2d = in_mu_v & (phi_v >= 1e-6) & (phi_v <= 50.0)
    in_p0 = in_mu_v & (phi_v < 1e-6)
    if np.any(in_2d):
        u = (np.log(mu_v[in_2d]) - mu0) * du
        v = (np.log(phi_v[in_2d]) - phi0) * dp
        i = np.clip(u.astype(np.intp), 0, n_mu - 2)
        j = np.clip(v.astype(np.intp), 0, n_phi - 2)
        u -= i
        v -= j
        om_u = 1.0 - u
        om_v = 1.0 - v
        res[in_2d] = (
            om_u * (om_v * q2_2d[i, j] + v * q2_2d[i, j + 1])
            + u * (om_v * q2_2d[i + 1, j] + v * q2_2d[i + 1, j + 1])
        )
    if np.any(in_p0):
        u = (np.log(mu_v[in_p0]) - mu0) * du
        i = np.clip(u.astype(np.intp), 0, n_mu - 2)
        u -= i
        res[in_p0] = q2_p0[i] + u * (q2_p0[i + 1] - q2_p0[i])
    rem_v = ~(in_2d | in_p0)
    if np.any(rem_v):
        if use_nat:
            res[rem_v] = nb_huber_moments_ext_native(mu_v[rem_v], phi_v[rem_v], 4.0, need_r12=False)[2]
        else:
            res[rem_v] = _nb_huber_moments_ext_vec(mu_v[rem_v], phi_v[rem_v], 4.0)[2]
    out[ge1] = res
    return out


def _warn_continuous_heteroskedasticity(
    Y: np.ndarray,
    mu: np.ndarray,
    phi_mat: np.ndarray,
    X: np.ndarray,
    C: np.ndarray,
    valid_gene: np.ndarray,
    converged: np.ndarray,
    c_huber: float,
) -> None:
    """Emit UserWarning if arm-quantile residual variance ratios diverge > 3x along a continuous contrast."""
    G, N = Y.shape
    if G == 0 or N < 6 or not np.isfinite(c_huber):
        return
    eval_mask = np.asarray(valid_gene, dtype=bool) & np.asarray(converged, dtype=bool)
    n_eval = int(np.sum(eval_mask))
    if n_eval == 0:
        return
    X_arr = np.asarray(X, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    # Apply shift- and scale-invariant design conditioning before SVD (matches fit_huber_nb_glm)
    X_c, _, imp = explicit_intercept(X_arr, C_arr[0].copy())
    C_c = C_arr.copy()
    if imp is not None:
        k_imp, u_imp = imp
        C_c[:, k_imp] = C_c @ u_imp
    const = np.flatnonzero((np.ptp(X_c, axis=0) == 0.0) & (X_c[0] != 0.0))
    if const.size:
        ic = int(const[0])
        sh = np.where(np.ptp(X_c, axis=0) > 0.0, np.min(X_c, axis=0), 0.0)
        X_c = X_c - sh
        C_c = C_c - C_c[:, ic : ic + 1] * (sh / X_c[0, ic])[None, :]
    col_sc = np.max(np.abs(X_c), axis=0)
    col_sc[col_sc == 0.0] = 1.0
    X_arr = X_c / col_sc
    C_arr = C_c / col_sc[None, :]

    U, d, Vt = np.linalg.svd(X_arr, full_matrices=False)
    keep = d > float(d.max(initial=0.0)) * max(X_arr.shape) * np.finfo(float).eps
    if not np.any(keep):
        return
    U_r, d_r, Vt_r = U[:, keep], d[keep], Vt[keep]
    c_norms = np.max(np.abs(C_arr), axis=1)
    nz = c_norms > 0.0
    if not np.any(nz):
        return
    C_eq = C_arr[nz] / c_norms[nz, None]
    L = U_r @ ((Vt_r @ C_eq.T) / d_r[:, None])
    Q_L, s_L, _ = np.linalg.svd(L, full_matrices=False)
    s_L_max = float(s_L.max(initial=0.0))
    if not (s_L_max > 0.0 and math.isfinite(s_L_max)):
        return
    Q_L = Q_L[:, s_L > 1e-10 * s_L_max]
    if Q_L.shape[1] == 0:
        return

    # Filter to well-expressed genes/cells (mu >= 1) and normalize clipped squared residuals
    # by their exact NB expectation q2(mu, phi; c=4) so constant dispersion across large mean
    # ranges yields ratio ~1.0 (zero false positives at low counts).
    mu_e = mu[eval_mask]
    expr = np.mean(mu_e, axis=1) >= 1.0
    idx_e = np.flatnonzero(eval_mask)[expr] if int(np.sum(expr)) >= 5 else np.flatnonzero(eval_mask)
    G_e = int(idx_e.size)
    use_lut = (G_e * N) > 4096
    phi_is_2d = phi_mat.ndim == 2
    norm_r2 = np.empty((G_e, N), dtype=np.float64)
    chunk_g = 2048
    for g0 in range(0, G_e, chunk_g):
        g1 = min(g0 + chunk_g, G_e)
        sl = idx_e[g0:g1]
        Ye_c = Y[sl]
        mue_c = np.maximum(mu[sl], 1e-6)
        phie_c = np.maximum(phi_mat[sl] if phi_is_2d else phi_mat[sl, None], 0.0)
        ve_c = mue_c + phie_c * mue_c * mue_c
        r2_c = np.minimum(((Ye_c - mue_c) ** 2) / np.maximum(ve_c, 1e-8), 16.0)
        eq2_c = _eval_q2_c4_fast(mue_c, phie_c, use_lut=use_lut)
        norm_r2[g0:g1] = np.where((mue_c >= 1.0) & (eq2_c >= 0.05), r2_c / np.maximum(eq2_c, 0.05), np.nan)

    cell_ok = np.sum(np.isfinite(norm_r2), axis=0) >= max(1, min(5, G_e))
    if int(np.sum(cell_ok)) < 6:
        return

    if Q_L.shape[1] == 1:
        w = Q_L[:, 0]
    else:
        # Strictly GL(q)-invariant direction in span(Q_L) aligned with residual variance variation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cell_med = np.nanmedian(norm_r2, axis=0)
        med_ok = float(np.nanmedian(cell_med[cell_ok]))
        v_obs = np.where(np.isfinite(cell_med), cell_med - med_ok, 0.0)
        w = Q_L @ (Q_L.T @ v_obs)
        if float(np.ptp(w[cell_ok])) <= 1e-12 * max(float(np.max(np.abs(w[cell_ok]))), 1.0):
            w = Q_L[:, 0]
    w_ok = w[cell_ok]
    if float(np.ptp(w_ok)) <= 1e-12 * max(float(np.max(np.abs(w_ok))), 1.0):
        return

    ok_idx = np.flatnonzero(cell_ok)
    n_ok = int(ok_idx.size)
    if n_ok >= 12:
        q_lo, q_hi = np.quantile(w_ok, [1.0 / 3.0, 2.0 / 3.0])
        lo_m = cell_ok & (w <= q_lo)
        hi_m = cell_ok & (w >= q_hi)
    else:
        med_w = float(np.median(w_ok))
        lo_m = cell_ok & (w <= med_w)
        hi_m = cell_ok & (w > med_w)
        if int(np.sum(hi_m)) < 3:
            order_ok = ok_idx[np.argsort(w_ok, kind="mergesort")]
            lo_m = np.zeros(N, dtype=bool)
            hi_m = np.zeros(N, dtype=bool)
            lo_m[order_ok[: n_ok // 2]] = True
            hi_m[order_ok[n_ok - n_ok // 2 :]] = True
    n_lo = int(np.sum(lo_m))
    n_hi = int(np.sum(hi_m))
    n_tail = min(n_lo, n_hi)
    if n_tail < 3 or (G_e < 5 and n_tail < 12):
        return

    nr_lo = norm_r2[:, lo_m]
    nr_hi = norm_r2[:, hi_m]
    fin_lo = np.isfinite(nr_lo)
    fin_hi = np.isfinite(nr_hi)
    cnt_lo = np.sum(fin_lo, axis=1)
    cnt_hi = np.sum(fin_hi, axis=1)
    g_ok = (cnt_lo >= 3) & (cnt_hi >= 3)
    if int(np.sum(g_ok)) < (5 if G_e >= 5 else 1):
        return
    v_lo = np.sum(np.where(fin_lo[g_ok], nr_lo[g_ok], 0.0), axis=1) / cnt_lo[g_ok]
    v_hi = np.sum(np.where(fin_hi[g_ok], nr_hi[g_ok], 0.0), axis=1) / cnt_hi[g_ok]
    med_lo = float(np.median(v_lo))
    med_hi = float(np.median(v_hi))
    ratio_dir = max(med_hi, med_lo) / max(min(med_hi, med_lo), 1e-6)
    ratio_diag = ratio_dir
    if n_tail >= 15:
        ratio_abs = float(
            np.median(np.maximum(v_hi, v_lo) / np.maximum(np.minimum(v_hi, v_lo), 1e-6))
        )
        ratio_diag = max(ratio_dir, ratio_abs)
    if math.isfinite(ratio_diag) and ratio_diag > 3.0:
        warnings.warn(
            f"Severe heteroskedasticity detected along continuous contrast "
            f"(arm-quantile residual variance ratio = {ratio_diag:.2f}x > 3.0x) with finite "
            f"c_huber={c_huber:g} and pooled dispersion. Huberized NB Stein centering can incur "
            f"mean bias under covariate-dependent dispersion; consider passing discrete `groups=` "
            f"bins or `c_huber=np.inf` for unclipped NB inference.",
            UserWarning,
            stacklevel=3,
        )


def _has_per_gene_exact_copies(
    Y: np.ndarray,
    O: np.ndarray,
    design_ids: np.ndarray,
    clusters: np.ndarray,
) -> bool:
    """Fast O(G * m_min log m_min) exact check for whether any valid gene has per-gene copies."""
    from ._nb_copies import _classes

    G, N = Y.shape
    if G == 0 or N == 0:
        return False
    freq_d = np.bincount(design_ids)
    # Pick the smallest design class with >= 2 samples as an instant necessary-condition filter.
    pos_d = np.flatnonzero(freq_d >= 2)
    if pos_d.size == 0:
        return False
    d0 = int(pos_d[int(np.argmin(freq_d[pos_d]))])
    idx0 = np.flatnonzero(design_ids == d0)

    # Exclude degenerate all-zero / single-cluster genes (those have no estimation effect on copies).
    _, cl_inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(cl_inv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(cl_inv[order])) + 1]
    nnz_cl = np.logical_or.reduceat(Y[:, order] > 0.0, starts, axis=1).sum(axis=1)
    valid = (nnz_cl >= 2) & np.all(np.isfinite(Y) & (Y >= 0.0) & np.isfinite(O), axis=1)
    cand = np.flatnonzero(valid)
    if cand.size == 0:
        return False

    # Necessary condition: in class d0, every distinct count value must repeat at least twice.
    y0 = np.sort(Y[cand][:, idx0], axis=1)
    eq_adj = y0[:, 1:] == y0[:, :-1]
    has_dup = np.empty_like(y0, dtype=bool)
    has_dup[:, 0] = eq_adj[:, 0]
    has_dup[:, -1] = eq_adj[:, -1]
    if y0.shape[1] > 2:
        has_dup[:, 1:-1] = eq_adj[:, :-1] | eq_adj[:, 1:]
    maybe = cand[np.all(has_dup, axis=1)]
    for g_i in maybe:
        ids_g = _classes((design_ids, O[g_i], Y[g_i]))
        if int(np.gcd.reduce(np.bincount(ids_g))) > 1:
            return True
    return False


def _check_cluster_design_leverage(
    X: np.ndarray,
    contrast: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    obs_w: np.ndarray | None = None,
) -> tuple[bool, float, float]:
    """Check cluster-level leverage max_p tr(H_pp)/rank_x and max_p eig_max(H_pp).

    Uses O(N) CSR cluster partitioning and exact low-rank m_p x m_p eigendecomposition
    when m_p < F (closed-form rank-1 for singleton m_p == 1), matching dense F x F
    eigh(S_p) to machine precision.

    Returns (not_dominated, max_eig_cl, max_tr_norm_cl).
    """
    N, F = X.shape
    w = np.ones(N, dtype=np.float64) if obs_w is None else np.asarray(obs_w, dtype=np.float64).reshape(-1)
    H = (X.T * w[None, :]) @ X
    H = 0.5 * (H + H.T)
    eig_h, U_h = np.linalg.eigh(H)
    d_max = float(np.max(eig_h)) if eig_h.size else 0.0
    if not (d_max > 1e-30 and math.isfinite(d_max)):
        return False, 1.0, 1.0
    pos = eig_h > 1e-12 * d_max
    inv_sq = np.where(pos, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    B_half = (U_h * inv_sq[None, :]) @ U_h.T
    v_w = B_half @ contrast
    v_norm2 = float(np.dot(v_w, v_w))
    if not (v_norm2 > 1e-30):
        return False, 1.0, 1.0

    X_Bh = X @ B_half
    x_v = X_Bh @ v_w
    order = np.argsort(cl_inv, kind="mergesort")
    sizes = np.bincount(cl_inv, minlength=P)
    starts = np.empty(P + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(sizes, out=starts[1:])

    max_eig = 0.0
    max_tr = 0.0
    not_dom = True
    thresh_vt2 = 1e-8 * v_norm2
    for p_idx in range(P):
        m_p = int(sizes[p_idx])
        if m_p == 0:
            continue
        idx = order[starts[p_idx] : starts[p_idx + 1]]
        wp = w[idx]
        if m_p == 1 and float(wp[0]) >= 0.0:
            w0 = float(wp[0])
            xb0 = X_Bh[idx[0]]
            n2 = float(np.dot(xb0, xb0))
            lam0 = w0 * n2
            xv0 = float(x_v[idx[0]])
            if lam0 > 1e-300 and n2 > 1e-300:
                vt2 = (xv0 * xv0) / n2
                coupled_pos = vt2 > thresh_vt2
                eig_p = lam0 if coupled_pos else 0.0
                cl_info = w0 * (xv0 * xv0)
                v_perp2 = max(v_norm2 - vt2, 0.0)
                n_c = (1 if coupled_pos else 0) + (1 if v_perp2 > thresh_vt2 else 0)
                tr_p = (lam0 if coupled_pos else 0.0) / float(max(n_c, 1))
            else:
                eig_p = 0.0
                tr_p = 0.0
                cl_info = 0.0
        elif m_p < F and bool(np.all(wp >= 0.0)):
            xb = X_Bh[idx]
            sq_w = np.sqrt(wp)
            Zp = sq_w[:, None] * xb
            Kp = Zp @ Zp.T
            Kp = 0.5 * (Kp + Kp.T)
            Kp[np.arange(m_p), np.arange(m_p)] = wp * np.sum(xb * xb, axis=1)
            lam, U = np.linalg.eigh(Kp)
            lam_max = float(lam[-1]) if lam.size else 0.0
            zv = sq_w * x_v[idx]
            cl_info = float(np.dot(wp, x_v[idx] ** 2))
            if lam_max > 1e-300:
                active = lam > max(1e-14 * lam_max, 1e-300)
                lam_a = lam[active]
                vt_a = (U[:, active].T @ zv) / np.sqrt(lam_a)
                vt2_a = vt_a * vt_a
                coupled_a = vt2_a > thresh_vt2
                eig_p = float(np.max(np.where(coupled_a, lam_a, 0.0))) if lam_a.size else 0.0
                v_perp2 = max(v_norm2 - float(np.sum(vt2_a)), 0.0)
                n_c = int(np.sum(coupled_a)) + (1 if v_perp2 > thresh_vt2 else 0)
                tr_p = float(np.sum(np.where(coupled_a, lam_a, 0.0))) / float(max(n_c, 1))
            else:
                eig_p = 0.0
                tr_p = 0.0
        else:
            xb = X_Bh[idx]
            Sp = (xb.T * wp[None, :]) @ xb
            Sp = 0.5 * (Sp + Sp.T)
            lam, Q = np.linalg.eigh(Sp)
            lam_pos = np.maximum(lam, 0.0)
            vt = Q.T @ v_w
            coupled = (vt * vt) > thresh_vt2
            eig_p = float(np.max(np.where(coupled, lam_pos, 0.0)))
            tr_p = float(np.sum(np.where(coupled, lam_pos, 0.0))) / float(max(int(np.sum(coupled)), 1))
            cl_info = float(np.sum(lam_pos * (vt * vt)))
        if eig_p > max_eig:
            max_eig = eig_p
        if tr_p > max_tr:
            max_tr = tr_p
        if eig_p > 0.99 and cl_info > 0.5 * v_norm2:
            not_dom = False
    return not_dom, max_eig, max_tr


def _within_cluster_contrast_info_ratio_from_grams(
    G_tot: np.ndarray,
    G_within: np.ndarray,
    C: np.ndarray,
) -> float:
    """Return max_{u in rowspace(C)\\{0}} I_within(u) / I_total(u) in [0, 1].

    Strictly GL(F)-invariant (design reparameterization), GL(q)-invariant (contrast
    basis transformation), and observation-copy invariant fraction of OLS Fisher
    information for the tested contrast subspace identifiable from within-cluster
    variation alone:
      - Purely between-cluster contrasts (even with correlated within-cluster
        nuisance covariates): 0.0.
      - Mixed paired + unpaired cohorts (e.g. TCGA 1T+1N paired + 1T unpaired): > 0.50.
      - Purely within-cluster designs: 1.0.
    """
    G_t = np.asarray(G_tot, dtype=np.float64)
    G_w = np.asarray(G_within, dtype=np.float64)
    if G_t.ndim != 2 or G_w.ndim != 2 or G_t.shape != G_w.shape or G_t.shape[0] != G_t.shape[1]:
        return 0.0
    F = int(G_t.shape[0])
    if F == 0:
        return 0.0
    G_t = 0.5 * (G_t + G_t.T)
    G_w = 0.5 * (G_w + G_w.T)
    C_arr = np.asarray(C, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, F)
    if (
        C_arr.shape[0] == 0
        or C_arr.shape[1] != F
        or not (np.all(np.isfinite(G_t)) and np.all(np.isfinite(G_w)) and np.all(np.isfinite(C_arr)))
    ):
        return 0.0

    # Diagonal equilibration guarantees GL(F) column-scaling invariance even on raw unscaled Grams
    diag_t = np.maximum(np.diag(G_t), 0.0)
    d_sc = np.sqrt(diag_t)
    nz_d = d_sc > 0.0
    if not np.any(nz_d):
        return 0.0
    idx_nz = np.flatnonzero(nz_d)
    inv_d = 1.0 / d_sc[idx_nz]
    G_t_eq = (G_t[np.ix_(idx_nz, idx_nz)] * inv_d[:, None]) * inv_d[None, :]
    G_t_eq = 0.5 * (G_t_eq + G_t_eq.T)
    G_w_eq = (G_w[np.ix_(idx_nz, idx_nz)] * inv_d[:, None]) * inv_d[None, :]
    G_w_eq = 0.5 * (G_w_eq + G_w_eq.T)

    eig_t, U_t = np.linalg.eigh(G_t_eq)
    t_max = float(np.max(eig_t)) if eig_t.size else 0.0
    if not (t_max > 0.0 and math.isfinite(t_max)):
        return 0.0
    pos_t = eig_t > 1e-12 * t_max
    if not np.any(pos_t):
        return 0.0
    W_t = U_t[:, pos_t] * (1.0 / np.sqrt(eig_t[pos_t]))[None, :]
    U_null = U_t[:, ~pos_t]

    # Row-normalize C before scaling to avoid underflow on extreme contrast norms (e.g. 1e-200)
    # and reject non-estimable rows with nonzero projection onto ker(G_tot).
    c_row_max = np.max(np.abs(C_arr), axis=1)
    est_cols: list[np.ndarray] = []
    for k in range(C_arr.shape[0]):
        rm = float(c_row_max[k])
        if not (rm > 0.0 and math.isfinite(rm)):
            continue
        ck = C_arr[k] / rm
        if np.any(~nz_d) and float(np.max(np.abs(ck[~nz_d]))) > 1e-12:
            continue
        ck_eq = ck[idx_nz] * inv_d
        ck_eq_max = float(np.max(np.abs(ck_eq)))
        if not (ck_eq_max > 0.0 and math.isfinite(ck_eq_max)):
            continue
        ck_eq = ck_eq / ck_eq_max
        if U_null.shape[1] > 0:
            n_proj = float(np.linalg.norm(U_null.T @ ck_eq))
            if n_proj > 1e-8 * float(np.linalg.norm(ck_eq)):
                continue
        c_wh_k = W_t.T @ ck_eq
        nrm_k = float(np.linalg.norm(c_wh_k))
        if nrm_k > 0.0 and math.isfinite(nrm_k):
            est_cols.append(c_wh_k / nrm_k)
    if not est_cols:
        return 0.0
    C_wh_n = np.column_stack(est_cols)
    U_c, s_c, _ = np.linalg.svd(C_wh_n, full_matrices=False)
    s_c_max = float(s_c.max(initial=0.0))
    if not (s_c_max > 0.0 and math.isfinite(s_c_max)):
        return 0.0
    eps_c = max(C_wh_n.shape) * float(np.finfo(np.float64).eps) * s_c_max
    C_u = U_c[:, s_c > eps_c]
    if C_u.shape[1] == 0:
        return 0.0

    M_W = W_t.T @ G_w_eq @ W_t
    M_W = 0.5 * (M_W + M_W.T)
    eig_w, V_w = np.linalg.eigh(M_W)
    pos_w = eig_w > 1e-12
    if not np.any(pos_w):
        return 0.0
    V_pos = V_w[:, pos_w]
    mu_pos = np.minimum(eig_w[pos_w], 1.0)

    proj_in = V_pos.T @ C_u
    perp = C_u - V_pos @ proj_in
    _, s_p, Vt_p = np.linalg.svd(perp, full_matrices=True)
    q_prime = int(C_u.shape[1])
    s_full = np.zeros(q_prime, dtype=np.float64)
    s_full[: s_p.size] = s_p
    in_mask = s_full <= 1e-6
    if not np.any(in_mask):
        return 0.0
    V_0 = Vt_p[in_mask].T
    P_in = proj_in @ V_0
    V_rel = (P_in.T * (1.0 / mu_pos)[None, :]) @ P_in
    V_rel = 0.5 * (V_rel + V_rel.T)
    min_v = float(np.min(np.linalg.eigvalsh(V_rel)))
    if not (min_v > 0.0 and math.isfinite(min_v)):
        return 0.0
    return float(min(1.0, max(0.0, 1.0 / min_v)))


def _estimate_working_exchangeable_weights(
    Y: np.ndarray,
    X: np.ndarray,
    O: np.ndarray,
    contrast: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    cl_sizes: np.ndarray,
    c_huber: float,
    huber_moments,
) -> tuple[float, np.ndarray | None]:
    """Estimate donor-equalized ICC rho_hat and working-exchangeable cluster weights w_p = 1/(1+(n_p-1)*rho_hat).

    Called only when cluster sizes are imbalanced (max(n_p)/min(n_p) > 1.5) and P < N.
    Returns (rho_hat, w_cell_normalized_mean_1) or (0.0, None) if rho_hat induces negligible reweighting.
    """
    G, N = Y.shape
    F = X.shape[1]
    if G == 0 or P < 2 or P >= N or (N - P) < 2 or int(np.sum(cl_sizes >= 2)) < 2:
        return 0.0, None

    order = np.argsort(cl_inv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(cl_inv[order])) + 1]
    nnz_cl = np.logical_or.reduceat(Y[:, order] > 0.0, starts, axis=1).sum(axis=1)
    valid = (nnz_cl >= 2) & np.all(np.isfinite(Y) & (Y >= 0.0) & np.isfinite(O), axis=1)
    idx_v = np.flatnonzero(valid)
    if idx_v.size == 0:
        return 0.0, None

    # Process all valid genes in bounded-RAM 2000-gene chunks (exact, 100% gene-permutation invariant)
    n_valid = int(idx_v.size)
    cl_sizes_f = cl_sizes.astype(np.float64)
    w_pilot = 1.0 / cl_sizes_f[cl_inv]
    w_pilot = w_pilot / float(np.mean(w_pilot))

    # Work in reparameterized orthonormal design basis for numerical stability (supports 1-D or 2-D C)
    C_in_p = np.asarray(contrast, dtype=np.float64)
    if C_in_p.ndim == 1:
        C_w = C_in_p.reshape(1, -1).copy()
    else:
        C_w = C_in_p.copy()
    X_w, _, imp_p = explicit_intercept(X, C_w[0].copy() if C_w.shape[0] > 0 else np.zeros(F))
    if imp_p is not None:
        k_ip, u_ip = imp_p
        C_w[:, k_ip] = C_w @ u_ip
    const = np.flatnonzero((np.ptp(X_w, axis=0) == 0) & (X_w[0] != 0))
    if const.size:
        ic = const[0]
        sh = np.where(np.ptp(X_w, axis=0) > 0, np.min(X_w, axis=0), 0.0)
        X_w = X_w - sh
        C_w = C_w - C_w[:, ic : ic + 1] * (sh / X_w[0, ic])[None, :]
    cs = np.max(np.abs(X_w), axis=0)
    cs[cs == 0.0] = 1.0
    X_w = X_w / cs
    C_w = C_w / cs[None, :]
    Q_x, tf_x = predictor_basis(X_w)
    C_q = C_w @ tf_x

    h_w = _mallows_leverage_weights(Q_x)
    w_eff = w_pilot * h_w
    diag_idx = np.arange(F)
    QQ_flat = np.ascontiguousarray((Q_x[:, :, None] * Q_x[:, None, :]).reshape(N, F * F))
    _hm_cols_p = getattr(huber_moments, "eval_cols", None)
    XtWX = (Q_x.T * w_pilot[None, :]) @ Q_x
    XtWX[diag_idx, diag_idx] += 1e-10
    XtWX_inv = np.linalg.pinv(XtWX)

    X_cl = np.add.reduceat(Q_x[order], starts, axis=0) / cl_sizes_f[:, None]  # (P, F)
    U_c, s_c, _ = np.linalg.svd(X_cl, full_matrices=False)
    rank_c = int(np.count_nonzero(s_c > max(X_cl.shape) * np.finfo(float).eps * float(s_c.max(initial=0.0))))
    U_r = U_c[:, :rank_c] if P > rank_c else None
    if U_r is not None:
        # Scalar w_p = 1/(1+(n_p-1)*rho) is exact GLS only for between-cluster contrasts;
        # on within-cluster / paired designs (e.g. TCGA 1T+1N paired + 1T unpaired),
        # positive random-intercept ICC increases within-cluster precision (1/(1-rho))
        # rather than decreasing it, so scalar downweighting has the wrong sign of rho.
        Q_W = Q_x - X_cl[cl_inv]
        if _within_cluster_contrast_info_ratio_from_grams(Q_x.T @ Q_x, Q_W.T @ Q_W, C_q) > 0.05:
            return 0.0, None
    c_inv_n = float(np.sum((1.0 - np.sum(U_r * U_r, axis=1)) / cl_sizes_f)) if U_r is not None else 0.0

    Z_orth_dirs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    if P <= rank_c:
        U_q, d_q, Vt_q = np.linalg.svd(Q_x, full_matrices=False)
        kq = d_q > float(d_q.max(initial=0.0)) * max(Q_x.shape) * np.finfo(float).eps
        c_row_max = np.max(np.abs(C_q), axis=1)
        c_nz = c_row_max > 0.0
        if np.any(kq) and np.any(c_nz):
            C_eq = C_q[c_nz] / c_row_max[c_nz, None]
            Z_raw = U_q[:, kq] @ ((Vt_q[kq] @ C_eq.T) / d_q[kq, None])
            Z_cl_mean = np.add.reduceat(Z_raw[order], starts, axis=0) / cl_sizes_f[:, None]
            Z_cent = Z_raw - Z_cl_mean[cl_inv]
            U_z, s_z, _ = np.linalg.svd(Z_cent, full_matrices=False)
            s_z_max = float(s_z.max(initial=0.0))
            if s_z_max > 0.0 and math.isfinite(s_z_max):
                kz = s_z > 1e-10 * s_z_max
                Z_orth = U_z[:, kz]
                for j_z in range(Z_orth.shape[1]):
                    zc = Z_orth[:, j_z]
                    z2_cl = np.add.reduceat((zc * zc)[order], starts)
                    z2_max = float(np.max(z2_cl))
                    if not (z2_max > 0.0 and math.isfinite(z2_max)):
                        continue
                    act_p = z2_cl > 1e-12 * z2_max
                    if int(np.sum(act_p)) < 2:
                        continue
                    inv_z2_mean = float(np.mean(1.0 / z2_cl[act_p]))
                    mean_z2_cell = float(np.mean(z2_cl[act_p] / cl_sizes_f[act_p]))
                    Z_orth_dirs.append((zc, act_p, z2_cl[act_p], inv_z2_mean, mean_z2_cell))

    sum_sw2 = 0.0
    sum_tau2_int = 0.0
    sum_tau2_dirs = np.zeros(len(Z_orth_dirs), dtype=np.float64)
    multi_cl = (cl_sizes_f[cl_inv] > 1.0)[None, :]
    chunk_g = 2000
    for c0 in range(0, n_valid, chunk_g):
        sub_idx = idx_v[c0 : c0 + chunk_g]
        Yv = np.maximum(Y[sub_idx], 0.0)
        Ov = O[sub_idx]
        o_row_same = bool(np.all(Ov == Ov[:1]))
        u_first_p = u_inv_p = None
        if o_row_same and N >= 16:
            key_p = np.column_stack([Q_x, Ov[0]])
            _, u_first_p_cand, u_inv_p_cand = np.unique(key_p, axis=0, return_index=True, return_inverse=True)
            if u_first_p_cand.size <= N // 4:
                u_first_p, u_inv_p = u_first_p_cand, u_inv_p_cand

        log_y = np.log(Yv + 0.5) - Ov
        bv = ((log_y * w_pilot[None, :]) @ Q_x) @ XtWX_inv.T
        for _ in range(3):
            mu_v = np.exp(np.clip(Ov + bv @ Q_x.T, -20.0, 40.0))
            if np.isfinite(c_huber):
                PHI_WS = 0.2
                v_ws = mu_v + PHI_WS * mu_v * mu_v
                sd_ws = np.sqrt(v_ws)
                if u_first_p is not None:
                    mu_u = mu_v[:, u_first_p]
                    if _hm_cols_p is not None:
                        a_u, m_u = _hm_cols_p(mu_u, PHI_WS, c_huber, (0, 1))
                    else:
                        a_u, m_u = huber_moments(mu_u, np.full_like(mu_u, PHI_WS), c_huber)[:2]
                    a_ws = a_u[:, u_inv_p]
                    m_ws = m_u[:, u_inv_p]
                elif _hm_cols_p is not None:
                    a_ws, m_ws = _hm_cols_p(mu_v, PHI_WS, c_huber, (0, 1))
                else:
                    a_ws, m_ws = huber_moments(mu_v, np.full_like(mu_v, PHI_WS), c_huber)[:2]
                psi_ws = np.clip((Yv - mu_v) / sd_ws, -c_huber, c_huber) - a_ws
                grad = (w_eff[None, :] * (mu_v / sd_ws) * psi_ws) @ Q_x
                bw_ws = w_eff[None, :] * (mu_v * mu_v / v_ws) * np.maximum(m_ws, 1e-8)
            else:
                inv_fac = w_eff[None, :] / (1.0 + 0.1 * mu_v)
                grad = ((Yv - mu_v) * inv_fac) @ Q_x
                bw_ws = mu_v * inv_fac
            H = (bw_ws @ QQ_flat).reshape(-1, F, F)
            H[:, diag_idx, diag_idx] += 1e-6
            try:
                delta = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                delta = np.array([np.linalg.lstsq(H[k], grad[k], rcond=None)[0] for k in range(len(sub_idx))])
            max_step = np.max(np.abs(delta @ Q_x.T), axis=1, keepdims=True)
            bv = bv + delta * np.minimum(1.0, 2.0 / np.maximum(max_step, 1e-12))

        mu_p = np.exp(np.clip(Ov + bv @ Q_x.T, -20.0, 40.0))

        # Exact within-cluster MoM dispersion (unbiased even when fitted means vary within a donor)
        mu_sum_cl = np.add.reduceat(mu_p[:, order], starts, axis=1)
        y_sum_cl = np.add.reduceat(Yv[:, order], starts, axis=1)
        ratio_cl = np.where(mu_sum_cl > 1e-12, y_sum_cl / np.maximum(mu_sum_cl, 1e-12), 1.0)
        mu_adj = mu_p * ratio_cl[:, cl_inv]
        p_cell = np.where(
            mu_sum_cl[:, cl_inv] > 1e-12,
            mu_p / np.maximum(mu_sum_cl[:, cl_inv], 1e-12),
            1.0 / cl_sizes_f[None, cl_inv],
        )
        mu_adj_sq = mu_adj * mu_adj
        mu_adj_sq_sum = np.add.reduceat(mu_adj_sq[:, order], starts, axis=1)
        pois_exp = np.where(multi_cl, mu_adj * (1.0 - p_cell), 0.0)
        phi_coeff = np.where(
            multi_cl,
            (1.0 - 2.0 * p_cell) * mu_adj_sq + (p_cell * p_cell) * mu_adj_sq_sum[:, cl_inv],
            0.0,
        )
        num_phi = np.sum((Yv - mu_adj) ** 2 - pois_exp, axis=1)
        den_phi = np.maximum(np.sum(phi_coeff, axis=1), 1e-6)
        phi_w = np.clip(num_phi / den_phi, 1e-3, 10.0)

        r_p = np.clip((Yv - mu_p) / np.sqrt(mu_p + phi_w[:, None] * mu_p * mu_p), -3.5, 3.5)
        cl_means = np.add.reduceat(r_p[:, order], starts, axis=1) / cl_sizes_f[None, :]
        sigma2_w = np.sum((r_p - cl_means[:, cl_inv]) ** 2, axis=1) / float(N - P)
        sum_sw2 += float(np.sum(sigma2_w))

        if U_r is not None:
            resid_cl = cl_means - (cl_means @ U_r) @ U_r.T
            between_ss = np.sum(resid_cl * resid_cl, axis=1)
            sum_tau2_int += float(np.sum((between_ss - sigma2_w * c_inv_n) / float(P - rank_c)))
        elif Z_orth_dirs:
            for d_i, (zc, act_p, z2_act, inv_z2_mean, _) in enumerate(Z_orth_dirs):
                zr_cl = np.add.reduceat((r_p * zc[None, :])[:, order], starts, axis=1)
                delta_cl = zr_cl[:, act_p] / z2_act[None, :]
                var_delta = np.var(delta_cl, axis=1, ddof=1)
                sum_tau2_dirs[d_i] += float(np.sum(var_delta - sigma2_w * inv_z2_mean))

    rho_hat = 0.0
    sw2 = sum_sw2 / float(n_valid)
    if U_r is not None:
        tau2 = max(sum_tau2_int / float(n_valid), 0.0)
        denom = tau2 + sw2
        if denom > 1e-12:
            rho_hat = float(np.clip(tau2 / denom, 0.0, 1.0))
    elif Z_orth_dirs:
        tau_var_tot = 0.0
        for d_i, (_, _, _, _, mean_z2_cell) in enumerate(Z_orth_dirs):
            tau2_sl = max(sum_tau2_dirs[d_i] / float(n_valid), 0.0)
            tau_var_tot += tau2_sl * mean_z2_cell
        if tau_var_tot > 0.0:
            tau_avg = tau_var_tot / float(len(Z_orth_dirs))
            denom_sl = tau_avg + sw2
            if denom_sl > 1e-12:
                rho_hat = float(np.clip(tau_avg / denom_sl, 0.0, 1.0))

    if not (math.isfinite(rho_hat) and rho_hat > 1e-4):
        return 0.0, None
    w_per_cl = 1.0 / (1.0 + (cl_sizes_f - 1.0) * rho_hat)
    if float(np.max(w_per_cl) / np.min(w_per_cl)) <= 1.05:
        return 0.0, None
    w_cell = w_per_cl[cl_inv]
    w_cell = w_cell / float(np.mean(w_cell))
    return rho_hat, w_cell


def _detach_large_origin(
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Nilpotent origin detachment for design columns with huge common offsets.

    Whenever ``1_N = X @ u`` (via power-of-2 column-equilibrated ``intercept_weights``),
    identifies columns ``j`` with ``|u_j * X_{0,j}| <= 1e-12`` and
    ``|X_{0,j}| > 1e6 * max_i |X_{i,j} - X_{0,j}| > 0``, sets ``s_j = X_{0,j}`` on
    those columns (0 elsewhere) and zeroes ``u`` on shifted columns so
    ``u @ s == 0`` identically and ``(I - u s^T)^{-1} = I + u s^T`` is exact.

    Returns ``(X_sh, s, u)`` where ``X_sh = X - 1_N @ s^T``, or ``None`` when no
    column requires detachment (near-zero overhead on normal designs).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        return None
    n, f = X_arr.shape
    if n < 2 or f < 2 or not bool(np.all(np.isfinite(X_arr))):
        return None

    col_peak = np.max(np.abs(X_arr), axis=0)
    _, exp_col = np.frexp(col_peak)
    Xs = np.ldexp(X_arr, -exp_col)
    x0_s = Xs[0]
    peak_diff_s = np.max(np.abs(Xs - x0_s), axis=0)
    cand_mask = (peak_diff_s > 0.0) & (np.abs(x0_s) > 1e6 * peak_diff_s)
    if not bool(np.any(cand_mask)):
        return None

    u_s = intercept_weights(Xs)
    if u_s is None:
        return None
    u_s = np.asarray(u_s, dtype=np.float64).reshape(-1)
    if u_s.shape != (f,) or not bool(np.all(np.isfinite(u_s))):
        return None

    shift_mask = cand_mask & (np.abs(u_s * x0_s) <= 1e-12) & (np.abs(u_s) <= 1e-12)
    if not bool(np.any(shift_mask)):
        return None

    u_s_clean = np.where(shift_mask, 0.0, u_s)
    err_s = float(np.max(np.abs(Xs @ u_s_clean - 1.0)))
    if not (math.isfinite(err_s) and err_s <= 1e-10):
        return None

    u_clean = np.ldexp(u_s_clean, -exp_col)
    if not bool(np.all(np.isfinite(u_clean))):
        return None
    err_u = float(np.max(np.abs(X_arr @ u_clean - 1.0)))
    if not (math.isfinite(err_u) and err_u <= 1e-10):
        return None

    x0 = X_arr[0]
    s = np.where(shift_mask, x0, 0.0)
    X_sh = X_arr.copy()
    X_sh[:, shift_mask] = X_arr[:, shift_mask] - x0[shift_mask]
    if not bool(np.all(np.isfinite(X_sh))):
        return None
    return X_sh, s, u_clean


def _shift_contrast_for_origin(
    c: np.ndarray,
    s: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Transform 1-D (F,) or 2-D (Q, F) contrast under origin detachment X_sh = X - 1 s^T.

    Snaps cancellation-noise inner products ``|c @ u| <= 1e-12 * (|c| @ |u|)`` to exact 0.0
    before subtracting ``(c @ u) * s`` so binary64 rounding in scaled indicators (e.g.
    ``1 - 49 * (1/49) = 1.11e-16``) is never amplified by huge ``s``.
    """
    c_arr = np.asarray(c, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64).reshape(-1)
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    if c_arr.ndim == 1:
        cu = float(np.dot(c_arr, u_arr))
        cu_abs = float(np.dot(np.abs(c_arr), np.abs(u_arr)))
        if abs(cu) <= 1e-14 * cu_abs:
            cu = 0.0
        return c_arr - cu * s_arr
    cu = c_arr @ u_arr
    cu_abs = np.abs(c_arr) @ np.abs(u_arr)
    cu = np.where(np.abs(cu) <= 1e-14 * cu_abs, 0.0, cu)
    return c_arr - cu[:, None] * s_arr[None, :]


def _restore_origin_shifted_beta(
    beta_sh: np.ndarray,
    s_orig: np.ndarray,
    u_orig: np.ndarray,
    X_sh: np.ndarray,
) -> np.ndarray:
    """Restore user-facing minimum-norm beta from origin-detached beta_sh."""
    b_sh = np.asarray(beta_sh, dtype=np.float64)
    g_cnt, f = b_sh.shape
    if g_cnt == 0:
        return b_sh.copy()

    fin_rows = np.all(np.isfinite(b_sh), axis=1)
    beta_out = np.full((g_cnt, f), np.nan, dtype=np.float64)
    if not bool(np.any(fin_rows)):
        return beta_out

    b_fin = b_sh[fin_rows]

    # Detect ker(X_sh) in well-conditioned origin-detached coordinates so huge origins never
    # corrupt rank detection or cause catastrophic cancellation in -(beta @ s) * u.
    sc0 = np.max(np.abs(X_sh), axis=0)
    _, exp0 = np.frexp(sc0)
    Xs = np.ldexp(X_sh, -exp0)
    X_e, _, imp = explicit_intercept(Xs, np.zeros(f, dtype=np.float64))
    const = np.flatnonzero((np.ptp(X_e, axis=0) == 0.0) & (X_e[0] != 0.0))
    if const.size:
        ic = int(const[0])
        sh_e = np.where(np.ptp(X_e, axis=0) > 0.0, np.min(X_e, axis=0), 0.0)
        X_e = X_e - sh_e
        ic_vec = np.zeros(f, dtype=np.float64)
        ic_vec[ic] = 1.0 / float(X_e[0, ic])
    else:
        sh_e = np.zeros(f, dtype=np.float64)
        ic_vec = np.zeros(f, dtype=np.float64)
    sc_e = np.max(np.abs(X_e), axis=0)
    _, exp_e = np.frexp(sc_e)
    X_eq = np.ldexp(X_e, -exp_e)
    sc_e_pow2 = np.where(sc_e > 0.0, np.ldexp(1.0, exp_e), 1.0)
    drop_e, _, null_e = reduce_observed_design(
        X_eq, np.zeros(f, dtype=np.float64), sc_e_pow2, sh_e, ic_vec
    )
    w_nulls: list[np.ndarray] = []
    if null_e.shape[1] > 0:
        keep_e = np.setdiff1d(np.arange(f), drop_e)
        Xs_keep = Xs[:, keep_e] if keep_e.size > 0 else None
        for col_idx in range(null_e.shape[1]):
            w = null_e[:, col_idx].astype(np.float64, copy=True)
            if imp is not None:
                k_imp, u_imp = imp
                lv = float(w[k_imp])
                w[k_imp] = 0.0
                w = w + lv * u_imp
            if Xs_keep is not None:
                for _ in range(2):
                    r_w = Xs @ w
                    if float(np.max(np.abs(r_w))) == 0.0:
                        break
                    dw = np.linalg.lstsq(Xs_keep, r_w, rcond=None)[0]
                    w[keep_e] -= dw
            w_abs_max = float(np.max(np.abs(w)))
            if not (w_abs_max > 0.0 and math.isfinite(w_abs_max)):
                continue
            # Clean pure MGS rounding dust in Xs coordinates only when it does not worsen ||Xs @ w||.
            tiny_w = (w != 0.0) & (np.abs(w) <= 1e-12 * w_abs_max)
            if bool(np.any(tiny_w)):
                w_cand = np.where(tiny_w, 0.0, w)
                r_orig = float(np.max(np.abs(Xs @ w)))
                r_cand = float(np.max(np.abs(Xs @ w_cand)))
                if r_cand <= 2.0 * r_orig + 1e-15 * float(np.linalg.norm(w_cand)):
                    w = w_cand
            nz_w = w != 0.0
            if not bool(np.any(nz_w)):
                continue
            e_ref0 = int(np.min(exp0[nz_w]))
            w = np.ldexp(w, -(exp0 - e_ref0))
            w_peak = float(np.max(np.abs(w)))
            if not (w_peak > 0.0 and math.isfinite(w_peak)):
                continue
            w = w / w_peak
            for _ in range(2):
                for nw in w_nulls:
                    w = w - float(np.dot(nw, w)) * nw
            w_p2 = float(np.max(np.abs(w)))
            if not (w_p2 > 0.0 and math.isfinite(w_p2)):
                continue
            w_sc = w / w_p2
            w_n = float(np.linalg.norm(w_sc))
            if w_n > 0.0 and math.isfinite(w_n):
                w_nulls.append(w_sc / w_n)

    if w_nulls:
        V_sh = np.column_stack(w_nulls)
        s_peak = float(np.max(np.abs(s_orig)))
        s_unit = (s_orig / s_peak) if (s_peak > 0.0 and math.isfinite(s_peak)) else np.zeros(f, dtype=np.float64)
        s_u_norm = float(np.linalg.norm(s_unit))
        g_u = V_sh.T @ s_unit
        g_u_norm = float(np.linalg.norm(g_u))
        if s_u_norm > 0.0 and g_u_norm > 1e-2 * s_u_norm:
            # Eliminate beta @ s inside ker(X_sh) BEFORE forming -(beta @ s) * u so
            # O(1) intercept bits are never quantized against huge s (~1e15).
            q_g = g_u / g_u_norm
            v_g = V_sh @ q_g
            beta_1 = b_fin.copy()
            for _ in range(2):
                delta_a = -(beta_1 @ s_unit) / g_u_norm
                beta_1 = beta_1 + delta_a[:, None] * v_g[None, :]
            V_p0: np.ndarray | None = None
            if V_sh.shape[1] > 1:
                _, _, vt_g = np.linalg.svd(q_g[None, :], full_matrices=True)
                V_perp = V_sh @ vt_g[1:].T
                A_p = s_unit[:, None] * V_perp
                U_p, sv_p, Vt_p = np.linalg.svd(A_p, full_matrices=True)
                k_s = int(np.count_nonzero(sv_p > 1e-2 * max(s_u_norm, 1.0)))
                if k_s > 0:
                    V_ps = V_perp @ Vt_p[:k_s].T
                    U_ps = U_p[:, :k_s]
                    inv_sv = 1.0 / sv_p[:k_s]
                    for _ in range(2):
                        rhs_s = beta_1 * s_unit[None, :]
                        a_p = -((rhs_s @ U_ps) * inv_sv[None, :])
                        beta_1 = beta_1 + a_p @ V_ps.T
                    # Re-zero beta_1 @ s_unit after V_ps update (v_g is orthogonal to V_ps).
                    delta_a = -(beta_1 @ s_unit) / g_u_norm
                    beta_1 = beta_1 + delta_a[:, None] * v_g[None, :]
                if k_s < V_perp.shape[1]:
                    V_p0 = V_perp @ Vt_p[k_s:].T
            b_rest = beta_1 - (beta_1 @ s_orig)[:, None] * u_orig[None, :]
            if V_p0 is not None:
                b_rest = b_rest - (b_rest @ V_p0) @ V_p0.T
        else:
            # s is orthogonal to ker(X_sh), so ker(X_orig) == ker(X_sh) == span(V_sh).
            b_rest = b_fin - (b_fin @ s_orig)[:, None] * u_orig[None, :]
            b_rest = b_rest - (b_rest @ V_sh) @ V_sh.T
    else:
        b_rest = b_fin - (b_fin @ s_orig)[:, None] * u_orig[None, :]

    beta_out[fin_rows] = b_rest
    return beta_out


def fit_huber_nb_glm(
    counts: np.ndarray,
    X: np.ndarray,
    log_offset: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | str | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    max_iter: int = 50,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    backend: str = "auto",
    n_threads: int = 0,
    return_fitted: bool = False,
    fast_moments: bool | None = None,
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
    _icc_contrasts: np.ndarray | None = None,
    _origin_detached: bool = False,
    _tier_pilot: tuple[float, np.ndarray | None] | None = None,
) -> dict[str, np.ndarray]:
    """Fit a Huberized NB GLM with CR2/HC2 sandwich inference.

    Explicit fast_moments selects the same grid interpolation or exact moments
    on every backend. The default retains native interpolation and exact Python moments.
    When `groups=None` and `c_huber` is finite, discrete factor/treatment arms implied by
    `(X, contrast)` (2..32 levels with >= 3 samples/group) are automatically detected for
    group-specific dispersion estimation; pass `groups="pooled"` to force legacy pooled
    dispersion.
    `eb_mode="upward_safe"` (default) applies upward-only Smyth EB variance stabilization
    safe under heteroskedastic/outlier designs; `eb_mode="two_sided"` enables opt-in
    symmetric Smyth EB shrinkage for clean homogeneous small-sample designs;
    `eb_mode="robust_two_sided"` enables Phipson–Smyth (2016) robust empirical Bayes
    shrinkage with winsorized prior ``(d0, s0^2)``, gene-specific outlier-protected
    ``df_prior[g]``, and leverage-adjusted Huber cutoff;
    `eb_mode="matrix_eb"` enables opt-in Inverse-Wishart Matrix-EB-CR2 moderation
    with donor-eigenvalue effective-rank capping and smooth upper-tail outlier attenuation.
    `allow_underdispersion=False` (default) enforces the Poisson variance floor appropriate
    for sequencing reads; set `allow_underdispersion=True` only for genuinely sub-Poisson
    count modalities such as DDA proteomics spectral counts.
    """
    if eb_mode not in ("upward_safe", "two_sided", "robust_two_sided", "matrix_eb"):
        raise ValueError(
            f"eb_mode must be 'upward_safe', 'two_sided', 'robust_two_sided', or 'matrix_eb', got {eb_mode!r}."
        )
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)

    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Design matrix X must contain only finite values (no NaN or Inf).")
    if not np.all(np.isfinite(c_arr)):
        raise ValueError("contrast must contain only finite values (no NaN or Inf).")

    if isinstance(groups, str):
        if groups != "pooled":
            raise ValueError(
                f"groups must be None, 'pooled', or a 1-D vector of group identifiers, got {groups!r}."
            )
        groups_in_val = None
    elif groups is not None:
        groups_in_val = _validate_unit_ids(groups, "groups")
    else:
        groups_in_val = None
    if clusters is not None:
        clusters = _validate_unit_ids(clusters, "clusters")

    Y_arr = np.asarray(counts, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[1] == 0 or X_arr.ndim != 2 or X_arr.shape[1] == 0:
        raise ValueError("The design requires at least one sample and one coefficient.")
    G_in, N_in = Y_arr.shape
    F_in = X_arr.shape[1]
    if X_arr.shape != (N_in, F_in) or c_arr.shape != (F_in,):
        raise ValueError("The design and contrast must match counts.")
    for name, labels in (("groups", groups_in_val), ("clusters", clusters)):
        if labels is not None and np.shape(labels) != (N_in,):
            raise ValueError(f"{name} must have shape ({N_in},).")
    off_in = np.asarray(log_offset, dtype=np.float64)
    if off_in.shape not in ((N_in,), (G_in, N_in)):
        raise ValueError("Offsets must match counts or have one value per sample.")

    if backend not in ("auto", "native", "cpp", "python"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'native', 'cpp', or 'python'.")

    if eb_mode == "robust_two_sided":
        res = run_robust_eb_multicontrast(
            Y_arr, X_arr, c_arr, off_in, groups=groups, clusters=clusters,
            c_huber=c_huber, use_sample_weights=use_sample_weights, max_iter=max_iter,
            tol=tol, eb_small_n_threshold=eb_small_n_threshold, backend=backend,
            n_threads=n_threads, fast_moments=fast_moments, allow_underdispersion=allow_underdispersion,
        )["fit"]
        if return_fitted:
            beta = res["beta"]
            x_fit = X_arr
            if "_origin_shift" in res:
                shift, _, beta = res["_origin_shift"]
                x_fit = X_arr - shift
            res["mu"] = np.exp(np.clip(off_in + beta @ x_fit.T, -20., 40.))
            group_ids = res.get("groups_effective")
            if group_ids is None:
                group_ids = np.zeros(N_in, dtype=int)
            res["phi_mat"] = res["phi_group"][:, group_ids]
        return res

    if not _origin_detached:
        det = _detach_large_origin(X_arr)
        if det is not None:
            X_sh, s_orig, u_orig = det
            c_sh = _shift_contrast_for_origin(c_arr, s_orig, u_orig)
            icc_sh = _icc_contrasts
            icc_ok = True
            if _icc_contrasts is not None:
                icc_arr = np.asarray(_icc_contrasts, dtype=np.float64)
                if (icc_arr.ndim == 1 and icc_arr.shape[0] == F_in) or (
                    icc_arr.ndim == 2 and icc_arr.shape[1] == F_in
                ):
                    icc_sh = _shift_contrast_for_origin(icc_arr, s_orig, u_orig)
                icc_ok = bool(np.all(np.isfinite(icc_sh)))
            if bool(np.all(np.isfinite(c_sh))) and icc_ok:
                res = fit_huber_nb_glm(
                    counts=Y_arr,
                    X=X_sh,
                    log_offset=off_in,
                    contrast=c_sh,
                    groups=groups,
                    clusters=clusters,
                    c_huber=c_huber,
                    use_sample_weights=use_sample_weights,
                    max_iter=max_iter,
                    tol=tol,
                    eb_small_n_threshold=eb_small_n_threshold,
                    backend=backend,
                    n_threads=n_threads,
                    return_fitted=return_fitted,
                    fast_moments=fast_moments,
                    eb_mode=eb_mode,
                    allow_underdispersion=allow_underdispersion,
                    _icc_contrasts=icc_sh,
                    _origin_detached=True,
                )
                beta_sh = np.asarray(res["beta"], dtype=np.float64).copy()
                res["_origin_shift"] = (s_orig, u_orig, beta_sh)
                res["beta"] = _restore_origin_shifted_beta(beta_sh, s_orig, u_orig, X_sh)
                return res

    # Exact compaction of finite all-zero rows guarantees strict bit-for-bit invariance
    # (even under OpenMP multi-threading) and avoids wasted work on sparse count panels.
    if G_in > 0:
        off_fin_row = (
            np.full(G_in, bool(np.all(np.isfinite(off_in))), dtype=bool)
            if off_in.ndim == 1
            else np.all(np.isfinite(off_in), axis=1)
        )
        finite_zero = off_fin_row & np.all(Y_arr == 0.0, axis=1)
        n_fzero = int(np.sum(finite_zero))
        if 0 < n_fzero < G_in:
            keep_g = np.flatnonzero(~finite_zero)
            off_sub = off_in if off_in.ndim == 1 else np.ascontiguousarray(off_in[keep_g])
            sub = fit_huber_nb_glm(
                counts=np.ascontiguousarray(Y_arr[keep_g]),
                X=X_arr,
                log_offset=off_sub,
                contrast=c_arr,
                groups="pooled" if isinstance(groups, str) else (groups_in_val if groups_in_val is not None else None),
                clusters=clusters,
                c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                backend=backend,
                n_threads=n_threads,
                return_fitted=return_fitted,
                fast_moments=fast_moments,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                _icc_contrasts=_icc_contrasts,
                _origin_detached=_origin_detached,
            )
            out_full: dict[str, object] = {}
            K_out = int(sub["phi_group"].shape[1])
            beta_f = np.zeros((G_in, F_in), dtype=np.float64)
            beta_f[keep_g] = sub["beta"]
            out_full["beta"] = beta_f
            for key_z, fill_v in (
                ("lfc_log2", 0.0),
                ("se_log2", 1e6),
                ("se_model_log2", 1e6),
                ("t_stat", 0.0),
                ("df_eff", 1.0),
                ("p_raw", 1.0),
            ):
                arr_f = np.full(G_in, fill_v, dtype=np.float64)
                arr_f[keep_g] = sub[key_z]
                out_full[key_z] = arr_f
            phi_g_f = np.full((G_in, K_out), 0.1, dtype=np.float64)
            phi_g_f[keep_g] = sub["phi_group"]
            out_full["phi_group"] = phi_g_f
            if "phi_raw_group" in sub and sub["phi_raw_group"] is not None:
                phi_raw_f = np.full((G_in, K_out), 0.1, dtype=np.float64)
                phi_raw_f[keep_g] = sub["phi_raw_group"]
                out_full["phi_raw_group"] = phi_raw_f
            test_f = np.zeros(G_in, dtype=bool)
            test_f[keep_g] = sub["testable"]
            out_full["testable"] = test_f
            conv_f = np.ones(G_in, dtype=bool)
            conv_f[keep_g] = sub["converged"]
            out_full["converged"] = conv_f
            fconv_f = np.ones(G_in, dtype=bool)
            if "firth_converged" in sub and sub["firth_converged"] is not None:
                fconv_f[keep_g] = sub["firth_converged"]
            out_full["firth_converged"] = fconv_f
            isep_f = np.zeros(G_in, dtype=bool)
            if "is_separated" in sub and sub["is_separated"] is not None:
                isep_f[keep_g] = sub["is_separated"]
            out_full["is_separated"] = isep_f
            niter_f = np.zeros(G_in, dtype=np.int64)
            niter_f[keep_g] = sub["n_iter"]
            out_full["n_iter"] = niter_f
            out_full["sample_weights"] = sub["sample_weights"]
            if "n_clusters" in sub:
                out_full["n_clusters"] = sub["n_clusters"]
            if groups_in_val is not None:
                out_full["groups_effective"] = np.unique(groups_in_val, return_inverse=True)[1].astype(np.int64)
            elif "groups_effective" in sub:
                out_full["groups_effective"] = sub["groups_effective"]
            if "cluster_weights" in sub:
                out_full["cluster_weights"] = sub["cluster_weights"]
                out_full["cluster_rho"] = sub["cluster_rho"]
            if "_copy_keep" in sub:
                out_full["_copy_keep"] = sub["_copy_keep"]
            if "_copy_reduced_per_gene" in sub:
                out_full["_copy_reduced_per_gene"] = sub["_copy_reduced_per_gene"]
            if "matrix_eb_info" in sub:
                meb_s = sub["matrix_eb_info"]
                if meb_s is None:
                    out_full["matrix_eb_info"] = None
                else:
                    meb_f = dict(meb_s)
                    if "nu0_gene" in meb_s and meb_s["nu0_gene"] is not None:
                        ng_f = np.zeros(G_in, dtype=np.float64)
                        ng_f[keep_g] = meb_s["nu0_gene"]
                        meb_f["nu0_gene"] = ng_f
                    if "omega0" in meb_s and meb_s["omega0"] is not None:
                        om_s = np.asarray(meb_s["omega0"], dtype=np.float64)
                        om_f = np.ones((G_in,) + om_s.shape[1:], dtype=np.float64)
                        om_f[keep_g] = om_s
                        meb_f["omega0"] = om_f
                    out_full["matrix_eb_info"] = meb_f
            if return_fitted:
                O_full = off_in[None, :] if off_in.ndim == 1 else off_in
                mu_f = np.exp(np.clip(O_full, -20.0, 40.0)).astype(np.float64, copy=True)
                if mu_f.shape != (G_in, N_in):
                    mu_f = np.broadcast_to(mu_f, (G_in, N_in)).copy()
                mu_f[keep_g] = sub["mu"]
                out_full["mu"] = mu_f
                pm_f = np.full((G_in, N_in), 0.1, dtype=np.float64)
                pm_f[keep_g] = sub["phi_mat"]
                out_full["phi_mat"] = pm_f
            return out_full

    if clusters is not None:
        cl_u_all, cl_inv_all = np.unique(clusters, return_inverse=True)
        P_all = len(cl_u_all)
        if P_all < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")
    else:
        cl_inv_all = None
        P_all = N_in

    # Whole-panel exact-copy reduction BEFORE automatic dispersion-group inference so
    # balanced exact copies cannot cross the >=3 obs/arm threshold and alter phi_group.
    if clusters is not None and G_in > 0 and P_all < N_in:
        from ._nb_copies import _classes, _selection

        fields = [clusters, X_arr] if groups_in_val is None else [clusters, X_arr, groups_in_val]
        design_ids = _classes(fields)
        if int(np.gcd.reduce(np.bincount(design_ids))) > 1:
            O_chk = np.broadcast_to(off_in[None, :], Y_arr.shape) if off_in.ndim == 1 else off_in
            invalid_row = ~np.all(np.isfinite(Y_arr) & (Y_arr >= 0.0) & np.isfinite(O_chk), axis=1)
            joint = design_ids
            for g_i in np.flatnonzero(~invalid_row):
                joint = _classes((joint, O_chk[g_i], Y_arr[g_i]))
                if int(np.gcd.reduce(np.bincount(joint))) == 1:
                    break
            keep_u, expand_u = _selection(joint)
            if keep_u is not None:
                Y_u = np.ascontiguousarray(Y_arr[:, keep_u])
                O_u = np.ascontiguousarray(off_in[..., keep_u])
                if np.any(invalid_row):
                    # Preserve invalid status even if NaN/negative entries were on dropped duplicate columns
                    Y_u = Y_u.copy()
                    Y_u[invalid_row, 0] = np.nan
                if isinstance(groups, str):
                    groups_rec: Any = "pooled"
                elif groups_in_val is not None:
                    groups_rec = np.asarray(groups_in_val)[keep_u]
                else:
                    groups_rec = None
                res = fit_huber_nb_glm(
                    counts=Y_u,
                    X=X_arr[keep_u],
                    log_offset=O_u,
                    contrast=c_arr,
                    groups=groups_rec,
                    clusters=identifier_values(clusters, "clusters")[keep_u],
                    c_huber=c_huber,
                    use_sample_weights=use_sample_weights,
                    max_iter=max_iter,
                    tol=tol,
                    eb_small_n_threshold=eb_small_n_threshold,
                    eb_mode=eb_mode,
                    allow_underdispersion=allow_underdispersion,
                    backend=backend,
                    n_threads=n_threads,
                    fast_moments=fast_moments,
                    return_fitted=return_fitted,
                    _icc_contrasts=_icc_contrasts,
                    _origin_detached=_origin_detached,
                )
                res["sample_weights"] = res["sample_weights"][..., expand_u]
                if "cluster_weights" in res and res["cluster_weights"] is not None:
                    res["cluster_weights"] = res["cluster_weights"][..., expand_u]
                if groups_in_val is not None:
                    res["groups_effective"] = np.unique(groups_in_val, return_inverse=True)[1].astype(np.int64)
                elif "groups_effective" in res and res["groups_effective"] is not None:
                    res["groups_effective"] = np.asarray(res["groups_effective"], dtype=np.int64)[expand_u]
                if return_fitted:
                    res["mu"] = res["mu"][..., expand_u]
                    res["phi_mat"] = res["phi_mat"][..., expand_u]
                res["_copy_keep"] = np.asarray(keep_u, dtype=np.int64).copy()
                return res

    groups_eff, auto_groups_used, explicit_pooled = _resolve_groups_arg(
        groups, X_arr, c_arr.reshape(1, -1), c_huber
    )
    clusters_eb_eff = None if (clusters is not None and P_all == N_in) else clusters
    use_sw_eff = bool(use_sample_weights) if _tier_pilot is not None else _small_n_sample_weight_guard(
        use_sample_weights, X_arr, clusters_eb_eff, contrast=c_arr
    )
    c_huber_eff = c_huber

    use_native_backend = False
    if backend in ("auto", "native", "cpp"):
        from .native_backend import (
            fit_huber_nb_glm_native,
            native_available,
            native_meb_stats_available,
            native_obs_weights_available,
        )

        if native_available():
            use_native_backend = True
        elif backend in ("native", "cpp"):
            raise RuntimeError("Native C++ backend requested but native/libquickmaffs_core.so is not built.")

    # Working-exchangeable cluster weighting when cluster sizes are imbalanced (max/min > 1.5) & donor ICC > 0
    cluster_weights_eff: np.ndarray | None = None
    cluster_rho_eff = 0.0
    if _tier_pilot is not None:
        cluster_rho_eff, cluster_weights_eff = _tier_pilot
    elif clusters is not None and cl_inv_all is not None and 2 <= P_all < N_in and G_in > 0:
        cl_sizes_all = np.bincount(cl_inv_all, minlength=P_all)
        if float(np.max(cl_sizes_all)) > 1.5 * float(np.min(cl_sizes_all)):
            O_icc = np.broadcast_to(off_in[None, :], (G_in, N_in)) if off_in.ndim == 1 else off_in
            fm_pilot = (True if fast_moments is None else fast_moments) if use_native_backend else bool(fast_moments)
            hm_pilot = _fit_moments(c_huber, fm_pilot, use_native=use_native_backend)
            cluster_rho_eff, cluster_weights_eff = _estimate_working_exchangeable_weights(
                Y_arr, X_arr, O_icc, (c_arr if _icc_contrasts is None else _icc_contrasts),
                cl_inv_all, P_all, cl_sizes_all, c_huber, hm_pilot,
            )

    def _finalize_fit(res_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if groups_eff is not None:
            res_dict["groups_effective"] = np.unique(groups_eff, return_inverse=True)[1].astype(np.int64)
        if cluster_weights_eff is not None:
            res_dict["cluster_weights"] = cluster_weights_eff
            res_dict["cluster_rho"] = float(cluster_rho_eff)
        if "phi_raw_group" in res_dict and res_dict["phi_raw_group"] is not None and G_in > 0:
            inv_phi_mask = ~np.isfinite(res_dict["phi_group"])
            if np.any(inv_phi_mask):
                res_dict["phi_raw_group"] = np.where(inv_phi_mask, np.nan, res_dict["phi_raw_group"])
        if return_fitted and ("mu" not in res_dict or "phi_mat" not in res_dict):
            O_loc = off_in[None, :] if off_in.ndim == 1 else off_in
            res_dict["mu"] = np.exp(np.clip(O_loc + res_dict["beta"] @ X_arr.T, -20.0, 40.0))
            if groups_eff is None:
                res_dict["phi_mat"] = np.broadcast_to(res_dict["phi_group"], Y_arr.shape).copy()
            else:
                res_dict["phi_mat"] = res_dict["phi_group"][:, res_dict["groups_effective"]]
        if groups is None and groups_eff is None and not explicit_pooled and np.isfinite(c_huber) and G_in > 0:
            O_loc = off_in[None, :] if off_in.ndim == 1 else off_in
            mu_chk = res_dict["mu"] if "mu" in res_dict else np.exp(
                np.clip(O_loc + res_dict["beta"] @ X_arr.T, -20.0, 40.0)
            )
            phi_chk = res_dict["phi_mat"] if "phi_mat" in res_dict else np.broadcast_to(
                res_dict["phi_group"], Y_arr.shape
            )
            valid_chk = np.asarray(res_dict["testable"], dtype=bool)
            conv_chk = np.asarray(res_dict["converged"], dtype=bool)
            _warn_continuous_heteroskedasticity(
                Y_arr, mu_chk, phi_chk, X_arr, c_arr.reshape(1, -1), valid_chk, conv_chk, c_huber
            )
        return res_dict

    if cluster_weights_eff is not None and not (use_native_backend and native_obs_weights_available(backend)):
        fm_eff = (True if fast_moments is None else fast_moments) if use_native_backend else fast_moments
        res = _fit_python_nb(
            Y_arr, X_arr, off_in, c_arr, groups_eff, clusters, c_huber_eff,
            use_sw_eff, max_iter, tol, eb_small_n_threshold, fm_eff,
            eb_mode=eb_mode, allow_underdispersion=allow_underdispersion,
            cluster_weights=cluster_weights_eff, cluster_rho=cluster_rho_eff,
            use_native_moments=use_native_backend,
        )
        return _finalize_fit(res)

    if use_native_backend:
        def _ensure_native_firth_converged(nat_dict: dict[str, Any]) -> None:
            if nat_dict.get("firth_converged") is not None:
                return
            if G_in == 0:
                nat_dict["firth_converged"] = np.empty(0, dtype=bool)
                return
            O_loc = np.broadcast_to(off_in[None, :], (G_in, N_in)) if off_in.ndim == 1 else off_in
            invalid_r = ~np.all(np.isfinite(Y_arr) & (Y_arr >= 0.0) & np.isfinite(O_loc), axis=1)
            X_e, _, _ = explicit_intercept(X_arr, c_arr.copy())
            const_e = np.flatnonzero((np.ptp(X_e, axis=0) == 0.0) & (X_e[0] != 0.0))
            if const_e.size:
                sh_e = np.where(np.ptp(X_e, axis=0) > 0.0, np.min(X_e, axis=0), 0.0)
                X_e = X_e - sh_e
            cs_e = np.max(np.abs(X_e), axis=0)
            cs_e[cs_e == 0.0] = 1.0
            X_w_loc, _ = predictor_basis(X_e / cs_e)
            beta_orig = np.asarray(nat_dict["beta"], dtype=np.float64)
            beta_safe = np.where(np.isfinite(beta_orig), beta_orig, 0.0)
            beta_w_loc = ((beta_safe @ X_arr.T) @ X_w_loc) / float(N_in)
            is_sep_raw = nat_dict.get("is_separated")
            Y_chk = np.where(invalid_r[:, None], 0.0, Y_arr)
            nnz_chk = np.sum(Y_chk > 0.0, axis=1)
            if clusters is not None and cl_inv_all is not None and P_all < N_in:
                ord_c = np.argsort(cl_inv_all, kind="stable")
                st_c = np.r_[0, np.flatnonzero(np.diff(cl_inv_all[ord_c])) + 1]
                nnz_chk = np.logical_or.reduceat(Y_chk[:, ord_c] > 0.0, st_c, axis=1).sum(axis=1)
            valid_loc = (nnz_chk >= 2) & (~invalid_r)
            if is_sep_raw is not None:
                sep_chk = np.asarray(is_sep_raw, dtype=bool) & (~invalid_r)
            else:
                sep_chk = valid_loc & np.any(Y_chk == 0.0, axis=1)
            fc_arr = np.ones(G_in, dtype=bool)
            if np.any(sep_chk):
                h_w_loc = _mallows_leverage_weights(X_w_loc)
                sw_loc = np.asarray(nat_dict["sample_weights"], dtype=np.float64)
                mult_loc = (
                    np.bincount(cl_inv_all)[cl_inv_all].astype(np.float64)
                    if (clusters is not None and cl_inv_all is not None and P_all < N_in)
                    else np.ones(N_in, dtype=np.float64)
                )
                uw_loc = (sw_loc * h_w_loc) / mult_loc
                grp_inv_loc = (
                    np.zeros(N_in, dtype=np.int64)
                    if groups_eff is None
                    else np.unique(groups_eff, return_inverse=True)[1].astype(np.int64)
                )
                Y_s = Y_chk
                O_s = np.where(invalid_r[:, None], 0.0, O_loc)
                phi_s = np.where(np.isfinite(nat_dict["phi_group"]), nat_dict["phi_group"], 0.1)
                conv_loc = np.asarray(nat_dict["converged"], dtype=bool)
                nonsep_loc = valid_loc & conv_loc & (~sep_chk)
                mean_mu_loc = np.mean(
                    np.exp(np.clip(O_s + beta_w_loc @ X_w_loc.T, -20.0, 40.0)), axis=1
                )
                fc_arr = _replay_firth_converged_bounded(
                    Y_s,
                    O_s,
                    X_w_loc,
                    phi_s,
                    grp_inv_loc,
                    uw_loc,
                    sep_chk,
                    nonsep_loc,
                    mean_mu_loc,
                    c_huber,
                    fast_moments=fast_moments,
                    use_native=use_native_backend,
                )
            fc_arr[invalid_r] = False
            nat_dict["firth_converged"] = fc_arr

        if eb_mode == "matrix_eb":
            use_py_copy_reduce = False
            if clusters is not None and G_in > 0 and 2 <= P_all < N_in and cluster_weights_eff is None:
                from ._nb_copies import _classes

                fields = [clusters, X_arr] if groups_eff is None else [clusters, X_arr, groups_eff]
                design_ids = _classes(fields)
                if int(np.gcd.reduce(np.bincount(design_ids))) > 1:
                    O_chk = np.broadcast_to(off_in[None, :], Y_arr.shape) if off_in.ndim == 1 else off_in
                    use_py_copy_reduce = _has_per_gene_exact_copies(Y_arr, O_chk, design_ids, clusters)
            if use_py_copy_reduce:
                res = _fit_python_nb(
                    Y_arr, X_arr, off_in, c_arr, groups_eff, clusters, c_huber,
                    use_sw_eff, max_iter, tol, eb_small_n_threshold,
                    True if fast_moments is None else fast_moments,
                    eb_mode=eb_mode, allow_underdispersion=allow_underdispersion,
                    use_native_moments=True,
                )
                return _finalize_fit(res)
            use_direct_meb = (
                cluster_weights_eff is not None
                and clusters is not None
                and 2 <= P_all < N_in
                and native_meb_stats_available(backend)
            )
            nat = fit_huber_nb_glm_native(
                backend=backend,
                counts=Y_arr,
                X=X_arr,
                log_offset=off_in,
                contrast=c_arr,
                groups=groups_eff,
                clusters=clusters,
                c_huber=c_huber,
                use_sample_weights=use_sw_eff,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=0.0,
                eb_mode="upward_safe",
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
                fast_moments=True if fast_moments is None else fast_moments,
                obs_weights=cluster_weights_eff,
                return_meb_stats=use_direct_meb,
            )
            _ensure_native_firth_converged(nat)
            if use_direct_meb:
                meb_s = nat.pop("_meb_stats")
                res = dict(nat)
                res["matrix_eb_info"] = None
                is_sep_n = np.asarray(meb_s["is_separated"], dtype=bool)
                conv_n = np.asarray(nat["converged"], dtype=bool)
                test_n = np.asarray(nat["testable"], dtype=bool)
                eb_apply = test_n & conv_n & (~is_sep_n)
                n_apply = int(np.sum(eb_apply))
                df_nat = np.asarray(nat["df_eff"], dtype=np.float64)
                med_df = float(np.median(df_nat[eb_apply])) if n_apply else 1.0
                var_sand_u = np.asarray(meb_s["var_sand"], dtype=np.float64)
                model_var_u = np.asarray(meb_s["model_var"], dtype=np.float64)
                pvar_u = np.asarray(meb_s["poisson_var"], dtype=np.float64)
                ratio_sm = np.clip(var_sand_u / np.maximum(model_var_u, 1e-18), 1e-4, 1e4)
                eb_fit = eb_apply.copy()
                if n_apply > 20:
                    eb_fit &= (ratio_sm > 1e-3) & (ratio_sm < 1e3)
                    if int(np.sum(eb_fit)) < 2:
                        eb_fit = eb_apply.copy()
                if (
                    G_in > 0
                    and eb_small_n_threshold > 0.0
                    and med_df < eb_small_n_threshold
                    and int(np.sum(eb_fit)) > 1
                ):
                    from .multicontrast import matrix_eb_cr2

                    meb = matrix_eb_cr2(
                        var_sand_u,
                        model_var_u,
                        df_nat,
                        mean_abundance=np.asarray(meb_s["mean_mu"], dtype=np.float64),
                        cluster_scores=np.asarray(meb_s["z_scores"], dtype=np.float64),
                        eb_mask=eb_apply,
                        n_clusters=P_all,
                        max_cluster_leverage=np.asarray(meb_s["max_cl_lev"], dtype=np.float64),
                    )
                    v_post_u = np.asarray(meb["V_post"], dtype=np.float64)
                    df_post = np.asarray(meb["eta_post"], dtype=np.float64)
                    pvar_floor = (0.05 * pvar_u) if allow_underdispersion else pvar_u
                    v_final_u = np.maximum(v_post_u, pvar_floor)
                    c_sc = float(meb_s["contrast_scale"])
                    inv_ln2 = 1.0 / math.log(2.0)
                    se_u = np.sqrt(np.maximum(v_final_u[eb_apply], 1e-18)) * inv_ln2
                    lfc_out = np.asarray(res["lfc_log2"], dtype=np.float64)
                    se_out = np.asarray(res["se_log2"], dtype=np.float64).copy()
                    t_out = np.asarray(res["t_stat"], dtype=np.float64).copy()
                    df_out = np.asarray(res["df_eff"], dtype=np.float64).copy()
                    p_out = np.asarray(res["p_raw"], dtype=np.float64).copy()
                    lfc_u = (lfc_out[eb_apply] / c_sc) if c_sc > 0.0 else np.zeros(n_apply, dtype=np.float64)
                    se_out[eb_apply] = se_u * c_sc
                    t_out[eb_apply] = lfc_u / np.maximum(se_u, 1e-12)
                    df_out[eb_apply] = df_post[eb_apply]
                    p_out[eb_apply] = np.asarray(t_sf_two_sided(t_out[eb_apply], df_out[eb_apply]), dtype=np.float64)
                    res["se_log2"] = se_out
                    res["t_stat"] = t_out
                    res["df_eff"] = df_out
                    res["p_raw"] = p_out
                    res["matrix_eb_info"] = {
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
                # Provable large-N fast path: when raw unmoderated median df_eff on non-separated
                # genes is guaranteed >= eb_small_n_threshold (or <= 1 candidate gene), Matrix-EB
                # does not run (`eb_ran=False`), so `nat` is already exact (matches _fit_python_nb
                # to < 1e-11) without running multicontrast re-derivation or allocating (G, N, F) RAM.
                conv_nat = np.asarray(nat["converged"], dtype=bool)
                eb_cand = np.asarray(nat["testable"], dtype=bool) & conv_nat
                n_cand = int(np.sum(eb_cand))
                n_nonconv = int(np.sum(~conv_nat))
                skip_meb = (
                    (G_in == 0)
                    or (eb_small_n_threshold <= 0.0)
                    or (n_cand <= 1 and n_nonconv == 0)
                )
                if not skip_meb:
                    df_nat = np.asarray(nat["df_eff"], dtype=np.float64)
                    # Conservative +1.0 df margin guarantees agreement across fast_moments vs exact df.
                    df_gate = float(eb_small_n_threshold) + 1.0
                    n_below = int(np.sum(eb_cand & (~np.isfinite(df_nat) | (df_nat < df_gate))))
                    if n_below == 0 and n_nonconv == 0:
                        skip_meb = True
                    else:
                        # Any converged testable gene with strictly positive finite counts in every
                        # sample cannot be separated, so it belongs to eb_apply. If strictly more
                        # such genes have df >= threshold + 1 than all potentially lower-df or
                        # non-converged genes combined, median(df_eff[eb_apply]) >= threshold holds provably.
                        all_pos_fin = np.all(np.isfinite(Y_arr) & (Y_arr > 0.0), axis=1)
                        n_above_proven = int(
                            np.sum(eb_cand & all_pos_fin & np.isfinite(df_nat) & (df_nat >= df_gate))
                        )
                        skip_meb = n_above_proven > (n_below + n_nonconv)
                if skip_meb:
                    res = dict(nat)
                    res["matrix_eb_info"] = None
                else:
                    from .multicontrast import run_multicontrast_cr2

                    if cluster_weights_eff is not None:
                        nat["cluster_weights"] = cluster_weights_eff
                        nat["cluster_rho"] = float(cluster_rho_eff)
                    mc = run_multicontrast_cr2(
                        counts=Y_arr,
                        X=X_arr,
                        contrasts=c_arr.reshape(1, -1),
                        log_offset=off_in,
                        groups="pooled" if groups_eff is None else groups_eff,
                        clusters=clusters,
                        c_huber=c_huber,
                        use_sample_weights=use_sw_eff,
                        eb_small_n_threshold=eb_small_n_threshold,
                        eb_mode="matrix_eb",
                        allow_underdispersion=allow_underdispersion,
                        fit=nat,
                        n_threads=n_threads,
                        backend="python",
                    )
                    res = dict(nat)
                    res["testable"] = np.asarray(mc["contrast_testable"], dtype=bool)[:, 0]
                    res["lfc_log2"] = np.asarray(mc["contrast_lfc_log2"], dtype=np.float64)[:, 0]
                    res["se_log2"] = np.asarray(mc["contrast_se_log2"], dtype=np.float64)[:, 0]
                    res["t_stat"] = np.asarray(mc["contrast_t_stat"], dtype=np.float64)[:, 0]
                    res["df_eff"] = np.asarray(mc["contrast_df_eff"], dtype=np.float64)[:, 0]
                    res["p_raw"] = np.asarray(mc["contrast_p_raw"], dtype=np.float64)[:, 0]
                    res["matrix_eb_info"] = mc["matrix_eb_info"]
        else:
            res = fit_huber_nb_glm_native(
                backend=backend,
                counts=Y_arr,
                X=X_arr,
                log_offset=off_in,
                contrast=c_arr,
                groups=groups_eff,
                clusters=clusters,
                c_huber=c_huber_eff,
                use_sample_weights=use_sw_eff,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
                fast_moments=True if fast_moments is None else fast_moments,
                obs_weights=cluster_weights_eff,
            )
            _ensure_native_firth_converged(res)
        # Ensure exact Python/Native parity on design-level single-cluster dominance guard
        if clusters is not None and cl_inv_all is not None and 2 <= P_all < N_in and G_in > 0:
            X_chk, c_chk, _ = explicit_intercept(X_arr, c_arr.copy())
            const_chk = np.flatnonzero((np.ptp(X_chk, axis=0) == 0.0) & (X_chk[0] != 0.0))
            if const_chk.size:
                ic_chk = int(const_chk[0])
                sh_chk = np.where(np.ptp(X_chk, axis=0) > 0.0, np.min(X_chk, axis=0), 0.0)
                X_chk = X_chk - sh_chk
                c_chk = c_chk - c_chk[ic_chk] * (sh_chk / X_chk[0, ic_chk])
            cs_chk = np.max(np.abs(X_chk), axis=0)
            cs_chk[cs_chk == 0.0] = 1.0
            Q_chk, tf_chk = predictor_basis(X_chk / cs_chk)
            c_q_chk = (c_chk / cs_chk) @ tf_chk
            c_q_scale = float(np.max(np.abs(c_q_chk)))
            if c_q_scale > 0.0 and math.isfinite(c_q_scale):
                c_q_chk = c_q_chk / c_q_scale
            cl_dom_ok, _, _ = _check_cluster_design_leverage(
                Q_chk,
                c_q_chk,
                cl_inv_all,
                P_all,
                obs_w=(cluster_weights_eff if cluster_weights_eff is not None else _mallows_leverage_weights(Q_chk)),
            )
            if not cl_dom_ok:
                O_inv = np.broadcast_to(off_in[None, :], (G_in, N_in)) if off_in.ndim == 1 else off_in
                inv_r = ~np.all(np.isfinite(Y_arr) & (Y_arr >= 0.0) & np.isfinite(O_inv), axis=1)
                neu = ~inv_r
                res["testable"] = np.zeros(G_in, dtype=bool)
                res["lfc_log2"] = np.where(neu, 0.0, res["lfc_log2"])
                res["se_log2"] = np.where(neu, 1e6, res["se_log2"])
                res["t_stat"] = np.where(neu, 0.0, res["t_stat"])
                res["df_eff"] = np.where(neu, 1.0, res["df_eff"])
                res["p_raw"] = np.where(neu, 1.0, res["p_raw"])
        res["c_huber_effective"] = float(c_huber_eff)
        res["use_sample_weights_effective"] = bool(use_sw_eff)
        return _finalize_fit(res)

    res = _fit_python_nb(
        Y_arr, X_arr, off_in, c_arr, groups_eff, clusters, c_huber_eff,
        use_sw_eff, max_iter, tol, eb_small_n_threshold, fast_moments,
        eb_mode=eb_mode, allow_underdispersion=allow_underdispersion,
    )
    res["c_huber_effective"] = float(c_huber_eff)
    res["use_sample_weights_effective"] = bool(use_sw_eff)
    return _finalize_fit(res)


def _fit_python_nb(counts, X, log_offset, contrast, groups, clusters, c_huber,
                   use_sample_weights, max_iter, tol, eb_small_n_threshold, fast_moments,
                   *, eb_mode="upward_safe", allow_underdispersion=False, reduced=False, pool=None,
                   fixed_weights=None, weight_pilot=False, owned=None, moments=None, _meb_sink=None,
                   cluster_weights=None, cluster_rho=0.0, use_native_moments=False):
    Y = np.asarray(counts, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    contrast = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(X)):
        raise ValueError("Design matrix X must contain only finite values (no NaN or Inf).")
    if not np.all(np.isfinite(contrast)):
        raise ValueError("contrast must contain only finite values (no NaN or Inf).")
    G, N = Y.shape
    if X.ndim != 2 or N == 0 or X.shape[1] == 0:
        raise ValueError("The design requires at least one sample and one coefficient.")
    F = X.shape[1]
    if X.shape != (N, F) or contrast.shape != (F,):
        raise ValueError("The design and contrast must match counts.")
    for name, labels in (("groups", groups), ("clusters", clusters)):
        if labels is not None and np.shape(labels) != (N,):
            raise ValueError(f"{name} must have shape ({N},).")
    log_offset = np.asarray(log_offset, dtype=np.float64)
    if log_offset.shape not in ((N,), (G, N)):
        raise ValueError("Offsets must match counts or have one value per sample.")

    if clusters is not None:
        cl_uniq_chk = np.unique(clusters)
        if len(cl_uniq_chk) < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")

    if log_offset.ndim == 1:
        O = np.broadcast_to(log_offset[None, :], (G, N))
    else:
        O = np.asarray(log_offset, dtype=np.float64)

    if not reduced and G and clusters is not None and len(cl_uniq_chk) < N and cluster_weights is None:
        from ._nb_copies import fit_reduced_panel

        captured_meb: dict[str, object] = {}

        def fit(keep, **options):
            nonlocal moments
            if moments is None:
                moments = (
                    _fit_moments(c_huber, fast_moments, use_native=use_native_moments),
                    _fit_moments(2.5, fast_moments, use_native=use_native_moments),
                )
            return _fit_python_nb(np.ascontiguousarray(Y[:, keep]), X[keep],
                                  np.ascontiguousarray(log_offset[..., keep]), contrast,
                                  None if groups is None else groups[keep], clusters[keep],
                                  c_huber, use_sample_weights, max_iter, tol,
                                  eb_small_n_threshold, fast_moments, eb_mode=eb_mode,
                                  allow_underdispersion=allow_underdispersion,
                                  reduced=True, moments=moments,
                                  _meb_sink=captured_meb if eb_mode == "matrix_eb" else None,
                                  use_native_moments=use_native_moments, **options)

        result = fit_reduced_panel(Y, X, O, groups, clusters, use_sample_weights, fit)
        if result is not None:
            if eb_mode == "matrix_eb" and "matrix_eb_info" not in result:
                result["matrix_eb_info"] = captured_meb.get("info")
            return result

    if clusters is not None and len(np.unique(clusters)) == N:
        clusters = None  # Singleton blocks use the HC2 joint influence.

    # Change basis against a constant intercept before equilibrating. Apply
    # the dual transformation to the contrast and undo it for returned beta.
    X, contrast, implicit = explicit_intercept(X, contrast)
    const = np.flatnonzero((np.ptp(X, axis=0) == 0) & (X[0] != 0))
    if const.size:
        intercept = const[0]
        shift = np.where(np.ptp(X, axis=0) > 0, np.min(X, axis=0), 0.0)
        shift_ratio = shift / X[0, intercept]
        X = X - shift
        contrast = contrast - contrast[intercept] * shift_ratio
    col_scale = np.max(np.abs(X), axis=0)
    col_scale[col_scale == 0] = 1.0
    X = X / col_scale
    contrast = contrast / col_scale
    Q, transform = predictor_basis(X)
    estimable = True
    null_vectors = None
    if not np.all(np.any(Q, axis=0)):
        _, sv, vt = np.linalg.svd(X, full_matrices=N < F)
        rank = np.count_nonzero(sv > sv.max(initial=0.) * np.finfo(float).eps * max(N, F))
        null_vectors = vt[rank:].T
        estimable = np.linalg.norm(contrast @ null_vectors) <= 1e-8 * np.linalg.norm(contrast)
    X, contrast = Q, contrast @ transform
    contrast_scale = float(np.max(np.abs(contrast))) or 1.0
    contrast = contrast / contrast_scale

    C_DISP = 2.5
    PRIOR_DF = 4.0
    if moments is None:
        moments = (
            _fit_moments(c_huber, fast_moments, use_native=use_native_moments),
            _fit_moments(C_DISP, fast_moments, use_native=use_native_moments),
        )
    huber_moments, disp_moments = moments
    _hm_cols = getattr(huber_moments, "eval_cols", None)
    grp_arr_pre = np.zeros(N, dtype=np.int64) if groups is None else groups
    _, grp_inv_pre = np.unique(grp_arr_pre, return_inverse=True)

    # Exact column compression when (X, offset, group) takes U <= N // 4 unique rows
    u_first_m = u_inv_m = None
    if G > 0 and N >= 16 and bool(np.all(O == O[:1])):
        key_m = np.column_stack([X, O[0], grp_inv_pre.astype(np.float64)])
        _, uf_cand, ui_cand = np.unique(key_m, axis=0, return_index=True, return_inverse=True)
        if uf_cand.size <= N // 4:
            u_first_m, u_inv_m = uf_cand, ui_cand

    def huber_three(mu, phi, c):
        if _hm_cols is not None:
            return _hm_cols(mu, phi, c, (0, 1, 2))
        return huber_moments(mu, phi, c)[:3]

    def huber_am(mu, phi, c):
        if u_first_m is not None and mu.ndim == 2 and mu.shape[1] == N:
            mu_u = mu[:, u_first_m]
            phi_u = phi[:, u_first_m] if (np.ndim(phi) == 2 and phi.shape[1] == N) else phi
            if _hm_cols is not None:
                a_u, m_u = _hm_cols(mu_u, phi_u, c, (0, 1))
            else:
                res_m = huber_moments(mu_u, phi_u, c)
                a_u, m_u = res_m[0], res_m[1]
            return a_u[:, u_inv_m], m_u[:, u_inv_m]
        if _hm_cols is not None:
            return _hm_cols(mu, phi, c, (0, 1))
        res_m = huber_moments(mu, phi, c)
        return res_m[0], res_m[1]

    def huber_m(mu, phi, c):
        if u_first_m is not None and mu.ndim == 2 and mu.shape[1] == N:
            mu_u = mu[:, u_first_m]
            phi_u = phi[:, u_first_m] if (np.ndim(phi) == 2 and phi.shape[1] == N) else phi
            if _hm_cols is not None:
                m_u = _hm_cols(mu_u, phi_u, c, (1,))[0]
            else:
                m_u = huber_moments(mu_u, phi_u, c)[1]
            return m_u[:, u_inv_m]
        if _hm_cols is not None:
            return _hm_cols(mu, phi, c, (1,))[0]
        return huber_moments(mu, phi, c)[1]

    use_blas_h = (cluster_weights is not None) or (N >= 64)
    XX_flat = np.ascontiguousarray((X[:, :, None] * X[:, None, :]).reshape(N, F * F)) if use_blas_h else None

    cl_w = None if cluster_weights is None else np.asarray(cluster_weights, dtype=np.float64).reshape(-1)
    h_w = _mallows_leverage_weights(X)
    hw_eff = h_w if cl_w is None else (h_w * cl_w)
    nnz_g = np.sum(Y > 0.0, axis=1)
    cl_inv_init = None
    if clusters is not None:
        _, donor = np.unique(clusters, return_inverse=True)
        cl_inv_init = donor
        order = np.argsort(donor, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(donor[order])) + 1]
        nnz_g = np.logical_or.reduceat(Y[:, order] > 0, starts, axis=1).sum(axis=1)
    invalid_input = ~np.all(np.isfinite(Y) & (Y >= 0) & np.isfinite(O), axis=1)
    valid_gene = (nnz_g >= 2) & ~invalid_input
    if owned is not None:
        valid_gene &= owned
    if np.any(invalid_input):
        Y = np.where(invalid_input[:, None], 0.0, Y)
        O = np.where(invalid_input[:, None], 0.0, O)
    Y_pos = np.maximum(Y, 0.0)
    diag_idx = np.arange(F)

    # Step 1: OLS init + 3-step robust Huberized NB(phi=0.2) IRLS warm-start (or unclipped NB(phi=0.1) if c=inf)
    log_y = np.log(Y_pos + 0.5) - O
    if cl_w is None:
        XtX = X.T @ X
        XtX[diag_idx, diag_idx] += 1e-10
        XtX_inv = np.linalg.pinv(XtX)
        h_ols = np.clip(np.sum((X @ XtX_inv) * X, axis=1), 0.0, 0.75)
        beta = np.einsum("gn,nf,df->gd", log_y, X, XtX_inv, optimize=False)
    else:
        XtX = (X.T * cl_w[None, :]) @ X
        XtX[diag_idx, diag_idx] += 1e-10
        XtX_inv = np.linalg.pinv(XtX)
        h_ols = np.clip(cl_w * np.sum((X @ XtX_inv) * X, axis=1), 0.0, 0.75)
        beta = np.zeros((G, F), dtype=np.float64)
        if np.any(valid_gene):
            beta[valid_gene] = ((log_y[valid_gene] * cl_w[None, :]) @ X) @ XtX_inv.T
    beta[~valid_gene] = 0.0
    if np.any(valid_gene) and not (pool is not None and pool.cached()):
        idx_v = np.where(valid_gene)[0]
        Yv = Y_pos[idx_v]
        Ov = O[idx_v]
        bv = beta[idx_v]
        for _ in range(3):
            mu_v = np.exp(np.clip(Ov + bv @ X.T, -20.0, 40.0))
            if np.isfinite(c_huber):
                PHI_WS = 0.2
                v_ws = mu_v + PHI_WS * mu_v * mu_v
                sd_ws = np.sqrt(v_ws)
                a_ws, m_ws = huber_am(mu_v, np.full_like(mu_v, PHI_WS), c=c_huber)
                psi_ws = np.clip((Yv - mu_v) / sd_ws, -c_huber, c_huber) - a_ws
                grad = (hw_eff[None, :] * (mu_v / sd_ws) * psi_ws) @ X
                bw_ws = hw_eff[None, :] * (mu_v * mu_v / v_ws) * np.maximum(m_ws, 1e-8)
            else:
                inv_fac = hw_eff[None, :] / (1.0 + 0.1 * mu_v)
                grad = ((Yv - mu_v) * inv_fac) @ X
                bw_ws = mu_v * inv_fac
            H = (bw_ws @ XX_flat).reshape(-1, F, F) if use_blas_h else np.einsum("gn,ni,nj->gij", bw_ws, X, X)
            H[:, diag_idx, diag_idx] += 1e-6
            try:
                delta = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                delta = np.array([np.linalg.lstsq(H[k], grad[k], rcond=None)[0] for k in range(len(idx_v))])
            max_step = np.max(np.abs(delta @ X.T), axis=1, keepdims=True)
            delta = delta * np.minimum(1.0, 2.0 / np.maximum(max_step, 1e-12))
            bv = bv + delta
        beta[idx_v] = bv

    eta = np.clip(O + ((beta @ X.T) if use_blas_h else np.einsum("gf,nf->gn", beta, X)), -20.0, 40.0)
    mu = np.exp(eta)

    converged = ~valid_gene
    phi_done = ~valid_gene
    n_iter_arr = np.zeros(G, dtype=np.int64)

    dispersion_pool = None
    if pool is not None:
        def dispersion_pool(raw, mubar, eligible):
            nonlocal beta, converged, n_iter_arr
            raw, mubar, eligible, beta, converged, n_iter_arr = pool(
                raw, mubar, eligible, beta, converged, n_iter_arr)
            return raw, mubar, eligible

        dispersion_pool.cached = pool.cached

    # Step 2: Initial Fisher-consistent studentized group-specific dispersions (PASS 1 capped at 4.0) + sample weights
    phi_mat, phi_group, phi_raw_group = _estimate_group_dispersions_with_raw(
        Y, mu, groups=groups, c_disp=C_DISP, prior_df=PRIOR_DF, valid_gene=valid_gene,
        cap_raw_max=4.0, hat_h=h_ols[None, :], moments=disp_moments, pool=dispersion_pool,
        obs_weights=cl_w,
    )
    def quality_weights(mu, stage):
        if fixed_weights is not None:
            return fixed_weights[stage]
        if use_sample_weights:
            return estimate_sample_quality_weights(
                Y[valid_gene], mu[valid_gene], phi_mat[valid_gene],
                moments=disp_moments, cl_inv=(cl_inv_init if cl_w is not None else None),
            )
        return np.ones(N)

    sample_w = quality_weights(mu, 0)
    initial_weights = sample_w if weight_pilot else None
    if weight_pilot and max_iter < 6:
        return initial_weights, sample_w
    grp_arr = np.zeros(N, dtype=np.int64) if groups is None else groups
    _, grp_inv = np.unique(grp_arr, return_inverse=True)

    # Step 3: Fisher-consistent Huberized IRLS with warm-started damped log-phi refresh schedule (exact parity with C++!)

    def _run_irls_phase(iter_start: int, iter_end: int) -> None:
        if pool is not None and pool.cached():
            return
        sw_hw_loc = sample_w * hw_eff
        for it in range(iter_start, iter_end + 1):
            active = (~converged) & valid_gene
            if not np.any(active):
                break
            idx_a = np.where(active)[0]
            Ya = Y[idx_a]
            Oa = O[idx_a]
            ba = beta[idx_a]
            phia = phi_mat[idx_a]

            eta_a = np.clip(Oa + ba @ X.T, -20.0, 40.0)
            mu_a = np.exp(eta_a)
            V_nb = mu_a + phia * mu_a * mu_a
            sd_nb = np.sqrt(V_nb)

            if np.isfinite(c_huber):
                a_a, m_a = huber_am(mu_a, phia, c=c_huber)
                r_nb = (Ya - mu_a) / sd_nb
                psi_adj = np.clip(r_nb, -c_huber, c_huber) - a_a
                m_a = np.maximum(m_a, 1e-8)
            else:
                psi_adj = (Ya - mu_a) / sd_nb
                m_a = np.ones_like(mu_a)

            scale_i = sw_hw_loc[None, :] * (mu_a / sd_nb)
            grad = (scale_i * psi_adj) @ X
            bread_w = sw_hw_loc[None, :] * (mu_a * mu_a / V_nb) * m_a

            H = (bread_w @ XX_flat).reshape(-1, F, F) if use_blas_h else np.einsum("gn,ni,nj->gij", bread_w, X, X)
            H[:, diag_idx, diag_idx] += 1e-6

            try:
                delta = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                delta = np.array([np.linalg.lstsq(H[k], grad[k], rcond=None)[0] for k in range(len(idx_a))])

            max_step = np.max(np.abs(delta @ X.T), axis=1, keepdims=True)
            step_scale = np.minimum(1.0, 2.0 / np.maximum(max_step, 1e-12))
            delta = delta * step_scale

            beta[idx_a] = ba + delta
            n_iter_arr[idx_a] = it

            conv_now = np.max(np.abs(delta @ X.T), axis=1) < tol
            converged[idx_a[conv_now]] = True

    def _refresh_phi(damp: float, force_all: bool) -> None:
        nonlocal phi_mat, phi_group, phi_raw_group
        phi_prev = phi_group.copy()
        mu_cur = np.exp(np.clip(O + ((beta @ X.T) if use_blas_h else np.einsum("gf,nf->gn", beta, X)), -20.0, 40.0))
        act_mask = valid_gene if force_all else (valid_gene & (~phi_done))
        hat_h = np.zeros((G, N), dtype=np.float64)
        if np.any(act_mask) and not (pool is not None and pool.cached()):
            sw_hw_ref = sample_w * hw_eff
            idx_act = np.where(act_mask)[0]
            mu_act = mu_cur[idx_act]
            phi_act = phi_prev[idx_act][:, grp_inv]
            v_act = mu_act + phi_act * mu_act * mu_act
            if np.isfinite(c_huber):
                m_act = np.maximum(huber_m(mu_act, phi_act, c=c_huber), 1e-8)
            else:
                m_act = np.ones_like(mu_act)
            bw_act = sw_hw_ref[None, :] * (mu_act * mu_act / v_act) * m_act
            H_act = (bw_act @ XX_flat).reshape(-1, F, F) if use_blas_h else np.einsum("gn,ni,nj->gij", bw_act, X, X)
            H_act[:, diag_idx, diag_idx] += 1e-8
            try:
                B_act = np.linalg.inv(H_act)
            except np.linalg.LinAlgError:
                B_act = np.array([np.linalg.pinv(H_act[j]) for j in range(len(idx_act))])
            BX_act = np.swapaxes(np.matmul(B_act, X.T), 1, 2) if use_blas_h else np.einsum("gij,nj->gni", B_act, X)
            hat_h[idx_act] = np.clip(bw_act * np.sum(BX_act * X[None, :, :], axis=2), 0.0, 0.75)
        _, phi_new, phi_raw_new = _estimate_group_dispersions_with_raw(
            Y,
            mu_cur,
            groups=groups,
            c_disp=C_DISP,
            prior_df=PRIOR_DF,
            phi_prev=phi_prev,
            valid_gene=valid_gene, active_mask=act_mask,
            phi_raw_prev=phi_raw_group,
            hat_h=hat_h, moments=disp_moments, pool=dispersion_pool,
            obs_weights=cl_w,
        )
        phi_raw_group = phi_raw_new
        if damp < 1.0:
            w_old = 1.0 - damp
            lp_old = np.log(np.maximum(phi_prev, 1e-4))
            lp_new = np.log(np.maximum(phi_new, 1e-4))
            phi_upd = np.clip(np.exp(w_old * lp_old + damp * lp_new), 1e-4, 20.0)
            keep_old = (~valid_gene) | ((not force_all) & phi_done)
            phi_group = np.where(keep_old[:, None], phi_prev, phi_upd)
            max_dl = np.max(np.abs(lp_new - lp_old), axis=1)
            upd_genes = valid_gene if force_all else (valid_gene & (~phi_done))
            done_now = (upd_genes & converged & (max_dl < 1e-3)) if (not force_all) else np.zeros(G, dtype=bool)
            phi_done[done_now] = True
            need_more = upd_genes & (~done_now)
            phi_done[need_more] = False
            converged[need_more] = False
        else:
            phi_group = phi_new
            phi_done[valid_gene] = False
            converged[valid_gene] = False
        phi_mat = phi_group[:, grp_inv]

    first_end = min(max_iter, 5)
    if first_end >= 1:
        _run_irls_phase(1, first_end)

    if max_iter >= 6:
        _refresh_phi(0.7, True)
        if use_sample_weights:
            mu = np.exp(np.clip(O + ((beta @ X.T) if use_blas_h else np.einsum("gf,nf->gn", beta, X)), -20.0, 40.0))
            sample_w = quality_weights(mu, 1)
            if weight_pilot:
                return initial_weights, sample_w
        phi_done[valid_gene] = False
        converged[valid_gene] = False
        _run_irls_phase(6, min(max_iter, 10))

    if max_iter >= 11:
        _refresh_phi(0.5, False)
        _run_irls_phase(11, min(max_iter, 15))

    if max_iter >= 16:
        _refresh_phi(0.5, False)
        _run_irls_phase(16, min(max_iter, 20))

    if max_iter >= 21:
        _refresh_phi(0.5, False)
        _run_irls_phase(21, max_iter)

    units = np.arange(N) if clusters is None else clusters
    design_rep = estimable and _check_design_cluster_replicated(X, contrast, units)
    design_load = np.linalg.pinv(X).T @ contrast
    load_energy = float(design_load @ design_load)
    design_hat = np.sum(X * np.linalg.pinv(X).T, axis=1)
    rank_x = round(float(design_hat.sum()))
    dominant = (design_hat > 0.99) & (design_load**2 > 0.5 * load_energy)
    design_rep = design_rep and not np.any(dominant)
    inv_ln2 = 1.0 / np.log(2.0)
    sw_hw_base = sample_w * h_w
    sw_hw = sample_w * hw_eff
    cl_inv = None
    n_clusters = N
    if clusters is not None:
        labels, cl_inv = np.unique(clusters, return_inverse=True)
        n_clusters = len(labels)
    P = n_clusters
    if clusters is not None and cl_inv is not None and design_rep:
        cl_not_dom, _, _ = _check_cluster_design_leverage(X, contrast, cl_inv, P, obs_w=cl_w)
        design_rep = design_rep and cl_not_dom

    if pool is None or not pool.cached():
        rows = slice(None) if owned is None else owned
        stats, mu, r_nb, z_scores = _sandwich_inputs(
            Y[rows], X, O[rows], beta[rows], contrast, phi_group[rows],
            phi_raw_group[rows], grp_inv, clusters, cl_inv, P, sw_hw,
            valid_gene[rows], design_rep, rank_x, c_huber, *moments,
            return_scores=(eb_mode == "matrix_eb"),
            obs_weights=cl_w, cluster_rho=cluster_rho,
        )
        if pool is not None:
            # Scatter compact sandwich results into their original gene order.
            full = []
            for value in stats:
                column = np.zeros(G, dtype=value.dtype)
                column[rows] = value
                full.append(column)
            if eb_mode == "matrix_eb" and z_scores is not None:
                z_full = np.zeros((G, P), dtype=np.float64)
                z_full[rows] = z_scores
                stats = pool(*full, phi_group, valid_gene, beta, converged, n_iter_arr, z_full)
            else:
                stats = pool(*full, phi_group, valid_gene, beta, converged, n_iter_arr)
    else:
        stats = pool()
        z_scores = None
    if pool is not None:
        if eb_mode == "matrix_eb" and len(stats) == 14:
            phi_group, valid_gene, beta, converged, n_iter_arr, z_scores = stats[8:]
        else:
            phi_group, valid_gene, beta, converged, n_iter_arr = stats[8:]
    var_sand, model_var_raw, df_eff, mean_mu, cluster_replicated, is_separated, within_range, max_cl_lev = stats[:8]
    firth_converged = np.ones(G, dtype=bool)
    firth_converged[is_separated] = False
    converged &= within_range
    unconv_nonsep = valid_gene & (~converged) & (~is_separated)
    if np.any(unconv_nonsep):
        cluster_replicated = cluster_replicated.copy()
        var_sand = var_sand.copy()
        df_eff = df_eff.copy()
        cluster_replicated[unconv_nonsep] = False
        var_sand[unconv_nonsep] = 1e12
        df_eff[unconv_nonsep] = 1.0
    lfc_raw_log2 = np.einsum("gf,f->g", beta, contrast) * inv_ln2
    if pool is not None:
        mu = np.exp(np.clip(O + ((beta @ X.T) if use_blas_h else np.einsum("gf,nf->gn", beta, X)), -20.0, 40.0))
        r_nb = (Y - mu) / np.sqrt(mu + phi_group[:, grp_inv] * mu * mu)
    # Step 5: Small-N exact Smyth (2004) digamma/trigamma EB variance moderation
    # (excludes non-converged and separated genes from EB completely, and masks extreme clamped ratios when n_apply > 20)
    eb_apply = valid_gene & converged & cluster_replicated & (~is_separated)
    poisson_info = (mu @ XX_flat).reshape(G, F, F) if use_blas_h else np.einsum("gn,ni,nj->gij", mu, X, X)
    poisson_var = np.einsum("i,gij,j->g", contrast, np.linalg.pinv(poisson_info, hermitian=True), contrast)
    var_final, df_post, matrix_eb_info, sep_info = _moderate_sandwich(
        Y, X, O, contrast, mu, phi_group, grp_inv, sw_hw, clusters, P, eb_apply,
        var_sand, model_var_raw, df_eff, mean_mu, poisson_var, eb_mode, eb_small_n_threshold,
        allow_underdispersion, pool=pool, z_scores=z_scores, max_cl_lev=max_cl_lev,
    )
    eb_d0, eb_ran, typical_phi_k, arm_eff, small_arm, asymmetric = sep_info
    K_grp = len(arm_eff)
    robust_two_sided_eb = eb_mode == "robust_two_sided"
    matrix_eb_active = eb_mode == "matrix_eb"
    ref_20 = 20.0 * float(trigamma(20.0))

    lfc_log2 = lfc_raw_log2.copy()
    se_log2 = np.sqrt(np.maximum(var_final, 1e-18)) * inv_ln2
    se_model_log2 = np.sqrt(np.maximum(model_var_raw, 1e-18)) * inv_ln2
    t_stat = lfc_log2 / np.maximum(se_log2, 1e-12)
    p_raw = np.asarray(t_sf_two_sided(t_stat, df_post), dtype=np.float64)

    # Neutralize unreplicated or non-converged (non-separated) genes cleanly
    unrep = valid_gene & ((~cluster_replicated) | ((~converged) & (~is_separated)))
    if np.any(unrep):
        lfc_log2[unrep] = 0.0
        se_log2[unrep] = 1e6
        t_stat[unrep] = 0.0
        df_post[unrep] = 1.0
        p_raw[unrep] = 1.0

    # Neutralize degenerate (all-zero / single-spike) genes cleanly
    if not np.all(valid_gene):
        deg = ~valid_gene
        lfc_log2[deg] = 0.0
        se_log2[deg] = 1e6
        se_model_log2[deg] = 1e6
        t_stat[deg] = 0.0
        df_post[deg] = 1.0
        p_raw[deg] = 1.0

    # Recover boundary estimates with the Jeffreys score. Use profile evidence
    # for the fitted null and retain the model SE floor for shifted hypotheses.
    if np.any(is_separated):
        nonsep = valid_gene & converged & (~is_separated)
        if np.any(nonsep):
            ns_lm = np.log1p(np.maximum(mean_mu[nonsep], 1e-4))
            ns_phi = np.median(phi_group[nonsep], axis=1)
            n_ns = int(np.sum(nonsep))
            n_bins = min(10, max(1, n_ns // 50))
            med_all_phi = float(np.median(ns_phi))
            if n_bins > 1:
                t_qs = np.quantile(ns_lm, np.linspace(0, 1, n_bins + 1))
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

        multiplicity = np.ones(N)
        if clusters is not None:
            multiplicity = np.bincount(cl_inv)[cl_inv]
        unit_w = sw_hw_base / multiplicity
        group_prior = (np.median(phi_group[nonsep], axis=0) if np.any(nonsep)
                       else np.full(phi_group.shape[1], med_all_phi))

        train = nonsep if owned is None else nonsep & owned
        rho = 1.0
        if pool is not None:
            icc = np.zeros((G, 2))
            arm_raw = np.zeros((G, 2))
        if clusters is not None:
            residuals = np.clip(r_nb[train], -C_DISP, C_DISP)
            if pool is None:
                rho = _donor_icc(X, residuals, cl_inv, np.bincount(cl_inv))
            else:
                icc[train] = _donor_icc(X, residuals, cl_inv, np.bincount(cl_inv), per_gene=True)

        # Canonical arm zero contains the first observation in every layout.
        design_arm_prior = None
        use_arm_prior = False
        if groups is None and np.any(nonsep):
            design_rows, arms = np.unique(X, axis=0, return_inverse=True)
            if len(design_rows) == 2:
                arms = (arms.ravel() != arms.ravel()[0]).astype(int)
                sizes = np.bincount(arms)
                unequal = max(sizes) > 1.5 * min(sizes)
                use_arm_prior = unequal and min(sizes) <= 3
                if np.any(train) and (use_arm_prior or (pool is not None and unequal)):
                    _, _, raw = _estimate_group_dispersions_with_raw(
                        Y[train], mu[train], groups=arms, prior_df=0.0,
                        hat_h=h_ols, moments=disp_moments)
                    if pool is None:
                        design_arm_prior = np.median(raw, axis=0)
                    else:
                        arm_raw[train] = raw
        if pool is not None:
            icc, arm_raw = pool(icc, arm_raw)
            num, den = np.sum(icc, axis=0)
            rho = float(np.clip(num / den, 0, 1)) if den > 0 else 1.
            if use_arm_prior:
                design_arm_prior = np.median(arm_raw[nonsep], axis=0)

        def _fit_firth(
            y_g: np.ndarray, o_g: np.ndarray, b_init: np.ndarray, phi_f: np.ndarray, max_it: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
            b = b_init.copy()
            firth_ok = False
            for _ in range(max_it):
                mu_1 = np.exp(np.clip(o_g + X @ b, -20.0, 40.0))
                denom_1 = 1.0 + phi_f * mu_1
                v_1 = mu_1 * denom_1
                sd_1 = np.sqrt(v_1)
                w_fish = unit_w * (mu_1 / denom_1)
                H_fish = (X.T * w_fish[None, :]) @ X
                B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
                h_1 = np.clip(w_fish * np.sum((X @ B_fish) * X, axis=1), 0.0, 1.0)
                r_1 = (y_g - mu_1) / sd_1
                if np.isfinite(c_huber):
                    a_1, m_1, _ = huber_three(mu_1, phi_f, c=c_huber)
                    psi_1 = np.clip(r_1, -c_huber, c_huber) - a_1
                    m_1 = np.maximum(m_1, 1e-8)
                else:
                    psi_1 = r_1
                    m_1 = np.ones(N)
                g_sc = unit_w * (mu_1 / sd_1) * psi_1 + 0.5 * h_1 / denom_1
                grad = g_sc @ X
                bw_1 = unit_w * (mu_1 / denom_1) * m_1
                H_b = (X.T * bw_1[None, :]) @ X + 1e-10 * np.eye(F)
                try:
                    delta = np.linalg.solve(H_b, grad)
                except np.linalg.LinAlgError:
                    delta = np.linalg.lstsq(H_b, grad, rcond=None)[0]
                ms = float(np.max(np.abs(X @ delta)))
                if ms > 2.0:
                    delta *= 2.0 / ms
                b = b + delta
                max_app = min(ms, 2.0)
                if math.isfinite(max_app) and max_app < 1e-6:
                    firth_ok = True
                    break
            mu_1 = np.exp(np.clip(o_g + X @ b, -20.0, 40.0))
            denom_1 = 1.0 + phi_f * mu_1
            w_fish = unit_w * (mu_1 / denom_1)
            H_fish = (X.T * w_fish[None, :]) @ X
            B_fish = np.linalg.pinv(H_fish, rcond=1e-12, hermitian=True)
            h_1 = np.clip(w_fish * np.sum((X @ B_fish) * X, axis=1), 0.0, 1.0)
            if not bool(np.all(np.isfinite(b))):
                firth_ok = False
            return b, mu_1, h_1, firth_ok

        cl_layout_sep = _build_cluster_csr_layout(cl_inv, P, F) if clusters is not None else None
        for g in np.flatnonzero(is_separated if owned is None else is_separated & owned):
            y_g, o_g = Y[g], O[g]
            b_init = ((np.log(y_g + 0.5) - o_g) @ X) @ XtX_inv.T
            pilot = float(np.clip(_lookup_trend(float(np.mean(y_g))), 1e-4, 20.0))
            b_f, mu_f, h_f, _ = _fit_firth(y_g, o_g, b_init, np.full(N, pilot), 20)
            # Estimate each expressed arm from bounded Pearson residuals.
            # An empty arm gets its own across-gene dispersion prior.
            for k in range(phi_group.shape[1]):
                arm = grp_inv == k
                pos = arm & (mu_f > 0.5)
                if not np.any(y_g[arm] > 0) or not np.any(pos):
                    phi_group[g, k] = group_prior[k]
                    continue
                m = mu_f[pos]
                trend = _lookup_trend(float(np.mean(m)))
                resid2 = np.minimum((y_g[pos] - m)**2 / np.maximum(1 - h_f[pos], 0.25),
                                    C_DISP**2 * (m + pilot * m**2))
                emp = np.clip(np.sum((resid2 - m) / multiplicity[pos]) /
                              np.sum(m**2 / multiplicity[pos]), 1e-4, 20.0)
                d = max(float(np.sum(1 / multiplicity[pos] - h_f[pos])), 1.0)
                phi_group[g, k] = np.clip((d * emp + PRIOR_DF * trend) / (d + PRIOR_DF), 1e-4, 20.0)
            if design_arm_prior is not None:
                for j, prior in enumerate(design_arm_prior):
                    if not np.any(y_g[arms == j] > 0):
                        phi_group[g, 0] = max(phi_group[g, 0], prior)
            phi_f = phi_group[g, grp_inv]
            b_f, mu_f, h_f, firth_conv = _fit_firth(y_g, o_g, b_f, phi_f, 25)
            firth_converged[g] = bool(firth_conv)
            beta[g] = b_f
            sd = np.sqrt(mu_f * (1 + phi_f * mu_f))
            r = (y_g - mu_f) / sd
            a, m, q2 = huber_three(mu_f, phi_f, c_huber)
            psi = np.clip(r, -c_huber, c_huber) - a
            bw = unit_w * (mu_f / sd)**2 * np.maximum(m, 1e-8)
            mw = multiplicity * (unit_w * mu_f / sd)**2 * np.maximum(q2 - a*a, 1e-12)
            score = unit_w * (mu_f / sd) * psi
            if clusters is not None:
                rep, vcr, mvar, df = _cr2_single_gene_firth(
                    X, contrast, cl_inv, P, bw, score, mw, cl_layout=cl_layout_sep
                )
                cluster_replicated[g] = rep
                variance = max(vcr, mvar)
            else:
                cluster_replicated[g] = True
                v = np.linalg.solve((X.T * bw) @ X + 1e-8 * np.eye(F), contrast)
                mvar = max(float(np.sum(mw * (X @ v)**2)), 1e-18)
                d = max(float(np.sum(1.0 - h_f)), 1.0)
                ql = np.sum(np.minimum(r*r, C_DISP**2)) / d
                d0 = min(eb_d0, 50.0) if (eb_ran and (not robust_two_sided_eb) and small_arm > 3.000001) else 0.0
                variance = mvar * max(1.0, (d * ql + d0) / (d + d0))
                df = max(1.0, small_arm - 1.0) if asymmetric else d + d0
            if clusters is None:
                k = np.inf
                for k_idx in range(K_grp):
                    if np.isfinite(arm_eff[k_idx]):
                        ph = max(
                            float(phi_group[g, k_idx]),
                            float(typical_phi_k[k_idx]) if (eb_ran and not robust_two_sided_eb) else 0.0,
                            1e-4,
                        )
                        k = min(k, float(arm_eff[k_idx]) / ph)
                if np.isfinite(k) and k < 20.:
                    variance *= max(1., k * float(trigamma(k)) / ref_20)
                    df = min(df, max(1., k))
            se_model_log2[g] = math.sqrt(mvar) * inv_ln2
            cluster_replicated[g] &= design_rep and firth_conv
            if not cluster_replicated[g]:
                lfc_log2[g], se_log2[g], t_stat[g], df_post[g], p_raw[g] = 0., 1e6, 0., 1., 1.
                continue
            lfc_log2[g] = float(b_f @ contrast) * inv_ln2
            se_log2[g] = math.sqrt(variance) * inv_ln2
            robust_w = unit_w * np.minimum(1.0, c_huber / np.maximum(abs(r), 1e-15))
            mu0, null_conv = _separation_null(X, contrast, o_g, y_g, phi_f, b_f, robust_w)
            if not null_conv:
                cluster_replicated[g] = False
                lfc_log2[g], se_log2[g], t_stat[g], df_post[g], p_raw[g] = 0., 1e6, 0., 1., 1.
                continue
            # Stable difference of the two NB deviances at the same dispersion.
            change = 2 * (y_g * np.log(mu_f / mu0) -
                          (y_g + 1 / phi_f) * np.log1p(phi_f * (mu_f - mu0) / (1 + phi_f * mu0)))
            independent = multiplicity
            deff = 1.0 + (independent - 1.0) * rho
            dev = max(float(np.sum(robust_w * independent / deff * change)), 0.)
            if clusters is not None:
                den = 1 + phi_f * mu0
                slope = huber_three(mu0, phi_f, c_huber)[1]
                w0 = unit_w * mu0 / den * np.maximum(slope, 1e-8)
                rep0, _, _, df = _cr2_single_gene_firth(
                    X, contrast, cl_inv, P, w0, score, mw, cl_layout=cl_layout_sep, need_var=False
                )
                if not rep0:
                    cluster_replicated[g] = False
                    lfc_log2[g], se_log2[g], t_stat[g], df_post[g], p_raw[g] = 0., 1e6, 0., 1., 1.
                    continue
            else:
                # In the gamma-Poisson model the relative biological variance
                # of an arm mean is phi/n. Limit reference precision accordingly.
                effective_arm = small_arm
                for side in (np.maximum(design_load, 0), np.maximum(-design_load, 0)):
                    if side @ side > 1e-12 * load_energy:
                        load = side * robust_w
                        effective_arm = min(effective_arm, load.sum()**2 / (load @ load))
                arm_ratio = (effective_arm / small_arm) if small_arm > 0.0 else 1.0
                shape_sep = np.inf
                for k_idx in range(K_grp):
                    if np.isfinite(arm_eff[k_idx]):
                        pb = max(float(group_prior[k_idx]), float(phi_group[g, k_idx]), 1e-4)
                        shape_sep = min(shape_sep, (arm_ratio * float(arm_eff[k_idx])) / pb)
                if np.isfinite(shape_sep):
                    df = min(df, max(1., shape_sep))
            t_abs = np.sqrt(dev * mvar / variance)
            t_stat[g] = np.sign(lfc_log2[g]) * t_abs
            if t_abs >= 1e-12 and lfc_log2[g] != 0:
                se_log2[g] = max(se_log2[g], abs(lfc_log2[g]) / t_abs)
            df_post[g] = df
            p_raw[g] = float(t_sf_two_sided(float(t_stat[g]), float(df)))

    mu = np.exp(np.clip(O + ((beta @ X.T) if use_blas_h else np.einsum("gf,nf->gn", beta, X)), -20.0, 40.0))

    lfc_log2 *= contrast_scale
    se_log2[valid_gene & cluster_replicated] *= contrast_scale
    se_model_log2[valid_gene] *= contrast_scale
    for result in (lfc_log2, se_log2, se_model_log2, t_stat, df_post, p_raw, beta, mu, phi_group, phi_raw_group):
        result[invalid_input] = np.nan
    phi_mat = phi_group[:, grp_inv]
    converged[invalid_input] = False
    firth_converged[invalid_input] = False
    is_sep_out = np.asarray(is_separated, dtype=bool).copy()
    is_sep_out[invalid_input] = False

    beta = beta @ transform.T
    if null_vectors is not None:
        beta -= (beta @ null_vectors) @ null_vectors.T
    beta /= col_scale
    if const.size:
        beta[:, intercept] -= beta @ shift_ratio
    if implicit is not None:
        k, u = implicit
        level = beta[:, k].copy()
        beta[:, k] = 0.
        beta += level[:, None] * u
    out_dict = {
        "testable": valid_gene & cluster_replicated & (converged | is_separated),
        "beta": beta,
        "lfc_log2": lfc_log2,
        "se_log2": se_log2,
        "se_model_log2": se_model_log2,
        "t_stat": t_stat,
        "df_eff": df_post,
        "p_raw": p_raw,
        "mu": mu,
        "phi_mat": phi_mat,
        "phi_group": phi_group,
        "phi_raw_group": phi_raw_group,
        "sample_weights": sample_w,
        "converged": converged,
        "firth_converged": firth_converged,
        "is_separated": is_sep_out,
        "n_iter": n_iter_arr,
        "n_clusters": np.array([n_clusters], dtype=np.int64),
    }
    if matrix_eb_active:
        if _meb_sink is not None:
            _meb_sink["info"] = matrix_eb_info
        if owned is None:
            out_dict["matrix_eb_info"] = matrix_eb_info
    return out_dict


def _sandwich_inputs(Y, X, O, beta, contrast, phi_group, phi_raw_group, groups, clusters,
                     inverse, n_clusters, sw_hw, valid_gene, design_rep, rank_x, c_huber,
                     huber_moments, disp_moments, *, return_scores=False,
                     obs_weights=None, cluster_rho=0.0):
    G, N = Y.shape
    F = X.shape[1]
    diag_idx = np.arange(F)
    C_DISP, PRIOR_DF = 2.5, 4.0
    grp_inv, cl_inv, P = groups, inverse, n_clusters
    obs_w_arr = None if obs_weights is None else np.asarray(obs_weights, dtype=np.float64).reshape(-1)
    cl_masks = [np.flatnonzero(cl_inv == p_idx) for p_idx in range(P)] if (clusters is not None and cl_inv is not None) else None
    disp_exact = getattr(disp_moments, "exact", disp_moments)
    use_blas_s = (obs_w_arr is not None) or (N >= 64)
    phi_mat = phi_group[:, grp_inv]
    mu = np.exp(np.clip(O + ((beta @ X.T) if use_blas_s else np.einsum("gf,nf->gn", beta, X)), -20.0, 40.0))
    V_nb = mu + phi_mat * mu * mu
    sd_nb = np.sqrt(V_nb)
    r_nb = (Y - mu) / sd_nb

    _hm_cols = getattr(huber_moments, "eval_cols", None)
    _dm_cols = getattr(disp_moments, "eval_cols", None)

    u_first_s = u_inv_s = None
    if G > 0 and N >= 16 and bool(np.all(O == O[:1])):
        key_s = np.column_stack([X, O[0], grp_inv.astype(np.float64)])
        _, ufs_c, uis_c = np.unique(key_s, axis=0, return_index=True, return_inverse=True)
        if ufs_c.size <= N // 4:
            u_first_s, u_inv_s = ufs_c, uis_c

    def huber_col(mu_a, phi_a, c_a, col):
        if u_first_s is not None and mu_a.ndim == 2 and mu_a.shape[1] == N:
            mu_u = mu_a[:, u_first_s]
            phi_u = phi_a[:, u_first_s] if (np.ndim(phi_a) == 2 and phi_a.shape[1] == N) else phi_a
            val_u = _hm_cols(mu_u, phi_u, c_a, (col,))[0] if _hm_cols is not None else huber_moments(mu_u, phi_u, c_a)[col]
            return val_u[:, u_inv_s]
        if _hm_cols is not None:
            return _hm_cols(mu_a, phi_a, c_a, (col,))[0]
        return huber_moments(mu_a, phi_a, c_a)[col]

    def disp_q2(mu_a, phi_a, c_a):
        if _dm_cols is not None:
            return _dm_cols(mu_a, phi_a, c_a, (2,))[0]
        return disp_moments(mu_a, phi_a, c_a)[2]

    if np.isfinite(c_huber):
        if u_first_s is not None:
            mu_u, phi_u = mu[:, u_first_s], phi_mat[:, u_first_s]
            if _hm_cols is not None:
                a_u, m_u, q2_u, r1m_u = _hm_cols(mu_u, phi_u, c_huber, (0, 1, 2, 3))
            else:
                a_u, m_u, q2_u, r1m_u, _, _ = huber_moments(mu_u, phi_u, c=c_huber)
            a_f, m_f, q2_f, r1m_f = a_u[:, u_inv_s], m_u[:, u_inv_s], q2_u[:, u_inv_s], r1m_u[:, u_inv_s]
        elif _hm_cols is not None:
            a_f, m_f, q2_f, r1m_f = _hm_cols(mu, phi_mat, c_huber, (0, 1, 2, 3))
        else:
            a_f, m_f, q2_f, r1m_f, _, _ = huber_moments(mu, phi_mat, c=c_huber)
        psi_adj = np.clip(r_nb, -c_huber, c_huber) - a_f
        m_f = np.maximum(m_f, 1e-8)
        var_psi_f = np.maximum(q2_f - a_f * a_f, 1e-12)
    else:
        psi_adj = r_nb
        m_f = np.ones_like(mu)
        var_psi_f = np.ones_like(mu)
        r1m_f = np.zeros_like(mu)

    # Step 4: Exact Bread B_g, Full (F+K)x(F+K) Misspecification-Robust Schur-Complement Stefanski-Boos & CR2/HC3 Sandwich
    u_scalar = sw_hw[None, :] * (mu / sd_nb) * psi_adj
    bread_w = sw_hw[None, :] * (mu * mu / V_nb) * m_f
    meat_model_w = (sw_hw[None, :] ** 2) * (mu * mu / V_nb) * var_psi_f

    XX_flat = np.ascontiguousarray((X[:, :, None] * X[:, None, :]).reshape(N, F * F)) if use_blas_s else None
    H_all = (bread_w @ XX_flat).reshape(G, F, F) if use_blas_s else np.einsum("gn,ni,nj->gij", bread_w, X, X)
    H_reg = H_all.copy()
    H_reg[:, diag_idx, diag_idx] += 1e-8
    try:
        B_all = np.linalg.inv(H_reg)
    except np.linalg.LinAlgError:
        B_all = np.array([np.linalg.pinv(H_reg[g]) for g in range(G)])

    v_g = np.matmul(B_all, contrast) if use_blas_s else np.einsum("gij,j->gi", B_all, contrast)
    xv = (v_g @ X.T) if use_blas_s else np.einsum("nf,gf->gn", X, v_g)
    model_var_raw = np.maximum(np.sum(meat_model_w * xv * xv, axis=1), 1e-18)
    BX_all = np.swapaxes(np.matmul(B_all, X.T), 1, 2) if use_blas_s else np.einsum("gij,nj->gni", B_all, X)
    h_raw_all = np.clip(bread_w * np.sum(BX_all * X[None, :, :], axis=2), 0.0, 1.0)
    stud_f_all = 1.0 / np.sqrt(np.maximum(1.0 - np.minimum(h_raw_all, 0.75), 0.25))

    sb_active = np.zeros(G, dtype=bool)
    v_tilde = v_g.copy()
    a_bp_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = []
    if np.isfinite(c_huber):
        K_grp = phi_group.shape[1]
        A_tilde = H_reg.copy()
        direct_beta = np.zeros((G, K_grp, F))
        coupling = {}
        # Differentiate log(w) including Huber's expected slope m(mu, phi).
        step = 1e-4
        def log_weight(m, p):
            slope = np.maximum(huber_col(m, p, c_huber, 1), 1e-8)
            return np.log(m * slope / (1 + m*p))
        dlogw_eta = (log_weight(mu*np.exp(step), phi_mat) -
                     log_weight(mu*np.exp(-step), phi_mat)) / (2*step)
        dlogw_phi = (log_weight(mu, phi_mat*np.exp(step)) -
                     log_weight(mu, phi_mat*np.exp(-step))) / (2*step*phi_mat)
        for k in range(K_grp):
            idx_k = np.where(grp_inv == k)[0]
            nk = len(idx_k)
            if nk < 2:
                a_bp_list.append((idx_k, np.zeros((G, F)), np.zeros(G), np.zeros((G, nk)), None))
                continue
            if obs_w_arr is None:
                wk_norm = None
                n_eff_k = float(nk)
            else:
                wk_raw = np.maximum(obs_w_arr[idx_k], 0.0)
                wk_sum = float(np.sum(wk_raw))
                if wk_sum > 0.0:
                    wk_norm = wk_raw / wk_sum
                    wk_sq = float(np.sum(wk_norm * wk_norm))
                    n_eff_k = (1.0 / wk_sq) if wk_sq > 0.0 else float(nk)
                else:
                    wk_norm = None
                    n_eff_k = float(nk)
            muk = mu[:, idx_k]
            pk = phi_group[:, k]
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

            muk_const = (nk > 1) and bool(np.all(muk[:, 1:] == muk[:, :1]))
            if muk_const:
                muk_1 = muk[:, :1]
                a_hi = huber_col(muk_1, p_hi[:, None], c_huber, 0)
                a_lo = huber_col(muk_1, p_lo[:, None], c_huber, 0)
                da_dphi = (a_hi - a_lo) * inv_d2[:, None]
            else:
                a_hi = huber_col(muk, p_hi[:, None], c_huber, 0)
                a_lo = huber_col(muk, p_lo[:, None], c_huber, 0)
                da_dphi = (a_hi - a_lo) * inv_d2[:, None]
            in_b = (np.abs(rk_raw) <= c_huber).astype(np.float64)
            r1_blend = w_nb * r1m_f[:, idx_k] + w_emp * (in_b * rk_raw + psi_adj[:, idx_k])
            abp_sc = sw_hw[None, idx_k] * (muk / sdk) * ((muk / (2.0 * denom_p)) * r1_blend + da_dphi)
            A_bp_k = (abp_sc @ X[idx_k]) if use_blas_s else np.einsum("gn,nf->gf", abp_sc, X[idx_k])

            ck = _disp_c_eff(muk, C_DISP)
            if muk_const:
                ck_1 = ck[:, :1]
                q2_d = disp_q2(muk_1, pk[:, None], ck_1)
                q2_hi = disp_q2(muk_1, p_hi[:, None], ck_1)
                q2_lo = disp_q2(muk_1, p_lo[:, None], ck_1)
            else:
                q2_d = disp_q2(muk, pk[:, None], ck)
                q2_hi = disp_q2(muk, p_hi[:, None], ck)
                q2_lo = disp_q2(muk, p_lo[:, None], ck)
            dq2_dphi = (q2_hi - q2_lo) * inv_d2[:, None]
            in_d = (np.abs(rk_disp) <= ck).astype(np.float64)
            r2_obs = in_d * rk_disp * rk_disp
            # Only the observed term is studentized. The centering q2 and
            # its derivatives use the unscaled cutoff of the dispersion solver.
            _, _, cut_q2, r1m_d, r2m_d, _ = disp_exact(muk, pk[:, None], ck / sfk)
            r2m_d *= sfk**2
            if wk_norm is None:
                H_pp_nb = np.mean((muk / denom_p) * r2m_d + dq2_dphi, axis=1)
                H_pp_emp = np.mean((muk / denom_p) * r2_obs + dq2_dphi, axis=1)
            else:
                H_pp_nb = ((muk / denom_p) * r2m_d + dq2_dphi) @ wk_norm
                H_pp_emp = ((muk / denom_p) * r2_obs + dq2_dphi) @ wk_norm
            H_pp_blend = w_nb * H_pp_nb + w_emp * H_pp_emp
            H_pp = np.where(H_pp_nb > 1e-4, np.maximum(H_pp_blend, 0.20 * H_pp_nb), 0.0)

            # Differentiate the centering moment and adaptive cutoff at fixed phi.
            if muk_const:
                mu_hi_1, mu_lo_1 = muk_1 * np.exp(step), muk_1 * np.exp(-step)
                c_hi_1, c_lo_1 = _disp_c_eff(mu_hi_1, C_DISP), _disp_c_eff(mu_lo_1, C_DISP)
                dq_eta = (disp_q2(mu_hi_1, pk[:, None], c_hi_1) -
                          disp_q2(mu_lo_1, pk[:, None], c_lo_1)) / (2*step)
                dc_eta = (c_hi_1 - c_lo_1) / (2*step)
            else:
                mu_hi, mu_lo = muk * np.exp(step), muk * np.exp(-step)
                c_hi, c_lo = _disp_c_eff(mu_hi, C_DISP), _disp_c_eff(mu_lo, C_DISP)
                dq_eta = (disp_q2(mu_hi, pk[:, None], c_hi) -
                          disp_q2(mu_lo, pk[:, None], c_lo)) / (2*step)
                dc_eta = (c_hi - c_lo) / (2*step)
            fac = (1.0 + 2.0 * pk[:, None] * muk) / denom_p
            # E[1_out] from E[psi^2] and E[r^2 1_in] at c/sf.
            cut_q2 *= sfk**2
            p_out = np.clip((cut_q2 - r2m_d) / (ck*ck), 0, 1)
            apb_nb = (2 * muk/sdk * sfk**2 * r1m_d + fac*r2m_d + dq_eta
                      - 2*ck*dc_eta*p_out)
            apb_emp = (2 * muk/sdk * sfk * in_d * rk_disp + fac*r2_obs + dq_eta
                       - 2*ck*dc_eta*(1-in_d))
            hat_grad = _hat_score_gradient(X, bread_w, BX_all, h_raw_all, idx_k, r2_obs, group_weights=wk_norm)
            apb_mix = w_nb * apb_nb + w_emp * apb_emp
            if wk_norm is None:
                direct_beta[:, k] = (
                    ((apb_mix @ X[idx_k]) / nk - (hat_grad * dlogw_eta) @ X)
                    if use_blas_s
                    else (np.einsum("gn,nf->gf", apb_mix, X[idx_k]) / nk - np.einsum("gn,nf->gf", hat_grad * dlogw_eta, X))
                )
            else:
                direct_beta[:, k] = ((wk_norm[None, :] * apb_mix) @ X[idx_k]) - (hat_grad * dlogw_eta) @ X
            coupling[k] = np.stack([-np.sum((hat_grad*dlogw_phi)[:, grp_inv == j], axis=1)
                                    for j in range(K_grp)], axis=1)

            w_prior = (PRIOR_DF / (PRIOR_DF + max(n_eff_k - 1.0, 1.0))) if (n_eff_k < 100.0 and PRIOR_DF > 0.0) else 0.0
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

        # S maps the diagonal raw-dispersion score to the moderated parameter.
        # For L = -dU/dphi through the hats, the full response is (I + S L)^-1 S.
        active_k = [k for k in coupling if np.any(a_bp_list[k][2])]
        if active_k:
            S = np.stack([a_bp_list[k][2] for k in active_k], axis=1)
            L = np.stack([coupling[k][:, active_k] for k in active_k], axis=1)
            system = np.eye(len(active_k))[None, :, :] + S[:, :, None] * L
            cross = np.stack([a_bp_list[k][1] for k in active_k], axis=1)
            try:
                adjusted = np.linalg.solve(system.transpose(0, 2, 1), cross)
            except np.linalg.LinAlgError:
                adjusted = np.array([np.linalg.lstsq(m.T, rhs, rcond=None)[0]
                                     for m, rhs in zip(system, cross)])
            for j, k in enumerate(active_k):
                idx, _, sensitivity, score, wk_n = a_bp_list[k]
                abp = adjusted[:, j]
                a_bp_list[k] = (idx, abp, sensitivity, score, wk_n)
                A_tilde -= sensitivity[:, None, None] * np.einsum("gi,gj->gij", abp, direct_beta[:, k])

        v_tilde = v_g.copy()
        solved_mask = np.zeros(G, dtype=bool)
        c_rhs = np.broadcast_to(contrast, (G, F))[:, :, None]
        try:
            vt_cand = np.linalg.solve(np.swapaxes(A_tilde, 1, 2), c_rhs)[:, :, 0]
            fin_vt = np.all(np.isfinite(vt_cand), axis=1)
            nv_g = np.sum(v_g * v_g, axis=1)
            nv_t = np.sum(vt_cand * vt_cand, axis=1)
            solved_mask = fin_vt & (nv_t <= 100.0 * np.maximum(nv_g, 1e-24))
            v_tilde[solved_mask] = vt_cand[solved_mask]
        except np.linalg.LinAlgError:
            for g in range(G):
                if not valid_gene[g]:
                    continue
                try:
                    vt_g = np.linalg.solve(A_tilde[g].T, contrast)
                    if np.all(np.isfinite(vt_g)) and float(np.dot(vt_g, vt_g)) <= 100.0 * max(float(np.dot(v_g[g], v_g[g])), 1e-24):
                        v_tilde[g] = vt_g
                        solved_mask[g] = True
                except np.linalg.LinAlgError:
                    pass

        sb_active = solved_mask.copy()
        if clusters is None:
            xv_t = np.einsum("nf,gf->gn", X, v_tilde)
            u_joint = u_scalar * xv_t
            for idx_k, A_bp_k, s_k, psi_phi_k, wk_n in a_bp_list:
                nk = len(idx_k)
                if nk < 2:
                    continue
                v_dot_abp = np.sum(v_tilde * A_bp_k, axis=1)
                if wk_n is None:
                    coef = np.where(solved_mask & (s_k > 0.0), (-s_k * v_dot_abp) / float(nk), 0.0)
                    u_joint[:, idx_k] += coef[:, None] * psi_phi_k
                else:
                    coef = np.where(solved_mask & (s_k > 0.0), -s_k * v_dot_abp, 0.0)
                    u_joint[:, idx_k] += (coef[:, None] * wk_n[None, :]) * psi_phi_k
    elif clusters is None:
        u_joint = u_scalar * xv

    cluster_replicated = np.full(G, design_rep, dtype=bool)
    z_scores: np.ndarray | None = None
    max_cl_lev = np.zeros(G, dtype=np.float64)
    if clusters is None:
        # Exact unbiased HC2 (= m_p = 1 special case of Bell-McCaffrey CR2)
        h_raw = h_raw_all
        max_cl_lev = np.max(h_raw, axis=1) if N > 0 else np.zeros(G, dtype=np.float64)
        denom_sq = np.maximum(1.0 - h_raw, 1e-6)
        denom = np.sqrt(denom_sq)
        z_hc2 = u_joint / denom
        if return_scores:
            z_scores = z_hc2
        var_sand = np.sum(z_hc2 * z_hc2, axis=1)

        d_i = bread_w * xv * xv
        act_i = d_i > 1e-30
        a_i_sq = np.where(act_i, 1.0 / denom_sq, 0.0)
        k_ii = a_i_sq * d_i * np.maximum(1.0 - h_raw, 0.0)
        tr_k = np.sum(k_ii, axis=1)
        gBg = d_i * h_raw
        diag_corr = np.sum(k_ii * k_ii - (a_i_sq * a_i_sq) * (gBg * gBg), axis=1)
        gw = a_i_sq * bread_w * d_i
        G_sum = np.einsum("gn,ni,nj->gij", gw, X, X)
        BG = np.einsum("gij,gjk->gik", B_all, G_sum)
        tr_bg2 = np.einsum("gij,gji->g", BG, BG)
        tr_k2 = np.maximum(diag_corr + tr_bg2, 1e-30)
        df_raw = np.where(tr_k > 1e-30, (tr_k * tr_k) / tr_k2, 1.0)
        eig, basis = np.linalg.eigh(H_all)
        identified = eig > 1e-12 * eig[:, -1:]
        projection = np.einsum("gij,i->gj", basis, contrast)
        null_energy = np.sum(np.where(identified, 0.0, projection**2), axis=1)
        info = np.sum(d_i, axis=1, keepdims=True)
        unit = ((h_raw >= _CR2_UNIT_LEV_CUTOFF) & (d_i > 1e-8 * info)) | ((h_raw > 0.99) & (d_i > 0.5 * info))
        cluster_replicated &= ((df_raw >= 1.0 - 1e-5) & (null_energy <= 1e-16 * (contrast @ contrast))
                               & (np.sum(identified, axis=1) < N) & ~np.any(unit, axis=1))
        df_eff = np.clip(df_raw, 1.0, max(1, N - rank_x))
        var_sand = np.maximum(var_sand, 1e-6 * model_var_raw)
    else:
        # Exact O(P F^2 + F^3) Full-Matrix Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
        # + Exact Contrast-Specific Independent-Cluster Replication Guard!

        H_sym = 0.5 * (H_all + np.swapaxes(H_all, 1, 2))
        eig_h, U_h = np.linalg.eigh(H_sym)
        d_max = np.max(eig_h, axis=1)
        tol_rank = 1e-12 * np.maximum(d_max, 0.0)
        pos_h = eig_h > tol_rank[:, None]
        c_proj = np.einsum("gfi,f->gi", U_h, contrast)
        c_null2 = np.sum(np.where(~pos_h, c_proj * c_proj, 0.0), axis=1)
        c_norm2 = max(float(np.dot(contrast, contrast)), 1e-30)
        replicated = (d_max > 1e-30) & np.isfinite(d_max) & (c_null2 <= 1e-16 * c_norm2)

        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
        sq_h = np.where(pos_h, np.sqrt(np.maximum(eig_h, 0.0)), 0.0)
        B_half = np.einsum("gfi,gi,gji->gfj", U_h, inv_sq, U_h)
        H_half = np.einsum("gfi,gi,gji->gfj", U_h, sq_h, U_h)
        v_w = np.einsum("gij,j->gi", B_half, contrast)
        v_norm2 = np.sum(v_w * v_w, axis=1)
        replicated &= v_norm2 > 1e-30
        v_sb = np.where(sb_active[:, None], np.einsum("gij,gj->gi", H_half, v_tilde), v_w)

        psi_phi_full = np.zeros((G, N), dtype=np.float64)
        wk_sb_full = np.zeros(N, dtype=np.float64)
        for idx_k, _, _, psi_phi_k, wk_n in a_bp_list:
            if len(idx_k) >= 2:
                psi_phi_full[:, idx_k] = psi_phi_k
                wk_sb_full[idx_k] = (1.0 / float(len(idx_k))) if wk_n is None else wk_n

        sum_z2 = np.zeros(G, dtype=np.float64)
        tr_k = np.zeros(G, dtype=np.float64)
        sum_ab2 = np.zeros(G, dtype=np.float64)
        sum_ab_b2 = np.zeros(G, dtype=np.float64)
        n_active_cl = np.zeros(G, dtype=np.int64)
        G_sum = np.zeros((G, F, F), dtype=np.float64)
        if return_scores:
            z_scores = np.zeros((G, P), dtype=np.float64)

        for p_idx in range(P):
            c_mask = cl_masks[p_idx]
            w_p = bread_w[:, c_mask]
            X_p = X[c_mask]
            has_w = np.any(w_p > 0.0, axis=1)
            M_p = (w_p @ XX_flat[c_mask]).reshape(G, F, F) if use_blas_s else np.einsum("gm,mi,mj->gij", w_p, X_p, X_p)
            g_p = (u_scalar[:, c_mask] @ X_p) if use_blas_s else np.einsum("gn,nf->gf", u_scalar[:, c_mask], X_p)
            if np.any(sb_active):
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
                    fac = np.where(sb_active & (s_k > 0.0), -s_k * cl_psi_k, 0.0)
                    g_p = g_p + fac[:, None] * A_bp_k

            bg_p = np.einsum("gij,gj->gi", B_half, g_p)
            S_p = np.matmul(np.matmul(B_half, M_p), B_half)
            S_p = 0.5 * (S_p + np.swapaxes(S_p, 1, 2))
            lam_p, Q_p = np.linalg.eigh(S_p)

            vt = np.einsum("gfi,gf->gi", Q_p, v_w)
            vsb_t = np.einsum("gfi,gf->gi", Q_p, v_sb)
            bg_t = np.einsum("gfi,gf->gi", Q_p, bg_p)

            coupled_p = (vt * vt) > 1e-8 * v_norm2[:, None]
            eig_c_p = np.max(np.where(coupled_p, np.maximum(lam_p, 0.0), 0.0), axis=1)
            max_cl_lev = np.maximum(max_cl_lev, eig_c_p)

            is_unit = lam_p >= _CR2_UNIT_LEV_CUTOFF
            proj_unit_sq = np.sum(np.where(is_unit, vt * vt, 0.0), axis=1)
            replicated &= (~has_w) | (proj_unit_sq <= 1e-8 * v_norm2)
            cl_info = np.sum(np.maximum(lam_p, 0.0) * (vt * vt), axis=1)
            replicated &= ~((eig_c_p > 0.99) & (cl_info > 0.5 * v_norm2))
            n_active_cl += (has_w & (cl_info > 1e-30 * v_norm2)).astype(np.int64)

            lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            d_sb = np.where(is_unit, np.where(sb_active[:, None], 1.0, 0.0), inv_s)
            s_p_w = np.sum(d_sb * vsb_t * bg_t, axis=1)
            s_p_now = np.sum(v_sb * bg_p, axis=1)
            s_p = np.where(has_w, s_p_w, s_p_now)
            if z_scores is not None:
                z_scores[:, p_idx] = s_p
            sum_z2 += s_p * s_p

            a_t = np.where(has_w[:, None], inv_s * vt, 0.0)
            b_t = lj * a_t
            ab = np.sum(a_t * b_t, axis=1)
            b2 = np.sum(b_t * b_t, axis=1)
            tr_k += ab - b2
            sum_ab2 += ab * ab
            sum_ab_b2 += ab * b2
            b_p = np.einsum("gfi,gi->gf", Q_p, b_t)
            G_sum += np.einsum("gi,gj->gij", b_p, b_p)

        g_frob2 = np.sum(G_sum * G_sum, axis=(1, 2))
        tr_k2 = np.maximum(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
        df_raw = np.where((tr_k > 1e-30) & (tr_k2 > 1e-30), (tr_k * tr_k) / np.maximum(tr_k2, 1e-30), 0.0)

        cluster_replicated = replicated & (n_active_cl >= 2) & (df_raw >= 1.0 - 1e-5)
        var_sand = np.where(cluster_replicated, np.maximum(sum_z2, 1e-6 * model_var_raw), 1e12)
        df_eff = np.where(cluster_replicated, np.clip(df_raw, 1.0, max(1.0, float(P - 1))), 1.0)

    predictor_variance = np.sum(BX_all * X, axis=2)
    mean_mu = np.mean(mu, axis=1)
    within_range = np.all(O + ((beta @ X.T) if use_blas_s else np.einsum("gf,nf->gn", beta, X)) <= 40., axis=1)
    cluster_replicated &= design_rep & within_range
    is_separated = (
        valid_gene
        & np.any((Y == 0) & (mu < 1e-3) & (predictor_variance > 12.0), axis=1)
    )

    q = np.linalg.svd(X, full_matrices=False)[0][:, :rank_x]
    for g in np.flatnonzero(valid_gene & ~is_separated & np.any(Y == 0, axis=1)):
        is_separated[g] = empty_arm_direction(q, Y[g] > 0) is not None
    is_separated &= within_range

    stats = var_sand, model_var_raw, df_eff, mean_mu, cluster_replicated, is_separated, within_range, max_cl_lev
    return stats, mu, r_nb, z_scores
