"""Differential Dispersion / Variance-Shift Testing (`test_differential_dispersion`).

Detects biological variance / overdispersion shifts between two arms (e.g., hidden
bimodal responder subpopulations, incomplete penetrance, transcriptional destabilization)
even when mean expression fold-change (LFC) is near zero, while remaining strictly
mean-shift invariant and single-outlier resistant.

Statistical Design (Zero SciPy Dependency):
1. Mean Decoupling: Fits (or reuses) a group-specific Fisher-consistent Huberized NB GLM
   via `fit_huber_nb_glm` so each arm has its own covariate-adjusted fitted mean
   ``mu_{gi}`` and GLM hat leverage ``h_{gi}``.
2. Common-Null Pooled Dispersion: Solves the exact unmoderated Fisher-consistent
   studentized dispersion estimating equation on the pooled pair ``I_ref U I_alt``:
       sum_i [ clip(s_{gi} r_{gi}(phi_0), -c_{gi}, c_{gi})^2 - q2(mu_{gi}, phi_0, c_{gi}) ] = 0
   with studentization ``s_{gi} = 1 / sqrt(max(1 - h_{gi}, 0.25))`` and adaptive low-mean
   clipping ``c_{gi} = max(c_disp, (2.5 - mu_{gi}) / sqrt(mu_{gi}))``.
   Because ``q2`` is evaluated at each sample's own fitted mean ``mu_{gi}``, the score has
   exact expectation zero in both arms even under large mean shifts and at the Poisson
   boundary ``phi_0 = 0``.
3. Bartlett-Kendall Variance-Stabilized Log-Ratio Score Test with Neyman Orthogonality:
   Forms arm-level standardized dispersion ratios ``S_k = mean_k(clip^2) / mean_k(q2)``
   and tests the exact digamma bias-corrected log-ratio contrast ``log(S_alt) - log(S_ref)``
   with exact trigamma variance (Bartlett & Kendall 1946 / Smyth 2004):
   - Unbounded on the alternative (power grows monotonically with ``log(phi_alt / phi_ref)``
     without saturating under large variance ratios or hidden bimodal responder subpopulations).
   - Accounts for nuisance ``phi_0`` estimation via exact Neyman-orthogonal projection
     weights ``(c_ref, c_alt)`` computed from per-sample Fisher sensitivity
     ``g_{gi} = -d/dphi E_NB[psi_{gi}(phi)]`` (exact when ``mu_ref != mu_alt`` and
     ``n_ref != n_alt``; automatically reduces to ``(1, 1)`` at boundary-clamped ``phi_0``).
   - Corrects finite-sample squared-residual correlation within each arm using exact
     mean-GLM residual degrees of freedom ``nu_k = sum_{i in k} (1 - h_{gi})`` via
     ``nu_k / (nu_k - 1)``, and uses scale-invariant per-arm squared CV ``cv2_k = sig2_k / S_k^2``.
   - Guards against both small-arm mean-variance correlation and single-arm outlier spikes
     via ``max(var_pooled, var_welch)`` (or Bell-McCaffrey CR2 for clustered designs).
   - Stabilizes small-sample score variances via exact Smyth (2004) digamma/trigamma
     empirical Bayes moderation (default ``eb_mode="upward_safe"``) with Log-Gamma
     excess-kurtosis degrees-of-freedom guard ``df <= 4 + 3 * k_eff``.
4. Interpretable Effect Sizes: Also computes unmoderated per-arm Fisher-consistent
   dispersions ``phi_ref``, ``phi_alt``, and ``log2_phi_ratio = log2(phi_alt / phi_ref)``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

from ._identifiers import _validate_fit_params, factor_ids, id_key, identifier_values
from .huber_nb import fit_huber_nb_glm
from .inference import bh_adjust
from .native_backend import (
    diff_disp_solve_native,
    disp_q2_r2m_native,
    has_core_symbol,
    native_available,
    nb_huber_moments_native,
    scale_propagated_pvalues_native,
)
from .scale import (
    dispersion_unbiased_size_factors,
    library_size_factors,
    median_of_ratios_size_factors,
    normalize_norm_method,
)

_PHI_MIN: float = 1e-4
_PHI_MAX: float = 20.0
_PHI_GRID: tuple[float, ...] = (
    0.0, 1e-10, 1e-8, 1e-6, 1e-4, 5e-4, 3e-3, 1.5e-2, 6e-2, 0.2, 0.6, 1.5, 3.5, 7.0, 12.0, 20.0
)
_GOLDEN_RATIO: float = 0.6180339887498949
_JEFFREYS_ALPHA: float = 0.5


# ---------------------------------------------------------------------------
# Pure-NumPy / stdlib math special functions (ZERO SciPy dependency)
# ---------------------------------------------------------------------------


def _disp_c_eff(mu: np.ndarray, c_disp: float) -> np.ndarray:
    """Adaptive low-mean dispersion clipping constant ensuring monotone dU/dphi < 0."""
    mu_safe = np.maximum(mu, 1e-12)
    return np.maximum(c_disp, (2.5 - mu_safe) / np.sqrt(mu_safe))


def _digamma_np(z: np.ndarray | float) -> np.ndarray:
    """Pure-NumPy digamma function psi(z) for z > 0 (relative accuracy < 1e-12)."""
    x = np.asarray(z, dtype=np.float64).copy()
    acc = np.zeros_like(x)
    for _ in range(16):
        m = x < 8.0
        if not np.any(m):
            break
        acc[m] -= 1.0 / x[m]
        x[m] += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return (
        acc
        + np.log(x)
        - 0.5 * inv
        - inv2
        * (
            1.0 / 12.0
            - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0)))
        )
    )


def _trigamma_np(z: np.ndarray | float) -> np.ndarray:
    """Pure-NumPy trigamma function psi_1(z) for z > 0 (relative accuracy < 1e-11)."""
    x = np.asarray(z, dtype=np.float64).copy()
    acc = np.zeros_like(x)
    for _ in range(16):
        m = x < 8.0
        if not np.any(m):
            break
        acc[m] += 1.0 / (x[m] * x[m])
        x[m] += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    return acc + inv * (
        1.0
        + 0.5 * inv
        + inv2 * (1.0 / 6.0 + inv2 * (-1.0 / 30.0 + inv2 * (1.0 / 42.0 - inv2 / 30.0)))
    )


def _smyth_eb_parameters_pure(
    ratio_sm: np.ndarray,
    df_eff: np.ndarray,
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
) -> tuple[float, float, bool]:
    """Pure-NumPy exact Smyth (2004) §6.2 empirical Bayes variance moderation parameters."""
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


def _betacf_scalar(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    eps = 3e-15
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 601):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_scalar(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in pure Python/math."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if b >= 1e3:
        if a <= 64.0 and a == int(a):
            lg_diff = sum(math.log(b + float(j)) for j in range(int(a))) - math.lgamma(a)
        else:
            st1 = -(a / b) / (12.0 * (b + a))
            st2 = (1.0 / (b * b * b) - 1.0 / ((b + a) ** 3)) / 360.0
            lg_inc = (b + a - 0.5) * math.log1p(a / b) + a * math.log(b) - a + st1 + st2
            lg_diff = lg_inc - math.lgamma(a)
    elif a >= 1e3:
        if b <= 64.0 and b == int(b):
            lg_diff = sum(math.log(a + float(j)) for j in range(int(b))) - math.lgamma(b)
        else:
            st1 = -(b / a) / (12.0 * (a + b))
            st2 = (1.0 / (a * a * a) - 1.0 / ((a + b) ** 3)) / 360.0
            lg_inc = (a + b - 0.5) * math.log1p(b / a) + b * math.log(a) - b + st1 + st2
            lg_diff = lg_inc - math.lgamma(b)
    else:
        lg_diff = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    log_bt = lg_diff + a * math.log(x) + b * math.log1p(-x)
    if log_bt < -745.0:
        bt = 0.0
    else:
        bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(1.0, max(0.0, bt * _betacf_scalar(a, b, x) / a))
    return min(1.0, max(0.0, 1.0 - bt * _betacf_scalar(b, a, 1.0 - x) / b))


def _gammainc_p_q_scalar(a: float, x: float) -> tuple[float, float]:
    """Regularized lower/upper incomplete gamma (P(a, x), Q(a, x)) in pure math."""
    if x <= 0.0:
        return 0.0, 1.0
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series representation for P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(10000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 3e-15:
                break
        p_val = math.exp(log_pref) * total if log_pref > -745.0 else 0.0
        p_val = min(1.0, max(0.0, p_val))
        return p_val, 1.0 - p_val
    # Continued fraction for Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 10001):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-15:
            break
    q_val = math.exp(log_pref) * h if log_pref > -745.0 else 0.0
    q_val = min(1.0, max(0.0, q_val))
    return 1.0 - q_val, q_val


def _student_t_two_sided_p(
    t_stat: np.ndarray,
    df: np.ndarray,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray:
    """Exact two-sided Student-t p-values with zero SciPy dependency."""
    t_arr = np.asarray(t_stat, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    shape = np.broadcast_shapes(t_arr.shape, df_arr.shape)
    t_flat = np.abs(np.broadcast_to(t_arr, shape).ravel())
    df_flat = np.broadcast_to(df_arr, shape).ravel()
    out = np.full(t_flat.size, np.nan, dtype=np.float64)

    valid = (~np.isnan(t_flat)) & np.isfinite(df_flat) & (df_flat > 0.0)
    if not np.any(valid):
        return out.reshape(shape)

    inf_t = valid & np.isinf(t_flat)
    out[inf_t] = 0.0
    zero_t = valid & (t_flat == 0.0)
    out[zero_t] = 1.0

    act = valid & np.isfinite(t_flat) & (t_flat > 0.0)
    if not np.any(act):
        return out.reshape(shape)

    ta = t_flat[act]
    dfa = df_flat[act]

    if use_native and has_core_symbol("quickmaffs_scale_propagated_pvalues_f64"):
        sc = scale_propagated_pvalues_native(
            lfc_log2=ta,
            se_log2=np.ones_like(ta),
            df=dfa,
            gamma_scale=0.0,
            mu_scale_shift=0.0,
            lfc_threshold=0.0,
            n_threads=n_threads,
        )
        out[act] = np.clip(sc["p_scale"], 0.0, 1.0)
        return out.reshape(shape)

    # Pure-Python/math exact fallback via I_{df / (df + t^2)}(df / 2, 1 / 2)
    p_vals = np.empty(ta.size, dtype=np.float64)
    inv_sqrt2 = 0.7071067811865475
    for idx in range(ta.size):
        tv = float(ta[idx])
        nu = float(dfa[idx])
        if nu >= 1e7:
            p_vals[idx] = math.erfc(tv * inv_sqrt2)
        else:
            x = nu / (nu + tv * tv)
            p_vals[idx] = _betainc_scalar(0.5 * nu, 0.5, x)
    out[act] = np.clip(p_vals, 0.0, 1.0)
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Pure-NumPy / Native C++ NB Huber moments (ZERO SciPy)
# ---------------------------------------------------------------------------


def _q2_r2m_pmf_vec(
    mu: np.ndarray,
    phi: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy NB/Poisson (q2, r2m) via vectorized PMF recursion (for small support)."""
    mu_f = np.maximum(np.asarray(mu, dtype=np.float64).ravel(), 1e-300)
    ph_f = np.maximum(np.asarray(phi, dtype=np.float64).ravel(), 0.0)
    c_f = np.asarray(c, dtype=np.float64).ravel()
    v = mu_f + ph_f * mu_f * mu_f
    sd = np.sqrt(v)
    lo = mu_f - c_f * sd
    hi = mu_f + c_f * sd
    k_max = int(np.max(np.floor(hi))) if hi.size else 0
    r2m_out = np.zeros_like(mu_f)
    p_in = np.zeros_like(mu_f)

    pois = (ph_f * mu_f) < 1e-10
    pmf = np.where(
        pois,
        np.exp(-mu_f),
        np.exp(-np.log1p(ph_f * mu_f) / np.maximum(ph_f, 1e-300)),
    )
    denom_nb = 1.0 + ph_f * mu_f
    for k in range(k_max + 1):
        in_band = (k >= lo) & (k <= hi)
        if np.any(in_band):
            r2 = ((k - mu_f[in_band]) ** 2) / v[in_band]
            r2m_out[in_band] += pmf[in_band] * r2
            p_in[in_band] += pmf[in_band]
        if k < k_max:
            ratio = np.where(
                pois,
                mu_f / (k + 1.0),
                ((1.0 + k * ph_f) / (k + 1.0)) * (mu_f / denom_nb),
            )
            pmf = pmf * ratio
    p_out = np.clip(1.0 - p_in, 0.0, 1.0)
    q2_cap = np.minimum(1.0, c_f * c_f)
    q2_out = np.clip(r2m_out + (c_f * c_f) * p_out, 0.0, q2_cap)
    r2m_out = np.clip(r2m_out, 0.0, q2_out)
    return q2_out.reshape(mu.shape), r2m_out.reshape(mu.shape)


def _nb_moments_pure_scalar(mu_v: float, ph_v: float, c_v: float) -> tuple[float, float, float]:
    """Exact pure-math Stein-identity NB Huber moments (m, q2, r2m) for fallback when native is absent."""
    if not (math.isfinite(mu_v) and math.isfinite(ph_v)) or math.isnan(c_v) or ph_v < 0.0:
        return math.nan, math.nan, math.nan
    if mu_v <= 0.0 or c_v <= 0.0:
        return 0.0, 0.0, 0.0
    if not math.isfinite(c_v):
        return 1.0, 1.0, 1.0
    v = mu_v + ph_v * mu_v * mu_v
    sd = math.sqrt(v)
    lo_d = mu_v - c_v * sd
    hi_d = mu_v + c_v * sd
    q2_cap = min(1.0, c_v * c_v)
    m_cap = min(1.0, c_v)

    # Continuum Gamma / Gaussian limit for very large mu (including near-Poisson mu >= 1e7)
    if mu_v >= 1e8 or hi_d > 1e15 or (mu_v >= 1e7 and ph_v * mu_v < 1e-6):
        if ph_v >= 1e-4:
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
            r2m = min(q2_cap, max(0.0, p_m + (ph_v + x1 - 1.0) * b1 - (ph_v + x2 - 1.0) * b2))
            q2 = min(q2_cap, max(0.0, (c_v * c_v) * (p_l + p_u) + r2m))
            r2m = min(r2m, q2)
            m = min(m_cap, max(q2, c_v * sdg * (b1 + b2) + r2m))
            return m, q2, r2m
        inv_s2 = 0.7071067811865475
        tail = math.erfc(c_v * inv_s2)
        r2m = min(q2_cap, max(0.0, _gammainc_p_q_scalar(1.5, 0.5 * c_v * c_v)[0]))
        q2 = min(q2_cap, max(0.0, r2m + (c_v * c_v) * tail))
        r2m = min(r2m, q2)
        m = min(m_cap, max(q2, math.erf(c_v * inv_s2)))
        return m, q2, r2m

    if hi_d < 1.0:
        pm = ph_v * mu_v
        log_p0 = -math.log1p(pm) / ph_v if pm > 1e-15 else -mu_v
        p0 = math.exp(log_p0)
        p_u = max(0.0, min(1.0, -math.expm1(log_p0)))
        r0_abs = mu_v / sd
        r0_sq = (mu_v * mu_v) / v
        if lo_d <= 0.0:
            r2m = p0 * r0_sq
            q2 = min(q2_cap, max(0.0, r2m + (c_v * c_v) * p_u))
            m = min(m_cap, max(0.0, r2m + c_v * p0 * r0_abs))
            return m, q2, min(r2m, q2)
        return min(m_cap, 2.0 * c_v * p0 * r0_abs), min(q2_cap, c_v * c_v), 0.0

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
        sf0 = _betainc_scalar(kf + 1.0, th, q)
        f0 = 1.0 - sf0 if th >= 1e3 else _betainc_scalar(th, kf + 1.0, p)
        if th >= 1e3:
            if k_int <= 64:
                lg_inc = sum(math.log(th + float(j)) for j in range(k_int))
                lpmf = lg_inc - math.lgamma(kf + 1.0) + th * (-math.log1p(ph_v * mu_v)) + kf * math.log(max(q, 1e-300))
            else:
                st1 = -(kf / th) / (12.0 * (th + kf))
                st2 = (1.0 / (th * th * th) - 1.0 / ((th + kf) ** 3)) / 360.0
                inc = (th + kf - 0.5) * math.log1p(kf / th) - kf + st1 + st2
                lpmf = inc - math.lgamma(kf + 1.0) + kf * math.log(mu_v) - (th + kf) * math.log1p(ph_v * mu_v)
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
        return m_cap, q2_cap, min(1.0, q2_cap)
    p_l = f0_1
    p_u = sf0_2
    p_m = max(0.0, min(1.0, f0_2 - f0_1))
    t2_2 = (1.0 + mu_v * (float(k2) - mu_v) / v) * b2
    t2_1 = (1.0 + mu_v * (float(k1) - mu_v) / v) * b1 if k1 >= 0 else 0.0
    r2m = max(0.0, p_m - t2_2 + t2_1)
    q2 = min(q2_cap, max(0.0, (c_v * c_v) * (p_l + p_u) + r2m))
    m = min(m_cap, max(0.0, c_v * (mu_v / sd) * (b1 + b2) + r2m))
    return m, q2, min(r2m, q2)


def _eval_huber_m(
    mu: np.ndarray,
    phi: np.ndarray,
    c_huber: float,
    *,
    use_native: bool = True,
) -> np.ndarray:
    """Evaluate Huber expected slope m(mu, phi, c_huber) with zero SciPy."""
    if not math.isfinite(c_huber):
        return np.ones(np.broadcast_shapes(mu.shape, phi.shape), dtype=np.float64)
    mu_b, phi_b = np.broadcast_arrays(np.asarray(mu, dtype=np.float64), np.asarray(phi, dtype=np.float64))
    if use_native and native_available():
        _, m_out, _ = nb_huber_moments_native(mu_b, phi_b, c=float(c_huber))
        return m_out
    flat_mu = mu_b.ravel()
    flat_ph = phi_b.ravel()
    out = np.empty(flat_mu.size, dtype=np.float64)
    for i in range(flat_mu.size):
        out[i] = _nb_moments_pure_scalar(float(flat_mu[i]), float(flat_ph[i]), float(c_huber))[0]
    return out.reshape(mu_b.shape)


def _eval_disp_q2(
    mu: np.ndarray,
    phi: np.ndarray,
    c_disp: float,
    *,
    use_native: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Evaluate exact dispersion centering q2(mu, phi, _disp_c_eff(mu, c_disp)) with zero SciPy."""
    if not math.isfinite(c_disp) or c_disp <= 0.0:
        raise ValueError(f"c_disp must be finite and > 0, got {c_disp!r}.")
    mu_a = np.asarray(mu, dtype=np.float64)
    ph_a = np.asarray(phi, dtype=np.float64)
    if (
        use_native
        and has_core_symbol("quickmaffs_disp_q2_r2m_f64")
        and mu_a.ndim == 2
        and (
            ph_a.ndim == 0
            or (ph_a.ndim == 2 and ph_a.shape in ((mu_a.shape[0], 1), (1, 1)))
            or (ph_a.ndim == 1 and ph_a.shape == (1,))
        )
    ):
        return disp_q2_r2m_native(
            mu_a, ph_a, c_disp=float(c_disp), return_r2m=False, n_threads=n_threads
        )
    shape = np.broadcast_shapes(mu_a.shape, ph_a.shape)
    mu_b = np.broadcast_to(mu_a, shape)
    ph_b = np.broadcast_to(ph_a, shape)
    if use_native and has_core_symbol("quickmaffs_disp_q2_r2m_f64"):
        q2_flat = disp_q2_r2m_native(
            mu_b.reshape(-1, 1), ph_b.reshape(-1, 1),
            c_disp=float(c_disp), return_r2m=False, n_threads=n_threads,
        )
        return q2_flat.reshape(shape)
    c_eff = _disp_c_eff(mu_b, c_disp)
    out = np.empty(shape, dtype=np.float64)

    std_mask = c_eff == c_disp
    if np.any(std_mask):
        if use_native and native_available():
            _, _, q2s = nb_huber_moments_native(mu_b[std_mask], ph_b[std_mask], c=float(c_disp))
            out[std_mask] = q2s
        else:
            ms = mu_b[std_mask]
            ps = ph_b[std_mask]
            qs = np.empty(ms.size, dtype=np.float64)
            for i in range(ms.size):
                qs[i] = _nb_moments_pure_scalar(float(ms[i]), float(ps[i]), float(c_disp))[1]
            out[std_mask] = qs

    lo_mask = ~std_mask
    if np.any(lo_mask):
        # For adaptive low-mean entries (c_eff > c_disp), mu < 0.57 (at c_disp=2.5),
        # so hi = mu + c_eff * sd <= 8 even at phi=20: exact vectorized PMF recursion is O(1)!
        ml = mu_b[lo_mask]
        pl = ph_b[lo_mask]
        cl = c_eff[lo_mask]
        hi_max = float(np.max(ml + cl * np.sqrt(ml + pl * ml * ml)))
        if hi_max <= 128.0:
            q2l, _ = _q2_r2m_pmf_vec(ml, pl, cl)
            out[lo_mask] = q2l
        else:
            ql = np.empty(ml.size, dtype=np.float64)
            for i in range(ml.size):
                ql[i] = _nb_moments_pure_scalar(float(ml[i]), float(pl[i]), float(cl[i]))[1]
            out[lo_mask] = ql
    return out


def _eval_disp_q2_and_r2m(
    mu: np.ndarray,
    phi: np.ndarray,
    c_disp: float,
    *,
    use_native: bool = True,
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact (q2, r2m) for dispersion score and Fisher sensitivity with zero SciPy."""
    if not math.isfinite(c_disp) or c_disp <= 0.0:
        raise ValueError(f"c_disp must be finite and > 0, got {c_disp!r}.")
    mu_a = np.asarray(mu, dtype=np.float64)
    ph_a = np.asarray(phi, dtype=np.float64)
    if (
        use_native
        and has_core_symbol("quickmaffs_disp_q2_r2m_f64")
        and mu_a.ndim == 2
        and (
            ph_a.ndim == 0
            or (ph_a.ndim == 2 and ph_a.shape in ((mu_a.shape[0], 1), (1, 1)))
            or (ph_a.ndim == 1 and ph_a.shape == (1,))
        )
    ):
        q2_res, r2m_res = disp_q2_r2m_native(
            mu_a, ph_a, c_disp=float(c_disp), return_r2m=True, n_threads=n_threads
        )
        return q2_res, r2m_res
    shape = np.broadcast_shapes(mu_a.shape, ph_a.shape)
    mu_b = np.broadcast_to(mu_a, shape)
    ph_b = np.broadcast_to(ph_a, shape)
    if use_native and has_core_symbol("quickmaffs_disp_q2_r2m_f64"):
        q2_flat, r2m_flat = disp_q2_r2m_native(
            mu_b.reshape(-1, 1), ph_b.reshape(-1, 1),
            c_disp=float(c_disp), return_r2m=True, n_threads=n_threads,
        )
        return q2_flat.reshape(shape), r2m_flat.reshape(shape)
    c_eff = _disp_c_eff(mu_b, c_disp)
    q2_out = np.empty(shape, dtype=np.float64)
    r2m_out = np.empty(shape, dtype=np.float64)

    std_mask = c_eff == c_disp
    if np.any(std_mask):
        ms = mu_b[std_mask]
        ps = ph_b[std_mask]
        if use_native and native_available():
            # Exact identity: q2(c) = r2m(c) + c^2 * P(|r| > c) and dq2/dc = 2*c*P(|r| > c)
            # => r2m(c) = q2(c) - (c / 2) * dq2/dc (evaluated via fast C++ native calls).
            dc = max(1e-5 * c_disp, 1e-6)
            _, _, q2_0 = nb_huber_moments_native(ms, ps, c=float(c_disp))
            _, _, q2_p = nb_huber_moments_native(ms, ps, c=float(c_disp + dc))
            _, _, q2_m = nb_huber_moments_native(ms, ps, c=float(max(c_disp - dc, 1e-6)))
            dq2_dc = (q2_p - q2_m) / (float(c_disp + dc) - float(max(c_disp - dc, 1e-6)))
            r2m_s = np.clip(q2_0 - 0.5 * c_disp * dq2_dc, 0.0, q2_0)
            q2_out[std_mask] = q2_0
            r2m_out[std_mask] = r2m_s
        else:
            qs = np.empty(ms.size, dtype=np.float64)
            rs = np.empty(ms.size, dtype=np.float64)
            for i in range(ms.size):
                _, qs[i], rs[i] = _nb_moments_pure_scalar(float(ms[i]), float(ps[i]), float(c_disp))
            q2_out[std_mask] = qs
            r2m_out[std_mask] = rs

    lo_mask = ~std_mask
    if np.any(lo_mask):
        ml = mu_b[lo_mask]
        pl = ph_b[lo_mask]
        cl = c_eff[lo_mask]
        hi_max = float(np.max(ml + cl * np.sqrt(ml + pl * ml * ml)))
        if hi_max <= 128.0:
            q2l, r2ml = _q2_r2m_pmf_vec(ml, pl, cl)
            q2_out[lo_mask] = q2l
            r2m_out[lo_mask] = r2ml
        else:
            ql = np.empty(ml.size, dtype=np.float64)
            rl = np.empty(ml.size, dtype=np.float64)
            for i in range(ml.size):
                _, ql[i], rl[i] = _nb_moments_pure_scalar(float(ml[i]), float(pl[i]), float(cl[i]))
            q2_out[lo_mask] = ql
            r2m_out[lo_mask] = rl

    return q2_out, r2m_out


# ---------------------------------------------------------------------------
# Fast unmoderated Fisher-consistent dispersion root solver (ZERO SciPy)
# ---------------------------------------------------------------------------


def _solve_raw_dispersions(
    y: np.ndarray,
    mu: np.ndarray,
    hat_h: np.ndarray,
    eligible: np.ndarray,
    c_disp: float = 2.5,
    *,
    use_native: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Solve unmoderated Fisher-consistent studentized dispersion phi_g in [1e-4, 20.0]."""
    if not math.isfinite(c_disp) or c_disp <= 0.0:
        raise ValueError(f"c_disp must be finite and > 0, got {c_disp!r}.")
    G = y.shape[0]
    phi_out = np.full(G, 0.1, dtype=np.float64)
    rem_g = np.flatnonzero(eligible)
    if rem_g.size == 0:
        return phi_out
    if use_native and has_core_symbol("quickmaffs_diff_disp_solve_f64"):
        return diff_disp_solve_native(
            y, mu, hat_h, eligible, c_disp=float(c_disp), n_threads=n_threads
        )

    valid_rows = (
        np.all(np.isfinite(y), axis=1)
        & np.all(np.isfinite(mu) & (mu > 0.0), axis=1)
        & np.all(np.isfinite(hat_h), axis=1)
    )
    bad_g = rem_g[~valid_rows[rem_g]]
    if bad_g.size > 0:
        phi_out[bad_g] = np.nan
    rem_g = rem_g[valid_rows[rem_g]]
    if rem_g.size == 0:
        return phi_out

    yk = np.maximum(y, 0.0)
    muk = np.maximum(mu, 1e-6)
    sfk = 1.0 / np.sqrt(np.maximum(1.0 - np.clip(hat_h, 0.0, 0.75), 0.25))
    ck = _disp_c_eff(muk, c_disp)

    def _eval_u_and_obs(g_idx: np.ndarray, phi_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ys = yk[g_idx]
        ms = muk[g_idx]
        sfs = sfk[g_idx]
        cs = ck[g_idx]
        sd = np.sqrt(ms + phi_vals[:, None] * ms * ms)
        r2_clip = np.clip(sfs * (ys - ms) / sd, -cs, cs) ** 2
        eq2 = _eval_disp_q2(ms, phi_vals[:, None], c_disp=c_disp, use_native=use_native)
        return np.mean(r2_clip - eq2, axis=1), np.mean(r2_clip, axis=1)

    def _eval_u(g_idx: np.ndarray, phi_vals: np.ndarray) -> np.ndarray:
        return _eval_u_and_obs(g_idx, phi_vals)[0]

    def _brent_vec(
        g_idx: np.ndarray,
        a_in: np.ndarray,
        fa_in: np.ndarray,
        b_in: np.ndarray,
        fb_in: np.ndarray,
        *,
        is_log: bool,
        xtol: float,
    ) -> np.ndarray:
        a = a_in.astype(np.float64, copy=True)
        fa = fa_in.astype(np.float64, copy=True)
        b = b_in.astype(np.float64, copy=True)
        fb = fb_in.astype(np.float64, copy=True)
        c_x = a.copy()
        fc = fa.copy()
        d = b - a
        e = b - a
        ftol = 1e-14 * np.maximum(np.maximum(np.abs(fa), np.abs(fb)), 1e-30)
        done = np.zeros(g_idx.size, dtype=bool)

        for _ in range(60):
            same = (~done) & (((fb > 0.0) & (fc > 0.0)) | ((fb < 0.0) & (fc < 0.0)))
            if np.any(same):
                c_x[same] = a[same]
                fc[same] = fa[same]
                d[same] = b[same] - a[same]
                e[same] = d[same]

            swap = (~done) & (np.abs(fc) < np.abs(fb))
            if np.any(swap):
                b_old = b[swap].copy()
                fb_old = fb[swap].copy()
                a[swap] = b_old
                fa[swap] = fb_old
                b[swap] = c_x[swap]
                fb[swap] = fc[swap]
                c_x[swap] = b_old
                fc[swap] = fb_old

            tol1 = 2e-15 * np.abs(b) + 0.5 * xtol
            xm = 0.5 * (c_x - b)
            conv = (~done) & ((np.abs(xm) <= tol1) | (np.abs(fb) <= ftol))
            if np.any(conv):
                done[conv] = True

            t_idx = np.flatnonzero(~done)
            if t_idx.size == 0:
                break

            at = a[t_idx]
            fat = fa[t_idx]
            bt = b[t_idx]
            fbt = fb[t_idx]
            ct = c_x[t_idx]
            fct = fc[t_idx]
            dt = d[t_idx]
            et = e[t_idx]
            t1 = tol1[t_idx]
            xmt = xm[t_idx]

            try_interp = (np.abs(et) >= t1) & (np.abs(fat) > np.abs(fbt))
            dt_new = xmt.copy()
            et_new = xmt.copy()
            if np.any(try_interp):
                ii = np.flatnonzero(try_interp)
                s = fbt[ii] / fat[ii]
                lin = at[ii] == ct[ii]
                p = np.empty_like(s)
                q = np.empty_like(s)
                if np.any(lin):
                    p[lin] = 2.0 * xmt[ii[lin]] * s[lin]
                    q[lin] = 1.0 - s[lin]
                if np.any(~lin):
                    nl = ~lin
                    q_r = fat[ii[nl]] / fct[ii[nl]]
                    r_r = fbt[ii[nl]] / fct[ii[nl]]
                    p[nl] = s[nl] * (
                        2.0 * xmt[ii[nl]] * q_r * (q_r - r_r) - (bt[ii[nl]] - at[ii[nl]]) * (r_r - 1.0)
                    )
                    q[nl] = (q_r - 1.0) * (r_r - 1.0) * (s[nl] - 1.0)
                q = np.where(p > 0.0, -q, q)
                p = np.abs(p)
                acc = (2.0 * p) < np.minimum(
                    3.0 * xmt[ii] * q - np.abs(t1[ii] * q),
                    np.abs(et[ii] * q),
                )
                if np.any(acc):
                    ai = ii[acc]
                    et_new[ai] = dt[ai]
                    dt_new[ai] = p[acc] / q[acc]

            a[t_idx] = bt
            fa[t_idx] = fbt
            d[t_idx] = dt_new
            e[t_idx] = et_new
            step = np.where(np.abs(dt_new) > t1, dt_new, np.where(xmt > 0.0, t1, -t1))
            b_next = bt + step
            b[t_idx] = b_next
            phi_eval = np.exp(b_next) if is_log else b_next
            fb[t_idx] = _eval_u(g_idx[t_idx], phi_eval)

        return np.clip(np.exp(b) if is_log else b, 0.0, _PHI_MAX)

    def _solve_linear_zero_bracket(
        g_idx: np.ndarray,
        u_lo: np.ndarray,
        p_hi_val: float,
        u_hi: np.ndarray,
    ) -> np.ndarray:
        return _brent_vec(
            g_idx,
            np.zeros(g_idx.size, dtype=np.float64),
            u_lo,
            np.full(g_idx.size, p_hi_val, dtype=np.float64),
            u_hi,
            is_log=False,
            xtol=1e-14,
        )

    def _solve_bracket(
        g_idx: np.ndarray,
        l_lo: np.ndarray,
        u_lo: np.ndarray,
        l_hi: np.ndarray,
        u_hi: np.ndarray,
    ) -> np.ndarray:
        return _brent_vec(
            g_idx,
            l_lo,
            u_lo,
            l_hi,
            u_hi,
            is_log=True,
            xtol=1e-13,
        )

    u_prev, obs0 = _eval_u_and_obs(rem_g, np.full(rem_g.size, _PHI_GRID[0]))
    hit0 = u_prev <= 1e-14 * np.maximum(obs0, 1e-30)
    phi_out[rem_g[hit0]] = 0.0
    alive = rem_g[~hit0]
    u_prev = u_prev[~hit0]
    min_u = u_prev.copy()
    min_idx = np.zeros(alive.size, dtype=np.int64)

    for j in range(1, len(_PHI_GRID)):
        if alive.size == 0:
            break
        u_cur = _eval_u(alive, np.full(alive.size, _PHI_GRID[j]))
        cross = u_cur <= 0.0
        if np.any(cross):
            cg = alive[cross]
            if _PHI_GRID[j - 1] <= 0.0:
                phi_out[cg] = _solve_linear_zero_bracket(
                    cg, u_prev[cross], _PHI_GRID[j], u_cur[cross]
                )
            else:
                phi_out[cg] = _solve_bracket(
                    cg,
                    np.full(cg.size, math.log(_PHI_GRID[j - 1])),
                    u_prev[cross],
                    np.full(cg.size, math.log(_PHI_GRID[j])),
                    u_cur[cross],
                )
        still = ~cross
        alive = alive[still]
        u_cur = u_cur[still]
        min_u = min_u[still]
        min_idx = min_idx[still]
        if alive.size == 0:
            break

        better = u_cur < min_u
        min_u = np.where(better, u_cur, min_u)
        min_idx = np.where(better, j, min_idx)

        if j == len(_PHI_GRID) - 1:
            turned = (~better) & (u_cur > min_u + 1e-4)
            if np.any(turned):
                for ti in np.flatnonzero(turned):
                    g_i = int(alive[ti])
                    g_arr = np.array([g_i], dtype=np.int64)
                    lo_g = max(int(min_idx[ti]) - 1, 1)
                    hi_g = min(max(int(min_idx[ti]) + 1, lo_g + 1), j)
                    a_l = math.log(_PHI_GRID[lo_g])
                    b_l = math.log(_PHI_GRID[hi_g])
                    ua = float(_eval_u(g_arr, np.array([math.exp(a_l)]))[0])
                    c_pt = b_l - _GOLDEN_RATIO * (b_l - a_l)
                    d_pt = a_l + _GOLDEN_RATIO * (b_l - a_l)
                    fc = float(_eval_u(g_arr, np.array([math.exp(c_pt)]))[0])
                    fd = float(_eval_u(g_arr, np.array([math.exp(d_pt)]))[0])
                    hit_gs = False
                    for _ in range(14):
                        if fc <= 0.0:
                            phi_out[g_i] = float(
                                _solve_bracket(g_arr, np.array([a_l]), np.array([ua]), np.array([c_pt]), np.array([fc]))[0]
                            )
                            hit_gs = True
                            break
                        if fd <= 0.0:
                            phi_out[g_i] = float(
                                _solve_bracket(g_arr, np.array([a_l]), np.array([ua]), np.array([d_pt]), np.array([fd]))[0]
                            )
                            hit_gs = True
                            break
                        if fc < fd:
                            b_l, d_pt, fd = d_pt, c_pt, fc
                            c_pt = b_l - _GOLDEN_RATIO * (b_l - a_l)
                            fc = float(_eval_u(g_arr, np.array([math.exp(c_pt)]))[0])
                        else:
                            a_l, ua, c_pt, fc = c_pt, fc, d_pt, fd
                            d_pt = a_l + _GOLDEN_RATIO * (b_l - a_l)
                            fd = float(_eval_u(g_arr, np.array([math.exp(d_pt)]))[0])
                    if not hit_gs:
                        phi_out[g_i] = float(np.clip(math.exp(0.5 * (a_l + b_l)), 0.0, _PHI_MAX))
                keep = ~turned
                alive = alive[keep]
                u_cur = u_cur[keep]
                min_u = min_u[keep]
                min_idx = min_idx[keep]
        u_prev = u_cur

    if alive.size > 0:
        phi_out[alive] = _PHI_MAX
    return phi_out


def _mallows_leverage_weights(X: np.ndarray) -> np.ndarray:
    """Mallows leverage weights matching `huber_nb._mallows_leverage_weights`."""
    N = X.shape[0]
    h_ii = np.sum(X * np.linalg.pinv(X).T, axis=1)
    rank = round(float(np.sum(h_ii)))
    thresh = min(0.5, max(3.0 * rank / max(N, 1), 0.025))
    return np.where(h_ii > thresh, np.sqrt(thresh / np.maximum(h_ii, 1e-12)), 1.0)


def _compute_glm_hat_values(
    mu: np.ndarray,
    phi_vec: np.ndarray,
    X: np.ndarray,
    sw_hw: np.ndarray,
    c_huber: float,
    valid_mask: np.ndarray,
    *,
    use_native: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw [0, 1] and studentization-capped [0, 0.75] mean-GLM hat leverages."""
    G, N = mu.shape
    F = X.shape[1]
    hat_raw = np.zeros((G, N), dtype=np.float64)
    idx_v = np.flatnonzero(valid_mask)
    if idx_v.size == 0:
        return hat_raw, hat_raw.copy()

    mu_v = np.maximum(mu[idx_v], 1e-12)
    ph_v = np.broadcast_to(phi_vec[idx_v, None], mu_v.shape)
    v_v = mu_v + ph_v * mu_v * mu_v
    m_v = np.maximum(_eval_huber_m(mu_v, ph_v, c_huber, use_native=use_native), 1e-8)
    bw = sw_hw[None, :] * (mu_v * mu_v / np.maximum(v_v, 1e-18)) * m_v

    XX = (X[:, :, None] * X[:, None, :]).reshape(N, F * F)
    H = (bw @ XX).reshape(idx_v.size, F, F)
    diag_idx = np.arange(F)
    H[:, diag_idx, diag_idx] += 1e-12
    try:
        B = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        B = np.array([np.linalg.pinv(H[k]) for k in range(idx_v.size)])
    qform = B.reshape(idx_v.size, F * F) @ XX.T
    hat_raw[idx_v] = np.clip(bw * qform, 0.0, 1.0)
    return hat_raw, np.minimum(hat_raw, 0.75)


def _cluster_arm_bm_stats(w_vec: np.ndarray) -> tuple[float, float]:
    """Return (df_bm, unit_scale) for one arm's CR2 variance under exact rho=1 donor working model.

    Under u_p ~ iid(0, sigma_u^2) with arm weights w_p = m_p / n_k (sum w_p = 1),
    Var(u_p - sum_q w_q u_q) = (1 - 2 w_p + sum_q w_q^2) sigma_u^2.
    Scaling residual p by a_p = w_p / sqrt(1 - 2 w_p + sum_q w_q^2) yields
    E[sum_p (a_p (u_p - u_bar))^2] = (sum_q w_q^2) sigma_u^2 = Var(u_bar) identically,
    with exact Bell-McCaffrey / Pustejovsky-Tipton df_bm = tr(K)^2 / tr(K^2).
    """
    pos = w_vec > 0.0
    w = w_vec[pos]
    k = w.size
    if k <= 1:
        return 1.0, 1.0
    sum_w2 = float(np.sum(w * w))
    denom = np.maximum(1.0 - 2.0 * w + sum_w2, 1e-6)
    a = w / np.sqrt(denom)
    M = np.eye(k, dtype=np.float64) - np.outer(np.ones(k, dtype=np.float64), w)
    DM = a[:, None] * M
    K = DM.T @ DM
    tr_k = float(np.trace(K))
    tr_k2 = float(np.sum(K * K))
    df_bm = max(1.0, (tr_k * tr_k) / max(tr_k2, 1e-30))
    return df_bm, max(tr_k, 1e-12)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def test_differential_dispersion(
    counts: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    contrast_groups: Sequence[object] = (0, 1),
    *,
    log_offset: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    c_disp: float = 2.5,
    use_sample_weights: bool = True,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "upward_safe",
    fit: Mapping[str, np.ndarray] | None = None,
    n_threads: int = 0,
    backend: str = "auto",
    return_evidence: bool = False,
    feature_ids: Sequence[str] | None = None,
    donor_ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Test differential biological dispersion (variance shift) between two arms.

    Parameters
    ----------
    counts : np.ndarray
        Raw count matrix of shape ``(G, N)``.
    X : np.ndarray
        Design matrix of shape ``(N, F)`` encoding arm means and any covariates.
    groups : np.ndarray
        1D array of length ``N`` giving dispersion group labels for each sample.
    contrast_groups : tuple of length 2, default ``(0, 1)``
        ``(g_ref, g_alt)`` group labels to compare. Positive ``log2_phi_ratio`` and
        ``z_diff`` indicate higher dispersion in ``g_alt`` than in ``g_ref``.
    log_offset : np.ndarray, optional
        Sample-level ``(N,)`` or gene-by-sample ``(G, N)`` log exposure offsets.
    size_factors : np.ndarray, optional
        Positive sample size factors of length ``N`` (ignored if ``log_offset`` is given).
    norm_method : str, default ``"unbiased"``
        Size-factor method when neither ``log_offset`` nor ``size_factors`` is provided.
    clusters : np.ndarray, optional
        1D array of length ``N`` giving cluster / donor IDs for Bell-McCaffrey CR2
        cluster-robust differential dispersion inference.
    c_huber : float, default ``1.8``
        Huber clipping constant for the mean NB GLM.
    c_disp : float, default ``2.5``
        Huberized dispersion score clipping constant (must be finite and > 0).
    use_sample_weights : bool, default ``True``
        Whether to use robust sample quality weights in the mean NB GLM.
    eb_small_n_threshold : float, default ``30.0``
        Apply Smyth (2004) EB variance moderation when median raw df is below this threshold.
    eb_mode : str, default ``"upward_safe"``
        ``"upward_safe"`` (default, protects against outliers and heteroskedasticity) or
        ``"two_sided"`` (symmetric EB shrinkage).
    fit : Mapping[str, np.ndarray], optional
        Optional pre-computed output from ``fit_huber_nb_glm(..., groups=groups, return_fitted=True)``
        or ``run_de(...)["fit"]`` to avoid refitting the mean GLM.
    n_threads : int, default ``0``
        Thread count for native OpenMP kernels (0 = auto).
    backend : str, default ``"auto"``
        GLM / moment backend (``"auto"``, ``"native"``, ``"cpp"``, or ``"python"``).

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with 1D arrays of length ``G``:
        ``phi_ref``, ``phi_alt``, ``phi_pooled``, ``log2_phi_ratio``,
        ``z_diff``, ``se_z_diff``, ``t_stat``, ``df_raw``, ``df_eff``, ``p_disp``,
        ``q_disp``, and boolean ``testable``.
    """
    # --- 1. Validate inputs ---
    Y = np.asarray(counts, dtype=np.float64)
    X_use = np.asarray(X, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] == 0:
        raise ValueError("counts must be a 2D array with at least one sample.")
    G, N = Y.shape
    if X_use.ndim != 2 or X_use.shape[0] != N or X_use.shape[1] == 0:
        raise ValueError(f"X must have shape ({N}, F) with F >= 1, got {X_use.shape}.")
    if not np.all(np.isfinite(X_use)):
        raise ValueError("X must contain only finite values.")
    F = X_use.shape[1]

    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if not isinstance(use_sample_weights, (bool, np.bool_)):
        raise TypeError(f"use_sample_weights must be a bool, got {type(use_sample_weights).__name__}.")
    use_sample_weights = bool(use_sample_weights)
    _validate_fit_params(c_huber=c_huber, n_threads=n_threads)
    if isinstance(c_disp, (bool, np.bool_)):
        raise ValueError(f"c_disp must be a finite positive float, got {c_disp!r}.")
    try:
        c_disp_val = float(c_disp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"c_disp must be a finite positive float, got {c_disp!r}.") from exc
    if not math.isfinite(c_disp_val) or c_disp_val <= 0.0:
        raise ValueError(f"c_disp must be finite and > 0, got {c_disp!r}.")
    if isinstance(eb_small_n_threshold, (bool, np.bool_)) or not math.isfinite(float(eb_small_n_threshold)):
        raise ValueError(f"eb_small_n_threshold must be finite, got {eb_small_n_threshold!r}.")
    eb_thresh = float(eb_small_n_threshold)
    if backend not in ("auto", "native", "cpp", "python"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'native', 'cpp', or 'python'.")
    use_native = (backend != "python") and native_available()
    if backend in ("native", "cpp") and not native_available():
        raise RuntimeError("Native C++ backend requested but native/libquickmaffs_core.so is not built.")

    # Validate groups & contrast_groups
    grp_vals = identifier_values(groups, "groups")
    if grp_vals.shape != (N,):
        raise ValueError(f"groups must have shape ({N},), got {grp_vals.shape}.")
    if isinstance(contrast_groups, (str, bytes)) or not isinstance(contrast_groups, Sequence) or len(contrast_groups) != 2:
        raise ValueError("contrast_groups must be a 2-element sequence (g_ref, g_alt).")
    g_ref_label, g_alt_label = contrast_groups[0], contrast_groups[1]
    k_ref, k_alt = id_key(g_ref_label), id_key(g_alt_label)
    if k_ref == k_alt:
        raise ValueError(f"contrast_groups must specify two distinct group labels, got {contrast_groups!r}.")
    grp_keys = [id_key(v) for v in grp_vals]
    idx_ref = np.array([i for i, k in enumerate(grp_keys) if k == k_ref], dtype=np.int64)
    idx_alt = np.array([i for i, k in enumerate(grp_keys) if k == k_alt], dtype=np.int64)
    if idx_ref.size == 0 or idx_alt.size == 0:
        raise ValueError(
            f"Both contrast_groups labels {contrast_groups!r} must be present in groups."
        )
    n_ref = int(idx_ref.size)
    n_alt = int(idx_alt.size)

    cl_inv_full: np.ndarray | None = None
    if clusters is not None:
        _, cl_inv_full = factor_ids(clusters, "clusters")
        if cl_inv_full.shape != (N,):
            raise ValueError(f"clusters must have shape ({N},), got {cl_inv_full.shape}.")
        n_cl_ref = int(np.unique(cl_inv_full[idx_ref]).size)
        n_cl_alt = int(np.unique(cl_inv_full[idx_alt]).size)
        if n_cl_ref < 2 or n_cl_alt < 2:
            raise ValueError(
                f"Clustered dispersion test requires >= 2 independent clusters in each compared arm "
                f"(got {n_cl_ref} in ref, {n_cl_alt} in alt)."
            )
        if n_ref < 3 or n_alt < 3:
            raise ValueError(
                f"Each compared arm requires >= 3 samples for dispersion estimation "
                f"(got {n_ref} in ref, {n_alt} in alt)."
            )
    else:
        if n_ref < 3 or n_alt < 3:
            raise ValueError(
                f"Each compared arm requires >= 3 samples (got {n_ref} in ref, {n_alt} in alt)."
            )

    # Offsets / size factors (computed whenever fit is None or fit lacks precomputed mu)
    need_offset = (fit is None) or ("mu" not in fit)
    off_arr: np.ndarray | None = None
    if log_offset is not None:
        off_arr = np.asarray(log_offset, dtype=np.float64)
        if off_arr.shape not in ((N,), (G, N)):
            raise ValueError(f"log_offset must have shape ({N},) or ({G}, {N}), got {off_arr.shape}.")
    elif need_offset:
        nm = normalize_norm_method(norm_method)
        if size_factors is not None:
            sf_in = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if sf_in.shape != (N,):
                raise ValueError(f"size_factors length ({sf_in.shape[0]}) must match N={N} samples.")
            if not np.all(np.isfinite(sf_in)) or np.any(sf_in <= 0.0):
                raise ValueError("size_factors must be finite and strictly positive.")
            sf = sf_in
        elif nm == "mor":
            sf = median_of_ratios_size_factors(Y)
        elif nm == "library_size":
            sf = library_size_factors(Y)
        else:
            sf = dispersion_unbiased_size_factors(Y)
        log_sf = np.log(sf)
        off_arr = log_sf - np.mean(log_sf)

    # Handle empty G == 0 cleanly
    if G == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "phi_ref": empty_f.copy(),
            "phi_alt": empty_f.copy(),
            "phi_pooled": empty_f.copy(),
            "log2_phi_ratio": empty_f.copy(),
            "z_diff": empty_f.copy(),
            "se_z_diff": empty_f.copy(),
            "t_stat": empty_f.copy(),
            "df_raw": empty_f.copy(),
            "df_eff": empty_f.copy(),
            "p_disp": empty_f.copy(),
            "q_disp": empty_f.copy(),
            "testable": np.empty(0, dtype=bool),
        }

    # --- 2. Fit (or reuse) group-specific Huberized NB GLM ---
    if fit is not None:
        if not isinstance(fit, Mapping):
            raise TypeError(f"fit must be a mapping returned by fit_huber_nb_glm, got {type(fit).__name__}.")
        if "mu" in fit:
            mu_full = np.asarray(fit["mu"], dtype=np.float64)
            if mu_full.shape != (G, N):
                raise ValueError(f"fit['mu'] shape {mu_full.shape} must match counts shape ({G}, {N}).")
        elif "beta" in fit:
            beta_fit = np.asarray(fit["beta"], dtype=np.float64)
            if beta_fit.shape != (G, F):
                raise ValueError(f"fit['beta'] shape {beta_fit.shape} must match ({G}, {F}).")
            assert off_arr is not None
            O_mat = off_arr[None, :] if off_arr.ndim == 1 else off_arr
            mu_full = np.exp(np.clip(O_mat + beta_fit @ X_use.T, -20.0, 40.0))
        else:
            raise ValueError("Provided fit must contain either 'mu' or 'beta'.")

        if use_sample_weights and "sample_weights" in fit:
            sample_w = np.asarray(fit["sample_weights"], dtype=np.float64).reshape(-1)
            if sample_w.shape != (N,) or not np.all(np.isfinite(sample_w)) or np.any(sample_w <= 0.0):
                raise ValueError("fit['sample_weights'] must be finite positive of length N.")
        else:
            sample_w = np.ones(N, dtype=np.float64)
    else:
        assert off_arr is not None
        # Construct an estimable contrast vector in row(X)
        c_dummy = np.mean(X_use[idx_alt], axis=0) - np.mean(X_use[idx_ref], axis=0)
        if float(np.linalg.norm(c_dummy)) < 1e-12:
            c_dummy = np.mean(X_use, axis=0)
        if float(np.linalg.norm(c_dummy)) < 1e-12:
            c_dummy = np.zeros(F, dtype=np.float64)
            c_dummy[0] = 1.0
        fit_res = fit_huber_nb_glm(
            counts=Y,
            X=X_use,
            log_offset=off_arr,
            contrast=c_dummy,
            groups=groups,
            clusters=clusters,
            c_huber=c_huber,
            use_sample_weights=use_sample_weights,
            eb_small_n_threshold=eb_thresh,
            eb_mode=eb_mode,
            n_threads=n_threads,
            backend=backend,
            return_fitted=True,
        )
        mu_full = np.asarray(fit_res["mu"], dtype=np.float64)
        sample_w = (
            np.asarray(fit_res["sample_weights"], dtype=np.float64).reshape(-1)
            if use_sample_weights
            else np.ones(N, dtype=np.float64)
        )

    # --- 3. Identify invalid rows & testable genes ---
    idx_pair = np.concatenate([idx_ref, idx_alt])
    n_pair = n_ref + n_alt

    invalid_row = ~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    if off_arr is not None and off_arr.ndim == 2:
        invalid_row |= ~np.all(np.isfinite(off_arr), axis=1)
    elif off_arr is not None:
        if not np.all(np.isfinite(off_arr)):
            raise ValueError("log_offset must contain only finite values.")
    invalid_row |= ~np.all(np.isfinite(mu_full) & (mu_full > 0.0), axis=1)

    nnz_ref = np.sum(Y[:, idx_ref] > 0.0, axis=1)
    nnz_alt = np.sum(Y[:, idx_alt] > 0.0, axis=1)
    testable = (~invalid_row) & (nnz_ref >= 2) & (nnz_alt >= 2)
    if cl_inv_full is not None:
        # Also verify >= 2 clusters have positive counts in each arm? No: a cluster
        # with all zeros in a low-count gene is still a valid observation under NB!
        # Only require >= 2 positive samples per arm (as above) + design-level >= 2 clusters per arm.
        pass

    # Prepare output arrays
    phi_ref_out = np.full(G, np.nan, dtype=np.float64)
    phi_alt_out = np.full(G, np.nan, dtype=np.float64)
    phi_pool_out = np.full(G, np.nan, dtype=np.float64)
    log2_ratio_out = np.full(G, np.nan, dtype=np.float64)
    z_diff_out = np.full(G, np.nan, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    t_stat_out = np.full(G, np.nan, dtype=np.float64)
    df_raw_out = np.full(G, np.nan, dtype=np.float64)
    df_eff_out = np.full(G, np.nan, dtype=np.float64)
    p_disp_out = np.full(G, np.nan, dtype=np.float64)

    # Neutral defaults for valid but non-testable genes (matching run_de / fit_huber_nb_glm)
    neutral = (~invalid_row) & (~testable)
    if np.any(neutral):
        phi_ref_out[neutral] = 0.0
        phi_alt_out[neutral] = 0.0
        phi_pool_out[neutral] = 0.0
        log2_ratio_out[neutral] = 0.0
        z_diff_out[neutral] = 0.0
        se_out[neutral] = 1e6
        t_stat_out[neutral] = 0.0
        df_raw_out[neutral] = 1.0
        df_eff_out[neutral] = 1.0
        p_disp_out[neutral] = 1.0

    def _build_dispersion_evidence(
        orth_valid: np.ndarray | None = None,
        t_indices: np.ndarray | None = None,
        cl_u_arg: np.ndarray | None = None,
        m_ref_arg: np.ndarray | None = None,
        m_alt_arg: np.ndarray | None = None,
        disjoint_arg: bool | None = None,
    ):
        from .exact_inference import DonorEvidence

        fids = tuple(str(x) for x in feature_ids) if feature_ids is not None else tuple(f"F{i}" for i in range(G))
        if cl_inv_full is None:
            if donor_ids is not None:
                dids = tuple(str(donor_ids[int(i)]) for i in idx_pair)
            else:
                dids = tuple(f"S{int(i)}" for i in idx_pair)
            orth = np.zeros((n_pair, G), dtype=np.float64)
            if orth_valid is not None and t_indices is not None:
                orth[:, t_indices] = orth_valid
            arm_lbl = np.concatenate([np.zeros(n_ref, dtype=np.uint8), np.ones(n_alt, dtype=np.uint8)])
            return DonorEvidence(
                donor_ids=dids,
                orth_scores=orth,
                feature_ids=fids,
                n_obs=np.ones(n_pair, dtype=np.int64),
                arm_labels=arm_lbl,
                design_type="two_arm",
                modality="dispersion",
            )
        cl_pair_e = cl_inv_full[idx_pair]
        if cl_u_arg is None:
            cl_u_e, cl_p_e = np.unique(cl_pair_e, return_inverse=True)
            P_e = int(cl_u_e.size)
            m_ref_e = np.array([float(np.sum(cl_p_e[:n_ref] == p_i)) for p_i in range(P_e)], dtype=np.float64)
            m_alt_e = np.array([float(np.sum(cl_p_e[n_ref:] == p_i)) for p_i in range(P_e)], dtype=np.float64)
            disj_e = not np.any((m_ref_e > 0.0) & (m_alt_e > 0.0))
        else:
            cl_u_e = cl_u_arg
            P_e = int(cl_u_e.size)
            m_ref_e = m_ref_arg
            m_alt_e = m_alt_arg
            disj_e = bool(disjoint_arg)
        dids = tuple(str(donor_ids[int(c)]) if donor_ids is not None else f"D{int(c)}" for c in cl_u_e)
        n_obs_e = (m_ref_e + m_alt_e).astype(np.int64)
        orth = np.zeros((P_e, G), dtype=np.float64)
        if orth_valid is not None and t_indices is not None:
            orth[:, t_indices] = orth_valid
        if disj_e:
            arm_lbl = (m_alt_e > 0.0).astype(np.uint8)
            return DonorEvidence(
                donor_ids=dids,
                orth_scores=orth,
                feature_ids=fids,
                n_obs=n_obs_e,
                arm_labels=arm_lbl,
                design_type="two_arm",
                modality="dispersion",
            )
        return DonorEvidence(
            donor_ids=dids,
            orth_scores=orth,
            feature_ids=fids,
            n_obs=n_obs_e,
            arm_labels=None,
            design_type="paired",
            modality="dispersion",
        )

    if not np.any(testable):
        q_disp_out = bh_adjust(p_disp_out)
        empty_ret: dict[str, Any] = {
            "phi_ref": phi_ref_out,
            "phi_alt": phi_alt_out,
            "phi_pooled": phi_pool_out,
            "log2_phi_ratio": log2_ratio_out,
            "z_diff": z_diff_out,
            "se_z_diff": se_out,
            "t_stat": t_stat_out,
            "df_raw": df_raw_out,
            "df_eff": df_eff_out,
            "p_disp": p_disp_out,
            "q_disp": q_disp_out,
            "testable": testable,
        }
        if return_evidence:
            empty_ret["donor_evidence"] = _build_dispersion_evidence()
        return empty_ret

    # --- 4. Pooled common-null dispersion phi0 & exact GLM hat leverages ---
    h_w = _mallows_leverage_weights(X_use)
    sw_hw = sample_w * h_w

    XtX = X_use.T @ X_use
    XtX[np.arange(F), np.arange(F)] += 1e-10
    XtX_inv = np.linalg.pinv(XtX)
    h_ols = np.clip(np.sum((X_use @ XtX_inv) * X_use, axis=1), 0.0, 0.75)

    Y_pair = np.maximum(Y[:, idx_pair], 0.0)
    mu_pair = np.maximum(mu_full[:, idx_pair], 1e-6)

    # Pass 1: pilot pooled phi0 using OLS leverage
    phi0_pilot = _solve_raw_dispersions(
        Y_pair,
        mu_pair,
        np.broadcast_to(h_ols[None, idx_pair], (G, n_pair)),
        testable,
        c_disp=c_disp_val,
        use_native=use_native,
        n_threads=n_threads,
    )
    # Exact raw [0, 1] and studentization-capped [0, 0.75] mean-GLM leverages at pooled null phi0
    hat_h_raw_full, hat_h_clip_full = _compute_glm_hat_values(
        mu_full,
        phi0_pilot,
        X_use,
        sw_hw,
        c_huber=float(c_huber),
        valid_mask=testable,
        use_native=use_native,
    )
    h_pair_raw = hat_h_raw_full[:, idx_pair]
    h_pair = hat_h_clip_full[:, idx_pair]

    # Guard against covariate-saturated arms using UNCLIPPED raw leverages (residual df < 1.5)
    nu_ref_all = np.sum(1.0 - h_pair_raw[:, :n_ref], axis=1)
    nu_alt_all = np.sum(1.0 - h_pair_raw[:, n_ref:], axis=1)
    saturated = testable & ((nu_ref_all < 1.5) | (nu_alt_all < 1.5))
    if np.any(saturated):
        testable[saturated] = False
        phi_ref_out[saturated] = 0.0
        phi_alt_out[saturated] = 0.0
        phi_pool_out[saturated] = 0.0
        log2_ratio_out[saturated] = 0.0
        z_diff_out[saturated] = 0.0
        se_out[saturated] = 1e6
        t_stat_out[saturated] = 0.0
        df_raw_out[saturated] = 1.0
        df_eff_out[saturated] = 1.0
        p_disp_out[saturated] = 1.0
        if not np.any(testable):
            q_disp_out = bh_adjust(p_disp_out)
            sat_ret: dict[str, Any] = {
                "phi_ref": phi_ref_out,
                "phi_alt": phi_alt_out,
                "phi_pooled": phi_pool_out,
                "log2_phi_ratio": log2_ratio_out,
                "z_diff": z_diff_out,
                "se_z_diff": se_out,
                "t_stat": t_stat_out,
                "df_raw": df_raw_out,
                "df_eff": df_eff_out,
                "p_disp": p_disp_out,
                "q_disp": q_disp_out,
                "testable": testable,
            }
            if return_evidence:
                sat_ret["donor_evidence"] = _build_dispersion_evidence()
            return sat_ret

    # Pass 2: exact pooled null dispersion phi0 + unmoderated per-arm phi_ref, phi_alt
    phi0_all = _solve_raw_dispersions(
        Y_pair, mu_pair, h_pair, testable, c_disp=c_disp_val, use_native=use_native, n_threads=n_threads
    )
    phi_ref_raw = _solve_raw_dispersions(
        Y_pair[:, :n_ref], mu_pair[:, :n_ref], h_pair[:, :n_ref], testable,
        c_disp=c_disp_val, use_native=use_native, n_threads=n_threads,
    )
    phi_alt_raw = _solve_raw_dispersions(
        Y_pair[:, n_ref:], mu_pair[:, n_ref:], h_pair[:, n_ref:], testable,
        c_disp=c_disp_val, use_native=use_native, n_threads=n_threads,
    )

    # Work strictly on testable slice for numerical cleanliness & speed
    t_idx = np.flatnonzero(testable)
    Gt = int(t_idx.size)
    Yt = Y_pair[t_idx]
    mut = mu_pair[t_idx]
    ht = h_pair[t_idx]
    phi0 = phi0_all[t_idx]
    phi_ref_t = phi_ref_raw[t_idx]
    phi_alt_t = phi_alt_raw[t_idx]

    # --- 5. Common-null centered dispersion scores & q_k-normalized Neyman-orthogonal weights ---
    sf = 1.0 / np.sqrt(np.maximum(1.0 - np.clip(ht, 0.0, 0.75), 0.25))
    ct = _disp_c_eff(mut, c_disp_val)
    sdt = np.sqrt(mut + phi0[:, None] * mut * mut)
    rt = sf * (Yt - mut) / sdt
    r2_clip = np.clip(rt, -ct, ct) ** 2

    q2t, r2mt = _eval_disp_q2_and_r2m(
        mut, phi0[:, None], c_disp=c_disp_val, use_native=use_native, n_threads=n_threads
    )
    d = r2_clip - q2t

    # Standardized arm dispersion ratios S_ref, S_alt and Jeffreys-smoothed S_k_pos
    obs_ref = np.mean(r2_clip[:, :n_ref], axis=1)
    obs_alt = np.mean(r2_clip[:, n_ref:], axis=1)
    q_ref = np.maximum(np.mean(q2t[:, :n_ref], axis=1), 1e-8)
    q_alt = np.maximum(np.mean(q2t[:, n_ref:], axis=1), 1e-8)
    S_ref = obs_ref / q_ref
    S_alt = obs_alt / q_alt
    S_bar = np.maximum((n_ref * S_ref + n_alt * S_alt) / float(n_pair), 0.1)
    # Jeffreys continuity regularization prevents discrete zero-variation small-arm ties
    # and single-outlier constant-arm edges from collapsing log(S_k) to -inf, while remaining
    # strictly unbiased under H0 (E[S_tilde_k] = S_bar) and vanishing as O(1 / n_k).
    S_ref_pos = (float(n_ref) * S_ref + _JEFFREYS_ALPHA * S_bar) / (float(n_ref) + _JEFFREYS_ALPHA)
    S_alt_pos = (float(n_alt) * S_alt + _JEFFREYS_ALPHA * S_bar) / (float(n_alt) + _JEFFREYS_ALPHA)

    # Per-sample Fisher sensitivity g_i = -d/dphi E_NB[psi_i(phi)] at phi0
    dp = np.maximum(1e-3 * phi0, 1e-8)
    p_hi = phi0 + dp
    p_lo = np.maximum(phi0 - dp, 0.0)
    q2_hi = _eval_disp_q2(
        mut, p_hi[:, None], c_disp=c_disp_val, use_native=use_native, n_threads=n_threads
    )
    q2_lo = _eval_disp_q2(
        mut, p_lo[:, None], c_disp=c_disp_val, use_native=use_native, n_threads=n_threads
    )
    dq2_dphi = (q2_hi - q2_lo) / np.maximum((p_hi - p_lo)[:, None], 1e-12)
    g_i = np.maximum((mut / (1.0 + phi0[:, None] * mut)) * r2mt + dq2_dphi, 0.0)
    g_ref = np.mean(g_i[:, :n_ref], axis=1)
    g_alt = np.mean(g_i[:, n_ref:], axis=1)

    # Exact q_k-normalized Neyman-orthogonal projection weights for log(S_alt) - log(S_ref):
    # c_alt * (g_alt / q_alt) - c_ref * (g_ref / q_ref) == 0 identically at interior phi0!
    interior = (phi0 > 0.0) & (phi0 < _PHI_MAX * (1.0 - 1e-6))
    denom_g = n_ref * g_ref + n_alt * g_alt
    orth_ok = interior & (denom_g > 1e-12)
    q_total = n_ref * q_ref + n_alt * q_alt
    c_ref = np.where(orth_ok, (g_alt * q_total) / np.where(orth_ok, q_alt * denom_g, 1.0), 1.0)
    c_alt = np.where(orth_ok, (g_ref * q_total) / np.where(orth_ok, q_ref * denom_g, 1.0), 1.0)

    rt_raw = (Yt - mut) / sdt
    zero_both = ((obs_ref <= 1e-10) & (obs_alt <= 1e-10)) | (
        (np.ptp(rt_raw[:, :n_ref], axis=1) <= 1e-6)
        & (np.ptp(rt_raw[:, n_ref:], axis=1) <= 1e-6)
        & (obs_ref < 0.05)
        & (obs_alt < 0.05)
    )

    d_ref_n = d[:, :n_ref] / q_ref[:, None]
    d_alt_n = d[:, n_ref:] / q_alt[:, None]

    # --- 6. Variance & effective degrees of freedom (Unclustered or Bell-McCaffrey CR2) ---
    if cl_inv_full is None:
        nu_ref = np.maximum(nu_ref_all[t_idx], 1.5)
        nu_alt = np.maximum(nu_alt_all[t_idx], 1.5)
        df_v_ref_corr = np.maximum(nu_ref - 1.0, 0.5)
        df_v_alt_corr = np.maximum(nu_alt - 1.0, 0.5)
        df_v_ref = np.maximum(nu_ref - 1.0, 1.0)
        df_v_alt = np.maximum(nu_alt - 1.0, 1.0)

        # Unbiased per-observation score variance correcting within-arm residual-square correlation
        s2_ref_raw = np.var(d_ref_n, axis=1, ddof=1)
        s2_alt_raw = np.var(d_alt_n, axis=1, ddof=1)
        sig2_ref = s2_ref_raw * ((n_ref - 1.0) / float(n_ref)) * (nu_ref / df_v_ref_corr)
        sig2_alt = s2_alt_raw * ((n_alt - 1.0) / float(n_alt)) * (nu_alt / df_v_alt_corr)

        # Scale-invariant arm squared CVs: invariant under H1 dispersion ratios!
        cv2_ref = np.clip(sig2_ref / np.maximum(S_ref_pos * S_ref_pos, 1e-12), 1e-4, 1e3)
        cv2_alt = np.clip(sig2_alt / np.maximum(S_alt_pos * S_alt_pos, 1e-12), 1e-4, 1e3)
        cv2_pool = np.clip((df_v_ref * cv2_ref + df_v_alt * cv2_alt) / (df_v_ref + df_v_alt), 1e-4, 1e3)

        # Exact Bartlett-Kendall digamma bias correction & trigamma variance for log(S_k)
        kap_ref_p = np.maximum(2.0 * nu_ref / cv2_pool, 0.5)
        kap_alt_p = np.maximum(2.0 * nu_alt / cv2_pool, 0.5)
        bias_ref = np.log(0.5 * kap_ref_p) - _digamma_np(0.5 * kap_ref_p)
        bias_alt = np.log(0.5 * kap_alt_p) - _digamma_np(0.5 * kap_alt_p)
        z_diff = (np.log(S_alt_pos) + bias_alt) - (np.log(S_ref_pos) + bias_ref)

        var_pool = (c_ref ** 2) * _trigamma_np(0.5 * kap_ref_p) + (c_alt ** 2) * _trigamma_np(0.5 * kap_alt_p)
        kap_ref_w = np.maximum(2.0 * nu_ref / cv2_ref, 0.5)
        kap_alt_w = np.maximum(2.0 * nu_alt / cv2_alt, 0.5)
        v_ref_w = (c_ref ** 2) * _trigamma_np(0.5 * kap_ref_w)
        v_alt_w = (c_alt ** 2) * _trigamma_np(0.5 * kap_alt_w)
        var_welch = v_ref_w + v_alt_w

        df_pool = df_v_ref + df_v_alt
        df_welch = np.where(
            var_welch > 1e-30,
            (var_welch ** 2) / np.maximum((v_ref_w ** 2) / df_v_ref + (v_alt_w ** 2) / df_v_alt, 1e-30),
            df_pool,
        )

        var_raw = np.maximum(var_pool, var_welch)
        df_raw = np.where(var_pool >= var_welch, df_pool, df_welch)
        scale_g = (c_ref ** 2) / nu_ref + (c_alt ** 2) / nu_alt
        min_arm_df = float(min(n_ref, n_alt) - 1)
        med_cv2 = float(np.median(cv2_pool[~zero_both])) if np.any(~zero_both) else 1.5
        k_typ = min(float(np.median(nu_ref)), float(np.median(nu_alt))) / max(med_cv2, 0.5)
        k_gene = np.minimum(0.5 * kap_ref_p, 0.5 * kap_alt_p)
    else:
        cl_pair = cl_inv_full[idx_pair]
        cl_u, cl_p_inv = np.unique(cl_pair, return_inverse=True)
        P = int(cl_u.size)

        e_ref = d_ref_n - np.mean(d_ref_n, axis=1, keepdims=True)
        e_alt = d_alt_n - np.mean(d_alt_n, axis=1, keepdims=True)

        m_ref_p = np.zeros(P, dtype=np.float64)
        m_alt_p = np.zeros(P, dtype=np.float64)
        sum_ref_p = np.zeros((Gt, P), dtype=np.float64)
        sum_alt_p = np.zeros((Gt, P), dtype=np.float64)
        for p in range(P):
            ma = cl_p_inv[:n_ref] == p
            mb = cl_p_inv[n_ref:] == p
            cnt_a = int(np.sum(ma))
            cnt_b = int(np.sum(mb))
            m_ref_p[p] = float(cnt_a)
            m_alt_p[p] = float(cnt_b)
            if cnt_a > 0:
                sum_ref_p[:, p] = np.sum(e_ref[:, ma], axis=1)
            if cnt_b > 0:
                sum_alt_p[:, p] = np.sum(e_alt[:, mb], axis=1)

        w_ref_p = m_ref_p / float(n_ref)
        w_alt_p = m_alt_p / float(n_alt)
        disjoint = not np.any((m_ref_p > 0.0) & (m_alt_p > 0.0))

        # Exact CR2 adjustments under BOTH rho=1 (perfect within-donor correlation:
        # Var(u_p - u_bar) = 1 - 2 w_p + sum w_q^2) and rho=0 (independent obs: 1 - w_p).
        sum_w2_ref = float(np.sum(w_ref_p * w_ref_p))
        sum_w2_alt = float(np.sum(w_alt_p * w_alt_p))
        denom_ref_r1 = np.maximum(1.0 - 2.0 * w_ref_p + sum_w2_ref, 1e-6)
        denom_alt_r1 = np.maximum(1.0 - 2.0 * w_alt_p + sum_w2_alt, 1e-6)
        adj_ref_r1 = np.where(w_ref_p > 0.0, 1.0 / (float(n_ref) * np.sqrt(denom_ref_r1)), 0.0)
        adj_alt_r1 = np.where(w_alt_p > 0.0, 1.0 / (float(n_alt) * np.sqrt(denom_alt_r1)), 0.0)
        adj_ref_r0 = np.where(w_ref_p > 0.0, 1.0 / (float(n_ref) * np.sqrt(np.maximum(1.0 - w_ref_p, 1e-6))), 0.0)
        adj_alt_r0 = np.where(w_alt_p > 0.0, 1.0 / (float(n_alt) * np.sqrt(np.maximum(1.0 - w_alt_p, 1e-6))), 0.0)

        z_ref_r1 = sum_ref_p * adj_ref_r1[None, :]
        z_alt_r1 = sum_alt_p * adj_alt_r1[None, :]
        z_ref_r0 = sum_ref_p * adj_ref_r0[None, :]
        z_alt_r0 = sum_alt_p * adj_alt_r0[None, :]
        var_S_ref_cl = np.maximum(np.sum(z_ref_r1 ** 2, axis=1), np.sum(z_ref_r0 ** 2, axis=1))
        var_S_alt_cl = np.maximum(np.sum(z_alt_r1 ** 2, axis=1), np.sum(z_alt_r0 ** 2, axis=1))

        df_cl_ref, sc_cl_ref = _cluster_arm_bm_stats(w_ref_p)
        df_cl_alt, sc_cl_alt = _cluster_arm_bm_stats(w_alt_p)

        # Scale-invariant cluster-level squared CVs
        v_rel_ref = var_S_ref_cl / np.maximum(S_ref_pos * S_ref_pos, 1e-12)
        v_rel_alt = var_S_alt_cl / np.maximum(S_alt_pos * S_alt_pos, 1e-12)
        cv2_ref_cl = np.clip(v_rel_ref / sc_cl_ref, 1e-4, 1e3)
        cv2_alt_cl = np.clip(v_rel_alt / sc_cl_alt, 1e-4, 1e3)
        cv2_pool_cl = np.clip(
            (df_cl_ref * cv2_ref_cl + df_cl_alt * cv2_alt_cl) / (df_cl_ref + df_cl_alt), 1e-4, 1e3
        )

        kap_ref_p = np.maximum(2.0 / (cv2_pool_cl * sc_cl_ref), 0.5)
        kap_alt_p = np.maximum(2.0 / (cv2_pool_cl * sc_cl_alt), 0.5)
        bias_ref = np.log(0.5 * kap_ref_p) - _digamma_np(0.5 * kap_ref_p)
        bias_alt = np.log(0.5 * kap_alt_p) - _digamma_np(0.5 * kap_alt_p)
        z_diff = (np.log(S_alt_pos) + bias_alt) - (np.log(S_ref_pos) + bias_ref)

        scale_g = (c_ref ** 2) * sc_cl_ref + (c_alt ** 2) * sc_cl_alt
        med_cv2 = float(np.median(cv2_pool_cl[~zero_both])) if np.any(~zero_both) else 1.5
        k_typ = min(1.0 / sc_cl_ref, 1.0 / sc_cl_alt) / max(med_cv2, 0.5)
        k_gene = np.minimum(0.5 * kap_ref_p, 0.5 * kap_alt_p)

        if disjoint:
            var_pool = (c_ref ** 2) * _trigamma_np(0.5 * kap_ref_p) + (c_alt ** 2) * _trigamma_np(0.5 * kap_alt_p)
            kap_ref_w = np.maximum(2.0 / np.maximum(v_rel_ref, 1e-6), 0.5)
            kap_alt_w = np.maximum(2.0 / np.maximum(v_rel_alt, 1e-6), 0.5)
            v_ref_cr2 = (c_ref ** 2) * _trigamma_np(0.5 * kap_ref_w)
            v_alt_cr2 = (c_alt ** 2) * _trigamma_np(0.5 * kap_alt_w)
            var_cr2 = v_ref_cr2 + v_alt_cr2
            df_pool = np.full(Gt, df_cl_ref + df_cl_alt, dtype=np.float64)
            df_cr2 = np.where(
                var_cr2 > 1e-30,
                (var_cr2 ** 2) / np.maximum((v_ref_cr2 ** 2) / df_cl_ref + (v_alt_cr2 ** 2) / df_cl_alt, 1e-30),
                df_pool,
            )
            var_raw = np.maximum(var_pool, var_cr2)
            df_raw = np.where(var_pool >= var_cr2, df_pool, df_cr2)
            min_arm_df = min(df_cl_ref, df_cl_alt)
        else:
            # Paired / overlapping clusters: exact paired CR2 score cancels within-donor correlation
            s_log_r1 = (
                (c_alt[:, None] / S_alt_pos[:, None]) * z_alt_r1
                - (c_ref[:, None] / S_ref_pos[:, None]) * z_ref_r1
            )
            s_log_r0 = (
                (c_alt[:, None] / S_alt_pos[:, None]) * z_alt_r0
                - (c_ref[:, None] / S_ref_pos[:, None]) * z_ref_r0
            )
            var_cr2_1st = np.maximum(np.sum(s_log_r1 ** 2, axis=1), np.sum(s_log_r0 ** 2, axis=1))
            kap_pair = np.maximum(2.0 / np.maximum(var_cr2_1st, 1e-6), 0.5)
            curv_pair = np.maximum(1.0, _trigamma_np(0.5 * kap_pair) / (2.0 / kap_pair))
            var_cr2 = var_cr2_1st * curv_pair

            a_r = np.where(w_ref_p > 0.0, w_ref_p / np.sqrt(denom_ref_r1), 0.0)
            a_a = np.where(w_alt_p > 0.0, w_alt_p / np.sqrt(denom_alt_r1), 0.0)
            eye_p = np.eye(P, dtype=np.float64)
            L_ref = a_r[:, None] * (eye_p - np.outer(np.ones(P), w_ref_p))
            L_alt = a_a[:, None] * (eye_p - np.outer(np.ones(P), w_alt_p))
            G_r = L_ref @ L_ref.T
            G_a = L_alt @ L_alt.T
            tr_r = float(np.trace(G_r))
            tr_a = float(np.trace(G_a))
            tr_rr = float(np.sum(G_r * G_r))
            tr_aa = float(np.sum(G_a * G_a))
            tr_ra = float(np.sum(G_r * G_a))
            cr2_c = c_ref * c_ref
            ca2_c = c_alt * c_alt
            tr_m = cr2_c * tr_r + ca2_c * tr_a
            tr_m2 = (cr2_c ** 2) * tr_rr + 2.0 * cr2_c * ca2_c * tr_ra + (ca2_c ** 2) * tr_aa
            df_pair = np.clip((tr_m ** 2) / np.maximum(tr_m2, 1e-30), 1.0, max(1.0, float(P - 1)))
            var_raw = var_cr2
            df_raw = df_pair
            min_arm_df = float(np.median(df_pair))

    # --- 7. Exact Smyth (2004) EB variance moderation + Log-Gamma kurtosis guard ---
    var_final = var_raw.copy()
    df_eff = df_raw.copy()
    med_df = float(np.median(df_raw)) if Gt > 0 else 1.0

    eb_eligible = (
        (~zero_both)
        & (var_raw > 1e-18)
        & np.isfinite(var_raw)
        & np.isfinite(scale_g)
        & (scale_g > 1e-18)
    )
    n_eb = int(np.sum(eb_eligible))
    if med_df < eb_thresh and n_eb > 1:
        sig2_emp = np.where(eb_eligible, var_raw / np.maximum(scale_g, 1e-18), np.nan)
        mu_bar = np.mean(mut, axis=1)
        gam1 = (1.0 + 2.0 * phi0 * mu_bar) / np.sqrt(np.maximum(mu_bar + phi0 * mu_bar * mu_bar, 1e-12))

        n_bins = min(10, max(1, n_eb // 50))
        med_all_sig2 = float(np.median(sig2_emp[eb_eligible]))
        prior_sig2 = np.full(Gt, med_all_sig2, dtype=np.float64)
        if n_bins > 1:
            edges = np.quantile(gam1[eb_eligible], np.arange(1, n_bins) / float(n_bins))
            strata = np.searchsorted(edges, gam1)
            for b in range(n_bins):
                bm = eb_eligible & (strata == b)
                if np.any(bm):
                    prior_sig2[strata == b] = float(np.median(sig2_emp[bm]))

        prior_var = scale_g * np.maximum(prior_sig2, 1e-8)
        ratio_sm = np.where(eb_eligible, var_raw / np.maximum(prior_var, 1e-18), 1.0)
        fit_mask = eb_eligible.copy()
        if n_eb > 20:
            trimmed = fit_mask & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
            if int(np.sum(trimmed)) >= 2:
                fit_mask = trimmed

        d0, prior_ratio, _ = _smyth_eb_parameters_pure(ratio_sm[fit_mask], df_raw[fit_mask], 0.01, 100.0)
        prior_df = min(d0, 50.0, 2.0 * max(min_arm_df, 1.0), 4.0 + 3.0 * k_typ)
        var_post = (df_raw * var_raw + prior_df * prior_ratio * prior_var) / (df_raw + prior_df)

        if eb_mode == "two_sided":
            var_final = var_post
            df_eff = df_raw + prior_df
        else:
            var_final = np.maximum(var_raw, var_post)
            eff_add = np.where(
                var_post >= var_raw,
                prior_df,
                np.minimum(prior_df, df_raw * var_post / np.maximum(var_raw, 1e-18)),
            )
            df_eff = df_raw + eff_add

    if eb_mode != "two_sided":
        k_eff = np.minimum(k_gene, k_typ)
        df_kurt = np.maximum(4.0 + 3.0 * k_eff, 1.0)
        df_eff = np.minimum(df_eff, df_kurt)

    # --- 8. Student-t statistics, p-values, and BH q-values ---
    se_t = np.sqrt(np.maximum(var_final, 1e-18))
    z_diff = np.where(zero_both, 0.0, z_diff)
    zero_diff = zero_both | (np.abs(z_diff) <= 1e-15) | ((var_final <= 1e-18) & (np.abs(z_diff) <= 1e-12))
    t_stat_t = np.where(zero_diff, 0.0, z_diff / se_t)
    p_disp_t = _student_t_two_sided_p(t_stat_t, df_eff, n_threads=n_threads, use_native=use_native)
    p_disp_t = np.where(zero_diff, 1.0, p_disp_t)

    phi_ref_out[t_idx] = phi_ref_t
    phi_alt_out[t_idx] = phi_alt_t
    phi_pool_out[t_idx] = phi0
    log2_ratio_out[t_idx] = np.where(
        zero_both, 0.0, np.log2(np.maximum(phi_alt_t, _PHI_MIN) / np.maximum(phi_ref_t, _PHI_MIN))
    )
    z_diff_out[t_idx] = z_diff
    se_out[t_idx] = se_t
    t_stat_out[t_idx] = t_stat_t
    df_raw_out[t_idx] = df_raw
    df_eff_out[t_idx] = df_eff
    p_disp_out[t_idx] = p_disp_t

    q_disp_out = bh_adjust(p_disp_out)

    ret: dict[str, Any] = {
        "phi_ref": phi_ref_out,
        "phi_alt": phi_alt_out,
        "phi_pooled": phi_pool_out,
        "log2_phi_ratio": log2_ratio_out,
        "z_diff": z_diff_out,
        "se_z_diff": se_out,
        "t_stat": t_stat_out,
        "df_raw": df_raw_out,
        "df_eff": df_eff_out,
        "p_disp": p_disp_out,
        "q_disp": q_disp_out,
        "testable": testable,
    }
    if return_evidence:
        if cl_inv_full is None:
            # Signed null-centered dispersion scores preserve full negative and positive range.
            orth_t = np.vstack([d_ref_n.T, d_alt_n.T])
            ret["donor_evidence"] = _build_dispersion_evidence(orth_valid=orth_t, t_indices=t_idx)
        else:
            orth_t = np.zeros((P, Gt), dtype=np.float64)
            if disjoint:
                for p_i in range(P):
                    if m_ref_p[p_i] > 0.0:
                        ma = cl_p_inv[:n_ref] == p_i
                        orth_t[p_i] = np.mean(d_ref_n[:, ma], axis=1)
                    elif m_alt_p[p_i] > 0.0:
                        mb = cl_p_inv[n_ref:] == p_i
                        orth_t[p_i] = np.mean(d_alt_n[:, mb], axis=1)
            else:
                # Uncentered within-donor arm contrast preserves the actual paired dispersion shift
                # for exact/SPA sign-flip randomization (avoiding balanced arm-mean cancellation).
                for p_i in range(P):
                    ma = cl_p_inv[:n_ref] == p_i
                    mb = cl_p_inv[n_ref:] == p_i
                    if np.any(ma) and np.any(mb):
                        orth_t[p_i] = np.mean(d_alt_n[:, mb], axis=1) - np.mean(d_ref_n[:, ma], axis=1)
            ret["donor_evidence"] = _build_dispersion_evidence(
                orth_valid=orth_t,
                t_indices=t_idx,
                cl_u_arg=cl_u,
                m_ref_arg=m_ref_p,
                m_alt_arg=m_alt_p,
                disjoint_arg=disjoint,
            )
    return ret


def generate_dispersion_feature_receipt(
    result: Mapping[str, Any],
    feature: int | str = 0,
    *,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    studentized: bool | str = "auto",
    backend: str = "auto",
):
    """Emit a verified Layer-2 ``FeatureMathReceipt`` with vanilla Base-R replay for differential dispersion."""
    from .receipts import generate_feature_receipt

    ev = result.get("donor_evidence") or result.get("dispersion_evidence")
    disp = result.get("dispersion") if "dispersion" in result and isinstance(result["dispersion"], Mapping) else result
    if ev is None:
        raise ValueError(
            "Missing donor_evidence; run test_differential_dispersion(..., return_evidence=True) "
            "or run_manifold_de(..., test_dispersion=True)."
        )
    idx = ev.feature_index(feature)
    t_mask = disp.get("testable")
    n_tests = int(np.sum(np.asarray(t_mask, dtype=bool))) if t_mask is not None else len(ev.feature_ids)
    return generate_feature_receipt(
        ev,
        feature=idx,
        effect=float(disp["z_diff"][idx]),
        se=float(disp["se_z_diff"][idx]),
        stat=float(disp["t_stat"][idx]),
        df=float(disp["df_eff"][idx]),
        p_param=float(disp["p_disp"][idx]),
        q_val=float(disp["q_disp"][idx]),
        max_flips=max_flips,
        seed=seed,
        alpha=alpha,
        n_tests=max(n_tests, 1),
        studentized=studentized,
        backend=backend,
    )


# Prevent pytest from collecting the public API function as a test case when imported.
test_differential_dispersion.__test__ = False
