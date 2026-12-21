"""Wave 4A: Automated Red-Team Discovery Audit, Pilot-Calibrated Experimental
Power & Sample-Size Optimizer, and One-Line Multi-Layer Discovery Engine.

``design_power`` and ``recommend_sample_size`` are 100% pure-NumPy / standard-
library with zero SciPy dependency even without ``quickmaffs``'s native core.
``audit_discoveries`` and ``discover`` import zero SciPy in this module and
execute with zero SciPy when ``quickmaffs``'s compiled native core is available.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Any

import numpy as np

from ._identifiers import factor_ids
from .confounding import pca_be_surrogate_factors
from .dispersion_test import test_differential_dispersion
from .huber_nb import fit_huber_nb_glm
from .ihw import ihw_adjust, independent_abundance_covariate
from .inference import bh_adjust
from .multicontrast import detect_latent_clusters
from .pipeline import run_de
from .scale import (
    scale_propagate_from_fit,
    scale_robustness_breakpoint,
)
from .sensitivity import (
    epistemic_robustness_certificate,
    working_linearization_from_nb_fit,
)
from .subtypes import discover_responder_subpopulations, test_location_scale

_LN2: float = math.log(2.0)
_SQRT_2: float = math.sqrt(2.0)
_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_PI: float = 0.5 * math.log(math.pi)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)

_GL24_X, _GL24_W = np.polynomial.legendre.leggauss(24)
_GL24_X_TUPLE: tuple[float, ...] = tuple(float(v) for v in _GL24_X)
_GL24_W_TUPLE: tuple[float, ...] = tuple(float(v) for v in _GL24_W)

_GL48_X, _GL48_W = np.polynomial.legendre.leggauss(48)
_GL48_X_TUPLE: tuple[float, ...] = tuple(float(v) for v in _GL48_X)
_GL48_W_TUPLE: tuple[float, ...] = tuple(float(v) for v in _GL48_W)

__all__ = [
    "audit_discoveries",
    "design_power",
    "recommend_sample_size",
    "discover",
]


# ---------------------------------------------------------------------------
# Pure-NumPy / Standard-Library Special Functions (Zero SciPy)
# ---------------------------------------------------------------------------


def _pure_norm_isf_scalar(p: float) -> float:
    """Inverse survival function Phi^{-1}(1 - p) to machine precision, zero SciPy."""
    pf = float(p)
    if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
        return math.nan
    if pf == 0.0:
        return math.inf
    if pf == 1.0:
        return -math.inf
    if pf == 0.5:
        return 0.0
    if pf > 0.5:
        return -_pure_norm_isf_scalar(1.0 - pf)

    # Peter J. Acklam's rational approximation for upper-tail p in (0, 0.5)
    # followed by two Halley refinement steps using exact math.erfc.
    if pf < 0.02425:
        q = math.sqrt(-2.0 * math.log(pf))
        c1 = -7.784894002430293e-03
        c2 = -3.223964580411365e-01
        c3 = -2.400758277161838e+00
        c4 = -2.549732539343734e+00
        c5 = 4.374664141464968e+00
        c6 = 2.938163982698783e+00
        d1 = 7.784695709041462e-03
        d2 = 3.224671290700398e-01
        d3 = 2.445134137142996e+00
        d4 = 3.754408661907416e+00
        z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    else:
        q = 0.5 - pf
        r = q * q
        a1 = -3.969683028665376e+01
        a2 = 2.209460984245205e+02
        a3 = -2.759285104469687e+02
        a4 = 1.383577518672690e+02
        a5 = -3.066479806614716e+01
        a6 = 2.506628277459239e+00
        b1 = -5.447609879822406e+01
        b2 = 1.615858368580409e+02
        b3 = -1.556989798598866e+02
        b4 = 6.680131188771972e+01
        b5 = -1.328068155288572e+01
        z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (
            ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        )

    # Polish with Halley's method on S(z) = 0.5 * erfc(z / sqrt(2)) = pf
    for _ in range(2):
        sf = 0.5 * math.erfc(z * _INV_SQRT_2)
        err = sf - pf
        if abs(err) <= 1e-16 * pf:
            break
        pdf = _INV_SQRT_2PI * math.exp(-0.5 * z * z)
        if pdf <= 0.0:
            break
        u = err / pdf
        z = z + u / (1.0 - 0.5 * z * u)
    return float(z)


def _norm_isf_scalar(p: float) -> float:
    return _pure_norm_isf_scalar(p)


def _scalar_betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for scalar regularized incomplete beta."""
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
    for m in range(1, 201):
        mf = float(m)
        m2 = 2.0 * mf
        aa = mf * (b - mf) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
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


def _log_beta_inv_half(a: float) -> float:
    """Accurate log(1 / B(a, 0.5)) = lgamma(a + 0.5) - lgamma(a) - 0.5*log(pi)."""
    if a >= 1e3:
        inv_a = 1.0 / a
        inv_a2 = inv_a * inv_a
        return (
            0.5 * math.log(a)
            - 0.125 * inv_a
            + inv_a * inv_a2 * (1.0 / 192.0 - inv_a2 / 640.0)
            - _HALF_LOG_PI
        )
    return math.lgamma(a + 0.5) - math.lgamma(a) - _HALF_LOG_PI


def _scalar_log_student_sf(t: float, df: float) -> float:
    """Pure-Python scalar log P(T_df >= t) for t >= 0, df > 0; overflow/underflow-safe."""
    if t <= 0.0:
        return -_LN2
    if math.isinf(t):
        return -math.inf
    if math.isinf(df) or df >= 1e8:
        if t < 8.0:
            sf = 0.5 * math.erfc(t * _INV_SQRT_2)
            return math.log(sf) if sf > 0.0 else (-0.5 * t * t - math.log(t) - _HALF_LOG_2PI)
        inv_z2 = 1.0 / (t * t)
        return -0.5 * t * t - math.log(t) - _HALF_LOG_2PI + math.log1p(-inv_z2 + 3.0 * inv_z2 * inv_z2)

    a = 0.5 * df
    b = 0.5
    log_t = math.log(t)
    log_df = math.log(df)
    log_r2 = 2.0 * log_t - log_df  # log(t^2 / df)

    # Near-zero tail: avoid underflowing t*t -> 0 and log(0)
    if log_r2 < -60.0:
        log_f0 = _log_beta_inv_half(a) - 0.5 * log_df
        # P(T_df >= t) = 0.5 - f_t(0)*t + O(t^3)
        delta = 2.0 * math.exp(log_f0 + log_t) if (log_f0 + log_t) > -700.0 else 0.0
        return -_LN2 + math.log1p(-min(delta, 0.5))

    # Deep upper tail: exact leading asymptotic term without squaring t
    if log_r2 > 45.0:
        log_beta_inv = _log_beta_inv_half(a)
        return -_LN2 - a * log_r2 - math.log(a) + log_beta_inv

    r2 = math.exp(log_r2)
    x = 1.0 / (1.0 + r2)
    omx = r2 / (1.0 + r2)
    log_x = math.log1p(-omx) if omx < 0.5 else math.log(x)
    log_omx = math.log1p(-x) if x < 0.5 else math.log(omx)
    log_beta_inv = _log_beta_inv_half(a)

    if x < (a + 1.0) / (a + b + 2.0):
        cf = _scalar_betacf(a, b, x)
        return -_LN2 + log_beta_inv + a * log_x + b * log_omx + math.log(max(cf / a, 1e-300))
    cf = _scalar_betacf(b, a, omx)
    log_comp = log_beta_inv + b * log_omx + a * log_x + math.log(max(cf / b, 1e-300))
    comp = math.exp(log_comp) if log_comp > -745.0 else 0.0
    val = max(1.0 - comp, 1e-300)
    return -_LN2 + math.log(val)


def _scalar_log_student_sf_logt(log_t: float, df: float) -> float:
    """Evaluate log P(T_df >= exp(log_t)) directly in log-t coordinates (handles t >> 1e308)."""
    if math.isinf(df) or df >= 1e8:
        if log_t > 350.0:
            return -math.inf
        return _scalar_log_student_sf(math.exp(log_t), df)
    a = 0.5 * df
    log_df = math.log(df)
    log_r2 = 2.0 * log_t - log_df
    if log_r2 > 45.0:
        return -_LN2 - a * log_r2 - math.log(a) + _log_beta_inv_half(a)
    if log_r2 < -60.0:
        log_f0 = _log_beta_inv_half(a) - 0.5 * log_df
        delta = 2.0 * math.exp(log_f0 + log_t) if (log_f0 + log_t) > -700.0 else 0.0
        return -_LN2 + math.log1p(-min(delta, 0.5))
    return _scalar_log_student_sf(math.exp(log_t), df)


def _student_t_isf_scalar(p_one_sided: float, df: float) -> float:
    """Exact Student-t upper-tail quantile t_{1 - p, df} solving P(T_df >= t) = p.

    Brackets and solves in log(t) space so extreme small-df / deep-tail calls
    (e.g. df=1.1, p=1e-100) bracket cleanly and converge to < 1e-12 relative error.
    """
    pf = float(p_one_sided)
    nu = float(df)
    if not (math.isfinite(pf) and 0.0 < pf <= 0.5 and nu > 0.0):
        if pf == 0.0:
            return math.inf
        return math.nan
    if pf == 0.5:
        return 0.0
    if math.isinf(nu) or nu >= 1e8:
        return _norm_isf_scalar(pf)
    if abs(nu - 1.0) <= 1e-12:
        return 1.0 / math.tan(math.pi * pf)
    if abs(nu - 2.0) <= 1e-12:
        return (1.0 - 2.0 * pf) / math.sqrt(2.0 * pf * (1.0 - pf))

    z = _norm_isf_scalar(pf)
    log_p = math.log(pf)

    # Initial seed in log(t) space (avoiding overflow for extreme tails)
    a = 0.5 * nu
    log_beta_inv = _log_beta_inv_half(a)
    # Asymptotic tail: log_sf ~ -ln2 - a*(2*log_t - log_df) - log(a) + log_beta_inv = log_p
    log_t_asym = 0.5 * math.log(nu) + (-_LN2 - math.log(a) + log_beta_inv - log_p) / nu
    if nu >= 3.0 and z < 6.0:
        z2 = z * z
        t_cf = (
            z
            + (z2 * z + z) / (4.0 * nu)
            + (5.0 * z2 * z2 * z + 16.0 * z2 * z + 3.0 * z) / (96.0 * nu * nu)
            + (3.0 * z2**3 * z + 19.0 * z2**2 * z + 17.0 * z2 * z - 15.0 * z)
            / (384.0 * nu**3)
        )
        u_init = math.log(max(t_cf, z, 1e-15))
    else:
        u_init = max(math.log(max(z, 1e-15)), log_t_asym)

    # Exact monotone bracket in u = log(t) space (expanding exponentially in step size)
    u_lo = math.log(max(z, 1e-300))
    while _scalar_log_student_sf_logt(u_lo, nu) < log_p:
        u_lo -= 2.0
    u_hi = max(u_init + 0.5, u_lo + 1.0)
    step = 1.0
    while _scalar_log_student_sf_logt(u_hi, nu) > log_p and u_hi < 705.0:
        u_lo = u_hi
        u_hi = min(705.0, u_hi + step)
        step *= 2.0

    if _scalar_log_student_sf_logt(u_hi, nu) > log_p:
        # Quantile exceeds float64 max (~exp(709))
        return math.inf

    # Safeguarded Newton-Raphson in u = log(t) space:
    # d/du [log S(e^u)] = -e^u * f(e^u) / S(e^u)
    log_c = _log_beta_inv_half(a) - 0.5 * math.log(nu)
    u_cur = min(max(u_init, u_lo + 0.05 * (u_hi - u_lo)), u_hi - 0.05 * (u_hi - u_lo))
    for _ in range(40):
        log_sf = _scalar_log_student_sf_logt(u_cur, nu)
        f_val = log_sf - log_p
        if f_val > 0.0:
            u_lo = max(u_lo, u_cur)
        else:
            u_hi = min(u_hi, u_cur)
        if abs(f_val) <= 1e-12 or (u_hi - u_lo) <= 1e-13:
            break
        log_r2 = 2.0 * u_cur - math.log(nu)
        log1p_r2 = log_r2 if log_r2 > 45.0 else math.log1p(math.exp(log_r2))
        log_u_pdf = u_cur + log_c - 0.5 * (nu + 1.0) * log1p_r2
        ratio_log = log_u_pdf - log_sf
        if -500.0 < ratio_log < 500.0:
            u_new = u_cur + f_val * math.exp(-ratio_log)
        else:
            u_new = 0.5 * (u_lo + u_hi)
        if not (u_lo < u_new < u_hi):
            u_new = 0.5 * (u_lo + u_hi)
        u_cur = u_new

    u_final = 0.5 * (u_lo + u_hi) if abs(_scalar_log_student_sf_logt(u_cur, nu) - log_p) > 1e-10 else u_cur
    return math.exp(u_final) if u_final < 709.0 else math.inf


def _log_chi_s_const(nu: float) -> float:
    """Exact log normalizing constant of S = sqrt(chi^2_df / df):
    log(2) + (nu/2)*log(nu/2) - lgamma(nu/2) - nu/2, evaluated cleanly at large nu.
    """
    a = 0.5 * nu
    if a >= 1e3:
        # Stirling remainder: lgamma(a) = (a - 0.5)*log(a) - a + 0.5*log(2*pi) + 1/(12a) - 1/(360a^3)
        inv_a = 1.0 / a
        stirling_rem = inv_a * (1.0 / 12.0 - (inv_a * inv_a) / 360.0)
        return _LN2 + 0.5 * math.log(a) - _HALF_LOG_2PI - stirling_rem
    return _LN2 + a * math.log(a) - math.lgamma(a) - a


def _chi_s_support(nu: float) -> tuple[float, float]:
    """Full effective support [s_min, s_max] of S = sqrt(chi^2_nu / nu) with tail mass < 1e-16."""
    s_mode = math.sqrt(max(nu - 1.0, 0.0) / nu)
    sigma_s = 1.0 / math.sqrt(2.0 * nu)
    s_min = max(0.0, s_mode - 9.5 * sigma_s) if nu >= 6.0 else 0.0
    s_max = max(7.0, s_mode + 11.0 * sigma_s) if nu < 4.0 else (s_mode + 11.0 * sigma_s)
    return s_min, s_max


def _eval_chi_log_density(s: float, nu: float, log_c_shifted: float) -> float:
    """Exact log f_S(s) where log_c_shifted = log(2) + a*log(a) - lgamma(a) - a."""
    # (nu - 1)*log(s) - 0.5*nu*(s^2 - 1) + log_c_shifted
    return log_c_shifted + (nu - 1.0) * math.log(s) - 0.5 * nu * (s - 1.0) * (s + 1.0)


def _integrate_chi_expectation(
    fn,
    a: float,
    b: float,
    nu: float,
    log_c_shifted: float,
    n_pts: int = 48,
) -> float:
    """Integrate fn(s) * f_S(s) ds on [a, b] via n_pts Gauss-Legendre with exact f_S(s)."""
    if b <= a:
        return 0.0
    xs = _GL48_X_TUPLE if n_pts == 48 else _GL24_X_TUPLE
    ws = _GL48_W_TUPLE if n_pts == 48 else _GL24_W_TUPLE
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    acc = 0.0
    exp = math.exp
    log = math.log
    for x, w in zip(xs, ws):
        s = mid + half * x
        if s <= 0.0:
            continue
        lf = log_c_shifted + (nu - 1.0) * log(s) - 0.5 * nu * (s - 1.0) * (s + 1.0)
        if lf > -740.0:
            acc += w * exp(lf) * fn(s)
    return half * acc


def _noncentral_t_two_sided_power_scalar(ncp: float, df: float, t_crit: float) -> float:
    """Exact two-sided non-central t power P(|T_df(ncp)| >= t_crit), zero SciPy.

    Uses the exact null Student-t identity at ncp == 0 and tail-adaptive split
    Gauss-Legendre quadrature over S = sqrt(chi^2_df / df) for ncp > 0 so even
    extreme small-df / deep-tail rejection regions (e.g. df=2, alpha=5e-6)
    achieve < 1e-8 absolute accuracy.
    """
    lam = abs(float(ncp))
    nu = float(df)
    tc = max(0.0, float(t_crit))
    if not (math.isfinite(lam) and math.isfinite(tc) and nu > 0.0):
        if math.isinf(lam) and math.isfinite(tc) and nu > 0.0:
            return 1.0
        return math.nan
    if tc == 0.0:
        return 1.0
    if math.isinf(tc):
        return 0.0
    if lam == 0.0:
        # Exact null identity: P(|T_df(0)| >= tc) = 2 * P(T_df >= tc)
        log_p = _LN2 + _scalar_log_student_sf(tc, nu)
        return min(1.0, max(0.0, math.exp(log_p) if log_p > -745.0 else 0.0))
    if math.isinf(nu) or nu >= 1e5:
        val = 0.5 * math.erfc((tc - lam) * _INV_SQRT_2) + 0.5 * math.erfc((tc + lam) * _INV_SQRT_2)
        return min(1.0, max(0.0, val))

    s_min, s_max = _chi_s_support(nu)
    log_c = _log_chi_s_const(nu)
    erfc = math.erfc
    inv_s2 = _INV_SQRT_2

    # Upper tail: Phi(lam - tc*s) = 0.5 * erfc((tc*s - lam) / sqrt(2))
    # Only nonzero for s <= (lam + 9.0) / tc; nearly 1 for s <= (lam - 9.0) / tc.
    s_u_hi = min(s_max, (lam + 9.0) / tc)
    s_u_lo = min(s_u_hi, max(s_min, (lam - 9.0) / tc))

    total = 0.0
    if s_u_lo > s_min:
        # Plateau region where upper tail is ~1
        total += _integrate_chi_expectation(
            lambda s: 0.5 * erfc((tc * s - lam) * inv_s2), s_min, s_u_lo, nu, log_c, n_pts=24
        )
    if s_u_hi > s_u_lo:
        # Active transition zone where Phi(lam - tc*s) drops from 1 to 0
        total += _integrate_chi_expectation(
            lambda s: 0.5 * erfc((tc * s - lam) * inv_s2), s_u_lo, s_u_hi, nu, log_c, n_pts=48
        )

    # Lower tail: Phi(-lam - tc*s) = 0.5 * erfc((tc*s + lam) / sqrt(2))
    # Only > 1e-19 when lam < 9.0 and s < (9.0 - lam) / tc.
    if lam < 9.0:
        s_l_hi = min(s_max, (9.0 - lam) / tc)
        if s_l_hi > s_min:
            total += _integrate_chi_expectation(
                lambda s: 0.5 * erfc((tc * s + lam) * inv_s2), s_min, s_l_hi, nu, log_c, n_pts=24
            )

    return min(1.0, max(0.0, total))


def _student_gaussian_two_sided_sf_scalar(d: float, se: float, df: float, gamma: float) -> float:
    """Exact two-sided tail P(|se*T_df + gamma*Z| >= d) matching quickmaffs's scale test."""
    da = abs(float(d))
    if da == 0.0:
        return 1.0
    if gamma <= 0.0:
        log_p = _LN2 + _scalar_log_student_sf(da / se, df)
        return min(1.0, max(0.0, math.exp(log_p) if log_p > -745.0 else 0.0))
    if se <= 0.0 or math.isinf(df) or df >= 1e5:
        tot = math.hypot(se, gamma)
        return min(1.0, max(0.0, math.erfc((da / tot) * _INV_SQRT_2)))

    # Condition on S = sqrt(chi^2_df / df): se*T_df + gamma*Z | S ~ N(0, (se/S)^2 + gamma^2).
    # Exact two-sided tail: E_S[erfc(d / sqrt(2*((se/S)^2 + gamma^2)))].
    # At small S, (se/S)^2 dominates; split around S_cross = se / gamma and S_tail = se / (d / 9).
    s_min, s_max = _chi_s_support(df)
    log_c = _log_chi_s_const(df)
    erfc = math.erfc
    inv_s2 = _INV_SQRT_2
    se2 = se * se
    g2 = gamma * gamma

    def _integrand(s: float) -> float:
        sig = math.sqrt(se2 / (s * s) + g2)
        return erfc((da / sig) * inv_s2)

    # Ensure small-S region where Student tail dominates has dense quadrature nodes
    s_split = min(s_max, max(s_min, se / max(gamma, da / 9.0)))
    total = 0.0
    if s_split > s_min:
        total += _integrate_chi_expectation(_integrand, s_min, s_split, df, log_c, n_pts=24)
    if s_max > s_split:
        total += _integrate_chi_expectation(_integrand, s_split, s_max, df, log_c, n_pts=24)
    return min(1.0, max(0.0, total))


def _student_gaussian_crit_scalar(alpha_eff: float, se: float, df: float, gamma: float) -> float:
    """Exact two-sided critical LFC threshold d_crit solving P(|se*T_df + gamma*Z| >= d_crit) = alpha_eff."""
    if alpha_eff <= 0.0:
        return math.inf
    if alpha_eff >= 1.0:
        return 0.0
    if gamma <= 0.0:
        return se * _student_t_isf_scalar(0.5 * alpha_eff, df)
    if se <= 0.0 or math.isinf(df) or df >= 1e5:
        return math.hypot(se, gamma) * _norm_isf_scalar(0.5 * alpha_eff)

    # Strict bounds:
    # Lower bound: Gaussian limit hypot(se, gamma) * z_crit (always <= true d_crit)
    # Upper bound: se * t_crit + gamma * z_crit (subadditivity of quantiles for symmetric unimodal)
    z_c = _norm_isf_scalar(0.5 * alpha_eff)
    t_c = _student_t_isf_scalar(0.5 * alpha_eff, df)
    lo = math.hypot(se, gamma) * z_c
    hi = max(se * t_c + gamma * z_c, lo * 1.05 + 1e-12)
    while _student_gaussian_two_sided_sf_scalar(hi, se, df, gamma) > alpha_eff and hi < 1e100:
        lo = hi
        hi *= 2.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        p_mid = _student_gaussian_two_sided_sf_scalar(mid, se, df, gamma)
        if p_mid > alpha_eff:
            lo = mid
        else:
            hi = mid
        if (hi - lo) <= 1e-8 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def _scale_test_power_scalar(
    lfc_abs: float,
    se_comp: float,
    df: float,
    gamma_scale: float,
    alpha_eff: float,
) -> float:
    """Exact two-sided power of quickmaffs's test at raw threshold alpha_eff.

    - When ``gamma_scale == 0``: exact Student-t critical value + non-central t power.
    - When ``gamma_scale > 0``: exact critical LFC threshold ``d_crit`` matching
      ``quickmaffs.scale.scale_propagated_pvalues`` (``se_comp * T_df + gamma_scale * Z``),
      evaluated marginally under ``Delta ~ N(0, gamma_scale^2)`` so size at
      ``lfc_abs == 0`` is identically ``alpha_eff`` and asymptotic ceiling as
      ``se_comp -> 0`` is exact.
    """
    if alpha_eff <= 0.0:
        return 0.0
    if alpha_eff >= 1.0:
        return 1.0
    if lfc_abs == 0.0:
        # Exact size identity under H0 for both gamma_scale == 0 and gamma_scale > 0
        return float(alpha_eff)
    if gamma_scale <= 0.0:
        ncp = (lfc_abs / se_comp) if se_comp > 0.0 else math.inf
        t_crit = _student_t_isf_scalar(0.5 * alpha_eff, df)
        return _noncentral_t_two_sided_power_scalar(ncp, df, t_crit)

    d_crit = _student_gaussian_crit_scalar(alpha_eff, se_comp, df, gamma_scale)
    if se_comp <= 0.0 or math.isinf(df) or df >= 1e5:
        tot = math.hypot(se_comp, gamma_scale)
        val = 0.5 * math.erfc(((d_crit - lfc_abs) / tot) * _INV_SQRT_2) + 0.5 * math.erfc(
            ((d_crit + lfc_abs) / tot) * _INV_SQRT_2
        )
        return min(1.0, max(0.0, val))

    # Condition on S = sqrt(chi^2_df / df): observed effect ~ N(lfc_abs, (se/S)^2 + gamma^2)
    s_min, s_max = _chi_s_support(df)
    log_c = _log_chi_s_const(df)
    erfc = math.erfc
    inv_s2 = _INV_SQRT_2
    se2 = se_comp * se_comp
    g2 = gamma_scale * gamma_scale

    def _pwr_integrand(s: float) -> float:
        sig = math.sqrt(se2 / (s * s) + g2)
        return 0.5 * erfc(((d_crit - lfc_abs) / sig) * inv_s2) + 0.5 * erfc(
            ((d_crit + lfc_abs) / sig) * inv_s2
        )

    # Split around the transition where se/S ~ max(gamma, |d_crit - lfc_abs|/9)
    s_split = min(s_max, max(s_min, se_comp / max(gamma_scale, abs(d_crit - lfc_abs) / 9.0, 1e-12)))
    total = 0.0
    if s_split > s_min:
        total += _integrate_chi_expectation(_pwr_integrand, s_min, s_split, df, log_c, n_pts=24)
    if s_max > s_split:
        total += _integrate_chi_expectation(_pwr_integrand, s_split, s_max, df, log_c, n_pts=24)
    return min(1.0, max(0.0, total))


def _solve_bh_operating_point(
    lfc_abs: float,
    se_comp: float,
    df: float,
    gamma_scale: float,
    alpha: float,
    n_genes: int,
    pi1: float,
) -> tuple[float, float, bool]:
    """Solve the exact population Benjamini-Hochberg operating point.

    Exact BH fixed-point equation:
        t = alpha * [(1 - pi1) * t + pi1 * F1(t)]
        <=> t = alpha * pi1 * F1(t) / (1 - alpha * (1 - pi1))

    Returns ``(alpha_eff, power, bonferroni_floor_active)``. When ``pi1 == 0``
    or the population fixed point collapses below the finite-genome rank-1 BH
    threshold ``alpha / n_genes``, falls back to ``alpha / n_genes`` and sets
    ``bonferroni_floor_active = True``.
    """
    bonf = alpha / float(max(n_genes, 1))
    if pi1 <= 0.0:
        return bonf, _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, bonf), True

    # Exact BH denominator: 1 - alpha * (1 - pi1) > 0 for all alpha in (0, 1), pi1 in (0, 1]
    denom = 1.0 - alpha * (1.0 - pi1)
    factor = (alpha * pi1) / denom

    # Monotone contraction from the top (t = alpha) converges to the largest fixed point t* in [0, alpha].
    t_cur = float(alpha)
    pwr = _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, t_cur)
    for _ in range(100):
        t_next = min(alpha, factor * pwr)
        if t_next <= bonf:
            # Population fixed point lies at or below finite-genome rank-1 BH threshold
            pwr_bonf = _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, bonf)
            if factor * pwr_bonf <= bonf:
                return float(bonf), float(pwr_bonf), True
            t_next = bonf
        pwr_next = _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, t_next)
        if abs(t_next - t_cur) <= 1e-10 * max(t_cur, bonf) and abs(pwr_next - pwr) <= 1e-9:
            t_cur = t_next
            pwr = pwr_next
            break
        t_cur = t_next
        pwr = pwr_next

    # Verify residual and polish with bracketed bisection if slow convergence near tangency
    res = factor * pwr - t_cur
    if abs(res) > 1e-7 * max(t_cur, bonf) and t_cur > bonf:
        lo, hi = bonf, t_cur
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            pm = _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, mid)
            if factor * pm >= mid:
                lo = mid
            else:
                hi = mid
        t_cur = lo
        pwr = _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, t_cur)

    return float(t_cur), float(pwr), False


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _validate_alpha(alpha: float, name: str = "alpha") -> float:
    if isinstance(alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a float strictly in (0, 1), got {alpha!r}.")
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"{name} must be strictly in (0, 1), got {alpha!r}.")
    return val


def _validate_nonneg_float(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return val


def _validate_pos_float(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}.")
    return val


def _canonical_unit_codes(values: Sequence[Any] | np.ndarray, name: str, expected_len: int) -> tuple[np.ndarray, list[Any]]:
    """Map arbitrary hashable labels (including mixed types) to integer codes 0..U-1."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.shape[0] != expected_len:
            raise ValueError(f"{name} must be 1D of length {expected_len}, got shape {values.shape}.")
        seq = values.tolist()
    else:
        seq = list(values)
        if len(seq) != expected_len:
            raise ValueError(f"{name} length ({len(seq)}) must match N={expected_len}.")
    seen: dict[Any, int] = {}
    uniq: list[Any] = []
    codes = np.empty(expected_len, dtype=np.int64)
    for i, item in enumerate(seq):
        if isinstance(item, float) and math.isnan(item):
            raise ValueError(f"{name} contains NaN at position {i}.")
        key = (type(item).__name__, item) if isinstance(item, (bool, int)) else item
        idx = seen.get(key)
        if idx is None:
            idx = len(uniq)
            seen[key] = idx
            uniq.append(item)
        codes[i] = idx
    return codes, uniq


def _column_scaled_svd(X: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-scale X and c before SVD so rank and estimability are invariant to predictor units."""
    col_scale = np.max(np.abs(X), axis=0)
    nonzero = col_scale > 0.0
    scale_safe = np.where(nonzero, col_scale, 1.0)
    X_s = X / scale_safe[None, :]
    c_s = np.where(nonzero, c / scale_safe, c)
    u, s, vt = np.linalg.svd(X_s, full_matrices=False)
    tol = float(s[0]) * max(X_s.shape) * 1e-10 if s.size else 0.0
    keep = s > tol
    return u, s, vt, keep, c_s


def _contrast_estimable(X_sub: np.ndarray, c: np.ndarray) -> bool:
    """Return True iff contrast c lies in the row space of X_sub and residual df > 0."""
    n_obs, n_col = X_sub.shape
    if n_obs <= 1:
        return False
    col_scale = np.max(np.abs(X_sub), axis=0)
    # If contrast puts nonzero weight on an identically zero column, it is not estimable
    if np.any((col_scale == 0.0) & (c != 0.0)):
        return False
    _, s, vt, keep, c_s = _column_scaled_svd(X_sub, c)
    rank = int(np.sum(keep))
    if rank == 0 or n_obs <= rank:
        return False
    c_norm = float(np.linalg.norm(c_s))
    if c_norm <= 0.0:
        return False
    v_keep = vt[keep]
    c_proj = v_keep.T @ (v_keep @ c_s)
    return float(np.linalg.norm(c_s - c_proj)) <= 1e-7 * c_norm


def _column_scaled_dual(X: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (leverage h, contrast dual vector w = X (X^T X)^+ c) invariant to column scaling."""
    u, s, vt, keep, c_s = _column_scaled_svd(X, c)
    Q = u[:, keep]
    h = np.sum(Q * Q, axis=1)
    if np.any(keep):
        w = Q @ ((vt[keep] @ c_s) / s[keep])
    else:
        w = np.zeros(X.shape[0], dtype=np.float64)
    return h, w


def _stratified_background_indices(
    Y: np.ndarray,
    testable: np.ndarray,
    exclude_idx: np.ndarray,
    n_bg: int,
) -> np.ndarray:
    """Deterministically pick n_bg abundance-stratified testable background genes."""
    G = Y.shape[0]
    if n_bg <= 0 or G <= exclude_idx.size:
        return np.empty(0, dtype=np.int64)
    mask = np.asarray(testable, dtype=bool).copy()
    mask[exclude_idx] = False
    valid_rows = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    mask &= valid_rows
    pool = np.flatnonzero(mask)
    if pool.size == 0:
        fallback = valid_rows.copy()
        fallback[exclude_idx] = False
        pool = np.flatnonzero(fallback)
    if pool.size <= n_bg:
        return pool.astype(np.int64)
    abund = np.mean(Y[pool], axis=1)
    order = np.argsort(abund, kind="mergesort")
    pick_pos = np.linspace(0, pool.size - 1, n_bg, dtype=np.int64)
    return pool[order[pick_pos]].astype(np.int64)


def _select_jackknife_units(
    Y_cand: np.ndarray,
    X: np.ndarray,
    c: np.ndarray,
    log_off_cand: np.ndarray,
    lfc_cand: np.ndarray,
    cluster_codes: np.ndarray | None,
    cluster_labels: list[Any] | None,
    max_units: int,
) -> tuple[list[Any], list[np.ndarray], int]:
    """Select units (samples or clusters) for leave-one-unit-out jackknife."""
    N = X.shape[0]
    if cluster_codes is not None and cluster_labels is not None:
        uniq_units = list(cluster_labels)
        U = len(uniq_units)
        unit_idx_arrays = [np.flatnonzero(cluster_codes == u).astype(np.int64) for u in range(U)]
    else:
        uniq_units = list(range(N))
        U = N
        unit_idx_arrays = [np.array([i], dtype=np.int64) for i in range(N)]

    if U <= max_units:
        return uniq_units, unit_idx_arrays, U

    h, w = _column_scaled_dual(X, c)
    u_svd, _, _, keep, _ = _column_scaled_svd(X, c)
    Q = u_svd[:, keep]

    # Candidate gene log-normalized residuals R = (I - Q Q^T) Z
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if log_off_cand.ndim == 2:
            off_c = log_off_cand - np.mean(log_off_cand, axis=1, keepdims=True)
            sf_mat = np.exp(np.clip(off_c, -50.0, 50.0))
            Z = np.log2(np.maximum(Y_cand, 0.0) / sf_mat + 0.5)
        else:
            off_c = log_off_cand - float(np.mean(log_off_cand))
            sf = np.exp(np.clip(off_c, -50.0, 50.0))
            Z = np.log2(np.maximum(Y_cand, 0.0) / sf[None, :] + 0.5)
    Z = np.where(np.isfinite(Z), Z, 0.0)
    R = Z - (Z @ Q) @ Q.T
    med_r = np.median(R, axis=1, keepdims=True)
    mad_r = np.median(np.abs(R - med_r), axis=1, keepdims=True) * 1.4826
    sd_r = np.std(R, axis=1, keepdims=True)
    scale_r = np.where(mad_r > 1e-6, mad_r, np.where(sd_r > 1e-6, sd_r, 1.0))
    R_std = R / scale_r

    denom_h = np.maximum(1.0 - h, 0.05)
    signs = np.where(np.isfinite(lfc_cand) & (lfc_cand != 0.0), np.sign(lfc_cand), 1.0)
    sample_infl = (signs[:, None] * R_std) * (w / denom_h)[None, :]

    unit_infl = np.empty((Y_cand.shape[0], U), dtype=np.float64)
    unit_lev = np.empty(U, dtype=np.float64)
    for u_pos, members in enumerate(unit_idx_arrays):
        unit_infl[:, u_pos] = np.sum(sample_infl[:, members], axis=1)
        unit_lev[u_pos] = float(np.sum(h[members]))

    chosen: list[int] = []
    chosen_set: set[int] = set()
    per_gene_top_u = np.argmax(unit_infl, axis=1)
    per_gene_top_v = unit_infl[np.arange(Y_cand.shape[0]), per_gene_top_u]
    for g_ord in np.argsort(-per_gene_top_v, kind="mergesort"):
        u_best = int(per_gene_top_u[g_ord])
        if u_best not in chosen_set:
            chosen.append(u_best)
            chosen_set.add(u_best)
            if len(chosen) >= max_units:
                break

    if len(chosen) < max_units:
        max_pos_infl = np.max(np.maximum(unit_infl, 0.0), axis=0)
        max_abs_infl = np.max(np.abs(unit_infl), axis=0)
        lev_norm = unit_lev / max(float(np.max(unit_lev)), 1e-12)
        infl_norm = max_pos_infl / max(float(np.max(max_pos_infl)), 1e-12)
        abs_norm = max_abs_infl / max(float(np.max(max_abs_infl)), 1e-12)
        score = 0.55 * infl_norm + 0.25 * abs_norm + 0.20 * lev_norm
        for u_pos in np.argsort(-score, kind="mergesort"):
            u_int = int(u_pos)
            if u_int not in chosen_set:
                chosen.append(u_int)
                chosen_set.add(u_int)
                if len(chosen) >= max_units:
                    break

    chosen.sort()
    return [uniq_units[i] for i in chosen], [unit_idx_arrays[i] for i in chosen], U


def _extract_pilot_calibration(
    fit: Mapping[str, object] | None,
    counts: np.ndarray | None,
) -> dict[str, object] | None:
    """Extract empirical median and IQR of dispersion phi and mean count from pilot data.

    Column-order invariant: never guesses which column of ``fit['beta']`` is an
    intercept when ``beta.shape[1] > 1`` and ``counts`` is absent. Raises
    ``ValueError`` if pilot data is provided but contains no valid expressed/testable
    genes.
    """
    if fit is None and counts is None:
        return None

    fit_inner: Mapping[str, object] | None = None
    sf: np.ndarray | None = None
    testable: np.ndarray | None = None
    if fit is not None:
        if not isinstance(fit, Mapping):
            raise TypeError(
                f"fit must be a mapping (output of run_de or fit_huber_nb_glm), got {type(fit).__name__}."
            )
        if "fit" in fit and isinstance(fit["fit"], Mapping):
            fit_inner = fit["fit"]
            if "size_factors" in fit and fit["size_factors"] is not None:
                sf = np.asarray(fit["size_factors"], dtype=np.float64).reshape(-1)
        else:
            fit_inner = fit
        if "testable" in fit_inner:
            testable = np.asarray(fit_inner["testable"], dtype=bool).reshape(-1)
            if testable.size == 0 or not np.any(testable):
                raise ValueError("Pilot fit contains no testable genes for calibration.")

    phi_vals: np.ndarray | None = None
    mu_vals: np.ndarray | None = None
    source_parts: list[str] = []
    warnings_list: list[str] = []

    if counts is not None:
        Y = np.asarray(counts, dtype=np.float64)
        if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0:
            raise ValueError("counts must be a non-empty 2D (G, N) array.")
        valid_rows = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
        if testable is not None and testable.shape[0] == Y.shape[0]:
            mask = valid_rows & testable
        else:
            mask = valid_rows
        if not np.any(mask):
            raise ValueError("Pilot counts contain no valid finite non-negative testable rows for calibration.")
        Y_use = Y[mask]
        if sf is not None and sf.shape[0] == Y.shape[1] and np.all(np.isfinite(sf)) and np.all(sf > 0.0):
            sf_norm = sf / float(np.exp(np.mean(np.log(sf))))
            Y_norm = Y_use / sf_norm[None, :]
        else:
            lib = np.sum(Y_use, axis=0)
            pos = lib > 0.0
            if np.any(pos):
                gm = float(np.exp(np.mean(np.log(lib[pos]))))
                sf_est = np.where(pos, lib / gm, 1.0)
                Y_norm = Y_use / sf_est[None, :]
            else:
                Y_norm = Y_use
        row_mean = np.mean(Y_norm, axis=1)
        expr = row_mean >= 1.0
        if int(np.sum(expr)) < 10:
            expr = row_mean > 0.0
        if not np.any(expr):
            raise ValueError("Pilot counts contain no expressed (positive-count) genes for calibration.")
        mu_vals = row_mean[expr]
        if fit_inner is None and Y_norm.shape[1] >= 2:
            row_var = np.var(Y_norm[expr], axis=1, ddof=1)
            phi_mom = np.maximum((row_var - mu_vals) / np.maximum(mu_vals * mu_vals, 1e-12), 1e-4)
            phi_vals = phi_mom[np.isfinite(phi_mom)]
            source_parts.append("counts_mom")
        else:
            source_parts.append("counts")

    if fit_inner is not None:
        source_parts.append("fit")
        if "phi_group" in fit_inner:
            pg = np.asarray(fit_inner["phi_group"], dtype=np.float64)
            if pg.ndim == 2:
                with np.errstate(invalid="ignore"):
                    phi_gene = np.nanmean(pg, axis=1)
            else:
                phi_gene = pg.reshape(-1)
            mask_phi = np.isfinite(phi_gene) & (phi_gene >= 0.0)
            if testable is not None and testable.shape == phi_gene.shape:
                mask_phi &= testable
            if np.any(mask_phi):
                phi_vals = phi_gene[mask_phi]
        if mu_vals is None:
            if "mu_hat" in fit_inner and fit_inner["mu_hat"] is not None:
                mh = np.asarray(fit_inner["mu_hat"], dtype=np.float64)
                if mh.ndim == 2:
                    if sf is not None and sf.shape[0] == mh.shape[1] and np.all(sf > 0.0):
                        sf_norm = sf / float(np.exp(np.mean(np.log(sf))))
                        mh_norm = mh / sf_norm[None, :]
                    else:
                        mh_norm = mh
                    row_m = np.nanmean(mh_norm, axis=1)
                    mask_m = np.isfinite(row_m) & (row_m > 0.0)
                    if testable is not None and testable.shape == row_m.shape:
                        mask_m &= testable
                    if np.any(mask_m):
                        m_use = row_m[mask_m]
                        expr_m = m_use >= 1.0
                        mu_vals = m_use[expr_m] if int(np.sum(expr_m)) >= 10 else m_use
            elif "beta" in fit_inner:
                beta = np.asarray(fit_inner["beta"], dtype=np.float64)
                if beta.ndim == 2 and beta.shape[1] == 1:
                    b0 = beta[:, 0]
                    mask_b = np.isfinite(b0)
                    if testable is not None and testable.shape == b0.shape:
                        mask_b &= testable
                    if np.any(mask_b):
                        mu_est = np.exp(np.clip(b0[mask_b], -10.0, 20.0))
                        expr_b = mu_est >= 1.0
                        mu_vals = mu_est[expr_b] if int(np.sum(expr_b)) >= 10 else mu_est
                else:
                    warnings_list.append(
                        "fit has >1 design columns and no counts/mu_hat; pass counts=... to calibrate mean_count."
                    )

    if phi_vals is None and mu_vals is None:
        raise ValueError("Could not extract finite dispersion or abundance parameters from pilot input.")

    calib: dict[str, object] = {
        "source": "+".join(source_parts) if source_parts else "pilot",
        "warnings": warnings_list,
    }
    if phi_vals is not None and phi_vals.size > 0:
        q25, q50, q75 = np.quantile(phi_vals, [0.25, 0.50, 0.75])
        calib.update(
            {
                "phi_median": float(q50),
                "phi_q25": float(q25),
                "phi_q75": float(q75),
                "phi_iqr": float(q75 - q25),
                "n_phi_genes": int(phi_vals.size),
            }
        )
    if mu_vals is not None and mu_vals.size > 0:
        q25, q50, q75 = np.quantile(mu_vals, [0.25, 0.50, 0.75])
        calib.update(
            {
                "mean_count_median": float(q50),
                "mean_count_q25": float(q25),
                "mean_count_q75": float(q75),
                "mean_count_iqr": float(q75 - q25),
                "n_expressed_genes": int(mu_vals.size),
            }
        )
    return calib


def _ihw_abundance_covariate(
    Y: np.ndarray,
    sf: np.ndarray,
    log_offset: np.ndarray | None,
) -> np.ndarray:
    """Compute the exact abundance covariate matching quickmaffs.pipeline.run_de."""
    if log_offset is None:
        return independent_abundance_covariate(Y, size_factors=sf)
    off_arr = np.asarray(log_offset, dtype=np.float64)
    if off_arr.ndim == 2 and off_arr.shape == Y.shape:
        off_shift = off_arr - float(np.nanmean(off_arr))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_y = np.where(Y > 0.0, np.log(np.where(Y > 0.0, Y, 1.0)) - off_shift, -np.inf)
        max_l = np.max(log_y, axis=1)
        has_pos = np.isfinite(max_l)
        cov = np.full(Y.shape[0], -np.inf, dtype=np.float64)
        if np.any(has_pos):
            cov[has_pos] = max_l[has_pos] + np.log(
                np.mean(np.exp(log_y[has_pos] - max_l[has_pos, None]), axis=1)
            )
        bad_row = np.any(~np.isfinite(Y) | (Y < 0.0) | (~np.isfinite(off_arr)), axis=1)
        cov[bad_row] = np.nan
        all_zero = (~bad_row) & (~has_pos)
        if np.any(all_zero):
            floor = float(np.nanmin(cov[has_pos])) - 1.0 if np.any(has_pos) else -1.0
            cov[all_zero] = floor
        return cov
    if off_arr.ndim == 1 and off_arr.shape == (Y.shape[1],) and np.all(np.isfinite(off_arr)):
        off_c = off_arr - float(np.mean(off_arr))
        sf_eff = np.exp(np.clip(off_c, -700.0, 700.0))
        return independent_abundance_covariate(Y, size_factors=sf_eff)
    return independent_abundance_covariate(Y, size_factors=sf)


# ---------------------------------------------------------------------------
# 1. Automated Red-Team Discovery Audit ("Try to Break Every Hit")
# ---------------------------------------------------------------------------


def audit_discoveries(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    de_result: Mapping[str, object],
    *,
    gene_names: Sequence[str] | np.ndarray | None = None,
    top_n: int = 50,
    gene_indices: Sequence[int] | np.ndarray | None = None,
    clusters: Sequence[Any] | np.ndarray | None = None,
    groups: Sequence[Any] | np.ndarray | None = None,
    log_offset: np.ndarray | None = None,
    gamma_scale: float = 0.25,
    mu_scale_shift: float | None = None,
    lfc_threshold: float = 0.0,
    alpha: float = 0.05,
    check_pca_be: bool = True,
    check_jackknife: bool = True,
    max_jackknife_units: int = 40,
    only_significant: bool = True,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
    n_threads: int = 0,
    epistemic_frontier: bool = False,
    observed_covariate_names: Sequence[str] | Mapping[int, str] | None = None,
    epistemic_r_grid: Sequence[float] | np.ndarray | None = None,
    epistemic_n_grid: int = 11,
) -> dict[str, object]:
    """Stress-test candidate differential expression discoveries before bench follow-up.

    Evaluates every audited hit across four orthogonal failure modes:
    1. Leave-one-unit-out jackknife stability (single sample or entire donor/cluster).
    2. Compositional scale-shift breakdown (exact ``gamma_star`` and ``q_scale``).
    3. Latent confounder survival via orthogonal Buja-Eyuboglu PCA-BE surrogates.
    4. Cohort-level unmodeled sample correlation / latent-cluster warning.

    Assigns each audited gene a deterministic reproducibility grade (``A``-``F``)
    and plain-English diagnostic flags.
    """
    Y = np.asarray(counts, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0:
        raise ValueError("counts must be a non-empty 2D (G, N) array.")
    G, N = Y.shape
    if X_arr.ndim != 2 or X_arr.shape[0] != N:
        raise ValueError(f"X shape {X_arr.shape} must have N={N} rows matching counts.")
    if c_arr.shape != (X_arr.shape[1],):
        raise ValueError(f"contrast length {c_arr.shape[0]} must match X columns {X_arr.shape[1]}.")
    if not isinstance(de_result, Mapping):
        raise TypeError(f"de_result must be a mapping (output of run_de), got {type(de_result).__name__}.")
    alpha_f = _validate_alpha(alpha, "alpha")
    gamma_f = _validate_nonneg_float(gamma_scale, "gamma_scale")
    tau_f = _validate_nonneg_float(lfc_threshold, "lfc_threshold")
    if isinstance(top_n, (bool, np.bool_)) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 0:
        raise ValueError(f"top_n must be a non-negative integer, got {top_n!r}.")
    top_n_i = int(top_n)
    if (
        isinstance(max_jackknife_units, (bool, np.bool_))
        or not isinstance(max_jackknife_units, (int, np.integer))
        or int(max_jackknife_units) < 1
    ):
        raise ValueError(f"max_jackknife_units must be a positive integer, got {max_jackknife_units!r}.")
    max_jk_i = int(max_jackknife_units)
    if not isinstance(epistemic_frontier, (bool, np.bool_)):
        raise TypeError(f"epistemic_frontier must be a bool, got {type(epistemic_frontier).__name__}.")
    epistemic_frontier = bool(epistemic_frontier)

    if gene_names is not None:
        gnames_all = [str(g) for g in gene_names]
        if len(gnames_all) != G:
            raise ValueError(f"gene_names length ({len(gnames_all)}) must match G={G}.")
    else:
        gnames_all = [f"gene_{i}" for i in range(G)]

    groups_codes: np.ndarray | None = None
    if groups is not None:
        groups_codes, _ = _canonical_unit_codes(groups, "groups", N)

    cluster_codes: np.ndarray | None = None
    cluster_labels: list[Any] | None = None
    if clusters is not None:
        cluster_codes, cluster_labels = _canonical_unit_codes(clusters, "clusters", N)

    # Extract baseline DE statistics from de_result
    fit_full = de_result.get("fit")
    if not isinstance(fit_full, Mapping):
        raise ValueError("de_result must contain a 'fit' mapping from run_de().")

    # Guard against silently downgrading a clustered baseline fit to sample deletion
    fit_n_clusters_raw = fit_full.get("n_clusters", None)
    if cluster_codes is None and fit_n_clusters_raw is not None:
        nc_arr = np.asarray(fit_n_clusters_raw).reshape(-1)
        if nc_arr.size > 0 and np.isfinite(nc_arr[0]) and 0 < int(nc_arr[0]) < N:
            raise ValueError(
                f"de_result was fit with clusters (n_clusters={int(nc_arr[0])} < N={N}); "
                "pass the matching clusters=... array to audit_discoveries."
            )

    lfc_adj_full = np.asarray(de_result["lfc_log2"], dtype=np.float64).reshape(-1)
    lfc_raw_full = np.asarray(fit_full["lfc_log2"], dtype=np.float64).reshape(-1)
    p_comp_full = np.asarray(de_result["p_comp"], dtype=np.float64).reshape(-1)
    q_comp_full = np.asarray(de_result["q_comp"], dtype=np.float64).reshape(-1)
    testable_full = np.asarray(fit_full["testable"], dtype=bool).reshape(-1)
    if (
        lfc_adj_full.shape != (G,)
        or lfc_raw_full.shape != (G,)
        or p_comp_full.shape != (G,)
        or q_comp_full.shape != (G,)
        or testable_full.shape != (G,)
    ):
        raise ValueError("de_result gene arrays do not match counts.shape[0].")

    # Preserve baseline mu_scale_shift if not explicitly overridden
    if mu_scale_shift is None:
        diff_mask = testable_full & np.isfinite(lfc_adj_full) & np.isfinite(lfc_raw_full)
        if np.any(diff_mask):
            diffs = lfc_adj_full[diff_mask] - lfc_raw_full[diff_mask]
            mu_shift_f = float(np.median(diffs))
            if abs(mu_shift_f) <= 1e-12:
                mu_shift_f = 0.0
        else:
            mu_shift_f = 0.0
    else:
        if isinstance(mu_scale_shift, (bool, np.bool_, str, bytes)) or not math.isfinite(float(mu_scale_shift)):
            raise ValueError(f"mu_scale_shift must be a finite float, got {mu_scale_shift!r}.")
        mu_shift_f = float(mu_scale_shift)

    # Size factors and effective offset matching run_de (supporting custom 1D and 2D log_offset)
    if "size_factors" in de_result and de_result["size_factors"] is not None:
        sf = np.asarray(de_result["size_factors"], dtype=np.float64).reshape(-1)
        if sf.shape != (N,) or not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
            raise ValueError("de_result['size_factors'] must be finite, strictly positive, length N.")
    else:
        sf = np.ones(N, dtype=np.float64)
    log_sf = np.log(sf)
    log_sf -= float(np.mean(log_sf))

    if log_offset is not None:
        off_eff = np.asarray(log_offset, dtype=np.float64)
        if off_eff.ndim == 1:
            if off_eff.shape != (N,):
                raise ValueError(f"1D log_offset length ({off_eff.shape[0]}) must match N={N}.")
        elif off_eff.ndim == 2:
            if off_eff.shape != (G, N):
                raise ValueError(f"2D log_offset shape {off_eff.shape} must match counts shape {(G, N)}.")
        else:
            raise ValueError(f"log_offset must be 1D (N,) or 2D (G, N), got ndim={off_eff.ndim}.")
    else:
        off_eff = log_sf

    # Handle baseline fits that already included PCA-BE factors in X_use
    baseline_pca_info = de_result.get("pca_be")
    baseline_k_pc = 0
    X_eff = X_arr
    c_eff = c_arr
    if isinstance(baseline_pca_info, Mapping) and int(baseline_pca_info.get("k_selected", 0)) > 0:
        pcs_base = np.asarray(baseline_pca_info["pcs"], dtype=np.float64)
        k_base = int(baseline_pca_info["k_selected"])
        fit_beta = np.asarray(fit_full.get("beta", np.empty((G, 0))), dtype=np.float64)
        if pcs_base.shape == (N, k_base) and fit_beta.ndim == 2 and fit_beta.shape[1] == X_arr.shape[1] + k_base:
            baseline_k_pc = k_base
            X_eff = np.hstack([X_arr, pcs_base])
            c_eff = np.concatenate([c_arr, np.zeros(k_base, dtype=np.float64)])

    # Align q_comp, p_scale, q_scale, gamma_star with requested (gamma_scale, mu_scale_shift, lfc_threshold, alpha)
    ihw_info = de_result.get("ihw_info")
    used_ihw = isinstance(ihw_info, Mapping)
    ihw_base_alpha = float(ihw_info["comp"]["alpha"]) if (used_ihw and isinstance(ihw_info.get("comp"), Mapping)) else alpha_f
    cov_ihw_cached: np.ndarray | None = None
    if used_ihw and abs(ihw_base_alpha - alpha_f) > 1e-12:
        cov_ihw_cached = _ihw_abundance_covariate(Y, sf, log_offset)
        q_comp_full = ihw_adjust(p_comp_full, cov_ihw_cached, alpha=alpha_f, testable=testable_full)["q_ihw"]

    de_gamma = de_result.get("gamma_scale", None)
    same_gamma = de_gamma is not None and abs(float(de_gamma) - gamma_f) <= 1e-12
    same_shift = abs(mu_shift_f - float(np.median(lfc_adj_full[testable_full] - lfc_raw_full[testable_full]))) <= 1e-12 if np.any(testable_full) else True
    same_scale_spec = same_gamma and same_shift and (tau_f == 0.0) and (not used_ihw or abs(ihw_base_alpha - alpha_f) <= 1e-12)

    if same_scale_spec and "p_scale" in de_result and "q_scale" in de_result:
        p_scale_full = np.asarray(de_result["p_scale"], dtype=np.float64).reshape(-1)
        q_scale_full = np.asarray(de_result["q_scale"], dtype=np.float64).reshape(-1)
        lfc_scale_full = lfc_adj_full
    else:
        sc_re, _ = scale_propagate_from_fit(
            fit_full, Y, X_eff, c_eff, gamma_f, mu_shift_f, tau_f, n_threads=n_threads
        )
        p_scale_full = np.asarray(sc_re["p_scale"], dtype=np.float64).reshape(-1)
        lfc_scale_full = np.asarray(sc_re["lfc_adjusted_log2"], dtype=np.float64).reshape(-1)
        if used_ihw:
            if cov_ihw_cached is None:
                cov_ihw_cached = _ihw_abundance_covariate(Y, sf, log_offset)
            q_scale_full = ihw_adjust(p_scale_full, cov_ihw_cached, alpha=alpha_f, testable=testable_full)["q_ihw"]
        else:
            q_scale_full = bh_adjust(p_scale_full)

    if (
        abs(alpha_f - 0.05) <= 1e-12
        and same_shift
        and tau_f == 0.0
        and "gamma_star" in de_result
        and de_result["gamma_star"] is not None
    ):
        gamma_star_full = np.asarray(de_result["gamma_star"], dtype=np.float64).reshape(-1)
    else:
        sc_gs, gs_05 = scale_propagate_from_fit(
            fit_full, Y, X_eff, c_eff, gamma_f, mu_shift_f, tau_f, n_threads=n_threads
        )
        if abs(alpha_f - 0.05) <= 1e-12:
            gamma_star_full = np.asarray(gs_05, dtype=np.float64).reshape(-1)
        else:
            se_comp_s = np.asarray(sc_gs["se_comp_log2"], dtype=np.float64).reshape(-1)
            df_eff_full = np.asarray(de_result.get("df_eff", fit_full["df_eff"]), dtype=np.float64).reshape(-1)
            gamma_star_full = np.asarray(
                scale_robustness_breakpoint(
                    lfc_raw_full,
                    se_comp_s,
                    mu_scale_shift=mu_shift_f,
                    alpha=alpha_f,
                    df=df_eff_full,
                    lfc_threshold=tau_f,
                    n_threads=n_threads,
                ),
                dtype=np.float64,
            ).reshape(-1)
            # Preserve exact neutral / empty-arm boundary zeroing from scale_propagate_from_fit
            neutral_zero = (~testable_full) | (np.asarray(gs_05, dtype=np.float64).reshape(-1) == 0.0)
            gamma_star_full = np.where(neutral_zero, 0.0, gamma_star_full)

    # Candidate gene selection (strict integer validation for explicit gene_indices)
    sig_mask = testable_full & np.isfinite(q_comp_full) & (q_comp_full <= alpha_f)
    n_significant = int(np.sum(sig_mask))
    if gene_indices is not None:
        raw_seq = gene_indices.tolist() if isinstance(gene_indices, np.ndarray) else list(gene_indices)
        seen_idx: set[int] = set()
        cand_list: list[int] = []
        for pos, item in enumerate(raw_seq):
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(
                    f"gene_indices must contain exact integers, got {item!r} ({type(item).__name__}) at position {pos}."
                )
            gi = int(item)
            if gi < 0 or gi >= G:
                raise ValueError(f"gene_indices[{pos}]={gi} out of bounds for G={G}.")
            if gi not in seen_idx:
                seen_idx.add(gi)
                cand_list.append(gi)
        cand_idx = np.asarray(cand_list, dtype=np.int64)
    else:
        pool_mask = sig_mask if only_significant else (testable_full & np.isfinite(p_comp_full))
        pool = np.flatnonzero(pool_mask)
        if pool.size == 0 or top_n_i == 0:
            cand_idx = np.empty(0, dtype=np.int64)
        else:
            q_key = np.where(np.isfinite(q_comp_full[pool]), q_comp_full[pool], 2.0)
            p_key = np.where(np.isfinite(p_comp_full[pool]), p_comp_full[pool], 2.0)
            lfc_key = -np.where(np.isfinite(lfc_scale_full[pool]), np.abs(lfc_scale_full[pool]), 0.0)
            order = np.lexsort((lfc_key, p_key, q_key))
            cand_idx = pool[order[:top_n_i]].astype(np.int64)

    # 4. Latent-cluster correlation audit (respecting clusters and run_de's 400-sample cap)
    latent_clusters: dict[str, object] | None = None
    latent_clusters_warning = False
    if cluster_codes is None:
        preflight = de_result.get("preflight")
        has_preflight_key = isinstance(preflight, Mapping) and ("latent_clusters" in preflight)
        if has_preflight_key and isinstance(preflight["latent_clusters"], Mapping):
            latent_clusters = dict(preflight["latent_clusters"])
        elif (not has_preflight_key) and 12 <= N <= 400 and G >= 50:
            try:
                valid_lc = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
                if int(np.sum(valid_lc)) >= 50:
                    if off_eff.ndim == 2:
                        valid_lc &= np.all(np.isfinite(off_eff), axis=1)
                        Y_lc = Y[valid_lc]
                        off_lc = off_eff[valid_lc]
                        off_lc_c = off_lc - float(np.mean(off_lc))
                        with np.errstate(divide="ignore", over="ignore"):
                            A_norm = np.where(
                                Y_lc > 0.0,
                                np.exp(np.clip(np.log(np.where(Y_lc > 0.0, Y_lc, 1.0)) - off_lc_c, -700.0, 700.0)),
                                0.0,
                            )
                        latent_clusters = detect_latent_clusters(
                            A_norm, X_eff, size_factors=np.ones(N, dtype=np.float64)
                        )
                    else:
                        off_c = off_eff - float(np.mean(off_eff))
                        sf_lc = np.exp(np.clip(off_c, -700.0, 700.0))
                        latent_clusters = detect_latent_clusters(Y[valid_lc], X_eff, size_factors=sf_lc)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                latent_clusters = None
        if isinstance(latent_clusters, Mapping):
            latent_clusters_warning = bool(latent_clusters.get("warning", False))

    M = int(cand_idx.size)
    cand_names = [gnames_all[i] for i in cand_idx.tolist()]
    lfc_c = lfc_scale_full[cand_idx]
    lfc_raw_c = lfc_raw_full[cand_idx]
    p_comp_c = p_comp_full[cand_idx]
    q_comp_c = q_comp_full[cand_idx]
    p_scale_c = p_scale_full[cand_idx]
    q_scale_c = q_scale_full[cand_idx]
    gstar_c = gamma_star_full[cand_idx]
    testable_c = testable_full[cand_idx]

    scale_proof_c = testable_c & np.isfinite(gstar_c) & (gstar_c >= 0.50)
    scale_tier_c: list[str] = []
    for i in range(M):
        if not testable_c[i] or not math.isfinite(float(gstar_c[i])):
            scale_tier_c.append("untestable")
        elif gstar_c[i] >= 0.50:
            scale_tier_c.append("scale_proof")
        elif gstar_c[i] >= 0.25:
            scale_tier_c.append("moderate")
        else:
            scale_tier_c.append("scale_sensitive")

    # Refit panel: exact full genome when G <= 300; stratified background panel when G > 300
    if M > 0:
        if G <= 300:
            bg_idx = np.setdiff1d(np.arange(G, dtype=np.int64), cand_idx, assume_unique=False)
        else:
            target_bg = 120 if N < eb_small_n_threshold else max(60, 100 - M)
            bg_idx = _stratified_background_indices(Y, testable_full, cand_idx, target_bg)
        sub_idx = np.concatenate([cand_idx, bg_idx])
        Y_sub = Y[sub_idx]
        off_sub = off_eff[sub_idx] if off_eff.ndim == 2 else off_eff
    else:
        bg_idx = np.empty(0, dtype=np.int64)
        sub_idx = np.empty(0, dtype=np.int64)
        Y_sub = np.empty((0, N), dtype=np.float64)
        off_sub = off_eff

    # 1. Leave-One-Unit-Out Jackknife Stability
    jk_checked = bool(check_jackknife and M > 0)
    jk_status = "ran" if jk_checked else ("disabled" if not check_jackknife else "no_candidates")
    jk_max_p = np.full(M, np.nan, dtype=np.float64)
    jk_min_abs_lfc = np.full(M, np.nan, dtype=np.float64)
    jk_sign_stable = np.full(M, True, dtype=bool)
    jk_sign_flipped = np.zeros(M, dtype=bool)
    jk_untestable_drop = np.zeros(M, dtype=bool)
    jk_fragile = np.zeros(M, dtype=bool)
    jk_worst_unit: list[Any] = [None] * M
    jk_units_tested = 0
    jk_units_total = len(cluster_labels) if cluster_labels is not None else N
    jk_non_estimable_units = 0

    if jk_checked:
        off_cand = off_eff[cand_idx] if off_eff.ndim == 2 else off_eff
        units_ids, units_members, jk_units_total = _select_jackknife_units(
            Y[cand_idx], X_eff, c_eff, off_cand, lfc_raw_c, cluster_codes, cluster_labels, max_jk_i
        )
        jk_units_tested = len(units_ids)

        def _fit_one_drop(u_pos: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, bool]:
            drop = units_members[u_pos]
            keep_mask = np.ones(N, dtype=bool)
            keep_mask[drop] = False
            X_k = X_eff[keep_mask]
            cl_k = cluster_codes[keep_mask] if cluster_codes is not None else None
            if (cl_k is not None and np.unique(cl_k).size < 2) or not _contrast_estimable(X_k, c_eff):
                return (
                    u_pos,
                    np.full(M, np.nan, dtype=np.float64),
                    np.ones(M, dtype=np.float64),
                    np.zeros(M, dtype=bool),
                    False,
                )
            if off_sub.ndim == 2:
                off_k = off_sub[:, keep_mask]
            else:
                off_k = off_sub[keep_mask]
                if log_offset is None:
                    off_k = off_k - float(np.mean(off_k))
            grp_k = groups_codes[keep_mask] if groups_codes is not None else None
            try:
                f_k = fit_huber_nb_glm(
                    counts=Y_sub[:, keep_mask],
                    X=X_k,
                    log_offset=off_k,
                    contrast=c_eff,
                    groups=grp_k,
                    clusters=cl_k,
                    c_huber=c_huber,
                    use_sample_weights=use_sample_weights,
                    eb_small_n_threshold=eb_small_n_threshold,
                    eb_mode=eb_mode,
                    allow_underdispersion=allow_underdispersion,
                    fast_moments=True,
                    n_threads=1,
                )
                return (
                    u_pos,
                    np.asarray(f_k["lfc_log2"][:M], dtype=np.float64),
                    np.asarray(f_k["p_raw"][:M], dtype=np.float64),
                    np.asarray(f_k["testable"][:M], dtype=bool),
                    True,
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                return (
                    u_pos,
                    np.full(M, np.nan, dtype=np.float64),
                    np.ones(M, dtype=np.float64),
                    np.zeros(M, dtype=bool),
                    False,
                )

        if n_threads == 1 or jk_units_tested <= 2:
            jk_results = [_fit_one_drop(u) for u in range(jk_units_tested)]
        else:
            n_workers = (os.cpu_count() or 4) if n_threads <= 0 else int(n_threads)
            n_workers = max(1, min(jk_units_tested, n_workers))
            with ThreadPoolExecutor(max_workers=n_workers) as pool_ex:
                jk_results = list(pool_ex.map(_fit_one_drop, range(jk_units_tested)))

        lfc_mat = np.empty((jk_units_tested, M), dtype=np.float64)
        p_mat = np.empty((jk_units_tested, M), dtype=np.float64)
        test_mat = np.empty((jk_units_tested, M), dtype=bool)
        for u_pos, lfc_u, p_u, t_u, est_ok in jk_results:
            lfc_mat[u_pos] = lfc_u
            p_mat[u_pos] = np.where(t_u & np.isfinite(p_u), p_u, 1.0)
            test_mat[u_pos] = t_u
            if not est_ok:
                jk_non_estimable_units += 1

        for j in range(M):
            lfc_j = float(lfc_raw_c[j])
            p_col = p_mat[:, j]
            lfc_col = lfc_mat[:, j]
            t_col = test_mat[:, j]
            if not testable_c[j] or not math.isfinite(lfc_j) or lfc_j == 0.0:
                jk_max_p[j] = 1.0
                jk_min_abs_lfc[j] = 0.0
                jk_sign_stable[j] = False
                jk_untestable_drop[j] = bool(not np.all(t_col))
                jk_fragile[j] = True
                jk_worst_unit[j] = units_ids[int(np.argmax(p_col))]
                continue

            sgn = 1.0 if lfc_j > 0.0 else -1.0
            valid_col = t_col & np.isfinite(lfc_col)
            has_untest = bool(not np.all(valid_col))
            signed_valid = np.where(valid_col, sgn * lfc_col, np.nan)
            flipped_mask = valid_col & ((sgn * lfc_col) < 0.0)
            zero_mask = valid_col & (lfc_col == 0.0)
            has_flip = bool(np.any(flipped_mask))
            same_sign = valid_col & ((sgn * lfc_col) > 0.0)

            jk_sign_flipped[j] = has_flip
            jk_untestable_drop[j] = has_untest
            jk_sign_stable[j] = bool(np.all(same_sign))
            signed_floor = np.where(valid_col, sgn * lfc_col, 0.0)
            jk_min_abs_lfc[j] = float(max(0.0, float(np.min(signed_floor))))
            jk_max_p[j] = float(np.max(p_col))
            jk_fragile[j] = bool((not jk_sign_stable[j]) or (jk_max_p[j] > alpha_f))

            # Align worst_unit directly with the primary failure mode reported for this gene
            if has_flip:
                flip_pos = np.flatnonzero(flipped_mask)
                worst_pos = int(flip_pos[int(np.argmin(signed_valid[flip_pos]))])
            elif has_untest:
                untest_pos = np.flatnonzero(~valid_col)
                worst_pos = int(untest_pos[0])
            elif np.any(zero_mask):
                worst_pos = int(np.flatnonzero(zero_mask)[0])
            else:
                worst_pos = int(np.lexsort((signed_floor, -p_col))[0])
            jk_worst_unit[j] = units_ids[worst_pos]

    # 3. Latent Confounder (PCA-BE) Survival
    pca_be_checked = False
    pca_be_status = "disabled" if not check_pca_be else ("no_candidates" if M == 0 else "skipped_small_n")
    pca_be_k_selected = baseline_k_pc
    survives_pca_be = np.ones(M, dtype=bool)
    pca_be_sign_flipped = np.zeros(M, dtype=bool)
    pca_be_lfc = lfc_raw_c.copy()
    pca_be_p = p_comp_c.copy()

    if check_pca_be and M > 0 and baseline_k_pc > 0:
        # Baseline de_result ALREADY incorporated PCA-BE surrogates
        pca_be_checked = True
        pca_be_status = "already_in_baseline"
        pca_be_k_selected = baseline_k_pc
        survives_pca_be = testable_c & np.isfinite(p_comp_c) & (p_comp_c <= alpha_f)
    elif check_pca_be and M > 0 and N >= 12:
        finite_rows = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
        if int(np.sum(finite_rows)) >= 20:
            if off_eff.ndim == 2:
                finite_rows &= np.all(np.isfinite(off_eff), axis=1)
                off_pca = off_eff[finite_rows]
                off_pca = off_pca - float(np.mean(off_pca))
                log_depth_pca = np.mean(off_pca, axis=0)
            else:
                off_pca = off_eff - float(np.mean(off_eff))
                log_depth_pca = off_pca
            if int(np.sum(finite_rows)) >= 20:
                with np.errstate(divide="ignore"):
                    log_counts = np.log(Y[finite_rows])
                    log_norm = np.logaddexp(0.0, log_counts - off_pca) / _LN2
                try:
                    pca_info = pca_be_surrogate_factors(
                        log_norm,
                        design_X=X_eff,
                        contrast=c_eff,
                        log_depth=log_depth_pca,
                    )
                    pca_be_checked = True
                    pca_be_k_selected = int(pca_info["k_selected"])
                    pca_be_status = "ran"
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    pca_be_checked = False
                    pca_be_k_selected = 0
                    pca_be_status = "failed"
                    pca_info = None

                if pca_be_checked and pca_be_k_selected > 0 and pca_info is not None:
                    X_pca = np.hstack([X_eff, pca_info["pcs"]])
                    c_pca = np.concatenate([c_eff, np.zeros(pca_be_k_selected, dtype=np.float64)])
                    if _contrast_estimable(X_pca, c_pca):
                        fit_pca = fit_huber_nb_glm(
                            counts=Y_sub,
                            X=X_pca,
                            log_offset=off_sub,
                            contrast=c_pca,
                            groups=groups_codes,
                            clusters=cluster_codes,
                            c_huber=c_huber,
                            use_sample_weights=use_sample_weights,
                            eb_small_n_threshold=eb_small_n_threshold,
                            eb_mode=eb_mode,
                            allow_underdispersion=allow_underdispersion,
                            fast_moments=True,
                            n_threads=n_threads,
                        )
                        pca_be_lfc = np.asarray(fit_pca["lfc_log2"][:M], dtype=np.float64)
                        pca_t = np.asarray(fit_pca["testable"][:M], dtype=bool)
                        pca_be_p = np.where(
                            pca_t & np.isfinite(fit_pca["p_raw"][:M]),
                            fit_pca["p_raw"][:M],
                            1.0,
                        )
                        for j in range(M):
                            lfc_j = float(lfc_raw_c[j])
                            lfc_p = float(pca_be_lfc[j])
                            same_sgn = (
                                bool(pca_t[j])
                                and math.isfinite(lfc_j)
                                and math.isfinite(lfc_p)
                                and (lfc_j * lfc_p > 0.0)
                            )
                            flipped = (
                                bool(pca_t[j])
                                and math.isfinite(lfc_j)
                                and math.isfinite(lfc_p)
                                and (lfc_j * lfc_p < 0.0)
                            )
                            pca_be_sign_flipped[j] = flipped
                            survives_pca_be[j] = bool(same_sgn and (pca_be_p[j] <= alpha_f))
                    else:
                        pca_be_checked = False
                        pca_be_k_selected = 0
                        pca_be_status = "non_estimable"
                elif pca_be_checked:
                    survives_pca_be = testable_c & np.isfinite(p_comp_c) & (p_comp_c <= alpha_f)
        else:
            pca_be_status = "skipped_few_genes"

    # Optional 4b. Exact P-Dimensional Cluster-Sandwich & Scale Epistemic Robustness Frontier
    # Computed on the IRLS working-weight WLS linearization at the fitted NB GLM parameters
    # (only over testable candidate rows, scattering NaNs cleanly for untestable rows).
    epistemic_cert: dict[str, object] | None = None
    if epistemic_frontier and M > 0:
        beta_full = fit_full.get("beta")
        mu_full = fit_full.get("mu")
        phi_mat_full = fit_full.get("phi_mat")
        phi_grp_full = fit_full.get("phi_group")
        if beta_full is not None and (phi_mat_full is not None or phi_grp_full is not None):
            n_grid_eff = (
                int(np.asarray(epistemic_r_grid, dtype=np.float64).reshape(-1).size)
                if epistemic_r_grid is not None
                else max(2, int(epistemic_n_grid))
            )
            test_pos = np.flatnonzero(testable_c)
            if test_pos.size == 0:
                epistemic_cert = {
                    "baseline_model": "irls_working_linearization",
                    "replicated": np.zeros(M, dtype=bool),
                    "beta_short": np.full(M, np.nan, dtype=np.float64),
                    "se_short": np.full(M, np.nan, dtype=np.float64),
                    "df_short": np.full(M, np.nan, dtype=np.float64),
                    "p_short": np.full(M, np.nan, dtype=np.float64),
                    "gamma_star": np.full(M, np.nan, dtype=np.float64),
                    "rv_cr2": np.full(M, np.nan, dtype=np.float64),
                    "rv_point": np.full(M, np.nan, dtype=np.float64),
                    "worst_case_se_at_rv": np.full(M, np.nan, dtype=np.float64),
                    "worst_case_df_at_rv": np.full(M, np.nan, dtype=np.float64),
                    "worst_case_beta_at_rv": np.full(M, np.nan, dtype=np.float64),
                    "worst_case_p_at_rv": np.full(M, np.nan, dtype=np.float64),
                    "worst_case_u_at_rv": np.zeros((M, N), dtype=np.float64),
                    "max_achievable_a": np.full(M, np.nan, dtype=np.float64),
                    "max_achievable_b": np.full(M, np.nan, dtype=np.float64),
                    "e_subspace_r2": np.full(M, np.nan, dtype=np.float64),
                    "rho_subspace": np.full(M, np.nan, dtype=np.float64),
                    "subspace_dim": np.zeros(M, dtype=np.int64),
                    "cluster_fe_immune": np.zeros(M, dtype=bool),
                    "alpha": np.full(M, alpha_f, dtype=np.float64),
                    "frontier_r": np.full((M, n_grid_eff), np.nan, dtype=np.float64),
                    "frontier_gamma_star": np.full((M, n_grid_eff), np.nan, dtype=np.float64),
                    "frontier_p_max": np.full((M, n_grid_eff), np.nan, dtype=np.float64),
                    "frontier_area": np.full(M, np.nan, dtype=np.float64),
                    "observed_benchmarks": {},
                }
            else:
                t_cand = cand_idx[test_pos]
                Mt = int(t_cand.size)
                beta_t = np.asarray(beta_full, dtype=np.float64)[t_cand]
                if mu_full is not None:
                    mu_t = np.asarray(mu_full, dtype=np.float64)[t_cand]
                else:
                    off_t = off_eff[t_cand] if off_eff.ndim == 2 else off_eff[None, :]
                    mu_t = np.exp(np.clip(off_t + beta_t @ X_eff.T, -20.0, 40.0))
                if phi_mat_full is not None:
                    phi_t = np.asarray(phi_mat_full, dtype=np.float64)[t_cand]
                else:
                    pg_t = np.asarray(phi_grp_full, dtype=np.float64)[t_cand]
                    if pg_t.ndim == 1 or pg_t.shape[1] == 1:
                        phi_t = np.broadcast_to(pg_t.reshape(Mt, 1), (Mt, N))
                    elif groups is not None:
                        # Use factor_ids (sorted label order!) to match fit_huber_nb_glm's phi_group columns exactly
                        _, grp_fit_codes = factor_ids(groups, "groups")
                        if pg_t.shape[1] != int(np.max(grp_fit_codes)) + 1:
                            raise ValueError(
                                f"groups defines {int(np.max(grp_fit_codes)) + 1} dispersion levels, "
                                f"but fit['phi_group'] has {pg_t.shape[1]} columns."
                            )
                        phi_t = pg_t[:, grp_fit_codes]
                    else:
                        raise ValueError(
                            f"fit['phi_group'] has {pg_t.shape[1]} dispersion groups without 'phi_mat'; "
                            "pass the matching groups=... array to audit_discoveries(..., epistemic_frontier=True)."
                        )
                sw_full = fit_full.get("sample_weights")
                sw_c = np.asarray(sw_full, dtype=np.float64) if sw_full is not None else None
                y_work, w_work = working_linearization_from_nb_fit(
                    Y[t_cand],
                    X_eff,
                    beta_t,
                    mu_t,
                    phi_t,
                    sample_weights=sw_c,
                    c_huber=c_huber,
                )
                obs_names_eff: Sequence[str] | Mapping[int, str] | None = observed_covariate_names
                if (
                    observed_covariate_names is not None
                    and not isinstance(observed_covariate_names, Mapping)
                    and not isinstance(observed_covariate_names, (str, bytes))
                    and baseline_k_pc > 0
                    and len(list(observed_covariate_names)) == X_arr.shape[1]
                ):
                    obs_names_eff = list(observed_covariate_names) + [
                        f"PC{k + 1}" for k in range(baseline_k_pc)
                    ]
                ep_sub = epistemic_robustness_certificate(
                    X_eff,
                    y_work,
                    c_eff,
                    clusters=cluster_codes,
                    weights=w_work,
                    alpha=alpha_f,
                    mu_scale_shift=mu_shift_f,
                    lfc_threshold=tau_f,
                    effect_scale=1.0 / _LN2,
                    r_grid=epistemic_r_grid,
                    n_grid=epistemic_n_grid,
                    observed_covariate_names=obs_names_eff,
                )
                if Mt == M:
                    epistemic_cert = dict(ep_sub)
                    epistemic_cert["baseline_model"] = "irls_working_linearization"
                else:
                    # Scatter testable results back into length-M arrays cleanly
                    epistemic_cert = {"baseline_model": "irls_working_linearization"}
                    for k_1d in (
                        "beta_short", "se_short", "df_short", "p_short", "gamma_star",
                        "rv_cr2", "rv_point", "worst_case_se_at_rv", "worst_case_df_at_rv",
                        "worst_case_beta_at_rv", "worst_case_p_at_rv", "max_achievable_a",
                        "max_achievable_b", "e_subspace_r2", "rho_subspace", "frontier_area",
                    ):
                        full_a = np.full(M, np.nan, dtype=np.float64)
                        full_a[test_pos] = np.asarray(ep_sub[k_1d], dtype=np.float64)
                        epistemic_cert[k_1d] = full_a
                    for k_b in ("replicated", "cluster_fe_immune"):
                        full_b = np.zeros(M, dtype=bool)
                        full_b[test_pos] = np.asarray(ep_sub[k_b], dtype=bool)
                        epistemic_cert[k_b] = full_b
                    full_dim = np.zeros(M, dtype=np.int64)
                    full_dim[test_pos] = np.asarray(ep_sub["subspace_dim"], dtype=np.int64)
                    epistemic_cert["subspace_dim"] = full_dim
                    epistemic_cert["alpha"] = np.full(M, alpha_f, dtype=np.float64)
                    full_u = np.zeros((M, N), dtype=np.float64)
                    full_u[test_pos] = np.asarray(ep_sub["worst_case_u_at_rv"], dtype=np.float64)
                    epistemic_cert["worst_case_u_at_rv"] = full_u
                    for k_m in ("frontier_r", "frontier_gamma_star", "frontier_p_max"):
                        sub_m = np.asarray(ep_sub[k_m], dtype=np.float64)
                        full_m = np.full((M, sub_m.shape[1]), np.nan, dtype=np.float64)
                        full_m[test_pos] = sub_m
                        epistemic_cert[k_m] = full_m
                    bm_full: dict[str, dict[str, object]] = {}
                    for cov_k, cov_d in ep_sub["observed_benchmarks"].items():
                        c_out: dict[str, object] = {"columns": cov_d["columns"]}
                        for fk in ("r2_t", "r2_y", "max_r2", "multiple"):
                            fa = np.full(M, np.nan, dtype=np.float64)
                            fa[test_pos] = np.asarray(cov_d[fk], dtype=np.float64)
                            c_out[fk] = fa
                        st_full = ["untestable"] * M
                        sm_full = ["untestable gene"] * M
                        for ti, mi in enumerate(test_pos.tolist()):
                            st_full[mi] = cov_d["status"][ti]
                            sm_full[mi] = cov_d["summary"][ti]
                        c_out["status"] = st_full
                        c_out["summary"] = sm_full
                        bm_full[cov_k] = c_out
                    epistemic_cert["observed_benchmarks"] = bm_full

    # 5. Deterministic Reproducibility Confidence Grading (A / B / C / D / F)
    grades: list[str] = []
    flags_all: list[list[str]] = []
    grade_counts: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "F": 0}
    records: list[dict[str, object]] = []

    for j in range(M):
        g_flags: list[str] = []
        is_test = bool(testable_c[j])
        qc = float(q_comp_c[j])
        qs = float(q_scale_c[j])
        gs = float(gstar_c[j])
        q_comp_ok = math.isfinite(qc) and (qc <= alpha_f)
        q_scale_ok = math.isfinite(qs) and (qs <= alpha_f)
        gs_strong = math.isfinite(gs) and (gs >= 0.50)
        gs_mod = math.isfinite(gs) and (gs >= 0.25)

        if not is_test:
            g_flags.append("untestable")
        if not q_comp_ok:
            g_flags.append(f"fails_q_comp (q={qc:.3g} > {alpha_f:g})")
        if jk_checked:
            if bool(jk_sign_flipped[j]):
                g_flags.append(f"jackknife_sign_flip (worst_unit={jk_worst_unit[j]})")
            elif bool(jk_untestable_drop[j]):
                g_flags.append(f"jackknife_untestable_drop (worst_unit={jk_worst_unit[j]})")
            elif not bool(jk_sign_stable[j]):
                g_flags.append(f"jackknife_zero_lfc (worst_unit={jk_worst_unit[j]})")
            elif not math.isfinite(float(jk_max_p[j])) or float(jk_max_p[j]) > alpha_f:
                g_flags.append(f"jackknife_fragile (max_p={float(jk_max_p[j]):.3g}, worst_unit={jk_worst_unit[j]})")
        else:
            g_flags.append(f"jackknife_not_checked ({jk_status})")
        if pca_be_checked:
            if bool(pca_be_sign_flipped[j]):
                g_flags.append(f"pca_be_sign_flip (lfc_pca={float(pca_be_lfc[j]):+.2f})")
            elif not bool(survives_pca_be[j]):
                g_flags.append(f"weakens_under_pca_be (p_pca={float(pca_be_p[j]):.3g})")
        elif check_pca_be and pca_be_status in ("failed", "non_estimable"):
            g_flags.append(f"pca_be_not_verified ({pca_be_status})")
        if is_test and not gs_mod:
            g_flags.append(f"scale_sensitive (gamma_star={gs:.3f} < 0.25)")
        elif is_test and not gs_strong:
            g_flags.append(f"moderate_scale_margin (gamma_star={gs:.3f} in [0.25, 0.50))")
        if is_test and q_comp_ok and not q_scale_ok:
            g_flags.append(f"fails_q_scale (q_scale={qs:.3g} > {alpha_f:g})")
        if latent_clusters_warning:
            g_flags.append("unmodeled_latent_clusters")

        # Strict hierarchical grade assignment matching rubric
        if (not is_test) or (not q_comp_ok) or (jk_checked and bool(jk_sign_flipped[j])):
            grade = "F"
        elif (
            (jk_checked and (bool(jk_untestable_drop[j]) or (not bool(jk_sign_stable[j])) or (not math.isfinite(float(jk_max_p[j]))) or float(jk_max_p[j]) > alpha_f))
            or (pca_be_checked and bool(pca_be_sign_flipped[j]))
        ):
            grade = "D"
        elif (pca_be_checked and not bool(survives_pca_be[j])) or (not gs_mod):
            grade = "C"
        elif q_scale_ok and gs_strong and (not latent_clusters_warning) and jk_checked:
            grade = "A"
        else:
            grade = "B"

        grades.append(grade)
        grade_counts[grade] += 1
        flags_all.append(g_flags)
        rec_j: dict[str, object] = {
            "gene_index": int(cand_idx[j]),
            "gene": cand_names[j],
            "grade": grade,
            "lfc_log2": float(lfc_c[j]),
            "lfc_raw_log2": float(lfc_raw_c[j]),
            "p_comp": float(p_comp_c[j]),
            "q_comp": qc,
            "p_scale": float(p_scale_c[j]),
            "q_scale": qs,
            "gamma_star": gs,
            "scale_proof": bool(scale_proof_c[j]),
            "scale_tier": scale_tier_c[j],
            "jackknife_max_p": float(jk_max_p[j]),
            "jackknife_min_abs_lfc": float(jk_min_abs_lfc[j]),
            "jackknife_sign_stable": bool(jk_sign_stable[j]),
            "jackknife_sign_flipped": bool(jk_sign_flipped[j]),
            "jackknife_untestable_drop": bool(jk_untestable_drop[j]),
            "jackknife_fragile": bool(jk_fragile[j]),
            "jackknife_worst_unit": jk_worst_unit[j],
            "survives_pca_be": bool(survives_pca_be[j]),
            "pca_be_lfc_log2": float(pca_be_lfc[j]),
            "pca_be_p": float(pca_be_p[j]),
            "flags": g_flags,
        }
        if epistemic_cert is not None:
            rec_j["rv_cr2"] = float(np.asarray(epistemic_cert["rv_cr2"], dtype=np.float64)[j])
            rec_j["rv_point"] = float(np.asarray(epistemic_cert["rv_point"], dtype=np.float64)[j])
            rec_j["max_achievable_a"] = float(np.asarray(epistemic_cert["max_achievable_a"], dtype=np.float64)[j])
            rec_j["max_achievable_b"] = float(np.asarray(epistemic_cert["max_achievable_b"], dtype=np.float64)[j])
            rec_j["cluster_fe_immune"] = bool(np.asarray(epistemic_cert["cluster_fe_immune"], dtype=bool)[j])
            rec_j["frontier_area"] = float(np.asarray(epistemic_cert["frontier_area"], dtype=np.float64)[j])
        records.append(rec_j)

    # Concise plain-English summary
    lines: list[str] = []
    if M == 0:
        if n_significant == 0:
            lines.append(
                f"Discovery audit: 0 statistically significant discoveries (q_comp <= {alpha_f:g}) to audit."
            )
        else:
            lines.append(
                f"Discovery audit: 0 genes audited (top_n={top_n_i}; {n_significant} significant discoveries with q_comp <= {alpha_f:g})."
            )
    else:
        lines.append(
            f"Discovery audit: stress-tested {M} candidate hits (of {n_significant} with q_comp <= {alpha_f:g}, "
            f"gamma_scale={gamma_f:g}): "
            f"{grade_counts['A']} A (Ironclad), {grade_counts['B']} B (Strong), "
            f"{grade_counts['C']} C (Moderate/Scale-Sensitive), "
            f"{grade_counts['D']} D (Fragile), {grade_counts['F']} F (Artifact/Unreplicated)."
        )
        if jk_checked:
            n_frag = int(np.sum(jk_fragile))
            unit_lbl = "clusters" if cluster_codes is not None else "samples"
            lines.append(
                f"  Jackknife ({jk_units_tested}/{jk_units_total} {unit_lbl}): "
                f"{M - n_frag}/{M} hits remain stable; {n_frag} fragile."
            )
        else:
            lines.append(f"  Jackknife: skipped ({jk_status}).")
        n_sp = int(np.sum(scale_proof_c))
        lines.append(
            f"  Scale robustness: {n_sp}/{M} hits are scale-proof (gamma_star >= 0.50 log2)."
        )
        if pca_be_checked:
            n_pca = int(np.sum(survives_pca_be))
            lines.append(
                f"  PCA-BE confounders (k={pca_be_k_selected} factors, {pca_be_status}): {n_pca}/{M} hits survive."
            )
        else:
            lines.append(f"  PCA-BE confounders: skipped ({pca_be_status}).")
    if latent_clusters_warning:
        lc_msg = latent_clusters.get("message", "Unmodeled sample clustering detected.") if latent_clusters else ""
        lines.append(f"  WARNING: Unmodeled latent sample clusters detected! {lc_msg}")
    else:
        lines.append("  Latent sample correlation: clean (no unmodeled cluster warning).")
    if epistemic_cert is not None:
        rv_vals = np.asarray(epistemic_cert["rv_cr2"], dtype=np.float64)
        rvp_vals = np.asarray(epistemic_cert["rv_point"], dtype=np.float64)
        fin_rv = np.isfinite(rv_vals)
        n_imm = int(np.sum(np.asarray(epistemic_cert["cluster_fe_immune"], dtype=bool)))
        if np.any(fin_rv):
            lines.append(
                f"  Epistemic CR2 frontier: median RV_CR2*={float(np.median(rv_vals[fin_rv])):.3f}, "
                f"median RV_point*={float(np.median(rvp_vals[fin_rv])):.3f} "
                f"({n_imm}/{M} cluster-FE immune)."
            )

    out_dict: dict[str, object] = {
        "gene_indices": cand_idx,
        "gene_names": cand_names,
        "lfc_log2": lfc_c,
        "lfc_raw_log2": lfc_raw_c,
        "p_comp": p_comp_c,
        "q_comp": q_comp_c,
        "p_scale": p_scale_c,
        "q_scale": q_scale_c,
        "gamma_star": gstar_c,
        "scale_proof": scale_proof_c,
        "scale_tier": scale_tier_c,
        "jackknife_checked": jk_checked,
        "jackknife_status": jk_status,
        "jackknife_units_tested": jk_units_tested,
        "jackknife_units_total": jk_units_total,
        "jackknife_non_estimable_units": jk_non_estimable_units,
        "jackknife_background_genes": int(bg_idx.size),
        "jackknife_max_p": jk_max_p,
        "jackknife_min_abs_lfc": jk_min_abs_lfc,
        "jackknife_sign_stable": jk_sign_stable,
        "jackknife_sign_flipped": jk_sign_flipped,
        "jackknife_untestable_drop": jk_untestable_drop,
        "jackknife_fragile": jk_fragile,
        "jackknife_worst_unit": jk_worst_unit,
        "pca_be_checked": pca_be_checked,
        "pca_be_status": pca_be_status,
        "pca_be_k_selected": pca_be_k_selected,
        "survives_pca_be": survives_pca_be,
        "pca_be_lfc_log2": pca_be_lfc,
        "pca_be_p": pca_be_p,
        "latent_clusters_warning": latent_clusters_warning,
        "latent_clusters": latent_clusters,
        "grade": grades,
        "grade_counts": grade_counts,
        "flags": flags_all,
        "records": records,
        "n_audited": M,
        "n_significant": n_significant,
        "alpha": alpha_f,
        "gamma_scale": gamma_f,
        "mu_scale_shift": mu_shift_f,
        "lfc_threshold": tau_f,
        "summary_text": "\n".join(lines),
    }
    if epistemic_frontier:
        out_dict["epistemic_frontier"] = epistemic_cert
    return out_dict


# ---------------------------------------------------------------------------
# 2. Pilot-Calibrated Analytical Power & Experimental Design Optimizer
# ---------------------------------------------------------------------------


def _eval_design_point(
    n_arm: float,
    lfc_abs: float,
    phi: float,
    mean_count: float,
    gamma_scale: float,
    alpha: float,
    n_genes: int,
    pi1: float,
    donor_icc: float,
    cells_per_donor: float,
    depth_multiplier: float,
) -> tuple[float, float, float, float, float, float, bool]:
    """Evaluate analytical NB + cluster-ICC + gamma_scale power at one design point.

    Returns (power_bh, power_unadjusted, alpha_bh, se_comp_log2, se_total_log2, df, bh_floor_active).
    """
    mu_eff = mean_count * depth_multiplier
    v_cell = (1.0 / mu_eff) + phi
    v_donor = (v_cell / cells_per_donor) * (1.0 + (cells_per_donor - 1.0) * donor_icc)
    se_comp = math.sqrt(2.0 * v_donor / n_arm) / _LN2
    se_tot = math.hypot(se_comp, gamma_scale)
    df = 2.0 * (n_arm - 1.0)
    alpha_bh, power_bh, floor_active = _solve_bh_operating_point(
        lfc_abs, se_comp, df, gamma_scale, alpha, n_genes, pi1
    )
    power_unadj = _scale_test_power_scalar(lfc_abs, se_comp, df, gamma_scale, alpha)
    return power_bh, power_unadj, alpha_bh, se_comp, se_tot, df, floor_active


def _depth_vs_donors_diagnostic(
    n_ref: float,
    lfc_abs: float,
    phi: float,
    mean_count: float,
    gamma_scale: float,
    alpha: float,
    n_genes: int,
    pi1: float,
    donor_icc: float,
    cells_per_donor: float,
    depth_multiplier: float,
) -> dict[str, object]:
    """Compare equal-fold power gain of 2x sequencing depth vs 2x biological replicates/donors."""
    p_base, _, _, _, _, _, _ = _eval_design_point(
        n_ref, lfc_abs, phi, mean_count, gamma_scale, alpha, n_genes, pi1,
        donor_icc, cells_per_donor, depth_multiplier,
    )
    p_2x_depth, _, _, _, _, _, _ = _eval_design_point(
        n_ref, lfc_abs, phi, mean_count, gamma_scale, alpha, n_genes, pi1,
        donor_icc, cells_per_donor, 2.0 * depth_multiplier,
    )
    p_2x_donors, _, _, _, _, _, _ = _eval_design_point(
        2.0 * n_ref, lfc_abs, phi, mean_count, gamma_scale, alpha, n_genes, pi1,
        donor_icc, cells_per_donor, depth_multiplier,
    )
    dp_depth = p_2x_depth - p_base
    dp_donors = p_2x_donors - p_base

    mu_eff = mean_count * depth_multiplier
    v_tech = 1.0 / mu_eff
    v_bio = phi
    v_tot = v_tech + v_bio
    tech_frac = v_tech / v_tot if v_tot > 0.0 else 0.0
    bio_frac = 1.0 - tech_frac

    if dp_donors > dp_depth + 0.01:
        rec = "donors"
    elif dp_depth > dp_donors + 0.01:
        rec = "depth"
    else:
        rec = "comparable"

    out: dict[str, object] = {
        "n_per_arm_ref": float(n_ref),
        "depth_multiplier_ref": float(depth_multiplier),
        "cells_per_donor_ref": float(cells_per_donor),
        "power_baseline": float(p_base),
        "power_2x_depth": float(p_2x_depth),
        "power_2x_donors": float(p_2x_donors),
        "delta_power_2x_depth": float(dp_depth),
        "delta_power_2x_donors": float(dp_donors),
        "technical_variance_fraction": float(tech_frac),
        "biological_variance_fraction": float(bio_frac),
        "recommendation": rec,
    }
    if cells_per_donor > 1.0:
        p_2x_cells, _, _, _, _, _, _ = _eval_design_point(
            n_ref, lfc_abs, phi, mean_count, gamma_scale, alpha, n_genes, pi1,
            donor_icc, 2.0 * cells_per_donor, depth_multiplier,
        )
        out["power_2x_cells"] = float(p_2x_cells)
        out["delta_power_2x_cells"] = float(p_2x_cells - p_base)

    out["message"] = (
        f"Equal-fold (2x) power comparison at n={n_ref:g}/arm (depth={depth_multiplier:g}x, "
        f"mean_count={mean_count:.1f}, phi={phi:.3f}): biological variance is {100.0 * bio_frac:.0f}% vs "
        f"{100.0 * tech_frac:.0f}% technical Poisson noise. Doubling donors ({n_ref:g} -> {2.0 * n_ref:g}/arm) "
        f"changes BH power by {dp_donors:+.3f} ({p_base:.3f} -> {p_2x_donors:.3f}), whereas doubling "
        f"sequencing depth changes power by {dp_depth:+.3f} ({p_base:.3f} -> {p_2x_depth:.3f}). "
        + (
            "Adding donors yields larger power gain per 2x increase (weigh against per-donor vs per-read cost)."
            if rec == "donors"
            else (
                "Deeper sequencing yields larger power gain per 2x increase."
                if rec == "depth"
                else "2x depth and 2x donors give comparable power gains (or power is near ceiling/floor)."
            )
        )
    )
    return out


def design_power(
    *,
    n_per_arm: int | float | Sequence[int | float] | np.ndarray,
    lfc_log2: float = 0.5,
    phi: float | None = None,
    mean_count: float | None = None,
    gamma_scale: float = 0.0,
    alpha: float = 0.05,
    n_genes: int = 10000,
    pi1: float = 0.10,
    donor_icc: float = 0.0,
    cells_per_donor: int | float | Sequence[int | float] | np.ndarray = 1,
    depth_multiplier: float | Sequence[float] | np.ndarray = 1.0,
    fit: Mapping[str, object] | None = None,
    counts: np.ndarray | None = None,
) -> dict[str, object]:
    """Pilot-calibrated analytical power calculator for two-arm NB experiments.

    Models per-sample log-scale variance ``v_cell = 1 / (mean_count * depth_multiplier) + phi``
    (where ``mean_count`` is the harmonic/baseline mean count per arm), cluster-ICC
    donor variance ``v_donor = (v_cell / m) * (1 + (m - 1) * donor_icc)``,
    compositional contrast SE ``sqrt(2 * v_donor / n_per_arm) / ln(2)``, and
    ``df = 2 * (n_per_arm - 1)``.

    When ``gamma_scale > 0``, the rejection threshold matches ``quickmaffs``'s exact
    Student-Gaussian scale-propagated test (``se_comp * T_df + gamma_scale * Z``),
    and power is evaluated marginally under ``Delta ~ N(0, gamma_scale^2)``
    (preserving exact size ``alpha_eff`` at ``lfc_log2 == 0``).

    BH multiplicity adjustment solves the exact population BH operating equation
    ``t = alpha * [(1 - pi1) * t + pi1 * F1(t)]`` (floored at the finite-genome
    rank-1 Bonferroni cutoff ``alpha / n_genes``, with Bonferroni fallback when
    ``pi1 == 0``).
    """
    pilot = _extract_pilot_calibration(fit, counts)
    if phi is None:
        phi_f = float(pilot["phi_median"]) if (pilot is not None and "phi_median" in pilot) else 0.1
    else:
        phi_f = _validate_nonneg_float(phi, "phi")
    if mean_count is None:
        mu_f = float(pilot["mean_count_median"]) if (pilot is not None and "mean_count_median" in pilot) else 50.0
    else:
        mu_f = _validate_pos_float(mean_count, "mean_count")

    if isinstance(lfc_log2, (bool, np.bool_, str, bytes)) or not math.isfinite(float(lfc_log2)):
        raise ValueError(f"lfc_log2 must be a finite float, got {lfc_log2!r}.")
    lfc_f = float(lfc_log2)
    lfc_abs = abs(lfc_f)
    gamma_f = _validate_nonneg_float(gamma_scale, "gamma_scale")
    alpha_f = _validate_alpha(alpha, "alpha")
    if isinstance(n_genes, (bool, np.bool_)) or not isinstance(n_genes, (int, np.integer)) or int(n_genes) < 1:
        raise ValueError(f"n_genes must be a positive integer, got {n_genes!r}.")
    n_genes_i = int(n_genes)
    if isinstance(pi1, (bool, np.bool_, str, bytes)) or not math.isfinite(float(pi1)) or not (0.0 <= float(pi1) <= 1.0):
        raise ValueError(f"pi1 must be in [0, 1], got {pi1!r}.")
    pi1_f = float(pi1)
    if (
        isinstance(donor_icc, (bool, np.bool_, str, bytes))
        or not math.isfinite(float(donor_icc))
        or not (0.0 <= float(donor_icc) <= 1.0)
    ):
        raise ValueError(f"donor_icc must be in [0, 1], got {donor_icc!r}.")
    icc_f = float(donor_icc)

    n_arr = np.asarray(n_per_arm, dtype=np.float64)
    d_arr = np.asarray(depth_multiplier, dtype=np.float64)
    c_arr = np.asarray(cells_per_donor, dtype=np.float64)
    if n_arr.size == 0 or d_arr.size == 0 or c_arr.size == 0:
        raise ValueError("n_per_arm, depth_multiplier, and cells_per_donor must be non-empty.")
    if not np.all(np.isfinite(n_arr)) or np.any(n_arr < 2.0):
        raise ValueError("All n_per_arm values must be finite and >= 2.")
    if not np.all(np.isfinite(d_arr)) or np.any(d_arr <= 0.0):
        raise ValueError("All depth_multiplier values must be finite and > 0.")
    if not np.all(np.isfinite(c_arr)) or np.any(c_arr < 1.0):
        raise ValueError("All cells_per_donor values must be finite and >= 1.")

    all_scalar = (n_arr.ndim == 0) and (d_arr.ndim == 0) and (c_arr.ndim == 0)
    if all_scalar:
        p_bh, p_unadj, a_bh, se_c, se_t, df_v, floor_act = _eval_design_point(
            float(n_arr), lfc_abs, phi_f, mu_f, gamma_f, alpha_f, n_genes_i, pi1_f,
            icc_f, float(c_arr), float(d_arr),
        )
        diag = _depth_vs_donors_diagnostic(
            float(n_arr), lfc_abs, phi_f, mu_f, gamma_f, alpha_f, n_genes_i, pi1_f,
            icc_f, float(c_arr), float(d_arr),
        )
        return {
            "power": float(p_bh),
            "power_unadjusted": float(p_unadj),
            "alpha_bh": float(a_bh),
            "bh_bonferroni_floor_active": bool(floor_act),
            "se_comp_log2": float(se_c),
            "se_total_log2": float(se_t),
            "df": float(df_v),
            "n_per_arm": float(n_arr),
            "lfc_log2": lfc_f,
            "phi": phi_f,
            "mean_count": mu_f,
            "gamma_scale": gamma_f,
            "alpha": alpha_f,
            "n_genes": n_genes_i,
            "pi1": pi1_f,
            "donor_icc": icc_f,
            "cells_per_donor": float(c_arr),
            "depth_multiplier": float(d_arr),
            "depth_vs_donors": diag,
            "pilot_calibration": pilot,
            "summary_text": (
                f"Power={p_bh:.3f} (BH FDR={alpha_f:g}, alpha_eff={a_bh:.2e}, unadjusted={p_unadj:.3f}) "
                f"at n={float(n_arr):g}/arm, |LFC|={lfc_abs:g}, phi={phi_f:.3f}, mean_count={mu_f:.1f}, "
                f"gamma_scale={gamma_f:g}.\n  {diag['message']}"
            ),
        }

    # Broadcast compatible shapes, or build outer grid if 1D arrays have distinct lengths
    try:
        n_b, d_b, c_b = np.broadcast_arrays(n_arr, d_arr, c_arr)
    except ValueError:
        if n_arr.ndim <= 1 and d_arr.ndim <= 1 and c_arr.ndim <= 1:
            axes = [
                np.atleast_1d(n_arr),
                np.atleast_1d(d_arr),
                np.atleast_1d(c_arr),
            ]
            meshes = np.meshgrid(*axes, indexing="ij")
            squeeze_axes = tuple(i for i, arr in enumerate((n_arr, d_arr, c_arr)) if arr.ndim == 0)
            n_b = np.squeeze(meshes[0], axis=squeeze_axes) if squeeze_axes else meshes[0]
            d_b = np.squeeze(meshes[1], axis=squeeze_axes) if squeeze_axes else meshes[1]
            c_b = np.squeeze(meshes[2], axis=squeeze_axes) if squeeze_axes else meshes[2]
        else:
            raise

    shape = n_b.shape
    size = n_b.size
    n_f = n_b.ravel()
    d_f = d_b.ravel()
    c_f = c_b.ravel()

    power_arr = np.empty(size, dtype=np.float64)
    unadj_arr = np.empty(size, dtype=np.float64)
    alpha_arr = np.empty(size, dtype=np.float64)
    floor_arr = np.empty(size, dtype=bool)
    sec_arr = np.empty(size, dtype=np.float64)
    set_arr = np.empty(size, dtype=np.float64)
    df_arr = np.empty(size, dtype=np.float64)

    for k in range(size):
        p_bh, p_unadj, a_bh, se_c, se_t, df_v, floor_act = _eval_design_point(
            float(n_f[k]), lfc_abs, phi_f, mu_f, gamma_f, alpha_f, n_genes_i, pi1_f,
            icc_f, float(c_f[k]), float(d_f[k]),
        )
        power_arr[k] = p_bh
        unadj_arr[k] = p_unadj
        alpha_arr[k] = a_bh
        floor_arr[k] = floor_act
        sec_arr[k] = se_c
        set_arr[k] = se_t
        df_arr[k] = df_v

    ref_idx = size // 2
    diag = _depth_vs_donors_diagnostic(
        float(n_f[ref_idx]), lfc_abs, phi_f, mu_f, gamma_f, alpha_f, n_genes_i, pi1_f,
        icc_f, float(c_f[ref_idx]), float(d_f[ref_idx]),
    )
    return {
        "power": power_arr.reshape(shape),
        "power_unadjusted": unadj_arr.reshape(shape),
        "alpha_bh": alpha_arr.reshape(shape),
        "bh_bonferroni_floor_active": floor_arr.reshape(shape),
        "se_comp_log2": sec_arr.reshape(shape),
        "se_total_log2": set_arr.reshape(shape),
        "df": df_arr.reshape(shape),
        "n_per_arm": n_b.copy(),
        "lfc_log2": lfc_f,
        "phi": phi_f,
        "mean_count": mu_f,
        "gamma_scale": gamma_f,
        "alpha": alpha_f,
        "n_genes": n_genes_i,
        "pi1": pi1_f,
        "donor_icc": icc_f,
        "cells_per_donor": c_b.copy(),
        "depth_multiplier": d_b.copy(),
        "depth_vs_donors": diag,
        "pilot_calibration": pilot,
        "summary_text": (
            f"Power grid (shape={shape}): min={float(np.min(power_arr)):.3f}, "
            f"max={float(np.max(power_arr)):.3f} at |LFC|={lfc_abs:g}, phi={phi_f:.3f}, "
            f"mean_count={mu_f:.1f}, gamma_scale={gamma_f:g}.\n  {diag['message']}"
        ),
    }


def recommend_sample_size(
    *,
    target_power: float = 0.80,
    lfc_log2: float = 0.5,
    phi: float | None = None,
    mean_count: float | None = None,
    gamma_scale: float = 0.0,
    alpha: float = 0.05,
    n_genes: int = 10000,
    pi1: float = 0.10,
    donor_icc: float = 0.0,
    cells_per_donor: int | float = 1,
    depth_multiplier: float = 1.0,
    fit: Mapping[str, object] | None = None,
    counts: np.ndarray | None = None,
    max_n: int = 10000,
) -> dict[str, object]:
    """Find the minimum integer ``n_per_arm`` achieving ``target_power`` at BH FDR ``alpha``."""
    tp = _validate_alpha(target_power, "target_power")
    if isinstance(max_n, (bool, np.bool_)) or not isinstance(max_n, (int, np.integer)) or int(max_n) < 2:
        raise ValueError(f"max_n must be an integer >= 2, got {max_n!r}.")
    max_n_i = int(max_n)

    base = design_power(
        n_per_arm=2,
        lfc_log2=lfc_log2,
        phi=phi,
        mean_count=mean_count,
        gamma_scale=gamma_scale,
        alpha=alpha,
        n_genes=n_genes,
        pi1=pi1,
        donor_icc=donor_icc,
        cells_per_donor=cells_per_donor,
        depth_multiplier=depth_multiplier,
        fit=fit,
        counts=counts,
    )
    phi_f = float(base["phi"])
    mu_f = float(base["mean_count"])
    lfc_abs = abs(float(base["lfc_log2"]))
    gamma_f = float(base["gamma_scale"])
    alpha_f = float(base["alpha"])
    n_genes_i = int(base["n_genes"])
    pi1_f = float(base["pi1"])
    icc_f = float(base["donor_icc"])
    cells_f = float(base["cells_per_donor"])
    depth_f = float(base["depth_multiplier"])
    pilot = base["pilot_calibration"]

    # Exact asymptotic power ceiling as n_per_arm -> inf (se_comp -> 0, df -> inf)
    if lfc_abs == 0.0:
        _, asym_ceiling, _ = _solve_bh_operating_point(0.0, 0.0, math.inf, gamma_f, alpha_f, n_genes_i, pi1_f)
    elif gamma_f > 0.0:
        _, asym_ceiling, _ = _solve_bh_operating_point(lfc_abs, 0.0, math.inf, gamma_f, alpha_f, n_genes_i, pi1_f)
    else:
        asym_ceiling = 1.0

    def _pwr(n_val: int) -> float:
        return _eval_design_point(
            float(n_val), lfc_abs, phi_f, mu_f, gamma_f, alpha_f, n_genes_i, pi1_f,
            icc_f, cells_f, depth_f,
        )[0]

    if asym_ceiling < tp or _pwr(max_n_i) < tp:
        diag = _depth_vs_donors_diagnostic(
            float(min(max_n_i, 12)), lfc_abs, phi_f, mu_f, gamma_f, alpha_f, n_genes_i, pi1_f,
            icc_f, cells_f, depth_f,
        )
        reason = (
            f"Scale uncertainty (gamma_scale={gamma_f:g}) caps asymptotic power at {asym_ceiling:.3f} < {tp:.2f}."
            if asym_ceiling < tp
            else f"Required n_per_arm exceeds max_n={max_n_i} (power at n={max_n_i} is {_pwr(max_n_i):.3f})."
        )
        return {
            "achievable": False,
            "n_per_arm": None,
            "target_power": tp,
            "achieved_power": float(_pwr(max_n_i)),
            "asymptotic_power_ceiling": float(asym_ceiling),
            "alpha_bh": None,
            "phi": phi_f,
            "mean_count": mu_f,
            "lfc_log2": float(base["lfc_log2"]),
            "gamma_scale": gamma_f,
            "depth_vs_donors": diag,
            "pilot_calibration": pilot,
            "summary_text": f"Target power {tp:.2f} is not achievable. {reason}",
        }

    lo = 2
    if _pwr(lo) >= tp:
        n_opt = lo
    else:
        hi = 4
        while hi < max_n_i and _pwr(hi) < tp:
            lo = hi
            hi = min(max_n_i, hi * 2)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _pwr(mid) >= tp:
                hi = mid
            else:
                lo = mid
        n_opt = hi

    res_opt = design_power(
        n_per_arm=n_opt,
        lfc_log2=float(base["lfc_log2"]),
        phi=phi_f,
        mean_count=mu_f,
        gamma_scale=gamma_f,
        alpha=alpha_f,
        n_genes=n_genes_i,
        pi1=pi1_f,
        donor_icc=icc_f,
        cells_per_donor=cells_f,
        depth_multiplier=depth_f,
    )
    diag = res_opt["depth_vs_donors"]
    return {
        "achievable": True,
        "n_per_arm": int(n_opt),
        "target_power": tp,
        "achieved_power": float(res_opt["power"]),
        "power_unadjusted": float(res_opt["power_unadjusted"]),
        "asymptotic_power_ceiling": float(asym_ceiling),
        "alpha_bh": float(res_opt["alpha_bh"]),
        "se_comp_log2": float(res_opt["se_comp_log2"]),
        "se_total_log2": float(res_opt["se_total_log2"]),
        "df": float(res_opt["df"]),
        "phi": phi_f,
        "mean_count": mu_f,
        "lfc_log2": float(base["lfc_log2"]),
        "gamma_scale": gamma_f,
        "depth_vs_donors": diag,
        "pilot_calibration": pilot,
        "summary_text": (
            f"Recommended sample size: n={n_opt} biological replicates/arm (total N={2 * n_opt}) "
            f"achieves power={float(res_opt['power']):.3f} >= {tp:.2f} at BH FDR={alpha_f:g} "
            f"(|LFC|={lfc_abs:g}, phi={phi_f:.3f}, mean_count={mu_f:.1f}, gamma_scale={gamma_f:g}).\n"
            f"  {diag['message']}"
        ),
    }


# ---------------------------------------------------------------------------
# 3. One-Line Multi-Layer Discovery Engine
# ---------------------------------------------------------------------------


def _resolve_two_arm_split(
    X: np.ndarray,
    c: np.ndarray,
    groups: Sequence[Any] | np.ndarray | None,
    case_mask: np.ndarray | None,
    ctrl_mask: np.ndarray | None,
) -> tuple[np.ndarray | None, tuple[int, int] | None, np.ndarray | None, np.ndarray | None, str]:
    """Resolve clean two-arm dispersion labels and (case_mask, ctrl_mask) aligned to contrast.

    Returns ``(disp_codes, contrast_codes, case_mask, ctrl_mask, status)``.
    """
    N = X.shape[0]
    if case_mask is not None or ctrl_mask is not None:
        if case_mask is None or ctrl_mask is None:
            raise ValueError("case_mask and ctrl_mask must both be supplied together.")
        cm = np.asarray(case_mask, dtype=bool).reshape(-1)
        km = np.asarray(ctrl_mask, dtype=bool).reshape(-1)
        if cm.shape != (N,) or km.shape != (N,):
            raise ValueError(f"case_mask and ctrl_mask must have length N={N}.")
        if np.any(cm & km):
            raise ValueError("case_mask and ctrl_mask must be disjoint.")
        disp_codes = np.full(N, 2, dtype=np.int64)
        disp_codes[km] = 0
        disp_codes[cm] = 1
        return disp_codes, (0, 1), cm, km, "explicit_masks"

    if groups is not None:
        g_codes, _ = _canonical_unit_codes(groups, "groups", N)
        n_uniq = int(np.max(g_codes)) + 1 if g_codes.size else 0
        if n_uniq != 2:
            return None, None, None, None, "non_binary_groups"
        # Verify binary groups are actually aligned with the tested contrast (not an orthogonal batch!)
        _, dual = _column_scaled_dual(X, c)
        g_bin = (g_codes == 1).astype(np.float64)
        d_c = dual - float(np.mean(dual))
        g_c = g_bin - float(np.mean(g_bin))
        denom = float(np.linalg.norm(d_c) * np.linalg.norm(g_c))
        corr = float(np.dot(d_c, g_c) / denom) if denom > 1e-12 else 0.0
        if abs(corr) < 0.5:
            return None, None, None, None, "groups_unaligned_with_contrast"
        if corr >= 0.0:
            km = g_codes == 0
            cm = g_codes == 1
            return g_codes, (0, 1), cm, km, "groups_aligned"
        km = g_codes == 1
        cm = g_codes == 0
        return g_codes, (1, 0), cm, km, "groups_aligned"

    return None, None, None, None, "no_two_arm_split"


def discover(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    gene_names: Sequence[str] | np.ndarray | None = None,
    groups: Sequence[Any] | np.ndarray | None = None,
    clusters: Sequence[Any] | np.ndarray | None = None,
    case_mask: np.ndarray | None = None,
    ctrl_mask: np.ndarray | None = None,
    gene_sets: Mapping[str, Iterable[Any]] | None = None,
    gamma_scale: float = 0.25,
    fdr_method: str = "ihw",
    alpha: float = 0.05,
    audit_top_n: int = 30,
    n_threads: int = 0,
    **run_de_kwargs,
) -> dict[str, object]:
    """One-line multi-layer biological discovery engine tying ``quickmaffs`` together.

    Executes up to five complementary discovery & verification layers:
    1. Mean differential expression (scale-aware Huber NB + CR2/HC2 + IHW/BH).
    2. Mean-decoupled differential dispersion + unified location-scale screen
       (when a contrast-aligned two-arm split with >= 4 samples/arm is present).
    3. Hidden responder subpopulation spectral screen (when >= 10 cases & >= 10
       controls are present).
    4. Correlation-adjusted, scale-safe pathway enrichment (when ``gene_sets``
       is supplied).
    5. Automated red-team discovery audit grading the top hits ``A``-``F``.
    """
    Y = np.asarray(counts, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0:
        raise ValueError("counts must be a non-empty 2D (G, N) array.")
    G, N = Y.shape
    alpha_f = _validate_alpha(alpha, "alpha")
    gamma_f = _validate_nonneg_float(gamma_scale, "gamma_scale")

    if gene_names is not None:
        gnames = [str(g) for g in gene_names]
        if len(gnames) != G:
            raise ValueError(f"gene_names length ({len(gnames)}) must match G={G}.")
    else:
        gnames = [f"gene_{i}" for i in range(G)]

    groups_codes: np.ndarray | None = None
    if groups is not None:
        groups_codes, _ = _canonical_unit_codes(groups, "groups", N)
    cluster_codes: np.ndarray | None = None
    if clusters is not None:
        cluster_codes, _ = _canonical_unit_codes(clusters, "clusters", N)

    disp_codes, contrast_codes, cm_eff, km_eff, split_status = _resolve_two_arm_split(
        X_arr, c_arr, groups, case_mask, ctrl_mask
    )

    layer_status: dict[str, str] = {
        "de": "ran",
        "dispersion": "skipped",
        "location_scale": "skipped",
        "subtypes": "skipped",
        "pathways": "skipped",
        "audit": "ran",
    }

    # Layer 1: Mean differential expression
    de_kw = dict(run_de_kwargs)
    de_kw.setdefault("check_latent_clusters", "auto")
    if fdr_method == "ihw":
        if "ihw_alpha" in de_kw and abs(float(de_kw["ihw_alpha"]) - alpha_f) > 1e-12:
            raise ValueError(
                f"Conflicting alpha={alpha_f:g} and ihw_alpha={de_kw['ihw_alpha']!r}; pass a single alpha."
            )
        de_kw["ihw_alpha"] = alpha_f

    log_offset_kw = de_kw.get("log_offset", None)
    de_res = run_de(
        Y,
        X_arr,
        c_arr,
        groups=groups_codes,
        clusters=cluster_codes,
        gamma_scale=gamma_f,
        fdr_method=fdr_method,
        case_mask=case_mask,
        ctrl_mask=ctrl_mask,
        n_threads=n_threads,
        **de_kw,
    )

    # Layer 2: Differential dispersion + unified location-scale screen
    disp_res: dict[str, object] | None = None
    loc_scale_res: dict[str, object] | None = None
    if disp_codes is not None and contrast_codes is not None and cm_eff is not None and km_eff is not None:
        n_case = int(np.sum(cm_eff))
        n_ctrl = int(np.sum(km_eff))
        if n_case >= 4 and n_ctrl >= 4:
            pair_mask = cm_eff | km_eff
            covers_all = bool(np.all(pair_mask))
            can_reuse_fit = (
                covers_all
                and groups_codes is not None
                and np.array_equal(disp_codes, groups_codes)
                and not bool(de_kw.get("add_pca_be", False))
            )
            try:
                if covers_all:
                    disp_res = test_differential_dispersion(
                        Y,
                        X_arr,
                        disp_codes,
                        contrast_groups=contrast_codes,
                        log_offset=log_offset_kw,
                        size_factors=None if log_offset_kw is not None else de_res["size_factors"],
                        clusters=cluster_codes,
                        fit=de_res["fit"] if can_reuse_fit else None,
                        n_threads=n_threads,
                    )
                else:
                    # Strictly subset to the requested pair so excluded samples cannot contaminate the comparison
                    Y_pair = Y[:, pair_mask]
                    X_pair = X_arr[pair_mask]
                    # Drop any design columns that become identically zero on the pair subset
                    col_nz = np.any(X_pair != 0.0, axis=0)
                    if np.any(col_nz):
                        X_pair = X_pair[:, col_nz]
                    disp_pair = disp_codes[pair_mask]
                    cl_pair = cluster_codes[pair_mask] if cluster_codes is not None else None
                    sf_explicit = de_kw.get("size_factors", None)
                    sf_pair = (
                        np.asarray(sf_explicit, dtype=np.float64).reshape(-1)[pair_mask]
                        if sf_explicit is not None
                        else None
                    )
                    off_pair = None
                    if log_offset_kw is not None:
                        off_a = np.asarray(log_offset_kw, dtype=np.float64)
                        off_pair = off_a[:, pair_mask] if off_a.ndim == 2 else off_a[pair_mask]
                    disp_res = test_differential_dispersion(
                        Y_pair,
                        X_pair,
                        disp_pair,
                        contrast_groups=contrast_codes,
                        log_offset=off_pair,
                        size_factors=None if off_pair is not None else sf_pair,
                        norm_method=str(de_kw.get("norm_method", "unbiased")),
                        clusters=cl_pair,
                        fit=None,
                        n_threads=n_threads,
                    )
                loc_scale_res = test_location_scale(
                    de_res,
                    disp_res,
                    use_scale_p=False,
                    alpha=alpha_f,
                )
                layer_status["dispersion"] = "ran"
                layer_status["location_scale"] = "ran"
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                disp_res = None
                loc_scale_res = None
                layer_status["dispersion"] = f"failed: {exc}"
                layer_status["location_scale"] = f"failed: {exc}"
        else:
            layer_status["dispersion"] = f"skipped_sample_size (n_case={n_case}, n_ctrl={n_ctrl} < 4)"
            layer_status["location_scale"] = layer_status["dispersion"]
    else:
        layer_status["dispersion"] = f"skipped_{split_status}"
        layer_status["location_scale"] = f"skipped_{split_status}"

    # Layer 3: Hidden responder subpopulation screen
    subtypes_res: dict[str, object] | None = None
    if cm_eff is not None and km_eff is not None:
        n_case = int(np.sum(cm_eff))
        n_ctrl = int(np.sum(km_eff))
        if n_case >= 10 and n_ctrl >= 10:
            can_run_sub = True
            if cluster_codes is not None:
                n_cl_case = int(np.unique(cluster_codes[cm_eff]).size)
                n_cl_ctrl = int(np.unique(cluster_codes[km_eff]).size)
                if n_cl_case < 3 or n_cl_ctrl < 3:
                    can_run_sub = False
                    layer_status["subtypes"] = f"skipped_cluster_count (case_clusters={n_cl_case}, ctrl_clusters={n_cl_ctrl} < 3)"
            if can_run_sub:
                try:
                    subtypes_res = discover_responder_subpopulations(
                        Y,
                        X_arr,
                        cm_eff,
                        km_eff,
                        size_factors=de_res["size_factors"],
                        clusters=cluster_codes,
                    )
                    layer_status["subtypes"] = "ran"
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    subtypes_res = None
                    layer_status["subtypes"] = f"failed: {exc}"
        else:
            layer_status["subtypes"] = f"skipped_sample_size (n_case={n_case}, n_ctrl={n_ctrl} < 10)"
    else:
        layer_status["subtypes"] = f"skipped_{split_status}"

    # Layer 4: Correlation-adjusted, scale-safe pathway enrichment
    pathways_res: dict[str, object] | None = None
    if gene_sets is not None:
        from .plugins.pathway import run_pathway_from_de

        pathways_res = run_pathway_from_de(
            de_res,
            Y,
            X_arr,
            c_arr,
            gnames,
            gene_sets,
            clusters=cluster_codes,
            gamma_scale=gamma_f,
            mu_scale_shift=de_kw.get("mu_scale_shift", None),
            lfc_threshold=de_kw.get("lfc_threshold", None),
            ora_alpha=alpha_f,
            size_factors=de_res["size_factors"],
        )
        layer_status["pathways"] = "ran"
    else:
        layer_status["pathways"] = "skipped_no_gene_sets"

    # Layer 5: Automated red-team discovery audit on top hits
    audit_res = audit_discoveries(
        Y,
        X_arr,
        c_arr,
        de_res,
        gene_names=gnames,
        top_n=audit_top_n,
        clusters=clusters,
        groups=groups,
        log_offset=log_offset_kw,
        gamma_scale=gamma_f,
        mu_scale_shift=de_kw.get("mu_scale_shift", None),
        lfc_threshold=float(de_kw.get("lfc_threshold", 0.0)),
        alpha=alpha_f,
        c_huber=float(de_kw.get("c_huber", 1.8)),
        use_sample_weights=bool(de_kw.get("use_sample_weights", True)),
        eb_small_n_threshold=float(de_kw.get("eb_small_n_threshold", 30.0)),
        eb_mode=str(de_kw.get("eb_mode", "upward_safe")),
        allow_underdispersion=bool(de_kw.get("allow_underdispersion", False)),
        n_threads=n_threads,
    )

    # Layer 6: Plain-English multi-layer discovery brief
    testable = np.asarray(de_res["fit"]["testable"], dtype=bool)
    q_comp = np.asarray(de_res["q_comp"], dtype=np.float64)
    q_scale = np.asarray(de_res["q_scale"], dtype=np.float64)
    n_testable = int(np.sum(testable))
    n_de_comp = int(np.sum(testable & np.isfinite(q_comp) & (q_comp <= alpha_f)))
    n_de_scale = int(np.sum(testable & np.isfinite(q_scale) & (q_scale <= alpha_f)))

    brief: list[str] = [
        f"=== QuickMAFFS Multi-Layer Discovery Brief (G={G} genes, {n_testable} testable, N={N} samples) ===",
        f"1. Mean DE ({fdr_method.upper()} FDR <= {alpha_f:g}): "
        f"{n_de_comp} compositional hits; {n_de_scale} scale-robust hits (gamma_scale={gamma_f:g}).",
    ]
    if disp_res is not None and loc_scale_res is not None:
        q_disp = np.asarray(disp_res["q_disp"], dtype=np.float64)
        t_disp = np.asarray(disp_res["testable"], dtype=bool)
        n_disp = int(np.sum(t_disp & np.isfinite(q_disp) & (q_disp <= alpha_f)))
        ls_counts = loc_scale_res.get("counts", {})
        n_pure_var = int(ls_counts.get("pure_variance", 0)) if isinstance(ls_counts, Mapping) else 0
        n_joint_only = int(ls_counts.get("joint_only", 0)) if isinstance(ls_counts, Mapping) else 0
        brief.append(
            f"2. Dispersion & Location-Scale: {n_disp} differential-variance genes "
            f"({n_pure_var} pure-variance hits invisible to mean DE, {n_joint_only} joint-only hits)."
        )
    else:
        brief.append(f"2. Dispersion & Location-Scale: {layer_status['dispersion']}.")

    if subtypes_res is not None:
        p_sub = float(subtypes_res["p_subtype"])
        p_full = float(subtypes_res.get("p_full", p_sub))
        n_resp = int(np.sum(np.asarray(subtypes_res["responder_mask"], dtype=bool)))
        flagged = bool(subtypes_res.get("outlier_flagged", False))
        if p_sub <= alpha_f:
            brief.append(
                f"3. Responder Subtypes: DETECTED (p_subtype={p_sub:.4g}, {n_resp}/{int(np.sum(cm_eff))} candidate responders)."
            )
        elif flagged:
            brief.append(
                f"3. Responder Subtypes: outlier-driven excess covariance flagged "
                f"(p_full={p_full:.4g}, leave-one-out p_subtype={p_sub:.4g}; single-sample outlier caution)."
            )
        else:
            brief.append(
                f"3. Responder Subtypes: none detected (p_subtype={p_sub:.4g}, 0 subtype discoveries)."
            )
    else:
        brief.append(f"3. Responder Subtypes: {layer_status['subtypes']}.")

    if pathways_res is not None:
        n_tested_pw = int(pathways_res.get("n_sets_tested", 0))
        sc_pw = pathways_res.get("self_contained")
        comp_pw = pathways_res.get("competitive")
        ora_pw = pathways_res.get("ora")
        n_sc_sig = int(np.sum(np.asarray(sc_pw["q_scale"], dtype=np.float64) <= alpha_f)) if isinstance(sc_pw, Mapping) else 0
        n_comp_sig = int(np.sum(np.asarray(comp_pw["q_value"], dtype=np.float64) <= alpha_f)) if isinstance(comp_pw, Mapping) else 0
        n_ora_sig = int(np.sum(np.asarray(ora_pw["q_value"], dtype=np.float64) <= alpha_f)) if isinstance(ora_pw, Mapping) else 0
        brief.append(
            f"4. Pathways ({n_tested_pw} sets tested, correlation-adjusted, alpha={alpha_f:g}): "
            f"{n_sc_sig} self-contained (scale-safe), {n_comp_sig} competitive, {n_ora_sig} ORA."
        )
    else:
        brief.append(f"4. Pathways: {layer_status['pathways']}.")

    gc = audit_res["grade_counts"]
    brief.append(
        f"5. Red-Team Audit (top {audit_res['n_audited']} of {audit_res['n_significant']} hits): "
        f"{gc['A']} A, {gc['B']} B, {gc['C']} C, {gc['D']} D, {gc['F']} F"
        + ("; WARNING: unmodeled latent clusters detected!" if audit_res["latent_clusters_warning"] else "; latent clusters clean.")
    )

    return {
        "de": de_res,
        "dispersion": disp_res,
        "location_scale": loc_scale_res,
        "subtypes": subtypes_res,
        "pathways": pathways_res,
        "audit": audit_res,
        "layer_status": layer_status,
        "gene_names": gnames,
        "summary_text": "\n".join(brief),
    }
