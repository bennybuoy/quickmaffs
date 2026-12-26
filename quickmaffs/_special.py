"""Consolidated Zero-SciPy Special Functions with Native C++17 OpenMP Dispatch.

Provides machine-precision (`< 1e-12` relative error vs SciPy across normal and
extreme tails, `df = 0.5 .. 1e10`, `p` down to `1e-300`) implementations of:
  - ``f_sf``: F-distribution survival function ``P(F_{df1, df2} >= x)``
    (dispatches to compiled OpenMP ``quickmaffs_f_sf_f64`` when available)
  - ``betainc_reg``: Regularized incomplete beta ``I_x(a, b)``
  - ``t_sf_two_sided``: Two-sided Student-t p-value ``2 * P(T_df >= |t|)``
  - ``chi2_sf``: Chi-square survival function ``P(chi2_df >= x)``
  - ``norm_sf``: Standard normal survival function ``1 - Phi(z)``
    (dispatches to compiled OpenMP ``quickmaffs_norm_sf_f64`` when available)
  - ``norm_log_cdf``: Exact ``log Phi(z)`` with deep left-tail Mills continued fraction
  - ``digamma``: Pure-NumPy vectorized digamma ``psi(z)``
  - ``trigamma``: Pure-NumPy vectorized trigamma ``psi_1(z)``

Zero SciPy imports anywhere in this module.
"""
from __future__ import annotations

import math

import numpy as np

from .native_backend import f_sf_native, has_core_symbol, norm_sf_native

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_SQRT_PI: float = math.sqrt(math.pi)
_HALF_LOG_PI: float = 0.5 * math.log(math.pi)


# ---------------------------------------------------------------------------
# Scalar Pure-Math Core (DiDonato-Morris TOMS 708 + Temme Uniform Asymptotic)
# ---------------------------------------------------------------------------


def _stirling_corr(u: float) -> float:
    """Binet/Stirling remainder log Gamma(u) - ((u - 0.5) log u - u + 0.5 log(2 pi)) for u >= 10."""
    inv = 1.0 / u
    inv2 = inv * inv
    return inv * (
        1.0 / 12.0
        + inv2
        * (
            -1.0 / 360.0
            + inv2
            * (
                1.0 / 1260.0
                + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0 - inv2 * (691.0 / 360360.0)))
            )
        )
    )


def _log1p_minus_x(t: float) -> float:
    """Cancellation-free log(1 + t) - t."""
    if abs(t) < 0.15:
        total = 0.0
        pow_t = -t * t
        for k in range(2, 28):
            term = pow_t / k
            total += term
            if abs(term) <= abs(total) * 1e-16:
                break
            pow_t *= -t
        return total
    return math.log1p(t) - t


def _log_beta_inv(a: float, b: float) -> float:
    """Cancellation-free log(1 / B(a, b)) = lgamma(a + b) - lgamma(a) - lgamma(b)."""
    if a < 10.0 and b < 10.0:
        return math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    if a >= 10.0 and b >= 10.0:
        ab = a + b
        p = a / ab
        q = b / ab
        pref = 0.5 * math.log((a * b) / (2.0 * math.pi * ab))
        corr = _stirling_corr(ab) - _stirling_corr(a) - _stirling_corr(b)
        return pref + corr - a * math.log(p) - b * math.log(q)
    if a >= 10.0:
        r = b / a
        lg_diff = (
            (b - 0.5) * math.log1p(r)
            + a * _log1p_minus_x(r)
            + _stirling_corr(a + b)
            - _stirling_corr(a)
        )
        return lg_diff - math.lgamma(b) + b * math.log(a)
    r = a / b
    lg_diff = (
        (a - 0.5) * math.log1p(r)
        + b * _log1p_minus_x(r)
        + _stirling_corr(a + b)
        - _stirling_corr(b)
    )
    return lg_diff - math.lgamma(a) + a * math.log(b)


def _log_beta_term(a: float, b: float, z: float, w: float) -> float:
    """Cancellation-free log(z^a * w^b / B(a, b)) for z > 0, w = 1 - z > 0."""
    log_z = math.log(z) if z < 0.5 else math.log1p(-w)
    log_w = math.log(w) if w < 0.5 else math.log1p(-z)

    if a < 10.0 and b < 10.0:
        return math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * log_z + b * log_w

    if a >= 10.0 and b >= 10.0:
        ab = a + b
        p = a / ab
        q = b / ab
        delta = (z - p) if z < 0.5 else (q - w)
        tp = delta / p
        tq = -delta / q
        term_a = a * _log1p_minus_x(tp) if abs(tp) < 0.15 else a * (log_z - math.log(p) - tp)
        term_b = b * _log1p_minus_x(tq) if abs(tq) < 0.15 else b * (log_w - math.log(q) - tq)
        pref = 0.5 * math.log((a * b) / (2.0 * math.pi * ab))
        corr = _stirling_corr(ab) - _stirling_corr(a) - _stirling_corr(b)
        return pref + corr + term_a + term_b

    if a >= 10.0:
        r = b / a
        lg_diff = (
            (b - 0.5) * math.log1p(r)
            + a * _log1p_minus_x(r)
            + _stirling_corr(a + b)
            - _stirling_corr(a)
        )
        aw = a * w
        log_aw = math.log(aw) if (aw > 0.0 and math.isfinite(aw)) else (math.log(a) + log_w)
        return lg_diff - math.lgamma(b) + a * log_z + b * log_aw

    r = a / b
    lg_diff = (
        (a - 0.5) * math.log1p(r)
        + b * _log1p_minus_x(r)
        + _stirling_corr(a + b)
        - _stirling_corr(b)
    )
    bz = b * z
    log_bz = math.log(bz) if (bz > 0.0 and math.isfinite(bz)) else (math.log(b) + log_z)
    return lg_diff - math.lgamma(a) + b * log_w + a * log_bz


def _beta_basym_scalar(a: float, b: float, z: float, w: float, lam: float) -> float:
    """DiDonato & Morris (1992, TOMS 708) BASYM uniform asymptotic expansion for I_z(a, b)."""
    ab = a + b
    p = a / ab
    q = b / ab
    r0_kl = -lam / a
    r1_kl = lam / b
    log_z = math.log(z) if z < 0.5 else math.log1p(-w)
    log_w = math.log(w) if w < 0.5 else math.log1p(-z)
    t_a = a * _log1p_minus_x(r0_kl) if abs(r0_kl) < 0.15 else a * (log_z - math.log(p) - r0_kl)
    t_b = b * _log1p_minus_x(r1_kl) if abs(r1_kl) < 0.15 else b * (log_w - math.log(q) - r1_kl)
    f = max(-(t_a + t_b), 0.0)
    if f > 750.0:
        return 0.0

    if a <= b:
        h = a / b
        r0 = 1.0 / (1.0 + h)
        r1 = (b - a) / b
        w0 = math.sqrt(2.0 / (a * (1.0 + h)))
    else:
        h = b / a
        r0 = 1.0 / (1.0 + h)
        r1 = (b - a) / a
        w0 = math.sqrt(2.0 / (b * (1.0 + h)))

    z0 = math.sqrt(f)
    bcorr = _stirling_corr(a) + _stirling_corr(b) - _stirling_corr(ab)

    if z0 < 26.0:
        j0 = 0.5 * _SQRT_PI * math.erfc(z0) * math.exp(f)
    else:
        inv2 = 0.5 / f
        j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))))
    j1 = 0.5

    num = 21
    a_c = [0.0] * (num + 1)
    b_c = [0.0] * (num + 1)
    c_c = [0.0] * (num + 1)
    d_c = [0.0] * (num + 1)

    a_c[0] = (2.0 / 3.0) * r1
    c_c[0] = -0.5 * a_c[0]
    d_c[0] = -c_c[0]

    total = j0 + d_c[0] * w0 * j1
    s = 1.0
    h2 = h * h
    hn = 1.0
    w_pow = w0
    z_pow = z0

    for n in range(2, num, 2):
        hn *= h2
        a_c[n - 1] = 2.0 * r0 * (1.0 + h * hn) / (n + 2.0)
        s += hn
        a_c[n] = 2.0 * r1 * s / (n + 3.0)

        for i in range(n, n + 2):
            r = -0.5 * (i + 1.0)
            b_c[0] = r * a_c[0]
            for m in range(2, i + 1):
                bsum = 0.0
                for j in range(1, m):
                    mmj = m - j
                    bsum += (j * r - mmj) * a_c[j - 1] * b_c[mmj - 1]
                b_c[m - 1] = r * a_c[m - 1] + bsum / m
            c_c[i - 1] = b_c[i - 1] / (i + 1.0)
            dsum = 0.0
            for j in range(1, i):
                dsum += d_c[i - j - 1] * c_c[j - 1]
            d_c[i - 1] = -(dsum + c_c[i - 1])

        j0 = 0.5 * (n - 1) * j0 + 0.5 * z_pow
        z_pow *= z0
        j1 = 0.5 * n * j1 + 0.5 * z_pow
        z_pow *= z0

        w_pow *= w0
        t0 = d_c[n - 1] * w_pow * j0
        w_pow *= w0
        t1 = d_c[n] * w_pow * j1
        total += t0 + t1
        if abs(t0) + abs(t1) <= 1e-16 * abs(total):
            break

    if total <= 0.0:
        return 0.0
    log_val = -f - bcorr + math.log(total) - _HALF_LOG_PI
    if log_val <= -745.0:
        return 0.0
    return min(1.0, max(0.0, math.exp(log_val)))


def _bfrac_scalar(a: float, b: float, x: float, y: float, lam: float) -> float:
    """DiDonato & Morris (1992, TOMS 708) BFRAC continued fraction for I_x(a, b) / (x^a y^b / B(a, b))."""
    c = 1.0 + lam
    c0 = b / a
    c1 = 1.0 + 1.0 / a
    yp1 = y + 1.0

    n = 0.0
    p = 1.0
    s = a + 1.0
    an = 0.0
    bn = 1.0
    anp1 = 1.0
    bnp1 = c / c1
    r = c1 / c

    for _ in range(2000):
        n += 1.0
        t = n / a
        w = n * (b - n) * x
        e1 = a / s
        alpha = (p * (p + c0) * e1 * e1) * (w * x)
        e2 = (1.0 + t) / (c1 + t + t)
        beta = n + w / s + e2 * (c + n * yp1)
        p = 1.0 + t
        s += 2.0

        an_next = beta * anp1 + alpha * an
        bn_next = beta * bnp1 + alpha * bn
        an, anp1 = anp1, an_next
        bn, bnp1 = bnp1, bn_next

        if abs(bnp1) > 1e100 or (bnp1 != 0.0 and abs(bnp1) < 1e-100):
            scale = 1.0 / bnp1
            an *= scale
            bn *= scale
            anp1 *= scale
            bnp1 = 1.0

        if bnp1 == 0.0:
            break
        r0 = r
        r = anp1 / bnp1
        if abs(r - r0) <= 1e-15 * abs(r):
            break
    return r


def _betainc_zw(a: float, b: float, z: float, w: float, lam_in: float | None = None) -> float:
    """Regularized incomplete beta I_z(a, b) using exact complement w = 1 - z."""
    if z <= 0.0:
        return 0.0
    if w <= 0.0:
        return 1.0
    lam = lam_in if (lam_in is not None and math.isfinite(lam_in)) else (a * w - b * z)
    use_basym = False
    if a >= 100.0 and b >= 100.0:
        if lam >= 0.0:
            use_basym = (lam <= 0.5 * a) and (lam <= 0.5 * b)
        else:
            use_basym = (-lam <= 0.5 * b) and (-lam <= 0.5 * a)
    if use_basym:
        if lam >= 0.0:
            return _beta_basym_scalar(a, b, z, w, lam)
        return 1.0 - _beta_basym_scalar(b, a, w, z, -lam)
    log_bt = _log_beta_term(a, b, z, w)
    if lam >= 0.0:
        r = _bfrac_scalar(a, b, z, w, lam)
        if not (r > 0.0):
            return 0.0
        log_res = log_bt + math.log(r)
        return min(1.0, max(0.0, math.exp(log_res))) if log_res > -745.0 else 0.0
    r = _bfrac_scalar(b, a, w, z, -lam)
    if not (r > 0.0):
        return 1.0
    log_comp = log_bt + math.log(r)
    return min(1.0, max(0.0, 1.0 - math.exp(log_comp))) if log_comp > -745.0 else 1.0


def _gammainc_p_q_scalar(a: float, x: float) -> tuple[float, float]:
    """Regularized lower/upper incomplete gamma (P(a, x), Q(a, x)) across a = 0.25 .. 1e10."""
    if math.isnan(a) or math.isnan(x) or a <= 0.0:
        return math.nan, math.nan
    if x <= 0.0:
        return 0.0, 1.0
    if math.isinf(x):
        return 1.0, 0.0

    mu = (x - a) / a
    if a >= 10.0 and 0.5 * a <= x <= 1.5 * a:
        f_kl = max(-a * _log1p_minus_x(mu), 0.0)
        log_pref = -f_kl + 0.5 * math.log(a / (2.0 * math.pi)) - _stirling_corr(a)
    else:
        log_pref = -x + a * math.log(x) - math.lgamma(a)

    if a >= 100.0 and abs(mu) <= 0.5:
        f = max(-a * _log1p_minus_x(mu), 0.0)
        if f > 750.0:
            return (0.0, 1.0) if mu < 0.0 else (1.0, 0.0)
        sgn = 1.0 if mu <= 0.0 else -1.0
        w0 = math.sqrt(2.0 / a)
        z0 = math.sqrt(f)
        bcorr = _stirling_corr(a)
        if z0 < 26.0:
            j0 = 0.5 * _SQRT_PI * math.erfc(z0) * math.exp(f)
        else:
            inv2 = 0.5 / f
            j0 = (0.5 / z0) * (1.0 - inv2 * (1.0 - 3.0 * inv2 * (1.0 - 5.0 * inv2 * (1.0 - 7.0 * inv2))))
        j1 = 0.5
        num = 21
        a_c = [0.0] * (num + 1)
        b_c = [0.0] * (num + 1)
        c_c = [0.0] * (num + 1)
        d_c = [0.0] * (num + 1)
        a_c[0] = (2.0 / 3.0) * sgn
        c_c[0] = -0.5 * a_c[0]
        d_c[0] = -c_c[0]
        total = j0 + d_c[0] * w0 * j1
        w_pow = w0
        z_pow = z0
        for n in range(2, num, 2):
            a_c[n - 1] = 2.0 / (n + 2.0)
            a_c[n] = 2.0 * sgn / (n + 3.0)
            for i in range(n, n + 2):
                r = -0.5 * (i + 1.0)
                b_c[0] = r * a_c[0]
                for m in range(2, i + 1):
                    bsum = 0.0
                    for j in range(1, m):
                        mmj = m - j
                        bsum += (j * r - mmj) * a_c[j - 1] * b_c[mmj - 1]
                    b_c[m - 1] = r * a_c[m - 1] + bsum / m
                c_c[i - 1] = b_c[i - 1] / (i + 1.0)
                dsum = 0.0
                for j in range(1, i):
                    dsum += d_c[i - j - 1] * c_c[j - 1]
                d_c[i - 1] = -(dsum + c_c[i - 1])
            j0 = 0.5 * (n - 1) * j0 + 0.5 * z_pow
            z_pow *= z0
            j1 = 0.5 * n * j1 + 0.5 * z_pow
            z_pow *= z0
            w_pow *= w0
            t0 = d_c[n - 1] * w_pow * j0
            w_pow *= w0
            t1 = d_c[n] * w_pow * j1
            total += t0 + t1
            if abs(t0) + abs(t1) <= 1e-16 * abs(total):
                break
        if total <= 0.0:
            val = 0.0
        else:
            log_val = -f - bcorr + math.log(total) - _HALF_LOG_PI
            val = min(1.0, max(0.0, math.exp(log_val))) if log_val > -745.0 else 0.0
        return (val, 1.0 - val) if mu <= 0.0 else (1.0 - val, val)

    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        log_p = log_pref + math.log(total)
        p_val = min(1.0, max(0.0, math.exp(log_p))) if log_p > -745.0 else 0.0
        return p_val, 1.0 - p_val

    fpmin = 1e-300
    b_cf = x + 1.0 - a
    c_cf = 1.0 / fpmin
    d_cf = 1.0 / b_cf if abs(b_cf) >= fpmin else 1.0 / fpmin
    h_cf = d_cf
    for i in range(1, 1001):
        an = -i * (i - a)
        b_cf += 2.0
        d_cf = an * d_cf + b_cf
        if abs(d_cf) < fpmin:
            d_cf = fpmin
        c_cf = b_cf + an / c_cf
        if abs(c_cf) < fpmin:
            c_cf = fpmin
        d_cf = 1.0 / d_cf
        delta = d_cf * c_cf
        h_cf *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    log_q = log_pref + math.log(max(h_cf, fpmin))
    q_val = min(1.0, max(0.0, math.exp(log_q))) if log_q > -745.0 else 0.0
    return 1.0 - q_val, q_val


def _f_sf_scalar(x: float, d1: float, d2: float) -> float:
    """Exact scalar F(d1, d2) survival function P(F >= x) in pure stdlib math."""
    if math.isnan(x) or math.isnan(d1) or math.isnan(d2) or d1 <= 0.0 or d2 <= 0.0:
        return math.nan
    if x <= 0.0:
        return 1.0
    if math.isinf(x):
        return 0.0
    if math.isinf(d2):
        if math.isinf(d1):
            return 0.0 if x > 1.0 else (1.0 if x < 1.0 else 0.5)
        return _gammainc_p_q_scalar(0.5 * d1, 0.5 * d1 * x)[1]
    if math.isinf(d1):
        return _gammainc_p_q_scalar(0.5 * d2, 0.5 * d2 / x)[0]

    a = 0.5 * d2
    b = 0.5 * d1
    log_r = math.log(d1) - math.log(d2) + math.log(x)

    if log_r > 690.0:
        log_p = _log_beta_inv(a, b) - a * log_r - math.log(a)
        if log_p >= 0.0:
            return 1.0
        return min(1.0, max(0.0, math.exp(log_p))) if log_p > -745.0 else 0.0
    if log_r < -690.0:
        log_q = _log_beta_inv(b, a) + b * log_r - math.log(b)
        return min(1.0, max(0.0, 1.0 - math.exp(log_q))) if log_q > -54.0 else 1.0

    if x < 1e150 and d1 < 1e150 and d2 < 1e150:
        num_w = d1 * x
        denom = d2 + num_w
        z = d2 / denom
        w = num_w / denom
    elif log_r >= 0.0:
        inv_r = math.exp(-log_r)
        z = inv_r / (1.0 + inv_r)
        w = 1.0 / (1.0 + inv_r)
    else:
        r = math.exp(log_r)
        w = r / (1.0 + r)
        z = 1.0 / (1.0 + r)
    lam_exact = (z * b * (x - 1.0)) if (0.5 <= x <= 2.0) else (a * w - b * z)
    return _betainc_zw(a, b, z, w, lam_exact)


def _norm_log_cdf_scalar(z: float) -> float:
    """Exact log(Phi(z)) accurate to < 1e-14 everywhere including deep left tail z << -30."""
    if math.isnan(z):
        return math.nan
    if z == float("inf"):
        return 0.0
    if z == float("-inf"):
        return float("-inf")
    if z >= 0.0:
        sf = 0.5 * math.erfc(z * _INV_SQRT_2)
        return math.log1p(-sf)
    if z >= -25.0:
        return math.log(0.5 * math.erfc(-z * _INV_SQRT_2))
    # Deep left tail: Laplace continued fraction for Mills ratio
    # M(u) = int_u^inf exp(-(t^2 - u^2)/2) dt = 1 / (u + 1/(u + 2/(u + 3/(u + ...))))
    u = -z
    # Evaluate bottom-up for exact machine precision (24 levels suffices for u >= 25)
    cf = u + 25.0 / u
    for k in range(24, 0, -1):
        cf = u + k / cf
    mills = 1.0 / cf
    return -0.5 * u * u - _HALF_LOG_2PI + math.log(mills)


# ---------------------------------------------------------------------------
# Public Vectorized / Native-Dispatched Special Functions
# ---------------------------------------------------------------------------


def f_sf(
    x: np.ndarray | float,
    df1: np.ndarray | float,
    df2: np.ndarray | float,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray | float:
    """Exact F-distribution survival function ``P(F_{df1, df2} >= x)`` (zero SciPy).

    Dispatches array evaluations to the compiled OpenMP C++17 kernel
    ``quickmaffs_f_sf_f64`` when available, falling back seamlessly to the
    bit-consistent pure-Python TOMS 708 implementation.
    """
    is_scalar = np.ndim(x) == 0 and np.ndim(df1) == 0 and np.ndim(df2) == 0
    if is_scalar:
        return _f_sf_scalar(float(x), float(df1), float(df2))

    x_arr = np.asarray(x, dtype=np.float64)
    d1_arr = np.asarray(df1, dtype=np.float64)
    d2_arr = np.asarray(df2, dtype=np.float64)
    shape = np.broadcast_shapes(x_arr.shape, d1_arr.shape, d2_arr.shape)
    if int(np.prod(shape)) == 0:
        return np.empty(shape, dtype=np.float64)

    if use_native and has_core_symbol("quickmaffs_f_sf_f64"):
        return f_sf_native(x_arr, d1_arr, d2_arr, n_threads=n_threads)

    xf = np.broadcast_to(x_arr, shape).ravel()
    d1f = np.broadcast_to(d1_arr, shape).ravel()
    d2f = np.broadcast_to(d2_arr, shape).ravel()
    out = np.empty(xf.size, dtype=np.float64)
    for i in range(xf.size):
        out[i] = _f_sf_scalar(float(xf[i]), float(d1f[i]), float(d2f[i]))
    return out.reshape(shape)


def betainc_reg(
    a: np.ndarray | float,
    b: np.ndarray | float,
    x: np.ndarray | float,
    *, n_threads: int = 0, use_native: bool = True,
) -> np.ndarray | float:
    """Regularized incomplete beta function ``I_x(a, b)`` (zero SciPy)."""
    def _one(av: float, bv: float, xv: float) -> float:
        if (
            math.isnan(av)
            or math.isnan(bv)
            or math.isnan(xv)
            or av <= 0.0
            or bv <= 0.0
            or xv < 0.0
            or xv > 1.0
            or (math.isinf(av) and math.isinf(bv))
        ):
            return math.nan
        if xv == 0.0:
            return 0.0
        if xv == 1.0:
            return 1.0
        if math.isinf(av):
            return 0.0
        if math.isinf(bv):
            return 1.0
        return _betainc_zw(av, bv, xv, 1.0 - xv)

    is_scalar = np.ndim(a) == 0 and np.ndim(b) == 0 and np.ndim(x) == 0
    if is_scalar:
        return _one(float(a), float(b), float(x))

    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    if use_native and has_core_symbol("quickmaffs_betainc_f64"):
        from .native_backend import betainc_native
        return betainc_native(a_arr, b_arr, x_arr, n_threads)
    shape = np.broadcast_shapes(a_arr.shape, b_arr.shape, x_arr.shape)
    af = np.broadcast_to(a_arr, shape).ravel()
    bf = np.broadcast_to(b_arr, shape).ravel()
    xf = np.broadcast_to(x_arr, shape).ravel()
    out = np.empty(xf.size, dtype=np.float64)
    for i in range(xf.size):
        out[i] = _one(float(af[i]), float(bf[i]), float(xf[i]))
    return out.reshape(shape)


def t_sf_two_sided(
    t_stat: np.ndarray | float,
    df: np.ndarray | float,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray | float:
    """Exact two-sided Student-t p-value ``2 * P(T_df >= |t|) = F_sf(t^2, 1, df)`` (zero SciPy).

    Overflow-safe even when ``|t| > 1e154`` (so ``t^2`` would overflow float64 while
    ``2 * P(T_df >= |t|)`` remains positive for small ``df``).
    """
    is_scalar = np.ndim(t_stat) == 0 and np.ndim(df) == 0
    if is_scalar:
        tv = float(t_stat)
        dv = float(df)
        if math.isnan(tv) or math.isnan(dv) or dv <= 0.0:
            return math.nan
        at = abs(tv)
        if at == 0.0:
            return 1.0
        if math.isinf(at):
            return 0.0
        if math.isinf(dv):
            return math.erfc(at * _INV_SQRT_2)
        if at > 1e150:
            # Overflow-safe comparison of df vs t^2 in log space
            log_ratio = math.log(dv) - 2.0 * math.log(at)
            if log_ratio > 40.0:
                # df >> t^2 and |t| > 1e150 -> normal limit 2 * Phi(-|t|) == 0.0
                return 0.0
            if log_ratio < -40.0:
                # Log-space tail: I_z(df/2, 1/2) ~ z^(df/2) / ((df/2) * B(df/2, 1/2)), z ~ df / t^2
                a = 0.5 * dv
                log_p = _log_beta_inv(a, 0.5) + a * log_ratio - math.log(a)
                if log_p >= 0.0:
                    return 1.0
                return min(1.0, max(0.0, math.exp(log_p))) if log_p > -745.0 else 0.0
            # Moderate ratio df / t^2: exact regularized beta without t^2 overflow
            if log_ratio >= 0.0:
                e_neg = math.exp(-log_ratio)
                z = 1.0 / (1.0 + e_neg)
                w = e_neg / (1.0 + e_neg)
            else:
                e_pos = math.exp(log_ratio)
                z = e_pos / (1.0 + e_pos)
                w = 1.0 / (1.0 + e_pos)
            return _betainc_zw(0.5 * dv, 0.5, z, w)
        return _f_sf_scalar(at * at, 1.0, dv)

    t_arr = np.asarray(t_stat, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    shape = np.broadcast_shapes(t_arr.shape, df_arr.shape)
    tb = np.broadcast_to(t_arr, shape)
    dfb = np.broadcast_to(df_arr, shape)
    at = np.abs(tb)
    huge = np.isfinite(at) & (at > 1e150) & np.isfinite(dfb) & (dfb > 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        t2 = np.where(huge, 0.0, at * at)
    out = np.asarray(f_sf(t2, 1.0, dfb, n_threads=n_threads, use_native=use_native), dtype=np.float64)
    if np.any(huge):
        out = out.copy()
        hi_idx = np.argwhere(huge)
        for idx in hi_idx:
            key = tuple(idx)
            out[key] = float(t_sf_two_sided(float(tb[key]), float(dfb[key])))
    return out


def chi2_sf(
    x: np.ndarray | float,
    df: np.ndarray | float,
) -> np.ndarray | float:
    """Exact chi-square survival function ``P(chi2_df >= x) = Q(df / 2, x / 2)`` (zero SciPy)."""
    def _one(xv: float, dv: float) -> float:
        if math.isnan(xv) or math.isnan(dv) or dv <= 0.0:
            return math.nan
        if xv <= 0.0:
            return 1.0
        if math.isinf(xv):
            return 0.0
        if math.isinf(dv):
            return 1.0
        return _gammainc_p_q_scalar(0.5 * dv, 0.5 * xv)[1]

    is_scalar = np.ndim(x) == 0 and np.ndim(df) == 0
    if is_scalar:
        return _one(float(x), float(df))

    x_arr = np.asarray(x, dtype=np.float64)
    d_arr = np.asarray(df, dtype=np.float64)
    shape = np.broadcast_shapes(x_arr.shape, d_arr.shape)
    xf = np.broadcast_to(x_arr, shape).ravel()
    df_f = np.broadcast_to(d_arr, shape).ravel()
    out = np.empty(xf.size, dtype=np.float64)
    for i in range(xf.size):
        out[i] = _one(float(xf[i]), float(df_f[i]))
    return out.reshape(shape)


def norm_sf(
    z: np.ndarray | float,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray | float:
    """Standard normal survival function ``1 - Phi(z) = 0.5 * erfc(z / sqrt(2))`` (zero SciPy)."""
    if np.ndim(z) == 0:
        zv = float(z)
        if math.isnan(zv):
            return math.nan
        return 0.5 * math.erfc(zv * _INV_SQRT_2)

    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.size == 0:
        return np.empty(z_arr.shape, dtype=np.float64)
    if use_native and has_core_symbol("quickmaffs_norm_sf_f64"):
        return norm_sf_native(z_arr, n_threads=n_threads)
    zf = z_arr.ravel()
    out = np.empty(zf.size, dtype=np.float64)
    for i in range(zf.size):
        zv = float(zf[i])
        out[i] = math.nan if math.isnan(zv) else 0.5 * math.erfc(zv * _INV_SQRT_2)
    return out.reshape(z_arr.shape)


def norm_log_cdf(z: np.ndarray | float) -> np.ndarray | float:
    """Exact ``log Phi(z)`` accurate to `< 1e-14` everywhere including deep left tail (zero SciPy)."""
    if np.ndim(z) == 0:
        return _norm_log_cdf_scalar(float(z))
    z_arr = np.asarray(z, dtype=np.float64)
    zf = z_arr.ravel()
    out = np.empty(zf.size, dtype=np.float64)
    for i in range(zf.size):
        out[i] = _norm_log_cdf_scalar(float(zf[i]))
    return out.reshape(z_arr.shape)


_DIGAMMA_X0_HI = 1.4616321449683622
_DIGAMMA_X0_LO = 9.549995429965697e-17
_DIGAMMA_ROOT_COEFFS = (
    0.9676722454476212,
    -0.4427631689835921,
    0.258499760955651,
    -0.16394270544240652,
    0.10782405069126237,
    -0.07219956125645471,
    0.04880428816414311,
    -0.03316112647484736,
    0.022597648232218104,
    -0.01542476590494896,
    0.010538791616612175,
    -0.007204534386356869,
    0.004926781395729853,
    -0.003369801655439328,
    0.002305126326734928,
    -0.0015769367714301972,
    0.0010788252019162967,
    -0.0007380709389960052,
    0.000504953265834602,
    -0.0003454680251063077,
    0.00023635601564027053,
)


def digamma(z: np.ndarray | float) -> np.ndarray | float:
    """Pure-NumPy vectorized digamma function ``psi(z)`` for ``z > 0`` (`< 1e-14` rel error)."""
    is_scalar = np.ndim(z) == 0
    x = np.asarray(z, dtype=np.float64).copy()
    if x.ndim == 0:
        x = x.reshape(1)
    bad = (~np.isfinite(x)) | (x <= 0.0)
    near_root = (~bad) & (x >= 1.25) & (x <= 1.75)
    x_safe = np.where(bad | near_root, 12.0, x)
    acc = np.zeros_like(x_safe)
    for _ in range(16):
        m = x_safe < 12.0
        if not np.any(m):
            break
        acc[m] -= 1.0 / x_safe[m]
        x_safe[m] += 1.0
    inv = 1.0 / x_safe
    inv2 = inv * inv
    res = (
        acc
        + np.log(x_safe)
        - 0.5 * inv
        - inv2
        * (
            1.0 / 12.0
            - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0)))
        )
    )
    if np.any(near_root):
        dx = (x[near_root] - _DIGAMMA_X0_HI) - _DIGAMMA_X0_LO
        p_val = np.zeros_like(dx)
        for c in reversed(_DIGAMMA_ROOT_COEFFS):
            p_val = p_val * dx + c
        res[near_root] = p_val * dx
    if np.any(bad):
        res = np.where(np.isposinf(x), np.inf, np.where(bad, np.nan, res))
    return float(res[0]) if is_scalar else res


def trigamma(z: np.ndarray | float) -> np.ndarray | float:
    """Pure-NumPy vectorized trigamma function ``psi_1(z)`` for ``z > 0`` (`< 1e-14` rel error)."""
    is_scalar = np.ndim(z) == 0
    x = np.asarray(z, dtype=np.float64).copy()
    if x.ndim == 0:
        x = x.reshape(1)
    bad = (~np.isfinite(x)) | (x <= 0.0)
    x_safe = np.where(bad, 12.0, x)
    acc = np.zeros_like(x_safe)
    for _ in range(16):
        m = x_safe < 12.0
        if not np.any(m):
            break
        acc[m] += 1.0 / (x_safe[m] * x_safe[m])
        x_safe[m] += 1.0
    inv = 1.0 / x_safe
    inv2 = inv * inv
    res = acc + inv * (
        1.0
        + 0.5 * inv
        + inv2
        * (
            1.0 / 6.0
            + inv2 * (-1.0 / 30.0 + inv2 * (1.0 / 42.0 + inv2 * (-1.0 / 30.0 + inv2 * (5.0 / 66.0))))
        )
    )
    if np.any(bad):
        res = np.where(np.isposinf(x), 0.0, np.where(bad, np.nan, res))
    return float(res[0]) if is_scalar else res


__all__ = [
    "betainc_reg",
    "chi2_sf",
    "digamma",
    "f_sf",
    "norm_log_cdf",
    "norm_sf",
    "t_sf_two_sided",
    "trigamma",
]
