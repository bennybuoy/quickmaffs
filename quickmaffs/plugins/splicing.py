"""Alternative Splicing / Differential Transcript Usage (DTU / delta-PSI) Plugin for quickmaffs.

Implements:
  1. High-accuracy Fisher-consistent Huberized Beta-Binomial moments `bb_huber_moments_vec(n, psi, rho, c)`
     and exact division-free score sensitivity `bb_huber_bread_sensitivity(n, psi, rho, c)`, combining
     exact minority-side discrete Beta-Binomial recurrence + analytic upper-tail remainder (for
     `n <= 60` or `min(n*psi, n*(1-psi)) <= 45`) with an O(1) skewness-matched Binomial + Beta-continuum
     blend for high-coverage interior observations (with zero artificial moment floors).
  2. Fisher-consistent Huberized Logistic-Beta-Binomial IRLS (`fit_huber_bb_glm`) with strict per-event
     covered-design Mallows leverage (`n_tot > 0`), safeguarded monotone per-group BB dispersion
     estimation (`rho_{e,k}`), post-dispersion IRLS polish synchronization, full `(F+K)x(F+K)`
     Schur-complement Stefanski-Boos joint M-estimation influence with EB attenuation, exact HC3 / CR2
     clustered sandwich covariance + Pustejovsky-Tipton / Bell-McCaffrey trace-ratio `df_eff`, exact
     Smyth (2004) digamma/trigamma empirical Bayes moderation, independent-cluster replication guards,
     and optional Kosmidis-Firth / Jeffreys boundary-separation stabilization (`firth_separation_guard`).
  3. End-to-end `run_splicing_de` with BH FDR, Efron empirical-null recalibration (satuRn-style),
     optional two-stage `stageR`-style gene-level DTU aggregation (Simes screening -> within-gene
     Shaffer/Holm confirmation), and `detect_aberrant_splicing_drivers` for rare 5-15% SF3B1/U2AF1-like
     aberrant PSI spikes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import itertools
import math
import os

import numpy as np

from .._identifiers import _validate_fit_params, factor_ids
from .._design import predictor_basis, reduce_observed_design, binary_contrast_arm, exclusive_levels, intercept_weights
from .._special import _f_sf_scalar, digamma as _digamma_np, f_sf as _f_sf_special, trigamma as _trigamma_np
from ..ihw import ihw_adjust
from ..inference import _validate_unit_ids, bh_adjust, efron_empirical_null, validate_driver_masks
from ..multicontrast import _betainc_zw, matrix_eb_cr2
from ..scale import _pure_student_sf_pos


def _unique_rows_bytes(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(R * C) exact row deduplication for wide 2D bool/int8 arrays without NumPy structured dtype promotion.

    Avoids NumPy's `np.unique(arr, axis=0)` O(C^2) `_promote_fields` overhead when `C >= 1000`
    (e.g. N >= 2,000 cohorts in `run_splicing_ql_bb_de`), preserving exact deterministic first-seen order.
    """
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"_unique_rows_bytes expects a 2D array, got shape {a.shape}.")
    n_rows, n_cols = a.shape
    if n_rows == 0:
        return a[:0].copy(), np.empty(0, dtype=np.int64)
    if n_rows == 1:
        return a.copy(), np.zeros(1, dtype=np.int64)
    if a.dtype == np.bool_:
        packed = np.ascontiguousarray(np.packbits(a, axis=1))
    else:
        packed = np.ascontiguousarray(a)
    raw = packed.tobytes()
    stride = int(packed.shape[1] * packed.dtype.itemsize)
    seen: dict[bytes, int] = {}
    first_idx: list[int] = []
    inv = np.empty(n_rows, dtype=np.int64)
    off = 0
    for i in range(n_rows):
        key = raw[off : off + stride]
        off += stride
        idx = seen.get(key)
        if idx is None:
            idx = len(first_idx)
            seen[key] = idx
            first_idx.append(i)
        inv[i] = idx
    return a[first_idx].copy(), inv


def _sum_scores_by_cluster(
    src: np.ndarray,
    order_cl: np.ndarray,
    starts: np.ndarray,
    sel_locs: np.ndarray | list[int] | None = None,
) -> np.ndarray:
    """Sum (E, M) sample scores across pre-sorted donor clusters in O(E * M) bounded memory.

    Because `order_cl` is produced by stable `argsort(..., kind='mergesort')`, within-cluster
    summation preserves the exact original left-to-right column order.
    """
    E_in = int(src.shape[0])
    p_tot = int(starts.size)
    sel_arr = None if sel_locs is None else np.asarray(sel_locs, dtype=np.int64)
    p_out = p_tot if sel_arr is None else int(sel_arr.size)
    out = np.empty((p_out, E_in), dtype=np.float64)
    if E_in == 0 or p_out == 0:
        return out
    row_blk = 2048
    for r0 in range(0, E_in, row_blk):
        r1 = min(r0 + row_blk, E_in)
        blk = np.add.reduceat(src[r0:r1, :][:, order_cl], starts, axis=1)
        if sel_arr is not None:
            blk = blk[:, sel_arr]
        out[:, r0:r1] = blk.T
    return out


def expit(x: np.ndarray | float) -> np.ndarray:
    """Overflow-safe logistic sigmoid 1 / (1 + exp(-x)) preserving subnormal tails (zero SciPy)."""
    z = np.asarray(x, dtype=np.float64)
    out = np.full_like(z, np.nan)
    pos = z >= 0.0
    neg = z < 0.0
    with np.errstate(over="ignore", under="ignore"):
        if np.any(pos):
            out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        if np.any(neg):
            ez = np.exp(z[neg])
            out[neg] = ez / (1.0 + ez)
    return out


def gammaln(z: np.ndarray | float) -> np.ndarray:
    """Pure-NumPy log-gamma function for z > 0 (relative accuracy < 1e-14, zero SciPy)."""
    x = np.asarray(z, dtype=np.float64).copy()
    orig_shape = x.shape
    xf = np.atleast_1d(x).ravel()
    acc = np.zeros_like(xf)
    for _ in range(12):
        m = xf < 10.0
        if not np.any(m):
            break
        acc[m] -= np.log(xf[m])
        xf[m] += 1.0
    inv = 1.0 / xf
    inv2 = inv * inv
    stirling = inv * (
        (1.0 / 12.0)
        - inv2
        * (
            (1.0 / 360.0)
            - inv2
            * (
                (1.0 / 1260.0)
                - inv2 * ((1.0 / 1680.0) - inv2 * ((1.0 / 1188.0) - inv2 * (691.0 / 360360.0)))
            )
        )
    )
    res = acc + (xf - 0.5) * np.log(xf) - xf + 0.5 * math.log(2.0 * math.pi) + stirling
    return res.reshape(orig_shape)


def _stirling_corr_large(x: np.ndarray) -> np.ndarray:
    inv = 1.0 / x
    inv2 = inv * inv
    return inv * (
        (1.0 / 12.0)
        - inv2
        * (
            (1.0 / 360.0)
            - inv2 * ((1.0 / 1260.0) - inv2 * ((1.0 / 1680.0) - inv2 * (1.0 / 1188.0)))
        )
    )


def betaln(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Cancellation-free pure-NumPy log Beta function log B(a, b) (zero SciPy)."""
    aa, bb = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    orig_shape = aa.shape
    p = np.minimum(aa, bb).ravel()
    q = np.maximum(aa, bb).ravel()
    out = np.empty(p.size, dtype=np.float64)
    asym = (q >= 10.0) & (q >= 10.0 * p) & np.isfinite(p) & np.isfinite(q) & (p > 0.0)
    if np.any(asym):
        pa = p[asym]
        qa = q[asym]
        u = pa / qa
        # Cancellation-free qa * (u - log1p(u)) + 0.5 * log1p(u)
        small_u = u < 1e-4
        u_minus_l1p = np.where(
            small_u,
            (u * u) * (0.5 - u * ((1.0 / 3.0) - u * (0.25 - u * (0.2 - u / 6.0)))),
            u - np.log1p(u),
        )
        log_q_over_pq_gamma = (
            qa * u_minus_l1p
            + 0.5 * np.log1p(u)
            - pa * np.log(qa + pa)
            + (_stirling_corr_large(qa) - _stirling_corr_large(qa + pa))
        )
        out[asym] = gammaln(pa) + log_q_over_pq_gamma
    reg = ~asym
    if np.any(reg):
        pr = p[reg]
        qr = q[reg]
        out[reg] = gammaln(pr) + gammaln(qr) - gammaln(pr + qr)
    return out.reshape(orig_shape)


def digamma(z: np.ndarray | float) -> np.ndarray:
    return _digamma_np(z)


def _betainc_bpser_tail(a: float, b: float, z: float, w: float) -> float:
    """Exact power series for I_w(b, a) returning 1 - I_w(b, a) without cancellation (a*w < 0.7, b < 1)."""
    # I_w(b, a) = exp(L) * (1 + ds), where L = b*log(w) - log(b) - betaln(a, b)
    # 1 - I_w(b, a) = -expm1(L) - exp(L) * ds (full precision even when I_w ~ 1)
    log_b_ab = float(betaln(a, b))
    L = b * math.log(w) - math.log(b) - log_b_ab
    c = 1.0
    ds = 0.0
    for k in range(1, 200):
        c *= (float(k) - a) * w / float(k)
        term = c * (b / (b + float(k)))
        ds += term
        if abs(term) <= 1e-16 * (1.0 + abs(ds)):
            break
    if L > -1e-2 and L < 1e-2:
        val = -math.expm1(L) - math.exp(L) * ds
    else:
        val = 1.0 - math.exp(min(L, 700.0)) * (1.0 + ds)
    return min(1.0, max(0.0, val))


def betainc(a: np.ndarray | float, b: np.ndarray | float, x: np.ndarray | float) -> np.ndarray:
    """Vectorized regularized incomplete beta I_x(a, b) with exact edge tails (zero SciPy)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    xx = np.asarray(x, dtype=np.float64)
    shape = np.broadcast_shapes(aa.shape, bb.shape, xx.shape)
    af = np.broadcast_to(aa, shape).ravel()
    bf = np.broadcast_to(bb, shape).ravel()
    xf = np.broadcast_to(xx, shape).ravel()
    out = np.empty(xf.size, dtype=np.float64)
    for i in range(xf.size):
        ai = float(af[i])
        bi = float(bf[i])
        xi = float(xf[i])
        if (
            not (math.isfinite(ai) and math.isfinite(bi) and math.isfinite(xi))
            or ai <= 0.0
            or bi <= 0.0
        ):
            out[i] = math.nan
            continue
        if xi <= 0.0:
            out[i] = 0.0
            continue
        if xi >= 1.0:
            out[i] = 1.0
            continue
        wi = 1.0 - xi
        if bi < 1.0 and ai >= 15.0 and ai * wi < 0.7:
            out[i] = _betainc_bpser_tail(ai, bi, xi, wi)
        elif ai < 1.0 and bi >= 15.0 and bi * xi < 0.7:
            out[i] = 1.0 - _betainc_bpser_tail(bi, ai, wi, xi)
        else:
            out[i] = _betainc_zw(ai, bi, xi, wi)
    return out.reshape(shape)


def _fisher_exact_greater_pure(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided upper-tail Fisher exact / hypergeometric p-value P(X >= a) (zero SciPy)."""
    n1 = a + b
    n2 = c + d
    k_tot = a + c
    n_tot = n1 + n2
    hi = min(n1, k_tot)
    if a > hi:
        return 0.0
    if a <= max(0, k_tot - n2):
        return 1.0
    log_denom = math.lgamma(n_tot + 1) - math.lgamma(k_tot + 1) - math.lgamma(n_tot - k_tot + 1)
    lg_n1 = math.lgamma(n1 + 1)
    lg_n2 = math.lgamma(n2 + 1)
    logs: list[float] = []
    for k in range(a, hi + 1):
        lp = (
            (lg_n1 - math.lgamma(k + 1) - math.lgamma(n1 - k + 1))
            + (lg_n2 - math.lgamma(k_tot - k + 1) - math.lgamma(n2 - (k_tot - k) + 1))
            - log_denom
        )
        logs.append(lp)
    m_max = max(logs)
    sum_rel = sum(math.exp(lp - m_max) for lp in logs)
    log_tot = m_max + math.log(sum_rel)
    total = math.exp(log_tot) if log_tot > -745.2 else 0.0
    return min(1.0, max(0.0, total))


# ---------------------------------------------------------------------------
# 1. Exact / High-Accuracy Huberized Beta-Binomial Moments & Bread Sensitivity
# ---------------------------------------------------------------------------

def _stirling_err_vec(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    sm = x < 16.0
    if np.any(sm):
        xs = x[sm]
        out[sm] = gammaln(xs + 1.0) - (xs + 0.5) * np.log(xs) + xs - 0.5 * np.log(2.0 * np.pi)
    lg = ~sm
    if np.any(lg):
        inv = 1.0 / x[lg]
        inv2 = inv * inv
        out[lg] = inv * (
            (1.0 / 12.0)
            - inv2 * ((1.0 / 360.0) - inv2 * ((1.0 / 1260.0) - inv2 * ((1.0 / 1680.0) - inv2 * (1.0 / 1188.0))))
        )
    return out


def _lgamma_diff_minus_nlogx_vec(x: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Cancellation-free [gammaln(x + n) - gammaln(x)] - n * log(x) for x > 0, n >= 1."""
    u = n / x
    asym = (x >= 24.0) & (u < 0.02)
    out = np.empty_like(x)
    if np.any(asym):
        ua = u[asym]
        na = n[asym]
        xa = x[asym]
        xlog_m_n = na * ua * (
            -0.5 + ua * ((1.0 / 3.0) + ua * (-0.25 + ua * (0.2 + ua * (-(1.0 / 6.0) + ua * (1.0 / 7.0)))))
        )
        out[asym] = (
            xlog_m_n
            + (na - 0.5) * np.log1p(ua)
            + _stirling_err_vec(xa + na)
            - _stirling_err_vec(xa)
        )
    direct = ~asym
    if np.any(direct):
        xd = x[direct]
        nd = n[direct]
        out[direct] = (gammaln(xd + nd) - gammaln(xd)) - nd * np.log(xd)
    return out


def _scaled_digamma_diff_vec(p: np.ndarray, n: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Cancellation-free M * [digamma(be + n) - digamma(be)] where be = (1 - p) * M, M = (1 - rho) / rho."""
    out = np.empty_like(p)
    is_bin = rho <= 1e-15
    if np.any(is_bin):
        out[is_bin] = n[is_bin] / (1.0 - p[is_bin])
    rem = ~is_bin
    if np.any(rem):
        pr = p[rem]
        nr = n[rem]
        rr = rho[rem]
        M = (1.0 - rr) / rr
        be = (1.0 - pr) * M
        u = nr / be
        asym = (be >= 24.0) & (u < 0.02)
        sub = np.empty_like(pr)
        if np.any(asym):
            ua = u[asym]
            pa = pr[asym]
            na = nr[asym]
            Ma = M[asym]
            bea = be[asym]
            log1pu_over_u = 1.0 + ua * (-0.5 + ua * ((1.0 / 3.0) + ua * (-0.25 + ua * (0.2 - ua * (1.0 / 6.0)))))
            term_log = (na / (1.0 - pa)) * log1pu_over_u
            inv_be = 1.0 / bea
            inv_ben = 1.0 / (bea + na)
            inv_be2 = inv_be * inv_be
            inv_ben2 = inv_ben * inv_ben
            corr = (
                0.5 * (inv_be - inv_ben)
                + (1.0 / 12.0) * (inv_be2 - inv_ben2)
                - (1.0 / 120.0) * (inv_be2 * inv_be2 - inv_ben2 * inv_ben2)
            )
            sub[asym] = term_log + Ma * corr
        dir_m = ~asym
        if np.any(dir_m):
            sub[dir_m] = M[dir_m] * (digamma(be[dir_m] + nr[dir_m]) - digamma(be[dir_m]))
        out[rem] = sub
    return out


def _exact_bb_vec_recurrence_ext(
    n: np.ndarray,
    psi: np.ndarray,
    rho: np.ndarray,
    c: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact minority-side discrete Beta-Binomial Huber moments + division-free score sensitivity."""
    flip = psi > 0.5
    p_use = np.where(flip, 1.0 - psi, psi)
    c_vec = np.broadcast_to(np.asarray(c, dtype=np.float64), p_use.shape)
    n_int = np.maximum(1, np.rint(n).astype(np.int64))
    nf = n_int.astype(np.float64)
    disp_fac = 1.0 + (nf - 1.0) * rho
    V = np.maximum(nf * p_use * (1.0 - p_use) * disp_fac, 1e-300)
    sd = np.sqrt(V)
    inv_sd = 1.0 / sd
    mu = nf * p_use
    g_p = np.sqrt(np.maximum((nf * p_use * (1.0 - p_use)) / disp_fac, 1e-300))

    j2 = np.clip(np.floor(mu + c_vec * sd).astype(np.int64), 0, n_int)
    k_max = int(np.max(j2)) if j2.size > 0 else 0

    omr = 1.0 - rho
    is_bin = rho <= 1e-15
    log_p0 = nf * np.log1p(-p_use)
    if np.any(~is_bin):
        nb_m = ~is_bin
        M_nb = omr[nb_m] / rho[nb_m]
        be_nb = (1.0 - p_use[nb_m]) * M_nb
        log_p0[nb_m] += _lgamma_diff_minus_nlogx_vec(be_nb, nf[nb_m]) - _lgamma_diff_minus_nlogx_vec(M_nb, nf[nb_m])

    s0 = -p_use * (1.0 - p_use) * _scaled_digamma_diff_vec(p_use, nf, rho)
    pk = np.where(log_p0 < -745.0, 0.0, np.exp(np.minimum(log_p0, 0.0)))
    sk = s0.copy()

    c2 = c_vec * c_vec
    r0 = -mu * inv_sd
    pr0 = np.clip(r0, -c_vec, c_vec)
    in0 = np.abs(r0) <= c_vec

    p_acc = pk.copy()
    k_acc = np.zeros_like(mu)
    ps_acc = pk * sk
    a_acc = pk * pr0
    m_acc = pk * pr0 * r0
    q2_acc = pk * pr0 * pr0
    es_acc = pk * pr0 * sk
    r1m_acc = np.where(in0, pk * r0, 0.0)
    r2m_acc = np.where(in0, pk * r0 * r0, 0.0)
    q2s_acc = pk * (pr0 * pr0 - c2) * sk

    pq_omr = p_use * (1.0 - p_use) * omr
    p_omr = p_use * omr
    q_omr = (1.0 - p_use) * omr

    for k in range(1, k_max + 1):
        act = k <= j2
        if not np.any(act):
            break
        kf = float(k)
        km1 = kf - 1.0
        num_a = p_omr[act] + km1 * rho[act]
        den_b = q_omr[act] + (nf[act] - kf) * rho[act]
        pk_k = pk[act] * (((nf[act] - km1) * num_a) / (kf * den_b))
        sk_k = sk[act] + pq_omr[act] * ((1.0 / num_a) + (1.0 / den_b))
        pk[act] = pk_k
        sk[act] = sk_k

        ca = c_vec[act]
        c2a = c2[act]
        rk = (kf - mu[act]) * inv_sd[act]
        prk = np.clip(rk, -ca, ca)
        ink = np.abs(rk) <= ca

        p_acc[act] += pk_k
        k_acc[act] += pk_k * kf
        ps_acc[act] += pk_k * sk_k
        a_acc[act] += pk_k * prk
        m_acc[act] += pk_k * prk * rk
        q2_acc[act] += pk_k * prk * prk
        es_acc[act] += pk_k * prk * sk_k
        r1m_acc[act] += np.where(ink, pk_k * rk, 0.0)
        r2m_acc[act] += np.where(ink, pk_k * rk * rk, 0.0)
        q2s_acc[act] += pk_k * (prk * prk - c2a) * sk_k

    # Exact remainder for all k > j2 (strictly in upper clipped region psi_c(r) == +c)
    p_rem = np.clip(1.0 - p_acc, 0.0, 1.0)
    k_rem = np.maximum(0.0, mu - k_acc)
    ps_rem = -ps_acc

    a_acc += c_vec * p_rem
    m_acc += c_vec * (k_rem - mu * p_rem) * inv_sd
    q2_acc += c2 * p_rem
    es_acc += c_vec * ps_rem

    sgn = np.where(flip, -1.0, 1.0)
    a_out = sgn * a_acc
    m_out = np.clip(m_acc, 0.0, 1.0)
    q2_out = np.clip(q2_acc, 0.0, 1.0)
    mb_out = np.maximum(es_acc / g_p, 0.0)
    r1m_out = sgn * r1m_acc
    r2m_out = np.clip(r2m_acc, 0.0, 1.0)
    q2s_out = sgn * q2s_acc
    return a_out, m_out, q2_out, mb_out, r1m_out, r2m_out, q2s_out


def _binom_exact_moments_ext(
    n: np.ndarray,
    psi: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(1) closed-form Huberized Binomial moments (a, m, q2, p_in, r1m, r2m)."""
    V = np.maximum(n * psi * (1.0 - psi), 1e-300)
    sd = np.sqrt(V)
    mu = n * psi
    j1 = np.maximum(0.0, np.ceil(mu - c * sd))
    j2 = np.minimum(n, np.floor(mu + c * sd))

    def _bin_steps(k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        F0 = np.zeros_like(mu)
        F1 = np.zeros_like(mu)
        F2 = np.zeros_like(mu)
        ge_n = k >= n
        F0[ge_n] = 1.0
        F1[ge_n] = 1.0
        F2[ge_n] = 1.0
        mid = (k >= 0.0) & (k < n)
        if np.any(mid):
            km = k[mid]
            nm = n[mid]
            pm = psi[mid]
            f0 = betainc(nm - km, km + 1.0, 1.0 - pm)
            F0[mid] = f0
            m1 = km >= 1.0
            if np.any(m1):
                k1 = km[m1]
                n1 = nm[m1]
                p1 = pm[m1]
                log_pmf = (
                    gammaln(n1 + 1.0)
                    - gammaln(k1 + 1.0)
                    - gammaln(n1 - k1 + 1.0)
                    + k1 * np.log(p1)
                    + (n1 - k1) * np.log1p(-p1)
                )
                pmf0 = np.where(log_pmf < -740.0, 0.0, np.exp(np.minimum(log_pmf, 0.0)))
                f1 = np.clip(f0[m1] - ((n1 - k1) / n1) * pmf0, 0.0, 1.0)
                idx1 = np.where(mid)[0][m1]
                F1[idx1] = f1
                m2 = (k1 >= 2.0) & (n1 >= 2.0)
                if np.any(m2):
                    k2 = k1[m2]
                    n2 = n1[m2]
                    p2 = p1[m2]
                    pmf1 = (k2 / (n2 * p2)) * pmf0[m2]
                    f2 = np.clip(f1[m2] - ((n2 - k2) / (n2 - 1.0)) * pmf1, 0.0, 1.0)
                    F2[idx1[m2]] = f2
        return F0, F1, F2

    F0_2, F1_2, F2_2 = _bin_steps(j2)
    F0_1, F1_1, F2_1 = _bin_steps(j1 - 1.0)

    pL = F0_1
    pU = np.clip(1.0 - F0_2, 0.0, 1.0)
    pM = np.clip(F0_2 - F0_1, 0.0, 1.0)

    yL = mu * F1_1
    yU = mu * np.clip(1.0 - F1_2, 0.0, 1.0)
    yM = np.maximum(0.0, mu - yL - yU)

    r1M = (yM - mu * pM) / sd
    a = -c * pL + c * pU + r1M
    yy_fac = n * (n - 1.0) * psi * psi
    yy_m1_M = np.where(j2 >= j1, yy_fac * np.maximum(0.0, F2_2 - F2_1), 0.0)
    y2M = yy_m1_M + yM
    r2M = np.maximum(0.0, (y2M - 2.0 * mu * yM + mu * mu * pM) / V)
    m = np.clip(-c * (yL - mu * pL) / sd + c * (yU - mu * pU) / sd + r2M, 0.0, 1.0)
    q2 = np.clip((c * c) * (pL + pU) + r2M, 0.0, 1.0)
    return a, m, q2, pM, r1M, r2M


def _beta_continuum_moments_ext(
    n: np.ndarray,
    psi: np.ndarray,
    rho: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form O(1) Huberized Beta-continuum moments (a, m, q2, p_in, r1m, r2m)."""
    rho_eff = np.clip(rho + (1.0 - rho) / n, 1e-9, 1.0 - 1e-6)
    M = (1.0 - rho_eff) / rho_eff
    al = psi * M
    be = (1.0 - psi) * M
    var_x = np.maximum(psi * (1.0 - psi) * rho_eff, 1e-300)
    sd_x = np.sqrt(var_x)

    x1 = np.clip(psi - c * sd_x, 0.0, 1.0)
    x2 = np.clip(psi + c * sd_x, 0.0, 1.0)

    def _beta_steps(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        F0 = np.where(x <= 0.0, 0.0, np.where(x >= 1.0, 1.0, betainc(al, be, x)))
        inside = (x > 0.0) & (x < 1.0)
        F1 = F0.copy()
        F2 = F0.copy()
        if np.any(inside):
            xi = x[inside]
            ai = al[inside]
            bi = be[inside]
            lbeta = betaln(ai, bi)
            lt1 = ai * np.log(xi) + bi * np.log1p(-xi) - np.log(ai) - lbeta
            t1 = np.where(lt1 < -740.0, 0.0, np.exp(np.minimum(lt1, 0.0)))
            f1 = np.clip(F0[inside] - t1, 0.0, 1.0)
            F1[inside] = f1
            t2 = t1 * xi * (ai + bi) / (ai + 1.0)
            F2[inside] = np.clip(f1 - t2, 0.0, 1.0)
        return F0, F1, F2

    F0_1, F1_1, F2_1 = _beta_steps(x1)
    F0_2, F1_2, F2_2 = _beta_steps(x2)

    pL = F0_1
    pU = np.clip(1.0 - F0_2, 0.0, 1.0)
    pM = np.clip(F0_2 - F0_1, 0.0, 1.0)

    mu_x = psi
    xL = mu_x * F1_1
    xU = mu_x * np.clip(1.0 - F1_2, 0.0, 1.0)
    xM = np.maximum(0.0, mu_x - xL - xU)

    ex2_tot = (al * (al + 1.0)) / ((al + be) * (al + be + 1.0))
    x2M = ex2_tot * np.maximum(0.0, F2_2 - F2_1)
    r2M = np.maximum(0.0, (x2M - 2.0 * mu_x * xM + mu_x * mu_x * pM) / var_x)

    r1M = (xM - mu_x * pM) / sd_x
    a = -c * pL + c * pU + r1M
    m = np.clip(-c * (xL - mu_x * pL) / sd_x + c * (xU - mu_x * pU) / sd_x + r2M, 0.0, 1.0)
    q2 = np.clip((c * c) * (pL + pU) + r2M, 0.0, 1.0)
    return a, m, q2, pM, r1M, r2M


def _bb_large_interior_blend_vec(
    nb: np.ndarray,
    pb: np.ndarray,
    rb: np.ndarray,
    c: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rho_eff = np.clip(rb + (1.0 - rb) / nb, 1e-9, 1.0 - 1e-6)
    n_eff = np.maximum(np.rint(1.0 / rho_eff), 2.0)
    s_ratio = (1.0 + (2.0 * nb - 1.0) * rb) / ((1.0 + rb) * (1.0 + (nb - 1.0) * rb))
    w_beta = np.clip((s_ratio - 1.0) * (1.0 + rho_eff) / np.maximum(1.0 - rho_eff, 1e-6), 0.0, 1.0)

    a_b, m_b, q_b, pin_b, r1_b, r2_b = _beta_continuum_moments_ext(nb, pb, rb, c=c)
    need_bin = w_beta < 0.999
    if np.any(need_bin):
        a_i, m_i, q_i, pin_i, r1_i, r2_i = _binom_exact_moments_ext(n_eff[need_bin], pb[need_bin], c=c)
        wb = w_beta[need_bin]
        wi = 1.0 - wb
        a_b[need_bin] = wi * a_i + wb * a_b[need_bin]
        m_b[need_bin] = np.clip(wi * m_i + wb * m_b[need_bin], 0.0, 1.0)
        q_b[need_bin] = np.clip(wi * q_i + wb * q_b[need_bin], 0.0, 1.0)
        pin_b[need_bin] = np.clip(wi * pin_i + wb * pin_b[need_bin], 0.0, 1.0)
        r1_b[need_bin] = wi * r1_i + wb * r1_b[need_bin]
        r2_b[need_bin] = np.maximum(0.0, wi * r2_i + wb * r2_b[need_bin])
    return a_b, m_b, q_b, pin_b, r1_b, r2_b


def bb_huber_moments_ext_vec(
    n: np.ndarray,
    psi: np.ndarray,
    rho: np.ndarray,
    c: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extended Beta-Binomial Huber moments `(a, m, q2, m_bread, r1m, r2m, q2s)` without moment floors."""
    n_arr = np.asarray(n, dtype=np.float64)
    psi_arr = np.asarray(psi, dtype=np.float64)
    rho_arr = np.asarray(rho, dtype=np.float64)
    orig_shape = np.broadcast_shapes(n_arr.shape, psi_arr.shape, rho_arr.shape)

    nv = np.broadcast_to(n_arr, orig_shape).ravel()
    pv = np.clip(np.broadcast_to(psi_arr, orig_shape).ravel(), 1e-15, 1.0 - 1e-15)
    rv = np.clip(np.broadcast_to(rho_arr, orig_shape).ravel(), 0.0, 0.99)

    a_out = np.zeros_like(nv)
    m_out = np.ones_like(nv)
    q2_out = np.ones_like(nv)
    mb_out = np.ones_like(nv)
    r1m_out = np.zeros_like(nv)
    r2m_out = np.ones_like(nv)
    q2s_out = np.zeros_like(nv)

    if c <= 0.0:
        z = np.zeros_like(nv).reshape(orig_shape)
        return z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy()

    pos = np.isfinite(nv) & (nv > 0.0)
    if not np.any(pos):
        return (
            a_out.reshape(orig_shape),
            m_out.reshape(orig_shape),
            q2_out.reshape(orig_shape),
            mb_out.reshape(orig_shape),
            r1m_out.reshape(orig_shape),
            r2m_out.reshape(orig_shape),
            q2s_out.reshape(orig_shape),
        )

    n_p = np.maximum(nv[pos], 1.0)
    psi_p = pv[pos]
    rho_p = rv[pos]
    disp_p = 1.0 + (n_p - 1.0) * rho_p

    if not np.isfinite(c):
        q2s_out[pos] = 1.0 - 2.0 * psi_p
        return (
            a_out.reshape(orig_shape),
            m_out.reshape(orig_shape),
            q2_out.reshape(orig_shape),
            mb_out.reshape(orig_shape),
            r1m_out.reshape(orig_shape),
            r2m_out.reshape(orig_shape),
            q2s_out.reshape(orig_shape),
        )

    p_min = np.minimum(psi_p, 1.0 - psi_p)
    mu_p = n_p * p_min
    V_p = np.maximum(n_p * p_min * (1.0 - p_min) * disp_p, 1e-300)
    j2_flip = np.floor(mu_p + c * np.sqrt(V_p))

    exact_mask = (n_p <= 60.5) | (j2_flip <= 160.0) | ((mu_p <= 45.0) & (j2_flip <= 512.0))
    a_p = np.empty_like(n_p)
    m_p = np.empty_like(n_p)
    q2_p = np.empty_like(n_p)
    mb_p = np.empty_like(n_p)
    r1m_p = np.empty_like(n_p)
    r2m_p = np.empty_like(n_p)
    q2s_p = np.empty_like(n_p)

    if np.any(exact_mask):
        (
            a_p[exact_mask],
            m_p[exact_mask],
            q2_p[exact_mask],
            mb_p[exact_mask],
            r1m_p[exact_mask],
            r2m_p[exact_mask],
            q2s_p[exact_mask],
        ) = _exact_bb_vec_recurrence_ext(n_p[exact_mask], psi_p[exact_mask], rho_p[exact_mask], c=c)

    big_mask = ~exact_mask
    if np.any(big_mask):
        nb = n_p[big_mask]
        pb = psi_p[big_mask]
        rb = rho_p[big_mask]
        gb = np.sqrt(np.maximum((nb * pb * (1.0 - pb)) / (1.0 + (nb - 1.0) * rb), 1e-300))

        a0, m0, q20, pin0, r1m0, r2m0 = _bb_large_interior_blend_vec(nb, pb, rb, c=c)
        eta0 = np.log(pb / (1.0 - pb))
        deta = 1e-4
        a_hi, _, q2_hi, _, _, _ = _bb_large_interior_blend_vec(nb, expit(eta0 + deta), rb, c=c)
        a_lo, _, q2_lo, _, _, _ = _bb_large_interior_blend_vec(nb, expit(eta0 - deta), rb, c=c)
        da_deta = (a_hi - a_lo) / (2.0 * deta)
        dq2_deta = (q2_hi - q2_lo) / (2.0 * deta)

        es_cont = da_deta + gb * pin0 + 0.5 * (1.0 - 2.0 * pb) * r1m0
        q2s_cont = dq2_deta + 2.0 * gb * r1m0 + (1.0 - 2.0 * pb) * r2m0

        a_p[big_mask] = a0
        m_p[big_mask] = m0
        q2_p[big_mask] = q20
        mb_p[big_mask] = np.maximum(es_cont / gb, 0.0)
        r1m_p[big_mask] = r1m0
        r2m_p[big_mask] = r2m0
        q2s_p[big_mask] = q2s_cont

    a_out[pos] = a_p
    m_out[pos] = m_p
    q2_out[pos] = q2_p
    mb_out[pos] = mb_p
    r1m_out[pos] = r1m_p
    r2m_out[pos] = r2m_p
    q2s_out[pos] = q2s_p

    return (
        a_out.reshape(orig_shape),
        m_out.reshape(orig_shape),
        q2_out.reshape(orig_shape),
        mb_out.reshape(orig_shape),
        r1m_out.reshape(orig_shape),
        r2m_out.reshape(orig_shape),
        q2s_out.reshape(orig_shape),
    )


def bb_huber_moments_vec(
    n: np.ndarray,
    psi: np.ndarray,
    rho: np.ndarray,
    c: float = 1.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fisher-consistent Huberized Beta-Binomial moments (a, m, q2) without artificial floors."""
    a, m, q2, _, _, _, _ = bb_huber_moments_ext_vec(n, psi, rho, c=c)
    return a, m, q2


def bb_huber_bread_sensitivity(
    n: np.ndarray,
    psi: np.ndarray,
    rho: np.ndarray,
    c: float = 1.8,
) -> np.ndarray:
    """Exact expected negative derivative `-E_BB[d/deta u_i]` for unit Mallows/sample weight `w_i = 1`."""
    n_arr = np.asarray(n, dtype=np.float64)
    psi_arr = np.clip(np.asarray(psi, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    rho_arr = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 0.99)
    _, _, _, mb, _, _, _ = bb_huber_moments_ext_vec(n_arr, psi_arr, rho_arr, c=c)
    info_base = (n_arr * psi_arr * (1.0 - psi_arr)) / (1.0 + (n_arr - 1.0) * rho_arr)
    return np.where(n_arr > 0.0, info_base * mb, 0.0)


# ---------------------------------------------------------------------------
# 2. Outlier-Resistant Per-Group Beta-Binomial Dispersion & Sample Weights
# ---------------------------------------------------------------------------

def _logit_clamped(p: np.ndarray | float, lo: float = 1e-6, hi: float = 1.0 - 1e-6) -> np.ndarray:
    pc = np.clip(p, lo, hi)
    return np.log(pc / (1.0 - pc))


def _disp_c_eff_bb_vec(n: np.ndarray, psi: np.ndarray, c_disp: float) -> np.ndarray:
    p_min = np.minimum(psi, 1.0 - psi)
    mu_min = n * p_min
    sd_bin = np.sqrt(np.maximum(n * p_min * (1.0 - p_min), 1e-12))
    return np.maximum(c_disp, (2.5 - mu_min) / sd_bin)


def _compute_covered_leverage_row(X: np.ndarray, cov_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Mallows leverage weights and hat diagonal strictly on covered rows `cov_mask`."""
    N, F = X.shape
    hw = np.zeros(N, dtype=np.float64)
    hat = np.zeros(N, dtype=np.float64)
    idx = np.flatnonzero(cov_mask)
    nv = idx.size
    if nv == 0:
        return hw, hat
    Xc = X[idx]
    q_cols: list[np.ndarray] = []
    for col in range(F):
        v = Xc[:, col].astype(np.float64, copy=True)
        for _ in range(2):
            for q in q_cols:
                v -= float(np.dot(q, v)) * q
        norm2 = float(np.dot(v, v))
        if norm2 > 1e-24:
            q_cols.append(v / np.sqrt(norm2))
    if q_cols:
        Q = np.column_stack(q_cols)
        hii = np.clip(np.sum(Q * Q, axis=1), 0.0, 1.0)
    else:
        hii = np.zeros(nv, dtype=np.float64)
    thresh = min(0.5, max(3.0 * float(len(q_cols)) / float(max(nv, 1)), 0.025))
    hat[idx] = hii
    hw[idx] = np.where(hii > thresh, np.sqrt(thresh / np.maximum(hii, 1e-12)), 1.0)
    return hw, hat


def _eval_bb_disp_moments_mat(
    n_mat: np.ndarray,
    psi_mat: np.ndarray,
    rho_mat_in: np.ndarray,
    ci_mat: np.ndarray,
    c_disp: float,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized evaluation of (q2, r2m, q2s) across 2D (E_sub, M_grp) with per-obs `ci_mat`."""
    q2_out = np.zeros_like(n_mat)
    r2m_out = np.zeros_like(n_mat)
    q2s_out = np.zeros_like(n_mat)

    same_c = mask & (ci_mat == c_disp)
    if np.any(same_c):
        n_sc = np.where(same_c, n_mat, 0.0)
        _, _, q2_sc, _, _, r2m_sc, q2s_sc = bb_huber_moments_ext_vec(n_sc, psi_mat, rho_mat_in, c=c_disp)
        q2_out[same_c] = q2_sc[same_c]
        r2m_out[same_c] = r2m_sc[same_c]
        q2s_out[same_c] = q2s_sc[same_c]

    spec = mask & (ci_mat > c_disp)
    if np.any(spec):
        # Every entry with ci > c_disp has n * min(psi, 1-psi) < 0.65 <= 45 -> exact discrete recurrence!
        r_b = np.broadcast_to(rho_mat_in, n_mat.shape)
        _, _, q2_sp, _, _, r2m_sp, q2s_sp = _exact_bb_vec_recurrence_ext(
            n_mat[spec], psi_mat[spec], r_b[spec], c=ci_mat[spec]
        )
        q2_out[spec] = q2_sp
        r2m_out[spec] = r2m_sp
        q2s_out[spec] = q2s_sp
    return q2_out, r2m_out, q2s_out


def estimate_robust_group_bb_dispersions(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    psi: np.ndarray,
    groups: np.ndarray | None = None,
    c_disp: float = 2.5,
    prior_df: float = 4.0,
    f_dim: int = 2,
    valid_event: np.ndarray | None = None,
    return_raw: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized safeguarded monotone per-group Beta-Binomial intra-cluster correlation `rho_{e,k}`."""
    K_mat = np.asarray(k_inc, dtype=np.float64)
    N_mat = np.asarray(n_tot, dtype=np.float64)
    P_mat = np.clip(np.asarray(psi, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    E, N = K_mat.shape

    if groups is None:
        groups = np.zeros(N, dtype=np.int64)
    else:
        groups = _validate_unit_ids(groups, "groups")
    uniq, inv = np.unique(groups, return_inverse=True)
    G_grp = len(uniq)

    rho_raw_group = np.full((E, G_grp), 0.02, dtype=np.float64)
    nbar_group = np.zeros((E, G_grp), dtype=np.float64)
    nvalid_group = np.zeros((E, G_grp), dtype=np.int64)

    RHO_MIN = 1e-4
    RHO_MAX = 0.95
    l_min = float(_logit_clamped(RHO_MIN))
    l_max = float(_logit_clamped(RHO_MAX))

    cov_all = np.isfinite(N_mat) & (N_mat > 0.0)
    gt1_all = cov_all & (N_mat > 1.0)
    k_active_e = np.zeros(E, dtype=np.int64)
    for g_idx in range(G_grp):
        idx = np.where(inv == g_idx)[0]
        if idx.size > 0:
            k_active_e += (np.sum(gt1_all[:, idx], axis=1) >= 1).astype(np.int64)

    for g_idx in range(G_grp):
        idx = np.where(inv == g_idx)[0]
        kk = K_mat[:, idx]
        nk = N_mat[:, idx]
        pk = P_mat[:, idx]

        cov = cov_all[:, idx]
        gt1 = gt1_all[:, idx]
        n_cov_e = np.sum(cov, axis=1)
        n_gt1_e = np.sum(gt1, axis=1)
        nvalid_group[:, g_idx] = n_gt1_e
        nbar_group[:, g_idx] = np.where(
            n_cov_e > 0,
            np.sum(np.where(cov, nk, 0.0), axis=1) / np.maximum(n_cov_e, 1),
            0.0,
        )

        ev_ok = n_gt1_e >= 2
        if valid_event is not None:
            ev_ok = ev_ok & np.asarray(valid_event, dtype=bool)
        if not np.any(ev_ok):
            continue

        ev_idx = np.flatnonzero(ev_ok)
        gt1_s = gt1[ev_idx]
        gt1_f = gt1_s.astype(np.float64)
        m_vec = n_gt1_e[ev_idx].astype(np.float64)
        n_s = np.where(gt1_s, nk[ev_idx], 2.0)
        k_s = np.where(gt1_s, np.clip(kk[ev_idx], 0.0, n_s), 0.0)
        p_s = pk[ev_idx]

        sum_1m_inv = np.sum(gt1_f * (1.0 - 1.0 / n_s), axis=1)
        zp = np.where(gt1_s, (k_s / n_s - p_s) / np.sqrt(np.maximum(p_s * (1.0 - p_s), 1e-8)), np.nan)
        med_z = np.nanmedian(zp, axis=1)
        mad_p = 1.4826 * np.nanmedian(np.abs(zp - med_z[:, None]), axis=1)
        q95_z = np.nanpercentile(np.abs(zp), 95, axis=1)

        mean_inv_n = np.sum(gt1_f / n_s, axis=1) / m_vec
        mean_1m_inv_n = sum_1m_inv / m_vec
        rho_mad = np.clip((mad_p * mad_p - mean_inv_n) / np.maximum(mean_1m_inv_n, 0.05), RHO_MIN, 0.90)

        v_bin = n_s * p_s * (1.0 - p_s)
        z_cap = np.maximum(np.maximum(3.5 * mad_p, q95_z)[:, None], 3.5 / np.sqrt(n_s))
        dev_cap = np.minimum(np.abs(k_s - n_s * p_s), n_s * np.sqrt(np.maximum(p_s * (1.0 - p_s), 1e-8)) * z_cap)
        sum_num = np.sum(gt1_f * (dev_cap * dev_cap - v_bin), axis=1)
        sum_den = np.sum(gt1_f * (n_s - 1.0) * v_bin, axis=1)
        rho_wmom = np.clip(np.maximum(sum_num, 0.0) / np.maximum(sum_den, 1e-8), RHO_MIN, 0.90)
        rho_init = np.clip(np.maximum(rho_mad, 0.75 * rho_wmom), RHO_MIN * 1.1, RHO_MAX * 0.98)

        dof_sub = np.where(k_active_e[ev_idx] <= 1, np.minimum(np.broadcast_to(f_dim, n_gt1_e.shape)[ev_idx], n_gt1_e[ev_idx] - 1), 1)
        df_scale = np.where(n_gt1_e[ev_idx] > dof_sub, m_vec / np.maximum(m_vec - dof_sub, 1.0), 1.0)
        ci_s = _disp_c_eff_bb_vec(n_s, p_s, c_disp)
        diff_s = k_s - n_s * p_s

        def _eval_u_vec(r_vec: np.ndarray, mask_e: np.ndarray | None = None) -> np.ndarray:
            if mask_e is None:
                vk = np.maximum(v_bin * (1.0 + (n_s - 1.0) * r_vec[:, None]), 1e-18)
                rk = np.clip(diff_s / np.sqrt(vk), -ci_s, ci_s)
                q2_m, _, _ = _eval_bb_disp_moments_mat(n_s, p_s, r_vec[:, None], ci_s, c_disp, gt1_s)
                return np.sum(gt1_f * (df_scale[:, None] * (rk * rk) - q2_m), axis=1) / m_vec
            sub_idx = np.flatnonzero(mask_e)
            if sub_idx.size == 0:
                return np.zeros(0, dtype=np.float64)
            rv = r_vec[sub_idx, None]
            vk = np.maximum(v_bin[sub_idx] * (1.0 + (n_s[sub_idx] - 1.0) * rv), 1e-18)
            rk = np.clip(diff_s[sub_idx] / np.sqrt(vk), -ci_s[sub_idx], ci_s[sub_idx])
            q2_m, _, _ = _eval_bb_disp_moments_mat(
                n_s[sub_idx], p_s[sub_idx], rv, ci_s[sub_idx], c_disp, gt1_s[sub_idx]
            )
            return (
                np.sum(gt1_f[sub_idx] * (df_scale[sub_idx, None] * (rk * rk) - q2_m), axis=1) / m_vec[sub_idx]
            )

        Es = ev_idx.size
        u_lo = _eval_u_vec(np.full(Es, RHO_MIN))
        u_hi = _eval_u_vec(np.full(Es, RHO_MAX))
        rho_res = np.full(Es, 0.02, dtype=np.float64)
        ok_span = sum_1m_inv >= 1e-6
        rho_res[ok_span & (u_lo <= 0.0)] = RHO_MIN
        rho_res[ok_span & (u_lo > 0.0) & (u_hi >= 0.0)] = RHO_MAX

        inner = ok_span & (u_lo > 0.0) & (u_hi < 0.0)
        if np.any(inner):
            l_lo = np.full(Es, l_min, dtype=np.float64)
            l_hi = np.full(Es, l_max, dtype=np.float64)
            u_tol = 1e-9 * np.maximum(np.maximum(np.abs(u_lo), np.abs(u_hi)), 1e-30)

            l_init = _logit_clamped(rho_init)
            u_init = np.zeros(Es, dtype=np.float64)
            u_init[inner] = _eval_u_vec(rho_init, inner)
            pos_i = inner & (u_init > 0.0)
            neg_i = inner & (u_init <= 0.0)
            l_lo[pos_i] = l_init[pos_i]
            u_lo[pos_i] = u_init[pos_i]
            l_hi[neg_i] = l_init[neg_i]
            u_hi[neg_i] = u_init[neg_i]

            active_s = inner.copy()
            for it_s in range(16):
                active_s = active_s & ((l_hi - l_lo) >= 1e-5)
                if not np.any(active_s):
                    break
                l_mid = 0.5 * (l_lo + l_hi)
                if it_s % 3 != 2:
                    can_sec = active_s & (u_lo > u_hi)
                    if np.any(can_sec):
                        frac = u_lo[can_sec] / (u_lo[can_sec] - u_hi[can_sec])
                        good_f = (frac > 0.1) & (frac < 0.9)
                        sec_idx = np.flatnonzero(can_sec)[good_f]
                        l_mid[sec_idx] = l_lo[sec_idx] + (l_hi[sec_idx] - l_lo[sec_idx]) * frac[good_f]
                r_mid = expit(l_mid)
                u_mid = np.zeros(Es, dtype=np.float64)
                u_mid[active_s] = _eval_u_vec(r_mid, active_s)
                pm = active_s & (u_mid > 0.0)
                nm = active_s & (u_mid <= 0.0)
                l_lo[pm] = l_mid[pm]
                u_lo[pm] = u_mid[pm]
                l_hi[nm] = l_mid[nm]
                u_hi[nm] = u_mid[nm]
                active_s = active_s & (np.abs(u_mid) > u_tol)

            rho_res[inner] = np.clip(expit(0.5 * (l_lo[inner] + l_hi[inner])), RHO_MIN, RHO_MAX)

        rho_raw_group[ev_idx, g_idx] = rho_res

    rho_group = rho_raw_group.copy()
    ev_valid_mask = np.ones(E, dtype=bool) if valid_event is None else np.asarray(valid_event, dtype=bool)

    if prior_df > 0.0 and E > 1:
        for g_idx in range(G_grp):
            nk_tot = int(np.sum(inv == g_idx))
            if nk_tot == 0:
                continue
            nv_k = nvalid_group[:, g_idx]
            use_ev = ev_valid_mask & (nv_k >= 2)
            if not np.any(use_ev):
                continue
            log_n_e = np.log1p(np.maximum(nbar_group[:, g_idx], 0.0))
            rk_all = rho_raw_group[:, g_idx]
            global_med = float(np.median(rk_all[use_ev]))
            trend = np.full(E, global_med, dtype=np.float64)

            n_bins = min(10, max(1, int(np.sum(use_ev)) // 50))
            if n_bins > 1:
                qs = np.quantile(log_n_e[use_ev], np.linspace(0.0, 1.0, n_bins + 1))
                qs[0] -= 1e-6
                qs[-1] += 1e-6
                for b in range(n_bins):
                    bm = (log_n_e >= qs[b]) & (log_n_e <= qs[b + 1]) & use_ev
                    if np.any(bm):
                        trend[(log_n_e >= qs[b]) & (log_n_e <= qs[b + 1])] = float(np.median(rk_all[bm]))

            mod_m = ev_valid_mask & (nv_k < 100)
            if np.any(mod_m):
                w_prior = prior_df / (prior_df + np.maximum(nv_k[mod_m].astype(np.float64) - 1.0, 0.0))
                l_post = (1.0 - w_prior) * _logit_clamped(rk_all[mod_m]) + w_prior * _logit_clamped(trend[mod_m])
                rho_group[mod_m, g_idx] = np.clip(expit(l_post), RHO_MIN, RHO_MAX)

    rho_mat = rho_group[:, inv]
    if return_raw:
        return rho_mat, rho_group, rho_raw_group, nvalid_group
    return rho_mat, rho_group


def estimate_splicing_sample_weights(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    psi: np.ndarray,
    rho_mat: np.ndarray,
    c_w: float = 2.5,
    valid_event: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate sample-level splicing quality weights w_i (mean 1), masking zero-coverage entries."""
    K_mat = np.asarray(k_inc, dtype=np.float64)
    N_mat = np.asarray(n_tot, dtype=np.float64)
    P_mat = np.clip(np.asarray(psi, dtype=np.float64), 1e-5, 1.0 - 1e-5)

    valid = np.isfinite(N_mat) & (N_mat > 0.0)
    valid_f = valid.astype(np.float64)
    n_safe = np.where(valid, N_mat, 1.0)
    k_safe = np.where(valid, np.clip(K_mat, 0.0, n_safe), 0.0)

    ev_mask = np.ones(K_mat.shape[0], dtype=bool) if valid_event is None else np.asarray(valid_event, dtype=bool)
    n_active_samp = max(int(np.sum(np.any(valid[ev_mask], axis=0))), 1) if np.any(ev_mask) else max(K_mat.shape[1], 1)
    valid_frac = np.sum(valid_f, axis=1) / float(n_active_samp)
    mean_n = np.sum(valid_f * n_safe, axis=1) / np.maximum(np.sum(valid_f, axis=1), 1.0)
    mean_psi = np.sum(valid_f * P_mat, axis=1) / np.maximum(np.sum(valid_f, axis=1), 1.0)
    info_mask = ev_mask & (valid_frac >= 0.4) & (mean_n >= 8.0) & (mean_psi >= 0.02) & (mean_psi <= 0.98)

    if int(np.sum(info_mask)) < 4:
        return np.ones(K_mat.shape[1], dtype=np.float64)

    nv = n_safe[info_mask]
    kv = k_safe[info_mask]
    pv = P_mat[info_mask]
    rv = rho_mat[info_mask]
    vf = valid_f[info_mask]

    V = nv * pv * (1.0 - pv) * (1.0 + (nv - 1.0) * rv)
    r = (kv - nv * pv) / np.sqrt(np.maximum(V, 1e-12))
    r_clip = np.clip(r, -c_w, c_w)
    _, _, exp_q2 = bb_huber_moments_vec(np.where(vf > 0.0, nv, 0.0), pv, rv, c=c_w)
    norm_sq = vf * (r_clip * r_clip) / np.maximum(exp_q2, 0.1)

    cnt_i = np.sum(vf, axis=0)
    ok_s = cnt_i >= 10.0
    if int(np.sum(ok_s)) < 4:
        return np.ones(K_mat.shape[1], dtype=np.float64)

    sample_var = np.where(ok_s, np.sum(norm_sq, axis=0) / np.maximum(cnt_i, 1.0), 1.0)
    med_v = float(np.median(sample_var[ok_s]))
    if not np.isfinite(med_v) or med_v <= 0.0:
        return np.ones(K_mat.shape[1], dtype=np.float64)
    w = np.ones(K_mat.shape[1], dtype=np.float64)
    w[ok_s] = np.clip(med_v / np.maximum(sample_var[ok_s], 0.25 * med_v), 0.2, 2.5)
    return w / np.mean(w)


# ---------------------------------------------------------------------------
# 3. Marginal Delta-PSI & Main Huberized Logistic-Beta-Binomial GLM
# ---------------------------------------------------------------------------

def _binary_levels(column, contrast):
    if not len(column) or not np.all(np.isfinite(column)):
        return None
    lo, hi = np.min(column), np.max(column)
    span = hi - lo
    if span <= 0 or abs(abs(contrast) - span) > 1e-6 * span:
        return None
    if np.any(np.minimum(column - lo, hi - column) > 1e-6 * span):
        return None
    return (lo, hi) if contrast > 0 else (hi, lo)


def _contrast_arms(X, contrast):
    """Columns and (control, case) values for an identifiable pair of arms."""
    nz = np.flatnonzero(contrast)
    if nz.size == 1:
        j = nz[0]
        levels = _binary_levels(X[:, j], contrast[j])
        if levels is None:
            return {}
        arms = {j: levels}

    elif nz.size == 2:
        left, right = nz
        for pair in exclusive_levels(X[:, left], X[:, right]):
            steps = np.array([value - base for base, value in pair])
            directions = contrast[nz] / steps
            if np.allclose(np.sort(directions), [-1., 1.], rtol=1e-6, atol=0.):
                arms = {j: (value, base) if d < 0 else (base, value)
                        for j, (base, value), d in zip(nz, pair, directions)}
                active = (X[:, left] != pair[0][0]) | (X[:, right] != pair[1][0])
                break
        else:
            return {}
    else:
        return {}

    for j in range(X.shape[1]):
        if j in arms or np.unique(X[:, j]).size != 2:
            continue
        if nz.size == 1:
            # A sibling is fixed at its reference level throughout one tested
            # level and varies in the other (the latter contains the reference arm).
            for level in levels:
                fixed = np.unique(X[X[:, nz[0]] == level, j])
                other = X[X[:, nz[0]] != level, j]
                if fixed.size == 1 and np.any(other == fixed[0]) and np.any(other != fixed[0]):
                    arms[j] = (fixed[0], fixed[0])
                    break
        else:
            fixed = np.unique(X[active, j])
            if fixed.size == 1:
                arms[j] = (fixed[0], fixed[0])
    return arms


def _matched_arm_masks(x, contrast):
    """Match observed profiles differing by exactly the requested contrast (zero SciPy)."""
    if not np.any(contrast) or not len(x):
        return None
    profiles, groups = np.unique(x, axis=0, return_inverse=True)
    scale = np.maximum(np.ptp(profiles, axis=0), abs(contrast))
    active = scale > 0
    rows = (profiles[:, active] - profiles[0, active]) / scale[active]
    step = contrast[active] / scale[active]
    if not len(step) or np.max(abs(step)) < 1e-10:
        return None
    queries = rows + step
    n_prof = rows.shape[0]
    distance = np.empty(n_prof, dtype=np.float64)
    match = np.empty(n_prof, dtype=np.int64)
    chunk = max(1, min(n_prof, 4096 // max(n_prof, 1)))
    for i0 in range(0, n_prof, chunk):
        i1 = min(i0 + chunk, n_prof)
        d_blk = np.max(np.abs(queries[i0:i1, None, :] - rows[None, :, :]), axis=2)
        idx_blk = np.argmin(d_blk, axis=1)
        match[i0:i1] = idx_blk
        distance[i0:i1] = d_blk[np.arange(i1 - i0), idx_blk]
    ref = np.flatnonzero((distance < 1e-10 * np.max(abs(step))) & (match != np.arange(len(rows))))
    # Adjusted two-arm designs can have only a single matched nuisance value.
    # A genuine treatment indicator must separate two parallel strata that
    # each span the nuisance space. A third factor level breaks this check.
    if 2 * len(ref) < len(profiles) and len(profiles) > x.shape[1]:
        indicator = binary_contrast_arm(x, contrast)
        if indicator is not None:
            case = indicator.astype(bool)
            rank = np.linalg.matrix_rank(x)
            if (np.linalg.matrix_rank(x[case]) == rank - 1 and
                    np.linalg.matrix_rank(x[~case]) == rank - 1 and
                    np.all(case[np.isin(groups, match[ref])]) and
                    not np.any(case[np.isin(groups, ref)])):
                return case, ~case
    if not len(ref) or np.intersect1d(ref, match[ref]).size:
        return None
    return np.isin(groups, match[ref]), np.isin(groups, ref)


def _compute_marginal_psi(
    beta: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    valid: np.ndarray,
    arms=None,
    arm_coordinates=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute covariate-adjusted marginal psi_ctrl, psi_case, and delta_psi."""
    valid_f = valid.astype(np.float64)
    n_val = np.maximum(np.sum(valid_f, axis=1), 1.0)

    if arms is None:
        original, dual, origin = arm_coordinates if arm_coordinates is not None else (X, contrast, np.zeros(X.shape[1]))
        ctrl, case = np.empty(len(beta)), np.empty(len(beta))
        masks, inverse = _unique_rows_bytes(valid)
        for i, mask in enumerate(masks):
            rows = inverse.reshape(-1) == i
            levels = _contrast_arms(original[mask] if mask.any() else original, dual)
            matched = None if levels else _matched_arm_masks(original[mask], dual)
            if matched is not None:
                treatment, reference = matched
                selected = treatment | reference
                eta = beta[rows] @ X[mask][selected].T
                effect = (beta[rows] @ contrast)[:, None]
                ctrl[rows] = expit(np.clip(eta - effect * treatment[selected], -12., 12.)).mean(axis=1)
                case[rows] = expit(np.clip(eta + effect * reference[selected], -12., 12.)).mean(axis=1)
                continue
            if not levels and mask.any():
                arm = binary_contrast_arm(X[mask], contrast)
                if arm is not None:
                    eta = beta[rows] @ X[mask].T
                    effect = (beta[rows] @ contrast)[:, None]
                    ctrl[rows] = expit(np.clip(eta - effect*arm, -12., 12.)).mean(axis=1)
                    case[rows] = expit(np.clip(eta + effect*(1-arm), -12., 12.)).mean(axis=1)
                    continue
            shifted = {j: (lo-origin[j], hi-origin[j]) for j, (lo, hi) in levels.items()}
            ctrl[rows], case[rows], _ = _compute_marginal_psi(beta[rows], X, contrast, valid[rows], shifted)
        return ctrl, case, case - ctrl
    if arms:
        X_ctrl, X_case = X.copy(), X.copy()
        for j, levels in arms.items():
            X_ctrl[:, j], X_case[:, j] = levels

        def marginal(design):
            prob = expit(np.clip(beta @ design.T, -12., 12.))
            return np.where(valid.any(axis=1), np.where(valid, prob, 0).sum(axis=1) / n_val,
                            prob.mean(axis=1))
        ctrl, case = marginal(X_ctrl), marginal(X_case)
        return ctrl, case, case - ctrl

    # Case 3: general contrast shift around per-observation fitted eta (exact marginal probability average!)
    X_safe = np.where(np.isfinite(X), X, 0.0)
    eta_raw = np.einsum("ef,nf->en", beta, X_safe)
    delta_logit = beta @ contrast
    p_ctrl_mat = np.where(valid, expit(np.clip(eta_raw, -12.0, 12.0)), 0.0)
    p_case_mat = np.where(valid, expit(np.clip(eta_raw + delta_logit[:, None], -12.0, 12.0)), 0.0)
    p_ctrl_all = expit(np.clip(eta_raw, -12.0, 12.0))
    p_case_all = expit(np.clip(eta_raw + delta_logit[:, None], -12.0, 12.0))
    has_val = np.sum(valid_f, axis=1) > 0
    psi_ctrl = np.where(has_val, np.sum(p_ctrl_mat, axis=1) / n_val, np.mean(p_ctrl_all, axis=1))
    psi_case = np.where(has_val, np.sum(p_case_mat, axis=1) / n_val, np.mean(p_case_all, axis=1))
    return psi_ctrl, psi_case, psi_case - psi_ctrl


def _smyth_eb_fit_py(
    ratio_sm: np.ndarray,
    df_eff: np.ndarray,
    prior_lo: float = 0.01,
    prior_hi: float = 100.0,
) -> tuple[float, float, bool]:
    """Exact Smyth (2004) digamma/trigamma empirical Bayes prior fit."""
    n_use = ratio_sm.size
    if n_use < 2:
        return 1e6, 1.0, True
    half_d = 0.5 * np.maximum(df_eff, 1.0)
    e_g = np.log(ratio_sm) - digamma(half_d) + np.log(half_d)
    var_e = float(np.var(e_g, ddof=1))
    exp_var = float(np.mean(_trigamma_np(half_d)))
    excess_var = var_e - exp_var
    mean_e = float(np.mean(e_g))
    if excess_var <= 2e-6:
        return 1e6, float(np.clip(np.exp(mean_e), prior_lo, prior_hi)), True

    d0_min, d0_max = 1e-3, 1e6
    if float(_trigamma_np(0.5 * d0_min)) <= excess_var:
        d0 = d0_min
    elif float(_trigamma_np(0.5 * d0_max)) >= excess_var:
        d0 = d0_max
    else:
        lo_l, hi_l = float(np.log(d0_min)), float(np.log(d0_max))
        for _ in range(48):
            mid_l = 0.5 * (lo_l + hi_l)
            if float(_trigamma_np(0.5 * np.exp(mid_l))) > excess_var:
                lo_l = mid_l
            else:
                hi_l = mid_l
        d0 = float(np.exp(0.5 * (lo_l + hi_l)))
    half_d0 = 0.5 * d0
    prior_ratio = float(np.clip(np.exp(mean_e + float(digamma(half_d0)) - np.log(half_d0)), prior_lo, prior_hi))
    return d0, prior_ratio, False


def _covered_design_transform(X, covered, contrast):
    """Represent the contrast in centered, RMS-scaled covered coordinates."""
    Xc = X[covered]
    shift, h = _covered_origin(Xc)
    centered = Xc - shift
    peak = np.max(np.abs(centered), axis=0)
    peak[peak == 0] = 1
    rms = peak * np.sqrt(np.mean((centered / peak)**2, axis=0))
    rms[rms == 0] = 1
    c = (contrast - (contrast @ h) * shift) / rms
    unit = np.max(np.abs(c)) or 1.0
    return shift, h, rms, c / unit, unit


def _covered_origin(Xc):
    """Find a constant in the covered design and center nuisance columns."""
    lo, hi = Xc.min(axis=0), Xc.max(axis=0)
    shift = np.zeros_like(lo)
    h = intercept_weights(Xc)
    if h is None:
        return shift, np.zeros_like(lo)
    if h.any():
        varying = (lo != hi) & (h == 0)
        shift[varying] = lo[varying] * 0.5 + hi[varying] * 0.5
    return shift, h


def _restore_bb_origin(beta, original, contrast, origin, constant, covered):
    if not origin.any():
        return
    beta -= (beta @ origin)[:, None] * constant
    # The change of origin is invertible but does not preserve the norm of
    # coefficients in a redundant design. Restore minimum norm on covered rows.
    masks, inverse = _unique_rows_bytes(covered)
    for i, mask in enumerate(masks):
        if not mask.any():
            continue
        shift, h, scales, c, _ = _covered_design_transform(original, mask, contrast)
        x = (original[mask]-shift)/scales
        _, _, null = reduce_observed_design(x, c, scales, shift, h)
        if null.size:
            rows = inverse.ravel() == i
            beta[rows] -= (beta[rows] @ null) @ null.T


def fit_huber_bb_glm(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    max_iter: int = 25,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    firth_separation_guard: bool = True,
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Fit Fisher-consistent Huberized Logistic-Beta-Binomial GLM with HC3/CR2 Sandwich Covariance."""
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    K_raw = np.asarray(k_inc, dtype=np.float64)
    N_raw = np.asarray(n_tot, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if K_raw.ndim != 2 or N_raw.ndim != 2 or K_raw.shape != N_raw.shape:
        raise ValueError(f"k_inc {K_raw.shape} and n_tot {N_raw.shape} must be matching 2D (E, N) arrays.")
    if K_raw.size > 0:
        both_fin = np.isfinite(K_raw) & np.isfinite(N_raw)
        if bool(np.any(both_fin & (K_raw > N_raw))):
            raise ValueError(
                "Invalid splicing counts: k_inc exceeds n_tot (k_inc must satisfy k_inc <= n_tot wherever finite)."
            )
    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array of shape (N, F), got shape {X_arr.shape}.")
    E, N = K_raw.shape
    F = X_arr.shape[1]
    if N < 1 or F < 1:
        raise ValueError(f"fit_huber_bb_glm requires N >= 1 and F >= 1, got N={N}, F={F}.")
    if X_arr.shape != (N, F) or c_arr.shape != (F,):
        raise ValueError(f"Design matrix X {X_arr.shape} or contrast {c_arr.shape} incompatible with N={N}, F={F}.")
    if groups is not None:
        groups = grp_chk = _validate_unit_ids(groups, "groups")
        if grp_chk.ndim != 1 or grp_chk.shape[0] != N:
            raise ValueError(f"groups must have shape ({N},), got {grp_chk.shape}.")
    if clusters is not None:
        clusters = cl_chk = _validate_unit_ids(clusters, "clusters")
        if cl_chk.ndim != 1 or cl_chk.shape[0] != N:
            raise ValueError(f"clusters must have shape ({N},), got {cl_chk.shape}.")
        cl_u = np.unique(cl_chk)
        if cl_u.size < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")

    usable = np.all(np.isfinite(K_raw) & np.isfinite(N_raw) & (K_raw >= 0) & (K_raw <= N_raw), axis=1)
    covered = np.any((N_raw > 0) & usable[:, None], axis=0)
    arm_design = X_arr[covered] if covered.any() else X_arr
    origin, constant = _covered_origin(arm_design)
    # An outer shift protects marginal predictions from a large intercept.
    # Keep the original coordinates if shifting would erase another event's
    # covered levels. Each event still centers and scales on its own rows.
    lo, hi = arm_design.min(axis=0), arm_design.max(axis=0)
    origin = np.where(origin != 0, np.clip(0., lo, hi), 0.)
    recoverable = np.all((arm_design - origin) + origin == arm_design, axis=0)
    origin = np.where(recoverable, origin, 0.)
    arm_coordinates = (X_arr, c_arr, origin)
    X_arr = X_arr - origin
    c_arr = c_arr - (c_arr @ constant) * origin

    if backend not in ("auto", "native", "cpp", "python"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'native', 'cpp', or 'python'.")
    if firth_separation_guard and backend in ("auto", "native", "cpp"):
        from .. import splicing_backend as _sb

        if backend != "auto" or _sb.splicing_native_available():
            res = _sb.fit_huber_bb_glm_native(
                backend=backend,
                k_inc=K_raw,
                n_tot=N_raw,
                X=X_arr,
                contrast=c_arr,
                groups=groups,
                clusters=clusters,
                c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                n_threads=n_threads,
            )
            valid_m = (N_raw > 0.0) & np.isfinite(res["p_raw"])[:, None]
            if "delta_psi" not in res and "beta" in res:
                p_ctrl, p_case, d_psi = _compute_marginal_psi(res["beta"], X_arr, c_arr, valid_m, arm_coordinates=arm_coordinates)
                res["psi_ctrl"] = p_ctrl
                res["psi_case"] = p_case
                res["delta_psi"] = d_psi
            if "n_valid" not in res:
                res["n_valid"] = np.sum(valid_m, axis=1)
            if "testable" not in res:
                res["testable"] = res["se_logit"] < 9e5
            _restore_bb_origin(res["beta"], arm_coordinates[0], arm_coordinates[1], origin, constant, valid_m)
            return res

    X_orig = X_arr
    contrast_orig = c_arr
    k_grp_empty = int(np.unique(groups).size) if groups is not None else 1
    n_cl_empty = int(np.unique(clusters).size) if clusters is not None else N

    if E == 0:
        return {
            "beta": np.zeros((0, F), dtype=np.float64),
            "delta_logit": np.zeros(0, dtype=np.float64),
            "se_logit": np.zeros(0, dtype=np.float64),
            "se_model_logit": np.zeros(0, dtype=np.float64),
            "t_stat": np.zeros(0, dtype=np.float64),
            "df_eff": np.ones(0, dtype=np.float64),
            "p_raw": np.ones(0, dtype=np.float64),
            "psi_ctrl": np.zeros(0, dtype=np.float64),
            "psi_case": np.zeros(0, dtype=np.float64),
            "delta_psi": np.zeros(0, dtype=np.float64),
            "rho_group": np.full((0, k_grp_empty), 0.02, dtype=np.float64),
            "sample_weights": np.ones(N, dtype=np.float64),
            "n_valid": np.zeros(0, dtype=np.int64),
            "testable": np.zeros(0, dtype=bool),
            "valid_event": np.zeros(0, dtype=bool),
            "converged": np.ones(0, dtype=bool),
            "n_iter": np.zeros(0, dtype=np.int64),
            "n_clusters": np.array([n_cl_empty], dtype=np.int64),
        }

    impossible = ~usable
    valid = (N_raw > 0.0) & ~impossible[:, None]
    valid_f = valid.astype(np.float64)
    n_valid_e = np.sum(valid, axis=1)
    n_cov = np.where(valid, N_raw, 0.0)
    n_safe = np.where(valid, N_raw, 1.0)
    k_safe = np.where(valid, K_raw, 0.0)

    # Per-event covered column equilibration: guarantees exact covariate/contrast scale invariance
    # (CARB-R2-07) AND exact n_tot == 0 row-deletion invariance (T1.6)!
    all_rows = np.ones(N, dtype=bool)
    global_transform = _covered_design_transform(X_orig, all_rows, contrast_orig)
    shifts, intercepts, col_scales, c_ev = (
        np.broadcast_to(value, (E, F)).copy() for value in global_transform[:4]
    )
    contrast_units = np.full(E, global_transform[4])
    for e in np.flatnonzero((n_valid_e > 0) & (n_valid_e < N)):
        (shifts[e], intercepts[e], col_scales[e], c_ev[e], contrast_units[e]) = (
            _covered_design_transform(X_orig, valid[e], contrast_orig)
        )
    X_ev = np.zeros((E, N, F), dtype=np.float64)
    np.subtract(X_orig, shifts[:, None, :], out=X_ev, where=valid[:, :, None])
    X_ev /= col_scales[:, None, :]

    ranks = np.zeros(E, dtype=int)
    gram_ok = np.zeros(E, dtype=bool)
    transforms = np.zeros((E, F, F))
    nullspaces = {}
    # Events with the same coverage share one factorization.
    patterns, inv = _unique_rows_bytes(valid)
    for k, mask in enumerate(patterns):
        if not mask.any():
            continue
        events = np.flatnonzero(inv.reshape(-1) == k)
        e = events[0]
        covered_x = X_ev[e, mask]
        q, transform = predictor_basis(covered_x)
        rank = np.count_nonzero(np.any(q, axis=0))
        ranks[events] = rank
        gram_ok[events] = rank == F
        if rank < F:
            _, ok, null = reduce_observed_design(covered_x, c_ev[e], col_scales[e],
                                                  shifts[e], intercepts[e])
            gram_ok[events] = ok
            nullspaces.update((event, null) for event in events)
        X_ev[events[:, None], np.flatnonzero(mask)] = q
        transforms[events] = transform
        c_ev[events] = c_ev[events] @ transform
    sum_k_tot = np.sum(valid_f * k_safe, axis=1)
    sum_n_tot = np.sum(valid_f * n_safe, axis=1)
    non_const = (sum_k_tot > 0.0) & (sum_k_tot < sum_n_tot)
    valid_event = (n_valid_e >= ranks + 1) & gram_ok & non_const

    # Per-event covered Mallows leverage & Firth hat diagonal (zero-coverage rows NEVER leak!)
    X_eq_global = predictor_basis((X_orig - global_transform[0]) / global_transform[2])[0]
    hw_global, hat_global = _compute_covered_leverage_row(X_eq_global, np.ones(N, dtype=bool))
    hw_mat = np.zeros((E, N), dtype=np.float64)
    hat_mat = np.zeros((E, N), dtype=np.float64)
    full_cov = valid_event & (n_valid_e == N)
    if np.any(full_cov):
        hw_mat[full_cov] = hw_global
        hat_mat[full_cov] = hat_global
    part_cov = np.flatnonzero(valid_event & (n_valid_e < N))
    for e in part_cov:
        hw_mat[e], hat_mat[e] = _compute_covered_leverage_row(X_ev[e], valid[e])

    # Contrast-independent boundary-separation detection on genuine two-level design columns
    is_separated = np.zeros(E, dtype=bool)
    if firth_separation_guard:
        for e in np.flatnonzero(valid_event):
            ve = valid[e]
            ke = k_safe[e, ve]
            ne = n_safe[e, ve]
            for j_col in range(F):
                xc_e = X_ev[e, ve, j_col]
                xc_min, xc_max = float(np.min(xc_e)), float(np.max(xc_e))
                span_j = xc_max - xc_min
                if span_j <= 1e-9:
                    continue
                is_lo = np.abs(xc_e - xc_min) <= 1e-6 * span_j
                is_hi = np.abs(xc_e - xc_max) <= 1e-6 * span_j
                if not np.all(is_lo | is_hi):
                    continue
                cnt_lo, cnt_hi = int(np.sum(is_lo)), int(np.sum(is_hi))
                if min(cnt_lo, cnt_hi) < 2 and ranks[e] > 2:
                    continue
                k_lo, n_lo = float(np.sum(ke[is_lo])), float(np.sum(ne[is_lo]))
                k_hi, n_hi = float(np.sum(ke[is_hi])), float(np.sum(ne[is_hi]))
                if (n_lo > 0.0 and (k_lo == 0.0 or k_lo == n_lo)) or (
                    n_hi > 0.0 and (k_hi == 0.0 or k_hi == n_hi)
                ):
                    is_separated[e] = True
                    break

    # Step 1: Masked empirical logit WLS + 3-step unclipped Quasi-BB(rho=0.05) warm-start in equilibrated coords
    beta = np.zeros((E, F), dtype=np.float64)
    diag_idx = np.arange(F)
    ev_v = np.flatnonzero(valid_event)

    if ev_v.size > 0:
        X_vv = X_ev[ev_v]
        p_init = (k_safe[ev_v] + 0.5) / (n_safe[ev_v] + 1.0)
        y_logit = np.log(p_init / (1.0 - p_init))
        w0 = valid_f[ev_v] * np.minimum(n_safe[ev_v], 50.0)
        H0 = np.einsum("en,eni,enj->eij", w0, X_vv, X_vv)
        H0[:, diag_idx, diag_idx] += 1e-4
        rhs0 = np.einsum("en,eni->ei", w0 * y_logit, X_vv)
        beta[ev_v] = np.linalg.solve(H0, rhs0[:, :, None])[:, :, 0]

        for _ in range(3):
            eta_w = np.clip(np.einsum("ef,enf->en", beta[ev_v], X_vv), -10.0, 10.0)
            psi_w = expit(eta_w)
            disp0 = 1.0 + (n_safe[ev_v] - 1.0) * 0.05
            g_sc = valid_f[ev_v] * hw_mat[ev_v] * (k_safe[ev_v] - n_safe[ev_v] * psi_w) / disp0
            b_sc = valid_f[ev_v] * hw_mat[ev_v] * (n_safe[ev_v] * psi_w * (1.0 - psi_w)) / disp0
            sep_v = is_separated[ev_v]
            if np.any(sep_v):
                g_sc[sep_v] += valid_f[ev_v[sep_v]] * (hat_mat[ev_v[sep_v]] / disp0[sep_v]) * (0.5 - psi_w[sep_v])
                b_sc[sep_v] += (
                    valid_f[ev_v[sep_v]]
                    * (hat_mat[ev_v[sep_v]] * psi_w[sep_v] * (1.0 - psi_w[sep_v]))
                    / disp0[sep_v]
                )
            Hw = np.einsum("en,eni,enj->eij", b_sc, X_vv, X_vv)
            Hw[:, diag_idx, diag_idx] += 1e-6
            dw = np.linalg.solve(Hw, np.einsum("en,eni->ei", g_sc, X_vv)[:, :, None])[:, :, 0]
            ms = np.max(np.abs(np.einsum("ef,enf->en", dw, X_vv)), axis=1, keepdims=True)
            dw *= np.minimum(1.0, 2.0 / np.maximum(ms, 1e-12))
            beta[ev_v] += dw

    psi = expit(np.clip(np.einsum("ef,enf->en", beta, X_ev), -12.0, 12.0))

    if groups is None:
        grp_arr = np.zeros(N, dtype=np.int64)
    else:
        grp_arr = groups
    _, grp_inv = np.unique(grp_arr, return_inverse=True)
    K_grp = int(np.max(grp_inv)) + 1 if N > 0 else 1

    # Step 2: Initial per-group Beta-Binomial dispersions + sample quality weights
    C_DISP = 2.5
    PRIOR_DF = 4.0
    rho_mat, rho_group, rho_raw_group, nvalid_group = estimate_robust_group_bb_dispersions(
        k_safe, n_cov, psi, groups=grp_arr, c_disp=C_DISP, prior_df=PRIOR_DF, f_dim=ranks, valid_event=valid_event, return_raw=True
    )
    sample_w = (
        estimate_splicing_sample_weights(k_safe, n_cov, psi, rho_mat, valid_event=valid_event)
        if use_sample_weights
        else np.ones(N, dtype=np.float64)
    )

    # Step 3: 4-Phase Damped IRLS ending with a full polish pass at fixed final rho_group!
    converged = ~valid_event
    n_iter_arr = np.zeros(E, dtype=np.int64)
    finite_c = bool(np.isfinite(c_huber))

    def _run_irls_phase(it_start: int, it_end: int) -> None:
        # Per-event covered normalization of sample_w so zero-coverage rows never leak
        sw_cov_sum = valid_f @ sample_w
        sw_norm = np.where(sw_cov_sum > 0.0, n_valid_e / np.maximum(sw_cov_sum, 1e-12), 1.0)
        sw_mat = (sample_w[None, :] * sw_norm[:, None]) * hw_mat

        for it in range(it_start, it_end + 1):
            idx_a = np.flatnonzero(~converged)
            if idx_a.size == 0:
                break

            Ka = k_safe[idx_a]
            Na = n_safe[idx_a]
            Va = valid_f[idx_a]
            ba = beta[idx_a]
            Xa = X_ev[idx_a]
            rhoa = rho_mat[idx_a]
            swa = sw_mat[idx_a]
            hata = hat_mat[idx_a]

            eta_raw = np.einsum("ef,enf->en", ba, Xa)
            if firth_separation_guard:
                max_eta = np.max(np.where(Va > 0.0, np.abs(eta_raw), 0.0), axis=1)
                newly_sep = (~is_separated[idx_a]) & (max_eta > 8.5)
                if np.any(newly_sep):
                    is_separated[idx_a[newly_sep]] = True

            eta_a = np.clip(eta_raw, -12.0, 12.0)
            psi_a = expit(eta_a)
            pq_a = psi_a * (1.0 - psi_a)
            disp_a = 1.0 + (Na - 1.0) * rhoa
            V_bb = np.maximum(Na * pq_a * disp_a, 1e-18)
            sd_bb = np.sqrt(V_bb)

            if finite_c:
                n_mom = np.where(Va > 0.0, Na, 0.0)
                a_a, _, _, mb_a, _, _, _ = bb_huber_moments_ext_vec(n_mom, psi_a, rhoa, c=c_huber)
                r_bb = (Ka - Na * psi_a) / sd_bb
                psi_adj = np.clip(r_bb, -c_huber, c_huber) - a_a
                m_bread = np.maximum(mb_a, 1e-8)
            else:
                psi_adj = (Ka - Na * psi_a) / sd_bb
                m_bread = np.ones_like(psi_a)

            info_base = (Na * pq_a) / disp_a
            g_sc = Va * swa * np.sqrt(info_base) * psi_adj
            b_w = Va * swa * info_base * m_bread

            sep_a = is_separated[idx_a]
            if firth_separation_guard and np.any(sep_a):
                g_sc[sep_a] += Va[sep_a] * (hata[sep_a] / disp_a[sep_a]) * (0.5 - psi_a[sep_a])
                b_w[sep_a] += Va[sep_a] * (hata[sep_a] * pq_a[sep_a]) / disp_a[sep_a]

            grad = np.einsum("en,eni->ei", g_sc, Xa)
            H = np.einsum("en,eni,enj->eij", b_w, Xa, Xa)
            H[:, diag_idx, diag_idx] += 1e-8
            try:
                delta = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                delta = np.array([np.linalg.lstsq(H[k], grad[k], rcond=None)[0] for k in range(idx_a.size)])

            max_step = np.max(abs(np.einsum("ef,enf->en", delta, Xa)), axis=1)
            delta *= np.minimum(1., 2. / np.maximum(max_step, 1e-12))[:, None]
            beta[idx_a] = ba + delta
            n_iter_arr[idx_a] = it
            conv_now = max_step < tol
            converged[idx_a[conv_now]] = True

    def _refresh_rho(damp: float) -> None:
        nonlocal rho_mat, rho_group, rho_raw_group, nvalid_group
        rho_prev = rho_group.copy()
        psi_cur = expit(np.clip(np.einsum("ef,enf->en", beta, X_ev), -12.0, 12.0))
        _, rho_new, rho_raw_new, nv_new = estimate_robust_group_bb_dispersions(
            k_safe, n_cov, psi_cur, groups=grp_arr, c_disp=C_DISP, prior_df=PRIOR_DF,
            f_dim=ranks, valid_event=valid_event, return_raw=True
        )
        rho_raw_group = rho_raw_new
        nvalid_group = nv_new
        if damp < 1.0:
            l_d = (1.0 - damp) * _logit_clamped(rho_prev) + damp * _logit_clamped(rho_new)
            rho_group = np.clip(expit(l_d), 1e-4, 0.95)
        else:
            rho_group = rho_new
        rho_mat = rho_group[:, grp_inv]

    first_end = min(max_iter, 5)
    if first_end >= 1:
        _run_irls_phase(1, first_end)

    if max_iter >= 6:
        _refresh_rho(0.5)
        if use_sample_weights:
            psi_sw = expit(np.clip(np.einsum("ef,enf->en", beta, X_ev), -12.0, 12.0))
            sample_w = estimate_splicing_sample_weights(k_safe, n_cov, psi_sw, rho_mat, valid_event=valid_event)
        converged = ~valid_event
        _run_irls_phase(6, min(max_iter, 11))

    if max_iter >= 12:
        _refresh_rho(0.5)
        converged = ~valid_event
        _run_irls_phase(12, min(max_iter, 16))

    if max_iter >= 17:
        _refresh_rho(0.5)
        converged = ~valid_event
        _run_irls_phase(17, max_iter)

    # Step 4: Exact Bread, Full Model Sandwich, Full Schur-Complement Stefanski-Boos & CR2/HC3
    eta = np.clip(np.einsum("ef,enf->en", beta, X_ev), -12.0, 12.0)
    psi = expit(eta)
    pq = psi * (1.0 - psi)
    disp_fac = 1.0 + (n_safe - 1.0) * rho_mat
    V_bb = np.maximum(n_safe * pq * disp_fac, 1e-18)
    sd_bb = np.sqrt(V_bb)

    sw_cov_sum = valid_f @ sample_w
    sw_norm = np.where(sw_cov_sum > 0.0, n_valid_e / np.maximum(sw_cov_sum, 1e-12), 1.0)
    sw_eff = valid_f * (sample_w[None, :] * sw_norm[:, None]) * hw_mat

    if finite_c:
        n_mom = np.where(valid, n_safe, 0.0)
        a_f, _, q2_f, mb_f, r1m_f, _, _ = bb_huber_moments_ext_vec(n_mom, psi, rho_mat, c=c_huber)
        r_bb = (k_safe - n_safe * psi) / sd_bb
        psi_adj = np.clip(r_bb, -c_huber, c_huber) - a_f
        m_bread_f = np.maximum(mb_f, 1e-8)
        var_psi_model = np.maximum(q2_f - a_f * a_f, 1e-12)
    else:
        psi_adj = (k_safe - n_safe * psi) / sd_bb
        m_bread_f = np.ones_like(psi)
        var_psi_model = np.ones_like(psi)
        r1m_f = np.zeros_like(psi)

    info_base = (n_safe * pq) / disp_fac
    u_sc = valid_f * sw_eff * np.sqrt(info_base) * psi_adj
    bw = valid_f * sw_eff * info_base * m_bread_f
    mw = valid_f * (sw_eff * sw_eff) * info_base * var_psi_model

    if firth_separation_guard and np.any(is_separated):
        b_firth = valid_f[is_separated] * (hat_mat[is_separated] * pq[is_separated]) / disp_fac[is_separated]
        u_sc[is_separated] += (
            valid_f[is_separated] * (hat_mat[is_separated] / disp_fac[is_separated]) * (0.5 - psi[is_separated])
        )
        bw[is_separated] += b_firth
        mw[is_separated] += b_firth

    H_raw = np.einsum("en,eni,enj->eij", bw, X_ev, X_ev)
    H_all = H_raw.copy()
    H_all[:, diag_idx, diag_idx] += 1e-8
    B_all = np.linalg.inv(H_all)

    v_e = np.einsum("eij,ej->ei", B_all, c_ev)
    xv = np.where(bw > 0.0, np.einsum("enf,ef->en", X_ev, v_e), 0.0)
    model_var_raw = np.maximum(np.sum(mw * xv * xv, axis=1), 1e-18)

    u_joint = u_sc * xv
    sb_active_all = np.zeros(E, dtype=bool)
    v_tilde_full = v_e.copy()
    abp_full = np.zeros((E, K_grp, F), dtype=np.float64)
    s_k_full = np.zeros((E, K_grp), dtype=np.float64)
    mk_full = np.zeros((E, K_grp), dtype=np.float64)
    psi_rho_full = np.zeros((E, N), dtype=np.float64)

    # Full (F+K)x(F+K) Schur-complement Stefanski-Boos dispersion influence on non-separated events (vectorized!)
    if finite_c:
        sb_events = np.flatnonzero(valid_event & (~is_separated))
        Esb = sb_events.size
        if Esb > 0:
            grp_idxs = [np.where(grp_inv == k)[0] for k in range(K_grp)]
            a_tilde_all = H_all[sb_events].copy()              # (Esb, F, F)
            abp_all = np.zeros((Esb, K_grp, F), dtype=np.float64)
            s_k_all = np.zeros((Esb, K_grp), dtype=np.float64)
            mk_all = np.zeros((Esb, K_grp), dtype=np.float64)
            psi_rho_all = np.zeros((Esb, N), dtype=np.float64)

            # Active group count per event for dof_sub (invariant to empty n_tot==0 groups!)
            k_act_sb = np.zeros(Esb, dtype=np.int64)
            for k in range(K_grp):
                g_m = grp_idxs[k]
                if g_m.size > 0:
                    gt1_chk = valid[sb_events][:, g_m] & (n_safe[sb_events][:, g_m] > 1.0)
                    k_act_sb += (np.sum(gt1_chk, axis=1) >= 1).astype(np.int64)

            for k in range(K_grp):
                g_m = grp_idxs[k]
                if g_m.size == 0:
                    continue
                cov_k = valid[sb_events][:, g_m]
                cov_f = cov_k.astype(np.float64)
                n_k = n_safe[sb_events][:, g_m]
                k_k = k_safe[sb_events][:, g_m]
                psi_k = psi[sb_events][:, g_m]
                sw_k = sw_eff[sb_events][:, g_m]
                r1m_k = r1m_f[sb_events][:, g_m]
                X_k = X_ev[sb_events][:, g_m, :]

                gt1_k = cov_k & (n_k > 1.0)
                gt1_f = gt1_k.astype(np.float64)
                m_vec = np.sum(gt1_k, axis=1)                  # (Esb,)
                mk_all[:, k] = m_vec.astype(np.float64)
                has_mk = m_vec >= 2
                if not np.any(has_mk):
                    continue

                rk0 = rho_group[sb_events, k]                  # (Esb,)
                dr = np.maximum(1e-3 * rk0, 2e-5)
                r_hi = np.minimum(rk0 + dr, 0.96)
                r_lo = np.maximum(rk0 - dr, 1e-6)
                inv_d2 = 1.0 / np.maximum(r_hi - r_lo, 1e-12)

                # Vectorized A_{beta, rho_k}
                disp0_c = 1.0 + (n_k - 1.0) * rk0[:, None]
                gi_c = np.sqrt(np.maximum((n_k * psi_k * (1.0 - psi_k)) / disp0_c, 1e-300))
                n_cov_mom = np.where(cov_k, n_k, 0.0)
                a_hi_c, _, _ = bb_huber_moments_vec(n_cov_mom, psi_k, r_hi[:, None], c=c_huber)
                a_lo_c, _, _ = bb_huber_moments_vec(n_cov_mom, psi_k, r_lo[:, None], c=c_huber)
                da_drho = (a_hi_c - a_lo_c) * inv_d2[:, None]
                abp_sc = cov_f * sw_k * gi_c * (((n_k - 1.0) / (2.0 * disp0_c)) * r1m_k + da_drho)
                abp_all[:, k, :] = np.einsum("em,emf->ef", abp_sc, X_k)

                # Vectorized dispersion blocks on n_i > 1
                m_safe = np.maximum(m_vec.astype(np.float64), 1.0)
                dof_sub = np.where(k_act_sb <= 1, np.minimum(ranks[sb_events], m_vec - 1), 1)
                df_scale = np.where(m_vec > dof_sub, m_safe / np.maximum(m_safe - dof_sub, 1.0), 1.0)
                ci_k = _disp_c_eff_bb_vec(n_k, psi_k, C_DISP)

                q2_d, r2m_d, q2s_d = _eval_bb_disp_moments_mat(n_k, psi_k, rk0[:, None], ci_k, C_DISP, gt1_k)
                q2_hi, _, _ = _eval_bb_disp_moments_mat(n_k, psi_k, r_hi[:, None], ci_k, C_DISP, gt1_k)
                q2_lo, _, _ = _eval_bb_disp_moments_mat(n_k, psi_k, r_lo[:, None], ci_k, C_DISP, gt1_k)

                eta_k = np.log(psi_k / (1.0 - psi_k))
                qe_p, _, _ = _eval_bb_disp_moments_mat(n_k, expit(eta_k + 1e-4), rk0[:, None], ci_k, C_DISP, gt1_k)
                qe_m, _, _ = _eval_bb_disp_moments_mat(n_k, expit(eta_k - 1e-4), rk0[:, None], ci_k, C_DISP, gt1_k)
                dq2_deta = (qe_p - qe_m) / 2e-4

                dq2_drho = (q2_hi - q2_lo) * inv_d2[:, None]
                h_pp = np.sum(gt1_f * (df_scale[:, None] * ((n_k - 1.0) / disp0_c) * r2m_d + dq2_drho), axis=1) / m_safe
                apb_sc = gt1_f * (df_scale[:, None] * q2s_d - (df_scale[:, None] - 1.0) * dq2_deta)
                a_pb_k = np.einsum("em,emf->ef", apb_sc, X_k) / m_safe[:, None]

                vk_d = np.maximum(n_k * psi_k * (1.0 - psi_k) * disp0_c, 1e-18)
                rk_d = np.clip((k_k - n_k * psi_k) / np.sqrt(vk_d), -ci_k, ci_k)
                pr_d = df_scale[:, None] * (rk_d * rk_d) - q2_d
                mean_pr = np.sum(gt1_f * pr_d, axis=1) / m_safe
                psi_rho_all[:, g_m] = np.where(gt1_k, pr_d - mean_pr[:, None], 0.0)

                w_prior = np.where(
                    (m_vec < 100) & (PRIOR_DF > 0.0),
                    PRIOR_DF / (PRIOR_DF + np.maximum(m_safe - 1.0, 0.0)),
                    0.0,
                )
                r_raw = rho_raw_group[sb_events, k]
                bnd_ok = has_mk & (r_raw > 1.05e-4) & (r_raw < 0.949) & (h_pp > 1e-8)
                jac_ratio = np.clip((rk0 * (1.0 - rk0)) / np.maximum(r_raw * (1.0 - r_raw), 1e-8), 0.1, 10.0)
                alpha_eb = (1.0 - w_prior) * np.where(w_prior > 0.0, jac_ratio, 1.0)
                s_k = np.where(bnd_ok, alpha_eb / np.maximum(h_pp, 1e-12), 0.0)
                s_k_all[:, k] = s_k
                a_tilde_all -= s_k[:, None, None] * abp_all[:, k, :, None] * a_pb_k[:, None, :]

            # Batched solve A_tilde^T v_tilde = c_ev across Esb events
            a_tilde_T = np.swapaxes(a_tilde_all, 1, 2)
            rhs_c = c_ev[sb_events, :, None]
            try:
                v_tilde_all = np.linalg.solve(a_tilde_T, rhs_c)[:, :, 0]
            except np.linalg.LinAlgError:
                v_tilde_all = np.empty((Esb, F), dtype=np.float64)
                for ii in range(Esb):
                    try:
                        v_tilde_all[ii] = np.linalg.solve(a_tilde_T[ii], c_ev[sb_events[ii]])
                    except np.linalg.LinAlgError:
                        v_tilde_all[ii] = np.nan

            nv_base = np.sum(v_e[sb_events] * v_e[sb_events], axis=1)
            nv_tilde = np.sum(v_tilde_all * v_tilde_all, axis=1)
            ok_solve = np.all(np.isfinite(v_tilde_all), axis=1) & (nv_tilde <= 100.0 * np.maximum(nv_base, 1e-24))

            if np.any(ok_solve):
                ev_ok_sb = sb_events[ok_solve]
                vt_ok = v_tilde_all[ok_solve]
                sb_active_all[ev_ok_sb] = True
                v_tilde_full[ev_ok_sb] = vt_ok
                abp_full[ev_ok_sb] = abp_all[ok_solve]
                s_k_full[ev_ok_sb] = s_k_all[ok_solve]
                mk_full[ev_ok_sb] = mk_all[ok_solve]
                psi_rho_full[ev_ok_sb] = psi_rho_all[ok_solve]
                if clusters is None:
                    xvt = np.einsum("enf,ef->en", X_ev[ev_ok_sb], vt_ok)
                    uj_ok = np.where(bw[ev_ok_sb] > 0.0, u_sc[ev_ok_sb] * xvt, 0.0)

                    for k in range(K_grp):
                        g_m = grp_idxs[k]
                        if g_m.size == 0:
                            continue
                        sk_ok = s_k_all[ok_solve, k]
                        if not np.any(sk_ok > 0.0):
                            continue
                        gt1_ok = valid[ev_ok_sb][:, g_m] & (n_safe[ev_ok_sb][:, g_m] > 1.0)
                        mk_ok = np.maximum(np.sum(gt1_ok, axis=1).astype(np.float64), 1.0)
                        v_dot_abp = np.sum(vt_ok * abp_all[ok_solve, k, :], axis=1)
                        coef = (-sk_ok * v_dot_abp) / mk_ok
                        uj_ok[:, g_m] += np.where(gt1_ok, coef[:, None] * psi_rho_all[ok_solve][:, g_m], 0.0)

                    u_joint[ev_ok_sb] = uj_ok

    cluster_replicated = np.ones(E, dtype=bool)
    if clusters is None:
        H_sym_u = 0.5 * (H_raw + np.swapaxes(H_raw, 1, 2))
        eig_hu, U_hu = np.linalg.eigh(H_sym_u)
        d_max_u = np.max(eig_hu, axis=1)
        tol_rank_u = 1e-12 * np.maximum(d_max_u, 0.0)
        pos_hu = eig_hu > tol_rank_u[:, None]
        c_proj_u = np.einsum("efi,ef->ei", U_hu, c_ev)
        c_null2_u = np.sum(np.where(~pos_hu, c_proj_u * c_proj_u, 0.0), axis=1)
        c_norm2_u = np.maximum(np.sum(c_ev * c_ev, axis=1), 1e-30)

        BX = np.einsum("eij,enj->eni", B_all, X_ev)
        qform = np.sum(BX * X_ev, axis=2)
        h_raw = np.clip(bw * qform, 0.0, 1.0)
        h_cap = np.minimum(h_raw, 0.95)
        denom = np.maximum(1.0 - h_cap, 0.1)
        z_hc3 = np.where(bw > 0.0, u_joint / denom, 0.0)
        var_sand = np.maximum(np.sum(z_hc3 * z_hc3, axis=1), 1e-6 * model_var_raw)

        d_i = bw * xv * xv
        sum_d = np.sum(d_i, axis=1)
        sig_d = d_i > 1e-4 * np.maximum(sum_d[:, None], 1e-30)
        unit_lev = np.any(sig_d & (h_raw >= 1.0 - 1e-6), axis=1) | (np.sum(sig_d, axis=1) < 2)
        cluster_replicated = (
            (d_max_u > 1e-30)
            & np.isfinite(d_max_u)
            & (c_null2_u <= 1e-8 * c_norm2_u)
            & (~unit_lev)
        )

        act_d = d_i > 1e-30
        a_sq = np.where(act_d, 1.0 / (denom * denom), 0.0)
        k_ii = a_sq * d_i * np.maximum(1.0 - h_raw, 0.0)
        tr_k = np.sum(k_ii, axis=1)
        gBg = d_i * h_raw
        diag_corr = np.sum(k_ii * k_ii - (a_sq * a_sq) * (gBg * gBg), axis=1)
        gw = a_sq * bw * d_i
        g_sum = np.einsum("en,eni,enj->eij", gw, X_ev, X_ev)
        bg_mat = np.matmul(B_all, g_sum)
        tr_bg2 = np.einsum("eij,eji->e", bg_mat, bg_mat)
        tr_k2 = np.maximum(diag_corr + tr_bg2, 1e-30)
        max_df = np.maximum(n_valid_e.astype(np.float64) - ranks, 1.0)
        df_eff_raw = np.clip(np.where(tr_k > 1e-30, (tr_k * tr_k) / tr_k2, 1.0), 1.0, max_df)
        var_sand = np.where(cluster_replicated, var_sand, 1e12)
        df_eff = np.where(cluster_replicated, df_eff_raw, 1.0)
        n_clusters = N
    else:
        # Exact O(P F^2 + F^3) Full-Matrix Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
        # + Exact Contrast-Specific Independent-Cluster Replication Guard!
        cl_uniq, cl_inv = np.unique(clusters, return_inverse=True)
        P = len(cl_uniq)
        n_clusters = P

        H_sym = 0.5 * (H_raw + np.swapaxes(H_raw, 1, 2))
        eig_h, U_h = np.linalg.eigh(H_sym)
        d_max = np.max(eig_h, axis=1)
        tol_rank = 1e-12 * np.maximum(d_max, 0.0)
        pos_h = eig_h > tol_rank[:, None]
        c_proj = np.einsum("efi,ef->ei", U_h, c_ev)
        c_null2 = np.sum(np.where(~pos_h, c_proj * c_proj, 0.0), axis=1)
        c_norm2 = np.maximum(np.sum(c_ev * c_ev, axis=1), 1e-30)
        replicated = (d_max > 1e-30) & np.isfinite(d_max) & (c_null2 <= 1e-8 * c_norm2)

        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
        sq_h = np.where(pos_h, np.sqrt(np.maximum(eig_h, 0.0)), 0.0)
        B_half = np.einsum("efi,ei,eji->efj", U_h, inv_sq, U_h)
        H_half = np.einsum("efi,ei,eji->efj", U_h, sq_h, U_h)
        v_w = np.einsum("eij,ej->ei", B_half, c_ev)
        v_norm2 = np.sum(v_w * v_w, axis=1)
        replicated &= v_norm2 > 1e-30
        v_sb = np.where(sb_active_all[:, None], np.einsum("eij,ej->ei", H_half, v_tilde_full), v_w)

        sum_z2 = np.zeros(E, dtype=np.float64)
        tr_k = np.zeros(E, dtype=np.float64)
        sum_ab2 = np.zeros(E, dtype=np.float64)
        sum_ab_b2 = np.zeros(E, dtype=np.float64)
        n_active_cl = np.zeros(E, dtype=np.int64)
        n_cov_cl = np.zeros(E, dtype=np.int64)
        g_sum = np.zeros((E, F, F), dtype=np.float64)

        gt1_all = valid & (n_safe > 1.0)
        for p_idx in range(P):
            c_mask = np.where(cl_inv == p_idx)[0]
            w_p = bw[:, c_mask]
            X_p = X_ev[:, c_mask, :]
            has_cov = np.any(w_p > 0.0, axis=1)
            n_cov_cl += has_cov.astype(np.int64)

            M_p = np.einsum("em,emi,emj->eij", w_p, X_p, X_p)
            g_p = np.einsum("em,emi->ei", np.where(w_p > 0.0, u_sc[:, c_mask], 0.0), X_p)
            if np.any(sb_active_all):
                grp_p = grp_inv[c_mask]
                psi_p = np.where(gt1_all[:, c_mask], psi_rho_full[:, c_mask], 0.0)
                for k_idx in range(K_grp):
                    in_gk = grp_p == k_idx
                    if not np.any(in_gk):
                        continue
                    cl_psi_k = np.sum(psi_p[:, in_gk], axis=1)
                    sk_k = s_k_full[:, k_idx]
                    mk_k = mk_full[:, k_idx]
                    fac = np.where(sb_active_all & (sk_k > 0.0) & (mk_k >= 2.0), -(sk_k / np.maximum(mk_k, 1.0)) * cl_psi_k, 0.0)
                    g_p = g_p + fac[:, None] * abp_full[:, k_idx, :]

            bg_p = np.einsum("eij,ej->ei", B_half, g_p)
            S_p = np.matmul(np.matmul(B_half, M_p), B_half)
            S_p = 0.5 * (S_p + np.swapaxes(S_p, 1, 2))
            lam_p, Q_p = np.linalg.eigh(S_p)

            vt = np.einsum("efi,ef->ei", Q_p, v_w)
            vsb_t = np.einsum("efi,ef->ei", Q_p, v_sb)
            bg_t = np.einsum("efi,ef->ei", Q_p, bg_p)

            is_unit = lam_p >= 1.0 - 1e-6
            proj_unit_sq = np.sum(np.where(is_unit, vt * vt, 0.0), axis=1)
            replicated &= (~has_cov) | (proj_unit_sq <= 1e-8 * v_norm2)
            cl_info = np.sum(np.maximum(lam_p, 0.0) * (vt * vt), axis=1)
            n_active_cl += (has_cov & (cl_info > 1e-30 * v_norm2)).astype(np.int64)

            lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            d_sb = np.where(is_unit, np.where(sb_active_all[:, None], 1.0, 0.0), inv_s)
            s_p = np.where(has_cov, np.sum(d_sb * vsb_t * bg_t, axis=1), 0.0)
            sum_z2 += s_p * s_p

            a_t = np.where(has_cov[:, None], inv_s * vt, 0.0)
            b_t = lj * a_t
            ab = np.sum(a_t * b_t, axis=1)
            b2 = np.sum(b_t * b_t, axis=1)
            tr_k += ab - b2
            sum_ab2 += ab * ab
            sum_ab_b2 += ab * b2
            b_p = np.einsum("efi,ei->ef", Q_p, b_t)
            g_sum += np.einsum("ei,ej->eij", b_p, b_p)

        g_frob2 = np.sum(g_sum * g_sum, axis=(1, 2))
        tr_k2 = np.maximum(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
        df_raw = np.where((tr_k > 1e-30) & (tr_k2 > 1e-30), (tr_k * tr_k) / np.maximum(tr_k2, 1e-30), 0.0)

        cluster_replicated = replicated & (n_cov_cl >= 2) & (n_active_cl >= 2) & (df_raw >= 1.0 - 1e-5)
        var_sand = np.where(
            cluster_replicated,
            np.maximum(sum_z2, 1e-6 * model_var_raw),
            1e12,
        )
        max_df = np.maximum(n_cov_cl.astype(np.float64) - 1.0, 1.0)
        df_eff = np.where(cluster_replicated, np.clip(df_raw, 1.0, max_df), 1.0)

    if firth_separation_guard and np.any(is_separated):
        sep_ok = is_separated & valid_event & cluster_replicated
        var_sand[sep_ok] = np.maximum(var_sand[sep_ok], model_var_raw[sep_ok])

    testable = valid_event & cluster_replicated

    # Step 5: Exact Smyth (2004) digamma/trigamma EB variance moderation
    ratio_sm = np.clip(var_sand / np.maximum(model_var_raw, 1e-18), 1e-4, 1e4)
    fit_eb = testable & (~is_separated)
    if int(np.sum(fit_eb)) < 2:
        fit_eb = testable

    var_final = var_sand.copy()
    df_post = df_eff.copy()
    med_df_val = float(np.median(df_eff[testable])) if int(np.sum(testable)) > 0 else 1.0
    if eb_small_n_threshold > 0.0 and int(np.sum(testable)) > 1 and med_df_val < eb_small_n_threshold:
        if clusters is None:
            d0, prior_ratio, d0_inf = _smyth_eb_fit_py(ratio_sm[fit_eb], df_eff[fit_eb], 0.01, 100.0)
            if d0_inf:
                var_final[testable] = prior_ratio * model_var_raw[testable]
                df_post[testable] = df_eff[testable] + 50.0
            else:
                post_ratio = (df_eff[testable] * ratio_sm[testable] + d0 * prior_ratio) / (df_eff[testable] + d0)
                var_final[testable] = post_ratio * model_var_raw[testable]
                df_post[testable] = df_eff[testable] + min(d0, 50.0)
        else:
            # Coverage/information-trended Smyth EB for clustered BB + conservative prior df cap (CARB-R2-01)
            info_x = -np.log(np.maximum(model_var_raw, 1e-18))
            log_r = np.log(ratio_sm)
            fit_idx = np.flatnonzero(fit_eb)
            global_med_lr = float(np.median(log_r[fit_idx]))
            trend_shift = np.zeros(E, dtype=np.float64)
            n_bins_eb = min(10, max(1, fit_idx.size // 25))
            if n_bins_eb > 1:
                qs = np.quantile(info_x[fit_idx], np.linspace(0.0, 1.0, n_bins_eb + 1))
                qs[0] -= 1e-6
                qs[-1] += 1e-6
                first_med = None
                last_med = global_med_lr
                for b_idx in range(n_bins_eb):
                    bm = fit_eb & (info_x >= qs[b_idx]) & (info_x <= qs[b_idx + 1])
                    if np.any(bm):
                        b_med = float(np.median(log_r[bm]))
                        if first_med is None:
                            first_med = b_med
                        last_med = b_med
                        in_b = (info_x >= qs[b_idx]) & (info_x <= qs[b_idx + 1])
                        trend_shift[in_b] = b_med - global_med_lr
                if first_med is not None:
                    trend_shift[info_x < qs[0]] = first_med - global_med_lr
                trend_shift[info_x > qs[-1]] = last_med - global_med_lr

            ratio_detrend = np.clip(ratio_sm * np.exp(-trend_shift), 1e-4, 1e4)
            d0, s0_base, d0_inf = _smyth_eb_fit_py(ratio_detrend[fit_eb], df_eff[fit_eb], 0.25, 100.0)
            d0_cap = min(20.0, 2.0 * max(med_df_val, 1.0))
            d0_use = d0_cap if d0_inf else min(d0, d0_cap)
            prior_e = np.clip(s0_base * np.exp(trend_shift[testable]), 0.25, 1e4)
            post_ratio = (df_eff[testable] * ratio_sm[testable] + d0_use * prior_e) / (df_eff[testable] + d0_use)
            var_final[testable] = post_ratio * model_var_raw[testable]
            df_post[testable] = df_eff[testable] + d0_use

        if firth_separation_guard and np.any(is_separated & testable):
            st = is_separated & testable
            var_final[st] = np.maximum(var_final[st], model_var_raw[st])

    delta_logit = np.where(valid_event, np.sum(beta * c_ev, axis=1), 0.0)
    beta_out = np.where(valid_event[:, None], np.einsum("eij,ej->ei", transforms, beta) / col_scales, 0.0)
    beta_out -= intercepts * np.sum(shifts * beta_out, axis=1, keepdims=True)
    for e, null in nullspaces.items():
        beta_out[e] -= null @ (null.T @ beta_out[e])
    se_model_logit = np.where(valid_event, np.sqrt(np.maximum(model_var_raw, 1e-18)), 1e6)
    se_logit = np.where(testable, np.sqrt(np.maximum(var_final, 1e-18)), 1e6)
    df_out = np.where(testable, df_post, 1.0)
    t_stat = np.where(testable, delta_logit / np.maximum(se_logit, 1e-12), 0.0)
    p_raw = np.where(testable, np.clip(2.0 * _pure_student_sf_pos(np.abs(t_stat), df_out), 0.0, 1.0), 1.0)

    delta_logit *= contrast_units
    se_logit[testable] *= contrast_units[testable]
    se_model_logit[valid_event] *= contrast_units[valid_event]
    psi_ctrl, psi_case, delta_psi = _compute_marginal_psi(beta_out, X_orig, contrast_orig, valid, arm_coordinates=arm_coordinates)
    _restore_bb_origin(beta_out, arm_coordinates[0], arm_coordinates[1], origin, constant, valid)

    for output in (beta_out, delta_logit, se_logit, se_model_logit, t_stat, df_out, p_raw,
                   psi_ctrl, psi_case, delta_psi, psi, rho_mat, rho_group):
        output[impossible] = np.nan
    converged[impossible] = False

    return {
        "beta": beta_out,
        "delta_logit": delta_logit,
        "se_logit": se_logit,
        "se_model_logit": se_model_logit,
        "t_stat": t_stat,
        "df_eff": df_out,
        "p_raw": p_raw,
        "psi_ctrl": psi_ctrl,
        "psi_case": psi_case,
        "delta_psi": delta_psi,
        "psi": psi,
        "rho_mat": rho_mat,
        "rho_group": rho_group,
        "sample_weights": sample_w,
        "n_valid": n_valid_e,
        "testable": testable,
        "valid_event": valid_event,
        "converged": converged,
        "n_iter": n_iter_arr,
        "n_clusters": np.array([n_clusters], dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# 4. Two-Stage stageR-Style Gene-Level DTU Aggregation
# ---------------------------------------------------------------------------

def stage_r_gene_dtu(
    p_event: np.ndarray,
    gene_ids: np.ndarray | list[str],
    alpha: float = 0.05,
    method: str = "generic",
    *,
    _pre_factored: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Two-stage stageR-style gene-level DTU aggregation (Van den Berge et al. 2017).

    Stage 1 (Screening): Simes omnibus p-value per gene -> BH FDR at level `alpha`.
    Stage 2 (Confirmation): Within each screened gene, Shaffer-modified Holm confirmation
      at overall FDR-adjusted threshold alpha_OFDR = alpha * (R / G).
    The default generic rule assumes one false null after screening. For an
    exhaustive set of transcript proportions, method="dtu" assumes at least
    two false nulls. Its ordered multipliers start with three copies of m-2,
    then decrease to one. Two transcripts are both confirmed after screening.
    """
    if method not in ("generic", "dtu"):
        raise ValueError("method must be 'generic' or 'dtu'.")
    raw_p = np.asarray(p_event, dtype=np.float64)
    finite = np.isfinite(raw_p)
    if np.any(finite & ((raw_p < 0) | (raw_p > 1))):
        raise ValueError("Finite event p-values must be in [0, 1].")
    p = np.where(finite, raw_p, np.nan)
    if _pre_factored is not None:
        uniq_genes, inv = _pre_factored
    else:
        uniq_genes, inv = factor_ids(gene_ids, "gene_ids")
    E = len(p)
    if len(inv) != E:
        raise ValueError("gene_ids must have one identifier per event.")

    if E == 0:
        return {
            "gene_ids_unique": uniq_genes,
            "p_gene_screen": np.zeros(0, dtype=np.float64),
            "q_gene_screen": np.zeros(0, dtype=np.float64),
            "gene_significant": np.zeros(0, dtype=bool),
            "n_genes_screened": 0,
            "alpha_ofdr": 0.0,
            "p_event_confirm": np.zeros(0, dtype=np.float64),
            "event_confirmed": np.zeros(0, dtype=bool),
        }

    G = len(uniq_genes)
    if method == "dtu":
        n_tot_g = np.bincount(inv, minlength=G)
        n_fin_g = np.bincount(inv[finite], minlength=G)
        if np.any((n_fin_g != n_tot_g) | (n_fin_g < 2)):
            raise ValueError("DTU confirmation requires a complete composition of at least two transcripts.")

    p_gene_screen = np.ones(G, dtype=np.float64)
    fin_idx = np.flatnonzero(finite)
    if fin_idx.size > 0:
        inv_f = inv[fin_idx]
        p_f = p[fin_idx]
        ord_f = np.lexsort((p_f, inv_f))
        inv_s = inv_f[ord_f]
        p_s = p_f[ord_f]
        starts = np.concatenate([np.zeros(1, dtype=np.int64), np.flatnonzero(np.diff(inv_s)) + 1])
        g_present = inv_s[starts]
        ends = np.concatenate([starts[1:], np.array([inv_s.size], dtype=np.int64)])
        mg_present = ends - starts
        ranks = (np.arange(inv_s.size, dtype=np.float64) - np.repeat(starts, mg_present)) + 1.0
        simes_vals = p_s * (np.repeat(mg_present.astype(np.float64), mg_present) / ranks)
        p_gene_screen[g_present] = np.clip(np.minimum.reduceat(simes_vals, starts), 0.0, 1.0)
    else:
        ord_f = np.empty(0, dtype=np.int64)
        starts = np.empty(0, dtype=np.int64)
        ends = np.empty(0, dtype=np.int64)
        g_present = np.empty(0, dtype=np.int64)

    q_gene_screen = bh_adjust(p_gene_screen)
    gene_sig = q_gene_screen <= alpha
    R = int(np.sum(gene_sig))
    alpha_ofdr = float(alpha * R / max(G, 1))

    p_event_confirm = np.ones(E, dtype=np.float64)
    event_confirmed = np.zeros(E, dtype=bool)

    if R > 0 and fin_idx.size > 0:
        g_to_pos = np.full(G, -1, dtype=np.int64)
        g_to_pos[g_present] = np.arange(g_present.size, dtype=np.int64)
        ev_sorted = fin_idx[ord_f]
        for g_idx in np.flatnonzero(gene_sig):
            pos = int(g_to_pos[g_idx])
            if pos < 0:
                continue
            st = int(starts[pos])
            en = int(ends[pos])
            mg = en - st
            if mg == 0:
                continue
            ev_g = ev_sorted[st:en]
            ps = p_s[st:en]
            if mg == 1:
                p_event_confirm[ev_g[0]] = float(ps[0])
                event_confirmed[ev_g[0]] = bool(ps[0] <= alpha_ofdr)
                continue
            mult = np.empty(mg, dtype=np.float64)
            mult[0] = float(mg - 1)
            mult[1:] = np.arange(mg - 1, 0, -1, dtype=np.float64)
            if method == "dtu":
                mult = np.minimum(mult, mg - 2)
            adj = np.minimum(1.0, np.maximum.accumulate(ps * mult))
            p_event_confirm[ev_g] = adj
            event_confirmed[ev_g] = adj <= alpha_ofdr

    return {
        "gene_ids_unique": uniq_genes,
        "p_gene_screen": p_gene_screen,
        "q_gene_screen": q_gene_screen,
        "gene_significant": gene_sig,
        "n_genes_screened": R,
        "alpha_ofdr": alpha_ofdr,
        "p_event_confirm": p_event_confirm,
        "event_confirmed": event_confirmed,
    }


# ---------------------------------------------------------------------------
# 5. Rare Aberrant Splicing Driver Detector (SF3B1 / U2AF1-like 5-15% Spikes)
# ---------------------------------------------------------------------------

def detect_aberrant_splicing_drivers(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    delta_psi_robust: np.ndarray | None = None,
    alpha_fdr: float = 0.05,
    min_coverage: int = 5,
    min_delta_psi_spike: float = 0.25,
    valid_event: np.ndarray | None = None,
    clusters=None,
) -> dict[str, np.ndarray]:
    """Detect rare 5-15% recurrent aberrant splicing spikes (SF3B1 / U2AF1-like) in cases vs controls."""
    K_mat = np.asarray(k_inc, dtype=np.float64)
    N_mat = np.asarray(n_tot, dtype=np.float64)
    case_m, ctrl_m = validate_driver_masks(case_mask, ctrl_mask, K_mat.shape[1])
    E = K_mat.shape[0]

    complete = np.all(np.isfinite(K_mat) & np.isfinite(N_mat) & (K_mat >= 0) & (K_mat <= N_mat), axis=1)
    if valid_event is not None:
        complete &= np.asarray(valid_event, dtype=bool)
    paired = []
    if clusters is not None:
        from ..inference import _donor_arms
        units, case_m, paired = _donor_arms(clusters, case_m, ctrl_m)
        ctrl_m = ~case_m
        K_mat = np.stack([K_mat[:, rows].sum(axis=1) for rows in units], axis=1)
        N_mat = np.stack([N_mat[:, rows].sum(axis=1) for rows in units], axis=1)
    in_cohort = case_m | ctrl_m
    valid = complete[:, None] & (N_mat >= float(min_coverage)) & in_cohort[None, :]
    n_safe = np.where(valid, N_mat, 1.0)
    k_safe = np.where(valid, np.clip(K_mat, 0.0, n_safe), 0.0)
    psi_obs = np.where(valid, k_safe / n_safe, np.nan)

    has_any = np.any(valid, axis=1)
    base_med = np.full(E, 0.5, dtype=np.float64)
    base_mad = np.full(E, 0.05, dtype=np.float64)
    if np.any(has_any):
        any_idx = np.flatnonzero(has_any)
        all_v = np.all(valid[any_idx], axis=1)
        if np.any(all_v):
            idx_full = any_idx[all_v]
            pf = psi_obs[idx_full]
            mf = np.median(pf, axis=1)
            base_med[idx_full] = mf
            base_mad[idx_full] = 1.4826 * np.median(np.abs(pf - mf[:, None]), axis=1)
        if not np.all(all_v):
            idx_part = any_idx[~all_v]
            pp_sub = psi_obs[idx_part]
            mp = np.nanmedian(pp_sub, axis=1)
            base_med[idx_part] = mp
            base_mad[idx_part] = 1.4826 * np.nanmedian(np.abs(pp_sub - mp[:, None]), axis=1)

    margin = np.maximum(min_delta_psi_spike, 3.0 * base_mad)
    thresh_up = base_med + margin
    thresh_dn = base_med - margin

    p_ref = np.clip(base_med[:, None], 0.02, 0.98)
    bin_sd = np.sqrt(n_safe * p_ref * (1.0 - p_ref))
    z_bin_ok = np.abs(k_safe - n_safe * base_med[:, None]) > 3.0 * bin_sd

    up_spike = valid & z_bin_ok & (k_safe / n_safe > thresh_up[:, None])
    dn_spike = valid & z_bin_ok & (k_safe / n_safe < thresh_dn[:, None])

    valid_case = valid & case_m[None, :]
    valid_ctrl = valid & ctrl_m[None, :]
    n_case_e = np.sum(valid_case, axis=1)
    n_ctrl_e = np.sum(valid_ctrl, axis=1)

    k_up_case = np.sum(up_spike & case_m[None, :], axis=1)
    k_up_ctrl = np.sum(up_spike & ctrl_m[None, :], axis=1)
    k_dn_case = np.sum(dn_spike & case_m[None, :], axis=1)
    k_dn_ctrl = np.sum(dn_spike & ctrl_m[None, :], axis=1)

    psi_zero = np.where(valid, k_safe / n_safe, 0.0)
    mean_case = np.sum(np.where(valid_case, psi_zero, 0.0), axis=1) / np.maximum(n_case_e.astype(np.float64), 1.0)
    mean_ctrl = np.sum(np.where(valid_ctrl, psi_zero, 0.0), axis=1) / np.maximum(n_ctrl_e.astype(np.float64), 1.0)
    raw_delta_psi = np.where((n_case_e > 0) & (n_ctrl_e > 0), mean_case - mean_ctrl, 0.0)
    if delta_psi_robust is not None:
        delta_psi_robust = np.asarray(delta_psi_robust, dtype=np.float64)
        if delta_psi_robust.shape == (len(raw_delta_psi), 1):
            delta_psi_robust = delta_psi_robust[:, 0]
        if delta_psi_robust.shape != raw_delta_psi.shape:
            raise ValueError("delta_psi_robust must have shape (E,) or (E, 1).")
    delta_psi_gap = (
        np.abs(raw_delta_psi) - np.abs(np.asarray(delta_psi_robust, dtype=np.float64))
        if delta_psi_robust is not None
        else np.zeros(E, dtype=np.float64)
    )

    p_up = np.ones(E, dtype=np.float64)
    p_dn = np.ones(E, dtype=np.float64)

    from ..native_backend import has_core_symbol, hypergeom_sf_native
    use_native_hg = has_core_symbol("quickmaffs_hypergeom_sf_f64")

    cand_up = np.where(
        (k_up_case >= 3) & (n_case_e >= 5) & (n_ctrl_e >= 5)
        & (k_up_case * np.maximum(n_ctrl_e, 1) > k_up_ctrl * np.maximum(n_case_e, 1))
    )[0]
    if len(cand_up) > 0:
        if use_native_hg:
            p_up[cand_up] = hypergeom_sf_native(
                k_up_case[cand_up],
                n_case_e[cand_up] - k_up_case[cand_up],
                k_up_ctrl[cand_up],
                n_ctrl_e[cand_up] - k_up_ctrl[cand_up],
            )
        else:
            for e in cand_up:
                nc = int(n_case_e[e])
                nn = int(n_ctrl_e[e])
                kc = int(k_up_case[e])
                kn = int(k_up_ctrl[e])
                p_up[e] = _fisher_exact_greater_pure(kc, nc - kc, kn, nn - kn)

    cand_dn = np.where(
        (k_dn_case >= 3) & (n_case_e >= 5) & (n_ctrl_e >= 5)
        & (k_dn_case * np.maximum(n_ctrl_e, 1) > k_dn_ctrl * np.maximum(n_case_e, 1))
    )[0]
    if len(cand_dn) > 0:
        if use_native_hg:
            p_dn[cand_dn] = hypergeom_sf_native(
                k_dn_case[cand_dn],
                n_case_e[cand_dn] - k_dn_case[cand_dn],
                k_dn_ctrl[cand_dn],
                n_ctrl_e[cand_dn] - k_dn_ctrl[cand_dn],
            )
        else:
            for e in cand_dn:
                nc = int(n_case_e[e])
                nn = int(n_ctrl_e[e])
                kc = int(k_dn_case[e])
                kn = int(k_dn_ctrl[e])
                p_dn[e] = _fisher_exact_greater_pure(kc, nc - kc, kn, nn - kn)

    if paired:
        from ..inference import _paired_tail
        for candidates, spikes, p in ((cand_up, up_spike, p_up), (cand_dn, dn_spike, p_dn)):
            for e in candidates:
                p[e] = _paired_tail(spikes[e], valid[e], case_m, paired)
    use_up = p_up <= p_dn
    tail_p = np.minimum(1.0, 2.0 * np.minimum(p_up, p_dn))
    tail_p[~complete] = np.nan
    tail_q = bh_adjust(tail_p)

    k_best_case = np.where(use_up, k_up_case, k_dn_case)
    k_best_ctrl = np.where(use_up, k_up_ctrl, k_dn_ctrl)
    tail_frac_case = k_best_case / np.maximum(n_case_e.astype(np.float64), 1.0)
    tail_frac_ctrl = k_best_ctrl / np.maximum(n_ctrl_e.astype(np.float64), 1.0)
    direction = np.where(use_up, 1, -1)

    aberrant_flag = (tail_q <= alpha_fdr) & (tail_frac_case >= 0.03) & (k_best_case >= 3)

    return {
        "raw_delta_psi": raw_delta_psi,
        "delta_psi_gap": delta_psi_gap,
        "tail_frac_case": tail_frac_case,
        "tail_frac_ctrl": tail_frac_ctrl,
        "tail_count_case": k_best_case,
        "tail_count_ctrl": k_best_ctrl,
        "direction": direction,
        "tail_p": tail_p,
        "tail_q": tail_q,
        "aberrant_driver": aberrant_flag,
    }


# ---------------------------------------------------------------------------
# 6. Wave 1A: Beta-Binomial Quasi-Deviance LRT + Trended Robust EB (QL-BB-HC2)
# ---------------------------------------------------------------------------

_BB_QL_BOUND_LIBS: dict[int, object] = {}
_BB_QL_BD_BOUND_LIBS: dict[int, object] = {}
_BB_COND_HYP_BOUND_LIBS: dict[int, object] = {}
_CM_NULL_MOM_BOUND_LIBS: dict[int, object] = {}

_GL6_X_BB = np.array(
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
_GL6_W_BB = np.array(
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


def _get_bb_ql_profile_fn(backend: str = "auto"):
    """Return bound ctypes `quickmaffs_bb_ql_profile_f64` function or None."""
    if backend in ("python", "numpy"):
        return None
    from .. import splicing_backend as _sb

    lib = _sb._load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_bb_ql_profile_f64"):
        if backend == "native":
            raise RuntimeError(
                "libquickmaffs_splicing.so does not export quickmaffs_bb_ql_profile_f64; "
                "recompile native/quickmaffs_splicing.cpp."
            )
        return None
    key = id(lib)
    fn = _BB_QL_BOUND_LIBS.get(key)
    if fn is not None:
        return fn
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    fn = lib.quickmaffs_bb_ql_profile_f64
    fn.argtypes = [
        c_f64_p,  # k_ptr
        c_f64_p,  # n_ptr
        c_f64_p,  # q_full_ptr
        c_f64_p,  # q_null_ptr
        c_f64_p,  # phi_ptr
        c_u8_p,   # bmask_null_ptr
        c_u8_p,   # bmask_full_ptr
        c_u8_p,   # csep_ptr
        c_i32_p,  # cluster_ptr
        ctypes.c_size_t,  # e_count
        ctypes.c_size_t,  # m
        ctypes.c_size_t,  # f
        ctypes.c_size_t,  # p_clusters
        ctypes.c_int,     # phi_2d
        ctypes.c_int,     # max_iter
        ctypes.c_double,  # tol
        ctypes.c_int,     # compute_hc2
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_dev_null
        c_f64_p,  # out_dev_full
        c_f64_p,  # out_psi_null
        c_f64_p,  # out_psi_full
        c_f64_p,  # out_gamma_full
        c_f64_p,  # out_null_score
        c_f64_p,  # out_hat_full
        c_f64_p,  # out_pear_full
        c_f64_p,  # out_bin_floor
        c_f64_p,  # out_r_hc2_null
        c_f64_p,  # out_df_hc2_null
        c_f64_p,  # out_v_model_null
        c_f64_p,  # out_cluster_scores
        c_u8_p,   # out_cluster_rep
        c_f64_p,  # out_csep_s2_cl
        c_f64_p,  # out_csep_df_cl
        c_u8_p,   # out_conv_null
        c_u8_p,   # out_conv_full
    ]
    fn.restype = ctypes.c_int
    _BB_QL_BOUND_LIBS[key] = fn
    return fn


def _get_bb_ql_boundaries_fn(backend: str = "auto"):
    """Return bound ctypes `quickmaffs_bb_ql_boundaries_f64` function or None."""
    if backend in ("python", "numpy"):
        return None
    from .. import splicing_backend as _sb

    lib = _sb._load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_bb_ql_boundaries_f64"):
        return None
    key = id(lib)
    fn = _BB_QL_BD_BOUND_LIBS.get(key)
    if fn is not None:
        return fn
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    fn = lib.quickmaffs_bb_ql_boundaries_f64
    fn.argtypes = [
        c_i8_p,           # sign_pats_ptr
        c_f64_p,          # q_full_ptr
        c_f64_p,          # q_null_ptr
        ctypes.c_size_t,  # n_pats
        ctypes.c_size_t,  # m
        ctypes.c_size_t,  # f
        ctypes.c_size_t,  # n_threads
        c_u8_p,           # out_bmask_null
        c_u8_p,           # out_bmask_full
        c_f64_p,          # out_df_resid
        c_u8_p,           # out_csep
    ]
    fn.restype = ctypes.c_int
    _BB_QL_BD_BOUND_LIBS[key] = fn
    return fn


def _get_bb_cond_tail_hypergeom_fn(backend: str = "auto"):
    """Return bound ctypes `quickmaffs_bb_cond_tail_hypergeom_f64` function or None."""
    if backend in ("python", "numpy"):
        return None
    from .. import splicing_backend as _sb

    lib = _sb._load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_bb_cond_tail_hypergeom_f64"):
        if backend == "native":
            raise RuntimeError(
                "libquickmaffs_splicing.so does not export quickmaffs_bb_cond_tail_hypergeom_f64; "
                "recompile native/quickmaffs_splicing.cpp."
            )
        return None
    key = id(lib)
    fn = _BB_COND_HYP_BOUND_LIBS.get(key)
    if fn is not None:
        return fn
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    fn = lib.quickmaffs_bb_cond_tail_hypergeom_f64
    fn.argtypes = [
        c_i64_p,  # s1_ptr
        c_i64_p,  # s_tot_ptr
        c_i64_p,  # n1_ptr
        c_i64_p,  # n0_ptr
        c_f64_p,  # q0_ptr
        c_f64_p,  # tau_ptr
        ctypes.c_size_t,  # n_events
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_p_bb_cond
    ]
    fn.restype = ctypes.c_int
    _BB_COND_HYP_BOUND_LIBS[key] = fn
    return fn


def _get_cm_null_moments_fn(backend: str = "auto"):
    """Return bound ctypes `quickmaffs_splicing_ql_cm_null_moments_f64` function or None."""
    if backend in ("python", "numpy"):
        return None
    from .. import splicing_backend as _sb

    lib = _sb._load_lib("native" if backend == "auto" else backend)
    if lib is None or not hasattr(lib, "quickmaffs_splicing_ql_cm_null_moments_f64"):
        if backend == "native":
            raise RuntimeError(
                "libquickmaffs_splicing.so does not export quickmaffs_splicing_ql_cm_null_moments_f64; "
                "recompile native/quickmaffs_splicing.cpp."
            )
        return None
    key = id(lib)
    fn = _CM_NULL_MOM_BOUND_LIBS.get(key)
    if fn is not None:
        return fn
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    fn = lib.quickmaffs_splicing_ql_cm_null_moments_f64
    fn.argtypes = [
        c_f64_p,  # y_ptr
        c_f64_p,  # n_cl_ptr
        c_i64_p,  # cl_offsets_ptr
        c_f64_p,  # q_null_ptr
        c_f64_p,  # phi_ptr
        ctypes.c_size_t,  # n_cl
        ctypes.c_size_t,  # e_rows
        ctypes.c_size_t,  # m
        ctypes.c_size_t,  # f0
        ctypes.c_int,     # phi_2d
        ctypes.c_int,     # max_iter
        ctypes.c_double,  # tol
        ctypes.c_size_t,  # n_threads
        c_f64_p,  # out_cl_v0_mean
        c_f64_p,  # out_cl_phi_num
        c_f64_p,  # out_cl_phi_den
        c_u8_p,   # out_cl_has_bd
        c_u8_p,   # out_cl_conv
        c_f64_p,  # out_cl_bin_floor
        c_f64_p,  # out_j_pi_null
        c_f64_p,  # out_j_sample_scores
    ]
    fn.restype = ctypes.c_int
    _CM_NULL_MOM_BOUND_LIBS[key] = fn
    return fn


def _bb_ql_softplus_arr(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return np.where(x_arr > 0.0, x_arr + np.log1p(np.exp(-np.abs(x_arr))), np.log1p(np.exp(-np.abs(x_arr))))


def _bb_ql_expit_pair_arr(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ec = np.clip(np.asarray(eta, dtype=np.float64), -500.0, 500.0)
    pos = ec >= 0.0
    p = np.empty_like(ec)
    q = np.empty_like(ec)
    if np.any(pos):
        e = np.exp(-ec[pos])
        inv = 1.0 / (1.0 + e)
        p[pos] = inv
        q[pos] = e * inv
    neg = ~pos
    if np.any(neg):
        e = np.exp(ec[neg])
        inv = 1.0 / (1.0 + e)
        p[neg] = e * inv
        q[neg] = inv
    return p, q


def _bb_ql_nb_half_dev_scalar(
    y: float,
    n: float,
    eta_s: float,
    prob: float,
    diff_s: float,
    phi_eff: float,
) -> float:
    if diff_s == 0.0:
        return 0.0
    mu = n * prob
    sp_neg = (-eta_s + math.log1p(math.exp(eta_s))) if (-eta_s > 0.0) else math.log1p(math.exp(-eta_s))
    log_m = math.log(n) - sp_neg

    if y <= 0.0:
        log_pm = math.log(phi_eff) + log_m
        if log_pm < -9.21:
            t = phi_eff * mu
            res = 2.0 * mu * (1.0 + t * (-0.5 + t * ((1.0 / 3.0) + t * (-0.25 + 0.2 * t))))
        elif log_pm > 500.0:
            res = 2.0 * log_pm / phi_eff
        else:
            res = 2.0 * math.log1p(phi_eff * mu) / phi_eff
        return res if (math.isnan(res) or res > 0.0) else 0.0

    abs_d = abs(diff_s)
    min_ym = y if y < mu else mu
    if mu > 0.0 and abs_d <= 0.1 * min_ym:
        two_log_abs_d = 2.0 * math.log(abs_d)
        log_phi = math.log(phi_eff)
        acc = 0.0
        for q_i in range(6):
            gx = float(_GL6_X_BB[q_i])
            gw = float(_GL6_W_BB[q_i])
            ms = mu + gx * diff_s
            log_ms = math.log(ms)
            lp_ms = log_phi + log_ms
            log_1p_pm = (lp_ms + math.log1p(math.exp(-lp_ms))) if lp_ms > 0.0 else math.log1p(math.exp(lp_ms))
            lt = max(-745.0, min(709.0, two_log_abs_d - log_ms - log_1p_pm))
            acc += gw * (math.exp(lt) * (1.0 - gx))
        res = 2.0 * acc
        return res if (math.isnan(res) or res > 0.0) else 0.0

    log_y = math.log(y)
    lp = math.log(phi_eff)
    ly_p = lp + log_y
    lm_p = lp + log_m
    log_1py = (ly_p + math.log1p(math.exp(-ly_p))) if ly_p > 0.0 else math.log1p(math.exp(ly_p))
    log_1pm = (lm_p + math.log1p(math.exp(-lm_p))) if lm_p > 0.0 else math.log1p(math.exp(lm_p))
    log_abs_d = math.log(abs_d)
    sgn_d = 1.0 if diff_s > 0.0 else -1.0

    log_abs_t1 = log_abs_d - log_m - log_1py
    if log_abs_t1 < -40.0:
        log_prod = log_y + log_abs_t1
        term_a = 0.0 if log_prod < -745.0 else (sgn_d * math.exp(max(-745.0, min(709.0, log_prod))))
    elif log_abs_t1 < -2.3:
        t1_val = sgn_d * math.exp(max(-745.0, min(0.0, log_abs_t1)))
        term_a = y * math.log1p(t1_val)
    else:
        term_a = y * ((log_y - log_m) + (log_1pm - log_1py))

    log_abs_u = lp + log_abs_d - log_1pm
    if log_abs_u < -9.21:
        u_val = 0.0 if log_abs_u < -40.0 else (sgn_d * math.exp(max(-745.0, min(0.0, log_abs_u))))
        denom_inv = math.exp(-log_1pm)
        term_b = (diff_s * denom_inv) * (
            1.0 + u_val * (-0.5 + u_val * ((1.0 / 3.0) + u_val * (-0.25 + 0.2 * u_val)))
        )
    else:
        term_b = (log_1py - log_1pm) / phi_eff
    res = 2.0 * (term_a - term_b)
    return res if (math.isnan(res) or res > 0.0) else 0.0


def _bb_ql_pair_nb_dev_vec(
    k: np.ndarray,
    n: np.ndarray,
    eta: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """Exact cancellation-free paired-isoform Quasi-NB-Binomial deviance (mirrors C++ branch-for-branch)."""
    m = k.size
    out = np.empty(m, dtype=np.float64)
    for i in range(m):
        ki = float(k[i])
        ni = float(n[i])
        ei = float(eta[i])
        phii = float(phi[i])
        if math.isnan(ki) or math.isnan(ni) or math.isnan(ei) or math.isnan(phii) or not (ni > 0.0):
            out[i] = math.nan
            continue
        ec = max(-500.0, min(500.0, ei))
        if ec >= 0.0:
            ex = math.exp(-ec)
            inv = 1.0 / (1.0 + ex)
            p = inv
            q = ex * inv
        else:
            ex = math.exp(ec)
            inv = 1.0 / (1.0 + ex)
            p = ex * inv
            q = inv
        phi_eff = (phii * ((ni - 1.0) / ni)) if (ni > 1.0 and phii > 0.0) else 0.0
        m_k = ni - ki
        diff = ki * q - m_k * p
        if phi_eff <= 0.0:
            sp_p = (ec + math.log1p(math.exp(-ec))) if ec > 0.0 else math.log1p(math.exp(ec))
            sp_n = (-ec + math.log1p(math.exp(ec))) if (-ec > 0.0) else math.log1p(math.exp(-ec))
            if ki <= 0.0:
                out[i] = 2.0 * ni * sp_p
                continue
            if m_k <= 0.0:
                out[i] = 2.0 * ni * sp_n
                continue
            if diff == 0.0:
                out[i] = 0.0
                continue
            mu1 = ni * p
            mu2 = ni * q
            abs_d = abs(diff)
            min_c = min(min(ki, mu1), min(m_k, mu2))
            if min_c > 0.0 and abs_d <= 0.1 * min_c:
                num_log = math.log(ni) + 2.0 * math.log(abs_d)
                acc = 0.0
                for q_i in range(6):
                    gx = float(_GL6_X_BB[q_i])
                    gw = float(_GL6_W_BB[q_i])
                    s1 = mu1 + gx * diff
                    s2 = mu2 - gx * diff
                    lt = max(-745.0, min(709.0, num_log - math.log(s1) - math.log(s2)))
                    acc += gw * (math.exp(lt) * (1.0 - gx))
                res = 2.0 * acc
            else:
                log_ni = math.log(ni)
                if ki <= m_k:
                    t_maj = (
                        (m_k * math.log1p(-diff / mu2))
                        if (abs_d < 0.5 * mu2)
                        else (m_k * (math.log(m_k) - log_ni + sp_p))
                    )
                    res = 2.0 * (ki * (math.log(ki) - log_ni + sp_n) + t_maj)
                else:
                    t_maj = (
                        (ki * math.log1p(diff / mu1))
                        if (abs_d < 0.5 * mu1)
                        else (ki * (math.log(ki) - log_ni + sp_n))
                    )
                    res = 2.0 * (m_k * (math.log(m_k) - log_ni + sp_p) + t_maj)
            out[i] = res if (math.isnan(res) or res > 0.0) else 0.0
        else:
            d1 = _bb_ql_nb_half_dev_scalar(ki, ni, ec, p, diff, phi_eff)
            d2 = _bb_ql_nb_half_dev_scalar(m_k, ni, -ec, q, -diff, phi_eff)
            res = d1 + d2
            out[i] = res if (math.isnan(res) or res > 0.0) else 0.0
    return out


def _bb_ql_score_weight_vec(
    k: np.ndarray,
    n: np.ndarray,
    eta: np.ndarray,
    phi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p, q = _bb_ql_expit_pair_arr(eta)
    phi_eff = np.where((n > 1.0) & (phi > 0.0), phi * ((n - 1.0) / np.maximum(n, 1.0)), 0.0)
    diff = k * q - (n - k) * p
    fac = np.where(
        phi_eff > 0.0,
        q / (1.0 + phi_eff * (n * p)) + p / (1.0 + phi_eff * (n * q)),
        1.0,
    )
    u = diff * fac
    w = (n * p * q) * fac
    return u, w, fac, diff


def _bb_ql_extract_sub_basis_py(
    q_in: np.ndarray,
    idx: np.ndarray,
    want_c_sub: bool,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    m, k_in = q_in.shape
    m_sub = idx.size
    if m_sub == 0 or k_in == 0:
        return np.zeros((m_sub, 0), dtype=np.float64), None, False
    if m_sub == m:
        c_sub = None
        if want_c_sub:
            c_sub = np.zeros(k_in, dtype=np.float64)
            c_sub[k_in - 1] = 1.0
        return q_in.copy(), c_sub, want_c_sub
    u_svd, s_svd, vt_svd = np.linalg.svd(q_in[idx, :], full_matrices=False)
    s_max = float(s_svd[0]) if s_svd.size else 0.0
    if not (math.isfinite(s_max) and s_max > 0.0):
        return np.zeros((m_sub, 0), dtype=np.float64), None, False
    tol_rk = max(m_sub, k_in) * np.finfo(np.float64).eps * s_max
    keep = s_svd > tol_rk
    if not np.any(keep):
        return np.zeros((m_sub, 0), dtype=np.float64), None, False
    u_sub = u_svd[:, keep]
    if not want_c_sub:
        return u_sub, None, False
    vk = vt_svd[keep, k_in - 1]
    c_proj_sq = float(np.dot(vk, vk))
    c_sub = vk / s_svd[keep]
    return u_sub, c_sub, abs(1.0 - c_proj_sq) < 1e-8


def _bb_ql_fit_on_basis_py(
    k_sub: np.ndarray,
    n_sub: np.ndarray,
    phi_sub: np.ndarray,
    u_mat: np.ndarray,
    gamma_warm: np.ndarray | None,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    m_sub, rk = u_mat.shape
    if m_sub == 0 or rk == 0:
        eta0 = np.zeros(m_sub, dtype=np.float64)
        return np.zeros(rk, dtype=np.float64), eta0, float(np.sum(_bb_ql_pair_nb_dev_vec(k_sub, n_sub, eta0, phi_sub))), True

    if gamma_warm is not None:
        g_cur = gamma_warm.copy()
        e_cur = np.clip(u_mat @ g_cur, -500.0, 500.0)
    else:
        g_cur = np.zeros(rk, dtype=np.float64)
        e_cur = np.zeros(m_sub, dtype=np.float64)
    dev = float(np.sum(_bb_ql_pair_nb_dev_vec(k_sub, n_sub, e_cur, phi_sub)))

    l_emp = np.log((k_sub + 0.5) / (n_sub - k_sub + 0.5))
    g_alt = u_mat.T @ l_emp
    e_alt = u_mat @ g_alt
    max_ea = float(np.max(np.abs(e_alt))) if m_sub > 0 else 0.0
    if max_ea > 30.0:
        sc_f = 30.0 / max_ea
        g_alt *= sc_f
        e_alt *= sc_f
    dev_alt = float(np.sum(_bb_ql_pair_nb_dev_vec(k_sub, n_sub, e_alt, phi_sub)))
    if math.isfinite(dev_alt) and (not math.isfinite(dev) or dev_alt < dev):
        g_cur = g_alt
        e_cur = e_alt
        dev = dev_alt

    converged = False
    for _ in range(max_iter):
        u_v, w_v, _, _ = _bb_ql_score_weight_vec(k_sub, n_sub, e_cur, phi_sub)
        max_w = float(np.max(w_v)) if m_sub > 0 else 0.0
        if not (max_w > 0.0 and math.isfinite(max_w)):
            converged = True
            break
        grad = u_mat.T @ u_v
        max_g = float(np.max(np.abs(grad)))
        if max_g <= 1e-12 * max(1.0, max_w):
            converged = True
            break
        H = (u_mat.T * w_v[None, :]) @ u_mat
        H = 0.5 * (H + H.T)
        H[np.arange(rk), np.arange(rk)] += 1e-12 * max(max_w, 1e-30)
        try:
            delta = np.linalg.solve(H, grad)
            if not np.all(np.isfinite(delta)):
                raise np.linalg.LinAlgError("non-finite")
        except np.linalg.LinAlgError:
            ev, V = np.linalg.eigh(H)
            emax = float(np.max(ev)) if ev.size else 0.0
            if emax > 0.0:
                cut = 1e-12 * emax
                inv_ev = np.where(ev > cut, 1.0 / np.maximum(ev, cut), 0.0)
                delta = V @ (inv_ev * (V.T @ grad))
            else:
                delta = np.zeros(rk, dtype=np.float64)
        dir_deriv = float(np.dot(grad, delta))
        if not (dir_deriv > 0.0 and math.isfinite(dir_deriv)):
            delta = grad / max(max_w, 1e-30)
        d_eta = u_mat @ delta
        max_de = float(np.max(np.abs(d_eta)))
        if max_de > 6.0:
            sc_d = 6.0 / max_de
            delta = delta * sc_d
            d_eta = d_eta * sc_d
            max_de = 6.0
        if max_de <= 1e-12:
            converged = True
            break

        step = 1.0
        accepted = False
        dev_new = dev
        g_try = g_cur
        e_try = e_cur
        for _ls in range(20):
            g_try = g_cur + step * delta
            e_try = np.clip(e_cur + step * d_eta, -500.0, 500.0)
            dev_new = float(np.sum(_bb_ql_pair_nb_dev_vec(k_sub, n_sub, e_try, phi_sub)))
            if math.isfinite(dev_new) and dev_new <= dev + 1e-14 * max(dev, 1.0):
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = max_g <= 1e-8 * max(1.0, max_w)
            break
        dev_drop = dev - dev_new
        step_de = step * max_de
        g_cur = g_try
        e_cur = e_try
        dev = min(dev, dev_new)
        if (abs(dev_drop) <= tol * max(1.0, dev) and step_de <= 1e-8) or step_de <= 1e-11:
            converged = True
            break
    return g_cur, e_cur, dev, converged


def _bb_ql_hc2_null_py(
    u_mat: np.ndarray,
    c_sub: np.ndarray,
    w_null_sub: np.ndarray,
    fac_null_sub: np.ndarray,
    d_obs_sub: np.ndarray,
    default_bin_floor: float,
) -> tuple[float, float, float, float]:
    w_max = float(np.max(w_null_sub)) if w_null_sub.size else 0.0
    if not (math.isfinite(w_max) and w_max > 0.0):
        return math.nan, math.nan, math.nan, default_bin_floor
    wn = np.maximum(w_null_sub, 0.0) / w_max
    H = (u_mat.T * wn[None, :]) @ u_mat
    H = 0.5 * (H + H.T)
    ev, V = np.linalg.eigh(H)
    if not np.all(np.isfinite(ev)) or float(ev[-1]) <= 0.0 or float(ev[0]) <= 1e-12 * float(ev[-1]):
        return math.nan, math.nan, math.nan, default_bin_floor
    H_inv = (V * (1.0 / ev)[None, :]) @ V.T
    v_vec = H_inv @ c_sub
    v_mod_norm = float(np.dot(c_sub, v_vec))
    if not (math.isfinite(v_mod_norm) and v_mod_norm > 0.0):
        return math.nan, math.nan, math.nan, default_bin_floor
    sw = np.sqrt(wn)
    a_g = u_mat @ v_vec
    u_proj = (sw[:, None]) * ((u_mat @ V) / np.sqrt(ev)[None, :])
    raw_h = np.sum(u_proj * u_proj, axis=1)
    hi = np.clip(raw_h, 0.0, 1.0 - 1e-12)
    inv_1mh = 1.0 / (1.0 - hi)
    a2w = (a_g * a_g) * wn
    v_hc2_norm = float(np.sum(a2w * d_obs_sub * inv_1mh))
    v_bin_norm = float(np.sum(a2w * fac_null_sub))
    g_w = a_g * sw * np.sqrt(inv_1mh)
    m_sub = u_mat.shape[0]
    if m_sub <= 512:
        M = np.eye(m_sub, dtype=np.float64) - u_proj @ u_proj.T
        A = (g_w[:, None] * (M @ M.T)) * g_w[None, :]
        tr_a = float(np.trace(A))
        tr_a2 = float(np.sum(A * A))
    else:
        # Memory-bounded O(m * rk) chunked exact trace of B B^T and (B B^T)^2
        g_u = u_proj.T @ u_proj
        r_mat = 2.0 * np.eye(u_proj.shape[1], dtype=np.float64) - g_u
        u_r = u_proj @ r_mat
        tr_a = 0.0
        tr_a2 = 0.0
        blk = 256
        for i0 in range(0, m_sub, blk):
            i1 = min(i0 + blk, m_sub)
            ur_i = u_r[i0:i1]
            gw_i = g_w[i0:i1]
            for j0 in range(i0, m_sub, blk):
                j1 = min(j0 + blk, m_sub)
                mmt = -(ur_i @ u_proj[j0:j1].T)
                if i0 == j0:
                    idx_d = np.arange(i1 - i0)
                    mmt[idx_d, idx_d] += 1.0
                    a_blk = (gw_i[:, None] * mmt) * gw_i[None, :]
                    tr_a += float(np.sum(np.diag(a_blk)))
                    tr_a2 += float(np.sum(a_blk * a_blk))
                else:
                    a_blk = (gw_i[:, None] * mmt) * g_w[None, j0:j1]
                    tr_a2 += 2.0 * float(np.sum(a_blk * a_blk))
    if not (math.isfinite(tr_a) and tr_a > 0.0 and math.isfinite(tr_a2) and tr_a2 > 0.0 and math.isfinite(v_hc2_norm)):
        return math.nan, math.nan, math.nan, default_bin_floor
    bf_out = (
        float(np.clip(v_bin_norm / v_mod_norm, 1e-12, 1.0))
        if (math.isfinite(v_bin_norm) and v_bin_norm > 0.0)
        else default_bin_floor
    )
    return v_hc2_norm / v_mod_norm, max((tr_a * tr_a) / tr_a2, 1.0), v_mod_norm / w_max, bf_out


def _bb_ql_cr2_null_py(
    u_mat: np.ndarray,
    c_sub: np.ndarray,
    w_null_sub: np.ndarray,
    fac_null_sub: np.ndarray | None,
    u_full_sub: np.ndarray | None,
    w_full_sub: np.ndarray | None,
    row_orig_idx: np.ndarray,
    cluster_ids: np.ndarray,
    p_clusters: int,
    default_bin_floor: float,
) -> tuple[float, float, float, float, np.ndarray, bool]:
    cl_scores = np.zeros(p_clusters, dtype=np.float64)
    w_max = float(np.max(w_null_sub)) if w_null_sub.size else 0.0
    if not (math.isfinite(w_max) and w_max > 0.0):
        return math.nan, math.nan, math.nan, default_bin_floor, cl_scores, False
    wn = np.maximum(w_null_sub, 0.0) / w_max
    H = (u_mat.T * wn[None, :]) @ u_mat
    H = 0.5 * (H + H.T)
    ev, V = np.linalg.eigh(H)
    if not np.all(np.isfinite(ev)) or float(ev[-1]) <= 0.0 or float(ev[0]) <= 1e-12 * float(ev[-1]):
        return math.nan, math.nan, math.nan, default_bin_floor, cl_scores, False
    b_half = (V * (1.0 / np.sqrt(ev))[None, :]) @ V.T
    H_inv = (V * (1.0 / ev)[None, :]) @ V.T
    v_w = b_half @ c_sub
    v_vec = H_inv @ c_sub
    v_mod_norm = float(np.dot(v_w, v_w))
    if not (math.isfinite(v_mod_norm) and v_mod_norm > 0.0):
        return math.nan, math.nan, math.nan, default_bin_floor, cl_scores, False
    bf_out = default_bin_floor
    if fac_null_sub is not None:
        a_g = u_mat @ v_vec
        v_bin_norm = float(np.sum((a_g * a_g) * wn * fac_null_sub))
        if math.isfinite(v_bin_norm) and v_bin_norm > 0.0:
            bf_out = float(np.clip(v_bin_norm / v_mod_norm, 1e-12, 1.0))

    rk = u_mat.shape[1]
    compute_scores = (u_full_sub is not None) and (w_full_sub is not None)
    cl_sub = cluster_ids[row_orig_idx]
    replicated = True
    n_cov_cl = 0
    n_active_cl = 0
    sum_z2_norm = 0.0
    tr_k = 0.0
    sum_gpp2 = 0.0
    sum_b2_sq = 0.0
    g_sum = np.zeros((rk, rk), dtype=np.float64)
    inv_sqrt_wmax = 1.0 / math.sqrt(w_max)

    for p in range(p_clusters):
        rows_p = np.flatnonzero(cl_sub == p)
        if rows_p.size == 0:
            continue
        n_cov_cl += 1
        up = u_mat[rows_p]
        wp = wn[rows_p]
        m_p = (up.T * wp[None, :]) @ up
        s_p = b_half @ m_p @ b_half
        s_p = 0.5 * (s_p + s_p.T)
        lam_p, q_p = np.linalg.eigh(s_p)
        vt = q_p.T @ v_w
        proj_unit_sq = float(np.sum(vt[lam_p >= 1.0 - 1e-6] ** 2))
        if proj_unit_sq > 1e-8 * v_mod_norm:
            replicated = False
            break
        cl_info = float(np.sum(np.maximum(lam_p, 0.0) * (vt * vt)))
        if cl_info > 1e-30 * v_mod_norm:
            n_active_cl += 1
        is_unit = lam_p >= 1.0 - 1e-6
        lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
        inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
        if compute_scores:
            wf_p = w_full_sub[rows_p]
            uf_p = u_full_sub[rows_p]
            s_i = np.where((wp > 0.0) & (wf_p > 0.0), np.sqrt(np.where(wf_p > 0.0, wp / np.maximum(wf_p, 1e-300), 0.0)) * uf_p, 0.0)
            g_p = up.T @ s_i
            bg_t = q_p.T @ (b_half @ g_p)
            z_p_norm = float(np.sum(inv_s * vt * bg_t))
            sum_z2_norm += z_p_norm * z_p_norm
            cl_scores[p] = z_p_norm * inv_sqrt_wmax
        aj = inv_s * vt
        bj = lj * aj
        g_pp = float(np.sum(np.where(is_unit, 0.0, lj * (vt * vt))))
        b2 = float(np.dot(bj, bj))
        tr_k += g_pp
        sum_gpp2 += g_pp * g_pp
        sum_b2_sq += b2 * b2
        b_p = q_p @ bj
        g_sum += np.outer(b_p, b_p)

    if not replicated:
        cl_scores.fill(0.0)
        return math.nan, math.nan, math.nan, bf_out, cl_scores, False

    g_frob2 = float(np.sum(g_sum * g_sum))
    off_frob2 = max(g_frob2 - sum_b2_sq, 0.0)
    tr_k2 = sum_gpp2 + off_frob2
    df_raw = ((tr_k * tr_k) / tr_k2) if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
    replicated = (n_cov_cl >= 2) and (n_active_cl >= 2) and (df_raw >= 1.0 - 1e-5)
    if not replicated:
        cl_scores.fill(0.0)
        return math.nan, math.nan, math.nan, bf_out, cl_scores, False
    if compute_scores and math.isfinite(sum_z2_norm):
        return sum_z2_norm / v_mod_norm, max(df_raw, 1.0), v_mod_norm / w_max, bf_out, cl_scores, True
    return math.nan, math.nan, math.nan, bf_out, cl_scores, True


def _bb_ql_profile_python(
    k_mat: np.ndarray,
    n_mat: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray,
    bmask_null: np.ndarray | None,
    bmask_full: np.ndarray | None,
    csep: np.ndarray | None,
    cluster_ids: np.ndarray | None,
    p_clusters: int,
    max_iter: int,
    tol: float,
    compute_hc2: bool,
    want_hat_full: bool = False,
) -> dict[str, np.ndarray]:
    """Exact pure-NumPy mirror of C++ `quickmaffs_bb_ql_profile_f64` (< 1e-11 parity)."""
    e_count, m = k_mat.shape
    f = q_full.shape[1]
    phi_2d = phi_arr.ndim == 2
    has_clusters = cluster_ids is not None

    out_dev_null = np.full(e_count, np.nan, dtype=np.float64)
    out_dev_full = np.full(e_count, np.nan, dtype=np.float64)
    out_psi_null = np.full((e_count, m), np.nan, dtype=np.float64)
    out_psi_full = np.full((e_count, m), np.nan, dtype=np.float64)
    out_gamma_full = np.full((e_count, f), np.nan, dtype=np.float64)
    out_null_score = np.full(e_count, np.nan, dtype=np.float64)
    out_hat_full = np.full((e_count, m), np.nan, dtype=np.float64) if want_hat_full else None
    out_pear_full = np.full(e_count, np.nan, dtype=np.float64)
    out_bin_floor = np.full(e_count, np.nan, dtype=np.float64)
    out_r_hc2 = np.full(e_count, np.nan, dtype=np.float64)
    out_df_hc2 = np.full(e_count, np.nan, dtype=np.float64)
    out_v_model = np.full(e_count, np.nan, dtype=np.float64)
    out_cl_scores = np.zeros((e_count, p_clusters), dtype=np.float64) if has_clusters else None
    out_cl_rep = np.zeros(e_count, dtype=bool)
    out_csep_s2 = np.full(e_count, np.nan, dtype=np.float64)
    out_csep_df = np.zeros(e_count, dtype=np.float64)
    out_conv_null = np.zeros(e_count, dtype=bool)
    out_conv_full = np.zeros(e_count, dtype=bool)

    for e in range(e_count):
        k_row = k_mat[e]
        n_row = n_mat[e]
        phi_row = phi_arr[e] if phi_2d else np.full(m, float(phi_arr[e]), dtype=np.float64)
        if not (
            np.all(np.isfinite(k_row))
            and np.all(np.isfinite(n_row))
            and np.all(np.isfinite(phi_row))
            and np.all(n_row > 0.0)
            and np.all(k_row >= 0.0)
            and np.all(k_row <= n_row)
            and np.all(phi_row >= 0.0)
        ):
            continue

        bn_row = np.asarray(bmask_null[e], dtype=bool) if bmask_null is not None else np.zeros(m, dtype=bool)
        bf_row = np.asarray(bmask_full[e], dtype=bool) if bmask_full is not None else np.zeros(m, dtype=bool)
        is_csep = bool(csep[e]) if csep is not None else False

        # 1. Null fit
        idx_null = np.flatnonzero(~bn_row)
        eta_null = np.where(k_row <= 0.0, -500.0, 500.0)
        if f == 1:
            eta_null = np.zeros(m, dtype=np.float64)
            dev_null = float(np.sum(_bb_ql_pair_nb_dev_vec(k_row, n_row, eta_null, phi_row)))
            conv_null = True
        elif idx_null.size == 0:
            dev_null = 0.0
            conv_null = True
        else:
            u_null, _, _ = _bb_ql_extract_sub_basis_py(q_null, idx_null, False)
            _, eta_n_sub, dev_null, conv_null = _bb_ql_fit_on_basis_py(
                k_row[idx_null], n_row[idx_null], phi_row[idx_null], u_null, None, max_iter, tol
            )
            eta_null[idx_null] = eta_n_sub

        w_null_all = np.zeros(m, dtype=np.float64)
        fac_null_all = np.ones(m, dtype=np.float64)
        active_null = np.ones(m, dtype=bool) if f == 1 else (~bn_row)
        p0_all, _ = _bb_ql_expit_pair_arr(eta_null)
        out_psi_null[e] = np.where(active_null, p0_all, np.where(k_row <= 0.0, 0.0, 1.0))
        if np.any(active_null):
            u0, w0, fac0, _ = _bb_ql_score_weight_vec(
                k_row[active_null], n_row[active_null], eta_null[active_null], phi_row[active_null]
            )
            w_null_all[active_null] = w0
            fac_null_all[active_null] = fac0
            null_score = float(np.dot(q_full[active_null, f - 1], u0))
            default_bf = float(np.clip(np.mean(fac0), 1e-12, 1.0))
        else:
            null_score = 0.0
            default_bf = 1.0

        out_dev_null[e] = dev_null
        out_null_score[e] = null_score
        out_conv_null[e] = conv_null
        out_bin_floor[e] = default_bf

        # 2. Full fit
        idx_full = np.flatnonzero(~bf_row)
        eta_full = np.where(k_row <= 0.0, -500.0, 500.0)
        u_full = np.zeros((0, 0), dtype=np.float64)
        c_sub = None
        c_ident = False
        g_full_sub = np.zeros(0, dtype=np.float64)
        if idx_full.size == 0:
            dev_full = 0.0
            conv_full = True
        else:
            u_full, c_sub, c_ident = _bb_ql_extract_sub_basis_py(q_full, idx_full, compute_hc2)
            g_warm = u_full.T @ eta_null[idx_full] if u_full.shape[1] > 0 else np.zeros(0, dtype=np.float64)
            g_full_sub, eta_f_sub, dev_full, conv_full = _bb_ql_fit_on_basis_py(
                k_row[idx_full], n_row[idx_full], phi_row[idx_full], u_full, g_warm, max_iter, tol
            )
            eta_full[idx_full] = eta_f_sub

        if math.isfinite(dev_full) and math.isfinite(dev_null) and dev_full > dev_null:
            dev_full = dev_null
        out_dev_full[e] = dev_full
        out_conv_full[e] = conv_full

        pf_all, _ = _bb_ql_expit_pair_arr(eta_full)
        out_psi_full[e] = np.where(bf_row, np.where(k_row <= 0.0, 0.0, 1.0), pf_all)

        if idx_full.size > 0:
            u_f_sub, w_f_sub, _, _ = _bb_ql_score_weight_vec(
                k_row[idx_full], n_row[idx_full], eta_full[idx_full], phi_row[idx_full]
            )
            pear_sum = float(np.sum(np.where(w_f_sub > 0.0, (u_f_sub * u_f_sub) / np.maximum(w_f_sub, 1e-300), 0.0)))
            d_obs_sub = (
                _bb_ql_pair_nb_dev_vec(k_row[idx_full], n_row[idx_full], eta_full[idx_full], phi_row[idx_full])
                if compute_hc2
                else None
            )
        else:
            u_f_sub = np.zeros(0, dtype=np.float64)
            w_f_sub = np.zeros(0, dtype=np.float64)
            pear_sum = 0.0
            d_obs_sub = np.zeros(0, dtype=np.float64)
        out_pear_full[e] = pear_sum

        rk_full = u_full.shape[1]
        if idx_full.size == m and rk_full == f:
            out_gamma_full[e] = g_full_sub
        elif idx_full.size == 0 or rk_full == 0:
            eta_j = np.where(k_row <= 0.0, np.log(0.5 / (n_row + 0.5)), np.log((n_row + 0.5) / 0.5))
            out_gamma_full[e] = q_full.T @ eta_j
        else:
            # Preserve exact fitted logits on I_full; fit Jeffreys boundary logits strictly in ker(Q_full[I_full])
            _, s_f, vt_f = np.linalg.svd(q_full[idx_full, :], full_matrices=True)
            s_max_f = float(s_f[0]) if s_f.size else 0.0
            tol_rk_f = max(idx_full.size, f) * np.finfo(np.float64).eps * s_max_f
            keep_f = np.zeros(f, dtype=bool)
            keep_f[: s_f.size] = s_f > tol_rk_f
            n_keep_f = int(np.sum(keep_f))
            u_tmp_f = (q_full[idx_full, :] @ vt_f[:n_keep_f, :].T) / s_f[:n_keep_f][None, :]
            g_info = vt_f[:n_keep_f, :].T @ ((u_tmp_f.T @ eta_full[idx_full]) / s_f[:n_keep_f])
            v_null_f = vt_f[n_keep_f:, :].T
            if v_null_f.shape[1] > 0 and np.any(bf_row):
                bd_idx = np.flatnonzero(bf_row)
                eta_j_bd = np.where(
                    k_row[bd_idx] <= 0.0,
                    np.log(0.5 / (n_row[bd_idx] + 0.5)),
                    np.log((n_row[bd_idx] + 0.5) / 0.5),
                )
                r_bd = eta_j_bd - (q_full[bd_idx, :] @ g_info)
                B_mat = q_full[bd_idx, :] @ v_null_f
                BtB = B_mat.T @ B_mat
                BtB = 0.5 * (BtB + BtB.T)
                ev_b, V_b = np.linalg.eigh(BtB)
                emax_b = float(np.max(ev_b)) if ev_b.size else 0.0
                if emax_b > 0.0:
                    cut_b = 1e-12 * emax_b
                    inv_eb = np.where(ev_b > cut_b, 1.0 / np.maximum(ev_b, cut_b), 0.0)
                    alpha_s = V_b @ (inv_eb * (V_b.T @ (B_mat.T @ r_bd)))
                    g_info = g_info + v_null_f @ alpha_s
            out_gamma_full[e] = g_info

        if out_hat_full is not None:
            h_row = np.ones(m, dtype=np.float64)
            if idx_full.size > 0 and rk_full > 0:
                w_mf = float(np.max(w_f_sub))
                if w_mf > 0.0:
                    wnf = w_f_sub / w_mf
                    Hf = (u_full.T * wnf[None, :]) @ u_full
                    Hf = 0.5 * (Hf + Hf.T)
                    evf, Vf = np.linalg.eigh(Hf)
                    emax = float(np.max(evf)) if evf.size else 0.0
                    if emax > 0.0:
                        cut = 1e-12 * emax
                        keep_e = evf > cut
                        proj = u_full @ Vf[:, keep_e]
                        qf = np.sum((proj * proj) / evf[None, keep_e], axis=1)
                        h_row[idx_full] = np.clip(wnf * qf, 0.0, 1.0 - 1e-12)
            out_hat_full[e] = h_row

        if not compute_hc2:
            continue

        # 3. HC2 / CR2
        if not has_clusters:
            if (not is_csep) and c_ident and rk_full > 0 and idx_full.size > rk_full:
                r_h, df_h, v_m, bf_v = _bb_ql_hc2_null_py(
                    u_full, c_sub, w_null_all[idx_full], fac_null_all[idx_full], d_obs_sub, default_bf
                )
                out_r_hc2[e] = r_h
                out_df_hc2[e] = df_h
                out_v_model[e] = v_m
                out_bin_floor[e] = bf_v
        else:
            if (not is_csep) and c_ident and rk_full > 0 and idx_full.size > rk_full:
                r_c, df_c, v_m, bf_v, cl_sc, rep = _bb_ql_cr2_null_py(
                    u_full, c_sub, w_null_all[idx_full], fac_null_all[idx_full],
                    u_f_sub, w_f_sub, idx_full, cluster_ids, p_clusters, default_bf,
                )
                out_cl_rep[e] = rep
                if rep:
                    out_r_hc2[e] = r_c
                    out_df_hc2[e] = df_c
                    out_v_model[e] = v_m
                    out_bin_floor[e] = bf_v
                    out_cl_scores[e] = cl_sc
            else:
                rep = False
                if idx_null.size > 0:
                    u_nf, c_nf, c_nf_ident = _bb_ql_extract_sub_basis_py(q_full, idx_null, True)
                    if c_nf_ident and u_nf.shape[1] > 0 and idx_null.size > u_nf.shape[1]:
                        _, _, _, bf_v, _, rep = _bb_ql_cr2_null_py(
                            u_nf, c_nf, w_null_all[idx_null], fac_null_all[idx_null],
                            None, None, idx_null, cluster_ids, p_clusters, default_bf,
                        )
                        if rep:
                            out_bin_floor[e] = bf_v
                out_cl_rep[e] = rep
                if rep and idx_full.size > 0 and rk_full > 0:
                    w_mf = float(np.max(w_f_sub))
                    if w_mf > 0.0:
                        wnf = w_f_sub / w_mf
                        Hf = (u_full.T * wnf[None, :]) @ u_full
                        Hf = 0.5 * (Hf + Hf.T)
                        evf, Vf = np.linalg.eigh(Hf)
                        emax = float(np.max(evf)) if evf.size else 0.0
                        if emax > 0.0:
                            cut = 1e-12 * emax
                            keep_e = evf > cut
                            H_inv = (Vf[:, keep_e] * (1.0 / evf[keep_e])[None, :]) @ Vf[:, keep_e].T
                            cl_f = cluster_ids[idx_full]
                            num_cl = 0.0
                            df_cl = 0.0
                            for p in range(p_clusters):
                                rp = np.flatnonzero(cl_f == p)
                                if rp.size == 0:
                                    continue
                                up = u_full[rp]
                                gp = up.T @ u_f_sub[rp]
                                mp = (up.T * (w_f_sub[rp] / w_mf)[None, :]) @ up
                                mp = 0.5 * (mp + mp.T)
                                lam_p, qp = np.linalg.eigh(mp)
                                emax_p = float(np.max(lam_p)) if lam_p.size else 0.0
                                if not (emax_p > cut):
                                    continue
                                kp = lam_p > (1e-12 * emax_p)
                                r_p = int(np.sum(kp))
                                dg = qp[:, kp].T @ gp
                                q_p_val = float(np.sum((dg * dg) / (lam_p[kp] * w_mf)))
                                tr_hm = max(0.0, min(float(r_p), float(np.sum(H_inv * mp))))
                                df_cl += max(float(r_p) - tr_hm, 0.0)
                                num_cl += q_p_val
                            if df_cl > 1e-6 and math.isfinite(num_cl):
                                out_csep_df[e] = df_cl
                                out_csep_s2[e] = num_cl / df_cl

    return {
        "dev_null": out_dev_null,
        "dev_full": out_dev_full,
        "psi_null": out_psi_null,
        "psi_full": out_psi_full,
        "gamma_full": out_gamma_full,
        "null_score": out_null_score,
        "hat_full": out_hat_full,
        "pear_full": out_pear_full,
        "bin_floor": out_bin_floor,
        "r_hc2_null": out_r_hc2,
        "df_hc2_null": out_df_hc2,
        "v_model_null": out_v_model,
        "cluster_scores": out_cl_scores,
        "cluster_rep": out_cl_rep,
        "csep_s2_cl": out_csep_s2,
        "csep_df_cl": out_csep_df,
        "conv_null": out_conv_null,
        "conv_full": out_conv_full,
    }


def _bb_ql_profile_dispatch(
    k_mat: np.ndarray,
    n_mat: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray,
    bmask_null: np.ndarray | None,
    bmask_full: np.ndarray | None,
    csep: np.ndarray | None,
    cluster_ids: np.ndarray | None,
    p_clusters: int,
    max_iter: int,
    tol: float,
    compute_hc2: bool,
    want_hat_full: bool,
    backend: str,
    n_threads: int,
) -> dict[str, np.ndarray]:
    """Dispatch paired-NB profile deviance + HC2/CR2 to native C++ OpenMP or Python mirror."""
    k_c = np.ascontiguousarray(k_mat, dtype=np.float64)
    n_c = np.ascontiguousarray(n_mat, dtype=np.float64)
    qf_c = np.ascontiguousarray(q_full, dtype=np.float64)
    qn_arr = np.asarray(q_null, dtype=np.float64)
    phi_c = np.ascontiguousarray(phi_arr, dtype=np.float64)

    if k_c.ndim != 2 or n_c.shape != k_c.shape:
        raise ValueError(f"k_mat {k_c.shape} and n_mat {n_c.shape} must be matching 2D arrays.")
    e_count, m = k_c.shape
    if qf_c.ndim != 2 or qf_c.shape[0] != m or qf_c.shape[1] < 1:
        raise ValueError(f"q_full must have shape ({m}, f >= 1), got {qf_c.shape}.")
    f = qf_c.shape[1]
    if qn_arr.shape != (m, f - 1):
        raise ValueError(f"q_null must have shape ({m}, {f - 1}), got {qn_arr.shape}.")
    if phi_c.ndim == 1:
        if phi_c.shape != (e_count,):
            raise ValueError(f"1D phi_arr must have shape ({e_count},), got {phi_c.shape}.")
    elif phi_c.ndim == 2:
        if phi_c.shape != (e_count, m):
            raise ValueError(f"2D phi_arr must have shape ({e_count}, {m}), got {phi_c.shape}.")
    else:
        raise ValueError(f"phi_arr must be 1D or 2D, got ndim={phi_c.ndim}.")
    if bmask_null is not None and np.asarray(bmask_null).shape != (e_count, m):
        raise ValueError(f"bmask_null must have shape ({e_count}, {m}).")
    if bmask_full is not None and np.asarray(bmask_full).shape != (e_count, m):
        raise ValueError(f"bmask_full must have shape ({e_count}, {m}).")
    if csep is not None and np.asarray(csep).shape != (e_count,):
        raise ValueError(f"csep must have shape ({e_count},).")
    if cluster_ids is not None and np.asarray(cluster_ids).shape != (m,):
        raise ValueError(f"cluster_ids must have shape ({m},).")

    fn = _get_bb_ql_profile_fn(backend)
    if fn is None:
        return _bb_ql_profile_python(
            k_c, n_c, qf_c, qn_arr, phi_c,
            bmask_null, bmask_full, csep, cluster_ids, p_clusters,
            max_iter, tol, compute_hc2, want_hat_full=want_hat_full,
        )

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    null_f64 = c_f64_p()
    null_i32 = c_i32_p()
    null_u8 = c_u8_p()

    qn_c = np.ascontiguousarray(qn_arr, dtype=np.float64) if f > 1 else None
    phi_2d = 1 if phi_c.ndim == 2 else 0
    bn_c = np.ascontiguousarray(bmask_null, dtype=np.uint8) if bmask_null is not None else None
    bf_c = np.ascontiguousarray(bmask_full, dtype=np.uint8) if bmask_full is not None else None
    cs_c = np.ascontiguousarray(csep, dtype=np.uint8) if csep is not None else None
    cl_c = np.ascontiguousarray(cluster_ids, dtype=np.int32) if cluster_ids is not None else None

    has_cl = cl_c is not None

    out_dev_null = np.empty(e_count, dtype=np.float64)
    out_dev_full = np.empty(e_count, dtype=np.float64)
    out_psi_null = np.empty((e_count, m), dtype=np.float64)
    out_psi_full = np.empty((e_count, m), dtype=np.float64)
    out_gamma_full = np.empty((e_count, f), dtype=np.float64)
    out_null_score = np.empty(e_count, dtype=np.float64)
    out_hat_full = np.empty((e_count, m), dtype=np.float64) if want_hat_full else None
    out_pear_full = np.empty(e_count, dtype=np.float64)
    out_bin_floor = np.empty(e_count, dtype=np.float64)
    out_r_hc2 = np.empty(e_count, dtype=np.float64) if compute_hc2 else None
    out_df_hc2 = np.empty(e_count, dtype=np.float64) if compute_hc2 else None
    out_v_model = np.empty(e_count, dtype=np.float64) if compute_hc2 else None
    out_cl_scores = np.empty((e_count, p_clusters), dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_cl_rep = np.empty(e_count, dtype=np.uint8) if (compute_hc2 and has_cl) else None
    out_csep_s2 = np.empty(e_count, dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_csep_df = np.empty(e_count, dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_conv_null = np.empty(e_count, dtype=np.uint8)
    out_conv_full = np.empty(e_count, dtype=np.uint8)

    rc = fn(
        k_c.ctypes.data_as(c_f64_p),
        n_c.ctypes.data_as(c_f64_p),
        qf_c.ctypes.data_as(c_f64_p),
        qn_c.ctypes.data_as(c_f64_p) if qn_c is not None else null_f64,
        phi_c.ctypes.data_as(c_f64_p),
        bn_c.ctypes.data_as(c_u8_p) if bn_c is not None else null_u8,
        bf_c.ctypes.data_as(c_u8_p) if bf_c is not None else null_u8,
        cs_c.ctypes.data_as(c_u8_p) if cs_c is not None else null_u8,
        cl_c.ctypes.data_as(c_i32_p) if cl_c is not None else null_i32,
        int(e_count),
        int(m),
        int(f),
        int(p_clusters) if has_cl else 0,
        int(phi_2d),
        int(max_iter),
        float(tol),
        1 if compute_hc2 else 0,
        int(n_threads),
        out_dev_null.ctypes.data_as(c_f64_p),
        out_dev_full.ctypes.data_as(c_f64_p),
        out_psi_null.ctypes.data_as(c_f64_p),
        out_psi_full.ctypes.data_as(c_f64_p),
        out_gamma_full.ctypes.data_as(c_f64_p),
        out_null_score.ctypes.data_as(c_f64_p),
        out_hat_full.ctypes.data_as(c_f64_p) if out_hat_full is not None else null_f64,
        out_pear_full.ctypes.data_as(c_f64_p),
        out_bin_floor.ctypes.data_as(c_f64_p),
        out_r_hc2.ctypes.data_as(c_f64_p) if out_r_hc2 is not None else null_f64,
        out_df_hc2.ctypes.data_as(c_f64_p) if out_df_hc2 is not None else null_f64,
        out_v_model.ctypes.data_as(c_f64_p) if out_v_model is not None else null_f64,
        out_cl_scores.ctypes.data_as(c_f64_p) if out_cl_scores is not None else null_f64,
        out_cl_rep.ctypes.data_as(c_u8_p) if out_cl_rep is not None else null_u8,
        out_csep_s2.ctypes.data_as(c_f64_p) if out_csep_s2 is not None else null_f64,
        out_csep_df.ctypes.data_as(c_f64_p) if out_csep_df is not None else null_f64,
        out_conv_null.ctypes.data_as(c_u8_p),
        out_conv_full.ctypes.data_as(c_u8_p),
    )
    if rc != 0:
        raise RuntimeError(f"quickmaffs_bb_ql_profile_f64 failed with status {rc}")

    return {
        "dev_null": out_dev_null,
        "dev_full": out_dev_full,
        "psi_null": out_psi_null,
        "psi_full": out_psi_full,
        "gamma_full": out_gamma_full,
        "null_score": out_null_score,
        "hat_full": out_hat_full,
        "pear_full": out_pear_full,
        "bin_floor": out_bin_floor,
        "r_hc2_null": out_r_hc2 if out_r_hc2 is not None else np.full(e_count, np.nan, dtype=np.float64),
        "df_hc2_null": out_df_hc2 if out_df_hc2 is not None else np.full(e_count, np.nan, dtype=np.float64),
        "v_model_null": out_v_model if out_v_model is not None else np.full(e_count, np.nan, dtype=np.float64),
        "cluster_scores": out_cl_scores,
        "cluster_rep": out_cl_rep.astype(bool) if out_cl_rep is not None else np.zeros(e_count, dtype=bool),
        "csep_s2_cl": out_csep_s2 if out_csep_s2 is not None else np.full(e_count, np.nan, dtype=np.float64),
        "csep_df_cl": out_csep_df if out_csep_df is not None else np.zeros(e_count, dtype=np.float64),
        "conv_null": out_conv_null.astype(bool),
        "conv_full": out_conv_full.astype(bool),
    }


def _build_covered_nested_basis(
    X: np.ndarray,
    contrast: np.ndarray,
    cols_c: np.ndarray,
    *,
    allow_saturated: bool = False,
) -> dict[str, object] | None:
    """Build exact row-deletion-, GL(F)-, and contrast-scale-invariant nested bases on covered rows."""
    from ..ql_deviance import _householder_null_basis

    m_c = int(cols_c.size)
    f_orig = X.shape[1]
    if m_c < (1 if allow_saturated else 2):
        return None
    X_sub = X[cols_c, :]
    col_max = np.max(np.abs(X_sub), axis=0)
    if np.any(~np.isfinite(col_max)):
        return None
    nz_cols = col_max > 0.0
    if not np.any(nz_cols):
        return None
    # Any nonzero contrast entry on a zero covered column is unidentifiable
    if np.any(contrast[~nz_cols] != 0.0):
        return None

    X_nz = X_sub[:, nz_cols]
    c_nz = contrast[nz_cols]
    c_max = float(np.max(np.abs(c_nz)))
    if not (math.isfinite(c_max) and c_max > 0.0):
        return None

    cm_nz = col_max[nz_cols]
    X_tmp = X_nz / cm_nz[None, :]
    col_l2 = np.linalg.norm(X_tmp, axis=0)
    if np.any(~np.isfinite(col_l2)) or np.any(col_l2 <= 0.0):
        return None
    log_cs = np.log(cm_nz) + np.log(col_l2)
    if np.any(~np.isfinite(log_cs)):
        return None
    X_eq = X_tmp / col_l2[None, :]

    u_svd, s_svd, vt_svd = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s_svd[0]) if s_svd.size else 0.0
    if not (math.isfinite(s_max) and s_max > 0.0):
        return None
    tol_rank = max(m_c, int(np.sum(nz_cols))) * np.finfo(np.float64).eps * s_max
    keep = s_svd > tol_rank
    rank_c = int(np.sum(keep))
    if rank_c < 1 or m_c < rank_c or ((not allow_saturated) and m_c <= rank_c):
        return None

    u_k = u_svd[:, keep]
    s_k = s_svd[keep]
    vt_k = vt_svd[keep, :]

    c_unit = c_nz / c_max
    log_cs_shift = float(np.mean(log_cs))
    rel_cs = np.exp(np.clip(log_cs - log_cs_shift, -700.0, 700.0))
    c_eq_scaled = c_unit / rel_cs
    c_eq_max = float(np.max(np.abs(c_eq_scaled)))
    if not (math.isfinite(c_eq_max) and c_eq_max > 0.0):
        return None
    c_eq_normed = c_eq_scaled / c_eq_max

    # Exact estimability check: c_eq_normed must lie in row(X_eq) = span(vt_k)
    c_proj = vt_k.T @ (vt_k @ c_eq_normed)
    if float(np.linalg.norm(c_eq_normed - c_proj)) > 1e-8 * float(np.linalg.norm(c_eq_normed)):
        return None

    w_normed = (vt_k @ c_eq_normed) / s_k
    w_normed_l2 = float(np.linalg.norm(w_normed))
    if not (math.isfinite(w_normed_l2) and w_normed_l2 > 0.0):
        return None
    w_hat = w_normed / w_normed_l2

    log_alpha = math.log(c_max) - log_cs_shift + math.log(c_eq_max) + math.log(w_normed_l2)
    alpha_c = math.exp(log_alpha) if log_alpha < 709.0 else float("inf")

    u_dir = u_k @ w_hat
    if rank_c == 1:
        q_null = np.zeros((m_c, 0), dtype=np.float64)
        q_full = u_dir[:, None].copy()
    else:
        q0 = _householder_null_basis(w_hat)
        q_null = u_k @ q0
        q_full = np.column_stack([q_null, u_dir])

    # Back-projection M_beta (F x rank_c) mapping gamma_full -> minimum-norm beta in original X coords
    # Divide safely in two steps (cm_nz then col_l2) so huge finite columns (e.g. 9e307) never overflow
    m_beta = np.zeros((f_orig, rank_c), dtype=np.float64)
    m_beta[nz_cols, :] = ((vt_k.T / cm_nz[:, None]) / col_l2[:, None]) @ ((u_k.T @ q_full) / s_k[:, None])
    return {
        "cols": cols_c,
        "Q_full": np.ascontiguousarray(q_full, dtype=np.float64),
        "Q_null": np.ascontiguousarray(q_null, dtype=np.float64),
        "rank": rank_c,
        "alpha_c": alpha_c,
        "M_beta": m_beta,
    }


def _analyze_bb_boundary_pattern(
    Q_in: np.ndarray,
    sign_vec: np.ndarray,
    *,
    check_contrast: bool = True,
) -> tuple[np.ndarray, int, bool]:
    """Exact two-sided KKT recession-cone boundary analyzer for Binomial/BB counts.

    ``sign_vec`` encodes each covered row as:
      - ``0``  : strictly interior (``0 < k < n``)
      - ``-1`` : lower boundary (``k == 0``)
      - ``+1`` : upper boundary (``k == n``)
    """
    from ..ql_deviance import _nnls_small

    m_c, rk = Q_in.shape
    bmask = np.zeros(m_c, dtype=bool)
    if rk == 0:
        return bmask, m_c, False
    interior = sign_vec == 0
    if np.all(interior):
        return bmask, max(m_c - rk, 0), False

    if np.any(interior):
        n_int = int(np.sum(interior))
        _, s_p, vt_p = np.linalg.svd(Q_in[interior], full_matrices=(n_int < rk))
        tol_p = max(m_c, rk) * np.finfo(np.float64).eps * (float(s_p[0]) if s_p.size else 1.0)
        rank_int = int(np.sum(s_p > tol_p))
        if rank_int >= rk:
            return bmask, max(m_c - rk, 0), False
        n_pos = vt_p[rank_int:].T
    else:
        n_pos = np.eye(rk, dtype=np.float64)

    b_idx = np.flatnonzero(~interior)
    q_b = Q_in[b_idx]
    q_norms = np.linalg.norm(q_b, axis=1)
    R = sign_vec[b_idx, None].astype(np.float64) * (q_b @ n_pos)
    row_norms = np.linalg.norm(R, axis=1)
    rel_tol = max(m_c, rk) * np.finfo(np.float64).eps
    nz_b = (q_norms > 0.0) & (row_norms > rel_tol * q_norms)
    if not np.any(nz_b):
        return bmask, max(m_c - rk, 0), False

    R_act = R[nz_b] / row_norms[nz_b, None]
    b_act = b_idx[nz_b]
    k_act = R_act.shape[0]
    certified = np.zeros(k_act, dtype=bool)
    witnesses: list[np.ndarray] = []

    for i in range(k_act):
        if certified[i]:
            continue
        r_i = R_act[i]
        if k_act == 1:
            v = r_i.copy()
        else:
            other = np.arange(k_act) != i
            u_opt = _nnls_small(R_act[other].T, -r_i)
            v = r_i + R_act[other].T @ u_opt
        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-8:
            proj = R_act @ (v / v_norm)
            if proj[i] > 1e-7 and float(np.min(proj)) >= -1e-7:
                certified |= proj > 1e-7
                witnesses.append(v / v_norm)

    if not witnesses:
        return bmask, max(m_c - rk, 0), False

    bmask[b_act[certified]] = True
    is_csep = False
    if check_contrast:
        v_dir = n_pos[-1, :]
        vd_norm = float(np.linalg.norm(v_dir))
        if vd_norm > 1e-12:
            is_csep = any(abs(float(np.dot(v_dir, w))) > 1e-7 * vd_norm for w in witnesses)
            if not is_csep:
                vd_unit = v_dir / vd_norm
                for dir_sgn in (1.0, -1.0):
                    d_vec = dir_sgn * vd_unit
                    u_f = _nnls_small(R_act.T, -d_vec)
                    w_f = d_vec + R_act.T @ u_f
                    wn = float(np.linalg.norm(w_f))
                    if wn > 1e-8:
                        w_unit = w_f / wn
                        if float(np.dot(d_vec, w_unit)) > 1e-7 and float(np.min(R_act @ w_unit)) >= -1e-7:
                            is_csep = True
                            break

    info_mask = ~bmask
    n_info = int(np.sum(info_mask))
    if n_info == 0:
        return bmask, 0, True if check_contrast else False
    s_info = np.linalg.svd(Q_in[info_mask], compute_uv=False)
    tol_i = max(n_info, rk) * np.finfo(np.float64).eps * (float(s_info[0]) if s_info.size else 1.0)
    rank_info = int(np.sum(s_info > tol_i))
    df_g = max(n_info - rank_info, 0)
    return bmask, df_g, is_csep


def _analyze_bb_boundaries_batch(
    K_sub: np.ndarray,
    N_sub: np.ndarray,
    Q_full: np.ndarray,
    Q_null: np.ndarray,
    *,
    backend: str = "auto",
    n_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicated two-sided KKT boundary analysis for an (E_c, M_c) coverage block."""
    e_c, m_c = K_sub.shape
    sign_mat = np.zeros((e_c, m_c), dtype=np.int8)
    sign_mat[K_sub <= 0.0] = -1
    sign_mat[K_sub >= N_sub] = 1

    bmask_null = np.zeros((e_c, m_c), dtype=bool)
    bmask_full = np.zeros((e_c, m_c), dtype=bool)
    df_resid = np.full(e_c, max(m_c - Q_full.shape[1], 0), dtype=np.float64)
    is_csep = np.zeros(e_c, dtype=bool)

    # Fast path: skip events with strictly interior counts (majority of junctions)
    has_bd = np.any(sign_mat != 0, axis=1)
    bd_ev = np.flatnonzero(has_bd)
    if bd_ev.size == 0:
        return bmask_null, bmask_full, df_resid, is_csep

    # Fast O(E) bit-packed row deduplication for m_c <= 32 (avoids slow np.unique(axis=0))
    sign_bd = sign_mat[bd_ev]
    if m_c <= 32:
        codes = ((sign_bd + 1).astype(np.uint64) << (2 * np.arange(m_c, dtype=np.uint64))[None, :]).sum(axis=1)
        _, first_idx, inv = np.unique(codes, return_index=True, return_inverse=True)
        uniq_pats = sign_bd[first_idx]
        inv_1d = inv.reshape(-1)
    else:
        uniq_pats, inv_1d = _unique_rows_bytes(sign_bd)
    rk_full = Q_full.shape[1]

    bd_fn = _get_bb_ql_boundaries_fn(backend)
    if bd_fn is not None:
        n_pats = uniq_pats.shape[0]
        sp_c = np.ascontiguousarray(uniq_pats, dtype=np.int8)
        qf_c = np.ascontiguousarray(Q_full, dtype=np.float64)
        qn_c = np.ascontiguousarray(Q_null, dtype=np.float64) if Q_null.shape[1] > 0 else None
        out_bn = np.empty((n_pats, m_c), dtype=np.uint8)
        out_bf = np.empty((n_pats, m_c), dtype=np.uint8)
        out_df = np.empty(n_pats, dtype=np.float64)
        out_cs = np.empty(n_pats, dtype=np.uint8)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        rc = bd_fn(
            sp_c.ctypes.data_as(c_i8_p),
            qf_c.ctypes.data_as(c_f64_p),
            qn_c.ctypes.data_as(c_f64_p) if qn_c is not None else c_f64_p(),
            int(n_pats),
            int(m_c),
            int(rk_full),
            int(n_threads),
            out_bn.ctypes.data_as(c_u8_p),
            out_bf.ctypes.data_as(c_u8_p),
            out_df.ctypes.data_as(c_f64_p),
            out_cs.ctypes.data_as(c_u8_p),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_bb_ql_boundaries_f64 failed with status {rc}")
        bmask_null[bd_ev] = out_bn[inv_1d].astype(bool)
        bmask_full[bd_ev] = out_bf[inv_1d].astype(bool)
        df_resid[bd_ev] = out_df[inv_1d]
        is_csep[bd_ev] = out_cs[inv_1d].astype(bool)
        return bmask_null, bmask_full, df_resid, is_csep

    # Pure-NumPy fallback with vectorized Gram full-rank fast skip
    n_pats = uniq_pats.shape[0]
    int_u = (uniq_pats == 0).astype(np.float64)
    q_outer = (Q_full[:, :, None] * Q_full[:, None, :]).reshape(m_c, rk_full * rk_full)
    g_u = (int_u @ q_outer).reshape(n_pats, rk_full, rk_full)
    eigs_u = np.linalg.eigvalsh(0.5 * (g_u + np.swapaxes(g_u, 1, 2)))
    maybe_def = (eigs_u[:, -1] <= 0.0) | (eigs_u[:, 0] <= 1e-8 * eigs_u[:, -1])

    for p_idx in np.flatnonzero(maybe_def):
        s_pat = uniq_pats[p_idx]
        ev_sel = bd_ev[inv_1d == p_idx]
        bf, df_g, csep_flag = _analyze_bb_boundary_pattern(Q_full, s_pat, check_contrast=True)
        if np.any(bf):
            bn, _, _ = _analyze_bb_boundary_pattern(Q_null, s_pat, check_contrast=False)
            if np.any(bn & (~bf)):
                bf = bf | bn
                info_m = ~bf
                n_info = int(np.sum(info_m))
                if n_info == 0:
                    df_g = 0
                    csep_flag = True
                else:
                    s_info = np.linalg.svd(Q_full[info_m], compute_uv=False)
                    tol_i = max(n_info, rk_full) * np.finfo(np.float64).eps * (float(s_info[0]) if s_info.size else 1.0)
                    df_g = max(n_info - int(np.sum(s_info > tol_i)), 0)
            bmask_null[ev_sel] = bn
        bmask_full[ev_sel] = bf
        df_resid[ev_sel] = float(df_g)
        is_csep[ev_sel] = csep_flag

    return bmask_null, bmask_full, df_resid, is_csep


def run_splicing_ql_bb_de(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    gene_ids: np.ndarray | list[str] | None = None,
    case_mask: np.ndarray | None = None,
    ctrl_mask: np.ndarray | None = None,
    alpha_fdr: float = 0.05,
    eb_robust: bool = True,
    allow_underdispersion: bool = False,
    underdisp_floor: float = 0.2,
    d0_cap: float = 50.0,
    max_iter: int = 50,
    tol: float = 1e-11,
    backend: str = "auto",
    n_threads: int = 0,
    stage_r_method: str = "generic",
    ihw_covariate: np.ndarray | None = None,
    exact_perm: bool = False,
    return_donor_evidence: bool = False,
    max_perms: int = 131072,
    perm_seed: int = 0,
    feature_ids: np.ndarray | list[str] | None = None,
    donor_ids: np.ndarray | list[str] | None = None,
) -> dict[str, object]:
    """QuickMAFFS v3.0 Beta-Binomial Quasi-Deviance LRT + Trended Robust EB Splicing Engine (QL-BB-HC2).

    Replaces the v1.0 Wald test (which suffers complete-separation SE explosion on 0-vs-positive
    cryptic splice sites) with an exact nested paired-isoform Quasi-Beta-Binomial profile deviance
    LRT, two-sided KKT recession-cone boundary df (Lun & Smyth 2017), trended Winsorized log-F
    Smyth empirical Bayes moderation (Phipson et al. 2016), exact Binomial shot-noise variance floor,
    mean-decoupled null-weight deviance-residual HC2 sandwich guard (unclustered), null-weight
    Bell-McCaffrey CR2 + ``matrix_eb_cr2`` donor/patient moderation (clustered), and Pillar B
    exact discrete conditional overdispersed Beta-Binomial tail guard (``p_BB-cond``) with
    total-count-consistent Bartlett scaling for continuous predictors. Zero SciPy.

    Optional ``ihw_covariate`` must be strictly null-ancillary (a deterministic function of
    condition-pooled counts or fixed external genomic annotation; never contrast outputs or
    evaluation cryptic labels).
    """
    from ..ql_deviance import _as_real_array, _lowess_trend_pure, _smyth_eb_robust

    K_raw = _as_real_array(k_inc, "k_inc")
    N_raw = _as_real_array(n_tot, "n_tot")
    X_arr = _as_real_array(X, "X")
    c_arr = _as_real_array(contrast, "contrast").reshape(-1)

    if K_raw.ndim != 2 or N_raw.ndim != 2 or K_raw.shape != N_raw.shape:
        raise ValueError(f"k_inc {K_raw.shape} and n_tot {N_raw.shape} must be matching 2D (E, N) arrays.")
    if K_raw.size > 0:
        both_fin = np.isfinite(K_raw) & np.isfinite(N_raw)
        if bool(np.any(both_fin & (K_raw > N_raw))):
            raise ValueError(
                "Invalid splicing counts: k_inc exceeds n_tot (k_inc must satisfy k_inc <= n_tot wherever finite)."
            )
    if X_arr.ndim != 2:
        raise ValueError(f"Design matrix X must be 2D, got shape {X_arr.shape}.")
    E, N = K_raw.shape
    F = X_arr.shape[1]
    if N < 2 or F < 1:
        raise ValueError(f"run_splicing_ql_bb_de requires N >= 2 and F >= 1, got N={N}, F={F}.")
    if X_arr.shape != (N, F) or c_arr.shape != (F,):
        raise ValueError(f"Design matrix X {X_arr.shape} or contrast {c_arr.shape} incompatible with N={N}, F={F}.")
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(c_arr)):
        raise ValueError("Design matrix X and contrast must be finite.")
    if not np.any(c_arr != 0.0):
        raise ValueError("Contrast vector must be nonzero.")
    if backend not in ("auto", "native", "python", "numpy"):
        raise ValueError(f"backend must be one of 'auto', 'native', 'python', 'numpy', got {backend!r}.")
    if isinstance(alpha_fdr, (bool, np.bool_)) or not (0.0 < float(alpha_fdr) < 1.0):
        raise ValueError(f"alpha_fdr must be in (0, 1), got {alpha_fdr!r}.")
    if isinstance(d0_cap, (bool, np.bool_)) or not (math.isfinite(float(d0_cap)) and float(d0_cap) >= 0.0):
        raise ValueError(f"d0_cap must be a finite non-negative float, got {d0_cap!r}.")
    if isinstance(underdisp_floor, (bool, np.bool_)) or not (0.0 < float(underdisp_floor) <= 1.0):
        raise ValueError(f"underdisp_floor must be in (0, 1], got {underdisp_floor!r}.")
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if isinstance(max_iter, (bool, np.bool_)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    if isinstance(tol, (bool, np.bool_)) or not (math.isfinite(float(tol)) and float(tol) > 0.0):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")

    grp_inv: np.ndarray | None = None
    k_groups = 1
    if groups is not None:
        grp_clean = _validate_unit_ids(groups, "groups")
        if grp_clean.ndim != 1 or grp_clean.shape[0] != N:
            raise ValueError(f"groups must be 1D of length N={N}, got shape {grp_clean.shape}.")
        _, grp_inv = np.unique(grp_clean, return_inverse=True)
        grp_inv = grp_inv.astype(np.int64)
        k_groups = int(np.max(grp_inv)) + 1

    cl_ids: np.ndarray | None = None
    n_clusters = 0
    if clusters is not None:
        cl_clean = _validate_unit_ids(clusters, "clusters")
        if cl_clean.ndim != 1 or cl_clean.shape[0] != N:
            raise ValueError(f"clusters must be 1D of length N={N}, got shape {cl_clean.shape}.")
        _, cl_inv = np.unique(cl_clean, return_inverse=True)
        cl_ids = cl_inv.astype(np.int32)
        n_clusters = int(np.max(cl_ids)) + 1
        if n_clusters < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")

    # Empty event matrix fast path
    if E == 0:
        if ihw_covariate is not None:
            _validate_splicing_ihw_covariate(
                ihw_covariate, 0, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), K_raw, N_raw,
            )
        empty_f = np.zeros(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_ihw = {
            "q_ihw": empty_f.copy(),
            "weights": empty_f.copy(),
            "rejected": empty_b.copy(),
            "p_weighted": empty_f.copy(),
            "bin_ids": np.zeros(0, dtype=np.int64),
            "n_bins": 1,
            "alpha": float(alpha_fdr),
            "used_fallback": True,
        }
        stage_r_empty = (
            stage_r_gene_dtu(empty_f, gene_ids=gene_ids, alpha=float(alpha_fdr), method=stage_r_method)
            if gene_ids is not None
            else None
        )
        return {
            "delta_logit": empty_f.copy(),
            "lfc_logit": empty_f.copy(),
            "se_logit": empty_f.copy(),
            "delta_psi": empty_f.copy(),
            "dpsi": empty_f.copy(),
            "psi_ctrl": empty_f.copy(),
            "psi_case": empty_f.copy(),
            "t_stat": empty_f.copy(),
            "f_stat": empty_f.copy(),
            "delta_deviance": empty_f.copy(),
            "df_eff": empty_f.copy(),
            "df_resid": empty_f.copy(),
            "df_prior": empty_f.copy(),
            "s2_ql_raw": empty_f.copy(),
            "s2_ql_post": empty_f.copy(),
            "phi_trend": np.zeros((0, k_groups), dtype=np.float64),
            "r_hc2": empty_f.copy(),
            "df_hc2_null": empty_f.copy(),
            "bf_w": empty_f.copy(),
            "p_bb_cond": empty_f.copy(),
            "p_raw": empty_f.copy(),
            "q_bh": empty_f.copy(),
            "q_ihw": empty_f.copy(),
            "ihw": empty_ihw,
            "testable": empty_b.copy(),
            "valid_event": empty_b.copy(),
            "is_contrast_sep": empty_b.copy(),
            "has_boundary": empty_b.copy(),
            "p_emp_null": empty_f.copy(),
            "q_emp_null": empty_f.copy(),
            "empirical_null": efron_empirical_null(empty_f, empty_f, testable=empty_b),
            "stageR": stage_r_empty,
            "aberrant_drivers": None,
            "donor_evidence": None,
            "method": "ql_bb",
            "fit": {
                "beta": np.zeros((0, F), dtype=np.float64),
                "converged": empty_b.copy(),
                "testable": empty_b.copy(),
                "valid_event": empty_b.copy(),
                "d0_global": 0.0,
                "bf_w_prior": 1.0,
            },
        }

    # --- Step 1: Event Validity & Deduplicated Coverage-Pattern Nested Bases ---
    row_ok = np.all(
        np.isfinite(K_raw) & np.isfinite(N_raw) & (N_raw >= 0.0) & (K_raw >= 0.0) & (K_raw <= N_raw),
        axis=1,
    )
    cov_mask = (N_raw > 0.0) & row_ok[:, None]
    sum_n_all = np.sum(np.where(cov_mask, N_raw, 0.0), axis=1)
    non_const = row_ok & np.any(cov_mask & (K_raw > 0.0), axis=1) & np.any(cov_mask & (K_raw < N_raw), axis=1)

    # Restrict clustered IDs strictly to covered samples (row-deletion invariant!)
    if cl_ids is not None:
        any_cov_sample = np.any(cov_mask[non_const], axis=0) if np.any(non_const) else np.any(cov_mask, axis=0)
        if np.any(any_cov_sample):
            uniq_cov_cl, inv_cov_cl = np.unique(cl_ids[any_cov_sample], return_inverse=True)
            if uniq_cov_cl.size >= 2:
                if donor_ids is not None and len(donor_ids) >= n_clusters:
                    donor_ids = [donor_ids[int(u)] for u in uniq_cov_cl]
                cl_ids_eff = np.full(N, -1, dtype=np.int32)
                cl_ids_eff[any_cov_sample] = inv_cov_cl.astype(np.int32)
                cl_ids = cl_ids_eff
                n_clusters = int(uniq_cov_cl.size)

    # Group non-constant valid events by unique sample-coverage mask (fast O(E) bit-pack for N <= 64)
    nc_idx = np.flatnonzero(non_const)
    if nc_idx.size > 0:
        cov_nc = cov_mask[nc_idx]
        if N <= 64:
            cov_codes = (cov_nc.astype(np.uint64) << np.arange(N, dtype=np.uint64)[None, :]).sum(axis=1)
            ord_c = np.argsort(cov_codes, kind="mergesort")
            codes_s = cov_codes[ord_c]
            split_pts = np.flatnonzero(codes_s[1:] != codes_s[:-1]) + 1
            groups_ord = np.split(ord_c, split_pts)
            pat_groups = [(cov_nc[g[0]], nc_idx[g]) for g in groups_ord]
        else:
            patterns, pat_inv_1d = _unique_rows_bytes(cov_nc)
            ord_c = np.argsort(pat_inv_1d, kind="mergesort")
            inv_s = pat_inv_1d[ord_c]
            split_pts = np.flatnonzero(inv_s[1:] != inv_s[:-1]) + 1
            groups_ord = np.split(ord_c, split_pts)
            pat_groups = [(patterns[int(pat_inv_1d[g[0]])], nc_idx[g]) for g in groups_ord]
    else:
        pat_groups = []

    need_sample_scores = bool(return_donor_evidence or exact_perm)
    any_cov_null_bb = np.any(cov_mask[non_const], axis=0) if np.any(non_const) else np.any(cov_mask, axis=0)
    cols_g_bb = np.flatnonzero(any_cov_null_bb)
    basis_g_bb = (
        _build_covered_nested_basis(X_arr, c_arr, cols_g_bb, allow_saturated=True)
        if (need_sample_scores and cols_g_bb.size >= 2)
        else None
    )
    pos_in_g_bb = np.full(N, -1, dtype=np.int64)
    if cols_g_bb.size > 0:
        pos_in_g_bb[cols_g_bb] = np.arange(cols_g_bb.size, dtype=np.int64)

    blocks: list[dict[str, object]] = []
    null_blocks_bb: list[dict[str, object]] = []
    valid_event = np.zeros(E, dtype=bool)
    valid_null_ev = np.zeros(E, dtype=bool)
    df_resid_g = np.full(E, np.nan, dtype=np.float64)
    is_contrast_sep = np.zeros(E, dtype=bool)
    has_boundary_full = np.zeros(E, dtype=bool)
    alpha_c_ev = np.full(E, np.nan, dtype=np.float64)
    has_binary_ev = np.zeros(E, dtype=bool)
    s0_arm_ev = np.zeros(E, dtype=np.float64)
    s1_arm_ev = np.zeros(E, dtype=np.float64)
    n0_arm_ev = np.zeros(E, dtype=np.float64)
    n1_arm_ev = np.zeros(E, dtype=np.float64)

    for mask_c, ev_all_p in pat_groups:
        if not np.any(mask_c) or ev_all_p.size == 0:
            continue
        cols_c = np.flatnonzero(mask_c)
        K_sub = np.ascontiguousarray(K_raw[np.ix_(ev_all_p, cols_c)], dtype=np.float64)
        N_sub = np.ascontiguousarray(N_raw[np.ix_(ev_all_p, cols_c)], dtype=np.float64)

        # Strictly arm-blind restricted-null block (independent of full-contrast estimability!)
        if need_sample_scores and basis_g_bb is not None:
            loc_c = pos_in_g_bb[cols_c]
            q_null_g_bb = basis_g_bb["Q_null"]
            m_c = int(cols_c.size)
            if q_null_g_bb.shape[1] == 0:
                q_null_c = np.zeros((m_c, 0), dtype=np.float64)
                bn_inner_c = np.zeros((ev_all_p.size, m_c), dtype=bool)
                bn_null_c = bn_inner_c
            else:
                M_c = q_null_g_bb[loc_c, :]
                u_m, s_m, _ = np.linalg.svd(M_c, full_matrices=False)
                # Threshold relative to ||Q_null_g||_2 == 1.0 (not local roundoff s_max_m ~ 1e-16)
                tol_null_m = max(q_null_g_bb.shape) * 1e-12
                keep_m = s_m > tol_null_m
                q_null_c = np.ascontiguousarray(u_m[:, keep_m], dtype=np.float64)
                if q_null_c.shape[1] == 0:
                    bn_inner_c = np.zeros((ev_all_p.size, m_c), dtype=bool)
                    bn_null_c = bn_inner_c
                else:
                    bn_inner_c, bn_null_c, _, _ = _analyze_bb_boundaries_batch(
                        K_sub, N_sub, q_null_c, q_null_c[:, :-1],
                        backend=backend, n_threads=int(n_threads),
                    )
            valid_null_ev[ev_all_p] = True
            null_blocks_bb.append(
                {
                    "ev": ev_all_p,
                    "cols": cols_c,
                    "loc_c": loc_c,
                    "K_sub": K_sub,
                    "N_sub": N_sub,
                    "Q_null_c": q_null_c,
                    "bn_inner": bn_inner_c,
                    "bn_null": bn_null_c,
                }
            )

        basis = _build_covered_nested_basis(X_arr, c_arr, cols_c)
        if basis is None:
            continue

        bn_sub, bf_sub, df_sub, csep_sub = _analyze_bb_boundaries_batch(
            K_sub, N_sub, basis["Q_full"], basis["Q_null"],
            backend=backend, n_threads=int(n_threads),
        )

        # Strictly GL(F)-invariant binary / stratified-binary arm detection for Pillar B
        arm_flag_c = _detect_binary_contrast_arms(basis["Q_full"], basis["Q_null"])
        if arm_flag_c is not None:
            has_binary_ev[ev_all_p] = True
            a0_m = arm_flag_c == 0
            a1_m = arm_flag_c == 1
            s0_arm_ev[ev_all_p] = np.sum(K_sub[:, a0_m], axis=1)
            s1_arm_ev[ev_all_p] = np.sum(K_sub[:, a1_m], axis=1)
            n0_arm_ev[ev_all_p] = np.sum(N_sub[:, a0_m], axis=1)
            n1_arm_ev[ev_all_p] = np.sum(N_sub[:, a1_m], axis=1)

        cl_sub_c = None
        if cl_ids is not None:
            cl_sub_c = cl_ids[cols_c]

        valid_event[ev_all_p] = True
        df_resid_g[ev_all_p] = df_sub
        is_contrast_sep[ev_all_p] = csep_sub
        has_boundary_full[ev_all_p] = np.any(bf_sub, axis=1)
        alpha_c_ev[ev_all_p] = float(basis["alpha_c"])
        blocks.append(
            {
                "ev": ev_all_p,
                "cols": cols_c,
                "K_sub": K_sub,
                "N_sub": N_sub,
                "Q_full": basis["Q_full"],
                "Q_null": basis["Q_null"],
                "rank": basis["rank"],
                "alpha_c": basis["alpha_c"],
                "M_beta": basis["M_beta"],
                "bmask_null": bn_sub,
                "bmask_full": bf_sub,
                "csep": csep_sub,
                "cl_sub": cl_sub_c,
                "arm_flag": arm_flag_c,
            }
        )

    # --- Step 2: Pass 1 (Exact Binomial Fit) -> Cohort/Group-Level Trended phi_trend ---
    mean_v0 = np.full(E, np.nan, dtype=np.float64)
    x_info = np.full(E, np.nan, dtype=np.float64)
    phi_raw_grp = np.full((E, k_groups), np.nan, dtype=np.float64)
    phi_raw_pool = np.full(E, np.nan, dtype=np.float64)
    conv_p1 = np.zeros(E, dtype=bool)

    for blk in blocks:
        ev = blk["ev"]
        cols = blk["cols"]
        K_sub = blk["K_sub"]
        N_sub = blk["N_sub"]
        phi_zero = np.zeros(ev.size, dtype=np.float64)
        p1 = _bb_ql_profile_dispatch(
            K_sub, N_sub, blk["Q_full"], blk["Q_null"], phi_zero,
            blk["bmask_null"], blk["bmask_full"], blk["csep"], None, 0,
            int(max_iter), float(tol), False, True, backend, int(n_threads),
        )
        conv_p1[ev] = p1["conv_null"] & p1["conv_full"]
        psi0 = p1["psi_null"]
        psif = p1["psi_full"]
        hatf = p1["hat_full"]
        bf_sub = blk["bmask_full"]

        v0_mat = N_sub * psi0 * (1.0 - psi0)
        mv0 = np.mean(v0_mat, axis=1)
        mean_v0[ev] = mv0
        x_info[ev] = np.log1p(np.maximum(mv0, 0.0))

        # Leverage-corrected unclipped paired-NB dispersion ratio (no per-event shrinkage/double-dipping)
        pq_f = psif * (1.0 - psif)
        v_bin_f = N_sub * pq_f
        elig_cell = (~bf_sub) & (N_sub > 1.0) & (v_bin_f > 1e-9) & np.isfinite(hatf) & (hatf < 0.99)
        omh = np.where(elig_cell, 1.0 - hatf, 0.0)
        r2_bin = np.where(elig_cell, ((K_sub - N_sub * psif) ** 2) / np.maximum(v_bin_f, 1e-300), 0.0)
        num_cell = np.where(elig_cell, r2_bin - omh, 0.0)
        den_cell = np.where(elig_cell, omh * 2.0 * (N_sub - 1.0) * pq_f, 0.0)

        num_p = np.sum(num_cell, axis=1)
        den_p = np.sum(den_cell, axis=1)
        ok_p = den_p > 1e-12
        if np.any(ok_p):
            phi_raw_pool[ev[ok_p]] = num_p[ok_p] / den_p[ok_p]

        if grp_inv is not None:
            g_cols = grp_inv[cols]
            for gk in range(k_groups):
                m_gk = g_cols == gk
                if not np.any(m_gk):
                    continue
                nk = np.sum(num_cell[:, m_gk], axis=1)
                dk = np.sum(den_cell[:, m_gk], axis=1)
                ok_k = dk > 1e-12
                if np.any(ok_k):
                    phi_raw_grp[ev[ok_k], gk] = nk[ok_k] / dk[ok_k]
        else:
            phi_raw_grp[ev, 0] = phi_raw_pool[ev]

    def _fit_trended_phi(x_all: np.ndarray, phi_raw_1d: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
        elig = base_mask & np.isfinite(x_all) & np.isfinite(phi_raw_1d)
        n_el = int(np.sum(elig))
        if n_el < 10:
            val = float(np.median(phi_raw_1d[elig])) if n_el > 0 else 0.0
            return np.full(E, float(np.clip(val, 0.0, 20.0)), dtype=np.float64)
        xe = x_all[elig]
        pe = phi_raw_1d[elig]
        n_bins = min(10, max(1, n_el // 50))
        if n_bins <= 1:
            val = float(np.clip(np.median(pe), 0.0, 20.0))
            return np.full(E, val, dtype=np.float64)
        edges = np.quantile(xe, np.linspace(0.0, 1.0, n_bins + 1))
        knots_x: list[float] = []
        knots_p: list[float] = []
        for b in range(n_bins):
            if b < n_bins - 1:
                mb = (xe >= edges[b]) & (xe < edges[b + 1])
            else:
                mb = (xe >= edges[b]) & (xe <= edges[b + 1])
            if int(np.sum(mb)) >= 5:
                knots_x.append(float(np.median(xe[mb])))
                knots_p.append(float(np.clip(np.median(pe[mb]), 0.0, 20.0)))
        if len(knots_x) < 2:
            val = float(np.clip(np.median(pe), 0.0, 20.0))
            return np.full(E, val, dtype=np.float64)
        kx = np.asarray(knots_x, dtype=np.float64)
        kp = np.asarray(knots_p, dtype=np.float64)
        ord_k = np.argsort(kx)
        kx = kx[ord_k]
        kp = kp[ord_k]
        x_eval = np.where(np.isfinite(x_all), x_all, float(np.median(xe)))
        return np.clip(np.interp(x_eval, kx, kp), 0.0, 20.0)

    disp_base_mask = valid_event & conv_p1 & (~has_boundary_full) & (~is_contrast_sep) & (mean_v0 >= 0.25)
    if int(np.sum(disp_base_mask)) < 10:
        disp_base_mask = valid_event & conv_p1 & (~is_contrast_sep) & np.isfinite(mean_v0)
    phi_trend_pool = _fit_trended_phi(x_info, phi_raw_pool, disp_base_mask)
    phi_trend_null: np.ndarray | None = None
    sample_scores_ev = np.zeros((E, N), dtype=np.float64) if need_sample_scores else None
    sample_scores_signed_ev = np.zeros((E, N), dtype=np.float64) if need_sample_scores else None
    conv_null_p2 = np.zeros(E, dtype=bool)
    if need_sample_scores and basis_g_bb is not None and null_blocks_bb:
        # Strictly arm-blind restricted-null dispersion & randomization scores computed solely on
        # `null_blocks_bb` (all non-constant coverage patterns, decoupled from full-contrast estimability).
        phi_raw_null = np.full(E, np.nan, dtype=np.float64)
        mean_v0_null = np.full(E, np.nan, dtype=np.float64)
        x_info_null = np.full(E, np.nan, dtype=np.float64)
        conv_null_p1 = np.zeros(E, dtype=bool)
        has_boundary_null = np.zeros(E, dtype=bool)
        for nblk in null_blocks_bb:
            ev_n = nblk["ev"]
            K_n = nblk["K_sub"]
            N_n = nblk["N_sub"]
            Q_nc = nblk["Q_null_c"]
            bn_n = nblk["bn_null"]
            rk_nc = Q_nc.shape[1]
            if rk_nc == 0:
                psi0_n = np.full_like(K_n, 0.5)
                hat0_n = np.zeros_like(K_n)
                conv0_n = np.ones(ev_n.size, dtype=bool)
            else:
                p1n = _bb_ql_profile_dispatch(
                    K_n, N_n, Q_nc, Q_nc[:, :-1], np.zeros(ev_n.size, dtype=np.float64),
                    nblk["bn_inner"], bn_n, np.zeros(ev_n.size, dtype=bool), None, 0,
                    int(max_iter), float(tol), False, True, backend, int(n_threads),
                )
                psi0_n = p1n["psi_full"]
                hat0_n = p1n["hat_full"]
                conv0_n = p1n["conv_full"]
            nblk["psi0_p1"] = psi0_n
            nblk["conv0_p1"] = conv0_n
            conv_null_p1[ev_n] = conv0_n
            has_boundary_null[ev_n] = np.any(bn_n, axis=1)
            pq_0 = psi0_n * (1.0 - psi0_n)
            v_bin_0 = N_n * pq_0
            mv0_n = np.mean(v_bin_0, axis=1)
            mean_v0_null[ev_n] = mv0_n
            x_info_null[ev_n] = np.log1p(np.maximum(mv0_n, 0.0))
            elig_0 = (~bn_n) & (N_n > 1.0) & (v_bin_0 > 1e-9) & np.isfinite(hat0_n) & (hat0_n < 0.99)
            omh_0 = np.where(elig_0, 1.0 - hat0_n, 0.0)
            r2_0 = np.where(elig_0, ((K_n - N_n * psi0_n) ** 2) / np.maximum(v_bin_0, 1e-300), 0.0)
            num_p0 = np.sum(np.where(elig_0, r2_0 - omh_0, 0.0), axis=1)
            den_p0 = np.sum(np.where(elig_0, omh_0 * 2.0 * (N_n - 1.0) * pq_0, 0.0), axis=1)
            ok_p0 = den_p0 > 1e-12
            if np.any(ok_p0):
                phi_raw_null[ev_n[ok_p0]] = num_p0[ok_p0] / den_p0[ok_p0]

        disp_base_null_mask = valid_null_ev & conv_null_p1 & (~has_boundary_null) & (mean_v0_null >= 0.25)
        if int(np.sum(disp_base_null_mask)) < 10:
            disp_base_null_mask = valid_null_ev & conv_null_p1 & np.isfinite(mean_v0_null)
        phi_trend_null = _fit_trended_phi(x_info_null, phi_raw_null, disp_base_null_mask)

        u_dir_g_bb = basis_g_bb["Q_full"][:, -1]
        for nblk in null_blocks_bb:
            ev_n = nblk["ev"]
            cols_n = nblk["cols"]
            loc_n = nblk["loc_c"]
            K_n = nblk["K_sub"]
            N_n = nblk["N_sub"]
            Q_nc = nblk["Q_null_c"]
            bn_n = nblk["bn_null"]
            rk_nc = Q_nc.shape[1]
            phi_null_blk = np.ascontiguousarray(phi_trend_null[ev_n], dtype=np.float64)
            if rk_nc == 0:
                psi0_sc = nblk["psi0_p1"]
                conv_null_p2[ev_n] = True
            elif np.all(phi_null_blk == 0.0):
                psi0_sc = nblk["psi0_p1"]
                conv_null_p2[ev_n] = nblk["conv0_p1"]
            else:
                p2n = _bb_ql_profile_dispatch(
                    K_n, N_n, Q_nc, Q_nc[:, :-1], phi_null_blk,
                    nblk["bn_inner"], bn_n, np.zeros(ev_n.size, dtype=bool), None, 0,
                    int(max_iter), float(tol), False, False, backend, int(n_threads),
                )
                psi0_sc = p2n["psi_full"]
                conv_null_p2[ev_n] = p2n["conv_full"]
            q0_sc = 1.0 - psi0_sc
            phi_sc_m = phi_null_blk[:, None]
            pe_sc = np.where((N_n > 1.0) & (phi_sc_m > 0.0), phi_sc_m * ((N_n - 1.0) / np.maximum(N_n, 1.0)), 0.0)
            fac_sc = np.where(
                pe_sc > 0.0,
                q0_sc / (1.0 + pe_sc * (N_n * psi0_sc)) + psi0_sc / (1.0 + pe_sc * (N_n * q0_sc)),
                1.0,
            )
            diff_sc = K_n * q0_sc - (N_n - K_n) * psi0_sc
            u0_sc = diff_sc * fac_sc
            w0_sc = (N_n * psi0_sc * q0_sc) * fac_sc
            sc_u = np.where((~bn_n) & (w0_sc > 1e-30), u0_sc / np.sqrt(np.maximum(w0_sc, 1e-30)), 0.0)
            sample_scores_ev[np.ix_(ev_n, cols_n)] = sc_u
            sample_scores_signed_ev[np.ix_(ev_n, cols_n)] = sc_u * u_dir_g_bb[loc_n][None, :]
    elif need_sample_scores:
        phi_trend_null = np.zeros(E, dtype=np.float64)
    phi_trend_grp = np.empty((E, k_groups), dtype=np.float64)
    if grp_inv is not None and k_groups > 1:
        for gk in range(k_groups):
            n_gk = int(np.sum(disp_base_mask & np.isfinite(phi_raw_grp[:, gk])))
            if n_gk >= 10:
                phi_trend_grp[:, gk] = _fit_trended_phi(x_info, phi_raw_grp[:, gk], disp_base_mask)
            else:
                phi_trend_grp[:, gk] = phi_trend_pool
    else:
        phi_trend_grp[:, 0] = phi_trend_pool

    # --- Step 3: Pass 2 (Paired-NB Profile Deviance + Null-Weight HC2 / CR2) ---
    dev_null = np.full(E, np.nan, dtype=np.float64)
    dev_full = np.full(E, np.nan, dtype=np.float64)
    delta_dev = np.full(E, np.nan, dtype=np.float64)
    pear_full = np.full(E, np.nan, dtype=np.float64)
    bin_floor = np.ones(E, dtype=np.float64)
    null_score = np.full(E, np.nan, dtype=np.float64)
    r_hc2_null = np.full(E, np.nan, dtype=np.float64)
    df_hc2_null = np.full(E, np.nan, dtype=np.float64)
    v_model_null = np.full(E, np.nan, dtype=np.float64)
    cluster_scores = np.zeros((E, n_clusters), dtype=np.float64) if cl_ids is not None else None
    cluster_rep = np.ones(E, dtype=bool) if cl_ids is None else np.zeros(E, dtype=bool)
    csep_s2_cl = np.full(E, np.nan, dtype=np.float64)
    csep_df_cl = np.zeros(E, dtype=np.float64)
    conv_all = np.zeros(E, dtype=bool)
    beta_out = np.full((E, F), np.nan, dtype=np.float64)
    delta_logit = np.full(E, np.nan, dtype=np.float64)
    sum_v0_info = np.full(E, np.nan, dtype=np.float64)
    e0_null_ev = np.zeros(E, dtype=np.float64)
    e1_null_ev = np.zeros(E, dtype=np.float64)
    e_eff_bart_ev = np.full(E, np.nan, dtype=np.float64)

    for blk in blocks:
        ev = blk["ev"]
        cols = blk["cols"]
        K_sub = blk["K_sub"]
        N_sub = blk["N_sub"]
        if grp_inv is not None and k_groups > 1:
            g_cols = grp_inv[cols]
            phi_blk = np.ascontiguousarray(phi_trend_grp[np.ix_(ev, g_cols)], dtype=np.float64)
        else:
            phi_blk = np.ascontiguousarray(phi_trend_grp[ev, 0], dtype=np.float64)

        p2 = _bb_ql_profile_dispatch(
            K_sub, N_sub, blk["Q_full"], blk["Q_null"], phi_blk,
            blk["bmask_null"], blk["bmask_full"], blk["csep"],
            blk["cl_sub"], n_clusters if cl_ids is not None else 0,
            int(max_iter), float(tol), True, False, backend, int(n_threads),
        )
        dn = p2["dev_null"]
        df_v = p2["dev_full"]
        dev_null[ev] = dn
        dev_full[ev] = df_v
        delta_dev[ev] = np.maximum(dn - df_v, 0.0)
        pear_full[ev] = p2["pear_full"]
        bin_floor[ev] = np.clip(np.where(np.isfinite(p2["bin_floor"]), p2["bin_floor"], 1.0), 1e-12, 1.0)
        null_score[ev] = p2["null_score"]
        r_hc2_null[ev] = p2["r_hc2_null"]
        df_hc2_null[ev] = p2["df_hc2_null"]
        v_model_null[ev] = p2["v_model_null"]
        conv_all[ev] = p2["conv_null"] & p2["conv_full"]

        if cl_ids is not None:
            cluster_rep[ev] = p2["cluster_rep"]
            csep_s2_cl[ev] = p2["csep_s2_cl"]
            csep_df_cl[ev] = p2["csep_df_cl"]
            if p2["cluster_scores"] is not None:
                cluster_scores[ev] = p2["cluster_scores"]

        # Recompute null-fitted expected information strictly on informative rows (for underdispersion floor)
        psi0_p2 = p2["psi_null"]
        v0_p2 = np.where(~blk["bmask_full"], N_sub * psi0_p2 * (1.0 - psi0_p2), 0.0)
        sum_v0_info[ev] = np.sum(v0_p2, axis=1)

        # Pillar B null expectations & Bartlett effective count + optional exchangeable sample scores
        phi_mat = phi_blk if phi_blk.ndim == 2 else phi_blk[:, None]
        phi_eff_b = np.where((N_sub > 1.0) & (phi_mat > 0.0), phi_mat * ((N_sub - 1.0) / np.maximum(N_sub, 1.0)), 0.0)
        q0_p2 = 1.0 - psi0_p2
        mu1_0 = N_sub * psi0_p2
        mu2_0 = N_sub * q0_p2
        fac0_b = np.where(
            phi_eff_b > 0.0,
            q0_p2 / (1.0 + phi_eff_b * mu1_0) + psi0_p2 / (1.0 + phi_eff_b * mu2_0),
            1.0,
        )
        w0_ex = (N_sub * psi0_p2 * q0_p2) * fac0_b
        arm_flag_b = blk["arm_flag"]
        if arm_flag_b is not None:
            a0_m = arm_flag_b == 0
            a1_m = arm_flag_b == 1
            e0_null_ev[ev] = np.sum(mu1_0[:, a0_m], axis=1)
            e1_null_ev[ev] = np.sum(mu1_0[:, a1_m], axis=1)
        else:
            u_dir_b = blk["Q_full"][:, -1]
            s_info = w0_ex * (u_dir_b[None, :] ** 2)
            s_tot_i = np.sum(s_info, axis=1, keepdims=True)
            p_sh = np.where(s_tot_i > 0.0, s_info / np.maximum(s_tot_i, 1e-300), 0.0)
            min_mu = np.minimum(mu1_0, mu2_0)
            denom_b = np.sum(np.where(min_mu > 1e-12, (p_sh * p_sh) / np.maximum(min_mu, 1e-12), 0.0), axis=1)
            e_eff_bart_ev[ev] = np.where(denom_b > 0.0, 1.0 / np.maximum(denom_b, 1e-300), np.nan)

        g_full = p2["gamma_full"]
        beta_out[ev] = g_full @ blk["M_beta"].T
        g_canon = g_full[:, -1].copy()
        # Scale-equivariant direction guard in canonical Q_full space (before scaling by alpha_c)
        ns_b = p2["null_score"]
        near_zero_sep = blk["csep"] & (np.abs(g_canon) < 1e-12) & (ns_b != 0.0)
        if np.any(near_zero_sep):
            g_canon[near_zero_sep] = np.sign(ns_b[near_zero_sep]) * 1e-12
        delta_logit[ev] = float(blk["alpha_c"]) * g_canon

    # --- Step 4: Trended Robust Winsorized Log-F Smyth Empirical Bayes ---
    testable = valid_event & conv_all & np.isfinite(delta_dev) & np.isfinite(dev_full) & np.isfinite(df_resid_g)
    if cl_ids is not None:
        testable &= cluster_rep

    has_df = testable & (df_resid_g >= 1.0)
    s2_ql_raw = np.full(E, np.nan, dtype=np.float64)
    s2_ql_raw[has_df] = np.maximum(dev_full[has_df] / df_resid_g[has_df], 1e-4)

    eb_base = (
        testable
        & (~has_boundary_full)
        & (~is_contrast_sep)
        & np.isfinite(s2_ql_raw)
        & (s2_ql_raw > 0.0)
        & (df_resid_g >= 1.0)
        & (mean_v0 >= 0.5)
    )
    if int(np.sum(eb_base)) < 10:
        eb_base = (
            testable
            & (~is_contrast_sep)
            & np.isfinite(s2_ql_raw)
            & (s2_ql_raw > 0.0)
            & (df_resid_g >= 1.0)
        )

    # Restrict Winsorized log-F fit to the modal full-coverage df when >= 50 events share it
    eb_fit_mask = eb_base.copy()
    if int(np.sum(eb_base)) >= 50:
        dfs_b, cnts_b = np.unique(df_resid_g[eb_base], return_counts=True)
        modal_df = float(dfs_b[int(np.argmax(cnts_b))])
        modal_mask = eb_base & (df_resid_g == modal_df)
        if int(np.sum(modal_mask)) >= 50:
            eb_fit_mask = modal_mask

    n_eb_fit = int(np.sum(eb_fit_mask))
    if n_eb_fit >= 20:
        x_eval_eb = np.where(np.isfinite(x_info), x_info, float(np.median(x_info[eb_fit_mask])))
        trend_all = _lowess_trend_pure(
            x_info[eb_fit_mask], np.log(s2_ql_raw[eb_fit_mask]), x_eval_eb, frac=0.5, n_rob_iter=2
        )
    else:
        trend_all = np.zeros(E, dtype=np.float64)

    if float(d0_cap) <= 0.0:
        d0_global = 0.0
        d0_vec = np.zeros(E, dtype=np.float64)
        prior_ql = np.exp(np.clip(trend_all, -20.0, 20.0))
    else:
        d0_global, d0_vec, prior_ql = _smyth_eb_robust(
            s2_ql_raw,
            trend_all,
            eb_fit_mask,
            df_resid_g,
            eb_robust=bool(eb_robust),
            d0_cap=float(d0_cap),
        )

    s2_ql_post = np.full(E, np.nan, dtype=np.float64)
    df_ql_post = np.full(E, np.nan, dtype=np.float64)
    df_safe = np.where(has_df, df_resid_g, 0.0)
    s2_safe = np.where(has_df, s2_ql_raw, 0.0)
    denom_eb = df_safe + d0_vec
    use_eb = has_df | (testable & (~has_df) & (d0_vec > 0.0))
    if np.any(use_eb):
        s2_ql_post[use_eb] = (df_safe[use_eb] * s2_safe[use_eb] + d0_vec[use_eb] * prior_ql[use_eb]) / np.maximum(
            denom_eb[use_eb], 1e-12
        )
        df_ql_post[use_eb] = denom_eb[use_eb]

    # Exact Binomial shot-noise floor (or smooth active-row expected-info floor if allow_underdispersion=True)
    if not allow_underdispersion:
        eff_floor = bin_floor
    else:
        sv0 = np.where(np.isfinite(sum_v0_info), np.maximum(sum_v0_info, 0.0), 0.0)
        eff_floor = np.maximum(
            float(underdisp_floor) * bin_floor,
            np.minimum(bin_floor, prior_ql) / (1.0 + (sv0 / 4.0) ** 2),
        )
    s2_ql_post = np.where(use_eb, np.maximum(s2_ql_post, eff_floor), np.nan)

    # --- Step 5: Null-Weight HC2 Guard (Unclustered) or Matrix-EB CR2 Guard (Clustered) ---
    bf_w_out = np.full(E, np.nan, dtype=np.float64)
    bf_w_prior = 1.0
    r_guard_vec = np.full(E, np.nan, dtype=np.float64)
    df_guard_vec = np.full(E, np.nan, dtype=np.float64)
    meb_info: dict[str, object] | None = None

    if cl_ids is None:
        valid_hc2 = (
            testable
            & (~is_contrast_sep)
            & np.isfinite(r_hc2_null)
            & np.isfinite(df_hc2_null)
            & (df_hc2_null > 0.0)
            & np.isfinite(v_model_null)
            & (v_model_null > 0.0)
        )
        if np.any(valid_hc2):
            if n_eb_fit >= 100 and d0_global > 0.0:
                s2_eb = s2_ql_raw[eb_fit_mask]
                pr_eb = np.maximum(prior_ql[eb_fit_mask], 1e-12)
                df_eb = np.maximum(df_resid_g[eb_fit_mask], 1.0)
                p_var_eb = np.asarray(_f_sf_special(s2_eb / pr_eb, df_eb, d0_global), dtype=np.float64)
                pi_005 = float(np.mean(p_var_eb < 0.005))
                z_res_eb = np.log(s2_eb) - trend_all[eb_fit_mask]
                q10, q50, q90 = np.percentile(z_res_eb, [10.0, 50.0, 90.0])
                r_skew = float((q90 - q50) / max(q50 - q10, 1e-6))
                w_tail = float(np.clip((0.030 - pi_005) / 0.010, 0.0, 1.0))
                w_skew = float(np.clip((1.35 - r_skew) / 0.20, 0.0, 1.0))
                bf_w_prior = w_tail * w_skew

            d_h = df_hc2_null[valid_hc2]
            r_raw_p = r_hc2_null[valid_hc2]
            d0_p = np.where(np.isfinite(d0_vec[valid_hc2]), d0_vec[valid_hc2], 0.0)
            df_res_p = np.maximum(df_resid_g[valid_hc2], 1.0)
            bf_frac = np.clip(d_h / df_res_p, 0.0, 1.0)
            bf_w_struct = np.clip((bf_frac - 0.45) / 0.35, 0.0, 1.0) ** 2
            if d0_global > 0.0:
                ratio_hc2 = r_raw_p / np.maximum(prior_ql[valid_hc2], 1e-12)
                p_upper_hc2 = np.asarray(_f_sf_special(ratio_hc2, d_h, d0_global), dtype=np.float64)
                bf_w_emp = np.where(np.isfinite(p_upper_hc2), np.clip(p_upper_hc2 / 0.05, 0.0, 1.0), 1.0)
            else:
                bf_w_emp = np.ones_like(d_h)
            bf_w_sub = bf_w_struct * bf_w_emp * bf_w_prior
            bf_w_out[valid_hc2] = bf_w_sub

            r_sym = (d_h * r_raw_p + d0_p * prior_ql[valid_hc2]) / np.maximum(d_h + d0_p, 1e-12)
            r_mod = np.maximum(r_sym, (1.0 - bf_w_sub) * r_raw_p)
            r_mod = np.maximum(r_mod, eff_floor[valid_hc2])
            r_guard_vec[valid_hc2] = r_mod
            df_guard_vec[valid_hc2] = np.minimum(d_h + bf_w_sub * d0_p, df_ql_post[valid_hc2])
    else:
        # Clustered design: Matrix-EB CR2 moderation + upward-safe csep cluster variance guard
        valid_cr2 = (
            testable
            & (~is_contrast_sep)
            & cluster_rep
            & np.isfinite(r_hc2_null)
            & np.isfinite(df_hc2_null)
            & (df_hc2_null >= 1.0 - 1e-5)
            & np.isfinite(v_model_null)
            & (v_model_null > 0.0)
        )
        v_cr2_in = np.where(valid_cr2, r_hc2_null * v_model_null, np.nan)
        v_mod_in = np.where(valid_cr2, v_model_null, np.nan)
        eta_in = np.where(valid_cr2, df_hc2_null, np.nan)
        ma_in = np.where(np.isfinite(mean_v0), mean_v0, 0.0)

        meb_info = matrix_eb_cr2(
            v_cr2_in,
            v_mod_in,
            eta_in,
            mean_abundance=ma_in,
            cluster_scores=cluster_scores,
            eb_mask=valid_cr2,
            n_clusters=n_clusters,
            nu_cap=min(float(d0_cap), 20.0),
            allow_downward=False,
        )
        if np.any(valid_cr2):
            v_post_cl = np.asarray(meb_info["V_post"], dtype=np.float64)
            df_post_cl = np.asarray(meb_info["df2_post"], dtype=np.float64)
            r_cr2_post = v_post_cl[valid_cr2] / np.maximum(v_model_null[valid_cr2], 1e-300)
            r_guard_vec[valid_cr2] = np.maximum(r_cr2_post, eff_floor[valid_cr2])
            df_guard_vec[valid_cr2] = np.maximum(df_post_cl[valid_cr2], 1.0)

        # Contrast-separated replicated clustered events: cluster-aggregated informative variance
        # upward-safely moderated with the cohort CR2 prior ratio
        valid_csep_cl = testable & is_contrast_sep & cluster_rep
        if np.any(valid_csep_cl):
            nu0_cl = max(float(meb_info["nu0_eff"]), 0.0)
            if np.any(valid_cr2):
                cohort_prior_r = float(np.median(r_guard_vec[valid_cr2]))
                if not (math.isfinite(cohort_prior_r) and cohort_prior_r > 0.0):
                    cohort_prior_r = 1.0
            else:
                cohort_prior_r = 1.0

            c_idx = np.flatnonzero(valid_csep_cl)
            df_cl_v = csep_df_cl[c_idx]
            s2_cl_v = csep_s2_cl[c_idx]
            has_cl_df = np.isfinite(s2_cl_v) & np.isfinite(df_cl_v) & (df_cl_v > 1e-6)
            for loc_i, e_i in enumerate(c_idx):
                if has_cl_df[loc_i]:
                    d_c = float(df_cl_v[loc_i])
                    s_c = float(s2_cl_v[loc_i])
                    if nu0_cl > 0.0:
                        p_u = float(_f_sf_special(s_c / max(cohort_prior_r, 1e-12), d_c, nu0_cl))
                        nu_use = nu0_cl * float(np.clip(p_u / 0.05, 0.0, 1.0)) if math.isfinite(p_u) else 0.0
                        s_sym = (d_c * s_c + nu_use * cohort_prior_r) / max(d_c + nu_use, 1e-12)
                        r_guard_vec[e_i] = max(s_c, s_sym, float(eff_floor[e_i]))
                        df_guard_vec[e_i] = max(d_c + nu_use, 1.0)
                    else:
                        r_guard_vec[e_i] = max(s_c, float(eff_floor[e_i]))
                        df_guard_vec[e_i] = max(d_c, 1.0)
                elif nu0_cl >= 1.0:
                    r_guard_vec[e_i] = max(cohort_prior_r, float(eff_floor[e_i]))
                    df_guard_vec[e_i] = nu0_cl
                else:
                    testable[e_i] = False

    # --- Step 6: Exact Worst-Case F-Test + Pillar B (p_BB-cond / Continuous Bartlett) ---
    denom_final = s2_ql_post.copy()
    df_eff_final = df_ql_post.copy()
    f_stat = np.full(E, np.nan, dtype=np.float64)
    p_raw = np.full(E, np.nan, dtype=np.float64)
    p_bb_cond = np.zeros(E, dtype=np.float64)

    final_ok = (
        testable
        & np.isfinite(delta_dev)
        & np.isfinite(s2_ql_post)
        & (s2_ql_post > 0.0)
        & np.isfinite(df_ql_post)
        & (df_ql_post > 0.0)
    )
    if cl_ids is not None:
        # Clustered mode requires valid CR2 or cluster-csep variance guard
        final_ok &= np.isfinite(r_guard_vec) & (r_guard_vec > 0.0) & np.isfinite(df_guard_vec) & (df_guard_vec > 0.0)

    ok_idx = np.flatnonzero(final_ok)
    if ok_idx.size > 0:
        d_ok = delta_dev[ok_idx].copy()
        if cl_ids is None:
            cont_m = ~has_binary_ev[ok_idx]
            if np.any(cont_m):
                ee_c = np.where(np.isfinite(e_eff_bart_ev[ok_idx[cont_m]]), e_eff_bart_ev[ok_idx[cont_m]], 0.5)
                c_bart = 1.0 + 1.0 / (6.0 * np.maximum(ee_c, 0.5))
                d_ok[cont_m] = d_ok[cont_m] / c_bart

        if cl_ids is not None:
            den_win = r_guard_vec[ok_idx].copy()
            df_win = df_guard_vec[ok_idx].copy()
            f_win = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(den_win, 1e-300))
            p_ok = np.asarray(_f_sf_special(f_win, 1.0, df_win), dtype=np.float64)
            # Also guard against ever being more anticonservative than QL
            f_ql_c = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(s2_ql_post[ok_idx], 1e-300))
            p_ql_c = np.asarray(_f_sf_special(f_ql_c, 1.0, df_ql_post[ok_idx]), dtype=np.float64)
            take_ql = p_ql_c > p_ok
            if np.any(take_ql):
                p_ok[take_ql] = p_ql_c[take_ql]
                f_win[take_ql] = f_ql_c[take_ql]
                df_win[take_ql] = df_ql_post[ok_idx[take_ql]]
                den_win[take_ql] = s2_ql_post[ok_idx[take_ql]]
        else:
            den_win = s2_ql_post[ok_idx].copy()
            df_win = df_ql_post[ok_idx].copy()
            f_win = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(den_win, 1e-300))
            p_ok = np.asarray(_f_sf_special(f_win, 1.0, df_win), dtype=np.float64)

            # Worst-case with null-weight HC2 guard (engage only when raw r_hc2 > s2_ql_post or bf_w < 0.99)
            pm_h = np.isfinite(r_guard_vec[ok_idx]) & (r_guard_vec[ok_idx] > 0.0) & np.isfinite(df_guard_vec[ok_idx]) & (df_guard_vec[ok_idx] > 0.0)
            if np.any(pm_h):
                sel_h = np.flatnonzero(pm_h)
                idx_h = ok_idx[sel_h]
                engage_h = (r_hc2_null[idx_h] > den_win[sel_h]) | (
                    np.where(np.isfinite(bf_w_out[idx_h]), bf_w_out[idx_h], 0.0) < 0.99
                )
                if np.any(engage_h):
                    sel_e = sel_h[engage_h]
                    idx_e = idx_h[engage_h]
                    f_h = np.where(d_ok[sel_e] <= 0.0, 0.0, d_ok[sel_e] / np.maximum(r_guard_vec[idx_e], 1e-300))
                    p_h = np.asarray(_f_sf_special(f_h, 1.0, df_guard_vec[idx_e]), dtype=np.float64)
                    take_h = p_h > p_ok[sel_e]
                    if np.any(take_h):
                        wh = sel_e[take_h]
                        p_ok[wh] = p_h[take_h]
                        f_win[wh] = f_h[take_h]
                        df_win[wh] = df_guard_vec[ok_idx[wh]]
                        den_win[wh] = r_guard_vec[ok_idx[wh]]

        # Pillar B: Discrete conditional overdispersed Beta-Binomial tail guard (unclustered; flip-symmetric)
        bin_sel = np.flatnonzero(has_binary_ev[ok_idx]) if cl_ids is None else np.empty(0, dtype=np.int64)
        if bin_sel.size > 0:
            gi = ok_idx[bin_sel]
            s0_v = s0_arm_ev[gi]
            s1_v = s1_arm_ev[gi]
            st_v = s0_v + s1_v
            n0_v = n0_arm_ev[gi]
            n1_v = n1_arm_ev[gi]
            s0_c = np.maximum(n0_v - s0_v, 0.0)
            s1_c = np.maximum(n1_v - s1_v, 0.0)
            st_c = s0_c + s1_c

            e0_v = e0_null_ev[gi]
            e1_v = e1_null_ev[gi]
            e0_c = np.maximum(n0_v - e0_v, 0.0)
            e1_c = np.maximum(n1_v - e1_v, 0.0)

            use_comp = st_c < st_v
            st_min = np.where(use_comp, st_c, st_v)
            s1_min = np.where(use_comp, s1_c, s1_v)
            e0_min = np.where(use_comp, e0_c, e0_v)
            e1_min = np.where(use_comp, e1_c, e1_v)
            et_min = e0_min + e1_min
            q0_min = np.where(et_min > 0.0, e1_min / np.maximum(et_min, 1e-300), 0.5)

            cand_b = (st_min >= 1.0) & (st_min <= 2048.5) & (e0_min > 0.0) & (e1_min > 0.0) & (q0_min > 0.0) & (q0_min < 1.0)
            if np.any(cand_b):
                cb = np.flatnonzero(cand_b)
                sel_cb = bin_sel[cb]
                gi_cb = gi[cb]
                tau_cb = np.maximum(1.0, den_win[sel_cb] / np.maximum(bin_floor[gi_cb], 1e-12))
                s1_i = np.rint(s1_min[cb]).astype(np.int64)
                st_i = np.rint(st_min[cb]).astype(np.int64)
                n1_i = np.rint(n1_v[cb]).astype(np.int64)
                n0_i = np.rint(n0_v[cb]).astype(np.int64)
                p_bb_cb = bb_cond_tail_dispatch(
                    s1_i, st_i, q0_min[cb], tau_cb, n1=n1_i, n0=n0_i, backend=backend, n_threads=int(n_threads)
                )
                tie_m = np.abs(st_v[cb] - st_c[cb]) <= 1e-9
                if np.any(tie_m):
                    tm = np.flatnonzero(tie_m)
                    et_t = e0_c[cb[tm]] + e1_c[cb[tm]]
                    q0_t = np.where(et_t > 0.0, e1_c[cb[tm]] / np.maximum(et_t, 1e-300), 0.5)
                    ok_t = (e0_c[cb[tm]] > 0.0) & (e1_c[cb[tm]] > 0.0) & (q0_t > 0.0) & (q0_t < 1.0)
                    if np.any(ok_t):
                        tm_ok = tm[ok_t]
                        p_bb_tie = bb_cond_tail_dispatch(
                            np.rint(s1_c[cb[tm_ok]]).astype(np.int64),
                            np.rint(st_c[cb[tm_ok]]).astype(np.int64),
                            q0_t[ok_t],
                            tau_cb[tm_ok],
                            n1=np.rint(n1_v[cb[tm_ok]]).astype(np.int64),
                            n0=np.rint(n0_v[cb[tm_ok]]).astype(np.int64),
                            backend=backend,
                            n_threads=int(n_threads),
                        )
                        p_bb_cb[tm_ok] = np.maximum(p_bb_cb[tm_ok], p_bb_tie)
                p_bb_cond[gi_cb] = p_bb_cb
                take_bb = p_bb_cb > p_ok[sel_cb]
                if np.any(take_bb):
                    wb = sel_cb[take_bb]
                    p_new = np.clip(p_bb_cb[take_bb], 0.0, 1.0)
                    p_ok[wb] = p_new
                    f_win[wb] = _f1_isf_vec(p_new, df_win[wb])

        p_ok = np.where(d_ok <= 0.0, 1.0, np.clip(p_ok, 0.0, 1.0))
        f_stat[ok_idx] = f_win
        df_eff_final[ok_idx] = df_win
        denom_final[ok_idx] = den_win
        p_raw[ok_idx] = p_ok
        bad_p = ~np.isfinite(p_ok)
        if np.any(bad_p):
            final_ok[ok_idx[bad_p]] = False

    testable = final_ok
    untest = ~testable
    if np.any(untest):
        p_raw[untest] = np.nan
        f_stat[untest] = np.nan
        df_eff_final[untest] = np.nan
        denom_final[untest] = np.nan

    # Signed t-like statistic and SE for downstream schema compatibility
    sgn_dir = np.where(
        np.isfinite(delta_logit) & (delta_logit != 0.0),
        np.sign(delta_logit),
        np.where(np.isfinite(null_score), np.sign(null_score), 0.0),
    )
    t_stat = np.where(testable, sgn_dir * np.sqrt(np.maximum(f_stat, 0.0)), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        se_prof = alpha_c_ev * np.sqrt(np.maximum(v_model_null * denom_final, 0.0))
        se_from_t = np.where(np.abs(t_stat) > 1e-12, np.abs(delta_logit / t_stat), np.nan)
        se_logit = np.where(
            testable & (~is_contrast_sep) & np.isfinite(se_prof) & (se_prof > 0.0),
            se_prof,
            np.where(testable, se_from_t, np.nan),
        )

    # Marginal PSI (covariate-adjusted) with exact fast global-arm path when contrast is a single binary indicator
    beta_safe = np.where(np.isfinite(beta_out), beta_out, 0.0)
    any_cov_cols = np.any(cov_mask, axis=0)
    global_arms = _contrast_arms(X_arr[any_cov_cols] if np.any(any_cov_cols) else X_arr, c_arr)
    if len(global_arms) == 1:
        psi_ctrl, psi_case, delta_psi = _compute_marginal_psi(
            beta_safe, X_arr, c_arr, cov_mask, arms=global_arms
        )
    else:
        psi_ctrl, psi_case, delta_psi = _compute_marginal_psi(beta_safe, X_arr, c_arr, cov_mask)
    psi_ctrl = np.where(valid_event, psi_ctrl, np.nan)
    psi_case = np.where(valid_event, psi_case, np.nan)
    delta_psi = np.where(valid_event, delta_psi, np.nan)

    # --- Step 7: Multiple-Testing (BH, IHW, Efron Empirical Null, StageR, Aberrant Drivers) ---
    q_bh = bh_adjust(p_raw)
    if ihw_covariate is not None:
        cov_ihw = _validate_splicing_ihw_covariate(
            ihw_covariate, E, testable, p_raw, t_stat, delta_psi, K_raw, N_raw
        )
    else:
        cov_ihw = np.log1p(sum_n_all)
    ihw_res = ihw_adjust(p_raw, cov_ihw, alpha=float(alpha_fdr), testable=testable)
    q_ihw = np.asarray(ihw_res["q_ihw"], dtype=np.float64)
    emp_null = efron_empirical_null(p_raw, delta_logit, testable=testable)

    stage_r = None
    if gene_ids is not None:
        stage_r = stage_r_gene_dtu(p_raw, gene_ids=gene_ids, alpha=float(alpha_fdr), method=stage_r_method)

    if case_mask is None or ctrl_mask is None:
        covered_cols = np.any(cov_mask & testable[:, None], axis=0)
        if not np.any(covered_cols):
            covered_cols = np.any(cov_mask, axis=0)
        inferred_case, inferred_ctrl = _infer_binary_masks(X_arr, c_arr, covered_cols)
        if case_mask is None:
            case_mask = inferred_case
        if ctrl_mask is None:
            ctrl_mask = inferred_ctrl

    aberrant = None
    if case_mask is not None and ctrl_mask is not None:
        aberrant = detect_aberrant_splicing_drivers(
            k_inc=K_raw,
            n_tot=N_raw,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            clusters=clusters,
            delta_psi_robust=np.where(np.isfinite(delta_psi), delta_psi, 0.0),
            valid_event=valid_event,
            alpha_fdr=float(alpha_fdr),
        )

    # --- Step 8: Unified DonorEvidence Ledger & Optional Exact Randomization ---
    # Use strictly arm-blind covered samples & restricted-null convergence mask (never full-fit testable!)
    donor_evidence_obj, exact_rand_res, p_exact_out, p_mid_out, q_exact_out = (
        _build_splicing_donor_evidence_and_exact(
            sample_scores_unsigned=sample_scores_ev,
            sample_scores_signed=sample_scores_signed_ev,
            X_arr=X_arr,
            c_arr=c_arr,
            cov_sample_mask=any_cov_null_bb,
            cl_ids=cl_ids,
            n_clusters=n_clusters,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            testable=testable,
            exact_perm=bool(exact_perm),
            max_perms=int(max_perms),
            perm_seed=int(perm_seed),
            feature_ids=feature_ids,
            donor_ids=donor_ids,
            method_name="ql_bb",
            backend=backend,
            n_threads=int(n_threads),
            exact_valid_mask=valid_null_ev & conv_null_p2,
        )
        if (return_donor_evidence or exact_perm)
        else (None, None, None, None, None)
    )

    fit_dict = {
        "beta": beta_out,
        "delta_logit": delta_logit,
        "se_logit": se_logit,
        "delta_psi": delta_psi,
        "psi_ctrl": psi_ctrl,
        "psi_case": psi_case,
        "t_stat": t_stat,
        "f_stat": f_stat,
        "delta_deviance": delta_dev,
        "dev_null": dev_null,
        "dev_full": dev_full,
        "df_eff": df_eff_final,
        "df_resid": df_resid_g,
        "df_prior": d0_vec,
        "d0_global": float(d0_global),
        "s2_ql_raw": s2_ql_raw,
        "s2_ql_post": s2_ql_post,
        "prior_ql": prior_ql,
        "bin_floor": bin_floor,
        "phi_trend": phi_trend_grp,
        "phi_trend_null": phi_trend_null,
        "r_hc2": r_hc2_null,
        "df_hc2_null": df_hc2_null,
        "v_model_null": v_model_null,
        "bf_w": bf_w_out,
        "bf_w_prior": float(bf_w_prior),
        "p_bb_cond": p_bb_cond,
        "p_raw": p_raw,
        "testable": testable,
        "valid_event": valid_event,
        "is_contrast_sep": is_contrast_sep,
        "has_boundary": has_boundary_full,
        "cluster_replicated": cluster_rep,
        "matrix_eb_cr2": meb_info,
        "converged": conv_all,
    }

    out_bb: dict[str, object] = {
        "delta_logit": delta_logit,
        "lfc_logit": delta_logit,
        "se_logit": se_logit,
        "delta_psi": delta_psi,
        "dpsi": delta_psi,
        "psi_ctrl": psi_ctrl,
        "psi_case": psi_case,
        "t_stat": t_stat,
        "f_stat": f_stat,
        "delta_deviance": delta_dev,
        "df_eff": df_eff_final,
        "df_resid": df_resid_g,
        "df_prior": d0_vec,
        "s2_ql_raw": s2_ql_raw,
        "s2_ql_post": s2_ql_post,
        "phi_trend": phi_trend_grp,
        "r_hc2": r_hc2_null,
        "df_hc2_null": df_hc2_null,
        "bf_w": bf_w_out,
        "p_bb_cond": p_bb_cond,
        "p_raw": p_raw,
        "q_bh": q_bh,
        "q_ihw": q_ihw,
        "ihw": ihw_res,
        "testable": testable,
        "valid_event": valid_event,
        "is_contrast_sep": is_contrast_sep,
        "has_boundary": has_boundary_full,
        "p_emp_null": emp_null["p_empirical"],
        "q_emp_null": emp_null["q_empirical"],
        "empirical_null": emp_null,
        "stageR": stage_r,
        "aberrant_drivers": aberrant,
        "donor_evidence": donor_evidence_obj,
        "method": "ql_bb",
        "fit": fit_dict,
    }
    if exact_perm:
        out_bb["p_exact"] = p_exact_out
        out_bb["p_mid"] = p_mid_out
        out_bb["q_exact"] = q_exact_out
        out_bb["exact_randomization"] = exact_rand_res
    return out_bb


# ---------------------------------------------------------------------------
# 6B. QuickMAFFS v2.0 Wave A3 (Move 5): Cluster-Intrinsic Quasi-Multinomial CR2
#     Splicing Engine (QL-CM-CR2)
# ---------------------------------------------------------------------------


def _cm_nb_dev_elem_py(y: float, mu: float, phi_eff: float) -> float:
    """Exact pure-Python mirror of C++ `cm_nb_dev_elem` (zero SciPy)."""
    if math.isnan(y) or math.isnan(mu) or math.isnan(phi_eff):
        return math.nan
    if y == mu:
        return 0.0
    if y <= 0.0:
        if mu <= 0.0:
            return 0.0
        if phi_eff <= 0.0:
            return 2.0 * mu
        log_pm = math.log(phi_eff) + math.log(mu)
        if log_pm < -9.210340371976182:
            pm = phi_eff * mu
            res = 2.0 * mu * (1.0 + pm * (-0.5 + pm * ((1.0 / 3.0) + pm * (-0.25 + 0.2 * pm))))
            return res if (math.isnan(res) or res > 0.0) else 0.0
        if log_pm > 500.0:
            res = 2.0 * log_pm / phi_eff
            return res if (math.isnan(res) or res > 0.0) else 0.0
        pm = phi_eff * mu
        res = 2.0 * math.log1p(pm) / phi_eff
        return res if (math.isnan(res) or res > 0.0) else 0.0
    if not (mu > 0.0):
        return 1e300

    diff = y - mu
    abs_d = abs(diff)
    min_ym = y if y < mu else mu
    if abs_d <= 0.1 * min_ym:
        if abs_d > 1e-100 and abs_d < 1e100 and mu < 1e100 and y < 1e100 and phi_eff < 1e50:
            d2 = diff * diff
            acc = 0.0
            for q_i in range(6):
                gx = float(_GL6_X_BB[q_i])
                gw = float(_GL6_W_BB[q_i]) * (1.0 - gx)
                ms = mu + gx * diff
                acc += gw / (ms * (1.0 + phi_eff * ms))
            res = 2.0 * d2 * acc
            return res if (math.isnan(res) or res > 0.0) else 0.0
        two_log_d = 2.0 * math.log(abs_d)
        log_phi = math.log(phi_eff) if phi_eff > 0.0 else 0.0
        acc = 0.0
        for q_i in range(6):
            gx = float(_GL6_X_BB[q_i])
            gw = float(_GL6_W_BB[q_i]) * (1.0 - gx)
            ms = mu + gx * diff
            log_ms = math.log(ms)
            if phi_eff > 0.0:
                lp = log_phi + log_ms
                log_1p = (lp + math.log1p(math.exp(-lp))) if lp > 0.0 else math.log1p(math.exp(lp))
            else:
                log_1p = 0.0
            lt = max(-745.0, min(709.0, two_log_d - log_ms - log_1p))
            acc += gw * math.exp(lt)
        res = 2.0 * acc
        return res if (math.isnan(res) or res > 0.0) else 0.0

    if phi_eff <= 0.0:
        res = 2.0 * (y * (math.log(y) - math.log(mu)) - diff)
        return res if (math.isnan(res) or res > 0.0) else 0.0

    log_phi = math.log(phi_eff)
    log_y = math.log(y)
    log_m = math.log(mu)
    lpy = log_phi + log_y
    lpm = log_phi + log_m
    l1py = (math.log1p(math.exp(lpy)) if lpy > -36.0 else math.exp(lpy)) if lpy < 500.0 else lpy
    l1pm = (math.log1p(math.exp(lpm)) if lpm > -36.0 else math.exp(lpm)) if lpm < 500.0 else lpm
    pm = (phi_eff * mu) if lpm < 500.0 else math.inf
    den_m = 1.0 + pm
    if math.isfinite(den_m) and den_m > 0.0 and abs(phi_eff * diff) < 1e-4 * den_m:
        u = (phi_eff * diff) / den_m
        poly = 1.0 + u * (-0.5 + u * ((1.0 / 3.0) + u * (-0.25 + 0.2 * u)))
        log_ratio_1p = u * poly
        term_b = (diff / den_m) * poly
    else:
        log_ratio_1p = l1py - l1pm
        term_b = log_ratio_1p / phi_eff
    if lpy > 9.210340371976182 and lpm > 9.210340371976182:
        inv_pm = math.exp(-lpm) if lpm < 700.0 else 0.0
        inv_py = math.exp(-lpy) if lpy < 700.0 else 0.0
        log_adj = math.log1p(inv_pm) - math.log1p(inv_py)
    else:
        log_adj = (log_y - log_m) - log_ratio_1p
    term_a = y * log_adj
    res = 2.0 * (term_a - term_b)
    return res if (math.isnan(res) or res > 0.0) else 0.0


def _cm_eval_softmax_dev_py(
    y_cl: np.ndarray,
    n_cl: np.ndarray,
    phi_eff: np.ndarray,
    q_mat: np.ndarray,
    g_mat: np.ndarray | None,
    ref: int,
    non_ref: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    J, m = y_cl.shape
    k = q_mat.shape[1]
    eta = np.zeros((J, m), dtype=np.float64)
    if k > 0 and g_mat is not None:
        eta[non_ref] = g_mat @ q_mat.T
    m_eta = np.max(eta, axis=0, keepdims=True)
    rel = np.clip(eta - m_eta, -50.0, 0.0)
    ex = np.exp(rel)
    s_ex = np.sum(ex, axis=0, keepdims=True)
    pi = np.where(s_ex > 0.0, ex / np.maximum(s_ex, 1e-300), 1.0 / float(J))
    mu = pi * n_cl[None, :]
    dev_jm = np.empty((J, m), dtype=np.float64)
    tot = 0.0
    for i in range(m):
        pe = float(phi_eff[i])
        for j in range(J):
            dij = _cm_nb_dev_elem_py(float(y_cl[j, i]), float(mu[j, i]), pe)
            dev_jm[j, i] = dij
            tot += dij
    return eta, pi, mu, dev_jm, tot


def _cm_fit_cluster_on_basis_py(
    y_cl: np.ndarray,
    n_cl: np.ndarray,
    phi_eff: np.ndarray,
    q_mat: np.ndarray,
    ref: int,
    non_ref: list[int],
    gamma_warm: np.ndarray | None,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool]:
    J, m = y_cl.shape
    Jm1 = J - 1
    k = q_mat.shape[1]
    if k == 0:
        eta, pi, mu, dev_jm, dev = _cm_eval_softmax_dev_py(y_cl, n_cl, phi_eff, q_mat, None, ref, non_ref)
        return np.zeros((Jm1, 0), dtype=np.float64), eta, pi, mu, dev_jm, dev, True

    log_r = np.log((y_cl[non_ref] + 0.5) / (y_cl[ref : ref + 1] + 0.5))
    g_alt = log_r @ q_mat
    e_alt = g_alt @ q_mat.T
    lo_e = np.minimum(0.0, np.min(e_alt, axis=0))
    hi_e = np.maximum(0.0, np.max(e_alt, axis=0))
    max_ea = float(np.max(0.5 * (hi_e - lo_e))) if m > 0 else 0.0
    if max_ea > 20.0:
        g_alt = g_alt * (20.0 / max_ea)

    if gamma_warm is not None:
        g_cur = gamma_warm.copy()
        eta, pi, mu, dev_jm, dev = _cm_eval_softmax_dev_py(y_cl, n_cl, phi_eff, q_mat, g_cur, ref, non_ref)
        eta_a, pi_a, mu_a, djm_a, dev_a = _cm_eval_softmax_dev_py(y_cl, n_cl, phi_eff, q_mat, g_alt, ref, non_ref)
        if math.isfinite(dev_a) and (not math.isfinite(dev) or dev_a < dev):
            g_cur, eta, pi, mu, dev_jm, dev = g_alt.copy(), eta_a, pi_a, mu_a, djm_a, dev_a
    else:
        g_cur = g_alt.copy()
        eta, pi, mu, dev_jm, dev = _cm_eval_softmax_dev_py(y_cl, n_cl, phi_eff, q_mat, g_cur, ref, non_ref)

    dim = Jm1 * k
    conv = False
    for _ in range(max_iter):
        denom = 1.0 + phi_eff[None, :] * mu
        r_m = (y_cl - mu) / denom
        v_m = mu / denom
        max_v = float(np.max(v_m)) if v_m.size else 0.0
        if not (max_v > 0.0 and math.isfinite(max_v)):
            conv = True
            break
        sum_r = np.sum(r_m, axis=0)
        sum_v = np.sum(v_m, axis=0)
        u_m = r_m[non_ref] - pi[non_ref] * sum_r[None, :]
        grad = (u_m @ q_mat).reshape(dim)
        max_g = float(np.max(np.abs(grad))) if dim > 0 else 0.0
        scale_g = max(1.0, max_v)
        if max_g <= 1e-11 * scale_g:
            conv = True
            break

        pi_nr = pi[non_ref]
        v_nr = v_m[non_ref]
        W_mat = (
            np.einsum("am,bm->abm", -pi_nr, v_nr)
            + np.einsum("am,bm->abm", -v_nr, pi_nr)
            + np.einsum("m,am,bm->abm", sum_v, pi_nr, pi_nr)
        )
        for a in range(Jm1):
            W_mat[a, a] += v_nr[a]
        H = np.einsum("abm,mp,mq->apbq", W_mat, q_mat, q_mat).reshape(dim, dim)
        H = 0.5 * (H + H.T)
        max_diag = float(np.max(np.diag(H))) if dim > 0 else 0.0
        if not (max_diag > 0.0 and math.isfinite(max_diag)):
            conv = True
            break
        H[np.arange(dim), np.arange(dim)] += 1e-11 * max_diag
        try:
            delta_vec = np.linalg.solve(H, grad)
            if not np.all(np.isfinite(delta_vec)):
                raise np.linalg.LinAlgError()
        except np.linalg.LinAlgError:
            ev, V = np.linalg.eigh(H)
            emax = float(np.max(ev)) if ev.size else 0.0
            if emax > 0.0:
                cut = 1e-12 * emax
                inv_ev = np.where(ev > cut, 1.0 / np.maximum(ev, cut), 0.0)
                delta_vec = V @ (inv_ev * (V.T @ grad))
            else:
                delta_vec = np.zeros(dim, dtype=np.float64)
        dir_deriv = float(np.dot(grad, delta_vec))
        if not (dir_deriv > 0.0 and math.isfinite(dir_deriv)):
            delta_vec = grad / max(max_diag, 1e-30)

        dG = delta_vec.reshape(Jm1, k)
        d_eta = dG @ q_mat.T
        lo_d = np.minimum(0.0, np.min(d_eta, axis=0))
        hi_d = np.maximum(0.0, np.max(d_eta, axis=0))
        max_de = float(np.max(0.5 * (hi_d - lo_d))) if m > 0 else 0.0
        if max_de > 6.0:
            dG = dG * (6.0 / max_de)
            max_de = 6.0
        if max_de <= 1e-12:
            conv = True
            break

        alpha = 1.0
        accepted = False
        dev_try = dev
        g_try = g_cur
        eta_t, pi_t, mu_t, djm_t = eta, pi, mu, dev_jm
        for _ls in range(20):
            g_try = g_cur + alpha * dG
            eta_t, pi_t, mu_t, djm_t, dev_try = _cm_eval_softmax_dev_py(
                y_cl, n_cl, phi_eff, q_mat, g_try, ref, non_ref
            )
            if math.isfinite(dev_try) and dev_try <= dev + 1e-13 * max(dev, 1.0):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            conv = (max_g <= 1e-6 * scale_g) or (alpha * max_de <= 1e-8)
            break
        drop = dev - dev_try
        step_de = alpha * max_de
        g_cur, eta, pi, mu, dev_jm = g_try, eta_t, pi_t, mu_t, djm_t
        dev = min(dev, dev_try)
        if (abs(drop) <= tol * max(1.0, dev) and step_de <= 1e-7) or step_de <= 1e-11:
            conv = True
            break

    return g_cur, eta, pi, mu, dev_jm, dev, conv


def _f1_isf_scalar(p: float, df2: float) -> float:
    """Exact upper-tail inverse survival function S_{F(1, df2)}^{-1}(p) (zero SciPy)."""
    if not (math.isfinite(p) and math.isfinite(df2) and df2 > 0.0):
        return math.nan
    if p >= 1.0:
        return 0.0
    if p <= 0.0:
        return math.inf
    # Monotone bracketed search in log(F) using exact _f_sf_special (avoids 1 - p underflow!)
    log_p = math.log(p)
    f0 = max(-2.0 * log_p, 1e-12)
    lo = math.log(f0)
    hi = lo
    # Expand lower bound until sf(exp(lo)) >= p
    for _ in range(64):
        if float(_f_sf_special(math.exp(lo), 1.0, df2)) >= p:
            break
        hi = lo
        lo -= 2.0
        if lo < -700.0:
            return 0.0
    # Expand upper bound until sf(exp(hi)) <= p
    for _ in range(64):
        if float(_f_sf_special(math.exp(hi), 1.0, df2)) <= p:
            break
        lo = hi
        hi += 2.0
        if hi > 700.0:
            return math.exp(700.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        sf_m = float(_f_sf_special(math.exp(mid), 1.0, df2))
        if sf_m > p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, abs(mid)):
            break
    return math.exp(0.5 * (lo + hi))


def _f1_isf_vec(p_arr: np.ndarray, df2_arr: np.ndarray) -> np.ndarray:
    """Vectorized upper-tail inverse survival function S_{F(1, df2)}^{-1}(p) (zero SciPy).

    Uses Wallace (1959) T-to-normal initialization and safeguarded Newton-Raphson in log(F)
    with exact F(1, df2) log-density, converging to < 1e-12 relative accuracy in ~5 iterations.
    """
    p_v = np.asarray(p_arr, dtype=np.float64).ravel()
    d_v = np.asarray(df2_arr, dtype=np.float64).ravel()
    n = p_v.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(p_v) & np.isfinite(d_v) & (d_v > 0.0)
    if not np.any(valid):
        return out
    out[valid & (p_v >= 1.0)] = 0.0
    out[valid & (p_v <= 0.0)] = math.inf
    act = valid & (p_v > 0.0) & (p_v < 1.0)
    if not np.any(act):
        return out

    pa = p_v[act]
    da = d_v[act]
    log_pa = np.log(pa)
    # Wallace / exact finite-df initial guess for log(F_{1, d})
    # For small p: -2 log(p) ~ z^2; F ~ d * (exp(z^2 / d) - 1); for p -> 1: F ~ (pi/2) * (1 - p)^2
    z2_hi = np.maximum(-2.0 * log_pa - np.log(np.maximum(-2.0 * log_pa, 1.0)) - math.log(math.pi), 0.1)
    q_tail = np.where(
        pa < 0.5,
        np.where(
            z2_hi / da > 50.0,
            np.log(da) + z2_hi / da,
            np.log(np.maximum(da * np.expm1(np.clip(z2_hi / da, 1e-12, 50.0)), 1e-300)),
        ),
        np.log(np.maximum(0.5 * math.pi * (1.0 - pa) ** 2, 1e-300)),
    )
    lo = np.clip(q_tail - 2.0, -700.0, 700.0)
    hi = np.clip(q_tail + 2.5, -690.0, 709.5)
    for _ in range(32):
        sf_lo = np.asarray(_f_sf_special(np.exp(np.clip(lo, -700.0, 709.5)), 1.0, da), dtype=np.float64)
        need_lo = (sf_lo < pa) & (lo > -700.0)
        if not np.any(need_lo):
            break
        hi = np.where(need_lo, lo, hi)
        lo = np.where(need_lo, np.maximum(lo - 4.0, -700.0), lo)
    for _ in range(32):
        sf_hi = np.asarray(_f_sf_special(np.exp(np.clip(hi, -700.0, 709.5)), 1.0, da), dtype=np.float64)
        need_hi = (sf_hi > pa) & (hi < 709.5)
        if not np.any(need_hi):
            break
        lo = np.where(need_hi, hi, lo)
        hi = np.where(need_hi, np.minimum(hi + 4.0, 709.5), hi)

    lg_c = np.fromiter(
        (math.lgamma(0.5 * (dv + 1.0)) - math.lgamma(0.5) - math.lgamma(0.5 * dv) + 0.5 * dv * math.log(dv) for dv in da),
        dtype=np.float64,
        count=da.size,
    )
    log_da = np.log(da)
    z = 0.5 * (lo + hi)
    rem = np.arange(pa.size, dtype=np.int64)
    for _ in range(48):
        if rem.size == 0:
            break
        zr = z[rem]
        dr = da[rem]
        pr = pa[rem]
        lpr = log_pa[rem]
        lor = lo[rem]
        hir = hi[rem]
        fr = np.exp(np.clip(zr, -700.0, 709.5))
        sfr = np.asarray(_f_sf_special(fr, 1.0, dr), dtype=np.float64)
        go_hi = sfr > pr
        lor = np.where(go_hi, zr, lor)
        hir = np.where(go_hi, hir, zr)
        lo[rem] = lor
        hi[rem] = hir

        # Safe-guarded Newton on log(S(e^z)) - log(p) using overflow-free logaddexp(log(d), z)
        log_dens_z = lg_c[rem] + 0.5 * zr - 0.5 * (dr + 1.0) * np.logaddexp(log_da[rem], zr)
        can_nr = (sfr > 1e-300) & np.isfinite(log_dens_z)
        step = np.zeros_like(zr)
        if np.any(can_nr):
            sfr_c = sfr[can_nr]
            log_ratio = np.clip(np.log(sfr_c) - log_dens_z[can_nr], -700.0, 700.0)
            step[can_nr] = (np.log(sfr_c) - lpr[can_nr]) * np.exp(log_ratio)
        z_nr = zr + step
        use_nr = can_nr & np.isfinite(z_nr) & (z_nr > lor + 1e-15) & (z_nr < hir - 1e-15)
        z_next = np.where(use_nr, z_nr, 0.5 * (lor + hir))
        p_err_ok = np.abs(sfr - pr) <= 1e-12 * pr
        z[rem] = np.where(p_err_ok, zr, z_next)
        tol_r = 1e-12 * np.maximum(1.0, np.abs(z_next))
        done = p_err_ok | (hir - lor <= tol_r) | (use_nr & (np.abs(z_next - zr) <= tol_r))
        rem = rem[~done]

    res = np.where(hi <= -699.0, 0.0, np.exp(np.clip(z, -700.0, 709.5)))
    out[act] = res
    return out


def _detect_binary_contrast_arms(q_full: np.ndarray, q_null: np.ndarray) -> np.ndarray | None:
    """Strictly GL(F)- and sign-flip-invariant detector of binary or stratified binary contrasts.

    Returns an ``int8`` array of length ``m`` with entries in ``{-1, 0, 1}`` (``-1`` inactive,
    ``0`` arm 0, ``1`` arm 1) whenever the contrast direction is a binary arm indicator
    (unstratified or stratified by arbitrary nuisance strata), or ``None`` for continuous
    predictors.
    """
    m, f = q_full.shape
    if m < 2 or f < 1:
        return None
    u_dir = q_full[:, -1]
    u_max = float(np.max(np.abs(u_dir)))
    if not (math.isfinite(u_max) and u_max > 0.0):
        return None
    u_norm = float(np.linalg.norm(u_dir))

    # 1. Primary path for designs with nuisance covariates (f > 1): discrete-stratum level detector.
    #    Handles unstratified (~1+arm), one-way ANOVA (~A+B+C), matched pairs, stratified blocks,
    #    and non-saturated additive designs where (P_null b)_i <= 0 or >= 1 (including exact 0!)
    #    with exact symmetry under contrast reversal c -> -c.
    if f > 1:
        clean_strata = True
        if float(np.max(np.linalg.norm(q_null - q_null[0:1, :], axis=1))) <= 1e-8:
            strata_rows = [np.arange(m, dtype=np.int64)]
        else:
            stratum_id = np.full(m, -1, dtype=np.int64)
            strata_rows = []
            for i in range(m):
                if stratum_id[i] >= 0:
                    continue
                unassigned = np.flatnonzero(stratum_id < 0)
                diffs = np.linalg.norm(q_null[unassigned, :] - q_null[i : i + 1, :], axis=1)
                members = unassigned[diffs <= 1e-8]
                # Early exit on active singleton strata: continuous nuisance covariates produce
                # singleton Q_null rows with |u_dir| > 1e-7 * u_max, which cannot pass discrete
                # 2-level stratum checks and should fall through immediately to Path 2 in O(m).
                if members.size == 1 and abs(float(u_dir[members[0]])) > 1e-7 * u_max:
                    clean_strata = False
                    break
                b_id = len(strata_rows)
                stratum_id[members] = b_id
                strata_rows.append(members)

        r_null = q_null.shape[1]
        if clean_strata:
            centroids = np.empty((len(strata_rows), r_null), dtype=np.float64)
            for b_id, members in enumerate(strata_rows):
                mu_b = np.mean(q_null[members, :], axis=0)
                if float(np.max(np.linalg.norm(q_null[members, :] - mu_b[None, :], axis=1))) > 1e-7:
                    clean_strata = False
                    break
                centroids[b_id] = mu_b
        if clean_strata:
            n_st = len(strata_rows)
            for b1 in range(n_st - 1):
                if float(np.min(np.linalg.norm(centroids[b1 + 1 :, :] - centroids[b1 : b1 + 1, :], axis=1))) <= 1e-6:
                    clean_strata = False
                    break

        if clean_strata:
            arm_cand = np.full(m, -1, dtype=np.int8)
            gaps: list[float] = []
            has_two_level = False
            strata_binary_ok = True
            for members in strata_rows:
                u_b = u_dir[members]
                u_ord = np.argsort(u_b)
                u_s = u_b[u_ord]
                cuts_l = np.flatnonzero(np.diff(u_s) > 1e-7 * u_max) + 1
                n_lvls = int(cuts_l.size) + 1
                if n_lvls == 1:
                    if abs(float(np.mean(u_b))) > 1e-7 * u_max:
                        strata_binary_ok = False
                        break
                    continue
                if n_lvls != 2:
                    strata_binary_ok = False
                    break
                has_two_level = True
                split_l = int(cuts_l[0])
                g0 = members[u_ord[:split_l]]
                g1 = members[u_ord[split_l:]]
                if float(np.ptp(u_dir[g0])) > 1e-7 * u_max or float(np.ptp(u_dir[g1])) > 1e-7 * u_max:
                    strata_binary_ok = False
                    break
                gaps.append(float(np.mean(u_dir[g1])) - float(np.mean(u_dir[g0])))
                arm_cand[g0] = 0
                arm_cand[g1] = 1

            if strata_binary_ok and has_two_level:
                gap_arr = np.asarray(gaps, dtype=np.float64)
                if float(np.min(gap_arr)) > 1e-7 * u_max and float(np.ptp(gap_arr)) <= 1e-7 * float(np.max(gap_arr)):
                    b_cand = (arm_cand == 1).astype(np.float64)
                    bc_norm = float(np.linalg.norm(b_cand))
                    if bc_norm > 0.0 and float(np.linalg.norm(b_cand - q_full @ (q_full.T @ b_cand))) <= 1e-7 * bc_norm:
                        r_bc = b_cand - q_null @ (q_null.T @ b_cand)
                        rbc_norm = float(np.linalg.norm(r_bc))
                        if rbc_norm > 1e-12 * bc_norm and u_norm > 0.0:
                            if abs(float(np.dot(r_bc, u_dir))) / (rbc_norm * u_norm) >= 1.0 - 1e-7:
                                return arm_cand

    # 2. Fallback for rank-1 or continuous-covariate binary contrasts (used by Pillar B guard;
    #    continuous-covariate designs are still cleanly rejected for exact permutation in classifier).
    act = np.abs(u_dir) > 1e-12 * u_max
    n_act = int(np.sum(act))
    arm1_act = u_dir[act] > 0.0
    n1 = int(np.sum(arm1_act))
    if n_act >= 2 and 0 < n1 < n_act:
        b_full = (act & (u_dir > 0.0)).astype(np.float64)
        b_norm = float(np.linalg.norm(b_full))
        if b_norm > 0.0:
            # Verify b_full lies in col(Q_full) across ALL m rows (rejects 3-dose trends x=[-1,0,1])
            b_proj_all = q_full @ (q_full.T @ b_full)
            if float(np.linalg.norm(b_full - b_proj_all)) <= 1e-7 * b_norm:
                r_b = (b_full - q_null @ (q_null.T @ b_full)) if f > 1 else b_full
                rb_norm = float(np.linalg.norm(r_b))
                if rb_norm > 1e-12 * b_norm and u_norm > 0.0:
                    cos_ang = abs(float(np.dot(r_b, u_dir))) / (rb_norm * u_norm)
                    if cos_ang >= 1.0 - 1e-7:
                        arm_flag = np.full(m, -1, dtype=np.int8)
                        arm_flag[act] = np.where(arm1_act, 1, 0).astype(np.int8)
                        return arm_flag
    return None


def _bb_cond_tail_hypergeom_scalar_py(
    s1_in: int,
    s_tot: int,
    n1_in: int,
    n0_in: int,
    q0: float,
) -> float:
    """Exact zero-SciPy log-hypergeometric probability-ordering tail (central & noncentral)."""
    if n1_in <= 0 or n0_in <= 0 or s_tot < 0 or s_tot > n1_in + n0_in:
        return 0.0
    if not (math.isfinite(q0) and 0.0 < q0 < 1.0):
        return 0.0
    k_min = max(0, s_tot - n0_in)
    k_max = min(s_tot, n1_in)
    if k_min >= k_max:
        return 1.0
    k_obs = max(k_min, min(k_max, s1_in))
    span = k_max - k_min + 1
    n1f = float(n1_in)
    n0f = float(n0_in)
    sf = float(s_tot)
    raw_delta = math.log(q0 / (1.0 - q0)) - math.log(n1f / n0f)
    delta_lo = 0.0 if abs(raw_delta) <= 1e-11 else raw_delta

    # Cancellation-free multiplicative recurrence avoids large-lgamma subtraction tie drift
    lpmf = np.empty(span, dtype=np.float64)
    lpmf[0] = 0.0
    for idx in range(1, span):
        kf = float(k_min + idx)
        a1 = n1f - kf + 1.0
        a2 = sf - kf + 1.0
        b1 = kf
        b2 = n0f - sf + kf
        if a1 < 1e150 and a2 < 1e150 and b1 < 1e150 and b2 < 1e150:
            num = a1 * a2
            den = b1 * b2
            step = 0.0 if num == den else math.log(num / den)
        else:
            step = math.log(a1) + math.log(a2) - math.log(b1) - math.log(b2)
        lpmf[idx] = lpmf[idx - 1] + step + delta_lo
    lmax = float(np.max(lpmf))
    d = lpmf - lmax
    pmf = np.where(d < -745.0, 0.0, np.exp(np.maximum(d, -745.0)))
    sp_sum = float(np.sum(pmf))
    if not (sp_sum > 0.0 and math.isfinite(sp_sum)):
        return 1.0
    thresh = pmf[k_obs - k_min] * (1.0 + 1e-12)
    return float(min(1.0, max(0.0, float(np.sum(pmf[pmf <= thresh])) / sp_sum)))


def _bb_cond_tail_python(
    s1: np.ndarray,
    s_tot: np.ndarray,
    q0: np.ndarray,
    tau_cond: np.ndarray,
    n1: np.ndarray | None = None,
    n0: np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy mirror of C++ `quickmaffs_bb_cond_tail[_hypergeom]_f64` (< 1e-13 parity, zero SciPy)."""
    s1_a = np.asarray(s1, dtype=np.int64).ravel()
    st_a = np.asarray(s_tot, dtype=np.int64).ravel()
    q0_a = np.asarray(q0, dtype=np.float64).ravel()
    tau_a = np.asarray(tau_cond, dtype=np.float64).ravel()
    has_denoms = (n1 is not None) and (n0 is not None)
    n1_a = np.asarray(n1, dtype=np.int64).ravel() if has_denoms else None
    n0_a = np.asarray(n0, dtype=np.int64).ravel() if has_denoms else None
    n_ev = s1_a.size
    out = np.zeros(n_ev, dtype=np.float64)
    for idx in range(n_ev):
        n = int(st_a[idx])
        qv = float(q0_a[idx])
        tv = float(tau_a[idx])
        if not (math.isfinite(qv) and 0.0 < qv < 1.0 and math.isfinite(tv)):
            continue
        p_hyp = 0.0
        use_hyp = False
        if has_denoms and n1_a is not None and n0_a is not None:
            n1v = int(n1_a[idx])
            n0v = int(n0_a[idx])
            if n1v > 0 and n0v > 0:
                if n < 0 or n > n1v + n0v:
                    continue
                use_hyp = True
                p_hyp = _bb_cond_tail_hypergeom_scalar_py(int(s1_a[idx]), n, n1v, n0v, qv)
                if tv <= 1.0 + 1e-8 or n <= 1:
                    out[idx] = p_hyp
                    continue
        if (not use_hyp) and (n <= 0 or n > 512):
            continue
        k_obs = max(0, min(n, int(s1_a[idx])))
        lpmf = np.empty(n + 1, dtype=np.float64)
        lpmf[0] = 0.0
        if tv <= 1.0 + 1e-8 or n == 1:
            lo = math.log(qv / (1.0 - qv))
            for k in range(1, n + 1):
                lpmf[k] = lpmf[k - 1] + math.log((n - k + 1.0) / float(k)) + lo
        else:
            rho = min((tv - 1.0) / float(n - 1), 1.0 - 1e-6)
            M = (1.0 - rho) / rho
            al = qv * M
            be = (1.0 - qv) * M
            if not (al > 0.0):
                lpmf[0] = 0.0
                lpmf[1:] = -math.inf
            elif not (be > 0.0):
                lpmf[:n] = -math.inf
                lpmf[n] = 0.0
            else:
                for k in range(1, n + 1):
                    num = (n - k + 1.0) * (k - 1.0 + al)
                    den = float(k) * (n - k + be)
                    if num > 0.0 and den > 0.0:
                        lpmf[k] = lpmf[k - 1] + math.log(num / den)
                    else:
                        lpmf[k:] = -math.inf
                        break
        lmax = float(np.max(lpmf))
        d = lpmf - lmax
        pmf = np.where(d < -745.0, 0.0, np.exp(np.maximum(d, -745.0)))
        sp_sum = float(np.sum(pmf))
        if not (sp_sum > 0.0 and math.isfinite(sp_sum)):
            out[idx] = 1.0
            continue
        thresh = pmf[k_obs] * (1.0 + 1e-12)
        p_bb = float(min(1.0, max(0.0, float(np.sum(pmf[pmf <= thresh])) / sp_sum)))
        out[idx] = max(p_hyp, p_bb) if use_hyp else p_bb
    return out


def bb_cond_tail_dispatch(
    s1: np.ndarray,
    s_tot: np.ndarray,
    q0: np.ndarray,
    tau_cond: np.ndarray,
    *,
    n1: np.ndarray | None = None,
    n0: np.ndarray | None = None,
    backend: str = "auto",
    n_threads: int = 0,
) -> np.ndarray:
    """Dispatch Pillar B discrete conditional hypergeometric / overdispersed BB tail guard."""
    if n1 is not None and n0 is not None:
        if backend not in ("python", "numpy"):
            fn_h = _get_bb_cond_tail_hypergeom_fn(backend)
            if fn_h is not None:
                s1_c = np.ascontiguousarray(s1, dtype=np.int64).ravel()
                st_c = np.ascontiguousarray(s_tot, dtype=np.int64).ravel()
                n1_c = np.ascontiguousarray(n1, dtype=np.int64).ravel()
                n0_c = np.ascontiguousarray(n0, dtype=np.int64).ravel()
                q0_c = np.ascontiguousarray(q0, dtype=np.float64).ravel()
                tau_c = np.ascontiguousarray(tau_cond, dtype=np.float64).ravel()
                n_ev = s1_c.size
                if st_c.size != n_ev or n1_c.size != n_ev or n0_c.size != n_ev or q0_c.size != n_ev or tau_c.size != n_ev:
                    raise ValueError("s1, s_tot, n1, n0, q0, and tau_cond must have identical length.")
                out_p = np.empty(n_ev, dtype=np.float64)
                c_i64_p = ctypes.POINTER(ctypes.c_int64)
                c_f64_p = ctypes.POINTER(ctypes.c_double)
                rc = fn_h(
                    s1_c.ctypes.data_as(c_i64_p),
                    st_c.ctypes.data_as(c_i64_p),
                    n1_c.ctypes.data_as(c_i64_p),
                    n0_c.ctypes.data_as(c_i64_p),
                    q0_c.ctypes.data_as(c_f64_p),
                    tau_c.ctypes.data_as(c_f64_p),
                    int(n_ev),
                    int(n_threads),
                    out_p.ctypes.data_as(c_f64_p),
                )
                if rc != 0:
                    raise RuntimeError(f"quickmaffs_bb_cond_tail_hypergeom_f64 failed with status {rc}")
                return out_p
        return _bb_cond_tail_python(s1, s_tot, q0, tau_cond, n1=n1, n0=n0)

    if backend not in ("python", "numpy"):
        from .. import splicing_backend as _sb

        lib = _sb._load_lib("native" if backend == "auto" else backend)
        if lib is not None and hasattr(lib, "quickmaffs_bb_cond_tail_f64"):
            return _sb.bb_cond_tail_native(
                s1=s1,
                s_tot=s_tot,
                q0=q0,
                tau_cond=tau_cond,
                n_threads=int(n_threads),
                backend="native" if backend == "auto" else backend,
            )
        if backend == "native":
            raise RuntimeError(
                "libquickmaffs_splicing.so does not export quickmaffs_bb_cond_tail_f64; "
                "recompile native/quickmaffs_splicing.cpp."
            )
    return _bb_cond_tail_python(s1, s_tot, q0, tau_cond)


def _bb_log1p_minus_t_py(t: float) -> float:
    if abs(t) < 1e-2:
        return -(t * t) * (0.5 - t * ((1.0 / 3.0) - t * (0.25 - t * (0.2 - t * ((1.0 / 6.0) - t * (1.0 / 7.0))))))
    return math.log1p(t) - t


def _bb_lgamma_diff_rem_py(x: float, y: float) -> float:
    if y <= 0.0:
        return 0.0
    t = y / x
    xy = x + y
    inv_x = 1.0 / x
    inv_xy = 1.0 / xy
    d_binet = -(1.0 / 12.0) * (y * inv_x * inv_xy) + (1.0 / 360.0) * (inv_xy ** 3 - inv_x ** 3)
    return (y - 0.5) * math.log1p(t) + x * _bb_log1p_minus_t_py(t) + d_binet


def _bb_digamma_diff_cf_py(x: float, y: float) -> float:
    if y <= 0.0:
        return 0.0
    if x >= 1e4:
        xy = x + y
        r = y / (x * xy)
        r2 = (y * (2.0 * x + y)) / (x * x * xy * xy)
        return math.log1p(y / x) + 0.5 * r + (1.0 / 12.0) * r2
    return float(_digamma_np(x + y)) - float(_digamma_np(x))


def _bb_trigamma_diff_cf_py(x: float, y: float) -> float:
    if y <= 0.0:
        return 0.0
    if x >= 1e4:
        xy = x + y
        inv_x = 1.0 / x
        inv_xy = 1.0 / xy
        d1 = y * inv_x * inv_xy
        d2 = (y * (2.0 * x + y)) * (inv_x * inv_x) * (inv_xy * inv_xy)
        d3 = (y * (3.0 * x * x + 3.0 * x * y + y * y)) * (inv_x ** 3) * (inv_xy ** 3)
        return max(d1 + 0.5 * d2 + (1.0 / 6.0) * d3, 0.0)
    return max(float(_trigamma_np(x)) - float(_trigamma_np(x + y)), 0.0)


def _bb_closed_simplex_loglik_elem_py(k: float, n: float, eta: float, rho: float, is_boundary: bool = False) -> float:
    """Exact pure-Python closed-simplex Beta-Binomial log-likelihood (Receipt 03 Section 03.2.1)."""
    if is_boundary:
        if (k <= 0.0 and eta <= 0.0) or (k >= n and eta >= 0.0):
            return 0.0
        return -math.inf
    if not (n > 0.0) or k < 0.0 or k > n or not (math.isfinite(eta) and math.isfinite(rho)) or rho < 0.0 or rho >= 1.0:
        return math.nan
    lcomb = math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)
    if rho <= 1e-15:
        log_p = -float(_bb_ql_softplus_arr(np.array([-eta]))[0])
        log_q = -float(_bb_ql_softplus_arr(np.array([eta]))[0])
        t1 = (k * log_p) if k > 0.0 else 0.0
        t2 = ((n - k) * log_q) if (n - k) > 0.0 else 0.0
        return lcomb + t1 + t2
    pi_a, q_a = _bb_ql_expit_pair_arr(np.array([eta]))
    pi, om_pi = float(pi_a[0]), float(q_a[0])
    M = (1.0 - rho) / rho
    al = pi * M
    be = om_pi * M
    if (k > 0.0 and not (al > 0.0)) or ((n - k) > 0.0 and not (be > 0.0)):
        return -math.inf
    # Per-term cancellation-free evaluation: k*log(M) + (n-k)*log(M) - n*log(M) == 0 cancels analytically
    log_p = -float(_bb_ql_softplus_arr(np.array([-eta]))[0])
    log_q = -float(_bb_ql_softplus_arr(np.array([eta]))[0])
    log_M = math.log(M)
    if k > 0.0:
        term_a = (k * log_p + _bb_lgamma_diff_rem_py(al, k)) if al >= 1e4 else (math.lgamma(k + al) - math.lgamma(al) - k * log_M)
    else:
        term_a = 0.0
    if (n - k) > 0.0:
        term_b = ((n - k) * log_q + _bb_lgamma_diff_rem_py(be, n - k)) if be >= 1e4 else (math.lgamma((n - k) + be) - math.lgamma(be) - (n - k) * log_M)
    else:
        term_b = 0.0
    term_m = _bb_lgamma_diff_rem_py(M, n) if M >= 1e4 else (math.lgamma(n + M) - math.lgamma(M) - n * log_M)
    return lcomb + term_a + term_b - term_m


def _bb_profile_fit_on_basis_py(
    k_sub: np.ndarray,
    n_sub: np.ndarray,
    rho_sub: np.ndarray,
    u_mat: np.ndarray,
    gamma_warm: np.ndarray | None,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Pure-NumPy mirror of C++ `bb_profile_fit_on_basis`."""
    m_sub = k_sub.size
    rk = u_mat.shape[1]
    if m_sub == 0 or rk == 0:
        eta0 = np.zeros(m_sub, dtype=np.float64)
        ll0 = sum(
            _bb_closed_simplex_loglik_elem_py(float(k_sub[i]), float(n_sub[i]), 0.0, float(rho_sub[i]), False)
            for i in range(m_sub)
        )
        return np.zeros(rk, dtype=np.float64), eta0, float(ll0), True

    def _eval(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
        eta = u_mat @ g_vec
        if not np.all(np.isfinite(eta)):
            return eta, -math.inf
        ll = sum(
            _bb_closed_simplex_loglik_elem_py(float(k_sub[i]), float(n_sub[i]), float(eta[i]), float(rho_sub[i]), False)
            for i in range(m_sub)
        )
        return eta, float(ll)

    l_emp = np.log((k_sub + 0.5) / (n_sub - k_sub + 0.5))
    g_alt = u_mat.T @ l_emp
    if gamma_warm is not None:
        g_cur = gamma_warm.copy()
        eta_cur, ll_cur = _eval(g_cur)
        eta_a, ll_a = _eval(g_alt)
        if math.isfinite(ll_a) and (not math.isfinite(ll_cur) or ll_a > ll_cur):
            g_cur, eta_cur, ll_cur = g_alt.copy(), eta_a, ll_a
    else:
        g_cur = g_alt.copy()
        eta_cur, ll_cur = _eval(g_cur)

    conv = False
    for _ in range(max_iter):
        pi_v, q_v = _bb_ql_expit_pair_arr(eta_cur)
        pq = pi_v * q_v
        u_vec = np.empty(m_sub, dtype=np.float64)
        w_vec = np.empty(m_sub, dtype=np.float64)
        for i in range(m_sub):
            ki = float(k_sub[i])
            ni = float(n_sub[i])
            ri = float(rho_sub[i])
            pii = float(pi_v[i])
            pqi = float(pq[i])
            if ri <= 1e-15:
                u_vec[i] = ki - ni * pii
                w_vec[i] = max(ni * pqi, 1e-30)
            else:
                M = (1.0 - ri) / ri
                al = max(pii * M, 1e-300)
                be = max(float(q_v[i]) * M, 1e-300)
                A = _bb_digamma_diff_cf_py(al, ki)
                B = _bb_digamma_diff_cf_py(be, ni - ki)
                gi = M * pqi * (A - B)
                ta = _bb_trigamma_diff_cf_py(al, ki)
                tb = _bb_trigamma_diff_cf_py(be, ni - ki)
                w_obs = (M * M) * (pqi * pqi) * (ta + tb) - (1.0 - 2.0 * pii) * gi
                w_exp = (ni * pqi) / (1.0 + (ni - 1.0) * ri)
                u_vec[i] = gi
                w_vec[i] = max(w_obs, 0.25 * max(w_exp, 1e-30))
        grad = u_mat.T @ u_vec
        max_g = float(np.max(np.abs(grad)))
        scale_g = max(1.0, float(np.max(w_vec)))
        if max_g <= 1e-12 * scale_g:
            conv = True
            break
        H = (u_mat.T * w_vec[None, :]) @ u_mat
        H = 0.5 * (H + H.T)
        max_d = float(np.max(np.diag(H)))
        if not (max_d > 0.0 and math.isfinite(max_d)):
            conv = True
            break
        H[np.arange(rk), np.arange(rk)] += 1e-11 * max_d
        ev, V = np.linalg.eigh(H)
        emax = float(np.max(ev)) if ev.size else 0.0
        if emax > 0.0:
            cut = 1e-12 * emax
            inv_ev = np.where(ev > cut, 1.0 / np.maximum(ev, cut), 0.0)
            delta = V @ (inv_ev * (V.T @ grad))
        else:
            delta = np.zeros(rk, dtype=np.float64)
        if not (float(np.dot(grad, delta)) > 0.0 and np.all(np.isfinite(delta))):
            delta = grad / max(max_d, 1e-30)
        max_de = float(np.max(np.abs(u_mat @ delta)))
        if max_de > 6.0:
            delta = delta * (6.0 / max_de)
            max_de = 6.0
        if max_de <= 1e-13:
            conv = True
            break
        alpha = 1.0
        accepted = False
        g_try, eta_t, ll_t = g_cur, eta_cur, ll_cur
        for _ls in range(24):
            g_try = g_cur + alpha * delta
            eta_t, ll_t = _eval(g_try)
            if math.isfinite(ll_t) and ll_t >= ll_cur - 1e-13 * max(1.0, abs(ll_cur)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            conv = (max_g <= 1e-6 * scale_g) or (alpha * max_de <= 1e-8)
            break
        gain = ll_t - ll_cur
        step_de = alpha * max_de
        g_cur, eta_cur = g_try, eta_t
        ll_cur = max(ll_cur, ll_t)
        if (abs(gain) <= tol * max(1.0, abs(ll_cur)) and step_de <= 1e-8) or step_de <= 1e-12:
            conv = True
            break
    return g_cur, eta_cur, ll_cur, conv


def _bb_profile_lrt_python(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    rho: np.ndarray,
    bmask_null: np.ndarray | None = None,
    bmask_full: np.ndarray | None = None,
    max_iter: int = 50,
    tol: float = 1e-11,
) -> dict[str, np.ndarray]:
    """Pure-NumPy mirror of C++ `quickmaffs_bb_profile_lrt_f64` (< 1e-12 parity, zero SciPy)."""
    k_a = np.asarray(k_inc, dtype=np.float64)
    n_a = np.asarray(n_tot, dtype=np.float64)
    rho_a = np.asarray(rho, dtype=np.float64)
    e_count, m = k_a.shape
    f = q_full.shape[1]
    rho_2d = rho_a.ndim == 2
    out_ll_null = np.full(e_count, np.nan, dtype=np.float64)
    out_ll_full = np.full(e_count, np.nan, dtype=np.float64)
    out_lrt = np.full(e_count, np.nan, dtype=np.float64)
    out_pi_null = np.full((e_count, m), np.nan, dtype=np.float64)
    out_pi_full = np.full((e_count, m), np.nan, dtype=np.float64)
    out_conv = np.zeros(e_count, dtype=bool)

    for e in range(e_count):
        kr = k_a[e]
        nr = n_a[e]
        rr = rho_a[e] if rho_2d else np.full(m, float(rho_a[e]), dtype=np.float64)
        if not (
            np.all(np.isfinite(kr)) and np.all(np.isfinite(nr)) and np.all(nr > 0.0)
            and np.all(kr >= 0.0) and np.all(kr <= nr)
            and np.all(np.isfinite(rr)) and np.all(rr >= 0.0) and np.all(rr < 1.0)
        ):
            continue
        bn = (bmask_null[e].astype(bool) if bmask_null is not None else np.zeros(m, dtype=bool)) & (f > 1)
        bf = bmask_full[e].astype(bool) if bmask_full is not None else np.zeros(m, dtype=bool)

        idx_n = np.flatnonzero(~bn)
        eta_n = np.where(kr <= 0.0, -500.0, 500.0)
        ll_n = 0.0
        conv_n = True
        if idx_n.size > 0:
            if f > 1:
                u_n, _, _ = _bb_ql_extract_sub_basis_py(q_null, idx_n, False)
            else:
                u_n = np.zeros((idx_n.size, 0), dtype=np.float64)
            _, eta_sn, ll_n, conv_n = _bb_profile_fit_on_basis_py(
                kr[idx_n], nr[idx_n], rr[idx_n], u_n, None, max_iter, tol
            )
            eta_n[idx_n] = eta_sn
        pi_n, _ = _bb_ql_expit_pair_arr(eta_n)
        pi_n = np.where(bn, np.where(kr <= 0.0, 0.0, 1.0), pi_n)
        out_pi_null[e] = pi_n

        idx_f = np.flatnonzero(~bf)
        eta_f = np.where(kr <= 0.0, -500.0, 500.0)
        ll_f = 0.0
        conv_f = True
        if idx_f.size > 0:
            u_f, _, _ = _bb_ql_extract_sub_basis_py(q_full, idx_f, False)
            g_warm = u_f.T @ eta_n[idx_f] if u_f.shape[1] > 0 else None
            _, eta_sf, ll_f, conv_f = _bb_profile_fit_on_basis_py(
                kr[idx_f], nr[idx_f], rr[idx_f], u_f, g_warm, max_iter, tol
            )
            eta_f[idx_f] = eta_sf
        pi_f, _ = _bb_ql_expit_pair_arr(eta_f)
        pi_f = np.where(bf, np.where(kr <= 0.0, 0.0, 1.0), pi_f)
        out_pi_full[e] = pi_f

        if math.isfinite(ll_f) and math.isfinite(ll_n) and ll_f < ll_n:
            ll_f = ll_n
        out_ll_null[e] = ll_n
        out_ll_full[e] = ll_f
        out_lrt[e] = max(2.0 * (ll_f - ll_n), 0.0) if (math.isfinite(ll_f) and math.isfinite(ll_n)) else math.nan
        out_conv[e] = conv_n and conv_f
    return {
        "ll_null": out_ll_null,
        "ll_full": out_ll_full,
        "lrt": out_lrt,
        "pi_null": out_pi_null,
        "pi_full": out_pi_full,
        "converged": out_conv,
    }


def bb_profile_lrt(
    k_inc: np.ndarray,
    n_tot: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    rho: np.ndarray | float,
    *,
    max_iter: int = 50,
    tol: float = 1e-11,
    backend: str = "auto",
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Closed-simplex GL(F)-invariant Beta-Binomial Profile LRT across full & null recession faces.

    Directly implements Method Receipt 03 Section 03.2.1 (zero SciPy):
    branches explicitly on ``rho == 0`` before forming ``M = (1 - rho) / rho``, evaluates
    exact boundary continuity on both full and null KKT recession faces without artificial
    ``|beta|`` caps, and is strictly invariant under ``(X, c) -> (X M, M^T c)`` for all
    invertible ``M in GL(F)``.
    """
    k_a = np.ascontiguousarray(np.asarray(k_inc, dtype=np.float64))
    n_a = np.ascontiguousarray(np.asarray(n_tot, dtype=np.float64))
    x_a = np.asarray(X, dtype=np.float64)
    c_a = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if k_a.ndim == 1:
        k_a = k_a.reshape(1, -1)
        n_a = n_a.reshape(1, -1)
    e_count, m = k_a.shape
    if n_a.shape != (e_count, m) or x_a.shape[0] != m or c_a.shape != (x_a.shape[1],):
        raise ValueError("Incompatible shapes for bb_profile_lrt.")
    rho_arr = np.asarray(rho, dtype=np.float64)
    if rho_arr.ndim == 0:
        rho_arr = np.full(e_count, float(rho_arr), dtype=np.float64)
    cols_all = np.arange(m, dtype=np.int64)
    basis = _build_covered_nested_basis(x_a, c_a, cols_all)
    if basis is None:
        raise ValueError("Contrast is not estimable on the supplied design matrix X.")
    q_full = basis["Q_full"]
    q_null = basis["Q_null"]
    bn, bf, df_res, is_csep = _analyze_bb_boundaries_batch(
        k_a, n_a, q_full, q_null, backend=backend, n_threads=n_threads
    )
    if backend not in ("python", "numpy"):
        from .. import splicing_backend as _sb

        lib = _sb._load_lib("native" if backend == "auto" else backend)
        if lib is not None and hasattr(lib, "quickmaffs_bb_profile_lrt_f64"):
            res = _sb.bb_profile_lrt_native(
                k_a, n_a, q_full, q_null, rho_arr, bn, bf,
                max_iter=int(max_iter), tol=float(tol), n_threads=int(n_threads),
                backend="native" if backend == "auto" else backend,
            )
            res["bmask_null"] = bn
            res["bmask_full"] = bf
            res["df_resid"] = df_res
            res["is_contrast_sep"] = is_csep
            return res
        if backend == "native":
            raise RuntimeError(
                "libquickmaffs_splicing.so does not export quickmaffs_bb_profile_lrt_f64; "
                "recompile native/quickmaffs_splicing.cpp."
            )
    res = _bb_profile_lrt_python(k_a, n_a, q_full, q_null, rho_arr, bn, bf, max_iter=int(max_iter), tol=float(tol))
    res["bmask_null"] = bn
    res["bmask_full"] = bf
    res["df_resid"] = df_res
    res["is_contrast_sep"] = is_csep
    return res


def _bb_ql_hc2_null_cluster_pooled_py(
    u_mat: np.ndarray,
    c_sub: np.ndarray,
    w_null_sub: np.ndarray,
    fac_null_sub: np.ndarray,
    d_obs_sub: np.ndarray,
    sample_k_df: np.ndarray | None,
    df_cap: float,
    default_bin_floor: float,
    var_scale_sub: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Exact pure-NumPy mirror of C++ `bb_ql_hc2_null_cluster_pooled`."""
    w_max = float(np.max(w_null_sub)) if w_null_sub.size else 0.0
    if not (math.isfinite(w_max) and w_max > 0.0):
        return math.nan, math.nan, math.nan, default_bin_floor
    wn = np.maximum(w_null_sub, 0.0) / w_max
    H = (u_mat.T * wn[None, :]) @ u_mat
    H = 0.5 * (H + H.T)
    ev, V = np.linalg.eigh(H)
    if not np.all(np.isfinite(ev)) or float(ev[-1]) <= 0.0 or float(ev[0]) <= 1e-12 * float(ev[-1]):
        return math.nan, math.nan, math.nan, default_bin_floor
    H_inv = (V * (1.0 / ev)[None, :]) @ V.T
    v_vec = H_inv @ c_sub
    v_mod_norm = float(np.dot(c_sub, v_vec))
    if not (math.isfinite(v_mod_norm) and v_mod_norm > 0.0):
        return math.nan, math.nan, math.nan, default_bin_floor
    sw = np.sqrt(wn)
    a_g = u_mat @ v_vec
    u_proj = (sw[:, None]) * ((u_mat @ V) / np.sqrt(ev)[None, :])
    raw_h = np.sum(u_proj * u_proj, axis=1)
    hi = np.clip(raw_h, 0.0, 1.0 - 1e-12)
    inv_1mh = 1.0 / (1.0 - hi)
    a2w = (a_g * a_g) * wn
    v_hc2_norm = float(np.sum(a2w * d_obs_sub * inv_1mh))
    v_bin_norm = float(np.sum(a2w * fac_null_sub))
    g_w = a_g * sw * np.sqrt(inv_1mh)
    m_sub = u_mat.shape[0]
    k_vec = np.maximum(np.asarray(sample_k_df, dtype=np.float64), 1.0) if sample_k_df is not None else np.ones(m_sub, dtype=np.float64)
    g_w_var = g_w / np.power(k_vec, 0.25)
    if m_sub <= 512:
        M = np.eye(m_sub, dtype=np.float64) - u_proj @ u_proj.T
        MMT = M @ M.T
        tr_a = float(np.sum((g_w * g_w) * np.diag(MMT)))
        A_var = (g_w_var[:, None] * MMT) * g_w_var[None, :]
        tr_a2 = float(np.sum(A_var * A_var))
    else:
        g_u = u_proj.T @ u_proj
        r_mat = 2.0 * np.eye(u_proj.shape[1], dtype=np.float64) - g_u
        u_r = u_proj @ r_mat
        tr_a = 0.0
        tr_a2 = 0.0
        blk = 256
        for i0 in range(0, m_sub, blk):
            i1 = min(i0 + blk, m_sub)
            ur_i = u_r[i0:i1]
            gw_i = g_w[i0:i1]
            gwv_i = g_w_var[i0:i1]
            for j0 in range(i0, m_sub, blk):
                j1 = min(j0 + blk, m_sub)
                mmt = -(ur_i @ u_proj[j0:j1].T)
                if i0 == j0:
                    idx_d = np.arange(i1 - i0)
                    mmt[idx_d, idx_d] += 1.0
                    tr_a += float(np.sum((gw_i * gw_i) * np.diag(mmt)))
                    av_blk = (gwv_i[:, None] * mmt) * gwv_i[None, :]
                    tr_a2 += float(np.sum(av_blk * av_blk))
                else:
                    av_blk = (gwv_i[:, None] * mmt) * g_w_var[None, j0:j1]
                    tr_a2 += 2.0 * float(np.sum(av_blk * av_blk))
    if not (math.isfinite(tr_a) and tr_a > 0.0 and math.isfinite(tr_a2) and tr_a2 > 0.0 and math.isfinite(v_hc2_norm)):
        return math.nan, math.nan, math.nan, default_bin_floor
    bf_out = (
        float(np.clip(v_bin_norm / v_mod_norm, 1e-12, 1.0))
        if (math.isfinite(v_bin_norm) and v_bin_norm > 0.0)
        else default_bin_floor
    )
    df_raw = max((tr_a * tr_a) / tr_a2, 1.0)
    if var_scale_sub is not None:
        vs = np.asarray(var_scale_sub, dtype=np.float64).ravel()
        if vs.size == m_sub and np.all(np.isfinite(vs)) and np.all(vs > 0.0) and float(np.max(vs)) > 1.05 * float(np.min(vs)):
            if m_sub <= 512:
                M = np.eye(m_sub, dtype=np.float64) - u_proj @ u_proj.T
                MSMT = (M * vs[None, :]) @ M.T
                tr_a_s = float(np.sum((g_w * g_w) * np.diag(MSMT)))
                A_vs = (g_w_var[:, None] * MSMT) * g_w_var[None, :]
                tr_a2_s = float(np.sum(A_vs * A_vs))
            else:
                g_sig = (u_proj.T * vs[None, :]) @ u_proj
                u_sig = u_proj @ g_sig
                tr_a_s = 0.0
                tr_a2_s = 0.0
                blk = 256
                for i0 in range(0, m_sub, blk):
                    i1 = min(i0 + blk, m_sub)
                    up_i = u_proj[i0:i1]
                    us_i = u_sig[i0:i1]
                    vs_i = vs[i0:i1]
                    gw_i = g_w[i0:i1]
                    gwv_i = g_w_var[i0:i1]
                    for j0 in range(i0, m_sub, blk):
                        j1 = min(j0 + blk, m_sub)
                        up_j = u_proj[j0:j1]
                        vs_j = vs[j0:j1]
                        h_blk = up_i @ up_j.T
                        msmt = -(vs_i[:, None] + vs_j[None, :]) * h_blk + (us_i @ up_j.T)
                        if i0 == j0:
                            idx_d = np.arange(i1 - i0)
                            msmt[idx_d, idx_d] += vs_i
                            tr_a_s += float(np.sum((gw_i * gw_i) * np.maximum(np.diag(msmt), 0.0)))
                            av_blk = (gwv_i[:, None] * msmt) * gwv_i[None, :]
                            tr_a2_s += float(np.sum(av_blk * av_blk))
                        else:
                            av_blk = (gwv_i[:, None] * msmt) * g_w_var[None, j0:j1]
                            tr_a2_s += 2.0 * float(np.sum(av_blk * av_blk))
            if math.isfinite(tr_a_s) and tr_a_s > 0.0 and math.isfinite(tr_a2_s) and tr_a2_s > 0.0:
                df_raw = min(df_raw, max((tr_a_s * tr_a_s) / tr_a2_s, 1.0))
    if df_cap > 0.0 and math.isfinite(df_cap):
        df_raw = min(df_raw, max(df_cap, 1.0))
    return v_hc2_norm / v_mod_norm, df_raw, v_mod_norm / w_max, bf_out


def _spearman_corr_pure(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-aware pure-NumPy Spearman rank correlation (zero SciPy)."""
    n = x.size
    if n < 3:
        return 0.0

    def _avg_ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        sa = a[order]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sa[j] == sa[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_r
            i = j
        return ranks

    rx = _avg_ranks(x)
    ry = _avg_ranks(y)
    rx -= np.mean(rx)
    ry -= np.mean(ry)
    nx = float(np.linalg.norm(rx))
    ny = float(np.linalg.norm(ry))
    if nx <= 0.0 or ny <= 0.0:
        return 0.0
    return float(np.dot(rx, ry) / (nx * ny))


def _validate_splicing_ihw_covariate(
    ihw_covariate: np.ndarray,
    E: int,
    testable: np.ndarray,
    p_raw: np.ndarray,
    t_stat: np.ndarray,
    delta_psi: np.ndarray,
    K_raw: np.ndarray,
    N_eff: np.ndarray,
) -> np.ndarray:
    """Validate optional user-supplied `ihw_covariate` against contrast leakage (Receipt 03 Prop. 03.1).

    Raises ``ValueError`` if ``ihw_covariate`` has wrong shape, is non-numeric/all-NaN,
    or fails the Proposition 03.1 diagnostic contrast-leakage screen (direct contrast-output
    correlation in the upper-tail null bulk or label-permuted null rank-correlation screen).
    """
    cov = np.asarray(ihw_covariate, dtype=np.float64)
    if cov.ndim != 1 or cov.shape[0] != E:
        raise ValueError(f"ihw_covariate must be a 1D array of length E={E}, got shape {cov.shape}.")
    if E == 0:
        return cov.copy()
    fin = testable & np.isfinite(cov) & np.isfinite(p_raw)
    if not np.any(fin):
        raise ValueError("ihw_covariate contains no finite values on testable junctions.")

    # 1. Strictly column-permutation-invariant contrast-leakage screen on upper-tail null bulk (p_raw >= 0.30)
    hi = fin & (p_raw >= 0.30)
    n_hi = int(np.sum(hi))
    if n_hi >= 30:
        thr_hi = max(4.5 / math.sqrt(float(n_hi)), 0.15)
        cov_hi = cov[hi]
        ptp_hi = float(np.ptp(cov_hi))
        ptp_all = float(np.ptp(cov[fin]))
        # Catch direct discovery-indicator leakage (e.g. 1[p_raw < 0.05]): constant on null bulk, varies only in tail
        if ptp_hi <= 1e-12 and ptp_all > 1e-12:
            raise ValueError(
                "ihw_covariate failed Proposition 03.1 null-ancillarity screen: "
                "covariate is constant across all upper-tail null junctions (p_raw >= 0.30) "
                "and varies solely in the small-p tail (direct discovery-indicator leakage)."
            )
        if ptp_hi > 0.0:
            for name, arr in (
                ("p_raw", p_raw[hi]),
                ("|t_stat|", np.abs(t_stat[hi])),
                ("|delta_psi|", np.abs(delta_psi[hi])),
            ):
                ok_a = np.isfinite(arr)
                if int(np.sum(ok_a)) >= 30 and float(np.ptp(arr[ok_a])) > 0.0:
                    rho_s = abs(_spearman_corr_pure(cov_hi[ok_a], arr[ok_a]))
                    if rho_s > thr_hi:
                        raise ValueError(
                            f"ihw_covariate failed Proposition 03.1 null-ancillarity screen: "
                            f"|Spearman(ihw_covariate, {name})| = {rho_s:.4f} > {thr_hi:.4f} "
                            f"on upper-tail null junctions (n={int(np.sum(ok_a))}). "
                            "Never supply contrast outputs (p_raw, |t_stat|, |delta_psi|, s_min) as ihw_covariate."
                        )
    return cov.copy()


def _classify_splicing_randomization_design(
    q_full: np.ndarray,
    q_null: np.ndarray,
    arm_flag: np.ndarray | None,
) -> dict[str, object]:
    """Strictly GL(F)-, scale-, sign-flip-, and order-invariant randomization group detector.

    Classifies the covered design ``(Q_full, Q_null)`` into one of:
      - ``"signflip_1sample"``: rank-1 intercept/one-sample design (``Q_null`` has 0 columns).
      - ``"unstratified_two_arm"``: binary arm contrast with a single active exchangeability
        stratum (e.g. ``~ 1 + arm``, or one-way ANOVA ``~ A + B + C`` contrasting ``B - A``
        where inactive strata are block-orthogonal in ``P_null``).
      - ``"matched_pairs"``: discrete strata where every active stratum has exact size 2
        with 1 control and 1 treated sample (``1v1``) and balanced symmetric contrast weights.
      - ``"stratified_two_arm"``: discrete strata (``>= 2`` active strata, constant ``Q_null``
        within each stratum) where every active stratum contains both arms and at least one
        active stratum has size ``> 2``.
      - ``"unsupported"``: nontrivial continuous or confounded nuisance covariates where no
        valid finite-sample discrete randomization group is established.
    """
    m, r = q_full.shape
    r_null = q_null.shape[1]
    if m < 2 or r < 1:
        return {"kind": "unsupported", "note": "Insufficient covered samples or design rank for exact randomization."}
    if r == 1 or r_null == 0:
        return {"kind": "signflip_1sample", "active_idx": np.arange(m, dtype=np.int64)}
    if arm_flag is None:
        return {
            "kind": "unsupported",
            "note": (
                "Exact randomization unavailable: continuous or non-binary unclustered contrast "
                "with nuisance covariates does not define a valid finite-sample permutation group."
            ),
        }

    act_mask = arm_flag >= 0
    act_idx = np.flatnonzero(act_mask)
    if act_idx.size < 2 or not (np.any(arm_flag[act_idx] == 0) and np.any(arm_flag[act_idx] == 1)):
        return {"kind": "unsupported", "note": "Binary contrast lacks active samples in both arms."}

    # Group rows of Q_null into discrete equivalence classes (||Q_null[i] - Q_null[j]||_2 <= 1e-8).
    # Because ||Q_null[i] - Q_null[j]||_2 == ||P_null[i] - P_null[j]||_2, this partition is
    # strictly invariant to GL(F) design reparameterizations and orthogonal rotations of Q_null.
    stratum_id = np.full(m, -1, dtype=np.int64)
    strata_rows: list[np.ndarray] = []
    # O(m) fast path for unstratified two-arm designs (constant Q_null across all rows)
    q0_diff = np.linalg.norm(q_null - q_null[0:1, :], axis=1)
    if float(np.max(q0_diff)) <= 1e-8:
        all_rows = np.arange(m, dtype=np.int64)
        stratum_id[:] = 0
        strata_rows.append(all_rows)
    else:
        for i in range(m):
            if stratum_id[i] >= 0:
                continue
            unassigned = np.flatnonzero(stratum_id < 0)
            diffs = np.linalg.norm(q_null[unassigned, :] - q_null[i : i + 1, :], axis=1)
            members = unassigned[diffs <= 1e-8]
            # Early exit on mixed active/inactive or singleton/single-arm active strata:
            # prevents O(m^2) scans when continuous covariates yield m singleton strata!
            af_m = arm_flag[members]
            has_act_m = bool(np.any(af_m >= 0))
            if has_act_m:
                if bool(np.any(af_m < 0)):
                    return {
                        "kind": "unsupported",
                        "note": "Exact randomization unavailable: nuisance stratum mixes active and inactive contrast rows.",
                    }
                if (not np.any(af_m == 0)) or (not np.any(af_m == 1)):
                    return {
                        "kind": "unsupported",
                        "note": (
                            "Exact randomization unavailable: nontrivial nuisance covariates create "
                            "single-arm or singleton covariate profiles without a valid permutation group."
                        ),
                    }
            b_id = len(strata_rows)
            stratum_id[members] = b_id
            strata_rows.append(members)

    n_strata = len(strata_rows)
    centroids = np.empty((n_strata, r_null), dtype=np.float64)
    for b_id, members in enumerate(strata_rows):
        mu_b = np.mean(q_null[members, :], axis=0)
        if float(np.max(np.linalg.norm(q_null[members, :] - mu_b[None, :], axis=1))) > 1e-7:
            return {
                "kind": "unsupported",
                "note": "Exact randomization unavailable: nuisance design rows do not form clean discrete strata.",
            }
        centroids[b_id] = mu_b
    for b1 in range(n_strata - 1):
        if float(np.min(np.linalg.norm(centroids[b1 + 1 :, :] - centroids[b1 : b1 + 1, :], axis=1))) <= 1e-6:
            return {
                "kind": "unsupported",
                "note": "Exact randomization unavailable: nuisance strata are not cleanly separated.",
            }

    # Verify active/inactive separation and two-arm presence in every active stratum
    u_dir = q_full[:, -1]
    u_max = float(np.max(np.abs(u_dir)))
    if not (math.isfinite(u_max) and u_max > 0.0):
        return {"kind": "unsupported", "note": "Degenerate contrast direction."}

    active_strata: list[np.ndarray] = []
    inactive_strata: list[np.ndarray] = []
    jumps: list[float] = []
    n0_list: list[int] = []
    n1_list: list[int] = []
    pair_sym_ok = True

    for members in strata_rows:
        af_b = arm_flag[members]
        has_act = bool(np.any(af_b >= 0))
        has_inact = bool(np.any(af_b < 0))
        if has_act and has_inact:
            return {
                "kind": "unsupported",
                "note": "Exact randomization unavailable: nuisance stratum mixes active and inactive contrast rows.",
            }
        if not has_act:
            inactive_strata.append(members)
            continue
        m0 = members[af_b == 0]
        m1 = members[af_b == 1]
        if m0.size == 0 or m1.size == 0:
            return {
                "kind": "unsupported",
                "note": (
                    "Exact randomization unavailable: nontrivial nuisance covariates create "
                    "single-arm or singleton covariate profiles without a valid permutation group."
                ),
            }
        u0 = u_dir[m0]
        u1 = u_dir[m1]
        if float(np.ptp(u0)) > 1e-7 * u_max or float(np.ptp(u1)) > 1e-7 * u_max:
            return {
                "kind": "unsupported",
                "note": "Exact randomization unavailable: contrast weight varies within a nuisance stratum.",
            }
        u0_v = float(np.mean(u0))
        u1_v = float(np.mean(u1))
        jumps.append(u1_v - u0_v)
        if abs(u1_v + u0_v) > 1e-7 * u_max:
            pair_sym_ok = False
        active_strata.append(members)
        n0_list.append(int(m0.size))
        n1_list.append(int(m1.size))

    if not active_strata:
        return {"kind": "unsupported", "note": "No active two-arm strata found."}
    jump_arr = np.asarray(jumps, dtype=np.float64)
    if float(np.min(jump_arr)) <= 0.0 or float(np.ptp(jump_arr)) > 1e-7 * float(np.max(jump_arr)):
        return {
            "kind": "unsupported",
            "note": "Exact randomization unavailable: contrast scale is inconsistent across nuisance strata.",
        }

    # If inactive strata exist (e.g. a 3rd arm in one-way ANOVA), verify P_null cleanly
    # block-decouples active rows from inactive rows so within-active permutations leave P_null invariant.
    if inactive_strata:
        inact_idx = np.concatenate(inactive_strata)
        q_inact_t = q_null[inact_idx, :].T
        blk_sz = 512
        for a0 in range(0, act_idx.size, blk_sz):
            p_cross = q_null[act_idx[a0 : a0 + blk_sz], :] @ q_inact_t
            if float(np.max(np.abs(p_cross))) > 1e-7:
                return {
                    "kind": "unsupported",
                    "note": "Exact randomization unavailable: active contrast rows couple with inactive nuisance rows.",
                }

    n_act_strata = len(active_strata)
    if n_act_strata == 1:
        # Single active stratum with constant Q_null on active rows (unstratified two-arm)
        return {
            "kind": "unstratified_two_arm",
            "active_idx": act_idx,
            "arm_labels_act": arm_flag[act_idx].astype(np.uint8),
            "stratum_ids": stratum_id,
            "active_strata": active_strata,
        }

    if all(n0 == 1 and n1 == 1 for n0, n1 in zip(n0_list, n1_list)) and pair_sym_ok:
        pairs_list: list[tuple[int, int]] = []
        for members in active_strata:
            i0 = int(members[arm_flag[members] == 0][0])
            i1 = int(members[arm_flag[members] == 1][0])
            pairs_list.append((i0, i1))
        return {
            "kind": "matched_pairs",
            "active_idx": act_idx,
            "pairs": pairs_list,
            "stratum_ids": stratum_id,
            "active_strata": active_strata,
        }

    # General discrete multi-sample stratified two-arm design
    act_stratum_id = np.empty(act_idx.size, dtype=np.int64)
    pos_map = np.full(m, -1, dtype=np.int64)
    pos_map[act_idx] = np.arange(act_idx.size, dtype=np.int64)
    for b_loc, members in enumerate(active_strata):
        act_stratum_id[pos_map[members]] = b_loc
    n_perms_exact = 1
    for n0, n1 in zip(n0_list, n1_list):
        n_perms_exact *= math.comb(n0 + n1, n1)
    return {
        "kind": "stratified_two_arm",
        "active_idx": act_idx,
        "arm_labels_act": arm_flag[act_idx].astype(np.uint8),
        "act_stratum_ids": act_stratum_id,
        "stratum_ids": stratum_id,
        "active_strata": active_strata,
        "n_strata": n_act_strata,
        "stratum_n0": n0_list,
        "stratum_n1": n1_list,
        "n_perms_exact": int(n_perms_exact),
    }


def _exact_perm_stratified_2arm(
    scores_soa: np.ndarray,
    arm_labels: np.ndarray,
    stratum_ids: np.ndarray,
    *,
    max_perms: int = 131072,
    seed: int = 0,
    tol_rel: float = 1e-12,
) -> dict[str, object]:
    """Exact within-stratum two-arm permutation test (exact product enumeration or MC fallback, zero SciPy)."""
    s = np.ascontiguousarray(scores_soa, dtype=np.float64)
    if s.ndim == 1:
        s = s.reshape(-1, 1)
    n_s, G = s.shape
    arm = np.asarray(arm_labels, dtype=np.uint8).ravel()
    st = np.asarray(stratum_ids, dtype=np.int64).ravel()
    uniq_st = np.unique(st)
    B = int(uniq_st.size)

    # Pre-scale raw scores via frexp/ldexp BEFORE stratum centering so subnormal scales never underflow
    fin_feat = np.all(np.isfinite(s), axis=0)
    mx_s = np.where(fin_feat, np.max(np.abs(s), axis=0), np.nan)
    s_scaled = np.zeros_like(s)
    rexp = np.zeros(G, dtype=np.int64)
    nz_raw = fin_feat & (mx_s > 0.0)
    for g in np.flatnonzero(nz_raw):
        _, eg = math.frexp(float(mx_s[g]))
        rexp[g] = eg
        s_scaled[:, g] = np.ldexp(s[:, g], -eg)

    # Stratum-centered scores (exact compensated two-pass centering per stratum)
    c_mat = np.zeros_like(s_scaled)
    strata_idx: list[np.ndarray] = []
    strata_n1: list[int] = []
    strata_k_mc: list[int] = []
    strata_sgn_mc: list[float] = []
    n_perms_exact = 1
    for b_val in uniq_st:
        idx_b = np.flatnonzero(st == b_val)
        nb = int(idx_b.size)
        n1_b = int(np.sum(arm[idx_b] == 1))
        n0_b = nb - n1_b
        strata_idx.append(idx_b)
        strata_n1.append(n1_b)
        # Canonical arm-reversal-symmetric selection size & sign for Monte Carlo branch
        if n1_b < n0_b:
            strata_k_mc.append(n1_b)
            strata_sgn_mc.append(1.0)
        elif n1_b > n0_b:
            strata_k_mc.append(n0_b)
            strata_sgn_mc.append(-1.0)
        else:
            strata_k_mc.append(n1_b)
            strata_sgn_mc.append(1.0 if int(arm[idx_b[0]]) == 1 else -1.0)
        n_perms_exact *= math.comb(nb, n1_b)
        sb = s_scaled[idx_b, :]
        # Zero out strictly constant strata directly to avoid IEEE-754 sum(x/nb) != x roundoff
        is_const_b = np.ptp(sb, axis=0) == 0.0
        m0 = np.sum(sb / float(nb), axis=0, keepdims=True)
        r = sb - m0
        cb_mat = r - np.sum(r / float(nb), axis=0, keepdims=True)
        if np.any(is_const_b):
            cb_mat[:, is_const_b] = 0.0
        c_mat[idx_b, :] = cb_mat

    # Re-normalize centered scores via frexp/ldexp for exact scale invariance after cancellation;
    # discard pure IEEE-754 centering roundoff (<= 1e-13 relative to unit-scaled max|s_scaled|).
    mx_c = np.where(fin_feat, np.max(np.abs(c_mat), axis=0), np.nan)
    u_mat = np.zeros_like(c_mat)
    exps = np.zeros(G, dtype=np.int64)
    nonzero_feat = fin_feat & (mx_c > 1e-13)
    for g in np.flatnonzero(nonzero_feat):
        _, cexp = math.frexp(float(mx_c[g]))
        exps[g] = rexp[g] + cexp
        u_mat[:, g] = np.ldexp(c_mat[:, g], -cexp)

    # Exact bit-symmetric observed statistic under arm -> 1 - arm
    t_obs_u = np.zeros(G, dtype=np.float64)
    for idx_b, sgn_b in zip(strata_idx, strata_sgn_mc):
        sel_arm = idx_b[arm[idx_b] == (1 if sgn_b > 0.0 else 0)]
        t_obs_u += sgn_b * np.sum(u_mat[sel_arm, :], axis=0)
    t_obs = np.array(
        [
            float(np.ldexp(np.float64(t_obs_u[g]), int(exps[g])))
            if nonzero_feat[g]
            else (0.0 if fin_feat[g] else np.nan)
            for g in range(G)
        ],
        dtype=np.float64,
    )
    abs_obs = np.abs(t_obs_u)
    tol_vec = float(tol_rel) * np.maximum(1.0, abs_obs)

    b_strict = np.zeros(G, dtype=np.uint64)
    b_tie = np.zeros(G, dtype=np.uint64)
    is_exact = bool(n_perms_exact <= int(max_perms))

    if is_exact:
        # Precompute per-stratum combination sum tables using the exact same (k_b, sgn_b)
        # orientation as t_obs_u so t_obs_u is guaranteed bit-identical to an enumerated member.
        comb_sums: list[np.ndarray] = []
        for idx_b, k_b, sgn_b in zip(strata_idx, strata_k_mc, strata_sgn_mc):
            combs = list(itertools.combinations(idx_b.tolist(), k_b))
            tbl = np.empty((len(combs), G), dtype=np.float64)
            for ci, comb in enumerate(combs):
                tbl[ci, :] = sgn_b * np.sum(u_mat[list(comb), :], axis=0)
            comb_sums.append(tbl)

        last_tbl = comb_sums[-1]
        if B == 1:
            vals = np.abs(last_tbl)
            b_strict = np.sum(vals > (abs_obs[None, :] + tol_vec[None, :]), axis=0, dtype=np.uint64)
            b_tie = np.sum(np.abs(vals - abs_obs[None, :]) <= tol_vec[None, :], axis=0, dtype=np.uint64)
        else:
            prefix_ranges = [range(tbl.shape[0]) for tbl in comb_sums[:-1]]
            for tup in itertools.product(*prefix_ranges):
                acc = np.zeros(G, dtype=np.float64)
                for bi, ci in enumerate(tup):
                    acc += comb_sums[bi][ci]
                vals = np.abs(last_tbl + acc[None, :])
                b_strict += np.sum(vals > (abs_obs[None, :] + tol_vec[None, :]), axis=0, dtype=np.uint64)
                b_tie += np.sum(np.abs(vals - abs_obs[None, :]) <= tol_vec[None, :], axis=0, dtype=np.uint64)
        n_total = int(n_perms_exact)
        p_exact = (b_strict.astype(np.float64) + b_tie.astype(np.float64)) / float(n_total)
        p_mid = (b_strict.astype(np.float64) + 0.5 * b_tie.astype(np.float64)) / float(n_total)
    else:
        n_mc = max(int(max_perms), 1)
        rng = np.random.default_rng(int(seed))
        chunk = min(256, n_mc)
        done = 0
        while done < n_mc:
            cur = min(chunk, n_mc - done)
            tot = np.zeros((cur, G), dtype=np.float64)
            for idx_b, k_b, sgn_b in zip(strata_idx, strata_k_mc, strata_sgn_mc):
                nb = int(idx_b.size)
                # Vectorized independent uniform within-stratum choice of k_b = min(n1_b, n0_b) items
                keys = rng.random((cur, nb))
                sel_loc = np.argpartition(keys, k_b - 1, axis=1)[:, :k_b]
                sel_rows = idx_b[sel_loc]  # (cur, k_b)
                tot += sgn_b * np.sum(u_mat[sel_rows, :], axis=1)
            vals = np.abs(tot)
            b_strict += np.sum(vals > (abs_obs[None, :] + tol_vec[None, :]), axis=0, dtype=np.uint64)
            b_tie += np.sum(np.abs(vals - abs_obs[None, :]) <= tol_vec[None, :], axis=0, dtype=np.uint64)
            done += cur
        n_total = n_mc
        p_exact = (b_strict.astype(np.float64) + b_tie.astype(np.float64) + 1.0) / float(n_total + 1)
        p_mid = (b_strict.astype(np.float64) + 0.5 * b_tie.astype(np.float64) + 0.5) / float(n_total + 1)

    zero_feat = fin_feat & (~nonzero_feat)
    if np.any(zero_feat):
        p_exact[zero_feat] = 1.0
        p_mid[zero_feat] = 0.5
        b_strict[zero_feat] = 0
        b_tie[zero_feat] = np.uint64(n_total)
    if np.any(~fin_feat):
        p_exact[~fin_feat] = np.nan
        p_mid[~fin_feat] = np.nan
        b_strict[~fin_feat] = 0
        b_tie[~fin_feat] = 0

    return {
        "t_obs": t_obs,
        "p_exact": np.clip(p_exact, 0.0, 1.0),
        "p_mid": np.clip(p_mid, 0.0, 1.0),
        "b_strict": b_strict,
        "b_tie": b_tie,
        "n_total": np.full(G, n_total, dtype=np.uint64),
        "is_exact": np.full(G, is_exact, dtype=bool),
        "method": "exact_perm_stratified_2arm",
        "n_strata": B,
        "n_perms_exact": int(n_perms_exact),
    }


def _build_splicing_donor_evidence_and_exact(
    *,
    sample_scores_unsigned: np.ndarray | None,
    sample_scores_signed: np.ndarray | None,
    X_arr: np.ndarray,
    c_arr: np.ndarray,
    cov_sample_mask: np.ndarray,
    cl_ids: np.ndarray | None,
    n_clusters: int,
    case_mask: np.ndarray | None,
    ctrl_mask: np.ndarray | None,
    testable: np.ndarray,
    exact_perm: bool,
    max_perms: int,
    perm_seed: int,
    feature_ids: np.ndarray | list[str] | None,
    donor_ids: np.ndarray | list[str] | None,
    method_name: str,
    backend: str,
    n_threads: int,
    exact_valid_mask: np.ndarray | None = None,
    exact_sym_1sample_mask: np.ndarray | None = None,
):
    """Build null-fit `DonorEvidence` ledger and run valid finite-sample randomization."""
    if sample_scores_unsigned is None or sample_scores_signed is None:
        return None, None, None, None, None
    from ..exact_inference import DonorEvidence, exact_perm_2arm_cr2, exact_signflip_cr2, spa_signflip_cr2

    del case_mask, ctrl_mask  # Never override exact GL(F) nuisance-design classification via raw masks

    E, N = sample_scores_unsigned.shape
    ev_valid_mask = np.asarray(testable if exact_valid_mask is None else exact_valid_mask, dtype=bool)
    fids = (
        tuple(str(f_i) for f_i in feature_ids)
        if feature_ids is not None
        else tuple(f"jx_{i}" for i in range(E))
    )
    # Restrict strictly to arm-blind covered samples so zero-coverage samples never dilute exact randomization
    cov_cols = np.flatnonzero(np.asarray(cov_sample_mask, dtype=bool))
    if cov_cols.size < 2:
        cov_cols = np.arange(N, dtype=np.int64)

    # Strictly GL(F)-, scale-, and permutation-invariant design & randomization group classification
    basis_g = _build_covered_nested_basis(X_arr, c_arr, cov_cols, allow_saturated=True)
    af_g: np.ndarray | None = None
    if basis_g is not None:
        af_g = _detect_binary_contrast_arms(basis_g["Q_full"], basis_g["Q_null"])
        design_info = _classify_splicing_randomization_design(basis_g["Q_full"], basis_g["Q_null"], af_g)
    else:
        design_info = {"kind": "unsupported", "note": "Unidentifiable contrast on covered samples."}
    d_kind = str(design_info["kind"])
    ex_backend = "python" if backend in ("python", "numpy") else "auto"

    def _unsupported_return(ev_obj_in, note_str: str):
        if not exact_perm:
            return ev_obj_in, None, None, None, None
        nan_e = np.full(E, np.nan, dtype=np.float64)
        ex_unsup = {
            "p_exact": nan_e.copy(),
            "p_mid": nan_e.copy(),
            "is_exact": np.zeros(E, dtype=bool),
            "valid": False,
            "randomization_group": "unsupported",
            "note": note_str,
        }
        return ev_obj_in, ex_unsup, nan_e.copy(), nan_e.copy(), nan_e.copy()

    if cl_ids is not None and n_clusters >= 2:
        cl_cov = cl_ids[cov_cols]
        cl_counts_all = np.bincount(cl_cov, minlength=n_clusters)
        act_donors_arr = np.flatnonzero(cl_counts_all > 0)
        act_donors = act_donors_arr.tolist()
        p_eff = len(act_donors)
        dids = (
            tuple(str(donor_ids[p]) for p in act_donors)
            if donor_ids is not None and len(donor_ids) >= n_clusters
            else tuple(f"cluster_{p}" for p in act_donors)
        )
        n_obs_d = cl_counts_all[act_donors_arr].astype(np.int64)
        order_cl = np.argsort(cl_cov, kind="mergesort")
        cl_ends = np.cumsum(n_obs_d)
        cl_starts = np.empty(p_eff, dtype=np.int64)
        if p_eff > 0:
            cl_starts[0] = 0
            cl_starts[1:] = cl_ends[:-1]

        # Classify donors into pure-arm (0 or 1), purely inactive (-1), or mixed.
        # Inactive donors (e.g. arm C in one-way ANOVA contrasting B - A) are excluded from
        # between-donor two-arm permutations rather than triggering invalid sign-flips.
        pure_two_arm = False
        cand_arm = np.full(p_eff, -1, dtype=np.int8)
        has_mixed_donor = False
        if af_g is not None and p_eff >= 2:
            af_sorted = af_g[order_cl]
            for loc_p in range(p_eff):
                seg = af_sorted[cl_starts[loc_p] : cl_ends[loc_p]]
                v0 = int(seg[0])
                if seg.size > 1 and np.any(seg != v0):
                    has_mixed_donor = True
                    break
                cand_arm[loc_p] = v0
            if (not has_mixed_donor) and np.any(cand_arm == 0) and np.any(cand_arm == 1):
                pure_two_arm = True

        if pure_two_arm:
            act_d_locs = [loc_p for loc_p in range(p_eff) if cand_arm[loc_p] >= 0]
            act_d_names = tuple(dids[loc_p] for loc_p in act_d_locs)
            act_d_nobs = n_obs_d[act_d_locs]
            act_d_arm = cand_arm[act_d_locs]
            p_act_d = len(act_d_locs)

            if d_kind == "unstratified_two_arm":
                donor_arm = act_d_arm.astype(np.uint8)
                src_cov = sample_scores_unsigned[:, cov_cols]
                orth_d = _sum_scores_by_cluster(src_cov, order_cl, cl_starts, act_d_locs)
                ev_obj = DonorEvidence(
                    donor_ids=act_d_names,
                    orth_scores=np.ascontiguousarray(orth_d, dtype=np.float64),
                    feature_ids=fids,
                    n_obs=act_d_nobs,
                    arm_labels=donor_arm,
                    design_type="two_arm",
                    modality="splicing",
                    metadata={
                        "method": method_name,
                        "randomization_group": "donor_two_arm",
                        "n_clusters": int(p_act_d),
                        "max_perms": int(max_perms),
                        "perm_seed": int(perm_seed),
                    },
                )
                if not exact_perm:
                    return ev_obj, None, None, None, None
                ex_res = exact_perm_2arm_cr2(
                    ev_obj, donor_arm, max_perms=int(max_perms), seed=int(perm_seed),
                    n_threads=int(n_threads), backend=ex_backend,
                )
                ex_res = dict(ex_res)
                p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
                p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
                ex_res["p_exact"] = p_ex.copy()
                ex_res["p_mid"] = p_mid.copy()
                return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

            if d_kind in ("matched_pairs", "stratified_two_arm"):
                stratum_cov = np.asarray(design_info["stratum_ids"], dtype=np.int64)
                st_sorted = stratum_cov[order_cl]
                donor_st = np.full(p_act_d, -1, dtype=np.int64)
                clean_donor_strata = True
                for loc_i, loc_p in enumerate(act_d_locs):
                    seg = st_sorted[cl_starts[loc_p] : cl_ends[loc_p]]
                    s0 = int(seg[0])
                    if seg.size > 1 and np.any(seg != s0):
                        clean_donor_strata = False
                        break
                    donor_st[loc_i] = s0
                if clean_donor_strata:
                    uniq_dst = np.unique(donor_st)
                    d_n0 = [int(np.sum((donor_st == b) & (act_d_arm == 0))) for b in uniq_dst]
                    d_n1 = [int(np.sum((donor_st == b) & (act_d_arm == 1))) for b in uniq_dst]
                    if all(a >= 1 and b >= 1 for a, b in zip(d_n0, d_n1)):
                        src_cov = sample_scores_unsigned[:, cov_cols]
                        orth_d = _sum_scores_by_cluster(src_cov, order_cl, cl_starts, act_d_locs)
                        if len(uniq_dst) >= 2 and all(a == 1 and b == 1 for a, b in zip(d_n0, d_n1)):
                            p_pairs = len(uniq_dst)
                            pair_scores = np.empty((p_pairs, E), dtype=np.float64)
                            pair_dids: list[str] = []
                            pair_nobs = np.empty(p_pairs, dtype=np.int64)
                            for bi, b_val in enumerate(uniq_dst):
                                loc0 = int(np.flatnonzero((donor_st == b_val) & (act_d_arm == 0))[0])
                                loc1 = int(np.flatnonzero((donor_st == b_val) & (act_d_arm == 1))[0])
                                pair_scores[bi] = orth_d[loc1] - orth_d[loc0]
                                pair_dids.append(f"pair_{bi}({act_d_names[loc0]},{act_d_names[loc1]})")
                                pair_nobs[bi] = act_d_nobs[loc0] + act_d_nobs[loc1]
                            ev_obj = DonorEvidence(
                                donor_ids=tuple(pair_dids),
                                orth_scores=np.ascontiguousarray(pair_scores, dtype=np.float64),
                                feature_ids=fids,
                                n_obs=pair_nobs,
                                arm_labels=None,
                                design_type="paired",
                                modality="splicing",
                                metadata={
                                    "method": method_name,
                                    "randomization_group": "donor_matched_pairs",
                                    "n_pairs": int(p_pairs),
                                    "n_clusters": int(p_act_d),
                                    "max_perms": int(max_perms),
                                    "perm_seed": int(perm_seed),
                                },
                            )
                            if not exact_perm:
                                return ev_obj, None, None, None, None
                            ex_res = exact_signflip_cr2(
                                ev_obj, max_flips=int(max_perms), seed=int(perm_seed),
                                n_threads=int(n_threads), backend=ex_backend,
                            )
                            if p_pairs > 18:
                                spa_r = spa_signflip_cr2(ev_obj, n_threads=int(n_threads), backend=ex_backend)
                                ex_res["p_spa"] = spa_r["p_spa"]
                            ex_res = dict(ex_res)
                            p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
                            p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
                            ex_res["p_exact"] = p_ex.copy()
                            ex_res["p_mid"] = p_mid.copy()
                            return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

                        # General stratified between-donor two-arm permutation
                        ev_obj = DonorEvidence(
                            donor_ids=act_d_names,
                            orth_scores=np.ascontiguousarray(orth_d, dtype=np.float64),
                            feature_ids=fids,
                            n_obs=act_d_nobs,
                            arm_labels=None,
                            design_type="cr2",
                            modality="splicing",
                            metadata={
                                "method": method_name,
                                "randomization_group": "donor_stratified_two_arm",
                                "stratum_ids": donor_st.tolist(),
                                "arm_labels": act_d_arm.astype(int).tolist(),
                                "n_strata": int(len(uniq_dst)),
                                "n_clusters": int(p_act_d),
                                "max_perms": int(max_perms),
                                "perm_seed": int(perm_seed),
                            },
                        )
                        if not exact_perm:
                            return ev_obj, None, None, None, None
                        ex_res = _exact_perm_stratified_2arm(
                            orth_d, act_d_arm.astype(np.uint8), donor_st,
                            max_perms=int(max_perms), seed=int(perm_seed),
                        )
                        ex_res = dict(ex_res)
                        p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
                        p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
                        ex_res["p_exact"] = p_ex.copy()
                        ex_res["p_mid"] = p_mid.copy()
                        return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

            # Between-donor binary contrast with nontrivial/continuous nuisance covariates -> invalid unrestricted perm
            note = str(design_info.get(
                "note",
                "Exact randomization unavailable: between-donor contrast with nontrivial nuisance covariates "
                "does not form an exchangeable discrete randomization group.",
            ))
            src_cov = sample_scores_signed[:, cov_cols]
            orth_d = _sum_scores_by_cluster(src_cov, order_cl, cl_starts)
            ev_obj = DonorEvidence(
                donor_ids=dids,
                orth_scores=np.ascontiguousarray(orth_d, dtype=np.float64),
                feature_ids=fids,
                n_obs=n_obs_d,
                arm_labels=None,
                design_type="cr2",
                modality="splicing",
                metadata={
                    "method": method_name,
                    "randomization_group": "unsupported",
                    "exact_valid": False,
                    "randomization_note": note,
                    "n_clusters": int(p_eff),
                    "max_perms": int(max_perms),
                    "perm_seed": int(perm_seed),
                },
            )
            return _unsupported_return(ev_obj, note)

        # Within-donor / clustered designs (`not pure_two_arm`):
        # 1. Stratified within-donor binary design (e.g. unbalanced 1v2 per donor with donor fixed effects):
        #    sign-flipping donor sums violates symmetry whenever n0_b != n1_b; dispatch to exact
        #    within-stratum permutation whenever every active stratum nests cleanly inside a single donor.
        if d_kind == "stratified_two_arm":
            active_strata_l = list(design_info["active_strata"])
            strata_in_single_donor = all(
                int(np.unique(cl_cov[members]).size) == 1 for members in active_strata_l
            )
            if strata_in_single_donor:
                act_loc = np.asarray(design_info["active_idx"], dtype=np.int64)
                arm_act = np.asarray(design_info["arm_labels_act"], dtype=np.uint8)
                st_act = np.asarray(design_info["act_stratum_ids"], dtype=np.int64)
                act_cols = cov_cols[act_loc]
                cov_dids_c = (
                    tuple(str(donor_ids[int(cl_cov[int(i)])]) + f"_obs{int(i)}" for i in act_loc)
                    if donor_ids is not None and len(donor_ids) >= n_clusters
                    else tuple(f"cluster_{int(cl_cov[int(i)])}_obs{int(i)}" for i in act_loc)
                )
                src_act = sample_scores_unsigned[:, act_cols]
                ev_obj = DonorEvidence(
                    donor_ids=cov_dids_c,
                    orth_scores=np.ascontiguousarray(src_act.T, dtype=np.float64),
                    feature_ids=fids,
                    n_obs=np.ones(act_loc.size, dtype=np.int64),
                    arm_labels=None,
                    design_type="cr2",
                    modality="splicing",
                    metadata={
                        "method": method_name,
                        "randomization_group": "within_donor_stratified_two_arm",
                        "stratum_ids": st_act.tolist(),
                        "arm_labels": arm_act.astype(int).tolist(),
                        "n_strata": int(design_info["n_strata"]),
                        "n_perms_exact": int(design_info["n_perms_exact"]),
                        "n_clusters": int(p_eff),
                        "max_perms": int(max_perms),
                        "perm_seed": int(perm_seed),
                    },
                )
                if not exact_perm:
                    return ev_obj, None, None, None, None
                ex_res = _exact_perm_stratified_2arm(
                    src_act.T, arm_act, st_act,
                    max_perms=int(max_perms), seed=int(perm_seed),
                )
                ex_res = dict(ex_res)
                p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
                p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
                ex_res["p_exact"] = p_ex.copy()
                ex_res["p_mid"] = p_mid.copy()
                return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

        # 2. Unstratified two-arm with within-donor observations (e.g. X=[1, arm], clusters=donors):
        #    Check per-donor arm balance; balanced (n0_p == n1_p) allows exact donor sign-flips,
        #    unbalanced (every active donor has both arms with n0_p != n1_p) uses within-donor
        #    stratified permutation, and mixed/single-arm donors return unsupported.
        within_donor_sym_ok = False
        if d_kind == "unstratified_two_arm" and af_g is not None:
            act_d_both: list[int] = []
            d_bal_ok = True
            d_clean_ok = True
            for p in act_donors:
                af_p = af_g[cl_cov == p]
                n0_p = int(np.sum(af_p == 0))
                n1_p = int(np.sum(af_p == 1))
                n_inact_p = int(np.sum(af_p < 0))
                if n0_p == 0 and n1_p == 0:
                    continue  # purely inactive donor
                if n_inact_p > 0 or n0_p == 0 or n1_p == 0:
                    d_clean_ok = False
                    break
                act_d_both.append(p)
                if n0_p != n1_p:
                    d_bal_ok = False
            if d_clean_ok and len(act_d_both) >= 2:
                if d_bal_ok:
                    within_donor_sym_ok = True
                else:
                    # Unbalanced within-donor randomization -> exact within-donor stratified permutation
                    act_loc = np.flatnonzero(af_g >= 0)
                    arm_act = af_g[act_loc].astype(np.uint8)
                    cl_act = cl_cov[act_loc]
                    _, st_act = np.unique(cl_act, return_inverse=True)
                    st_act = st_act.astype(np.int64)
                    act_cols = cov_cols[act_loc]
                    n_perms_wd = 1
                    for p in act_d_both:
                        m_p = cl_act == p
                        n_perms_wd *= math.comb(int(np.sum(m_p)), int(np.sum(arm_act[m_p] == 1)))
                    cov_dids_c = (
                        tuple(str(donor_ids[int(cl_cov[int(i)])]) + f"_obs{int(i)}" for i in act_loc)
                        if donor_ids is not None and len(donor_ids) >= n_clusters
                        else tuple(f"cluster_{int(cl_cov[int(i)])}_obs{int(i)}" for i in act_loc)
                    )
                    src_act = sample_scores_unsigned[:, act_cols]
                    ev_obj = DonorEvidence(
                        donor_ids=cov_dids_c,
                        orth_scores=np.ascontiguousarray(src_act.T, dtype=np.float64),
                        feature_ids=fids,
                        n_obs=np.ones(act_loc.size, dtype=np.int64),
                        arm_labels=None,
                        design_type="cr2",
                        modality="splicing",
                        metadata={
                            "method": method_name,
                            "randomization_group": "within_donor_stratified_two_arm",
                            "stratum_ids": st_act.tolist(),
                            "arm_labels": arm_act.astype(int).tolist(),
                            "n_strata": int(len(act_d_both)),
                            "n_perms_exact": int(n_perms_wd),
                            "n_clusters": int(len(act_d_both)),
                            "max_perms": int(max_perms),
                            "perm_seed": int(perm_seed),
                        },
                    )
                    if not exact_perm:
                        return ev_obj, None, None, None, None
                    ex_res = _exact_perm_stratified_2arm(
                        src_act.T, arm_act, st_act,
                        max_perms=int(max_perms), seed=int(perm_seed),
                    )
                    ex_res = dict(ex_res)
                    p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
                    p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
                    ex_res["p_exact"] = p_ex.copy()
                    ex_res["p_mid"] = p_mid.copy()
                    return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)
        elif d_kind == "matched_pairs":
            active_strata_l = list(design_info["active_strata"])
            if all(int(np.unique(cl_cov[members]).size) == 1 for members in active_strata_l):
                within_donor_sym_ok = True
        elif d_kind == "signflip_1sample":
            within_donor_sym_ok = True

        if not within_donor_sym_ok:
            note = str(design_info.get(
                "note",
                "Exact randomization unavailable: clustered within-donor design lacks a symmetric "
                "or cleanly nested discrete randomization group.",
            ))
            src_cov = sample_scores_signed[:, cov_cols]
            orth_d = _sum_scores_by_cluster(src_cov, order_cl, cl_starts)
            ev_obj = DonorEvidence(
                donor_ids=dids,
                orth_scores=np.ascontiguousarray(orth_d, dtype=np.float64),
                feature_ids=fids,
                n_obs=n_obs_d,
                arm_labels=None,
                design_type="cr2",
                modality="splicing",
                metadata={
                    "method": method_name,
                    "randomization_group": "unsupported",
                    "exact_valid": False,
                    "randomization_note": note,
                    "n_clusters": int(p_eff),
                    "max_perms": int(max_perms),
                    "perm_seed": int(perm_seed),
                },
            )
            return _unsupported_return(ev_obj, note)

        # Valid symmetric within-donor / 1-sample clustered CR2 sign-flip test
        eff_mask_cl = ev_valid_mask
        if d_kind == "signflip_1sample" and exact_sym_1sample_mask is not None:
            eff_mask_cl = eff_mask_cl & np.asarray(exact_sym_1sample_mask, dtype=bool)
        src_cov = sample_scores_signed[:, cov_cols]
        orth_d = _sum_scores_by_cluster(src_cov, order_cl, cl_starts)
        if d_kind == "signflip_1sample" and exact_sym_1sample_mask is not None and (not np.any(eff_mask_cl)):
            note_asym_cl = (
                "Exact 1-sample clustered sign-flip randomization unavailable for asymmetric J >= 3 "
                "multinomial nulls (null usage p_0 = 1/J != 0.5)."
            )
            ev_obj = DonorEvidence(
                donor_ids=dids,
                orth_scores=np.ascontiguousarray(orth_d, dtype=np.float64),
                feature_ids=fids,
                n_obs=n_obs_d,
                arm_labels=None,
                design_type="cr2",
                modality="splicing",
                metadata={
                    "method": method_name,
                    "randomization_group": "unsupported",
                    "exact_valid": False,
                    "randomization_note": note_asym_cl,
                    "n_clusters": int(p_eff),
                    "max_perms": int(max_perms),
                    "perm_seed": int(perm_seed),
                },
            )
            return _unsupported_return(ev_obj, note_asym_cl)
        ev_obj = DonorEvidence(
            donor_ids=dids,
            orth_scores=np.ascontiguousarray(orth_d, dtype=np.float64),
            feature_ids=fids,
            n_obs=n_obs_d,
            arm_labels=None,
            design_type="cr2",
            modality="splicing",
            metadata={
                "method": method_name,
                "randomization_group": "donor_cr2",
                "n_clusters": int(p_eff),
                "max_perms": int(max_perms),
                "perm_seed": int(perm_seed),
            },
        )
        if not exact_perm:
            return ev_obj, None, None, None, None
        ex_res = dict(exact_signflip_cr2(
            ev_obj, max_flips=int(max_perms), seed=int(perm_seed),
            n_threads=int(n_threads), backend=ex_backend,
        ))
        if p_eff > 18:
            spa_r = spa_signflip_cr2(ev_obj, n_threads=int(n_threads), backend=ex_backend)
            ex_res["p_spa"] = np.where(eff_mask_cl, spa_r["p_spa"], np.nan)
        p_ex = np.where(eff_mask_cl, ex_res["p_exact"], np.nan)
        p_mid = np.where(eff_mask_cl, ex_res["p_mid"], np.nan)
        ex_res["p_exact"] = p_ex.copy()
        ex_res["p_mid"] = p_mid.copy()
        return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

    # --- Unclustered (sample-level) designs ---
    n_cov = int(cov_cols.size)
    cov_dids = (
        tuple(str(donor_ids[int(i)]) for i in cov_cols)
        if donor_ids is not None and len(donor_ids) == N
        else tuple(f"sample_{int(i)}" for i in cov_cols)
    )

    if d_kind == "unstratified_two_arm":
        act_loc = np.asarray(design_info["active_idx"], dtype=np.int64)
        arm_act = np.asarray(design_info["arm_labels_act"], dtype=np.uint8)
        act_cols = cov_cols[act_loc]
        dids_act = tuple(cov_dids[int(i)] for i in act_loc)
        src_act = sample_scores_unsigned[:, act_cols]
        ev_obj = DonorEvidence(
            donor_ids=dids_act,
            orth_scores=np.ascontiguousarray(src_act.T, dtype=np.float64),
            feature_ids=fids,
            n_obs=np.ones(act_loc.size, dtype=np.int64),
            arm_labels=arm_act,
            design_type="two_arm",
            modality="splicing",
            metadata={
                "method": method_name,
                "randomization_group": "two_arm",
                "n_samples": int(act_loc.size),
                "max_perms": int(max_perms),
                "perm_seed": int(perm_seed),
            },
        )
        if not exact_perm:
            return ev_obj, None, None, None, None
        ex_res = exact_perm_2arm_cr2(
            ev_obj, arm_act, max_perms=int(max_perms), seed=int(perm_seed),
            n_threads=int(n_threads), backend=ex_backend,
        )
        ex_res = dict(ex_res)
        p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
        p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
        ex_res["p_exact"] = p_ex.copy()
        ex_res["p_mid"] = p_mid.copy()
        return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

    if d_kind == "matched_pairs":
        pairs_list = list(design_info["pairs"])
        p_pairs = len(pairs_list)
        src_cov = sample_scores_unsigned[:, cov_cols]
        pair_scores = np.empty((p_pairs, E), dtype=np.float64)
        pair_dids = []
        for p_idx, (i0, i1) in enumerate(pairs_list):
            pair_scores[p_idx] = src_cov[:, i1] - src_cov[:, i0]
            pair_dids.append(f"pair_{p_idx}({cov_dids[i0]},{cov_dids[i1]})")
        ev_obj = DonorEvidence(
            donor_ids=tuple(pair_dids),
            orth_scores=np.ascontiguousarray(pair_scores, dtype=np.float64),
            feature_ids=fids,
            n_obs=np.full(p_pairs, 2, dtype=np.int64),
            arm_labels=None,
            design_type="paired",
            modality="splicing",
            metadata={
                "method": method_name,
                "randomization_group": "matched_pairs",
                "n_pairs": int(p_pairs),
                "n_samples": int(2 * p_pairs),
                "max_perms": int(max_perms),
                "perm_seed": int(perm_seed),
            },
        )
        if not exact_perm:
            return ev_obj, None, None, None, None
        ex_res = exact_signflip_cr2(
            ev_obj, max_flips=int(max_perms), seed=int(perm_seed),
            n_threads=int(n_threads), backend=ex_backend,
        )
        if p_pairs > 18:
            spa_r = spa_signflip_cr2(ev_obj, n_threads=int(n_threads), backend=ex_backend)
            ex_res["p_spa"] = spa_r["p_spa"]
        ex_res = dict(ex_res)
        p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
        p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
        ex_res["p_exact"] = p_ex.copy()
        ex_res["p_mid"] = p_mid.copy()
        return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

    if d_kind == "stratified_two_arm":
        act_loc = np.asarray(design_info["active_idx"], dtype=np.int64)
        arm_act = np.asarray(design_info["arm_labels_act"], dtype=np.uint8)
        st_act = np.asarray(design_info["act_stratum_ids"], dtype=np.int64)
        act_cols = cov_cols[act_loc]
        dids_act = tuple(cov_dids[int(i)] for i in act_loc)
        src_act = sample_scores_unsigned[:, act_cols]
        ev_obj = DonorEvidence(
            donor_ids=dids_act,
            orth_scores=np.ascontiguousarray(src_act.T, dtype=np.float64),
            feature_ids=fids,
            n_obs=np.ones(act_loc.size, dtype=np.int64),
            arm_labels=None,
            design_type="signflip",
            modality="splicing",
            metadata={
                "method": method_name,
                "randomization_group": "stratified_two_arm",
                "stratum_ids": st_act.tolist(),
                "arm_labels": arm_act.astype(int).tolist(),
                "n_strata": int(design_info["n_strata"]),
                "n_perms_exact": int(design_info["n_perms_exact"]),
                "n_samples": int(act_loc.size),
                "max_perms": int(max_perms),
                "perm_seed": int(perm_seed),
            },
        )
        if not exact_perm:
            return ev_obj, None, None, None, None
        ex_res = _exact_perm_stratified_2arm(
            src_act.T, arm_act, st_act,
            max_perms=int(max_perms), seed=int(perm_seed),
        )
        ex_res = dict(ex_res)
        p_ex = np.where(ev_valid_mask, ex_res["p_exact"], np.nan)
        p_mid = np.where(ev_valid_mask, ex_res["p_mid"], np.nan)
        ex_res["p_exact"] = p_ex.copy()
        ex_res["p_mid"] = p_mid.copy()
        return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

    if d_kind == "signflip_1sample":
        sym_mask = (
            np.asarray(exact_sym_1sample_mask, dtype=bool)
            if exact_sym_1sample_mask is not None
            else np.ones(E, dtype=bool)
        )
        src_cov = sample_scores_signed[:, cov_cols]
        ev_obj = DonorEvidence(
            donor_ids=cov_dids,
            orth_scores=np.ascontiguousarray(src_cov.T, dtype=np.float64),
            feature_ids=fids,
            n_obs=np.ones(n_cov, dtype=np.int64),
            arm_labels=None,
            design_type="signflip",
            modality="splicing",
            metadata={
                "method": method_name,
                "randomization_group": "signflip_1sample",
                "n_samples": int(n_cov),
                "max_perms": int(max_perms),
                "perm_seed": int(perm_seed),
            },
        )
        if not exact_perm:
            return ev_obj, None, None, None, None
        if not np.any(ev_valid_mask & sym_mask):
            note_asym = (
                "Exact 1-sample sign-flip randomization unavailable for asymmetric J >= 3 "
                "multinomial nulls (null usage p_0 = 1/J != 0.5)."
            )
            ev_obj.metadata["randomization_group"] = "unsupported"
            ev_obj.metadata["exact_valid"] = False
            ev_obj.metadata["randomization_note"] = note_asym
            return _unsupported_return(ev_obj, note_asym)
        ex_res = dict(exact_signflip_cr2(
            ev_obj, max_flips=int(max_perms), seed=int(perm_seed),
            n_threads=int(n_threads), backend=ex_backend,
        ))
        eff_mask_1s = ev_valid_mask & sym_mask
        if n_cov > 18:
            spa_r = spa_signflip_cr2(ev_obj, n_threads=int(n_threads), backend=ex_backend)
            ex_res["p_spa"] = np.where(eff_mask_1s, spa_r["p_spa"], np.nan)
        p_ex = np.where(eff_mask_1s, ex_res["p_exact"], np.nan)
        p_mid = np.where(eff_mask_1s, ex_res["p_mid"], np.nan)
        ex_res["p_exact"] = p_ex.copy()
        ex_res["p_mid"] = p_mid.copy()
        return ev_obj, ex_res, p_ex, p_mid, bh_adjust(p_ex)

    # Unsupported general nuisance/covariate design: never run invalid unrestricted permutation
    note = str(design_info.get(
        "note",
        "Exact randomization unavailable: legal randomization group is not established under nuisance design.",
    ))
    src_cov = sample_scores_signed[:, cov_cols]
    ev_obj = DonorEvidence(
        donor_ids=cov_dids,
        orth_scores=np.ascontiguousarray(src_cov.T, dtype=np.float64),
        feature_ids=fids,
        n_obs=np.ones(n_cov, dtype=np.int64),
        arm_labels=None,
        design_type="signflip",
        modality="splicing",
        metadata={
            "method": method_name,
            "randomization_group": "unsupported",
            "exact_valid": False,
            "randomization_note": note,
            "n_samples": int(n_cov),
            "max_perms": int(max_perms),
            "perm_seed": int(perm_seed),
        },
    )
    return _unsupported_return(ev_obj, note)


def generate_splicing_feature_receipt(
    result: dict[str, object],
    feature: int | str,
    *,
    max_flips: int | None = None,
    seed: int | None = None,
    alpha: float = 0.05,
    studentized: bool | str = "auto",
    backend: str = "auto",
):
    """Emit a verified Layer 2 ``FeatureMathReceipt`` for a junction from ``run_splicing_ql_*_de``.

    Requires ``result`` to have been produced with ``return_donor_evidence=True`` or
    ``exact_perm=True`` so ``result['donor_evidence']`` is populated. When ``max_flips``
    or ``seed`` are omitted, inherits the exact ``max_perms`` and ``perm_seed`` recorded
    in ``result['donor_evidence'].metadata`` so the receipt matches ``result['p_exact']``.
    """
    from ..receipts import generate_feature_receipt

    ev = result.get("donor_evidence")
    if ev is None:
        raise ValueError(
            "result['donor_evidence'] is None; pass return_donor_evidence=True or exact_perm=True "
            "to run_splicing_ql_cm_de / run_splicing_ql_bb_de / run_splicing_de."
        )
    meta = ev.metadata if isinstance(ev.metadata, dict) else {}
    rgrp = str(meta.get("randomization_group", ""))
    if rgrp in ("unsupported", "stratified_two_arm", "donor_stratified_two_arm", "within_donor_stratified_two_arm"):
        raise ValueError(
            f"Layer 2 FeatureMathReceipt replay does not support randomization_group={rgrp!r}: "
            f"{meta.get('randomization_note', 'multi-sample stratified or non-exchangeable nuisance design')}."
        )
    eff_max_flips = int(meta.get("max_perms", 131072)) if max_flips is None else int(max_flips)
    eff_seed = int(meta.get("perm_seed", 0)) if seed is None else int(seed)
    idx = ev.feature_index(feature)
    if result.get("p_exact") is not None:
        p_ex_i = float(np.asarray(result["p_exact"], dtype=np.float64)[idx])
        if not math.isfinite(p_ex_i):
            raise ValueError(
                f"Layer 2 FeatureMathReceipt replay unavailable for feature {feature!r}: "
                "result['p_exact'] is NaN (unsupported randomization group or non-converged null fit)."
            )
    testable = np.asarray(result["testable"], dtype=bool)
    n_tests = int(np.sum(testable))
    return generate_feature_receipt(
        ev,
        idx,
        effect=float(np.asarray(result["delta_logit"])[idx]),
        se=float(np.asarray(result["se_logit"])[idx]),
        stat=float(np.asarray(result["t_stat"])[idx]),
        df=float(np.asarray(result["df_eff"])[idx]),
        p_param=float(np.asarray(result["p_raw"])[idx]),
        q_val=float(np.asarray(result["q_bh"])[idx]),
        max_flips=eff_max_flips,
        seed=eff_seed,
        alpha=alpha,
        n_tests=n_tests,
        studentized=studentized,
        backend=backend,
    )


def _splicing_ql_cm_python(
    y_mat: np.ndarray,
    n_cl_mat: np.ndarray,
    cl_offsets: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray,
    sample_clusters: np.ndarray | None,
    p_sample_clusters: int,
    max_iter: int,
    tol: float,
    compute_hc2: bool,
    want_phi_moments: bool,
    want_pi_full: bool,
    want_gamma_full: bool,
    *,
    arm_flag: np.ndarray | None = None,
    sample_var_scale: np.ndarray | None = None,
    use_cluster_pooled_hc2: bool = False,
    want_s2_act: bool = False,
    want_bartlett: bool = False,
    want_sample_scores: bool = False,
) -> dict[str, np.ndarray | None]:
    """Exact pure-NumPy mirror of C++ `quickmaffs_splicing_ql_cm_f64` / `_v3_f64` (< 1e-10 parity)."""
    e_rows, m = y_mat.shape
    n_cl = n_cl_mat.shape[0]
    f = q_full.shape[1]
    phi_2d = phi_arr.ndim == 2
    has_cl = sample_clusters is not None

    out_cl_dev_null = np.full(n_cl, np.nan, dtype=np.float64)
    out_cl_dev_full = np.full(n_cl, np.nan, dtype=np.float64)
    out_cl_df_resid = np.zeros(n_cl, dtype=np.float64)
    out_cl_v0_mean = np.full(n_cl, np.nan, dtype=np.float64)
    out_cl_phi_num = np.zeros((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_phi_den = np.zeros((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_has_bd = np.zeros(n_cl, dtype=bool)
    out_cl_conv = np.zeros(n_cl, dtype=bool)

    out_j_dd_add = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_delta_canon = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_w_null = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_bin_floor = np.ones(e_rows, dtype=np.float64)
    out_j_r_hc2 = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_df_hc2 = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_v_model = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_cl_scores = np.zeros((e_rows, p_sample_clusters), dtype=np.float64) if (compute_hc2 and has_cl) else None
    out_j_cl_rep = np.zeros(e_rows, dtype=bool)
    out_j_csep_s2 = np.full(e_rows, np.nan, dtype=np.float64)
    out_j_csep_df = np.zeros(e_rows, dtype=np.float64)
    out_j_is_csep = np.zeros(e_rows, dtype=bool)
    out_j_has_bd = np.zeros(e_rows, dtype=bool)
    out_j_pi_full = np.full((e_rows, m), np.nan, dtype=np.float64) if want_pi_full else None
    out_j_gamma_full = np.full((e_rows, f), np.nan, dtype=np.float64) if want_gamma_full else None
    out_j_s2_act = np.full(e_rows, np.nan, dtype=np.float64) if want_s2_act else None
    out_j_df_act = np.zeros(e_rows, dtype=np.float64) if want_s2_act else None
    out_j_e0_null = np.zeros(e_rows, dtype=np.float64) if arm_flag is not None else None
    out_j_e1_null = np.zeros(e_rows, dtype=np.float64) if arm_flag is not None else None
    out_j_e_eff_bart = np.full(e_rows, np.nan, dtype=np.float64) if want_bartlett else None
    out_j_sample_scores = np.zeros((e_rows, m), dtype=np.float64) if want_sample_scores else None

    for c in range(n_cl):
        r0 = int(cl_offsets[c])
        r1 = int(cl_offsets[c + 1])
        J = r1 - r0
        Jm1 = J - 1
        y_cl = y_mat[r0:r1]
        n_cl_row = n_cl_mat[c]
        phi_row = phi_arr[c] if phi_2d else np.full(m, float(phi_arr[c]), dtype=np.float64)
        if not (
            np.all(np.isfinite(y_cl))
            and np.all(y_cl >= 0.0)
            and np.all(np.isfinite(n_cl_row))
            and np.all(n_cl_row > 0.0)
            and np.all(np.isfinite(phi_row))
            and np.all(phi_row >= 0.0)
        ):
            continue

        n_cl_safe = np.where(n_cl_row > 1.0, n_cl_row, 1.0)
        phi_eff = np.where((n_cl_row > 1.0) & (phi_row > 0.0), phi_row * ((n_cl_row - 1.0) / n_cl_safe), 0.0)
        ref = int(np.argmax(np.sum(y_cl, axis=1)))
        non_ref = [j for j in range(J) if j != ref]

        # 1. Null fit
        g_null, eta_null, pi_null, mu_null, djm_null, dev_null, conv_null = _cm_fit_cluster_on_basis_py(
            y_cl, n_cl_row, phi_eff, q_null, ref, non_ref, None, max_iter, tol
        )
        denom0 = 1.0 + phi_eff[None, :] * mu_null
        v0_mat = mu_null / denom0
        r0_mat = (y_cl - mu_null) / denom0
        sum_v0 = np.sum(v0_mat, axis=0)
        sum_r0 = np.sum(r0_mat, axis=0)
        w_raw = np.sum(y_cl, axis=1)
        sum_w = float(np.sum(w_raw))
        w_null_j = (w_raw / sum_w) if sum_w > 0.0 else np.full(J, 1.0 / float(J), dtype=np.float64)
        out_cl_v0_mean[c] = float(
            np.mean(n_cl_row * np.maximum(1.0 - np.sum(pi_null * pi_null, axis=0), 0.0) / float(Jm1))
        )
        out_j_w_null[r0:r1] = w_null_j

        # 2. Full fit (warm-started from null)
        g_warm = np.zeros((Jm1, f), dtype=np.float64)
        if f > 1:
            g_warm[:, : f - 1] = g_null
        g_full, eta_full, pi_full, mu_full, djm_full, dev_full, conv_full = _cm_fit_cluster_on_basis_py(
            y_cl, n_cl_row, phi_eff, q_full, ref, non_ref, g_warm, max_iter, tol
        )
        if math.isfinite(dev_full) and math.isfinite(dev_null) and dev_full > dev_null:
            dev_full = dev_null
        out_cl_dev_null[c] = dev_null
        out_cl_dev_full[c] = dev_full
        out_cl_conv[c] = conv_null and conv_full
        if out_j_pi_full is not None:
            out_j_pi_full[r0:r1] = pi_full

        # 3. Boundary detection & exact active rank/df
        max_ef = np.max(eta_full, axis=0, keepdims=True)
        max_en = np.max(eta_null, axis=0, keepdims=True)
        bz_f = (y_cl <= 0.0) & ((mu_full < 1e-5) | ((eta_full - max_ef) <= -16.0))
        bz_n = (f > 1) & (y_cl <= 0.0) & ((mu_null < 1e-5) | ((eta_null - max_en) <= -16.0))
        any_cl_bd = bool(np.any(bz_f))
        out_cl_has_bd[c] = any_cl_bd

        denom1 = 1.0 + phi_eff[None, :] * mu_full
        v1_mat = np.where(bz_f, 0.0, mu_full / denom1)
        r1_mat = np.where(bz_f, 0.0, (y_cl - mu_full) / denom1)
        sum_v1 = np.sum(v1_mat, axis=0)
        sum_r1 = np.sum(r1_mat, axis=0)

        pi_act = np.where(bz_f, 0.0, pi_full)
        pi_nr = pi_act[non_ref]
        v_nr = v1_mat[non_ref]
        W_mat = (
            np.einsum("am,bm->abm", -pi_nr, v_nr)
            + np.einsum("am,bm->abm", -v_nr, pi_nr)
            + np.einsum("m,am,bm->abm", sum_v1, pi_nr, pi_nr)
        )
        for a in range(Jm1):
            W_mat[a, a] += v_nr[a]
        dim = Jm1 * f
        H_act = np.einsum("abm,mp,mq->apbq", W_mat, q_full, q_full).reshape(dim, dim)
        H_act = 0.5 * (H_act + H_act.T)
        ev_h, V_h = np.linalg.eigh(H_act)
        emax_h = float(np.max(ev_h)) if ev_h.size else 0.0
        cut_h = 1e-10 * emax_h
        keep_h = (ev_h > cut_h) if emax_h > 0.0 else np.zeros_like(ev_h, dtype=bool)
        p_eff = int(np.sum(keep_h))
        a_df_vec = np.maximum(np.sum(~bz_f, axis=0) - 1, 1).astype(np.float64)
        cl_d_bar = np.sum(djm_full, axis=0) / a_df_vec
        tot_obs_df = int(np.sum(np.maximum(np.sum(~bz_f, axis=0) - 1, 0)))
        cl_df_res_val = float(max(tot_obs_df - p_eff, 0))
        out_cl_df_resid[c] = cl_df_res_val

        # Pass-1 exact leverage-corrected cluster dispersion moments
        if out_cl_phi_num is not None and out_cl_phi_den is not None and emax_h > 0.0:
            H_inv = (V_h[:, keep_h] * (1.0 / ev_h[keep_h])[None, :]) @ V_h[:, keep_h].T
            H_inv_4 = H_inv.reshape(Jm1, f, Jm1, f)
            for i in range(m):
                if not (n_cl_row[i] > 1.0):
                    continue
                if np.any(bz_f[:, i]) or np.any(mu_full[:, i] <= 1e-6):
                    continue
                qi = q_full[i]
                qhq = np.einsum("p,apbq,q->ab", qi, H_inv_4, qi)
                tr_hw = float(np.sum(W_mat[:, :, i] * qhq))
                h_ci = min(max(tr_hw / float(Jm1), 0.0), 0.999)
                if h_ci >= 0.99:
                    continue
                omh = 1.0 - h_ci
                chi2_i = float(np.sum(((y_cl[:, i] - mu_full[:, i]) ** 2) / mu_full[:, i]))
                sum_pi2 = float(np.sum(pi_full[:, i] ** 2))
                out_cl_phi_num[c, i] = chi2_i - omh * float(Jm1)
                out_cl_phi_den[c, i] = omh * (n_cl_row[i] - 1.0) * max(1.0 - sum_pi2, 0.0)

        # 4. Per-junction additive deviance drop & centered coefficients
        dd_j = np.maximum(np.sum(djm_null, axis=1) - np.sum(djm_full, axis=1), 0.0)
        out_j_dd_add[r0:r1] = dd_j
        out_j_has_bd[r0:r1] = np.any(bz_f, axis=1)

        if not any_cl_bd:
            g_all = np.zeros((J, f), dtype=np.float64)
            g_all[non_ref] = g_full
        else:
            lp_rep = np.log((mu_full + 0.5) / (n_cl_row[None, :] + 0.5 * float(J)))
            g_all = lp_rep @ q_full
        w_mean = w_null_j @ g_all
        g_centered = g_all - w_mean[None, :]
        out_j_delta_canon[r0:r1] = g_centered[:, f - 1]
        if out_j_gamma_full is not None:
            out_j_gamma_full[r0:r1] = g_centered

        # 5. Per-junction shot-noise floor, contrast separation, Pillar A, Pillar B expectations, and HC2 / CR2
        u_dir_vec = q_full[:, f - 1]
        for j in range(J):
            gj = r0 + j
            pij0 = pi_null[j]
            v0j = v0_mat[j]
            om_p0 = np.maximum(1.0 - pij0, 0.0)
            w0_j = v0j * (om_p0 * om_p0) + (pij0 * pij0) * np.maximum(sum_v0 - v0j, 0.0)
            base_v = n_cl_row * pij0 * om_p0
            fac0_j = np.where(
                base_v > 1e-300,
                np.clip(w0_j / np.maximum(base_v, 1e-300), 1e-12, 1.0),
                1.0 / (1.0 + phi_eff * mu_null[j]),
            )
            idx_null_j = np.flatnonzero(~bz_n[j])
            default_bf = float(np.clip(np.mean(fac0_j[idx_null_j]), 1e-12, 1.0)) if idx_null_j.size > 0 else 1.0
            out_j_bin_floor[gj] = default_bf

            if arm_flag is not None and out_j_e0_null is not None and out_j_e1_null is not None:
                out_j_e0_null[gj] = float(np.sum(mu_null[j, arm_flag == 0]))
                out_j_e1_null[gj] = float(np.sum(mu_null[j, arm_flag == 1]))
            if out_j_e_eff_bart is not None:
                if idx_null_j.size > 0:
                    wu2 = w0_j[idx_null_j] * (u_dir_vec[idx_null_j] ** 2)
                    s_wu2 = float(np.sum(wu2))
                    if s_wu2 > 1e-30:
                        p_share = wu2 / s_wu2
                        mu_min = np.minimum(mu_null[j, idx_null_j], np.maximum(n_cl_row[idx_null_j] - mu_null[j, idx_null_j], 0.0))
                        inv_e = float(np.sum((p_share * p_share) / np.maximum(mu_min, 1e-8)))
                        out_j_e_eff_bart[gj] = (1.0 / inv_e) if (inv_e > 0.0 and math.isfinite(inv_e)) else 0.0
                    else:
                        out_j_e_eff_bart[gj] = 0.0
                else:
                    out_j_e_eff_bart[gj] = 0.0
            if out_j_sample_scores is not None:
                u0_j = r0_mat[j] - pij0 * sum_r0
                ok_s = (~bz_n[j]) & (w0_j > 1e-30)
                out_j_sample_scores[gj] = np.where(ok_s, u0_j / np.sqrt(np.maximum(w0_j, 1e-30)), 0.0)

            upper_bd = (y_cl[j] >= n_cl_row) & (mu_full[j] > n_cl_row - 1e-5)
            idx_full_j = np.flatnonzero((~bz_f[j]) & (~upper_bd))
            u_j, c_sub_j, c_ident_j = _bb_ql_extract_sub_basis_py(q_full, idx_full_j, True)
            rk_j = u_j.shape[1]
            is_csep_j = (not c_ident_j) or (idx_full_j.size == 0)
            out_j_is_csep[gj] = is_csep_j

            if (not compute_hc2) and (not want_s2_act):
                continue

            pij1 = pi_full[j, idx_full_j]
            om_p1 = np.maximum(1.0 - pij1, 0.0)
            v1j = v1_mat[j, idx_full_j]
            u_full_j = r1_mat[j, idx_full_j] - pij1 * sum_r1[idx_full_j]
            w_full_j = v1j * (om_p1 * om_p1) + (pij1 * pij1) * np.maximum(sum_v1[idx_full_j] - v1j, 0.0)
            d_pair_j = np.array(
                [
                    float(djm_full[j, ii])
                    + _cm_nb_dev_elem_py(
                        max(float(n_cl_row[ii] - y_cl[j, ii]), 0.0),
                        max(float(n_cl_row[ii] - mu_full[j, ii]), 0.0),
                        float(phi_eff[ii]),
                    )
                    for ii in idx_full_j
                ],
                dtype=np.float64,
            )

            if want_s2_act and rk_j > 0 and idx_full_j.size > rk_j:
                df_act = float(idx_full_j.size - rk_j)
                if out_j_df_act is not None:
                    out_j_df_act[gj] = df_act
                if out_j_s2_act is not None:
                    out_j_s2_act[gj] = max(float(np.sum(d_pair_j)) / df_act, 0.0)

            if not compute_hc2:
                continue

            if not has_cl:
                if (not is_csep_j) and rk_j > 0 and idx_full_j.size > rk_j:
                    if use_cluster_pooled_hc2 and J > 2:
                        vs_j = sample_var_scale[idx_full_j] if sample_var_scale is not None else None
                        r_h, df_h, v_m, bf_v = _bb_ql_hc2_null_cluster_pooled_py(
                            u_j, c_sub_j, w0_j[idx_full_j], fac0_j[idx_full_j],
                            cl_d_bar[idx_full_j], a_df_vec[idx_full_j], cl_df_res_val, default_bf,
                            var_scale_sub=vs_j,
                        )
                    else:
                        r_h, df_h, v_m, bf_v = _bb_ql_hc2_null_py(
                            u_j, c_sub_j, w0_j[idx_full_j], fac0_j[idx_full_j], d_pair_j, default_bf
                        )
                    out_j_r_hc2[gj] = r_h
                    out_j_df_hc2[gj] = df_h
                    out_j_v_model[gj] = v_m
                    out_j_bin_floor[gj] = bf_v
            else:
                if (not is_csep_j) and rk_j > 0 and idx_full_j.size > rk_j:
                    r_c, df_c, v_m, bf_v, cl_sc, rep = _bb_ql_cr2_null_py(
                        u_j, c_sub_j, w0_j[idx_full_j], fac0_j[idx_full_j],
                        u_full_j, w_full_j, idx_full_j, sample_clusters, p_sample_clusters, default_bf,
                    )
                    out_j_cl_rep[gj] = rep
                    if rep:
                        out_j_r_hc2[gj] = r_c
                        out_j_df_hc2[gj] = df_c
                        out_j_v_model[gj] = v_m
                        out_j_bin_floor[gj] = bf_v
                        out_j_cl_scores[gj] = cl_sc
                else:
                    rep = False
                    if idx_null_j.size > 0:
                        u_nf, c_nf, c_nf_ident = _bb_ql_extract_sub_basis_py(q_full, idx_null_j, True)
                        if c_nf_ident and u_nf.shape[1] > 0 and idx_null_j.size > u_nf.shape[1]:
                            _, _, _, bf_v, _, rep = _bb_ql_cr2_null_py(
                                u_nf, c_nf, w0_j[idx_null_j], fac0_j[idx_null_j],
                                None, None, idx_null_j, sample_clusters, p_sample_clusters, default_bf,
                            )
                            if rep:
                                out_j_bin_floor[gj] = bf_v
                    out_j_cl_rep[gj] = rep
                    if rep and idx_full_j.size > 0 and rk_j > 0:
                        w_mf = float(np.max(w_full_j))
                        if w_mf > 0.0:
                            wnf = w_full_j / w_mf
                            Hf = (u_j.T * wnf[None, :]) @ u_j
                            Hf = 0.5 * (Hf + Hf.T)
                            evf, Vf = np.linalg.eigh(Hf)
                            emax_f = float(np.max(evf)) if evf.size else 0.0
                            if emax_f > 0.0:
                                cut_f = 1e-12 * emax_f
                                keep_e = evf > cut_f
                                H_inv_f = (Vf[:, keep_e] * (1.0 / evf[keep_e])[None, :]) @ Vf[:, keep_e].T
                                cl_f = sample_clusters[idx_full_j]
                                num_cl = 0.0
                                df_cl = 0.0
                                for p in range(p_sample_clusters):
                                    rp = np.flatnonzero(cl_f == p)
                                    if rp.size == 0:
                                        continue
                                    up = u_j[rp]
                                    gp = up.T @ u_full_j[rp]
                                    mp = (up.T * (w_full_j[rp] / w_mf)[None, :]) @ up
                                    mp = 0.5 * (mp + mp.T)
                                    lam_p, qp = np.linalg.eigh(mp)
                                    emax_p = float(np.max(lam_p)) if lam_p.size else 0.0
                                    if not (emax_p > cut_f):
                                        continue
                                    kp = lam_p > (1e-12 * emax_p)
                                    r_p = int(np.sum(kp))
                                    dg = qp[:, kp].T @ gp
                                    q_p_val = float(np.sum((dg * dg) / (lam_p[kp] * w_mf)))
                                    tr_hm = max(0.0, min(float(r_p), float(np.sum(H_inv_f * mp))))
                                    df_cl += max(float(r_p) - tr_hm, 0.0)
                                    num_cl += q_p_val
                                if df_cl > 1e-6 and math.isfinite(num_cl):
                                    out_j_csep_df[gj] = df_cl
                                    out_j_csep_s2[gj] = num_cl / df_cl

    out_dict: dict[str, np.ndarray | None] = {
        "cl_dev_null": out_cl_dev_null,
        "cl_dev_full": out_cl_dev_full,
        "cl_df_resid": out_cl_df_resid,
        "cl_v0_mean": out_cl_v0_mean,
        "cl_phi_num": out_cl_phi_num,
        "cl_phi_den": out_cl_phi_den,
        "cl_has_bd": out_cl_has_bd,
        "cl_conv": out_cl_conv,
        "j_dd_add": out_j_dd_add,
        "j_delta_canon": out_j_delta_canon,
        "j_w_null": out_j_w_null,
        "j_bin_floor": out_j_bin_floor,
        "j_r_hc2": out_j_r_hc2,
        "j_df_hc2": out_j_df_hc2,
        "j_v_model": out_j_v_model,
        "j_cl_scores": out_j_cl_scores,
        "j_cl_rep": out_j_cl_rep,
        "j_csep_s2_cl": out_j_csep_s2,
        "j_csep_df_cl": out_j_csep_df,
        "j_is_csep": out_j_is_csep,
        "j_has_bd": out_j_has_bd,
        "j_pi_full": out_j_pi_full,
        "j_gamma_full": out_j_gamma_full,
    }
    if want_s2_act or want_bartlett or arm_flag is not None or want_sample_scores or use_cluster_pooled_hc2:
        out_dict["j_s2_act"] = out_j_s2_act if out_j_s2_act is not None else np.full(e_rows, np.nan, dtype=np.float64)
        out_dict["j_df_act"] = out_j_df_act if out_j_df_act is not None else np.zeros(e_rows, dtype=np.float64)
        out_dict["j_e0_null"] = out_j_e0_null
        out_dict["j_e1_null"] = out_j_e1_null
        out_dict["j_e_eff_bart"] = out_j_e_eff_bart if out_j_e_eff_bart is not None else np.full(e_rows, np.nan, dtype=np.float64)
        out_dict["j_sample_scores"] = out_j_sample_scores
    return out_dict


def _splicing_ql_cm_dispatch(
    y_mat: np.ndarray,
    n_cl_mat: np.ndarray,
    cl_offsets: np.ndarray,
    q_full: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray,
    sample_clusters: np.ndarray | None,
    p_sample_clusters: int,
    max_iter: int,
    tol: float,
    compute_hc2: bool,
    want_phi_moments: bool,
    want_pi_full: bool,
    want_gamma_full: bool,
    backend: str,
    n_threads: int,
    *,
    arm_flag: np.ndarray | None = None,
    sample_var_scale: np.ndarray | None = None,
    use_cluster_pooled_hc2: bool = False,
    want_s2_act: bool = False,
    want_bartlett: bool = False,
    want_sample_scores: bool = False,
) -> dict[str, np.ndarray | None]:
    """Dispatch QL-CM cluster-joint solver to native OpenMP C++ or exact Python mirror."""
    use_v3 = bool(
        use_cluster_pooled_hc2 or want_s2_act or want_bartlett
        or (arm_flag is not None) or (sample_var_scale is not None) or want_sample_scores
    )
    n_cl_blk_d = max(int(cl_offsets.size) - 1, 0)
    eff_threads = 1 if n_cl_blk_d < 32 else int(n_threads)
    if backend not in ("python", "numpy"):
        from .. import splicing_backend as _sb

        lib = _sb._load_lib("native" if backend == "auto" else backend)
        if use_v3 and lib is not None and hasattr(lib, "quickmaffs_splicing_ql_cm_v3_f64"):
            return _sb.splicing_ql_cm_v3_native(
                y_mat=y_mat,
                n_cl_mat=n_cl_mat,
                cl_offsets=cl_offsets,
                q_full=q_full,
                q_null=q_null,
                phi_arr=phi_arr,
                sample_clusters=sample_clusters,
                p_sample_clusters=p_sample_clusters,
                arm_flag=arm_flag,
                sample_var_scale=sample_var_scale,
                max_iter=max_iter,
                tol=tol,
                compute_hc2=compute_hc2,
                use_cluster_pooled_hc2=use_cluster_pooled_hc2,
                want_phi_moments=want_phi_moments,
                want_pi_full=want_pi_full,
                want_gamma_full=want_gamma_full,
                want_s2_act=want_s2_act,
                want_bartlett=want_bartlett,
                want_sample_scores=want_sample_scores,
                n_threads=eff_threads,
                backend="native" if backend == "auto" else backend,
            )
        if (not use_v3) and lib is not None and hasattr(lib, "quickmaffs_splicing_ql_cm_f64"):
            return _sb.splicing_ql_cm_native(
                y_mat=y_mat,
                n_cl_mat=n_cl_mat,
                cl_offsets=cl_offsets,
                q_full=q_full,
                q_null=q_null,
                phi_arr=phi_arr,
                sample_clusters=sample_clusters,
                p_sample_clusters=p_sample_clusters,
                max_iter=max_iter,
                tol=tol,
                compute_hc2=compute_hc2,
                want_phi_moments=want_phi_moments,
                want_pi_full=want_pi_full,
                want_gamma_full=want_gamma_full,
                n_threads=eff_threads,
                backend="native" if backend == "auto" else backend,
            )
        if backend == "native":
            raise RuntimeError(
                "libquickmaffs_splicing.so does not export quickmaffs_splicing_ql_cm_v3_f64; "
                "recompile native/quickmaffs_splicing.cpp."
            )
    return _splicing_ql_cm_python(
        y_mat=np.ascontiguousarray(y_mat, dtype=np.float64),
        n_cl_mat=np.ascontiguousarray(n_cl_mat, dtype=np.float64),
        cl_offsets=np.ascontiguousarray(cl_offsets, dtype=np.int64),
        q_full=np.ascontiguousarray(q_full, dtype=np.float64),
        q_null=np.ascontiguousarray(q_null, dtype=np.float64),
        phi_arr=np.ascontiguousarray(phi_arr, dtype=np.float64),
        sample_clusters=np.ascontiguousarray(sample_clusters, dtype=np.int32)
        if sample_clusters is not None
        else None,
        p_sample_clusters=p_sample_clusters,
        max_iter=max_iter,
        tol=tol,
        compute_hc2=compute_hc2,
        want_phi_moments=want_phi_moments,
        want_pi_full=want_pi_full,
        want_gamma_full=want_gamma_full,
        arm_flag=np.ascontiguousarray(arm_flag, dtype=np.int8) if arm_flag is not None else None,
        sample_var_scale=np.ascontiguousarray(sample_var_scale, dtype=np.float64)
        if sample_var_scale is not None
        else None,
        use_cluster_pooled_hc2=use_cluster_pooled_hc2,
        want_s2_act=want_s2_act,
        want_bartlett=want_bartlett,
        want_sample_scores=want_sample_scores,
    )


def _splicing_ql_cm_null_moments_python(
    y_mat: np.ndarray,
    n_cl_mat: np.ndarray,
    cl_offsets: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray | None,
    max_iter: int,
    tol: float,
    want_phi_moments: bool,
    want_pi_null: bool,
    want_sample_scores: bool,
    want_cl_bin_floor: bool = False,
) -> dict[str, np.ndarray | None]:
    """Exact pure-NumPy mirror of C++ `quickmaffs_splicing_ql_cm_null_moments_f64` (< 1e-12 parity)."""
    e_rows, m = y_mat.shape
    n_cl = n_cl_mat.shape[0]
    f0 = q_null.shape[1]
    phi_2d = (phi_arr is not None) and (phi_arr.ndim == 2)

    out_cl_v0_mean = np.full(n_cl, np.nan, dtype=np.float64)
    out_cl_phi_num = np.zeros((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_phi_den = np.zeros((n_cl, m), dtype=np.float64) if want_phi_moments else None
    out_cl_has_bd = np.zeros(n_cl, dtype=bool)
    out_cl_conv = np.zeros(n_cl, dtype=bool)
    out_cl_bin_floor = np.ones(n_cl, dtype=np.float64) if want_cl_bin_floor else None
    out_j_pi_null = np.full((e_rows, m), np.nan, dtype=np.float64) if want_pi_null else None
    out_j_sample_scores = np.zeros((e_rows, m), dtype=np.float64) if want_sample_scores else None

    for c in range(n_cl):
        r0 = int(cl_offsets[c])
        r1 = int(cl_offsets[c + 1])
        J = r1 - r0
        Jm1 = J - 1
        y_cl = y_mat[r0:r1]
        n_cl_row = n_cl_mat[c]
        if phi_arr is None:
            phi_row = np.zeros(m, dtype=np.float64)
        elif phi_2d:
            phi_row = phi_arr[c]
        else:
            phi_row = np.full(m, float(phi_arr[c]), dtype=np.float64)
        if not (
            np.all(np.isfinite(y_cl))
            and np.all(y_cl >= 0.0)
            and np.all(np.isfinite(n_cl_row))
            and np.all(n_cl_row > 0.0)
            and np.all(np.isfinite(phi_row))
            and np.all(phi_row >= 0.0)
        ):
            continue

        n_cl_safe = np.where(n_cl_row > 1.0, n_cl_row, 1.0)
        phi_eff = np.where((n_cl_row > 1.0) & (phi_row > 0.0), phi_row * ((n_cl_row - 1.0) / n_cl_safe), 0.0)
        ref = int(np.argmax(np.sum(y_cl, axis=1)))
        non_ref = [j for j in range(J) if j != ref]

        _, eta_null, pi_null, mu_null, _, _, conv_null = _cm_fit_cluster_on_basis_py(
            y_cl, n_cl_row, phi_eff, q_null, ref, non_ref, None, max_iter, tol
        )
        out_cl_conv[c] = bool(conv_null)
        if out_j_pi_null is not None:
            out_j_pi_null[r0:r1] = pi_null
        out_cl_v0_mean[c] = float(
            np.mean(n_cl_row * np.maximum(1.0 - np.sum(pi_null * pi_null, axis=0), 0.0) / float(Jm1))
        )

        max_en = np.max(eta_null, axis=0, keepdims=True)
        bz_n = (f0 > 0) & (y_cl <= 0.0) & ((mu_null < 1e-5) | ((eta_null - max_en) <= -16.0))
        out_cl_has_bd[c] = bool(np.any(bz_n))

        denom0 = 1.0 + phi_eff[None, :] * mu_null
        v0_mat = mu_null / denom0
        r0_mat = (y_cl - mu_null) / denom0
        sum_v0 = np.sum(v0_mat, axis=0)
        sum_r0 = np.sum(r0_mat, axis=0)

        if out_cl_bin_floor is not None:
            # Exact sample-averaged multinomial-to-NB Pearson expectation per category df
            act_m = ~bz_n
            act_cnt = np.sum(act_m, axis=0)
            term_ji = np.where(act_m, np.maximum(1.0 - pi_null, 0.0) / denom0, 0.0)
            ok_bf = act_cnt >= 2
            if np.any(ok_bf):
                per_i = np.sum(term_ji[:, ok_bf], axis=0) / (act_cnt[ok_bf] - 1).astype(np.float64)
                out_cl_bin_floor[c] = float(np.clip(np.mean(per_i), 1e-12, 1.0))
            else:
                out_cl_bin_floor[c] = 1.0

        if out_j_sample_scores is not None:
            for j in range(J):
                pij0 = pi_null[j]
                v0j = v0_mat[j]
                om_p0 = np.maximum(1.0 - pij0, 0.0)
                w0_j = v0j * (om_p0 * om_p0) + (pij0 * pij0) * np.maximum(sum_v0 - v0j, 0.0)
                u0_j = r0_mat[j] - pij0 * sum_r0
                ok_s = (~bz_n[j]) & (w0_j > 1e-30)
                out_j_sample_scores[r0 + j] = np.where(ok_s, u0_j / np.sqrt(np.maximum(w0_j, 1e-30)), 0.0)

        if out_cl_phi_num is not None and out_cl_phi_den is not None:
            if f0 == 0:
                for i in range(m):
                    if not (n_cl_row[i] > 1.0):
                        continue
                    if np.any(mu_null[:, i] <= 1e-6):
                        continue
                    chi2_i = float(np.sum(((y_cl[:, i] - mu_null[:, i]) ** 2) / mu_null[:, i]))
                    sum_pi2 = float(np.sum(pi_null[:, i] ** 2))
                    out_cl_phi_num[c, i] = chi2_i - float(Jm1)
                    out_cl_phi_den[c, i] = (n_cl_row[i] - 1.0) * max(1.0 - sum_pi2, 0.0)
            else:
                v0_act = np.where(bz_n, 0.0, v0_mat)
                sum_v0_act = np.sum(v0_act, axis=0)
                pi_act = np.where(bz_n, 0.0, pi_null)
                pi_nr = pi_act[non_ref]
                v_nr = v0_act[non_ref]
                W_mat = (
                    np.einsum("am,bm->abm", -pi_nr, v_nr)
                    + np.einsum("am,bm->abm", -v_nr, pi_nr)
                    + np.einsum("m,am,bm->abm", sum_v0_act, pi_nr, pi_nr)
                )
                for a in range(Jm1):
                    W_mat[a, a] += v_nr[a]
                dim0 = Jm1 * f0
                H_act = np.einsum("abm,mp,mq->apbq", W_mat, q_null, q_null).reshape(dim0, dim0)
                H_act = 0.5 * (H_act + H_act.T)
                # Mirror C++ Cholesky fast path (chol_pivot_cut = 1e-6 * max_diag_h) with eigh fallback
                # to guarantee exact 0-ULP boundary agreement at h_ci == 0.99.
                max_diag_h = float(np.max(np.diag(H_act))) if dim0 > 0 else 0.0
                H_inv = None
                if max_diag_h > 0.0 and math.isfinite(max_diag_h):
                    chol_pivot_cut = 1e-6 * max_diag_h
                    L_mat = np.zeros((dim0, dim0), dtype=np.float64)
                    chol_ok = True
                    for r_i in range(dim0):
                        for c_i in range(r_i + 1):
                            s_v = float(H_act[r_i, c_i])
                            for k_i in range(c_i):
                                s_v -= L_mat[r_i, k_i] * L_mat[c_i, k_i]
                            if r_i == c_i:
                                if not math.isfinite(s_v) or not (s_v > chol_pivot_cut):
                                    chol_ok = False
                                    break
                                L_mat[r_i, c_i] = math.sqrt(s_v)
                            else:
                                L_mat[r_i, c_i] = s_v / L_mat[c_i, c_i]
                        if not chol_ok:
                            break
                    if chol_ok:
                        Linv = np.zeros((dim0, dim0), dtype=np.float64)
                        for r_i in range(dim0):
                            Linv[r_i, r_i] = 1.0 / L_mat[r_i, r_i]
                            for c_i in range(r_i):
                                s_v = 0.0
                                for k_i in range(c_i, r_i):
                                    s_v -= L_mat[r_i, k_i] * Linv[k_i, c_i]
                                Linv[r_i, c_i] = s_v / L_mat[r_i, r_i]
                        H_inv = Linv.T @ Linv
                    else:
                        ev_h, V_h = np.linalg.eigh(H_act)
                        emax_h = float(np.max(ev_h)) if ev_h.size else 0.0
                        if emax_h > 0.0:
                            keep_h = ev_h > (1e-10 * emax_h)
                            H_inv = (V_h[:, keep_h] * (1.0 / ev_h[keep_h])[None, :]) @ V_h[:, keep_h].T
                if H_inv is not None:
                    H_inv_4 = H_inv.reshape(Jm1, f0, Jm1, f0)
                    for i in range(m):
                        if not (n_cl_row[i] > 1.0):
                            continue
                        if np.any(bz_n[:, i]) or np.any(mu_null[:, i] <= 1e-6):
                            continue
                        qi = q_null[i]
                        qhq = np.einsum("p,apbq,q->ab", qi, H_inv_4, qi)
                        tr_hw = float(np.sum(W_mat[:, :, i] * qhq))
                        h_ci = min(max(tr_hw / float(Jm1), 0.0), 0.999)
                        if h_ci >= 0.99 - 1e-12:
                            continue
                        omh = 1.0 - h_ci
                        chi2_i = float(np.sum(((y_cl[:, i] - mu_null[:, i]) ** 2) / mu_null[:, i]))
                        sum_pi2 = float(np.sum(pi_null[:, i] ** 2))
                        out_cl_phi_num[c, i] = chi2_i - omh * float(Jm1)
                        out_cl_phi_den[c, i] = omh * (n_cl_row[i] - 1.0) * max(1.0 - sum_pi2, 0.0)

    return {
        "cl_v0_mean": out_cl_v0_mean,
        "cl_phi_num": out_cl_phi_num,
        "cl_phi_den": out_cl_phi_den,
        "cl_has_bd": out_cl_has_bd,
        "cl_conv": out_cl_conv,
        "cl_bin_floor": out_cl_bin_floor,
        "j_pi_null": out_j_pi_null,
        "j_sample_scores": out_j_sample_scores,
    }


def _splicing_ql_cm_null_moments_dispatch(
    y_mat: np.ndarray,
    n_cl_mat: np.ndarray,
    cl_offsets: np.ndarray,
    q_null: np.ndarray,
    phi_arr: np.ndarray | None,
    max_iter: int,
    tol: float,
    want_phi_moments: bool,
    want_pi_null: bool,
    want_sample_scores: bool,
    backend: str,
    n_threads: int,
    *,
    want_cl_bin_floor: bool = False,
) -> dict[str, np.ndarray | None]:
    """Dispatch strictly restricted-null QL-CM moments/scores to native C++17 or Python mirror."""
    y_c = np.ascontiguousarray(y_mat, dtype=np.float64)
    n_c = np.ascontiguousarray(n_cl_mat, dtype=np.float64)
    off_c = np.ascontiguousarray(cl_offsets, dtype=np.int64).reshape(-1)
    qn_arr = np.asarray(q_null, dtype=np.float64)
    e_rows, m = y_c.shape
    n_cl = n_c.shape[0]
    f0 = int(qn_arr.shape[1]) if qn_arr.ndim == 2 else 0
    qn_c = np.ascontiguousarray(qn_arr, dtype=np.float64) if f0 > 0 else np.zeros((m, 0), dtype=np.float64)
    phi_2d = 0
    if phi_arr is None:
        phi_c = None
    else:
        phi_a = np.asarray(phi_arr, dtype=np.float64)
        if phi_a.ndim == 2:
            phi_2d = 1
            phi_c = np.ascontiguousarray(phi_a, dtype=np.float64)
        else:
            phi_c = np.ascontiguousarray(phi_a.reshape(-1), dtype=np.float64)

    eff_threads = 1 if n_cl < 32 else int(n_threads)
    fn_nm = _get_cm_null_moments_fn(backend)
    if fn_nm is not None:
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        null_f64 = c_f64_p()

        out_cl_v0_mean = np.empty(n_cl, dtype=np.float64)
        out_cl_phi_num = np.empty((n_cl, m), dtype=np.float64) if want_phi_moments else None
        out_cl_phi_den = np.empty((n_cl, m), dtype=np.float64) if want_phi_moments else None
        out_cl_has_bd = np.empty(n_cl, dtype=np.uint8)
        out_cl_conv = np.empty(n_cl, dtype=np.uint8)
        out_cl_bin_floor = np.empty(n_cl, dtype=np.float64) if want_cl_bin_floor else None
        out_j_pi_null = np.empty((e_rows, m), dtype=np.float64) if want_pi_null else None
        out_j_sample_scores = np.empty((e_rows, m), dtype=np.float64) if want_sample_scores else None

        rc = fn_nm(
            y_c.ctypes.data_as(c_f64_p),
            n_c.ctypes.data_as(c_f64_p),
            off_c.ctypes.data_as(c_i64_p),
            qn_c.ctypes.data_as(c_f64_p) if f0 > 0 else null_f64,
            phi_c.ctypes.data_as(c_f64_p) if phi_c is not None else null_f64,
            int(n_cl),
            int(e_rows),
            int(m),
            int(f0),
            int(phi_2d),
            int(max_iter),
            float(tol),
            int(eff_threads),
            out_cl_v0_mean.ctypes.data_as(c_f64_p),
            out_cl_phi_num.ctypes.data_as(c_f64_p) if out_cl_phi_num is not None else null_f64,
            out_cl_phi_den.ctypes.data_as(c_f64_p) if out_cl_phi_den is not None else null_f64,
            out_cl_has_bd.ctypes.data_as(c_u8_p),
            out_cl_conv.ctypes.data_as(c_u8_p),
            out_cl_bin_floor.ctypes.data_as(c_f64_p) if out_cl_bin_floor is not None else null_f64,
            out_j_pi_null.ctypes.data_as(c_f64_p) if out_j_pi_null is not None else null_f64,
            out_j_sample_scores.ctypes.data_as(c_f64_p) if out_j_sample_scores is not None else null_f64,
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_splicing_ql_cm_null_moments_f64 failed with status {rc}")
        return {
            "cl_v0_mean": out_cl_v0_mean,
            "cl_phi_num": out_cl_phi_num,
            "cl_phi_den": out_cl_phi_den,
            "cl_has_bd": out_cl_has_bd.astype(bool),
            "cl_conv": out_cl_conv.astype(bool),
            "cl_bin_floor": out_cl_bin_floor,
            "j_pi_null": out_j_pi_null,
            "j_sample_scores": out_j_sample_scores,
        }

    return _splicing_ql_cm_null_moments_python(
        y_c, n_c, off_c, qn_c, phi_c, int(max_iter), float(tol),
        want_phi_moments, want_pi_null, want_sample_scores,
        want_cl_bin_floor=want_cl_bin_floor,
    )


def _fit_nb_lograte_batch_py(
    Y: np.ndarray,
    log_lib: np.ndarray,
    Q: np.ndarray,
    phi: np.ndarray,
    max_iter: int = 25,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized zero-SciPy NB GLM with log-library-size offset for J=2 attribution."""
    from ..ql_deviance import _nb_deviance_elementwise, _nb_score_and_weight_np

    E, M = Y.shape
    K = Q.shape[1]
    phi_m = phi[:, None] if phi.ndim == 1 else phi
    off = np.broadcast_to(log_lib[None, :], (E, M))
    if K == 0:
        # Intercept-only offset model (F=1): mu = lib * mean(Y / lib)
        rate = np.maximum(np.sum(Y, axis=1) / np.maximum(np.sum(np.exp(off), axis=1), 1e-12), 1e-12)
        mu = np.exp(off) * rate[:, None]
        dev = np.sum(_nb_deviance_elementwise(Y, mu, phi_m), axis=1)
        return np.zeros((E, 0), dtype=np.float64), mu, dev

    l_emp = np.log((Y + 0.5) / np.maximum(np.exp(off), 1e-12))
    gamma = l_emp @ Q
    eta = np.clip(off + gamma @ Q.T, -35.0, 35.0)
    mu = np.exp(eta)
    dev = np.sum(_nb_deviance_elementwise(Y, mu, phi_m), axis=1)
    active = np.ones(E, dtype=bool)
    eye_k = np.eye(K, dtype=np.float64)

    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        ya = Y[idx]
        oa = off[idx]
        pa = phi_m[idx] if phi_m.shape[0] > 1 else phi_m
        ma = mu[idx]
        ga = gamma[idx]
        da = dev[idx]
        resid, w_nr, _, sc = _nb_score_and_weight_np(ya, ma, pa)
        grad = resid @ Q
        gnorm = np.max(np.abs(grad), axis=1)
        sc_a = np.maximum(np.sum(sc, axis=1), 1e-30)
        done = gnorm <= 1e-9 * sc_a
        if np.any(done):
            active[idx[done]] = False
            keep = ~done
            if not np.any(keep):
                break
            idx = idx[keep]
            ya, oa, ma, ga, da = ya[keep], oa[keep], ma[keep], ga[keep], da[keep]
            pa = pa[keep] if pa.shape[0] > 1 else pa
            w_nr, grad = w_nr[keep], grad[keep]

        H = np.einsum("em,mi,mj->eij", w_nr, Q, Q)
        max_w = np.maximum(np.max(w_nr, axis=1), 1e-30)
        H += (1e-10 * max_w)[:, None, None] * eye_k[None, :, :]
        try:
            delta = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            delta = np.zeros_like(grad)
            for li in range(idx.size):
                try:
                    delta[li] = np.linalg.solve(H[li], grad[li])
                except np.linalg.LinAlgError:
                    delta[li] = grad[li] / max(float(max_w[li]), 1e-30)
        bad = ~np.all(np.isfinite(delta), axis=1)
        if np.any(bad):
            delta[bad] = 0.0
        deta = delta @ Q.T
        mde = np.max(np.abs(deta), axis=1)
        over = mde > 5.0
        if np.any(over):
            s = 5.0 / mde[over]
            delta[over] *= s[:, None]
            mde[over] = 5.0
        step = np.ones(idx.size, dtype=np.float64)
        gnew = ga + delta
        enew = np.clip(oa + gnew @ Q.T, -35.0, 35.0)
        mnew = np.exp(enew)
        dnew = np.sum(_nb_deviance_elementwise(ya, mnew, pa), axis=1)
        need = (dnew > da + 1e-11 * np.maximum(da, 1.0)) | (~np.isfinite(dnew))
        for _bt in range(12):
            bi = np.flatnonzero(need)
            if bi.size == 0:
                break
            step[bi] *= 0.5
            gt = ga[bi] + step[bi, None] * delta[bi]
            et = np.clip(oa[bi] + gt @ Q.T, -35.0, 35.0)
            mt = np.exp(et)
            pt = pa[bi] if pa.shape[0] > 1 else pa
            dt = np.sum(_nb_deviance_elementwise(ya[bi], mt, pt), axis=1)
            gnew[bi], enew[bi], mnew[bi], dnew[bi] = gt, et, mt, dt
            need[bi] = (dt > da[bi] + 1e-11 * np.maximum(da[bi], 1.0)) | (~np.isfinite(dt))
        acc = (~bad) & (~need)
        if np.any(acc):
            ai = idx[acc]
            gamma[ai] = gnew[acc]
            mu[ai] = mnew[acc]
            dev[ai] = np.minimum(da[acc], dnew[acc])
        drop = da - dnew
        conv = (acc & (np.abs(drop) <= tol * np.maximum(1.0, da)) & (step * mde <= 1e-6)) | (~acc)
        active[idx[conv]] = False
    return gamma, mu, dev


_CHI2_MEDIAN_DF_GRID = np.array(
    [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    dtype=np.float64,
)
_CHI2_MEDIAN_RATIO_TAB = np.array(
    [
        0.1746952094114936,
        0.4549364231195720,
        0.6931471805599453,
        0.7886578306765242,
        0.8391734950083307,
        0.8702863717837957,
        0.8913514780381089,
        0.9065728246346033,
        0.9180758709100991,
        0.9270778079199377,
        0.9343094575405196,
    ],
    dtype=np.float64,
)


def _chi2_median_ratio_np(df_arr: np.ndarray) -> np.ndarray:
    """Exact zero-SciPy median(chi2_df) / df (tabulated for df in [0.5, 10], Wilson-Hilferty above)."""
    d = np.maximum(np.asarray(df_arr, dtype=np.float64), 0.5)
    out = np.maximum(1.0 - 2.0 / (9.0 * d), 0.1) ** 3
    small = d <= 10.0
    if np.any(small):
        ds = np.clip(d[small], 0.5, 10.0)
        out[small] = np.interp(ds, _CHI2_MEDIAN_DF_GRID, _CHI2_MEDIAN_RATIO_TAB)
    return out


def _fast_factor_ids(ids: object, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Type-preserving identifier factorization with C-speed fast path for 1D NumPy string arrays."""
    if (
        isinstance(ids, np.ndarray)
        and (not np.ma.is_masked(ids))
        and ids.ndim == 1
        and ids.dtype.kind == "U"
    ):
        uniq, inv = np.unique(ids, return_inverse=True)
        if uniq.size > 0 and any(not str(v).strip() for v in uniq.tolist()):
            raise ValueError(f"{name} must not contain missing identifiers.")
        return uniq.astype(object), inv.astype(np.intp, copy=False)
    return factor_ids(ids, name)


def _solve_cm_exact_phi_blk(
    n_blk: np.ndarray,
    offsets: np.ndarray,
    pi_full: np.ndarray,
    num_m: np.ndarray,
    den_m: np.ndarray,
    grp_cols: np.ndarray | None,
    k_groups: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve exact conditional-NB moment equation per cluster (de-biased for chi2 median skewness).

    Under Y_{j,i} ~ NB(mu_{j,i}, phi_eff_i) conditioned on sum_j Y_{j,i} = N_i,
        E[chi2_i | N_i] - (J - 1) = (phi_eff * (N_i^2 - S_2) + phi_eff^2 * (N_i S_2 - S_3))
                                    / (N_i + phi_eff * S_2),
    where S_2 = sum_j mu_j^2 and S_3 = sum_j mu_j^3. Scaling observed chi2_s by 1 / c_med(df)
    eliminates small-df chi2 median bias while preserving exact phi = 0 on pure Binomial nulls.
    """
    n_cl, m = n_blk.shape
    lens = np.diff(offsets)
    jm1 = (lens - 1).astype(np.float64)
    cl_of_row = np.repeat(np.arange(n_cl, dtype=np.int64), lens)
    mu = pi_full * n_blk[cl_of_row]
    s2_m = np.add.reduceat(mu * mu, offsets[:-1], axis=0)
    s3_m = np.add.reduceat(mu * mu * mu, offsets[:-1], axis=0)
    n_sq = n_blk * n_blk
    a_coef = np.maximum(n_sq - s2_m, 0.0)
    b_coef = np.maximum(n_blk * s2_m - s3_m, 0.0)
    scale_eff = np.where(n_blk > 1.0, (n_blk - 1.0) / np.maximum(n_blk, 1.0), 0.0)
    base_lin = scale_eff * (a_coef / np.maximum(n_blk, 1.0))
    valid_cell = (den_m > 1e-12) & (base_lin > 1e-12)
    omh = np.where(valid_cell, den_m / np.maximum(base_lin, 1e-12), 0.0)
    chi2_m = np.where(valid_cell, num_m + omh * jm1[:, None], 0.0)

    def _solve_cols(col_mask: np.ndarray, all_cols: bool = False) -> np.ndarray:
        if all_cols:
            chi2_s = np.sum(chi2_m, axis=1)
            df_s = np.sum(omh, axis=1) * jm1
            den_s = np.sum(den_m, axis=1)
        else:
            c_idx = np.flatnonzero(col_mask)
            chi2_s = np.sum(chi2_m[:, c_idx], axis=1)
            df_s = np.sum(omh[:, c_idx], axis=1) * jm1
            den_s = np.sum(den_m[:, c_idx], axis=1)
        ok = (den_s > 1e-12) & (df_s >= 1.0)
        out = np.full(n_cl, np.nan, dtype=np.float64)
        if not np.any(ok):
            return out
        c_med = _chi2_median_ratio_np(df_s)
        tgt_all = chi2_s / c_med - df_s
        neg = ok & (tgt_all <= 0.0)
        if np.any(neg):
            out[neg] = tgt_all[neg] / den_s[neg]
        pos = np.flatnonzero(ok & (tgt_all > 0.0))
        if pos.size == 0:
            return out
        if all_cols:
            omh_p = omh[pos]
            se_p = scale_eff[pos]
            n_p = n_blk[pos]
            s2_p = s2_m[pos]
            a_p = a_coef[pos]
            b_p = b_coef[pos]
        else:
            omh_p = omh[np.ix_(pos, c_idx)]
            se_p = scale_eff[np.ix_(pos, c_idx)]
            n_p = n_blk[np.ix_(pos, c_idx)]
            s2_p = s2_m[np.ix_(pos, c_idx)]
            a_p = a_coef[np.ix_(pos, c_idx)]
            b_p = b_coef[np.ix_(pos, c_idx)]
        tgt = tgt_all[pos]
        # Scale-adaptive bracket starting from 4x linear root (avoids artificial positive floor at tiny phi)
        lo = np.zeros(pos.size, dtype=np.float64)
        hi = np.minimum(50.0, np.maximum(4.0 * tgt / np.maximum(den_s[pos], 1e-300), 1e-12))
        pe_hi = hi[:, None] * se_p
        val_hi = np.sum(
            omh_p * (pe_hi * a_p + pe_hi * pe_hi * b_p) / np.maximum(n_p + pe_hi * s2_p, 1e-12),
            axis=1,
        )
        hi = np.where(val_hi < tgt, 50.0, hi)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            pe = mid[:, None] * se_p
            val = np.sum(
                omh_p * (pe * a_p + pe * pe * b_p) / np.maximum(n_p + pe * s2_p, 1e-12),
                axis=1,
            )
            too_lo = val < tgt
            lo = np.where(too_lo, mid, lo)
            hi = np.where(too_lo, hi, mid)
        out[pos] = 0.5 * (lo + hi)
        return out

    if grp_cols is None or k_groups <= 1:
        pool = _solve_cols(np.ones(m, dtype=bool), all_cols=True)
        return pool, pool[:, None]
    out_g = np.full((n_cl, k_groups), np.nan, dtype=np.float64)
    for gk in range(k_groups):
        mg = grp_cols == gk
        if np.any(mg):
            out_g[:, gk] = _solve_cols(mg)
    # Zero-warning pooled fallback across finite group estimates
    fin_g = np.isfinite(out_g)
    cnt_g = np.sum(fin_g, axis=1)
    pool = np.where(
        cnt_g > 0,
        np.sum(np.where(fin_g, out_g, 0.0), axis=1) / np.maximum(cnt_g, 1),
        np.nan,
    )
    return pool, out_g


def _lowess_trend_sorted_fast(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_eval: np.ndarray,
    *,
    frac: float = 0.5,
    n_rob_iter: int = 2,
) -> np.ndarray:
    """Exact Cleveland robust LOWESS accelerated via sorted contiguous window slicing."""
    from ..ql_deviance import _weighted_median

    m = int(x_fit.size)
    if m < 20:
        return np.zeros_like(x_eval, dtype=np.float64)

    ord_x = np.argsort(x_fit, kind="mergesort")
    xs = np.ascontiguousarray(x_fit[ord_x], dtype=np.float64)
    ys = np.ascontiguousarray(y_fit[ord_x], dtype=np.float64)

    n_knots = min(40, max(8, m // 25))
    q_probs = np.linspace(0.02, 0.98, n_knots)
    x_knots = np.unique(np.quantile(xs, q_probs))
    if x_knots.size < 2:
        return np.full_like(x_eval, float(np.median(ys)), dtype=np.float64)

    k_nn = max(10, min(m, int(math.ceil(frac * m))))
    rob_w = np.ones(m, dtype=np.float64)
    y_knots = np.empty(x_knots.size, dtype=np.float64)

    # Precompute exact k_nn-th distance h_j and contiguous slice [lo_j, hi_j) for each knot
    lo_idx = np.empty(x_knots.size, dtype=np.int64)
    hi_idx = np.empty(x_knots.size, dtype=np.int64)
    h_vec = np.empty(x_knots.size, dtype=np.float64)
    for j in range(x_knots.size):
        xk = float(x_knots[j])
        if k_nn < m:
            pos = int(np.searchsorted(xs, xk))
            # Exact window of k_nn nearest neighbors around pos in sorted xs
            l_lo = max(0, pos - k_nn)
            r_hi = min(m, pos + k_nn)
            dist_sub = np.abs(xs[l_lo:r_hi] - xk)
            hj = float(np.partition(dist_sub, k_nn - 1)[k_nn - 1])
        else:
            hj = float(max(xk - xs[0], xs[-1] - xk))
        hj = max(hj, 1e-9)
        h_vec[j] = hj
        lo_idx[j] = int(np.searchsorted(xs, xk - hj, side="right"))
        hi_idx[j] = int(np.searchsorted(xs, xk + hj, side="left"))

    for _it in range(n_rob_iter + 1):
        for j in range(x_knots.size):
            l0 = int(lo_idx[j])
            h0 = int(hi_idx[j])
            if h0 <= l0:
                y_knots[j] = float(np.median(ys))
                continue
            dxm = xs[l0:h0] - float(x_knots[j])
            um = np.abs(dxm) / float(h_vec[j])
            tri = (1.0 - um * um * um) ** 3
            w = tri * rob_w[l0:h0]
            sw = float(np.sum(w))
            if sw <= 1e-12:
                y_knots[j] = _weighted_median(ys[l0:h0], tri)
                continue
            ym = ys[l0:h0]
            wdx = w * dxm
            sx = float(np.sum(wdx))
            sxx = float(np.dot(wdx, dxm))
            sy = float(np.dot(w, ym))
            sxy = float(np.dot(wdx, ym))
            det = sw * sxx - sx * sx
            if det > 1e-12 * sw * max(sxx, 1.0):
                y_knots[j] = (sxx * sy - sx * sxy) / det
            else:
                y_knots[j] = _weighted_median(ym, w)

        if _it < n_rob_iter:
            y_hat = np.interp(xs, x_knots, y_knots)
            abs_resid = np.abs(ys - y_hat)
            scale = float(np.median(abs_resid))
            if scale <= 1e-12:
                nz = abs_resid[abs_resid > 1e-12]
                if nz.size == 0:
                    break
                scale = float(np.median(nz))
            s_rob = abs_resid / (6.0 * scale)
            rob_w = np.where(s_rob < 1.0, (1.0 - s_rob * s_rob) ** 2, 0.0)

    return np.interp(x_eval, x_knots, y_knots)


def _attribute_j2_primary_drivers(
    K_raw: np.ndarray,
    lib_sizes: np.ndarray,
    j2_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object], np.ndarray, np.ndarray]],
    E: int,
    testable: np.ndarray,
    p_cand: np.ndarray | None = None,
    p_thresh: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principled library-size-anchored primary-driver attribution for J_c == 2 clusters.

    For each candidate J_c == 2 cluster `(r0, r1)`, tests each junction's absolute
    library-normalized log-rate shift `Delta log(Y_{j,i} / L_i)` via a fast vectorized
    Quasi-NB deviance LRT. Suppresses the bystander partner (`primary_driver_mask = False`)
    only when one junction shifts decisively relative to library size while its partner is
    either flat, co-drifting in the same direction with `< 0.5x |lfc|`, or dominated by
    `>= 6x` deviance and `< 0.3x |lfc|`. Pure reciprocal swaps keep both junctions unmasked.
    """
    primary_mask = np.ones(E, dtype=bool)
    lib_lfc = np.full(E, np.nan, dtype=np.float64)
    lib_p = np.full(E, np.nan, dtype=np.float64)
    if not j2_blocks:
        return primary_mask, lib_lfc, lib_p

    total_j2 = sum(int(item[0].size) for item in j2_blocks)
    use_cand_filter = (p_cand is not None) and (total_j2 > 500)
    log_lib_all = np.log(np.maximum(lib_sizes, 1.0))

    for r0_all, r1_all, cols, basis, phi_all, d0_all in j2_blocks:
        if r0_all.size == 0:
            continue
        keep = testable[r0_all] & testable[r1_all]
        if use_cand_filter:
            keep &= np.minimum(
                np.where(np.isfinite(p_cand[r0_all]), p_cand[r0_all], 1.0),
                np.where(np.isfinite(p_cand[r1_all]), p_cand[r1_all], 1.0),
            ) <= p_thresh
        if not np.any(keep):
            continue
        r0 = r0_all[keep]
        r1 = r1_all[keep]
        phi_p = np.maximum(phi_all[keep], 1e-4)
        d0_p = np.maximum(np.where(np.isfinite(d0_all[keep]), d0_all[keep], 5.0), 1.0)
        n_pairs = int(r0.size)

        Q_full = basis["Q_full"]
        Q_null = basis["Q_null"]
        alpha_c = float(basis["alpha_c"])
        M = int(cols.size)
        F = int(basis["rank"])
        df_base = max(float(M - F), 1.0)
        log_l = log_lib_all[cols]

        rows_both = np.concatenate([r0, r1])
        phi_both = np.concatenate([phi_p, phi_p])
        d0_both = np.concatenate([d0_p, d0_p])
        Y_both = np.ascontiguousarray(K_raw[np.ix_(rows_both, cols)], dtype=np.float64)

        _, _, dev0 = _fit_nb_lograte_batch_py(Y_both, log_l, Q_null, phi_both)
        gf, muf, dev1 = _fit_nb_lograte_batch_py(Y_both, log_l, Q_full, phi_both)
        dd_lib = np.maximum(dev0 - np.minimum(dev1, dev0), 0.0)
        n_pos = np.sum((Y_both > 0.0) | (muf >= 1e-5), axis=1)
        df_act = np.maximum(np.minimum(n_pos.astype(np.float64) - 1.0, df_base), 1.0)
        s2_raw = np.minimum(dev1, dev0) / df_act
        s2_mod = np.maximum((df_act * s2_raw + d0_both * 1.0) / (df_act + d0_both), 1.0)
        f_lib = dd_lib / np.maximum(s2_mod, 1e-12)
        p_both = np.asarray(_f_sf_special(f_lib, 1.0, df_act + d0_both), dtype=np.float64)
        lfc_both = alpha_c * gf[:, -1]

        lib_lfc[rows_both] = lfc_both
        lib_p[rows_both] = p_both

        dd0, dd1 = dd_lib[:n_pairs], dd_lib[n_pairs:]
        p0, p1 = p_both[:n_pairs], p_both[n_pairs:]
        l0_s, l1_s = lfc_both[:n_pairs], lfc_both[n_pairs:]
        l0, l1 = np.abs(l0_s), np.abs(l1_s)
        same_dir = (l0_s * l1_s) >= 0.0

        j0_only = (
            np.isfinite(p0)
            & np.isfinite(p1)
            & (p0 < 0.05)
            & (dd0 >= 3.0)
            & (
                ((p1 > 0.05) & (dd0 >= 3.0 * np.maximum(dd1, 0.5)) & (l1 < 0.5 * np.maximum(l0, 1e-12)))
                | (same_dir & (dd0 >= 2.0 * np.maximum(dd1, 0.5)) & (l1 < 0.5 * np.maximum(l0, 1e-12)))
                | ((dd0 >= 6.0 * np.maximum(dd1, 0.5)) & (l1 < 0.3 * np.maximum(l0, 1e-12)))
            )
        )
        j1_only = (
            np.isfinite(p0)
            & np.isfinite(p1)
            & (p1 < 0.05)
            & (dd1 >= 3.0)
            & (
                ((p0 > 0.05) & (dd1 >= 3.0 * np.maximum(dd0, 0.5)) & (l0 < 0.5 * np.maximum(l1, 1e-12)))
                | (same_dir & (dd1 >= 2.0 * np.maximum(dd0, 0.5)) & (l0 < 0.5 * np.maximum(l1, 1e-12)))
                | ((dd1 >= 6.0 * np.maximum(dd0, 0.5)) & (l0 < 0.3 * np.maximum(l1, 1e-12)))
            )
        )
        if np.any(j0_only):
            primary_mask[r1[j0_only]] = False
        if np.any(j1_only):
            primary_mask[r0[j1_only]] = False

    return primary_mask, lib_lfc, lib_p


# ---------------------------------------------------------------------------
# Spec 07.2: Abundance-Trended QL-CM Empirical Bayes Prior (Zero SciPy)
# ---------------------------------------------------------------------------

_GL32_NODES_SP, _GL32_WEIGHTS_SP = np.polynomial.legendre.leggauss(32)


def _tetragamma_scalar(x: float) -> float:
    """Exact tetragamma psi_2(x) = d/dx trigamma(x) for x > 0 (zero SciPy)."""
    res = 0.0
    v = float(x)
    while v < 12.0:
        res -= 2.0 / (v * v * v)
        v += 1.0
    inv = 1.0 / v
    inv2 = inv * inv
    return res - inv2 * (
        1.0
        + inv
        + inv2 * (0.5 - inv2 * ((1.0 / 6.0) - inv2 * ((1.0 / 6.0) - inv2 * (3.0 / 10.0))))
    )


def _trigamma_inv_scalar(y: float, d0_min: float = 0.1, d0_cap: float = 50.0) -> float:
    """Invert trigamma(d0 / 2) = y on [d0_min, d0_cap] via Smyth Newton-bisection in log(x)."""
    x_lo = 0.5 * float(d0_min)
    x_hi = 0.5 * float(d0_cap)
    t_hi = float(_trigamma_np(x_hi))
    t_lo = float(_trigamma_np(x_lo))
    if not math.isfinite(y) or y <= t_hi:
        return float(d0_cap)
    if y >= t_lo:
        return float(d0_min)

    u_lo = math.log(x_lo)
    u_hi = math.log(x_hi)
    # Smyth asymptotic initializer x^(0) = clip(0.5 + 1/y, x_lo, x_hi)
    x_cur = float(np.clip(0.5 + 1.0 / y, x_lo, x_hi))
    u_cur = math.log(x_cur)
    tol_f = 1e-13 * max(abs(y), 1e-15)
    for _ in range(60):
        x_cur = math.exp(u_cur)
        fx = float(_trigamma_np(x_cur)) - y
        if abs(fx) <= tol_f:
            return 2.0 * x_cur
        if fx > 0.0:
            u_lo = u_cur
        else:
            u_hi = u_cur
        if u_hi - u_lo <= 1e-14:
            break
        df_du = x_cur * _tetragamma_scalar(x_cur)
        if math.isfinite(df_du) and df_du < -1e-30:
            u_new = u_cur - fx / df_du
            if u_lo < u_new < u_hi:
                u_cur = u_new
                continue
        u_cur = 0.5 * (u_lo + u_hi)
    return 2.0 * math.exp(0.5 * (u_lo + u_hi))


def _pava_nonincreasing_weighted_blocks(y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n) weighted Pool-Adjacent-Violators returning fitted values and 0-based block IDs."""
    n = int(y.size)
    if n == 0:
        return y.copy(), np.empty(0, dtype=np.int64)
    if n == 1:
        return y.copy(), np.zeros(1, dtype=np.int64)
    sums_wy: list[float] = []
    sums_w: list[float] = []
    counts: list[int] = []
    for i in range(n):
        wi = max(float(w[i]), 1e-12)
        sums_wy.append(wi * float(y[i]))
        sums_w.append(wi)
        counts.append(1)
        while len(sums_w) >= 2 and (sums_wy[-2] / sums_w[-2]) < (sums_wy[-1] / sums_w[-1]):
            sums_wy[-2] += sums_wy[-1]
            sums_w[-2] += sums_w[-1]
            counts[-2] += counts[-1]
            sums_wy.pop()
            sums_w.pop()
            counts.pop()
    out = np.empty(n, dtype=np.float64)
    blk_ids = np.empty(n, dtype=np.int64)
    pos = 0
    for b_idx, (swy, sw, cnt) in enumerate(zip(sums_wy, sums_w, counts)):
        val = swy / sw
        out[pos : pos + cnt] = val
        blk_ids[pos : pos + cnt] = b_idx
        pos += cnt
    return out, blk_ids


def _pava_nonincreasing_weighted(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact O(n) weighted Pool-Adjacent-Violators for non-increasing trend."""
    out, _ = _pava_nonincreasing_weighted_blocks(y, w)
    return out


def _mix_log_f_winsor_moments(
    df_vals: np.ndarray,
    pi_weights: np.ndarray,
    d0: float,
    p_lo: float = 0.05,
    p_hi: float = 0.10,
) -> tuple[float, float]:
    """Exact Winsorized mean & variance of heterogeneous-DF debiased mixture E = log F(df_b, d0) - b(df_b).

    Matches Spec 07.2 Section 3 to < 1e-12 using safeguarded Newton-bisection mixture quantiles
    and 32-pt Gauss-Legendre quadrature across up to 16 DF strata (strict zero SciPy).
    """
    df_a = np.asarray(df_vals, dtype=np.float64).ravel()
    pi_a = np.asarray(pi_weights, dtype=np.float64).ravel()
    B = int(df_a.size)
    half_df = 0.5 * df_a
    bias_b = np.asarray(_digamma_np(half_df), dtype=np.float64) - np.log(half_df)
    d0_f = float(d0)
    a_b = half_df
    b_val = 0.5 * d0_f
    lg_b = math.lgamma(b_val)
    log_df_d0 = np.log(df_a / d0_f)
    log_norm_b = np.array(
        [
            math.lgamma(float(a_b[i]) + b_val)
            - math.lgamma(float(a_b[i]))
            - lg_b
            + float(a_b[i]) * float(log_df_d0[i])
            for i in range(B)
        ],
        dtype=np.float64,
    )
    ab_sum = a_b + b_val

    d0_arr = np.full(B, d0_f, dtype=np.float64)
    try:
        from ..native_backend import f_sf_native as _f_sf_nat_fn, has_core_symbol as _has_cs_sp
        _use_f_sf_nat = bool(_has_cs_sp("quickmaffs_f_sf_f64"))
    except Exception:
        _f_sf_nat_fn = None
        _use_f_sf_nat = False

    def _mix_cdf_pdf(u: float) -> tuple[float, float]:
        z_v = u + bias_b
        mid_m = (z_v > -700.0) & (z_v < 700.0)
        cdf_acc = float(np.sum(pi_a[z_v >= 700.0]))
        pdf_acc = 0.0
        if np.any(mid_m):
            zm = z_v[mid_m]
            pim = pi_a[mid_m]
            if _use_f_sf_nat and _f_sf_nat_fn is not None:
                sf_m = _f_sf_nat_fn(np.exp(zm), df_a[mid_m], d0_arr[mid_m], n_threads=1)
                cdf_acc += float(np.dot(pim, 1.0 - sf_m))
            else:
                for z_i, df_i, p_i in zip(zm, df_a[mid_m], pim):
                    cdf_acc += float(p_i) * (1.0 - _f_sf_scalar(math.exp(float(z_i)), float(df_i), d0_f))
            ut = log_df_d0[mid_m] + zm
            lp = log_norm_b[mid_m] + a_b[mid_m] * zm - ab_sum[mid_m] * np.logaddexp(0.0, ut)
            pos_lp = lp > -745.0
            if np.any(pos_lp):
                pdf_acc = float(np.dot(pim[pos_lp], np.exp(lp[pos_lp])))
        return cdf_acc, pdf_acc

    # Analytical Gaussian moment initializer for fast Newton convergence (4-6 iters)
    mu_approx = math.log(b_val) - float(_digamma_np(b_val))
    sd_approx = math.sqrt(max(float(_trigamma_np(b_val)) + float(np.dot(pi_a, _trigamma_np(half_df))), 1e-6))

    def _mix_quantile(prob: float, z_norm_guess: float) -> float:
        u_init = mu_approx + z_norm_guess * sd_approx
        lo = u_init - 2.0 * sd_approx - 0.5
        hi = u_init + 2.0 * sd_approx + 0.5
        c_lo, _ = _mix_cdf_pdf(lo)
        step_b = max(2.0 * sd_approx, 1.0)
        while c_lo > prob and lo > -600.0:
            hi = lo
            lo -= step_b
            step_b *= 2.0
            c_lo, _ = _mix_cdf_pdf(lo)
        c_hi, _ = _mix_cdf_pdf(hi)
        step_b = max(2.0 * sd_approx, 1.0)
        while c_hi < prob and hi < 600.0:
            lo = hi
            hi += step_b
            step_b *= 2.0
            c_hi, _ = _mix_cdf_pdf(hi)
        u_cur = float(np.clip(u_init, lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo)))
        for _ in range(48):
            c_val, p_val = _mix_cdf_pdf(u_cur)
            err = c_val - prob
            if abs(err) <= 1e-13:
                return u_cur
            if err < 0.0:
                lo = u_cur
            else:
                hi = u_cur
            if hi - lo <= 1e-13 * max(1.0, abs(u_cur)):
                break
            if p_val > 1e-18:
                u_new = u_cur - err / p_val
                if lo < u_new < hi:
                    u_cur = u_new
                    continue
            u_cur = 0.5 * (lo + hi)
        return 0.5 * (lo + hi)

    # Normal quantiles for default (0.05, 0.90) or general probs
    z_lo_g = -1.6448536269514722 if abs(p_lo - 0.05) < 1e-9 else -1.5
    z_hi_g = 1.2815515655446004 if abs(p_hi - 0.10) < 1e-9 else 1.5
    u_lo = _mix_quantile(p_lo, z_lo_g)
    u_hi = _mix_quantile(1.0 - p_hi, z_hi_g)
    half_w = 0.5 * (u_hi - u_lo)
    mid = 0.5 * (u_hi + u_lo)
    u_q = mid + half_w * _GL32_NODES_SP
    w_q = half_w * _GL32_WEIGHTS_SP

    z_bq = u_q[None, :] + bias_b[:, None]
    u_bq = log_df_d0[:, None] + z_bq
    log_pdf_bq = log_norm_b[:, None] + a_b[:, None] * z_bq - ab_sum[:, None] * np.logaddexp(0.0, u_bq)
    pdf_mix_q = np.sum(pi_a[:, None] * np.exp(np.clip(log_pdf_bq, -745.0, 700.0)), axis=0)

    int_u = float(np.sum(w_q * u_q * pdf_mix_q))
    int_u2 = float(np.sum(w_q * u_q * u_q * pdf_mix_q))
    mean_w = p_lo * u_lo + p_hi * u_hi + int_u
    ex2_w = p_lo * u_lo * u_lo + p_hi * u_hi * u_hi + int_u2
    var_w = max(ex2_w - mean_w * mean_w, 1e-12)
    return mean_w, var_w


def _build_clamped_ns_basis(
    a_fit_clamped: np.ndarray,
    a_eval_clamped: np.ndarray,
    knots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct column-standardized natural cubic spline design [1, N_1, ..., N_{K-1}]."""
    K = int(knots.size)
    n_fit = int(a_fit_clamped.size)
    n_eval = int(a_eval_clamped.size)
    if K <= 1:
        return np.ones((n_fit, 1), dtype=np.float64), np.ones((n_eval, 1), dtype=np.float64)

    def _raw_cols(x: np.ndarray) -> np.ndarray:
        cols = [x]
        if K >= 3:
            xi_K = float(knots[-1])
            xi_Km1 = float(knots[-2])
            d_Km1 = (np.maximum(x - xi_Km1, 0.0) ** 3 - np.maximum(x - xi_K, 0.0) ** 3) / (xi_K - xi_Km1)
            for k_i in range(K - 2):
                xi_k = float(knots[k_i])
                d_k = (np.maximum(x - xi_k, 0.0) ** 3 - np.maximum(x - xi_K, 0.0) ** 3) / (xi_K - xi_k)
                cols.append(d_k - d_Km1)
        return np.column_stack(cols)

    raw_fit = _raw_cols(a_fit_clamped)
    raw_eval = _raw_cols(a_eval_clamped)
    mu_c = np.mean(raw_fit, axis=0)
    sd_c = np.maximum(np.std(raw_fit, axis=0), 1e-12)
    phi_fit = np.column_stack([np.ones(n_fit, dtype=np.float64), (raw_fit - mu_c[None, :]) / sd_c[None, :]])
    phi_eval = np.column_stack([np.ones(n_eval, dtype=np.float64), (raw_eval - mu_c[None, :]) / sd_c[None, :]])
    return phi_fit, phi_eval


def _fit_ql_cm_abundance_trend_eb(
    s2_cl_raw: np.ndarray,
    cl_df_resid: np.ndarray,
    a_cl: np.ndarray,
    valid_cl: np.ndarray,
    conv_cl: np.ndarray,
    has_bd_cl: np.ndarray,
    *,
    eb_robust: bool = True,
    d0_cap: float = 50.0,
    trend_mode: str = "natural_spline",
    winsor_tail_p: tuple[float, float] = (0.05, 0.10),
) -> dict[str, object]:
    """Spec 07.2 Abundance-Trended QL-CM Empirical Bayes Prior (zero SciPy).

    Fits a boundary-clamped natural cubic spline Huber IRLS trend on DF-debiased
    log quasi-dispersions y_c = log(s2_c) - psi(df_c/2) + log(df_c/2) as a function
    of the strictly label-blind cluster depth ancillary a_c = log2(mean_i N_{ci} + 1),
    then estimates global prior df d0 via exact heterogeneous-DF Winsorized log-F
    moment matching (eb_robust=True, |C_fit| >= 30) or exact Smyth trigamma_inv
    (eb_robust=False or 2 <= |C_fit| < 30), followed by upper-tail F clipping.
    """
    if trend_mode not in ("natural_spline", "monotone"):
        raise ValueError(f"trend_mode must be 'natural_spline' or 'monotone', got {trend_mode!r}.")
    C = int(s2_cl_raw.size)
    base_ok = (
        valid_cl
        & conv_cl
        & np.isfinite(cl_df_resid)
        & (cl_df_resid >= 1.0)
        & np.isfinite(s2_cl_raw)
        & (s2_cl_raw > 0.0)
        & np.isfinite(a_cl)
        & (a_cl > 0.0)
    )
    fit_mask = base_ok & (~has_bd_cl)
    if int(np.sum(fit_mask)) < 20:
        fit_mask = base_ok

    n_fit = int(np.sum(fit_mask))
    if n_fit < 2:
        return {
            "d0_global": 0.0,
            "d0_cl": np.zeros(C, dtype=np.float64),
            "prior_cl": np.ones(C, dtype=np.float64),
            "trend_cl": np.zeros(C, dtype=np.float64),
            "fit_mask": fit_mask,
            "df_resid_tr": 0.0,
            "k_sp": 0,
        }

    s2_fit = s2_cl_raw[fit_mask]
    df_fit = cl_df_resid[fit_mask]
    a_fit = a_cl[fit_mask]
    half_df_fit = 0.5 * df_fit
    y_fit = np.log(s2_fit) - np.asarray(_digamma_np(half_df_fit), dtype=np.float64) + np.log(half_df_fit)
    omega_fit = 1.0 / np.maximum(np.asarray(_trigamma_np(half_df_fit), dtype=np.float64), 1e-4)

    xi_min = float(np.quantile(a_fit, 0.02))
    xi_max = float(np.quantile(a_fit, 0.98))
    a_eval_safe = np.where(np.isfinite(a_cl), a_cl, float(np.median(a_fit)))
    a_fit_c = np.clip(a_fit, xi_min, xi_max)
    a_eval_c = np.clip(a_eval_safe, xi_min, xi_max)

    # Canonical ordering of the fitting subset guarantees exact 0.0 invariance under arbitrary
    # cluster permutations, including tied-depth swaps.
    ord_canon = np.lexsort((df_fit, y_fit, a_fit_c))
    a_fit_c = np.ascontiguousarray(a_fit_c[ord_canon], dtype=np.float64)
    y_fit = np.ascontiguousarray(y_fit[ord_canon], dtype=np.float64)
    df_fit = np.ascontiguousarray(df_fit[ord_canon], dtype=np.float64)
    omega_fit = np.ascontiguousarray(omega_fit[ord_canon], dtype=np.float64)
    half_df_fit = 0.5 * df_fit

    n_uniq_a = int(np.unique(a_fit).size)
    use_scalar_loc = (n_fit < 30) or (n_uniq_a < 4) or (xi_max <= xi_min + 1e-8)

    if use_scalar_loc:
        k_sp = 1
        phi_fit = np.ones((n_fit, 1), dtype=np.float64)
        phi_eval = np.ones((C, 1), dtype=np.float64)
        m_cur = np.full(n_fit, float(np.median(y_fit)), dtype=np.float64)
    else:
        k_target = min(5, max(3, n_fit // 400))
        q_probs = np.linspace(0.0, 1.0, k_target)[1:-1]
        raw_int = np.quantile(a_fit, q_probs) if q_probs.size > 0 else np.empty(0, dtype=np.float64)
        knots_list = [xi_min]
        for kv in raw_int:
            kf = float(kv)
            if kf > knots_list[-1] + 1e-8 and kf < xi_max - 1e-8:
                knots_list.append(kf)
        knots_list.append(xi_max)
        knots_arr = np.asarray(knots_list, dtype=np.float64)
        k_sp = int(knots_arr.size)
        phi_fit, phi_eval = _build_clamped_ns_basis(a_fit_c, a_eval_c, knots_arr)

        # 50%-breakdown tie-atomic initialization: group equal/near-equal depths (|da| <= 1e-12)
        # into indivisible blocks before bin packing, then take medians over merged observations.
        block_starts = [0]
        anchor = float(a_fit_c[0])
        for idx_i in range(1, n_fit):
            if float(a_fit_c[idx_i]) - anchor > 1e-12:
                block_starts.append(idx_i)
                anchor = float(a_fit_c[idx_i])
        block_starts.append(n_fit)
        n_tblocks = len(block_starts) - 1

        b0 = min(10, max(2, n_fit // 40))
        bin_lists: list[list[np.ndarray]] = [[] for _ in range(b0)]
        if n_tblocks <= b0:
            for tb in range(n_tblocks):
                bin_lists[tb].append(np.arange(block_starts[tb], block_starts[tb + 1], dtype=np.int64))
        else:
            for tb in range(n_tblocks):
                st_b, en_b = block_starts[tb], block_starts[tb + 1]
                mid_rank = 0.5 * float(st_b + en_b)
                b_idx = min(b0 - 1, int((mid_rank * float(b0)) // float(n_fit)))
                bin_lists[b_idx].append(np.arange(st_b, en_b, dtype=np.int64))

        merged_groups: list[np.ndarray] = []
        bx_list: list[float] = []
        for parts in bin_lists:
            if not parts:
                continue
            grp_i = np.concatenate(parts)
            xm = float(np.median(a_fit_c[grp_i]))
            if merged_groups and xm <= bx_list[-1] + 1e-12:
                merged_groups[-1] = np.concatenate([merged_groups[-1], grp_i])
                bx_list[-1] = float(np.median(a_fit_c[merged_groups[-1]]))
            else:
                merged_groups.append(grp_i)
                bx_list.append(xm)
        if len(merged_groups) >= 2:
            bx_arr = np.asarray(bx_list, dtype=np.float64)
            by_arr = np.asarray([float(np.median(y_fit[g])) for g in merged_groups], dtype=np.float64)
            m_cur = np.interp(a_fit_c, bx_arr, by_arr)
        else:
            m_cur = np.full(n_fit, float(np.median(y_fit)), dtype=np.float64)

    # Convergent Huber IRLS (c_Huber = 1.345): adaptive MAD warm-up followed by fixed-scale
    # strictly convex MM + exact 1D convex line search (handles tiny-MAD / bimodal regimes in ~2 iters).
    m_init = m_cur.copy()
    c_huber = 1.345
    lam_sp = 1e-4 * float(np.mean(omega_fit))
    pen_diag = np.zeros(k_sp, dtype=np.float64)
    if k_sp > 1:
        pen_diag[1:] = lam_sp
    beta_ns = np.zeros(k_sp, dtype=np.float64)
    W_cur = omega_fit.copy()
    r_init = y_fit - m_init
    sig_r = max(1.4826 * float(np.median(np.abs(r_init - float(np.median(r_init))))), 1e-4)
    sum_omega = float(np.sum(omega_fit))

    def _huber_grad(b_vec: np.ndarray, delta_h: float) -> np.ndarray:
        rv = y_fit - (phi_fit @ b_vec)
        return -(phi_fit.T @ (omega_fit * np.clip(rv, -delta_h, delta_h))) + pen_diag * b_vec

    def _huber_exact_linesearch(
        b_cur: np.ndarray,
        m_bcur: np.ndarray,
        b_irls: np.ndarray,
        delta_h: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        d_vec = b_irls - b_cur
        dm = phi_fit @ d_vec
        r0 = y_fit - m_bcur
        pd_b = float(np.dot(pen_diag * b_cur, d_vec))
        pd_d = float(np.dot(pen_diag * d_vec, d_vec))

        def _dphi(t_val: float) -> float:
            rt = r0 - t_val * dm
            return -float(np.dot(dm, omega_fit * np.clip(rt, -delta_h, delta_h))) + (pd_b + t_val * pd_d)

        g0 = _dphi(0.0)
        if not (g0 < 0.0 and math.isfinite(g0)):
            return b_irls, phi_fit @ b_irls
        g1 = _dphi(1.0)
        if abs(g1) <= 1e-13 * max(1.0, abs(g0)):
            return b_irls, phi_fit @ b_irls
        if g1 > 0.0:
            t_lo, t_hi = 0.0, 1.0
        else:
            t_lo, t_hi = 1.0, 2.0
            while t_hi < 1e9:
                gt = _dphi(t_hi)
                if not math.isfinite(gt) or gt >= 0.0:
                    break
                t_lo = t_hi
                t_hi *= 2.0
            if _dphi(t_hi) < 0.0:
                b_out = b_cur + t_hi * d_vec
                return b_out, m_bcur + t_hi * dm
        for _ in range(44):
            t_mid = 0.5 * (t_lo + t_hi)
            gm = _dphi(t_mid)
            if abs(gm) <= 1e-13 * max(1.0, abs(g0)) or (t_hi - t_lo) <= 1e-12 * max(1.0, t_mid):
                t_lo = t_hi = t_mid
                break
            if gm < 0.0:
                t_lo = t_mid
            else:
                t_hi = t_mid
        t_opt = 0.5 * (t_lo + t_hi)
        b_out = b_cur + t_opt * d_vec
        return b_out, m_bcur + t_opt * dm

    irls_converged = False
    sig_final = sig_r
    for it_irls in range(120):
        r_cur = y_fit - m_cur
        if it_irls < 10:
            r_med = float(np.median(r_cur))
            sig_r = max(1.4826 * float(np.median(np.abs(r_cur - r_med))), 1e-4)
        delta_h = c_huber * sig_r
        W_cur = omega_fit * np.minimum(1.0, delta_h / np.maximum(np.abs(r_cur), 1e-12))
        wp = phi_fit * W_cur[:, None]
        G_mat = phi_fit.T @ wp
        G_mat[np.arange(k_sp), np.arange(k_sp)] += pen_diag
        rhs = wp.T @ y_fit
        try:
            beta_try = np.linalg.solve(G_mat, rhs)
        except np.linalg.LinAlgError:
            beta_try = np.linalg.lstsq(G_mat, rhs, rcond=None)[0]
        if not np.all(np.isfinite(beta_try)):
            break
        if it_irls >= 10:
            beta_next, m_next = _huber_exact_linesearch(beta_ns, m_cur, beta_try, delta_h)
        else:
            beta_next = beta_try
            m_next = phi_fit @ beta_next
        if not np.all(np.isfinite(m_next)):
            break
        step_diff = float(np.max(np.abs(m_next - m_cur)))
        beta_ns = beta_next
        m_cur = m_next
        sig_final = sig_r
        if it_irls >= 10:
            g_inf = float(np.max(np.abs(_huber_grad(beta_ns, delta_h))))
            g_tol = 1e-9 * max(1.0, sum_omega * delta_h)
            if step_diff < 1e-9 and g_inf <= g_tol:
                irls_converged = True
                break
        elif step_diff < 1e-10:
            g_inf = float(np.max(np.abs(_huber_grad(beta_ns, delta_h))))
            if g_inf <= 1e-9 * max(1.0, sum_omega * delta_h):
                irls_converged = True
                break

    if not irls_converged:
        # Globally convergent BFGS with exact convex 1D line search on the fixed-scale penalized Huber
        # objective (resolves severe bimodal/tiny-MAD 3D+ spline ill-conditioning in ~15-30 iterations).
        delta_fb = c_huber * sig_r
        sig_final = sig_r
        b_cur = beta_ns.copy()
        if not np.all(np.isfinite(b_cur)):
            b_cur = np.zeros(k_sp, dtype=np.float64)
        m_cur = phi_fit @ b_cur
        g_cur = _huber_grad(b_cur, delta_fb)
        eye_k = np.eye(k_sp, dtype=np.float64)
        h_inv = eye_k.copy()
        g_tol_fb = 1e-10 * max(1.0, sum_omega * delta_fb)

        def _huber_ls_dir(b_v: np.ndarray, m_v: np.ndarray, d_v: np.ndarray, dlt: float) -> tuple[np.ndarray, np.ndarray]:
            dm = phi_fit @ d_v
            r0 = y_fit - m_v
            pd_b = float(np.dot(pen_diag * b_v, d_v))
            pd_d = float(np.dot(pen_diag * d_v, d_v))

            def _dphi_d(t_val: float) -> float:
                return -float(np.dot(dm, omega_fit * np.clip(r0 - t_val * dm, -dlt, dlt))) + (pd_b + t_val * pd_d)

            g0_d = _dphi_d(0.0)
            if not (g0_d < 0.0 and math.isfinite(g0_d)):
                return b_v, m_v
            t_lo, t_hi = 0.0, 1.0
            while t_hi < 1e9:
                gt = _dphi_d(t_hi)
                if not math.isfinite(gt) or gt >= 0.0:
                    break
                t_lo = t_hi
                t_hi *= 2.0
            if _dphi_d(t_hi) < 0.0:
                return b_v + t_hi * d_v, m_v + t_hi * dm
            for _ in range(52):
                t_mid = 0.5 * (t_lo + t_hi)
                gm = _dphi_d(t_mid)
                if abs(gm) <= 1e-14 * max(1.0, abs(g0_d)) or (t_hi - t_lo) <= 1e-13 * max(1.0, t_mid):
                    t_lo = t_hi = t_mid
                    break
                if gm < 0.0:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            t_opt = 0.5 * (t_lo + t_hi)
            return b_v + t_opt * d_v, m_v + t_opt * dm

        for _ in range(150):
            if float(np.max(np.abs(g_cur))) <= g_tol_fb:
                break
            d_bfgs = -(h_inv @ g_cur)
            if not (np.all(np.isfinite(d_bfgs)) and float(np.dot(g_cur, d_bfgs)) < 0.0):
                h_inv = eye_k.copy()
                d_bfgs = -g_cur
            b_next, m_next = _huber_ls_dir(b_cur, m_cur, d_bfgs, delta_fb)
            if not np.all(np.isfinite(b_next)):
                break
            g_next = _huber_grad(b_next, delta_fb)
            s_vec = b_next - b_cur
            y_vec = g_next - g_cur
            sy = float(np.dot(s_vec, y_vec))
            sn_yn = float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec))
            if sy > 1e-14 * sn_yn and math.isfinite(sy):
                rho_b = 1.0 / sy
                v_mat = eye_k - rho_b * np.outer(s_vec, y_vec)
                h_inv = v_mat @ h_inv @ v_mat.T + rho_b * np.outer(s_vec, s_vec)
            else:
                h_inv = eye_k.copy()
            b_cur, m_cur, g_cur = b_next, m_next, g_next
        if np.all(np.isfinite(b_cur)) and np.all(np.isfinite(m_cur)):
            beta_ns = b_cur
        else:
            W_cur = omega_fit.copy()
            wp = phi_fit * W_cur[:, None]
            G_mat = phi_fit.T @ wp
            G_mat[np.arange(k_sp), np.arange(k_sp)] += pen_diag
            beta_ns = np.linalg.lstsq(G_mat, wp.T @ y_fit, rcond=None)[0]
            m_cur = phi_fit @ beta_ns

    # Refresh final Huber IRLS weights at the converged beta_ns for frozen smoother consistency
    r_fin = y_fit - m_cur
    W_cur = omega_fit * np.minimum(1.0, (c_huber * sig_final) / np.maximum(np.abs(r_fin), 1e-12))

    m_eval = phi_eval @ beta_ns
    # Exact O(n * k_sp^2) frozen smoother S_spline = B_mat @ wp_fin.T (and composite
    # S_PAVA @ S_spline = B_eff @ wp_fin.T when trend_mode == "monotone" and not use_scalar_loc).
    wp_fin = phi_fit * W_cur[:, None]
    G_fin = phi_fit.T @ wp_fin
    G_fin[np.arange(k_sp), np.arange(k_sp)] += pen_diag
    try:
        A_inv = np.linalg.inv(G_fin)
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(G_fin)
    B_mat = phi_fit @ A_inv

    if (not use_scalar_loc) and trend_mode == "monotone":
        u_a, idx_first, inv_u = np.unique(a_fit_c, return_index=True, return_inverse=True)
        inv_u = inv_u.reshape(-1)
        w_u = np.bincount(inv_u, weights=W_cur, minlength=u_a.size).astype(np.float64)
        m_u = m_cur[idx_first]
        u_m, blk_u = _pava_nonincreasing_weighted_blocks(m_u, w_u)
        m_cur = u_m[inv_u]
        m_eval = np.interp(a_eval_c, u_a, u_m)
        blk_obs = blk_u[inv_u]
        n_pava_blks = int(blk_u[-1]) + 1 if blk_u.size > 0 else 1
        w_blk = np.maximum(np.bincount(blk_obs, weights=W_cur, minlength=n_pava_blks), 1e-300)
        B_eff = np.empty_like(B_mat)
        for col_k in range(k_sp):
            num_k = np.bincount(blk_obs, weights=W_cur * B_mat[:, col_k], minlength=n_pava_blks)
            B_eff[:, col_k] = (num_k / w_blk)[blk_obs]
    else:
        B_eff = B_mat

    sum_B = np.sum(B_eff, axis=0)
    sum_D = np.sum(wp_fin, axis=0)
    tr_CS = float(np.sum(wp_fin * B_eff)) - float(np.dot(sum_B, sum_D)) / float(n_fit)
    BtCB = (B_eff.T @ B_eff) - np.outer(sum_B, sum_B) / float(n_fit)
    DtD = phi_fit.T @ (phi_fit * (W_cur * W_cur)[:, None])
    tr_StCS = float(np.sum(BtCB * DtD))
    df_resid_tr = max(float(n_fit - 1) - 2.0 * tr_CS + tr_StCS, 1.0)

    if float(d0_cap) <= 0.0:
        prior_cl = np.exp(np.clip(m_eval, math.log(0.01), math.log(100.0)))
        return {
            "d0_global": 0.0,
            "d0_cl": np.zeros(C, dtype=np.float64),
            "prior_cl": prior_cl,
            "trend_cl": np.log(prior_cl),
            "fit_mask": fit_mask,
            "df_resid_tr": df_resid_tr,
            "k_sp": k_sp,
        }

    # Step 3: Detrended DF-debiased residuals e_c = y_c - m_hat(a_tilde_c)
    e_fit = y_fit - m_cur
    d0_min = 0.1
    d0_max = max(float(d0_cap), d0_min)

    if eb_robust and n_fit >= 30:
        p_lo, p_hi = winsor_tail_p
        q_lo = float(np.quantile(e_fit, p_lo))
        q_hi = float(np.quantile(e_fit, 1.0 - p_hi))
        e_win = np.clip(e_fit, q_lo, q_hi)
        e_bar_win = float(np.mean(e_win))
        v_win = float(np.sum((e_win - e_bar_win) ** 2)) / df_resid_tr

        # Group distinct df_c into at most 16 quantile-representative DF strata
        u_df, cnt_df = np.unique(df_fit, return_counts=True)
        if u_df.size <= 16:
            df_strata = u_df.astype(np.float64)
            pi_strata = cnt_df.astype(np.float64) / float(n_fit)
        else:
            df_sorted = np.sort(df_fit)
            df_bins = np.array_split(df_sorted, 16)
            df_strata = np.array([float(np.median(b)) for b in df_bins if b.size > 0], dtype=np.float64)
            pi_strata = np.array([float(b.size) / float(n_fit) for b in df_bins if b.size > 0], dtype=np.float64)

        m_min, v_min = _mix_log_f_winsor_moments(df_strata, pi_strata, d0_min, p_lo, p_hi)
        m_max, v_max = _mix_log_f_winsor_moments(df_strata, pi_strata, d0_max, p_lo, p_hi)
        if v_win <= v_max:
            d0_global = d0_max
            mu_mix = m_max
        elif v_win >= v_min:
            d0_global = d0_min
            mu_mix = m_min
        else:
            lo_l = math.log(d0_min)
            hi_l = math.log(d0_max)
            f_lo = v_min - v_win
            f_hi = v_max - v_win
            mu_mix = 0.5 * (m_min + m_max)
            for it_d in range(44):
                # Safeguarded secant-bisection (fast 7-10 iter convergence to < 1e-11)
                if it_d % 3 != 2 and (f_lo - f_hi) > 1e-15:
                    sec_l = lo_l + (hi_l - lo_l) * (f_lo / (f_lo - f_hi))
                    margin = 0.05 * (hi_l - lo_l)
                    if lo_l + margin < sec_l < hi_l - margin:
                        mid_l = sec_l
                    else:
                        mid_l = 0.5 * (lo_l + hi_l)
                else:
                    mid_l = 0.5 * (lo_l + hi_l)
                mid_d = math.exp(mid_l)
                m_mid, v_mid = _mix_log_f_winsor_moments(df_strata, pi_strata, mid_d, p_lo, p_hi)
                mu_mix = m_mid
                f_mid = v_mid - v_win
                if abs(f_mid) <= 1e-11 * max(1.0, abs(v_win)):
                    lo_l = hi_l = mid_l
                    break
                if f_mid > 0.0:
                    lo_l = mid_l
                    f_lo = f_mid
                else:
                    hi_l = mid_l
                    f_hi = f_mid
                if hi_l - lo_l <= 1e-10:
                    break
            d0_global = math.exp(0.5 * (lo_l + hi_l))
            if lo_l != hi_l:
                mu_mix, _ = _mix_log_f_winsor_moments(df_strata, pi_strata, d0_global, p_lo, p_hi)
        log_prior_cl = np.clip(m_eval + e_bar_win - mu_mix, math.log(0.01), math.log(100.0))
    else:
        e_bar = float(np.mean(e_fit))
        var_e = float(np.sum((e_fit - e_bar) ** 2)) / df_resid_tr
        exp_var = float(np.mean(_trigamma_np(half_df_fit)))
        delta_v = var_e - exp_var
        d0_global = _trigamma_inv_scalar(delta_v, d0_min=d0_min, d0_cap=d0_max)
        half_d0 = 0.5 * d0_global
        log_prior_cl = np.clip(
            m_eval + e_bar + float(_digamma_np(half_d0)) - math.log(half_d0),
            math.log(0.01),
            math.log(100.0),
        )

    prior_cl = np.exp(log_prior_cl)
    d0_cl = np.full(C, float(d0_global), dtype=np.float64)

    # Step 4: Upper-tail hyper-variable cluster clipping (Spec 07.2 Sec. 4)
    if eb_robust and d0_global > 0.0:
        has_df = np.isfinite(s2_cl_raw) & (s2_cl_raw > 0.0) & np.isfinite(cl_df_resid) & (cl_df_resid >= 1.0)
        if np.any(has_df):
            ratio = s2_cl_raw[has_df] / np.maximum(prior_cl[has_df], 1e-12)
            p_upper = np.asarray(_f_sf_special(ratio, cl_df_resid[has_df], d0_global), dtype=np.float64)
            idx_df = np.flatnonzero(has_df)
            hard_clip = np.isfinite(p_upper) & (p_upper < 1e-4) & (s2_cl_raw[has_df] > prior_cl[has_df])
            att = np.where(
                hard_clip,
                0.0,
                np.where(np.isfinite(p_upper), np.clip(p_upper / 0.05, 0.0, 1.0), 1.0),
            )
            d0_cl[idx_df] = d0_global * att

    return {
        "d0_global": float(d0_global),
        "d0_cl": d0_cl,
        "prior_cl": prior_cl,
        "trend_cl": log_prior_cl,
        "fit_mask": fit_mask,
        "df_resid_tr": float(df_resid_tr),
        "k_sp": int(k_sp),
    }


def run_splicing_ql_cm_de(
    k_inc: np.ndarray,
    n_tot: np.ndarray | None,
    X: np.ndarray,
    contrast: np.ndarray,
    cluster_ids: np.ndarray | list[str] | None = None,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    gene_ids: np.ndarray | list[str] | None = None,
    lib_sizes: np.ndarray | None = None,
    case_mask: np.ndarray | None = None,
    ctrl_mask: np.ndarray | None = None,
    alpha_fdr: float = 0.05,
    eb_robust: bool = True,
    abundance_trend: bool = True,
    trend_mode: str = "natural_spline",
    robust_hc2: bool = True,
    allow_underdispersion: bool = False,
    underdisp_floor: float = 0.2,
    d0_cap: float = 50.0,
    max_iter: int = 50,
    tol: float = 1e-11,
    backend: str = "auto",
    n_threads: int = 0,
    stage_r_method: str = "generic",
    ihw_covariate: np.ndarray | None = None,
    exact_perm: bool = False,
    return_donor_evidence: bool = False,
    max_perms: int = 131072,
    perm_seed: int = 0,
    feature_ids: np.ndarray | list[str] | None = None,
    donor_ids: np.ndarray | list[str] | None = None,
) -> dict[str, object]:
    """QuickMAFFS v3.0 Cluster-Intrinsic Quasi-Multinomial CR2 Splicing Engine (QL-CM-CR2).

    Fits a cluster-joint Conditional-NB / Quasi-Multinomial profile LRT on the closed simplex
    across full & null recession faces per splicing cluster (strictly GL(F)-invariant),
    pooling quasi-dispersion across all ``J_c`` junctions on exact active residual df,
    guarded by cluster-pooled null-weight HC2 (unclustered, eliminating single-junction
    ``J_c >= 3`` df collapse) or Bell-McCaffrey CR2 + ``matrix_eb_cr2`` (donor-clustered),
    Pillar A active-support replicate quasi-dispersion across all junctions (including
    contrast-separated ``0``-in-WT junctions), and Pillar B discrete conditional overdispersed
    Beta-Binomial tail calibration ``p_BB-cond`` (replacing heuristic ``s_min`` cutoffs).

    Strict ``ihw_covariate`` Ancillarity & Zero-Circularity Contract (Receipt 03 Prop. 03.1):
        When ``ihw_covariate`` is ``None`` (default), cluster-atomic cross-fitted IHW uses
        strictly label-blind pooled baseline usage ``1 - pi_null_emp``. Any user-supplied
        ``ihw_covariate`` must be strictly null-ancillary (never supply contrast outputs such
        as ``|delta_psi|``, ``|t_stat|``, ``s_min``, or ``p_raw``, and never pass benchmark
        evaluation labels such as cryptic 3'SS ground-truth annotations when scoring enrichment).

    Set ``return_donor_evidence=True`` or ``exact_perm=True`` to expose a unified
    ``DonorEvidence`` tensor (and optional exact two-arm permutation / sign-flip calibration)
    ready for Layer 2 ``generate_splicing_feature_receipt`` / ``generate_feature_receipt``.
    Zero SciPy.
    """
    from ..ql_deviance import _as_real_array, _smyth_eb_robust

    K_raw = _as_real_array(k_inc, "k_inc")
    N_raw = _as_real_array(n_tot, "n_tot") if n_tot is not None else None
    X_arr = _as_real_array(X, "X")
    c_arr = _as_real_array(contrast, "contrast").reshape(-1)

    if K_raw.ndim != 2:
        raise ValueError(f"k_inc must be 2D (E, N), got shape {K_raw.shape}.")
    if N_raw is not None and (N_raw.ndim != 2 or N_raw.shape != K_raw.shape):
        raise ValueError(f"k_inc {K_raw.shape} and n_tot {N_raw.shape} must be matching 2D (E, N) arrays.")
    if X_arr.ndim != 2:
        raise ValueError(f"Design matrix X must be 2D, got shape {X_arr.shape}.")
    E, N = K_raw.shape
    F = X_arr.shape[1]
    if N < 2 or F < 1:
        raise ValueError(f"run_splicing_ql_cm_de requires N >= 2 and F >= 1, got N={N}, F={F}.")
    if X_arr.shape != (N, F) or c_arr.shape != (F,):
        raise ValueError(f"Design matrix X {X_arr.shape} or contrast {c_arr.shape} incompatible with N={N}, F={F}.")
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(c_arr)):
        raise ValueError("Design matrix X and contrast must be finite.")
    if not np.any(c_arr != 0.0):
        raise ValueError("Contrast vector must be nonzero.")
    if backend not in ("auto", "native", "python", "numpy"):
        raise ValueError(f"backend must be one of 'auto', 'native', 'python', 'numpy', got {backend!r}.")
    if isinstance(alpha_fdr, (bool, np.bool_)) or not (0.0 < float(alpha_fdr) < 1.0):
        raise ValueError(f"alpha_fdr must be in (0, 1), got {alpha_fdr!r}.")
    if isinstance(d0_cap, (bool, np.bool_)) or not (math.isfinite(float(d0_cap)) and float(d0_cap) >= 0.0):
        raise ValueError(f"d0_cap must be a finite non-negative float, got {d0_cap!r}.")
    if isinstance(underdisp_floor, (bool, np.bool_)) or not (0.0 < float(underdisp_floor) <= 1.0):
        raise ValueError(f"underdisp_floor must be in (0, 1], got {underdisp_floor!r}.")
    _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    if isinstance(max_iter, (bool, np.bool_)) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
    if isinstance(tol, (bool, np.bool_)) or not (math.isfinite(float(tol)) and float(tol) > 0.0):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
    if trend_mode not in ("natural_spline", "monotone"):
        raise ValueError(f"trend_mode must be 'natural_spline' or 'monotone', got {trend_mode!r}.")

    lib_arr: np.ndarray
    if lib_sizes is not None:
        lib_arr = _as_real_array(lib_sizes, "lib_sizes").reshape(-1)
        if lib_arr.shape != (N,) or not np.all(np.isfinite(lib_arr)) or np.any(lib_arr <= 0.0):
            raise ValueError(f"lib_sizes must be a positive finite 1D array of length N={N}.")
    else:
        lib_arr = np.maximum(
            np.sum(np.where(np.isfinite(K_raw) & (K_raw > 0.0), K_raw, 0.0), axis=0),
            1.0,
        )

    grp_inv: np.ndarray | None = None
    k_groups = 1
    if groups is not None:
        grp_clean = _validate_unit_ids(groups, "groups")
        if grp_clean.ndim != 1 or grp_clean.shape[0] != N:
            raise ValueError(f"groups must be 1D of length N={N}, got shape {grp_clean.shape}.")
        _, grp_inv = np.unique(grp_clean, return_inverse=True)
        grp_inv = grp_inv.astype(np.int64)
        k_groups = int(np.max(grp_inv)) + 1

    cl_ids: np.ndarray | None = None
    n_sample_clusters = 0
    if clusters is not None:
        cl_clean = _validate_unit_ids(clusters, "clusters")
        if cl_clean.ndim != 1 or cl_clean.shape[0] != N:
            raise ValueError(f"clusters must be 1D of length N={N}, got shape {cl_clean.shape}.")
        _, cl_inv = np.unique(cl_clean, return_inverse=True)
        cl_ids = cl_inv.astype(np.int32)
        n_sample_clusters = int(np.max(cl_ids)) + 1
        if n_sample_clusters < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")

    eff_sp_ids = cluster_ids if cluster_ids is not None else gene_ids
    if eff_sp_ids is None and N_raw is None:
        raise ValueError("run_splicing_ql_cm_de requires cluster_ids (or gene_ids) when n_tot is None.")

    # Empty event matrix fast path
    if E == 0:
        if ihw_covariate is not None:
            _validate_splicing_ihw_covariate(
                ihw_covariate, 0, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), K_raw,
                N_raw if N_raw is not None else np.zeros((0, N), dtype=np.float64),
            )
        empty_f = np.zeros(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_ihw = {
            "q_ihw": empty_f.copy(),
            "weights": empty_f.copy(),
            "rejected": empty_b.copy(),
            "p_weighted": empty_f.copy(),
            "bin_ids": np.zeros(0, dtype=np.int64),
            "n_bins": 1,
            "alpha": float(alpha_fdr),
            "used_fallback": True,
        }
        stage_r_ids_e = gene_ids if gene_ids is not None else cluster_ids
        stage_r_empty = (
            stage_r_gene_dtu(empty_f, gene_ids=stage_r_ids_e, alpha=float(alpha_fdr), method=stage_r_method)
            if stage_r_ids_e is not None
            else None
        )
        return {
            "delta_logit": empty_f.copy(),
            "lfc_logit": empty_f.copy(),
            "se_logit": empty_f.copy(),
            "delta_psi": empty_f.copy(),
            "dpsi": empty_f.copy(),
            "psi_ctrl": empty_f.copy(),
            "psi_case": empty_f.copy(),
            "t_stat": empty_f.copy(),
            "f_stat": empty_f.copy(),
            "delta_deviance": empty_f.copy(),
            "df_eff": empty_f.copy(),
            "df_resid": empty_f.copy(),
            "df_prior": empty_f.copy(),
            "s2_ql_raw": empty_f.copy(),
            "s2_ql_post": empty_f.copy(),
            "w_null": empty_f.copy(),
            "phi_trend": np.zeros((0, k_groups), dtype=np.float64),
            "r_hc2": empty_f.copy(),
            "df_hc2_null": empty_f.copy(),
            "bf_w": empty_f.copy(),
            "p_bb_cond": empty_f.copy(),
            "p_raw": empty_f.copy(),
            "q_bh": empty_f.copy(),
            "p_comp": empty_f.copy(),
            "q_comp": empty_f.copy(),
            "q_ihw": empty_f.copy(),
            "ihw": empty_ihw,
            "primary_driver_mask": empty_b.copy(),
            "p_primary": empty_f.copy(),
            "q_primary": empty_f.copy(),
            "sig_primary": empty_b.copy(),
            "q_primary_ihw": empty_f.copy(),
            "sig_primary_ihw": empty_b.copy(),
            "lib_lfc": empty_f.copy(),
            "lib_p_raw": empty_f.copy(),
            "p_cluster": empty_f.copy(),
            "q_cluster": empty_f.copy(),
            "testable": empty_b.copy(),
            "valid_event": empty_b.copy(),
            "is_contrast_sep": empty_b.copy(),
            "has_boundary": empty_b.copy(),
            "p_emp_null": empty_f.copy(),
            "q_emp_null": empty_f.copy(),
            "empirical_null": efron_empirical_null(empty_f, empty_f, testable=empty_b),
            "stageR": stage_r_empty,
            "stage_r": stage_r_empty,
            "aberrant_drivers": None,
            "donor_evidence": None,
            "method": "ql_cm",
            "fit": {
                "beta": np.zeros((0, F), dtype=np.float64),
                "converged": empty_b.copy(),
                "testable": empty_b.copy(),
                "valid_event": empty_b.copy(),
                "d0_global": 0.0,
            },
        }

    # --- Step 1: Vectorized Partition into Splicing Clusters & Simplex Total Validation ---
    if eff_sp_ids is not None:
        uniq_sp, sp_inv = _fast_factor_ids(eff_sp_ids, "cluster_ids")
        if sp_inv.shape[0] != E:
            raise ValueError(f"cluster_ids/gene_ids length {sp_inv.shape[0]} != E={E}.")
        C_sp = int(len(uniq_sp))
        ord_sp = np.argsort(sp_inv, kind="mergesort")
        sp_sorted = sp_inv[ord_sp]
        cl_starts = np.concatenate([[0], np.flatnonzero(np.diff(sp_sorted)) + 1])
        cl_ends = np.concatenate([cl_starts[1:], [E]])
    else:
        # No cluster_ids: each row e is a standalone binary J=2 cluster (k_e, n_e - k_e)
        C_sp = E
        sp_inv = np.arange(E, dtype=np.int64)
        uniq_sp = np.arange(E, dtype=np.int64)
        ord_sp = np.arange(E, dtype=np.int64)
        cl_starts = np.arange(E, dtype=np.int64)
        cl_ends = cl_starts + 1

    if N_raw is not None:
        row_ok = np.all(
            np.isfinite(K_raw) & np.isfinite(N_raw) & (N_raw >= 0.0) & (K_raw >= 0.0) & (K_raw <= N_raw),
            axis=1,
        )
    else:
        row_ok = np.all(np.isfinite(K_raw) & (K_raw >= 0.0), axis=1)

    K_ord = K_raw[ord_sp]
    row_ok_ord = row_ok[ord_sp]
    cl_lens = cl_ends - cl_starts
    cl_all_ok = np.minimum.reduceat(row_ok_ord.astype(np.int8), cl_starts) > 0
    cl_any_ok = np.maximum.reduceat(row_ok_ord.astype(np.int8), cl_starts) > 0

    K_safe_ord = np.where(row_ok_ord[:, None], K_ord, 0.0)
    sum_k_cl = np.add.reduceat(K_safe_ord, cl_starts, axis=0)

    # Validate simplex totals N_{c,i} and identify clusters needing a residual complement category
    N_cl_all = sum_k_cl.copy()
    cl_has_resid = np.zeros(C_sp, dtype=bool)
    if N_raw is not None:
        N_ord = N_raw[ord_sp]
        N_min_in = np.where(row_ok_ord[:, None], N_ord, np.inf)
        N_max_in = np.where(row_ok_ord[:, None], N_ord, -np.inf)
        n_min_cl = np.minimum.reduceat(N_min_in, cl_starts, axis=0)
        n_max_cl = np.maximum.reduceat(N_max_in, cl_starts, axis=0)
        ok_n_cl = cl_any_ok & np.all(np.isfinite(n_min_cl) & np.isfinite(n_max_cl), axis=1)
        consistent_n = ok_n_cl & np.all((n_max_cl - n_min_cl) <= 1e-6 * np.maximum(n_max_cl, 1.0), axis=1)
        sum_le_n = ok_n_cl & np.all(sum_k_cl <= n_max_cl + 1e-6 * np.maximum(n_max_cl, 1.0), axis=1)
        n_valid_rows_cl = np.add.reduceat(row_ok_ord.astype(np.int64), cl_starts)
        simplex_ok = consistent_n & sum_le_n
        single_ok = (n_valid_rows_cl == 1) & ok_n_cl
        bad_simplex = cl_any_ok & (~simplex_ok) & (~single_ok)
        if np.any(bad_simplex) and cluster_ids is not None:
            bad_ci = int(np.flatnonzero(bad_simplex)[0])
            raise ValueError(
                f"Cluster {uniq_sp[bad_ci]!r} violates simplex totals (sum(k_inc) > n_tot or "
                "inconsistent n_tot across junctions in the same cluster)."
            )
        use_nmax = simplex_ok | single_ok
        if np.any(use_nmax):
            N_cl_all[use_nmax] = n_max_cl[use_nmax]
            gap_max = np.max(np.maximum(N_cl_all[use_nmax] - sum_k_cl[use_nmax], 0.0), axis=1)
            cl_has_resid[use_nmax] = gap_max > 1e-6
        del N_ord, N_min_in, N_max_in

    N_eff_row = np.zeros((E, N), dtype=np.float64)
    if np.any(row_ok):
        N_eff_row[row_ok] = N_cl_all[sp_inv[row_ok]]

    # Filter active rows & active samples cleanly (vectorized for pure simplex, exact fallback for residual/filtered)
    cov_bool = cl_any_ok[:, None] & (N_cl_all > 0.0)
    n_cov_cl = np.sum(cov_bool, axis=1)
    k_row_sum_ord = np.sum(K_safe_ord, axis=1)
    del K_safe_ord
    row_act_ord = row_ok_ord & (k_row_sum_ord > 0.0)
    n_act_rows_cl = np.add.reduceat(row_act_ord.astype(np.int64), cl_starts)
    resid_gap_all = np.maximum(N_cl_all - sum_k_cl, 0.0)
    resid_act_cl = cl_has_resid & (np.sum(np.where(cov_bool, resid_gap_all, 0.0), axis=1) > 0.0)
    n_cats_cl = n_act_rows_cl + resid_act_cl.astype(np.int64)
    cl_keep = cl_any_ok & (n_cov_cl >= 2) & (n_cats_cl >= 2)
    keep_cis = np.flatnonzero(cl_keep)

    # Restrict sample cluster IDs strictly to covered samples (exact row-deletion invariance!)
    if cl_ids is not None and keep_cis.size > 0:
        any_cov_s = np.any(cov_bool[keep_cis], axis=0)
        if np.any(any_cov_s):
            uniq_cov_cl, inv_cov_cl = np.unique(cl_ids[any_cov_s], return_inverse=True)
            if uniq_cov_cl.size >= 2:
                if donor_ids is not None and len(donor_ids) >= n_sample_clusters:
                    donor_ids = [donor_ids[int(u)] for u in uniq_cov_cl]
                cl_ids_eff = np.full(N, -1, dtype=np.int32)
                cl_ids_eff[any_cov_s] = inv_cov_cl.astype(np.int32)
                cl_ids = cl_ids_eff
                n_sample_clusters = int(uniq_cov_cl.size)

    # Group kept clusters by identical active-sample coverage pattern (vectorized bit-packing)
    cov_keep = cov_bool[keep_cis]
    if keep_cis.size > 0:
        packed_cov = np.packbits(cov_keep, axis=1)
        if packed_cov.shape[1] <= 8:
            # Fast 64-bit integer key grouping
            pad_w = 8 - packed_cov.shape[1]
            if pad_w > 0:
                packed_pad = np.pad(packed_cov, ((0, 0), (0, pad_w)), mode="constant")
            else:
                packed_pad = np.ascontiguousarray(packed_cov)
            keys_u64 = packed_pad.view(np.uint64).ravel()
            ord_cov = np.argsort(keys_u64, kind="mergesort")
            ks_sorted = keys_u64[ord_cov]
            splits_cov = np.concatenate([np.zeros(1, dtype=np.int64), np.flatnonzero(np.diff(ks_sorted)) + 1, np.array([keep_cis.size], dtype=np.int64)])
            cov_groups = [keep_cis[ord_cov[int(splits_cov[i]) : int(splits_cov[i + 1])]] for i in range(splits_cov.size - 1)]
        else:
            by_cov: dict[bytes, list[int]] = {}
            for loc_i in range(keep_cis.size):
                by_cov.setdefault(packed_cov[loc_i].tobytes(), []).append(int(keep_cis[loc_i]))
            cov_groups = [np.asarray(v, dtype=np.int64) for v in by_cov.values()]
    else:
        cov_groups = []

    need_sample_scores = bool(return_donor_evidence or exact_perm)
    any_cov_null_cm = np.any(cov_bool[keep_cis], axis=0) if keep_cis.size > 0 else np.any(cov_bool, axis=0)
    cols_g_cm = np.flatnonzero(any_cov_null_cm)
    basis_g_cm = (
        _build_covered_nested_basis(X_arr, c_arr, cols_g_cm, allow_saturated=True)
        if (need_sample_scores and cols_g_cm.size >= 2)
        else None
    )
    pos_in_g_cm = np.full(N, -1, dtype=np.int64)
    if cols_g_cm.size > 0:
        pos_in_g_cm[cols_g_cm] = np.arange(cols_g_cm.size, dtype=np.int64)

    blocks: list[dict[str, object]] = []
    null_blocks_cm: list[dict[str, object]] = []
    valid_event = np.zeros(E, dtype=bool)
    valid_cl = np.zeros(C_sp, dtype=bool)
    valid_null_ev = np.zeros(E, dtype=bool)
    valid_null_cl = np.zeros(C_sp, dtype=bool)
    cl_n_cats_null = np.zeros(C_sp, dtype=np.int64)
    alpha_c_ev = np.full(E, np.nan, dtype=np.float64)
    cl_sample_df = np.zeros(C_sp, dtype=np.float64)
    cl_n_cats = np.zeros(C_sp, dtype=np.int64)
    has_binary_ev = np.zeros(E, dtype=bool)
    s0_arm_ev = np.zeros(E, dtype=np.float64)
    s1_arm_ev = np.zeros(E, dtype=np.float64)
    n0_arm_ev = np.zeros(E, dtype=np.float64)
    n1_arm_ev = np.zeros(E, dtype=np.float64)

    for cl_idx_blk in cov_groups:
        cols_c = np.flatnonzero(cov_bool[cl_idx_blk[0]])
        basis = _build_covered_nested_basis(X_arr, c_arr, cols_c)
        if basis is None and not (need_sample_scores and basis_g_cm is not None):
            continue
        m_c = int(cols_c.size)
        n_cl_blk = int(cl_idx_blk.size)

        n_act_blk = n_act_rows_cl[cl_idx_blk]
        resid_blk = resid_act_cl[cl_idx_blk]
        j_eff_blk = n_act_blk + resid_blk.astype(np.int64)
        offsets = np.zeros(n_cl_blk + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(j_eff_blk)
        total_rows_blk = int(offsets[-1])

        N_blk = np.ascontiguousarray(N_cl_all[np.ix_(cl_idx_blk, cols_c)], dtype=np.float64)
        is_pure_j2_blk = (n_act_blk == 2) & (~resid_blk)

        # Pure vectorized packing when all rows in this block are active and no residual complement exists
        all_rows_active_blk = bool(np.all((n_act_blk == cl_lens[cl_idx_blk]) & (~resid_blk)))
        if all_rows_active_blk:
            s_a = cl_starts[cl_idx_blk]
            pos_in_ord = (
                np.repeat(s_a, j_eff_blk)
                + np.arange(total_rows_blk, dtype=np.int64)
                - np.repeat(offsets[:-1], j_eff_blk)
            )
            ev_map = ord_sp[pos_in_ord]
            Y_blk = np.ascontiguousarray(K_ord[np.ix_(pos_in_ord, cols_c)], dtype=np.float64)
        else:
            Y_blk = np.empty((total_rows_blk, m_c), dtype=np.float64)
            ev_map = np.full(total_rows_blk, -1, dtype=np.int64)
            for b_i in range(n_cl_blk):
                ci = int(cl_idx_blk[b_i])
                s0, s1 = int(cl_starts[ci]), int(cl_ends[ci])
                loc_act = np.flatnonzero(row_act_ord[s0:s1]) + s0
                r_start = int(offsets[b_i])
                r_end_real = r_start + int(loc_act.size)
                Y_blk[r_start:r_end_real] = K_ord[np.ix_(loc_act, cols_c)]
                ev_map[r_start:r_end_real] = ord_sp[loc_act]
                if resid_blk[b_i]:
                    Y_blk[r_end_real] = resid_gap_all[ci, cols_c]

        real_pos_b = np.flatnonzero(ev_map >= 0)
        real_ev_b = ev_map[real_pos_b]

        # Strictly arm-blind restricted-null block (independent of full-contrast estimability!)
        if need_sample_scores and basis_g_cm is not None:
            loc_c = pos_in_g_cm[cols_c]
            q_null_g_cm = basis_g_cm["Q_null"]
            if q_null_g_cm.shape[1] == 0:
                q_null_c = np.zeros((m_c, 0), dtype=np.float64)
            elif q_null_g_cm.shape[1] == 1:
                v_m = q_null_g_cm[loc_c, 0]
                s_m0 = float(np.linalg.norm(v_m))
                tol_null_m = max(q_null_g_cm.shape) * 1e-12
                if s_m0 > 100.0 * tol_null_m:
                    q_null_c = np.ascontiguousarray((v_m / s_m0)[:, None], dtype=np.float64)
                elif s_m0 < 0.01 * tol_null_m:
                    q_null_c = np.zeros((m_c, 0), dtype=np.float64)
                else:
                    M_c = q_null_g_cm[loc_c, :]
                    u_m, s_m, _ = np.linalg.svd(M_c, full_matrices=False)
                    keep_m = s_m > tol_null_m
                    q_null_c = np.ascontiguousarray(u_m[:, keep_m], dtype=np.float64)
            else:
                M_c = q_null_g_cm[loc_c, :]
                u_m, s_m, _ = np.linalg.svd(M_c, full_matrices=False)
                # Threshold relative to ||Q_null_g||_2 == 1.0 (not local roundoff s_max_m ~ 1e-16)
                tol_null_m = max(q_null_g_cm.shape) * 1e-12
                keep_m = s_m > tol_null_m
                q_null_c = np.ascontiguousarray(u_m[:, keep_m], dtype=np.float64)
            valid_null_cl[cl_idx_blk] = True
            valid_null_ev[real_ev_b] = True
            cl_n_cats_null[cl_idx_blk] = j_eff_blk
            null_blocks_cm.append(
                {
                    "cols": cols_c,
                    "loc_c": loc_c,
                    "Q_null_c": q_null_c,
                    "Y_blk": Y_blk,
                    "N_blk": N_blk,
                    "offsets": offsets,
                    "ev_map": ev_map,
                    "cl_idx": cl_idx_blk,
                    "j_eff": j_eff_blk,
                }
            )

        if basis is None:
            continue
        rk_c = int(basis["rank"])
        alpha_c = float(basis["alpha_c"])

        valid_cl[cl_idx_blk] = True
        cl_sample_df[cl_idx_blk] = float(max(m_c - rk_c, 0))
        cl_n_cats[cl_idx_blk] = j_eff_blk

        valid_event[real_ev_b] = True
        alpha_c_ev[real_ev_b] = alpha_c

        # Strictly GL(F)-invariant binary / stratified-binary arm detection for Pillar B
        arm_flag_b = _detect_binary_contrast_arms(basis["Q_full"], basis["Q_null"])
        if arm_flag_b is not None:
            has_binary_ev[real_ev_b] = True
            cl_of_row_blk = np.repeat(np.arange(n_cl_blk, dtype=np.int64), j_eff_blk)
            a0_m = arm_flag_b == 0
            a1_m = arm_flag_b == 1
            K_r = Y_blk[real_pos_b]
            N_r = N_blk[cl_of_row_blk[real_pos_b]]
            s0_arm_ev[real_ev_b] = np.sum(K_r[:, a0_m], axis=1)
            s1_arm_ev[real_ev_b] = np.sum(K_r[:, a1_m], axis=1)
            n0_arm_ev[real_ev_b] = np.sum(N_r[:, a0_m], axis=1)
            n1_arm_ev[real_ev_b] = np.sum(N_r[:, a1_m], axis=1)

        cl_sub_c = cl_ids[cols_c] if cl_ids is not None else None
        blocks.append(
            {
                "cols": cols_c,
                "basis": basis,
                "Y_blk": Y_blk,
                "N_blk": N_blk,
                "offsets": offsets,
                "ev_map": ev_map,
                "cl_idx": cl_idx_blk,
                "j_eff": j_eff_blk,
                "is_pure_j2": is_pure_j2_blk,
                "cl_sub": cl_sub_c,
                "arm_flag": arm_flag_b,
            }
        )

    del K_ord

    # Resolve worker pool size for small partial-coverage blocks (n_cl_blk < 32),
    # which run single-threaded inside native C++ (eff_threads = 1) and release the GIL.
    _nt_req = int(n_threads)
    if backend in ("python", "numpy"):
        _blk_workers = 1
    elif _nt_req > 0:
        _blk_workers = _nt_req
    else:
        _omp_s = os.environ.get("OMP_NUM_THREADS", "").strip()
        _blk_workers = int(_omp_s) if (_omp_s.isdigit() and int(_omp_s) > 0) else max(int(os.cpu_count() or 1), 1)

    def _chunk_blocks(blks_in: list[dict[str, object]], n_w: int) -> list[list[dict[str, object]]]:
        n_chunks = min(max(n_w * 4, 1), len(blks_in))
        step = (len(blks_in) + n_chunks - 1) // n_chunks
        return [blks_in[i : i + step] for i in range(0, len(blks_in), step)]

    # --- Step 2: Pass 1 (Exact Cluster-Joint Multinomial, phi=0) -> Exact Unbiased Trended NB Dispersion ---
    cl_v0_mean = np.full(C_sp, np.nan, dtype=np.float64)
    x_info_cl = np.full(C_sp, np.nan, dtype=np.float64)
    phi_raw_pool = np.full(C_sp, np.nan, dtype=np.float64)
    phi_raw_grp = np.full((C_sp, k_groups), np.nan, dtype=np.float64)
    cl_conv_p1 = np.zeros(C_sp, dtype=bool)
    cl_has_bd_p1 = np.zeros(C_sp, dtype=bool)
    need_p1_pi = bool(cl_ids is None and robust_hc2)

    def _run_p1_one(blk: dict[str, object], n_th_call: int):
        cl_idx = blk["cl_idx"]
        cols = blk["cols"]
        basis = blk["basis"]
        n_cl_blk = int(cl_idx.size)
        phi_zero = np.zeros(n_cl_blk, dtype=np.float64)
        p1 = _splicing_ql_cm_dispatch(
            y_mat=blk["Y_blk"],
            n_cl_mat=blk["N_blk"],
            cl_offsets=blk["offsets"],
            q_full=basis["Q_full"],
            q_null=basis["Q_null"],
            phi_arr=phi_zero,
            sample_clusters=None,
            p_sample_clusters=0,
            max_iter=int(max_iter),
            tol=float(tol),
            compute_hc2=False,
            want_phi_moments=True,
            want_pi_full=True,
            want_gamma_full=False,
            backend=backend,
            n_threads=int(n_th_call),
        )
        g_cols = grp_inv[cols] if (grp_inv is not None and k_groups > 1) else None
        pe_pool, pe_grp = _solve_cm_exact_phi_blk(
            blk["N_blk"],
            blk["offsets"],
            p1["j_pi_full"],
            p1["cl_phi_num"],
            p1["cl_phi_den"],
            g_cols,
            k_groups,
        )
        if need_p1_pi:
            blk["p1_pi_full"] = p1["j_pi_full"]
        return cl_idx, p1["cl_conv"], p1["cl_has_bd"], p1["cl_v0_mean"], pe_pool, pe_grp

    def _apply_p1_res(res_tup) -> None:
        cl_idx, c_conv, c_bd, v0_b, pe_pool, pe_grp = res_tup
        cl_conv_p1[cl_idx] = c_conv
        cl_has_bd_p1[cl_idx] = c_bd
        cl_v0_mean[cl_idx] = v0_b
        x_info_cl[cl_idx] = np.log1p(np.maximum(np.where(np.isfinite(v0_b), v0_b, 0.0), 0.0))
        phi_raw_pool[cl_idx] = pe_pool
        if grp_inv is not None and k_groups > 1:
            phi_raw_grp[cl_idx] = pe_grp
        else:
            phi_raw_grp[cl_idx, 0] = pe_pool

    p1_big = [b for b in blocks if int(b["cl_idx"].size) >= 32]
    p1_small = [b for b in blocks if int(b["cl_idx"].size) < 32]
    for blk in p1_big:
        _apply_p1_res(_run_p1_one(blk, int(n_threads)))
    if _blk_workers > 1 and len(p1_small) >= 32:
        with ThreadPoolExecutor(max_workers=_blk_workers) as ex:
            futs = [ex.submit(lambda ch: [_run_p1_one(b, 1) for b in ch], ch) for ch in _chunk_blocks(p1_small, _blk_workers)]
            for fut in as_completed(futs):
                for item in fut.result():
                    _apply_p1_res(item)
    else:
        for blk in p1_small:
            _apply_p1_res(_run_p1_one(blk, int(n_threads)))

    def _fit_trended_phi_cl(x_all: np.ndarray, phi_raw_1d: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
        elig = base_mask & np.isfinite(x_all) & np.isfinite(phi_raw_1d)
        n_el = int(np.sum(elig))
        if n_el < 10:
            val = float(np.median(phi_raw_1d[elig])) if n_el > 0 else 0.0
            return np.full(C_sp, float(np.clip(val, 0.0, 20.0)), dtype=np.float64)
        xe = x_all[elig]
        pe = phi_raw_1d[elig]
        n_bins = min(10, max(1, n_el // 50))
        if n_bins <= 1:
            return np.full(C_sp, float(np.clip(np.median(pe), 0.0, 20.0)), dtype=np.float64)
        edges = np.quantile(xe, np.linspace(0.0, 1.0, n_bins + 1))
        knots_x: list[float] = []
        knots_p: list[float] = []
        for b in range(n_bins):
            mb = (xe >= edges[b]) & (xe <= edges[b + 1] if b == n_bins - 1 else xe < edges[b + 1])
            if int(np.sum(mb)) >= 5:
                knots_x.append(float(np.median(xe[mb])))
                knots_p.append(float(np.clip(np.median(pe[mb]), 0.0, 20.0)))
        if len(knots_x) < 2:
            return np.full(C_sp, float(np.clip(np.median(pe), 0.0, 20.0)), dtype=np.float64)
        kx = np.asarray(knots_x, dtype=np.float64)
        kp = np.asarray(knots_p, dtype=np.float64)
        ord_k = np.argsort(kx)
        x_eval = np.where(np.isfinite(x_all), x_all, float(np.median(xe)))
        return np.clip(np.interp(x_eval, kx[ord_k], kp[ord_k]), 0.0, 20.0)

    disp_base_cl = valid_cl & cl_conv_p1 & (~cl_has_bd_p1) & np.isfinite(cl_v0_mean) & (cl_v0_mean >= 0.5)
    if int(np.sum(disp_base_cl)) < 10:
        disp_base_cl = valid_cl & cl_conv_p1 & np.isfinite(cl_v0_mean)
    phi_trend_pool = _fit_trended_phi_cl(x_info_cl, phi_raw_pool, disp_base_cl)
    phi_trend_null_cl: np.ndarray | None = None
    sample_scores_ev = np.zeros((E, N), dtype=np.float64) if need_sample_scores else None
    sample_scores_signed_ev = np.zeros((E, N), dtype=np.float64) if need_sample_scores else None
    conv_null_ev = np.zeros(E, dtype=bool)
    if need_sample_scores and basis_g_cm is not None and null_blocks_cm:
        # Strictly arm-blind restricted-null dispersion & randomization scores computed solely on
        # `null_blocks_cm` (all kept coverage patterns, decoupled from full-contrast estimability).
        phi_raw_null = np.full(C_sp, np.nan, dtype=np.float64)
        cl_v0_null = np.full(C_sp, np.nan, dtype=np.float64)
        x_info_null_cl = np.full(C_sp, np.nan, dtype=np.float64)
        cl_conv_null_p1 = np.zeros(C_sp, dtype=bool)
        cl_has_bd_null_p1 = np.zeros(C_sp, dtype=bool)

        def _run_null_p1_one(nblk: dict[str, object], n_th_call: int):
            cl_idx_n = nblk["cl_idx"]
            p1n = _splicing_ql_cm_null_moments_dispatch(
                y_mat=nblk["Y_blk"],
                n_cl_mat=nblk["N_blk"],
                cl_offsets=nblk["offsets"],
                q_null=nblk["Q_null_c"],
                phi_arr=None,
                max_iter=int(max_iter),
                tol=float(tol),
                want_phi_moments=True,
                want_pi_null=True,
                want_sample_scores=False,
                backend=backend,
                n_threads=int(n_th_call),
            )
            pe_null, _ = _solve_cm_exact_phi_blk(
                nblk["N_blk"],
                nblk["offsets"],
                p1n["j_pi_null"],
                p1n["cl_phi_num"],
                p1n["cl_phi_den"],
                None,
                1,
            )
            return cl_idx_n, p1n["cl_conv"], p1n["cl_has_bd"], p1n["cl_v0_mean"], pe_null

        def _apply_null_p1_res(res_tup) -> None:
            cl_idx_n, c_conv, c_bd, v0_n, pe_null = res_tup
            cl_conv_null_p1[cl_idx_n] = c_conv
            cl_has_bd_null_p1[cl_idx_n] = c_bd
            cl_v0_null[cl_idx_n] = v0_n
            x_info_null_cl[cl_idx_n] = np.log1p(np.maximum(np.where(np.isfinite(v0_n), v0_n, 0.0), 0.0))
            phi_raw_null[cl_idx_n] = pe_null

        np1_big = [b for b in null_blocks_cm if int(b["cl_idx"].size) >= 32]
        np1_small = [b for b in null_blocks_cm if int(b["cl_idx"].size) < 32]
        for nblk in np1_big:
            _apply_null_p1_res(_run_null_p1_one(nblk, int(n_threads)))
        if _blk_workers > 1 and len(np1_small) >= 32:
            with ThreadPoolExecutor(max_workers=_blk_workers) as ex:
                futs = [ex.submit(lambda ch: [_run_null_p1_one(b, 1) for b in ch], ch) for ch in _chunk_blocks(np1_small, _blk_workers)]
                for fut in as_completed(futs):
                    for item in fut.result():
                        _apply_null_p1_res(item)
        else:
            for nblk in np1_small:
                _apply_null_p1_res(_run_null_p1_one(nblk, int(n_threads)))

        disp_base_null_cl = (
            valid_null_cl & cl_conv_null_p1 & (~cl_has_bd_null_p1) & np.isfinite(cl_v0_null) & (cl_v0_null >= 0.5)
        )
        if int(np.sum(disp_base_null_cl)) < 10:
            disp_base_null_cl = valid_null_cl & cl_conv_null_p1 & np.isfinite(cl_v0_null)
        phi_trend_null_cl = _fit_trended_phi_cl(x_info_null_cl, phi_raw_null, disp_base_null_cl)

        u_dir_g_cm = basis_g_cm["Q_full"][:, -1]

        def _run_null_p2_one(nblk: dict[str, object], n_th_call: int):
            cl_idx_n = nblk["cl_idx"]
            cols_n = nblk["cols"]
            loc_n = nblk["loc_c"]
            ev_map_n = nblk["ev_map"]
            real_pos_n = np.flatnonzero(ev_map_n >= 0)
            real_ev_n = ev_map_n[real_pos_n]
            p2_ex = _splicing_ql_cm_null_moments_dispatch(
                y_mat=nblk["Y_blk"],
                n_cl_mat=nblk["N_blk"],
                cl_offsets=nblk["offsets"],
                q_null=nblk["Q_null_c"],
                phi_arr=np.ascontiguousarray(phi_trend_null_cl[cl_idx_n], dtype=np.float64),
                max_iter=int(max_iter),
                tol=float(tol),
                want_phi_moments=False,
                want_pi_null=False,
                want_sample_scores=True,
                backend=backend,
                n_threads=int(n_th_call),
            )
            conv_rep_n = np.repeat(p2_ex["cl_conv"], nblk["j_eff"])
            sc_u_b = p2_ex["j_sample_scores"][real_pos_n] if p2_ex.get("j_sample_scores") is not None else None
            return real_ev_n, cols_n, loc_n, conv_rep_n[real_pos_n], sc_u_b

        def _apply_null_p2_res(res_tup) -> None:
            real_ev_n, cols_n, loc_n, conv_real_n, sc_u_b = res_tup
            conv_null_ev[real_ev_n] = conv_real_n
            if sc_u_b is not None:
                sample_scores_ev[np.ix_(real_ev_n, cols_n)] = sc_u_b
                sample_scores_signed_ev[np.ix_(real_ev_n, cols_n)] = sc_u_b * u_dir_g_cm[loc_n][None, :]

        for nblk in np1_big:
            _apply_null_p2_res(_run_null_p2_one(nblk, int(n_threads)))
        if _blk_workers > 1 and len(np1_small) >= 32:
            # Bounded in-flight chunks keep peak score-buffer RAM small on 250k+ junctions
            chunks_np2 = _chunk_blocks(np1_small, _blk_workers)
            with ThreadPoolExecutor(max_workers=_blk_workers) as ex:
                max_in_flight = max(_blk_workers * 2, 4)
                pending = []
                it_ch = iter(chunks_np2)
                for _ in range(min(max_in_flight, len(chunks_np2))):
                    pending.append(ex.submit(lambda ch: [_run_null_p2_one(b, 1) for b in ch], next(it_ch)))
                while pending:
                    done_f = next(as_completed(pending))
                    pending.remove(done_f)
                    for item in done_f.result():
                        _apply_null_p2_res(item)
                    try:
                        nxt_ch = next(it_ch)
                        pending.append(ex.submit(lambda ch: [_run_null_p2_one(b, 1) for b in ch], nxt_ch))
                    except StopIteration:
                        pass
        else:
            for nblk in np1_small:
                _apply_null_p2_res(_run_null_p2_one(nblk, int(n_threads)))
        null_blocks_cm.clear()
    elif need_sample_scores:
        phi_trend_null_cl = np.zeros(C_sp, dtype=np.float64)
    phi_trend_cl = np.empty((C_sp, k_groups), dtype=np.float64)
    if grp_inv is not None and k_groups > 1:
        for gk in range(k_groups):
            if int(np.sum(disp_base_cl & np.isfinite(phi_raw_grp[:, gk]))) >= 10:
                phi_trend_cl[:, gk] = _fit_trended_phi_cl(x_info_cl, phi_raw_grp[:, gk], disp_base_cl)
            else:
                phi_trend_cl[:, gk] = phi_trend_pool
    else:
        phi_trend_cl[:, 0] = phi_trend_pool

    # Cohort-level per-sample variance profile for heteroscedasticity-aware Bell-McCaffrey df
    # (strictly GL(F)-, permutation-, and sign-flip-invariant; near-identity when homoscedastic
    # or when group-specific phi_trend already absorbs arm heteroscedasticity).
    sample_var_scale_all: np.ndarray | None = None
    n_elig_disp = int(np.sum(disp_base_cl))
    if cl_ids is None and robust_hc2 and n_elig_disp >= 20:
        # Flat matrix (or column-striped fallback for >2 GiB) avoids O(n_blocks * N) tiny Python arrays
        max_cells_flat = 250_000_000
        s_vec = np.ones(N, dtype=np.float64)
        n_el_s = np.zeros(N, dtype=np.int64)
        stripe_w = N if (n_elig_disp * N <= max_cells_flat) else max(1, max_cells_flat // max(n_elig_disp, 1))
        for col_lo in range(0, N, stripe_w):
            col_hi = min(N, col_lo + stripe_w)
            is_last_stripe = col_hi >= N
            pear_mat = np.full((n_elig_disp, col_hi - col_lo), np.nan, dtype=np.float64)
            row_cur = 0
            for blk in blocks:
                p1_pi = blk.pop("p1_pi_full", None) if is_last_stripe else blk.get("p1_pi_full")
                if p1_pi is None:
                    continue
                cl_idx_b = blk["cl_idx"]
                elig_b = disp_base_cl[cl_idx_b]
                n_el_b = int(np.sum(elig_b))
                if n_el_b == 0:
                    continue
                cols_b = blk["cols"]
                if stripe_w < N:
                    in_st = (cols_b >= col_lo) & (cols_b < col_hi)
                    if not np.any(in_st):
                        row_cur += n_el_b
                        continue
                offsets_b = blk["offsets"]
                j_eff_b = blk["j_eff"]
                n_cl_b = int(cl_idx_b.size)
                cl_of_row_b = np.repeat(np.arange(n_cl_b, dtype=np.int64), j_eff_b)
                mu_b = p1_pi * blk["N_blk"][cl_of_row_b]
                if grp_inv is not None and k_groups > 1:
                    phi_b_cl = phi_trend_cl[np.ix_(cl_idx_b, grp_inv[cols_b])]
                else:
                    phi_b_cl = phi_trend_cl[cl_idx_b, 0][:, None]
                phi_b_row = phi_b_cl[cl_of_row_b]
                n_safe_b = np.maximum(blk["N_blk"][cl_of_row_b], 1.0)
                phi_eff_row = np.where(
                    (blk["N_blk"][cl_of_row_b] > 1.0) & (phi_b_row > 0.0),
                    phi_b_row * ((n_safe_b - 1.0) / n_safe_b),
                    0.0,
                )
                pear_row = np.where(
                    mu_b > 1e-12,
                    ((blk["Y_blk"] - mu_b) ** 2) / np.maximum(mu_b * (1.0 + phi_eff_row * mu_b), 1e-300),
                    0.0,
                )
                pear_cl = np.add.reduceat(pear_row, offsets_b[:-1], axis=0) / np.maximum((j_eff_b - 1.0)[:, None], 1.0)
                pear_el = pear_cl[elig_b]
                if stripe_w == N:
                    pear_mat[row_cur : row_cur + n_el_b, cols_b] = pear_el
                else:
                    pear_mat[row_cur : row_cur + n_el_b, cols_b[in_st] - col_lo] = pear_el[:, in_st]
                row_cur += n_el_b
            for loc_si in range(col_hi - col_lo):
                vals_i = pear_mat[:row_cur, loc_si]
                vals_i = vals_i[np.isfinite(vals_i) & (vals_i >= 0.0)]
                si = col_lo + loc_si
                n_el_s[si] = int(vals_i.size)
                if vals_i.size >= 20:
                    s_vec[si] = max(float(np.median(vals_i)), 1e-6)
            del pear_mat
        ok_s = n_el_s >= 20
        if np.any(ok_s):
            g_med = max(float(np.median(s_vec[ok_s])), 1e-6)
            s_norm = s_vec / g_med
            w_shr = np.clip((n_el_s.astype(np.float64) - 20.0) / 80.0, 0.0, 1.0)
            s_vec = np.where(ok_s, w_shr * s_norm + (1.0 - w_shr) * 1.0, 1.0)
            if float(np.max(s_vec)) > 1.05 * float(np.min(s_vec)):
                sample_var_scale_all = np.ascontiguousarray(s_vec, dtype=np.float64)
    else:
        for blk in blocks:
            blk.pop("p1_pi_full", None)

    # --- Step 3: Pass 2 (Cluster-Joint Quasi-Multinomial-NB + HC2/CR2) ---
    cl_dev_null = np.full(C_sp, np.nan, dtype=np.float64)
    cl_dev_full = np.full(C_sp, np.nan, dtype=np.float64)
    cl_df_resid = np.full(C_sp, np.nan, dtype=np.float64)
    cl_has_bd = np.zeros(C_sp, dtype=bool)
    cl_conv_p2 = np.zeros(C_sp, dtype=bool)
    cl_bin_floor = np.ones(C_sp, dtype=np.float64)
    cl_is_pure_j2 = np.zeros(C_sp, dtype=bool)

    dd_add = np.full(E, np.nan, dtype=np.float64)
    dd_comp = np.full(E, np.nan, dtype=np.float64)
    delta_logit = np.full(E, np.nan, dtype=np.float64)
    w_null_ev = np.full(E, np.nan, dtype=np.float64)
    bin_floor_ev = np.ones(E, dtype=np.float64)
    r_hc2_ev = np.full(E, np.nan, dtype=np.float64)
    df_hc2_ev = np.full(E, np.nan, dtype=np.float64)
    v_model_ev = np.full(E, np.nan, dtype=np.float64)
    cl_scores_ev = np.zeros((E, n_sample_clusters), dtype=np.float64) if cl_ids is not None else None
    cl_rep_ev = np.ones(E, dtype=bool) if cl_ids is None else np.zeros(E, dtype=bool)
    csep_s2_ev = np.full(E, np.nan, dtype=np.float64)
    csep_df_ev = np.zeros(E, dtype=np.float64)
    is_csep_ev = np.zeros(E, dtype=bool)
    has_bd_ev = np.zeros(E, dtype=bool)
    conv_ev = np.zeros(E, dtype=bool)
    beta_out = np.full((E, F), np.nan, dtype=np.float64)
    psi_ctrl = np.full(E, np.nan, dtype=np.float64)
    psi_case = np.full(E, np.nan, dtype=np.float64)
    delta_psi = np.full(E, np.nan, dtype=np.float64)
    s2_act_ev = np.full(E, np.nan, dtype=np.float64)
    df_act_ev = np.zeros(E, dtype=np.float64)
    e0_null_ev = np.zeros(E, dtype=np.float64)
    e1_null_ev = np.zeros(E, dtype=np.float64)
    e_eff_bart_ev = np.full(E, np.nan, dtype=np.float64)

    # Precompute binary arms for fast covariate-adjusted marginal PSI from pi_full
    any_cov_cols = np.any(N_eff_row > 0.0, axis=0)
    inferred_case_g, inferred_ctrl_g = _infer_binary_masks(
        X_arr, c_arr, any_cov_cols if np.any(any_cov_cols) else np.ones(N, dtype=bool)
    )

    def _run_p2_one(blk: dict[str, object], n_th_call: int):
        cl_idx = blk["cl_idx"]
        cols = blk["cols"]
        basis = blk["basis"]
        ev_map = blk["ev_map"]
        offsets = blk["offsets"]
        is_pure_j2 = blk["is_pure_j2"]
        arm_flag_b = blk["arm_flag"]
        y_blk = blk.pop("Y_blk")
        n_blk = blk.pop("N_blk")
        if grp_inv is not None and k_groups > 1:
            g_cols = grp_inv[cols]
            phi_blk = np.ascontiguousarray(phi_trend_cl[np.ix_(cl_idx, g_cols)], dtype=np.float64)
        else:
            phi_blk = np.ascontiguousarray(phi_trend_cl[cl_idx, 0], dtype=np.float64)

        p2 = _splicing_ql_cm_dispatch(
            y_mat=y_blk,
            n_cl_mat=n_blk,
            cl_offsets=offsets,
            q_full=basis["Q_full"],
            q_null=basis["Q_null"],
            phi_arr=phi_blk,
            sample_clusters=blk["cl_sub"],
            p_sample_clusters=n_sample_clusters if cl_ids is not None else 0,
            max_iter=int(max_iter),
            tol=float(tol),
            compute_hc2=bool(robust_hc2 or (cl_ids is not None)),
            want_phi_moments=False,
            want_pi_full=True,
            want_gamma_full=True,
            backend=backend,
            n_threads=int(n_th_call),
            arm_flag=arm_flag_b,
            sample_var_scale=sample_var_scale_all[cols] if sample_var_scale_all is not None else None,
            use_cluster_pooled_hc2=True,
            want_s2_act=True,
            want_bartlett=True,
            want_sample_scores=False,
        )

        if np.any(phi_blk > 0.0):
            p2_bf = _splicing_ql_cm_null_moments_dispatch(
                y_mat=y_blk,
                n_cl_mat=n_blk,
                cl_offsets=offsets,
                q_null=basis["Q_null"],
                phi_arr=phi_blk,
                max_iter=int(max_iter),
                tol=float(tol),
                want_phi_moments=False,
                want_pi_null=False,
                want_sample_scores=False,
                want_cl_bin_floor=True,
                backend=backend,
                n_threads=int(n_th_call),
            )
            cl_bf_b = p2_bf["cl_bin_floor"]
        else:
            cl_bf_b = np.ones(int(cl_idx.size), dtype=np.float64)

        real_pos = np.flatnonzero(ev_map >= 0)
        real_ev = ev_map[real_pos]
        alpha_c = float(basis["alpha_c"])
        j_eff_blk = blk["j_eff"]

        g_full_real = p2["j_gamma_full"][real_pos]
        beta_real = g_full_real @ basis["M_beta"].T

        # Exact GL(F)-invariant, nuisance-adjusted, simplex-preserving marginal PSI
        pi_all = p2["j_pi_full"]
        dl_all = alpha_c * p2["j_delta_canon"]
        u_dir_b = basis["Q_full"][:, -1]
        t_vec = u_dir_b / max(alpha_c, 1e-300)
        t_bar = float(np.mean(t_vec))
        t_min = float(np.min(t_vec))
        t_max = float(np.max(t_vec))
        is_unit_binary = (
            abs((t_max - t_min) - 1.0) < 1e-6
            and bool(np.all(np.minimum(np.abs(t_vec - t_min), np.abs(t_vec - t_max)) < 1e-6))
        )
        if is_unit_binary:
            t_lo, t_hi = t_min, t_max
        else:
            t_lo, t_hi = t_bar - 0.5, t_bar + 0.5

        cl_of_row_b = np.repeat(np.arange(int(cl_idx.size), dtype=np.int64), j_eff_blk)
        row_has_bd = np.repeat(p2["cl_has_bd"], j_eff_blk)
        p_c0_all = np.empty(pi_all.shape[0], dtype=np.float64)
        p_c1_all = np.empty(pi_all.shape[0], dtype=np.float64)

        dl_safe = np.where(np.isfinite(dl_all), dl_all, 0.0)
        eta_base = np.log(np.maximum(pi_all, 1e-15)) - dl_safe[:, None] * t_vec[None, :]
        for target_t, out_arr in ((t_lo, p_c0_all), (t_hi, p_c1_all)):
            eta_t = eta_base + dl_safe[:, None] * target_t
            m_t = np.maximum.reduceat(eta_t, offsets[:-1], axis=0)[cl_of_row_b]
            ex_t = np.exp(np.clip(eta_t - m_t, -500.0, 0.0))
            s_t = np.maximum(np.add.reduceat(ex_t, offsets[:-1], axis=0)[cl_of_row_b], 1e-300)
            out_arr[:] = np.mean(ex_t / s_t, axis=1)

        if np.any(row_has_bd):
            p_bar_all = np.mean(pi_all, axis=1)
            dp_unit = alpha_c * (pi_all @ u_dir_b)
            p0_bd = np.clip(p_bar_all + (t_lo - t_bar) * dp_unit, 0.0, 1.0)
            p1_bd = np.clip(p_bar_all + (t_hi - t_bar) * dp_unit, 0.0, 1.0)
            s0_bd = np.add.reduceat(p0_bd, offsets[:-1])[cl_of_row_b]
            s1_bd = np.add.reduceat(p1_bd, offsets[:-1])[cl_of_row_b]
            p0_bd = np.where(s0_bd > 1e-15, p0_bd / np.maximum(s0_bd, 1e-15), p_bar_all)
            p1_bd = np.where(s1_bd > 1e-15, p1_bd / np.maximum(s1_bd, 1e-15), p_bar_all)
            p_c0_all[row_has_bd] = p0_bd[row_has_bd]
            p_c1_all[row_has_bd] = p1_bd[row_has_bd]

        # Drop large 2D arrays before returning compact 1D block summary
        cl_omni_blk = np.maximum(p2["cl_dev_null"] - p2["cl_dev_full"], 0.0)
        conv_rep = np.repeat(p2["cl_conv"], j_eff_blk)
        j2_pack = None
        if np.any(is_pure_j2):
            j2_cl_pos = np.flatnonzero(is_pure_j2)
            j2_pack = (ev_map[offsets[j2_cl_pos]], ev_map[offsets[j2_cl_pos] + 1], cl_omni_blk[j2_cl_pos])

        return (
            cl_idx,
            real_ev,
            is_pure_j2,
            p2["cl_dev_null"],
            p2["cl_dev_full"],
            p2["cl_df_resid"],
            p2["cl_has_bd"],
            p2["cl_conv"],
            cl_bf_b,
            p2["j_dd_add"][real_pos],
            alpha_c * p2["j_delta_canon"][real_pos],
            p2["j_w_null"][real_pos],
            np.clip(
                np.where(np.isfinite(p2["j_bin_floor"][real_pos]), p2["j_bin_floor"][real_pos], 1.0),
                1e-12,
                1.0,
            ),
            p2["j_r_hc2"][real_pos],
            p2["j_df_hc2"][real_pos],
            p2["j_v_model"][real_pos],
            p2["j_is_csep"][real_pos],
            p2["j_has_bd"][real_pos],
            p2["j_s2_act"][real_pos] if p2.get("j_s2_act") is not None else None,
            p2["j_df_act"][real_pos] if p2.get("j_df_act") is not None else None,
            p2["j_e0_null"][real_pos] if p2.get("j_e0_null") is not None else None,
            p2["j_e1_null"][real_pos] if p2.get("j_e1_null") is not None else None,
            p2["j_e_eff_bart"][real_pos] if p2.get("j_e_eff_bart") is not None else None,
            p2["j_cl_rep"][real_pos] if cl_ids is not None else None,
            p2["j_csep_s2_cl"][real_pos] if cl_ids is not None else None,
            p2["j_csep_df_cl"][real_pos] if cl_ids is not None else None,
            p2["j_cl_scores"][real_pos] if (cl_ids is not None and p2["j_cl_scores"] is not None) else None,
            beta_real,
            conv_rep[real_pos],
            j2_pack,
            p_c0_all[real_pos],
            p_c1_all[real_pos],
        )

    def _apply_p2_res(res_tup) -> None:
        (
            cl_idx, real_ev, is_pure_j2, c_dn, c_df, c_dfr, c_bd, c_conv, cl_bf_b,
            r_dd, r_dl, r_wn, r_bf, r_rh, r_dfh, r_vm, r_csep, r_bd,
            r_s2a, r_dfa, r_e0, r_e1, r_ee, r_clrep, r_cs2, r_cdf, r_clsc,
            beta_real, conv_real, j2_pack, pc0_r, pc1_r,
        ) = res_tup
        cl_dev_null[cl_idx] = c_dn
        cl_dev_full[cl_idx] = c_df
        cl_df_resid[cl_idx] = c_dfr
        cl_has_bd[cl_idx] = c_bd
        cl_conv_p2[cl_idx] = c_conv
        cl_is_pure_j2[cl_idx] = is_pure_j2
        cl_bin_floor[cl_idx] = cl_bf_b
        dd_add[real_ev] = r_dd
        dd_comp[real_ev] = r_dd
        delta_logit[real_ev] = r_dl
        w_null_ev[real_ev] = r_wn
        bin_floor_ev[real_ev] = r_bf
        r_hc2_ev[real_ev] = r_rh
        df_hc2_ev[real_ev] = r_dfh
        v_model_ev[real_ev] = r_vm
        is_csep_ev[real_ev] = r_csep
        has_bd_ev[real_ev] = r_bd
        if r_s2a is not None:
            s2_act_ev[real_ev] = r_s2a
        if r_dfa is not None:
            df_act_ev[real_ev] = r_dfa
        if r_e0 is not None and r_e1 is not None:
            e0_null_ev[real_ev] = r_e0
            e1_null_ev[real_ev] = r_e1
        if r_ee is not None:
            e_eff_bart_ev[real_ev] = r_ee
        if cl_ids is not None:
            cl_rep_ev[real_ev] = r_clrep
            csep_s2_ev[real_ev] = r_cs2
            csep_df_ev[real_ev] = r_cdf
            if r_clsc is not None:
                cl_scores_ev[real_ev] = r_clsc
        beta_out[real_ev] = beta_real
        conv_ev[real_ev] = conv_real
        if j2_pack is not None:
            j2_r0, j2_r1, j2_dd = j2_pack
            dd_comp[j2_r0] = j2_dd
            dd_comp[j2_r1] = j2_dd
        psi_ctrl[real_ev] = pc0_r
        psi_case[real_ev] = pc1_r
        delta_psi[real_ev] = pc1_r - pc0_r

    for blk in p1_big:
        _apply_p2_res(_run_p2_one(blk, int(n_threads)))
    if _blk_workers > 1 and len(p1_small) >= 32:
        with ThreadPoolExecutor(max_workers=_blk_workers) as ex:
            futs = [ex.submit(lambda ch: [_run_p2_one(b, 1) for b in ch], ch) for ch in _chunk_blocks(p1_small, _blk_workers)]
            for fut in as_completed(futs):
                for item in fut.result():
                    _apply_p2_res(item)
    else:
        for blk in p1_small:
            _apply_p2_res(_run_p2_one(blk, int(n_threads)))

    # --- Step 4: Cluster-Pooled Trended Robust Winsorized Log-F Smyth Empirical Bayes ---
    # Strictly label-blind cluster depth ancillary a_c = log2(mean_i N_{ci} + 1.0) (Spec 07.2)
    a_depth_cl = np.log2(np.mean(np.maximum(N_cl_all, 0.0), axis=1) + 1.0)

    cl_ok = valid_cl & cl_conv_p2 & np.isfinite(cl_dev_full) & np.isfinite(cl_df_resid)
    has_cl_df = cl_ok & (cl_df_resid >= 1.0)
    s2_cl_raw = np.full(C_sp, np.nan, dtype=np.float64)
    s2_cl_raw[has_cl_df] = np.maximum(cl_dev_full[has_cl_df] / cl_df_resid[has_cl_df], 1e-4)

    if abundance_trend:
        eb_tr_res = _fit_ql_cm_abundance_trend_eb(
            s2_cl_raw,
            cl_df_resid,
            a_depth_cl,
            valid_cl,
            cl_conv_p2,
            cl_has_bd,
            eb_robust=bool(eb_robust),
            d0_cap=float(d0_cap),
            trend_mode=str(trend_mode),
        )
        d0_global = float(eb_tr_res["d0_global"])
        d0_cl = np.asarray(eb_tr_res["d0_cl"], dtype=np.float64)
        prior_cl = np.asarray(eb_tr_res["prior_cl"], dtype=np.float64)
        trend_cl = np.asarray(eb_tr_res["trend_cl"], dtype=np.float64)
        eb_fit_cl = np.asarray(eb_tr_res["fit_mask"], dtype=bool)
        n_eb_fit = int(np.sum(eb_fit_cl))
    else:
        eb_base_cl = (
            has_cl_df
            & (~cl_has_bd)
            & np.isfinite(s2_cl_raw)
            & (s2_cl_raw > 0.0)
            & np.isfinite(cl_v0_mean)
            & (cl_v0_mean >= 0.5)
        )
        if int(np.sum(eb_base_cl)) < 10:
            eb_base_cl = has_cl_df & np.isfinite(s2_cl_raw) & (s2_cl_raw > 0.0)

        # v3.0 fallback: LOWESS trend on modal df + _smyth_eb_robust
        eb_fit_cl = eb_base_cl.copy()
        if int(np.sum(eb_base_cl)) >= 50:
            dfs_b, cnts_b = np.unique(cl_df_resid[eb_base_cl], return_counts=True)
            modal_df = float(dfs_b[int(np.argmax(cnts_b))])
            modal_m = eb_base_cl & (cl_df_resid == modal_df)
            if int(np.sum(modal_m)) >= 50:
                eb_fit_cl = modal_m

        n_eb_fit = int(np.sum(eb_fit_cl))
        if n_eb_fit >= 20:
            x_eval_cl = np.where(np.isfinite(x_info_cl), x_info_cl, float(np.median(x_info_cl[eb_fit_cl])))
            trend_cl = _lowess_trend_sorted_fast(
                x_info_cl[eb_fit_cl], np.log(s2_cl_raw[eb_fit_cl]), x_eval_cl, frac=0.5, n_rob_iter=2
            )
        else:
            trend_cl = np.zeros(C_sp, dtype=np.float64)

        if float(d0_cap) <= 0.0:
            d0_global = 0.0
            d0_cl = np.zeros(C_sp, dtype=np.float64)
            prior_cl = np.exp(np.clip(trend_cl, -20.0, 20.0))
        else:
            d0_global, d0_cl, prior_cl = _smyth_eb_robust(
                s2_cl_raw,
                trend_cl,
                eb_fit_cl,
                cl_df_resid,
                eb_robust=bool(eb_robust),
                d0_cap=float(d0_cap),
            )

    s2_cl_post = np.full(C_sp, np.nan, dtype=np.float64)
    df_cl_post = np.full(C_sp, np.nan, dtype=np.float64)
    df_safe_cl = np.where(has_cl_df, cl_df_resid, 0.0)
    s2_safe_cl = np.where(has_cl_df, s2_cl_raw, 0.0)
    denom_eb_cl = df_safe_cl + d0_cl
    use_eb_cl = has_cl_df | (cl_ok & (~has_cl_df) & (d0_cl > 0.0))
    if np.any(use_eb_cl):
        s2_cl_post[use_eb_cl] = (
            df_safe_cl[use_eb_cl] * s2_safe_cl[use_eb_cl] + d0_cl[use_eb_cl] * prior_cl[use_eb_cl]
        ) / np.maximum(denom_eb_cl[use_eb_cl], 1e-12)
        df_cl_post[use_eb_cl] = denom_eb_cl[use_eb_cl]

    # Map cluster-pooled EB posteriors to per-junction arrays
    s2_ql_raw_ev = s2_cl_raw[sp_inv]
    df_resid_ev = cl_df_resid[sp_inv]
    d0_ev = d0_cl[sp_inv]
    prior_ev = prior_cl[sp_inv]
    s2_ql_post_ev = s2_cl_post[sp_inv].copy()
    df_ql_post_ev = df_cl_post[sp_inv].copy()

    testable = valid_event & conv_ev & np.isfinite(dd_add) & np.isfinite(s2_ql_post_ev) & np.isfinite(df_ql_post_ev)
    if cl_ids is not None:
        testable &= cl_rep_ev

    # Exact Multinomial shot-noise floor (or smooth active-row floor if allow_underdispersion=True)
    if not allow_underdispersion:
        eff_floor = bin_floor_ev
        cl_eff_floor = cl_bin_floor
    else:
        v0_ev = np.where(np.isfinite(cl_v0_mean[sp_inv]), np.maximum(cl_v0_mean[sp_inv], 0.0), 0.0)
        eff_floor = np.maximum(
            float(underdisp_floor) * bin_floor_ev,
            np.minimum(bin_floor_ev, prior_ev) / (1.0 + (v0_ev / 4.0) ** 2),
        )
        v0_cl_s = np.where(np.isfinite(cl_v0_mean), np.maximum(cl_v0_mean, 0.0), 0.0)
        cl_eff_floor = np.maximum(
            float(underdisp_floor) * cl_bin_floor,
            np.minimum(cl_bin_floor, prior_cl) / (1.0 + (v0_cl_s / 4.0) ** 2),
        )
    s2_ql_post_ev = np.where(testable, np.maximum(s2_ql_post_ev, eff_floor), np.nan)
    s2_cl_post = np.where(use_eb_cl, np.maximum(s2_cl_post, cl_eff_floor), np.nan)

    # --- Step 5: Cluster-Pooled HC2 Guard + Pillar A (Unclustered) or Matrix-EB CR2 Guard (Clustered) ---
    r_guard_vec = np.full(E, np.nan, dtype=np.float64)
    df_guard_vec = np.full(E, np.nan, dtype=np.float64)
    bf_w_out = np.full(E, np.nan, dtype=np.float64)
    bf_w_prior = 1.0
    meb_info: dict[str, object] | None = None
    s2_act_mod_ev = np.full(E, np.nan, dtype=np.float64)
    df_act_post_ev = np.full(E, np.nan, dtype=np.float64)
    act_engage_ev = np.zeros(E, dtype=bool)

    if cl_ids is None:
        if robust_hc2:
            valid_hc2 = (
                testable
                & (~is_csep_ev)
                & np.isfinite(r_hc2_ev)
                & np.isfinite(df_hc2_ev)
                & (df_hc2_ev > 0.0)
                & np.isfinite(v_model_ev)
                & (v_model_ev > 0.0)
            )
            if np.any(valid_hc2):
                if n_eb_fit >= 100 and d0_global > 0.0:
                    s2_eb = s2_cl_raw[eb_fit_cl]
                    pr_eb = np.maximum(prior_cl[eb_fit_cl], 1e-12)
                    df_eb = np.maximum(cl_df_resid[eb_fit_cl], 1.0)
                    p_var_eb = np.asarray(_f_sf_special(s2_eb / pr_eb, df_eb, d0_global), dtype=np.float64)
                    pi_005 = float(np.mean(p_var_eb < 0.005))
                    if abundance_trend:
                        hdf_eb = 0.5 * df_eb
                        z_res_eb = np.log(s2_eb / pr_eb) - np.asarray(_digamma_np(hdf_eb), dtype=np.float64) + np.log(hdf_eb)
                    else:
                        z_res_eb = np.log(s2_eb) - trend_cl[eb_fit_cl]
                    q10, q50, q90 = np.percentile(z_res_eb, [10.0, 50.0, 90.0])
                    r_skew = float((q90 - q50) / max(q50 - q10, 1e-6))
                    w_tail = float(np.clip((0.030 - pi_005) / 0.010, 0.0, 1.0))
                    w_skew = float(np.clip((1.35 - r_skew) / 0.20, 0.0, 1.0))
                    bf_w_prior = w_tail * w_skew

                d_h = df_hc2_ev[valid_hc2]
                r_raw_p = r_hc2_ev[valid_hc2]
                d0_p = np.where(np.isfinite(d0_ev[valid_hc2]), d0_ev[valid_hc2], 0.0)
                df_cl_p = np.maximum(df_resid_ev[valid_hc2], 1.0)
                bf_frac = np.clip(d_h / df_cl_p, 0.0, 1.0)
                bf_w_struct = np.clip((bf_frac - 0.45) / 0.35, 0.0, 1.0) ** 2
                if d0_global > 0.0:
                    ratio_hc2 = r_raw_p / np.maximum(prior_ev[valid_hc2], 1e-12)
                    p_upper_hc2 = np.asarray(_f_sf_special(ratio_hc2, d_h, d0_global), dtype=np.float64)
                    bf_w_emp = np.where(np.isfinite(p_upper_hc2), np.clip(p_upper_hc2 / 0.05, 0.0, 1.0), 1.0)
                else:
                    bf_w_emp = np.ones_like(d_h)
                bf_w_sub = bf_w_struct * bf_w_emp * bf_w_prior
                bf_w_out[valid_hc2] = bf_w_sub

                r_sym = (d_h * r_raw_p + d0_p * prior_ev[valid_hc2]) / np.maximum(d_h + d0_p, 1e-12)
                r_mod = np.maximum(r_sym, (1.0 - bf_w_sub) * r_raw_p)
                r_mod = np.maximum(r_mod, eff_floor[valid_hc2])
                r_guard_vec[valid_hc2] = r_mod
                df_guard_vec[valid_hc2] = np.minimum(d_h + bf_w_sub * d0_p, df_ql_post_ev[valid_hc2])

        # Pillar A: Active-support replicate quasi-dispersion across ALL junctions (incl. contrast-separated!)
        valid_act = testable & np.isfinite(s2_act_ev) & np.isfinite(df_act_ev) & (df_act_ev >= 1.0)
        if np.any(valid_act):
            s2_a = s2_act_ev[valid_act]
            df_a = df_act_ev[valid_act]
            pr_a = np.maximum(prior_ev[valid_act], 1e-12)
            d0_a = np.where(np.isfinite(d0_ev[valid_act]), d0_ev[valid_act], 0.0)
            if d0_global > 0.0:
                p_act_u = np.asarray(_f_sf_special(s2_a / pr_a, df_a, d0_global), dtype=np.float64)
                a_phip = np.where(np.isfinite(p_act_u), np.clip(p_act_u / 0.05, 0.0, 1.0), 1.0)
            else:
                a_phip = np.ones_like(s2_a)
            d0_att = d0_a * a_phip
            s2_a_mod = (df_a * s2_a + d0_att * prior_ev[valid_act]) / np.maximum(df_a + d0_att, 1e-12)
            s2_a_mod = np.maximum(s2_a_mod, eff_floor[valid_act])
            s2_act_mod_ev[valid_act] = s2_a_mod
            df_act_post_ev[valid_act] = np.minimum(df_a + d0_att, df_ql_post_ev[valid_act])

            # Engage Pillar A on J_c >= 3 junctions when single-junction active-support replicate
            # dispersion is a statistically extreme outlier above the cluster posterior (p_F < 0.01),
            # catching single-replicate bursts without collapsing df on normal replicated csep junctions.
            s2_cl_a = np.maximum(s2_ql_post_ev[valid_act], 1e-12)
            df_cl_a = np.maximum(df_ql_post_ev[valid_act], 1.0)
            jc_ge3_a = cl_n_cats[sp_inv[valid_act]] >= 3
            p_vs_cl = np.asarray(_f_sf_special(s2_a / s2_cl_a, df_a, df_cl_a), dtype=np.float64)
            eng_a = jc_ge3_a & (s2_a > s2_cl_a) & np.isfinite(p_vs_cl) & (p_vs_cl < 0.01)
            act_engage_ev[valid_act] = eng_a
    else:
        valid_cr2 = (
            testable
            & (~is_csep_ev)
            & cl_rep_ev
            & np.isfinite(r_hc2_ev)
            & np.isfinite(df_hc2_ev)
            & (df_hc2_ev >= 1.0 - 1e-5)
            & np.isfinite(v_model_ev)
            & (v_model_ev > 0.0)
        )
        v_cr2_in = np.where(valid_cr2, r_hc2_ev * v_model_ev, np.nan)
        v_mod_in = np.where(valid_cr2, v_model_ev, np.nan)
        eta_in = np.where(valid_cr2, df_hc2_ev, np.nan)
        ma_in = np.where(np.isfinite(cl_v0_mean[sp_inv]), cl_v0_mean[sp_inv], 0.0)

        meb_info = matrix_eb_cr2(
            v_cr2_in,
            v_mod_in,
            eta_in,
            mean_abundance=ma_in,
            cluster_scores=cl_scores_ev,
            eb_mask=valid_cr2,
            n_clusters=n_sample_clusters,
            nu_cap=min(float(d0_cap), 20.0),
            allow_downward=False,
        )
        if np.any(valid_cr2):
            v_post_cl = np.asarray(meb_info["V_post"], dtype=np.float64)
            df_post_cl = np.asarray(meb_info["df2_post"], dtype=np.float64)
            r_cr2_post = v_post_cl[valid_cr2] / np.maximum(v_model_ev[valid_cr2], 1e-300)
            r_guard_vec[valid_cr2] = np.maximum(r_cr2_post, eff_floor[valid_cr2])
            df_guard_vec[valid_cr2] = np.maximum(df_post_cl[valid_cr2], 1.0)

        valid_csep_cl = testable & is_csep_ev & cl_rep_ev
        if np.any(valid_csep_cl):
            nu0_cl = max(float(meb_info["nu0_eff"]), 0.0)
            if np.any(valid_cr2):
                cohort_prior_r = float(np.median(r_guard_vec[valid_cr2]))
                if not (math.isfinite(cohort_prior_r) and cohort_prior_r > 0.0):
                    cohort_prior_r = 1.0
            else:
                cohort_prior_r = 1.0

            c_idx = np.flatnonzero(valid_csep_cl)
            df_cl_v = csep_df_ev[c_idx]
            s2_cl_v = csep_s2_ev[c_idx]
            has_cl_df_v = np.isfinite(s2_cl_v) & np.isfinite(df_cl_v) & (df_cl_v > 1e-6)
            for loc_i, e_i in enumerate(c_idx):
                if has_cl_df_v[loc_i]:
                    d_c = float(df_cl_v[loc_i])
                    s_c = float(s2_cl_v[loc_i])
                    if nu0_cl > 0.0:
                        p_u = float(_f_sf_special(s_c / max(cohort_prior_r, 1e-12), d_c, nu0_cl))
                        nu_use = nu0_cl * float(np.clip(p_u / 0.05, 0.0, 1.0)) if math.isfinite(p_u) else 0.0
                        s_sym = (d_c * s_c + nu_use * cohort_prior_r) / max(d_c + nu_use, 1e-12)
                        r_guard_vec[e_i] = max(s_c, s_sym, float(eff_floor[e_i]))
                        df_guard_vec[e_i] = max(d_c + nu_use, 1.0)
                    else:
                        r_guard_vec[e_i] = max(s_c, float(eff_floor[e_i]))
                        df_guard_vec[e_i] = max(d_c, 1.0)
                elif nu0_cl >= 1.0:
                    r_guard_vec[e_i] = max(cohort_prior_r, float(eff_floor[e_i]))
                    df_guard_vec[e_i] = nu0_cl
                else:
                    testable[e_i] = False

    # --- Step 6: Per-Junction Quasi-F Test + Pillar A + Pillar B (p_BB-cond / Bartlett) ---
    def _eval_guarded_f(
        dd_vec: np.ndarray,
        ok_mask: np.ndarray,
        *,
        need_f: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f_out = np.full(E, np.nan, dtype=np.float64)
        p_out = np.full(E, np.nan, dtype=np.float64)
        df_out = df_ql_post_ev.copy()
        den_out = s2_ql_post_ev.copy()
        p_bb_out = np.zeros(E, dtype=np.float64)
        ok_idx = np.flatnonzero(ok_mask)
        if ok_idx.size == 0:
            return f_out, p_out, df_out, den_out, p_bb_out

        d_ok = dd_vec[ok_idx].copy()
        # Continuous-predictor total-count-consistent Bartlett scaling (unclustered mode)
        if cl_ids is None:
            cont_m = ~has_binary_ev[ok_idx]
            if np.any(cont_m):
                ee_c = np.where(np.isfinite(e_eff_bart_ev[ok_idx[cont_m]]), e_eff_bart_ev[ok_idx[cont_m]], 0.5)
                c_bart = 1.0 + 1.0 / (6.0 * np.maximum(ee_c, 0.5))
                d_ok[cont_m] = d_ok[cont_m] / c_bart

        if cl_ids is not None:
            den_win = r_guard_vec[ok_idx].copy()
            df_win = df_guard_vec[ok_idx].copy()
            f_win = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(den_win, 1e-300))
            p_ok = np.asarray(_f_sf_special(f_win, 1.0, df_win), dtype=np.float64)
            f_ql_c = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(s2_ql_post_ev[ok_idx], 1e-300))
            p_ql_c = np.asarray(_f_sf_special(f_ql_c, 1.0, df_ql_post_ev[ok_idx]), dtype=np.float64)
            take_ql = p_ql_c > p_ok
            if np.any(take_ql):
                p_ok[take_ql] = p_ql_c[take_ql]
                f_win[take_ql] = f_ql_c[take_ql]
                df_win[take_ql] = df_ql_post_ev[ok_idx[take_ql]]
                den_win[take_ql] = s2_ql_post_ev[ok_idx[take_ql]]
        else:
            den_win = s2_ql_post_ev[ok_idx].copy()
            df_win = df_ql_post_ev[ok_idx].copy()
            f_win = np.where(d_ok <= 0.0, 0.0, d_ok / np.maximum(den_win, 1e-300))
            p_ok = np.asarray(_f_sf_special(f_win, 1.0, df_win), dtype=np.float64)

            if robust_hc2:
                pm_h = (
                    np.isfinite(r_guard_vec[ok_idx])
                    & (r_guard_vec[ok_idx] > 0.0)
                    & np.isfinite(df_guard_vec[ok_idx])
                    & (df_guard_vec[ok_idx] > 0.0)
                )
                if np.any(pm_h):
                    sel_h = np.flatnonzero(pm_h)
                    idx_h = ok_idx[sel_h]
                    # Engage cluster-pooled HC2 guard only when RAW cluster-pooled HC2 dispersion
                    # exceeds QL posterior or structure/tail weights flag imbalance (bf_w < 0.99).
                    engage_h = (r_hc2_ev[idx_h] > den_win[sel_h]) | (
                        np.where(np.isfinite(bf_w_out[idx_h]), bf_w_out[idx_h], 0.0) < 0.99
                    )
                    if np.any(engage_h):
                        sel_e = sel_h[engage_h]
                        idx_e = idx_h[engage_h]
                        f_h = np.where(d_ok[sel_e] <= 0.0, 0.0, d_ok[sel_e] / np.maximum(r_guard_vec[idx_e], 1e-300))
                        p_h = np.asarray(_f_sf_special(f_h, 1.0, df_guard_vec[idx_e]), dtype=np.float64)
                        take_h = p_h > p_ok[sel_e]
                        if np.any(take_h):
                            wh = sel_e[take_h]
                            p_ok[wh] = p_h[take_h]
                            f_win[wh] = f_h[take_h]
                            df_win[wh] = df_guard_vec[ok_idx[wh]]
                            den_win[wh] = r_guard_vec[ok_idx[wh]]

            # Pillar A active-support replicate dispersion guard (unclustered)
            pm_a = act_engage_ev[ok_idx] & np.isfinite(s2_act_mod_ev[ok_idx]) & np.isfinite(df_act_post_ev[ok_idx])
            if np.any(pm_a):
                sel_a = np.flatnonzero(pm_a)
                idx_a = ok_idx[sel_a]
                f_a = np.where(d_ok[sel_a] <= 0.0, 0.0, d_ok[sel_a] / np.maximum(s2_act_mod_ev[idx_a], 1e-300))
                p_a = np.asarray(_f_sf_special(f_a, 1.0, df_act_post_ev[idx_a]), dtype=np.float64)
                take_a = p_a > p_ok[sel_a]
                if np.any(take_a):
                    wa = sel_a[take_a]
                    p_ok[wa] = p_a[take_a]
                    f_win[wa] = f_a[take_a]
                    df_win[wa] = df_act_post_ev[ok_idx[wa]]
                    den_win[wa] = s2_act_mod_ev[ok_idx[wa]]

        # Pillar B: Discrete conditional overdispersed Beta-Binomial tail guard p_BB-cond
        # (unclustered mode; flip-symmetric minority-side evaluation; eliminates s_min < 10 cutoffs)
        bin_sel = np.flatnonzero(has_binary_ev[ok_idx]) if cl_ids is None else np.empty(0, dtype=np.int64)
        if bin_sel.size > 0:
            gi = ok_idx[bin_sel]
            s0_v = s0_arm_ev[gi]
            s1_v = s1_arm_ev[gi]
            st_v = s0_v + s1_v
            n0_v = n0_arm_ev[gi]
            n1_v = n1_arm_ev[gi]
            nt_v = n0_v + n1_v
            s0_c = np.maximum(n0_v - s0_v, 0.0)
            s1_c = np.maximum(n1_v - s1_v, 0.0)
            st_c = s0_c + s1_c

            e0_v = e0_null_ev[gi]
            e1_v = e1_null_ev[gi]
            e0_c = np.maximum(n0_v - e0_v, 0.0)
            e1_c = np.maximum(n1_v - e1_v, 0.0)

            use_comp = st_c < st_v
            st_min = np.where(use_comp, st_c, st_v)
            s1_min = np.where(use_comp, s1_c, s1_v)
            e0_min = np.where(use_comp, e0_c, e0_v)
            e1_min = np.where(use_comp, e1_c, e1_v)
            et_min = e0_min + e1_min
            q0_min = np.where(et_min > 0.0, e1_min / np.maximum(et_min, 1e-300), 0.5)

            cand_b = (st_min >= 1.0) & (st_min <= 2048.5) & (e0_min > 0.0) & (e1_min > 0.0) & (q0_min > 0.0) & (q0_min < 1.0)
            if np.any(cand_b):
                cb = np.flatnonzero(cand_b)
                sel_cb = bin_sel[cb]
                gi_cb = gi[cb]
                den_for_tau = den_win[sel_cb].copy()
                if cl_ids is None:
                    s2a_cb = s2_act_mod_ev[gi_cb]
                    has_s2a = np.isfinite(s2a_cb) & act_engage_ev[gi_cb]
                    den_for_tau = np.where(has_s2a, np.maximum(den_for_tau, s2a_cb), den_for_tau)
                tau_cb = np.maximum(1.0, den_for_tau / np.maximum(bin_floor_ev[gi_cb], 1e-12))
                s1_i = np.rint(s1_min[cb]).astype(np.int64)
                st_i = np.rint(st_min[cb]).astype(np.int64)
                n1_i = np.rint(n1_v[cb]).astype(np.int64)
                n0_i = np.rint(n0_v[cb]).astype(np.int64)
                p_bb_cb = bb_cond_tail_dispatch(
                    s1_i, st_i, q0_min[cb], tau_cb, n1=n1_i, n0=n0_i, backend=backend, n_threads=int(n_threads)
                )
                # Exact tie flip symmetry when S_tot == S_tot_comp
                tie_m = np.abs(st_v[cb] - st_c[cb]) <= 1e-9
                if np.any(tie_m):
                    tm = np.flatnonzero(tie_m)
                    et_t = e0_c[cb[tm]] + e1_c[cb[tm]]
                    q0_t = np.where(et_t > 0.0, e1_c[cb[tm]] / np.maximum(et_t, 1e-300), 0.5)
                    ok_t = (e0_c[cb[tm]] > 0.0) & (e1_c[cb[tm]] > 0.0) & (q0_t > 0.0) & (q0_t < 1.0)
                    if np.any(ok_t):
                        tm_ok = tm[ok_t]
                        p_bb_tie = bb_cond_tail_dispatch(
                            np.rint(s1_c[cb[tm_ok]]).astype(np.int64),
                            np.rint(st_c[cb[tm_ok]]).astype(np.int64),
                            q0_t[ok_t],
                            tau_cb[tm_ok],
                            n1=np.rint(n1_v[cb[tm_ok]]).astype(np.int64),
                            n0=np.rint(n0_v[cb[tm_ok]]).astype(np.int64),
                            backend=backend,
                            n_threads=int(n_threads),
                        )
                        p_bb_cb[tm_ok] = np.maximum(p_bb_cb[tm_ok], p_bb_tie)

                p_bb_out[gi_cb] = p_bb_cb
                take_bb = p_bb_cb > p_ok[sel_cb]
                if np.any(take_bb):
                    wb = sel_cb[take_bb]
                    p_new = np.clip(p_bb_cb[take_bb], 0.0, 1.0)
                    p_ok[wb] = p_new
                    if need_f:
                        f_win[wb] = _f1_isf_vec(p_new, df_win[wb])

        p_ok = np.where(d_ok <= 0.0, 1.0, np.clip(p_ok, 0.0, 1.0))
        f_out[ok_idx] = f_win
        p_out[ok_idx] = p_ok
        df_out[ok_idx] = df_win
        den_out[ok_idx] = den_win
        return f_out, p_out, df_out, den_out, p_bb_out

    final_ok = (
        testable
        & np.isfinite(dd_add)
        & np.isfinite(s2_ql_post_ev)
        & (s2_ql_post_ev > 0.0)
        & np.isfinite(df_ql_post_ev)
        & (df_ql_post_ev > 0.0)
    )
    if cl_ids is not None:
        final_ok &= np.isfinite(r_guard_vec) & (r_guard_vec > 0.0) & np.isfinite(df_guard_vec) & (df_guard_vec > 0.0)

    f_stat, p_raw, df_eff_final, denom_final, p_bb_cond = _eval_guarded_f(dd_add, final_ok, need_f=True)
    diff_comp = final_ok & (dd_comp != dd_add)
    if np.any(diff_comp):
        _, p_comp_diff, _, _, _ = _eval_guarded_f(dd_comp, diff_comp, need_f=False)
        p_comp = p_raw.copy()
        p_comp[diff_comp] = p_comp_diff[diff_comp]
    else:
        p_comp = p_raw.copy()

    testable = final_ok & np.isfinite(p_raw)
    untest = ~testable
    if np.any(untest):
        p_raw[untest] = np.nan
        p_comp[untest] = np.nan
        f_stat[untest] = np.nan
        df_eff_final[untest] = np.nan
        denom_final[untest] = np.nan

    # Cluster-level omnibus p-value:
    # - Unclustered:
    #     * Binary J_c == 2: exact guarded single-junction binary calibration (multinomial floor,
    #       HC2 guard, and Pillar B discrete hypergeometric/BB tail guard).
    #     * Multi-category J_c >= 3: exact Quasi-Multinomial LRT F(J_c - 1, df_cl_post) with
    #       cluster-level multinomial information floor `cl_eff_floor` applied to `s2_cl_post`.
    # - Clustered (donor-replicated): donor-CR2-guarded Simes over testable per-junction p_raw.
    p_cluster = np.full(C_sp, np.nan, dtype=np.float64)
    if cl_ids is None:
        cl_omni_dd = np.maximum(cl_dev_null - cl_dev_full, 0.0)
        cl_omni_ok = (
            cl_ok
            & (cl_n_cats >= 2)
            & np.isfinite(cl_omni_dd)
            & np.isfinite(s2_cl_post)
            & (s2_cl_post > 0.0)
            & np.isfinite(df_cl_post)
            & (df_cl_post > 0.0)
        )
        # J_c >= 3 clusters: floored Quasi-Multinomial omnibus F-test
        cl_ge3_ok = cl_omni_ok & (cl_n_cats >= 3)
        if np.any(cl_ge3_ok):
            ci_ok = np.flatnonzero(cl_ge3_ok)
            df1_c = (cl_n_cats[ci_ok] - 1).astype(np.float64)
            s2_c_eff = np.maximum(s2_cl_post[ci_ok], cl_eff_floor[ci_ok])
            f_c = np.where(cl_omni_dd[ci_ok] <= 0.0, 0.0, cl_omni_dd[ci_ok] / (df1_c * np.maximum(s2_c_eff, 1e-12)))
            p_cluster[ci_ok] = np.where(
                cl_omni_dd[ci_ok] <= 0.0,
                1.0,
                np.clip(np.asarray(_f_sf_special(f_c, df1_c, df_cl_post[ci_ok]), dtype=np.float64), 0.0, 1.0),
            )
        # J_c == 2 binary clusters: reuse exact guarded single-junction calibration
        cl_j2_ok = cl_omni_ok & (cl_n_cats == 2)
        if np.any(cl_j2_ok):
            j2_1row_dd = np.zeros(E, dtype=np.float64)
            j2_1row_mask = np.zeros(E, dtype=bool)
            j2_1row_pairs: list[tuple[int, int]] = []
            for ci in np.flatnonzero(cl_j2_ok):
                rows_ci = ord_sp[cl_starts[ci]:cl_ends[ci]]
                act_rows_ci = rows_ci[final_ok[rows_ci]]
                if cl_is_pure_j2[ci]:
                    pc_vals = p_comp[act_rows_ci]
                    pc_fin = pc_vals[np.isfinite(pc_vals)]
                    if pc_fin.size > 0:
                        p_cluster[ci] = float(np.max(pc_fin))
                        continue
                elif act_rows_ci.size == 1:
                    r0 = int(act_rows_ci[0])
                    j2_1row_dd[r0] = float(cl_omni_dd[ci])
                    j2_1row_mask[r0] = True
                    j2_1row_pairs.append((int(ci), r0))
                    continue
                # Fallback if binary cluster row was filtered out of final_ok
                s2_c_eff = max(float(s2_cl_post[ci]), float(cl_eff_floor[ci]))
                dd_c = float(cl_omni_dd[ci])
                p_cluster[ci] = 1.0 if dd_c <= 0.0 else float(np.clip(_f_sf_special(dd_c / max(s2_c_eff, 1e-12), 1.0, float(df_cl_post[ci])), 0.0, 1.0))
            if j2_1row_pairs:
                _, p_j2_1row, _, _, _ = _eval_guarded_f(j2_1row_dd, j2_1row_mask, need_f=False)
                for ci_j2, r0_j2 in j2_1row_pairs:
                    if math.isfinite(float(p_j2_1row[r0_j2])):
                        p_cluster[ci_j2] = float(p_j2_1row[r0_j2])
    else:
        for ci in range(C_sp):
            rows_ci = ord_sp[cl_starts[ci]:cl_ends[ci]]
            p_ci = p_raw[rows_ci]
            p_ci = p_ci[np.isfinite(p_ci)]
            if p_ci.size == 0:
                continue
            p_s = np.sort(p_ci)
            m_ci = float(p_s.size)
            p_cluster[ci] = float(np.clip(np.min(m_ci * p_s / np.arange(1.0, m_ci + 1.0)), 0.0, 1.0))
    q_cluster = bh_adjust(p_cluster)

    # Signed t-like statistic and SE
    sgn_dir = np.where(
        np.isfinite(delta_logit) & (delta_logit != 0.0),
        np.sign(delta_logit),
        np.where(np.isfinite(delta_psi), np.sign(delta_psi), 0.0),
    )
    t_stat = np.where(testable, sgn_dir * np.sqrt(np.maximum(f_stat, 0.0)), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        se_prof = alpha_c_ev * np.sqrt(np.maximum(v_model_ev * denom_final, 0.0))
        se_from_t = np.where(np.abs(t_stat) > 1e-12, np.abs(delta_logit / t_stat), np.nan)
        se_logit = np.where(
            testable & (~is_csep_ev) & np.isfinite(se_prof) & (se_prof > 0.0),
            se_prof,
            np.where(testable, se_from_t, np.nan),
        )

    # --- Step 7: Cluster-Grouped Permutation-Invariant IHW & J_c == 2 Primary-Driver Attribution ---
    q_bh = bh_adjust(p_raw)
    q_comp = bh_adjust(p_comp)
    sum_n_all = np.sum(np.where(N_eff_row > 0.0, N_eff_row, 0.0), axis=1)
    sum_k_all = np.sum(np.where((N_eff_row > 0.0) & np.isfinite(K_raw) & (K_raw > 0.0), K_raw, 0.0), axis=1)
    pi_null_emp = np.clip(sum_k_all / np.maximum(sum_n_all, 1.0), 0.0, 1.0)
    if ihw_covariate is not None:
        cov_ihw = _validate_splicing_ihw_covariate(
            ihw_covariate, E, testable, p_raw, t_stat, delta_psi, K_raw, N_eff_row
        )
    else:
        cov_ihw = 1.0 - pi_null_emp
        if np.any(testable) and float(np.ptp(cov_ihw[testable])) <= 1e-12:
            cov_ihw = np.log1p(sum_n_all)

    # Cluster-grouped, row-order-invariant cross-fitted IHW (prevents cross-fold partner leakage
    # and guarantees exact invariance under arbitrary junction-row permutations; uses native C++17
    # O(n) Grenander concave hull when available for ~100x speedup at bit-identical parity).
    def _cluster_grouped_ihw(
        p_vals: np.ndarray,
        cov_vals: np.ndarray,
        test_mask: np.ndarray,
        alpha_v: float,
        n_folds_i: int = 5,
        min_bin_i: int = 150,
    ) -> dict[str, object]:
        from ..ihw import (
            _ETA_GRID,
            _assign_covariate_bins,
            _count_bh_rejections,
            _grenander_lcm_segments,
            _normalize_fold_weights,
            _weighted_pvalues,
        )
        from ..splicing_backend import grenander_lcm_native, splicing_native_available

        use_nat_gren = (backend not in ("python", "numpy")) and splicing_native_available()

        def _waterfill_fast(p_tr: np.ndarray, b_tr: np.ndarray, n_b: int, a_v: float) -> np.ndarray:
            n_tr = p_tr.size
            if n_tr == 0 or n_b < 2:
                return np.ones(n_b, dtype=np.float64)
            counts_b = np.bincount(b_tr, minlength=n_b).astype(np.float64)
            if np.any(counts_b <= 0.0):
                return np.ones(n_b, dtype=np.float64)
            pi = counts_b / float(n_tr)
            y0_bins = np.zeros(n_b, dtype=np.float64)
            seg_b_l: list[np.ndarray] = []
            seg_dx_l: list[np.ndarray] = []
            seg_dg_l: list[np.ndarray] = []
            seg_feas_l: list[np.ndarray] = []
            seg_s_l: list[np.ndarray] = []
            ord_b = np.argsort(b_tr, kind="mergesort")
            p_bs = p_tr[ord_b]
            splits_b = np.cumsum(counts_b.astype(np.int64))
            st_b = 0
            for b_i in range(n_b):
                en_b = int(splits_b[b_i])
                pb = p_bs[st_b:en_b]
                st_b = en_b
                nat_g = grenander_lcm_native(pb) if use_nat_gren else None
                if nat_g is not None:
                    y0_b, dx_b, dy_b, s_b = nat_g
                else:
                    y0_b, dx_b, dy_b, s_b = _grenander_lcm_segments(pb)
                y0_bins[b_i] = y0_b
                seg_b_l.append(np.full(dx_b.size, b_i, dtype=np.int64))
                seg_dx_l.append(dx_b)
                margin_b = a_v * dy_b - dx_b
                seg_dg_l.append(pi[b_i] * margin_b)
                seg_feas_l.append(margin_b >= 0.0)
                seg_s_l.append(s_b)
            seg_b = np.concatenate(seg_b_l)
            seg_dx = np.concatenate(seg_dx_l)
            seg_dg = np.concatenate(seg_dg_l)
            seg_feas = np.concatenate(seg_feas_l)
            seg_s = np.concatenate(seg_s_l)
            order = np.lexsort((-seg_s, (~seg_feas).astype(np.int8)))
            seg_b = seg_b[order]
            seg_dx = seg_dx[order]
            seg_dg = seg_dg[order]
            seg_feas = seg_feas[order]
            seg_s = seg_s[order]
            R0 = float(np.dot(pi, y0_bins))
            if R0 <= 0.0 and not bool(seg_feas[0]):
                return np.ones(n_b, dtype=np.float64)
            t_bin = np.zeros(n_b, dtype=np.float64)
            g = a_v * R0
            n_seg = seg_s.size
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
            if not np.isfinite(T_star) or T_star <= 0.0:
                return np.ones(n_b, dtype=np.float64)
            if R0 > 0.0:
                zmu = (y0_bins > 0.0) & (t_bin <= 0.0)
                if np.any(zmu):
                    t_bin[zmu] = 1e-15 * T_star
                    T_star = float(np.dot(pi, t_bin))
            w_raw = np.maximum(t_bin / T_star, 0.0)
            mean_w = float(np.dot(pi, w_raw))
            if not np.isfinite(mean_w) or mean_w <= 0.0:
                return np.ones(n_b, dtype=np.float64)
            return w_raw / mean_w

        def _select_eta_fast(
            p_tr: np.ndarray,
            b_tr: np.ndarray,
            inner_f: np.ndarray,
            n_inner: int,
            n_b: int,
            a_v: float,
            p_cache: dict[tuple[int, int], np.ndarray],
            outer_k: int,
            inner_lbls: list[int],
        ) -> float:
            n_eta = len(_ETA_GRID)
            w_oof = np.empty((n_eta, p_tr.size), dtype=np.float64)
            for j_idx in range(n_inner):
                val_m = inner_f == j_idx
                orig_j = inner_lbls[j_idx]
                key = (outer_k, orig_j) if outer_k < orig_j else (orig_j, outer_k)
                w_raw_j = p_cache.get(key)
                if w_raw_j is None:
                    tr_m = ~val_m
                    w_raw_j = _waterfill_fast(p_tr[tr_m], b_tr[tr_m], n_b, a_v)
                    p_cache[key] = w_raw_j
                bin_val = b_tr[val_m]
                for e_idx, eta in enumerate(_ETA_GRID):
                    if eta == 1.0:
                        w_oof[e_idx, val_m] = 1.0
                    else:
                        w_reg_j = (1.0 - eta) * w_raw_j + eta
                        w_oof[e_idx, val_m] = _normalize_fold_weights(w_reg_j[bin_val])
            best_eta = 1.0
            best_rej = -1
            for e_idx in range(n_eta - 1, -1, -1):
                eta = _ETA_GRID[e_idx]
                rej = _count_bh_rejections(_weighted_pvalues(p_tr, w_oof[e_idx]), a_v)
                if rej > best_rej:
                    best_rej = rej
                    best_eta = eta
            return best_eta

        act = test_mask & np.isfinite(p_vals)
        n_act = int(np.sum(act))
        w_out = np.full(E, np.nan, dtype=np.float64)
        pw_out = np.full(E, np.nan, dtype=np.float64)
        q_out = np.full(E, np.nan, dtype=np.float64)
        bin_out = np.full(E, -1, dtype=np.int64)

        def _fb() -> dict[str, object]:
            if n_act > 0:
                w_out[act] = 1.0
                pw_out[act] = p_vals[act]
                q_out[act] = bh_adjust(p_vals[act])
                bin_out[act] = 0
            return {
                "q_ihw": q_out,
                "weights": w_out,
                "rejected": np.isfinite(q_out) & (q_out <= alpha_v),
                "p_weighted": pw_out,
                "bin_ids": bin_out,
                "n_bins": 1 if n_act > 0 else 0,
                "alpha": alpha_v,
                "used_fallback": True,
            }

        if n_act < 2 * min_bin_i:
            return _fb()
        act_idx = np.flatnonzero(act)
        p_act = p_vals[act_idx]
        cov_act = cov_vals[act_idx].copy()
        fin_c = np.isfinite(cov_act)
        if not np.any(fin_c):
            return _fb()
        if not np.all(fin_c):
            cov_act[~fin_c] = float(np.median(cov_act[fin_c]))
        bin_act, n_bins_a = _assign_covariate_bins(cov_act, n_bins=None, min_bin_size=min_bin_i, n_folds=n_folds_i)
        if n_bins_a < 2:
            return _fb()

        # Assign whole splicing clusters atomically in canonical row-order-independent rank order
        cl_act = sp_inv[act_idx]
        uniq_ca, inv_ca = np.unique(cl_act, return_inverse=True)
        n_ca = int(uniq_ca.size)
        if n_ca < n_folds_i:
            return _fb()
        # Canonical per-cluster signature independent of row order: (mean_cov, sum_n, count_rows, sum_k2)
        cl_cnt = np.bincount(inv_ca, minlength=n_ca).astype(np.float64)
        cl_cov_mean = np.bincount(inv_ca, weights=cov_act, minlength=n_ca) / np.maximum(cl_cnt, 1.0)
        cl_n_tot = np.bincount(inv_ca, weights=sum_n_all[act_idx], minlength=n_ca)
        cl_k_sq = np.bincount(inv_ca, weights=sum_k_all[act_idx] * sum_k_all[act_idx], minlength=n_ca)
        cl_order = np.lexsort((
            np.round(cl_k_sq, 6),
            cl_cnt,
            np.round(cl_n_tot, 6),
            np.round(cl_cov_mean, 12),
        ))
        cl_fold = np.empty(n_ca, dtype=np.int64)
        cl_fold[cl_order] = np.arange(n_ca, dtype=np.int64) % n_folds_i
        fold_ids = cl_fold[inv_ca]

        # Verify each fold has non-empty training/holdout representation
        if np.any(np.bincount(fold_ids, minlength=n_folds_i) == 0):
            return _fb()

        w_act = np.ones(n_act, dtype=np.float64)
        pair_cache: dict[tuple[int, int], np.ndarray] = {}
        for k_f in range(n_folds_i):
            hold_m = fold_ids == k_f
            train_m = ~hold_m
            p_tr = p_act[train_m]
            b_tr = bin_act[train_m]
            other_f = [j for j in range(n_folds_i) if j != k_f]
            f_tr_orig = fold_ids[train_m]
            inner_f = np.where(f_tr_orig < k_f, f_tr_orig, f_tr_orig - 1)
            eta_k = _select_eta_fast(
                p_tr, b_tr, inner_f, n_folds_i - 1, n_bins_a, alpha_v, pair_cache, k_f, other_f
            )
            if eta_k == 1.0:
                w_act[hold_m] = 1.0
            else:
                w_raw_k = _waterfill_fast(p_tr, b_tr, n_bins_a, alpha_v)
                w_reg_k = (1.0 - eta_k) * w_raw_k + eta_k
                w_act[hold_m] = _normalize_fold_weights(w_reg_k[bin_act[hold_m]])

        pw_act = _weighted_pvalues(p_act, w_act)
        q_act = bh_adjust(pw_act)
        w_out[act_idx] = w_act
        pw_out[act_idx] = pw_act
        q_out[act_idx] = q_act
        bin_out[act_idx] = bin_act
        return {
            "q_ihw": q_out,
            "weights": w_out,
            "rejected": np.isfinite(q_out) & (q_out <= alpha_v),
            "p_weighted": pw_out,
            "bin_ids": bin_out,
            "n_bins": int(n_bins_a),
            "alpha": alpha_v,
            "used_fallback": False,
        }

    ihw_res = _cluster_grouped_ihw(p_raw, cov_ihw, testable, float(alpha_fdr))
    q_ihw = np.asarray(ihw_res["q_ihw"], dtype=np.float64)
    emp_null = efron_empirical_null(p_raw, delta_logit, testable=testable)

    # Vectorized collection of pure J_c == 2 clusters for library-size-anchored primary-driver attribution
    # (uses only groups present in each block's covered columns for exact uncovered-group invariance!)
    j2_blocks_all: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object], np.ndarray, np.ndarray]] = []
    for blk in blocks:
        is_j2_b = blk["is_pure_j2"]
        if not np.any(is_j2_b):
            continue
        j2_pos = np.flatnonzero(is_j2_b)
        offsets_b = blk["offsets"]
        ev_map_b = blk["ev_map"]
        r0_b = ev_map_b[offsets_b[j2_pos]]
        r1_b = ev_map_b[offsets_b[j2_pos] + 1]
        ci_b = blk["cl_idx"][j2_pos]
        if grp_inv is not None and k_groups > 1:
            g_pres = np.unique(grp_inv[blk["cols"]])
            phi_j2_b = np.median(phi_trend_cl[np.ix_(ci_b, g_pres)], axis=1)
        else:
            phi_j2_b = phi_trend_cl[ci_b, 0]
        j2_blocks_all.append(
            (r0_b, r1_b, blk["cols"], blk["basis"], phi_j2_b, d0_cl[ci_b])
        )
    blocks.clear()

    p_cand_j2 = np.minimum(
        np.where(np.isfinite(p_raw), p_raw, 1.0),
        np.where(np.isfinite(p_comp), p_comp, 1.0),
    )
    primary_driver_mask, lib_lfc, lib_p_raw = _attribute_j2_primary_drivers(
        K_raw, lib_arr, j2_blocks_all, E, testable, p_cand=p_cand_j2, p_thresh=0.05
    )
    # Monotone p-value masking (keeps exact full testable pool m & cross-fitted IHW weights ->
    # strictly guarantees q_primary >= q_bh and q_primary_ihw >= q_ihw pointwise!)
    p_primary = np.where(testable, np.where(primary_driver_mask, p_raw, 1.0), np.nan)
    q_primary = bh_adjust(p_primary)
    sig_primary = np.isfinite(q_primary) & (q_primary <= float(alpha_fdr))
    w_ihw = np.asarray(ihw_res["weights"], dtype=np.float64)
    p_primary_w = np.where(
        testable,
        np.where(
            np.isfinite(w_ihw) & (w_ihw > 0.0),
            np.minimum(p_primary / np.maximum(w_ihw, 1e-300), 1.0),
            1.0,
        ),
        np.nan,
    )
    q_primary_ihw = bh_adjust(p_primary_w)
    sig_primary_ihw = np.isfinite(q_primary_ihw) & (q_primary_ihw <= float(alpha_fdr))

    stage_r_ids = gene_ids if gene_ids is not None else cluster_ids
    stage_r = None
    if stage_r_ids is not None:
        reuse_sp = (stage_r_ids is eff_sp_ids) and (eff_sp_ids is not None)
        stage_r = stage_r_gene_dtu(
            p_raw,
            gene_ids=stage_r_ids,
            alpha=float(alpha_fdr),
            method=stage_r_method,
            _pre_factored=(uniq_sp, sp_inv) if reuse_sp else None,
        )

    if case_mask is None:
        case_mask = inferred_case_g
    if ctrl_mask is None:
        ctrl_mask = inferred_ctrl_g

    aberrant = None
    if case_mask is not None and ctrl_mask is not None:
        aberrant = detect_aberrant_splicing_drivers(
            k_inc=K_raw,
            n_tot=N_eff_row,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            clusters=clusters,
            delta_psi_robust=np.where(np.isfinite(delta_psi), delta_psi, 0.0),
            valid_event=valid_event,
            alpha_fdr=float(alpha_fdr),
        )

    # --- Step 8: Unified DonorEvidence Ledger & Optional Exact Randomization ---
    # Strictly arm-blind covered sample mask, null-fit convergence mask, and J==2 1-sample symmetry mask
    donor_evidence_obj, exact_rand_res, p_exact_out, p_mid_out, q_exact_out = (
        _build_splicing_donor_evidence_and_exact(
            sample_scores_unsigned=sample_scores_ev,
            sample_scores_signed=sample_scores_signed_ev,
            X_arr=X_arr,
            c_arr=c_arr,
            cov_sample_mask=any_cov_null_cm,
            cl_ids=cl_ids,
            n_clusters=n_sample_clusters,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            testable=testable,
            exact_perm=bool(exact_perm),
            max_perms=int(max_perms),
            perm_seed=int(perm_seed),
            feature_ids=feature_ids,
            donor_ids=donor_ids,
            method_name="ql_cm",
            backend=backend,
            n_threads=int(n_threads),
            exact_valid_mask=valid_null_ev & conv_null_ev,
            exact_sym_1sample_mask=(cl_n_cats_null[sp_inv] == 2),
        )
        if (return_donor_evidence or exact_perm)
        else (None, None, None, None, None)
    )

    phi_trend_ev = phi_trend_cl[sp_inv]
    fit_dict = {
        "beta": beta_out,
        "delta_logit": delta_logit,
        "se_logit": se_logit,
        "delta_psi": delta_psi,
        "psi_ctrl": psi_ctrl,
        "psi_case": psi_case,
        "t_stat": t_stat,
        "f_stat": f_stat,
        "delta_deviance": dd_add,
        "delta_deviance_comp": dd_comp,
        "cl_dev_null": cl_dev_null,
        "cl_dev_full": cl_dev_full,
        "cl_df_resid": cl_df_resid,
        "cl_s2_raw": s2_cl_raw,
        "cl_s2_post": s2_cl_post,
        "cl_df_post": df_cl_post,
        "df_eff": df_eff_final,
        "df_resid": df_resid_ev,
        "df_prior": d0_ev,
        "d0_global": float(d0_global),
        "s2_ql_raw": s2_ql_raw_ev,
        "s2_ql_post": s2_ql_post_ev,
        "prior_ql": prior_ev,
        "cluster_depth_a": a_depth_cl,
        "abundance_trend": bool(abundance_trend),
        "trend_mode": str(trend_mode),
        "bin_floor": bin_floor_ev,
        "cl_bin_floor": cl_bin_floor,
        "w_null": w_null_ev,
        "phi_trend": phi_trend_ev,
        "phi_trend_null": phi_trend_null_cl[sp_inv] if phi_trend_null_cl is not None else None,
        "r_hc2": r_hc2_ev,
        "df_hc2_null": df_hc2_ev,
        "v_model_null": v_model_ev,
        "bf_w": bf_w_out,
        "bf_w_prior": float(bf_w_prior),
        "s2_act": s2_act_ev,
        "df_act": df_act_ev,
        "p_bb_cond": p_bb_cond,
        "p_raw": p_raw,
        "p_comp": p_comp,
        "p_cluster": p_cluster,
        "q_cluster": q_cluster,
        "cluster_ids_unique": uniq_sp,
        "testable": testable,
        "valid_event": valid_event,
        "is_contrast_sep": is_csep_ev,
        "has_boundary": has_bd_ev,
        "cluster_replicated": cl_rep_ev,
        "matrix_eb_cr2": meb_info,
        "converged": conv_ev,
    }

    out_res: dict[str, object] = {
        "delta_logit": delta_logit,
        "lfc_logit": delta_logit,
        "se_logit": se_logit,
        "delta_psi": delta_psi,
        "dpsi": delta_psi,
        "psi_ctrl": psi_ctrl,
        "psi_case": psi_case,
        "t_stat": t_stat,
        "f_stat": f_stat,
        "delta_deviance": dd_add,
        "df_eff": df_eff_final,
        "df_resid": df_resid_ev,
        "df_prior": d0_ev,
        "s2_ql_raw": s2_ql_raw_ev,
        "s2_ql_post": s2_ql_post_ev,
        "w_null": w_null_ev,
        "phi_trend": phi_trend_ev,
        "r_hc2": r_hc2_ev,
        "df_hc2_null": df_hc2_ev,
        "bf_w": bf_w_out,
        "p_bb_cond": p_bb_cond,
        "p_raw": p_raw,
        "q_bh": q_bh,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "q_ihw": q_ihw,
        "ihw": ihw_res,
        "primary_driver_mask": primary_driver_mask,
        "p_primary": p_primary,
        "q_primary": q_primary,
        "sig_primary": sig_primary,
        "q_primary_ihw": q_primary_ihw,
        "sig_primary_ihw": sig_primary_ihw,
        "lib_lfc": lib_lfc,
        "lib_p_raw": lib_p_raw,
        "p_cluster": p_cluster,
        "q_cluster": q_cluster,
        "testable": testable,
        "valid_event": valid_event,
        "is_contrast_sep": is_csep_ev,
        "has_boundary": has_bd_ev,
        "p_emp_null": emp_null["p_empirical"],
        "q_emp_null": emp_null["q_empirical"],
        "empirical_null": emp_null,
        "stageR": stage_r,
        "stage_r": stage_r,
        "aberrant_drivers": aberrant,
        "donor_evidence": donor_evidence_obj,
        "method": "ql_cm",
        "fit": fit_dict,
    }
    if exact_perm:
        out_res["p_exact"] = p_exact_out
        out_res["p_mid"] = p_mid_out
        out_res["q_exact"] = q_exact_out
        out_res["exact_randomization"] = exact_rand_res
    return out_res


# ---------------------------------------------------------------------------
# 7. End-to-End Splicing / DTU Pipeline
# ---------------------------------------------------------------------------

def _infer_binary_masks(
    X: np.ndarray,
    contrast: np.ndarray,
    covered: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Select observed rows belonging to the same arms used for marginal PSI."""
    observed = np.ones(len(X), bool) if covered is None else covered
    arms = _contrast_arms(X[observed] if observed.any() else X, contrast)
    matched = None if arms else _matched_arm_masks(X[observed], contrast)
    if matched is not None:
        case, ctrl = np.zeros(len(X), bool), np.zeros(len(X), bool)
        case[observed], ctrl[observed] = matched
        return case, ctrl
    if not arms:
        return None, None
    case = np.ones(X.shape[0], dtype=bool)
    ctrl = case.copy()
    for j, (baseline, treatment) in arms.items():
        if baseline == treatment:
            case &= X[:, j] == baseline
            ctrl &= X[:, j] == baseline
        else:
            in_case = abs(X[:, j] - treatment) < abs(X[:, j] - baseline)
            case &= in_case
            ctrl &= ~in_case
    return case, ctrl


def run_splicing_de(
    k_inc: np.ndarray,
    n_tot: np.ndarray | None,
    X: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    gene_ids: np.ndarray | list[str] | None = None,
    case_mask: np.ndarray | None = None,
    ctrl_mask: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = True,
    alpha_fdr: float = 0.05,
    max_iter: int = 25,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    firth_separation_guard: bool = True,
    backend: str = "auto",
    n_threads: int = 0,
    stage_r_method: str = "generic",
    method: str = "huber_bb",
    cluster_ids: np.ndarray | list[str] | None = None,
    lib_sizes: np.ndarray | None = None,
    robust_hc2: bool = True,
    abundance_trend: bool = True,
    trend_mode: str = "natural_spline",
    ihw_covariate: np.ndarray | None = None,
    exact_perm: bool = False,
    return_donor_evidence: bool = False,
    max_perms: int = 131072,
    perm_seed: int = 0,
    feature_ids: np.ndarray | list[str] | None = None,
    donor_ids: np.ndarray | list[str] | None = None,
) -> dict[str, object]:
    """Run the splicing pipeline with generic or exhaustive DTU stage-wise confirmation.

    ``method="huber_bb"`` (default, aliases ``"wald"``, ``"bb_cr2"``) runs the Huberized
    Quasi-Beta-Binomial CR2 Wald GLM (``fit_huber_bb_glm``). ``method="ql_bb"`` dispatches
    to the Beta-Binomial Quasi-Deviance LRT + Trended Robust EB engine
    (``run_splicing_ql_bb_de``). ``method="ql_cm"`` dispatches to the v3.0 Cluster-Intrinsic
    Quasi-Multinomial CR2 Splicing Engine (``run_splicing_ql_cm_de``).

    Optional ``ihw_covariate`` (for ``ql_cm`` / ``ql_bb``) must be strictly null-ancillary
    (condition-pooled counts or fixed external annotation; never contrast outputs or
    evaluation cryptic labels).
    """
    if method == "ql_bb":
        _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
        if isinstance(max_iter, (bool, np.bool_)) or int(max_iter) < 1:
            raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
        if isinstance(tol, (bool, np.bool_)) or not (math.isfinite(float(tol)) and float(tol) > 0.0):
            raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
        return run_splicing_ql_bb_de(
            k_inc=k_inc,
            n_tot=n_tot,
            X=X,
            contrast=contrast,
            groups=groups,
            clusters=clusters,
            gene_ids=gene_ids,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            alpha_fdr=alpha_fdr,
            max_iter=int(max_iter),
            tol=min(float(tol), 1e-10),
            backend=backend,
            n_threads=n_threads,
            stage_r_method=stage_r_method,
            ihw_covariate=ihw_covariate,
            exact_perm=exact_perm,
            return_donor_evidence=return_donor_evidence,
            max_perms=max_perms,
            perm_seed=perm_seed,
            feature_ids=feature_ids,
            donor_ids=donor_ids,
        )
    if method == "ql_cm":
        _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
        if isinstance(max_iter, (bool, np.bool_)) or int(max_iter) < 1:
            raise ValueError(f"max_iter must be an integer >= 1, got {max_iter!r}.")
        if isinstance(tol, (bool, np.bool_)) or not (math.isfinite(float(tol)) and float(tol) > 0.0):
            raise ValueError(f"tol must be a positive finite float, got {tol!r}.")
        return run_splicing_ql_cm_de(
            k_inc=k_inc,
            n_tot=n_tot,
            X=X,
            contrast=contrast,
            cluster_ids=cluster_ids,
            groups=groups,
            clusters=clusters,
            gene_ids=gene_ids,
            lib_sizes=lib_sizes,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            alpha_fdr=alpha_fdr,
            robust_hc2=robust_hc2,
            abundance_trend=abundance_trend,
            trend_mode=trend_mode,
            max_iter=max(int(max_iter), 50) if max_iter == 25 else int(max_iter),
            tol=min(float(tol), 1e-10),
            backend=backend,
            n_threads=n_threads,
            stage_r_method=stage_r_method,
            ihw_covariate=ihw_covariate,
            exact_perm=exact_perm,
            return_donor_evidence=return_donor_evidence,
            max_perms=max_perms,
            perm_seed=perm_seed,
            feature_ids=feature_ids,
            donor_ids=donor_ids,
        )
    if method not in ("huber_bb", "wald", "bb_cr2"):
        raise ValueError(
            f"method must be one of 'huber_bb', 'wald', 'bb_cr2', 'ql_bb', or 'ql_cm', got {method!r}."
        )

    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)

    fit = fit_huber_bb_glm(
        k_inc=k_inc,
        n_tot=n_tot,
        X=X_arr,
        contrast=c_arr,
        groups=groups,
        clusters=clusters,
        c_huber=c_huber,
        use_sample_weights=use_sample_weights,
        max_iter=max_iter,
        tol=tol,
        eb_small_n_threshold=eb_small_n_threshold,
        firth_separation_guard=firth_separation_guard,
        backend=backend,
        n_threads=n_threads,
    )

    p_raw = fit["p_raw"]
    q_bh = bh_adjust(p_raw)
    testable_sp = fit.get("testable", np.isfinite(p_raw) & (fit["se_logit"] < 9e5))
    emp_null = efron_empirical_null(p_raw, fit["delta_logit"], testable=testable_sp)

    stage_r = None
    if gene_ids is not None:
        stage_r = stage_r_gene_dtu(p_raw, gene_ids=gene_ids, alpha=alpha_fdr, method=stage_r_method)

    if case_mask is None or ctrl_mask is None:
        covered = np.any((np.asarray(n_tot) > 0) & np.isfinite(p_raw)[:, None], axis=0)
        inferred_case, inferred_ctrl = _infer_binary_masks(X_arr, c_arr, covered)
        if case_mask is None:
            case_mask = inferred_case
        if ctrl_mask is None:
            ctrl_mask = inferred_ctrl

    aberrant = None
    if case_mask is not None and ctrl_mask is not None:
        aberrant = detect_aberrant_splicing_drivers(
            k_inc=k_inc,
            n_tot=n_tot,
            case_mask=case_mask,
            ctrl_mask=ctrl_mask,
            clusters=clusters,
            delta_psi_robust=fit["delta_psi"],
            valid_event=fit["valid_event"],
            alpha_fdr=alpha_fdr,
        )

    return {
        "delta_logit": fit["delta_logit"],
        "se_logit": fit["se_logit"],
        "delta_psi": fit["delta_psi"],
        "psi_ctrl": fit["psi_ctrl"],
        "psi_case": fit["psi_case"],
        "t_stat": fit["t_stat"],
        "df_eff": fit["df_eff"],
        "p_raw": p_raw,
        "q_bh": q_bh,
        "p_emp_null": emp_null["p_empirical"],
        "q_emp_null": emp_null["q_empirical"],
        "empirical_null": emp_null,
        "stageR": stage_r,
        "aberrant_drivers": aberrant,
        "fit": fit,
    }


__all__ = [
    "bb_huber_moments_vec",
    "bb_huber_moments_ext_vec",
    "bb_huber_bread_sensitivity",
    "bb_profile_lrt",
    "bb_cond_tail_dispatch",
    "generate_splicing_feature_receipt",
    "estimate_robust_group_bb_dispersions",
    "estimate_splicing_sample_weights",
    "fit_huber_bb_glm",
    "stage_r_gene_dtu",
    "detect_aberrant_splicing_drivers",
    "run_splicing_ql_bb_de",
    "run_splicing_ql_cm_de",
    "run_splicing_de",
]
