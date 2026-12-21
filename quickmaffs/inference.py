"""Layer 4: Adaptive Cauchy LFC Shrinkage (apeglm-style), Efron Empirical Null,
Freedman-Lane Permutation Calibration Certificate, and Parallel Subpopulation/Tail Detector."""
from __future__ import annotations

import math
import warnings

import numpy as np

from ._design import exclusive_levels
from .native_backend import (
    _validate_unit_ids,
    cauchy_shrink_native,
    has_core_symbol,
    hypergeom_sf_native,
    norm_isf_native,
    norm_sf_native,
)

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_sf(z: np.ndarray, n_threads: int = 0) -> np.ndarray:
    if has_core_symbol("quickmaffs_norm_sf_f64"):
        return norm_sf_native(z, n_threads=n_threads)
    from ._special import norm_sf

    return norm_sf(np.asarray(z, dtype=float))


def _norm_isf(p: np.ndarray, n_threads: int = 0) -> np.ndarray:
    if has_core_symbol("quickmaffs_norm_isf_f64"):
        return norm_isf_native(p, n_threads=n_threads)
    from ._special import norm_sf

    # Pure-NumPy Acklam rational approximation + 2 Halley refinements for Phi^{-1}(1 - p)
    arr = np.asarray(p, dtype=np.float64)
    scalar = arr.ndim == 0
    pv = np.atleast_1d(arr).astype(np.float64, copy=False)
    out = np.full_like(pv, np.nan)
    out[pv == 0.0] = np.inf
    out[pv == 1.0] = -np.inf
    valid = np.isfinite(pv) & (pv > 0.0) & (pv < 1.0)
    if np.any(valid):
        # q = 1 - p for upper tail: Phi^{-1}(1 - p) = -Phi^{-1}(p)
        u = pv[valid]
        a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
        b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01)
        c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
        d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
        p_low = 0.02425
        z = np.empty_like(u)
        lo = u < p_low
        hi = u > 1.0 - p_low
        mid = ~(lo | hi)
        if np.any(lo):
            q = np.sqrt(-2.0 * np.log(u[lo]))
            z[lo] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        if np.any(hi):
            q = np.sqrt(-2.0 * np.log(1.0 - u[hi]))
            z[hi] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        if np.any(mid):
            q = u[mid] - 0.5
            r = q * q
            z[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        # Negate because z above is Phi^{-1}(u) and we want Phi^{-1}(1 - u)
        x = -z
        # 2 Halley refinements for full float64 precision (except extreme underflow tails)
        for _ in range(2):
            pdf = np.exp(-0.5 * np.minimum(x * x, 700.0)) * _INV_SQRT_2PI
            ok_h = pdf > 1e-290
            if not np.any(ok_h):
                break
            err = norm_sf(x[ok_h]) - u[ok_h]
            step = err / pdf[ok_h]
            x[ok_h] = x[ok_h] + step / np.maximum(1.0 - 0.5 * x[ok_h] * step, 0.25)
        out[valid] = x
    return float(out[0]) if scalar else out


def _minimize_bounded_1d(fn, lo: float, hi: float, n_iter: int = 70) -> float:
    """Zero-dependency golden-section minimizer for smooth unimodal 1D objectives."""
    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    inv_phi2 = (3.0 - math.sqrt(5.0)) * 0.5
    a, b = float(lo), float(hi)
    h = b - a
    c = a + inv_phi2 * h
    d = a + inv_phi * h
    fc = fn(c)
    fd = fn(d)
    for _ in range(n_iter):
        if fc < fd:
            b, d, fd = d, c, fc
            h = inv_phi * h
            c = a + inv_phi2 * h
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            h = inv_phi * h
            d = a + inv_phi * h
            fd = fn(d)
    return 0.5 * (a + b)


def _validated_pvalues(values):
    p = np.asarray(values, dtype=np.float64)
    if np.any(np.isfinite(p) & ((p < 0) | (p > 1))):
        raise ValueError("Finite p-values must be in [0, 1].")
    return p


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaN positions."""
    p = _validated_pvalues(p_values)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q = pv[order] * (m / ranks)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = q[inv]
    return out


def adaptive_cauchy_shrinkage(
    beta_hat: np.ndarray,
    se_hat: np.ndarray,
    lfc_threshold: float = 0.0,
    testable: np.ndarray | None = None,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Adaptive heavy-tailed Cauchy prior shrinkage (apeglm-style; Zhu, Ibrahim, & Love 2019, PMC6581436).

    Fits prior scale S via Efron-Morris empirical Bayes equation (3)-(4) of apeglm,
    computes exact Gaussian-likelihood + Cauchy(0, S) posterior mode (MAP) and
    Laplace posterior SD, then computes local false sign rate (lfsr),
    local false-sign-or-small rate (lfsosr), and aggregate s-values. The optional
    testable mask controls prior estimation and ranking. All finite effects
    with finite nonnegative SEs are eligible when the mask is omitted.
    """
    if use_native and has_core_symbol("quickmaffs_cauchy_shrink_f64"):
        nat = cauchy_shrink_native(
            beta_hat,
            se_hat,
            lfc_threshold=lfc_threshold,
            testable=testable,
            n_threads=n_threads,
        )
        if nat is not None:
            return nat
    b = np.asarray(beta_hat, dtype=np.float64)
    se_in = np.asarray(se_hat, dtype=np.float64)
    b, se_in = np.broadcast_arrays(b, se_in)
    shape = b.shape
    b, se_in = b.ravel(), se_in.ravel()
    valid = np.isfinite(b) & np.isfinite(se_in) & (se_in >= 0.0)
    eligible = valid.copy()
    if testable is not None:
        eligible &= np.broadcast_to(np.asarray(testable, dtype=bool), shape).ravel()
    observed = b
    exact = valid & (se_in == 0)
    em_mask = eligible & ~exact
    scale = float(np.median(se_in[em_mask].astype(np.longdouble))) if em_mask.any() else 1.0
    peak = max(np.max(abs(b[em_mask]), initial=0.), np.max(se_in[em_mask], initial=0.))
    # The posterior cubic discriminant involves sixth powers.
    if (peak / np.longdouble(scale) > 1e49 or
            np.min(se_in[em_mask], initial=scale) / np.longdouble(scale) < 1e-99):
        b = b.astype(np.longdouble)
        se_in = se_in.astype(np.longdouble)
    b = np.where(em_mask, b, 0.) / scale
    s = np.where(em_mask, se_in, scale) / scale
    s2 = s * s

    # Efron-Morris fixed-point for prior variance A = S^2 (finite, non-degenerate entries only)
    if np.any(em_mask):
        bv = b[em_mask]
        s2v = s2[em_mask]
        excess = bv * bv - s2v
        A = 1e-4
        upper = np.max(excess)
        if upper > A:
            # The score has the sign of sum((excess-A)/(v+A)^2).
            # Bound each term on the entire interval. Its derivative has
            # numerator A-v-2*excess, so a derivative bound can also certify
            # a single root. Shared denominator scaling keeps the bounds finite.
            knots = np.unique(np.clip(np.r_[np.geomspace(A, upper, 64), s2v, excess], A, upper))
            candidates = [A, upper]
            intervals = [(A, upper)]
            def score(value):
                den = s2v + value
                return np.sum(((excess - value) / den) * (den.min() / den))

            while intervals:
                left, right = intervals.pop()
                dl, dr = s2v + left, s2v + right
                wl, wr = dl.min() / dl, dl.min() / dr
                low, high = excess - right, excess - left
                if (np.sum(low * np.where(low < 0, wl, wr)**2) > 0 or
                        np.sum(high * np.where(high > 0, wl, wr)**2) < 0):
                    continue
                dl_num, dr_num = left - s2v - 2*excess, right - s2v - 2*excess
                decreasing = np.sum(dr_num * np.where(dr_num > 0, wl, wr)**3) < 0
                increasing = np.sum(dl_num * np.where(dl_num < 0, wl, wr)**3) > 0
                if increasing:
                    continue  # At most one minimum, so a maximum is at a boundary.
                if decreasing:
                    sl, sr = score(left), score(right)
                    if sl >= 0 >= sr:
                        lo, hi = left, right
                        for _ in range(60):
                            mid = np.sqrt(lo) * np.sqrt(hi)
                            if score(mid) > 0:
                                lo = mid
                            else:
                                hi = mid
                        candidates.append(0.5 * lo + 0.5 * hi)
                    continue
                if right - left <= 1e-12 * left:
                    candidates.append(0.5 * left + 0.5 * right)
                    continue
                i, j = np.searchsorted(knots, left, side="right"), np.searchsorted(knots, right)
                mid = knots[(i+j)//2] if i < j else np.sqrt(left)*np.sqrt(right)
                intervals.extend(((left, mid), (mid, right)))

            def log_likelihood(variance):
                denom = s2v + variance
                return -0.5 * np.sum(np.log(denom) + bv * bv / denom)

            A = max(candidates, key=log_likelihood)
    else:
        A = 0.05
    S = np.sqrt(A)
    S2 = S * S

    # Maximize log posterior: L(beta) = -0.5*(beta - b)^2 / s^2 - log(1 + beta^2 / S^2)
    # By symmetry, global MAP has sign(b) and x = |beta_map| in [0, |b|] solving:
    #   f(x) = x^3 - |b|*x^2 + (S^2 + 2*s^2)*x - |b|*S^2 = (x - |b|)*(x^2 + S^2) + 2*s^2*x = 0.
    # Solving for x >= 0 + asymptotic small-root initialization + safeguarded Newton polish
    # eliminates Cardano u_c + v_c + b/3 catastrophic cancellation and sign flips!
    b_safe = np.where(eligible, b, 0.0)
    abs_b = np.abs(b_safe)
    s2_safe = np.where(valid, s2, 1.0)

    x_root = np.zeros_like(abs_b)
    asymp = (2.0 * s2_safe) > (100.0 * (abs_b * abs_b + S2))
    if np.any(asymp):
        x_root[asymp] = abs_b[asymp] * (S2 / (S2 + 2.0 * s2_safe[asymp]))

    reg = (~asymp) & (abs_b > 0.0)
    if np.any(reg):
        ab_r = abs_b[reg]
        s2_r = s2_safe[reg]
        p_cub = (S2 + 2.0 * s2_r) - (ab_r * ab_r) / 3.0
        q_cub = -2.0 * (ab_r ** 3) / 27.0 + ab_r * (S2 + 2.0 * s2_r) / 3.0 - ab_r * S2
        disc = (0.5 * q_cub) ** 2 + (p_cub / 3.0) ** 3

        xr = np.zeros_like(ab_r)
        m1 = disc >= 0.0
        if np.any(m1):
            sd_d = np.sqrt(disc[m1])
            hq = -0.5 * q_cub[m1]
            # Cancellation-free primary cube root + Vieta identity u*v = -p/3
            t_dom = np.where(hq >= 0.0, np.cbrt(hq + sd_d), np.cbrt(hq - sd_d))
            safe_t = np.where(np.abs(t_dom) > 1e-30, t_dom, 1.0)
            u_plus_v = np.where(np.abs(t_dom) > 1e-30, t_dom - (p_cub[m1] / 3.0) / safe_t, 0.0)
            xr[m1] = np.clip(u_plus_v + ab_r[m1] / 3.0, 0.0, ab_r[m1])

        m3 = ~m1
        if np.any(m3):
            pm = p_cub[m3]
            qm = q_cub[m3]
            bm = ab_r[m3]
            s2m = s2_r[m3]
            r_c = 2.0 * np.sqrt(np.maximum(-pm / 3.0, 0.0))
            arg = np.clip((3.0 * qm) / (pm * r_c - 1e-300), -1.0, 1.0)
            phi_c = np.arccos(arg) / 3.0
            roots = np.clip(
                np.stack(
                    [
                        r_c * np.cos(phi_c) + bm / 3.0,
                        r_c * np.cos(phi_c - 2.0 * np.pi / 3.0) + bm / 3.0,
                        r_c * np.cos(phi_c - 4.0 * np.pi / 3.0) + bm / 3.0,
                    ],
                    axis=0,
                ),
                0.0,
                bm[None, :],
            )
            logp = -0.5 * ((roots - bm[None, :]) ** 2) / s2m[None, :] - np.log1p((roots * roots) / S2)
            best_idx = np.argmax(logp, axis=0)
            xr[m3] = roots[best_idx, np.arange(len(bm))]

        x_root[reg] = xr

    # 3 safeguarded Newton polish steps on factored f(x) = (x - |b|)*(x^2 + S^2) + 2*s^2*x
    nz_b = abs_b > 0.0
    if np.any(nz_b):
        xn = x_root[nz_b]
        abn = abs_b[nz_b]
        s2n = s2_safe[nz_b]
        lp_cur = -0.5 * ((xn - abn) ** 2) / s2n - np.log1p((xn * xn) / S2)
        for _ in range(3):
            fx = (xn - abn) * (xn * xn + S2) + 2.0 * s2n * xn
            dfx = (3.0 * xn - 2.0 * abn) * xn + (S2 + 2.0 * s2n)
            step = np.where(dfx > 1e-30, fx / np.maximum(dfx, 1e-30), 0.0)
            x_cand = np.clip(xn - step, 0.0, abn)
            lp_cand = -0.5 * ((x_cand - abn) ** 2) / s2n - np.log1p((x_cand * x_cand) / S2)
            accept = lp_cand >= (lp_cur - 1e-15)
            xn = np.where(accept, x_cand, xn)
            lp_cur = np.where(accept, lp_cand, lp_cur)
        x_root[nz_b] = np.clip(xn, 0.0, abn)

    beta_map = np.where(valid, np.sign(b_safe) * x_root, np.nan)

    # Laplace posterior SD = 1 / sqrt(-H(beta_map))
    denom = S2 + beta_map * beta_map
    curvature = 1. + 2. * (s2 / denom) * ((S2 - beta_map**2) / denom)
    post_sd = np.where(valid, s / np.sqrt(np.where(curvature > 0., curvature, np.nan)), np.nan)

    # Local false sign rate (lfsr) & local false-sign-or-small rate (lfsosr)
    tau = max(0.0, float(lfc_threshold)) / scale
    abs_bm = np.abs(beta_map)
    s_rank_mask = eligible
    lfsr_raw = _norm_sf(abs_bm / post_sd)
    lfsosr_raw = _norm_sf((abs_bm - tau) / post_sd)
    post_sd[exact] = 0.0
    lfsr_raw[exact] = np.where(observed[exact] == 0., .5, 0.)
    lfsosr_raw[exact] = abs(observed[exact]) <= max(0., lfc_threshold)
    neutral_lfsosr = float(_norm_sf(-tau / max(S, 1e-8))) if tau > 0.0 else 0.5
    lfsr = np.where(s_rank_mask, lfsr_raw, np.where(valid, 0.5, np.nan))
    lfsosr = np.where(s_rank_mask, lfsosr_raw, np.where(valid, neutral_lfsosr, np.nan))

    def _to_svalue(local_rate: np.ndarray, neutral_val: float) -> np.ndarray:
        out = np.where(valid, neutral_val, np.nan)
        idx_fit = np.flatnonzero(s_rank_mask)
        if idx_fit.size == 0:
            return out
        lr = local_rate[idx_fit]
        order = np.argsort(lr, kind="mergesort")
        lr_s = lr[order]
        cum_mean = np.cumsum(lr_s) / np.arange(1, lr_s.size + 1, dtype=np.float64)
        # Tie-order invariance: assign every tied local_rate the cumulative mean at the end of its tie group
        if lr_s.size > 1:
            tie_end = np.empty(lr_s.size, dtype=bool)
            tie_end[:-1] = lr_s[:-1] != lr_s[1:]
            tie_end[-1] = True
            end_pos = np.flatnonzero(tie_end)
            grp_id = np.searchsorted(end_pos, np.arange(lr_s.size))
            cum_mean = cum_mean[end_pos[grp_id]]
        sv_fit = np.empty_like(lr)
        sv_fit[order] = cum_mean
        out[idx_fit] = sv_fit
        return out

    return {
        "lfc_shrunk_log2": np.where(exact, observed, beta_map * scale).reshape(shape),
        "post_sd_log2": (post_sd * scale).reshape(shape),
        "prior_scale": np.array([S * scale], dtype=np.float64),
        "lfsr": lfsr.reshape(shape),
        "lfsosr": lfsosr.reshape(shape),
        "s_value": (_to_svalue(lfsosr, neutral_lfsosr) if tau > 0 else _to_svalue(lfsr, 0.5)).reshape(shape),
    }


def efron_empirical_null(
    p_values: np.ndarray,
    signs: np.ndarray,
    testable: np.ndarray | None = None,
    *,
    n_threads: int = 0,
) -> dict[str, object]:
    """Estimate Efron's empirical null N(mu*, sigma*^2) via central matching (cf. satuRn, PMC9892655).

    Converts two-sided p-values + signs to signed z-scores, excludes untestable/neutralized
    rows (`NaN`, `~testable`, or degenerate `p == 1, sign == 0` / point-mass `p == 1` spikes),
    fits central-bulk location/scale using robust interquartile central matching, computes
    genomic inflation lambda, and returns recalibrated p-values.
    """
    p_raw = _validated_pvalues(p_values)
    s_raw = np.asarray(signs, dtype=np.float64)
    orig_shape = np.broadcast_shapes(p_raw.shape, s_raw.shape)
    p_b = np.broadcast_to(p_raw, orig_shape)
    s_b = np.broadcast_to(s_raw, orig_shape)

    finite = np.isfinite(p_b) & np.isfinite(s_b)
    degen = finite & (p_b >= 1.0 - 1e-12) & (s_b == 0.0)
    if testable is not None:
        t_mask = np.broadcast_to(np.asarray(testable, dtype=bool), orig_shape)
        degen = degen | (finite & (~t_mask))
    surv = finite & (~degen)
    if np.any(surv) and float(np.mean(p_b[surv] >= 1.0 - 1e-12)) > 0.05:
        # Guard against point-mass p == 1.0 spikes (e.g. unreplicated contrasts with nonzero LFC)
        degen = degen | (surv & (p_b >= 1.0 - 1e-12))

    fit_mask = finite & (~degen)
    if not np.any(fit_mask):
        p_empty = np.where(finite, 1.0, np.nan)
        return {
            "mu_star": 0.0,
            "sigma_star": 1.0,
            "lambda_gc": 1.0,
            "p_empirical": p_empty,
            "q_empirical": p_empty.copy(),
            "calibration_warning": False,
        }

    p_fit_in = np.clip(p_b[fit_mask], 1e-300, 1.0 - 1e-15)
    sgn_fit = np.where(s_b[fit_mask] >= 0.0, 1.0, -1.0)
    z_all_fit = _norm_isf(p_fit_in / 2.0, n_threads=n_threads) * sgn_fit
    zv = z_all_fit[np.isfinite(z_all_fit)]
    if len(zv) == 0:
        p_empty = np.where(finite, 1.0, np.nan)
        return {
            "mu_star": 0.0,
            "sigma_star": 1.0,
            "lambda_gc": 1.0,
            "p_empirical": p_empty,
            "q_empirical": p_empty.copy(),
            "calibration_warning": False,
        }

    # Genomic inflation factor lambda = median(z^2) / chi2_1(0.5)
    lam_gc = float(np.median(zv * zv) / 0.454936423119572) if len(zv) > 10 else 1.0

    # Central matching on the middle 60% of z-scores (robust to non-null tails)
    # Truncated normal MLE on [-q, q] where q = 2.0 (or 80th percentile of |z - med|)
    med = float(np.median(zv))
    iqr_sd = float((np.percentile(zv, 75) - np.percentile(zv, 25)) / 1.3489795)
    central = np.abs(zv - med) <= max(1.8 * iqr_sd, 1.5)
    zc = zv[central]
    if len(zc) >= 50:
        # Correct variance of truncated N(mu, sigma^2) on [med - a, med + a]
        a = max(1.8 * iqr_sd, 1.5)
        mu_star = float(np.mean(zc))
        obs_sd = float(np.std(zc))
        # Invert truncated normal variance: Var(Z | |Z| <= t) = 1 - 2*t*phi(t)/(2*Phi(t)-1)
        def _obj(sig: float) -> float:
            t_cut = a / max(sig, 1e-4)
            denom = max(math.erf(t_cut * _INV_SQRT_2), 1e-8)
            pdf_t = _INV_SQRT_2PI * math.exp(-0.5 * t_cut * t_cut)
            var_fac = max(1.0 - 2.0 * t_cut * pdf_t / denom, 1e-6)
            return (sig * math.sqrt(var_fac) - obs_sd) ** 2

        sigma_star = float(_minimize_bounded_1d(_obj, 0.3, 20.0))
    else:
        mu_star, sigma_star = med, max(iqr_sd, 0.5)

    z_recal = (z_all_fit - mu_star) / max(sigma_star, 1e-4)
    p_fit_out = 2.0 * _norm_sf(np.abs(z_recal), n_threads=n_threads)
    q_fit_out = bh_adjust(p_fit_out)

    p_recal = np.full(orig_shape, np.nan, dtype=np.float64)
    q_recal = np.full(orig_shape, np.nan, dtype=np.float64)
    p_recal[degen] = 1.0
    q_recal[degen] = 1.0
    p_recal[fit_mask] = p_fit_out
    q_recal[fit_mask] = q_fit_out

    flag_shift = abs(mu_star) > 0.25
    flag_infl = sigma_star > 1.15
    return {
        "mu_star": mu_star,
        "sigma_star": sigma_star,
        "lambda_gc": lam_gc,
        "p_empirical": p_recal,
        "q_empirical": q_recal,
        "calibration_warning": bool(flag_shift or flag_infl),
    }


def _donor_arms(clusters, case, ctrl):
    """Group each selected observation by donor and arm, keeping paired indices."""
    donor = _validate_unit_ids(clusters, "clusters")
    if donor.shape != case.shape:
        raise ValueError("clusters must contain one identifier per sample.")
    units = []
    indices = []
    for mask in (case, ctrl):
        by_donor = {}
        for i in np.flatnonzero(mask):
            by_donor.setdefault(donor[i], []).append(i)
        indices.append({d: len(units) + j for j, d in enumerate(by_donor)})
        units.extend(by_donor.values())
    left, right = indices
    paired = [(left[d], right[d]) for d in left if d in right]
    return units, np.arange(len(units)) < len(left), paired


def _binom_sf_half_scalar(k_excl: int, n: int) -> float:
    """Exact P(Binomial(n, 0.5) > k_excl) with zero SciPy dependency."""
    if n <= 0:
        return 1.0 if k_excl < 0 else 0.0
    if k_excl < 0:
        return 1.0
    if k_excl >= n:
        return 0.0
    start = k_excl + 1
    log_half_n = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1.0)
    total = 0.0
    for j in range(start, n + 1):
        total += math.exp(lg_n1 - math.lgamma(j + 1.0) - math.lgamma(n - j + 1.0) + log_half_n)
    return min(1.0, max(0.0, total))


def _hypergeom_pmf_vec(k_vals: np.ndarray, total: int, success: int, draws: int) -> np.ndarray:
    """Exact Hypergeometric(M=total, n=success, N=draws) PMF with zero SciPy dependency."""
    out = np.zeros(len(k_vals), dtype=np.float64)
    if total <= 0:
        return out
    lg_denom = math.lgamma(total + 1.0) - math.lgamma(draws + 1.0) - math.lgamma(total - draws + 1.0)
    lg_s = math.lgamma(success + 1.0)
    lg_f = math.lgamma(total - success + 1.0)
    for idx, kv in enumerate(k_vals):
        k_i = int(kv)
        if k_i < 0 or k_i > success or k_i > draws or (draws - k_i) > (total - success):
            continue
        lg_num = (
            lg_s - math.lgamma(k_i + 1.0) - math.lgamma(success - k_i + 1.0)
            + lg_f - math.lgamma(draws - k_i + 1.0) - math.lgamma(total - success - draws + k_i + 1.0)
        )
        out[idx] = math.exp(lg_num - lg_denom)
    return out


def _paired_tail(spikes, valid, case, paired):
    """Conditional upper tail for matched pairs and unmatched independent units (zero SciPy)."""
    left, right = np.array(paired).T
    both = valid[left] & valid[right]
    left, right = left[both], right[both]
    single = valid.copy()
    single[left] = single[right] = False
    discordant = int(np.count_nonzero(spikes[left] != spikes[right]))
    wins = int(np.count_nonzero(spikes[left] & ~spikes[right]))
    draws = int(np.count_nonzero(single & case))
    total = int(np.count_nonzero(single))
    success = int(np.count_nonzero(spikes & single))
    observed = wins + int(np.count_nonzero(spikes & single & case))
    if not total:
        return _binom_sf_half_scalar(observed - 1, discordant)
    k = np.arange(max(0, draws + success - total), min(draws, success) + 1)
    pmf = _hypergeom_pmf_vec(k, total, success, draws)
    sf = np.array([_binom_sf_half_scalar(observed - int(kv) - 1, discordant) for kv in k], dtype=np.float64)
    return min(1.0, max(0.0, float(np.dot(pmf, sf))))


def validate_driver_masks(case, ctrl, n):
    from ._identifiers import _validate_bool_mask
    masks = []
    for values in (case, ctrl):
        mask = _validate_bool_mask(values, "Driver mask", n)
        if np.shape(values) != (n,) or not np.any(mask):
            raise ValueError("Each driver mask must select samples and contain one binary value per sample.")
        masks.append(mask)
    if np.any(masks[0] & masks[1]):
        raise ValueError("Case and control masks must be disjoint.")
    return tuple(masks)


def detect_subpopulation_drivers(
    counts: np.ndarray,
    size_factors: np.ndarray,
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    lfc_robust: np.ndarray,
    quantile_ref: float = 0.95,
    *, log_size_factors=None, clusters=None, threshold_mode: str = "pooled",
) -> dict[str, object]:
    """Parallel Subpopulation / Rare-Driver Tail-Enrichment & Bimodality Detector.

    Surfaces genes driven by a 5-20% outlier subpopulation (e.g., ERBB2 amplification,
    fusion oncogenes) that robust Huber M-estimation intentionally downweights for mean shifts.

    Parameters
    ----------
    threshold_mode : {"pooled", "control"}, default "pooled"
        How the per-gene robust median/MAD spike threshold is anchored:
        - `"pooled"` (default): label-blind median and MAD across all active samples
          (`case_mask | ctrl_mask`), guaranteeing exact finite-sample hypergeometric Type-I
          error calibration under the null. Note that in tumor-heavy cohorts, ectopic
          transcripts activated in >= ~12-15% of all samples inflate the pooled MAD and
          lose power (known ~15% prevalence ceiling of label-blind pooled-MAD detection).
        - `"control"`: opt-in control-referenced median and MAD computed from `ctrl_mask`
          samples only, rescuing 12-30% ectopic subpopulations (e.g. CALCA, CGA, PCSK1)
          in tumor-heavy cohorts. Because the threshold is anchored to control labels,
          inference is exploratory (no longer strictly label-blind); a `UserWarning` is
          emitted when `n_ctrl < 10`.
    """
    if not isinstance(threshold_mode, str):
        raise ValueError(f"threshold_mode must be 'pooled' or 'control', got {threshold_mode!r}.")
    tmode = threshold_mode.strip().lower()
    if tmode not in ("pooled", "control"):
        raise ValueError(f"threshold_mode must be 'pooled' or 'control', got {threshold_mode!r}.")

    Y = np.asarray(counts, dtype=np.float64)
    sf = np.asarray(size_factors, dtype=np.float64)
    if sf.shape != (Y.shape[1],) or np.any(~np.isfinite(sf) | (sf <= 0)):
        raise ValueError("size_factors must have one finite, strictly positive value per sample.")
    log_sf = np.log(sf) if log_size_factors is None else np.asarray(log_size_factors, dtype=float)
    if log_sf.shape not in (sf.shape, Y.shape):
        raise ValueError("Log offsets must have one value per sample or match the count matrix.")
    log_sf = log_sf - log_sf[..., :1]
    log_sf -= log_sf.mean(axis=-1, keepdims=True)
    complete = np.all(np.isfinite(Y) & (Y >= 0) & np.isfinite(log_sf), axis=1)
    Y = np.where(complete[:, None], Y, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_counts = np.log(Y) - log_sf
    G = Y.shape[0]
    if G == 1:
        warnings.warn(
            "detect_subpopulation_drivers was called with G == 1 feature; "
            "Benjamini-Hochberg tail_q collapses to m = 1 with no multi-gene FDR adjustment. "
            "Pass the full feature matrix for genome-wide BH q-values.",
            UserWarning,
            stacklevel=2,
        )

    case_mask, ctrl_mask = validate_driver_masks(case_mask, ctrl_mask, Y.shape[1])
    paired = []
    if clusters is not None:
        units, case_mask, paired = _donor_arms(clusters, case_mask, ctrl_mask)
        log_counts = np.stack([np.logaddexp.reduce(log_counts[:, rows], axis=1) - np.log(len(rows))
                               for rows in units], axis=1)
        ctrl_mask = ~case_mask
    with np.errstate(invalid="ignore"):
        log_norm = np.logaddexp(0., log_counts) / np.log(2.)
    X_case = log_norm[:, case_mask]
    X_ctrl = log_norm[:, ctrl_mask]
    n_case = X_case.shape[1]
    n_ctrl = X_ctrl.shape[1]

    # Arithmetic-mean LFC vs robust LFC divergence (sensitive to 5-15% high-amplitude oncogene spikes!)
    def log_mean_with_pseudocount(mask):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_log = np.logaddexp.reduce(log_counts[:, mask], axis=1) - np.log(mask.sum())
            return np.logaddexp(mean_log, np.log(0.5))
    arith_lfc = (log_mean_with_pseudocount(case_mask) - log_mean_with_pseudocount(ctrl_mask)) / np.log(2.)
    lfc_robust = np.asarray(lfc_robust, dtype=float)
    if lfc_robust.shape == (G, 1):
        lfc_robust = lfc_robust[:, 0]
    if lfc_robust.shape != (G,):
        raise ValueError("lfc_robust must contain one value per gene, with shape (G,) or (G, 1).")
    lfc_gap = arith_lfc - lfc_robust

    if not 0 < quantile_ref < 1:
        raise ValueError("quantile_ref must be between zero and one.")
    if tmode == "control":
        if n_ctrl < 10:
            warnings.warn(
                f"detect_subpopulation_drivers(threshold_mode='control') has only n_ctrl={n_ctrl} "
                "control units (< 10); control-referenced thresholds can inflate false positives when "
                "control counts are small. Prefer threshold_mode='pooled' for exact label-blind calibration.",
                UserWarning,
                stacklevel=2,
            )
        ref_mat = X_ctrl
    else:
        # Condition on the pooled expression distribution before assigning labels.
        ref_mat = log_norm[:, case_mask | ctrl_mask]
    median = np.median(ref_mat, axis=1)
    mad = 1.4826 * np.median(np.abs(ref_mat - median[:, None]), axis=1)
    # A robust upper reference quantile and a two-SD spike margin.
    thresh = median + np.maximum(1., (2. + float(_norm_isf(np.array([1. - quantile_ref]))[0])) * mad)

    k_case = np.sum(X_case > thresh[:, None], axis=1)
    k_ctrl = np.sum(X_ctrl > thresh[:, None], axis=1)
    tail_frac_case = k_case / max(n_case, 1)
    tail_frac_ctrl = k_ctrl / max(n_ctrl, 1)

    # One-sided Fisher exact test for excess upper-tail activation in cases (OpenMP C-ABI fast path)
    tail_p = np.ones(G, dtype=np.float64)
    cand = np.flatnonzero(k_case > 0)
    if len(cand) > 0:
        if has_core_symbol("quickmaffs_hypergeom_sf_f64"):
            a_c = k_case[cand].astype(np.int64)
            b_c = (n_case - k_case[cand]).astype(np.int64)
            c_c = k_ctrl[cand].astype(np.int64)
            d_c = (n_ctrl - k_ctrl[cand]).astype(np.int64)
            tail_p[cand] = hypergeom_sf_native(a_c, b_c, c_c, d_c)
        else:
            # Pure-Python exact log-gamma one-sided Fisher/hypergeometric upper tail (zero SciPy)
            lg = math.lgamma
            for g in cand:
                a_i = int(k_case[g])
                b_i = int(n_case - a_i)
                c_i = int(k_ctrl[g])
                d_i = int(n_ctrl - c_i)
                n1 = a_i + b_i
                k_tot = a_i + c_i
                n_tot = n1 + c_i + d_i
                x_hi = min(n1, k_tot)
                if a_i <= max(0, n1 + k_tot - n_tot):
                    tail_p[g] = 1.0
                    continue
                if a_i > x_hi:
                    tail_p[g] = 0.0
                    continue
                log_denom = lg(n_tot + 1) - lg(n1 + 1) - lg(n_tot - n1 + 1)
                log_k = lg(k_tot + 1)
                log_nk = lg(n_tot - k_tot + 1)
                lps = [
                    (log_k - lg(x + 1) - lg(k_tot - x + 1))
                    + (log_nk - lg(n1 - x + 1) - lg(n_tot - k_tot - (n1 - x) + 1))
                    - log_denom
                    for x in range(a_i, x_hi + 1)
                ]
                m_lp = max(lps)
                p_val = math.exp(m_lp) * sum(math.exp(lp - m_lp) for lp in lps)
                tail_p[g] = float(min(1.0, max(0.0, p_val)))
    if paired:
        spikes = log_norm > thresh[:, None]
        for g in cand:
            tail_p[g] = _paired_tail(spikes[g], np.ones(len(case_mask), bool), case_mask, paired)
    tail_p[~complete] = np.nan
    tail_q = bh_adjust(tail_p)

    # Sarle's bimodality coefficient in cases: BC = (skew^2 + 1) / kurtosis (BC > 0.555 suggests bimodality)
    xc = X_case - np.mean(X_case, axis=1, keepdims=True)
    m2 = np.mean(xc ** 2, axis=1)
    m3 = np.mean(xc ** 3, axis=1)
    m4 = np.mean(xc ** 4, axis=1)
    skew = np.where(m2 > 1e-8, m3 / (m2 ** 1.5 + 1e-12), 0.0)
    kurt = np.where(m2 > 1e-8, m4 / (m2 ** 2 + 1e-12), 3.0)
    bc = (skew ** 2 + 1.0) / np.maximum(kurt, 1.0)

    for diagnostic in (arith_lfc, lfc_gap, tail_frac_case, tail_frac_ctrl, bc):
        diagnostic[~complete] = np.nan
    subpop_flag = (k_case >= 2) & (tail_q < 0.05) & (tail_frac_case >= 0.03) & (lfc_gap > 0.35)
    return {
        "raw_lfc_log2": arith_lfc,
        "lfc_robust_gap": lfc_gap,
        "tail_frac_case": tail_frac_case,
        "tail_frac_ctrl": tail_frac_ctrl,
        "tail_p": tail_p,
        "tail_q": tail_q,
        "bimodality_coef": bc,
        "subpopulation_driven": subpop_flag,
        "threshold_mode": tmode,
    }


def _detect_derived_contrast_columns(
    X_base: np.ndarray,
    nz: np.ndarray,
) -> tuple[np.ndarray, list[tuple[object, ...]]]:
    """Detect product/interaction/polynomial columns in `X_base` derived from primary `X_base[:, nz]`.

    Returns `(nz_primary, rules)` where `nz_primary` excludes any column in `nz` that is itself a
    deterministic product/polynomial of another column in `nz`, and `rules` is an ordered list of
    reconstruction rules applied during each permutation. Raises `ValueError` if an unrebuildable
    nonlinear functional dependency on `X_base[:, nz_primary]` is detected.
    """
    N, F = X_base.shape
    origin = X_base[0]
    span = np.ptp(X_base, axis=0)
    scale = np.where(span > 0, span, 1.)
    unit = (X_base - origin) / scale
    nz_set = {int(k) for k in nz}
    if not nz_set:
        return np.asarray(nz, dtype=np.int64), []

    # Prune any column j in nz_set that is a deterministic product/cube of another k1 in nz_set
    # (e.g. X = [1, z, v, z*v] with contrast = [0, 1, 0, 0.5] -> permute z, rebuild z*v!)
    if len(nz_set) >= 2:
        pruned = set()
        for j in sorted(nz_set):
            xj = X_base[:, j]
            atol = 1e-7 * span[j]
            for k1 in sorted(nz_set):
                if k1 == j or k1 in pruned:
                    continue
                if np.allclose(xj, X_base[:, k1] ** 3, rtol=0., atol=atol):
                    pruned.add(j)
                    break
                found_prod = False
                for k2 in range(F):
                    if k2 == j or k2 in pruned:
                        continue
                    if np.allclose(xj, X_base[:, k1] * X_base[:, k2], rtol=0., atol=atol):
                        pruned.add(j)
                        found_prod = True
                        break
                if found_prod:
                    break
        if pruned and len(pruned) < len(nz_set):
            nz_set -= pruned

    # Shuffling an interaction on its own breaks its relationship to both parents.
    parents = [i for i in range(F) if i not in nz_set and np.ptp(X_base[:, i]) > 0]
    for j in nz_set:
        for index, a in enumerate(parents):
            for b in parents[index:]:
                xa, xb, target = X_base[:, a], X_base[:, b], X_base[:, j]
                product = xa * xb
                derived = np.allclose(target, product, rtol=0., atol=1e-7 * span[j])
                if not derived and N > 4:
                    # Centered or rescaled products can include additive terms.
                    # Require the product to explain variation beyond its parents.
                    xa, xb, target = unit[:, a], unit[:, b], unit[:, j]
                    product = xa * xb
                    parents_X = np.column_stack((np.ones(N), xa)) if a == b else np.column_stack((np.ones(N), xa, xb))
                    joint = np.column_stack((parents_X, product))
                    coef, _, rank, _ = np.linalg.lstsq(joint, target, rcond=None)
                    if rank == joint.shape[1]:
                        additive = parents_X @ np.linalg.lstsq(parents_X, target, rcond=None)[0]
                        spread = np.linalg.norm(target - target.mean())
                        derived = (np.linalg.norm(target - joint @ coef) <= 1e-8 * spread
                                   and np.linalg.norm(target - additive) > 1e-6 * spread)
                if derived:
                    raise ValueError(f"Tested column {j} is a derived product. Supply design_builder.")

    nz_prim = np.array(sorted(nz_set), dtype=np.int64)
    if F <= len(nz_set):
        return nz_prim, []

    non_const = {j for j in range(F) if np.ptp(X_base[:, j]) > 0}
    remaining = sorted(j for j in non_const if j not in nz_set)
    if not remaining:
        return nz_prim, []

    dynamic = set(nz_set)
    rules: list[tuple[object, ...]] = []
    changed = True
    while changed and remaining:
        changed = False
        for j in list(remaining):
            xj = X_base[:, j]
            atol = 1e-7 * span[j]
            matched = False

            # 1. Exact product X[:, k1] * X[:, k2] (includes squares k1 == k2 and multi-way cascades)
            avail = [m for m in range(F) if m != j]
            for k1 in sorted(dynamic):
                for k2 in avail:
                    prod = X_base[:, k1] * X_base[:, k2]
                    if np.allclose(xj, prod, rtol=0., atol=atol):
                        rules.append(("prod", j, k1, k2))
                        matched = True
                        break
                if matched:
                    break

            # 2. Exact cube X[:, k1] ** 3
            if not matched:
                for k1 in sorted(dynamic):
                    cube = X_base[:, k1] ** 3
                    if np.allclose(xj, cube, rtol=0., atol=atol):
                        rules.append(("cube", j, k1))
                        matched = True
                        break

            # 3. Centered / affine-rescaled interaction c0 + c1*X[:, k1] + c2*X[:, k2] + c3*(X[:, k1]*X[:, k2])
            if not matched and N >= 5:
                static_cols = [m for m in range(F) if m != j and m not in dynamic]
                for k1 in sorted(dynamic):
                    xk1 = unit[:, k1]
                    for k2 in static_cols:
                        xk2, target = unit[:, k2], unit[:, j]
                        additive = np.column_stack([np.ones(N), xk1, xk2])
                        joint = np.column_stack([additive, xk1*xk2])
                        coef, _, rank, _ = np.linalg.lstsq(joint, target, rcond=None)
                        if rank < 4:
                            continue
                        spread = np.linalg.norm(target - target.mean())
                        fitted_add = additive @ np.linalg.lstsq(additive, target, rcond=None)[0]
                        if (np.linalg.norm(target - joint @ coef) <= 1e-6 * spread
                                and np.linalg.norm(target - fitted_add) > 1e-3 * spread):
                            reverse = np.column_stack([np.ones(N), xk1, target, xk1*target])
                            fitted_rev = reverse @ np.linalg.lstsq(reverse, xk2, rcond=None)[0]
                            if np.linalg.norm(xk2 - fitted_rev) <= 1e-6*np.linalg.norm(xk2-xk2.mean()):
                                raise ValueError(
                                    f"Ambiguous centered interaction between columns {k2} and {j} on column {k1}; "
                                    "pass design_builder=... to permutation_calibration_certificate."
                                )
                            cols = [k1, k2, j]
                            rules.append(("affine_int", j, k1, k2, coef, origin[cols], scale[cols]))
                            matched = True
                            break
                    if matched:
                        break

            if matched:
                remaining.remove(j)
                dynamic.add(j)
                changed = True

    # 4. Guard against unrebuildable deterministic nonlinear transforms of continuous X[:, nz] (e.g. splines, sin/exp)
    if remaining and N >= 8:
        for k1 in sorted(nz_set):
            xk = X_base[:, k1]
            uniq_k = np.unique(np.round(xk, 10))
            if uniq_k.size >= 6 and N >= 8:
                deg = min(6, N - 4)
                xs = (xk - float(np.mean(xk))) / max(float(np.std(xk)), 1e-12)
                B_poly = np.column_stack([xs ** p for p in range(deg + 1)])
                rel_thresh = 1e-3 if (N - (deg + 1)) >= 6 else 1e-5
                ord_k = np.argsort(xk)
                xs_ord = xk[ord_k]
                dx = xs_ord[2:] - xs_ord[:-2]
                w_loc = np.where(dx > 1e-12, (xs_ord[1:-1] - xs_ord[:-2]) / np.maximum(dx, 1e-12), 0.5)
                for j in remaining:
                    xj = X_base[:, j]
                    if np.unique(np.round(xj, 10)).size < 4:
                        continue
                    coef_p, _, _, _ = np.linalg.lstsq(B_poly, xj, rcond=None)
                    sse_p = float(np.sum((xj - B_poly @ coef_p) ** 2))
                    sst_p = float(np.sum((xj - float(np.mean(xj))) ** 2))
                    is_nl = sst_p > 1e-20 and sse_p <= rel_thresh * sst_p
                    if (not is_nl) and N >= 16 and uniq_k.size >= 12 and sst_p > 1e-20:
                        yj_ord = xj[ord_k]
                        y_interp = yj_ord[:-2] + w_loc * (yj_ord[2:] - yj_ord[:-2])
                        sse_loc = float(np.sum((yj_ord[1:-1] - y_interp) ** 2))
                        if sse_loc <= 1e-3 * sst_p:
                            is_nl = True
                    if is_nl:
                        raise ValueError(
                            f"Design column {j} appears to be a nonlinear function of contrast column {k1}; "
                            "pass design_builder=... to permutation_calibration_certificate to rebuild X cleanly."
                        )

    # Topologically order rules so any intermediate derived column is updated before dependents
    if len(rules) > 1:
        ready = {j for j in range(F) if j not in {int(r[1]) for r in rules}}
        ordered: list[tuple[object, ...]] = []
        pending = list(rules)
        while pending:
            progressed = False
            for r in list(pending):
                deps = {int(r[2])} if r[0] == "cube" else {int(r[2]), int(r[3])}
                if deps <= ready:
                    ordered.append(r)
                    ready.add(int(r[1]))
                    pending.remove(r)
                    progressed = True
            if not progressed:
                ordered.extend(pending)
                break
        rules = ordered

    return nz_prim, rules


def _apply_derived_rules(Xp: np.ndarray, rules: list[tuple[object, ...]]) -> None:
    for rule in rules:
        kind = rule[0]
        if kind == "prod":
            _, j, k1, k2 = rule
            Xp[:, int(j)] = Xp[:, int(k1)] * Xp[:, int(k2)]
        elif kind == "cube":
            _, j, k1 = rule
            Xp[:, int(j)] = Xp[:, int(k1)] ** 3
        elif kind == "affine_int":
            _, j, k1, k2, coef, origin, scale = rule
            xk1 = (Xp[:, int(k1)] - origin[0]) / scale[0]
            xk2 = (Xp[:, int(k2)] - origin[1]) / scale[1]
            fitted = coef[0] + coef[1]*xk1 + coef[2]*xk2 + coef[3]*xk1*xk2
            Xp[:, int(j)] = origin[2] + scale[2]*fitted


def permutation_calibration_certificate(
    counts: np.ndarray,
    X: np.ndarray,
    log_offset: np.ndarray,
    contrast: np.ndarray,
    fit_fn,
    n_perm: int = 10,
    clusters: np.ndarray | None = None,
    alpha_fdr: float = 0.05,
    seed: int = 12345,
    design_builder=None,
) -> dict[str, object]:
    """Cluster-aware label/contrast permutation Calibration Certificate (operationalizing Li et al. 2022).

    Permutes the contrast column (or cluster-level contrast assignments when clusters are present)
    n_perm times and records how many false discoveries occur at nominal BH FDR <= alpha_fdr.
    Automatically rebuilds product/interaction columns derived from `X[:, nz]`, or accepts an
    optional `design_builder(X_perm)` (or `design_builder(perm_idx)`) callback for general nonlinear
    / spline / multi-column designs.
    """
    rng = np.random.default_rng(seed)
    X_base = np.asarray(X, dtype=np.float64)
    contrast = np.asarray(contrast, dtype=np.float64)
    N, F = X_base.shape

    # Identify primary tested column(s) from nonzero contrast entries (excluding constant intercept if present)
    if contrast.shape != (F,) or not np.isfinite(contrast).all() or not contrast.any():
        raise ValueError("contrast must be a finite, nonzero coefficient vector.")
    support = contrast != 0
    nz = np.flatnonzero(support & (np.ptp(X_base, axis=0) > 0))
    if nz.size == 0:
        nz = np.flatnonzero(support)
    if clusters is not None:
        clusters = _validate_unit_ids(clusters, "clusters")
        if len(clusters) != N:
            raise ValueError("clusters must have one label per sample.")
    tested_columns = nz
    # Permute all levels of a dummy-coded factor with the same row indices.
    block = set(nz)
    for k in nz:
        for j in range(F):
            if j not in block and next(exclusive_levels(X_base[:, k], X_base[:, j]), None) is not None:
                block.add(j)
    if design_builder is None and len(block) > len(nz):
        # An interaction and its binary parent can also lack a level pair.
        # Identify those dependencies before promoting sibling arms.
        _, dependencies = _detect_derived_contrast_columns(X_base, nz)
        block.difference_update(rule[1] for rule in dependencies)
    nz = np.array(sorted(block))
    if design_builder is None:
        nz, derived_rules = _detect_derived_contrast_columns(X_base, nz)
    else:
        derived_rules = []
    false_counts = []
    evaluable_counts = []

    attempts = 0
    while len(false_counts) < n_perm:
        attempts += 1
        Xp = X_base.copy()
        perm_idx: np.ndarray | None = None
        if clusters is None:
            perm_idx = rng.permutation(N)
            Xp[:, nz] = X_base[perm_idx][:, nz]
        else:
            # Permute at cluster level to preserve within-cluster correlation!
            cl_uniq, cl_inv = np.unique(clusters, return_inverse=True)
            P = len(cl_uniq)
            # Check ALL clusters for within-cluster contrast variation (e.g. matched pairs) vs between-cluster
            within_var = False
            for p_idx in range(P):
                cm = cl_inv == p_idx
                if np.sum(cm) > 1 and np.any(np.ptp(X_base[cm][:, nz], axis=0) > 0):
                    within_var = True
                    break
            if within_var:
                # Permute within each cluster (exact matched-pair / within-donor permutation!)
                perm_idx = np.arange(N, dtype=np.int64)
                for p_idx in range(P):
                    cm = np.where(cl_inv == p_idx)[0]
                    p_cm = rng.permutation(cm)
                    perm_idx[cm] = p_cm
                    Xp[cm[:, None], nz[None, :]] = X_base[p_cm[:, None], nz[None, :]]
            else:
                # Permute cluster-level assignments across clusters
                cl_members = [np.where(cl_inv == p_idx)[0] for p_idx in range(P)]
                cl_vals = np.array([X_base[cl_members[p_idx][0], nz] for p_idx in range(P)])
                cl_order = rng.permutation(P)
                cl_perm = cl_vals[cl_order]
                perm_idx = np.arange(N, dtype=np.int64)
                for p_idx in range(P):
                    cm = cl_members[p_idx]
                    src = cl_members[int(cl_order[p_idx])]
                    perm_idx[cm] = src[np.arange(cm.size) % src.size]
                    Xp[np.ix_(cm, nz)] = cl_perm[p_idx]

        if design_builder is not None:
            try:
                Xp = np.asarray(design_builder(Xp), dtype=np.float64)
            except (IndexError, TypeError):
                if perm_idx is None:
                    raise
                Xp = np.asarray(design_builder(perm_idx), dtype=np.float64)
        elif derived_rules:
            _apply_derived_rules(Xp, derived_rules)

        if Xp.shape != X_base.shape:
            raise ValueError("Permuted design shape must match the original design.")
        if np.array_equal(Xp[:, tested_columns], X_base[:, tested_columns]):
            if attempts >= 32:
                raise ValueError("No effective randomization. Check exchangeability and design_builder.")
            continue
        attempts = 0
        res = fit_fn(counts, Xp, log_offset, contrast, clusters=clusters)
        q_perm = bh_adjust(res["p_raw"])
        evaluable = np.isfinite(q_perm) & np.asarray(res.get("testable", True), dtype=bool)
        evaluable_counts.append(int(evaluable.sum()))
        false_counts.append(int(np.sum(evaluable & (q_perm <= alpha_fdr))))

    false_arr = np.array(false_counts, dtype=np.float64)
    false_arr = false_arr[np.asarray(evaluable_counts, dtype=int) > 0]
    any_fp_rate = float(np.mean(false_arr > 0)) if false_arr.size else np.nan
    passed = bool(any_fp_rate <= max(0.15, 2.5 * alpha_fdr))
    return {
        "n_perm": n_perm,
        "alpha_fdr": alpha_fdr,
        "median_null_degs": float(np.median(false_arr)) if false_arr.size else np.nan,
        "p95_null_degs": float(np.percentile(false_arr, 95)) if false_arr.size else np.nan,
        "null_any_fp_rate": any_fp_rate,
        "passed": passed,
        "status": ("passed" if passed else "failed") if false_arr.size else "indeterminate",
        "n_evaluable": sum(evaluable_counts),
        "n_evaluable_per_perm": evaluable_counts,
    }
