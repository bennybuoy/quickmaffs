"""Layer 1: Normalization, Molania Library-Size Non-Proportionality Audit & Analytical Scale-Reliant Inference."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from ._identifiers import _validate_bool_mask
from ._design import unbounded_contrast, explicit_intercept
from ._special import (
    _bfrac_scalar,
    _log_beta_inv,
    _log_beta_term,
    norm_log_cdf,
    t_sf_two_sided,
)
from .inference import bh_adjust
from .native_backend import (
    gamma_star_native,
    has_core_symbol,
    molania_audit_native,
    norm_sf_native,
    scale_propagated_pvalues_native,
    unbiased_sf_native,
)


def _spearmanr_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation with exact average-rank tie handling."""
    def _rank_avg(a: np.ndarray) -> np.ndarray:
        arr = np.asarray(a, dtype=np.float64).ravel()
        order = np.argsort(arr, kind="mergesort")
        s = arr[order]
        is_new = np.concatenate(([True], s[1:] != s[:-1], [True]))
        idx = np.flatnonzero(is_new)
        avg = 0.5 * (idx[:-1] + idx[1:] - 1.0) + 1.0
        ranks = np.empty(arr.size, dtype=np.float64)
        ranks[order] = np.repeat(avg, np.diff(idx))
        return ranks

    rx = _rank_avg(x)
    ry = _rank_avg(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0


def normalize_norm_method(norm_method: str, *, allow_extended: bool = False) -> str:
    """Validate and canonicalize size-factor normalization method aliases."""
    if not isinstance(norm_method, str):
        raise ValueError(f"norm_method must be a string, got {type(norm_method).__name__}.")
    nm = norm_method.strip().lower()
    if nm == "unbiased":
        return "unbiased"
    if nm in ("mor", "median_ratios"):
        return "mor"
    if nm in ("library_size", "tss", "libsize"):
        return "library_size"
    if allow_extended:
        if nm in ("mode", "hsm"):
            return "mode"
        if nm in ("hodge", "pairwise_hodge"):
            return "hodge"
        raise ValueError(
            f"Unrecognized norm_method={norm_method!r}; expected 'unbiased', "
            "'mor'/'median_ratios', 'library_size'/'tss'/'libsize', 'mode'/'hsm', "
            "or 'hodge'/'pairwise_hodge'."
        )
    raise ValueError(
        f"Unrecognized norm_method={norm_method!r}; expected 'unbiased', "
        "'mor'/'median_ratios', or 'library_size'/'tss'/'libsize'."
    )


def _normalization_rows(counts: np.ndarray, anchor_mask: np.ndarray | None = None):
    """Restrict shared estimates to complete rows and keep anchors aligned."""
    Y = np.asarray(counts, dtype=np.float64)
    valid = np.all(np.isfinite(Y) & (Y >= 0), axis=1)
    if anchor_mask is not None:
        if np.shape(anchor_mask) != valid.shape:
            raise ValueError(f"anchor_mask shape {np.shape(anchor_mask)} must match G={len(valid)} genes.")
        anchor_mask = _validate_bool_mask(anchor_mask, "anchor_mask", len(valid))
        if not np.any(valid & anchor_mask):
            raise ValueError("Explicit anchor_mask contains no expressed anchor genes.")
        anchor_mask = anchor_mask[valid]
    return (Y if valid.all() else Y[valid]), anchor_mask


def library_size_factors(
    counts: np.ndarray,
    anchor_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Geometric-mean-normalized total library size factors."""
    Y, anchor_mask = _normalization_rows(counts, anchor_mask)
    G, N = Y.shape
    if G == 0 or N == 0:
        return np.ones(N, dtype=np.float64)
    if anchor_mask is not None:
        Y_use = Y[anchor_mask]
        if Y_use.shape[0] == 0 or not np.any(Y_use > 0):
            raise ValueError("Explicit anchor_mask contains no expressed anchor genes.")
    else:
        Y_use = Y
    if Y_use.shape[0] == 0:
        return np.ones(N, dtype=np.float64)
    peak = np.max(Y_use, axis=0)
    positive = peak > 0
    log_lib = np.zeros(N)
    # Use guard digits so equal totals with different peak counts receive
    # identical log exposures after rounding to float64.
    peak_pos = peak[positive]
    if anchor_mask is not None:
        peak_pos = peak_pos.astype(np.longdouble)
    log_lib[positive] = np.log(peak_pos) + np.log(np.sum(Y_use[:, positive] / peak_pos, axis=0))
    return np.exp(log_lib - log_lib.mean())


def dispersion_unbiased_size_factors(
    counts: np.ndarray,
    anchor_mask: np.ndarray | None = None,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray:
    """Compute relative exposures from explicit anchor totals or trimmed arithmetic ratios.

    Explicit anchors contribute their complete count totals. With automatic selection,
    filter by expression and dispersion before trimming large within-sample ratios.
    """
    if anchor_mask is not None:
        return library_size_factors(counts, anchor_mask)
    if use_native and has_core_symbol("quickmaffs_unbiased_sf_f64"):
        Y_arr = np.asarray(counts, dtype=np.float64)
        if Y_arr.ndim == 2:
            return unbiased_sf_native(Y_arr, n_threads=n_threads)
    Y, anchor_mask = _normalization_rows(counts, anchor_mask)
    G, N = Y.shape
    if G == 0 or N == 0:
        return np.ones(N, dtype=np.float64)
    peak = np.max(Y, axis=0)
    scaled = Y / np.where(peak > 0., peak, 1.)
    total = scaled.sum(axis=0)
    P = scaled / np.where(total > 0., total, 1.)
    log_peak = np.log(np.where(peak > 0., peak, 1.))
    log_lib = log_peak + np.log(np.where(total > 0., total, 1.))
    mean_p = np.mean(P, axis=1)

    pos_frac = np.mean(Y > 0, axis=1)
    expr_ok = (pos_frac >= 0.5) & (mean_p > 0)
    if np.sum(expr_ok) < 30:
        expr_ok = mean_p > 0
    if not np.any(expr_ok):
        return np.ones(N, dtype=np.float64)
    q_lo, q_hi = np.quantile(mean_p[expr_ok], [0.10, 0.95])
    keep = expr_ok & (mean_p >= q_lo) & (mean_p <= q_hi)
    # Exclude genes whose robust log-proportion spread anomalously exceeds bulk genome median
    # (rejects batch-shifting / strongly DE / hypertranscribed genes while preserving linearity in Y -> zero Jensen bias!)
    if np.sum(keep) >= 60:
        eps = np.median(mean_p[keep]) * 0.05
        lp = np.log2(P + eps)
        q25, q75 = np.quantile(lp, [0.25, 0.75], axis=1)
        iqr = q75 - q25
        med_iqr = np.median(iqr[keep])
        cand = keep & (iqr <= 1.30 * med_iqr)
        if np.sum(cand) >= 50:
            keep = cand
    min_keep = 10

    if np.sum(keep) < min_keep:
        log_sf = log_lib.copy()
    else:
        Yk = scaled[keep]
        mpk = np.maximum(mean_p[keep], 1e-12)
        ratios = Yk / mpk[:, None]
        med_r = np.median(ratios, axis=0)
        # Equal-weighted spike-masked arithmetic ratio: immune to single ultra-abundant genes (e.g. COL1A1)
        # AND immune to extreme single-sample spikes (> 6x sample median ratio), with zero Jensen bias!
        ok_r = (med_r[None, :] <= 0.0) | (ratios <= 6.0 * med_r[None, :])
        cnt_ok = np.sum(ok_r, axis=0)
        ratio = np.sum(np.where(ok_r, ratios, 0.0), axis=0) / np.maximum(cnt_ok, 1)
        with np.errstate(divide="ignore"):
            log_sf = np.where(cnt_ok > 0, log_peak + np.log(ratio), log_lib)
    valid = np.isfinite(log_sf)
    if not np.any(valid):
        return np.ones(N)
    if not valid.all():
        logs = np.sort(log_sf[valid])
        mid = len(logs) // 2
        median_log = np.logaddexp(logs[mid], logs[(len(logs)-1)//2]) - np.log(2.)
        log_sf[~valid] = median_log
    return np.exp(log_sf - np.mean(log_sf))


def median_of_ratios_size_factors(
    counts: np.ndarray,
    anchor_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Classic DESeq2-style median-of-ratios size factors (retained for baseline comparisons)."""
    Y, anchor_mask = _normalization_rows(counts, anchor_mask)
    G, N = Y.shape
    if G == 0 or N == 0:
        return np.ones(N, dtype=np.float64)
    if anchor_mask is not None:
        Y_use = Y[anchor_mask]
        if Y_use.shape[0] == 0 or not np.any(Y_use > 0):
            raise ValueError("Explicit anchor_mask contains no expressed anchor genes.")
        min_keep = 1
    else:
        Y_use = Y
        min_keep = 20
    if Y_use.shape[0] == 0:
        return np.ones(N, dtype=np.float64)

    # Use genes with positive counts in >= 50% of samples (robust for large cohorts with occasional zeros)
    pos_frac = np.mean(Y_use > 0, axis=1)
    keep = pos_frac >= 0.5
    if np.sum(keep) < min_keep:
        keep = pos_frac > (0.0 if anchor_mask is not None else 0.1)
    if not np.any(keep):
        keep = pos_frac > 0.0
    if not np.any(keep):
        return np.ones(N, dtype=np.float64)

    Yk = Y_use[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_y = np.where(Yk > 0, np.log(Yk), np.nan)
    geo_log = np.nanmean(log_y, axis=1, keepdims=True)
    valid_row = np.isfinite(geo_log[:, 0])
    if not np.any(valid_row):
        return np.ones(N, dtype=np.float64)
    Yk = Yk[valid_row]
    geo_ref = np.exp(geo_log[valid_row])
    ratios = Yk / np.maximum(geo_ref, 1e-300)

    # Include zeros in the sample median of Yk / geo_ref so shallow samples are not conditioned on Y >= 1
    sf = np.nanmedian(ratios, axis=0)
    zero_med = (~np.isfinite(sf)) | (sf <= 0.0)
    if np.any(zero_med):
        # For ultra-sparse samples (>50% zeros where median == 0), calibrate via spike-capped ratio mean
        # on the identical geo_ref denominator, falling back to uncapped all-row ratio mean (preserving zeros!)
        raw_mean = np.nanmean(ratios, axis=0, keepdims=True)
        raw_mean_1d = raw_mean[0]
        inlier = np.isfinite(ratios) & (ratios <= 6.0 * np.maximum(raw_mean, 1e-12))
        smean = np.sum(np.where(inlier, ratios, 0.0), axis=0) / np.maximum(np.sum(inlier, axis=0), 1)
        smean = np.where(np.isfinite(smean) & (smean > 0.0), smean, raw_mean_1d)
        pos_med = (~zero_med) & np.isfinite(smean) & (smean > 0.0)
        scale_cal = float(np.median(sf[pos_med] / smean[pos_med])) if np.any(pos_med) else 1.0
        sf_fb = smean * scale_cal
        still_nonpos = zero_med & ((~np.isfinite(sf_fb)) | (sf_fb <= 0.0))
        if np.any(still_nonpos):
            sf_fb[still_nonpos] = raw_mean_1d[still_nonpos] * scale_cal
        sf = np.where(zero_med, sf_fb, sf)

    valid_sf = np.isfinite(sf) & (sf > 0.0)
    if not np.any(valid_sf):
        return np.ones(N, dtype=np.float64)
    sf = np.where(valid_sf, sf, float(np.median(sf[valid_sf])))
    return sf / np.exp(np.mean(np.log(sf)))


def molania_library_size_audit(
    counts: np.ndarray,
    size_factors: np.ndarray,
    *,
    log_size_factors=None,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, object]:
    """Audit gene-level library-size proportionality & RLE medians (Molania et al. 2022, PMC9849124).

    Detects whether global scalar library-size offsets fail because subsets of genes
    have slope != 1 (uncorrelated or negatively correlated with library size).
    """
    if use_native and has_core_symbol("quickmaffs_molania_audit_f64"):
        Y_arr = np.asarray(counts, dtype=np.float64)
        if Y_arr.ndim == 2:
            if log_size_factors is None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    lsf_arr = np.log(np.asarray(size_factors, dtype=np.float64))
            else:
                lsf_arr = np.asarray(log_size_factors, dtype=np.float64)
            if lsf_arr.ndim == 1 and lsf_arr.shape == (Y_arr.shape[1],) and np.all(np.isfinite(lsf_arr)):
                return molania_audit_native(Y_arr, lsf_arr, n_threads=n_threads)
    Y, _ = _normalization_rows(counts)
    G, N = Y.shape
    if G == 0 or N == 0:
        return {
            "n_expressed": 0,
            "median_slope": 1.0,
            "iqr_slope": 0.0,
            "frac_nonproportional": 0.0,
            "rle_medians": np.zeros(N, dtype=np.float64),
            "rle_lib_corr": 0.0,
            "warning": False,
        }
    peak = np.max(Y, axis=0)
    if np.any(peak > 1e290):
        log_lib = np.zeros(N, dtype=np.float64)
        pos_pk = peak > 0.0
        if np.any(pos_pk):
            pp = peak[pos_pk]
            scaled_tot = np.sum(Y[:, pos_pk] / pp, axis=0)
            log_lib[pos_pk] = np.maximum(np.log2(pp) + np.log2(scaled_tot), 0.0)
    else:
        lib = np.sum(Y, axis=0)
        log_lib = np.log2(np.maximum(lib, 1.0))
    log_lib_c = log_lib - np.mean(log_lib)
    denom = float(np.sum(log_lib_c ** 2))

    # Expressed genes only
    expr = np.mean(Y, axis=1) >= 10.0
    if np.sum(expr) < 20 or denom < 1e-12:
        return {
            "n_expressed": int(np.sum(expr)),
            "median_slope": 1.0,
            "iqr_slope": 0.0,
            "frac_nonproportional": 0.0,
            "rle_medians": np.zeros(N, dtype=np.float64),
            "rle_lib_corr": 0.0,
            "warning": False,
        }

    Ye = Y[expr]
    log_y = np.log2(Ye + 1.0)
    log_y_c = log_y - np.mean(log_y, axis=1, keepdims=True)
    slopes = (log_y_c @ log_lib_c) / denom

    # Fraction of expressed genes strongly violating proportionality (slope < 0.3 or > 1.7)
    frac_nonprop = float(np.mean((slopes < 0.3) | (slopes > 1.7)))

    # RLE medians on size-factor normalized counts
    log_sf = np.log(np.asarray(size_factors)) if log_size_factors is None else log_size_factors
    with np.errstate(divide="ignore"):
        log_norm = np.logaddexp(0., np.log(Ye) - log_sf) / np.log(2.)
    rle = log_norm - np.median(log_norm, axis=1, keepdims=True)
    rle_medians = np.median(rle, axis=0)
    rle_corr = _spearmanr_1d(rle_medians, log_lib) if N >= 5 else 0.0
    if not np.isfinite(rle_corr):
        rle_corr = 0.0

    r_abs = abs(rle_corr)
    if N >= 5:
        rle_t = (
            float("inf")
            if r_abs >= 1.0 - 1e-12
            else r_abs * float(np.sqrt((N - 2) / max(1.0 - r_abs * r_abs, 1e-12)))
        )
    else:
        rle_t = 0.0
    rle_warn = (r_abs > 0.35) and (rle_t > 2.8)
    warn = (frac_nonprop > 0.25) or rle_warn
    return {
        "n_expressed": int(np.sum(expr)),
        "median_slope": float(np.median(slopes)),
        "iqr_slope": float(np.percentile(slopes, 75) - np.percentile(slopes, 25)),
        "frac_nonproportional": frac_nonprop,
        "rle_medians": rle_medians,
        "rle_lib_corr": rle_corr,
        "warning": bool(warn),
    }


@lru_cache(maxsize=1)
def _scale_quadrature_rule(order):
    from numpy.polynomial.legendre import leggauss

    nodes, weights = leggauss(order)
    return (nodes + 1) / 2, weights / 2


def _weighted_logsumexp(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    """Pure-NumPy overflow/underflow-safe log(sum(b * exp(a))) for non-negative weights b."""
    a_arr, b_arr = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    pos = (b_arr > 0.0) & np.isfinite(a_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pos, a_arr + np.log(np.where(pos, b_arr, 1.0)), -np.inf)
    m = np.max(terms, axis=axis, keepdims=True)
    fin = np.isfinite(m)
    m_safe = np.where(fin, m, 0.0)
    s = np.sum(np.where(pos, np.exp(terms - m_safe), 0.0), axis=axis)
    with np.errstate(divide="ignore"):
        out = np.squeeze(m_safe, axis=axis) + np.log(s)
    return np.where(np.squeeze(fin, axis=axis) & (s > 0.0), out, -np.inf)


def _neg_ndtri_exp(log_p: float) -> float:
    """Exact scalar -Phi^{-1}(exp(log_p)) for log_p <= 0 to < 1e-13 (zero SciPy)."""
    if math.isnan(log_p) or log_p > 0.0:
        return math.nan
    if log_p == 0.0:
        return -math.inf
    if math.isinf(log_p):
        return math.inf
    neg_log2 = -math.log(2.0)
    if log_p == neg_log2:
        return 0.0
    if log_p > neg_log2:
        q = -math.expm1(log_p)
        return -_neg_ndtri_exp(math.log(q))

    u = -2.0 * log_p
    if log_p < -36.0:
        z = math.sqrt(max(u - math.log(math.pi * u), 1.0))
    else:
        p = math.exp(log_p)
        if p >= 0.02425:
            r = 0.5 - p
            r2 = r * r
            num = (
                ((((-3.969683028665376e1 * r2 + 2.209460984245205e2) * r2
                   - 2.759285104469687e2) * r2 + 1.383577518672690e2) * r2
                 - 3.066479806614716e1) * r2 + 2.506628277459239e0
            ) * r
            den = (
                ((((-5.447609879822406e1 * r2 + 1.615858368580409e2) * r2
                   - 1.556989798598866e2) * r2 + 6.680131188771972e1) * r2
                 - 1.328068155288572e1) * r2 + 1.0
            )
            z = num / den
        else:
            r = math.sqrt(u)
            num = (
                ((((-7.784894002430293e-3 * r - 3.223964580411365e-1) * r
                   - 2.400758277161838e0) * r - 2.549732539343734e0) * r
                 + 4.374664141464968e0) * r + 2.938163982698783e0
            )
            den = (
                (((7.784695709041462e-3 * r + 3.224671290700398e-1) * r
                  + 2.445134137142996e0) * r + 3.754408661907416e0) * r + 1.0
            )
            z = -num / den

    for _ in range(8):
        lc = float(norm_log_cdf(-z))
        err = lc - log_p
        if abs(err) <= 1e-15 * max(1.0, abs(log_p)):
            break
        inv_mills = math.exp(-0.5 * z * z - _HALF_LOG_2PI - lc)
        step = err / inv_mills
        denom = 1.0 + 0.5 * (inv_mills - z) * step
        z_next = z + (step / denom if denom > 0.2 else step)
        if z_next <= 0.0:
            z_next = 0.5 * z
        z = z_next
    return z


def _student_gaussian_tail(distance, se, df, gamma, log=False, order=48):
    """Convolve Student and Gaussian errors, resolving the transition at distance/gamma (zero SciPy)."""
    distance, se, df, gamma = np.broadcast_arrays(distance, se, df, gamma)
    peak = np.maximum(np.maximum(distance, se), gamma)
    unit = np.where(peak > 1e250, 64., np.where((peak > 0) & (peak < 1e-250), peak, 1.))
    distance, se, gamma = distance / unit, se / unit, gamma / unit
    u, weights = _scale_quadrature_rule(order)
    with np.errstate(over="ignore", divide="ignore"):
        pivot = np.clip(distance / gamma, -44., 44.)
    total = np.full_like(pivot, -np.inf if log else 0.)
    # Far from the null, the integrand may concentrate well before the
    # Student transition. Localize its mode and split the wide tail panel there.
    def log_integrand(z):
        return -.5*z*z + _log_student_ratio(np.maximum(distance-gamma*z, 0.), se, df) - np.log(2.)

    edges = [-44., -12., -6., 0., 6., 12.]
    if np.any((pivot > 12) & (distance > 12*np.hypot(se, gamma))):
        lo, hi = np.zeros_like(pivot), pivot.copy()
        for _ in range(24):
            left, right = (2*lo + hi)/3, (lo + 2*hi)/3
            rising = log_integrand(left) < log_integrand(right)
            lo, hi = np.where(rising, left, lo), np.where(rising, hi, right)
        mode = (lo + hi)/2
        edges.extend(np.clip(mode + step, 12., 44.) for step in (-4., 0., 4.))
    edges.append(44.)
    for left, right in zip(edges, edges[1:]):
        anchor = np.clip(pivot, left, right)[..., None]
        for end in (left, right):
            width = np.asarray(end)[..., None] - anchor
            z = anchor + width * u**4
            jac = 4 * abs(width) * u**3
            diff = gamma[..., None] * z - distance[..., None]
            if log:
                log_p = _log_student_ratio(abs(diff), se[..., None], df[..., None]) - np.log(2.)
                log_p = np.where(diff > 0, np.log1p(-np.exp(log_p)), log_p)
                term = _weighted_logsumexp(log_p - .5*z*z, weights*jac, axis=-1)
                total = np.logaddexp(total, term)
            else:
                prob = _pure_student_cdf_ratio(diff, se[..., None], df[..., None])
                total += np.sum(weights * jac * np.exp(-0.5*z*z) * prob, axis=-1)
    if log:
        return np.log(np.sqrt(2/np.pi)) + total
    return np.minimum(1., np.sqrt(2 / np.pi) * total)


def scale_propagated_pvalues(
    lfc_log2: np.ndarray,
    se_log2: np.ndarray,
    df: np.ndarray,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    n_quad: int = 31,
    use_native: bool = True,
    n_threads: int = 0,
) -> dict[str, np.ndarray]:
    """Exact analytical propagation of group-level scale uncertainty Lambda ~ N(mu_scale_shift, gamma_scale^2).

    Integrates the Student survival function over Gaussian scale noise. The integration
    intervals split at the zero of the Student argument to resolve sharp transitions.
    The default uses 48 nodes per interval. A custom n_quad selects the Python quadrature order.
    """
    if use_native and int(n_quad) == 31 and has_core_symbol("quickmaffs_scale_propagated_pvalues_f64"):
        return scale_propagated_pvalues_native(
            lfc_log2=lfc_log2,
            se_log2=se_log2,
            df=df,
            gamma_scale=gamma_scale,
            mu_scale_shift=mu_scale_shift,
            lfc_threshold=lfc_threshold,
            n_threads=n_threads,
        )

    lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
    se_arr = np.asarray(se_log2, dtype=np.float64)
    df_in = np.asarray(df, dtype=np.float64)
    orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_in.shape)

    theta_flat = np.broadcast_to(lfc_arr, orig_shape).ravel() + float(mu_scale_shift)
    se_flat = np.broadcast_to(se_arr, orig_shape).ravel()
    df_flat = np.broadcast_to(df_in, orig_shape).ravel()
    tau = max(0.0, float(lfc_threshold))

    tot_se = np.full(theta_flat.size, np.nan, dtype=np.float64)
    p_val = np.full(theta_flat.size, np.nan, dtype=np.float64)
    good = np.isfinite(lfc_threshold) & np.isfinite(theta_flat) & np.isfinite(se_flat) & (se_flat >= 0.0) & (df_flat > 0.0) & (gamma_scale >= 0.0)
    if np.isposinf(gamma_scale):
        tot_se[good] = np.inf
        p_val[good] = 1.0
        good[:] = False

    zero = good & (se_flat == 0)
    distance = np.maximum(abs(theta_flat[zero]) - tau, 0.)
    tot_se[zero] = gamma_scale
    p_val[zero] = ((distance == 0) if gamma_scale == 0 else
                   np.exp(np.log(2.) + np.asarray(norm_log_cdf(-distance / gamma_scale), dtype=np.float64)))
    good &= ~zero

    # At this df the two-sided tail rounds to one for any finite double t.
    tiny = good & (df_flat < 1e-20)
    tot_se[tiny] = np.hypot(se_flat[tiny], gamma_scale)
    p_val[tiny] = 1.0
    good &= ~tiny
    if np.any(good):
        th_g = theta_flat[good]
        s_g = se_flat[good]
        df_g = df_flat[good]
        d_eff = np.maximum(np.abs(th_g) - tau, 0.)
        p_zero = np.exp(_log_student_ratio(d_eff, s_g, df_g))
        if gamma_scale <= 0.0:
            tot_se[good] = s_g
            p_val[good] = p_zero
        else:
            with np.errstate(over="ignore"):
                tse_g = np.hypot(s_g, gamma_scale)
            pv_g = np.empty_like(th_g)
            scale = np.maximum(s_g, gamma_scale)
            denom = np.hypot(s_g / scale, gamma_scale / scale)
            with np.errstate(over="ignore"):
                z = (d_eff / scale) / denom
                correction = (z * ((s_g / scale) / denom))**4 / df_g / 4
            gaussian = np.isposinf(df_g) | ((df_g >= 1e5) & (correction < 1e-8))
            pv_g[gaussian] = np.exp(np.log(2.) + np.asarray(norm_log_cdf(-z[gaussian]), dtype=np.float64))
            finite = ~gaussian
            if finite.any():
                pv_g[finite] = _student_gaussian_tail(d_eff[finite], s_g[finite], df_g[finite],
                                                      gamma_scale, order=48 if n_quad == 31 else int(n_quad))
            tot_se[good] = tse_g
            p_val[good] = np.clip(np.maximum(pv_g, p_zero), 0.0, 1.0)

    return {
        "lfc_adjusted_log2": theta_flat.reshape(orig_shape),
        "se_total_log2": tot_se.reshape(orig_shape),
        "p_scale": p_val.reshape(orig_shape),
    }


def _log_student_ratio(distance, se, df):
    d, s, nu = np.broadcast_arrays(
        np.asarray(distance, dtype=np.float64),
        np.asarray(se, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    with np.errstate(divide="ignore", over="ignore"):
        log_t = np.log(d) - np.log(s)
        deep = np.isfinite(nu) & (log_t > 300) & (2 * log_t - np.log(nu) > 45)
        t = np.divide(d, s, out=np.zeros_like(d), where=~deep)
    result = _log_student_tail(t, nu)
    if np.any(deep):
        nd = nu[deep]
        a = nd / 2.0
        lb_inv = np.fromiter(
            (_log_beta_inv(float(av), 0.5) for av in a.ravel()),
            dtype=np.float64,
            count=a.size,
        ).reshape(a.shape)
        result[deep] = a * (np.log(nd) - 2.0 * log_t[deep]) - np.log(a) + lb_inv
    return result


def _log_student_tail(t, df):
    """Log two-sided Student tail, including probabilities below float range (zero SciPy)."""
    t, df = np.broadcast_arrays(np.asarray(t, dtype=np.float64), np.asarray(df, dtype=np.float64))
    out = np.empty(t.shape, dtype=np.float64)
    gaussian = np.isposinf(df) | (df >= 1e15)
    if np.any(gaussian):
        out[gaussian] = math.log(2.0) + np.asarray(norm_log_cdf(-t[gaussian]), dtype=np.float64)
    fin = ~gaussian
    if np.any(fin):
        tf = t[fin]
        df_f = df[fin]
        sf = np.asarray(t_sf_two_sided(tf, df_f, use_native=False), dtype=np.float64)
        with np.errstate(divide="ignore"):
            log_sf = np.where(sf > 1e-290, np.log(np.maximum(sf, 1e-323)), -np.inf)
        under = (sf <= 1e-290) & np.isfinite(tf) & np.isfinite(df_f) & (tf > 0.0) & (df_f > 0.0)
        if np.any(under):
            t_flat = tf.ravel()
            d_flat = df_f.ravel()
            l_flat = log_sf.ravel()
            for idx in np.flatnonzero(under):
                tv = float(t_flat[idx])
                dv = float(d_flat[idx])
                a = 0.5 * dv
                log_odds = 2.0 * math.log(tv) - math.log(dv)
                if log_odds > 600.0:
                    l_flat[idx] = -a * log_odds + _log_beta_inv(a, 0.5) - math.log(a)
                else:
                    if log_odds >= 0.0:
                        e_neg = math.exp(-log_odds)
                        x = e_neg / (1.0 + e_neg)
                        omx = 1.0 / (1.0 + e_neg)
                    else:
                        e_pos = math.exp(log_odds)
                        x = 1.0 / (1.0 + e_pos)
                        omx = e_pos / (1.0 + e_pos)
                    lam = a * omx - 0.5 * x
                    r = _bfrac_scalar(a, 0.5, x, omx, max(lam, 0.0))
                    l_flat[idx] = _log_beta_term(a, 0.5, x, omx) + math.log(max(r, 1e-300))
        out[fin] = log_sf
    return out


def scale_robustness_breakpoint(
    lfc_log2: np.ndarray,
    se_log2: np.ndarray,
    mu_scale_shift: float = 0.0,
    alpha: float = 0.05,
    n_tests: int | None = None,
    df: np.ndarray | None = None,
    lfc_threshold: float = 0.0,
    use_native: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Exact Scale-Robustness Break-Point gamma_g^* solving p_scale(gamma_g^*) == p_crit.

    Returns the largest unmeasured global scale-shift SD (in log2 units) under which
    gene g remains significant at the critical threshold under the exact s*T_df + gamma*Z
    normal-scale-mixture (Gaussian closed form in the normal limit,
    bracketed bisection of the Student/Gaussian convolution otherwise).
    """
    if use_native and has_core_symbol("quickmaffs_gamma_star_f64"):
        return gamma_star_native(
            lfc_log2=lfc_log2,
            se_log2=se_log2,
            mu_scale_shift=mu_scale_shift,
            alpha=alpha,
            n_tests=n_tests,
            df=df,
            lfc_threshold=lfc_threshold,
            n_threads=n_threads,
        )

    tau = max(0.0, float(lfc_threshold))
    lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
    se_arr = np.asarray(se_log2, dtype=np.float64)
    if df is not None:
        df_in = np.asarray(df, dtype=np.float64)
        orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_in.shape)
        df_flat = np.broadcast_to(df_in, orig_shape).ravel()
    else:
        orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape)
        df_flat = None
    lfc_flat = np.broadcast_to(lfc_arr, orig_shape).ravel()
    se_flat = np.broadcast_to(se_arr, orig_shape).ravel()

    d_eff = np.maximum(np.abs(lfc_flat + mu_scale_shift) - tau, 0.0)
    s = se_flat
    divisor = max(n_tests or 1, 1)
    p_crit = alpha / divisor
    bad = ~np.isfinite(lfc_flat + mu_scale_shift) | ~np.isfinite(lfc_threshold) | ~np.isfinite(se_flat) | (se_flat < 0)
    if df_flat is not None:
        bad |= ~(df_flat > 0)
    if alpha <= 0.0 or p_crit >= 1.0:
        result = np.where((d_eff <= 0) | (alpha <= 0), 0.0, np.inf)
        return np.where(bad, np.nan, result).reshape(orig_shape)

    log_crit = math.log(alpha) - math.log(float(divisor))
    z_norm = _neg_ndtri_exp(log_crit - math.log(2.0))
    out = np.zeros(lfc_flat.size, dtype=np.float64)
    out[bad] = np.nan
    gaussian = ~bad if df_flat is None else ~bad & (np.isposinf(df_flat) | (s == 0))
    radius = d_eff[gaussian] / z_norm
    sigma = s[gaussian]
    ratio = np.divide(sigma, radius, out=np.ones_like(radius), where=radius > sigma)
    out[gaussian] = radius * np.sqrt((1. - ratio) * (1. + ratio))
    if df_flat is None:
        return out.reshape(orig_shape)
    good = ~bad & ~gaussian & (df_flat >= 1e-20) & (d_eff > 0.)
    if not np.any(good):
        return out.reshape(orig_shape)

    good[good] &= _log_student_ratio(d_eff[good], s[good], df_flat[good]) < log_crit
    ix = np.flatnonzero(good)
    if ix.size:
        lo = np.zeros(ix.size)
        hi = np.full(ix.size, 1. / z_norm)
        deep = log_crit < -690
        for _ in range(48):
            mid = (lo + hi) / 2
            tail = _student_gaussian_tail(d_eff[ix], s[ix], df_flat[ix], mid*d_eff[ix], log=deep)
            below = tail < (log_crit if deep else p_crit)
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[ix] = ((lo + hi) / 2) * d_eff[ix]

    return out.reshape(orig_shape)

def scale_propagate_from_fit(fit, counts, design, contrast, gamma_scale,
                             mu_scale_shift=0., lfc_threshold=0., n_threads=0):
    """Propagate the fitted null statistic and respect one-sided empty-arm boundaries."""
    lfc, se, t = (np.asarray(fit[k]) for k in ("lfc_log2", "se_log2", "t_stat"))
    use = fit["testable"] & np.isfinite(t) & (t != 0) & (lfc != 0) & (se > 0)
    se_null = np.divide(abs(lfc), abs(t), out=se.copy(), where=use)
    profile = use & (se_null < se * (1 - 1e-6))
    theta = lfc + mu_scale_shift
    d = np.maximum(abs(theta) - max(0., lfc_threshold), 0.)
    same = np.sign(theta) == np.sign(lfc)
    se_scale = se.copy()
    blend = profile & same
    frac = np.minimum(1., d[blend] / abs(lfc[blend]))
    se_scale[blend] = np.exp((1-frac)*np.log(se[blend]) + frac*np.log(se_null[blend]))
    if mu_scale_shift == 0 and lfc_threshold == 0:
        se_scale[use] = se_null[use]
    sc = scale_propagated_pvalues(lfc, se_scale, fit["df_eff"], gamma_scale=gamma_scale,
                                  mu_scale_shift=mu_scale_shift, lfc_threshold=lfc_threshold,
                                  n_threads=n_threads)
    gs = scale_robustness_breakpoint(lfc, se_scale, df=fit["df_eff"], mu_scale_shift=mu_scale_shift,
                                     lfc_threshold=lfc_threshold, n_threads=n_threads)
    neutral = ~fit["testable"] & np.isfinite(fit["p_raw"])
    crossed = fit["testable"] & (lfc != 0.) & ~same & np.isfinite(theta)
    if crossed.any() and np.isfinite(lfc_threshold) and np.isfinite(gamma_scale):
        # Identify the empty side in the tested direction, including fits in
        # which the conservative Wald floor already equals the profile SE.
        x, c, _ = explicit_intercept(np.asarray(design, float), np.asarray(contrast, float))
        constant = np.flatnonzero((x == x[0]).all(axis=0) & (x[0] != 0))
        if constant.size:
            j = constant[0]
            shift = np.where(np.ptp(x, axis=0) > 0, x.min(axis=0), 0.)
            c = c - c[j]*shift/x[0,j]
            x = x - shift
        scale = np.max(abs(x), axis=0)
        scale[scale == 0] = 1.
        x, c = x / scale, c / scale
        u, d, vt = np.linalg.svd(x, full_matrices=False)
        keep = d > d.max(initial=0.)*np.finfo(float).eps*max(x.shape)
        q = u[:,keep]
        dual = (vt[keep] @ c) / d[keep]
        for g in np.flatnonzero(crossed):
            row = counts[g:g+1]
            values = row.toarray().ravel() if hasattr(row, "toarray") else np.asarray(row).ravel()
            neutral[g] |= unbounded_contrast(q, values > 0, np.sign(lfc[g]) * dual)
    sc["p_scale"][neutral] = 1.
    gs[neutral] = 0.
    if gamma_scale == 0 and mu_scale_shift == 0 and lfc_threshold == 0:
        sc["p_scale"] = fit["p_raw"].copy()
    sc["se_comp_log2"] = se_scale
    return sc, gs


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Scale-Propagated Equivalence Testing (TOST, Zero SciPy)
# ---------------------------------------------------------------------------

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_LANCZOS_G: float = 7.0
_LANCZOS_COEFFS: tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def _pure_norm_sf(z: np.ndarray) -> np.ndarray:
    """Exact standard normal upper tail P(Z >= z) with zero SciPy dependency."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if has_core_symbol("quickmaffs_norm_sf_f64"):
        flat = arr.ravel()
        out = np.empty_like(flat)
        fin = np.isfinite(flat)
        if np.any(fin):
            out[fin] = norm_sf_native(flat[fin])
        if not np.all(fin):
            out[~fin] = np.where(np.isnan(flat[~fin]), np.nan, np.where(flat[~fin] > 0.0, 0.0, 1.0))
        return out.reshape(arr.shape)
    flat = arr.ravel()
    out = np.fromiter(
        (0.5 * math.erfc(float(v) * _INV_SQRT_2) if math.isfinite(float(v)) else (
            math.nan if math.isnan(float(v)) else (0.0 if v > 0.0 else 1.0)
        ) for v in flat),
        dtype=np.float64,
        count=flat.size,
    )
    return out.reshape(arr.shape)


def _pure_lgamma_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized log-gamma for positive real arrays/scalars (Lanczos g=7, rel err < 1e-14)."""
    z_in = np.asarray(z, dtype=np.float64)
    orig_shape = z_in.shape
    z_arr = np.atleast_1d(z_in).ravel()
    small = z_arr < 0.5
    # Exact shift identity lgamma(z) = lgamma(z + 1) - log(z) for z in (0, 0.5):
    # avoids reflection sine underflow on subnormal inputs (e.g. z = 1e-310).
    z_eval = np.where(small, z_arr + 1.0, z_arr)
    w = z_eval - 1.0
    x = np.full_like(w, _LANCZOS_COEFFS[0])
    for idx, coeff in enumerate(_LANCZOS_COEFFS[1:], start=1):
        x = x + coeff / (w + float(idx))
    t = w + (_LANCZOS_G + 0.5)
    res = _HALF_LOG_2PI + (w + 0.5) * np.log(t) - t + np.log(x)
    if np.any(small):
        res = res.copy()
        res[small] = res[small] - np.log(z_arr[small])
    return res.reshape(orig_shape)


def _pure_betacf_vec(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized modified Lentz continued fraction returning (h, converged_mask)."""
    fpmin = 1e-300
    eps = 3e-15
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = np.ones_like(x)
    d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < fpmin, fpmin, d)
    d = 1.0 / d
    h = d.copy()
    conv = np.zeros(x.shape, dtype=bool)
    for m in range(1, 301):
        mf = float(m)
        m2 = 2.0 * mf
        aa = mf * (b - mf) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < fpmin, fpmin, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        h = h * d * c
        aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < fpmin, fpmin, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        delta = d * c
        h = h * delta
        conv = np.abs(delta - 1.0) < eps
        if bool(np.all(conv)):
            break
    return h, conv


def _pure_betainc_vec(
    a: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    omx: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized regularized incomplete beta I_x(a, b) with zero SciPy dependency."""
    a_arr, b_arr, x_arr = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(x, dtype=np.float64),
    )
    omx_arr = (
        np.broadcast_to(np.asarray(omx, dtype=np.float64), a_arr.shape)
        if omx is not None
        else (1.0 - x_arr)
    )
    out = np.empty(a_arr.shape, dtype=np.float64)
    lo = x_arr <= 0.0
    hi = omx_arr <= 0.0
    mid = (~lo) & (~hi)
    out[lo] = 0.0
    out[hi] = 1.0
    if not np.any(mid):
        return out

    am = a_arr[mid]
    bm = b_arr[mid]
    xm = x_arr[mid]
    om = np.maximum(omx_arr[mid], 0.0)
    # Cancellation-free symmetry boundary test: x >= (a+1)/(a+b+2) <=> (1-x) <= (b+1)/(a+b+2)
    flip = np.where(
        xm > 0.5,
        om <= (bm + 1.0) / (am + bm + 2.0),
        xm >= (am + 1.0) / (am + bm + 2.0),
    )
    ae = np.where(flip, bm, am)
    be = np.where(flip, am, bm)
    xe = np.where(flip, om, xm)
    oe = np.where(flip, xm, om)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_xe = np.where(oe < 0.5, np.log1p(-oe), np.log(np.maximum(xe, 1e-300)))
        log_oe = np.where(xe < 0.5, np.log1p(-xe), np.log(np.maximum(oe, 1e-300)))
        # Avoid catastrophic cancellation in lgamma(z + 0.5) - lgamma(z) for large z (Student-t high df)
        half_a = (ae == 0.5) & (be >= 1e3)
        half_b = (be == 0.5) & (ae >= 1e3)
        asymp = half_a | half_b
        log_beta_inv = _pure_lgamma_vec(ae + be) - _pure_lgamma_vec(ae) - _pure_lgamma_vec(be)
        if np.any(asymp):
            z_big = np.where(half_a, be, ae)[asymp]
            inv_z = 1.0 / z_big
            inv_z2 = inv_z * inv_z
            log_ratio = (
                0.5 * np.log(z_big)
                - 0.125 * inv_z
                + (inv_z * inv_z2) * (1.0 / 192.0 - inv_z2 / 640.0)
            )
            log_beta_inv[asymp] = log_ratio - 0.5 * math.log(math.pi)
        log_bt = log_beta_inv + ae * log_xe + be * log_oe
    cf, conv = _pure_betacf_vec(ae, be, xe)
    under = log_bt < -745.0
    val = np.where(
        under,
        0.0,
        np.exp(np.maximum(log_bt, -745.0)) * cf / ae,
    )
    val = np.clip(val, 0.0, 1.0)
    res_mid = np.where(flip, 1.0 - val, val)
    # Large-(a, b) near-mean fallback only when non-underflowing Lentz CF has not converged
    need_fb = (~conv) & (~under)
    if np.any(need_fb):
        an = am[need_fb]
        bn = bm[need_fb]
        xn = xm[need_fb]
        on = om[need_fb]
        ab = an + bn
        # Cancellation-free x - a/(a+b) = (b*x - a*(1-x)) / (a+b)
        diff_n = (bn * xn - an * on) / ab
        sd_n = np.sqrt((an / ab) * (bn / ab) / (ab + 1.0))
        z_n = diff_n / np.maximum(sd_n, 1e-300)
        res_mid[need_fb] = np.clip(1.0 - _pure_norm_sf(z_n), 0.0, 1.0)
    out[mid] = res_mid
    return out


def _pure_log_student_sf_ratio(distance: np.ndarray, se: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact log one-sided Student tail log P(se * T_df >= distance) for distance >= 0, se > 0."""
    d, s, nu = np.broadcast_arrays(
        np.asarray(distance, dtype=np.float64),
        np.asarray(se, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    out = np.empty(d.shape, dtype=np.float64)
    zero_d = d == 0.0
    out[zero_d] = -math.log(2.0)
    pos = ~zero_d
    if not np.any(pos):
        return out

    dp = d[pos]
    sp = s[pos]
    np_ = nu[pos]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_t = np.log(dp) - np.log(sp)
        deep = np.isfinite(np_) & (np_ >= 1e-20) & (2.0 * log_t - np.log(np_) > 45.0)
    res = np.empty_like(dp)
    if np.any(deep):
        nd = np_[deep]
        a = 0.5 * nd
        lt = log_t[deep]
        # Exact leading asymptotic term: 0.5 * (df / t^2)^(df/2) / (a * B(a, 1/2))
        # Relative error < O(x) < 3e-20 when 2*log_t - log(df) > 45!
        lbeta = _pure_lgamma_vec(a) + 0.5 * math.log(math.pi) - _pure_lgamma_vec(a + 0.5)
        res[deep] = a * (np.log(nd) - 2.0 * lt) - np.log(a) - lbeta - math.log(2.0)
    reg = ~deep
    if np.any(reg):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            t_reg = dp[reg] / sp[reg]
        sf_reg = _pure_student_sf_pos(t_reg, np_[reg])
        with np.errstate(divide="ignore"):
            log_sf = np.where(sf_reg > 0.0, np.log(np.maximum(sf_reg, 1e-323)), -np.inf)
        # For Gaussian-limit deep tails where erfc underflows to 0, use asymptotic log normal tail
        under = (sf_reg == 0.0) & np.isfinite(t_reg)
        if np.any(under):
            tu = t_reg[under]
            nu_u = np_[reg][under]
            with np.errstate(over="ignore", divide="ignore"):
                log_sf[under] = np.where(
                    np.isposinf(nu_u) | (nu_u >= 1e12),
                    -0.5 * tu * tu - np.log(np.maximum(tu, 1.0)) - _HALF_LOG_2PI,
                    -0.5 * nu_u * np.log1p((tu * tu) / nu_u),
                )
        res[reg] = log_sf
    out[pos] = res
    return out


def _pure_student_sf_ratio(distance: np.ndarray, se: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact one-sided Student tail P(se * T_df >= distance) for distance >= 0, se > 0, zero SciPy."""
    d, s, nu = np.broadcast_arrays(
        np.asarray(distance, dtype=np.float64),
        np.asarray(se, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    out = np.empty(d.shape, dtype=np.float64)
    zero_d = d == 0.0
    out[zero_d] = 0.5
    pos = ~zero_d
    if not np.any(pos):
        return out

    dp = d[pos]
    sp = s[pos]
    np_ = nu[pos]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_t = np.log(dp) - np.log(sp)
        deep = np.isfinite(np_) & (np_ >= 1e-20) & (2.0 * log_t - np.log(np_) > 45.0)
    res = np.empty_like(dp)
    if np.any(deep):
        nd = np_[deep]
        a = 0.5 * nd
        lt = log_t[deep]
        lbeta = _pure_lgamma_vec(a) + 0.5 * math.log(math.pi) - _pure_lgamma_vec(a + 0.5)
        log_p = a * (np.log(nd) - 2.0 * lt) - np.log(a) - lbeta - math.log(2.0)
        res[deep] = np.where(log_p < -745.0, 0.0, np.clip(np.exp(np.minimum(log_p, 0.0)), 0.0, 0.5))
    reg = ~deep
    if np.any(reg):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            t_reg = dp[reg] / sp[reg]
        res[reg] = _pure_student_sf_pos(t_reg, np_[reg])
    out[pos] = res
    return out


def _pure_student_sf_pos(t_abs: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact one-sided Student-t upper tail P(T_df >= t_abs) for t_abs >= 0, zero SciPy."""
    t_arr, df_arr = np.broadcast_arrays(
        np.asarray(t_abs, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    out = np.empty(t_arr.shape, dtype=np.float64)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        gauss = np.isposinf(df_arr) | ((df_arr >= 1e12) & ((t_arr ** 4) / (4.0 * df_arr) < 1e-11))
    if np.any(gauss):
        out[gauss] = _pure_norm_sf(t_arr[gauss])
    fin = ~gauss
    if np.any(fin):
        tf = t_arr[fin]
        nf = df_arr[fin]
        tiny = nf < 1e-20
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            nf_safe = np.where(tiny, 1.0, nf)
            log_t = np.where(tf > 0.0, np.log(np.where(tf > 0.0, tf, 1.0)), -np.inf)
            deep = (~tiny) & np.isfinite(tf) & (tf > 0.0) & (2.0 * log_t - np.log(nf_safe) > 45.0)
        sf = np.empty_like(tf)
        if np.any(deep):
            nd = nf_safe[deep]
            a = 0.5 * nd
            lt = log_t[deep]
            lbeta = _pure_lgamma_vec(a) + 0.5 * math.log(math.pi) - _pure_lgamma_vec(a + 0.5)
            log_p = a * (np.log(nd) - 2.0 * lt) - np.log(a) - lbeta - math.log(2.0)
            sf[deep] = np.where(log_p < -745.0, 0.0, np.clip(np.exp(np.minimum(log_p, 0.0)), 0.0, 0.5))
        reg = ~deep
        if np.any(reg):
            tr = tf[reg]
            nr = nf_safe[reg]
            sf[reg] = 0.5 * np.asarray(t_sf_two_sided(tr, nr, use_native=False), dtype=np.float64)
        sf = np.where(tiny, 0.5, np.where(tf == 0.0, 0.5, np.where(np.isposinf(tf), 0.0, sf)))
        out[fin] = np.clip(sf, 0.0, 0.5)
    return out


def _pure_student_cdf_ratio(diff: np.ndarray, se: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact signed Student-t CDF P(se * T_df <= diff) avoiding diff/se overflow/underflow."""
    d_arr, s_arr, df_arr = np.broadcast_arrays(
        np.asarray(diff, dtype=np.float64),
        np.asarray(se, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
    )
    sf = _pure_student_sf_ratio(np.abs(d_arr), s_arr, df_arr)
    return np.where(d_arr >= 0.0, 1.0 - sf, sf)


def _pure_student_gaussian_one_sided_tail(
    distance: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    gamma: np.ndarray | float,
    order: int = 48,
) -> np.ndarray:
    """Pure-NumPy exact one-sided tail P(se * T_df + gamma * Z >= distance) for distance >= 0."""
    dist_a, se_a, df_a, gam_a = np.broadcast_arrays(
        np.asarray(distance, dtype=np.float64),
        np.asarray(se, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
        np.asarray(gamma, dtype=np.float64),
    )
    peak = np.maximum(np.maximum(dist_a, se_a), gam_a)
    unit = np.where(peak > 1e250, 64.0, np.where((peak > 0.0) & (peak < 1e-250), peak, 1.0))
    dist_s, se_s, gam_s = dist_a / unit, se_a / unit, gam_a / unit
    u, weights = _scale_quadrature_rule(order)
    with np.errstate(over="ignore", divide="ignore"):
        pivot = np.clip(dist_s / gam_s, -44.0, 44.0)
    total = np.zeros_like(pivot)

    def _log_integrand(z_val: np.ndarray) -> np.ndarray:
        return -0.5 * z_val * z_val + _pure_log_student_sf_ratio(
            np.maximum(dist_s - gam_s * z_val, 0.0), se_s, df_a
        )

    edges: list[float | np.ndarray] = [-44.0, -12.0, -6.0, 0.0, 6.0, 12.0]
    if np.any((pivot > 12.0) & (dist_s > 12.0 * np.hypot(se_s, gam_s))):
        lo, hi = np.zeros_like(pivot), pivot.copy()
        for _ in range(24):
            left = (2.0 * lo + hi) / 3.0
            right = (lo + 2.0 * hi) / 3.0
            rising = _log_integrand(left) < _log_integrand(right)
            lo = np.where(rising, left, lo)
            hi = np.where(rising, hi, right)
        mode = 0.5 * (lo + hi)
        edges.extend(np.clip(mode + step, 12.0, 44.0) for step in (-4.0, 0.0, 4.0))
    edges.append(44.0)

    for left, right in zip(edges, edges[1:]):
        anchor = np.clip(pivot, left, right)[..., None]
        for end in (left, right):
            width = np.asarray(end)[..., None] - anchor
            z = anchor + width * (u ** 4)
            jac = 4.0 * np.abs(width) * (u ** 3)
            diff = gam_s[..., None] * z - dist_s[..., None]
            prob = _pure_student_cdf_ratio(diff, se_s[..., None], df_a[..., None])
            total = total + np.sum(weights * jac * np.exp(-0.5 * z * z) * prob, axis=-1)
    return np.minimum(0.5, _INV_SQRT_2PI * total)


def _one_sided_scale_tail(
    distance: np.ndarray,
    se: np.ndarray,
    df: np.ndarray,
    gamma: np.ndarray | float,
    *,
    use_native: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    """Exact one-sided probability P(se * T_df + gamma * Z >= distance) for signed distance."""
    d_flat = np.asarray(distance, dtype=np.float64).ravel()
    s_flat = np.asarray(se, dtype=np.float64).ravel()
    df_flat = np.asarray(df, dtype=np.float64).ravel()
    g_arr = np.broadcast_to(np.asarray(gamma, dtype=np.float64), d_flat.shape).ravel()
    out = np.full(d_flat.size, np.nan, dtype=np.float64)
    if d_flat.size == 0:
        return out

    inf_g = np.isposinf(g_arr)
    out[inf_g] = 0.5

    # Exact zero-SE branch
    zero_se = (~inf_g) & (s_flat == 0.0)
    if np.any(zero_se):
        dz = d_flat[zero_se]
        gz = g_arr[zero_se]
        z_g0 = gz == 0.0
        res_z = np.empty_like(dz)
        if np.any(z_g0):
            res_z[z_g0] = np.where(dz[z_g0] > 0.0, 0.0, 1.0)
        if np.any(~z_g0):
            res_z[~z_g0] = _pure_norm_sf(dz[~z_g0] / gz[~z_g0])
        out[zero_se] = res_z

    # Degenerate tiny-df branch (matches scale_propagated_pvalues)
    tiny_df = (~inf_g) & (~zero_se) & (df_flat < 1e-20)
    if np.any(tiny_df):
        out[tiny_df] = 0.5

    act = (~inf_g) & (~zero_se) & (~tiny_df)
    if not np.any(act):
        return out

    da = d_flat[act]
    sa = s_flat[act]
    dfa = df_flat[act]
    ga = g_arr[act]
    abs_d = np.abs(da)
    scalar_gamma = bool(np.all(ga == ga[0]))

    if use_native and has_core_symbol("quickmaffs_scale_propagated_pvalues_f64"):
        if scalar_gamma:
            two_sided = scale_propagated_pvalues_native(
                lfc_log2=abs_d,
                se_log2=sa,
                df=dfa,
                gamma_scale=float(ga[0]),
                mu_scale_shift=0.0,
                lfc_threshold=0.0,
                n_threads=n_threads,
            )["p_scale"]
            s_abs = 0.5 * np.clip(two_sided, 0.0, 1.0)
        else:
            # Exact homogeneity: P(s*T_df + g*Z >= d) == P((s/g)*T_df + 1*Z >= d/g) for g > 0.
            s_abs = np.empty_like(abs_d)
            g_zero = ga == 0.0
            if np.any(g_zero):
                two_0 = scale_propagated_pvalues_native(
                    lfc_log2=abs_d[g_zero],
                    se_log2=sa[g_zero],
                    df=dfa[g_zero],
                    gamma_scale=0.0,
                    mu_scale_shift=0.0,
                    lfc_threshold=0.0,
                    n_threads=n_threads,
                )["p_scale"]
                s_abs[g_zero] = 0.5 * np.clip(two_0, 0.0, 1.0)
            g_pos = ~g_zero
            if np.any(g_pos):
                two_1 = scale_propagated_pvalues_native(
                    lfc_log2=abs_d[g_pos] / ga[g_pos],
                    se_log2=sa[g_pos] / ga[g_pos],
                    df=dfa[g_pos],
                    gamma_scale=1.0,
                    mu_scale_shift=0.0,
                    lfc_threshold=0.0,
                    n_threads=n_threads,
                )["p_scale"]
                s_abs[g_pos] = 0.5 * np.clip(two_1, 0.0, 1.0)
    else:
        p_zero = _pure_student_sf_ratio(abs_d, sa, dfa)
        pos_g = ga > 0.0
        s_abs = p_zero.copy()
        if np.any(pos_g):
            dg = abs_d[pos_g]
            sg = sa[pos_g]
            dfg = dfa[pos_g]
            gg = ga[pos_g]
            scale = np.maximum(sg, gg)
            denom = np.hypot(sg / scale, gg / scale)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                z = (dg / scale) / denom
                correction = (z * ((sg / scale) / denom)) ** 4 / dfg / 4.0
            gauss = np.isposinf(dfg) | ((dfg >= 1e5) & (correction < 1e-8))
            s_g_out = np.empty_like(dg)
            if np.any(gauss):
                s_g_out[gauss] = _pure_norm_sf(z[gauss])
            fin = ~gauss
            if np.any(fin):
                s_g_out[fin] = _pure_student_gaussian_one_sided_tail(
                    dg[fin], sg[fin], dfg[fin], gg[fin]
                )
            s_abs[pos_g] = np.clip(np.maximum(s_g_out, p_zero[pos_g]), 0.0, 0.5)

    out[act] = np.where(da > 0.0, s_abs, np.where(da < 0.0, 1.0 - s_abs, 0.5))
    return out


def test_equivalence(
    lfc_log2: np.ndarray,
    se_comp_log2: np.ndarray,
    df: np.ndarray,
    equivalence_margin: float,
    *,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    testable: np.ndarray | None = None,
    alpha: float = 0.05,
    use_native: bool = True,
    n_threads: int = 0,
) -> dict[str, object]:
    """Exact Scale-Propagated Two One-Sided Tests (TOST) for bioequivalence / unchanged expression.

    Tests the composite equivalence null
        ``H_0: |beta + delta_scale| >= Delta``  vs  ``H_1: |beta + delta_scale| < Delta``
    where ``Delta = equivalence_margin > 0`` and ``delta_scale ~ N(mu_scale_shift, gamma_scale^2)``
    uses the same additive scale-shift convention as ``scale_propagated_pvalues``
    (``lfc_adjusted_log2 = lfc_log2 + mu_scale_shift``).

    By the Intersection-Union Test (IUT) principle (Berger 1982),
        ``p_equiv = max(p_upper, p_lower)``
    achieves Type I error rate at most ``alpha`` everywhere on the boundary ``|theta| = Delta``
    (approaching ``alpha`` when ``Delta >> se_total``), strictly increases with ``gamma_scale``
    inside ``(-Delta, Delta)``, and never falsely certifies underpowered genes (large
    ``se_comp_log2`` or ``gamma_scale = +inf``) as equivalent. Zero SciPy dependency.
    """
    if isinstance(equivalence_margin, (bool, np.bool_, str, bytes)):
        raise ValueError(f"equivalence_margin must be a positive finite float, got {equivalence_margin!r}.")
    try:
        delta = float(equivalence_margin)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"equivalence_margin must be a positive finite float, got {equivalence_margin!r}."
        ) from exc
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError(f"equivalence_margin must be finite and > 0, got {equivalence_margin!r}.")

    if isinstance(gamma_scale, (bool, np.bool_, str, bytes)):
        raise ValueError(f"gamma_scale must be a non-negative float, got {gamma_scale!r}.")
    try:
        gamma = float(gamma_scale)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gamma_scale must be a non-negative float, got {gamma_scale!r}.") from exc
    if np.isnan(gamma) or gamma < 0.0:
        raise ValueError(f"gamma_scale must be >= 0 (or +inf), got {gamma_scale!r}.")

    if isinstance(mu_scale_shift, (bool, np.bool_, str, bytes)):
        raise ValueError(f"mu_scale_shift must be a finite float, got {mu_scale_shift!r}.")
    try:
        mu_shift = float(mu_scale_shift)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"mu_scale_shift must be a finite float, got {mu_scale_shift!r}.") from exc
    if not np.isfinite(mu_shift):
        raise ValueError(f"mu_scale_shift must be finite, got {mu_scale_shift!r}.")

    if isinstance(alpha, (bool, np.bool_, str, bytes)):
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}.")
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}.") from exc
    if not np.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}.")

    for name, val in (("lfc_log2", lfc_log2), ("se_comp_log2", se_comp_log2), ("df", df)):
        if np.ma.is_masked(val):
            raise ValueError(f"{name} contains masked entries; pass NaN or an explicit testable mask instead.")

    lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
    se_arr = np.asarray(se_comp_log2, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    orig_shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_arr.shape)

    lfc_flat = np.broadcast_to(lfc_arr, orig_shape).ravel()
    se_flat = np.broadcast_to(se_arr, orig_shape).ravel()
    df_flat = np.broadcast_to(df_arr, orig_shape).ravel()
    with np.errstate(over="ignore"):
        theta_flat = lfc_flat + mu_shift

    good = (
        np.isfinite(lfc_flat)
        & np.isfinite(se_flat)
        & (se_flat >= 0.0)
        & (~np.isnan(df_flat))
        & (df_flat > 0.0)
    )
    if testable is not None:
        if np.ma.is_masked(testable):
            raise ValueError("testable contains masked entries.")
        raw_t = np.asarray(testable)
        if raw_t.shape != orig_shape:
            raise ValueError(f"testable shape {raw_t.shape} must match broadcast shape {orig_shape}.")
        good &= _validate_bool_mask(raw_t, "testable", lfc_flat.size)

    p_upper = np.full(lfc_flat.size, np.nan, dtype=np.float64)
    p_lower = np.full(lfc_flat.size, np.nan, dtype=np.float64)
    p_equiv = np.full(lfc_flat.size, np.nan, dtype=np.float64)
    se_total = np.full(lfc_flat.size, np.nan, dtype=np.float64)

    if np.any(good):
        lfc_g = lfc_flat[good]
        s_g = se_flat[good]
        df_g = df_flat[good]
        with np.errstate(over="ignore"):
            se_total[good] = np.hypot(s_g, gamma)
        # Rescale extreme-magnitude finite inputs before forming boundary distances
        # (prevents overflow in delta +/- (lfc + mu_shift) near float64 max).
        gam_fin = gamma if np.isfinite(gamma) else 0.0
        peak_g = np.maximum(
            np.maximum(np.abs(lfc_g), abs(mu_shift)),
            np.maximum(delta, np.maximum(s_g, gam_fin)),
        )
        need_scale = peak_g > 1e150
        if np.any(need_scale):
            unit_g = np.where(need_scale, peak_g, 1.0)
            th_s = (lfc_g / unit_g) + (mu_shift / unit_g)
            delta_s = delta / unit_g
            se_s = s_g / unit_g
            gam_s = np.where(np.isposinf(gamma), np.inf, gamma / unit_g)
            d_upper = delta_s - th_s
            d_lower = delta_s + th_s
            pu = _one_sided_scale_tail(d_upper, se_s, df_g, gam_s, use_native=use_native, n_threads=n_threads)
            pl = _one_sided_scale_tail(d_lower, se_s, df_g, gam_s, use_native=use_native, n_threads=n_threads)
        else:
            th_g = lfc_g + mu_shift
            d_upper = delta - th_g
            d_lower = delta + th_g
            pu = _one_sided_scale_tail(d_upper, s_g, df_g, gamma, use_native=use_native, n_threads=n_threads)
            pl = _one_sided_scale_tail(d_lower, s_g, df_g, gamma, use_native=use_native, n_threads=n_threads)
        p_upper[good] = np.clip(pu, 0.0, 1.0)
        p_lower[good] = np.clip(pl, 0.0, 1.0)
        p_equiv[good] = np.maximum(p_upper[good], p_lower[good])

    p_equiv_out = p_equiv.reshape(orig_shape)
    q_equiv_out = bh_adjust(p_equiv_out)
    equivalent_out = (not np.isposinf(gamma)) & np.isfinite(q_equiv_out) & (q_equiv_out <= alpha_f)

    return {
        "p_equiv": p_equiv_out,
        "q_equiv": q_equiv_out,
        "equivalent": equivalent_out,
        "p_upper": p_upper.reshape(orig_shape),
        "p_lower": p_lower.reshape(orig_shape),
        "lfc_adjusted_log2": theta_flat.reshape(orig_shape),
        "se_total_log2": se_total.reshape(orig_shape),
        "equivalence_margin": delta,
        "gamma_scale": gamma,
    }


test_equivalence.__test__ = False


# ---------------------------------------------------------------------------
# Half-Sample Mode (HSM) Compositional-Shift-Resistant Normalization (Zero SciPy)
# ---------------------------------------------------------------------------


def _as_real_numeric_array(raw: object, name: str) -> np.ndarray:
    """Validate and convert real numeric input to float64 (rejects masked/bool/complex/non-numeric)."""
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} must not be a masked array.")
    if hasattr(raw, "tocsr") and hasattr(raw, "toarray") and getattr(raw, "ndim", None) == 2:
        arr = np.asarray(raw.toarray())
    else:
        arr = np.asarray(raw)
    if arr.dtype == bool or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be real numeric, not boolean.")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric, not complex.")
    if not (np.issubdtype(arr.dtype, np.number) or arr.size == 0):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}.")
    return np.asarray(arr, dtype=np.float64)


def _hsm_sorted(s: np.ndarray) -> float:
    """Recursive Half-Sample Mode on a non-empty 1D ascending finite float64 array.

    Uses exact midpoint/symmetric tie-breaking with a machine-epsilon width tolerance
    so negation equivariance ``HSM(-x) == -HSM(x)``, affine equivariance
    ``HSM(a*x + b) == a*HSM(x) + b``, and permutation invariance on discrete/tied
    inputs hold cleanly without 1-ULP rounding flips, with overflow-safe width
    evaluation near float64 max.
    """
    n = int(s.size)
    if n == 1:
        return float(s[0])
    peak = max(abs(float(s[0])), abs(float(s[-1])))
    scale_half = peak > 1e150
    tol_w = 64.0 * np.finfo(np.float64).eps * (0.5 * peak if scale_half else peak)
    if n == 2:
        return float(0.5 * s[0] + 0.5 * s[1]) if scale_half else float(0.5 * (s[0] + s[1]))
    if n == 3:
        if scale_half:
            w1 = 0.5 * float(s[1]) - 0.5 * float(s[0])
            w2 = 0.5 * float(s[2]) - 0.5 * float(s[1])
            if w1 + tol_w < w2:
                return float(0.5 * s[0] + 0.5 * s[1])
            if w2 + tol_w < w1:
                return float(0.5 * s[1] + 0.5 * s[2])
            return float(s[1])
        w1 = float(s[1]) - float(s[0])
        w2 = float(s[2]) - float(s[1])
        if w1 + tol_w < w2:
            return float(0.5 * (s[0] + s[1]))
        if w2 + tol_w < w1:
            return float(0.5 * (s[1] + s[2]))
        return float(s[1])

    h = (n + 1) // 2
    if scale_half:
        widths = 0.5 * s[h - 1 :] - 0.5 * s[: n - h + 1]
    else:
        widths = s[h - 1 :] - s[: n - h + 1]
    min_w = float(np.min(widths))
    ties = np.flatnonzero(widths <= min_w + tol_w)
    k = int(ties.size)
    if k == 1:
        idx = int(ties[0])
        return _hsm_sorted(s[idx : idx + h])
    if (k & 1) == 1:
        idx = int(ties[k // 2])
        return _hsm_sorted(s[idx : idx + h])
    idx_lo = int(ties[k // 2 - 1])
    idx_hi = int(ties[k // 2])
    if min_w <= tol_w and (
        (0.5 * float(s[idx_lo + h - 1]) - 0.5 * float(s[idx_lo]) <= tol_w)
        if scale_half
        else (float(s[idx_lo + h - 1]) - float(s[idx_lo]) <= tol_w)
    ) and (
        (0.5 * float(s[idx_hi + h - 1]) - 0.5 * float(s[idx_hi]) <= tol_w)
        if scale_half
        else (float(s[idx_hi + h - 1]) - float(s[idx_hi]) <= tol_w)
    ):
        a_v = float(s[idx_lo])
        b_v = float(s[idx_hi])
        return (0.5 * a_v + 0.5 * b_v) if scale_half else (0.5 * (a_v + b_v))
    left_m = _hsm_sorted(s[idx_lo : idx_lo + h])
    right_m = _hsm_sorted(s[idx_hi : idx_hi + h])
    return (0.5 * left_m + 0.5 * right_m) if scale_half else (0.5 * (left_m + right_m))


def half_sample_mode(x: np.ndarray) -> float:
    """Robertson-Cryer (1974) / Bickel-Fruehwirth (2006) recursive Half-Sample Mode (HSM).

    Estimates the modal location of a 1D real sample in ``O(n log n)`` time with an
    asymptotic 50% breakdown point against asymmetric shifts. Non-finite entries are
    ignored; returns ``np.nan`` when no finite values remain.

    Guarantees exact negation equivariance ``half_sample_mode(-x) == -half_sample_mode(x)``
    and affine equivariance ``half_sample_mode(a * x + b) == a * half_sample_mode(x) + b``
    for ``a > 0`` via symmetric tie-breaking. Zero SciPy dependency.
    """
    arr = _as_real_numeric_array(x, "x")
    if arr.ndim != 1:
        raise ValueError(f"x must be a 1D array, got shape {arr.shape}.")
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return float("nan")
    return _hsm_sorted(np.sort(vals))


def mode_center_log2(
    log2_abundance: np.ndarray,
    *,
    min_obs_frac: float = 0.5,
    return_shifts: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compositional-shift-resistant Half-Sample Mode centering for log2 abundance matrices.

    Pre-centers each sample by its median across retained features before building the
    per-feature mean reference profile (exact log-space counterpart of the geometric-mean
    reference in ``mode_size_factors``, avoiding order-statistic skew under large arm shifts)
    and estimating residual sample shifts via ``half_sample_mode``. This yields exact
    sample-shift invariance (up to a single global scalar offset), exact idempotence,
    row-permutation invariance, and sample-permutation equivariance while resisting
    asymmetric compositional shifts up to nearly 50% of features.

    Parameters
    ----------
    log2_abundance : ndarray of shape (G, N)
        Log2 intensity / abundance matrix (``NaN`` allowed for missing values).
    min_obs_frac : float, default 0.5
        Minimum fraction of samples in which a feature must be observed to enter the
        reference profile (falls back to ``>= 2`` samples if fewer than 20 features qualify).
    return_shifts : bool, default False
        When True, return ``(normalized_matrix, shifts)`` where ``shifts`` is median-zero.

    Returns
    -------
    M_norm : ndarray of shape (G, N)
        Mode-centered log2 abundance matrix (or ``(M_norm, shifts)`` if ``return_shifts=True``).
    """
    if isinstance(min_obs_frac, (bool, np.bool_, str, bytes)):
        raise ValueError(f"min_obs_frac must be a finite float in (0, 1], got {min_obs_frac!r}.")
    try:
        mof = float(min_obs_frac)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_obs_frac must be a finite float in (0, 1], got {min_obs_frac!r}.") from exc
    if not math.isfinite(mof) or not (0.0 < mof <= 1.0):
        raise ValueError(f"min_obs_frac must be in (0, 1], got {min_obs_frac!r}.")
    if not isinstance(return_shifts, (bool, np.bool_)):
        raise ValueError(f"return_shifts must be a bool, got {return_shifts!r}.")

    M = _as_real_numeric_array(log2_abundance, "log2_abundance")
    if M.ndim != 2:
        raise ValueError(f"log2_abundance must be a 2D array, got shape {M.shape}.")
    G, N = M.shape
    if G == 0 or N <= 1:
        shifts = np.zeros(N, dtype=np.float64)
        out = M.copy()
        return (out, shifts) if return_shifts else out

    fin = np.isfinite(M)
    n_obs = np.sum(fin, axis=1)
    min_obs = min(N, max(2, int(math.ceil(mof * N))))
    keep = n_obs >= min_obs
    if int(np.sum(keep)) < 20:
        keep = n_obs >= 2
    if not np.any(keep):
        shifts = np.zeros(N, dtype=np.float64)
        out = M.copy()
        return (out, shifts) if return_shifts else out

    Mk = M[keep]
    fink = fin[keep]

    # Pre-center each sample on retained features so arbitrary per-sample shifts
    # cancel identically before computing the robust per-feature median reference.
    sample_med = np.full(N, np.nan, dtype=np.float64)
    for j in range(N):
        col_f = Mk[fink[:, j], j]
        if col_f.size > 0:
            sample_med[j] = float(np.median(col_f))

    with np.errstate(invalid="ignore"):
        M_pre = np.where(fink, Mk - sample_med[None, :], np.nan)
    n_obs_k = np.sum(fink, axis=1)
    ref = np.sum(np.where(fink, M_pre, 0.0), axis=1) / n_obs_k

    raw_shifts = np.full(N, np.nan, dtype=np.float64)
    for j in range(N):
        if math.isfinite(float(sample_med[j])):
            fj = fink[:, j]
            delta_j = half_sample_mode(M_pre[fj, j] - ref[fj])
            if math.isfinite(delta_j):
                raw_shifts[j] = float(sample_med[j]) + delta_j

    fin_s = np.isfinite(raw_shifts)
    if np.any(fin_s):
        med_s = float(np.median(raw_shifts[fin_s]))
        shifts = np.where(fin_s, raw_shifts - med_s, 0.0)
    else:
        shifts = np.zeros(N, dtype=np.float64)

    with np.errstate(invalid="ignore"):
        M_norm = M - shifts[None, :]
    return (M_norm, shifts) if return_shifts else M_norm


def mode_size_factors(
    counts: np.ndarray,
    *,
    min_pos_frac: float = 0.5,
) -> np.ndarray:
    """Half-Sample Mode (HSM) size factors for asymmetric count / spectral-count matrices.

    Computes geometric-mean-1 sample size factors by pre-scaling each sample by its
    overflow-safe total library size, forming the per-gene geometric-mean log reference
    across positive entries of well-detected genes, and estimating residual log size
    factors via ``half_sample_mode``. Strictly scale-equivariant even in the presence
    of zeros, sample-permutation equivariant, and resistant to large asymmetric
    compositional shifts (e.g., 30%+ spike-in or spectral-count mass shifts).

    Parameters
    ----------
    counts : ndarray of shape (G, N)
        Non-negative finite count matrix (no all-zero samples).
    min_pos_frac : float, default 0.5
        Minimum fraction of samples in which a gene must be strictly positive to enter
        the reference profile (falls back to ``>= 2`` samples if fewer than 20 genes qualify).

    Returns
    -------
    sf : ndarray of shape (N,)
        Strictly positive size factors with geometric mean 1.0 (``prod(sf) == 1.0``).
    """
    if isinstance(min_pos_frac, (bool, np.bool_, str, bytes)):
        raise ValueError(f"min_pos_frac must be a finite float in (0, 1], got {min_pos_frac!r}.")
    try:
        mpf = float(min_pos_frac)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_pos_frac must be a finite float in (0, 1], got {min_pos_frac!r}.") from exc
    if not math.isfinite(mpf) or not (0.0 < mpf <= 1.0):
        raise ValueError(f"min_pos_frac must be in (0, 1], got {min_pos_frac!r}.")

    Y = _as_real_numeric_array(counts, "counts")
    if Y.ndim != 2:
        raise ValueError(f"counts must be a 2D array, got shape {Y.shape}.")
    if not np.all(np.isfinite(Y)):
        raise ValueError("counts must contain only finite values.")
    if np.any(Y < 0.0):
        raise ValueError("counts must be non-negative.")

    G, N = Y.shape
    if N == 0:
        return np.ones(0, dtype=np.float64)
    if G == 0 or np.any(np.max(Y, axis=0) <= 0.0):
        raise ValueError("counts contains all-zero sample(s); cannot compute mode size factors.")
    if N == 1:
        return np.ones(1, dtype=np.float64)

    peak = np.max(Y, axis=0)
    log_lib = np.log(peak) + np.log(np.sum(Y / peak[None, :], axis=0))

    pos = Y > 0.0
    n_pos = np.sum(pos, axis=1)
    min_pos = min(N, max(2, int(math.ceil(mpf * N))))
    keep = n_pos >= min_pos
    if int(np.sum(keep)) < 20:
        keep = n_pos >= 2
    if not np.any(keep):
        return np.exp(log_lib - float(np.mean(log_lib)))

    Yk = Y[keep]
    pos_k = pos[keep]
    log_y_pre = np.where(pos_k, np.log(np.where(pos_k, Yk, 1.0)) - log_lib[None, :], np.nan)
    n_pos_k = np.sum(pos_k, axis=1)
    ref_pre = np.sum(np.where(pos_k, log_y_pre, 0.0), axis=1) / n_pos_k

    delta = np.full(N, np.nan, dtype=np.float64)
    for j in range(N):
        pj = pos_k[:, j]
        if np.any(pj):
            delta[j] = half_sample_mode(log_y_pre[pj, j] - ref_pre[pj])

    fin_d = np.isfinite(delta)
    if not np.any(fin_d):
        delta = np.zeros(N, dtype=np.float64)
    elif not np.all(fin_d):
        delta = np.where(fin_d, delta, float(np.median(delta[fin_d])))

    log_sf = log_lib + delta
    log_sf = log_sf - float(np.mean(log_sf))
    return np.exp(log_sf)


def _shortest_fraction_width(sorted_vals: np.ndarray, frac: float) -> float:
    """Shortest closed interval width covering at least ceil(frac * n) sorted finite values."""
    n = int(sorted_vals.size)
    if n <= 1:
        return 0.0
    h = max(2, min(n, int(math.ceil(frac * n))))
    return float(np.min(sorted_vals[h - 1 :] - sorted_vals[: n - h + 1]))


def _contrast_loading(X: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, bool]:
    """Compute column-scale-invariant OLS contrast loading l = (X^+)^T c and verify estimability."""
    N, F = X.shape
    col_norm = np.linalg.norm(X, axis=0)
    nz = col_norm > 0.0
    # Any nonzero contrast entry on an identically zero design column is not estimable
    if np.any((~nz) & (c != 0.0)):
        return np.zeros(N, dtype=np.float64), False
    if not np.any(nz):
        return np.zeros(N, dtype=np.float64), False
    X_sc = X[:, nz] / col_norm[nz][None, :]
    c_sc = c[nz] / col_norm[nz]
    c_norm = float(np.linalg.norm(c_sc))
    if not (math.isfinite(c_norm) and c_norm > 0.0):
        return np.zeros(N, dtype=np.float64), False
    u, s, vt = np.linalg.svd(X_sc, full_matrices=False)
    s_max = float(s.max(initial=0.0))
    if not (math.isfinite(s_max) and s_max > 0.0):
        return np.zeros(N, dtype=np.float64), False
    tol = s_max * np.finfo(np.float64).eps * max(N, X_sc.shape[1])
    keep = s > tol
    if not np.any(keep):
        return np.zeros(N, dtype=np.float64), False
    vt_k = vt[keep]
    c_proj = (vt_k @ c_sc) @ vt_k
    if float(np.linalg.norm(c_sc - c_proj)) > 1e-8 * c_norm:
        return np.zeros(N, dtype=np.float64), False
    l_des = u[:, keep] @ ((vt_k @ c_sc) / s[keep])
    return l_des, bool(np.all(np.isfinite(l_des)))


def auto_hsm_scale(
    data: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    data_type: str = "auto",
    clusters: np.ndarray | None = None,
    baseline_size_factors: np.ndarray | None = None,
    min_obs_frac: float = 0.5,
    unimodal_gamma_floor: float = 0.50,
    min_gamma: float = 0.02,
) -> dict[str, object]:
    """Empirical Modal Scale-Identifiability Posterior ``Lambda ~ N(mu_HSM, gamma_HSM^2)``.

    Bridges compositional Half-Sample Mode (HSM) normalization (``mode_size_factors`` /
    ``mode_center_log2``) with analytical scale-uncertainty propagation (``q_scale``) by
    estimating BOTH:
      1. The replicate/cluster jackknife standard error ``jackknife_se`` of the HSM
         contrast scale shift; and
      2. A scale- and shift-invariant local modal-sharpness / mixture-separation
         identifiability penalty ``gamma_unimodal`` measuring whether the per-feature
         contrast log2-ratio distribution exhibits a sharp, identifiable invariant
         background mode flanked by a shifted subpopulation (e.g. Cox 2014 31% shift,
         Navarro HYE124 -> tight ``gamma_scale ~ 0.03-0.08`` log2) vs a globally shifted
         unimodal distribution with no identifiable unchanged background mode (e.g.
         Sooraj 2022 3.07x global amplification -> automatically widens
         ``gamma_scale >= 0.40`` log2 to prevent false sign inversions).

    Parameters
    ----------
    data : ndarray of shape (G, N)
        Raw non-negative count matrix (``data_type="counts"``) or log2 intensity matrix
        with optional ``NaN`` missing values (``data_type="log2"``).
    X : ndarray of shape (N, F)
        Design matrix matching the columns of ``data``.
    contrast : ndarray of shape (F,)
        Estimable contrast vector.
    data_type : {"auto", "counts", "log2"}, default "auto"
        Whether ``data`` contains raw counts or log2 intensities.
    clusters : ndarray of shape (N,), optional
        Cluster / donor / plex labels used as jackknife resampling units.
    baseline_size_factors : ndarray of shape (N,), optional
        Reference size factors (counts mode only) against which ``mu_scale_shift`` is
        expressed; defaults to ``dispersion_unbiased_size_factors(data)``.
    min_obs_frac : float, default 0.5
        Minimum observed/positive sample fraction for HSM reference features.
    unimodal_gamma_floor : float, default 0.50
        Baseline scale-uncertainty SD (in log2 units per unit contrast L1/2 scale) when
        the contrast distribution is unimodal with zero modal identifiability.
    min_gamma : float, default 0.02
        Minimum floor on returned ``gamma_scale`` (per unit contrast L1/2 scale).

    Returns
    -------
    dict[str, object]
        Dictionary with keys ``mu_scale_shift``, ``gamma_scale``, ``jackknife_se``,
        ``modal_ambiguity``, ``modal_identifiability``, ``gamma_unimodal``,
        ``w25_over_w50``, ``iqr_over_w50``, ``mode_shifts``, ``size_factors`` (counts
        mode or ``None``), ``normalized_log2`` (log2 mode or ``None``), and ``data_type``.
    """
    if not isinstance(data_type, str) or data_type.strip().lower() not in ("auto", "counts", "log2"):
        raise ValueError(f"data_type must be 'auto', 'counts', or 'log2', got {data_type!r}.")
    dt_req = data_type.strip().lower()

    for pname, pval, lo_v, hi_v, strict_lo in (
        ("min_obs_frac", min_obs_frac, 0.0, 1.0, True),
        ("unimodal_gamma_floor", unimodal_gamma_floor, 0.0, math.inf, False),
        ("min_gamma", min_gamma, 0.0, math.inf, False),
    ):
        if isinstance(pval, (bool, np.bool_, str, bytes)):
            raise ValueError(f"{pname} must be a finite float, got {pval!r}.")
        pv = float(pval)
        if not math.isfinite(pv) or (pv <= lo_v if strict_lo else pv < lo_v) or pv > hi_v:
            raise ValueError(f"{pname} out of valid range, got {pval!r}.")

    mof = float(min_obs_frac)
    ug_floor = float(unimodal_gamma_floor)
    min_g = float(min_gamma)

    A = _as_real_numeric_array(data, "data")
    if A.ndim != 2:
        raise ValueError(f"data must be a 2D array of shape (G, N), got shape {A.shape}.")
    G, N = A.shape
    X_arr = _as_real_numeric_array(X, "X")
    c_arr = _as_real_numeric_array(contrast, "contrast").reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] != N or X_arr.shape[1] == 0:
        raise ValueError(f"X must have shape ({N}, F) with F >= 1, got {X_arr.shape}.")
    if c_arr.shape != (X_arr.shape[1],):
        raise ValueError(f"contrast must have shape ({X_arr.shape[1]},), got {c_arr.shape}.")
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(c_arr))):
        raise ValueError("X and contrast must contain only finite values.")

    l_des, estimable = _contrast_loading(X_arr, c_arr)
    if not estimable:
        raise ValueError("contrast is zero or not estimable in the row space of X.")
    c_scale_l1 = max(0.5 * float(np.sum(np.abs(l_des))), 1e-12)

    if clusters is not None:
        from .native_backend import _validate_unit_ids

        cl_arr = _validate_unit_ids(clusters, "clusters")
        if cl_arr.shape != (N,):
            raise ValueError(f"clusters must have shape ({N},), got {cl_arr.shape}.")
    else:
        cl_arr = None

    # Resolve data_type
    if dt_req == "auto":
        if baseline_size_factors is not None:
            dt = "counts"
        elif np.any(~np.isfinite(A)) or np.any(A < 0.0):
            dt = "log2"
        else:
            is_int_like = bool(A.size > 0 and np.all(np.abs(A - np.round(A)) <= 1e-6))
            min_v = float(np.min(A)) if A.size > 0 else 0.0
            max_v = float(np.max(A)) if A.size > 0 else 0.0
            # Positive non-integer floats with narrow range (e.g. offset log2 intensities) stay log2
            dt = "counts" if (is_int_like or (min_v == 0.0 and (max_v - min_v) > 50.0)) else "log2"
    else:
        dt = dt_req

    if dt == "counts":
        sf_hsm = mode_size_factors(A, min_pos_frac=mof)
        if baseline_size_factors is not None:
            sf_base = _as_real_numeric_array(baseline_size_factors, "baseline_size_factors").reshape(-1)
            if sf_base.shape != (N,) or (not np.all(np.isfinite(sf_base))) or np.any(sf_base <= 0.0):
                raise ValueError("baseline_size_factors must be finite, strictly positive, and length N.")
        else:
            sf_base = dispersion_unbiased_size_factors(A)
        mode_shifts = np.log2(sf_hsm)
        mode_shifts = mode_shifts - float(np.mean(mode_shifts))
        base_shifts = np.log2(sf_base)
        base_shifts = base_shifts - float(np.mean(base_shifts))
        mu_scale_shift = -float(l_des @ (mode_shifts - base_shifts))
        size_factors_out: np.ndarray | None = sf_hsm
        norm_log2_out: np.ndarray | None = None

        # Per-feature HSM-normalized log2 contrast values for modal-curvature audit
        pos = A > 0.0
        n_pos = np.sum(pos, axis=1)
        min_pos = min(N, max(2, int(math.ceil(mof * N))))
        keep = n_pos >= min_pos
        if int(np.sum(keep)) < 20:
            keep = n_pos >= 2
        if np.any(keep):
            M_diag = np.log2(A[keep] / sf_hsm[None, :] + 0.5)
            f_vec = M_diag @ l_des
        else:
            f_vec = np.empty(0, dtype=np.float64)
    else:
        M_hsm, shifts_hsm = mode_center_log2(A, min_obs_frac=mof, return_shifts=True)
        mode_shifts = shifts_hsm
        mu_scale_shift = -float(l_des @ mode_shifts)
        size_factors_out = None
        norm_log2_out = M_hsm

        fin = np.isfinite(M_hsm)
        n_obs = np.sum(fin, axis=1)
        min_obs = min(N, max(2, int(math.ceil(mof * N))))
        keep = n_obs >= min_obs
        if int(np.sum(keep)) < 20:
            keep = n_obs >= 2
        if np.any(keep):
            Mk = M_hsm[keep]
            fk = fin[keep]
            comp = np.all(fk, axis=1)
            f_list = np.full(Mk.shape[0], np.nan, dtype=np.float64)
            if np.any(comp):
                f_list[comp] = Mk[comp] @ l_des
            if not np.all(comp):
                # Exact per-feature contrast via finite-entry OLS on incomplete rows
                inc_idx = np.flatnonzero(~comp)
                for row_i in inc_idx:
                    obs_j = fk[row_i]
                    if int(np.sum(obs_j)) < 2:
                        continue
                    l_row, ok_row = _contrast_loading(X_arr[obs_j], c_arr)
                    if ok_row:
                        f_list[row_i] = float(Mk[row_i, obs_j] @ l_row)
            f_vec = f_list[np.isfinite(f_list)]
        else:
            f_vec = np.empty(0, dtype=np.float64)

    # 1. Local modal-sharpness / mixture-separation identifiability audit
    f_fin = f_vec[np.isfinite(f_vec)]
    if f_fin.size >= 20:
        fs = np.sort(f_fin)
        hsm_f = _hsm_sorted(fs)
        w50 = _shortest_fraction_width(fs, 0.50)
        w25 = _shortest_fraction_width(fs, 0.25)
        q25, q75 = np.quantile(fs, [0.25, 0.75])
        iqr = float(q75 - q25)
        if w50 > 1e-12:
            r_sharp = w25 / w50
            r_mix = iqr / w50
            s_peak = float(np.clip((0.450 - r_sharp) / (0.450 - 0.360), 0.0, 1.0))
            s_mix = float(np.clip((r_mix - 1.08) / 0.22, 0.0, 1.0))
            kappa_mode = float(np.clip(max(s_peak, s_mix), 0.0, 1.0))
        elif iqr > 1e-12:
            # Perfectly sharp majority invariant mode (w50 == 0) with shifted minority (iqr > 0)
            r_sharp = 0.0
            r_mix = float("inf")
            kappa_mode = 1.0
        else:
            r_sharp = 0.0
            r_mix = 1.0
            kappa_mode = 0.0
    else:
        hsm_f = half_sample_mode(f_fin) if f_fin.size > 0 else 0.0
        w50 = 0.0
        r_sharp = float("nan")
        r_mix = float("nan")
        kappa_mode = 0.0

    # 2. Replicate / cluster jackknife SE of the smooth modal-kernel contrast location
    # (avoids delete-1 inconsistency of non-smooth order-statistic modes while capturing
    # exact replicate/cluster-level scale jitter around the HSM mode!)
    if cl_arr is not None:
        uniq_u, inv_u = np.unique(cl_arr, return_inverse=True)
        U = int(uniq_u.size)
    else:
        inv_u = np.arange(N, dtype=np.int64)
        U = N

    # Use exact leave-1-unit-out jackknife for U <= 128 (strictly sample-order invariant);
    # for very large U > 128, group units deterministically by unit-level mean intensity & contrast loading.
    if U <= 128:
        folds = [np.flatnonzero(inv_u != u) for u in range(U)]
    else:
        u_key = np.zeros(U, dtype=np.float64)
        for u in range(U):
            um = inv_u == u
            u_key[u] = float(np.sum(l_des[um]))
        u_order = np.argsort(u_key, kind="mergesort")
        n_folds = 20
        u_fold = np.empty(U, dtype=np.int64)
        u_fold[u_order] = np.arange(U, dtype=np.int64) % n_folds
        folds = [np.flatnonzero(u_fold[inv_u] != k) for k in range(n_folds)]

    jack_vals: list[float] = []
    if dt == "counts":
        M_jack = M_diag if np.any(keep) else np.empty((0, N), dtype=np.float64)
        fin_jack = np.ones_like(M_jack, dtype=bool)
    else:
        M_jack = M_hsm[keep] if np.any(keep) else np.empty((0, N), dtype=np.float64)
        fin_jack = fin[keep] if np.any(keep) else np.empty((0, N), dtype=bool)

    bw_mode = max(0.5 * w50, 1e-6 * c_scale_l1)
    if M_jack.shape[0] >= 5 and math.isfinite(hsm_f):
        for keep_idx in folds:
            if keep_idx.size < 2:
                continue
            l_k, ok_k = _contrast_loading(X_arr[keep_idx], c_arr)
            if not ok_k:
                continue
            Mj_sub = M_jack[:, keep_idx]
            fj_sub = fin_jack[:, keep_idx]
            comp_k = np.all(fj_sub, axis=1)
            if np.all(comp_k):
                fk_vals = Mj_sub @ l_k
            else:
                fk_list = np.full(Mj_sub.shape[0], np.nan, dtype=np.float64)
                if np.any(comp_k):
                    fk_list[comp_k] = Mj_sub[comp_k] @ l_k
                for row_i in np.flatnonzero(~comp_k):
                    obs_j = fj_sub[row_i]
                    if int(np.sum(obs_j)) < 2:
                        continue
                    l_row, ok_row = _contrast_loading(X_arr[keep_idx][obs_j], c_arr)
                    if ok_row:
                        fk_list[row_i] = float(Mj_sub[row_i, obs_j] @ l_row)
                fk_vals = fk_list[np.isfinite(fk_list)]
            if fk_vals.size >= 5:
                if w50 > 1e-12:
                    # Smooth Gaussian-kernel mean-shift mode estimate centered at HSM
                    u_k = (fk_vals - hsm_f) / bw_mode
                    wk = np.exp(-0.5 * np.minimum(u_k * u_k, 100.0))
                    w_sum = float(np.sum(wk))
                    theta_k = float(np.sum(wk * fk_vals) / w_sum) if w_sum > 1e-30 else half_sample_mode(fk_vals)
                else:
                    theta_k = half_sample_mode(fk_vals)
                if math.isfinite(theta_k):
                    jack_vals.append(theta_k)

    if len(jack_vals) >= 2:
        jv = np.asarray(jack_vals, dtype=np.float64)
        k_ok = float(jv.size)
        j_var = ((k_ok - 1.0) / k_ok) * float(np.sum((jv - float(np.mean(jv))) ** 2))
        jackknife_se = math.sqrt(max(j_var, 0.0))
    else:
        jackknife_se = max(0.25 * w50, min_g * c_scale_l1)

    modal_ambiguity = 1.0 - kappa_mode
    gamma_unimodal = (ug_floor * c_scale_l1) * modal_ambiguity
    gamma_scale = max(min_g * c_scale_l1, math.hypot(jackknife_se, gamma_unimodal))

    return {
        "mu_scale_shift": float(mu_scale_shift),
        "gamma_scale": float(gamma_scale),
        "jackknife_se": float(jackknife_se),
        "modal_ambiguity": float(modal_ambiguity),
        "modal_identifiability": float(kappa_mode),
        "gamma_unimodal": float(gamma_unimodal),
        "w25_over_w50": float(r_sharp),
        "iqr_over_w50": float(r_mix),
        "mode_shifts": mode_shifts,
        "size_factors": size_factors_out,
        "normalized_log2": norm_log2_out,
        "data_type": dt,
    }
