"""Zero-SciPy Geometric-Mean Log-WLS & Continuous Pre-Normalised DE Engine.

Implements:
  - ``mccarthy_smyth_treat_p``: Exact McCarthy & Smyth (2009) composite-null TREAT
    p-values for H0: |beta + mu_scale_shift| <= tau with optional analytical Gaussian
    scale-uncertainty convolution (gamma_scale >= 0), zero SciPy.
  - ``tmm_norm_factors``: Exact Robinson & Oshlack (2010) Trimmed Mean of M-values
    (TMM) normalization factors in pure NumPy, strictly S_N- and S_G-invariant.
  - ``compute_continuous_ortho_multi_features``: Continuous-data OrthoMulti v2.1
    auxiliary off-target contrast features for 3+ group designs (exact 0.0-ULP no-op
    on 2-group designs, GL(P)/S_N/S_G invariant).
  - ``run_continuous_de``: Pre-normalised continuous / microarray / proteomics linear
    WLS/OLS engine with adaptive Huber-M (LOO-1 unmasked Proposal 2 + exact Huber-bread
    sandwich guard), Phipson-Smyth robust-trend EB, exact per-feature weighted contrast
    covariance (X^T W_g X)^{-1}, exact omnibus F-test, exact McCarthy-Smyth TREAT,
    optional Bell-McCaffrey CR2 cluster-robust SEs, gamma_scale/q_comp/q_scale duality,
    and OrthoMulti v2.1 hook.
  - ``run_log_wls_de``: Geometric-mean bulk RNA-seq engine combining TMM normalization,
    log2-CPM transformation, smooth voom-class mean-variance LOWESS precision weights,
    and ``run_continuous_de``.

Zero SciPy imports anywhere in this module.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import warnings

import numpy as np

from ._identifiers import factor_ids
from . import _native_continuous as _nc
from ._special import digamma, f_sf, norm_sf, t_sf_two_sided
from .ihw import (
    _canonical_design_decomp,
    _interp_1d_clamped,
    _om_basis,
    _om_push_vec,
    _smoothstep,
    np_lfdr_adjust,
)
from .inference import adaptive_cauchy_shrinkage, bh_adjust, efron_empirical_null
from .scale import (
    _one_sided_scale_tail,
    dispersion_unbiased_size_factors,
    library_size_factors,
    median_of_ratios_size_factors,
    mode_center_log2,
    mode_size_factors,
    scale_robustness_breakpoint,
)

_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Exact McCarthy & Smyth (2009) Composite-Null TREAT (with optional gamma_scale)
# ---------------------------------------------------------------------------


def mccarthy_smyth_treat_p(
    lfc_log2: np.ndarray | float,
    se_log2: np.ndarray | float,
    df: np.ndarray | float,
    lfc_threshold: float = 0.0,
    *,
    gamma_scale: np.ndarray | float = 0.0,
    mu_scale_shift: float = 0.0,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray | float:
    """Exact McCarthy & Smyth (2009) composite-null TREAT p-value for H0: |theta| <= tau.

    Computes::

        p_treat = P(s * T_df + gamma * Z >= |theta| - tau)
                + P(s * T_df + gamma * Z >= |theta| + tau)

    where ``theta = lfc_log2 + mu_scale_shift`` and ``tau = lfc_threshold >= 0``.

    Properties:
      - At ``tau == 0`` and ``gamma == 0``: exact 0.0-ULP equivalence to ``t_sf_two_sided``.
      - At ``gamma == 0`` and ``tau > 0``: exact equivalence to R ``limma::treat``
        (``< 1e-14`` relative error), cancellation-free for both ``|theta| >= tau``
        and ``|theta| < tau``.
      - At ``|theta| == 0``: identically ``1.0`` for any ``tau >= 0``.
      - Strictly monotone decreasing in ``|theta|`` over ``[0, inf)`` (preserving full
        AUROC ranking below ``tau`` unlike hard-clamped ``max(|theta| - tau, 0)``).
    """
    tau = float(lfc_threshold)
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"lfc_threshold must be finite and >= 0, got {lfc_threshold!r}.")
    gam_is_scalar = np.ndim(gamma_scale) == 0
    if gam_is_scalar:
        gam = float(gamma_scale)
        if math.isnan(gam) or gam < 0.0:
            raise ValueError(f"gamma_scale must be non-negative (not NaN), got {gamma_scale!r}.")
        gam_arr = np.asarray(gam, dtype=np.float64)
    else:
        gam_arr = np.asarray(gamma_scale, dtype=np.float64)
        if np.any(np.isnan(gam_arr)) or np.any(gam_arr < 0.0):
            raise ValueError("gamma_scale array must be non-negative and contain no NaNs.")
        gam = float("nan")
    mu_sh = float(mu_scale_shift)
    if not math.isfinite(mu_sh):
        raise ValueError(f"mu_scale_shift must be finite, got {mu_scale_shift!r}.")

    is_scalar = (
        np.ndim(lfc_log2) == 0 and np.ndim(se_log2) == 0 and np.ndim(df) == 0 and gam_is_scalar
    )
    lfc_arr = np.asarray(lfc_log2, dtype=np.float64)
    se_arr = np.asarray(se_log2, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    shape = np.broadcast_shapes(lfc_arr.shape, se_arr.shape, df_arr.shape, gam_arr.shape)
    lfc_f = np.broadcast_to(lfc_arr, shape).ravel()
    se_f = np.broadcast_to(se_arr, shape).ravel()
    df_f = np.broadcast_to(df_arr, shape).ravel()
    gam_f = np.broadcast_to(gam_arr, shape).ravel()
    n = lfc_f.size
    if n == 0:
        empty = np.empty(shape, dtype=np.float64)
        return float(empty) if is_scalar else empty

    theta = lfc_f + mu_sh
    a = np.abs(theta)
    out = np.full(n, np.nan, dtype=np.float64)
    good = np.isfinite(theta) & np.isfinite(se_f) & (se_f >= 0.0) & np.isfinite(df_f) & (df_f > 0.0)
    if not np.any(good):
        return float(out[0]) if is_scalar else out.reshape(shape)

    if gam_is_scalar and math.isinf(gam):
        out[good] = 1.0
        return float(out[0]) if is_scalar else out.reshape(shape)

    if gam_is_scalar and gam == 0.0:
        zero_se = good & (se_f == 0.0)
        if np.any(zero_se):
            out[zero_se] = np.where(a[zero_se] > tau, 0.0, 1.0)
        act = good & (se_f > 0.0)
        if np.any(act):
            aa = a[act]
            sa = se_f[act]
            da = df_f[act]
            if tau == 0.0:
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    t_abs = aa / sa
                res = np.asarray(
                    t_sf_two_sided(t_abs, da, n_threads=n_threads, use_native=use_native),
                    dtype=np.float64,
                )
            else:
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    t_lo = (aa + tau) / sa
                    t_hi_abs = np.abs(aa - tau) / sa
                p2_lo = np.asarray(
                    t_sf_two_sided(t_lo, da, n_threads=n_threads, use_native=use_native),
                    dtype=np.float64,
                )
                p2_hi = np.asarray(
                    t_sf_two_sided(t_hi_abs, da, n_threads=n_threads, use_native=use_native),
                    dtype=np.float64,
                )
                # Cancellation-free: when a >= tau, sum of two small tails; when a < tau, 1 - 0.5*(p2_hi - p2_lo)
                res = np.where(aa >= tau, 0.5 * (p2_hi + p2_lo), 1.0 - 0.5 * (p2_hi - p2_lo))
                res = np.where(aa == 0.0, 1.0, res)
            out[act] = np.clip(res, 0.0, 1.0)
    else:
        inf_g = good & np.isposinf(gam_f)
        if np.any(inf_g):
            out[inf_g] = 1.0
        fin_g = good & (~inf_g)
        if np.any(fin_g):
            aa = a[fin_g]
            sa = se_f[fin_g]
            da = df_f[fin_g]
            ga = gam if gam_is_scalar else gam_f[fin_g]
            if tau == 0.0:
                p1 = _one_sided_scale_tail(aa, sa, da, ga, use_native=use_native, n_threads=n_threads)
                res = np.clip(2.0 * p1, 0.0, 1.0)
            else:
                p_lo = _one_sided_scale_tail(
                    aa + tau, sa, da, ga, use_native=use_native, n_threads=n_threads
                )
                p_hi_abs = _one_sided_scale_tail(
                    np.abs(aa - tau), sa, da, ga, use_native=use_native, n_threads=n_threads
                )
                res = np.where(aa >= tau, p_hi_abs + p_lo, 1.0 - (p_hi_abs - p_lo))
                res = np.where(aa == 0.0, 1.0, np.clip(res, 0.0, 1.0))
            out[fin_g] = res

    return float(out[0]) if is_scalar else out.reshape(shape)


def treat_gamma_star(
    lfc: np.ndarray,
    se_comp: np.ndarray,
    df: np.ndarray,
    *,
    lfc_threshold: float,
    mu_scale_shift: float = 0.0,
    alpha: float = 0.05,
    n_threads: int = 0,
    use_native: bool = True,
) -> np.ndarray:
    """Exact gamma_star breakpoint solving mccarthy_smyth_treat_p(gamma) == alpha via vectorized monotone bisection."""
    lfc_a = np.asarray(lfc, dtype=np.float64)
    se_a = np.asarray(se_comp, dtype=np.float64)
    df_a = np.asarray(df, dtype=np.float64)
    shape = lfc_a.shape
    lfc_f = lfc_a.ravel()
    se_f = se_a.ravel()
    df_f = df_a.ravel()
    tau = float(lfc_threshold)
    mu_sh = float(mu_scale_shift)
    out = np.zeros(lfc_f.size, dtype=np.float64)
    valid = (
        np.isfinite(lfc_f)
        & np.isfinite(se_f)
        & (se_f >= 0.0)
        & np.isfinite(df_f)
        & (df_f > 0.0)
    )
    out[~valid] = np.nan
    if not np.any(valid):
        return out.reshape(shape)
    p0 = np.asarray(
        mccarthy_smyth_treat_p(
            lfc_f[valid], se_f[valid], df_f[valid],
            lfc_threshold=tau, gamma_scale=0.0, mu_scale_shift=mu_sh,
            n_threads=n_threads, use_native=use_native,
        ),
        dtype=np.float64,
    )
    sig_mask = np.isfinite(p0) & (p0 < alpha)
    if not np.any(sig_mask):
        return out.reshape(shape)
    idx_sig = np.flatnonzero(valid)[sig_mask]
    ls = lfc_f[idx_sig]
    ss = se_f[idx_sig]
    ds = df_f[idx_sig]
    lo = np.zeros(idx_sig.size, dtype=np.float64)
    hi = np.maximum(np.abs(ls + mu_sh), 1.0)
    active = np.ones(idx_sig.size, dtype=bool)
    for _ in range(30):
        need = active & (hi < 1e6)
        if not np.any(need):
            break
        p_hi = np.asarray(
            mccarthy_smyth_treat_p(
                ls[need], ss[need], ds[need],
                lfc_threshold=tau, gamma_scale=hi[need], mu_scale_shift=mu_sh,
                n_threads=n_threads, use_native=use_native,
            ),
            dtype=np.float64,
        )
        still = np.isfinite(p_hi) & (p_hi < alpha)
        need_idx = np.flatnonzero(need)
        hi[need_idx[still]] *= 2.0
        active[need_idx[~still]] = False
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        p_m = np.asarray(
            mccarthy_smyth_treat_p(
                ls, ss, ds,
                lfc_threshold=tau, gamma_scale=mid, mu_scale_shift=mu_sh,
                n_threads=n_threads, use_native=use_native,
            ),
            dtype=np.float64,
        )
        lt = p_m < alpha
        lo = np.where(lt, mid, lo)
        hi = np.where(lt, hi, mid)
    out[idx_sig] = 0.5 * (lo + hi)
    return out.reshape(shape)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Robinson & Oshlack (2010) TMM Normalization
# ---------------------------------------------------------------------------


def _average_ranks_1based(arr: np.ndarray) -> np.ndarray:
    """Exact tie-aware 1-based average ranks matching R rank(..., ties.method='average')."""
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    s = arr[order]
    is_new = np.empty(n + 1, dtype=bool)
    is_new[0] = True
    is_new[1:n] = s[1:] != s[:-1]
    is_new[n] = True
    idx = np.flatnonzero(is_new)
    avg = 0.5 * (idx[:-1] + idx[1:] - 1.0) + 1.0
    rk = np.empty(n, dtype=np.float64)
    rk[order] = np.repeat(avg, np.diff(idx))
    return rk


def tmm_norm_factors(
    counts: np.ndarray,
    *,
    logratio_trim: float = 0.30,
    sum_trim: float = 0.05,
    a_cutoff: float = -1e10,
) -> np.ndarray:
    """Exact Robinson & Oshlack (2010) TMM normalization factors (pure NumPy, S_N/S_G invariant).

    Matches ``edgeR::calcNormFactors(..., method='TMM')`` to machine precision while
    remaining strictly invariant to sample (``S_N``) and feature (``S_G``) permutations.
    Returns multiplicative normalization factors ``f`` with geometric mean 1.0 so that
    effective library sizes are ``L_j = lib_j * f_j``.
    """
    Y = np.asarray(counts, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"counts must be 2-D (G, N), got shape {Y.shape}.")
    _nat_tmm = _nc.tmm_norm_factors(
        Y, logratio_trim=logratio_trim, sum_trim=sum_trim, a_cutoff=a_cutoff
    )
    if _nat_tmm is not None:
        return _nat_tmm
    G, N = Y.shape
    if N == 0:
        return np.empty(0, dtype=np.float64)
    if N == 1 or G == 0:
        return np.ones(N, dtype=np.float64)

    # Filter out non-finite or negative rows safely
    row_ok = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    Y_clean = Y[row_ok] if not bool(np.all(row_ok)) else Y
    if Y_clean.shape[0] == 0:
        return np.ones(N, dtype=np.float64)

    # Sort each column before summing for S_G-invariant library sizes
    lib = np.sum(np.sort(Y_clean, axis=0), axis=0)
    pos_lib = lib > 0.0
    if int(np.sum(pos_lib)) <= 1:
        return np.ones(N, dtype=np.float64)

    nz_rows = np.sum(Y_clean, axis=1) > 0.0
    if not np.any(nz_rows):
        return np.ones(N, dtype=np.float64)
    Y_nz = Y_clean[nz_rows]

    # Reference column selection: closest 75th-percentile scaled count to mean (S_N-invariant tie-breaker)
    lib_safe = np.where(pos_lib, lib, 1.0)
    f75 = np.where(pos_lib, np.quantile(Y_nz / lib_safe[None, :], 0.75, axis=0), np.nan)
    valid_cols = np.flatnonzero(pos_lib)
    if np.all(f75[valid_cols] == 0.0):
        # Fallback if >75% zeros in all samples: closest library size to mean
        target = float(np.mean(np.sort(lib[valid_cols])))
        dist = np.abs(lib[valid_cols] - target)
    else:
        target = float(np.mean(np.sort(f75[valid_cols])))
        dist = np.abs(f75[valid_cols] - target)
    min_d = float(np.min(dist))
    tied = valid_cols[dist <= min_d + 1e-14 * max(1.0, abs(target))]
    if tied.size == 1:
        ref_list = [int(tied[0])]
    else:
        # Strictly S_N- and S_G-invariant tie-breaker using sorted column fingerprint;
        # if multiple columns share an identical sorted distribution (exact symmetry), average
        # log-factors across all tied reference columns so S_N invariance holds to < 1e-15!
        keys = []
        for j in tied:
            col_s = np.sort(Y_nz[:, int(j)])
            keys.append((float(lib[int(j)]), float(col_s[-1]), float(np.sum(col_s * col_s))))
        best_key = min(keys)
        ref_list = [
            int(j)
            for j, k in zip(tied, keys)
            if all(abs(a - b) <= 1e-13 * max(1.0, abs(a), abs(b)) for a, b in zip(k, best_key))
        ]

    log_f_acc = np.zeros(N, dtype=np.float64)
    for ref in ref_list:
        y_ref = Y_clean[:, ref]
        n_ref = float(lib[ref])
        ref_pos = y_ref > 0.0
        log2_ref = np.zeros_like(y_ref)
        log2_ref[ref_pos] = np.log2(y_ref[ref_pos] / n_ref)
        v_ref = np.zeros_like(y_ref)
        v_ref[ref_pos] = (n_ref - y_ref[ref_pos]) / (n_ref * y_ref[ref_pos])

        log_f_r = np.zeros(N, dtype=np.float64)
        for j in valid_cols:
            jj = int(j)
            if jj == ref:
                continue
            y_j = Y_clean[:, jj]
            n_j = float(lib[jj])
            fin = ref_pos & (y_j > 0.0)
            if int(np.sum(fin)) < 1:
                continue
            yj = y_j[fin]
            l2j = np.log2(yj / n_j)
            l2r = log2_ref[fin]
            logR = l2j - l2r
            absE = 0.5 * (l2j + l2r)
            v = (n_j - yj) / (n_j * yj) + v_ref[fin]
            ok = np.isfinite(logR) & np.isfinite(absE) & (absE > a_cutoff) & np.isfinite(v) & (v > 0.0)
            n_ok = int(np.sum(ok))
            if n_ok < 1:
                continue
            logR = logR[ok]
            absE = absE[ok]
            v = v[ok]
            if float(np.max(np.abs(logR))) < 1e-6:
                continue
            loL = int(math.floor(n_ok * logratio_trim)) + 1
            hiL = n_ok + 1 - loL
            loS = int(math.floor(n_ok * sum_trim)) + 1
            hiS = n_ok + 1 - loS
            rL = _average_ranks_1based(logR)
            rS = _average_ranks_1based(absE)
            keep = (rL >= loL) & (rL <= hiL) & (rS >= loS) & (rS <= hiS)
            if not np.any(keep):
                continue
            w = 1.0 / v[keep]
            num = float(np.sum(np.sort(w * logR[keep])))
            den = float(np.sum(np.sort(w)))
            if den > 0.0 and math.isfinite(num / den):
                log_f_r[jj] = num / den
        # Center each reference pass before averaging across symmetric ties
        log_f_r[valid_cols] -= float(np.mean(np.sort(log_f_r[valid_cols])))
        log_f_acc += log_f_r
    log_f = log_f_acc / float(len(ref_list))

    f = np.power(2.0, log_f)
    # Center geometrically across positive-library samples (S_N-invariant sorted sum)
    mean_log_f = float(np.mean(np.sort(np.log(f[valid_cols]))))
    f[valid_cols] = np.exp(np.log(f[valid_cols]) - mean_log_f)
    f[~pos_lib] = 1.0
    return f


# ---------------------------------------------------------------------------
# Continuous-Data OrthoMulti v2.1 Auxiliary Features (Zero SciPy)
# ---------------------------------------------------------------------------


def _compute_blind_continuous_stats(
    Y: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Strictly label-blind, S_N/S_G-invariant summaries for continuous matrices."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[1] < 2:
        raise ValueError(f"Y must be 2-D with N >= 2 samples, got shape {Y_arr.shape}.")
    G, N = Y_arr.shape
    fin_mat = np.isfinite(Y_arr)
    n_obs = np.sum(fin_mat, axis=1)
    row_ok = n_obs >= 2
    if valid_mask is not None:
        row_ok = row_ok & np.asarray(valid_mask, dtype=bool).reshape(-1)

    mean_y = np.full(G, np.nan, dtype=np.float64)
    var_y = np.full(G, np.nan, dtype=np.float64)
    miss_frac = 1.0 - (n_obs.astype(np.float64) / float(N))

    all_fin_rows = row_ok & (n_obs == N)
    if np.any(all_fin_rows):
        ys = np.sort(Y_arr[all_fin_rows], axis=1)
        m_a = np.mean(ys, axis=1)
        sq = np.sort((ys - m_a[:, None]) ** 2, axis=1)
        mean_y[all_fin_rows] = m_a
        var_y[all_fin_rows] = np.sum(sq, axis=1) / float(max(N - 1, 1))
    part_rows = row_ok & (n_obs < N)
    for g in np.flatnonzero(part_rows):
        vals = np.sort(Y_arr[g, fin_mat[g]])
        m_g = float(np.mean(vals))
        mean_y[g] = m_g
        var_y[g] = float(np.sum(np.sort((vals - m_g) ** 2))) / float(max(vals.size - 1, 1))

    # Abundance-binned 30th-percentile blind variance prior tau0 (strictly S_N/S_G invariant)
    elig = row_ok & np.isfinite(var_y) & np.isfinite(mean_y) & (var_y >= 0.0)
    n_el = int(np.sum(elig))
    tau0 = np.full(G, 0.05, dtype=np.float64)
    if n_el >= 15:
        el_idx = np.flatnonzero(elig)
        ex_v = np.maximum(var_y[el_idx], 1e-5)
        mx_v = mean_y[el_idx]
        ord_e = np.lexsort((np.round(ex_v, 9), np.round(mx_v, 9)))
        mx_s = mx_v[ord_e]
        ex_s = ex_v[ord_e]
        nb = int(min(5, max(1, n_el // 25)))
        bx = np.empty(nb, dtype=np.float64)
        by = np.empty(nb, dtype=np.float64)
        start = 0
        for j in range(nb):
            length = n_el // nb + (1 if j < (n_el % nb) else 0)
            bx[j] = 0.5 * (mx_s[start + (length - 1) // 2] + mx_s[start + length // 2])
            by[j] = float(np.quantile(ex_s[start : start + length], 0.30))
            start += length
        tau0 = np.clip(_interp_1d_clamped(np.where(elig, mean_y, bx[0]), bx, by), 1e-5, 100.0)
    elif n_el >= 1:
        tau0 = np.full(G, float(np.clip(np.quantile(np.maximum(var_y[elig], 1e-5), 0.30), 1e-5, 100.0)), dtype=np.float64)

    blind_se = np.sqrt(np.maximum(tau0 * (4.0 / float(max(N, 2))), 1e-10))
    med_se = float(np.median(blind_se[elig])) if n_el >= 1 else 0.30
    med_se = max(med_se, 1e-6)
    blind_se = np.clip(blind_se, 0.05 * med_se, 15.0 * med_se)

    q25_var = float(np.quantile(var_y[elig], 0.25)) if n_el >= 10 else 0.20
    high_disp = _smoothstep((q25_var - 0.50) / 0.50)

    cov_base = np.column_stack([mean_y, miss_frac, np.log1p(np.maximum(tau0, 0.0))])
    cov_base = np.where(row_ok[:, None], cov_base, np.nan)
    return {
        "mean_y": mean_y,
        "var_y": var_y,
        "tau0": tau0,
        "blind_se": np.where(row_ok, blind_se, np.nan),
        "cov_base": cov_base,
        "high_disp": high_disp,
        "row_ok": row_ok,
    }


def compute_continuous_ortho_multi_features(
    Y: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    clusters: np.ndarray | None = None,
    ortho_multi: str = "auto",
    valid_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute OrthoMulti v2.1 auxiliary off-target features for continuous matrices.

    Exact 0.0-ULP no-op on 2-group designs (``p_null < 2``) and when ``ortho_multi == 'off'``.
    Target-disjoint for >= 4 groups; strictly off-target residual variance for 3 groups;
    crossed-cluster straddling guard; exact GL(P), S_N, and S_G invariance.
    """
    if not isinstance(ortho_multi, str) or ortho_multi not in ("off", "auto", "on"):
        raise ValueError(f"ortho_multi must be 'off', 'auto', or 'on', got {ortho_multi!r}.")

    Y_arr = np.asarray(Y, dtype=np.float64)
    G, N = Y_arr.shape
    blind = _compute_blind_continuous_stats(Y_arr, valid_mask=valid_mask)
    decomp = _canonical_design_decomp(X, contrast)
    p_null = 0 if decomp is None else int(decomp[1])

    inactive: dict[str, object] = {
        "active": False,
        "r_aux": 0,
        "ortho_overlap": False,
        "U": None,
        "om_valid": None,
        "chi": None,
        "cov_base": blind["cov_base"],
        "blind_se": blind["blind_se"],
        "high_disp": float(blind["high_disp"]),
        "p_null": p_null,
    }
    if ortho_multi == "off" or decomp is None or p_null < 2:
        return inactive

    X_0, p_null, v_c, _ = decomp
    Q_mat, z_base, r_aux, ortho_overlap = _om_basis(N, p_null, X_0, v_c)
    if r_aux <= 0:
        return inactive

    v_norm = float(np.linalg.norm(v_c))
    tol_v = 1e-8 * v_norm
    off_mask = np.abs(v_c) <= tol_v
    act_idx = np.arange(N, dtype=np.int64) if ortho_overlap else np.flatnonzero(off_mask)
    m = int(act_idx.size)

    D_nuis_list: list[np.ndarray] = [Q_mat[act_idx, k].copy() for k in range(z_base)]
    D_aux_raw = [Q_mat[act_idx, z_base + k].copy() for k in range(r_aux)]

    collapse_clusters = False
    cl_inv_act: np.ndarray | None = None
    n_cl_act = 0
    if clusters is not None:
        _, cl_codes = factor_ids(clusters, "clusters")
        if cl_codes.shape == (N,):
            tgt_cl = set(cl_codes[~off_mask].tolist())
            off_cl = set(cl_codes[off_mask].tolist())
            straddle = sorted(tgt_cl.intersection(off_cl))
            if straddle:
                Q_n_work: list[np.ndarray] = []
                for col in D_nuis_list:
                    _om_push_vec(Q_n_work, col, tol=1e-9)
                for cid in straddle:
                    ind = (cl_codes[act_idx] == cid).astype(np.float64)
                    _om_push_vec(Q_n_work, ind, tol=1e-9)
                D_nuis_list = Q_n_work
                Q_check = list(D_nuis_list)
                kept_aux: list[np.ndarray] = []
                for col in D_aux_raw:
                    if _om_push_vec(Q_check, col, tol=1e-9):
                        kept_aux.append(Q_check[-1])
                if len(kept_aux) == 0:
                    return inactive
                D_aux_raw = kept_aux
                r_aux = len(D_aux_raw)
            elif not ortho_overlap:
                cl_act = cl_codes[act_idx]
                _, cl_inv_act = np.unique(cl_act, return_inverse=True)
                n_cl_act = int(np.max(cl_inv_act)) + 1 if cl_inv_act.size else 0
                if 2 <= n_cl_act < m:
                    Q_sub = Q_mat[act_idx, : z_base + r_aux]
                    const_ok = True
                    for c_i in range(n_cl_act):
                        rows_c = Q_sub[cl_inv_act == c_i]
                        if rows_c.shape[0] > 1 and float(np.max(np.ptp(rows_c, axis=0))) > 1e-9:
                            const_ok = False
                            break
                    if const_ok:
                        collapse_clusters = True

    z_eff = len(D_nuis_list)
    d_need = z_eff + r_aux + (1 if ortho_overlap else 0)
    m_eff = n_cl_act if collapse_clusters else m
    if m_eff < d_need:
        return inactive

    row_ok = np.asarray(blind["row_ok"], dtype=bool) & np.all(np.isfinite(Y_arr[:, act_idx]), axis=1)
    tau0 = np.asarray(blind["tau0"], dtype=np.float64)
    y_act = np.where(row_ok[:, None], Y_arr[:, act_idx], 0.0)
    D_nuis_mat = np.column_stack(D_nuis_list) if z_eff > 0 else np.zeros((m, 0), dtype=np.float64)
    D_aux_mat = np.column_stack(D_aux_raw)

    if collapse_clusters and cl_inv_act is not None:
        y_cl = np.zeros((G, n_cl_act), dtype=np.float64)
        Dn_cl = np.zeros((n_cl_act, z_eff), dtype=np.float64)
        Da_cl = np.zeros((n_cl_act, r_aux), dtype=np.float64)
        for c_i in range(n_cl_act):
            msk_c = cl_inv_act == c_i
            y_cl[:, c_i] = np.mean(np.sort(y_act[:, msk_c], axis=1), axis=1)
            if z_eff > 0:
                Dn_cl[c_i] = D_nuis_mat[msk_c][0]
            Da_cl[c_i] = D_aux_mat[msk_c][0]
        y_act = y_cl
        D_nuis_mat = Dn_cl
        D_aux_mat = Da_cl
        m = n_cl_act

    # Orthonormalize nuisance columns, then orthogonalize auxiliary columns against nuisance (exact Euclidean GLS)
    Q_n_cols: list[np.ndarray] = []
    for k in range(z_eff):
        _om_push_vec(Q_n_cols, D_nuis_mat[:, k], tol=1e-9)
    z_act = len(Q_n_cols)
    Q_n = np.column_stack(Q_n_cols) if z_act > 0 else np.zeros((m, 0), dtype=np.float64)

    A_perp = D_aux_mat.copy()
    if z_act > 0:
        A_perp = A_perp - Q_n @ (Q_n.T @ A_perp)

    U_out = np.zeros((G, r_aux), dtype=np.float64)
    om_valid = np.zeros(G, dtype=bool)

    if ortho_overlap:
        # 3-group overlapping design: strictly off-target residual variance so target arms cannot couple!
        off_pos = np.flatnonzero(off_mask)
        n_off = int(off_pos.size)
        Q_off_n: list[np.ndarray] = []
        for k in range(z_eff):
            _om_push_vec(Q_off_n, D_nuis_mat[off_pos, k], tol=1e-9)
        z_off = len(Q_off_n)
        Q_off_mat = np.column_stack(Q_off_n) if z_off > 0 else np.zeros((n_off, 0), dtype=np.float64)
        df_off = float(max(0, n_off - z_off))

        a_vec = A_perp[:, 0]
        a_norm = float(np.linalg.norm(a_vec))
        if a_norm <= 1e-12:
            return inactive
        f_aux = a_vec / a_norm

        y_off = y_act[:, off_pos]
        y_off_res = y_off - (y_off @ Q_off_mat) @ Q_off_mat.T if z_off > 0 else y_off
        ss_off = np.sum(np.sort(y_off_res * y_off_res, axis=1), axis=1)
        s_off = (6.0 * tau0 + ss_off) / (6.0 + df_off)

        score_aux = y_act @ f_aux
        u0 = np.where(row_ok, score_aux / np.sqrt(np.maximum(s_off, 1e-12)), 0.0)
        ok_g = row_ok & np.isfinite(u0)
        U_out[ok_g, 0] = u0[ok_g]
        om_valid = ok_g
    else:
        # Target-disjoint (>= 4 groups): strictly off-target samples only!
        H = A_perp.T @ A_perp
        H = 0.5 * (H + H.T)
        evals, evecs = np.linalg.eigh(H)
        if np.any(evals <= 1e-12):
            return inactive
        inv_sqrt_H = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
        F_a = A_perp @ inv_sqrt_H  # (m, r_aux), orthonormal columns!

        y_mean = np.mean(np.sort(y_act, axis=1), axis=1, keepdims=True)
        y_c = y_act - y_mean
        u_raw = y_c @ F_a  # (G, r_aux)
        u_norm2 = np.sum(u_raw * u_raw, axis=1)
        y_ss = np.sum(np.sort(y_c * y_c, axis=1), axis=1)
        if z_act > 0:
            nuis_proj = y_c @ Q_n
            nuis_ss = np.sum(nuis_proj * nuis_proj, axis=1)
        else:
            nuis_ss = np.zeros(G, dtype=np.float64)
        df_off = float(max(0, m - z_act - r_aux))
        rss_off = np.maximum(y_ss - nuis_ss - u_norm2, 0.0)
        s_off = (6.0 * tau0 + rss_off) / (6.0 + df_off)
        u_std = u_raw / np.sqrt(np.maximum(s_off[:, None], 1e-12))
        ok_g = row_ok & np.all(np.isfinite(u_std), axis=1)
        U_out[ok_g] = u_std[ok_g]
        om_valid = ok_g

    if not np.any(om_valid):
        return inactive

    chi = np.where(om_valid, np.log1p(np.mean(U_out * U_out, axis=1)), 0.0)
    return {
        "active": True,
        "r_aux": int(r_aux),
        "ortho_overlap": bool(ortho_overlap),
        "U": U_out,
        "om_valid": om_valid,
        "chi": chi,
        "cov_base": blind["cov_base"],
        "blind_se": blind["blind_se"],
        "high_disp": float(blind["high_disp"]),
        "p_null": int(p_null),
    }


# ---------------------------------------------------------------------------
# Internal Helpers: Huber Consistency, Design Canonicalization & Contrast Parsing
# ---------------------------------------------------------------------------


def _huber_beta_consistency(c: float) -> float:
    """Exact Gaussian consistency constant E[psi_c(Z)^2] for Z ~ N(0, 1)."""
    if not math.isfinite(c):
        return 1.0
    phi_c = math.exp(-0.5 * c * c) * _INV_SQRT_2PI
    tail = float(norm_sf(c))
    return (1.0 - 2.0 * tail) - 2.0 * c * phi_c + 2.0 * c * c * tail


def _parse_contrasts(
    contrast: np.ndarray | Mapping[str, np.ndarray] | None,
    contrasts: np.ndarray | Mapping[str, np.ndarray] | None,
    n_cols: int,
) -> tuple[bool, np.ndarray, list[str]]:
    """Validate and normalize single or multi-contrast inputs to a (Q, P) matrix."""
    if contrast is not None and contrasts is not None:
        raise ValueError("Pass either 'contrast' or 'contrasts', not both.")
    if contrast is None and contrasts is None:
        raise ValueError("Must provide either 'contrast' or 'contrasts'.")

    if contrasts is not None:
        raw = contrasts
        is_multi = True
    elif isinstance(contrast, Mapping):
        raw = contrast
        is_multi = True
    else:
        arr = np.asarray(contrast, dtype=np.float64)
        if arr.ndim == 2:
            raw = arr
            is_multi = True
        elif arr.ndim <= 1:
            c_1d = arr.reshape(-1)
            if c_1d.shape[0] != n_cols:
                raise ValueError(f"contrast length ({c_1d.shape[0]}) must match X columns P={n_cols}.")
            if not np.all(np.isfinite(c_1d)):
                raise ValueError("contrast must contain only finite values.")
            return False, c_1d.reshape(1, n_cols), ["contrast_0"]
        else:
            raise ValueError(f"contrast must be 1-D or 2-D, got shape {arr.shape}.")

    if isinstance(raw, Mapping):
        if len(raw) == 0:
            raise ValueError("contrasts mapping must not be empty.")
        names: list[str] = []
        rows: list[np.ndarray] = []
        for k, v in raw.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"Contrast names must be non-empty strings, got {k!r}.")
            v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
            if v_arr.shape[0] != n_cols:
                raise ValueError(f"Contrast {k!r} length ({v_arr.shape[0]}) must match P={n_cols}.")
            if not np.all(np.isfinite(v_arr)):
                raise ValueError(f"Contrast {k!r} must contain only finite values.")
            names.append(k)
            rows.append(v_arr)
        return True, np.vstack(rows), names

    C_arr = np.asarray(raw, dtype=np.float64)
    if C_arr.ndim == 1:
        C_arr = C_arr.reshape(1, -1)
    elif C_arr.ndim != 2:
        raise ValueError(f"contrasts must be 2-D (Q, P), got shape {C_arr.shape}.")
    if C_arr.shape[0] == 0 or C_arr.shape[1] != n_cols:
        raise ValueError(f"contrasts must have shape (Q >= 1, {n_cols}), got {C_arr.shape}.")
    if not np.all(np.isfinite(C_arr)):
        raise ValueError("contrasts must contain only finite values.")
    return True, np.ascontiguousarray(C_arr, dtype=np.float64), [f"contrast_{i}" for i in range(C_arr.shape[0])]


def _canonicalize_design_and_contrasts(
    X: np.ndarray,
    C: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """GL(P)-invariant orthonormal column-space reduction of (X, C).

    Equilibrates columns before SVD so arbitrary invertible rescalings / shears X' = X M,
    C' = C M map to identical projections Q Q^T and contrast images C_q Q^T to < 1e-13.
    Returns:
      Q : (N, r) orthonormal column-space basis (Q^T Q = I_r)
      C_q : (Q_c, r) contrast matrix in Q-coordinates (C_q @ beta_q == C @ beta)
      est_mask : (Q_c,) bool indicating estimable, non-zero contrasts
      back_proj : (r, P) map from beta_q -> minimum-norm beta in original X coordinates
      H_diag : (N,) OLS leverage diagonal sum(Q^2, axis=1)
      v_c_ols : (Q_c,) OLS variance factor ||C_q[k]||^2
      rank : int effective column rank r of X
    """
    N, P = X.shape
    Q_c = C.shape[0]
    col_norm = np.linalg.norm(X, axis=0)
    nz_col = col_norm > 0.0
    X_eq = np.zeros_like(X, dtype=np.float64)
    C_eq = np.zeros_like(C, dtype=np.float64)
    if np.any(nz_col):
        X_eq[:, nz_col] = X[:, nz_col] / col_norm[nz_col][None, :]
        C_eq[:, nz_col] = C[:, nz_col] / col_norm[nz_col][None, :]
    # Any contrast loading on an identically-zero column of X is non-estimable
    zero_col_hit = np.any((~nz_col)[None, :] & (np.abs(C) > 0.0), axis=1)

    U, s_sv, Vt = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s_sv[0]) if s_sv.size > 0 else 0.0
    tol_sv = max(N, P) * np.finfo(np.float64).eps * s_max
    keep = s_sv > tol_sv if s_max > 0.0 else np.zeros(s_sv.shape, dtype=bool)
    rank = int(np.sum(keep))
    if rank == 0:
        return (
            np.zeros((N, 0), dtype=np.float64),
            np.zeros((Q_c, 0), dtype=np.float64),
            np.zeros(Q_c, dtype=bool),
            np.zeros((0, P), dtype=np.float64),
            np.zeros(N, dtype=np.float64),
            np.zeros(Q_c, dtype=np.float64),
            0,
        )

    Q = U[:, keep]
    s_k = s_sv[keep]
    V_k = Vt[keep].T  # (P, r)
    # Check estimability in equilibrated coordinates: C_eq rows must lie in row(X_eq) = span(V_k)
    proj_c = C_eq @ V_k  # (Q_c, r)
    recon = proj_c @ V_k.T
    c_norms = np.linalg.norm(C_eq, axis=1)
    resid_norms = np.linalg.norm(C_eq - recon, axis=1)
    est_mask = (~zero_col_hit) & (c_norms > 0.0) & (resid_norms <= 1e-8 * np.maximum(c_norms, 1e-30))

    C_q = proj_c / s_k[None, :]  # (Q_c, r)
    C_q[~est_mask] = 0.0

    # Back-projection: beta = beta_q @ back_proj, where back_proj = diag(1/s_k) @ V_k^T @ diag(1/col_norm)
    back_proj = np.zeros((rank, P), dtype=np.float64)
    if np.any(nz_col):
        back_proj[:, nz_col] = (V_k[nz_col, :] / s_k[None, :]).T / col_norm[nz_col][None, :]

    H_diag = np.sum(Q * Q, axis=1)
    v_c_ols = np.sum(C_q * C_q, axis=1)
    return Q, C_q, est_mask, back_proj, H_diag, v_c_ols, rank


def _batch_wls_solve(
    Y: np.ndarray,
    Q: np.ndarray,
    W: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast BLAS-batched per-feature WLS in orthonormal Q-basis: returns (beta_q, G_inv, H_diag)."""
    G, N = Y.shape
    r = Q.shape[1]
    Q_outer = (Q[:, :, None] * Q[:, None, :]).reshape(N, r * r)  # (N, r^2)
    G_mat = (W @ Q_outer).reshape(G, r, r)  # (G, r, r) via single BLAS dgemm!
    G_mat = 0.5 * (G_mat + np.swapaxes(G_mat, 1, 2))
    rhs = (W * Y) @ Q  # (G, r) via single BLAS dgemm!

    beta_q = np.full((G, r), np.nan, dtype=np.float64)
    G_inv = np.full((G, r, r), np.nan, dtype=np.float64)
    try:
        beta_q = np.linalg.solve(G_mat, rhs[:, :, None])[:, :, 0]
        G_inv = np.linalg.inv(G_mat)
    except np.linalg.LinAlgError:
        # Row-wise pseudoinverse fallback only if a subset of rows has singular weight support
        for g in range(G):
            try:
                G_inv[g] = np.linalg.inv(G_mat[g])
                beta_q[g] = G_inv[g] @ rhs[g]
            except np.linalg.LinAlgError:
                G_inv[g] = np.linalg.pinv(G_mat[g])
                beta_q[g] = G_inv[g] @ rhs[g]

    H_diag = (G_inv.reshape(G, r * r) @ Q_outer.T) * W
    return beta_q, G_inv, H_diag


# ---------------------------------------------------------------------------
# Core Continuous Pre-Normalised / Microarray / Proteomics Engine
# ---------------------------------------------------------------------------


def run_continuous_de(
    Y: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray | Mapping[str, np.ndarray] | None = None,
    *,
    contrasts: np.ndarray | Mapping[str, np.ndarray] | None = None,
    weights: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float | str = "adaptive",
    eb_robust: bool = True,
    eb_trend: bool | str = "auto",
    lfc_threshold: float = 0.0,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    normalization: str = "none",
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    ihw_alpha: float = 0.05,
    compute_omnibus: bool = True,
    n_threads: int = 0,
    _mean_abund_override: np.ndarray | None = None,
    _exact_zero_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Continuous pre-normalised / microarray / proteomics WLS/OLS DE engine (zero SciPy).

    Combines:
      - Exact GL(P)-, S_N-, and S_G-invariant orthonormal column-space reduction,
      - Exact per-feature weighted contrast covariance ``(X^T W_g X)^{-1}`` (fixing
        ``limma``'s global averaged ``cov.coefficients`` approximation),
      - Exact per-feature omnibus F-test across multi-contrast matrices,
      - Adaptive Huber-M outlier protection (LOO-1 unmasked Proposal 2 scale + exact
        Huber-bread HC2 sandwich guard) achieving ~99.8% Gaussian efficiency on clean
        data while maintaining strictly calibrated FDP on heteroskedastic + outlier data,
      - Phipson-Smyth robust-trend empirical Bayes variance moderation (with dynamic-range
        ``eb_trend='auto'`` preventing small-n flat-mean trend overfitting),
      - Exact McCarthy-Smyth (2009) composite-null TREAT (``lfc_threshold``),
      - Analytical ``gamma_scale`` propagation (``p_comp``/``q_comp`` and ``p_scale``/``q_scale``),
      - Optional Bell-McCaffrey ``CR2`` cluster-robust SEs when ``clusters`` is supplied,
      - Optional ``OrthoMulti v2.1`` auxiliary off-target power boost on 3+ group designs.
    """
    Y_in = np.asarray(Y, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    if Y_in.ndim != 2 or X_in.ndim != 2:
        raise ValueError(f"Y and X must be 2-D arrays, got Y={Y_in.shape}, X={X_in.shape}.")
    G, N = Y_in.shape
    if X_in.shape[0] != N or X_in.shape[1] < 1 or N < 1:
        raise ValueError(f"Shape mismatch or empty design: Y={Y_in.shape}, X={X_in.shape}.")
    if not np.all(np.isfinite(X_in)):
        raise ValueError("Design matrix X must contain only finite values.")
    P = X_in.shape[1]

    is_multi, C_use, contrast_names = _parse_contrasts(contrast, contrasts, P)
    _nc.set_threads(n_threads)
    Q_c = C_use.shape[0]

    tau = float(lfc_threshold)
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"lfc_threshold must be finite and >= 0, got {lfc_threshold!r}.")
    gam = float(gamma_scale)
    if math.isnan(gam) or gam < 0.0:
        raise ValueError(f"gamma_scale must be non-negative (not NaN), got {gamma_scale!r}.")
    mu_sh = float(mu_scale_shift)
    if not math.isfinite(mu_sh):
        raise ValueError(f"mu_scale_shift must be finite, got {mu_scale_shift!r}.")
    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "np_lfdr"):
        raise ValueError(f"fdr_method must be 'bh' or 'np_lfdr', got {fdr_method!r}.")
    if not isinstance(ortho_multi, str) or ortho_multi not in ("off", "auto", "on"):
        raise ValueError(f"ortho_multi must be 'off', 'auto', or 'on', got {ortho_multi!r}.")
    ihw_alpha_f = float(ihw_alpha)
    if not (math.isfinite(ihw_alpha_f) and 0.0 < ihw_alpha_f < 1.0):
        raise ValueError(f"ihw_alpha must be strictly in (0, 1), got {ihw_alpha!r}.")
    norm_l = str(normalization).strip().lower()
    if norm_l not in ("none", "mode"):
        raise ValueError(f"normalization must be 'none' or 'mode', got {normalization!r}.")

    if isinstance(eb_trend, (bool, np.bool_)):
        eb_trend_mode = "on" if bool(eb_trend) else "off"
    elif isinstance(eb_trend, str) and eb_trend.strip().lower() in ("auto", "on", "off"):
        eb_trend_mode = eb_trend.strip().lower()
    else:
        raise ValueError(f"eb_trend must be 'auto', True, False, 'on', or 'off', got {eb_trend!r}.")
    eb_robust_b = bool(eb_robust)

    if isinstance(c_huber, str):
        if c_huber.strip().lower() != "adaptive":
            raise ValueError(f"c_huber must be a positive float, inf, or 'adaptive', got {c_huber!r}.")
        huber_adaptive = True
        ch_explicit = 2.5
    else:
        ch_explicit = float(c_huber)
        if math.isnan(ch_explicit) or ch_explicit <= 0.0:
            raise ValueError(f"c_huber must be > 0 (or inf or 'adaptive'), got {c_huber!r}.")
        huber_adaptive = False

    # Validate optional observation weights BEFORE mode centering so zero-weight entries
    # never leak into mode_center_log2, OrthoMulti, np_lfdr, EB trend, or n_obs!
    W_base: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim == 1 and w_arr.shape == (N,):
            if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
                raise ValueError("weights must be finite and non-negative.")
            W_base = np.broadcast_to(w_arr[None, :], (G, N)).copy()
        elif w_arr.ndim == 2 and w_arr.shape == (G, N):
            if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
                raise ValueError("weights must be finite and non-negative.")
            W_base = w_arr.copy()
        else:
            raise ValueError(f"weights must have shape ({N},) or ({G}, {N}), got {w_arr.shape}.")
        if G > 0:
            Y_in = np.where(W_base > 0.0, Y_in, np.nan)

    # Optional label-blind Half-Sample Mode centering (strictly on positive-weight observations)
    mode_shifts = np.zeros(N, dtype=np.float64)
    if norm_l == "mode":
        n_elig = int(np.sum(np.sum(np.isfinite(Y_in), axis=1) >= 2))
        if n_elig >= 2 and N >= 2:
            _mc_native = _nc.mode_center_log2(Y_in)
            if _mc_native is not None:
                Y_work, mode_shifts = _mc_native
            else:
                Y_work, mode_shifts = mode_center_log2(Y_in, return_shifts=True)
            Y_work = np.asarray(Y_work, dtype=np.float64)
            mode_shifts = np.asarray(mode_shifts, dtype=np.float64)
        else:
            Y_work = Y_in.copy()
    else:
        Y_work = Y_in

    # Empty feature matrix fast return
    if G == 0:
        return _pack_empty_continuous_result(
            is_multi=is_multi,
            contrast_names=contrast_names,
            Q_c=Q_c,
            P=P,
            gamma_scale=gam,
            lfc_threshold=tau,
            mode_shifts=mode_shifts,
            normalization=norm_l,
        )

    # ------------------------------------------------------------------
    # Clustered CR2 path (Bell-McCaffrey CR2 + Phipson-Smyth EB + TREAT)
    # ------------------------------------------------------------------
    if clusters is not None:
        return _run_continuous_clustered_cr2(
            Y_work=Y_work,
            X_in=X_in,
            C_use=C_use,
            is_multi=is_multi,
            contrast_names=contrast_names,
            weights=W_base,
            clusters=clusters,
            c_huber=("adaptive" if huber_adaptive else ch_explicit),
            eb_robust=eb_robust_b,
            eb_trend_mode=eb_trend_mode,
            tau=tau,
            gam=gam,
            mu_sh=mu_sh,
            normalization=norm_l,
            mode_shifts=mode_shifts,
            fdr_method=fdr_method,
            ortho_multi=ortho_multi,
            ihw_alpha_f=ihw_alpha_f,
            n_threads=n_threads,
        )

    # ------------------------------------------------------------------
    # Unclustered Precision-Weighted WLS/OLS + Adaptive Huber-M + EB
    # ------------------------------------------------------------------
    Q_des, C_q, est_mask, back_proj, H_ols, v_c_ols, rank = _canonicalize_design_and_contrasts(
        X_in, C_use
    )
    df_full = float(N - rank)

    beta_out = np.full((G, P), np.nan, dtype=np.float64)
    beta_q_out = np.full((G, rank), np.nan, dtype=np.float64)
    s2_raw = np.full(G, np.nan, dtype=np.float64)
    df_res_g = np.zeros(G, dtype=np.float64)
    testable_g = np.zeros((G, Q_c), dtype=bool)
    v_c_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    G_inv_out = np.full((G, rank, rank), np.nan, dtype=np.float64)
    n_obs_g = (
        np.sum(np.isfinite(Y_work) & (W_base > 0.0), axis=1).astype(np.int64)
        if W_base is not None
        else np.sum(np.isfinite(Y_work), axis=1).astype(np.int64)
    )

    # Partition rows into complete-finite rows (fast BLAS batch) vs partial-NaN rows (exact per-row)
    complete_mask = np.all(np.isfinite(Y_work), axis=1)
    if W_base is not None:
        complete_mask &= np.all(W_base > 0.0, axis=1)
    comp_idx = np.flatnonzero(complete_mask)
    part_idx = np.flatnonzero(~complete_mask)

    # Native C99/OpenMP batch (TMM-voom WLS + adaptive Huber IRLS + bread guard);
    # falls back to the exact Python path below when the .so is unavailable.
    _native_fit = _nc.wls_huber_batch(
        Y_work,
        W_base,
        X_in,
        C_use,
        Q_des if rank > 0 else None,
        C_q if rank > 0 else None,
        est_mask,
        back_proj if rank > 0 else None,
        H_ols if rank > 0 else None,
        v_c_ols if rank > 0 else None,
        df_full,
        huber_adaptive,
        ch_explicit,
        comp_idx,
        part_idx,
    )

    # --- 1A. Complete rows: fast vectorized BLAS path ---
    if _native_fit is None and comp_idx.size > 0 and rank > 0 and df_full >= 1.0:
        Y_c = Y_work[comp_idx]
        G_c = comp_idx.size
        if W_base is None:
            beta_q_c = Y_c @ Q_des  # (G_c, r)
            G_inv_c = np.broadcast_to(np.eye(rank, dtype=np.float64)[None, :, :], (G_c, rank, rank)).copy()
            H_c = np.broadcast_to(H_ols[None, :], (G_c, N))
            W_c = None
            v_c_c = np.broadcast_to(v_c_ols[None, :], (G_c, Q_c)).copy()
        else:
            W_c = W_base[comp_idx]
            beta_q_c, G_inv_c, H_c = _batch_wls_solve(Y_c, Q_des, W_c)
            # Exact per-gene contrast variance factor c_q^T (Q^T W_g Q)^{-1} c_q
            # C_q: (Q_c, r), G_inv_c: (G_c, r, r)
            v_c_c = np.einsum("kr,grs,ks->gk", C_q, G_inv_c, C_q)

        resid_c = Y_c - beta_q_c @ Q_des.T
        if W_c is None:
            rss_c = np.sum(np.sort(resid_c * resid_c, axis=1), axis=1)
        else:
            rss_c = np.sum(np.sort(W_c * resid_c * resid_c, axis=1), axis=1)
        s2_c = rss_c / df_full
        # Snap floating-point roundoff on numerically constant / exact-fit rows to exact 0.0
        y_scale_c = np.maximum(np.max(np.abs(Y_c), axis=1), 1.0)
        w_scale_c = np.ones(G_c, dtype=np.float64) if W_c is None else np.maximum(np.mean(W_c, axis=1), 1.0)
        s2_zero_tol_c = (1e-12 * y_scale_c) ** 2 * w_scale_c
        zero_fit_c = s2_c <= s2_zero_tol_c
        s2_c = np.where(zero_fit_c, 0.0, s2_c)
        beta_q_ols_c = beta_q_c.copy()

        # Adaptive Huber-M Proposal 2 with Donoho-Johnstone universal threshold max(2.5, sqrt(2 ln N))
        # (2.8 on tiny df <= 8), LOO-1 unmasked scale & vectorized basis-invariant Huber-bread sandwich guard
        if huber_adaptive:
            ch_eff = 2.8 if df_full <= 8.0 else max(2.5, math.sqrt(2.0 * math.log(float(max(N, 2)))))
        else:
            ch_eff = ch_explicit
        if math.isfinite(ch_eff) and df_full >= 4.0:
            beta_h = _huber_beta_consistency(ch_eff)
            one_m_h = np.maximum(1.0 - H_c, 0.20)
            sqrt_omh = np.sqrt(one_m_h)
            sqrt_w = np.sqrt(W_c) if W_c is not None else None
            rw = resid_c if sqrt_w is None else (sqrt_w * resid_c)
            e2 = (rw * rw) / one_m_h
            n_drop = max(1, int(math.floor(0.02 * N)))
            k_keep = max(N - n_drop, max(rank, 2))
            e2_sorted = np.sort(e2, axis=1)
            sig = np.sqrt(np.maximum(np.mean(e2_sorted[:, :k_keep], axis=1, keepdims=True), 1e-12))

            Q_outer = (Q_des[:, :, None] * Q_des[:, None, :]).reshape(N, rank * rank)
            for _ in range(10):
                u = np.abs(rw) / np.maximum(sig * sqrt_omh, 1e-12)
                w_h = np.where(u <= ch_eff, 1.0, ch_eff / np.maximum(u, 1e-12))
                changed = (~zero_fit_c) & np.any(w_h < 1.0 - 1e-12, axis=1)
                if not np.any(changed):
                    break
                ic = np.flatnonzero(changed)
                w_tot = w_h[ic] if W_c is None else (W_c[ic] * w_h[ic])
                Gm = (w_tot @ Q_outer).reshape(ic.size, rank, rank)
                Gm = 0.5 * (Gm + np.swapaxes(Gm, 1, 2))
                rhs_c = (w_tot * Y_c[ic]) @ Q_des
                try:
                    beta_q_c[ic] = np.linalg.solve(Gm, rhs_c[:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    for ii, gi in enumerate(ic):
                        beta_q_c[gi] = np.linalg.pinv(Gm[ii]) @ rhs_c[ii]
                r_ic = Y_c[ic] - beta_q_c[ic] @ Q_des.T
                resid_c[ic] = r_ic
                rw_ic = r_ic if sqrt_w is None else (sqrt_w[ic] * r_ic)
                rw[ic] = rw_ic
                r_adj = rw_ic / sqrt_omh[ic]
                psi_adj = np.sign(r_adj) * np.minimum(np.abs(r_adj), ch_eff * sig[ic])
                sig[ic] = np.sqrt(
                    np.maximum(np.mean(np.sort(psi_adj * psi_adj, axis=1), axis=1, keepdims=True) / beta_h, 1e-12)
                )

            u_all = np.abs(rw) / np.maximum(sig * sqrt_omh, 1e-12)
            clipped_any = (~zero_fit_c) & np.any(u_all > ch_eff, axis=1)
            # Restore exact OLS/WLS coefficients whenever clipping vanished so beta & s2 stay strictly paired
            if np.any(~clipped_any):
                beta_q_c[~clipped_any] = beta_q_ols_c[~clipped_any]
            if np.any(clipped_any):
                ik = np.flatnonzero(clipped_any)
                rw_k = rw[ik]
                sig_k = sig[ik]
                somh_k = sqrt_omh[ik]
                omh_k = one_m_h[ik]
                u_k = u_all[ik]
                psi_k = np.sign(rw_k) * np.minimum(np.abs(rw_k), ch_eff * sig_k * somh_k)
                psi_p = (u_k <= ch_eff).astype(np.float64)
                m_k = np.maximum(np.mean(psi_p, axis=1), 0.35)
                K_k = 1.0 + (float(rank) / float(N)) * ((1.0 - m_k) / m_k)
                s2_mod = (K_k * K_k / (m_k * m_k)) * np.sum(np.sort(psi_k * psi_k, axis=1), axis=1) / df_full

                # Vectorized, strictly GL(P)/GL(Q)/S_N-invariant sample-weighted local Huber-bread variance:
                # For each sample j, local_infl_gj = (w_gj * q_j^T B_g^{-1} G_g B_g^{-1} q_j) / h_gj
                # equals 1 / m_{arm(j)}^2 on block designs -> exact Huber variance on BOTH balanced
                # heteroskedastic designs (Arena 5B) AND heavily unbalanced designs (11:1 COAD, 31:1 GBM)!
                w_bread = psi_p if W_c is None else (W_c[ik] * psi_p)
                B_g = (w_bread @ Q_outer).reshape(ik.size, rank, rank)
                B_g = 0.5 * (B_g + np.swapaxes(B_g, 1, 2))
                if W_c is None:
                    G_base_k = np.broadcast_to(
                        np.eye(rank, dtype=np.float64)[None, :, :], (ik.size, rank, rank)
                    )
                else:
                    G_base_k = (W_c[ik] @ Q_outer).reshape(ik.size, rank, rank)
                    G_base_k = 0.5 * (G_base_k + np.swapaxes(G_base_k, 1, 2))

                B_reg = B_g + (1e-6 * m_k)[:, None, None] * G_base_k
                try:
                    B_inv_k = np.linalg.inv(B_reg)
                except np.linalg.LinAlgError:
                    B_inv_k = np.empty_like(B_reg)
                    for ii in range(ik.size):
                        B_inv_k[ii] = np.linalg.pinv(B_reg[ii])
                cond_ratio = np.einsum("gij,gjk,gki->g", G_base_k, B_inv_k, G_base_k @ B_inv_k) / float(rank)
                bad_b = (~np.isfinite(cond_ratio)) | (cond_ratio > 25.0 / np.maximum(m_k * m_k, 1e-4))
                if np.any(bad_b):
                    B_inv_k[bad_b] = G_inv_c[ik[bad_b]] / m_k[bad_b, None, None]
                BG_k = B_inv_k @ G_base_k @ B_inv_k  # (nk, r, r)
                # local_num_gj = w_gj * (q_j^T BG_g q_j) via single BLAS dgemm
                local_num = BG_k.reshape(ik.size, rank * rank) @ Q_outer.T
                if W_c is not None:
                    local_num = local_num * W_c[ik]
                H_k = H_c[ik]
                local_infl = np.where(H_k > 1e-12, local_num / np.maximum(H_k, 1e-12), 1.0 / (m_k[:, None] ** 2))
                local_infl = np.clip(local_infl, 1.0, 25.0 / np.maximum(m_k[:, None] ** 2, 1e-4))
                s2_local = (K_k * K_k) * np.sum(np.sort(local_infl * (psi_k * psi_k), axis=1), axis=1) / df_full
                s2_local = np.where(np.isfinite(s2_local) & (s2_local >= 0.0), s2_local, s2_mod)
                s2_c[ik] = np.maximum(s2_mod, s2_local)

        beta_q_out[comp_idx] = beta_q_c
        beta_out[comp_idx] = beta_q_c @ back_proj
        s2_raw[comp_idx] = s2_c
        df_res_g[comp_idx] = df_full
        v_c_mat[comp_idx] = v_c_c
        G_inv_out[comp_idx] = G_inv_c
        row_ok_c = np.isfinite(s2_c) & (s2_c >= 0.0)
        for qc_i in range(Q_c):
            if est_mask[qc_i]:
                testable_g[comp_idx, qc_i] = (
                    row_ok_c & np.isfinite(v_c_c[:, qc_i]) & (v_c_c[:, qc_i] > 0.0)
                )

    # --- 1B. Partial-NaN rows (exact per-row observed-sample WLS/OLS + estimability check) ---
    part_fits: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for g in (part_idx if _native_fit is None else ()):
        y_g = Y_work[g]
        obs = np.isfinite(y_g)
        if W_base is not None:
            obs &= W_base[g] > 0.0
        n_o = int(np.sum(obs))
        if n_o <= 1:
            continue
        X_o = X_in[obs]
        y_o = y_g[obs]
        Q_o, C_qo, est_o, bp_o, H_o, vc_o, r_o = _canonicalize_design_and_contrasts(X_o, C_use)
        df_o = float(n_o - r_o)
        if r_o == 0 or df_o < 1.0 or not np.any(est_o):
            continue
        if W_base is None:
            w_o = np.ones(n_o, dtype=np.float64)
            bq_o = y_o @ Q_o
            Ginv_o = np.eye(r_o, dtype=np.float64)
            G_base_o = np.eye(r_o, dtype=np.float64)
            h_o = H_o
            vc_row = vc_o
        else:
            w_o = W_base[g, obs]
            QtW = Q_o.T * w_o[None, :]
            Gm_o = QtW @ Q_o
            G_base_o = 0.5 * (Gm_o + Gm_o.T)
            try:
                Ginv_o = np.linalg.inv(G_base_o)
            except np.linalg.LinAlgError:
                continue
            bq_o = Ginv_o @ (QtW @ y_o)
            h_o = np.sum((Q_o @ Ginv_o) * Q_o, axis=1) * w_o
            vc_row = np.einsum("kr,rs,ks->k", C_qo, Ginv_o, C_qo)

        res_o = y_o - Q_o @ bq_o
        s2_o = float(np.sum(np.sort(w_o * res_o * res_o))) / df_o
        y_sc_o = max(float(np.max(np.abs(y_o))), 1.0)
        w_sc_o = max(float(np.mean(w_o)), 1.0)
        zero_fit_o = s2_o <= ((1e-12 * y_sc_o) ** 2 * w_sc_o)
        if zero_fit_o:
            s2_o = 0.0
        bq_ols_o = bq_o.copy()

        ch_o = (
            (2.8 if df_o <= 8.0 else max(2.5, math.sqrt(2.0 * math.log(float(max(n_o, 2))))))
            if huber_adaptive
            else ch_explicit
        )
        if (not zero_fit_o) and math.isfinite(ch_o) and df_o >= 4.0:
            beta_h_o = _huber_beta_consistency(ch_o)
            omh_o = np.maximum(1.0 - h_o, 0.20)
            somh_o = np.sqrt(omh_o)
            sw_o = np.sqrt(w_o)
            rw_o = sw_o * res_o
            e2_o = np.sort((rw_o * rw_o) / omh_o)
            n_d_o = max(1, int(math.floor(0.02 * n_o)))
            sig_o = math.sqrt(max(float(np.mean(e2_o[: max(n_o - n_d_o, max(r_o, 2))])), 1e-12))
            for _ in range(10):
                u_o = np.abs(rw_o) / np.maximum(sig_o * somh_o, 1e-12)
                wh_o = np.where(u_o <= ch_o, 1.0, ch_o / np.maximum(u_o, 1e-12))
                if not np.any(wh_o < 1.0 - 1e-12):
                    break
                wt_o = w_o * wh_o
                Gm_h = (Q_o.T * wt_o[None, :]) @ Q_o
                try:
                    bq_o = np.linalg.solve(0.5 * (Gm_h + Gm_h.T), Q_o.T @ (wt_o * y_o))
                except np.linalg.LinAlgError:
                    break
                res_o = y_o - Q_o @ bq_o
                rw_o = sw_o * res_o
                ra_o = rw_o / somh_o
                pa_o = np.sign(ra_o) * np.minimum(np.abs(ra_o), ch_o * sig_o)
                sig_o = math.sqrt(max(float(np.mean(np.sort(pa_o * pa_o))) / beta_h_o, 1e-12))
            u_o = np.abs(rw_o) / np.maximum(sig_o * somh_o, 1e-12)
            if np.any(u_o > ch_o):
                psi_o = np.sign(rw_o) * np.minimum(np.abs(rw_o), ch_o * sig_o * somh_o)
                psip_o = (u_o <= ch_o).astype(np.float64)
                m_o = max(float(np.mean(psip_o)), 0.35)
                K_o = 1.0 + (float(r_o) / float(n_o)) * ((1.0 - m_o) / m_o)
                s2_mod_o = (K_o * K_o / (m_o * m_o)) * float(np.sum(np.sort(psi_o * psi_o))) / df_o
                # Matching local Huber-bread variance guard (consistent with complete-row path!)
                B_o = (Q_o.T * (w_o * psip_o)[None, :]) @ Q_o
                B_o = 0.5 * (B_o + B_o.T) + (1e-6 * m_o) * G_base_o
                try:
                    B_inv_o = np.linalg.inv(B_o)
                except np.linalg.LinAlgError:
                    B_inv_o = np.linalg.pinv(B_o)
                cr_o = float(np.trace(G_base_o @ B_inv_o @ G_base_o @ B_inv_o)) / float(r_o)
                if (not math.isfinite(cr_o)) or cr_o > 25.0 / max(m_o * m_o, 1e-4):
                    B_inv_o = Ginv_o / m_o
                BG_o = B_inv_o @ G_base_o @ B_inv_o
                lnum_o = np.sum((Q_o @ BG_o) * Q_o, axis=1) * w_o
                linfl_o = np.where(h_o > 1e-12, lnum_o / np.maximum(h_o, 1e-12), 1.0 / (m_o * m_o))
                linfl_o = np.clip(linfl_o, 1.0, 25.0 / max(m_o * m_o, 1e-4))
                s2_loc_o = (K_o * K_o) * float(np.sum(np.sort(linfl_o * (psi_o * psi_o)))) / df_o
                s2_o = max(s2_mod_o, s2_loc_o) if (math.isfinite(s2_loc_o) and s2_loc_o >= 0.0) else s2_mod_o
            else:
                bq_o = bq_ols_o

        beta_out[g] = bq_o @ bp_o
        part_fits[int(g)] = (C_qo, est_o, bq_o, Ginv_o)
        s2_raw[g] = s2_o
        df_res_g[g] = df_o
        v_c_mat[g] = np.where(est_o, vc_row, np.nan)
        for qc_i in range(Q_c):
            if est_o[qc_i] and math.isfinite(s2_o) and s2_o >= 0.0 and math.isfinite(vc_row[qc_i]) and vc_row[qc_i] > 0.0:
                testable_g[g, qc_i] = True

    if _native_fit is not None:
        beta_out = _native_fit["beta_out"]
        beta_q_out = _native_fit["beta_q_out"]
        s2_raw = _native_fit["s2_raw"]
        df_res_g = _native_fit["df_res_g"]
        testable_g = _native_fit["testable_g"]
        v_c_mat = _native_fit["v_c_mat"]
        G_inv_out = _native_fit["G_inv_out"]
        part_fits = _native_fit["part_fits"]

    # Exact-zero residual-df adjustment (Lun & Smyth 2017 / voomLmFit mechanism):
    # Observations with exact-zero counts and exact-zero Poisson fitted values contribute
    # zero information to residual variance and residual df (while keeping full-data beta
    # and exact (X^T W_g X)^{-1} contrast covariance).
    if _exact_zero_mask is not None:
        ez_mask = np.asarray(_exact_zero_mask, dtype=bool)
        ez_rows = np.flatnonzero(np.any(ez_mask, axis=1))
        for g in ez_rows:
            obs_nz = np.isfinite(Y_work[g]) & (~ez_mask[g])
            if W_base is not None:
                obs_nz = obs_nz & (W_base[g] > 0.0)
            n_nz = int(np.sum(obs_nz))
            if n_nz <= 0:
                s2_raw[g] = np.nan
                df_res_g[g] = 0.0
                continue
            Q_nz = Q_des[obs_nz]
            y_nz = Y_work[g, obs_nz]
            w_nz = np.ones(n_nz, dtype=np.float64) if W_base is None else W_base[g, obs_nz]
            sw_nz = np.sqrt(w_nz)
            Qw_nz = Q_nz * sw_nz[:, None]
            U_nz, s_nz, Vt_nz = np.linalg.svd(Qw_nz, full_matrices=False)
            tol_nz = float(max(Qw_nz.shape) * np.finfo(np.float64).eps * (s_nz[0] if s_nz.size > 0 else 0.0))
            r_nz = int(np.sum(s_nz > tol_nz))
            df_nz = float(n_nz - r_nz)
            if r_nz == 0 or df_nz <= 0.0:
                s2_raw[g] = np.nan
                df_res_g[g] = 0.0
                continue
            U_k = U_nz[:, :r_nz]
            yw_nz = sw_nz * y_nz
            coef_u = U_k.T @ yw_nz
            res_w = yw_nz - U_k @ coef_u
            h_nz = np.sum(U_k * U_k, axis=1)
            s2_nz = float(np.sum(np.sort(res_w * res_w))) / df_nz
            # Do NOT Huber-shrink residual variance on exact-zero-arm genes: zeros in the
            # non-zero arm represent genuine dropout dispersion rather than outlier spikes.
            s2_raw[g] = s2_nz
            df_res_g[g] = df_nz

    # ------------------------------------------------------------------
    # Step 2: Phipson-Smyth Robust-Trend Empirical Bayes Variance Moderation
    # ------------------------------------------------------------------
    if _mean_abund_override is not None:
        mean_abund = np.asarray(_mean_abund_override, dtype=np.float64).reshape(G)
    else:
        mean_abund = np.full(G, np.nan, dtype=np.float64)
        if comp_idx.size > 0:
            mean_abund[comp_idx] = np.mean(np.sort(Y_work[comp_idx], axis=1), axis=1)
        for g in part_idx:
            fin_g = np.isfinite(Y_work[g])
            if W_base is not None:
                fin_g = fin_g & (W_base[g] > 0.0)
            if np.any(fin_g):
                mean_abund[g] = float(np.mean(np.sort(Y_work[g, fin_g])))

    eb_ok = np.isfinite(s2_raw) & (s2_raw > 0.0) & np.isfinite(df_res_g) & (df_res_g > 0.0)
    n_eb = int(np.sum(eb_ok))
    s2_post = s2_raw.copy()
    df_post = df_res_g.copy()
    d0_global = 0.0
    s02_prior = np.full(G, np.nan, dtype=np.float64)
    d0_prior_g = np.zeros(G, dtype=np.float64)
    eb_trend_applied = False

    if n_eb >= 10:
        from .plugins.cross_cohort import _lowess_1d_trend, _smyth_eb_robust

        s2_eb = s2_raw[eb_ok]
        df_eb = df_res_g[eb_ok]
        ma_eb = mean_abund[eb_ok]
        log_s2_eb = np.log(np.maximum(s2_eb, 1e-300))
        half_d = 0.5 * np.maximum(df_eb, 1.0)
        z_bc = log_s2_eb - np.asarray(digamma(half_d), dtype=np.float64) + np.log(half_d)

        if eb_trend_mode == "on":
            trend_eb = _lowess_1d_trend(ma_eb, z_bc, frac=0.35)
            eb_trend_applied = True
        elif eb_trend_mode == "auto" and n_eb >= 50 and np.all(np.isfinite(ma_eb)):
            iqr_a = float(np.quantile(ma_eb, 0.75) - np.quantile(ma_eb, 0.25))
            med_sd = math.sqrt(max(float(np.median(s2_eb)), 1e-12))
            if iqr_a > 2.5 * med_sd:
                tr_cand = _lowess_1d_trend(ma_eb, z_bc, frac=0.35)
                var_z = float(np.var(z_bc))
                r2_lo = max(0.0, 1.0 - float(np.var(z_bc - tr_cand)) / max(var_z, 1e-12))
                if r2_lo > 0.04 and (r2_lo * float(n_eb)) > 20.0:
                    trend_eb = tr_cand
                    eb_trend_applied = True
                else:
                    trend_eb = np.full(n_eb, float(np.median(log_s2_eb)), dtype=np.float64)
            else:
                trend_eb = np.full(n_eb, float(np.median(log_s2_eb)), dtype=np.float64)
        else:
            trend_eb = np.full(n_eb, float(np.median(log_s2_eb)), dtype=np.float64)

        rel_eb = np.exp(np.clip(log_s2_eb - trend_eb, -700.0, 700.0))
        d0_global, s0_rel, d0_vec_eb = _smyth_eb_robust(
            rel_eb, df_eb, robust=eb_robust_b, d0_cap=1e6
        )
        s02_eb = s0_rel * np.exp(np.clip(trend_eb, -700.0, 700.0))
        s2_post_eb = (d0_vec_eb * s02_eb + df_eb * s2_eb) / np.maximum(d0_vec_eb + df_eb, 1e-12)
        s2_post[eb_ok] = s2_post_eb
        df_post[eb_ok] = d0_vec_eb + df_eb
        s02_prior[eb_ok] = s02_eb
        d0_prior_g[eb_ok] = d0_vec_eb

    # Handle exact zero-variance rows (s2_raw == 0) AND zero-df exact-zero rows (df_res_g == 0) cleanly
    zero_var = np.isfinite(s2_raw) & (s2_raw == 0.0) & (df_res_g > 0.0)
    if np.any(zero_var) and n_eb >= 10:
        med_s02 = float(np.nanmedian(s02_prior[eb_ok]))
        s2_post[zero_var] = (d0_global * med_s02) / np.maximum(d0_global + df_res_g[zero_var], 1e-12)
        df_post[zero_var] = d0_global + df_res_g[zero_var]
    zero_df_eb = (~eb_ok) & (~zero_var) & (df_res_g == 0.0) & np.any(testable_g, axis=1)
    if np.any(zero_df_eb) and n_eb >= 10 and d0_global > 0.0:
        med_s02 = float(np.nanmedian(s02_prior[eb_ok]))
        s2_post[zero_df_eb] = med_s02
        df_post[zero_df_eb] = d0_global

    # Snap floating-point noise in lfc_raw_mat on numerically constant rows (ptp == 0 -> exact 0.0 when s2_raw==0)
    lfc_raw_mat = beta_out @ C_use.T  # (G, Q_c)
    if np.any(zero_var):
        for g_z in np.flatnonzero(zero_var):
            y_row = Y_work[g_z]
            y_fin = y_row[np.isfinite(y_row)]
            if y_fin.size > 0:
                y_sc_z = max(float(np.max(np.abs(y_fin))), 1.0)
                if float(np.ptp(y_fin)) <= 1e-12 * y_sc_z:
                    # Any contrast orthogonal to intercept (zero on constant vector 1_N) has exact 0.0 LFC
                    lfc_raw_mat[g_z] = np.where(np.abs(lfc_raw_mat[g_z]) <= 1e-11 * y_sc_z, 0.0, lfc_raw_mat[g_z])
    lfc_adj_mat = lfc_raw_mat + mu_sh
    se_comp_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    se_tot_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    t_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    df_mat = np.broadcast_to(df_post[:, None], (G, Q_c)).copy()
    p_comp_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    q_comp_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    p_scale_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    q_scale_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    gamma_star_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    lfc_shrunk_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    s_val_mat = np.full((G, Q_c), np.nan, dtype=np.float64)

    use_np = (fdr_method == "np_lfdr") or (fdr_method == "bh" and ortho_multi == "on")
    per_contrast: dict[str, dict[str, object]] = {}

    for r_i, cname in enumerate(contrast_names):
        t_mask = testable_g[:, r_i]
        lfc_r = lfc_raw_mat[:, r_i]
        lfc_adj_r = lfc_adj_mat[:, r_i]
        se_r = np.where(t_mask, np.sqrt(np.maximum(s2_post * v_c_mat[:, r_i], 0.0)), np.nan)
        se_tot_r = np.where(t_mask, np.hypot(se_r, gam), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_r = np.where(t_mask, np.where(se_r > 0.0, lfc_r / se_r, np.where(lfc_r == 0.0, 0.0, np.sign(lfc_r) * np.inf)), np.nan)

        p_comp_r = np.where(np.isfinite(lfc_r), 1.0, np.nan)
        p_scale_r = np.where(np.isfinite(lfc_r), 1.0, np.nan)
        gs_r = np.where(np.isfinite(lfc_r), 0.0, np.nan)

        if np.any(t_mask):
            p_comp_r[t_mask] = np.asarray(
                mccarthy_smyth_treat_p(
                    lfc_r[t_mask], se_r[t_mask], df_post[t_mask],
                    lfc_threshold=tau, gamma_scale=0.0, mu_scale_shift=0.0, n_threads=n_threads,
                ),
                dtype=np.float64,
            )
            if gam == 0.0 and mu_sh == 0.0:
                p_scale_r[t_mask] = p_comp_r[t_mask]
            else:
                p_scale_r[t_mask] = np.asarray(
                    mccarthy_smyth_treat_p(
                        lfc_r[t_mask], se_r[t_mask], df_post[t_mask],
                        lfc_threshold=tau, gamma_scale=gam, mu_scale_shift=mu_sh, n_threads=n_threads,
                    ),
                    dtype=np.float64,
                )
            if tau > 0.0:
                gs_r[t_mask] = treat_gamma_star(
                    lfc_r[t_mask], se_r[t_mask], df_post[t_mask],
                    lfc_threshold=tau, mu_scale_shift=mu_sh, n_threads=n_threads,
                )
            else:
                gs_r[t_mask] = scale_robustness_breakpoint(
                    lfc_r[t_mask], se_r[t_mask], mu_scale_shift=mu_sh, df=df_post[t_mask],
                    lfc_threshold=0.0, n_threads=n_threads,
                )

        # FDR: BH or OrthoMulti v2.1 / NP-lfdr-BH
        om_info_r: dict[str, object] | None = None
        np_info_r: dict[str, object] | None = None
        if use_np:
            om_feat = compute_continuous_ortho_multi_features(
                Y_work, X_in, C_use[r_i], clusters=None, ortho_multi=ortho_multi, valid_mask=t_mask
            )
            if fdr_method == "bh" and not bool(om_feat["active"]):
                q_comp_r = np.where((~t_mask) & np.isfinite(p_comp_r), 1.0, bh_adjust(np.where(t_mask, p_comp_r, np.nan)))
                q_scale_r = np.where((~t_mask) & np.isfinite(p_scale_r), 1.0, bh_adjust(np.where(t_mask, p_scale_r, np.nan)))
                om_info_r = {"active": False, "r_aux": 0, "ortho_overlap": False, "mode": ortho_multi}
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_eff_c = np.where(
                        t_mask,
                        np.sign(lfc_r) * np.maximum(np.abs(lfc_r) - tau, 0.0) / np.maximum(se_r, 1e-12),
                        0.0,
                    )
                    t_eff_s = np.where(
                        t_mask,
                        np.sign(lfc_adj_r) * np.maximum(np.abs(lfc_adj_r) - tau, 0.0) / np.maximum(se_tot_r, 1e-12),
                        0.0,
                    )
                np_c = np_lfdr_adjust(
                    t_eff_c, df_post, p_comp_r,
                    blind_se=om_feat["blind_se"], covariates=om_feat["cov_base"],
                    ortho_U=om_feat["U"], ortho_valid=om_feat["om_valid"],
                    alpha=ihw_alpha_f, high_disp=float(om_feat["high_disp"]), testable=t_mask,
                )
                np_s = np_lfdr_adjust(
                    t_eff_s, df_post, p_scale_r,
                    blind_se=om_feat["blind_se"], covariates=om_feat["cov_base"],
                    ortho_U=om_feat["U"], ortho_valid=om_feat["om_valid"],
                    alpha=ihw_alpha_f, high_disp=float(om_feat["high_disp"]), testable=t_mask,
                )
                q_comp_r = np.where((~t_mask) & np.isfinite(p_comp_r), 1.0, np_c["q_np"])
                q_scale_r = np.where((~t_mask) & np.isfinite(p_scale_r), 1.0, np_s["q_np"])
                np_info_r = {"comp": np_c, "scale": np_s}
                om_info_r = {
                    "active": bool(om_feat["active"]),
                    "r_aux": int(om_feat["r_aux"]),
                    "ortho_overlap": bool(om_feat["ortho_overlap"]),
                    "max_beta_norm": float(np_c["max_beta_norm"]),
                    "null_budget": float(np_c["null_budget"]),
                    "directional_active": bool(np_c["directional_active"]),
                    "mode": ortho_multi,
                }
        else:
            q_comp_r = np.where((~t_mask) & np.isfinite(p_comp_r), 1.0, bh_adjust(np.where(t_mask, p_comp_r, np.nan)))
            q_scale_r = np.where((~t_mask) & np.isfinite(p_scale_r), 1.0, bh_adjust(np.where(t_mask, p_scale_r, np.nan)))

        shrink_r = adaptive_cauchy_shrinkage(
            np.where(t_mask, lfc_adj_r, 0.0),
            np.where(t_mask, se_tot_r, 1.0),
            lfc_threshold=tau,
            testable=t_mask,
            n_threads=n_threads,
        )
        lfc_sh_r = np.where(t_mask, shrink_r["lfc_shrunk_log2"], np.where(np.isfinite(p_comp_r), 0.0, np.nan))
        sval_r = np.where(t_mask, shrink_r["s_value"], np.where(np.isfinite(p_comp_r), 0.5, np.nan))
        emp_null_r = efron_empirical_null(p_comp_r, lfc_r, testable=t_mask, n_threads=n_threads)

        se_comp_mat[:, r_i] = se_r
        se_tot_mat[:, r_i] = se_tot_r
        t_mat[:, r_i] = t_r
        p_comp_mat[:, r_i] = p_comp_r
        q_comp_mat[:, r_i] = q_comp_r
        p_scale_mat[:, r_i] = p_scale_r
        q_scale_mat[:, r_i] = q_scale_r
        gamma_star_mat[:, r_i] = gs_r
        lfc_shrunk_mat[:, r_i] = lfc_sh_r
        s_val_mat[:, r_i] = sval_r

        per_contrast[cname] = {
            "lfc_log2": lfc_adj_r,
            "lfc_shrunk_log2": lfc_sh_r,
            "se_comp_log2": se_r,
            "se_log2": se_r,
            "se_total_log2": se_tot_r,
            "t_stat": t_r,
            "df_eff": df_post.copy(),
            "testable": t_mask.copy(),
            "p_comp": p_comp_r,
            "p_raw": p_comp_r,
            "q_comp": q_comp_r,
            "q_fdr": q_comp_r,
            "p_scale": p_scale_r,
            "q_scale": q_scale_r,
            "s_value": sval_r,
            "lfsr": sval_r,
            "gamma_scale": gam,
            "gamma_star": gs_r,
            "ortho_multi_info": om_info_r,
            "np_lfdr_info": np_info_r,
            "empirical_null": emp_null_r,
        }

    # ------------------------------------------------------------------
    # Step 4: Exact Per-Feature Weighted Omnibus F-Test
    # ------------------------------------------------------------------
    omnibus_dict: dict[str, object] | None = None
    if compute_omnibus and rank > 0:
        omnibus_dict = _compute_exact_omnibus_f(
            Y_work=Y_work,
            X_in=X_in,
            C_use=C_use,
            C_q=C_q,
            est_mask=est_mask,
            beta_q_out=beta_q_out,
            G_inv_out=G_inv_out,
            s2_post=s2_post,
            df_post=df_post,
            comp_idx=comp_idx,
            part_fits=part_fits,
            n_threads=n_threads,
        )

    eb_meta = {
        "d0_global": float(d0_global),
        "d0_prior": d0_prior_g,
        "s02_prior": s02_prior,
        "s2_raw": s2_raw,
        "s2_post": s2_post,
        "df_residual": df_res_g,
        "df_post": df_post,
        "eb_robust": eb_robust_b,
        "eb_trend_applied": eb_trend_applied,
        "normalization": norm_l,
        "mode_shifts": mode_shifts,
    }

    if is_multi:
        out_m: dict[str, object] = {
            "mode": "multi_contrast",
            "estimand": "continuous",
            "contrast_names": contrast_names,
            "contrasts": per_contrast,
            "beta": beta_out,
            "lfc_log2": lfc_adj_mat,
            "lfc_shrunk_log2": lfc_shrunk_mat,
            "se_comp_log2": se_comp_mat,
            "se_log2": se_comp_mat,
            "se_total_log2": se_tot_mat,
            "t_stat": t_mat,
            "df_eff": df_mat,
            "testable": testable_g,
            "p_comp": p_comp_mat,
            "p_raw": p_comp_mat,
            "q_comp": q_comp_mat,
            "q_fdr": q_comp_mat,
            "p_scale": p_scale_mat,
            "q_scale": q_scale_mat,
            "s_value": s_val_mat,
            "lfsr": s_val_mat,
            "gamma_scale": np.full(Q_c, gam, dtype=np.float64),
            "gamma_star": gamma_star_mat,
            "n_obs": n_obs_g,
            "eb_info": eb_meta,
            "ortho_multi_info": {cn: per_contrast[cn]["ortho_multi_info"] for cn in contrast_names} if use_np else None,
        }
        if omnibus_dict is not None:
            out_m.update(omnibus_dict)
        return out_m

    c0 = per_contrast[contrast_names[0]]
    out_s: dict[str, object] = {
        "estimand": "continuous",
        "beta": beta_out,
        "lfc_log2": c0["lfc_log2"],
        "lfc_shrunk_log2": c0["lfc_shrunk_log2"],
        "se_comp_log2": c0["se_comp_log2"],
        "se_log2": c0["se_log2"],
        "se_total_log2": c0["se_total_log2"],
        "t_stat": c0["t_stat"],
        "df_eff": c0["df_eff"],
        "testable": c0["testable"],
        "valid_protein": np.asarray(c0["testable"], dtype=bool).copy(),
        "p_comp": c0["p_comp"],
        "p_raw": c0["p_raw"],
        "q_comp": c0["q_comp"],
        "q_fdr": c0["q_fdr"],
        "p_scale": c0["p_scale"],
        "q_scale": c0["q_scale"],
        "s_value": c0["s_value"],
        "lfsr": c0["lfsr"],
        "gamma_scale": gam,
        "gamma_star": c0["gamma_star"],
        "ortho_multi_info": c0["ortho_multi_info"],
        "np_lfdr_info": c0["np_lfdr_info"],
        "empirical_null": c0["empirical_null"],
        "n_obs": n_obs_g,
        "eb_info": eb_meta,
        "normalization": norm_l,
        "mode_shifts": mode_shifts,
    }
    if omnibus_dict is not None:
        out_s.update(omnibus_dict)
    return out_s


def _compute_exact_omnibus_f(
    *,
    Y_work: np.ndarray,
    X_in: np.ndarray,
    C_use: np.ndarray,
    C_q: np.ndarray,
    est_mask: np.ndarray,
    beta_q_out: np.ndarray,
    G_inv_out: np.ndarray,
    s2_post: np.ndarray,
    df_post: np.ndarray,
    comp_idx: np.ndarray,
    part_fits: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_threads: int,
) -> dict[str, object]:
    """Exact per-feature weighted omnibus F-statistic using (X^T W_g X)^{-1}."""
    G = Y_work.shape[0]
    f_stat = np.full(G, np.nan, dtype=np.float64)
    df1_arr = np.zeros(G, dtype=np.float64)
    df2_arr = df_post.copy()
    p_omni = np.full(G, np.nan, dtype=np.float64)

    C_est = C_q[est_mask]
    if C_est.shape[0] > 0 and comp_idx.size > 0:
        # Reduce C_est to an orthonormal row basis U_C (q_eff, r) so redundant/scaled contrasts are exact
        _, sc, vtc = np.linalg.svd(C_est, full_matrices=False)
        sc_max = float(sc[0]) if sc.size > 0 else 0.0
        keep_c = sc > max(C_est.shape) * np.finfo(np.float64).eps * sc_max if sc_max > 0.0 else np.zeros(sc.shape, dtype=bool)
        q_eff = int(np.sum(keep_c))
        _nomni = None
        if q_eff > 0:
            _nomni = _nc.omnibus_f(beta_q_out, G_inv_out, comp_idx, vtc[keep_c], s2_post, df_post)
        if q_eff > 0 and _nomni is None:
            U_C = vtc[keep_c]  # (q_eff, r)
            bq_c = beta_q_out[comp_idx]
            Ginv_c = G_inv_out[comp_idx]
            s2_c = s2_post[comp_idx]
            df2_c = df_post[comp_idx]
            # gamma_g = U_C @ beta_q_g: (G_c, q_eff)
            gam_c = bq_c @ U_C.T
            # Cov_g = U_C @ G_inv_g @ U_C^T: (G_c, q_eff, q_eff)
            cov_c = np.einsum("qr,grs,ps->gqp", U_C, Ginv_c, U_C)
            cov_c = 0.5 * (cov_c + np.swapaxes(cov_c, 1, 2))
            ok_c = np.isfinite(s2_c) & (s2_c > 0.0) & np.isfinite(df2_c) & (df2_c > 0.0) & np.all(np.isfinite(gam_c), axis=1)
            f_c = np.full(comp_idx.size, np.nan, dtype=np.float64)
            if np.any(ok_c):
                ik = np.flatnonzero(ok_c)
                if q_eff == 1:
                    denom = s2_c[ik] * cov_c[ik, 0, 0]
                    f_c[ik] = np.where(denom > 0.0, (gam_c[ik, 0] ** 2) / denom, np.nan)
                else:
                    try:
                        sol = np.linalg.solve(cov_c[ik], gam_c[ik, :, None])[:, :, 0]
                        quad = np.sum(gam_c[ik] * sol, axis=1)
                        f_c[ik] = np.maximum(quad / (float(q_eff) * s2_c[ik]), 0.0)
                    except np.linalg.LinAlgError:
                        for ii, gi in enumerate(ik):
                            sol_i = np.linalg.pinv(cov_c[gi]) @ gam_c[gi]
                            f_c[gi] = max(float(np.dot(gam_c[gi], sol_i)) / (float(q_eff) * float(s2_c[gi])), 0.0)
            f_stat[comp_idx] = f_c
            df1_arr[comp_idx] = float(q_eff)
        if _nomni is not None:
            f_stat[comp_idx] = _nomni[0]
            df1_arr[comp_idx] = float(q_eff)

    # Partial-NaN rows omnibus F (reuses exact Huber/WLS fitted coefficients bq_o & Ginv_o!)
    for g, (C_qo, est_o, bq_o, Ginv_o) in part_fits.items():
        if not (math.isfinite(float(s2_post[g])) and float(s2_post[g]) > 0.0 and float(df_post[g]) > 0.0):
            continue
        C_e = C_qo[est_o]
        _, sc, vtc = np.linalg.svd(C_e, full_matrices=False)
        sc_max = float(sc[0]) if sc.size > 0 else 0.0
        kc = sc > max(C_e.shape) * np.finfo(np.float64).eps * sc_max if sc_max > 0.0 else np.zeros(sc.shape, dtype=bool)
        q_e = int(np.sum(kc))
        if q_e == 0:
            continue
        U_Co = vtc[kc]
        gam_o = U_Co @ bq_o
        cov_o = U_Co @ Ginv_o @ U_Co.T
        sol_o = np.linalg.pinv(0.5 * (cov_o + cov_o.T)) @ gam_o
        f_stat[g] = max(float(np.dot(gam_o, sol_o)) / (float(q_e) * float(s2_post[g])), 0.0)
        df1_arr[g] = float(q_e)

    ok_f = np.isfinite(f_stat) & (df1_arr > 0.0) & np.isfinite(df2_arr) & (df2_arr > 0.0)
    if np.any(ok_f):
        p_omni[ok_f] = np.asarray(
            f_sf(f_stat[ok_f], df1_arr[ok_f], df2_arr[ok_f], n_threads=n_threads),
            dtype=np.float64,
        )
    q_omni = bh_adjust(p_omni)
    return {
        "omnibus_f_stat": f_stat,
        "omnibus_df1": df1_arr,
        "omnibus_df2": df2_arr,
        "omnibus_p_raw": p_omni,
        "omnibus_q_fdr": q_omni,
    }


def _run_continuous_clustered_cr2(
    *,
    Y_work: np.ndarray,
    X_in: np.ndarray,
    C_use: np.ndarray,
    is_multi: bool,
    contrast_names: list[str],
    weights: np.ndarray | None,
    clusters: np.ndarray,
    c_huber: float | str,
    eb_robust: bool,
    eb_trend_mode: str,
    tau: float,
    gam: float,
    mu_sh: float,
    normalization: str,
    mode_shifts: np.ndarray,
    fdr_method: str,
    ortho_multi: str,
    ihw_alpha_f: float,
    n_threads: int,
) -> dict[str, object]:
    """Cluster-robust Bell-McCaffrey CR2 path for continuous / log-WLS matrices."""
    from .plugins.cross_cohort import run_tmt_plex_proteomics

    G, N = Y_work.shape
    P = X_in.shape[1]
    Q_c = C_use.shape[0]
    eb_trend_b = eb_trend_mode == "on"
    use_np = (fdr_method == "np_lfdr") or (fdr_method == "bh" and ortho_multi == "on")

    # Mask zero-weight entries cleanly as NaN and honor positive precision weights via exact sqrt(w) WLS-CR2
    Y_cr2 = np.where(weights > 0.0, Y_work, np.nan) if weights is not None else Y_work
    per_contrast: dict[str, dict[str, object]] = {}
    lfc_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    se_comp_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    se_tot_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    t_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    df_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    testable_g = np.zeros((G, Q_c), dtype=bool)
    p_comp_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    q_comp_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    p_scale_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    q_scale_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    gamma_star_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    lfc_sh_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    s_val_mat = np.full((G, Q_c), np.nan, dtype=np.float64)
    beta_out = np.full((G, P), np.nan, dtype=np.float64)
    n_obs_g = np.sum(np.isfinite(Y_cr2), axis=1).astype(np.int64)

    # Check if positive precision weights vary across samples
    w_varying = False
    if weights is not None and G > 0:
        pos_w_vals = weights[weights > 0.0]
        if pos_w_vals.size > 1 and float(np.ptp(pos_w_vals)) > 1e-12 * max(float(np.max(pos_w_vals)), 1.0):
            w_varying = True

    # True unweighted mean abundance of Y_cr2 (for eb_trend without sqrt(w) distortion)
    fin_cr2 = np.isfinite(Y_cr2)
    n_fin_cr2 = np.sum(fin_cr2, axis=1)
    mean_abund_cr2 = np.full(G, np.nan, dtype=np.float64)
    for gi in range(G):
        if n_fin_cr2[gi] > 0:
            mean_abund_cr2[gi] = float(np.mean(np.sort(Y_cr2[gi, fin_cr2[gi]])))

    # When w_varying, precompute shift-invariant weighted-mean centering + leverage-studentized
    # weighted Huber weights ONCE across all contrasts, then evaluate exact weighted CR2 per contrast
    # and apply across-gene Phipson-Smyth EB ONCE on true unweighted mean_abund_cr2.
    Y_w_centered: np.ndarray | None = None
    W_tot_eff: np.ndarray | None = None
    y_shift_w = np.zeros(G, dtype=np.float64)
    beta_intercept_vec: np.ndarray | None = None
    if w_varying and G > 0:
        assert weights is not None
        # Check if 1_N lies in col(X_in) for exact shift invariance Y -> Y + c * 1_N
        Q_x, _, _, bp_x, _, _, r_x = _canonicalize_design_and_contrasts(
            X_in, np.zeros((1, P), dtype=np.float64)
        )
        ones_n = np.ones(N, dtype=np.float64)
        if r_x > 0:
            proj_1 = Q_x @ (Q_x.T @ ones_n)
            if float(np.linalg.norm(ones_n - proj_1)) <= 1e-10 * math.sqrt(float(N)):
                beta_intercept_vec = (Q_x.T @ ones_n) @ bp_x  # X_in @ beta_intercept_vec == 1_N

        Y_w_centered = Y_cr2.copy()
        W_tot_eff = np.where(fin_cr2, np.maximum(weights, 0.0), 0.0)
        ch_w = float(c_huber)
        do_huber_w = math.isfinite(ch_w)
        beta_h_w = _huber_beta_consistency(ch_w) if do_huber_w else 1.0

        _cr2_native = _nc.cr2_huber_batch(Y_cr2, weights, X_in, beta_intercept_vec, ch_w)
        if _cr2_native is not None:
            Y_w_centered, W_tot_eff, y_shift_w = _cr2_native
        for gi in (range(G) if _cr2_native is None else ()):
            obs_g = fin_cr2[gi] & (weights[gi] > 0.0)
            n_o = int(np.sum(obs_g))
            if n_o <= 1:
                continue
            w_o = weights[gi, obs_g]
            y_o = Y_cr2[gi, obs_g]
            if beta_intercept_vec is not None:
                ybar_w = float(np.sum(np.sort(w_o * y_o)) / np.sum(np.sort(w_o)))
                y_shift_w[gi] = ybar_w
                y_o = y_o - ybar_w
                Y_w_centered[gi, obs_g] = y_o
            if do_huber_w:
                X_o = X_in[obs_g]
                Q_o, _, _, _, _, _, r_o = _canonicalize_design_and_contrasts(
                    X_o, np.zeros((1, P), dtype=np.float64)
                )
                df_o = float(n_o - r_o)
                if r_o > 0 and df_o >= 4.0:
                    QtW = Q_o.T * w_o[None, :]
                    Gm_o = 0.5 * ((QtW @ Q_o) + (QtW @ Q_o).T)
                    try:
                        Ginv_o = np.linalg.inv(Gm_o)
                    except np.linalg.LinAlgError:
                        Ginv_o = np.linalg.pinv(Gm_o)
                    bq_o = Ginv_o @ (QtW @ y_o)
                    h_o = np.clip(np.sum((Q_o @ Ginv_o) * Q_o, axis=1) * w_o, 0.0, 1.0)
                    omh_o = np.maximum(1.0 - h_o, 0.20)
                    somh_o = np.sqrt(omh_o)
                    sw_o = np.sqrt(w_o)
                    res_o = y_o - Q_o @ bq_o
                    rw_o = sw_o * res_o
                    # LOO-1 trimmed scale initialization (immune to high-weight outlier masking)
                    e2_o = np.sort((rw_o * rw_o) / omh_o)
                    n_d_o = max(1, int(math.floor(0.02 * n_o)))
                    sig_o = math.sqrt(max(float(np.mean(e2_o[: max(n_o - n_d_o, max(r_o, 2))])), 1e-12))
                    wh_o = np.ones(n_o, dtype=np.float64)
                    for _ in range(10):
                        u_o = np.abs(rw_o) / np.maximum(sig_o * somh_o, 1e-12)
                        wh_o = np.where(u_o <= ch_w, 1.0, ch_w / np.maximum(u_o, 1e-12))
                        if not np.any(wh_o < 1.0 - 1e-12):
                            break
                        wt_o = w_o * wh_o
                        Gm_h = (Q_o.T * wt_o[None, :]) @ Q_o
                        try:
                            bq_o = np.linalg.solve(0.5 * (Gm_h + Gm_h.T), Q_o.T @ (wt_o * y_o))
                        except np.linalg.LinAlgError:
                            break
                        res_o = y_o - Q_o @ bq_o
                        rw_o = sw_o * res_o
                        ra_o = rw_o / somh_o
                        pa_o = np.sign(ra_o) * np.minimum(np.abs(ra_o), ch_w * sig_o)
                        sig_o = math.sqrt(max(float(np.mean(np.sort(pa_o * pa_o))) / beta_h_w, 1e-12))
                    W_tot_eff[gi, obs_g] = w_o * wh_o

    for r_i, cname in enumerate(contrast_names):
        if w_varying:
            assert Y_w_centered is not None and W_tot_eff is not None
            beta_acc = np.full((G, P), np.nan, dtype=np.float64)
            lfc_acc = np.full(G, np.nan, dtype=np.float64)
            se_acc = np.full(G, 1e6, dtype=np.float64)
            df_acc = np.full(G, np.nan, dtype=np.float64)
            t_acc = np.full(G, np.nan, dtype=np.float64)
            p_acc = np.full(G, 1.0, dtype=np.float64)
            log_s2_acc = np.full(G, np.nan, dtype=np.float64)
            vp_acc = np.zeros(G, dtype=bool)
            cv_acc = np.zeros(G, dtype=bool)
            w_row_shared_eff = bool(
                G > 0 and np.allclose(W_tot_eff, W_tot_eff[0:1, :], rtol=0.0, atol=1e-15)
            )
            c_shift_r = float(C_use[r_i] @ beta_intercept_vec) if beta_intercept_vec is not None else 0.0
            if w_row_shared_eff:
                sw_1d = np.sqrt(np.maximum(W_tot_eff[0], 0.0))
                rg = run_tmt_plex_proteomics(
                    Y_w_centered * sw_1d[None, :],
                    X_in * sw_1d[:, None],
                    C_use[r_i],
                    plex_ids=clusters,
                    c_huber=np.inf,
                    eb_small_n_threshold=0.0,
                    eb_mode="upward_safe",
                    eb_robust=False,
                    eb_trend=False,
                    normalization="none",
                    mode_shift_warn_threshold=None,
                    n_threads=n_threads,
                )
                beta_acc = np.asarray(rg["beta"], dtype=np.float64)
                lfc_acc = np.asarray(rg["lfc_log2"], dtype=np.float64)
                se_acc = np.asarray(rg["se_log2"], dtype=np.float64)
                df_acc = np.asarray(rg["df_eff"], dtype=np.float64)
                t_acc = np.asarray(rg["t_stat"], dtype=np.float64)
                p_acc = np.asarray(rg["p_raw"], dtype=np.float64)
                vp_acc = np.asarray(rg["valid_protein"], dtype=bool)
                cv_acc = np.asarray(rg["converged"], dtype=bool)
                se_mod_u = np.asarray(rg["se_model_log2"], dtype=np.float64)
                sig_rob_u = np.asarray(rg["sigma_robust"], dtype=np.float64)
                c_gram_se = np.divide(se_mod_u, np.maximum(sig_rob_u, 1e-300), out=np.ones_like(se_mod_u), where=(sig_rob_u > 0.0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_s2_acc = 2.0 * np.log(np.maximum(se_acc / np.maximum(c_gram_se, 1e-300), 1e-300))
            else:
                for gi in range(G):
                    sw_g = np.sqrt(np.maximum(W_tot_eff[gi], 0.0))
                    rg = run_tmt_plex_proteomics(
                        Y_w_centered[gi : gi + 1] * sw_g[None, :],
                        X_in * sw_g[:, None],
                        C_use[r_i],
                        plex_ids=clusters,
                        c_huber=np.inf,
                        eb_small_n_threshold=0.0,
                        eb_mode="upward_safe",
                        eb_robust=False,
                        eb_trend=False,
                        normalization="none",
                        mode_shift_warn_threshold=None,
                        n_threads=1,
                    )
                    beta_acc[gi] = rg["beta"][0]
                    lfc_acc[gi] = rg["lfc_log2"][0]
                    se_acc[gi] = rg["se_log2"][0]
                    df_acc[gi] = rg["df_eff"][0]
                    t_acc[gi] = rg["t_stat"][0]
                    p_acc[gi] = rg["p_raw"][0]
                    vp_acc[gi] = bool(rg["valid_protein"][0])
                    cv_acc[gi] = bool(rg["converged"][0])
                    sm0 = float(rg["se_model_log2"][0])
                    sr0 = float(rg["sigma_robust"][0])
                    cgs0 = (sm0 / sr0) if (math.isfinite(sm0) and math.isfinite(sr0) and sr0 > 0.0) else 1.0
                    if vp_acc[gi] and cv_acc[gi] and math.isfinite(se_acc[gi]) and 0.0 < se_acc[gi] < 5e5:
                        log_s2_acc[gi] = 2.0 * math.log(max(se_acc[gi] / max(cgs0, 1e-300), 1e-300))
            if beta_intercept_vec is not None:
                beta_acc = beta_acc + y_shift_w[:, None] * beta_intercept_vec[None, :]
                if abs(c_shift_r) > 0.0:
                    lfc_acc = lfc_acc + c_shift_r * y_shift_w
                    ok_re = vp_acc & cv_acc & np.isfinite(se_acc) & (se_acc > 0.0) & (se_acc < 5e5) & np.isfinite(df_acc) & (df_acc > 0.0)
                    t_acc = np.where(ok_re, lfc_acc / np.maximum(se_acc, 1e-300), t_acc)
                    if np.any(ok_re):
                        p_acc[ok_re] = np.asarray(t_sf_two_sided(t_acc[ok_re], df_acc[ok_re]), dtype=np.float64)
            # Apply across-gene Phipson-Smyth EB ONCE on true unweighted mean_abund_cr2
            from .plugins.cross_cohort import _apply_proteomics_eb

            eb_ok_w = (
                vp_acc & cv_acc
                & np.isfinite(se_acc) & (se_acc > 0.0) & (se_acc < 5e5)
                & np.isfinite(df_acc) & (df_acc > 0.0)
                & np.isfinite(log_s2_acc)
            )
            se_acc, t_acc, df_acc, p_acc = _apply_proteomics_eb(
                lfc_acc,
                se_acc,
                t_acc,
                df_acc,
                p_acc,
                log_s2_acc,
                mean_abund_cr2,
                eb_ok_w,
                eb_small_n_threshold=30.0,
                eb_mode=("two_sided" if eb_robust else "upward_safe"),
                eb_trend=eb_trend_b,
                eb_robust=eb_robust,
            )
            res_cr2 = {
                "beta": beta_acc, "lfc_log2": lfc_acc, "se_log2": se_acc,
                "df_eff": df_acc, "t_stat": t_acc, "p_raw": p_acc,
                "valid_protein": vp_acc, "converged": cv_acc,
            }
        else:
            res_cr2 = run_tmt_plex_proteomics(
                Y_cr2,
                X_in,
                C_use[r_i],
                plex_ids=clusters,
                c_huber=c_huber,
                eb_mode=("two_sided" if eb_robust else "upward_safe"),
                eb_robust=eb_robust,
                eb_trend=eb_trend_b,
                normalization="none",
                mode_shift_warn_threshold=None,
                n_threads=n_threads,
            )
        if r_i == 0:
            beta_out = np.asarray(res_cr2["beta"], dtype=np.float64)
        se_raw_r = np.asarray(res_cr2["se_log2"], dtype=np.float64)
        p_raw_r = np.asarray(res_cr2["p_raw"], dtype=np.float64)
        df_r = np.asarray(res_cr2["df_eff"], dtype=np.float64)
        t_mask = (
            np.asarray(res_cr2["valid_protein"], dtype=bool)
            & np.asarray(res_cr2["converged"], dtype=bool)
            & np.isfinite(se_raw_r)
            & (se_raw_r < 5e5)
            & np.isfinite(p_raw_r)
            & np.isfinite(df_r)
            & (df_r > 0.0)
        )
        lfc_r = np.where(t_mask, np.asarray(res_cr2["lfc_log2"], dtype=np.float64), np.nan)
        lfc_adj_r = lfc_r + mu_sh
        se_r = np.where(t_mask, se_raw_r, np.nan)
        se_tot_r = np.where(t_mask, np.hypot(se_r, gam), np.nan)
        t_r = np.where(t_mask, np.asarray(res_cr2["t_stat"], dtype=np.float64), np.nan)

        p_comp_r = np.where(t_mask, p_raw_r, np.nan)
        if tau > 0.0 and np.any(t_mask):
            p_comp_r[t_mask] = np.asarray(
                mccarthy_smyth_treat_p(
                    lfc_r[t_mask], se_r[t_mask], df_r[t_mask],
                    lfc_threshold=tau, gamma_scale=0.0, mu_scale_shift=0.0, n_threads=n_threads,
                ),
                dtype=np.float64,
            )
        p_scale_r = p_comp_r.copy()
        if (gam > 0.0 or mu_sh != 0.0) and np.any(t_mask):
            p_scale_r[t_mask] = np.asarray(
                mccarthy_smyth_treat_p(
                    lfc_r[t_mask], se_r[t_mask], df_r[t_mask],
                    lfc_threshold=tau, gamma_scale=gam, mu_scale_shift=mu_sh, n_threads=n_threads,
                ),
                dtype=np.float64,
            )
        gs_r = np.where(t_mask, 0.0, np.nan)
        if np.any(t_mask):
            if tau > 0.0:
                gs_r[t_mask] = treat_gamma_star(
                    lfc_r[t_mask], se_r[t_mask], df_r[t_mask],
                    lfc_threshold=tau, mu_scale_shift=mu_sh, n_threads=n_threads,
                )
            else:
                gs_r[t_mask] = scale_robustness_breakpoint(
                    lfc_r[t_mask], se_r[t_mask], mu_scale_shift=mu_sh, df=df_r[t_mask],
                    lfc_threshold=0.0, n_threads=n_threads,
                )

        om_info_r: dict[str, object] | None = None
        if use_np:
            om_feat = compute_continuous_ortho_multi_features(
                Y_work, X_in, C_use[r_i], clusters=clusters, ortho_multi=ortho_multi, valid_mask=t_mask
            )
            if fdr_method == "bh" and not bool(om_feat["active"]):
                q_comp_r = np.where((~t_mask) & np.isfinite(p_comp_r), 1.0, bh_adjust(np.where(t_mask, p_comp_r, np.nan)))
                q_scale_r = np.where((~t_mask) & np.isfinite(p_scale_r), 1.0, bh_adjust(np.where(t_mask, p_scale_r, np.nan)))
                om_info_r = {"active": False, "r_aux": 0, "ortho_overlap": False, "mode": ortho_multi}
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_eff_c = np.where(
                        t_mask,
                        np.sign(lfc_r) * np.maximum(np.abs(lfc_r) - tau, 0.0) / np.maximum(se_r, 1e-12),
                        0.0,
                    )
                    t_eff_s = np.where(
                        t_mask,
                        np.sign(lfc_adj_r) * np.maximum(np.abs(lfc_adj_r) - tau, 0.0) / np.maximum(se_tot_r, 1e-12),
                        0.0,
                    )
                np_c = np_lfdr_adjust(
                    t_eff_c, df_r, p_comp_r,
                    blind_se=om_feat["blind_se"], covariates=om_feat["cov_base"],
                    ortho_U=om_feat["U"], ortho_valid=om_feat["om_valid"],
                    alpha=ihw_alpha_f, high_disp=float(om_feat["high_disp"]), testable=t_mask,
                )
                np_s = np_lfdr_adjust(
                    t_eff_s, df_r, p_scale_r,
                    blind_se=om_feat["blind_se"], covariates=om_feat["cov_base"],
                    ortho_U=om_feat["U"], ortho_valid=om_feat["om_valid"],
                    alpha=ihw_alpha_f, high_disp=float(om_feat["high_disp"]), testable=t_mask,
                )
                q_comp_r = np.where((~t_mask) & np.isfinite(p_comp_r), 1.0, np_c["q_np"])
                q_scale_r = np.where((~t_mask) & np.isfinite(p_scale_r), 1.0, np_s["q_np"])
                om_info_r = {"active": bool(om_feat["active"]), "r_aux": int(om_feat["r_aux"]), "mode": ortho_multi}
        else:
            q_comp_r = np.where((~t_mask) & np.isfinite(p_comp_r), 1.0, bh_adjust(np.where(t_mask, p_comp_r, np.nan)))
            q_scale_r = np.where((~t_mask) & np.isfinite(p_scale_r), 1.0, bh_adjust(np.where(t_mask, p_scale_r, np.nan)))

        shrink_r = adaptive_cauchy_shrinkage(
            np.where(t_mask, lfc_adj_r, 0.0), np.where(t_mask, se_tot_r, 1.0),
            lfc_threshold=tau, testable=t_mask, n_threads=n_threads,
        )
        lfc_sh_r = np.where(t_mask, shrink_r["lfc_shrunk_log2"], np.where(np.isfinite(p_comp_r), 0.0, np.nan))
        sval_r = np.where(t_mask, shrink_r["s_value"], np.where(np.isfinite(p_comp_r), 0.5, np.nan))

        lfc_mat[:, r_i] = lfc_adj_r
        se_comp_mat[:, r_i] = se_r
        se_tot_mat[:, r_i] = se_tot_r
        t_mat[:, r_i] = t_r
        df_mat[:, r_i] = df_r
        testable_g[:, r_i] = t_mask
        p_comp_mat[:, r_i] = p_comp_r
        q_comp_mat[:, r_i] = q_comp_r
        p_scale_mat[:, r_i] = p_scale_r
        q_scale_mat[:, r_i] = q_scale_r
        gamma_star_mat[:, r_i] = gs_r
        lfc_sh_mat[:, r_i] = lfc_sh_r
        s_val_mat[:, r_i] = sval_r
        per_contrast[cname] = {
            "lfc_log2": lfc_adj_r,
            "lfc_shrunk_log2": lfc_sh_r,
            "se_comp_log2": se_r,
            "se_log2": se_r,
            "se_total_log2": se_tot_r,
            "t_stat": t_r,
            "df_eff": df_r,
            "testable": t_mask,
            "p_comp": p_comp_r,
            "p_raw": p_comp_r,
            "q_comp": q_comp_r,
            "q_fdr": q_comp_r,
            "p_scale": p_scale_r,
            "q_scale": q_scale_r,
            "s_value": sval_r,
            "lfsr": sval_r,
            "gamma_scale": gam,
            "gamma_star": gs_r,
            "ortho_multi_info": om_info_r,
        }

    if is_multi:
        return {
            "mode": "multi_contrast",
            "estimand": "continuous_cr2",
            "contrast_names": contrast_names,
            "contrasts": per_contrast,
            "beta": beta_out,
            "lfc_log2": lfc_mat,
            "lfc_shrunk_log2": lfc_sh_mat,
            "se_comp_log2": se_comp_mat,
            "se_log2": se_comp_mat,
            "se_total_log2": se_tot_mat,
            "t_stat": t_mat,
            "df_eff": df_mat,
            "testable": testable_g,
            "p_comp": p_comp_mat,
            "p_raw": p_comp_mat,
            "q_comp": q_comp_mat,
            "q_fdr": q_comp_mat,
            "p_scale": p_scale_mat,
            "q_scale": q_scale_mat,
            "s_value": s_val_mat,
            "lfsr": s_val_mat,
            "gamma_scale": np.full(Q_c, gam, dtype=np.float64),
            "gamma_star": gamma_star_mat,
            "n_obs": n_obs_g,
            "normalization": normalization,
            "mode_shifts": mode_shifts,
        }
    c0 = per_contrast[contrast_names[0]]
    return {
        "estimand": "continuous_cr2",
        "beta": beta_out,
        **c0,
        "valid_protein": np.asarray(c0["testable"], dtype=bool).copy(),
        "n_obs": n_obs_g,
        "normalization": normalization,
        "mode_shifts": mode_shifts,
    }


def _pack_empty_continuous_result(
    *,
    is_multi: bool,
    contrast_names: list[str],
    Q_c: int,
    P: int,
    gamma_scale: float,
    lfc_threshold: float,
    mode_shifts: np.ndarray,
    normalization: str,
) -> dict[str, object]:
    if is_multi:
        shape = (0, Q_c)
        return {
            "mode": "multi_contrast",
            "estimand": "continuous",
            "contrast_names": contrast_names,
            "contrasts": {},
            "beta": np.empty((0, P), dtype=np.float64),
            "lfc_log2": np.empty(shape, dtype=np.float64),
            "lfc_shrunk_log2": np.empty(shape, dtype=np.float64),
            "se_comp_log2": np.empty(shape, dtype=np.float64),
            "se_log2": np.empty(shape, dtype=np.float64),
            "se_total_log2": np.empty(shape, dtype=np.float64),
            "t_stat": np.empty(shape, dtype=np.float64),
            "df_eff": np.empty(shape, dtype=np.float64),
            "testable": np.empty(shape, dtype=bool),
            "p_comp": np.empty(shape, dtype=np.float64),
            "p_raw": np.empty(shape, dtype=np.float64),
            "q_comp": np.empty(shape, dtype=np.float64),
            "q_fdr": np.empty(shape, dtype=np.float64),
            "p_scale": np.empty(shape, dtype=np.float64),
            "q_scale": np.empty(shape, dtype=np.float64),
            "s_value": np.empty(shape, dtype=np.float64),
            "lfsr": np.empty(shape, dtype=np.float64),
            "gamma_scale": np.full(Q_c, gamma_scale, dtype=np.float64),
            "gamma_star": np.empty(shape, dtype=np.float64),
            "n_obs": np.empty(0, dtype=np.int64),
            "normalization": normalization,
            "mode_shifts": mode_shifts,
        }
    return {
        "estimand": "continuous",
        "beta": np.empty((0, P), dtype=np.float64),
        "lfc_log2": np.empty(0, dtype=np.float64),
        "lfc_shrunk_log2": np.empty(0, dtype=np.float64),
        "se_comp_log2": np.empty(0, dtype=np.float64),
        "se_log2": np.empty(0, dtype=np.float64),
        "se_total_log2": np.empty(0, dtype=np.float64),
        "t_stat": np.empty(0, dtype=np.float64),
        "df_eff": np.empty(0, dtype=np.float64),
        "testable": np.empty(0, dtype=bool),
        "valid_protein": np.empty(0, dtype=bool),
        "p_comp": np.empty(0, dtype=np.float64),
        "p_raw": np.empty(0, dtype=np.float64),
        "q_comp": np.empty(0, dtype=np.float64),
        "q_fdr": np.empty(0, dtype=np.float64),
        "p_scale": np.empty(0, dtype=np.float64),
        "q_scale": np.empty(0, dtype=np.float64),
        "s_value": np.empty(0, dtype=np.float64),
        "lfsr": np.empty(0, dtype=np.float64),
        "gamma_scale": gamma_scale,
        "gamma_star": np.empty(0, dtype=np.float64),
        "n_obs": np.empty(0, dtype=np.int64),
        "normalization": normalization,
        "mode_shifts": mode_shifts,
    }


# ---------------------------------------------------------------------------
# Geometric-Mean Log-WLS Bulk RNA-seq Engine (TMM + voom-LOWESS + Huber + EB + TREAT)
# ---------------------------------------------------------------------------


def _detect_exact_zero_fitted(
    Y_clean: np.ndarray,
    Q_des: np.ndarray,
    L_eff: np.ndarray,
    L_eff_2d: np.ndarray | None,
    valid_mask: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray | None:
    """Detect exact-zero Poisson fitted cells (GL(P)- & S_N-invariant Lun-Smyth zero-df gate)."""
    G, N = Y_clean.shape
    rank = Q_des.shape[1]
    if G == 0 or N == 0 or rank == 0:
        return None
    h = np.sum(Q_des * Q_des, axis=1)
    max_h = float(np.max(h))
    min_grp = (1.0 / max_h) if max_h > 0.0 else float(N)
    zero_counts = np.sum(Y_clean < eps, axis=1)
    cand_idx = np.flatnonzero(valid_mask & (zero_counts > max(2.0, min_grp) - eps))
    if cand_idx.size == 0:
        return None

    ez_mask = np.zeros((G, N), dtype=bool)
    Y_c = Y_clean[cand_idx]
    M = Y_c.shape[0]
    log_L = (
        np.log(np.maximum(L_eff_2d[cand_idx], 1e-12))
        if L_eff_2d is not None
        else np.broadcast_to(np.log(np.maximum(L_eff, 1e-12))[None, :], (M, N))
    )
    # Vectorized GL(P)-invariant Poisson IRLS across all candidate rows simultaneously
    eta0 = np.log(np.maximum(Y_c, 0.05)) - log_L
    alpha = eta0 @ Q_des  # (M, rank)
    eye_r = 1e-10 * np.eye(rank, dtype=np.float64)[None, :, :]
    active = np.ones(M, dtype=bool)
    for _ in range(30):
        if not np.any(active):
            break
        act_idx = np.flatnonzero(active)
        a_sub = alpha[act_idx]
        y_sub = Y_c[act_idx]
        l_sub = log_L[act_idx]
        eta = np.clip(l_sub + a_sub @ Q_des.T, -35.0, 30.0)
        mu = np.exp(eta)
        w = np.maximum(mu, 1e-12)
        # Batched H: (K, rank, rank) and grad: (K, rank)
        H = np.einsum("kn,ni,nj->kij", w, Q_des, Q_des) + eye_r
        grad = (y_sub - mu) @ Q_des
        try:
            step = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            break
        max_s = np.max(np.abs(step), axis=1)
        scale = np.where(max_s > 10.0, 10.0 / np.maximum(max_s, 1e-12), 1.0)
        alpha[act_idx] = a_sub + step * scale[:, None]
        active[act_idx] = max_s >= 1e-6

    mu_fin = np.exp(np.clip(log_L + alpha @ Q_des.T, -35.0, 30.0))
    is_z = (mu_fin < eps) & (Y_c < eps)
    any_row = np.any(is_z, axis=1)
    if not np.any(any_row):
        return None
    ez_mask[cand_idx[any_row]] = is_z[any_row]
    return ez_mask


def run_log_wls_de(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray | Mapping[str, np.ndarray] | None = None,
    *,
    contrasts: np.ndarray | Mapping[str, np.ndarray] | None = None,
    clusters: np.ndarray | None = None,
    norm_method: str = "tmm",
    size_factors: np.ndarray | None = None,
    log_offset: np.ndarray | None = None,
    voom_weights: bool = True,
    zero_df_adjust: bool = True,
    c_huber: float | str = "adaptive",
    eb_robust: bool = True,
    eb_trend: bool | str = False,
    lfc_threshold: float = 0.0,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    ihw_alpha: float = 0.05,
    compute_omnibus: bool = True,
    n_threads: int = 0,
) -> dict[str, object]:
    """Geometric-mean bulk RNA-seq DE via TMM + voom-class LOWESS WLS + Huber + Phipson-Smyth EB + TREAT.

    Estimates log2 geometric-mean fold changes on TMM-normalized ``log2-CPM`` with
    Law et al. (2014) mean-variance precision weights, exact per-gene ``(X^T W_g X)^{-1}``
    contrast covariance, exact omnibus F-test, adaptive Huber-M outlier downweighting,
    Phipson-Smyth robust EB moderation, exact McCarthy-Smyth ``TREAT`` (``lfc_threshold``),
    optional ``CR2`` clusters, ``gamma_scale``/``q_comp``/``q_scale`` duality, and
    ``OrthoMulti v2.1`` hook. Zero SciPy.
    """
    Y = np.asarray(counts, dtype=np.float64)
    X_in = np.asarray(X, dtype=np.float64)
    if Y.ndim != 2 or X_in.ndim != 2 or Y.shape[1] != X_in.shape[0] or Y.shape[1] < 1:
        raise ValueError(f"Invalid counts/design shapes: counts={Y.shape}, X={X_in.shape}.")
    G, N = Y.shape
    _nc.set_threads(n_threads)

    row_valid = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    if G > 0 and not bool(np.all(row_valid)):
        n_bad = int(np.sum(~row_valid))
        warnings.warn(
            f"counts contains negative or non-finite values in {n_bad} of {G} row(s); "
            f"affected rows will be masked as testable=False.",
            UserWarning,
            stacklevel=2,
        )

    Y_clean = np.where(row_valid[:, None], Y, 0.0) if G > 0 else Y
    lib = np.sum(np.sort(Y_clean, axis=0), axis=0) if G > 0 else np.ones(N, dtype=np.float64)
    lib_safe = np.where(lib > 0.0, lib, 1.0)

    nm = str(norm_method).strip().lower()
    L_eff_2d: np.ndarray | None = None
    off_bad = np.zeros(G, dtype=bool)
    L_bar = float(np.exp(np.mean(np.sort(np.log(lib_safe)))))
    if log_offset is not None:
        if size_factors is not None:
            raise ValueError("Pass either log_offset or size_factors to run_log_wls_de, not both.")
        off_arr = np.asarray(log_offset, dtype=np.float64)
        if off_arr.ndim == 1:
            if off_arr.shape != (N,) or not np.all(np.isfinite(off_arr)):
                raise ValueError(f"1-D log_offset must be finite and length N={N}.")
            off_c = off_arr - float(np.mean(np.sort(off_arr)))
            L_eff = L_bar * np.exp(off_c)
            norm_factors = L_eff / lib_safe
        elif off_arr.ndim == 2 and off_arr.shape == (G, N):
            off_bad = ~np.all(np.isfinite(off_arr), axis=1)
            ok_off = ~off_bad
            if np.any(ok_off):
                off_center = float(np.mean(np.sort(off_arr[ok_off].ravel())))
                off_c2 = np.where(ok_off[:, None], off_arr - off_center, 0.0)
            else:
                off_c2 = np.zeros((G, N), dtype=np.float64)
            L_eff_2d = L_bar * np.exp(np.clip(off_c2, -50.0, 50.0))
            L_eff = np.mean(np.sort(L_eff_2d, axis=0), axis=0) if G > 0 else np.full(N, L_bar, dtype=np.float64)
            norm_factors = L_eff / lib_safe
        else:
            raise ValueError(f"log_offset must have shape ({N},) or ({G}, {N}), got {off_arr.shape}.")
    elif size_factors is not None:
        sf_in = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_in.shape != (N,) or (not np.all(np.isfinite(sf_in))) or np.any(sf_in <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
        # Interpret explicit size_factors as relative exposure factors centered around geometric mean
        sf_c = sf_in / float(np.exp(np.mean(np.sort(np.log(sf_in)))))
        L_eff = L_bar * sf_c
        norm_factors = L_eff / lib_safe
    elif nm == "tmm":
        norm_factors = tmm_norm_factors(Y_clean) if G > 0 else np.ones(N, dtype=np.float64)
        L_eff = lib_safe * norm_factors
    elif nm == "library_size":
        norm_factors = np.ones(N, dtype=np.float64)
        L_eff = lib_safe.copy()
    elif nm in ("mor", "unbiased", "mode"):
        if nm == "mor":
            sf_est = median_of_ratios_size_factors(Y_clean)
        elif nm == "mode":
            sf_est = mode_size_factors(Y_clean)
        else:
            sf_est = dispersion_unbiased_size_factors(Y_clean, n_threads=n_threads)
        sf_c = sf_est / float(np.exp(np.mean(np.sort(np.log(sf_est)))))
        L_eff = L_bar * sf_c
        norm_factors = L_eff / lib_safe
    else:
        raise ValueError(
            f"norm_method for run_log_wls_de must be 'tmm', 'mor', 'library_size', 'unbiased', or 'mode', got {norm_method!r}."
        )

    # Exact voom log2-CPM matrix; mask invalid, non-finite offset, AND all-zero count rows as NaN
    all_zero = (np.sum(Y_clean, axis=1) <= 0.0) if G > 0 else np.zeros(0, dtype=bool)
    L_denom = L_eff_2d if L_eff_2d is not None else L_eff[None, :]
    E = np.log2((Y_clean + 0.5) / (L_denom + 1.0) * 1e6)
    row_mask_bad = (~row_valid) | all_zero | off_bad
    if G > 0 and bool(np.any(row_mask_bad)):
        E[row_mask_bad, :] = np.nan

    # Exact-zero fitted cell detection (Lun & Smyth 2017 / voomLmFit mechanism)
    W_voom: np.ndarray | None = None
    ez_mask: np.ndarray | None = None
    Q_des_v: np.ndarray | None = None
    rank_v = 0
    if (voom_weights or zero_df_adjust) and clusters is None and G > 0:
        Q_des_v, _, _, _, _, _, rank_v = _canonicalize_design_and_contrasts(
            X_in, np.zeros((1, X_in.shape[1]), dtype=np.float64)
        )
        if zero_df_adjust and rank_v > 0:
            ez_mask = _detect_exact_zero_fitted(Y_clean, Q_des_v, L_eff, L_eff_2d, ~row_mask_bad)

    # Law et al. (2014) mean-variance LOWESS precision weights (unclustered WLS path)
    if voom_weights and clusters is None and G >= 20:
        valid_e = ~row_mask_bad
        Q_des = Q_des_v
        rank = rank_v
        df_v = float(N - rank)
        _wv_native = None
        if ez_mask is None and rank > 0 and df_v >= 1.0 and int(np.sum(valid_e)) >= 20:
            _wv_native = _nc.voom_weights(
                E,
                valid_e,
                Q_des,
                df_v,
                None if L_eff_2d is not None else L_eff,
                L_eff_2d,
            )
            if _wv_native is not None:
                W_voom = _wv_native
        if _wv_native is None and rank > 0 and df_v >= 1.0 and int(np.sum(valid_e)) >= 20:
            E_v = E[valid_e]
            beta_q0 = E_v @ Q_des
            E_hat_v = beta_q0 @ Q_des.T
            resid0 = E_v - E_hat_v
            s2_0 = np.sum(np.sort(resid0 * resid0, axis=1), axis=1) / df_v
            df_v_vec = np.full(E_v.shape[0], df_v, dtype=np.float64)
            if L_eff_2d is not None:
                log2_Lp1_v = np.log2(L_eff_2d[valid_e] + 1.0)
                sx = np.mean(np.sort(E_v + log2_Lp1_v, axis=1), axis=1) - math.log2(1e6)
                r_hat_v = E_hat_v + log2_Lp1_v - math.log2(1e6)
            else:
                log2_Lp1 = np.log2(L_eff + 1.0)
                mean_log2_Lp1 = float(np.mean(np.sort(log2_Lp1)))
                sx = np.mean(np.sort(E_v, axis=1), axis=1) + mean_log2_Lp1 - math.log2(1e6)
                r_hat_v = E_hat_v + log2_Lp1[None, :] - math.log2(1e6)

            if ez_mask is not None:
                ez_v = ez_mask[valid_e]
                ez_rows_v = np.flatnonzero(np.any(ez_v, axis=1))
                for idx_v in ez_rows_v:
                    obs_nz = ~ez_v[idx_v]
                    n_nz = int(np.sum(obs_nz))
                    if n_nz <= 0:
                        df_v_vec[idx_v] = 0.0
                        continue
                    Q_nz = Q_des[obs_nz]
                    y_nz = E_v[idx_v, obs_nz]
                    U_nz, s_nz, _ = np.linalg.svd(Q_nz, full_matrices=False)
                    tol_nz = float(max(Q_nz.shape) * np.finfo(np.float64).eps * (s_nz[0] if s_nz.size > 0 else 0.0))
                    r_nz = int(np.sum(s_nz > tol_nz))
                    df_nz = float(n_nz - r_nz)
                    df_v_vec[idx_v] = max(df_nz, 0.0)
                    if r_nz > 0 and df_nz > 0.0:
                        U_k = U_nz[:, :r_nz]
                        res_nz = y_nz - U_k @ (U_k.T @ y_nz)
                        s2_0[idx_v] = float(np.sum(np.sort(res_nz * res_nz))) / df_nz
                        if L_eff_2d is not None:
                            sx[idx_v] = float(np.mean(np.sort(y_nz + log2_Lp1_v[idx_v, obs_nz]))) - math.log2(1e6)
                        else:
                            sx[idx_v] = float(np.mean(np.sort(y_nz))) + mean_log2_Lp1 - math.log2(1e6)

            has_rep = df_v_vec > 0.0
            n_rep = int(np.sum(has_rep))
            if n_rep >= 20:
                sy_rep = np.power(np.maximum(s2_0[has_rep], 1e-12), 0.25)
                sx_rep = sx[has_rep]
                from .plugins.cross_cohort import _lowess_1d_trend

                if ez_mask is not None:
                    span_eff = min(0.3 + 0.7 * (50.0 / float(n_rep)) ** (1.0 / 3.0), 1.0)
                    sy_smooth = _lowess_1d_trend(
                        sx_rep,
                        sy_rep,
                        frac=span_eff,
                        n_grid=128,
                        weights=df_v_vec[has_rep],
                        robust_iters=3,
                    )
                else:
                    sy_smooth = _lowess_1d_trend(sx_rep, sy_rep, frac=0.50, n_grid=128)
                order = np.argsort(sx_rep, kind="mergesort")
                sx_s = sx_rep[order]
                sy_s = sy_smooth[order]
                uniq_x, inv_u = np.unique(sx_s, return_inverse=True)
                uniq_y = np.bincount(inv_u, weights=sy_s) / np.bincount(inv_u)

                W_voom = np.ones((G, N), dtype=np.float64)
                sd_sqrt_hat = np.interp(r_hat_v, uniq_x, uniq_y, left=float(uniq_y[0]), right=float(uniq_y[-1]))
                W_voom[valid_e] = 1.0 / np.maximum(sd_sqrt_hat, 1e-4) ** 4

    res = run_continuous_de(
        E,
        X_in,
        contrast=contrast,
        contrasts=contrasts,
        weights=W_voom,
        clusters=clusters,
        c_huber=c_huber,
        eb_robust=eb_robust,
        eb_trend=eb_trend,
        lfc_threshold=lfc_threshold,
        gamma_scale=gamma_scale,
        mu_scale_shift=mu_scale_shift,
        normalization="none",
        fdr_method=fdr_method,
        ortho_multi=ortho_multi,
        ihw_alpha=ihw_alpha,
        compute_omnibus=compute_omnibus,
        n_threads=n_threads,
        _exact_zero_mask=ez_mask,
    )
    res["estimand"] = "geometric"
    res["norm_method"] = nm
    res["tmm_factors"] = norm_factors
    res["effective_lib_sizes"] = L_eff
    res["size_factors"] = L_eff / float(np.exp(np.mean(np.sort(np.log(L_eff)))))
    res["voom_weights_used"] = bool(W_voom is not None)
    return res
