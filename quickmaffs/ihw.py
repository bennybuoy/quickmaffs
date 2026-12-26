"""Cross-Fitted Independent Hypothesis Weighting (IHW).

Pure-NumPy implementation of Ignatiadis, Klaus, Zaugg, & Huber (2016) /
Ignatiadis & Huber (2021) covariate-stratified cross-fitted IHW:

1. Stratifies testable hypotheses into contiguous quantile bins of an
   independent covariate (preserving covariate ties and never inspecting
   p-values).
2. Randomly partitions each bin into K deterministic folds.
3. For each held-out fold k, fits bin-level Grenander (least concave majorant)
   ECDFs strictly on training folds I_{-k} via exact O(n) PAVA / upper concave
   hull, solves the exact convex water-filling weight optimization at target
   FDR level alpha, and selects uniform-shrinkage regularization eta in
   (0.0, 0.15, 0.35, 0.60, 0.85, 1.0) via nested cross-validation strictly
   inside I_{-k} (tie-breaking toward the largest eta so pure nulls default
   cleanly to unweighted BH).
4. Normalizes assigned weights on each held-out fold k to exact mean 1.0
   without inspecting fold-k p-values, and applies Benjamini-Hochberg
   adjustment to the pooled weighted p-values. (Note: exact finite-sample FDR
   control in Ignatiadis & Huber 2021 §§2.3–2.4 requires tau-censored weight
   learning together with a testing rule that excludes raw p > tau under its
   independence assumptions, and asymptotic guarantees additionally assume
   data-independent folds and regularity conditions; this implementation uses
   covariate-stratified folds for balanced per-bin fold sizes and uncensored
   cross-fitted pooled weighted BH.)
"""
from __future__ import annotations

import math

import numpy as np

from ._identifiers import _validate_bool_mask, factor_ids
from ._special import t_sf_two_sided
from .inference import bh_adjust
from .scale import dispersion_unbiased_size_factors

_ETA_GRID: tuple[float, ...] = (0.0, 0.15, 0.35, 0.60, 0.85, 1.0)


def _validate_positive_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}.")
    return ival


def _count_bh_rejections(p_values: np.ndarray, alpha: float) -> int:
    """Count BH rejections on a 1D array of finite p-values in [0, 1]."""
    m = p_values.size
    if m == 0:
        return 0
    ps = np.sort(p_values)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    hits = np.flatnonzero(ps * (m / ranks) <= alpha)
    return int(hits[-1] + 1) if hits.size > 0 else 0


def _weighted_pvalues(p_vals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute weighted p-values with zero-weight hypotheses strictly unrejectable."""
    p_w = np.ones_like(p_vals, dtype=np.float64)
    pos = weights > 0.0
    if np.any(pos):
        with np.errstate(over="ignore", divide="ignore"):
            p_w[pos] = np.minimum(1.0, p_vals[pos] / weights[pos])
    return p_w


def _normalize_fold_weights(w_fold: np.ndarray) -> np.ndarray:
    """Normalize held-out fold weights to exact mean 1.0 (fallback to uniform if zero)."""
    if w_fold.size == 0:
        return w_fold
    w = np.maximum(w_fold, 0.0)
    mean_w = float(np.mean(w))
    if not np.isfinite(mean_w) or mean_w <= 0.0:
        return np.ones_like(w, dtype=np.float64)
    return w / mean_w


def _grenander_lcm_segments(p_bin: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(n) Grenander least concave majorant (PAVA) of the bin ECDF on [0, 1].

    Returns
    -------
    y0 : float
        Exact empirical point mass at ``t = 0`` (``F_tilde(0) = F_hat(0)``).
    dx : np.ndarray
        Strictly positive knot interval widths summing to 1.0.
    dy : np.ndarray
        Non-negative ECDF majorant increments on ``(0, 1]`` with ``y0 + sum(dy) == 1.0``.
    slopes : np.ndarray
        Non-increasing Grenander density heights ``dy / dx`` on each segment.
    """
    n = p_bin.size
    u, counts = np.unique(p_bin, return_counts=True)

    if u[0] == 0.0:
        c0 = float(counts[0])
        u_pos = u[1:]
        c_pos = counts[1:]
    else:
        c0 = 0.0
        u_pos = u
        c_pos = counts

    y0 = c0 / float(n)
    if u_pos.size == 0:
        return (
            y0,
            np.array([1.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
        )

    cum_counts = c0 + np.cumsum(c_pos, dtype=np.float64)
    xs_list = u_pos.tolist()
    ys_list = cum_counts.tolist()
    if xs_list[-1] < 1.0:
        xs_list.append(1.0)
        ys_list.append(float(n))

    # Stack-based upper concave hull starting at (0.0, c0) (exact O(k) PAVA for
    # non-increasing density on step intervals, exact majorant at t = 0 as well).
    hx = [0.0]
    hy = [c0]
    for xi, yi in zip(xs_list, ys_list):
        while len(hx) >= 2:
            dx1 = hx[-1] - hx[-2]
            dy1 = hy[-1] - hy[-2]
            dx2 = xi - hx[-1]
            dy2 = yi - hy[-1]
            # Pop middle vertex whenever new slope >= previous slope.
            if dy2 * dx1 >= dy1 * dx2:
                hx.pop()
                hy.pop()
            else:
                break
        hx.append(xi)
        hy.append(yi)

    hx_arr = np.asarray(hx, dtype=np.float64)
    hy_arr = np.asarray(hy, dtype=np.float64) / float(n)
    dx = np.diff(hx_arr)
    dy = np.diff(hy_arr)
    with np.errstate(over="ignore", divide="ignore"):
        slopes = dy / dx
    return y0, dx, dy, slopes


def _waterfill_grenander_weights(
    p_train: np.ndarray,
    bin_train: np.ndarray,
    n_bins: int,
    alpha: float,
) -> np.ndarray:
    """Solve the exact convex Grenander water-filling weight optimization.

    Maximizes sum_b pi_b F_tilde_b(t_b) subject to t_b in [0, 1] and
    sum_b pi_b t_b <= alpha * sum_b pi_b F_tilde_b(t_b), returning raw
    non-negative weights w_b = t_b / T* with sum_b pi_b w_b = 1.
    """
    n_train = p_train.size
    if n_train == 0 or n_bins < 2:
        return np.ones(n_bins, dtype=np.float64)

    counts_b = np.bincount(bin_train, minlength=n_bins).astype(np.float64)
    if np.any(counts_b <= 0.0):
        return np.ones(n_bins, dtype=np.float64)
    pi = counts_b / float(n_train)

    y0_bins = np.zeros(n_bins, dtype=np.float64)
    seg_b_list: list[np.ndarray] = []
    seg_dx_list: list[np.ndarray] = []
    seg_dg_list: list[np.ndarray] = []
    seg_feas_list: list[np.ndarray] = []
    seg_s_list: list[np.ndarray] = []

    for b in range(n_bins):
        pb = p_train[bin_train == b]
        y0_b, dx_b, dy_b, s_b = _grenander_lcm_segments(pb)
        y0_bins[b] = y0_b
        seg_b_list.append(np.full(dx_b.size, b, dtype=np.int64))
        seg_dx_list.append(dx_b)
        margin_b = alpha * dy_b - dx_b
        seg_dg_list.append(pi[b] * margin_b)
        seg_feas_list.append(margin_b >= 0.0)
        seg_s_list.append(s_b)

    seg_b = np.concatenate(seg_b_list)
    seg_dx = np.concatenate(seg_dx_list)
    seg_dg = np.concatenate(seg_dg_list)
    seg_feas = np.concatenate(seg_feas_list)
    seg_s = np.concatenate(seg_s_list)

    # Feasible segments (alpha * dy >= dx) strictly precede infeasible segments,
    # ordered by descending slope within each class (avoiding 1/alpha roundoff).
    order = np.lexsort((-seg_s, (~seg_feas).astype(np.int8)))
    seg_b = seg_b[order]
    seg_dx = seg_dx[order]
    seg_dg = seg_dg[order]
    seg_feas = seg_feas[order]
    seg_s = seg_s[order]

    R0 = float(np.dot(pi, y0_bins))
    if R0 <= 0.0 and not bool(seg_feas[0]):
        return np.ones(n_bins, dtype=np.float64)

    t_bin = np.zeros(n_bins, dtype=np.float64)
    # Exact budget margin g = sum pi_b * (alpha * F_tilde_b(t_b) - t_b) >= 0,
    # accumulated from per-segment signed margins to avoid cumulative cancellation.
    g = alpha * R0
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
        return np.ones(n_bins, dtype=np.float64)

    # Any bin that contributed point mass at p == 0 (y0_b > 0) requires strictly
    # positive weight under weighted BH (where w == 0 sets p_weighted = 1.0).
    if R0 > 0.0:
        zero_mass_unweighted = (y0_bins > 0.0) & (t_bin <= 0.0)
        if np.any(zero_mass_unweighted):
            t_bin[zero_mass_unweighted] = 1e-15 * T_star
            T_star = float(np.dot(pi, t_bin))

    w_raw = np.maximum(t_bin / T_star, 0.0)
    mean_w = float(np.dot(pi, w_raw))
    if not np.isfinite(mean_w) or mean_w <= 0.0:
        return np.ones(n_bins, dtype=np.float64)
    return w_raw / mean_w


def _assign_covariate_bins(
    cov_active: np.ndarray,
    n_bins: int | None,
    min_bin_size: int,
    n_folds: int,
) -> tuple[np.ndarray, int]:
    """Stratify active features into tie-preserving contiguous covariate quantile bins.

    Returns ``(bin_ids, actual_n_bins)`` where ``actual_n_bins < 2`` signals
    fallback to unweighted BH. Depends solely on ``cov_active`` (never p-values).
    """
    n_testable = cov_active.size
    min_required_total = 2 * max(min_bin_size, n_folds)
    if n_testable < min_required_total:
        return np.zeros(n_testable, dtype=np.int64), 1

    uvals, inv, ucounts = np.unique(cov_active, return_inverse=True, return_counts=True)
    if uvals.size < 2:
        return np.zeros(n_testable, dtype=np.int64), 1

    if n_bins is None:
        b_target = min(20, max(2, n_testable // min_bin_size))
    else:
        b_target = min(n_bins, max(1, n_testable // min_bin_size))
    if b_target < 2:
        return np.zeros(n_testable, dtype=np.int64), 1

    cum = np.cumsum(ucounts, dtype=np.float64)
    mid_frac = (cum - 0.5 * ucounts) / float(n_testable)
    raw_u_bins = np.minimum(b_target - 1, np.floor(mid_frac * b_target).astype(np.int64))
    _, compact_u_bins = np.unique(raw_u_bins, return_inverse=True)

    n_actual = int(compact_u_bins.max()) + 1
    if n_actual < 2:
        return np.zeros(n_testable, dtype=np.int64), 1

    # Merge any undersized bin (e.g. induced by heavy ties) into its smaller adjacent neighbor.
    min_eff_bin = max(n_folds, (min_bin_size + 1) // 2)
    bin_sizes = np.bincount(compact_u_bins, weights=ucounts, minlength=n_actual).astype(np.int64)
    u_bin_map = compact_u_bins.copy()

    while bin_sizes.size >= 2:
        smallest = int(np.argmin(bin_sizes))
        if bin_sizes[smallest] >= min_eff_bin:
            break
        if smallest == 0:
            target = 1
        elif smallest == bin_sizes.size - 1:
            target = smallest - 1
        else:
            target = smallest - 1 if bin_sizes[smallest - 1] <= bin_sizes[smallest + 1] else smallest + 1

        lo, hi = (smallest, target) if smallest < target else (target, smallest)
        u_bin_map[u_bin_map == hi] = lo
        u_bin_map[u_bin_map > hi] -= 1
        bin_sizes[lo] += bin_sizes[hi]
        bin_sizes = np.delete(bin_sizes, hi)

    n_actual = int(bin_sizes.size)
    if n_actual < 2:
        return np.zeros(n_testable, dtype=np.int64), 1

    bin_ids = u_bin_map[inv].astype(np.int64, copy=False)
    return bin_ids, n_actual


def _stratified_fold_partition(
    bin_ids: np.ndarray,
    n_bins: int,
    n_folds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically partition each covariate bin into ``n_folds`` balanced folds."""
    fold_ids = np.empty(bin_ids.size, dtype=np.int64)
    for b in range(n_bins):
        idx_b = np.flatnonzero(bin_ids == b)
        perm = rng.permutation(idx_b)
        offset = int(rng.integers(0, n_folds))
        fold_ids[perm] = (np.arange(perm.size, dtype=np.int64) + offset) % n_folds
    return fold_ids


def _select_eta_nested_cv(
    p_train: np.ndarray,
    bin_train: np.ndarray,
    inner_folds: np.ndarray,
    n_inner_folds: int,
    n_bins: int,
    alpha: float,
    pair_cache: dict[tuple[int, int], np.ndarray] | None = None,
    outer_fold_k: int | None = None,
    inner_fold_labels: list[int] | None = None,
) -> float:
    """Choose shrinkage eta strictly inside training folds I_{-k} via nested CV.

    Tie-breaks toward the largest eta achieving the maximum out-of-fold
    rejection count so pure nulls default cleanly to uniform weights (eta = 1.0).
    """
    n_train = p_train.size
    n_eta = len(_ETA_GRID)
    w_oof = np.empty((n_eta, n_train), dtype=np.float64)

    for j_idx in range(n_inner_folds):
        val_mask = inner_folds == j_idx
        if pair_cache is not None and outer_fold_k is not None and inner_fold_labels is not None:
            orig_j = inner_fold_labels[j_idx]
            key = (outer_fold_k, orig_j) if outer_fold_k < orig_j else (orig_j, outer_fold_k)
            w_raw_j = pair_cache.get(key)
            if w_raw_j is None:
                tr_mask = ~val_mask
                w_raw_j = _waterfill_grenander_weights(p_train[tr_mask], bin_train[tr_mask], n_bins, alpha)
                pair_cache[key] = w_raw_j
        else:
            tr_mask = ~val_mask
            w_raw_j = _waterfill_grenander_weights(p_train[tr_mask], bin_train[tr_mask], n_bins, alpha)

        bin_val = bin_train[val_mask]
        for e_idx, eta in enumerate(_ETA_GRID):
            if eta == 1.0:
                w_oof[e_idx, val_mask] = 1.0
            else:
                w_reg_j = (1.0 - eta) * w_raw_j + eta
                w_oof[e_idx, val_mask] = _normalize_fold_weights(w_reg_j[bin_val])

    best_eta = 1.0
    best_rej = -1
    # Iterate from eta = 1.0 down to 0.0 and require strictly more rejections
    # so ties always prefer the largest (most conservative) shrinkage eta.
    for e_idx in range(n_eta - 1, -1, -1):
        eta = _ETA_GRID[e_idx]
        p_w = _weighted_pvalues(p_train, w_oof[e_idx])
        rej = _count_bh_rejections(p_w, alpha)
        if rej > best_rej:
            best_rej = rej
            best_eta = eta

    return best_eta


def independent_abundance_covariate(
    counts: np.ndarray,
    size_factors: np.ndarray | None = None,
) -> np.ndarray:
    """Compute mean normalized abundance ``mean(Y / sf, axis=1)``.

    This feature-level summary is symmetric across sample columns (invariant to
    sample label permutations under exchangeability) and is a standard
    candidate covariate for ``ihw_adjust`` (Bourgon, Gentleman & Huber 2010),
    provided null p-values from the downstream test remain super-uniform
    conditional on abundance.

    Parameters
    ----------
    counts : np.ndarray
        2D matrix of shape ``(G, N)`` containing non-negative counts or intensities.
    size_factors : np.ndarray | None
        Optional 1D array of strictly positive finite sample size factors of length ``N``.
        When ``None``, uses ``dispersion_unbiased_size_factors(counts)``.
    """
    if np.ma.is_masked(counts):
        raise ValueError("counts contains masked entries.")
    Y = np.asarray(counts, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] == 0:
        raise ValueError(f"counts must be a 2D array with at least one sample, got shape {Y.shape}.")
    G, N = Y.shape

    if size_factors is not None:
        if np.ma.is_masked(size_factors):
            raise ValueError("size_factors contains masked entries.")
        sf = np.asarray(size_factors, dtype=np.float64)
        if sf.ndim != 1 or sf.shape[0] != N:
            raise ValueError(f"size_factors must be a 1D array of length N={N}, got shape {sf.shape}.")
        if not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
            raise ValueError("size_factors must be finite and strictly positive.")
    elif G > 0:
        sf = dispersion_unbiased_size_factors(Y)
    else:
        return np.empty(0, dtype=np.float64)

    if G == 0:
        return np.empty(0, dtype=np.float64)

    return np.mean(Y / sf[None, :], axis=1)


def ihw_adjust(
    p_values: np.ndarray,
    covariate: np.ndarray,
    *,
    alpha: float = 0.05,
    n_folds: int = 5,
    n_bins: int | None = None,
    min_bin_size: int = 150,
    testable: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Cross-Fitted Independent Hypothesis Weighting (Ignatiadis & Huber 2016, 2021).

    Parameters
    ----------
    p_values : np.ndarray
        Array of p-values in ``[0, 1]`` (``NaN`` positions are preserved).
    covariate : np.ndarray
        Independent hypothesis-level covariate of the same shape as ``p_values``.
    alpha : float, default=0.05
        Target FDR level in ``(0, 1)``.
    n_folds : int, default=5
        Number of cross-fitting folds (``>= 2``).
    n_bins : int | None, default=None
        Optional maximum number of covariate quantile bins (``>= 2``). Defaults
        to ``min(20, max(2, n_testable // min_bin_size))``.
    min_bin_size : int, default=150
        Target minimum bin size; falls back to unweighted BH when
        ``n_testable < 2 * min_bin_size`` or fewer than 2 valid bins exist.
    testable : np.ndarray | None, default=None
        Optional boolean (or binary ``{0, 1}``) mask matching ``p_values.shape``.
        Untestable entries receive ``q_ihw=nan``, ``weights=nan``,
        ``p_weighted=nan``, ``rejected=False``, ``bin_ids=-1``.
    seed : int, default=0
        Non-negative integer random seed for deterministic fold partitioning.

    Returns
    -------
    dict[str, object]
        Dictionary with keys ``q_ihw``, ``weights``, ``rejected``,
        ``p_weighted``, ``bin_ids``, ``n_bins``, ``alpha``, ``used_fallback``.
    """
    if np.ma.is_masked(p_values):
        raise ValueError("p_values contains masked entries; pass NaN or an explicit testable mask instead.")
    p = np.asarray(p_values, dtype=np.float64)
    if np.any(np.isinf(p)) or np.any(np.isfinite(p) & ((p < 0.0) | (p > 1.0))):
        raise ValueError("p_values must be in [0, 1] or NaN.")

    if np.ma.is_masked(covariate):
        raise ValueError("covariate contains masked entries; pass NaN for missing covariate values.")
    cov = np.asarray(covariate, dtype=np.float64)
    if cov.shape != p.shape:
        raise ValueError(f"covariate shape {cov.shape} must match p_values shape {p.shape}.")

    if isinstance(alpha, (bool, np.bool_)):
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}.")
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}.") from exc
    if not np.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha_f!r}.")

    n_folds_i = _validate_positive_int(n_folds, "n_folds", minimum=2)
    min_bin_i = _validate_positive_int(min_bin_size, "min_bin_size", minimum=1)
    n_bins_i = None if n_bins is None else _validate_positive_int(n_bins, "n_bins", minimum=2)
    seed_i = _validate_positive_int(seed, "seed", minimum=0)

    shape = p.shape
    p_flat = p.ravel()
    cov_flat = cov.ravel()
    active = np.isfinite(p_flat)

    if testable is not None:
        if np.ma.is_masked(testable):
            raise ValueError("testable contains masked entries.")
        raw_test = np.asarray(testable)
        if raw_test.shape != shape:
            raise ValueError(f"testable shape {raw_test.shape} must match p_values shape {shape}.")
        test_flat = _validate_bool_mask(raw_test, "testable", p_flat.size)
        active = active & test_flat

    n_testable = int(np.sum(active))
    q_out = np.full(p_flat.size, np.nan, dtype=np.float64)
    w_out = np.full(p_flat.size, np.nan, dtype=np.float64)
    pw_out = np.full(p_flat.size, np.nan, dtype=np.float64)
    bin_out = np.full(p_flat.size, -1, dtype=np.int64)

    if n_testable == 0:
        return {
            "q_ihw": q_out.reshape(shape),
            "weights": w_out.reshape(shape),
            "rejected": np.zeros(shape, dtype=bool),
            "p_weighted": pw_out.reshape(shape),
            "bin_ids": bin_out.reshape(shape),
            "n_bins": 0,
            "alpha": alpha_f,
            "used_fallback": True,
        }

    p_active = p_flat[active]
    cov_active = cov_flat[active].copy()
    finite_cov = np.isfinite(cov_active)

    def _fallback_result() -> dict[str, object]:
        w_out[active] = 1.0
        pw_out[active] = p_active
        q_out[active] = bh_adjust(p_active)
        bin_out[active] = 0
        q_shaped = q_out.reshape(shape)
        return {
            "q_ihw": q_shaped,
            "weights": w_out.reshape(shape),
            "rejected": np.isfinite(q_shaped) & (q_shaped <= alpha_f),
            "p_weighted": pw_out.reshape(shape),
            "bin_ids": bin_out.reshape(shape),
            "n_bins": 1,
            "alpha": alpha_f,
            "used_fallback": True,
        }

    if not np.any(finite_cov):
        return _fallback_result()
    if not np.all(finite_cov):
        cov_active[~finite_cov] = float(np.median(cov_active[finite_cov]))

    bin_active, actual_n_bins = _assign_covariate_bins(
        cov_active, n_bins=n_bins_i, min_bin_size=min_bin_i, n_folds=n_folds_i
    )
    if actual_n_bins < 2:
        return _fallback_result()

    rng = np.random.default_rng(seed_i)
    fold_ids = _stratified_fold_partition(bin_active, actual_n_bins, n_folds_i, rng)

    w_active = np.ones(n_testable, dtype=np.float64)
    pair_cache: dict[tuple[int, int], np.ndarray] = {}

    for k in range(n_folds_i):
        hold_mask = fold_ids == k
        train_mask = ~hold_mask
        p_train = p_active[train_mask]
        bin_train = bin_active[train_mask]

        if n_folds_i >= 3:
            other_folds = [j for j in range(n_folds_i) if j != k]
            fold_train_orig = fold_ids[train_mask]
            # Remap remaining outer fold labels into 0..(n_folds-2)
            inner_folds = np.where(fold_train_orig < k, fold_train_orig, fold_train_orig - 1)
            eta_k = _select_eta_nested_cv(
                p_train=p_train,
                bin_train=bin_train,
                inner_folds=inner_folds,
                n_inner_folds=n_folds_i - 1,
                n_bins=actual_n_bins,
                alpha=alpha_f,
                pair_cache=pair_cache,
                outer_fold_k=k,
                inner_fold_labels=other_folds,
            )
        else:
            # K == 2: split training fold I_{-k} into 2 inner bin-stratified folds
            counts_tr = np.bincount(bin_train, minlength=actual_n_bins)
            if np.any(counts_tr < 2):
                eta_k = 1.0
            else:
                sub_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
                inner_folds = _stratified_fold_partition(bin_train, actual_n_bins, 2, sub_rng)
                eta_k = _select_eta_nested_cv(
                    p_train=p_train,
                    bin_train=bin_train,
                    inner_folds=inner_folds,
                    n_inner_folds=2,
                    n_bins=actual_n_bins,
                    alpha=alpha_f,
                )

        if eta_k == 1.0:
            w_active[hold_mask] = 1.0
        else:
            w_raw_k = _waterfill_grenander_weights(p_train, bin_train, actual_n_bins, alpha_f)
            w_reg_k = (1.0 - eta_k) * w_raw_k + eta_k
            w_active[hold_mask] = _normalize_fold_weights(w_reg_k[bin_active[hold_mask]])

    p_w_active = _weighted_pvalues(p_active, w_active)
    q_active = bh_adjust(p_w_active)

    w_out[active] = w_active
    pw_out[active] = p_w_active
    q_out[active] = q_active
    bin_out[active] = bin_active

    q_shaped = q_out.reshape(shape)
    return {
        "q_ihw": q_shaped,
        "weights": w_out.reshape(shape),
        "rejected": np.isfinite(q_shaped) & (q_shaped <= alpha_f),
        "p_weighted": pw_out.reshape(shape),
        "bin_ids": bin_out.reshape(shape),
        "n_bins": actual_n_bins,
        "alpha": alpha_f,
        "used_fallback": False,
    }


# ---------------------------------------------------------------------------
# 5-Fold Canonical-Rank NP-lfdr-BH & OrthoMulti v2.1 (Zero SciPy)
# ---------------------------------------------------------------------------

_NP_K_KNOTS: int = 28
_OM_BETA_RADIUS: float = 2.5
_LOG_PI: float = math.log(math.pi)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_LN2: float = math.log(2.0)
_INV_LN2: float = 1.0 / _LN2
_INV_LN2_SQ: float = _INV_LN2 * _INV_LN2


def _smoothstep(x: float) -> float:
    xc = min(1.0, max(0.0, float(x)))
    return xc * xc * (3.0 - 2.0 * xc)


def _splitmix64_vec(indices: np.ndarray, seed: int = 42) -> np.ndarray:
    """Vectorized 64-bit SplitMix64 hash matching ICEMAN's splitmix64_next_c."""
    with np.errstate(over="ignore"):
        z = np.asarray(indices, dtype=np.uint64) + np.uint64(seed)
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _student_t_log_norm(df: np.ndarray) -> np.ndarray:
    """Cancellation-free log normalizing constant of Student-t PDF for df in (0, inf]."""
    df_a = np.asarray(df, dtype=np.float64)
    out = np.empty_like(df_a, dtype=np.float64)
    large = (~np.isfinite(df_a)) | (df_a > 1e4)
    if np.any(large):
        d_l = df_a[large]
        inv_d = np.where(np.isfinite(d_l), 1.0 / np.maximum(d_l, 1.0), 0.0)
        # Asymptotic expansion of lgamma((d+1)/2) - lgamma(d/2) - 0.5*log(pi*d)
        out[large] = -_HALF_LOG_2PI - 0.25 * inv_d + (1.0 / 24.0) * (inv_d ** 3)
    if np.any(~large):
        d_s = df_a[~large].ravel()
        res_s = np.empty(d_s.size, dtype=np.float64)
        for i in range(d_s.size):
            dv = float(d_s[i])
            res_s[i] = math.lgamma(0.5 * (dv + 1.0)) - math.lgamma(0.5 * dv) - 0.5 * (math.log(dv) + _LOG_PI)
        out[~large] = res_s.reshape(df_a[~large].shape)
    return out


def _student_t_pdf(x: np.ndarray, df: np.ndarray, log_c: np.ndarray) -> np.ndarray:
    """Vectorized Student-t PDF handling arbitrarily large or infinite df."""
    x_a = np.asarray(x, dtype=np.float64)
    df_a = np.asarray(df, dtype=np.float64)
    x2 = x_a * x_a
    huge = (~np.isfinite(df_a)) | (df_a > 1e12)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_kern = np.where(
            huge,
            -0.5 * x2,
            -0.5 * (df_a + 1.0) * np.log1p(np.where(huge, 0.0, x2 / np.maximum(df_a, 1e-30))),
        )
        return np.exp(np.maximum(log_c + log_kern, -745.0))


def _t_isf_scalar(q: float, df: float) -> float:
    """Inverse upper-tail Student-t quantile P(T_df >= x) = q for q in (0, 0.5)."""
    target_two = 2.0 * float(q)
    lo = 0.0
    hi = 1.0
    while float(t_sf_two_sided(hi, df)) > target_two and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(t_sf_two_sided(mid, df)) > target_two:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _np_halfnormal_density(
    x: np.ndarray,
    df: np.ndarray,
    scale0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 12-component half-normal-convolved Student-t mixture densities + null PDF.

    Six physical scales sigma_j = 2^j * scale0 (j = 0..5) for positive shifts
    (indices 0..5) and negative shifts (indices 6..11), matching ICEMAN's `np_density`.
    """
    x_b, df_b, sc_b = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(df, dtype=np.float64),
        np.asarray(scale0, dtype=np.float64),
    )
    log_c = _student_t_log_norm(df_b)
    f0 = _student_t_pdf(x_b, df_b, log_c)

    # Geometric scales 2^0 .. 2^5 along trailing axis
    mults = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float64)
    sc = sc_b[..., None] * mults
    h = 1.0 + sc * sc
    s = np.sqrt(h)
    x_e = x_b[..., None]
    df_e = df_b[..., None]
    log_c_e = log_c[..., None]

    base = (2.0 / s) * _student_t_pdf(x_e / s, df_e, log_c_e)
    huge_df = (~np.isfinite(df_e)) | (df_e > 1e12)
    with np.errstate(over="ignore", invalid="ignore"):
        ratio = np.where(
            huge_df,
            1.0 / h,
            (df_e + 1.0) / np.maximum(df_e * h + x_e * x_e, 1e-300),
        )
        arg = sc * x_e * np.sqrt(np.maximum(ratio, 0.0))
    p_tail = 0.5 * np.asarray(t_sf_two_sided(arg, df_e + 1.0), dtype=np.float64)
    p_pos = np.where(arg >= 0.0, 1.0 - p_tail, p_tail)

    f_pos = base * p_pos
    f_neg = base * (1.0 - p_pos)
    f12 = np.concatenate([f_pos, f_neg], axis=-1)
    return f0, f12


def _project_box_simplex_mean1(
    raw_w: np.ndarray,
    lo: float,
    hi: float,
) -> np.ndarray:
    """Project positive weights onto [lo, hi] with exact mean 1.0 (multiplicative bisection)."""
    w = np.asarray(raw_w, dtype=np.float64).ravel()
    n = w.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    fin_pos = np.isfinite(w) & (w > 0.0)
    if not np.any(fin_pos):
        return np.ones(n, dtype=np.float64)
    vp = np.where(np.isfinite(w) & (w > 1e-15), w, 1e-15)
    max_v = max(float(np.max(vp)), 1e-15)
    min_v = max(float(np.min(vp)), 1e-15)
    c_lo = float(lo) / max_v
    c_hi = float(hi) / min_v
    for _ in range(80):
        cm = 0.5 * (c_lo + c_hi)
        if cm <= c_lo or cm >= c_hi:
            break
        if float(np.mean(np.clip(cm * vp, lo, hi))) < 1.0:
            c_lo = cm
        else:
            c_hi = cm
    cf = 0.5 * (c_lo + c_hi)
    return np.clip(cf * vp, lo, hi)


def _solve_sym_linear(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Solve small SPD / symmetric linear system A x = b with safe fallback."""
    A_sym = 0.5 * (A + A.T)
    try:
        x = np.linalg.solve(A_sym, b)
        if np.all(np.isfinite(x)):
            return x
    except np.linalg.LinAlgError:
        pass
    try:
        evals, evecs = np.linalg.eigh(A_sym)
        tol = 1e-12 * max(float(np.max(np.abs(evals))), 1.0)
        inv_e = np.where(np.abs(evals) > tol, 1.0 / evals, 0.0)
        x = evecs @ (inv_e * (evecs.T @ b))
        return x if np.all(np.isfinite(x)) else None
    except np.linalg.LinAlgError:
        return None


def _canonical_design_decomp(
    X: np.ndarray,
    contrast: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray] | None:
    """Strictly GL(F)-invariant canonical decomposition of (X, contrast).

    Column-norm pre-scaling ensures exact invariance under arbitrary diagonal
    column rescalings X -> X D (and general invertible basis transforms X -> X M,
    c -> M^T c). Returns ``(X_0, p_null, v_c, u_c)`` where:
      - ``u_c`` (N,) is the unit target contrast vector in col(X),
      - ``v_c`` (N,) = w_c / ||w_c||^2 satisfies X^T v_c = c / ||w_c||^2,
      - ``X_0`` (N, p_null) is an orthonormal basis of col(X) cap u_c^perp.
    Returns ``None`` if the contrast is zero, non-estimable, or rank < 1.
    """
    X_a = np.asarray(X, dtype=np.float64)
    c_a = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if X_a.ndim != 2 or c_a.shape[0] != X_a.shape[1]:
        return None
    N, F = X_a.shape
    if N < 3 or F < 1 or (not np.all(np.isfinite(X_a))) or (not np.all(np.isfinite(c_a))):
        return None

    # Pre-scale nonzero columns of X to unit L2 norm for exact GL(F) column-scaling invariance
    col_norms = np.linalg.norm(X_a, axis=0)
    nz = col_norms > 0.0
    if not np.any(nz):
        return None
    # If contrast puts nonzero weight on an identically zero column, it is non-estimable
    if np.any((~nz) & (np.abs(c_a) > 0.0)):
        return None
    X_sc = X_a[:, nz] / col_norms[nz][None, :]
    c_sc = c_a[nz] / col_norms[nz]
    c_sc_norm = float(np.linalg.norm(c_sc))
    if not (c_sc_norm > 1e-15):
        return None

    U, s, Vt = np.linalg.svd(X_sc, full_matrices=False)
    if s.size == 0 or not (s[0] > 1e-12):
        return None
    r_eff = int(np.count_nonzero(s > 1e-10 * float(s[0])))
    if r_eff < 1 or (N - r_eff) < 1:
        return None

    Q_X = U[:, :r_eff]
    sr = s[:r_eff]
    Vr = Vt[:r_eff, :]  # (r_eff, F_nz)

    # Check estimability: c_sc must lie in row(X_sc) = col(Vr^T)
    proj_c = Vr.T @ (Vr @ c_sc)
    if float(np.linalg.norm(proj_c - c_sc)) > 1e-7 * c_sc_norm:
        return None

    # Unique Riesz representer w_c in col(X) satisfying X^T w_c = c
    z_r = (Vr @ c_sc) / sr
    w_c = Q_X @ z_r
    wc_n2 = float(np.dot(w_c, w_c))
    if not (wc_n2 > 1e-24):
        return None
    wc_norm = math.sqrt(wc_n2)
    v_c = w_c / wc_n2
    u_c = w_c / wc_norm

    p_null = r_eff - 1
    if p_null <= 0:
        return np.zeros((N, 0), dtype=np.float64), 0, v_c, u_c

    # Orthonormal basis X_0 of col(X) cap u_c^perp via orthogonal complement of z_u in R^{r_eff}
    z_u = z_r / wc_norm  # unit vector in Q_X coordinates representing u_c
    # Compute Householder reflection mapping z_u -> e_0 (exact O(r^2), zero rank loss)
    sign_0 = 1.0 if z_u[0] >= 0.0 else -1.0
    hv = z_u.copy()
    hv[0] += sign_0
    hv_n2 = float(np.dot(hv, hv))
    if hv_n2 > 1e-30:
        # Columns 1..r_eff-1 of H = I - 2 hv hv^T / hv_n2 are an exact orthonormal basis of z_u^perp
        E_rem = np.eye(r_eff, dtype=np.float64)[:, 1:]
        B_null = E_rem - (2.0 / hv_n2) * np.outer(hv, hv @ E_rem)
        X_0 = Q_X @ B_null
    else:
        X_0 = Q_X[:, 1:]
    return np.ascontiguousarray(X_0, dtype=np.float64), p_null, v_c, u_c


def _om_push_vec(Q_cols: list[np.ndarray], vec: np.ndarray, tol: float = 1e-9) -> bool:
    """Two-pass Modified Gram-Schmidt push into orthonormal column list."""
    x = np.array(vec, dtype=np.float64, copy=True)
    for _ in range(2):
        for u in Q_cols:
            x -= float(np.dot(u, x)) * u
    nrm = float(np.linalg.norm(x))
    if nrm < tol:
        return False
    Q_cols.append(x / nrm)
    return True


def _om_basis(
    N: int,
    p_null: int,
    X_0: np.ndarray,
    v_c: np.ndarray,
) -> tuple[np.ndarray, int, int, bool]:
    """Exact ICEMAN Wave 14 canonical off-target subspace decomposition.

    Identifies crossed nuisance directions from within-target-arm row differences
    of ``X_0`` (strictly basis-independent since ``X_0 (a - b) = Pi_0 (e_i - e_j)``),
    then:
      - For ``>= 4`` conditions (``p_null - z > 1``): restricts support strictly
        to target-disjoint off-target samples ``|v_c| <= tol`` (``ortho_overlap=False``).
      - For ``3`` conditions (``p_null - z == 1``): retains overlapping support
        and appends the normalized target direction ``u_c`` as the final column
        for third-cumulant decoupling (``ortho_overlap=True``).
    Returns ``(Q_mat [N x d], z_nuis, r_aux, ortho_overlap)``.
    """
    v_norm = float(np.linalg.norm(v_c))
    if p_null < 2 or not (v_norm > 0.0):
        return np.zeros((N, 0), dtype=np.float64), 0, 0, False

    tol_v = 1e-8 * v_norm
    Q_nuis: list[np.ndarray] = [np.full(N, 1.0 / math.sqrt(float(N)), dtype=np.float64)]
    span_coef: list[np.ndarray] = []
    first_arm = [-1, -1]

    for i in range(N):
        if len(Q_nuis) >= p_null:
            break
        if abs(float(v_c[i])) > tol_v:
            arm = 1 if v_c[i] > 0.0 else 0
            if first_arm[arm] < 0:
                first_arm[arm] = i
                continue
            diff_coef = X_0[i] - X_0[first_arm[arm]]
            if float(np.linalg.norm(diff_coef)) <= 1e-9:
                continue
            if not _om_push_vec(span_coef, diff_coef, tol=1e-9):
                continue
            # Pi_0 (e_i - e_{first}) = X_0 @ (X_0[i] - X_0[first]): basis-independent!
            x_vec = X_0 @ diff_coef
            _om_push_vec(Q_nuis, x_vec, tol=1e-9)

    z_raw = len(Q_nuis)
    if z_raw >= p_null:
        return np.zeros((N, 0), dtype=np.float64), 0, 0, False

    disjoint = (p_null - z_raw) > 1
    off_mask = np.abs(v_c) <= tol_v
    if disjoint and int(np.sum(off_mask)) < 2:
        return np.zeros((N, 0), dtype=np.float64), 0, 0, False

    Q_final: list[np.ndarray] = []
    # First push nuisance columns (restricted to off-target samples if disjoint)
    for col in Q_nuis:
        vec = np.where(off_mask, col, 0.0) if disjoint else col
        _om_push_vec(Q_final, vec, tol=1e-9)
    nz = len(Q_final)

    # Then push X_0 columns (restricted to off-target samples if disjoint)
    for k in range(p_null):
        col = X_0[:, k]
        vec = np.where(off_mask, col, 0.0) if disjoint else col
        _om_push_vec(Q_final, vec, tol=1e-9)

    d_tot = len(Q_final)
    ortho_overlap = not disjoint
    if d_tot <= nz or d_tot > p_null:
        return np.zeros((N, 0), dtype=np.float64), 0, 0, False

    r_aux = d_tot - nz
    if ortho_overlap:
        Q_final.append(v_c / v_norm)
    Q_mat = np.column_stack(Q_final)
    return np.ascontiguousarray(Q_mat, dtype=np.float64), nz, r_aux, ortho_overlap


def _nb_log2_skew(
    mu: np.ndarray,
    phi: np.ndarray,
    s: np.ndarray,
    c0: float = 0.5,
) -> np.ndarray:
    """Dimensionless standardized third cumulant of log2(Y / s + c0) for Y ~ NB(mu, phi)."""
    mu_a, phi_a, s_a = np.broadcast_arrays(
        np.maximum(np.asarray(mu, dtype=np.float64), 1e-12),
        np.maximum(np.asarray(phi, dtype=np.float64), 1e-6),
        np.maximum(np.asarray(s, dtype=np.float64), 1e-12),
    )

    a = mu_a / s_a
    ex = a + c0
    v_x = a / s_a + phi_a * a * a
    mu3_x = (a / (s_a * s_a)) * (1.0 + 3.0 * phi_a * mu_a + 2.0 * (phi_a * mu_a) ** 2)
    cv_x = np.sqrt(np.maximum(v_x, 0.0)) / ex
    sk_out = np.clip(mu3_x / np.maximum(v_x ** 1.5, 1e-30) - 3.0 * cv_x, -4.0, 4.0)

    small = mu_a <= 25.0
    if np.any(small):
        ms = mu_a[small]
        ps = phi_a[small]
        ss = s_a[small]
        rs = 1.0 / ps
        qs = (ps * ms) / (1.0 + ps * ms)
        pk = np.exp(np.maximum(-rs * np.log1p(ps * ms), -700.0))
        y_ref = np.log2(ms / ss + c0)
        dy0 = math.log2(c0) - y_ref
        sum_p = pk.copy()
        m1 = pk * dy0
        m2 = pk * (dy0 * dy0)
        m3 = pk * (dy0 * dy0 * dy0)
        for k in range(1, 161):
            pk = pk * ((rs + (k - 1.0)) / float(k)) * qs
            dy = np.log2(float(k) / ss + c0) - y_ref
            sum_p += pk
            m1 += pk * dy
            dy2 = dy * dy
            m2 += pk * dy2
            m3 += pk * (dy2 * dy)
        inv_sp = 1.0 / np.maximum(sum_p, 1e-300)
        e1 = m1 * inv_sp
        e2 = np.maximum(m2 * inv_sp - e1 * e1, 1e-18)
        e3 = m3 * inv_sp - 3.0 * e1 * (m2 * inv_sp) + 2.0 * (e1 ** 3)
        sk_out[small] = np.clip(e3 / (e2 ** 1.5), -4.0, 4.0)
    return sk_out


def _interp_1d_clamped(x: np.ndarray, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Clamped piecewise-linear 1-D interpolation matching ICEMAN's interp_1d_clamped_c."""
    if bx.size <= 1:
        return np.full_like(x, float(by[0]), dtype=np.float64)
    return np.interp(x, bx, by, left=float(by[0]), right=float(by[-1]))


def _compute_blind_count_stats(
    counts: np.ndarray,
    log_offset: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Strictly label-blind, S_N-invariant count summaries for NP-lfdr-BH and OrthoMulti.

    Never inspects the design matrix X or any contrast vector.
    """
    Y = np.asarray(counts, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] < 2:
        raise ValueError(f"counts must be a 2-D array with N >= 2 samples, got shape {Y.shape}.")
    G, N = Y.shape

    off_row_ok = np.ones(G, dtype=bool)
    if log_offset is not None:
        off = np.asarray(log_offset, dtype=np.float64)
        if off.ndim == 1 and off.shape == (N,):
            if not np.all(np.isfinite(off)):
                off_row_ok[:] = False
            off_safe = np.where(np.isfinite(off), off, 0.0)
            off_c = off_safe - float(np.mean(off_safe))
            s_mat = np.broadcast_to(np.exp(np.clip(off_c, -20.0, 20.0))[None, :], (G, N))
        elif off.ndim == 2 and off.shape == (G, N):
            off_row_ok = np.all(np.isfinite(off), axis=1)
            off_safe = np.where(off_row_ok[:, None], off, 0.0)
            off_c = off_safe - np.mean(off_safe, axis=1, keepdims=True)
            s_mat = np.exp(np.clip(off_c, -20.0, 20.0))
        else:
            raise ValueError(f"log_offset must have shape ({N},) or ({G}, {N}), got {off.shape}.")
    elif size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf.shape != (N,) or (not np.all(np.isfinite(sf))) or np.any(sf <= 0.0):
            raise ValueError("size_factors must be finite, strictly positive, and length N.")
        log_sf = np.log(sf)
        log_sf -= float(np.mean(log_sf))
        s_mat = np.broadcast_to(np.exp(np.clip(log_sf, -20.0, 20.0))[None, :], (G, N))
    else:
        sf = dispersion_unbiased_size_factors(Y)
        log_sf = np.log(sf)
        log_sf -= float(np.mean(log_sf))
        s_mat = np.broadcast_to(np.exp(np.clip(log_sf, -20.0, 20.0))[None, :], (G, N))

    row_ok = np.all(np.isfinite(Y) & (Y >= 0.0), axis=1) & off_row_ok
    if valid_mask is not None:
        row_ok = row_ok & np.asarray(valid_mask, dtype=bool).reshape(-1)

    Y_safe = np.where(row_ok[:, None], Y, 0.0)
    a_norm = Y_safe / s_mat
    y_log2 = np.log2(a_norm + 0.5)

    # Sort each gene's samples before reductions for strict S_N floating-point invariance!
    y_sorted = np.sort(y_log2, axis=1)
    a_sorted = np.sort(a_norm, axis=1)
    mean_y = np.mean(y_sorted, axis=1)
    mean_a = np.mean(a_sorted, axis=1)
    zero_frac = np.mean(Y_safe == 0.0, axis=1)
    log_mean_a = np.log1p(np.maximum(mean_a, 0.0))

    # Sample variance of log2(a + 0.5) (sorted squared deviations for S_N invariance)
    sq_dev = np.sort((y_sorted - mean_y[:, None]) ** 2, axis=1)
    var_y = np.sum(sq_dev, axis=1) / float(max(N - 1, 1))

    # Sample-specific technical (Poisson) variance in log2 units: (a_g / s_j) / ((a_g + 0.5)^2 ln(2)^2)
    denom_v = ((mean_a + 0.5) ** 2) * (_LN2 * _LN2)
    v_tech_mat = (mean_a[:, None] / s_mat) / np.maximum(denom_v[:, None], 1e-12)
    v_tech_mean = np.mean(np.sort(v_tech_mat, axis=1), axis=1)

    # Abundance-binned 30th-percentile blind biological variance prior tau0 (matches ice_blind_c)
    elig = row_ok & (mean_a > 0.0) & np.isfinite(var_y) & np.isfinite(mean_y)
    n_el = int(np.sum(elig))
    tau0 = np.full(G, 0.05, dtype=np.float64)
    if n_el >= 15:
        el_idx = np.flatnonzero(elig)
        ex_v = np.maximum(var_y[el_idx] - v_tech_mean[el_idx], 0.0005)
        mx_v = mean_y[el_idx]
        # Quantized sort for S_N/S_G invariance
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
        # Ensure strictly non-decreasing bx for np.interp
        tau0 = np.clip(_interp_1d_clamped(mean_y, bx, by), 0.0005, 4.0)
    elif n_el >= 1:
        ex_v = np.maximum(var_y[elig] - v_tech_mean[elig], 0.0005)
        tau0 = np.full(G, float(np.clip(np.quantile(ex_v, 0.30), 0.0005, 4.0)), dtype=np.float64)

    # Label-blind standard error proxy (4 / N two-arm scale factor)
    blind_se = np.sqrt(np.maximum((tau0 + v_tech_mean) * (4.0 / float(max(N, 2))), 1e-10))
    if n_el >= 1:
        med_se = float(np.median(blind_se[elig]))
    else:
        med_se = 0.30
    med_se = max(med_se, 1e-6)
    blind_se = np.clip(blind_se, 0.05 * med_se, 15.0 * med_se)

    # High-dispersion clinical conservatism weight (strictly blind, smooth in [0, 1])
    well_expr = elig & (zero_frac <= 0.25) & (mean_a >= 10.0)
    if int(np.sum(well_expr)) < 20:
        well_expr = elig
    if int(np.sum(well_expr)) >= 10:
        q25_var = float(np.quantile(var_y[well_expr], 0.25))
    else:
        q25_var = 0.20
    # Smoothly transition to high-dispersion clinical guard above log2 variance 0.25..0.55
    high_disp = _smoothstep((q25_var - 0.25) / 0.30)

    cov_base = np.column_stack([mean_y, zero_frac, zero_frac * zero_frac, log_mean_a])
    cov_base = np.where(row_ok[:, None], cov_base, np.nan)
    return {
        "y_log2": y_log2,
        "s_mat": s_mat,
        "mean_a": mean_a,
        "tau0": tau0,
        "v_tech_mat": v_tech_mat,
        "v_tech_mean": v_tech_mean,
        "blind_se": np.where(row_ok, blind_se, np.nan),
        "cov_base": cov_base,
        "high_disp": high_disp,
        "row_ok": row_ok,
    }


def compute_ortho_multi_features(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    log_offset: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    ortho_multi: str = "auto",
    valid_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute OrthoMulti v2.1 auxiliary off-target contrast features for NB-GLM counts.

    Implements all ICEMAN Wave 14 safeguards:
      1. Exact ``0.0``-ULP no-op on 2-group contrasts (``p_null < 2``) and 2-group +
         nuisance designs (``r_aux == 0``), and when ``ortho_multi == "off"``.
      2. Target-disjoint off-target support for ``>= 4`` conditions (zero target
         samples enter the auxiliary vector ``U`` or its variance estimate).
      3. Scale-invariant NB ``log2`` third-cumulant Heckman decoupling and strictly
         off-target residual variance for ``3``-condition overlapping designs.
      4. Crossed-cluster straddling guard so paired/repeated donors cannot leak
         shared random intercepts between target and off-target samples.
      5. Exact ``GL(P)`` column-scaling invariance and ``S_N`` / ``S_G`` permutation
         invariance.
    """
    if not isinstance(ortho_multi, str) or ortho_multi not in ("off", "auto", "on"):
        raise ValueError(f"ortho_multi must be 'off', 'auto', or 'on', got {ortho_multi!r}.")

    blind = _compute_blind_count_stats(
        counts,
        log_offset=log_offset,
        size_factors=size_factors,
        valid_mask=valid_mask,
    )
    Y = np.asarray(counts, dtype=np.float64)
    G, N = Y.shape

    decomp = _canonical_design_decomp(X, contrast)
    p_null = 0 if decomp is None else int(decomp[1])

    inactive = {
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

    # Active sample indices for GLS projection
    if ortho_overlap:
        act_idx = np.arange(N, dtype=np.int64)
    else:
        act_idx = np.flatnonzero(off_mask)
    m = int(act_idx.size)

    # Build nuisance + auxiliary design columns on active samples
    D_nuis_list: list[np.ndarray] = [Q_mat[act_idx, k].copy() for k in range(z_base)]
    D_aux_raw = [Q_mat[act_idx, z_base + k].copy() for k in range(r_aux)]
    d_target_raw = Q_mat[act_idx, z_base + r_aux].copy() if ortho_overlap else None

    # Crossed-cluster straddling guard: if any cluster appears in BOTH target and off-target,
    # add its indicator (orthogonalized against D_nuis) so shared donor intercepts cancel out.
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
                # Re-orthonormalize current nuisance first
                Q_n_work: list[np.ndarray] = []
                for col in D_nuis_list:
                    _om_push_vec(Q_n_work, col, tol=1e-9)
                for cid in straddle:
                    ind = (cl_codes[act_idx] == cid).astype(np.float64)
                    _om_push_vec(Q_n_work, ind, tol=1e-9)
                D_nuis_list = Q_n_work
                # Verify auxiliary space still has nonzero component orthogonal to augmented nuisance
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
                # Nested clusters in off-target: collapse if multiple identical-design reps per cluster
                cl_act = cl_codes[act_idx]
                _, cl_inv_act = np.unique(cl_act, return_inverse=True)
                n_cl_act = int(np.max(cl_inv_act)) + 1 if cl_inv_act.size else 0
                if 2 <= n_cl_act < m:
                    # Check if Q_mat rows are constant within each off-target cluster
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

    y_log2 = np.asarray(blind["y_log2"], dtype=np.float64)
    s_mat = np.asarray(blind["s_mat"], dtype=np.float64)
    mean_a = np.asarray(blind["mean_a"], dtype=np.float64)
    tau0 = np.asarray(blind["tau0"], dtype=np.float64)
    v_tech_mat = np.asarray(blind["v_tech_mat"], dtype=np.float64)
    row_ok = np.asarray(blind["row_ok"], dtype=bool)

    y_act = y_log2[:, act_idx]
    v_tech_act = v_tech_mat[:, act_idx]
    D_nuis_mat = np.column_stack(D_nuis_list) if z_eff > 0 else np.zeros((m, 0), dtype=np.float64)
    D_aux_mat = np.column_stack(D_aux_raw)  # (m, r_aux)

    if collapse_clusters and cl_inv_act is not None:
        # Collapse nested off-target technical replicates to cluster means (exact cluster effective N)
        cl_counts = np.bincount(cl_inv_act, minlength=n_cl_act).astype(np.float64)
        y_cl = np.zeros((G, n_cl_act), dtype=np.float64)
        vt_cl = np.zeros((G, n_cl_act), dtype=np.float64)
        Dn_cl = np.zeros((n_cl_act, z_eff), dtype=np.float64)
        Da_cl = np.zeros((n_cl_act, r_aux), dtype=np.float64)
        for c_i in range(n_cl_act):
            msk_c = cl_inv_act == c_i
            y_cl[:, c_i] = np.mean(np.sort(y_act[:, msk_c], axis=1), axis=1)
            vt_cl[:, c_i] = np.mean(np.sort(v_tech_act[:, msk_c], axis=1), axis=1) / cl_counts[c_i]
            if z_eff > 0:
                Dn_cl[c_i] = D_nuis_mat[msk_c][0]
            Da_cl[c_i] = D_aux_mat[msk_c][0]
        y_act = y_cl
        v_tech_act = vt_cl
        D_nuis_mat = Dn_cl
        D_aux_mat = Da_cl
        m = n_cl_act

    # Total diagonal variance per (gene, active_sample): k2 = tau0 + v_tech
    k2_mat = np.maximum(tau0[:, None] + v_tech_act, 1e-8)
    w_inv = 1.0 / k2_mat  # (G, m) diagonal precision

    U_out = np.zeros((G, r_aux), dtype=np.float64)
    om_valid = np.zeros(G, dtype=bool)

    if ortho_overlap:
        assert d_target_raw is not None
        # Estimate gene-level blind NB dispersion phi0 from tau0 (in natural-log^2 units)
        phi0 = np.clip(tau0 * (_LN2 * _LN2), 1e-4, 10.0)
        mu_act = mean_a[:, None] * s_mat[:, act_idx]
        skew_mat = _nb_log2_skew(mu_act, phi0[:, None], s_mat[:, act_idx], c0=0.5)  # (G, m)
        eig_mat = np.sqrt(k2_mat)  # (G, m)

        # Off-target-only residual variance (strictly on |v_c| <= tol so target arms cannot couple!)
        off_pos = np.flatnonzero(off_mask)
        n_off = int(off_pos.size)
        # Orthonormal basis of nuisance restricted to off-target samples (reduces to 1_off when z==1)
        Q_off_n: list[np.ndarray] = []
        for k in range(z_eff):
            _om_push_vec(Q_off_n, D_nuis_mat[off_pos, k], tol=1e-9)
        z_off = len(Q_off_n)
        Q_off_mat = np.column_stack(Q_off_n) if z_off > 0 else np.zeros((n_off, 0), dtype=np.float64)
        df_off = float(max(0, n_off - z_off))

        # Vectorized within-gene GLS Gram-Schmidt in diag(w_inv) metric:
        # Columns: [D_nuis (z_eff), D_aux (1), d_target (1)]
        d_all = z_eff + 2
        D_base = np.column_stack([D_nuis_mat, D_aux_mat[:, 0], d_target_raw])  # (m, d_all)
        D_g = np.broadcast_to(D_base[None, :, :], (G, m, d_all)).copy()
        F_g = D_g * w_inv[:, :, None]

        ok_g = row_ok.copy()
        for j in range(d_all):
            # Orthogonalize column j against k < j (target col j=d_all-1 orthogonalizes against all 0..z_eff!)
            k_end = j
            for k in range(k_end):
                h_jk = np.sum(D_g[:, :, j] * F_g[:, :, k], axis=1)  # (G,)
                D_g[:, :, j] -= h_jk[:, None] * D_g[:, :, k]
                F_g[:, :, j] -= h_jk[:, None] * F_g[:, :, k]
            nrm2 = np.sum(D_g[:, :, j] * F_g[:, :, j], axis=1)
            ok_g &= np.isfinite(nrm2) & (nrm2 > 1e-18)
            inv_nrm = np.where(ok_g, 1.0 / np.sqrt(np.maximum(nrm2, 1e-30)), 0.0)
            D_g[:, :, j] *= inv_nrm[:, None]
            F_g[:, :, j] *= inv_nrm[:, None]

        f_aux = F_g[:, :, z_eff]      # (G, m)
        a_tgt = F_g[:, :, z_eff + 1]  # (G, m)

        # Scale-invariant standardized third-cumulant coupling gam_g = Cov(T^2, U)
        wc = a_tgt * eig_mat
        wf = f_aux * eig_mat
        nc = np.sum(wc * wc, axis=1)
        nf = np.sum(wf * wf, axis=1)
        ok_g &= (nc > 1e-24) & (nf > 1e-24)
        gam_num = np.sum((wc * wc) * skew_mat * wf, axis=1)
        gam = np.where(ok_g, gam_num / np.maximum(nc * np.sqrt(np.maximum(nf, 1e-30)), 1e-30), 0.0)

        # Strictly off-target residual SS (invariant to off-target sample order)
        y_off = y_act[:, off_pos]
        if z_off > 0:
            y_off_res = y_off - (y_off @ Q_off_mat) @ Q_off_mat.T
        else:
            y_off_res = y_off
        ss_off = np.sum(np.sort(y_off_res * y_off_res, axis=1), axis=1)
        k2_prior_off = np.mean(np.sort(k2_mat[:, off_pos], axis=1), axis=1)
        s_off = (6.0 * k2_prior_off + ss_off) / (6.0 + df_off)

        score_aux = np.sum(f_aux * y_act, axis=1)
        u0 = np.where(
            ok_g,
            score_aux * np.sqrt(np.maximum(k2_prior_off, 1e-12) / np.maximum(s_off * (1.0 + 4.0 * np.abs(gam)), 1e-12)),
            0.0,
        )
        ok_g &= np.isfinite(u0)
        U_out[ok_g, 0] = u0[ok_g]
        om_valid = ok_g
    else:
        # Target-disjoint (>= 4 groups): strictly off-target samples only!
        d_all = z_eff + r_aux
        D_base = np.column_stack([D_nuis_mat, D_aux_mat])  # (m, d_all)
        D_g = np.broadcast_to(D_base[None, :, :], (G, m, d_all)).copy()
        F_g = D_g * w_inv[:, :, None]

        # Center y_act per gene on off-target samples for numerical stability
        y_mean = np.mean(np.sort(y_act, axis=1), axis=1, keepdims=True)
        y_c = y_act - y_mean

        ok_g = row_ok.copy()
        # Orthonormalize nuisance columns 0..z_eff-1 in diag(w_inv) metric
        for j in range(z_eff):
            for k in range(j):
                h_jk = np.sum(D_g[:, :, j] * F_g[:, :, k], axis=1)
                D_g[:, :, j] -= h_jk[:, None] * D_g[:, :, k]
                F_g[:, :, j] -= h_jk[:, None] * F_g[:, :, k]
            nrm2 = np.sum(D_g[:, :, j] * F_g[:, :, j], axis=1)
            ok_g &= np.isfinite(nrm2) & (nrm2 > 1e-18)
            inv_nrm = np.where(ok_g, 1.0 / np.sqrt(np.maximum(nrm2, 1e-30)), 0.0)
            D_g[:, :, j] *= inv_nrm[:, None]
            F_g[:, :, j] *= inv_nrm[:, None]

        # Project auxiliary columns orthogonal to nuisance columns 0..z_eff-1
        for j in range(z_eff, d_all):
            for k in range(z_eff):
                h_jk = np.sum(D_g[:, :, j] * F_g[:, :, k], axis=1)
                D_g[:, :, j] -= h_jk[:, None] * D_g[:, :, k]
                F_g[:, :, j] -= h_jk[:, None] * F_g[:, :, k]

        D_a = D_g[:, :, z_eff:]  # (G, m, r_aux)
        F_a = F_g[:, :, z_eff:]  # (G, m, r_aux)
        val = np.einsum("gmr,gm->gr", F_a, y_c)  # (G, r_aux)
        H = np.einsum("gmr,gms->grs", D_a, F_a)  # (G, r_aux, r_aux)
        H = 0.5 * (H + np.swapaxes(H, 1, 2))

        # Off-target weighted total SS and nuisance projection SS for EB dispersion standardization
        y_wss = np.sum(y_c * y_c * w_inv, axis=1)
        if z_eff > 0:
            nuis_proj = np.einsum("gmz,gm->gz", F_g[:, :, :z_eff], y_c)
            nuis_ss = np.sum(nuis_proj * nuis_proj, axis=1)
        else:
            nuis_ss = np.zeros(G, dtype=np.float64)
        df_off = float(max(0, m - d_all))

        if r_aux == 1:
            h00 = H[:, 0, 0]
            ok_g &= np.isfinite(h00) & (h00 > 1e-15)
            u_raw = np.where(ok_g, val[:, 0] / np.sqrt(np.maximum(h00, 1e-30)), 0.0)
            u_norm2 = u_raw * u_raw
            rss_w = np.maximum(y_wss - nuis_ss - u_norm2, 0.0)
            s_ratio = (6.0 + rss_w) / (6.0 + df_off)
            u_std = np.where(ok_g, u_raw / np.sqrt(np.maximum(s_ratio, 1e-12)), 0.0)
            ok_g &= np.isfinite(u_std)
            U_out[ok_g, 0] = u_std[ok_g]
            om_valid = ok_g
        else:
            evals, evecs = np.linalg.eigh(H)  # (G, r), (G, r, r)
            ok_g &= np.all(np.isfinite(evals), axis=1) & (evals[:, 0] > 1e-15)
            inv_sqrt_e = np.where(ok_g[:, None], 1.0 / np.sqrt(np.maximum(evals, 1e-30)), 0.0)
            # u_raw = H^{-1/2} val = V diag(e^{-1/2}) V^T val (strictly O(r)-equivariant!)
            proj_v = np.einsum("grk,gr->gk", evecs, val)
            u_raw = np.einsum("grk,gk->gr", evecs, proj_v * inv_sqrt_e)
            u_norm2 = np.sum(u_raw * u_raw, axis=1)
            rss_w = np.maximum(y_wss - nuis_ss - u_norm2, 0.0)
            s_ratio = (6.0 + rss_w) / (6.0 + df_off)
            u_std = u_raw / np.sqrt(np.maximum(s_ratio[:, None], 1e-12))
            ok_g &= np.all(np.isfinite(u_std), axis=1)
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


def _om_direction_fold(
    U_canon: np.ndarray,
    om_valid_canon: np.ndarray,
    t_canon: np.ndarray,
    tr_mask: np.ndarray,
) -> np.ndarray:
    """Learn off-target principal direction and sign strictly on training rows (zero leakage)."""
    m, r_aux = U_canon.shape
    tr_ok = tr_mask & om_valid_canon
    n_ok = int(np.sum(tr_ok))
    if n_ok < 2:
        return np.zeros(m, dtype=np.float64)

    U_tr = U_canon[tr_ok]
    t_tr = t_canon[tr_ok]
    A = U_tr.T @ U_tr
    A = 0.5 * (A + A.T)
    evals, evecs = np.linalg.eigh(A)
    # Top eigenvector (eigh returns ascending order)
    e_top = float(evals[-1])
    e_second = float(evals[-2]) if r_aux >= 2 else -1.0
    R0 = evecs[:, -1]

    orient = 0.0
    if r_aux == 1 or (e_top - e_second > 1e-12 * max(e_top, 1e-30)):
        proj_tr = U_tr @ R0
        t_mean = float(np.mean(t_tr))
        orient = float(np.dot(proj_tr, t_tr - t_mean))

    if orient > 0.0:
        sign = 1.0 / math.sqrt(float(r_aux))
    elif orient < 0.0:
        sign = -1.0 / math.sqrt(float(r_aux))
    else:
        sign = 0.0

    raw_dir = np.where(om_valid_canon, sign * (U_canon @ R0), 0.0)
    return np.clip(raw_dir, -6.0, 6.0)


def _om_residual_fold(
    chi_orig: np.ndarray,
    x_dir: np.ndarray,
    tr_mask: np.ndarray,
) -> np.ndarray:
    """Within-fold Modified Gram-Schmidt orthogonalizing chi against [1, x_dir].

    All inner products are computed strictly on training rows and applied identically
    to both training and held-out rows. Removing linear collinearity with ``x_dir``
    stabilizes unidirectional shifts alongside the Armijo L2-ball bound while
    preserving the even magnitude signal ``chi = log1p(mean(U^2))`` needed for
    bidirectional 3-group and 4-group (``r_aux == 1``) RNA-seq contrasts.
    """
    m = chi_orig.size
    B = np.empty((m, 3), dtype=np.float64)
    B[:, 0] = 1.0
    B[:, 1] = x_dir
    B[:, 2] = chi_orig

    for j in range(2):
        bj_tr = B[tr_mask, j]
        ss = float(np.dot(bj_tr, bj_tr))
        if ss < 1e-20 * float(m):
            continue
        for l in range(j + 1, 3):
            s = float(np.dot(bj_tr, B[tr_mask, l]))
            B[:, l] -= (s / ss) * B[:, j]
    return B[:, 2]


def _om_ball_solve(
    H: np.ndarray,
    rhs: np.ndarray,
    radius: float = _OM_BETA_RADIUS,
) -> np.ndarray | None:
    """Solve constrained quadratic subproblem leaving intercept free with ||x_{-0}||_2 <= radius."""
    d = rhs.size
    mu = 0.0
    x: np.ndarray | None = None
    for it in range(7):
        A = H.copy()
        if d > 1:
            A[np.arange(1, d), np.arange(1, d)] += mu
        x = _solve_sym_linear(A, rhs)
        if x is None:
            return None
        r = float(np.linalg.norm(x[1:])) if d > 1 else 0.0
        if r <= radius:
            return x
        if r < radius + 1e-12 or it == 6:
            break
        v = x.copy()
        v[0] = 0.0
        q = _solve_sym_linear(A, v)
        if q is None:
            return None
        t = float(np.dot(x[1:], q[1:]))
        if not (t > 0.0):
            return None
        mu += (r / radius - 1.0) * (r * r) / t

    if x is None:
        return None
    if d > 1:
        r = float(np.linalg.norm(x[1:]))
        if r > radius:
            scale = (radius - 1e-14) / r
            x[1:] *= scale
            if abs(float(H[0, 0])) > 1e-30:
                x[0] = (float(rhs[0]) - float(np.dot(H[0, 1:], x[1:]))) / float(H[0, 0])
    return x


def _om_objective(
    Z_tr: np.ndarray,
    target_tr: np.ndarray,
    beta: np.ndarray,
    reg: float,
) -> float:
    z = Z_tr @ beta
    loss = float(np.sum(np.maximum(z, 0.0) - z * target_tr + np.log1p(np.exp(-np.abs(z)))))
    pen = 0.5 * 0.05 * float(beta[0] * beta[0])
    if beta.size > 1:
        pen += 0.5 * reg * float(np.dot(beta[1:], beta[1:]))
    return loss + pen


def _om_regress(
    Z_tr: np.ndarray,
    target_tr: np.ndarray,
    radius: float = _OM_BETA_RADIUS,
) -> np.ndarray:
    """Armijo-damped Euclidean L2-ball bounded logistic Newton (||beta_{-0}||_2 <= 2.5)."""
    n, d = Z_tr.shape
    reg = max(4.0, 0.015 * float(n))
    m_avg = min(0.95, max(0.005, float(np.mean(target_tr))))
    b = np.zeros(d, dtype=np.float64)
    b[0] = math.log(m_avg / (1.0 - m_avg))
    lam_vec = np.full(d, reg, dtype=np.float64)
    lam_vec[0] = 0.05

    for _ in range(50):
        lin = np.clip(Z_tr @ b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        w = p * (1.0 - p)
        g = Z_tr.T @ (p - target_tr) + lam_vec * b
        H = (Z_tr.T * w[None, :]) @ Z_tr
        H[np.arange(d), np.arange(d)] += lam_vec
        rhs = H @ b - g
        x = _om_ball_solve(H, rhs, radius=radius)
        if x is None:
            break
        slope = float(np.dot(g, x - b))
        if slope >= -1e-12:
            break
        old_obj = _om_objective(Z_tr, target_tr, b, reg)
        accepted = False
        t_step = 1.0
        while t_step >= (1.0 / 1024.0):
            y = (1.0 - t_step) * b + t_step * x
            norm_y = float(np.linalg.norm(y[1:])) if d > 1 else 0.0
            if norm_y <= radius and _om_objective(Z_tr, target_tr, y, reg) <= old_obj + 1e-4 * t_step * slope:
                b = y
                accepted = True
                break
            t_step *= 0.5
        if not accepted:
            break
    return b


def _np_regress(Z_tr: np.ndarray, target_tr: np.ndarray) -> np.ndarray:
    """Standard L2-regularized logistic Newton (matching ICEMAN's `np_regress`)."""
    n, d = Z_tr.shape
    m_avg = min(0.95, max(0.005, float(np.mean(target_tr))))
    beta = np.zeros(d, dtype=np.float64)
    beta[0] = math.log(m_avg / (1.0 - m_avg))
    lam_vec = np.full(d, 4.0, dtype=np.float64)
    lam_vec[0] = 0.05

    for _ in range(8):
        lin = np.clip(Z_tr @ beta, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-lin))
        v = np.maximum(1e-6, p * (1.0 - p))
        g = Z_tr.T @ (p - target_tr) + lam_vec * beta
        H = (Z_tr.T * v[None, :]) @ Z_tr
        H[np.arange(d), np.arange(d)] += lam_vec
        step = _solve_sym_linear(H, g)
        if step is None:
            break
        beta = beta - step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return beta


def _np_em(
    f_tr: np.ndarray,
    null_tr: np.ndarray,
    Z_tr: np.ndarray,
    high_disp: float,
    ortho_active: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """18-iteration cross-fitted half-normal scale-mixture EM (matching ICEMAN's `np_em`)."""
    n, d = Z_tr.shape
    omega = np.full(12, 1.0 / 12.0, dtype=np.float64)
    pi = np.full(n, 0.08, dtype=np.float64)
    beta = np.zeros(d, dtype=np.float64)
    beta[0] = math.log(0.08 / 0.92)

    for it in range(18):
        alt_mix = f_tr @ omega
        a = pi * alt_mix
        den = np.maximum(1e-300, a + (1.0 - pi) * null_tr)
        target = a / den
        total = float(np.sum(target))
        old_sum = float(np.sum(pi))
        sums = (f_tr.T @ (pi / den)) * omega + 0.05
        omega = sums / float(np.sum(sums))

        excess_floor = max(10.0, 0.012 * float(n) * (1.0 + 2.5 * high_disp))
        prior = max(0.0, total - excess_floor) / float(n)
        if prior <= 1e-4:
            pi[:] = 1e-4
            beta[:] = 0.0
            beta[0] = math.log(1e-4 / 0.9999)
            if it >= 4:
                break
        elif it % 3 == 2:
            target_adj = np.clip(target * (prior * float(n) / max(total, 1e-30)), 1e-4, 0.98)
            if ortho_active:
                beta = _om_regress(Z_tr, target_adj, radius=_OM_BETA_RADIUS)
            else:
                beta = _np_regress(Z_tr, target_adj)
            lin = np.clip(Z_tr @ beta, -12.0, 12.0)
            pi = np.clip(1.0 / (1.0 + np.exp(-lin)), 1e-4, 0.95)
        else:
            pi = np.clip(pi * (prior * float(n) / max(old_sum, 1e-30)), 1e-4, 0.95)
    return omega, beta, pi


def _np_boundary(
    Z_te: np.ndarray,
    df_te: np.ndarray,
    se_te: np.ndarray,
    med_se: float,
    u_thresh: float,
    omega: np.ndarray,
    beta: np.ndarray,
    lo: float,
    hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold Neyman-Pearson optimal directional weighting boundary (zero test p-value access)."""
    h = Z_te.shape[0]
    if h == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    lin = np.clip(Z_te @ beta, -10.0, 10.0)
    p_prior = np.clip(1.0 / (1.0 + np.exp(-lin)), 1e-4, 0.95)  # (h,)
    odds_prior = p_prior / (1.0 - p_prior)  # (h,)

    x_knots = 0.75 * np.exp(
        np.arange(_NP_K_KNOTS, dtype=np.float64) * (math.log(9.5 / 0.75) / float(_NP_K_KNOTS - 1))
    )  # (K,)
    df_col = df_te[:, None]  # (h, 1)
    scale0_col = (0.5 * med_se / np.maximum(se_te, 1e-12))[:, None]  # (h, 1)

    f0_grid, f12_grid = _np_halfnormal_density(x_knots[None, :], df_col, scale0_col)  # (h, K), (h, K, 12)
    weight_grid = np.asarray(t_sf_two_sided(x_knots[None, :], df_col), dtype=np.float64) / u_thresh  # (h, K)

    # Positive-sign (s=0) and negative-sign (s=1) log-odds curves, enforced monotone non-decreasing in x
    omega_pos = omega[:6]
    omega_neg = omega[6:]
    alt_s0 = f12_grid[:, :, :6] @ omega_pos + f12_grid[:, :, 6:] @ omega_neg  # (h, K)
    alt_s1 = f12_grid[:, :, 6:] @ omega_pos + f12_grid[:, :, :6] @ omega_neg  # (h, K)

    f0_safe = np.maximum(f0_grid, 1e-300)
    odds_s0 = np.maximum.accumulate(
        np.log(np.maximum(1e-12, odds_prior[:, None] * (alt_s0 / f0_safe))),
        axis=1,
    )
    odds_s1 = np.maximum.accumulate(
        np.log(np.maximum(1e-12, odds_prior[:, None] * (alt_s1 / f0_safe))),
        axis=1,
    )

    odds_both = np.concatenate([odds_s0, odds_s1], axis=0)  # (2h, K)
    w_both = np.concatenate([weight_grid, weight_grid], axis=0)  # (2h, K)
    left = float(np.min(odds_both)) - 2.0
    right = float(np.max(odds_both)) + 2.0

    # Vectorized inverse interpolation across all 2*h sign-gene curves
    n2 = 2 * h
    row_idx = np.arange(n2, dtype=np.int64)
    K = _NP_K_KNOTS
    raw_w = np.ones(n2, dtype=np.float64)

    for _ in range(53):
        mid = 0.5 * (left + right)
        # First knot j where odds_both[i, j] >= mid
        j_idx = np.sum(odds_both < mid, axis=1)
        j_clip = np.clip(j_idx, 1, K - 1)
        h_hi = odds_both[row_idx, j_clip]
        h_lo = odds_both[row_idx, j_clip - 1]
        w_hi = w_both[row_idx, j_clip]
        w_lo = w_both[row_idx, j_clip - 1]
        denom = h_hi - h_lo
        frac = np.where(denom > 1e-12, (mid - h_lo) / np.where(denom > 1e-12, denom, 1.0), 0.0)
        interp_w = np.clip(w_lo + frac * (w_hi - w_lo), lo, hi)
        raw_w = np.where(j_idx == 0, hi, np.where(j_idx >= K, lo, interp_w))
        if float(np.sum(raw_w)) > float(n2):
            left = mid
        else:
            right = mid

    proj = _project_box_simplex_mean1(raw_w, lo, hi)
    return proj[:h], proj[h:]


def np_lfdr_adjust(
    t_stat: np.ndarray,
    df_eff: np.ndarray,
    p_values: np.ndarray,
    *,
    blind_se: np.ndarray,
    covariates: np.ndarray | None = None,
    ortho_U: np.ndarray | None = None,
    ortho_valid: np.ndarray | None = None,
    alpha: float = 0.05,
    n_folds: int = 5,
    high_disp: float = 0.0,
    cap_mask: np.ndarray | None = None,
    testable: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """5-Fold Canonical-Rank NP-lfdr-BH Directional Weighting with optional OrthoMulti v2.1.

    Pure-NumPy / zero-SciPy port of ICEMAN v3.0's `ice_np_multi_c`:
      - Orders testable hypotheses by quantized canonical rank of blind covariates
        (strictly independent of ``t_stat`` and ``p_values``) and partitions into
        ``n_folds`` deterministic SplitMix64 folds for exact ``S_G`` gene-permutation
        and ``S_N`` sample-permutation invariance.
      - When ``ortho_U`` is supplied (``>= 3``-condition designs), learns the signed
        off-target principal direction strictly on training folds, orthogonalizes
        the off-target magnitude ``chi = log1p(mean(U^2))`` against
        ``[1, x_dir]`` via within-fold Modified Gram-Schmidt, and
        fits the logistic prior with Armijo-damped Euclidean L2-ball Newton
        (``||beta_{-0}||_2 <= 2.5``) so unidirectional shifts never explode.
      - Computes out-of-fold Neyman-Pearson optimal directional weights projected
        to exact mean 1.0, applies directional weighted BH, and scales by the
        conservative adaptive null budget (locked at 1.0 when ``high_disp == 1.0``).
    """
    t_arr = np.asarray(t_stat, dtype=np.float64).ravel()
    df_arr = np.asarray(df_eff, dtype=np.float64).ravel()
    p_arr = np.asarray(p_values, dtype=np.float64).ravel()
    se_arr = np.asarray(blind_se, dtype=np.float64).ravel()
    G = t_arr.size
    if df_arr.shape != (G,) or p_arr.shape != (G,) or se_arr.shape != (G,):
        raise ValueError("t_stat, df_eff, p_values, and blind_se must be 1-D arrays of equal length G.")
    if np.any(np.isinf(p_arr)) or np.any(np.isfinite(p_arr) & ((p_arr < 0.0) | (p_arr > 1.0))):
        raise ValueError("p_values must be in [0, 1] or NaN.")

    alpha_f = float(alpha)
    if isinstance(alpha, (bool, np.bool_)) or not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}.")
    n_folds_i = _validate_positive_int(n_folds, "n_folds", minimum=2)
    seed_i = _validate_positive_int(seed, "seed", minimum=0)
    high_f = min(1.0, max(0.0, float(high_disp)))

    active = (
        np.isfinite(t_arr)
        & np.isfinite(df_arr)
        & (df_arr > 0.0)
        & np.isfinite(p_arr)
        & np.isfinite(se_arr)
        & (se_arr > 0.0)
    )
    if testable is not None:
        test_m = _validate_bool_mask(np.asarray(testable), "testable", G)
        active = active & test_m

    cap_arr: np.ndarray | None = None
    if cap_mask is not None:
        cap_arr = _validate_bool_mask(np.asarray(cap_mask), "cap_mask", G)

    if covariates is None:
        cov_base = np.zeros((G, 1), dtype=np.float64)
    else:
        cov_raw = np.asarray(covariates, dtype=np.float64)
        if cov_raw.ndim == 1:
            if cov_raw.shape[0] != G:
                raise ValueError(f"covariates length {cov_raw.shape[0]} must match G={G}.")
            cov_base = cov_raw[:, None]
        elif cov_raw.ndim == 2 and cov_raw.shape[0] == G:
            cov_base = cov_raw
        else:
            raise ValueError(f"covariates must have shape ({G},) or ({G}, D), got {cov_raw.shape}.")

    ortho_active = False
    U_in: np.ndarray | None = None
    om_val_in: np.ndarray | None = None
    r_aux = 0
    if ortho_U is not None:
        U_raw = np.asarray(ortho_U, dtype=np.float64)
        if U_raw.ndim == 1:
            U_raw = U_raw[:, None]
        if U_raw.ndim != 2 or U_raw.shape[0] != G or U_raw.shape[1] < 1:
            raise ValueError(f"ortho_U must have shape ({G}, r_aux >= 1), got {U_raw.shape}.")
        U_in = np.where(np.isfinite(U_raw), U_raw, 0.0)
        r_aux = int(U_in.shape[1])
        if ortho_valid is not None:
            om_val_in = _validate_bool_mask(np.asarray(ortho_valid), "ortho_valid", G)
        else:
            om_val_in = np.all(np.isfinite(U_raw), axis=1)
        ortho_active = bool(np.any(om_val_in & active))

    w_out = np.full(G, np.nan, dtype=np.float64)
    w_pos_out = np.full(G, np.nan, dtype=np.float64)
    w_neg_out = np.full(G, np.nan, dtype=np.float64)
    pw_out = np.full(G, np.nan, dtype=np.float64)
    stage_out = np.full(G, np.nan, dtype=np.float64)
    q_out = np.full(G, np.nan, dtype=np.float64)

    act_idx = np.flatnonzero(active)
    m = int(act_idx.size)
    if m < 50:
        if m > 0:
            w_out[act_idx] = 1.0
            w_pos_out[act_idx] = 1.0
            w_neg_out[act_idx] = 1.0
            pw_out[act_idx] = p_arr[act_idx]
            q_bh = bh_adjust(p_arr[act_idx])
            stage_out[act_idx] = q_bh
            q_out[act_idx] = q_bh
        return {
            "q_np": q_out,
            "q_stage1": stage_out,
            "weights": w_out,
            "weights_pos": w_pos_out,
            "weights_neg": w_neg_out,
            "p_weighted": pw_out,
            "rejected": np.isfinite(q_out) & (q_out <= alpha_f),
            "null_budget": 1.0,
            "directional_active": False,
            "ortho_multi_active": False,
            "r_aux": 0,
            "max_beta_norm": 0.0,
            "alpha": alpha_f,
            "used_fallback": True,
        }

    # Build base blind covariate matrix for active rows and impute any NaNs via sorted median
    D_base = cov_base.shape[1]
    cov_act = cov_base[act_idx].copy()
    for j in range(D_base):
        col = cov_act[:, j]
        fin = np.isfinite(col)
        if not np.all(fin):
            med_j = float(np.median(col[fin])) if np.any(fin) else 0.0
            col[~fin] = med_j
            cov_act[:, j] = col

    se_act = np.maximum(se_arr[act_idx], 1e-5)
    log_se_act = np.log(se_act)

    # Canonical rank order strictly from blind covariates (zero leakage, exact S_G & S_N invariance!)
    sort_keys: list[np.ndarray] = []
    for j in range(D_base - 1, -1, -1):
        col = cov_act[:, j]
        sc_j = max(float(np.median(np.abs(col))), 1e-12)
        sort_keys.append(np.round(col / sc_j, 8))
    sc_se = max(float(np.median(np.abs(log_se_act))), 1e-12)
    sort_keys.append(np.round(log_se_act / sc_se, 8))
    ord_canon = np.lexsort(tuple(sort_keys))

    # Reorder all working arrays into canonical rank order
    g_canon = act_idx[ord_canon]
    t_c = t_arr[g_canon]
    df_c = df_arr[g_canon]
    p_c = p_arr[g_canon]
    se_c = se_act[ord_canon]
    log_se_c = log_se_act[ord_canon]
    cov_c = cov_act[ord_canon]
    U_c = U_in[g_canon] if (ortho_active and U_in is not None) else None
    om_val_c = om_val_in[g_canon] if (ortho_active and om_val_in is not None) else None
    chi_c = (
        np.where(om_val_c, np.log1p(np.mean(U_c * U_c, axis=1)), 0.0)
        if (ortho_active and U_c is not None and om_val_c is not None)
        else None
    )

    # Deterministic 5-fold SplitMix64 partition on canonical rank indices 0..m-1
    hashes = _splitmix64_vec(np.arange(m, dtype=np.uint64), seed=seed_i)
    perm_h = np.argsort(hashes, kind="mergesort")
    folds = np.empty(m, dtype=np.int64)
    folds[perm_h] = np.arange(m, dtype=np.int64) % n_folds_i

    # Feature matrix layout: [intercept (1), cov_base (D_base), (chi, x_dir if ortho), log(se)]
    D_total = D_base + (2 if ortho_active else 0)
    d_dim = D_total + 2
    raw_feat = np.empty((m, d_dim), dtype=np.float64)
    raw_feat[:, 0] = 1.0
    raw_feat[:, 1 : 1 + D_base] = cov_c
    raw_feat[:, d_dim - 1] = log_se_c

    med_se = float(np.median(se_c))
    med_df = max(2.0, float(np.median(df_c)))
    ref_q = max(0.6745, _t_isf_scalar(0.25, med_df))

    w_pos_c = np.ones(m, dtype=np.float64)
    w_neg_c = np.ones(m, dtype=np.float64)
    max_beta_norm = 0.0

    for fold in range(n_folds_i):
        te_mask = folds == fold
        tr_mask = ~te_mask
        n_tr = int(np.sum(tr_mask))
        n_te = int(np.sum(te_mask))
        if n_tr < 30 or n_te == 0:
            continue

        if ortho_active and U_c is not None and om_val_c is not None and chi_c is not None:
            x_dir = _om_direction_fold(U_c, om_val_c, t_c, tr_mask)
            chi_res = _om_residual_fold(chi_c, x_dir, tr_mask)
            raw_feat[:, 1 + D_base] = chi_res
            raw_feat[:, 2 + D_base] = x_dir

        # Training-only empirical null core spread factor
        t_tr = t_c[tr_mask]
        q25, center, q75 = np.quantile(t_tr, [0.25, 0.50, 0.75])
        spread = min(float(center - q25), float(q75 - center))
        abs_med = float(np.median(np.abs(t_tr)))
        core = min(1.60, max(1.0, max(spread / ref_q, 0.5 * (1.0 + abs_med / ref_q))))
        if core <= 1.015:
            core = 1.0

        null_tr, f_tr = _np_halfnormal_density(
            t_tr / core,
            df_c[tr_mask],
            0.5 * med_se / se_c[tr_mask] / core,
        )

        # Standardize feature columns 1..d_dim-1 using training mean & SD only, clipped to [-5, 5]
        Z_all = np.empty((m, d_dim), dtype=np.float64)
        Z_all[:, 0] = 1.0
        for j in range(1, d_dim):
            col_tr = raw_feat[tr_mask, j]
            mu_j = float(np.mean(col_tr))
            sd_j = max(math.sqrt(float(np.mean((col_tr - mu_j) ** 2))), 1e-6)
            Z_all[:, j] = np.clip((raw_feat[:, j] - mu_j) / sd_j, -5.0, 5.0)

        omega, beta, pi_tr = _np_em(f_tr, null_tr, Z_all[tr_mask], high_f, ortho_active)
        if ortho_active and d_dim > 1:
            max_beta_norm = max(max_beta_norm, float(np.linalg.norm(beta[1:])))

        # Out-of-null log-likelihood gain gate strictly on training fold
        null_part = (1.0 - pi_tr) * null_tr
        mix_part = np.maximum(1e-300, null_part + pi_tr * (f_tr @ omega))
        gain = float(np.sum(np.log(mix_part) - np.log(np.maximum(1e-300, null_tr))))
        act = _smoothstep((gain - 4.0 - 6.0 * high_f) / (14.0 + 8.0 * high_f))
        if act <= 1e-4:
            continue

        lf_cnt = int(np.sum((null_part / mix_part) <= 0.20))
        bh_cnt = _count_bh_rejections(p_c[tr_mask], alpha_f)
        u_thresh = min(0.5 * alpha_f, max(5e-5, alpha_f * max(2.0, max(float(bh_cnt), 0.5 * float(lf_cnt))) / float(n_tr)))
        w_lo = 1.0 - act * (0.95 - 0.15 * high_f)
        w_hi = 1.0 + act * (3.5 - 1.5 * high_f)

        wp_te, wn_te = _np_boundary(
            Z_all[te_mask],
            df_c[te_mask],
            se_c[te_mask],
            med_se,
            u_thresh,
            omega,
            beta,
            w_lo,
            w_hi,
        )
        w_pos_c[te_mask] = wp_te
        w_neg_c[te_mask] = wn_te

    # Optional cap mask (caps unstable/boundary genes at w <= 1.0 and redistributes budget)
    if cap_arr is not None:
        cap_c = cap_arr[g_canon]
        nc = int(np.sum(cap_c))
        if nc > 0:
            w_pos_c = np.where(cap_c, np.minimum(1.0, w_pos_c), w_pos_c)
            w_neg_c = np.where(cap_c, np.minimum(1.0, w_neg_c), w_neg_c)
            fixed = float(np.sum(0.5 * (w_pos_c[cap_c] + w_neg_c[cap_c])))
            other = float(np.sum(0.5 * (w_pos_c[~cap_c] + w_neg_c[~cap_c])))
            scale_c = (float(m) - fixed) / other if (m - nc >= 10 and other > 1e-9) else 1.0
            w_pos_c = np.where(cap_c, w_pos_c, np.clip(w_pos_c * scale_c, 0.05, 4.5))
            w_neg_c = np.where(cap_c, w_neg_c, np.clip(w_neg_c * scale_c, 0.05, 4.5))

    w_mean_c = 0.5 * (w_pos_c + w_neg_c)
    mean_tot = float(np.mean(w_mean_c))
    norm_f = mean_tot if mean_tot > 1.0 + 1e-12 else 1.0
    w_pos_c = w_pos_c / norm_f
    w_neg_c = w_neg_c / norm_f
    w_mean_c = w_mean_c / norm_f

    # Directional weighted p-values (positive t uses w_pos, negative t uses w_neg)
    w_dir_c = np.where(t_c < 0.0, w_neg_c, w_pos_c)
    with np.errstate(divide="ignore", over="ignore"):
        pw_c = np.where(
            t_c == 0.0,
            1.0,
            np.clip(p_c / np.maximum(w_dir_c, 1e-300), 0.0, 1.0),
        )

    # Conservative adaptive null budget (locked at 1.0 when high_disp == 1.0)
    maxw = float(np.max(w_mean_c))
    tail_w = np.sort(w_mean_c[p_c > 0.5])
    sum_tail = float(np.sum(tail_w))
    budget = float(
        np.clip(
            float(m) / max(2.0 * (maxw + sum_tail), 0.60 * float(m)),
            1.0,
            1.0 + 0.35 * (1.0 - high_f),
        )
    )

    stage_c = bh_adjust(pw_c)
    q_c = np.minimum(1.0, stage_c / budget)

    # Scatter canonical-order results back to original gene indices
    w_out[g_canon] = w_mean_c
    w_pos_out[g_canon] = w_pos_c
    w_neg_out[g_canon] = w_neg_c
    pw_out[g_canon] = pw_c
    stage_out[g_canon] = stage_c
    q_out[g_canon] = q_c

    dir_active = bool(np.any(w_mean_c != 1.0) or np.any(w_pos_c != 1.0) or np.any(w_neg_c != 1.0))
    return {
        "q_np": q_out,
        "q_stage1": stage_out,
        "weights": w_out,
        "weights_pos": w_pos_out,
        "weights_neg": w_neg_out,
        "p_weighted": pw_out,
        "rejected": np.isfinite(q_out) & (q_out <= alpha_f),
        "null_budget": budget,
        "directional_active": dir_active,
        "ortho_multi_active": bool(ortho_active),
        "r_aux": int(r_aux) if ortho_active else 0,
        "max_beta_norm": float(max_beta_norm),
        "alpha": alpha_f,
        "used_fallback": False,
    }
