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

import numpy as np

from ._identifiers import _validate_bool_mask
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
