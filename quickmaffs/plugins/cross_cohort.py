"""Cross-Cohort Harmonization, Random-Effects Meta-Analysis & TMT-Plex Proteomics Plugin for quickmaffs.

Implements:
  1. `meta_analyze_cohorts`: vectorized DerSimonian-Laird (`"dl"`) and exact Paule-Mandel (`"pm"`)
     random-effects meta-analysis across cohorts with partial gene overlap (`min_cohorts=2`),
     returning pooled LFC/SE/Z/p/BH-q, Cochran's Q, I^2, tau^2, sign consistency, and
     leave-one-cohort-out (LOCO) max p-value + sign-flip stability diagnostics.
  2. `cross_cohort_sensitivity_suite`: 4-arm TCGA-vs-GTEx cross-cohort robustness battery
     (primary Case-vs-GTEx, PCA-BE latent-adjusted, technical-covariate SMRIN/SMTSISCH/DTHHRDY
     adjusted, and NAT-vs-GTEx negative-control contrast flagging `collection_artifact_suspect`).
  3. `run_tmt_plex_proteomics`: vectorized Huberized linear M-estimator (IRLS with Huber psi_c)
     for continuous log2 TMT mass-spec protein/peptide ratios with per-protein NaN missingness,
     exact O(m_p*F + F^2) CR2 TMT-plex clustered sandwich covariance, exact Welch-Satterthwaite
     degrees of freedom, vanishing small-plex Smyth empirical Bayes moderation, and BH FDR.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import math
import warnings

import numpy as np
from .._identifiers import _validate_bool_mask, _validate_fit_params, factor_ids, id_key, identifier_values
from .._design import binary_contrast_arm, explicit_intercept, intercept_weights, reduce_observed_design
from ..inference import _validate_unit_ids, bh_adjust
from ..multicontrast import _digamma_np, _smyth_eb_parameters_pure, _trigamma_np, f_sf
from ..pipeline import run_de
from ..scale import _pure_norm_sf, _pure_student_sf_pos, mode_center_log2

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)


def _two_sided_norm_p(z: np.ndarray) -> np.ndarray:
    """Two-sided normal p-value 2 * P(Z >= |z|) with zero SciPy dependency."""
    return np.clip(2.0 * _pure_norm_sf(np.abs(np.asarray(z, dtype=np.float64))), 0.0, 1.0)


def _two_sided_student_p(t_stat: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Two-sided Student-t p-value 2 * P(T_df >= |t|) with zero SciPy dependency."""
    t_arr = np.asarray(t_stat, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    t_b, df_b = np.broadcast_arrays(t_arr, df_arr)
    out = np.full(t_b.shape, np.nan, dtype=np.float64)
    valid = (~np.isnan(t_b)) & (~np.isnan(df_b)) & (df_b > 0.0)
    if np.any(valid):
        out[valid] = np.clip(2.0 * _pure_student_sf_pos(np.abs(t_b[valid]), df_b[valid]), 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# 1. Random-Effects Multi-Cohort Meta-Analysis (DL & Exact Paule-Mandel)
# ---------------------------------------------------------------------------

def _re_meta_core(
    Y: np.ndarray,
    S2: np.ndarray,
    present: np.ndarray,
    method: str = "dl",
    hksj: bool = False,
    center=0., scale=1., original=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized random-effects meta-analysis core over (G, C) arrays with boolean `present` mask.

    Uses scaled weights `u_i = w_i / max(w)` and prefix-sum pairwise products so DerSimonian-Laird
    `C = 2 * sum_{i<j} w_i w_j / sum_i w_i` has zero catastrophic cancellation, and brackets
    Paule-Mandel via unweighted sample variance `s_y^2` for strict scale invariance.

    Returns (lfc_meta, se_meta, z_meta, p_meta, Q, I2, tau2).
    """
    k = present.sum(axis=1)
    df_q = np.maximum(k - 1, 1)
    variances = np.where(present, S2, np.inf)
    reference = np.min(variances, axis=1)
    # All weights below are relative to the largest one. Subtract the
    # best-measured effect before computing means or quadratic forms.
    ref = np.argmin(variances, axis=1)
    location = Y[np.arange(len(Y)), ref]
    differences = np.where(present, Y-location[:, None], 0.)

    def weighted(tau2):
        v_min = reference + tau2
        u = v_min[:, None] / (variances + tau2[:, None])
        total = u.sum(axis=1)
        mean = (u*differences).sum(axis=1) / total
        q = (u*(differences-mean[:, None])**2).sum(axis=1) / v_min
        return u, total, mean, q

    tau2 = np.zeros_like(reference)
    u, total, _, Q = weighted(tau2)
    I2 = np.divide(np.maximum(Q-df_q, 0.), Q, out=np.zeros_like(Q), where=Q > 0.)
    if method == "dl":
        # Pairwise products avoid cancellation when one cohort dominates.
        prefix = np.zeros_like(reference)
        pairs = np.zeros_like(reference)
        for weights in u.T:
            pairs += weights * prefix
            prefix += weights
        np.divide(np.maximum(Q-df_q, 0.)*reference*total, 2*pairs, out=tau2, where=pairs > 0.)
    elif method == "pm":
        need = (k >= 2) & (Q > df_q)
        if need.any():
            # At the unweighted sample variance Q(tau2) <= k-1, since
            # every weight is <= 1/tau2 and the weighted mean minimizes Q.
            center_y = differences.sum(axis=1) / k
            upper = np.where(present, (differences-center_y[:, None])**2, 0.).sum(axis=1) / df_q
            above = weighted(reference)[3] > df_q
            lo = np.where(need & above, reference, 0.)
            hi = np.where(need, np.where(above, upper, np.minimum(reference, upper)), 0.)
            for _ in range(128):
                mid = np.where((lo > 0) & (lo < .5*hi), np.sqrt(lo)*np.sqrt(hi), .5*lo + .5*hi)
                move_lo = weighted(mid)[3] > df_q
                lo = np.where(move_lo, mid, lo)
                hi = np.where(move_lo, hi, mid)
                if np.all(hi-lo <= 1e-14*hi):
                    break
            tau2 = .5*lo + .5*hi
    else:
        raise ValueError(f"Unknown meta-analysis method '{method}'; expected 'dl' or 'pm'.")

    weights, total, mean, q_re = weighted(tau2)
    lfc_meta = center + scale*(location + mean)
    if original is not None:
        for g, mask in enumerate(present):
            w = weights[g, mask]
            y = original[g, mask]
            # Use the original effects to retain small terms after cancellation.
            try:
                products = np.asarray(w, dtype=np.longdouble) * y
                if np.any((products != 0) & (abs(products) < np.finfo(float).tiny)):
                    raise OverflowError
                lfc_meta[g] = math.fsum(products) / math.fsum(w)
            except OverflowError:
                # Rare extreme exponents: exact binary rationals avoid both
                # intermediate overflow and conversion of subnormal products.
                from fractions import Fraction
                weights_exact = [Fraction(*v.as_integer_ratio()) for v in w]
                lfc_meta[g] = float(sum(v * Fraction(float(effect)) for v, effect in zip(weights_exact, y))
                                    / sum(weights_exact))
    se_meta = scale*np.sqrt((reference + tau2)/total)
    if hksj:
        se_meta *= np.sqrt(np.maximum(1., q_re/df_q))
    with np.errstate(over="ignore", divide="ignore"):
        z_meta = np.asarray(lfc_meta/se_meta, dtype=float)
    p_meta = _two_sided_norm_p(z_meta)
    if hksj:
        multi = k >= 2
        p_meta[multi] = _two_sided_student_p(z_meta[multi], df_q[multi])
    return lfc_meta, se_meta, z_meta, p_meta, Q, I2, tau2


def meta_analyze_cohorts(
    cohort_results: Mapping[str, Mapping[str, object]],
    method: str = "dl",
    min_cohorts: int = 2,
    hksj: bool = False,
    min_replicated_cohorts: int | None = None,
    sentinel_se_threshold: float | None = 5e5,
) -> dict[str, object]:
    """DerSimonian-Laird (`"dl"`) or Paule-Mandel (`"pm"`) random-effects meta-analysis across cohorts.

    Handles partial gene overlap cleanly (`min_cohorts` threshold), computes Cochran's Q, I^2,
    tau^2, directional sign consistency, optional truncated Hartung-Knapp-Sidik-Jonkman (`hksj=True`)
    `t_{k-1}` small-k inference, leave-one-cohort-out (LOCO) stability checks (`p_loco`
    worst-case p-value and `loco_sign_flip`, returning `NaN` when `k_sub < 2`), and exact
    directional Benjamini-Heller / Bogomolov-Heller partial-conjunction replicability p-values
    (`p_conj_r`, `q_conj_r`) testing whether at least `min_replicated_cohorts` cohorts share a
    non-null effect in the same direction (exact under independent or PRDS cohorts).

    Parameters
    ----------
    cohort_results : dict[str, dict]
        Mapping `cohort_name -> {"genes": seq[str], "lfc_log2": array, "se_log2": array, ...}`.
        Strongly recommended to include `"testable"` (boolean array, or nested inside `"fit"`)
        when passing outputs from low-level fitters so untestable rows never enter cohort counts
        or heterogeneity statistics. Optional `"df_eff"` (or nested `"fit": {"df_eff": ...}`) uses
        exact Student-t one-sided cohort survival for partial-conjunction replicability.
    method : {"dl", "pm"}, default "dl"
        Between-study variance estimator: DerSimonian-Laird (`"dl"`) or Paule-Mandel (`"pm"`).
    min_cohorts : int, default 2
        Minimum number of cohorts with finite `(lfc_log2, se_log2 > 0)` required per gene.
    hksj : bool, default False
        When `True`, scale random-effects standard errors by `max(1, sqrt(Q_RE / (k - 1)))` and
        evaluate two-sided p-values against Student's `t_{k-1}` distribution for small-`k`
        Type I error calibration (Hartung-Knapp-Sidik-Jonkman).
    min_replicated_cohorts : int | None, default None
        Replicability threshold `r in {1, ..., K}` for directional partial-conjunction testing
        `H_0^{r/K}`. Defaults to `min(2, K)` when `K >= 2` else `1`.
    sentinel_se_threshold : float | None, default 5e5
        Safety guard when `"testable"` is omitted: finite `se_log2 >= sentinel_se_threshold`
        (such as legacy `1e6` untestable sentinels from low-level fitters) are excluded with a
        `UserWarning`. Set to `None` to disable sentinel SE filtering.

    Returns
    -------
    dict with keys:
        genes : list[str]
        cohort_names : list[str]
        method : str
        hksj : bool
        lfc_meta, se_meta, z_meta, p_meta, q_meta : ndarray of shape (G_meta,)
        Q, I2, tau2 : ndarray of shape (G_meta,)
        n_cohorts_present : ndarray of int64, shape (G_meta,)
        sign_consistency : ndarray of float64 in [0, 1], fraction matching sign(lfc_meta)
        n_cohorts_direction_consistent : ndarray of int64, shape (G_meta,)
        p_conj_r, q_conj_r : ndarray of float64, shape (G_meta,)
        min_replicated_cohorts : int
        p_loco : ndarray of float64 (max p-value across LOCO subsets; NaN when n_cohorts_present < 3)
        loco_sign_flip : ndarray of bool (True if dropping any single cohort strictly flips sign)
        lfc_loco_min_abs : ndarray of float64 (min |lfc_meta| across LOCO subsets; NaN when < 3)
    """
    method_l = method.lower()
    if method_l not in ("dl", "pm"):
        raise ValueError(f"method must be 'dl' or 'pm', got '{method}'.")
    if min_cohorts < 1:
        raise ValueError("min_cohorts must be >= 1.")
    sentinel_se_thr: float | None
    if sentinel_se_threshold is None:
        sentinel_se_thr = None
    else:
        if isinstance(sentinel_se_threshold, (bool, np.bool_, str, bytes)):
            raise ValueError(
                f"sentinel_se_threshold must be a finite positive float or None, got {sentinel_se_threshold!r}."
            )
        try:
            sentinel_se_thr = float(sentinel_se_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"sentinel_se_threshold must be a finite positive float or None, got {sentinel_se_threshold!r}."
            ) from exc
        if not (math.isfinite(sentinel_se_thr) and sentinel_se_thr > 0.0):
            raise ValueError(
                f"sentinel_se_threshold must be a finite positive float or None, got {sentinel_se_threshold!r}."
            )

    cohort_names = list(cohort_results.keys())
    C = len(cohort_names)
    if C < min_cohorts:
        raise ValueError(f"Only {C} cohorts supplied, fewer than min_cohorts={min_cohorts}.")

    if min_replicated_cohorts is None:
        r_val = 2 if C >= 2 else 1
    else:
        if isinstance(min_replicated_cohorts, (bool, np.bool_)) or not isinstance(
            min_replicated_cohorts, (int, np.integer)
        ):
            raise ValueError(
                f"min_replicated_cohorts must be an integer in [1, {C}] or None, "
                f"got {min_replicated_cohorts!r}."
            )
        r_val = int(min_replicated_cohorts)
        if r_val < 1 or r_val > C:
            raise ValueError(f"min_replicated_cohorts must be in [1, {C}], got {r_val}.")

    # Collect finite per-cohort gene maps (first finite occurrence wins for duplicate symbols).
    # Each entry stores (lfc, se, df_eff_or_inf_or_nan, p_two_sided_or_nan, dir_sign_or_0).
    per_cohort_maps: list[dict[tuple, tuple[float, float, float, float, float]]] = []
    gene_counts: dict[tuple, int] = {}
    gene_order: list[object] = []

    for cname in cohort_names:
        rec = cohort_results[cname]
        genes_c = identifier_values(rec["genes"], "genes")
        lfc_c = np.asarray(rec["lfc_log2"], dtype=np.float64).reshape(-1)
        se_c = np.asarray(rec["se_log2"], dtype=np.float64).reshape(-1)
        if not (len(genes_c) == len(lfc_c) == len(se_c)):
            raise ValueError(f"Cohort '{cname}' has mismatched genes/lfc_log2/se_log2 lengths.")
        nested_fit = rec.get("fit") if isinstance(rec.get("fit"), Mapping) else None
        testable_raw = rec.get("testable")
        if testable_raw is None and nested_fit is not None:
            testable_raw = nested_fit.get("testable")
        testable_c = (
            _validate_bool_mask(testable_raw, f"cohort '{cname}' testable", len(genes_c))
            if testable_raw is not None
            else None
        )
        p_raw_in = rec.get("p_raw") if rec.get("p_raw") is not None else rec.get("p_comp")
        if p_raw_in is None and nested_fit is not None:
            p_raw_in = nested_fit.get("p_raw")
        t_raw_in = rec.get("t_stat")
        if t_raw_in is None and nested_fit is not None:
            t_raw_in = nested_fit.get("t_stat")
        df_raw_in = rec.get("df_eff")
        if df_raw_in is None and nested_fit is not None:
            df_raw_in = nested_fit.get("df_eff")
        if p_raw_in is not None and np.ma.is_masked(p_raw_in):
            raise ValueError(f"Cohort '{cname}' p_raw/p_comp contains masked entries.")
        if df_raw_in is not None and np.ma.is_masked(df_raw_in):
            raise ValueError(f"Cohort '{cname}' df_eff contains masked entries.")
        p_c = np.asarray(p_raw_in, dtype=np.float64).reshape(-1) if p_raw_in is not None else None
        t_c = np.asarray(t_raw_in, dtype=np.float64).reshape(-1) if t_raw_in is not None else None
        df_c = np.asarray(df_raw_in, dtype=np.float64).reshape(-1) if df_raw_in is not None else None
        if p_c is not None:
            if len(p_c) != len(genes_c):
                raise ValueError(f"Cohort '{cname}' has mismatched p_raw/p_comp length.")
            if np.any(np.isfinite(p_c) & ((p_c < 0.0) | (p_c > 1.0))):
                raise ValueError(f"Cohort '{cname}' finite p_raw/p_comp values must be in [0, 1].")
        if t_c is not None and len(t_c) != len(genes_c):
            raise ValueError(f"Cohort '{cname}' has mismatched t_stat length.")
        if df_c is not None and len(df_c) != len(genes_c):
            raise ValueError(f"Cohort '{cname}' has mismatched df_eff length.")
        cmap: dict[tuple, tuple[float, float, float, float, float]] = {}
        n_thr_skipped = 0
        n_legacy_skipped = 0
        for idx, (g, y, s) in enumerate(zip(genes_c, lfc_c, se_c)):
            if testable_c is not None:
                if not bool(testable_c[idx]):
                    continue
            elif sentinel_se_thr is not None:
                if np.isfinite(s) and s >= sentinel_se_thr:
                    n_thr_skipped += 1
                    continue
                if (
                    p_c is not None
                    and t_c is not None
                    and s == 1e6
                    and t_c[idx] == 0.0
                    and p_c[idx] == 1.0
                ):
                    n_legacy_skipped += 1
                    continue
            gs = id_key(g)
            if gs not in cmap and np.isfinite(y) and np.isfinite(s) and s > 0.0:
                if df_c is None:
                    df_val = np.inf
                else:
                    raw_df = float(df_c[idx])
                    # Only explicit +inf or finite positive df is valid; NaN, <=0, -inf mark df invalid
                    df_val = raw_df if (np.isposinf(raw_df) or (np.isfinite(raw_df) and raw_df > 0.0)) else np.nan
                if p_c is not None:
                    raw_p = float(p_c[idx])
                    p_two = raw_p if np.isfinite(raw_p) else np.nan
                    if t_c is not None and np.isfinite(t_c[idx]) and t_c[idx] != 0.0:
                        sgn_v = 1.0 if t_c[idx] > 0.0 else -1.0
                    elif y != 0.0:
                        sgn_v = 1.0 if y > 0.0 else -1.0
                    else:
                        sgn_v = 0.0
                else:
                    p_two = -1.0  # sentinel: derive from (y / s, df_val)
                    sgn_v = 0.0
                cmap[gs] = (float(y), float(s), df_val, p_two, sgn_v)
                if gs not in gene_counts:
                    gene_order.append(g)
                    gene_counts[gs] = 1
                else:
                    gene_counts[gs] += 1
        n_sentinel_skipped = n_thr_skipped + n_legacy_skipped
        if n_sentinel_skipped > 0:
            reasons: list[str] = []
            if n_thr_skipped > 0 and sentinel_se_thr is not None:
                reasons.append(f"{n_thr_skipped} with se_log2 >= {sentinel_se_thr:g}")
            if n_legacy_skipped > 0:
                reasons.append(f"{n_legacy_skipped} with legacy sentinel (se_log2 == 1e6, t_stat == 0, p == 1)")
            warnings.warn(
                f"meta_analyze_cohorts excluded {n_sentinel_skipped} gene(s) in cohort {cname!r} "
                f"with untestable sentinel se_log2 ({'; '.join(reasons)}) because no 'testable' mask was supplied. "
                "Pass 'testable' per cohort for explicit filtering, or set sentinel_se_threshold=None to disable.",
                UserWarning,
                stacklevel=2,
            )
        per_cohort_maps.append(cmap)

    eligible_genes = [g for g in gene_order if gene_counts[id_key(g)] >= min_cohorts]
    G = len(eligible_genes)
    if G == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "genes": [],
            "cohort_names": cohort_names,
            "method": method_l,
            "hksj": bool(hksj),
            "lfc_meta": empty_f,
            "se_meta": empty_f,
            "z_meta": empty_f,
            "p_meta": empty_f,
            "q_meta": empty_f,
            "Q": empty_f,
            "I2": empty_f,
            "tau2": empty_f,
            "n_cohorts_present": np.zeros(0, dtype=np.int64),
            "sign_consistency": empty_f,
            "n_cohorts_direction_consistent": np.zeros(0, dtype=np.int64),
            "p_conj_r": empty_f,
            "q_conj_r": empty_f,
            "min_replicated_cohorts": r_val,
            "p_loco": empty_f,
            "loco_sign_flip": np.zeros(0, dtype=bool),
            "lfc_loco_min_abs": empty_f,
        }

    Y = np.full((G, C), np.nan, dtype=np.float64)
    SE = np.full((G, C), np.nan, dtype=np.float64)
    DF = np.full((G, C), np.inf, dtype=np.float64)
    P_CAL = np.full((G, C), -1.0, dtype=np.float64)
    SGN_CAL = np.zeros((G, C), dtype=np.float64)
    present = np.zeros((G, C), dtype=bool)

    for c_idx, cmap in enumerate(per_cohort_maps):
        for g_idx, g in enumerate(eligible_genes):
            rec_g = cmap.get(id_key(g))
            if rec_g is not None:
                Y[g_idx, c_idx] = rec_g[0]
                SE[g_idx, c_idx] = rec_g[1]
                DF[g_idx, c_idx] = rec_g[2]
                P_CAL[g_idx, c_idx] = rec_g[3]
                SGN_CAL[g_idx, c_idx] = rec_g[4]
                present[g_idx, c_idx] = True

    def pool(effects, errors, observed):
        # Choose units from the centered effects. Evaluate differences from
        # the most precise cohort to retain tiny distances between close fits.
        values = effects.astype(np.longdouble)
        mean = np.nanmean(np.where(observed, values, np.nan), axis=1)
        scale = np.max(np.where(observed, np.maximum(abs(values-mean[:, None]), errors), 0.), axis=1)
        ref = np.argmin(np.where(observed, errors, np.inf), axis=1)
        origin = effects[np.arange(len(ref)), ref]
        scale = np.asarray(np.minimum(scale, np.finfo(float).max), dtype=float)
        scaled = np.asarray(np.where(observed, values-origin[:, None], 0.) / scale[:, None], dtype=float)
        relative = np.where(observed, errors, 0.).astype(np.longdouble) / scale[:, None]
        if np.all(~observed | (relative > 1e-140)):
            relative = np.asarray(relative, dtype=float)
        variance = relative**2
        result = _re_meta_core(scaled, variance, observed, method=method_l, hksj=bool(hksj),
                               center=origin, scale=scale, original=effects)
        return result, scale

    n_present = np.sum(present, axis=1).astype(np.int64)
    (lfc_meta, se_meta, z_meta, p_meta, Q, I2, tau2), scale = pool(Y, SE, present)
    q_meta = bh_adjust(p_meta)

    # Sign consistency: count & fraction of present cohorts strictly agreeing in sign with lfc_meta
    meta_sgn = np.sign(lfc_meta)
    agree = present & (
        ((meta_sgn[:, None] == 0.0) & (np.where(present, Y, 1.0) == 0.0))
        | ((np.where(present, Y, 0.0) * meta_sgn[:, None]) > 0.0)
    )
    n_direction_consistent = np.sum(agree, axis=1).astype(np.int64)
    sign_consistency = n_direction_consistent / np.maximum(n_present.astype(np.float64), 1.0)

    # Exact directional partial-conjunction replicability p-values (Benjamini-Heller 2008 /
    # Bogomolov-Heller 2013, 2018; exact under independent or PRDS cohorts): tests H_0^{r/K}
    # that at most r - 1 cohorts are truly non-null in the same direction (up or down),
    # ignoring the r - 1 smallest one-sided p-values. Uses each cohort's calibrated two-sided
    # p_raw/p_comp (plus test sign) when supplied, otherwise exact t_{df_eff} / normal survival
    # from lfc_log2 / se_log2. Any present cohort with invalid supplied df_eff or NaN p_raw
    # marks p_conj_r[g] = NaN rather than silently falling back to a normal test.
    p_conj_r = np.full(G, np.nan, dtype=np.float64)
    if np.any(present):
        has_cal_p = present & (P_CAL != -1.0)
        cal_valid = has_cal_p & np.isfinite(P_CAL) & (~np.isnan(DF))
        wald_valid = present & (~has_cal_p) & (~np.isnan(DF))
        bad_entry = present & (~cal_valid) & (~wald_valid)
        gene_valid = ~np.any(bad_entry, axis=1)

        p_up = np.full((G, C), np.inf, dtype=np.float64)
        p_dn = np.full((G, C), np.inf, dtype=np.float64)
        if np.any(cal_valid):
            half_p = 0.5 * P_CAL[cal_valid]
            sgn_p = SGN_CAL[cal_valid]
            p_up[cal_valid] = np.clip(
                np.where(sgn_p > 0.0, half_p, np.where(sgn_p < 0.0, 1.0 - half_p, 0.5)),
                0.0,
                1.0,
            )
            p_dn[cal_valid] = np.clip(
                np.where(sgn_p < 0.0, half_p, np.where(sgn_p > 0.0, 1.0 - half_p, 0.5)),
                0.0,
                1.0,
            )
        if np.any(wald_valid):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                z_w = Y[wald_valid] / SE[wald_valid]
            df_w = DF[wald_valid]
            sf_abs = _pure_student_sf_pos(np.abs(z_w), df_w)
            p_up[wald_valid] = np.clip(
                np.where(z_w > 0.0, sf_abs, np.where(z_w < 0.0, 1.0 - sf_abs, 0.5)),
                0.0,
                1.0,
            )
            p_dn[wald_valid] = np.clip(
                np.where(z_w < 0.0, sf_abs, np.where(z_w > 0.0, 1.0 - sf_abs, 0.5)),
                0.0,
                1.0,
            )

        p_up_sorted = np.sort(p_up, axis=1)
        p_dn_sorted = np.sort(p_dn, axis=1)
        for k_cnt in np.unique(n_present):
            k_int = int(k_cnt)
            if k_int < r_val:
                continue
            mask = gene_valid & (n_present == k_int)
            if not np.any(mask):
                continue
            m = k_int - r_val + 1
            mult = float(m) / np.arange(1, m + 1, dtype=np.float64)
            p_conj_up = np.min(p_up_sorted[mask, r_val - 1 : k_int] * mult[None, :], axis=1)
            p_conj_dn = np.min(p_dn_sorted[mask, r_val - 1 : k_int] * mult[None, :], axis=1)
            p_conj_r[mask] = np.clip(2.0 * np.minimum(p_conj_up, p_conj_dn), 0.0, 1.0)
    q_conj_r = bh_adjust(p_conj_r)

    # Vectorized leave-one-cohort-out (LOCO) stability check:
    # Requires k_sub = n_present - 1 >= 2 (i.e. n_present >= 3) so random-effects tau^2 is estimable!
    p_loco = np.full(G, np.nan, dtype=np.float64)
    loco_sign_flip = np.zeros(G, dtype=bool)
    lfc_loco_min_abs = np.full(G, np.nan, dtype=np.float64)
    has_loco = n_present >= 3
    p_loco[has_loco] = 0.0
    lfc_loco_min_abs[has_loco] = np.inf

    for drop_c in range(C):
        in_drop = present[:, drop_c] & has_loco
        if not np.any(in_drop):
            continue
        p_sub = present[in_drop].copy()
        p_sub[:, drop_c] = False
        (lfc_l, _, _, p_l, _, _, _), _ = pool(Y[in_drop], SE[in_drop], p_sub)
        p_loco[in_drop] = np.maximum(p_loco[in_drop], np.where(np.isfinite(p_l), p_l, 1.0))
        lfc_loco_min_abs[in_drop] = np.minimum(lfc_loco_min_abs[in_drop], np.abs(lfc_l))
        flipped = np.isfinite(lfc_l) & np.isfinite(lfc_meta[in_drop]) & (np.sign(lfc_l) * np.sign(lfc_meta[in_drop]) < 0.)
        loco_sign_flip[in_drop] = loco_sign_flip[in_drop] | flipped

    with np.errstate(over="ignore"):
        tau2 = (tau2 * scale) * scale
    return {
        "genes": eligible_genes,
        "cohort_names": cohort_names,
        "method": method_l,
        "hksj": bool(hksj),
        "lfc_meta": lfc_meta,
        "se_meta": se_meta,
        "z_meta": z_meta,
        "p_meta": p_meta,
        "q_meta": q_meta,
        "Q": Q,
        "I2": I2,
        "tau2": tau2,
        "n_cohorts_present": n_present,
        "sign_consistency": sign_consistency,
        "n_cohorts_direction_consistent": n_direction_consistent,
        "p_conj_r": p_conj_r,
        "q_conj_r": q_conj_r,
        "min_replicated_cohorts": r_val,
        "p_loco": p_loco,
        "loco_sign_flip": loco_sign_flip,
        "lfc_loco_min_abs": lfc_loco_min_abs,
    }


# ---------------------------------------------------------------------------
# 2. Cross-Cohort Sensitivity Suite (Case-vs-GTEx + PCA-BE + Tech + NAT Bridge)
# ---------------------------------------------------------------------------

def _prepare_tech_covariates(
    tech_covs: Mapping[str, np.ndarray] | np.ndarray,
    subset_mask: np.ndarray,
    case_sub: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Extract and group-safely impute technical covariates (handling GTEx-only columns like SMTSISCH)."""
    if isinstance(tech_covs, Mapping):
        names = [str(k) for k in tech_covs.keys()]
        cols_raw = [np.asarray(v, dtype=np.float64).reshape(-1)[subset_mask] for v in tech_covs.values()]
    else:
        arr = np.asarray(tech_covs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        arr_sub = arr[subset_mask]
        names = [f"tech_{j}" for j in range(arr_sub.shape[1])]
        cols_raw = [arr_sub[:, j] for j in range(arr_sub.shape[1])]

    N_sub = int(np.sum(subset_mask))
    cols_clean: list[np.ndarray] = []
    for col in cols_raw:
        c = col.copy()
        fin = np.isfinite(c)
        if not np.any(fin):
            cols_clean.append(c)
            continue
        # Handle covariates measured in only one cohort (e.g. GTEx SMTSISCH/DTHHRDY):
        # center within the observed cohort and set missing cohort to 0 -> exact zero collinearity
        # with is_case while absorbing within-cohort technical variance!
        fin_case = fin & case_sub
        fin_ctrl = fin & (~case_sub)
        if np.any(fin_ctrl) and not np.any(fin_case):
            mu_ctrl = float(np.mean(c[fin_ctrl]))
            c = np.where(fin_ctrl, c - mu_ctrl, 0.0)
        elif np.any(fin_case) and not np.any(fin_ctrl):
            mu_case = float(np.mean(c[fin_case]))
            c = np.where(fin_case, c - mu_case, 0.0)
        elif not np.all(fin):
            # Partial missingness in one or both groups -> within-group mean impute
            if np.any(fin_case):
                c[case_sub & (~fin)] = float(np.mean(c[fin_case]))
            if np.any(fin_ctrl):
                c[(~case_sub) & (~fin)] = float(np.mean(c[fin_ctrl]))
        cols_clean.append(c)

    mat = np.column_stack(cols_clean) if cols_clean else np.zeros((N_sub, 0), dtype=np.float64)
    return mat, names


def cross_cohort_sensitivity_suite(
    counts: np.ndarray,
    is_case: np.ndarray,
    is_gtex_ctrl: np.ndarray,
    nat_mask: np.ndarray | None = None,
    tech_covs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    gamma_scale: float = 0.25,
    c_huber: float = 1.8,
    alpha: float = 0.05,
    artifact_ratio: float = 0.5,
    vif_max: float = 5.0,
    backend: str = "auto",
) -> dict[str, object]:
    """Four-arm cross-cohort sensitivity suite for Case-vs-External-Control (e.g. TCGA vs GTEx).

    Runs:
      1. Primary Case vs. GTEx `quickmaffs`.
      2. `PCA-BE` latent-factor adjusted Case vs. GTEx `quickmaffs`.
      3. Technical-covariate (`SMRIN`/`SMTSISCH`/`DTHHRDY`, etc.) adjusted `quickmaffs` when provided,
         with automatic within-cohort missingness handling + VIF collinearity guard.
      4. `NAT vs. GTEx` negative-control contrast when adjacent-normal (`nat_mask`) samples exist,
         flagging genes whose `|lfc_nat_vs_gtex| >= artifact_ratio * |lfc_case_vs_gtex|` with
         concordant sign as `collection_artifact_suspect`.
    """
    Y = np.asarray(counts, dtype=np.float64)
    G, N = Y.shape
    case_m = _validate_bool_mask(is_case, "is_case", N)
    gtex_m = _validate_bool_mask(is_gtex_ctrl, "is_gtex_ctrl", N)
    if len(case_m) != N or len(gtex_m) != N:
        raise ValueError("is_case and is_gtex_ctrl must match sample count N.")
    if np.any(case_m & gtex_m):
        raise ValueError("is_case and is_gtex_ctrl must be mutually exclusive.")
    if int(np.sum(case_m)) < 2 or int(np.sum(gtex_m)) < 2:
        raise ValueError("Need at least 2 case samples and 2 GTEx control samples.")

    cl_arr = _validate_unit_ids(clusters, "clusters") if clusters is not None else None

    # Subset for Case vs GTEx arms
    cg_mask = case_m | gtex_m
    Y_cg = Y[:, cg_mask]
    case_sub = case_m[cg_mask]
    N_cg = int(np.sum(cg_mask))
    X_base = np.column_stack([np.ones(N_cg, dtype=np.float64), case_sub.astype(np.float64)])
    c_base = np.array([0.0, 1.0], dtype=np.float64)
    grp_cg = case_sub.astype(np.int64)
    cl_cg = cl_arr[cg_mask] if cl_arr is not None else None

    # Arm 1: Primary Case vs GTEx
    primary = run_de(
        counts=Y_cg,
        X=X_base,
        contrast=c_base,
        groups=grp_cg,
        clusters=cl_cg,
        c_huber=c_huber,
        gamma_scale=gamma_scale,
        add_pca_be=False,
        case_mask=case_sub,
        ctrl_mask=~case_sub,
        col_names=["intercept", "is_case"],
        backend=backend,
    )

    # Arm 2: PCA-BE latent-adjusted Case vs GTEx
    pca_be_res = run_de(
        counts=Y_cg,
        X=X_base,
        contrast=c_base,
        groups=grp_cg,
        clusters=cl_cg,
        c_huber=c_huber,
        gamma_scale=gamma_scale,
        add_pca_be=True,
        case_mask=case_sub,
        ctrl_mask=~case_sub,
        col_names=["intercept", "is_case"],
        backend=backend,
    )

    # Arm 3: Technical-covariate adjusted Case vs GTEx (if provided)
    tech_res: dict[str, object] | None = None
    tech_guard: dict[str, object] | None = None
    if tech_covs is not None:
        from .composition import collinearity_guarded_covariates

        tech_mat, tech_names = _prepare_tech_covariates(tech_covs, cg_mask, case_sub)
        tech_guard = collinearity_guarded_covariates(X_base, tech_mat, tech_names, vif_max=vif_max)
        X_tech = tech_guard["X_augmented"]
        c_tech = np.zeros(X_tech.shape[1], dtype=np.float64)
        c_tech[1] = 1.0
        tech_res = run_de(
            counts=Y_cg,
            X=X_tech,
            contrast=c_tech,
            groups=grp_cg,
            clusters=cl_cg,
            c_huber=c_huber,
            gamma_scale=gamma_scale,
            add_pca_be=False,
            case_mask=case_sub,
            ctrl_mask=~case_sub,
            col_names=["intercept", "is_case"] + list(tech_guard["retained_names"]),
            backend=backend,
        )

    # Arm 4: NAT vs GTEx negative-control contrast
    nat_res: dict[str, object] | None = None
    artifact_suspect = np.zeros(G, dtype=bool)
    nat_to_case_ratio = np.full(G, np.nan, dtype=np.float64)
    n_nat = 0

    if nat_mask is not None:
        nat_m = _validate_bool_mask(nat_mask, "nat_mask", N)
        if len(nat_m) != N:
            raise ValueError("nat_mask length must match sample count N.")
        if np.any(nat_m & gtex_m):
            raise ValueError("nat_mask and is_gtex_ctrl must be mutually exclusive.")
        n_nat = int(np.sum(nat_m))
        if n_nat >= 3:
            ng_mask = nat_m | gtex_m
            Y_ng = Y[:, ng_mask]
            nat_sub = nat_m[ng_mask]
            N_ng = int(np.sum(ng_mask))
            X_ng = np.column_stack([np.ones(N_ng, dtype=np.float64), nat_sub.astype(np.float64)])
            c_ng = np.array([0.0, 1.0], dtype=np.float64)
            grp_ng = nat_sub.astype(np.int64)
            cl_ng = cl_arr[ng_mask] if cl_arr is not None else None

            nat_res = run_de(
                counts=Y_ng,
                X=X_ng,
                contrast=c_ng,
                groups=grp_ng,
                clusters=cl_ng,
                c_huber=c_huber,
                gamma_scale=gamma_scale,
                add_pca_be=False,
                case_mask=nat_sub,
                ctrl_mask=~nat_sub,
                col_names=["intercept", "is_nat"],
                backend=backend,
            )

            lfc_cg = primary["lfc_log2"]
            lfc_ng = nat_res["lfc_log2"]
            concordant = (lfc_ng * lfc_cg) > 0.0
            nonzero_cg = np.abs(lfc_cg) > 1e-6
            nat_to_case_ratio = np.where(nonzero_cg, lfc_ng / np.where(nonzero_cg, lfc_cg, 1.0), np.nan)
            artifact_suspect = concordant & nonzero_cg & (np.abs(lfc_ng) >= artifact_ratio * np.abs(lfc_cg))

    sig_prim_comp = np.isfinite(primary["q_comp"]) & (primary["q_comp"] <= alpha)
    sig_prim_scale = np.isfinite(primary["q_scale"]) & (primary["q_scale"] <= alpha)
    summary = {
        "n_case": int(np.sum(case_m)),
        "n_gtex_ctrl": int(np.sum(gtex_m)),
        "n_nat": n_nat,
        "n_sig_primary_comp": int(np.sum(sig_prim_comp)),
        "n_sig_primary_scale": int(np.sum(sig_prim_scale)),
        "n_sig_pca_be_scale": int(np.sum(np.isfinite(pca_be_res["q_scale"]) & (pca_be_res["q_scale"] <= alpha))),
        "k_pca_be": int(pca_be_res["pca_be"]["k_selected"]) if pca_be_res.get("pca_be") is not None else 0,
        "n_sig_tech_scale": (
            int(np.sum(np.isfinite(tech_res["q_scale"]) & (tech_res["q_scale"] <= alpha)))
            if tech_res is not None
            else None
        ),
        "n_artifact_suspect": int(np.sum(artifact_suspect)),
        "n_primary_sig_artifact_suspect": int(np.sum(sig_prim_comp & artifact_suspect)),
        "n_primary_scale_sig_artifact_suspect": int(np.sum(sig_prim_scale & artifact_suspect)),
    }

    return {
        "primary": primary,
        "pca_be": pca_be_res,
        "tech_adjusted": tech_res,
        "tech_collinearity_guard": tech_guard,
        "nat_vs_gtex": nat_res,
        "collection_artifact_suspect": artifact_suspect,
        "nat_to_case_lfc_ratio": nat_to_case_ratio,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# 3. TMT-Plex Proteomics Huberized Linear M-Estimator with Exact CR2 Sandwich
# ---------------------------------------------------------------------------


def _norm_ppf_scalar(p: float) -> float:
    """Exact inverse standard normal CDF for p in (0, 1) using math.erfc bisection (zero SciPy)."""
    if p <= 0.5:
        q = max(float(p), 1e-15)
        sign = -1.0
    else:
        q = max(1.0 - float(p), 1e-15)
        sign = 1.0
    lo, hi = 0.0, 9.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(mid * _INV_SQRT_2) > q:
            lo = mid
        else:
            hi = mid
    return sign * 0.5 * (lo + hi)


def _lowess_1d_trend(
    x: np.ndarray,
    y: np.ndarray,
    frac: float = 0.35,
    n_grid: int = 64,
    *,
    weights: np.ndarray | None = None,
    robust_iters: int = 1,
) -> np.ndarray:
    """Pure-NumPy tricube-weighted local linear regression (LOWESS) with bisquare robust passes.

    Rescales finite predictors to ``[0, 1]`` for exact unit invariance, evaluates on a quantile
    grid with linear interpolation (zero SciPy), and safely handles ``n < 20``, ties, constant
    ``x``, optional prior observation weights, and non-finite entries.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n_tot = x_arr.size
    if n_tot == 0:
        return np.empty(0, dtype=np.float64)

    fin = np.isfinite(x_arr) & np.isfinite(y_arr)
    w_prior: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        fin = fin & np.isfinite(w_arr) & (w_arr > 0.0)
        w_prior = w_arr
    n_fin = int(np.sum(fin))
    if n_fin == 0:
        return np.zeros(n_tot, dtype=np.float64)
    med_y = float(np.median(y_arr[fin]))
    if n_fin < 20:
        return np.full(n_tot, med_y, dtype=np.float64)

    xf = x_arr[fin]
    yf = y_arr[fin]
    order = np.argsort(xf, kind="mergesort")
    xs_raw = xf[order]
    ys = yf[order]
    ws_prior = w_prior[fin][order] if w_prior is not None else np.ones(n_fin, dtype=np.float64)
    xs_span = float(xs_raw[-1] - xs_raw[0])
    if xs_span <= 0.0 or not math.isfinite(xs_span):
        return np.full(n_tot, med_y, dtype=np.float64)
    xs = (xs_raw - xs_raw[0]) / xs_span

    n_pts = min(int(n_grid), max(12, n_fin // 20))
    qs = np.linspace(0.0, 1.0, max(n_pts, 2))
    grid = np.unique(np.quantile(xs, qs))
    if grid.size < 2:
        return np.full(n_tot, med_y, dtype=np.float64)

    k = min(n_fin, max(15, int(math.ceil(frac * n_fin))))
    g_pred = np.empty(grid.size, dtype=np.float64)
    rob_w = np.ones(n_fin, dtype=np.float64)
    fit_s = np.full(n_fin, med_y, dtype=np.float64)
    n_passes = max(1, int(robust_iters) + 1)

    for r_iter in range(n_passes):
        for j, x0 in enumerate(grid):
            d = np.abs(xs - x0)
            h = float(np.partition(d, k - 1)[k - 1]) if k < n_fin else float(np.max(d))
            h = max(h, 1e-12)
            u = np.clip(d / h, 0.0, 1.0)
            tricube = (1.0 - u * u * u) ** 3
            w = tricube * ws_prior * rob_w
            sw = float(np.sum(w))
            if sw <= 1e-15:
                w = tricube * ws_prior
                sw = float(np.sum(w))
            if sw <= 1e-15:
                g_pred[j] = med_y
                continue
            dx = xs - x0
            xbar = float(np.sum(w * dx)) / sw
            ybar = float(np.sum(w * ys)) / sw
            dx_c = dx - xbar
            sxx_c = float(np.sum(w * dx_c * dx_c))
            if sxx_c > 1e-12 * sw * max(h * h, 1e-12):
                slope = float(np.sum(w * dx_c * (ys - ybar))) / sxx_c
                g_pred[j] = ybar - slope * xbar
            else:
                g_pred[j] = ybar
        fit_s = np.interp(xs, grid, g_pred)
        if r_iter + 1 < n_passes:
            res = np.abs(ys - fit_s)
            mad = float(np.median(res))
            if mad > 1e-12:
                ru = np.clip(res / (6.0 * mad), 0.0, 1.0)
                rob_w = (1.0 - ru * ru) ** 2

    out = np.full(n_tot, med_y, dtype=np.float64)
    fit_fin = np.empty(n_fin, dtype=np.float64)
    fit_fin[order] = fit_s
    out[fin] = fit_fin
    return out


def _digamma_scalar(x: float) -> float:
    """Exact scalar digamma psi(x) for x > 0 using recurrence + Bernoulli series (pure math, <1e-15 err)."""
    res = 0.0
    v = float(x)
    while v < 12.0:
        res -= 1.0 / v
        v += 1.0
    inv = 1.0 / v
    inv2 = inv * inv
    return (
        res
        + math.log(v)
        - 0.5 * inv
        - inv2
        * (
            (1.0 / 12.0)
            - inv2
            * (
                (1.0 / 120.0)
                - inv2 * ((1.0 / 252.0) - inv2 * ((1.0 / 240.0) - inv2 * ((1.0 / 132.0) - inv2 * (691.0 / 32760.0))))
            )
        )
    )


def _trigamma_scalar(x: float) -> float:
    """Exact scalar trigamma psi_1(x) for x > 0 using recurrence + Bernoulli series (pure math, <1e-15 err)."""
    res = 0.0
    v = float(x)
    while v < 12.0:
        res += 1.0 / (v * v)
        v += 1.0
    inv = 1.0 / v
    inv2 = inv * inv
    return (
        res
        + inv
        + 0.5 * inv2
        + inv2
        * inv
        * (
            (1.0 / 6.0)
            - inv2
            * (
                (1.0 / 30.0)
                - inv2 * ((1.0 / 42.0) - inv2 * ((1.0 / 30.0) - inv2 * ((5.0 / 66.0) - inv2 * (691.0 / 2730.0))))
            )
        )
    )


def _smyth_d0_fast(ratio_sm: np.ndarray, df_eff: np.ndarray) -> float:
    """Fast scalar-bisection Smyth (2004) §6.2 d0 matching _smyth_eb_parameters_pure to <1e-14."""
    r_v = np.asarray(ratio_sm, dtype=np.float64).ravel()
    df_v = np.maximum(np.asarray(df_eff, dtype=np.float64).ravel(), 1.0)
    if r_v.size < 2:
        return 1e6
    half_d = 0.5 * df_v
    e_g = np.log(np.maximum(r_v, 1e-300)) - _digamma_np(half_d) + np.log(half_d)
    var_e = float(np.var(e_g, ddof=1))
    exp_var = float(np.mean(_trigamma_np(half_d)))
    excess_var = var_e - exp_var
    if excess_var <= 2e-6:
        return 1e6
    d0_min = 1e-3
    d0_max = 1e6
    if _trigamma_scalar(0.5 * d0_min) <= excess_var:
        return d0_min
    if _trigamma_scalar(0.5 * d0_max) >= excess_var:
        return d0_max
    lo_l = math.log(d0_min)
    hi_l = math.log(d0_max)
    for _ in range(48):
        mid_l = 0.5 * (lo_l + hi_l)
        if _trigamma_scalar(0.5 * math.exp(mid_l)) > excess_var:
            lo_l = mid_l
        else:
            hi_l = mid_l
    return math.exp(0.5 * (lo_l + hi_l))


def _compute_gated_arm_attenuation(
    r0: np.ndarray,
    r1: np.ndarray,
    ls2_0: np.ndarray,
    ls2_1: np.ndarray,
    df0: np.ndarray,
    df1: np.ndarray,
    rho: np.ndarray,
    d0_arm: np.ndarray | float,
    is_stratified_multi: bool,
    tau: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-arm Phipson attenuation with gated small-df (df_arm <= 2, single-stratum) heterogeneity check.

    Preserves full heteroscedastic + multi-stratum protection on stratified (S >= 2) and larger-n
    designs, while preventing noisy F(2, 2) arm variance ratios on small-n single-stratum designs
    from collapsing df_eff unless strong evidence of variance heterogeneity is present.
    """
    ap0 = _phipson_arm_attenuation(r0, df0, d0_arm)
    ap1 = _phipson_arm_attenuation(r1, df1, d0_arm)
    d0_pos = np.asarray(d0_arm, dtype=np.float64) > 0.0
    if is_stratified_multi:
        uncoupled = rho < (1.0 - 1e-6)
        st1 = np.maximum((df1 * r1 + d0_arm) / np.maximum(df1 + d0_arm, 1e-300), 1e-300)
        st0 = np.maximum((df0 * r0 + d0_arm) / np.maximum(df0 + d0_arm, 1e-300), 1e-300)
        p_h0 = np.where(
            uncoupled & (r0 > 0.0) & d0_pos,
            np.asarray(f_sf(r0 / st1, df0, np.maximum(df1 + d0_arm, 1e-6)), dtype=np.float64),
            1.0,
        )
        p_h1 = np.where(
            uncoupled & (r1 > 0.0) & d0_pos,
            np.asarray(f_sf(r1 / st0, df1, np.maximum(df0 + d0_arm, 1e-6)), dtype=np.float64),
            1.0,
        )
        return np.minimum(ap0, _phipson_tail_ratio(p_h0)), np.minimum(ap1, _phipson_tail_ratio(p_h1))

    # Single-stratum (or unstratified): compute chi-squared heterogeneity attenuation a0_het, a1_het
    dl0 = np.where(r0 > 0.0, np.log(np.maximum(r0, 1e-300)), -np.inf)
    dl1 = np.where(r1 > 0.0, np.log(np.maximum(r1, 1e-300)), -np.inf)
    dlh0 = np.where(
        np.isfinite(dl0),
        dl0 - np.maximum(0.0, np.where(np.isfinite(dl1), dl1, 0.0)),
        -np.inf,
    )
    dlh1 = np.where(
        np.isfinite(dl1),
        dl1 - np.maximum(0.0, np.where(np.isfinite(dl0), dl0, 0.0)),
        -np.inf,
    )
    rh0 = np.where(np.isfinite(dlh0), np.exp(np.clip(dlh0, -700.0, 700.0)), 0.0)
    rh1 = np.where(np.isfinite(dlh1), np.exp(np.clip(dlh1, -700.0, 700.0)), 0.0)
    p_h0 = np.where(rh0 > 0.0, np.asarray(f_sf(rh0, df0, np.inf), dtype=np.float64), 1.0)
    p_h1 = np.where(rh1 > 0.0, np.asarray(f_sf(rh1, df1, np.inf), dtype=np.float64), 1.0)
    tau_het = min(1.0, 2.0 * float(tau))
    a0_het = np.minimum(ap0, np.minimum(1.0, p_h0 / tau_het))
    a1_het = np.minimum(ap1, np.minimum(1.0, p_h1 / tau_het))

    small_df = (df0 <= 2.0 + 1e-6) & (df1 <= 2.0 + 1e-6) & (rho < 1e-6)
    if not np.any(small_df):
        return a0_het, a1_het

    both_fin = np.isfinite(ls2_0) & np.isfinite(ls2_1)
    any_fin = np.isfinite(ls2_0) | np.isfinite(ls2_1)
    ls2_0_f = np.where(both_fin, ls2_0, 0.0)
    ls2_1_f = np.where(both_fin, ls2_1, 0.0)
    d_ls = np.abs(ls2_0_f - ls2_1_f)
    f_hi = np.where(both_fin, np.exp(np.clip(d_ls, 0.0, 700.0)), np.where(any_fin, np.inf, 1.0))
    ge_0 = np.where(both_fin, ls2_0 >= ls2_1, np.isfinite(ls2_0))
    d_num = np.where(ge_0, df0, df1)
    d_den = np.where(ge_0, df1, df0)
    p_f2 = np.where(
        both_fin,
        np.minimum(1.0, 2.0 * np.asarray(f_sf(f_hi, d_num, d_den), dtype=np.float64)),
        np.where(any_fin, 0.0, 1.0),
    )
    sm_fin = small_df & both_fin
    n_sm = int(np.sum(sm_fin))
    has_glob_het = False
    if n_sm >= 20:
        frac_het05 = float(np.mean(p_f2[sm_fin] < 0.05))
        z_glob_het = (frac_het05 - 0.05) / math.sqrt(0.05 * 0.95 / float(n_sm))
        has_glob_het = z_glob_het > 3.0
    if has_glob_het:
        return a0_het, a1_het

    st1_s = np.maximum((df1 * r1 + d0_arm) / np.maximum(df1 + d0_arm, 1e-300), 1e-300)
    st0_s = np.maximum((df0 * r0 + d0_arm) / np.maximum(df0 + d0_arm, 1e-300), 1e-300)
    pb0 = np.where(
        (r0 > 0.0) & d0_pos,
        np.asarray(f_sf(r0 / st1_s, df0, np.maximum(df1 + d0_arm, 1e-6)), dtype=np.float64),
        1.0,
    )
    pb1 = np.where(
        (r1 > 0.0) & d0_pos,
        np.asarray(f_sf(r1 / st0_s, df1, np.maximum(df0 + d0_arm, 1e-6)), dtype=np.float64),
        1.0,
    )
    het_flag = (p_f2 < 1e-3) | (np.minimum(pb0, pb1) < 1e-4)
    use_pooled_ap = small_df & (~het_flag)
    if np.any(use_pooled_ap):
        df_tot = df0 + df1
        r_pool = (df0 * r0 + df1 * r1) / np.maximum(df_tot, 1e-300)
        ap_pool = _phipson_arm_attenuation(r_pool, df_tot, d0_arm)
        return np.where(use_pooled_ap, ap_pool, a0_het), np.where(use_pooled_ap, ap_pool, a1_het)
    return a0_het, a1_het


def _mix_log_f_winsor_moments(
    bin_dfs: np.ndarray,
    bin_ws: np.ndarray,
    d0_try: float,
    lo_q: float,
    hi_q: float,
    n_pts: int = 512,
    *,
    _precomp: tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None = None,
) -> tuple[float, float]:
    """Exact Winsorized mean & variance of bias-centered log-F mixture z = log F(df_b, d0) - psi(df_b/2) + log(df_b/2)."""
    if _precomp is not None:
        ab_arr, wb_arr, dig_ab, a_min, trig_amin = _precomp
    else:
        ab_arr = 0.5 * np.asarray(bin_dfs, dtype=np.float64)
        wb_arr = np.asarray(bin_ws, dtype=np.float64)
        dig_ab = np.array([_digamma_scalar(float(a)) for a in ab_arr], dtype=np.float64)
        a_min = float(np.min(ab_arr))
        trig_amin = _trigamma_scalar(a_min)
    b_val = 0.5 * float(d0_try)
    log_b = math.log(b_val)
    mu0 = _digamma_scalar(b_val) - log_b
    sd_max = math.sqrt(max(trig_amin + _trigamma_scalar(b_val), 1e-12))
    z_lo = -mu0 - max(10.0 * sd_max, 22.0 / max(a_min, 0.25))
    z_hi = -mu0 + max(10.0 * sd_max, 22.0 / max(b_val, 0.25))
    z_grid = np.linspace(z_lo, z_hi, n_pts)
    dz = z_grid[1] - z_grid[0]
    shift_b = log_b - dig_ab
    t_b = z_grid[None, :] - shift_b[:, None]
    lp = ab_arr[:, None] * t_b - (ab_arr[:, None] + b_val) * np.logaddexp(0.0, t_b)
    lp -= np.max(lp, axis=1, keepdims=True)
    w_b = np.exp(lp)
    w_sum = np.sum(w_b, axis=1, keepdims=True)
    w_b = np.divide(w_b, w_sum, out=np.zeros_like(w_b), where=w_sum > 0.0)
    p_mix = wb_arr @ w_b
    tot_p = float(np.sum(p_mix))
    if tot_p <= 0.0:
        return 0.0, 0.0
    p_mix /= tot_p
    cdf_hi = np.cumsum(p_mix)
    edges = np.concatenate([[z_grid[0] - 0.5 * dz], z_grid + 0.5 * dz])
    cdf_edges = np.concatenate([[0.0], cdf_hi])
    zl = float(np.interp(lo_q, cdf_edges, edges))
    zh = float(np.interp(1.0 - hi_q, cdf_edges, edges))
    zw = np.clip(z_grid, zl, zh)
    m_w = float(np.sum(p_mix * zw))
    v_w = float(np.sum(p_mix * (zw - m_w) ** 2))
    return m_w, v_w


def _smyth_eb_robust(
    s2: np.ndarray,
    df: np.ndarray,
    robust: bool = True,
    winsor_tail: tuple[float, float] = (0.05, 0.10),
    d0_cap: float = 50.0,
    compute_per_gene_d0: bool = True,
    _moments_cache: dict[Any, Any] | None = None,
    _need_s0: bool = True,
) -> tuple[float, float, np.ndarray]:
    """Exact Smyth (2004) + Phipson et al. (2016) Winsorized log-F EB prior & empirical tail-rank d0_g.

    Jointly filters finite positive ``(s2, df)`` pairs, matches exact mixture Winsorized log-F
    moments across equal or heterogeneous ``df`` (zero SciPy), and applies Phipson et al. (2016)
    empirical upper-tail rank ``d_{0g}`` reduction to hyper-variable outliers. Falls back to the
    standard Smyth prior when fewer than 30 finite positive features are available.
    """
    s2_arr = np.asarray(s2, dtype=np.float64).ravel()
    df_arr = np.asarray(df, dtype=np.float64).ravel()
    n = s2_arr.size
    if n == 0:
        return 0.0, 1.0, np.empty(0, dtype=np.float64)
    if df_arr.size != n:
        raise ValueError(f"s2 (len={n}) and df (len={df_arr.size}) must have equal length.")

    valid = np.isfinite(s2_arr) & (s2_arr > 0.0) & np.isfinite(df_arr) & (df_arr > 0.0)
    nv = int(np.sum(valid))
    if nv < 2:
        return 0.0, 1.0, np.zeros(n, dtype=np.float64)

    s2_v = s2_arr[valid]
    df_v = np.maximum(df_arr[valid], 1.0)
    if (not robust) or nv < 30:
        d0, s0, _ = _smyth_eb_parameters_pure(s2_v, df_v)
        d0_c = min(float(d0), float(d0_cap))
        return d0_c, float(s0), np.where(valid, d0_c, 0.0)

    lo_q, hi_q = float(winsor_tail[0]), float(winsor_tail[1])
    log_s2 = np.log(np.maximum(s2_v, 1e-300))
    half_d = 0.5 * df_v
    z_v = log_s2 - _digamma_np(half_d) + np.log(half_d)
    lo_v = float(np.quantile(z_v, lo_q))
    hi_v = float(np.quantile(z_v, 1.0 - hi_q))
    zw = np.clip(z_v, lo_v, hi_v)
    emp_mu = float(np.mean(zw))
    emp_var = float(np.var(zw, ddof=1))

    # Build continuous representative df strata (1 bin if uniform, else <=8 deduplicated chunks)
    df_med = float(np.median(df_v))
    if float(np.max(df_v) - np.min(df_v)) <= 1e-8 * max(df_med, 1.0):
        bin_dfs = np.array([df_med], dtype=np.float64)
        bin_ws = np.array([1.0], dtype=np.float64)
    else:
        chunks = np.array_split(np.sort(df_v), 8)
        raw_dfs = np.array([float(np.median(ch)) for ch in chunks if ch.size > 0], dtype=np.float64)
        raw_ws = np.array([float(ch.size) / float(nv) for ch in chunks if ch.size > 0], dtype=np.float64)
        uniq_dfs, inv_u = np.unique(raw_dfs, return_inverse=True)
        bin_dfs = uniq_dfs
        bin_ws = np.bincount(inv_u, weights=raw_ws, minlength=uniq_dfs.size).astype(np.float64)

    ab_arr = 0.5 * bin_dfs
    a_min = float(np.min(ab_arr))
    precomp = (
        ab_arr,
        bin_ws,
        np.array([_digamma_scalar(float(a)) for a in ab_arr], dtype=np.float64),
        a_min,
        _trigamma_scalar(a_min),
    )

    c_key = (
        (tuple(bin_dfs.tolist()), tuple(bin_ws.tolist()), lo_q, hi_q)
        if _moments_cache is not None
        else None
    )
    if _moments_cache is not None and c_key in _moments_cache:
        v_inf, v_min, log_grid, v_grid = _moments_cache[c_key]
    elif _moments_cache is not None:
        log_grid = np.linspace(math.log(1e-2), math.log(1e6), 25)
        v_grid = np.array(
            [_mix_log_f_winsor_moments(bin_dfs, bin_ws, math.exp(float(lv)), lo_q, hi_q, _precomp=precomp)[1] for lv in log_grid],
            dtype=np.float64,
        )
        v_min = float(v_grid[0])
        v_inf = float(v_grid[-1])
        _moments_cache[c_key] = (v_inf, v_min, log_grid, v_grid)
    else:
        _, v_inf = _mix_log_f_winsor_moments(bin_dfs, bin_ws, 1e6, lo_q, hi_q, _precomp=precomp)
        _, v_min = _mix_log_f_winsor_moments(bin_dfs, bin_ws, 1e-2, lo_q, hi_q, _precomp=precomp)
        log_grid = None
        v_grid = None

    if emp_var <= v_inf + 1e-9:
        d0 = 1e6
    elif emp_var >= v_min:
        d0 = 1e-2
    else:
        if log_grid is not None and v_grid is not None:
            # v_grid is monotonically non-increasing in log_d0
            idx_hi = int(np.searchsorted(-v_grid, -emp_var))
            idx_hi = max(1, min(idx_hi, int(log_grid.size) - 1))
            lo_l = float(log_grid[idx_hi - 1])
            hi_l = float(log_grid[idx_hi])
            n_bis = 16
        else:
            lo_l, hi_l = math.log(1e-2), math.log(1e6)
            n_bis = 28
        for _ in range(n_bis):
            mid_l = 0.5 * (lo_l + hi_l)
            _, vm = _mix_log_f_winsor_moments(bin_dfs, bin_ws, math.exp(mid_l), lo_q, hi_q, _precomp=precomp)
            if vm > emp_var:
                lo_l = mid_l
            else:
                hi_l = mid_l
        d0 = math.exp(0.5 * (lo_l + hi_l))

    if _need_s0 or compute_per_gene_d0:
        mu_th, _ = _mix_log_f_winsor_moments(bin_dfs, bin_ws, d0, lo_q, hi_q, _precomp=precomp)
        s0 = float(np.clip(math.exp(np.clip(emp_mu - mu_th, -700.0, 700.0)), 0.01, 100.0))
    else:
        s0 = 1.0
    d0_c = min(float(d0), float(d0_cap))
    if not compute_per_gene_d0:
        return d0_c, s0, np.where(valid, d0_c, 0.0)

    # Phipson et al. (2016) empirical tail-rank hyper-variable outlier protection:
    # for upper-tail features whose F(df_g, d0) survival p_upper is strictly smaller than
    # their expected order-statistic tail probability r_g = (rank - 0.5) / nv, solve for the
    # reduced feature-specific prior df d0_g <= d0 such that P(F(df_g, d0_g) >= s2_g / s0) = r_g.
    f_stat = np.maximum(s2_v / max(s0, 1e-300), 1e-12)
    p_upper = np.asarray(f_sf(f_stat, df_v, np.full(nv, max(d0_c, 1e-3))), dtype=np.float64)
    order_desc = np.argsort(p_upper, kind="mergesort")
    ranks_desc = np.empty(nv, dtype=np.float64)
    ranks_desc[order_desc] = (np.arange(nv, dtype=np.float64) + 0.5) / float(nv)
    d0_v = np.full(nv, d0_c, dtype=np.float64)
    out_mask = np.isfinite(p_upper) & (f_stat > 1.0) & (p_upper < ranks_desc) & (p_upper < 0.05)
    for i in np.flatnonzero(out_mask):
        target_p = float(ranks_desc[i])
        fi = float(f_stat[i])
        dfi = float(df_v[i])
        if float(f_sf(fi, dfi, 1e-3)) <= target_p:
            d0_v[i] = 0.0
        else:
            lo_o, hi_o = math.log(1e-3), math.log(max(d0_c, 1e-3))
            for _ in range(20):
                mid_o = 0.5 * (lo_o + hi_o)
                if float(f_sf(fi, dfi, math.exp(mid_o))) > target_p:
                    lo_o = mid_o
                else:
                    hi_o = mid_o
            d0_v[i] = math.exp(0.5 * (lo_o + hi_o))

    out_d0 = np.zeros(n, dtype=np.float64)
    out_d0[valid] = d0_v
    return d0_c, s0, out_d0


def _pava_nonincreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact O(B) weighted Pool Adjacent Violators Algorithm for monotone non-increasing fit."""
    vals = np.asarray(values, dtype=np.float64)
    wts = np.asarray(weights, dtype=np.float64)
    n = vals.size
    if n <= 1:
        return vals.copy()
    # Stack of merged blocks: (sum_wv, sum_w, start_idx, end_idx)
    block_wv: list[float] = []
    block_w: list[float] = []
    block_cnt: list[int] = []
    for i in range(n):
        w_i = max(float(wts[i]), 1e-12)
        v_i = float(vals[i])
        block_wv.append(w_i * v_i)
        block_w.append(w_i)
        block_cnt.append(1)
        while len(block_wv) >= 2:
            mean_prev = block_wv[-2] / block_w[-2]
            mean_curr = block_wv[-1] / block_w[-1]
            if mean_prev < mean_curr:
                block_wv[-2] += block_wv[-1]
                block_w[-2] += block_w[-1]
                block_cnt[-2] += block_cnt[-1]
                block_wv.pop()
                block_w.pop()
                block_cnt.pop()
            else:
                break
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for wv, w, cnt in zip(block_wv, block_w, block_cnt):
        out[pos : pos + cnt] = wv / w
        pos += cnt
    return out


def _huber_location_1d(z: np.ndarray, c: float = 1.8, max_iter: int = 15) -> float:
    """Shift- and scale-equivariant 1D Huber M-location (zero SciPy)."""
    z_arr = np.asarray(z, dtype=np.float64)
    z_fin = z_arr[np.isfinite(z_arr)]
    if z_fin.size == 0:
        return 0.0
    med = float(np.median(z_fin))
    mad = 1.4826 * float(np.median(np.abs(z_fin - med)))
    if not (math.isfinite(mad) and mad > 1e-12):
        return float(np.mean(z_fin))
    mu = med
    for _ in range(max_iter):
        r = (z_fin - mu) / mad
        abs_r = np.abs(r)
        w = np.where(abs_r <= c, 1.0, c / np.maximum(abs_r, 1e-12))
        sw = float(np.sum(w))
        if sw <= 0.0:
            break
        mu_new = float(np.sum(w * z_fin) / sw)
        if abs(mu_new - mu) <= 1e-10 * (1.0 + mad):
            mu = mu_new
            break
        mu = mu_new
    return mu


def _fit_2d_ak_eb_surface(
    log_s2_fit: np.ndarray,
    df_fit: np.ndarray,
    abund_fit: np.ndarray,
    abund_all: np.ndarray,
    k_eff_fit: np.ndarray | None,
    k_eff_all: np.ndarray | None,
    *,
    log_base_fit: np.ndarray | None = None,
    log_base_all: np.ndarray | None = None,
    eb_trend: bool = True,
    eb_robust: bool = True,
    d0_cap: float = 50.0,
    d0_combine: str = "min",
    d0_k_cap: float | None = None,
    cap_d0_at_global: bool = False,
    smyth_mean_adjust: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """2D (A_g, log K_g^eff) DEqMS-generalized trended robust Smyth EB variance surface.

    Models ``log s_0^2(A_g, log K_g^eff) = log_base + f_K(log K_g^eff) + f_A(A_g) + log s_{0,rel}^2``
    with ``f_K`` strictly monotone non-increasing in ``K_g^eff`` (weighted PAVA on tie-safe bins
    that explicitly isolate single-precursor proteins ``K_eff <= 1.25``) and ``d_0(log K_g^eff)``
    strictly monotone non-decreasing in ``K_g^eff``. Reduces identically to 1D ``A_g``-trended EB
    when ``k_eff_fit is None`` or has negligible spread. Zero SciPy dependency.

    Returns ``(log_s0_all, d0_all, d0_global, surface_meta)``.
    """
    n_eb = int(log_s2_fit.size)
    m_all = int(abund_all.size)
    lb_fit = np.zeros(n_eb, dtype=np.float64) if log_base_fit is None else np.asarray(log_base_fit, dtype=np.float64)
    lb_all = np.zeros(m_all, dtype=np.float64) if log_base_all is None else np.asarray(log_base_all, dtype=np.float64)
    cap_use = float(d0_cap)
    cap_k = float(d0_cap if d0_k_cap is None else d0_k_cap)

    ls2_res = log_s2_fit - lb_fit
    half_d = 0.5 * np.maximum(df_fit, 1.0)
    z_bc = ls2_res - _digamma_np(half_d) + np.log(half_d)

    # 1. Monotone non-increasing f_K(log K_eff) on tie-safe bins (isolating K_eff <= 1.25)
    has_k_var = False
    u_fit = np.zeros(n_eb, dtype=np.float64)
    u_all = np.zeros(m_all, dtype=np.float64)
    u_med = 0.0
    bin_masks: list[np.ndarray] = []
    u_centers = np.zeros(0, dtype=np.float64)
    f_k_fit = np.zeros(n_eb, dtype=np.float64)
    f_k_all = np.zeros(m_all, dtype=np.float64)
    fk_iso = np.zeros(0, dtype=np.float64)

    if k_eff_fit is not None and k_eff_all is not None and n_eb >= 30:
        kf = np.asarray(k_eff_fit, dtype=np.float64)
        ka = np.asarray(k_eff_all, dtype=np.float64)
        fin_kf = np.isfinite(kf) & (kf > 0.0)
        if int(np.sum(fin_kf)) >= 30:
            u_raw_f = np.log(np.maximum(kf[fin_kf], 1e-6))
            if float(np.max(u_raw_f) - np.min(u_raw_f)) > 1e-6:
                u_med = float(np.median(u_raw_f))
                u_fit = np.where(fin_kf, np.log(np.maximum(np.where(fin_kf, kf, 1.0), 1e-6)), u_med)
                fin_ka = np.isfinite(ka) & (ka > 0.0)
                u_all = np.where(fin_ka, np.log(np.maximum(np.where(fin_ka, ka, 1.0), 1e-6)), u_med)
                min_bin = max(15, min(50, n_eb // 10))
                low_atom = fin_kf & (kf <= 1.25)
                n_low = int(np.sum(low_atom))
                n_hi = n_eb - n_low
                cand_bins: list[np.ndarray] = []
                if n_low >= min_bin and n_hi >= min_bin:
                    cand_bins.append(low_atom)
                    hi_mask = ~low_atom
                    u_hi = u_fit[hi_mask]
                    n_q_hi = min(6, max(1, n_hi // max(min_bin, 80)))
                    if n_q_hi == 1:
                        cand_bins.append(hi_mask)
                    else:
                        edges = np.quantile(u_hi, np.linspace(0.0, 1.0, n_q_hi + 1))
                        edges = np.unique(edges)
                        if edges.size < 2:
                            cand_bins.append(hi_mask)
                        elif edges.size == 2:
                            mid_u = 0.5 * (float(edges[0]) + float(edges[1]))
                            b0 = hi_mask & (u_fit <= mid_u)
                            b1 = hi_mask & (u_fit > mid_u)
                            if int(np.sum(b0)) >= min_bin and int(np.sum(b1)) >= min_bin:
                                cand_bins.extend([b0, b1])
                            else:
                                cand_bins.append(hi_mask)
                        else:
                            for bi in range(edges.size - 1):
                                if bi == edges.size - 2:
                                    bm = hi_mask & (u_fit >= edges[bi]) & (u_fit <= edges[bi + 1])
                                else:
                                    bm = hi_mask & (u_fit >= edges[bi]) & (u_fit < edges[bi + 1])
                                if np.any(bm):
                                    cand_bins.append(bm)
                else:
                    n_q = min(7, max(2, n_eb // max(min_bin, 80)))
                    edges = np.unique(np.quantile(u_fit, np.linspace(0.0, 1.0, n_q + 1)))
                    if edges.size >= 3:
                        for bi in range(edges.size - 1):
                            if bi == edges.size - 2:
                                bm = (u_fit >= edges[bi]) & (u_fit <= edges[bi + 1])
                            else:
                                bm = (u_fit >= edges[bi]) & (u_fit < edges[bi + 1])
                            if np.any(bm):
                                cand_bins.append(bm)
                    elif edges.size == 2:
                        mid_u = 0.5 * (float(edges[0]) + float(edges[1]))
                        b0 = u_fit <= mid_u
                        b1 = ~b0
                        if int(np.sum(b0)) >= min_bin and int(np.sum(b1)) >= min_bin:
                            cand_bins = [b0, b1]

                # Merge any under-sized bins with neighbor and enforce strictly increasing bin centers
                merged: list[np.ndarray] = []
                for bm in cand_bins:
                    if merged and int(np.sum(bm)) < min_bin:
                        merged[-1] = merged[-1] | bm
                    else:
                        merged.append(bm.copy())
                if len(merged) >= 2 and int(np.sum(merged[0])) < min_bin:
                    merged[1] = merged[0] | merged[1]
                    merged.pop(0)

                # Filter strictly increasing centers
                clean_bins: list[np.ndarray] = []
                clean_centers: list[float] = []
                for bm in merged:
                    uc = float(np.median(u_fit[bm]))
                    if clean_centers and uc <= clean_centers[-1] + 1e-8:
                        clean_bins[-1] = clean_bins[-1] | bm
                        clean_centers[-1] = float(np.median(u_fit[clean_bins[-1]]))
                    else:
                        clean_bins.append(bm)
                        clean_centers.append(uc)

                if len(clean_bins) >= 2:
                    has_k_var = True
                    bin_masks = clean_bins
                    u_centers = np.asarray(clean_centers, dtype=np.float64)
                    mu_b = np.array([_huber_location_1d(z_bc[bm]) for bm in bin_masks], dtype=np.float64)
                    w_b = np.array([float(np.sum(bm)) for bm in bin_masks], dtype=np.float64)
                    fk_iso = _pava_nonincreasing(mu_b, w_b)
                    # Center f_K so f_K + f_A decomposition stays well-conditioned
                    fk_ref = float(np.sum(fk_iso * w_b) / np.sum(w_b))
                    fk_iso = fk_iso - fk_ref
                    f_k_fit = np.interp(u_fit, u_centers, fk_iso)
                    f_k_all = np.interp(u_all, u_centers, fk_iso)

    # 2. Smooth abundance trend f_A(A_g) on K-detrended residuals (or constant median if eb_trend=False)
    ab_s = np.zeros(0, dtype=np.float64)
    fa_s = np.zeros(0, dtype=np.float64)
    ab_med = 0.0
    if eb_trend:
        z_a = z_bc - f_k_fit
        fin_ab = np.isfinite(abund_fit)
        if int(np.sum(fin_ab)) >= 20:
            ab_med = float(np.median(abund_fit[fin_ab]))
            ab_fill = np.where(fin_ab, abund_fit, ab_med)
            f_a_fit = _lowess_1d_trend(ab_fill, z_a, frac=0.35)
            ord_ab = np.argsort(ab_fill, kind="mergesort")
            ab_s = ab_fill[ord_ab]
            fa_s = f_a_fit[ord_ab]
            f_a_all = np.interp(
                np.where(np.isfinite(abund_all), abund_all, ab_med),
                ab_s,
                fa_s,
            )
        else:
            med_za = float(np.median(z_a)) if z_a.size > 0 else 0.0
            f_a_fit = np.full(n_eb, med_za, dtype=np.float64)
            f_a_all = np.full(m_all, med_za, dtype=np.float64)
    else:
        med_res = float(np.median(ls2_res - f_k_fit)) if n_eb > 0 else 0.0
        f_a_fit = np.full(n_eb, med_res, dtype=np.float64)
        f_a_all = np.full(m_all, med_res, dtype=np.float64)

    trend_fit = f_k_fit + f_a_fit
    trend_all = f_k_all + f_a_all
    rel_fit = np.exp(np.clip(ls2_res - trend_fit, -700.0, 700.0))

    mom_cache: dict[Any, Any] = {}
    d0_win_g, s0_rel_g, _ = _smyth_eb_robust(
        rel_fit, df_fit, robust=eb_robust, d0_cap=cap_use, compute_per_gene_d0=False, _moments_cache=mom_cache
    )
    if eb_robust and d0_combine != "winsor":
        d0_sm_g = _smyth_d0_fast(rel_fit, df_fit)
        if d0_combine == "geom":
            d0_global = max(0.0, min(math.sqrt(max(float(d0_win_g), 0.0) * max(float(d0_sm_g), 0.0)), cap_use))
        else:
            d0_global = max(0.0, min(float(d0_win_g), float(d0_sm_g), cap_use))
    else:
        d0_global = max(0.0, min(float(d0_win_g), cap_use))

    log_s0_rel = math.log(max(float(s0_rel_g), 1e-300))

    # 3. Monotone non-decreasing d_0(log K_eff) across K-bins
    d0_iso = np.zeros(0, dtype=np.float64)
    if has_k_var and d0_global > 0.0:
        eff_cap_k = min(cap_k, d0_global) if cap_d0_at_global else cap_k
        d0_bins = np.empty(len(bin_masks), dtype=np.float64)
        w_bins = np.empty(len(bin_masks), dtype=np.float64)
        for bi, bm in enumerate(bin_masks):
            rb = rel_fit[bm]
            dfb = df_fit[bm]
            w_bins[bi] = float(rb.size)
            d0_wb, _, _ = _smyth_eb_robust(
                rb,
                dfb,
                robust=eb_robust,
                d0_cap=eff_cap_k,
                compute_per_gene_d0=False,
                _moments_cache=mom_cache,
                _need_s0=False,
            )
            if eb_robust and d0_combine != "winsor":
                d0_sb = _smyth_d0_fast(rb, dfb)
                if d0_combine == "geom":
                    d0_b = max(0.0, min(math.sqrt(max(float(d0_wb), 0.0) * max(float(d0_sb), 0.0)), eff_cap_k))
                else:
                    d0_b = max(0.0, min(float(d0_wb), float(d0_sb), eff_cap_k))
            else:
                d0_b = max(0.0, min(float(d0_wb), eff_cap_k))
            d0_bins[bi] = d0_b
        # Monotone non-decreasing in K <=> -d0_bins is monotone non-increasing in K
        d0_iso = -_pava_nonincreasing(-d0_bins, w_bins)
        d0_iso = np.clip(d0_iso, 0.0, eff_cap_k)
        # Optional Smyth heavy-tail prior-mean adjustment c(d0_k) - c(d0_g) >= 0 (strictly non-increasing in K!)
        if smyth_mean_adjust > 0.0:
            c_bins = np.log(0.5 * np.maximum(d0_iso, 0.5)) - _digamma_np(0.5 * np.maximum(d0_iso, 0.5))
            c_glob = math.log(0.5 * max(d0_global, 0.5)) - float(_digamma_np(0.5 * max(d0_global, 0.5)))
            fk_iso = fk_iso + float(smyth_mean_adjust) * np.maximum(0.0, c_bins - c_glob)
            f_k_all = np.interp(u_all, u_centers, fk_iso)
            trend_all = f_k_all + f_a_all
        d0_all = np.interp(u_all, u_centers, d0_iso)
    else:
        d0_all = np.full(m_all, d0_global, dtype=np.float64)

    log_s0_all = lb_all + trend_all + log_s0_rel

    surface_meta: dict[str, Any] = {
        "has_k_var": has_k_var,
        "u_centers": u_centers,
        "fk_iso": fk_iso,
        "d0_iso": d0_iso,
        "u_med": u_med,
        "ab_s": ab_s,
        "fa_s": fa_s,
        "ab_med": ab_med,
        "fa_const": float(f_a_all[0]) if (not eb_trend or ab_s.size == 0) and m_all > 0 else 0.0,
        "log_s0_rel": log_s0_rel,
        "d0_global": d0_global,
    }
    return log_s0_all, d0_all, d0_global, surface_meta


def _eval_2d_ak_eb_surface(
    abund_q: np.ndarray,
    k_eff_q: np.ndarray | None,
    meta: dict[str, Any],
    *,
    log_base_q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a fitted 2D (A_g, log K_g^eff) EB surface at query points (e.g. singleton-arm or Tobit)."""
    aq = np.asarray(abund_q, dtype=np.float64)
    m = aq.size
    lb = np.zeros(m, dtype=np.float64) if log_base_q is None else np.asarray(log_base_q, dtype=np.float64)
    if meta["has_k_var"] and k_eff_q is not None:
        kq = np.asarray(k_eff_q, dtype=np.float64)
        fin_k = np.isfinite(kq) & (kq > 0.0)
        uq = np.where(fin_k, np.log(np.maximum(np.where(fin_k, kq, 1.0), 1e-6)), float(meta["u_med"]))
        fk_q = np.interp(uq, meta["u_centers"], meta["fk_iso"])
        d0_q = (
            np.interp(uq, meta["u_centers"], meta["d0_iso"])
            if meta["d0_iso"].size > 0
            else np.full(m, float(meta["d0_global"]), dtype=np.float64)
        )
    else:
        fk_q = np.zeros(m, dtype=np.float64)
        d0_q = np.full(m, float(meta["d0_global"]), dtype=np.float64)
    if meta["ab_s"].size > 0:
        fa_q = np.interp(
            np.where(np.isfinite(aq), aq, float(meta["ab_med"])),
            meta["ab_s"],
            meta["fa_s"],
        )
    else:
        fa_q = np.full(m, float(meta["fa_const"]), dtype=np.float64)
    log_s0_q = lb + fk_q + fa_q + float(meta["log_s0_rel"])
    return log_s0_q, d0_q


def _apply_proteomics_eb(
    lfc: np.ndarray,
    se: np.ndarray,
    t_stat: np.ndarray,
    df_eff: np.ndarray,
    p_raw: np.ndarray,
    log_s2: np.ndarray,
    mean_abund: np.ndarray,
    eb_ok: np.ndarray,
    *,
    eb_small_n_threshold: float,
    eb_mode: str,
    eb_trend: bool,
    eb_robust: bool,
    d0_cap: float = 50.0,
    precursor_counts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply trended (1D A_g or 2D (A_g, log K_g)) and/or robust Smyth EB moderation on SE and df.

    Fits any intensity/precursor-count trend on df-bias-corrected ``log_s2 - psi(df/2) + log(df/2)``
    so heterogeneous missingness/df never confounds the variance trend, and updates SE and t
    in log space for strict contrast-scale invariance and overflow safety.
    """
    se_out = se.copy()
    t_out = t_stat.copy()
    df_out = df_eff.copy()
    p_out = p_raw.copy()

    n_eb = int(np.sum(eb_ok))
    if n_eb < 10 or (not math.isfinite(eb_small_n_threshold) and not math.isinf(eb_small_n_threshold)) or eb_small_n_threshold <= 0.0:
        return se_out, t_out, df_out, p_out
    med_df = float(np.median(df_eff[eb_ok]))
    if med_df >= eb_small_n_threshold:
        return se_out, t_out, df_out, p_out

    d_eb = df_eff[eb_ok]
    ls2_eb = log_s2[eb_ok]
    if precursor_counts is not None:
        k_eb = np.asarray(precursor_counts, dtype=np.float64)[eb_ok]
        log_s0_eb, d0_surf, _, surf_meta = _fit_2d_ak_eb_surface(
            ls2_eb,
            d_eb,
            mean_abund[eb_ok],
            mean_abund[eb_ok],
            k_eb,
            k_eb,
            eb_trend=eb_trend,
            eb_robust=eb_robust,
            d0_cap=d0_cap,
            d0_combine="min",
        )
        log_prior_ratio = log_s0_eb - ls2_eb
        if eb_robust:
            r_eb = np.exp(np.clip(ls2_eb - log_s0_eb, -700.0, 700.0))
            d0_vec = d0_surf * _phipson_arm_attenuation(r_eb, d_eb, d0_surf)
        else:
            d0_vec = d0_surf
    else:
        if eb_trend:
            half_d = 0.5 * np.maximum(d_eb, 1.0)
            z_bias_corr = ls2_eb - _digamma_np(half_d) + np.log(half_d)
            trend_log_s2 = _lowess_1d_trend(mean_abund[eb_ok], z_bias_corr, frac=0.35)
        else:
            trend_log_s2 = np.full(n_eb, float(np.median(ls2_eb)), dtype=np.float64)

        rel = np.exp(np.clip(ls2_eb - trend_log_s2, -700.0, 700.0))
        _, s0, d0_vec = _smyth_eb_robust(rel, d_eb, robust=eb_robust, d0_cap=d0_cap)
        log_prior_ratio = math.log(max(s0, 1e-300)) + trend_log_s2 - ls2_eb

    log_ratio = np.zeros(n_eb, dtype=np.float64)
    d0_pos = d0_vec > 0.0
    if np.any(d0_pos):
        dp = d_eb[d0_pos]
        d0p = d0_vec[d0_pos]
        lpr = log_prior_ratio[d0_pos]
        log_ratio[d0_pos] = np.logaddexp(np.log(dp), np.log(d0p) + lpr) - np.log(dp + d0p)

    if eb_mode == "two_sided":
        delta_log_var = log_ratio
        df_add = d0_vec
    else:
        delta_log_var = np.maximum(0.0, log_ratio)
        df_add = np.where(
            log_prior_ratio >= 0.0,
            d0_vec,
            np.minimum(d0_vec, d_eb * np.exp(np.minimum(0.0, log_ratio))),
        )

    se_ok = se[eb_ok]
    t_ok = t_stat[eb_ok]
    half_delta = 0.5 * delta_log_var
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_se_post = np.where(
            se_ok > 0.0,
            np.log(np.maximum(se_ok, np.finfo(float).tiny)) + half_delta,
            -np.inf,
        )
        se_post = np.exp(np.clip(log_se_post, -745.0, 709.0))
        t_post = np.where(
            t_ok == 0.0,
            0.0,
            np.where(
                np.isfinite(t_ok),
                t_ok * np.exp(np.clip(-half_delta, -700.0, 700.0)),
                t_ok,
            ),
        )
    df_post = d_eb + df_add
    p_post = _two_sided_student_p(t_post, df_post)

    se_out[eb_ok] = se_post
    df_out[eb_ok] = df_post
    t_out[eb_ok] = t_post
    p_out[eb_ok] = p_post
    return se_out, t_out, df_out, p_out


def _is_full_binary_contrast(X: np.ndarray, contrast: np.ndarray) -> bool:
    """GL(F)- and contrast-scale-invariant check for a binary two-arm contrast."""
    N, F = X.shape
    if N < 2 or F < 1:
        return False
    c_scale = float(np.max(np.abs(contrast)))
    if not (math.isfinite(c_scale) and c_scale > 0.0):
        return False
    c_u = contrast.astype(np.float64, copy=True) / c_scale
    X_c, c_c, _ = explicit_intercept(X.astype(np.float64, copy=True), c_u)
    X_c = X_c.astype(np.float64, copy=True)
    c_c = c_c.astype(np.float64, copy=True)
    # Equilibrate columns BEFORE centering against the constant column (prevents mu_j / val0 overflow)
    col_s0 = np.max(np.abs(X_c), axis=0)
    zero_s0 = col_s0 == 0.0
    if np.any(zero_s0) and np.any(c_c[zero_s0] != 0.0):
        return False
    s0_safe = np.where(col_s0 > 0.0, col_s0, 1.0)
    X_c = X_c / s0_safe[None, :]
    c_c = c_c / s0_safe
    c_c_peak = float(np.max(np.abs(c_c)))
    if not (math.isfinite(c_c_peak) and c_c_peak > 0.0):
        return False
    c_c = c_c / c_c_peak
    col_ptp = np.ptp(X_c, axis=0)
    const_cols = np.flatnonzero((col_ptp == 0.0) & (np.abs(X_c[0]) > 0.0))
    if const_cols.size > 0:
        j0 = int(const_cols[0])
        val0 = float(X_c[0, j0])
        for j in range(F):
            if j == j0 or col_ptp[j] == 0.0:
                continue
            mu_j = float(np.mean(X_c[:, j]))
            if mu_j != 0.0:
                ratio = mu_j / val0
                X_c[:, j] -= ratio * X_c[:, j0]
                c_c[j] -= ratio * c_c[j0]
    col_max = np.max(np.abs(X_c), axis=0)
    scale = np.where(col_max > 0.0, col_max, 1.0)
    X_eq = X_c / scale[None, :]
    c_eq = c_c / scale
    c_eq_peak = float(np.max(np.abs(c_eq)))
    if not (math.isfinite(c_eq_peak) and c_eq_peak > 0.0):
        return False
    c_eq = c_eq / c_eq_peak
    u, s, vt = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s.max(initial=0.0))
    if s_max <= 0.0:
        return False
    keep = s > s_max * max(N, F) * np.finfo(np.float64).eps
    if int(np.sum(keep)) < 2:
        return False
    Q = u[:, keep]
    c_q = (vt[keep] @ c_eq) / s[keep]
    w_dual = Q @ c_q
    pos_sum = float(np.sum(w_dual[w_dual > 0.0]))
    neg_sum = float(-np.sum(w_dual[w_dual < 0.0]))
    for cand_c in (
        (c_q / pos_sum if (pos_sum > 0.0 and math.isfinite(pos_sum)) else None),
        (-c_q / neg_sum if (neg_sum > 0.0 and math.isfinite(neg_sum)) else None),
        c_q,
    ):
        if cand_c is not None and binary_contrast_arm(Q, cand_c) is not None:
            return True
    return False


def _obs_svd_basis(
    X_o: np.ndarray,
    c_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, float] | None:
    """GL(F)-invariant orthonormal basis `(Q, c_q, rank, log_v_des_u)` on observed rows `X_o`."""
    m, F = X_o.shape
    if m < 2 or F < 1:
        return None
    X_c, c_c, _ = explicit_intercept(X_o.astype(np.float64, copy=True), c_u.astype(np.float64, copy=True))
    X_c = X_c.astype(np.float64, copy=True)
    c_c = c_c.astype(np.float64, copy=True)
    # Equilibrate columns BEFORE centering against constant column (prevents mu_j / val0 overflow)
    col_s0 = np.max(np.abs(X_c), axis=0)
    zero_s0 = col_s0 == 0.0
    if np.any(zero_s0 & (c_c != 0.0)):
        return None
    s0_safe = np.where(col_s0 > 0.0, col_s0, 1.0)
    X_c = X_c / s0_safe[None, :]
    c_c = c_c / s0_safe
    c_c_peak = float(np.max(np.abs(c_c)))
    if not (math.isfinite(c_c_peak) and c_c_peak > 0.0):
        return None
    c_c = c_c / c_c_peak
    log_c_pre = math.log(c_c_peak)
    col_ptp = np.ptp(X_c, axis=0)
    const_cols = np.flatnonzero((col_ptp == 0.0) & (np.abs(X_c[0]) > 0.0))
    if const_cols.size > 0:
        j0 = int(const_cols[0])
        val0 = float(X_c[0, j0])
        for j in range(F):
            if j == j0 or col_ptp[j] == 0.0:
                continue
            mu_j = float(np.mean(X_c[:, j]))
            if mu_j != 0.0:
                ratio = mu_j / val0
                X_c[:, j] -= ratio * X_c[:, j0]
                c_c[j] -= ratio * c_c[j0]
    col_max = np.max(np.abs(X_c), axis=0)
    keep_cols = col_max > 0.0
    if (not np.any(keep_cols)) or np.any((~keep_cols) & (c_c != 0.0)):
        return None
    X_eq = X_c[:, keep_cols] / col_max[None, keep_cols]
    c_eq = c_c[keep_cols] / col_max[keep_cols]
    c_eq_peak = float(np.max(np.abs(c_eq)))
    if not (math.isfinite(c_eq_peak) and c_eq_peak > 0.0):
        return None
    c_eq_u = c_eq / c_eq_peak
    log_c_pre += math.log(c_eq_peak)
    u, s, vt = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s.max(initial=0.0))
    if s_max <= 0.0:
        return None
    keep = s > s_max * max(m, int(np.sum(keep_cols))) * np.finfo(np.float64).eps
    r = int(np.sum(keep))
    if r == 0 or m <= r:
        return None
    Q = u[:, keep]
    c_q = (vt[keep] @ c_eq_u) / s[keep]
    cq_scale = float(np.max(np.abs(c_q)))
    if not (math.isfinite(cq_scale) and cq_scale > 0.0):
        return None
    c_q_unit = c_q / cq_scale
    cq_u_norm2 = float(np.dot(c_q_unit, c_q_unit))
    if not (math.isfinite(cq_u_norm2) and cq_u_norm2 > 0.0):
        return None
    log_cq_norm2 = 2.0 * (log_c_pre + math.log(cq_scale)) + math.log(cq_u_norm2)
    return Q, c_q_unit, r, log_cq_norm2


def _extract_binary_strata_design(
    X: np.ndarray,
    contrast: np.ndarray,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, int, int, float]:
    """GL(F)- and contrast-scale-invariant check for unstratified or block-stratified binary contrast.

    Enforces exact subspace equality ``span(stratum indicators) == col(Q_null)`` (rejecting
    continuous or linear numeric covariates) and Mantel-Haenszel dual-weight collinearity.
    Returns ``(is_binary, case_mask, ctrl_mask, strata, n_strata, n_both_strata, log_c_unit2)``.
    """
    N, F = X.shape
    empty_b = np.zeros(N, dtype=bool)
    empty_s = np.zeros(N, dtype=np.int64)
    if N < 2 or F < 1:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    c_scale = float(np.max(np.abs(contrast)))
    if not (math.isfinite(c_scale) and c_scale > 0.0):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    c_u = contrast.astype(np.float64, copy=True) / c_scale
    X_c, c_c, _ = explicit_intercept(X.astype(np.float64, copy=True), c_u)
    X_c = X_c.astype(np.float64, copy=True)
    c_c = c_c.astype(np.float64, copy=True)
    # Equilibrate columns BEFORE centering against constant column (prevents mu_j / val0 overflow)
    col_s0 = np.max(np.abs(X_c), axis=0)
    zero_s0 = col_s0 == 0.0
    if np.any(zero_s0) and np.any(c_c[zero_s0] != 0.0):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    s0_safe = np.where(col_s0 > 0.0, col_s0, 1.0)
    X_c = X_c / s0_safe[None, :]
    c_c = c_c / s0_safe
    c_c_peak = float(np.max(np.abs(c_c)))
    if not (math.isfinite(c_c_peak) and c_c_peak > 0.0):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    c_c = c_c / c_c_peak
    log_c_pre = math.log(c_c_peak)
    col_ptp = np.ptp(X_c, axis=0)
    const_cols = np.flatnonzero((col_ptp == 0.0) & (np.abs(X_c[0]) > 0.0))
    if const_cols.size > 0:
        j0 = int(const_cols[0])
        val0 = float(X_c[0, j0])
        for j in range(F):
            if j == j0 or col_ptp[j] == 0.0:
                continue
            mu_j = float(np.mean(X_c[:, j]))
            if mu_j != 0.0:
                ratio = mu_j / val0
                X_c[:, j] -= ratio * X_c[:, j0]
                c_c[j] -= ratio * c_c[j0]
    col_max = np.max(np.abs(X_c), axis=0)
    col_safe = np.where(col_max > 0.0, col_max, 1.0)
    X_unit_c = X_c / col_safe[None, :]
    col_rms = col_max * np.sqrt(np.mean(X_unit_c * X_unit_c, axis=0))
    zero_cols = col_rms == 0.0
    if np.any(zero_cols) and np.any(c_c[zero_cols] != 0.0):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    scale = np.where(col_rms > 0.0, col_rms, 1.0)
    X_eq = X_c / scale[None, :]
    c_eq = c_c / scale
    c_eq_peak = float(np.max(np.abs(c_eq)))
    if not (math.isfinite(c_eq_peak) and c_eq_peak > 0.0):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    c_eq_u = c_eq / c_eq_peak
    c_eq_u_norm = float(np.linalg.norm(c_eq_u))
    u, s, vt = np.linalg.svd(X_eq, full_matrices=False)
    s_max = float(s.max(initial=0.0))
    if s_max <= 0.0:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    keep = s > s_max * max(N, F) * np.finfo(np.float64).eps
    r = int(np.sum(keep))
    if r < 2:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    Q_full = u[:, keep]
    s_k = s[keep]
    v_k = vt[keep]
    vc = v_k @ c_eq_u
    if float(np.linalg.norm(v_k.T @ vc - c_eq_u)) > 1e-6 * c_eq_u_norm:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    c_q_u = vc / s_k
    w_dual_u = Q_full @ c_q_u
    cq_peak = float(np.max(np.abs(c_q_u)))
    if not (math.isfinite(cq_peak) and cq_peak > 0.0):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    c_dir = (c_q_u / cq_peak) / float(np.linalg.norm(c_q_u / cq_peak))
    _, _, vt_c = np.linalg.svd(c_dir[None, :], full_matrices=True)
    Q_null = Q_full @ vt_c[1:, :].T
    r_null = int(Q_null.shape[1])

    pos_sum = float(np.sum(w_dual_u[w_dual_u > 0.0]))
    neg_sum = float(-np.sum(w_dual_u[w_dual_u < 0.0]))
    bin_arm = None
    if pos_sum > 0.0 and math.isfinite(pos_sum):
        bin_arm = binary_contrast_arm(Q_full, c_q_u / pos_sum)
    if bin_arm is None and neg_sum > 0.0 and math.isfinite(neg_sum):
        bin_arm = binary_contrast_arm(Q_full, -c_q_u / neg_sum)
    if bin_arm is None:
        bin_arm = binary_contrast_arm(Q_full, c_q_u)
    if bin_arm is None:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0

    P_null = Q_null @ Q_null.T
    diag_p = np.diag(P_null)
    strata = np.full(N, -1, dtype=np.int64)
    n_strata = 0
    for i in range(N):
        if strata[i] >= 0:
            continue
        d2 = diag_p[i] + diag_p - 2.0 * P_null[i]
        same = (strata < 0) & (d2 <= 1e-12)
        strata[same] = n_strata
        n_strata += 1
    if n_strata != r_null:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0

    w_strat = np.zeros(N, dtype=np.float64)
    n_both = 0
    for s_i in range(n_strata):
        sm1 = (strata == s_i) & (bin_arm > 0.5)
        sm0 = (strata == s_i) & (bin_arm <= 0.5)
        n1_s = int(np.sum(sm1))
        n0_s = int(np.sum(sm0))
        if n1_s > 0 and n0_s > 0:
            n_both += 1
            h_s = (float(n1_s) * float(n0_s)) / float(n1_s + n0_s)
            w_strat[sm1] = h_s / float(n1_s)
            w_strat[sm0] = -h_s / float(n0_s)
    ws_norm = float(np.linalg.norm(w_strat))
    wd_norm = float(np.linalg.norm(w_dual_u))
    if ws_norm <= 1e-12 or wd_norm <= 1e-12:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    ws_u = w_strat / ws_norm
    wd_u = w_dual_u / wd_norm
    sgn = 1.0 if float(np.dot(ws_u, wd_u)) >= 0.0 else -1.0
    if float(np.linalg.norm(ws_u - sgn * wd_u)) > 1e-7:
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0

    case_mask = w_strat > 0.0
    ctrl_mask = w_strat < 0.0
    a_unit = np.where(case_mask, 1.0, 0.0)
    contrast_unit_u = abs(float(np.dot(w_dual_u, a_unit)))
    if not (math.isfinite(contrast_unit_u) and contrast_unit_u > 1e-12):
        return False, empty_b, empty_b, empty_s, 0, 0, 0.0
    log_c_unit2 = 2.0 * (math.log(contrast_unit_u) + math.log(c_eq_peak) + log_c_pre + math.log(c_scale))
    return True, case_mask, ctrl_mask, strata, n_strata, n_both, log_c_unit2


def _phipson_tail_ratio(p_vec: np.ndarray) -> np.ndarray:
    """Order-invariant Phipson empirical tail-rank attenuation factor ``p_i / rank_i`` in ``[0, 1]``.

    Uses exact average midranks for ties so results are strictly invariant to feature order.
    """
    m = p_vec.size
    if m == 0:
        return np.ones(0, dtype=np.float64)
    p_clean = np.where(np.isfinite(p_vec), np.clip(p_vec, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean, kind="mergesort")
    p_s = p_clean[order]
    change = np.empty(m + 1, dtype=bool)
    change[0] = True
    change[m] = True
    if m > 1:
        change[1:m] = ~(p_s[1:] == p_s[:-1])
    starts = np.flatnonzero(change[:-1])
    ends = np.flatnonzero(change[1:]) + 1
    mid_vals = (0.5 * (starts + ends - 1) + 0.5) / float(m)
    ranks = np.empty(m, dtype=np.float64)
    ranks[order] = np.repeat(mid_vals, ends - starts)
    return np.where(
        (p_clean < ranks) & (p_clean < 0.05),
        np.clip(p_clean / np.maximum(ranks, 1e-300), 0.0, 1.0),
        1.0,
    )


def _phipson_arm_attenuation(
    r_k: np.ndarray,
    df_k: np.ndarray,
    d0_global: float | np.ndarray,
) -> np.ndarray:
    """Exact Phipson (2016) empirical tail-rank arm prior-df attenuation factor in ``[0, 1]``.

    Supports both scalar ``d0_global`` and per-feature ``d0_global`` arrays (for 2D ``(A_g, log K_g)``
    empirical Bayes surfaces). Uses exact average midranks for ties so results are strictly invariant
    to feature order. Features consistent with ``F(df_k, d0_k)`` retain exact factor ``1.0``.
    """
    m = r_k.size
    if m == 0:
        return np.ones(0, dtype=np.float64)
    is_scalar_d0 = np.ndim(d0_global) == 0
    if is_scalar_d0:
        d0_sc = float(d0_global)
        if not (math.isfinite(d0_sc) and d0_sc > 0.0):
            return np.ones(m, dtype=np.float64)
        d0_arr = np.full(m, d0_sc, dtype=np.float64)
    else:
        d0_arr = np.asarray(d0_global, dtype=np.float64)
        if d0_arr.shape != (m,):
            d0_arr = np.broadcast_to(d0_arr, (m,)).astype(np.float64, copy=False)
    pos_d0 = np.isfinite(d0_arr) & (d0_arr > 0.0)
    if not np.any(pos_d0):
        return np.ones(m, dtype=np.float64)
    d0_safe = np.where(pos_d0, d0_arr, 1.0)
    p_pr = np.where(
        pos_d0 & (r_k > 0.0),
        np.asarray(f_sf(r_k, df_k, d0_safe), dtype=np.float64),
        1.0,
    )
    order = np.argsort(p_pr, kind="mergesort")
    p_s = p_pr[order]
    change = np.empty(m + 1, dtype=bool)
    change[0] = True
    change[m] = True
    if m > 1:
        change[1:m] = ~(p_s[1:] == p_s[:-1])
    starts = np.flatnonzero(change[:-1])
    ends = np.flatnonzero(change[1:]) + 1
    mid_vals = (0.5 * (starts + ends - 1) + 0.5) / float(m)
    ranks = np.empty(m, dtype=np.float64)
    ranks[order] = np.repeat(mid_vals, ends - starts)

    out = np.ones(m, dtype=np.float64)
    out_idx = np.flatnonzero(pos_d0 & np.isfinite(p_pr) & (r_k > 1.0) & (p_pr < ranks) & (p_pr < 0.05))
    if out_idx.size > 0:
        fi = r_k[out_idx]
        dfi = df_k[out_idx] if np.ndim(df_k) > 0 else np.full(out_idx.size, float(df_k), dtype=np.float64)
        d0i = d0_arr[out_idx]
        tpa = ranks[out_idx]
        p_lo = np.asarray(f_sf(fi, dfi, np.full(out_idx.size, 1e-3, dtype=np.float64)), dtype=np.float64)
        zero_m = p_lo <= tpa
        d0_sub = np.zeros(out_idx.size, dtype=np.float64)
        act = ~zero_m
        if np.any(act):
            fa = fi[act]
            dfa = dfi[act]
            d0a = d0i[act]
            tp_a = tpa[act]
            lo_o = np.full(fa.size, math.log(1e-3), dtype=np.float64)
            hi_o = np.log(np.maximum(d0a, 1e-3))
            for _ in range(18):
                mid_o = 0.5 * (lo_o + hi_o)
                pm = np.asarray(f_sf(fa, dfa, np.exp(mid_o)), dtype=np.float64)
                lo_o = np.where(pm > tp_a, mid_o, lo_o)
                hi_o = np.where(pm > tp_a, hi_o, mid_o)
            d0_sub[act] = np.exp(0.5 * (lo_o + hi_o))
        out[out_idx] = np.clip(d0_sub / d0i, 0.0, 1.0)
    return out


def _estimate_stratified_interaction_var(
    Y_raw: np.ndarray,
    valid: np.ndarray,
    cand_idx: np.ndarray,
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
    log_c_unit2: float,
    log_s0_all: np.ndarray,
    d0_global: float,
    do_eb: bool,
    *,
    z_gate: float = 2.3263478740408408,
    p_out_thr: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scale-free, per-stratum- and treatment-shift-invariant stratum-by-arm interaction variance.

    Computes unclipped within-cell residuals (including single-arm strata) and within-stratum
    contrasts ``Delta_{g,s}`` with Mantel-Haenszel weights ``w_{g,s}`` after per-stratum median
    centering, removes the common treatment effect before row scaling (invariant to ``2**40``
    lab or treatment shifts and ``1e-160..1e155`` scaling), estimates proteome-wide excess
    interaction ratio ``rho_int`` via Huber M-location on bias-corrected ``log(MS_int / s2_w)``
    centered by exact weighted-mixture 1D log-F null quadrature across distinct ``(df_int, df_w)``
    pairs, and detects extreme single-stratum outlier discordance (``p_int_g < p_out_thr``).

    Returns ``(log_v_int, df_int_eff, is_outlier_dom, log_v_within_eb, df_within_eb)`` of shape
    ``(M_c,)`` with ``log_v_int = -inf`` when zero.
    """
    M_c = cand_idx.size
    log_v_int = np.full(M_c, -np.inf, dtype=np.float64)
    df_int_eff = np.ones(M_c, dtype=np.float64)
    is_out_dom_all = np.zeros(M_c, dtype=bool)
    log_v_within_eb = np.full(M_c, -np.inf, dtype=np.float64)
    df_within_eb = np.ones(M_c, dtype=np.float64)
    if (not do_eb) or M_c == 0 or n_strata < 2:
        return log_v_int, df_int_eff, is_out_dom_all, log_v_within_eb, df_within_eb

    Y_sub = Y_raw[cand_idx]
    V_sub = valid[cand_idx]

    # Per-stratum centering eliminates arbitrary per-stratum offsets (even 2**50)
    Y_cent = np.zeros_like(Y_sub, dtype=np.float64)
    for s_i in range(n_strata):
        sm_s = strata == s_i
        if not np.any(sm_s):
            continue
        Ys = Y_sub[:, sm_s]
        Vs = V_sub[:, sm_s]
        has_s = np.any(Vs, axis=1)
        if not np.any(has_s):
            continue
        Ys_h = Ys[has_s]
        Vs_h = Vs[has_s]
        Ys_nan = np.where(Vs_h, Ys_h, np.nan)
        peak_s = float(np.max(np.abs(Ys_h[Vs_h])))
        if peak_s > 1e150:
            med_s = 2.0 * np.nanmedian(0.5 * Ys_nan, axis=1)
        else:
            med_s = np.nanmedian(Ys_nan, axis=1)
        Yc_h = np.where(Vs_h, Ys_h - med_s[:, None], 0.0)
        Y_cent[np.ix_(has_s, sm_s)] = Yc_h

    # Overflow-safe cell means, within-cell residuals (including single-arm strata!), and delta_s
    delta_s = np.full((M_c, n_strata), np.nan, dtype=np.float64)
    w_s = np.zeros((M_c, n_strata), dtype=np.float64)
    R_w = np.zeros_like(Y_cent, dtype=np.float64)
    df_w = np.zeros(M_c, dtype=np.float64)

    def _safe_cell_mean(Yc_cell: np.ndarray, V_cell: np.ndarray, k_cell: np.ndarray) -> np.ndarray:
        has_any = np.any(V_cell)
        if not has_any:
            return np.zeros(M_c, dtype=np.float64)
        pk = float(np.max(np.abs(Yc_cell[V_cell])))
        if pk > 1e150:
            s_sum = np.sum(np.where(V_cell, 0.5 * Yc_cell, 0.0), axis=1)
            return 2.0 * np.divide(s_sum, k_cell, out=np.zeros(M_c, dtype=np.float64), where=k_cell > 0)
        s_sum = np.sum(np.where(V_cell, Yc_cell, 0.0), axis=1)
        return np.divide(s_sum, k_cell, out=np.zeros(M_c, dtype=np.float64), where=k_cell > 0)

    for s_i in range(n_strata):
        sm_s = strata == s_i
        if not np.any(sm_s):
            continue
        m0 = sm_s & ctrl_mask
        m1 = sm_s & case_mask
        if np.any(m0) and np.any(m1):
            Y0 = Y_cent[:, m0]
            V0 = V_sub[:, m0]
            Y1 = Y_cent[:, m1]
            V1 = V_sub[:, m1]
            k0 = np.sum(V0, axis=1)
            k1 = np.sum(V1, axis=1)
            ok_s = (k0 >= 1) & (k1 >= 1)
            mu0 = _safe_cell_mean(Y0, V0, k0)
            mu1 = _safe_cell_mean(Y1, V1, k1)
            delta_s[ok_s, s_i] = mu1[ok_s] - mu0[ok_s]
            w_s[ok_s, s_i] = (k0[ok_s].astype(np.float64) * k1[ok_s].astype(np.float64)) / (
                k0[ok_s].astype(np.float64) + k1[ok_s].astype(np.float64)
            )
            R_w[:, m0] = np.where(V0 & (k0[:, None] >= 2), Y0 - mu0[:, None], 0.0)
            R_w[:, m1] = np.where(V1 & (k1[:, None] >= 2), Y1 - mu1[:, None], 0.0)
            df_w += np.maximum(k0 - 1, 0).astype(np.float64) + np.maximum(k1 - 1, 0).astype(np.float64)
        else:
            # Single-arm stratum (e.g. only controls present after dropping empty runs):
            # contributes within-cell replication (rss_w, df_w) with zero between-lab contrast weight.
            Ys_only = Y_cent[:, sm_s]
            Vs_only = V_sub[:, sm_s]
            k_only = np.sum(Vs_only, axis=1)
            mu_only = _safe_cell_mean(Ys_only, Vs_only, k_only)
            R_w[:, sm_s] = np.where(Vs_only & (k_only[:, None] >= 2), Ys_only - mu_only[:, None], 0.0)
            df_w += np.maximum(k_only - 1, 0).astype(np.float64)

    n_s_ok = np.sum(np.isfinite(delta_s), axis=1)
    tot_w = np.sum(w_s, axis=1)
    has_w = tot_w > 0.0
    fin_d = np.isfinite(delta_s)
    pk_d = float(np.max(np.abs(delta_s[fin_d]))) if np.any(fin_d) else 0.0
    if pk_d > 1e150:
        num_lfc = np.sum(np.where(fin_d, w_s * (0.5 * delta_s), 0.0), axis=1)
        lfc_hat = 2.0 * np.divide(num_lfc, tot_w, out=np.zeros(M_c, dtype=np.float64), where=has_w)
    else:
        num_lfc = np.sum(np.where(fin_d, w_s * delta_s, 0.0), axis=1)
        lfc_hat = np.divide(num_lfc, tot_w, out=np.zeros(M_c, dtype=np.float64), where=has_w)
    diff_int = np.where(fin_d, delta_s - lfc_hat[:, None], 0.0)

    # Scale AFTER removing both per-stratum offsets AND common treatment effect (invariant to 2**40 shifts!)
    row_scale = np.maximum(np.max(np.abs(R_w), axis=1), np.max(np.abs(diff_int), axis=1))
    log_rscale2 = np.where(
        row_scale > 0.0, 2.0 * np.log(np.maximum(row_scale, np.finfo(float).tiny)), -np.inf
    )
    R_w_n = np.divide(R_w, row_scale[:, None], out=np.zeros_like(R_w), where=row_scale[:, None] > 0.0)
    diff_int_n = np.divide(
        diff_int, row_scale[:, None], out=np.zeros_like(diff_int), where=row_scale[:, None] > 0.0
    )
    rss_w_n = np.sum(R_w_n * R_w_n, axis=1)
    rss_int_n = np.sum(w_s * diff_int_n * diff_int_n, axis=1)
    df_int = np.maximum(n_s_ok - 1, 0).astype(np.float64)
    w_sq_sum = np.sum(w_s * w_s, axis=1)
    c_dl = tot_w - np.divide(w_sq_sum, tot_w, out=np.zeros(M_c, dtype=np.float64), where=has_w)
    w2_over_w2 = np.divide(w_sq_sum, tot_w * tot_w, out=np.zeros(M_c, dtype=np.float64), where=has_w)

    # Global scale-free robust log-F Huber M-location estimate of rho_int = tau2_int / s0^2
    multi = (
        (n_s_ok >= 2)
        & (df_w >= 2.0)
        & (c_dl > 1e-12)
        & (row_scale > 0.0)
        & (rss_w_n > 1e-24)
        & (rss_int_n > 1e-24)
    )
    rho_int = 0.0
    if int(np.sum(multi)) >= 10:
        ms_i = rss_int_n[multi] / df_int[multi]
        s2_w_m = rss_w_n[multi] / df_w[multi]
        d1 = df_int[multi]
        d2 = df_w[multi]
        c_bar = c_dl[multi] / d1
        u = np.log(ms_i / s2_w_m) - (
            _digamma_np(0.5 * d1) - np.log(0.5 * d1) - _digamma_np(0.5 * d2) + np.log(0.5 * d2)
        )
        v_u = _trigamma_np(0.5 * d1) + _trigamma_np(0.5 * d2)
        sd_u = np.sqrt(np.maximum(v_u, 1e-12))
        inv_v = 1.0 / np.maximum(v_u, 1e-12)
        mu = float(np.median(u))
        for _ in range(15):
            r_u = (u - mu) / sd_u
            w_h = np.where(np.abs(r_u) <= 1.8, 1.0, 1.8 / np.maximum(np.abs(r_u), 1e-12))
            w_tot = inv_v * w_h
            sw_t = float(np.sum(w_tot))
            if sw_t <= 0.0:
                break
            mu_new = float(np.sum(w_tot * u) / sw_t)
            if abs(mu_new - mu) < 1e-9:
                mu = mu_new
                break
            mu = mu_new

        # Exact weighted-mixture 1D log-F quadrature across all distinct (df_int, df_w) pairs
        pair_counts: dict[tuple[int, int], int] = {}
        for d1_v, d2_v in zip(d1, d2):
            key_p = (int(round(float(d1_v))), int(round(float(d2_v))))
            pair_counts[key_p] = pair_counts.get(key_p, 0) + 1
        pair_quads: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        for (d1_k, d2_k), cnt_k in pair_counts.items():
            a1, a2 = 0.5 * float(d1_k), 0.5 * float(d2_k)
            v_k = max(float(_trigamma_np(a1) + _trigamma_np(a2)), 1e-12)
            sd_k = math.sqrt(v_k)
            e_logf_k = float(_digamma_np(a1) - math.log(a1) - _digamma_np(a2) + math.log(a2))
            z_g = np.linspace(-12.0 * sd_k, 12.0 * sd_k, 401)
            t_g = z_g + e_logf_k + math.log(a1 / a2)
            lp = a1 * t_g - (a1 + a2) * np.logaddexp(0.0, t_g)
            lp -= float(np.max(lp))
            pm_k = np.exp(lp)
            pm_k /= float(np.sum(pm_k))
            pair_quads.append((float(cnt_k) / v_k, sd_k, z_g, pm_k))

        mu_null = 0.0
        for _ in range(25):
            num_m = 0.0
            den_m = 0.0
            for wt_k, sd_k, z_g, pm_k in pair_quads:
                rg = (z_g - mu_null) / sd_k
                wg = np.where(np.abs(rg) <= 1.8, 1.0, 1.8 / np.maximum(np.abs(rg), 1e-12))
                num_m += wt_k * float(np.sum(pm_k * wg * z_g))
                den_m += wt_k * float(np.sum(pm_k * wg))
            mu_n_new = num_m / max(den_m, 1e-30)
            if abs(mu_n_new - mu_null) < 1e-11:
                mu_null = mu_n_new
                break
            mu_null = mu_n_new

        delta_mu = mu - mu_null
        se_mu = 1.0 / math.sqrt(max(float(np.sum(inv_v)), 1e-30))
        z_stat = delta_mu / se_mu
        c_bar_med = float(np.median(c_bar))
        if z_stat > z_gate and delta_mu > 0.0:
            rho_int = max(math.expm1(min(delta_mu, 50.0)) / max(c_bar_med, 1e-12), 0.0)

    # Global prior log-tau2_0 = log(rho_int) + log_s0_all (exact scale & shift invariance!)
    has_global_int = rho_int > 0.0
    log_tau2_0 = (
        (math.log(rho_int) + log_s0_all)
        if has_global_int
        else np.full(M_c, -np.inf, dtype=np.float64)
    )

    # Per-protein outlier interaction variance in scale-free log-space (protects single-lab shifts!)
    log_tau2_g = np.full(M_c, -np.inf, dtype=np.float64)
    cand_int = (n_s_ok >= 2) & (c_dl > 1e-12) & (row_scale > 0.0) & (rss_int_n > 1e-24)
    if np.any(cand_int):
        ci = np.flatnonzero(cand_int)
        dfw_i = df_w[ci]
        dfi_i = df_int[ci]
        cdl_i = c_dl[ci]
        lr_i = log_rscale2[ci]
        ls0_i = log_s0_all[ci]
        has_dfw = dfw_i >= 1.0
        has_pos_rssw = has_dfw & (rss_w_n[ci] > 1e-24)
        log_s2w_i = np.where(
            has_pos_rssw,
            lr_i + np.log(np.maximum(rss_w_n[ci], 1e-300)) - np.log(np.maximum(dfw_i, 1.0)),
            -np.inf,
        )
        # Posterior moderated within-cell variance s2_w_mod = (df_w * s2_w + d0_global * s0^2) / (df_w + d0_global)
        # Crucially preserves real df_w even when observed within-cell RSS is exactly 0!
        if d0_global > 0.0:
            log_d0_s0 = math.log(d0_global) + ls0_i
            log_num_w = np.where(
                has_pos_rssw,
                np.logaddexp(np.log(np.maximum(dfw_i, 1.0)) + log_s2w_i, log_d0_s0),
                log_d0_s0,
            )
            df_den_i = np.where(has_dfw, dfw_i + d0_global, d0_global)
            log_s2w_mod = log_num_w - np.log(df_den_i)
        else:
            log_s2w_mod = np.where(has_pos_rssw, log_s2w_i, np.where(has_dfw, -np.inf, ls0_i))
            df_den_i = np.maximum(dfw_i, 1.0)
        log_msi_i = lr_i + np.log(rss_int_n[ci]) - np.log(dfi_i)
        f_int_i = np.where(
            np.isfinite(log_s2w_mod),
            np.exp(np.clip(log_msi_i - log_s2w_mod, -700.0, 700.0)),
            np.inf,
        )
        p_int_i = np.where(
            np.isfinite(f_int_i),
            np.asarray(f_sf(f_int_i, dfi_i, df_den_i), dtype=np.float64),
            0.0,
        )
        wo_i = np.clip(1.0 - p_int_i / p_out_thr, 0.0, 1.0)

        # Unclipped DerSimonian-Laird excess interaction variance in normalized units
        s2w_un_i = np.where(has_dfw, rss_w_n[ci] / np.maximum(dfw_i, 1.0), 0.0)
        exc_n = np.maximum((rss_int_n[ci] - dfi_i * s2w_un_i) / cdl_i, 0.0)
        pos_out = (wo_i > 0.0) & (exc_n > 1e-24)
        if np.any(pos_out):
            idx_p = ci[pos_out]
            log_tau2_g[idx_p] = lr_i[pos_out] + np.log(wo_i[pos_out] * exc_n[pos_out])
            # Moderated within-cell contrast variance V_within_eb = s2_w_mod / tot_w * c_unit^2
            # (allows non-double-counted V_RE = V_within_eb + V_int on outlier-dominated rows)
            log_v_within_eb[idx_p] = np.where(
                np.isfinite(log_s2w_mod[pos_out]) & (tot_w[idx_p] > 0.0),
                log_s2w_mod[pos_out] - np.log(np.maximum(tot_w[idx_p], 1e-300)) + log_c_unit2,
                -np.inf,
            )
            df_within_eb[idx_p] = np.maximum(df_den_i[pos_out], 1.0)

    log_tau2_eff = np.maximum(log_tau2_0, log_tau2_g)
    has_eff = has_w & (w2_over_w2 > 0.0) & np.isfinite(log_tau2_eff)
    if np.any(has_eff):
        log_v_int[has_eff] = (
            log_tau2_eff[has_eff] + np.log(w2_over_w2[has_eff]) + log_c_unit2
        )
        is_out_dom_all[has_eff] = log_tau2_g[has_eff] > log_tau2_0[has_eff]
        # Exact interaction df from independent lab contrasts (S_g - 1, floored at 1 for single-lab prior)
        df_int_eff[has_eff] = np.maximum(df_int[has_eff], 1.0)
    return (
        log_v_int,
        np.maximum(df_int_eff, 1.0),
        is_out_dom_all,
        log_v_within_eb,
        np.maximum(df_within_eb, 1.0),
    )


def _apply_moderated_hc2_eb(
    Y_raw: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    beta_out: np.ndarray,
    lfc_out: np.ndarray,
    se_out: np.ndarray,
    se_mod_out: np.ndarray,
    t_out: np.ndarray,
    df_out: np.ndarray,
    p_out: np.ndarray,
    sig_out: np.ndarray,
    valid_prot: np.ndarray,
    converged: np.ndarray,
    *,
    c_num: float,
    adaptive: bool,
    eb_small_n_threshold: float,
    eb_mode: str,
    eb_trend: bool,
    max_iter: int = 50,
    tol: float = 1e-6,
    d0_cap: float = 50.0,
    tau: float = 0.05,
    precursor_counts: np.ndarray | None = None,
    singleton_arm_backstop: bool = True,
    tie_floor_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-stage decoupled Working-df_BM Moderated-HC2-EB for unclustered proteomics (QuickMAFFS v1.4).

    Stage A learns an unbiased intensity-trended Winsorized scale prior ``s_0^2(A_g)`` and
    heavy-tail-aware prior degrees of freedom ``d_0 = min(d_{0,winsor}, d_{0,smyth}, d0_cap)``
    from working-``df_BM`` arm variances (unbiased HC2 on single-block designs; jackknife HC3
    leverage on multi-stratum block designs with ``S >= 2`` replicated strata).

    Stage B partitions ``d_0`` across contrast arms by expected sandwich variance weights
    ``w_k = tr_k / (tr_0 + tr_1)`` (which equal ``V_{des,k} / V_{des}`` under HC2 and preserve
    homoskedastic ``E[s2_0] == E[s2_1]`` and ``df_arm == df_BM`` under HC3) with Phipson (2016)
    empirical tail-rank prior-exceedance attenuation and arm-asymmetry protection, reducing
    identically to ``limma-EB`` under homoskedastic balanced designs and to unshrunk
    Behrens-Fisher ``df_k`` under 100:1 arm heteroskedasticity. On multi-stratum block designs
    (``S >= 2``), Stage B additionally folds in the scale-free robust log-F stratum-by-arm
    interaction variance component ``tau^2_int`` with exact independent lab-contrast df and
    non-double-counted within-cell variance on single-stratum shift outliers.
    """
    G, N = Y_raw.shape
    se_res = se_out.copy()
    t_res = t_out.copy()
    df_res = df_out.copy()
    p_res = p_out.copy()

    c_scale = float(np.max(np.abs(contrast)))
    if G == 0 or not (math.isfinite(c_scale) and c_scale > 0.0):
        return se_res, t_res, df_res, p_res
    c_u = contrast.astype(np.float64, copy=True) / c_scale
    log_c_scale2 = 2.0 * math.log(c_scale)

    valid = np.isfinite(Y_raw)
    unrep = (se_out == 1e6) & (t_out == 0.0) & (p_out == 1.0)
    cand_mask = valid_prot & converged & (~unrep) & np.isfinite(lfc_out) & np.isfinite(se_out)
    cand_idx = np.flatnonzero(cand_mask)
    M_c = cand_idx.size
    if M_c == 0:
        return se_res, t_res, df_res, p_res

    is_bin_full = _is_full_binary_contrast(X, contrast)
    is_bin_s, case_m_s, ctrl_m_s, strata_s, n_strata_s, n_both_s, log_c_unit2_s = (
        _extract_binary_strata_design(X, contrast)
    )
    is_stratified_multi = bool(is_bin_s and (n_both_s >= 2))
    lev_pow = 2.0 if is_stratified_multi else 1.0

    df_bm_arr = np.full(M_c, np.nan, dtype=np.float64)
    log_s2_hc2 = np.full(M_c, np.nan, dtype=np.float64)
    log_v_des = np.full(M_c, np.nan, dtype=np.float64)
    use_arm = np.zeros(M_c, dtype=bool)
    w0_arr = np.zeros(M_c, dtype=np.float64)
    w1_arr = np.zeros(M_c, dtype=np.float64)
    df0_arr = np.ones(M_c, dtype=np.float64)
    df1_arr = np.ones(M_c, dtype=np.float64)
    rho01_arr = np.zeros(M_c, dtype=np.float64)
    log_s2_0_arr = np.full(M_c, -np.inf, dtype=np.float64)
    log_s2_1_arr = np.full(M_c, -np.inf, dtype=np.float64)
    mean_abund_c = np.full(M_c, np.nan, dtype=np.float64)
    log_se_mod_c = np.full(M_c, -np.inf, dtype=np.float64)
    has_shift_risk_c = np.zeros(M_c, dtype=bool)
    ok_c = np.zeros(M_c, dtype=bool)

    # Group candidate proteins by missingness pattern for fast shared SVD / kernel algebra
    pat_groups: dict[bytes, list[int]] = {}
    for pos, g in enumerate(cand_idx):
        key = valid[g].tobytes()
        pat_groups.setdefault(key, []).append(pos)

    for pos_list in pat_groups.values():
        g0 = int(cand_idx[pos_list[0]])
        obs_m = valid[g0]
        m = int(np.sum(obs_m))
        X_o = X[obs_m]
        svd_info = _obs_svd_basis(X_o, c_u)
        if svd_info is None:
            continue
        Q, c_q_unit, rank, log_v_des_ols_u = svd_info
        cq_u_norm2 = float(np.dot(c_q_unit, c_q_unit))
        log_cq_scale2 = log_v_des_ols_u - math.log(cq_u_norm2)
        # Only median-center Y when constant vector 1 lies in col(X_o)!
        ones_m = np.ones(m, dtype=np.float64)
        has_const_col = float(np.linalg.norm(ones_m - Q @ (Q.T @ ones_m))) <= 1e-10 * math.sqrt(float(m))

        is_huber_pat = math.isfinite(c_num) and ((not adaptive) or ((m - rank) > 6))
        pos_arr = np.asarray(pos_list, dtype=np.intp)
        g_arr = cand_idx[pos_arr]
        Y_grp = Y_raw[g_arr][:, obs_m]
        mean_abund_c[pos_arr] = np.mean(Y_grp, axis=1)
        if is_stratified_multi:
            # Per-stratum median centering eliminates arbitrary lab offsets (even 2**40) before scaling
            st_o = strata_s[obs_m]
            Y_c = Y_grp.copy()
            for s_u in np.unique(st_o):
                sm_u = st_o == s_u
                Ys_u = Y_grp[:, sm_u]
                pk_u = float(np.max(np.abs(Ys_u))) if Ys_u.size > 0 else 0.0
                if pk_u > 1e150:
                    med_u = 2.0 * np.median(0.5 * Ys_u, axis=1)
                else:
                    med_u = np.median(Ys_u, axis=1)
                Y_c[:, sm_u] = Ys_u - med_u[:, None]
            max_shift_row = np.max(np.abs(Y_grp - Y_c), axis=1)
        elif has_const_col:
            pk_g = float(np.max(np.abs(Y_grp))) if Y_grp.size > 0 else 0.0
            if pk_g > 1e150:
                y_med = 2.0 * np.median(0.5 * Y_grp, axis=1)
            else:
                y_med = np.median(Y_grp, axis=1)
            Y_c = Y_grp - y_med[:, None]
            max_shift_row = np.abs(y_med)
        else:
            Y_c = Y_grp
            max_shift_row = np.zeros(pos_arr.size, dtype=np.float64)
        row_scale = np.max(np.abs(Y_c), axis=1)
        has_shift_risk_c[pos_arr] = (row_scale > 0.0) & (max_shift_row > 1e3 * row_scale)
        Y_n = np.divide(Y_c, row_scale[:, None], out=np.zeros_like(Y_c), where=row_scale[:, None] > 0.0)
        log_rscale2 = np.where(
            row_scale > 0.0, 2.0 * np.log(np.maximum(row_scale, np.finfo(float).tiny)), -np.inf
        )
        # Shift-invariant OLS model SE floor (prevents uncentered 2**40 lab-offset floor inflation)
        R_ols_all = Y_n - (Y_n @ Q) @ Q.T
        rss_ols_n = np.sum(R_ols_all * R_ols_all, axis=1) / max(float(m - rank), 1.0)
        nz_ols_c = (row_scale > 0.0) & (rss_ols_n > 1e-24)
        log_se_mod_c[pos_arr] = np.where(
            nz_ols_c,
            0.5 * (log_rscale2 + np.log(np.maximum(rss_ols_n, 1e-300)) + log_v_des_ols_u + log_c_scale2),
            -np.inf,
        )

        if not is_huber_pat:
            a_u = Q @ c_q_unit
            a_scale = float(np.max(np.abs(a_u)))
            if not (math.isfinite(a_scale) and a_scale > 0.0):
                continue
            a_n = a_u / a_scale
            h = np.sum(Q * Q, axis=1)
            omh = np.maximum(1.0 - h, 1e-12)
            omh_p = omh * omh if lev_pow == 2.0 else omh
            active_m = np.abs(a_n) > 1e-10
            if np.any(active_m & (h >= 1.0 - 1e-10)):
                continue
            M_mat = np.eye(m, dtype=np.float64) - (Q @ Q.T)
            M2 = M_mat * M_mat
            d_vec = np.where(active_m, (a_n * a_n) / omh_p, 0.0)
            tr_k = float(np.sum(d_vec * omh))
            tr_k2 = float(d_vec @ (M2 @ d_vec))
            v_des_n = float(np.sum(np.where(active_m, a_n * a_n, 0.0)))
            if tr_k <= 1e-24 or tr_k2 <= 1e-30 * tr_k * tr_k or v_des_n <= 1e-24:
                continue
            df_bm_p = float(np.clip((tr_k * tr_k) / tr_k2, 1.0, float(m - rank)))

            # Per-arm decomposition on binary / stratified / pairwise contrasts (excluding coupled interior doses)
            pos_m = a_n > 1e-10
            neg_m = a_n < -1e-10
            zero_m = ~active_m
            arm_ok = False
            w0_p = w1_p = df0_p = df1_p = rho_p = 0.0
            if np.any(pos_m) and np.any(neg_m):
                two_level_a = (
                    float(np.max(np.abs(a_n[pos_m] - a_n[pos_m][0]))) <= 1e-8
                    and float(np.max(np.abs(a_n[neg_m] - a_n[neg_m][0]))) <= 1e-8
                )
                zero_orth = (not np.any(zero_m)) or (
                    float(np.max(np.abs(M_mat[np.ix_(active_m, zero_m)]))) <= 1e-10
                )
                if (is_bin_full or two_level_a) and zero_orth:
                    d0_v = np.where(neg_m, d_vec, 0.0)
                    d1_v = np.where(pos_m, d_vec, 0.0)
                    tr0 = float(np.sum(d0_v * omh))
                    tr1 = float(np.sum(d1_v * omh))
                    tr0_2 = float(d0_v @ (M2 @ d0_v))
                    tr1_2 = float(d1_v @ (M2 @ d1_v))
                    if tr0 > 1e-24 and tr1 > 1e-24 and tr0_2 > 0.0 and tr1_2 > 0.0:
                        df0_c = (tr0 * tr0) / tr0_2
                        df1_c = (tr1 * tr1) / tr1_2
                        if df0_c >= 1.0 - 1e-6 and df1_c >= 1.0 - 1e-6:
                            tr01 = float(d0_v @ (M2 @ d1_v))
                            w0_p = tr0 / (tr0 + tr1)
                            w1_p = tr1 / (tr0 + tr1)
                            df0_p = max(df0_c, 1.0)
                            df1_p = max(df1_c, 1.0)
                            rho_p = float(np.clip(tr01 / math.sqrt(tr0_2 * tr1_2), 0.0, 1.0))
                            arm_ok = True

            # Vectorized scale-free OLS residuals & HC2/HC3 arm variances (zero overflow/underflow)
            R_n = Y_n @ M_mat.T
            z2_n = (R_n * R_n) * d_vec[None, :]
            s2_n = np.sum(z2_n, axis=1) / v_des_n
            # Filter float64 projection roundoff on exact zero-variance proteins
            nz_s2 = (row_scale > 0.0) & (s2_n > 1e-24)
            df_bm_arr[pos_arr] = df_bm_p
            log_v_des[pos_arr] = log_v_des_ols_u + log_c_scale2
            log_s2_hc2[pos_arr] = np.where(
                nz_s2, log_rscale2 + np.log(np.maximum(s2_n, 1e-300)), np.nan
            )
            ok_c[pos_arr] = True
            if arm_ok:
                use_arm[pos_arr] = True
                w0_arr[pos_arr] = w0_p
                w1_arr[pos_arr] = w1_p
                df0_arr[pos_arr] = df0_p
                df1_arr[pos_arr] = df1_p
                rho01_arr[pos_arr] = rho_p
                s2_0_n = np.sum(z2_n[:, neg_m], axis=1) / (w0_p * v_des_n)
                s2_1_n = np.sum(z2_n[:, pos_m], axis=1) / (w1_p * v_des_n)
                log_s2_0_arr[pos_arr] = np.where(
                    (row_scale > 0.0) & (s2_0_n > 1e-24),
                    log_rscale2 + np.log(np.maximum(s2_0_n, 1e-300)),
                    -np.inf,
                )
                log_s2_1_arr[pos_arr] = np.where(
                    (row_scale > 0.0) & (s2_1_n > 1e-24),
                    log_rscale2 + np.log(np.maximum(s2_1_n, 1e-300)),
                    -np.inf,
                )
            continue

        # Huber branch (df_resid > 6 with finite c_huber): exact shift/scale-invariant Q-space IRLS
        df_fac_h = math.sqrt(float(m) / max(float(m - rank), 1.0))
        eye_r = np.eye(rank, dtype=np.float64)
        for loc_i, pos in enumerate(pos_list):
            g = int(cand_idx[pos])
            rs_g = float(row_scale[loc_i])
            if not math.isfinite(rs_g):
                continue
            y_n = Y_n[loc_i]
            # Exact zero-variance protein OR >=50% exact-tie-floor row (MAD breakdown guard):
            # use unclipped OLS HC2/HC3 kernel so zero-inflated pre-logged matrices never collapse SE -> 0.
            r_ols_n = y_n - (Q @ (Q.T @ y_n))
            is_tie_row = tie_floor_mask is not None and bool(tie_floor_mask[g])
            if rs_g <= 0.0 or float(np.dot(r_ols_n, r_ols_n)) <= 1e-24 or is_tie_row:
                a_u0 = Q @ c_q_unit
                a_s0 = float(np.max(np.abs(a_u0)))
                if math.isfinite(a_s0) and a_s0 > 0.0:
                    a_n0 = a_u0 / a_s0
                    h0 = np.sum(Q * Q, axis=1)
                    omh0 = np.maximum(1.0 - h0, 1e-12)
                    omh0_p = omh0 * omh0 if lev_pow == 2.0 else omh0
                    act0 = np.abs(a_n0) > 1e-10
                    if not np.any(act0 & (h0 >= 1.0 - 1e-10)):
                        M0 = np.eye(m, dtype=np.float64) - (Q @ Q.T)
                        M02 = M0 * M0
                        d0v = np.where(act0, (a_n0 * a_n0) / omh0_p, 0.0)
                        tk0 = float(np.sum(d0v * omh0))
                        tk02 = float(d0v @ (M02 @ d0v))
                        v_des0 = float(np.sum(np.where(act0, a_n0 * a_n0, 0.0)))
                        if tk0 > 1e-24 and tk02 > 1e-30 * tk0 * tk0 and v_des0 > 1e-24:
                            df_bm_arr[pos] = float(np.clip((tk0 * tk0) / tk02, 1.0, float(m - rank)))
                            log_v_des[pos] = log_v_des_ols_u + log_c_scale2
                            if is_tie_row and rs_g > 0.0:
                                z2_0 = (r_ols_n * r_ols_n) * d0v
                                s2_0 = float(np.sum(z2_0)) / v_des0
                                log_s2_hc2[pos] = (
                                    float(log_rscale2[loc_i]) + math.log(s2_0) if s2_0 > 1e-24 else np.nan
                                )
                                pos_m0 = a_n0 > 1e-10
                                neg_m0 = a_n0 < -1e-10
                                zero_m0 = ~act0
                                if np.any(pos_m0) and np.any(neg_m0):
                                    two_l0 = (
                                        float(np.max(np.abs(a_n0[pos_m0] - a_n0[pos_m0][0]))) <= 1e-8
                                        and float(np.max(np.abs(a_n0[neg_m0] - a_n0[neg_m0][0]))) <= 1e-8
                                    )
                                    z_orth0 = (not np.any(zero_m0)) or (
                                        float(np.max(np.abs(M0[np.ix_(act0, zero_m0)]))) <= 1e-10
                                    )
                                    if (is_bin_full or two_l0) and z_orth0:
                                        d0_0 = np.where(neg_m0, d0v, 0.0)
                                        d1_0 = np.where(pos_m0, d0v, 0.0)
                                        t0_0 = float(np.sum(d0_0 * omh0))
                                        t1_0 = float(np.sum(d1_0 * omh0))
                                        t0_2 = float(d0_0 @ (M02 @ d0_0))
                                        t1_2 = float(d1_0 @ (M02 @ d1_0))
                                        if t0_0 > 1e-24 and t1_0 > 1e-24 and t0_2 > 0.0 and t1_2 > 0.0:
                                            df0_0 = (t0_0 * t0_0) / t0_2
                                            df1_0 = (t1_0 * t1_0) / t1_2
                                            if df0_0 >= 1.0 - 1e-6 and df1_0 >= 1.0 - 1e-6:
                                                t01_0 = float(d0_0 @ (M02 @ d1_0))
                                                w0_0 = t0_0 / (t0_0 + t1_0)
                                                w1_0 = t1_0 / (t0_0 + t1_0)
                                                use_arm[pos] = True
                                                w0_arr[pos] = w0_0
                                                w1_arr[pos] = w1_0
                                                df0_arr[pos] = max(df0_0, 1.0)
                                                df1_arr[pos] = max(df1_0, 1.0)
                                                rho01_arr[pos] = float(np.clip(t01_0 / math.sqrt(t0_2 * t1_2), 0.0, 1.0))
                                                s2_0_a = float(np.sum(z2_0[neg_m0])) / (w0_0 * v_des0)
                                                s2_1_a = float(np.sum(z2_0[pos_m0])) / (w1_0 * v_des0)
                                                log_s2_0_arr[pos] = (
                                                    float(log_rscale2[loc_i]) + math.log(s2_0_a)
                                                    if s2_0_a > 1e-24
                                                    else -np.inf
                                                )
                                                log_s2_1_arr[pos] = (
                                                    float(log_rscale2[loc_i]) + math.log(s2_1_a)
                                                    if s2_1_a > 1e-24
                                                    else -np.inf
                                                )
                            ok_c[pos] = True
                continue
            if (is_stratified_multi or has_const_col) and float(max_shift_row[loc_i]) > 1e3 * rs_g:
                b_q = Q.T @ y_n
                for _it in range(max(int(max_iter), 1)):
                    r_n = y_n - (Q @ b_q)
                    mad_n = 1.4826 * float(np.median(np.abs(r_n))) * df_fac_h
                    ols_n = math.sqrt(float(np.dot(r_n, r_n)) / max(float(m - rank), 1.0))
                    sig_n = max(mad_n if mad_n > 1e-6 * ols_n else ols_n, 1e-12)
                    u_n = r_n / sig_n
                    abs_u = np.abs(u_n)
                    w_n = np.where(abs_u <= c_num, 1.0, c_num / np.maximum(abs_u, 1e-12))
                    H_q = (Q.T * w_n[None, :]) @ Q + 1e-10 * eye_r
                    b_new = np.linalg.solve(H_q, Q.T @ (w_n * y_n))
                    if float(np.max(np.abs(b_new - b_q))) < tol * (1.0 + float(np.max(np.abs(b_q)))):
                        b_q = b_new
                        break
                    b_q = b_new
                r_n = y_n - (Q @ b_q)
                mad_n = 1.4826 * float(np.median(np.abs(r_n))) * df_fac_h
                ols_n = math.sqrt(float(np.dot(r_n, r_n)) / max(float(m - rank), 1.0))
                sig_n = max(mad_n if mad_n > 1e-6 * ols_n else ols_n, 1e-12)
            else:
                sig_g = float(sig_out[g])
                if not (math.isfinite(sig_g) and sig_g > 0.0):
                    continue
                r_n = (Y_grp[loc_i] - (X_o @ beta_out[g])) / rs_g
                sig_n = sig_g / rs_g
            u_g = r_n / sig_n
            psi_u = np.clip(u_g, -c_num, c_num)
            w_jac = (np.abs(u_g) <= c_num).astype(np.float64)
            H_w = Q.T @ (w_jac[:, None] * Q)
            ev_w = np.linalg.eigvalsh(H_w)
            if ev_w[0] <= 1e-6 * max(float(ev_w[-1]), 1e-12) or ev_w[0] <= 1e-10:
                w_jac = np.maximum(w_jac, 0.05)
                H_w = Q.T @ (w_jac[:, None] * Q)
            try:
                B_w = np.linalg.inv(H_w)
            except np.linalg.LinAlgError:
                B_w = np.linalg.pinv(H_w)
            v_q = B_w @ c_q_unit
            v_des_u = float(np.dot(c_q_unit, v_q))
            if not (math.isfinite(v_des_u) and v_des_u > 0.0):
                continue
            a_u = Q @ v_q
            a_scale = float(np.max(np.abs(a_u)))
            if not (math.isfinite(a_scale) and a_scale > 0.0):
                continue
            a_n = a_u / a_scale
            QB = Q @ B_w
            h_w = w_jac * np.sum(QB * Q, axis=1)
            omh = np.maximum(1.0 - h_w, 1e-12)
            omh_p = omh * omh if lev_pow == 2.0 else omh
            active_m = np.abs(a_n) > 1e-10
            if np.any(active_m & (h_w >= 1.0 - 1e-10)):
                continue
            # Match ordinary HC2/HC3 Bell-McCaffrey score-projection kernel (I - diag(w) Q B Q^T)
            M_w = np.eye(m, dtype=np.float64) - (QB @ (Q.T * w_jac[None, :]))
            G_mat = M_w.T @ M_w
            G2 = G_mat * G_mat
            g_diag = np.maximum(np.diag(G_mat), 0.0)
            d_vec = np.where(active_m, (a_n * a_n) / omh_p, 0.0)
            tr_k = float(np.dot(d_vec, g_diag))
            tr_k2 = float(d_vec @ (G2 @ d_vec))
            if tr_k <= 1e-24 or tr_k2 <= 1e-30 * tr_k * tr_k:
                continue
            df_bm_p = float(np.clip((tr_k * tr_k) / tr_k2, 1.0, float(m - rank)))

            e_eff_n = sig_n * psi_u
            z2_u = ((a_u * e_eff_n) ** 2) / omh_p
            v_hc_u = float(np.sum(z2_u))
            s2_n = v_hc_u / v_des_u
            df_bm_arr[pos] = df_bm_p
            log_v_des[pos] = math.log(v_des_u) + log_cq_scale2 + log_c_scale2
            log_s2_hc2[pos] = (
                float(log_rscale2[loc_i]) + math.log(s2_n) if s2_n > 1e-24 else np.nan
            )
            ok_c[pos] = True

            pos_m = a_n > 1e-10
            neg_m = a_n < -1e-10
            zero_m = ~active_m
            if np.any(pos_m) and np.any(neg_m):
                two_level_a = (
                    float(np.max(np.abs(a_n[pos_m] - a_n[pos_m][0]))) <= 1e-8
                    and float(np.max(np.abs(a_n[neg_m] - a_n[neg_m][0]))) <= 1e-8
                )
                g_scale = max(float(np.max(g_diag)), 1.0)
                zero_orth = (not np.any(zero_m)) or (
                    float(np.max(np.abs(G_mat[np.ix_(active_m, zero_m)]))) <= 1e-10 * g_scale
                )
                if (is_bin_full or two_level_a) and zero_orth:
                    d0_v = np.where(neg_m, d_vec, 0.0)
                    d1_v = np.where(pos_m, d_vec, 0.0)
                    tr0 = float(np.dot(d0_v, g_diag))
                    tr1 = float(np.dot(d1_v, g_diag))
                    tr0_2 = float(d0_v @ (G2 @ d0_v))
                    tr1_2 = float(d1_v @ (G2 @ d1_v))
                    if tr0 > 1e-24 and tr1 > 1e-24 and tr0_2 > 0.0 and tr1_2 > 0.0:
                        df0_c = (tr0 * tr0) / tr0_2
                        df1_c = (tr1 * tr1) / tr1_2
                        if df0_c >= 1.0 - 1e-6 and df1_c >= 1.0 - 1e-6:
                            tr01 = float(d0_v @ (G2 @ d1_v))
                            w0_p = tr0 / (tr0 + tr1)
                            w1_p = tr1 / (tr0 + tr1)
                            use_arm[pos] = True
                            w0_arr[pos] = w0_p
                            w1_arr[pos] = w1_p
                            df0_arr[pos] = max(df0_c, 1.0)
                            df1_arr[pos] = max(df1_c, 1.0)
                            rho01_arr[pos] = float(np.clip(tr01 / math.sqrt(tr0_2 * tr1_2), 0.0, 1.0))
                            s2_0_n = float(np.sum(z2_u[neg_m])) / (w0_p * v_des_u)
                            s2_1_n = float(np.sum(z2_u[pos_m])) / (w1_p * v_des_u)
                            log_s2_0_arr[pos] = (
                                float(log_rscale2[loc_i]) + math.log(s2_0_n)
                                if s2_0_n > 1e-24
                                else -np.inf
                            )
                            log_s2_1_arr[pos] = (
                                float(log_rscale2[loc_i]) + math.log(s2_1_n)
                                if s2_1_n > 1e-24
                                else -np.inf
                            )

    # Stage A: Fit unbiased trended Winsorized scale prior s0^2(A_g[, log K_g]) and heavy-tail-aware d0
    fit_ok = ok_c & np.isfinite(log_s2_hc2) & np.isfinite(df_bm_arr) & (df_bm_arr > 0.0)
    n_eb = int(np.sum(fit_ok))
    do_eb = (
        n_eb >= 10
        and (math.isfinite(eb_small_n_threshold) or math.isinf(eb_small_n_threshold))
        and eb_small_n_threshold > 0.0
        and float(np.median(df_bm_arr[fit_ok])) < eb_small_n_threshold
    )

    d0_global = 0.0
    d0_all = np.zeros(M_c, dtype=np.float64)
    log_s0_all = np.zeros(M_c, dtype=np.float64)
    surf_meta: dict[str, Any] | None = None
    k_eff_full = (
        np.asarray(precursor_counts, dtype=np.float64)
        if precursor_counts is not None
        else None
    )
    if do_eb:
        df_eb = df_bm_arr[fit_ok]
        ls2_eb = log_s2_hc2[fit_ok]
        if k_eff_full is not None:
            k_cand = k_eff_full[cand_idx]
            log_s0_all, d0_all, d0_global, surf_meta = _fit_2d_ak_eb_surface(
                ls2_eb,
                df_eb,
                mean_abund_c[fit_ok],
                mean_abund_c,
                k_cand[fit_ok],
                k_cand,
                eb_trend=eb_trend,
                eb_robust=True,
                d0_cap=d0_cap,
                d0_combine="min",
            )
        else:
            ab_s_1d = np.zeros(0, dtype=np.float64)
            tr_s_1d = np.zeros(0, dtype=np.float64)
            ab_med_1d = 0.0
            if eb_trend:
                half_d = 0.5 * np.maximum(df_eb, 1.0)
                z_bc = ls2_eb - _digamma_np(half_d) + np.log(half_d)
                ab_fit = mean_abund_c[fit_ok]
                ab_med_1d = float(np.median(ab_fit))
                trend_fit = _lowess_1d_trend(ab_fit, z_bc, frac=0.35)
                order_ab = np.argsort(ab_fit, kind="mergesort")
                ab_s_1d = ab_fit[order_ab]
                tr_s_1d = trend_fit[order_ab]
                trend_all = np.interp(
                    np.where(np.isfinite(mean_abund_c), mean_abund_c, ab_med_1d),
                    ab_s_1d,
                    tr_s_1d,
                )
                trend_eb = trend_fit
            else:
                med_ls2 = float(np.median(ls2_eb))
                trend_eb = np.full(n_eb, med_ls2, dtype=np.float64)
                trend_all = np.full(M_c, med_ls2, dtype=np.float64)

            rel_eb = np.exp(np.clip(ls2_eb - trend_eb, -700.0, 700.0))
            d0_win, s0_rel, _ = _smyth_eb_robust(
                rel_eb, df_eb, robust=True, d0_cap=d0_cap, compute_per_gene_d0=False
            )
            d0_smyth, _, _ = _smyth_eb_parameters_pure(rel_eb, df_eb)
            d0_global = max(0.0, min(float(d0_win), float(d0_smyth), float(d0_cap)))
            d0_all = np.full(M_c, d0_global, dtype=np.float64)
            log_s0_rel_1d = math.log(max(float(s0_rel), 1e-300))
            log_s0_all = log_s0_rel_1d + trend_all
            surf_meta = {
                "has_k_var": False,
                "u_centers": np.zeros(0, dtype=np.float64),
                "fk_iso": np.zeros(0, dtype=np.float64),
                "d0_iso": np.zeros(0, dtype=np.float64),
                "u_med": 0.0,
                "ab_s": ab_s_1d,
                "fa_s": tr_s_1d,
                "ab_med": ab_med_1d,
                "fa_const": float(trend_all[0]) if (not eb_trend and M_c > 0) else 0.0,
                "log_s0_rel": log_s0_rel_1d,
                "d0_global": d0_global,
            }

    # Stratified multi-block interaction variance component (exact 0 when S < 2 or do_eb is False)
    if is_stratified_multi and do_eb:
        log_v_int_all, df_int_eff_all, is_out_dom_all, log_v_w_eb_all, df_w_eb_all = (
            _estimate_stratified_interaction_var(
                Y_raw,
                valid,
                cand_idx,
                case_m_s,
                ctrl_m_s,
                strata_s,
                n_strata_s,
                log_c_unit2_s,
                log_s0_all,
                d0_global,
                do_eb,
            )
        )
    else:
        log_v_int_all = np.full(M_c, -np.inf, dtype=np.float64)
        df_int_eff_all = np.ones(M_c, dtype=np.float64)
        is_out_dom_all = np.zeros(M_c, dtype=bool)
        log_v_w_eb_all = np.full(M_c, -np.inf, dtype=np.float64)
        df_w_eb_all = np.ones(M_c, dtype=np.float64)

    # Stage B: Per-arm Behrens-Fisher moderation with Phipson empirical tail-rank attenuation (scale-free log algebra)
    ok_pos = np.flatnonzero(ok_c)
    if ok_pos.size == 0:
        return se_res, t_res, df_res, p_res

    arm_pos = ok_pos[use_arm[ok_pos]]
    gen_pos = ok_pos[~use_arm[ok_pos]]

    def _finalize_positions(pos_idx: np.ndarray, log_se_new: np.ndarray, df_new: np.ndarray) -> None:
        if pos_idx.size == 0:
            return
        g_idx = cand_idx[pos_idx]
        se_orig = se_out[g_idx]
        t_orig = t_out[g_idx]
        lfc_orig = lfc_out[g_idx]
        has_s2 = np.isfinite(log_s2_hc2[pos_idx])
        se_mod = se_mod_out[g_idx]
        lse_mod_c = log_se_mod_c[pos_idx]
        shift_risk = has_shift_risk_c[pos_idx]
        log_se_floor_orig = np.where(
            np.isfinite(se_mod) & (se_mod > 0.0),
            np.log(np.maximum(se_mod, np.finfo(float).tiny)) + 0.5 * math.log(1e-6),
            -745.0,
        )
        log_se_floor = np.where(
            shift_risk,
            np.where(np.isfinite(lse_mod_c), lse_mod_c + 0.5 * math.log(1e-6), -745.0),
            log_se_floor_orig,
        )
        log_se_use = np.maximum(log_se_new, log_se_floor)
        df_use = np.where(np.isfinite(df_new), np.maximum(df_new, 1.0), df_bm_arr[pos_idx])

        # Fold in non-negative stratified interaction variance component in log-space (Welch-Satterthwaite df)
        lvi_pos = log_v_int_all[pos_idx]
        has_vi = np.isfinite(lvi_pos)
        if np.any(has_vi):
            log_se_use = log_se_use.copy()
            df_use = df_use.copy()
            out_pos = has_vi & is_out_dom_all[pos_idx]
            glob_pos = has_vi & (~out_pos)
            # Global pooled tau2_0: fold into base variance with independent lab-contrast df
            if np.any(glob_pos):
                log_vb = 2.0 * log_se_use[glob_pos]
                log_vi = lvi_pos[glob_pos]
                log_vt = np.logaddexp(log_vb, log_vi)
                pb = np.exp(np.clip(log_vb - log_vt, -700.0, 0.0))
                pi = np.exp(np.clip(log_vi - log_vt, -700.0, 0.0))
                den_ws = (pb * pb) / np.maximum(df_use[glob_pos], 1.0) + (pi * pi) / np.maximum(
                    df_int_eff_all[pos_idx[glob_pos]], 1.0
                )
                log_se_use[glob_pos] = 0.5 * log_vt
                df_use[glob_pos] = np.maximum(1.0 / np.maximum(den_ws, 1e-300), 1.0)
            # Outlier-dominated tau2_g: combine non-double-counted moderated within-cell variance
            # V_within_eb + V_int with exact independent lab-contrast df (S_g - 1), flooring at V_base
            if np.any(out_pos):
                idx_o = pos_idx[out_pos]
                log_vb_o = 2.0 * log_se_use[out_pos]
                log_vw_o = log_v_w_eb_all[idx_o]
                df_w_o = df_w_eb_all[idx_o]
                log_vi_o = lvi_pos[out_pos]
                df_i_o = df_int_eff_all[idx_o]
                has_vw = np.isfinite(log_vw_o)
                log_vre = np.where(has_vw, np.logaddexp(log_vw_o, log_vi_o), log_vi_o)
                pw_o = np.where(has_vw, np.exp(np.clip(np.where(has_vw, log_vw_o - log_vre, -700.0), -700.0, 0.0)), 0.0)
                pi_o = np.exp(np.clip(log_vi_o - log_vre, -700.0, 0.0))
                den_re = (pw_o * pw_o) / np.maximum(df_w_o, 1.0) + (pi_o * pi_o) / np.maximum(df_i_o, 1.0)
                df_re = np.maximum(1.0 / np.maximum(den_re, 1e-300), 1.0)
                use_re = log_vre > log_vb_o
                log_se_use[out_pos] = np.where(use_re, 0.5 * log_vre, log_se_use[out_pos])
                df_use[out_pos] = np.where(use_re, df_re, df_use[out_pos])

        se_post = np.exp(np.clip(log_se_use, -745.0, 709.0))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            has_ratio = has_s2 & (~shift_risk) & (se_orig > 0.0) & np.isfinite(t_orig)
            log_se_orig = np.where(has_ratio, np.log(np.maximum(se_orig, np.finfo(float).tiny)), 0.0)
            t_ratio = t_orig * np.exp(np.clip(log_se_orig - log_se_use, -700.0, 700.0))
            t_direct = np.where(
                lfc_orig == 0.0,
                0.0,
                np.where(se_post > 0.0, lfc_orig / se_post, np.copysign(np.inf, lfc_orig)),
            )
            t_post = np.where(t_orig == 0.0, 0.0, np.where(has_ratio, t_ratio, t_direct))
        p_post = _two_sided_student_p(t_post, df_use)
        se_res[g_idx] = se_post
        t_res[g_idx] = t_post
        df_res[g_idx] = df_use
        p_res[g_idx] = p_post

    if arm_pos.size > 0:
        w0 = w0_arr[arm_pos]
        w1 = w1_arr[arm_pos]
        log_w0 = np.log(w0)
        log_w1 = np.log(w1)
        df0 = df0_arr[arm_pos]
        df1 = df1_arr[arm_pos]
        rho = rho01_arr[arm_pos]
        ls2_0 = log_s2_0_arr[arm_pos]
        ls2_1 = log_s2_1_arr[arm_pos]
        lv_des = log_v_des[arm_pos]
        d0_arm = d0_all[arm_pos]

        if np.any(d0_arm > 0.0):
            ls0 = log_s0_all[arm_pos]
            dl0 = np.where(np.isfinite(ls2_0), ls2_0 - ls0, -np.inf)
            dl1 = np.where(np.isfinite(ls2_1), ls2_1 - ls0, -np.inf)
            r0 = np.where(np.isfinite(dl0), np.exp(np.clip(dl0, -700.0, 700.0)), 0.0)
            r1 = np.where(np.isfinite(dl1), np.exp(np.clip(dl1, -700.0, 700.0)), 0.0)
            a0, a1 = _compute_gated_arm_attenuation(
                r0, r1, ls2_0, ls2_1, df0, df1, rho, d0_arm, is_stratified_multi, tau=tau
            )
            d00 = w0 * d0_arm * a0
            d01 = w1 * d0_arm * a1
            rt0 = (df0 * r0 + d00) / np.maximum(df0 + d00, 1e-300)
            rt1 = (df1 * r1 + d01) / np.maximum(df1 + d01, 1e-300)
            if eb_mode == "upward_safe":
                rt0 = np.maximum(r0, rt0)
                rt1 = np.maximum(r1, rt1)
                df0_p = np.where(
                    r0 <= 1.0, df0 + d00, df0 + d00 * np.minimum(1.0, 1.0 / np.maximum(r0, 1e-30))
                )
                df1_p = np.where(
                    r1 <= 1.0, df1 + d01, df1 + d01 * np.minimum(1.0, 1.0 / np.maximum(r1, 1e-30))
                )
            else:
                df0_p = df0 + d00
                df1_p = df1 + d01
            log_rt0 = np.where(dl0 > 300.0, dl0, np.log(np.maximum(rt0, 1e-300)))
            log_rt1 = np.where(dl1 > 300.0, dl1, np.log(np.maximum(rt1, 1e-300)))
            log_v0 = log_w0 + log_rt0
            log_v1 = log_w1 + log_rt1
            m_v = np.maximum(log_v0, log_v1)
            u0 = np.where(np.isfinite(log_v0), np.exp(np.clip(log_v0 - m_v, -700.0, 0.0)), 0.0)
            u1 = np.where(np.isfinite(log_v1), np.exp(np.clip(log_v1 - m_v, -700.0, 0.0)), 0.0)
            u_sum = u0 + u1
            p0 = np.divide(u0, u_sum, out=np.full_like(u0, 0.5), where=u_sum > 0.0)
            p1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
            log_se_arm = 0.5 * (lv_des + ls0 + m_v + np.log(np.maximum(u_sum, 1e-300)))
        else:
            df0_p = df0
            df1_p = df1
            log_v0 = log_w0 + ls2_0
            log_v1 = log_w1 + ls2_1
            both_zero = (~np.isfinite(log_v0)) & (~np.isfinite(log_v1))
            m_v = np.where(both_zero, -np.inf, np.maximum(log_v0, log_v1))
            m_v_safe = np.where(both_zero, 0.0, m_v)
            d_v0 = np.where(np.isfinite(log_v0), log_v0 - m_v_safe, -700.0)
            d_v1 = np.where(np.isfinite(log_v1), log_v1 - m_v_safe, -700.0)
            u0 = np.where(np.isfinite(log_v0), np.exp(np.clip(d_v0, -700.0, 0.0)), 0.0)
            u1 = np.where(np.isfinite(log_v1), np.exp(np.clip(d_v1, -700.0, 0.0)), 0.0)
            u_sum = u0 + u1
            p0 = np.divide(u0, u_sum, out=np.full_like(u0, 0.5), where=u_sum > 0.0)
            p1 = np.divide(u1, u_sum, out=np.full_like(u1, 0.5), where=u_sum > 0.0)
            log_se_arm = np.where(
                both_zero,
                -745.0,
                0.5 * (lv_des + m_v + np.log(np.maximum(u_sum, 1e-300))),
            )

        cross_term = (
            2.0
            * rho
            * (p0 / np.sqrt(df0_p))
            * (p1 / np.sqrt(df1_p))
            * np.sqrt(df0 / df0_p)
            * np.sqrt(df1 / df1_p)
        )
        den = (p0 * p0) / df0_p + (p1 * p1) / df1_p + cross_term
        df_arm = np.where(
            (u_sum > 0.0) & (den > 0.0),
            1.0 / np.maximum(den, 1e-300),
            df_bm_arr[arm_pos],
        )
        _finalize_positions(arm_pos, log_se_arm, df_arm)

    if gen_pos.size > 0:
        df_g = df_bm_arr[gen_pos]
        ls2_g = log_s2_hc2[gen_pos]
        lv_des = log_v_des[gen_pos]
        d0_gen = d0_all[gen_pos]
        if np.any(d0_gen > 0.0):
            ls0 = log_s0_all[gen_pos]
            dlg = np.where(np.isfinite(ls2_g), ls2_g - ls0, -np.inf)
            r_g = np.where(np.isfinite(dlg), np.exp(np.clip(dlg, -700.0, 700.0)), 0.0)
            a_g = _phipson_arm_attenuation(r_g, df_g, d0_gen)
            d0_g = d0_gen * a_g
            rt_raw = (df_g * r_g + d0_g) / np.maximum(df_g + d0_g, 1e-300)
            rt_g = np.maximum(r_g, rt_raw)
            df_gen = np.where(
                r_g <= 1.0,
                df_g + d0_g,
                df_g + d0_g * np.minimum(1.0, 1.0 / np.maximum(r_g, 1e-30)),
            )
            log_rt_g = np.where(dlg > 300.0, dlg, np.log(np.maximum(rt_g, 1e-300)))
            log_se_gen = 0.5 * (lv_des + ls0 + log_rt_g)
        else:
            df_gen = df_g
            log_se_gen = np.where(np.isfinite(ls2_g), 0.5 * (lv_des + ls2_g), -745.0)
        _finalize_positions(gen_pos, log_se_gen, df_gen)

    # Singleton-arm (1, m) prior backstop (single-stratum binary contrasts only):
    # Rescues valid_prot proteins with n0 == 1, n1 >= 2 (or vice versa) that HC2/HC3
    # marks unrep (se = 1e6, p = 1.0 due to leverage h_ii = 1.0), using a conservative
    # downward-discounted EB prior df d0_eff = d0 * d0 / (d0 + 2) + Phipson outlier guard.
    if (
        singleton_arm_backstop
        and is_bin_s
        and (n_strata_s == 1)
        and (n_both_s == 1)
        and do_eb
        and (surf_meta is not None)
        and (d0_global > 0.0)
    ):
        sing_cand = np.flatnonzero(valid_prot & converged & unrep & np.isfinite(lfc_out))
        if sing_cand.size > 0:
            n0_s = np.sum(valid[sing_cand][:, ctrl_m_s], axis=1)
            n1_s = np.sum(valid[sing_cand][:, case_m_s], axis=1)
            is_1m = ((n0_s == 1) & (n1_s >= 2)) | ((n1_s == 1) & (n0_s >= 2))
            sing_idx = sing_cand[is_1m]
            if sing_idx.size > 0:
                m_s = sing_idx.size
                n0_v = n0_s[is_1m].astype(np.float64)
                n1_v = n1_s[is_1m].astype(np.float64)
                df_obs_v = np.maximum(n0_v, n1_v) - 1.0
                log_s2_obs_v = np.full(m_s, -np.inf, dtype=np.float64)
                ab_s_v = np.full(m_s, np.nan, dtype=np.float64)
                lfc_s_v = lfc_out[sing_idx].copy()
                both_arms_m = ctrl_m_s | case_m_s
                for si, g in enumerate(sing_idx):
                    obs_g = valid[g]
                    y_all_g = Y_raw[g, obs_g & both_arms_m]
                    if y_all_g.size > 0:
                        pk_a = float(np.max(np.abs(y_all_g)))
                        if pk_a > 1e150:
                            ab_s_v[si] = 2.0 * float(np.mean(0.5 * y_all_g))
                        else:
                            ab_s_v[si] = float(np.mean(y_all_g))
                    rep_m = (obs_g & case_m_s) if (n1_v[si] >= 2.0) else (obs_g & ctrl_m_s)
                    y_rep = Y_raw[g, rep_m]
                    pk_r = float(np.max(np.abs(y_rep)))
                    med_r = 2.0 * float(np.median(0.5 * y_rep)) if pk_r > 1e150 else float(np.median(y_rep))
                    y_rel = y_rep - med_r
                    r_rep = y_rel - float(np.mean(y_rel))
                    r_sc = float(np.max(np.abs(r_rep)))
                    if r_sc > 0.0 and math.isfinite(r_sc):
                        rn = r_rep / r_sc
                        s2_n = float(np.dot(rn, rn)) / df_obs_v[si]
                        if s2_n > 1e-24:
                            log_s2_obs_v[si] = 2.0 * math.log(r_sc) + math.log(s2_n)

                k_s_q = k_eff_full[sing_idx] if k_eff_full is not None else None
                ls0_s, d0_s_raw = _eval_2d_ak_eb_surface(ab_s_v, k_s_q, surf_meta)
                pos_s = d0_s_raw > 0.0
                if np.any(pos_s):
                    dl_s = np.where(np.isfinite(log_s2_obs_v), log_s2_obs_v - ls0_s, -np.inf)
                    r_s = np.where(np.isfinite(dl_s), np.exp(np.clip(dl_s, -700.0, 700.0)), 0.0)
                    ap_s = _phipson_arm_attenuation(r_s, df_obs_v, d0_s_raw)
                    # Conservative downward df discount accounting for unobserved singleton-arm heteroscedasticity
                    d0_eff_s = (d0_s_raw * d0_s_raw / (d0_s_raw + 2.0)) * ap_s
                    rt_s = (df_obs_v * r_s + d0_eff_s) / np.maximum(df_obs_v + d0_eff_s, 1e-300)
                    if eb_mode == "upward_safe":
                        rt_s = np.maximum(r_s, rt_s)
                        df_post_s = np.where(
                            r_s <= 1.0,
                            df_obs_v + d0_eff_s,
                            df_obs_v + d0_eff_s * np.minimum(1.0, 1.0 / np.maximum(r_s, 1e-30)),
                        )
                    else:
                        df_post_s = df_obs_v + d0_eff_s
                    log_rt_s = np.where(dl_s > 300.0, dl_s, np.log(np.maximum(rt_s, 1e-300)))
                    log_v_des_s = log_c_unit2_s + np.log(1.0 / n0_v + 1.0 / n1_v)
                    log_se_s = 0.5 * (log_v_des_s + ls0_s + log_rt_s)
                    se_post_s = np.exp(np.clip(log_se_s, -745.0, 709.0))
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        abs_lfc_s = np.abs(lfc_s_v)
                        t_mag_s = np.where(
                            abs_lfc_s > 0.0,
                            np.exp(np.clip(np.log(np.maximum(abs_lfc_s, np.finfo(float).tiny)) - log_se_s, -745.0, 709.0)),
                            0.0,
                        )
                        t_post_s = np.where(lfc_s_v == 0.0, 0.0, np.copysign(t_mag_s, lfc_s_v))
                    df_post_s = np.maximum(df_post_s, 1.0)
                    p_post_s = _two_sided_student_p(t_post_s, df_post_s)
                    upd_idx = sing_idx[pos_s]
                    se_res[upd_idx] = se_post_s[pos_s]
                    t_res[upd_idx] = t_post_s[pos_s]
                    df_res[upd_idx] = df_post_s[pos_s]
                    p_res[upd_idx] = p_post_s[pos_s]

    return se_res, t_res, df_res, p_res


def run_tmt_plex_proteomics(
    log2_abundance: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    plex_ids: np.ndarray | None,
    c_huber: float | str = 1.8,
    max_iter: int = 25,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    use_native: bool = True,
    n_threads: int = 0,
    eb_mode: str = "upward_safe",
    variance_estimator: str = "hc3",
    eb_trend: bool = False,
    eb_robust: bool = False,
    precursor_counts: np.ndarray | None = None,
    singleton_arm_backstop: bool = True,
    normalization: str = "none",
    mode_shift_warn_threshold: float | None = 0.05,
) -> dict[str, object]:
    """Huberized linear M-estimator for TMT mass-spec proteomics with exact CR2 plex-clustered sandwich.

    Fits per-protein IRLS with Huber score function `psi_c(r / sigma)` on continuous log2 protein/peptide
    ratios while cleanly masking per-protein `NaN` missingness. Computes the exact O(m_p*F + F^2) CR2
    TMT-plex clustered sandwich covariance (or HC3/HC2 when unclustered), exact Welch-Satterthwaite
    degrees of freedom on unclustered two-arm OLS HC2 and Bell-McCaffrey working-model Satterthwaite
    degrees of freedom on general/clustered designs, vanishing small-plex Smyth empirical Bayes variance
    moderation (`df < eb_small_n_threshold`, with optional df-debiased intensity-variance LOWESS trend
    and Phipson et al. Winsorized log-F robust outlier protection), and BH FDR.

    Parameters
    ----------
    log2_abundance : ndarray of shape (G, N)
        Continuous log2 protein/peptide ratio matrix (NaN allowed per protein/sample).
    X : ndarray of shape (N, F)
        Sample design matrix.
    contrast : ndarray of shape (F,)
        Linear contrast vector.
    plex_ids : ndarray of shape (N,) or None
        TMT plex / batch cluster labels. When None, falls back to unclustered HC3/HC2 sandwich.
    c_huber : float or "adaptive", default 1.8
        Huber clipping threshold (`np.inf` recovers exact OLS + CR2/HC; `"adaptive"` uses OLS
        when residual `df <= 6` and Huber `c = 1.8` when `df > 6`).
    max_iter : int, default 25
    tol : float, default 1e-6
    eb_small_n_threshold : float, default 30.0
        Median df below which Smyth (2004) digamma/trigamma EB variance moderation activates.
        Set to 0.0 to disable EB moderation.
    use_native : bool, default True
        Use the OpenMP C-ABI `quickmaffs_fit_tmt_cr2_f64` engine when available (exact parity fallback in Python).
    n_threads : int, default 0
        Number of OpenMP threads for the native engine (0 = auto).
    eb_mode : {"upward_safe", "two_sided"}, default "upward_safe"
        Empirical Bayes variance moderation mode.
    variance_estimator : {"hc3", "hc2", "moderated_hc2"}, default "hc3"
        Unclustered sandwich estimator used when `plex_ids is None` (ignored when `plex_ids` is set,
        which always uses exact CR2). `"moderated_hc2"` uses two-stage decoupled working-`df_BM`
        Moderated-HC2-EB with per-arm Behrens-Fisher subspace moderation and marginal upper-tail
        outlier attenuation.
    eb_trend : bool, default False
        Fit a smooth LOWESS intensity-variance trend `log s_0^2(A_g)` against per-protein mean
        observed log2 abundance before Smyth EB moderation.
    eb_robust : bool, default False
        Use Phipson et al. (2016) Winsorized EB prior with upper-tail hyper-variable `d_{0g}`
        protection.
    normalization : {"none", "mode"}, default "none"
        Optional label-blind Half-Sample Mode sample centering (`mode_center_log2`) before fitting,
        matching `run_tobit_mnar_de(normalization="mode")` to remove proteome-wide sample mode
        shifts (e.g. +0.08 to +0.40 log2 tumor-vs-normal baseline shifts in CPTAC cohorts).
    mode_shift_warn_threshold : float | None, default 0.05
        When `normalization="none"` and `G >= 50`, emit a `UserWarning` if the estimated contrast-projected
        sample mode shift exceeds this log2 threshold. Set to `None` to disable the warning.

    Returns
    -------
    dict with keys:
        beta, lfc_log2, se_log2, se_model_log2, t_stat, df_eff, p_raw, q_fdr,
        sigma_robust, n_obs, n_plex_obs, valid_protein, converged, n_iter, n_plexes,
        normalization, mode_shifts, delta_mode_log2, delta_mode_raw_log2
    """
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if variance_estimator not in ("hc3", "hc2", "moderated_hc2"):
        raise ValueError(
            f"variance_estimator must be 'hc3', 'hc2', or 'moderated_hc2', got {variance_estimator!r}."
        )
    if not isinstance(normalization, str):
        raise ValueError(f"normalization must be 'none' or 'mode', got {normalization!r}.")
    norm_l = normalization.strip().lower()
    if norm_l not in ("none", "mode"):
        raise ValueError(f"normalization must be 'none' or 'mode', got {normalization!r}.")
    warn_thr: float | None
    if mode_shift_warn_threshold is None:
        warn_thr = None
    else:
        if isinstance(mode_shift_warn_threshold, (bool, np.bool_, str, bytes)):
            raise ValueError(
                f"mode_shift_warn_threshold must be a finite non-negative float or None, "
                f"got {mode_shift_warn_threshold!r}."
            )
        try:
            warn_thr = float(mode_shift_warn_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"mode_shift_warn_threshold must be a finite non-negative float or None, "
                f"got {mode_shift_warn_threshold!r}."
            ) from exc
        if not (math.isfinite(warn_thr) and warn_thr >= 0.0):
            raise ValueError(
                f"mode_shift_warn_threshold must be a finite non-negative float or None, "
                f"got {mode_shift_warn_threshold!r}."
            )
    is_mod_hc2 = (variance_estimator == "moderated_hc2") and (plex_ids is None)
    base_ve = "hc2" if variance_estimator == "moderated_hc2" else variance_estimator
    if not isinstance(eb_trend, (bool, np.bool_)):
        raise TypeError(f"eb_trend must be a bool, got {type(eb_trend).__name__}.")
    if not isinstance(eb_robust, (bool, np.bool_)):
        raise TypeError(f"eb_robust must be a bool, got {type(eb_robust).__name__}.")
    if not isinstance(singleton_arm_backstop, (bool, np.bool_)):
        raise TypeError(
            f"singleton_arm_backstop must be a bool, got {type(singleton_arm_backstop).__name__}."
        )
    eb_trend_b = bool(eb_trend)
    eb_robust_b = bool(eb_robust)
    sing_backstop_b = bool(singleton_arm_backstop)
    prec_counts_arr: np.ndarray | None = None
    if precursor_counts is not None:
        prec_counts_arr = np.asarray(precursor_counts, dtype=np.float64).reshape(-1)
        y_tmp = np.asarray(log2_abundance)
        if y_tmp.ndim != 2 or prec_counts_arr.shape != (y_tmp.shape[0],):
            raise ValueError(
                f"precursor_counts must have shape ({y_tmp.shape[0] if y_tmp.ndim == 2 else 'G'},), "
                f"got {prec_counts_arr.shape}."
            )

    if isinstance(c_huber, str):
        if c_huber != "adaptive":
            raise ValueError(
                f"c_huber must be a positive number, inf, or 'adaptive', got {c_huber!r}."
            )
        c_num = 1.8
        adaptive = True
        _validate_fit_params(max_iter=max_iter, n_threads=n_threads)
    else:
        _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
        c_num = float(c_huber)
        adaptive = False

    if np.isnan(eb_small_n_threshold) or float(eb_small_n_threshold) < 0.0:
        raise ValueError(
            f"eb_small_n_threshold must be >= 0 (and not NaN), got {eb_small_n_threshold!r}."
        )
    if np.isnan(tol) or float(tol) < 0.0:
        raise ValueError(f"tol must be >= 0 (and not NaN), got {tol!r}.")
    Y_in = np.asarray(log2_abundance, dtype=np.float64)
    X_chk = np.asarray(X, dtype=np.float64)
    c_chk = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if Y_in.ndim != 2 or X_chk.ndim != 2:
        raise ValueError("log2_abundance and X must be 2D arrays.")
    G_in, N_in = Y_in.shape
    F_in = X_chk.shape[1]
    if N_in < 1 or F_in < 1:
        raise ValueError(f"run_tmt_plex_proteomics requires N >= 1 and F >= 1, got N={N_in}, F={F_in}.")
    if X_chk.shape != (N_in, F_in) or c_chk.shape != (F_in,):
        raise ValueError(f"Shape mismatch: Y={Y_in.shape}, X={X_chk.shape}, contrast={c_chk.shape}.")
    if not np.all(np.isfinite(X_chk)):
        raise ValueError("X must contain only finite values.")
    if not np.all(np.isfinite(c_chk)):
        raise ValueError("contrast must contain only finite values.")

    # Label-blind Half-Sample Mode shift estimation (and optional centering) across both native & Python paths.
    # Require >= 2 proteins observed in >= 2 samples for mode centering so a 1-protein panel never has its
    # sole biological signal subtracted out into exact zeros.
    n_elig_mode = int(np.sum(np.sum(np.isfinite(Y_in), axis=1) >= 2))
    if norm_l == "mode":
        if n_elig_mode < 2:
            raise ValueError(
                "run_tmt_plex_proteomics(normalization='mode') requires at least 2 proteins "
                f"observed in >= 2 samples to estimate sample mode shifts (got {n_elig_mode})."
            )
        Y_fit, mode_shifts = mode_center_log2(Y_in, return_shifts=True)
        Y_fit = np.asarray(Y_fit, dtype=np.float64)
    elif n_elig_mode >= 2 and N_in >= 2:
        _, mode_shifts = mode_center_log2(Y_in, return_shifts=True)
        Y_fit = Y_in
    else:
        mode_shifts = np.zeros(N_in, dtype=np.float64)
        Y_fit = Y_in
    mode_shifts = np.asarray(mode_shifts, dtype=np.float64)

    # Strictly GL(F)-, column-shift-, and column-scale-invariant estimable contrast projection
    # of mode_shifts using explicit intercept recovery + componentwise backward-error
    # estimability check (reduce_observed_design), so arbitrary invertible column mixing of
    # large-origin predictors preserves delta_mode_raw_log2 while sheared / F > N non-estimable
    # contrasts reliably yield NaN.
    delta_mode_raw = float("nan")
    if n_elig_mode >= 2 and N_in >= 2 and np.all(np.isfinite(mode_shifts)):
        eps_f64 = np.finfo(np.float64).eps
        u_int = intercept_weights(X_chk)
        if u_int is None:
            x_bar = np.mean(X_chk, axis=0)
            X_c = X_chk - x_bar[None, :]
            c_peaks = np.max(np.abs(X_c), axis=0)
            x_peaks = np.max(np.abs(X_chk), axis=0)
            nz_x = x_peaks > 0.0
            if bool(np.any(nz_x)):
                col_sc = np.where(c_peaks[nz_x] > 0.0, c_peaks[nz_x], x_peaks[nz_x])
                D_c = X_c[:, nz_x] / col_sc[None, :]
                _, s_d, vt_d = np.linalg.svd(D_c, full_matrices=True)
                s_dmax = float(s_d[0]) if s_d.size > 0 else 0.0
                max_amp = float(np.max(x_peaks[nz_x] / col_sc))
                tols_d = [max(N_in, F_in) * eps_f64 * max(s_dmax, 1.0)]
                if max_amp > 1e3:
                    tols_d.append(
                        max(tols_d[0], 64.0 * math.sqrt(float(N_in)) * max_amp * eps_f64)
                    )
                xb_nz = x_bar[nz_x]
                n_sd = s_d.size
                for tol_d in tols_d:
                    small_m = np.zeros(D_c.shape[1], dtype=bool)
                    small_m[:n_sd] = s_d <= tol_d
                    small_m[n_sd:] = True
                    if not bool(np.any(small_m)):
                        continue
                    V_cand = vt_d[small_m, :] / col_sc[None, :]
                    rn_v = np.linalg.norm(V_cand, axis=1)
                    good_v = rn_v > 0.0
                    if not bool(np.any(good_v)):
                        continue
                    V_rn = V_cand[good_v] / rn_v[good_v, None]
                    q_v, sv_v, _ = np.linalg.svd(V_rn.T, full_matrices=False)
                    sv_max = float(sv_v[0]) if sv_v.size > 0 else 0.0
                    if sv_max <= 0.0:
                        continue
                    Q_v = q_v[:, sv_v > max(D_c.shape[1], 1) * eps_f64 * sv_max]
                    proj_v = Q_v.T @ xb_nz
                    p2_v = float(np.dot(proj_v, proj_v))
                    if p2_v <= 0.0 or not math.isfinite(p2_v):
                        continue
                    u_nz = (Q_v @ proj_v) / p2_v
                    if not bool(np.all(np.isfinite(u_nz))):
                        continue
                    err_u = float(np.max(np.abs(X_chk[:, nz_x] @ u_nz - 1.0)))
                    cond_u = float(np.max(np.abs(X_chk[:, nz_x]) @ np.abs(u_nz)))
                    tol_bw = min(1e-5, max(64.0 * F_in * eps_f64 * cond_u, 1e-12))
                    if math.isfinite(err_u) and err_u <= tol_bw:
                        u_cand = np.zeros(F_in, dtype=np.float64)
                        u_cand[nz_x] = u_nz
                        u_int = u_cand
                        break

        if u_int is not None:
            lo_0 = np.min(X_chk, axis=0)
            hi_0 = np.max(X_chk, axis=0)
            const_0 = np.flatnonzero((lo_0 == hi_0) & (lo_0 != 0.0))
            if const_0.size > 0:
                X_ei = X_chk.copy()
                c_ei = c_chk.copy()
                k_c = int(const_0[0])
                h_x = np.zeros(F_in, dtype=np.float64)
                h_x[k_c] = 1.0 / float(lo_0[k_c])
            else:
                x_pk0 = np.max(np.abs(X_chk), axis=0)
                k_c = int(np.argmax(np.abs(u_int) * np.where(x_pk0 > 0.0, x_pk0, 1.0)))
                X_ei = X_chk.copy()
                c_ei = c_chk.copy()
                X_ei[:, k_c] = 1.0
                cu_val = float(np.dot(c_chk, u_int))
                if abs(cu_val) <= 1e-12 * float(np.dot(np.abs(c_chk), np.abs(u_int))):
                    cu_val = 0.0
                c_ei[k_c] = cu_val
                h_x = np.zeros(F_in, dtype=np.float64)
                h_x[k_c] = 1.0
            lo_x = np.min(X_ei, axis=0)
            hi_x = np.max(X_ei, axis=0)
            var_x = (h_x == 0.0) & (lo_x < hi_x)
            sh_x = 0.5 * np.where(var_x, lo_x, 0.0) + 0.5 * np.where(var_x, hi_x, 0.0)
            X_sc = X_ei - sh_x[None, :]
            hc_val = float(np.dot(h_x, c_ei))
            if abs(hc_val) <= 1e-12 * float(np.dot(np.abs(h_x), np.abs(c_ei))):
                hc_val = 0.0
            c_sc = c_ei - hc_val * sh_x
        else:
            h_x = np.zeros(F_in, dtype=np.float64)
            sh_x = np.zeros(F_in, dtype=np.float64)
            X_sc = X_chk.copy()
            c_sc = c_chk.copy()

        cs_x = np.max(np.abs(X_sc), axis=0)
        if not bool(np.any((cs_x == 0.0) & (c_sc != 0.0))):
            cs_safe = np.where(cs_x > 0.0, cs_x, 1.0)
            X_u = X_sc / cs_safe[None, :]
            c_u = c_sc / cs_safe
            drop_m, ok_m, _ = reduce_observed_design(X_u, c_u, cs_safe, sh_x, h_x)
            if ok_m:
                keep_m = np.ones(F_in, dtype=bool)
                if drop_m.size > 0:
                    keep_m[drop_m] = False
                if bool(np.any(keep_m)):
                    X_red = X_u[:, keep_m]
                    c_red = c_u[keep_m]
                    u_r, s_r, vt_r = np.linalg.svd(X_red, full_matrices=False)
                    s_rmax = float(s_r[0]) if s_r.size > 0 else 0.0
                    if (
                        s_rmax > 0.0
                        and float(s_r[-1]) > max(N_in, X_red.shape[1]) * eps_f64 * s_rmax
                    ):
                        # Textbook Golub-Van Loan backward-error check on each dropped-column
                        # null direction v_j (X_red @ alpha_j = X_u[:, j]) via 1-step refined
                        # SVD, closing the loose 1e-8 gap under GL(F)-mixed sheared designs.
                        est_tight = True
                        if drop_m.size > 0:
                            cond_r = float(s_rmax / float(s_r[-1]))
                            c_red_norm = float(np.linalg.norm(c_red))
                            for j_d in drop_m:
                                x_d = X_u[:, int(j_d)]
                                alpha_d = vt_r.T @ ((u_r.T @ x_d) / s_r)
                                resid_d = x_d - X_red @ alpha_d
                                alpha_d = alpha_d + vt_r.T @ ((u_r.T @ resid_d) / s_r)
                                err_d = abs(float(c_u[int(j_d)] - np.dot(alpha_d, c_red)))
                                bound_d = (
                                    64.0
                                    * max(N_in, F_in)
                                    * eps_f64
                                    * cond_r
                                    * (
                                        abs(float(c_u[int(j_d)]))
                                        + float(np.linalg.norm(alpha_d)) * c_red_norm
                                    )
                                )
                                if err_d > bound_d:
                                    est_tight = False
                                    break
                        if est_tight:
                            c_proj = vt_r @ c_red
                            u_m = u_r.T @ mode_shifts
                            delta_mode_raw = float(np.sum((c_proj / s_r) * u_m))

    delta_mode_eff = (0.0 if math.isfinite(delta_mode_raw) else float("nan")) if norm_l == "mode" else delta_mode_raw
    if (
        norm_l == "none"
        and warn_thr is not None
        and G_in >= 50
        and math.isfinite(delta_mode_raw)
        and abs(delta_mode_raw) > warn_thr
    ):
        warnings.warn(
            f"run_tmt_plex_proteomics detected a global sample mode shift of "
            f"{delta_mode_raw:+.4f} log2 along the contrast (threshold {warn_thr:.3g} log2) "
            "while normalization='none'. Pass normalization='mode' to mode-centre samples "
            "before fitting (matching run_tobit_mnar_de(normalization='mode')), or set "
            "mode_shift_warn_threshold=None to silence this diagnostic.",
            UserWarning,
            stacklevel=2,
        )

    # 50%-breakdown exact-tie-floor guard (e.g. unexpressed pre-logged RNA-seq rows with
    # >=50% exact 0.0s or exact floor/ceiling ties): MAD collapses to ~0 (or fails at exact 50%
    # even-N ties) so Huber clips non-floor observations and collapses SE.
    # Automatically fall back to OLS (c_huber=inf) strictly on tie-floor rows.
    tie_floor = np.zeros(G_in, dtype=bool)
    if math.isfinite(c_num) and G_in > 0 and N_in >= 4:
        fin_in = np.isfinite(Y_in)
        n_fin_in = np.sum(fin_in, axis=1)
        all_fin_in = bool(np.all(fin_in))
        if all_fin_in:
            med_in = np.median(Y_in, axis=1)
            mad_in = np.median(np.abs(Y_in - med_in[:, None]), axis=1)
            y_min_in = np.min(Y_in, axis=1)
            y_max_in = np.max(Y_in, axis=1)
            ptp_in = y_max_in - y_min_in
            tol_in = 1e-12 * ptp_in
            n_min_in = np.sum((Y_in - y_min_in[:, None]) <= tol_in[:, None], axis=1)
            n_max_in = np.sum((y_max_in[:, None] - Y_in) <= tol_in[:, None], axis=1)
            tie_floor = (ptp_in > 0.0) & (
                (mad_in <= tol_in) | (2 * n_min_in >= N_in) | (2 * n_max_in >= N_in)
            )
        else:
            for g_i in np.flatnonzero(n_fin_in >= 4):
                yg = Y_in[g_i, fin_in[g_i]]
                y_min_g = float(np.min(yg))
                y_max_g = float(np.max(yg))
                ptp_g = y_max_g - y_min_g
                if ptp_g > 0.0:
                    tol_g = 1e-12 * ptp_g
                    med_g = float(np.median(yg))
                    mad_g = float(np.median(np.abs(yg - med_g)))
                    n_min_g = int(np.sum((yg - y_min_g) <= tol_g))
                    n_max_g = int(np.sum((y_max_g - yg) <= tol_g))
                    n_fg = int(yg.size)
                    if (mad_g <= tol_g) or (2 * n_min_g >= n_fg) or (2 * n_max_g >= n_fg):
                        tie_floor[g_i] = True
    has_tie_floor = bool(np.any(tie_floor))

    if use_native:
        from ..native_backend import fit_tmt_cr2_native, has_core_symbol

        need_v3 = (
            (base_ve == "hc2" and plex_ids is None)
            or adaptive
            or eb_trend_b
            or eb_robust_b
            or (prec_counts_arr is not None)
            or (has_tie_floor and float(eb_small_n_threshold) > 0.0)
        )
        can_native = (
            has_core_symbol("quickmaffs_fit_tmt_cr2_f64_v3")
            if need_v3
            else has_core_symbol("quickmaffs_fit_tmt_cr2_f64")
        )
        if can_native:
            def _call_native_with_tie_guard(eb_thr: float, ve_arg: str, ret_ls2: bool) -> dict[str, Any]:
                res_nat = fit_tmt_cr2_native(
                    log2_abundance=Y_fit,
                    X=X,
                    contrast=contrast,
                    plex_ids=plex_ids,
                    c_huber=c_huber,
                    max_iter=max_iter,
                    tol=tol,
                    eb_small_n_threshold=eb_thr,
                    eb_mode=eb_mode,
                    n_threads=n_threads,
                    variance_estimator=ve_arg,
                    return_log_s2=ret_ls2,
                )
                if has_tie_floor:
                    t_idx = np.flatnonzero(tie_floor)
                    res_ols = fit_tmt_cr2_native(
                        log2_abundance=Y_fit[t_idx],
                        X=X,
                        contrast=contrast,
                        plex_ids=plex_ids,
                        c_huber=float("inf"),
                        max_iter=max_iter,
                        tol=tol,
                        eb_small_n_threshold=eb_thr,
                        eb_mode=eb_mode,
                        n_threads=n_threads,
                        variance_estimator=ve_arg,
                        return_log_s2=ret_ls2,
                    )
                    for k_r, v_r in res_ols.items():
                        if isinstance(v_r, np.ndarray) and v_r.ndim >= 1 and v_r.shape[0] == t_idx.size and k_r in res_nat:
                            res_nat[k_r][t_idx] = v_r
                return res_nat

            if is_mod_hc2:
                res = _call_native_with_tie_guard(0.0, "hc2", False)
                se_post, t_post, df_post, p_post = _apply_moderated_hc2_eb(
                    Y_fit,
                    X_chk,
                    c_chk,
                    res["beta"],
                    res["lfc_log2"],
                    res["se_log2"],
                    res["se_model_log2"],
                    res["t_stat"],
                    res["df_eff"],
                    res["p_raw"],
                    res["sigma_robust"],
                    res["valid_protein"],
                    res["converged"],
                    c_num=c_num,
                    adaptive=adaptive,
                    eb_small_n_threshold=eb_small_n_threshold,
                    eb_mode=eb_mode,
                    eb_trend=eb_trend_b,
                    max_iter=max_iter,
                    tol=tol,
                    precursor_counts=prec_counts_arr,
                    singleton_arm_backstop=sing_backstop_b,
                    tie_floor_mask=(tie_floor if has_tie_floor else None),
                )
                res["se_log2"] = se_post
                res["t_stat"] = t_post
                res["df_eff"] = df_post
                res["p_raw"] = p_post
            elif eb_trend_b or eb_robust_b or (prec_counts_arr is not None) or (has_tie_floor and float(eb_small_n_threshold) > 0.0):
                res = _call_native_with_tie_guard(0.0, base_ve, True)
                log_s2_nat = res.pop("log_s2")
                valid_m = np.isfinite(Y_fit)
                n_v = np.sum(valid_m, axis=1)
                mean_abund = np.divide(
                    np.sum(np.where(valid_m, Y_fit, 0.0), axis=1),
                    np.maximum(n_v, 1),
                    out=np.full(Y_fit.shape[0], np.nan, dtype=np.float64),
                    where=n_v > 0,
                )
                eb_ok = res["valid_protein"] & res["converged"] & np.isfinite(log_s2_nat)
                se_post, t_post, df_post, p_post = _apply_proteomics_eb(
                    res["lfc_log2"],
                    res["se_log2"],
                    res["t_stat"],
                    res["df_eff"],
                    res["p_raw"],
                    log_s2_nat,
                    mean_abund,
                    eb_ok,
                    eb_small_n_threshold=eb_small_n_threshold,
                    eb_mode=eb_mode,
                    eb_trend=eb_trend_b,
                    eb_robust=eb_robust_b,
                    precursor_counts=prec_counts_arr,
                )
                res["se_log2"] = se_post
                res["t_stat"] = t_post
                res["df_eff"] = df_post
                res["p_raw"] = p_post
            else:
                res = _call_native_with_tie_guard(eb_small_n_threshold, base_ve, False)
            res["q_fdr"] = bh_adjust(res["p_raw"])
            res["normalization"] = norm_l
            res["mode_shifts"] = mode_shifts
            res["delta_mode_log2"] = float(delta_mode_eff)
            res["delta_mode_raw_log2"] = float(delta_mode_raw)
            return res

    Y_raw = Y_fit
    X = X_chk
    contrast = c_chk
    G, N = Y_raw.shape
    F = X.shape[1]

    valid = np.isfinite(Y_raw)
    valid_f = valid.astype(np.float64)
    n_obs = np.sum(valid, axis=1).astype(np.int64)

    # Identify plex structure and per-protein observed plex count
    if plex_ids is not None:
        cl_uniq, cl_inv = factor_ids(plex_ids, "plex_ids")
        if len(cl_inv) != N:
            raise ValueError(f"plex_ids must have shape ({N},), got {cl_inv.shape}.")
        P = len(cl_uniq)
        if P < 2:
            raise ValueError("plex_ids must contain at least 2 unique TMT plexes.")
        plex_masks = [np.where(cl_inv == p)[0] for p in range(P)]
        n_plex_obs = np.zeros(G, dtype=np.int64)
        for cm in plex_masks:
            n_plex_obs += np.any(valid[:, cm], axis=1).astype(np.int64)
    else:
        P = N
        plex_masks = []
        n_plex_obs = n_obs.copy()

    # Check per-protein identifiability: enough observations, >= 2 plexes, non-singular Gram matrix
    observed = valid[:, :, None]
    low = np.min(np.where(observed, X, np.inf), axis=1)
    high = np.max(np.where(observed, X, -np.inf), axis=1)
    constant = (low == high) & (low != 0)
    # h represents the constant function on the observed rows (X @ h == 1).
    # Cell-means coding can express it as the sum of disjoint arm indicators.
    h = np.zeros_like(low)
    rows = np.flatnonzero(constant.any(axis=1))
    cols = np.argmax(constant[rows], axis=1)
    h[rows, cols] = 1 / low[rows, cols]
    for g in np.flatnonzero(~constant.any(axis=1) & (n_obs >= 4)):
        weights = intercept_weights(X[valid[g]])
        if weights is not None:
            h[g] = weights
    y_shift = np.zeros(G)
    for g in np.flatnonzero(h.any(axis=1)):
        y_shift[g] = np.median(Y_raw[g, valid[g]])
    Y_safe = np.where(valid, Y_raw - y_shift[:, None], 0.)
    y_scale = np.zeros(G)
    for g in np.flatnonzero(n_obs):
        y_scale[g] = np.median(abs(Y_safe[g, valid[g]]))
    y_scale = np.where(y_scale > 0, y_scale, np.max(abs(Y_safe), axis=1))
    y_scale = np.where(y_scale > 0, y_scale, np.where(y_shift != 0, abs(y_shift), 1.))
    Y_safe /= y_scale[:, None]
    varying = h.any(axis=1)[:, None] & (h == 0) & (low < high)
    shift = 0.5 * np.where(varying, low, 0) + 0.5 * np.where(varying, high, 0)
    design = np.where(observed, X - shift[:, None, :], 0.0)
    col_scale = np.max(np.abs(design), axis=1)
    col_scale[col_scale == 0] = 1.0
    design /= col_scale[:, None, :]
    H_obs = np.einsum("gni,gnj->gij", design, design)
    diag_idx = np.arange(F)

    # Minimum eigenvalue check on per-protein Gram matrix (fast for small F)
    eigvals = np.linalg.eigvalsh(H_obs)  # (G, F), ascending
    min_eig = eigvals[:, 0]
    max_eig = np.maximum(eigvals[:, -1], 1e-12)
    gram_ok = (min_eig > 1e-8 * max_eig) & (min_eig > 1e-10)
    ranks = np.full(G, F)
    nullspaces = {}
    for g in np.flatnonzero(~gram_ok & (n_obs >= 4)):
        c = (contrast - (h[g] @ contrast)*shift[g]) / col_scale[g]
        drop, ok, null = reduce_observed_design(design[g, valid[g]], c, col_scale[g], shift[g], h[g])
        if drop.size and ok:
            design[g, :, drop] = 0.
            H_obs[g] = design[g].T @ design[g]
            col_scale[g, drop] = np.inf
            ranks[g] -= len(drop)
            H_chk = H_obs[g].copy()
            H_chk[drop, drop] = float(n_obs[g])
            ev_chk = np.linalg.eigvalsh(H_chk)
            if ev_chk[0] > 1e-8 * max(float(ev_chk[-1]), 1e-12) and ev_chk[0] > 1e-10:
                gram_ok[g] = True
                max_eig[g] = max(float(ev_chk[-1]), 1e-12)
                nullspaces[g] = null
    valid_prot = (n_obs >= np.maximum(ranks + 2, 4)) & gram_ok & (n_plex_obs >= 2)

    # Step 1: Vectorized OLS initialization on valid proteins
    beta = np.zeros((G, F), dtype=np.float64)
    idx_v = np.where(valid_prot)[0]
    if len(idx_v) == 0:
        nan_g = np.full(G, np.nan, dtype=np.float64)
        return {
            "beta": np.full((G, F), np.nan, dtype=np.float64),
            "lfc_log2": nan_g.copy(),
            "se_log2": nan_g.copy(),
            "se_model_log2": nan_g.copy(),
            "t_stat": nan_g.copy(),
            "df_eff": nan_g.copy(),
            "p_raw": nan_g.copy(),
            "q_fdr": nan_g.copy(),
            "sigma_robust": nan_g.copy(),
            "n_obs": n_obs,
            "n_plex_obs": n_plex_obs,
            "valid_protein": valid_prot,
            "converged": np.zeros(G, dtype=bool),
            "n_iter": np.zeros(G, dtype=np.int64),
            "n_plexes": np.array([P], dtype=np.int64),
            "normalization": norm_l,
            "mode_shifts": mode_shifts,
            "delta_mode_log2": float(delta_mode_eff),
            "delta_mode_raw_log2": float(delta_mode_raw),
        }

    Hv0 = H_obs[idx_v].copy()
    Hv0[:, diag_idx, diag_idx] += np.where(np.isinf(col_scale[idx_v]), 1., np.finfo(float).eps)
    rhs0 = np.einsum("gn,gni->gi", Y_safe[idx_v], design[idx_v])
    beta[idx_v] = np.linalg.solve(Hv0, rhs0[:, :, None])[:, :, 0]

    def _robust_sigma(resid_mat: np.ndarray, v_mask: np.ndarray, n_v: np.ndarray, rank) -> np.ndarray:
        """DF-corrected MAD scale with OLS-SD floor for near-zero MAD rows."""
        abs_r = np.where(v_mask, np.abs(resid_mat), np.nan)
        mad = 1.4826 * np.nanmedian(abs_r, axis=1)
        df_fac = np.sqrt(n_v / np.maximum(n_v - rank, 1.0))
        sig_mad = mad * df_fac
        # Fallback if >50% residuals are identical/near-zero
        rss = np.sum(np.where(v_mask, resid_mat * resid_mat, 0.0), axis=1)
        sig_ols = np.sqrt(rss / np.maximum(n_v - rank, 1.0))
        return np.maximum(np.where(sig_mad > 1e-6 * np.maximum(sig_ols, 1.0), sig_mad, sig_ols), 1e-6)

    # Step 2: Vectorized Huber IRLS (adaptive mode uses OLS when df_resid <= 6)
    converged = np.zeros(G, dtype=bool)
    n_iter_arr = np.zeros(G, dtype=np.int64)
    sigma_arr = np.ones(G, dtype=np.float64)

    fin_c_full = np.isfinite(c_num) & (~tie_floor) & ((not adaptive) | ((n_obs - ranks) > 6))
    ols_only = valid_prot & (~fin_c_full)
    converged[ols_only] = True
    n_iter_arr[ols_only] = 1

    if np.any(valid_prot & fin_c_full):
        for it in range(1, max_iter + 1):
            active = (~converged) & valid_prot & fin_c_full
            if not np.any(active):
                break
            idx_a = np.where(active)[0]
            Ya = Y_safe[idx_a]
            Va = valid[idx_a]
            Vfa = valid_f[idx_a]
            ba = beta[idx_a]
            na = n_obs[idx_a].astype(np.float64)

            resid_a = Ya - np.einsum("gi,gni->gn", ba, design[idx_a])
            sig_a = _robust_sigma(resid_a, Va, na, ranks[idx_a])
            sigma_arr[idx_a] = sig_a

            u_a = resid_a / sig_a[:, None]
            abs_u = np.abs(u_a)
            w_a = Vfa * np.where(abs_u <= c_num, 1.0, c_num / np.maximum(abs_u, 1e-12))

            Ha = np.einsum("gn,gni,gnj->gij", w_a, design[idx_a], design[idx_a])
            Ha[:, diag_idx, diag_idx] += 1e-10
            rhsa = np.einsum("gn,gni->gi", w_a * Ya, design[idx_a])
            try:
                b_new = np.linalg.solve(Ha, rhsa[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                b_new = np.array([np.linalg.lstsq(Ha[k], rhsa[k], rcond=None)[0] for k in range(len(idx_a))])

            delta = b_new - ba
            beta[idx_a] = b_new
            n_iter_arr[idx_a] = it
            conv_now = np.max(np.abs(delta), axis=1) < tol * (1.0 + np.max(np.abs(ba), axis=1))
            converged[idx_a[conv_now]] = True

    # Step 3: Final evaluation of Huber score, exact M-estimator bread, and CR2/HC3/HC2 sandwich
    Xv = design[idx_v]
    cv = (contrast - (h[idx_v] @ contrast)[:, None] * shift[idx_v]) / col_scale[idx_v]
    units = np.max(np.abs(cv), axis=1)
    units[units == 0] = 1
    cv /= units[:, None]
    resid = Y_safe[idx_v] - np.einsum("gi,gni->gn", beta[idx_v], Xv)
    vv = valid[idx_v]
    vvf = valid_f[idx_v]
    nv = n_obs[idx_v].astype(np.float64)
    sig_v = _robust_sigma(resid, vv, nv, ranks[idx_v])
    sigma_arr[idx_v] = sig_v

    u_raw = resid / sig_v[:, None]
    fin_c_v = fin_c_full[idx_v]
    if np.any(fin_c_v):
        if c_num < 40.0:
            phi_c = math.exp(-0.5 * c_num * c_num) * _INV_SQRT_2PI
            Phi_c = 0.5 * math.erfc(-c_num * _INV_SQRT_2)
            q2_norm_c = max(2.0 * Phi_c - 1.0 - 2.0 * c_num * phi_c + 2.0 * (c_num ** 2) * (1.0 - Phi_c), 1e-12)
        else:
            q2_norm_c = 1.0
        psi_u = np.where(fin_c_v[:, None], np.clip(u_raw, -c_num, c_num), u_raw)
        # Observed Huber Jacobian: w_jac = 1_{|r/sig| <= c} (with safe 0.05 fallback if an arm is completely clipped)
        w_jac = np.where(fin_c_v[:, None], vvf * (np.abs(u_raw) <= c_num).astype(np.float64), vvf)
        H_jac = np.einsum("gn,gni,gnj->gij", w_jac[fin_c_v], Xv[fin_c_v], Xv[fin_c_v])
        H_jac[:, diag_idx, diag_idx] += np.isinf(col_scale[idx_v[fin_c_v]]) * nv[fin_c_v, None]
        eig_jac = np.linalg.eigvalsh(H_jac)
        bad_sub = (eig_jac[:, 0] <= 1e-6 * np.maximum(max_eig[idx_v[fin_c_v]], 1e-12)) | (eig_jac[:, 0] <= 1e-10)
        if np.any(bad_sub):
            bad_idx = np.flatnonzero(fin_c_v)[bad_sub]
            w_jac[bad_idx] = vvf[bad_idx] * np.maximum(w_jac[bad_idx], 0.05)
        q2_norm_v = np.where(fin_c_v, q2_norm_c, 1.0)
    else:
        psi_u = u_raw
        w_jac = vvf.copy()
        q2_norm_v = np.ones(len(idx_v), dtype=np.float64)

    u_scalar = vvf * psi_u
    bread_w = w_jac / sig_v[:, None]
    H_raw = np.einsum("gn,gni,gnj->gij", bread_w, Xv, Xv)
    H_all = H_raw.copy()
    H_all[:, diag_idx, diag_idx] += np.where(np.isinf(col_scale[idx_v]), 1., np.finfo(float).eps)
    try:
        B_all = np.linalg.inv(H_all)
    except np.linalg.LinAlgError:
        B_all = np.array([np.linalg.pinv(H_all[k]) for k in range(len(idx_v))])

    v_g = np.einsum("gij,gj->gi", B_all, cv)     # (Gv, F)
    xv = np.einsum("gnf,gf->gn", Xv, v_g)               # (Gv, N)
    u_joint = u_scalar * xv                           # (Gv, N)

    # Model-based variance under i.i.d. Gaussian errors (reference baseline for Smyth EB & zero-collapse floor)
    model_var_raw = np.maximum(q2_norm_v * np.sum(vvf * xv * xv, axis=1), 1e-18)

    Gv = len(idx_v)
    plex_replicated = np.ones(Gv, dtype=bool)
    H_obs_v = H_obs[idx_v]

    def _compute_tr_ju2(
        h_mat: np.ndarray, saa: np.ndarray, sac: np.ndarray, scc: np.ndarray
    ) -> np.ndarray:
        g_cnt, f_dim, _ = h_mat.shape
        f2 = 2 * f_dim
        j_mat = np.zeros((g_cnt, f2, f2), dtype=np.float64)
        idx_f = np.arange(f_dim)
        j_mat[:, idx_f, f_dim + idx_f] = -1.0
        j_mat[:, f_dim + idx_f, idx_f] = -1.0
        j_mat[:, f_dim:, f_dim:] = h_mat
        u_mat = np.zeros((g_cnt, f2, f2), dtype=np.float64)
        u_mat[:, :f_dim, :f_dim] = saa
        u_mat[:, :f_dim, f_dim:] = sac
        u_mat[:, f_dim:, :f_dim] = np.swapaxes(sac, 1, 2)
        u_mat[:, f_dim:, f_dim:] = scc
        ju = j_mat @ u_mat
        return np.einsum("gij,gji->g", ju, ju)

    if plex_ids is None:
        BX = np.einsum("gij,gnj->gni", B_all, Xv)
        xv_scale = np.max(np.where(vv, np.abs(xv), 0.0), axis=1)
        xv_n = np.divide(xv, xv_scale[:, None], out=np.zeros_like(xv), where=xv_scale[:, None] > 0.0)
        f_i = vvf[:, :, None] * xv_n[:, :, None] * Xv          # (Gv, N, F)
        bg_i = bread_w[:, :, None] * xv_n[:, :, None] * BX      # (Gv, N, F)
        sp_orig = vvf * xv * xv                                 # (Gv, N)
        sp_i = vvf * xv_n * xv_n                                # (Gv, N)
        f_bg = np.sum(f_i * bg_i, axis=2)
        H_bg = np.einsum("gij,gnj->gni", H_obs_v, bg_i)
        bg_H_bg = np.sum(bg_i * H_bg, axis=2)
        rpp_i = -2.0 * f_bg + bg_H_bg
        epep_i = np.maximum(sp_i + rpp_i, 0.0)
        hat = np.divide(f_bg, sp_i, out=np.zeros_like(f_bg), where=sp_i > 0.0)
        contrast_norm = np.sum(cv * v_g, axis=1, keepdims=True)
        plex_replicated &= ~np.any((sp_i > 0.0) & (hat >= 1 - 1e-10) &
                                   (bread_w * sp_orig > 1e-8 * hat * contrast_norm), axis=1)
        omh = np.maximum(1.0 - hat, 1e-12)
        denom = np.sqrt(omh) if base_ve == "hc2" else omh
        z_hc = u_joint / denom
        z2_hc = z_hc * z_hc
        var_sand = np.maximum(np.sum(z2_hc, axis=1), 1e-6 * model_var_raw)

        active_i = sp_i > 1e-24
        a_sq = np.where(active_i, 1.0 / (denom * denom), 0.0)
        # Compute high-leverage rows separately. Their large inverse-leverage
        # factors otherwise cause cancellation in the low-rank trace expansion.
        high = (omh < .01) & active_i
        a_sq[high] = 0.
        k_ii = a_sq * epep_i
        tr_k = np.sum(k_ii, axis=1)
        rpp_s = a_sq * rpp_i
        diag_corr = np.sum(k_ii * k_ii - rpp_s * rpp_s, axis=1)
        s_aa = np.einsum("gn,gni,gnj->gij", a_sq, f_i, f_i)
        s_ac = np.einsum("gn,gni,gnj->gij", a_sq, f_i, bg_i)
        s_cc = np.einsum("gn,gni,gnj->gij", a_sq, bg_i, bg_i)
        tr_ju2 = _compute_tr_ju2(H_obs_v, s_aa, s_ac, s_cc)
        tr_k2 = np.maximum(diag_corr + tr_ju2, 0.0)
        for g in np.flatnonzero(high.any(axis=1)):
            loading = np.where(vv[g], xv_n[g] / denom[g], 0.)
            for i in np.flatnonzero(high[g]):
                row = -bread_w[g, i] * (Xv[g] @ BX[g, i])
                row[i] += 1.
                row *= loading[i]
                tr_k[g] += row @ row
                cross = loading * (row - bread_w[g] * (BX[g] @ (Xv[g].T @ row)))
                tr_k2[g] += np.sum(cross**2 * np.where(high[g], 1., 2.))
        max_df = np.maximum(1.0, nv - ranks[idx_v])
        df_raw = np.where(
            (tr_k > 1e-24) & (tr_k2 > 1e-30 * tr_k * tr_k),
            (tr_k * tr_k) / np.maximum(tr_k2, 1e-300),
            1.0,
        )
        # Exact Welch-Satterthwaite df for unclustered two-arm OLS HC2 (skipped for moderated_hc2)
        if variance_estimator == "hc2":
            cand_w = (~fin_c_v) & (ranks[idx_v] == 2) & plex_replicated & (xv_scale > 0.0)
            for g in np.flatnonzero(cand_w):
                obs_idx = np.flatnonzero(vv[g])
                xv_o = xv[g, obs_idx]
                arm_tol = 1e-10 * float(xv_scale[g])
                pos_m = xv_o > arm_tol
                neg_m = xv_o < -arm_tol
                n_p = int(np.sum(pos_m))
                n_n = int(np.sum(neg_m))
                if n_p < 2 or n_n < 2 or (n_p + n_n) != obs_idx.size:
                    continue
                if (
                    np.max(np.abs(xv_o[pos_m] - xv_o[pos_m][0])) > arm_tol
                    or np.max(np.abs(xv_o[neg_m] - xv_o[neg_m][0])) > arm_tol
                ):
                    continue
                z2_o = z2_hc[g, obs_idx]
                v_p = float(np.sum(z2_o[pos_m]))
                v_n = float(np.sum(z2_o[neg_m]))
                v_max = max(v_p, v_n)
                if v_max > 0.0:
                    vp = v_p / v_max
                    vn = v_n / v_max
                    den_w = (vp * vp) / float(n_p - 1) + (vn * vn) / float(n_n - 1)
                    if den_w > 0.0:
                        df_raw[g] = ((vp + vn) * (vp + vn)) / den_w
        df_eff = np.clip(df_raw, 1.0, max_df)
    else:
        # Exact O(P F^2 + F^3) Full-Matrix Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
        # + Exact Contrast-Specific Independent-Plex Replication Guard!
        H_sym = 0.5 * (H_raw + np.swapaxes(H_raw, 1, 2))
        eig_h, U_h = np.linalg.eigh(H_sym)
        d_max = np.max(eig_h, axis=1)
        tol_rank = 1e-12 * np.maximum(d_max, 0.0)
        pos_h = eig_h > tol_rank[:, None]
        c_proj = np.einsum("gfi,gf->gi", U_h, cv)
        c_null2 = np.sum(np.where(~pos_h, c_proj * c_proj, 0.0), axis=1)
        c_norm2 = np.maximum(np.sum(cv**2, axis=1), 1e-30)
        replicated = (d_max > 1e-30) & np.isfinite(d_max) & (c_null2 <= 1e-8 * c_norm2)

        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
        B_half = np.einsum("gfi,gi,gji->gfj", U_h, inv_sq, U_h)
        v_w = np.einsum("gij,gj->gi", B_half, cv)
        v_norm2 = np.sum(v_w * v_w, axis=1)
        replicated &= v_norm2 > 1e-30

        sum_z2 = np.zeros(Gv, dtype=np.float64)
        tr_k = np.zeros(Gv, dtype=np.float64)
        sum_ab2 = np.zeros(Gv, dtype=np.float64)
        sum_ab_b2 = np.zeros(Gv, dtype=np.float64)
        n_active_px = np.zeros(Gv, dtype=np.int64)
        g_sum = np.zeros((Gv, F, F), dtype=np.float64)

        for c_mask in plex_masks:
            vv_p = vvf[:, c_mask]
            w_p = bread_w[:, c_mask]
            X_p = Xv[:, c_mask]
            has_obs = np.any(vv_p > 0.0, axis=1)
            has_w = np.any(w_p > 0.0, axis=1)
            M_p = np.einsum("gm,gmi,gmj->gij", w_p, X_p, X_p)
            g_p = np.einsum("gm,gmi->gi", u_scalar[:, c_mask], X_p)
            bg_p = np.einsum("gij,gj->gi", B_half, g_p)

            S_p = np.matmul(np.matmul(B_half, M_p), B_half)
            S_p = 0.5 * (S_p + np.swapaxes(S_p, 1, 2))
            lam_p, Q_p = np.linalg.eigh(S_p)

            vt = np.einsum("gfi,gf->gi", Q_p, v_w)
            bg_t = np.einsum("gfi,gf->gi", Q_p, bg_p)

            is_unit = lam_p >= 1.0 - 1e-6
            proj_unit_sq = np.sum(np.where(is_unit, vt * vt, 0.0), axis=1)
            replicated &= (~has_w) | (proj_unit_sq <= 1e-8 * v_norm2)
            cl_info = np.sum(np.maximum(lam_p, 0.0) * (vt * vt), axis=1)
            n_active_px += (has_w & (cl_info > 1e-30 * v_norm2)).astype(np.int64)

            lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            a_t = np.where(has_w[:, None], inv_s * vt, 0.0)
            b_t = lj * a_t
            s_p_w = np.sum(a_t * bg_t, axis=1)
            s_p_now = np.where(has_obs, np.sum(v_w * bg_p, axis=1), 0.0)
            s_p = np.where(has_w, s_p_w, s_p_now)
            sum_z2 += s_p * s_p

            ab = np.sum(a_t * b_t, axis=1)
            b2 = np.sum(b_t * b_t, axis=1)
            tr_k += ab - b2
            sum_ab2 += ab * ab
            sum_ab_b2 += ab * b2
            b_p = np.einsum("gfi,gi->gf", Q_p, b_t)
            g_sum += np.einsum("gi,gj->gij", b_p, b_p)

        g_frob2 = np.sum(g_sum * g_sum, axis=(1, 2))
        tr_k2 = np.maximum(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
        df_raw = np.where((tr_k > 1e-30) & (tr_k2 > 1e-30), (tr_k * tr_k) / np.maximum(tr_k2, 1e-30), 0.0)

        plex_replicated = replicated & (n_active_px >= 2) & (df_raw >= 1.0 - 1e-5)
        max_df = np.maximum(1.0, n_plex_obs[idx_v].astype(np.float64) - 1.0)
        var_sand = np.where(
            plex_replicated,
            np.maximum(sum_z2, 1e-6 * model_var_raw),
            1e12,
        )
        df_eff = np.where(plex_replicated, np.clip(df_raw, 1.0, max_df), 1.0)

    df_eff[~plex_replicated] = 1.0

    # Step 4: Vanishing small-plex exact Smyth (2004) digamma/trigamma EB variance moderation
    conv_v = converged[idx_v]
    eb_ok = plex_replicated & conv_v
    n_eb = int(np.sum(eb_ok))
    med_df = float(np.median(df_eff[eb_ok])) if n_eb > 0 else 1.0
    log_var = np.log(var_sand)
    df_post = df_eff.copy()
    design_var = np.maximum(np.sum(cv * v_g, axis=1) / sig_v, 1e-18)
    log_s2_v = np.log(var_sand / design_var) + 2.0 * np.log(y_scale[idx_v])

    if (not is_mod_hc2) and (not eb_trend_b) and (not eb_robust_b) and (prec_counts_arr is None):
        if eb_small_n_threshold > 0.0 and med_df < eb_small_n_threshold and n_eb >= 10:
            # The working response has a different scale for every protein.
            # Restore common response units before fitting the variance prior.
            d = df_eff[eb_ok]
            log_s2 = log_s2_v[eb_ok]
            center = np.median(log_s2)
            relative = np.exp(np.clip(log_s2 - center, -700., 700.))
            d0, s0, _ = _smyth_eb_parameters_pure(relative, d)
            prior_df = min(d0, 50.)
            log_prior_ratio = np.log(s0) + center - log_s2
            log_ratio = np.logaddexp(np.log(d), np.log(prior_df) + log_prior_ratio) - np.log(d + prior_df)
            if eb_mode == "two_sided":
                log_var[eb_ok] += log_ratio
                df_post[eb_ok] += prior_df
            else:
                log_var[eb_ok] += np.maximum(0., log_ratio)
                df_post[eb_ok] += np.where(log_prior_ratio >= 0., prior_df,
                                            np.minimum(prior_df, d * np.exp(np.minimum(0., log_ratio))))

    # Assemble full-length outputs with NaN for untestable or nonconverged proteins
    # (and p=1.0, se=1e6 for converged unreplicated plex contrasts)
    lfc_out = np.full(G, np.nan, dtype=np.float64)
    se_out = np.full(G, np.nan, dtype=np.float64)
    se_mod_out = np.full(G, np.nan, dtype=np.float64)
    t_out = np.full(G, np.nan, dtype=np.float64)
    df_out = np.full(G, np.nan, dtype=np.float64)
    p_out = np.full(G, np.nan, dtype=np.float64)
    beta_out = np.full((G, F), np.nan, dtype=np.float64)
    sig_out = np.full(G, np.nan, dtype=np.float64)

    lfc_v = np.sum(beta[idx_v] * cv, axis=1) + (y_shift[idx_v] * (h[idx_v] @ contrast) / units) / y_scale[idx_v]
    se_mv = np.sqrt(np.maximum(model_var_raw, 1e-18))
    log_se = .5 * np.maximum(log_var, np.log(1e-18))
    uniterated_v = (~conv_v) & (n_iter_arr[idx_v] == 0)
    t_v = np.where(uniterated_v, np.nan, np.where(plex_replicated, lfc_v * np.exp(-log_se), 0.0))
    p_v = np.where(uniterated_v, np.nan, np.where(plex_replicated, _two_sided_student_p(t_v, df_post), 1.0))

    beta_out[idx_v] = beta[idx_v] * y_scale[idx_v, None] / col_scale[idx_v]
    beta_out[idx_v] -= h[idx_v] * np.sum(beta_out[idx_v] * shift[idx_v], axis=1, keepdims=True)
    beta_out[idx_v] += y_shift[idx_v, None] * h[idx_v]
    for g, null in nullspaces.items():
        beta_out[g] -= null @ (null.T @ beta_out[g])
    lfc_out[idx_v] = lfc_v * units * y_scale[idx_v]
    se_out[idx_v] = np.where(
        uniterated_v,
        np.nan,
        np.where(plex_replicated, np.exp(log_se + np.log(units) + np.log(y_scale[idx_v])), 1e6),
    )
    se_mod_out[idx_v] = se_mv * units * y_scale[idx_v]
    t_out[idx_v] = t_v
    df_out[idx_v] = np.where(uniterated_v, np.nan, df_post)
    p_out[idx_v] = p_v
    sig_out[idx_v] = sig_v * y_scale[idx_v]

    if is_mod_hc2:
        se_out, t_out, df_out, p_out = _apply_moderated_hc2_eb(
            Y_raw,
            X,
            contrast,
            beta_out,
            lfc_out,
            se_out,
            se_mod_out,
            t_out,
            df_out,
            p_out,
            sig_out,
            valid_prot,
            converged,
            c_num=c_num,
            adaptive=adaptive,
            eb_small_n_threshold=eb_small_n_threshold,
            eb_mode=eb_mode,
            eb_trend=eb_trend_b,
            max_iter=max_iter,
            tol=tol,
            precursor_counts=prec_counts_arr,
            singleton_arm_backstop=sing_backstop_b,
            tie_floor_mask=(tie_floor if has_tie_floor else None),
        )
    elif eb_trend_b or eb_robust_b or (prec_counts_arr is not None):
        log_s2_full = np.full(G, np.nan, dtype=np.float64)
        log_s2_full[idx_v] = np.where(eb_ok, log_s2_v, np.nan)
        mean_abund = np.divide(
            np.sum(np.where(valid, Y_raw, 0.0), axis=1),
            np.maximum(n_obs, 1),
            out=np.full(G, np.nan, dtype=np.float64),
            where=n_obs > 0,
        )
        eb_ok_full = valid_prot & converged & np.isfinite(log_s2_full)
        se_out, t_out, df_out, p_out = _apply_proteomics_eb(
            lfc_out,
            se_out,
            t_out,
            df_out,
            p_out,
            log_s2_full,
            mean_abund,
            eb_ok_full,
            eb_small_n_threshold=eb_small_n_threshold,
            eb_mode=eb_mode,
            eb_trend=eb_trend_b,
            eb_robust=eb_robust_b,
            precursor_counts=prec_counts_arr,
        )

    q_out = bh_adjust(p_out)

    return {
        "beta": beta_out,
        "lfc_log2": lfc_out,
        "se_log2": se_out,
        "se_model_log2": se_mod_out,
        "t_stat": t_out,
        "df_eff": df_out,
        "p_raw": p_out,
        "q_fdr": q_out,
        "sigma_robust": sig_out,
        "n_obs": n_obs,
        "n_plex_obs": n_plex_obs,
        "valid_protein": valid_prot,
        "converged": converged,
        "n_iter": n_iter_arr,
        "n_plexes": np.array([P], dtype=np.int64),
        "normalization": norm_l,
        "mode_shifts": mode_shifts,
        "delta_mode_log2": float(delta_mode_eff),
        "delta_mode_raw_log2": float(delta_mode_raw),
    }
