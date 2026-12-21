"""CRISPR / Perturb-seq Guide-Clustered CR2 Plugin (`run_perturb_cr2`) for quickmaffs.

Pure NumPy + stdlib math + existing `quickmaffs` helpers (ZERO top-level SciPy dependency;
lazy sparse CSR dispatch to `fit_singlecell_cr2` only when a sparse/AnnData object is passed).

Solves the two core failure modes of single-cell CRISPR / Perturb-seq screens:
  1. Guide-level pseudoreplication: clusters cells strictly by independent `guide_ids`
     (retaining guide-level replication with donor fixed-effect blocking when guides are
     shared across donors, or clustering by `donor_ids` when guides are nested inside donors)
     before Bell-McCaffrey CR2 inference, and warns & neutralizes unreplicated perturbations.
  2. Off-target sgRNA outliers: computes vectorized leave-one-guide-out (LOGO) consistency
     (`guide_concordance`, `logo_min_lfc_log2`, `off_target_outlier_flag`) across target sgRNAs
     so a single aberrant off-target guide out of 3-4 guides is flagged and cannot forge a hit.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import warnings
from typing import Any

import numpy as np

from .._identifiers import _validate_bool_mask, _validate_fit_params, factor_ids, identifier_values
from .._special import t_sf_two_sided
from ..exact_inference import (
    DonorEvidence,
    exact_perm_2arm_cr2,
    spa_signflip_cr2,
)
from ..inference import bh_adjust, efron_empirical_null
from ..multicontrast import _smyth_eb_parameters_pure
from ..pipeline import run_de
from ..receipts import FeatureMathReceipt, generate_feature_receipt
from ..scale import dispersion_unbiased_size_factors, library_size_factors


def _is_anndata_like(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var")


def _is_sparse_like(obj: Any) -> bool:
    return (
        hasattr(obj, "tocsr")
        and hasattr(obj, "toarray")
        and hasattr(obj, "shape")
        and not isinstance(obj, np.ndarray)
    )


def _extract_shape(counts: Any) -> tuple[int, int, bool]:
    if _is_anndata_like(counts):
        n_obs, n_var = counts.X.shape
        return int(n_var), int(n_obs), True
    if _is_sparse_like(counts):
        g_cnt, n_cnt = counts.shape
        return int(g_cnt), int(n_cnt), True
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"counts must be a 2-D (G, N) matrix, got shape {arr.shape}.")
    return int(arr.shape[0]), int(arr.shape[1]), False


def _subset_counts(counts: Any, col_idx: np.ndarray, is_sparse_or_ad: bool) -> Any:
    if _is_anndata_like(counts):
        mat = counts.X[col_idx, :]
        if _is_sparse_like(mat):
            return mat.T.tocsr()
        return np.asarray(mat, dtype=np.float64).T
    if is_sparse_or_ad:
        return counts[:, col_idx].tocsr()
    return np.ascontiguousarray(np.asarray(counts, dtype=np.float64)[:, col_idx], dtype=np.float64)


def _aggregate_by_group(
    counts_sub: Any, group_codes: np.ndarray, n_groups: int, is_sparse_or_ad: bool
) -> np.ndarray:
    """Aggregate `(G, N_sub)` counts into `(G, n_groups)` pseudobulk without densifying sparse inputs."""
    if is_sparse_or_ad and _is_sparse_like(counts_sub):
        from .singlecell import aggregate_pseudobulk

        pb = aggregate_pseudobulk(counts_sub, donor_ids=group_codes, cell_types=None, min_cells=1)
        out = np.zeros((counts_sub.shape[0], n_groups), dtype=np.float64)
        for idx, gid in enumerate(pb["donor_ids"]):
            out[:, int(gid)] = pb["counts"][:, idx]
        return out

    Y = np.asarray(counts_sub, dtype=np.float64)
    G, _ = Y.shape
    out = np.zeros((G, n_groups), dtype=np.float64)
    invalid_row = ~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    Y_clean = np.where(invalid_row[:, None], 0.0, Y)
    for g_id in range(n_groups):
        m = group_codes == g_id
        if np.any(m):
            out[:, g_id] = np.sum(Y_clean[:, m], axis=1)
    if np.any(invalid_row):
        out[invalid_row, :] = np.nan
    return out


def _aggregate_sum_and_ss_by_group(
    counts_sub: Any, group_codes: np.ndarray, n_groups: int, is_sparse_or_ad: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate `(G, N_sub)` counts into `(Y_sum, S2_sum)` `(G, n_groups)` without densifying CSR."""
    if is_sparse_or_ad and _is_sparse_like(counts_sub):
        from .singlecell import _SimpleCSR

        c_csr = counts_sub.tocsr()
        if hasattr(c_csr, "sum_duplicates"):
            c_csr = c_csr.copy()
            c_csr.sum_duplicates()
        Y_sum = _aggregate_by_group(c_csr, group_codes, n_groups, True)
        d_arr = np.asarray(c_csr.data, dtype=np.float64)
        c_sq = _SimpleCSR(
            d_arr * d_arr,
            np.asarray(c_csr.indices, dtype=np.int32),
            np.asarray(c_csr.indptr, dtype=np.int64),
            tuple(c_csr.shape),
        )
        S2_sum = _aggregate_by_group(c_sq, group_codes, n_groups, True)
        return Y_sum, S2_sum

    Y = np.asarray(counts_sub, dtype=np.float64)
    G, _ = Y.shape
    out = np.zeros((G, n_groups), dtype=np.float64)
    out_s2 = np.zeros((G, n_groups), dtype=np.float64)
    invalid_row = ~np.all(np.isfinite(Y) & (Y >= 0.0), axis=1)
    Y_clean = np.where(invalid_row[:, None], 0.0, Y)
    Y_sq = Y_clean * Y_clean
    for g_id in range(n_groups):
        m = group_codes == g_id
        if np.any(m):
            out[:, g_id] = np.sum(Y_clean[:, m], axis=1)
            out_s2[:, g_id] = np.sum(Y_sq[:, m], axis=1)
    if np.any(invalid_row):
        out[invalid_row, :] = np.nan
        out_s2[invalid_row, :] = np.nan
    return out, out_s2


def _coerce_covariates(covariates: Any | None, n: int, col_idx: np.ndarray) -> np.ndarray | None:
    if covariates is None:
        return None
    Z = np.asarray(covariates, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    elif Z.ndim != 2:
        raise ValueError(f"covariates must be 1-D or 2-D, got shape {Z.shape}.")
    if Z.shape[0] != n:
        raise ValueError(f"covariates row count ({Z.shape[0]}) must match N={n} cells.")
    Z_sub = Z[col_idx]
    if not np.all(np.isfinite(Z_sub)):
        raise ValueError("covariates must contain only finite numeric values.")
    return Z_sub


def _orthonormal_basis_cols(M: np.ndarray) -> np.ndarray:
    N = M.shape[0]
    if M.size == 0 or M.shape[1] == 0:
        return np.zeros((N, 0), dtype=np.float64)
    scales = np.max(np.abs(M), axis=0)
    nz = scales > 0.0
    if not np.any(nz):
        return np.zeros((N, 0), dtype=np.float64)
    M_s = M[:, nz] / scales[nz]
    U, s, _ = np.linalg.svd(M_s, full_matrices=False)
    tol = max(M_s.shape) * np.finfo(np.float64).eps * float(s[0])
    r = int(np.sum(s > max(tol, 1e-12)))
    return np.ascontiguousarray(U[:, :r], dtype=np.float64)


def _neutralize_result(
    G: int, valid_rows: np.ndarray, lfc_est: np.ndarray | None = None
) -> dict[str, Any]:
    lfc = np.zeros(G, dtype=np.float64) if lfc_est is None else np.where(valid_rows, lfc_est, np.nan)
    se = np.full(G, np.nan, dtype=np.float64)
    df = np.where(valid_rows, 1.0, np.nan)
    p = np.where(valid_rows, 1.0, np.nan)
    gs = np.where(valid_rows, 0.0, np.nan)
    lfc_sh = np.where(valid_rows, 0.0, np.nan)
    s_val = np.where(valid_rows, 0.5, np.nan)
    testable = np.zeros(G, dtype=bool)
    return {
        "lfc_log2": lfc,
        "lfc_shrunk_log2": lfc_sh,
        "se_comp_log2": se.copy(),
        "se_total_log2": se.copy(),
        "df_eff": df,
        "p_comp": p.copy(),
        "q_comp": p.copy(),
        "p_scale": p.copy(),
        "q_scale": p.copy(),
        "s_value": s_val,
        "gamma_star": gs,
        "testable": testable,
        "empirical_null": efron_empirical_null(p, lfc, testable=testable),
    }


def _compute_guide_logo_diagnostics(
    Y_guide: np.ndarray,
    n_target_guides: int,
    lfc_log2: np.ndarray,
    p_comp: np.ndarray,
    effect_threshold: float = 0.25,
    logo_collapse_frac: float = 0.25,
) -> dict[str, Any]:
    """Vectorized guide-level leave-one-guide-out (LOGO) concordance and off-target outlier audit.

    Evaluates full and leave-one-guide-out effects on the same guide-level scale and requires
    an actual deletion-induced collapse so identical concordant guides are never false-flagged.
    """
    G, K_tot = Y_guide.shape
    K_t = int(n_target_guides)
    K_c = K_tot - K_t

    valid_row = np.all(np.isfinite(Y_guide) & (Y_guide >= 0.0), axis=1)
    Y_safe = np.where(valid_row[:, None], Y_guide, 0.0)

    if K_tot >= 4 and int(np.sum(valid_row)) >= 30:
        sf_g = dispersion_unbiased_size_factors(Y_safe[valid_row])
    else:
        sf_g = library_size_factors(Y_safe[valid_row]) if np.any(valid_row) else np.ones(K_tot, dtype=np.float64)

    guide_libs = np.sum(Y_safe, axis=0)
    med_lib = float(np.median(guide_libs[guide_libs > 0.0])) if np.any(guide_libs > 0.0) else 1e4
    scale_to_cp10k = 1e4 / max(med_lib, 1.0)
    R_guide = (Y_safe / np.maximum(sf_g[None, :], 1e-12)) * scale_to_cp10k
    L_guide = np.log2(R_guide + 1.0)

    L_t = L_guide[:, :K_t]
    L_c = L_guide[:, K_t:]
    mu_c = np.median(L_c, axis=1) if K_c > 0 else np.zeros(G, dtype=np.float64)
    delta_t = L_t - mu_c[:, None]  # (G, K_t)
    mean_t = np.mean(delta_t, axis=1) if K_t > 0 else np.zeros(G, dtype=np.float64)

    lfc_safe = np.where(np.isfinite(lfc_log2), lfc_log2, 0.0)
    p_safe = np.where(np.isfinite(p_comp), p_comp, 1.0)
    # Compare per-guide effects consistently in the guide-mean direction for LOGO deletion stability
    guide_sign = np.sign(mean_t)
    lfc_sign = np.where(np.abs(lfc_safe) > 1e-12, np.sign(lfc_safe), guide_sign)

    if K_t >= 1:
        aligned = (delta_t * lfc_sign[:, None]) > 0.0
        guide_concordance = np.where(
            valid_row,
            np.where(lfc_sign != 0.0, np.mean(aligned, axis=1), 0.0),
            np.nan,
        )
    else:
        guide_concordance = np.where(valid_row, 0.0, np.nan)

    if K_t >= 2:
        sum_t = np.sum(delta_t, axis=1, keepdims=True)
        logo_lfc = (sum_t - delta_t) / float(K_t - 1)  # (G, K_t)
        logo_in_dir = logo_lfc * guide_sign[:, None]
        logo_min_dir = np.min(logo_in_dir, axis=1)
        logo_min_lfc = np.where(valid_row, logo_min_dir * guide_sign, np.nan)

        ref_mag = np.maximum(np.abs(mean_t), 1e-6)
        max_deletion_shift = np.max(np.abs(logo_lfc - mean_t[:, None]), axis=1)
        guide_spread = np.ptp(delta_t, axis=1)

        has_apparent_effect = (
            valid_row
            & (guide_sign != 0.0)
            & (
                (np.abs(mean_t) > effect_threshold)
                | ((np.abs(lfc_safe) > effect_threshold) & (p_safe < 0.05))
            )
        )
        # Require BOTH an actual deletion-induced drop AND collapse <= 25% of full guide-mean effect
        deletion_changed = (max_deletion_shift > 0.15 * ref_mag) & (guide_spread > effect_threshold)
        off_target_flag = (
            has_apparent_effect
            & deletion_changed
            & (logo_min_dir <= logo_collapse_frac * ref_mag)
        )
    else:
        logo_min_lfc = np.where(valid_row, 0.0, np.nan)
        off_target_flag = np.zeros(G, dtype=bool)

    per_guide_out = np.where(valid_row[:, None], delta_t, np.nan)
    return {
        "guide_concordance": guide_concordance,
        "logo_min_lfc_log2": logo_min_lfc,
        "per_guide_lfc_log2": per_guide_out,
        "off_target_outlier_flag": off_target_flag,
    }


def run_perturb_cr2(
    counts: Any,
    guide_ids: Any,
    target_mask: Any,
    control_mask: Any,
    *,
    donor_ids: Any | None = None,
    covariates: np.ndarray | None = None,
    gamma_scale: float = 0.25,
    c_huber: float = 1.8,
    eb_mode: str = "upward_safe",
    mode: str = "auto",
    n_threads: int = 0,
    allow_underdispersion: bool = False,
    norm_method: str = "unbiased",
    eb_small_n_threshold: float = 30.0,
) -> dict[str, object]:
    """Run guide-clustered CR2 differential expression for CRISPR / Perturb-seq screens.

    Clusters cells strictly by independent ``guide_ids`` (with donor fixed-effect blocking when
    the same guides are assayed across multiple donors, or by ``donor_ids`` when guides are
    nested inside donors), verifies ``>= 2`` independent clusters/guides in both target and
    control arms (warning and neutralizing inference when unreplicated), and computes
    leave-one-guide-out (LOGO) concordance and off-target sgRNA outlier flags.
    """
    if mode not in ("auto", "cell_csr", "pseudobulk"):
        raise ValueError(f"mode must be 'auto', 'cell_csr', or 'pseudobulk', got {mode!r}.")
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(
            f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}."
        )
    allow_underdispersion = bool(allow_underdispersion)
    _validate_fit_params(c_huber=c_huber, max_iter=25, n_threads=n_threads)

    if isinstance(gamma_scale, (bool, np.bool_)) or not np.isfinite(float(gamma_scale)) or float(gamma_scale) < 0.0:
        raise ValueError(f"gamma_scale must be a finite float >= 0, got {gamma_scale!r}.")
    gamma_scale_f = float(gamma_scale)

    G, N, is_sparse_or_ad = _extract_shape(counts)
    if N < 2:
        raise ValueError(f"run_perturb_cr2 requires at least 2 cells, got N={N}.")

    if _is_anndata_like(counts):
        if isinstance(guide_ids, str):
            guide_ids = counts.obs[guide_ids]
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]

    t_mask = _validate_bool_mask(target_mask, "target_mask", N)
    c_mask = _validate_bool_mask(control_mask, "control_mask", N)
    if np.any(t_mask & c_mask):
        raise ValueError("target_mask and control_mask must be disjoint.")
    if not np.any(t_mask) or not np.any(c_mask):
        raise ValueError("Both target_mask and control_mask must contain at least 1 cell.")

    guide_levels, guide_codes_all = factor_ids(guide_ids, "guide_ids")
    if len(guide_codes_all) != N:
        raise ValueError(f"guide_ids length ({len(guide_codes_all)}) must match N={N} cells.")

    donor_codes_all: np.ndarray | None = None
    if donor_ids is not None:
        _, donor_codes_all = factor_ids(donor_ids, "donor_ids")
        if len(donor_codes_all) != N:
            raise ValueError(f"donor_ids length ({len(donor_codes_all)}) must match N={N} cells.")

    keep_mask = t_mask | c_mask
    col_idx = np.flatnonzero(keep_mask)
    n_sub = int(col_idx.size)
    is_target = t_mask[col_idx]
    g_sub = guide_codes_all[col_idx]

    target_guide_codes = np.unique(g_sub[is_target])
    control_guide_codes = np.unique(g_sub[~is_target])
    overlap = np.intersect1d(target_guide_codes, control_guide_codes)
    if overlap.size > 0:
        overlap_names = [guide_levels[int(k)] for k in overlap[:5]]
        raise ValueError(
            f"Guide(s) appear in both target_mask and control_mask: {overlap_names}. "
            "Target and control guides must be disjoint."
        )

    n_target_guides = int(target_guide_codes.size)
    n_control_guides = int(control_guide_codes.size)
    target_guides = [guide_levels[int(k)] for k in target_guide_codes]
    control_guides = [guide_levels[int(k)] for k in control_guide_codes]

    # Ordered guide index 0..K_t-1 (target), K_t..K_t+K_c-1 (control) for LOGO aggregation
    guide_order = np.concatenate([target_guide_codes, control_guide_codes])
    remap = np.full(len(guide_levels), -1, dtype=np.int64)
    remap[guide_order] = np.arange(guide_order.size, dtype=np.int64)
    g_ordered = remap[g_sub]

    # Determine biologically valid clustering unit & donor blocking covariates:
    # - Crossed design (guides shared across donors): cluster strictly by `guide_ids` (so repeating
    #   the same guide across donors NEVER manufactures fake independent guide df!) and adjust donor
    #   fixed-effect covariates in `X`.
    # - Nested design (each guide appears in only 1 donor): cluster by `donor_ids` (the coarser unit!).
    donor_dummies: np.ndarray | None = None
    if donor_codes_all is not None:
        _, d_sub = np.unique(donor_codes_all[col_idx], return_inverse=True)
        n_donors_sub = int(np.max(d_sub)) + 1
        guides_nested_in_donors = all(
            np.unique(d_sub[g_ordered == g_i]).size <= 1 for g_i in range(guide_order.size)
        )
        if guides_nested_in_donors and n_donors_sub < guide_order.size:
            cl_ids = d_sub.astype(np.int64)
            cluster_unit = "donor"
        else:
            cl_ids = g_ordered.copy()
            cluster_unit = "guide_with_donor_block" if n_donors_sub >= 2 else "guide"
            if n_donors_sub >= 2:
                donor_dummies = np.zeros((n_sub, n_donors_sub - 1), dtype=np.float64)
                for d_i in range(1, n_donors_sub):
                    donor_dummies[:, d_i - 1] = (d_sub == d_i).astype(np.float64)
    else:
        cl_ids = g_ordered.copy()
        cluster_unit = "guide"

    n_clusters = int(np.max(cl_ids)) + 1
    n_target_clusters = int(np.unique(cl_ids[is_target]).size)
    n_control_clusters = int(np.unique(cl_ids[~is_target]).size)

    # Check nuisance covariate aliasing BEFORE fitting (never silently drop a covariate aliased with target!)
    Z_cov = _coerce_covariates(covariates, N, col_idx=col_idx)
    nuis_blocks: list[np.ndarray] = []
    if donor_dummies is not None:
        nuis_blocks.append(donor_dummies)
    if Z_cov is not None:
        nuis_blocks.append(Z_cov)

    ones_sub = np.ones((n_sub, 1), dtype=np.float64)
    N_full = np.hstack([ones_sub] + nuis_blocks) if nuis_blocks else ones_sub
    Q_nuis = _orthonormal_basis_cols(N_full)
    t_vec = is_target.astype(np.float64)
    t_res = t_vec - Q_nuis @ (Q_nuis.T @ t_vec)
    if float(np.linalg.norm(t_res)) <= 1e-8 * float(np.linalg.norm(t_vec - float(np.mean(t_vec)))):
        raise ValueError(
            "Target perturbation contrast is collinear with supplied covariates/donor design (not estimable)."
        )

    if nuis_blocks:
        N_ex = np.hstack(nuis_blocks)
        N_ex_c = N_ex - np.mean(N_ex, axis=0, keepdims=True)
        Q_ex = _orthonormal_basis_cols(N_ex_c)
        X = (
            np.column_stack([ones_sub, t_vec, Q_ex * math.sqrt(float(n_sub))])
            if Q_ex.shape[1] > 0
            else np.column_stack([ones_sub, t_vec])
        )
    else:
        X = np.column_stack([ones_sub, t_vec])

    contrast = np.zeros(X.shape[1], dtype=np.float64)
    contrast[1] = 1.0
    groups_arm = is_target.astype(np.int32)

    counts_sub = _subset_counts(counts, col_idx, is_sparse_or_ad)
    Y_guide = _aggregate_by_group(counts_sub, g_ordered, int(guide_order.size), is_sparse_or_ad)
    valid_rows = np.all(np.isfinite(Y_guide) & (Y_guide >= 0.0), axis=1)

    replicated = (
        (n_target_guides >= 2)
        and (n_control_guides >= 2)
        and (n_target_clusters >= 2)
        and (n_control_clusters >= 2)
    )
    unreplicated_warning = not replicated

    if not replicated:
        warnings.warn(
            f"Unreplicated CRISPR perturbation: n_target_guides={n_target_guides}, "
            f"n_control_guides={n_control_guides}, n_target_clusters={n_target_clusters}, "
            f"n_control_clusters={n_control_clusters} (require >= 2 independent guides/clusters per arm). "
            "Neutralizing statistical inference (p=1.0, testable=False) to prevent single-guide FPs.",
            UserWarning,
            stacklevel=2,
        )
        guide_libs = np.sum(np.where(valid_rows[:, None], Y_guide, 0.0), axis=0)
        R_g = np.where(valid_rows[:, None], Y_guide, 0.0) / np.maximum(guide_libs[None, :], 1.0) * 1e4
        L_g = np.log2(R_g + 1.0)
        raw_lfc = np.mean(L_g[:, :n_target_guides], axis=1) - np.mean(L_g[:, n_target_guides:], axis=1)
        res = _neutralize_result(G, valid_rows, lfc_est=raw_lfc)
        res["mode_selected"] = "neutralized_unreplicated"
        res["gamma_scale"] = gamma_scale_f
    else:
        # Check whether all columns of X are constant within each cluster
        cluster_const = True
        for cl_id in range(n_clusters):
            cm = cl_ids == cl_id
            if np.any(X[cm] != X[cm][0]):
                cluster_const = False
                break

        if mode == "pseudobulk" and not cluster_const:
            raise ValueError(
                "mode='pseudobulk' requires all covariates (including donor blocks) to be constant "
                "within each cluster; use mode='cell_csr' or mode='auto'."
            )

        if is_sparse_or_ad:
            from .singlecell import fit_singlecell_cr2

            # Pass min_cells_pseudobulk=1 so fit_singlecell_cr2 never silently drops a verified guide!
            res = fit_singlecell_cr2(
                counts_sub,
                X,
                contrast,
                clusters=cl_ids,
                groups=groups_arm,
                mode=mode,
                gamma_scale=gamma_scale_f,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                n_threads=n_threads,
                min_cells_pseudobulk=1,
                norm_method=norm_method,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
            )
            res["testable"] = np.asarray(res["fit"]["testable"], dtype=bool)
        else:
            use_pb = (mode == "pseudobulk") or (mode == "auto" and n_clusters >= 12 and cluster_const)
            if use_pb:
                Y_pb = _aggregate_by_group(counts_sub, cl_ids, n_clusters, is_sparse_or_ad=False)
                X_pb = np.empty((n_clusters, X.shape[1]), dtype=np.float64)
                grp_pb = np.empty(n_clusters, dtype=np.int32)
                for cl_id in range(n_clusters):
                    cm = cl_ids == cl_id
                    X_pb[cl_id] = X[cm][0]
                    grp_pb[cl_id] = int(groups_arm[cm][0])
                res = run_de(
                    Y_pb,
                    X_pb,
                    contrast,
                    groups=grp_pb,
                    clusters=None,
                    norm_method=norm_method,
                    c_huber=c_huber,
                    gamma_scale=gamma_scale_f,
                    eb_small_n_threshold=eb_small_n_threshold,
                    n_threads=n_threads,
                    eb_mode=eb_mode,
                    allow_underdispersion=allow_underdispersion,
                    check_latent_clusters=False,
                )
                res["mode_selected"] = "pseudobulk"
            else:
                res = run_de(
                    counts_sub,
                    X,
                    contrast,
                    groups=groups_arm,
                    clusters=cl_ids,
                    norm_method=norm_method,
                    c_huber=c_huber,
                    gamma_scale=gamma_scale_f,
                    eb_small_n_threshold=eb_small_n_threshold,
                    n_threads=n_threads,
                    eb_mode=eb_mode,
                    allow_underdispersion=allow_underdispersion,
                    check_latent_clusters=False,
                )
                res["mode_selected"] = "dense_cr2"
            res["testable"] = np.asarray(res["fit"]["testable"], dtype=bool)

    logo = _compute_guide_logo_diagnostics(
        Y_guide=Y_guide,
        n_target_guides=n_target_guides,
        lfc_log2=np.asarray(res["lfc_log2"], dtype=np.float64),
        p_comp=np.asarray(res["p_comp"], dtype=np.float64),
    )

    out = dict(res)
    out.update(
        {
            "n_target_guides": n_target_guides,
            "n_control_guides": n_control_guides,
            "target_guides": target_guides,
            "control_guides": control_guides,
            "n_target_cells": int(np.sum(is_target)),
            "n_control_cells": int(n_sub - int(np.sum(is_target))),
            "n_clusters": int(res.get("n_clusters", n_clusters)),
            "cluster_unit": cluster_unit,
            "clusters": cl_ids,
            "replicated": bool(replicated),
            "unreplicated_warning": bool(unreplicated_warning),
            "guide_concordance": logo["guide_concordance"],
            "logo_min_lfc_log2": logo["logo_min_lfc_log2"],
            "per_guide_lfc_log2": logo["per_guide_lfc_log2"],
            "off_target_outlier_flag": logo["off_target_outlier_flag"],
        }
    )
    return out


# ---------------------------------------------------------------------------
# Spec 07.5: Hierarchical Guide-Clustered Causal Perturb-seq v4 CR2
# ---------------------------------------------------------------------------

_INV_SQRT_2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_VALID_ROBUST_GUIDES = ("tukey", "huber", "none")


def _project_capped_simplex(raw_weights: np.ndarray, cap: float) -> np.ndarray:
    """Exact L2 projection of normalized weights onto {p >= 0, p_k <= cap, sum(p) = 1}."""
    w = np.asarray(raw_weights, dtype=np.float64).ravel()
    k = int(w.size)
    if k == 0:
        return np.empty(0, dtype=np.float64)
    if k == 1:
        return np.ones(1, dtype=np.float64)
    total = float(np.sum(w))
    if not (math.isfinite(total) and total > 0.0):
        return np.full(k, 1.0 / float(k), dtype=np.float64)
    p = w / total
    cap_eff = max(float(cap), 1.0 / float(k))
    if float(np.max(p)) <= cap_eff + 1e-15:
        return p
    lo = -float(np.max(p))
    hi = cap_eff - float(np.min(p))
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        s_mid = float(np.sum(np.clip(p + mid, 0.0, cap_eff)))
        if s_mid < 1.0:
            lo = mid
        else:
            hi = mid
    proj = np.clip(p + 0.5 * (lo + hi), 0.0, cap_eff)
    # Enforce exact unit sum without violating cap
    s_proj = float(np.sum(proj))
    if abs(s_proj - 1.0) > 1e-14:
        free = (proj > 0.0) & (proj < cap_eff - 1e-15)
        if np.any(free):
            proj[free] = np.clip(proj[free] + (1.0 - s_proj) / float(np.sum(free)), 0.0, cap_eff)
    return proj


def _gaussian_m_constants(kind: str, c_val: float) -> tuple[float, float, float]:
    """Exact analytical Gaussian expectations (k1 = E[psi'(Z)], k2 = E[psi(Z)^2], k2 / k1^2)."""
    c = float(c_val)
    phi_c = _INV_SQRT_2PI * math.exp(-0.5 * c * c)
    i0 = math.erf(c * _INV_SQRT_2)
    i2 = i0 - 2.0 * c * phi_c
    if kind == "huber":
        k1 = i0
        k2 = i2 + (c * c) * max(0.0, 1.0 - i0)
        return k1, k2, k2 / max(k1 * k1, 1e-30)
    if kind == "tukey":
        c2 = c * c
        i4 = 3.0 * i2 - 2.0 * (c ** 3) * phi_c
        i6 = 5.0 * i4 - 2.0 * (c ** 5) * phi_c
        i8 = 7.0 * i6 - 2.0 * (c ** 7) * phi_c
        i10 = 9.0 * i8 - 2.0 * (c ** 9) * phi_c
        k1 = i0 - (6.0 / c2) * i2 + (5.0 / (c2 * c2)) * i4
        k2 = (
            i2
            - (4.0 / c2) * i4
            + (6.0 / (c2 * c2)) * i6
            - (4.0 / (c2 ** 3)) * i8
            + (1.0 / (c2 ** 4)) * i10
        )
        return k1, k2, k2 / max(k1 * k1, 1e-30)
    raise ValueError(f"Unsupported M-estimator kind {kind!r}.")


def _weighted_median_rows(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Vectorized weighted median along axis=1 for (G, K) values and (K,) or (G, K) positive weights."""
    G, K = values.shape
    if K == 0:
        return np.zeros(G, dtype=np.float64)
    if K == 1:
        return values[:, 0].copy()
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(values, axis=1, kind="mergesort")
    v_sorted = np.take_along_axis(values, order, axis=1)
    if w.ndim == 1:
        w_norm = w / max(float(np.sum(w)), 1e-30)
        w_sorted = w_norm[order]
    else:
        w_sum = np.maximum(np.sum(w, axis=1, keepdims=True), 1e-30)
        w_norm = w / w_sum
        w_sorted = np.take_along_axis(w_norm, order, axis=1)
    cdf = np.cumsum(w_sorted, axis=1)
    idx_hi = np.argmax(cdf >= 0.5 - 1e-12, axis=1)
    rows = np.arange(G, dtype=np.int64)
    med = v_sorted[rows, idx_hi]
    # Exact symmetric midpoint whenever cumulative weight hits 0.5 within float tolerance
    exact_half = (np.abs(cdf[rows, idx_hi] - 0.5) <= 1e-12) & (idx_hi + 1 < K)
    if np.any(exact_half):
        r_h = rows[exact_half]
        i_h = idx_hi[exact_half]
        med[exact_half] = 0.5 * (v_sorted[r_h, i_h] + v_sorted[r_h, i_h + 1])
    return med


def _solve_huber_location_bisect(
    delta_arm: np.ndarray,
    omega_g: np.ndarray,
    sig_safe: np.ndarray,
    c_huber: float,
    max_iter: int = 60,
) -> np.ndarray:
    """Exact vectorized bracketed bisection for the monotone Huber score equation.

    Solves ``F(mu) = sum_k omega_{g,k} * sigma_{g,k} * psi_H((delta_{g,k} - mu) / sigma_{g,k}) = 0``
    on ``[min_k delta_{g,k}, max_k delta_{g,k}]`` to < 1e-14 accuracy, returning the exact
    symmetric midpoint whenever ``F(mu)`` has a flat zero plateau.
    """
    G, K_a = delta_arm.shape
    if G == 0 or K_a == 0:
        return np.zeros(G, dtype=np.float64)
    if K_a == 1:
        return delta_arm[:, 0].copy()

    om_sig = omega_g * sig_safe
    inv_sig = 1.0 / sig_safe

    lo_L = np.min(delta_arm, axis=1).astype(np.float64, copy=True)
    hi_L = np.max(delta_arm, axis=1).astype(np.float64, copy=True)
    lo_R = lo_L.copy()
    hi_R = hi_L.copy()
    span_ref = np.maximum(np.max(np.abs(delta_arm), axis=1), 1.0)

    for _ in range(max_iter):
        mid_L = 0.5 * (lo_L + hi_L)
        f_L = np.sum(
            om_sig * np.clip((delta_arm - mid_L[:, None]) * inv_sig, -c_huber, c_huber),
            axis=1,
        )
        gt_L = f_L > 0.0
        lo_L = np.where(gt_L, mid_L, lo_L)
        hi_L = np.where(gt_L, hi_L, mid_L)

        mid_R = 0.5 * (lo_R + hi_R)
        if np.array_equal(mid_L, mid_R):
            f_R = f_L
        else:
            f_R = np.sum(
                om_sig * np.clip((delta_arm - mid_R[:, None]) * inv_sig, -c_huber, c_huber),
                axis=1,
            )
        ge_R = f_R >= 0.0
        lo_R = np.where(ge_R, mid_R, lo_R)
        hi_R = np.where(ge_R, hi_R, mid_R)

        if float(np.max(np.maximum(hi_L - lo_L, hi_R - lo_R) / span_ref)) <= 1e-15:
            break

    return 0.25 * (lo_L + hi_L + lo_R + hi_R)


def _eval_m_weights_psi(
    u: np.ndarray, kind: str, c_val: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (w_psi(u), psi(u), psi'(u)) for Tukey biweight or Huber M-estimator."""
    if kind == "tukey":
        z = u / c_val
        z2 = z * z
        in_supp = np.abs(u) < c_val
        one_m = np.where(in_supp, 1.0 - z2, 0.0)
        w_psi = one_m * one_m
        psi = u * w_psi
        dpsi = np.where(in_supp, one_m * (1.0 - 5.0 * z2), 0.0)
        return w_psi, psi, dpsi
    # Huber
    abs_u = np.abs(u)
    in_lin = abs_u <= c_val
    w_psi = np.where(in_lin, 1.0, c_val / np.maximum(abs_u, 1e-12))
    psi = np.clip(u, -c_val, c_val)
    dpsi = in_lin.astype(np.float64)
    return w_psi, psi, dpsi


def _fit_arm_m_estimator(
    delta_arm: np.ndarray,
    omega_arm: np.ndarray,
    sigma_arm: np.ndarray,
    sigma_c_sq: np.ndarray,
    *,
    kind: str,
    c_tukey: float = 4.685,
    c_huber: float = 2.0,
    n_iter: int = 50,
    burst_arm: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized arm M-estimator (Spec 07.5.2) with per-arm Tukey->Huber reversion,
    exact bracketed Huber bisection, cell-concentration burst guard, & SCR sandwich variance."""
    G, K_a = delta_arm.shape
    omega = np.asarray(omega_arm, dtype=np.float64).ravel()
    omega_tot = float(np.sum(omega))
    sig_safe = np.maximum(sigma_arm, 1e-8)

    # Per-gene arm weights: downweight single-cell-burst guides when >= 2 clean guides exist
    omega_g = np.broadcast_to(omega[None, :], (G, K_a)).copy()
    has_burst = np.zeros(G, dtype=bool)
    n_clean = np.full(G, K_a, dtype=np.int64)
    burst_b: np.ndarray | None = None
    if burst_arm is not None:
        burst_b = np.asarray(burst_arm, dtype=bool)
        if burst_b.shape != (G, K_a):
            raise ValueError(f"burst_arm shape {burst_b.shape} must match delta_arm {(G, K_a)}.")
        has_burst = np.any(burst_b, axis=1)
        if np.any(has_burst):
            n_clean = np.sum(~burst_b, axis=1)
            adj_rows = np.flatnonzero(has_burst & (n_clean >= 2))
            for g_i in adj_rows:
                b_m = burst_b[g_i]
                sig_clean_med = float(np.median(sig_safe[g_i, ~b_m]))
                cap_ratio = np.minimum(0.1, (sig_clean_med / sig_safe[g_i, b_m]) ** 2)
                omega_g[g_i, b_m] *= cap_ratio
                w_sum_g = float(np.sum(omega_g[g_i]))
                if w_sum_g > 0.0:
                    omega_g[g_i] *= omega_tot / w_sum_g

    if kind == "huber" or (kind == "tukey" and K_a < 3):
        # Strictly monotone 1D Huber score equation solved by exact bracketed bisection;
        # redescending Tukey is disabled per-arm whenever K_a < 3 (breakdown point 0).
        mu = _solve_huber_location_bisect(delta_arm, omega_g, sig_safe, c_huber)
        u = (delta_arm - mu[:, None]) / sig_safe
        w_psi, psi, dpsi = _eval_m_weights_psi(u, "huber", c_huber)
        reverted = np.ones(G, dtype=bool) if kind == "tukey" else np.zeros(G, dtype=bool)
    else:
        mu = _weighted_median_rows(delta_arm, omega_g)
        n_irls = max(int(n_iter), 50)
        for _ in range(n_irls):
            u = (delta_arm - mu[:, None]) / sig_safe
            w_psi, _, _ = _eval_m_weights_psi(u, "tukey", c_tukey)
            w_eff = omega_g * w_psi
            denom = np.sum(w_eff, axis=1)
            good = denom > 1e-12 * omega_tot
            if not np.any(good):
                break
            mu_new = mu.copy()
            mu_new[good] = np.sum(w_eff[good] * delta_arm[good], axis=1) / denom[good]
            max_step = float(np.max(np.abs(mu_new - mu)))
            mu = mu_new
            if max_step <= 1e-13:
                break

        u = (delta_arm - mu[:, None]) / sig_safe
        w_psi, psi, dpsi = _eval_m_weights_psi(u, "tukey", c_tukey)
        w_sum = np.sum(omega_g * w_psi, axis=1)

        # Verify Tukey estimating equation convergence, surviving support (>= 2 guides),
        # and clean non-burst consensus support; otherwise revert smoothly to exact Huber bisection.
        score_res = np.abs(np.sum(omega_g * sig_safe * psi, axis=1))
        score_scale = np.maximum(np.sum(omega_g * sig_safe, axis=1) * c_tukey, 1e-30)
        tukey_unconv = score_res > 1e-6 * score_scale
        n_in_supp = np.sum(w_psi > 0.01, axis=1)
        if burst_b is not None and np.any(has_burst):
            n_clean_supp = np.sum((w_psi > 0.01) & (~burst_b), axis=1)
            burst_viol = has_burst & ((n_clean < 2) | (n_clean_supp < 2))
        else:
            burst_viol = np.zeros(G, dtype=bool)
        reverted = (w_sum < 0.25 * omega_tot) | (n_in_supp < 2) | tukey_unconv | burst_viol
        if np.any(reverted):
            rev_idx = np.flatnonzero(reverted)
            mu_r = _solve_huber_location_bisect(
                delta_arm[rev_idx], omega_g[rev_idx], sig_safe[rev_idx], c_huber
            )
            u_r = (delta_arm[rev_idx] - mu_r[:, None]) / sig_safe[rev_idx]
            wp_r, psi_r, dpsi_r = _eval_m_weights_psi(u_r, "huber", c_huber)
            mu[rev_idx] = mu_r
            u[rev_idx] = u_r
            w_psi[rev_idx] = wp_r
            psi[rev_idx] = psi_r
            dpsi[rev_idx] = dpsi_r

    k1_T, k2_T, ratio_T = _gaussian_m_constants("tukey", c_tukey)
    k1_H, k2_H, ratio_H = _gaussian_m_constants("huber", c_huber)
    if kind == "tukey":
        k1_g = np.where(reverted, k1_H, k1_T)
        ratio_g = np.where(reverted, ratio_H, ratio_T)
    else:
        k1_g = np.full(G, k1_H, dtype=np.float64)
        ratio_g = np.full(G, ratio_H, dtype=np.float64)

    # Street-Carroll-Ruppert empirical M-sandwich variance & heteroscedastic surviving-guide floor
    p_arm = omega_g / max(omega_tot, 1e-12)
    if K_a >= 2:
        num = np.sum((omega_g ** 2) * (sig_safe ** 2) * (psi ** 2), axis=1)
        bread = np.maximum(
            np.sum(omega_g * np.maximum(dpsi, 0.0), axis=1),
            0.5 * k1_g * omega_tot,
        )
        v_emp = (float(K_a) / float(K_a - 1)) * num / (bread * bread)
    else:
        v_emp = np.full(G, np.nan, dtype=np.float64)
    v_floor = ratio_g * np.sum((p_arm ** 2) * (sig_safe ** 2), axis=1)
    in_supp = (w_psi > 0.01).astype(np.float64)
    w_surv = p_arm * in_supp
    w_surv_sum = np.maximum(np.sum(w_surv, axis=1), 0.25)
    v_floor_surv = ratio_g * np.sum((w_surv ** 2) * (sig_safe ** 2), axis=1) / (w_surv_sum ** 2)
    # Honest surviving-guide support count (never promote observed support of 1 to 2)
    k_eff = np.maximum(np.sum(in_supp, axis=1), 1.0)

    return {
        "mu": mu,
        "u": u,
        "w_psi": w_psi,
        "psi": psi,
        "dpsi": dpsi,
        "omega_eff": omega_g,
        "v_emp": v_emp,
        "v_floor": v_floor,
        "v_floor_surv": v_floor_surv,
        "k_eff": k_eff,
        "reverted_to_huber": reverted,
    }


def _find_bipartite_components(
    pair_g: np.ndarray,
    pair_d: np.ndarray,
    n_guides: int,
    n_donors: int,
) -> tuple[list[tuple[list[int], list[int]]], np.ndarray]:
    """Find connected components of the active (guide, donor) bipartite graph."""
    g_adj: list[list[int]] = [[] for _ in range(n_guides)]
    d_adj: list[list[int]] = [[] for _ in range(n_donors)]
    for g_i, d_i in zip(pair_g.tolist(), pair_d.tolist()):
        g_adj[g_i].append(d_i)
        d_adj[d_i].append(g_i)

    vis_g = [False] * n_guides
    vis_d = [False] * n_donors
    guide_comp = np.full(n_guides, -1, dtype=np.int64)
    comps: list[tuple[list[int], list[int]]] = []

    for g0 in range(n_guides):
        if vis_g[g0] or not g_adj[g0]:
            continue
        cid = len(comps)
        comp_g: list[int] = []
        comp_d: list[int] = []
        stack_g = [g0]
        vis_g[g0] = True
        while stack_g:
            cur_g = stack_g.pop()
            comp_g.append(cur_g)
            guide_comp[cur_g] = cid
            for nxt_d in g_adj[cur_g]:
                if not vis_d[nxt_d]:
                    vis_d[nxt_d] = True
                    comp_d.append(nxt_d)
                    for nxt_g in d_adj[nxt_d]:
                        if not vis_g[nxt_g]:
                            vis_g[nxt_g] = True
                            stack_g.append(nxt_g)
        comps.append((comp_g, comp_d))
    return comps, guide_comp


def _schur_two_way_wls(
    L_gd: np.ndarray,
    pair_g: np.ndarray,
    pair_d: np.ndarray,
    pair_w: np.ndarray,
    n_guides: int,
    n_donors: int,
    comps: list[tuple[list[int], list[int]]],
) -> np.ndarray:
    """Solve two-way additive guide + donor WLS via D x D Schur complement in O(nnz + D^3 + G*(nnz + D^2))."""
    G, M_gd = L_gd.shape
    if n_donors <= 1:
        delta = np.zeros((G, n_guides), dtype=np.float64)
        for p_i in range(M_gd):
            delta[:, int(pair_g[p_i])] = L_gd[:, p_i]
        return delta

    W_G = np.zeros(n_guides, dtype=np.float64)
    W_D = np.zeros(n_donors, dtype=np.float64)
    B = np.zeros((n_guides, n_donors), dtype=np.float64)
    np.add.at(W_G, pair_g, pair_w)
    np.add.at(W_D, pair_d, pair_w)
    np.add.at(B, (pair_g, pair_d), pair_w)

    W_G_safe = np.maximum(W_G, 1e-30)
    S = np.diag(W_D) - B.T @ (B / W_G_safe[:, None])
    S = 0.5 * (S + S.T)
    ev, V = np.linalg.eigh(S)
    ev_max = float(ev[-1]) if ev.size > 0 else 0.0
    inv_ev = np.where(ev > 1e-10 * max(ev_max, 1.0), 1.0 / np.maximum(ev, 1e-300), 0.0)
    S_pinv = (V * inv_ev[None, :]) @ V.T

    # Matrix-free O(G * nnz_gd) accumulation (avoids allocating dense (M_gd, K) indicator matrix)
    L_w = L_gd * pair_w[None, :]
    R_G = np.zeros((G, n_guides), dtype=np.float64)
    R_D = np.zeros((G, n_donors), dtype=np.float64)
    np.add.at(R_G.T, pair_g, L_w.T)
    np.add.at(R_D.T, pair_d, L_w.T)
    RHS = R_D - (R_G / W_G_safe[None, :]) @ B  # (G, D)
    Alpha = RHS @ S_pinv.T  # (G, D)
    Delta = (R_G - Alpha @ B.T) / W_G_safe[None, :]  # (G, K)

    # When multiple disconnected components exist (each containing both T and C guides),
    # demean each component arm-blindly so arbitrary per-donor additive offsets cancel exactly.
    if len(comps) > 1:
        for comp_g, _ in comps:
            idx_c = np.asarray(comp_g, dtype=np.int64)
            wc = W_G[idx_c]
            mu_c = (Delta[:, idx_c] @ wc) / max(float(np.sum(wc)), 1e-30)
            Delta[:, idx_c] -= mu_c[:, None]
    return Delta


def _reliability_shrunk_exposure(
    Y_agg: np.ndarray, valid_rows: np.ndarray, n_cells_stratum: np.ndarray
) -> np.ndarray:
    """Compositional size-factor exposure smoothly shrunk toward library size on sparse (<10 cell) strata."""
    M_pb = Y_agg.shape[1]
    Y_safe = np.where(valid_rows[:, None], Y_agg, 0.0)
    L_raw = np.maximum(np.sum(Y_safe, axis=0), 1.0)
    if M_pb >= 4 and int(np.sum(valid_rows)) >= 30:
        sf_u = dispersion_unbiased_size_factors(Y_safe[valid_rows])
        sf_l = library_size_factors(Y_safe[valid_rows])
        log_rat = np.log(np.maximum(sf_u, 1e-12) / np.maximum(sf_l, 1e-12))
        nc_f = np.maximum(np.asarray(n_cells_stratum, dtype=np.float64), 0.0)
        alpha_c = (nc_f * nc_f) / (nc_f * nc_f + 4.0)
        return L_raw * np.exp(np.clip(alpha_c * log_rat, -5.0, 5.0))
    return L_raw


_POIS_BIAS_CHEB_CACHE: dict[float, np.ndarray] = {}
_POIS_CHEB_LO: float = math.log(5.0)
_POIS_CHEB_HI: float = math.log(200.0)
_POIS_CHEB_DEG: int = 40


def _exact_poisson_bias_direct_scalar(lam: float, pseudo: float) -> float:
    """Exact log-space Poisson PMF summation for a single scalar mean lam > 0."""
    if lam <= 0.0:
        return 0.0
    sd = math.sqrt(lam)
    k_lo = max(0, int(math.floor(lam - 12.0 * sd - 20.0)))
    k_hi = int(math.ceil(lam + 12.0 * sd + 35.0))
    ks = np.arange(k_lo, k_hi + 1, dtype=np.float64)
    lgk = np.array([math.lgamma(float(k) + 1.0) for k in ks], dtype=np.float64)
    log_p = -lam + ks * math.log(lam) - lgk
    p = np.exp(log_p)
    p /= float(np.sum(p))
    ep = lam + pseudo
    # Cancellation-free for small lam AND underflow-safe for tiny pseudo (avoids log1p(-1.0) = -inf)
    with np.errstate(divide="ignore"):
        log_rat = np.where(
            (ks == 0.0) & (lam > 0.5 * pseudo),
            math.log(pseudo) - math.log(ep),
            np.log1p((ks - lam) / ep),
        )
    return float(np.sum(p * log_rat)) / math.log(2.0)


def _eval_cheb_series(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Clenshaw recurrence for Chebyshev polynomial sum_{j=0}^n c_j T_j(x) on x in [-1, 1]."""
    b_k1 = np.zeros_like(x)
    b_k2 = np.zeros_like(x)
    two_x = 2.0 * x
    for j in range(coeffs.size - 1, 0, -1):
        b_k = two_x * b_k1 - b_k2 + float(coeffs[j])
        b_k2 = b_k1
        b_k1 = b_k
    return x * b_k1 - b_k2 + float(coeffs[0])


def _exact_poisson_log2_bias(E: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    """Exact E_{Y~Poisson(E)}[log2((Y + pseudo) / (E + pseudo))] for zero-Jensen-bias log2 ratios.

    Pure NumPy (zero SciPy, < 1e-8 absolute error across the entire interval [0, inf)):
      - ``0 < E < 5``: exact direct vectorized Poisson PMF recurrence (k=1..48, < 1e-15 error).
      - ``5 <= E < 200``: degree-40 Chebyshev expansion in log(E) cached per ``pseudo`` (< 1e-12 error).
      - ``E >= 200``: exact 6th-order central-moment expansion (< 2e-9 error).
    """
    p_key = float(pseudo)
    inv_ln2 = 1.0 / math.log(2.0)

    E_arr = np.asarray(E, dtype=np.float64)
    out = np.zeros_like(E_arr)
    pos = np.isfinite(E_arr) & (E_arr > 0.0)
    if not np.any(pos):
        return out

    small = pos & (E_arr < 5.0)
    if np.any(small):
        es = E_arr[small]
        ep_s = es + p_key
        p_k = np.exp(-es)
        with np.errstate(divide="ignore"):
            log_k0 = np.where(es > 0.5 * p_key, math.log(p_key) - np.log(ep_s), np.log1p(-es / ep_s))
        acc = p_k * log_k0
        for k_i in range(1, 49):
            p_k = p_k * (es / float(k_i))
            acc += p_k * np.log1p((float(k_i) - es) / ep_s)
        out[small] = acc * inv_ln2

    mid = pos & (E_arr >= 5.0) & (E_arr < 200.0)
    if np.any(mid):
        if p_key not in _POIS_BIAS_CHEB_CACHE:
            n_nodes = _POIS_CHEB_DEG + 1
            j_idx = np.arange(n_nodes, dtype=np.float64)
            theta = math.pi * (j_idx + 0.5) / float(n_nodes)
            x_nodes = np.cos(theta)
            log_e_nodes = 0.5 * (_POIS_CHEB_HI - _POIS_CHEB_LO) * x_nodes + 0.5 * (_POIS_CHEB_HI + _POIS_CHEB_LO)
            f_nodes = np.array(
                [_exact_poisson_bias_direct_scalar(math.exp(float(le)), p_key) for le in log_e_nodes],
                dtype=np.float64,
            )
            # Exact discrete cosine transform for Chebyshev coefficients
            k_mat = np.arange(n_nodes, dtype=np.float64)[:, None] * theta[None, :]
            coeffs = (2.0 / float(n_nodes)) * (np.cos(k_mat) @ f_nodes)
            coeffs[0] *= 0.5
            _POIS_BIAS_CHEB_CACHE[p_key] = coeffs
        em = E_arr[mid]
        x_m = (2.0 * np.log(em) - (_POIS_CHEB_HI + _POIS_CHEB_LO)) / (_POIS_CHEB_HI - _POIS_CHEB_LO)
        out[mid] = _eval_cheb_series(x_m, _POIS_BIAS_CHEB_CACHE[p_key])

    large = pos & (E_arr >= 200.0)
    if np.any(large):
        el = E_arr[large]
        inv_ep = 1.0 / (el + p_key)
        r = el * inv_ep  # in (0, 1], overflow-free for all E up to 1e300
        inv_ep2 = inv_ep * inv_ep
        inv_ep3 = inv_ep2 * inv_ep
        # Exact 6th-order central-moment expansion of E[ln((Y + a) / (E + a))] / ln(2) for Y ~ Poisson(E)
        out[large] = (
            -(0.5 * r * inv_ep)
            + ((1.0 / 3.0) * r * inv_ep2)
            - (0.25 * (3.0 * r * r + r * inv_ep) * inv_ep2)
            + (0.2 * (10.0 * r * r + r * inv_ep) * inv_ep3)
            - ((1.0 / 6.0) * (15.0 * (r ** 3) + 25.0 * r * r * inv_ep + r * inv_ep2) * inv_ep3)
        ) * inv_ln2
    return out


def _binom_bias_integer_mode_pmf(T_int: np.ndarray, p_arr: np.ndarray, pseudo: float) -> np.ndarray:
    """Exact mode-centered unnormalized Binomial PMF sum for E[log2((Y + a) / (T*p + a))].

    Zero lgamma, zero overflow/underflow for any integer T >= 1 and p in (0, 1); < 1e-15 error.
    """
    n = int(T_int.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    a = float(pseudo)
    inv_ln2 = 1.0 / math.log(2.0)
    E_s = T_int * p_arr
    ep_s = E_s + a
    q_s = 1.0 - p_arr
    odds = p_arr / q_s
    inv_odds = q_s / p_arr

    k0 = np.clip(np.floor((T_int + 1.0) * p_arr), 0.0, T_int)
    w_sum = np.ones(n, dtype=np.float64)
    val_sum = np.log1p((k0 - E_s) / ep_s)

    # Step right from mode k0 until weight < 1e-17
    wr = np.ones(n, dtype=np.float64)
    kr = k0.copy()
    while True:
        act = (kr < T_int) & (wr > 1e-17)
        if not np.any(act):
            break
        kr_a = kr[act] + 1.0
        wr_a = wr[act] * ((T_int[act] - kr_a + 1.0) / kr_a) * odds[act]
        w_sum[act] += wr_a
        val_sum[act] += wr_a * np.log1p((kr_a - E_s[act]) / ep_s[act])
        kr[act] = kr_a
        wr[act] = wr_a

    # Step left from mode k0 until weight < 1e-17
    wl = np.ones(n, dtype=np.float64)
    kl = k0.copy()
    while True:
        act = (kl > 0.0) & (wl > 1e-17)
        if not np.any(act):
            break
        kl_a = kl[act] - 1.0
        wl_a = wl[act] * ((kl_a + 1.0) / (T_int[act] - kl_a)) * inv_odds[act]
        w_sum[act] += wl_a
        val_sum[act] += wl_a * np.log1p((kl_a - E_s[act]) / ep_s[act])
        kl[act] = kl_a
        wl[act] = wl_a

    return (val_sum / w_sum) * inv_ln2


def _binom_bias_large_expansion(E_arr: np.ndarray, p_arr: np.ndarray, pseudo: float) -> np.ndarray:
    """Exact 6th-order Binomial central-moment expansion of E[log2((Y + a) / (E + a))] (overflow-free)."""
    a = float(pseudo)
    q = 1.0 - p_arr
    inv_ep = 1.0 / (E_arr + a)
    inv_ep2 = inv_ep * inv_ep
    inv_ep3 = inv_ep2 * inv_ep
    rv = (E_arr * q) * inv_ep  # v / (E + a) in (0, 1], overflow-free for all E up to 1e300
    pq = p_arr * q
    om2p = 1.0 - 2.0 * p_arr

    t2 = -(0.5 * rv * inv_ep)
    t3 = (1.0 / 3.0) * (rv * om2p) * inv_ep2
    t4 = -0.25 * (3.0 * rv * rv + rv * (1.0 - 6.0 * pq) * inv_ep) * inv_ep2
    t5 = 0.2 * (10.0 * rv * rv * om2p + rv * om2p * (1.0 - 12.0 * pq) * inv_ep) * inv_ep3
    t6 = -(1.0 / 6.0) * (
        15.0 * (rv ** 3)
        + 5.0 * rv * rv * (5.0 - 26.0 * pq) * inv_ep
        + rv * (1.0 - 30.0 * pq + 120.0 * pq * pq) * inv_ep2
    ) * inv_ep3
    return (t2 + t3 + t4 + t5 + t6) / math.log(2.0)


def _exact_binomial_log2_bias(T: np.ndarray, p: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    """Exact conditional Binomial Jensen expectation E_{Y~Bin(T, p)}[log2((Y + pseudo)/(T*p + pseudo))].

    Zero SciPy: exact mode-centered finite PMF summation for integer T when T <= 200 or E < 150,
    and exact finite-population-corrected 6th-order central-moment expansion for large E >= 150.
    """
    T_b, p_b = np.broadcast_arrays(np.asarray(T, dtype=np.float64), np.asarray(p, dtype=np.float64))
    out = np.zeros(T_b.shape, dtype=np.float64)
    active = np.isfinite(T_b) & np.isfinite(p_b) & (T_b > 0.0) & (p_b > 0.0) & (p_b < 1.0)
    if not np.any(active):
        return out

    T_a = T_b[active]
    p_a = p_b[active]
    E_a = T_a * p_a
    res_a = np.zeros(T_a.size, dtype=np.float64)

    # Entries with T < 1.0 (only possible under multi-donor H_1) fall back cleanly to Poisson bias
    sub_unit = T_a < 1.0
    if np.any(sub_unit):
        res_a[sub_unit] = _exact_poisson_log2_bias(E_a[sub_unit], pseudo=pseudo)

    ge_one = ~sub_unit
    if np.any(ge_one):
        large = ge_one & (E_a >= 150.0) & (T_a > 200.0)
        if np.any(large):
            res_a[large] = _binom_bias_large_expansion(E_a[large], p_a[large], pseudo)

        small = ge_one & (~large)
        if np.any(small):
            T_s = T_a[small]
            p_s = p_a[small]
            E_s = E_a[small]
            T_rnd = np.round(T_s)
            is_int = np.abs(T_s - T_rnd) <= 1e-7
            out_s = np.zeros(T_s.size, dtype=np.float64)
            if np.any(is_int):
                out_s[is_int] = _binom_bias_integer_mode_pmf(
                    np.maximum(T_rnd[is_int], 1.0), p_s[is_int], pseudo
                )
            if np.any(~is_int):
                T_ni = T_s[~is_int]
                E_ni = E_s[~is_int]
                T_lo = np.floor(T_ni)
                T_hi = T_lo + 1.0
                w_hi = T_ni - T_lo
                p_lo = E_ni / T_lo
                p_hi = E_ni / T_hi
                b_hi = _binom_bias_integer_mode_pmf(T_hi, np.clip(p_hi, 1e-15, 1.0 - 1e-15), pseudo)
                valid_lo = p_lo < 1.0 - 1e-15
                b_lo = np.zeros_like(b_hi)
                if np.any(valid_lo):
                    b_lo[valid_lo] = _binom_bias_integer_mode_pmf(T_lo[valid_lo], p_lo[valid_lo], pseudo)
                out_s[~is_int] = (1.0 - w_hi) * b_lo + w_hi * b_hi
            res_a[small] = out_s

    out[active] = res_a
    return out


def _solve_ipf_newton_gene(
    Y_k_g: np.ndarray,
    Y_d_g: np.ndarray,
    L_e_g: np.ndarray,
    pair_g: np.ndarray,
    pair_d: np.ndarray,
    n_guides: int,
    n_donors: int,
    m_init: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 60,
) -> np.ndarray:
    """Damped log-scale Schur-complement Newton polish for one unconverged gene in 2-way Poisson IPF."""
    m_out = np.zeros(n_guides, dtype=np.float64)
    pos_e = (Y_k_g[pair_g] > 0.0) & (Y_d_g[pair_d] > 0.0) & (L_e_g > 0.0)
    if not np.any(pos_e):
        return m_out

    pg_p = pair_g[pos_e]
    pd_p = pair_d[pos_e]
    le_p = L_e_g[pos_e]
    pos_comps, _ = _find_bipartite_components(pg_p, pd_p, n_guides, n_donors)

    for cg, cd in pos_comps:
        kg = len(cg)
        kd = len(cd)
        if kg == 0 or kd == 0:
            continue
        if kg == 1:
            m_out[cg[0]] = 1.0
            continue
        g_loc = {g_i: idx for idx, g_i in enumerate(cg)}
        d_loc = {d_i: idx for idx, d_i in enumerate(cd)}
        L_mat = np.zeros((kg, kd), dtype=np.float64)
        for gi, di, lv in zip(pg_p.tolist(), pd_p.tolist(), le_p.tolist()):
            if gi in g_loc and di in d_loc:
                L_mat[g_loc[gi], d_loc[di]] += lv
        yk = Y_k_g[cg]
        yd = Y_d_g[cd]
        if kd == 1:
            m_out[cg] = yk / np.maximum(L_mat[:, 0], 1e-30)
            continue

        has_edge = L_mat > 0.0
        log_L = np.where(has_edge, np.log(np.where(has_edge, L_mat, 1.0)), -np.inf)
        u = np.log(np.maximum(m_init[cg], 1e-12))
        u = u - u[0]
        yk_tot = max(float(np.sum(yk)), 1.0)

        def _eval_prof(u_vec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
            lw = np.where(has_edge, log_L + u_vec[:, None], -np.inf)
            lmax = np.max(lw, axis=0)
            W = np.where(has_edge, np.exp(lw - lmax[None, :]), 0.0)
            Zd = np.sum(W, axis=0)
            lse = lmax + np.log(np.maximum(Zd, 1e-300))
            f_val = float(yd @ lse - yk @ u_vec)
            mu_mat = W * (yd / np.maximum(Zd, 1e-300))[None, :]
            mu_k = np.sum(mu_mat, axis=1)
            grad = mu_k - yk
            return f_val, mu_mat, mu_k, grad

        yk_min = max(float(np.min(yk)), 1e-12)
        yk_max = max(float(np.max(yk)), 1.0)
        abs_tol_n = max(1e-9 * yk_min, 1e-13 * yk_max)

        for _ in range(max_iter):
            f_val, mu_mat, mu_k, grad = _eval_prof(u)
            rel_err = float(np.max(np.abs(grad) / np.maximum(yk, 1e-12)))
            abs_err = float(np.max(np.abs(grad)))
            if rel_err <= tol and abs_err <= abs_tol_n:
                break

            g_sub = grad[1:]
            # Exact cancellation-free bipartite graph Laplacian Schur Hessian S = diag(mu_k) - M diag(1/yd) M^T:
            # S_{k,k'} = -sum_d mu_{k,d} mu_{k',d} / yd_d for k != k', and S_{k,k} = -sum_{k' != k} S_{k,k'} (k' in 0..kg-1).
            G_full = (mu_mat / np.maximum(yd[None, :], 1e-300)) @ mu_mat.T
            S_full = -G_full
            np.fill_diagonal(S_full, 0.0)
            np.fill_diagonal(S_full, -np.sum(S_full, axis=1))
            S = S_full[1:, 1:]
            S = 0.5 * (S + S.T)
            diag_max = max(float(np.max(np.diag(S))), 1e-12)
            du: np.ndarray | None = None
            eye_s = np.eye(kg - 1, dtype=np.float64)
            for damp in (1e-12, 1e-9, 1e-6, 1e-3, 1e-1):
                try:
                    cand = np.linalg.solve(S + (damp * diag_max) * eye_s, -g_sub)
                except np.linalg.LinAlgError:
                    continue
                if np.all(np.isfinite(cand)) and float(g_sub @ cand) < 0.0:
                    du = cand
                    break
            if du is None:
                break

            max_du = float(np.max(np.abs(du)))
            if max_du > 10.0:
                du = du * (10.0 / max_du)
            slope = float(g_sub @ du)
            step = 1.0
            accepted = False
            f_round_tol = 1e-13 * max(1.0, abs(f_val))
            for _ in range(25):
                u_try = u.copy()
                u_try[1:] += step * du
                f_try, _, _, grad_try = _eval_prof(u_try)
                rel_try = float(np.max(np.abs(grad_try) / np.maximum(yk, 1e-12)))
                if math.isfinite(f_try) and (
                    (f_try <= f_val + 1e-4 * step * slope)
                    or (f_try <= f_val + f_round_tol and rel_try < rel_err)
                ):
                    u = u_try
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break

        u = u - float(np.median(u))
        m_out[cg] = np.exp(np.clip(u, -50.0, 50.0))

    return m_out


def _ipf_linear_guide_profiles(
    Y_gd: np.ndarray,
    L_eff_gd: np.ndarray,
    pair_g: np.ndarray,
    pair_d: np.ndarray,
    n_guides: int,
    n_donors: int,
    comps: list[tuple[list[int], list[int]]],
    n_iter: int = 300,
    tol: float = 1e-10,
    pseudo: float = 0.5,
    *,
    return_converged: bool = False,
) -> tuple[np.ndarray, ...]:
    """Arm-blind 2-way multiplicative Poisson IPF yielding debiased log2-ratio guide profiles.

    Under H_0: E[Y_{g,k,d}] = L_{eff,g,k,d} * r_{g,d}, enforces the strictly positive
    exposure-weighted total-mass identification constraint ``sum_{k in c} E_{g,k} = sum_{k in c} Y_{g,k}``
    (shared identically by 1-donor and multi-donor branches, allowing exact zero-count boundary
    solutions without median-zero singularities), polishes any unconverged genes via damped
    log-scale Schur-complement Newton, and subtracts the exact conditional Binomial Jensen bias.
    """
    G, M_gd = Y_gd.shape
    Y_k = np.zeros((G, n_guides), dtype=np.float64)
    np.add.at(Y_k.T, pair_g, Y_gd.T)
    is_2d_L = L_eff_gd.ndim == 2
    ipf_converged = np.ones(G, dtype=bool)

    if n_donors <= 1:
        T_g = np.sum(Y_k, axis=1, keepdims=True)
        if is_2d_L:
            L_k = np.zeros((G, n_guides), dtype=np.float64)
            np.add.at(L_k.T, pair_g, L_eff_gd.T)
            L_tot = np.maximum(np.sum(L_k, axis=1, keepdims=True), 1e-30)
            p_k = L_k / L_tot
            E_k = T_g * p_k
        else:
            L_k_1d = np.zeros(n_guides, dtype=np.float64)
            np.add.at(L_k_1d, pair_g, L_eff_gd)
            L_tot_1d = max(float(np.sum(L_k_1d)), 1e-30)
            p_k = np.broadcast_to((L_k_1d / L_tot_1d)[None, :], (G, n_guides))
            E_k = T_g * p_k
        bias_k = _exact_binomial_log2_bias(T_g, p_k, pseudo=pseudo)
    else:
        Y_d = np.zeros((G, n_donors), dtype=np.float64)
        np.add.at(Y_d.T, pair_d, Y_gd.T)
        L_e_mat = L_eff_gd if is_2d_L else np.broadcast_to(L_eff_gd[None, :], (G, M_gd))
        L_k = np.zeros((G, n_guides), dtype=np.float64)
        np.add.at(L_k.T, pair_g, L_e_mat.T)

        comp_indices = (
            [np.asarray(cg, dtype=np.int64) for cg, _ in comps]
            if comps
            else [np.arange(n_guides, dtype=np.int64)]
        )
        m_k = np.where(Y_k > 0.0, 1.0, 0.0)

        def _compute_rd_ek(m_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            eff_L_d = np.zeros((G, n_donors), dtype=np.float64)
            term_d = m_cur[:, pair_g] * L_e_mat
            np.add.at(eff_L_d.T, pair_d, term_d.T)
            r_d_cur = np.where((eff_L_d > 0.0) & (Y_d > 0.0), Y_d / np.maximum(eff_L_d, 1e-300), 0.0)
            E_k_cur = np.zeros((G, n_guides), dtype=np.float64)
            term_k = r_d_cur[:, pair_d] * L_e_mat
            np.add.at(E_k_cur.T, pair_g, term_k.T)
            return r_d_cur, E_k_cur

        def _normalize_comp_mass(m_cur: np.ndarray, E_cur: np.ndarray) -> np.ndarray:
            m_norm = m_cur.copy()
            for idx_c in comp_indices:
                # Strictly positive exposure-weighted total-mass constraint:
                # sum_{k in c} E_k == sum_{k in c} Y_k (equivalently sum_{k in c} E_k * m_k / sum E_k == 1)
                sum_E = np.sum(E_cur[:, idx_c], axis=1, keepdims=True)
                sum_Y = np.sum(Y_k[:, idx_c], axis=1, keepdims=True)
                has_mass = (sum_E > 1e-300) & (sum_Y > 0.0)
                scale_c = np.where(has_mass, sum_Y / np.maximum(sum_E, 1e-300), 1.0)
                m_norm[:, idx_c] = np.where(Y_k[:, idx_c] > 0.0, m_cur[:, idx_c] / np.maximum(scale_c, 1e-300), 0.0)
            return m_norm

        y_min_pos_g = np.min(np.where(Y_k > 0.0, Y_k, np.inf), axis=1)
        y_min_pos_g = np.where(np.isfinite(y_min_pos_g), y_min_pos_g, 1.0)
        y_max_g = np.maximum(np.max(Y_k, axis=1), 1.0)
        abs_tol_g = np.maximum(1e-8 * y_min_pos_g, 1e-12 * y_max_g)

        ipf_broke_early = False
        for _ in range(max(1, int(n_iter))):
            r_d, E_k = _compute_rd_ek(m_k)
            marg_diff = np.abs(m_k * E_k - Y_k)
            rel_res_cur = np.max(np.where(Y_k > 0.0, marg_diff / np.maximum(Y_k, 1e-12), marg_diff), axis=1)
            abs_res_cur = np.max(marg_diff, axis=1)
            if bool(np.all((rel_res_cur <= tol) & (abs_res_cur <= abs_tol_g))):
                ipf_broke_early = True
                break
            m_raw = np.where((E_k > 0.0) & (Y_k > 0.0), Y_k / np.maximum(E_k, 1e-300), 0.0)
            # Keep iterate well-scaled via exposure-weighted mean = 1 per component
            m_next = m_raw.copy()
            for idx_c in comp_indices:
                num_c = np.sum(L_k[:, idx_c] * m_raw[:, idx_c], axis=1, keepdims=True)
                den_c = np.sum(L_k[:, idx_c], axis=1, keepdims=True)
                mean_c = np.where((num_c > 1e-300) & (den_c > 1e-300), num_c / np.maximum(den_c, 1e-300), 1.0)
                m_next[:, idx_c] = m_raw[:, idx_c] / np.maximum(mean_c, 1e-300)
            max_step_g = np.max(np.abs(m_next - m_k) / np.maximum(m_k, 1e-12), axis=1)
            m_k = m_next
            if bool(np.all(max_step_g <= tol)) and bool(np.all((rel_res_cur <= 1e-9) & (abs_res_cur <= abs_tol_g))):
                ipf_broke_early = True
                break

        r_d, E_k = _compute_rd_ek(m_k)
        marg_diff = np.abs(m_k * E_k - Y_k)
        rel_res_g = np.max(np.where(Y_k > 0.0, marg_diff / np.maximum(Y_k, 1e-12), marg_diff), axis=1)
        abs_res_g = np.max(marg_diff, axis=1)
        unconv = (rel_res_g > 1e-9) | (abs_res_g > abs_tol_g) | ((not ipf_broke_early) & (rel_res_g > tol))

        # Damped log-scale Schur-complement Newton polish on any slow/unconverged genes
        if np.any(unconv):
            for g_i in np.flatnonzero(unconv):
                m_k[g_i] = _solve_ipf_newton_gene(
                    Y_k[g_i],
                    Y_d[g_i],
                    L_e_mat[g_i],
                    pair_g,
                    pair_d,
                    n_guides,
                    n_donors,
                    m_k[g_i],
                    tol=min(tol, 1e-11),
                )
            r_d, E_k = _compute_rd_ek(m_k)

        # Normalize per positive-support subcomponent when zero-count bridges split an original component
        # (ensures deterministic, n_iter-independent total-mass conservation on every identified subcomponent)
        zero_bridge_genes = np.flatnonzero(np.any(Y_k == 0.0, axis=1) & np.any(Y_k > 0.0, axis=1))
        has_split_bridge = np.zeros(G, dtype=bool)
        if zero_bridge_genes.size > 0:
            for g_i in zero_bridge_genes:
                pos_e = (Y_k[g_i, pair_g] > 0.0) & (Y_d[g_i, pair_d] > 0.0) & (L_e_mat[g_i] > 0.0)
                if not np.any(pos_e):
                    continue
                p_comps, _ = _find_bipartite_components(pair_g[pos_e], pair_d[pos_e], n_guides, n_donors)
                if len(p_comps) > len(comp_indices):
                    has_split_bridge[g_i] = True
                    for cg_p, _ in p_comps:
                        idx_p = np.asarray(cg_p, dtype=np.int64)
                        sE = float(np.sum(E_k[g_i, idx_p]))
                        sY = float(np.sum(Y_k[g_i, idx_p]))
                        if sE > 1e-300 and sY > 0.0:
                            m_k[g_i, idx_p] /= sY / sE
            if np.any(has_split_bridge):
                r_d, E_k = _compute_rd_ek(m_k)

        # Apply exact exposure-weighted total-mass identification constraint per component
        m_k = _normalize_comp_mass(m_k, E_k)
        r_d, E_k = _compute_rd_ek(m_k)

        # Final per-gene marginal residual verification (bridge-flow sensitive)
        marg_diff = np.abs(m_k * E_k - Y_k)
        rel_res_g = np.max(np.where(Y_k > 0.0, marg_diff / np.maximum(Y_k, 1e-12), marg_diff), axis=1)
        abs_res_g = np.max(marg_diff, axis=1)
        ipf_converged = (
            np.isfinite(rel_res_g)
            & (rel_res_g <= 1e-6)
            & (abs_res_g <= np.maximum(1e-5 * y_min_pos_g, 1e-9 * y_max_g))
            & np.all(np.isfinite(E_k), axis=1)
        )

        # Conditional donor-share Binomial Jensen bias (matches 1-donor branch identically when donors are identical!)
        L_d = np.zeros((G, n_donors), dtype=np.float64)
        np.add.at(L_d.T, pair_d, L_e_mat.T)
        p_edge = L_e_mat / np.maximum(L_d[:, pair_d], 1e-300)
        E_edge = r_d[:, pair_d] * L_e_mat
        Ep_k = np.zeros((G, n_guides), dtype=np.float64)
        np.add.at(Ep_k.T, pair_g, (E_edge * p_edge).T)
        p_eff = np.where(E_k > 0.0, np.clip(Ep_k / np.maximum(E_k, 1e-300), 0.0, 1.0), 0.0)
        T_eff = np.where((E_k > 0.0) & (p_eff > 1e-12), E_k / np.maximum(p_eff, 1e-12), 0.0)
        bias_k = np.where(
            (E_k > 0.0) & (p_eff > 1e-12),
            _exact_binomial_log2_bias(T_eff, p_eff, pseudo=pseudo),
            _exact_poisson_log2_bias(E_k, pseudo=pseudo),
        )

    Delta = np.where(
        E_k > 0.0,
        np.log2((np.maximum(Y_k, 0.0) + pseudo) / (np.maximum(E_k, 0.0) + pseudo)) - bias_k,
        0.0,
    )
    if return_converged:
        return Delta, Y_k, E_k, ipf_converged
    return Delta, Y_k, E_k


def _fit_arm_blind_nuisance_poisson_glm(
    counts_mat: Any,
    X_nuis: np.ndarray,
    sf_cell: np.ndarray,
    is_sparse_or_ad: bool,
    *,
    group_codes: np.ndarray | None = None,
    n_groups: int = 0,
    ridge: float = 1e-4,
    max_iter: int = 20,
) -> np.ndarray:
    """Strictly arm-blind Poisson IRLS GLM for nuisance-only covariate adjustment (Zero SciPy).

    Fits ``E[Y_{g,i}] = sf_i * exp(X_nuis[i] @ beta_g)`` WITHOUT any treatment/arm indicator.
    Uses exact sufficient-statistic stratum aggregation whenever ``X_nuis`` is constant within
    ``group_codes``, else runs chunked vectorized BLAS-DGEMM IRLS across all genes.
    """
    n_cells, p = X_nuis.shape
    if _is_sparse_like(counts_mat):
        G = int(counts_mat.shape[0])
    else:
        G = int(np.asarray(counts_mat).shape[0])

    # Check if X_nuis is constant within every group -> exact sufficient-statistic compression!
    use_agg = False
    if group_codes is not None and n_groups > 0 and n_groups < n_cells:
        use_agg = True
        X_grp = np.empty((n_groups, p), dtype=np.float64)
        for g_i in range(n_groups):
            cm = group_codes == g_i
            if not np.any(cm):
                use_agg = False
                break
            X_grp[g_i] = X_nuis[cm][0]
            if not np.allclose(X_nuis[cm], X_grp[g_i], rtol=1e-10, atol=1e-12):
                use_agg = False
                break

    def _irls_dense_block(Y_blk: np.ndarray, X_use: np.ndarray, log_off: np.ndarray) -> np.ndarray:
        Gb, Nb = Y_blk.shape
        valid = np.all(np.isfinite(Y_blk) & (Y_blk >= 0.0), axis=1)
        Y_c = np.where(valid[:, None], Y_blk, 0.0)
        y_sum = np.sum(Y_c, axis=1)
        active = valid & (y_sum > 0.0)
        beta_out = np.zeros((Gb, p), dtype=np.float64)
        if not np.any(active):
            return beta_out

        Ya = Y_c[active]
        Ga = Ya.shape[0]
        sum_exp_off = max(float(np.sum(np.exp(log_off))), 1e-30)
        beta = np.zeros((Ga, p), dtype=np.float64)
        beta[:, 0] = np.log(np.maximum(np.sum(Ya, axis=1) / sum_exp_off, 1e-12))

        XX = np.ascontiguousarray((X_use[:, :, None] * X_use[:, None, :]).reshape(Nb, p * p), dtype=np.float64)
        pen_diag = np.full(p, float(ridge), dtype=np.float64)
        pen_diag[0] = 1e-10
        pen_eye = np.diag(pen_diag)[None, :, :]
        pen_vec = pen_diag[None, :]

        for _ in range(max_iter):
            eta = np.clip(beta @ X_use.T + log_off[None, :], -20.0, 20.0)
            mu = np.exp(eta)
            grad = (Ya - mu) @ X_use - pen_vec * beta
            H = (mu @ XX).reshape(Ga, p, p) + pen_eye
            try:
                step = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                step = np.zeros_like(beta)
                for gi in range(Ga):
                    try:
                        step[gi] = np.linalg.solve(H[gi] + 1e-6 * np.eye(p), grad[gi])
                    except np.linalg.LinAlgError:
                        step[gi] = 0.0
            step = np.where(np.isfinite(step), step, 0.0)
            max_row = np.max(np.abs(step), axis=1)
            scale = np.where(max_row > 2.0, 2.0 / np.maximum(max_row, 1e-30), 1.0)
            step *= scale[:, None]
            beta += step
            if float(np.max(np.abs(step))) <= 1e-7:
                break

        beta_out[active] = beta
        return beta_out

    if use_agg:
        Y_agg = _aggregate_by_group(counts_mat, group_codes, n_groups, is_sparse_or_ad)
        sf_agg = np.zeros(n_groups, dtype=np.float64)
        np.add.at(sf_agg, group_codes, np.maximum(sf_cell, 1e-12))
        log_off_g = np.log(np.maximum(sf_agg, 1e-12))
        log_off_g -= float(np.mean(log_off_g))
        return _irls_dense_block(Y_agg, X_grp, log_off_g)

    log_off = np.log(np.maximum(sf_cell, 1e-12))
    log_off -= float(np.mean(log_off))
    if not (is_sparse_or_ad and _is_sparse_like(counts_mat)):
        return _irls_dense_block(np.asarray(counts_mat, dtype=np.float64), X_nuis, log_off)

    # Chunked CSR -> dense conversion (bounds peak memory for large sparse matrices)
    c_csr = counts_mat.tocsr()
    beta_all = np.zeros((G, p), dtype=np.float64)
    chunk_g = max(1, min(256, int(16_000_000 // max(n_cells, 1))))
    for g0 in range(0, G, chunk_g):
        g1 = min(G, g0 + chunk_g)
        Y_blk = np.asarray(c_csr[g0:g1, :].toarray(), dtype=np.float64)
        beta_all[g0:g1] = _irls_dense_block(Y_blk, X_nuis, log_off)
    return beta_all


def _build_log2_cp10k_profiles(Y_agg: np.ndarray, valid_rows: np.ndarray) -> np.ndarray:
    """Normalize aggregated (G, M_pb) pseudobulk counts via dispersion_unbiased_size_factors -> log2(CP10K+1)."""
    G, M_pb = Y_agg.shape
    Y_safe = np.where(valid_rows[:, None], Y_agg, 0.0)
    if M_pb >= 4 and int(np.sum(valid_rows)) >= 30:
        sf = dispersion_unbiased_size_factors(Y_safe[valid_rows])
    else:
        sf = (
            library_size_factors(Y_safe[valid_rows])
            if np.any(valid_rows)
            else np.ones(M_pb, dtype=np.float64)
        )
    libs = np.sum(Y_safe, axis=0)
    pos_libs = libs[libs > 0.0]
    med_lib = float(np.median(pos_libs)) if pos_libs.size > 0 else 1e4
    scale_to_cp10k = 1e4 / max(med_lib, 1.0)
    R_mat = (Y_safe / np.maximum(sf[None, :], 1e-12)) * scale_to_cp10k
    L_mat = np.log2(np.maximum(R_mat, 0.0) + 1.0)
    if np.any(~valid_rows):
        L_mat[~valid_rows, :] = np.nan
    return L_mat


def _compute_perturb_spa(
    signed_scores: np.ndarray,
    prec_mat: np.ndarray,
    v_post: np.ndarray,
    df_post: np.ndarray,
    testable: np.ndarray,
    unit_ids: Sequence[str],
    feat_ids: Sequence[str],
) -> np.ndarray:
    """Dispatch el_spa_cr2 when available, else exact Lugannani-Rice spa_signflip_cr2."""
    G = signed_scores.shape[1]
    out = np.full(G, np.nan, dtype=np.float64)
    if not np.any(testable):
        return out
    t_idx = np.flatnonzero(testable)
    ev_signed = DonorEvidence(
        donor_ids=unit_ids,
        orth_scores=signed_scores[:, t_idx],
        feature_ids=[feat_ids[int(g)] for g in t_idx],
        precision_d=prec_mat[:, t_idx],
        design_type="cr2",
        modality="perturb_seq",
    )
    try:
        from ..exact_inference import el_spa_cr2  # type: ignore[attr-defined]
    except ImportError:
        el_spa_cr2 = None

    if el_spa_cr2 is not None:
        res_spa = el_spa_cr2(
            ev_signed,
            v_post=v_post[t_idx],
            df_post=df_post[t_idx],
        )
        key = "p_el_spa" if "p_el_spa" in res_spa else "p_spa"
        out[t_idx] = np.asarray(res_spa[key], dtype=np.float64)
    else:
        res_spa = spa_signflip_cr2(ev_signed)
        out[t_idx] = np.asarray(res_spa["p_spa"], dtype=np.float64)
    return out


def run_perturb_v4_cr2(
    counts: Any,
    guide_ids: Any,
    target_mask: Any,
    control_mask: Any,
    *,
    donor_ids: Any | None = None,
    gene_ids: Sequence[Any] | None = None,
    covariates: np.ndarray | None = None,
    robust_guides: str = "tukey",
    c_tukey: float = 4.685,
    c_huber_guide: float = 2.0,
    gamma_scale: float = 0.0,
    c_huber: float = 1.8,
    eb_mode: str = "upward_safe",
    mode: str = "auto",
    n_threads: int = 0,
    allow_underdispersion: bool = False,
    norm_method: str = "unbiased",
    eb_small_n_threshold: float = 30.0,
    alpha: float = 0.05,
    max_perms: int = 131072,
    seed: int = 0,
    compute_exact_perm: bool = True,
    effect_threshold: float = 0.25,
    logo_collapse_frac: float = 0.25,
) -> dict[str, Any]:
    """Spec 07.5 Hierarchical Guide-Clustered Causal Perturb-seq CR2 (Zero SciPy).

    Implements QuickMAFFS v4.0 Spec 07.5:
      1. Exhaustive bipartite ``(guide, donor)`` identifiability classification into
         ``"within_donor_guide"`` (donor fixed effects in ``Q_0`` + exact ``D x D``
         Schur-complement two-way guide + donor WLS) vs ``"donor_nested"`` (biological
         donor is the experimental unit; donor fixed effects excluded from ``Q_0``).
      2. Exact ``<= min(0.45, 2.0 / K_A)`` arm-share simplex cap (``0.75`` for ``K_A = 2``)
         preserving the ``ceil(K_A / 2)`` breakdown point under extreme cell-count skews.
      3. Control-anchored upward-safe Smyth EB scale ``sigma_{C,g}`` + symmetric both-arms
         Tukey biweight (``c=4.685``, ``k2/k1^2 = 1.0526``) or Huber (``c=2.0``, ``1.0104``)
         M-estimation with Street-Carroll-Ruppert variance floor (engaging strictly for
         ``K_T >= 3`` per Proposition 07.5.1; unweighted CR2 for ``K_T = 2``).
      4. Vectorized leave-one-guide-out (LOGO) consensus guard & automated off-target sgRNA
         flagging (``off_target_outlier_flag``, ``rogue_guide_mask``, ``guide_weights``).
      5. Strictly ``S_K``-equivariant ``DonorEvidence`` tensor (``design_type="two_arm"``),
         exact finite-sample two-arm permutation ``exact_perm_2arm_cr2``, SPA companion
         ``p_spa``, and Layer 2 ``generate_perturb_feature_receipt`` replay.
    """
    if mode not in ("auto", "cell_csr", "pseudobulk"):
        raise ValueError(f"mode must be 'auto', 'cell_csr', or 'pseudobulk', got {mode!r}.")
    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    rg_mode = str(robust_guides).strip().lower()
    if rg_mode not in _VALID_ROBUST_GUIDES:
        raise ValueError(f"robust_guides must be one of {_VALID_ROBUST_GUIDES}, got {robust_guides!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(
            f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}."
        )
    allow_underdispersion = bool(allow_underdispersion)
    _validate_fit_params(c_huber=c_huber, max_iter=25, n_threads=n_threads)

    for nm, val, lo in (
        ("gamma_scale", gamma_scale, 0.0),
        ("c_tukey", c_tukey, 1.0),
        ("c_huber_guide", c_huber_guide, 0.5),
        ("effect_threshold", effect_threshold, 0.0),
        ("logo_collapse_frac", logo_collapse_frac, 0.0),
    ):
        if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)) or float(val) < lo:
            raise ValueError(f"{nm} must be a finite float >= {lo}, got {val!r}.")
    if isinstance(alpha, (bool, np.bool_)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")

    gamma_scale_f = float(gamma_scale)
    c_tukey_f = float(c_tukey)
    c_huber_g_f = float(c_huber_guide)
    alpha_f = float(alpha)

    G, N, is_sparse_or_ad = _extract_shape(counts)
    if N < 2:
        raise ValueError(f"run_perturb_v4_cr2 requires at least 2 cells, got N={N}.")

    if _is_anndata_like(counts):
        if isinstance(guide_ids, str):
            guide_ids = counts.obs[guide_ids]
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]
        if gene_ids is None and hasattr(counts, "var_names"):
            gene_ids = list(counts.var_names)

    if gene_ids is not None:
        feat_ids = tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
        if len(feat_ids) != G:
            raise ValueError(f"gene_ids length ({len(feat_ids)}) must match G={G} genes.")
        if len(set(feat_ids)) != G:
            raise ValueError("gene_ids must contain unique identifiers.")
    else:
        feat_ids = tuple(f"gene_{g}" for g in range(G))

    t_mask = _validate_bool_mask(target_mask, "target_mask", N)
    c_mask = _validate_bool_mask(control_mask, "control_mask", N)
    if np.any(t_mask & c_mask):
        raise ValueError("target_mask and control_mask must be disjoint.")
    if not np.any(t_mask) or not np.any(c_mask):
        raise ValueError("Both target_mask and control_mask must contain at least 1 cell.")

    guide_levels, guide_codes_all = factor_ids(guide_ids, "guide_ids")
    if len(guide_codes_all) != N:
        raise ValueError(f"guide_ids length ({len(guide_codes_all)}) must match N={N} cells.")

    donor_levels_all: list[Any] | None = None
    donor_codes_all: np.ndarray | None = None
    if donor_ids is not None:
        donor_levels_all, donor_codes_all = factor_ids(donor_ids, "donor_ids")
        if len(donor_codes_all) != N:
            raise ValueError(f"donor_ids length ({len(donor_codes_all)}) must match N={N} cells.")

    keep_mask = t_mask | c_mask
    col_idx = np.flatnonzero(keep_mask)
    n_sub = int(col_idx.size)
    is_target = t_mask[col_idx]
    g_sub = guide_codes_all[col_idx]

    target_guide_codes = np.unique(g_sub[is_target])
    control_guide_codes = np.unique(g_sub[~is_target])
    overlap = np.intersect1d(target_guide_codes, control_guide_codes)
    if overlap.size > 0:
        overlap_names = [guide_levels[int(k)] for k in overlap[:5]]
        raise ValueError(
            f"Guide(s) appear in both target_mask and control_mask: {overlap_names}. "
            "Target and control guides must be disjoint."
        )

    n_target_guides_raw = int(target_guide_codes.size)
    n_control_guides_raw = int(control_guide_codes.size)
    guide_order = np.concatenate([target_guide_codes, control_guide_codes])
    remap_g = np.full(len(guide_levels), -1, dtype=np.int64)
    remap_g[guide_order] = np.arange(guide_order.size, dtype=np.int64)
    g_ordered = remap_g[g_sub]  # 0..K_t_raw-1 target, K_t_raw..K_tot_raw-1 control

    # Drop empty donors outside keep_mask so D >= 1 counts non-empty donors
    if donor_codes_all is not None and donor_levels_all is not None:
        uniq_d_codes, d_sub = np.unique(donor_codes_all[col_idx], return_inverse=True)
        n_donors = int(uniq_d_codes.size)
        donor_names_sub = [str(donor_levels_all[int(c)]) for c in uniq_d_codes]
        donor_has_t = np.array([bool(np.any(is_target[d_sub == d])) for d in range(n_donors)], dtype=bool)
        donor_has_c = np.array([bool(np.any(~is_target[d_sub == d])) for d in range(n_donors)], dtype=bool)
        any_mixed_donor = (n_donors == 1) or bool(np.any(donor_has_t & donor_has_c))
    else:
        d_sub = np.zeros(n_sub, dtype=np.int64)
        n_donors = 1
        donor_names_sub = ["donor_0"]
        donor_has_t = np.array([True], dtype=bool)
        donor_has_c = np.array([True], dtype=bool)
        any_mixed_donor = True

    Z_cov = _coerce_covariates(covariates, N, col_idx=col_idx)
    counts_sub = _subset_counts(counts, col_idx, is_sparse_or_ad)

    # Exhaustive mutually exclusive identifiability classification (Spec 07.5.2 §1)
    if any_mixed_donor:
        regime = "within_donor_guide"
        # Identify active within-donor connected components (components containing BOTH T and C guides)
        gd_key = g_ordered * n_donors + d_sub
        uniq_gd, gd_inv, gd_counts = np.unique(gd_key, return_inverse=True, return_counts=True)
        pair_g_all = uniq_gd // n_donors
        pair_d_all = uniq_gd % n_donors
        comps_all, _ = _find_bipartite_components(pair_g_all, pair_d_all, int(guide_order.size), n_donors)

        active_g_set: set[int] = set()
        active_d_set: set[int] = set()
        for cg, cd in comps_all:
            has_t_c = any(gi < n_target_guides_raw for gi in cg)
            has_c_c = any(gi >= n_target_guides_raw for gi in cg)
            if has_t_c and has_c_c:
                active_g_set.update(cg)
                active_d_set.update(cd)

        act_t_guides = sorted(gi for gi in active_g_set if gi < n_target_guides_raw)
        act_c_guides = sorted(gi for gi in active_g_set if gi >= n_target_guides_raw)
        act_guides = act_t_guides + act_c_guides
        act_donors = sorted(active_d_set)

        K_T = len(act_t_guides)
        K_C = len(act_c_guides)
        K_tot = K_T + K_C
        unit_ids = tuple(str(guide_levels[int(guide_order[gi])]) for gi in act_guides)
        target_unit_ids = unit_ids[:K_T]
        control_unit_ids = unit_ids[K_T:]
        cluster_unit = "guide_with_donor_block" if n_donors >= 2 else "guide"

        # Donor fixed effects in Q_0 for GLM (automatically projects any uncrossed single-arm donor to 0)
        donor_dummies: np.ndarray | None = None
        if n_donors >= 2:
            donor_dummies = np.zeros((n_sub, n_donors - 1), dtype=np.float64)
            for d_i in range(1, n_donors):
                donor_dummies[:, d_i - 1] = (d_sub == d_i).astype(np.float64)

        cl_ids = g_ordered.copy()
        n_clusters_glm = int(guide_order.size)
    else:
        regime = "donor_nested"
        # Every donor is strictly single-arm: donor fixed effects are collinear with arm and MUST NOT enter Q_0!
        t_donors = [d for d in range(n_donors) if bool(donor_has_t[d])]
        c_donors = [d for d in range(n_donors) if bool(donor_has_c[d])]
        d_order = t_donors + c_donors
        remap_d = np.full(n_donors, -1, dtype=np.int64)
        for new_i, old_d in enumerate(d_order):
            remap_d[old_d] = new_i
        d_ordered = remap_d[d_sub]

        K_T = len(t_donors)
        K_C = len(c_donors)
        K_tot = K_T + K_C
        unit_ids = tuple(donor_names_sub[d] for d in d_order)
        target_unit_ids = unit_ids[:K_T]
        control_unit_ids = unit_ids[K_T:]
        cluster_unit = "donor"
        donor_dummies = None
        cl_ids = d_ordered.copy()
        n_clusters_glm = K_tot

    # Verify contrast estimability against nuisance Q_0 before fitting
    nuis_blocks: list[np.ndarray] = []
    if donor_dummies is not None:
        nuis_blocks.append(donor_dummies)
    if Z_cov is not None:
        nuis_blocks.append(Z_cov)

    ones_sub = np.ones((n_sub, 1), dtype=np.float64)
    N_full = np.hstack([ones_sub] + nuis_blocks) if nuis_blocks else ones_sub
    Q_nuis = _orthonormal_basis_cols(N_full)
    t_vec = is_target.astype(np.float64)
    t_res = t_vec - Q_nuis @ (Q_nuis.T @ t_vec)
    if float(np.linalg.norm(t_res)) <= 1e-8 * float(np.linalg.norm(t_vec - float(np.mean(t_vec)))):
        raise ValueError(
            "Target perturbation contrast is collinear with supplied covariates/donor design (not estimable)."
        )

    # Keep donor fixed-effect block Q_don and residualized user covariate block Q_z separate
    # so cell-level GLM covariate effects can be exact-subtracted from pseudobulk unit profiles.
    r_don = 0
    r_z = 0
    extra_cols: list[np.ndarray] = []
    Q_don = np.zeros((n_sub, 0), dtype=np.float64)
    if donor_dummies is not None:
        D_c = donor_dummies - np.mean(donor_dummies, axis=0, keepdims=True)
        Q_don = _orthonormal_basis_cols(D_c)
        r_don = int(Q_don.shape[1])
        if r_don > 0:
            extra_cols.append(Q_don * math.sqrt(float(n_sub)))
    if Z_cov is not None:
        Z_c = Z_cov - np.mean(Z_cov, axis=0, keepdims=True)
        if r_don > 0:
            Z_c = Z_c - Q_don @ (Q_don.T @ Z_c)
        Q_z = _orthonormal_basis_cols(Z_c)
        r_z = int(Q_z.shape[1])
        if r_z > 0:
            extra_cols.append(Q_z * math.sqrt(float(n_sub)))
    X = (
        np.column_stack([ones_sub, t_vec] + extra_cols)
        if extra_cols
        else np.column_stack([ones_sub, t_vec])
    )
    z_col_slice = slice(2 + r_don, 2 + r_don + r_z)
    contrast = np.zeros(X.shape[1], dtype=np.float64)
    contrast[1] = 1.0
    groups_arm = is_target.astype(np.int32)

    replicated = (K_T >= 2) and (K_C >= 2)
    unreplicated_warning = not replicated

    if not replicated:
        warnings.warn(
            f"Unreplicated CRISPR perturbation ({regime}): K_T={K_T}, K_C={K_C} "
            "(require >= 2 independent units per arm). "
            "Neutralizing statistical inference (p=1.0, testable=False).",
            UserWarning,
            stacklevel=2,
        )
        Y_g_raw = _aggregate_by_group(counts_sub, g_ordered, int(guide_order.size), is_sparse_or_ad)
        valid_rows = np.all(np.isfinite(Y_g_raw) & (Y_g_raw >= 0.0), axis=1)
        L_raw = _build_log2_cp10k_profiles(Y_g_raw, valid_rows)
        raw_lfc = (
            np.mean(L_raw[:, :n_target_guides_raw], axis=1)
            - np.mean(L_raw[:, n_target_guides_raw:], axis=1)
        )
        if regime == "within_donor_guide":
            g_counts_all = np.bincount(g_ordered, minlength=int(guide_order.size)).astype(np.int64)
            unrep_unit_cells = np.array([g_counts_all[gi] for gi in act_guides], dtype=np.int64)
        else:
            unrep_unit_cells = np.bincount(cl_ids, minlength=K_tot).astype(np.int64)
        res_n = _neutralize_result(G, valid_rows, lfc_est=raw_lfc)
        nan_g = np.full(G, np.nan, dtype=np.float64)
        return {
            **res_n,
            "gene_ids": feat_ids,
            "regime": regime,
            "cluster_unit": cluster_unit,
            "robust_guides": rg_mode,
            "m_estimation_engaged": False,
            "n_target_units": K_T,
            "n_control_units": K_C,
            "n_target_guides": n_target_guides_raw,
            "n_control_guides": n_control_guides_raw,
            "n_donors": n_donors,
            "n_target_cells": int(np.sum(is_target)),
            "n_control_cells": int(n_sub - int(np.sum(is_target))),
            "unit_ids": unit_ids,
            "target_units": target_unit_ids,
            "control_units": control_unit_ids,
            "arm_labels": np.array([1] * K_T + [0] * K_C, dtype=np.int8),
            "unit_n_cells": unrep_unit_cells,
            "unit_weights": np.zeros(K_tot, dtype=np.float64),
            "unit_profiles": np.full((K_tot, G), np.nan, dtype=np.float64),
            "unit_profiles_perm": np.full((K_tot, G), np.nan, dtype=np.float64),
            "signed_scores": np.full((K_tot, G), np.nan, dtype=np.float64),
            "guide_weights": np.full((G, K_tot), np.nan, dtype=np.float64),
            "sigma_c": nan_g.copy(),
            "d0_c": 0.0,
            "s0_c_sq": math.nan,
            "phi0_c": math.nan,
            "lfc_ratio_log2": res_n["lfc_log2"].copy(),
            "t_stat": np.where(valid_rows, 0.0, np.nan),
            "p_exact": res_n["p_comp"].copy(),
            "p_mid": res_n["p_comp"].copy(),
            "q_exact": res_n["p_comp"].copy(),
            "p_spa": res_n["p_comp"].copy(),
            "lfc_base_log2": res_n["lfc_log2"].copy(),
            "p_base_comp": res_n["p_comp"].copy(),
            "guide_concordance": np.where(valid_rows, 0.0, np.nan),
            "logo_min_lfc_log2": np.where(valid_rows, 0.0, np.nan),
            "logo_m_lfc_log2": np.full((G, K_T), np.nan, dtype=np.float64),
            "per_guide_lfc_log2": np.full((G, K_T), np.nan, dtype=np.float64),
            "off_target_outlier_flag": np.zeros(G, dtype=bool),
            "rogue_guide_mask": np.zeros((G, K_T), dtype=bool),
            "reverted_to_huber_target": np.zeros(G, dtype=bool),
            "reverted_to_huber_control": np.zeros(G, dtype=bool),
            "burst_guide_mask": np.zeros((G, K_tot), dtype=bool),
            "perm_eligible": np.zeros(G, dtype=bool),
            "replicated": False,
            "unreplicated_warning": True,
            "mode_selected": "neutralized_unreplicated",
            "gamma_scale": gamma_scale_f,
            "alpha": alpha_f,
            "evidence": None,
        }

    # 1. Fit base cell-CSR / Huber-NB CR2 GLM adjusting for Q_0 (tolerance-safe cluster-constancy check)
    cluster_const = True
    for cl_id in range(n_clusters_glm):
        cm = cl_ids == cl_id
        if np.any(cm) and not np.allclose(X[cm], X[cm][0], rtol=1e-10, atol=1e-12):
            cluster_const = False
            break

    if mode == "pseudobulk" and not cluster_const:
        raise ValueError(
            "mode='pseudobulk' requires all covariates (including donor blocks) to be constant "
            "within each cluster; use mode='cell_csr' or mode='auto'."
        )

    if is_sparse_or_ad:
        from .singlecell import fit_singlecell_cr2

        res_base = fit_singlecell_cr2(
            counts_sub,
            X,
            contrast,
            clusters=cl_ids,
            groups=groups_arm,
            mode=mode,
            gamma_scale=gamma_scale_f,
            c_huber=c_huber,
            eb_small_n_threshold=eb_small_n_threshold,
            n_threads=n_threads,
            min_cells_pseudobulk=1,
            norm_method=norm_method,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
        )
        mode_selected = str(res_base.get("mode_selected", "cell_csr"))
    else:
        use_pb = (mode == "pseudobulk") or (mode == "auto" and n_clusters_glm >= 12 and cluster_const)
        if use_pb:
            Y_pb = _aggregate_by_group(counts_sub, cl_ids, n_clusters_glm, is_sparse_or_ad=False)
            X_pb = np.empty((n_clusters_glm, X.shape[1]), dtype=np.float64)
            grp_pb = np.empty(n_clusters_glm, dtype=np.int32)
            for cl_id in range(n_clusters_glm):
                cm = cl_ids == cl_id
                X_pb[cl_id] = X[cm][0]
                grp_pb[cl_id] = int(groups_arm[cm][0])
            res_base = run_de(
                Y_pb,
                X_pb,
                contrast,
                groups=grp_pb,
                clusters=None,
                norm_method=norm_method,
                c_huber=c_huber,
                gamma_scale=gamma_scale_f,
                eb_small_n_threshold=eb_small_n_threshold,
                n_threads=n_threads,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                check_latent_clusters=False,
            )
            mode_selected = "pseudobulk"
        else:
            res_base = run_de(
                counts_sub,
                X,
                contrast,
                groups=groups_arm,
                clusters=cl_ids,
                norm_method=norm_method,
                c_huber=c_huber,
                gamma_scale=gamma_scale_f,
                eb_small_n_threshold=eb_small_n_threshold,
                n_threads=n_threads,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                check_latent_clusters=False,
            )
            mode_selected = "dense_cr2"

    testable_base = np.asarray(res_base["fit"]["testable"], dtype=bool)
    df_cr2_base = np.asarray(res_base["df_eff"], dtype=np.float64)
    lfc_base = np.asarray(res_base["lfc_log2"], dtype=np.float64)
    se_comp_base = np.asarray(res_base["se_comp_log2"], dtype=np.float64)
    se_tot_base = np.asarray(res_base["se_total_log2"], dtype=np.float64)
    p_comp_base = np.asarray(res_base["p_comp"], dtype=np.float64)
    p_scale_base = np.asarray(res_base["p_scale"], dtype=np.float64)

    # Strictly arm-blind cell library sizes & size factors for nuisance-only covariate model (zero arm leakage!)
    def _exact_pseudobulk_cov_offset_log2(
        beta_ln: np.ndarray,
        Xz_cells: np.ndarray,
        grp_codes: np.ndarray,
        n_grps: int,
        cell_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact depth-weighted log2(sum_{i in p} w_i exp(Xz_i @ beta_g) / sum_{i in p} w_i) offset."""
        inv_ln2 = 1.0 / math.log(2.0)
        out_off = np.zeros((beta_ln.shape[0], n_grps), dtype=np.float64)
        for p_i in range(n_grps):
            idx_p = np.flatnonzero(grp_codes == p_i)
            if idx_p.size == 0:
                continue
            eta_p = beta_ln @ Xz_cells[idx_p].T  # (G, n_p)
            m_max = np.max(eta_p, axis=1, keepdims=True)
            if cell_weights is not None:
                wp = np.maximum(cell_weights[idx_p], 1e-12)
                wp_sum = float(np.sum(wp))
                lme = m_max[:, 0] + np.log(np.maximum((np.exp(eta_p - m_max) @ wp) / wp_sum, 1e-300))
            else:
                lme = m_max[:, 0] + np.log(np.mean(np.exp(eta_p - m_max), axis=1))
            out_off[:, p_i] = lme * inv_ln2
        return out_off

    cell_libs_sub: np.ndarray | None = None
    sf_cell_sub: np.ndarray | None = None
    if r_z > 0:
        if is_sparse_or_ad and _is_sparse_like(counts_sub):
            c_sub_csr = counts_sub.tocsr()
            if hasattr(c_sub_csr, "sum_duplicates"):
                c_sub_csr = c_sub_csr.copy()
                c_sub_csr.sum_duplicates()
            # Exclude any row containing non-finite or negative entries (matches dense vr_tmp identically!)
            d_raw = np.asarray(c_sub_csr.data, dtype=np.float64)
            indptr_s = np.asarray(c_sub_csr.indptr, dtype=np.int64)
            idx_s = np.asarray(c_sub_csr.indices, dtype=np.int64)
            bad_val = (~np.isfinite(d_raw)) | (d_raw < 0.0)
            vr_csr = np.ones(G, dtype=bool)
            if np.any(bad_val):
                bad_pos = np.flatnonzero(bad_val)
                bad_rows = np.searchsorted(indptr_s[1:], bad_pos, side="right")
                vr_csr[bad_rows] = False
                row_of_nnz = np.repeat(np.arange(G, dtype=np.int64), np.diff(indptr_s))
                keep_nnz = vr_csr[row_of_nnz]
                d_clean = d_raw[keep_nnz]
                idx_clean = idx_s[keep_nnz]
            else:
                d_clean = d_raw
                idx_clean = idx_s
            cell_libs_sub = np.bincount(idx_clean, weights=d_clean, minlength=n_sub)
            cell_libs_sub = np.maximum(cell_libs_sub, 1.0)
            sf_cell_sub = cell_libs_sub.copy()
            # Dense-storage parity for unbiased cell size factors on moderate-sized sparse matrices
            if norm_method == "unbiased" and int(np.sum(vr_csr)) >= 30 and n_sub >= 4 and (int(np.sum(vr_csr)) * n_sub <= 2_000_000):
                Y_vr_dense = np.asarray(c_sub_csr[np.flatnonzero(vr_csr), :].toarray(), dtype=np.float64)
                sf_try = dispersion_unbiased_size_factors(Y_vr_dense)
                if np.all(np.isfinite(sf_try)) and np.all(sf_try > 0.0):
                    sf_cell_sub = sf_try
        else:
            Y_tmp = np.asarray(counts_sub, dtype=np.float64)
            vr_tmp = np.all(np.isfinite(Y_tmp) & (Y_tmp >= 0.0), axis=1)
            Y_tmp_clean = np.where(vr_tmp[:, None], Y_tmp, 0.0)
            cell_libs_sub = np.maximum(np.sum(Y_tmp_clean, axis=0), 1.0)
            sf_cell_sub = cell_libs_sub.copy()
            if norm_method == "unbiased" and int(np.sum(vr_tmp)) >= 30 and n_sub >= 4:
                sf_try = dispersion_unbiased_size_factors(Y_tmp_clean[vr_tmp])
                if np.all(np.isfinite(sf_try)) and np.all(sf_try > 0.0):
                    sf_cell_sub = sf_try

    # 2. Extract exact zero-Jensen-bias arm-blind 2-way Poisson IPF linear profiles Delta (G, K_tot)
    #    in canonical arm-blind unit order (0-ulp S_K-equivariant!), plus cell-level variance V_cell_k
    #    and sum-of-squares S2_k for burst-cell concentration safety.
    if regime == "within_donor_guide":
        # Canonical arm-blind ordering of active guides by original guide_codes index
        orig_act_g = np.array([int(guide_order[gi]) for gi in act_guides], dtype=np.int64)
        canon_perm = np.argsort(orig_act_g, kind="mergesort")
        inv_canon = np.argsort(canon_perm, kind="mergesort")
        act_guides_canon = [act_guides[int(ci)] for ci in canon_perm]

        g_to_canon = np.full(int(guide_order.size), -1, dtype=np.int64)
        for new_c, old_g in enumerate(act_guides_canon):
            g_to_canon[old_g] = new_c
        d_to_act = np.full(n_donors, -1, dtype=np.int64)
        for new_d, old_d in enumerate(act_donors):
            d_to_act[old_d] = new_d

        D_act = len(act_donors)
        g_act_cell = g_to_canon[g_ordered]
        d_act_cell = d_to_act[d_sub]
        in_act_cell = (g_act_cell >= 0) & (d_act_cell >= 0)
        act_cell_idx = np.flatnonzero(in_act_cell)
        g_ac = g_act_cell[act_cell_idx]
        d_ac = d_act_cell[act_cell_idx]

        gd_code_cell = g_ac * D_act + d_ac
        uniq_gd_act, gd_codes_act, pair_w = np.unique(
            gd_code_cell, return_inverse=True, return_counts=True
        )
        pair_g = uniq_gd_act // D_act
        pair_d = uniq_gd_act % D_act
        M_gd = int(uniq_gd_act.size)

        counts_act = (
            counts_sub
            if act_cell_idx.size == n_sub
            else _subset_counts(counts_sub, act_cell_idx, is_sparse_or_ad)
        )
        Y_gd, S2_gd = _aggregate_sum_and_ss_by_group(counts_act, gd_codes_act, M_gd, is_sparse_or_ad)
        valid_rows = np.all(np.isfinite(Y_gd) & (Y_gd >= 0.0), axis=1)
        Y_gd_safe = np.where(valid_rows[:, None], Y_gd, 0.0)
        S2_gd_safe = np.where(valid_rows[:, None], S2_gd, 0.0)

        L_gd = _reliability_shrunk_exposure(Y_gd_safe, valid_rows, pair_w)
        if r_z > 0 and Z_cov is not None and sf_cell_sub is not None and cell_libs_sub is not None:
            # Strictly arm-blind nuisance-only Poisson GLM (intercept + donor blocks + user covariates Z, NO arm A!)
            n_ac = int(act_cell_idx.size)
            nuis_cols_ac: list[np.ndarray] = [np.ones((n_ac, 1), dtype=np.float64)]
            Q_don_ac = np.zeros((n_ac, 0), dtype=np.float64)
            if D_act >= 2:
                dd_ac = np.zeros((n_ac, D_act - 1), dtype=np.float64)
                for di in range(1, D_act):
                    dd_ac[:, di - 1] = (d_ac == di).astype(np.float64)
                dd_ac -= np.mean(dd_ac, axis=0, keepdims=True)
                Q_don_ac = _orthonormal_basis_cols(dd_ac)
                if Q_don_ac.shape[1] > 0:
                    nuis_cols_ac.append(Q_don_ac * math.sqrt(float(n_ac)))
            Z_ac = Z_cov[act_cell_idx] - np.mean(Z_cov[act_cell_idx], axis=0, keepdims=True)
            if Q_don_ac.shape[1] > 0:
                Z_ac = Z_ac - Q_don_ac @ (Q_don_ac.T @ Z_ac)
            Q_z_ac = _orthonormal_basis_cols(Z_ac)
            r_z_ac = int(Q_z_ac.shape[1])
            if r_z_ac > 0:
                X_z_ac = Q_z_ac * math.sqrt(float(n_ac))
                nuis_cols_ac.append(X_z_ac)
                X_nuis_ac = np.hstack(nuis_cols_ac)
                beta_nuis = _fit_arm_blind_nuisance_poisson_glm(
                    counts_act,
                    X_nuis_ac,
                    sf_cell_sub[act_cell_idx],
                    is_sparse_or_ad,
                    group_codes=gd_codes_act,
                    n_groups=M_gd,
                )
                beta_z_blind = beta_nuis[:, X_nuis_ac.shape[1] - r_z_ac :]
                lme_log2 = _exact_pseudobulk_cov_offset_log2(
                    beta_z_blind,
                    X_z_ac,
                    gd_codes_act,
                    M_gd,
                    cell_weights=sf_cell_sub[act_cell_idx],
                )
                lme_ln = lme_log2 * math.log(2.0)
                lme_c = lme_ln - np.median(lme_ln, axis=1, keepdims=True)
                L_eff_gd: np.ndarray = L_gd[None, :] * np.exp(np.clip(lme_c, -20.0, 20.0))
            else:
                L_eff_gd = L_gd
        else:
            L_eff_gd = L_gd

        comps_act, _ = _find_bipartite_components(pair_g, pair_d, K_tot, D_act)
        Delta_canon, Y_k_canon, E_k_canon, ipf_converged = _ipf_linear_guide_profiles(
            Y_gd_safe,
            L_eff_gd,
            pair_g,
            pair_d,
            K_tot,
            D_act,
            comps_act,
            return_converged=True,
        )

        # Within-(guide, donor) Huber-White cell variance & sum-of-squares summed per guide
        nw_f = pair_w.astype(np.float64)
        V_gd = np.where(
            nw_f[None, :] > 1.0,
            (nw_f[None, :] / np.maximum(nw_f[None, :] - 1.0, 1.0))
            * np.maximum(S2_gd_safe - (Y_gd_safe * Y_gd_safe) / np.maximum(nw_f[None, :], 1.0), 0.0),
            0.0,
        )
        V_cell_k_canon = np.zeros((G, K_tot), dtype=np.float64)
        np.add.at(V_cell_k_canon.T, pair_g, V_gd.T)
        S2_k_canon = np.zeros((G, K_tot), dtype=np.float64)
        np.add.at(S2_k_canon.T, pair_g, S2_gd_safe.T)

        unit_n_cells_canon = np.zeros(K_tot, dtype=np.int64)
        np.add.at(unit_n_cells_canon, pair_g, pair_w)

        unit_reorder = inv_canon
    else:
        # Canonical arm-blind donor order 0..K_tot-1 (d_sub), then reorder to d_order = t_donors + c_donors
        Y_unit, S2_unit = _aggregate_sum_and_ss_by_group(counts_sub, d_sub, K_tot, is_sparse_or_ad)
        valid_rows = np.all(np.isfinite(Y_unit) & (Y_unit >= 0.0), axis=1)
        Y_u_safe = np.where(valid_rows[:, None], Y_unit, 0.0)
        S2_u_safe = np.where(valid_rows[:, None], S2_unit, 0.0)
        unit_n_cells_canon = np.bincount(d_sub, minlength=K_tot).astype(np.int64)

        L_u = _reliability_shrunk_exposure(Y_u_safe, valid_rows, unit_n_cells_canon)
        if r_z > 0 and Z_cov is not None and sf_cell_sub is not None and cell_libs_sub is not None:
            # Strictly arm-blind nuisance-only Poisson GLM (intercept + user covariates Z, NO arm A!)
            Z_c_bl = Z_cov - np.mean(Z_cov, axis=0, keepdims=True)
            Q_z_bl = _orthonormal_basis_cols(Z_c_bl)
            r_z_bl = int(Q_z_bl.shape[1])
            if r_z_bl > 0:
                X_z_bl = Q_z_bl * math.sqrt(float(n_sub))
                X_nuis_bl = np.column_stack([ones_sub, X_z_bl])
                beta_nuis = _fit_arm_blind_nuisance_poisson_glm(
                    counts_sub,
                    X_nuis_bl,
                    sf_cell_sub,
                    is_sparse_or_ad,
                    group_codes=d_sub,
                    n_groups=K_tot,
                )
                beta_z_blind = beta_nuis[:, 1:]
                lme_log2 = _exact_pseudobulk_cov_offset_log2(
                    beta_z_blind, X_z_bl, d_sub, K_tot, cell_weights=sf_cell_sub
                )
                lme_ln = lme_log2 * math.log(2.0)
                lme_c = lme_ln - np.median(lme_ln, axis=1, keepdims=True)
                L_eff_u: np.ndarray = L_u[None, :] * np.exp(np.clip(lme_c, -20.0, 20.0))
            else:
                L_eff_u = L_u
        else:
            L_eff_u = L_u

        pair_g_u = np.arange(K_tot, dtype=np.int64)
        pair_d_u = np.zeros(K_tot, dtype=np.int64)
        Delta_canon, Y_k_canon, E_k_canon, ipf_converged = _ipf_linear_guide_profiles(
            Y_u_safe,
            L_eff_u,
            pair_g_u,
            pair_d_u,
            K_tot,
            1,
            [(list(range(K_tot)), [0])],
            return_converged=True,
        )
        nu_f = unit_n_cells_canon.astype(np.float64)
        V_cell_k_canon = np.where(
            nu_f[None, :] > 1.0,
            (nu_f[None, :] / np.maximum(nu_f[None, :] - 1.0, 1.0))
            * np.maximum(S2_u_safe - (Y_u_safe * Y_u_safe) / np.maximum(nu_f[None, :], 1.0), 0.0),
            0.0,
        )
        S2_k_canon = S2_u_safe
        unit_reorder = np.asarray(d_order, dtype=np.int64)

    # Strictly arm-blind eligibility mask & 0-ulp S_K-equivariant pooled-MAD permutation profiles
    has_expected = np.all(E_k_canon > 0.0, axis=1)
    Delta_canon_safe = np.where(valid_rows[:, None], Delta_canon, 0.0)
    perm_eligible = valid_rows & has_expected & ipf_converged & np.all(np.isfinite(Delta_canon_safe), axis=1)

    med_pool = np.median(Delta_canon_safe, axis=1)
    mad_pool = 1.4826 * np.median(np.abs(Delta_canon_safe - med_pool[:, None]), axis=1)
    s2_pool = mad_pool * mad_pool
    pos_sp = s2_pool[perm_eligible & (s2_pool > 1e-12)]
    med_sp = max(float(np.median(pos_sp)) if pos_sp.size > 0 else 1e-4, 1e-6)
    if int(np.sum(perm_eligible)) >= 2:
        d0_p, s0_p_sq, _ = _smyth_eb_parameters_pure(
            np.maximum(s2_pool[perm_eligible], 1e-8),
            np.full(int(np.sum(perm_eligible)), float(K_tot - 1), dtype=np.float64),
            prior_lo=1e-6,
            prior_hi=1e4,
        )
    else:
        d0_p, s0_p_sq = 0.0, med_sp
    w_eb_p = float(d0_p) / (float(K_tot - 1) + float(d0_p)) if (float(K_tot - 1) + float(d0_p)) > 0.0 else 0.0
    s2_pool_post = (1.0 - w_eb_p) * s2_pool + w_eb_p * float(s0_p_sq)
    sigma_pool = np.sqrt(np.maximum(np.maximum(s2_pool, s2_pool_post), 1e-8))
    Delta_perm_canon = med_pool[:, None] + np.clip(
        Delta_canon_safe - med_pool[:, None],
        -3.0 * sigma_pool[:, None],
        3.0 * sigma_pool[:, None],
    )

    # Reorder canonical unit arrays into [Target (0..K_T-1), Control (K_T..K_tot-1)] layout
    Delta = Delta_canon[:, unit_reorder]
    Delta_safe = Delta_canon_safe[:, unit_reorder]
    Delta_perm = Delta_perm_canon[:, unit_reorder]
    Y_k = Y_k_canon[:, unit_reorder]
    E_k = E_k_canon[:, unit_reorder]
    V_cell_k = V_cell_k_canon[:, unit_reorder]
    S2_k = S2_k_canon[:, unit_reorder]
    unit_n_cells = unit_n_cells_canon[unit_reorder]

    if np.any(~valid_rows):
        Delta[~valid_rows, :] = np.nan

    # 3. Exact per-arm simplex cap <= min(0.45, 2.0 / K_A) for K_A >= 3 (0.75 for K_A = 2)
    cap_T = min(0.45, 2.0 / float(K_T)) if K_T >= 3 else 0.75
    cap_C = min(0.45, 2.0 / float(K_C)) if K_C >= 3 else 0.75
    p_T = _project_capped_simplex(unit_n_cells[:K_T].astype(np.float64), cap_T)
    p_C = _project_capped_simplex(unit_n_cells[K_T:].astype(np.float64), cap_C)
    omega_T = float(K_T) * p_T  # sum == K_T
    omega_C = float(K_C) * p_C  # sum == K_C
    omega_0 = np.concatenate([omega_T, omega_C])  # sum == K_tot

    # Center Delta so weighted control-arm mean is 0 for arm M-estimation
    mu_C_bar = (Delta_safe[:, K_T:] @ omega_C) / float(K_C)
    Delta_c = Delta_safe - mu_C_bar[:, None]

    # 4. Control-anchored upward-safe Smyth EB overdispersion + heteroscedastic per-guide sampling variance
    #    + arm-location-independent cell-concentration / effective expressing-cell burst guard
    inv_ln2 = 1.0 / math.log(2.0)
    inv_ln2_sq = inv_ln2 * inv_ln2
    pseudo_cnt = 0.5
    E_k_p = np.maximum(E_k, 0.0) + pseudo_cnt
    # Exact delta-method Poisson variance of log2((Y_k + 0.5)/(E_k + 0.5))
    v_pois_k = inv_ln2_sq * np.maximum(E_k, 0.1) / (E_k_p * E_k_p)
    # Within-guide burst-cell variance on log2 scale: V_cell_k / (max(Y_k, E_k) + 0.5)^2
    YE_p = np.maximum(np.maximum(Y_k, E_k), 0.0) + pseudo_cnt
    v_cell_k = inv_ln2_sq * V_cell_k / (YE_p * YE_p)

    # Effective expressing-cell count n_eff = (sum y_i)^2 / (sum y_i^2) (arm-location-independent!)
    n_eff_cells = np.where(S2_k > 0.0, (Y_k * Y_k) / np.maximum(S2_k, 1e-30), 0.0)
    burst_guide_mask = (
        valid_rows[:, None]
        & (Y_k >= 5.0)
        & (n_eff_cells < 1.5)
        & (unit_n_cells[None, :] >= 2)
    )
    # Exact leave-one-cell-out nonlinear log2 shift lower bound for single-cell bursts
    y_rest_ub = Y_k * np.maximum(1.0 - 1.0 / np.maximum(n_eff_cells, 1.0), 0.0)
    delta_loco_burst = np.where(
        burst_guide_mask,
        np.log2((np.maximum(Y_k, 0.0) + pseudo_cnt) / (y_rest_ub + pseudo_cnt)),
        0.0,
    )
    v_burst_k = delta_loco_burst * delta_loco_burst

    s2_C = np.sum(omega_C[None, :] * (Delta_c[:, K_T:] ** 2), axis=1) / float(K_C - 1)
    v_pois_C_bar = np.sum(omega_C[None, :] * v_pois_k[:, K_T:], axis=1) / float(K_C)
    eb_elig = perm_eligible & testable_base & np.isfinite(s2_C)
    if int(np.sum(eb_elig)) < 2:
        eb_elig = perm_eligible & np.isfinite(s2_C)

    # Control-arm upward-safe Smyth EB on dimensionless overdispersion ratio r_C = s2_C / v_pois_C_bar
    # (scale-homogeneous across 4 orders of magnitude in scRNA-seq gene depth -> high stable d0_C!)
    r_C = np.maximum(s2_C / np.maximum(v_pois_C_bar, 1e-12), 1e-6)
    pos_r = r_C[eb_elig & (r_C > 1e-6)]
    med_r = max(float(np.median(pos_r)) if pos_r.size > 0 else 1.0, 1.0)
    r_C_eff = np.maximum(r_C, 0.25 * med_r) if K_C <= 3 else r_C.copy()
    if int(np.sum(eb_elig)) >= 2:
        d0_C, phi0_C, _ = _smyth_eb_parameters_pure(
            np.maximum(r_C_eff[eb_elig], 1e-6),
            np.full(int(np.sum(eb_elig)), float(K_C - 1), dtype=np.float64),
            prior_lo=1e-6,
            prior_hi=1e4,
        )
    else:
        d0_C, phi0_C = 0.0, med_r
    w_eb = float(d0_C) / (float(K_C - 1) + float(d0_C)) if (float(K_C - 1) + float(d0_C)) > 0.0 else 0.0
    r_C_post = (1.0 - w_eb) * r_C_eff + w_eb * float(phi0_C)
    phi_eff = np.maximum(np.maximum(r_C_eff, r_C_post), 1.0)
    med_v_pois_C = float(np.median(v_pois_C_bar[eb_elig])) if np.any(eb_elig) else 1e-4
    s0_C_sq = float(phi0_C) * med_v_pois_C
    sigma_C_sq = np.maximum(phi_eff * v_pois_C_bar, 1e-12)
    sigma_C = np.sqrt(sigma_C_sq)
    df_bg = float(K_C - 1) + min(float(d0_C), 20.0)

    # Heteroscedastic per-guide variance: exact overdispersed Poisson scaling + cell burst + LOCO burst guard
    var_k = np.maximum(phi_eff[:, None] * v_pois_k, np.maximum(np.maximum(v_cell_k, v_burst_k), 1e-12))
    sigma_kg = np.sqrt(var_k)

    # 5. Symmetric Both-Arms M-Estimation (strictly for K_T >= 3 per Proposition 07.5.1, per-arm K_A >= 3 Tukey guard)
    m_engaged = (K_T >= 3) and (rg_mode in ("tukey", "huber"))
    delta_T = Delta_c[:, :K_T]
    delta_C = Delta_c[:, K_T:]
    sigma_T = sigma_kg[:, :K_T]
    sigma_C_arm = sigma_kg[:, K_T:]
    burst_T = burst_guide_mask[:, :K_T]
    burst_C = burst_guide_mask[:, K_T:]

    if m_engaged:
        fit_T = _fit_arm_m_estimator(
            delta_T,
            omega_T,
            sigma_T,
            sigma_C_sq,
            kind=rg_mode,
            c_tukey=c_tukey_f,
            c_huber=c_huber_g_f,
            burst_arm=burst_T,
        )
        fit_C = _fit_arm_m_estimator(
            delta_C,
            omega_C,
            sigma_C_arm,
            sigma_C_sq,
            kind=rg_mode if K_C >= 3 else "huber",
            c_tukey=c_tukey_f,
            c_huber=c_huber_g_f,
            burst_arm=burst_C,
        )
        mu_T = fit_T["mu"]
        mu_C = fit_C["mu"]
        Delta_M = mu_T - mu_C

        v_emp_T = fit_T["v_emp"]
        v_emp_C = fit_C["v_emp"]
        v_emp_sum = v_emp_T + v_emp_C
        v_floor = np.maximum(fit_T["v_floor"], fit_T["v_floor_surv"]) + np.maximum(fit_C["v_floor"], fit_C["v_floor_surv"])
        floor_binds = v_emp_sum <= v_floor

        v_comp = np.maximum(v_emp_sum, v_floor)
        v_total = v_comp + (gamma_scale_f * gamma_scale_f)
        se_comp = np.sqrt(np.maximum(v_comp, 1e-30))
        se_total = np.sqrt(np.maximum(v_total, 1e-30))

        ke_T = fit_T["k_eff"]
        ke_C = fit_C["k_eff"]
        df_base_safe = np.where(np.isfinite(df_cr2_base) & (df_cr2_base >= 1.0), df_cr2_base, float(K_T + K_C - 2))
        nu_floor = np.maximum(
            np.minimum(np.minimum(ke_T + ke_C - 2.0, df_base_safe + min(float(d0_C), 10.0)), df_bg),
            1.0,
        )
        ws_den = (v_emp_T * v_emp_T) / float(K_T - 1) + (v_emp_C * v_emp_C) / float(K_C - 1)
        min_df_emp = float(max(1, min(K_T - 1, K_C - 1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            nu_emp_raw = np.where(ws_den > 0.0, (v_emp_sum * v_emp_sum) / ws_den, min_df_emp)
        nu_emp = np.maximum(nu_emp_raw, min_df_emp)
        nu_M = np.where(floor_binds, nu_floor, nu_emp)

        with np.errstate(divide="ignore", invalid="ignore"):
            t_comp = np.where(se_comp > 0.0, Delta_M / se_comp, 0.0)
            t_total = np.where(se_total > 0.0, Delta_M / se_total, 0.0)
        p_comp = np.clip(np.asarray(t_sf_two_sided(t_comp, nu_M), dtype=np.float64), 0.0, 1.0)
        p_scale = (
            np.clip(np.asarray(t_sf_two_sided(t_total, nu_M), dtype=np.float64), 0.0, 1.0)
            if gamma_scale_f > 0.0
            else p_comp.copy()
        )
        w_psi_all = np.hstack([fit_T["w_psi"], fit_C["w_psi"]])
        omega_eff_all = np.hstack([fit_T["omega_eff"], fit_C["omega_eff"]])
        rev_T = fit_T["reverted_to_huber"]
        rev_C = fit_C["reverted_to_huber"] | (K_C < 3 and rg_mode == "tukey")
    else:
        # Proposition 07.5.1: K_T = 2 or robust_guides='none' -> unweighted CR2 (w_psi = 1)
        Delta_M = lfc_base.copy()
        se_comp = se_comp_base.copy()
        se_total = se_tot_base.copy()
        nu_M = df_cr2_base.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            t_comp = np.where(np.isfinite(se_comp) & (se_comp > 0.0), Delta_M / se_comp, np.nan)
        p_comp = p_comp_base.copy()
        p_scale = p_scale_base.copy()
        mu_T = (delta_T @ omega_T) / float(K_T)
        mu_C = (delta_C @ omega_C) / float(K_C)
        w_psi_all = np.ones((G, K_tot), dtype=np.float64)
        omega_eff_all = np.broadcast_to(omega_0[None, :], (G, K_tot)).copy()
        rev_T = np.zeros(G, dtype=bool)
        rev_C = np.zeros(G, dtype=bool)

    # Delta_M is already on the true variance-stabilized log2-fold-change scale
    lfc_ratio_bio = np.where(perm_eligible, Delta_M, np.nan)

    testable = (
        perm_eligible
        & testable_base
        & np.isfinite(Delta_M)
        & np.isfinite(se_comp)
        & (se_comp > 0.0)
        & np.isfinite(p_comp)
    )
    lfc_out = np.where(valid_rows, Delta_M, np.nan)
    se_comp_out = np.where(testable, se_comp, np.nan)
    se_total_out = np.where(testable, se_total, np.nan)
    t_out = np.where(testable, t_comp, np.nan)
    df_out = np.where(testable, nu_M, np.nan)
    p_comp_out = np.where(testable, p_comp, np.nan)
    p_scale_out = np.where(testable, p_scale, np.nan)
    q_comp_out = bh_adjust(p_comp_out)
    q_scale_out = bh_adjust(p_scale_out) if gamma_scale_f > 0.0 else q_comp_out.copy()

    # 6. Vectorized Leave-One-Guide-Out (LOGO) Influence & Automated Off-Target Flagging
    logo_m = np.full((G, K_T), np.nan, dtype=np.float64)
    raw_sum_T = np.sum(delta_T, axis=1, keepdims=True)
    raw_mean_T = raw_sum_T[:, 0] / float(K_T)
    raw_logo = (raw_sum_T - delta_T) / float(K_T - 1)  # (G, K_T)

    if m_engaged:
        for k_drop in range(K_T):
            keep_k = [j for j in range(K_T) if j != k_drop]
            d_sub_k = delta_T[:, keep_k]
            om_sub_k = omega_T[keep_k]
            sig_sub_k = sigma_T[:, keep_k]
            if len(keep_k) >= 3:
                fit_sub = _fit_arm_m_estimator(
                    d_sub_k,
                    om_sub_k,
                    sig_sub_k,
                    sigma_C_sq,
                    kind=rg_mode,
                    c_tukey=c_tukey_f,
                    c_huber=c_huber_g_f,
                    burst_arm=burst_T[:, keep_k],
                )
                logo_m[:, k_drop] = fit_sub["mu"] - mu_C
            else:
                # Proposition 07.5.1: 2 retained target units use unweighted/arm-weighted mean (no M-downweighting)
                logo_m[:, k_drop] = (d_sub_k @ om_sub_k) / max(float(np.sum(om_sub_k)), 1e-30) - mu_C
    else:
        logo_m[:, :] = raw_logo

    # Guide concordance relative to reported LFC direction
    lfc_safe = np.where(np.isfinite(lfc_out), lfc_out, 0.0)
    raw_sign = np.sign(raw_mean_T)
    m_sign = np.where(np.abs(lfc_safe) > 1e-12, np.sign(lfc_safe), raw_sign)
    guide_concordance = np.where(
        valid_rows,
        np.where(m_sign != 0.0, np.mean((delta_T * m_sign[:, None]) > 0.0, axis=1), 0.0),
        np.nan,
    )

    # LOGO collapse detection on BOTH M-estimate and raw unweighted mean (flags rogue off-target
    # guides even after Tukey biweight has already neutralized Delta_M to ~0!)
    m_logo_dir = logo_m * m_sign[:, None]
    m_logo_min_dir = np.min(m_logo_dir, axis=1)
    logo_min_lfc = np.where(valid_rows, m_logo_min_dir * m_sign, np.nan)

    guide_spread = np.ptp(delta_T, axis=1)
    med_sig_T = np.median(sigma_T, axis=1)
    spread_thr = np.maximum(effect_threshold, 3.0 * med_sig_T)
    m_ref = np.maximum(np.abs(lfc_safe), 1e-6)
    m_max_shift = np.max(np.abs(logo_m - lfc_safe[:, None]), axis=1)
    m_apparent = valid_rows & (m_sign != 0.0) & (
        (np.abs(lfc_safe) > effect_threshold) | (np.isfinite(p_comp_out) & (p_comp_out < 0.05) & (np.abs(lfc_safe) > 0.5 * effect_threshold))
    )
    raw_logo_m_dir = raw_logo * m_sign[:, None]
    m_single_collapse = np.any(
        (m_logo_dir <= logo_collapse_frac * m_ref[:, None])
        & (raw_logo_m_dir <= 0.50 * m_ref[:, None]),
        axis=1,
    )
    m_collapse = (
        m_apparent
        & (m_max_shift > 0.15 * m_ref)
        & (guide_spread > spread_thr)
        & m_single_collapse
    )

    raw_logo_dir = raw_logo * raw_sign[:, None]
    raw_logo_min_dir = np.min(raw_logo_dir, axis=1)
    raw_ref = np.maximum(np.abs(raw_mean_T), 1e-6)
    raw_max_shift = np.max(np.abs(raw_logo - raw_mean_T[:, None]), axis=1)
    raw_collapse = (
        valid_rows
        & (raw_sign != 0.0)
        & (np.abs(raw_mean_T) > np.maximum(effect_threshold, 1.5 * med_sig_T))
        & (raw_max_shift > 0.15 * raw_ref)
        & (guide_spread > spread_thr)
        & (raw_logo_min_dir <= logo_collapse_frac * raw_ref)
    )
    off_target_flag = valid_rows & (m_collapse | raw_collapse)

    if m_engaged:
        rogue_guide_mask = (
            valid_rows[:, None]
            & (w_psi_all[:, :K_T] < 0.10)
            & (np.abs(delta_T - mu_T[:, None]) > np.maximum(effect_threshold, 3.0 * sigma_T))
        )
    else:
        rogue_guide_mask = np.zeros((G, K_T), dtype=bool)

    # 7. Strictly S_K-equivariant DonorEvidence tensor, exact_perm_2arm_cr2, and SPA companion
    #    (uses arm-blind perm_eligible & Delta_perm computed in canonical unit order!)
    scores_perm_soa = np.where(perm_eligible[None, :], Delta_perm.T, np.nan)  # (K_tot, G)
    beta_d_soa = np.where(valid_rows[None, :], Delta_safe.T, np.nan)
    prec_soa = np.where(
        testable[None, :],
        (w_psi_all / np.maximum(sigma_kg * sigma_kg, 1e-12)).T,
        np.nan,
    )
    arm_labels = np.array([1] * K_T + [0] * K_C, dtype=np.int8)

    evidence = DonorEvidence(
        donor_ids=unit_ids,
        orth_scores=scores_perm_soa,
        feature_ids=feat_ids,
        n_obs=unit_n_cells,
        beta_d=beta_d_soa,
        precision_d=prec_soa,
        arm_labels=arm_labels,
        design_type="two_arm",
        modality="perturb_seq",
        metadata={
            "regime": regime,
            "cluster_unit": cluster_unit,
            "robust_guides": rg_mode,
            "m_estimation_engaged": m_engaged,
            "n_target_units": K_T,
            "n_control_units": K_C,
            "n_donors": n_donors,
        },
    )

    p_exact = np.full(G, np.nan, dtype=np.float64)
    p_mid = np.full(G, np.nan, dtype=np.float64)
    if compute_exact_perm and np.any(perm_eligible):
        perm_res = exact_perm_2arm_cr2(evidence, max_perms=max_perms, seed=seed)
        p_exact = np.asarray(perm_res["p_exact"], dtype=np.float64)
        p_mid = np.asarray(perm_res["p_mid"], dtype=np.float64)
    q_exact = bh_adjust(p_exact)

    # Additive signed scores satisfying sum_k s_{k,g} = Delta_{M,g} identically (including burst omega_eff!)
    w_tilde = omega_eff_all * w_psi_all  # (G, K_tot)
    wt_T = w_tilde[:, :K_T]
    wt_C = w_tilde[:, K_T:]
    sum_T = np.maximum(np.sum(wt_T, axis=1, keepdims=True), 1e-30)
    sum_C = np.maximum(np.sum(wt_C, axis=1, keepdims=True), 1e-30)
    signed_scores = np.hstack([(wt_T / sum_T) * delta_T, -(wt_C / sum_C) * delta_C]).T  # (K_tot, G)
    v_post_spa = se_total * se_total
    p_spa = _compute_perturb_spa(
        signed_scores,
        np.where(np.isfinite(prec_soa), prec_soa, 0.0),
        v_post_spa,
        np.where(np.isfinite(nu_M), nu_M, 1.0),
        testable,
        unit_ids,
        feat_ids,
    )

    return {
        "gene_ids": feat_ids,
        "regime": regime,
        "cluster_unit": cluster_unit,
        "robust_guides": rg_mode,
        "m_estimation_engaged": bool(m_engaged),
        "n_target_units": K_T,
        "n_control_units": K_C,
        "n_target_guides": n_target_guides_raw,
        "n_control_guides": n_control_guides_raw,
        "n_donors": n_donors,
        "n_target_cells": int(np.sum(is_target)),
        "n_control_cells": int(n_sub - int(np.sum(is_target))),
        "unit_ids": unit_ids,
        "target_units": target_unit_ids,
        "control_units": control_unit_ids,
        "arm_labels": arm_labels,
        "unit_n_cells": unit_n_cells,
        "unit_weights": omega_0,
        "unit_profiles": np.where(valid_rows[None, :], Delta_safe.T, np.nan),  # (K_tot, G) arm-blind
        "unit_profiles_perm": scores_perm_soa,  # (K_tot, G)
        "signed_scores": np.where(testable[None, :], signed_scores, np.nan),  # (K_tot, G)
        "guide_weights": np.where(valid_rows[:, None], w_psi_all, np.nan),  # (G, K_tot)
        "sigma_c": np.where(valid_rows, sigma_C, np.nan),
        "d0_c": float(d0_C),
        "s0_c_sq": float(s0_C_sq),
        "phi0_c": float(phi0_C),
        "lfc_log2": lfc_out,
        "lfc_ratio_log2": lfc_ratio_bio,
        "se_comp_log2": se_comp_out,
        "se_total_log2": se_total_out,
        "t_stat": t_out,
        "df_eff": df_out,
        "p_comp": p_comp_out,
        "q_comp": q_comp_out,
        "p_scale": p_scale_out,
        "q_scale": q_scale_out,
        "p_exact": p_exact,
        "p_mid": p_mid,
        "q_exact": q_exact,
        "p_spa": p_spa,
        "lfc_base_log2": lfc_base,
        "p_base_comp": p_comp_base,
        "testable": testable,
        "perm_eligible": perm_eligible,
        "burst_guide_mask": burst_guide_mask,
        "guide_concordance": guide_concordance,
        "logo_min_lfc_log2": logo_min_lfc,
        "logo_m_lfc_log2": np.where(valid_rows[:, None], logo_m, np.nan),
        "per_guide_lfc_log2": np.where(valid_rows[:, None], delta_T, np.nan),
        "off_target_outlier_flag": off_target_flag,
        "rogue_guide_mask": rogue_guide_mask,
        "reverted_to_huber_target": rev_T,
        "reverted_to_huber_control": rev_C,
        "replicated": True,
        "unreplicated_warning": False,
        "mode_selected": mode_selected,
        "gamma_scale": gamma_scale_f,
        "alpha": alpha_f,
        "empirical_null": efron_empirical_null(p_comp_out, lfc_out, testable=testable),
        "evidence": evidence,
    }


def generate_perturb_feature_receipt(
    result: Mapping[str, Any],
    feature: int | str = 0,
    *,
    use_scale: bool = False,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float | None = None,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a Layer 2 ``FeatureMathReceipt`` for one gene in a ``run_perturb_v4_cr2`` result."""
    ev = result.get("evidence")
    if not isinstance(ev, DonorEvidence):
        raise ValueError(
            "result does not contain a valid DonorEvidence tensor (unreplicated or non-v4 result)."
        )
    gene_ids = result["gene_ids"]
    G = len(gene_ids)
    if isinstance(feature, (int, np.integer)) and not isinstance(feature, (bool, np.bool_)):
        g_idx = int(feature)
        if g_idx < 0:
            g_idx += G
        if g_idx < 0 or g_idx >= G:
            raise IndexError(f"Feature index {int(feature)} out of bounds for G={G}.")
    elif isinstance(feature, str):
        try:
            g_idx = list(gene_ids).index(feature)
        except ValueError as exc:
            raise KeyError(f"Feature {feature!r} not found in result['gene_ids'].") from exc
    else:
        raise TypeError(f"feature must be int or str, got {type(feature).__name__}.")

    alpha_use = float(result.get("alpha", 0.05)) if alpha is None else float(alpha)
    eff = float(result["lfc_log2"][g_idx])
    se = float(result["se_total_log2" if use_scale else "se_comp_log2"][g_idx])
    df = float(result["df_eff"][g_idx])
    p_param = float(result["p_scale" if use_scale else "p_comp"][g_idx])
    q_val = float(result["q_scale" if use_scale else "q_comp"][g_idx])
    stat = (eff / se) if (math.isfinite(eff) and math.isfinite(se) and se > 0.0) else math.nan
    n_tests = int(np.sum(np.asarray(result["testable"], dtype=bool)))

    return generate_feature_receipt(
        ev,
        feature=g_idx,
        effect=eff,
        se=se,
        stat=stat,
        df=df,
        p_param=p_param,
        q_val=q_val,
        max_flips=max_flips,
        seed=seed,
        alpha=alpha_use,
        n_tests=max(n_tests, 1),
        backend=backend,
    )


from .cellgemma import test_cellgemma_concordance_cr2

__all__ = [
    "generate_perturb_feature_receipt",
    "run_perturb_cr2",
    "run_perturb_v4_cr2",
    "test_cellgemma_concordance_cr2",
]
