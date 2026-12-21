"""Scale-Safe, Correlation-Adjusted Pathway Enrichment Plugin for quickmaffs.

Provides three mathematically complementary pathway-level tests over the exact
deduplicated tested gene universe (``testable == True`` and finite statistics):

1. **Self-Contained Scale-Propagated Test (``self_contained``):**
   Tests the unweighted pathway mean log2 fold-change
   ``mean_lfc = (1/m) sum_{g in S} beta_g`` so an unmeasured global compositional
   scale shift ``Delta ~ N(mu_scale_shift, gamma_scale^2)`` propagates with exact
   1:1 log2 units. When residuals are supplied, inter-gene correlation (and
   donor/replicate clustering via contrast-weighted cluster scores) is accounted
   for in ``O(m * d)`` time without forming an ``m x m`` correlation matrix:
   ``V_cov = (1/m^2) ||sum_{g in S} se_g * z_g||_2^2``, clamped at the
   independence variance floor ``V_indep = (1/m^2) sum_{g in S} se_g^2``.
   Produces exact ``p_comp``, ``q_comp``, ``p_scale``, ``q_scale``, and
   scale-robustness break-point ``gamma_star`` via ``quickmaffs.scale``.

2. **Competitive Correlation-Adjusted Test (``competitive``):**
   Global-shift-invariant CAMERA-style two-sample variance-inflation test on
   ``Delta_S = mean(lfc_S) - mean(lfc_{S^c})``. Uses exact ``O(m * d)`` two-sided
   correlation variance accounting for correlation within ``S``, within ``S^c``,
   and cross-correlation between ``S`` and ``S^c``, combined with heteroskedastic
   sampling-covariance protection when ``se_comp_log2`` is provided, and
   estimated-correlation CAMERA degrees of freedom ``min(df_residual, M - 2)``.

3. **Exact Background-Matched Over-Representation Analysis (``ora``):**
   Exact one-sided hypergeometric enrichment strictly over the tested universe
   via ``quickmaffs.native_backend.hypergeom_sf_native`` (with an exact pure-Python
   ``lgamma`` log-sum-exp fallback), returning odds ratio, fold enrichment,
   ``p_value``, and BH-adjusted ``q_value``.
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._identifiers import _validate_bool_mask, factor_ids
from ..inference import bh_adjust
from ..native_backend import has_core_symbol, hypergeom_sf_native
from ..scale import (
    dispersion_unbiased_size_factors,
    scale_propagate_from_fit,
    scale_propagated_pvalues,
    scale_robustness_breakpoint,
)

_VALID_MODES = ("self_contained", "competitive", "ora")


# ---------------------------------------------------------------------------
# GMT Parser
# ---------------------------------------------------------------------------

def load_gmt(path: str | os.PathLike[str]) -> dict[str, list[str]]:
    """Parse a Gene Matrix Transposed (``.gmt``) file into ``{set_name: [genes]}``.

    Handles tab-delimited GMT rows, skips blank lines, tolerates empty
    description fields (column 2), strips whitespace around identifiers, and
    deduplicates genes per pathway while preserving first-seen order. If the
    same pathway name appears on multiple lines, unique genes are merged in
    order.
    """
    file_path = Path(path)
    gene_sets: dict[str, list[str]] = {}
    seen_per_set: dict[str, set[str]] = {}

    with file_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            set_name = parts[0].strip()
            if not set_name:
                continue
            # Standard GMT layout: NAME \t DESCRIPTION \t GENE_1 \t GENE_2 ...
            raw_genes = parts[2:] if len(parts) >= 3 else []
            genes_list = gene_sets.get(set_name)
            seen = seen_per_set.get(set_name)
            for token in raw_genes:
                gene = token.strip()
                if not gene:
                    continue
                if genes_list is None:
                    genes_list = []
                    seen = set()
                    gene_sets[set_name] = genes_list
                    seen_per_set[set_name] = seen
                if gene not in seen:
                    seen.add(gene)
                    genes_list.append(gene)

    return gene_sets


# ---------------------------------------------------------------------------
# Pure-NumPy / Native Statistical Primitives (Zero SciPy Core Requirement)
# ---------------------------------------------------------------------------

def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _hypergeom_sf_pure(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Exact pure-Python upper-tail Fisher/hypergeometric P(X >= a) via lgamma log-sum-exp."""
    out = np.empty(len(a), dtype=np.float64)
    for i in range(len(a)):
        ai = int(a[i])
        bi = int(b[i])
        ci = int(c[i])
        di = int(d[i])
        if ai <= 0:
            out[i] = 1.0
            continue
        m = ai + bi
        K = ai + ci
        M = m + ci + di
        hi = min(m, K)
        if ai > hi or M <= 0:
            out[i] = 0.0
            continue
        denom = _log_comb(M, m)
        log_terms = [
            _log_comb(K, x) + _log_comb(M - K, m - x) - denom
            for x in range(ai, hi + 1)
        ]
        max_lp = max(log_terms)
        prob = math.exp(max_lp) * sum(math.exp(lp - max_lp) for lp in log_terms)
        out[i] = min(1.0, max(0.0, prob))
    return out


def _hypergeom_sf(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """Exact upper-tail hypergeometric P(X >= a), using native C++ backend when available."""
    a_i = np.asarray(a, dtype=np.int64)
    b_i = np.asarray(b, dtype=np.int64)
    c_i = np.asarray(c, dtype=np.int64)
    d_i = np.asarray(d, dtype=np.int64)
    if a_i.size == 0:
        return np.empty(0, dtype=np.float64)
    out = np.ones(a_i.size, dtype=np.float64)
    pos = a_i > 0
    if not np.any(pos):
        return out
    if has_core_symbol("quickmaffs_hypergeom_sf_f64"):
        out[pos] = hypergeom_sf_native(a_i[pos], b_i[pos], c_i[pos], d_i[pos])
    else:
        out[pos] = _hypergeom_sf_pure(a_i[pos], b_i[pos], c_i[pos], d_i[pos])
    return np.clip(out, 0.0, 1.0)


def _student_two_sided_p(t_stat: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Exact two-sided Student-t p-value via quickmaffs's native/core scale_propagated_pvalues."""
    t_arr = np.asarray(t_stat, dtype=np.float64)
    df_arr = np.asarray(df, dtype=np.float64)
    if t_arr.size == 0:
        return np.empty(t_arr.shape, dtype=np.float64)
    out = np.full(t_arr.shape, np.nan, dtype=np.float64)
    valid_df = (np.isfinite(df_arr) | np.isposinf(df_arr)) & (df_arr > 0.0)
    inf_mask = np.isinf(t_arr) & valid_df
    out[inf_mask] = 0.0
    fin_mask = np.isfinite(t_arr) & valid_df
    if np.any(fin_mask):
        res = scale_propagated_pvalues(
            lfc_log2=t_arr[fin_mask],
            se_log2=np.ones(int(np.sum(fin_mask)), dtype=np.float64),
            df=df_arr[fin_mask],
            gamma_scale=0.0,
            mu_scale_shift=0.0,
        )
        out[fin_mask] = np.clip(res["p_scale"], 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# Design Projection, Cluster Score Aggregation & Residual Basis Helpers
# ---------------------------------------------------------------------------

def _normalize_modes(mode: str | Sequence[str] | set[str]) -> tuple[str, ...]:
    if isinstance(mode, str):
        m = mode.strip().lower()
        if m == "all":
            return _VALID_MODES
        if m in _VALID_MODES:
            return (m,)
        raise ValueError(
            f"Unrecognized mode={mode!r}; expected 'all', 'self_contained', 'competitive', or 'ora'."
        )
    if isinstance(mode, Iterable):
        picked: list[str] = []
        for item in mode:
            if not isinstance(item, str):
                raise ValueError(f"Mode entries must be strings, got {type(item).__name__}.")
            m = item.strip().lower()
            if m == "all":
                return _VALID_MODES
            if m not in _VALID_MODES:
                raise ValueError(
                    f"Unrecognized mode entry {item!r}; expected one of {_VALID_MODES}."
                )
            if m not in picked:
                picked.append(m)
        if not picked:
            raise ValueError("mode sequence must not be empty.")
        return tuple(picked)
    raise ValueError(f"mode must be a string or iterable of mode names, got {type(mode).__name__}.")


def _orthonormal_col_basis(X: np.ndarray) -> tuple[np.ndarray, int]:
    """Return an orthonormal column basis Q (N, r) and numerical rank r via SVD."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("design_X must be a non-empty 2D array of shape (N, F).")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("design_X must contain only finite values.")
    u, s, _ = np.linalg.svd(X_arr, full_matrices=False)
    tol = float(s.max(initial=0.0)) * max(X_arr.shape) * np.finfo(np.float64).eps
    keep = s > tol
    return u[:, keep], int(np.sum(keep))


def _contrast_dual_weights(X: np.ndarray, contrast: np.ndarray) -> np.ndarray:
    """Compute OLS dual contrast weights w = X (X^T X)^+ c and verify estimability."""
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if X_arr.ndim != 2:
        raise ValueError("design_X must be 2D of shape (N, F).")
    if c_arr.shape[0] != X_arr.shape[1]:
        raise ValueError(
            f"contrast length ({c_arr.shape[0]}) must match design_X columns ({X_arr.shape[1]})."
        )
    if not np.all(np.isfinite(c_arr)):
        raise ValueError("contrast must contain only finite values.")
    c_norm = float(np.linalg.norm(c_arr))
    if c_norm == 0.0:
        raise ValueError("contrast must be a non-zero vector.")
    u, s, vt = np.linalg.svd(X_arr, full_matrices=False)
    tol = float(s.max(initial=0.0)) * max(X_arr.shape) * np.finfo(np.float64).eps
    keep = s > tol
    if not np.any(keep):
        raise ValueError("design_X has numerical rank 0.")
    v_keep = vt[keep]
    vc = v_keep @ c_arr
    proj_c = v_keep.T @ vc
    if float(np.linalg.norm(proj_c - c_arr)) > 1e-6 * c_norm:
        raise ValueError("contrast is not estimable in the row space of design_X.")
    w = u[:, keep] @ (vc / s[keep])
    if float(np.linalg.norm(w)) <= 0.0:
        raise ValueError("contrast induces zero dual weights on design_X.")
    return w


def _cluster_gram_df(
    cl_inv: np.ndarray,
    P: int,
    weights: np.ndarray,
    Q_corr: np.ndarray,
) -> tuple[int, float]:
    """Compute exact cluster-score residual rank and Bell-McCaffrey Satterthwaite df.

    For cluster aggregation map ``M[p, i] = weights[i] * 1[i in C_p]`` and
    residual projector ``I - Q_corr Q_corr^T``, the ``P x P`` Gram matrix
    ``G_A = M (I - Q_corr Q_corr^T) M^T = diag(M M^T) - (M Q_corr)(M Q_corr)^T``
    has ``rank(G_A)`` equal to the exact residual degrees of freedom of the
    cluster-aggregated residuals, and Satterthwaite effective df
    ``df_BM = tr(G_A)^2 / tr(G_A^2) <= rank(G_A)``.
    """
    diag_mmt = np.bincount(cl_inv, weights=weights * weights, minlength=P)
    r = Q_corr.shape[1]
    if r > 0:
        mq = np.empty((P, r), dtype=np.float64)
        for k in range(r):
            mq[:, k] = np.bincount(cl_inv, weights=weights * Q_corr[:, k], minlength=P)
        ga = np.diag(diag_mmt) - mq @ mq.T
    else:
        ga = np.diag(diag_mmt)
    ga = 0.5 * (ga + ga.T)
    evals = np.maximum(np.linalg.eigvalsh(ga), 0.0)
    # Scale tolerance against the UNSUBTRACTED diag(M M^T) norm so exact
    # zero-rank contrasts (where diag(M M^T) == M Q Q^T M^T up to roundoff)
    # cannot appear positive-rank due to float64 cancellation noise.
    ref_scale = float(np.max(diag_mmt)) if diag_mmt.size else 0.0
    max_ev = float(evals.max(initial=0.0))
    if ref_scale <= 0.0 or max_ev <= 0.0:
        return 0, 0.0
    etol = ref_scale * max(P, 1) * 1e-10
    pos_ev = evals[evals > etol]
    rank = int(pos_ev.size)
    if rank == 0:
        return 0, 0.0
    tr1 = float(np.sum(pos_ev))
    tr2 = float(np.sum(pos_ev * pos_ev))
    df_bm = (tr1 * tr1 / tr2) if tr2 > 0.0 else 0.0
    return rank, min(df_bm, float(rank))


def _is_sparse_matrix(obj: Any) -> bool:
    return hasattr(obj, "tocsr") and hasattr(obj, "toarray") and getattr(obj, "ndim", None) == 2


def _extract_rows_dense(mat: Any, row_indices: np.ndarray) -> np.ndarray:
    sub = mat[row_indices, :]
    if _is_sparse_matrix(sub):
        return np.asarray(sub.toarray(), dtype=np.float64)
    return np.asarray(sub, dtype=np.float64)


def _prepare_residual_basis(
    residuals: Any | None,
    univ_orig_idx: np.ndarray,
    *,
    design_X: np.ndarray | None,
    contrast: np.ndarray | None,
    clusters: np.ndarray | None,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Compute unit-norm residual vectors Z (M, d_col) and exact residual df.

    Processes rows in chunks so large bulk or sparse single-cell matrices stay
    memory-efficient while preserving exact O(m * d_col) VIF estimation.
    When a clustered contrast has zero cluster-level residual degrees of freedom
    (e.g., 1 donor per arm), marks ``cluster_untestable = True`` and sets
    ``df_residual = 0.0`` so inference never silently falls back to inflated
    observation-level df.
    """
    M = len(univ_orig_idx)
    N: int | None = None
    if residuals is not None:
        if getattr(residuals, "ndim", None) != 2:
            raise ValueError("residuals must be a 2D matrix of shape (G, N).")
        N = int(residuals.shape[1])
    if design_X is not None:
        X_arr = np.asarray(design_X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.ndim != 2:
            raise ValueError("design_X must be a 2D array of shape (N, F).")
        if N is not None and X_arr.shape[0] != N:
            raise ValueError(
                f"design_X rows ({X_arr.shape[0]}) must match residuals columns ({N})."
            )
        N = int(X_arr.shape[0])
    else:
        X_arr = None

    cl_inv: np.ndarray | None = None
    P: int | None = None
    if clusters is not None:
        cl_uniq, cl_inv = factor_ids(clusters, "clusters")
        P = int(len(cl_uniq))
        if P < 2:
            raise ValueError("clusters must contain at least 2 distinct clusters.")
        if N is not None and len(cl_inv) != N:
            raise ValueError(
                f"clusters length ({len(cl_inv)}) must match sample count N={N}."
            )
        N = int(len(cl_inv))

    clustered = (clusters is not None) and (P is not None) and (N is not None) and (P < N)

    # Build intercept-augmented projection basis Q_corr so residual rows are mean-zero
    # and orthogonal to all columns of design_X.
    Q_corr: np.ndarray | None = None
    rank_corr = 0
    w_dual: np.ndarray | None = None
    if N is not None:
        if X_arr is not None:
            X_aug = np.column_stack([np.ones(N, dtype=np.float64), X_arr])
            Q_corr, rank_corr = _orthonormal_col_basis(X_aug)
            if contrast is not None:
                w_dual = _contrast_dual_weights(X_arr, contrast)
        else:
            Q_corr = np.full((N, 1), 1.0 / math.sqrt(N), dtype=np.float64)
            rank_corr = 1

    # Compute cluster df bound even if residuals are absent (when clusters + design are supplied)
    cluster_df_bound: float | None = None
    cluster_untestable = False
    if clustered and P is not None and cl_inv is not None and Q_corr is not None:
        if w_dual is not None:
            rank_ga, df_bm = _cluster_gram_df(cl_inv, P, w_dual, Q_corr)
            if rank_ga >= 1 and df_bm > 0.0:
                cluster_df_bound = max(df_bm, 1.0)
            else:
                # Zero donor-level residual df (e.g. 1 donor per arm): untestable!
                cluster_df_bound = 0.0
                cluster_untestable = True
        else:
            cl_counts = np.bincount(cl_inv, minlength=P).astype(np.float64)
            w_mean = 1.0 / np.maximum(cl_counts[cl_inv], 1.0)
            rank_ga, df_bm = _cluster_gram_df(cl_inv, P, w_mean, Q_corr)
            if rank_ga >= 1 and df_bm > 0.0:
                cluster_df_bound = max(df_bm, 1.0)
            else:
                cluster_df_bound = max(float(P - 1), 1.0)
    elif clusters is not None and P is not None:
        if w_dual is not None and cl_inv is not None and Q_corr is not None:
            rank_ga, df_bm = _cluster_gram_df(cl_inv, P, w_dual, Q_corr)
            if rank_ga >= 1 and df_bm > 0.0:
                cluster_df_bound = max(df_bm, 1.0)
            else:
                cluster_df_bound = 0.0
                cluster_untestable = True
        else:
            cluster_df_bound = max(float(P - 1), 1.0)

    if cluster_untestable:
        return {
            "Z": None,
            "has_residual": None,
            "correlation_adjusted": False,
            "clustered": clustered,
            "n_clusters": P,
            "df_residual": 0.0,
            "cluster_df_bound": 0.0,
            "cluster_untestable": True,
        }

    if residuals is None or M == 0:
        return {
            "Z": None,
            "has_residual": None,
            "correlation_adjusted": False,
            "clustered": clustered,
            "n_clusters": P,
            "df_residual": cluster_df_bound,
            "cluster_df_bound": cluster_df_bound,
            "cluster_untestable": False,
        }

    assert N is not None and Q_corr is not None
    df_sample = N - rank_corr
    if df_sample <= 0:
        # Saturated design: residual matrix is identically zero.
        return {
            "Z": None,
            "has_residual": None,
            "correlation_adjusted": False,
            "clustered": clustered,
            "n_clusters": P,
            "df_residual": cluster_df_bound,
            "cluster_df_bound": cluster_df_bound,
            "cluster_untestable": False,
        }

    # Decide aggregation mode:
    # - Clustered with contrast: exact contrast-weighted cluster scores u_{g,p} = sum_{i in C_p} w_i e_{g,i}
    # - Clustered without contrast: cluster means of E if non-degenerate (unpaired), else sample-level E with P-1 df bound
    # - Unclustered (or P == N): sample-level projected residuals E
    use_cluster_scores = False
    agg_weights: np.ndarray | None = None
    df_residual = float(df_sample)

    if clustered and P is not None and cl_inv is not None:
        if w_dual is not None:
            assert cluster_df_bound is not None and cluster_df_bound >= 1.0
            use_cluster_scores = True
            agg_weights = w_dual
            df_residual = cluster_df_bound
        else:
            cl_counts = np.bincount(cl_inv, minlength=P).astype(np.float64)
            w_mean = 1.0 / np.maximum(cl_counts[cl_inv], 1.0)
            rank_ga, df_bm = _cluster_gram_df(cl_inv, P, w_mean, Q_corr)
            if rank_ga >= 1 and df_bm > 0.0:
                use_cluster_scores = True
                agg_weights = w_mean
                df_residual = max(df_bm, 1.0)
            else:
                # Paired cluster indicators inside design_X with no contrast supplied:
                # cluster means vanish, so estimate residual correlation at sample level
                # while conservatively bounding pathway df by P - 1.
                use_cluster_scores = False
                df_residual = min(float(df_sample), max(float(P - 1), 1.0))

    d_col = P if (use_cluster_scores and P is not None) else N
    Z = np.zeros((M, d_col), dtype=np.float64)
    has_res = np.zeros(M, dtype=bool)

    # Prebuild cluster aggregation matrix (N, P) only when aggregating into P clusters
    cl_agg: np.ndarray | None = None
    if use_cluster_scores and P is not None and cl_inv is not None and agg_weights is not None:
        cl_agg = np.zeros((N, P), dtype=np.float64)
        cl_agg[np.arange(N), cl_inv] = agg_weights

    # Chunked projection & normalization
    res_mat = residuals.tocsr() if _is_sparse_matrix(residuals) else residuals
    for start in range(0, M, chunk_size):
        end = min(start + chunk_size, M)
        rows = univ_orig_idx[start:end]
        block = _extract_rows_dense(res_mat, rows)
        finite_row = np.all(np.isfinite(block), axis=1)
        if not np.any(finite_row):
            continue
        good_block = block[finite_row]
        # Project orthogonal to intercept-augmented design_X: E = R - (R @ Q) @ Q^T
        proj = good_block - (good_block @ Q_corr) @ Q_corr.T
        if cl_agg is not None:
            scores = proj @ cl_agg  # (n_good, P)
            if w_dual is None:
                scores = scores - np.mean(scores, axis=1, keepdims=True)
        else:
            scores = proj
        norms = np.linalg.norm(scores, axis=1)
        # Guard against numerical noise from near-constant rows
        row_scale = np.linalg.norm(good_block, axis=1)
        nz = norms > np.maximum(1e-12, 1e-10 * row_scale)
        if np.any(nz):
            good_local = np.flatnonzero(finite_row)[nz]
            Z[start + good_local] = scores[nz] / norms[nz, None]
            has_res[start + good_local] = True

    return {
        "Z": Z,
        "has_residual": has_res,
        "correlation_adjusted": bool(np.any(has_res)),
        "clustered": clustered,
        "n_clusters": P,
        "df_residual": df_residual,
        "cluster_df_bound": cluster_df_bound,
        "cluster_untestable": False,
    }


# ---------------------------------------------------------------------------
# Universe & Gene-Set Resolution
# ---------------------------------------------------------------------------

def _clean_gene_names(gene_names: Sequence[Any] | np.ndarray) -> tuple[list[str], np.ndarray]:
    """Validate and strip gene names; mark missing/blank identifiers invalid."""
    arr = np.asarray(gene_names, dtype=object)
    if arr.ndim != 1:
        raise ValueError("gene_names must be a 1D sequence of gene identifiers.")
    cleaned: list[str] = []
    valid = np.zeros(len(arr), dtype=bool)
    for i, raw in enumerate(arr):
        if raw is None:
            cleaned.append("")
            continue
        if isinstance(raw, (float, np.floating)) and np.isnan(raw):
            cleaned.append("")
            continue
        s = str(raw).strip()
        cleaned.append(s)
        valid[i] = len(s) > 0
    return cleaned, valid


def _resolve_tested_universe(
    gene_names: Sequence[Any] | np.ndarray,
    *,
    active_modes: tuple[str, ...],
    lfc_log2: np.ndarray | None,
    se_comp_log2: np.ndarray | None,
    df_eff: np.ndarray | None,
    p_values: np.ndarray | None,
    q_values: np.ndarray | None,
    testable: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return deduplicated original indices of the exact tested universe and name->index map.

    Duplicate gene symbols among testable rows are resolved strictly by first
    testable occurrence (deterministic row order, independent of random LFC,
    estimated SE, or p-value so zero null selection bias is introduced).
    """
    names, valid_name = _clean_gene_names(gene_names)
    G = len(names)
    mask = valid_name.copy()

    if testable is not None:
        mask &= _validate_bool_mask(testable, "testable", G)

    need_sc = "self_contained" in active_modes
    need_comp = "competitive" in active_modes
    need_ora = "ora" in active_modes

    if lfc_log2 is not None:
        if len(lfc_log2) != G:
            raise ValueError(f"lfc_log2 length ({len(lfc_log2)}) must match G={G} genes.")
        if need_sc or need_comp or (need_ora and p_values is None and q_values is None):
            mask &= np.isfinite(lfc_log2)
    elif need_sc or need_comp:
        raise ValueError("lfc_log2 is required for 'self_contained' and 'competitive' modes.")

    if se_comp_log2 is not None:
        if len(se_comp_log2) != G:
            raise ValueError(f"se_comp_log2 length ({len(se_comp_log2)}) must match G={G} genes.")
        if need_sc or need_comp or (need_ora and p_values is None and q_values is None):
            mask &= np.isfinite(se_comp_log2) & (se_comp_log2 > 0.0)
    elif need_sc:
        raise ValueError("se_comp_log2 is required for 'self_contained' mode.")

    if df_eff is not None:
        if len(df_eff) != G:
            raise ValueError(f"df_eff length ({len(df_eff)}) must match G={G} genes.")
        if need_sc or (need_ora and p_values is None and q_values is None):
            mask &= (np.isfinite(df_eff) | np.isposinf(df_eff)) & (df_eff > 0.0)

    if q_values is not None:
        if len(q_values) != G:
            raise ValueError(f"q_values length ({len(q_values)}) must match G={G} genes.")
        if np.any(np.isfinite(q_values) & ((q_values < 0.0) | (q_values > 1.0))):
            raise ValueError("Finite q_values must be in [0, 1].")
        if need_ora:
            mask &= np.isfinite(q_values)

    if p_values is not None:
        if len(p_values) != G:
            raise ValueError(f"p_values length ({len(p_values)}) must match G={G} genes.")
        if np.any(np.isfinite(p_values) & ((p_values < 0.0) | (p_values > 1.0))):
            raise ValueError("Finite p_values must be in [0, 1].")
        if need_ora and q_values is None:
            mask &= np.isfinite(p_values)

    if need_ora and q_values is None and p_values is None:
        if lfc_log2 is None or se_comp_log2 is None:
            raise ValueError(
                "ORA mode requires q_values, p_values, or (lfc_log2 and se_comp_log2)."
            )

    eligible_idx = np.flatnonzero(mask)
    if eligible_idx.size == 0:
        return np.empty(0, dtype=np.int64), {}

    # Strict first-testable-occurrence deduplication (zero random-SE or p-value selection bias)
    first_idx_by_name: dict[str, int] = {}
    ordered_names: list[str] = []
    for gi in eligible_idx:
        g = int(gi)
        sym = names[g]
        if sym not in first_idx_by_name:
            first_idx_by_name[sym] = g
            ordered_names.append(sym)

    univ_orig_idx = np.array([first_idx_by_name[s] for s in ordered_names], dtype=np.int64)
    name_to_univ = {s: i for i, s in enumerate(ordered_names)}
    return univ_orig_idx, name_to_univ


# ---------------------------------------------------------------------------
# Main Pathway Enrichment Engine
# ---------------------------------------------------------------------------

def run_pathway_enrichment(
    gene_names: Sequence[Any] | np.ndarray,
    gene_sets: Mapping[str, Iterable[Any]],
    *,
    lfc_log2: np.ndarray | None = None,
    se_comp_log2: np.ndarray | None = None,
    df_eff: np.ndarray | None = None,
    p_values: np.ndarray | None = None,
    q_values: np.ndarray | None = None,
    testable: np.ndarray | None = None,
    residuals: Any | None = None,
    design_X: np.ndarray | None = None,
    contrast: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    min_set_size: int = 5,
    max_set_size: int = 500,
    mode: str | Sequence[str] = "all",
    ora_alpha: float = 0.05,
    ora_adjust: bool = True,
) -> dict[str, object]:
    """Run scale-safe, correlation-adjusted pathway enrichment over the exact tested universe.

    Parameters
    ----------
    gene_names:
        1D sequence of gene identifiers aligned to the rows of the DE vectors
        and optional ``residuals`` matrix.
    gene_sets:
        Mapping ``{pathway_name: iterable_of_gene_ids}`` (e.g. from :func:`load_gmt`).
    lfc_log2:
        Gene-level compositional log2 fold-changes (length ``G``).
    se_comp_log2:
        Gene-level compositional standard errors in log2 units (length ``G``).
    df_eff:
        Gene-level effective degrees of freedom (length ``G``). Optional; when
        omitted, residual/cluster df (or normal limit) is used.
    p_values:
        Gene-level raw p-values (length ``G``), used by ORA when ``q_values`` is
        not supplied.
    q_values:
        Gene-level adjusted q-values (length ``G``, e.g. ``q_scale`` or ``q_comp``).
        When supplied, ORA calls genes significant at ``q_values <= ora_alpha``
        without re-adjusting.
    testable:
        Boolean mask (length ``G``) defining the tested gene universe. Genes with
        ``testable == False`` or non-finite required stats are excluded from all
        three modes.
    residuals:
        Optional ``(G, N)`` matrix (dense NumPy array or sparse CSR matrix) of
        log-normalized expression values or GLM residuals used to estimate exact
        ``O(m * d)`` inter-gene correlation / VIF.
    design_X:
        Optional ``(N, F)`` design matrix. When supplied with ``residuals``, its
        column space (augmented with an intercept) is projected out so true
        treatment/covariate effects do not artificially inflate residual VIF.
    contrast:
        Optional length-``F`` contrast vector aligned to ``design_X``. When
        supplied alongside ``clusters``, residuals are collapsed to exact
        contrast-weighted cluster scores ``u_{g, p} = sum_{i in C_p} w_i e_{g, i}``,
        supporting both unpaired and within-cluster paired designs seamlessly.
    clusters:
        Optional length-``N`` cluster/donor IDs. Accounts for within-cluster
        correlation and bounds effective pathway degrees of freedom by the exact
        Bell-McCaffrey cluster residual df. Contrasts with zero cluster-level
        residual df (e.g., 1 donor per arm) are marked untestable (``NaN`` p-values).
    gamma_scale:
        Compositional scale uncertainty SD in log2 units (default ``0.25``)
        propagated 1:1 to ``self_contained`` pathway mean LFCs.
    mu_scale_shift:
        Optional prior mean global log2 scale shift (default ``0.0``).
    min_set_size, max_set_size:
        Inclusive overlap-size bounds ``min_set_size <= |S ∩ U| <= max_set_size``.
    mode:
        ``"all"`` (default) or one/more of ``"self_contained"``, ``"competitive"``,
        ``"ora"``.
    ora_alpha:
        Significance threshold for ORA gene membership (default ``0.05``).
    ora_adjust:
        When ``q_values`` is ``None`` and ``p_values`` (or derived t-test p-values)
        are used for ORA, apply Benjamini-Hochberg adjustment across the tested
        universe before thresholding at ``ora_alpha`` (default ``True``).
    """
    active_modes = _normalize_modes(mode)
    if isinstance(min_set_size, (bool, np.bool_)) or int(min_set_size) < 1:
        raise ValueError(f"min_set_size must be an integer >= 1, got {min_set_size!r}.")
    if isinstance(max_set_size, (bool, np.bool_)) or int(max_set_size) < int(min_set_size):
        raise ValueError(
            f"max_set_size ({max_set_size!r}) must be an integer >= min_set_size ({min_set_size!r})."
        )
    min_sz = int(min_set_size)
    max_sz = int(max_set_size)

    gamma_val = float(gamma_scale)
    mu_val = float(mu_scale_shift)
    if np.isnan(gamma_val) or gamma_val < 0.0:
        raise ValueError(f"gamma_scale must be >= 0 (or inf), got {gamma_scale!r}.")
    if not np.isfinite(mu_val):
        raise ValueError(f"mu_scale_shift must be finite, got {mu_scale_shift!r}.")
    ora_a = float(ora_alpha)
    if not np.isfinite(ora_a) or ora_a <= 0.0 or ora_a > 1.0:
        raise ValueError(f"ora_alpha must be in (0, 1], got {ora_alpha!r}.")

    lfc_arr = None if lfc_log2 is None else np.asarray(lfc_log2, dtype=np.float64).reshape(-1)
    se_arr = None if se_comp_log2 is None else np.asarray(se_comp_log2, dtype=np.float64).reshape(-1)
    df_arr = None if df_eff is None else np.asarray(df_eff, dtype=np.float64).reshape(-1)
    p_arr = None if p_values is None else np.asarray(p_values, dtype=np.float64).reshape(-1)
    q_arr = None if q_values is None else np.asarray(q_values, dtype=np.float64).reshape(-1)

    if residuals is not None:
        if getattr(residuals, "ndim", None) != 2:
            raise ValueError("residuals must be a 2D matrix of shape (G, N).")
        if int(residuals.shape[0]) != len(gene_names):
            raise ValueError(
                f"residuals rows ({residuals.shape[0]}) must match len(gene_names)={len(gene_names)}."
            )

    if not isinstance(gene_sets, Mapping):
        raise ValueError("gene_sets must be a mapping {pathway_name: iterable_of_genes}.")

    # Resolve exact deduplicated tested universe U
    univ_orig_idx, name_to_univ = _resolve_tested_universe(
        gene_names,
        active_modes=active_modes,
        lfc_log2=lfc_arr,
        se_comp_log2=se_arr,
        df_eff=df_arr,
        p_values=p_arr,
        q_values=q_arr,
        testable=testable,
    )
    M = int(univ_orig_idx.size)

    # Resolve pathways overlapping the tested universe within [min_sz, max_sz]
    tested_names: list[str] = []
    tested_indices: list[np.ndarray] = []
    tested_input_sizes: list[int] = []
    for pname, raw_members in gene_sets.items():
        uniq_members: set[str] = set()
        for g in raw_members:
            if g is None:
                continue
            if isinstance(g, (float, np.floating)) and np.isnan(g):
                continue
            s = str(g).strip()
            if s:
                uniq_members.add(s)
        overlap = sorted(name_to_univ[g] for g in uniq_members if g in name_to_univ)
        m = len(overlap)
        if min_sz <= m <= max_sz:
            tested_names.append(str(pname))
            tested_indices.append(np.asarray(overlap, dtype=np.int64))
            tested_input_sizes.append(len(uniq_members))

    K_sets = len(tested_names)
    n_genes_arr = np.array([len(ix) for ix in tested_indices], dtype=np.int64)
    n_input_arr = np.array(tested_input_sizes, dtype=np.int64)

    # Prepare residual correlation basis & cluster df
    res_info = _prepare_residual_basis(
        residuals,
        univ_orig_idx,
        design_X=design_X,
        contrast=contrast,
        clusters=clusters,
    )
    Z: np.ndarray | None = res_info["Z"]
    has_res: np.ndarray | None = res_info["has_residual"]
    corr_adj: bool = bool(res_info["correlation_adjusted"])
    clustered: bool = bool(res_info["clustered"])
    n_clusters: int | None = res_info["n_clusters"]
    df_residual: float | None = res_info["df_residual"]
    cluster_df_bound: float | None = res_info["cluster_df_bound"]
    cluster_untestable: bool = bool(res_info["cluster_untestable"])

    # Slice DE vectors to the exact tested universe U
    lfc_u = None if lfc_arr is None else lfc_arr[univ_orig_idx]
    se_u = None if se_arr is None else se_arr[univ_orig_idx]
    df_u = None if df_arr is None else df_arr[univ_orig_idx]

    # Shared O(m * d) correlation VIF & mean pairwise correlation per pathway.
    # For pathways with partial missing/constant residual rows, estimate mean_corr
    # over valid residual rows and impute max(0, mean_corr) conservatively so
    # missing residual rows never understate correlation inflation.
    vif_arr = np.ones(K_sets, dtype=np.float64)
    mean_corr_arr = np.full(K_sets, np.nan, dtype=np.float64)
    if corr_adj and Z is not None and has_res is not None and K_sets > 0:
        for i, idx in enumerate(tested_indices):
            m = len(idx)
            if m <= 1:
                vif_arr[i] = 1.0
                mean_corr_arr[i] = np.nan
                continue
            hr = has_res[idx]
            n_val = int(np.sum(hr))
            if n_val >= 2:
                z_sum = np.sum(Z[idx[hr]], axis=0)
                vif_valid = float(np.dot(z_sum, z_sum)) / float(n_val)
                rho_bar = (vif_valid - 1.0) / float(n_val - 1)
                mean_corr_arr[i] = rho_bar
                if n_val == m:
                    vif_arr[i] = max(1.0, vif_valid)
                else:
                    # Conservative imputation of max(0, rho_bar) for missing-residual pairs
                    rho_imp = max(0.0, rho_bar)
                    n_miss = m - n_val
                    # Sum of all off-diagonal correlations:
                    # valid-valid = n_val*(n_val-1)*rho_bar; remaining pairs imputed at rho_imp
                    tot_off = (
                        float(n_val * (n_val - 1)) * rho_bar
                        + float(m * (m - 1) - n_val * (n_val - 1)) * rho_imp
                    )
                    vif_arr[i] = max(1.0, 1.0 + tot_off / float(m))
            else:
                vif_arr[i] = 1.0
                mean_corr_arr[i] = np.nan

    # ------------------------------------------------------------------
    # (A) Self-Contained Scale-Propagated Pathway Test
    # ------------------------------------------------------------------
    sc_out: dict[str, Any] | None = None
    if "self_contained" in active_modes:
        assert lfc_u is not None and se_u is not None
        mean_lfc = np.empty(K_sets, dtype=np.float64)
        se_indep = np.empty(K_sets, dtype=np.float64)
        se_comp = np.empty(K_sets, dtype=np.float64)
        vif_se = np.ones(K_sets, dtype=np.float64)
        df_path = np.full(K_sets, np.nan, dtype=np.float64)

        for i, idx in enumerate(tested_indices):
            m = float(len(idx))
            mean_lfc[i] = float(np.mean(lfc_u[idx]))
            se_set = se_u[idx]
            v_indep = float(np.sum(se_set * se_set)) / (m * m)
            se_indep[i] = math.sqrt(v_indep)

            if corr_adj and Z is not None and has_res is not None:
                hr = has_res[idx]
                if np.all(hr):
                    wz = np.sum(Z[idx] * se_set[:, None], axis=0)
                    v_cov = float(np.dot(wz, wz)) / (m * m)
                elif np.any(hr):
                    se_v = se_set[hr]
                    se_m = se_set[~hr]
                    wz = np.sum(Z[idx[hr]] * se_v[:, None], axis=0)
                    sum_v = float(np.dot(wz, wz))
                    sum_m_diag = float(np.sum(se_m * se_m))
                    # Conservatively impute positive pathway correlation to missing-residual pairs
                    rho_imp = (
                        max(0.0, float(mean_corr_arr[i]))
                        if np.isfinite(mean_corr_arr[i])
                        else 0.0
                    )
                    s_v_sum = float(np.sum(se_v))
                    s_m_sum = float(np.sum(se_m))
                    cross_imp = rho_imp * (
                        2.0 * s_v_sum * s_m_sum + (s_m_sum * s_m_sum - sum_m_diag)
                    )
                    v_cov = (sum_v + sum_m_diag + cross_imp) / (m * m)
                else:
                    v_cov = v_indep
                v_eff = max(v_indep, v_cov)
                se_comp[i] = math.sqrt(v_eff)
                vif_se[i] = v_eff / v_indep if v_indep > 0.0 else 1.0
            else:
                se_comp[i] = se_indep[i]
                vif_se[i] = 1.0

            if cluster_untestable:
                df_path[i] = 0.0
            else:
                if df_u is not None:
                    # Variance-weighted harmonic mean of gene dfs: equals common df when
                    # homogeneous, collapses to the low-df gene when one gene dominates
                    # pathway variance, and stays bounded by residual/cluster df.
                    se_sq = se_set * se_set
                    w_se = se_sq / max(float(np.sum(se_sq)), 1e-300)
                    inv_df = np.where(np.isposinf(df_u[idx]), 0.0, w_se / df_u[idx])
                    inv_sum = float(np.sum(inv_df))
                    df_g = (1.0 / inv_sum) if inv_sum > 0.0 else math.inf
                else:
                    df_g = math.inf
                df_bound = df_residual if df_residual is not None else cluster_df_bound
                df_i = min(df_g, df_bound) if df_bound is not None else df_g
                df_path[i] = df_i if (np.isfinite(df_i) and df_i > 0.0) else (math.inf if np.isposinf(df_i) else math.nan)

        t_comp = np.divide(
            mean_lfc,
            se_comp,
            out=np.zeros(K_sets, dtype=np.float64),
            where=se_comp > 0.0,
        )
        if K_sets > 0 and not cluster_untestable:
            p_comp = scale_propagated_pvalues(
                lfc_log2=mean_lfc,
                se_log2=se_comp,
                df=df_path,
                gamma_scale=0.0,
                mu_scale_shift=0.0,
            )["p_scale"]
            sc_prop = scale_propagated_pvalues(
                lfc_log2=mean_lfc,
                se_log2=se_comp,
                df=df_path,
                gamma_scale=gamma_val,
                mu_scale_shift=mu_val,
            )
            lfc_adj = sc_prop["lfc_adjusted_log2"]
            se_total = sc_prop["se_total_log2"]
            p_scale = sc_prop["p_scale"]
            gamma_star = scale_robustness_breakpoint(
                lfc_log2=mean_lfc,
                se_log2=se_comp,
                mu_scale_shift=mu_val,
                alpha=0.05,
                n_tests=None,
                df=df_path,
            )
        elif K_sets > 0 and cluster_untestable:
            p_comp = np.full(K_sets, np.nan, dtype=np.float64)
            lfc_adj = mean_lfc + mu_val
            se_total = np.hypot(se_comp, gamma_val)
            p_scale = np.full(K_sets, np.nan, dtype=np.float64)
            gamma_star = np.full(K_sets, np.nan, dtype=np.float64)
        else:
            p_comp = np.empty(0, dtype=np.float64)
            lfc_adj = np.empty(0, dtype=np.float64)
            se_total = np.empty(0, dtype=np.float64)
            p_scale = np.empty(0, dtype=np.float64)
            gamma_star = np.empty(0, dtype=np.float64)

        q_comp = bh_adjust(p_comp)
        q_scale = bh_adjust(p_scale)
        sc_out = {
            "mean_lfc_log2": mean_lfc,
            "lfc_adjusted_log2": lfc_adj,
            "se_comp_log2": se_comp,
            "se_indep_log2": se_indep,
            "se_total_log2": se_total,
            "vif_se": vif_se,
            "t_comp": t_comp,
            "df_eff": df_path,
            "p_comp": p_comp,
            "q_comp": q_comp,
            "p_scale": p_scale,
            "q_scale": q_scale,
            "gamma_star": gamma_star,
        }

    # ------------------------------------------------------------------
    # (B) Competitive Correlation-Adjusted Test (CAMERA-VIF, Shift-Invariant)
    # ------------------------------------------------------------------
    comp_out: dict[str, Any] | None = None
    if "competitive" in active_modes:
        assert lfc_u is not None
        mean_diff = np.full(K_sets, np.nan, dtype=np.float64)
        mean_lfc_diff = np.full(K_sets, np.nan, dtype=np.float64)
        se_cam = np.full(K_sets, np.nan, dtype=np.float64)
        t_cam = np.full(K_sets, np.nan, dtype=np.float64)
        df_cam = np.full(K_sets, np.nan, dtype=np.float64)

        if M > 0:
            y_u = lfc_u
            y_mean_all = float(np.mean(y_u))
            y_centered = y_u - y_mean_all
            y_c_total = float(np.sum(y_centered))
            ss_tot = max(0.0, float(np.dot(y_centered, y_centered)) - (y_c_total * y_c_total) / float(M))
        else:
            y_u = np.empty(0, dtype=np.float64)
            y_mean_all = 0.0
            y_centered = np.empty(0, dtype=np.float64)
            y_c_total = 0.0
            ss_tot = 0.0

        # Precompute universe-wide residual & SE-weighted sums in O(M * d) once
        z_all_sum: np.ndarray | None = None
        se_valid_u: np.ndarray | None = None
        se_sq_total = 0.0
        se_miss_sq_total = 0.0
        s_all_sum: np.ndarray | None = None
        n_res_all = 0
        if corr_adj and Z is not None and has_res is not None and M > 0:
            z_all_sum = np.sum(Z[has_res], axis=0)
            n_res_all = int(np.sum(has_res))
        if se_u is not None and M > 0:
            se_valid_u = se_u
            se_sq_total = float(np.sum(se_u * se_u))
            if corr_adj and Z is not None and has_res is not None:
                s_all_sum = np.sum(Z[has_res] * se_u[has_res, None], axis=0)
                if not np.all(has_res):
                    se_m_all = se_u[~has_res]
                    se_miss_sq_total = float(np.sum(se_m_all * se_m_all))

        # Robust median gene df in competitive-only mode; if df_eff was explicitly
        # supplied but contains NO valid positive entries, mark untestable (NaN).
        df_eff_all_invalid = False
        if df_u is not None:
            df_valid = df_u[(np.isfinite(df_u) | np.isposinf(df_u)) & (df_u > 0.0)]
            if df_valid.size > 0:
                med_gene_df = float(np.median(df_valid))
            else:
                med_gene_df = math.nan
                df_eff_all_invalid = True
        else:
            med_gene_df = math.inf

        for i, idx in enumerate(tested_indices):
            m = len(idx)
            m2 = M - m
            if m < 1 or m2 < 1 or M < 3:
                continue

            # Exact O(m) bit-symmetric shift-invariant mean difference: mean(lfc_S) - mean(lfc_{S^c})
            y_s_c = y_centered[idx]
            y_s_sum = float(np.sum(y_s_c))
            y_sc_sum = y_c_total - y_s_sum
            y_bar_s = y_s_sum / float(m)
            y_bar_sc = y_sc_sum / float(m2)
            delta = y_bar_s - y_bar_sc

            # Exact O(m) pooled and separate group variances via ANOVA decomposition
            ss_s = float(np.sum((y_s_c - y_bar_s) ** 2))
            ss_between = (float(m) * float(m2) / float(M)) * (delta * delta)
            ss_within = ss_tot - ss_between
            if ss_within < 1e-10 * ss_tot and ss_tot > 0.0:
                in_mask = np.zeros(M, dtype=bool)
                in_mask[idx] = True
                y_s = y_u[in_mask]
                y_sc = y_u[~in_mask]
                y_s_mean = float(np.mean(y_s))
                y_sc_mean = float(np.mean(y_sc))
                delta = y_s_mean - y_sc_mean
                ss_s = float(np.sum((y_s - y_s_mean) ** 2))
                ss_sc = float(np.sum((y_sc - y_sc_mean) ** 2))
                ss_within = ss_s + ss_sc
            else:
                ss_within = max(0.0, ss_within)
                ss_sc = max(0.0, ss_within - ss_s)
            mean_diff[i] = delta
            mean_lfc_diff[i] = delta

            sp2 = ss_within / float(M - 2)
            var_s = (ss_s / float(m - 1)) if m >= 2 else sp2
            var_sc = (ss_sc / float(m2 - 1)) if m2 >= 2 else sp2
            sd_s = math.sqrt(max(0.0, var_s))
            sd_sc = math.sqrt(max(0.0, var_sc))

            inv_indep = 1.0 / float(m) + 1.0 / float(m2)
            u_w = var_s / float(m)
            v_w = var_sc / float(m2)
            v_welch_indep = u_w + v_w
            # Welch-Satterthwaite df for two-sample unequal-variance component
            if m >= 2 and m2 >= 2 and v_welch_indep > 0.0:
                w_den = (u_w * u_w) / float(m - 1) + (v_w * v_w) / float(m2 - 1)
                df_welch = (v_welch_indep * v_welch_indep / w_den) if w_den > 0.0 else float(M - 2)
            else:
                df_welch = float(M - 2)

            if corr_adj and Z is not None and has_res is not None and z_all_sum is not None:
                hr_s = has_res[idx]
                n_s_val = int(np.sum(hr_s))
                n_c_val = n_res_all - n_s_val
                z_s = np.sum(Z[idx[hr_s]], axis=0) if n_s_val > 0 else np.zeros(Z.shape[1])
                z_c = z_all_sum - z_s

                # Symmetric exact O(m * d) two-sided variance factor including S, S^c,
                # cross-correlation, and symmetric missing-residual correlation imputation.
                diff_z = z_s / float(m) - z_c / float(m2)
                n_s_miss = m - n_s_val
                n_c_miss = m2 - n_c_val
                miss_factor = float(n_s_miss) / float(m * m) + float(n_c_miss) / float(m2 * m2)
                if n_s_miss > 0 and n_s_val >= 2:
                    rho_s_val = (float(np.dot(z_s, z_s)) / float(n_s_val) - 1.0) / float(n_s_val - 1)
                    if rho_s_val > 0.0:
                        miss_factor += (
                            rho_s_val
                            * float(m * (m - 1) - n_s_val * (n_s_val - 1))
                            / float(m * m)
                        )
                if n_c_miss > 0 and n_c_val >= 2:
                    rho_c_val = (float(np.dot(z_c, z_c)) / float(n_c_val) - 1.0) / float(n_c_val - 1)
                    if rho_c_val > 0.0:
                        miss_factor += (
                            rho_c_val
                            * float(m2 * (m2 - 1) - n_c_val * (n_c_val - 1))
                            / float(m2 * m2)
                        )
                eff_factor = max(inv_indep, float(np.dot(diff_z, diff_z)) + miss_factor)
                v_cam = sp2 * eff_factor

                if se_valid_u is None:
                    # Without gene-level SEs, also guard unequal group dispersion with correlation
                    diff_wz = (sd_s / float(m)) * z_s - (sd_sc / float(m2)) * z_c
                    v_welch_cov = (
                        float(np.dot(diff_wz, diff_wz))
                        + var_s * (float(n_s_miss) / float(m * m))
                        + var_sc * (float(n_c_miss) / float(m2 * m2))
                    )
                    v_welch = max(v_welch_indep, v_welch_cov)
                else:
                    # When gene-level SEs are supplied, v_samp carries exact heteroskedastic
                    # correlated sampling variance so true heterogeneous biological signal
                    # inside S is not penalized by multiplying signal spread by VIF.
                    v_welch = v_welch_indep
            else:
                v_cam = sp2 * inv_indep
                v_welch = v_welch_indep

            # Symmetric sampling-covariance floor when gene-level SEs are provided:
            # protects against unequal gene SEs (SE_S >> SE_{S^c} and SE_S << SE_{S^c})
            # and correlation in either S or S^c.
            v_samp = 0.0
            if se_valid_u is not None:
                se_s = se_valid_u[idx]
                ssq_s = float(np.sum(se_s * se_s))
                ssq_c = max(0.0, se_sq_total - ssq_s)
                v_samp_indep = ssq_s / float(m * m) + ssq_c / float(m2 * m2)
                if corr_adj and Z is not None and has_res is not None and s_all_sum is not None:
                    hr_s = has_res[idx]
                    s_s_vec = (
                        np.sum(Z[idx[hr_s]] * se_s[hr_s, None], axis=0)
                        if np.any(hr_s)
                        else np.zeros(Z.shape[1])
                    )
                    s_c_vec = s_all_sum - s_s_vec
                    diff_s = s_s_vec / float(m) - s_c_vec / float(m2)
                    v_samp_cov = float(np.dot(diff_s, diff_s))
                    se_s_miss_sq = (
                        float(np.sum(se_s[~hr_s] ** 2)) if not np.all(hr_s) else 0.0
                    )
                    se_c_miss_sq = max(0.0, se_miss_sq_total - se_s_miss_sq)
                    v_samp_cov += se_s_miss_sq / float(m * m) + se_c_miss_sq / float(m2 * m2)
                    v_samp = max(v_samp_indep, v_samp_cov)
                else:
                    v_samp = v_samp_indep

            v_eff = max(v_cam, v_welch, v_samp)
            # Apply Welch-Satterthwaite df whenever Welch variance attains the active
            # variance (including exact ties when m == m2 with unequal variances).
            welch_active = (v_welch > 0.0) and (v_welch >= max(v_cam, v_samp) * (1.0 - 1e-12))
            se_i = math.sqrt(v_eff)
            se_cam[i] = se_i

            if se_i > 0.0:
                t_cam[i] = delta / se_i
            elif delta == 0.0:
                t_cam[i] = 0.0
            else:
                t_cam[i] = math.copysign(math.inf, delta)

            # Estimated-correlation CAMERA df = min(df_residual, M - 2) (Wu & Smyth 2012 / limma),
            # further bounded by Welch-Satterthwaite df whenever Welch variance is active.
            if df_eff_all_invalid:
                df_cam[i] = math.nan
            elif cluster_untestable:
                df_cam[i] = 0.0
            elif corr_adj and df_residual is not None:
                base_df = min(float(M - 2), df_residual)
                df_cam[i] = min(base_df, df_welch) if welch_active else base_df
            elif cluster_df_bound is not None:
                base_df = min(float(M - 2), cluster_df_bound)
                df_cam[i] = min(base_df, df_welch) if welch_active else base_df
            else:
                base_df = min(float(M - 2), med_gene_df)
                df_cam[i] = min(base_df, df_welch) if welch_active else base_df

        p_cam = (
            np.full(K_sets, np.nan, dtype=np.float64)
            if cluster_untestable
            else _student_two_sided_p(t_cam, df_cam)
        )
        q_cam = bh_adjust(p_cam)
        comp_out = {
            "stat_type": "lfc",
            "mean_diff": mean_diff,
            "mean_lfc_diff": mean_lfc_diff,
            "se": se_cam,
            "t_stat": t_cam,
            "df": df_cam,
            "p_value": p_cam,
            "q_value": q_cam,
        }

    # ------------------------------------------------------------------
    # (C) Exact Background-Matched ORA
    # ------------------------------------------------------------------
    ora_out: dict[str, Any] | None = None
    if "ora" in active_modes:
        if q_arr is not None:
            sig_u = q_arr[univ_orig_idx] <= ora_a
            thresh_src = "q_values"
        elif p_arr is not None:
            p_u = p_arr[univ_orig_idx]
            if ora_adjust:
                sig_u = bh_adjust(p_u) <= ora_a
                thresh_src = "bh(p_values)"
            else:
                sig_u = p_u <= ora_a
                thresh_src = "p_values"
        else:
            assert lfc_u is not None and se_u is not None
            if cluster_untestable:
                sig_u = np.zeros(M, dtype=bool)
                thresh_src = "untestable_cluster_df"
            else:
                df_gene_u = (
                    df_u.copy()
                    if df_u is not None
                    else np.full(M, math.inf, dtype=np.float64)
                )
                df_bound = df_residual if df_residual is not None else cluster_df_bound
                if df_bound is not None:
                    df_gene_u = np.minimum(df_gene_u, max(df_bound, 1.0))
                p_u = (
                    scale_propagated_pvalues(
                        lfc_log2=lfc_u,
                        se_log2=se_u,
                        df=df_gene_u,
                        gamma_scale=0.0,
                        mu_scale_shift=0.0,
                    )["p_scale"]
                    if M > 0
                    else np.empty(0, dtype=np.float64)
                )
                if ora_adjust:
                    sig_u = bh_adjust(p_u) <= ora_a
                    thresh_src = "bh(t_test)"
                else:
                    sig_u = p_u <= ora_a
                    thresh_src = "t_test"

        K_sig = int(np.sum(sig_u))
        k_ov = np.empty(K_sets, dtype=np.int64)
        exp_ov = np.empty(K_sets, dtype=np.float64)
        fold_enr = np.full(K_sets, np.nan, dtype=np.float64)
        odds_r = np.full(K_sets, np.nan, dtype=np.float64)
        a_tab = np.empty(K_sets, dtype=np.int64)
        b_tab = np.empty(K_sets, dtype=np.int64)
        c_tab = np.empty(K_sets, dtype=np.int64)
        d_tab = np.empty(K_sets, dtype=np.int64)

        for i, idx in enumerate(tested_indices):
            m = len(idx)
            k = int(np.sum(sig_u[idx]))
            k_ov[i] = k
            a_tab[i] = k
            b_tab[i] = m - k
            c_tab[i] = K_sig - k
            d_tab[i] = (M - m) - (K_sig - k)
            exp_i = (float(m) * float(K_sig) / float(M)) if M > 0 else 0.0
            exp_ov[i] = exp_i
            if exp_i > 0.0:
                fold_enr[i] = float(k) / exp_i
            num = float(a_tab[i]) * float(d_tab[i])
            den = float(b_tab[i]) * float(c_tab[i])
            if den > 0.0:
                odds_r[i] = num / den
            elif num > 0.0:
                odds_r[i] = math.inf

        p_ora = _hypergeom_sf(a_tab, b_tab, c_tab, d_tab)
        q_ora = bh_adjust(p_ora)
        ora_out = {
            "n_sig_overlap": k_ov,
            "n_sig_universe": K_sig,
            "expected_overlap": exp_ov,
            "fold_enrichment": fold_enr,
            "odds_ratio": odds_r,
            "p_value": p_ora,
            "q_value": q_ora,
            "ora_alpha": ora_a,
            "threshold_source": thresh_src,
        }

    # Build convenient per-pathway summary records
    records: list[dict[str, object]] = []
    for i, pname in enumerate(tested_names):
        rec: dict[str, object] = {
            "pathway": pname,
            "n_genes": int(n_genes_arr[i]),
            "n_genes_input": int(n_input_arr[i]),
            "vif": float(vif_arr[i]),
            "mean_corr": float(mean_corr_arr[i]),
        }
        if sc_out is not None:
            rec.update(
                {
                    "mean_lfc_log2": float(sc_out["mean_lfc_log2"][i]),
                    "se_comp_log2": float(sc_out["se_comp_log2"][i]),
                    "df_eff": float(sc_out["df_eff"][i]),
                    "p_comp": float(sc_out["p_comp"][i]),
                    "q_comp": float(sc_out["q_comp"][i]),
                    "p_scale": float(sc_out["p_scale"][i]),
                    "q_scale": float(sc_out["q_scale"][i]),
                    "gamma_star": float(sc_out["gamma_star"][i]),
                }
            )
        if comp_out is not None:
            rec.update(
                {
                    "competitive_mean_diff": float(comp_out["mean_diff"][i]),
                    "competitive_t": float(comp_out["t_stat"][i]),
                    "competitive_df": float(comp_out["df"][i]),
                    "p_competitive": float(comp_out["p_value"][i]),
                    "q_competitive": float(comp_out["q_value"][i]),
                }
            )
        if ora_out is not None:
            rec.update(
                {
                    "ora_k": int(ora_out["n_sig_overlap"][i]),
                    "ora_odds_ratio": float(ora_out["odds_ratio"][i]),
                    "ora_fold_enrichment": float(ora_out["fold_enrichment"][i]),
                    "p_ora": float(ora_out["p_value"][i]),
                    "q_ora": float(ora_out["q_value"][i]),
                }
            )
        records.append(rec)

    return {
        "pathways": tested_names,
        "n_genes": n_genes_arr,
        "n_genes_input": n_input_arr,
        "n_universe": M,
        "n_sets_input": len(gene_sets),
        "n_sets_tested": K_sets,
        "mode": active_modes,
        "correlation_adjusted": corr_adj,
        "clustered": clustered,
        "n_clusters": n_clusters,
        "df_residual": df_residual,
        "gamma_scale": gamma_val,
        "mu_scale_shift": mu_val,
        "vif": vif_arr,
        "mean_corr": mean_corr_arr,
        "self_contained": sc_out,
        "competitive": comp_out,
        "ora": ora_out,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Convenience Wrapper Directly From quickmaffs DE Results
# ---------------------------------------------------------------------------

def _log_normalized_matrix(
    counts: Any,
    size_factors: np.ndarray,
    pseudocount: float = 0.5,
) -> np.ndarray:
    """Compute log2(counts / size_factors + pseudocount) in O(G*N) time."""
    sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(sf)) or np.any(sf <= 0.0):
        raise ValueError("size_factors must be finite and strictly positive.")
    inv_sf = 1.0 / sf
    if _is_sparse_matrix(counts):
        csr = counts.tocsr()
        G, N = csr.shape
        out = np.full((G, N), math.log2(pseudocount), dtype=np.float64)
        chunk = 512
        for start in range(0, G, chunk):
            end = min(start + chunk, G)
            blk = np.asarray(csr[start:end, :].toarray(), dtype=np.float64)
            np.maximum(blk, 0.0, out=blk)
            blk *= inv_sf[None, :]
            blk += pseudocount
            np.log2(blk, out=blk)
            out[start:end, :] = blk
        return out
    Y = np.asarray(counts, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError("counts must be a 2D matrix of shape (G, N).")
    if Y.shape[1] != sf.size:
        raise ValueError(
            f"size_factors length ({sf.size}) must match counts columns (N={Y.shape[1]})."
        )
    return np.log2(np.maximum(Y, 0.0) * inv_sf[None, :] + pseudocount)


def _sparse_library_size_factors_duck(counts_csr: Any) -> np.ndarray:
    """Compute geometric-mean-normalized library size factors for sparse CSR counts without SciPy."""
    totals = np.asarray(counts_csr.sum(axis=0), dtype=np.float64).ravel()
    pos = totals > 0.0
    if not np.any(pos):
        return np.ones(totals.size, dtype=np.float64)
    log_lib = np.zeros(totals.size, dtype=np.float64)
    log_lib[pos] = np.log(totals[pos])
    log_lib[~pos] = float(np.median(log_lib[pos]))
    return np.exp(log_lib - float(np.mean(log_lib)))


def run_pathway_from_de(
    de_result: Mapping[str, Any],
    counts: Any,
    X: np.ndarray,
    contrast: np.ndarray,
    gene_names: Sequence[Any] | np.ndarray,
    gene_sets: Mapping[str, Iterable[Any]],
    *,
    clusters: np.ndarray | None = None,
    gamma_scale: float | None = None,
    mu_scale_shift: float | None = None,
    lfc_threshold: float | None = None,
    min_set_size: int = 5,
    max_set_size: int = 500,
    mode: str | Sequence[str] = "all",
    ora_alpha: float = 0.05,
    ora_use_scale: bool = True,
    ora_adjust: bool = True,
    size_factors: np.ndarray | None = None,
    pseudocount: float = 0.5,
) -> dict[str, object]:
    """Run scale-safe, correlation-adjusted pathway enrichment directly from a ``quickmaffs`` DE result.

    Extracts raw compositional ``fit['lfc_log2']`` (avoiding double-applying any
    ``mu_scale_shift`` already stored in ``de_result['lfc_log2']``),
    ``se_comp_log2``, ``df_eff``, and ``testable`` from ``de_result`` (returned
    by :func:`quickmaffs.run_de` or :func:`quickmaffs.plugins.singlecell.fit_singlecell_cr2`).
    Builds the log-normalized expression matrix ``log2(counts / sf + pseudocount)``
    in ``O(G * N)`` time and projects it orthogonal to ``X`` as a fast common-weight
    residual approximation to gene-specific NB/CR2 influences.

    When ``gamma_scale`` or ``mu_scale_shift`` overrides the prior stored in
    ``de_result`` and ``ora_use_scale=True``, gene-level ``q_scale`` is recomputed
    under the active prior so ORA stays consistent with the pathway scale prior.
    """
    if not isinstance(de_result, Mapping):
        raise ValueError("de_result must be a mapping returned by quickmaffs DE functions.")
    if "lfc_log2" not in de_result:
        raise ValueError("de_result must contain 'lfc_log2'.")

    fit = de_result.get("fit")
    # Prefer raw unshifted compositional LFC from fit['lfc_log2'] so compositional
    # outputs and scale propagation never double-apply mu_scale_shift.
    de_lfc_adj = np.asarray(de_result["lfc_log2"], dtype=np.float64).reshape(-1)
    if isinstance(fit, Mapping) and "lfc_log2" in fit:
        raw_lfc = np.asarray(fit["lfc_log2"], dtype=np.float64).reshape(-1)
        diff_mask = np.isfinite(de_lfc_adj) & np.isfinite(raw_lfc)
        inferred_mu = (
            float(np.median(de_lfc_adj[diff_mask] - raw_lfc[diff_mask]))
            if np.any(diff_mask)
            else 0.0
        )
        if abs(inferred_mu) < 1e-12:
            inferred_mu = 0.0
    else:
        raw_lfc = de_lfc_adj
        inferred_mu = 0.0

    if "se_comp_log2" in de_result:
        se_comp_log2 = np.asarray(de_result["se_comp_log2"], dtype=np.float64).reshape(-1)
    elif isinstance(fit, Mapping) and "se_log2" in fit:
        se_comp_log2 = np.asarray(fit["se_log2"], dtype=np.float64).reshape(-1)
    else:
        raise ValueError("de_result must contain 'se_comp_log2' (or fit['se_log2']).")

    df_eff = de_result.get("df_eff")
    if df_eff is None and isinstance(fit, Mapping):
        df_eff = fit.get("df_eff")

    if isinstance(fit, Mapping) and "testable" in fit:
        testable = fit["testable"]
    else:
        testable = de_result.get("testable")

    stored_gamma = float(de_result.get("gamma_scale", 0.25))
    gamma_use = stored_gamma if gamma_scale is None else float(gamma_scale)
    mu_use = inferred_mu if mu_scale_shift is None else float(mu_scale_shift)

    thr_use = 0.0 if lfc_threshold is None else float(lfc_threshold)
    if not np.isfinite(thr_use) or thr_use < 0.0:
        raise ValueError(f"lfc_threshold must be finite and >= 0, got {lfc_threshold!r}.")

    prior_overridden = (
        abs(gamma_use - stored_gamma) > 1e-12
        or abs(mu_use - inferred_mu) > 1e-12
        or (lfc_threshold is not None and thr_use > 0.0)
    )

    # Select or recompute gene-level p/q values for ORA.
    # When the scale prior is overridden, recompute via scale_propagate_from_fit
    # (preserving empty-arm neutrality and lfc_threshold) and pass raw p_scale
    # so BH adjustment runs strictly on the deduplicated tested universe.
    q_vals = None
    p_vals = None
    if ora_use_scale:
        if prior_overridden and isinstance(fit, Mapping) and all(
            k in fit for k in ("lfc_log2", "se_log2", "t_stat", "df_eff", "p_raw", "testable")
        ):
            # Guard against silently resetting a non-zero lfc_threshold that run_de
            # used when constructing de_result['p_scale'].
            if lfc_threshold is None and "p_scale" in de_result:
                orig_p_scale = np.asarray(de_result["p_scale"], dtype=np.float64).reshape(-1)
                chk_sc, _ = scale_propagate_from_fit(
                    fit,
                    counts,
                    X,
                    contrast,
                    gamma_scale=stored_gamma,
                    mu_scale_shift=inferred_mu,
                    lfc_threshold=0.0,
                )
                fin = np.isfinite(orig_p_scale) & np.isfinite(chk_sc["p_scale"])
                if np.any(fin) and float(np.max(np.abs(orig_p_scale[fin] - chk_sc["p_scale"][fin]))) > 1e-10:
                    raise ValueError(
                        "de_result['p_scale'] does not match lfc_threshold=0.0 (likely fit with a "
                        "non-zero lfc_threshold); pass lfc_threshold explicitly when overriding "
                        "gamma_scale or mu_scale_shift with ora_use_scale=True."
                    )
            sc_gene, _ = scale_propagate_from_fit(
                fit,
                counts,
                X,
                contrast,
                gamma_scale=gamma_use,
                mu_scale_shift=mu_use,
                lfc_threshold=thr_use,
            )
            p_vals = sc_gene["p_scale"]
            q_vals = None
        elif prior_overridden and df_eff is not None:
            df_arr = np.asarray(df_eff, dtype=np.float64).reshape(-1)
            sc_gene = scale_propagated_pvalues(
                lfc_log2=raw_lfc,
                se_log2=se_comp_log2,
                df=df_arr,
                gamma_scale=gamma_use,
                mu_scale_shift=mu_use,
                lfc_threshold=thr_use,
            )
            p_vals = sc_gene["p_scale"]
            q_vals = None
        elif "q_scale" in de_result:
            q_vals = de_result["q_scale"]
            p_vals = de_result.get("p_scale")
        elif "q_comp" in de_result:
            q_vals = de_result["q_comp"]
            p_vals = de_result.get("p_comp")
    elif "q_comp" in de_result:
        q_vals = de_result["q_comp"]
        p_vals = de_result.get("p_comp")
    elif "p_comp" in de_result:
        p_vals = de_result["p_comp"]
    elif isinstance(fit, Mapping) and "p_raw" in fit:
        p_vals = fit["p_raw"]

    # Size factors for log-normalized residual computation
    if size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
    elif "size_factors" in de_result and de_result["size_factors"] is not None:
        sf = np.asarray(de_result["size_factors"], dtype=np.float64).reshape(-1)
    elif _is_sparse_matrix(counts):
        sf = _sparse_library_size_factors_duck(counts.tocsr())
    else:
        sf = dispersion_unbiased_size_factors(np.asarray(counts, dtype=np.float64))

    if pseudocount <= 0.0 or not np.isfinite(pseudocount):
        raise ValueError(f"pseudocount must be finite and > 0, got {pseudocount!r}.")

    log_norm = _log_normalized_matrix(counts, sf, pseudocount=float(pseudocount))

    return run_pathway_enrichment(
        gene_names=gene_names,
        gene_sets=gene_sets,
        lfc_log2=raw_lfc,
        se_comp_log2=se_comp_log2,
        df_eff=df_eff,
        p_values=p_vals,
        q_values=q_vals,
        testable=testable,
        residuals=log_norm,
        design_X=X,
        contrast=contrast,
        clusters=clusters,
        gamma_scale=gamma_use,
        mu_scale_shift=mu_use,
        min_set_size=min_set_size,
        max_set_size=max_set_size,
        mode=mode,
        ora_alpha=ora_alpha,
        ora_adjust=ora_adjust,
    )


__all__ = [
    "load_gmt",
    "run_pathway_enrichment",
    "run_pathway_from_de",
    "test_coexpression_rewiring",
]


# ---------------------------------------------------------------------------
# Pathway Co-Expression Rewiring Test (O(m * N) Exact Δρ + CR2 + Smyth EB)
# ---------------------------------------------------------------------------


def _robust_scale_rows(e: np.ndarray, d_arm: int) -> np.ndarray:
    """Shift- and extreme-spike-immune per-row scale (MAD -> IQR -> OLS SD)."""
    mad = 1.4826 * np.median(np.abs(e), axis=1)
    q75, q25 = np.percentile(e, [75.0, 25.0], axis=1)
    iqr_sd = (q75 - q25) / 1.3489795003921634
    sd_ols = np.sqrt(np.sum(e * e, axis=1) / float(max(d_arm, 1)))
    return np.where(mad > 1e-12, mad, np.where(iqr_sd > 1e-12, iqr_sd, sd_ols))


def _robust_within_arm_z(
    R_arm: np.ndarray,
    Q_arm: np.ndarray,
    *,
    huber_clip: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Within-arm covariate residualization, Huber outlier protection, and unit-variance scaling.

    Centers rows before scale/validity checks so pure additive shifts (e.g. ``+1e10``)
    and pure multiplicative rescalings leave standardized residuals invariant.
    Returns ``(Z_arm, U_arm, valid_gene)`` where valid rows satisfy ``Z_arm @ Q_arm == 0``
    and ``sum_i Z_arm[g, i]^2 == d_arm = n_arm - r_arm`` identically.
    """
    M, n_arm = R_arm.shape
    r_arm = Q_arm.shape[1]
    d_arm = n_arm - r_arm
    Z = np.zeros((M, n_arm), dtype=np.float64)
    U = np.zeros((M, n_arm), dtype=np.float64)
    valid = np.all(np.isfinite(R_arm), axis=1)
    if d_arm < 2 or not np.any(valid):
        return Z, U, np.zeros(M, dtype=bool)

    idx_v = np.flatnonzero(valid)
    raw_v = R_arm[idx_v]  # (Mv, n_arm)
    # Center every row by its median first so large baseline offsets (+1e10) never affect precision
    A = raw_v - np.median(raw_v, axis=1, keepdims=True)
    use_huber = math.isfinite(huber_clip) and (n_arm >= r_arm + 4)

    if use_huber:
        if r_arm == 1:
            loc = np.zeros(A.shape[0], dtype=np.float64)
            for _ in range(4):
                res = A - loc[:, None]
                sig = np.maximum(_robust_scale_rows(res, d_arm), 1e-12)
                u = np.abs(res) / sig[:, None]
                w = np.where(u <= 1.8, 1.0, 1.8 / np.maximum(u, 1e-12))
                w_sum = np.maximum(np.sum(w, axis=1), 1e-12)
                loc = np.sum(w * A, axis=1) / w_sum
            e = A - loc[:, None]
        else:
            coef = A @ Q_arm
            e = A - coef @ Q_arm.T
            diag_r = np.arange(r_arm)
            for _ in range(4):
                sig = np.maximum(_robust_scale_rows(e, d_arm), 1e-12)
                u = np.abs(e) / sig[:, None]
                w = np.where(u <= 1.8, 1.0, 1.8 / np.maximum(u, 1e-12))
                H = np.einsum("gn,ni,nj->gij", w, Q_arm, Q_arm)
                H[:, diag_r, diag_r] += 1e-10
                rhs = np.einsum("gn,ni->gi", w * A, Q_arm)
                try:
                    coef = np.linalg.solve(H, rhs[:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    coef = np.array(
                        [np.linalg.lstsq(H[k], rhs[k], rcond=None)[0] for k in range(H.shape[0])]
                    )
                e = A - coef @ Q_arm.T

        sig = _robust_scale_rows(e, d_arm)
        centered_scale = np.linalg.norm(A, axis=1)
        nz = np.isfinite(sig) & (sig > np.maximum(1e-12, 1e-12 * centered_scale))
        if not np.any(nz):
            return Z, U, np.zeros(M, dtype=bool)

        u_mat = np.zeros_like(e)
        u_mat[nz] = e[nz] / sig[nz, None]
        z_raw = np.clip(u_mat, -huber_clip, huber_clip)
    else:
        e = A - (A @ Q_arm) @ Q_arm.T
        sd_ols = np.sqrt(np.sum(e * e, axis=1) / float(d_arm))
        centered_scale = np.linalg.norm(A, axis=1)
        nz = np.isfinite(sd_ols) & (sd_ols > np.maximum(1e-12, 1e-12 * centered_scale))
        if not np.any(nz):
            return Z, U, np.zeros(M, dtype=bool)
        u_mat = np.zeros_like(e)
        u_mat[nz] = e[nz] / sd_ols[nz, None]
        z_raw = np.clip(u_mat, -huber_clip, huber_clip) if math.isfinite(huber_clip) else u_mat

    # Re-project orthogonal to Q_arm and scale to exact sum(z^2) == d_arm
    z_proj = z_raw - (z_raw @ Q_arm) @ Q_arm.T
    ss = np.sum(z_proj * z_proj, axis=1)
    ok = nz & np.isfinite(ss) & (ss > 1e-18)
    valid_out = np.zeros(M, dtype=bool)
    if np.any(ok):
        good_global = idx_v[ok]
        Z[good_global] = z_proj[ok] / np.sqrt(ss[ok] / float(d_arm))[:, None]
        U[good_global] = u_mat[ok]
        valid_out[good_global] = True
    return Z, U, valid_out


def _arm_coexpr_pathway_stats(
    Z_sub: np.ndarray,
    U_sub: np.ndarray,
    Q_arm: np.ndarray,
    *,
    huber_clip: float,
) -> tuple[float, float, np.ndarray, float]:
    """Compute exact O(m * n_arm) average pairwise correlation and gene-specific Fisher-z influence.

    Uses the exact O(m * n_arm) gene-specific first-order Pearson influence function
    ``psi_i = c_i - (1/m) sum_g r_bar_g * z_{gi}^2`` (valid for heterogeneous inter-gene
    correlations), preserves raw unclipped ``rho_raw``, and applies a redescending
    per-sample norm guard when a single artifact sample explodes across pathway genes.
    """
    m, n_arm = Z_sub.shape
    r_arm = Q_arm.shape[1]
    d_arm = n_arm - r_arm

    Z_use = Z_sub
    if math.isfinite(huber_clip) and n_arm >= r_arm + 4:
        u_rms = np.sqrt(np.mean(U_sub * U_sub, axis=0))
        if np.any(u_rms > huber_clip):
            sw = np.where(u_rms <= huber_clip, 1.0, (huber_clip / u_rms) ** 2)
            z_w = Z_sub * sw[None, :]
            z_w = z_w - (z_w @ Q_arm) @ Q_arm.T
            ss_w = np.sum(z_w * z_w, axis=1)
            if np.all(ss_w > 1e-18):
                Z_use = z_w / np.sqrt(ss_w / float(d_arm))[:, None]

    S = np.sum(Z_use, axis=0)
    Q = np.sum(Z_use * Z_use, axis=0)
    denom_pairs = float(m * (m - 1))
    c_i = (S * S - Q) / denom_pairs
    # Preserve raw unclipped average pairwise correlation
    rho_raw = float(np.clip(np.sum(c_i) / float(d_arm), -1.0, 1.0))

    # Exact O(m * n_arm) gene-specific Pearson influence function (valid for heterogeneous correlations!)
    r_bar_g = ((Z_use @ S) / float(d_arm) - 1.0) / float(m - 1)
    psi_i = c_i - ((r_bar_g @ (Z_use * Z_use)) / float(m))

    # Clip only for Fisher-z transform boundary safety
    rho_z = float(np.clip(rho_raw, -1.0 + 1e-9, 1.0 - 1e-9))
    z_rho = math.atanh(rho_z)
    inv_1mr2 = 1.0 / max(1.0 - rho_z * rho_z, 1e-9)
    psi_z = psi_i * inv_1mr2
    return rho_raw, z_rho, psi_z, float(d_arm)


def _gauss_fisher_z_floor(rho_eff: float, m: int, df_denom: float) -> float:
    """Exact first-order Gaussian equicorrelated Fisher-z variance ``2[1+(m-1)r]^2 / (m(m-1)(1+r)^2 * max(d-2, 1))``."""
    lo = -1.0 / float(m - 1) + 1e-6
    r = float(np.clip(rho_eff, lo, 0.99))
    num = 2.0 * ((1.0 + float(m - 1) * r) ** 2)
    den = float(m * (m - 1)) * ((1.0 + r) ** 2)
    # Fisher (1921) variance denominator for atanh(r) is d - 2 = n - 3 (clamped at 1 for n=3)
    return (num / den) / max(float(df_denom) - 2.0, 1.0)


def _cluster_proj_leverages(
    Q_arm: np.ndarray,
    cl_arm_inv: np.ndarray,
    n_cl_arm: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute residual-space cluster leverage fractions ``h_p = tr(P_p (I - Q Q^T)) / d_arm``."""
    n_arm, r_arm = Q_arm.shape
    d_arm = float(n_arm - r_arm)
    # Row residual diagonal: (I - Q Q^T)_ii = 1 - ||Q_i||^2
    res_diag = np.maximum(1.0 - np.sum(Q_arm * Q_arm, axis=1), 0.0)
    d_p = np.bincount(cl_arm_inv, weights=res_diag, minlength=n_cl_arm)
    h_p = d_p / max(d_arm, 1e-12)
    return d_p, h_p


def _arm_unclustered_or_cr2_var(
    psi_z: np.ndarray,
    Q_arm: np.ndarray,
    d_arm: float,
    cl_arm_inv: np.ndarray | None,
    n_cl_arm: int,
) -> tuple[float, float, float, bool]:
    """Compute exact arm Fisher-z variance and Bell-McCaffrey Satterthwaite df.

    Depends strictly on residual projection ``d_arm`` (invariant to saturated nuisance dummies).
    """
    n_arm = psi_z.size
    if cl_arm_inv is None:
        df_v = max(d_arm - 1.0, 1.0)
        # Invariant to zero-residual dummy observations: sum(psi_z^2) / (d * (d - 1))
        v_emp = float(np.sum(psi_z * psi_z)) / (d_arm * df_v)
        return v_emp, df_v, d_arm, True

    if n_cl_arm < 2:
        return math.nan, 0.0, 0.0, False

    d_p, h_p = _cluster_proj_leverages(Q_arm, cl_arm_inv, n_cl_arm)
    active_cl = d_p > 1e-10
    n_act = int(np.sum(active_cl))
    if n_act < 2 or np.any(h_p[active_cl] >= 1.0 - 1e-8):
        return math.nan, 0.0, 0.0, False

    u_p = np.bincount(cl_arm_inv, weights=psi_z, minlength=n_cl_arm)
    denom = np.maximum(1.0 - h_p, 1e-8)
    v_cr2 = float(np.sum(np.where(active_cl, (u_p * u_p) / denom, 0.0))) / (d_arm * d_arm)

    # Exact Bell-McCaffrey Satterthwaite df for cluster-aggregated residual scores
    a_p = np.where(active_cl, d_p / ((d_arm * d_arm) * denom), 0.0)
    tr_g = float(np.sum(a_p * (1.0 - h_p)))
    ah = float(np.sum(a_p * h_p))
    tr_g2 = float(np.sum(a_p * a_p * (1.0 - 2.0 * h_p)) + ah * ah)
    df_bm = (tr_g * tr_g) / tr_g2 if (tr_g > 0.0 and tr_g2 > 1e-30 * tr_g * tr_g) else 1.0
    df_cap = min(max(float(n_act - 1), 1.0), max(d_arm, 1.0))
    df_bm = float(np.clip(df_bm, 1.0, df_cap))
    return v_cr2, df_bm, min(d_arm, float(n_act)), True


def test_coexpression_rewiring(
    residuals: Any,
    gene_names: Sequence[Any] | np.ndarray,
    gene_sets: Mapping[str, Iterable[Any]],
    groups: Sequence[Any] | np.ndarray,
    contrast_groups: tuple[Any, Any] = (0, 1),
    *,
    design_X: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    min_set_size: int = 5,
    max_set_size: int = 500,
    eb_mode: str = "upward_safe",
    huber_clip: float = 3.0,
) -> dict[str, object]:
    """Detect pathway co-expression rewiring ``delta_rho = rho_alt - rho_ref`` in ``O(m * N)`` time.

    Standardizes each gene separately within each arm (cancelling pure mean shifts and pure
    individual-gene variance shifts identically), guards against single-sample artifacts via
    Huber M-location/scale and clipping, computes the exact average pairwise Pearson
    correlation ``rho_k`` and its ``O(m * n_k)`` gene-specific influence function without
    forming any ``m x m`` matrix, and tests ``delta_rho`` via Fisher-z variance-stabilized
    Welch / Bell-McCaffrey CR2 + deduplicated Smyth EB variance moderation across pathways.

    Parameters
    ----------
    residuals : array-like or sparse matrix of shape (G, N)
        Gene-by-sample log-normalized expression or residual matrix.
    gene_names : sequence of length G
        Gene identifiers aligned to the rows of ``residuals``.
    gene_sets : Mapping[str, Iterable]
        Pathway dictionary ``{pathway_name: iterable_of_genes}``.
    groups : sequence of length N
        Sample group labels identifying the two arms in ``contrast_groups``.
    contrast_groups : tuple(ref_group, alt_group), default (0, 1)
        Pair ``(ref, alt)`` of group labels; computes ``delta_rho = rho_alt - rho_ref``.
    design_X : ndarray of shape (N, F), optional
        Optional nuisance covariate matrix projected out separately within each arm.
    clusters : ndarray of shape (N,), optional
        Optional donor/subject/batch cluster IDs for exact Bell-McCaffrey CR2 variance
        (automatically handles both unpaired and cross-arm paired donor clusters).
    min_set_size, max_set_size : int, default 5, 500
        Inclusive overlap-size bounds for pathways within the valid gene universe.
    eb_mode : {"upward_safe", "two_sided"}, default "upward_safe"
        Smyth (2004) empirical Bayes variance moderation mode across unique pathways.
    huber_clip : float, default 3.0
        Huber clipping / outlier-guard threshold on standardized residuals (``np.inf`` disables).

    Returns
    -------
    dict[str, object]
        Dictionary with keys:
        ``pathway_names``, ``set_size``, ``rho_ref``, ``rho_alt``, ``delta_rho``,
        ``se_delta_rho``, ``t_stat``, ``df_eff``, ``p_rewire``, ``q_rewire``, ``testable``.
    """
    from ..multicontrast import _smyth_eb_parameters_pure, _student_t_two_sided_p

    if eb_mode not in ("upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'upward_safe' or 'two_sided', got {eb_mode!r}.")
    if isinstance(min_set_size, (bool, np.bool_)) or not isinstance(
        min_set_size, (int, np.integer)
    ):
        raise ValueError(f"min_set_size must be an integer >= 2, got {min_set_size!r}.")
    if isinstance(max_set_size, (bool, np.bool_)) or not isinstance(
        max_set_size, (int, np.integer)
    ):
        raise ValueError(
            f"max_set_size ({max_set_size!r}) must be an integer >= min_set_size ({min_set_size!r})."
        )
    min_sz = int(min_set_size)
    max_sz = int(max_set_size)
    if min_sz < 2:
        raise ValueError(f"min_set_size must be an integer >= 2, got {min_set_size!r}.")
    if max_sz < min_sz:
        raise ValueError(
            f"max_set_size ({max_set_size!r}) must be an integer >= min_set_size ({min_set_size!r})."
        )

    if isinstance(huber_clip, (bool, np.bool_)):
        raise ValueError("huber_clip must be a positive float or inf.")
    hclip = float(huber_clip)
    if math.isnan(hclip) or hclip <= 0.0:
        raise ValueError(f"huber_clip must be > 0 (or inf), got {huber_clip!r}.")

    # Accept sparse matrices, NumPy arrays, or standard Python nested lists
    if _is_sparse_matrix(residuals):
        res_mat: Any = residuals.tocsr()
        G, N = int(res_mat.shape[0]), int(res_mat.shape[1])
    else:
        if np.ma.is_masked(residuals):
            raise ValueError("residuals must not be a masked array.")
        res_arr = np.asarray(residuals, dtype=np.float64)
        if res_arr.ndim != 2:
            raise ValueError(f"residuals must be a 2D matrix of shape (G, N), got {res_arr.shape}.")
        res_mat = res_arr
        G, N = int(res_arr.shape[0]), int(res_arr.shape[1])

    names, valid_name = _clean_gene_names(gene_names)
    if len(names) != G:
        raise ValueError(f"len(gene_names)={len(names)} must match residuals rows G={G}.")
    if not isinstance(gene_sets, Mapping):
        raise ValueError("gene_sets must be a mapping {pathway_name: iterable_of_genes}.")

    if not isinstance(contrast_groups, (tuple, list)) or len(contrast_groups) != 2:
        raise ValueError("contrast_groups must be a 2-tuple (ref_group, alt_group).")
    ref_label, alt_label = contrast_groups[0], contrast_groups[1]
    if ref_label == alt_label:
        raise ValueError("contrast_groups must specify two distinct group labels.")

    grp_arr = np.asarray(groups, dtype=object)
    if grp_arr.ndim != 1 or grp_arr.size != N:
        raise ValueError(f"groups must be 1D of length N={N}, got shape {grp_arr.shape}.")

    idx_ref = np.array([i for i, v in enumerate(grp_arr) if v == ref_label], dtype=np.int64)
    idx_alt = np.array([i for i, v in enumerate(grp_arr) if v == alt_label], dtype=np.int64)
    n_ref = int(idx_ref.size)
    n_alt = int(idx_alt.size)
    if n_ref < 3 or n_alt < 3:
        raise ValueError(
            f"Each arm in contrast_groups={contrast_groups!r} requires at least 3 samples "
            f"(got n_ref={n_ref}, n_alt={n_alt})."
        )

    X_arr: np.ndarray | None = None
    if design_X is not None:
        X_arr = np.asarray(design_X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.ndim != 2 or X_arr.shape[0] != N:
            raise ValueError(f"design_X must have shape ({N}, F), got {X_arr.shape}.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("design_X must contain only finite values.")

    cl_inv_all: np.ndarray | None = None
    if clusters is not None:
        cl_uniq, cl_inv_all = factor_ids(clusters, "clusters")
        if len(cl_inv_all) != N:
            raise ValueError(f"clusters length ({len(cl_inv_all)}) must match N={N}.")
        if len(cl_uniq) < 2:
            raise ValueError("clusters must contain at least 2 distinct clusters.")

    # Build within-arm intercept-augmented orthonormal bases Q_ref, Q_alt
    if X_arr is not None:
        Q_ref, _ = _orthonormal_col_basis(np.column_stack([np.ones(n_ref), X_arr[idx_ref]]))
        Q_alt, _ = _orthonormal_col_basis(np.column_stack([np.ones(n_alt), X_arr[idx_alt]]))
    else:
        Q_ref = np.full((n_ref, 1), 1.0 / math.sqrt(float(n_ref)), dtype=np.float64)
        Q_alt = np.full((n_alt, 1), 1.0 / math.sqrt(float(n_alt)), dtype=np.float64)

    d_ref = n_ref - Q_ref.shape[1]
    d_alt = n_alt - Q_alt.shape[1]

    # Collect ONLY gene symbols referenced by at least one pathway (avoids densifying unused rows!)
    needed_syms: set[str] = set()
    parsed_sets: list[tuple[str, list[str]]] = []
    for pname, raw_members in gene_sets.items():
        if raw_members is None:
            continue
        seen_s: set[str] = set()
        syms: list[str] = []
        for raw_g in raw_members:
            if raw_g is None:
                continue
            if isinstance(raw_g, (float, np.floating)) and np.isnan(raw_g):
                continue
            sym = str(raw_g).strip()
            if sym and sym not in seen_s:
                seen_s.add(sym)
                syms.append(sym)
                needed_syms.add(sym)
        if len(syms) >= min_sz:
            parsed_sets.append((str(pname), syms))

    # Extract all candidate rows matching needed_syms (keeping duplicate copies until validity is checked!)
    cand_rows = np.array(
        [g for g in range(G) if valid_name[g] and names[g] in needed_syms],
        dtype=np.int64,
    )
    if cand_rows.size == 0 or not parsed_sets:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "pathway_names": [],
            "set_size": np.empty(0, dtype=np.int64),
            "rho_ref": empty_f.copy(),
            "rho_alt": empty_f.copy(),
            "delta_rho": empty_f.copy(),
            "se_delta_rho": empty_f.copy(),
            "t_stat": empty_f.copy(),
            "df_eff": empty_f.copy(),
            "p_rewire": empty_f.copy(),
            "q_rewire": empty_f.copy(),
            "testable": np.empty(0, dtype=bool),
        }

    # Extract only the two active arm column subsets (never densifying unrelated columns!)
    arm_cols = np.concatenate([idx_ref, idx_alt])
    if _is_sparse_matrix(res_mat):
        sub_mat = np.asarray(res_mat[cand_rows, :][:, arm_cols].toarray(), dtype=np.float64)
    else:
        sub_mat = np.asarray(res_mat[np.ix_(cand_rows, arm_cols)], dtype=np.float64)
    R_ref = sub_mat[:, :n_ref]
    R_alt = sub_mat[:, n_ref:]

    Z_ref_c, U_ref_c, ok_ref_c = _robust_within_arm_z(R_ref, Q_ref, huber_clip=hclip)
    Z_alt_c, U_alt_c, ok_alt_c = _robust_within_arm_z(R_alt, Q_alt, huber_clip=hclip)
    cand_ok = ok_ref_c & ok_alt_c

    # Deduplicate duplicate gene symbols strictly by FIRST VALID occurrence (matches run_pathway_enrichment)
    name_to_local: dict[str, int] = {}
    for local_i, orig_g in enumerate(cand_rows):
        if cand_ok[local_i]:
            sym = names[int(orig_g)]
            if sym not in name_to_local:
                name_to_local[sym] = local_i

    pathway_names: list[str] = []
    pathway_indices: list[np.ndarray] = []
    for pname, syms in parsed_sets:
        idxs = [name_to_local[s] for s in syms if s in name_to_local]
        m_ov = len(idxs)
        if min_sz <= m_ov <= max_sz:
            pathway_names.append(pname)
            pathway_indices.append(np.array(idxs, dtype=np.int64))

    K = len(pathway_names)
    if K == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "pathway_names": [],
            "set_size": np.empty(0, dtype=np.int64),
            "rho_ref": empty_f.copy(),
            "rho_alt": empty_f.copy(),
            "delta_rho": empty_f.copy(),
            "se_delta_rho": empty_f.copy(),
            "t_stat": empty_f.copy(),
            "df_eff": empty_f.copy(),
            "p_rewire": empty_f.copy(),
            "q_rewire": empty_f.copy(),
            "testable": np.empty(0, dtype=bool),
        }

    # Prepare cluster index mappings within arms and detect cross-arm pairing
    cl_ref_inv: np.ndarray | None = None
    cl_alt_inv: np.ndarray | None = None
    n_cl_ref = n_ref
    n_cl_alt = n_alt
    paired_clusters = False
    cl_union_ref: np.ndarray | None = None
    cl_union_alt: np.ndarray | None = None
    n_cl_union = 0
    if cl_inv_all is not None:
        c_ref_raw = cl_inv_all[idx_ref]
        c_alt_raw = cl_inv_all[idx_alt]
        u_ref_cl, cl_ref_inv = np.unique(c_ref_raw, return_inverse=True)
        u_alt_cl, cl_alt_inv = np.unique(c_alt_raw, return_inverse=True)
        n_cl_ref = int(u_ref_cl.size)
        n_cl_alt = int(u_alt_cl.size)
        shared_cl = np.intersect1d(u_ref_cl, u_alt_cl)
        if shared_cl.size > 0:
            paired_clusters = True
            u_union = np.union1d(u_ref_cl, u_alt_cl)
            n_cl_union = int(u_union.size)
            cl_union_ref = np.searchsorted(u_union, c_ref_raw)
            cl_union_alt = np.searchsorted(u_union, c_alt_raw)

    set_size = np.array([idx.size for idx in pathway_indices], dtype=np.int64)
    rho_ref = np.full(K, np.nan, dtype=np.float64)
    rho_alt = np.full(K, np.nan, dtype=np.float64)
    delta_rho = np.full(K, np.nan, dtype=np.float64)
    z_diff = np.full(K, np.nan, dtype=np.float64)
    var_z_emp = np.full(K, np.nan, dtype=np.float64)
    var_z_raw = np.full(K, np.nan, dtype=np.float64)
    var_z_null = np.full(K, np.nan, dtype=np.float64)
    var_rho_raw = np.full(K, np.nan, dtype=np.float64)
    floor_bound = np.zeros(K, dtype=bool)
    df_raw = np.full(K, np.nan, dtype=np.float64)
    testable = np.zeros(K, dtype=bool)

    arms_df_ok = (d_ref >= 2) and (d_alt >= 2)

    for k_idx, g_idx in enumerate(pathway_indices):
        if not arms_df_ok:
            continue
        m_k = int(g_idx.size)
        r_a, z_a, psi_za, da = _arm_coexpr_pathway_stats(
            Z_ref_c[g_idx], U_ref_c[g_idx], Q_ref, huber_clip=hclip
        )
        r_b, z_b, psi_zb, db = _arm_coexpr_pathway_stats(
            Z_alt_c[g_idx], U_alt_c[g_idx], Q_alt, huber_clip=hclip
        )
        rho_ref[k_idx] = r_a
        rho_alt[k_idx] = r_b
        delta_rho[k_idx] = r_b - r_a
        z_diff[k_idx] = z_b - z_a

        va_emp, dfa, floor_da, ok_a = _arm_unclustered_or_cr2_var(
            psi_za, Q_ref, da, cl_ref_inv, n_cl_ref
        )
        vb_emp, dfb, floor_db, ok_b = _arm_unclustered_or_cr2_var(
            psi_zb, Q_alt, db, cl_alt_inv, n_cl_alt
        )
        if not (ok_a and ok_b):
            continue

        r_mid = 0.5 * (r_a + r_b)
        fl_a = _gauss_fisher_z_floor(max(r_a, r_mid), m_k, floor_da)
        fl_b = _gauss_fisher_z_floor(max(r_b, r_mid), m_k, floor_db)
        ja = max(1.0 - r_a * r_a, 1e-6)
        jb = max(1.0 - r_b * r_b, 1e-6)

        if paired_clusters and cl_union_ref is not None and cl_union_alt is not None:
            # Joint residual-space cluster leverages & paired Bell-McCaffrey Satterthwaite df
            d_pa, h_ra = _cluster_proj_leverages(Q_ref, cl_union_ref, n_cl_union)
            d_pb, h_rb = _cluster_proj_leverages(Q_alt, cl_union_alt, n_cl_union)
            if np.any(h_ra >= 1.0 - 1e-8) or np.any(h_rb >= 1.0 - 1e-8):
                continue
            u_pa = np.bincount(cl_union_ref, weights=psi_za, minlength=n_cl_union)
            u_pb = np.bincount(cl_union_alt, weights=psi_zb, minlength=n_cl_union)
            sa = u_pa / (da * np.sqrt(np.maximum(1.0 - h_ra, 1e-8)))
            sb = u_pb / (db * np.sqrt(np.maximum(1.0 - h_rb, 1e-8)))
            d_p = sb - sa
            v_emp_tot = float(np.sum(d_p * d_p))

            # Covariance-aware paired null floor (vanishes cleanly when paired arms are identical!)
            norm_a = float(np.linalg.norm(sa))
            norm_b = float(np.linalg.norm(sb))
            if norm_a > 1e-18 and norm_b > 1e-18:
                r_pair = float(np.clip(np.dot(sa, sb) / (norm_a * norm_b), -1.0, 1.0))
            elif abs(z_b - z_a) <= 1e-15 and v_emp_tot <= 1e-30:
                r_pair = 1.0
            else:
                r_pair = 0.0
            fl_tot = max(0.0, fl_a + fl_b - 2.0 * max(r_pair, 0.0) * math.sqrt(fl_a * fl_b))
            v_tot = max(v_emp_tot, fl_tot)
            floor_bound[k_idx] = v_emp_tot < fl_tot

            # Exact joint cluster Bell-McCaffrey Satterthwaite df (handles unequal cluster sizes!)
            denom_ra = np.maximum(1.0 - h_ra, 1e-8)
            denom_rb = np.maximum(1.0 - h_rb, 1e-8)
            aa = d_pa / ((da * da) * denom_ra)
            ab = d_pb / ((db * db) * denom_rb)
            # Working-model joint Gram diagonal and cross-terms
            w_p = aa * (1.0 - h_ra) + ab * (1.0 - h_rb)
            tr_g = float(np.sum(w_p))
            # Exact tr(G_joint^2) under arm-independent working covariance (upper bound on leverage)
            tr_ga2 = float(np.sum(aa * aa * (1.0 - 2.0 * h_ra)) + (np.sum(aa * h_ra) ** 2))
            tr_gb2 = float(np.sum(ab * ab * (1.0 - 2.0 * h_rb)) + (np.sum(ab * h_rb) ** 2))
            tr_gab = float(np.sum((aa * (1.0 - h_ra)) * (ab * (1.0 - h_rb))))
            tr_g2 = max(tr_ga2 + tr_gb2 + 2.0 * tr_gab, 0.0)
            df_bm = (tr_g * tr_g) / tr_g2 if (tr_g > 0.0 and tr_g2 > 1e-30 * tr_g * tr_g) else 1.0
            n_act_union = int(np.sum((d_pa > 1e-10) | (d_pb > 1e-10)))
            df_tot = float(np.clip(df_bm, 1.0, max(float(n_act_union - 1), 1.0)))

            # Delta-method raw-rho variance preserving paired covariance
            d_rho_p = jb * sb - ja * sa
            v_rho_emp = float(np.sum(d_rho_p * d_rho_p))
            v_rho_fl = max(
                0.0,
                ja * ja * fl_a + jb * jb * fl_b - 2.0 * max(r_pair, 0.0) * ja * jb * math.sqrt(fl_a * fl_b),
            )
            var_rho_raw[k_idx] = max(v_rho_emp, v_rho_fl)
            var_z_emp[k_idx] = v_emp_tot
            var_z_null[k_idx] = max(fl_tot, 1e-18)
        else:
            v_emp_tot = va_emp + vb_emp
            va = max(va_emp, fl_a)
            vb = max(vb_emp, fl_b)
            v_tot = va + vb
            floor_bound[k_idx] = (va_emp < fl_a) or (vb_emp < fl_b)
            denom_df = (va * va) / max(dfa, 1.0) + (vb * vb) / max(dfb, 1.0)
            df_tot = (v_tot * v_tot) / denom_df if (v_tot > 0.0 and denom_df > 1e-30 * v_tot * v_tot) else 1.0
            df_tot = float(np.clip(df_tot, 1.0, dfa + dfb))

            var_rho_raw[k_idx] = ja * ja * va + jb * jb * vb
            var_z_emp[k_idx] = v_emp_tot
            var_z_null[k_idx] = fl_a + fl_b

        if math.isfinite(v_tot) and v_tot >= 0.0 and math.isfinite(df_tot) and df_tot > 0.0:
            var_z_raw[k_idx] = v_tot
            df_raw[k_idx] = df_tot
            testable[k_idx] = True

    # Deduplicated, unfloored Smyth (2004) EB variance moderation (only when min(d_ref, d_alt) >= 4!)
    var_z_post = var_z_raw.copy()
    var_rho_post = var_rho_raw.copy()
    df_eff = df_raw.copy()
    n_test = int(np.sum(testable))

    if n_test >= 10 and min(d_ref, d_alt) >= 4:
        # Deduplicate pathways by exact gene-set membership before estimating prior (d0, s0)
        seen_sets: set[frozenset[int]] = set()
        eb_fit_idx: list[int] = []
        for k_i in np.flatnonzero(testable):
            if (var_z_emp[k_i] > 1e-18) and (var_z_null[k_i] > 1e-18):
                sig_key = frozenset(int(x) for x in pathway_indices[k_i])
                if sig_key not in seen_sets:
                    seen_sets.add(sig_key)
                    eb_fit_idx.append(int(k_i))

        if len(eb_fit_idx) >= 10:
            fit_arr = np.array(eb_fit_idx, dtype=np.int64)
            med_df = float(np.median(df_raw[fit_arr]))
            if med_df < 30.0:
                ratio_fit = np.maximum(var_z_emp[fit_arr] / var_z_null[fit_arr], 1e-6)
                d_fit = df_raw[fit_arr]
                d0, s0, _ = _smyth_eb_parameters_pure(ratio_fit, d_fit)
                prior_df = min(float(d0), 10.0, 2.0 * med_df)

                t_idx = np.flatnonzero(testable)
                d_t = df_raw[t_idx]
                ratio_all = np.maximum(
                    var_z_raw[t_idx] / np.maximum(var_z_null[t_idx], 1e-18), 1e-6
                )
                log_ratio_prior = np.log(max(float(s0), 1e-12)) - np.log(ratio_all)
                log_mod = (
                    np.logaddexp(np.log(d_t), np.log(prior_df) + log_ratio_prior)
                    - np.log(d_t + prior_df)
                )
                if eb_mode == "two_sided":
                    scale_v = np.exp(log_mod)
                    var_z_post[t_idx] = var_z_raw[t_idx] * scale_v
                    var_rho_post[t_idx] = var_rho_raw[t_idx] * scale_v
                    df_eff[t_idx] = d_t + prior_df
                else:
                    # upward_safe: only inflate variance upward; never award extra df to floor-bound rows
                    up_mod = np.maximum(0.0, log_mod)
                    scale_v = np.exp(up_mod)
                    var_z_post[t_idx] = var_z_raw[t_idx] * scale_v
                    var_rho_post[t_idx] = var_rho_raw[t_idx] * scale_v
                    not_fl = ~floor_bound[t_idx]
                    df_add = np.where(not_fl & (log_ratio_prior > 0.0), prior_df, 0.0)
                    df_eff[t_idx] = d_t + df_add

    t_stat = np.full(K, np.nan, dtype=np.float64)
    se_delta_rho = np.full(K, np.nan, dtype=np.float64)
    p_rewire = np.full(K, np.nan, dtype=np.float64)

    if n_test > 0:
        t_idx = np.flatnonzero(testable)
        vz_v = var_z_post[t_idx]
        zd = z_diff[t_idx]
        se_z = np.sqrt(np.maximum(vz_v, 0.0))
        tv = np.zeros_like(zd)
        pos_se = se_z > 1e-15
        tv[pos_se] = zd[pos_se] / se_z[pos_se]
        nz_zero_se = (~pos_se) & (np.abs(zd) > 1e-15)
        tv[nz_zero_se] = np.where(zd[nz_zero_se] > 0.0, np.inf, -np.inf)
        t_stat[t_idx] = tv
        se_delta_rho[t_idx] = np.sqrt(np.maximum(var_rho_post[t_idx], 0.0))
        # Pure-Python TOMS 708 Student-t survival (100% zero SciPy even without native core!)
        p_rewire[t_idx] = _student_t_two_sided_p(tv, df_eff[t_idx])

    return {
        "pathway_names": pathway_names,
        "set_size": set_size,
        "rho_ref": rho_ref,
        "rho_alt": rho_alt,
        "delta_rho": delta_rho,
        "se_delta_rho": se_delta_rho,
        "t_stat": t_stat,
        "df_eff": df_eff,
        "p_rewire": p_rewire,
        "q_rewire": bh_adjust(p_rewire),
        "testable": testable,
    }


test_coexpression_rewiring.__test__ = False  # type: ignore[attr-defined]

