"""Composition Deconvolution & Collinearity-Guarded Lineage Adjustment Plugin for quickmaffs.

Addresses tissue-composition and cellular-mixture confounding in bulk RNA-seq:
  1. `score_lineage_panels`: library/size-factor normalized log2(CPM + 1) panel scores with
     matched/missing gene tracking (e.g., CNS syn6/astro/oligo/opc/myeloid/vasc or tumor CAF/immune).
  2. `nnls_deconvolve`: fast NNLS cell-type fraction estimation from a single-cell or sorted
     reference signature matrix, returning normalized fractions summing to 1, per-sample R^2,
     and shared gene count.
  3. `collinearity_guarded_covariates`: exact OLS VIF screening against X_primary (and iteratively
     among retained covariates) to automatically reject covariates collinear with the biological
     contrast (e.g., proliferation markers MKI67/TOP2A when testing is_tumor) while retaining
     non-collinear lineage/microenvironment markers.
  4. `caliper_propensity_match`: optimal 1:1 common-support caliper matching via the Hungarian
     algorithm (`scipy.optimize.linear_sum_assignment`), aggregating to donor/cluster means first
     when `cluster_ids` is supplied and reporting pre/post standardized mean difference (SMD).
  5. `run_composition_controlled_de`: end-to-end tri-model pipeline running unadjusted `quickmaffs`,
     collinearity-guarded lineage-adjusted `quickmaffs`, and optional caliper-matched `quickmaffs`,
     assigning per-gene attribution labels (`cell_intrinsic`, `composition_confounded`,
     `scale_fragile`, `not_significant`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
import math
from pathlib import Path

import numpy as np

from .oncology import _validate_bool_mask
from ..huber_nb import fit_huber_nb_glm
from .._identifiers import _validate_fit_params, id_key, identifier_values
from ..inference import _validate_unit_ids, bh_adjust
from ..scale import (
    dispersion_unbiased_size_factors,
    scale_propagate_from_fit,
)

def _nnls_pure(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Lawson-Hanson active-set non-negative least squares in pure NumPy (zero SciPy)."""
    a = np.asarray(A, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64).ravel()
    m, k = a.shape
    x = np.zeros(k, dtype=np.float64)
    if m == 0 or k == 0:
        return x
    passive = np.zeros(k, dtype=bool)
    a_norm = float(np.max(np.abs(a)))
    y_norm = float(np.max(np.abs(y)))
    if a_norm == 0.0 or y_norm == 0.0:
        return x
    eps = np.finfo(np.float64).eps
    max_outer = max(10 * k, 100)
    for _ in range(max_outer):
        resid = y - a @ x
        grad = a.T @ resid
        grad_masked = np.where(passive, -np.inf, grad)
        j = int(np.argmax(grad_masked))
        r_norm = float(np.max(np.abs(resid)))
        # Residual-scaled tolerance matches Lawson-Hanson/SciPy on ill-conditioned exact mixtures
        tol = 10.0 * eps * max(m, k) * a_norm * r_norm
        if not np.isfinite(grad_masked[j]) or grad_masked[j] <= tol:
            break
        passive[j] = True
        progressed = False
        for _inner in range(max_outer):
            if not np.any(passive):
                break
            s = np.zeros(k, dtype=np.float64)
            s[passive] = np.linalg.lstsq(a[:, passive], y, rcond=None)[0]
            neg = passive & (s <= 0.0)
            if not np.any(neg):
                x = s
                progressed = True
                break
            denom = x[neg] - s[neg]
            step = float(
                np.min(
                    np.divide(
                        x[neg],
                        denom,
                        out=np.zeros_like(denom),
                        where=denom > 0.0,
                    )
                )
            )
            if step <= 0.0:
                # Entering variable cannot take positive step; drop it and stop to avoid cycling
                passive[j] = False
                break
            x = x + step * (s - x)
            x[x < 0.0] = 0.0
            passive &= x > 0.0
            x[~passive] = 0.0
            progressed = True
        if not progressed:
            break
    return np.maximum(x, 0.0)


def _linear_sum_assignment_pure(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hungarian / Jonker-Volgenant shortest-augmenting-path linear sum assignment (zero SciPy)."""
    c_in = np.asarray(cost_matrix, dtype=np.float64)
    if c_in.ndim != 2:
        raise ValueError(f"cost_matrix must be 2D, got shape {c_in.shape}.")
    if np.any(np.isnan(c_in)) or np.any(np.isneginf(c_in)):
        raise ValueError("cost matrix contains invalid numeric entries.")
    n_rows, n_cols = c_in.shape
    if n_rows == 0 or n_cols == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    transposed = n_rows > n_cols
    c = c_in.T if transposed else c_in
    nr, nc = c.shape
    fin = np.isfinite(c)
    if np.any(~np.any(fin, axis=1)):
        raise ValueError("cost matrix is infeasible.")
    # Scale finite costs into [-1, 1] so row shifts and dual potentials can never overflow
    c_scale = float(np.max(np.abs(c[fin])))
    if c_scale > 0.0:
        c_work = np.where(fin, c / c_scale, np.inf)
    else:
        c_work = np.where(fin, 0.0, np.inf)
    row_min = np.min(c_work, axis=1)
    c_shift = np.where(fin, c_work - row_min[:, None], np.inf)

    u = np.zeros(nr + 1, dtype=np.float64)
    v = np.zeros(nc + 1, dtype=np.float64)
    p = np.zeros(nc + 1, dtype=np.int64)
    way = np.zeros(nc + 1, dtype=np.int64)

    for i in range(1, nr + 1):
        p[0] = i
        j0 = 0
        minv = np.full(nc + 1, np.inf, dtype=np.float64)
        used = np.zeros(nc + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            row_i0 = c_shift[i0 - 1]
            u_i0 = u[i0]
            # Vectorized potential slack update over unused columns 1..nc
            unused_cols = np.flatnonzero(~used[1:]) + 1
            cur = row_i0[unused_cols - 1] - u_i0 - v[unused_cols]
            better = cur < minv[unused_cols]
            if np.any(better):
                upd = unused_cols[better]
                minv[upd] = cur[better]
                way[upd] = j0
            best_idx = int(np.argmin(minv[unused_cols]))
            j1 = int(unused_cols[best_idx])
            delta = float(minv[j1])
            if not math.isfinite(delta):
                raise ValueError("cost matrix is infeasible.")
            used_idx = np.flatnonzero(used)
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[unused_cols] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = np.empty(nr, dtype=np.int64)
    for j in range(1, nc + 1):
        if p[j] > 0:
            col_for_row[int(p[j]) - 1] = j - 1
    if not np.all(fin[np.arange(nr), col_for_row]):
        raise ValueError("cost matrix is infeasible.")
    rows_out = np.arange(nr, dtype=np.int64)
    cols_out = col_for_row
    if transposed:
        order = np.argsort(cols_out, kind="mergesort")
        return cols_out[order], rows_out[order]
    return rows_out, cols_out


_LINALG_LIB: ctypes.CDLL | None = None
_LINALG_SEARCHED = False


def _load_linalg_lib() -> ctypes.CDLL | None:
    """Lazily load compiled C++17 OpenMP `libquickmaffs_linalg` shared library."""
    global _LINALG_LIB, _LINALG_SEARCHED
    if _LINALG_SEARCHED:
        return _LINALG_LIB
    _LINALG_SEARCHED = True
    from .._native_loader import find_native_library

    cand = find_native_library(
        "libquickmaffs_linalg.so",
        env_var="QUICKMAFFS_LINALG_SO",
        required_symbol="quickmaffs_huber_nnls_batch_f64",
    )
    if cand is not None:
        lib = ctypes.CDLL(str(cand))
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        lib.quickmaffs_huber_nnls_batch_f64.argtypes = [
            c_f64_p,          # A (M, K)
            c_f64_p,          # B (M, N)
            ctypes.c_size_t,  # M
            ctypes.c_size_t,  # K
            ctypes.c_size_t,  # N
            ctypes.c_double,  # c_huber
            ctypes.c_size_t,  # max_irls_iter
            ctypes.c_size_t,  # n_threads
            c_f64_p,          # out_W (N, K)
            c_f64_p,          # out_R2 (N,)
        ]
        lib.quickmaffs_huber_nnls_batch_f64.restype = ctypes.c_int
        _LINALG_LIB = lib
        return _LINALG_LIB
    return None


def huber_nnls_batch(
    A: np.ndarray,
    B: np.ndarray,
    c_huber: float = float("inf"),
    max_irls_iter: int = 25,
    n_threads: int = 0,
    use_native: bool = True,
    backend: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Solve batched (optionally Huberized IRLS) NNLS for `N` columns of `B` against `A`.

    Parameters
    ----------
    A : ndarray of shape (M, K)
        Signature / design matrix.
    B : ndarray of shape (M, N)
        Target bulk expression columns.
    c_huber : float, default inf
        Huber tuning constant. Non-finite or `<= 0` runs exact L2 Lawson-Hanson NNLS.
        Finite `c_huber > 0` (e.g. `1.8`) runs MAD-scaled Huber IRLS-NNLS.
    max_irls_iter : int, default 25
        Maximum Huber IRLS iterations per sample.
    n_threads : int, default 0
        OpenMP thread count (`0` = all available cores).
    use_native : bool, default True
        Use compiled `libquickmaffs_linalg.so` when available; fall back to SciPy otherwise.

    backend : {"cpp", "python"}, optional
        Select a solver explicitly.

    Returns
    -------
    raw_weights : ndarray of shape (N, K)
    r2 : ndarray of shape (N,)
    backend_used : str ("native" or "python")
    """
    A_c = np.ascontiguousarray(A, dtype=np.float64)
    if isinstance(c_huber, (bool, np.bool_)) or np.isnan(float(c_huber)):
        raise ValueError(f"c_huber must be a non-NaN real number or inf, got {c_huber!r}.")
    _validate_fit_params(max_iter=max_irls_iter, n_threads=n_threads)
    B_c = np.ascontiguousarray(B, dtype=np.float64)
    if A_c.ndim != 2 or B_c.ndim != 2 or A_c.shape[0] != B_c.shape[0]:
        raise ValueError(f"Incompatible shapes for NNLS: A={A_c.shape}, B={B_c.shape}.")
    M, K = A_c.shape
    N = B_c.shape[1]

    raw_weights = np.zeros((N, K), dtype=np.float64)
    r2 = np.zeros(N, dtype=np.float64)
    if backend not in (None, "cpp", "native", "python"):
        raise ValueError("Unknown NNLS backend.")
    use_cpp = backend in ("cpp", "native") or (backend is None and use_native)
    if M == 0 or N == 0 or K == 0:
        return raw_weights, r2, "native" if use_cpp else (backend or "python")

    if not np.all(np.isfinite(A_c)):
        raise ValueError("Signature/design matrix A contains NaN or Inf entries.")

    lib = _load_linalg_lib() if use_cpp else None
    if backend in ("cpp", "native") and lib is None:
        raise RuntimeError("C++ NNLS library is unavailable.")
    if lib is not None:
        rc = lib.quickmaffs_huber_nnls_batch_f64(
            A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            B_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(M),
            int(K),
            int(N),
            float(c_huber),
            int(max_irls_iter),
            int(n_threads),
            raw_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            r2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"quickmaffs_huber_nnls_batch_f64 failed with status {rc}")
        return raw_weights, r2, "native"

    def solve(a, b):
        return _nnls_pure(a, b)

    # Column-equilibrate A_c for scale-invariant Python fallback parity with native solver
    col_max = np.max(np.abs(A_c), axis=0)
    col_norm = np.zeros(K, dtype=np.float64)
    A_eq = np.zeros_like(A_c)
    nz_col = col_max > 0.0
    if np.any(nz_col):
        A_scaled = A_c[:, nz_col] / col_max[None, nz_col]
        col_norm[nz_col] = np.sqrt(np.sum(A_scaled * A_scaled, axis=0))
        A_eq[:, nz_col] = A_scaled / col_norm[None, nz_col]

    def _robust_b_scale(bi_vec: np.ndarray) -> float:
        ab = np.abs(bi_vec)
        s_ref = float(np.median(ab))
        if s_ref > 0.0:
            return s_ref
        if M >= 4:
            ab_s = np.sort(ab)
            s_ref = float(ab_s[(3 * (M - 1)) // 4])
            if s_ref > 0.0:
                return s_ref
        pos = np.sort(ab[ab > 0.0])
        if len(pos) == 0:
            return 0.0
        return float(pos[(len(pos) - 1) // 2])

    use_huber = np.isfinite(c_huber) and (c_huber > 0.0) and (max_irls_iter > 0)
    def fit_r2(response, pred, weights=None):
        diff = response - response[0]
        centered = diff - np.average(diff, weights=weights)
        peak = np.max(abs(centered))
        if peak == 0:
            return 0.
        return 1. - np.average(((response - pred) / peak)**2, weights=weights) / np.average(
            (centered / peak)**2, weights=weights)

    for i in range(N):
        bi = B_c[:, i]
        if not np.all(np.isfinite(bi)):
            r2[i] = 0.0
            continue
        max_abs_b = float(np.max(np.abs(bi)))
        if max_abs_b <= 0.0 or not np.any(nz_col):
            r2[i] = 0.0
            continue

        bi = bi / max_abs_b
        x_eq = solve(A_eq, bi)
        # Keep column maxima separate from their unit-vector norms until output.
        def restore(x):
            weights = np.zeros(K)
            weights[nz_col] = (x[nz_col].astype(np.longdouble) * max_abs_b /
                               col_max[nz_col] / col_norm[nz_col])
            return weights

        if not use_huber:
            raw_weights[i] = restore(x_eq)
            pred = A_eq @ x_eq
            r2[i] = fit_r2(bi, pred)
            continue

        b_ref = _robust_b_scale(bi)
        scale_floor = max(1e-6 * b_ref, 1e-300)
        hw = np.ones(M, dtype=np.float64)
        for _ in range(int(max_irls_iter)):
            r = bi - A_eq @ x_eq
            if float(np.max(np.abs(r))) <= 1e-12:
                hw[:] = 1.0
                break
            med_r = float(np.median(r))
            dev = np.abs(r - med_r)
            scale = 1.4826 * float(np.median(dev))
            if scale < scale_floor:
                if M >= 4:
                    dev_s = np.sort(dev)
                    scale = max(0.8693011066 * float(dev_s[(3 * (M - 1)) // 4]), scale_floor)
                else:
                    scale = scale_floor
            u = np.abs(r) / scale
            hw = np.where(u <= c_huber, 1.0, c_huber / np.maximum(u, 1e-300))
            sw = np.sqrt(hw)
            wb = bi * sw
            wb_max = float(np.max(np.abs(wb)))
            if wb_max <= 0.0:
                x_eq_new = np.zeros(K, dtype=np.float64)
            else:
                x_eq_new = solve(A_eq * sw[:, None], wb / wb_max)
                x_eq_new = x_eq_new * wb_max
            max_diff = float(np.max(np.abs(x_eq_new - x_eq)))
            x_eq = x_eq_new
            if max_diff <= 1e-8 * max(float(np.max(x_eq)), 1e-300):
                break
        raw_weights[i] = restore(x_eq)
        pred = A_eq @ x_eq
        r2[i] = fit_r2(bi, pred, hw)

    return raw_weights, r2, backend or "python"


def _build_gene_index(counts: np.ndarray, gene_names: Sequence[str]) -> dict[tuple, int]:
    """Map gene name -> row index, resolving duplicates by highest mean count."""
    Y = np.asarray(counts, dtype=np.float64)
    means = np.mean(Y, axis=1, dtype=np.longdouble)
    idx_map: dict[tuple, int] = {}
    for row_idx, g in enumerate(gene_names):
        gs = id_key(g)
        prev = idx_map.get(gs)
        if prev is None or means[row_idx] > means[prev]:
            idx_map[gs] = row_idx
    return idx_map


def score_lineage_panels(
    counts: np.ndarray,
    gene_names: Sequence[str],
    panels: Mapping[str, Sequence[str]],
    size_factors: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute library/size-factor normalized log2(CPM + 1) mean scores for lineage panels.

    Parameters
    ----------
    counts : ndarray of shape (G, N)
        Non-negative raw count matrix (genes x samples).
    gene_names : sequence of str, length G
        Gene symbols/identifiers matching rows of `counts`.
    panels : dict[str, list[str]]
        Mapping from panel name (e.g., 'syn6', 'astro', 'caf') to marker gene list.
    size_factors : ndarray of shape (N,), optional
        Sample size factors. When omitted, standard total-count CPM is used. When provided,
        counts are divided by `size_factors` and rescaled so the median normalized library sum
        equals 1e6, preserving exact size-factor ratios on the CPM scale.

    Returns
    -------
    dict with keys:
        scores : dict[str, ndarray] (panel_name -> (N,) score vector; NaN if 0 matched genes)
        score_matrix : ndarray of shape (N, K_valid) for panels with >= 1 matched gene
        panel_names : list[str] corresponding to columns of score_matrix
        matched_genes, missing_genes : dict[str, list[str]]
        n_matched, n_missing, n_requested : dict[str, int]
    """
    Y = np.asarray(counts, dtype=np.float64)
    G, N = Y.shape
    if len(gene_names) != G:
        raise ValueError(f"len(gene_names)={len(gene_names)} does not match counts rows G={G}.")

    complete = np.all(np.isfinite(Y) & (Y >= 0), axis=1)
    Y = Y[complete]
    gene_names = identifier_values(gene_names, "gene_names")[complete]
    if size_factors is None:
        lib = np.maximum(np.sum(Y, axis=0), 1.0)
        cpm_scale = 1e6 / lib
    else:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if len(sf) != N:
            raise ValueError(f"len(size_factors)={len(sf)} does not match N={N}.")
        if not np.all(np.isfinite(sf) & (sf > 0)):
            raise ValueError("size_factors must be finite and strictly positive.")
        log_sf = np.log(sf)
        sf = np.exp(log_sf - log_sf.mean())
        norm_lib = np.sum(Y, axis=0) / sf
        med_norm_lib = float(np.median(norm_lib[norm_lib > 0])) if np.any(norm_lib > 0) else 1.0
        cpm_scale = (1e6 / max(med_norm_lib, 1e-12)) / sf

    gene_to_idx = _build_gene_index(Y, gene_names)

    scores: dict[str, np.ndarray] = {}
    matched_genes: dict[str, list[str]] = {}
    missing_genes: dict[str, list[str]] = {}
    n_matched: dict[str, int] = {}
    n_missing: dict[str, int] = {}
    n_requested: dict[str, int] = {}
    valid_cols: list[np.ndarray] = []
    valid_names: list[str] = []

    for p_name, g_list in panels.items():
        # Preserve unique requested order
        seen: set[tuple] = set()
        req = []
        for g in g_list:
            gs = id_key(g)
            if gs not in seen:
                seen.add(gs)
                req.append(g)

        m_genes = [g for g in req if id_key(g) in gene_to_idx]
        miss_genes = [g for g in req if id_key(g) not in gene_to_idx]
        matched_genes[p_name] = m_genes
        missing_genes[p_name] = miss_genes
        n_matched[p_name] = len(m_genes)
        n_missing[p_name] = len(miss_genes)
        n_requested[p_name] = len(req)

        if m_genes:
            row_idx = np.array([gene_to_idx[id_key(g)] for g in m_genes], dtype=np.int64)
            cpm_sub = Y[row_idx, :] * cpm_scale[None, :]
            sc = np.mean(np.log2(cpm_sub + 1.0), axis=0)
            scores[p_name] = sc
            valid_cols.append(sc)
            valid_names.append(p_name)
        else:
            scores[p_name] = np.full(N, np.nan, dtype=np.float64)

    score_matrix = np.column_stack(valid_cols) if valid_cols else np.zeros((N, 0), dtype=np.float64)
    return {
        "scores": scores,
        "score_matrix": score_matrix,
        "panel_names": valid_names,
        "matched_genes": matched_genes,
        "missing_genes": missing_genes,
        "n_matched": n_matched,
        "n_missing": n_missing,
        "n_requested": n_requested,
    }


def nnls_deconvolve(
    bulk_counts: np.ndarray,
    ref_profiles: np.ndarray,
    bulk_gene_names: Sequence[str],
    ref_gene_names: Sequence[str],
    cell_type_names: Sequence[str] | None = None,
    scale_genes: bool = True,
    robust: bool = False,
    c_huber: float = 1.8,
    max_irls_iter: int = 25,
    use_native: bool = True,
    n_threads: int = 0,
    backend: str | None = None,
) -> dict[str, object]:
    """Non-negative least squares (NNLS) bulk cell-type proportion deconvolution.

    Normalizes reference signature columns and bulk samples to unit sum over shared
    genes, optionally applies row-max gene scaling (preserving exact linear mixtures while
    preventing single ultra-abundant genes from dominating the L2 objective), solves
    batched NNLS (native C++17 OpenMP Lawson-Hanson or optional Huber IRLS-NNLS when
    ``robust=True``, with SciPy fallback), and normalizes cell-type proportions to sum to 1.

    Parameters
    ----------
    bulk_counts : ndarray of shape (G_bulk, N)
        Non-negative bulk expression matrix (counts, CPM, or TPM).
    ref_profiles : ndarray of shape (G_ref, K_types)
        Non-negative reference expression profiles per cell type.
    bulk_gene_names : sequence of str, length G_bulk
    ref_gene_names : sequence of str, length G_ref
    cell_type_names : sequence of str, length K_types, optional
    scale_genes : bool, default True
        Row-scale shared genes by reference max abundance (with low-expression floor) so
        genes across orders of magnitude contribute balanced signal.
    robust : bool, default False
        When ``True``, run MAD-scaled Huber IRLS-NNLS with tuning constant ``c_huber`` to
        downweight outlier marker genes (e.g. tumor-specific overexpression or amplification).
        When ``False``, run exact L2 Lawson-Hanson NNLS.
    c_huber : float, default 1.8
        Huber tuning constant used when ``robust=True``.
    max_irls_iter : int, default 25
        Maximum Huber IRLS iterations per sample when ``robust=True``.
    use_native : bool, default True
        Use the compiled OpenMP C++ kernel ``libquickmaffs_linalg.so`` when available.
    n_threads : int, default 0
        OpenMP thread count for the native backend (``0`` = all cores).

    backend : {"cpp", "python"}, optional
        Select an explicit NNLS solver.

    Returns
    -------
    dict with keys:
        fractions : ndarray of shape (N, K_types), rows sum to 1
        raw_weights : ndarray of shape (N, K_types), unnormalized NNLS weights
        r2 : ndarray of shape (N,), per-sample coefficient of determination
        n_shared_genes : int
        shared_genes : list[str]
        cell_type_names : list[str]
        robust : bool
        backend : str
    """
    B_all = np.asarray(bulk_counts, dtype=np.float64)
    R_all = np.asarray(ref_profiles, dtype=np.float64)
    if B_all.ndim != 2 or R_all.ndim != 2:
        raise ValueError("bulk_counts and ref_profiles must be 2D matrices.")
    Gb, N = B_all.shape
    Gr, K = R_all.shape
    if len(bulk_gene_names) != Gb:
        raise ValueError(f"len(bulk_gene_names)={len(bulk_gene_names)} != {Gb}.")
    if len(ref_gene_names) != Gr:
        raise ValueError(f"len(ref_gene_names)={len(ref_gene_names)} != {Gr}.")

    if cell_type_names is not None and len(cell_type_names) != K:
        raise ValueError("cell_type_names must contain one label per reference column.")
    ct_names = (
        list(identifier_values(cell_type_names, "cell_type_names"))
        if cell_type_names is not None
        else [f"cell_type_{k}" for k in range(K)]
    )

    good_bulk = np.all(np.isfinite(B_all) & (B_all >= 0), axis=1)
    good_ref = np.all(np.isfinite(R_all) & (R_all >= 0), axis=1)
    B_all, R_all = B_all[good_bulk], R_all[good_ref]
    bulk_idx = _build_gene_index(B_all, identifier_values(bulk_gene_names, "bulk_gene_names")[good_bulk])
    ref_genes = identifier_values(ref_gene_names, "ref_gene_names")[good_ref]
    ref_idx = _build_gene_index(R_all, ref_genes)

    shared_genes: list[str] = []
    b_rows: list[int] = []
    r_rows: list[int] = []
    for g, r_i in ref_idx.items():
        b_i = bulk_idx.get(g)
        if b_i is not None:
            r_row = R_all[r_i]
            if np.max(r_row) > 0.0:
                shared_genes.append(ref_genes[r_i])
                b_rows.append(b_i)
                r_rows.append(r_i)

    n_shared = len(shared_genes)
    if n_shared < K:
        raise ValueError(f"Insufficient shared genes ({n_shared}) for K={K} cell types.")

    B = B_all[np.asarray(b_rows, dtype=np.int64), :]  # (Gs, N)
    R = R_all[np.asarray(r_rows, dtype=np.int64), :]  # (Gs, K)

    # Normalize reference columns and bulk columns to proportions over shared genes
    R /= np.where(R.max(axis=0) > 0, R.max(axis=0), 1.)
    B /= np.where(B.max(axis=0) > 0, B.max(axis=0), 1.)
    r_col_sum = np.sum(R, axis=0, keepdims=True)
    A = R / np.where(r_col_sum > 0, r_col_sum, 1.0)
    b_col_sum = np.sum(B, axis=0, keepdims=True)
    B_norm = B / np.where(b_col_sum > 0, b_col_sum, 1.0)

    if scale_genes:
        row_max = np.max(A, axis=1)
        pos_rm = row_max[row_max > 0.0]
        floor = float(np.median(pos_rm) * 0.05) if len(pos_rm) > 0 else 1e-6
        row_scale = np.maximum(row_max, max(floor, 1e-12))
        A_use = A / row_scale[:, None]
        B_use = B_norm / row_scale[:, None]
    else:
        A_use = A
        B_use = B_norm

    c_eff = float(c_huber) if robust else float("inf")
    irls_eff = int(max_irls_iter) if robust else 0
    raw_weights, r2, backend_used = huber_nnls_batch(
        A_use,
        B_use,
        c_huber=c_eff,
        max_irls_iter=irls_eff,
        n_threads=n_threads,
        use_native=use_native,
        backend=backend,
    )

    peak = raw_weights.max(axis=1, keepdims=True)
    positive = np.isfinite(peak) & (peak > 0)
    relative = np.divide(raw_weights, peak, out=np.zeros_like(raw_weights), where=positive)
    fractions = np.divide(relative, relative.sum(axis=1, keepdims=True),
                          out=np.full_like(raw_weights, 1. / K), where=positive)

    return {
        "fractions": fractions,
        "raw_weights": raw_weights,
        "r2": r2,
        "n_shared_genes": n_shared,
        "shared_genes": shared_genes,
        "cell_type_names": ct_names,
        "robust": bool(robust),
        "backend": backend_used,
    }


def _ols_vif_against(target: np.ndarray, design: np.ndarray) -> float:
    """Exact OLS VIF = 1 / (1 - R^2) for regressing `target` on `[1, design]`."""
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(y)):
        return float("inf")
    yc = y - y[0]
    yc -= yc.mean()
    yc /= np.max(abs(yc)) or 1.
    sst = float(np.dot(yc, yc))
    if sst <= 1e-18:
        return float("inf")

    if design.size == 0 or design.shape[1] == 0:
        return 1.0
    D = np.asarray(design, dtype=np.float64)
    # Center design columns (equivalent to always including an intercept without rank duplication)
    Dc = D - D[0]
    Dc -= Dc.mean(axis=0)
    col_sd = np.max(abs(Dc), axis=0)
    keep = col_sd > 0
    if not np.any(keep):
        return 1.0
    Ds = Dc[:, keep] / col_sd[keep]
    coef, _, _, _ = np.linalg.lstsq(Ds, yc, rcond=None)
    resid = yc - Ds @ coef
    sse = float(np.dot(resid, resid))
    one_minus_r2 = sse / sst
    if one_minus_r2 <= 1e-12:
        return float("inf")
    return float(1.0 / one_minus_r2)


def collinearity_guarded_covariates(
    X_primary: np.ndarray,
    candidate_covs: np.ndarray,
    cov_names: Sequence[str],
    vif_max: float = 5.0,
) -> dict[str, object]:
    """Screen candidate covariates via exact OLS VIF against `X_primary` and iteratively among retained.

    Phase 1: Computes exact VIF of each candidate covariate against `X_primary` and immediately
    rejects any candidate with `VIF > vif_max` (e.g., proliferation markers MKI67/TOP2A when
    testing `is_tumor`), or any constant / non-finite covariate.

    Phase 2: Iteratively checks VIFs within `[X_primary, C_retained]` — both among retained
    covariates (breaking sum-to-1 NNLS redundancy or mutually collinear markers) and ensuring
    retained covariates do not jointly inflate non-constant `X_primary` columns above `vif_max`
    (relative to baseline primary VIF). Drops the highest-VIF offending candidate one at a time.

    Parameters
    ----------
    X_primary : ndarray of shape (N, P)
        Primary biological design matrix (e.g., `[1, is_tumor]`).
    candidate_covs : ndarray of shape (N, M) or (N,)
        Candidate covariates to screen.
    cov_names : sequence of str, length M
        Names of candidate covariates.
    vif_max : float, default 5.0
        Maximum permitted VIF.

    Returns
    -------
    dict with keys:
        retained_names : list[str]
        rejected_names : list[str]
        retained_indices : list[int]
        rejected_indices : list[int]
        vifs_vs_primary : dict[str, float]
        vifs_final : dict[str, float]
        primary_vifs_final : dict[int, float]
        rejection_reasons : dict[str, str]
        X_augmented : ndarray of shape (N, P + len(retained_names))
    """
    Xp = np.asarray(X_primary, dtype=np.float64)
    if Xp.ndim == 1:
        Xp = Xp[:, None]
    N, P = Xp.shape

    C = np.asarray(candidate_covs, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    if C.shape[0] != N:
        raise ValueError(f"candidate_covs rows ({C.shape[0]}) != X_primary rows ({N}).")
    M = C.shape[1]
    names = [str(n) for n in cov_names]
    if len(names) != M:
        raise ValueError(f"len(cov_names)={len(names)} != candidate_covs cols ({M}).")

    if M == 0:
        return {
            "retained_names": [],
            "rejected_names": [],
            "retained_indices": [],
            "rejected_indices": [],
            "vifs_vs_primary": {},
            "vifs_final": {},
            "primary_vifs_final": {},
            "rejection_reasons": {},
            "X_augmented": Xp.copy(),
        }

    # Baseline primary VIFs for non-constant columns in X_primary
    non_const_p = [j for j in range(P) if np.any(Xp[:, j] != Xp[0, j])]
    base_primary_vifs: dict[int, float] = {}
    for j in non_const_p:
        others = [k for k in non_const_p if k != j]
        base_primary_vifs[j] = _ols_vif_against(Xp[:, j], Xp[:, others] if others else np.zeros((N, 0)))

    # Phase 1: Exact OLS VIF of each candidate against X_primary
    vifs_vs_primary: dict[str, float] = {}
    rejection_reasons: dict[str, str] = {}
    pool: list[int] = []
    rejected_set: set[int] = set()

    for m in range(M):
        col = C[:, m]
        nm = names[m]
        if (not np.all(np.isfinite(col))) or np.all(col == col[0]):
            vifs_vs_primary[nm] = float("inf")
            rejected_set.add(m)
            rejection_reasons[nm] = "constant_or_nonfinite"
            continue
        vif_p = _ols_vif_against(col, Xp)
        vifs_vs_primary[nm] = vif_p
        if vif_p > vif_max:
            rejected_set.add(m)
            rejection_reasons[nm] = "collinear_with_primary"
        else:
            pool.append(m)

    # Phase 2: Iterative VIF pruning among retained covariates & primary contrast protection
    while pool:
        C_pool = C[:, pool]
        # Candidate VIFs against [X_primary, other pool covariates]
        cand_vifs = np.empty(len(pool), dtype=np.float64)
        for idx, m in enumerate(pool):
            other_pool = [pool[k] for k in range(len(pool)) if k != idx]
            other_mat = np.hstack([Xp, C[:, other_pool]]) if other_pool else Xp
            cand_vifs[idx] = _ols_vif_against(C[:, m], other_mat)

        # Primary column VIFs against [other primary cols, all pool covariates]
        primary_violated = False
        for j in non_const_p:
            other_p = [k for k in non_const_p if k != j]
            design_j = np.hstack([Xp[:, other_p], C_pool]) if other_p else C_pool
            vif_j = _ols_vif_against(Xp[:, j], design_j)
            limit_j = max(vif_max, 1.5 * base_primary_vifs[j]) if np.isfinite(base_primary_vifs[j]) else float("inf")
            if vif_j > limit_j:
                primary_violated = True
                break

        max_cand_vif = float(np.max(cand_vifs))
        if max_cand_vif <= vif_max and not primary_violated:
            break

        # Choose candidate to drop:
        # - If any candidate exceeds vif_max, drop the one with largest cand_vif
        #   (breaking exact ties, e.g. inf from sum-to-1 simplex, by largest vif_vs_primary).
        # - Else (primary contrast was jointly inflated by pool), drop candidate with highest vif_vs_primary.
        if max_cand_vif > vif_max:
            worst_pos = max(
                range(len(pool)),
                key=lambda k: (
                    float("inf") if not np.isfinite(cand_vifs[k]) else cand_vifs[k],
                    vifs_vs_primary[names[pool[k]]],
                ),
            )
            reason = "collinear_among_covariates"
        else:
            worst_pos = max(
                range(len(pool)),
                key=lambda k: (vifs_vs_primary[names[pool[k]]], cand_vifs[k]),
            )
            reason = "jointly_collinear_with_primary"

        dropped_m = pool.pop(worst_pos)
        rejected_set.add(dropped_m)
        rejection_reasons[names[dropped_m]] = reason

    retained_indices = pool
    rejected_indices = [m for m in range(M) if m in rejected_set]
    retained_names = [names[m] for m in retained_indices]
    rejected_names = [names[m] for m in rejected_indices]

    # Final VIF diagnostics on X_augmented
    vifs_final: dict[str, float] = {}
    for idx, m in enumerate(retained_indices):
        other_pool = [retained_indices[k] for k in range(len(retained_indices)) if k != idx]
        other_mat = np.hstack([Xp, C[:, other_pool]]) if other_pool else Xp
        vifs_final[names[m]] = _ols_vif_against(C[:, m], other_mat)

    C_ret = C[:, retained_indices] if retained_indices else np.zeros((N, 0), dtype=np.float64)
    primary_vifs_final: dict[int, float] = {}
    for j in non_const_p:
        other_p = [k for k in non_const_p if k != j]
        parts = []
        if other_p:
            parts.append(Xp[:, other_p])
        if C_ret.shape[1] > 0:
            parts.append(C_ret)
        design_j = np.hstack(parts) if parts else np.zeros((N, 0), dtype=np.float64)
        primary_vifs_final[j] = _ols_vif_against(Xp[:, j], design_j)

    X_augmented = np.hstack([Xp, C_ret]) if retained_indices else Xp.copy()
    return {
        "retained_names": retained_names,
        "rejected_names": rejected_names,
        "retained_indices": retained_indices,
        "rejected_indices": rejected_indices,
        "vifs_vs_primary": vifs_vs_primary,
        "vifs_final": vifs_final,
        "primary_vifs_final": primary_vifs_final,
        "rejection_reasons": rejection_reasons,
        "X_augmented": X_augmented,
    }


def caliper_propensity_match(
    group_mask: np.ndarray,
    score_vec: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    caliper_sd: float = 0.2,
) -> dict[str, object]:
    """Optimal 1:1 common-support caliper matching via `scipy.optimize.linear_sum_assignment`.

    When `cluster_ids` is provided, samples are first aggregated to donor/cluster means within
    each group (preventing repeated libraries from the same donor from breaking 1:1 donor
    independence). Restricts to the overlapping common-support score range `[max(min0, min1),
    min(max0, max1)]` and solves maximum-cardinality minimum-distance 1:1 matching within
    `caliper_sd * pooled_sd`.

    Parameters
    ----------
    group_mask : ndarray of shape (N,)
        Boolean or 0/1 indicator (`True`/1 = case, `False`/0 = control).
    score_vec : ndarray of shape (N,)
        1D scalar composition/propensity score to match on.
    cluster_ids : ndarray of shape (N,), optional
        Donor/patient/cluster identifiers.
    caliper_sd : float, default 0.2
        Caliper width in units of the pre-matching pooled SD.

    Returns
    -------
    dict with keys:
        matched_sample_indices : ndarray of matched original sample indices (sorted)
        matched_case_indices : ndarray of matched case sample indices
        matched_ctrl_indices : ndarray of matched control sample indices
        matched_case_donors, matched_ctrl_donors : list (when cluster_ids provided, else unit indices)
        pair_ids : ndarray of pair index (0..n_pairs-1) aligned to matched_sample_indices
        n_pairs : int
        n_matched_samples : int
        smd_pre, smd_post : float (standardized mean difference: case - ctrl / pooled_sd)
        abs_smd_pre, abs_smd_post : float
        pooled_sd : float
        caliper_width : float
        common_support : tuple[float, float]
        mean_pair_distance : float
    """
    grp = _validate_bool_mask(group_mask, "group_mask")
    sc = np.asarray(score_vec, dtype=np.float64).reshape(-1)
    N = len(grp)
    if len(sc) != N:
        raise ValueError(f"len(score_vec)={len(sc)} != len(group_mask)={N}.")

    finite = np.isfinite(sc)
    # Work in relative units before taking donor means or variances.
    origin = np.longdouble(sc[finite][0]) if finite.any() else np.longdouble(0.)
    centered = sc.astype(np.longdouble) - origin
    scale = np.max(abs(centered[finite]), initial=0.) or 1.
    sc = np.asarray(centered / scale, dtype=float)
    if cluster_ids is not None:
        cl = _validate_unit_ids(cluster_ids, "cluster_ids", preserve_types=True)
        if len(cl) != N:
            raise ValueError(f"len(cluster_ids)={len(cl)} != N={N}.")
        # Aggregate to (cluster_id, group) unit means
        ctrl_units: list[tuple[object, float, list[int]]] = []
        case_units: list[tuple[object, float, list[int]]] = []
        for g_flag, target_list in ((False, ctrl_units), (True, case_units)):
            m_g = finite & (grp == g_flag)
            idx_g = np.where(m_g)[0]
            if len(idx_g) == 0:
                continue
            by_cl: dict[object, list[int]] = {}
            for i in idx_g:
                by_cl.setdefault(id_key(cl[i]), []).append(int(i))
            for cid in sorted(by_cl.keys(), key=lambda x: str(x)):
                idxs = by_cl[cid]
                target_list.append((cl[idxs[0]], float(np.mean(sc[idxs])), idxs))
    else:
        ctrl_units = [(int(i), float(sc[i]), [int(i)]) for i in np.where(finite & (~grp))[0]]
        case_units = [(int(i), float(sc[i]), [int(i)]) for i in np.where(finite & grp)[0]]

    if len(ctrl_units) == 0 or len(case_units) == 0:
        return {
            "matched_sample_indices": np.zeros(0, dtype=np.int64),
            "matched_case_indices": np.zeros(0, dtype=np.int64),
            "matched_ctrl_indices": np.zeros(0, dtype=np.int64),
            "matched_case_donors": [],
            "matched_ctrl_donors": [],
            "pair_ids": np.zeros(0, dtype=np.int64),
            "n_pairs": 0,
            "n_matched_samples": 0,
            "smd_pre": float("nan"),
            "smd_post": float("nan"),
            "abs_smd_pre": float("nan"),
            "abs_smd_post": float("nan"),
            "pooled_sd": float("nan"),
            "caliper_width": float("nan"),
            "common_support": (float("nan"), float("nan")),
            "mean_pair_distance": float("nan"),
        }

    s0_all = np.array([u[1] for u in ctrl_units], dtype=np.float64)
    s1_all = np.array([u[1] for u in case_units], dtype=np.float64)

    # Pooled SD (Austin 2011 standard: sqrt((var1 + var0)/2))
    if len(s0_all) >= 2 and len(s1_all) >= 2:
        pooled_sd = float(np.sqrt(0.5 * (np.var(s0_all, ddof=1) + np.var(s1_all, ddof=1))))
    else:
        pooled_sd = float(np.std(np.concatenate([s0_all, s1_all]), ddof=1)) if (len(s0_all) + len(s1_all)) >= 2 else 0.0

    gap = np.mean(s1_all) - np.mean(s0_all)
    smd_pre = gap / pooled_sd if pooled_sd else (np.copysign(np.inf, gap) if gap else 0.)
    cal = float(caliper_sd) * pooled_sd

    # Common support restriction
    lo = float(max(np.min(s0_all), np.min(s1_all)))
    hi = float(min(np.max(s0_all), np.max(s1_all)))

    ctrl_cs = [u for u in ctrl_units if lo <= u[1] <= hi]
    case_cs = [u for u in case_units if lo <= u[1] <= hi]

    if lo > hi or len(ctrl_cs) == 0 or len(case_cs) == 0:
        return {
            "matched_sample_indices": np.zeros(0, dtype=np.int64),
            "matched_case_indices": np.zeros(0, dtype=np.int64),
            "matched_ctrl_indices": np.zeros(0, dtype=np.int64),
            "matched_case_donors": [],
            "matched_ctrl_donors": [],
            "pair_ids": np.zeros(0, dtype=np.int64),
            "n_pairs": 0,
            "n_matched_samples": 0,
            "smd_pre": smd_pre,
            "smd_post": float("nan"),
            "abs_smd_pre": abs(smd_pre),
            "abs_smd_post": float("nan"),
            "pooled_sd": float(pooled_sd * scale),
            "caliper_width": float(cal * scale),
            "common_support": (float(origin + lo * scale), float(origin + hi * scale)),
            "mean_pair_distance": float("nan"),
        }

    s0_cs = np.array([u[1] for u in ctrl_cs], dtype=np.float64)
    s1_cs = np.array([u[1] for u in case_cs], dtype=np.float64)
    cost = np.abs(s0_cs[:, None] - s1_cs[None, :])

    # Maximum-cardinality, minimum-distance 1:1 caliper assignment via Hungarian algorithm
    m_min = min(len(ctrl_cs), len(case_cs))
    big_penalty = (m_min + 1.0) * max(cal, 1.0) * 1000.0
    cost_pen = np.where(cost <= cal, cost, big_penalty)
    ii, jj = _linear_sum_assignment_pure(cost_pen)
    ok = cost[ii, jj] <= cal
    ii_ok = ii[ok]
    jj_ok = jj[ok]
    n_pairs = int(len(ii_ok))

    if n_pairs == 0:
        return {
            "matched_sample_indices": np.zeros(0, dtype=np.int64),
            "matched_case_indices": np.zeros(0, dtype=np.int64),
            "matched_ctrl_indices": np.zeros(0, dtype=np.int64),
            "matched_case_donors": [],
            "matched_ctrl_donors": [],
            "pair_ids": np.zeros(0, dtype=np.int64),
            "n_pairs": 0,
            "n_matched_samples": 0,
            "smd_pre": smd_pre,
            "smd_post": float("nan"),
            "abs_smd_pre": abs(smd_pre),
            "abs_smd_post": float("nan"),
            "pooled_sd": float(pooled_sd * scale),
            "caliper_width": float(cal * scale),
            "common_support": (float(origin + lo * scale), float(origin + hi * scale)),
            "mean_pair_distance": float("nan"),
        }

    matched_ctrl_donors = [ctrl_cs[i][0] for i in ii_ok]
    matched_case_donors = [case_cs[j][0] for j in jj_ok]
    s0_post = s0_cs[ii_ok]
    s1_post = s1_cs[jj_ok]
    smd_post = float((np.mean(s1_post) - np.mean(s0_post)) / pooled_sd) if pooled_sd else 0.
    mean_dist = float(np.mean(np.abs(s1_post - s0_post)))

    ctrl_sample_list: list[int] = []
    case_sample_list: list[int] = []
    sample_to_pair: list[tuple[int, int]] = []
    for p_id, (i_u, j_u) in enumerate(zip(ii_ok, jj_ok)):
        for s_idx in ctrl_cs[i_u][2]:
            ctrl_sample_list.append(s_idx)
            sample_to_pair.append((s_idx, p_id))
        for s_idx in case_cs[j_u][2]:
            case_sample_list.append(s_idx)
            sample_to_pair.append((s_idx, p_id))

    sample_to_pair.sort(key=lambda t: t[0])
    matched_sample_indices = np.array([t[0] for t in sample_to_pair], dtype=np.int64)
    pair_ids = np.array([t[1] for t in sample_to_pair], dtype=np.int64)

    return {
        "matched_sample_indices": matched_sample_indices,
        "matched_case_indices": np.array(sorted(case_sample_list), dtype=np.int64),
        "matched_ctrl_indices": np.array(sorted(ctrl_sample_list), dtype=np.int64),
        "matched_case_donors": matched_case_donors,
        "matched_ctrl_donors": matched_ctrl_donors,
        "pair_ids": pair_ids,
        "n_pairs": n_pairs,
        "n_matched_samples": int(len(matched_sample_indices)),
        "smd_pre": smd_pre,
        "smd_post": smd_post,
        "abs_smd_pre": abs(smd_pre),
        "abs_smd_post": abs(smd_post),
        "pooled_sd": float(pooled_sd * scale),
        "caliper_width": float(cal * scale),
        "common_support": (float(origin + lo * scale), float(origin + hi * scale)),
        "mean_pair_distance": float(mean_dist * scale),
    }


def _fit_and_scale(
    counts: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    log_offset: np.ndarray,
    groups: np.ndarray,
    clusters: np.ndarray | None,
    gamma_scale: float,
    c_huber: float,
    backend: str,
) -> dict[str, np.ndarray]:
    """Run core quickmaffs Huber-NB GLM + analytical scale-uncertainty inference."""
    fit = fit_huber_nb_glm(
        counts=counts,
        X=X,
        log_offset=log_offset,
        contrast=contrast,
        groups=groups,
        clusters=clusters,
        c_huber=c_huber,
        backend=backend,
    )
    sc, gamma_star = scale_propagate_from_fit(fit, counts, X, contrast, gamma_scale)
    return {
        "lfc_log2": fit["lfc_log2"],
        "se_log2": fit["se_log2"],
        "se_total_log2": sc["se_total_log2"],
        "t_stat": fit["t_stat"],
        "df_eff": fit["df_eff"],
        "p_comp": fit["p_raw"],
        "q_comp": bh_adjust(fit["p_raw"]),
        "p_scale": sc["p_scale"],
        "q_scale": bh_adjust(sc["p_scale"]),
        "gamma_star": gamma_star,
        "fit": fit,
    }


def run_composition_controlled_de(
    counts: np.ndarray,
    is_case: np.ndarray,
    gene_names: Sequence[str],
    lineage_panels: Mapping[str, Sequence[str]],
    extra_covs: Mapping[str, np.ndarray] | np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    caliper_panel: str | np.ndarray | None = None,
    gamma_scale: float = 0.25,
    vif_max: float = 5.0,
    caliper_sd: float = 0.2,
    alpha: float = 0.05,
    attenuation_threshold: float = 0.50,
    c_huber: float = 1.8,
    backend: str = "auto",
) -> dict[str, object]:
    """Run tri-model composition-controlled differential expression with per-gene attribution.

    Executes:
      1. Unadjusted `quickmaffs` (`1 + is_case`).
      2. Collinearity-guarded lineage-adjusted `quickmaffs` (`1 + is_case + retained_panels`),
         automatically rejecting covariates collinear with `is_case` (`VIF > vif_max`).
      3. Optional optimal 1:1 caliper-matched `quickmaffs` on `caliper_panel` (or `"auto"` to pick
         the retained lineage panel with the largest pre-matching `|SMD|`).

    Assigns every gene one of four attribution labels:
      - `cell_intrinsic`: survives lineage adjustment (q_comp <= alpha, concordant sign without
        excessive composition attenuation) AND survives scale uncertainty (q_scale <= alpha).
      - `composition_confounded`: significant unadjusted (q_comp <= alpha), but loses significance,
        flips sign, or attenuates by >= `attenuation_threshold` upon lineage adjustment (or collapses
        to null/sign-flip under caliper matching when active).
      - `scale_fragile`: survives lineage adjustment at q_comp <= alpha, but fails scale-uncertainty
        propagation (q_scale > alpha).
      - `not_significant`: not significant in either unadjusted or lineage-adjusted models.
    """
    Y = np.asarray(counts, dtype=np.float64)
    G, N = Y.shape
    case = _validate_bool_mask(is_case, "is_case")
    if len(case) != N:
        raise ValueError(f"len(is_case)={len(case)} != N={N}.")
    if len(gene_names) != G:
        raise ValueError(f"len(gene_names)={len(gene_names)} != G={G}.")
    clusters_arr = None if clusters is None else _validate_unit_ids(clusters, "clusters", preserve_types=True)
    if clusters_arr is not None and clusters_arr.shape != (N,):
        raise ValueError(f"clusters shape {clusters_arr.shape} must match N={N}.")

    invalid_rows = ~np.all(np.isfinite(Y) & (Y >= 0), axis=1)
    if np.any(invalid_rows):
        Y = Y.copy()
        Y[invalid_rows] = np.nan
    sf = dispersion_unbiased_size_factors(Y)
    log_off = np.log(sf)
    groups = case.astype(np.int64)
    X_primary = np.column_stack([np.ones(N, dtype=np.float64), case.astype(np.float64)])

    # 1. Score lineage panels
    panel_res = score_lineage_panels(Y, gene_names, lineage_panels, size_factors=sf)
    cand_cols: list[np.ndarray] = []
    cand_names: list[str] = []
    for p_name in panel_res["panel_names"]:
        cand_cols.append(panel_res["scores"][p_name])
        cand_names.append(p_name)

    if extra_covs is not None:
        if isinstance(extra_covs, Mapping):
            for k, v in extra_covs.items():
                arr = np.asarray(v, dtype=np.float64).reshape(-1)
                if len(arr) != N:
                    raise ValueError(f"extra_covs['{k}'] length {len(arr)} != N={N}.")
                cand_cols.append(arr)
                cand_names.append(str(k))
        else:
            ec = np.asarray(extra_covs, dtype=np.float64)
            if ec.ndim == 1:
                ec = ec[:, None]
            if ec.shape[0] != N:
                raise ValueError(f"extra_covs rows {ec.shape[0]} != N={N}.")
            for j in range(ec.shape[1]):
                cand_cols.append(ec[:, j])
                cand_names.append(f"extra_cov_{j}")

    cand_mat = np.column_stack(cand_cols) if cand_cols else np.zeros((N, 0), dtype=np.float64)

    # 2. Model 1: Unadjusted quickmaffs
    unadj = _fit_and_scale(
        counts=Y,
        X=X_primary,
        contrast=np.array([0.0, 1.0], dtype=np.float64),
        log_offset=log_off,
        groups=groups,
        clusters=clusters_arr,
        gamma_scale=gamma_scale,
        c_huber=c_huber,
        backend=backend,
    )

    # 3. Collinearity guard & Model 2: Lineage-adjusted quickmaffs
    guard = collinearity_guarded_covariates(X_primary, cand_mat, cand_names, vif_max=vif_max)
    X_adj = guard["X_augmented"]
    c_adj = np.zeros(X_adj.shape[1], dtype=np.float64)
    c_adj[1] = 1.0
    if len(guard["retained_names"]) > 0:
        adj = _fit_and_scale(
            counts=Y,
            X=X_adj,
            contrast=c_adj,
            log_offset=log_off,
            groups=groups,
            clusters=clusters_arr,
            gamma_scale=gamma_scale,
            c_huber=c_huber,
            backend=backend,
        )
    else:
        adj = unadj

    # 4. Model 3 (optional): Caliper-matched quickmaffs
    matched_de: dict[str, np.ndarray] | None = None
    match_diag: dict[str, object] | None = None
    caliper_used_name: str | None = None

    if caliper_panel is not None:
        if isinstance(caliper_panel, str):
            if caliper_panel == "auto":
                # Pick retained lineage panel with largest |SMD| between case and ctrl
                best_name = None
                best_smd = -1.0
                for nm in guard["retained_names"]:
                    if nm in panel_res["scores"]:
                        sv = panel_res["scores"][nm]
                        v0, v1 = sv[~case], sv[case]
                        psd = float(np.sqrt(0.5 * (np.var(v0, ddof=1) + np.var(v1, ddof=1))))
                        smd = abs(float(np.mean(v1) - np.mean(v0))) / max(psd, 1e-12)
                        if smd > best_smd:
                            best_smd = smd
                            best_name = nm
                caliper_used_name = best_name
                score_match = panel_res["scores"][best_name] if best_name is not None else None
            else:
                if caliper_panel not in panel_res["scores"]:
                    raise ValueError(f"caliper_panel='{caliper_panel}' not found in lineage_panels.")
                caliper_used_name = caliper_panel
                score_match = panel_res["scores"][caliper_panel]
        else:
            score_match = np.asarray(caliper_panel, dtype=np.float64).reshape(-1)
            caliper_used_name = "custom_score"

        if score_match is not None and int(np.sum(np.isfinite(score_match))) >= 4:
            match_diag = caliper_propensity_match(
                group_mask=case,
                score_vec=score_match,
                cluster_ids=clusters_arr,
                caliper_sd=caliper_sd,
            )
            match_diag["caliper_panel"] = caliper_used_name
            if int(match_diag["n_pairs"]) >= 5:
                m_idx = match_diag["matched_sample_indices"]
                Y_m = Y[:, m_idx]
                case_m = case[m_idx]
                off_m = log_off[m_idx]
                grp_m = case_m.astype(np.int64)
                cl_m = clusters_arr[m_idx] if clusters_arr is not None else None
                X_m = np.column_stack([
                    np.ones(len(m_idx), dtype=np.float64),
                    case_m.astype(np.float64),
                    score_match[m_idx],
                ])
                c_m = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                matched_de = _fit_and_scale(
                    counts=Y_m,
                    X=X_m,
                    contrast=c_m,
                    log_offset=off_m,
                    groups=grp_m,
                    clusters=cl_m,
                    gamma_scale=gamma_scale,
                    c_huber=c_huber,
                    backend=backend,
                )
                match_diag["status"] = "matched_ok"
            else:
                match_diag["status"] = "insufficient_matched_pairs"

    # 5. Per-gene attribution labels
    lfc_u = unadj["lfc_log2"]
    lfc_a = adj["lfc_log2"]
    sig_u = np.isfinite(unadj["q_comp"]) & (unadj["q_comp"] <= alpha)
    sig_a_comp = np.isfinite(adj["q_comp"]) & (adj["q_comp"] <= alpha)
    sig_a_scale = np.isfinite(adj["q_scale"]) & (adj["q_scale"] <= alpha)

    abs_u = np.abs(lfc_u)
    abs_a = np.abs(lfc_a)
    same_sign = (lfc_u * lfc_a) > 0.0
    # Signed attenuation fraction: 1 - (lfc_a / lfc_u), so sign flip => > 1.0
    attenuation = np.where(abs_u > 1e-6, 1.0 - (lfc_a / np.where(abs_u > 1e-6, lfc_u, 1.0)), np.nan)

    # A gene is composition_confounded if it was significant unadjusted, AND lineage adjustment
    # eliminates its significance, flips its sign, or attenuates its effect by >= attenuation_threshold.
    confounded = sig_u & (
        (~sig_a_comp)
        | (~same_sign)
        | (np.isfinite(attenuation) & (attenuation >= attenuation_threshold))
    )

    # If caliper matching ran cleanly, also catch linear-extrapolation artifacts that collapse to null
    # AND shrink sharply on common support
    if matched_de is not None:
        lfc_m = matched_de["lfc_log2"]
        sig_m_comp = np.isfinite(matched_de["q_comp"]) & (matched_de["q_comp"] <= alpha)
        atten_m = np.where(abs_u > 1e-6, 1.0 - (lfc_m / np.where(abs_u > 1e-6, lfc_u, 1.0)), np.nan)
        extrap_collapse = sig_u & (~sig_m_comp) & np.isfinite(atten_m) & (atten_m >= 0.65)
        matched_reversal = sig_u & sig_m_comp & (np.sign(lfc_u) * np.sign(lfc_m) < 0)
        confounded |= extrap_collapse | matched_reversal

    labels = np.full(G, "not_significant", dtype=object)
    retained_lineage = [nm for nm in guard["retained_names"] if nm in panel_res["scores"]]
    if len(retained_lineage) == 0 and matched_de is None:
        # No lineage covariate survived matching/collinearity filtering and no caliper match ran;
        # do not mislabel unadjusted/batch-only DE genes as confirmed 'cell_intrinsic'.
        labels[sig_u] = "unresolved"
    else:
        labels[confounded] = "composition_confounded"

        surviving = sig_a_comp & (~confounded)
        labels[surviving & sig_a_scale] = "cell_intrinsic"
        labels[surviving & (~sig_a_scale)] = "scale_fragile"

    label_counts = {
        lbl: int(np.sum(labels == lbl))
        for lbl in (
            "cell_intrinsic",
            "composition_confounded",
            "scale_fragile",
            "unresolved",
            "not_significant",
        )
    }

    return {
        "labels": labels,
        "label_counts": label_counts,
        "lfc_attenuation_frac": attenuation,
        "gene_names": list(gene_names),
        "unadjusted": unadj,
        "adjusted": adj,
        "caliper_matched": matched_de,
        "matching_diagnostics": match_diag,
        "panel_scores": panel_res,
        "collinearity_guard": guard,
        "gamma_scale": gamma_scale,
        "vif_max": vif_max,
    }
