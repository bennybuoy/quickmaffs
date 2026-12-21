"""Spatial Transcriptomics Clustered CR2 & Matérn Spectral Partial-Conjunction Plugin.

Pure NumPy + stdlib math + existing ``quickmaffs`` helpers (ZERO SciPy dependency;
``sys.modules["scipy"] = None`` is guaranteed to pass).

QuickMAFFS v3.0 Spatial Engine provides:
  1. **Sparse-CSR First ``run_spatial_cr2``** (500x+ speedup over dense v2):
     - ``mode="svg"``: 2-D/3-D B-spline Spatially Varying Genes (SVG) omnibus HTZ CR2 F-test.
     - ``mode="boundary"``: 1-D B-spline Tissue-Interface / Tumor-Margin gradient HTZ CR2 F-test.
     - ``mode="domain"``: Domain-vs-Rest, pairwise domain DE (with analytical ``gamma_scale``
       propagation), or multi-domain omnibus HTZ CR2 test.
     - ``mode="gradient"`` / ``"niche_gradient"``: Continuous 2-D/3-D rotation-invariant
       niche-boundary gradient with Matérn (nu=3/2) spectral variance & donor partial conjunction.
     - ``mode="basis"`` / ``"svg_replicated"``: Low-rank 2-D/3-D spatial basis per donor/section.
  2. **Autocorrelation-Preserving Matérn (nu=3/2) Spectral Gradient Engine
     (``run_spatial_gradient_cr2``):**
     - Rotation/reflection-invariant Euclidean signed niche-boundary distance ``t_lin = tanh(delta / L0)``
       or continuous physical gradient coordinates in 2-D / 3-D.
     - Section-nested or registered 3-D donor-block Matérn (nu=3/2) contrast-orthogonal
       spectral frequency-band variance with Welch-Satterthwaite degrees of freedom.
     - Zero-mean homoskedastic NB Pearson working residuals preventing library-size Jensen bias.
  3. **Benjamini-Heller Donor Partial Conjunction Replicability
     (``partial_conjunction_donors`` & ``run_spatial_donor_conjunction``):**
     - Exact Benjamini-Heller ``r``-of-``P`` partial conjunction (``bonferroni`` valid under
       arbitrary cross-donor dependence, plus ``simes`` and ``fisher`` for independent donors).
     - Directional partial conjunction with exact ``2r <= P`` bidirectional tie guard
       (flagging heterogeneous opposing replication explicitly instead of choosing an arbitrary sign).
     - Both BH (``q_pc_bh``) and Benjamini-Yekutieli (``q_pc_by``) multiplicity control.
     - Unified ``DonorEvidence`` ledger and Layer 2 ``FeatureMathReceipt`` replay support.
"""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
import math
import warnings
from typing import Any

import numpy as np

from .._identifiers import _validate_fit_params, factor_ids, id_key
from .._special import chi2_sf, f_sf, t_sf_two_sided
from ..exact_inference import DonorEvidence, exact_signflip_cr2, spa_signflip_cr2
from ..inference import bh_adjust, efron_empirical_null
from ..multicontrast import (
    _check_design_cluster_replicated_multi,
    _nb_moments_ext_zero_scipy,
    _smyth_eb_parameters_pure,
    _spd_inv_sqrt,
    matrix_eb_cr2,
    run_multicontrast_cr2,
    spline_basis,
)
from ..pipeline import run_de
from ..receipts import FeatureMathReceipt, generate_feature_receipt

_INV_LN2: float = 1.0 / math.log(2.0)
_SQRT3: float = math.sqrt(3.0)
_SPARSE_DISPATCH_N: int = 1024


# ===========================================================================
# 0. Zero-SciPy Input / Sparse CSR Helpers
# ===========================================================================


def _is_anndata_like(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var")


def _is_sparse_like(obj: Any) -> bool:
    return (
        hasattr(obj, "tocsr")
        and hasattr(obj, "toarray")
        and hasattr(obj, "shape")
        and not isinstance(obj, np.ndarray)
    )


def _extract_counts_shape(counts: Any) -> tuple[int, int, bool]:
    """Return ``(G, N, is_sparse_or_ad)`` without densifying sparse inputs."""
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


def _to_dense_genes_by_spots(counts: Any, col_idx: np.ndarray | None = None) -> np.ndarray:
    """Convert dense, duck-typed sparse, or AnnData-like counts to float64 ``(G, N_sub)``."""
    if _is_anndata_like(counts):
        mat = counts.X[col_idx, :] if col_idx is not None else counts.X
        if _is_sparse_like(mat):
            return np.asarray(mat.T.toarray(), dtype=np.float64)
        return np.asarray(mat, dtype=np.float64).T
    if _is_sparse_like(counts):
        mat = counts[:, col_idx] if col_idx is not None else counts
        return np.asarray(mat.toarray(), dtype=np.float64)
    arr = np.asarray(counts, dtype=np.float64)
    if col_idx is not None:
        return np.ascontiguousarray(arr[:, col_idx], dtype=np.float64)
    return arr


def _subset_sparse_genes_by_spots(counts: Any, col_idx: np.ndarray) -> Any:
    """Subset sparse or AnnData-like counts to ``col_idx`` keeping sparse storage."""
    if _is_anndata_like(counts):
        mat = counts.X[col_idx, :]
        if _is_sparse_like(mat):
            return mat.T.tocsr()
        return np.asarray(mat, dtype=np.float64).T
    if _is_sparse_like(counts):
        return counts[:, col_idx].tocsr()
    return np.ascontiguousarray(np.asarray(counts, dtype=np.float64)[:, col_idx], dtype=np.float64)


def _as_csr_buffers(
    counts: Any,
    col_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, Any]:
    """Return ``(indptr, indices, data, G, N, csr_obj)`` in genes-by-spots CSR without SciPy."""
    from .singlecell import _as_genes_by_cells_csr, _csr_c_buffers

    sub = _subset_sparse_genes_by_spots(counts, col_idx) if col_idx is not None else counts
    csr = _as_genes_by_cells_csr(sub)
    indptr, indices, data = _csr_c_buffers(csr)
    G, N = csr.shape
    return indptr, indices, data, int(G), int(N), csr


def _csr_row_block_dense(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    g0: int,
    g1: int,
    n_cols: int,
) -> np.ndarray:
    """Materialize a small ``(g1 - g0, n_cols)`` float64 block from CSR buffers (zero SciPy)."""
    b = g1 - g0
    out = np.zeros((b, n_cols), dtype=np.float64)
    p_start = int(indptr[g0])
    p_end = int(indptr[g1])
    if p_end <= p_start:
        return out
    lens = np.diff(indptr[g0 : g1 + 1])
    rows = np.repeat(np.arange(b, dtype=np.int64), lens)
    cols = indices[p_start:p_end]
    vals = data[p_start:p_end]
    np.add.at(out, (rows, cols), vals)
    return out


def _split_csr_columns_by_block(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    G: int,
    block_of_col: np.ndarray,
    local_col_of_col: np.ndarray,
    n_blocks: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split a genes-by-spots CSR into per-block CSR tuples in one O(nnz) vectorized pass."""
    nnz = int(indptr[G])
    if nnz == 0:
        empty_p = np.zeros(G + 1, dtype=np.int64)
        empty_i = np.zeros(0, dtype=np.int32)
        empty_d = np.zeros(0, dtype=np.float64)
        return [(empty_p.copy(), empty_i.copy(), empty_d.copy()) for _ in range(n_blocks)]

    row_lens = np.diff(indptr)
    rows = np.repeat(np.arange(G, dtype=np.int64), row_lens)
    blk_nz = block_of_col[indices]
    lcol_nz = local_col_of_col[indices]

    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for b in range(n_blocks):
        m = blk_nz == b
        if not np.any(m):
            out.append(
                (
                    np.zeros(G + 1, dtype=np.int64),
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64),
                )
            )
            continue
        r_b = rows[m]
        c_b = lcol_nz[m].astype(np.int32, copy=False)
        d_b = data[m].astype(np.float64, copy=False)
        counts_row = np.bincount(r_b, minlength=G)
        indptr_b = np.empty(G + 1, dtype=np.int64)
        indptr_b[0] = 0
        np.cumsum(counts_row, out=indptr_b[1:])
        out.append((indptr_b, c_b, d_b))
    return out


def _csr_col_sums(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    G: int,
    n_cols: int,
    valid_rows: np.ndarray | None = None,
) -> np.ndarray:
    """Compute column sums of a CSR matrix over valid rows in O(nnz) without SciPy."""
    if data.size == 0:
        return np.zeros(n_cols, dtype=np.float64)
    if valid_rows is None or bool(np.all(valid_rows)):
        return np.bincount(indices, weights=data, minlength=n_cols).astype(np.float64, copy=False)
    row_lens = np.diff(indptr)
    rows = np.repeat(np.arange(G, dtype=np.int64), row_lens)
    keep = valid_rows[rows]
    if not np.any(keep):
        return np.zeros(n_cols, dtype=np.float64)
    return np.bincount(indices[keep], weights=data[keep], minlength=n_cols).astype(
        np.float64, copy=False
    )


def _valid_csr_rows_strict(
    indptr: np.ndarray,
    data: np.ndarray,
    G: int,
) -> np.ndarray:
    """Return boolean mask of rows whose stored entries are all finite and >= 0."""
    valid = np.ones(G, dtype=bool)
    if data.size == 0:
        return valid
    bad_nz = (~np.isfinite(data)) | (data < 0.0)
    if not np.any(bad_nz):
        return valid
    row_lens = np.diff(indptr)
    rows = np.repeat(np.arange(G, dtype=np.int64), row_lens)
    valid[np.unique(rows[bad_nz])] = False
    return valid


def _by_adjust(p_values: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Yekutieli (2001) FDR adjustment under arbitrary dependence (zero SciPy)."""
    p = np.asarray(p_values, dtype=np.float64)
    q_bh = bh_adjust(p)
    finite = np.isfinite(p)
    m = int(np.sum(finite))
    if m == 0:
        return q_bh
    h_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    out = np.full(p.shape, np.nan, dtype=np.float64)
    out[finite] = np.minimum(1.0, q_bh[finite] * h_m)
    return out


def _validate_coords(coords: Any, n_spots: int, *, allow_3d: bool = True) -> np.ndarray:
    """Validate 2-D (or optionally 3-D) finite spot coordinates."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != n_spots:
        exp = f"({n_spots}, 2) or ({n_spots}, 3)" if allow_3d else f"({n_spots}, 2)"
        raise ValueError(f"coords must have shape {exp}, got {arr.shape}.")
    if allow_3d:
        if arr.shape[1] not in (2, 3):
            raise ValueError(
                f"coords must have shape ({n_spots}, 2) or ({n_spots}, 3), got {arr.shape}."
            )
    else:
        if arr.shape[1] != 2:
            raise ValueError(f"coords must have shape ({n_spots}, 2), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("coords must contain only finite numeric coordinates.")
    return np.ascontiguousarray(arr, dtype=np.float64)


# ===========================================================================
# 1. Spatial Tiling, Basis Orthogonalization, & Sparse Multi-Contrast CR2
# ===========================================================================


def _partition_2d_tiles(xy: np.ndarray, n_tiles: int) -> np.ndarray:
    """Partition 2-D/3-D coordinates into balanced, spatially contiguous rectangular tiles.

    Coincident spots sharing identical coordinates are always kept together in the
    same spatial block so degenerate/duplicate coordinates can never manufacture fake replication.
    """
    m = xy.shape[0]
    if m == 0:
        return np.zeros(0, dtype=np.int64)

    uniq_xy, inv_site, site_weights = np.unique(
        xy, axis=0, return_inverse=True, return_counts=True
    )
    n_sites = uniq_xy.shape[0]
    k = max(1, min(int(n_tiles), n_sites))
    if k == 1:
        return np.zeros(m, dtype=np.int64)

    x = uniq_xy[:, 0]
    y = uniq_xy[:, 1]
    nx = max(1, min(k, int(round(math.sqrt(float(k))))))
    base_ny = k // nx
    rem = k % nx
    ny_per_strip = [base_ny + (1 if j < rem else 0) for j in range(nx)]

    order_x = np.lexsort((y, x))
    cum_w_x = np.cumsum(site_weights[order_x])
    total_w = float(cum_w_x[-1])

    site_tile = np.empty(n_sites, dtype=np.int64)
    start = 0
    tile_cursor = 0
    tiles_done = 0
    for s_i, ny_j in enumerate(ny_per_strip):
        tiles_done += ny_j
        if s_i == nx - 1:
            end = n_sites
        else:
            target_w = (total_w * tiles_done) / float(k)
            end = int(np.searchsorted(cum_w_x, target_w, side="right"))
            min_end = start + 1
            max_end = n_sites - (nx - 1 - s_i)
            end = max(min_end, min(end, max_end))
        strip_sites = order_x[start:end]
        start = end

        if ny_j <= 1 or strip_sites.size <= 1:
            site_tile[strip_sites] = tile_cursor
            tile_cursor += 1
            continue

        order_y = np.lexsort((x[strip_sites], y[strip_sites]))
        strip_sorted = strip_sites[order_y]
        ns = strip_sorted.size
        cum_w_y = np.cumsum(site_weights[strip_sorted])
        strip_w = float(cum_w_y[-1])
        s_start = 0
        for r_idx in range(ny_j):
            if r_idx == ny_j - 1:
                s_end = ns
            else:
                target_wy = (strip_w * (r_idx + 1)) / float(ny_j)
                s_end = int(np.searchsorted(cum_w_y, target_wy, side="right"))
                min_se = s_start + 1
                max_se = ns - (ny_j - 1 - r_idx)
                s_end = max(min_se, min(s_end, max_se))
            if s_end > s_start:
                site_tile[strip_sorted[s_start:s_end]] = tile_cursor
                tile_cursor += 1
            s_start = s_end

    spot_tiles = site_tile[inv_site]
    _, dense_ids = np.unique(spot_tiles, return_inverse=True)
    return dense_ids.astype(np.int64)


def _build_spatial_blocks(
    coords: np.ndarray,
    donor_or_section_ids: Any | None,
    *,
    n_spatial_tiles: int | None,
    min_clusters: int,
    default_tiles: int,
    preserve_sections: bool = False,
) -> tuple[np.ndarray, str, int, np.ndarray | None]:
    """Construct spatial block / section cluster IDs for CR2 inference.

    When ``preserve_sections=True`` (e.g. between-section domain contrasts), sections are NEVER
    sub-tiled into pseudo-independent blocks.
    """
    n = coords.shape[0]
    if n < 2:
        raise ValueError(f"At least 2 spatial spots are required, got N={n}.")

    if n_spatial_tiles is not None:
        if isinstance(n_spatial_tiles, (bool, np.bool_)) or not isinstance(
            n_spatial_tiles, (int, np.integer)
        ):
            raise TypeError(f"n_spatial_tiles must be an integer >= 2, got {n_spatial_tiles!r}.")
        if int(n_spatial_tiles) < 2:
            raise ValueError(f"n_spatial_tiles must be >= 2, got {n_spatial_tiles}.")

    sec_codes: np.ndarray | None = None
    if donor_or_section_ids is not None:
        sec_levels, sec_codes = factor_ids(donor_or_section_ids, "donor_or_section_ids")
        if len(sec_codes) != n:
            raise ValueError(
                f"donor_or_section_ids length ({len(sec_codes)}) must match N={n} spots."
            )
        n_sec = len(sec_levels)

        if preserve_sections or (n_spatial_tiles is None and n_sec >= max(4, min_clusters)):
            return sec_codes.astype(np.int64), "donor_or_section", int(n_sec), sec_codes

        target_total = (
            int(n_spatial_tiles)
            if n_spatial_tiles is not None
            else max(default_tiles, min_clusters, 2 * n_sec)
        )
        target_total = min(target_total, n)
        if target_total <= n_sec:
            return sec_codes.astype(np.int64), "donor_or_section", int(n_sec), sec_codes

        sec_sites = np.array(
            [np.unique(coords[sec_codes == s_idx], axis=0).shape[0] for s_idx in range(n_sec)],
            dtype=np.int64,
        )
        alloc = np.ones(n_sec, dtype=np.int64)
        extra = min(target_total - n_sec, int(np.sum(np.maximum(sec_sites - 1, 0))))
        if extra > 0:
            weights = np.maximum(sec_sites - 1, 0).astype(np.float64)
            raw_extra = (weights / float(np.sum(weights))) * extra
            add = np.minimum(np.floor(raw_extra).astype(np.int64), np.maximum(sec_sites - alloc, 0))
            alloc += add
            left = extra - int(np.sum(add))
            if left > 0:
                frac = raw_extra - np.floor(raw_extra)
                for s_idx in np.argsort(-frac):
                    if left <= 0:
                        break
                    if alloc[s_idx] < sec_sites[s_idx]:
                        alloc[s_idx] += 1
                        left -= 1

        block_ids = np.empty(n, dtype=np.int64)
        cursor = 0
        for s_idx in range(n_sec):
            mask = sec_codes == s_idx
            local_tiles = _partition_2d_tiles(coords[mask], int(alloc[s_idx]))
            block_ids[mask] = local_tiles + cursor
            cursor += int(np.max(local_tiles)) + 1
        _, dense_blocks = np.unique(block_ids, return_inverse=True)
        return (
            dense_blocks.astype(np.int64),
            "section_spatial_tiles",
            int(np.max(dense_blocks)) + 1,
            sec_codes,
        )

    target_tiles = (
        int(n_spatial_tiles) if n_spatial_tiles is not None else max(default_tiles, min_clusters)
    )
    target_tiles = max(2, min(target_tiles, n))
    tiles = _partition_2d_tiles(coords, target_tiles)
    return tiles, "spatial_tiles", int(np.max(tiles)) + 1, None


def _normalize_coords_unit(coords: np.ndarray, sec_codes: np.ndarray | None) -> np.ndarray:
    """Normalize coordinates to [0, 1] per section (when available) or globally."""
    out = np.empty_like(coords, dtype=np.float64)
    n_ax = coords.shape[1]
    if sec_codes is not None:
        for s_idx in range(int(np.max(sec_codes)) + 1):
            m = sec_codes == s_idx
            sub = coords[m]
            for ax in range(n_ax):
                lo = float(np.min(sub[:, ax]))
                hi = float(np.max(sub[:, ax]))
                out[m, ax] = (sub[:, ax] - lo) / (hi - lo) if hi > lo else 0.5
    else:
        for ax in range(n_ax):
            lo = float(np.min(coords[:, ax]))
            hi = float(np.max(coords[:, ax]))
            out[:, ax] = (coords[:, ax] - lo) / (hi - lo) if hi > lo else 0.5
    return out


def _coerce_covariates(
    covariates: Any | None,
    n: int,
    col_idx: np.ndarray | None = None,
) -> np.ndarray | None:
    if covariates is None:
        return None
    Z = np.asarray(covariates, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    elif Z.ndim != 2:
        raise ValueError(f"covariates must be 1-D or 2-D, got shape {Z.shape}.")
    if Z.shape[0] != n:
        raise ValueError(f"covariates row count ({Z.shape[0]}) must match N={n} spots.")
    if col_idx is not None:
        Z = Z[col_idx]
    if not np.all(np.isfinite(Z)):
        raise ValueError("covariates must contain only finite numeric values.")
    return Z


def _orthonormal_basis_cols(M: np.ndarray) -> np.ndarray:
    """Return an orthonormal column basis spanning ``col(M)`` with scale-invariant column balancing."""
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


def _reduce_tested_against_nuisance(
    B_tested: np.ndarray,
    nuisance_blocks: list[np.ndarray],
    *,
    context_label: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Project ``B_tested`` orthogonal to all nuisance columns and return full-rank ``(X, C, q_eff)``."""
    N = B_tested.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    extra_nuis = [b for b in nuisance_blocks if b is not None and b.size > 0 and b.shape[1] > 0]
    N_full = np.hstack([ones] + extra_nuis) if extra_nuis else ones
    Q_nuis = _orthonormal_basis_cols(N_full)

    B_scales = np.max(np.abs(B_tested), axis=0)
    nz_b = B_scales > 0.0
    if not np.any(nz_b):
        raise ValueError(f"{context_label} basis has zero variance.")
    B_s = B_tested[:, nz_b] / B_scales[nz_b]
    B_res = B_s - Q_nuis @ (Q_nuis.T @ B_s)

    U_b, s_b, _ = np.linalg.svd(B_res, full_matrices=False)
    b_max = float(np.linalg.svd(B_s, compute_uv=False)[0])
    keep = s_b > max(
        1e-8 * max(b_max, 1e-30),
        max(B_res.shape) * np.finfo(np.float64).eps * max(b_max, 1e-30),
    )
    q_eff = int(np.sum(keep))
    if q_eff == 0:
        raise ValueError(
            f"{context_label} contrast is collinear with supplied covariates/nuisance design (not estimable)."
        )

    B_eff = U_b[:, :q_eff] * math.sqrt(float(N))
    if extra_nuis:
        N_extra = np.hstack(extra_nuis)
        N_ex_c = N_extra - np.mean(N_extra, axis=0, keepdims=True)
        Q_ex = _orthonormal_basis_cols(N_ex_c)
        N_design = (
            np.column_stack([ones, Q_ex * math.sqrt(float(N))]) if Q_ex.shape[1] > 0 else ones
        )
    else:
        N_design = ones

    X = np.column_stack([N_design, B_eff])
    F = X.shape[1]
    start_col = N_design.shape[1]
    C = np.zeros((q_eff, F), dtype=np.float64)
    for j in range(q_eff):
        C[j, start_col + j] = 1.0
    return X, C, q_eff


def _compute_sparse_size_factors(
    csr: Any,
    clusters: np.ndarray,
    norm_method: str,
    size_factors: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute O(nnz) pool-deconvolved size factors and centered log offsets (zero SciPy)."""
    from ..scale import (
        dispersion_unbiased_size_factors,
        median_of_ratios_size_factors,
        normalize_norm_method,
    )
    from .singlecell import (
        _valid_csr_rows,
        aggregate_pseudobulk,
        sparse_library_size_factors,
        sparse_median_of_ratios_size_factors,
    )

    _, N = csr.shape
    nm = normalize_norm_method(norm_method)
    if size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf.shape != (N,) or not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
        log_off = np.log(sf)
        log_off -= float(np.mean(log_off))
        return sf, log_off

    direct_sf = sparse_median_of_ratios_size_factors if nm == "mor" else sparse_library_size_factors
    valid_rows = _valid_csr_rows(csr)
    if nm in ("unbiased", "mor") and int(np.count_nonzero(valid_rows)) >= 30:
        norm_csr = csr if valid_rows.all() else csr[valid_rows]
        pb_sf = aggregate_pseudobulk(norm_csr, donor_ids=clusters, cell_types=None, min_cells=1)
        Y_pool = pb_sf["counts"]
        M_pool = Y_pool.shape[1]
        if M_pool >= 4:
            sf_pool = (
                dispersion_unbiased_size_factors(Y_pool)
                if nm == "unbiased"
                else median_of_ratios_size_factors(Y_pool)
            )
            per_cell_pool = sf_pool / np.maximum(pb_sf["n_cells"].astype(np.float64), 1.0)
            lib_cell = sparse_library_size_factors(norm_csr)
            gid_sf = pb_sf["cell_group_idx"]
            sf = lib_cell.copy()
            for m_idx in range(M_pool):
                m_mask = gid_sf == m_idx
                if np.any(m_mask):
                    mean_l = float(np.mean(lib_cell[m_mask]))
                    if mean_l > 0.0:
                        sf[m_mask] = per_cell_pool[m_idx] * (lib_cell[m_mask] / mean_l)
            log_sf = np.log(np.maximum(sf, 1e-12))
            log_sf -= float(np.mean(log_sf))
            return np.exp(log_sf), log_sf

    sf = direct_sf(csr)
    log_sf = np.log(np.maximum(sf, 1e-12))
    log_sf -= float(np.mean(log_sf))
    return np.exp(log_sf), log_sf


def _nb_huber_moments_chunk(
    mu_b: np.ndarray,
    phi_b: np.ndarray,
    c_huber: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact NB Huber moments (a, m, q2) on a (B, N) chunk via native C++ or zero-SciPy."""
    from ..native_backend import native_available, nb_huber_moments_native

    if not np.isfinite(c_huber):
        zeros = np.zeros_like(mu_b, dtype=np.float64)
        ones = np.ones_like(mu_b, dtype=np.float64)
        return zeros, ones, ones
    if native_available():
        return nb_huber_moments_native(mu_b, phi_b, c=c_huber)
    a, m, q2, _ = _nb_moments_ext_zero_scipy(mu_b, phi_b, c_huber)
    return a, m, q2


_SPARSE_MC_FN: Any | None = None
_SPARSE_MC_CHECKED: bool = False
_SPARSE_GLM_ONLY_FN: Any | None = None
_SPARSE_GLM_ONLY_CHECKED: bool = False


def _get_sparse_glm_only_fn() -> Any | None:
    """Return ctypes handle to ``quickmaffs_fit_huber_nb_glm_only_csr_f64`` in ``libquickmaffs_sparse``."""
    global _SPARSE_GLM_ONLY_FN, _SPARSE_GLM_ONLY_CHECKED
    if _SPARSE_GLM_ONLY_CHECKED:
        return _SPARSE_GLM_ONLY_FN
    _SPARSE_GLM_ONLY_CHECKED = True
    from .singlecell import _load_sparse_lib

    lib = _load_sparse_lib()
    if lib is None or not hasattr(lib, "quickmaffs_fit_huber_nb_glm_only_csr_f64"):
        return None
    fn = lib.quickmaffs_fit_huber_nb_glm_only_csr_f64
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    fn.argtypes = [
        c_i64_p,          # indptr
        c_i32_p,          # indices
        c_f64_p,          # data
        c_f64_p,          # X (N * F)
        c_f64_p,          # log_offset (N)
        c_f64_p,          # contrast (F)
        c_i32_p,          # clusters (nullable)
        ctypes.c_size_t,  # G
        ctypes.c_size_t,  # N
        ctypes.c_size_t,  # F
        ctypes.c_double,  # c_huber
        ctypes.c_size_t,  # max_iter
        ctypes.c_double,  # tol
        ctypes.c_size_t,  # n_threads
        ctypes.c_int,     # fast_moments
        c_f64_p,          # out_beta (G * F)
        c_f64_p,          # out_phi_group (G)
        c_u8_p,           # out_converged (G)
        c_i32_p,          # out_n_iter (G)
    ]
    fn.restype = ctypes.c_int
    _SPARSE_GLM_ONLY_FN = fn
    return _SPARSE_GLM_ONLY_FN


def _get_sparse_multicontrast_fn() -> Any | None:
    """Return ctypes handle to ``quickmaffs_csr_multicontrast_cr2_f64`` in ``libquickmaffs_sparse``."""
    global _SPARSE_MC_FN, _SPARSE_MC_CHECKED
    if _SPARSE_MC_CHECKED:
        return _SPARSE_MC_FN
    _SPARSE_MC_CHECKED = True
    from .singlecell import _load_sparse_lib

    lib = _load_sparse_lib()
    if lib is None or not hasattr(lib, "quickmaffs_csr_multicontrast_cr2_f64"):
        return None
    fn = lib.quickmaffs_csr_multicontrast_cr2_f64
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    fn.argtypes = [
        c_i64_p,          # indptr
        c_i32_p,          # indices
        c_f64_p,          # data
        c_f64_p,          # X (N * F)
        c_f64_p,          # log_offset (N)
        c_f64_p,          # C (q * F)
        c_i32_p,          # cl_inv (N)
        c_f64_p,          # beta (G * F)
        c_f64_p,          # phi (G)
        c_u8_p,           # fit_valid (G)
        ctypes.c_size_t,  # G
        ctypes.c_size_t,  # N
        ctypes.c_size_t,  # F
        ctypes.c_size_t,  # q
        ctypes.c_size_t,  # P
        ctypes.c_double,  # c_huber
        ctypes.c_int,     # design_rep
        ctypes.c_size_t,  # n_threads
        c_f64_p,          # out_v_sand (G * q * q)
        c_f64_p,          # out_v_mod (G * q * q)
        c_f64_p,          # out_eta_raw (G)
        c_u8_p,           # out_rep (G)
        c_u8_p,           # out_valid_input (G)
        c_f64_p,          # out_mean_mu (G)
        c_f64_p,          # out_z_cluster (nullable, G * P * q)
    ]
    fn.restype = ctypes.c_int
    _SPARSE_MC_FN = fn
    return _SPARSE_MC_FN


def _run_sparse_multicontrast_spatial_cr2(
    counts: Any,
    X: np.ndarray,
    C: np.ndarray,
    *,
    clusters: np.ndarray,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    c_huber: float = 1.8,
    eb_small_n_threshold: float = 6.0,
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = True,
    n_threads: int = 1,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Sparse-CSR first multi-contrast HTZ CR2 engine (zero full dense G x N matrix).

    - When ``q == 1``: dispatches directly to ``fit_singlecell_cr2(mode="cell_csr")``.
    - When ``q >= 2``: fits the Huberized NB GLM ONCE in OpenMP C++17 CSR
      (``fit_huber_nb_csr_native``), then evaluates exact cluster-level Bell-McCaffrey CR2
      and Pustejovsky-Tipton HTZ F-tests in L3-cache-bounded ``chunk_size`` gene blocks via
      BLAS ``DGEMM``, followed by GL(q)-invariant Smyth EB moderation and exact ``f_sf``.
    """
    from .singlecell import fit_huber_nb_csr_native, fit_singlecell_cr2

    indptr, indices, data, G, N, csr = _as_csr_buffers(counts)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    C_c = np.ascontiguousarray(C, dtype=np.float64)
    if C_c.ndim == 1:
        C_c = C_c.reshape(1, -1)
    q, F = C_c.shape

    _, cl_inv = np.unique(clusters, return_inverse=True)
    P = int(np.max(cl_inv)) + 1

    # Fast exact 1-df CSR path
    if q == 1:
        sc_res = fit_singlecell_cr2(
            csr,
            X_c,
            C_c[0],
            clusters=clusters,
            mode="cell_csr",
            size_factors=size_factors,
            gamma_scale=0.0,
            c_huber=c_huber,
            eb_small_n_threshold=eb_small_n_threshold,
            n_threads=n_threads,
            norm_method=norm_method,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
        )
        fit = sc_res["fit"]
        testable = np.asarray(fit["testable"], dtype=bool)
        t_st = np.asarray(fit["t_stat"], dtype=np.float64)
        df_eff = np.asarray(fit["df_eff"], dtype=np.float64)
        p_omn = np.asarray(sc_res["p_comp"], dtype=np.float64)
        q_omn = np.asarray(sc_res["q_comp"], dtype=np.float64)
        F_stat = np.where(testable, t_st * t_st, np.where(np.isfinite(p_omn), 0.0, np.nan))
        return {
            "fit": fit,
            "beta": np.asarray(fit["beta"], dtype=np.float64),
            "phi_group": np.asarray(fit["phi_group"], dtype=np.float64),
            "converged": np.asarray(fit["converged"], dtype=bool),
            "size_factors": np.asarray(sc_res["size_factors"], dtype=np.float64),
            "log_offset": np.log(np.maximum(np.asarray(sc_res["size_factors"], dtype=np.float64), 1e-12))
            - float(np.mean(np.log(np.maximum(np.asarray(sc_res["size_factors"], dtype=np.float64), 1e-12)))),
            "sample_weights": np.asarray(fit.get("sample_weights", np.ones(N, dtype=np.float64)), dtype=np.float64),
            "F_stat": F_stat,
            "df1": np.where(np.isfinite(p_omn), 1.0, np.nan),
            "df2": df_eff,
            "eta_htz": df_eff.copy(),
            "p_omnibus": p_omn,
            "q_omnibus": q_omn,
            "testable": testable,
            "q_eff": 1,
            "contrast_lfc_log2": np.asarray(sc_res["lfc_log2"], dtype=np.float64)[:, None],
            "contrast_se_log2": np.asarray(sc_res["se_comp_log2"], dtype=np.float64)[:, None],
            "contrast_t_stat": t_st[:, None],
            "contrast_df_eff": df_eff[:, None],
            "contrast_p_raw": p_omn[:, None],
            "contrast_q_fdr": q_omn[:, None],
            "contrast_testable": testable[:, None],
            "mode_selected": "sparse_cell_csr_1df",
        }

    # Multi-contrast (q >= 2) sparse CSR path
    sf, log_off = _compute_sparse_size_factors(csr, clusters, norm_method, size_factors)
    c_dummy = C_c[0].copy()
    if float(np.linalg.norm(c_dummy)) <= 0.0:
        c_dummy = np.zeros(F, dtype=np.float64)
        c_dummy[0] = 1.0

    glm_fn = _get_sparse_glm_only_fn()
    if glm_fn is not None and G > 0:
        indptr_c = np.ascontiguousarray(indptr, dtype=np.int64)
        indices_c = np.ascontiguousarray(indices, dtype=np.int32)
        data_c = np.ascontiguousarray(data, dtype=np.float64)
        log_off_c = np.ascontiguousarray(log_off, dtype=np.float64)
        c_dum_c = np.ascontiguousarray(c_dummy, dtype=np.float64)
        out_beta = np.zeros((G, F), dtype=np.float64)
        out_phi = np.zeros((G, 1), dtype=np.float64)
        out_conv = np.ones(G, dtype=np.uint8)
        out_niter = np.zeros(G, dtype=np.int32)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        rc_glm = int(
            glm_fn(
                indptr_c.ctypes.data_as(c_i64_p),
                indices_c.ctypes.data_as(c_i32_p),
                data_c.ctypes.data_as(c_f64_p),
                X_c.ctypes.data_as(c_f64_p),
                log_off_c.ctypes.data_as(c_f64_p),
                c_dum_c.ctypes.data_as(c_f64_p),
                ctypes.cast(0, c_i32_p),
                ctypes.c_size_t(G),
                ctypes.c_size_t(N),
                ctypes.c_size_t(F),
                ctypes.c_double(float(c_huber)),
                ctypes.c_size_t(25),
                ctypes.c_double(1e-6),
                ctypes.c_size_t(max(0, int(n_threads))),
                ctypes.c_int(1),
                out_beta.ctypes.data_as(c_f64_p),
                out_phi.ctypes.data_as(c_f64_p),
                out_conv.ctypes.data_as(c_u8_p),
                out_niter.ctypes.data_as(c_i32_p),
            )
        )
        if rc_glm == 0:
            fit = {
                "beta": out_beta,
                "phi_group": out_phi,
                "converged": out_conv.astype(bool),
                "n_iter": out_niter,
            }
        else:
            fit = fit_huber_nb_csr_native(
                counts_csr=csr,
                X=X_c,
                log_offset=log_off,
                contrast=c_dummy,
                clusters=clusters,
                c_huber=c_huber,
                use_sample_weights=False,
                max_iter=25,
                tol=1e-6,
                eb_small_n_threshold=0.0,
                n_threads=n_threads,
                fast_moments=True,
                eb_mode="upward_safe",
                allow_underdispersion=allow_underdispersion,
            )
    else:
        fit = fit_huber_nb_csr_native(
            counts_csr=csr,
            X=X_c,
            log_offset=log_off,
            contrast=c_dummy,
            clusters=clusters,
            c_huber=c_huber,
            use_sample_weights=False,
            max_iter=25,
            tol=1e-6,
            eb_small_n_threshold=0.0,
            n_threads=n_threads,
            fast_moments=True,
            eb_mode="upward_safe",
            allow_underdispersion=allow_underdispersion,
        )
    beta = np.asarray(fit["beta"], dtype=np.float64)
    phi_1d = np.asarray(fit["phi_group"], dtype=np.float64)[:, 0]
    conv = np.asarray(fit["converged"], dtype=bool)
    # Spec 08.1 (N1): Exclude non-converged GLM fits from CR2, EB, and omnibus inference
    fit_valid = np.all(np.isfinite(beta), axis=1) & np.isfinite(phi_1d) & conv

    # Spec 08.1 (N2): Equilibrate contrast rows onto an exact orthonormal row-space basis C_orth
    # with C_c == T_c @ C_orth using overflow/underflow-safe max-abs scaling so rank, conditioning,
    # CR2, EB, and omnibus F/p are strictly invariant to arbitrary row rescaling (incl. 1e-180).
    row_max_c = np.max(np.abs(C_c), axis=1) if C_c.size else np.zeros(0, dtype=np.float64)
    c_full_rank = (
        (q <= F)
        and bool(np.all(np.isfinite(C_c)))
        and bool(np.all(row_max_c > 0.0))
    )
    if c_full_rank:
        C_m = C_c / row_max_c[:, None]
        unit_n_c = np.linalg.norm(C_m, axis=1)
        if bool(np.all(np.isfinite(unit_n_c))) and bool(np.all(unit_n_c > 0.0)):
            C_eq = C_m / unit_n_c[:, None]
            U_c, s_c, Vt_c = np.linalg.svd(C_eq, full_matrices=False)
            if (
                s_c.size == q
                and bool(np.all(np.isfinite(s_c)))
                and float(s_c[-1]) > 1e-12 * max(float(s_c[0]), 1e-30)
            ):
                C_orth = np.ascontiguousarray(Vt_c[:q, :], dtype=np.float64)
                T_c = np.ascontiguousarray(C_c @ C_orth.T, dtype=np.float64)
            else:
                c_full_rank = False
        else:
            c_full_rank = False
    if not c_full_rank:
        C_orth = C_c
        T_c = np.eye(q, dtype=np.float64)

    design_rep = bool(c_full_rank) and _check_design_cluster_replicated_multi(X_c, C_orth, clusters)
    theta_g = beta @ C_c.T  # (G, q) physical contrast effects
    theta_orth = beta @ C_orth.T  # (G, q) orthonormal contrast effects

    V_sand_all = np.zeros((G, q, q), dtype=np.float64)
    V_mod_all = np.zeros((G, q, q), dtype=np.float64)
    eta_raw_all = np.full(G, float(q), dtype=np.float64)
    rep_all = np.zeros(G, dtype=bool)
    valid_input_all = np.ones(G, dtype=bool)
    mean_mu_all = np.zeros(G, dtype=np.float64)
    Z_cluster_scores = np.zeros((G, P, q), dtype=np.float64) if eb_mode == "matrix_eb" else None

    diag_q = np.arange(q)
    mc_fn = _get_sparse_multicontrast_fn()
    used_native_mc = False
    if mc_fn is not None and G > 0:
        indptr_c = np.ascontiguousarray(indptr, dtype=np.int64)
        indices_c = np.ascontiguousarray(indices, dtype=np.int32)
        data_c = np.ascontiguousarray(data, dtype=np.float64)
        log_off_c = np.ascontiguousarray(log_off, dtype=np.float64)
        cl_inv_c = np.ascontiguousarray(cl_inv, dtype=np.int32)
        beta_c = np.ascontiguousarray(beta, dtype=np.float64)
        phi_c = np.ascontiguousarray(phi_1d, dtype=np.float64)
        fit_valid_u8 = np.ascontiguousarray(fit_valid, dtype=np.uint8)
        rep_u8 = np.zeros(G, dtype=np.uint8)
        val_in_u8 = np.ones(G, dtype=np.uint8)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        z_ptr = (
            Z_cluster_scores.ctypes.data_as(c_f64_p)
            if Z_cluster_scores is not None
            else ctypes.cast(0, c_f64_p)
        )
        rc = int(
            mc_fn(
                indptr_c.ctypes.data_as(c_i64_p),
                indices_c.ctypes.data_as(c_i32_p),
                data_c.ctypes.data_as(c_f64_p),
                X_c.ctypes.data_as(c_f64_p),
                log_off_c.ctypes.data_as(c_f64_p),
                C_orth.ctypes.data_as(c_f64_p),
                cl_inv_c.ctypes.data_as(c_i32_p),
                beta_c.ctypes.data_as(c_f64_p),
                phi_c.ctypes.data_as(c_f64_p),
                fit_valid_u8.ctypes.data_as(c_u8_p),
                ctypes.c_size_t(G),
                ctypes.c_size_t(N),
                ctypes.c_size_t(F),
                ctypes.c_size_t(q),
                ctypes.c_size_t(P),
                ctypes.c_double(float(c_huber)),
                ctypes.c_int(1 if design_rep else 0),
                ctypes.c_size_t(max(0, int(n_threads))),
                V_sand_all.ctypes.data_as(c_f64_p),
                V_mod_all.ctypes.data_as(c_f64_p),
                eta_raw_all.ctypes.data_as(c_f64_p),
                rep_u8.ctypes.data_as(c_u8_p),
                val_in_u8.ctypes.data_as(c_u8_p),
                mean_mu_all.ctypes.data_as(c_f64_p),
                z_ptr,
            )
        )
        if rc == 0:
            rep_all = rep_u8 != 0
            valid_input_all = val_in_u8 != 0
            used_native_mc = True

    if not used_native_mc:
        XX_flat = np.ascontiguousarray((X_c[:, :, None] * X_c[:, None, :]).reshape(N, F * F))
        cl_masks = [np.flatnonzero(cl_inv == p) for p in range(P)]
        X_cl = [np.ascontiguousarray(X_c[m]) for m in cl_masks]
        XX_cl = [np.ascontiguousarray(XX_flat[m]) for m in cl_masks]
        valid_input_all = _valid_csr_rows_strict(indptr, data, G)
        fq = F * q

        for g0 in range(0, G, chunk_size):
            g1 = min(G, g0 + chunk_size)
            B = g1 - g0
            Yb = _csr_row_block_dense(indptr, indices, data, g0, g1, N)
            beta_b = beta[g0:g1]
            phi_b = np.maximum(phi_1d[g0:g1], 0.0)
            valid_in_b = valid_input_all[g0:g1] & np.all(np.isfinite(Yb) & (Yb >= 0.0), axis=1)
            valid_b = fit_valid[g0:g1] & valid_in_b
            nnz_pos_b = np.sum(np.where(valid_in_b[:, None], Yb > 0.0, False), axis=1)
            valid_b &= nnz_pos_b >= 2

            eta_b = np.clip(beta_b @ X_c.T + log_off[None, :], -20.0, 20.0)
            mu_b = np.exp(eta_b)
            mean_mu_all[g0:g1] = np.mean(mu_b, axis=1)
            var_nb = np.maximum(mu_b + phi_b[:, None] * (mu_b * mu_b), 1e-18)
            sd_nb = np.sqrt(var_nb)
            r_b = (np.where(valid_in_b[:, None], Yb, 0.0) - mu_b) / sd_nb
            psi_b = np.clip(r_b, -c_huber, c_huber) if np.isfinite(c_huber) else r_b
            a_b, m_b, q2_b = _nb_huber_moments_chunk(mu_b, phi_b[:, None], c_huber)

            u_sc = (mu_b / sd_nb) * (psi_b - a_b)
            bw = (mu_b * mu_b / var_nb) * np.maximum(m_b, 1e-8)
            # Centered Huber score variance: Var(psi - a) = E[psi^2] - a^2
            mw = (mu_b * mu_b / var_nb) * np.maximum(q2_b - a_b * a_b, 1e-8)
            u_sc[~valid_b] = 0.0
            bw[~valid_b] = 0.0
            mw[~valid_b] = 0.0

            # Total bread H_b (B, F, F) and total model meat M_mod_b (B, F, F) via BLAS DGEMM
            H_b = (bw @ XX_flat).reshape(B, F, F)
            H_b = 0.5 * (H_b + np.swapaxes(H_b, 1, 2))
            M_mod_b = (mw @ XX_flat).reshape(B, F, F)
            M_mod_b = 0.5 * (M_mod_b + np.swapaxes(M_mod_b, 1, 2))

            eig_h, U_h = np.linalg.eigh(H_b)
            d_max = np.maximum(eig_h[:, -1], 0.0)
            pos_h = eig_h > (1e-10 * np.maximum(d_max[:, None], 1e-30))
            inv_eig = np.where(pos_h, 1.0 / np.maximum(eig_h, 1e-30), 0.0)
            inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-30)), 0.0)

            B_mat = np.matmul(U_h * inv_eig[:, None, :], np.swapaxes(U_h, 1, 2))
            B_half = np.matmul(U_h * inv_sq[:, None, :], np.swapaxes(U_h, 1, 2))

            # Model covariance V_mod = C_orth B M_mod B C_orth^T
            V_g = np.einsum("gij,qj->giq", B_mat, C_orth)  # (B, F, q)
            V_mod = np.einsum("gip,gij,gjq->gpq", V_g, M_mod_b, V_g)
            V_mod = 0.5 * (V_mod + np.swapaxes(V_mod, 1, 2))
            V_mod[:, diag_q, diag_q] = np.maximum(V_mod[:, diag_q, diag_q], 1e-18)

            # Estimability & whitened contrast Vtw (B, q, F) on orthonormal rowspace C_orth
            c_proj = np.einsum("qf,gfi->gqi", C_orth, U_h)
            c_null2 = np.sum(np.where(~pos_h[:, None, :], c_proj * c_proj, 0.0), axis=(1, 2))
            c_norm2 = max(float(q) if c_full_rank else float(np.sum(C_orth * C_orth)), 1e-30)
            rep_b = valid_b & design_rep & (d_max > 1e-30) & (c_null2 <= 1e-14 * c_norm2)

            Vw = np.einsum("qf,gfj->gqj", C_orth, B_half)  # (B, q, F)
            Omega = np.matmul(Vw, np.swapaxes(Vw, 1, 2))
            Omega = 0.5 * (Omega + np.swapaxes(Omega, 1, 2))
            _, Om_ih, eo_b = _spd_inv_sqrt(Omega)
            eo_min = np.min(eo_b, axis=1)
            eo_max = np.max(eo_b, axis=1)
            rep_b &= (eo_min > 1e-12 * np.maximum(eo_max, 1e-30)) & (eo_min > 1e-30)
            Vtw = np.matmul(Om_ih, Vw)  # (B, q, F)

            V_sand = np.zeros((B, q, q), dtype=np.float64)
            E_V = np.zeros((B, q, q), dtype=np.float64)
            diag_part = np.zeros(B, dtype=np.float64)
            use_direct_htz = P <= 256
            D_all_b = np.zeros((P, B, F, q), dtype=np.float64) if use_direct_htz else None
            G4_mat = None if use_direct_htz else np.zeros((B, fq, fq), dtype=np.float64)
            n_active_cl = np.zeros(B, dtype=np.int64)

            for p_idx in range(P):
                m_idx = cl_masks[p_idx]
                g_p = u_sc[:, m_idx] @ X_cl[p_idx]  # (B, F)
                M_p = (bw[:, m_idx] @ XX_cl[p_idx]).reshape(B, F, F)
                M_p = 0.5 * (M_p + np.swapaxes(M_p, 1, 2))

                S_p = np.matmul(np.matmul(B_half, M_p), B_half)
                S_p = 0.5 * (S_p + np.swapaxes(S_p, 1, 2))
                lam_p, Q_p = np.linalg.eigh(S_p)
                has_w = np.max(lam_p, axis=1) > 1e-12

                bg_p = np.einsum("gij,gj->gi", B_half, g_p)
                vt = np.matmul(Vtw, Q_p)  # (B, q, F)
                vw_t = np.matmul(Vw, Q_p)  # (B, q, F)
                bg_t = np.einsum("gfi,gf->gi", Q_p, bg_p)  # (B, F)

                is_unit = lam_p >= 1.0 - 1e-6
                proj_unit_sq = np.sum(np.where(is_unit[:, None, :], vt * vt, 0.0), axis=(1, 2))
                rep_b &= (~has_w) | (proj_unit_sq <= 1e-8 * q)

                cl_info = np.sum(np.maximum(lam_p, 0.0)[:, None, :] * (vt * vt), axis=(1, 2))
                n_active_cl += (has_w & (cl_info > 1e-30 * q)).astype(np.int64)

                lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
                inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))

                z_p_w = np.sum(vw_t * (inv_s * bg_t)[:, None, :], axis=2)
                z_p_now = np.sum(Vw * bg_p[:, None, :], axis=2)
                z_p = np.where(has_w[:, None], z_p_w, z_p_now)
                if Z_cluster_scores is not None:
                    Z_cluster_scores[g0:g1, p_idx, :] = z_p
                V_sand += z_p[:, :, None] * z_p[:, None, :]

                # Cancellation-free diagonal block: G_pp = sum_{!is_unit} lj * vt vt^T
                lj_eff = np.where(has_w[:, None] & (~is_unit), lj, 0.0)
                G_pp = np.einsum("gf,grf,gcf->grc", lj_eff, vt, vt)
                E_V += G_pp

                a_t = np.where(has_w[:, None, None], inv_s[:, None, :] * vt, 0.0)
                b_t = lj[:, None, :] * a_t
                D_p = np.matmul(Q_p, np.swapaxes(b_t, 1, 2))  # (B, F, q)
                if use_direct_htz:
                    trG = np.einsum("gii->g", G_pp)
                    diag_part += trG * trG + np.sum(G_pp * G_pp, axis=(1, 2))
                    assert D_all_b is not None
                    D_all_b[p_idx] = D_p
                else:
                    M_htz = np.matmul(a_t, np.swapaxes(b_t, 1, 2))
                    DtD_p = np.matmul(b_t, np.swapaxes(b_t, 1, 2))
                    trM = np.einsum("gii->g", M_htz)
                    trDtD = np.einsum("gii->g", DtD_p)
                    diag_part += (
                        trM * trM
                        - 2.0 * trM * trDtD
                        + np.sum(M_htz * M_htz, axis=(1, 2))
                        - 2.0 * np.sum(M_htz * DtD_p, axis=(1, 2))
                    )
                    D_flat = D_p.reshape(B, fq)
                    assert G4_mat is not None
                    G4_mat += D_flat[:, :, None] * D_flat[:, None, :]

            V_sand = 0.5 * (V_sand + np.swapaxes(V_sand, 1, 2))
            if use_direct_htz:
                assert D_all_b is not None
                off_part = np.zeros(B, dtype=np.float64)
                for p1 in range(P):
                    D1 = D_all_b[p1]
                    for p2 in range(p1 + 1, P):
                        C_pp = np.einsum("gfr,gfc->grc", D1, D_all_b[p2])
                        trC = np.einsum("gii->g", C_pp)
                        trC2 = np.einsum("grc,gcr->g", C_pp, C_pp)
                        off_part += 2.0 * (trC * trC + trC2)
                S_htz = np.maximum(diag_part + off_part, 0.0)
            else:
                assert G4_mat is not None
                G4 = G4_mat.reshape(B, F, q, F, q)
                cross_1 = np.sum(G4 * G4, axis=(1, 2, 3, 4))
                cross_2 = np.sum(G4 * np.swapaxes(G4, 2, 4), axis=(1, 2, 3, 4))
                S_htz = np.maximum(diag_part + cross_1 + cross_2, 0.0)
            tr_EV = np.einsum("gii->g", E_V)
            tr_EV2 = np.sum(E_V * E_V, axis=(1, 2))
            num_htz = tr_EV * tr_EV + tr_EV2
            eta_raw = np.where(
                (num_htz > 1e-30) & (S_htz > 1e-30),
                num_htz / np.maximum(S_htz, 1e-30),
                0.0,
            )

            rep_b &= (n_active_cl >= q + 1) & (eta_raw >= float(q) - 1e-5)
            eta_eff = np.where(
                rep_b,
                np.clip(eta_raw, float(q), max(float(q), float(P - 1))),
                float(q),
            )

            # Floor V_sand at 1e-6 * V_mod in exact Loewner sense
            V_mod_sq, V_mod_ih, _ = _spd_inv_sqrt(V_mod)
            S_wh = np.matmul(np.matmul(V_mod_ih, V_sand), V_mod_ih)
            S_wh = 0.5 * (S_wh + np.swapaxes(S_wh, 1, 2))
            lam_s, U_s = np.linalg.eigh(S_wh)
            lam_s = np.maximum(lam_s, 1e-6)
            T_s = np.matmul(V_mod_sq, U_s)
            V_sand = np.matmul(T_s * lam_s[:, None, :], np.swapaxes(T_s, 1, 2))
            V_sand = 0.5 * (V_sand + np.swapaxes(V_sand, 1, 2))

            V_sand_all[g0:g1] = V_sand
            V_mod_all[g0:g1] = V_mod
            eta_raw_all[g0:g1] = eta_eff
            rep_all[g0:g1] = rep_b

    # Global GL(q)-invariant Smyth EB variance moderation (matching multicontrast.py exactly!)
    V_pr_sq, V_pr_ih, _ = _spd_inv_sqrt(V_mod_all)
    R_mat = np.matmul(np.matmul(V_pr_ih, V_sand_all), V_pr_ih)
    R_mat = 0.5 * (R_mat + np.swapaxes(R_mat, 1, 2))
    lam_r, U_r = np.linalg.eigh(R_mat)
    lam_r = np.maximum(lam_r, 1e-18)
    ratio_sm = np.clip(np.mean(lam_r, axis=1), 1e-4, 1e4)

    eb_apply = rep_all.copy()
    n_apply = int(np.sum(eb_apply))
    med_df = float(np.median(eta_raw_all[eb_apply])) if n_apply > 0 else float(q)

    V_post = V_sand_all.copy()
    eta_post = eta_raw_all.copy()
    matrix_eb_info: dict[str, Any] | None = None
    if n_apply >= 5 and med_df < eb_small_n_threshold:
        if eb_mode == "matrix_eb":
            meb = matrix_eb_cr2(
                V_sand_all,
                V_mod_all,
                eta_raw_all,
                mean_abundance=mean_mu_all,
                cluster_scores=Z_cluster_scores,
                eb_mask=eb_apply,
                n_clusters=P,
            )
            V_post[eb_apply] = np.asarray(meb["V_post"], dtype=np.float64)[eb_apply]
            eta_post[eb_apply] = np.asarray(meb["eta_post"], dtype=np.float64)[eb_apply]
            matrix_eb_info = {
                "nu0_raw": float(meb["nu0_raw"]),
                "nu_max": float(meb["nu_max"]),
                "nu0_eff": float(meb["nu0_eff"]),
                "g_eff": float(meb["g_eff"]),
                "g_eff_star": float(meb["g_eff_star"]),
                "pr_ratio": float(meb["pr_ratio"]),
            }
        else:
            eb_fit = eb_apply & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
            if int(np.sum(eb_fit)) < 2:
                eb_fit = eb_apply
            eb_d0_chi, eb_prior_ratio, _ = _smyth_eb_parameters_pure(
                ratio_sm[eb_fit], float(q) * eta_raw_all[eb_fit], 0.01, 100.0
            )
            eb_d0 = eb_d0_chi / float(q)
            if np.isfinite(eb_d0) and eb_d0 > 0.0 and np.isfinite(eb_prior_ratio) and eb_prior_ratio > 0.0:
                prior_df = min(float(eb_d0), 50.0)
                if eb_mode == "two_sided":
                    lam_fin = (eta_raw_all[:, None] * lam_r + prior_df * eb_prior_ratio) / (
                        eta_raw_all[:, None] + prior_df
                    )
                    eta_post[eb_apply] = eta_raw_all[eb_apply] + prior_df
                else:
                    # Clustered upward_safe: pull under-estimated variances upward toward prior
                    # without inflating cluster df beyond Pustejovsky-Tipton HTZ eta_raw!
                    weight = np.minimum(eta_raw_all, prior_df)
                    lam_post = (eta_raw_all[:, None] * lam_r + weight[:, None] * eb_prior_ratio) / (
                        eta_raw_all[:, None] + weight[:, None]
                    )
                    lam_fin = np.maximum(lam_r, lam_post)
                T_r = np.matmul(V_pr_sq, U_r)
                V_eb = np.matmul(T_r * lam_fin[:, None, :], np.swapaxes(T_r, 1, 2))
                V_eb = 0.5 * (V_eb + np.swapaxes(V_eb, 1, 2))
                V_post[eb_apply] = V_eb[eb_apply]

    # Floor V_post at model variance unless allow_underdispersion
    if not allow_underdispersion:
        Vp_wh = np.matmul(np.matmul(V_pr_ih, V_post), V_pr_ih)
        Vp_wh = 0.5 * (Vp_wh + np.swapaxes(Vp_wh, 1, 2))
        lp, Up = np.linalg.eigh(Vp_wh)
        lp = np.maximum(lp, 1.0)
        Tp = np.matmul(V_pr_sq, Up)
        V_post = np.matmul(Tp * lp[:, None, :], np.swapaxes(Tp, 1, 2))
        V_post = 0.5 * (V_post + np.swapaxes(V_post, 1, 2))

    # Exact HTZ F-statistic in orthonormal C_orth coordinates (strictly GL(q)-invariant!)
    invalid_in = ~valid_input_all
    testable = rep_all & valid_input_all & (eta_post > float(q) - 1.0 + 1e-6)
    F_stat = np.where(invalid_in, np.nan, 0.0)
    df1_arr = np.where(invalid_in, np.nan, float(q))
    df2 = np.where(invalid_in, np.nan, np.maximum(eta_post - float(q) + 1.0, 1.0))
    p_omn = np.where(invalid_in, np.nan, 1.0)
    if np.any(testable):
        idx_t = np.flatnonzero(testable)
        Vt = V_post[idx_t]
        th_t = theta_orth[idx_t]
        _, Vt_ih, ev_t = _spd_inv_sqrt(Vt)
        ok_t = np.min(ev_t, axis=1) > 1e-15 * np.maximum(np.max(ev_t, axis=1), 1e-30)
        if np.any(ok_t):
            sub_idx = idx_t[ok_t]
            w_th = np.einsum("gij,gj->gi", Vt_ih[ok_t], th_t[ok_t])
            t2 = np.sum(w_th * w_th, axis=1)
            eta_t = eta_post[sub_idx]
            df2_t = np.maximum(eta_t - float(q) + 1.0, 1.0)
            f_t = np.maximum(0.0, (df2_t / (float(q) * eta_t)) * t2)
            F_stat[sub_idx] = f_t
            df2[sub_idx] = df2_t
            p_omn[sub_idx] = np.asarray(f_sf(f_t, float(q), df2_t, n_threads=n_threads), dtype=np.float64)
        bad_t = idx_t[~ok_t]
        testable[bad_t] = False

    q_omn = bh_adjust(p_omn)

    # Transform posterior covariance back to physical C_c = T_c @ C_orth for 1-D summaries
    V_post_phys = np.einsum("ai,gij,bj->gab", T_c, V_post, T_c)
    V_post_phys = 0.5 * (V_post_phys + np.swapaxes(V_post_phys, 1, 2))
    c_lfc = np.where(invalid_in[:, None], np.nan, theta_g * _INV_LN2)
    c_var_diag = np.maximum(V_post_phys[:, diag_q, diag_q], 0.0)
    c_se_raw = np.sqrt(c_var_diag) * _INV_LN2
    c_se = np.where(invalid_in[:, None], np.nan, np.maximum(c_se_raw, 1e-300))
    c_t = np.where(
        invalid_in[:, None],
        np.nan,
        np.where(testable[:, None] & (c_se_raw > 1e-300), c_lfc / np.where(c_se_raw > 1e-300, c_se_raw, 1.0), 0.0),
    )
    c_df = np.where(invalid_in[:, None], np.nan, np.broadcast_to(eta_post[:, None], (G, q)).copy())
    c_p = np.where(
        invalid_in[:, None],
        np.nan,
        np.where(
            testable[:, None],
            np.asarray(t_sf_two_sided(np.abs(np.where(np.isfinite(c_t), c_t, 0.0)), np.where(np.isfinite(c_df), c_df, 1.0), n_threads=n_threads), dtype=np.float64),
            1.0,
        ),
    )
    c_q = np.column_stack([bh_adjust(c_p[:, j]) for j in range(q)])

    out_mc: dict[str, Any] = {
        "fit": fit,
        "beta": beta,
        "phi_group": np.asarray(fit["phi_group"], dtype=np.float64),
        "converged": conv,
        "size_factors": sf,
        "log_offset": log_off,
        "sample_weights": np.ones(N, dtype=np.float64),
        "F_stat": F_stat,
        "df1": df1_arr,
        "df2": df2,
        "eta_htz": np.where(invalid_in, np.nan, eta_post),
        "p_omnibus": p_omn,
        "q_omnibus": q_omn,
        "testable": testable,
        "q_eff": int(q),
        "contrast_lfc_log2": c_lfc,
        "contrast_se_log2": c_se,
        "contrast_t_stat": c_t,
        "contrast_df_eff": c_df,
        "contrast_p_raw": c_p,
        "contrast_q_fdr": c_q,
        "contrast_testable": np.broadcast_to(testable[:, None], (G, q)).copy(),
        "mode_selected": "sparse_csr_multicontrast_htz",
    }
    if matrix_eb_info is not None:
        out_mc["matrix_eb_info"] = matrix_eb_info
    return out_mc


def _neutralize_binary_domain_result(
    G: int, valid_rows: np.ndarray, gamma_scale_f: float
) -> dict[str, Any]:
    lfc = np.where(valid_rows, 0.0, np.nan)
    se = np.where(valid_rows, 1e6, np.nan)
    df = np.where(valid_rows, 1.0, np.nan)
    p = np.where(valid_rows, 1.0, np.nan)
    gs = np.where(valid_rows, 0.0, np.nan)
    s_val = np.where(valid_rows, 0.5, np.nan)
    testable = np.zeros(G, dtype=bool)
    return {
        "lfc_log2": lfc.copy(),
        "lfc_shrunk_log2": lfc.copy(),
        "se_comp_log2": se.copy(),
        "se_total_log2": se.copy(),
        "df_eff": df,
        "p_comp": p.copy(),
        "q_comp": p.copy(),
        "p_scale": p.copy(),
        "q_scale": p.copy(),
        "s_value": s_val,
        "gamma_scale": gamma_scale_f,
        "gamma_star": gs,
        "testable": testable,
        "empirical_null": efron_empirical_null(p, lfc, testable=testable),
        "mode_selected": "neutralized_insufficient_spatial_replication",
    }


# ===========================================================================
# 2. Rotation-Invariant Signed Distance & Matérn (nu=3/2) Spectral Null
# ===========================================================================


def compute_spot_pitch(coords: np.ndarray, *, chunk_size: int = 512) -> float:
    """Compute exact median nearest-neighbor Euclidean spot pitch in 2-D or 3-D (zero SciPy)."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 1.0
    n = arr.shape[0]
    # Center before squaring to prevent catastrophic cancellation under large coordinate offsets
    arr_c = arr - _sorted_col_mean(arr)[None, :]
    c2 = np.sum(arr_c * arr_c, axis=1)
    min_d2 = np.full(n, np.inf, dtype=np.float64)
    for i0 in range(0, n, chunk_size):
        i1 = min(n, i0 + chunk_size)
        d2 = np.maximum(c2[i0:i1, None] + c2[None, :] - 2.0 * (arr_c[i0:i1] @ arr_c.T), 0.0)
        d2[d2 <= 1e-18] = np.inf
        min_d2[i0:i1] = np.min(d2, axis=1)
    fin = min_d2[np.isfinite(min_d2)]
    if fin.size == 0:
        return 1.0
    pitch = float(np.median(np.sqrt(fin)))
    return pitch if (math.isfinite(pitch) and pitch > 0.0) else 1.0


def compute_signed_boundary_distance(
    coords: np.ndarray,
    is_target: np.ndarray,
    *,
    decay_scale: float | None = None,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Compute rotation- and reflection-invariant signed niche-boundary distance (Spec 05.2.1).

    For nonempty target niche ``N1`` and reference microenvironment ``N0``:
      - ``delta[i] = +min_{j in N0} ||s_i - s_j||_2`` for ``i in N1``
      - ``delta[i] = -min_{j in N1} ||s_i - s_j||_2`` for ``i in N0``
      - ``t_lin[i] = tanh(delta[i] / L0)`` with default ``L0 = 3 * h_pitch``.

    Strictly invariant under arbitrary 2-D/3-D rotations, reflections, and translations.
    """
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"coords must have shape (N, 2) or (N, 3), got {arr.shape}.")
    n = arr.shape[0]
    mask = np.asarray(is_target, dtype=bool).reshape(-1)
    if mask.shape != (n,):
        raise ValueError(f"is_target length ({mask.shape[0]}) must match N={n}.")
    t_idx = np.flatnonzero(mask)
    r_idx = np.flatnonzero(~mask)
    if t_idx.size == 0 or r_idx.size == 0:
        raise ValueError("Both target and reference niches must be nonempty.")

    delta = np.empty(n, dtype=np.float64)
    # Center coordinates before squaring to prevent cancellation under large translations
    arr_c = arr - np.mean(arr, axis=0, keepdims=True)
    c_t = arr_c[t_idx]
    c_r = arr_c[r_idx]
    c_t2 = np.sum(c_t * c_t, axis=1)
    c_r2 = np.sum(c_r * c_r, axis=1)

    for i0 in range(0, t_idx.size, chunk_size):
        i1 = min(t_idx.size, i0 + chunk_size)
        d2 = np.maximum(c_t2[i0:i1, None] + c_r2[None, :] - 2.0 * (c_t[i0:i1] @ c_r.T), 0.0)
        delta[t_idx[i0:i1]] = np.sqrt(np.min(d2, axis=1))

    for i0 in range(0, r_idx.size, chunk_size):
        i1 = min(r_idx.size, i0 + chunk_size)
        d2 = np.maximum(c_r2[i0:i1, None] + c_t2[None, :] - 2.0 * (c_r[i0:i1] @ c_t.T), 0.0)
        delta[r_idx[i0:i1]] = -np.sqrt(np.min(d2, axis=1))

    pitch = compute_spot_pitch(arr, chunk_size=chunk_size)
    if decay_scale is not None:
        L0 = float(decay_scale)
        if not math.isfinite(L0) or L0 <= 0.0:
            raise ValueError(f"decay_scale must be finite and > 0, got {decay_scale!r}.")
    else:
        L0 = 3.0 * pitch

    t_lin = np.tanh(delta / max(L0, 1e-12))
    return {
        "signed_distance": delta,
        "t_lin": t_lin,
        "spot_pitch": float(pitch),
        "decay_scale": float(L0),
    }


def _sorted_col_mean(arr: np.ndarray) -> np.ndarray:
    """Bit-identical row-permutation-invariant column mean (Spec 08.1 S5)."""
    a = np.asarray(arr, dtype=np.float64)
    return np.array([float(np.mean(np.sort(a[:, d]))) for d in range(a.shape[1])], dtype=np.float64)


def _pairwise_sqdist_direct(Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
    """Exact cancellation-free pairwise squared Euclidean distance ``||Xa_i - Xb_j||^2``."""
    D = Xa.shape[1]
    diff0 = Xa[:, 0:1] - Xb[None, :, 0]
    d2 = diff0 * diff0
    for dim in range(1, D):
        diffd = Xa[:, dim : dim + 1] - Xb[None, :, dim]
        d2 += diffd * diffd
    return d2


def _tiled_matern32_matvec(
    coords: np.ndarray,
    length_scale: float,
    V: np.ndarray,
    *,
    tile_size: int = 512,
    return_fro2: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Exact memory-bounded Matérn (nu=3/2) matrix-vector product ``K_m @ V`` in ``O(tile_size^2)`` RAM.

    Never materializes an ``N x N`` dense matrix; uses cancellation-free direct coordinate
    differences and exploits kernel symmetry over upper-triangle tiles ``(I, J)`` with ``J >= I``.
    When ``return_fro2=True``, also returns exact ``||K_m||_F^2 = sum_{i,j} K_{ij}^2``.
    """
    arr = np.asarray(coords, dtype=np.float64)
    N = arr.shape[0]
    V_in = np.asarray(V, dtype=np.float64)
    is_1d = V_in.ndim == 1
    V2 = V_in.reshape(N, 1) if is_1d else V_in
    c = V2.shape[1]
    if N == 0 or c == 0:
        empty = np.zeros(N, dtype=np.float64) if is_1d else np.zeros((N, c), dtype=np.float64)
        return (empty, 0.0) if return_fro2 else empty

    B = max(32, int(tile_size))
    s3 = _SQRT3 / max(float(length_scale), 1e-12)

    out = np.zeros((N, c), dtype=np.float64)
    fro2 = 0.0
    for i0 in range(0, N, B):
        i1 = min(N, i0 + B)
        Xi = arr[i0:i1]
        Vi = V2[i0:i1]
        for j0 in range(i0, N, B):
            j1 = min(N, j0 + B)
            Xj = arr[j0:j1]
            d2 = _pairwise_sqdist_direct(Xi, Xj)
            sd = s3 * np.sqrt(d2)
            K_ij = (1.0 + sd) * np.exp(-sd)
            if j0 == i0:
                np.fill_diagonal(K_ij, 1.0)
            out[i0:i1] += K_ij @ V2[j0:j1]
            if j0 > i0:
                out[j0:j1] += K_ij.T @ Vi
                if return_fro2:
                    fro2 += 2.0 * float(np.sum(K_ij * K_ij))
            elif return_fro2:
                fro2 += float(np.sum(K_ij * K_ij))
    res = out[:, 0] if is_1d else out
    return (res, fro2) if return_fro2 else res


def _psd_part(M: np.ndarray) -> np.ndarray:
    """Return symmetric positive-semidefinite part ``V diag(max(lam, 0)) V^T``."""
    M_s = 0.5 * (np.asarray(M, dtype=np.float64) + np.asarray(M, dtype=np.float64).T)
    if M_s.shape[0] == 1:
        return np.array([[max(float(M_s[0, 0]), 0.0)]], dtype=np.float64)
    ev, V = np.linalg.eigh(M_s)
    res = (V * np.maximum(ev, 0.0)[None, :]) @ V.T
    return 0.5 * (res + res.T)


def _loewner_max_psd(
    M_base: np.ndarray,
    R_mat: np.ndarray,
    *,
    mu_thresh: float = 1e-12,
) -> np.ndarray:
    """Exact unconditional O(q)-covariant symmetric Loewner upper envelope ``0.5*(M + R + |M - R|)``.

    Strictly guarantees ``M_eff >= M_base``, ``M_eff >= R_mat``, and ``M_eff >= 0`` for ALL
    symmetric PSD pairs ``(M_base, R_mat)`` with zero matrix inversion or eigenvalue-truncation
    artifacts, reducing identically to ``max(M_base, R_mat)`` at ``q == 1`` and preserving exact
    ``O(q)`` equivariance (i.e., full ``GL(q)`` invariance in the orthonormalized ``U_T`` basis).
    """
    _ = mu_thresh
    Mb = _psd_part(M_base)
    Rm = _psd_part(R_mat)
    q = Mb.shape[0]
    if q == 1:
        return np.array([[max(float(Mb[0, 0]), float(Rm[0, 0]))]], dtype=np.float64)
    D = 0.5 * ((Mb - Rm) + (Mb - Rm).T)
    ev, V = np.linalg.eigh(D)
    abs_D = (V * np.abs(ev)[None, :]) @ V.T
    M_eff = 0.5 * (Mb + Rm + abs_D)
    return 0.5 * (M_eff + M_eff.T)


def _compute_matern_full_kernel_complement(
    coords: np.ndarray,
    length_scale: float,
    Q0: np.ndarray,
    U: np.ndarray,
    eigenvalues: np.ndarray,
    U_T: np.ndarray,
    *,
    used_nystrom: bool,
    K_exact: np.ndarray | None = None,
    tile_size: int = 512,
) -> dict[str, Any]:
    """Compute Spec 08.1 exact full-kernel trace, complement Rayleigh matrix, Nyström cross-cov, and S3 Satterthwaite df.

    Computes ``tr_K_tilde = N - tr(Q0^T K Q0)``, ``tr_perp = max(tr_K_tilde - sum_j u_j^T K u_j, 1e-12)``,
    ``C_tot = U_T^T K U_T``, ``C_perp = U_{T,perp}^T K U_{T,perp}``, ``Delta_nys_plus = psd_+(C_tot - A^T Lambda A - C_perp)``,
    and exact residual moment-matched Satterthwaite df ``f_satt_res = tr(K_res)^2 / tr(K_res^2)`` in a single tiled pass.
    """
    N_m = coords.shape[0]
    Q0_c = Q0.reshape(N_m, 1) if Q0.ndim == 1 else Q0
    U_T_c = U_T.reshape(N_m, 1) if U_T.ndim == 1 else U_T
    r0 = Q0_c.shape[1]
    R_eff = U.shape[1]
    q = U_T_c.shape[1]
    d_perp = max(N_m - r0 - R_eff, 1)

    A_m = U.T @ U_T_c if R_eff > 0 else np.zeros((0, q), dtype=np.float64)
    U_T_perp = U_T_c - (U @ A_m) if R_eff > 0 else U_T_c

    if K_exact is not None and not used_nystrom:
        K_Q0 = K_exact @ Q0_c
        K_U = K_exact @ U if R_eff > 0 else np.zeros((N_m, 0), dtype=np.float64)
        K_UT = K_exact @ U_T_c
        K_UT_perp = K_exact @ U_T_perp
        fro2_K = float(np.sum(K_exact * K_exact))
        tr_K_tilde = max(float(N_m) - float(np.sum(Q0_c * K_Q0)), 1e-12)
        tr_U = float(np.sum(eigenvalues)) if R_eff > 0 else 0.0
        tr_perp = max(tr_K_tilde - tr_U, 1e-12)
        C_tot = _psd_part(U_T_c.T @ K_UT)
        C_perp = _psd_part(U_T_perp.T @ K_UT_perp)
        Delta_nys_plus = np.zeros((q, q), dtype=np.float64)
    else:
        blocks = [Q0_c]
        if R_eff > 0:
            blocks.append(U)
        blocks.append(U_T_c)
        blocks.append(U_T_perp)
        V_pack = np.hstack(blocks)
        KV, fro2_K = _tiled_matern32_matvec(
            coords, length_scale, V_pack, tile_size=tile_size, return_fro2=True
        )
        pos = 0
        K_Q0 = KV[:, pos : pos + r0]
        pos += r0
        if R_eff > 0:
            K_U = KV[:, pos : pos + R_eff]
            pos += R_eff
            tr_U = float(np.sum(U * K_U))
        else:
            K_U = np.zeros((N_m, 0), dtype=np.float64)
            tr_U = 0.0
        K_UT = KV[:, pos : pos + q]
        pos += q
        K_UT_perp = KV[:, pos : pos + q]

        tr_K_tilde = max(float(N_m) - float(np.sum(Q0_c * K_Q0)), 1e-12)
        tr_perp = max(tr_K_tilde - tr_U, 1e-12)
        C_tot = _psd_part(U_T_c.T @ K_UT)
        C_perp = _psd_part(U_T_perp.T @ K_UT_perp)
        if R_eff > 0 and used_nystrom:
            M_ret = (A_m.T * eigenvalues[None, :]) @ A_m
            M_ret = 0.5 * (M_ret + M_ret.T)
            Delta_nys_plus = _psd_part(C_tot - M_ret - C_perp)
        else:
            Delta_nys_plus = np.zeros((q, q), dtype=np.float64)

    # Exact whole-space residual Satterthwaite df for S3 full-kernel fallback:
    # P_res = I - Q_all Q_all^T (Q_all = [Q0, U_T]), K_res = P_res K P_res
    # tr(K_res^2) = ||K||_F^2 - 2 ||K Q_all||_F^2 + ||Q_all^T K Q_all||_F^2
    Q_all = np.hstack([Q0_c, U_T_c])
    KQ_all = np.hstack([K_Q0, K_UT])
    M_all = Q_all.T @ KQ_all
    tr_K_res = max(float(tr_K_tilde) - float(np.trace(C_tot)), 0.0)
    tr_K_res2 = max(
        float(fro2_K) - 2.0 * float(np.sum(KQ_all * KQ_all)) + float(np.sum(M_all * M_all)),
        0.0,
    )
    d_res_max = float(max(N_m - r0 - q, 1))
    f_satt_res = (
        min(max((tr_K_res * tr_K_res) / tr_K_res2, 1.0), d_res_max)
        if (tr_K_res > 0.0 and tr_K_res2 > 1e-30)
        else 1.0
    )

    # Exact complement residual Satterthwaite df (zero extra kernel calls!):
    # P_perp_res = I - Q_big Q_big^T where Q_big = [Q0, U, orth(U_T_perp)].
    M_perp_sym = 0.5 * ((np.eye(q, dtype=np.float64) - A_m.T @ A_m) + (np.eye(q, dtype=np.float64) - A_m.T @ A_m).T)
    mu_p, V_p = np.linalg.eigh(M_perp_sym)
    keep_p = mu_p > (1e-24 if q == 1 else 1e-12)
    q_blocks = [Q0_c]
    kq_blocks = [K_Q0]
    if R_eff > 0:
        q_blocks.append(U)
        kq_blocks.append(K_U)
    if np.any(keep_p) and d_perp > int(np.sum(keep_p)):
        inv_sq_p = 1.0 / np.sqrt(mu_p[keep_p])
        U_tp_orth = (U_T_perp @ V_p[:, keep_p]) * inv_sq_p[None, :]
        K_Utp_orth = (K_UT_perp @ V_p[:, keep_p]) * inv_sq_p[None, :]
        q_blocks.append(U_tp_orth)
        kq_blocks.append(K_Utp_orth)
    Q_big = np.hstack(q_blocks)
    KQ_big = np.hstack(kq_blocks)
    M_big = Q_big.T @ KQ_big
    tr_pr = max(float(N_m) - float(np.trace(M_big)), 0.0)
    tr_pr2 = max(
        float(fro2_K) - 2.0 * float(np.sum(KQ_big * KQ_big)) + float(np.sum(M_big * M_big)),
        0.0,
    )
    d_pr_max = float(max(N_m - Q_big.shape[1], 1))
    f_satt_perp = (
        min(max((tr_pr * tr_pr) / tr_pr2, 1.0), d_pr_max)
        if (tr_pr > 0.0 and tr_pr2 > 1e-30)
        else d_pr_max
    )

    lam_perp_bar = max(tr_perp / float(d_perp), 1e-12)
    R_perp = (float(d_perp) / tr_perp) * C_perp
    u_perp_norm2 = float(np.linalg.norm(U_T_perp, ord=2) ** 2) if U_T_perp.size > 0 else 0.0
    c_perp_lmax = float(np.max(np.linalg.eigvalsh(C_perp))) if q > 1 else float(C_perp[0, 0])
    rho_perp_exact = (
        c_perp_lmax / (lam_perp_bar * max(u_perp_norm2, 1e-12))
        if u_perp_norm2 > 1e-12
        else 1.0
    )
    return {
        "tr_K_tilde": float(tr_K_tilde),
        "tr_perp": float(tr_perp),
        "lam_perp_bar": float(lam_perp_bar),
        "C_tot": C_tot,
        "C_perp": C_perp,
        "R_perp": R_perp,
        "Delta_nys_plus": Delta_nys_plus,
        "rho_perp_exact": float(rho_perp_exact),
        "f_satt_res": float(f_satt_res),
        "f_satt_perp": float(f_satt_perp),
    }


def _select_radial_shell_landmarks(
    coords_centered: np.ndarray,
    c2: np.ndarray,
    n_landmarks: int,
) -> np.ndarray:
    """Deterministic S_N-equivariant radial-shell farthest-point landmark stratification (Spec 08.1 S5).

    Seeds at the spot closest to the section centroid (radial origin) and expands outward via
    exact Euclidean farthest-point selection. Exact geometric ties (within ``1e-12`` relative
    tolerance) are broken deterministically via canonical quantized coordinate-tuple ordering,
    guaranteeing strict ``S_N`` row-permutation equivariance even on regular symmetric lattices
    while preserving ``O(D)`` invariance on all non-tied geometries.
    """
    N = coords_centered.shape[0]
    D = coords_centered.shape[1]
    L = min(N, int(n_landmarks))
    # Build permutation-invariant canonical rank from quantized + exact coordinate tuples
    scale = max(float(np.sqrt(np.max(c2))) if N > 0 else 1.0, 1.0)
    q_coords = np.rint((coords_centered / scale) * 1e11).astype(np.int64)
    # Primary keys: quantized coords (immune to 1e-15 mean jitter); secondary: exact coords
    sort_keys = [coords_centered[:, d] for d in range(D - 1, -1, -1)] + [
        q_coords[:, d] for d in range(D - 1, -1, -1)
    ]
    canon_order = np.lexsort(sort_keys)
    if L >= N:
        return np.ascontiguousarray(canon_order, dtype=np.int64)
    canon_rank = np.empty(N, dtype=np.int64)
    canon_rank[canon_order] = np.arange(N, dtype=np.int64)

    lm = np.empty(L, dtype=np.int64)
    c2_min = float(np.min(c2))
    tol_c2 = 1e-12 * max(float(np.max(c2)), 1.0)
    cand0 = np.flatnonzero(c2 <= c2_min + tol_c2)
    first = int(cand0[int(np.argmin(canon_rank[cand0]))])
    lm[0] = first
    c_first = coords_centered[first]
    min_d2 = np.maximum(c2 + float(c2[first]) - 2.0 * (coords_centered @ c_first), 0.0)
    min_d2[first] = -1.0
    for k in range(1, L):
        d2_max = float(np.max(min_d2))
        tol_d2 = 1e-12 * max(d2_max, 1.0)
        cand = np.flatnonzero(min_d2 >= d2_max - tol_d2)
        nxt = int(cand[int(np.argmin(canon_rank[cand]))])
        lm[k] = nxt
        c_nxt = coords_centered[nxt]
        d2_nxt = np.maximum(c2 + float(c2[nxt]) - 2.0 * (coords_centered @ c_nxt), 0.0)
        np.minimum(min_d2, d2_nxt, out=min_d2)
        min_d2[nxt] = -1.0
    return lm


def build_matern32_spectral_basis(
    coords: np.ndarray,
    Q0: np.ndarray,
    *,
    max_rank: int = 128,
    length_scale_mult: float = 4.0,
    spot_pitch: float | None = None,
    nystrom_threshold: int = 1500,
    nystrom_landmarks: int | None = None,
    min_complement_df: int = 6,
    return_factor: bool = False,
) -> dict[str, Any]:
    """Compute top-R positive eigenpairs of the nuisance-projected Matérn (nu=3/2) kernel.

    Forms ``K_tilde = (I - Q0 Q0^T) K (I - Q0 Q0^T)`` where
    ``K(s_i, s_j) = (1 + sqrt(3) ||s_i - s_j|| / ell) exp(-sqrt(3) ||s_i - s_j|| / ell)``
    with ``ell = length_scale_mult * h_pitch``. Uses exact ``eigh`` for ``N <= nystrom_threshold``
    and deterministic lexsort-stratified Nyström projection for larger sections, guaranteeing
    ``U^T U = I_R`` and ``Q0^T U = 0`` to machine precision.
    """
    arr = np.asarray(coords, dtype=np.float64)
    N = arr.shape[0]
    Q0_c = np.asarray(Q0, dtype=np.float64)
    if Q0_c.ndim == 1:
        Q0_c = Q0_c.reshape(N, 1)
    rank_q0 = Q0_c.shape[1]
    avail = N - rank_q0
    min_comp = max(2, int(min_complement_df))
    if avail < min_comp + 2:
        raise ValueError(
            f"Insufficient residual spots ({avail}) to build Matérn spectral basis (need >= {min_comp + 2})."
        )

    R_target = min(int(max_rank), max(1, avail - min_comp))
    pitch = float(spot_pitch) if (spot_pitch is not None and float(spot_pitch) > 0.0) else compute_spot_pitch(arr)
    ell = float(length_scale_mult) * pitch
    if not math.isfinite(ell) or ell <= 0.0:
        raise ValueError(f"Invalid Matérn length scale ell={ell!r}.")

    arr_c = arr - _sorted_col_mean(arr)[None, :]
    c2 = np.sum(arr_c * arr_c, axis=1)
    s3 = _SQRT3 / max(ell, 1e-12)

    K_exact_out: np.ndarray | None = None
    F_nys_out: np.ndarray | None = None

    if N <= int(nystrom_threshold):
        d = np.sqrt(np.maximum(c2[:, None] + c2[None, :] - 2.0 * (arr_c @ arr_c.T), 0.0))
        K = (1.0 + s3 * d) * np.exp(-s3 * d)
        if return_factor:
            K_exact_out = K
        Kt = K - Q0_c @ (Q0_c.T @ K)
        Kt = Kt - (Kt @ Q0_c) @ Q0_c.T
        Kt = 0.5 * (Kt + Kt.T)
        evals, evecs = np.linalg.eigh(Kt)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        pos = evals > 1e-12 * max(float(evals[0]), 1e-30)
        n_pos = int(np.sum(pos))
        R_eff = min(R_target, n_pos)
        # Never split a degenerate eigenspace across the U / complement boundary
        while R_eff > 1 and R_eff < n_pos and (
            abs(float(evals[R_eff - 1]) - float(evals[R_eff]))
            <= 1e-8 * max(float(evals[R_eff - 1]), 1e-30)
        ):
            R_eff -= 1
        if R_eff == 1 and n_pos > 1 and (
            abs(float(evals[0]) - float(evals[1])) <= 1e-8 * max(float(evals[0]), 1e-30)
        ):
            while R_eff < n_pos and (N - rank_q0 - R_eff) > min_comp and (
                abs(float(evals[R_eff - 1]) - float(evals[R_eff]))
                <= 1e-8 * max(float(evals[R_eff - 1]), 1e-30)
            ):
                R_eff += 1
            # If the tied top eigenspace spans past min_comp (e.g. K == I), drop it cleanly
            # into the isotropic complement rather than arbitrarily slicing inside the eigenspace.
            if R_eff < n_pos and (
                abs(float(evals[R_eff - 1]) - float(evals[R_eff]))
                <= 1e-8 * max(float(evals[R_eff - 1]), 1e-30)
            ):
                R_eff = 0
        U = evecs[:, :R_eff].copy()
        lam = evals[:R_eff].copy()
        used_nystrom = False
    else:
        L = (
            min(N, int(nystrom_landmarks))
            if nystrom_landmarks is not None
            else min(N, max(2 * R_target, 256))
        )
        # Deterministic O(D)-invariant radial-shell farthest-point landmarks (Spec 07.1.2)
        lm_idx = _select_radial_shell_landmarks(arr_c, c2, L)
        cL = arr[lm_idx]
        dNL = np.sqrt(_pairwise_sqdist_direct(arr, cL))
        K_NL = (1.0 + s3 * dNL) * np.exp(-s3 * dNL)
        K_LL = 0.5 * (K_NL[lm_idx, :] + K_NL[lm_idx, :].T)
        evL, vecL = np.linalg.eigh(K_LL)
        keepL = evL > 1e-10 * max(float(evL[-1]), 1e-30)
        F = K_NL @ (vecL[:, keepL] / np.sqrt(evL[keepL])[None, :])
        if return_factor:
            F_nys_out = F
        Ft = F - Q0_c @ (Q0_c.T @ F)
        U_svd, s_svd, _ = np.linalg.svd(Ft, full_matrices=False)
        lam_all = s_svd * s_svd
        pos = lam_all > 1e-12 * max(float(lam_all[0]), 1e-30)
        n_pos = int(np.sum(pos))
        R_eff = min(R_target, n_pos)
        while R_eff > 1 and R_eff < n_pos and (
            abs(float(lam_all[R_eff - 1]) - float(lam_all[R_eff]))
            <= 1e-8 * max(float(lam_all[R_eff - 1]), 1e-30)
        ):
            R_eff -= 1
        if R_eff == 1 and n_pos > 1 and (
            abs(float(lam_all[0]) - float(lam_all[1])) <= 1e-8 * max(float(lam_all[0]), 1e-30)
        ):
            while R_eff < n_pos and (N - rank_q0 - R_eff) > min_comp and (
                abs(float(lam_all[R_eff - 1]) - float(lam_all[R_eff]))
                <= 1e-8 * max(float(lam_all[R_eff - 1]), 1e-30)
            ):
                R_eff += 1
            if R_eff < n_pos and (
                abs(float(lam_all[R_eff - 1]) - float(lam_all[R_eff]))
                <= 1e-8 * max(float(lam_all[R_eff - 1]), 1e-30)
            ):
                R_eff = 0
        U = U_svd[:, :R_eff].copy()
        lam = lam_all[:R_eff].copy()
        used_nystrom = True

    if R_eff > 0:
        # Exact orthogonality against Q0 and unit-norm columns
        U = U - Q0_c @ (Q0_c.T @ U)
        U, _ = np.linalg.qr(U, mode="reduced")
        R_eff = U.shape[1]
        lam = lam[:R_eff]

    res: dict[str, Any] = {
        "U": np.ascontiguousarray(U, dtype=np.float64),
        "eigenvalues": np.ascontiguousarray(lam, dtype=np.float64),
        "rank": int(R_eff),
        "spot_pitch": float(pitch),
        "length_scale": float(ell),
        "used_nystrom": bool(used_nystrom),
    }
    if return_factor:
        res["K_exact"] = K_exact_out
        res["nystrom_factor"] = F_nys_out
    return res


def _partition_frequency_bands(
    rank: int,
    band_width: int = 8,
    eigenvalues: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Partition ``{0, ..., rank - 1}`` into contiguous bands of width ``>= band_width``
    without ever splitting a degenerate eigenspace across a band boundary."""
    bw = max(2, int(band_width))
    if rank <= 0:
        return []
    if rank < 2 * bw:
        return [(0, rank)]
    bands: list[tuple[int, int]] = []
    start = 0
    while start < rank:
        end = min(rank, start + bw)
        if eigenvalues is not None:
            while end < rank and (
                abs(float(eigenvalues[end - 1]) - float(eigenvalues[end]))
                <= 1e-8 * max(float(eigenvalues[end - 1]), 1e-30)
            ):
                end += 1
        if rank - end < bw:
            end = rank
        bands.append((start, end))
        start = end
    return bands


def _band_signal_basis(
    A_b: np.ndarray,
    lam_b: np.ndarray,
    use_matern_w: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact un-truncated dual-projected signal basis ``E_b`` and band Gram ``M_b`` (Spec 08.1 S4).

    Never truncates any required direction in ``span(A_tilde_b, V_sig_b)`` to manufacture residual df.
    """
    d_b, q = A_b.shape
    if use_matern_w:
        sq_l = np.sqrt(np.maximum(lam_b, 1e-30))
        A_tilde_b = A_b * sq_l[:, None]
        V_sig_b = A_b / sq_l[:, None]
    else:
        A_tilde_b = A_b
        V_sig_b = A_b

    M_b = A_tilde_b.T @ A_tilde_b
    M_b = 0.5 * (M_b + M_b.T)

    if q == 1:
        a_b = A_tilde_b[:, 0]
        v_sig = V_sig_b[:, 0]
        a_b2 = float(np.dot(a_b, a_b))
        if a_b2 <= 1e-24:
            return np.zeros((d_b, 0), dtype=np.float64), M_b
        e1 = a_b / math.sqrt(a_b2)
        if use_matern_w:
            v_orth = v_sig - float(np.dot(e1, v_sig)) * e1
            vn2 = float(np.dot(v_orth, v_orth))
            vs2 = float(np.dot(v_sig, v_sig))
            if vn2 > 1e-18 * max(vs2, 1e-30):
                e2 = v_orth / math.sqrt(vn2)
                return np.column_stack([e1, e2]), M_b
        return e1[:, None], M_b

    # General q >= 2 two-stage SVD without truncation
    U1, s1, _ = np.linalg.svd(A_tilde_b, full_matrices=False)
    s1_max = float(s1[0]) if s1.size > 0 else 0.0
    k1 = s1 > max(1e-12 * s1_max, 1e-12)
    E1 = U1[:, k1] if np.any(k1) else np.zeros((d_b, 0), dtype=np.float64)

    E2 = np.zeros((d_b, 0), dtype=np.float64)
    if use_matern_w and E1.shape[1] < d_b:
        V_perp = V_sig_b - E1 @ (E1.T @ V_sig_b) if E1.shape[1] > 0 else V_sig_b
        s_vsig = np.linalg.svd(V_sig_b, compute_uv=False)
        vsig_norm = float(s_vsig[0]) if s_vsig.size > 0 else 0.0
        U2, s2, _ = np.linalg.svd(V_perp, full_matrices=False)
        k2 = s2 > 1e-9 * max(vsig_norm, 1e-15)
        if np.any(k2):
            E2_raw = U2[:, k2]
            if E1.shape[1] > 0:
                E2_raw = E2_raw - E1 @ (E1.T @ E2_raw)
            if E2_raw.shape[1] > 0:
                Q2, R2 = np.linalg.qr(E2_raw, mode="reduced")
                r_diag = np.abs(np.diag(R2))
                keep_q2 = r_diag > 1e-12 * max(float(np.max(r_diag)) if r_diag.size > 0 else 0.0, 1e-30)
                if np.any(keep_q2):
                    E2 = Q2[:, keep_q2]
    E_b = np.hstack([E1, E2]) if (E1.shape[1] + E2.shape[1] > 0) else np.zeros((d_b, 0), dtype=np.float64)
    return E_b, M_b


def _merge_narrow_spectral_bands(
    initial_bands: list[tuple[int, int]],
    A_m: np.ndarray,
    eigenvalues: np.ndarray,
    use_matern_w: bool,
    *,
    min_df: int = 4,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Merge adjacent spectral bands whenever ``d_b - q_b < min_df`` without truncating ``E_b`` (Spec 08.1 S4).

    Returns a list of ``(b0, b1, E_b, M_b)`` where every band has exact un-truncated signal basis
    ``E_b`` and ``(b1 - b0) - E_b.shape[1] >= min_df`` (or ``>= 1`` if all modes merged into a
    single band). If even the full merged spectrum leaves ``<= 0`` signal-free residual df,
    returns ``[]`` so those modes return to the complement with zero signal leakage.
    """
    if not initial_bands:
        return []
    A2 = A_m.reshape(-1, 1) if A_m.ndim == 1 else A_m
    merged: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    idx = 0
    n_init = len(initial_bands)
    while idx < n_init:
        cur_b0, cur_b1 = initial_bands[idx]
        idx += 1
        while True:
            E_b, M_b = _band_signal_basis(A2[cur_b0:cur_b1, :], eigenvalues[cur_b0:cur_b1], use_matern_w)
            rem_df = (cur_b1 - cur_b0) - E_b.shape[1]
            if rem_df >= min_df:
                merged.append((cur_b0, cur_b1, E_b, M_b))
                break
            if idx < n_init:
                cur_b1 = initial_bands[idx][1]
                idx += 1
                continue
            if merged:
                prev_b0, _, _, _ = merged.pop()
                cur_b0 = prev_b0
                continue
            # All retained modes are merged into one band (0, R_eff)
            if rem_df >= 1:
                merged.append((cur_b0, cur_b1, E_b, M_b))
            break
    return merged


def _coerce_background_covariate(
    background_covariate: Any | None,
    n_all: int,
    *,
    col_idx: np.ndarray | None = None,
    counts: Any | None = None,
) -> np.ndarray | None:
    """Validate and subset optional strictly positive label-blind background covariate (Spec 08.1.4)."""
    if background_covariate is None:
        return None
    if counts is not None and _is_anndata_like(counts) and isinstance(background_covariate, str):
        background_covariate = counts.obs[background_covariate]
    bg = np.asarray(background_covariate, dtype=np.float64).reshape(-1)
    if bg.shape != (n_all,):
        raise ValueError(
            f"background_covariate length ({bg.shape[0]}) must match N={n_all}."
        )
    if not np.all(np.isfinite(bg)) or np.any(bg <= 0.0):
        raise ValueError("background_covariate must contain only finite strictly positive values (> 0).")
    return bg[col_idx].copy() if col_idx is not None else bg.copy()


def _fit_null_mean_with_background(
    Yb_safe: np.ndarray,
    val_b: np.ndarray,
    sf_m: np.ndarray,
    bg_m: np.ndarray | None,
    *,
    sf_sum: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit label-blind null mean ``mu0 = s_i * lam_g + a_i * b_g`` (``lam_g >= 0, b_g >= 0``) (Spec 08.1.4).

    When ``bg_m is None``, reduces identically to ``mu0 = s_i * (sum_i Y_ig / sum_i s_i)``.
    When ``bg_m`` is supplied (normalized to mean 1 within block), solves the exact 2-variable
    non-negative Poisson-weighted least squares / Fisher-scoring problem per gene (comparing the
    strictly positive interior minimizer against both closed-form boundary rays ``b=0`` and
    ``lam=0`` via exact Poisson deviance).
    """
    s_tot = float(sf_sum) if sf_sum is not None else float(np.sum(sf_m))
    y_sum = np.sum(Yb_safe, axis=1)
    pos_g = val_b & (y_sum > 0.0)
    lam1 = np.where(pos_g, y_sum / max(s_tot, 1e-12), 0.0)
    mu1 = lam1[:, None] * sf_m[None, :]
    if bg_m is None:
        return mu1, pos_g

    # Exact 1-D strictly concave profile Poisson MLE over t in [0, 1]:
    # At any KKT optimum (lam >= 0, b >= 0), homogeneity gives sum_i (lam*s_i + b*a_i) == sum_i y_i.
    # Writing p = s/sum(s), q = a/sum(a), mu_i(t) = Y_tot * ((1-t)*p_i + t*q_i), maximizing
    # f(t) = sum_i y_i * log((1-t)*p_i + t*q_i) is strictly concave with exact KKT boundaries:
    #   f'(0) <= 0 => t* = 0;   f'(1) >= 0 => t* = 1;   else unique interior root in (0, 1).
    p_vec = sf_m / s_tot
    a_tot = max(float(np.sum(bg_m)), 1e-12)
    q_vec = bg_m / a_tot
    diff_qp = q_vec - p_vec
    if float(np.max(np.abs(diff_qp))) <= 1e-14 * max(float(np.max(p_vec)), 1e-30):
        return mu1, pos_g

    # Exact boundary KKT derivatives vectorized across all G genes
    d0 = Yb_safe @ (q_vec / np.maximum(p_vec, 1e-30) - 1.0)
    d1 = Yb_safe @ (1.0 - p_vec / np.maximum(q_vec, 1e-30))

    t_star = np.zeros(Yb_safe.shape[0], dtype=np.float64)
    pure_bg = pos_g & (d0 > 0.0) & (d1 >= 0.0)
    t_star[pure_bg] = 1.0

    interior = pos_g & (d0 > 0.0) & (d1 < 0.0)
    if np.any(interior):
        idx_int = np.flatnonzero(interior)
        Y_int = Yb_safe[idx_int]
        ys_int = np.maximum(y_sum[idx_int], 1.0)
        lo = np.zeros(idx_int.size, dtype=np.float64)
        hi = np.ones(idx_int.size, dtype=np.float64)
        # Safeguarded secant initial guess strictly inside (0, 1)
        t_cur = np.clip(
            d0[idx_int] / np.maximum(d0[idx_int] - d1[idx_int], 1e-30),
            1e-6,
            1.0 - 1e-6,
        )
        act = np.ones(idx_int.size, dtype=bool)
        for _ in range(50):
            if not np.any(act):
                break
            sub = np.flatnonzero(act)
            t_s = t_cur[sub]
            w = (1.0 - t_s)[:, None] * p_vec[None, :] + t_s[:, None] * q_vec[None, :]
            r = diff_qp[None, :] / np.maximum(w, 1e-300)
            Ys = Y_int[sub]
            fp = np.sum(Ys * r, axis=1)
            fpp = -np.sum(Ys * (r * r), axis=1)
            lo_s = np.where(fp > 0.0, t_s, lo[sub])
            hi_s = np.where(fp < 0.0, t_s, hi[sub])
            lo[sub] = lo_s
            hi[sub] = hi_s
            done = (np.abs(fp) <= 1e-12 * ys_int[sub]) | ((hi_s - lo_s) <= 1e-14)
            t_mid = 0.5 * (lo_s + hi_s)
            valid_n = fpp < -1e-30
            t_newt = np.where(valid_n, t_s - fp / np.where(valid_n, fpp, -1.0), t_mid)
            use_n = valid_n & np.isfinite(t_newt) & (t_newt > lo_s) & (t_newt < hi_s)
            t_next = np.where(done, t_s, np.where(use_n, t_newt, t_mid))
            t_cur[sub] = t_next
            if np.any(done):
                act[sub[done]] = False
        t_star[idx_int] = t_cur

    w_best = (1.0 - t_star)[:, None] * p_vec[None, :] + t_star[:, None] * q_vec[None, :]
    mu_best = np.where(pos_g[:, None], y_sum[:, None] * w_best, 0.0)
    return mu_best, pos_g


def compute_matern_spectral_variance(
    R_mat: np.ndarray,
    u_t: np.ndarray,
    norm_t: float,
    U: np.ndarray,
    eigenvalues: np.ndarray,
    rank_q0: int,
    *,
    band_width: int = 8,
    spectral_weighting: str = "matern",
    C_perp: float | None = None,
    tr_perp: float | None = None,
    C_tot: float | None = None,
    tr_K_tilde: float | None = None,
    delta_nys_plus: float = 0.0,
    f_satt_res: float | None = None,
    f_satt_perp: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Carbon Spec 05.2.2 / v5.0 Spec 08.1 contrast-orthogonal Matérn frequency-band variance.

    Parameters
    ----------
    R_mat : ndarray of shape ``(G, N_m)``
        Nuisance-orthogonalized whitened null working residuals (``R_mat @ Q0 == 0``).
    u_t : ndarray of shape ``(N_m,)``
        Unit-norm whitened nuisance-orthogonal contrast direction (``||u_t||_2 == 1``).
    norm_t : float
        Norm ``||t_tilde||_2 > 0`` of the unnormalized nuisance-orthogonal contrast vector.
    U : ndarray of shape ``(N_m, R)``
        Orthonormal top-``R`` eigenbasis of ``K_tilde`` orthogonal to ``Q0``.
    eigenvalues : ndarray of shape ``(R,)``
        Positive Matérn eigenvalues ``lambda_1 >= ... >= lambda_R > 0``.
    rank_q0 : int
        Dimension ``rank(Q0)`` of the absorbed nuisance subspace.
    band_width : int, default 8
        Minimum number of spectral modes per contiguous frequency band.
    spectral_weighting : {"matern", "uniform"}, default "matern"
        - ``"matern"``: locally whitens each band by ``sqrt(lambda_k)`` so a Matérn
          Gaussian random field with covariance proportional to ``K_tilde`` is strictly
          isotropic inside every band (eliminating mode-0 variance underestimation).
        - ``"uniform"``: unweighted band average (exact Spec 05.2.2 formula assuming
          locally flat eigenvalues within each narrow band).
    C_perp : float, optional
        Spec 08.1 exact full-kernel complement Rayleigh energy ``u_{t,perp}^T K_m u_{t,perp}``.
    tr_perp : float, optional
        Spec 08.1 exact complement trace ``tr(K_tilde) - sum_j u_j^T K_m u_j``.
    C_tot : float, optional
        Exact full-kernel contrast energy ``u_t^T K_m u_t`` (fallback if no retained bands remain).
    tr_K_tilde : float, optional
        Exact nuisance-projected kernel trace ``N_m - tr(Q0^T K_m Q0)``.
    delta_nys_plus : float, default 0.0
        Spec 08.1 Nyström cross-covariance & retained-deficit guard ``max(0, C_tot - a^T Lambda a - C_perp)``.

    Returns
    -------
    theta_m : ndarray ``(G,)``
        Section physical gradient slope ``(u_t^T r_g) / ||t_tilde||_2``.
    v_m : ndarray ``(G,)``
        Section contrast-orthogonal spectral variance ``V_{m,g}``.
    dws_m : ndarray ``(G,)``
        Section Welch-Satterthwaite denominator contribution ``sum_b (term_b^2 / df_b) / ||t_tilde||_2^4``.
    """
    if spectral_weighting not in ("matern", "uniform"):
        raise ValueError(
            f"spectral_weighting must be 'matern' or 'uniform', got {spectral_weighting!r}."
        )
    R_arr = np.asarray(R_mat, dtype=np.float64)
    if R_arr.ndim == 1:
        R_arr = R_arr.reshape(1, -1)
    G, N_m = R_arr.shape
    R_eff = U.shape[1]
    d_perp = N_m - int(rank_q0) - R_eff
    if d_perp < 2:
        raise ValueError(
            f"High-frequency orthogonal complement dimension d_perp={d_perp} must be >= 2."
        )

    use_matern_w = spectral_weighting == "matern"
    a_raw = U.T @ u_t if R_eff > 0 else np.zeros(0, dtype=np.float64)
    # Spec 08.1 (S3): In full-kernel mode (tr_perp supplied), require R_eff >= 2*q + 6 = 8
    # before using banded Matérn estimation; otherwise fall back cleanly to exact full-kernel complement.
    s3_insufficient = use_matern_w and (tr_perp is not None) and (R_eff < 8)
    if s3_insufficient:
        merged_bands: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    else:
        init_bands = _partition_frequency_bands(R_eff, band_width=band_width, eigenvalues=eigenvalues)
        # Spec 08.1 (S4): Merge adjacent narrow bands whenever d_b - q_b < 4 without truncating E_b
        merged_bands = _merge_narrow_spectral_bands(
            init_bands, a_raw, eigenvalues, use_matern_w, min_df=4
        )
    if not merged_bands and R_eff > 0:
        R_eff_used = 0
        U_used = np.zeros((N_m, 0), dtype=np.float64)
        a_all = np.zeros(0, dtype=np.float64)
        C_all = np.zeros((G, 0), dtype=np.float64)
        d_perp = N_m - int(rank_q0)
    else:
        R_eff_used = R_eff
        U_used = U
        a_all = a_raw
        C_all = R_arr @ U_used if R_eff_used > 0 else np.zeros((G, 0), dtype=np.float64)

    dot_u = R_arr @ u_t  # (G,)
    r_norm2 = np.sum(R_arr * R_arr, axis=1)  # (G,)

    theta_m = dot_u / float(norm_t)
    var_sum = np.zeros(G, dtype=np.float64)
    denom_ws = np.zeros(G, dtype=np.float64)

    band_s2: list[np.ndarray] = []
    band_ab2: list[float] = []
    band_df: list[float] = []
    for b0, b1, E_b, M_b in merged_bands:
        d_b = b1 - b0
        if use_matern_w:
            sq_l = np.sqrt(np.maximum(eigenvalues[b0:b1], 1e-30))
            C_b = C_all[:, b0:b1] / sq_l[None, :]
        else:
            C_b = C_all[:, b0:b1]
        a_b2 = max(float(M_b[0, 0]), 0.0)
        q_b = E_b.shape[1]
        df_b = float(max(d_b - q_b, 1))
        c_b2 = np.sum(C_b * C_b, axis=1)
        if q_b > 0:
            proj_b = C_b @ E_b
            s2_b = np.maximum(0.0, (c_b2 - np.sum(proj_b * proj_b, axis=1)) / df_b)
        else:
            s2_b = np.maximum(0.0, c_b2 / df_b)
        band_s2.append(s2_b)
        band_ab2.append(a_b2)
        band_df.append(df_b)

    a_perp2 = max(0.0, 1.0 - float(np.dot(a_all, a_all)))
    r_perp2 = np.maximum(0.0, r_norm2 - np.sum(C_all * C_all, axis=1))
    removed_perp = (a_perp2 > 1e-24) and (d_perp > 1)
    if removed_perp:
        proj_p = (dot_u - C_all @ a_all) / math.sqrt(a_perp2)
        df_p = float(d_perp - 1)
        s2_p = np.maximum(0.0, (r_perp2 - proj_p * proj_p) / df_p)
    else:
        df_p = float(max(d_perp, 1))
        s2_p = np.maximum(0.0, r_perp2 / df_p)

    # Spec 08.1 (S1): Exact unbiased post-removal full-kernel complement Rayleigh variance:
    # E[s2_p] = sigma^2 * (tr_perp - C_perp / a_perp2) / df_p -> R_perp = (df_p / tr_perp_res) * C_perp.
    F_ret = float(sum(band_df))
    d_nys = max(float(delta_nys_plus), 0.0) if (use_matern_w and F_ret > 0.0) else 0.0
    m_perp_eff = a_perp2
    df_p_ws = df_p
    block_neutralized_1d = False
    if use_matern_w:
        if R_eff_used > 0 and C_perp is not None and tr_perp is not None:
            c_p_val = max(float(C_perp), 0.0)
            tr_p_val = max(float(tr_perp), 1e-12)
            tr_proj_p = (c_p_val / a_perp2) if removed_perp else 0.0
            tr_perp_res = tr_p_val - tr_proj_p
            if tr_perp_res > 1e-12 * tr_p_val:
                r_perp_val = (df_p / tr_perp_res) * c_p_val
                m_perp_eff = max(a_perp2, r_perp_val)
                if f_satt_perp is not None:
                    df_p_ws = min(df_p, max(float(f_satt_perp), 1.0))
            elif F_ret > 0.0:
                # Complement residual has zero remaining spatial trace; fold C_perp into retained bands
                d_nys += c_p_val
            else:
                m_perp_eff = max(a_perp2, c_p_val)
        elif R_eff_used == 0 and C_tot is not None and tr_K_tilde is not None:
            c_tot_val = max(float(C_tot), 0.0)
            tr_res = float(tr_K_tilde) - c_tot_val
            df_eff_fb = float(f_satt_res) if f_satt_res is not None else df_p
            if tr_res > 1e-10 * max(float(tr_K_tilde), 1e-12) and df_eff_fb >= 2.0:
                r_tot_val = (df_p / tr_res) * c_tot_val
                m_perp_eff = max(a_perp2, r_tot_val)
                df_p_ws = min(df_p, df_eff_fb)
            else:
                block_neutralized_1d = True

    if block_neutralized_1d:
        nan_g = np.full(G, np.nan, dtype=np.float64)
        return theta_m, nan_g, nan_g

    for s2_b, a_b2, df_b in zip(band_s2, band_ab2, band_df):
        w_b = a_b2 + ((df_b / F_ret) * d_nys if d_nys > 0.0 else 0.0)
        term = w_b * s2_b
        var_sum += term
        denom_ws += (term * term) / df_b

    term_p = m_perp_eff * s2_p
    var_sum += term_p
    denom_ws += (term_p * term_p) / max(df_p_ws, 1.0)

    nt2 = float(norm_t) * float(norm_t)
    v_m = var_sum / nt2
    dws_m = denom_ws / (nt2 * nt2)
    return theta_m, v_m, dws_m


def _build_donor_aligned_spline_knots(
    x_pool: np.ndarray,
    df: int,
    degree: int = 3,
) -> tuple[np.ndarray, int, float, float]:
    """Compute clamped B-spline knot vector on donor-pooled coordinates (Spec 07.1.2)."""
    xv = np.asarray(x_pool, dtype=np.float64).reshape(-1)
    x_min = float(np.min(xv))
    x_max = float(np.max(xv))
    if not (x_max > x_min):
        raise ValueError("Donor-pooled spatial coordinate is constant; cannot build spline basis.")
    deg = min(int(degree), int(df))
    n_int = int(df) - deg
    if n_int > 0:
        probs = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
        interior = np.quantile(xv, probs)
        eps_k = 1e-12 * (x_max - x_min)
        valid_int = (interior > x_min + eps_k) & (interior < x_max - eps_k)
        if not np.all(valid_int) or np.unique(interior).size < n_int:
            uniq_x = np.unique(xv)
            if uniq_x.size >= n_int + 2:
                interior = np.quantile(uniq_x, probs)
            else:
                interior = np.linspace(x_min, x_max, n_int + 2)[1:-1]
            interior = np.clip(interior, x_min + eps_k, x_max - eps_k)
    else:
        interior = np.empty(0, dtype=np.float64)
    knots = np.concatenate(
        [
            np.full(deg + 1, x_min, dtype=np.float64),
            interior,
            np.full(deg + 1, x_max, dtype=np.float64),
        ]
    )
    return knots, deg, x_min, x_max


def _eval_bspline_with_knots(
    x: np.ndarray,
    knots: np.ndarray,
    deg: int,
    x_min: float,
    x_max: float,
    *,
    include_intercept: bool = False,
) -> np.ndarray:
    """Evaluate exact Cox-de Boor B-spline basis on ``x`` using shared knots (zero SciPy)."""
    xv = np.clip(np.asarray(x, dtype=np.float64).reshape(-1), x_min, x_max)
    n = xv.size
    m0 = knots.size - 1
    n_basis = m0 - deg
    B = np.zeros((n, m0), dtype=np.float64)
    for i in range(m0):
        B[:, i] = ((xv >= knots[i]) & (xv < knots[i + 1])).astype(np.float64)
    at_max = xv >= x_max
    if np.any(at_max):
        B[at_max, :] = 0.0
        B[at_max, n_basis - 1] = 1.0
    for k in range(1, deg + 1):
        mk = m0 - k
        B_next = np.zeros((n, mk), dtype=np.float64)
        for i in range(mk):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            if d1 > 0.0:
                B_next[:, i] += ((xv - knots[i]) / d1) * B[:, i]
            if d2 > 0.0:
                B_next[:, i] += ((knots[i + k + 1] - xv) / d2) * B[:, i + 1]
        B = B_next
    return B if include_intercept else B[:, 1:]


def compute_matern_spectral_variance_multi(
    R_mat: np.ndarray,
    U_T: np.ndarray,
    R_T: np.ndarray,
    U: np.ndarray,
    eigenvalues: np.ndarray,
    rank_q0: int,
    *,
    K_T_perp: np.ndarray | None = None,
    tr_perp: float | None = None,
    C_tot: np.ndarray | None = None,
    tr_K_tilde: float | None = None,
    Delta_nys_plus: np.ndarray | None = None,
    f_satt_res: float | None = None,
    f_satt_perp: float | None = None,
    band_width: int = 8,
    spectral_weighting: str = "matern",
) -> dict[str, Any]:
    """Evaluate Spec 07.1 / v5.0 Spec 08.1 multi-df (``q >= 1``) contrast-orthogonal Matern spectral strata.

    Implements dual two-stage SVD band projection ``E_{m,b}`` (rank ``<= 2q``) with dynamic narrow-band
    merging (S4), post-degeneracy retained-rank guard + exact full-kernel fallback (S3), and exact
    full-kernel complement Rayleigh covariance ``R_perp = (d_perp / tr_perp) * C_perp`` + Nyström
    cross-covariance guard ``Delta_nys_plus`` (S1/S2).
    """
    if spectral_weighting not in ("matern", "uniform"):
        raise ValueError(
            f"spectral_weighting must be 'matern' or 'uniform', got {spectral_weighting!r}."
        )
    R_arr = np.asarray(R_mat, dtype=np.float64)
    if R_arr.ndim == 1:
        R_arr = R_arr.reshape(1, -1)
    G, N_m = R_arr.shape
    U_T_c = np.asarray(U_T, dtype=np.float64)
    if U_T_c.ndim == 1:
        U_T_c = U_T_c.reshape(N_m, 1)
    R_T_c = np.asarray(R_T, dtype=np.float64)
    if R_T_c.ndim == 1:
        R_T_c = R_T_c.reshape(1, 1)
    q = U_T_c.shape[1]
    R_eff = U.shape[1]
    d_perp = N_m - int(rank_q0) - R_eff
    min_d_perp = 2 if q == 1 else (q + 5)
    if d_perp < min_d_perp:
        raise ValueError(
            f"High-frequency orthogonal complement dimension d_perp={d_perp} must be >= {min_d_perp} for q={q}."
        )

    use_matern_w = spectral_weighting == "matern"
    # Spec 08.1 (S3): Verify post-degeneracy retained rank R_eff >= 2*q + 6
    # (for q == 1 in legacy Receipt 05/07 tr_perp=None mode, preserve exact compatibility).
    min_ret_rank = (8 if (use_matern_w and tr_perp is not None) else 0) if q == 1 else (2 * q + 6)
    bw_eff = max(int(band_width), 2) if q == 1 else max(int(band_width), 2 * q + 5)
    sufficient_retained_rank = (R_eff >= min_ret_rank)
    if not sufficient_retained_rank:
        merged_bands: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        R_eff_used = 0
        U_used = np.zeros((N_m, 0), dtype=np.float64)
        lam_used = np.zeros(0, dtype=np.float64)
        d_perp = N_m - int(rank_q0)
        A_m = np.zeros((0, q), dtype=np.float64)
    else:
        bw_part = min(bw_eff, R_eff) if (q >= 2 and R_eff >= min_ret_rank) else bw_eff
        init_bands = _partition_frequency_bands(R_eff, band_width=bw_part, eigenvalues=eigenvalues)
        A_raw = U.T @ U_T_c if R_eff > 0 else np.zeros((0, q), dtype=np.float64)
        # Spec 08.1 (S4): Merge adjacent narrow bands whenever d_b - q_b < 4 without truncating E_b
        merged_bands = _merge_narrow_spectral_bands(
            init_bands, A_raw, eigenvalues, use_matern_w, min_df=4
        )
        if not merged_bands and R_eff > 0:
            sufficient_retained_rank = False
            R_eff_used = 0
            U_used = np.zeros((N_m, 0), dtype=np.float64)
            lam_used = np.zeros(0, dtype=np.float64)
            d_perp = N_m - int(rank_q0)
            A_m = np.zeros((0, q), dtype=np.float64)
        else:
            R_eff_used = R_eff
            U_used = U
            lam_used = eigenvalues
            A_m = A_raw

    n_bands = len(merged_bands)
    C_all = R_arr @ U_used if R_eff_used > 0 else np.zeros((G, 0), dtype=np.float64)  # (G, R_eff)
    gamma_hat = R_arr @ U_T_c  # (G, q)
    r_norm2 = np.sum(R_arr * R_arr, axis=1)  # (G,)

    s2_list: list[np.ndarray] = []
    M_list: list[np.ndarray] = []
    f_list: list[float] = []

    for b0, b1, E_b, M_b in merged_bands:
        d_b = b1 - b0
        if use_matern_w:
            sq_l = np.sqrt(np.maximum(lam_used[b0:b1], 1e-30))
            C_b = C_all[:, b0:b1] / sq_l[None, :]
        else:
            C_b = C_all[:, b0:b1]

        q_b = E_b.shape[1]
        f_b = float(max(d_b - q_b, 1))
        c_b2 = np.sum(C_b * C_b, axis=1)
        if q_b > 0:
            proj_b = C_b @ E_b
            s2_b = np.maximum(0.0, (c_b2 - np.sum(proj_b * proj_b, axis=1)) / f_b)
        else:
            s2_b = np.maximum(0.0, c_b2 / f_b)

        s2_list.append(s2_b)
        M_list.append(M_b)
        f_list.append(f_b)

    F_ret = float(sum(f_list))
    # Spec 08.1 (S1/S2): Distinguish exact full-kernel complement mode (tr_perp provided) from
    # legacy Spec 07.1 Receipt 07 folded K_T_perp mode (tr_perp is None).
    if use_matern_w and F_ret > 0.0:
        if tr_perp is not None:
            if Delta_nys_plus is not None:
                D_nys = _psd_part(Delta_nys_plus)
                if float(np.max(np.abs(D_nys))) > 0.0:
                    for b_i in range(n_bands):
                        M_list[b_i] = M_list[b_i] + (f_list[b_i] / F_ret) * D_nys
                        M_list[b_i] = 0.5 * (M_list[b_i] + M_list[b_i].T)
        elif q >= 2 and K_T_perp is not None:
            K_tp = _psd_part(K_T_perp)
            for b_i in range(n_bands):
                M_list[b_i] = M_list[b_i] + (f_list[b_i] / F_ret) * K_tp
                M_list[b_i] = 0.5 * (M_list[b_i] + M_list[b_i].T)

    # High-frequency orthogonal complement stratum
    M_perp_raw = np.eye(q, dtype=np.float64) - A_m.T @ A_m
    M_perp_sym = 0.5 * (M_perp_raw + M_perp_raw.T)
    mu_p, V_p = np.linalg.eigh(M_perp_sym)
    mu_thresh = 1e-24 if q == 1 else 1e-12
    keep_p = mu_p > mu_thresh
    q_perp = int(np.sum(keep_p))
    f_perp = float(max(d_perp - q_perp, 1))
    M_perp_psd = (V_p * np.maximum(mu_p, 0.0)[None, :]) @ V_p.T
    M_perp_psd = 0.5 * (M_perp_psd + M_perp_psd.T)

    r_perp2 = np.maximum(0.0, r_norm2 - np.sum(C_all * C_all, axis=1))
    removed_p = (q_perp > 0) and (d_perp > q_perp)
    if removed_p:
        diff_p = gamma_hat - C_all @ A_m  # (G, q)
        proj_coords = diff_p @ V_p[:, keep_p]  # (G, q_perp)
        proj_p_sq = np.sum((proj_coords * proj_coords) / mu_p[keep_p][None, :], axis=1)
        s2_perp = np.maximum(0.0, (r_perp2 - proj_p_sq) / f_perp)
    else:
        f_perp = float(max(d_perp, 1))
        s2_perp = np.maximum(0.0, r_perp2 / f_perp)

    # Apply exact unbiased post-removal complement Rayleigh matrix R_perp or S3 full-kernel fallback
    M_perp_eff = M_perp_psd
    f_perp_out = f_perp
    used_full_kernel_fallback = False
    matern_correction_applied = (not use_matern_w) or (R_eff_used > 0)
    block_neutralized = False

    if use_matern_w:
        if R_eff_used > 0 and tr_perp is not None and K_T_perp is not None:
            C_p_psd = _psd_part(K_T_perp)
            tr_p_val = max(float(tr_perp), 1e-12)
            if removed_p:
                Vk = V_p[:, keep_p]
                tr_proj_p = float(np.sum(np.sum(Vk * (C_p_psd @ Vk), axis=0) / mu_p[keep_p]))
            else:
                tr_proj_p = 0.0
            tr_perp_res = tr_p_val - tr_proj_p
            if tr_perp_res > 1e-12 * tr_p_val and f_perp >= 1.0:
                R_perp = (f_perp / tr_perp_res) * C_p_psd
                M_perp_eff = _loewner_max_psd(M_perp_psd, R_perp, mu_thresh=mu_thresh)
                if f_satt_perp is not None:
                    f_perp_out = min(f_perp, max(float(f_satt_perp), 1.0))
                matern_correction_applied = True
            elif F_ret > 0.0:
                for b_i in range(n_bands):
                    M_list[b_i] = M_list[b_i] + (f_list[b_i] / F_ret) * C_p_psd
                    M_list[b_i] = 0.5 * (M_list[b_i] + M_list[b_i].T)
                matern_correction_applied = True
            else:
                matern_correction_applied = False
                block_neutralized = True
        elif R_eff_used == 0:
            if C_tot is not None and tr_K_tilde is not None:
                C_tot_psd = _psd_part(C_tot)
                tr_res = float(tr_K_tilde) - float(np.trace(C_tot_psd))
                df_eff_fb = float(f_satt_res) if f_satt_res is not None else f_perp
                min_fb_df = max(2.0, float(q) + 1.0)
                if tr_res > 1e-10 * max(float(tr_K_tilde), 1e-12) and df_eff_fb >= min_fb_df:
                    R_tot = (f_perp / tr_res) * C_tot_psd
                    M_perp_eff = _loewner_max_psd(M_perp_psd, R_tot, mu_thresh=mu_thresh)
                    f_perp_out = min(f_perp, df_eff_fb)
                    used_full_kernel_fallback = True
                    matern_correction_applied = True
                else:
                    matern_correction_applied = False
                    block_neutralized = True
            else:
                matern_correction_applied = False
                block_neutralized = True

    s2_list.append(s2_perp)
    M_list.append(M_perp_eff)
    f_list.append(f_perp_out)

    s2_strata = np.column_stack(s2_list)  # (G, n_bands + 1)
    M_eff_strata = np.stack(M_list, axis=0)  # (n_bands + 1, q, q)
    f_strata = np.asarray(f_list, dtype=np.float64)  # (n_bands + 1,)

    # Physical block coefficient theta_m = R_T^{-1} gamma_hat
    theta_m = np.linalg.solve(R_T_c, gamma_hat.T).T
    return {
        "gamma_hat": gamma_hat,
        "theta_m": theta_m,
        "s2_strata": s2_strata,
        "M_eff_strata": M_eff_strata,
        "f_strata": f_strata,
        "n_bands": int(n_bands),
        "F_ret": float(F_ret),
        "sufficient_retained_rank": bool(sufficient_retained_rank),
        "used_full_kernel_fallback": bool(used_full_kernel_fallback),
        "matern_correction_applied": bool(matern_correction_applied),
        "block_neutralized": bool(block_neutralized),
    }


# ===========================================================================
# 3. Benjamini-Heller Partial Conjunction (Unsigned & Directional + 2r<=P Guard)
# ===========================================================================


def _combine_pc_tail(
    p_sorted: np.ndarray,
    r: int,
    k_eff: int,
    method: str,
) -> np.ndarray:
    """Evaluate partial conjunction p-value on ``p_sorted`` of shape ``(k_eff, M)``."""
    m = k_eff - r + 1  # number of order statistics from r..k_eff
    tail = p_sorted[r - 1 : k_eff, :]  # (m, M)
    if method == "bonferroni":
        return np.clip(float(m) * tail[0, :], 0.0, 1.0)
    if method == "simes":
        j_idx = np.arange(1, m + 1, dtype=np.float64)[:, None]
        return np.clip(np.min((float(m) / j_idx) * tail, axis=0), 0.0, 1.0)
    if method == "fisher":
        # Guard log(0) safely: exact 0 p-value gives chi2 = +inf -> p = 0.0
        has_zero = np.any(tail <= 0.0, axis=0)
        safe_p = np.where(tail > 0.0, np.minimum(tail, 1.0), 1.0)
        stat = -2.0 * np.sum(np.log(safe_p), axis=0)
        out = np.asarray(chi2_sf(stat, float(2 * m)), dtype=np.float64)
        out = np.where(has_zero, 0.0, np.clip(out, 0.0, 1.0))
        return out
    raise ValueError(f"method must be 'bonferroni', 'simes', or 'fisher', got {method!r}.")


def partial_conjunction_donors(
    p_donors: np.ndarray | None = None,
    *,
    p_pos: np.ndarray | None = None,
    p_neg: np.ndarray | None = None,
    donor_effects: np.ndarray | None = None,
    r: int | None = None,
    method: str = "bonferroni",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Benjamini-Heller ``r``-of-``P`` donor partial conjunction (Spec 05.2.3).

    Supports:
      - **Unsigned partial conjunction** (Theorem 05.1): supply ``p_donors`` of shape ``(P, G)``
        or ``(P,)`` testing ``H_0^{r/P}`` ("at most ``r - 1`` donors are non-null").
      - **Directional partial conjunction** (Theorem 05.2): supply one-sided ``p_pos`` and
        ``p_neg`` (or two-sided ``p_donors`` + signed ``donor_effects``), testing
        ``H_0^{r/P, dir}`` ("fewer than ``r`` donors have ``theta > 0`` AND fewer than ``r``
        donors have ``theta < 0``") with Carbon's exact ``2r <= P`` bidirectional tie guard:
        sets ``direction = 0`` whenever ``p_{r/P}^+ == p_{r/P}^-`` or both opposing tails
        pass ``alpha / 2``, and flags ``bidirectional_heterogeneous = True`` specifically
        when both opposing directions simultaneously satisfy ``max(p_{r/P}^+, p_{r/P}^-) <= alpha / 2``
        (possible only when ``2r <= P``).

    Parameters
    ----------
    p_donors : ndarray of shape ``(P, G)`` or ``(P,)``, optional
        Two-sided per-donor p-values.
    p_pos, p_neg : ndarray of shape ``(P, G)`` or ``(P,)``, optional
        One-sided per-donor p-values for positive (``H_1: theta > 0``) and negative
        (``H_1: theta < 0``) effects.
    donor_effects : ndarray of shape ``(P, G)`` or ``(P,)``, optional
        Signed per-donor effect estimates used to convert two-sided ``p_donors`` into exact
        one-sided ``(p_pos, p_neg)`` when ``p_pos``/``p_neg`` are not directly supplied.
    r : int, optional
        Minimum replicated donor count ``r in {1, ..., P}``. Defaults to
        ``max(2, ceil(2 * P / 3))`` for ``P >= 2`` (else ``1``).
    method : {"bonferroni", "simes", "fisher"}, default "bonferroni"
        - ``"bonferroni"``: ``min(1, (P - r + 1) * p_(r))``: exact under **arbitrary**
          cross-donor dependence (Theorem 05.1).
        - ``"simes"``: ``min(1, min_{r <= j <= P} ((P - r + 1) / (j - r + 1)) * p_(j))``:
          valid under donor independence / PRDS.
        - ``"fisher"``: chi-square(``2(P - r + 1)``) on ``-2 sum_{j=r}^P log p_(j)``:
          valid under independent donors.
    alpha : float, default 0.05
        Significance threshold used for the ``2r <= P`` bidirectional tie guard.
    """
    if method not in ("bonferroni", "simes", "fisher"):
        raise ValueError(f"method must be 'bonferroni', 'simes', or 'fisher', got {method!r}.")
    if isinstance(alpha, (bool, np.bool_)) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)

    directional = False
    is_1d = False

    def _validate_p_matrix(mat: np.ndarray, name: str) -> None:
        fin = np.isfinite(mat)
        if np.any(fin):
            if np.any((mat[fin] < -1e-12) | (mat[fin] > 1.0 + 1e-12)):
                raise ValueError(f"{name} must lie in [0, 1].")

    if (p_pos is not None) or (p_neg is not None):
        if p_pos is None or p_neg is None:
            raise ValueError("Both p_pos and p_neg must be provided together for directional conjunction.")
        pp = np.asarray(p_pos, dtype=np.float64)
        pn = np.asarray(p_neg, dtype=np.float64)
        if pp.shape != pn.shape:
            raise ValueError(f"p_pos shape {pp.shape} must match p_neg shape {pn.shape}.")
        if pp.ndim == 1:
            is_1d = True
            pp = pp.reshape(-1, 1)
            pn = pn.reshape(-1, 1)
        elif pp.ndim != 2:
            raise ValueError(f"p_pos/p_neg must be 1-D or 2-D, got ndim={pp.ndim}.")
        P, G = pp.shape
        directional = True
        if p_donors is not None:
            ptwo = np.asarray(p_donors, dtype=np.float64)
            if is_1d and ptwo.ndim == 1:
                ptwo = ptwo.reshape(-1, 1)
            if ptwo.shape != (P, G):
                raise ValueError(f"p_donors shape {ptwo.shape} must match p_pos shape {(P, G)}.")
            _validate_p_matrix(ptwo, "p_donors")
        else:
            ptwo = np.clip(2.0 * np.minimum(pp, pn), 0.0, 1.0)
    elif p_donors is not None:
        ptwo = np.asarray(p_donors, dtype=np.float64)
        if ptwo.ndim == 1:
            is_1d = True
            ptwo = ptwo.reshape(-1, 1)
        elif ptwo.ndim != 2:
            raise ValueError(f"p_donors must be 1-D or 2-D, got ndim={ptwo.ndim}.")
        _validate_p_matrix(ptwo, "p_donors")
        P, G = ptwo.shape
        if donor_effects is not None:
            eff = np.asarray(donor_effects, dtype=np.float64)
            if is_1d and eff.ndim == 1:
                eff = eff.reshape(-1, 1)
            if eff.shape != (P, G):
                raise ValueError(f"donor_effects shape {eff.shape} must match p_donors shape {(P, G)}.")
            half = 0.5 * np.clip(ptwo, 0.0, 1.0)
            fin_both = np.isfinite(ptwo) & np.isfinite(eff)
            pp = np.where(
                fin_both,
                np.where(eff > 0.0, half, np.where(eff < 0.0, 1.0 - half, 0.5)),
                np.nan,
            )
            pn = np.where(
                fin_both,
                np.where(eff < 0.0, half, np.where(eff > 0.0, 1.0 - half, 0.5)),
                np.nan,
            )
            directional = True
        else:
            pp = None
            pn = None
    else:
        raise ValueError("Supply either p_donors or (p_pos, p_neg).")

    if P < 1:
        raise ValueError(f"At least P >= 1 donor is required, got P={P}.")
    if r is None:
        r_req = max(2, math.ceil((2 * P) / 3.0)) if P >= 2 else 1
    else:
        if isinstance(r, (bool, np.bool_)) or not isinstance(r, (int, np.integer)):
            raise TypeError(f"r must be an integer in [1, {P}], got {r!r}.")
        r_req = int(r)
        if r_req < 1 or r_req > P:
            raise ValueError(f"r must satisfy 1 <= r <= P={P}, got r={r_req}.")

    if directional:
        assert pp is not None and pn is not None
        _validate_p_matrix(pp, "p_pos")
        _validate_p_matrix(pn, "p_neg")
        valid_mask = np.isfinite(pp) & np.isfinite(pn)
        n_eff = np.sum(valid_mask, axis=0).astype(np.int64)
        testable = n_eff >= r_req

        p_pc_pos = np.full(G, np.nan, dtype=np.float64)
        p_pc_neg = np.full(G, np.nan, dtype=np.float64)
        p_pc_dir = np.full(G, np.nan, dtype=np.float64)
        p_pc_unsigned = np.full(G, np.nan, dtype=np.float64)
        direction = np.zeros(G, dtype=np.int8)
        bidir_het = np.zeros(G, dtype=bool)

        pp_c = np.where(valid_mask, np.clip(pp, 0.0, 1.0), np.inf)
        pn_c = np.where(valid_mask, np.clip(pn, 0.0, 1.0), np.inf)
        p2_c = np.where(valid_mask, np.clip(ptwo, 0.0, 1.0), np.inf)
        pp_s = np.sort(pp_c, axis=0)
        pn_s = np.sort(pn_c, axis=0)
        p2_s = np.sort(p2_c, axis=0)

        for k_val in np.unique(n_eff[testable]):
            k_int = int(k_val)
            cols = np.flatnonzero(testable & (n_eff == k_int))
            p_p = _combine_pc_tail(pp_s[:k_int, cols], r_req, k_int, method)
            p_n = _combine_pc_tail(pn_s[:k_int, cols], r_req, k_int, method)
            p_u = _combine_pc_tail(p2_s[:k_int, cols], r_req, k_int, method)
            p_d = np.clip(2.0 * np.minimum(p_p, p_n), 0.0, 1.0)

            p_pc_pos[cols] = p_p
            p_pc_neg[cols] = p_n
            p_pc_dir[cols] = p_d
            p_pc_unsigned[cols] = p_u

            # Exact Carbon Spec 05.2.3 Theorem 05.2 bidirectional tie guard (2r <= P)
            both_sig = (p_p <= 0.5 * alpha_f) & (p_n <= 0.5 * alpha_f)
            bidir_het[cols] = both_sig
            dir_c = np.zeros(cols.size, dtype=np.int8)
            pos_win = (p_p < p_n) & (p_n > 0.5 * alpha_f)
            neg_win = (p_n < p_p) & (p_p > 0.5 * alpha_f)
            dir_c[pos_win] = 1
            dir_c[neg_win] = -1
            direction[cols] = dir_c

        q_bh = bh_adjust(p_pc_dir)
        q_by = _by_adjust(p_pc_dir)

        res: dict[str, Any] = {
            "p_pc": p_pc_dir,
            "p_pc_dir": p_pc_dir,
            "p_pc_pos": p_pc_pos,
            "p_pc_neg": p_pc_neg,
            "p_pc_unsigned": p_pc_unsigned,
            "q_pc_bh": q_bh,
            "q_pc_by": q_by,
            "direction": direction,
            "bidirectional_heterogeneous": bidir_het,
            "n_donors_active": n_eff,
            "testable": testable,
            "r": int(r_req),
            "P": int(P),
            "method": method,
            "directional": True,
            "alpha": alpha_f,
        }
    else:
        _validate_p_matrix(ptwo, "p_donors")
        valid_mask = np.isfinite(ptwo)
        n_eff = np.sum(valid_mask, axis=0).astype(np.int64)
        testable = n_eff >= r_req

        p_pc = np.full(G, np.nan, dtype=np.float64)
        p2_c = np.where(valid_mask, np.clip(ptwo, 0.0, 1.0), np.inf)
        p2_s = np.sort(p2_c, axis=0)

        for k_val in np.unique(n_eff[testable]):
            k_int = int(k_val)
            cols = np.flatnonzero(testable & (n_eff == k_int))
            p_pc[cols] = _combine_pc_tail(p2_s[:k_int, cols], r_req, k_int, method)

        q_bh = bh_adjust(p_pc)
        q_by = _by_adjust(p_pc)

        res = {
            "p_pc": p_pc,
            "p_pc_unsigned": p_pc,
            "q_pc_bh": q_bh,
            "q_pc_by": q_by,
            "direction": np.zeros(G, dtype=np.int8),
            "bidirectional_heterogeneous": np.zeros(G, dtype=bool),
            "n_donors_active": n_eff,
            "testable": testable,
            "r": int(r_req),
            "P": int(P),
            "method": method,
            "directional": False,
            "alpha": alpha_f,
        }

    if is_1d:
        for k in (
            "p_pc",
            "p_pc_dir",
            "p_pc_pos",
            "p_pc_neg",
            "p_pc_unsigned",
            "q_pc_bh",
            "q_pc_by",
            "direction",
            "bidirectional_heterogeneous",
            "n_donors_active",
            "testable",
        ):
            if k in res:
                res[k] = res[k][0]
    return res


# ===========================================================================
# 4. Continuous 2D/3D Gradient & Donor-Replicated Partial Conjunction Engines
# ===========================================================================


def _resolve_donor_section_hierarchy(
    n_spots: int,
    donor_ids: Any | None,
    section_ids: Any | None,
) -> tuple[list[Any], np.ndarray, list[Any], np.ndarray]:
    """Validate and resolve nested ``section_ids -> donor_ids`` biological hierarchy."""
    if donor_ids is None and section_ids is None:
        don_levels: list[Any] = ["donor_0"]
        don_codes = np.zeros(n_spots, dtype=np.int64)
        sec_levels: list[Any] = ["section_0"]
        sec_codes = np.zeros(n_spots, dtype=np.int64)
        return don_levels, don_codes, sec_levels, sec_codes

    if donor_ids is None and section_ids is not None:
        sec_levels, sec_codes = factor_ids(section_ids, "section_ids")
        if len(sec_codes) != n_spots:
            raise ValueError(f"section_ids length ({len(sec_codes)}) must match N={n_spots}.")
        if len(sec_levels) >= 2:
            warnings.warn(
                "donor_ids not supplied; treating each tissue section as an independent unit. "
                "Supply explicit biological donor_ids whenever serial sections come from the same donor.",
                UserWarning,
                stacklevel=3,
            )
        return list(sec_levels), sec_codes.astype(np.int64), list(sec_levels), sec_codes.astype(np.int64)

    don_levels, don_codes = factor_ids(donor_ids, "donor_ids")
    if len(don_codes) != n_spots:
        raise ValueError(f"donor_ids length ({len(don_codes)}) must match N={n_spots}.")
    don_codes = don_codes.astype(np.int64)

    if section_ids is None:
        return list(don_levels), don_codes, list(don_levels), don_codes.copy()

    sec_levels, sec_codes = factor_ids(section_ids, "section_ids")
    if len(sec_codes) != n_spots:
        raise ValueError(f"section_ids length ({len(sec_codes)}) must match N={n_spots}.")
    sec_codes = sec_codes.astype(np.int64)

    # Enforce strict nesting: each tissue section must belong to exactly one biological donor
    for s_idx, s_lvl in enumerate(sec_levels):
        d_in_s = np.unique(don_codes[sec_codes == s_idx])
        if d_in_s.size > 1:
            raise ValueError(
                f"Section {s_lvl!r} spans multiple donors ({[don_levels[int(d)] for d in d_in_s]}); "
                "tissue sections must be strictly nested inside biological donors."
            )
    return list(don_levels), don_codes, list(sec_levels), sec_codes


def _select_niche_subset(
    domain_labels: Any,
    n_spots: int,
    target_domain: Any | None,
    reference_domain: Any | None,
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Select binary niche spots ``(col_idx, is_target, target_label, ref_label)``."""
    dom_levels, dom_codes = factor_ids(domain_labels, "domain_labels")
    if len(dom_codes) != n_spots:
        raise ValueError(f"domain_labels length ({len(dom_codes)}) must match N={n_spots} spots.")
    n_dom = len(dom_levels)
    if n_dom < 2:
        raise ValueError(f"domain_labels must contain at least 2 unique domains, got {n_dom}.")
    if target_domain is None and reference_domain is not None:
        raise ValueError("reference_domain requires target_domain to be specified.")

    def _find_code(label: Any, arg_name: str) -> int:
        key = id_key(label)
        for idx_lvl, lvl in enumerate(dom_levels):
            if id_key(lvl) == key:
                return idx_lvl
        raise ValueError(
            f"{arg_name}={label!r} not found in domain_labels (available: {list(dom_levels)})."
        )

    if target_domain is not None:
        t_code = _find_code(target_domain, "target_domain")
        target_label = dom_levels[t_code]
        if reference_domain is not None:
            r_code = _find_code(reference_domain, "reference_domain")
            if r_code == t_code:
                raise ValueError("target_domain and reference_domain must be distinct.")
            ref_label = dom_levels[r_code]
            col_idx = np.flatnonzero((dom_codes == t_code) | (dom_codes == r_code))
            is_target = dom_codes[col_idx] == t_code
        else:
            ref_label = "Rest"
            col_idx = np.arange(n_spots, dtype=np.int64)
            is_target = dom_codes == t_code
    else:
        raw_arr = np.asarray(domain_labels)
        if raw_arr.dtype == np.bool_:
            t_code = _find_code(True, "target_domain")
            r_code = 1 - t_code
        elif set(id_key(v) for v in dom_levels) == {id_key(0), id_key(1)}:
            t_code = _find_code(1, "target_domain")
            r_code = 1 - t_code
        else:
            if n_dom > 2:
                raise ValueError(
                    "More than 2 domains present in domain_labels; specify target_domain "
                    "(and optionally reference_domain)."
                )
            r_code, t_code = 0, 1
        target_label = dom_levels[t_code]
        ref_label = dom_levels[r_code]
        col_idx = np.arange(n_spots, dtype=np.int64)
        is_target = dom_codes == t_code

    return col_idx, is_target, target_label, ref_label


def run_spatial_gradient_cr2(
    counts: Any,
    coords: np.ndarray,
    *,
    donor_ids: Any | None = None,
    section_ids: Any | None = None,
    domain_labels: Any | None = None,
    target_domain: Any | None = None,
    reference_domain: Any | None = None,
    gradient_values: np.ndarray | None = None,
    basis_matrix: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    background_covariate: Any | None = None,
    gene_names: Sequence[str] | None = None,
    decay_scale: float | None = None,
    apply_tanh: bool = False,
    standardize_gradient: bool = False,
    registered_3d: bool = False,
    spline_df: int = 1,
    matern_max_rank: int = 128,
    matern_length_scale_mult: float = 4.0,
    spectral_band_width: int = 8,
    spectral_weighting: str = "matern",
    nystrom_threshold: int = 1500,
    nystrom_landmarks: int | None = None,
    r: int | None = None,
    conjunction_method: str = "bonferroni",
    alpha: float = 0.05,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Donor-replicated 2-D/3-D spatial niche-boundary / gradient test with Matérn spectral null.

    Implements QuickMAFFS v3.0 Spec 05 (``spline_df == 1``) and v4.0 Spec 07.1 (``spline_df >= 2``
    or general ``basis_matrix``):
      1. Computes rotation- and reflection-invariant signed Euclidean niche-boundary gradients
         ``t_lin = tanh(delta / L0)`` per section (when ``domain_labels`` is supplied), uses
         continuous ``gradient_values`` (e.g., cortical laminar depth), or uses a user-supplied
         ``(N, q)`` ``basis_matrix``.
      2. Forms zero-mean homoskedastic NB Pearson working residuals (eliminating Jensen's
         inequality library-size confounding) and absorbs section intercepts + spot covariates
         in the consistent whitened metric.
      3. Calibrates each donor's pooled gradient slope (or ``q``-df spline/basis quadratic form)
         against a section-nested (or registered 3-D donor-block) Matérn (nu=3/2) contrast-orthogonal
         spectral band variance with Welch-Satterthwaite degrees of freedom, strictly controlling
         Type I error under spatially autocorrelated tissue fields without slow spot permutations.
      4. Combines per-donor directional (``q == 1``) or unsigned (``q >= 2``) p-values via exact
         Benjamini-Heller ``r``-of-``P`` partial conjunction (with ``2r <= P`` bidirectional tie guard
         at ``q == 1``, BH & BY q-values) and emits a unified ``DonorEvidence`` tensor for Layer 2
         ``FeatureMathReceipt`` replay.
    """
    if isinstance(spline_df, (bool, np.bool_)) or not isinstance(spline_df, (int, np.integer)) or int(spline_df) < 1:
        raise ValueError(f"spline_df must be an integer >= 1, got {spline_df!r}.")

    if int(spline_df) > 1 or basis_matrix is not None:
        return run_spatial_multidf_spectral_cr2(
            counts,
            coords,
            donor_ids=donor_ids,
            section_ids=section_ids,
            domain_labels=domain_labels,
            target_domain=target_domain,
            reference_domain=reference_domain,
            gradient_values=gradient_values,
            basis_matrix=basis_matrix,
            covariates=covariates,
            size_factors=size_factors,
            background_covariate=background_covariate,
            gene_names=gene_names,
            decay_scale=decay_scale,
            apply_tanh=apply_tanh,
            standardize_gradient=standardize_gradient,
            registered_3d=registered_3d,
            spline_df=int(spline_df),
            matern_max_rank=matern_max_rank,
            matern_length_scale_mult=matern_length_scale_mult,
            spectral_band_width=spectral_band_width,
            spectral_weighting=spectral_weighting,
            nystrom_threshold=nystrom_threshold,
            nystrom_landmarks=nystrom_landmarks,
            r=r,
            conjunction_method=conjunction_method,
            alpha=alpha,
            chunk_size=chunk_size,
        )

    if spectral_weighting not in ("matern", "uniform"):
        raise ValueError(
            f"spectral_weighting must be 'matern' or 'uniform', got {spectral_weighting!r}."
        )
    if conjunction_method not in ("bonferroni", "simes", "fisher"):
        raise ValueError(
            f"conjunction_method must be 'bonferroni', 'simes', or 'fisher', got {conjunction_method!r}."
        )

    G, N_all, _ = _extract_counts_shape(counts)
    if N_all < 2:
        raise ValueError(f"run_spatial_gradient_cr2 requires at least 2 spots, got N={N_all}.")

    if _is_anndata_like(counts):
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]
        if isinstance(section_ids, str):
            section_ids = counts.obs[section_ids]
        if isinstance(domain_labels, str):
            domain_labels = counts.obs[domain_labels]
        if isinstance(gradient_values, str):
            gradient_values = np.asarray(counts.obs[gradient_values], dtype=np.float64)
        if gene_names is None and hasattr(counts.var, "index"):
            gene_names = [str(g) for g in counts.var.index]

    coords_all = _validate_coords(coords, N_all, allow_3d=True)
    if registered_3d and coords_all.shape[1] != 3:
        raise ValueError(
            f"registered_3d=True requires 3-D coords of shape (N, 3), got {coords_all.shape}."
        )

    if gene_names is not None:
        feature_ids = tuple(str(g) for g in gene_names)
        if len(feature_ids) != G:
            raise ValueError(f"gene_names length ({len(feature_ids)}) must match G={G}.")
    else:
        feature_ids = tuple(f"gene_{g}" for g in range(G))

    # Determine contrast type and spot subset
    contrast_kind: str
    target_label: Any = None
    ref_label: Any = None
    is_target_sub: np.ndarray | None = None
    grad_sub: np.ndarray | None = None

    if gradient_values is not None:
        if target_domain is not None or reference_domain is not None:
            raise ValueError("Cannot specify both gradient_values and target_domain/reference_domain.")
        gv = np.asarray(gradient_values, dtype=np.float64).reshape(-1)
        if gv.shape != (N_all,):
            raise ValueError(f"gradient_values length ({gv.shape[0]}) must match N={N_all}.")
        if not np.all(np.isfinite(gv)):
            raise ValueError("gradient_values must contain only finite numeric values.")
        if not (float(np.max(gv)) > float(np.min(gv))):
            raise ValueError("gradient_values must not be constant.")
        col_idx = np.arange(N_all, dtype=np.int64)
        grad_sub = gv
        contrast_kind = "continuous_gradient"
    elif domain_labels is not None:
        col_idx, is_target_sub, target_label, ref_label = _select_niche_subset(
            domain_labels, N_all, target_domain, reference_domain
        )
        contrast_kind = "niche_boundary"
    else:
        raise ValueError("Provide either domain_labels (niche boundary) or gradient_values.")

    N = int(col_idx.size)
    coords_sub = coords_all[col_idx]
    Z_cov = _coerce_covariates(covariates, N_all, col_idx=col_idx)
    bg_sub = _coerce_background_covariate(
        background_covariate, N_all, col_idx=col_idx, counts=counts
    )

    # Preserve cohort-level donor count P_cohort for default r before pairwise niche filtering
    p_cohort = 1
    if donor_ids is not None:
        coh_levels, _ = factor_ids(donor_ids, "donor_ids")
        p_cohort = len(coh_levels)
    elif section_ids is not None:
        coh_levels, _ = factor_ids(section_ids, "section_ids")
        p_cohort = len(coh_levels)

    don_in = None if donor_ids is None else np.asarray(donor_ids)[col_idx]
    sec_in = None if section_ids is None else np.asarray(section_ids)[col_idx]
    donor_levels, don_codes, section_levels, sec_codes = _resolve_donor_section_hierarchy(
        N, don_in, sec_in
    )
    P = len(donor_levels)
    r_eff = (
        r
        if r is not None
        else (min(P, max(2, math.ceil((2 * p_cohort) / 3.0))) if p_cohort >= 2 else 1)
    )
    if r is None and p_cohort > P and max(2, math.ceil((2 * p_cohort) / 3.0)) > P:
        r_eff = max(2, math.ceil((2 * p_cohort) / 3.0))

    # Extract CSR buffers on subset (zero full dense copy)
    indptr, indices, data, G_csr, N_csr, _ = _as_csr_buffers(counts, col_idx=col_idx)
    assert G_csr == G and N_csr == N
    valid_gene_rows = _valid_csr_rows_strict(indptr, data, G)

    # Label-blind spot size factors (excluding invalid/NaN gene rows so valid genes are never contaminated!)
    if size_factors is not None:
        sf_all = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_all.shape != (N_all,) or not np.all(np.isfinite(sf_all)) or np.any(sf_all <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N_all}.")
        sf_sub = sf_all[col_idx].copy()
    else:
        lib = _csr_col_sums(indptr, indices, data, G, N, valid_rows=valid_gene_rows)
        pos_lib = lib[lib > 0.0]
        med_lib = float(np.median(pos_lib)) if pos_lib.size > 0 else 1.0
        sf_sub = np.maximum(lib, 1.0) / max(med_lib, 1.0)

    # Define spatial blocks: one per section (2D) or one joint 3D block per donor (registered_3d=True)
    block_defs: list[tuple[int, str, np.ndarray]] = []
    if registered_3d:
        for d_idx, d_lvl in enumerate(donor_levels):
            idx_b = np.flatnonzero(don_codes == d_idx)
            block_defs.append((d_idx, f"donor3d:{d_lvl}", idx_b))
    else:
        for s_idx, s_lvl in enumerate(section_levels):
            idx_b = np.flatnonzero(sec_codes == s_idx)
            d_idx = int(don_codes[idx_b[0]])
            block_defs.append((d_idx, str(s_lvl), idx_b))

    n_blocks = len(block_defs)
    block_of_col = np.full(N, -1, dtype=np.int64)
    local_col_of_col = np.zeros(N, dtype=np.int64)
    for b_idx, (_, _, idx_b) in enumerate(block_defs):
        block_of_col[idx_b] = b_idx
        local_col_of_col[idx_b] = np.arange(idx_b.size, dtype=np.int64)

    # Single O(nnz) vectorized CSR split across all blocks
    block_csrs = _split_csr_columns_by_block(
        indptr, indices, data, G, block_of_col, local_col_of_col, n_blocks
    )

    # Per-donor accumulators across active blocks
    donor_sec_thetas: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_vars: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_dws: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_weights: list[list[float]] = [[] for _ in range(P)]
    donor_n_obs = np.zeros(P, dtype=np.int64)
    block_diagnostics: dict[str, dict[str, Any]] = {}
    t_lin_full = np.full(N, np.nan, dtype=np.float64)
    signed_dist_full = np.full(N, np.nan, dtype=np.float64)

    for b_idx, (d_idx, b_name, idx_b) in enumerate(block_defs):
        N_m = int(idx_b.size)
        c_m = coords_sub[idx_b]
        sf_m = sf_sub[idx_b].copy()
        sf_mean = float(np.mean(sf_m))
        if sf_mean > 0.0:
            sf_m /= sf_mean
        sf_sum = float(np.sum(sf_m))
        bg_m: np.ndarray | None = None
        if bg_sub is not None:
            bg_m = bg_sub[idx_b].copy()
            bg_mean = float(np.mean(bg_m))
            if bg_mean > 0.0:
                bg_m /= bg_mean

        # Construct nuisance basis Q0_m (intercept + intra-donor section FE in 3D + covariates)
        nuis_cols: list[np.ndarray] = [np.ones((N_m, 1), dtype=np.float64)]
        if registered_3d:
            sec_m = sec_codes[idx_b]
            uniq_sm = np.unique(sec_m)
            if uniq_sm.size >= 2:
                sdum = np.zeros((N_m, uniq_sm.size - 1), dtype=np.float64)
                for j_s, sv in enumerate(uniq_sm[1:]):
                    sdum[:, j_s] = (sec_m == sv).astype(np.float64)
                nuis_cols.append(sdum)
        if Z_cov is not None:
            nuis_cols.append(Z_cov[idx_b])
        Q0_m = _orthonormal_basis_cols(np.hstack(nuis_cols))
        rank_q0 = Q0_m.shape[1]

        # Enforce Carbon Spec 05.3 minimum spot guard aligned with spectral_band_width
        min_resid_q1 = max(24, 2 * max(int(spectral_band_width), 2) + 6)
        resid_spots = N_m - rank_q0
        if resid_spots < min_resid_q1:
            warnings.warn(
                f"Block {b_name!r} has only {resid_spots} residual spots (< {min_resid_q1} required for "
                "contrast-orthogonal Matérn spectral bands); skipping block.",
                UserWarning,
                stacklevel=2,
            )
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "reason": "insufficient_residual_spots",
            }
            continue

        # Construct physical contrast vector t_m
        pitch_b: float | None = None
        if contrast_kind == "niche_boundary":
            assert is_target_sub is not None
            it_m = is_target_sub[idx_b]
            n_t_m = int(np.sum(it_m))
            n_r_m = N_m - n_t_m
            if n_t_m < 2 or n_r_m < 2:
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "missing_niche_arm",
                }
                continue
            sd_info = compute_signed_boundary_distance(c_m, it_m, decay_scale=decay_scale)
            t_m = sd_info["t_lin"]
            t_lin_full[idx_b] = t_m
            signed_dist_full[idx_b] = sd_info["signed_distance"]
            L0_b = sd_info["decay_scale"]
            pitch_b = float(sd_info["spot_pitch"])
        else:
            assert grad_sub is not None
            g_m = grad_sub[idx_b].astype(np.float64, copy=True)
            if apply_tanh:
                g_c = g_m - float(np.median(g_m))
                sc_g = (
                    float(decay_scale)
                    if decay_scale is not None
                    else max(float(np.std(g_c)), 1e-12)
                )
                t_m = np.tanh(g_c / max(sc_g, 1e-12))
                L0_b = sc_g
            elif standardize_gradient:
                sd_g = float(np.std(g_m))
                t_m = (g_m - float(np.mean(g_m))) / sd_g if sd_g > 1e-12 else np.zeros(N_m)
                L0_b = sd_g
            else:
                t_m = g_m
                L0_b = float(np.std(g_m))
            t_lin_full[idx_b] = t_m

        # Orthogonalize contrast against Q0_m (center first so constant shifts like 1e10 + x do not mask variation)
        t_c = t_m - float(np.mean(t_m))
        t_tilde = t_c - Q0_m @ (Q0_m.T @ t_c)
        norm_t = float(np.linalg.norm(t_tilde))
        norm_tc = float(np.linalg.norm(t_c))
        if norm_tc <= 1e-12 or norm_t <= 1e-8 * max(1.0, norm_tc):
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "reason": "contrast_collinear_with_nuisance",
            }
            continue
        u_t = t_tilde / norm_t

        # Build Matérn (nu=3/2) spectral eigenbasis once per block
        basis_info = build_matern32_spectral_basis(
            c_m,
            Q0_m,
            max_rank=matern_max_rank,
            length_scale_mult=matern_length_scale_mult,
            spot_pitch=pitch_b,
            nystrom_threshold=nystrom_threshold,
            nystrom_landmarks=nystrom_landmarks,
            return_factor=(spectral_weighting == "matern"),
        )
        U_m = basis_info["U"]
        lam_m = basis_info["eigenvalues"]

        # Spec 08.1 (S1): Exact tiled full-kernel complement Rayleigh energy & trace for q=1
        comp_info_1: dict[str, Any] | None = None
        if spectral_weighting == "matern":
            comp_info_1 = _compute_matern_full_kernel_complement(
                c_m,
                basis_info["length_scale"],
                Q0_m,
                U_m,
                lam_m,
                u_t[:, None],
                used_nystrom=bool(basis_info["used_nystrom"]),
                K_exact=basis_info.get("K_exact"),
            )

        # Optional spline_df > 1 orthogonal shape basis (diagnostic energy share)
        Q_shape: np.ndarray | None = None
        if int(spline_df) > 1:
            try:
                B_sp = spline_basis(t_m, df=int(spline_df))
                nuis_plus_t = np.column_stack([Q0_m, u_t])
                B_perp = B_sp - nuis_plus_t @ (nuis_plus_t.T @ B_sp)
                Q_sh = _orthonormal_basis_cols(B_perp)
                if Q_sh.shape[1] > 0:
                    Q_shape = Q_sh
            except ValueError:
                Q_shape = None

        # Chunked zero-mean homoskedastic NB Pearson working residuals -> spectral stats
        indptr_b, indices_b, data_b = block_csrs[b_idx]
        th_m = np.zeros(G, dtype=np.float64)
        v_m = np.zeros(G, dtype=np.float64)
        dws_m = np.zeros(G, dtype=np.float64)
        shape_r2_m = np.zeros(G, dtype=np.float64) if Q_shape is not None else None

        for g0 in range(0, G, chunk_size):
            g1 = min(G, g0 + chunk_size)
            Yb = _csr_row_block_dense(indptr_b, indices_b, data_b, g0, g1, N_m)
            val_b = valid_gene_rows[g0:g1] & np.all(np.isfinite(Yb) & (Yb >= 0.0), axis=1)
            Yb_safe = np.where(val_b[:, None], Yb, 0.0)
            mu_b, pos_g = _fit_null_mean_with_background(
                Yb_safe, val_b, sf_m, bg_m, sf_sum=sf_sum
            )
            diff_b = Yb_safe - mu_b
            # Method-of-moments NB dispersion (strictly label-blind under null)
            num_phi = np.mean(diff_b * diff_b - mu_b, axis=1)
            den_phi = np.maximum(np.mean(mu_b * mu_b, axis=1), 1e-12)
            phi_b = np.clip(num_phi / den_phi, 0.0, 100.0)
            var_b = np.maximum(mu_b * (1.0 + phi_b[:, None] * mu_b), 1e-12)
            Z_b = np.where(pos_g[:, None], diff_b / np.sqrt(var_b), 0.0)
            # Gene-level scalar factor placing theta_m on exact physical log2-FC/unit scale
            b_mean = np.maximum(np.mean(mu_b / (1.0 + phi_b[:, None] * mu_b), axis=1), 1e-12)
            scale_b = np.where(pos_g, _INV_LN2 / np.sqrt(b_mean), 0.0)
            R_b = Z_b * scale_b[:, None]
            R_b -= (R_b @ Q0_m) @ Q0_m.T

            t_c, v_c, dw_c = compute_matern_spectral_variance(
                R_b,
                u_t,
                norm_t,
                U_m,
                lam_m,
                rank_q0,
                band_width=spectral_band_width,
                spectral_weighting=spectral_weighting,
                C_perp=None if comp_info_1 is None else float(comp_info_1["C_perp"][0, 0]),
                tr_perp=None if comp_info_1 is None else float(comp_info_1["tr_perp"]),
                C_tot=None if comp_info_1 is None else float(comp_info_1["C_tot"][0, 0]),
                tr_K_tilde=None if comp_info_1 is None else float(comp_info_1["tr_K_tilde"]),
                delta_nys_plus=0.0 if comp_info_1 is None else float(comp_info_1["Delta_nys_plus"][0, 0]),
                f_satt_res=None if comp_info_1 is None else float(comp_info_1["f_satt_res"]),
                f_satt_perp=None if comp_info_1 is None else float(comp_info_1["f_satt_perp"]),
            )
            th_m[g0:g1] = np.where(val_b, t_c, np.nan)
            v_m[g0:g1] = np.where(val_b, v_c, np.nan)
            dws_m[g0:g1] = np.where(val_b, dw_c, np.nan)
            if Q_shape is not None and shape_r2_m is not None:
                rn2 = np.sum(R_b * R_b, axis=1)
                sp2 = np.sum((R_b @ Q_shape) ** 2, axis=1)
                shape_r2_m[g0:g1] = np.where(rn2 > 1e-24, sp2 / np.maximum(rn2, 1e-24), 0.0)

        donor_sec_thetas[d_idx].append(th_m)
        donor_sec_vars[d_idx].append(v_m)
        donor_sec_dws[d_idx].append(dws_m)
        donor_sec_weights[d_idx].append(norm_t * norm_t)
        donor_n_obs[d_idx] += N_m

        block_diagnostics[b_name] = {
            "donor": str(donor_levels[d_idx]),
            "n_spots": N_m,
            "active": True,
            "norm_t": float(norm_t),
            "spot_pitch": float(basis_info["spot_pitch"]),
            "matern_length_scale": float(basis_info["length_scale"]),
            "spectral_rank": int(basis_info["rank"]),
            "used_nystrom": bool(basis_info["used_nystrom"]),
            "rho_perp_exact": (
                float(comp_info_1["rho_perp_exact"]) if comp_info_1 is not None else 1.0
            ),
            "decay_scale": float(L0_b),
            "median_nonlinear_shape_r2": (
                float(np.median(shape_r2_m)) if shape_r2_m is not None else 0.0
            ),
        }

    # Consistent whitened within-donor pooling (Spec 05.2.1 & 05.2.2)
    theta_d = np.full((P, G), np.nan, dtype=np.float64)
    se_d = np.full((P, G), np.nan, dtype=np.float64)
    var_d = np.full((P, G), np.nan, dtype=np.float64)
    nu_d = np.full((P, G), np.nan, dtype=np.float64)
    t_d = np.full((P, G), np.nan, dtype=np.float64)
    p_pos_d = np.full((P, G), np.nan, dtype=np.float64)
    p_neg_d = np.full((P, G), np.nan, dtype=np.float64)
    p_two_d = np.full((P, G), np.nan, dtype=np.float64)

    for d_idx in range(P):
        if not donor_sec_thetas[d_idx]:
            continue
        w_raw = np.asarray(donor_sec_weights[d_idx], dtype=np.float64)
        w_norm = w_raw / float(np.sum(w_raw))

        th_tot = np.zeros(G, dtype=np.float64)
        v_tot = np.zeros(G, dtype=np.float64)
        dws_tot = np.zeros(G, dtype=np.float64)
        for w_m, t_m_arr, v_m_arr, dws_m_arr in zip(
            w_norm,
            donor_sec_thetas[d_idx],
            donor_sec_vars[d_idx],
            donor_sec_dws[d_idx],
        ):
            th_tot += w_m * t_m_arr
            v_tot += (w_m * w_m) * v_m_arr
            dws_tot += (w_m ** 4) * dws_m_arr

        # Scale-invariant Welch-Satterthwaite check (immune to gradient unit rescaling!)
        pos_v = valid_gene_rows & np.isfinite(v_tot) & (v_tot > 0.0) & np.isfinite(dws_tot) & (dws_tot > 0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            se_tot = np.where(pos_v, np.sqrt(np.where(pos_v, v_tot, 1.0)), np.nan)
            sq_dws = np.sqrt(np.where(pos_v, dws_tot, 1.0))
            nu_raw = (np.where(pos_v, v_tot, 0.0) / sq_dws) ** 2
            nu_tot = np.where(pos_v & np.isfinite(nu_raw), np.maximum(nu_raw, 1.0), 1.0)
            t_st = np.where(pos_v, th_tot / np.where(pos_v, se_tot, 1.0), np.where(valid_gene_rows, 0.0, np.nan))
        p2 = np.where(
            pos_v,
            np.asarray(t_sf_two_sided(np.abs(np.where(pos_v, t_st, 0.0)), nu_tot), dtype=np.float64),
            np.where(valid_gene_rows, 1.0, np.nan),
        )
        half_p = 0.5 * np.clip(np.where(np.isfinite(p2), p2, 1.0), 0.0, 1.0)
        pp = np.where(
            pos_v,
            np.where(t_st > 0.0, half_p, np.where(t_st < 0.0, 1.0 - half_p, 0.5)),
            np.where(valid_gene_rows, 1.0, np.nan),
        )
        pn = np.where(
            pos_v,
            np.where(t_st < 0.0, half_p, np.where(t_st > 0.0, 1.0 - half_p, 0.5)),
            np.where(valid_gene_rows, 1.0, np.nan),
        )

        theta_d[d_idx] = np.where(pos_v, th_tot, np.where(valid_gene_rows, 0.0, np.nan))
        var_d[d_idx] = np.where(pos_v, v_tot, np.nan)
        se_d[d_idx] = se_tot
        nu_d[d_idx] = np.where(valid_gene_rows, nu_tot, np.nan)
        t_d[d_idx] = t_st
        p_two_d[d_idx] = p2
        p_pos_d[d_idx] = pp
        p_neg_d[d_idx] = pn

    # Directional Benjamini-Heller partial conjunction across biological donors
    # If cohort had P_cohort > P donors and default r_eff > P, no gene can replicate in r_eff donors
    if r_eff > P:
        nan_g = np.full(G, np.nan, dtype=np.float64)
        pc = {
            "p_pc": nan_g.copy(),
            "p_pc_dir": nan_g.copy(),
            "p_pc_pos": nan_g.copy(),
            "p_pc_neg": nan_g.copy(),
            "p_pc_unsigned": nan_g.copy(),
            "q_pc_bh": nan_g.copy(),
            "q_pc_by": nan_g.copy(),
            "direction": np.zeros(G, dtype=np.int8),
            "bidirectional_heterogeneous": np.zeros(G, dtype=bool),
            "n_donors_active": np.sum(np.isfinite(p_pos_d) & np.isfinite(p_neg_d), axis=0).astype(np.int64),
            "testable": np.zeros(G, dtype=bool),
            "r": int(r_eff),
            "P": int(p_cohort),
            "method": conjunction_method,
            "directional": True,
            "alpha": float(alpha),
        }
    else:
        pc = partial_conjunction_donors(
            p_donors=p_two_d,
            p_pos=p_pos_d,
            p_neg=p_neg_d,
            r=r_eff,
            method=conjunction_method,
            alpha=alpha,
        )

    # Pooled inverse-variance effect & unified DonorEvidence ledger
    prec_d = np.where(np.isfinite(var_d) & (var_d > 1e-30), 1.0 / np.maximum(var_d, 1e-30), 0.0)
    prec_sum = np.sum(prec_d, axis=0)
    has_prec = prec_sum > 0.0
    h_d = np.where(has_prec[None, :], prec_d / np.maximum(prec_sum[None, :], 1e-30), 0.0)
    theta_clean = np.where(np.isfinite(theta_d), theta_d, 0.0)
    slope_pooled = np.where(has_prec, np.sum(h_d * theta_clean, axis=0), np.nan)
    se_pooled = np.where(has_prec, 1.0 / np.sqrt(np.maximum(prec_sum, 1e-30)), np.nan)
    orth_scores = h_d * theta_clean  # exact additive ledger: sum_d orth_scores[d, g] == slope_pooled[g]

    donor_evidence = DonorEvidence(
        donor_ids=tuple(str(d) for d in donor_levels),
        orth_scores=orth_scores,
        feature_ids=feature_ids,
        n_obs=donor_n_obs,
        beta_d=theta_d,
        precision_d=prec_d,
        design_type="cr2",
        modality="spatial",
        metadata={
            "contrast_kind": contrast_kind,
            "target_domain": None if target_label is None else str(target_label),
            "reference_domain": None if ref_label is None else str(ref_label),
            "r": int(pc["r"]),
            "P": int(P),
            "conjunction_method": conjunction_method,
            "spectral_weighting": spectral_weighting,
            "registered_3d": bool(registered_3d),
            "p_donor_two": p_two_d,
            "p_donor_pos": p_pos_d,
            "p_donor_neg": p_neg_d,
            "df_donor": nu_d,
            "p_pc_dir": pc["p_pc_dir"],
            "p_pc_pos": pc["p_pc_pos"],
            "p_pc_neg": pc["p_pc_neg"],
            "q_pc_bh": pc["q_pc_bh"],
            "q_pc_by": pc["q_pc_by"],
            "direction": pc["direction"],
        },
    )

    # Vectorized donor-level global signed-score test across biological donors
    # (tests global donor-symmetric mean effect; complements r-of-P partial conjunction).
    # Uses exact C++ 2^(P-1) sign-flip enumeration for P <= 16 and safeguarded SPA for P > 16.
    p_donor_spa = np.full(G, np.nan, dtype=np.float64)
    donor_signflip_method = "none"
    if P >= 2:
        n_fin_d = np.sum(np.isfinite(theta_d) & (prec_d > 0.0), axis=0)
        if P <= 16:
            sf_res = exact_signflip_cr2(donor_evidence)
            p_raw = np.asarray(sf_res["p_exact"], dtype=np.float64).reshape(-1)
            ok_sf = has_prec & (n_fin_d >= 2) & np.isfinite(p_raw)
            donor_signflip_method = "exact"
        else:
            sf_res = spa_signflip_cr2(donor_evidence)
            p_raw = np.asarray(sf_res["p_spa"], dtype=np.float64).reshape(-1)
            conv_sf = np.asarray(sf_res.get("converged", np.ones(G, dtype=bool)), dtype=bool).reshape(-1)
            ok_sf = has_prec & (n_fin_d >= 2) & conv_sf & np.isfinite(p_raw)
            donor_signflip_method = "spa"
        p_donor_spa = np.where(ok_sf, np.clip(p_raw, 0.0, 1.0), np.nan)
    q_donor_spa_bh = bh_adjust(p_donor_spa)
    q_donor_spa_by = _by_adjust(p_donor_spa)

    return {
        "mode": "gradient",
        "contrast_kind": contrast_kind,
        "target_domain": target_label,
        "reference_domain": ref_label,
        "gene_names": list(feature_ids),
        "donor_ids": [str(d) for d in donor_levels],
        "n_donors": int(P),
        "n_donors_cohort": int(p_cohort),
        "n_sections": int(len(section_levels)),
        "n_spots_used": int(N),
        "slope_log2": slope_pooled,
        "se_pooled_log2": se_pooled,
        "donor_slope_log2": theta_d,
        "donor_se_log2": se_d,
        "donor_df_spectral": nu_d,
        "donor_t_stat": t_d,
        "donor_p_two": p_two_d,
        "donor_p_pos": p_pos_d,
        "donor_p_neg": p_neg_d,
        "p_spatial": pc["p_pc_dir"],
        "q_spatial": pc["q_pc_bh"],
        "p_pc_dir": pc["p_pc_dir"],
        "p_pc_pos": pc["p_pc_pos"],
        "p_pc_neg": pc["p_pc_neg"],
        "p_pc_unsigned": pc["p_pc_unsigned"],
        "q_pc_bh": pc["q_pc_bh"],
        "q_pc_by": pc["q_pc_by"],
        "p_donor_spa": p_donor_spa,
        "q_donor_spa_bh": q_donor_spa_bh,
        "q_donor_spa_by": q_donor_spa_by,
        "p_donor_signflip": p_donor_spa,
        "q_donor_signflip_bh": q_donor_spa_bh,
        "q_donor_signflip_by": q_donor_spa_by,
        "donor_signflip_method": donor_signflip_method,
        "direction": pc["direction"],
        "bidirectional_heterogeneous": pc["bidirectional_heterogeneous"],
        "n_donors_active": pc["n_donors_active"],
        "testable": pc["testable"],
        "r": int(pc["r"]),
        "conjunction_method": conjunction_method,
        "spectral_weighting": spectral_weighting,
        "registered_3d": bool(registered_3d),
        "t_lin": t_lin_full,
        "signed_distance": signed_dist_full if contrast_kind == "niche_boundary" else None,
        "block_diagnostics": block_diagnostics,
        "donor_evidence": donor_evidence,
    }


def run_spatial_multidf_spectral_cr2(
    counts: Any,
    coords: np.ndarray,
    *,
    donor_ids: Any | None = None,
    section_ids: Any | None = None,
    domain_labels: Any | None = None,
    target_domain: Any | None = None,
    reference_domain: Any | None = None,
    gradient_values: np.ndarray | None = None,
    basis_matrix: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    background_covariate: Any | None = None,
    gene_names: Sequence[str] | None = None,
    decay_scale: float | None = None,
    apply_tanh: bool = False,
    standardize_gradient: bool = False,
    registered_3d: bool = False,
    spline_df: int = 3,
    matern_max_rank: int = 128,
    matern_length_scale_mult: float = 4.0,
    spectral_band_width: int = 8,
    spectral_weighting: str = "matern",
    nystrom_threshold: int = 1500,
    nystrom_landmarks: int | None = None,
    r: int | None = None,
    conjunction_method: str = "bonferroni",
    alpha: float = 0.05,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Spec 07.1 multi-df (``q >= 1``) contrast-orthogonal Matern spectral F-test + donor partial conjunction.

    Supports non-monotonic laminar or interface profiles (e.g., Layer 4 ``RORB`` across Layers 1..6)
    with exact ``0.0`` H1 variance leakage, folded complement Matern Rayleigh covariance, multi-section
    GL(q)-invariant donor Gram pooling, inverse-trace matrix Welch-Satterthwaite denominator df,
    unsigned Benjamini-Heller ``r``-of-``P`` partial conjunction, and outcome-blind GL(q)-invariant
    ``DonorEvidence`` / Layer 2 ``FeatureMathReceipt`` replay.
    """
    if spectral_weighting not in ("matern", "uniform"):
        raise ValueError(
            f"spectral_weighting must be 'matern' or 'uniform', got {spectral_weighting!r}."
        )
    if conjunction_method not in ("bonferroni", "simes", "fisher"):
        raise ValueError(
            f"conjunction_method must be 'bonferroni', 'simes', or 'fisher', got {conjunction_method!r}."
        )
    if isinstance(spline_df, (bool, np.bool_)) or not isinstance(spline_df, (int, np.integer)) or int(spline_df) < 1:
        raise ValueError(f"spline_df must be an integer >= 1, got {spline_df!r}.")

    G, N_all, _ = _extract_counts_shape(counts)
    if N_all < 2:
        raise ValueError(f"run_spatial_multidf_spectral_cr2 requires at least 2 spots, got N={N_all}.")

    if _is_anndata_like(counts):
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]
        if isinstance(section_ids, str):
            section_ids = counts.obs[section_ids]
        if isinstance(domain_labels, str):
            domain_labels = counts.obs[domain_labels]
        if isinstance(gradient_values, str):
            gradient_values = np.asarray(counts.obs[gradient_values], dtype=np.float64)
        if gene_names is None and hasattr(counts.var, "index"):
            gene_names = [str(g) for g in counts.var.index]

    coords_all = _validate_coords(coords, N_all, allow_3d=True)
    if registered_3d and coords_all.shape[1] != 3:
        raise ValueError(
            f"registered_3d=True requires 3-D coords of shape (N, 3), got {coords_all.shape}."
        )

    if gene_names is not None:
        feature_ids = tuple(str(g) for g in gene_names)
        if len(feature_ids) != G:
            raise ValueError(f"gene_names length ({len(feature_ids)}) must match G={G}.")
    else:
        feature_ids = tuple(f"gene_{g}" for g in range(G))

    contrast_kind: str
    target_label: Any = None
    ref_label: Any = None
    is_target_sub: np.ndarray | None = None
    grad_sub: np.ndarray | None = None
    T_user_sub: np.ndarray | None = None

    if basis_matrix is not None:
        if gradient_values is not None or domain_labels is not None:
            raise ValueError("Cannot specify basis_matrix together with gradient_values or domain_labels.")
        T_arr = np.asarray(basis_matrix, dtype=np.float64)
        if T_arr.ndim == 1:
            T_arr = T_arr.reshape(-1, 1)
        elif T_arr.ndim != 2:
            raise ValueError(f"basis_matrix must be 1-D or 2-D, got shape {T_arr.shape}.")
        if T_arr.shape[0] != N_all or T_arr.shape[1] < 1:
            raise ValueError(f"basis_matrix must have shape ({N_all}, q) with q >= 1, got {T_arr.shape}.")
        if not np.all(np.isfinite(T_arr)):
            raise ValueError("basis_matrix must contain only finite numeric values.")
        col_idx = np.arange(N_all, dtype=np.int64)
        T_user_sub = T_arr
        q = int(T_arr.shape[1])
        contrast_kind = "general_basis"
    elif gradient_values is not None:
        if target_domain is not None or reference_domain is not None:
            raise ValueError("Cannot specify both gradient_values and target_domain/reference_domain.")
        gv = np.asarray(gradient_values, dtype=np.float64).reshape(-1)
        if gv.shape != (N_all,):
            raise ValueError(f"gradient_values length ({gv.shape[0]}) must match N={N_all}.")
        if not np.all(np.isfinite(gv)):
            raise ValueError("gradient_values must contain only finite numeric values.")
        if not (float(np.max(gv)) > float(np.min(gv))):
            raise ValueError("gradient_values must not be constant.")
        col_idx = np.arange(N_all, dtype=np.int64)
        grad_sub = gv
        q = int(spline_df)
        contrast_kind = "continuous_gradient"
    elif domain_labels is not None:
        col_idx, is_target_sub, target_label, ref_label = _select_niche_subset(
            domain_labels, N_all, target_domain, reference_domain
        )
        q = int(spline_df)
        contrast_kind = "niche_boundary"
    else:
        raise ValueError("Provide basis_matrix, domain_labels (niche boundary), or gradient_values.")

    N = int(col_idx.size)
    coords_sub = coords_all[col_idx]
    Z_cov = _coerce_covariates(covariates, N_all, col_idx=col_idx)
    bg_sub = _coerce_background_covariate(
        background_covariate, N_all, col_idx=col_idx, counts=counts
    )

    p_cohort = 1
    if donor_ids is not None:
        coh_levels, _ = factor_ids(donor_ids, "donor_ids")
        p_cohort = len(coh_levels)
    elif section_ids is not None:
        coh_levels, _ = factor_ids(section_ids, "section_ids")
        p_cohort = len(coh_levels)

    don_in = None if donor_ids is None else np.asarray(donor_ids)[col_idx]
    sec_in = None if section_ids is None else np.asarray(section_ids)[col_idx]
    donor_levels, don_codes, section_levels, sec_codes = _resolve_donor_section_hierarchy(
        N, don_in, sec_in
    )
    P = len(donor_levels)
    r_eff = (
        r
        if r is not None
        else (min(P, max(2, math.ceil((2 * p_cohort) / 3.0))) if p_cohort >= 2 else 1)
    )
    if r is None and p_cohort > P and max(2, math.ceil((2 * p_cohort) / 3.0)) > P:
        r_eff = max(2, math.ceil((2 * p_cohort) / 3.0))

    indptr, indices, data, G_csr, N_csr, _ = _as_csr_buffers(counts, col_idx=col_idx)
    assert G_csr == G and N_csr == N
    valid_gene_rows = _valid_csr_rows_strict(indptr, data, G)

    if size_factors is not None:
        sf_all = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_all.shape != (N_all,) or not np.all(np.isfinite(sf_all)) or np.any(sf_all <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N_all}.")
        sf_sub = sf_all[col_idx].copy()
    else:
        lib = _csr_col_sums(indptr, indices, data, G, N, valid_rows=valid_gene_rows)
        pos_lib = lib[lib > 0.0]
        med_lib = float(np.median(pos_lib)) if pos_lib.size > 0 else 1.0
        sf_sub = np.maximum(lib, 1.0) / max(med_lib, 1.0)

    # Spatial blocks: one per section (2D) or one joint 3D block per donor
    block_defs: list[tuple[int, str, np.ndarray]] = []
    if registered_3d:
        for d_idx, d_lvl in enumerate(donor_levels):
            idx_b = np.flatnonzero(don_codes == d_idx)
            block_defs.append((d_idx, f"donor3d:{d_lvl}", idx_b))
    else:
        for s_idx, s_lvl in enumerate(section_levels):
            idx_b = np.flatnonzero(sec_codes == s_idx)
            d_idx = int(don_codes[idx_b[0]])
            block_defs.append((d_idx, str(s_lvl), idx_b))

    n_blocks = len(block_defs)
    block_of_col = np.full(N, -1, dtype=np.int64)
    local_col_of_col = np.zeros(N, dtype=np.int64)
    for b_idx, (_, _, idx_b) in enumerate(block_defs):
        block_of_col[idx_b] = b_idx
        local_col_of_col[idx_b] = np.arange(idx_b.size, dtype=np.int64)

    block_csrs = _split_csr_columns_by_block(
        indptr, indices, data, G, block_of_col, local_col_of_col, n_blocks
    )

    bw_eff = max(int(spectral_band_width), 2) if q == 1 else max(int(spectral_band_width), 2 * q + 5)
    n_resid_min = max(24, 2 * bw_eff + q + 5)
    min_comp_df = q + 5

    # Pre-pass 1: compute 1D coordinates t_m per block so serial sections of donor d share identical knots!
    t_lin_full = np.full(N, np.nan, dtype=np.float64)
    signed_dist_full = np.full(N, np.nan, dtype=np.float64)
    block_t1d: list[np.ndarray | None] = [None] * n_blocks
    block_L0: list[float] = [float("nan")] * n_blocks
    block_pitch: list[float | None] = [None] * n_blocks
    block_skip_reason: list[str | None] = [None] * n_blocks

    for b_idx, (d_idx, b_name, idx_b) in enumerate(block_defs):
        N_m = int(idx_b.size)
        if contrast_kind == "niche_boundary":
            assert is_target_sub is not None
            it_m = is_target_sub[idx_b]
            if int(np.sum(it_m)) < 2 or (N_m - int(np.sum(it_m))) < 2:
                block_skip_reason[b_idx] = "missing_niche_arm"
                continue
            sd_info = compute_signed_boundary_distance(coords_sub[idx_b], it_m, decay_scale=decay_scale)
            block_t1d[b_idx] = sd_info["t_lin"]
            t_lin_full[idx_b] = sd_info["t_lin"]
            signed_dist_full[idx_b] = sd_info["signed_distance"]
            block_L0[b_idx] = sd_info["decay_scale"]
            block_pitch[b_idx] = float(sd_info["spot_pitch"])
        elif contrast_kind == "continuous_gradient":
            assert grad_sub is not None
            g_m = grad_sub[idx_b].astype(np.float64, copy=True)
            if apply_tanh:
                g_c = g_m - float(np.median(g_m))
                sc_g = float(decay_scale) if decay_scale is not None else max(float(np.std(g_c)), 1e-12)
                t_m = np.tanh(g_c / max(sc_g, 1e-12))
                L0_b = sc_g
            elif standardize_gradient:
                sd_g = float(np.std(g_m))
                t_m = (g_m - float(np.mean(g_m))) / sd_g if sd_g > 1e-12 else np.zeros(N_m)
                L0_b = sd_g
            else:
                t_m = g_m
                L0_b = float(np.std(g_m))
            block_t1d[b_idx] = t_m
            t_lin_full[idx_b] = t_m
            block_L0[b_idx] = L0_b

    # Donor-pooled knot vectors for q >= 2 spline basis (Spec 07.1.2 multi-section knot alignment rule)
    donor_knots: dict[int, tuple[np.ndarray, int, float, float]] = {}
    if q >= 2 and contrast_kind in ("niche_boundary", "continuous_gradient"):
        for d_idx in range(P):
            d_vecs = [
                block_t1d[b_i]
                for b_i, (bd_i, _, _) in enumerate(block_defs)
                if bd_i == d_idx and block_t1d[b_i] is not None
            ]
            if d_vecs:
                pooled_t = np.concatenate(d_vecs)
                if float(np.max(pooled_t)) > float(np.min(pooled_t)):
                    donor_knots[d_idx] = _build_donor_aligned_spline_knots(pooled_t, df=q, degree=3)

    # Donor coordinate centroids for O(D)-invariant radial reference when general basis_matrix is supplied
    donor_centroids = np.zeros((P, coords_sub.shape[1]), dtype=np.float64)
    for d_idx in range(P):
        loc_d = don_codes == d_idx
        if np.any(loc_d):
            donor_centroids[d_idx] = np.mean(coords_sub[loc_d], axis=0)

    # Per-donor block accumulators
    donor_blocks_data: list[list[dict[str, Any]]] = [[] for _ in range(P)]
    donor_n_obs = np.zeros(P, dtype=np.int64)
    block_diagnostics: dict[str, dict[str, Any]] = {}

    for b_idx, (d_idx, b_name, idx_b) in enumerate(block_defs):
        N_m = int(idx_b.size)
        if block_skip_reason[b_idx] is not None:
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "reason": block_skip_reason[b_idx],
            }
            continue

        c_m = coords_sub[idx_b]
        sf_m = sf_sub[idx_b].copy()
        sf_mean = float(np.mean(sf_m))
        if sf_mean > 0.0:
            sf_m /= sf_mean
        sf_sum = float(np.sum(sf_m))
        bg_m: np.ndarray | None = None
        if bg_sub is not None:
            bg_m = bg_sub[idx_b].copy()
            bg_mean = float(np.mean(bg_m))
            if bg_mean > 0.0:
                bg_m /= bg_mean

        nuis_cols: list[np.ndarray] = [np.ones((N_m, 1), dtype=np.float64)]
        if registered_3d:
            sec_m = sec_codes[idx_b]
            uniq_sm = np.unique(sec_m)
            if uniq_sm.size >= 2:
                sdum = np.zeros((N_m, uniq_sm.size - 1), dtype=np.float64)
                for j_s, sv in enumerate(uniq_sm[1:]):
                    sdum[:, j_s] = (sec_m == sv).astype(np.float64)
                nuis_cols.append(sdum)
        if Z_cov is not None:
            nuis_cols.append(Z_cov[idx_b])
        Q0_m = _orthonormal_basis_cols(np.hstack(nuis_cols))
        rank_q0 = Q0_m.shape[1]

        resid_spots = N_m - rank_q0
        if resid_spots < n_resid_min:
            warnings.warn(
                f"Block {b_name!r} has only {resid_spots} residual spots (< {n_resid_min} required for "
                f"q={q} contrast-orthogonal Matern spectral bands); skipping block.",
                UserWarning,
                stacklevel=2,
            )
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "reason": f"insufficient_residual_spots_lt_{n_resid_min}",
            }
            continue

        # Construct q-column spatial contrast basis T_m and outcome-blind 1D reference t_ref_m
        if contrast_kind == "general_basis":
            assert T_user_sub is not None
            T_m = T_user_sub[idx_b].astype(np.float64, copy=False)
            t_ref_m = np.linalg.norm(c_m - donor_centroids[d_idx][None, :], axis=1)
        else:
            t_m = block_t1d[b_idx]
            assert t_m is not None
            t_ref_m = t_m
            if q == 1:
                T_m = t_m[:, None]
            else:
                if d_idx not in donor_knots:
                    block_diagnostics[b_name] = {
                        "donor": str(donor_levels[d_idx]),
                        "n_spots": N_m,
                        "active": False,
                        "reason": "constant_donor_coordinate",
                    }
                    continue
                kn, deg_k, xmin_k, xmax_k = donor_knots[d_idx]
                T_m = _eval_bspline_with_knots(t_m, kn, deg_k, xmin_k, xmax_k, include_intercept=False)

        # Strictly GL(q)-invariant and shift-invariant rank gate (Spec 07.1.2)
        T_c_m = T_m - np.mean(T_m, axis=0, keepdims=True)
        T_tilde_m = T_c_m - Q0_m @ (Q0_m.T @ T_c_m)
        if q == 1:
            norm_tc = float(np.linalg.norm(T_c_m[:, 0]))
            norm_t = float(np.linalg.norm(T_tilde_m[:, 0]))
            if norm_tc <= 1e-12 or norm_t <= 1e-8 * max(1.0, norm_tc):
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "contrast_collinear_with_nuisance",
                }
                continue
            U_T_m = (T_tilde_m[:, 0] / norm_t)[:, None]
            R_T_m = np.array([[norm_t]], dtype=np.float64)
            G_T_m = np.array([[norm_t * norm_t]], dtype=np.float64)
        else:
            # Column-equilibrated SVD of T_c_m yields an orthonormal basis U_raw invariant to
            # arbitrary diagonal unit rescaling (e.g. diag(1, 1e-8)) and GL(q) mixing.
            col_sc = np.linalg.norm(T_c_m, axis=0)
            if np.any(col_sc <= 1e-30):
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "contrast_collinear_with_nuisance",
                }
                continue
            T_eq = T_c_m / col_sc[None, :]
            U_raw, s_raw, _ = np.linalg.svd(T_eq, full_matrices=False)
            if s_raw.size < q or float(s_raw[0]) <= 1e-30 or float(s_raw[-1]) <= 1e-12 * float(s_raw[0]):
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "contrast_collinear_with_nuisance",
                }
                continue
            # Exact GL(q)-invariant generalized eigenvalue test: min eig of U_raw^T (I - P_0) U_raw
            U_raw_perp = U_raw - Q0_m @ (Q0_m.T @ U_raw)
            G_wh = U_raw_perp.T @ U_raw_perp
            G_wh = 0.5 * (G_wh + G_wh.T)
            ev_wh = np.linalg.eigvalsh(G_wh)
            if float(ev_wh[0]) <= 1e-14:
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "contrast_collinear_with_nuisance",
                }
                continue
            # Column-equilibrated QR preserves full numerical accuracy under diag(1, 1e-8) scaling
            til_sc = np.linalg.norm(T_tilde_m, axis=0)
            if np.any(til_sc <= 1e-30):
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "contrast_collinear_with_nuisance",
                }
                continue
            U_T_m, R_eq = np.linalg.qr(T_tilde_m / til_sc[None, :], mode="reduced")
            R_T_m = R_eq * til_sc[None, :]
            G_T_m = R_T_m.T @ R_T_m
            G_T_m = 0.5 * (G_T_m + G_T_m.T)

        # Build Matern (nu=3/2) spectral eigenbasis with complement guard d_perp >= q + 5
        basis_info = build_matern32_spectral_basis(
            c_m,
            Q0_m,
            max_rank=matern_max_rank,
            length_scale_mult=matern_length_scale_mult,
            spot_pitch=block_pitch[b_idx],
            nystrom_threshold=nystrom_threshold,
            nystrom_landmarks=nystrom_landmarks,
            min_complement_df=min_comp_df,
            return_factor=(spectral_weighting == "matern"),
        )
        U_m = basis_info["U"]
        lam_m = basis_info["eigenvalues"]

        # Spec 08.1 (S1/S2): Exact tiled full-kernel complement Rayleigh matrix & cross-covariance
        comp_info_m: dict[str, Any] | None = None
        if spectral_weighting == "matern":
            comp_info_m = _compute_matern_full_kernel_complement(
                c_m,
                basis_info["length_scale"],
                Q0_m,
                U_m,
                lam_m,
                U_T_m,
                used_nystrom=bool(basis_info["used_nystrom"]),
                K_exact=basis_info.get("K_exact"),
            )

        indptr_b, indices_b, data_b = block_csrs[b_idx]
        gamma_m = np.full((G, q), np.nan, dtype=np.float64)
        s2_m_chunks: list[np.ndarray] = []
        M_eff_m: np.ndarray | None = None
        f_strata_m: np.ndarray | None = None
        block_neutralized_m = False
        used_full_kernel_fb_m = False

        for g0 in range(0, G, chunk_size):
            g1 = min(G, g0 + chunk_size)
            Yb = _csr_row_block_dense(indptr_b, indices_b, data_b, g0, g1, N_m)
            val_b = valid_gene_rows[g0:g1] & np.all(np.isfinite(Yb) & (Yb >= 0.0), axis=1)
            Yb_safe = np.where(val_b[:, None], Yb, 0.0)
            mu_b, pos_g = _fit_null_mean_with_background(
                Yb_safe, val_b, sf_m, bg_m, sf_sum=sf_sum
            )
            diff_b = Yb_safe - mu_b
            num_phi = np.mean(diff_b * diff_b - mu_b, axis=1)
            den_phi = np.maximum(np.mean(mu_b * mu_b, axis=1), 1e-12)
            phi_b = np.clip(num_phi / den_phi, 0.0, 100.0)
            var_b = np.maximum(mu_b * (1.0 + phi_b[:, None] * mu_b), 1e-12)
            Z_b = np.where(pos_g[:, None], diff_b / np.sqrt(var_b), 0.0)
            b_mean = np.maximum(np.mean(mu_b / (1.0 + phi_b[:, None] * mu_b), axis=1), 1e-12)
            scale_b = np.where(pos_g, _INV_LN2 / np.sqrt(b_mean), 0.0)
            R_b = Z_b * scale_b[:, None]
            R_b -= (R_b @ Q0_m) @ Q0_m.T

            sp_c = compute_matern_spectral_variance_multi(
                R_b,
                U_T_m,
                R_T_m,
                U_m,
                lam_m,
                rank_q0,
                K_T_perp=None if comp_info_m is None else comp_info_m["C_perp"],
                tr_perp=None if comp_info_m is None else float(comp_info_m["tr_perp"]),
                C_tot=None if comp_info_m is None else comp_info_m["C_tot"],
                tr_K_tilde=None if comp_info_m is None else float(comp_info_m["tr_K_tilde"]),
                Delta_nys_plus=None if comp_info_m is None else comp_info_m["Delta_nys_plus"],
                f_satt_res=None if comp_info_m is None else float(comp_info_m["f_satt_res"]),
                f_satt_perp=None if comp_info_m is None else float(comp_info_m["f_satt_perp"]),
                band_width=spectral_band_width,
                spectral_weighting=spectral_weighting,
            )
            if sp_c.get("block_neutralized", False):
                block_neutralized_m = True
                break
            used_full_kernel_fb_m = bool(sp_c.get("used_full_kernel_fallback", False))
            gamma_m[g0:g1] = np.where(val_b[:, None], sp_c["gamma_hat"], np.nan)
            s2_c = np.where(val_b[:, None], sp_c["s2_strata"], np.nan)
            s2_m_chunks.append(s2_c)
            if M_eff_m is None:
                M_eff_m = sp_c["M_eff_strata"]
                f_strata_m = sp_c["f_strata"]

        if block_neutralized_m:
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "q": int(q),
                "spectral_rank": int(basis_info["rank"]),
                "reason": "insufficient_retained_spectral_rank",
            }
            continue

        assert M_eff_m is not None and f_strata_m is not None
        s2_m_all = np.vstack(s2_m_chunks) if s2_m_chunks else np.zeros((0, len(f_strata_m)), dtype=np.float64)

        t_ref_tilde = t_ref_m - Q0_m @ (Q0_m.T @ t_ref_m)
        ref_cross_m = T_tilde_m.T @ t_ref_tilde  # (q,)
        ref_ss_m = float(np.dot(t_ref_tilde, t_ref_tilde))

        donor_blocks_data[d_idx].append(
            {
                "G_T_m": G_T_m,
                "R_T_m": R_T_m,
                "gamma_m": gamma_m,
                "s2_strata": s2_m_all,
                "M_eff_strata": M_eff_m,
                "f_strata": f_strata_m,
                "ref_cross": ref_cross_m,
                "ref_ss": ref_ss_m,
                "T_tilde_m": T_tilde_m,
            }
        )
        donor_n_obs[d_idx] += N_m

        block_diagnostics[b_name] = {
            "donor": str(donor_levels[d_idx]),
            "n_spots": N_m,
            "active": True,
            "q": int(q),
            "spot_pitch": float(basis_info["spot_pitch"]),
            "matern_length_scale": float(basis_info["length_scale"]),
            "spectral_rank": int(basis_info["rank"]),
            "n_strata": int(len(f_strata_m)),
            "used_nystrom": bool(basis_info["used_nystrom"]),
            "used_full_kernel_fallback": bool(used_full_kernel_fb_m),
            "rho_perp_exact": (
                float(comp_info_m["rho_perp_exact"]) if comp_info_m is not None else 1.0
            ),
            "decay_scale": float(block_L0[b_idx]) if math.isfinite(block_L0[b_idx]) else None,
        }

    # Multi-section GL(q)-invariant donor Gram pooling & inverse-trace spectral F-test (Spec 07.1.2)
    theta_d = np.full((P, G, q), np.nan, dtype=np.float64)
    cov_d = np.full((P, G, q, q), np.nan, dtype=np.float64)
    F_d = np.full((P, G), np.nan, dtype=np.float64)
    nu_d = np.full((P, G), np.nan, dtype=np.float64)
    p_d = np.full((P, G), np.nan, dtype=np.float64)
    range_d = np.full((P, G), np.nan, dtype=np.float64)

    # Outcome-blind GL(q)-invariant scalar DonorEvidence projections
    beta_lin_d = np.full((P, G), np.nan, dtype=np.float64)
    var_lin_d = np.full((P, G), np.nan, dtype=np.float64)

    # GL(q)-invariant linear-orthogonalized non-linearity / curvature F-test (q_nl = q - 1)
    q_nl = int(q - 1)
    F_nl_d = np.full((P, G), np.nan, dtype=np.float64)
    nu_nl_d = np.full((P, G), np.nan, dtype=np.float64)
    p_nl_d = np.full((P, G), np.nan, dtype=np.float64)

    for d_idx in range(P):
        blks = donor_blocks_data[d_idx]
        if not blks:
            continue
        # GL(q)-invariant donor Gram whitening via column-equilibrated stacked QR of [R_{T,m}]
        R_stack = np.vstack([b["R_T_m"] for b in blks])  # (S_d * q, q)
        col_sc_d = np.linalg.norm(R_stack, axis=0)
        if np.any(col_sc_d <= 1e-30):
            continue
        _, R_eq_d = np.linalg.qr(R_stack / col_sc_d[None, :], mode="reduced")
        s_eq_d = np.linalg.svd(R_eq_d, compute_uv=False)
        if s_eq_d.size < q or float(s_eq_d[0]) <= 1e-30 or float(s_eq_d[-1]) <= 1e-12 * float(s_eq_d[0]):
            continue
        # Whitening map W_d = diag(1/col_sc_d) @ R_eq_d^{-1} satisfies W_d^T G_{T,d} W_d = I_q exactly,
        # invariant up to O(q) under arbitrary GL(q) basis transforms including diag(1, 1e-8).
        R_eq_d_inv = np.linalg.solve(R_eq_d, np.eye(q, dtype=np.float64))
        W_d = R_eq_d_inv / col_sc_d[:, None]  # (q, q): R_d^{-1}
        G_T_d_inv = W_d @ W_d.T
        G_T_d_inv = 0.5 * (G_T_d_inv + G_T_d_inv.T)

        # Pooled rhs: sum_m R_{T,m}^T gamma_{m,g} -> shape (G, q)
        rhs_d = np.zeros((G, q), dtype=np.float64)
        valid_d = valid_gene_rows.copy()
        for b in blks:
            gm = b["gamma_m"]
            valid_d &= np.all(np.isfinite(gm), axis=1)
            rhs_d += np.where(np.isfinite(gm), gm, 0.0) @ b["R_T_m"]
        th_wh = rhs_d @ W_d  # R_d^{-T} rhs_d (GL(q)-whitened up to O(q)!)
        th_d = th_wh @ W_d.T  # G_{T,d}^{-1} rhs_d

        # Collect all (m, l) strata across active blocks of donor d
        s2_list_d: list[np.ndarray] = []
        Om_list_d: list[np.ndarray] = []
        Om_wh_list_d: list[np.ndarray] = []
        f_list_d: list[np.ndarray] = []
        for b in blks:
            s2_b = b["s2_strata"]
            valid_d &= np.all(np.isfinite(s2_b), axis=1)
            s2_list_d.append(np.where(np.isfinite(s2_b), s2_b, 0.0))
            f_list_d.append(b["f_strata"])
            # R_{T,m} W_d (O(q)-invariant) and R_{T,m} G_{T,d}^{-1}
            RW = b["R_T_m"] @ W_d  # (q, q)
            RG_inv = RW @ W_d.T  # (q, q)
            M_eff_b = b["M_eff_strata"]  # (L_b, q, q)
            Om_b = np.einsum("ai,lab,bj->lij", RG_inv, M_eff_b, RG_inv)
            Om_b = 0.5 * (Om_b + np.swapaxes(Om_b, 1, 2))
            Om_wh_b = np.einsum("ai,lab,bj->lij", RW, M_eff_b, RW)
            Om_wh_b = 0.5 * (Om_wh_b + np.swapaxes(Om_wh_b, 1, 2))
            Om_list_d.append(Om_b)
            Om_wh_list_d.append(Om_wh_b)

        s2_all_d = np.hstack(s2_list_d)  # (G, L_tot)
        Om_all_d = np.concatenate(Om_list_d, axis=0)  # (L_tot, q, q)
        Om_wh_all_d = np.concatenate(Om_wh_list_d, axis=0)  # (L_tot, q, q)
        f_all_d = np.concatenate(f_list_d, axis=0)  # (L_tot,)

        # Sigma_sp_dg (physical) and S_gram_dg = G_{T,d}^{1/2} Sigma_sp_dg G_{T,d}^{1/2} (GL(q)-invariant!)
        Sigma_d = np.einsum("gl,lij->gij", s2_all_d, Om_all_d)
        Sigma_d = 0.5 * (Sigma_d + np.swapaxes(Sigma_d, 1, 2))
        S_gram = np.einsum("gl,lij->gij", s2_all_d, Om_wh_all_d)
        S_gram = 0.5 * (S_gram + np.swapaxes(S_gram, 1, 2))

        ev_sg, U_sg = np.linalg.eigh(S_gram)
        sg_min = ev_sg[:, 0]
        sg_max = ev_sg[:, -1]
        spd_ok = valid_d & np.isfinite(sg_min) & np.isfinite(sg_max) & (sg_max > 0.0) & (
            sg_min > 1e-12 * np.maximum(sg_max, 1e-30)
        )

        F_vec = np.where(valid_gene_rows, 0.0, np.nan)
        nu_vec = np.where(valid_gene_rows, 1.0, np.nan)
        p_vec = np.where(valid_gene_rows, 1.0, np.nan)

        if np.any(spd_ok):
            idx_ok = np.flatnonzero(spd_ok)
            ev_ok = ev_sg[idx_ok]  # (G_ok, q)
            U_ok = U_sg[idx_ok]  # (G_ok, q, q)
            inv_sq_ok = 1.0 / np.sqrt(ev_ok)
            S_ih_ok = np.matmul(U_ok * inv_sq_ok[:, None, :], np.swapaxes(U_ok, 1, 2))

            # Whitened F-statistic: F = (1/q) ||S_gram^{-1/2} (G_T^{1/2} theta)||_2^2
            z_wh = np.einsum("gij,gj->gi", S_ih_ok, th_wh[idx_ok])
            f_ok = np.maximum(0.0, np.sum(z_wh * z_wh, axis=1) / float(q))

            # Exact inverse-trace matrix Welch-Satterthwaite denominator df (Spec 07.1.2)
            # H_tilde_{l,g} = s2_{l,g} * S_gram^{-1/2} Om_wh_l S_gram^{-1/2}
            s2_ok = s2_all_d[idx_ok]  # (G_ok, L_tot)
            ws_denom = np.zeros(idx_ok.size, dtype=np.float64)
            for l_i in range(f_all_d.size):
                # T_l = S_ih_ok @ Om_wh_l @ S_ih_ok -> tr(T_l^2) = sum_{ij} T_l[i,j]^2
                tmp_l = np.matmul(S_ih_ok, Om_wh_all_d[l_i][None, :, :])
                H_l = np.matmul(tmp_l, S_ih_ok)
                tr_h2 = (s2_ok[:, l_i] ** 2) * np.sum(H_l * H_l, axis=(1, 2))
                ws_denom += tr_h2 / float(f_all_d[l_i])

            nu_ok = np.where(ws_denom > 1e-30, float(q) / np.maximum(ws_denom, 1e-30), float(np.min(f_all_d)))
            nu_ok = np.maximum(nu_ok, 1.0)
            p_ok = np.asarray(f_sf(f_ok, float(q), nu_ok), dtype=np.float64)
            p_ok = np.clip(p_ok, 0.0, 1.0)

            F_vec[idx_ok] = f_ok
            nu_vec[idx_ok] = nu_ok
            p_vec[idx_ok] = p_ok

        theta_d[d_idx] = np.where(spd_ok[:, None], th_d, np.where(valid_gene_rows[:, None], 0.0, np.nan))
        cov_d[d_idx] = np.where(spd_ok[:, None, None], Sigma_d, np.nan)
        F_d[d_idx] = F_vec
        nu_d[d_idx] = nu_vec
        p_d[d_idx] = p_vec

        # Fitted donor spline range across spots of donor d (GL(q)-invariant, chunked over genes!)
        T_all_d = np.vstack([b["T_tilde_m"] for b in blks])
        if T_all_d.shape[0] > 0:
            rng_d = np.empty(G, dtype=np.float64)
            T_all_d_T = np.ascontiguousarray(T_all_d.T)
            cs_rng = max(1, int(chunk_size))
            for g0 in range(0, G, cs_rng):
                g1 = min(G, g0 + cs_rng)
                pred_c = th_d[g0:g1] @ T_all_d_T
                rng_d[g0:g1] = np.max(pred_c, axis=1) - np.min(pred_c, axis=1)
            range_d[d_idx] = np.where(spd_ok, rng_d, np.where(valid_gene_rows, 0.0, np.nan))

        # Outcome-blind GL(q)-invariant DonorEvidence functional c_{lin,d} (Spec 07.1.2 Section 4)
        ref_ss_d = float(sum(b["ref_ss"] for b in blks))
        ref_cross_d = sum(b["ref_cross"] for b in blks)
        if ref_ss_d > 1e-16:
            c_lin_d = ref_cross_d / ref_ss_d
            c_wh_d = W_d.T @ c_lin_d  # R_d^{-T} c_{lin,d}: exact GL(q)-invariant norm ||G_{T,d}^{-1/2} c_lin||_2
            c_gram_norm = float(np.linalg.norm(c_wh_d))
            if c_gram_norm > 1e-12 / math.sqrt(ref_ss_d):
                bl_g = th_wh @ c_wh_d
                vl_g = np.einsum("i,gij,j->g", c_wh_d, S_gram, c_wh_d)
                ok_lin = spd_ok & np.isfinite(vl_g) & (vl_g > 1e-30)
                beta_lin_d[d_idx] = np.where(ok_lin, bl_g, np.where(valid_gene_rows, 0.0, np.nan))
                var_lin_d[d_idx] = np.where(ok_lin, vl_g, np.nan)

                # GL(q)-invariant (q-1)-df residual-scale curvature Wald F-test orthogonal to c_wh_d
                # Note: tests departure from linearity on the null-standardized working-residual scale
                # (NOT a restricted log-linear NB null); combine with summarize_spatial_border_peaks()
                # interior-peak criteria to separate true border peaks from large-effect log-linear steps.
                if q_nl >= 1 and contrast_kind in ("niche_boundary", "continuous_gradient"):
                    u_lin = c_wh_d / c_gram_norm
                    U_full_nl, _, _ = np.linalg.svd(u_lin[:, None], full_matrices=True)
                    Q_perp = U_full_nl[:, 1:]  # (q, q_nl), orthonormal complement of linear direction
                    eta_nl = th_wh @ Q_perp  # (G, q_nl)
                    S_nl = np.einsum("ia,gij,jb->gab", Q_perp, S_gram, Q_perp)
                    S_nl = 0.5 * (S_nl + np.swapaxes(S_nl, 1, 2))
                    Om_nl_all = np.einsum("ia,lij,jb->lab", Q_perp, Om_wh_all_d, Q_perp)
                    Om_nl_all = 0.5 * (Om_nl_all + np.swapaxes(Om_nl_all, 1, 2))

                    ev_nl, U_nl = np.linalg.eigh(S_nl)
                    nl_min = ev_nl[:, 0]
                    nl_max = ev_nl[:, -1]
                    spd_nl = valid_d & np.isfinite(nl_min) & np.isfinite(nl_max) & (nl_max > 0.0) & (
                        nl_min > 1e-12 * np.maximum(nl_max, 1e-30)
                    )
                    F_nl_vec = np.where(valid_gene_rows, 0.0, np.nan)
                    nu_nl_vec = np.where(valid_gene_rows, 1.0, np.nan)
                    p_nl_vec = np.where(valid_gene_rows, 1.0, np.nan)
                    if np.any(spd_nl):
                        idx_nl = np.flatnonzero(spd_nl)
                        ev_nl_ok = ev_nl[idx_nl]
                        U_nl_ok = U_nl[idx_nl]
                        inv_sq_nl = 1.0 / np.sqrt(ev_nl_ok)
                        S_nl_ih = np.matmul(U_nl_ok * inv_sq_nl[:, None, :], np.swapaxes(U_nl_ok, 1, 2))
                        z_nl = np.einsum("gij,gj->gi", S_nl_ih, eta_nl[idx_nl])
                        f_nl_ok = np.maximum(0.0, np.sum(z_nl * z_nl, axis=1) / float(q_nl))
                        s2_nl_ok = s2_all_d[idx_nl]
                        ws_nl_denom = np.zeros(idx_nl.size, dtype=np.float64)
                        for l_i in range(f_all_d.size):
                            tmp_nl = np.matmul(S_nl_ih, Om_nl_all[l_i][None, :, :])
                            H_nl = np.matmul(tmp_nl, S_nl_ih)
                            ws_nl_denom += ((s2_nl_ok[:, l_i] ** 2) * np.sum(H_nl * H_nl, axis=(1, 2))) / float(f_all_d[l_i])
                        nu_nl_ok = np.where(ws_nl_denom > 1e-30, float(q_nl) / np.maximum(ws_nl_denom, 1e-30), float(np.min(f_all_d)))
                        nu_nl_ok = np.maximum(nu_nl_ok, 1.0)
                        p_nl_ok = np.clip(np.asarray(f_sf(f_nl_ok, float(q_nl), nu_nl_ok), dtype=np.float64), 0.0, 1.0)
                        F_nl_vec[idx_nl] = f_nl_ok
                        nu_nl_vec[idx_nl] = nu_nl_ok
                        p_nl_vec[idx_nl] = p_nl_ok
                    F_nl_d[d_idx] = F_nl_vec
                    nu_nl_d[d_idx] = nu_nl_vec
                    p_nl_d[d_idx] = p_nl_vec

    # Unsigned Benjamini-Heller partial conjunction across biological donors
    if r_eff > P:
        nan_g = np.full(G, np.nan, dtype=np.float64)
        pc = {
            "p_pc": nan_g.copy(),
            "p_pc_unsigned": nan_g.copy(),
            "q_pc_bh": nan_g.copy(),
            "q_pc_by": nan_g.copy(),
            "direction": np.zeros(G, dtype=np.int8),
            "bidirectional_heterogeneous": np.zeros(G, dtype=bool),
            "n_donors_active": np.sum(np.isfinite(p_d), axis=0).astype(np.int64),
            "testable": np.zeros(G, dtype=bool),
            "r": int(r_eff),
            "P": int(p_cohort),
            "method": conjunction_method,
            "directional": False,
            "alpha": float(alpha),
        }
    else:
        pc = partial_conjunction_donors(
            p_donors=p_d,
            r=r_eff,
            method=conjunction_method,
            alpha=alpha,
        )

    if r_eff > P or not np.any(np.isfinite(p_nl_d)):
        nan_nl = np.full(G, np.nan, dtype=np.float64)
        pc_nl = {"p_pc": nan_nl.copy(), "q_pc_bh": nan_nl.copy(), "q_pc_by": nan_nl.copy()}
    else:
        pc_nl = partial_conjunction_donors(
            p_donors=p_nl_d,
            r=r_eff,
            method=conjunction_method,
            alpha=alpha,
        )

    # Outcome-blind GL(q)-invariant DonorEvidence ledger
    prec_d = np.where(np.isfinite(var_lin_d) & (var_lin_d > 1e-30), 1.0 / np.maximum(var_lin_d, 1e-30), 0.0)
    prec_sum = np.sum(prec_d, axis=0)
    has_prec = prec_sum > 0.0
    h_d = np.where(has_prec[None, :], prec_d / np.maximum(prec_sum[None, :], 1e-30), 0.0)
    beta_lin_clean = np.where(np.isfinite(beta_lin_d), beta_lin_d, 0.0)
    slope_pooled = np.where(has_prec, np.sum(h_d * beta_lin_clean, axis=0), np.nan)
    se_pooled = np.where(has_prec, 1.0 / np.sqrt(np.maximum(prec_sum, 1e-30)), np.nan)
    orth_scores = h_d * beta_lin_clean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spatial_range_log2 = np.nanmedian(range_d, axis=0)

    donor_evidence = DonorEvidence(
        donor_ids=tuple(str(d) for d in donor_levels),
        orth_scores=orth_scores,
        feature_ids=feature_ids,
        n_obs=donor_n_obs,
        beta_d=beta_lin_d,
        precision_d=prec_d,
        design_type="cr2",
        modality="spatial_multidf",
        metadata={
            "contrast_kind": contrast_kind,
            "target_domain": None if target_label is None else str(target_label),
            "reference_domain": None if ref_label is None else str(ref_label),
            "spline_df": int(q),
            "r": int(pc["r"]),
            "P": int(P),
            "conjunction_method": conjunction_method,
            "spectral_weighting": spectral_weighting,
            "registered_3d": bool(registered_3d),
            "donor_F_stat": F_d,
            "donor_df_spectral": nu_d,
            "donor_p_values": p_d,
            "p_pc": pc["p_pc"],
            "q_pc_bh": pc["q_pc_bh"],
            "q_pc_by": pc["q_pc_by"],
        },
    )

    return {
        "mode": "multidf_spectral",
        "contrast_kind": contrast_kind,
        "target_domain": target_label,
        "reference_domain": ref_label,
        "spline_df": int(q),
        "gene_names": list(feature_ids),
        "donor_ids": [str(d) for d in donor_levels],
        "n_donors": int(P),
        "n_donors_cohort": int(p_cohort),
        "n_sections": int(len(section_levels)),
        "n_spots_used": int(N),
        "slope_log2": slope_pooled,
        "se_pooled_log2": se_pooled,
        "spatial_range_log2": spatial_range_log2,
        "donor_spatial_range_log2": range_d,
        "donor_theta": theta_d,
        "donor_cov_spectral": cov_d,
        "donor_F_stat": F_d,
        "donor_df_spectral": nu_d,
        "donor_p_values": p_d,
        "donor_p_two": p_d,
        "donor_slope_log2": beta_lin_d,
        "donor_se_log2": np.where(np.isfinite(var_lin_d), np.sqrt(np.maximum(var_lin_d, 0.0)), np.nan),
        "p_spatial": pc["p_pc"],
        "q_spatial": pc["q_pc_bh"],
        "p_pc": pc["p_pc"],
        "p_pc_unsigned": pc["p_pc_unsigned"],
        "q_pc_bh": pc["q_pc_bh"],
        "q_pc_by": pc["q_pc_by"],
        "donor_F_nonlinear": F_nl_d,
        "donor_df_nonlinear": nu_nl_d,
        "donor_p_nonlinear": p_nl_d,
        "p_nonlinear": pc_nl["p_pc"],
        "q_nonlinear_bh": pc_nl["q_pc_bh"],
        "q_nonlinear_by": pc_nl["q_pc_by"],
        "n_donors_active": pc["n_donors_active"],
        "testable": pc["testable"],
        "r": int(pc["r"]),
        "conjunction_method": conjunction_method,
        "spectral_weighting": spectral_weighting,
        "registered_3d": bool(registered_3d),
        "t_lin": t_lin_full if contrast_kind != "general_basis" else None,
        "signed_distance": signed_dist_full if contrast_kind == "niche_boundary" else None,
        "block_diagnostics": block_diagnostics,
        "donor_evidence": donor_evidence,
    }


def run_spatial_donor_conjunction(
    counts: Any,
    coords: np.ndarray,
    *,
    donor_ids: Any,
    section_ids: Any | None = None,
    domain_labels: Any | None = None,
    target_domain: Any | None = None,
    reference_domain: Any | None = None,
    gradient_values: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    background_covariate: Any | None = None,
    gene_names: Sequence[str] | None = None,
    engine: str = "spectral_gradient",
    r: int | None = None,
    conjunction_method: str = "bonferroni",
    alpha: float = 0.05,
    n_tiles_per_donor: int = 16,
    gamma_scale: float = 0.0,
    eb_mode: str = "upward_safe",
    norm_method: str = "unbiased",
    c_huber: float = 1.8,
    n_threads: int = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run donor-replicated spatial inference with Benjamini-Heller ``r``-of-``P`` partial conjunction.

    Engines:
      - ``engine="spectral_gradient"`` (default): routes to ``run_spatial_gradient_cr2``
        (Matérn nu=3/2 autocorrelation-preserving spectral variance per donor/section).
      - ``engine="tile_cr2"``: fits per-donor sparse CSR ``fit_singlecell_cr2(mode="cell_csr")``
        clustered into contiguous within-donor spatial tiles (absorbing serial-section fixed
        effects whenever a donor has multiple tissue sections), then combines per-donor
        directional p-values via ``partial_conjunction_donors`` and emits ``DonorEvidence``.
    """
    if engine not in ("spectral_gradient", "tile_cr2"):
        raise ValueError(f"engine must be 'spectral_gradient' or 'tile_cr2', got {engine!r}.")

    if engine == "spectral_gradient":
        return run_spatial_gradient_cr2(
            counts,
            coords,
            donor_ids=donor_ids,
            section_ids=section_ids,
            domain_labels=domain_labels,
            target_domain=target_domain,
            reference_domain=reference_domain,
            gradient_values=gradient_values,
            covariates=covariates,
            size_factors=size_factors,
            background_covariate=background_covariate,
            gene_names=gene_names,
            r=r,
            conjunction_method=conjunction_method,
            alpha=alpha,
            **kwargs,
        )

    # engine == "tile_cr2": per-donor sparse CSR tile-CR2 + Benjamini-Heller partial conjunction
    from .singlecell import fit_singlecell_cr2

    G, N_all, _ = _extract_counts_shape(counts)
    coords_all = _validate_coords(coords, N_all, allow_3d=True)

    if _is_anndata_like(counts):
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]
        if isinstance(section_ids, str):
            section_ids = counts.obs[section_ids]
        if isinstance(domain_labels, str):
            domain_labels = counts.obs[domain_labels]
        if isinstance(gradient_values, str):
            gradient_values = np.asarray(counts.obs[gradient_values], dtype=np.float64)
        if gene_names is None and hasattr(counts.var, "index"):
            gene_names = [str(g) for g in counts.var.index]

    if gene_names is not None:
        feature_ids = tuple(str(g) for g in gene_names)
        if len(feature_ids) != G:
            raise ValueError(f"gene_names length ({len(feature_ids)}) must match G={G}.")
    else:
        feature_ids = tuple(f"gene_{g}" for g in range(G))

    target_label: Any = None
    ref_label: Any = None
    if gradient_values is not None:
        gv = np.asarray(gradient_values, dtype=np.float64).reshape(-1)
        if gv.shape != (N_all,) or not np.all(np.isfinite(gv)):
            raise ValueError("gradient_values must be finite and length N.")
        col_idx = np.arange(N_all, dtype=np.int64)
        x_primary = gv
        groups_all = None
        contrast_kind = "continuous_gradient"
    elif domain_labels is not None:
        col_idx, is_target_sub, target_label, ref_label = _select_niche_subset(
            domain_labels, N_all, target_domain, reference_domain
        )
        x_primary = is_target_sub.astype(np.float64)
        groups_all = is_target_sub.astype(np.int32)
        contrast_kind = "binary_domain"
    else:
        raise ValueError("Provide either domain_labels or gradient_values.")

    N = int(col_idx.size)
    coords_sub = coords_all[col_idx]
    Z_cov = _coerce_covariates(covariates, N_all, col_idx=col_idx)
    sf_sub = None
    if size_factors is not None:
        sf_arr = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_arr.shape != (N_all,) or not np.all(np.isfinite(sf_arr)) or np.any(sf_arr <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N_all}.")
        sf_sub = sf_arr[col_idx]

    don_in = np.asarray(donor_ids)[col_idx]
    sec_in = None if section_ids is None else np.asarray(section_ids)[col_idx]
    donor_levels, don_codes, _, sec_codes = _resolve_donor_section_hierarchy(N, don_in, sec_in)
    P = len(donor_levels)

    beta_d = np.full((P, G), np.nan, dtype=np.float64)
    se_d = np.full((P, G), np.nan, dtype=np.float64)
    df_d = np.full((P, G), np.nan, dtype=np.float64)
    p_two_d = np.full((P, G), np.nan, dtype=np.float64)
    p_pos_d = np.full((P, G), np.nan, dtype=np.float64)
    p_neg_d = np.full((P, G), np.nan, dtype=np.float64)
    donor_n_obs = np.zeros(P, dtype=np.int64)
    donor_diag: dict[str, dict[str, Any]] = {}

    for d_idx, d_lvl in enumerate(donor_levels):
        loc = np.flatnonzero(don_codes == d_idx)
        n_d = int(loc.size)
        donor_n_obs[d_idx] = n_d
        if n_d < 4:
            donor_diag[str(d_lvl)] = {"n_spots": n_d, "active": False, "reason": "too_few_spots"}
            continue
        x_d = x_primary[loc]
        if float(np.ptp(x_d)) <= 1e-12:
            donor_diag[str(d_lvl)] = {"n_spots": n_d, "active": False, "reason": "constant_contrast"}
            continue

        sec_d = sec_codes[loc]
        _, sec_d_dense = np.unique(sec_d, return_inverse=True)
        n_sec_d = int(np.max(sec_d_dense)) + 1

        tiles_d, strat_d, n_cl_d, _ = _build_spatial_blocks(
            coords_sub[loc],
            sec_d_dense if n_sec_d >= 2 else None,
            n_spatial_tiles=int(n_tiles_per_donor),
            min_clusters=4,
            default_tiles=int(n_tiles_per_donor),
            preserve_sections=False,
        )
        if n_cl_d < 2:
            donor_diag[str(d_lvl)] = {"n_spots": n_d, "active": False, "reason": "insufficient_tiles"}
            continue

        # Build design: [1, x_d, section_dummies (if serial sections), Z_cov]
        ones_d = np.ones((n_d, 1), dtype=np.float64)
        extra_d: list[np.ndarray] = []
        if n_sec_d >= 2:
            sdum = np.zeros((n_d, n_sec_d - 1), dtype=np.float64)
            for s_i in range(1, n_sec_d):
                sdum[:, s_i - 1] = (sec_d_dense == s_i).astype(np.float64)
            extra_d.append(sdum)
        if Z_cov is not None:
            extra_d.append(Z_cov[loc])
        if extra_d:
            N_ex = np.hstack(extra_d)
            N_ex_c = N_ex - np.mean(N_ex, axis=0, keepdims=True)
            Q_ex = _orthonormal_basis_cols(N_ex_c)
            X_d = (
                np.column_stack([ones_d, x_d, Q_ex * math.sqrt(float(n_d))])
                if Q_ex.shape[1] > 0
                else np.column_stack([ones_d, x_d])
            )
        else:
            X_d = np.column_stack([ones_d, x_d])

        c_d = np.zeros(X_d.shape[1], dtype=np.float64)
        c_d[1] = 1.0
        col_d = col_idx[loc]
        sub_counts = _subset_sparse_genes_by_spots(counts, col_d)
        sf_d = None if sf_sub is None else sf_sub[loc]
        grp_d = None if groups_all is None else groups_all[loc]

        de_d = fit_singlecell_cr2(
            sub_counts,
            X_d,
            c_d,
            clusters=tiles_d,
            groups=grp_d,
            mode="cell_csr",
            size_factors=sf_d,
            gamma_scale=gamma_scale,
            c_huber=c_huber,
            n_threads=n_threads,
            norm_method=norm_method,
            eb_mode=eb_mode,
        )
        p_use = np.asarray(de_d["p_scale"] if gamma_scale > 0.0 else de_d["p_comp"], dtype=np.float64)
        se_use = np.asarray(
            de_d["se_total_log2"] if gamma_scale > 0.0 else de_d["se_comp_log2"], dtype=np.float64
        )
        lfc_d = np.asarray(de_d["lfc_log2"], dtype=np.float64)
        df_use = np.asarray(de_d["df_eff"], dtype=np.float64)
        test_d = np.asarray(de_d["fit"]["testable"], dtype=bool) & np.isfinite(p_use) & np.isfinite(lfc_d)

        half_p = 0.5 * np.clip(p_use, 0.0, 1.0)
        beta_d[d_idx] = np.where(test_d, lfc_d, np.nan)
        se_d[d_idx] = np.where(test_d, se_use, np.nan)
        df_d[d_idx] = np.where(test_d, df_use, np.nan)
        p_two_d[d_idx] = np.where(test_d, p_use, np.nan)
        p_pos_d[d_idx] = np.where(
            test_d,
            np.where(lfc_d > 0.0, half_p, np.where(lfc_d < 0.0, 1.0 - half_p, 0.5)),
            np.nan,
        )
        p_neg_d[d_idx] = np.where(
            test_d,
            np.where(lfc_d < 0.0, half_p, np.where(lfc_d > 0.0, 1.0 - half_p, 0.5)),
            np.nan,
        )
        donor_diag[str(d_lvl)] = {
            "n_spots": n_d,
            "n_sections": n_sec_d,
            "n_clusters": int(n_cl_d),
            "cluster_strategy": strat_d,
            "active": True,
        }

    pc = partial_conjunction_donors(
        p_pos=p_pos_d,
        p_neg=p_neg_d,
        r=r,
        method=conjunction_method,
        alpha=alpha,
    )

    prec_d = np.where(np.isfinite(se_d) & (se_d > 1e-15), 1.0 / np.maximum(se_d * se_d, 1e-30), 0.0)
    prec_sum = np.sum(prec_d, axis=0)
    has_prec = prec_sum > 0.0
    h_d = np.where(has_prec[None, :], prec_d / np.maximum(prec_sum[None, :], 1e-30), 0.0)
    beta_clean = np.where(np.isfinite(beta_d), beta_d, 0.0)
    lfc_pooled = np.where(has_prec, np.sum(h_d * beta_clean, axis=0), np.nan)
    se_pooled = np.where(has_prec, 1.0 / np.sqrt(np.maximum(prec_sum, 1e-30)), np.nan)
    orth_scores = h_d * beta_clean

    donor_evidence = DonorEvidence(
        donor_ids=tuple(str(d) for d in donor_levels),
        orth_scores=orth_scores,
        feature_ids=feature_ids,
        n_obs=donor_n_obs,
        beta_d=beta_d,
        precision_d=prec_d,
        design_type="cr2",
        modality="spatial",
        metadata={
            "engine": "tile_cr2",
            "contrast_kind": contrast_kind,
            "target_domain": None if target_label is None else str(target_label),
            "reference_domain": None if ref_label is None else str(ref_label),
            "r": int(pc["r"]),
            "P": int(P),
            "conjunction_method": conjunction_method,
            "p_donor_two": p_two_d,
            "p_donor_pos": p_pos_d,
            "p_donor_neg": p_neg_d,
            "df_donor": df_d,
            "p_pc_dir": pc["p_pc_dir"],
            "q_pc_bh": pc["q_pc_bh"],
            "q_pc_by": pc["q_pc_by"],
            "direction": pc["direction"],
        },
    )

    return {
        "mode": "donor_conjunction",
        "engine": "tile_cr2",
        "contrast_kind": contrast_kind,
        "target_domain": target_label,
        "reference_domain": ref_label,
        "gene_names": list(feature_ids),
        "donor_ids": [str(d) for d in donor_levels],
        "n_donors": int(P),
        "n_spots_used": int(N),
        "lfc_log2": lfc_pooled,
        "se_pooled_log2": se_pooled,
        "donor_lfc_log2": beta_d,
        "donor_se_log2": se_d,
        "donor_df_eff": df_d,
        "donor_p_two": p_two_d,
        "donor_p_pos": p_pos_d,
        "donor_p_neg": p_neg_d,
        "p_spatial": pc["p_pc_dir"],
        "q_spatial": pc["q_pc_bh"],
        "p_pc_dir": pc["p_pc_dir"],
        "p_pc_pos": pc["p_pc_pos"],
        "p_pc_neg": pc["p_pc_neg"],
        "p_pc_unsigned": pc["p_pc_unsigned"],
        "q_pc_bh": pc["q_pc_bh"],
        "q_pc_by": pc["q_pc_by"],
        "direction": pc["direction"],
        "bidirectional_heterogeneous": pc["bidirectional_heterogeneous"],
        "n_donors_active": pc["n_donors_active"],
        "testable": pc["testable"],
        "r": int(pc["r"]),
        "conjunction_method": conjunction_method,
        "donor_diagnostics": donor_diag,
        "donor_evidence": donor_evidence,
    }


def generate_spatial_gene_receipt(
    spatial_result: dict[str, Any],
    feature: int | str,
    *,
    rv_cr2: float | None = None,
    alpha: float = 0.05,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a verified Layer 2 ``FeatureMathReceipt`` for any gene in a v3 spatial result."""
    ev = spatial_result.get("donor_evidence")
    if not isinstance(ev, DonorEvidence):
        raise ValueError(
            "spatial_result does not contain a 'donor_evidence' tensor; "
            "run run_spatial_gradient_cr2 or run_spatial_donor_conjunction first."
        )
    idx = ev.feature_index(feature)
    eff_arr = spatial_result.get("slope_log2", spatial_result.get("lfc_log2"))
    se_arr = spatial_result.get("se_pooled_log2")
    p_arr = spatial_result.get("p_pc_dir", spatial_result.get("p_pc", spatial_result.get("p_spatial")))
    q_arr = spatial_result.get("q_pc_bh", spatial_result.get("q_spatial"))
    df_mat = spatial_result.get("donor_df_spectral", spatial_result.get("donor_df_eff"))

    eff_val = None if eff_arr is None else float(eff_arr[idx])
    se_val = None if se_arr is None else float(se_arr[idx])
    p_val = None if p_arr is None else float(p_arr[idx])
    q_val = None if q_arr is None else float(q_arr[idx])
    df_val = None
    if df_mat is not None:
        col_df = np.asarray(df_mat, dtype=np.float64)[:, idx]
        fin_df = col_df[np.isfinite(col_df)]
        if fin_df.size > 0:
            df_val = float(np.median(fin_df))

    return generate_feature_receipt(
        ev,
        feature=idx,
        effect=eff_val,
        se=se_val,
        df=df_val,
        p_param=p_val,
        q_val=q_val,
        rv_cr2=rv_cr2,
        alpha=alpha,
        n_tests=ev.n_features,
        backend=backend,
    )


# ===========================================================================
# 4b. Spec 07.6: Donor-Replicated Spatial Ligand-Receptor Niche Co-Gradient
# ===========================================================================


def _sparse_csr_matmul(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_rows: int,
    mat: np.ndarray,
) -> np.ndarray:
    """Compute ``W @ mat`` for sparse CSR ``W`` without SciPy (1-D or 2-D ``mat``)."""
    arr = np.asarray(mat, dtype=np.float64)
    if data.size == 0:
        return np.zeros((n_rows,) if arr.ndim == 1 else (n_rows, arr.shape[1]), dtype=np.float64)
    lens = np.diff(indptr)
    if arr.ndim == 1:
        rows = np.repeat(np.arange(n_rows, dtype=np.int64), lens)
        return np.bincount(rows, weights=data * arr[indices], minlength=n_rows).astype(
            np.float64, copy=False
        )
    nz_rows = np.flatnonzero(lens > 0)
    out = np.zeros((n_rows, arr.shape[1]), dtype=np.float64)
    if nz_rows.size == 0:
        return out
    prod = data[:, None] * arr[indices, :]
    out[nz_rows] = np.add.reduceat(prod, indptr[nz_rows], axis=0)
    return out


def _sparse_csr_rmatmul_T(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_rows: int,
    n_cols: int,
    mat: np.ndarray,
) -> np.ndarray:
    """Compute ``W^T @ mat`` for sparse CSR ``W`` of shape ``(n_rows, n_cols)`` without SciPy."""
    arr = np.asarray(mat, dtype=np.float64)
    if data.size == 0:
        return np.zeros((n_cols,) if arr.ndim == 1 else (n_cols, arr.shape[1]), dtype=np.float64)
    lens = np.diff(indptr)
    rows = np.repeat(np.arange(n_rows, dtype=np.int64), lens)
    if arr.ndim == 1:
        return np.bincount(indices, weights=data * arr[rows], minlength=n_cols).astype(
            np.float64, copy=False
        )
    K = arr.shape[1]
    out = np.zeros((n_cols, K), dtype=np.float64)
    for k in range(K):
        out[:, k] = np.bincount(indices, weights=data * arr[rows, k], minlength=n_cols)
    return out


def build_paracrine_ring_operator(
    coords: np.ndarray,
    *,
    length_scale_mult: float = 4.0,
    max_ring_mult: float = 2.5,
    decay_mult: float = 1.5,
    min_ring_dist: float = 0.0,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Construct Spec 07.6 self-excluded (``W_ii = 0``), edge-homoskedastic paracrine ring ``W_m``.

    For each spot ``i``, neighbor weights ``w_tilde_ij = exp(-d_ij / sigma_LR)`` over
    ``max(1e-12, min_ring_dist) < d_ij <= max_ring_mult * h_pitch`` are row-normalized to ``W_0``
    and then scaled by ``1 / sqrt(w_{0,i}^T K_{nbr(i)} w_{0,i})`` so that
    ``(W_m K_m W_m^T)_{ii} == 1.0`` for every connected spot, eliminating boundary variance spikes.
    Isolated spots (``deg(i) == 0``) are masked out prior to downstream orthogonalization.
    """
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"coords must have shape (N, 2) or (N, 3), got {arr.shape}.")
    N = arr.shape[0]
    if N < 2:
        raise ValueError(f"build_paracrine_ring_operator requires N >= 2 spots, got N={N}.")
    if float(max_ring_mult) <= 0.0 or float(decay_mult) <= 0.0:
        raise ValueError("max_ring_mult and decay_mult must be > 0.")
    if float(min_ring_dist) < 0.0:
        raise ValueError("min_ring_dist must be >= 0.")

    pitch = compute_spot_pitch(arr, chunk_size=chunk_size)
    ell = float(length_scale_mult) * pitch
    r_max = float(max_ring_mult) * pitch
    sigma_lr = float(decay_mult) * pitch
    r_min = max(1e-12, float(min_ring_dist))
    s3 = _SQRT3 / max(ell, 1e-12)

    arr_c = arr - _sorted_col_mean(arr)[None, :]
    c2 = np.sum(arr_c * arr_c, axis=1)

    # Pass 1: build raw CSR neighbor ring (j != i) over all N spots
    row_indices_chunks: list[np.ndarray] = []
    col_indices_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    raw_deg = np.zeros(N, dtype=np.float64)
    raw_nnz_row = np.zeros(N, dtype=np.int64)

    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        d2 = np.maximum(c2[i0:i1, None] + c2[None, :] - 2.0 * (arr_c[i0:i1] @ arr_c.T), 0.0)
        d = np.sqrt(d2)
        mask = (d > r_min) & (d <= r_max)
        # Strictly exclude self-index regardless of coordinate duplicates
        local_diag = np.arange(i1 - i0)
        mask[local_diag, i0 + local_diag] = False
        ri, ci = np.nonzero(mask)
        if ri.size > 0:
            w_vals = np.exp(-d[ri, ci] / max(sigma_lr, 1e-12))
            g_ri = ri + i0
            row_indices_chunks.append(g_ri.astype(np.int64, copy=False))
            col_indices_chunks.append(ci.astype(np.int32, copy=False))
            val_chunks.append(w_vals.astype(np.float64, copy=False))
            np.add.at(raw_deg, g_ri, w_vals)
            np.add.at(raw_nnz_row, g_ri, 1)

    connected_mask = raw_deg > 0.0
    active_idx = np.flatnonzero(connected_mask)
    N_act = int(active_idx.size)
    if N_act == 0 or not row_indices_chunks:
        return {
            "active_idx": active_idx,
            "connected_mask": connected_mask,
            "indptr": np.zeros(1, dtype=np.int64),
            "indices": np.zeros(0, dtype=np.int32),
            "data": np.zeros(0, dtype=np.float64),
            "mean_degree": 0.0,
            "spot_pitch": float(pitch),
            "length_scale": float(ell),
            "max_ring_dist": float(r_max),
            "decay_scale": float(sigma_lr),
        }

    # Remap to active connected spots (note: any spot with an edge to i is also connected to i
    # because the distance condition r_min < d_ij <= r_max is strictly symmetric!)
    old_to_new = np.full(N, -1, dtype=np.int32)
    old_to_new[active_idx] = np.arange(N_act, dtype=np.int32)

    all_r = np.concatenate(row_indices_chunks)
    all_c = np.concatenate(col_indices_chunks)
    all_v = np.concatenate(val_chunks)

    new_r = old_to_new[all_r]
    new_c = old_to_new[all_c]
    keep_e = (new_r >= 0) & (new_c >= 0)
    new_r = new_r[keep_e]
    new_c = new_c[keep_e]
    all_v = all_v[keep_e]

    # Rows are already sorted in ascending order by chunk construction
    counts_r = np.bincount(new_r, minlength=N_act)
    indptr = np.empty(N_act + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts_r, out=indptr[1:])

    # Row-normalize W_0 and apply exact O(nnz * deg) edge-boundary variance equalization:
    # W_m[i, :] = W_0[i, :] / sqrt(W_0[i, :] K_{nbr(i), nbr(i)} W_0[i, :]^T)
    arr_act = arr_c[active_idx]
    w_eq = np.empty_like(all_v, dtype=np.float64)
    for i in range(N_act):
        p0 = int(indptr[i])
        p1 = int(indptr[i + 1])
        if p1 <= p0:
            continue
        nbrs = new_c[p0:p1]
        wi = all_v[p0:p1]
        wi = wi / float(np.sum(wi))
        pts = arr_act[nbrs]
        p2 = np.sum(pts * pts, axis=1)
        d_nbr = np.sqrt(np.maximum(p2[:, None] + p2[None, :] - 2.0 * (pts @ pts.T), 0.0))
        K_nbr = (1.0 + s3 * d_nbr) * np.exp(-s3 * d_nbr)
        v_lag = float(wi @ (K_nbr @ wi))
        w_eq[p0:p1] = wi / math.sqrt(max(v_lag, 1e-12))

    mean_deg = float(np.mean(counts_r)) if N_act > 0 else 0.0
    return {
        "active_idx": active_idx,
        "connected_mask": connected_mask,
        "indptr": indptr,
        "indices": np.ascontiguousarray(new_c, dtype=np.int32),
        "data": np.ascontiguousarray(w_eq, dtype=np.float64),
        "mean_degree": mean_deg,
        "spot_pitch": float(pitch),
        "length_scale": float(ell),
        "max_ring_dist": float(r_max),
        "decay_scale": float(sigma_lr),
    }


def _tiled_lr_product_contrast_quadform(
    coords: np.ndarray,
    length_scale: float,
    W_indptr: np.ndarray,
    W_indices: np.ndarray,
    W_data: np.ndarray,
    Q_1L: np.ndarray,
    Q_1R: np.ndarray,
    G_L: np.ndarray,
    G_R: np.ndarray,
    W_GL: np.ndarray,
    W_GR: np.ndarray,
    v_vecs: np.ndarray,
    *,
    include_homophilic: bool = False,
    tile_size: int = 512,
) -> np.ndarray:
    """Exact memory-bounded tiled quadratic forms ``v^T (S_L o S_R) v`` (or ``+ C o C^T``) (Spec 08.1).

    Evaluates exact full-kernel projected Schur-Hadamard product quadratic forms for all columns
    of ``v_vecs`` in a single symmetric tile pass (``J >= I``) with zero ``N x N`` allocation,
    using spatially compact strip-serpentine ordering for fast BLAS ``DGEMM`` on local paracrine
    neighbor halos (falling back to chunked CSR tile products if any tile halo exceeds 2048).
    """
    arr = np.asarray(coords, dtype=np.float64)
    N = arr.shape[0]
    V_in = np.asarray(v_vecs, dtype=np.float64)
    is_1d = V_in.ndim == 1
    V2 = V_in.reshape(N, 1) if is_1d else V_in
    k_cols = V2.shape[1]
    if N == 0 or k_cols == 0:
        return np.zeros((), dtype=np.float64) if is_1d else np.zeros(k_cols, dtype=np.float64)

    B = max(32, int(tile_size))
    arr_c = arr - _sorted_col_mean(arr)[None, :]
    # Spatially compact serpentine ordering keeps each tile's paracrine halo small
    n_strips = max(1, int(round(math.sqrt(float(N) / float(B)))))
    x0 = arr_c[:, 0]
    x_min, x_max = float(np.min(x0)), float(np.max(x0))
    strip = np.clip(
        np.floor((x0 - x_min) / max(x_max - x_min, 1e-12) * n_strips).astype(np.int64),
        0,
        n_strips - 1,
    )
    y0 = arr_c[:, 1]
    y_key = np.where((strip % 2) == 0, y0, -y0)
    if arr_c.shape[1] >= 3:
        z0 = arr_c[:, 2]
        order = np.lexsort((z0, y_key, strip))
    else:
        order = np.lexsort((y_key, strip))
    inv_order = np.empty(N, dtype=np.int64)
    inv_order[order] = np.arange(N, dtype=np.int64)

    arr_s = np.ascontiguousarray(arr[order])
    Q1L_s = np.ascontiguousarray(Q_1L[order])
    Q1R_s = np.ascontiguousarray(Q_1R[order])
    GR_s = np.ascontiguousarray(G_R[order])
    WGL_s = np.ascontiguousarray(W_GL[order])
    V_s = np.ascontiguousarray(V2[order])

    HL = Q_1L.T @ W_GL
    HR = Q_1R.T @ G_R
    Q1L_HL_s = Q1L_s @ HL
    Q1R_HR_s = Q1R_s @ HR

    if include_homophilic:
        GL_s = np.ascontiguousarray(G_L[order])
        WGR_s = np.ascontiguousarray(W_GR[order])
        H_LR = Q_1L.T @ W_GR
        Q1L_HLR_s = Q1L_s @ H_LR
        Q1R_HLRT_s = Q1R_s @ H_LR.T
    else:
        GL_s = WGR_s = Q1L_HLR_s = Q1R_HLRT_s = None

    # Pre-extract per-tile local neighbor unions and compact sparse/dense W blocks
    tiles: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    for i0 in range(0, N, B):
        i1 = min(N, i0 + B)
        orig_rows = order[i0:i1]
        Bi = i1 - i0
        lens = W_indptr[orig_rows + 1] - W_indptr[orig_rows]
        tot_nnz = int(np.sum(lens))
        loc_ip = np.empty(Bi + 1, dtype=np.int64)
        loc_ip[0] = 0
        np.cumsum(lens, out=loc_ip[1:])
        cols_s = np.empty(tot_nnz, dtype=np.int64)
        vals = np.empty(tot_nnz, dtype=np.float64)
        pos = 0
        for r_orig, ln in zip(orig_rows, lens):
            ln_i = int(ln)
            if ln_i > 0:
                p0 = int(W_indptr[r_orig])
                cols_s[pos : pos + ln_i] = inv_order[W_indices[p0 : p0 + ln_i]]
                vals[pos : pos + ln_i] = W_data[p0 : p0 + ln_i]
                pos += ln_i
        self_s = np.arange(i0, i1, dtype=np.int64)
        union_s = np.union1d(self_s, cols_s)
        pos_self = np.searchsorted(union_s, self_s)
        pos_cols = np.searchsorted(union_s, cols_s)
        if union_s.size <= 2048:
            W_dense: np.ndarray | None = np.zeros((Bi, union_s.size), dtype=np.float64)
            if tot_nnz > 0:
                rows_loc = np.repeat(np.arange(Bi, dtype=np.int64), lens)
                np.add.at(W_dense, (rows_loc, pos_cols), vals)
        else:
            W_dense = None
        tiles.append((i0, i1, union_s, pos_self, W_dense, (loc_ip, pos_cols.astype(np.int32), vals)))

    s3 = _SQRT3 / max(float(length_scale), 1e-12)
    acc = np.zeros(k_cols, dtype=np.float64)
    n_tiles = len(tiles)

    def _matern_block(idx_a: np.ndarray, idx_b: np.ndarray, same: bool) -> np.ndarray:
        d = np.sqrt(_pairwise_sqdist_direct(arr_s[idx_a], arr_s[idx_b]))
        sd = s3 * d
        K_ab = (1.0 + sd) * np.exp(-sd)
        if same:
            np.fill_diagonal(K_ab, 1.0)
        return K_ab

    for ti in range(n_tiles):
        i0, i1, uni_i, ps_i, Wi_dense, csr_i = tiles[ti]
        Bi = i1 - i0
        Vi = V_s[i0:i1]
        for tj in range(ti, n_tiles):
            j0, j1, uni_j, ps_j, Wj_dense, csr_j = tiles[tj]
            Bj = j1 - j0
            if Wi_dense is not None and Wj_dense is not None:
                K_uu = _matern_block(uni_i, uni_j, ti == tj)
                K_ij = K_uu[np.ix_(ps_i, ps_j)]
                W_K = Wi_dense @ K_uu
                WKW = W_K @ Wj_dense.T
                if include_homophilic:
                    WK_ij = W_K[:, ps_j]
                    KW_ji = K_uu[ps_i, :] @ Wj_dense.T
            else:
                # Memory-bounded CSR fallback for adversarial huge-halo W
                K_ij = _matern_block(np.arange(i0, i1, dtype=np.int64), np.arange(j0, j1, dtype=np.int64), ti == tj)
                WKW = np.zeros((Bi, Bj), dtype=np.float64)
                WK_ij = np.zeros((Bi, Bj), dtype=np.float64) if include_homophilic else None
                KW_ji = np.zeros((Bi, Bj), dtype=np.float64) if include_homophilic else None
                ip_i, lc_i, val_i = csr_i
                ip_j, lc_j, val_j = csr_j
                for c0 in range(0, uni_j.size, B):
                    c1 = min(uni_j.size, c0 + B)
                    # Build W_j sub-block for columns [c0:c1] of uni_j
                    mask_j = (lc_j >= c0) & (lc_j < c1)
                    if not np.any(mask_j):
                        continue
                    rows_j_all = np.repeat(np.arange(Bj, dtype=np.int64), np.diff(ip_j))
                    Wj_sub = np.zeros((Bj, c1 - c0), dtype=np.float64)
                    np.add.at(Wj_sub, (rows_j_all[mask_j], lc_j[mask_j] - c0), val_j[mask_j])
                    K_i_sub = _matern_block(uni_i, uni_j[c0:c1], False)
                    WK_sub = _sparse_csr_matmul(ip_i, lc_i, val_i, Bi, K_i_sub)
                    WKW += WK_sub @ Wj_sub.T
                    if include_homophilic and KW_ji is not None:
                        KW_ji += K_i_sub[ps_i, :] @ Wj_sub.T
                if include_homophilic and WK_ij is not None:
                    K_ij_l = _matern_block(uni_i, np.arange(j0, j1, dtype=np.int64), False)
                    WK_ij = _sparse_csr_matmul(ip_i, lc_i, val_i, Bi, K_ij_l)

            S_R = (
                K_ij
                - Q1R_s[i0:i1] @ GR_s[j0:j1].T
                - GR_s[i0:i1] @ Q1R_s[j0:j1].T
                + Q1R_HR_s[i0:i1] @ Q1R_s[j0:j1].T
            )
            S_L = (
                WKW
                - Q1L_s[i0:i1] @ WGL_s[j0:j1].T
                - WGL_s[i0:i1] @ Q1L_s[j0:j1].T
                + Q1L_HL_s[i0:i1] @ Q1L_s[j0:j1].T
            )
            P_ij = S_L * S_R
            if include_homophilic:
                assert GL_s is not None and WGR_s is not None and Q1L_HLR_s is not None and Q1R_HLRT_s is not None
                C_ij = (
                    WK_ij
                    - Q1L_s[i0:i1] @ GL_s[j0:j1].T
                    - WGR_s[i0:i1] @ Q1R_s[j0:j1].T
                    + Q1L_HLR_s[i0:i1] @ Q1R_s[j0:j1].T
                )
                C_ji_T = (
                    KW_ji
                    - GL_s[i0:i1] @ Q1L_s[j0:j1].T
                    - Q1R_s[i0:i1] @ WGR_s[j0:j1].T
                    + Q1R_HLRT_s[i0:i1] @ Q1L_s[j0:j1].T
                )
                P_ij = P_ij + C_ij * C_ji_T

            quad = np.sum(Vi * (P_ij @ V_s[j0:j1]), axis=0)
            acc += quad if ti == tj else (2.0 * quad)

    return float(acc[0]) if is_1d else acc


def build_lr_product_matern32_spectral_basis(
    coords: np.ndarray,
    Q0_base: np.ndarray,
    t_m: np.ndarray,
    W_indptr: np.ndarray,
    W_indices: np.ndarray,
    W_data: np.ndarray,
    *,
    length_scale_mult: float = 4.0,
    spot_pitch: float | None = None,
    max_rank: int = 128,
    nystrom_threshold: int = 1500,
    nystrom_landmarks: int | None = None,
    mean_degree: float | None = None,
    allow_homophilic: bool = False,
    use_exact_product_rayleigh: bool = True,
    return_mc_factor: bool = False,
    mc_exact_max_n: int = 4096,
) -> dict[str, Any]:
    """Construct Spec 07.6 / v5.0 Spec 08.1 pair-independent projected Schur-product Matern spectral basis.

    Computes:
      1. Lag-expanded sender projector ``A_{L,m} = I - Q_{1,L,m} Q_{1,L,m}^T`` with
         ``Q_{1,L,m} = orth([Q_{0,m}, W_m Q_{0,m}, u_{t,m}, W_m u_{t,m}])`` and receiver
         projector ``A_{R,m} = I - Q_{1,R,m} Q_{1,R,m}^T`` with ``Q_{1,R,m} = orth([Q_{0,m}, u_{t,m}])``.
      2. Exact full-kernel same-spot coupling leak vectors ``d_leak_tech = diag(A_L W_m A_R)`` and
         ``d_leak_sp = diag(A_L W_m K_m A_R)``, plus exact ``diag(A_L W K W^T A_L)`` and ``diag(A_R K A_R)``
         on BOTH exact and Nyström branches (Spec 08.1 L1, ``< 1e-13`` precision).
      3. Top-``R`` eigenpairs of ``K_tilde_prod = (I - P_0^{post}) K_{prod,m}^{corr} (I - P_0^{post})``
         plus exact tiled product-kernel contrast Rayleigh variance ``q_tot``, ``q_perp``, exact
         ``rho_perp_exact = max(1, q_perp / (a_perp^2 * lam_perp_bar))``, and Nyström cross-covariance
         guard ``delta_lr_plus = max(0, q_tot - sum_j lam_j a_j^2 - q_perp)`` (Spec 08.1 L2).
      4. When ``return_mc_factor=True``, computes the exact Cholesky factor ``mc_chol`` of
         ``K_m + 1e-10 I`` ONLY when ``N_m <= mc_exact_max_n`` (never fabricating an approximate
         diagonal-Nyström covariance factor); when ``N_m > mc_exact_max_n``, records
         ``mc_exact_available=False`` and ``mc_unavailable_reason="N_exceeds_exact_cholesky_limit"``.
    """
    if (
        isinstance(mc_exact_max_n, (bool, np.bool_))
        or not isinstance(mc_exact_max_n, (int, np.integer))
        or int(mc_exact_max_n) < 1
    ):
        raise ValueError(f"mc_exact_max_n must be a positive integer, got {mc_exact_max_n!r}.")
    arr = np.asarray(coords, dtype=np.float64)
    N_m = arr.shape[0]
    Q0_m = np.asarray(Q0_base, dtype=np.float64)
    if Q0_m.ndim == 1:
        Q0_m = Q0_m.reshape(N_m, 1)
    t_vec = np.asarray(t_m, dtype=np.float64).reshape(N_m)

    t_tilde = t_vec - Q0_m @ (Q0_m.T @ t_vec)
    norm_t_pre = float(np.linalg.norm(t_tilde))
    if norm_t_pre <= 1e-8 * max(1.0, float(np.linalg.norm(t_vec))):
        raise ValueError("Contrast vector t_m is collinear with nuisance basis Q0_m.")
    u_t = t_tilde / norm_t_pre

    # 1. Lag-expanded sender & receiver pre-product orthonormal bases (Spec 07.6.2 Section 2)
    WQ0 = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, Q0_m)
    Wu = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, u_t)
    Q_1L = _orthonormal_basis_cols(np.column_stack([Q0_m, WQ0, u_t, Wu]))
    Q_1R = _orthonormal_basis_cols(np.column_stack([Q0_m, u_t]))

    # 2. Matrix-free exact d_leak_tech = diag(A_L W_m A_R), using diag(W_m) == 0
    WT_Q1L = _sparse_csr_rmatmul_T(W_indptr, W_indices, W_data, N_m, N_m, Q_1L)
    W_Q1R = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, Q_1R)
    M_LR_small = Q_1L.T @ W_Q1R  # (r_1L, r_1R)
    d_leak_tech = (
        -np.sum(Q_1L * WT_Q1L, axis=1)
        - np.sum(W_Q1R * Q_1R, axis=1)
        + np.sum((Q_1L @ M_LR_small) * Q_1R, axis=1)
    )

    pitch = float(spot_pitch) if (spot_pitch is not None and float(spot_pitch) > 0.0) else compute_spot_pitch(arr)
    ell = float(length_scale_mult) * pitch
    s3 = _SQRT3 / max(ell, 1e-12)
    arr_c = arr - _sorted_col_mean(arr)[None, :]
    c2 = np.sum(arr_c * arr_c, axis=1)

    def _post_contrast(Q0_p: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        t_tp = t_vec - Q0_p @ (Q0_p.T @ t_vec)
        nt_p = float(np.linalg.norm(t_tp))
        if nt_p <= 1e-8 * max(1.0, float(np.linalg.norm(t_vec))):
            raise ValueError("Contrast vector t_m is collinear with post-product nuisance basis Q0_post.")
        return t_tp / nt_p, nt_p, t_tp

    def _eig_prod_exact(
        K_corr: np.ndarray,
        Q0_p: np.ndarray,
        d_diag_raw: np.ndarray,
        u_t_p: np.ndarray,
    ) -> dict[str, Any]:
        rank_p = Q0_p.shape[1]
        avail_p = N_m - rank_p
        if avail_p < 8:
            raise ValueError(f"Insufficient post-projection residual spots ({avail_p} < 8).")
        R_tgt = min(int(max_rank), max(1, avail_p - 6))
        Kt = K_corr - Q0_p @ (Q0_p.T @ K_corr)
        Kt = Kt - (Kt @ Q0_p) @ Q0_p.T
        Kt = 0.5 * (Kt + Kt.T)
        tr_kt = float(np.trace(Kt))
        evals, evecs = np.linalg.eigh(Kt)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        pos = evals > 1e-12 * max(float(evals[0]), 1e-30)
        n_pos = int(np.sum(pos))
        R_eff = min(R_tgt, n_pos)
        while R_eff > 1 and R_eff < n_pos and (
            abs(float(evals[R_eff - 1]) - float(evals[R_eff]))
            <= 1e-8 * max(float(evals[R_eff - 1]), 1e-30)
        ):
            R_eff -= 1
        if R_eff == 1 and n_pos > 1 and (
            abs(float(evals[0]) - float(evals[1])) <= 1e-8 * max(float(evals[0]), 1e-30)
        ):
            while R_eff < n_pos and (avail_p - R_eff) > 6 and (
                abs(float(evals[R_eff - 1]) - float(evals[R_eff]))
                <= 1e-8 * max(float(evals[R_eff - 1]), 1e-30)
            ):
                R_eff += 1
        U_p = evecs[:, :R_eff].copy()
        lam_p = evals[:R_eff].copy()
        if R_eff > 0:
            U_p = U_p - Q0_p @ (Q0_p.T @ U_p)
            U_p, _ = np.linalg.qr(U_p, mode="reduced")
            R_eff = U_p.shape[1]
            lam_p = lam_p[:R_eff]
        d_perp_p = max(avail_p - R_eff, 1)
        tail_tr = max(0.0, tr_kt - float(np.sum(lam_p)))
        lam_perp_bar = max(tail_tr / float(d_perp_p), 1e-12)
        lam_last = float(lam_p[-1]) if R_eff > 0 else lam_perp_bar
        rho_perp_edge = max(1.0, lam_last / lam_perp_bar)

        a_p = U_p.T @ u_t_p if R_eff > 0 else np.zeros(0, dtype=np.float64)
        u_t_perp = u_t_p - (U_p @ a_p) if R_eff > 0 else u_t_p
        a_perp2 = max(0.0, 1.0 - float(np.dot(a_p, a_p)))
        q_tot = max(float(u_t_p @ (K_corr @ u_t_p)), 0.0)
        q_perp = max(float(u_t_perp @ (K_corr @ u_t_perp)), 0.0)
        if a_perp2 > 1e-24 and d_perp_p > 1:
            q_perp_unit = q_perp / a_perp2
            tr_perp_res = tail_tr - q_perp_unit
            if tr_perp_res > 1e-12 * max(tail_tr, 1e-12):
                rho_perp_exact = max(1.0, (float(d_perp_p - 1) / tr_perp_res) * q_perp_unit)
            else:
                rho_perp_exact = max(1.0, q_perp_unit / lam_perp_bar)
        elif a_perp2 > 1e-24:
            rho_perp_exact = max(1.0, q_perp / max(a_perp2 * lam_perp_bar, 1e-12))
        else:
            rho_perp_exact = 1.0
        rho_perp_use = rho_perp_exact if use_exact_product_rayleigh else rho_perp_edge
        return {
            "U": np.ascontiguousarray(U_p, dtype=np.float64),
            "eigenvalues": np.ascontiguousarray(lam_p, dtype=np.float64),
            "rank": int(R_eff),
            "rho_perp": float(rho_perp_use),
            "rho_perp_exact": float(rho_perp_exact),
            "rho_perp_spectral_edge": float(rho_perp_edge),
            "q_tot": float(q_tot),
            "q_perp": float(q_perp),
            "tr_kt": float(tr_kt),
            "tr_perp": float(tail_tr),
            "lam_perp_bar": float(lam_perp_bar),
            "delta_lr_plus": 0.0,
            "Q0_post": Q0_p,
            "inv_sqrt_d": 1.0 / np.sqrt(np.maximum(d_diag_raw, 1e-8)),
        }

    def _eig_prod_nystrom(
        K_NL_corr: np.ndarray,
        lm_idx: np.ndarray,
        Q0_p: np.ndarray,
        d_diag_raw: np.ndarray,
        u_t_p: np.ndarray,
        G_L_full: np.ndarray,
        G_R_full: np.ndarray,
        W_GL_full: np.ndarray,
        W_GR_full: np.ndarray,
        *,
        is_hom: bool = False,
    ) -> dict[str, Any]:
        rank_p = Q0_p.shape[1]
        avail_p = N_m - rank_p
        if avail_p < 8:
            raise ValueError(f"Insufficient post-projection residual spots ({avail_p} < 8).")
        R_tgt = min(int(max_rank), max(1, avail_p - 6))
        K_LL_p = 0.5 * (K_NL_corr[lm_idx, :] + K_NL_corr[lm_idx, :].T)
        evL_p, vecL_p = np.linalg.eigh(K_LL_p)
        keepL_p = evL_p > 1e-10 * max(float(evL_p[-1]), 1e-30)
        F_p = K_NL_corr @ (vecL_p[:, keepL_p] / np.sqrt(evL_p[keepL_p])[None, :])
        Ft_p = F_p - Q0_p @ (Q0_p.T @ F_p)
        U_svd, s_svd, _ = np.linalg.svd(Ft_p, full_matrices=False)
        lam_all = s_svd * s_svd
        pos = lam_all > 1e-12 * max(float(lam_all[0]), 1e-30)
        n_pos = int(np.sum(pos))
        R_eff = min(R_tgt, n_pos)
        while R_eff > 1 and R_eff < n_pos and (
            abs(float(lam_all[R_eff - 1]) - float(lam_all[R_eff]))
            <= 1e-8 * max(float(lam_all[R_eff - 1]), 1e-30)
        ):
            R_eff -= 1
        if R_eff == 1 and n_pos > 1 and (
            abs(float(lam_all[0]) - float(lam_all[1])) <= 1e-8 * max(float(lam_all[0]), 1e-30)
        ):
            while R_eff < n_pos and (avail_p - R_eff) > 6 and (
                abs(float(lam_all[R_eff - 1]) - float(lam_all[R_eff]))
                <= 1e-8 * max(float(lam_all[R_eff - 1]), 1e-30)
            ):
                R_eff += 1
        U_p = U_svd[:, :R_eff].copy()
        lam_p = lam_all[:R_eff].copy()
        if R_eff > 0:
            U_p = U_p - Q0_p @ (Q0_p.T @ U_p)
            U_p, _ = np.linalg.qr(U_p, mode="reduced")
            R_eff = U_p.shape[1]
            lam_p = lam_p[:R_eff]
        d_perp_p = max(avail_p - R_eff, 1)
        inv_sd = 1.0 / np.sqrt(np.maximum(d_diag_raw, 1e-8))
        tr_diag = float(np.sum(d_diag_raw / np.maximum(d_diag_raw, 1e-8)))

        # Spec 08.1 (L2 / CosMx Power Unlock): Exact tiled full product-kernel Rayleigh forms
        a_p = U_p.T @ u_t_p if R_eff > 0 else np.zeros(0, dtype=np.float64)
        u_t_perp = u_t_p - (U_p @ a_p) if R_eff > 0 else u_t_p
        a_perp2 = max(0.0, 1.0 - float(np.dot(a_p, a_p)))

        v_cols = [
            (inv_sd * u_t_p)[:, None],
            (inv_sd * u_t_perp)[:, None],
            inv_sd[:, None] * Q0_p,
        ]
        if R_eff > 0:
            v_cols.append(inv_sd[:, None] * U_p)
        V_pack = np.hstack(v_cols)
        quads = _tiled_lr_product_contrast_quadform(
            arr,
            ell,
            W_indptr,
            W_indices,
            W_data,
            Q_1L,
            Q_1R,
            G_L_full,
            G_R_full,
            W_GL_full,
            W_GR_full,
            V_pack,
            include_homophilic=is_hom,
            tile_size=512,
        )
        q_tot = max(float(quads[0]), 0.0)
        q_perp = max(float(quads[1]), 0.0)
        tr_q0 = max(float(np.sum(quads[2 : 2 + rank_p])), 0.0)
        tr_U = max(float(np.sum(quads[2 + rank_p :])), 0.0) if R_eff > 0 else 0.0

        tr_kt = max(tr_U, tr_diag - tr_q0)
        tail_tr = max(0.0, tr_kt - tr_U)
        lam_perp_bar = max(tail_tr / float(d_perp_p), 1e-12)
        lam_last = float(lam_p[-1]) if R_eff > 0 else lam_perp_bar
        rho_perp_edge = max(1.0, lam_last / lam_perp_bar)
        if a_perp2 > 1e-24 and d_perp_p > 1:
            q_perp_unit = q_perp / a_perp2
            tr_perp_res = tail_tr - q_perp_unit
            if tr_perp_res > 1e-12 * max(tail_tr, 1e-12):
                rho_perp_exact = max(1.0, (float(d_perp_p - 1) / tr_perp_res) * q_perp_unit)
            else:
                rho_perp_exact = max(1.0, q_perp_unit / lam_perp_bar)
        elif a_perp2 > 1e-24:
            rho_perp_exact = max(1.0, q_perp / max(a_perp2 * lam_perp_bar, 1e-12))
        else:
            rho_perp_exact = 1.0
        rho_perp_use = rho_perp_exact if use_exact_product_rayleigh else rho_perp_edge
        ret_energy = float(np.sum(lam_p * (a_p * a_p))) if R_eff > 0 else 0.0
        delta_lr_plus = max(0.0, q_tot - ret_energy - q_perp)

        return {
            "U": np.ascontiguousarray(U_p, dtype=np.float64),
            "eigenvalues": np.ascontiguousarray(lam_p, dtype=np.float64),
            "rank": int(R_eff),
            "rho_perp": float(rho_perp_use),
            "rho_perp_exact": float(rho_perp_exact),
            "rho_perp_spectral_edge": float(rho_perp_edge),
            "q_tot": float(q_tot),
            "q_perp": float(q_perp),
            "tr_kt": float(tr_kt),
            "tr_perp": float(tail_tr),
            "lam_perp_bar": float(lam_perp_bar),
            "delta_lr_plus": float(delta_lr_plus),
            "Q0_post": Q0_p,
            "inv_sqrt_d": inv_sd,
        }

    hom_basis: dict[str, Any] | None = None
    mc_factor_info: dict[str, Any] = {}
    if N_m <= int(nystrom_threshold):
        d = np.sqrt(_pairwise_sqdist_direct(arr, arr))
        K_m = (1.0 + s3 * d) * np.exp(-s3 * d)
        np.fill_diagonal(K_m, 1.0)
        if return_mc_factor:
            if N_m <= int(mc_exact_max_n):
                try:
                    mc_factor_info["mc_chol"] = np.linalg.cholesky(
                        K_m + 1e-10 * np.eye(N_m, dtype=np.float64)
                    )
                    mc_factor_info["mc_exact_available"] = True
                except np.linalg.LinAlgError:
                    mc_factor_info["mc_exact_available"] = False
                    mc_factor_info["mc_unavailable_reason"] = "cholesky_failed"
            else:
                mc_factor_info["mc_exact_available"] = False
                mc_factor_info["mc_unavailable_reason"] = "N_exceeds_exact_cholesky_limit"
        WK = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, K_m)
        WKW = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, WK.T).T
        WKW = 0.5 * (WKW + WKW.T)

        # M_L = A_L W K W^T A_L, M_R = A_R K A_R, C_m = A_L W K A_R
        M_L = WKW - Q_1L @ (Q_1L.T @ WKW)
        M_L = M_L - (M_L @ Q_1L) @ Q_1L.T
        M_L = 0.5 * (M_L + M_L.T)

        M_R = K_m - Q_1R @ (Q_1R.T @ K_m)
        M_R = M_R - (M_R @ Q_1R) @ Q_1R.T
        M_R = 0.5 * (M_R + M_R.T)

        C_m = WK - Q_1L @ (Q_1L.T @ WK)
        C_m = C_m - (C_m @ Q_1R) @ Q_1R.T

        d_leak_sp = np.diag(C_m).copy()
        d_prod = np.maximum(np.diag(M_L) * np.diag(M_R), 0.0)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(d_prod, 1e-8))

        Q0_post = _orthonormal_basis_cols(
            np.column_stack([Q0_m, inv_sqrt_d * d_leak_tech, inv_sqrt_d * d_leak_sp])
        )
        u_t_post, norm_t_post, t_tilde_post = _post_contrast(Q0_post)
        K_prod_corr = (M_L * M_R) * (inv_sqrt_d[:, None] * inv_sqrt_d[None, :])
        K_prod_corr = 0.5 * (K_prod_corr + K_prod_corr.T)
        main_b = _eig_prod_exact(K_prod_corr, Q0_post, d_prod, u_t_post)
        used_nystrom = False

        if allow_homophilic:
            K_hom_proj = M_L * M_R + C_m * C_m.T
            d_hom = np.maximum(np.diag(K_hom_proj), 0.0)
            inv_sq_hom = 1.0 / np.sqrt(np.maximum(d_hom, 1e-8))
            Q0_post_hom = _orthonormal_basis_cols(
                np.column_stack([Q0_m, inv_sq_hom * d_leak_tech, inv_sq_hom * d_leak_sp])
            )
            try:
                u_h, nt_h, tt_h = _post_contrast(Q0_post_hom)
                K_hom_corr = K_hom_proj * (inv_sq_hom[:, None] * inv_sq_hom[None, :])
                K_hom_corr = 0.5 * (K_hom_corr + K_hom_corr.T)
                hom_basis = _eig_prod_exact(K_hom_corr, Q0_post_hom, d_hom, u_h)
                hom_basis["u_t_post"] = u_h
                hom_basis["norm_t_post"] = nt_h
                hom_basis["t_tilde_post"] = tt_h
            except ValueError:
                hom_basis = None
    else:
        R_est = min(int(max_rank), max(1, N_m - Q0_m.shape[1] - 8))
        L = (
            min(N_m, int(nystrom_landmarks))
            if nystrom_landmarks is not None
            else min(N_m, max(2 * R_est, 256))
        )
        lm_idx = _select_radial_shell_landmarks(arr_c, c2, L)
        cL = arr[lm_idx]
        dNL = np.sqrt(_pairwise_sqdist_direct(arr, cL))
        K_NL = (1.0 + s3 * dNL) * np.exp(-s3 * dNL)
        K_LL = 0.5 * (K_NL[lm_idx, :] + K_NL[lm_idx, :].T)
        evL, vecL = np.linalg.eigh(K_LL)
        keepL = evL > 1e-10 * max(float(evL[-1]), 1e-30)
        F_m = K_NL @ (vecL[:, keepL] / np.sqrt(evL[keepL])[None, :])  # (N_m, r_L)
        if return_mc_factor:
            if N_m <= int(mc_exact_max_n):
                d_mc = np.sqrt(_pairwise_sqdist_direct(arr, arr))
                K_mc = (1.0 + s3 * d_mc) * np.exp(-s3 * d_mc)
                np.fill_diagonal(K_mc, 1.0)
                try:
                    mc_factor_info["mc_chol"] = np.linalg.cholesky(
                        K_mc + 1e-10 * np.eye(N_m, dtype=np.float64)
                    )
                    mc_factor_info["mc_exact_available"] = True
                except np.linalg.LinAlgError:
                    mc_factor_info["mc_exact_available"] = False
                    mc_factor_info["mc_unavailable_reason"] = "cholesky_failed"
            else:
                mc_factor_info["mc_exact_available"] = False
                mc_factor_info["mc_unavailable_reason"] = "N_exceeds_exact_cholesky_limit"

        WF_m = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, F_m)
        G_L_nys = WF_m - Q_1L @ (Q_1L.T @ WF_m)
        G_R_nys = F_m - Q_1R @ (Q_1R.T @ F_m)

        # Spec 08.1 (L1): Exact full-kernel low-column products G_R = K Q_{1R}, G_L = K W^T Q_{1L}
        # eliminate ALL Nystrom projector-difference leakage (< 1e-13 vs dense N x N!).
        r_1R = Q_1R.shape[1]
        KV_lr = _tiled_matern32_matvec(arr, ell, np.hstack([Q_1R, WT_Q1L]), tile_size=512)
        G_R_full = KV_lr[:, :r_1R]
        G_L_full = KV_lr[:, r_1R:]
        W_GR = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, G_R_full)
        W_GL = _sparse_csr_matmul(W_indptr, W_indices, W_data, N_m, G_L_full)

        # Exact O(nnz(W)) diag(W K) and memory-bounded exact diag(W K W^T)
        edge_rows = np.repeat(np.arange(N_m, dtype=np.int64), np.diff(W_indptr))
        edge_diff = arr[edge_rows] - arr[W_indices]
        edge_dist = np.sqrt(np.maximum(np.sum(edge_diff * edge_diff, axis=1), 0.0))
        edge_k = (1.0 + s3 * edge_dist) * np.exp(-s3 * edge_dist)
        diag_WK_exact = np.bincount(edge_rows, weights=W_data * edge_k, minlength=N_m)

        diag_WKW_exact = np.zeros(N_m, dtype=np.float64)
        for i in range(N_m):
            p0 = int(W_indptr[i])
            p1 = int(W_indptr[i + 1])
            if p1 <= p0:
                continue
            nbrs = W_indices[p0:p1]
            wi = W_data[p0:p1]
            pts = arr[nbrs]
            if nbrs.size <= 512:
                d_n = np.sqrt(_pairwise_sqdist_direct(pts, pts))
                K_n = (1.0 + s3 * d_n) * np.exp(-s3 * d_n)
                np.fill_diagonal(K_n, 1.0)
                diag_WKW_exact[i] = float(wi @ (K_n @ wi))
            else:
                Kw_i = _tiled_matern32_matvec(pts, ell, wi, tile_size=512)
                diag_WKW_exact[i] = float(np.dot(wi, Kw_i))

        H_LR_small = Q_1L.T @ W_GR
        d_leak_sp = (
            diag_WK_exact
            - np.sum(Q_1L * G_L_full, axis=1)
            - np.sum(W_GR * Q_1R, axis=1)
            + np.sum((Q_1L @ H_LR_small) * Q_1R, axis=1)
        )
        H_L_small = Q_1L.T @ W_GL
        H_R_small = Q_1R.T @ G_R_full
        diag_ML = np.maximum(
            diag_WKW_exact
            - 2.0 * np.sum(Q_1L * W_GL, axis=1)
            + np.sum((Q_1L @ H_L_small) * Q_1L, axis=1),
            0.0,
        )
        diag_MR = np.maximum(
            1.0
            - 2.0 * np.sum(Q_1R * G_R_full, axis=1)
            + np.sum((Q_1R @ H_R_small) * Q_1R, axis=1),
            0.0,
        )
        d_prod = np.maximum(diag_ML * diag_MR, 0.0)
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(d_prod, 1e-8))
        Q0_post = _orthonormal_basis_cols(
            np.column_stack([Q0_m, inv_sqrt_d * d_leak_tech, inv_sqrt_d * d_leak_sp])
        )
        u_t_post, norm_t_post, t_tilde_post = _post_contrast(Q0_post)
        K_NL_prod = (G_L_nys @ G_L_nys[lm_idx].T) * (G_R_nys @ G_R_nys[lm_idx].T)
        K_NL_corr = K_NL_prod * (inv_sqrt_d[:, None] * inv_sqrt_d[lm_idx][None, :])
        main_b = _eig_prod_nystrom(
            K_NL_corr,
            lm_idx,
            Q0_post,
            d_prod,
            u_t_post,
            G_L_full,
            G_R_full,
            W_GL,
            W_GR,
            is_hom=False,
        )
        used_nystrom = True

        if allow_homophilic:
            d_hom = np.maximum(d_prod + d_leak_sp * d_leak_sp, 0.0)
            inv_sq_hom = 1.0 / np.sqrt(np.maximum(d_hom, 1e-8))
            Q0_post_hom = _orthonormal_basis_cols(
                np.column_stack([Q0_m, inv_sq_hom * d_leak_tech, inv_sq_hom * d_leak_sp])
            )
            try:
                u_h, nt_h, tt_h = _post_contrast(Q0_post_hom)
                C_NL = G_L_nys @ G_R_nys[lm_idx].T
                C_LN = G_R_nys @ G_L_nys[lm_idx].T
                K_NL_hom = (K_NL_prod + C_NL * C_LN) * (
                    inv_sq_hom[:, None] * inv_sq_hom[lm_idx][None, :]
                )
                hom_basis = _eig_prod_nystrom(
                    K_NL_hom,
                    lm_idx,
                    Q0_post_hom,
                    d_hom,
                    u_h,
                    G_L_full,
                    G_R_full,
                    W_GL,
                    W_GR,
                    is_hom=True,
                )
                hom_basis["u_t_post"] = u_h
                hom_basis["norm_t_post"] = nt_h
                hom_basis["t_tilde_post"] = tt_h
            except ValueError:
                hom_basis = None

    Q0_post_use = main_b["Q0_post"]
    eff_deg = float(mean_degree) if mean_degree is not None else float(W_data.size) / max(float(N_m), 1.0)
    out: dict[str, Any] = {
        "U": main_b["U"],
        "eigenvalues": main_b["eigenvalues"],
        "rank": main_b["rank"],
        "rho_perp": main_b["rho_perp"],
        "rho_perp_exact": main_b["rho_perp_exact"],
        "rho_perp_spectral_edge": main_b["rho_perp_spectral_edge"],
        "q_tot": main_b["q_tot"],
        "q_perp": main_b["q_perp"],
        "tr_kt": main_b["tr_kt"],
        "tr_perp": main_b["tr_perp"],
        "lam_perp_bar": main_b["lam_perp_bar"],
        "delta_lr_plus": main_b["delta_lr_plus"],
        "Q_1L": Q_1L,
        "Q_1R": Q_1R,
        "Q0_post": Q0_post_use,
        "inv_sqrt_d": main_b["inv_sqrt_d"],
        "d_leak_tech": d_leak_tech,
        "d_leak_sp": d_leak_sp,
        "d_prod": d_prod,
        "u_t_post": u_t_post,
        "norm_t_post": norm_t_post,
        "t_tilde_post": t_tilde_post,
        "mean_degree": eff_deg,
        "spot_pitch": float(pitch),
        "length_scale": float(ell),
        "used_nystrom": bool(used_nystrom),
    }
    if return_mc_factor:
        out.update(mc_factor_info)
    if hom_basis is not None:
        out["homophilic_basis"] = hom_basis
    return out


def _compute_lr_spectral_variance(
    xi_mat: np.ndarray,
    u_t_post: np.ndarray,
    norm_t_post: float,
    U: np.ndarray,
    eigenvalues: np.ndarray,
    rank_q0_post: int,
    *,
    mean_degree: float,
    rho_perp: float = 1.0,
    delta_lr_plus: float = 0.0,
    q_tot: float | None = None,
    tr_kt: float | None = None,
    band_width: int = 8,
    spectral_weighting: str = "matern",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contrast-orthogonal spectral variance for L-R product fields with IPR-kurtosis band DF (Spec 08.1 S4/L2)."""
    R_arr = np.asarray(xi_mat, dtype=np.float64)
    if R_arr.ndim == 1:
        R_arr = R_arr.reshape(1, -1)
    M, N_m = R_arr.shape
    R_eff = U.shape[1]
    d_perp = N_m - int(rank_q0_post) - R_eff
    if d_perp < 2:
        raise ValueError(f"Insufficient L-R complement dimension d_perp={d_perp} (< 2).")

    use_matern_w = spectral_weighting == "matern"
    a_raw = U.T @ u_t_post if R_eff > 0 else np.zeros(0, dtype=np.float64)
    init_bands = _partition_frequency_bands(R_eff, band_width=band_width, eigenvalues=eigenvalues)
    # Spec 08.1 (S4): Merge adjacent narrow bands whenever d_b - q_b < 4 without truncating E_b
    merged_bands = _merge_narrow_spectral_bands(
        init_bands, a_raw, eigenvalues, use_matern_w, min_df=4
    )
    if not merged_bands and R_eff > 0:
        R_eff_used = 0
        U_used = np.zeros((N_m, 0), dtype=np.float64)
        a_all = np.zeros(0, dtype=np.float64)
        C_all = np.zeros((M, 0), dtype=np.float64)
        d_perp = N_m - int(rank_q0_post)
    else:
        R_eff_used = R_eff
        U_used = U
        a_all = a_raw
        C_all = R_arr @ U_used if R_eff_used > 0 else np.zeros((M, 0), dtype=np.float64)

    dot_u = R_arr @ u_t_post
    r_norm2 = np.sum(R_arr * R_arr, axis=1)

    theta_m = dot_u / float(norm_t_post)
    var_sum = np.zeros(M, dtype=np.float64)
    denom_ws = np.zeros(M, dtype=np.float64)

    band_s2: list[np.ndarray] = []
    band_ab2: list[float] = []
    band_df: list[float] = []
    band_df_eff: list[float] = []
    for b0, b1, E_b, M_b in merged_bands:
        d_b = b1 - b0
        if use_matern_w:
            sq_l = np.sqrt(np.maximum(eigenvalues[b0:b1], 1e-30))
            C_b = C_all[:, b0:b1] / sq_l[None, :]
        else:
            C_b = C_all[:, b0:b1]
        a_b2 = max(float(M_b[0, 0]), 0.0)
        q_b = E_b.shape[1]
        df_b = float(max(d_b - q_b, 1))
        c_b2 = np.sum(C_b * C_b, axis=1)
        if q_b > 0:
            proj_b = C_b @ E_b
            s2_b = np.maximum(0.0, (c_b2 - np.sum(proj_b * proj_b, axis=1)) / df_b)
        else:
            s2_b = np.maximum(0.0, c_b2 / df_b)

        # Theorem 07.6.1 IPR-kurtosis band effective DF
        U_b = U_used[:, b0:b1]
        ipr_b = float(np.mean(np.sum(U_b * U_b * U_b * U_b, axis=0)))
        df_b_eff = max(2.0, df_b / (1.0 + 3.0 * float(mean_degree) * ipr_b))

        band_s2.append(s2_b)
        band_ab2.append(a_b2)
        band_df.append(df_b)
        band_df_eff.append(df_b_eff)

    F_ret = float(sum(band_df))
    d_lr = max(float(delta_lr_plus), 0.0) if (use_matern_w and F_ret > 0.0) else 0.0
    for s2_b, a_b2, df_b, df_b_eff in zip(band_s2, band_ab2, band_df, band_df_eff):
        w_b = a_b2 + ((df_b / F_ret) * d_lr if d_lr > 0.0 else 0.0)
        term = w_b * s2_b
        var_sum += term
        denom_ws += (term * term) / df_b_eff

    a_perp2 = max(0.0, 1.0 - float(np.dot(a_all, a_all)))
    r_perp2 = np.maximum(0.0, r_norm2 - np.sum(C_all * C_all, axis=1))
    if a_perp2 > 1e-24 and d_perp > 1:
        proj_p = (dot_u - C_all @ a_all) / math.sqrt(a_perp2)
        df_p = float(d_perp - 1)
        s2_p = np.maximum(0.0, (r_perp2 - proj_p * proj_p) / df_p)
    else:
        df_p = float(max(d_perp, 1))
        s2_p = np.maximum(0.0, r_perp2 / df_p)
    rho_use = max(1.0, float(rho_perp))
    if R_eff_used == 0 and use_matern_w and q_tot is not None and tr_kt is not None:
        # When S4 band merging moves all retained modes into the complement, recompute the exact
        # whole-space post-removal Rayleigh multiplier (N - r0 - 1) * q_tot / (tr(K_t) - q_tot).
        q_t_val = max(float(q_tot), 0.0)
        tr_res_all = float(tr_kt) - q_t_val
        if tr_res_all > 1e-12 * max(float(tr_kt), 1e-12):
            rho_use = max(1.0, (df_p / tr_res_all) * q_t_val)
    term_p = a_perp2 * rho_use * s2_p
    var_sum += term_p
    denom_ws += (term_p * term_p) / df_p

    nt2 = float(norm_t_post) * float(norm_t_post)
    return theta_m, var_sum / nt2, denom_ws / (nt2 * nt2)


def run_spatial_lr_niche_cr2(
    counts: Any,
    coords: np.ndarray,
    lr_pairs: Sequence[tuple[int | str, int | str]],
    *,
    donor_ids: Any | None = None,
    section_ids: Any | None = None,
    domain_labels: Any | None = None,
    target_domain: Any | None = None,
    reference_domain: Any | None = None,
    gradient_values: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    size_factors: np.ndarray | None = None,
    background_covariate: Any | None = None,
    gene_names: Sequence[str] | None = None,
    decay_scale: float | None = None,
    apply_tanh: bool = False,
    standardize_gradient: bool = False,
    registered_3d: bool = False,
    matern_max_rank: int = 128,
    matern_length_scale_mult: float = 4.0,
    max_ring_mult: float = 2.5,
    decay_mult: float = 1.5,
    min_ring_dist: float = 0.0,
    spectral_band_width: int = 8,
    spectral_weighting: str = "matern",
    nystrom_threshold: int = 1500,
    nystrom_landmarks: int | None = None,
    r: int | None = None,
    conjunction_method: str = "bonferroni",
    alpha: float = 0.05,
    min_spots_expressed: int = 5,
    require_marginal_presence: bool = True,
    allow_homophilic: bool = False,
    use_exact_product_rayleigh: bool = True,
    lr_calibration: str = "analytic",
    mc_draws: int = 999,
    mc_seed: int = 0,
    mc_exact_max_n: int = 4096,
    pair_chunk_size: int = 256,
) -> dict[str, Any]:
    """Spec 07.6 / v5.0 Spec 08.1 donor-replicated spatial ligand-receptor paracrine niche co-gradient test.

    Tests directional paracrine L-R co-gradient signaling across ``r``-of-``P`` independent
    biological donors with:
      1. Strictly self-excluded (``W_ii = 0``), edge-homoskedastic neighbor-ring operator ``W_m``;
      2. Lag-expanded sender pre-projection ``A_{L,m}`` annihilating raw ligand gradient leakage;
      3. Exact full-kernel ``D_{prod,m}^{-1/2}``-scaled deterministic same-spot coupling vectors in ``Q_{0,m}^{post}``;
      4. Pair-independent projected Schur-Hadamard product kernel ``K_{prod,m}^{corr}`` with
         IPR-kurtosis band DF, exact tiled product-kernel contrast Rayleigh variance, and optional
         exchangeable fixed-geometry dual-field Monte Carlo rank calibration (``lr_calibration="mc_field"``,
         using exact Cholesky sampling up to ``mc_exact_max_n`` spots per block and cleanly falling back
         to exact analytical Spec 08.1 tiled-Rayleigh calibration with a ``UserWarning`` when
         ``N > mc_exact_max_n``);
      5. Directional Benjamini-Heller partial conjunction, marginal co-activation vs mutual
         co-depletion screening, cistronic correlation flagging, optional label-blind optical
         ``background_covariate``, and Layer 2 ``DonorEvidence``.
    """
    if spectral_weighting not in ("matern", "uniform"):
        raise ValueError(
            f"spectral_weighting must be 'matern' or 'uniform', got {spectral_weighting!r}."
        )
    if conjunction_method not in ("bonferroni", "simes", "fisher"):
        raise ValueError(
            f"conjunction_method must be 'bonferroni', 'simes', or 'fisher', got {conjunction_method!r}."
        )
    if lr_calibration not in ("analytic", "mc_field"):
        raise ValueError(
            f"lr_calibration must be 'analytic' or 'mc_field', got {lr_calibration!r}."
        )
    if (
        isinstance(mc_exact_max_n, (bool, np.bool_))
        or not isinstance(mc_exact_max_n, (int, np.integer))
        or int(mc_exact_max_n) < 1
    ):
        raise ValueError(f"mc_exact_max_n must be a positive integer, got {mc_exact_max_n!r}.")
    if lr_calibration == "mc_field":
        if (
            isinstance(mc_draws, (bool, np.bool_))
            or not isinstance(mc_draws, (int, np.integer))
            or int(mc_draws) < 19
        ):
            raise ValueError(f"mc_draws must be an integer >= 19, got {mc_draws!r}.")
        if isinstance(mc_seed, (bool, np.bool_)) or not isinstance(mc_seed, (int, np.integer)):
            raise ValueError(f"mc_seed must be an integer, got {mc_seed!r}.")
    pairs_list = list(lr_pairs)
    M_lr = len(pairs_list)
    if M_lr == 0:
        raise ValueError("lr_pairs must contain at least one (ligand, receptor) pair.")

    G, N_all, _ = _extract_counts_shape(counts)
    if N_all < 2:
        raise ValueError(f"run_spatial_lr_niche_cr2 requires at least 2 spots, got N={N_all}.")

    if _is_anndata_like(counts):
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]
        if isinstance(section_ids, str):
            section_ids = counts.obs[section_ids]
        if isinstance(domain_labels, str):
            domain_labels = counts.obs[domain_labels]
        if isinstance(gradient_values, str):
            gradient_values = np.asarray(counts.obs[gradient_values], dtype=np.float64)
        if gene_names is None and hasattr(counts.var, "index"):
            gene_names = [str(g) for g in counts.var.index]

    coords_all = _validate_coords(coords, N_all, allow_3d=True)
    if registered_3d and coords_all.shape[1] != 3:
        raise ValueError(
            f"registered_3d=True requires 3-D coords of shape (N, 3), got {coords_all.shape}."
        )

    if gene_names is not None:
        all_gene_names = [str(g) for g in gene_names]
        if len(all_gene_names) != G:
            raise ValueError(f"gene_names length ({len(all_gene_names)}) must match G={G}.")
    else:
        all_gene_names = [f"gene_{g}" for g in range(G)]
    g2i = {g: i for i, g in enumerate(all_gene_names)}

    def _resolve_gene(g_ref: int | str) -> tuple[int, str]:
        if isinstance(g_ref, (int, np.integer)) and not isinstance(g_ref, (bool, np.bool_)):
            gi = int(g_ref)
            if gi < 0 or gi >= G:
                raise IndexError(f"Gene index {gi} out of range [0, {G}).")
            return gi, all_gene_names[gi]
        gs = str(g_ref)
        if gs not in g2i:
            raise KeyError(f"Gene {gs!r} not found in gene_names.")
        return g2i[gs], gs

    pair_L_idx = np.empty(M_lr, dtype=np.int64)
    pair_R_idx = np.empty(M_lr, dtype=np.int64)
    pair_names: list[str] = []
    pair_is_hom = np.zeros(M_lr, dtype=bool)
    for p_i, pair in enumerate(pairs_list):
        if len(pair) != 2:
            raise ValueError(f"Each lr_pairs element must be a (ligand, receptor) 2-tuple, got {pair!r}.")
        li, ln = _resolve_gene(pair[0])
        ri, rn = _resolve_gene(pair[1])
        pair_L_idx[p_i] = li
        pair_R_idx[p_i] = ri
        pair_names.append(f"{ln}->{rn}")
        pair_is_hom[p_i] = li == ri

    uniq_genes = np.unique(np.concatenate([pair_L_idx, pair_R_idx]))
    U_g = int(uniq_genes.size)
    g_to_u = {int(g): u for u, g in enumerate(uniq_genes)}
    p_L_u = np.array([g_to_u[int(li)] for li in pair_L_idx], dtype=np.int64)
    p_R_u = np.array([g_to_u[int(ri)] for ri in pair_R_idx], dtype=np.int64)

    contrast_kind: str
    target_label: Any = None
    ref_label: Any = None
    is_target_sub: np.ndarray | None = None
    grad_sub: np.ndarray | None = None

    if gradient_values is not None:
        if target_domain is not None or reference_domain is not None:
            raise ValueError("Cannot specify both gradient_values and target_domain/reference_domain.")
        gv = np.asarray(gradient_values, dtype=np.float64).reshape(-1)
        if gv.shape != (N_all,) or not np.all(np.isfinite(gv)):
            raise ValueError(f"gradient_values must be finite and length N={N_all}.")
        if not (float(np.max(gv)) > float(np.min(gv))):
            raise ValueError("gradient_values must not be constant.")
        col_idx = np.arange(N_all, dtype=np.int64)
        grad_sub = gv
        contrast_kind = "continuous_gradient"
    elif domain_labels is not None:
        col_idx, is_target_sub, target_label, ref_label = _select_niche_subset(
            domain_labels, N_all, target_domain, reference_domain
        )
        contrast_kind = "niche_boundary"
    else:
        raise ValueError("Provide either domain_labels (niche boundary) or gradient_values.")

    N = int(col_idx.size)
    coords_sub = coords_all[col_idx]
    Z_cov = _coerce_covariates(covariates, N_all, col_idx=col_idx)
    bg_sub = _coerce_background_covariate(
        background_covariate, N_all, col_idx=col_idx, counts=counts
    )

    p_cohort = 1
    if donor_ids is not None:
        coh_levels, _ = factor_ids(donor_ids, "donor_ids")
        p_cohort = len(coh_levels)
    elif section_ids is not None:
        coh_levels, _ = factor_ids(section_ids, "section_ids")
        p_cohort = len(coh_levels)

    don_in = None if donor_ids is None else np.asarray(donor_ids)[col_idx]
    sec_in = None if section_ids is None else np.asarray(section_ids)[col_idx]
    donor_levels, don_codes, section_levels, sec_codes = _resolve_donor_section_hierarchy(
        N, don_in, sec_in
    )
    P = len(donor_levels)
    r_eff = (
        r
        if r is not None
        else (min(P, max(2, math.ceil((2 * p_cohort) / 3.0))) if p_cohort >= 2 else 1)
    )
    if r is None and p_cohort > P and max(2, math.ceil((2 * p_cohort) / 3.0)) > P:
        r_eff = max(2, math.ceil((2 * p_cohort) / 3.0))

    indptr, indices, data, G_csr, N_csr, _ = _as_csr_buffers(counts, col_idx=col_idx)
    assert G_csr == G and N_csr == N
    valid_gene_rows = _valid_csr_rows_strict(indptr, data, G)

    # Strictly label-blind spot size factors from FULL count matrix
    if size_factors is not None:
        sf_all = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_all.shape != (N_all,) or not np.all(np.isfinite(sf_all)) or np.any(sf_all <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N_all}.")
        sf_sub = sf_all[col_idx].copy()
    else:
        lib = _csr_col_sums(indptr, indices, data, G, N, valid_rows=valid_gene_rows)
        pos_lib = lib[lib > 0.0]
        med_lib = float(np.median(pos_lib)) if pos_lib.size > 0 else 1.0
        sf_sub = np.maximum(lib, 1.0) / max(med_lib, 1.0)

    # Extract dense (U_g, N) count submatrix ONLY for unique L-R genes (ultra-fast, minimal RAM!)
    Y_uniq = np.zeros((U_g, N), dtype=np.float64)
    uniq_valid = np.zeros(U_g, dtype=bool)
    for u_i, g_i in enumerate(uniq_genes):
        g_int = int(g_i)
        row_u = _csr_row_block_dense(indptr, indices, data, g_int, g_int + 1, N)[0]
        uniq_valid[u_i] = bool(valid_gene_rows[g_int]) and bool(np.all(np.isfinite(row_u) & (row_u >= 0.0)))
        if uniq_valid[u_i]:
            Y_uniq[u_i] = row_u

    block_defs: list[tuple[int, str, np.ndarray]] = []
    if registered_3d:
        for d_idx, d_lvl in enumerate(donor_levels):
            idx_b = np.flatnonzero(don_codes == d_idx)
            block_defs.append((d_idx, f"donor3d:{d_lvl}", idx_b))
    else:
        for s_idx, s_lvl in enumerate(section_levels):
            idx_b = np.flatnonzero(sec_codes == s_idx)
            d_idx = int(don_codes[idx_b[0]])
            block_defs.append((d_idx, str(s_lvl), idx_b))

    donor_sec_thetas: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_vars: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_dws: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_weights: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_active_mask: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_rho_sp: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_zL_pos: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_zR_pos: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_zL_neg: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_zR_neg: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_detL_pos: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_detR_pos: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_detL_neg: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_detR_neg: list[list[np.ndarray]] = [[] for _ in range(P)]
    donor_sec_nspots: list[list[int]] = [[] for _ in range(P)]
    donor_sec_mc_th: list[list[np.ndarray | None]] = [[] for _ in range(P)]
    donor_sec_mc_v: list[list[np.ndarray | None]] = [[] for _ in range(P)]
    donor_sec_mc_th_hom: list[list[np.ndarray | None]] = [[] for _ in range(P)]
    donor_sec_mc_v_hom: list[list[np.ndarray | None]] = [[] for _ in range(P)]
    donor_n_obs = np.zeros(P, dtype=np.int64)
    donor_n_obs_pair = np.zeros((P, M_lr), dtype=np.int64)
    block_diagnostics: dict[str, dict[str, Any]] = {}

    has_any_hom = bool(np.any(pair_is_hom))
    min_expr = max(1, int(min_spots_expressed))

    for blk_idx, (d_idx, b_name, idx_b) in enumerate(block_defs):
        N_raw = int(idx_b.size)
        if N_raw < 24:
            warnings.warn(
                f"Block {b_name!r} has only {N_raw} spots (< 24 required for L-R spectral bands); skipping.",
                UserWarning,
                stacklevel=2,
            )
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_raw,
                "active": False,
                "reason": "insufficient_spots_lt_24",
            }
            continue

        c_raw = coords_sub[idx_b]
        ring = build_paracrine_ring_operator(
            c_raw,
            length_scale_mult=matern_length_scale_mult,
            max_ring_mult=max_ring_mult,
            decay_mult=decay_mult,
            min_ring_dist=min_ring_dist,
        )
        act_local = ring["active_idx"]
        N_m = int(act_local.size)
        if N_m < 24:
            warnings.warn(
                f"Block {b_name!r} has only {N_m} connected paracrine spots (< 24); skipping.",
                UserWarning,
                stacklevel=2,
            )
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_raw,
                "n_connected": N_m,
                "active": False,
                "reason": "insufficient_connected_spots",
            }
            continue

        idx_act = idx_b[act_local]
        c_m = coords_sub[idx_act]
        sf_m = sf_sub[idx_act].copy()
        sf_mean = float(np.mean(sf_m))
        if sf_mean > 0.0:
            sf_m /= sf_mean
        sf_sum = float(np.sum(sf_m))
        bg_m: np.ndarray | None = None
        if bg_sub is not None:
            bg_m = bg_sub[idx_act].copy()
            bg_mean = float(np.mean(bg_m))
            if bg_mean > 0.0:
                bg_m /= bg_mean

        # Construct Q0_m: intercept + standardized log(s_i) (+ (log s_i)^2 when N_m >= 40) + 3D sec FE + covariates
        nuis_cols: list[np.ndarray] = [np.ones((N_m, 1), dtype=np.float64)]
        log_s = np.log(np.maximum(sf_m, 1e-12))
        log_s_sd = float(np.std(log_s))
        if log_s_sd > 1e-10:
            ls_z = (log_s - float(np.mean(log_s))) / log_s_sd
            nuis_cols.append(ls_z[:, None])
            if N_m >= 40:
                nuis_cols.append((ls_z * ls_z)[:, None])
        if registered_3d:
            sec_m = sec_codes[idx_act]
            uniq_sm = np.unique(sec_m)
            if uniq_sm.size >= 2:
                sdum = np.zeros((N_m, uniq_sm.size - 1), dtype=np.float64)
                for j_s, sv in enumerate(uniq_sm[1:]):
                    sdum[:, j_s] = (sec_m == sv).astype(np.float64)
                nuis_cols.append(sdum)
        if Z_cov is not None:
            nuis_cols.append(Z_cov[idx_act])
        Q0_m = _orthonormal_basis_cols(np.hstack(nuis_cols))

        if N_m - Q0_m.shape[1] < 24:
            warnings.warn(
                f"Block {b_name!r} has < 24 residual spots after nuisance adjustment; skipping.",
                UserWarning,
                stacklevel=2,
            )
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "reason": "insufficient_residual_spots",
            }
            continue

        # Contrast vector t_m on active connected spots
        if contrast_kind == "niche_boundary":
            assert is_target_sub is not None
            it_m = is_target_sub[idx_act]
            if int(np.sum(it_m)) < 2 or (N_m - int(np.sum(it_m))) < 2:
                block_diagnostics[b_name] = {
                    "donor": str(donor_levels[d_idx]),
                    "n_spots": N_m,
                    "active": False,
                    "reason": "missing_niche_arm",
                }
                continue
            sd_info = compute_signed_boundary_distance(c_m, it_m, decay_scale=decay_scale)
            t_m = sd_info["t_lin"]
        else:
            assert grad_sub is not None
            g_m = grad_sub[idx_act].astype(np.float64, copy=True)
            if apply_tanh:
                g_c = g_m - float(np.median(g_m))
                sc_g = float(decay_scale) if decay_scale is not None else max(float(np.std(g_c)), 1e-12)
                t_m = np.tanh(g_c / max(sc_g, 1e-12))
            elif standardize_gradient:
                sd_g = float(np.std(g_m))
                t_m = (g_m - float(np.mean(g_m))) / sd_g if sd_g > 1e-12 else np.zeros(N_m)
            else:
                t_m = g_m

        try:
            lr_basis = build_lr_product_matern32_spectral_basis(
                c_m,
                Q0_m,
                t_m,
                ring["indptr"],
                ring["indices"],
                ring["data"],
                length_scale_mult=matern_length_scale_mult,
                spot_pitch=ring["spot_pitch"],
                max_rank=matern_max_rank,
                nystrom_threshold=nystrom_threshold,
                nystrom_landmarks=nystrom_landmarks,
                mean_degree=ring["mean_degree"],
                allow_homophilic=(allow_homophilic and has_any_hom),
                use_exact_product_rayleigh=use_exact_product_rayleigh,
                return_mc_factor=(lr_calibration == "mc_field"),
                mc_exact_max_n=int(mc_exact_max_n),
            )
        except ValueError as exc:
            block_diagnostics[b_name] = {
                "donor": str(donor_levels[d_idx]),
                "n_spots": N_m,
                "active": False,
                "reason": str(exc),
            }
            continue

        Q_1L = lr_basis["Q_1L"]
        Q_1R = lr_basis["Q_1R"]
        Q0_post = lr_basis["Q0_post"]
        inv_sqrt_d = lr_basis["inv_sqrt_d"]
        U_prod = lr_basis["U"]
        lam_prod = lr_basis["eigenvalues"]
        u_t_post = lr_basis["u_t_post"]
        norm_t_post = lr_basis["norm_t_post"]
        t_tilde_post = lr_basis["t_tilde_post"]
        rho_perp = lr_basis["rho_perp"]
        delta_lr_plus = float(lr_basis.get("delta_lr_plus", 0.0))

        # Standardized zero-mean homoskedastic NB Pearson residuals for unique L-R genes
        Y_blk = Y_uniq[:, idx_act]  # (U_g, N_m)
        n_expr_u = np.sum(Y_blk > 0.0, axis=1)
        mu_u, pos_fit_u = _fit_null_mean_with_background(
            Y_blk, uniq_valid, sf_m, bg_m, sf_sum=sf_sum
        )
        pos_u = pos_fit_u & (n_expr_u >= min_expr)
        diff_u = Y_blk - mu_u
        num_phi = np.mean(diff_u * diff_u - mu_u, axis=1)
        den_phi = np.maximum(np.mean(mu_u * mu_u, axis=1), 1e-12)
        phi_u = np.clip(num_phi / den_phi, 0.0, 100.0)
        var_u = np.maximum(mu_u * (1.0 + phi_u[:, None] * mu_u), 1e-12)
        Z_u = np.where(pos_u[:, None], diff_u / np.sqrt(var_u), 0.0)  # (U_g, N_m)

        # Niche marginal standardized means & niche detection fractions (before pre-product projection!)
        pos_side = t_tilde_post > 0.0
        neg_side = t_tilde_post < 0.0
        Y_pos_gt0 = Y_blk > 0.0
        z_mean_pos_u = np.mean(Z_u[:, pos_side], axis=1) if np.any(pos_side) else np.zeros(U_g)
        z_mean_neg_u = np.mean(Z_u[:, neg_side], axis=1) if np.any(neg_side) else np.zeros(U_g)
        det_pos_u = np.mean(Y_pos_gt0[:, pos_side], axis=1) if np.any(pos_side) else np.zeros(U_g)
        det_neg_u = np.mean(Y_pos_gt0[:, neg_side], axis=1) if np.any(neg_side) else np.zeros(U_g)
        n_pos_u = np.sum(Y_pos_gt0[:, pos_side], axis=1) if np.any(pos_side) else np.zeros(U_g, dtype=np.int64)
        n_neg_u = np.sum(Y_pos_gt0[:, neg_side], axis=1) if np.any(neg_side) else np.zeros(U_g, dtype=np.int64)

        # Lag-expanded sender projection A_{L,m} W_m Z_u^T and receiver projection A_{R,m} Z_u^T
        Z_T = Z_u.T  # (N_m, U_g)
        WZ_T = _sparse_csr_matmul(ring["indptr"], ring["indices"], ring["data"], N_m, Z_T)
        L_lag_T = WZ_T - Q_1L @ (Q_1L.T @ WZ_T)  # (N_m, U_g)
        R_rec_T = Z_T - Q_1R @ (Q_1R.T @ Z_T)    # (N_m, U_g)
        L_lag = np.ascontiguousarray(L_lag_T.T, dtype=np.float64)  # (U_g, N_m)
        R_rec = np.ascontiguousarray(R_rec_T.T, dtype=np.float64)  # (U_g, N_m)

        # Cross-gene residual correlation rho_sp for cistronic subunit flagging (Spec 07.6.3)
        r_norms = np.sqrt(np.maximum(np.sum(R_rec * R_rec, axis=1), 1e-30))
        R_unit = R_rec / r_norms[:, None]

        pair_active_m = pos_u[p_L_u] & pos_u[p_R_u] & (allow_homophilic | (~pair_is_hom))
        th_m = np.full(M_lr, np.nan, dtype=np.float64)
        v_m = np.full(M_lr, np.nan, dtype=np.float64)
        dws_m = np.full(M_lr, np.nan, dtype=np.float64)
        rho_sp_m = np.full(M_lr, np.nan, dtype=np.float64)

        # Evaluate non-homophilic active pairs in chunks
        nonhom_idx = np.flatnonzero(pair_active_m & (~pair_is_hom))
        for p0 in range(0, nonhom_idx.size, pair_chunk_size):
            sub = nonhom_idx[p0 : p0 + pair_chunk_size]
            lu = p_L_u[sub]
            ru = p_R_u[sub]
            rho_sp_m[sub] = np.sum(R_unit[lu] * R_unit[ru], axis=1)
            xi_raw = (L_lag[lu] * R_rec[ru]) * inv_sqrt_d[None, :]
            xi_proj = xi_raw - (xi_raw @ Q0_post) @ Q0_post.T
            tc, vc, dwc = _compute_lr_spectral_variance(
                xi_proj,
                u_t_post,
                norm_t_post,
                U_prod,
                lam_prod,
                Q0_post.shape[1],
                mean_degree=ring["mean_degree"],
                rho_perp=rho_perp,
                delta_lr_plus=delta_lr_plus,
                q_tot=float(lr_basis["q_tot"]),
                tr_kt=float(lr_basis["tr_kt"]),
                band_width=spectral_band_width,
                spectral_weighting=spectral_weighting,
            )
            th_m[sub] = tc
            v_m[sub] = vc
            dws_m[sub] = dwc

        # Evaluate homophilic pairs (L == R) if allow_homophilic=True
        hom_idx = np.flatnonzero(pair_active_m & pair_is_hom)
        w_pair_m = np.full(M_lr, norm_t_post * norm_t_post, dtype=np.float64)
        zL_pos_m = z_mean_pos_u[p_L_u].copy()
        zR_pos_m = z_mean_pos_u[p_R_u].copy()
        zL_neg_m = z_mean_neg_u[p_L_u].copy()
        zR_neg_m = z_mean_neg_u[p_R_u].copy()
        detL_pos_m = det_pos_u[p_L_u].copy()
        detR_pos_m = det_pos_u[p_R_u].copy()
        detL_neg_m = det_neg_u[p_L_u].copy()
        detR_neg_m = det_neg_u[p_R_u].copy()
        if hom_idx.size > 0 and "homophilic_basis" in lr_basis:
            hb = lr_basis["homophilic_basis"]
            Q0_h = hb["Q0_post"]
            inv_sq_h = hb["inv_sqrt_d"]
            lu = p_L_u[hom_idx]
            ru = p_R_u[hom_idx]
            rho_sp_m[hom_idx] = 1.0
            xi_raw = (L_lag[lu] * R_rec[ru]) * inv_sq_h[None, :]
            xi_proj = xi_raw - (xi_raw @ Q0_h) @ Q0_h.T
            tc, vc, dwc = _compute_lr_spectral_variance(
                xi_proj,
                hb["u_t_post"],
                hb["norm_t_post"],
                hb["U"],
                hb["eigenvalues"],
                Q0_h.shape[1],
                mean_degree=ring["mean_degree"],
                rho_perp=hb["rho_perp"],
                delta_lr_plus=float(hb.get("delta_lr_plus", 0.0)),
                q_tot=float(hb["q_tot"]),
                tr_kt=float(hb["tr_kt"]),
                band_width=spectral_band_width,
                spectral_weighting=spectral_weighting,
            )
            th_m[hom_idx] = tc
            v_m[hom_idx] = vc
            dws_m[hom_idx] = dwc
            w_pair_m[hom_idx] = float(hb["norm_t_post"]) ** 2
            pos_h = hb["t_tilde_post"] > 0.0
            neg_h = hb["t_tilde_post"] < 0.0
            if np.any(pos_h):
                zL_pos_m[hom_idx] = np.mean(Z_u[lu][:, pos_h], axis=1)
                zR_pos_m[hom_idx] = np.mean(Z_u[ru][:, pos_h], axis=1)
                detL_pos_m[hom_idx] = np.mean(Y_pos_gt0[lu][:, pos_h], axis=1)
                detR_pos_m[hom_idx] = np.mean(Y_pos_gt0[ru][:, pos_h], axis=1)
            if np.any(neg_h):
                zL_neg_m[hom_idx] = np.mean(Z_u[lu][:, neg_h], axis=1)
                zR_neg_m[hom_idx] = np.mean(Z_u[ru][:, neg_h], axis=1)
                detL_neg_m[hom_idx] = np.mean(Y_pos_gt0[lu][:, neg_h], axis=1)
                detR_neg_m[hom_idx] = np.mean(Y_pos_gt0[ru][:, neg_h], axis=1)

        # Spec 08.1: Optional exchangeable fixed-geometry dual-field Monte Carlo null draws (shared across pairs!)
        mc_th_blk: np.ndarray | None = None
        mc_v_blk: np.ndarray | None = None
        mc_th_hom_blk: np.ndarray | None = None
        mc_v_hom_blk: np.ndarray | None = None
        mc_field_used_blk = False
        mc_field_fallback_reason_blk: str | None = None
        if lr_calibration == "mc_field":
            mc_chol = lr_basis.get("mc_chol")
            if mc_chol is None:
                mc_field_fallback_reason_blk = str(
                    lr_basis.get("mc_unavailable_reason", "N_exceeds_exact_cholesky_limit")
                )
                if mc_field_fallback_reason_blk == "N_exceeds_exact_cholesky_limit":
                    detail_msg = (
                        f"has N={N_m} > mc_exact_max_n={int(mc_exact_max_n)} "
                        f"({mc_field_fallback_reason_blk})"
                    )
                else:
                    detail_msg = (
                        f"with N={N_m} could not factorize exact kernel "
                        f"({mc_field_fallback_reason_blk})"
                    )
                warnings.warn(
                    f"Block {b_name!r} {detail_msg}; exact Cholesky dual-field MC sampling is "
                    "unavailable, falling back to exact analytical Spec 08.1 tiled-Rayleigh "
                    "calibration for pairs active in this block.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                mc_field_used_blk = True
                B_mc = int(mc_draws)
                rng_mc = np.random.default_rng(np.random.SeedSequence([int(mc_seed), int(blk_idx)]))
                mc_th_blk = np.empty(B_mc, dtype=np.float64)
                mc_v_blk = np.empty(B_mc, dtype=np.float64)
                need_hom_mc = hom_idx.size > 0 and "homophilic_basis" in lr_basis
                if need_hom_mc:
                    mc_th_hom_blk = np.empty(B_mc, dtype=np.float64)
                    mc_v_hom_blk = np.empty(B_mc, dtype=np.float64)
                    hb_mc = lr_basis["homophilic_basis"]
                mc_batch = min(256, B_mc)
                for m0 in range(0, B_mc, mc_batch):
                    m1 = min(B_mc, m0 + mc_batch)
                    bm = m1 - m0
                    R_L_T = mc_chol @ rng_mc.standard_normal((N_m, bm))
                    R_R_T = mc_chol @ rng_mc.standard_normal((N_m, bm))
                    WL_mc = _sparse_csr_matmul(ring["indptr"], ring["indices"], ring["data"], N_m, R_L_T)
                    L_mc_T = WL_mc - Q_1L @ (Q_1L.T @ WL_mc)
                    R_mc_T = R_R_T - Q_1R @ (Q_1R.T @ R_R_T)
                    xi_mc = (L_mc_T.T * R_mc_T.T) * inv_sqrt_d[None, :]
                    xi_mc -= (xi_mc @ Q0_post) @ Q0_post.T
                    tmc, vmc, _ = _compute_lr_spectral_variance(
                        xi_mc,
                        u_t_post,
                        norm_t_post,
                        U_prod,
                        lam_prod,
                        Q0_post.shape[1],
                        mean_degree=ring["mean_degree"],
                        rho_perp=rho_perp,
                        delta_lr_plus=delta_lr_plus,
                        q_tot=float(lr_basis["q_tot"]),
                        tr_kt=float(lr_basis["tr_kt"]),
                        band_width=spectral_band_width,
                        spectral_weighting=spectral_weighting,
                    )
                    mc_th_blk[m0:m1] = tmc
                    mc_v_blk[m0:m1] = vmc
                    if need_hom_mc and mc_th_hom_blk is not None and mc_v_hom_blk is not None:
                        R_hom_T = R_L_T - Q_1R @ (Q_1R.T @ R_L_T)
                        xi_hmc = (L_mc_T.T * R_hom_T.T) * hb_mc["inv_sqrt_d"][None, :]
                        Q0_hmc = hb_mc["Q0_post"]
                        xi_hmc -= (xi_hmc @ Q0_hmc) @ Q0_hmc.T
                        th_h, vh_h, _ = _compute_lr_spectral_variance(
                            xi_hmc,
                            hb_mc["u_t_post"],
                            hb_mc["norm_t_post"],
                            hb_mc["U"],
                            hb_mc["eigenvalues"],
                            Q0_hmc.shape[1],
                            mean_degree=ring["mean_degree"],
                            rho_perp=hb_mc["rho_perp"],
                            delta_lr_plus=float(hb_mc.get("delta_lr_plus", 0.0)),
                            q_tot=float(hb_mc["q_tot"]),
                            tr_kt=float(hb_mc["tr_kt"]),
                            band_width=spectral_band_width,
                            spectral_weighting=spectral_weighting,
                        )
                        mc_th_hom_blk[m0:m1] = th_h
                        mc_v_hom_blk[m0:m1] = vh_h

        donor_sec_thetas[d_idx].append(th_m)
        donor_sec_vars[d_idx].append(v_m)
        donor_sec_dws[d_idx].append(dws_m)
        donor_sec_weights[d_idx].append(w_pair_m)
        donor_sec_active_mask[d_idx].append(pair_active_m)
        donor_sec_rho_sp[d_idx].append(rho_sp_m)
        donor_sec_zL_pos[d_idx].append(zL_pos_m)
        donor_sec_zR_pos[d_idx].append(zR_pos_m)
        donor_sec_zL_neg[d_idx].append(zL_neg_m)
        donor_sec_zR_neg[d_idx].append(zR_neg_m)
        donor_sec_detL_pos[d_idx].append(detL_pos_m)
        donor_sec_detR_pos[d_idx].append(detR_pos_m)
        donor_sec_detL_neg[d_idx].append(detL_neg_m)
        donor_sec_detR_neg[d_idx].append(detR_neg_m)
        donor_sec_nspots[d_idx].append(N_m)
        donor_sec_mc_th[d_idx].append(mc_th_blk)
        donor_sec_mc_v[d_idx].append(mc_v_blk)
        donor_sec_mc_th_hom[d_idx].append(mc_th_hom_blk)
        donor_sec_mc_v_hom[d_idx].append(mc_v_hom_blk)
        donor_n_obs[d_idx] += N_m
        donor_n_obs_pair[d_idx] += np.where(pair_active_m, N_m, 0)

        block_diagnostics[b_name] = {
            "donor": str(donor_levels[d_idx]),
            "n_spots": N_raw,
            "n_connected": N_m,
            "active": True,
            "mean_degree": float(ring["mean_degree"]),
            "spot_pitch": float(ring["spot_pitch"]),
            "matern_length_scale": float(ring["length_scale"]),
            "max_ring_dist": float(ring["max_ring_dist"]),
            "spectral_rank": int(lr_basis["rank"]),
            "rho_perp": float(rho_perp),
            "rho_perp_exact": float(lr_basis["rho_perp_exact"]),
            "rho_perp_spectral_edge": float(lr_basis["rho_perp_spectral_edge"]),
            "q_tot": float(lr_basis["q_tot"]),
            "q_perp": float(lr_basis["q_perp"]),
            "delta_lr_plus": float(delta_lr_plus),
            "used_nystrom": bool(lr_basis["used_nystrom"]),
            "mc_field_used": bool(mc_field_used_blk),
            "mc_field_fallback_reason": mc_field_fallback_reason_blk,
        }

    # Pool sections within biological donor d (identical to Receipt 05 Section 2.3)
    theta_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    se_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    var_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    nu_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    t_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    p_pos_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    p_neg_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    p_two_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    rho_sp_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    zL_pos_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    zR_pos_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    zL_neg_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    zR_neg_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    detL_pos_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    detR_pos_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    detL_neg_d = np.full((P, M_lr), np.nan, dtype=np.float64)
    detR_neg_d = np.full((P, M_lr), np.nan, dtype=np.float64)

    for d_idx in range(P):
        if not donor_sec_thetas[d_idx]:
            continue
        n_sec_d = len(donor_sec_thetas[d_idx])

        # Pair-specific active section pooling (using pair-matched post-projection weights)
        th_tot = np.zeros(M_lr, dtype=np.float64)
        v_tot = np.zeros(M_lr, dtype=np.float64)
        dws_tot = np.zeros(M_lr, dtype=np.float64)
        w_sum_p = np.zeros(M_lr, dtype=np.float64)
        rho_acc = np.zeros(M_lr, dtype=np.float64)
        zlp_acc = np.zeros(M_lr, dtype=np.float64)
        zrp_acc = np.zeros(M_lr, dtype=np.float64)
        zln_acc = np.zeros(M_lr, dtype=np.float64)
        zrn_acc = np.zeros(M_lr, dtype=np.float64)
        dlp_acc = np.zeros(M_lr, dtype=np.float64)
        drp_acc = np.zeros(M_lr, dtype=np.float64)
        dln_acc = np.zeros(M_lr, dtype=np.float64)
        drn_acc = np.zeros(M_lr, dtype=np.float64)

        for s_i in range(n_sec_d):
            act_s = donor_sec_active_mask[d_idx][s_i] & np.isfinite(donor_sec_thetas[d_idx][s_i]) & np.isfinite(donor_sec_vars[d_idx][s_i])
            w_sum_p += np.where(act_s, donor_sec_weights[d_idx][s_i], 0.0)

        has_any_s = w_sum_p > 0.0
        for s_i in range(n_sec_d):
            act_s = donor_sec_active_mask[d_idx][s_i] & np.isfinite(donor_sec_thetas[d_idx][s_i]) & np.isfinite(donor_sec_vars[d_idx][s_i])
            w_m = np.where(act_s & has_any_s, donor_sec_weights[d_idx][s_i] / np.maximum(w_sum_p, 1e-30), 0.0)
            th_s = np.where(act_s, donor_sec_thetas[d_idx][s_i], 0.0)
            v_s = np.where(act_s, donor_sec_vars[d_idx][s_i], 0.0)
            dws_s = np.where(act_s, donor_sec_dws[d_idx][s_i], 0.0)
            th_tot += w_m * th_s
            v_tot += (w_m * w_m) * v_s
            dws_tot += (w_m ** 4) * dws_s
            rho_acc += w_m * np.where(act_s & np.isfinite(donor_sec_rho_sp[d_idx][s_i]), donor_sec_rho_sp[d_idx][s_i], 0.0)
            zlp_acc += w_m * np.where(act_s, donor_sec_zL_pos[d_idx][s_i], 0.0)
            zrp_acc += w_m * np.where(act_s, donor_sec_zR_pos[d_idx][s_i], 0.0)
            zln_acc += w_m * np.where(act_s, donor_sec_zL_neg[d_idx][s_i], 0.0)
            zrn_acc += w_m * np.where(act_s, donor_sec_zR_neg[d_idx][s_i], 0.0)
            dlp_acc += w_m * np.where(act_s, donor_sec_detL_pos[d_idx][s_i], 0.0)
            drp_acc += w_m * np.where(act_s, donor_sec_detR_pos[d_idx][s_i], 0.0)
            dln_acc += w_m * np.where(act_s, donor_sec_detL_neg[d_idx][s_i], 0.0)
            drn_acc += w_m * np.where(act_s, donor_sec_detR_neg[d_idx][s_i], 0.0)

        pos_v = has_any_s & np.isfinite(v_tot) & (v_tot > 0.0) & np.isfinite(dws_tot) & (dws_tot > 0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            se_tot = np.where(pos_v, np.sqrt(np.where(pos_v, v_tot, 1.0)), np.nan)
            sq_dws = np.sqrt(np.where(pos_v, dws_tot, 1.0))
            nu_raw = (np.where(pos_v, v_tot, 0.0) / sq_dws) ** 2
            nu_tot = np.where(pos_v & np.isfinite(nu_raw), np.maximum(nu_raw, 1.0), 1.0)
            t_st = np.where(pos_v, th_tot / np.where(pos_v, se_tot, 1.0), np.nan)
        p2 = np.where(
            pos_v,
            np.asarray(t_sf_two_sided(np.abs(np.where(pos_v, t_st, 0.0)), nu_tot), dtype=np.float64),
            np.nan,
        )
        half_p = 0.5 * np.clip(np.where(np.isfinite(p2), p2, 1.0), 0.0, 1.0)
        pp = np.where(
            pos_v,
            np.where(t_st > 0.0, half_p, np.where(t_st < 0.0, 1.0 - half_p, 0.5)),
            np.nan,
        )
        pn = np.where(
            pos_v,
            np.where(t_st < 0.0, half_p, np.where(t_st > 0.0, 1.0 - half_p, 0.5)),
            np.nan,
        )

        # Spec 08.1: Exchangeable fixed-geometry dual-field Monte Carlo rank calibration
        if lr_calibration == "mc_field" and np.any(pos_v):
            B_mc = int(mc_draws)
            inv_bp1 = 1.0 / float(B_mc + 1)
            # Group active pairs by (is_homophilic, active_section_tuple) so shared null draws
            # are pooled & sorted once per unique geometry mask in O(M_lr * log(B_mc)).
            sec_act_flags = [
                donor_sec_active_mask[d_idx][s_i]
                & np.isfinite(donor_sec_thetas[d_idx][s_i])
                & np.isfinite(donor_sec_vars[d_idx][s_i])
                for s_i in range(n_sec_d)
            ]
            groups_mc: dict[tuple[bool, tuple[int, ...]], list[int]] = {}
            for p_i in np.flatnonzero(pos_v):
                act_secs = tuple(s_i for s_i in range(n_sec_d) if bool(sec_act_flags[s_i][p_i]))
                if not act_secs:
                    continue
                key = (bool(pair_is_hom[p_i]), act_secs)
                groups_mc.setdefault(key, []).append(int(p_i))

            for (is_h_grp, act_secs), p_list in groups_mc.items():
                p_ref = p_list[0]
                mc_th_list = donor_sec_mc_th_hom[d_idx] if is_h_grp else donor_sec_mc_th[d_idx]
                mc_v_list = donor_sec_mc_v_hom[d_idx] if is_h_grp else donor_sec_mc_v[d_idx]
                if any(mc_th_list[s_i] is None or mc_v_list[s_i] is None for s_i in act_secs):
                    continue
                w_raw_g = np.array([float(donor_sec_weights[d_idx][s_i][p_ref]) for s_i in act_secs], dtype=np.float64)
                w_sum_g = float(np.sum(w_raw_g))
                if not (w_sum_g > 0.0):
                    continue
                w_norm_g = w_raw_g / w_sum_g
                th_mc_d = np.zeros(B_mc, dtype=np.float64)
                v_mc_d = np.zeros(B_mc, dtype=np.float64)
                for w_g, s_i in zip(w_norm_g, act_secs):
                    th_s_mc = mc_th_list[s_i]
                    v_s_mc = mc_v_list[s_i]
                    assert th_s_mc is not None and v_s_mc is not None
                    th_mc_d += w_g * th_s_mc
                    v_mc_d += (w_g * w_g) * v_s_mc
                t_mc_d = np.where(v_mc_d > 1e-30, th_mc_d / np.sqrt(np.maximum(v_mc_d, 1e-30)), 0.0)
                t_mc_sorted = np.sort(t_mc_d)
                abs_t_mc_sorted = np.sort(np.abs(t_mc_d))
                p_arr_idx = np.asarray(p_list, dtype=np.int64)
                t_obs = t_st[p_arr_idx]
                n_ge = B_mc - np.searchsorted(t_mc_sorted, t_obs, side="left")
                n_le = np.searchsorted(t_mc_sorted, t_obs, side="right")
                n_abs = B_mc - np.searchsorted(abs_t_mc_sorted, np.abs(t_obs), side="left")
                pp[p_arr_idx] = (1.0 + n_ge) * inv_bp1
                pn[p_arr_idx] = (1.0 + n_le) * inv_bp1
                p2[p_arr_idx] = (1.0 + n_abs) * inv_bp1

        theta_d[d_idx] = np.where(pos_v, th_tot, np.nan)
        var_d[d_idx] = np.where(pos_v, v_tot, np.nan)
        se_d[d_idx] = se_tot
        nu_d[d_idx] = np.where(pos_v, nu_tot, np.nan)
        t_d[d_idx] = t_st
        p_two_d[d_idx] = p2
        p_pos_d[d_idx] = pp
        p_neg_d[d_idx] = pn
        rho_sp_d[d_idx] = np.where(pos_v, rho_acc, np.nan)
        zL_pos_d[d_idx] = np.where(pos_v, zlp_acc, np.nan)
        zR_pos_d[d_idx] = np.where(pos_v, zrp_acc, np.nan)
        zL_neg_d[d_idx] = np.where(pos_v, zln_acc, np.nan)
        zR_neg_d[d_idx] = np.where(pos_v, zrn_acc, np.nan)
        detL_pos_d[d_idx] = np.where(pos_v, dlp_acc, np.nan)
        detR_pos_d[d_idx] = np.where(pos_v, drp_acc, np.nan)
        detL_neg_d[d_idx] = np.where(pos_v, dln_acc, np.nan)
        detR_neg_d[d_idx] = np.where(pos_v, drn_acc, np.nan)

    # Directional Benjamini-Heller partial conjunction across biological donors
    if r_eff > P:
        nan_m = np.full(M_lr, np.nan, dtype=np.float64)
        pc = {
            "p_pc": nan_m.copy(),
            "p_pc_dir": nan_m.copy(),
            "p_pc_pos": nan_m.copy(),
            "p_pc_neg": nan_m.copy(),
            "p_pc_unsigned": nan_m.copy(),
            "q_pc_bh": nan_m.copy(),
            "q_pc_by": nan_m.copy(),
            "direction": np.zeros(M_lr, dtype=np.int8),
            "bidirectional_heterogeneous": np.zeros(M_lr, dtype=bool),
            "n_donors_active": np.sum(np.isfinite(p_pos_d) & np.isfinite(p_neg_d), axis=0).astype(np.int64),
            "testable": np.zeros(M_lr, dtype=bool),
            "r": int(r_eff),
            "P": int(p_cohort),
            "method": conjunction_method,
            "directional": True,
            "alpha": float(alpha),
        }
    else:
        pc = partial_conjunction_donors(
            p_donors=p_two_d,
            p_pos=p_pos_d,
            p_neg=p_neg_d,
            r=r_eff,
            method=conjunction_method,
            alpha=alpha,
        )

    # Marginal co-activation vs mutual co-depletion screening & cistronic correlation flag
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_rho_sp = np.nanmedian(rho_sp_d, axis=0)
        med_zL_pos = np.nanmedian(zL_pos_d, axis=0)
        med_zR_pos = np.nanmedian(zR_pos_d, axis=0)
        med_zL_neg = np.nanmedian(zL_neg_d, axis=0)
        med_zR_neg = np.nanmedian(zR_neg_d, axis=0)

    high_cistronic_corr_flag = np.isfinite(med_rho_sp) & (np.abs(med_rho_sp) > 0.5)
    is_mutual_co_depleted = np.zeros(M_lr, dtype=bool)
    donor_ligand_niche_mean = np.full((P, M_lr), np.nan, dtype=np.float64)
    donor_receptor_niche_mean = np.full((P, M_lr), np.nan, dtype=np.float64)
    donor_ligand_niche_det = np.full((P, M_lr), np.nan, dtype=np.float64)
    donor_receptor_niche_det = np.full((P, M_lr), np.nan, dtype=np.float64)
    co_activation_status: list[str] = []
    r_req_guard = int(pc["r"])
    for p_i in range(M_lr):
        if pair_is_hom[p_i] and not allow_homophilic:
            co_activation_status.append("homophilic_self_pair")
            continue
        if not bool(pc["testable"][p_i]):
            co_activation_status.append("untestable")
            continue
        d_sign = int(pc["direction"][p_i])
        sig_p = bool(np.isfinite(pc["q_pc_bh"][p_i]) and pc["q_pc_bh"][p_i] <= float(alpha))
        if d_sign == 1:
            zL_col, zR_col = zL_pos_d[:, p_i], zR_pos_d[:, p_i]
            detL_col, detR_col = detL_pos_d[:, p_i], detR_pos_d[:, p_i]
            supp = np.isfinite(t_d[:, p_i]) & (t_d[:, p_i] > 0.0)
        elif d_sign == -1:
            zL_col, zR_col = zL_neg_d[:, p_i], zR_neg_d[:, p_i]
            detL_col, detR_col = detL_neg_d[:, p_i], detR_neg_d[:, p_i]
            supp = np.isfinite(t_d[:, p_i]) & (t_d[:, p_i] < 0.0)
        else:
            zL_col, zR_col = zL_pos_d[:, p_i], zR_pos_d[:, p_i]
            detL_col, detR_col = detL_pos_d[:, p_i], detR_pos_d[:, p_i]
            supp = np.zeros(P, dtype=bool)
        donor_ligand_niche_mean[:, p_i] = zL_col
        donor_receptor_niche_mean[:, p_i] = zR_col
        donor_ligand_niche_det[:, p_i] = detL_col
        donor_receptor_niche_det[:, p_i] = detR_col
        if d_sign == 0:
            co_activation_status.append("not_significant")
            continue
        # Joint per-donor co-activation vs mutual co-depletion screening (Spec 07.6.2 Section 4)
        fin_d = supp & np.isfinite(zL_col) & np.isfinite(zR_col)
        n_joint_coact = int(np.sum(fin_d & (zL_col >= 0.0) & (zR_col >= 0.0)))
        n_joint_codepl = int(np.sum(fin_d & (zL_col < 0.0) & (zR_col < 0.0)))
        depl = (n_joint_codepl >= r_req_guard) or (
            n_joint_coact < r_req_guard
            and bool(np.isfinite(np.nanmedian(zL_col[fin_d])) if np.any(fin_d) else False)
            and bool(np.isfinite(np.nanmedian(zR_col[fin_d])) if np.any(fin_d) else False)
            and float(np.nanmedian(zL_col[fin_d])) < 0.0
            and float(np.nanmedian(zR_col[fin_d])) < 0.0
        )
        is_mutual_co_depleted[p_i] = depl
        if not sig_p:
            co_activation_status.append("not_significant")
        elif not require_marginal_presence:
            co_activation_status.append("paracrine_co_activated")
        elif n_joint_coact >= r_req_guard:
            co_activation_status.append("paracrine_co_activated")
        elif depl:
            co_activation_status.append("mutual_co_depleted")
        else:
            co_activation_status.append("mixed_marginal_enrichment")

    # Pooled inverse-variance effect & unified DonorEvidence ledger (modality="spatial_lr")
    prec_d = np.where(np.isfinite(var_d) & (var_d > 1e-30), 1.0 / np.maximum(var_d, 1e-30), 0.0)
    prec_sum = np.sum(prec_d, axis=0)
    has_prec = prec_sum > 0.0
    h_d = np.where(has_prec[None, :], prec_d / np.maximum(prec_sum[None, :], 1e-30), 0.0)
    theta_clean = np.where(np.isfinite(theta_d), theta_d, 0.0)
    co_grad_pooled = np.where(has_prec, np.sum(h_d * theta_clean, axis=0), np.nan)
    se_pooled = np.where(has_prec, 1.0 / np.sqrt(np.maximum(prec_sum, 1e-30)), np.nan)
    orth_scores = h_d * theta_clean

    donor_evidence = DonorEvidence(
        donor_ids=tuple(str(d) for d in donor_levels),
        orth_scores=orth_scores,
        feature_ids=tuple(pair_names),
        n_obs=donor_n_obs,
        beta_d=theta_d,
        precision_d=prec_d,
        design_type="cr2",
        modality="spatial_lr",
        metadata={
            "contrast_kind": contrast_kind,
            "target_domain": None if target_label is None else str(target_label),
            "reference_domain": None if ref_label is None else str(ref_label),
            "r": int(pc["r"]),
            "P": int(P),
            "conjunction_method": conjunction_method,
            "spectral_weighting": spectral_weighting,
            "registered_3d": bool(registered_3d),
            "p_donor_two": p_two_d,
            "p_donor_pos": p_pos_d,
            "p_donor_neg": p_neg_d,
            "df_donor": nu_d,
            "p_pc_dir": pc["p_pc_dir"],
            "q_pc_bh": pc["q_pc_bh"],
            "q_pc_by": pc["q_pc_by"],
            "direction": pc["direction"],
        },
    )

    return {
        "mode": "spatial_lr_niche",
        "contrast_kind": contrast_kind,
        "target_domain": target_label,
        "reference_domain": ref_label,
        "pair_names": pair_names,
        "ligands": [all_gene_names[int(i)] for i in pair_L_idx],
        "receptors": [all_gene_names[int(i)] for i in pair_R_idx],
        "donor_ids": [str(d) for d in donor_levels],
        "n_donors": int(P),
        "n_donors_cohort": int(p_cohort),
        "n_sections": int(len(section_levels)),
        "n_spots_used": int(N),
        "co_gradient": co_grad_pooled,
        "se_pooled": se_pooled,
        "donor_co_gradient": theta_d,
        "donor_se": se_d,
        "donor_df_spectral": nu_d,
        "donor_t_stat": t_d,
        "donor_p_two": p_two_d,
        "donor_p_pos": p_pos_d,
        "donor_p_neg": p_neg_d,
        "donor_n_obs": donor_n_obs_pair,
        "donor_ligand_niche_mean": donor_ligand_niche_mean,
        "donor_receptor_niche_mean": donor_receptor_niche_mean,
        "donor_ligand_niche_det": donor_ligand_niche_det,
        "donor_receptor_niche_det": donor_receptor_niche_det,
        "p_spatial": pc["p_pc_dir"],
        "q_spatial": pc["q_pc_bh"],
        "p_pc_dir": pc["p_pc_dir"],
        "p_pc_pos": pc["p_pc_pos"],
        "p_pc_neg": pc["p_pc_neg"],
        "p_pc_unsigned": pc["p_pc_unsigned"],
        "q_pc_bh": pc["q_pc_bh"],
        "q_pc_by": pc["q_pc_by"],
        "direction": pc["direction"],
        "bidirectional_heterogeneous": pc["bidirectional_heterogeneous"],
        "n_donors_active": pc["n_donors_active"],
        "testable": pc["testable"],
        "r": int(pc["r"]),
        "conjunction_method": conjunction_method,
        "spectral_weighting": spectral_weighting,
        "lr_calibration": lr_calibration,
        "use_exact_product_rayleigh": bool(use_exact_product_rayleigh),
        "mc_draws": int(mc_draws) if lr_calibration == "mc_field" else 0,
        "mc_exact_max_n": int(mc_exact_max_n),
        "registered_3d": bool(registered_3d),
        "pair_is_homophilic": pair_is_hom,
        "median_spatial_corr": med_rho_sp,
        "high_cistronic_corr_flag": high_cistronic_corr_flag,
        "is_mutual_co_depleted": is_mutual_co_depleted,
        "co_activation_status": co_activation_status,
        "block_diagnostics": block_diagnostics,
        "donor_evidence": donor_evidence,
    }


def generate_spatial_lr_receipt(
    lr_result: dict[str, Any],
    pair: int | str | tuple[str, str] | None = None,
    *,
    feature: int | str | tuple[str, str] | None = None,
    rv_cr2: float | None = None,
    alpha: float = 0.05,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Emit a verified Layer 2 ``FeatureMathReceipt`` for any L-R pair in ``run_spatial_lr_niche_cr2``.

    Accepts either ``pair`` (positional or keyword) or ``feature`` (keyword alias) as an integer
    index, ``"LIGAND->RECEPTOR"`` string, or ``(ligand, receptor)`` tuple.
    """
    if pair is not None and feature is not None:
        raise ValueError("Pass either 'pair' or 'feature' to generate_spatial_lr_receipt, not both.")
    pair_sel = pair if pair is not None else feature
    if pair_sel is None:
        raise ValueError("generate_spatial_lr_receipt requires a 'pair' (or 'feature') argument.")
    ev = lr_result.get("donor_evidence")
    if not isinstance(ev, DonorEvidence):
        raise ValueError(
            "lr_result does not contain a 'donor_evidence' tensor; run run_spatial_lr_niche_cr2 first."
        )
    if isinstance(pair_sel, tuple) and len(pair_sel) == 2:
        feat_key: int | str = f"{pair_sel[0]}->{pair_sel[1]}"
    else:
        feat_key = pair_sel
    idx = ev.feature_index(feat_key)
    pair_n_obs = lr_result.get("donor_n_obs")
    if pair_n_obs is not None and np.asarray(pair_n_obs).ndim == 2:
        ev_pair = DonorEvidence(
            donor_ids=ev.donor_ids,
            orth_scores=ev.orth_scores[:, idx : idx + 1],
            feature_ids=(ev.feature_ids[idx],),
            n_obs=np.asarray(pair_n_obs, dtype=np.int64)[:, idx],
            beta_d=None if ev.beta_d is None else ev.beta_d[:, idx : idx + 1],
            precision_d=None if ev.precision_d is None else ev.precision_d[:, idx : idx + 1],
            design_type=ev.design_type,
            modality=ev.modality,
            metadata=dict(ev.metadata),
        )
        feat_for_receipt = 0
    else:
        ev_pair = ev
        feat_for_receipt = idx

    eff_arr = lr_result.get("co_gradient")
    se_arr = lr_result.get("se_pooled")
    p_arr = lr_result.get("p_pc_dir", lr_result.get("p_spatial"))
    q_arr = lr_result.get("q_pc_bh", lr_result.get("q_spatial"))
    df_mat = lr_result.get("donor_df_spectral")
    df_val = None
    if df_mat is not None:
        col_df = np.asarray(df_mat, dtype=np.float64)[:, idx]
        fin_df = col_df[np.isfinite(col_df)]
        if fin_df.size > 0:
            df_val = float(np.median(fin_df))

    return generate_feature_receipt(
        ev_pair,
        feature=feat_for_receipt,
        effect=None if eff_arr is None else float(eff_arr[idx]),
        se=None if se_arr is None else float(se_arr[idx]),
        df=df_val,
        p_param=None if p_arr is None else float(p_arr[idx]),
        q_val=None if q_arr is None else float(q_arr[idx]),
        rv_cr2=rv_cr2,
        alpha=alpha,
        n_tests=ev.n_features,
        backend=backend,
    )


# ===========================================================================
# 5. Backwards-Compatible v2/v3 Unified Entry Point (`run_spatial_cr2`)
# ===========================================================================


def run_spatial_cr2(
    counts: Any,
    coords: np.ndarray,
    *,
    domain_labels: Any | None = None,
    donor_or_section_ids: Any | None = None,
    donor_ids: Any | None = None,
    section_ids: Any | None = None,
    boundary_distance: np.ndarray | None = None,
    mode: str = "svg",
    n_spatial_tiles: int | None = None,
    spline_df: int = 3,
    gamma_scale: float = 0.25,
    covariates: np.ndarray | None = None,
    allow_underdispersion: bool = False,
    eb_mode: str = "upward_safe",
    n_threads: int = 0,
    include_interaction: bool = False,
    target_domain: Any | None = None,
    reference_domain: Any | None = None,
    c_huber: float = 1.8,
    norm_method: str = "unbiased",
    size_factors: np.ndarray | None = None,
    background_covariate: Any | None = None,
    eb_small_n_threshold: float = 30.0,
    use_sparse_csr: bool | None = None,
    r: int | None = None,
    conjunction_method: str = "bonferroni",
    registered_3d: bool = False,
    spectral_weighting: str = "matern",
    decay_scale: float | None = None,
    gene_names: Sequence[str] | None = None,
) -> dict[str, object]:
    """Run spatially clustered CR2 or v3 Matérn-spectral partial-conjunction inference.

    Backwards-compatible with QuickMAFFS v2.0 while routing sparse and large-N inputs
    (``N >= 1024``) directly through sparse CSR kernels (eliminating the dense-conversion
    bottleneck in ``mode="svg"``, ``mode="boundary"``, ``mode="domain"``, and new
    ``mode="gradient"`` / ``mode="basis"``).
    """
    valid_modes = ("svg", "boundary", "domain", "gradient", "niche_gradient", "basis", "svg_replicated")
    if mode not in valid_modes:
        raise ValueError(
            f"mode must be 'svg', 'boundary', 'domain', 'gradient', or 'basis', got {mode!r}."
        )
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(f"eb_mode must be 'upward_safe', 'two_sided', or 'matrix_eb', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(
            f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}."
        )
    allow_underdispersion = bool(allow_underdispersion)
    _validate_fit_params(c_huber=c_huber, max_iter=25, n_threads=n_threads)

    if (
        isinstance(gamma_scale, (bool, np.bool_))
        or not np.isfinite(float(gamma_scale))
        or float(gamma_scale) < 0.0
    ):
        raise ValueError(f"gamma_scale must be a finite float >= 0, got {gamma_scale!r}.")
    gamma_scale_f = float(gamma_scale)

    # New v3 continuous 2D/3D gradient / niche-boundary mode
    if mode in ("gradient", "niche_gradient"):
        don_arg = donor_ids if donor_ids is not None else donor_or_section_ids
        sec_arg = section_ids if section_ids is not None else donor_or_section_ids
        return run_spatial_gradient_cr2(
            counts,
            coords,
            donor_ids=don_arg,
            section_ids=sec_arg,
            domain_labels=domain_labels,
            target_domain=target_domain,
            reference_domain=reference_domain,
            gradient_values=boundary_distance,
            covariates=covariates,
            size_factors=size_factors,
            background_covariate=background_covariate,
            gene_names=gene_names,
            decay_scale=decay_scale,
            registered_3d=registered_3d,
            spline_df=1 if spline_df == 3 else int(spline_df),
            spectral_weighting=spectral_weighting,
            r=r,
            conjunction_method=conjunction_method,
        )

    G, N, is_sparse_or_ad = _extract_counts_shape(counts)
    if N < 2:
        raise ValueError(f"run_spatial_cr2 requires at least 2 spots, got N={N}.")

    allow_3d = mode in ("basis", "svg_replicated") or registered_3d
    xy = _validate_coords(coords, N, allow_3d=allow_3d)

    if size_factors is not None:
        sf_all = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if sf_all.shape != (N,) or not np.all(np.isfinite(sf_all)) or np.any(sf_all <= 0.0):
            raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
    else:
        sf_all = None

    if _is_anndata_like(counts):
        if isinstance(donor_or_section_ids, str):
            donor_or_section_ids = counts.obs[donor_or_section_ids]
        if isinstance(donor_ids, str):
            donor_ids = counts.obs[donor_ids]
        if isinstance(section_ids, str):
            section_ids = counts.obs[section_ids]
        if isinstance(domain_labels, str):
            domain_labels = counts.obs[domain_labels]
        if isinstance(boundary_distance, str):
            boundary_distance = counts.obs[boundary_distance]

    eff_sec_arg = donor_or_section_ids
    if eff_sec_arg is None:
        eff_sec_arg = section_ids if section_ids is not None else donor_ids

    route_sparse = (
        bool(use_sparse_csr)
        if use_sparse_csr is not None
        else (is_sparse_or_ad or N >= _SPARSE_DISPATCH_N)
    )

    # Mode 1b: Replicated SVG per biological donor with unsigned Benjamini-Heller partial conjunction
    if mode == "svg_replicated":
        don_arg = donor_ids if donor_ids is not None else donor_or_section_ids
        sec_arg = section_ids if section_ids is not None else donor_or_section_ids
        don_levels, don_codes, _, sec_codes_all = _resolve_donor_section_hierarchy(N, don_arg, sec_arg)
        P_svg = len(don_levels)
        if P_svg >= 2:
            p_don = np.full((P_svg, G), np.nan, dtype=np.float64)
            range_don = np.full((P_svg, G), np.nan, dtype=np.float64)
            for d_i in range(P_svg):
                loc = np.flatnonzero(don_codes == d_i)
                if loc.size < 8:
                    continue
                sub_c = _subset_sparse_genes_by_spots(counts, loc)
                sec_d = sec_codes_all[loc]
                n_sec_d = int(np.unique(sec_d).size)
                sf_d = None if sf_all is None else sf_all[loc]
                cov_d = None if covariates is None else np.asarray(covariates)[loc]
                r_d = run_spatial_cr2(
                    sub_c,
                    xy[loc],
                    donor_or_section_ids=sec_d if n_sec_d >= 2 else None,
                    mode="basis",
                    n_spatial_tiles=n_spatial_tiles,
                    spline_df=spline_df,
                    covariates=cov_d,
                    allow_underdispersion=allow_underdispersion,
                    eb_mode=eb_mode,
                    n_threads=n_threads,
                    include_interaction=include_interaction,
                    c_huber=c_huber,
                    norm_method=norm_method,
                    size_factors=sf_d,
                    eb_small_n_threshold=eb_small_n_threshold,
                    use_sparse_csr=route_sparse,
                    registered_3d=registered_3d,
                )
                p_don[d_i] = np.asarray(r_d["p_spatial"], dtype=np.float64)
                range_don[d_i] = np.asarray(r_d["spatial_range_log2"], dtype=np.float64)
            pc_svg = partial_conjunction_donors(p_don, r=r, method=conjunction_method)
            return {
                "mode": "svg_replicated",
                "donor_ids": [str(d) for d in don_levels],
                "n_donors": int(P_svg),
                "donor_p_spatial": p_don,
                "donor_spatial_range_log2": range_don,
                "spatial_range_log2": np.nanmedian(range_don, axis=0),
                "p_spatial": pc_svg["p_pc"],
                "q_spatial": pc_svg["q_pc_bh"],
                "p_pc_unsigned": pc_svg["p_pc"],
                "q_pc_bh": pc_svg["q_pc_bh"],
                "q_pc_by": pc_svg["q_pc_by"],
                "n_donors_active": pc_svg["n_donors_active"],
                "testable": pc_svg["testable"],
                "r": int(pc_svg["r"]),
                "conjunction_method": conjunction_method,
            }

    # ------------------------------------------------------------------
    # Mode 1: Spatially Varying Genes / Low-Rank 2D/3D Spatial Basis
    # ------------------------------------------------------------------
    if mode in ("svg", "basis", "svg_replicated"):
        sec_codes_raw = None
        if eff_sec_arg is not None:
            _, sec_codes_raw = factor_ids(eff_sec_arg, "donor_or_section_ids")
            if len(sec_codes_raw) != N:
                raise ValueError(
                    f"donor_or_section_ids length ({len(sec_codes_raw)}) must match N={N} spots."
                )

        xy_norm = _normalize_coords_unit(xy, sec_codes_raw)
        n_ax = xy_norm.shape[1]
        has_ax = [float(np.ptp(xy_norm[:, ax])) > 1e-12 for ax in range(n_ax)]
        if not any(has_ax):
            raise ValueError("coords are constant along both x and y; cannot fit spatial splines.")

        basis_parts: list[np.ndarray] = []
        for ax in range(n_ax):
            if has_ax[ax]:
                basis_parts.append(spline_basis(xy_norm[:, ax], df=spline_df))
        if include_interaction and has_ax[0] and has_ax[1]:
            inter = (
                (xy_norm[:, 0] - np.mean(xy_norm[:, 0])) * (xy_norm[:, 1] - np.mean(xy_norm[:, 1]))
            ).reshape(-1, 1)
            if float(np.linalg.norm(inter)) > 1e-12:
                basis_parts.append(inter)

        B_spatial_raw = np.hstack(basis_parts)

        Z_cov = _coerce_covariates(covariates, N)
        nuis_prelim: list[np.ndarray] = [Z_cov] if Z_cov is not None else []
        _, _, q_sp_prelim = _reduce_tested_against_nuisance(
            B_spatial_raw, nuis_prelim, context_label="Spatial SVG"
        )

        spatial_blocks, strategy, n_cl, sec_codes = _build_spatial_blocks(
            xy,
            eff_sec_arg,
            n_spatial_tiles=n_spatial_tiles,
            min_clusters=max(8, q_sp_prelim + 4),
            default_tiles=max(12, q_sp_prelim + 6),
        )
        if n_cl < 2:
            raise ValueError(
                "Insufficient distinct spatial coordinates to form >= 2 spatial blocks for CR2."
            )

        nuis_blocks: list[np.ndarray] = []
        if sec_codes is not None and strategy == "section_spatial_tiles":
            n_sec = int(np.max(sec_codes)) + 1
            if n_sec >= 2:
                sec_dummies = np.zeros((N, n_sec - 1), dtype=np.float64)
                for s_idx in range(1, n_sec):
                    sec_dummies[:, s_idx - 1] = (sec_codes == s_idx).astype(np.float64)
                nuis_blocks.append(sec_dummies)
        if Z_cov is not None:
            nuis_blocks.append(Z_cov)

        X, C, q_sp = _reduce_tested_against_nuisance(
            B_spatial_raw, nuis_blocks, context_label="Spatial SVG"
        )

        if route_sparse:
            mc = _run_sparse_multicontrast_spatial_cr2(
                counts,
                X,
                C,
                clusters=spatial_blocks,
                size_factors=sf_all,
                norm_method=norm_method,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
            )
        else:
            Y_dense = _to_dense_genes_by_spots(counts)
            mc = run_multicontrast_cr2(
                Y_dense,
                X,
                C,
                size_factors=sf_all,
                norm_method=norm_method,
                clusters=spatial_blocks,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
            )

        start_sp = X.shape[1] - q_sp
        B_eff = X[:, start_sp:]
        beta_sp = mc["beta"][:, start_sp:]
        pred_sp = (B_eff @ beta_sp.T) * _INV_LN2
        spatial_range_log2 = np.where(
            mc["testable"],
            np.max(pred_sp, axis=0) - np.min(pred_sp, axis=0),
            0.0,
        )

        out = dict(mc)
        out.update(
            {
                "mode": "svg" if mode == "svg" else "basis",
                "p_spatial": mc["p_omnibus"],
                "q_spatial": mc["q_omnibus"],
                "spatial_range_log2": spatial_range_log2,
                "spatial_blocks": spatial_blocks,
                "n_clusters": int(n_cl),
                "cluster_strategy": strategy,
                "design_X": X,
                "contrasts": C,
            }
        )
        return out

    # ------------------------------------------------------------------
    # Mode 2: Tissue-Interface / Tumor-Margin Gradient (1-D B-spline CR2)
    # ------------------------------------------------------------------
    if mode == "boundary":
        if boundary_distance is None:
            raise ValueError("boundary_distance is required when mode='boundary'.")
        bd = np.asarray(boundary_distance, dtype=np.float64).reshape(-1)
        if bd.shape != (N,):
            raise ValueError(f"boundary_distance length ({bd.shape[0]}) must match N={N} spots.")
        if not np.all(np.isfinite(bd)):
            raise ValueError("boundary_distance must contain only finite numeric values.")
        if not (float(np.max(bd)) > float(np.min(bd))):
            raise ValueError("boundary_distance must not be constant.")

        B_bd_raw = spline_basis(bd, df=spline_df)
        Z_cov = _coerce_covariates(covariates, N)
        nuis_prelim = [Z_cov] if Z_cov is not None else []
        _, _, q_bd_prelim = _reduce_tested_against_nuisance(
            B_bd_raw, nuis_prelim, context_label="Spatial boundary"
        )

        spatial_blocks, strategy, n_cl, sec_codes = _build_spatial_blocks(
            xy,
            eff_sec_arg,
            n_spatial_tiles=n_spatial_tiles,
            min_clusters=max(8, q_bd_prelim + 4),
            default_tiles=max(12, q_bd_prelim + 6),
        )
        if n_cl < 2:
            raise ValueError(
                "Insufficient distinct spatial coordinates to form >= 2 spatial blocks for CR2."
            )

        nuis_blocks = []
        if sec_codes is not None and strategy == "section_spatial_tiles":
            n_sec = int(np.max(sec_codes)) + 1
            if n_sec >= 2:
                sec_dummies = np.zeros((N, n_sec - 1), dtype=np.float64)
                for s_idx in range(1, n_sec):
                    sec_dummies[:, s_idx - 1] = (sec_codes == s_idx).astype(np.float64)
                nuis_blocks.append(sec_dummies)
        if Z_cov is not None:
            nuis_blocks.append(Z_cov)

        X, C, q_bd = _reduce_tested_against_nuisance(
            B_bd_raw, nuis_blocks, context_label="Spatial boundary"
        )

        if route_sparse:
            mc = _run_sparse_multicontrast_spatial_cr2(
                counts,
                X,
                C,
                clusters=spatial_blocks,
                size_factors=sf_all,
                norm_method=norm_method,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
            )
        else:
            Y_dense = _to_dense_genes_by_spots(counts)
            mc = run_multicontrast_cr2(
                Y_dense,
                X,
                C,
                size_factors=sf_all,
                norm_method=norm_method,
                clusters=spatial_blocks,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
            )

        start_bd = X.shape[1] - q_bd
        B_eff = X[:, start_bd:]
        q10, q90 = np.quantile(bd, [0.1, 0.9])
        idx_near = int(np.argmin(np.abs(bd - q10)))
        idx_far = int(np.argmin(np.abs(bd - q90)))
        delta_basis = B_eff[idx_far] - B_eff[idx_near]
        beta_bd = mc["beta"][:, start_bd:]
        boundary_delta_log2 = np.where(mc["testable"], (beta_bd @ delta_basis) * _INV_LN2, 0.0)

        out = dict(mc)
        out.update(
            {
                "mode": "boundary",
                "p_spatial": mc["p_omnibus"],
                "q_spatial": mc["q_omnibus"],
                "boundary_delta_log2": boundary_delta_log2,
                "spatial_blocks": spatial_blocks,
                "n_clusters": int(n_cl),
                "cluster_strategy": strategy,
                "design_X": X,
                "contrasts": C,
            }
        )
        return out

    # ------------------------------------------------------------------
    # Mode 3: Domain DE (Pairwise, Domain vs Rest, or Multi-Domain Omnibus)
    # ------------------------------------------------------------------
    if domain_labels is None:
        raise ValueError("domain_labels is required when mode='domain'.")
    dom_levels, dom_codes = factor_ids(domain_labels, "domain_labels")
    if len(dom_codes) != N:
        raise ValueError(f"domain_labels length ({len(dom_codes)}) must match N={N} spots.")
    n_dom = len(dom_levels)
    if n_dom < 2:
        raise ValueError(f"domain_labels must contain at least 2 unique domains, got {n_dom}.")
    if target_domain is None and reference_domain is not None:
        raise ValueError("reference_domain requires target_domain to be specified.")

    def _find_domain_code(label: Any, arg_name: str) -> int:
        key = id_key(label)
        for idx_lvl, lvl in enumerate(dom_levels):
            if id_key(lvl) == key:
                return idx_lvl
        raise ValueError(
            f"{arg_name}={label!r} not found in domain_labels (available: {list(dom_levels)})."
        )

    # Multi-domain omnibus if >2 domains and no target_domain specified
    if target_domain is None and n_dom > 2:
        sec_codes_raw = None
        between_section_dom = False
        if eff_sec_arg is not None:
            _, sec_codes_raw = factor_ids(eff_sec_arg, "donor_or_section_ids")
            if len(sec_codes_raw) != N:
                raise ValueError(
                    f"donor_or_section_ids length ({len(sec_codes_raw)}) must match N={N} spots."
                )
            n_sec_all = int(np.max(sec_codes_raw)) + 1
            between_section_dom = all(
                np.unique(dom_codes[sec_codes_raw == s]).size <= 1 for s in range(n_sec_all)
            )

        q_dom_raw = n_dom - 1
        dom_dummies = np.zeros((N, q_dom_raw), dtype=np.float64)
        for j in range(q_dom_raw):
            dom_dummies[:, j] = (dom_codes == (j + 1)).astype(np.float64)

        spatial_blocks, strategy, n_cl, sec_codes = _build_spatial_blocks(
            xy,
            eff_sec_arg,
            n_spatial_tiles=n_spatial_tiles,
            min_clusters=max(8, q_dom_raw + 4),
            default_tiles=max(12, q_dom_raw + 6),
            preserve_sections=between_section_dom,
        )
        if n_cl < 2:
            raise ValueError(
                "Insufficient distinct spatial coordinates/sections to form >= 2 clusters for CR2."
            )

        Z_cov = _coerce_covariates(covariates, N)
        nuis_blocks = []
        if sec_codes is not None and strategy == "section_spatial_tiles":
            n_sec = int(np.max(sec_codes)) + 1
            if n_sec >= 2:
                sec_dummies = np.zeros((N, n_sec - 1), dtype=np.float64)
                for s_idx in range(1, n_sec):
                    sec_dummies[:, s_idx - 1] = (sec_codes == s_idx).astype(np.float64)
                nuis_blocks.append(sec_dummies)
        if Z_cov is not None:
            nuis_blocks.append(Z_cov)

        X, C, _ = _reduce_tested_against_nuisance(
            dom_dummies, nuis_blocks, context_label="Spatial multi-domain"
        )

        if route_sparse:
            mc = _run_sparse_multicontrast_spatial_cr2(
                counts,
                X,
                C,
                clusters=spatial_blocks,
                size_factors=sf_all,
                norm_method=norm_method,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
            )
        else:
            Y_dense = _to_dense_genes_by_spots(counts)
            mc = run_multicontrast_cr2(
                Y_dense,
                X,
                C,
                size_factors=sf_all,
                norm_method=norm_method,
                clusters=spatial_blocks,
                c_huber=c_huber,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
            )
        out = dict(mc)
        out.update(
            {
                "mode": "domain",
                "domain_mode": "omnibus",
                "domain_levels": list(dom_levels),
                "p_spatial": mc["p_omnibus"],
                "q_spatial": mc["q_omnibus"],
                "spatial_blocks": spatial_blocks,
                "n_clusters": int(n_cl),
                "cluster_strategy": strategy,
                "design_X": X,
                "contrasts": C,
            }
        )
        return out

    # Binary Domain DE (Pairwise or Domain vs Rest)
    if target_domain is not None:
        t_code = _find_domain_code(target_domain, "target_domain")
        target_label = dom_levels[t_code]
        if reference_domain is not None:
            r_code = _find_domain_code(reference_domain, "reference_domain")
            if r_code == t_code:
                raise ValueError("target_domain and reference_domain must be distinct.")
            ref_label = dom_levels[r_code]
            keep_mask = (dom_codes == t_code) | (dom_codes == r_code)
            col_idx = np.flatnonzero(keep_mask)
            is_target = dom_codes[col_idx] == t_code
        else:
            ref_label = "Rest"
            col_idx = np.arange(N, dtype=np.int64)
            is_target = dom_codes == t_code
    else:
        raw_arr = np.asarray(domain_labels)
        if raw_arr.dtype == np.bool_:
            t_code = _find_domain_code(True, "target_domain")
            r_code = 1 - t_code
        elif set(id_key(v) for v in dom_levels) == {id_key(0), id_key(1)}:
            t_code = _find_domain_code(1, "target_domain")
            r_code = 1 - t_code
        else:
            r_code, t_code = 0, 1
        target_label = dom_levels[t_code]
        ref_label = dom_levels[r_code]
        col_idx = np.arange(N, dtype=np.int64)
        is_target = dom_codes == t_code

    n_sub = int(col_idx.size)
    n_t = int(np.sum(is_target))
    n_r = n_sub - n_t
    if n_t < 2 or n_r < 2:
        raise ValueError(
            f"Binary domain DE requires at least 2 spots per arm, got target={n_t}, reference={n_r}."
        )

    xy_sub = xy[col_idx]
    sec_sub = None
    between_section_bin = False
    if eff_sec_arg is not None:
        _, sec_all_codes = factor_ids(eff_sec_arg, "donor_or_section_ids")
        if len(sec_all_codes) != N:
            raise ValueError(
                f"donor_or_section_ids length ({len(sec_all_codes)}) must match N={N} spots."
            )
        _, sec_sub = np.unique(sec_all_codes[col_idx], return_inverse=True)
        n_sec_sub = int(np.max(sec_sub)) + 1
        between_section_bin = all(
            np.unique(is_target[sec_sub == s]).size <= 1 for s in range(n_sec_sub)
        )

    spatial_blocks, strategy, n_cl, sec_codes_sub = _build_spatial_blocks(
        xy_sub,
        sec_sub,
        n_spatial_tiles=n_spatial_tiles,
        min_clusters=4,
        default_tiles=12,
        preserve_sections=between_section_bin,
    )

    Z_cov = _coerce_covariates(covariates, N, col_idx=col_idx)
    nuis_blocks = []
    if sec_codes_sub is not None and strategy == "section_spatial_tiles":
        n_sec_s = int(np.max(sec_codes_sub)) + 1
        if n_sec_s >= 2:
            sec_dummies = np.zeros((n_sub, n_sec_s - 1), dtype=np.float64)
            for s_idx in range(1, n_sec_s):
                sec_dummies[:, s_idx - 1] = (sec_codes_sub == s_idx).astype(np.float64)
            nuis_blocks.append(sec_dummies)
    if Z_cov is not None:
        nuis_blocks.append(Z_cov)

    ones_sub = np.ones((n_sub, 1), dtype=np.float64)
    N_full = np.hstack([ones_sub] + nuis_blocks) if nuis_blocks else ones_sub
    Q_nuis = _orthonormal_basis_cols(N_full)
    t_vec = is_target.astype(np.float64)
    t_res = t_vec - Q_nuis @ (Q_nuis.T @ t_vec)
    if float(np.linalg.norm(t_res)) <= 1e-8 * float(np.linalg.norm(t_vec - float(np.mean(t_vec)))):
        raise ValueError(
            "Binary domain contrast is collinear with supplied covariates/section fixed effects (not estimable)."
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
    sf_sub = sf_all[col_idx] if sf_all is not None else None

    t_blocks = int(np.unique(spatial_blocks[is_target]).size)
    r_blocks = int(np.unique(spatial_blocks[~is_target]).size)
    if n_cl < 2 or t_blocks < 2 or r_blocks < 2:
        warnings.warn(
            f"Insufficient spatial/section replication for binary domain DE "
            f"(n_clusters={n_cl}, target_blocks={t_blocks}, ref_blocks={r_blocks}; require >= 2 per arm). "
            "Neutralizing statistical inference (p=1.0, testable=False).",
            UserWarning,
            stacklevel=2,
        )
        if is_sparse_or_ad:
            valid_rows = np.ones(G, dtype=bool)
        else:
            Y_chk = _to_dense_genes_by_spots(counts, col_idx=col_idx)
            valid_rows = np.all(np.isfinite(Y_chk) & (Y_chk >= 0.0), axis=1)
        de_res = _neutralize_binary_domain_result(G, valid_rows, gamma_scale_f)
    elif route_sparse:
        from .singlecell import fit_singlecell_cr2

        counts_sub = _subset_sparse_genes_by_spots(counts, col_idx)
        de_res = fit_singlecell_cr2(
            counts_sub,
            X,
            contrast,
            clusters=spatial_blocks,
            groups=groups_arm,
            mode="auto",
            size_factors=sf_sub,
            gamma_scale=gamma_scale_f,
            c_huber=c_huber,
            eb_small_n_threshold=eb_small_n_threshold,
            n_threads=n_threads,
            norm_method=norm_method,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
        )
    else:
        Y_sub = _to_dense_genes_by_spots(counts, col_idx=col_idx)
        de_res = run_de(
            Y_sub,
            X,
            contrast,
            groups=groups_arm,
            clusters=spatial_blocks,
            norm_method=norm_method,
            c_huber=c_huber,
            gamma_scale=gamma_scale_f,
            eb_small_n_threshold=eb_small_n_threshold,
            n_threads=n_threads,
            size_factors=sf_sub,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
            check_latent_clusters=False,
        )

    out = dict(de_res)
    out.update(
        {
            "mode": "domain",
            "domain_mode": "binary",
            "target_domain": target_label,
            "reference_domain": ref_label,
            "p_spatial": de_res["p_scale"],
            "q_spatial": de_res["q_scale"],
            "spatial_blocks": spatial_blocks,
            "n_clusters": int(n_cl),
            "cluster_strategy": strategy,
            "n_spots_used": int(n_sub),
            "n_target_spots": int(n_t),
            "n_reference_spots": int(n_r),
            "design_X": X,
            "contrast": contrast,
        }
    )
    return out


def summarize_spatial_border_peaks(
    res_multidf: dict[str, Any],
    counts: Any,
    donors: Any,
    signed_distance: np.ndarray,
    *,
    decay_scale: float | dict[str, float] | None = None,
    section_ids: Any | None = None,
    gradient_transform: str = "tanh",
    real_mask: np.ndarray | None = None,
    border_half_width: float = 25.0,
    deep_threshold: float = 40.0,
    grid_limit: float = 60.0,
    min_prominence_log2: float = 0.05,
    eval_gene_indices: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Summarize interface-peaking ('border-wall') geometry with strict same-donor joint counts.

    Parameters `gradient_transform` ('tanh' or 'identity') and `decay_scale` must match the 1-D
    coordinate `res_multidf['t_lin']` used when fitting the spline; a mismatch raises ValueError
    rather than silently misreconstructing spline peak locations. When `decay_scale` is a dict,
    keys should match `res_multidf['donor_ids']` (or section IDs if `section_ids` is also passed
    and all sections for a given donor share one decay scale). Requires gene-major CSR (`(G, N)`)
    or dense `(G, N)` counts (CSC matrices raise ValueError).
    """
    if gradient_transform not in ("tanh", "identity"):
        raise ValueError(f"gradient_transform must be 'tanh' or 'identity', got {gradient_transform!r}.")
    if gradient_transform == "tanh" and decay_scale is None:
        raise ValueError("decay_scale is required when gradient_transform='tanh'.")

    donor_ids = [str(d) for d in res_multidf["donor_ids"]]
    genes = np.asarray(res_multidf["gene_names"], dtype=str)
    P = len(donor_ids)
    G = len(genes)
    q = int(res_multidf["spline_df"])
    t_lin = np.asarray(res_multidf["t_lin"], dtype=np.float64)
    theta_d = np.asarray(res_multidf["donor_theta"], dtype=np.float64)
    p_omn = np.asarray(res_multidf["donor_p_values"], dtype=np.float64)
    p_nl = np.asarray(res_multidf.get("donor_p_nonlinear", np.full((P, G), np.nan)), dtype=np.float64)
    q_omn_bh = np.asarray(res_multidf["q_pc_bh"], dtype=np.float64)
    q_nl_bh = np.asarray(res_multidf.get("q_nonlinear_bh", np.full(G, np.nan)), dtype=np.float64)

    don_arr = np.asarray(donors, dtype=str).reshape(-1)
    sec_arr = None if section_ids is None else np.asarray(section_ids, dtype=str).reshape(-1)
    sdist = np.asarray(signed_distance, dtype=np.float64).reshape(-1)
    N = int(sdist.size)
    if sec_arr is not None and sec_arr.size != N:
        raise ValueError(f"section_ids length ({sec_arr.size}) must match signed_distance length ({N}).")
    if real_mask is None:
        real_mask = np.ones(G, dtype=bool)
    else:
        real_mask = np.asarray(real_mask, dtype=bool).reshape(-1)
    if eval_gene_indices is None:
        eval_idx = np.flatnonzero(real_mask)
    else:
        eval_idx = np.asarray(eval_gene_indices, dtype=np.int64).reshape(-1)

    d_grid = np.linspace(-float(grid_limit), float(grid_limit), 121)
    border_grid = np.abs(d_grid) <= float(border_half_width)
    deep_neg_grid = d_grid <= -min(float(grid_limit) - 5.0, float(deep_threshold) + 10.0)
    deep_pos_grid = d_grid >= min(float(grid_limit) - 5.0, float(deep_threshold) + 10.0)

    peak_d = np.full((P, G), np.nan, dtype=np.float64)
    sp_prom = np.full((P, G), np.nan, dtype=np.float64)
    for d_i, d_name in enumerate(donor_ids):
        dm = don_arr == d_name
        pt = t_lin[dm]
        sd_d = sdist[dm]
        fin = np.isfinite(pt) & np.isfinite(sd_d)
        if int(np.sum(fin)) < 10:
            continue
        if gradient_transform == "tanh":
            assert decay_scale is not None
            if isinstance(decay_scale, dict):
                if d_name in decay_scale:
                    L0_d = float(decay_scale[d_name])
                elif sec_arr is not None:
                    sec_keys = sorted(set(sec_arr[dm][fin].tolist()))
                    missing_secs = [sk for sk in sec_keys if sk not in decay_scale]
                    if missing_secs:
                        raise KeyError(
                            f"decay_scale dict is missing donor key {d_name!r} and section key(s) "
                            f"{missing_secs[:5]!r}. Key decay_scale by res_multidf['donor_ids'] "
                            f"(or pass section_ids matching all section keys)."
                        )
                    vals = [float(decay_scale[sk]) for sk in sec_keys]
                    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
                        raise ValueError(
                            f"Donor {d_name!r} has non-finite or non-positive section decay_scale value(s): "
                            f"{dict(zip(sec_keys, vals))}."
                        )
                    if max(vals) - min(vals) > 1e-9 * max(1.0, abs(vals[0])):
                        raise ValueError(
                            f"Donor {d_name!r} spans sections with distinct decay_scale values "
                            f"({dict(zip(sec_keys, vals))}); pass a uniform scalar decay_scale to "
                            f"run_spatial_multidf_spectral_cr2 before calling summarize_spatial_border_peaks."
                        )
                    L0_d = vals[0]
                else:
                    raise KeyError(
                        f"decay_scale dict is missing donor key {d_name!r}. "
                        f"Keys must match res_multidf['donor_ids'] (e.g. {donor_ids[:3]!r}), "
                        f"or also pass section_ids=... when keying by section ID."
                    )
            else:
                L0_d = float(decay_scale)
            if not math.isfinite(L0_d) or L0_d <= 0.0:
                raise ValueError(f"Donor {d_name!r}: decay_scale must be finite and > 0, got {L0_d!r}.")
            expected_t = np.tanh(sd_d[fin] / max(L0_d, 1e-12))
            t_grid_d = np.tanh(d_grid / max(L0_d, 1e-12))
        else:
            expected_t = sd_d[fin]
            t_grid_d = d_grid
        max_t_diff = float(np.max(np.abs(pt[fin] - expected_t)))
        scale_ref = max(1.0, float(np.max(np.abs(pt[fin]))))
        if max_t_diff > 1e-2 * scale_ref:
            raise ValueError(
                f"Donor {d_name!r}: res_multidf['t_lin'] does not match gradient_transform={gradient_transform!r} "
                f"(max abs diff {max_t_diff:.3e}). Pass matching gradient_transform/decay_scale."
            )
        kn, deg_k, xmin_k, xmax_k = _build_donor_aligned_spline_knots(pt[fin], df=q, degree=3)
        B_grid = _eval_bspline_with_knots(t_grid_d, kn, deg_k, xmin_k, xmax_k, include_intercept=False)
        pred = theta_d[d_i, eval_idx] @ B_grid.T
        pred -= np.mean(pred, axis=1, keepdims=True)
        peak_d[d_i, eval_idx] = d_grid[np.argmax(pred, axis=1)]
        f_bmax = np.max(pred[:, border_grid], axis=1)
        f_dneg = np.mean(pred[:, deep_neg_grid], axis=1)
        f_dpos = np.mean(pred[:, deep_pos_grid], axis=1)
        sp_prom[d_i, eval_idx] = f_bmax - np.maximum(f_dneg, f_dpos)

    # Empirical 8-bin library-normalized log2 profile
    h = float(border_half_width)
    d_hi = float(deep_threshold)
    bin_edges = np.array([-1e12, -d_hi, -h, -0.5 * h, 0.0, 0.5 * h, h, d_hi, 1e12], dtype=np.float64)
    bin_labels = [f"<-{d_hi:g}", f"-{d_hi:g}:-{h:g}", f"-{h:g}:-{0.5*h:g}", f"-{0.5*h:g}:0",
                  f"0:+{0.5*h:g}", f"+{0.5*h:g}:+{h:g}", f"+{h:g}:+{d_hi:g}", f">+{d_hi:g}"]
    n_bins = 8

    is_csr = hasattr(counts, "indptr") and hasattr(counts, "indices") and hasattr(counts, "data")
    if is_csr:
        if getattr(counts, "format", "csr") == "csc" or len(counts.indptr) != G + 1:
            raise ValueError(
                f"summarize_spatial_border_peaks requires gene-major CSR of shape ({G}, {N}), "
                f"got format={getattr(counts, 'format', 'unknown')!r}, indptr len={len(counts.indptr)}."
            )
    lib = np.zeros(N, dtype=np.float64)
    if is_csr:
        for gi in np.flatnonzero(real_mask):
            s, e = int(counts.indptr[gi]), int(counts.indptr[gi + 1])
            if e > s:
                np.add.at(lib, counts.indices[s:e], counts.data[s:e])
    else:
        arr = np.asarray(counts, dtype=np.float64)
        lib = np.sum(arr[real_mask], axis=0)
    med_lib = float(np.median(lib[lib > 0])) if np.any(lib > 0) else 1.0
    sf = np.maximum(lib, 1.0) / med_lib

    don_map = {d: i for i, d in enumerate(donor_ids)}
    d_codes = np.array([don_map.get(str(d), -1) for d in don_arr], dtype=np.int64)
    b_id = np.digitize(sdist, bin_edges) - 1
    valid_cell = (d_codes >= 0) & np.isfinite(sdist) & (b_id >= 0) & (b_id < n_bins)
    cell_grp = np.where(valid_cell, d_codes * n_bins + b_id, -1)
    sf_grp = np.bincount(cell_grp[valid_cell], weights=sf[valid_cell], minlength=P * n_bins).reshape(P, n_bins)
    n_grp = np.bincount(cell_grp[valid_cell], minlength=P * n_bins).reshape(P, n_bins)

    out: dict[str, dict[str, Any]] = {}
    for gi in eval_idx:
        gname = str(genes[gi])
        if is_csr:
            s, e = int(counts.indptr[gi]), int(counts.indptr[gi + 1])
            c_idx = counts.indices[s:e]
            c_val = counts.data[s:e]
            grp = cell_grp[c_idx]
            ok = grp >= 0
            g_sum = np.bincount(grp[ok], weights=c_val[ok], minlength=P * n_bins).reshape(P, n_bins)
        else:
            row = np.asarray(counts[gi], dtype=np.float64)
            g_sum = np.bincount(cell_grp[valid_cell], weights=row[valid_cell], minlength=P * n_bins).reshape(P, n_bins)

        rates = np.where(sf_grp > 0.0, g_sum / np.maximum(sf_grp, 1e-12), np.nan)
        m_rate = float(np.nanmean(rates)) if np.any(np.isfinite(rates)) else 0.0
        pseudo = max(1e-4, 0.02 * m_rate)
        l2 = np.log2(rates + pseudo)
        l2_c = l2 - np.nanmean(l2, axis=1, keepdims=True)
        emp_bmax = np.nanmax(l2_c[:, 2:6], axis=1)
        emp_ends = np.fmax(l2_c[:, 0], l2_c[:, 7])
        emp_prom = emp_bmax - emp_ends

        sp_ok = np.isfinite(peak_d[:, gi]) & (np.abs(peak_d[:, gi]) <= h) & np.isfinite(sp_prom[:, gi]) & (sp_prom[:, gi] > float(min_prominence_log2))
        emp_ok = np.isfinite(emp_prom) & (emp_prom > float(min_prominence_log2)) & (n_grp[:, 0] > 0) & (n_grp[:, 7] > 0)
        joint_ok = sp_ok & emp_ok
        sig_omn = np.isfinite(p_omn[:, gi]) & (p_omn[:, gi] < 0.05)
        sig_nl = np.isfinite(p_nl[:, gi]) & (p_nl[:, gi] < 0.05)

        out[gname] = {
            "gene": gname,
            "q_spatial_bh": float(q_omn_bh[gi]),
            "q_nonlinear_bh": float(q_nl_bh[gi]),
            "med_peak_d": round(float(np.nanmedian(peak_d[:, gi])), 2) if np.any(np.isfinite(peak_d[:, gi])) else None,
            "per_donor_peak_d": [round(float(x), 1) if np.isfinite(x) else None for x in peak_d[:, gi]],
            "n_donors_spline_peak": int(np.sum(sp_ok)),
            "n_donors_emp_peak": int(np.sum(emp_ok)),
            "n_donors_joint_peak": int(np.sum(joint_ok)),
            "n_donors_joint_peak_sig_omn": int(np.sum(joint_ok & sig_omn)),
            "n_donors_joint_peak_sig_nl": int(np.sum(joint_ok & sig_nl)),
            "med_spline_prom_log2": round(float(np.nanmedian(sp_prom[:, gi])), 4) if np.any(np.isfinite(sp_prom[:, gi])) else None,
            "med_emp_prom_log2": round(float(np.nanmedian(emp_prom)), 4) if np.any(np.isfinite(emp_prom)) else None,
            "per_donor_emp_prom_log2": [round(float(x), 4) if np.isfinite(x) else None for x in emp_prom],
            "emp_binned_log2_profile": {bin_labels[b]: round(float(np.nanmedian(l2_c[:, b])), 4) for b in range(n_bins)},
        }
    return out


def audit_spatial_negative_controls(
    counts: Any,
    gene_names: Sequence[str],
    neg_mask: np.ndarray,
    is_target: np.ndarray,
    donors: Any,
    background_covariate: np.ndarray,
    *,
    fold_threshold: float = 3.0,
    min_donor_counts: int = 30,
    min_z: float = 4.0,
    min_donors_eligible: int = 2,
    total_counts_per_cell: np.ndarray | None = None,
    max_library_share: float = 0.005,
    max_median_fold_excess: float = 20.0,
) -> dict[str, Any]:
    """Audit negative-control probes for compartment enrichment AND global library-share spikes.

    1. **Compartment enrichment (`flagged_features`):** Flags negative-control features whose
       count rate per unit background_covariate (e.g. cell area) exceeds `fold_threshold` in the
       SAME direction with Poisson z-score >= `min_z` and at least `min_donor_counts` counts per
       donor across a strict majority (`> 50%`) of eligible donors (requiring at least
       `min_donors_eligible` eligible donors when `P >= 2`).
    2. **Global negative-probe spikes (`flagged_global_spikes`):** Flags negative-control probes
       that explode uniformly across compartments in one or more donors, either exceeding
       `max_library_share` of a donor's total transcripts (when biological genes are present in
       `counts` or `total_counts_per_cell` is passed) or exceeding `max_median_fold_excess` times
       the donor's median positive negative-control probe count (when >= 3 positive negative probes
       are present).

    Requires gene-major CSR or dense `(G, N)` counts.
    """
    genes = np.asarray(gene_names, dtype=str)
    G = len(genes)
    neg_idx = np.flatnonzero(np.asarray(neg_mask, dtype=bool))
    tgt = np.asarray(is_target, dtype=bool).reshape(-1)
    N = int(tgt.size)
    don = np.asarray(donors, dtype=str).reshape(-1)
    bg = np.asarray(background_covariate, dtype=np.float64).reshape(-1)
    donor_levels = sorted(set(don.tolist()))
    P_don = len(donor_levels)
    donor_masks = [don == d for d in donor_levels]
    req_elig = min(int(min_donors_eligible), P_don)
    is_csr = hasattr(counts, "indptr") and hasattr(counts, "indices") and hasattr(counts, "data")
    if is_csr and (getattr(counts, "format", "csr") == "csc" or len(counts.indptr) != G + 1):
        raise ValueError(
            f"audit_spatial_negative_controls requires gene-major CSR of shape ({G}, {N}), "
            f"got format={getattr(counts, 'format', 'unknown')!r}, indptr len={len(counts.indptr)}."
        )

    donor_lib: np.ndarray | None = None
    if total_counts_per_cell is not None:
        lib_cell = np.asarray(total_counts_per_cell, dtype=np.float64).reshape(-1)
        if lib_cell.size != N:
            raise ValueError(
                f"total_counts_per_cell length ({lib_cell.size}) must match N={N}."
            )
        donor_lib = np.array([float(np.sum(lib_cell[dm])) for dm in donor_masks], dtype=np.float64)
    elif neg_idx.size < G:
        if is_csr:
            lib_cell = np.bincount(
                np.asarray(counts.indices, dtype=np.int64),
                weights=np.asarray(counts.data, dtype=np.float64),
                minlength=N,
            )
        else:
            lib_cell = np.sum(np.asarray(counts, dtype=np.float64), axis=0)
        donor_lib = np.array([float(np.sum(lib_cell[dm])) for dm in donor_masks], dtype=np.float64)

    neg_donor_counts = np.zeros((neg_idx.size, P_don), dtype=np.float64)
    neg_totals = np.zeros(neg_idx.size, dtype=np.float64)
    flagged = []
    for k, gi in enumerate(neg_idx):
        if is_csr:
            row = np.zeros(N, dtype=np.float64)
            s, e = int(counts.indptr[gi]), int(counts.indptr[gi + 1])
            if e > s:
                np.add.at(row, counts.indices[s:e], counts.data[s:e])
        else:
            row = np.asarray(counts[gi], dtype=np.float64)
        tot = float(np.sum(row))
        neg_totals[k] = tot
        if tot <= 0.0:
            continue
        ratios = {}
        n_high = 0
        n_low = 0
        for d_i, (d, dm) in enumerate(zip(donor_levels, donor_masks)):
            c_all_d = float(np.sum(row[dm]))
            neg_donor_counts[k, d_i] = c_all_d
            if tot < float(min_donor_counts):
                continue
            mt = dm & tgt
            mr = dm & (~tgt)
            at = float(np.sum(bg[mt])); ar = float(np.sum(bg[mr]))
            if at <= 0.0 or ar <= 0.0:
                continue
            ct = float(np.sum(row[mt]))
            cr = float(np.sum(row[mr]))
            if (ct + cr) < float(min_donor_counts):
                continue
            p0 = at / (at + ar)
            mu_t = (ct + cr) * p0
            sd_t = math.sqrt(max((ct + cr) * p0 * (1.0 - p0), 1e-12))
            z_d = abs(ct - mu_t) / sd_t
            rt = (ct + 0.5) / at
            rr = (cr + 0.5) / ar
            fc = rt / rr
            ratios[d] = round(fc, 3)
            if z_d >= float(min_z):
                if fc >= fold_threshold:
                    n_high += 1
                elif fc <= 1.0 / fold_threshold:
                    n_low += 1
        if tot < float(min_donor_counts):
            continue
        n_elig = len(ratios)
        n_same_dir = max(n_high, n_low)
        if n_elig >= req_elig and n_same_dir >= max(req_elig, (n_elig // 2) + 1):
            flagged.append({
                "feature": str(genes[gi]),
                "total_counts": int(round(tot)),
                "direction": "target_enriched" if n_high >= n_low else "reference_enriched",
                "n_donors_extreme_same_dir": int(n_same_dir),
                "n_donors_checked": int(n_elig),
                "per_donor_bg_rate_ratio": ratios,
                "median_bg_rate_ratio": round(float(np.median(list(ratios.values()))), 3),
            })

    # Global negative-probe spike check (uniform library-share blowup or extreme probe excess)
    donor_med_neg = np.full(P_don, np.nan, dtype=np.float64)
    if neg_idx.size >= 3:
        for d_i in range(P_don):
            pos = neg_donor_counts[:, d_i]
            pos = pos[pos > 0.0]
            if pos.size >= 3:
                donor_med_neg[d_i] = float(np.median(pos))

    flagged_global_spikes = []
    for k, gi in enumerate(neg_idx):
        if neg_totals[k] < float(min_donor_counts):
            continue
        max_share = 0.0
        max_excess = 0.0
        top_donor = ""
        top_score = -1.0
        affected_donors: dict[str, dict[str, float]] = {}
        reasons: set[str] = set()
        for d_i, d in enumerate(donor_levels):
            c_d = float(neg_donor_counts[k, d_i])
            if c_d < float(min_donor_counts):
                continue
            share_d = (
                c_d / float(donor_lib[d_i])
                if (donor_lib is not None and donor_lib[d_i] > 0.0)
                else 0.0
            )
            excess_d = (
                c_d / float(donor_med_neg[d_i])
                if (math.isfinite(donor_med_neg[d_i]) and donor_med_neg[d_i] > 0.0)
                else 0.0
            )
            hit_share = donor_lib is not None and share_d >= float(max_library_share)
            hit_excess = (
                math.isfinite(donor_med_neg[d_i])
                and donor_med_neg[d_i] > 0.0
                and excess_d >= float(max_median_fold_excess)
            )
            if hit_share:
                reasons.add("library_share")
            if hit_excess:
                reasons.add("median_probe_excess")
            if hit_share or hit_excess:
                affected_donors[d] = {
                    "counts": int(round(c_d)),
                    "library_share": round(share_d, 6),
                    "fold_vs_median_neg": round(excess_d, 2),
                }
                score = max(
                    share_d / max(float(max_library_share), 1e-12),
                    excess_d / max(float(max_median_fold_excess), 1e-12),
                )
                if score > top_score:
                    top_score = score
                    top_donor = d
            if share_d > max_share:
                max_share = share_d
            if excess_d > max_excess:
                max_excess = excess_d
        if affected_donors:
            flagged_global_spikes.append({
                "feature": str(genes[gi]),
                "total_counts": int(round(neg_totals[k])),
                "max_donor_library_share": round(max_share, 6),
                "max_donor_median_excess": round(max_excess, 2),
                "top_donor": top_donor,
                "n_donors_affected": len(affected_donors),
                "reasons": sorted(reasons),
                "affected_donors": affected_donors,
            })

    return {
        "n_neg_controls": int(neg_idx.size),
        "n_flagged_compartment_enriched": len(flagged),
        "n_flagged_cross_reactive": len(flagged),
        "fold_threshold": float(fold_threshold),
        "flagged_features": flagged,
        "n_flagged_global_spikes": len(flagged_global_spikes),
        "flagged_global_spikes": flagged_global_spikes,
    }


__all__ = [
    "audit_spatial_negative_controls",
    "build_lr_product_matern32_spectral_basis",
    "build_matern32_spectral_basis",
    "build_paracrine_ring_operator",
    "compute_matern_spectral_variance",
    "compute_matern_spectral_variance_multi",
    "compute_signed_boundary_distance",
    "compute_spot_pitch",
    "generate_spatial_gene_receipt",
    "generate_spatial_lr_receipt",
    "partial_conjunction_donors",
    "run_spatial_cr2",
    "run_spatial_donor_conjunction",
    "run_spatial_gradient_cr2",
    "run_spatial_lr_niche_cr2",
    "run_spatial_multidf_spectral_cr2",
    "summarize_spatial_border_peaks",
]
