"""First-Class Single-Cell & Pseudobulk CR2 Plugin for quickmaffs.

Provides:
  1. Zero-copy ctypes bridge (`libquickmaffs_sparse.so`) for sparse genes-by-cells CSR
     Huberized NB-GLM fitting (`quickmaffs_fit_huber_nb_csr_f64`) and OpenMP CSR pseudobulk
     aggregation (`quickmaffs_pseudobulk_csr_f64`) with ZERO dense G x N allocation.
  2. `aggregate_pseudobulk`: donor or donor x cell-type aggregation supporting
     `scipy.sparse.csr_matrix` and `AnnData`-like objects.
  3. `fit_singlecell_cr2`: unified single-cell DE entry point with `mode="auto"`,
     `"cell_csr"`, and `"pseudobulk"`, combining donor-clustered CR2 sandwich covariance,
     Stefanski-Boos joint M-estimation dispersion influence, Smyth small-P EB moderation,
     and exact analytical scale-uncertainty propagation (`q_scale`, `gamma_star`).
  4. `bulk_vs_singlecell_attribution`: malignant-vs.-microenvironment expression specificity
     attribution for bulk tumor DEGs.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import ctypes
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np

from .._design import empty_arm_direction, explicit_intercept, predictor_basis, reduce_observed_design
from .._identifiers import _validate_fit_params, factor_ids, id_key, identifier_values
from ..huber_nb import (
    _check_cluster_design_leverage,
    _mallows_leverage_weights,
    _resolve_groups_arg,
)
from ..inference import _validate_unit_ids, adaptive_cauchy_shrinkage, bh_adjust, efron_empirical_null
from ..pipeline import run_de
from ..scale import (
    dispersion_unbiased_size_factors,
    median_of_ratios_size_factors,
    normalize_norm_method,
    scale_propagate_from_fit,
)

_SPARSE_LIB: ctypes.CDLL | None = None
_SPARSE_LIB_SEARCHED = False


def _find_sparse_library_path() -> Path | None:
    from .._native_loader import find_native_library

    p = find_native_library(
        "libquickmaffs_sparse.so",
        env_var="QUICKMAFFS_SPARSE_SO",
        required_symbol="quickmaffs_fit_huber_nb_csr_f64",
    )
    if p is not None:
        try:
            lib = ctypes.CDLL(str(p))
            if hasattr(lib, "quickmaffs_pseudobulk_csr_f64"):
                return p
        except OSError:
            return None
    return None


def active_sparse_backend_path() -> str | None:
    p = _find_sparse_library_path()
    return str(p) if p is not None else None


def _load_sparse_lib() -> ctypes.CDLL | None:
    global _SPARSE_LIB, _SPARSE_LIB_SEARCHED
    if _SPARSE_LIB_SEARCHED:
        return _SPARSE_LIB
    _SPARSE_LIB_SEARCHED = True
    path = _find_sparse_library_path()
    if path is None:
        return None
    lib = ctypes.CDLL(str(path))

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.quickmaffs_pseudobulk_csr_f64.argtypes = [
        c_i64_p,  # indptr
        c_i32_p,  # indices
        c_f64_p,  # data
        ctypes.c_size_t,  # G
        ctypes.c_size_t,  # N_cells
        c_i32_p,  # group_ids
        ctypes.c_size_t,  # n_groups
        c_f64_p,  # out_counts (G * n_groups)
    ]
    lib.quickmaffs_pseudobulk_csr_f64.restype = ctypes.c_int

    lib.quickmaffs_fit_huber_nb_csr_f64.argtypes = [
        c_i64_p,  # indptr
        c_i32_p,  # indices
        c_f64_p,  # data
        c_f64_p,  # X
        c_f64_p,  # log_offset (length N)
        c_f64_p,  # contrast
        c_i32_p,  # groups (nullable)
        c_i32_p,  # clusters (nullable)
        ctypes.c_size_t,  # G
        ctypes.c_size_t,  # N
        ctypes.c_size_t,  # F
        ctypes.c_double,  # c_huber
        ctypes.c_int,  # use_sample_weights
        ctypes.c_size_t,  # max_iter
        ctypes.c_double,  # tol
        ctypes.c_double,  # eb_small_n_threshold
        ctypes.c_size_t,  # n_threads
        ctypes.c_int,  # fast_moments
        c_f64_p,  # out_beta
        c_f64_p,  # out_lfc_log2
        c_f64_p,  # out_se_log2
        c_f64_p,  # out_se_model_log2
        c_f64_p,  # out_t_stat
        c_f64_p,  # out_df_eff
        c_f64_p,  # out_p_raw
        c_f64_p,  # out_phi_group
        ctypes.c_size_t,  # out_phi_group_cols
        c_f64_p,  # out_sample_weights
        c_u8_p,  # out_converged
        c_i32_p,  # out_n_iter
    ]
    lib.quickmaffs_fit_huber_nb_csr_f64.restype = ctypes.c_int
    lib.quickmaffs_fit_huber_nb_csr_f64_v2.argtypes = lib.quickmaffs_fit_huber_nb_csr_f64.argtypes + [c_u8_p]
    lib.quickmaffs_fit_huber_nb_csr_f64_v2.restype = ctypes.c_int

    if hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v3"):
        lib.quickmaffs_fit_huber_nb_csr_f64_v3.argtypes = lib.quickmaffs_fit_huber_nb_csr_f64_v2.argtypes + [ctypes.c_int]
        lib.quickmaffs_fit_huber_nb_csr_f64_v3.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v4"):
        lib.quickmaffs_fit_huber_nb_csr_f64_v4.argtypes = lib.quickmaffs_fit_huber_nb_csr_f64_v3.argtypes + [ctypes.c_int]
        lib.quickmaffs_fit_huber_nb_csr_f64_v4.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v5"):
        lib.quickmaffs_fit_huber_nb_csr_f64_v5.argtypes = lib.quickmaffs_fit_huber_nb_csr_f64_v4.argtypes + [ctypes.c_int]
        lib.quickmaffs_fit_huber_nb_csr_f64_v5.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v6"):
        lib.quickmaffs_fit_huber_nb_csr_f64_v6.argtypes = lib.quickmaffs_fit_huber_nb_csr_f64_v5.argtypes + [
            c_f64_p,  # out_var_sand_raw
            c_f64_p,  # out_mean_mu
            c_f64_p,  # out_poisson_var
            c_u8_p,   # out_is_separated
            c_f64_p,  # out_df_raw
            c_f64_p,  # out_score_gram
            ctypes.c_size_t,  # score_gram_dim
            c_f64_p,  # out_score_gram_diag_norm
            c_i64_p,  # out_score_gram_n_genes
        ]
        lib.quickmaffs_fit_huber_nb_csr_f64_v6.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v7"):
        lib.quickmaffs_fit_huber_nb_csr_f64_v7.argtypes = lib.quickmaffs_fit_huber_nb_csr_f64_v6.argtypes + [
            c_f64_p,  # obs_weights (nullable)
            c_f64_p,  # out_max_cl_lev (nullable)
        ]
        lib.quickmaffs_fit_huber_nb_csr_f64_v7.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_cell_major_bin_accumulate_f64"):
        lib.quickmaffs_cell_major_bin_accumulate_f64.argtypes = [
            c_i64_p,          # indptr
            c_i32_p,          # indices
            c_f64_p,          # data
            ctypes.c_size_t,  # n_cells
            ctypes.c_size_t,  # n_genes
            c_i32_p,          # bin_ids
            c_f64_p,          # cell_lib_sizes (nullable)
            ctypes.c_size_t,  # n_bins
            ctypes.c_size_t,  # n_threads
            c_i64_p,          # out_n_cells
            c_f64_p,          # out_sum_lib
            c_f64_p,          # out_sum_log_lib
            c_f64_p,          # out_sum_lib2
            c_f64_p,          # out_sum_y
            c_f64_p,          # out_sum_y2
            c_i64_p,          # out_nnz (nullable)
        ]
        lib.quickmaffs_cell_major_bin_accumulate_f64.restype = ctypes.c_int
    if hasattr(lib, "quickmaffs_csr_row_sums_f64"):
        lib.quickmaffs_csr_row_sums_f64.argtypes = [
            c_i64_p,          # indptr
            c_f64_p,          # data
            ctypes.c_size_t,  # n_rows
            ctypes.c_size_t,  # n_threads
            c_f64_p,          # out_row_sums
        ]
        lib.quickmaffs_csr_row_sums_f64.restype = ctypes.c_int
    _SPARSE_LIB = lib
    return _SPARSE_LIB


def sparse_native_available() -> bool:
    """Return True if the compiled `libquickmaffs_sparse` C-ABI library is available."""
    return _load_sparse_lib() is not None


def _is_anndata_like(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var")


def _is_sparse_like(obj: Any) -> bool:
    return (
        not isinstance(obj, np.ndarray)
        and hasattr(obj, "shape")
        and (
            hasattr(obj, "tocsr")
            or (hasattr(obj, "indptr") and hasattr(obj, "indices") and hasattr(obj, "data"))
        )
    )


class SparseCSC:
    """Minimal pure-NumPy CSC container supporting column slicing and CSR conversion (zero SciPy)."""

    __slots__ = ("data", "indices", "indptr", "shape", "dtype")
    format = "csc"

    def __init__(self, data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]):
        self.data = np.asarray(data)
        self.indices = np.asarray(indices)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.shape = (int(shape[0]), int(shape[1]))
        if self.shape[0] < 0 or self.shape[1] < 0:
            raise ValueError(f"SparseCSC shape must be non-negative, got {self.shape}.")
        if self.indptr.ndim != 1 or self.indptr.size != self.shape[1] + 1:
            raise ValueError(
                f"SparseCSC indptr length ({self.indptr.size}) must equal n_cols + 1 ({self.shape[1] + 1})."
            )
        if self.data.ndim != 1 or self.indices.ndim != 1 or self.data.size != self.indices.size:
            raise ValueError(
                f"SparseCSC data ({self.data.shape}) and indices ({self.indices.shape}) must be 1-D with equal length."
            )
        if int(self.indptr[0]) != 0 or int(self.indptr[-1]) != int(self.data.size) or bool(np.any(np.diff(self.indptr) < 0)):
            raise ValueError(
                f"SparseCSC indptr must start at 0, be non-decreasing, and end at nnz={self.data.size}."
            )
        if self.indices.size > 0:
            if not np.issubdtype(self.indices.dtype, np.integer):
                raise ValueError(f"SparseCSC indices must have integer dtype, got {self.indices.dtype}.")
            if int(np.min(self.indices)) < 0 or int(np.max(self.indices)) >= self.shape[0]:
                raise ValueError(
                    f"SparseCSC row indices must lie in [0, {self.shape[0] - 1}]."
                )
        self.dtype = self.data.dtype

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    @property
    def T(self) -> "SparseCSR":
        return SparseCSR(self.data, self.indices, self.indptr, (self.shape[1], self.shape[0]))

    def tocsr(self) -> "SparseCSR":
        G, N = self.shape
        if self.data.size == 0:
            return SparseCSR(
                np.zeros(0, dtype=self.data.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(G + 1, dtype=np.int64),
                self.shape,
            )
        col_ids = np.repeat(np.arange(N, dtype=np.int32), np.diff(self.indptr))
        order = np.argsort(self.indices, kind="stable")
        rows_s = self.indices[order]
        cols_s = col_ids[order]
        data_s = self.data[order]
        row_counts = np.bincount(rows_s, minlength=G)
        row_indptr = np.empty(G + 1, dtype=np.int64)
        row_indptr[0] = 0
        np.cumsum(row_counts, out=row_indptr[1:])
        return SparseCSR(data_s, cols_s, row_indptr, self.shape)


class SparseCSR:
    """Minimal pure-NumPy CSR container with duck-typed SciPy CSR parity (zero SciPy).

    Use ``shape=(n_genes, n_cells)`` (gene-major) for direct low-level engines such as
    ``run_spatial_gradient_cr2`` and ``fit_singlecell_cr2``, or ``shape=(n_cells, n_genes)``
    (cell-major) for AnnData-like wrappers (call ``.T.tocsr()`` to transpose orientation).
    """

    __slots__ = ("data", "indices", "indptr", "shape", "dtype")
    format = "csr"

    def __init__(self, data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]):
        self.data = np.asarray(data)
        self.indices = np.asarray(indices)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.shape = (int(shape[0]), int(shape[1]))
        if self.shape[0] < 0 or self.shape[1] < 0:
            raise ValueError(f"SparseCSR shape must be non-negative, got {self.shape}.")
        if self.indptr.ndim != 1 or self.indptr.size != self.shape[0] + 1:
            raise ValueError(
                f"SparseCSR indptr length ({self.indptr.size}) must equal n_rows + 1 ({self.shape[0] + 1})."
            )
        if self.data.ndim != 1 or self.indices.ndim != 1 or self.data.size != self.indices.size:
            raise ValueError(
                f"SparseCSR data ({self.data.shape}) and indices ({self.indices.shape}) must be 1-D with equal length."
            )
        if int(self.indptr[0]) != 0 or int(self.indptr[-1]) != int(self.data.size) or bool(np.any(np.diff(self.indptr) < 0)):
            raise ValueError(
                f"SparseCSR indptr must start at 0, be non-decreasing, and end at nnz={self.data.size}."
            )
        if self.indices.size > 0:
            if not np.issubdtype(self.indices.dtype, np.integer):
                raise ValueError(f"SparseCSR indices must have integer dtype, got {self.indices.dtype}.")
            if int(np.min(self.indices)) < 0 or int(np.max(self.indices)) >= self.shape[1]:
                raise ValueError(
                    f"SparseCSR column indices must lie in [0, {self.shape[1] - 1}]."
                )
        self.dtype = self.data.dtype

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    @property
    def T(self) -> SparseCSC:
        return SparseCSC(self.data, self.indices, self.indptr, (self.shape[1], self.shape[0]))

    def tocsr(self) -> "SparseCSR":
        return self

    def copy(self) -> "SparseCSR":
        return SparseCSR(self.data.copy(), self.indices.copy(), self.indptr.copy(), self.shape)

    def astype(self, dtype: Any) -> "SparseCSR":
        return SparseCSR(self.data.astype(dtype), self.indices.copy(), self.indptr.copy(), self.shape)

    def slice(
        self,
        rows: Sequence[int] | np.ndarray | None = None,
        cols: Sequence[int] | np.ndarray | None = None,
    ) -> "SparseCSR":
        """Vectorized O(nnz) zero-SciPy row and/or column subsetting returning a new ``SparseCSR``.

        Accepts boolean masks or integer index arrays (including negative indices; column indices
        must be unique when subsetting columns).
        """
        G, N = self.shape

        def _parse_sel(sel: Any, dim: int, label: str) -> np.ndarray:
            arr = np.asarray(sel)
            if arr.dtype == np.bool_:
                if arr.ndim != 1 or arr.size != dim:
                    raise ValueError(f"Boolean {label} mask must have length {dim}, got shape {arr.shape}.")
                return np.flatnonzero(arr).astype(np.int64)
            if arr.size == 0 and isinstance(sel, (list, tuple)):
                return np.zeros(0, dtype=np.int64)
            if arr.dtype.kind not in ("i", "u"):
                raise TypeError(
                    f"{label.capitalize()} selector must be a boolean mask or integer indices, got dtype {arr.dtype}."
                )
            flat = arr.reshape(-1)
            if flat.size == 0:
                return np.zeros(0, dtype=np.int64)
            if flat.dtype.kind == "u":
                if int(np.max(flat)) >= dim:
                    raise IndexError(f"{label.capitalize()} indices out of bounds for size={dim}.")
                if int(np.max(flat)) > np.iinfo(np.int64).max:
                    return flat.astype(np.uint64, copy=False)
                return flat.astype(np.int64, copy=False)
            idx = flat.astype(np.int64, copy=False)
            idx = np.where(idx < 0, idx + dim, idx)
            if int(np.min(idx)) < 0 or int(np.max(idx)) >= dim:
                raise IndexError(f"{label.capitalize()} indices out of bounds for size={dim}.")
            return idx

        if rows is None:
            row_idx = None
            G_new = G
        else:
            row_idx = _parse_sel(rows, G, "row")
            G_new = int(row_idx.size)

        if cols is None:
            col_idx = None
            N_new = N
        else:
            col_idx = _parse_sel(cols, N, "column")
            N_new = int(col_idx.size)
            if N_new > 0 and np.unique(col_idx).size != N_new:
                raise ValueError("SparseCSR.slice(cols=...) requires unique column indices.")

        keep_idx_dtype = self.indices.dtype if cols is None else (
            np.int64 if (N_new > np.iinfo(np.int32).max or self.indices.dtype == np.int64) else np.int32
        )
        if G_new == 0 or N_new == 0 or self.data.size == 0:
            return SparseCSR(
                np.zeros(0, dtype=self.data.dtype),
                np.zeros(0, dtype=keep_idx_dtype),
                np.zeros(G_new + 1, dtype=np.int64),
                (G_new, N_new),
            )

        if row_idx is None:
            s_data = self.data
            s_indices = self.indices
            s_indptr = self.indptr
        else:
            starts = self.indptr[row_idx]
            lens = self.indptr[row_idx + 1] - starts
            tot = int(np.sum(lens))
            s_indptr = np.empty(G_new + 1, dtype=np.int64)
            s_indptr[0] = 0
            np.cumsum(lens, out=s_indptr[1:])
            if tot == 0:
                return SparseCSR(
                    np.zeros(0, dtype=self.data.dtype),
                    np.zeros(0, dtype=keep_idx_dtype),
                    s_indptr,
                    (G_new, N_new),
                )
            # Vectorized ragged gather without per-row Python loops
            nz_rows = lens > 0
            nz_starts = starts[nz_rows]
            nz_lens = lens[nz_rows]
            nz_offsets = np.cumsum(nz_lens) - nz_lens
            gather = np.arange(tot, dtype=np.int64) + np.repeat(nz_starts - nz_offsets, nz_lens)
            s_data = self.data[gather]
            s_indices = self.indices[gather]

        if col_idx is None:
            return SparseCSR(
                s_data.copy() if row_idx is None else s_data,
                s_indices.copy() if row_idx is None else s_indices,
                s_indptr.copy() if row_idx is None else s_indptr,
                (G_new, N_new),
            )

        if N <= 16_777_216:
            col_map = np.full(N, -1, dtype=keep_idx_dtype)
            col_map[col_idx] = np.arange(N_new, dtype=keep_idx_dtype)
            new_cols = col_map[s_indices]
            keep = new_cols >= 0
        else:
            # Sparse O(N_new) column remapping for huge virtual column dimensions (avoids multi-GiB LUT)
            # Keep both arrays in a common integer dtype (never promote int64 + uint64 -> float64)
            cmp_dtype = np.uint64 if (s_indices.dtype == np.uint64 or col_idx.dtype == np.uint64) else np.int64
            order_c = np.argsort(col_idx)
            sorted_c = col_idx[order_c].astype(cmp_dtype, copy=False)
            s_idx_cmp = s_indices.astype(cmp_dtype, copy=False)
            pos = np.searchsorted(sorted_c, s_idx_cmp)
            in_b = pos < N_new
            pos_safe = np.where(in_b, pos, 0)
            keep = in_b & (sorted_c[pos_safe] == s_idx_cmp)
            new_cols = order_c[pos_safe].astype(keep_idx_dtype, copy=False)
        if not bool(np.any(keep)):
            return SparseCSR(
                np.zeros(0, dtype=self.data.dtype),
                np.zeros(0, dtype=keep_idx_dtype),
                np.zeros(G_new + 1, dtype=np.int64),
                (G_new, N_new),
            )
        row_ids = np.repeat(np.arange(G_new, dtype=np.int64), np.diff(s_indptr))
        kept_rows = row_ids[keep]
        counts = np.bincount(kept_rows, minlength=G_new)
        out_indptr = np.empty(G_new + 1, dtype=np.int64)
        out_indptr[0] = 0
        np.cumsum(counts, out=out_indptr[1:])
        return SparseCSR(s_data[keep].copy(), new_cols[keep].copy(), out_indptr, (G_new, N_new))

    def sum_duplicates(self) -> None:
        G, _ = self.shape
        if G == 0 or self.data.size == 0:
            return
        new_indptr = np.empty(G + 1, dtype=np.int64)
        new_indptr[0] = 0
        idx_parts: list[np.ndarray] = []
        dat_parts: list[np.ndarray] = []
        for r in range(G):
            s0 = int(self.indptr[r])
            s1 = int(self.indptr[r + 1])
            if s0 == s1:
                new_indptr[r + 1] = new_indptr[r]
                continue
            ci = self.indices[s0:s1]
            dv = self.data[s0:s1]
            if ci.size > 1 and np.any(ci[1:] <= ci[:-1]):
                order = np.argsort(ci, kind="mergesort")
                ci = ci[order]
                dv = dv[order]
                if np.any(ci[1:] == ci[:-1]):
                    is_new = np.concatenate(([True], ci[1:] != ci[:-1]))
                    starts = np.flatnonzero(is_new)
                    ci = ci[starts]
                    dv = np.add.reduceat(dv, starts)
            idx_parts.append(ci)
            dat_parts.append(dv)
            new_indptr[r + 1] = new_indptr[r] + ci.size
        self.indptr = new_indptr
        if idx_parts:
            self.indices = np.concatenate(idx_parts)
            self.data = np.concatenate(dat_parts)
        else:
            self.indices = np.zeros(0, dtype=self.indices.dtype)
            self.data = np.zeros(0, dtype=self.data.dtype)

    def eliminate_zeros(self) -> None:
        G, _ = self.shape
        if self.data.size == 0:
            return
        keep = self.data != 0
        if bool(np.all(keep)):
            return
        row_ids = np.repeat(np.arange(G, dtype=np.int64), np.diff(self.indptr))
        row_ids_k = row_ids[keep]
        counts = np.bincount(row_ids_k, minlength=G)
        self.indptr = np.empty(G + 1, dtype=np.int64)
        self.indptr[0] = 0
        np.cumsum(counts, out=self.indptr[1:])
        self.indices = self.indices[keep]
        self.data = self.data[keep]

    def tocsc(self) -> SparseCSC:
        G, N = self.shape
        if self.data.size == 0:
            return SparseCSC(
                np.zeros(0, dtype=self.data.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(N + 1, dtype=np.int64),
                self.shape,
            )
        row_ids = np.repeat(np.arange(G, dtype=np.int32), np.diff(self.indptr))
        order = np.argsort(self.indices, kind="mergesort")
        cols_s = self.indices[order]
        rows_s = row_ids[order]
        data_s = self.data[order]
        col_counts = np.bincount(cols_s, minlength=N)
        col_indptr = np.empty(N + 1, dtype=np.int64)
        col_indptr[0] = 0
        np.cumsum(col_counts, out=col_indptr[1:])
        return SparseCSC(data_s, rows_s, col_indptr, self.shape)

    def toarray(self) -> np.ndarray:
        G, N = self.shape
        out = np.zeros((G, N), dtype=self.data.dtype)
        if self.data.size > 0:
            row_ids = np.repeat(np.arange(G, dtype=np.int64), np.diff(self.indptr))
            np.add.at(out, (row_ids, self.indices), self.data)
        return out

    def __getitem__(self, key: Any) -> "_SimpleCSR":
        G, N = self.shape
        row_key = key
        col_key = None
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("CSR indexing expects 1 or 2 dimensions.")
            row_key, col_key = key
        if isinstance(row_key, slice):
            r_idx = np.arange(*row_key.indices(G), dtype=np.int64)
        elif isinstance(row_key, (int, np.integer)):
            ri = int(row_key)
            if ri < 0:
                ri += G
            if ri < 0 or ri >= G:
                raise IndexError(f"row index {row_key} out of bounds for axis 0 with size {G}.")
            r_idx = np.array([ri], dtype=np.int64)
        else:
            rk = np.asarray(row_key)
            if rk.dtype == bool:
                if rk.ndim != 1 or rk.size != G:
                    raise IndexError(f"boolean row mask length {rk.size} does not match {G}.")
                r_idx = np.flatnonzero(rk)
            else:
                r_idx = rk.astype(np.int64).ravel()
                r_idx = np.where(r_idx < 0, r_idx + G, r_idx)
                if np.any((r_idx < 0) | (r_idx >= G)):
                    raise IndexError(f"row index out of bounds for axis 0 with size {G}.")

        n_out_r = int(r_idx.size)
        new_indptr = np.empty(n_out_r + 1, dtype=np.int64)
        new_indptr[0] = 0
        idx_parts: list[np.ndarray] = []
        dat_parts: list[np.ndarray] = []
        for out_r, r in enumerate(r_idx):
            s0 = int(self.indptr[int(r)])
            s1 = int(self.indptr[int(r) + 1])
            idx_parts.append(self.indices[s0:s1])
            dat_parts.append(self.data[s0:s1])
            new_indptr[out_r + 1] = new_indptr[out_r] + (s1 - s0)
        sub_indices = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=self.indices.dtype)
        sub_data = np.concatenate(dat_parts) if dat_parts else np.zeros(0, dtype=self.data.dtype)
        sub = _SimpleCSR(sub_data, sub_indices, new_indptr, (n_out_r, N))
        if col_key is None or (isinstance(col_key, slice) and col_key == slice(None)):
            return sub
        if isinstance(col_key, slice):
            c_idx = np.arange(*col_key.indices(N), dtype=np.int64)
        elif isinstance(col_key, (int, np.integer)):
            ci = int(col_key)
            if ci < 0:
                ci += N
            if ci < 0 or ci >= N:
                raise IndexError(f"column index {col_key} out of bounds for axis 1 with size {N}.")
            c_idx = np.array([ci], dtype=np.int64)
        else:
            ck = np.asarray(col_key)
            if ck.dtype == bool:
                if ck.ndim != 1 or ck.size != N:
                    raise IndexError(f"boolean column mask length {ck.size} does not match {N}.")
                c_idx = np.flatnonzero(ck)
            else:
                c_idx = ck.astype(np.int64).ravel()
                c_idx = np.where(c_idx < 0, c_idx + N, c_idx)
                if np.any((c_idx < 0) | (c_idx >= N)):
                    raise IndexError(f"column index out of bounds for axis 1 with size {N}.")
        n_out_c = int(c_idx.size)
        if n_out_c == 0 or sub.data.size == 0:
            return _SimpleCSR(
                np.zeros(0, dtype=sub.data.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(n_out_r + 1, dtype=np.int64),
                (n_out_r, n_out_c),
            )
        if np.unique(c_idx).size == n_out_c:
            col_map = np.full(N, -1, dtype=np.int64)
            col_map[c_idx] = np.arange(n_out_c, dtype=np.int64)
            mapped = col_map[sub.indices]
            keep = mapped >= 0
            row_ids = np.repeat(np.arange(n_out_r, dtype=np.int64), np.diff(sub.indptr))
            counts = np.bincount(row_ids[keep], minlength=n_out_r)
            out_indptr = np.empty(n_out_r + 1, dtype=np.int64)
            out_indptr[0] = 0
            np.cumsum(counts, out=out_indptr[1:])
            return _SimpleCSR(sub.data[keep], mapped[keep].astype(np.int32), out_indptr, (n_out_r, n_out_c))
        # Repeated column indices: emit every selected column position faithfully
        col_positions: dict[int, list[int]] = {}
        for out_c, src_c in enumerate(c_idx):
            col_positions.setdefault(int(src_c), []).append(out_c)
        out_indptr = np.empty(n_out_r + 1, dtype=np.int64)
        out_indptr[0] = 0
        c_parts: list[np.ndarray] = []
        d_parts: list[np.ndarray] = []
        for r in range(n_out_r):
            s0 = int(sub.indptr[r])
            s1 = int(sub.indptr[r + 1])
            row_cols: list[int] = []
            row_vals: list[Any] = []
            for p_idx in range(s0, s1):
                poss = col_positions.get(int(sub.indices[p_idx]))
                if poss is not None:
                    val = sub.data[p_idx]
                    for oc in poss:
                        row_cols.append(oc)
                        row_vals.append(val)
            if row_cols:
                c_parts.append(np.asarray(row_cols, dtype=np.int32))
                d_parts.append(np.asarray(row_vals, dtype=sub.data.dtype))
            out_indptr[r + 1] = out_indptr[r] + len(row_cols)
        out_idx = np.concatenate(c_parts) if c_parts else np.zeros(0, dtype=np.int32)
        out_dat = np.concatenate(d_parts) if d_parts else np.zeros(0, dtype=sub.data.dtype)
        return SparseCSR(out_dat, out_idx, out_indptr, (n_out_r, n_out_c))


# Backwards-compatible internal aliases
_SimpleCSC = SparseCSC
_SimpleCSR = SparseCSR


def _dense_to_csr(arr: np.ndarray) -> _SimpleCSR:
    """Convert 2D dense ndarray to pure-NumPy `_SimpleCSR` preserving NaNs/negatives."""
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {mat.shape}.")
    G, N = mat.shape
    rows, cols = np.nonzero(mat)
    counts = np.bincount(rows, minlength=G)
    indptr = np.empty(G + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return _SimpleCSR(mat[rows, cols].copy(), cols.astype(np.int32), indptr, (G, N))


def _vstack_csr(chunks: list[Any], n_cols: int) -> _SimpleCSR:
    """Vertically concatenate CSR chunks into a `_SimpleCSR` (zero SciPy)."""
    if not chunks:
        return _SimpleCSR(
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            (0, int(n_cols)),
        )
    total_rows = sum(int(c.shape[0]) for c in chunks)
    indptr = np.empty(total_rows + 1, dtype=np.int64)
    indptr[0] = 0
    r_off = 0
    nnz_off = 0
    idx_parts: list[np.ndarray] = []
    dat_parts: list[np.ndarray] = []
    for ch in chunks:
        if int(ch.shape[1]) != int(n_cols):
            raise ValueError(
                f"CSR chunk has {int(ch.shape[1])} columns, expected {int(n_cols)}."
            )
        nr = int(ch.shape[0])
        ip = np.asarray(ch.indptr, dtype=np.int64)
        indptr[r_off + 1 : r_off + nr + 1] = ip[1:] + nnz_off
        r_off += nr
        nnz_off += int(ip[-1])
        idx_parts.append(np.asarray(ch.indices))
        dat_parts.append(np.asarray(ch.data, dtype=np.float64))
    indices = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int32)
    data = np.concatenate(dat_parts) if dat_parts else np.zeros(0, dtype=np.float64)
    return _SimpleCSR(data, indices, indptr, (total_rows, int(n_cols)))


def _csr_aggregate_cols(csr: Any, cell_gid: np.ndarray, n_groups: int) -> np.ndarray:
    """Pure-NumPy O(nnz) CSR column-group aggregation (zero SciPy)."""
    G, _ = csr.shape
    out = np.zeros((G, n_groups), dtype=np.float64)
    if G == 0 or n_groups == 0 or csr.data.size == 0:
        return out
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int64)
    data = np.asarray(csr.data, dtype=np.float64)
    row_ids = np.repeat(np.arange(G, dtype=np.int64), np.diff(indptr))
    gids = cell_gid[indices]
    valid = gids >= 0
    if np.any(valid):
        np.add.at(out, (row_ids[valid], gids[valid]), data[valid])
    return out


def _valid_csr_rows_on_cols(csr: Any, col_mask: np.ndarray) -> np.ndarray:
    """Return boolean row mask where all stored entries on `col_mask` are finite and >= 0."""
    data = np.asarray(csr.data)
    indices = np.asarray(csr.indices)
    in_col = col_mask[indices]
    bad = np.flatnonzero(in_col & (~np.isfinite(data) | (data < 0)))
    valid = np.ones(csr.shape[0], dtype=bool)
    if bad.size > 0:
        valid[np.searchsorted(csr.indptr[1:], bad, side="right")] = False
    return valid


def _as_genes_by_cells_csr(counts_or_adata: Any) -> Any:
    """Return a genes-by-cells float64 CSR matrix (duck-typed or SciPy) with zero dense G x N copy."""
    if _is_anndata_like(counts_or_adata):
        mat = counts_or_adata.X
        # AnnData stores cells x genes -> transpose to genes x cells
        if _is_sparse_like(mat):
            csr = mat.T.tocsr()
        else:
            csr = _dense_to_csr(np.asarray(mat, dtype=np.float64).T)
    elif _is_sparse_like(counts_or_adata):
        if hasattr(counts_or_adata, "tocsr"):
            csr = counts_or_adata.tocsr()
            if not hasattr(csr, "__getitem__"):
                csr = _SimpleCSR(csr.data, csr.indices, csr.indptr, csr.shape)
        else:
            if getattr(counts_or_adata, "format", None) == "csc":
                raise ValueError("CSC sparse input must implement .tocsr() before CSR processing.")
            if len(counts_or_adata.indptr) != int(counts_or_adata.shape[0]) + 1:
                raise ValueError(
                    f"Duck-typed CSR indptr length {len(counts_or_adata.indptr)} does not match "
                    f"n_rows + 1 ({int(counts_or_adata.shape[0]) + 1})."
                )
            csr = (
                counts_or_adata
                if hasattr(counts_or_adata, "__getitem__")
                else _SimpleCSR(
                    counts_or_adata.data,
                    counts_or_adata.indices,
                    counts_or_adata.indptr,
                    counts_or_adata.shape,
                )
            )
    else:
        csr = _dense_to_csr(np.asarray(counts_or_adata, dtype=np.float64))

    if csr.dtype != np.float64:
        csr = csr.astype(np.float64)
    return csr


def _csr_c_buffers(csr: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return contiguous C-typed CSR arrays `(indptr: i64, indices: i32, data: f64)` with bounds validation."""
    n_rows, n_cols = int(csr.shape[0]), int(csr.shape[1])
    indptr = np.ascontiguousarray(csr.indptr, dtype=np.int64).reshape(-1)
    if indptr.shape[0] != n_rows + 1:
        raise ValueError(f"CSR indptr length ({indptr.shape[0]}) must equal n_rows + 1 ({n_rows + 1}).")
    nnz = int(indptr[-1])
    if int(indptr[0]) != 0 or nnz < 0:
        raise ValueError("CSR indptr must start at 0 with non-negative total nnz.")
    if n_rows > 0 and np.any(indptr[1:] < indptr[:-1]):
        raise ValueError("CSR indptr must be monotonically non-decreasing.")
    idx_raw = np.asarray(csr.indices).reshape(-1)
    if idx_raw.size < nnz:
        raise ValueError(f"CSR indices length ({idx_raw.size}) is smaller than indptr[-1] ({nnz}).")
    if nnz > 0:
        idx_slice = idx_raw[:nnz]
        idx_min = int(np.min(idx_slice))
        idx_max = int(np.max(idx_slice))
        if idx_min < 0 or idx_max >= n_cols:
            raise ValueError(f"CSR column indices out of bounds for n_cols={n_cols} (min={idx_min}, max={idx_max}).")
        if idx_max >= (1 << 31):
            raise OverflowError(
                f"CSR column index {idx_max} exceeds int32 maximum ({(1 << 31) - 1}); "
                "native sparse kernel requires 32-bit column indices."
            )
    dat_raw = np.asarray(csr.data, dtype=np.float64).reshape(-1)
    if dat_raw.size < nnz:
        raise ValueError(f"CSR data length ({dat_raw.size}) is smaller than indptr[-1] ({nnz}).")
    indices = np.ascontiguousarray(idx_raw[:nnz], dtype=np.int32)
    data = np.ascontiguousarray(dat_raw[:nnz], dtype=np.float64)
    return indptr, indices, data


def _valid_csr_rows(csr: Any) -> np.ndarray:
    bad = np.flatnonzero(~np.isfinite(csr.data) | (csr.data < 0))
    valid = np.ones(csr.shape[0], dtype=bool)
    valid[np.searchsorted(csr.indptr[1:], bad, side="right")] = False
    return valid


def sparse_median_of_ratios_size_factors(counts_csr: Any) -> np.ndarray:
    """Compute median ratios over complete rows, counting implicit zeros."""
    csr = _as_genes_by_cells_csr(counts_csr)
    csr = csr[_valid_csr_rows(csr)]
    csr.sum_duplicates()
    csr.eliminate_zeros()
    G, N = csr.shape
    if not G or not N or not csr.nnz:
        return np.ones(N)
    nnz = np.diff(csr.indptr)
    keep = nnz >= 0.5 * N
    if keep.sum() < 20:
        keep = nnz > 0.1 * N
    if not keep.any():
        keep = nnz > 0
    ratios = csr[keep]
    npos = np.diff(ratios.indptr)
    log_sum = np.add.reduceat(np.log(ratios.data), ratios.indptr[:-1])
    ratios.data /= np.repeat(np.exp(log_sum / npos), npos)
    ratios = ratios.tocsc()
    sf = np.empty(N)
    capped = np.empty(N)
    means = np.empty(N)
    n_rows = ratios.shape[0]
    middle = np.array([(n_rows - 1) // 2, n_rows // 2])
    for i in range(N):
        col = ratios.data[ratios.indptr[i]:ratios.indptr[i + 1]]
        implicit_zeros = n_rows - col.size
        ranks = middle[middle >= implicit_zeros] - implicit_zeros
        sf[i] = 0.5 * np.sum(np.partition(col, ranks)[ranks]) if ranks.size else 0.0
        means[i] = np.sum(col) / n_rows
        inliers = col[col <= 6 * max(means[i], 1e-12)]
        capped[i] = np.sum(inliers) / (implicit_zeros + inliers.size)
    positive = sf > 0
    ref = positive & (capped > 0)
    cal = np.median(sf[ref] / capped[ref]) if ref.any() else 1.0
    sf[~positive] = np.where(capped > 0, capped, means)[~positive] * cal
    sf[sf <= 0] = np.median(sf[sf > 0])
    return sf / np.exp(np.mean(np.log(sf)))


def sparse_library_size_factors(counts_csr: Any) -> np.ndarray:
    """Compute geometric-mean-normalized per-cell library size factors directly from CSR in O(nnz)."""
    csr = _as_genes_by_cells_csr(counts_csr)
    rows = csr[_valid_csr_rows(csr)]
    peak = np.zeros(csr.shape[1])
    np.maximum.at(peak, rows.indices, rows.data)
    nonzero = rows.data > 0
    cols = rows.indices[nonzero]
    total = np.bincount(cols, weights=rows.data[nonzero] / peak[cols], minlength=peak.size)
    log_lib = np.zeros_like(peak)
    positive = peak > 0
    log_lib[positive] = np.log(peak[positive]) + np.log(total[positive])
    return np.exp(log_lib - log_lib.mean()) if peak.size else peak


def aggregate_pseudobulk(
    counts_csr: Any,
    donor_ids: Any,
    cell_types: Any | None = None,
    min_cells: int = 10,
) -> dict[str, Any]:
    """Aggregate sparse genes-by-cells counts into donor (or donor x cell-type) pseudobulk profiles.

    Supports both `scipy.sparse.csr_matrix` (genes x cells) and `AnnData`-like objects
    (`.X` stored as cells x genes, automatically transposed without densifying). When
    passing an `AnnData`-like object, `donor_ids` and `cell_types` may also be column names
    in `.obs`.
    """
    is_ad = _is_anndata_like(counts_csr)
    ids = counts_csr.obs[donor_ids] if is_ad and isinstance(donor_ids, str) else donor_ids
    donors, donor_codes = factor_ids(ids, "donor_ids")

    if cell_types is not None:
        labels = counts_csr.obs[cell_types] if is_ad and isinstance(cell_types, str) else cell_types
        ctypes_arr, type_codes = factor_ids(labels, "cell_types")
    else:
        ctypes_arr = None

    csr = _as_genes_by_cells_csr(counts_csr)
    G, N = csr.shape
    if len(donor_codes) != N:
        raise ValueError(f"donor_ids length ({len(donor_codes)}) must match number of cells ({N}).")
    if ctypes_arr is not None and len(type_codes) != N:
        raise ValueError(f"cell_types length ({len(type_codes)}) must match number of cells ({N}).")

    # Build deterministic ordered group keys
    key_to_cells: dict[tuple[Any, ...], list[int]] = {}
    for i in range(N):
        key = (donor_codes[i],) if ctypes_arr is None else (donor_codes[i], type_codes[i])
        key_to_cells.setdefault(key, []).append(i)
    sorted_keys = sorted(key_to_cells)
    kept_keys = [k for k in sorted_keys if len(key_to_cells[k]) >= min_cells]
    n_groups = len(kept_keys)

    cell_gid = np.full(N, -1, dtype=np.int32)
    kept_donors = []
    kept_ctypes = [] if ctypes_arr is not None else None
    kept_ncells = np.empty(n_groups, dtype=np.int64)
    group_labels: list[str] = []

    for gid, k in enumerate(kept_keys):
        idxs = key_to_cells[k]
        cell_gid[idxs] = gid
        kept_ncells[gid] = len(idxs)
        kept_donors.append(donors[k[0]])
        if ctypes_arr is not None:
            kept_ctypes.append(ctypes_arr[k[1]])
            group_labels.append(f"{donors[k[0]]}__{ctypes_arr[k[1]]}")
        else:
            group_labels.append(str(donors[k[0]]))

    group_keys = [(id_key(d), id_key(kept_ctypes[i]) if kept_ctypes is not None else None)
                  for i, d in enumerate(kept_donors)]
    if len(set(group_labels)) != n_groups:
        group_labels = [f"{gid}: {label}" for gid, label in enumerate(group_labels)]

    out_counts = np.zeros((G, n_groups), dtype=np.float64)
    if n_groups > 0 and G > 0:
        lib = _load_sparse_lib()
        if lib is not None:
            indptr, indices, data = _csr_c_buffers(csr)
            c_i64_p = ctypes.POINTER(ctypes.c_int64)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            c_f64_p = ctypes.POINTER(ctypes.c_double)
            rc = lib.quickmaffs_pseudobulk_csr_f64(
                indptr.ctypes.data_as(c_i64_p),
                indices.ctypes.data_as(c_i32_p),
                data.ctypes.data_as(c_f64_p),
                int(G),
                int(N),
                cell_gid.ctypes.data_as(c_i32_p),
                int(n_groups),
                out_counts.ctypes.data_as(c_f64_p),
            )
            if rc != 0:
                raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status {rc}")
        else:
            out_counts = _csr_aggregate_cols(csr, cell_gid, n_groups)

    out_counts[~_valid_csr_rows_on_cols(csr, cell_gid >= 0)] = np.nan
    return {
        "counts": out_counts,
        "donor_ids": np.asarray(kept_donors, dtype=donors.dtype),
        "n_cells": kept_ncells,
        "cell_types": np.asarray(kept_ctypes, dtype=ctypes_arr.dtype) if kept_ctypes is not None else None,
        "group_labels": group_labels,
        "group_keys": group_keys,
        "cell_group_idx": cell_gid,
    }


def _bh_adjust_testable(p_vals: np.ndarray, testable: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg adjustment over testable rows only (C-05 zero-row invariance)."""
    p_arr = np.asarray(p_vals, dtype=np.float64)
    t_arr = np.asarray(testable, dtype=bool)
    q_arr = bh_adjust(np.where(t_arr, p_arr, np.nan))
    q_arr[(~t_arr) & np.isfinite(p_arr)] = 1.0
    return q_arr


def _csr_expressed_rows(csr: Any) -> np.ndarray:
    """Return boolean row mask where at least one stored entry is finite and strictly positive."""
    G = int(csr.shape[0])
    has_pos = np.zeros(G, dtype=bool)
    data = np.asarray(csr.data)
    if G == 0 or data.size == 0:
        return has_pos
    pos = np.flatnonzero((data > 0.0) & np.isfinite(data))
    if pos.size > 0:
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        has_pos[np.searchsorted(indptr[1:], pos, side="right")] = True
    return has_pos


def _csr_slice_rows(csr: Any, row_sel: Any) -> Any:
    """Row-slice any CSR (SciPy, `_SimpleCSR`, or non-subscriptable duck-typed CSR)."""
    if hasattr(csr, "__getitem__"):
        return csr[row_sel]
    return _SimpleCSR(csr.data, csr.indices, csr.indptr, csr.shape)[row_sel]


def _check_singlecell_cluster_leverage(
    X_arr: np.ndarray,
    c_arr: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    obs_w: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Compute cluster leverage guard matching `huber_nb.py` and `streaming.py`."""
    X_chk, c_chk, _ = explicit_intercept(X_arr, c_arr.copy())
    const_chk = np.flatnonzero((np.ptp(X_chk, axis=0) == 0.0) & (X_chk[0] != 0.0))
    if const_chk.size:
        ic_chk = int(const_chk[0])
        sh_chk = np.where(np.ptp(X_chk, axis=0) > 0.0, np.min(X_chk, axis=0), 0.0)
        X_chk = X_chk - sh_chk
        c_chk = c_chk - c_chk[ic_chk] * (sh_chk / X_chk[0, ic_chk])
    cs_chk = np.max(np.abs(X_chk), axis=0)
    cs_chk[cs_chk == 0.0] = 1.0
    Q_chk, tf_chk = predictor_basis(X_chk / cs_chk)
    c_q_chk = (c_chk / cs_chk) @ tf_chk
    c_q_scale = float(np.max(np.abs(c_q_chk)))
    if c_q_scale > 0.0 and math.isfinite(c_q_scale):
        c_q_chk = c_q_chk / c_q_scale
    cl_dom_ok, max_eig_cl, _ = _check_cluster_design_leverage(
        Q_chk, c_q_chk, cl_inv, P, obs_w=obs_w
    )
    return cl_dom_ok, max_eig_cl


def _neutralize_unreplicated_csr_fit(fit: dict[str, Any], valid_rows: np.ndarray) -> None:
    """Neutralize all valid rows when design-level cluster dominance fails replication."""
    neu = np.asarray(valid_rows, dtype=bool)
    fit["testable"] = np.zeros_like(neu, dtype=bool)
    fit["lfc_log2"] = np.where(neu, 0.0, fit["lfc_log2"])
    fit["se_log2"] = np.where(neu, 1e6, fit["se_log2"])
    fit["t_stat"] = np.where(neu, 0.0, fit["t_stat"])
    fit["df_eff"] = np.where(neu, 1.0, fit["df_eff"])
    fit["p_raw"] = np.where(neu, 1.0, fit["p_raw"])


def _estimate_csr_working_exchangeable_weights(
    csr_chunks: Iterable[Any],
    X_arr: np.ndarray,
    log_off: np.ndarray,
    c_arr: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    cl_sizes: np.ndarray,
    c_huber: float,
    fast_moments: bool,
    n_threads: int,
) -> tuple[float, np.ndarray | None]:
    """Zero-O(G*N)-RAM working-exchangeable cluster weights w_p = 1/(1+(n_p-1)*rho_hat) over CSR gene chunks."""
    N = int(X_arr.shape[0])
    F = int(X_arr.shape[1])
    if P < 2 or P >= N or (N - P) < 2 or int(np.sum(cl_sizes >= 2)) < 2:
        return 0.0, None
    cl_sizes_f = cl_sizes.astype(np.float64)
    if float(np.max(cl_sizes_f)) <= 1.5 * float(np.min(cl_sizes_f)):
        return 0.0, None
    log_off_c = np.ascontiguousarray(log_off, dtype=np.float64).reshape(N)
    if not np.all(np.isfinite(log_off_c)):
        return 0.0, None

    from ..streaming import (
        _SimpleCSR,
        _build_streaming_design_transform,
        _estimate_working_exchangeable_weights_streaming,
        _finalize_working_exchangeable_weights,
        _load_streaming_sparse_lib,
        _transform_chunk_design,
    )

    x_min = np.min(X_arr, axis=0)
    x_max = np.max(X_arr, axis=0)
    x_anchor = X_arr[0].copy()
    dX = X_arr - x_anchor[None, :]
    dx_sum = np.sum(dX, axis=0)
    dxtx = dX.T @ dX
    cl_i32 = np.ascontiguousarray(cl_inv, dtype=np.int32)
    dx_sum_cl = np.zeros((P, F), dtype=np.float64)
    for p_i in range(P):
        pm = cl_i32 == p_i
        if np.any(pm):
            dx_sum_cl[p_i] = np.sum(dX[pm], axis=0)

    dinfo = _build_streaming_design_transform(
        x_min=x_min,
        x_max=x_max,
        dx_sum=dx_sum,
        dxtx=dxtx,
        x_anchor=x_anchor,
        n_total=N,
        contrast=c_arr,
    )
    if not bool(dinfo["estimable"]):
        return 0.0, None

    X_rot, h_w, h_ols = _transform_chunk_design(X_arr, dinfo)
    X_cl_rot = np.zeros((P, F), dtype=np.float64)
    np.add.at(X_cl_rot, cl_inv, X_rot)
    X_cl_rot /= cl_sizes_f[:, None]
    _, s_c_sc, _ = np.linalg.svd(X_cl_rot, full_matrices=False)
    rank_c_sc = int(np.count_nonzero(s_c_sc > max(X_cl_rot.shape) * np.finfo(float).eps * float(s_c_sc.max(initial=0.0))))
    if P > rank_c_sc:
        from ..huber_nb import _within_cluster_contrast_info_ratio_from_grams

        X_w_rot = X_rot - X_cl_rot[cl_inv]
        c_u_sc = np.asarray(dinfo["c_unit"], dtype=np.float64).reshape(1, -1)
        if _within_cluster_contrast_info_ratio_from_grams(X_rot.T @ X_rot, X_w_rot.T @ X_w_rot, c_u_sc) > 0.05:
            return 0.0, None
    G_rot_cl = np.zeros((P, F, F), dtype=np.float64)
    for p_i in range(P):
        pm = cl_i32 == p_i
        if np.any(pm):
            Xp_rot = X_rot[pm]
            G_rot_cl[p_i] = Xp_rot.T @ Xp_rot
    zeros_grp = np.zeros(N, dtype=np.int32)
    ux_raw = np.unique(X_arr, axis=0) if N <= 4096 else None
    if ux_raw is not None and ux_raw.shape[0] <= 4096:
        ux_rot, _, _ = _transform_chunk_design(ux_raw, dinfo)

        def _pred_step(delta: np.ndarray) -> float:
            return float(np.max(np.abs(ux_rot @ delta)))
    else:
        max_x_norm = float(np.max(np.linalg.norm(X_rot, axis=1)))

        def _pred_step(delta: np.ndarray) -> float:
            return float(np.linalg.norm(delta)) * max_x_norm

    lib = _load_streaming_sparse_lib()
    n_valid_tot = 0
    sum_sw2_tot = 0.0
    sum_tau2_int_tot = 0.0
    sum_tau2_dir_tot = 0.0
    has_ur = False
    has_z_dir = False
    mean_z2_cell = 0.0

    max_g_p = max(1, (16 * 1024 * 1024) // max(P, 1))
    for raw_ch in csr_chunks:
        ch_norm = _as_genes_by_cells_csr(raw_ch)
        cG_full = int(ch_norm.shape[0])
        if cG_full == 0:
            continue
        ch_wrap = (
            ch_norm
            if isinstance(ch_norm, _SimpleCSR)
            else _SimpleCSR(
                np.ascontiguousarray(ch_norm.data, dtype=np.float64),
                np.ascontiguousarray(ch_norm.indices, dtype=np.int32),
                np.ascontiguousarray(ch_norm.indptr, dtype=np.int64),
                (cG_full, N),
            )
        )
        for g0 in range(0, cG_full, max_g_p):
            g1 = min(g0 + max_g_p, cG_full)
            s_blk = ch_wrap if (g0 == 0 and g1 == cG_full) else ch_wrap[g0:g1]
            cG = int(s_blk.shape[0])
            if cG == 0:
                continue
            v_rows = _valid_csr_rows(s_blk)
            indptr_c = np.ascontiguousarray(s_blk.indptr, dtype=np.int64)
            indices_c = np.ascontiguousarray(s_blk.indices, dtype=np.int32)
            data_c = np.ascontiguousarray(s_blk.data, dtype=np.float64)
            cl_has_pos = np.zeros((cG, P), dtype=np.uint8)
            if data_c.size > 0:
                pos_nz = (data_c > 0.0) & np.isfinite(data_c)
                if np.any(pos_nz):
                    row_ids = np.repeat(np.arange(cG, dtype=np.int32), np.diff(indptr_c))
                    cl_has_pos[row_ids[pos_nz], cl_i32[indices_c[pos_nz]]] = 1
            valid_gene_c = v_rows & (np.sum(cl_has_pos, axis=1, dtype=np.int64) >= 2)
            if not np.any(valid_gene_c):
                continue
            s_csr = _SimpleCSR(data_c, indices_c, indptr_c, (cG, N))

            def _iter_one(csr_ref: Any = s_csr):
                yield csr_ref, X_rot, log_off_c, h_w, h_ols, cl_i32, zeros_grp

            nv_c, sw2_c, t2i_c, t2d_c, ur_c, zd_c, mz2_c, _ = _estimate_working_exchangeable_weights_streaming(
                iter_prepared_chunks=_iter_one,
                valid_gene=valid_gene_c,
                G=cG,
                F=F,
                n_total=N,
                P_clusters=P,
                cl_counts=cl_sizes.astype(np.int64),
                dx_sum_cl=dx_sum_cl,
                x_anchor=x_anchor,
                G_rot_cl=G_rot_cl,
                dinfo=dinfo,
                c_huber=c_huber,
                fast_moments=fast_moments,
                n_threads=n_threads,
                lib=lib,
                predictor_step=_pred_step,
                _return_components=True,
            )
            n_valid_tot += int(nv_c)
            sum_sw2_tot += float(sw2_c)
            sum_tau2_int_tot += float(t2i_c)
            sum_tau2_dir_tot += float(t2d_c)
            if nv_c > 0:
                has_ur = bool(ur_c)
                has_z_dir = bool(zd_c)
                mean_z2_cell = float(mz2_c)

    return _finalize_working_exchangeable_weights(
        n_valid=n_valid_tot,
        sum_sw2=sum_sw2_tot,
        sum_tau2_int=sum_tau2_int_tot,
        sum_tau2_dir=sum_tau2_dir_tot,
        has_ur=has_ur,
        has_z_dir=has_z_dir,
        mean_z2_cell=mean_z2_cell,
        cl_sizes_f=cl_sizes_f,
        n_total=N,
    )


def _fit_weighted_csr_via_streaming(
    csr: Any,
    X_arr: np.ndarray,
    log_off: np.ndarray,
    c_arr: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    groups_eff: np.ndarray | None,
    cluster_rho_eff: float,
    w_per_cl_eff: np.ndarray,
    *,
    c_huber: float,
    max_iter: int,
    tol: float,
    eb_small_n_threshold: float,
    eb_mode: str,
    allow_underdispersion: bool,
    n_threads: int,
    fast_moments: bool,
    return_streaming_stats: bool = False,
) -> dict[str, Any]:
    """Fit working-exchangeable cluster-weighted sparse CSR CR2 via native C++17 streaming accumulators."""
    from ..streaming import ChunkedCSRStream, run_streaming_cell_cr2

    csr_norm = _as_genes_by_cells_csr(csr)
    G, N = int(csr_norm.shape[0]), int(csr_norm.shape[1])
    F = int(X_arr.shape[1])
    if groups_eff is not None:
        _, grp_inv = np.unique(groups_eff, return_inverse=True)
        K_grp = int(np.max(grp_inv)) + 1 if N > 0 else 1
    else:
        grp_inv = np.zeros(N, dtype=np.int64)
        K_grp = 1

    if G == 0:
        empty: dict[str, Any] = {
            "beta": np.zeros((0, F), dtype=np.float64),
            "lfc_log2": np.zeros(0, dtype=np.float64),
            "se_log2": np.zeros(0, dtype=np.float64),
            "se_model_log2": np.zeros(0, dtype=np.float64),
            "t_stat": np.zeros(0, dtype=np.float64),
            "df_eff": np.zeros(0, dtype=np.float64),
            "p_raw": np.zeros(0, dtype=np.float64),
            "phi_group": np.zeros((0, K_grp), dtype=np.float64),
            "sample_weights": np.ones(N, dtype=np.float64),
            "testable": np.zeros(0, dtype=bool),
            "converged": np.zeros(0, dtype=bool),
            "n_iter": np.zeros(0, dtype=np.int64),
            "n_clusters": np.array([P], dtype=np.int64),
            "cluster_weights": w_per_cl_eff[cl_inv],
            "cluster_rho": float(cluster_rho_eff),
        }
        if eb_mode == "matrix_eb" and not return_streaming_stats:
            empty["matrix_eb_info"] = None
        if return_streaming_stats:
            empty["var_sand_raw"] = np.zeros(0, dtype=np.float64)
            empty["mean_mu"] = np.zeros(0, dtype=np.float64)
            empty["poisson_var"] = np.zeros(0, dtype=np.float64)
            empty["is_separated"] = np.zeros(0, dtype=bool)
            empty["df_raw"] = np.zeros(0, dtype=np.float64)
            empty["max_cl_lev"] = np.zeros(0, dtype=np.float64)
            empty["score_gram_sum"] = None
            empty["score_gram_diag_norm_sum"] = 0.0
            empty["score_gram_n_genes"] = 0
        return empty

    meta: dict[str, Any] = {
        "donor_ids": cl_inv,
        "X": X_arr,
        "_log_off": log_off,
    }
    if groups_eff is not None:
        meta["_groups"] = grp_inv
        gkey = "_groups"
    else:
        gkey = "pooled"
    use_nat = _load_sparse_lib() is not None
    cell_csz = max(N, 1)

    max_g_blk = max(1, (64 * 1024 * 1024) // max(P * F * F * 8, 1))
    if return_streaming_stats or G <= max_g_blk:
        st = ChunkedCSRStream.from_csr(csr_norm, meta, chunk_cells=cell_csz)
        res_s = run_streaming_cell_cr2(
            st,
            c_arr,
            log_offset_key="_log_off",
            groups_key=gkey,
            c_huber=c_huber,
            max_iter=max_iter,
            tol=tol,
            eb_small_n_threshold=(0.0 if return_streaming_stats else eb_small_n_threshold),
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
            n_threads=n_threads,
            fast_moments=fast_moments,
            use_native=use_nat,
            compute_spa=False,
            compute_el_spa=False,
            compute_exact=False,
            _precomputed_cluster_weights=(cluster_rho_eff, w_per_cl_eff),
            _return_streaming_stats=return_streaming_stats,
            _suppress_sep_warning=True,
        )
        fit_d = dict(res_s["fit"])
        fit_d["sample_weights"] = np.ones(N, dtype=np.float64)
        fit_d["cluster_weights"] = w_per_cl_eff[cl_inv]
        fit_d["cluster_rho"] = float(cluster_rho_eff)
        if return_streaming_stats:
            ss = fit_d.pop("_streaming_stats")
            fit_d["var_sand_raw"] = ss["var_sand_raw"]
            fit_d["mean_mu"] = ss["mean_mu"]
            fit_d["poisson_var"] = ss["poisson_var"]
            fit_d["is_separated"] = ss["is_separated"]
            fit_d["df_raw"] = ss["df_raw"]
            fit_d["max_cl_lev"] = ss["max_cl_lev"]
            fit_d["score_gram_sum"] = ss["score_gram_sum"]
            fit_d["score_gram_diag_norm_sum"] = ss["score_gram_diag_norm_sum"]
            fit_d["score_gram_n_genes"] = ss["score_gram_n_genes"]
        return fit_d

    # Bounded-RAM gene-blocked pass when G * P * F^2 * 8 > 64 MB, followed by single global EB pass
    out_beta = np.zeros((G, F), dtype=np.float64)
    out_lfc = np.zeros(G, dtype=np.float64)
    out_se = np.full(G, 1e6, dtype=np.float64)
    out_se_model = np.full(G, 1e6, dtype=np.float64)
    out_t = np.zeros(G, dtype=np.float64)
    out_df = np.ones(G, dtype=np.float64)
    out_p = np.ones(G, dtype=np.float64)
    out_phi = np.zeros((G, K_grp), dtype=np.float64)
    out_testable = np.zeros(G, dtype=bool)
    out_conv = np.ones(G, dtype=bool)
    out_niter = np.zeros(G, dtype=np.int64)

    var_sand_raw = np.full(G, 1e12, dtype=np.float64)
    mean_mu = np.zeros(G, dtype=np.float64)
    poisson_var = np.zeros(G, dtype=np.float64)
    is_separated = np.zeros(G, dtype=bool)
    df_raw = np.ones(G, dtype=np.float64)
    max_cl_lev = np.zeros(G, dtype=np.float64)
    score_gram_tot = (
        np.zeros((P, P), dtype=np.float64) if (eb_mode == "matrix_eb" and 2 <= P <= 8192) else None
    )
    diag_norm_tot = 0.0
    n_gram_tot = 0

    for g0 in range(0, G, max_g_blk):
        g1 = min(g0 + max_g_blk, G)
        sub_fit = _fit_weighted_csr_via_streaming(
            _csr_slice_rows(csr_norm, slice(g0, g1)),
            X_arr,
            log_off,
            c_arr,
            cl_inv,
            P,
            groups_eff,
            cluster_rho_eff,
            w_per_cl_eff,
            c_huber=c_huber,
            max_iter=max_iter,
            tol=tol,
            eb_small_n_threshold=0.0,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
            n_threads=n_threads,
            fast_moments=fast_moments,
            return_streaming_stats=True,
        )
        out_beta[g0:g1] = sub_fit["beta"]
        out_lfc[g0:g1] = sub_fit["lfc_log2"]
        out_se[g0:g1] = sub_fit["se_log2"]
        out_se_model[g0:g1] = sub_fit["se_model_log2"]
        out_t[g0:g1] = sub_fit["t_stat"]
        out_df[g0:g1] = sub_fit["df_eff"]
        out_p[g0:g1] = sub_fit["p_raw"]
        out_phi[g0:g1] = sub_fit["phi_group"]
        out_testable[g0:g1] = sub_fit["testable"]
        out_conv[g0:g1] = sub_fit["converged"]
        out_niter[g0:g1] = sub_fit["n_iter"]
        var_sand_raw[g0:g1] = sub_fit["var_sand_raw"]
        mean_mu[g0:g1] = sub_fit["mean_mu"]
        poisson_var[g0:g1] = sub_fit["poisson_var"]
        is_separated[g0:g1] = sub_fit["is_separated"]
        df_raw[g0:g1] = sub_fit["df_raw"]
        max_cl_lev[g0:g1] = sub_fit["max_cl_lev"]
        if score_gram_tot is not None and sub_fit["score_gram_sum"] is not None:
            score_gram_tot += sub_fit["score_gram_sum"]
            diag_norm_tot += float(sub_fit["score_gram_diag_norm_sum"])
            n_gram_tot += int(sub_fit["score_gram_n_genes"])

    matrix_eb_info = _apply_global_eb_singlecell(
        out_lfc=out_lfc,
        out_se=out_se,
        out_se_model=out_se_model,
        out_t=out_t,
        out_df=out_df,
        out_p=out_p,
        out_phi=out_phi,
        out_testable=out_testable,
        var_sand_raw=var_sand_raw,
        mean_mu=mean_mu,
        poisson_var=poisson_var,
        is_separated=is_separated,
        df_raw=df_raw,
        X_arr=X_arr,
        c_arr=c_arr,
        grp_inv=grp_inv,
        K_grp=K_grp,
        n_clusters=P,
        has_clusters=True,
        eb_small_n_threshold=eb_small_n_threshold,
        eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion,
        score_gram_sum=score_gram_tot,
        score_gram_diag_norm_sum=diag_norm_tot,
        score_gram_n_genes=n_gram_tot,
        max_cluster_leverage=max_cl_lev,
    )
    fit_out: dict[str, Any] = {
        "beta": out_beta,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "phi_group": out_phi,
        "sample_weights": np.ones(N, dtype=np.float64),
        "testable": out_testable,
        "converged": out_conv,
        "n_iter": out_niter,
        "n_clusters": np.array([P], dtype=np.int64),
        "cluster_weights": w_per_cl_eff[cl_inv],
        "cluster_rho": float(cluster_rho_eff),
    }
    if eb_mode == "matrix_eb":
        fit_out["matrix_eb_info"] = matrix_eb_info
    return fit_out


def _apply_global_eb_singlecell(
    *,
    out_lfc: np.ndarray,
    out_se: np.ndarray,
    out_se_model: np.ndarray,
    out_t: np.ndarray,
    out_df: np.ndarray,
    out_p: np.ndarray,
    out_phi: np.ndarray,
    out_testable: np.ndarray,
    var_sand_raw: np.ndarray,
    mean_mu: np.ndarray,
    poisson_var: np.ndarray,
    is_separated: np.ndarray,
    df_raw: np.ndarray,
    X_arr: np.ndarray,
    c_arr: np.ndarray,
    grp_inv: np.ndarray,
    K_grp: int,
    n_clusters: int,
    has_clusters: bool,
    eb_small_n_threshold: float,
    eb_mode: str,
    allow_underdispersion: bool,
    score_gram_sum: np.ndarray | None = None,
    score_gram_diag_norm_sum: float = 0.0,
    score_gram_n_genes: int = 0,
    obs_weights: np.ndarray | None = None,
    max_cluster_leverage: float | np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Apply exact global EB moderation ('matrix_eb', 'upward_safe', or 'two_sided') + Poisson floor.

    All variance floors, EB ratios, and test statistics are formed in unit-contrast coordinates
    so rescaling ``c -> alpha * c`` leaves ``t_stat`` and ``p_raw`` strictly invariant.
    """
    from ..multicontrast import (
        _smyth_eb_parameters_pure,
        _student_t_two_sided_p,
        _trigamma_np,
        matrix_eb_cr2,
    )

    G = out_lfc.shape[0]
    ln2 = math.log(2.0)
    inv_ln2 = 1.0 / ln2

    c_scale = float(np.max(np.abs(c_arr))) if c_arr.size else 1.0
    if not (math.isfinite(c_scale) and c_scale > 0.0):
        c_scale = 1.0
    inv_c = 1.0 / c_scale
    inv_c2 = inv_c * inv_c
    c2_scale = c_scale * c_scale

    eb_apply = (
        out_testable
        & (~is_separated)
        & np.isfinite(var_sand_raw)
        & np.isfinite(out_se_model)
        & np.isfinite(df_raw)
    )
    n_apply = int(np.sum(eb_apply))
    med_df = float(np.median(df_raw[eb_apply])) if n_apply > 0 else 1.0

    # Unit-contrast coordinates for scale-invariant moderation and flooring
    lfc_u = out_lfc * inv_c
    var_sand_u = var_sand_raw * inv_c2
    model_var_u = ((out_se_model * inv_c) * ln2) ** 2
    pvar_u = poisson_var * inv_c2
    var_final_u = var_sand_u.copy()
    df_post = df_raw.copy()
    matrix_eb_info: dict[str, Any] | None = None
    eb_ran = False

    small_arm, large_arm, arm_eff = _compute_active_arm_supports_np(
        X_arr, c_arr, grp_inv, K_grp, obs_weights=obs_weights
    )
    asymmetric = (small_arm <= 3.000001) and (large_arm > (1.5 + 1e-9) * small_arm)
    typ_shape = small_arm / 0.1
    gene_shape = np.full(G, np.inf, dtype=np.float64)
    for kk in range(K_grp):
        if np.isfinite(arm_eff[kk]):
            gene_shape = np.minimum(gene_shape, float(arm_eff[kk]) / np.maximum(out_phi[:, kk], 1e-4))
    gene_shape = np.where(np.isfinite(gene_shape), gene_shape, small_arm / 0.1)

    if eb_small_n_threshold > 0.0 and n_apply > 1 and med_df < float(eb_small_n_threshold):
        ratio_raw = var_sand_u / np.maximum(model_var_u, 1e-18)
        ratio_sm = np.clip(ratio_raw, 1e-4, 1e4) if has_clusters else ratio_raw

        eb_fit = eb_apply.copy()
        if n_apply > 20:
            clean = eb_apply & (ratio_sm > 1e-3) & (ratio_sm < 1e3)
            if int(np.sum(clean)) >= 2:
                eb_fit = clean
        n_fit = int(np.sum(eb_fit))

        if n_fit > 1:
            eb_ran = True
            typ_shape = float("inf")
            for kk in range(K_grp):
                med_phi_k = float(np.median(out_phi[eb_fit, kk]))
                if np.isfinite(arm_eff[kk]):
                    typ_shape = min(typ_shape, float(arm_eff[kk]) / max(med_phi_k, 1e-4))
            if not np.isfinite(typ_shape):
                typ_shape = small_arm / 0.1

            if eb_mode == "matrix_eb":
                sg_kw: dict[str, Any] = {}
                if score_gram_sum is not None:
                    if int(score_gram_n_genes) > 0:
                        ng = float(score_gram_n_genes)
                        sg_kw["score_gram"] = score_gram_sum / ng
                        sg_kw["score_gram_diag_norm"] = float(score_gram_diag_norm_sum) / ng
                    else:
                        # All genes had zero/degenerate scores -> pass explicit zero Gram (g_eff_star=1, nu_max=0)
                        sg_kw["score_gram"] = np.zeros_like(score_gram_sum, dtype=np.float64)
                meb = matrix_eb_cr2(
                    var_sand_u,
                    model_var_u,
                    df_raw,
                    mean_abundance=mean_mu,
                    eb_mask=eb_apply,
                    n_clusters=int(n_clusters) if has_clusters else None,
                    max_cluster_leverage=(max_cluster_leverage if has_clusters else None),
                    **sg_kw,
                )
                V_eb_u = np.asarray(meb["V_post"], dtype=np.float64)
                var_final_u[eb_apply] = V_eb_u[eb_apply]
                df_post[eb_apply] = np.asarray(meb["eta_post"], dtype=np.float64)[eb_apply]
                matrix_eb_info = {
                    "V_eb": V_eb_u * c2_scale,
                    "nu0_raw": float(meb["nu0_raw"]),
                    "nu_max": float(meb["nu_max"]),
                    "nu0_eff": float(meb["nu0_eff"]),
                    "g_eff": float(meb["g_eff"]),
                    "g_eff_star": float(meb["g_eff_star"]),
                    "pr_ratio": float(meb["pr_ratio"]),
                    "nu0_gene": meb["nu0_gene"],
                    "omega0": meb["omega0"],
                }
            else:
                eb_d0, eb_prior_ratio, _ = _smyth_eb_parameters_pure(ratio_sm[eb_fit], df_raw[eb_fit])
                prior_ratio = np.full(G, eb_prior_ratio, dtype=np.float64)

                if has_clusters:
                    abund_fit = np.sort(mean_mu[eb_fit])
                    bins = max(1, min(10, n_fit // 50))
                    if bins > 1:
                        edges = np.empty(bins - 1, dtype=np.float64)
                        for j in range(1, bins):
                            pos = float(j) * float(n_fit - 1) / float(bins)
                            lo = int(pos)
                            edges[j - 1] = abund_fit[lo] + (pos - lo) * (abund_fit[lo + 1] - abund_fit[lo])
                        strata_bin = np.searchsorted(edges, mean_mu, side="left")
                        for j in range(bins):
                            train_j = eb_fit & (strata_bin == j)
                            if int(np.sum(train_j)) >= 2:
                                _, r_j, _ = _smyth_eb_parameters_pure(ratio_sm[train_j], df_raw[train_j])
                                prior_ratio[strata_bin == j] = r_j

                if eb_mode == "two_sided":
                    prior_df = min(eb_d0, 50.0)
                    post = (df_raw * var_sand_u + prior_df * prior_ratio * model_var_u) / (df_raw + prior_df)
                    var_final_u[eb_apply] = post[eb_apply]
                    df_post[eb_apply] = df_raw[eb_apply] + prior_df
                elif has_clusters:
                    prior_df = min(eb_d0, 50.0, typ_shape)
                    weight = np.minimum(df_raw, prior_df)
                    post = (df_raw * var_sand_u + weight * prior_ratio * model_var_u) / (df_raw + weight)
                    var_final_u[eb_apply] = np.maximum(var_sand_u[eb_apply], post[eb_apply])
                else:
                    # Exact singleton HC2 upward_safe posterior variance & df update (matches quickmaffs_sparse.cpp:6880)
                    prior_df = min(eb_d0, 50.0, 4.0 + 3.0 * typ_shape)
                    limited = (small_arm <= 3.000001) | (df_raw < small_arm - 1.0 - 1e-6)
                    cap = np.minimum(prior_df, 4.0 + 3.0 * gene_shape)
                    weight = np.where(limited, np.minimum(1.0, cap), cap)
                    post = (df_raw * var_sand_u + weight * prior_ratio * model_var_u) / (df_raw + weight)
                    var_final_u[eb_apply] = np.maximum(var_sand_u[eb_apply], post[eb_apply])
                    effective = np.where(
                        post >= var_sand_u,
                        weight,
                        np.minimum(weight, df_raw * post / np.maximum(var_sand_u, 1e-18)),
                    )
                    shape_eff = np.minimum(gene_shape, typ_shape)
                    df_add = np.minimum(effective, 4.0 + 3.0 * shape_eff)
                    df_post[eb_apply] = df_raw[eb_apply] + df_add[eb_apply]
                    if asymmetric:
                        df_post[eb_apply] = np.minimum(df_post[eb_apply], np.maximum(df_raw[eb_apply], small_arm))

    if np.any(eb_apply):
        pvar_floor_u = (0.05 if allow_underdispersion else 1.0) * pvar_u
        var_final_u[eb_apply] = np.maximum(var_final_u[eb_apply], pvar_floor_u[eb_apply])
        if not has_clusters and not (eb_mode == "two_sided" and eb_ran):
            ref_20 = 20.0 * float(_trigamma_np(20.0))
            use_kurtosis_bound = eb_ran or (n_apply > 1 and med_df >= 20.0)
            if use_kurtosis_bound:
                shape = np.maximum(np.minimum(gene_shape, typ_shape) if eb_ran else gene_shape, 0.25)
                small = eb_apply & (shape < 20.0)
                if np.any(small):
                    k = shape[small]
                    var_final_u[small] *= np.maximum(1.0, k * np.asarray(_trigamma_np(k), dtype=np.float64) / ref_20)
                    df_post[small] = np.minimum(df_post[small], np.maximum(1.0, 4.0 + 3.0 * k))
            else:
                cv2 = np.zeros(G, dtype=np.float64)
                mu_safe = np.maximum(mean_mu, 1e-4)
                for k_idx in range(K_grp):
                    if np.isfinite(arm_eff[k_idx]) and arm_eff[k_idx] > 0.0:
                        w_k = small_arm / float(arm_eff[k_idx])
                        cv2 = np.maximum(cv2, w_k * (1.0 / mu_safe + out_phi[:, k_idx]))
                shape = np.maximum(max(small_arm - 1.0, 1.0) / np.maximum(cv2, 1e-4), 0.25)
                small = eb_apply & (shape < 20.0)
                if np.any(small):
                    k = shape[small]
                    var_final_u[small] *= np.maximum(1.0, k * np.asarray(_trigamma_np(k), dtype=np.float64) / ref_20)
                    df_post[small] = np.minimum(df_post[small], np.maximum(1.0, k))
        se_unit = np.sqrt(np.maximum(var_final_u[eb_apply], 1e-18)) * inv_ln2
        out_df[eb_apply] = df_post[eb_apply]
        out_t[eb_apply] = lfc_u[eb_apply] / np.maximum(se_unit, 1e-12)
        out_se[eb_apply] = se_unit * c_scale
        out_p[eb_apply] = _student_t_two_sided_p(out_t[eb_apply], out_df[eb_apply])

    return matrix_eb_info


def fit_huber_nb_csr_native(
    counts_csr: Any,
    X: np.ndarray,
    log_offset: np.ndarray,
    contrast: np.ndarray,
    groups: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_sample_weights: bool = False,
    max_iter: int = 50,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    n_threads: int = 0,
    fast_moments: bool = True,
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
    return_streaming_stats: bool = False,
    return_score_gram: bool = False,
    _max_cluster_leverage: float | np.ndarray | None = None,
    obs_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Zero-copy call into `libquickmaffs_sparse.so` for sparse CSR Huberized NB-GLM + CR2/HC3."""
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(f"eb_mode must be 'upward_safe', 'two_sided', or 'matrix_eb', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    eb_two_sided = 1 if eb_mode == "two_sided" else 0
    allow_ud = 1 if allow_underdispersion else 0
    want_v6 = (eb_mode == "matrix_eb") or bool(return_streaming_stats)
    lib = _load_sparse_lib()
    if lib is None:
        raise RuntimeError(
            "libquickmaffs_sparse.so not found; build native/quickmaffs_sparse.cpp first."
        )

    csr = _as_genes_by_cells_csr(counts_csr)
    indptr, indices, data = _csr_c_buffers(csr)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    if X_c.ndim != 2:
        raise ValueError(f"X must be a 2D array of shape (N, F), got shape {X_c.shape}.")
    off_c = np.ascontiguousarray(log_offset, dtype=np.float64)
    c_c = np.ascontiguousarray(contrast, dtype=np.float64).reshape(-1)

    G, N = csr.shape
    F = X_c.shape[1]
    if N < 1 or F < 1:
        raise ValueError(f"fit_huber_nb_csr_native requires N >= 1 and F >= 1, got N={N}, F={F}.")
    if X_c.shape != (N, F):
        raise ValueError(f"X shape {X_c.shape} incompatible with N={N} cells.")
    if off_c.shape not in ((N,), (G, N)):
        raise ValueError(f"log_offset length {off_c.shape} incompatible with N={N} cells.")
    if c_c.shape != (F,):
        raise ValueError(f"contrast length {c_c.shape} incompatible with F={F} covariates.")

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    if groups is not None:
        grp_raw = _validate_unit_ids(groups, "groups")
        if grp_raw.ndim != 1 or grp_raw.shape[0] != N:
            raise ValueError(f"groups must be a 1D array of length N={N}, got shape {grp_raw.shape}.")
        _, grp_inv = np.unique(grp_raw, return_inverse=True)
        grp_c = np.ascontiguousarray(grp_raw, dtype=np.int32)
        k_groups = int(np.max(grp_inv)) + 1 if N > 0 else 1
        grp_ptr = grp_c.ctypes.data_as(c_i32_p)
    else:
        grp_c = None
        grp_inv = np.zeros(N, dtype=np.int64)
        k_groups = 1
        grp_ptr = c_i32_p()

    if clusters is not None:
        cl_raw = _validate_unit_ids(clusters, "clusters")
        if cl_raw.ndim != 1 or cl_raw.shape[0] != N:
            raise ValueError(f"clusters must be a 1D array of length N={N}, got shape {cl_raw.shape}.")
        cl_c = np.ascontiguousarray(cl_raw, dtype=np.int32)
        n_clusters = int(len(np.unique(cl_c))) if N > 0 else 0
        if n_clusters < 2:
            raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")
        cl_ptr = cl_c.ctypes.data_as(c_i32_p)
    else:
        cl_c = None
        n_clusters = N
        cl_ptr = c_i32_p()

    if obs_weights is not None:
        obs_w_c = np.ascontiguousarray(np.asarray(obs_weights, dtype=np.float64).reshape(-1))
        if obs_w_c.shape != (N,):
            raise ValueError(f"obs_weights must have shape ({N},), got {obs_w_c.shape}.")
        if not np.all(np.isfinite(obs_w_c)) or np.any(obs_w_c < 0.0):
            raise ValueError("obs_weights must contain only finite non-negative values.")
        obs_w_ptr = obs_w_c.ctypes.data_as(c_f64_p)
    else:
        obs_w_c = None
        obs_w_ptr = c_f64_p()

    has_clusters = (clusters is not None) and (n_clusters < N)
    p_gram = n_clusters if has_clusters else N

    # Exact compaction of finite all-zero rows guarantees bit-for-bit C-05 invariance
    # (even under OpenMP scheduling) and skips redundant C++ work on sparse count panels.
    if G > 0:
        off_fin_row = (
            np.full(G, bool(np.all(np.isfinite(off_c))), dtype=bool)
            if off_c.ndim == 1
            else np.all(np.isfinite(off_c), axis=1)
        )
        row_nnz = np.diff(indptr)
        if data.size > 0:
            nz_or_bad = (data != 0.0) | (~np.isfinite(data))
            if np.any(nz_or_bad):
                row_ids_z = np.repeat(np.arange(G, dtype=np.int64), row_nnz)
                has_nz_or_bad = np.zeros(G, dtype=bool)
                has_nz_or_bad[row_ids_z[nz_or_bad]] = True
                finite_zero = off_fin_row & (~has_nz_or_bad)
            else:
                finite_zero = off_fin_row.copy()
        else:
            finite_zero = off_fin_row.copy()
        n_fzero = int(np.sum(finite_zero))
        if 0 < n_fzero < G:
            keep_g = np.flatnonzero(~finite_zero)
            off_sub = off_c if off_c.ndim == 1 else np.ascontiguousarray(off_c[keep_g])
            lev_sub = _max_cluster_leverage
            if isinstance(_max_cluster_leverage, np.ndarray) and _max_cluster_leverage.ndim == 1:
                lev_sub = _max_cluster_leverage[keep_g]
            sub = fit_huber_nb_csr_native(
                counts_csr=_SimpleCSR(data, indices, indptr, (G, N))[keep_g],
                X=X_c,
                log_offset=off_sub,
                contrast=c_c,
                groups=groups,
                clusters=clusters,
                c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                n_threads=n_threads,
                fast_moments=fast_moments,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                return_streaming_stats=return_streaming_stats,
                return_score_gram=return_score_gram,
                _max_cluster_leverage=lev_sub,
                obs_weights=obs_w_c,
            )
            beta_f = np.zeros((G, F), dtype=np.float64)
            beta_f[keep_g] = sub["beta"]
            out_full: dict[str, Any] = {"beta": beta_f}
            for key_z, fill_v in (
                ("lfc_log2", 0.0),
                ("se_log2", 1e6),
                ("se_model_log2", 1e6),
                ("t_stat", 0.0),
                ("df_eff", 1.0),
                ("p_raw", 1.0),
            ):
                arr_f = np.full(G, fill_v, dtype=np.float64)
                arr_f[keep_g] = sub[key_z]
                out_full[key_z] = arr_f
            phi_f = np.full((G, k_groups), 0.1, dtype=np.float64)
            phi_f[keep_g] = sub["phi_group"]
            out_full["phi_group"] = phi_f
            out_full["sample_weights"] = sub["sample_weights"]
            test_f = np.zeros(G, dtype=bool)
            test_f[keep_g] = sub["testable"]
            out_full["testable"] = test_f
            conv_f = np.ones(G, dtype=bool)
            conv_f[keep_g] = sub["converged"]
            out_full["converged"] = conv_f
            niter_f = np.zeros(G, dtype=np.int64)
            niter_f[keep_g] = sub["n_iter"]
            out_full["n_iter"] = niter_f
            out_full["n_clusters"] = sub["n_clusters"]
            if eb_mode == "matrix_eb" and not return_streaming_stats:
                meb_s = sub.get("matrix_eb_info")
                if meb_s is None:
                    out_full["matrix_eb_info"] = None
                else:
                    meb_f = dict(meb_s)
                    if meb_s.get("V_eb") is not None:
                        veb_f = np.zeros(G, dtype=np.float64)
                        veb_f[keep_g] = meb_s["V_eb"]
                        meb_f["V_eb"] = veb_f
                    if meb_s.get("nu0_gene") is not None:
                        ng_f = np.zeros(G, dtype=np.float64)
                        ng_f[keep_g] = meb_s["nu0_gene"]
                        meb_f["nu0_gene"] = ng_f
                    if meb_s.get("omega0") is not None:
                        om_s = np.asarray(meb_s["omega0"], dtype=np.float64)
                        om_f = np.ones((G,) + om_s.shape[1:], dtype=np.float64)
                        om_f[keep_g] = om_s
                        meb_f["omega0"] = om_f
                    out_full["matrix_eb_info"] = meb_f
            if return_streaming_stats:
                for key_s, fill_s in (
                    ("var_sand_raw", 1e12),
                    ("mean_mu", 0.0),
                    ("poisson_var", 0.0),
                    ("df_raw", 1.0),
                ):
                    arr_s = np.full(G, fill_s, dtype=np.float64)
                    arr_s[keep_g] = sub[key_s]
                    out_full[key_s] = arr_s
                sep_f = np.zeros(G, dtype=bool)
                sep_f[keep_g] = sub["is_separated"]
                out_full["is_separated"] = sep_f
                out_full["score_gram_sum"] = sub["score_gram_sum"]
                out_full["score_gram_diag_norm_sum"] = sub["score_gram_diag_norm_sum"]
                out_full["score_gram_n_genes"] = sub["score_gram_n_genes"]
                if "max_cl_lev" in sub and sub["max_cl_lev"] is not None:
                    mcl_f = np.zeros(G, dtype=np.float64)
                    mcl_f[keep_g] = sub["max_cl_lev"]
                    out_full["max_cl_lev"] = mcl_f
            return out_full

    out_beta = np.zeros((G, F), dtype=np.float64)
    out_lfc = np.zeros(G, dtype=np.float64)
    out_se = np.full(G, 1e6, dtype=np.float64)
    out_se_model = np.full(G, 1e6, dtype=np.float64)
    out_t = np.zeros(G, dtype=np.float64)
    out_df = np.ones(G, dtype=np.float64)
    out_p = np.ones(G, dtype=np.float64)
    out_phi_group = np.zeros((G, k_groups), dtype=np.float64)
    out_sw = np.ones(N, dtype=np.float64)
    out_conv = np.ones(G, dtype=np.uint8)
    out_niter = np.zeros(G, dtype=np.int32)
    out_testable = np.empty(G, dtype=np.uint8)

    out_var_sand_raw: np.ndarray | None = None
    out_mean_mu: np.ndarray | None = None
    out_poisson_var: np.ndarray | None = None
    out_is_separated: np.ndarray | None = None
    out_df_raw: np.ndarray | None = None
    out_max_cl_lev: np.ndarray | None = None
    out_score_gram: np.ndarray | None = None
    out_diag_norm_c = ctypes.c_double(0.0)
    out_n_gram_c = ctypes.c_int64(0)

    eb_thresh_cpp = 0.0 if want_v6 else float(eb_small_n_threshold)
    if obs_w_c is not None:
        if not hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v7"):
            raise RuntimeError(
                "libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v7 required for obs_weights; rebuild native/."
            )
        fit = lib.quickmaffs_fit_huber_nb_csr_f64_v7
        if want_v6:
            out_var_sand_raw = np.full(G, 1e12, dtype=np.float64)
            out_mean_mu = np.zeros(G, dtype=np.float64)
            out_poisson_var = np.zeros(G, dtype=np.float64)
            out_is_separated = np.zeros(G, dtype=np.uint8)
            out_df_raw = np.ones(G, dtype=np.float64)
            out_max_cl_lev = np.zeros(G, dtype=np.float64)
            alloc_gram = (eb_mode == "matrix_eb" or bool(return_score_gram)) and (2 <= p_gram <= 8192)
            if alloc_gram:
                out_score_gram = np.zeros((p_gram, p_gram), dtype=np.float64)
                sg_ptr = out_score_gram.ctypes.data_as(c_f64_p)
                sg_dim = int(p_gram)
            else:
                sg_ptr = c_f64_p()
                sg_dim = 0
            extra = (
                1 if off_c.ndim == 2 else 0,
                int(eb_two_sided),
                int(allow_ud),
                out_var_sand_raw.ctypes.data_as(c_f64_p),
                out_mean_mu.ctypes.data_as(c_f64_p),
                out_poisson_var.ctypes.data_as(c_f64_p),
                out_is_separated.ctypes.data_as(c_u8_p),
                out_df_raw.ctypes.data_as(c_f64_p),
                sg_ptr,
                sg_dim,
                ctypes.byref(out_diag_norm_c),
                ctypes.byref(out_n_gram_c),
                obs_w_ptr,
                out_max_cl_lev.ctypes.data_as(c_f64_p),
            )
        else:
            extra = (
                1 if off_c.ndim == 2 else 0,
                int(eb_two_sided),
                int(allow_ud),
                c_f64_p(),
                c_f64_p(),
                c_f64_p(),
                c_u8_p(),
                c_f64_p(),
                c_f64_p(),
                0,
                c_f64_p(),
                c_i64_p(),
                obs_w_ptr,
                c_f64_p(),
            )
    elif want_v6:
        if not hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v6"):
            raise RuntimeError(
                "libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v6 required for matrix_eb / streaming stats."
            )
        out_var_sand_raw = np.full(G, 1e12, dtype=np.float64)
        out_mean_mu = np.zeros(G, dtype=np.float64)
        out_poisson_var = np.zeros(G, dtype=np.float64)
        out_is_separated = np.zeros(G, dtype=np.uint8)
        out_df_raw = np.ones(G, dtype=np.float64)
        alloc_gram = (eb_mode == "matrix_eb" or bool(return_score_gram)) and (2 <= p_gram <= 8192)
        if alloc_gram:
            out_score_gram = np.zeros((p_gram, p_gram), dtype=np.float64)
            sg_ptr = out_score_gram.ctypes.data_as(c_f64_p)
            sg_dim = int(p_gram)
        else:
            sg_ptr = c_f64_p()
            sg_dim = 0
        fit = lib.quickmaffs_fit_huber_nb_csr_f64_v6
        extra = (
            1 if off_c.ndim == 2 else 0,
            int(eb_two_sided),
            int(allow_ud),
            out_var_sand_raw.ctypes.data_as(c_f64_p),
            out_mean_mu.ctypes.data_as(c_f64_p),
            out_poisson_var.ctypes.data_as(c_f64_p),
            out_is_separated.ctypes.data_as(c_u8_p),
            out_df_raw.ctypes.data_as(c_f64_p),
            sg_ptr,
            sg_dim,
            ctypes.byref(out_diag_norm_c),
            ctypes.byref(out_n_gram_c),
        )
    elif hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v5"):
        fit = lib.quickmaffs_fit_huber_nb_csr_f64_v5
        extra = (1 if off_c.ndim == 2 else 0, int(eb_two_sided), int(allow_ud))
    elif hasattr(lib, "quickmaffs_fit_huber_nb_csr_f64_v4"):
        if allow_ud:
            raise RuntimeError("libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v5 required for allow_underdispersion=True.")
        fit = lib.quickmaffs_fit_huber_nb_csr_f64_v4
        extra = (1 if off_c.ndim == 2 else 0, int(eb_two_sided))
    elif off_c.ndim == 2:
        if allow_ud:
            raise RuntimeError("libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v5 required for allow_underdispersion=True.")
        if eb_two_sided and eb_small_n_threshold > 0.0:
            raise RuntimeError("libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v4 required for eb_mode='two_sided'.")
        fit = lib.quickmaffs_fit_huber_nb_csr_f64_v3
        extra = (1,)
    else:
        if allow_ud:
            raise RuntimeError("libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v5 required for allow_underdispersion=True.")
        if eb_two_sided and eb_small_n_threshold > 0.0:
            raise RuntimeError("libquickmaffs_sparse lacks quickmaffs_fit_huber_nb_csr_f64_v4 required for eb_mode='two_sided'.")
        fit = lib.quickmaffs_fit_huber_nb_csr_f64_v2
        extra = ()
    rc = fit(
        indptr.ctypes.data_as(c_i64_p),
        indices.ctypes.data_as(c_i32_p),
        data.ctypes.data_as(c_f64_p),
        X_c.ctypes.data_as(c_f64_p),
        off_c.ctypes.data_as(c_f64_p),
        c_c.ctypes.data_as(c_f64_p),
        grp_ptr,
        cl_ptr,
        int(G),
        int(N),
        int(F),
        float(c_huber),
        1 if use_sample_weights else 0,
        int(max_iter),
        float(tol),
        eb_thresh_cpp,
        int(n_threads),
        1 if fast_moments else 0,
        out_beta.ctypes.data_as(c_f64_p),
        out_lfc.ctypes.data_as(c_f64_p),
        out_se.ctypes.data_as(c_f64_p),
        out_se_model.ctypes.data_as(c_f64_p),
        out_t.ctypes.data_as(c_f64_p),
        out_df.ctypes.data_as(c_f64_p),
        out_p.ctypes.data_as(c_f64_p),
        out_phi_group.ctypes.data_as(c_f64_p),
        int(k_groups),
        out_sw.ctypes.data_as(c_f64_p),
        out_conv.ctypes.data_as(c_u8_p),
        out_niter.ctypes.data_as(c_i32_p),
        out_testable.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        *extra,
    )
    if rc == -2:
        raise ValueError("clusters must contain at least 2 unique clusters (got P < 2).")
    if rc != 0:
        raise RuntimeError(f"quickmaffs_fit_huber_nb_csr_f64 failed with status {rc}")

    testable_b = out_testable.astype(bool)
    matrix_eb_info: dict[str, Any] | None = None
    if eb_mode == "matrix_eb" and not return_streaming_stats:
        assert (
            out_var_sand_raw is not None
            and out_mean_mu is not None
            and out_poisson_var is not None
            and out_is_separated is not None
            and out_df_raw is not None
        )
        matrix_eb_info = _apply_global_eb_singlecell(
            out_lfc=out_lfc,
            out_se=out_se,
            out_se_model=out_se_model,
            out_t=out_t,
            out_df=out_df,
            out_p=out_p,
            out_phi=out_phi_group,
            out_testable=testable_b,
            var_sand_raw=out_var_sand_raw,
            mean_mu=out_mean_mu,
            poisson_var=out_poisson_var,
            is_separated=out_is_separated.astype(bool),
            df_raw=out_df_raw,
            X_arr=X_c,
            c_arr=c_c,
            grp_inv=grp_inv,
            K_grp=k_groups,
            n_clusters=n_clusters,
            has_clusters=has_clusters,
            eb_small_n_threshold=eb_small_n_threshold,
            eb_mode="matrix_eb",
            allow_underdispersion=bool(allow_underdispersion),
            score_gram_sum=out_score_gram,
            score_gram_diag_norm_sum=float(out_diag_norm_c.value),
            score_gram_n_genes=int(out_n_gram_c.value),
            max_cluster_leverage=(
                (out_max_cl_lev if out_max_cl_lev is not None else _max_cluster_leverage)
                if has_clusters
                else None
            ),
        )

    res_dict: dict[str, Any] = {
        "beta": out_beta,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "phi_group": out_phi_group,
        "sample_weights": out_sw,
        "testable": testable_b,
        "converged": out_conv.astype(bool),
        "n_iter": out_niter.astype(np.int64),
        "n_clusters": np.array([n_clusters], dtype=np.int64),
    }
    if eb_mode == "matrix_eb" and not return_streaming_stats:
        res_dict["matrix_eb_info"] = matrix_eb_info
    if return_streaming_stats:
        assert (
            out_var_sand_raw is not None
            and out_mean_mu is not None
            and out_poisson_var is not None
            and out_is_separated is not None
            and out_df_raw is not None
        )
        res_dict["var_sand_raw"] = out_var_sand_raw
        res_dict["mean_mu"] = out_mean_mu
        res_dict["poisson_var"] = out_poisson_var
        res_dict["is_separated"] = out_is_separated.astype(bool)
        res_dict["df_raw"] = out_df_raw
        res_dict["score_gram_sum"] = out_score_gram
        res_dict["score_gram_diag_norm_sum"] = float(out_diag_norm_c.value)
        res_dict["score_gram_n_genes"] = int(out_n_gram_c.value)
        if out_max_cl_lev is not None:
            res_dict["max_cl_lev"] = out_max_cl_lev
    return res_dict


def _equilibrate_contrast(X, contrast, center=False):
    if center:
        X, contrast, _ = explicit_intercept(X, contrast)
        lo, hi = X.min(axis=0), X.max(axis=0)
        intercept = np.flatnonzero((lo == hi) & (lo != 0))
        if intercept.size:
            k = intercept[0]
            shift = np.where(lo != hi, 0.5 * lo + 0.5 * hi, 0.)
            contrast = contrast - contrast[k] * (shift / lo[k])
            X = X - shift
    scale = np.max(np.abs(X), axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    c = contrast / scale
    return X / scale, c / (np.max(abs(c)) or 1.0)


def _prediction_direction(X, contrast):
    design, dual = _equilibrate_contrast(X, contrast, center=True)
    return np.linalg.lstsq(design.T, dual, rcond=None)[0]


def _select_singlecell_mode(
    X: np.ndarray,
    contrast: np.ndarray,
    clusters: np.ndarray,
    min_donors_per_arm: int = 6,
) -> str:
    """Decide between 'pseudobulk' and 'cell_csr' in mode='auto'.

    Selects 'pseudobulk' ONLY when:
      1. Every covariate in X is constant within each donor cluster (purely between-donor design), AND
      2. The minimum-norm solution of X.T @ u = contrast has discrete donor loadings
         and each sign has at least `min_donors_per_arm` effective donors.
    Selects 'cell_csr' for within-donor cell-state contrasts (e.g. malignant vs TME inside
    the same patient), continuous cell-level covariates, or small donor counts (< 6 per arm).
    """
    uniq_cl, inv_cl = factor_ids(clusters, "clusters")
    P = len(uniq_cl)
    if P < 2 * min_donors_per_arm:
        return "cell_csr"

    direction = _prediction_direction(X, contrast)
    tolerance = 1e-9 * np.ptp(direction)
    donor_contrast_vals = np.empty(P, dtype=np.float64)
    for p_idx in range(P):
        mask = inv_cl == p_idx
        # Aggregation must also preserve the fitted nuisance design.
        if np.any(X[mask] != X[mask][0]):
            return "cell_csr"
        values = direction[mask]
        if np.ptp(values) > tolerance:
            return "cell_csr"
        donor_contrast_vals[p_idx] = values.mean()

    # Restrict automatic aggregation to discrete comparisons.
    span = np.ptp(donor_contrast_vals)
    if span == 0:
        return "cell_csr"
    rounded = np.round((donor_contrast_vals - donor_contrast_vals.min()) / span, decimals=6)
    if not 2 <= np.unique(rounded).size <= 6:
        return "cell_csr"
    # Distinct loadings can reflect nuisance adjustment within a comparison
    # arm. Count effective donors contributing on each side of the contrast.
    for side in (donor_contrast_vals, -donor_contrast_vals):
        load = side[side > tolerance]
        if not load.size or load.sum()**2 < (min_donors_per_arm-1e-9) * (load @ load):
            return "cell_csr"
    return "pseudobulk"


def fit_singlecell_cr2(
    counts_csr: Any,
    X: np.ndarray,
    contrast: np.ndarray,
    clusters: np.ndarray,
    groups: np.ndarray | str | None = None,
    mode: str = "auto",
    size_factors: np.ndarray | None = None,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    c_huber: float = 1.8,
    use_sample_weights: bool | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    eb_small_n_threshold: float = 30.0,
    n_threads: int = 0,
    fast_moments: bool = True,
    min_cells_pseudobulk: int = 10,
    norm_method: str = "unbiased",
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
) -> dict[str, Any]:
    """Fit single-cell differential expression with patient/donor-clustered CR2 inference.

    Modes:
      - ``"cell_csr"``: Direct sparse CSR fit via ``libquickmaffs_sparse.so`` with donor-clustered
        exact O(m_p F + F^2) CR2 leverage, Stefanski-Boos joint M-estimation dispersion
        influence, Smyth digamma/trigamma small-P EB moderation, and analytical scale propagation.
      - ``"pseudobulk"``: OpenMP CSR pseudobulk aggregation per donor followed by ``quickmaffs.run_de``.
      - ``"auto"``: Uses ``"pseudobulk"`` for purely between-donor contrasts with >= 6 donors
        per arm; otherwise uses ``"cell_csr"`` (within-donor cell-state contrasts, continuous
        cell-level covariates, or small donor cohorts).
    """
    if mode not in ("auto", "cell_csr", "pseudobulk"):
        raise ValueError(f"mode must be 'auto', 'cell_csr', or 'pseudobulk', got {mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    nm = normalize_norm_method(norm_method)

    csr = _as_genes_by_cells_csr(counts_csr)
    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    cl_arr = _validate_unit_ids(clusters, "clusters")
    _, N = csr.shape

    if N < 1 or X_arr.ndim != 2 or X_arr.shape[0] != N or X_arr.shape[1] < 1:
        raise ValueError(f"X must be a 2D cell-level design of shape (N={N}, F>=1), got {X_arr.shape}.")
    if c_arr.shape != (X_arr.shape[1],):
        raise ValueError(f"contrast shape {c_arr.shape} must match F={X_arr.shape[1]}.")

    if cl_arr.ndim != 1 or len(cl_arr) != N:
        raise ValueError(f"clusters length ({len(cl_arr)}) must match N={N} cells.")
    groups_in_arr: np.ndarray | None = None
    if isinstance(groups, str):
        if groups != "pooled":
            raise ValueError(f"groups must be None, 'pooled', or a 1-D array, got {groups!r}.")
    elif groups is not None:
        groups_in_arr = _validate_unit_ids(groups, "groups")
        if groups_in_arr.ndim != 1 or len(groups_in_arr) != N:
            raise ValueError(f"groups length ({len(groups_in_arr)}) must match N={N} cells.")
    cl_uniq_all, cl_inv_all = factor_ids(cl_arr, "clusters")
    P_all = len(cl_uniq_all)
    if P_all < 2:
        raise ValueError("clusters must contain at least 2 unique donors/clusters (got P < 2).")

    chosen = _select_singlecell_mode(X_arr, c_arr, cl_arr) if mode == "auto" else mode
    if mode == "auto" and chosen == "pseudobulk":
        donor_counts = np.bincount(cl_inv_all, minlength=P_all)
        kept_donor_idx = np.flatnonzero(donor_counts >= min_cells_pseudobulk)
        if kept_donor_idx.size < 2:
            chosen = "cell_csr"
        else:
            # Verify the contrast remains estimable on the surviving pseudobulk donors;
            # preserves donor-level size_factors when >=2 donors survive with an estimable contrast.
            first_cell = np.empty(P_all, dtype=np.intp)
            first_cell[cl_inv_all[::-1]] = np.arange(N - 1, -1, -1, dtype=np.intp)
            X_pb_cand = X_arr[first_cell[kept_donor_idx]]
            X_cand_unit, c_cand_unit = _equilibrate_contrast(X_pb_cand, c_arr, center=True)
            _, s_cand, vt_cand = np.linalg.svd(X_cand_unit, full_matrices=False)
            tol_cand = (
                max(X_pb_cand.shape)
                * np.finfo(np.float64).eps
                * (float(s_cand[0]) if len(s_cand) > 0 else 1.0)
            )
            keep_sv_cand = s_cand > max(tol_cand, 1e-10)
            V_cand = vt_cand[keep_sv_cand].T
            c_cand_proj = V_cand @ (V_cand.T @ c_cand_unit)
            if float(np.linalg.norm(c_cand_unit - c_cand_proj)) > 1e-8 * np.linalg.norm(c_cand_unit):
                chosen = "cell_csr"

    if chosen == "pseudobulk":
        # Guard against within-donor contrasts (e.g. malignant vs TME inside the same patient),
        # which donor-only pseudobulk would silently collapse to donor cell-type proportions!
        cell_contrast = _prediction_direction(X_arr, c_arr)
        c_span_global = float(np.max(cell_contrast) - np.min(cell_contrast)) if N > 0 else 0.0
        c_tol = 1e-7 * c_span_global
        _, inv_donor_all = np.unique(cl_arr, return_inverse=True)
        for d_idx in range(int(np.max(inv_donor_all)) + 1 if N > 0 else 0):
            dc = cell_contrast[inv_donor_all == d_idx]
            if dc.size > 1 and float(np.max(dc) - np.min(dc)) > c_tol:
                raise ValueError(
                    "Within-donor contrast detected (contrast loadings vary within donors). "
                    "Donor-only mode='pseudobulk' would collapse within-donor cell states; "
                    "use mode='cell_csr' (or mode='auto'), or aggregate by (donor, cell_state) "
                    "via aggregate_pseudobulk(..., cell_types=...) with clusters=donor_ids."
                )

        pb = aggregate_pseudobulk(csr, donor_ids=clusters, cell_types=None, min_cells=min_cells_pseudobulk)
        pb_counts = pb["counts"]
        kept_donors = pb["donor_ids"]
        P_kept = len(kept_donors)
        if P_kept < 2:
            raise ValueError(
                f"Fewer than 2 donors survived min_cells_pseudobulk={min_cells_pseudobulk}; "
                "lower min_cells_pseudobulk or use mode='cell_csr'."
            )
        # Map cell-level X, groups, and optional size_factors to donor level via kept cell_group_idx
        cell_gid = pb["cell_group_idx"]
        X_pb = np.empty((P_kept, X_arr.shape[1]), dtype=np.float64)
        grp_pb: np.ndarray | str | None = "pooled" if isinstance(groups, str) else None
        grp_arr = groups_in_arr
        if grp_arr is not None:
            grp_pb = np.empty(P_kept, dtype=grp_arr.dtype)

        for gid in range(P_kept):
            mask = cell_gid == gid
            X_pb[gid] = np.mean(X_arr[mask], axis=0)
            if grp_arr is not None and isinstance(grp_pb, np.ndarray):
                vals, cnts = np.unique(grp_arr[mask], return_counts=True)
                grp_pb[gid] = vals[int(np.argmax(cnts))]

        sf_pb: np.ndarray | None = None
        if size_factors is not None:
            sf_in = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(sf_in)) or np.any(sf_in <= 0.0):
                raise ValueError("size_factors must be finite and strictly positive.")
            if len(sf_in) == N:
                log_sf = np.log(sf_in)
                log_pb = np.array([np.logaddexp.reduce(log_sf[cell_gid == gid]) for gid in range(P_kept)])
                # A centered donor sum can exceed float range with disparate
                # exposures. Choose a representable common unit for transport.
                low = log_pb.max() - np.log(np.finfo(float).max)
                high = log_pb.min() - np.log(np.nextafter(0., 1.))
                sf_pb = np.exp(log_pb - np.clip(log_pb.mean(), low, high))
            elif len(sf_in) == P_kept:
                sf_pb = sf_in
            else:
                raise ValueError(
                    f"size_factors length ({len(sf_in)}) must match N={N} cells (or P={P_kept} pseudobulk donors)."
                )

        # Re-verify contrast estimability and between-donor residual replication after donor filtering!
        X_pb_unit, c_pb_unit = _equilibrate_contrast(X_pb, c_arr, center=True)
        u_pb, s_pb, vt_pb = np.linalg.svd(X_pb_unit, full_matrices=False)
        tol_pb = max(X_pb.shape) * np.finfo(np.float64).eps * (float(s_pb[0]) if len(s_pb) > 0 else 1.0)
        keep_sv = s_pb > max(tol_pb, 1e-10)
        rank_pb = int(np.sum(keep_sv))
        V_pb = vt_pb[keep_sv].T
        c_proj = V_pb @ (V_pb.T @ c_pb_unit)
        if float(np.linalg.norm(c_pb_unit - c_proj)) > 1e-8 * np.linalg.norm(c_pb_unit):
            raise ValueError(
                "Contrast is not estimable on surviving pseudobulk donors after min_cells_pseudobulk "
                "filtering (e.g. an entire donor arm was filtered out)."
            )

        # Check contrast-specific donor leverage on X_pb: neutralize 1-donor-per-arm (zero residual df)!
        v_c = V_pb @ ((V_pb.T @ c_pb_unit) / (s_pb[keep_sv] ** 2))
        xv_pb = X_pb_unit @ v_c
        d_pb = xv_pb * xv_pb
        sum_d_pb = float(np.sum(d_pb))
        U_pb_r = u_pb[:, keep_sv]
        h_pb = np.sum(U_pb_r * U_pb_r, axis=1)
        sig_donors = d_pb > 1e-4 * sum_d_pb
        unreplicated_pb = (
            (P_kept <= rank_pb)
            or (int(np.sum(sig_donors)) < 2)
            or (np.any(sig_donors) and float(np.max(h_pb[sig_donors])) >= 0.995)
        )

        sw_pb = True if use_sample_weights is None else bool(use_sample_weights)
        res = run_de(
            counts=pb_counts,
            X=X_pb,
            contrast=c_arr,
            groups=grp_pb,
            clusters=None,
            norm_method=nm,
            c_huber=c_huber,
            gamma_scale=gamma_scale,
            mu_scale_shift=mu_scale_shift,
            lfc_threshold=lfc_threshold,
            use_sample_weights=sw_pb,
            max_iter=max_iter,
            tol=tol,
            eb_small_n_threshold=eb_small_n_threshold,
            n_threads=n_threads,
            fast_moments=fast_moments,
            size_factors=sf_pb,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
        )
        if unreplicated_pb:
            complete = np.all(np.isfinite(pb_counts) & (pb_counts >= 0), axis=1)
            for key in ("se_comp_log2", "se_total_log2"):
                res[key][complete] = np.nan
            for key in ("df_eff", "p_comp", "q_comp", "p_scale", "q_scale"):
                res[key][complete] = 1.0
            res["testable"][complete] = False
            res["t_stat"][complete] = 0.0
            res["gamma_star"][complete] = 0.0
            res["lfc_shrunk_log2"][complete] = 0.0
            res["s_value"][complete] = 0.5
            res["lfsr"][complete] = 0.5
            res["empirical_null"] = efron_empirical_null(
                res["p_comp"], res["lfc_log2"], testable=np.zeros_like(complete)
            )
            res["fit"]["testable"][complete] = False
            for key, value in (("se_log2", 1e6), ("se_model_log2", 1e6),
                               ("t_stat", 0.0), ("df_eff", 1.0), ("p_raw", 1.0)):
                res["fit"][key][complete] = value
        res["mode_selected"] = "pseudobulk"
        res["pseudobulk"] = pb
        res["n_clusters"] = int(P_kept)
        if eb_mode == "matrix_eb":
            res["matrix_eb_info"] = res["fit"].get("matrix_eb_info")
        return res

    # mode == "cell_csr"
    valid_rows_csr = _valid_csr_rows(csr)
    if size_factors is None:
        direct_sf = sparse_median_of_ratios_size_factors if nm == "mor" else sparse_library_size_factors
        valid_rows = valid_rows_csr
        n_expr_valid = int(np.count_nonzero(valid_rows & _csr_expressed_rows(csr)))
        if nm in ("unbiased", "mor") and n_expr_valid >= 30:
            # Pool-deconvolved dispersion-unbiased size factors in O(nnz) with zero dense G x N copy:
            # eliminates compositional total-UMI shifts from high-abundance DE genes & 3% droplet bursts!
            strata = groups_in_arr
            if strata is None:
                direction = _prediction_direction(X_arr, c_arr)
                c_proj_cell = np.round((direction-direction.min()) / (np.ptp(direction) or 1.), 6)
                u_c = np.unique(c_proj_cell)
                if 2 <= len(u_c) <= 6:
                    strata = c_proj_cell
            norm_csr = csr if valid_rows.all() else _csr_slice_rows(csr, valid_rows)
            pb_sf = aggregate_pseudobulk(norm_csr, donor_ids=cl_arr, cell_types=strata, min_cells=1)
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
                        sf[m_mask] = per_cell_pool[m_idx] * (lib_cell[m_mask] / np.mean(lib_cell[m_mask]))
                log_sf = np.log(sf)
                sf = np.exp(log_sf - log_sf.mean())
            else:
                sf = direct_sf(csr)
        else:
            sf = direct_sf(csr)
    else:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if len(sf) != N:
            raise ValueError(f"size_factors length ({len(sf)}) must match N={N} cells.")
        if not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
            raise ValueError("size_factors must be finite and strictly positive.")
    log_off = np.log(sf)
    if size_factors is not None:
        log_off -= log_off.mean()

    # C-04: Auto-infer discrete contrast-arm dispersion groups when groups=None and c_huber is finite
    groups_eff, auto_groups_used, _ = _resolve_groups_arg(
        groups, X_arr, c_arr.reshape(1, -1), c_huber
    )

    # C-03: Working-exchangeable cluster weights when cluster sizes are imbalanced (max(n_p) > 1.5 * min(n_p))
    cl_sizes_all = np.bincount(cl_inv_all, minlength=P_all)
    cluster_rho_eff = 0.0
    w_per_cl_eff: np.ndarray | None = None
    if csr.shape[0] > 0 and 2 <= P_all < N:
        cluster_rho_eff, w_per_cl_eff = _estimate_csr_working_exchangeable_weights(
            [csr], X_arr, log_off, c_arr, cl_inv_all, P_all, cl_sizes_all, c_huber, fast_moments, n_threads
        )

    sw_csr = False if use_sample_weights is None else bool(use_sample_weights)
    if w_per_cl_eff is not None:
        if sw_csr:
            warnings.warn(
                "use_sample_weights=True is ignored when working-exchangeable cluster weights "
                "are active for imbalanced clusters in cell_csr mode.",
                UserWarning,
                stacklevel=2,
            )
        lib_sp_w = _load_sparse_lib()
        if lib_sp_w is not None and hasattr(lib_sp_w, "quickmaffs_fit_huber_nb_csr_f64_v7"):
            w_obs_csr = np.ascontiguousarray(w_per_cl_eff[cl_inv_all], dtype=np.float64)
            cl_dom_ok = True
            max_eig_cl: float | None = None
            if 2 <= P_all < N and csr.shape[0] > 0:
                cl_dom_ok, max_eig_cl = _check_singlecell_cluster_leverage(
                    X_arr, c_arr, cl_inv_all, P_all, obs_w=w_obs_csr
                )
            fit = fit_huber_nb_csr_native(
                counts_csr=csr,
                X=X_arr,
                log_offset=log_off,
                contrast=c_arr,
                groups=groups_eff,
                clusters=cl_arr,
                c_huber=c_huber,
                use_sample_weights=False,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                n_threads=n_threads,
                fast_moments=fast_moments,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                _max_cluster_leverage=max_eig_cl,
                obs_weights=w_obs_csr,
            )
            if 2 <= P_all < N and not cl_dom_ok and csr.shape[0] > 0:
                _neutralize_unreplicated_csr_fit(fit, valid_rows_csr)
            fit["cluster_weights"] = w_obs_csr
            fit["cluster_rho"] = float(cluster_rho_eff)
        else:
            fit = _fit_weighted_csr_via_streaming(
                csr=csr,
                X_arr=X_arr,
                log_off=log_off,
                c_arr=c_arr,
                cl_inv=cl_inv_all,
                P=P_all,
                groups_eff=groups_eff,
                cluster_rho_eff=cluster_rho_eff,
                w_per_cl_eff=w_per_cl_eff,
                c_huber=c_huber,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=eb_small_n_threshold,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
                fast_moments=fast_moments,
            )
    else:
        cl_dom_ok = True
        max_eig_cl: float | None = None
        if 2 <= P_all < N and csr.shape[0] > 0:
            cl_dom_ok, max_eig_cl = _check_singlecell_cluster_leverage(X_arr, c_arr, cl_inv_all, P_all)
        fit = fit_huber_nb_csr_native(
            counts_csr=csr,
            X=X_arr,
            log_offset=log_off,
            contrast=c_arr,
            groups=groups_eff,
            clusters=cl_arr,
            c_huber=c_huber,
            use_sample_weights=sw_csr,
            max_iter=max_iter,
            tol=tol,
            eb_small_n_threshold=eb_small_n_threshold,
            n_threads=n_threads,
            fast_moments=fast_moments,
            eb_mode=eb_mode,
            allow_underdispersion=allow_underdispersion,
            _max_cluster_leverage=max_eig_cl,
        )
        if 2 <= P_all < N and not cl_dom_ok and csr.shape[0] > 0:
            _neutralize_unreplicated_csr_fit(fit, valid_rows_csr)

    if groups_eff is not None:
        fit["groups_effective"] = np.unique(groups_eff, return_inverse=True)[1].astype(np.int64)

    p_comp = fit["p_raw"]
    testable_csr = fit["testable"]
    q_comp = _bh_adjust_testable(p_comp, testable_csr)
    sc, gamma_star = scale_propagate_from_fit(fit, csr, X_arr, c_arr, gamma_scale,
                                               mu_scale_shift, lfc_threshold, n_threads)
    q_scale = _bh_adjust_testable(sc["p_scale"], testable_csr)
    shrink = adaptive_cauchy_shrinkage(
        sc["lfc_adjusted_log2"], sc["se_total_log2"], lfc_threshold=lfc_threshold, testable=testable_csr
    )
    lfc_shrunk = np.where(testable_csr | (~np.isfinite(p_comp)), shrink["lfc_shrunk_log2"], 0.0)
    s_val = shrink["s_value"]
    emp_null = efron_empirical_null(p_comp, fit["lfc_log2"], testable=testable_csr)

    out_sc: dict[str, Any] = {
        "mode_selected": "cell_csr",
        "lfc_log2": sc["lfc_adjusted_log2"],
        "lfc_shrunk_log2": lfc_shrunk,
        "se_comp_log2": sc["se_comp_log2"],
        "se_total_log2": sc["se_total_log2"],
        "df_eff": fit["df_eff"],
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": sc["p_scale"],
        "q_scale": q_scale,
        "s_value": s_val,
        "gamma_scale": gamma_scale,
        "gamma_star": gamma_star,
        "empirical_null": emp_null,
        "size_factors": sf,
        "n_clusters": int(fit["n_clusters"][0]),
        "groups_auto_inferred": bool(auto_groups_used),
        "fit": fit,
    }
    if w_per_cl_eff is not None:
        out_sc["cluster_rho"] = float(cluster_rho_eff)
    if eb_mode == "matrix_eb":
        out_sc["matrix_eb_info"] = fit.get("matrix_eb_info")
    return out_sc


def bulk_vs_singlecell_attribution(
    bulk_genes: Any,
    bulk_lfc: Any,
    sc_counts_csr: Any,
    sc_genes: Any,
    cell_types: Any,
    malignant_label: str | list[str] | tuple[str, ...] | set[str] = "Malignant",
    pseudocount_cp10k: float = 0.1,
    malignant_frac_threshold: float = 0.65,
    tme_frac_threshold: float = 0.35,
    lfc_specificity_threshold: float = 0.75,
) -> dict[str, Any]:
    """Attribute bulk DEGs to malignant-intrinsic vs. microenvironment-driven compartments.

    Computes CP10K-normalized per-cell mean expression in malignant vs. non-malignant (TME)
    cells directly on the sparse CSR matrix without densifying:
      - ``mean_malignant``: mean CP10K across malignant cells
      - ``mean_tme``: mean CP10K across non-malignant (TME) cells
      - ``malignant_frac``: ``mean_malignant / (mean_malignant + mean_tme)``
      - ``malignant_lfc_vs_tme``: ``log2((mean_malignant + pc) / (mean_tme + pc))``
      - ``attribution``: ``"malignant_intrinsic"``, ``"microenvironment_driven"``,
        ``"shared_or_mixed"``, or ``"not_found"`` / ``"not_detected"``
    """
    csr = _as_genes_by_cells_csr(sc_counts_csr)
    G_sc, N_sc = csr.shape
    sc_gene_list = identifier_values(sc_genes, "sc_genes")
    if len(sc_gene_list) != G_sc:
        raise ValueError(f"sc_genes length ({len(sc_gene_list)}) must match CSR rows ({G_sc}).")
    ct_levels, ct_arr = factor_ids(cell_types, "cell_types")
    if len(ct_arr) != N_sc:
        raise ValueError(f"cell_types length ({len(ct_arr)}) must match CSR columns ({N_sc}).")

    labels = malignant_label if isinstance(malignant_label, (list, tuple, set)) else [malignant_label]
    def normalized(label):
        return id_key(" ".join(label.casefold().split()) if isinstance(label, str) else label)

    requested = {normalized(label) for label in labels}
    selected = np.array([normalized(c) in requested for c in ct_levels], dtype=bool)
    is_mal = selected[ct_arr]

    n_mal = int(np.sum(is_mal))
    n_tme = int(N_sc - n_mal)
    if n_mal == 0 or n_tme == 0:
        raise ValueError(
            f"Need both malignant (n={n_mal}) and TME (n={n_tme}) cells for attribution."
        )

    # CP10K column scaling vector (1e4 / cell_lib) applied cleanly via sparse diagonal product
    valid_rows = _valid_csr_rows(csr)
    csr = csr.copy()
    csr.sum_duplicates()
    valid_rows &= _valid_csr_rows(csr)
    if valid_rows.any():
        sub_valid = csr[valid_rows]
        peak = np.zeros(N_sc, dtype=np.float64)
        if sub_valid.data.size > 0:
            np.maximum.at(peak, sub_valid.indices, sub_valid.data)
        csr.data /= np.where(peak > 0., peak, 1.)[csr.indices]
        sub_scaled = csr[valid_rows]
        cell_lib = (
            np.bincount(sub_scaled.indices, weights=sub_scaled.data, minlength=N_sc).astype(np.float64)
            if sub_scaled.data.size > 0
            else np.zeros(N_sc, dtype=np.float64)
        )
    else:
        cell_lib = np.zeros(N_sc, dtype=np.float64)
    scale_vec = np.divide(1e4, cell_lib, out=np.zeros_like(cell_lib), where=cell_lib > 0.)

    gene_to_idx = {id_key(g): i for i, g in enumerate(sc_gene_list)}
    if len(gene_to_idx) != G_sc:
        raise ValueError("Duplicate gene symbols in sc_genes.")
    gene_to_idx = {key: idx for key, idx in gene_to_idx.items() if valid_rows[idx]}
    bulk_gene_list = list(identifier_values(bulk_genes, "bulk_genes"))
    bulk_lfc_arr = np.asarray(bulk_lfc, dtype=np.float64).reshape(-1)
    if len(bulk_gene_list) != len(bulk_lfc_arr):
        raise ValueError("bulk_genes and bulk_lfc must have identical length.")

    M = len(bulk_gene_list)
    mean_mal = np.full(M, np.nan, dtype=np.float64)
    mean_tme = np.full(M, np.nan, dtype=np.float64)
    det_mal = np.full(M, np.nan, dtype=np.float64)
    det_tme = np.full(M, np.nan, dtype=np.float64)
    mal_frac = np.full(M, np.nan, dtype=np.float64)
    mal_lfc = np.full(M, np.nan, dtype=np.float64)
    attribution: list[str] = []
    top_cell_type: list[str] = []

    uniq_ct = sorted(set(ct_arr.tolist()))
    ct_masks = {ct: (ct_arr == ct) for ct in uniq_ct}
    ct_counts = {ct: int(np.sum(m)) for ct, m in ct_masks.items()}

    mal_scale = np.where(is_mal, scale_vec, 0.0)
    tme_scale = np.where(~is_mal, scale_vec, 0.0)
    ct_scales = {ct: np.where(ct_masks[ct], scale_vec, 0.0) for ct in uniq_ct}

    records: list[dict[str, Any]] = []
    for k, gname in enumerate(bulk_gene_list):
        idx = gene_to_idx.get(id_key(gname))
        if idx is None:
            attribution.append("not_found")
            top_cell_type.append("")
            records.append(
                {
                    "gene": gname,
                    "bulk_lfc": float(bulk_lfc_arr[k]),
                    "mean_malignant": float("nan"),
                    "mean_tme": float("nan"),
                    "malignant_frac": float("nan"),
                    "malignant_lfc_vs_tme": float("nan"),
                    "det_malignant": float("nan"),
                    "det_tme": float("nan"),
                    "top_cell_type": "",
                    "attribution": "not_found",
                }
            )
            continue

        s0 = int(csr.indptr[idx])
        s1 = int(csr.indptr[idx + 1])
        cols = csr.indices[s0:s1]
        vals = csr.data[s0:s1]
        pos = vals > 0.0
        cols_p = cols[pos]
        vals_p = vals[pos]

        m_mal = float(np.sum(vals_p * mal_scale[cols_p])) / n_mal if len(cols_p) else 0.0
        m_tme = float(np.sum(vals_p * tme_scale[cols_p])) / n_tme if len(cols_p) else 0.0
        d_mal = float(np.sum(is_mal[cols_p])) / n_mal if len(cols_p) else 0.0
        d_tme = float(np.sum(~is_mal[cols_p])) / n_tme if len(cols_p) else 0.0

        denom = m_mal + m_tme
        if denom < 1e-9:
            mf = 0.5
            mlfc = 0.0
            attr = "not_detected"
            best_ct = ""
        else:
            mf = m_mal / denom
            mlfc = float(np.log2((m_mal + pseudocount_cp10k) / (m_tme + pseudocount_cp10k)))
            if mf >= malignant_frac_threshold and mlfc >= lfc_specificity_threshold:
                attr = "malignant_intrinsic"
            elif mf <= tme_frac_threshold and mlfc <= -lfc_specificity_threshold:
                attr = "microenvironment_driven"
            else:
                attr = "shared_or_mixed"
            best_ct = ct_levels[max(
                uniq_ct,
                key=lambda ct: float(np.sum(vals_p * ct_scales[ct][cols_p])) / max(ct_counts[ct], 1),
            )]

        mean_mal[k] = m_mal
        mean_tme[k] = m_tme
        det_mal[k] = d_mal
        det_tme[k] = d_tme
        mal_frac[k] = mf
        mal_lfc[k] = mlfc
        attribution.append(attr)
        top_cell_type.append(best_ct)
        records.append(
            {
                "gene": gname,
                "bulk_lfc": float(bulk_lfc_arr[k]),
                "mean_malignant": m_mal,
                "mean_tme": m_tme,
                "malignant_frac": mf,
                "malignant_lfc_vs_tme": mlfc,
                "det_malignant": d_mal,
                "det_tme": d_tme,
                "top_cell_type": best_ct,
                "attribution": attr,
            }
        )

    return {
        "genes": bulk_gene_list,
        "bulk_lfc": bulk_lfc_arr,
        "mean_malignant": mean_mal,
        "mean_tme": mean_tme,
        "det_malignant": det_mal,
        "det_tme": det_tme,
        "malignant_frac": mal_frac,
        "malignant_lfc_vs_tme": mal_lfc,
        "top_cell_type": top_cell_type,
        "attribution": attribution,
        "n_malignant_cells": n_mal,
        "n_tme_cells": n_tme,
        "records": records,
    }


def _vectorized_pearson_rows(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation of every row of `mat` `(G, D)` with 1-D vector `vec` `(D,)`."""
    G, D = mat.shape
    out = np.zeros(G, dtype=np.float64)
    if D < 2:
        return out
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    vc = v - float(np.mean(v))
    v_ss = float(np.dot(vc, vc))
    if v_ss <= 1e-18:
        return out
    mc = mat - np.mean(mat, axis=1, keepdims=True)
    m_ss = np.sum(mc * mc, axis=1)
    denom = np.sqrt(m_ss * v_ss)
    valid = denom > 1e-18
    if np.any(valid):
        out[valid] = np.clip((mc[valid] @ vc) / denom[valid], -1.0, 1.0)
    return out


def audit_ambient_rna_leak(
    counts_csr: Any,
    cell_types: Any,
    donor_ids: Any,
    target_cell_type: Any,
    target_de_result: Any,
    case_mask_donors: Any,
    *,
    ratio_threshold: float = 5.0,
    corr_threshold: float = 0.35,
    fdr_threshold: float = 0.10,
) -> dict[str, Any]:
    """Audit putative single-cell DE hits in `target_cell_type` for ambient-RNA soup contamination.

    Detects cell-free / ambient mRNA leakage from highly abundant external source cell types
    (e.g., monocyte `LYZ`/`S100A8` leaking into T cells when monocyte proportions shift across
    donors). Operates purely on sparse CSR donor x cell-type pseudobulk aggregates with zero
    dense `G x N` allocation.

    Flags any putative DE gene in ``target_cell_type`` where:
      1. Another source cell type expresses the gene at least ``ratio_threshold`` (default 5x)
         higher than ``target_cell_type`` (CP10K pseudobulk scale), AND
      2. That source cell type's donor-level proportion shifts in the same direction as the
         apparent DE (aligned point-biserial correlation >= ``corr_threshold``) OR correlates
         across donors with target-cell-type expression at ``r >= corr_threshold``.
    """
    import math
    from collections.abc import Mapping
    from .._identifiers import _validate_bool_mask

    if isinstance(ratio_threshold, (bool, np.bool_)) or not np.isfinite(float(ratio_threshold)) or float(ratio_threshold) <= 1.0:
        raise ValueError(f"ratio_threshold must be a finite float > 1.0, got {ratio_threshold!r}.")
    ratio_thr = float(ratio_threshold)
    if isinstance(corr_threshold, (bool, np.bool_)) or not np.isfinite(float(corr_threshold)) or not (0.0 <= float(corr_threshold) <= 1.0):
        raise ValueError(f"corr_threshold must be in [0, 1], got {corr_threshold!r}.")
    corr_thr = float(corr_threshold)
    if isinstance(fdr_threshold, (bool, np.bool_)) or not np.isfinite(float(fdr_threshold)) or not (0.0 < float(fdr_threshold) <= 1.0):
        raise ValueError(f"fdr_threshold must be in (0, 1], got {fdr_threshold!r}.")
    fdr_thr = float(fdr_threshold)

    is_ad = _is_anndata_like(counts_csr)
    ct_raw = counts_csr.obs[cell_types] if is_ad and isinstance(cell_types, str) else cell_types
    dn_raw = counts_csr.obs[donor_ids] if is_ad and isinstance(donor_ids, str) else donor_ids

    csr = _as_genes_by_cells_csr(counts_csr)
    G, N = csr.shape

    donor_levels, donor_codes = factor_ids(dn_raw, "donor_ids")
    ct_levels, ct_codes = factor_ids(ct_raw, "cell_types")
    if len(donor_codes) != N:
        raise ValueError(f"donor_ids length ({len(donor_codes)}) must match N={N} cells.")
    if len(ct_codes) != N:
        raise ValueError(f"cell_types length ({len(ct_codes)}) must match N={N} cells.")

    D = len(donor_levels)
    K_ct = len(ct_levels)
    if K_ct < 2:
        raise ValueError(f"audit_ambient_rna_leak requires at least 2 cell types, got {K_ct}.")

    target_key = id_key(target_cell_type)
    t_matches = [idx for idx, lvl in enumerate(ct_levels) if id_key(lvl) == target_key]
    if not t_matches:
        raise ValueError(
            f"target_cell_type={target_cell_type!r} not found in cell_types (available: {list(ct_levels)})."
        )
    t_idx = t_matches[0]

    # Parse case_mask_donors: supports dict {donor_id: bool}, length-D donor mask, or length-N cell mask
    if isinstance(case_mask_donors, Mapping):
        key_map: dict[Any, bool] = {}
        for k, v in case_mask_donors.items():
            if isinstance(v, (bool, np.bool_)):
                key_map[id_key(k)] = bool(v)
            elif isinstance(v, (int, np.integer)) and int(v) in (0, 1):
                key_map[id_key(k)] = bool(int(v))
            else:
                raise ValueError(
                    f"case_mask_donors mapping values must be bool or 0/1, got {v!r} for donor {k!r}."
                )
        missing = [d for d in donor_levels if id_key(d) not in key_map]
        if missing:
            raise ValueError(f"case_mask_donors dict missing donor(s): {missing[:5]}.")
        case_d = np.array([key_map[id_key(d)] for d in donor_levels], dtype=bool)
    else:
        cm_arr = np.asarray(case_mask_donors).reshape(-1)
        if cm_arr.size == D:
            case_d = _validate_bool_mask(cm_arr, "case_mask_donors", D)
        elif cm_arr.size == N:
            cm_cell = _validate_bool_mask(cm_arr, "case_mask_donors", N)
            case_d = np.zeros(D, dtype=bool)
            for d_i in range(D):
                dm = donor_codes == d_i
                vals = cm_cell[dm]
                if np.any(vals != vals[0]):
                    raise ValueError(
                        f"Cell-level case_mask_donors is not constant within donor {donor_levels[d_i]!r}."
                    )
                case_d[d_i] = bool(vals[0])
        else:
            raise ValueError(
                f"case_mask_donors must be a mapping, length D={D} donor mask, or length N={N} cell mask; "
                f"got length {cm_arr.size}."
            )

    if not isinstance(target_de_result, Mapping) or "lfc_log2" not in target_de_result:
        raise ValueError("target_de_result must be a mapping containing 'lfc_log2'.")
    lfc = np.asarray(target_de_result["lfc_log2"], dtype=np.float64).reshape(-1)
    if lfc.shape != (G,):
        raise ValueError(f"target_de_result['lfc_log2'] length ({lfc.shape[0]}) must match G={G} genes.")

    # Identify putative DE hits from q_comp / q_scale (or p_comp / p_scale / |lfc| fallback)
    if "q_comp" in target_de_result or "q_scale" in target_de_result:
        putative_de = np.zeros(G, dtype=bool)
        if "q_comp" in target_de_result:
            qc = np.asarray(target_de_result["q_comp"], dtype=np.float64).reshape(-1)
            if qc.shape != (G,):
                raise ValueError(f"target_de_result['q_comp'] length ({qc.shape[0]}) must match G={G}.")
            putative_de |= np.isfinite(qc) & (qc <= fdr_thr)
        if "q_scale" in target_de_result:
            qs = np.asarray(target_de_result["q_scale"], dtype=np.float64).reshape(-1)
            if qs.shape != (G,):
                raise ValueError(f"target_de_result['q_scale'] length ({qs.shape[0]}) must match G={G}.")
            putative_de |= np.isfinite(qs) & (qs <= fdr_thr)
    elif "p_comp" in target_de_result or "p_scale" in target_de_result:
        putative_de = np.zeros(G, dtype=bool)
        for pk in ("p_comp", "p_scale"):
            if pk in target_de_result:
                pv = np.asarray(target_de_result[pk], dtype=np.float64).reshape(-1)
                if pv.shape != (G,):
                    raise ValueError(f"target_de_result[{pk!r}] length ({pv.shape[0]}) must match G={G}.")
                putative_de |= np.isfinite(pv) & (pv < 0.05)
    else:
        putative_de = np.isfinite(lfc) & (np.abs(lfc) > 0.25)

    # Single-pass sparse CSR donor x cell-type pseudobulk aggregation
    pb = aggregate_pseudobulk(csr, donor_ids=donor_codes, cell_types=ct_codes, min_cells=1)
    pb_counts = pb["counts"]  # (G, M)
    pb_d = np.asarray(pb["donor_ids"], dtype=np.int64)
    pb_ct = np.asarray(pb["cell_types"], dtype=np.int64)
    pb_nc = np.asarray(pb["n_cells"], dtype=np.float64)

    valid_rows = np.all(np.isfinite(pb_counts) & (pb_counts >= 0.0), axis=1) if pb_counts.shape[1] > 0 else np.ones(G, dtype=bool)
    pb_safe = np.where(valid_rows[:, None], pb_counts, 0.0)

    # Cell-type total pseudobulk expression (CP10K) and donor x cell-type proportions
    ct_counts = np.zeros((G, K_ct), dtype=np.float64)
    n_cells_dc = np.zeros((D, K_ct), dtype=np.float64)
    for m_i in range(pb_safe.shape[1]):
        d_i = int(pb_d[m_i])
        c_i = int(pb_ct[m_i])
        ct_counts[:, c_i] += pb_safe[:, m_i]
        n_cells_dc[d_i, c_i] += pb_nc[m_i]

    ct_libs = np.sum(ct_counts, axis=0)
    cp10k_ct = 1e4 * ct_counts / np.maximum(ct_libs[None, :], 1.0)

    donor_totals = np.sum(n_cells_dc, axis=1, keepdims=True)
    prop_dc = n_cells_dc / np.maximum(donor_totals, 1.0)

    # Donor-level log2(CP10K + 1) expression within target_cell_type
    t_cols = np.flatnonzero(pb_ct == t_idx)
    t_donors = pb_d[t_cols]
    D_t = int(t_cols.size)
    if D_t > 0:
        t_mat = pb_safe[:, t_cols]
        t_libs = np.sum(t_mat, axis=0)
        target_donor_expr = np.log2(1e4 * t_mat / np.maximum(t_libs[None, :], 1.0) + 1.0)
    else:
        target_donor_expr = np.zeros((G, 0), dtype=np.float64)

    # Evaluate every non-target source cell type
    source_indices = [s for s in range(K_ct) if s != t_idx]
    n_src = len(source_indices)
    target_cp10k = cp10k_ct[:, t_idx]
    lfc_safe = np.where(np.isfinite(lfc), lfc, 0.0)
    lfc_sign = np.sign(lfc_safe)

    # Evaluate case-vs-source proportion shift ONLY on donors eligible for the target DE contrast!
    case_t_f = case_d[t_donors].astype(np.float64) if D_t > 0 else np.zeros(0, dtype=np.float64)
    case_t_c = case_t_f - float(np.mean(case_t_f)) if D_t > 0 else case_t_f
    case_t_ss = float(np.dot(case_t_c, case_t_c)) if D_t > 0 else 0.0

    ratios = np.zeros((G, n_src), dtype=np.float64)
    r_shift_mat = np.zeros((G, n_src), dtype=np.float64)
    r_expr_mat = np.zeros((G, n_src), dtype=np.float64)
    r_comb_mat = np.zeros((G, n_src), dtype=np.float64)

    pc = 0.05  # CP10K pseudocount prevents 1-UMI noise genes from getting spurious ratios
    for j, s_idx in enumerate(source_indices):
        src_cp10k = cp10k_ct[:, s_idx]
        ratios[:, j] = np.where(
            src_cp10k > 1e-9,
            (src_cp10k + pc) / (target_cp10k + pc),
            0.0,
        )
        if D_t >= 2:
            p_s = prop_dc[t_donors, s_idx]
            pc_s = p_s - float(np.mean(p_s))
            p_ss = float(np.dot(pc_s, pc_s))
            if case_t_ss > 1e-18 and p_ss > 1e-18:
                r_case = float(np.clip(np.dot(pc_s, case_t_c) / math.sqrt(p_ss * case_t_ss), -1.0, 1.0))
            else:
                r_case = 0.0
        else:
            r_case = 0.0
        r_shift_mat[:, j] = lfc_sign * r_case
        if D_t >= 3:
            r_expr_mat[:, j] = _vectorized_pearson_rows(target_donor_expr, prop_dc[t_donors, s_idx])
        r_comb_mat[:, j] = np.maximum(r_shift_mat[:, j], r_expr_mat[:, j])

    meets_src = (ratios >= ratio_thr) & (r_comb_mat >= corr_thr)
    any_meets = np.any(meets_src, axis=1)

    # Choose top source cell type: highest-scoring qualifying source if any, else max-ratio source
    qual_score = np.where(meets_src, ratios * np.maximum(r_comb_mat, 0.01), -1.0)
    best_qual_j = np.argmax(qual_score, axis=1)
    best_ratio_j = np.argmax(ratios, axis=1)
    chosen_j = np.where(any_meets, best_qual_j, best_ratio_j)

    ar = np.arange(G)
    best_ratio = ratios[ar, chosen_j]
    best_r_shift = r_shift_mat[ar, chosen_j]
    best_r_expr = r_expr_mat[ar, chosen_j]
    best_corr = r_comb_mat[ar, chosen_j]

    ambient_flagged = valid_rows & putative_de & any_meets
    top_source_cell_type = [
        (ct_levels[source_indices[int(j)]] if (valid_rows[g] and best_ratio[g] > 0.0) else "")
        for g, j in enumerate(chosen_j)
    ]

    log_thr = max(math.log2(max(ratio_thr, 1.5)), 0.1)
    ratio_comp = np.clip(np.log2(np.maximum(best_ratio, 1.0)) / log_thr, 0.0, 2.0) * 0.5
    corr_comp = np.clip(best_corr, 0.0, 1.0)
    ambient_risk_score = np.where(valid_rows, np.clip(ratio_comp * corr_comp, 0.0, 1.0), np.nan)

    if np.any(~valid_rows):
        best_ratio = np.where(valid_rows, best_ratio, np.nan)
        best_corr = np.where(valid_rows, best_corr, np.nan)
        best_r_shift = np.where(valid_rows, best_r_shift, np.nan)
        best_r_expr = np.where(valid_rows, best_r_expr, np.nan)

    return {
        "ambient_flagged": ambient_flagged,
        "top_source_cell_type": top_source_cell_type,
        "source_to_target_ratio": best_ratio,
        "proportion_shift_corr": best_corr,
        "case_proportion_corr": best_r_shift,
        "expr_proportion_corr": best_r_expr,
        "ambient_risk_score": ambient_risk_score,
        "target_cell_type": ct_levels[t_idx],
        "donor_proportions": prop_dc,
        "donor_ids": donor_levels,
        "cell_types": ct_levels,
        "n_flagged": int(np.sum(ambient_flagged)),
    }


def _slice_chunk_as_csr(counts_obj: Any, start: int, end: int, is_anndata: bool) -> Any:
    """Slice gene rows `[start:end]` into a float64 `(chunk_G, N)` CSR matrix without full copy."""
    if is_anndata:
        sub = counts_obj.X[:, start:end]
        if _is_sparse_like(sub):
            csr = sub.T.tocsr()
        else:
            csr = _dense_to_csr(np.asarray(sub, dtype=np.float64).T)
    else:
        sub = _csr_slice_rows(counts_obj, slice(start, end)) if _is_sparse_like(counts_obj) else counts_obj[start:end]
        if _is_sparse_like(sub):
            csr = sub.tocsr() if hasattr(sub, "tocsr") else sub
        else:
            csr = _dense_to_csr(np.asarray(sub, dtype=np.float64))
    if csr.dtype != np.float64:
        csr = csr.astype(np.float64)
    return csr


def _compute_active_arm_supports_np(
    X_arr: np.ndarray,
    c_arr: np.ndarray,
    grp_inv: np.ndarray,
    K_grp: int,
    obs_weights: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    """Compute `(small_arm, large_arm, arm_eff)` matching `quickmaffs_sparse.cpp` Pass 5 EB shape caps."""
    if obs_weights is None:
        N_eff = float(X_arr.shape[0])
        w = np.ones(X_arr.shape[0], dtype=np.float64)
        design_load = _prediction_direction(X_arr, c_arr)
    else:
        w = np.asarray(obs_weights, dtype=np.float64).reshape(-1)
        N_eff = float(np.sum(w))
        sw = np.sqrt(np.maximum(w, 0.0))
        dl_w = _prediction_direction(X_arr * sw[:, None], c_arr)
        design_load = np.where(sw > 0.0, dl_w / np.where(sw > 0.0, sw, 1.0), 0.0)
    load_energy = float(np.sum(w * design_load * design_load))
    dl_pos = np.maximum(design_load, 0.0)
    dl_neg = np.maximum(-design_load, 0.0)
    total_pos_e = float(np.sum(w * dl_pos * dl_pos))
    total_neg_e = float(np.sum(w * dl_neg * dl_neg))
    side_thresh = 1e-12 * load_energy
    supports: list[float] = []
    for a, e in ((dl_pos, total_pos_e), (dl_neg, total_neg_e)):
        if e > side_thresh:
            m = float(np.sum(w * a))
            supports.append((m * m) / e)
    small_arm = min(supports, default=N_eff)
    large_arm = max(supports, default=0.0)
    arm_eff = np.full(K_grp, np.inf, dtype=np.float64)
    for k_idx in range(K_grp):
        km = grp_inv == k_idx
        if not np.any(km):
            continue
        wk = w[km]
        dp, dn = dl_pos[km], dl_neg[km]
        ep, en = float(np.sum(wk * dp * dp)), float(np.sum(wk * dn * dn))
        ak = np.inf
        if ep > 0.0 and total_pos_e > side_thresh:
            share = ep / total_pos_e
            if share > 1e-6:
                mp = float(np.sum(wk * dp))
                ak = min(ak, ((mp * mp) / ep) / share)
        if en > 0.0 and total_neg_e > side_thresh:
            share = en / total_neg_e
            if share > 1e-6:
                mn = float(np.sum(wk * dn))
                ak = min(ak, ((mn * mn) / en) / share)
        arm_eff[k_idx] = ak
    if not np.any(np.isfinite(arm_eff)):
        arm_eff[:] = small_arm
    return small_arm, large_arm, arm_eff


def fit_singlecell_cr2_chunked(
    counts_csr: Any,
    X: np.ndarray,
    contrast: np.ndarray,
    clusters: np.ndarray,
    *,
    chunk_size: int = 1000,
    groups: np.ndarray | str | None = None,
    norm_method: str = "unbiased",
    size_factors: np.ndarray | None = None,
    c_huber: float = 1.8,
    eb_small_n_threshold: float = 30.0,
    eb_mode: str = "upward_safe",
    allow_underdispersion: bool = False,
    gamma_scale: float = 0.25,
    n_threads: int = 0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    use_sample_weights: bool = False,
    max_iter: int = 50,
    tol: float = 1e-6,
    fast_moments: bool = True,
) -> dict[str, Any]:
    """Streaming chunked single-cell CR2 fit for 1M+ cell sparse/backed matrices with exact global EB.

    Streams ``counts_csr`` (any `scipy.sparse.csr_matrix`, `AnnData`-like, or row-sliceable
    backed matrix supporting `.shape` and `mat[start:end]`) in gene chunks of ``chunk_size``:
      - Pass 1: Computes exact global size factors in O(nnz) streaming chunks (if omitted).
      - Pass 2: Fits each chunk via ``fit_huber_nb_csr_native(..., eb_small_n_threshold=0.0)``
        so chunk boundaries never distort gene-level empirical Bayes moderation.
      - Pass 3: Applies exact abundance-stratified global Smyth (2004) EB variance moderation
        across all G genes combined + analytical scale propagation + BH FDR + Cauchy shrinkage,
        matching unchunked ``fit_singlecell_cr2(..., mode="cell_csr")``.
    """
    import math
    from ..multicontrast import _smyth_eb_parameters_pure, _student_t_two_sided_p

    if isinstance(chunk_size, (bool, np.bool_)) or not isinstance(chunk_size, (int, np.integer)) or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}.")
    csz = int(chunk_size)
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(f"eb_mode must be 'upward_safe', 'two_sided', or 'matrix_eb', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(
            f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}."
        )
    allow_underdispersion = bool(allow_underdispersion)
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)
    nm = normalize_norm_method(norm_method)

    is_ad = _is_anndata_like(counts_csr)
    if is_ad:
        N, G = int(counts_csr.X.shape[0]), int(counts_csr.X.shape[1])
    elif hasattr(counts_csr, "shape") and len(counts_csr.shape) == 2:
        G, N = int(counts_csr.shape[0]), int(counts_csr.shape[1])
    else:
        raise TypeError(
            "counts_csr must be a 2-D sparse matrix, AnnData-like object, or row-sliceable matrix."
        )

    X_arr = np.asarray(X, dtype=np.float64)
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    cl_arr = _validate_unit_ids(clusters, "clusters")
    if N < 1 or X_arr.ndim != 2 or X_arr.shape[0] != N or X_arr.shape[1] < 1:
        raise ValueError(f"X must be a 2D cell-level design of shape (N={N}, F>=1), got {X_arr.shape}.")
    F = X_arr.shape[1]
    if c_arr.shape != (F,):
        raise ValueError(f"contrast shape {c_arr.shape} must match F={F}.")
    if cl_arr.ndim != 1 or len(cl_arr) != N:
        raise ValueError(f"clusters length ({len(cl_arr)}) must match N={N} cells.")
    cl_uniq_ch, cl_inv_ch = factor_ids(cl_arr, "clusters")
    n_clusters = int(len(cl_uniq_ch))
    if n_clusters < 2:
        raise ValueError("clusters must contain at least 2 unique donors/clusters (got P < 2).")

    groups_in_arr: np.ndarray | None = None
    if isinstance(groups, str):
        if groups != "pooled":
            raise ValueError(f"groups must be None, 'pooled', or a 1-D array, got {groups!r}.")
    elif groups is not None:
        groups_in_arr = _validate_unit_ids(groups, "groups")
        if groups_in_arr.ndim != 1 or len(groups_in_arr) != N:
            raise ValueError(f"groups length ({len(groups_in_arr)}) must match N={N} cells.")

    grp_arr, auto_groups_used, _ = _resolve_groups_arg(
        groups, X_arr, c_arr.reshape(1, -1), c_huber
    )
    if grp_arr is not None:
        _, grp_inv = np.unique(grp_arr, return_inverse=True)
        K_grp = int(np.max(grp_inv)) + 1
    else:
        grp_inv = np.zeros(N, dtype=np.int64)
        K_grp = 1

    # ------------------------------------------------------------------
    # Pass 1: O(nnz) streaming global size factors (matches fit_singlecell_cr2)
    # ------------------------------------------------------------------
    if size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
        if len(sf) != N:
            raise ValueError(f"size_factors length ({len(sf)}) must match N={N} cells.")
        if not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
            raise ValueError("size_factors must be finite and strictly positive.")
    else:
        strata = groups_in_arr
        if strata is None and nm in ("unbiased", "mor"):
            direction = _prediction_direction(X_arr, c_arr)
            c_proj_cell = np.round((direction - direction.min()) / (np.ptp(direction) or 1.0), 6)
            u_c = np.unique(c_proj_cell)
            if 2 <= len(u_c) <= 6:
                strata = c_proj_cell

        # Precompute pool mapping (donor x stratum) without touching count matrix
        _, cl_codes = factor_ids(cl_arr, "clusters")
        if strata is not None:
            _, st_codes = factor_ids(strata, "strata")
            n_st = int(np.max(st_codes)) + 1
            raw_pool = cl_codes.astype(np.int64) * n_st + st_codes.astype(np.int64)
        else:
            raw_pool = cl_codes.astype(np.int64)
        _, cell_pool_gid = np.unique(raw_pool, return_inverse=True)
        M_pool = int(np.max(cell_pool_gid)) + 1 if N > 0 else 0
        pool_ncells = np.bincount(cell_pool_gid, minlength=M_pool).astype(np.float64)
        # Cap dense Y_pool allocation at M_pool <= 4096 so 1M singleton clusters stay O(N) RAM!
        use_pool_sf = nm in ("unbiased", "mor") and (4 <= M_pool <= 4096)

        cell_col_sum = np.zeros(N, dtype=np.float64)
        valid_rows_all = np.zeros(G, dtype=bool)
        expr_rows_all = np.zeros(G, dtype=bool)
        Y_pool = np.zeros((G, M_pool), dtype=np.float64) if use_pool_sf else None
        cell_gid_i32 = np.ascontiguousarray(cell_pool_gid, dtype=np.int32)
        lib_sp = _load_sparse_lib() if use_pool_sf else None

        for start in range(0, G, csz):
            end = min(start + csz, G)
            chunk = _slice_chunk_as_csr(counts_csr, start, end, is_ad)
            v_c = _valid_csr_rows(chunk)
            valid_rows_all[start:end] = v_c
            expr_rows_all[start:end] = _csr_expressed_rows(chunk)
            if not np.any(v_c):
                continue
            chunk_v = chunk if bool(np.all(v_c)) else _csr_slice_rows(chunk, v_c)
            nz = chunk_v.data > 0.0
            if np.any(nz):
                cell_col_sum += np.bincount(
                    chunk_v.indices[nz], weights=chunk_v.data[nz], minlength=N
                )
            if use_pool_sf and Y_pool is not None:
                cG = end - start
                if lib_sp is not None:
                    indptr, indices, data = _csr_c_buffers(chunk)
                    out_p = np.zeros((cG, M_pool), dtype=np.float64)
                    rc = lib_sp.quickmaffs_pseudobulk_csr_f64(
                        indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                        indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        data.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        int(cG),
                        int(N),
                        cell_gid_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        int(M_pool),
                        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    )
                    if rc != 0:
                        raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status {rc}")
                    Y_pool[start:end] = out_p
                else:
                    Y_pool[start:end] = _csr_aggregate_cols(chunk, cell_pool_gid, M_pool)

        log_lib = np.zeros(N, dtype=np.float64)
        pos_cell = cell_col_sum > 0.0
        log_lib[pos_cell] = np.log(cell_col_sum[pos_cell])
        lib_cell = np.exp(log_lib - float(np.mean(log_lib))) if N > 0 else log_lib

        if use_pool_sf and Y_pool is not None and int(np.count_nonzero(valid_rows_all & expr_rows_all)) >= 30:
            Yv_pool = Y_pool[valid_rows_all]
            sf_pool = (
                dispersion_unbiased_size_factors(Yv_pool)
                if nm == "unbiased"
                else median_of_ratios_size_factors(Yv_pool)
            )
            per_cell_pool = sf_pool / np.maximum(pool_ncells, 1.0)
            # O(N) vectorized grouped mean (avoids O(M_pool * N) scan!)
            pool_mean_lc = np.bincount(cell_pool_gid, weights=lib_cell, minlength=M_pool) / np.maximum(
                pool_ncells, 1.0
            )
            sf = per_cell_pool[cell_pool_gid] * (
                lib_cell / np.maximum(pool_mean_lc[cell_pool_gid], 1e-18)
            )
            log_sf = np.log(sf)
            sf = np.exp(log_sf - float(np.mean(log_sf)))
        elif nm == "mor":
            # Exact sparse median-of-ratios fallback matching unchunked fit_singlecell_cr2!
            chunks_mor = [
                _slice_chunk_as_csr(counts_csr, s, min(s + csz, G), is_ad) for s in range(0, G, csz)
            ]
            csr_mor = _vstack_csr(chunks_mor, N)
            sf = sparse_median_of_ratios_size_factors(csr_mor)
        else:
            sf = lib_cell

    log_off = np.log(sf)
    log_off = log_off - float(np.mean(log_off))

    # ------------------------------------------------------------------
    # Pass 2: Chunked native CSR CR2 fit with EB disabled (`eb_small_n_threshold=0.0`)
    #         + O(P^2) streaming cluster-score Gram accumulation!
    # ------------------------------------------------------------------
    if use_sample_weights and G > csz:
        import warnings

        warnings.warn(
            "use_sample_weights=True in fit_singlecell_cr2_chunked estimates sample weights "
            "per chunk; set use_sample_weights=False (default) for chunk-invariant cell_csr parity.",
            UserWarning,
            stacklevel=2,
        )

    out_beta = np.zeros((G, F), dtype=np.float64)
    out_lfc = np.zeros(G, dtype=np.float64)
    out_se = np.full(G, 1e6, dtype=np.float64)
    out_se_model = np.full(G, 1e6, dtype=np.float64)
    out_t = np.zeros(G, dtype=np.float64)
    out_df = np.ones(G, dtype=np.float64)
    out_p = np.ones(G, dtype=np.float64)
    out_phi = np.zeros((G, K_grp), dtype=np.float64)
    out_testable = np.zeros(G, dtype=bool)
    out_conv = np.ones(G, dtype=bool)
    out_niter = np.zeros(G, dtype=np.int64)
    out_sw = np.ones(N, dtype=np.float64)

    var_sand_raw = np.full(G, 1e12, dtype=np.float64)
    mean_mu = np.zeros(G, dtype=np.float64)
    poisson_var = np.zeros(G, dtype=np.float64)
    is_separated = np.zeros(G, dtype=bool)
    df_raw = np.ones(G, dtype=np.float64)
    max_cl_lev_all = np.zeros(G, dtype=np.float64)

    has_clusters = n_clusters < N
    p_gram = n_clusters if has_clusters else N
    score_gram_tot: np.ndarray | None = (
        np.zeros((p_gram, p_gram), dtype=np.float64) if (eb_mode == "matrix_eb" and 2 <= p_gram <= 8192) else None
    )
    diag_norm_tot = 0.0
    n_gram_tot = 0

    cl_sizes_ch = np.bincount(cl_inv_ch, minlength=n_clusters)
    cluster_rho_eff = 0.0
    w_per_cl_eff: np.ndarray | None = None
    if has_clusters and G > 0:
        cluster_rho_eff, w_per_cl_eff = _estimate_csr_working_exchangeable_weights(
            (_slice_chunk_as_csr(counts_csr, s, min(s + csz, G), is_ad) for s in range(0, G, csz)),
            X_arr, log_off, c_arr, cl_inv_ch, n_clusters, cl_sizes_ch, c_huber, fast_moments, n_threads,
        )
    if w_per_cl_eff is not None and use_sample_weights:
        warnings.warn(
            "use_sample_weights=True is ignored when working-exchangeable cluster weights "
            "are active for imbalanced clusters in fit_singlecell_cr2_chunked.",
            UserWarning,
            stacklevel=2,
        )

    lib_sp_ch = _load_sparse_lib()
    use_native_w_ch = (
        w_per_cl_eff is not None
        and lib_sp_ch is not None
        and hasattr(lib_sp_ch, "quickmaffs_fit_huber_nb_csr_f64_v7")
    )
    w_obs_ch = (
        np.ascontiguousarray(w_per_cl_eff[cl_inv_ch], dtype=np.float64)
        if w_per_cl_eff is not None
        else None
    )
    cl_dom_ok_ch = True
    max_eig_cl_ch: float | None = None
    if has_clusters and G > 0 and (w_per_cl_eff is None or use_native_w_ch):
        cl_dom_ok_ch, max_eig_cl_ch = _check_singlecell_cluster_leverage(
            X_arr, c_arr, cl_inv_ch, n_clusters, obs_w=(w_obs_ch if use_native_w_ch else None)
        )

    n_chunks = 0
    for start in range(0, G, csz):
        end = min(start + csz, G)
        n_chunks += 1
        chunk = _slice_chunk_as_csr(counts_csr, start, end, is_ad)
        if w_per_cl_eff is not None and use_native_w_ch:
            fit_c = fit_huber_nb_csr_native(
                counts_csr=chunk,
                X=X_arr,
                log_offset=log_off,
                contrast=c_arr,
                groups=grp_arr,
                clusters=cl_arr,
                c_huber=c_huber,
                use_sample_weights=False,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=0.0,
                n_threads=n_threads,
                fast_moments=fast_moments,
                eb_mode="upward_safe" if eb_mode == "matrix_eb" else eb_mode,
                allow_underdispersion=allow_underdispersion,
                return_streaming_stats=True,
                return_score_gram=(eb_mode == "matrix_eb"),
                obs_weights=w_obs_ch,
            )
            if not cl_dom_ok_ch:
                _neutralize_unreplicated_csr_fit(fit_c, _valid_csr_rows(chunk))
            max_cl_lev_all[start:end] = fit_c["max_cl_lev"]
        elif w_per_cl_eff is not None:
            fit_c = _fit_weighted_csr_via_streaming(
                csr=chunk,
                X_arr=X_arr,
                log_off=log_off,
                c_arr=c_arr,
                cl_inv=cl_inv_ch,
                P=n_clusters,
                groups_eff=grp_arr,
                cluster_rho_eff=cluster_rho_eff,
                w_per_cl_eff=w_per_cl_eff,
                c_huber=c_huber,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=0.0,
                eb_mode=eb_mode,
                allow_underdispersion=allow_underdispersion,
                n_threads=n_threads,
                fast_moments=fast_moments,
                return_streaming_stats=True,
            )
            max_cl_lev_all[start:end] = fit_c["max_cl_lev"]
        else:
            fit_c = fit_huber_nb_csr_native(
                counts_csr=chunk,
                X=X_arr,
                log_offset=log_off,
                contrast=c_arr,
                groups=grp_arr,
                clusters=cl_arr,
                c_huber=c_huber,
                use_sample_weights=use_sample_weights,
                max_iter=max_iter,
                tol=tol,
                eb_small_n_threshold=0.0,
                n_threads=n_threads,
                fast_moments=fast_moments,
                eb_mode="upward_safe" if eb_mode == "matrix_eb" else eb_mode,
                allow_underdispersion=allow_underdispersion,
                return_streaming_stats=True,
                return_score_gram=(eb_mode == "matrix_eb"),
            )
            if not cl_dom_ok_ch:
                _neutralize_unreplicated_csr_fit(fit_c, _valid_csr_rows(chunk))
        out_beta[start:end] = fit_c["beta"]
        out_lfc[start:end] = fit_c["lfc_log2"]
        out_se[start:end] = fit_c["se_log2"]
        out_se_model[start:end] = fit_c["se_model_log2"]
        out_t[start:end] = fit_c["t_stat"]
        out_df[start:end] = fit_c["df_eff"]
        out_p[start:end] = fit_c["p_raw"]
        out_phi[start:end] = fit_c["phi_group"]
        out_testable[start:end] = fit_c["testable"]
        out_conv[start:end] = fit_c["converged"]
        out_niter[start:end] = fit_c["n_iter"]
        out_sw = fit_c["sample_weights"]

        var_sand_raw[start:end] = fit_c["var_sand_raw"]
        mean_mu[start:end] = fit_c["mean_mu"]
        poisson_var[start:end] = fit_c["poisson_var"]
        is_separated[start:end] = fit_c["is_separated"]
        df_raw[start:end] = fit_c["df_raw"]
        if score_gram_tot is not None and fit_c["score_gram_sum"] is not None:
            score_gram_tot += fit_c["score_gram_sum"]
            diag_norm_tot += float(fit_c["score_gram_diag_norm_sum"])
            n_gram_tot += int(fit_c["score_gram_n_genes"])

    # ------------------------------------------------------------------
    # Pass 3: Exact global EB moderation ('matrix_eb' / 'upward_safe' / 'two_sided')
    # ------------------------------------------------------------------
    matrix_eb_info = _apply_global_eb_singlecell(
        out_lfc=out_lfc,
        out_se=out_se,
        out_se_model=out_se_model,
        out_t=out_t,
        out_df=out_df,
        out_p=out_p,
        out_phi=out_phi,
        out_testable=out_testable,
        var_sand_raw=var_sand_raw,
        mean_mu=mean_mu,
        poisson_var=poisson_var,
        is_separated=is_separated,
        df_raw=df_raw,
        X_arr=X_arr,
        c_arr=c_arr,
        grp_inv=grp_inv,
        K_grp=K_grp,
        n_clusters=n_clusters,
        has_clusters=has_clusters,
        eb_small_n_threshold=eb_small_n_threshold,
        eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion,
        score_gram_sum=score_gram_tot,
        score_gram_diag_norm_sum=diag_norm_tot,
        score_gram_n_genes=n_gram_tot,
        max_cluster_leverage=(
            (max_cl_lev_all if w_per_cl_eff is not None else max_eig_cl_ch) if has_clusters else None
        ),
    )

    fit_global: dict[str, Any] = {
        "beta": out_beta,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "phi_group": out_phi,
        "sample_weights": out_sw,
        "testable": out_testable,
        "converged": out_conv,
        "n_iter": out_niter,
        "n_clusters": np.array([n_clusters], dtype=np.int64),
    }
    if grp_arr is not None:
        fit_global["groups_effective"] = grp_inv.astype(np.int64)
    if w_per_cl_eff is not None:
        fit_global["cluster_weights"] = w_per_cl_eff[cl_inv_ch]
        fit_global["cluster_rho"] = float(cluster_rho_eff)
    if eb_mode == "matrix_eb":
        fit_global["matrix_eb_info"] = matrix_eb_info

    p_comp = fit_global["p_raw"]
    q_comp = _bh_adjust_testable(p_comp, out_testable)

    class _RowCSRAccessor:
        """Genes-by-cells row accessor so `scale_propagate_from_fit` handles AnnData & backed matrices."""
        def __init__(self, obj: Any, ad_flag: bool, g_cnt: int, n_cnt: int):
            self._obj = obj
            self._is_ad = ad_flag
            self.shape = (g_cnt, n_cnt)

        def __getitem__(self, key: Any):
            if isinstance(key, slice):
                s = 0 if key.start is None else int(key.start)
                e = self.shape[0] if key.stop is None else int(key.stop)
                return _slice_chunk_as_csr(self._obj, s, e, self._is_ad)
            g_i = int(key)
            return _slice_chunk_as_csr(self._obj, g_i, g_i + 1, self._is_ad)

    row_accessor = _RowCSRAccessor(counts_csr, is_ad, G, N)
    sc, gamma_star = scale_propagate_from_fit(
        fit_global, row_accessor, X_arr, c_arr, gamma_scale, mu_scale_shift, lfc_threshold, n_threads
    )
    q_scale = _bh_adjust_testable(sc["p_scale"], out_testable)
    shrink = adaptive_cauchy_shrinkage(
        sc["lfc_adjusted_log2"], sc["se_total_log2"], lfc_threshold=lfc_threshold, testable=out_testable
    )
    lfc_shrunk = np.where(out_testable | (~np.isfinite(p_comp)), shrink["lfc_shrunk_log2"], 0.0)
    emp_null = efron_empirical_null(p_comp, fit_global["lfc_log2"], testable=out_testable)

    out_chunked: dict[str, Any] = {
        "mode_selected": "cell_csr_chunked",
        "lfc_log2": sc["lfc_adjusted_log2"],
        "lfc_shrunk_log2": lfc_shrunk,
        "se_comp_log2": sc["se_comp_log2"],
        "se_total_log2": sc["se_total_log2"],
        "df_eff": fit_global["df_eff"],
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": sc["p_scale"],
        "q_scale": q_scale,
        "s_value": shrink["s_value"],
        "gamma_scale": gamma_scale,
        "gamma_star": gamma_star,
        "empirical_null": emp_null,
        "size_factors": sf,
        "n_clusters": int(n_clusters),
        "chunk_size": int(csz),
        "n_chunks": int(n_chunks),
        "groups_auto_inferred": bool(auto_groups_used),
        "fit": fit_global,
    }
    if w_per_cl_eff is not None:
        out_chunked["cluster_rho"] = float(cluster_rho_eff)
    if eb_mode == "matrix_eb":
        out_chunked["matrix_eb_info"] = matrix_eb_info
    return out_chunked


# =============================================================================
# 1-Pass Cell-Major Moment-Compressed 100M-Cell Streaming Engine
# =============================================================================


def _validate_cell_major_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_genes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    ip_raw = np.asarray(indptr)
    if ip_raw.ndim != 1 or ip_raw.size < 1:
        raise ValueError(f"indptr must be a 1-D array with length >= 1, got shape {ip_raw.shape}.")
    if ip_raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"CSR indptr must have an integer dtype, got {ip_raw.dtype}.")
    ip = np.ascontiguousarray(ip_raw, dtype=np.int64)
    n_cells = int(ip.size - 1)
    nnz = int(ip[-1])
    if int(ip[0]) != 0 or nnz < 0:
        raise ValueError("CSR indptr must start at 0 with non-negative total nnz.")
    if n_cells > 0 and np.any(ip[1:] < ip[:-1]):
        raise ValueError("CSR indptr must be monotonically non-decreasing.")
    idx_raw = np.asarray(indices)
    if idx_raw.ndim != 1 or idx_raw.size < nnz:
        raise ValueError(f"CSR indices length ({idx_raw.size}) is smaller than indptr[-1] ({nnz}).")
    if idx_raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"CSR indices must have an integer dtype, got {idx_raw.dtype}.")
    if nnz > 0:
        idx_slice = idx_raw[:nnz]
        idx_min = int(np.min(idx_slice))
        idx_max = int(np.max(idx_slice))
        if idx_min < 0 or idx_max >= n_genes:
            raise ValueError(f"CSR gene indices out of bounds for n_genes={n_genes} (min={idx_min}, max={idx_max}).")
        if idx_max >= (1 << 31):
            raise OverflowError(
                f"CSR gene index {idx_max} exceeds int32 maximum ({(1 << 31) - 1})."
            )
    idx = np.ascontiguousarray(idx_raw[:nnz], dtype=np.int32)
    dat_raw = np.asarray(data, dtype=np.float64)
    if dat_raw.ndim != 1 or dat_raw.size < nnz:
        raise ValueError(f"CSR data length ({dat_raw.size}) is smaller than indptr[-1] ({nnz}).")
    dat = np.ascontiguousarray(dat_raw[:nnz], dtype=np.float64)
    return ip, idx, dat, n_cells


def _validate_bin_ids(bin_ids: Any, n_cells: int, n_bins: int) -> np.ndarray:
    """Validate bin IDs in full integer precision before narrowing to int32."""
    b_raw = np.asarray(bin_ids).reshape(-1)
    if b_raw.shape != (n_cells,):
        raise ValueError(f"bin_ids length ({b_raw.shape[0]}) must match n_cells ({n_cells}).")
    if b_raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"bin_ids must have an integer dtype, got {b_raw.dtype}.")
    if n_cells == 0:
        return np.zeros(0, dtype=np.int32)
    if b_raw.dtype.kind == "u":
        if int(np.max(b_raw)) >= n_bins:
            raise ValueError(f"bin_ids value {int(np.max(b_raw))} out of bounds for n_bins={n_bins}.")
        if n_bins > (1 << 31) - 1:
            raise OverflowError(f"n_bins ({n_bins}) exceeds int32 maximum.")
        return np.ascontiguousarray(b_raw, dtype=np.int32)
    b_i64 = np.asarray(b_raw, dtype=np.int64)
    b_max = int(np.max(b_i64))
    if b_max >= n_bins:
        raise ValueError(f"bin_ids value {b_max} out of bounds for n_bins={n_bins}.")
    if n_bins > (1 << 31) - 1:
        raise OverflowError(f"n_bins ({n_bins}) exceeds int32 maximum.")
    # Clamp all negative skip markers to -1 before int32 conversion (prevents -2**32 -> 0 wrap!)
    b_norm = np.where(b_i64 < 0, -1, b_i64)
    return np.ascontiguousarray(b_norm, dtype=np.int32)


def _validate_accumulator_out(
    out: dict[str, Any],
    M: int,
    G: int,
    inputs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Strictly validate caller-provided accumulator buffers (shape, native dtype, C-contiguous, writable, non-overlapping)."""
    req_specs = (
        ("n_cells", (M,), np.dtype("=i8")),
        ("sum_lib", (M,), np.dtype("=f8")),
        ("sum_log_lib", (M,), np.dtype("=f8")),
        ("sum_lib2", (M,), np.dtype("=f8")),
        ("sum_y", (M, G), np.dtype("=f8")),
        ("sum_y2", (M, G), np.dtype("=f8")),
    )
    arrs: list[np.ndarray] = []
    for key, exp_shape, exp_dtype in req_specs:
        if key not in out or not isinstance(out[key], np.ndarray):
            raise ValueError(f"out[{key!r}] must be a numpy.ndarray.")
        arr = out[key]
        if arr.shape != exp_shape:
            raise ValueError(f"out[{key!r}] shape {arr.shape} does not match expected {exp_shape}.")
        if arr.dtype != exp_dtype:
            raise ValueError(f"out[{key!r}] dtype {arr.dtype} must be native {exp_dtype}.")
        if not (arr.flags["C_CONTIGUOUS"] and arr.flags["WRITEABLE"]):
            raise ValueError(f"out[{key!r}] must be C-contiguous and writable.")
        arrs.append(arr)
    out_nnz = out.get("nnz")
    if out_nnz is not None:
        if not isinstance(out_nnz, np.ndarray):
            raise ValueError("out['nnz'] must be a numpy.ndarray or None.")
        if out_nnz.shape != (M, G):
            raise ValueError(f"out['nnz'] shape {out_nnz.shape} does not match expected ({M}, {G}).")
        if out_nnz.dtype != np.dtype("=i8"):
            raise ValueError(f"out['nnz'] dtype {out_nnz.dtype} must be native int64.")
        if not (out_nnz.flags["C_CONTIGUOUS"] and out_nnz.flags["WRITEABLE"]):
            raise ValueError("out['nnz'] must be C-contiguous and writable.")
        arrs.append(out_nnz)

    # Check pairwise non-overlap across output buffers and against input buffers
    for i in range(len(arrs)):
        if arrs[i].size == 0:
            continue
        for j in range(i + 1, len(arrs)):
            if arrs[j].size > 0 and np.shares_memory(arrs[i], arrs[j]):
                raise ValueError("Caller-provided out accumulator arrays must not share memory.")
        for inp in inputs:
            if inp.size > 0 and np.shares_memory(arrs[i], inp):
                raise ValueError("Caller-provided out accumulator arrays must not alias input arrays.")

    return arrs[0], arrs[1], arrs[2], arrs[3], arrs[4], arrs[5], out_nnz


def _cell_major_bin_accumulate_numpy(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_cells: int,
    n_genes: int,
    bin_ids: np.ndarray,
    cell_lib_sizes: np.ndarray | None,
    n_bins: int,
    out_n_cells: np.ndarray,
    out_sum_lib: np.ndarray,
    out_sum_log_lib: np.ndarray,
    out_sum_lib2: np.ndarray,
    out_sum_y: np.ndarray,
    out_sum_y2: np.ndarray,
    out_nnz: np.ndarray | None,
) -> None:
    """Exact pure-NumPy fallback matching `quickmaffs_cell_major_bin_accumulate_f64` to < 1e-12."""
    if n_cells == 0:
        return
    active_mask = bin_ids >= 0
    if not np.any(active_mask):
        return
    b_act = bin_ids[active_mask].astype(np.int64, copy=False)
    if int(np.max(b_act)) >= n_bins:
        raise ValueError(f"bin_ids value {int(np.max(b_act))} out of bounds for n_bins={n_bins}.")

    nnz = int(indptr[n_cells])
    row_counts = np.diff(indptr)

    if cell_lib_sizes is not None:
        libs = cell_lib_sizes
        if np.any(~np.isfinite(libs[active_mask]) | (libs[active_mask] < 0.0)):
            raise ValueError("cell_lib_sizes for active cells must be finite and non-negative.")
    else:
        libs = np.zeros(n_cells, dtype=np.float64)

    # Extract active non-zeros and canonicalize unsorted / non-adjacent duplicates BEFORE squaring & lib inference
    r_m = np.empty(0, dtype=np.int64)
    b_m = np.empty(0, dtype=np.int64)
    g_m = np.empty(0, dtype=np.int64)
    v_m = np.empty(0, dtype=np.float64)
    bad_m = np.empty(0, dtype=bool)
    good_m = np.empty(0, dtype=bool)

    if nnz > 0:
        row_ids = np.repeat(np.arange(n_cells, dtype=np.int64), row_counts)
        keep_nz = active_mask[row_ids]
        if np.any(keep_nz):
            r_nz = row_ids[keep_nz]
            b_nz = bin_ids[r_nz].astype(np.int64, copy=False)
            g_nz = indices[keep_nz].astype(np.int64, copy=False)
            v_nz = data[keep_nz]

            bad_v = (~np.isfinite(v_nz)) | (v_nz < 0.0)
            good_v = ~bad_v

            # Detect unsorted or duplicate (row, gene) pairs (non-adjacent duplicates caught via lexsort!)
            not_canon = r_nz.size > 1 and bool(np.any((r_nz[1:] == r_nz[:-1]) & (g_nz[1:] <= g_nz[:-1])))
            if not_canon:
                order = np.lexsort((g_nz, r_nz))
                r_nz = r_nz[order]
                b_nz = b_nz[order]
                g_nz = g_nz[order]
                v_nz = v_nz[order]
                bad_v = bad_v[order]
                good_v = good_v[order]
                if np.any((r_nz[1:] == r_nz[:-1]) & (g_nz[1:] == g_nz[:-1])):
                    is_new = np.concatenate(([True], (r_nz[1:] != r_nz[:-1]) | (g_nz[1:] != g_nz[:-1])))
                    starts = np.flatnonzero(is_new)
                    r_m = r_nz[starts]
                    b_m = b_nz[starts]
                    g_m = g_nz[starts]
                    bad_m = np.maximum.reduceat(bad_v.astype(np.int8), starts) > 0
                    v_clean = np.where(good_v, v_nz, 0.0)
                    v_m = np.add.reduceat(v_clean, starts)
                    good_m = ~bad_m
                else:
                    r_m, b_m, g_m, v_m, bad_m, good_m = r_nz, b_nz, g_nz, v_nz, bad_v, good_v
            else:
                r_m, b_m, g_m, v_m, bad_m, good_m = r_nz, b_nz, g_nz, v_nz, bad_v, good_v

            if cell_lib_sizes is None and np.any(good_m):
                pos_ok = good_m & (v_m > 0.0)
                if np.any(pos_ok):
                    libs = np.bincount(
                        r_m[pos_ok], weights=v_m[pos_ok], minlength=n_cells
                    ).astype(np.float64)

    out_n_cells += np.bincount(b_act, minlength=n_bins).astype(np.int64)
    libs_act = libs[active_mask]
    out_sum_lib += np.bincount(b_act, weights=libs_act, minlength=n_bins)
    pos_lib = libs_act > 0.0
    if np.any(pos_lib):
        b_pl = b_act[pos_lib]
        l_pl = libs_act[pos_lib]
        out_sum_log_lib += np.bincount(b_pl, weights=np.log(l_pl), minlength=n_bins)
        out_sum_lib2 += np.bincount(b_pl, weights=l_pl * l_pl, minlength=n_bins)

    if n_genes == 0 or r_m.size == 0:
        return

    if np.any(good_m):
        bg = b_m[good_m]
        gg = g_m[good_m]
        vg = v_m[good_m]
        flat = bg * int(n_genes) + gg
        total_slots = int(n_bins) * int(n_genes)
        if total_slots <= 8_000_000:
            out_sum_y.ravel()[:] += np.bincount(flat, weights=vg, minlength=total_slots)
            out_sum_y2.ravel()[:] += np.bincount(flat, weights=vg * vg, minlength=total_slots)
            if out_nnz is not None:
                pos_g = vg > 0.0
                if np.any(pos_g):
                    out_nnz.ravel()[:] += np.bincount(flat[pos_g], minlength=total_slots).astype(np.int64)
        else:
            np.add.at(out_sum_y.ravel(), flat, vg)
            np.add.at(out_sum_y2.ravel(), flat, vg * vg)
            if out_nnz is not None:
                pos_g = vg > 0.0
                if np.any(pos_g):
                    np.add.at(out_nnz.ravel(), flat[pos_g], 1)

    if np.any(bad_m):
        out_sum_y[b_m[bad_m], g_m[bad_m]] = np.nan
        out_sum_y2[b_m[bad_m], g_m[bad_m]] = np.nan


def cell_major_bin_accumulate(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    n_genes: int,
    bin_ids: np.ndarray,
    n_bins: int,
    *,
    cell_lib_sizes: np.ndarray | None = None,
    n_threads: int = 0,
    use_native: bool = True,
    track_nnz: bool = False,
    out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Accumulate cell-major CSR sufficient statistics into `n_bins` buckets in one pass.

    Accumulates in-place into ``out`` (allocated if ``None``):
      - ``n_cells``: ``int64[n_bins]``
      - ``sum_lib``, ``sum_log_lib``, ``sum_lib2``: ``float64[n_bins]``
      - ``sum_y``, ``sum_y2``: ``float64[n_bins, n_genes]`` (row ``b`` is bucket ``b``; ``.T`` is ``G x M``)
      - ``nnz``: ``int64[n_bins, n_genes]`` if ``track_nnz=True`` else ``None``
    """
    G = int(n_genes)
    M = int(n_bins)
    if G < 0 or M < 0:
        raise ValueError(f"n_genes ({G}) and n_bins ({M}) must be non-negative.")
    ip, idx, dat, n_cells = _validate_cell_major_csr(indptr, indices, data, G)
    bids = _validate_bin_ids(bin_ids, n_cells, M)

    libs_c: np.ndarray | None = None
    if cell_lib_sizes is not None:
        libs_c = np.ascontiguousarray(cell_lib_sizes, dtype=np.float64).reshape(-1)
        if libs_c.shape != (n_cells,):
            raise ValueError(f"cell_lib_sizes length ({libs_c.shape[0]}) must match n_cells ({n_cells}).")

    inp_tuple: tuple[np.ndarray, ...] = (ip, idx, dat, bids) + ((libs_c,) if libs_c is not None else ())
    if out is None:
        out = {
            "n_cells": np.zeros(M, dtype=np.int64),
            "sum_lib": np.zeros(M, dtype=np.float64),
            "sum_log_lib": np.zeros(M, dtype=np.float64),
            "sum_lib2": np.zeros(M, dtype=np.float64),
            "sum_y": np.zeros((M, G), dtype=np.float64),
            "sum_y2": np.zeros((M, G), dtype=np.float64),
            "nnz": np.zeros((M, G), dtype=np.int64) if track_nnz else None,
        }
        out_n_cells = out["n_cells"]
        out_sum_lib = out["sum_lib"]
        out_sum_log_lib = out["sum_log_lib"]
        out_sum_lib2 = out["sum_lib2"]
        out_sum_y = out["sum_y"]
        out_sum_y2 = out["sum_y2"]
        out_nnz = out["nnz"]
    else:
        (
            out_n_cells,
            out_sum_lib,
            out_sum_log_lib,
            out_sum_lib2,
            out_sum_y,
            out_sum_y2,
            out_nnz,
        ) = _validate_accumulator_out(out, M, G, inp_tuple)

    if n_cells == 0 or M == 0:
        return out

    lib = _load_sparse_lib() if use_native else None
    if lib is not None and hasattr(lib, "quickmaffs_cell_major_bin_accumulate_f64"):
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        lib_ptr = libs_c.ctypes.data_as(c_f64_p) if libs_c is not None else c_f64_p()
        nnz_ptr = out_nnz.ctypes.data_as(c_i64_p) if out_nnz is not None else c_i64_p()
        sy_ptr = out_sum_y.ctypes.data_as(c_f64_p) if G > 0 else c_f64_p()
        sy2_ptr = out_sum_y2.ctypes.data_as(c_f64_p) if G > 0 else c_f64_p()
        rc = lib.quickmaffs_cell_major_bin_accumulate_f64(
            ip.ctypes.data_as(c_i64_p),
            idx.ctypes.data_as(c_i32_p),
            dat.ctypes.data_as(c_f64_p),
            int(n_cells),
            int(G),
            bids.ctypes.data_as(c_i32_p),
            lib_ptr,
            int(M),
            int(n_threads),
            out_n_cells.ctypes.data_as(c_i64_p),
            out_sum_lib.ctypes.data_as(c_f64_p),
            out_sum_log_lib.ctypes.data_as(c_f64_p),
            out_sum_lib2.ctypes.data_as(c_f64_p),
            sy_ptr,
            sy2_ptr,
            nnz_ptr,
        )
        if rc == -2:
            raise OverflowError("Integer or allocation size overflow in cell-major bin accumulator.")
        if rc == -3:
            raise ValueError(f"bin_ids contains value >= n_bins ({M}).")
        if rc == -4:
            raise ValueError("Invalid CSR structure or out-of-bounds gene index in cell-major batch.")
        if rc == -5:
            raise ValueError("cell_lib_sizes for active cells must be finite and non-negative.")
        if rc != 0:
            raise RuntimeError(f"quickmaffs_cell_major_bin_accumulate_f64 failed with status {rc}.")
    else:
        _cell_major_bin_accumulate_numpy(
            ip, idx, dat, n_cells, G, bids, libs_c, M,
            out_n_cells, out_sum_lib, out_sum_log_lib, out_sum_lib2,
            out_sum_y, out_sum_y2, out_nnz,
        )
    return out


def _extract_obs_column(obs_like: Any, col: str) -> Any:
    if isinstance(obs_like, Mapping):
        if col in obs_like:
            return obs_like[col]
        raise KeyError(f"Column {col!r} not found in obs mapping (available: {list(obs_like.keys())[:10]}).")
    if hasattr(obs_like, "columns") and col in obs_like.columns:
        v = obs_like[col]
        return v.to_numpy() if hasattr(v, "to_numpy") else np.asarray(v)
    if isinstance(obs_like, np.ndarray) and obs_like.dtype.names and col in obs_like.dtype.names:
        return obs_like[col]
    try:
        v = obs_like[col]
        return v.to_numpy() if hasattr(v, "to_numpy") else np.asarray(v)
    except Exception as exc:
        raise KeyError(f"Column {col!r} not found in obs object of type {type(obs_like).__name__}.") from exc


def _as_cells_by_genes_csr_buffers(mat: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Convert a cell-major `(n_cells, G)` sparse or dense matrix into validated CSR buffers (zero SciPy).

    Raw CSR indices and data are validated in full precision BEFORE narrowing so negative or
    non-finite entries in duplicate coordinates (e.g. ``[-1, 3]``) are never masked by ``sum_duplicates()``.
    """
    if _is_sparse_like(mat):
        csr = mat.tocsr() if hasattr(mat, "tocsr") else mat
        n_c, n_g = int(csr.shape[0]), int(csr.shape[1])
        ip, idx, dat, n_c_val = _validate_cell_major_csr(csr.indptr, csr.indices, csr.data, n_g)
        if n_c_val != n_c:
            raise ValueError(f"CSR indptr cell count ({n_c_val}) disagrees with matrix shape ({n_c}, {n_g}).")
        return ip, idx, dat, n_c, n_g
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Cell-major chunk matrix must be 2-D (n_cells, G), got shape {arr.shape}.")
    csr = _dense_to_csr(arr)
    return csr.indptr, csr.indices, csr.data, int(arr.shape[0]), int(arr.shape[1])


def _parse_cell_major_chunk(
    chunk: Any,
    *,
    n_genes_hint: int | None,
    donor_col: str,
    stratum_col: str | None,
    lib_size_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Normalize any supported cell-major chunk into validated `(indptr, indices, data, donors, strata, libs, G)`."""
    if _is_anndata_like(chunk):
        ip, idx, dat, _, n_g = _as_cells_by_genes_csr_buffers(chunk.X)
        donors = _extract_obs_column(chunk.obs, donor_col)
        strata = _extract_obs_column(chunk.obs, stratum_col) if stratum_col is not None else None
        libs = _extract_obs_column(chunk.obs, lib_size_col) if lib_size_col is not None else None
    elif isinstance(chunk, Mapping):
        if "X" in chunk and "obs" in chunk:
            ip, idx, dat, _, n_g = _as_cells_by_genes_csr_buffers(chunk["X"])
            donors = _extract_obs_column(chunk["obs"], donor_col)
            strata = _extract_obs_column(chunk["obs"], stratum_col) if stratum_col is not None else None
            libs = _extract_obs_column(chunk["obs"], lib_size_col) if lib_size_col is not None else None
        elif "indptr" in chunk and "indices" in chunk and "data" in chunk:
            n_g_val = chunk.get("n_genes", n_genes_hint)
            if n_g_val is None:
                raise ValueError("n_genes must be provided when streaming raw CSR dict chunks.")
            n_g = int(n_g_val)
            ip, idx, dat, _ = _validate_cell_major_csr(chunk["indptr"], chunk["indices"], chunk["data"], n_g)
            donors = chunk["donor_ids"]
            strata = chunk.get("stratum_ids")
            libs = chunk.get("cell_lib_sizes")
        else:
            raise ValueError("Mapping chunk must contain either ('X', 'obs') or ('indptr', 'indices', 'data', 'donor_ids').")
    elif isinstance(chunk, (tuple, list)):
        ln = len(chunk)
        if ln == 2:
            X_ch, obs_ch = chunk
            ip, idx, dat, _, n_g = _as_cells_by_genes_csr_buffers(X_ch)
            donors = _extract_obs_column(obs_ch, donor_col)
            strata = _extract_obs_column(obs_ch, stratum_col) if stratum_col is not None else None
            libs = _extract_obs_column(obs_ch, lib_size_col) if lib_size_col is not None else None
        elif ln == 3:
            X_ch, donors, strata = chunk
            ip, idx, dat, _, n_g = _as_cells_by_genes_csr_buffers(X_ch)
            libs = None
        elif ln == 4:
            X_ch, donors, strata, libs = chunk
            ip, idx, dat, _, n_g = _as_cells_by_genes_csr_buffers(X_ch)
        elif ln in (5, 6):
            if n_genes_hint is None:
                raise ValueError("n_genes must be specified when passing raw (indptr, indices, data, ...) tuples.")
            n_g = int(n_genes_hint)
            ip, idx, dat, _ = _validate_cell_major_csr(chunk[0], chunk[1], chunk[2], n_g)
            donors = chunk[3]
            strata = chunk[4]
            libs = chunk[5] if ln == 6 else None
        else:
            raise ValueError(
                f"Unsupported tuple chunk length {ln}; expected 2 ((X, obs)), 3/4 ((X, donors, strata[, libs])), "
                "or 5/6 ((indptr, indices, data, donors, strata[, libs]))."
            )
    else:
        raise TypeError(
            f"Unsupported chunk type {type(chunk).__name__}; expected AnnData-like, (X, obs), dict, or CSR tuple."
        )

    n_cells = int(ip.size - 1)
    d_arr = np.asarray(donors).reshape(-1)
    if d_arr.shape[0] != n_cells:
        raise ValueError(f"donor_ids length ({d_arr.shape[0]}) must match chunk n_cells ({n_cells}).")
    s_arr: np.ndarray | None = None
    if strata is not None:
        s_arr = np.asarray(strata).reshape(-1)
        if s_arr.shape[0] != n_cells:
            raise ValueError(f"stratum_ids length ({s_arr.shape[0]}) must match chunk n_cells ({n_cells}).")
    l_arr: np.ndarray | None = None
    if libs is not None:
        l_arr = np.ascontiguousarray(libs, dtype=np.float64).reshape(-1)
        if l_arr.shape[0] != n_cells:
            raise ValueError(f"cell_lib_sizes length ({l_arr.shape[0]}) must match chunk n_cells ({n_cells}).")
    return ip, idx, dat, d_arr, s_arr, l_arr, n_g


def _chunk_cell_libs(
    indptr: np.ndarray,
    data: np.ndarray,
    n_cells: int,
    libs: np.ndarray | None,
    *,
    use_native: bool = True,
    n_threads: int = 0,
) -> np.ndarray:
    if libs is not None:
        return libs
    if n_cells == 0:
        return np.zeros(0, dtype=np.float64)
    nnz = int(indptr[n_cells])
    if nnz == 0:
        return np.zeros(n_cells, dtype=np.float64)
    if use_native:
        lib = _load_sparse_lib()
        if lib is not None and hasattr(lib, "quickmaffs_csr_row_sums_f64"):
            out = np.empty(n_cells, dtype=np.float64)
            rc = lib.quickmaffs_csr_row_sums_f64(
                indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                data.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(n_cells),
                int(n_threads),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc == 0:
                return out
    row_ids = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(indptr))
    pos = np.isfinite(data[:nnz]) & (data[:nnz] > 0.0)
    if not np.any(pos):
        return np.zeros(n_cells, dtype=np.float64)
    return np.bincount(row_ids[pos], weights=data[:nnz][pos], minlength=n_cells).astype(np.float64)


def _encode_chunk_groups(
    d_arr: np.ndarray,
    s_arr: np.ndarray | None,
    group_to_idx: dict[tuple[Any, Any], int],
    group_meta: list[tuple[Any, Any]],
) -> np.ndarray:
    """Vectorized chunk `(donor, stratum)` -> contiguous integer group code mapping (zero per-cell Python loops)."""
    n_cells = d_arr.shape[0]
    if n_cells == 0:
        return np.zeros(0, dtype=np.int64)

    # Fast integer donor path (common for large synthetic/encoded atlases)
    if s_arr is None:
        u_d, inv_d = np.unique(d_arr, return_inverse=True)
        lut = np.empty(u_d.size, dtype=np.int64)
        for j in range(u_d.size):
            dv = u_d[j].item() if hasattr(u_d[j], "item") else u_d[j]
            key = (id_key(dv), None)
            gid = group_to_idx.get(key)
            if gid is None:
                gid = len(group_meta)
                group_to_idx[key] = gid
                group_meta.append((dv, None))
            lut[j] = gid
        return lut[inv_d]

    u_d, inv_d = np.unique(d_arr, return_inverse=True)
    u_s, inv_s = np.unique(s_arr, return_inverse=True)
    n_s = int(u_s.size)
    pair_code = inv_d.astype(np.int64) * n_s + inv_s.astype(np.int64)
    u_p, inv_p = np.unique(pair_code, return_inverse=True)
    lut = np.empty(u_p.size, dtype=np.int64)
    for j in range(u_p.size):
        pc = int(u_p[j])
        di = pc // n_s
        si = pc % n_s
        dv = u_d[di].item() if hasattr(u_d[di], "item") else u_d[di]
        sv = u_s[si].item() if hasattr(u_s[si], "item") else u_s[si]
        key = (id_key(dv), id_key(sv))
        gid = group_to_idx.get(key)
        if gid is None:
            gid = len(group_meta)
            group_to_idx[key] = gid
            group_meta.append((dv, sv))
        lut[j] = gid
    return lut[inv_p]


def _lookup_group_mapping(
    mapping: Mapping[Any, Any],
    donor_val: Any,
    stratum_val: Any,
    *,
    namespace: str = "any",
) -> tuple[bool, Any]:
    """Resolve a mapping key in its declared namespace (`'stratum'`, `'donor'`, or `'any'`)."""
    candidates: list[Any] = []
    if namespace == "stratum":
        if stratum_val is not None:
            candidates.append(stratum_val)
    elif namespace == "donor":
        candidates.append(donor_val)
    else:
        if stratum_val is not None:
            candidates.append((donor_val, stratum_val))
        candidates.append(donor_val)
        if stratum_val is not None:
            candidates.append(stratum_val)
    for cand in candidates:
        if cand in mapping:
            return True, mapping[cand]
    # Normalized fallback using id_key within the same declared namespace
    norm_map: dict[Any, Any] = {}
    for k, v in mapping.items():
        if namespace == "any" and isinstance(k, tuple) and len(k) == 2:
            norm_map[(id_key(k[0]), id_key(k[1]))] = v
        else:
            norm_map[id_key(k)] = v
    if namespace == "stratum":
        if stratum_val is not None and id_key(stratum_val) in norm_map:
            return True, norm_map[id_key(stratum_val)]
        return False, None
    if namespace == "donor":
        if id_key(donor_val) in norm_map:
            return True, norm_map[id_key(donor_val)]
        return False, None
    if stratum_val is not None and (id_key(donor_val), id_key(stratum_val)) in norm_map:
        return True, norm_map[(id_key(donor_val), id_key(stratum_val))]
    if id_key(donor_val) in norm_map:
        return True, norm_map[id_key(donor_val)]
    if stratum_val is not None and id_key(stratum_val) in norm_map:
        return True, norm_map[id_key(stratum_val)]
    return False, None


def _compressed_cr2_single_gene_firth(
    X_w: np.ndarray,
    c_w: np.ndarray,
    donor_buckets: list[np.ndarray],
    bw_b: np.ndarray,
    u_b: np.ndarray,
    mw_b: np.ndarray,
) -> tuple[bool, float, float, float]:
    """Exact donor-clustered Bell-McCaffrey CR2 variance and df_BM for a single separated gene on compressed buckets."""
    F = X_w.shape[1]
    P = len(donor_buckets)
    H = X_w.T @ (bw_b[:, None] * X_w)
    H = 0.5 * (H + H.T)
    eig_h, U_h = np.linalg.eigh(H)
    d_max = float(np.max(eig_h)) if F > 0 else 0.0
    if not (d_max > 1e-30 and np.isfinite(d_max)):
        return False, 1e12, 1e-18, 1.0
    tol_rank = 1e-12 * d_max
    pos_h = eig_h > tol_rank
    c_proj = U_h.T @ c_w
    if float(np.sum(np.where(~pos_h, c_proj * c_proj, 0.0))) > 1e-16 * max(float(np.dot(c_w, c_w)), 1e-30):
        return False, 1e12, 1e-18, 1.0
    inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    B_half = (U_h * inv_sq[None, :]) @ U_h.T
    B_inv = (U_h * (inv_sq * inv_sq)[None, :]) @ U_h.T
    v_w = B_half @ c_w
    v_norm2 = float(np.dot(v_w, v_w))
    if not (v_norm2 > 1e-30):
        return False, 1e12, 1e-18, 1.0
    v_g = B_inv @ c_w
    xv = X_w @ v_g
    mvar = max(float(np.sum(mw_b * xv * xv)), 1e-18)

    sum_z2 = 0.0
    tr_k = 0.0
    sum_ab2 = 0.0
    sum_ab_b2 = 0.0
    G_sum = np.zeros((F, F), dtype=np.float64)
    n_act = 0
    for b_idx in donor_buckets:
        if b_idx.size == 0:
            continue
        Xp = X_w[b_idx]
        wp = bw_b[b_idx]
        gp = Xp.T @ u_b[b_idx]
        bg_p = B_half @ gp
        if not np.any(wp > 0.0):
            s_p = float(np.dot(v_w, bg_p))
            sum_z2 += s_p * s_p
            continue
        Mp = Xp.T @ (wp[:, None] * Xp)
        Sp = B_half @ Mp @ B_half
        Sp = 0.5 * (Sp + Sp.T)
        lam_p, Q_p = np.linalg.eigh(Sp)
        vt = Q_p.T @ v_w
        bg_t = Q_p.T @ bg_p
        is_unit = lam_p >= 1.0 - 1e-6
        if float(np.sum(np.where(is_unit, vt * vt, 0.0))) > 1e-8 * v_norm2:
            return False, 1e12, mvar, 1.0
        cl_info = float(np.sum(np.maximum(lam_p, 0.0) * (vt * vt)))
        if cl_info > 1e-30 * v_norm2:
            n_act += 1
        lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
        inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
        s_p = float(np.sum(inv_s * vt * bg_t))
        sum_z2 += s_p * s_p
        at = inv_s * vt
        bt = lj * at
        ab = float(np.dot(at, bt))
        b2 = float(np.dot(bt, bt))
        tr_k += ab - b2
        sum_ab2 += ab * ab
        sum_ab_b2 += ab * b2
        bp = Q_p @ bt
        G_sum += np.outer(bp, bp)

    tr_k2 = max(sum_ab2 - 2.0 * sum_ab_b2 + float(np.sum(G_sum * G_sum)), 0.0)
    df_raw = (tr_k * tr_k) / tr_k2 if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
    if n_act < 2 or df_raw < 1.0 - 1e-5:
        return False, 1e12, mvar, 1.0
    return True, max(sum_z2, 1e-6 * mvar), mvar, float(np.clip(df_raw, 1.0, max(1.0, float(P - 1))))


def fit_singlecell_moment_compressed_cr2(
    chunks: Iterable[Any],
    *,
    n_genes: int | None = None,
    design_by_group: Mapping[Any, Any] | None = None,
    contrast: Any | None = None,
    condition_by_stratum: Mapping[Any, Any] | None = None,
    condition_by_donor: Mapping[Any, Any] | None = None,
    groups_by_group: Mapping[Any, Any] | None = None,
    include_donor_fe: bool = False,
    donor_col: str = "donor",
    stratum_col: str | None = None,
    lib_size_col: str | None = None,
    n_lib_bins: int = 16,
    lib_bin_edges: np.ndarray | None = None,
    norm_method: str = "unbiased",
    eb_mode: str = "matrix_eb",
    eb_small_n_threshold: float = 30.0,
    allow_underdispersion: bool = False,
    alpha: float = 0.05,
    gamma_scale: float = 0.0,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    max_iter: int = 50,
    tol: float = 1e-6,
    n_threads: int = 0,
    use_native: bool = True,
    track_nnz: bool = False,
    gene_block_size: int = 512,
) -> dict[str, Any]:
    """1-Pass Cell-Major Moment-Compressed Streaming Atlas DE + Donor CR2 + Matrix-EB Engine.

    Breaks the 100M-cell I/O and RAM wall for cell-major `.h5ad` / CELLxGENE / Tahoe-100M /
    Zarr streams where covariates depend on ``(donor, stratum)`` plus cell library size:
      1. **Single sequential pass** over cell-major CSR batches into ``(donor, stratum,
         log_lib_quantile_bin)`` buckets (default ``n_lib_bins=16``), accumulating exact
         ``n_cells[b]``, ``sum_lib[b]``, ``sum_log_lib[b]``, ``sum_lib2[b]``, ``sum_Y[g, b]``,
         and ``sum_Y2[g, b]`` via OpenMP C++17 (``quickmaffs_cell_major_bin_accumulate_f64``)
         with an exact pure-NumPy fallback (``use_native=False``).
      2. **Exact compressed NB GLM + second-moment dispersion calibration:** Uses the exact
         bucket-sum NB score identity and exact library-variance-corrected cell second-moment
         dispersion estimator (``sum_Y2 - 2 mu sum_Y + n mu^2`` adjusted by ``sum_lib2``)
         in bounded gene blocks (``O(gene_block_size * M)`` working RAM).
      3. **Donor-clustered Bell-McCaffrey CR2 + global ``matrix_eb_cr2``:** Aggregates all
         buckets per donor into exact donor cluster scores ``g_{g,p}`` and bread blocks
         ``M_{g,p}``, accumulates the exact ``O(P^2)`` normalized score Gram matrix, and
         moderates with ``matrix_eb_cr2`` (or ``"upward_safe"`` / ``"two_sided"``).
    """
    from ..huber_nb import _check_design_cluster_replicated
    from ..multicontrast import _student_t_two_sided_p

    if isinstance(n_lib_bins, (bool, np.bool_)) or not isinstance(n_lib_bins, (int, np.integer)) or int(n_lib_bins) < 1:
        raise ValueError(f"n_lib_bins must be an integer >= 1, got {n_lib_bins!r}.")
    B_bins = int(n_lib_bins)
    if eb_mode not in ("matrix_eb", "upward_safe", "two_sided"):
        raise ValueError(f"eb_mode must be 'matrix_eb', 'upward_safe', or 'two_sided', got {eb_mode!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    if not isinstance(use_native, (bool, np.bool_)):
        raise TypeError(f"use_native must be a bool, got {type(use_native).__name__}.")
    use_native = bool(use_native)
    if not isinstance(track_nnz, (bool, np.bool_)):
        raise TypeError(f"track_nnz must be a bool, got {type(track_nnz).__name__}.")
    track_nnz = bool(track_nnz)
    if not isinstance(include_donor_fe, (bool, np.bool_)):
        raise TypeError(f"include_donor_fe must be a bool, got {type(include_donor_fe).__name__}.")
    include_donor_fe = bool(include_donor_fe)
    if isinstance(alpha, (bool, np.bool_)) or not np.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)
    if isinstance(gene_block_size, (bool, np.bool_)) or int(gene_block_size) < 1:
        raise ValueError(f"gene_block_size must be an integer >= 1, got {gene_block_size!r}.")
    g_blk_sz = int(gene_block_size)
    _validate_fit_params(c_huber=1.8, max_iter=max_iter, n_threads=n_threads)
    nm = normalize_norm_method(norm_method)

    n_spec = sum(x is not None for x in (design_by_group, condition_by_stratum, condition_by_donor))
    if n_spec == 0:
        raise ValueError(
            "Provide one of design_by_group, condition_by_stratum, or condition_by_donor."
        )
    if n_spec > 1:
        raise ValueError(
            "Provide only one of design_by_group, condition_by_stratum, or condition_by_donor."
        )

    user_edges: np.ndarray | None = None
    edges_scaled: np.ndarray | None = None
    if lib_bin_edges is not None:
        user_edges = np.asarray(lib_bin_edges, dtype=np.float64).reshape(-1)
        if user_edges.size != B_bins - 1 or not np.all(np.isfinite(user_edges)):
            raise ValueError(
                f"lib_bin_edges must be finite of length n_lib_bins - 1 ({B_bins - 1}), got shape {user_edges.shape}."
            )
        if user_edges.size > 1 and np.any(user_edges[1:] < user_edges[:-1]):
            raise ValueError("lib_bin_edges must be sorted non-decreasing.")
    elif B_bins == 1:
        edges_scaled = np.empty(0, dtype=np.float64)

    # Allow passing a single AnnData-like object directly
    chunk_iter: Iterable[Any] = [chunks] if _is_anndata_like(chunks) else chunks

    # ------------------------------------------------------------------
    # Pass 1: Single Sequential Pass over Cell-Major CSR Batches
    # ------------------------------------------------------------------
    t_acc0 = time.perf_counter()
    G: int | None = int(n_genes) if n_genes is not None else None
    invalid_gene_stream: np.ndarray | None = np.zeros(G, dtype=bool) if G is not None else None
    group_to_idx: dict[tuple[Any, Any], int] = {}
    group_meta: list[tuple[Any, Any]] = []

    # Pre-seed known groups when design_by_group keys are explicit (donor, stratum) or condition_by_donor
    init_groups_hint = 16
    if design_by_group is not None:
        init_groups_hint = max(init_groups_hint, len(design_by_group))
    elif condition_by_donor is not None:
        init_groups_hint = max(init_groups_hint, len(condition_by_donor))

    acc: dict[str, Any] | None = None
    cap_bins = 0
    n_chunks = 0
    n_cells_seen = 0
    n_cells_skipped = 0
    lib_ref_scale: float | None = None
    log_lib_ref_scale: float = 0.0

    # Owned, positive-cell-only calibration buffer (strictly bounded at CAL_TARGET positive cells;
    # discards skipped lib<=0 rows immediately and copies CSR slices so buffer-reusing generators are safe)
    CAL_TARGET = 256
    calib_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]] = []
    calib_pos_libs: list[np.ndarray] = []
    calib_pos_count = 0

    def _slice_owned_rows(
        ip: np.ndarray,
        idx: np.ndarray,
        dat: np.ndarray,
        d_arr: np.ndarray,
        s_arr: np.ndarray | None,
        l_arr: np.ndarray,
        keep_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
        keep_idx = np.flatnonzero(keep_mask)
        if keep_idx.size == int(ip.size - 1):
            nnz_k = int(ip[-1])
            return (
                ip.copy(),
                idx[:nnz_k].copy(),
                dat[:nnz_k].copy(),
                d_arr.copy(),
                None if s_arr is None else s_arr.copy(),
                l_arr.copy(),
            )
        starts = ip[keep_idx]
        ends = ip[keep_idx + 1]
        lens = ends - starts
        new_ip = np.empty(keep_idx.size + 1, dtype=np.int64)
        new_ip[0] = 0
        np.cumsum(lens, out=new_ip[1:])
        tot_nnz = int(new_ip[-1])
        new_idx = np.empty(tot_nnz, dtype=np.int32)
        new_dat = np.empty(tot_nnz, dtype=np.float64)
        pos = 0
        for s_i, e_i in zip(starts, ends):
            ln_i = int(e_i - s_i)
            if ln_i > 0:
                new_idx[pos : pos + ln_i] = idx[s_i:e_i]
                new_dat[pos : pos + ln_i] = dat[s_i:e_i]
                pos += ln_i
        return (
            new_ip,
            new_idx,
            new_dat,
            d_arr[keep_idx].copy(),
            None if s_arr is None else s_arr[keep_idx].copy(),
            l_arr[keep_idx].copy(),
        )

    def _ensure_capacity(min_bins: int, n_g: int) -> None:
        nonlocal acc, cap_bins
        if acc is None:
            cap_bins = max(min_bins, init_groups_hint * B_bins, B_bins)
            acc = {
                "n_cells": np.zeros(cap_bins, dtype=np.int64),
                "sum_lib": np.zeros(cap_bins, dtype=np.float64),
                "sum_log_lib": np.zeros(cap_bins, dtype=np.float64),
                "sum_lib2": np.zeros(cap_bins, dtype=np.float64),
                "sum_y": np.zeros((cap_bins, n_g), dtype=np.float64),
                "sum_y2": np.zeros((cap_bins, n_g), dtype=np.float64),
                "nnz": np.zeros((cap_bins, n_g), dtype=np.int64) if track_nnz else None,
            }
            return
        if min_bins <= cap_bins:
            return
        new_cap = max(cap_bins * 2, min_bins)
        new_acc: dict[str, Any] = {
            "n_cells": np.zeros(new_cap, dtype=np.int64),
            "sum_lib": np.zeros(new_cap, dtype=np.float64),
            "sum_log_lib": np.zeros(new_cap, dtype=np.float64),
            "sum_lib2": np.zeros(new_cap, dtype=np.float64),
            "sum_y": np.zeros((new_cap, n_g), dtype=np.float64),
            "sum_y2": np.zeros((new_cap, n_g), dtype=np.float64),
            "nnz": np.zeros((new_cap, n_g), dtype=np.int64) if track_nnz else None,
        }
        new_acc["n_cells"][:cap_bins] = acc["n_cells"]
        new_acc["sum_lib"][:cap_bins] = acc["sum_lib"]
        new_acc["sum_log_lib"][:cap_bins] = acc["sum_log_lib"]
        new_acc["sum_lib2"][:cap_bins] = acc["sum_lib2"]
        new_acc["sum_y"][:cap_bins] = acc["sum_y"]
        new_acc["sum_y2"][:cap_bins] = acc["sum_y2"]
        if track_nnz and acc["nnz"] is not None:
            new_acc["nnz"][:cap_bins] = acc["nnz"]
        acc = new_acc
        cap_bins = new_cap

    def _consume_chunk(
        ip: np.ndarray,
        idx: np.ndarray,
        dat: np.ndarray,
        d_arr: np.ndarray,
        s_arr: np.ndarray | None,
        l_arr: np.ndarray,
        n_g: int,
        count_skips: bool = True,
    ) -> None:
        nonlocal n_cells_skipped
        assert edges_scaled is not None and lib_ref_scale is not None
        n_c = int(ip.size - 1)
        if n_c == 0:
            return
        g_codes = _encode_chunk_groups(d_arr, s_arr, group_to_idx, group_meta)
        needed_bins = len(group_meta) * B_bins
        _ensure_capacity(needed_bins, n_g)
        assert acc is not None

        valid_lib = np.isfinite(l_arr) & (l_arr > 0.0)
        if count_skips:
            n_cells_skipped += int(n_c - np.count_nonzero(valid_lib))
        if not np.any(valid_lib):
            return
        l_scaled = np.zeros(n_c, dtype=np.float64)
        l_scaled[valid_lib] = l_arr[valid_lib] / lib_ref_scale
        if B_bins == 1:
            bin_ids = np.where(valid_lib, g_codes, -1)
        else:
            log_l_s = np.zeros(n_c, dtype=np.float64)
            log_l_s[valid_lib] = np.log(l_scaled[valid_lib])
            q_bin = np.searchsorted(edges_scaled, log_l_s, side="right").astype(np.int64)
            np.clip(q_bin, 0, B_bins - 1, out=q_bin)
            bin_ids = np.where(valid_lib, g_codes * B_bins + q_bin, -1)

        cell_major_bin_accumulate(
            ip, idx, dat, n_g, bin_ids, cap_bins,
            cell_lib_sizes=l_scaled,
            n_threads=n_threads,
            use_native=use_native,
            track_nnz=track_nnz,
            out=acc,
        )

    for raw_chunk in chunk_iter:
        ip, idx, dat, d_arr, s_arr, l_opt, n_g = _parse_cell_major_chunk(
            raw_chunk,
            n_genes_hint=G,
            donor_col=donor_col,
            stratum_col=stratum_col,
            lib_size_col=lib_size_col,
        )
        if G is None:
            G = n_g
            invalid_gene_stream = np.zeros(G, dtype=bool)
        elif n_g != G:
            raise ValueError(f"Inconsistent n_genes across chunks: expected {G}, got {n_g}.")
        assert invalid_gene_stream is not None
        n_chunks += 1
        n_c = int(ip.size - 1)
        n_cells_seen += n_c
        if n_c == 0:
            continue

        # Record any invalid (negative / non-finite) counts BEFORE filtering lib<=0 cells!
        nnz_c = int(ip[n_c])
        if nnz_c > 0:
            bad_dat = (~np.isfinite(dat[:nnz_c])) | (dat[:nnz_c] < 0.0)
            if np.any(bad_dat):
                invalid_gene_stream[idx[:nnz_c][bad_dat]] = True

        l_arr = _chunk_cell_libs(ip, dat, n_c, l_opt, use_native=use_native, n_threads=n_threads)
        valid_lib_c = np.isfinite(l_arr) & (l_arr > 0.0)
        n_pos_c = int(np.count_nonzero(valid_lib_c))
        if n_pos_c == 0:
            n_cells_skipped += n_c
            continue

        if lib_ref_scale is None:
            pos_l_init = l_arr[valid_lib_c]
            lib_ref_scale = float(np.median(pos_l_init))
            if not (math.isfinite(lib_ref_scale) and lib_ref_scale > 0.0):
                lib_ref_scale = float(pos_l_init[0])
            log_lib_ref_scale = math.log(lib_ref_scale)
            if user_edges is not None:
                edges_scaled = user_edges - log_lib_ref_scale

        if edges_scaled is None:
            n_cells_skipped += int(n_c - n_pos_c)
            pos_l = l_arr[valid_lib_c]
            calib_pos_libs.append(pos_l.copy())
            calib_pos_count += n_pos_c
            if calib_pos_count >= CAL_TARGET:
                all_pos = np.concatenate(calib_pos_libs)[:CAL_TARGET]
                edges_scaled = np.quantile(
                    np.log(all_pos / lib_ref_scale),
                    np.linspace(0.0, 1.0, B_bins + 1)[1:-1],
                )
                for c_item in calib_chunks:
                    _consume_chunk(*c_item, G, count_skips=False)
                calib_chunks.clear()
                calib_pos_libs.clear()
                _consume_chunk(ip, idx, dat, d_arr, s_arr, l_arr, G, count_skips=False)
            else:
                calib_chunks.append(_slice_owned_rows(ip, idx, dat, d_arr, s_arr, l_arr, valid_lib_c))
        else:
            _consume_chunk(ip, idx, dat, d_arr, s_arr, l_arr, G, count_skips=True)

    # Flush tiny-stream calibration buffer if stream ended with < CAL_TARGET positive-lib cells
    if edges_scaled is None and calib_chunks:
        assert G is not None and lib_ref_scale is not None
        all_pos = np.concatenate(calib_pos_libs)
        edges_scaled = np.quantile(
            np.log(all_pos / lib_ref_scale),
            np.linspace(0.0, 1.0, B_bins + 1)[1:-1],
        )
        for c_item in calib_chunks:
            _consume_chunk(*c_item, G, count_skips=False)
        calib_chunks.clear()
        calib_pos_libs.clear()

    t_acc = time.perf_counter() - t_acc0

    if G is None or acc is None or len(group_meta) == 0 or lib_ref_scale is None:
        raise ValueError("No valid cells were streamed in chunks.")

    used_bins = len(group_meta) * B_bins
    n_cells_used = acc["n_cells"][:used_bins]
    sum_lib_used = acc["sum_lib"][:used_bins]
    active_mask = (n_cells_used > 0) & (sum_lib_used > 0.0)
    active_idx = np.flatnonzero(active_mask)
    M_act = int(active_idx.size)
    if M_act < 2:
        raise ValueError(f"Fewer than 2 active cell buckets survived streaming (got M={M_act}).")

    n_b = n_cells_used[active_idx].astype(np.float64)
    sum_lib_b = sum_lib_used[active_idx].copy()
    sum_log_lib_b = acc["sum_log_lib"][:used_bins][active_idx].copy()
    sum_lib2_b = acc["sum_lib2"][:used_bins][active_idx].copy()
    # Release original accumulator matrices one-by-one to avoid simultaneous duplicate 2D allocations
    raw_sy = acc.pop("sum_y")
    if M_act == used_bins and used_bins == cap_bins:
        S_bm = raw_sy
    else:
        S_bm = np.ascontiguousarray(raw_sy[active_idx])
    del raw_sy
    raw_sy2 = acc.pop("sum_y2")
    if M_act == used_bins and used_bins == cap_bins:
        S2_bm = raw_sy2
    else:
        S2_bm = np.ascontiguousarray(raw_sy2[active_idx])
    del raw_sy2
    raw_nnz = acc.pop("nnz", None)
    if track_nnz and raw_nnz is not None:
        nnz_bm = raw_nnz if (M_act == used_bins and used_bins == cap_bins) else np.ascontiguousarray(raw_nnz[active_idx])
    else:
        nnz_bm = None
    del raw_nnz
    acc = None

    N_tot = float(np.sum(n_b))
    bucket_gidx = active_idx // B_bins
    bucket_donors = [group_meta[int(gi)][0] for gi in bucket_gidx]
    bucket_strata = [group_meta[int(gi)][1] for gi in bucket_gidx]

    donor_levels, donor_codes_b = factor_ids(bucket_donors, "donor_ids")
    P_donors = len(donor_levels)
    if P_donors < 2:
        raise ValueError(f"At least 2 unique donors with valid cells are required (got P={P_donors}).")

    # ------------------------------------------------------------------
    # Build Bucket-Level Design X_b (M_act, F), Contrast, and Dispersion Groups
    # ------------------------------------------------------------------
    t_fit0 = time.perf_counter()
    if design_by_group is not None:
        rows_x = []
        for b_i in range(M_act):
            ok, val = _lookup_group_mapping(design_by_group, bucket_donors[b_i], bucket_strata[b_i], namespace="any")
            if not ok:
                raise KeyError(
                    f"design_by_group missing entry for donor={bucket_donors[b_i]!r}, stratum={bucket_strata[b_i]!r}."
                )
            rows_x.append(np.asarray(val, dtype=np.float64).reshape(-1))
        X_b = np.vstack(rows_x)
        if contrast is None:
            if X_b.shape[1] < 2:
                raise ValueError("contrast must be provided when design_by_group has fewer than 2 columns.")
            c_arr = np.zeros(X_b.shape[1], dtype=np.float64)
            c_arr[1] = 1.0
        else:
            c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
        cond_vals_b: np.ndarray | None = None
    elif condition_by_stratum is not None:
        cond_list = []
        for b_i in range(M_act):
            ok, val = _lookup_group_mapping(
                condition_by_stratum, bucket_donors[b_i], bucket_strata[b_i], namespace="stratum"
            )
            if not ok:
                raise KeyError(
                    f"condition_by_stratum missing entry for stratum={bucket_strata[b_i]!r} "
                    f"(donor={bucket_donors[b_i]!r})."
                )
            cond_list.append(float(val))
        cond_vals_b = np.asarray(cond_list, dtype=np.float64)
        X_b = np.column_stack([np.ones(M_act, dtype=np.float64), cond_vals_b])
        c_arr = np.array([0.0, 1.0], dtype=np.float64) if contrast is None else np.asarray(contrast, dtype=np.float64).reshape(-1)
    else:
        assert condition_by_donor is not None
        cond_list = []
        for b_i in range(M_act):
            ok, val = _lookup_group_mapping(
                condition_by_donor, bucket_donors[b_i], bucket_strata[b_i], namespace="donor"
            )
            if not ok:
                raise KeyError(f"condition_by_donor missing entry for donor={bucket_donors[b_i]!r}.")
            cond_list.append(float(val))
        cond_vals_b = np.asarray(cond_list, dtype=np.float64)
        X_b = np.column_stack([np.ones(M_act, dtype=np.float64), cond_vals_b])
        c_arr = np.array([0.0, 1.0], dtype=np.float64) if contrast is None else np.asarray(contrast, dtype=np.float64).reshape(-1)

    if include_donor_fe:
        donor_fe = np.zeros((M_act, P_donors - 1), dtype=np.float64)
        for p_i in range(1, P_donors):
            donor_fe[donor_codes_b == p_i, p_i - 1] = 1.0
        X_b = np.hstack([X_b, donor_fe])
        if contrast is None:
            c_arr = np.concatenate([c_arr, np.zeros(P_donors - 1, dtype=np.float64)])

    F = X_b.shape[1]
    if c_arr.shape != (F,):
        raise ValueError(f"contrast length ({c_arr.shape[0]}) must match design columns F={F}.")
    if not np.all(np.isfinite(X_b)) or not np.all(np.isfinite(c_arr)):
        raise ValueError("Design matrix X_b and contrast must be finite.")

    # Dispersion groups per bucket
    if groups_by_group is not None:
        g_vals = []
        for b_i in range(M_act):
            ok, val = _lookup_group_mapping(groups_by_group, bucket_donors[b_i], bucket_strata[b_i], namespace="any")
            if not ok:
                raise KeyError(
                    f"groups_by_group missing entry for donor={bucket_donors[b_i]!r}, stratum={bucket_strata[b_i]!r}."
                )
            g_vals.append(val)
        _, grp_inv_b = factor_ids(g_vals, "groups")
        K_grp = int(np.max(grp_inv_b)) + 1
    elif cond_vals_b is not None:
        u_cv = np.unique(cond_vals_b)
        if 2 <= u_cv.size <= 6:
            _, grp_inv_b = np.unique(cond_vals_b, return_inverse=True)
            K_grp = int(u_cv.size)
        else:
            grp_inv_b = np.zeros(M_act, dtype=np.int64)
            K_grp = 1
    else:
        grp_inv_b = np.zeros(M_act, dtype=np.int64)
        K_grp = 1

    # ------------------------------------------------------------------
    # Exact Pool-Deconvolved or Library-Size Bucket Exposures (bar_s_b, bar_s2_b)
    # (accumulated in O(1)-scaled units so kappa_b is strictly invariant to L -> c*L)
    # ------------------------------------------------------------------
    bar_L_b = sum_lib_b / n_b
    bar_L2_b = np.maximum(sum_lib2_b / n_b, bar_L_b * bar_L_b)

    uniq_gidx, pool_inv_b = np.unique(bucket_gidx, return_inverse=True)
    M_pool = int(uniq_gidx.size)
    use_pool_sf = (nm in ("unbiased", "mor")) and (4 <= M_pool <= 4096) and (G >= 30)

    c_pool_mult: np.ndarray | None = None
    norm_method_used = "library_size"
    if use_pool_sf:
        Y_pool = np.zeros((G, M_pool), dtype=np.float64)
        for m_i in range(M_pool):
            bm = pool_inv_b == m_i
            Y_pool[:, m_i] = np.sum(S_bm[bm], axis=0)
        valid_pool_rows = np.all(np.isfinite(Y_pool) & (Y_pool >= 0.0), axis=1)
        if invalid_gene_stream is not None:
            valid_pool_rows &= ~invalid_gene_stream
        if int(np.count_nonzero(valid_pool_rows)) >= 30:
            Yv = Y_pool[valid_pool_rows]
            sf_pool = (
                dispersion_unbiased_size_factors(Yv, n_threads=n_threads)
                if nm == "unbiased"
                else median_of_ratios_size_factors(Yv)
            )
            pool_lib = np.bincount(pool_inv_b, weights=sum_lib_b, minlength=M_pool)
            c_m = sf_pool / np.maximum(pool_lib, 1e-18)
            c_b_raw = c_m[pool_inv_b]
            mean_log_s = float(np.sum(n_b * np.log(np.maximum(c_b_raw, 1e-300)) + sum_log_lib_b)) / N_tot
            c_pool_mult = c_b_raw * math.exp(-mean_log_s)
            norm_method_used = f"pool_{nm}"
        del Y_pool

    if c_pool_mult is not None:
        bar_s_b = np.maximum(c_pool_mult * bar_L_b, 1e-18)
        bar_s2_b = np.maximum((c_pool_mult * c_pool_mult) * bar_L2_b, bar_s_b * bar_s_b)
    else:
        log_L_ref = float(np.sum(sum_log_lib_b)) / N_tot
        inv_L_ref = math.exp(-log_L_ref)
        bar_s_b = np.maximum(bar_L_b * inv_L_ref, 1e-18)
        bar_s2_b = np.maximum(bar_L2_b * (inv_L_ref * inv_L_ref), bar_s_b * bar_s_b)

    kappa_b = np.maximum(bar_s2_b / (bar_s_b * bar_s_b), 1.0)
    log_off_cell_b = np.log(bar_s_b)

    # ------------------------------------------------------------------
    # Scale-Invariant Design Reparameterization + Componentwise Estimability
    # ------------------------------------------------------------------
    X_cur, c_cur, implicit = explicit_intercept(X_b.copy(), c_arr.copy())
    const_cols = np.flatnonzero((np.ptp(X_cur, axis=0) == 0.0) & (X_cur[0] != 0.0))
    intercept_idx = -1
    shift_ratio = np.zeros(F, dtype=np.float64)
    if const_cols.size:
        intercept_idx = int(const_cols[0])
        shift = np.where(np.ptp(X_cur, axis=0) > 0.0, np.min(X_cur, axis=0), 0.0)
        shift_ratio = shift / X_cur[0, intercept_idx]
        X_cur = X_cur - shift
        c_cur = c_cur - c_cur[intercept_idx] * shift_ratio
    col_scale = np.max(np.abs(X_cur), axis=0)
    col_scale[col_scale == 0.0] = 1.0
    X_cur = X_cur / col_scale
    c_cur = c_cur / col_scale

    # Exact componentwise backward-error estimability & original-coordinate null basis
    drop_cols, c_estimable, _ = reduce_observed_design(
        X_cur, c_cur, np.ones(F, dtype=np.float64), np.zeros(F, dtype=np.float64), np.zeros(F, dtype=np.float64)
    )
    orig_col_scale = np.max(np.abs(X_b), axis=0)
    orig_col_scale[orig_col_scale == 0.0] = 1.0
    _, _, null_orig = reduce_observed_design(
        X_b / orig_col_scale[None, :],
        c_arr / orig_col_scale,
        orig_col_scale,
        np.zeros(F, dtype=np.float64),
        np.zeros(F, dtype=np.float64),
    )
    rank_x = int(F - drop_cols.size)

    X_w, orth_tf = predictor_basis(X_cur)
    c_w_full = c_cur @ orth_tf

    contrast_scale = float(np.max(np.abs(c_w_full))) if F > 0 else 1.0
    if not (math.isfinite(contrast_scale) and contrast_scale > 0.0):
        contrast_scale = 1.0
    c_w = c_w_full / contrast_scale

    Q_basis = np.linalg.svd(X_w, full_matrices=False)[0][:, :rank_x]
    donor_buckets = [np.flatnonzero(donor_codes_b == p_i) for p_i in range(P_donors)]
    N_p = np.array([float(np.sum(n_b[bp])) for bp in donor_buckets], dtype=np.float64)
    # Cell-weighted structural replication check across donors
    design_rep = bool(
        c_estimable
        and _check_design_cluster_replicated(X_w * np.sqrt(n_b)[:, None], c_w, donor_codes_b)
    )

    # Precompute weighted OLS inverse & bounded-RAM unique-row Hessian/quad structures
    WX_t = X_w.T * n_b[None, :]
    xtx_w = WX_t @ X_w
    xtx_w = 0.5 * (xtx_w + xtx_w.T)
    xtx_w[np.arange(F), np.arange(F)] += 1e-10
    xtx_w_inv = np.linalg.pinv(xtx_w, hermitian=True)
    ols_proj = (n_b[:, None] * X_w) @ xtx_w_inv.T  # (M_act, F)
    grp_masks = [np.flatnonzero(grp_inv_b == k) for k in range(K_grp)]
    diag_f = np.arange(F)

    # Deduplicate unique covariate rows of X_w for O(U) exp(), O(U) empty-arm detection, & O(U) Hessian assembly
    X_u, u_first_idx, u_inv = np.unique(X_w, axis=0, return_index=True, return_inverse=True)
    U_rows = int(X_u.shape[0])
    use_uniq_x = U_rows <= max(1, M_act // 4)
    Q_uniq = Q_basis[u_first_idx]
    u_bucket_lists = [np.flatnonzero(u_inv == u_i) for u_i in range(U_rows)]
    u_max_log_off = np.array([float(np.max(log_off_cell_b[bl])) for bl in u_bucket_lists], dtype=np.float64)
    U_agg: np.ndarray | None = None
    if use_uniq_x and U_rows * M_act <= 2_000_000:
        U_agg = np.zeros((M_act, U_rows), dtype=np.float64)
        U_agg[np.arange(M_act), u_inv] = 1.0
    X_u_outer_flat: np.ndarray | None = (
        (X_u[:, :, None] * X_u[:, None, :]).reshape(U_rows, F * F)
        if (use_uniq_x and U_rows * F * F <= 2_000_000)
        else None
    )
    X_outer_flat: np.ndarray | None = (
        (X_w[:, :, None] * X_w[:, None, :]).reshape(M_act, F * F)
        if ((not use_uniq_x) and M_act * F * F <= 2_000_000)
        else None
    )
    EXP_LO = math.exp(-20.0)
    EXP_HI = math.exp(40.0)

    def _agg_by_uniq(W_mat: np.ndarray) -> np.ndarray:
        if U_agg is not None:
            return W_mat @ U_agg
        out_u = np.empty((W_mat.shape[0], U_rows), dtype=np.float64)
        for u_i, bl in enumerate(u_bucket_lists):
            out_u[:, u_i] = np.sum(W_mat[:, bl], axis=1)
        return out_u

    def _assemble_hessian(w_mat: np.ndarray) -> np.ndarray:
        cg_loc = w_mat.shape[0]
        if use_uniq_x:
            w_u = _agg_by_uniq(w_mat)
            if X_u_outer_flat is not None:
                H_out = (w_u @ X_u_outer_flat).reshape(cg_loc, F, F)
            else:
                H_out = np.empty((cg_loc, F, F), dtype=np.float64)
                for ig in range(cg_loc):
                    H_out[ig] = (X_u.T * w_u[ig]) @ X_u
            return 0.5 * (H_out + np.swapaxes(H_out, 1, 2))
        if X_outer_flat is not None:
            H_out = (w_mat @ X_outer_flat).reshape(cg_loc, F, F)
        else:
            H_out = np.empty((cg_loc, F, F), dtype=np.float64)
            for ig in range(cg_loc):
                H_out[ig] = (X_w.T * w_mat[ig]) @ X_w
        return 0.5 * (H_out + np.swapaxes(H_out, 1, 2))

    def _quad_form_x_binv_x(B_inv_mat: np.ndarray) -> np.ndarray:
        cg_loc = B_inv_mat.shape[0]
        if use_uniq_x:
            if X_u_outer_flat is not None:
                quad_u = B_inv_mat.reshape(cg_loc, F * F) @ X_u_outer_flat.T
            else:
                quad_u = np.empty((cg_loc, U_rows), dtype=np.float64)
                for ig in range(cg_loc):
                    quad_u[ig] = np.sum((X_u @ B_inv_mat[ig]) * X_u, axis=1)
            return quad_u[:, u_inv]
        if X_outer_flat is not None:
            return B_inv_mat.reshape(cg_loc, F * F) @ X_outer_flat.T
        quad_m = np.empty((cg_loc, M_act), dtype=np.float64)
        for ig in range(cg_loc):
            quad_m[ig] = np.sum((X_w @ B_inv_mat[ig]) * X_w, axis=1)
        return quad_m

    def _donor_hessian(wp: np.ndarray, Xp: np.ndarray) -> np.ndarray:
        cg_loc = wp.shape[0]
        if Xp.shape[0] * F * F <= 500_000:
            Xp_out = (Xp[:, :, None] * Xp[:, None, :]).reshape(Xp.shape[0], F * F)
            return (wp @ Xp_out).reshape(cg_loc, F, F)
        Mp_out = np.empty((cg_loc, F, F), dtype=np.float64)
        for ig in range(cg_loc):
            Mp_out[ig] = (Xp.T * wp[ig]) @ Xp
        return Mp_out

    # Global output buffers
    out_beta_w = np.zeros((G, F), dtype=np.float64)
    out_lfc = np.zeros(G, dtype=np.float64)
    out_se = np.full(G, 1e6, dtype=np.float64)
    out_se_model = np.full(G, 1e6, dtype=np.float64)
    out_t = np.zeros(G, dtype=np.float64)
    out_df = np.ones(G, dtype=np.float64)
    out_p = np.ones(G, dtype=np.float64)
    out_phi = np.full((G, K_grp), 0.1, dtype=np.float64)
    out_testable = np.zeros(G, dtype=bool)
    out_conv = np.ones(G, dtype=bool)
    out_niter = np.zeros(G, dtype=np.int64)

    valid_gene = np.zeros(G, dtype=bool)
    invalid_gene = np.zeros(G, dtype=bool)
    is_separated = np.zeros(G, dtype=bool)
    var_sand_raw = np.full(G, 1e12, dtype=np.float64)
    model_var_raw = np.full(G, 1e-18, dtype=np.float64)
    poisson_var = np.zeros(G, dtype=np.float64)
    mean_mu = np.zeros(G, dtype=np.float64)
    df_raw_all = np.ones(G, dtype=np.float64)
    max_cl_lev_mc = np.zeros(G, dtype=np.float64)

    alloc_gram = (eb_mode == "matrix_eb") and (2 <= P_donors <= 8192)
    score_gram_tot = np.zeros((P_donors, P_donors), dtype=np.float64) if alloc_gram else None
    diag_norm_tot = 0.0
    n_gram_tot = 0

    ln2 = math.log(2.0)
    inv_ln2 = 1.0 / ln2
    c2_scale = contrast_scale * contrast_scale

    # ------------------------------------------------------------------
    # Pass 2: Gene-Blocked Exact Compressed NB IRLS + Second-Moment Phi + Donor CR2
    # ------------------------------------------------------------------
    def _eval_bar_mu(beta_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if use_uniq_x:
            eta0_u = beta_sub @ X_u.T  # (cG, U_rows)
            within_r = np.all(eta0_u + u_max_log_off[None, :] <= 40.0, axis=1)
            lam_u = np.exp(np.clip(eta0_u, -300.0, 300.0))
            bar_mu = np.clip(lam_u[:, u_inv] * bar_s_b[None, :], EXP_LO, EXP_HI)
            return bar_mu, within_r
        eta_c = log_off_cell_b[None, :] + beta_sub @ X_w.T
        within_r = np.all(eta_c <= 40.0, axis=1)
        bar_mu = np.exp(np.clip(eta_c, -20.0, 40.0))
        return bar_mu, within_r

    def _estimate_phi_second_moment(
        S_sub: np.ndarray,
        S2_sub: np.ndarray,
        beta_sub: np.ndarray,
        phi_prev_sub: np.ndarray,
        cap_hi: float = 20.0,
    ) -> np.ndarray:
        c_g = S_sub.shape[0]
        bar_mu, _ = _eval_bar_mu(beta_sub)
        M_gb = n_b[None, :] * bar_mu
        phi_b_cur = phi_prev_sub[:, grp_inv_b]
        denom_cur = 1.0 + phi_b_cur * bar_mu * kappa_b[None, :]
        w_b = M_gb / denom_cur

        H_cur = _assemble_hessian(w_b)
        H_cur[:, diag_f, diag_f] += 1e-8
        try:
            B_inv_cur = np.linalg.inv(H_cur)
        except np.linalg.LinAlgError:
            B_inv_cur = np.array([np.linalg.pinv(H_cur[i], hermitian=True) for i in range(c_g)])
        quad = np.maximum(_quad_form_x_binv_x(B_inv_cur), 0.0)
        h_cell = np.clip((w_b / n_b[None, :]) * quad, 0.0, 0.75)

        n_mu2 = M_gb * bar_mu
        Q_gb = np.maximum(S2_sub - 2.0 * bar_mu * S_sub + n_mu2, 0.0)
        # Subtract deterministic between-exposure variance BEFORE (1 - h_cell) df correction
        Q_rand = np.maximum(Q_gb - n_mu2 * (kappa_b - 1.0)[None, :], 0.0)
        Q_stud = Q_rand / np.maximum(1.0 - h_cell, 0.25)
        num_gb = Q_stud - M_gb
        den_gb = n_mu2 * kappa_b[None, :]
        w_disp = 1.0 / np.maximum(denom_cur * denom_cur, 1.0)

        phi_out = np.full((c_g, K_grp), 0.1, dtype=np.float64)
        for k_i, mk in enumerate(grp_masks):
            if mk.size == 0:
                continue
            num_k = np.sum(w_disp[:, mk] * num_gb[:, mk], axis=1)
            den_k = np.sum(w_disp[:, mk] * den_gb[:, mk], axis=1)
            phi_out[:, k_i] = np.clip(num_k / np.maximum(den_k, 1e-18), 1e-4, cap_hi)
        return phi_out

    def _irls_steps(
        S_sub: np.ndarray,
        beta_sub: np.ndarray,
        phi_sub: np.ndarray,
        conv_sub: np.ndarray,
        niter_sub: np.ndarray,
        it_start: int,
        it_end: int,
        fixed_phi: float | None = None,
    ) -> None:
        X_step = X_u if use_uniq_x else X_w
        for it in range(it_start, it_end + 1):
            act = np.flatnonzero(~conv_sub)
            if act.size == 0:
                break
            b_a = beta_sub[act]
            S_a = S_sub[act]
            bar_mu, _ = _eval_bar_mu(b_a)
            M_gb = n_b[None, :] * bar_mu
            if fixed_phi is not None:
                denom = 1.0 + fixed_phi * bar_mu * kappa_b[None, :]
            else:
                denom = 1.0 + phi_sub[act][:, grp_inv_b] * bar_mu * kappa_b[None, :]
            u_gb = (S_a - M_gb) / denom
            w_gb = M_gb / denom
            grad = (_agg_by_uniq(u_gb) @ X_u) if use_uniq_x else (u_gb @ X_w)
            H = _assemble_hessian(w_gb)
            H[:, diag_f, diag_f] += 1e-6
            try:
                delta = np.linalg.solve(H, grad[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                delta = np.array([np.linalg.pinv(H[i], hermitian=True) @ grad[i] for i in range(act.size)])
            pred_step = np.max(np.abs(delta @ X_step.T), axis=1)
            scale_d = np.where(pred_step > 2.0, 2.0 / np.maximum(pred_step, 1e-30), 1.0)
            delta *= scale_d[:, None]
            beta_sub[act] = b_a + delta
            if fixed_phi is None:
                niter_sub[act] = it
                conv_sub[act] = np.minimum(pred_step, 2.0) < tol

    for g0 in range(0, G, g_blk_sz):
        g1 = min(g0 + g_blk_sz, G)
        cG = g1 - g0
        S_blk = np.ascontiguousarray(S_bm[:, g0:g1].T, dtype=np.float64)    # (cG, M_act)
        S2_blk = np.ascontiguousarray(S2_bm[:, g0:g1].T, dtype=np.float64)  # (cG, M_act)

        inv_g = np.any(
            (~np.isfinite(S_blk)) | (S_blk < 0.0) | (~np.isfinite(S2_blk)) | (S2_blk < 0.0),
            axis=1,
        )
        if invalid_gene_stream is not None:
            inv_g |= invalid_gene_stream[g0:g1]
        # Require >= 2 distinct donors with positive counts
        pos_donor_cnt = np.zeros(cG, dtype=np.int64)
        for bp in donor_buckets:
            pos_donor_cnt += (np.sum(S_blk[:, bp], axis=1) > 0.0).astype(np.int64)
        val_g = (~inv_g) & (pos_donor_cnt >= 2)
        invalid_gene[g0:g1] = inv_g
        valid_gene[g0:g1] = val_g

        v_idx = np.flatnonzero(val_g)
        if v_idx.size == 0:
            continue

        Sv = S_blk[v_idx]
        S2v = S2_blk[v_idx]
        nv = v_idx.size

        # Weighted OLS init + 3-step NB(phi=0.2) warm-start
        y_bar = Sv / n_b[None, :]
        log_y = np.log(np.maximum(y_bar, 0.0) + 0.5 / np.maximum(n_b[None, :], 1.0)) - log_off_cell_b[None, :]
        beta_v = log_y @ ols_proj  # (nv, F)

        conv_ws = np.zeros(nv, dtype=bool)
        niter_ws = np.zeros(nv, dtype=np.int64)
        phi_v = np.full((nv, K_grp), 0.2, dtype=np.float64)
        _irls_steps(Sv, beta_v, phi_v, conv_ws, niter_ws, 1, 3, fixed_phi=0.2)

        # Initial exact second-moment dispersion (capped at 4.0)
        phi_v = _estimate_phi_second_moment(Sv, S2v, beta_v, phi_v, cap_hi=4.0)

        # 4-phase damped NB IRLS matching quickmaffs_sparse.cpp
        conv_v = np.zeros(nv, dtype=bool)
        niter_v = np.zeros(nv, dtype=np.int64)
        phi_done_v = np.zeros(nv, dtype=bool)

        def _refresh_phi(damp: float, force_all: bool) -> None:
            upd_idx = np.arange(nv) if force_all else np.flatnonzero(~phi_done_v)
            if upd_idx.size == 0:
                return
            phi_new = _estimate_phi_second_moment(Sv[upd_idx], S2v[upd_idx], beta_v[upd_idx], phi_v[upd_idx], cap_hi=20.0)
            lp_old = np.log(np.maximum(phi_v[upd_idx], 1e-4))
            lp_new = np.log(np.maximum(phi_new, 1e-4))
            lp_upd = (1.0 - damp) * lp_old + damp * lp_new
            if not force_all:
                max_dl = np.max(np.abs(lp_new - lp_old), axis=1)
                done_now = conv_v[upd_idx] & (max_dl < 1e-3)
                phi_done_v[upd_idx] = done_now
                upd_act = upd_idx[~done_now]
                if upd_act.size > 0:
                    phi_v[upd_act] = np.clip(np.exp(lp_upd[~done_now]), 1e-4, 20.0)
                    conv_v[upd_act] = False
            else:
                phi_v[upd_idx] = np.clip(np.exp(lp_upd), 1e-4, 20.0)
                phi_done_v[:] = False
                conv_v[:] = False

        if max_iter >= 1:
            _irls_steps(Sv, beta_v, phi_v, conv_v, niter_v, 1, min(max_iter, 5))
        if max_iter >= 6:
            _refresh_phi(0.7, True)
            _irls_steps(Sv, beta_v, phi_v, conv_v, niter_v, 6, min(max_iter, 10))
        if max_iter >= 11:
            _refresh_phi(0.5, False)
            _irls_steps(Sv, beta_v, phi_v, conv_v, niter_v, 11, min(max_iter, 15))
        if max_iter >= 16:
            _refresh_phi(0.5, False)
            _irls_steps(Sv, beta_v, phi_v, conv_v, niter_v, 16, min(max_iter, 20))
        if max_iter >= 21:
            _refresh_phi(0.5, False)
            _irls_steps(Sv, beta_v, phi_v, conv_v, niter_v, 21, max_iter)

        # Final Pass 4: Exact Bread, Poisson Floor, Separation Detection, Donor CR2 & O(P^2) Score Gram
        bar_mu, within_range_v = _eval_bar_mu(beta_v)
        M_gb = n_b[None, :] * bar_mu
        mean_mu_v = np.sum(M_gb, axis=1) / N_tot

        denom_nb = 1.0 + phi_v[:, grp_inv_b] * bar_mu * kappa_b[None, :]
        u_gb = (Sv - M_gb) / denom_nb
        w_gb = M_gb / denom_nb

        H_blk = _assemble_hessian(w_gb)
        eig_h, U_h = np.linalg.eigh(H_blk)
        d_max = np.max(eig_h, axis=1)
        tol_rank = 1e-12 * np.maximum(d_max, 0.0)
        pos_h = eig_h > tol_rank[:, None]
        c_proj = np.einsum("gfi,f->gi", U_h, c_w)
        c_null2 = np.sum(np.where(~pos_h, c_proj * c_proj, 0.0), axis=1)
        c_norm2 = max(float(np.dot(c_w, c_w)), 1e-30)
        replicated_v = (d_max > 1e-30) & np.isfinite(d_max) & (c_null2 <= 1e-16 * c_norm2)

        inv_sq = np.where(pos_h, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
        B_half = np.einsum("gfi,gi,gji->gfj", U_h, inv_sq, U_h)
        v_w = np.einsum("gij,j->gi", B_half, c_w)
        v_norm2 = np.sum(v_w * v_w, axis=1)
        replicated_v &= v_norm2 > 1e-30

        # Exact model variance c^T (H + 1e-8 I)^{-1} c and predictor variance
        H_reg = H_blk.copy()
        H_reg[:, diag_f, diag_f] += 1e-8
        try:
            B_inv_blk = np.linalg.inv(H_reg)
        except np.linalg.LinAlgError:
            B_inv_blk = np.array([np.linalg.pinv(H_reg[i], hermitian=True) for i in range(nv)])
        v_g_mod = np.einsum("gij,j->gi", B_inv_blk, c_w)
        mvar_v = np.maximum(np.einsum("gi,i->g", v_g_mod, c_w), 1e-18)
        pred_var = _quad_form_x_binv_x(B_inv_blk)

        # Exact Poisson Fisher floor c^T H_pois^+ c
        H_pois = _assemble_hessian(M_gb)
        eig_p, U_p = np.linalg.eigh(H_pois)
        dmax_p = np.maximum(np.max(eig_p, axis=1, keepdims=True), 1e-300)
        keep_p = eig_p > (1e-12 * dmax_p)
        inv_ep = np.where(keep_p, 1.0 / np.where(keep_p, eig_p, 1.0), 0.0)
        pc_p = np.einsum("gfi,f->gi", U_p, c_w)
        pvar_v = np.sum((pc_p * pc_p) * inv_ep, axis=1)

        # Detect boundary separation (zero bucket with mu < 1e-3 & pred_var > 12, or empty contrast arm on unique X rows)
        sep_v = np.any((Sv == 0.0) & (bar_mu < 1e-3) & (pred_var > 12.0), axis=1)
        pos_u = np.column_stack([np.any(Sv[:, bl] > 0.0, axis=1) for bl in u_bucket_lists])
        has_zero_u = ~np.all(pos_u, axis=1)
        for li in np.flatnonzero((~sep_v) & has_zero_u):
            if empty_arm_direction(Q_uniq, pos_u[li]) is not None:
                sep_v[li] = True
        sep_v &= within_range_v

        # Exact Donor-Clustered Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
        sum_z2 = np.zeros(nv, dtype=np.float64)
        tr_k = np.zeros(nv, dtype=np.float64)
        sum_ab2 = np.zeros(nv, dtype=np.float64)
        sum_ab_b2 = np.zeros(nv, dtype=np.float64)
        n_active_cl = np.zeros(nv, dtype=np.int64)
        max_cl_lev_v = np.zeros(nv, dtype=np.float64)
        G_sum = np.zeros((nv, F, F), dtype=np.float64)
        Z_blk = np.zeros((nv, P_donors), dtype=np.float64) if alloc_gram else None

        for p_idx, bp in enumerate(donor_buckets):
            wp = w_gb[:, bp]
            has_w = np.any(wp > 0.0, axis=1)
            Xp = X_w[bp]
            gp = u_gb[:, bp] @ Xp  # (nv, F)
            Mp = _donor_hessian(wp, Xp)
            bg_p = np.einsum("gij,gj->gi", B_half, gp)
            Sp = np.matmul(np.matmul(B_half, Mp), B_half)
            Sp = 0.5 * (Sp + np.swapaxes(Sp, 1, 2))
            lam_p, Q_p = np.linalg.eigh(Sp)

            vt = np.einsum("gfi,gf->gi", Q_p, v_w)
            bg_t = np.einsum("gfi,gf->gi", Q_p, bg_p)

            coupled_p = (vt * vt) > 1e-8 * v_norm2[:, None]
            eig_c_p = np.max(np.where(coupled_p, np.maximum(lam_p, 0.0), 0.0), axis=1)
            max_cl_lev_v = np.maximum(max_cl_lev_v, eig_c_p)

            is_unit = lam_p >= 1.0 - 1e-6
            proj_unit_sq = np.sum(np.where(is_unit, vt * vt, 0.0), axis=1)
            replicated_v &= (~has_w) | (proj_unit_sq <= 1e-8 * v_norm2)
            cl_info = np.sum(np.maximum(lam_p, 0.0) * (vt * vt), axis=1)
            replicated_v &= ~((eig_c_p > 0.99) & (cl_info > 0.5 * v_norm2))
            n_active_cl += (has_w & (cl_info > 1e-30 * v_norm2)).astype(np.int64)

            lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            s_p_w = np.sum(inv_s * vt * bg_t, axis=1)
            s_p_now = np.sum(v_w * bg_p, axis=1)
            s_p = np.where(has_w, s_p_w, s_p_now)
            if Z_blk is not None:
                Z_blk[:, p_idx] = s_p
            sum_z2 += s_p * s_p

            a_t = np.where(has_w[:, None], inv_s * vt, 0.0)
            b_t = lj * a_t
            ab = np.sum(a_t * b_t, axis=1)
            b2 = np.sum(b_t * b_t, axis=1)
            tr_k += ab - b2
            sum_ab2 += ab * ab
            sum_ab_b2 += ab * b2
            b_p = np.einsum("gfi,gi->gf", Q_p, b_t)
            G_sum += np.einsum("gi,gj->gij", b_p, b_p)

        g_frob2 = np.sum(G_sum * G_sum, axis=(1, 2))
        tr_k2 = np.maximum(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
        df_raw_v = np.where((tr_k > 1e-30) & (tr_k2 > 1e-30), (tr_k * tr_k) / np.maximum(tr_k2, 1e-30), 0.0)

        rep_final_v = replicated_v & (n_active_cl >= 2) & (df_raw_v >= 1.0 - 1e-5) & within_range_v & design_rep
        vsand_v = np.where(rep_final_v, np.maximum(sum_z2, 1e-6 * mvar_v), 1e12)
        df_v = np.where(rep_final_v, np.clip(df_raw_v, 1.0, max(1.0, float(P_donors - 1))), 1.0)
        conv_v &= within_range_v

        # Accumulate exact O(P^2) normalized score Gram for non-separated replicated genes
        if score_gram_tot is not None and Z_blk is not None:
            gram_mask = rep_final_v & (~sep_v)
            if np.any(gram_mask):
                Zm = Z_blk[gram_mask]
                Zc = Zm - np.mean(Zm, axis=1, keepdims=True)
                nrm2 = np.sum(Zc * Zc, axis=1)
                ref_v = np.maximum(vsand_v[gram_mask], mvar_v[gram_mask])
                ok_z = np.all(np.isfinite(Zc), axis=1) & np.isfinite(nrm2) & (nrm2 > 0.0) & (nrm2 > 1e-24 * ref_v)
                if np.any(ok_z):
                    Zu = Zc[ok_z] / np.sqrt(nrm2[ok_z])[:, None]
                    score_gram_tot += Zu.T @ Zu
                    n_ok = int(Zu.shape[0])
                    diag_norm_tot += float(n_ok)
                    n_gram_tot += n_ok

        # Scatter block outputs: form test statistics in unit-contrast coordinates, then restore scale!
        g_idx_abs = g0 + v_idx
        lfc_unit = (beta_v @ c_w) * inv_ln2
        se_unit = np.sqrt(np.maximum(vsand_v, 1e-18)) * inv_ln2
        se_mod_unit = np.sqrt(np.maximum(mvar_v, 1e-18)) * inv_ln2

        out_beta_w[g_idx_abs] = beta_v
        out_phi[g_idx_abs] = phi_v
        out_conv[g_idx_abs] = conv_v
        out_niter[g_idx_abs] = niter_v
        out_testable[g_idx_abs] = rep_final_v
        is_separated[g_idx_abs] = sep_v
        mean_mu[g_idx_abs] = mean_mu_v
        poisson_var[g_idx_abs] = pvar_v * c2_scale
        model_var_raw[g_idx_abs] = mvar_v * c2_scale
        var_sand_raw[g_idx_abs] = np.where(rep_final_v, vsand_v * c2_scale, 1e12)
        df_raw_all[g_idx_abs] = df_v
        max_cl_lev_mc[g_idx_abs] = max_cl_lev_v

        out_lfc[g_idx_abs] = np.where(rep_final_v, lfc_unit * contrast_scale, 0.0)
        out_se_model[g_idx_abs] = se_mod_unit * contrast_scale
        out_se[g_idx_abs] = np.where(rep_final_v, se_unit * contrast_scale, 1e6)
        out_df[g_idx_abs] = df_v
        out_t[g_idx_abs] = np.where(rep_final_v, lfc_unit / np.maximum(se_unit, 1e-12), 0.0)
        out_p[g_idx_abs] = np.where(rep_final_v, _student_t_two_sided_p(out_t[g_idx_abs], out_df[g_idx_abs]), 1.0)

    # ------------------------------------------------------------------
    # Pass 3: Global EB Moderation ('matrix_eb' / 'upward_safe' / 'two_sided') + Poisson Floor
    # ------------------------------------------------------------------
    if score_gram_tot is not None:
        score_gram_tot = 0.5 * (score_gram_tot + score_gram_tot.T)

    # Pass exact bucket design X_b + explicit cell multiplicities obs_weights=n_b for exact arm support!
    matrix_eb_info = _apply_global_eb_singlecell(
        out_lfc=out_lfc,
        out_se=out_se,
        out_se_model=out_se_model,
        out_t=out_t,
        out_df=out_df,
        out_p=out_p,
        out_phi=out_phi,
        out_testable=out_testable,
        var_sand_raw=var_sand_raw,
        mean_mu=mean_mu,
        poisson_var=poisson_var,
        is_separated=is_separated,
        df_raw=df_raw_all,
        X_arr=X_b,
        c_arr=c_arr,
        grp_inv=grp_inv_b,
        K_grp=K_grp,
        n_clusters=P_donors,
        has_clusters=True,
        eb_small_n_threshold=eb_small_n_threshold,
        eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion,
        score_gram_sum=score_gram_tot,
        score_gram_diag_norm_sum=diag_norm_tot,
        score_gram_n_genes=n_gram_tot,
        obs_weights=n_b,
        max_cluster_leverage=max_cl_lev_mc,
    )

    # ------------------------------------------------------------------
    # Pass 4: Compressed Firth-Penalized NB + Donor CR2 for Boundary-Separated Genes
    # ------------------------------------------------------------------
    sep_targets = np.flatnonzero(valid_gene & is_separated)
    if sep_targets.size > 0 and design_rep:
        nonsep = valid_gene & (~is_separated)
        med_phi_all = float(np.median(out_phi[nonsep])) if np.any(nonsep) else 0.1
        grp_prior_phi = np.array(
            [
                float(np.median(out_phi[nonsep, k])) if np.any(nonsep) else med_phi_all
                for k in range(K_grp)
            ],
            dtype=np.float64,
        )
        unit_w_cell = 1.0 / np.maximum(N_p[donor_codes_b], 1.0)
        c_w_norm2 = max(float(np.dot(c_w, c_w)), 1e-30)

        def _fit_firth_bucket(
            Sg: np.ndarray, b_init: np.ndarray, phi_b: np.ndarray, n_steps: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
            bf = b_init.copy()
            bar_mu = np.ones(M_act, dtype=np.float64)
            h_cell = np.zeros(M_act, dtype=np.float64)
            conv_f = False
            phi_eff = phi_b * kappa_b
            for _ in range(n_steps):
                bar_mu = np.exp(np.clip(log_off_cell_b + X_w @ bf, -20.0, 40.0))
                denom = 1.0 + phi_eff * bar_mu
                w_fc = unit_w_cell * (bar_mu / denom)
                W_fb = n_b * w_fc
                Hf = X_w.T @ (W_fb[:, None] * X_w)
                Hf = 0.5 * (Hf + Hf.T)
                B_fish = np.linalg.pinv(Hf, rcond=1e-12, hermitian=True)
                qf = np.maximum(np.sum((X_w @ B_fish) * X_w, axis=1), 0.0)
                h_cell = np.clip(w_fc * qf, 0.0, 1.0)
                sc_b = (unit_w_cell * (Sg - n_b * bar_mu) + 0.5 * n_b * h_cell) / denom
                grad = X_w.T @ sc_b
                Hb = Hf.copy()
                Hb[diag_f, diag_f] += 1e-10
                delta = np.linalg.pinv(Hb, rcond=1e-12, hermitian=True) @ grad
                mstep = float(np.max(np.abs(X_w @ delta))) if M_act > 0 else 0.0
                if mstep > 2.0:
                    delta *= 2.0 / mstep
                bf += delta
                if min(mstep, 2.0) < 1e-6:
                    conv_f = True
                    break
            bar_mu = np.exp(np.clip(log_off_cell_b + X_w @ bf, -20.0, 40.0))
            denom = 1.0 + phi_eff * bar_mu
            w_fc = unit_w_cell * (bar_mu / denom)
            W_fb = n_b * w_fc
            Hf = X_w.T @ (W_fb[:, None] * X_w)
            B_fish = np.linalg.pinv(0.5 * (Hf + Hf.T), rcond=1e-12, hermitian=True)
            qf = np.maximum(np.sum((X_w @ B_fish) * X_w, axis=1), 0.0)
            h_cell = np.clip(w_fc * qf, 0.0, 1.0)
            return bf, bar_mu, h_cell, conv_f

        for g in sep_targets:
            Sg = S_bm[:, g]
            S2g = S2_bm[:, g]
            y_bar_g = Sg / n_b
            log_y_g = np.log(np.maximum(y_bar_g, 0.0) + 0.5 / np.maximum(n_b, 1.0)) - log_off_cell_b
            b_init = ols_proj.T @ log_y_g
            phi_b = np.full(M_act, np.clip(med_phi_all, 1e-4, 20.0), dtype=np.float64)
            bf, bar_mu1, h1, _ = _fit_firth_bucket(Sg, b_init, phi_b, 20)

            # Update per-group dispersion from exact second moment (subtract deterministic kappa term first!)
            n_mu1_sq = n_b * (bar_mu1 * bar_mu1)
            Q_g = np.maximum(S2g - 2.0 * bar_mu1 * Sg + n_mu1_sq, 0.0)
            Q_rand_g = np.maximum(Q_g - n_mu1_sq * (kappa_b - 1.0), 0.0)
            Q_s = Q_rand_g / np.maximum(1.0 - np.minimum(h1, 0.75), 0.25)
            num_g = Q_s - n_b * bar_mu1
            den_g = n_mu1_sq * kappa_b
            for k_i, mk in enumerate(grp_masks):
                if mk.size == 0:
                    continue
                if np.any(Sg[mk] > 0.0) and np.any(bar_mu1[mk] > 0.05):
                    act_k = mk[bar_mu1[mk] > 0.05]
                    emp_k = float(np.clip(np.sum(unit_w_cell[act_k] * num_g[act_k]) / max(float(np.sum(unit_w_cell[act_k] * den_g[act_k])), 1e-18), 1e-4, 20.0))
                    d_k = max(float(np.sum(n_b[act_k] * unit_w_cell[act_k] - n_b[act_k] * h1[act_k])), 1.0)
                    pk = float(np.clip((d_k * emp_k + 4.0 * grp_prior_phi[k_i]) / (d_k + 4.0), 1e-4, 20.0))
                else:
                    pk = float(np.clip(grp_prior_phi[k_i], 1e-4, 20.0))
                out_phi[g, k_i] = pk
                phi_b[mk] = pk

            bf, bar_mu1, _, conv_f1 = _fit_firth_bucket(Sg, bf, phi_b, 25)
            phi_eff_b = phi_b * kappa_b
            denom1 = 1.0 + phi_eff_b * bar_mu1
            bw1 = n_b * unit_w_cell * (bar_mu1 / denom1)
            u1 = unit_w_cell * (Sg - n_b * bar_mu1) / denom1
            mw1 = bw1  # unit_w_cell * mult_b == 1.0
            rep_s, vcr_s, mvar_s, df_s = _compressed_cr2_single_gene_firth(X_w, c_w, donor_buckets, bw1, u1, mw1)
            if not rep_s:
                out_conv[g] = bool(conv_f1)
                out_testable[g] = False
                out_lfc[g] = 0.0
                out_se[g] = 1e6
                out_se_model[g] = math.sqrt(max(mvar_s, 1e-18)) * inv_ln2 * contrast_scale
                out_t[g] = 0.0
                out_df[g] = 1.0
                out_p[g] = 1.0
                continue

            var_s = max(mvar_s, vcr_s)
            effect = float(np.dot(bf, c_w))
            b0 = bf - c_w * (effect / c_w_norm2)
            conv_f0 = False
            # Constrained null c_w^T b0 = 0 Jeffreys-penalized fit under identical phi_eff_b = phi_b * kappa_b
            for _ in range(60):
                m0 = np.exp(np.clip(log_off_cell_b + X_w @ b0, -20.0, 40.0))
                den0 = 1.0 + phi_eff_b * m0
                w0_c = unit_w_cell * (m0 / den0)
                W0_b = n_b * w0_c
                Hf0 = X_w.T @ (W0_b[:, None] * X_w)
                B_f0 = np.linalg.pinv(0.5 * (Hf0 + Hf0.T), rcond=1e-12, hermitian=True)
                qf0 = np.maximum(np.sum((X_w @ B_f0) * X_w, axis=1), 0.0)
                h0 = np.clip(w0_c * qf0, 0.0, 1.0)
                grad0 = X_w.T @ ((unit_w_cell * (Sg - n_b * m0) + 0.5 * n_b * h0) / den0)
                delta0 = B_f0 @ grad0
                rhs0 = B_f0 @ c_w
                cb0 = float(np.dot(c_w, rhs0))
                if cb0 > 1e-18:
                    delta0 -= rhs0 * (float(np.dot(c_w, delta0)) / cb0)
                st0 = float(np.max(np.abs(X_w @ delta0))) if M_act > 0 else 0.0
                b0 += delta0 / max(1.0, st0 / 2.0)
                if st0 < 1e-8:
                    conv_f0 = True
                    break

            m0_fin = np.exp(np.clip(log_off_cell_b + X_w @ b0, -20.0, 40.0))
            # Working quasi-NB deviance consistent with score denominator (1 + phi_eff_b * mu)!
            ratio_m = np.maximum(bar_mu1, 1e-30) / np.maximum(m0_fin, 1e-30)
            term_y = np.where(Sg > 0.0, Sg * np.log(ratio_m), 0.0)
            arg_l1p = np.maximum(phi_eff_b * (bar_mu1 - m0_fin) / (1.0 + phi_eff_b * m0_fin), -1.0 + 1e-15)
            dev_b = 2.0 * (term_y - (Sg + n_b / phi_eff_b) * np.log1p(arg_l1p))
            dev = max(0.0, float(np.sum(unit_w_cell * dev_b)))

            # Recompute null-weighted CR2 df_s and propagate rep0=False cleanly to neutral result
            bw0 = n_b * unit_w_cell * (m0_fin / (1.0 + phi_eff_b * m0_fin))
            rep0, _, _, df0 = _compressed_cr2_single_gene_firth(X_w, c_w, donor_buckets, bw0, u1, mw1)
            out_conv[g] = bool(conv_f1 and conv_f0)
            if not rep0:
                out_beta_w[g] = bf
                out_testable[g] = False
                out_lfc[g] = 0.0
                out_se[g] = 1e6
                out_se_model[g] = math.sqrt(max(mvar_s, 1e-18)) * inv_ln2 * contrast_scale
                out_t[g] = 0.0
                out_df[g] = 1.0
                out_p[g] = 1.0
                continue
            df_s = df0

            t_abs = math.sqrt(max(0.0, dev) * mvar_s / max(var_s, 1e-18))
            lfc_u_s = effect * inv_ln2
            se_u_s = math.sqrt(max(var_s, 1e-18)) * inv_ln2
            if t_abs >= 1e-12 and lfc_u_s != 0.0:
                se_u_s = max(se_u_s, abs(lfc_u_s) / t_abs)
            out_beta_w[g] = bf
            out_testable[g] = True
            out_lfc[g] = lfc_u_s * contrast_scale
            out_se_model[g] = math.sqrt(max(mvar_s, 1e-18)) * inv_ln2 * contrast_scale
            out_se[g] = se_u_s * contrast_scale
            out_t[g] = math.copysign(t_abs, effect) if effect != 0.0 else 0.0
            out_df[g] = df_s
            out_p[g] = float(_student_t_two_sided_p(out_t[g], df_s))

    # Restore original-basis beta, project orthogonally onto row(X_b) in original coordinates, and propagate invalid_gene NaNs
    out_beta = np.zeros((G, F), dtype=np.float64)
    if G > 0:
        beta_orth = out_beta_w @ orth_tf.T
        out_beta = beta_orth / col_scale[None, :]
        if intercept_idx >= 0:
            corr = out_beta @ shift_ratio
            out_beta[:, intercept_idx] -= corr
            if implicit is not None:
                k_imp, u_imp = implicit
                lvl = out_beta[:, k_imp].copy()
                out_beta[:, k_imp] = 0.0
                out_beta += lvl[:, None] * u_imp[None, :]
        if null_orig.shape[1] > 0:
            out_beta -= (out_beta @ null_orig) @ null_orig.T

    if np.any(invalid_gene):
        out_beta[invalid_gene] = np.nan
        out_phi[invalid_gene] = np.nan
        out_lfc[invalid_gene] = np.nan
        out_se[invalid_gene] = np.nan
        out_se_model[invalid_gene] = np.nan
        out_t[invalid_gene] = np.nan
        out_df[invalid_gene] = np.nan
        out_p[invalid_gene] = np.nan
        out_testable[invalid_gene] = False
        out_conv[invalid_gene] = False

    t_fit = time.perf_counter() - t_fit0

    fit_mc: dict[str, Any] = {
        "beta": out_beta,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_raw": out_p,
        "phi_group": out_phi,
        "testable": out_testable,
        "converged": out_conv,
        "n_iter": out_niter,
        "n_clusters": np.array([P_donors], dtype=np.int64),
    }
    if eb_mode == "matrix_eb":
        fit_mc["matrix_eb_info"] = matrix_eb_info

    p_comp = fit_mc["p_raw"]
    q_comp = _bh_adjust_testable(p_comp, out_testable)
    sc, gamma_star = scale_propagate_from_fit(
        fit_mc, S_bm.T, X_b, c_arr, gamma_scale, mu_scale_shift, lfc_threshold, n_threads
    )
    q_scale = _bh_adjust_testable(sc["p_scale"], out_testable)
    shrink = adaptive_cauchy_shrinkage(
        sc["lfc_adjusted_log2"], sc["se_total_log2"], lfc_threshold=lfc_threshold, testable=out_testable,
        n_threads=n_threads,
    )
    lfc_shrunk = np.where(out_testable | (~np.isfinite(p_comp)), shrink["lfc_shrunk_log2"], 0.0)
    emp_null = efron_empirical_null(p_comp, fit_mc["lfc_log2"], testable=out_testable, n_threads=n_threads)
    called = out_testable & np.isfinite(q_comp) & (q_comp <= alpha_f)

    out_res: dict[str, Any] = {
        "mode_selected": "moment_compressed_cr2",
        "lfc_log2": sc["lfc_adjusted_log2"],
        "lfc_shrunk_log2": lfc_shrunk,
        "se_comp_log2": sc["se_comp_log2"],
        "se_total_log2": sc["se_total_log2"],
        "df_eff": fit_mc["df_eff"],
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_scale": sc["p_scale"],
        "q_scale": q_scale,
        "s_value": shrink["s_value"],
        "gamma_scale": gamma_scale,
        "gamma_star": gamma_star,
        "empirical_null": emp_null,
        "called": called,
        "n_clusters": int(P_donors),
        "n_cells_total": int(round(N_tot)),
        "n_buckets": int(M_act),
        "n_lib_bins": int(B_bins),
        "compression_ratio": float(N_tot) / float(M_act),
        "fit": fit_mc,
        "compression_stats": {
            "n_chunks": int(n_chunks),
            "n_cells_seen": int(n_cells_seen),
            "n_cells_total": int(round(N_tot)),
            "n_cells_skipped": int(n_cells_skipped),
            "n_buckets_active": int(M_act),
            "n_donors": int(P_donors),
            "n_lib_bins": int(B_bins),
            "lib_bin_edges": (
                (edges_scaled + log_lib_ref_scale).copy()
                if edges_scaled is not None
                else np.empty(0, dtype=np.float64)
            ),
            "norm_method_used": norm_method_used,
            "accumulate_sec": float(t_acc),
            "fit_sec": float(t_fit),
            "used_native_accumulator": bool(
                use_native
                and _load_sparse_lib() is not None
                and hasattr(_load_sparse_lib(), "quickmaffs_cell_major_bin_accumulate_f64")
            ),
            "nnz_tracked": bool(nnz_bm is not None),
        },
    }
    if eb_mode == "matrix_eb":
        out_res["matrix_eb_info"] = matrix_eb_info
    return out_res
