"""QuickMAFFS v5.0 Spec 08.4: Out-of-Core Streaming 100M-Cell Atlas Engine (Zero SciPy).

Implements strictly bounded-memory, deterministic out-of-core streaming differential
expression over cell-sharded single-cell atlases without ever materializing a full
genes-by-cells count matrix or per-cell design matrix in RAM:

  1. ``ChunkedCSRStream`` + ``write_csr_shards``:
     Re-iterable zero-SciPy chunk stream supporting:
       - Disk-backed ``.npz`` CSR shard directories (``ChunkedCSRStream.from_npz_shards``),
       - Disk-backed ``.h5ad`` AnnData files read via contiguous cell-row CSR slabs using
         optional ``h5py`` without ever importing ``scipy`` or ``anndata``
         (``ChunkedCSRStream.from_h5ad``),
       - Arbitrary deterministic chunk factories (``ChunkedCSRStream.from_callable``) and
         bounded in-memory CSR chunking (``ChunkedCSRStream.from_csr``).
  2. ``run_streaming_pseudobulk_cr2``:
     Single-pass ``O(nnz)`` exact streaming pseudobulk + exact within-unit sum-of-squares
     ``S2_pb`` (for Huber-White burst diagnostics) at ``O(G * K_unit + chunk_nnz)`` RAM,
     dispatching directly to ``run_de`` (or ``run_perturb_v4_cr2`` when ``mode='perturb'``)
     and emitting ``DonorEvidence``, ``SPA-CR2``, ``EL-SPA-CR2``, and Layer 2
     ``FeatureMathReceipt`` audit receipts.
  3. ``run_streaming_cell_cr2``:
     Exact multi-pass out-of-core cell-level Huberized NB-GLM + Bell-McCaffrey CR2 +
     full ``(F+K)x(F+K)`` Schur-complement Stefanski-Boos + global EB (``upward_safe``,
     ``two_sided``, ``matrix_eb``) backed by OpenMP C++17 chunk accumulators
     (``quickmaffs_csr_irls_chunk_accum_f64``, ``quickmaffs_csr_disp_chunk_accum_f64``,
     ``quickmaffs_csr_cr2_chunk_accum_f64`` in ``libquickmaffs_sparse.so``) plus an exact
     pure-NumPy fallback (``use_native=False``).
  4. ``generate_streaming_feature_receipt``:
     Layer 2 human-auditable ``FeatureMathReceipt`` generator passing isolated
     ``verify_receipt_replay()``.

Strict zero SciPy throughout.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import ctypes
import math
from pathlib import Path
import posixpath
import re
import threading
from typing import Any
import warnings

import numpy as np

from ._design import binary_contrast_arm, exclusive_levels, explicit_intercept
from ._identifiers import _validate_fit_params, factor_ids, id_key, identifier_values, missing_id
from ._special import t_sf_two_sided, trigamma
from .exact_inference import (
    DonorEvidence,
    exact_perm_2arm_cr2,
    exact_signflip_cr2,
    spa_signflip_cr2,
)
from .huber_nb import (
    _cluster_rows_discrete,
    _cluster_rows_discrete_ext,
    _disp_c_eff,
    _nb_huber_moments_ext_vec,
)
from .inference import (
    adaptive_cauchy_shrinkage,
    bh_adjust,
    efron_empirical_null,
)
from .multicontrast import (
    _smyth_eb_parameters_pure,
    _student_t_two_sided_p,
    matrix_eb_cr2,
)
from .native_backend import native_available as _core_native_available
from .native_backend import nb_huber_moments_native as _nb_huber_moments_native
from .pipeline import run_de
from .plugins.singlecell import (
    _SimpleCSC,
    _SimpleCSR,
    _as_genes_by_cells_csr,
    _csr_aggregate_cols,
    _csr_c_buffers,
    _dense_to_csr,
    _find_sparse_library_path,
    _is_sparse_like,
    _valid_csr_rows,
)
from .receipts import FeatureMathReceipt, generate_feature_receipt
from .scale import (
    dispersion_unbiased_size_factors,
    median_of_ratios_size_factors,
    scale_propagated_pvalues,
    scale_robustness_breakpoint,
)
from .survival_backend import el_spa_cr2

__all__ = [
    "ChunkedCSRStream",
    "generate_streaming_feature_receipt",
    "run_streaming_cell_cr2",
    "run_streaming_pseudobulk_cr2",
    "streaming_native_available",
    "write_csr_shards",
]

_LN2: float = math.log(2.0)
_INV_LN2: float = 1.0 / _LN2
_C_DISP: float = 2.5
_PRIOR_DF: float = 4.0
_PHI_GRID: np.ndarray = np.array(
    [1e-4, 5e-4, 3e-3, 1.5e-2, 6e-2, 0.2, 0.6, 1.5, 3.5, 7.0, 12.0, 20.0],
    dtype=np.float64,
)

_STREAMING_LIB: ctypes.CDLL | None = None
_STREAMING_LIB_SEARCHED: bool = False
_STREAMING_LIB_LOCK = threading.Lock()


# =============================================================================
# Native C++17 C-ABI Binding (`libquickmaffs_sparse.so`)
# =============================================================================


def _load_streaming_sparse_lib() -> ctypes.CDLL | None:
    """Thread-safe loader for `libquickmaffs_sparse.so` with Spec 08.4 chunk accumulator symbols."""
    global _STREAMING_LIB, _STREAMING_LIB_SEARCHED
    if _STREAMING_LIB_SEARCHED:
        return _STREAMING_LIB
    with _STREAMING_LIB_LOCK:
        if _STREAMING_LIB_SEARCHED:
            return _STREAMING_LIB
        path = _find_sparse_library_path()
        if path is None:
            _STREAMING_LIB_SEARCHED = True
            return None
        try:
            lib = ctypes.CDLL(str(path))
        except OSError:
            _STREAMING_LIB_SEARCHED = True
            return None
        required = (
            "quickmaffs_csr_irls_chunk_accum_f64",
            "quickmaffs_csr_disp_chunk_accum_f64",
            "quickmaffs_csr_cr2_chunk_accum_f64",
            "quickmaffs_pseudobulk_csr_f64",
        )
        if not all(hasattr(lib, sym) for sym in required):
            _STREAMING_LIB_SEARCHED = True
            return None

        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_sz = ctypes.c_size_t

        lib.quickmaffs_pseudobulk_csr_f64.argtypes = [
            c_i64_p, c_i32_p, c_f64_p, c_sz, c_sz, c_i32_p, c_sz, c_f64_p,
        ]
        lib.quickmaffs_pseudobulk_csr_f64.restype = ctypes.c_int

        lib.quickmaffs_csr_irls_chunk_accum_f64.argtypes = [
            c_i64_p,  # indptr
            c_i32_p,  # indices
            c_f64_p,  # data
            c_f64_p,  # x_ptr
            c_f64_p,  # log_offset_ptr
            c_f64_p,  # obs_weights_ptr (nullable)
            c_i32_p,  # groups_ptr (nullable)
            c_f64_p,  # beta_ptr
            c_f64_p,  # phi_ptr
            c_u8_p,   # active_mask_ptr (nullable)
            c_sz,     # g_count
            c_sz,     # n_cells
            c_sz,     # f
            c_sz,     # k_groups
            ctypes.c_double,  # c_huber
            ctypes.c_int,     # fast_moments
            c_sz,     # n_threads
            c_f64_p,  # h_acc
            c_f64_p,  # g_acc
            c_f64_p,  # sum_mu2_acc (nullable)
            c_f64_p,  # sum_resid2_minus_mu_acc (nullable)
            c_f64_p,  # sum_mu_acc (nullable)
            c_i64_p,  # n_nz_acc (nullable)
        ]
        lib.quickmaffs_csr_irls_chunk_accum_f64.restype = ctypes.c_int

        lib.quickmaffs_csr_disp_chunk_accum_f64.argtypes = [
            c_i64_p,  # indptr
            c_i32_p,  # indices
            c_f64_p,  # data
            c_f64_p,  # x_ptr
            c_f64_p,  # log_offset_ptr
            c_f64_p,  # obs_weights_ptr (nullable)
            c_f64_p,  # hat_h_fixed_ptr (nullable)
            c_i32_p,  # groups_ptr (nullable)
            c_f64_p,  # beta_ptr
            c_f64_p,  # phi_prev_ptr (nullable)
            c_f64_p,  # b_inv_ptr (nullable)
            c_f64_p,  # phi_cands_ptr
            c_u8_p,   # active_mask_ptr (nullable)
            c_sz,     # g_count
            c_sz,     # n_cells
            c_sz,     # f
            c_sz,     # k_groups
            c_sz,     # m_cands
            ctypes.c_double,  # c_huber
            ctypes.c_double,  # c_disp
            ctypes.c_int,     # fast_moments
            c_sz,     # n_threads
            c_f64_p,  # u_acc
            c_f64_p,  # sum_mu_acc (nullable)
        ]
        lib.quickmaffs_csr_disp_chunk_accum_f64.restype = ctypes.c_int

        lib.quickmaffs_csr_cr2_chunk_accum_f64.argtypes = [
            c_i64_p,  # indptr
            c_i32_p,  # indices
            c_f64_p,  # data
            c_f64_p,  # x_ptr
            c_f64_p,  # log_offset_ptr
            c_f64_p,  # obs_weights_ptr (nullable)
            c_i32_p,  # cluster_ids_ptr
            c_i32_p,  # groups_ptr (nullable)
            c_f64_p,  # group_n_total_ptr (nullable)
            c_f64_p,  # beta_ptr
            c_f64_p,  # phi_ptr
            c_f64_p,  # b_inv_ptr (nullable)
            c_u8_p,   # valid_mask_ptr (nullable)
            c_sz,     # g_count
            c_sz,     # n_cells
            c_sz,     # f
            c_sz,     # p_clusters
            c_sz,     # k_groups
            ctypes.c_double,  # c_huber
            ctypes.c_double,  # c_disp
            ctypes.c_int,     # fast_moments
            c_sz,     # n_threads
            c_f64_p,  # a_acc
            c_f64_p,  # score_acc
            c_f64_p,  # m_mod_acc (nullable)
            c_f64_p,  # a_pois_acc (nullable)
            c_f64_p,  # sum_mu_acc (nullable)
            c_f64_p,  # min_mu_acc (nullable)
            c_u8_p,   # within_range_acc (nullable)
            c_f64_p,  # sb_abp_acc (nullable)
            c_f64_p,  # sb_apb_acc (nullable)
            c_f64_p,  # sb_hpp_nb_acc (nullable)
            c_f64_p,  # sb_hpp_emp_acc (nullable)
            c_f64_p,  # sb_sum_psi_acc (nullable)
            c_f64_p,  # sb_cl_psi_acc (nullable)
            c_f64_p,  # sb_gsum_acc (nullable)
            c_f64_p,  # sb_hh_dwp_acc (nullable)
            c_f64_p,  # sb_mbw_dwp_acc (nullable)
            c_f64_p,  # sb_hh_dwe_x_acc (nullable)
            c_f64_p,  # sb_tbw_dwe_acc (nullable)
        ]
        lib.quickmaffs_csr_cr2_chunk_accum_f64.restype = ctypes.c_int

        _STREAMING_LIB = lib
        _STREAMING_LIB_SEARCHED = True
        return _STREAMING_LIB


def streaming_native_available() -> bool:
    """Return True if the compiled Spec 08.4 C++17 streaming accumulators are available."""
    return _load_streaming_sparse_lib() is not None


# =============================================================================
# Zero-SciPy CSR Chunking & Disk-Backed Shard I/O (`ChunkedCSRStream`)
# =============================================================================


def _normalize_chunk_csr(
    mat: Any,
    *,
    orientation: str = "genes_by_cells",
    expected_n_genes: int | None = None,
) -> _SimpleCSR:
    """Normalize a chunk count matrix into a float64 genes-by-cells `_SimpleCSR` (zero SciPy)."""
    if orientation not in ("genes_by_cells", "cells_by_genes"):
        raise ValueError(
            f"orientation must be 'genes_by_cells' or 'cells_by_genes', got {orientation!r}."
        )
    if isinstance(mat, _SimpleCSR):
        if orientation == "cells_by_genes":
            n_c, g = mat.shape
            csr = _SimpleCSC(
                np.ascontiguousarray(mat.data, dtype=np.float64),
                np.ascontiguousarray(mat.indices, dtype=np.int32),
                np.ascontiguousarray(mat.indptr, dtype=np.int64),
                (g, n_c),
            ).tocsr()
        else:
            csr = mat if mat.dtype == np.float64 else mat.astype(np.float64)
    elif _is_sparse_like(mat):
        raw_csr = mat.tocsr() if hasattr(mat, "tocsr") else mat
        if orientation == "cells_by_genes":
            n_c, g = int(raw_csr.shape[0]), int(raw_csr.shape[1])
            csr = _SimpleCSC(
                np.ascontiguousarray(raw_csr.data, dtype=np.float64),
                np.ascontiguousarray(raw_csr.indices, dtype=np.int32),
                np.ascontiguousarray(raw_csr.indptr, dtype=np.int64),
                (g, n_c),
            ).tocsr()
        else:
            g, n_c = int(raw_csr.shape[0]), int(raw_csr.shape[1])
            csr = _SimpleCSR(
                np.ascontiguousarray(raw_csr.data, dtype=np.float64),
                np.ascontiguousarray(raw_csr.indices, dtype=np.int32),
                np.ascontiguousarray(raw_csr.indptr, dtype=np.int64),
                (g, n_c),
            )
    else:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Chunk count matrix must be 2D, got shape {arr.shape}.")
        if orientation == "cells_by_genes":
            arr = arr.T
        csr = _dense_to_csr(arr)

    if expected_n_genes is not None and int(csr.shape[0]) != int(expected_n_genes):
        raise ValueError(
            f"Chunk has G={csr.shape[0]} genes, expected G={int(expected_n_genes)}."
        )
    return csr


def _iter_split_csr_by_cols(csr: _SimpleCSR, chunk_cells: int) -> Iterator[_SimpleCSR]:
    """Lazily yield contiguous column chunks of a genes-by-cells `_SimpleCSR` in O(nnz log nnz)."""
    if chunk_cells < 1:
        raise ValueError(f"chunk_cells must be >= 1, got {chunk_cells}.")
    G, N = int(csr.shape[0]), int(csr.shape[1])
    if N == 0:
        return
    n_chunks = (N + chunk_cells - 1) // chunk_cells
    if n_chunks == 1:
        yield _SimpleCSR(
            np.ascontiguousarray(csr.data, dtype=np.float64),
            np.ascontiguousarray(csr.indices, dtype=np.int32),
            np.ascontiguousarray(csr.indptr, dtype=np.int64),
            (G, N),
        )
        return

    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int64)
    data = np.asarray(csr.data, dtype=np.float64)
    nnz = int(indptr[-1])
    if nnz == 0:
        for s in range(n_chunks):
            c0 = s * chunk_cells
            c1 = min(c0 + chunk_cells, N)
            yield _SimpleCSR(
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.int32),
                np.zeros(G + 1, dtype=np.int64),
                (G, c1 - c0),
            )
        return

    row_ids = np.repeat(np.arange(G, dtype=np.int32), np.diff(indptr))
    shard_ids = indices[:nnz] // chunk_cells
    order = np.argsort(shard_ids, kind="mergesort")
    sorted_shards = shard_ids[order]
    bounds = np.searchsorted(sorted_shards, np.arange(n_chunks + 1, dtype=np.int64))

    for s in range(n_chunks):
        c0 = s * chunk_cells
        c1 = min(c0 + chunk_cells, N)
        n_s = c1 - c0
        b0, b1 = int(bounds[s]), int(bounds[s + 1])
        if b0 == b1:
            yield _SimpleCSR(
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.int32),
                np.zeros(G + 1, dtype=np.int64),
                (G, n_s),
            )
            continue
        o_s = order[b0:b1]
        rows_s = row_ids[o_s]
        cols_s = (indices[o_s] - c0).astype(np.int32, copy=False)
        data_s = np.ascontiguousarray(data[o_s], dtype=np.float64)
        counts_s = np.bincount(rows_s, minlength=G)
        indptr_s = np.empty(G + 1, dtype=np.int64)
        indptr_s[0] = 0
        np.cumsum(counts_s, out=indptr_s[1:])
        yield _SimpleCSR(data_s, np.ascontiguousarray(cols_s, dtype=np.int32), indptr_s, (G, n_s))


def _split_csr_by_cols(csr: _SimpleCSR, chunk_cells: int) -> list[_SimpleCSR]:
    """Split a genes-by-cells `_SimpleCSR` into contiguous column chunks in O(nnz log nnz)."""
    return list(_iter_split_csr_by_cols(csr, chunk_cells))


def _slice_meta_dict(meta: Mapping[str, Any], start: int, end: int, n_total: int) -> dict[str, Any]:
    """Slice per-cell metadata arrays along axis 0 for `[start:end]`."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        arr = np.asarray(v)
        if arr.ndim >= 1 and arr.shape[0] == n_total:
            out[str(k)] = arr[start:end]
        else:
            out[str(k)] = arr
    return out


def _safe_npz_array(val: Any, key: str = "") -> np.ndarray:
    """Convert metadata array cleanly so `np.savez` / `np.load(..., allow_pickle=False)` works without silent ID collisions."""
    arr = np.asarray(val)
    if arr.dtype == object:
        flat = arr.ravel()
        str_vals = [str(x) for x in flat]
        # Guard against mixed-type object arrays (e.g. int 1 and str "1") silently merging on disk
        seen_str_to_key: dict[str, Any] = {}
        for orig, sv in zip(flat, str_vals):
            ok = id_key(orig)
            prev = seen_str_to_key.get(sv)
            if prev is None:
                seen_str_to_key[sv] = ok
            elif prev != ok:
                raise ValueError(
                    f"Metadata {key!r} mixes distinct types with colliding string form {sv!r} "
                    f"(cannot serialize losslessly with allow_pickle=False); cast to uniform dtype first."
                )
        arr = np.asarray(str_vals, dtype=str).reshape(arr.shape)
    return arr


def _estimate_chunk_bytes(chunk_csr: _SimpleCSR, chunk_meta: Mapping[str, Any]) -> int:
    """Compute exact byte footprint of a materialized CSR chunk and its metadata."""
    total = (
        int(chunk_csr.data.nbytes)
        + int(chunk_csr.indices.nbytes)
        + int(chunk_csr.indptr.nbytes)
    )
    for v in chunk_meta.values():
        if isinstance(v, np.ndarray):
            total += int(v.nbytes)
    return total


def _decode_h5_strings(arr: np.ndarray) -> np.ndarray:
    """Decode HDF5 byte-string arrays to plain Unicode NumPy arrays."""
    if arr.dtype.kind == "S":
        return np.char.decode(arr, "utf-8")
    if arr.dtype == object:
        return np.asarray(
            [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr.ravel()],
            dtype=str,
        ).reshape(arr.shape)
    return arr


def write_csr_shards(
    csr: Any,
    meta_dict: Mapping[str, Any] | None,
    out_dir: str | Path,
    *,
    chunk_cells: int = 65536,
    prefix: str = "shard",
    compressed: bool = False,
    gene_ids: Sequence[str] | None = None,
) -> list[Path]:
    """Write a genes-by-cells sparse matrix and per-cell metadata into disk-backed `.npz` CSR shards.

    Each shard stores `(data, indices, indptr, shape)` in `(G, N_chunk)` CSR format alongside
    the corresponding per-cell metadata slices (`donor_ids`, `X`, `groups`, etc.) using
    zero-pickle NumPy arrays (`allow_pickle=False` compatible).
    """
    if isinstance(chunk_cells, (bool, np.bool_)) or int(chunk_cells) < 1:
        raise ValueError(f"chunk_cells must be an integer >= 1, got {chunk_cells!r}.")
    csz = int(chunk_cells)

    csr_norm = _normalize_chunk_csr(_as_genes_by_cells_csr(csr), orientation="genes_by_cells")
    G, N = int(csr_norm.shape[0]), int(csr_norm.shape[1])
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta_norm: dict[str, np.ndarray] = {}
    if meta_dict is not None:
        for k, v in meta_dict.items():
            if v is None:
                continue
            arr = _safe_npz_array(v, key=str(k))
            if arr.ndim >= 1 and arr.shape[0] != N:
                raise ValueError(
                    f"Metadata key {k!r} length {arr.shape[0]} does not match N={N} cells."
                )
            meta_norm[str(k)] = arr

    gene_arr: np.ndarray | None = None
    if gene_ids is not None:
        g_vals = tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
        if len(g_vals) != G:
            raise ValueError(f"gene_ids length ({len(g_vals)}) must match G={G}.")
        gene_arr = np.asarray(g_vals, dtype=str)

    # Remove stale numbered shards with the same prefix so rewriting a smaller dataset never leaves tail shards
    stale_pat = re.compile(rf"^{re.escape(prefix)}_\d+\.npz$")
    for existing in out_path.iterdir():
        if existing.is_file() and stale_pat.match(existing.name):
            existing.unlink()

    saver = np.savez_compressed if compressed else np.savez
    paths: list[Path] = []
    offset = 0
    for idx, ch in enumerate(_iter_split_csr_by_cols(csr_norm, csz)):
        n_c = int(ch.shape[1])
        payload: dict[str, Any] = {
            "data": np.ascontiguousarray(ch.data, dtype=np.float64),
            "indices": np.ascontiguousarray(ch.indices, dtype=np.int32),
            "indptr": np.ascontiguousarray(ch.indptr, dtype=np.int64),
            "shape": np.array([G, n_c], dtype=np.int64),
        }
        if gene_arr is not None:
            payload["gene_ids"] = gene_arr
        for k, arr in meta_norm.items():
            if k in ("data", "indices", "indptr", "shape", "orientation", "gene_ids"):
                payload[f"meta__{k}"] = arr[offset : offset + n_c]
            else:
                payload[k] = arr[offset : offset + n_c]
        shard_file = out_path / f"{prefix}_{idx:05d}.npz"
        saver(shard_file, **payload)
        paths.append(shard_file)
        offset += n_c
    return paths


class ChunkedCSRStream:
    """Re-iterable zero-SciPy stream yielding bounded `(chunk_csr, chunk_meta)` pairs.

    Every iteration yields chunks in identical deterministic order with `chunk_csr`
    in genes-by-cells `(G, N_c)` `_SimpleCSR` (`float64`) layout and `chunk_meta`
    as a dictionary of per-cell NumPy arrays of length `N_c`.
    """

    def __init__(
        self,
        factory: Callable[[], Iterator[tuple[Any, Mapping[str, Any]]]],
        *,
        n_genes: int,
        gene_ids: Sequence[str] | None = None,
        n_cells: int | None = None,
        chunk_cells: int = 65536,
        source_type: str = "callable",
        orientation: str = "genes_by_cells",
        shard_paths: tuple[Path, ...] | None = None,
    ) -> None:
        if isinstance(n_genes, (bool, np.bool_)) or int(n_genes) < 1:
            raise ValueError(f"n_genes must be an integer >= 1, got {n_genes!r}.")
        if isinstance(chunk_cells, (bool, np.bool_)) or int(chunk_cells) < 1:
            raise ValueError(f"chunk_cells must be an integer >= 1, got {chunk_cells!r}.")
        self._factory = factory
        self.n_genes = int(n_genes)
        self.chunk_cells = int(chunk_cells)
        self.n_cells = None if n_cells is None else int(n_cells)
        self.source_type = str(source_type)
        self.orientation = str(orientation)
        self.shard_paths = shard_paths
        if gene_ids is not None:
            fids = tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
            if len(fids) != self.n_genes:
                raise ValueError(
                    f"gene_ids length ({len(fids)}) must match n_genes ({self.n_genes})."
                )
            self.gene_ids = fids
        else:
            self.gene_ids = tuple(f"gene_{g}" for g in range(self.n_genes))

    def __iter__(self) -> Iterator[tuple[_SimpleCSR, dict[str, Any]]]:
        for raw_csr, raw_meta in self._factory():
            csr = _normalize_chunk_csr(
                raw_csr,
                orientation=self.orientation,
                expected_n_genes=self.n_genes,
            )
            meta = dict(raw_meta) if raw_meta is not None else {}
            yield csr, meta

    @classmethod
    def from_callable(
        cls,
        factory: Callable[[], Iterator[tuple[Any, Mapping[str, Any]]]],
        *,
        n_genes: int,
        gene_ids: Sequence[str] | None = None,
        n_cells: int | None = None,
        chunk_cells: int = 65536,
        orientation: str = "genes_by_cells",
    ) -> "ChunkedCSRStream":
        """Create a re-iterable stream from a zero-argument generator factory."""
        if not callable(factory):
            raise TypeError("factory must be a zero-argument callable returning a fresh chunk iterator.")
        return cls(
            factory,
            n_genes=n_genes,
            gene_ids=gene_ids,
            n_cells=n_cells,
            chunk_cells=chunk_cells,
            source_type="callable",
            orientation=orientation,
        )

    @classmethod
    def from_csr(
        cls,
        csr: Any,
        meta: Mapping[str, Any] | None = None,
        *,
        chunk_cells: int = 65536,
        gene_ids: Sequence[str] | None = None,
    ) -> "ChunkedCSRStream":
        """Stream an in-memory genes-by-cells CSR/dense matrix in bounded cell chunks."""
        if isinstance(chunk_cells, (bool, np.bool_)) or int(chunk_cells) < 1:
            raise ValueError(f"chunk_cells must be an integer >= 1, got {chunk_cells!r}.")
        csz = int(chunk_cells)
        csr_norm = _normalize_chunk_csr(_as_genes_by_cells_csr(csr), orientation="genes_by_cells")
        G, N = int(csr_norm.shape[0]), int(csr_norm.shape[1])
        meta_norm: dict[str, np.ndarray] = {}
        if meta is not None:
            for k, v in meta.items():
                if v is not None:
                    meta_norm[str(k)] = _preserve_meta_array(v, str(k))
        # Pre-partition lightweight CSR chunks once for O(nnz) deterministic re-iteration
        chunks = _split_csr_by_cols(csr_norm, csz)

        def _factory() -> Iterator[tuple[_SimpleCSR, dict[str, Any]]]:
            off = 0
            for ch in chunks:
                n_c = int(ch.shape[1])
                yield ch, _slice_meta_dict(meta_norm, off, off + n_c, N)
                off += n_c

        return cls(
            _factory,
            n_genes=G,
            gene_ids=gene_ids,
            n_cells=N,
            chunk_cells=csz,
            source_type="in_memory_csr",
            orientation="genes_by_cells",
        )

    @classmethod
    def from_npz_shards(
        cls,
        shard_paths: str | Path | Sequence[str | Path],
        *,
        n_genes: int | None = None,
        gene_ids: Sequence[str] | None = None,
        chunk_cells: int | None = None,
        orientation: str = "genes_by_cells",
        meta_fn: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    ) -> "ChunkedCSRStream":
        """Create a disk-backed re-iterable stream from a directory or sequence of `.npz` CSR shards."""
        if isinstance(shard_paths, (str, Path)):
            p = Path(shard_paths)
            if p.is_dir():
                resolved = sorted(p.glob("*.npz"))
            elif p.is_file():
                resolved = [p]
            else:
                raise FileNotFoundError(f"Shard path does not exist: {p}")
        else:
            resolved = [Path(sp) for sp in shard_paths]
        if not resolved:
            raise ValueError("No .npz shard files found.")
        for sp in resolved:
            if not sp.is_file():
                raise FileNotFoundError(f"Shard file not found: {sp}")

        if chunk_cells is not None and (isinstance(chunk_cells, (bool, np.bool_)) or int(chunk_cells) < 1):
            raise ValueError(f"chunk_cells must be an integer >= 1, got {chunk_cells!r}.")
        sub_csz = None if chunk_cells is None else int(chunk_cells)

        def _extract_npz_gene_ids(z_obj: Any) -> tuple[str, ...]:
            return tuple(str(x) for x in _decode_h5_strings(np.asarray(z_obj["gene_ids"])).ravel())

        def _check_shard_gene_ids(
            gids_s: tuple[str, ...],
            ref_gids: tuple[str, ...] | None,
            shard_idx: int,
            shard_path: Path,
        ) -> None:
            if ref_gids is None:
                raise ValueError(
                    f"Shard {shard_idx} ({shard_path}) defines 'gene_ids' but shard 0 ({resolved[0]}) "
                    f"does not; shard feature axes are inconsistent."
                )
            if gids_s != ref_gids:
                if len(gids_s) != len(ref_gids):
                    raise ValueError(
                        f"Shard {shard_idx} ({shard_path}) gene_ids length ({len(gids_s)}) does not "
                        f"match shard 0 ({resolved[0]}) length ({len(ref_gids)})."
                    )
                for idx_diff, (g0, gs) in enumerate(zip(ref_gids, gids_s)):
                    if g0 != gs:
                        raise ValueError(
                            f"Shard {shard_idx} ({shard_path}) gene_ids mismatch/reordering relative "
                            f"to shard 0 ({resolved[0]}) at index {idx_diff}: "
                            f"expected {g0!r}, got {gs!r}."
                        )

        # Peek shard headers/metadata without loading CSR arrays into RAM
        shard0_gene_ids: tuple[str, ...] | None = None
        with np.load(resolved[0], allow_pickle=False) as z0:
            shape0 = tuple(int(x) for x in z0["shape"].ravel())
            if len(shape0) != 2:
                raise ValueError(f"Shard {resolved[0]} shape must be 2D, got {shape0}.")
            orient0 = str(z0["orientation"].item()) if "orientation" in z0.files else orientation
            g_inferred = shape0[0] if orient0 == "genes_by_cells" else shape0[1]
            n_c0 = shape0[1] if orient0 == "genes_by_cells" else shape0[0]
            if "gene_ids" in z0.files:
                shard0_gene_ids = _extract_npz_gene_ids(z0)

        g_final = g_inferred if n_genes is None else int(n_genes)
        if shard0_gene_ids is not None and len(shard0_gene_ids) != g_final:
            raise ValueError(
                f"Shard 0 ({resolved[0]}) gene_ids length ({len(shard0_gene_ids)}) must match n_genes ({g_final})."
            )
        caller_gene_ids = (
            None
            if gene_ids is None
            else tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
        )
        if caller_gene_ids is not None and shard0_gene_ids is not None and caller_gene_ids != shard0_gene_ids:
            if len(caller_gene_ids) != len(shard0_gene_ids):
                raise ValueError(
                    f"Explicit gene_ids length ({len(caller_gene_ids)}) does not match shard 0 "
                    f"({resolved[0]}) gene_ids length ({len(shard0_gene_ids)})."
                )
            for idx_diff, (gc, g0) in enumerate(zip(caller_gene_ids, shard0_gene_ids)):
                if gc != g0:
                    raise ValueError(
                        f"Explicit gene_ids mismatch/reordering relative to shard 0 ({resolved[0]}) "
                        f"at index {idx_diff}: caller passed {gc!r}, shard 0 has {g0!r}."
                    )
        if gene_ids is None and shard0_gene_ids is not None:
            gene_ids = shard0_gene_ids
        expect_shard_gids = shard0_gene_ids is not None

        # Validate shape and all-or-none identical ordered gene_ids across all subsequent shards lazily (header-only)
        for s_idx, sp in enumerate(resolved[1:], start=1):
            with np.load(sp, allow_pickle=False) as zs:
                shape_s = tuple(int(x) for x in zs["shape"].ravel())
                if len(shape_s) != 2:
                    raise ValueError(f"Shard {s_idx} ({sp}) shape must be 2D, got {shape_s}.")
                orient_s = str(zs["orientation"].item()) if "orientation" in zs.files else orientation
                g_s = shape_s[0] if orient_s == "genes_by_cells" else shape_s[1]
                if g_s != g_final:
                    raise ValueError(
                        f"Shard {s_idx} ({sp}) has n_genes={g_s}, expected {g_final} from shard 0 ({resolved[0]})."
                    )
                has_gids_s = "gene_ids" in zs.files
                if expect_shard_gids and not has_gids_s:
                    raise ValueError(
                        f"Inconsistent 'gene_ids' across shards: shard {s_idx} ({sp}) omits 'gene_ids' "
                        f"while shard 0 ({resolved[0]}) defines 'gene_ids'; when any shard carries "
                        f"'gene_ids', every shard must carry identical ordered 'gene_ids'."
                    )
                if (not expect_shard_gids) and has_gids_s:
                    raise ValueError(
                        f"Inconsistent 'gene_ids' across shards: shard {s_idx} ({sp}) defines 'gene_ids' "
                        f"while shard 0 ({resolved[0]}) omits 'gene_ids'; when any shard carries "
                        f"'gene_ids', every shard must carry identical ordered 'gene_ids'."
                    )
                if has_gids_s:
                    _check_shard_gene_ids(_extract_npz_gene_ids(zs), shard0_gene_ids, s_idx, sp)

        eff_csz = sub_csz if sub_csz is not None else max(n_c0, 1)
        shard_tuple = tuple(resolved)

        def _factory() -> Iterator[tuple[_SimpleCSR, dict[str, Any]]]:
            for s_idx, sp in enumerate(shard_tuple):
                with np.load(sp, allow_pickle=False) as z:
                    shape = tuple(int(x) for x in z["shape"].ravel())
                    orient_s = str(z["orientation"].item()) if "orientation" in z.files else orientation
                    has_gids_z = "gene_ids" in z.files
                    if expect_shard_gids and not has_gids_z:
                        raise ValueError(
                            f"Inconsistent 'gene_ids' across shards: shard {s_idx} ({sp}) omits 'gene_ids' "
                            f"while shard 0 ({resolved[0]}) defines 'gene_ids'; when any shard carries "
                            f"'gene_ids', every shard must carry identical ordered 'gene_ids'."
                        )
                    if (not expect_shard_gids) and has_gids_z:
                        raise ValueError(
                            f"Inconsistent 'gene_ids' across shards: shard {s_idx} ({sp}) defines 'gene_ids' "
                            f"while shard 0 ({resolved[0]}) omits 'gene_ids'; when any shard carries "
                            f"'gene_ids', every shard must carry identical ordered 'gene_ids'."
                        )
                    if has_gids_z:
                        _check_shard_gene_ids(_extract_npz_gene_ids(z), shard0_gene_ids, s_idx, sp)
                    raw = _SimpleCSR(
                        np.ascontiguousarray(z["data"], dtype=np.float64),
                        np.ascontiguousarray(z["indices"], dtype=np.int32),
                        np.ascontiguousarray(z["indptr"], dtype=np.int64),
                        shape,
                    )
                    csr_s = _normalize_chunk_csr(raw, orientation=orient_s, expected_n_genes=g_final)
                    n_s = int(csr_s.shape[1])
                    meta_s: dict[str, Any] = {}
                    for k in z.files:
                        if k in ("data", "indices", "indptr", "shape", "orientation", "gene_ids"):
                            continue
                        out_k = k[6:] if k.startswith("meta__") else k
                        meta_s[out_k] = np.asarray(z[k])
                if meta_fn is not None:
                    meta_s = dict(meta_fn(meta_s, s_idx))
                if sub_csz is not None and n_s > sub_csz:
                    off = 0
                    for sch in _iter_split_csr_by_cols(csr_s, sub_csz):
                        nc = int(sch.shape[1])
                        yield sch, _slice_meta_dict(meta_s, off, off + nc, n_s)
                        off += nc
                else:
                    yield csr_s, meta_s

        return cls(
            _factory,
            n_genes=g_final,
            gene_ids=gene_ids,
            n_cells=None,
            chunk_cells=eff_csz,
            source_type="npz_shards",
            orientation="genes_by_cells",
            shard_paths=shard_tuple,
        )

    @classmethod
    def from_h5ad(
        cls,
        path: str | Path,
        *,
        chunk_cells: int = 65536,
        obs_cols: Sequence[str] | None = None,
        x_key: str = "X",
        gene_ids: Sequence[str] | None = None,
        meta_fn: Callable[[dict[str, Any], int, int], dict[str, Any]] | None = None,
    ) -> "ChunkedCSRStream":
        """Stream an `.h5ad` AnnData HDF5 file in contiguous cell-row CSR slabs without SciPy.

        Requires optional ``h5py``; raises an informative ``ImportError`` if absent.
        Never imports ``scipy`` or ``anndata``, and never loads the full ``/X`` matrix into RAM.
        """
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "h5py is required for ChunkedCSRStream.from_h5ad(...). "
                "Install h5py (zero SciPy required) or convert shards with write_csr_shards()."
            ) from exc

        if isinstance(chunk_cells, (bool, np.bool_)) or int(chunk_cells) < 1:
            raise ValueError(f"chunk_cells must be an integer >= 1, got {chunk_cells!r}.")
        csz = int(chunk_cells)
        h5_path = Path(path)
        if not h5_path.is_file():
            raise FileNotFoundError(f"h5ad file not found: {h5_path}")

        def _resolve_legacy_cats(obs_grp: Any, item: Any, col: str, cat_cache: dict[str, np.ndarray]) -> np.ndarray | None:
            cats = cat_cache.get(col)
            if cats is not None:
                return cats
            cat_ds = None
            if "categories" in item.attrs:
                ref = item.attrs["categories"]
                if isinstance(ref, h5py.Reference) and ref:
                    cat_ds = obs_grp.file[ref]
                elif isinstance(ref, (str, bytes, np.bytes_)):
                    ref_name = ref.decode("utf-8") if isinstance(ref, (bytes, np.bytes_)) else str(ref)
                    if "__categories" in obs_grp and isinstance(obs_grp["__categories"], h5py.Group) and ref_name in obs_grp["__categories"]:
                        cat_ds = obs_grp["__categories"][ref_name]
                    elif ref_name in obs_grp and ref_name != col:
                        cat_ds = obs_grp[ref_name]
            if cat_ds is None and "__categories" in obs_grp and isinstance(obs_grp["__categories"], h5py.Group):
                if col in obs_grp["__categories"]:
                    cat_ds = obs_grp["__categories"][col]
            if cat_ds is None:
                return None
            cats = _decode_h5_strings(np.asarray(cat_ds[:]))
            cat_cache[col] = cats
            return cats

        def _decode_cat_codes(cats: np.ndarray, raw_codes: np.ndarray, col: str) -> np.ndarray:
            if cats.ndim != 1 or raw_codes.ndim != 1:
                raise ValueError(
                    f"HDF5 categorical /obs/{col!r} must have 1-D codes and categories."
                )
            if (
                not np.issubdtype(raw_codes.dtype, np.integer)
                or np.issubdtype(raw_codes.dtype, np.bool_)
            ):
                raise ValueError(
                    f"HDF5 categorical /obs/{col!r} codes must have an integer dtype, got {raw_codes.dtype}."
                )
            if raw_codes.size == 0:
                return np.empty(raw_codes.shape, dtype=(cats.dtype if cats.size > 0 else object))
            if raw_codes.dtype.kind == "u":
                if bool(np.any(raw_codes >= np.uint64(cats.size))):
                    raise ValueError(
                        f"HDF5 categorical /obs/{col!r} contains out-of-range codes >= {cats.size}."
                    )
                codes = raw_codes.astype(np.int64)
            else:
                codes = raw_codes.astype(np.int64, copy=False)
                if bool(np.any(codes >= cats.size)):
                    raise ValueError(
                        f"HDF5 categorical /obs/{col!r} contains out-of-range codes >= {cats.size}."
                    )
            valid_c = codes >= 0
            if bool(np.all(valid_c)):
                return cats[codes]
            out_obj = np.full(codes.shape, None, dtype=object)
            if bool(np.any(valid_c)):
                out_obj[valid_c] = cats[codes[valid_c]].astype(object)
            return out_obj

        def _read_obs_slice(
            obs_grp: Any, col: str, s: int, e: int, cat_cache: dict[str, np.ndarray]
        ) -> np.ndarray:
            item = obs_grp[col]
            if isinstance(item, h5py.Group):
                if "codes" in item and "categories" in item:
                    cats = cat_cache.get(col)
                    if cats is None:
                        cats = _decode_h5_strings(np.asarray(item["categories"][:]))
                        cat_cache[col] = cats
                    raw_codes = np.asarray(item["codes"][s:e])
                    return _decode_cat_codes(cats, raw_codes, col)
                if "values" in item and "mask" in item:
                    vals = _decode_h5_strings(np.asarray(item["values"][s:e]))
                    mask = np.asarray(item["mask"][s:e], dtype=bool)
                    if vals.ndim != 1 or mask.ndim != 1 or vals.shape != mask.shape:
                        raise ValueError(
                            f"HDF5 nullable /obs/{col!r} must have matching 1-D values and mask."
                        )
                    if not np.any(mask):
                        return vals
                    if vals.dtype.kind == "f":
                        return np.where(mask, np.nan, vals.astype(np.float64))
                    if vals.dtype.kind in ("i", "u"):
                        valid_m = ~mask
                        # Preserve exact 64-bit integer IDs beyond IEEE-754 float64 precision (2**53)
                        needs_obj = False
                        if bool(np.any(valid_m)) and vals.dtype.itemsize >= 8:
                            if vals.dtype.kind == "u":
                                needs_obj = bool(np.any(vals[valid_m] > np.uint64(1 << 53)))
                            else:
                                v_ok = vals[valid_m]
                                needs_obj = bool(np.any((v_ok > (1 << 53)) | (v_ok < -(1 << 53))))
                        if not needs_obj:
                            return np.where(mask, np.nan, vals.astype(np.float64))
                    out_obj = np.full(vals.shape, None, dtype=object)
                    valid_m = ~mask
                    if bool(np.any(valid_m)):
                        out_obj[valid_m] = vals[valid_m].astype(object)
                    return out_obj
                raise ValueError(
                    f"Unsupported HDF5 group encoding for /obs/{col!r}: keys={sorted(item.keys())}."
                )
            # Legacy AnnData <= 0.7 categorical dataset (integer codes + attr['categories'] ref or /obs/__categories/<col>)
            if np.issubdtype(item.dtype, np.integer) and not np.issubdtype(item.dtype, np.bool_):
                legacy_cats = _resolve_legacy_cats(obs_grp, item, col, cat_cache)
                if legacy_cats is not None:
                    return _decode_cat_codes(legacy_cats, np.asarray(item[s:e]), col)
            return _decode_h5_strings(np.asarray(item[s:e]))

        def _decode_attr_str(val: Any) -> str:
            if isinstance(val, (bytes, np.bytes_)):
                return val.decode("utf-8")
            if isinstance(val, np.ndarray) and val.size == 1:
                v0 = val.item()
                return v0.decode("utf-8") if isinstance(v0, (bytes, np.bytes_)) else str(v0)
            return str(val)

        def _read_h5_1d_item(item: Any, item_label: str) -> np.ndarray:
            if isinstance(item, h5py.Group):
                if "codes" in item and "categories" in item:
                    cats = _decode_h5_strings(np.asarray(item["categories"][:]))
                    codes = np.asarray(item["codes"][:], dtype=np.int64)
                    if cats.size == 0:
                        return np.full(codes.shape, "", dtype=str)
                    valid_c = (codes >= 0) & (codes < cats.size)
                    return np.where(valid_c, cats[np.clip(codes, 0, cats.size - 1)], "")
                if "values" in item and "mask" in item:
                    vals = _decode_h5_strings(np.asarray(item["values"][:]))
                    mask = np.asarray(item["mask"][:], dtype=bool)
                    if not np.any(mask):
                        return vals
                    return np.where(mask, "", vals.astype(str))
                raise ValueError(
                    f"Unsupported HDF5 group encoding for {item_label}: keys={sorted(item.keys())}."
                )
            return _decode_h5_strings(np.asarray(item[:]))

        def _read_h5_var_index(var_node: Any, var_path: str) -> tuple[str, ...] | None:
            if isinstance(var_node, h5py.Group):
                var_keys = {str(k) for k in var_node.keys()}
                if "_index" in var_node.attrs:
                    idx_key = _decode_attr_str(var_node.attrs["_index"])
                    if ("/" in idx_key) or (idx_key not in var_keys):
                        raise ValueError(
                            f"{var_path} declares _index={idx_key!r}, but dataset {idx_key!r} is missing."
                        )
                    idx_arr = _read_h5_1d_item(var_node[idx_key], f"{var_path}/{idx_key}")
                    return tuple(str(x) for x in idx_arr.ravel())
                for cand in ("_index", "index"):
                    if cand in var_keys:
                        idx_arr = _read_h5_1d_item(var_node[cand], f"{var_path}/{cand}")
                        return tuple(str(x) for x in idx_arr.ravel())
                return None
            if isinstance(var_node, h5py.Dataset):
                names = var_node.dtype.names
                if names:
                    if "_index" in var_node.attrs:
                        idx_key = _decode_attr_str(var_node.attrs["_index"])
                        if idx_key not in names:
                            raise ValueError(
                                f"{var_path} declares _index={idx_key!r}, but field {idx_key!r} is missing."
                            )
                        idx_arr = _decode_h5_strings(np.asarray(var_node[idx_key][:]))
                        return tuple(str(x) for x in idx_arr.ravel())
                    for cand in ("_index", "index"):
                        if cand in names:
                            idx_arr = _decode_h5_strings(np.asarray(var_node[cand][:]))
                            return tuple(str(x) for x in idx_arr.ravel())
                    return None
                if var_node.ndim == 1:
                    idx_arr = _decode_h5_strings(np.asarray(var_node[:]))
                    return tuple(str(x) for x in idx_arr.ravel())
            return None

        def _h5_var_row_count(var_node: Any) -> int | None:
            if isinstance(var_node, h5py.Dataset) and var_node.ndim >= 1:
                return int(var_node.shape[0])
            if isinstance(var_node, h5py.Group):
                for k in var_node.keys():
                    child = var_node[k]
                    if isinstance(child, h5py.Dataset) and child.ndim >= 1:
                        return int(child.shape[0])
                    if isinstance(child, h5py.Group):
                        for sub in ("codes", "values"):
                            if sub in child and isinstance(child[sub], h5py.Dataset) and child[sub].ndim >= 1:
                                return int(child[sub].shape[0])
            return None

        def _resolve_h5_softlinks(h5_file: Any, raw_path: str, max_depth: int = 16) -> str:
            norm = posixpath.normpath("/" + str(raw_path).lstrip("/"))
            for _ in range(max_depth):
                if norm == "/":
                    return ""
                parts = [p for p in norm.split("/") if p]
                rewritten = False
                prefix = ""
                for idx_p, part in enumerate(parts):
                    prefix = f"{prefix}/{part}"
                    try:
                        lnk = h5_file.get(prefix, getlink=True)
                    except (KeyError, ValueError):
                        lnk = None
                    if isinstance(lnk, h5py.SoftLink):
                        target = str(lnk.path)
                        if not target.startswith("/"):
                            target = posixpath.join(posixpath.dirname(prefix), target)
                        rest = parts[idx_p + 1 :]
                        combined = posixpath.join(target, *rest) if rest else target
                        norm = posixpath.normpath("/" + combined.lstrip("/"))
                        rewritten = True
                        break
                if not rewritten:
                    return norm.lstrip("/")
            return norm.lstrip("/")

        x_key_str = str(x_key)
        with h5py.File(h5_path, "r") as f:
            if x_key_str in f:
                raw_lookup_path = x_key_str
                x_node = f[x_key_str]
            elif "layers" in f and isinstance(f["layers"], h5py.Group) and x_key_str in f["layers"]:
                raw_lookup_path = f"layers/{x_key_str}"
                x_node = f["layers"][x_key_str]
            else:
                raise KeyError(
                    f"Matrix key {x_key!r} not found in HDF5 root or '/layers' of {h5_path}."
                )
            resolved_x_path = _resolve_h5_softlinks(f, raw_lookup_path)
            if not resolved_x_path:
                resolved_x_path = str(x_node.name).strip("/")
            if isinstance(x_node, h5py.Group):
                enc = _decode_attr_str(x_node.attrs.get("encoding-type", "csr_matrix"))
                if enc != "csr_matrix":
                    raise ValueError(
                        f"ChunkedCSRStream.from_h5ad requires cell-major CSR ('csr_matrix') or dense /X, "
                        f"got encoding-type={enc!r}."
                    )
                shape = tuple(int(v) for v in x_node.attrs["shape"])
                is_sparse_h5 = True
            else:
                shape = tuple(int(v) for v in x_node.shape)
                is_sparse_h5 = False
            if len(shape) != 2:
                raise ValueError(f"Expected 2D matrix at {x_key!r}, got shape {shape}.")
            n_cells_tot, n_genes_tot = shape

            is_raw_x = resolved_x_path == "raw" or resolved_x_path.startswith("raw/")
            if (
                (not is_raw_x)
                and (resolved_x_path != "X")
                and ("raw/X" in f)
                and (("X" not in f) or (x_node != f["X"]))
            ):
                try:
                    if x_node == f["raw/X"]:
                        is_raw_x = True
                        resolved_x_path = "raw/X"
                except Exception:
                    pass
            if (not is_raw_x) and ("raw/X" in f) and n_cells_tot > 0:
                has_noncount_x = False
                try:
                    if is_sparse_h5 and "data" in x_node:
                        sample_vals = np.asarray(x_node["data"][: min(4096, int(x_node["data"].shape[0]))], dtype=np.float64)
                    else:
                        sample_vals = np.asarray(x_node[: min(32, n_cells_tot), : min(256, n_genes_tot)], dtype=np.float64).ravel()
                    fin_sv = sample_vals[np.isfinite(sample_vals)]
                    has_noncount_x = fin_sv.size > 0 and (
                        bool(np.any(fin_sv < 0.0))
                        or bool(np.any(np.abs(fin_sv - np.rint(fin_sv)) > 1e-6))
                    )
                except Exception:
                    has_noncount_x = False
                if has_noncount_x:
                    warnings.warn(
                        f"Matrix {x_key!r} in {h5_path.name} contains negative or non-integer values "
                        f"while '/raw/X' is present (common in CELLxGENE atlases where '/X' holds "
                        f"log-normalized or scaled HVGs). Pass x_key='raw/X' for raw count modeling.",
                        UserWarning,
                        stacklevel=2,
                    )

            if gene_ids is None:
                if is_raw_x:
                    if "raw/var" in f:
                        raw_var_ids = _read_h5_var_index(f["raw/var"], "/raw/var")
                        if raw_var_ids is None:
                            raise ValueError(
                                f"'/raw/var' exists for {x_key!r} but contains no readable index "
                                f"('_index' / 'index'); refusing to fall back to '/var'. "
                                f"Pass explicit gene_ids=..."
                            )
                        if len(raw_var_ids) != n_genes_tot:
                            raise ValueError(
                                f"'/raw/var' index length ({len(raw_var_ids)}) disagrees with "
                                f"{x_key!r} n_genes ({n_genes_tot})."
                            )
                        gene_ids = raw_var_ids
                    else:
                        raise KeyError(
                            f"Matrix {x_key!r} targets '/{resolved_x_path}' under '/raw/', "
                            f"but '/raw/var' is missing in {h5_path}. Refusing to silently fall back "
                            f"to '/var' because equal width does not guarantee identical feature "
                            f"identity or order; pass explicit gene_ids=..."
                        )
                elif "var" in f:
                    var_ids = _read_h5_var_index(f["var"], "/var")
                    if var_ids is not None:
                        if len(var_ids) != n_genes_tot:
                            raise ValueError(
                                f"'/var' index length ({len(var_ids)}) disagrees with "
                                f"{x_key!r} n_genes ({n_genes_tot})."
                            )
                        gene_ids = var_ids

            if obs_cols is None:
                selected_cols: tuple[str, ...] = ()
                if "obs" in f and isinstance(f["obs"], h5py.Group):
                    selected_cols = tuple(
                        str(k) for k in f["obs"].keys() if not str(k).startswith("_")
                    )
            else:
                selected_cols = tuple(str(c) for c in obs_cols)
                if selected_cols:
                    if "obs" not in f:
                        raise KeyError(
                            f"Requested obs_cols {list(selected_cols)!r}, but '/obs' group is absent from {h5_path}."
                        )
                    obs_node = f["obs"]
                    if not isinstance(obs_node, h5py.Group):
                        raise ValueError(
                            f"Expected '/obs' to be an HDF5 group for obs_cols {list(selected_cols)!r}, "
                            f"got {type(obs_node).__name__}."
                        )
                    obs_keys = {str(k) for k in obs_node.keys()}
                    missing_cols = [c for c in selected_cols if ("/" in c) or (c not in obs_keys)]
                    if missing_cols:
                        avail_cols = sorted(obs_keys)
                        raise KeyError(
                            f"Requested obs_cols {missing_cols!r} not found in '/obs' of {h5_path}; "
                            f"available columns: {avail_cols}."
                        )

        def _factory() -> Iterator[tuple[_SimpleCSR, dict[str, Any]]]:
            with h5py.File(h5_path, "r") as f:
                if x_key_str in f:
                    x_node = f[x_key_str]
                elif "layers" in f and isinstance(f["layers"], h5py.Group) and x_key_str in f["layers"]:
                    x_node = f["layers"][x_key_str]
                else:
                    raise KeyError(
                        f"Matrix key {x_key!r} not found in HDF5 root or '/layers' of {h5_path}."
                    )
                obs_grp = f["obs"] if "obs" in f else None
                obs_keys_f = (
                    {str(k) for k in obs_grp.keys()}
                    if (obs_grp is not None and isinstance(obs_grp, h5py.Group))
                    else set()
                )
                cat_cache: dict[str, np.ndarray] = {}
                for start in range(0, n_cells_tot, csz):
                    end = min(start + csz, n_cells_tot)
                    n_c = end - start
                    if is_sparse_h5:
                        ip_slice = np.asarray(x_node["indptr"][start : end + 1], dtype=np.int64)
                        p0, p1 = int(ip_slice[0]), int(ip_slice[-1])
                        idx_slice = np.ascontiguousarray(x_node["indices"][p0:p1], dtype=np.int32)
                        dat_slice = np.ascontiguousarray(x_node["data"][p0:p1], dtype=np.float64)
                        # Cell-major (n_c, G) CSR -> gene-major (G, n_c) CSR without densifying
                        ch_csr = _SimpleCSC(
                            dat_slice, idx_slice, ip_slice - p0, (n_genes_tot, n_c)
                        ).tocsr()
                    else:
                        dense_slab = np.asarray(x_node[start:end, :], dtype=np.float64)
                        ch_csr = _dense_to_csr(dense_slab.T)
                    meta_c: dict[str, Any] = {}
                    if selected_cols:
                        if obs_grp is None or not isinstance(obs_grp, h5py.Group):
                            raise KeyError(
                                f"Requested obs_cols {list(selected_cols)!r}, but '/obs' group is absent from {h5_path}."
                            )
                        for col in selected_cols:
                            if ("/" in col) or (col not in obs_keys_f):
                                avail_cols = sorted(obs_keys_f)
                                raise KeyError(
                                    f"Requested obs_col {col!r} not found in '/obs' of {h5_path}; "
                                    f"available columns: {avail_cols}."
                                )
                            meta_c[col] = _read_obs_slice(obs_grp, col, start, end, cat_cache)
                    if meta_fn is not None:
                        meta_c = dict(meta_fn(meta_c, start, end))
                    yield ch_csr, meta_c

        return cls(
            _factory,
            n_genes=n_genes_tot,
            gene_ids=gene_ids,
            n_cells=n_cells_tot,
            chunk_cells=csz,
            source_type="h5ad",
            orientation="genes_by_cells",
        )


# =============================================================================
# Internal Helpers: Metadata Extraction, Canonical Keys, Design & EB
# =============================================================================


def _preserve_meta_array(raw_v: Any, field_name: str) -> np.ndarray:
    """Convert chunk metadata to ndarray while rejecting masked values and preserving mixed scalar types."""
    if np.ma.is_masked(raw_v):
        raise ValueError(f"Chunk metadata field {field_name!r} must not contain masked values.")
    if isinstance(raw_v, np.ndarray):
        return raw_v
    if isinstance(raw_v, (list, tuple)) and len(raw_v) > 0:
        kinds_m: set[str] = set()
        for x in raw_v:
            if isinstance(x, (bool, np.bool_)):
                kinds_m.add("bool")
            elif isinstance(x, (int, float, np.integer, np.floating)):
                kinds_m.add("num")
            elif isinstance(x, (str, np.str_)):
                kinds_m.add("str")
            elif isinstance(x, (bytes, np.bytes_)):
                kinds_m.add("bytes")
            else:
                kinds_m.add(type(x).__qualname__)
        if len(kinds_m) > 1 or any(isinstance(x, tuple) for x in raw_v):
            out = np.empty(len(raw_v), dtype=object)
            out[:] = raw_v
            return out
    return np.asarray(raw_v)


def _get_meta_field(
    meta: Mapping[str, Any],
    primary: str,
    aliases: tuple[str, ...] = (),
    *,
    required: bool = True,
) -> np.ndarray | None:
    if primary in meta and meta[primary] is not None:
        return _preserve_meta_array(meta[primary], primary)
    for al in aliases:
        if al in meta and meta[al] is not None:
            return _preserve_meta_array(meta[al], al)
    if required:
        avail = sorted(meta.keys())
        raise KeyError(
            f"Required chunk_meta key {primary!r} (aliases {aliases}) not found; available keys: {avail}."
        )
    return None


def _has_duplicate_row_cols(csr: _SimpleCSR) -> bool:
    """Fast O(nnz) check for unsorted or duplicate column indices within any CSR row."""
    if csr.data.size <= 1:
        return False
    G = int(csr.shape[0])
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int32)
    row_ids = np.repeat(np.arange(G, dtype=np.int64), np.diff(indptr))
    same_row = row_ids[1:] == row_ids[:-1]
    return bool(np.any(same_row & (indices[1:] <= indices[:-1])))


def _valid_csr_rows_masked(csr: _SimpleCSR, col_mask: np.ndarray) -> np.ndarray:
    """Return boolean `(G,)` row validity mask checking only entries whose column is in `col_mask`."""
    G = int(csr.shape[0])
    valid = np.ones(G, dtype=bool)
    if csr.data.size == 0 or not np.any(col_mask):
        return valid
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int32)
    data = np.asarray(csr.data, dtype=np.float64)
    in_mask = col_mask[indices]
    bad = in_mask & ((~np.isfinite(data)) | (data < 0.0))
    if np.any(bad):
        row_ids = np.repeat(np.arange(G, dtype=np.int64), np.diff(indptr))
        valid[row_ids[bad]] = False
    return valid


def _unique_ids_with_inverse(raw: np.ndarray) -> tuple[list[Any], np.ndarray]:
    """Return `(unique_values, inverse_codes)` safely supporting both typed and mixed-type object arrays."""
    arr = np.asarray(raw).reshape(-1)
    if arr.dtype != object:
        uniq, inv = np.unique(arr, return_inverse=True)
        vals = [u.item() if hasattr(u, "item") else u for u in uniq]
        return vals, inv.astype(np.int64, copy=False)
    seen: dict[Any, int] = {}
    vals_obj: list[Any] = []
    inv_obj = np.empty(arr.shape[0], dtype=np.int64)
    for i in range(arr.shape[0]):
        v = arr[i].item() if hasattr(arr[i], "item") else arr[i]
        k = id_key(v)
        idx = seen.get(k)
        if idx is None:
            idx = len(vals_obj)
            seen[k] = idx
            vals_obj.append(v)
        inv_obj[i] = idx
    return vals_obj, inv_obj


def _chunk_rle_sf(
    ch_csr: _SimpleCSR,
    rle_keep_rows: np.ndarray,
    rle_geo_ref: np.ndarray,
    ll_c: np.ndarray,
    mean_log_lib: float,
) -> np.ndarray:
    """Compute per-cell RLE size factors for a chunk, coalescing any duplicate CSR entries first."""
    n_c = int(ch_csr.shape[1])
    sub_r = ch_csr[rle_keep_rows]
    if _has_duplicate_row_cols(sub_r):
        sub_r = sub_r.copy()
        sub_r.sum_duplicates()
    n_rk = int(sub_r.shape[0])
    csc_r = sub_r.tocsc()
    rle_sf_c = np.empty(n_c, dtype=np.float64)
    mid_idx = np.array([(n_rk - 1) // 2, n_rk // 2], dtype=np.int64)
    for ci in range(n_c):
        p0, p1 = int(csc_r.indptr[ci]), int(csc_r.indptr[ci + 1])
        if p1 > p0:
            ratios = csc_r.data[p0:p1] / rle_geo_ref[csc_r.indices[p0:p1]]
            imp_z = n_rk - ratios.size
            ranks = mid_idx[mid_idx >= imp_z] - imp_z
            val = 0.5 * float(np.sum(np.partition(ratios, ranks)[ranks])) if ranks.size else 0.0
            rle_sf_c[ci] = val if val > 0.0 else float(np.mean(ratios) * (ratios.size / n_rk))
        else:
            rle_sf_c[ci] = math.exp(ll_c[ci] - mean_log_lib)
    return np.where(rle_sf_c > 0.0, rle_sf_c, 1.0)


def _chunk_cell_log_lib(csr: _SimpleCSR, valid_rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute overflow-safe `(log_lib, lib_total)` per cell for a chunk in O(nnz)."""
    G, N_c = int(csr.shape[0]), int(csr.shape[1])
    if G == 0 or N_c == 0 or csr.data.size == 0:
        return np.zeros(N_c, dtype=np.float64), np.zeros(N_c, dtype=np.float64)
    use = csr if (valid_rows is None or bool(np.all(valid_rows))) else csr[valid_rows]
    if use.data.size == 0:
        return np.zeros(N_c, dtype=np.float64), np.zeros(N_c, dtype=np.float64)
    peak = np.zeros(N_c, dtype=np.float64)
    nz = (use.data > 0.0) & np.isfinite(use.data)
    if not np.any(nz):
        return np.zeros(N_c, dtype=np.float64), np.zeros(N_c, dtype=np.float64)
    cols = np.asarray(use.indices[nz], dtype=np.int64)
    vals = np.asarray(use.data[nz], dtype=np.float64)
    np.maximum.at(peak, cols, vals)
    scaled_tot = np.bincount(cols, weights=vals / peak[cols], minlength=N_c)
    log_lib = np.zeros(N_c, dtype=np.float64)
    pos = peak > 0.0
    log_lib[pos] = np.log(peak[pos]) + np.log(scaled_tot[pos])
    lib_tot = np.zeros(N_c, dtype=np.float64)
    lib_tot[pos] = peak[pos] * scaled_tot[pos]
    return log_lib, lib_tot


def _build_streaming_design_transform(
    x_min: np.ndarray,
    x_max: np.ndarray,
    dx_sum: np.ndarray,
    dxtx: np.ndarray,
    x_anchor: np.ndarray,
    n_total: int,
    contrast: np.ndarray,
) -> dict[str, Any]:
    """Exact shifted-origin streaming equivalent of `quickmaffs_sparse.cpp` design centering, scaling, and `observed_basis`."""
    F = int(contrast.shape[0])
    c_in = np.asarray(contrast, dtype=np.float64).reshape(F)
    n_f = float(n_total)
    intercept = F
    shift = np.zeros(F, dtype=np.float64)
    for j in range(F):
        if x_min[j] != x_max[j]:
            shift[j] = float(x_min[j])
        elif x_min[j] != 0.0 and intercept == F:
            intercept = j

    implicit = np.empty(0, dtype=np.float64)
    constant_value = 1.0
    constant_contrast = 0.0
    if intercept == F:
        # Check for implicit intercept X @ u == 1 using column-equilibrated shifted-origin Gram
        raw_scale = np.maximum(np.maximum(np.abs(x_min), np.abs(x_max)), 1.0)
        x_sum_raw = dx_sum + n_f * x_anchor
        xtx_raw = (
            dxtx
            + np.outer(dx_sum, x_anchor)
            + np.outer(x_anchor, dx_sum)
            + n_f * np.outer(x_anchor, x_anchor)
        )
        inv_rs = 1.0 / raw_scale
        xtx_eq = xtx_raw * np.outer(inv_rs, inv_rs)
        x_sum_eq = x_sum_raw * inv_rs
        u_eq, _, _, _ = np.linalg.lstsq(xtx_eq, x_sum_eq, rcond=1e-12)
        res2 = float(u_eq @ (xtx_eq @ u_eq) - 2.0 * (u_eq @ x_sum_eq) + n_f)
        u_cand = u_eq * inv_rs
        if np.all(np.isfinite(u_cand)) and res2 <= 1e-16 * max(n_f, 1.0):
            implicit = u_cand.astype(np.float64)
            intercept = int(np.argmax(np.abs(implicit)))
            shift[intercept] = 0.0
            constant_contrast = float(np.dot(implicit, c_in))
        else:
            shift[:] = 0.0
    else:
        constant_value = float(x_anchor[intercept])
        constant_contrast = float(c_in[intercept])

    col_scale = np.zeros(F, dtype=np.float64)
    shift_ratio = np.zeros(F, dtype=np.float64)
    c_scaled = np.empty(F, dtype=np.float64)
    for j in range(F):
        if implicit.size > 0 and j == intercept:
            col_scale[j] = 1.0
        else:
            col_scale[j] = max(abs(float(x_min[j]) - shift[j]), abs(float(x_max[j]) - shift[j]))
            if col_scale[j] == 0.0:
                col_scale[j] = 1.0
        cj = float(c_in[j])
        if intercept != F:
            shift_ratio[j] = shift[j] / constant_value
            if j == intercept:
                cj = constant_contrast
            cj -= constant_contrast * shift_ratio[j]
        c_scaled[j] = cj / col_scale[j]

    # Exact shifted-origin Gram G_s = X_scaled^T X_scaled (zero catastrophic cancellation on huge constant offsets!)
    # Since x_i - shift = (x_i - x_anchor) + ds with ds = x_anchor - shift = O(range),
    # (X - 1 shift^T)^T (X - 1 shift^T) = dxtx + dx_sum ds^T + ds dx_sum^T + N ds ds^T.
    ds = x_anchor - shift
    G_s = np.empty((F, F), dtype=np.float64)
    for r in range(F):
        is_imp_r = (implicit.size > 0) and (r == intercept)
        for c in range(r, F):
            is_imp_c = (implicit.size > 0) and (c == intercept)
            if is_imp_r and is_imp_c:
                val = n_f
            elif is_imp_r:
                val = (dx_sum[c] + n_f * ds[c]) / col_scale[c]
            elif is_imp_c:
                val = (dx_sum[r] + n_f * ds[r]) / col_scale[r]
            else:
                val = (
                    dxtx[r, c]
                    + dx_sum[r] * ds[c]
                    + ds[r] * dx_sum[c]
                    + n_f * ds[r] * ds[c]
                ) / (col_scale[r] * col_scale[c])
            G_s[r, c] = G_s[c, r] = val

    # Exact pivoted modified Gram-Schmidt matching `observed_basis` in native/quickmaffs_design.hpp
    eps_f64 = float(np.finfo(np.float64).eps)
    eps_mgs = 1024.0 * eps_f64 * math.sqrt(float(max(n_total, 1)))
    c_max = float(np.max(np.abs(c_scaled))) if F > 0 else 0.0
    norm_thresh = eps_f64 * float(max(n_total, F)) * math.sqrt(float(max(n_total, 1)))

    remaining = list(range(F))
    res_coeffs = np.eye(F, dtype=np.float64)  # row j represents residual column j as X_s @ res_coeffs[j]
    basis_coeffs: list[np.ndarray] = []
    independent: list[int] = []
    nulls: list[np.ndarray] = []
    estimable = True

    while remaining:
        best_pos = 0
        best_en = -1.0
        for pos, j in enumerate(remaining):
            rc = res_coeffs[j]
            en = float(rc @ (G_s @ rc))
            if en > best_en:
                best_en = en
                best_pos = pos
        j = remaining.pop(best_pos)

        b = np.zeros(F, dtype=np.float64)
        b[j] = 1.0
        err_b = np.zeros(F, dtype=np.float64)
        for _ in range(2):
            for bk in basis_coeffs:
                v_nrm = math.sqrt(max(float(b @ (G_s @ b)), 0.0))
                a = float(b @ (G_s @ bk))
                step_err = eps_mgs * v_nrm
                abk = np.abs(bk)
                err_b += step_err * abk + eps_mgs * abs(a) * abk
                b = b - a * bk

        norm = math.sqrt(max(float(b @ (G_s @ b)), 0.0))
        if norm > norm_thresh:
            b = b / norm
            for other in remaining:
                ro = res_coeffs[other]
                proj = float(b @ (G_s @ ro))
                res_coeffs[other] = ro - proj * b
            independent.append(j)
            basis_coeffs.append(b)
        else:
            if c_max > 0.0 and math.isfinite(c_max):
                ch = c_scaled / c_max
                err = float(np.dot(b, ch))
                bound = float(np.sum((1e-8 * np.abs(b) + err_b) * np.abs(ch)))
                if abs(err) > bound:
                    estimable = False
            elif not math.isfinite(c_max):
                estimable = False
            b_null = b.copy()
            for v_n in nulls:
                b_null = b_null - float(np.dot(v_n, b_null)) * v_n
            nrm_n = float(np.linalg.norm(b_null))
            if nrm_n > 0.0:
                nulls.append(b_null / nrm_n)

    # T_rot[j, :] = coordinates[j] so x_rot = x_scaled @ T_rot.T and c_rot = T_rot @ c_scaled
    T_rot = np.zeros((F, F), dtype=np.float64)
    sqrt_n = math.sqrt(float(max(n_total, 1)))
    for k_i, j in enumerate(independent):
        T_rot[j, :] = basis_coeffs[k_i] * sqrt_n

    c_rot = T_rot @ c_scaled
    contrast_scale = float(np.max(np.abs(c_rot))) if F > 0 else 1.0
    if not (math.isfinite(contrast_scale) and contrast_scale > 0.0):
        contrast_scale = 1.0
    c_unit = c_rot / contrast_scale

    G_rot = T_rot @ G_s @ T_rot.T
    G_rot = 0.5 * (G_rot + G_rot.T)
    xtx_inv = _invert_spd_with_ridge_np(G_rot, 1e-10)

    # Exact orthonormal column whitening for Mallows leverage weights (`mallows_leverage_weights`)
    rank_x = len(independent)
    W_q = np.zeros((F, rank_x), dtype=np.float64)
    if rank_x > 0:
        for k_i, j in enumerate(independent):
            W_q[j, k_i] = 1.0 / sqrt_n
    mallows_thresh = min(0.5, max(3.0 * float(rank_x) / float(max(n_total, 1)), 0.025))

    return {
        "F": F,
        "intercept": intercept,
        "shift": shift,
        "shift_ratio": shift_ratio,
        "col_scale": col_scale,
        "implicit": implicit,
        "T_rot": T_rot,
        "G_s": G_s,
        "G_rot": G_rot,
        "xtx_inv": xtx_inv,
        "c_scaled": c_scaled,
        "c_rot": c_rot,
        "c_unit": c_unit,
        "contrast_scale": contrast_scale,
        "rank_x": rank_x,
        "estimable": estimable,
        "nulls": nulls,
        "W_q": W_q,
        "mallows_thresh": mallows_thresh,
    }


def _transform_chunk_design(X_raw: np.ndarray, dinfo: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map raw chunk design `X_raw (N_c, F)` to `(X_rot, h_w, h_ols)` matching `quickmaffs_sparse.cpp`."""
    shift = dinfo["shift"]
    col_scale = dinfo["col_scale"]
    implicit = dinfo["implicit"]
    intercept = int(dinfo["intercept"])
    T_rot = dinfo["T_rot"]
    W_q = dinfo["W_q"]
    mallows_thresh = float(dinfo["mallows_thresh"])
    xtx_inv = dinfo["xtx_inv"]

    X_s = (X_raw - shift[None, :]) / col_scale[None, :]
    if implicit.size > 0:
        X_s[:, intercept] = 1.0
    X_rot = np.ascontiguousarray(X_s @ T_rot.T, dtype=np.float64)

    if W_q.shape[1] > 0:
        Q_c = X_rot @ W_q
        h_ii = np.sum(Q_c * Q_c, axis=1)
        h_w = np.where(
            h_ii > mallows_thresh,
            np.sqrt(mallows_thresh / np.maximum(h_ii, 1e-12)),
            1.0,
        )
    else:
        h_w = np.ones(X_raw.shape[0], dtype=np.float64)
    h_ols = np.clip(np.sum((X_rot @ xtx_inv) * X_rot, axis=1), 0.0, 0.75)
    return X_rot, np.ascontiguousarray(h_w, dtype=np.float64), np.ascontiguousarray(h_ols, dtype=np.float64)


def _restore_beta_to_raw(beta_rot: np.ndarray, dinfo: Mapping[str, Any]) -> np.ndarray:
    """Restore rotated-coordinate `beta (G, F)` back to original caller design coordinates."""
    T_rot = dinfo["T_rot"]
    nulls = dinfo["nulls"]
    col_scale = dinfo["col_scale"]
    shift_ratio = dinfo["shift_ratio"]
    intercept = int(dinfo["intercept"])
    implicit = dinfo["implicit"]
    F = int(dinfo["F"])

    # beta_s[g] = T_rot.T @ beta_rot[g]  (matches ObservedBasis::restore)
    out = beta_rot @ T_rot
    for v_n in nulls:
        out = out - np.outer(out @ v_n, v_n)
    out = out / col_scale[None, :]
    if intercept != F:
        corr = out @ shift_ratio
        out[:, intercept] -= corr
        if implicit.size > 0:
            lvl = out[:, intercept].copy()
            out[:, intercept] = 0.0
            out += lvl[:, None] * implicit[None, :]
    return out


def _invert_spd_with_ridge_np(a: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """Exact Cholesky SPD inverse with adaptive ridge escalation matching `invert_spd_with_ridge`."""
    f = a.shape[0]
    reg = float(ridge)
    eye = np.eye(f, dtype=np.float64)
    for _ in range(8):
        mat = 0.5 * (a + a.T) + reg * eye
        try:
            L = np.linalg.cholesky(mat)
            if np.all(np.isfinite(L)) and np.all(np.diag(L) > 1e-7):
                Linv = np.linalg.solve(L, eye)
                inv = Linv.T @ Linv
                return 0.5 * (inv + inv.T)
        except np.linalg.LinAlgError:
            pass
        reg = 1e-8 if reg <= 0.0 else reg * 100.0
    return eye.copy()


def _solve_spd_with_ridge_np(a: np.ndarray, b: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Exact Cholesky SPD solve with adaptive ridge escalation matching `solve_spd_with_ridge`."""
    f = a.shape[0]
    reg = float(ridge)
    eye = np.eye(f, dtype=np.float64)
    for _ in range(8):
        mat = 0.5 * (a + a.T) + reg * eye
        try:
            L = np.linalg.cholesky(mat)
            if np.all(np.isfinite(L)) and np.all(np.diag(L) > 1e-7):
                y = np.linalg.solve(L, b)
                x = np.linalg.solve(L.T, y)
                if np.all(np.isfinite(x)):
                    return x
        except np.linalg.LinAlgError:
            pass
        reg = 1e-8 if reg <= 0.0 else reg * 100.0
    return np.zeros(f, dtype=np.float64)


def _cluster_grams_to_rotated(
    dx_sum_cl: np.ndarray,
    dxtx_cl: np.ndarray,
    cl_counts: np.ndarray,
    x_anchor: np.ndarray,
    dinfo: Mapping[str, Any],
) -> np.ndarray:
    """Convert shifted-origin per-cluster design moments into rotated/whitened cluster Grams `(P, F, F)`."""
    P, F = dx_sum_cl.shape
    shift = dinfo["shift"]
    col_scale = dinfo["col_scale"]
    implicit = dinfo["implicit"]
    intercept = int(dinfo["intercept"])
    T_rot = dinfo["T_rot"]
    ds = x_anchor - shift
    out = np.empty((P, F, F), dtype=np.float64)
    for p in range(P):
        np_f = float(cl_counts[p])
        dxs = dx_sum_cl[p]
        dxt = dxtx_cl[p]
        G_s_p = np.empty((F, F), dtype=np.float64)
        for r in range(F):
            is_imp_r = (implicit.size > 0) and (r == intercept)
            for c in range(r, F):
                is_imp_c = (implicit.size > 0) and (c == intercept)
                if is_imp_r and is_imp_c:
                    val = np_f
                elif is_imp_r:
                    val = (dxs[c] + np_f * ds[c]) / col_scale[c]
                elif is_imp_c:
                    val = (dxs[r] + np_f * ds[r]) / col_scale[r]
                else:
                    val = (
                        dxt[r, c]
                        + dxs[r] * ds[c]
                        + ds[r] * dxs[c]
                        + np_f * ds[r] * ds[c]
                    ) / (col_scale[r] * col_scale[c])
                G_s_p[r, c] = G_s_p[c, r] = val
        G_r_p = T_rot @ G_s_p @ T_rot.T
        out[p] = 0.5 * (G_r_p + G_r_p.T)
    return out


def _check_design_cluster_replicated_from_grams(
    xtx_total: np.ndarray,
    xtx_clusters: np.ndarray,
    c_unit: np.ndarray,
) -> bool:
    """Exact cluster-drop estimability check matching `check_design_cluster_replicated` using O(P F^2) grams."""
    P, F, _ = xtx_clusters.shape
    if P < 2:
        return False
    c_norm2 = float(np.dot(c_unit, c_unit))
    if not (math.isfinite(c_norm2) and c_norm2 > 0.0):
        return False
    for p in range(P):
        gram_loo = xtx_total - xtx_clusters[p]
        gram_loo = 0.5 * (gram_loo + gram_loo.T)
        ev, U = np.linalg.eigh(gram_loo)
        d_max = float(np.max(ev)) if F > 0 else 0.0
        if not (math.isfinite(d_max) and d_max > 1e-30):
            return False
        tol = 1e-12 * d_max
        null_mask = ev <= tol
        if np.any(null_mask):
            proj = U[:, null_mask].T @ c_unit
            if float(np.dot(proj, proj)) > 1e-14 * c_norm2:
                return False
    return True


def _check_cluster_design_leverage_from_grams(
    xtx_total: np.ndarray,
    xtx_clusters: np.ndarray,
    c_unit: np.ndarray,
) -> tuple[bool, float]:
    """Exact cluster-level contrast-coupled design leverage check using O(P F^2) grams.

    Returns ``(not_dominated, max_eig_cl)`` matching ``huber_nb._check_cluster_design_leverage``.
    """
    P, F, _ = xtx_clusters.shape
    if P < 2 or F == 0:
        return False, 1.0
    H = 0.5 * (xtx_total + xtx_total.T)
    eig_h, U_h = np.linalg.eigh(H)
    d_max = float(np.max(eig_h)) if eig_h.size else 0.0
    if not (d_max > 1e-30 and math.isfinite(d_max)):
        return False, 1.0
    pos = eig_h > 1e-12 * d_max
    inv_sq = np.where(pos, 1.0 / np.sqrt(np.maximum(eig_h, 1e-300)), 0.0)
    B_half = (U_h * inv_sq[None, :]) @ U_h.T
    v_w = B_half @ c_unit
    v_norm2 = float(np.dot(v_w, v_w))
    if not (v_norm2 > 1e-30 and math.isfinite(v_norm2)):
        return False, 1.0

    max_eig = 0.0
    not_dom = True
    for p in range(P):
        Sp = B_half @ xtx_clusters[p] @ B_half
        Sp = 0.5 * (Sp + Sp.T)
        lam, Q = np.linalg.eigh(Sp)
        lam_pos = np.maximum(lam, 0.0)
        vt = Q.T @ v_w
        coupled = (vt * vt) > 1e-8 * v_norm2
        eig_p = float(np.max(np.where(coupled, lam_pos, 0.0)))
        if eig_p > max_eig:
            max_eig = eig_p
        cl_info = float(np.sum(lam_pos * (vt * vt)))
        if eig_p > 0.99 and cl_info > 0.5 * v_norm2:
            not_dom = False
    return not_dom, max_eig


def _apply_eb_dispersion_moderation_np(
    phi_group: np.ndarray,
    mubar_group: np.ndarray,
    valid_gene: np.ndarray,
    group_counts: np.ndarray,
    prior_df: float = _PRIOR_DF,
) -> None:
    """In-place exact abundance-stratified log-dispersion moderation matching `quickmaffs_sparse.cpp`."""
    eligible = np.flatnonzero(valid_gene)
    g_cnt = int(eligible.size)
    if prior_df <= 0.0 or g_cnt == 0:
        return
    K = int(phi_group.shape[1])
    n_bins = min(10, max(1, g_cnt // 50))
    for k in range(K):
        nk = float(group_counts[k])
        if nk >= 100.0 or nk <= 0.0:
            continue
        w_prior = 1.0 if nk <= 1.0 else (prior_df / (prior_df + max(nk - 1.0, 1.0)))
        log_mu = np.log1p(np.maximum(mubar_group[eligible, k], 0.0))
        phi_k = phi_group[eligible, k].copy()
        med_all = float(np.median(phi_k))
        trend = np.full(g_cnt, med_all, dtype=np.float64)
        if n_bins > 1:
            qs = np.quantile(log_mu, np.linspace(0.0, 1.0, n_bins + 1))
            qs[0] -= 1e-6
            qs[-1] += 1e-6
            for b in range(n_bins):
                bm = (log_mu >= qs[b]) & (log_mu <= qs[b + 1])
                if np.any(bm):
                    trend[bm] = float(np.median(phi_k[bm]))
        phi_group[eligible, k] = np.exp(
            (1.0 - w_prior) * np.log(np.maximum(phi_k, 1e-12))
            + w_prior * np.log(np.maximum(trend, 1e-4))
        )


def _apply_global_eb_streaming(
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
    c_scale: float,
    K_grp: int,
    n_clusters: int,
    has_clusters: bool,
    small_arm: float,
    large_arm: float,
    arm_eff: np.ndarray,
    eb_small_n_threshold: float,
    eb_mode: str,
    allow_underdispersion: bool,
    score_gram_sum: np.ndarray | None = None,
    score_gram_diag_norm_sum: float = 0.0,
    score_gram_n_genes: int = 0,
    max_cluster_leverage: float | np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Zero-O(N) global EB moderation matching `_apply_global_eb_singlecell` and `quickmaffs_sparse.cpp`."""
    G = out_lfc.shape[0]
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

    lfc_u = out_lfc * inv_c
    var_sand_u = var_sand_raw * inv_c2
    model_var_u = ((out_se_model * inv_c) * _LN2) ** 2
    pvar_u = poisson_var * inv_c2
    var_final_u = var_sand_u.copy()
    df_post = df_raw.copy()
    matrix_eb_info: dict[str, Any] | None = None
    eb_ran = False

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
            ref_20 = 20.0 * float(trigamma(20.0))
            use_kurt = eb_ran or (n_apply > 1 and med_df >= 20.0)
            if use_kurt:
                shape = np.maximum(np.minimum(gene_shape, typ_shape) if eb_ran else gene_shape, 0.25)
                small = eb_apply & (shape < 20.0)
                if np.any(small):
                    k = shape[small]
                    tg = np.array([float(trigamma(float(kv))) for kv in k], dtype=np.float64)
                    var_final_u[small] *= np.maximum(1.0, k * tg / ref_20)
                    df_post[small] = np.minimum(df_post[small], np.maximum(1.0, 4.0 + 3.0 * k))
        se_unit = np.sqrt(np.maximum(var_final_u[eb_apply], 1e-18)) * _INV_LN2
        out_df[eb_apply] = df_post[eb_apply]
        out_t[eb_apply] = lfc_u[eb_apply] / np.maximum(se_unit, 1e-12)
        out_se[eb_apply] = se_unit * c_scale
        out_p[eb_apply] = _student_t_two_sided_p(out_t[eb_apply], out_df[eb_apply])

    return matrix_eb_info


# =============================================================================
# Pure-NumPy Fallback Chunk Accumulators (Exact Parity with C++17 Kernels)
# =============================================================================


def _irls_chunk_accum_python(
    csr: _SimpleCSR,
    X_c: np.ndarray,
    log_off_c: np.ndarray,
    obs_w_c: np.ndarray,
    grp_c: np.ndarray,
    beta: np.ndarray,
    phi: np.ndarray,
    active_mask: np.ndarray,
    c_huber: float,
    h_acc: np.ndarray,
    g_acc: np.ndarray,
    sum_mu2_acc: np.ndarray | None,
    sum_resid2_minus_mu_acc: np.ndarray | None,
    sum_mu_acc: np.ndarray | None,
    n_nz_acc: np.ndarray | None,
    disp_w_c: np.ndarray | None = None,
) -> None:
    """Exact pure-NumPy fallback matching `quickmaffs_csr_irls_chunk_accum_f64`."""
    G, N_c = int(csr.shape[0]), int(csr.shape[1])
    if G == 0 or N_c == 0:
        return
    K = int(phi.shape[1])
    finite_c = math.isfinite(c_huber)
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int32)
    data = np.asarray(csr.data, dtype=np.float64)

    act_idx = np.flatnonzero(active_mask)
    if act_idx.size == 0:
        return

    # Process in bounded gene blocks to keep peak working RAM tiny
    g_blk = 64
    for b0 in range(0, act_idx.size, g_blk):
        g_ids = act_idx[b0 : b0 + g_blk]
        B = int(g_ids.size)
        Y_blk = np.zeros((B, N_c), dtype=np.float64)
        for loc_i, g in enumerate(g_ids):
            s0, s1 = int(indptr[int(g)]), int(indptr[int(g) + 1])
            if s1 > s0:
                np.add.at(Y_blk[loc_i], indices[s0:s1], data[s0:s1])
        Y_blk = np.maximum(Y_blk, 0.0)
        if n_nz_acc is not None:
            n_nz_acc[g_ids] += np.sum(Y_blk > 0.0, axis=1, dtype=np.int64)

        eta = np.clip(log_off_c[None, :] + beta[g_ids] @ X_c.T, -20.0, 40.0)
        mu = np.exp(eta)
        phi_mat = phi[g_ids][:, grp_c]
        if finite_c:
            v_nb = mu + phi_mat * (mu * mu)
            sd_nb = np.sqrt(v_nb)
            a_i, m_i, _, _, _, _ = _nb_huber_moments_ext_vec(mu, phi_mat, c_huber)
            r_nb = (Y_blk - mu) / sd_nb
            psi_adj = np.clip(r_nb, -c_huber, c_huber) - a_i
            m_val = np.maximum(m_i, 1e-8)
            g_sc = obs_w_c[None, :] * (mu / sd_nb) * psi_adj
            bw = obs_w_c[None, :] * (mu * mu / v_nb) * m_val
        else:
            inv_fac = obs_w_c[None, :] / (1.0 + phi_mat * mu)
            g_sc = (Y_blk - mu) * inv_fac
            bw = mu * inv_fac

        g_acc[g_ids] += g_sc @ X_c
        h_acc[g_ids] += np.einsum("bn,ni,nj->bij", bw, X_c, X_c)
        if sum_mu_acc is not None or sum_mu2_acc is not None or sum_resid2_minus_mu_acc is not None:
            dy = Y_blk - mu
            for k in range(K):
                km = grp_c == k
                if not np.any(km):
                    continue
                dw_k = None if disp_w_c is None else disp_w_c[km]
                if sum_mu_acc is not None:
                    sum_mu_acc[g_ids, k] += np.sum(mu[:, km], axis=1) if dw_k is None else (mu[:, km] @ dw_k)
                if sum_mu2_acc is not None:
                    m2k = mu[:, km] ** 2
                    sum_mu2_acc[g_ids, k] += np.sum(m2k, axis=1) if dw_k is None else (m2k @ dw_k)
                if sum_resid2_minus_mu_acc is not None:
                    rk = dy[:, km] ** 2 - mu[:, km]
                    sum_resid2_minus_mu_acc[g_ids, k] += np.sum(rk, axis=1) if dw_k is None else (rk @ dw_k)


def _disp_chunk_accum_python(
    csr: _SimpleCSR,
    X_c: np.ndarray,
    log_off_c: np.ndarray,
    obs_w_c: np.ndarray,
    hat_h_fixed_c: np.ndarray | None,
    grp_c: np.ndarray,
    beta: np.ndarray,
    phi_prev: np.ndarray | None,
    b_inv: np.ndarray | None,
    phi_cands: np.ndarray,
    active_gk: np.ndarray,
    c_huber: float,
    c_disp: float,
    u_acc: np.ndarray,
    sum_mu_acc: np.ndarray | None,
    disp_w_c: np.ndarray | None = None,
) -> None:
    """Exact pure-NumPy fallback matching `quickmaffs_csr_disp_chunk_accum_f64` (plus optional disp_w_c)."""
    G, N_c = int(csr.shape[0]), int(csr.shape[1])
    if G == 0 or N_c == 0:
        return
    K, M = int(phi_cands.shape[1]), int(phi_cands.shape[2])
    finite_c = math.isfinite(c_huber)
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int32)
    data = np.asarray(csr.data, dtype=np.float64)

    active_genes = np.flatnonzero(np.any(active_gk, axis=1))
    for g in active_genes:
        gi = int(g)
        y_row = np.zeros(N_c, dtype=np.float64)
        s0, s1 = int(indptr[gi]), int(indptr[gi + 1])
        if s1 > s0:
            np.add.at(y_row, indices[s0:s1], data[s0:s1])
        y_row = np.maximum(y_row, 0.0)
        mu_raw = np.exp(np.clip(log_off_c + X_c @ beta[gi], -20.0, 40.0))

        if hat_h_fixed_c is not None:
            hi = np.clip(hat_h_fixed_c, 0.0, 0.75)
        else:
            assert phi_prev is not None and b_inv is not None
            phip = phi_prev[gi, grp_c]
            v_nb = mu_raw + phip * (mu_raw * mu_raw)
            if finite_c:
                _, m_i, _, _, _, _ = _nb_huber_moments_ext_vec(mu_raw, phip, c_huber)
                m_val = np.maximum(m_i, 1e-8)
            else:
                m_val = np.ones(N_c, dtype=np.float64)
            bw = obs_w_c * (mu_raw * mu_raw / v_nb) * m_val
            qf = np.sum((X_c @ b_inv[gi]) * X_c, axis=1)
            hi = np.clip(bw * qf, 0.0, 0.75)

        mu = np.maximum(mu_raw, 1e-6)
        ci = _disp_c_eff(mu, c_disp)
        c2 = ci * ci
        num2 = ((y_row - mu) ** 2) / np.maximum(1.0 - hi, 0.25)

        for k in range(K):
            if not active_gk[gi, k]:
                continue
            km = grp_c == k
            if not np.any(km):
                continue
            mu_k = mu[km]
            ci_k = ci[km]
            c2_k = c2[km]
            num2_k = num2[km]
            dw_k = None if disp_w_c is None else disp_w_c[km]
            if sum_mu_acc is not None:
                sum_mu_acc[gi, k] += float(np.sum(mu_k) if dw_k is None else np.sum(dw_k * mu_k))
            for m in range(M):
                pv = float(phi_cands[gi, k, m])
                r2_clip = np.minimum(num2_k / (mu_k + pv * mu_k * mu_k), c2_k)
                _, _, q2_k, _, _, _ = _nb_huber_moments_ext_vec(mu_k, pv, ci_k)
                diff_k = r2_clip - q2_k
                u_acc[gi, k, m] += float(np.sum(diff_k) if dw_k is None else np.sum(dw_k * diff_k))


def _cr2_chunk_accum_python(
    csr: _SimpleCSR,
    X_c: np.ndarray,
    log_off_c: np.ndarray,
    obs_w_c: np.ndarray,
    cl_c: np.ndarray,
    grp_c: np.ndarray,
    group_n_total: np.ndarray,
    beta: np.ndarray,
    phi: np.ndarray,
    b_inv: np.ndarray | None,
    valid_mask: np.ndarray,
    c_huber: float,
    c_disp: float,
    a_acc: np.ndarray,
    score_acc: np.ndarray,
    m_mod_acc: np.ndarray,
    a_pois_acc: np.ndarray,
    sum_mu_acc: np.ndarray,
    min_mu_acc: np.ndarray,
    within_range_acc: np.ndarray,
    sb_bufs: dict[str, np.ndarray] | None,
    disp_w_c: np.ndarray | None = None,
    group_w_total: np.ndarray | None = None,
    group_n_eff: np.ndarray | None = None,
) -> None:
    """Exact pure-NumPy fallback matching `quickmaffs_csr_cr2_chunk_accum_f64` (plus optional disp_w_c)."""
    G, N_c = int(csr.shape[0]), int(csr.shape[1])
    if G == 0 or N_c == 0:
        return
    P = int(a_acc.shape[1])
    K = int(phi.shape[1])
    finite_c = math.isfinite(c_huber)
    want_sb = finite_c and (b_inv is not None) and (sb_bufs is not None)
    indptr = np.asarray(csr.indptr, dtype=np.int64)
    indices = np.asarray(csr.indices, dtype=np.int32)
    data = np.asarray(csr.data, dtype=np.float64)

    sb_step = 1e-4
    exp_pos = math.exp(sb_step)
    exp_neg = math.exp(-sb_step)
    inv_2step = 1.0 / (2.0 * sb_step)

    def _log_weight_vec(m_v: np.ndarray, p_v: np.ndarray) -> np.ndarray:
        _, mm, _, _, _, _ = _nb_huber_moments_ext_vec(m_v, p_v, c_huber)
        return np.log(m_v * np.maximum(mm, 1e-8) / (1.0 + m_v * p_v))

    valid_genes = np.flatnonzero(valid_mask)
    for g in valid_genes:
        gi = int(g)
        y_row = np.zeros(N_c, dtype=np.float64)
        s0, s1 = int(indptr[gi]), int(indptr[gi + 1])
        if s1 > s0:
            np.add.at(y_row, indices[s0:s1], data[s0:s1])
        y_row = np.maximum(y_row, 0.0)

        eta = log_off_c + X_c @ beta[gi]
        if bool(np.any(eta > 40.0)):
            within_range_acc[gi] = False
        mu = np.exp(np.clip(eta, -20.0, 40.0))
        sum_mu_acc[gi] += float(np.sum(mu))

        phii = phi[gi, grp_c]
        denom_p = 1.0 + phii * mu
        v_nb = mu * denom_p
        sd_nb = np.sqrt(v_nb)
        r_nb = (y_row - mu) / sd_nb
        if finite_c:
            a_i, m_i, q2_i, r1m_i, _, _ = _nb_huber_moments_ext_vec(mu, phii, c_huber)
            psi_adj = np.clip(r_nb, -c_huber, c_huber) - a_i
            m_val = np.maximum(m_i, 1e-8)
            var_psi = np.maximum(q2_i - a_i * a_i, 1e-12)
        else:
            psi_adj = r_nb
            m_val = np.ones(N_c, dtype=np.float64)
            var_psi = np.ones(N_c, dtype=np.float64)
            r1m_i = np.zeros(N_c, dtype=np.float64)

        u_sc = obs_w_c * (mu / sd_nb) * psi_adj
        bw = obs_w_c * (mu * mu / v_nb) * m_val
        mw = (obs_w_c * obs_w_c) * (mu * mu / v_nb) * var_psi

        m_mod_acc[gi] += (X_c.T * mw[None, :]) @ X_c
        a_pois_acc[gi] += (X_c.T * mu[None, :]) @ X_c

        for p_idx in range(P):
            pm = cl_c == p_idx
            if not np.any(pm):
                continue
            Xp = X_c[pm]
            score_acc[gi, p_idx] += u_sc[pm] @ Xp
            a_acc[gi, p_idx] += (Xp.T * bw[pm][None, :]) @ Xp

        if b_inv is not None:
            bx = X_c @ b_inv[gi].T
            qform = np.sum(X_c * bx, axis=1)
            z_hi = (y_row == 0.0) & (qform > 12.0)
            if np.any(z_hi):
                min_mu_acc[gi] = min(float(min_mu_acc[gi]), float(np.min(mu[z_hi])))
        else:
            bx = None
            qform = None

        if want_sb and bx is not None and qform is not None and sb_bufs is not None:
            mu_hi = mu * exp_pos
            mu_lo = mu * exp_neg
            dw_eta = (_log_weight_vec(mu_hi, phii) - _log_weight_vec(mu_lo, phii)) * inv_2step
            if "tbw_dwe" in sb_bufs:
                sb_bufs["tbw_dwe"][gi] += np.einsum("n,nr,ns,nj->rsj", bw * dw_eta, X_c, X_c, X_c)

            h_raw = np.clip(bw * qform, 0.0, 1.0)
            sf_i = 1.0 / np.sqrt(np.maximum(1.0 - np.minimum(h_raw, 0.75), 0.25))
            r_disp = sf_i * r_nb

            for k in range(K):
                nk_eff = float(group_n_eff[k]) if group_n_eff is not None else float(group_n_total[k])
                w_tot_k = float(group_w_total[k]) if group_w_total is not None else float(group_n_total[k])
                if float(group_n_total[k]) < 2.0 or w_tot_k <= 0.0:
                    continue
                km = grp_c == k
                if not np.any(km):
                    continue
                pk = float(phi[gi, k])
                dp = max(1e-3 * pk, 1e-5)
                p_hi = pk + dp
                p_lo = max(pk - dp, 1e-6)
                inv_d2 = 1.0 / (p_hi - p_lo)
                w_emp = nk_eff / (nk_eff + 20.0)
                w_nb = 1.0 - w_emp

                mu_k = mu[km]
                Xk = X_c[km]
                bx_k = bx[km]
                sw_k = obs_w_c[km]
                dw_k = None if disp_w_c is None else disp_w_c[km]
                sd_k = sd_nb[km]
                den_k = denom_p[km]
                r_raw_k = r_nb[km]
                r_disp_k = r_disp[km]
                r1m_k = r1m_i[km]
                psi_k = psi_adj[km]
                bw_k = bw[km]
                h_k = h_raw[km]
                sf_k = sf_i[km]
                dwe_k = dw_eta[km]

                a_hi = _nb_huber_moments_ext_vec(mu_k, p_hi, c_huber)[0]
                a_lo = _nb_huber_moments_ext_vec(mu_k, p_lo, c_huber)[0]
                da_dphi = (a_hi - a_lo) * inv_d2
                in_b = (np.abs(r_raw_k) <= c_huber).astype(np.float64)
                r1_blend = w_nb * r1m_k + w_emp * (in_b * r_raw_k + psi_k)
                abp_sc = sw_k * (mu_k / sd_k) * ((mu_k / (2.0 * den_k)) * r1_blend + da_dphi)
                sb_bufs["abp"][gi, k] += abp_sc @ Xk

                ci_k = _disp_c_eff(mu_k, c_disp)
                q2_d = _nb_huber_moments_ext_vec(mu_k, pk, ci_k)[2]
                dq2_dphi = (
                    _nb_huber_moments_ext_vec(mu_k, p_hi, ci_k)[2]
                    - _nb_huber_moments_ext_vec(mu_k, p_lo, ci_k)[2]
                ) * inv_d2
                _, _, cut_q2, r1m_d, r2m_d, _ = _nb_huber_moments_ext_vec(mu_k, pk, ci_k / sf_k)
                r2m_d = r2m_d * (sf_k * sf_k)
                in_d = (np.abs(r_disp_k) <= ci_k).astype(np.float64)
                r2_obs = in_d * r_disp_k * r_disp_k
                hpp_nb_v = (mu_k / den_k) * r2m_d + dq2_dphi
                hpp_emp_v = (mu_k / den_k) * r2_obs + dq2_dphi
                if dw_k is None:
                    sb_bufs["hpp_nb"][gi, k] += float(np.sum(hpp_nb_v))
                    sb_bufs["hpp_emp"][gi, k] += float(np.sum(hpp_emp_v))
                else:
                    sb_bufs["hpp_nb"][gi, k] += float(np.sum(dw_k * hpp_nb_v))
                    sb_bufs["hpp_emp"][gi, k] += float(np.sum(dw_k * hpp_emp_v))

                mu_hi_k = mu_k * exp_pos
                mu_lo_k = mu_k * exp_neg
                c_hi_k = _disp_c_eff(mu_hi_k, c_disp)
                c_lo_k = _disp_c_eff(mu_lo_k, c_disp)
                dq_eta = (
                    _nb_huber_moments_ext_vec(mu_hi_k, pk, c_hi_k)[2]
                    - _nb_huber_moments_ext_vec(mu_lo_k, pk, c_lo_k)[2]
                ) * inv_2step
                dc_eta = (c_hi_k - c_lo_k) * inv_2step
                fac = (1.0 + 2.0 * pk * mu_k) / den_k
                p_out = np.clip((cut_q2 * sf_k * sf_k - r2m_d) / (ci_k * ci_k), 0.0, 1.0)
                apb_nb = 2.0 * mu_k / sd_k * sf_k * sf_k * r1m_d + fac * r2m_d + dq_eta - 2.0 * ci_k * dc_eta * p_out
                apb_emp = 2.0 * mu_k / sd_k * sf_k * in_d * r_disp_k + fac * r2_obs + dq_eta - 2.0 * ci_k * dc_eta * (1.0 - in_d)
                apb_v = w_nb * apb_nb + w_emp * apb_emp
                sb_bufs["apb"][gi, k] += (apb_v if dw_k is None else (dw_k * apb_v)) @ Xk

                rk_d = np.clip(r_disp_k, -ci_k, ci_k)
                pp_k = rk_d * rk_d - q2_d
                pp_w = pp_k if dw_k is None else (dw_k * pp_k)
                sb_bufs["sum_psi"][gi, k] += float(np.sum(pp_w))
                np.add.at(sb_bufs["cl_psi"][gi, :, k], cl_c[km], pp_w)

                if dw_k is None:
                    hat_adj = np.where(h_k < 0.75, r2_obs / ((1.0 - np.minimum(h_k, 0.75)) * w_tot_k), 0.0)
                else:
                    hat_adj = np.where(h_k < 0.75, (dw_k / w_tot_k) * r2_obs / (1.0 - np.minimum(h_k, 0.75)), 0.0)
                if pk > 0.0:
                    dw_phi = (
                        _log_weight_vec(mu_k, np.full_like(mu_k, pk * exp_pos))
                        - _log_weight_vec(mu_k, np.full_like(mu_k, pk * exp_neg))
                    ) / (2.0 * sb_step * pk)
                else:
                    dw_phi = np.zeros_like(mu_k)

                sb_bufs["gsum"][gi, k] += (bx_k.T * (hat_adj * bw_k)[None, :]) @ bx_k
                sb_bufs["mbw_dwp"][gi, k] += (Xk.T * (bw_k * dw_phi)[None, :]) @ Xk
                hh = hat_adj * h_k
                sb_bufs["hh_dwp"][gi, k] += float(np.sum(hh * dw_phi))
                sb_bufs["hh_dwe_x"][gi, k] += (hh * dwe_k) @ Xk


def _infer_streaming_discrete_groups(
    *,
    uniq_x_rows: list[np.ndarray] | None,
    uniq_x_counts: list[int] | None,
    uniq_x_rot: np.ndarray | None,
    cl_ux_counts: dict[tuple[int, int], int] | None,
    cl_old_to_new: Mapping[int, int],
    col_uniq_vals: list[set[float] | None],
    stream: ChunkedCSRStream,
    design_key: str,
    donor_key: str,
    cl_key_to_canon: Mapping[Any, int],
    cl_is_int_contig: bool,
    cl_int_offset: int,
    cl_int_lut: np.ndarray | None,
    dinfo: Mapping[str, Any],
    P_clusters: int,
    n_total: int,
    min_per_group: int = 3,
    max_groups: int = 32,
) -> tuple[Callable[[np.ndarray, np.ndarray], np.ndarray] | None, int, np.ndarray | None, np.ndarray | None, int]:
    """Zero-O(N)-RAM streaming equivalent of `_infer_discrete_contrast_groups` (C-04 & F-04).

    Returns ``(mapper, K_grp, grp_counts, n_pk, extra_passes)``.
    """
    F = int(dinfo["F"])
    if n_total < 2 * min_per_group or F == 0 or not bool(dinfo["estimable"]):
        return None, 1, None, None, 0

    shift = np.asarray(dinfo["shift"], dtype=np.float64)
    col_scale = np.asarray(dinfo["col_scale"], dtype=np.float64)
    implicit = np.asarray(dinfo["implicit"], dtype=np.float64)
    intercept = int(dinfo["intercept"])
    c_scaled = np.asarray(dinfo["c_scaled"], dtype=np.float64)
    G_s = np.asarray(dinfo["G_s"], dtype=np.float64)
    xtx_inv = np.asarray(dinfo["xtx_inv"], dtype=np.float64)
    c_unit = np.asarray(dinfo["c_unit"], dtype=np.float64)
    rank_x = int(dinfo["rank_x"])

    def _make_col_mapper(
        sel_cols: list[int], ux_s_sel: np.ndarray, lbl_u: np.ndarray, k_cnt: int
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        sel_arr = np.asarray(sel_cols, dtype=np.intp)
        sh_sel = shift[sel_arr]
        sc_sel = col_scale[sel_arr]
        scale_m = float(np.max(np.abs(ux_s_sel)))
        if not (math.isfinite(scale_m) and scale_m > 0.0):
            scale_m = 1.0
        centers = np.zeros((k_cnt, len(sel_cols)), dtype=np.float64)
        for kk in range(k_cnt):
            mk = lbl_u == kk
            centers[kk] = np.mean(ux_s_sel[mk], axis=0) / scale_m

        def _map(X_raw_c: np.ndarray, _X_rot_c: np.ndarray) -> np.ndarray:
            xs = (X_raw_c[:, sel_arr] - sh_sel[None, :]) / (sc_sel[None, :] * scale_m)
            d = np.max(np.abs(xs[:, None, :] - centers[None, :, :]), axis=2)
            return np.argmin(d, axis=1).astype(np.int32)

        return _map

    def _make_load_mapper(
        v_load: np.ndarray, w_u: np.ndarray, lbl_u: np.ndarray, k_cnt: int
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        centers = np.array([float(np.mean(w_u[lbl_u == kk])) for kk in range(k_cnt)], dtype=np.float64)

        def _map(_X_raw_c: np.ndarray, X_rot_c: np.ndarray) -> np.ndarray:
            wc = X_rot_c @ v_load
            return np.argmin(np.abs(wc[:, None] - centers[None, :]), axis=1).astype(np.int32)

        return _map

    def _build_n_pk_from_ux(lbl_u: np.ndarray, k_cnt: int) -> np.ndarray | None:
        if cl_ux_counts is None:
            return None
        npk = np.zeros((P_clusters, k_cnt), dtype=np.int64)
        for (old_c, uid), cv in cl_ux_counts.items():
            npk[cl_old_to_new[old_c], int(lbl_u[uid])] += int(cv)
        return npk

    # ------------------------------------------------------------------
    # Path 1: Unique raw design rows tracked in Pass 1 (U <= 4096)
    # ------------------------------------------------------------------
    if uniq_x_rows is not None and uniq_x_counts is not None and uniq_x_rot is not None and len(uniq_x_rows) >= 2:
        ux_raw = np.vstack(uniq_x_rows)
        ux_cnt = np.asarray(uniq_x_counts, dtype=np.int64)
        ux_s = (ux_raw - shift[None, :]) / col_scale[None, :]
        if implicit.size > 0:
            ux_s[:, intercept] = 1.0

        sqrt_cnt = np.sqrt(ux_cnt.astype(np.float64))
        v_load = xtx_inv @ c_unit
        w_u = uniq_x_rot @ v_load
        w_norm = float(np.linalg.norm(sqrt_cnt * w_u))
        if not (w_norm > 0.0 and math.isfinite(w_norm)):
            return None, 1, None, None, 0
        q_u = w_u / w_norm

        # Step 1: Discrete contrast-active design columns + mutually exclusive sibling recovery
        disc_cols: list[int] = []
        active_disc: list[int] = []
        rounded_bin: dict[int, np.ndarray] = {}
        for j in range(F):
            if implicit.size > 0 and j == intercept:
                continue
            col = ux_s[:, j]
            peak = float(np.max(np.abs(col)))
            if peak <= 0.0 or float(np.ptp(col)) <= 1e-12 * max(peak, 1.0):
                continue
            lbl_j, _ = _cluster_rows_discrete_ext(
                col[:, None], max_groups=max_groups, min_per_group=1, row_counts=ux_cnt
            )
            if lbl_j is not None:
                disc_cols.append(j)
                r_col = np.round(col / max(peak, 1e-30), 8)
                if np.unique(r_col).size == 2:
                    rounded_bin[j] = r_col
                col_n = float(np.linalg.norm(sqrt_cnt * col))
                if col_n > 0.0 and abs(float(np.sum(ux_cnt * q_u * col))) > 1e-8 * col_n:
                    active_disc.append(j)

        if active_disc:
            sel_with_sibs = list(active_disc)
            for j_a in active_disc:
                r_a = rounded_bin.get(j_a)
                if r_a is None:
                    continue
                for j_b in disc_cols:
                    if j_b in sel_with_sibs:
                        continue
                    r_b = rounded_bin.get(j_b)
                    if r_b is None:
                        continue
                    if any(True for _ in exclusive_levels(r_a, r_b)):
                        sel_with_sibs.append(j_b)
            if len(sel_with_sibs) > len(active_disc):
                g_sib, exc_sib = _cluster_rows_discrete_ext(
                    ux_s[:, sel_with_sibs], max_groups=max_groups, min_per_group=min_per_group, row_counts=ux_cnt
                )
                if g_sib is not None:
                    k_cnt = int(np.max(g_sib)) + 1
                    g_cnts = np.bincount(g_sib, weights=ux_cnt, minlength=k_cnt).astype(np.int64)
                    return (
                        _make_col_mapper(sel_with_sibs, ux_s[:, sel_with_sibs], g_sib, k_cnt),
                        k_cnt,
                        g_cnts,
                        _build_n_pk_from_ux(g_sib, k_cnt),
                        0,
                    )
                if exc_sib is not None:
                    warnings.warn(
                        f"Detected {exc_sib} discrete contrast arms (> max_groups={max_groups}); "
                        "falling back to pooled dispersion. Pass explicit groups_key=... for group-specific dispersion.",
                        UserWarning,
                        stacklevel=3,
                    )
                    return None, 1, None, None, 0

            g_act, exc_act = _cluster_rows_discrete_ext(
                ux_s[:, active_disc], max_groups=max_groups, min_per_group=min_per_group, row_counts=ux_cnt
            )
            if g_act is not None:
                k_cnt = int(np.max(g_act)) + 1
                g_cnts = np.bincount(g_act, weights=ux_cnt, minlength=k_cnt).astype(np.int64)
                return (
                    _make_col_mapper(active_disc, ux_s[:, active_disc], g_act, k_cnt),
                    k_cnt,
                    g_cnts,
                    _build_n_pk_from_ux(g_act, k_cnt),
                    0,
                )
            if exc_act is not None:
                warnings.warn(
                    f"Detected {exc_act} discrete contrast arms (> max_groups={max_groups}); "
                    "falling back to pooled dispersion. Pass explicit groups_key=... for group-specific dispersion.",
                    UserWarning,
                    stacklevel=3,
                )
                return None, 1, None, None, 0

        # Step 2: Exact 2-level discrete contrast loading
        g2, _ = _cluster_rows_discrete_ext(q_u[:, None], max_groups=2, min_per_group=min_per_group, row_counts=ux_cnt)
        if g2 is not None:
            g_cnts = np.bincount(g2, weights=ux_cnt, minlength=2).astype(np.int64)
            return _make_load_mapper(v_load, w_u, g2, 2), 2, g_cnts, _build_n_pk_from_ux(g2, 2), 0

        # Step 3: Exact binary contrast arm in col(X) (handles sheared covariates)
        Xw_u = ux_s * sqrt_cnt[:, None]
        U_w, d_w, _ = np.linalg.svd(Xw_u, full_matrices=False)
        d_max = float(d_w.max(initial=0.0))
        if d_max > 0.0 and math.isfinite(d_max):
            keep_w = d_w > d_max * max(n_total, F) * np.finfo(float).eps
            U_wr = U_w[:, keep_w]
            inv_sqrt_cnt = 1.0 / np.maximum(sqrt_cnt, 1e-30)
            w_mean = float(np.sum(ux_cnt * q_u)) / float(n_total)
            for tau in ((float(q_u.min()) + float(q_u.max())) * 0.5, 0.0, float(np.median(q_u)), w_mean):
                arm = (q_u > tau).astype(np.float64)
                for _ in range(8):
                    if float(np.ptp(arm)) == 0.0:
                        break
                    proj = (U_wr @ (U_wr.T @ (sqrt_cnt * arm))) * inv_sqrt_cnt
                    if float(np.max(np.abs(proj - arm))) < 1e-5:
                        n_arm = float(np.linalg.norm(sqrt_cnt * arm))
                        if n_arm > 0.0 and abs(float(np.sum(ux_cnt * q_u * arm))) > 1e-6 * n_arm:
                            lbl_raw = (arm >= 0.5).astype(np.int64)
                            cnt_01 = np.bincount(lbl_raw, weights=ux_cnt, minlength=2).astype(np.int64)
                            if int(np.min(cnt_01)) >= min_per_group:
                                # Canonicalize by first occurrence
                                first0 = int(lbl_raw[0])
                                remap = np.array([0, 1], dtype=np.int32) if first0 == 0 else np.array([1, 0], dtype=np.int32)
                                lbl_c = remap[lbl_raw].astype(np.int64)
                                beta_arm = xtx_inv @ (uniq_x_rot.T @ (ux_cnt.astype(np.float64) * arm))

                                def _map_lin(_Xr: np.ndarray, X_rot_c: np.ndarray, _ba=beta_arm, _rm=remap) -> np.ndarray:
                                    return _rm[(X_rot_c @ _ba >= 0.5).astype(np.int64)]

                                g_cnts = np.bincount(lbl_c, weights=ux_cnt, minlength=2).astype(np.int64)
                                return _map_lin, 2, g_cnts, _build_n_pk_from_ux(lbl_c, 2), 0
                        break
                    nxt = (proj >= 0.5).astype(np.float64)
                    if np.array_equal(nxt, arm):
                        break
                    arm = nxt

        # Step 4: General 2..max_groups discrete partition of contrast loading
        g_q, exc_q = _cluster_rows_discrete_ext(
            q_u[:, None], max_groups=max_groups, min_per_group=min_per_group, row_counts=ux_cnt
        )
        if g_q is not None:
            k_cnt = int(np.max(g_q)) + 1
            g_cnts = np.bincount(g_q, weights=ux_cnt, minlength=k_cnt).astype(np.int64)
            return _make_load_mapper(v_load, w_u, g_q, k_cnt), k_cnt, g_cnts, _build_n_pk_from_ux(g_q, k_cnt), 0
        if exc_q is not None and rank_x > max_groups:
            warnings.warn(
                f"Detected {exc_q} discrete contrast arms (> max_groups={max_groups}); "
                "falling back to pooled dispersion. Pass explicit groups_key=... for group-specific dispersion.",
                UserWarning,
                stacklevel=3,
            )
        return None, 1, None, None, 0

    # ------------------------------------------------------------------
    # Path 2: Continuous covariates caused >4096 unique raw design rows;
    # inspect discrete columns tracked in Pass 1 via O(K) metadata pass!
    # ------------------------------------------------------------------
    cand_disc = [
        j
        for j in range(F)
        if not (implicit.size > 0 and j == intercept)
        and col_uniq_vals[j] is not None
        and 2 <= len(col_uniq_vals[j]) <= max_groups
    ]
    if not cand_disc:
        return None, 1, None, None, 0

    c_peak = float(np.max(np.abs(c_scaled))) if F > 0 else 0.0
    if not (c_peak > 0.0 and math.isfinite(c_peak)):
        return None, 1, None, None, 0
    # X_s^T L = G_s @ pinv(G_s) @ c_scaled == c_scaled for estimable contrasts
    g_s_pinv = np.linalg.pinv(0.5 * (G_s + G_s.T))
    xt_l = G_s @ (g_s_pinv @ (c_scaled / c_peak))
    xt_l_scale = max(float(np.max(np.abs(xt_l))), 1e-30)
    active_disc = [j for j in cand_disc if abs(float(xt_l[j])) > 1e-8 * xt_l_scale]
    if not active_disc:
        return None, 1, None, None, 0

    cand_arr = np.asarray(cand_disc, dtype=np.intp)
    sh_c = shift[cand_arr]
    sc_c = col_scale[cand_arr]
    ux_d_id: dict[bytes, int] = {}
    ux_d_rows: list[np.ndarray] = []
    ux_d_cnts: list[int] = []
    cl_d_cnts: dict[tuple[int, int], int] | None = {}
    overflow_d = False
    for ch_csr, ch_meta in stream:
        n_c = int(ch_csr.shape[1])
        if n_c == 0:
            continue
        X_raw_c = np.ascontiguousarray(
            _get_meta_field(ch_meta, design_key, aliases=("X_chunk", "design")), dtype=np.float64
        )
        if X_raw_c.ndim == 1:
            X_raw_c = X_raw_c.reshape(-1, 1)
        Xs_d = np.round((X_raw_c[:, cand_arr] - sh_c[None, :]) / sc_c[None, :], 8)
        cl_raw = _get_meta_field(ch_meta, donor_key, aliases=("clusters", "donor"))
        assert cl_raw is not None
        cl_c = _encode_chunk_ids_fast(
            cl_raw, cl_key_to_canon,
            is_int_contiguous=cl_is_int_contig, int_offset=cl_int_offset, int_lut=cl_int_lut,
        )
        ud, u_first, u_inv, u_cnt = np.unique(
            Xs_d, axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        u_inv = np.asarray(u_inv, dtype=np.int64).ravel()
        u_ord = np.argsort(u_first, kind="mergesort")
        rids = np.empty(ud.shape[0], dtype=np.int64)
        for p_u in u_ord:
            row = ud[p_u]
            rb = row.tobytes()
            uid = ux_d_id.get(rb)
            if uid is None:
                if len(ux_d_rows) >= 4096:
                    overflow_d = True
                    break
                uid = len(ux_d_rows)
                ux_d_id[rb] = uid
                ux_d_rows.append(row.copy())
                ux_d_cnts.append(0)
            ux_d_cnts[uid] += int(u_cnt[p_u])
            rids[p_u] = uid
        if overflow_d:
            break
        if cl_d_cnts is not None:
            u_cell = rids[u_inv]
            stride_d = max(len(ux_d_rows), 1)
            cp, cc = np.unique(cl_c.astype(np.int64) * stride_d + u_cell, return_counts=True)
            for pv, cv in zip(cp, cc):
                k_cd = (int(pv // stride_d), int(pv % stride_d))
                cl_d_cnts[k_cd] = cl_d_cnts.get(k_cd, 0) + int(cv)
                if len(cl_d_cnts) > 32768:
                    cl_d_cnts = None
                    break

    if overflow_d or len(ux_d_rows) < 2:
        return None, 1, None, None, 1

    Xd_mat = np.vstack(ux_d_rows)
    Xd_cnt = np.asarray(ux_d_cnts, dtype=np.int64)
    col_to_loc = {j: pos for pos, j in enumerate(cand_disc)}
    act_loc = [col_to_loc[j] for j in active_disc]
    rounded_bin_d: dict[int, np.ndarray] = {}
    for pos_d in range(len(cand_disc)):
        cv = Xd_mat[:, pos_d]
        if np.unique(cv).size == 2:
            rounded_bin_d[pos_d] = cv

    sel_loc = list(act_loc)
    for la in act_loc:
        ra = rounded_bin_d.get(la)
        if ra is None:
            continue
        for lb in range(len(cand_disc)):
            if lb in sel_loc:
                continue
            rb = rounded_bin_d.get(lb)
            if rb is None:
                continue
            if any(True for _ in exclusive_levels(ra, rb)):
                sel_loc.append(lb)

    def _build_npk_d(lbl_d: np.ndarray, k_cnt: int) -> np.ndarray | None:
        if cl_d_cnts is None:
            return None
        npk = np.zeros((P_clusters, k_cnt), dtype=np.int64)
        for (c_canon, uid), cv in cl_d_cnts.items():
            npk[c_canon, int(lbl_d[uid])] += int(cv)
        return npk

    for locs in ([sel_loc, act_loc] if len(sel_loc) > len(act_loc) else [act_loc]):
        lbl_d, exc_d = _cluster_rows_discrete_ext(
            Xd_mat[:, locs], max_groups=max_groups, min_per_group=min_per_group, row_counts=Xd_cnt
        )
        if lbl_d is not None:
            k_cnt = int(np.max(lbl_d)) + 1
            g_cnts = np.bincount(lbl_d, weights=Xd_cnt, minlength=k_cnt).astype(np.int64)
            orig_cols = [cand_disc[l] for l in locs]
            return _make_col_mapper(orig_cols, Xd_mat[:, locs], lbl_d, k_cnt), k_cnt, g_cnts, _build_npk_d(lbl_d, k_cnt), 1
        if exc_d is not None:
            warnings.warn(
                f"Detected {exc_d} discrete contrast arms (> max_groups={max_groups}); "
                "falling back to pooled dispersion. Pass explicit groups_key=... for group-specific dispersion.",
                UserWarning,
                stacklevel=3,
            )
            return None, 1, None, None, 1
    return None, 1, None, None, 1


def _finalize_working_exchangeable_weights(
    *,
    n_valid: int,
    sum_sw2: float,
    sum_tau2_int: float,
    sum_tau2_dir: float,
    has_ur: bool,
    has_z_dir: bool,
    mean_z2_cell: float,
    cl_sizes_f: np.ndarray,
    n_total: int,
) -> tuple[float, np.ndarray | None]:
    """Convert additive per-gene ICC variance sums into `(rho_hat, w_per_cl_normalized_or_None)`."""
    if n_valid <= 0:
        return 0.0, None
    rho_hat = 0.0
    sw2 = sum_sw2 / float(n_valid)
    if has_ur:
        tau2 = max(sum_tau2_int / float(n_valid), 0.0)
        denom = tau2 + sw2
        if denom > 1e-12:
            rho_hat = float(np.clip(tau2 / denom, 0.0, 1.0))
    elif has_z_dir:
        tau_var = max(sum_tau2_dir / float(n_valid), 0.0) * float(mean_z2_cell)
        denom_sl = tau_var + sw2
        if denom_sl > 1e-12:
            rho_hat = float(np.clip(tau_var / denom_sl, 0.0, 1.0))

    if not (math.isfinite(rho_hat) and rho_hat > 1e-4):
        return 0.0, None
    w_per_cl = 1.0 / (1.0 + (cl_sizes_f - 1.0) * rho_hat)
    if float(np.max(w_per_cl) / np.min(w_per_cl)) <= 1.05:
        return 0.0, None
    w_mean = float(np.sum(cl_sizes_f * w_per_cl)) / float(n_total)
    w_per_cl = w_per_cl / max(w_mean, 1e-30)
    return rho_hat, w_per_cl


def _estimate_working_exchangeable_weights_streaming(
    *,
    iter_prepared_chunks: Callable[[], Iterator[tuple[_SimpleCSR, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    valid_gene: np.ndarray,
    G: int,
    F: int,
    n_total: int,
    P_clusters: int,
    cl_counts: np.ndarray,
    dx_sum_cl: np.ndarray,
    x_anchor: np.ndarray,
    G_rot_cl: np.ndarray,
    dinfo: Mapping[str, Any],
    c_huber: float,
    fast_moments: bool,
    n_threads: int,
    lib: ctypes.CDLL | None,
    predictor_step: Callable[[np.ndarray], float],
    _return_components: bool = False,
) -> tuple[Any, ...]:
    """Zero-O(G*N)-RAM streaming ICC rho_hat & working-exchangeable cluster weights w_p = 1/(1+(n_p-1)*rho_hat).

    Matches ``huber_nb._estimate_working_exchangeable_weights`` algebraically without ever densifying ``(G, N)``.
    Returns ``(rho_hat, w_per_cl_normalized_or_None, passes_used)`` (or additive variance components when
    ``_return_components=True`` for chunk-invariant gene-panel aggregation).
    """
    if G == 0 or P_clusters < 2 or P_clusters >= n_total or (n_total - P_clusters) < 2:
        if _return_components:
            return 0, 0.0, 0.0, 0.0, False, False, 0.0, 0
        return 0.0, None, 0
    if int(np.sum(cl_counts >= 2)) < 2 or not np.any(valid_gene):
        if _return_components:
            return 0, 0.0, 0.0, 0.0, False, False, 0.0, 0
        return 0.0, None, 0
    cl_sizes_f = cl_counts.astype(np.float64)
    if float(np.max(cl_sizes_f)) <= 1.5 * float(np.min(cl_sizes_f)):
        if _return_components:
            return 0, 0.0, 0.0, 0.0, False, False, 0.0, 0
        return 0.0, None, 0

    idx_v = np.flatnonzero(valid_gene)
    n_valid = int(idx_v.size)
    if n_valid == 0:
        if _return_components:
            return 0, 0.0, 0.0, 0.0, False, False, 0.0, 0
        return 0.0, None, 0

    # Cluster-level design basis U_r (check within-cluster contrast information BEFORE pilot passes)
    # Use shifted-origin arithmetic (x_anchor - shift) + dx_sum_cl / n_p to avoid catastrophic
    # cancellation on large constant predictor offsets (e.g. 2^52 + {0, 1}).
    from .huber_nb import _within_cluster_contrast_info_ratio_from_grams

    ds_cl = (x_anchor - dinfo["shift"])[None, :] + dx_sum_cl / cl_sizes_f[:, None]
    X_cl_s = ds_cl / dinfo["col_scale"][None, :]
    if dinfo["implicit"].size > 0:
        X_cl_s[:, int(dinfo["intercept"])] = 1.0
    X_cl_rot = np.ascontiguousarray(X_cl_s @ dinfo["T_rot"].T, dtype=np.float64)
    U_c, s_c, _ = np.linalg.svd(X_cl_rot, full_matrices=False)
    rank_c = int(np.count_nonzero(s_c > max(X_cl_rot.shape) * np.finfo(float).eps * float(s_c.max(initial=0.0))))
    U_r = U_c[:, :rank_c] if P_clusters > rank_c else None
    if U_r is not None:
        G_tot_rot = np.sum(G_rot_cl, axis=0)
        G_between_rot = (X_cl_rot.T * cl_sizes_f[None, :]) @ X_cl_rot
        G_within_rot = G_tot_rot - G_between_rot
        c_u_row = np.asarray(dinfo["c_unit"], dtype=np.float64).reshape(1, -1)
        if _within_cluster_contrast_info_ratio_from_grams(G_tot_rot, G_within_rot, c_u_row) > 0.05:
            if _return_components:
                return 0, 0.0, 0.0, 0.0, False, False, 0.0, 0
            return 0.0, None, 0
    c_inv_n = float(np.sum((1.0 - np.sum(U_r * U_r, axis=1)) / cl_sizes_f)) if U_r is not None else 0.0

    # Donor-equalized pilot weights (cell mean == 1.0)
    w_pilot_cl = (1.0 / cl_sizes_f) * (float(n_total) / float(P_clusters))
    G_rot_pilot = np.einsum("p,pij->ij", w_pilot_cl, G_rot_cl)
    G_rot_pilot = 0.5 * (G_rot_pilot + G_rot_pilot.T)
    G_rot_pilot[np.arange(F), np.arange(F)] += 1e-10
    xtx_pilot_inv = np.linalg.pinv(G_rot_pilot)

    # Pass A: Pilot donor-equalized OLS initialization
    passes_used = 1
    ln_half = math.log(0.5)
    rhs_p = np.zeros((G, F), dtype=np.float64)
    for ch_csr, X_rot_c, log_off_c, _, _, cl_c, _ in iter_prepared_chunks():
        wp_c = w_pilot_cl[cl_c]
        base_c = (ln_half - log_off_c) * wp_c
        rhs_p += (base_c @ X_rot_c)[None, :]
        if ch_csr.data.size > 0:
            csr_c = ch_csr
            if _has_duplicate_row_cols(csr_c):
                csr_c = csr_c.copy()
                csr_c.sum_duplicates()
            indptr_c = np.asarray(csr_c.indptr, dtype=np.int64)
            indices_c = np.asarray(csr_c.indices, dtype=np.int32)
            data_c = np.asarray(csr_c.data, dtype=np.float64)
            row_ids_c = np.repeat(np.arange(G, dtype=np.int32), np.diff(indptr_c))
            pos_nz = (data_c > 0.0) & np.isfinite(data_c)
            if np.any(pos_nz):
                r_p = row_ids_c[pos_nz]
                c_p = indices_c[pos_nz]
                dl = (np.log(data_c[pos_nz] + 0.5) - ln_half) * wp_c[c_p]
                for jf in range(F):
                    rhs_p[:, jf] += np.bincount(r_p, weights=dl * X_rot_c[c_p, jf], minlength=G)
    beta_p = np.zeros((G, F), dtype=np.float64)
    beta_p[idx_v] = rhs_p[idx_v] @ xtx_pilot_inv.T

    # 3-step pilot Huberized NB(phi=0.2) IRLS warm-start (native C++17 OpenMP when available)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    null_f64 = c_f64_p()
    null_i32 = c_i32_p()
    null_i64 = c_i64_p()

    phi_ws_v = 0.2 if math.isfinite(c_huber) else 0.1
    phi_ws = np.full((G, 1), phi_ws_v, dtype=np.float64)
    act_u8 = np.ascontiguousarray(valid_gene, dtype=np.uint8)
    for _ in range(3):
        passes_used += 1
        h_acc = np.zeros((G, F, F), dtype=np.float64)
        g_acc = np.zeros((G, F), dtype=np.float64)
        beta_c = np.ascontiguousarray(beta_p, dtype=np.float64)
        for ch_csr, X_rot_c, log_off_c, h_w_c, _, cl_c, _ in iter_prepared_chunks():
            n_c = int(ch_csr.shape[1])
            w_eff_c = np.ascontiguousarray(h_w_c * w_pilot_cl[cl_c], dtype=np.float64)
            if lib is not None:
                indptr, indices, data = _csr_c_buffers(ch_csr)
                rc = lib.quickmaffs_csr_irls_chunk_accum_f64(
                    indptr.ctypes.data_as(c_i64_p),
                    indices.ctypes.data_as(c_i32_p),
                    data.ctypes.data_as(c_f64_p),
                    X_rot_c.ctypes.data_as(c_f64_p),
                    log_off_c.ctypes.data_as(c_f64_p),
                    w_eff_c.ctypes.data_as(c_f64_p),
                    null_i32,
                    beta_c.ctypes.data_as(c_f64_p),
                    phi_ws.ctypes.data_as(c_f64_p),
                    act_u8.ctypes.data_as(c_u8_p),
                    G, n_c, F, 1,
                    float(c_huber),
                    1 if fast_moments else 0,
                    int(n_threads),
                    h_acc.ctypes.data_as(c_f64_p),
                    g_acc.ctypes.data_as(c_f64_p),
                    null_f64, null_f64, null_f64, null_i64,
                )
                if rc != 0:
                    raise RuntimeError(f"quickmaffs_csr_irls_chunk_accum_f64 (ICC pilot) failed with status {rc}.")
            else:
                _irls_chunk_accum_python(
                    ch_csr, X_rot_c, log_off_c, w_eff_c, np.zeros(n_c, dtype=np.int32),
                    beta_c, phi_ws, valid_gene, float(c_huber),
                    h_acc, g_acc, None, None, None, None,
                )
        for g in idx_v:
            gi = int(g)
            delta = _solve_spd_with_ridge_np(h_acc[gi], g_acc[gi], 1e-6)
            ms = predictor_step(delta)
            if ms > 2.0:
                delta = delta * (2.0 / ms)
            beta_p[gi] += delta

    # Within-cluster contrast slope direction when P <= rank_c (U_r already computed above)
    z_dir_info: tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, float, float] | None = None
    if U_r is None:
        v_c_z = np.asarray(dinfo["xtx_inv"], dtype=np.float64) @ np.asarray(dinfo["c_unit"], dtype=np.float64)
        z_cl_mean = X_cl_rot @ v_c_z
        z2_cl = np.maximum(np.einsum("i,pij,j->p", v_c_z, G_rot_cl, v_c_z) - cl_sizes_f * (z_cl_mean ** 2), 0.0)
        z2_tot = float(np.sum(z2_cl))
        if z2_tot > 1e-24 and math.isfinite(z2_tot):
            z2_norm = z2_cl / z2_tot
            z2_max = float(np.max(z2_norm))
            if z2_max > 0.0 and math.isfinite(z2_max):
                act_p = z2_norm > 1e-12 * z2_max
                if int(np.sum(act_p)) >= 2:
                    inv_z2_mean = float(np.mean(1.0 / z2_norm[act_p]))
                    mean_z2_cell = float(np.mean(z2_norm[act_p] / cl_sizes_f[act_p]))
                    z_dir_info = (
                        v_c_z, z_cl_mean, 1.0 / math.sqrt(z2_tot), act_p, z2_norm[act_p], inv_z2_mean, mean_z2_cell
                    )

    # Bounded-RAM gene-panel slicing so O(chunk_g * P_clusters) stays <= ~48 MB even at huge (G, P)
    max_g_slice = max(1, min(n_valid, int(1_000_000 // max(P_clusters, 1))))
    multi_p = (cl_sizes_f > 1.0)[None, :]
    sum_sw2 = 0.0
    sum_tau2_int = 0.0
    sum_tau2_dir = 0.0
    g_blk = 64

    for sl0 in range(0, n_valid, max_g_slice):
        sub_idx = idx_v[sl0 : sl0 + max_g_slice]
        nv_s = int(sub_idx.size)
        Y_sum = np.zeros((nv_s, P_clusters), dtype=np.float64)
        Y2_sum = np.zeros((nv_s, P_clusters), dtype=np.float64)
        Ymu_sum = np.zeros((nv_s, P_clusters), dtype=np.float64)
        S1 = np.zeros((nv_s, P_clusters), dtype=np.float64)
        S2 = np.zeros((nv_s, P_clusters), dtype=np.float64)
        S3 = np.zeros((nv_s, P_clusters), dtype=np.float64)

        # Pass ICC-1: Exact per-(gene, cluster) moments for within-cluster MoM dispersion
        passes_used += 1
        for ch_csr, X_rot_c, log_off_c, _, _, cl_c, _ in iter_prepared_chunks():
            n_c = int(ch_csr.shape[1])
            if n_c == 0:
                continue
            indptr_c = np.asarray(ch_csr.indptr, dtype=np.int64)
            indices_c = np.asarray(ch_csr.indices, dtype=np.int32)
            data_c = np.asarray(ch_csr.data, dtype=np.float64)
            ord_c = np.argsort(cl_c, kind="stable")
            cl_sorted = cl_c[ord_c]
            starts_c = np.r_[0, np.flatnonzero(np.diff(cl_sorted)) + 1]
            u_cl_c = cl_sorted[starts_c]

            for b0 in range(0, nv_s, g_blk):
                b1 = min(b0 + g_blk, nv_s)
                g_ids = sub_idx[b0:b1]
                B = int(g_ids.size)
                Y_blk = np.zeros((B, n_c), dtype=np.float64)
                for li, g_id in enumerate(g_ids):
                    s0, s1 = int(indptr_c[int(g_id)]), int(indptr_c[int(g_id) + 1])
                    if s1 > s0:
                        np.add.at(Y_blk[li], indices_c[s0:s1], data_c[s0:s1])
                Y_blk = np.maximum(Y_blk, 0.0)
                mu_blk = np.exp(np.clip(log_off_c[None, :] + beta_p[g_ids] @ X_rot_c.T, -20.0, 40.0))
                Ys = Y_blk[:, ord_c]
                Ms = mu_blk[:, ord_c]
                M2s = Ms * Ms
                Y_sum[b0:b1, u_cl_c] += np.add.reduceat(Ys, starts_c, axis=1)
                Y2_sum[b0:b1, u_cl_c] += np.add.reduceat(Ys * Ys, starts_c, axis=1)
                Ymu_sum[b0:b1, u_cl_c] += np.add.reduceat(Ys * Ms, starts_c, axis=1)
                S1[b0:b1, u_cl_c] += np.add.reduceat(Ms, starts_c, axis=1)
                S2[b0:b1, u_cl_c] += np.add.reduceat(M2s, starts_c, axis=1)
                S3[b0:b1, u_cl_c] += np.add.reduceat(M2s * Ms, starts_c, axis=1)

        s1_pos = S1 > 1e-12
        ratio_cl = np.where(s1_pos, Y_sum / np.maximum(S1, 1e-12), 1.0)
        sse_cl = np.where(
            multi_p,
            np.maximum(Y2_sum - 2.0 * ratio_cl * Ymu_sum + (ratio_cl * ratio_cl) * S2, 0.0),
            0.0,
        )
        pois_cl = np.where(
            multi_p,
            np.where(
                s1_pos,
                ratio_cl * (S1 - S2 / np.maximum(S1, 1e-12)),
                S1 * (1.0 - 1.0 / cl_sizes_f[None, :]),
            ),
            0.0,
        )
        phi_c_cl = np.where(
            multi_p,
            np.where(
                s1_pos,
                (ratio_cl * ratio_cl)
                * (S2 - 2.0 * S3 / np.maximum(S1, 1e-12) + (S2 * S2) / np.maximum(S1 * S1, 1e-24)),
                S2 * (1.0 - 1.0 / cl_sizes_f[None, :]),
            ),
            0.0,
        )
        num_phi = np.sum(sse_cl - pois_cl, axis=1)
        den_phi = np.maximum(np.sum(phi_c_cl, axis=1), 1e-6)
        phi_w = np.clip(num_phi / den_phi, 1e-3, 10.0)

        # Pass ICC-2: Clipped standardized residuals -> exact within/between cluster variance components
        sum_r_cl = np.zeros((nv_s, P_clusters), dtype=np.float64)
        sum_r2_g = np.zeros(nv_s, dtype=np.float64)
        zr_cl = np.zeros((nv_s, P_clusters), dtype=np.float64) if z_dir_info is not None else None
        passes_used += 1
        for ch_csr, X_rot_c, log_off_c, _, _, cl_c, _ in iter_prepared_chunks():
            n_c = int(ch_csr.shape[1])
            if n_c == 0:
                continue
            indptr_c = np.asarray(ch_csr.indptr, dtype=np.int64)
            indices_c = np.asarray(ch_csr.indices, dtype=np.int32)
            data_c = np.asarray(ch_csr.data, dtype=np.float64)
            ord_c = np.argsort(cl_c, kind="stable")
            cl_sorted = cl_c[ord_c]
            starts_c = np.r_[0, np.flatnonzero(np.diff(cl_sorted)) + 1]
            u_cl_c = cl_sorted[starts_c]
            zc_ord = None
            if z_dir_info is not None:
                v_c_z, z_cl_mean, z_inv_s, _, _, _, _ = z_dir_info
                zc_c = ((X_rot_c @ v_c_z) - z_cl_mean[cl_c]) * z_inv_s
                zc_ord = zc_c[ord_c]

            for b0 in range(0, nv_s, g_blk):
                b1 = min(b0 + g_blk, nv_s)
                g_ids = sub_idx[b0:b1]
                B = int(g_ids.size)
                Y_blk = np.zeros((B, n_c), dtype=np.float64)
                for li, g_id in enumerate(g_ids):
                    s0, s1 = int(indptr_c[int(g_id)]), int(indptr_c[int(g_id) + 1])
                    if s1 > s0:
                        np.add.at(Y_blk[li], indices_c[s0:s1], data_c[s0:s1])
                Y_blk = np.maximum(Y_blk, 0.0)
                mu_blk = np.exp(np.clip(log_off_c[None, :] + beta_p[g_ids] @ X_rot_c.T, -20.0, 40.0))
                pw_b = phi_w[b0:b1, None]
                r_p = np.clip((Y_blk - mu_blk) / np.sqrt(mu_blk + pw_b * mu_blk * mu_blk), -3.5, 3.5)
                sum_r2_g[b0:b1] += np.sum(r_p * r_p, axis=1)
                rs = r_p[:, ord_c]
                sum_r_cl[b0:b1, u_cl_c] += np.add.reduceat(rs, starts_c, axis=1)
                if zr_cl is not None and zc_ord is not None:
                    zr_cl[b0:b1, u_cl_c] += np.add.reduceat(rs * zc_ord[None, :], starts_c, axis=1)

        cl_means = sum_r_cl / cl_sizes_f[None, :]
        sigma2_w = np.maximum(sum_r2_g - np.sum(cl_sizes_f[None, :] * (cl_means * cl_means), axis=1), 0.0) / float(
            n_total - P_clusters
        )
        sum_sw2 += float(np.sum(sigma2_w))
        if U_r is not None:
            resid_cl = cl_means - (cl_means @ U_r) @ U_r.T
            between_ss = np.sum(resid_cl * resid_cl, axis=1)
            sum_tau2_int += float(np.sum((between_ss - sigma2_w * c_inv_n) / float(P_clusters - rank_c)))
        elif z_dir_info is not None and zr_cl is not None:
            _, _, _, act_p, z2_act, inv_z2_mean, _ = z_dir_info
            delta_cl = zr_cl[:, act_p] / z2_act[None, :]
            var_delta = np.var(delta_cl, axis=1, ddof=1)
            sum_tau2_dir += float(np.sum(var_delta - sigma2_w * inv_z2_mean))

    mean_z2_cell_out = float(z_dir_info[6]) if z_dir_info is not None else 0.0
    if _return_components:
        return (
            n_valid,
            sum_sw2,
            sum_tau2_int,
            sum_tau2_dir,
            U_r is not None,
            z_dir_info is not None,
            mean_z2_cell_out,
            passes_used,
        )
    rho_hat, w_per_cl = _finalize_working_exchangeable_weights(
        n_valid=n_valid,
        sum_sw2=sum_sw2,
        sum_tau2_int=sum_tau2_int,
        sum_tau2_dir=sum_tau2_dir,
        has_ur=(U_r is not None),
        has_z_dir=(z_dir_info is not None),
        mean_z2_cell=mean_z2_cell_out,
        cl_sizes_f=cl_sizes_f,
        n_total=n_total,
    )
    return rho_hat, w_per_cl, passes_used


# =============================================================================
# Randomization Design Classifiers & Strictly Null-Equivariant Donor Scores
# =============================================================================


def _classify_pseudobulk_randomization_design(
    X_unit: np.ndarray,
    contrast: np.ndarray,
    cl_inv: np.ndarray,
    P: int,
    X_min_unit: np.ndarray | None = None,
    X_max_unit: np.ndarray | None = None,
) -> dict[str, Any]:
    """GL(F)-, scale-, shift-, and order-invariant randomization classifier for pseudobulk designs.

    Returns ``{"kind": ...}`` where ``kind`` is one of:
      - ``"donor_two_arm"``: unstratified binary two-arm donor design (only intercept + binary
        contrast; each donor strictly in arm 0 or arm 1, both arms non-empty, zero within-unit
        cell design variation).
      - ``"within_donor_paired"``: genuine balanced within-donor binary contrast (null subspace
        constant within every donor; every donor has equal nonzero counts in arm 0 and arm 1,
        and pure within-unit design rows).
      - ``"unsupported"``: continuous, confounded, multi-arm, impure, or unbalanced design where
        neither unstratified two-arm permutation nor donor sign-flip is an exact randomization group.
    """
    U, F = X_unit.shape
    if U < 2 or P < 2 or F < 1 or not (np.all(np.isfinite(X_unit)) and np.all(np.isfinite(contrast))):
        return {"kind": "unsupported", "note": "Insufficient units or non-finite design/contrast."}

    # Reject impure/mixed-arm or cell-varying pseudobulk units before design classification
    if X_min_unit is not None and X_max_unit is not None:
        if X_min_unit.shape != (U, F) or X_max_unit.shape != (U, F):
            return {"kind": "unsupported", "note": "Mismatched unit min/max design shape."}
        if not (np.all(np.isfinite(X_min_unit)) and np.all(np.isfinite(X_max_unit))):
            return {"kind": "unsupported", "note": "Non-finite cell design values inside pseudobulk units."}
        eps_f = float(np.finfo(np.float64).eps)
        dx_unit = X_max_unit - X_min_unit
        unit_span = np.max(X_unit, axis=0) - np.min(X_unit, axis=0)
        raw_mag = np.maximum(np.max(np.abs(X_max_unit), axis=0), np.max(np.abs(X_min_unit), axis=0))
        dx_tol = np.maximum(1e-8 * unit_span, 64.0 * eps_f * raw_mag)
        if bool(np.any(dx_unit > dx_tol[None, :])):
            return {
                "kind": "unsupported",
                "note": (
                    "Exact randomization unavailable: cell-level design varies within pseudobulk "
                    "units (impure donor arms or cell-level covariate)."
                ),
            }

    raw_col_s = np.max(np.abs(X_unit), axis=0)
    if np.any((raw_col_s == 0.0) & (contrast != 0.0)):
        return {"kind": "unsupported", "note": "Contrast loads on a zero design column."}

    # Overflow/underflow-safe contrast rescaling BEFORE centering & column equilibration
    c_max = float(np.max(np.abs(contrast)))
    if not (math.isfinite(c_max) and c_max > 0.0):
        return {"kind": "unsupported", "note": "Zero contrast vector."}
    c_work = np.asarray(contrast, dtype=np.float64) / c_max
    X_work = np.asarray(X_unit, dtype=np.float64)

    # Shift-invariant explicit intercept & midpoint centering (matches _equilibrate_contrast(center=True))
    X_work, c_work, _ = explicit_intercept(X_work, c_work)
    lo_x = np.min(X_work, axis=0)
    hi_x = np.max(X_work, axis=0)
    ic_cols = np.flatnonzero((lo_x == hi_x) & (lo_x != 0.0))
    if ic_cols.size > 0:
        k_ic = int(ic_cols[0])
        shift_x = np.where(lo_x != hi_x, 0.5 * lo_x + 0.5 * hi_x, 0.0)
        c_work = c_work - c_work[k_ic] * (shift_x / lo_x[k_ic])
        X_work = X_work - shift_x[None, :]

    col_s = np.max(np.abs(X_work), axis=0)
    nz = col_s > 0.0
    if np.any((~nz) & (c_work != 0.0)):
        return {"kind": "unsupported", "note": "Contrast loads on a zero design column."}
    Xe = np.zeros_like(X_work, dtype=np.float64)
    ce = np.zeros(F, dtype=np.float64)
    Xe[:, nz] = X_work[:, nz] / col_s[nz]
    ce[nz] = c_work[nz] / col_s[nz]
    ce_max = float(np.max(np.abs(ce)))
    if not (math.isfinite(ce_max) and ce_max > 0.0):
        return {"kind": "unsupported", "note": "Zero contrast vector."}
    ce /= ce_max
    ce_norm = float(np.linalg.norm(ce))
    if not (math.isfinite(ce_norm) and ce_norm > 0.0):
        return {"kind": "unsupported", "note": "Zero contrast vector."}

    U_s, s_s, Vt_s = np.linalg.svd(Xe, full_matrices=False)
    if s_s.size == 0 or not (math.isfinite(float(s_s[0])) and float(s_s[0]) > 0.0):
        return {"kind": "unsupported", "note": "Degenerate design matrix."}
    tol_sv = max(1e-10, float(max(U, F)) * float(np.finfo(np.float64).eps)) * float(s_s[0])
    keep = s_s > tol_sv
    r = int(np.sum(keep))
    if r < 2:
        return {
            "kind": "unsupported",
            "note": "Rank-1/intercept-only NB count design has no sign-symmetric null randomization group.",
        }

    Ur = U_s[:, keep]
    sr = s_s[keep]
    Vr = Vt_s[keep, :].T
    ce_proj = Vr @ (Vr.T @ ce)
    if float(np.linalg.norm(ce - ce_proj)) > 1e-8 * ce_norm:
        return {"kind": "unsupported", "note": "Contrast is not estimable in design rowspace."}

    u_c = Ur @ ((Vr.T @ ce) / sr)
    u_norm = float(np.linalg.norm(u_c))
    if not (math.isfinite(u_norm) and u_norm > 0.0):
        return {"kind": "unsupported", "note": "Degenerate contrast loading vector."}
    u_hat = u_c / u_norm

    U_perp = Ur - np.outer(u_hat, u_hat @ Ur)
    Un, _, _ = np.linalg.svd(U_perp, full_matrices=False)
    Q_null = Un[:, : r - 1]

    # Constant intercept vector must lie in the null subspace N_0 = {X beta : c^T beta = 0}
    ones = np.ones(U, dtype=np.float64)
    ones_resid = ones - Q_null @ (Q_null.T @ ones)
    if float(np.linalg.norm(ones_resid)) > 1e-8 * math.sqrt(float(U)):
        return {
            "kind": "unsupported",
            "note": "Exact randomization unavailable: constant intercept does not lie in the null subspace.",
        }

    # 1. Unstratified rank-2 binary design (either between-donor two-arm OR balanced within-donor paired)
    if r == 2:
        u_min = float(np.min(u_hat))
        u_max = float(np.max(u_hat))
        span = u_max - u_min
        if span > 1e-12 * max(abs(u_min), abs(u_max), 1.0):
            tol_u = 1e-7 * span
            is_lo = np.abs(u_hat - u_min) <= tol_u
            is_hi = np.abs(u_hat - u_max) <= tol_u
            if bool(np.all(is_lo | is_hi)):
                unit_arm = is_hi.astype(np.uint8)
                donor_arm = np.full(P, -1, dtype=np.int8)
                all_pure = True
                all_paired_bal = True
                for p in range(P):
                    pm = cl_inv == p
                    if not np.any(pm):
                        all_pure = False
                        all_paired_bal = False
                        break
                    a_p = unit_arm[pm]
                    n1_p = int(np.sum(a_p == 1))
                    n0_p = int(a_p.size - n1_p)
                    if n0_p == 0 or n1_p == 0:
                        donor_arm[p] = 1 if n1_p > 0 else 0
                        all_paired_bal = False
                    else:
                        all_pure = False
                        if n0_p != n1_p:
                            all_paired_bal = False
                if all_pure and bool(np.any(donor_arm == 0)) and bool(np.any(donor_arm == 1)):
                    return {"kind": "donor_two_arm", "donor_arm": donor_arm.astype(np.uint8)}
                if all_paired_bal:
                    return {"kind": "within_donor_paired", "unit_arm": unit_arm}

    # 2. Balanced within-donor paired binary contrast with donor-constant nuisance (e.g. ~ donor + arm)
    if U > P:
        null_const_ok = True
        for p in range(P):
            pm = cl_inv == p
            if int(np.sum(pm)) < 2:
                null_const_ok = False
                break
            qp = Q_null[pm]
            if float(np.max(np.linalg.norm(qp - np.mean(qp, axis=0, keepdims=True), axis=1))) > 1e-7:
                null_const_ok = False
                break
        if null_const_ok:
            u_span_glob = float(np.ptp(u_hat))
            unit_arm = np.zeros(U, dtype=np.uint8)
            jumps: list[float] = []
            paired_ok = u_span_glob > 1e-12
            if paired_ok:
                for p in range(P):
                    pm = cl_inv == p
                    up = u_hat[pm]
                    a_p = float(np.min(up))
                    b_p = float(np.max(up))
                    sp_p = b_p - a_p
                    if sp_p <= 1e-7 * u_span_glob:
                        paired_ok = False
                        break
                    tol_p = 1e-7 * sp_p
                    lo_p = np.abs(up - a_p) <= tol_p
                    hi_p = np.abs(up - b_p) <= tol_p
                    if not bool(np.all(lo_p | hi_p)):
                        paired_ok = False
                        break
                    n1_p = int(np.sum(hi_p))
                    n0_p = int(up.size - n1_p)
                    if n0_p < 1 or n0_p != n1_p:
                        paired_ok = False
                        break
                    unit_arm[pm] = hi_p.astype(np.uint8)
                    jumps.append(sp_p)
            if paired_ok and jumps:
                j_arr = np.asarray(jumps, dtype=np.float64)
                if float(np.ptp(j_arr)) <= 1e-6 * float(np.max(j_arr)):
                    return {"kind": "within_donor_paired", "unit_arm": unit_arm}

    return {
        "kind": "unsupported",
        "note": (
            "Exact randomization unavailable: design is neither an unstratified binary two-arm "
            "donor design nor a balanced within-donor paired binary design."
        ),
    }


def _classify_streaming_cell_randomization_design(
    n_total: int,
    P_clusters: int,
    cl_counts: np.ndarray,
    dx_sum_cl: np.ndarray,
    x_anchor: np.ndarray,
    dinfo: Mapping[str, Any],
    G_rot_cl: np.ndarray,
    uniq_x_rot: np.ndarray | None,
) -> dict[str, Any]:
    """Zero-O(N)-RAM GL(F)-invariant randomization classifier for streaming cell-level designs."""
    rank_x = int(dinfo["rank_x"])
    if (not bool(dinfo["estimable"])) or rank_x < 2 or P_clusters < 2 or n_total < 2:
        return {"kind": "unsupported", "note": "Unidentifiable contrast or insufficient rank/clusters."}

    G_rot = np.asarray(dinfo["G_rot"], dtype=np.float64)
    c_unit = np.asarray(dinfo["c_unit"], dtype=np.float64)
    F = int(c_unit.shape[0])

    # Exact zero-cancellation per-donor rotated means from Pass-1 sufficient sums
    ds = x_anchor - dinfo["shift"]
    col_scale = dinfo["col_scale"]
    implicit = dinfo["implicit"]
    intercept = int(dinfo["intercept"])
    T_rot = dinfo["T_rot"]
    x_mean_s = (
        dx_sum_cl / np.maximum(cl_counts[:, None].astype(np.float64), 1.0) + ds[None, :]
    ) / col_scale[None, :]
    if implicit.size > 0:
        x_mean_s[:, intercept] = 1.0
    x_mean_rot = np.ascontiguousarray(x_mean_s @ T_rot.T, dtype=np.float64)
    s_rot = np.sum(x_mean_rot * cl_counts[:, None].astype(np.float64), axis=0)

    ev_g, U_g = np.linalg.eigh(0.5 * (G_rot + G_rot.T))
    d_max = float(np.max(ev_g)) if F > 0 else 0.0
    if not (math.isfinite(d_max) and d_max > 1e-30):
        return {"kind": "unsupported", "note": "Degenerate design Gram matrix."}
    keep = ev_g > 1e-10 * d_max
    r = int(np.sum(keep))
    if r < 2:
        return {
            "kind": "unsupported",
            "note": "Rank-1/intercept-only NB count design has no sign-symmetric null randomization group.",
        }
    Ug = U_g[:, keep]
    sg = np.sqrt(ev_g[keep])
    inv_sg = 1.0 / sg
    G_rot_pinv = (Ug * (1.0 / ev_g[keep])[None, :]) @ Ug.T

    # Verify constant vector 1_N lies in the null subspace N_0 = {X beta : c^T beta = 0}
    alpha_hat = G_rot_pinv @ s_rot
    resid_ones_sq = float(n_total) - float(np.dot(s_rot, alpha_hat))
    if abs(resid_ones_sq) > 1e-8 * float(n_total):
        return {"kind": "unsupported", "note": "Exact randomization unavailable: design lacks an intercept."}
    c_dot_a = abs(float(np.dot(c_unit, alpha_hat)))
    if c_dot_a > 1e-8 * max(float(np.linalg.norm(alpha_hat)) * float(np.linalg.norm(c_unit)), 1e-30):
        return {
            "kind": "unsupported",
            "note": "Exact randomization unavailable: constant intercept does not lie in the null subspace.",
        }

    v_c = G_rot_pinv @ c_unit
    E_tot = float(v_c @ G_rot @ v_c)
    if not (math.isfinite(E_tot) and E_tot > 1e-30):
        return {"kind": "unsupported", "note": "Degenerate contrast energy."}

    u_bar_p = x_mean_rot @ v_c
    e_cl = np.einsum("i,pij,j->p", v_c, G_rot_cl, v_c)
    ss_within = np.maximum(e_cl - cl_counts.astype(np.float64) * (u_bar_p ** 2), 0.0)

    # 1. Unstratified binary two-arm between-donor design
    # Note: exact per-cell purity is also verified during the CR2 chunk pass (zero extra passes)
    # so even sub-tolerance within-donor deviations (e.g., +-1e-6 4-level predictors) are rejected.
    if r == 2 and float(np.max(ss_within)) <= 1e-10 * E_tot:
        u_min = float(np.min(u_bar_p))
        u_max = float(np.max(u_bar_p))
        span = u_max - u_min
        if span > 1e-12 * max(abs(u_min), abs(u_max), 1.0):
            tol_u = 1e-7 * span
            is_lo = np.abs(u_bar_p - u_min) <= tol_u
            is_hi = np.abs(u_bar_p - u_max) <= tol_u
            uniq_ok = True
            if uniq_x_rot is not None:
                u_uniq_2 = uniq_x_rot @ v_c
                uniq_ok = bool(np.all((np.abs(u_uniq_2 - u_min) <= tol_u) | (np.abs(u_uniq_2 - u_max) <= tol_u)))
            if uniq_ok and bool(np.all(is_lo | is_hi)) and bool(np.any(is_lo)) and bool(np.any(is_hi)):
                return {
                    "kind": "donor_two_arm",
                    "donor_arm": is_hi.astype(np.uint8),
                    "v_c": v_c,
                    "u_lo": u_min,
                    "u_hi": u_max,
                    "u_tol": tol_u,
                }

    # 2. Balanced within-donor paired binary contrast (null subspace constant within every donor)
    # Works for arbitrary P (no reliance on uniq_x_rot cap): derives (u_lo, u_hi) directly from
    # sufficient donor sums/squares and verifies strict per-cell binary purity during the CR2 pass.
    if P_clusters < n_total and bool(np.all((cl_counts >= 2) & ((cl_counts % 2) == 0))):
        w_c = inv_sg * (Ug.T @ c_unit)
        w_norm = float(np.linalg.norm(w_c))
        if w_norm > 1e-30:
            w_hat = w_c / w_norm
            proj_null = np.eye(r, dtype=np.float64) - np.outer(w_hat, w_hat)
            Uz, _, _ = np.linalg.svd(proj_null, full_matrices=False)
            Z0 = Uz[:, : r - 1]
            # V0 satisfies (X_rot @ V0)^T (X_rot @ V0) = I_{r-1} and X_rot @ V0 spans N_0.
            # Since every W_p >= 0, tr(V0^T (sum_p W_p) V0) == 0 iff N_0 is donor-constant.
            V0 = (Ug * inv_sg[None, :]) @ Z0
            W_tot = G_rot - (x_mean_rot.T * cl_counts.astype(np.float64)[None, :]) @ x_mean_rot
            sc_null_tot = float(np.trace(V0.T @ W_tot @ V0))
            if sc_null_tot <= 1e-10 * float(r - 1):
                delta_sq = float(np.sum(ss_within)) / float(n_total)
                if math.isfinite(delta_sq) and delta_sq > 0.0:
                    delta = math.sqrt(delta_sq)
                    span = 2.0 * delta
                    u_mid = float(np.sum(u_bar_p * cl_counts.astype(np.float64)) / float(n_total))
                    u_lo = u_mid - delta
                    u_hi = u_mid + delta
                    if span > 1e-12 * max(abs(u_lo), abs(u_hi), 1.0):
                        tol_u = 1e-7 * span
                        uniq_ok = True
                        if uniq_x_rot is not None:
                            u_uniq = uniq_x_rot @ v_c
                            uniq_ok = bool(
                                np.all((np.abs(u_uniq - u_lo) <= tol_u) | (np.abs(u_uniq - u_hi) <= tol_u))
                            )
                        exp_ss_all = cl_counts.astype(np.float64) * delta_sq
                        mean_ok = bool(np.all(np.abs(u_bar_p - u_mid) <= 1e-6 * span))
                        ss_ok = bool(
                            np.all(
                                np.abs(ss_within - exp_ss_all)
                                <= 1e-6 * np.maximum(exp_ss_all, 1e-30 * E_tot)
                            )
                        )
                        if uniq_ok and mean_ok and ss_ok:
                            return {
                                "kind": "within_donor_paired",
                                "v_c": v_c,
                                "u_lo": u_lo,
                                "u_hi": u_hi,
                                "u_mid": u_mid,
                                "u_tol": tol_u,
                            }

    return {
        "kind": "unsupported",
        "note": (
            "Exact randomization unavailable: design is neither an unstratified binary two-arm "
            "donor design nor a balanced within-donor paired binary design."
        ),
    }


def _unique_str_labels(items: Sequence[Any]) -> tuple[str, ...]:
    """Stringify biological unit IDs, disambiguating mixed-type collisions (e.g. 0 vs '0')."""
    raw = tuple(str(x) for x in items)
    if len(set(raw)) < len(raw):
        return tuple(f"{type(x).__name__}:{x}" for x in items)
    return raw


def _arm_blind_two_arm_null_scores(
    Y_donor: np.ndarray,
    E_donor: np.ndarray,
    valid_mask: np.ndarray,
    c_huber: float,
    *,
    use_native: bool = True,
) -> np.ndarray:
    """Compute strictly arm-blind intercept-only null scores `(P, G)` for exact two-arm permutation.

    Accepts either 1D shared donor exposures `(P,)` or 2D per-gene donor exposures `(G, P)`.
    """
    G, P = Y_donor.shape
    out_soa = np.zeros((P, G), dtype=np.float64)
    if G == 0 or P == 0:
        return out_soa
    E_arr = np.asarray(E_donor, dtype=np.float64)
    is_2d_e = E_arr.ndim == 2
    if is_2d_e:
        if E_arr.shape != (G, P):
            raise ValueError(f"2D E_donor shape {E_arr.shape} must match (G={G}, P={P}).")
        E_safe_2d = np.maximum(E_arr, 1e-30)
    else:
        E_safe_1d = np.maximum(E_arr.reshape(P), 1e-30)
        e_sum_1d = float(np.sum(E_safe_1d))
        if not (math.isfinite(e_sum_1d) and e_sum_1d > 0.0):
            return out_soa
    act = np.flatnonzero(valid_mask)
    if act.size == 0:
        return out_soa
    finite_c = math.isfinite(c_huber)
    use_nat = bool(use_native) and _core_native_available()
    chunk_g = max(1, min(int(act.size), 1_048_576 // max(P, 1)))
    for start in range(0, int(act.size), chunk_g):
        blk_g = act[start : start + chunk_g]
        y_blk = np.asarray(Y_donor[blk_g], dtype=np.float64)
        if is_2d_e:
            e_blk = E_safe_2d[blk_g]
            fin_row = np.all(np.isfinite(y_blk), axis=1) & np.all(np.isfinite(e_blk), axis=1)
        else:
            fin_row = np.all(np.isfinite(y_blk), axis=1)
        if not np.any(fin_row):
            continue
        blk_g = blk_g[fin_row]
        y_pos = np.maximum(y_blk[fin_row], 0.0)
        y_sum = np.sum(y_pos, axis=1)
        if is_2d_e:
            e_sub = e_blk[fin_row]
            e_sum_v = np.sum(e_sub, axis=1)
            pos_row = (y_sum > 0.0) & (e_sum_v > 0.0) & np.isfinite(e_sum_v)
        else:
            pos_row = y_sum > 0.0
        if not np.any(pos_row):
            continue
        blk_g = blk_g[pos_row]
        y_pos = y_pos[pos_row]
        y_sum = y_sum[pos_row]
        if is_2d_e:
            e_use = e_sub[pos_row]
            lam0 = y_sum / e_sum_v[pos_row]
            mu0 = np.maximum(lam0[:, None] * e_use, 1e-12)
        else:
            lam0 = y_sum / e_sum_1d
            mu0 = np.maximum(lam0[:, None] * E_safe_1d[None, :], 1e-12)
        den_phi = np.maximum(np.sum(mu0 * mu0, axis=1), 1e-18)
        phi0 = np.clip(np.sum((y_pos - mu0) ** 2 - mu0, axis=1) / den_phi, 1e-4, 20.0)
        v0 = np.maximum(mu0 + phi0[:, None] * (mu0 * mu0), 1e-18)
        sd0 = np.sqrt(v0)
        r0 = (y_pos - mu0) / sd0
        if finite_c:
            phi0_2d = np.broadcast_to(phi0[:, None], mu0.shape)
            if use_nat:
                a0, m0, _ = _nb_huber_moments_native(mu0, phi0_2d, c_huber)
            else:
                a0, m0, _, _, _, _ = _nb_huber_moments_ext_vec(mu0, phi0_2d, c_huber)
            psi0 = np.clip(r0, -c_huber, c_huber) - a0
            u0 = (mu0 / sd0) * psi0
            info0 = (mu0 * mu0 / v0) * np.maximum(m0, 1e-8)
        else:
            inv_den = 1.0 / (1.0 + phi0[:, None] * mu0)
            u0 = (y_pos - mu0) * inv_den
            info0 = mu0 * inv_den
        scale_g = np.maximum(np.mean(info0, axis=1), 1e-12) * _LN2
        out_soa[:, blk_g] = (u0 / scale_g[:, None]).T
    return out_soa


def _paired_within_donor_null_scores(
    Y_pair: np.ndarray,
    E_pair: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute strictly donor-local antisymmetric log2-rate differences `(P, G)` for exact sign-flip.

    Accepts either shared `(P, 2)` exposures or per-gene `(G, P, 2)` exposures.
    """
    G, P, _ = Y_pair.shape
    out_soa = np.zeros((P, G), dtype=np.float64)
    E_arr = np.asarray(E_pair, dtype=np.float64)
    is_3d_e = E_arr.ndim == 3
    act = np.flatnonzero(valid_mask)
    if act.size == 0:
        return out_soa
    y0 = np.maximum(Y_pair[act, :, 0], 0.0)
    y1 = np.maximum(Y_pair[act, :, 1], 0.0)
    if is_3d_e:
        E0_a = np.maximum(E_arr[act, :, 0], 1e-30)
        E1_a = np.maximum(E_arr[act, :, 1], 1e-30)
        fin = (
            np.all(np.isfinite(y0) & np.isfinite(y1), axis=1)
            & np.all(np.isfinite(E0_a) & np.isfinite(E1_a), axis=1)
        )
        if np.any(fin):
            idx_f = act[fin]
            e0f, e1f = E0_a[fin], E1_a[fin]
            eps = 1.0 / np.maximum(e0f + e1f, 1e-30)
            r1 = y1[fin] / e1f
            r0 = y0[fin] / e0f
            s_pair = np.log2((r1 + eps) / (r0 + eps))
            out_soa[:, idx_f] = s_pair.T
    else:
        E0 = np.maximum(E_arr[:, 0], 1e-30)
        E1 = np.maximum(E_arr[:, 1], 1e-30)
        eps = 1.0 / np.maximum(E0 + E1, 1e-30)
        fin = np.all(np.isfinite(y0) & np.isfinite(y1), axis=1)
        if np.any(fin):
            idx_f = act[fin]
            r1 = y1[fin] / E1[None, :]
            r0 = y0[fin] / E0[None, :]
            s_pair = np.log2((r1 + eps[None, :]) / (r0 + eps[None, :]))
            out_soa[:, idx_f] = s_pair.T
    return out_soa


# =============================================================================
# Pseudobulk DonorEvidence Helper
# =============================================================================


def _build_pseudobulk_donor_evidence(
    Y_pb: np.ndarray,
    X_pb: np.ndarray,
    log_off_pb: np.ndarray,
    contrast: np.ndarray,
    fit: Mapping[str, Any],
    donor_ids: Sequence[str],
    gene_ids: Sequence[str],
    n_obs_donor: np.ndarray,
    *,
    clusters_pb: np.ndarray | None = None,
    groups_pb: np.ndarray | None = None,
    c_huber: float = 1.8,
    use_native: bool = True,
    pre_equilibrated: bool = False,
) -> tuple[DonorEvidence, np.ndarray, np.ndarray]:
    """Build exact linearized null-hypothesis CR2 DonorEvidence for pseudobulk `run_de` output."""
    G, U = Y_pb.shape
    F = X_pb.shape[1]
    c_vec = np.asarray(contrast, dtype=np.float64).reshape(F)
    beta = np.asarray(fit["beta"], dtype=np.float64)
    phi_grp = np.asarray(fit["phi_group"], dtype=np.float64)
    sw = np.asarray(fit.get("sample_weights", np.ones(U, dtype=np.float64)), dtype=np.float64)
    testable = np.asarray(fit["testable"], dtype=bool)
    lfc_log2 = np.asarray(fit["lfc_log2"], dtype=np.float64)
    se_model = np.asarray(fit["se_model_log2"], dtype=np.float64)

    X_f64_in = np.ascontiguousarray(X_pb, dtype=np.float64)
    if not pre_equilibrated and fit.get("_copy_keep") is not None:
        keep_cp = np.asarray(fit["_copy_keep"], dtype=np.int64).reshape(-1)
        Y_pb = np.ascontiguousarray(Y_pb[:, keep_cp])
        X_f64_in = np.ascontiguousarray(X_f64_in[keep_cp])
        log_off_pb = np.ascontiguousarray(log_off_pb[..., keep_cp])
        sw = np.ascontiguousarray(sw[keep_cp])
        if clusters_pb is not None:
            clusters_pb = [clusters_pb[int(i)] for i in keep_cp]
        if groups_pb is not None:
            groups_pb = np.asarray(groups_pb)[keep_cp]
        U = int(X_f64_in.shape[0])
    if not pre_equilibrated and U > 0 and F > 0:
        from ._design import explicit_intercept, predictor_basis
        from .huber_nb import _mallows_leverage_weights, _shift_contrast_for_origin

        origin_sh = fit.get("_origin_shift")
        if origin_sh is not None and len(origin_sh) == 3:
            s_orig, u_orig, beta_sh = origin_sh
            X_eff = X_f64_in - np.asarray(s_orig, dtype=np.float64)[None, :]
            c_eff = _shift_contrast_for_origin(c_vec, s_orig, u_orig)
            beta_eff = np.asarray(beta_sh, dtype=np.float64)
        else:
            X_eff = X_f64_in
            c_eff = c_vec
            beta_eff = beta

        X_b, c_b, _ = explicit_intercept(X_eff.copy(), c_eff.copy())
        active_sw = np.isfinite(sw) & (sw > 0.0)
        has_partial_sw = bool(np.any(active_sw)) and not bool(np.all(active_sw))
        X_ref = X_b[active_sw] if has_partial_sw else X_b
        const = np.flatnonzero((np.ptp(X_ref, axis=0) == 0.0) & (X_ref[0] != 0.0))
        if const.size:
            ic = int(const[0])
            shift = np.where(np.ptp(X_ref, axis=0) > 0.0, np.min(X_ref, axis=0), 0.0)
            shift_ratio = shift / X_ref[0, ic]
            X_b = X_b - shift
            X_ref = X_ref - shift
            c_b = c_b - c_b[ic] * shift_ratio
        col_scale = np.max(np.abs(X_ref), axis=0)
        col_scale[col_scale == 0.0] = 1.0
        X_b = X_b / col_scale
        X_ref = X_ref / col_scale
        c_b = c_b / col_scale
        if has_partial_sw:
            Q_act, transform = predictor_basis(X_ref)
            n_act = int(Q_act.shape[0])
            Q_eq = np.zeros((U, Q_act.shape[1]), dtype=np.float64)
            Q_eq[active_sw] = Q_act
            c_vec = c_b @ transform
            beta = ((beta_eff @ X_eff[active_sw].T) @ Q_act) / float(max(n_act, 1))
            h_w = np.zeros(U, dtype=np.float64)
            h_w[active_sw] = _mallows_leverage_weights(Q_act)
        else:
            Q_eq, transform = predictor_basis(X_b)
            c_vec = c_b @ transform
            # Project fitted eta onto unit-RMS orthonormal basis Q_eq (Q_eq^T Q_eq = U I on active cols)
            beta = ((beta_eff @ X_eff.T) @ Q_eq) / float(max(U, 1))
            h_w = _mallows_leverage_weights(Q_eq)
        X_pb = Q_eq
        cl_w_raw = fit.get("cluster_weights")
        if cl_w_raw is not None and fit.get("_copy_keep") is not None:
            cl_w_raw = np.asarray(cl_w_raw, dtype=np.float64)[np.asarray(fit["_copy_keep"], dtype=np.int64).reshape(-1)]
        hw_eff = h_w if cl_w_raw is None else (h_w * np.asarray(cl_w_raw, dtype=np.float64).reshape(U))
        sw = sw * hw_eff
        if fit.get("groups_effective") is not None:
            ge_raw = fit["groups_effective"]
            if fit.get("_copy_keep") is not None:
                ge_raw = np.asarray(ge_raw)[np.asarray(fit["_copy_keep"], dtype=np.int64).reshape(-1)]
            groups_pb = ge_raw

    if clusters_pb is not None:
        _, cl_inv = factor_ids(clusters_pb, "clusters")
        P = int(len(donor_ids))
    else:
        cl_inv = np.arange(U, dtype=np.int64)
        P = U

    if groups_pb is not None and phi_grp.shape[1] > 1:
        _, grp_inv = factor_ids(groups_pb, "groups")
        grp_inv = np.clip(grp_inv.astype(np.int64, copy=False), 0, phi_grp.shape[1] - 1)
    else:
        grp_inv = np.zeros(U, dtype=np.int64)

    orth_soa = np.zeros((P, G), dtype=np.float64)
    prec_soa = np.zeros((P, G), dtype=np.float64)
    e_cr2_soa = np.zeros((P, G), dtype=np.float64)
    finite_c = math.isfinite(c_huber)
    use_nat = bool(use_native) and _core_native_available()

    act_all = np.flatnonzero(testable)
    if G > 0 and U > 0 and F > 0 and act_all.size > 0:
        unclustered = clusters_pb is None
        X_f64 = np.ascontiguousarray(X_pb, dtype=np.float64)
        if not unclustered:
            cl_counts = np.bincount(cl_inv, minlength=P)
            nonempty_cl = np.flatnonzero(cl_counts > 0)
            cl_ord = np.argsort(cl_inv, kind="mergesort")
            X_cl_ord = np.ascontiguousarray(X_f64[cl_ord], dtype=np.float64)
            cl_ends_ne = np.cumsum(cl_counts[nonempty_cl], dtype=np.int64)
            cl_starts_ne = np.empty(nonempty_cl.size, dtype=np.int64)
            if nonempty_cl.size > 0:
                cl_starts_ne[0] = 0
                if nonempty_cl.size > 1:
                    cl_starts_ne[1:] = cl_ends_ne[:-1]

        # Bound temporary block buffers (mu/phi/X_w/U_s) to <= ~16-32 MB regardless of G, U, F.
        chunk_g = max(1, min(int(act_all.size), 1_048_576 // max(U, 1), 2_000_000 // max(U * F, 1)))
        for start in range(0, int(act_all.size), chunk_g):
            blk_idx = act_all[start : start + chunk_g]
            beta_blk = beta[blk_idx]
            y_blk = Y_pb[blk_idx]
            fin_row = np.all(np.isfinite(beta_blk), axis=1) & np.all(np.isfinite(y_blk), axis=1)
            if not np.any(fin_row):
                continue
            blk_idx = blk_idx[fin_row]
            beta_blk = beta_blk[fin_row]
            y_blk = y_blk[fin_row]

            off_blk = log_off_pb[None, :] if log_off_pb.ndim == 1 else log_off_pb[blk_idx]
            mu_blk = np.exp(np.clip(off_blk + beta_blk @ X_f64.T, -20.0, 40.0))
            phi_raw_blk = phi_grp[blk_idx][:, grp_inv]
            phi_blk = np.where(
                np.isfinite(phi_raw_blk) & (phi_raw_blk > 0.0), phi_raw_blk, 1e-4
            )
            v_blk = np.maximum(mu_blk + phi_blk * mu_blk * mu_blk, 1e-18)
            sd_blk = np.sqrt(v_blk)
            r_blk = (np.maximum(y_blk, 0.0) - mu_blk) / sd_blk
            if finite_c:
                if use_nat:
                    a_blk, m_blk, _ = _nb_huber_moments_native(mu_blk, phi_blk, c_huber)
                else:
                    a_blk, m_blk, _, _, _, _ = _nb_huber_moments_ext_vec(mu_blk, phi_blk, c_huber)
                psi_blk = np.clip(r_blk, -c_huber, c_huber) - a_blk
                m_val_blk = np.maximum(m_blk, 1e-8)
            else:
                psi_blk = r_blk
                m_val_blk = np.ones_like(mu_blk)
            u_sc_blk = sw[None, :] * (mu_blk / sd_blk) * psi_blk
            bw_blk = sw[None, :] * (mu_blk * mu_blk / v_blk) * m_val_blk

            if unclustered:
                nonneg_mask = np.all(np.isfinite(bw_blk) & (bw_blk >= 0.0), axis=1)
            else:
                nonneg_mask = np.zeros(blk_idx.size, dtype=bool)

            if np.any(nonneg_mask):
                # Vectorized exact SVD + rank-1 spectral identity for singleton clusters (bw >= 0):
                # X_w = diag(sqrt(bw)) X = U_s diag(s) V^T avoids normal-equation condition-number
                # squaring and 0 * inf overflow on zero-weight rows:
                #   lam_p = ||U_s[p, pos]||^2, alpha = (V[:, pos]^T c) / s[pos],
                #   sqrt(bw_p) (x_p^T B_half v_w) = U_s[p, pos] @ alpha.
                nn_pos = np.flatnonzero(nonneg_mask)
                g_nn = blk_idx[nn_pos]
                bw_nn = bw_blk[nn_pos]
                usc_nn = u_sc_blk[nn_pos]
                sbw_nn = np.sqrt(bw_nn)
                pos_w = sbw_nn > 0.0
                X_w = np.where(pos_w[:, :, None], sbw_nn[:, :, None] * X_f64[None, :, :], 0.0)
                fin_x = np.all(np.isfinite(X_w), axis=(1, 2))
                X_w_safe = np.where(fin_x[:, None, None], X_w, 0.0)

                U_s, s_val, Vt = np.linalg.svd(X_w_safe, full_matrices=False)
                s_max = s_val[:, 0]
                ok_h = fin_x & np.isfinite(s_max) & (s_max > 1e-15)
                tol_s = 1e-6 * np.where(ok_h, s_max, 0.0)
                pos_s = ok_h[:, None] & (s_val > tol_s[:, None])
                inv_s_val = np.where(pos_s, 1.0 / np.maximum(s_val, 1e-300), 0.0)
                alpha = np.matmul(Vt, c_vec) * inv_s_val
                v_norm2 = np.sum(alpha * alpha, axis=1)
                ok = ok_h & np.isfinite(v_norm2) & (v_norm2 > 1e-30)
                if np.any(ok):
                    ok_i = np.flatnonzero(ok)
                    g_ok = g_nn[ok_i]
                    U_ok = U_s[ok_i] * pos_s[ok_i, None, :]
                    alpha_ok = alpha[ok_i]
                    vn2_ok = v_norm2[ok_i]
                    sbw_ok = sbw_nn[ok_i]
                    usc_ok = usc_nn[ok_i]
                    pos_w_ok = pos_w[ok_i]

                    lam_p = np.sum(U_ok * U_ok, axis=2)
                    w_u = np.matmul(U_ok, alpha_ok[:, :, None])[..., 0]
                    h_share = (w_u * w_u) / vn2_ok[:, None]
                    e_fit_raw = np.where(
                        pos_w_ok,
                        (usc_ok / np.where(pos_w_ok, sbw_ok, 1.0)) * w_u,
                        0.0,
                    )
                    # Exact fallback only for rows with bw == 0 and u_sc != 0 (never touches 0 * inf rows)
                    zero_nz = (~pos_w_ok) & (usc_ok != 0.0)
                    if np.any(zero_nz):
                        v_orig = np.matmul(
                            Vt[ok_i].swapaxes(-1, -2),
                            (alpha_ok * inv_s_val[ok_i])[:, :, None],
                        )[..., 0]
                        gi_z, ui_z = np.nonzero(zero_nz)
                        e_fit_raw[gi_z, ui_z] = usc_ok[gi_z, ui_z] * np.sum(
                            X_f64[ui_z] * v_orig[gi_z], axis=1
                        )
                    e_fit = e_fit_raw * _INV_LN2
                    is_u = lam_p >= 1.0 - 1e-6
                    lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
                    inv_cr2 = np.where(is_u, 0.0, 1.0 / np.sqrt(1.0 - lj))
                    e_cr2 = inv_cr2 * e_fit

                    hs_tot = np.sum(h_share, axis=1)
                    hs_pos = hs_tot > 1e-12
                    h_share = np.where(
                        hs_pos[:, None],
                        h_share / np.where(hs_pos, hs_tot, 1.0)[:, None],
                        h_share,
                    )
                    e_fit = e_fit - np.sum(e_fit, axis=1, keepdims=True) * h_share
                    orth_soa[:, g_ok] = (h_share * lfc_log2[g_ok, None] + e_fit).T
                    vm_ok = np.maximum(se_model[g_ok] ** 2, 1e-18)
                    prec_soa[:, g_ok] = (h_share / vm_ok[:, None]).T
                    e_cr2_soa[:, g_ok] = e_cr2.T

            if not np.all(nonneg_mask):
                rem_pos = np.flatnonzero(~nonneg_mask)
                for loc_i in rem_pos:
                    g = int(blk_idx[loc_i])
                    bw = bw_blk[loc_i]
                    u_sc = u_sc_blk[loc_i]
                    h_share = np.zeros(P, dtype=np.float64)
                    e_fit = np.zeros(P, dtype=np.float64)
                    e_cr2 = np.zeros(P, dtype=np.float64)

                    if not unclustered and bool(np.all(np.isfinite(bw) & (bw >= 0.0))):
                        # Clustered exact SVD path: O(U * F) memory, zero normal-equation squaring,
                        # and exact zero-weight guard (never forms U * F^2 or 0 * inf).
                        bw_ord = bw[cl_ord]
                        usc_ord = u_sc[cl_ord]
                        sbw_ord = np.sqrt(bw_ord)
                        pos_w = sbw_ord > 0.0
                        X_w = np.where(pos_w[:, None], X_cl_ord * sbw_ord[:, None], 0.0)
                        if not np.all(np.isfinite(X_w)):
                            continue
                        U_s, s_val, Vt = np.linalg.svd(X_w, full_matrices=False)
                        s_max = float(s_val[0])
                        if not (math.isfinite(s_max) and s_max > 1e-15):
                            continue
                        pos_s = s_val > 1e-6 * s_max
                        if not np.any(pos_s):
                            continue
                        U_pos = U_s[:, pos_s]
                        s_pos = s_val[pos_s]
                        Vt_pos = Vt[pos_s, :]
                        r_pos = int(s_pos.size)
                        alpha = (Vt_pos @ c_vec) / s_pos
                        v_norm2 = float(np.dot(alpha, alpha))
                        if not (math.isfinite(v_norm2) and v_norm2 > 1e-30):
                            continue

                        if nonempty_cl.size > 0:
                            r_ord = np.where(
                                pos_w,
                                usc_ord / np.where(pos_w, sbw_ord, 1.0),
                                0.0,
                            )
                            bg_rows = np.where(pos_w[:, None], U_pos * r_ord[:, None], 0.0)
                            zero_nz = (~pos_w) & (usc_ord != 0.0)
                            if np.any(zero_nz):
                                bg_rows[zero_nz] = (
                                    (X_cl_ord[zero_nz] @ Vt_pos.T) / s_pos[None, :]
                                ) * usc_ord[zero_nz, None]
                            bg_all = np.add.reduceat(bg_rows, cl_starts_ne, axis=0)
                            e_fit[nonempty_cl] = (bg_all @ alpha) * _INV_LN2
                            has_zero_nz_ne = np.add.reduceat(zero_nz.astype(np.int64), cl_starts_ne) > 0
                            for ci, (p_val, s0, e0) in enumerate(zip(nonempty_cl, cl_starts_ne, cl_ends_ne)):
                                p_idx = int(p_val)
                                s0i, e0i = int(s0), int(e0)
                                Up = U_pos[s0i:e0i]
                                if not bool(has_zero_nz_ne[ci]):
                                    # Exact thin SVD of U_p (no normal-equation squaring U_p^T U_p):
                                    # preserves tiny positive singular values and eliminates structural
                                    # null-space leakage on unit-leverage / low-rank clusters.
                                    Wp, sv, Vp = np.linalg.svd(Up, full_matrices=False)
                                    lam_k = sv * sv
                                    vt_k = Vp @ alpha
                                    h_share[p_idx] = float(np.sum(lam_k * vt_k * vt_k)) / v_norm2
                                    w_r = Wp.T @ r_ord[s0i:e0i]
                                    is_u_k = lam_k >= 1.0 - 1e-6
                                    lj_k = np.clip(lam_k, 0.0, 1.0 - 1e-12)
                                    inv_cr2_k = np.where(is_u_k, 0.0, sv / np.sqrt(1.0 - lj_k))
                                    e_cr2[p_idx] = float(np.sum(inv_cr2_k * vt_k * w_r)) * _INV_LN2
                                else:
                                    Sp = Up.T @ Up
                                    Sp = 0.5 * (Sp + Sp.T)
                                    lam_p, Qp = np.linalg.eigh(Sp)
                                    vt_p = Qp.T @ alpha
                                    bg_t_p = Qp.T @ bg_all[ci]
                                    h_share[p_idx] = (
                                        float(np.sum(np.maximum(lam_p, 0.0) * vt_p * vt_p)) / v_norm2
                                    )
                                    is_u_p = lam_p >= 1.0 - 1e-6
                                    lj_p = np.clip(lam_p, 0.0, 1.0 - 1e-12)
                                    inv_cr2_p = np.where(is_u_p, 0.0, 1.0 / np.sqrt(1.0 - lj_p))
                                    e_cr2[p_idx] = float(np.sum(inv_cr2_p * vt_p * bg_t_p)) * _INV_LN2
                    else:
                        # General indefinite-weight fallback: O(P * F^2) memory, zero-weight safe.
                        M_cl = np.zeros((P, F, F), dtype=np.float64)
                        g_cl = np.zeros((P, F), dtype=np.float64)
                        if unclustered:
                            nz_bw = np.flatnonzero(bw != 0.0)
                            if nz_bw.size > 0:
                                X_nz = X_f64[nz_bw]
                                M_cl[nz_bw] = (
                                    X_nz[:, :, None] * X_nz[:, None, :]
                                ) * bw[nz_bw, None, None]
                            nz_u = np.flatnonzero(u_sc != 0.0)
                            if nz_u.size > 0:
                                g_cl[nz_u] = X_f64[nz_u] * u_sc[nz_u, None]
                            act_p = np.arange(P, dtype=np.int64)
                        else:
                            bw_ord = bw[cl_ord]
                            usc_ord = u_sc[cl_ord]
                            for p_val, s0, e0 in zip(nonempty_cl, cl_starts_ne, cl_ends_ne):
                                s0i, e0i = int(s0), int(e0)
                                Xp = X_cl_ord[s0i:e0i]
                                bwp = bw_ord[s0i:e0i]
                                uscp = usc_ord[s0i:e0i]
                                nz_b = bwp != 0.0
                                if np.any(nz_b):
                                    M_cl[int(p_val)] = (Xp[nz_b].T * bwp[nz_b][None, :]) @ Xp[nz_b]
                                nz_u = uscp != 0.0
                                if np.any(nz_u):
                                    g_cl[int(p_val)] = uscp[nz_u] @ Xp[nz_u]
                            act_p = nonempty_cl

                        H = np.sum(M_cl, axis=0)
                        H = 0.5 * (H + H.T)
                        if not np.all(np.isfinite(H)):
                            continue
                        ev_h, U_h = np.linalg.eigh(H)
                        d_max = float(np.max(ev_h))
                        if not (math.isfinite(d_max) and d_max > 1e-30):
                            continue
                        tol_r = 1e-12 * d_max
                        pos = ev_h > tol_r
                        inv_sq = np.where(pos, 1.0 / np.sqrt(np.maximum(ev_h, 1e-30)), 0.0)
                        B_half = (U_h * inv_sq[None, :]) @ U_h.T
                        v_w = B_half @ c_vec
                        v_norm2 = float(np.dot(v_w, v_w))
                        if not (math.isfinite(v_norm2) and v_norm2 > 1e-30):
                            continue

                        if act_p.size > 0:
                            S_all = B_half @ M_cl[act_p] @ B_half
                            S_all = 0.5 * (S_all + S_all.swapaxes(-1, -2))
                            lam_all, Q_all = np.linalg.eigh(S_all)
                            vt = np.einsum("pij,i->pj", Q_all, v_w)
                            bg_all = g_cl[act_p] @ B_half
                            bg_t = np.einsum("pij,pi->pj", Q_all, bg_all)
                            h_share[act_p] = np.sum(np.maximum(lam_all, 0.0) * vt * vt, axis=1) / v_norm2
                            e_fit[act_p] = (bg_all @ v_w) * _INV_LN2
                            is_u = lam_all >= 1.0 - 1e-6
                            lj = np.clip(lam_all, 0.0, 1.0 - 1e-12)
                            inv_s = np.where(is_u, 0.0, 1.0 / np.sqrt(1.0 - lj))
                            e_cr2[act_p] = np.sum(inv_s * vt * bg_t, axis=1) * _INV_LN2

                    hs_tot = float(np.sum(h_share))
                    if hs_tot > 1e-12:
                        h_share /= hs_tot
                    e_fit -= float(np.sum(e_fit)) * h_share
                    orth_soa[:, g] = h_share * float(lfc_log2[g]) + e_fit
                    vm_g = max(float(se_model[g]) ** 2, 1e-18)
                    prec_soa[:, g] = h_share / vm_g
                    e_cr2_soa[:, g] = e_cr2

    w_tot = np.sum(prec_soa, axis=0)
    h_sh_all = np.where(
        (w_tot[None, :] > 0.0) & (prec_soa > 0.0),
        prec_soa / np.where(w_tot[None, :] > 0.0, w_tot[None, :], 1.0),
        0.0,
    )
    beta_d = np.where(h_sh_all > 1e-12, orth_soa / np.where(h_sh_all > 1e-12, h_sh_all, 1.0), np.nan)
    ev = DonorEvidence(
        donor_ids=tuple(str(d) for d in donor_ids),
        orth_scores=orth_soa,
        feature_ids=tuple(str(f) for f in gene_ids),
        n_obs=np.asarray(n_obs_donor, dtype=np.int64),
        beta_d=beta_d,
        precision_d=prec_soa,
        design_type="cr2",
        modality="singlecell_streaming_pseudobulk",
    )
    return ev, prec_soa, e_cr2_soa


# =============================================================================
# 1. Single-Pass Exact Streaming Pseudobulk + Burst SS Engine
# =============================================================================


def run_streaming_pseudobulk_cr2(
    stream: ChunkedCSRStream,
    contrast: np.ndarray | None = None,
    *,
    mode: str = "de",
    donor_key: str = "donor_ids",
    design_key: str = "X",
    groups_key: str | None = None,
    cell_type_key: str | None = None,
    size_factors_key: str | None = None,
    guide_key: str = "guide_ids",
    target_mask_key: str = "target_mask",
    control_mask_key: str = "control_mask",
    min_cells: int = 1,
    norm_method: str = "unbiased",
    c_huber: float = 1.8,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    use_sample_weights: bool = True,
    eb_mode: str = "auto",
    eb_small_n_threshold: float = 30.0,
    allow_underdispersion: bool = False,
    max_iter: int = 50,
    tol: float = 1e-6,
    fast_moments: bool = True,
    n_threads: int = 0,
    use_native: bool = True,
    compute_spa: bool = True,
    compute_el_spa: bool = True,
    compute_exact: bool | str = True,
    max_flips: int = 131072,
    seed: int = 0,
    gene_ids: Sequence[str] | None = None,
    perturb_kwargs: Mapping[str, Any] | None = None,
    **run_de_kwargs: Any,
) -> dict[str, Any]:
    """Single-pass ``O(nnz)`` exact streaming pseudobulk + within-unit burst SS CR2 engine.

    Streams chunks ONCE at ``O(G * K_unit + chunk_nnz)`` peak RAM:
      - Accumulates exact ``(G, K_unit)`` UMI sums ``Y_pb``, exact within-unit sum-of-squares
        ``S2_pb`` (for Huber-White burst diagnostics), exact cell counts ``n_cells_unit``,
        exact library totals ``lib_unit``, and unit-level design/covariates ``X_unit``.
      - Dispatches directly to ``run_de`` (when ``mode='de'``) or ``run_perturb_v4_cr2``
        (when ``mode='perturb'``), guaranteeing ``< 1e-13`` parity with in-memory aggregation
        across arbitrary chunk sizes.
    """
    if mode not in ("de", "perturb"):
        raise ValueError(f"mode must be 'de' or 'perturb', got {mode!r}.")
    if not isinstance(stream, ChunkedCSRStream):
        raise TypeError(f"stream must be a ChunkedCSRStream, got {type(stream).__name__}.")
    if isinstance(min_cells, (bool, np.bool_)) or int(min_cells) < 1:
        raise ValueError(f"min_cells must be an integer >= 1, got {min_cells!r}.")
    min_cells_i = int(min_cells)

    G = stream.n_genes
    feat_ids = (
        tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
        if gene_ids is not None
        else stream.gene_ids
    )
    if len(feat_ids) != G:
        raise ValueError(f"gene_ids length ({len(feat_ids)}) must match G={G}.")

    lib = _load_streaming_sparse_lib() if use_native else None
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    # Dynamic unit-slot accumulators growing geometrically in K_unit
    cap = 16
    Y_buf = np.zeros((G, cap), dtype=np.float64)
    S2_buf = np.zeros((G, cap), dtype=np.float64)
    n_cells_buf = np.zeros(cap, dtype=np.int64)
    lib_buf = np.zeros(cap, dtype=np.float64)
    log_sf_buf = np.full(cap, -np.inf, dtype=np.float64)

    X_sum_buf: np.ndarray | None = None
    X_min_buf: np.ndarray | None = None
    X_max_buf: np.ndarray | None = None
    F_des: int | None = None
    has_sf_meta = False

    key_to_slot: dict[Any, int] = {}
    slot_meta: list[dict[str, Any]] = []
    grp_counts_per_slot: list[dict[Any, int]] = []

    valid_rows = np.ones(G, dtype=bool)
    n_cells_streamed = 0
    n_chunks = 0
    peak_chunk_bytes = 0

    def _ensure_cap(needed: int) -> None:
        nonlocal cap, Y_buf, S2_buf, n_cells_buf, lib_buf, log_sf_buf, X_sum_buf, X_min_buf, X_max_buf
        if needed <= cap:
            return
        new_cap = max(cap * 2, needed)
        Y_new = np.zeros((G, new_cap), dtype=np.float64)
        Y_new[:, :cap] = Y_buf
        Y_buf = Y_new
        S2_new = np.zeros((G, new_cap), dtype=np.float64)
        S2_new[:, :cap] = S2_buf
        S2_buf = S2_new
        nc_new = np.zeros(new_cap, dtype=np.int64)
        nc_new[:cap] = n_cells_buf
        n_cells_buf = nc_new
        lb_new = np.zeros(new_cap, dtype=np.float64)
        lb_new[:cap] = lib_buf
        lib_buf = lb_new
        lsf_new = np.full(new_cap, -np.inf, dtype=np.float64)
        lsf_new[:cap] = log_sf_buf
        log_sf_buf = lsf_new
        if X_sum_buf is not None:
            xs_new = np.zeros((new_cap, X_sum_buf.shape[1]), dtype=np.float64)
            xs_new[:cap] = X_sum_buf
            X_sum_buf = xs_new
        if X_min_buf is not None:
            xmn_new = np.full((new_cap, X_min_buf.shape[1]), np.inf, dtype=np.float64)
            xmn_new[:cap] = X_min_buf
            X_min_buf = xmn_new
        if X_max_buf is not None:
            xmx_new = np.full((new_cap, X_max_buf.shape[1]), -np.inf, dtype=np.float64)
            xmx_new[:cap] = X_max_buf
            X_max_buf = xmx_new
        cap = new_cap

    def _accum_csr_into_slots(
        ch_csr: _SimpleCSR, cell_slots: np.ndarray
    ) -> None:
        """Accumulate chunk CSR counts and squared counts into global unit slots."""
        if ch_csr.data.size == 0:
            return
        valid_cell = cell_slots >= 0
        if not np.any(valid_cell):
            return
        uniq_slots, local_gid = np.unique(cell_slots[valid_cell], return_inverse=True)
        n_loc = int(uniq_slots.size)
        cell_loc = np.full(int(ch_csr.shape[1]), -1, dtype=np.int32)
        cell_loc[valid_cell] = local_gid.astype(np.int32)

        # Ensure unique column indices per row before squaring counts for exact S2_pb
        csr_use = ch_csr
        if _has_duplicate_row_cols(csr_use):
            csr_use = csr_use.copy()
            csr_use.sum_duplicates()

        if lib is not None:
            indptr, indices, data = _csr_c_buffers(csr_use)
            data_sq = np.ascontiguousarray(data * data, dtype=np.float64)
            tmp_y = np.zeros((G, n_loc), dtype=np.float64)
            tmp_s2 = np.zeros((G, n_loc), dtype=np.float64)
            rc1 = lib.quickmaffs_pseudobulk_csr_f64(
                indptr.ctypes.data_as(c_i64_p),
                indices.ctypes.data_as(c_i32_p),
                data.ctypes.data_as(c_f64_p),
                G,
                int(csr_use.shape[1]),
                cell_loc.ctypes.data_as(c_i32_p),
                n_loc,
                tmp_y.ctypes.data_as(c_f64_p),
            )
            rc2 = lib.quickmaffs_pseudobulk_csr_f64(
                indptr.ctypes.data_as(c_i64_p),
                indices.ctypes.data_as(c_i32_p),
                data_sq.ctypes.data_as(c_f64_p),
                G,
                int(csr_use.shape[1]),
                cell_loc.ctypes.data_as(c_i32_p),
                n_loc,
                tmp_s2.ctypes.data_as(c_f64_p),
            )
            if rc1 != 0 or rc2 != 0:
                raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status ({rc1}, {rc2}).")
            Y_buf[:, uniq_slots] += tmp_y
            S2_buf[:, uniq_slots] += tmp_s2
        else:
            Y_buf[:, uniq_slots] += _csr_aggregate_cols(csr_use, cell_loc, n_loc)
            csr_sq = _SimpleCSR(
                np.ascontiguousarray(csr_use.data * csr_use.data, dtype=np.float64),
                csr_use.indices,
                csr_use.indptr,
                csr_use.shape,
            )
            S2_buf[:, uniq_slots] += _csr_aggregate_cols(csr_sq, cell_loc, n_loc)

    # ------------------------------------------------------------------
    # Single O(nnz) Streaming Pass
    # ------------------------------------------------------------------
    for ch_csr, ch_meta in stream:
        n_chunks += 1
        n_c = int(ch_csr.shape[1])
        n_cells_streamed += n_c
        peak_chunk_bytes = max(peak_chunk_bytes, _estimate_chunk_bytes(ch_csr, ch_meta))
        if n_c == 0:
            continue

        if mode == "de":
            valid_rows &= _valid_csr_rows(ch_csr)
            _, cell_libs = _chunk_cell_log_lib(ch_csr)
            donors_c = _get_meta_field(ch_meta, donor_key, aliases=("clusters", "donor"))
            assert donors_c is not None
            X_c = _get_meta_field(ch_meta, design_key, aliases=("X_chunk", "design"))
            assert X_c is not None
            X_c = np.asarray(X_c, dtype=np.float64)
            if X_c.ndim == 1:
                X_c = X_c.reshape(-1, 1)
            if X_c.shape[0] != n_c:
                raise ValueError(f"Chunk X shape {X_c.shape} does not match chunk N_c={n_c}.")
            if F_des is None:
                F_des = int(X_c.shape[1])
                X_sum_buf = np.zeros((cap, F_des), dtype=np.float64)
                X_min_buf = np.full((cap, F_des), np.inf, dtype=np.float64)
                X_max_buf = np.full((cap, F_des), -np.inf, dtype=np.float64)
            elif int(X_c.shape[1]) != F_des:
                raise ValueError(f"Inconsistent design columns across chunks: {X_c.shape[1]} vs {F_des}.")

            ctypes_c = (
                _get_meta_field(ch_meta, cell_type_key, required=True)
                if cell_type_key is not None
                else None
            )
            grps_c = (
                _get_meta_field(ch_meta, groups_key, required=True)
                if groups_key is not None
                else None
            )
            sf_c = (
                _get_meta_field(ch_meta, size_factors_key, required=True)
                if size_factors_key is not None
                else None
            )
            if sf_c is not None:
                sf_c = np.asarray(sf_c, dtype=np.float64).reshape(-1)
                if not np.all(np.isfinite(sf_c)) or np.any(sf_c <= 0.0):
                    raise ValueError("Chunk size_factors must be finite and strictly positive.")
                has_sf_meta = True

            # Vectorized O(U_chunk) unit-slot assignment (safe for mixed-type object IDs)
            if donors_c.ndim != 1 or donors_c.shape[0] != n_c:
                raise ValueError(f"Chunk {donor_key!r} shape {donors_c.shape} must match (N_c={n_c},).")
            uniq_d_c, inv_d_c = _unique_ids_with_inverse(donors_c)
            for d_val in uniq_d_c:
                if missing_id(d_val):
                    raise ValueError(f"{donor_key} must not contain missing identifiers.")
            if ctypes_c is not None:
                if ctypes_c.ndim != 1 or ctypes_c.shape[0] != n_c:
                    raise ValueError(f"Chunk {cell_type_key!r} shape {ctypes_c.shape} must match (N_c={n_c},).")
                uniq_ct_c, inv_ct_c = _unique_ids_with_inverse(ctypes_c)
                for ct_val in uniq_ct_c:
                    if missing_id(ct_val):
                        raise ValueError(f"{cell_type_key} must not contain missing identifiers.")
                n_ct_c = len(uniq_ct_c)
                pair_codes = inv_d_c * n_ct_c + inv_ct_c
                uniq_p_c, inv_p_c = np.unique(pair_codes, return_inverse=True)
                slot_lut_c = np.empty(uniq_p_c.size, dtype=np.int64)
                for j in range(uniq_p_c.size):
                    p_val = int(uniq_p_c[j])
                    di, cti = p_val // n_ct_c, p_val % n_ct_c
                    d_val = uniq_d_c[di]
                    ct_val = uniq_ct_c[cti]
                    ukey = (id_key(d_val), id_key(ct_val))
                    slot = key_to_slot.get(ukey)
                    if slot is None:
                        slot = len(slot_meta)
                        _ensure_cap(slot + 1)
                        key_to_slot[ukey] = slot
                        slot_meta.append({"key": ukey, "donor": d_val, "cell_type": ct_val})
                        grp_counts_per_slot.append({})
                    slot_lut_c[j] = slot
                cell_slots = slot_lut_c[inv_p_c]
            else:
                slot_lut_c = np.empty(len(uniq_d_c), dtype=np.int64)
                for j, d_val in enumerate(uniq_d_c):
                    ukey = (id_key(d_val),)
                    slot = key_to_slot.get(ukey)
                    if slot is None:
                        slot = len(slot_meta)
                        _ensure_cap(slot + 1)
                        key_to_slot[ukey] = slot
                        slot_meta.append({"key": ukey, "donor": d_val, "cell_type": None})
                        grp_counts_per_slot.append({})
                    slot_lut_c[j] = slot
                cell_slots = slot_lut_c[inv_d_c]

            if grps_c is not None:
                if grps_c.ndim != 1 or grps_c.shape[0] != n_c:
                    raise ValueError(f"Chunk {groups_key!r} shape {grps_c.shape} must match (N_c={n_c},).")
                uniq_g_c, inv_g_c = _unique_ids_with_inverse(grps_c)
                for gv in uniq_g_c:
                    if missing_id(gv):
                        raise ValueError(f"{groups_key} must not contain missing identifiers.")
                n_g_c = len(uniq_g_c)
                sg_codes = cell_slots * n_g_c + inv_g_c
                uniq_sg, cnt_sg = np.unique(sg_codes, return_counts=True)
                for code_v, cnt_v in zip(uniq_sg, cnt_sg):
                    sl_i = int(code_v // n_g_c)
                    gi_i = int(code_v % n_g_c)
                    gv = uniq_g_c[gi_i]
                    gc = grp_counts_per_slot[sl_i]
                    gc[gv] = gc.get(gv, 0) + int(cnt_v)

            _accum_csr_into_slots(ch_csr, cell_slots)
            uniq_sl_c, inv_sl_c, cnt_sl_c = np.unique(cell_slots, return_inverse=True, return_counts=True)
            n_cells_buf[uniq_sl_c] += cnt_sl_c
            lib_buf[uniq_sl_c] += np.bincount(inv_sl_c, weights=cell_libs, minlength=uniq_sl_c.size)
            assert X_sum_buf is not None and X_min_buf is not None and X_max_buf is not None
            for col_f in range(F_des):
                xc_f = X_c[:, col_f]
                X_sum_buf[uniq_sl_c, col_f] += np.bincount(
                    inv_sl_c, weights=xc_f, minlength=uniq_sl_c.size
                )
                np.minimum.at(X_min_buf[:, col_f], cell_slots, xc_f)
                np.maximum.at(X_max_buf[:, col_f], cell_slots, xc_f)
            if sf_c is not None:
                log_sfc = np.log(sf_c)
                for j_sl, sl in enumerate(uniq_sl_c):
                    sm = inv_sl_c == j_sl
                    lse = float(np.logaddexp.reduce(log_sfc[sm]))
                    log_sf_buf[sl] = lse if not math.isfinite(log_sf_buf[sl]) else float(np.logaddexp(log_sf_buf[sl], lse))
        else:
            # mode == "perturb" (validate only included target/control cells!)
            guides_c = _get_meta_field(ch_meta, guide_key, aliases=("guide",))
            tmask_c = _get_meta_field(ch_meta, target_mask_key)
            cmask_c = _get_meta_field(ch_meta, control_mask_key)
            assert guides_c is not None and tmask_c is not None and cmask_c is not None
            tmask_b = np.asarray(tmask_c, dtype=bool).reshape(-1)
            cmask_b = np.asarray(cmask_c, dtype=bool).reshape(-1)
            if np.any(tmask_b & cmask_b):
                raise ValueError("target_mask and control_mask must be disjoint.")
            donors_c = _get_meta_field(ch_meta, donor_key, aliases=("clusters", "donor"), required=False)

            keep_c = tmask_b | cmask_b
            valid_rows &= _valid_csr_rows_masked(ch_csr, keep_c)
            _, cell_libs = _chunk_cell_log_lib(ch_csr)
            cell_slots = np.full(n_c, -1, dtype=np.int64)
            if np.any(keep_c):
                k_idx = np.flatnonzero(keep_c)
                gk_sub = guides_c[k_idx]
                tk_sub = tmask_b[k_idx]
                uniq_g_c, inv_g_c = _unique_ids_with_inverse(gk_sub)
                for g_val in uniq_g_c:
                    if missing_id(g_val):
                        raise ValueError(f"{guide_key} must not contain missing identifiers.")
                if donors_c is not None:
                    dk_sub = donors_c[k_idx]
                    uniq_d_c, inv_d_c = _unique_ids_with_inverse(dk_sub)
                    for d_val in uniq_d_c:
                        if missing_id(d_val):
                            raise ValueError(f"{donor_key} must not contain missing identifiers.")
                    n_d_c = len(uniq_d_c)
                    p_codes = inv_g_c * n_d_c + inv_d_c
                    uniq_p, inv_p = np.unique(p_codes, return_inverse=True)
                    slot_lut = np.empty(uniq_p.size, dtype=np.int64)
                    for j in range(uniq_p.size):
                        pv = int(uniq_p[j])
                        gi_i, di_i = pv // n_d_c, pv % n_d_c
                        g_val = uniq_g_c[gi_i]
                        d_val = uniq_d_c[di_i]
                        jm = inv_p == j
                        t_any = bool(np.any(tk_sub[jm]))
                        c_any = bool(np.any(~tk_sub[jm]))
                        if t_any and c_any:
                            raise ValueError(f"Guide {g_val!r} appears in both target_mask and control_mask.")
                        ukey = (id_key(g_val), id_key(d_val))
                        slot = key_to_slot.get(ukey)
                        if slot is None:
                            slot = len(slot_meta)
                            _ensure_cap(slot + 1)
                            key_to_slot[ukey] = slot
                            slot_meta.append(
                                {
                                    "key": ukey,
                                    "guide": g_val,
                                    "donor": d_val,
                                    "is_target": t_any,
                                    "is_control": c_any,
                                }
                            )
                        elif slot_meta[slot]["is_target"] != t_any:
                            raise ValueError(f"Guide {g_val!r} appears in both target_mask and control_mask.")
                        slot_lut[j] = slot
                    cell_slots[k_idx] = slot_lut[inv_p]
                else:
                    slot_lut = np.empty(len(uniq_g_c), dtype=np.int64)
                    for j, g_val in enumerate(uniq_g_c):
                        jm = inv_g_c == j
                        t_any = bool(np.any(tk_sub[jm]))
                        c_any = bool(np.any(~tk_sub[jm]))
                        if t_any and c_any:
                            raise ValueError(f"Guide {g_val!r} appears in both target_mask and control_mask.")
                        ukey = (id_key(g_val),)
                        slot = key_to_slot.get(ukey)
                        if slot is None:
                            slot = len(slot_meta)
                            _ensure_cap(slot + 1)
                            key_to_slot[ukey] = slot
                            slot_meta.append(
                                {
                                    "key": ukey,
                                    "guide": g_val,
                                    "donor": None,
                                    "is_target": t_any,
                                    "is_control": c_any,
                                }
                            )
                        elif slot_meta[slot]["is_target"] != t_any:
                            raise ValueError(f"Guide {g_val!r} appears in both target_mask and control_mask.")
                        slot_lut[j] = slot
                    cell_slots[k_idx] = slot_lut[inv_g_c]

                _accum_csr_into_slots(ch_csr, cell_slots)
                uniq_sl_c, inv_sl_c, cnt_sl_c = np.unique(
                    cell_slots[k_idx], return_inverse=True, return_counts=True
                )
                n_cells_buf[uniq_sl_c] += cnt_sl_c
                lib_buf[uniq_sl_c] += np.bincount(
                    inv_sl_c, weights=cell_libs[k_idx], minlength=uniq_sl_c.size
                )

    n_seen = len(slot_meta)
    if n_seen == 0:
        raise ValueError("ChunkedCSRStream yielded zero cells/units.")

    # Canonical deterministic unit ordering matching `aggregate_pseudobulk`
    ordered_slots = [
        idx
        for idx in sorted(range(n_seen), key=lambda i: slot_meta[i]["key"])
        if int(n_cells_buf[idx]) >= min_cells_i
    ]
    K_unit = len(ordered_slots)
    if K_unit < 2:
        raise ValueError(
            f"Fewer than 2 pseudobulk units survived min_cells={min_cells_i} (got {K_unit})."
        )

    ord_idx = np.asarray(ordered_slots, dtype=np.int64)
    Y_pb = np.ascontiguousarray(Y_buf[:, ord_idx], dtype=np.float64)
    S2_pb = np.ascontiguousarray(S2_buf[:, ord_idx], dtype=np.float64)
    n_cells_unit = np.ascontiguousarray(n_cells_buf[ord_idx], dtype=np.int64)
    lib_unit = np.ascontiguousarray(lib_buf[ord_idx], dtype=np.float64)
    Y_pb[~valid_rows, :] = np.nan

    # Huber-White within-unit burst diagnostics
    nc_f = n_cells_unit.astype(np.float64)[None, :]
    mean_cell_pb = Y_pb / np.maximum(nc_f, 1.0)
    var_cell_pb = np.where(
        np.isfinite(Y_pb),
        np.maximum(S2_pb - (Y_pb * Y_pb) / np.maximum(nc_f, 1.0), 0.0) / np.maximum(nc_f - 1.0, 1.0),
        np.nan,
    )
    burst_fano_pb = var_cell_pb / np.maximum(mean_cell_pb, 1e-12)

    if mode == "perturb":
        from .plugins.perturb import run_perturb_v4_cr2

        guide_unit = np.asarray([slot_meta[i]["guide"] for i in ordered_slots])
        has_donors = slot_meta[ordered_slots[0]]["donor"] is not None
        donor_unit = (
            np.asarray([slot_meta[i]["donor"] for i in ordered_slots]) if has_donors else None
        )
        t_unit = np.asarray([slot_meta[i]["is_target"] for i in ordered_slots], dtype=bool)
        c_unit = np.asarray([slot_meta[i]["is_control"] for i in ordered_slots], dtype=bool)

        pkw = dict(perturb_kwargs) if perturb_kwargs is not None else {}
        pkw.setdefault("mode", "auto")
        pkw.setdefault("c_huber", c_huber)
        pkw.setdefault("gamma_scale", gamma_scale)
        pkw.setdefault("norm_method", norm_method)
        pkw.setdefault("eb_mode", "upward_safe" if eb_mode in ("matrix_eb", "auto") else eb_mode)
        pkw.setdefault("eb_small_n_threshold", eb_small_n_threshold)
        pkw.setdefault("allow_underdispersion", allow_underdispersion)
        pkw.setdefault("n_threads", n_threads)
        pkw.setdefault("seed", seed)
        pkw.setdefault("compute_exact_perm", compute_exact)
        pkw.setdefault("max_perms", max_flips)

        res_p = run_perturb_v4_cr2(
            Y_pb,
            guide_ids=guide_unit,
            target_mask=t_unit,
            control_mask=c_unit,
            donor_ids=donor_unit,
            gene_ids=feat_ids,
            **pkw,
        )
        res_p["streaming_mode"] = "pseudobulk_perturb"
        res_p["Y_pb"] = Y_pb
        res_p["S2_pb"] = S2_pb
        res_p["var_cell_pb"] = var_cell_pb
        res_p["burst_fano_pb"] = burst_fano_pb
        res_p["n_cells_unit"] = n_cells_unit
        res_p["lib_unit"] = lib_unit
        res_p["n_cells_streamed"] = int(n_cells_streamed)
        res_p["n_chunks"] = int(n_chunks)
        res_p["peak_chunk_bytes"] = int(peak_chunk_bytes)
        return res_p

    # mode == "de"
    if contrast is None:
        raise ValueError("contrast must be provided when mode='de'.")
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    assert X_sum_buf is not None and X_min_buf is not None and X_max_buf is not None and F_des is not None
    if c_arr.shape != (F_des,):
        raise ValueError(f"contrast shape {c_arr.shape} must match F={F_des}.")

    X_unit = np.ascontiguousarray(X_sum_buf[ord_idx] / n_cells_unit[:, None], dtype=np.float64)
    X_min_unit = np.ascontiguousarray(X_min_buf[ord_idx], dtype=np.float64)
    X_max_unit = np.ascontiguousarray(X_max_buf[ord_idx], dtype=np.float64)
    raw_donors_unit = [slot_meta[i]["donor"] for i in ordered_slots]
    if cell_type_key is not None:
        cell_types_unit = np.asarray([slot_meta[i]["cell_type"] for i in ordered_slots])
        uniq_d, inv_d = factor_ids(raw_donors_unit, "donor_ids")
        donor_labels = _unique_str_labels(uniq_d)
        unit_labels = tuple(f"{donor_labels[int(inv_d[k])]}__{slot_meta[ordered_slots[k]]['cell_type']}" for k in range(len(ordered_slots)))
        clusters_de: list[Any] | None = raw_donors_unit
        n_obs_donor = np.bincount(inv_d, weights=n_cells_unit, minlength=len(uniq_d)).astype(np.int64)
    else:
        cell_types_unit = None
        unit_labels = _unique_str_labels(raw_donors_unit)
        clusters_de = None
        donor_labels = unit_labels
        n_obs_donor = n_cells_unit.copy()

    groups_unit: np.ndarray | None = None
    if groups_key is not None:
        maj_vals = []
        for sl in ordered_slots:
            gc = grp_counts_per_slot[sl]
            best_g = max(sorted(gc.keys(), key=id_key), key=lambda k: gc[k])
            maj_vals.append(best_g)
        groups_unit = np.asarray(maj_vals)

    sf_unit: np.ndarray | None = None
    if has_sf_meta:
        log_pb = log_sf_buf[ord_idx]
        low = float(np.max(log_pb)) - math.log(float(np.finfo(float).max))
        high = float(np.min(log_pb)) - math.log(float(np.nextafter(0.0, 1.0)))
        sf_unit = np.exp(log_pb - float(np.clip(np.mean(log_pb), low, high)))

    res = run_de(
        counts=Y_pb,
        X=X_unit,
        contrast=c_arr,
        groups=groups_unit,
        clusters=clusters_de,
        norm_method=norm_method,
        c_huber=c_huber,
        gamma_scale=gamma_scale,
        mu_scale_shift=mu_scale_shift,
        lfc_threshold=lfc_threshold,
        use_sample_weights=use_sample_weights,
        max_iter=max_iter,
        tol=tol,
        eb_small_n_threshold=eb_small_n_threshold,
        n_threads=n_threads,
        fast_moments=fast_moments,
        size_factors=sf_unit,
        eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion,
        **run_de_kwargs,
    )

    use_native_moments = bool(use_native) and str(run_de_kwargs.get("backend", "native")).lower() != "python"
    explicit_off_pb = run_de_kwargs.get("log_offset")
    meta_pb_res = res.get("_receipt_meta") if isinstance(res.get("_receipt_meta"), Mapping) else {}
    if explicit_off_pb is not None:
        log_sf_pb = np.array(explicit_off_pb, dtype=np.float64, copy=True)
        if log_sf_pb.ndim == 1:
            log_sf_pb = log_sf_pb.reshape(-1)
    elif meta_pb_res.get("log_offset") is not None:
        log_sf_pb = np.array(meta_pb_res["log_offset"], dtype=np.float64, copy=True).reshape(-1)
    else:
        log_sf_pb = np.log(np.asarray(res["size_factors"], dtype=np.float64))
        log_sf_pb = log_sf_pb - float(np.mean(log_sf_pb))

    # Respect PCA-BE surrogate columns if run_de augmented X and contrast
    X_fit_pb = np.asarray(meta_pb_res.get("X", X_unit), dtype=np.float64)
    c_fit_pb = np.asarray(meta_pb_res.get("contrast", c_arr), dtype=np.float64).reshape(-1)
    has_pca_aug = int(X_fit_pb.shape[1]) != int(X_unit.shape[1])

    testable = np.asarray(res["fit"]["testable"], dtype=bool)
    p_comp_pb = np.asarray(res["p_comp"], dtype=np.float64)
    invalid_pb = ~np.isfinite(p_comp_pb)
    P_donors = int(len(donor_labels))
    if clusters_de is not None:
        _, cl_inv_pb = factor_ids(clusters_de, "clusters")
        cl_inv_pb = cl_inv_pb.astype(np.int64, copy=False)
    else:
        cl_inv_pb = np.arange(K_unit, dtype=np.int64)

    # Mirror fit_huber_nb_glm whole-panel exact-copy reduction across CR2 AND permutation scores
    fit_pb_raw = res["fit"]
    keep_cp_raw = fit_pb_raw.get("_copy_keep")
    if keep_cp_raw is not None:
        keep_cp = np.asarray(keep_cp_raw, dtype=np.int64).reshape(-1)
        Y_ev = np.ascontiguousarray(Y_pb[:, keep_cp])
        X_ev = np.ascontiguousarray(X_fit_pb[keep_cp])
        log_sf_ev = np.ascontiguousarray(log_sf_pb[..., keep_cp])
        clusters_ev: list[Any] | None = None if clusters_de is None else [clusters_de[int(i)] for i in keep_cp]
        groups_ev = None if groups_unit is None else np.asarray(groups_unit)[keep_cp]
        cl_inv_ev = np.ascontiguousarray(cl_inv_pb[keep_cp])
        X_min_ev = None if has_pca_aug else np.ascontiguousarray(X_min_unit[keep_cp])
        X_max_ev = None if has_pca_aug else np.ascontiguousarray(X_max_unit[keep_cp])
        fit_ev = dict(fit_pb_raw)
        fit_ev.pop("_copy_keep", None)
        if fit_ev.get("sample_weights") is not None:
            fit_ev["sample_weights"] = np.ascontiguousarray(np.asarray(fit_ev["sample_weights"], dtype=np.float64)[keep_cp])
        if fit_ev.get("cluster_weights") is not None:
            fit_ev["cluster_weights"] = np.ascontiguousarray(np.asarray(fit_ev["cluster_weights"], dtype=np.float64)[keep_cp])
        if fit_ev.get("groups_effective") is not None:
            fit_ev["groups_effective"] = np.ascontiguousarray(np.asarray(fit_ev["groups_effective"])[keep_cp])
    else:
        Y_ev = Y_pb
        X_ev = X_fit_pb
        log_sf_ev = log_sf_pb
        clusters_ev = clusters_de
        groups_ev = groups_unit
        cl_inv_ev = cl_inv_pb
        X_min_ev = None if has_pca_aug else X_min_unit
        X_max_ev = None if has_pca_aug else X_max_unit
        fit_ev = fit_pb_raw

    c_huber_eff_pb = float(fit_ev.get("c_huber_effective", c_huber))
    evidence_cr2, prec_soa, e_cr2_soa = _build_pseudobulk_donor_evidence(
        Y_ev,
        X_ev,
        log_sf_ev,
        c_fit_pb,
        fit_ev,
        donor_labels,
        feat_ids,
        n_obs_donor,
        clusters_pb=clusters_ev,
        groups_pb=groups_ev,
        c_huber=c_huber_eff_pb,
        use_native=use_native_moments,
    )

    # Check per-gene exact-copy reductions (native & Python) when duplicate (cluster, X, group, sw) rows exist
    per_gene_keeps: dict[int, np.ndarray] = {}
    if (
        clusters_ev is not None
        and fit_ev.get("cluster_weights") is None
        and (fit_ev.get("_copy_reduced_per_gene") or fit_ev.get("matrix_eb_info") is None)
    ):
        from ._nb_copies import _classes, _selection

        U_ev = int(X_ev.shape[0])
        sw_ev_arr = np.asarray(fit_ev.get("sample_weights", np.ones(U_ev, dtype=np.float64)), dtype=np.float64).reshape(U_ev)
        phi_ev_arr = np.asarray(fit_ev["phi_group"], dtype=np.float64)
        ge_ev_raw = fit_ev.get("groups_effective") if fit_ev.get("groups_effective") is not None else groups_ev
        if ge_ev_raw is not None and phi_ev_arr.shape[1] > 1:
            _, ge_ev_inv = factor_ids(ge_ev_raw, "groups")
            ge_ev_inv = np.clip(ge_ev_inv.astype(np.int64, copy=False), 0, phi_ev_arr.shape[1] - 1)
        else:
            ge_ev_inv = np.zeros(U_ev, dtype=np.int64)
        des_ids_ev = _classes((cl_inv_ev, X_ev, ge_ev_inv, sw_ev_arr))
        if int(np.gcd.reduce(np.bincount(des_ids_ev))) > 1:
            orth_mut = evidence_cr2.orth_scores.copy()
            beta_d_mut = None if evidence_cr2.beta_d is None else evidence_cr2.beta_d.copy()
            for g_i in np.flatnonzero(testable):
                gi = int(g_i)
                off_g_ev = log_sf_ev if log_sf_ev.ndim == 1 else log_sf_ev[gi]
                k2, _ = _selection(_classes((des_ids_ev, off_g_ev, Y_ev[gi])))
                if k2 is not None:
                    per_gene_keeps[gi] = k2
                    fit_1g_cp = {
                        "beta": np.asarray(fit_ev["beta"][gi : gi + 1], dtype=np.float64),
                        "phi_group": phi_ev_arr[gi : gi + 1],
                        "sample_weights": sw_ev_arr[k2],
                        "testable": np.array([True], dtype=bool),
                        "lfc_log2": np.asarray(fit_ev["lfc_log2"][gi : gi + 1], dtype=np.float64),
                        "se_model_log2": np.asarray(fit_ev["se_model_log2"][gi : gi + 1], dtype=np.float64),
                        "groups_effective": ge_ev_inv[k2],
                    }
                    if fit_ev.get("_origin_shift") is not None:
                        s_o, u_o, b_sh = fit_ev["_origin_shift"]
                        fit_1g_cp["_origin_shift"] = (s_o, u_o, np.asarray(b_sh[gi : gi + 1], dtype=np.float64))
                    ev1_cp, pr1_cp, ec1_cp = _build_pseudobulk_donor_evidence(
                        Y_ev[gi : gi + 1, k2],
                        X_ev[k2],
                        off_g_ev[k2],
                        c_fit_pb,
                        fit_1g_cp,
                        donor_labels,
                        (feat_ids[gi],),
                        n_obs_donor,
                        clusters_pb=[clusters_ev[int(idx)] for idx in k2],
                        groups_pb=ge_ev_inv[k2],
                        c_huber=c_huber_eff_pb,
                        use_native=use_native_moments,
                    )
                    orth_mut[:, gi] = ev1_cp.orth_scores[:, 0]
                    if beta_d_mut is not None and ev1_cp.beta_d is not None:
                        beta_d_mut[:, gi] = ev1_cp.beta_d[:, 0]
                    prec_soa[:, gi] = pr1_cp[:, 0]
                    e_cr2_soa[:, gi] = ec1_cp[:, 0]
            if per_gene_keeps:
                evidence_cr2 = DonorEvidence(
                    donor_ids=evidence_cr2.donor_ids,
                    orth_scores=orth_mut,
                    feature_ids=evidence_cr2.feature_ids,
                    n_obs=evidence_cr2.n_obs,
                    beta_d=beta_d_mut,
                    precision_d=prec_soa,
                    arm_labels=evidence_cr2.arm_labels,
                    design_type=evidence_cr2.design_type,
                    modality=evidence_cr2.modality,
                    metadata=dict(evidence_cr2.metadata),
                )

    # Classify randomization purity on the FULL unreduced units first so whole-panel copy
    # reduction can never hide within-unit design mixing on dropped duplicate units.
    rand_info = _classify_pseudobulk_randomization_design(
        X_fit_pb,
        c_fit_pb,
        cl_inv_pb,
        P_donors,
        X_min_unit=None if has_pca_aug else X_min_unit,
        X_max_unit=None if has_pca_aug else X_max_unit,
    )
    r_kind = str(rand_info["kind"])
    offset_dep_pb = bool(meta_pb_res.get("offset_label_dependent", False))
    if offset_dep_pb and r_kind != "unsupported":
        r_kind = "unsupported"
        rand_info = {
            "kind": "unsupported",
            "note": (
                "Normalization offsets used design/contrast-aware Hodge gauge estimation; "
                "unconditional label-permutation exactness does not hold without re-estimating "
                "Hodge inside each permutation."
            ),
        }
    if log_sf_pb.ndim == 2:
        if log_sf_pb.shape[0] > 0 and bool(np.all(log_sf_pb == log_sf_pb[:1])):
            log_sf_1d_ro = np.array(log_sf_pb[0], dtype=np.float64, copy=True)
            log_sf_1d_ro.setflags(write=False)
            if isinstance(res.get("_receipt_meta"), dict):
                res["_receipt_meta"] = dict(res["_receipt_meta"])
                res["_receipt_meta"]["log_offset"] = log_sf_1d_ro
                res["_receipt_meta"]["log_offset_is_2d"] = False
                res["_receipt_meta"]["log_offset_2d_fp"] = None
        else:
            log_sf_2d_ro = np.array(log_sf_pb, dtype=np.float64, copy=True)
            log_sf_2d_ro.setflags(write=False)
            res["_log_offset_2d"] = log_sf_2d_ro

    if log_sf_ev.ndim == 2:
        if log_sf_ev.shape[0] > 0 and bool(np.all(log_sf_ev == log_sf_ev[:1])):
            log_sf_ev_1d: np.ndarray | None = log_sf_ev[0]
        else:
            log_sf_ev_1d = None
    else:
        log_sf_ev_1d = log_sf_ev

    if log_sf_ev_1d is not None:
        log_sf_c = log_sf_ev_1d - float(np.median(log_sf_ev_1d)) if bool(np.all(np.isfinite(log_sf_ev_1d))) else log_sf_ev_1d
        E_unit = np.exp(np.clip(log_sf_c, -50.0, 50.0))
    else:
        med_2d = np.nanmedian(log_sf_ev, axis=1, keepdims=True)
        med_2d = np.where(np.isfinite(med_2d), med_2d, 0.0)
        E_unit = np.exp(np.clip(log_sf_ev - med_2d, -50.0, 50.0))

    p_spa = np.where(invalid_pb, np.nan, 1.0)
    p_el_spa = np.where(invalid_pb, np.nan, 1.0)
    p_exact = np.full(G, np.nan, dtype=np.float64) if r_kind == "unsupported" else np.where(invalid_pb, np.nan, 1.0)
    p_mid = np.full(G, np.nan, dtype=np.float64) if r_kind == "unsupported" else np.where(invalid_pb, np.nan, 1.0)

    if r_kind == "donor_two_arm":
        donor_arm_pb = np.asarray(rand_info["donor_arm"], dtype=np.uint8)
        if clusters_ev is None:
            Y_don_pb = Y_ev
            E_don_pb = E_unit
        else:
            Y_don_pb = np.zeros((G, P_donors), dtype=np.float64)
            need_2d_e = (E_unit.ndim == 2) or bool(per_gene_keeps)
            E_don_pb = (
                np.zeros((G, P_donors), dtype=np.float64)
                if need_2d_e
                else np.zeros(P_donors, dtype=np.float64)
            )
            for p_i in range(P_donors):
                pm = cl_inv_ev == p_i
                Y_don_pb[:, p_i] = np.sum(Y_ev[:, pm], axis=1)
                if E_unit.ndim == 2:
                    E_don_pb[:, p_i] = np.sum(E_unit[:, pm], axis=1)
                elif need_2d_e:
                    E_don_pb[:, p_i] = float(np.sum(E_unit[pm]))
                else:
                    E_don_pb[p_i] = float(np.sum(E_unit[pm]))
            for gi, k2 in per_gene_keeps.items():
                off_g_k = (log_sf_ev if log_sf_ev.ndim == 1 else log_sf_ev[gi])[k2]
                off_g_c = off_g_k - float(np.median(off_g_k)) if bool(np.all(np.isfinite(off_g_k))) else off_g_k
                e_g_k = np.exp(np.clip(off_g_c, -50.0, 50.0))
                cl_k = cl_inv_ev[k2]
                for p_i in range(P_donors):
                    pm_k = cl_k == p_i
                    Y_don_pb[gi, p_i] = float(np.sum(Y_ev[gi, k2][pm_k]))
                    E_don_pb[gi, p_i] = float(np.sum(e_g_k[pm_k]))
        null_soa_pb = _arm_blind_two_arm_null_scores(
            Y_don_pb, E_don_pb, testable, c_huber_eff_pb, use_native=use_native_moments
        )
        evidence = DonorEvidence(
            donor_ids=donor_labels,
            orth_scores=null_soa_pb,
            feature_ids=feat_ids,
            n_obs=n_obs_donor,
            beta_d=evidence_cr2.beta_d,
            precision_d=prec_soa,
            arm_labels=donor_arm_pb,
            design_type="two_arm",
            modality="singlecell_streaming_pseudobulk",
            metadata={"randomization_group": "donor_two_arm", "exact_valid": True},
        )
    elif r_kind == "within_donor_paired":
        unit_arm_full = np.asarray(rand_info["unit_arm"], dtype=np.uint8)
        unit_arm_pb = unit_arm_full[keep_cp] if keep_cp_raw is not None else unit_arm_full
        Y_pair_pb = np.zeros((G, P_donors, 2), dtype=np.float64)
        need_3d_e = (E_unit.ndim == 2) or bool(per_gene_keeps)
        E_pair_pb = (
            np.zeros((G, P_donors, 2), dtype=np.float64)
            if need_3d_e
            else np.zeros((P_donors, 2), dtype=np.float64)
        )
        for p_i in range(P_donors):
            for a_i in (0, 1):
                pm = (cl_inv_ev == p_i) & (unit_arm_pb == a_i)
                if np.any(pm):
                    Y_pair_pb[:, p_i, a_i] = np.sum(Y_ev[:, pm], axis=1)
                    if E_unit.ndim == 2:
                        E_pair_pb[:, p_i, a_i] = np.sum(E_unit[:, pm], axis=1)
                    elif need_3d_e:
                        E_pair_pb[:, p_i, a_i] = float(np.sum(E_unit[pm]))
                    else:
                        E_pair_pb[p_i, a_i] = float(np.sum(E_unit[pm]))
        for gi, k2 in per_gene_keeps.items():
            off_g_k = (log_sf_ev if log_sf_ev.ndim == 1 else log_sf_ev[gi])[k2]
            off_g_c = off_g_k - float(np.median(off_g_k)) if bool(np.all(np.isfinite(off_g_k))) else off_g_k
            e_g_k = np.exp(np.clip(off_g_c, -50.0, 50.0))
            cl_k = cl_inv_ev[k2]
            arm_k = unit_arm_pb[k2]
            for p_i in range(P_donors):
                for a_i in (0, 1):
                    pm_k = (cl_k == p_i) & (arm_k == a_i)
                    Y_pair_pb[gi, p_i, a_i] = float(np.sum(Y_ev[gi, k2][pm_k])) if np.any(pm_k) else 0.0
                    E_pair_pb[gi, p_i, a_i] = float(np.sum(e_g_k[pm_k])) if np.any(pm_k) else 0.0
        pair_soa_pb = _paired_within_donor_null_scores(Y_pair_pb, E_pair_pb, testable)
        evidence = DonorEvidence(
            donor_ids=donor_labels,
            orth_scores=pair_soa_pb,
            feature_ids=feat_ids,
            n_obs=n_obs_donor,
            beta_d=pair_soa_pb,
            precision_d=prec_soa,
            arm_labels=None,
            design_type="paired",
            modality="singlecell_streaming_pseudobulk",
            metadata={"randomization_group": "within_donor_paired", "exact_valid": True},
        )
    else:
        evidence = DonorEvidence(
            donor_ids=donor_labels,
            orth_scores=evidence_cr2.orth_scores,
            feature_ids=feat_ids,
            n_obs=n_obs_donor,
            beta_d=evidence_cr2.beta_d,
            precision_d=prec_soa,
            arm_labels=None,
            design_type="cr2",
            modality="singlecell_streaming_pseudobulk",
            metadata={
                "randomization_group": "unsupported",
                "exact_valid": False,
                "randomization_note": str(rand_info.get("note", "")),
            },
        )

    skip_large_mc = False
    if np.any(testable):
        if compute_spa:
            spa_ev = evidence if r_kind == "within_donor_paired" else evidence_cr2
            spa_res = spa_signflip_cr2(spa_ev, n_threads=n_threads)
            p_spa = np.where(
                testable,
                np.clip(np.asarray(spa_res["p_spa"], dtype=np.float64), 0.0, 1.0),
                p_spa,
            )
        if compute_el_spa:
            se_c = np.asarray(res["se_comp_log2"], dtype=np.float64)
            df_c = np.asarray(res["df_eff"], dtype=np.float64)
            el_res = el_spa_cr2(
                evidence_cr2,
                precision_d=prec_soa,
                e_cr2=e_cr2_soa,
                v_post=se_c * se_c,
                df_post=df_c,
                eb_mode="none",
                n_threads=n_threads,
            )
            p_el_spa = np.where(
                testable,
                np.clip(np.asarray(el_res["p_el_spa"], dtype=np.float64), 0.0, 1.0),
                p_el_spa,
            )
        if compute_exact:
            if r_kind == "donor_two_arm":
                force_ex = isinstance(compute_exact, str) and str(compute_exact).strip().lower() == "force"
                arm_m = np.asarray(evidence.arm_labels, dtype=np.bool_)
                n1_e = int(np.sum(arm_m))
                n0_e = int(arm_m.size) - n1_e
                k_sm_e = min(n0_e, n1_e)
                n_tot_e = n0_e + n1_e
                if (not force_ex) and (n1_e != n0_e) and (k_sm_e >= 3) and (int(G) > 500):
                    comb_big = False
                    if n_tot_e <= 66 or k_sm_e <= 4:
                        comb_big = math.comb(n_tot_e, k_sm_e) > int(max_flips)
                    else:
                        rc_e = 1
                        for ci in range(1, k_sm_e + 1):
                            rc_e = (rc_e * (n_tot_e - k_sm_e + ci)) // ci
                            if rc_e > int(max_flips):
                                comb_big = True
                                break
                    if comb_big:
                        skip_large_mc = True
                        warnings.warn(
                            f"run_streaming_pseudobulk_cr2 skipped full-transcriptome studentized two-arm "
                            f"Monte Carlo permutation (G={G}, arms={n1_e} vs {n0_e}, max_flips={max_flips}) "
                            "to avoid multi-minute Python MC overhead; use p_el_spa for genome-wide exact "
                            "calibration and generate_streaming_feature_receipt() for per-gene receipts "
                            "(or pass compute_exact='force' to run MC across all genes).",
                            UserWarning,
                            stacklevel=2,
                        )
                if skip_large_mc:
                    p_exact = np.full(G, np.nan, dtype=np.float64)
                    p_mid = np.full(G, np.nan, dtype=np.float64)
                else:
                    ex_res = exact_perm_2arm_cr2(
                        evidence,
                        evidence.arm_labels,
                        max_perms=max_flips,
                        seed=seed,
                        n_threads=n_threads,
                    )
                    p_exact = np.where(
                        testable,
                        np.clip(np.asarray(ex_res["p_exact"], dtype=np.float64), 0.0, 1.0),
                        p_exact,
                    )
                    p_mid = np.where(
                        testable,
                        np.clip(np.asarray(ex_res["p_mid"], dtype=np.float64), 0.0, 1.0),
                        p_mid,
                    )
            elif r_kind == "within_donor_paired":
                ex_res = exact_signflip_cr2(evidence, max_flips=max_flips, seed=seed, n_threads=n_threads)
                p_exact = np.where(
                    testable,
                    np.clip(np.asarray(ex_res["p_exact"], dtype=np.float64), 0.0, 1.0),
                    p_exact,
                )
                p_mid = np.where(
                    testable,
                    np.clip(np.asarray(ex_res["p_mid"], dtype=np.float64), 0.0, 1.0),
                    p_mid,
                )

    res["mode_selected"] = "streaming_pseudobulk"
    res["randomization_group"] = r_kind
    res["gene_ids"] = feat_ids
    res["unit_ids"] = unit_labels
    res["donor_ids"] = donor_labels
    res["cell_types_unit"] = cell_types_unit
    res["n_cells_unit"] = n_cells_unit
    res["lib_unit"] = lib_unit
    res["Y_pb"] = Y_pb
    res["S2_pb"] = S2_pb
    res["var_cell_pb"] = var_cell_pb
    res["burst_fano_pb"] = burst_fano_pb
    res["X_unit"] = X_unit
    res["evidence"] = evidence
    res["p_spa"] = p_spa
    res["p_el_spa"] = p_el_spa
    res["p_exact"] = p_exact
    res["p_mid"] = p_mid
    res["exact_skipped"] = bool(skip_large_mc)
    res["testable"] = testable
    res["n_clusters"] = int(len(donor_labels))
    res["n_cells_streamed"] = int(n_cells_streamed)
    res["n_chunks"] = int(n_chunks)
    res["peak_chunk_bytes"] = int(peak_chunk_bytes)
    return res


# =============================================================================
# 2. Exact Multi-Pass Out-of-Core Cell-Level NB-CR2 Engine
# =============================================================================


def _encode_chunk_ids(raw: np.ndarray, mapping: Mapping[Any, int]) -> np.ndarray:
    """Map raw chunk IDs to canonical integer codes `0..M-1`."""
    n = int(raw.shape[0])
    out = np.empty(n, dtype=np.int32)
    for i in range(n):
        v = raw[i].item() if hasattr(raw[i], "item") else raw[i]
        out[i] = mapping[id_key(v)]
    return out


def _encode_chunk_ids_fast(
    raw: np.ndarray,
    mapping: Mapping[Any, int],
    *,
    is_int_contiguous: bool = False,
    int_offset: int = 0,
    int_lut: np.ndarray | None = None,
) -> np.ndarray:
    """Fast vectorized integer-ID or general-object ID encoder for streaming chunks."""
    if is_int_contiguous and int_lut is not None and raw.dtype.kind in ("i", "u"):
        return np.ascontiguousarray(int_lut[raw.astype(np.int64) - int_offset], dtype=np.int32)
    if raw.dtype == object:
        return _encode_chunk_ids(raw, mapping)
    # Vectorize via np.unique on typed chunk arrays (only O(U_chunk) Python dict lookups!)
    uniq, inv = np.unique(raw, return_inverse=True)
    lut = np.empty(uniq.size, dtype=np.int32)
    for j in range(uniq.size):
        v = uniq[j].item() if hasattr(uniq[j], "item") else uniq[j]
        lut[j] = mapping[id_key(v)]
    return np.ascontiguousarray(lut[inv], dtype=np.int32)


def run_streaming_cell_cr2(
    stream: ChunkedCSRStream,
    contrast: np.ndarray,
    *,
    donor_key: str = "donor_ids",
    design_key: str = "X",
    groups_key: str | None = None,
    size_factors_key: str | None = None,
    log_offset_key: str | None = None,
    c_huber: float = 1.8,
    norm_method: str = "libsize",
    eb_mode: str = "upward_safe",
    eb_small_n_threshold: float = 30.0,
    allow_underdispersion: bool = False,
    gamma_scale: float = 0.25,
    mu_scale_shift: float = 0.0,
    lfc_threshold: float = 0.0,
    max_iter: int = 50,
    tol: float = 1e-6,
    fast_moments: bool = True,
    disp_method: str = "huber",
    stefanski_boos: bool = True,
    compute_spa: bool = True,
    compute_el_spa: bool = True,
    compute_exact: bool | str = True,
    max_flips: int = 131072,
    seed: int = 0,
    n_threads: int = 0,
    use_native: bool = True,
    gene_ids: Sequence[str] | None = None,
    _precomputed_cluster_weights: tuple[float, np.ndarray | None] | None = None,
    _return_streaming_stats: bool = False,
    _suppress_sep_warning: bool = False,
    _sample_weights_key: str | None = None,
) -> dict[str, Any]:
    """Exact multi-pass out-of-core cell-level Huberized NB-GLM + Bell-McCaffrey CR2 engine.

    Streams cell chunks without ever allocating a full ``(G, N)`` count matrix or ``(N, F)``
    design matrix in RAM:
      - **Pass 1:** Computes exact per-cell library sizes (or streaming RLE / pool-deconvolved
        size factors), exact design Gram standardization / Mallows leverage weights, valid-gene
        and positive-cluster masks, and exact OLS initialization ``beta_0``.
      - **IRLS Passes:** Invokes native C++17 OpenMP ``quickmaffs_csr_irls_chunk_accum_f64``
        (or exact pure-NumPy fallback when ``use_native=False``) across chunks to accumulate
        exact ``(G, F, F)`` Hessians and ``(G, F)`` scores, interleaved with exact streaming
        studentized Huber dispersion (``disp_method='huber'``, default) or single-pass MoM
        dispersion (``disp_method='mom'``).
      - **CR2 Pass:** Invokes ``quickmaffs_csr_cr2_chunk_accum_f64`` across chunks once to
        accumulate exact per-``(gene, cluster)`` breads ``A_{g,p}``, score vectors ``g_{g,p}``,
        model meat, Poisson bread, and full ``(F+K)x(F+K)`` Schur-complement Stefanski-Boos
        sufficient statistics, followed by exact Bell-McCaffrey CR2, global EB moderation,
        ``DonorEvidence``, ``SPA-CR2``, ``EL-SPA-CR2``, and ``exact_signflip_cr2``.
    """
    if not isinstance(stream, ChunkedCSRStream):
        raise TypeError(f"stream must be a ChunkedCSRStream, got {type(stream).__name__}.")
    if eb_mode not in ("upward_safe", "two_sided", "matrix_eb"):
        raise ValueError(f"eb_mode must be 'upward_safe', 'two_sided', or 'matrix_eb', got {eb_mode!r}.")
    if disp_method not in ("huber", "mom"):
        raise ValueError(f"disp_method must be 'huber' or 'mom', got {disp_method!r}.")
    if not isinstance(allow_underdispersion, (bool, np.bool_)):
        raise TypeError(f"allow_underdispersion must be a bool, got {type(allow_underdispersion).__name__}.")
    allow_underdispersion = bool(allow_underdispersion)
    _validate_fit_params(c_huber=c_huber, max_iter=max_iter, n_threads=n_threads)

    nm_raw = str(norm_method).strip().lower()
    if nm_raw in ("libsize", "library_size", "tss"):
        nm = "library_size"
    elif nm_raw in ("unbiased",):
        nm = "unbiased"
    elif nm_raw in ("mor", "median_ratios"):
        nm = "mor"
    elif nm_raw == "rle":
        nm = "rle"
    else:
        raise ValueError(
            f"norm_method must be 'libsize'/'library_size', 'unbiased', 'mor', or 'rle', got {norm_method!r}."
        )

    G = stream.n_genes
    feat_ids = (
        tuple(str(x) for x in identifier_values(gene_ids, "gene_ids"))
        if gene_ids is not None
        else stream.gene_ids
    )
    if len(feat_ids) != G:
        raise ValueError(f"gene_ids length ({len(feat_ids)}) must match G={G}.")

    c_in = np.asarray(contrast, dtype=np.float64).reshape(-1)
    F = int(c_in.shape[0])
    if F < 1 or not np.all(np.isfinite(c_in)):
        raise ValueError("contrast must be a finite 1D vector of length F >= 1.")

    lib = _load_streaming_sparse_lib() if use_native else None
    backend_used = "native_cpp17" if lib is not None else "python_numpy"
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    null_f64 = c_f64_p()
    null_i32 = c_i32_p()
    null_i64 = c_i64_p()
    null_u8 = c_u8_p()

    # ------------------------------------------------------------------
    # Pass 1: Library sizes / RLE reference, design grams, valid genes, OLS init
    # ------------------------------------------------------------------
    n_passes = 1
    n_total = 0
    n_chunks = 0
    peak_chunk_bytes = 0
    valid_rows = np.ones(G, dtype=bool)
    offset_all_finite = True

    x_min = np.full(F, np.inf, dtype=np.float64)
    x_max = np.full(F, -np.inf, dtype=np.float64)
    dx_sum = np.zeros(F, dtype=np.float64)
    dxtx = np.zeros((F, F), dtype=np.float64)
    x_anchor: np.ndarray | None = None

    cl_key_to_slot: dict[Any, int] = {}
    cl_slot_labels: list[Any] = []
    cl_cap = 16
    cl_counts_buf = np.zeros(cl_cap, dtype=np.int64)
    dx_sum_cl_buf = np.zeros((cl_cap, F), dtype=np.float64)
    dxtx_cl_buf = np.zeros((cl_cap, F, F), dtype=np.float64)
    cl_has_pos_buf = np.zeros((G, cl_cap), dtype=np.uint8)

    grp_key_to_slot: dict[Any, int] = {}
    grp_slot_labels: list[Any] = []
    grp_counts_dict: dict[int, int] = {}
    cl_grp_counts_dict: dict[tuple[int, int], int] = {}

    sum_log_lib = 0.0
    has_explicit_sf = False
    has_explicit_logoff = False

    # Shifted-origin sparse OLS sufficient statistics (zero extra pass & zero cancellation on large offsets!)
    raw_rhs_dy = np.zeros((G, F), dtype=np.float64)
    raw_sum_y = np.zeros(G, dtype=np.float64)
    sum_dx_base_ols = np.zeros(F, dtype=np.float64)
    sum_base_ols = 0.0
    gene_nnz_tot = np.zeros(G, dtype=np.int64)

    # RLE reference profile accumulators
    rle_log_sum = np.zeros(G, dtype=np.float64) if nm == "rle" else None
    rle_n_pos = np.zeros(G, dtype=np.int64) if nm == "rle" else None

    # Track up to 4096 unique raw design rows (in first-occurrence order) for exact step-damping & C-04 auto-groups,
    # plus per-column discrete sets (<= 34 unique values) so C-04 also works with continuous covariates at N > 4096.
    uniq_x_set: dict[bytes, np.ndarray] | None = {}
    uniq_x_id: dict[bytes, int] = {}
    uniq_x_rows: list[np.ndarray] = []
    uniq_x_counts: list[int] = []
    cl_ux_counts: dict[tuple[int, int], int] | None = {}
    col_uniq_vals: list[set[float] | None] = [set() for _ in range(F)]
    max_uniq_x = 4096
    max_col_disc = 34
    explicit_pooled = groups_key == "pooled"
    groups_key_eff: str | None = None if explicit_pooled else groups_key

    def _ensure_cl_cap(needed: int) -> None:
        nonlocal cl_cap, cl_counts_buf, dx_sum_cl_buf, dxtx_cl_buf, cl_has_pos_buf
        if needed <= cl_cap:
            return
        new_cap = max(cl_cap * 2, needed)
        cc_new = np.zeros(new_cap, dtype=np.int64)
        cc_new[:cl_cap] = cl_counts_buf
        cl_counts_buf = cc_new
        xs_new = np.zeros((new_cap, F), dtype=np.float64)
        xs_new[:cl_cap] = dx_sum_cl_buf
        dx_sum_cl_buf = xs_new
        xc_new = np.zeros((new_cap, F, F), dtype=np.float64)
        xc_new[:cl_cap] = dxtx_cl_buf
        dxtx_cl_buf = xc_new
        hp_new = np.zeros((G, new_cap), dtype=np.uint8)
        hp_new[:, :cl_cap] = cl_has_pos_buf
        cl_has_pos_buf = hp_new
        cl_cap = new_cap

    ln_half = math.log(0.5)
    for ch_csr, ch_meta in stream:
        n_chunks += 1
        n_c = int(ch_csr.shape[1])
        peak_chunk_bytes = max(peak_chunk_bytes, _estimate_chunk_bytes(ch_csr, ch_meta))
        if n_c == 0:
            continue

        X_c = _get_meta_field(ch_meta, design_key, aliases=("X_chunk", "design"))
        assert X_c is not None
        X_c = np.ascontiguousarray(X_c, dtype=np.float64)
        if X_c.ndim == 1:
            X_c = X_c.reshape(-1, 1)
        if X_c.shape != (n_c, F):
            raise ValueError(f"Chunk X shape {X_c.shape} incompatible with (N_c={n_c}, F={F}).")
        if not np.all(np.isfinite(X_c)):
            raise ValueError("Design matrix X contains non-finite values.")
        if x_anchor is None:
            x_anchor = X_c[0].copy()
        dX_c = X_c - x_anchor[None, :]

        cl_raw = _get_meta_field(ch_meta, donor_key, aliases=("clusters", "donor"))
        assert cl_raw is not None
        if cl_raw.ndim != 1 or cl_raw.shape[0] != n_c:
            raise ValueError(f"Chunk cluster/donor IDs shape {cl_raw.shape} must match (N_c={n_c},).")

        grp_raw = (
            _get_meta_field(ch_meta, groups_key_eff, required=True)
            if groups_key_eff is not None
            else None
        )
        sf_raw = (
            _get_meta_field(ch_meta, size_factors_key, required=True)
            if size_factors_key is not None
            else None
        )
        lo_raw = (
            _get_meta_field(ch_meta, log_offset_key, required=True)
            if log_offset_key is not None
            else None
        )

        # Register clusters seen in this chunk (safe for both typed and mixed-type object IDs)
        uniq_cl_c, inv_cl_c = _unique_ids_with_inverse(cl_raw)
        cl_lut_c = np.empty(len(uniq_cl_c), dtype=np.int64)
        for j, val in enumerate(uniq_cl_c):
            if missing_id(val):
                raise ValueError(f"{donor_key} must not contain missing identifiers.")
            k_id = id_key(val)
            slot = cl_key_to_slot.get(k_id)
            if slot is None:
                slot = len(cl_slot_labels)
                _ensure_cl_cap(slot + 1)
                cl_key_to_slot[k_id] = slot
                cl_slot_labels.append((k_id, val))
            cl_lut_c[j] = slot
        cl_slots_c = cl_lut_c[inv_cl_c]

        if grp_raw is not None:
            if grp_raw.ndim != 1 or grp_raw.shape[0] != n_c:
                raise ValueError(f"Chunk group IDs shape {grp_raw.shape} must match (N_c={n_c},).")
            uniq_gr_c, inv_gr_c = _unique_ids_with_inverse(grp_raw)
            gr_lut_c = np.empty(len(uniq_gr_c), dtype=np.int64)
            for j, val in enumerate(uniq_gr_c):
                if missing_id(val):
                    raise ValueError(f"{groups_key_eff} must not contain missing identifiers.")
                k_id = id_key(val)
                slot = grp_key_to_slot.get(k_id)
                if slot is None:
                    slot = len(grp_slot_labels)
                    grp_key_to_slot[k_id] = slot
                    grp_slot_labels.append((k_id, val))
                gr_lut_c[j] = slot
            gr_slots_c = gr_lut_c[inv_gr_c]
            gr_cnt_c = np.bincount(inv_gr_c, minlength=len(uniq_gr_c))
            for j in range(len(uniq_gr_c)):
                sl = int(gr_lut_c[j])
                grp_counts_dict[sl] = grp_counts_dict.get(sl, 0) + int(gr_cnt_c[j])
        else:
            gr_slots_c = np.zeros(n_c, dtype=np.int64)
            grp_counts_dict[0] = grp_counts_dict.get(0, 0) + n_c

        # Track per-(cluster, group) counts
        if grp_raw is not None:
            stride_g = max(len(grp_slot_labels), 1)
            pairs, p_cnts = np.unique(cl_slots_c * stride_g + gr_slots_c, return_counts=True)
            for pair_v, cnt_v in zip(pairs, p_cnts):
                key_cg = (int(pair_v // stride_g), int(pair_v % stride_g))
                cl_grp_counts_dict[key_cg] = cl_grp_counts_dict.get(key_cg, 0) + int(cnt_v)

        # Accumulate global & per-cluster shifted-origin design moments (zero cancellation!)
        x_min = np.minimum(x_min, np.min(X_c, axis=0))
        x_max = np.maximum(x_max, np.max(X_c, axis=0))
        dx_sum += np.sum(dX_c, axis=0)
        dxtx += dX_c.T @ dX_c
        np.add.at(cl_counts_buf, cl_slots_c, 1)
        for j in range(len(uniq_cl_c)):
            sl = int(cl_lut_c[j])
            cm = inv_cl_c == j
            dX_cm = dX_c[cm]
            dx_sum_cl_buf[sl] += np.sum(dX_cm, axis=0)
            dxtx_cl_buf[sl] += dX_cm.T @ dX_cm

        # Track bounded unique X rows (preserving exact first-occurrence order) + per-column discrete values
        if uniq_x_set is not None:
            ux_c, ux_first, ux_inv, ux_cnt = np.unique(
                X_c, axis=0, return_index=True, return_inverse=True, return_counts=True
            )
            ux_inv_f = np.asarray(ux_inv, dtype=np.int64).ravel()
            ux_ord = np.argsort(ux_first, kind="mergesort")
            row_ids_c = np.empty(ux_c.shape[0], dtype=np.int64)
            overflowed_ux = False
            for pos_u in ux_ord:
                row = ux_c[pos_u]
                rb = row.tobytes()
                uid = uniq_x_id.get(rb)
                if uid is None:
                    if len(uniq_x_rows) >= max_uniq_x:
                        uniq_x_set = None
                        uniq_x_rows = []
                        uniq_x_counts = []
                        uniq_x_id.clear()
                        cl_ux_counts = None
                        overflowed_ux = True
                        break
                    uid = len(uniq_x_rows)
                    uniq_x_id[rb] = uid
                    uniq_x_set[rb] = row.copy()
                    uniq_x_rows.append(row.copy())
                    uniq_x_counts.append(0)
                uniq_x_counts[uid] += int(ux_cnt[pos_u])
                row_ids_c[pos_u] = uid
            if (not overflowed_ux) and (cl_ux_counts is not None):
                u_ids_cell = row_ids_c[ux_inv_f]
                stride_u = max(len(uniq_x_rows), 1)
                cu_pairs, cu_cnts = np.unique(
                    cl_slots_c * stride_u + u_ids_cell, return_counts=True
                )
                for pv, cv in zip(cu_pairs, cu_cnts):
                    k_cu = (int(pv // stride_u), int(pv % stride_u))
                    cl_ux_counts[k_cu] = cl_ux_counts.get(k_cu, 0) + int(cv)
                    if len(cl_ux_counts) > 32768:
                        cl_ux_counts = None
                        break

        if groups_key_eff is None and not explicit_pooled and math.isfinite(c_huber):
            for jf in range(F):
                s_j = col_uniq_vals[jf]
                if s_j is None:
                    continue
                uv = np.unique(X_c[:, jf])
                if uv.size > max_col_disc:
                    col_uniq_vals[jf] = None
                    continue
                for val_f in uv:
                    s_j.add(float(val_f))
                    if len(s_j) > max_col_disc:
                        col_uniq_vals[jf] = None
                        break

        # Validate CSR rows and compute library / offset stats
        valid_rows &= _valid_csr_rows(ch_csr)
        csr_clean = ch_csr
        if _has_duplicate_row_cols(csr_clean):
            csr_clean = csr_clean.copy()
            csr_clean.sum_duplicates()

        if lo_raw is not None:
            log_lib_c = np.asarray(lo_raw, dtype=np.float64).reshape(-1)
            if log_lib_c.shape != (n_c,):
                raise ValueError(f"Chunk log_offset length {log_lib_c.shape} != N_c={n_c}.")
            if not np.all(np.isfinite(log_lib_c)):
                offset_all_finite = False
            has_explicit_logoff = True
        elif sf_raw is not None:
            sf_arr = np.asarray(sf_raw, dtype=np.float64).reshape(-1)
            if sf_arr.shape != (n_c,) or not np.all(np.isfinite(sf_arr)) or np.any(sf_arr <= 0.0):
                raise ValueError("Chunk size_factors must be finite, strictly positive, and length N_c.")
            log_lib_c = np.log(sf_arr)
            has_explicit_sf = True
        else:
            log_lib_c, _ = _chunk_cell_log_lib(csr_clean)
        sum_log_lib += float(np.sum(log_lib_c))

        # Track positive entries per (gene, cluster) & shifted-origin sparse OLS RHS in O(nnz_c)
        if csr_clean.data.size > 0:
            indptr_c = np.asarray(csr_clean.indptr, dtype=np.int64)
            indices_c = np.asarray(csr_clean.indices, dtype=np.int32)
            data_c = np.asarray(csr_clean.data, dtype=np.float64)
            row_ids_c = np.repeat(np.arange(G, dtype=np.int32), np.diff(indptr_c))
            pos_nz = (data_c > 0.0) & np.isfinite(data_c)
            if np.any(pos_nz):
                r_pos = row_ids_c[pos_nz]
                c_pos = indices_c[pos_nz]
                d_pos = data_c[pos_nz]
                cl_has_pos_buf[r_pos, cl_slots_c[c_pos]] = 1
                gene_nnz_tot += np.bincount(r_pos, minlength=G)
                # Sparse OLS increment: log(y + 0.5) - log(0.5)
                d_log = np.log(d_pos + 0.5) - ln_half
                raw_sum_y += np.bincount(r_pos, weights=d_log, minlength=G)
                for col_f in range(F):
                    raw_rhs_dy[:, col_f] += np.bincount(
                        r_pos, weights=d_log * dX_c[c_pos, col_f], minlength=G
                    )
                if rle_log_sum is not None and rle_n_pos is not None:
                    rle_log_sum += np.bincount(r_pos, weights=np.log(d_pos), minlength=G)
                    rle_n_pos += np.bincount(r_pos, minlength=G)

        base_vec = ln_half - log_lib_c
        sum_base_ols += float(np.sum(base_vec))
        sum_dx_base_ols += base_vec @ dX_c
        n_total += n_c

    if n_total == 0 or x_anchor is None:
        raise ValueError("ChunkedCSRStream yielded zero cells.")

    # Canonical sorted cluster and group order matching `np.unique` / `factor_ids`
    P_clusters = len(cl_slot_labels)
    if P_clusters < 2:
        raise ValueError(f"clusters/donor_ids must contain at least 2 unique clusters, got P={P_clusters}.")
    cl_order = sorted(range(P_clusters), key=lambda s: cl_slot_labels[s][0])
    cl_old_to_new = {old: new for new, old in enumerate(cl_order)}
    cl_key_to_canon = {cl_slot_labels[old][0]: new for new, old in enumerate(cl_order)}
    donor_labels = _unique_str_labels([cl_slot_labels[old][1] for old in cl_order])
    cl_ord_arr = np.asarray(cl_order, dtype=np.int64)
    cl_counts = np.ascontiguousarray(cl_counts_buf[cl_ord_arr], dtype=np.int64)
    dx_sum_cl = np.ascontiguousarray(dx_sum_cl_buf[cl_ord_arr], dtype=np.float64)
    dxtx_cl = np.ascontiguousarray(dxtx_cl_buf[cl_ord_arr], dtype=np.float64)
    cl_has_pos = np.ascontiguousarray(cl_has_pos_buf[:, cl_ord_arr], dtype=np.uint8)

    if groups_key_eff is not None and len(grp_slot_labels) > 0:
        K_grp = len(grp_slot_labels)
        grp_order = sorted(range(K_grp), key=lambda s: grp_slot_labels[s][0])
        grp_old_to_new = {old: new for new, old in enumerate(grp_order)}
        grp_key_to_canon = {grp_slot_labels[old][0]: new for new, old in enumerate(grp_order)}
        grp_counts = np.array([grp_counts_dict.get(old, 0) for old in grp_order], dtype=np.int64)
        n_pk = np.zeros((P_clusters, K_grp), dtype=np.int64)
        for (old_c, old_g), cnt in cl_grp_counts_dict.items():
            n_pk[cl_old_to_new[old_c], grp_old_to_new[old_g]] = cnt
    else:
        K_grp = 1
        grp_key_to_canon = {}
        grp_counts = np.array([n_total], dtype=np.int64)
        n_pk = cl_counts[:, None].copy()

    has_clusters = P_clusters < n_total
    valid_gene = valid_rows & offset_all_finite
    if has_clusters:
        valid_gene &= np.sum(cl_has_pos > 0, axis=1) >= 2
    else:
        valid_gene &= gene_nnz_tot >= 2

    # Fast integer lookup optimization if cluster IDs are contiguous ints
    cl_raw_vals = [cl_slot_labels[old][1] for old in cl_order]
    cl_is_int_contig = False
    cl_int_offset = 0
    cl_int_lut: np.ndarray | None = None
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in cl_raw_vals):
        iv = [int(v) for v in cl_raw_vals]
        lo_i, hi_i = min(iv), max(iv)
        if hi_i - lo_i <= max(65536, 4 * P_clusters):
            cl_is_int_contig = True
            cl_int_offset = lo_i
            cl_int_lut = np.full(hi_i - lo_i + 1, -1, dtype=np.int32)
            for new_idx, orig_v in enumerate(iv):
                cl_int_lut[orig_v - lo_i] = new_idx

    # Build exact shifted-origin standardized/orthogonalized design transform
    dinfo = _build_streaming_design_transform(
        x_min, x_max, dx_sum, dxtx, x_anchor, n_total, c_in
    )
    T_rot = dinfo["T_rot"]
    c_unit = dinfo["c_unit"]
    contrast_scale = float(dinfo["contrast_scale"])
    xtx_inv = dinfo["xtx_inv"]
    rank_x = int(dinfo["rank_x"])

    # Exact scale- and shift-invariant leave-one-cluster-out rank check in rotated coordinates!
    G_rot_cl = _cluster_grams_to_rotated(dx_sum_cl, dxtx_cl, cl_counts, x_anchor, dinfo)
    design_rep_cl = bool(dinfo["estimable"]) and _check_design_cluster_replicated_from_grams(
        dinfo["G_rot"], G_rot_cl, c_unit
    )

    # Unique rotated design rows (if discrete <= 4096) for exact step damping & C-04 auto-groups
    uniq_x_rot: np.ndarray | None = None
    if uniq_x_set is not None and len(uniq_x_rows) > 0:
        ux_raw_mat = np.vstack(uniq_x_rows)
        uniq_x_rot, _, _ = _transform_chunk_design(ux_raw_mat, dinfo)
        max_x_rot_norm = float(np.max(np.linalg.norm(uniq_x_rot, axis=1)))
    else:
        # Upper bound from scaled box corners
        max_x_rot_norm = math.sqrt(float(F)) * float(np.linalg.norm(T_rot, ord=2))

    # C-04 / F-04: Zero-O(N)-RAM auto-grouped discrete arm dispersions when groups_key is None
    auto_grp_mapper: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    auto_groups_used = False
    n_pk_needs_scan = False
    if groups_key_eff is None and not explicit_pooled and math.isfinite(c_huber):
        mapper_a, k_auto, gcnt_auto, npk_auto, ex_passes_g = _infer_streaming_discrete_groups(
            uniq_x_rows=uniq_x_rows if uniq_x_set is not None else None,
            uniq_x_counts=uniq_x_counts if uniq_x_set is not None else None,
            uniq_x_rot=uniq_x_rot,
            cl_ux_counts=cl_ux_counts,
            cl_old_to_new=cl_old_to_new,
            col_uniq_vals=col_uniq_vals,
            stream=stream,
            design_key=design_key,
            donor_key=donor_key,
            cl_key_to_canon=cl_key_to_canon,
            cl_is_int_contig=cl_is_int_contig,
            cl_int_offset=cl_int_offset,
            cl_int_lut=cl_int_lut,
            dinfo=dinfo,
            P_clusters=P_clusters,
            n_total=n_total,
            min_per_group=3,
            max_groups=32,
        )
        n_passes += ex_passes_g
        if mapper_a is not None and k_auto >= 2 and gcnt_auto is not None:
            auto_grp_mapper = mapper_a
            auto_groups_used = True
            K_grp = k_auto
            grp_counts = gcnt_auto
            if npk_auto is not None:
                n_pk = npk_auto
            else:
                n_pk = np.zeros((P_clusters, K_grp), dtype=np.int64)
                n_pk_needs_scan = True

    # ------------------------------------------------------------------
    # Resolve Streaming Offset Function (Zero O(N) RAM!)
    # ------------------------------------------------------------------
    mean_log_lib = sum_log_lib / float(n_total)
    pool_mode = False
    pool_log_mult: np.ndarray | None = None
    pool_strata_is_design = False
    pool_design_edges: np.ndarray | None = None
    pool_n_strata = 1
    pool_global_shift = 0.0
    pool_x_proj_v: np.ndarray | None = None
    pool_x_proj_min = 0.0
    pool_x_proj_span = 1.0
    rle_keep_rows: np.ndarray | None = None
    rle_geo_ref: np.ndarray | None = None
    rle_global_shift = 0.0

    # If any invalid gene rows exist, recompute exact mean_log_lib over valid rows FIRST
    # so library_size, unbiased/mor (both pool and <30-gene fallback), and RLE empty-cell fallback stay uncontaminated!
    need_recompute_ols = False
    if (not has_explicit_sf) and (not has_explicit_logoff):
        if not bool(np.all(valid_rows)):
            n_passes += 1
            sum_ll_v = 0.0
            for ch_csr, _ in stream:
                ll_c, _ = _chunk_cell_log_lib(ch_csr, valid_rows)
                sum_ll_v += float(np.sum(ll_c))
            mean_log_lib = sum_ll_v / float(n_total)
            need_recompute_ols = True
        if nm in ("unbiased", "mor") and int(np.count_nonzero(valid_rows & (gene_nnz_tot > 0))) >= 30:
            # Exact pool-deconvolved dispersion-unbiased / MoR size factors matching fit_singlecell_cr2!
            if groups_key_eff is not None:
                pool_n_strata = K_grp
            elif uniq_x_rot is not None:
                v_dir = xtx_inv @ c_unit
                dirs_u = uniq_x_rot @ v_dir
                d_min = float(np.min(dirs_u))
                d_span = float(np.max(dirs_u) - d_min)
                proj_u = np.round((dirs_u - d_min) / (d_span if d_span > 0.0 else 1.0), 6)
                u_vals = np.unique(proj_u)
                if 2 <= u_vals.size <= 6:
                    pool_strata_is_design = True
                    pool_design_edges = u_vals
                    pool_n_strata = int(u_vals.size)
                    pool_x_proj_v = v_dir
                    pool_x_proj_min = d_min
                    pool_x_proj_span = d_span if d_span > 0.0 else 1.0
            M_pool = P_clusters * pool_n_strata
            if 4 <= M_pool <= 4096:
                n_passes += 1
                Y_pool = np.zeros((G, M_pool), dtype=np.float64)
                pool_nc = np.zeros(M_pool, dtype=np.int64)
                pool_sum_lc = np.zeros(M_pool, dtype=np.float64)
                sum_ll_v = 0.0
                for ch_csr, ch_meta in stream:
                    n_c = int(ch_csr.shape[1])
                    if n_c == 0:
                        continue
                    cl_raw = _get_meta_field(ch_meta, donor_key, aliases=("clusters", "donor"))
                    assert cl_raw is not None
                    cl_c = _encode_chunk_ids_fast(
                        cl_raw, cl_key_to_canon,
                        is_int_contiguous=cl_is_int_contig, int_offset=cl_int_offset, int_lut=cl_int_lut,
                    )
                    if groups_key_eff is not None:
                        gr_raw = _get_meta_field(ch_meta, groups_key_eff, required=True)
                        assert gr_raw is not None
                        st_c = _encode_chunk_ids_fast(gr_raw, grp_key_to_canon)
                    elif pool_strata_is_design and pool_x_proj_v is not None and pool_design_edges is not None:
                        X_c = np.ascontiguousarray(
                            _get_meta_field(ch_meta, design_key, aliases=("X_chunk", "design")),
                            dtype=np.float64,
                        )
                        if X_c.ndim == 1:
                            X_c = X_c.reshape(-1, 1)
                        X_rc, _, _ = _transform_chunk_design(X_c, dinfo)
                        proj_c = np.round((X_rc @ pool_x_proj_v - pool_x_proj_min) / pool_x_proj_span, 6)
                        st_c = np.argmin(np.abs(proj_c[:, None] - pool_design_edges[None, :]), axis=1).astype(np.int32)
                    else:
                        st_c = np.zeros(n_c, dtype=np.int32)
                    pid_c = (cl_c.astype(np.int64) * pool_n_strata + st_c.astype(np.int64)).astype(np.int32)
                    ll_c, _ = _chunk_cell_log_lib(ch_csr, valid_rows)
                    sum_ll_v += float(np.sum(ll_c))
                    lc_c = np.exp(ll_c - mean_log_lib)
                    np.add.at(pool_nc, pid_c, 1)
                    np.add.at(pool_sum_lc, pid_c, lc_c)
                    if lib is not None:
                        indptr, indices, data = _csr_c_buffers(ch_csr)
                        tmp_p = np.zeros((G, M_pool), dtype=np.float64)
                        rc = lib.quickmaffs_pseudobulk_csr_f64(
                            indptr.ctypes.data_as(c_i64_p),
                            indices.ctypes.data_as(c_i32_p),
                            data.ctypes.data_as(c_f64_p),
                            G, n_c, pid_c.ctypes.data_as(c_i32_p), M_pool,
                            tmp_p.ctypes.data_as(c_f64_p),
                        )
                        if rc != 0:
                            raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status {rc}")
                        Y_pool += tmp_p
                    else:
                        Y_pool += _csr_aggregate_cols(ch_csr, pid_c, M_pool)
                mean_log_lib = sum_ll_v / float(n_total)
                act_pools = pool_nc > 0
                if int(np.sum(act_pools)) >= 4:
                    Yv_p = Y_pool[np.ix_(valid_rows, act_pools)]
                    sf_p = (
                        dispersion_unbiased_size_factors(Yv_p)
                        if nm == "unbiased"
                        else median_of_ratios_size_factors(Yv_p)
                    )
                    per_cell_p = np.ones(M_pool, dtype=np.float64)
                    per_cell_p[act_pools] = sf_p / pool_nc[act_pools].astype(np.float64)
                    mean_lc_p = np.where(act_pools, pool_sum_lc / np.maximum(pool_nc, 1), 1.0)
                    pool_log_mult = np.zeros(M_pool, dtype=np.float64)
                    pool_log_mult[act_pools] = np.log(per_cell_p[act_pools]) - np.log(
                        np.maximum(mean_lc_p[act_pools], 1e-18)
                    )
                    # mean_i(pool_log_mult[pid_i] + ll_i - mean_log_lib) = sum_m nc[m]*mult[m]/N
                    pool_global_shift = float(np.sum(pool_nc * pool_log_mult)) / float(n_total)
                    pool_mode = True
                    need_recompute_ols = True
        elif nm == "rle":
            assert rle_log_sum is not None and rle_n_pos is not None
            keep_r = valid_rows & (rle_n_pos >= 0.5 * n_total)
            if int(np.sum(keep_r)) < 20:
                keep_r = valid_rows & (rle_n_pos > 0.1 * n_total)
            if not np.any(keep_r):
                keep_r = valid_rows & (rle_n_pos > 0)
            if np.any(keep_r):
                rle_keep_rows = keep_r
                rle_geo_ref = np.exp(rle_log_sum[keep_r] / np.maximum(rle_n_pos[keep_r], 1))
                # Pass 1b: compute global mean(log_rle_sf) across chunks
                n_passes += 1
                sum_log_rle = 0.0
                for ch_csr, _ in stream:
                    n_c = int(ch_csr.shape[1])
                    if n_c == 0:
                        continue
                    ll_c, _ = _chunk_cell_log_lib(ch_csr, valid_rows)
                    rle_sf_c = _chunk_rle_sf(ch_csr, rle_keep_rows, rle_geo_ref, ll_c, mean_log_lib)
                    sum_log_rle += float(np.sum(np.log(rle_sf_c)))
                rle_global_shift = sum_log_rle / float(n_total)
                need_recompute_ols = True

    def _chunk_log_offset(
        ch_csr: _SimpleCSR,
        ch_meta: Mapping[str, Any],
        X_rot_c: np.ndarray,
        cl_c: np.ndarray,
        grp_c: np.ndarray,
    ) -> np.ndarray:
        n_c = int(ch_csr.shape[1])
        if has_explicit_logoff:
            lo = np.ascontiguousarray(
                _get_meta_field(ch_meta, log_offset_key, required=True), dtype=np.float64
            ).reshape(n_c)
            return lo
        if has_explicit_sf:
            sf_c = np.ascontiguousarray(
                _get_meta_field(ch_meta, size_factors_key, required=True), dtype=np.float64
            ).reshape(n_c)
            return np.ascontiguousarray(np.log(sf_c) - mean_log_lib, dtype=np.float64)
        ll_c, _ = _chunk_cell_log_lib(ch_csr, valid_rows if not bool(np.all(valid_rows)) else None)
        if pool_mode and pool_log_mult is not None:
            if groups_key_eff is not None:
                st_c = grp_c
            elif pool_strata_is_design and pool_x_proj_v is not None and pool_design_edges is not None:
                proj_c = np.round((X_rot_c @ pool_x_proj_v - pool_x_proj_min) / pool_x_proj_span, 6)
                st_c = np.argmin(np.abs(proj_c[:, None] - pool_design_edges[None, :]), axis=1)
            else:
                st_c = np.zeros(n_c, dtype=np.int64)
            pid_c = cl_c.astype(np.int64) * pool_n_strata + st_c.astype(np.int64)
            return np.ascontiguousarray(
                pool_log_mult[pid_c] + (ll_c - mean_log_lib) - pool_global_shift, dtype=np.float64
            )
        if rle_keep_rows is not None and rle_geo_ref is not None:
            rle_sf_c = _chunk_rle_sf(ch_csr, rle_keep_rows, rle_geo_ref, ll_c, mean_log_lib)
            return np.ascontiguousarray(np.log(rle_sf_c) - rle_global_shift, dtype=np.float64)
        return np.ascontiguousarray(ll_c - mean_log_lib, dtype=np.float64)

    def _iter_prepared_chunks() -> Iterator[tuple[_SimpleCSR, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        for ch_csr, ch_meta in stream:
            n_c = int(ch_csr.shape[1])
            if n_c == 0:
                continue
            X_raw = np.ascontiguousarray(
                _get_meta_field(ch_meta, design_key, aliases=("X_chunk", "design")),
                dtype=np.float64,
            )
            if X_raw.ndim == 1:
                X_raw = X_raw.reshape(-1, 1)
            X_rot_c, h_w_c, h_ols_c = _transform_chunk_design(X_raw, dinfo)
            cl_raw = _get_meta_field(ch_meta, donor_key, aliases=("clusters", "donor"))
            assert cl_raw is not None
            cl_c = _encode_chunk_ids_fast(
                cl_raw, cl_key_to_canon,
                is_int_contiguous=cl_is_int_contig, int_offset=cl_int_offset, int_lut=cl_int_lut,
            )
            if groups_key_eff is not None:
                gr_raw = _get_meta_field(ch_meta, groups_key_eff, required=True)
                assert gr_raw is not None
                grp_c = _encode_chunk_ids_fast(gr_raw, grp_key_to_canon)
            elif auto_grp_mapper is not None:
                grp_c = auto_grp_mapper(X_raw, X_rot_c)
            else:
                grp_c = np.zeros(n_c, dtype=np.int32)
            log_off_c = _chunk_log_offset(ch_csr, ch_meta, X_rot_c, cl_c, grp_c)
            if _sample_weights_key is not None:
                sw_c = np.ascontiguousarray(
                    _get_meta_field(ch_meta, _sample_weights_key, required=True), dtype=np.float64
                ).reshape(n_c)
                h_w_c = np.ascontiguousarray(h_w_c * sw_c, dtype=np.float64)
            yield ch_csr, X_rot_c, log_off_c, h_w_c, h_ols_c, cl_c, grp_c

    def _predictor_step(delta: np.ndarray) -> float:
        if uniq_x_rot is not None:
            return float(np.max(np.abs(uniq_x_rot @ delta)))
        return float(np.linalg.norm(delta)) * max_x_rot_norm

    if n_pk_needs_scan:
        n_passes += 1
        for _, _, _, _, _, cl_c, grp_c in _iter_prepared_chunks():
            stride_g = max(K_grp, 1)
            pairs_pk, cnts_pk = np.unique(
                cl_c.astype(np.int64) * stride_g + grp_c.astype(np.int64), return_counts=True
            )
            for pv, cv in zip(pairs_pk, cnts_pk):
                n_pk[int(pv // stride_g), int(pv % stride_g)] += int(cv)

    # ------------------------------------------------------------------
    # C-03: Zero-O(G*N)-RAM Working-Exchangeable Cluster Weights w_p = 1/(1+(n_p-1)*rho_hat)
    # ------------------------------------------------------------------
    cluster_rho_eff = 0.0
    w_per_cl_eff: np.ndarray | None = None
    if _precomputed_cluster_weights is not None:
        cluster_rho_eff = float(_precomputed_cluster_weights[0])
        w_pc_in = _precomputed_cluster_weights[1]
        if w_pc_in is not None:
            w_per_cl_eff = np.ascontiguousarray(w_pc_in, dtype=np.float64).reshape(P_clusters)
    elif has_clusters and 2 <= P_clusters < n_total and (n_total - P_clusters) >= 2 and np.any(valid_gene):
        if int(np.sum(cl_counts >= 2)) >= 2 and float(np.max(cl_counts)) > 1.5 * float(np.min(cl_counts)):
            cluster_rho_eff, w_per_cl_eff, icc_passes = _estimate_working_exchangeable_weights_streaming(
                iter_prepared_chunks=_iter_prepared_chunks,
                valid_gene=valid_gene,
                G=G,
                F=F,
                n_total=n_total,
                P_clusters=P_clusters,
                cl_counts=cl_counts,
                dx_sum_cl=dx_sum_cl,
                x_anchor=x_anchor,
                G_rot_cl=G_rot_cl,
                dinfo=dinfo,
                c_huber=c_huber,
                fast_moments=fast_moments,
                n_threads=n_threads,
                lib=lib,
                predictor_step=_predictor_step,
            )
            n_passes += icc_passes

    # Exact weighted cluster-design leverage guard (matches huber_nb._check_cluster_design_leverage)
    if w_per_cl_eff is not None:
        G_rot_cl_w = G_rot_cl * w_per_cl_eff[:, None, None]
        G_rot_w = np.sum(G_rot_cl_w, axis=0)
        G_rot_w = 0.5 * (G_rot_w + G_rot_w.T)
        xtx_w_inv = _invert_spd_with_ridge_np(G_rot_w, 1e-10)
        cl_not_dom, _ = _check_cluster_design_leverage_from_grams(G_rot_w, G_rot_cl_w, c_unit)
        design_rep_cl = design_rep_cl and cl_not_dom
        need_recompute_ols = True

        # Active (cluster, group) pseudo-group tables for exact native C++17 weighted dispersion & SB
        W_k = np.sum(n_pk.astype(np.float64) * w_per_cl_eff[:, None], axis=0)
        W2_k = np.sum(n_pk.astype(np.float64) * (w_per_cl_eff[:, None] ** 2), axis=0)
        n_eff_k = np.where(W2_k > 0.0, (W_k * W_k) / np.maximum(W2_k, 1e-30), grp_counts.astype(np.float64))
        w_pk_tot = n_pk.astype(np.float64) * w_per_cl_eff[:, None]

        pk_lut = np.full((P_clusters, K_grp), -1, dtype=np.int32)
        pk_p_list: list[int] = []
        pk_k_list: list[int] = []
        for p_i in range(P_clusters):
            for k_i in range(K_grp):
                if n_pk[p_i, k_i] > 0:
                    pk_lut[p_i, k_i] = len(pk_p_list)
                    pk_p_list.append(p_i)
                    pk_k_list.append(k_i)
        M_pk = len(pk_p_list)
        pk_p = np.asarray(pk_p_list, dtype=np.int64)
        pk_k = np.asarray(pk_k_list, dtype=np.int64)
        pk_w = np.ascontiguousarray(w_per_cl_eff[pk_p], dtype=np.float64)
        pk_neff = np.ascontiguousarray(n_eff_k[pk_k], dtype=np.float64)
        pk_hat_scale = np.ascontiguousarray(
            pk_neff * pk_w / np.maximum(W_k[pk_k], 1e-30), dtype=np.float64
        )
        use_native_pk_disp = (
            (lib is not None)
            and (M_pk > 0)
            and (M_pk <= 16384)
            and (int(G) * int(M_pk) * 16 * 8 <= 64 * 1024 * 1024)
        )
        use_native_pk_cr2 = (
            (lib is not None)
            and (M_pk > 0)
            and (M_pk <= 128)
            and (int(G) * int(P_clusters) * int(M_pk) * 8 <= 64 * 1024 * 1024)
            and (int(G) * int(M_pk) * int(F) * int(F) * 8 <= 64 * 1024 * 1024)
            and bool(np.all((grp_counts < 2) | (n_eff_k >= 2.0)))
        )
    else:
        xtx_w_inv = xtx_inv
        if has_clusters and design_rep_cl:
            cl_not_dom, _ = _check_cluster_design_leverage_from_grams(dinfo["G_rot"], G_rot_cl, c_unit)
            design_rep_cl = design_rep_cl and cl_not_dom
        W_k = grp_counts.astype(np.float64)
        n_eff_k = grp_counts.astype(np.float64)
        w_pk_tot = n_pk.astype(np.float64)
        pk_lut = None
        M_pk = 0
        pk_p = np.empty(0, dtype=np.int64)
        pk_k = np.empty(0, dtype=np.int64)
        pk_w = np.empty(0, dtype=np.float64)
        pk_neff = np.empty(0, dtype=np.float64)
        pk_hat_scale = np.empty(0, dtype=np.float64)
        use_native_pk_disp = False
        use_native_pk_cr2 = False

    # ------------------------------------------------------------------
    # Exact OLS Initialization `beta_0` (from Pass 1 or 1 quick pass if pool/RLE/cluster weights)
    # ------------------------------------------------------------------
    beta = np.zeros((G, F), dtype=np.float64)
    if not need_recompute_ols:
        # Exact shifted-origin affine transform of Pass-1 OLS sums into rotated coordinates (zero cancellation!)
        off_shift = 0.0 if has_explicit_logoff else mean_log_lib
        rhs_dx_tot = raw_rhs_dy + (sum_dx_base_ols + off_shift * dx_sum)[None, :]
        sum_tot_g = raw_sum_y + (sum_base_ols + off_shift * float(n_total))
        shift = dinfo["shift"]
        col_scale = dinfo["col_scale"]
        implicit = dinfo["implicit"]
        intercept = int(dinfo["intercept"])
        ds = x_anchor - shift
        rhs_s = (rhs_dx_tot + sum_tot_g[:, None] * ds[None, :]) / col_scale[None, :]
        if implicit.size > 0:
            rhs_s[:, intercept] = sum_tot_g
        rhs_rot = rhs_s @ T_rot.T
        beta[valid_gene] = rhs_rot[valid_gene] @ xtx_inv.T
    else:
        n_passes += 1
        rhs_rot = np.zeros((G, F), dtype=np.float64)
        for ch_csr, X_rot_c, log_off_c, _, _, cl_c, _ in _iter_prepared_chunks():
            cw_c = None if w_per_cl_eff is None else w_per_cl_eff[cl_c]
            base_c = (ln_half - log_off_c) if cw_c is None else ((ln_half - log_off_c) * cw_c)
            rhs_rot += (base_c @ X_rot_c)[None, :]
            if ch_csr.data.size > 0:
                csr_c = ch_csr
                if _has_duplicate_row_cols(csr_c):
                    csr_c = csr_c.copy()
                    csr_c.sum_duplicates()
                indptr_c = np.asarray(csr_c.indptr, dtype=np.int64)
                indices_c = np.asarray(csr_c.indices, dtype=np.int32)
                data_c = np.asarray(csr_c.data, dtype=np.float64)
                row_ids_c = np.repeat(np.arange(G, dtype=np.int32), np.diff(indptr_c))
                pos_nz = (data_c > 0.0) & np.isfinite(data_c)
                if np.any(pos_nz):
                    r_p = row_ids_c[pos_nz]
                    c_p = indices_c[pos_nz]
                    dl = np.log(data_c[pos_nz] + 0.5) - ln_half
                    if cw_c is not None:
                        dl = dl * cw_c[c_p]
                    for jf in range(F):
                        rhs_rot[:, jf] += np.bincount(r_p, weights=dl * X_rot_c[c_p, jf], minlength=G)
        beta[valid_gene] = rhs_rot[valid_gene] @ xtx_w_inv.T

    # ------------------------------------------------------------------
    # Helper: Single Streaming IRLS Accumulation Pass
    # ------------------------------------------------------------------
    # Also accumulate exact design_load / small_arm / large_arm / arm_eff on first IRLS sweep!
    arm_stats_done = False
    mass_pos = 0.0
    mass_neg = 0.0
    energy_pos = 0.0
    energy_neg = 0.0
    max_lev_energy = 0.0
    grp_ep = np.zeros(K_grp, dtype=np.float64)
    grp_en = np.zeros(K_grp, dtype=np.float64)
    grp_mp = np.zeros(K_grp, dtype=np.float64)
    grp_mn = np.zeros(K_grp, dtype=np.float64)
    v_design_load = xtx_inv @ c_unit

    def _irls_sweep(
        beta_cur: np.ndarray,
        phi_cur: np.ndarray,
        active_g: np.ndarray,
        *,
        want_moments: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        nonlocal n_passes, arm_stats_done, mass_pos, mass_neg, energy_pos, energy_neg, max_lev_energy
        n_passes += 1
        h_acc = np.zeros((G, F, F), dtype=np.float64)
        g_acc = np.zeros((G, F), dtype=np.float64)
        smu2 = np.zeros((G, K_grp), dtype=np.float64) if want_moments else None
        sres = np.zeros((G, K_grp), dtype=np.float64) if want_moments else None
        smu = np.zeros((G, K_grp), dtype=np.float64) if want_moments else None
        act_u8 = np.ascontiguousarray(active_g, dtype=np.uint8)
        beta_c = np.ascontiguousarray(beta_cur, dtype=np.float64)
        phi_c = np.ascontiguousarray(phi_cur, dtype=np.float64)
        collect_arm = not arm_stats_done

        use_pk_mom = bool(want_moments and w_per_cl_eff is not None and use_native_pk_disp and pk_lut is not None)
        smu2_pk = np.zeros((G, M_pk), dtype=np.float64) if use_pk_mom else None
        sres_pk = np.zeros((G, M_pk), dtype=np.float64) if use_pk_mom else None
        smu_pk = np.zeros((G, M_pk), dtype=np.float64) if use_pk_mom else None
        phi_pk_loc = np.ascontiguousarray(phi_c[:, pk_k], dtype=np.float64) if use_pk_mom else None

        for ch_csr, X_rot_c, log_off_c, h_w_c, _, cl_c, grp_c in _iter_prepared_chunks():
            n_c = int(ch_csr.shape[1])
            if collect_arm:
                dl_c = X_rot_c @ v_design_load
                hat_c = np.sum((X_rot_c @ xtx_inv) * X_rot_c, axis=1)
                pos_m = dl_c >= 0.0
                if np.any(pos_m):
                    mass_pos += float(np.sum(dl_c[pos_m]))
                    energy_pos += float(np.sum(dl_c[pos_m] ** 2))
                neg_m = ~pos_m
                if np.any(neg_m):
                    mass_neg += float(np.sum(-dl_c[neg_m]))
                    energy_neg += float(np.sum(dl_c[neg_m] ** 2))
                hi_h = hat_c > 0.99
                if np.any(hi_h):
                    max_lev_energy = max(max_lev_energy, float(np.max(dl_c[hi_h] ** 2)))
                dp_c = np.maximum(dl_c, 0.0)
                dn_c = np.maximum(-dl_c, 0.0)
                for kk in range(K_grp):
                    km = grp_c == kk
                    if np.any(km):
                        grp_ep[kk] += float(np.sum(dp_c[km] ** 2))
                        grp_en[kk] += float(np.sum(dn_c[km] ** 2))
                        grp_mp[kk] += float(np.sum(dp_c[km]))
                        grp_mn[kk] += float(np.sum(dn_c[km]))

            obs_w_c = (
                h_w_c
                if w_per_cl_eff is None
                else np.ascontiguousarray(h_w_c * w_per_cl_eff[cl_c], dtype=np.float64)
            )
            if lib is not None and ((not want_moments) or (w_per_cl_eff is None)):
                indptr, indices, data = _csr_c_buffers(ch_csr)
                rc = lib.quickmaffs_csr_irls_chunk_accum_f64(
                    indptr.ctypes.data_as(c_i64_p),
                    indices.ctypes.data_as(c_i32_p),
                    data.ctypes.data_as(c_f64_p),
                    X_rot_c.ctypes.data_as(c_f64_p),
                    log_off_c.ctypes.data_as(c_f64_p),
                    obs_w_c.ctypes.data_as(c_f64_p),
                    grp_c.ctypes.data_as(c_i32_p) if K_grp > 1 else null_i32,
                    beta_c.ctypes.data_as(c_f64_p),
                    phi_c.ctypes.data_as(c_f64_p),
                    act_u8.ctypes.data_as(c_u8_p),
                    G, n_c, F, K_grp,
                    float(c_huber),
                    1 if fast_moments else 0,
                    int(n_threads),
                    h_acc.ctypes.data_as(c_f64_p),
                    g_acc.ctypes.data_as(c_f64_p),
                    smu2.ctypes.data_as(c_f64_p) if smu2 is not None else null_f64,
                    sres.ctypes.data_as(c_f64_p) if sres is not None else null_f64,
                    smu.ctypes.data_as(c_f64_p) if smu is not None else null_f64,
                    null_i64,
                )
                if rc != 0:
                    raise RuntimeError(f"quickmaffs_csr_irls_chunk_accum_f64 failed with status {rc}.")
            elif use_pk_mom and lib is not None and pk_lut is not None and phi_pk_loc is not None:
                assert smu2_pk is not None and sres_pk is not None and smu_pk is not None
                pk_c = np.ascontiguousarray(pk_lut[cl_c, grp_c], dtype=np.int32)
                indptr, indices, data = _csr_c_buffers(ch_csr)
                rc = lib.quickmaffs_csr_irls_chunk_accum_f64(
                    indptr.ctypes.data_as(c_i64_p),
                    indices.ctypes.data_as(c_i32_p),
                    data.ctypes.data_as(c_f64_p),
                    X_rot_c.ctypes.data_as(c_f64_p),
                    log_off_c.ctypes.data_as(c_f64_p),
                    obs_w_c.ctypes.data_as(c_f64_p),
                    pk_c.ctypes.data_as(c_i32_p) if M_pk > 1 else null_i32,
                    beta_c.ctypes.data_as(c_f64_p),
                    phi_pk_loc.ctypes.data_as(c_f64_p),
                    act_u8.ctypes.data_as(c_u8_p),
                    G, n_c, F, M_pk,
                    float(c_huber),
                    1 if fast_moments else 0,
                    int(n_threads),
                    h_acc.ctypes.data_as(c_f64_p),
                    g_acc.ctypes.data_as(c_f64_p),
                    smu2_pk.ctypes.data_as(c_f64_p),
                    sres_pk.ctypes.data_as(c_f64_p),
                    smu_pk.ctypes.data_as(c_f64_p),
                    null_i64,
                )
                if rc != 0:
                    raise RuntimeError(f"quickmaffs_csr_irls_chunk_accum_f64 (weighted MoM) failed with status {rc}.")
            else:
                _irls_chunk_accum_python(
                    ch_csr, X_rot_c, log_off_c, obs_w_c, grp_c,
                    beta_c, phi_c, active_g, float(c_huber),
                    h_acc, g_acc, smu2, sres, smu, None,
                    disp_w_c=(None if w_per_cl_eff is None else w_per_cl_eff[cl_c]),
                )
        if use_pk_mom and smu2 is not None and sres is not None and smu is not None:
            assert smu2_pk is not None and sres_pk is not None and smu_pk is not None
            for k_i in range(K_grp):
                mk = pk_k == k_i
                if np.any(mk):
                    smu2[:, k_i] = smu2_pk[:, mk] @ pk_w[mk]
                    sres[:, k_i] = sres_pk[:, mk] @ pk_w[mk]
                    smu[:, k_i] = smu_pk[:, mk] @ pk_w[mk]
        if collect_arm:
            arm_stats_done = True
        return h_acc, g_acc, smu2, sres, smu

    # ------------------------------------------------------------------
    # Helper: Exact Streaming Studentized Huber Dispersion Solver
    # ------------------------------------------------------------------
    def _solve_streaming_phi(
        beta_cur: np.ndarray,
        phi_prev_cur: np.ndarray | None,
        b_inv_cur: np.ndarray | None,
        active_g: np.ndarray,
        *,
        use_h_ols: bool,
        phi_cap_hi: float = 20.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal n_passes
        phi_out = np.full((G, K_grp), 0.1, dtype=np.float64)
        mubar_out = np.ones((G, K_grp), dtype=np.float64)
        if not np.any(active_g):
            return phi_out, mubar_out

        beta_c = np.ascontiguousarray(beta_cur, dtype=np.float64)
        phi_prev_c = (
            np.ascontiguousarray(phi_prev_cur, dtype=np.float64)
            if phi_prev_cur is not None
            else None
        )
        b_inv_c = (
            np.ascontiguousarray(b_inv_cur, dtype=np.float64)
            if b_inv_cur is not None
            else None
        )
        inv_wk = 1.0 / np.maximum(W_k, 1e-30)

        def _eval_cands_pass(
            phi_cands: np.ndarray, act_gk: np.ndarray, want_sum_mu: bool
        ) -> tuple[np.ndarray, np.ndarray | None]:
            nonlocal n_passes
            n_passes += 1
            M_c = int(phi_cands.shape[2])
            u_acc = np.zeros((G, K_grp, M_c), dtype=np.float64)
            smu_acc = np.zeros((G, K_grp), dtype=np.float64) if want_sum_mu else None
            cands_c = np.ascontiguousarray(phi_cands, dtype=np.float64)
            act_u8 = np.ascontiguousarray(act_gk, dtype=np.uint8)

            if w_per_cl_eff is not None and use_native_pk_disp and lib is not None and pk_lut is not None:
                u_pk = np.zeros((G, M_pk, M_c), dtype=np.float64)
                smu_pk = np.zeros((G, M_pk), dtype=np.float64) if want_sum_mu else None
                cands_pk = np.ascontiguousarray(cands_c[:, pk_k, :], dtype=np.float64)
                act_pk_u8 = np.ascontiguousarray(act_gk[:, pk_k], dtype=np.uint8)
                phi_prev_pk = (
                    np.ascontiguousarray(phi_prev_c[:, pk_k], dtype=np.float64)
                    if (not use_h_ols and phi_prev_c is not None)
                    else None
                )
                for ch_csr, X_rot_c, log_off_c, h_w_c, _, cl_c, grp_c in _iter_prepared_chunks():
                    n_c = int(ch_csr.shape[1])
                    cw_c = w_per_cl_eff[cl_c]
                    obs_w_c = np.ascontiguousarray(h_w_c * cw_c, dtype=np.float64)
                    h_ols_use = (
                        np.ascontiguousarray(
                            np.clip(cw_c * np.sum((X_rot_c @ xtx_w_inv) * X_rot_c, axis=1), 0.0, 0.75),
                            dtype=np.float64,
                        )
                        if use_h_ols
                        else None
                    )
                    pk_c = np.ascontiguousarray(pk_lut[cl_c, grp_c], dtype=np.int32)
                    indptr, indices, data = _csr_c_buffers(ch_csr)
                    rc = lib.quickmaffs_csr_disp_chunk_accum_f64(
                        indptr.ctypes.data_as(c_i64_p),
                        indices.ctypes.data_as(c_i32_p),
                        data.ctypes.data_as(c_f64_p),
                        X_rot_c.ctypes.data_as(c_f64_p),
                        log_off_c.ctypes.data_as(c_f64_p),
                        obs_w_c.ctypes.data_as(c_f64_p),
                        h_ols_use.ctypes.data_as(c_f64_p) if h_ols_use is not None else null_f64,
                        pk_c.ctypes.data_as(c_i32_p) if M_pk > 1 else null_i32,
                        beta_c.ctypes.data_as(c_f64_p),
                        phi_prev_pk.ctypes.data_as(c_f64_p) if phi_prev_pk is not None else null_f64,
                        b_inv_c.ctypes.data_as(c_f64_p) if (not use_h_ols and b_inv_c is not None) else null_f64,
                        cands_pk.ctypes.data_as(c_f64_p),
                        act_pk_u8.ctypes.data_as(c_u8_p),
                        G, n_c, F, M_pk, M_c,
                        float(c_huber), _C_DISP,
                        1 if fast_moments else 0,
                        int(n_threads),
                        u_pk.ctypes.data_as(c_f64_p),
                        smu_pk.ctypes.data_as(c_f64_p) if smu_pk is not None else null_f64,
                    )
                    if rc != 0:
                        raise RuntimeError(f"quickmaffs_csr_disp_chunk_accum_f64 (weighted) failed with status {rc}.")
                for k_i in range(K_grp):
                    mk = pk_k == k_i
                    if np.any(mk):
                        u_acc[:, k_i, :] = np.einsum("p,gpm->gm", pk_w[mk], u_pk[:, mk, :])
                        if smu_acc is not None and smu_pk is not None:
                            smu_acc[:, k_i] = smu_pk[:, mk] @ pk_w[mk]
            else:
                for ch_csr, X_rot_c, log_off_c, h_w_c, h_ols_c, cl_c, grp_c in _iter_prepared_chunks():
                    n_c = int(ch_csr.shape[1])
                    cw_c = None if w_per_cl_eff is None else w_per_cl_eff[cl_c]
                    obs_w_c = h_w_c if cw_c is None else np.ascontiguousarray(h_w_c * cw_c, dtype=np.float64)
                    if use_h_ols:
                        h_ols_use = (
                            h_ols_c
                            if cw_c is None
                            else np.ascontiguousarray(
                                np.clip(cw_c * np.sum((X_rot_c @ xtx_w_inv) * X_rot_c, axis=1), 0.0, 0.75),
                                dtype=np.float64,
                            )
                        )
                    else:
                        h_ols_use = None
                    if cw_c is None and lib is not None:
                        indptr, indices, data = _csr_c_buffers(ch_csr)
                        rc = lib.quickmaffs_csr_disp_chunk_accum_f64(
                            indptr.ctypes.data_as(c_i64_p),
                            indices.ctypes.data_as(c_i32_p),
                            data.ctypes.data_as(c_f64_p),
                            X_rot_c.ctypes.data_as(c_f64_p),
                            log_off_c.ctypes.data_as(c_f64_p),
                            obs_w_c.ctypes.data_as(c_f64_p),
                            h_ols_use.ctypes.data_as(c_f64_p) if h_ols_use is not None else null_f64,
                            grp_c.ctypes.data_as(c_i32_p) if K_grp > 1 else null_i32,
                            beta_c.ctypes.data_as(c_f64_p),
                            phi_prev_c.ctypes.data_as(c_f64_p) if (not use_h_ols and phi_prev_c is not None) else null_f64,
                            b_inv_c.ctypes.data_as(c_f64_p) if (not use_h_ols and b_inv_c is not None) else null_f64,
                            cands_c.ctypes.data_as(c_f64_p),
                            act_u8.ctypes.data_as(c_u8_p),
                            G, n_c, F, K_grp, M_c,
                            float(c_huber), _C_DISP,
                            1 if fast_moments else 0,
                            int(n_threads),
                            u_acc.ctypes.data_as(c_f64_p),
                            smu_acc.ctypes.data_as(c_f64_p) if smu_acc is not None else null_f64,
                        )
                        if rc != 0:
                            raise RuntimeError(f"quickmaffs_csr_disp_chunk_accum_f64 failed with status {rc}.")
                    else:
                        _disp_chunk_accum_python(
                            ch_csr, X_rot_c, log_off_c, obs_w_c,
                            h_ols_use,
                            grp_c, beta_c,
                            None if use_h_ols else phi_prev_c,
                            None if use_h_ols else b_inv_c,
                            cands_c, act_gk, float(c_huber), _C_DISP, u_acc, smu_acc,
                            disp_w_c=cw_c,
                        )
            u_acc *= inv_wk[None, :, None]
            return u_acc, smu_acc

        # Pass A: Evaluate canonical 12-point log-grid matching `estimate_gene_group_phi`
        act_gk = np.broadcast_to(active_g[:, None], (G, K_grp)).copy()
        grid_cands = np.broadcast_to(_PHI_GRID[None, None, :], (G, K_grp, 12)).copy()
        u_grid, smu_grid = _eval_cands_pass(grid_cands, act_gk, want_sum_mu=True)
        assert smu_grid is not None
        mubar_out[active_g] = np.maximum(smu_grid[active_g] * inv_wk[None, :], 1e-4)

        log_grid = np.log(_PHI_GRID)
        l_lo = np.zeros((G, K_grp), dtype=np.float64)
        l_hi = np.zeros((G, K_grp), dtype=np.float64)
        u_lo = np.zeros((G, K_grp), dtype=np.float64)
        u_hi = np.zeros((G, K_grp), dtype=np.float64)
        # state: 0=done, 1=bracket_root, 2=tangency_min
        state = np.zeros((G, K_grp), dtype=np.int8)

        for g in np.flatnonzero(active_g):
            gi = int(g)
            for k in range(K_grp):
                if W_k[k] <= 0.0:
                    phi_out[gi, k] = 0.1
                    continue
                ug = u_grid[gi, k]
                if ug[0] <= 0.0:
                    phi_out[gi, k] = 1e-4
                    continue
                found = False
                min_idx = 0
                min_u = float(ug[0])
                for j in range(1, 12):
                    uc = float(ug[j])
                    if uc <= 0.0:
                        l_lo[gi, k] = log_grid[j - 1]
                        l_hi[gi, k] = log_grid[j]
                        u_lo[gi, k] = float(ug[j - 1])
                        u_hi[gi, k] = uc
                        state[gi, k] = 1
                        found = True
                        break
                    if uc < min_u:
                        min_u = uc
                        min_idx = j
                    elif j == 11 and uc > min_u + 1e-4:
                        l_lo[gi, k] = log_grid[max(min_idx - 1, 0)]
                        l_hi[gi, k] = log_grid[min(min_idx + 1, 11)]
                        u_lo[gi, k] = float(ug[max(min_idx - 1, 0)])
                        u_hi[gi, k] = float(ug[min(min_idx + 1, 11)])
                        state[gi, k] = 2
                        found = True
                        break
                if not found:
                    phi_out[gi, k] = 20.0

        # Multi-point parallel bracket refinement (M = 16 native, M = 6 pure-Python -> < 1e-11 in 2-4 passes!)
        M_ref = 16 if lib is not None else 6
        n_unif = M_ref - 5 if M_ref >= 8 else max(M_ref - 3, 2)
        zoom_offsets = (
            np.array([-0.02, -0.004, 0.0, 0.004, 0.02])
            if M_ref >= 8
            else np.array([-0.01, 0.0, 0.01])
        )
        weighted_ref = w_per_cl_eff is not None
        n_ref_passes = 6 if (weighted_ref or lib is None) else 5
        u_tol_scale = 1e-12 if weighted_ref else 1e-10
        l_bracket_tol = 1e-11 if weighted_ref else 1e-9
        for _ in range(n_ref_passes):
            ref_mask = state != 0
            if not np.any(ref_mask):
                break
            cands = np.full((G, K_grp, M_ref), 0.1, dtype=np.float64)
            l_pts = np.zeros((G, K_grp, M_ref), dtype=np.float64)
            for g in np.flatnonzero(np.any(ref_mask, axis=1)):
                gi = int(g)
                for k in range(K_grp):
                    st = int(state[gi, k])
                    if st == 0:
                        continue
                    a_l = float(l_lo[gi, k])
                    b_l = float(l_hi[gi, k])
                    span = b_l - a_l
                    if st == 1:
                        u_a, u_b = float(u_lo[gi, k]), float(u_hi[gi, k])
                        frac = (u_a / (u_a - u_b)) if (u_a > u_b) else 0.5
                        frac = min(max(frac, 0.02), 0.98)
                        l_rf = a_l + span * frac
                        unif = np.linspace(a_l + span / (n_unif + 1), b_l - span / (n_unif + 1), n_unif)
                        zoom = np.clip(
                            l_rf + zoom_offsets * span,
                            a_l + 1e-12 * max(span, 1e-12),
                            b_l - 1e-12 * max(span, 1e-12),
                        )
                        pts = np.sort(np.concatenate([unif, zoom]))
                    else:
                        pts = np.linspace(a_l + span / (M_ref + 1), b_l - span / (M_ref + 1), M_ref)
                    l_pts[gi, k] = pts
                    cands[gi, k] = np.exp(pts)

            u_ref, _ = _eval_cands_pass(cands, ref_mask, want_sum_mu=False)
            for g in np.flatnonzero(np.any(ref_mask, axis=1)):
                gi = int(g)
                for k in range(K_grp):
                    st = int(state[gi, k])
                    if st == 0:
                        continue
                    all_l = np.concatenate(([l_lo[gi, k]], l_pts[gi, k], [l_hi[gi, k]]))
                    all_u = np.concatenate(([u_lo[gi, k]], u_ref[gi, k], [u_hi[gi, k]]))
                    if st == 1:
                        u_scale = max(abs(float(u_lo[gi, k])), abs(float(u_hi[gi, k])), 1e-30)
                        u_tol = u_tol_scale * u_scale
                        hit = np.flatnonzero(all_u <= 0.0)
                        if hit.size == 0:
                            phi_out[gi, k] = float(np.clip(math.exp(0.5 * (l_lo[gi, k] + l_hi[gi, k])), 1e-4, 20.0))
                            state[gi, k] = 0
                            continue
                        j_cross = int(hit[0])
                        if j_cross == 0:
                            phi_out[gi, k] = float(np.clip(math.exp(all_l[0]), 1e-4, 20.0))
                            state[gi, k] = 0
                            continue
                        l_a, l_b = float(all_l[j_cross - 1]), float(all_l[j_cross])
                        u_a, u_b = float(all_u[j_cross - 1]), float(all_u[j_cross])
                        if abs(u_b) <= u_tol:
                            phi_out[gi, k] = float(np.clip(math.exp(l_b), 1e-4, 20.0))
                            state[gi, k] = 0
                        elif (l_b - l_a) < l_bracket_tol:
                            frac = (u_a / (u_a - u_b)) if (u_a > u_b) else 0.5
                            l_est = l_a + (l_b - l_a) * min(max(frac, 0.0), 1.0)
                            phi_out[gi, k] = float(np.clip(math.exp(l_est), 1e-4, 20.0))
                            state[gi, k] = 0
                        else:
                            l_lo[gi, k], l_hi[gi, k] = l_a, l_b
                            u_lo[gi, k], u_hi[gi, k] = u_a, u_b
                    else:
                        # Tangency minimizer (switch to root bracket if any point <= 0!)
                        hit = np.flatnonzero(all_u <= 0.0)
                        if hit.size > 0 and int(hit[0]) > 0:
                            jc = int(hit[0])
                            l_lo[gi, k], l_hi[gi, k] = float(all_l[jc - 1]), float(all_l[jc])
                            u_lo[gi, k], u_hi[gi, k] = float(all_u[jc - 1]), float(all_u[jc])
                            state[gi, k] = 1
                        else:
                            mi = int(np.argmin(all_u))
                            lo_i = max(mi - 1, 0)
                            hi_i = min(mi + 1, all_l.size - 1)
                            l_lo[gi, k], l_hi[gi, k] = float(all_l[lo_i]), float(all_l[hi_i])
                            u_lo[gi, k], u_hi[gi, k] = float(all_u[lo_i]), float(all_u[hi_i])
                            if (l_hi[gi, k] - l_lo[gi, k]) < 1e-5:
                                phi_out[gi, k] = float(np.clip(math.exp(all_l[mi]), 1e-4, 20.0))
                                state[gi, k] = 0

        # Finalize any still-active brackets with linear interpolation
        rem = state != 0
        if np.any(rem):
            for g in np.flatnonzero(np.any(rem, axis=1)):
                gi = int(g)
                for k in range(K_grp):
                    if state[gi, k] == 1 and u_lo[gi, k] > u_hi[gi, k]:
                        frac = float(u_lo[gi, k] / (u_lo[gi, k] - u_hi[gi, k]))
                        l_est = float(l_lo[gi, k] + (l_hi[gi, k] - l_lo[gi, k]) * min(max(frac, 0.0), 1.0))
                        phi_out[gi, k] = float(np.clip(math.exp(l_est), 1e-4, 20.0))
                    elif state[gi, k] != 0:
                        phi_out[gi, k] = float(np.clip(math.exp(0.5 * (l_lo[gi, k] + l_hi[gi, k])), 1e-4, 20.0))

        phi_out[active_g] = np.minimum(phi_out[active_g], phi_cap_hi)
        return phi_out, mubar_out

    # ------------------------------------------------------------------
    # PASS 1 Warm-Start (3 steps at phi=0.2 if finite_c else 0.1) + Initial Dispersion
    # ------------------------------------------------------------------
    phi_ws_val = 0.2 if math.isfinite(c_huber) else 0.1
    phi_ws = np.full((G, K_grp), phi_ws_val, dtype=np.float64)
    for _ in range(3):
        if not np.any(valid_gene):
            break
        H_ws, g_ws, _, _, _ = _irls_sweep(beta, phi_ws, valid_gene, want_moments=False)
        for g in np.flatnonzero(valid_gene):
            gi = int(g)
            delta = _solve_spd_with_ridge_np(H_ws[gi], g_ws[gi], 1e-6)
            ms = _predictor_step(delta)
            if ms > 2.0:
                delta = delta * (2.0 / ms)
            beta[gi] += delta

    # Initial dispersion estimation + EB moderation
    if disp_method == "huber":
        phi_raw_group, mubar_group = _solve_streaming_phi(
            beta, None, None, valid_gene, use_h_ols=True, phi_cap_hi=4.0
        )
    else:
        _, _, smu2_0, sres_0, smu_0 = _irls_sweep(beta, phi_ws, valid_gene, want_moments=True)
        assert smu2_0 is not None and sres_0 is not None and smu_0 is not None
        phi_raw_group = np.full((G, K_grp), 0.1, dtype=np.float64)
        mubar_group = np.ones((G, K_grp), dtype=np.float64)
        inv_wk = 1.0 / np.maximum(W_k, 1e-30)
        phi_raw_group[valid_gene] = np.clip(
            sres_0[valid_gene] / np.maximum(smu2_0[valid_gene], 1e-12), 1e-4, 4.0
        )
        mubar_group[valid_gene] = np.maximum(smu_0[valid_gene] * inv_wk[None, :], 1e-4)

    phi_group = phi_raw_group.copy()
    _apply_eb_dispersion_moderation_np(phi_group, mubar_group, valid_gene, n_eff_k, _PRIOR_DF)

    # ------------------------------------------------------------------
    # Multi-Phase Damped IRLS + Dispersion Refresh (exact parity with `fit_nb_layout`)
    # ------------------------------------------------------------------
    converged = ~valid_gene
    n_iter = np.zeros(G, dtype=np.int64)
    phi_done = ~valid_gene

    def _run_irls_phase(iter_start: int, iter_end: int) -> None:
        for it in range(iter_start, iter_end + 1):
            act = valid_gene & (~converged)
            if not np.any(act):
                break
            H_it, g_it, _, _, _ = _irls_sweep(beta, phi_group, act, want_moments=False)
            for g in np.flatnonzero(act):
                gi = int(g)
                delta = _solve_spd_with_ridge_np(H_it[gi], g_it[gi], 1e-6)
                ms = _predictor_step(delta)
                if ms > 2.0:
                    delta = delta * (2.0 / ms)
                max_app = min(ms, 2.0)
                beta[gi] += delta
                n_iter[gi] = it
                if max_app < tol:
                    converged[gi] = True

    def _refresh_phi(damp: float, force_all: bool) -> None:
        nonlocal phi_raw_group, mubar_group, phi_group
        phi_prev = phi_group.copy()
        act_phi = valid_gene if force_all else (valid_gene & (~phi_done))
        if not np.any(act_phi):
            return
        if disp_method == "huber":
            H_cur, _, _, _, _ = _irls_sweep(beta, phi_prev, act_phi, want_moments=False)
            B_inv_cur = np.zeros((G, F, F), dtype=np.float64)
            for g in np.flatnonzero(act_phi):
                B_inv_cur[int(g)] = _invert_spd_with_ridge_np(H_cur[int(g)], 1e-8)
            p_new, mb_new = _solve_streaming_phi(
                beta, phi_prev, B_inv_cur, act_phi, use_h_ols=False, phi_cap_hi=20.0
            )
            phi_raw_group[act_phi] = p_new[act_phi]
            mubar_group[act_phi] = mb_new[act_phi]
        else:
            _, _, smu2_r, sres_r, smu_r = _irls_sweep(beta, phi_prev, act_phi, want_moments=True)
            assert smu2_r is not None and sres_r is not None and smu_r is not None
            inv_wk = 1.0 / np.maximum(W_k, 1e-30)
            phi_raw_group[act_phi] = np.clip(
                sres_r[act_phi] / np.maximum(smu2_r[act_phi], 1e-12), 1e-4, 20.0
            )
            mubar_group[act_phi] = np.maximum(smu_r[act_phi] * inv_wk[None, :], 1e-4)

        phi_group = phi_raw_group.copy()
        _apply_eb_dispersion_moderation_np(phi_group, mubar_group, valid_gene, n_eff_k, _PRIOR_DF)
        if damp < 1.0:
            w_old = 1.0 - damp
            for g in np.flatnonzero(valid_gene):
                gi = int(g)
                if (not force_all) and phi_done[gi]:
                    phi_group[gi] = phi_prev[gi]
                    continue
                lp_old = np.log(np.maximum(phi_prev[gi], 1e-4))
                lp_new = np.log(np.maximum(phi_group[gi], 1e-4))
                phi_group[gi] = np.clip(np.exp(w_old * lp_old + damp * lp_new), 1e-4, 20.0)
                max_dl = float(np.max(np.abs(lp_new - lp_old)))
                if (not force_all) and converged[gi] and max_dl < 1e-3:
                    phi_done[gi] = True
                else:
                    phi_done[gi] = False
                    converged[gi] = False
        else:
            phi_done[valid_gene] = False
            converged[valid_gene] = False

    first_end = min(int(max_iter), 5)
    if first_end >= 1:
        _run_irls_phase(1, first_end)
    if max_iter >= 6:
        _refresh_phi(0.7, True)
        phi_done[valid_gene] = False
        converged[valid_gene] = False
        _run_irls_phase(6, min(int(max_iter), 10))
    if max_iter >= 11:
        _refresh_phi(0.5, False)
        _run_irls_phase(11, min(int(max_iter), 15))
    if max_iter >= 16:
        _refresh_phi(0.5, False)
        _run_irls_phase(16, min(int(max_iter), 20))
    if max_iter >= 21:
        _refresh_phi(0.5, False)
        _run_irls_phase(21, int(max_iter))

    # ------------------------------------------------------------------
    # Exact Final Global Bread Inverse `B_inv` + Single CR2 & Stefanski-Boos Pass
    # ------------------------------------------------------------------
    # Finding #1 (N1): Only converged IRLS fits enter CR2, EB, donor scores, and exact/SPA inference.
    valid_conv = valid_gene & converged
    H_final = np.zeros((G, F, F), dtype=np.float64)
    B_inv_final = np.zeros((G, F, F), dtype=np.float64)
    if np.any(valid_conv):
        H_final, _, _, _, _ = _irls_sweep(beta, phi_group, valid_conv, want_moments=False)
        for g in np.flatnonzero(valid_conv):
            B_inv_final[int(g)] = _invert_spd_with_ridge_np(H_final[int(g)], 1e-8)

    # Classify exact randomization group from Pass-1 sufficient statistics (zero O(N) RAM)
    rand_info = _classify_streaming_cell_randomization_design(
        n_total=n_total,
        P_clusters=P_clusters,
        cl_counts=cl_counts,
        dx_sum_cl=dx_sum_cl,
        x_anchor=x_anchor,
        dinfo=dinfo,
        G_rot_cl=G_rot_cl,
        uniq_x_rot=uniq_x_rot,
    )
    r_kind = str(rand_info["kind"])

    finite_c = math.isfinite(c_huber)
    use_sb = bool(stefanski_boos) and finite_c and (disp_method == "huber")

    A_acc = np.zeros((G, P_clusters, F, F), dtype=np.float64)
    score_acc = np.zeros((G, P_clusters, F), dtype=np.float64)
    M_mod_acc = np.zeros((G, F, F), dtype=np.float64)
    A_pois_acc = np.zeros((G, F, F), dtype=np.float64)
    sum_mu_acc = np.zeros(G, dtype=np.float64)
    min_mu_acc = np.full(G, np.inf, dtype=np.float64)
    within_range_u8 = np.ones(G, dtype=np.uint8)

    # Zero-O(N)-RAM streaming empty-arm separation state (exact equivalent of `empty_arm_direction`)
    W_q_sep = dinfo["W_q"]
    r_sep = int(W_q_sep.shape[1])
    pos_full_sep = (~valid_gene) | (gene_nnz_tot >= n_total) | (r_sep == 0)
    pos_basis_sep: list[list[np.ndarray]] = [[] for _ in range(G)]
    sum_q_tot_sep = np.zeros(r_sep, dtype=np.float64)
    sum_q_pos_sep = np.zeros((G, r_sep), dtype=np.float64) if (r_sep > 0 and not bool(np.all(pos_full_sep))) else None

    # Arm-blind / donor-local null accumulators populated inside the CR2 pass (zero extra passes)
    off_shift_null = float(mean_log_lib) if has_explicit_logoff else 0.0
    Y_donor_null = np.zeros((G, P_clusters), dtype=np.float64) if r_kind == "donor_two_arm" else None
    E_donor_null = np.zeros(P_clusters, dtype=np.float64) if r_kind == "donor_two_arm" else None
    Y_pair_flat = np.zeros((G, 2 * P_clusters), dtype=np.float64) if r_kind == "within_donor_paired" else None
    E_pair_flat = np.zeros(2 * P_clusters, dtype=np.float64) if r_kind == "within_donor_paired" else None
    pair_arm_counts = np.zeros((P_clusters, 2), dtype=np.int64) if r_kind == "within_donor_paired" else None
    two_arm_pure_ok = True
    pair_binary_ok = True
    tmp_pb_buf: np.ndarray | None = None
    if lib is not None:
        if r_kind == "donor_two_arm":
            tmp_pb_buf = np.zeros((G, P_clusters), dtype=np.float64)
        elif r_kind == "within_donor_paired":
            tmp_pb_buf = np.zeros((G, 2 * P_clusters), dtype=np.float64)

    sb_bufs: dict[str, np.ndarray] | None = None
    if use_sb and np.any(valid_conv):
        sb_bufs = {
            "abp": np.zeros((G, K_grp, F), dtype=np.float64),
            "apb": np.zeros((G, K_grp, F), dtype=np.float64),
            "hpp_nb": np.zeros((G, K_grp), dtype=np.float64),
            "hpp_emp": np.zeros((G, K_grp), dtype=np.float64),
            "sum_psi": np.zeros((G, K_grp), dtype=np.float64),
            "cl_psi": np.zeros((G, P_clusters, K_grp), dtype=np.float64),
            "gsum": np.zeros((G, K_grp, F, F), dtype=np.float64),
            "hh_dwp": np.zeros((G, K_grp), dtype=np.float64),
            "mbw_dwp": np.zeros((G, K_grp, F, F), dtype=np.float64),
            "hh_dwe_x": np.zeros((G, K_grp, F), dtype=np.float64),
        }
        tbw_bytes = int(G) * int(F) * int(F) * int(F) * 8
        if F <= 32 and tbw_bytes <= 64 * 1024 * 1024:
            sb_bufs["tbw_dwe"] = np.zeros((G, F, F, F), dtype=np.float64)

    valid_u8 = np.ascontiguousarray(valid_conv, dtype=np.uint8)
    beta_c = np.ascontiguousarray(beta, dtype=np.float64)
    phi_c = np.ascontiguousarray(phi_group, dtype=np.float64)
    b_inv_c = np.ascontiguousarray(B_inv_final, dtype=np.float64)
    grp_n_tot_f = np.ascontiguousarray(grp_counts, dtype=np.float64)

    sb_pk: dict[str, np.ndarray] | None = None
    phi_pk_cr2: np.ndarray | None = None
    if (
        sb_bufs is not None
        and w_per_cl_eff is not None
        and use_native_pk_cr2
        and lib is not None
        and pk_lut is not None
    ):
        sb_pk = {
            "abp": np.zeros((G, M_pk, F), dtype=np.float64),
            "apb": np.zeros((G, M_pk, F), dtype=np.float64),
            "hpp_nb": np.zeros((G, M_pk), dtype=np.float64),
            "hpp_emp": np.zeros((G, M_pk), dtype=np.float64),
            "sum_psi": np.zeros((G, M_pk), dtype=np.float64),
            "cl_psi": np.zeros((G, P_clusters, M_pk), dtype=np.float64),
            "gsum": np.zeros((G, M_pk, F, F), dtype=np.float64),
            "hh_dwp": np.zeros((G, M_pk), dtype=np.float64),
            "mbw_dwp": np.zeros((G, M_pk, F, F), dtype=np.float64),
            "hh_dwe_x": np.zeros((G, M_pk, F), dtype=np.float64),
        }
        phi_pk_cr2 = np.ascontiguousarray(phi_c[:, pk_k], dtype=np.float64)

    if np.any(valid_gene):
        n_passes += 1
        for ch_csr, X_rot_c, log_off_c, h_w_c, _, cl_c, grp_c in _iter_prepared_chunks():
            n_c = int(ch_csr.shape[1])

            # Streaming empty-arm basis update (only touches genes not yet spanning rank r_sep)
            if sum_q_pos_sep is not None and not bool(np.all(pos_full_sep)):
                Q_c = X_rot_c @ W_q_sep
                sum_q_tot_sep += np.sum(Q_c, axis=0)
                indptr_s = np.asarray(ch_csr.indptr, dtype=np.int64)
                indices_s = np.asarray(ch_csr.indices, dtype=np.int32)
                data_s = np.asarray(ch_csr.data, dtype=np.float64)
                for gi in np.flatnonzero(~pos_full_sep):
                    gi_i = int(gi)
                    s0, s1 = int(indptr_s[gi_i]), int(indptr_s[gi_i + 1])
                    if s1 <= s0:
                        continue
                    vals_g = data_s[s0:s1]
                    cols_g = indices_s[s0:s1]
                    pos_m = (vals_g > 0.0) & np.isfinite(vals_g)
                    if not np.any(pos_m):
                        continue
                    pos_cols = np.unique(cols_g[pos_m])
                    q_pos = Q_c[pos_cols]
                    sum_q_pos_sep[gi_i] += np.sum(q_pos, axis=0)
                    basis_g = pos_basis_sep[gi_i]
                    for row_q in q_pos:
                        v_q = row_q.copy()
                        for _ in range(2):
                            for bv in basis_g:
                                v_q -= float(np.dot(v_q, bv)) * bv
                        nrm = float(np.linalg.norm(v_q))
                        if nrm > 1e-10:
                            basis_g.append(v_q / nrm)
                            if len(basis_g) >= r_sep:
                                pos_full_sep[gi_i] = True
                                break

            # Arm-blind / donor-local null sufficient statistics (zero extra passes)
            if r_kind == "donor_two_arm" and Y_donor_null is not None and E_donor_null is not None:
                if two_arm_pure_ok:
                    u_chunk_2 = X_rot_c @ rand_info["v_c"]
                    u_exp_2 = np.where(
                        rand_info["donor_arm"][cl_c] == 1,
                        float(rand_info["u_hi"]),
                        float(rand_info["u_lo"]),
                    )
                    if not bool(np.all(np.abs(u_chunk_2 - u_exp_2) <= float(rand_info["u_tol"]))):
                        two_arm_pure_ok = False
                exp_off_c = np.exp(np.clip(log_off_c - off_shift_null, -50.0, 50.0))
                E_donor_null += np.bincount(cl_c, weights=exp_off_c, minlength=P_clusters)
                if lib is not None and tmp_pb_buf is not None:
                    tmp_pb_buf.fill(0.0)
                    indptr_n, indices_n, data_n = _csr_c_buffers(ch_csr)
                    rc_pb = lib.quickmaffs_pseudobulk_csr_f64(
                        indptr_n.ctypes.data_as(c_i64_p),
                        indices_n.ctypes.data_as(c_i32_p),
                        data_n.ctypes.data_as(c_f64_p),
                        G, n_c, cl_c.ctypes.data_as(c_i32_p), P_clusters,
                        tmp_pb_buf.ctypes.data_as(c_f64_p),
                    )
                    if rc_pb != 0:
                        raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status {rc_pb}.")
                    Y_donor_null += tmp_pb_buf
                else:
                    Y_donor_null += _csr_aggregate_cols(ch_csr, cl_c, P_clusters)
            elif r_kind == "within_donor_paired" and Y_pair_flat is not None and E_pair_flat is not None and pair_arm_counts is not None:
                u_chunk = X_rot_c @ rand_info["v_c"]
                u_lo_r = float(rand_info["u_lo"])
                u_hi_r = float(rand_info["u_hi"])
                u_tol_r = float(rand_info["u_tol"])
                if not bool(np.all((np.abs(u_chunk - u_lo_r) <= u_tol_r) | (np.abs(u_chunk - u_hi_r) <= u_tol_r))):
                    pair_binary_ok = False
                cell_arm_c = (u_chunk > float(rand_info["u_mid"])).astype(np.int32)
                pair_slot_c = np.ascontiguousarray(cl_c * 2 + cell_arm_c, dtype=np.int32)
                cnt_ps = np.bincount(pair_slot_c, minlength=2 * P_clusters)
                pair_arm_counts += cnt_ps.reshape(P_clusters, 2)
                exp_off_c = np.exp(np.clip(log_off_c - off_shift_null, -50.0, 50.0))
                E_pair_flat += np.bincount(pair_slot_c, weights=exp_off_c, minlength=2 * P_clusters)
                if lib is not None and tmp_pb_buf is not None:
                    tmp_pb_buf.fill(0.0)
                    indptr_n, indices_n, data_n = _csr_c_buffers(ch_csr)
                    rc_pb = lib.quickmaffs_pseudobulk_csr_f64(
                        indptr_n.ctypes.data_as(c_i64_p),
                        indices_n.ctypes.data_as(c_i32_p),
                        data_n.ctypes.data_as(c_f64_p),
                        G, n_c, pair_slot_c.ctypes.data_as(c_i32_p), 2 * P_clusters,
                        tmp_pb_buf.ctypes.data_as(c_f64_p),
                    )
                    if rc_pb != 0:
                        raise RuntimeError(f"quickmaffs_pseudobulk_csr_f64 failed with status {rc_pb}.")
                    Y_pair_flat += tmp_pb_buf
                else:
                    Y_pair_flat += _csr_aggregate_cols(ch_csr, pair_slot_c, 2 * P_clusters)

            if np.any(valid_conv):
                cw_c = None if w_per_cl_eff is None else w_per_cl_eff[cl_c]
                obs_w_c = h_w_c if cw_c is None else np.ascontiguousarray(h_w_c * cw_c, dtype=np.float64)
                if lib is not None and (cw_c is None or sb_bufs is None):
                    indptr, indices, data = _csr_c_buffers(ch_csr)
                    rc = lib.quickmaffs_csr_cr2_chunk_accum_f64(
                        indptr.ctypes.data_as(c_i64_p),
                        indices.ctypes.data_as(c_i32_p),
                        data.ctypes.data_as(c_f64_p),
                        X_rot_c.ctypes.data_as(c_f64_p),
                        log_off_c.ctypes.data_as(c_f64_p),
                        obs_w_c.ctypes.data_as(c_f64_p),
                        cl_c.ctypes.data_as(c_i32_p),
                        grp_c.ctypes.data_as(c_i32_p) if K_grp > 1 else null_i32,
                        grp_n_tot_f.ctypes.data_as(c_f64_p),
                        beta_c.ctypes.data_as(c_f64_p),
                        phi_c.ctypes.data_as(c_f64_p),
                        b_inv_c.ctypes.data_as(c_f64_p),
                        valid_u8.ctypes.data_as(c_u8_p),
                        G, n_c, F, P_clusters, K_grp,
                        float(c_huber), _C_DISP,
                        1 if fast_moments else 0,
                        int(n_threads),
                        A_acc.ctypes.data_as(c_f64_p),
                        score_acc.ctypes.data_as(c_f64_p),
                        M_mod_acc.ctypes.data_as(c_f64_p),
                        A_pois_acc.ctypes.data_as(c_f64_p),
                        sum_mu_acc.ctypes.data_as(c_f64_p),
                        min_mu_acc.ctypes.data_as(c_f64_p),
                        within_range_u8.ctypes.data_as(c_u8_p),
                        sb_bufs["abp"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["apb"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["hpp_nb"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["hpp_emp"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["sum_psi"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["cl_psi"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["gsum"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["hh_dwp"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["mbw_dwp"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["hh_dwe_x"].ctypes.data_as(c_f64_p) if sb_bufs is not None else null_f64,
                        sb_bufs["tbw_dwe"].ctypes.data_as(c_f64_p)
                        if (sb_bufs is not None and "tbw_dwe" in sb_bufs)
                        else null_f64,
                    )
                    if rc != 0:
                        raise RuntimeError(f"quickmaffs_csr_cr2_chunk_accum_f64 failed with status {rc}.")
                elif lib is not None and sb_pk is not None and phi_pk_cr2 is not None and pk_lut is not None:
                    pk_c = np.ascontiguousarray(pk_lut[cl_c, grp_c], dtype=np.int32)
                    indptr, indices, data = _csr_c_buffers(ch_csr)
                    rc = lib.quickmaffs_csr_cr2_chunk_accum_f64(
                        indptr.ctypes.data_as(c_i64_p),
                        indices.ctypes.data_as(c_i32_p),
                        data.ctypes.data_as(c_f64_p),
                        X_rot_c.ctypes.data_as(c_f64_p),
                        log_off_c.ctypes.data_as(c_f64_p),
                        obs_w_c.ctypes.data_as(c_f64_p),
                        cl_c.ctypes.data_as(c_i32_p),
                        pk_c.ctypes.data_as(c_i32_p) if M_pk > 1 else null_i32,
                        pk_neff.ctypes.data_as(c_f64_p),
                        beta_c.ctypes.data_as(c_f64_p),
                        phi_pk_cr2.ctypes.data_as(c_f64_p),
                        b_inv_c.ctypes.data_as(c_f64_p),
                        valid_u8.ctypes.data_as(c_u8_p),
                        G, n_c, F, P_clusters, M_pk,
                        float(c_huber), _C_DISP,
                        1 if fast_moments else 0,
                        int(n_threads),
                        A_acc.ctypes.data_as(c_f64_p),
                        score_acc.ctypes.data_as(c_f64_p),
                        M_mod_acc.ctypes.data_as(c_f64_p),
                        A_pois_acc.ctypes.data_as(c_f64_p),
                        sum_mu_acc.ctypes.data_as(c_f64_p),
                        min_mu_acc.ctypes.data_as(c_f64_p),
                        within_range_u8.ctypes.data_as(c_u8_p),
                        sb_pk["abp"].ctypes.data_as(c_f64_p),
                        sb_pk["apb"].ctypes.data_as(c_f64_p),
                        sb_pk["hpp_nb"].ctypes.data_as(c_f64_p),
                        sb_pk["hpp_emp"].ctypes.data_as(c_f64_p),
                        sb_pk["sum_psi"].ctypes.data_as(c_f64_p),
                        sb_pk["cl_psi"].ctypes.data_as(c_f64_p),
                        sb_pk["gsum"].ctypes.data_as(c_f64_p),
                        sb_pk["hh_dwp"].ctypes.data_as(c_f64_p),
                        sb_pk["mbw_dwp"].ctypes.data_as(c_f64_p),
                        sb_pk["hh_dwe_x"].ctypes.data_as(c_f64_p),
                        sb_bufs["tbw_dwe"].ctypes.data_as(c_f64_p)
                        if (sb_bufs is not None and "tbw_dwe" in sb_bufs)
                        else null_f64,
                    )
                    if rc != 0:
                        raise RuntimeError(f"quickmaffs_csr_cr2_chunk_accum_f64 (weighted) failed with status {rc}.")
                else:
                    within_range_b = within_range_u8.astype(bool)
                    _cr2_chunk_accum_python(
                        ch_csr, X_rot_c, log_off_c, obs_w_c, cl_c, grp_c, grp_n_tot_f,
                        beta_c, phi_c, b_inv_c, valid_conv, float(c_huber), _C_DISP,
                        A_acc, score_acc, M_mod_acc, A_pois_acc, sum_mu_acc, min_mu_acc,
                        within_range_b, sb_bufs,
                        disp_w_c=cw_c,
                        group_w_total=(W_k if cw_c is not None else None),
                        group_n_eff=(n_eff_k if cw_c is not None else None),
                    )
                    within_range_u8 = within_range_b.astype(np.uint8)

        if sb_pk is not None and sb_bufs is not None:
            sb_bufs["cl_psi"][:, pk_p, pk_k] = sb_pk["sum_psi"] * pk_w[None, :]
            for k_i in range(K_grp):
                mk = pk_k == k_i
                if np.any(mk):
                    sb_bufs["abp"][:, k_i, :] = np.sum(sb_pk["abp"][:, mk, :], axis=1)
                    sb_bufs["mbw_dwp"][:, k_i, :, :] = np.sum(sb_pk["mbw_dwp"][:, mk, :, :], axis=1)
                    sb_bufs["apb"][:, k_i, :] = np.einsum("p,gpf->gf", pk_w[mk], sb_pk["apb"][:, mk, :])
                    sb_bufs["hpp_nb"][:, k_i] = sb_pk["hpp_nb"][:, mk] @ pk_w[mk]
                    sb_bufs["hpp_emp"][:, k_i] = sb_pk["hpp_emp"][:, mk] @ pk_w[mk]
                    sb_bufs["sum_psi"][:, k_i] = sb_pk["sum_psi"][:, mk] @ pk_w[mk]
                    sb_bufs["gsum"][:, k_i, :, :] = np.einsum("p,gpij->gij", pk_hat_scale[mk], sb_pk["gsum"][:, mk, :, :])
                    sb_bufs["hh_dwp"][:, k_i] = sb_pk["hh_dwp"][:, mk] @ pk_hat_scale[mk]
                    sb_bufs["hh_dwe_x"][:, k_i, :] = np.einsum("p,gpf->gf", pk_hat_scale[mk], sb_pk["hh_dwe_x"][:, mk, :])

    if r_kind == "donor_two_arm" and not two_arm_pure_ok:
        r_kind = "unsupported"
        rand_info = {
            "kind": "unsupported",
            "note": "Two-arm donor design failed strict per-cell purity verification.",
        }
    elif r_kind == "within_donor_paired" and pair_arm_counts is not None:
        if (not pair_binary_ok) or (not bool(np.all((pair_arm_counts[:, 0] >= 1) & (pair_arm_counts[:, 0] == pair_arm_counts[:, 1])))):
            r_kind = "unsupported"
            rand_info = {"kind": "unsupported", "note": "Within-donor contrast failed strict balanced binary verification."}

    # Finalize exact empty-arm separation check for any gene whose positive rows had rank < r_sep
    empty_arm_sep = np.zeros(G, dtype=bool)
    cand_empty = np.flatnonzero((~pos_full_sep) & valid_gene)
    if cand_empty.size > 0 and sum_q_pos_sep is not None:
        dirs_empty: list[tuple[int, np.ndarray]] = []
        for gi in cand_empty:
            gi_i = int(gi)
            d_vec = sum_q_tot_sep - sum_q_pos_sep[gi_i]
            for bv in pos_basis_sep[gi_i]:
                d_vec = d_vec - float(np.dot(d_vec, bv)) * bv
            if float(np.linalg.norm(d_vec)) > 1e-12:
                dirs_empty.append((gi_i, d_vec))
        if dirs_empty:
            if uniq_x_rot is not None:
                Q_u = uniq_x_rot @ W_q_sep
                for gi_i, d_vec in dirs_empty:
                    eta_u = Q_u @ d_vec
                    lo_e = min(0.0, float(np.min(eta_u)))
                    hi_e = max(0.0, float(np.max(eta_u)))
                    if hi_e > 1e-9 and lo_e >= -1e-8 * hi_e:
                        empty_arm_sep[gi_i] = True
            else:
                n_dirs = len(dirs_empty)
                D_all = np.column_stack([d_vec for _, d_vec in dirs_empty])
                lo_arr = np.zeros(n_dirs, dtype=np.float64)
                hi_arr = np.zeros(n_dirs, dtype=np.float64)
                n_passes += 1
                for _, X_rot_c, _, _, _, _, _ in _iter_prepared_chunks():
                    Q_c = X_rot_c @ W_q_sep
                    for b0 in range(0, n_dirs, 64):
                        b1 = min(b0 + 64, n_dirs)
                        eta_blk = Q_c @ D_all[:, b0:b1]
                        lo_arr[b0:b1] = np.minimum(lo_arr[b0:b1], np.min(eta_blk, axis=0))
                        hi_arr[b0:b1] = np.maximum(hi_arr[b0:b1], np.max(eta_blk, axis=0))
                for idx_e, (gi_i, _) in enumerate(dirs_empty):
                    if hi_arr[idx_e] > 1e-9 and lo_arr[idx_e] >= -1e-8 * hi_arr[idx_e]:
                        empty_arm_sep[gi_i] = True

    within_range = within_range_u8.astype(bool)

    # ------------------------------------------------------------------
    # Assemble Exact Bell-McCaffrey CR2, Stefanski-Boos, Global EB & DonorEvidence
    # ------------------------------------------------------------------
    total_energy = energy_pos + energy_neg
    design_rep = design_rep_cl and (max_lev_energy <= 0.5 * total_energy)
    side_thresh = 1e-12 * total_energy
    arm_supports: list[float] = []
    if energy_pos > side_thresh:
        arm_supports.append((mass_pos * mass_pos) / energy_pos)
    if energy_neg > side_thresh:
        arm_supports.append((mass_neg * mass_neg) / energy_neg)
    small_arm = min(arm_supports, default=float(n_total))
    large_arm = max(arm_supports, default=0.0)
    arm_eff = np.full(K_grp, np.inf, dtype=np.float64)
    for kk in range(K_grp):
        ak = np.inf
        if grp_ep[kk] > 0.0 and energy_pos > side_thresh:
            sh = grp_ep[kk] / energy_pos
            if sh > 1e-6:
                ak = min(ak, ((grp_mp[kk] ** 2) / grp_ep[kk]) / sh)
        if grp_en[kk] > 0.0 and energy_neg > side_thresh:
            sh = grp_en[kk] / energy_neg
            if sh > 1e-6:
                ak = min(ak, ((grp_mn[kk] ** 2) / grp_en[kk]) / sh)
        arm_eff[kk] = ak
    if not np.any(np.isfinite(arm_eff)):
        arm_eff[:] = small_arm

    var_sand = np.full(G, 1e12, dtype=np.float64)
    model_var_raw = np.full(G, 1e-18, dtype=np.float64)
    poisson_var = np.zeros(G, dtype=np.float64)
    df_raw = np.ones(G, dtype=np.float64)
    max_cl_lev = np.zeros(G, dtype=np.float64)
    mean_mu = sum_mu_acc / float(n_total)
    cluster_replicated = np.zeros(G, dtype=bool)
    is_separated = empty_arm_sep.copy()
    lfc_unit = np.zeros(G, dtype=np.float64)

    orth_soa = np.zeros((P_clusters, G), dtype=np.float64)
    prec_soa = np.zeros((P_clusters, G), dtype=np.float64)
    e_cr2_soa = np.zeros((P_clusters, G), dtype=np.float64)

    want_gram = (eb_mode == "matrix_eb") and (2 <= P_clusters <= 8192)
    score_gram_sum = np.zeros((P_clusters, P_clusters), dtype=np.float64) if want_gram else None
    score_gram_diag_norm = 0.0
    score_gram_n_genes = 0

    for g in np.flatnonzero(valid_conv):
        gi = int(g)
        H_g = np.sum(A_acc[gi], axis=0)
        H_g = 0.5 * (H_g + H_g.T)
        B_g = _invert_spd_with_ridge_np(H_g, 1e-8)
        v_g = B_g @ c_unit
        M_mod_g = 0.5 * (M_mod_acc[gi] + M_mod_acc[gi].T)
        model_var_raw[gi] = max(float(v_g @ M_mod_g @ v_g), 1e-18)

        A_p_g = 0.5 * (A_pois_acc[gi] + A_pois_acc[gi].T)
        v_pois = _solve_spd_with_ridge_np(A_p_g, c_unit, 0.0)
        poisson_var[gi] = max(float(np.dot(c_unit, v_pois)), 0.0)

        lfc_nat_u = float(np.dot(beta[gi], c_unit))
        lfc_unit[gi] = lfc_nat_u * _INV_LN2
        if not within_range[gi]:
            converged[gi] = False
            continue
        if min_mu_acc[gi] < 1e-3 or empty_arm_sep[gi]:
            # Finding #2: Streaming omits native Firth refit; neutralize separated rows rather than
            # fabricating unpenalized boundary Wald/CR2 p-values.
            is_separated[gi] = True
            cluster_replicated[gi] = False
            var_sand[gi] = 1e12
            df_raw[gi] = 1.0
            continue

        # Exact full (F+K)x(F+K) Schur-complement Stefanski-Boos
        sb_active = False
        v_tilde = v_g.copy()
        s_k_vec = np.zeros(K_grp, dtype=np.float64)
        abp_g = np.zeros((K_grp, F), dtype=np.float64)
        mean_psi_g = np.zeros(K_grp, dtype=np.float64)

        if sb_bufs is not None:
            a_tilde = H_g.copy()
            a_tilde[np.arange(F), np.arange(F)] += 1e-8
            abp_g = sb_bufs["abp"][gi].copy()
            direct_beta = np.zeros((K_grp, F), dtype=np.float64)
            active_groups: list[int] = []

            for k in range(K_grp):
                nk_eff = float(n_eff_k[k])
                wt_k = float(W_k[k])
                if grp_counts[k] < 2 or wt_k <= 0.0:
                    continue
                inv_wk = 1.0 / wt_k
                w_emp = nk_eff / (nk_eff + 20.0)
                w_nb = 1.0 - w_emp
                sum_nb = float(sb_bufs["hpp_nb"][gi, k])
                sum_emp = float(sb_bufs["hpp_emp"][gi, k])
                h_pp_nb = sum_nb * inv_wk
                h_pp_blend = (w_nb * sum_nb + w_emp * sum_emp) * inv_wk
                h_pp = max(h_pp_blend, 0.20 * h_pp_nb) if (h_pp_nb > 1e-4) else 0.0
                mean_psi_g[k] = float(sb_bufs["sum_psi"][gi, k]) * inv_wk
                direct_beta[k] = sb_bufs["apb"][gi, k] * inv_wk

                w_prior = (_PRIOR_DF / (_PRIOR_DF + max(nk_eff - 1.0, 1.0))) if (nk_eff < 100.0 and _PRIOR_DF > 0.0) else 0.0
                prk = float(phi_raw_group[gi, k])
                pk = float(phi_group[gi, k])
                bnd_ok = (prk > 1e-4) and (prk < 20.0) and (h_pp_nb > 1e-3) and (h_pp > 1e-6)
                jac = (1.0 - w_prior) * (pk / max(prk, 1e-4))
                s_k_vec[k] = (jac / h_pp) if bnd_ok else 0.0
                if s_k_vec[k] > 0.0:
                    active_groups.append(k)

            na = len(active_groups)
            if na > 0:
                system = np.eye(na, dtype=np.float64)
                for q_i, k in enumerate(active_groups):
                    G_k = sb_bufs["gsum"][gi, k]
                    for col_i, k_col in enumerate(active_groups):
                        g_phi = (float(sb_bufs["hh_dwp"][gi, k]) if (k_col == k) else 0.0) - float(
                            np.sum(G_k * sb_bufs["mbw_dwp"][gi, k_col])
                        )
                        system[col_i, q_i] -= s_k_vec[k] * g_phi
                    if "tbw_dwe" in sb_bufs:
                        g_eta_x = sb_bufs["hh_dwe_x"][gi, k] - np.einsum(
                            "rs,rsj->j", G_k, sb_bufs["tbw_dwe"][gi]
                        )
                        direct_beta[k] -= g_eta_x

                try:
                    abp_act = abp_g[active_groups, :]  # (na, F)
                    sol_act = np.linalg.solve(system, abp_act)
                    if np.all(np.isfinite(sol_act)):
                        abp_g[active_groups, :] = sol_act
                        for k in active_groups:
                            a_tilde -= s_k_vec[k] * np.outer(abp_g[k], direct_beta[k])
                    else:
                        s_k_vec[:] = 0.0
                except np.linalg.LinAlgError:
                    s_k_vec[:] = 0.0

            try:
                vt_cand = np.linalg.solve(a_tilde.T, c_unit)
                if np.all(np.isfinite(vt_cand)) and float(np.dot(vt_cand, vt_cand)) <= 100.0 * max(
                    float(np.dot(v_g, v_g)), 1e-24
                ):
                    v_tilde = vt_cand
                    sb_active = True
            except np.linalg.LinAlgError:
                pass

        # Exact O(P F^2 + F^3) Full-Matrix Bell-McCaffrey CR2 + Pustejovsky-Tipton df_BM
        ev_h, U_h = np.linalg.eigh(H_g)
        d_max = float(np.max(ev_h))
        replicated = math.isfinite(d_max) and (d_max > 1e-30) and design_rep
        tol_rank = 1e-12 * d_max
        if replicated:
            null_h = ev_h <= tol_rank
            if np.any(null_h):
                proj_n = U_h[:, null_h].T @ c_unit
                if float(np.dot(proj_n, proj_n)) > 1e-16 * max(float(np.dot(c_unit, c_unit)), 1e-30):
                    replicated = False

        if replicated:
            pos_h = ev_h > tol_rank
            sq_h = np.where(pos_h, np.sqrt(np.maximum(ev_h, 0.0)), 0.0)
            inv_sq_h = np.where(pos_h, 1.0 / np.sqrt(np.maximum(ev_h, 1e-30)), 0.0)
            B_half = (U_h * inv_sq_h[None, :]) @ U_h.T
            H_half = (U_h * sq_h[None, :]) @ U_h.T
            v_w = B_half @ c_unit
            v_sb = (H_half @ v_tilde) if sb_active else v_w
            v_norm2 = float(np.dot(v_w, v_w))
            if not (v_norm2 > 1e-30):
                replicated = False

        if not replicated:
            cluster_replicated[gi] = False
            var_sand[gi] = 1e12
            df_raw[gi] = 1.0
            continue

        sum_z2 = 0.0
        tr_k = 0.0
        sum_ab2 = 0.0
        sum_ab_b2 = 0.0
        n_active_cl = 0
        G_sum = np.zeros((F, F), dtype=np.float64)
        s_p_vec = np.zeros(P_clusters, dtype=np.float64)
        h_share = np.zeros(P_clusters, dtype=np.float64)
        e_fit_p = np.zeros(P_clusters, dtype=np.float64)

        for p_idx in range(P_clusters):
            M_p = A_acc[gi, p_idx]
            g_p = score_acc[gi, p_idx].copy()
            if sb_active and sb_bufs is not None:
                for k in range(K_grp):
                    if s_k_vec[k] > 0.0 and W_k[k] > 0.0:
                        cl_psi = float(sb_bufs["cl_psi"][gi, p_idx, k]) - float(w_pk_tot[p_idx, k]) * mean_psi_g[k]
                        if cl_psi != 0.0:
                            g_p += (-(s_k_vec[k] / float(W_k[k])) * cl_psi) * abp_g[k]

            bg_p = B_half @ g_p
            has_w = bool(np.any(np.diag(M_p) > 0.0))
            if not has_w:
                s_p = float(np.dot(v_sb, bg_p))
                s_p_vec[p_idx] = s_p
                e_fit_p[p_idx] = s_p
                sum_z2 += s_p * s_p
                continue

            S_p = B_half @ M_p @ B_half
            S_p = 0.5 * (S_p + S_p.T)
            lam_p, Q_p = np.linalg.eigh(S_p)
            vt = Q_p.T @ v_w
            vsb_t = Q_p.T @ v_sb
            bg_t = Q_p.T @ bg_p

            coupled_p = (vt * vt) > 1e-8 * v_norm2
            eig_c_p = float(np.max(np.where(coupled_p, np.maximum(lam_p, 0.0), 0.0)))
            if eig_c_p > max_cl_lev[gi]:
                max_cl_lev[gi] = eig_c_p

            is_unit = lam_p >= 1.0 - 1e-6
            proj_unit_sq = float(np.sum(vt[is_unit] ** 2)) if np.any(is_unit) else 0.0
            if proj_unit_sq > 1e-8 * v_norm2:
                replicated = False
                break
            cl_info = float(np.sum(np.maximum(lam_p, 0.0) * (vt * vt)))
            if eig_c_p > 0.99 and cl_info > 0.5 * v_norm2:
                replicated = False
                break
            if cl_info > 1e-30 * v_norm2:
                n_active_cl += 1
            h_share[p_idx] = cl_info / v_norm2

            lj = np.clip(lam_p, 0.0, 1.0 - 1e-12)
            inv_s = np.where(is_unit, 0.0, 1.0 / np.sqrt(1.0 - lj))
            d_sb = np.where(is_unit, 1.0 if sb_active else 0.0, inv_s)
            s_p = float(np.sum(d_sb * vsb_t * bg_t))
            s_p_vec[p_idx] = s_p
            e_fit_p[p_idx] = float(np.dot(v_sb, bg_p))
            sum_z2 += s_p * s_p

            aj = inv_s * vt
            bj = lj * aj
            ab = float(np.dot(aj, bj))
            b2 = float(np.dot(bj, bj))
            tr_k += ab - b2
            sum_ab2 += ab * ab
            sum_ab_b2 += ab * b2
            b_p = Q_p @ bj
            G_sum += np.outer(b_p, b_p)

        if replicated:
            g_frob2 = float(np.sum(G_sum * G_sum))
            tr_k2 = max(sum_ab2 - 2.0 * sum_ab_b2 + g_frob2, 0.0)
            df_g = (tr_k * tr_k) / tr_k2 if (tr_k > 1e-30 and tr_k2 > 1e-30) else 0.0
            replicated = (n_active_cl >= 2) and (df_g >= 1.0 - 1e-5)
        else:
            df_g = 0.0

        if not replicated:
            cluster_replicated[gi] = False
            var_sand[gi] = 1e12
            df_raw[gi] = 1.0
        else:
            cluster_replicated[gi] = True
            var_sand[gi] = max(sum_z2, 1e-6 * model_var_raw[gi])
            df_raw[gi] = float(np.clip(df_g, 1.0, max(float(P_clusters - 1), 1.0)))

            # Populate DonorEvidence scores (in physical log2 units)
            hs_tot = float(np.sum(h_share))
            if hs_tot > 1e-12:
                h_share /= hs_tot
            lfc_phys = lfc_unit[gi] * contrast_scale
            e_fit_log2 = e_fit_p * (contrast_scale * _INV_LN2)
            e_fit_log2 -= float(np.sum(e_fit_log2)) * h_share
            orth_soa[:, gi] = h_share * lfc_phys + e_fit_log2
            e_cr2_soa[:, gi] = s_p_vec * (contrast_scale * _INV_LN2)
            vm_phys_log2 = max(model_var_raw[gi] * (contrast_scale * _INV_LN2) ** 2, 1e-18)
            prec_soa[:, gi] = h_share / vm_phys_log2

            if score_gram_sum is not None and (not is_separated[gi]) and np.all(np.isfinite(s_p_vec)):
                z_g = s_p_vec - float(np.mean(s_p_vec))
                nrm2 = float(np.dot(z_g, z_g))
                ref_v = max(var_sand[gi], model_var_raw[gi])
                if math.isfinite(nrm2) and nrm2 > 0.0 and nrm2 > 1e-24 * ref_v:
                    z_u = z_g / math.sqrt(nrm2)
                    score_gram_sum += np.outer(z_u, z_u)
                    score_gram_diag_norm += 1.0
                    score_gram_n_genes += 1

    # Physical-scale outputs before global EB moderation
    # Require convergence AND non-separation (Findings #1 and #2)
    testable = valid_gene & converged & cluster_replicated & (~is_separated)
    if np.any(is_separated) and (not _suppress_sep_warning):
        warnings.warn(
            f"run_streaming_cell_cr2 detected {int(np.sum(is_separated))} boundary-separated gene(s) "
            "(flagged in result['separated']) and neutralized them (testable=False, p_comp=1.0) "
            "because streaming does not perform in-memory Firth boundary refits.",
            RuntimeWarning,
            stacklevel=2,
        )
    out_lfc = np.where(testable, lfc_unit * contrast_scale, 0.0)
    out_se = np.where(testable, np.sqrt(np.maximum(var_sand, 1e-18)) * _INV_LN2 * contrast_scale, 1e6)
    out_se_model = np.where(
        valid_gene & converged & within_range,
        np.sqrt(np.maximum(model_var_raw, 1e-18)) * _INV_LN2 * contrast_scale,
        1e6,
    )
    out_t = np.where(testable, out_lfc / np.maximum(out_se, 1e-12), 0.0)
    out_df = np.where(testable, df_raw, 1.0)
    out_p = np.where(testable, _student_t_two_sided_p(out_t, out_df), 1.0)

    c2 = contrast_scale * contrast_scale
    var_sand_phys = np.where(testable, var_sand * c2, 1e12)
    pvar_phys = np.where(testable, poisson_var * c2, 0.0)

    matrix_eb_info = _apply_global_eb_streaming(
        out_lfc=out_lfc,
        out_se=out_se,
        out_se_model=out_se_model,
        out_t=out_t,
        out_df=out_df,
        out_p=out_p,
        out_phi=phi_group,
        out_testable=testable,
        var_sand_raw=var_sand_phys,
        mean_mu=mean_mu,
        poisson_var=pvar_phys,
        is_separated=is_separated,
        df_raw=df_raw,
        c_scale=contrast_scale,
        K_grp=K_grp,
        n_clusters=P_clusters,
        has_clusters=has_clusters,
        small_arm=small_arm,
        large_arm=large_arm,
        arm_eff=arm_eff,
        eb_small_n_threshold=eb_small_n_threshold,
        eb_mode=eb_mode,
        allow_underdispersion=allow_underdispersion,
        score_gram_sum=score_gram_sum,
        score_gram_diag_norm_sum=score_gram_diag_norm,
        score_gram_n_genes=score_gram_n_genes,
        max_cluster_leverage=(max_cl_lev if has_clusters else None),
    )

    # Restore beta back to original caller design coordinates
    beta_raw = _restore_beta_to_raw(beta, dinfo)
    invalid_input = (~valid_rows) | (not offset_all_finite)
    if np.any(invalid_input):
        beta_raw[invalid_input] = np.nan
        phi_group[invalid_input] = np.nan
        out_lfc[invalid_input] = np.nan
        out_se[invalid_input] = np.nan
        out_se_model[invalid_input] = np.nan
        out_t[invalid_input] = np.nan
        out_df[invalid_input] = np.nan
        out_p[invalid_input] = np.nan
        testable[invalid_input] = False
        converged[invalid_input] = False
        is_separated[invalid_input] = False

    # Analytical scale-uncertainty propagation, BH FDR, Cauchy shrinkage, empirical null
    sc = scale_propagated_pvalues(
        out_lfc, out_se, out_df,
        gamma_scale=gamma_scale, mu_scale_shift=mu_scale_shift,
        lfc_threshold=lfc_threshold, n_threads=n_threads,
    )
    gamma_star = scale_robustness_breakpoint(
        out_lfc, out_se, df=out_df,
        mu_scale_shift=mu_scale_shift, lfc_threshold=lfc_threshold, n_threads=n_threads,
    )
    neutral = (~testable) & np.isfinite(out_p)
    sc["p_scale"][neutral] = 1.0
    gamma_star[neutral] = 0.0
    if gamma_scale == 0.0 and mu_scale_shift == 0.0 and lfc_threshold == 0.0:
        sc["p_scale"] = out_p.copy()

    q_comp = bh_adjust(np.where(testable, out_p, np.nan))
    q_comp[neutral] = 1.0
    q_scale = bh_adjust(np.where(testable, sc["p_scale"], np.nan))
    q_scale[(~testable) & np.isfinite(sc["p_scale"])] = 1.0
    shrink = adaptive_cauchy_shrinkage(
        sc["lfc_adjusted_log2"], sc["se_total_log2"],
        lfc_threshold=lfc_threshold, testable=testable,
    )
    lfc_shrunk = np.where(testable | (~np.isfinite(out_p)), shrink["lfc_shrunk_log2"], 0.0)
    emp_null = efron_empirical_null(out_p, out_lfc, testable=testable)

    # Unified DonorEvidence, SPA-CR2, EL-SPA-CR2, and Design-Matched Exact Randomization
    if np.any(~testable):
        orth_soa[:, ~testable] = 0.0
        prec_soa[:, ~testable] = 0.0
        e_cr2_soa[:, ~testable] = 0.0
    w_tot = np.sum(prec_soa, axis=0)
    h_sh_all = np.where(
        (w_tot[None, :] > 0.0) & (prec_soa > 0.0),
        prec_soa / np.where(w_tot[None, :] > 0.0, w_tot[None, :], 1.0),
        0.0,
    )
    beta_d_cr2 = np.where(h_sh_all > 1e-12, orth_soa / np.where(h_sh_all > 1e-12, h_sh_all, 1.0), np.nan)
    common_meta = {
        "norm_method": nm,
        "eb_mode": eb_mode,
        "disp_method": disp_method,
        "n_cells_streamed": int(n_total),
        "n_chunks": int(n_chunks),
        "backend_used": backend_used,
    }
    evidence_cr2 = DonorEvidence(
        donor_ids=donor_labels,
        orth_scores=orth_soa,
        feature_ids=feat_ids,
        n_obs=cl_counts,
        beta_d=beta_d_cr2,
        precision_d=prec_soa,
        design_type="cr2",
        modality="singlecell_streaming_cell",
        metadata=dict(common_meta),
    )

    if r_kind == "donor_two_arm" and Y_donor_null is not None and E_donor_null is not None:
        donor_arm_c = np.asarray(rand_info["donor_arm"], dtype=np.uint8)
        null_soa_c = _arm_blind_two_arm_null_scores(
            Y_donor_null, E_donor_null, testable, c_huber, use_native=bool(use_native)
        )
        evidence = DonorEvidence(
            donor_ids=donor_labels,
            orth_scores=null_soa_c,
            feature_ids=feat_ids,
            n_obs=cl_counts,
            beta_d=beta_d_cr2,
            precision_d=prec_soa,
            arm_labels=donor_arm_c,
            design_type="two_arm",
            modality="singlecell_streaming_cell",
            metadata={**common_meta, "randomization_group": "donor_two_arm", "exact_valid": True},
        )
    elif r_kind == "within_donor_paired" and Y_pair_flat is not None and E_pair_flat is not None:
        pair_soa_c = _paired_within_donor_null_scores(
            Y_pair_flat.reshape(G, P_clusters, 2),
            E_pair_flat.reshape(P_clusters, 2),
            testable,
        )
        evidence = DonorEvidence(
            donor_ids=donor_labels,
            orth_scores=pair_soa_c,
            feature_ids=feat_ids,
            n_obs=cl_counts,
            beta_d=pair_soa_c,
            precision_d=prec_soa,
            arm_labels=None,
            design_type="paired",
            modality="singlecell_streaming_cell",
            metadata={**common_meta, "randomization_group": "within_donor_paired", "exact_valid": True},
        )
    else:
        evidence = DonorEvidence(
            donor_ids=donor_labels,
            orth_scores=orth_soa,
            feature_ids=feat_ids,
            n_obs=cl_counts,
            beta_d=beta_d_cr2,
            precision_d=prec_soa,
            arm_labels=None,
            design_type="cr2",
            modality="singlecell_streaming_cell",
            metadata={
                **common_meta,
                "randomization_group": "unsupported",
                "exact_valid": False,
                "randomization_note": str(rand_info.get("note", "")),
            },
        )

    p_spa = np.where(invalid_input, np.nan, 1.0)
    p_el_spa = np.where(invalid_input, np.nan, 1.0)
    p_exact = (
        np.full(G, np.nan, dtype=np.float64)
        if r_kind == "unsupported"
        else np.where(invalid_input, np.nan, 1.0)
    )
    p_mid = (
        np.full(G, np.nan, dtype=np.float64)
        if r_kind == "unsupported"
        else np.where(invalid_input, np.nan, 1.0)
    )
    skip_large_mc_c = False
    if np.any(testable):
        if compute_spa:
            spa_ev = evidence if r_kind == "within_donor_paired" else evidence_cr2
            spa_res = spa_signflip_cr2(spa_ev, n_threads=n_threads)
            p_spa = np.where(
                testable,
                np.clip(np.asarray(spa_res["p_spa"], dtype=np.float64), 0.0, 1.0),
                p_spa,
            )
        if compute_el_spa:
            el_res = el_spa_cr2(
                evidence_cr2,
                precision_d=prec_soa,
                e_cr2=e_cr2_soa,
                v_post=out_se * out_se,
                df_post=out_df,
                eb_mode="none",
                n_threads=n_threads,
            )
            p_el_spa = np.where(
                testable,
                np.clip(np.asarray(el_res["p_el_spa"], dtype=np.float64), 0.0, 1.0),
                p_el_spa,
            )
        if compute_exact:
            if r_kind == "donor_two_arm":
                force_ex_c = isinstance(compute_exact, str) and str(compute_exact).strip().lower() == "force"
                arm_mc = np.asarray(evidence.arm_labels, dtype=np.bool_)
                n1_ec = int(np.sum(arm_mc))
                n0_ec = int(arm_mc.size) - n1_ec
                k_sm_ec = min(n0_ec, n1_ec)
                n_tot_ec = n0_ec + n1_ec
                if (not force_ex_c) and (n1_ec != n0_ec) and (k_sm_ec >= 3) and (int(G) > 500):
                    comb_big_c = False
                    if n_tot_ec <= 66 or k_sm_ec <= 4:
                        comb_big_c = math.comb(n_tot_ec, k_sm_ec) > int(max_flips)
                    else:
                        rc_ec = 1
                        for ci in range(1, k_sm_ec + 1):
                            rc_ec = (rc_ec * (n_tot_ec - k_sm_ec + ci)) // ci
                            if rc_ec > int(max_flips):
                                comb_big_c = True
                                break
                    if comb_big_c:
                        skip_large_mc_c = True
                        warnings.warn(
                            f"run_streaming_cell_cr2 skipped full-transcriptome studentized two-arm "
                            f"Monte Carlo permutation (G={G}, arms={n1_ec} vs {n0_ec}, max_flips={max_flips}) "
                            "to avoid multi-minute Python MC overhead; use p_el_spa for genome-wide exact "
                            "calibration and generate_streaming_feature_receipt() for per-gene receipts "
                            "(or pass compute_exact='force' to run MC across all genes).",
                            UserWarning,
                            stacklevel=2,
                        )
                if skip_large_mc_c:
                    p_exact = np.full(G, np.nan, dtype=np.float64)
                    p_mid = np.full(G, np.nan, dtype=np.float64)
                else:
                    ex_res = exact_perm_2arm_cr2(
                        evidence,
                        evidence.arm_labels,
                        max_perms=max_flips,
                        seed=seed,
                        n_threads=n_threads,
                    )
                    p_exact = np.where(
                        testable,
                        np.clip(np.asarray(ex_res["p_exact"], dtype=np.float64), 0.0, 1.0),
                        p_exact,
                    )
                    p_mid = np.where(
                        testable,
                        np.clip(np.asarray(ex_res["p_mid"], dtype=np.float64), 0.0, 1.0),
                        p_mid,
                    )
            elif r_kind == "within_donor_paired":
                ex_res = exact_signflip_cr2(evidence, max_flips=max_flips, seed=seed, n_threads=n_threads)
                p_exact = np.where(
                    testable,
                    np.clip(np.asarray(ex_res["p_exact"], dtype=np.float64), 0.0, 1.0),
                    p_exact,
                )
                p_mid = np.where(
                    testable,
                    np.clip(np.asarray(ex_res["p_mid"], dtype=np.float64), 0.0, 1.0),
                    p_mid,
                )

    fit_dict: dict[str, Any] = {
        "beta": beta_raw,
        "lfc_log2": out_lfc,
        "se_log2": out_se,
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "df_raw": df_raw,
        "p_raw": out_p,
        "phi_group": phi_group,
        "testable": testable,
        "converged": converged,
        "separated": is_separated,
        "is_separated": is_separated,
        "n_iter": n_iter,
        "n_clusters": np.array([P_clusters], dtype=np.int64),
        "groups_auto_inferred": bool(auto_groups_used),
    }
    if w_per_cl_eff is not None:
        fit_dict["cluster_rho"] = float(cluster_rho_eff)
        fit_dict["cluster_weights_per_cluster"] = w_per_cl_eff
    if _return_streaming_stats:
        fit_dict["_streaming_stats"] = {
            "var_sand_raw": var_sand_phys,
            "mean_mu": mean_mu,
            "poisson_var": pvar_phys,
            "is_separated": is_separated,
            "df_raw": df_raw,
            "max_cl_lev": max_cl_lev,
            "c_scale": float(contrast_scale),
            "small_arm": float(small_arm),
            "large_arm": float(large_arm),
            "arm_eff": arm_eff,
            "score_gram_sum": score_gram_sum,
            "score_gram_diag_norm_sum": float(score_gram_diag_norm),
            "score_gram_n_genes": int(score_gram_n_genes),
        }
    if eb_mode == "matrix_eb":
        fit_dict["matrix_eb_info"] = matrix_eb_info

    out: dict[str, Any] = {
        "mode_selected": "streaming_cell_cr2",
        "randomization_group": r_kind,
        "backend_used": backend_used,
        "gene_ids": feat_ids,
        "donor_ids": donor_labels,
        "beta": beta_raw,
        "lfc_log2": sc["lfc_adjusted_log2"],
        "lfc_shrunk_log2": lfc_shrunk,
        "se_comp_log2": out_se,
        "se_total_log2": sc["se_total_log2"],
        "se_model_log2": out_se_model,
        "t_stat": out_t,
        "df_eff": out_df,
        "p_comp": out_p,
        "q_comp": q_comp,
        "p_scale": sc["p_scale"],
        "q_scale": q_scale,
        "p_spa": p_spa,
        "p_el_spa": p_el_spa,
        "p_exact": p_exact,
        "p_mid": p_mid,
        "exact_skipped": bool(skip_large_mc_c),
        "phi_group": phi_group,
        "testable": testable,
        "converged": converged,
        "separated": is_separated,
        "n_iter": n_iter,
        "s_value": shrink["s_value"],
        "gamma_scale": gamma_scale,
        "gamma_star": gamma_star,
        "mu_scale_shift": float(mu_scale_shift),
        "lfc_threshold": float(lfc_threshold),
        "empirical_null": emp_null,
        "n_clusters": int(P_clusters),
        "n_cells_streamed": int(n_total),
        "n_chunks": int(n_chunks),
        "n_passes": int(n_passes),
        "peak_chunk_bytes": int(peak_chunk_bytes),
        "groups_auto_inferred": bool(auto_groups_used),
        "evidence": evidence,
        "fit": fit_dict,
    }
    if w_per_cl_eff is not None:
        out["cluster_rho"] = float(cluster_rho_eff)
    if eb_mode == "matrix_eb":
        out["matrix_eb_info"] = matrix_eb_info
    return out


# =============================================================================
# 3. Layer 2 Human-Auditable Per-Feature Receipt Helper
# =============================================================================


def generate_streaming_feature_receipt(
    result: Mapping[str, Any],
    feature: int | str = 0,
    *,
    use_scale: bool = False,
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    backend: str = "auto",
) -> FeatureMathReceipt:
    """Generate a standalone Layer 2 ``FeatureMathReceipt`` for a gene from streaming DE results."""
    ev = result.get("evidence")
    if not isinstance(ev, DonorEvidence):
        raise ValueError("result does not contain a valid DonorEvidence tensor.")
    gene_ids = result.get("gene_ids") or ev.feature_ids
    assert gene_ids is not None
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
            raise KeyError(f"Feature {feature!r} not found in gene_ids.") from exc
    else:
        raise TypeError(f"feature must be int or str, got {type(feature).__name__}.")

    fit_dict = result.get("fit")
    if (not use_scale) and isinstance(fit_dict, Mapping) and "lfc_log2" in fit_dict:
        eff = float(fit_dict["lfc_log2"][g_idx])
    else:
        eff = float(result["lfc_log2"][g_idx])
    se_fit_st = (
        float(fit_dict["se_log2"][g_idx])
        if (isinstance(fit_dict, Mapping) and "se_log2" in fit_dict)
        else float(result["se_comp_log2"][g_idx])
    )
    se = float(result["se_total_log2"][g_idx]) if use_scale else se_fit_st
    df = float(result["df_eff"][g_idx])
    p_param = float(result["p_scale" if use_scale else "p_comp"][g_idx])
    q_val = float(result["q_scale" if use_scale else "q_comp"][g_idx])
    meta_pb_outer = result.get("_receipt_meta") if isinstance(result.get("_receipt_meta"), Mapping) else {}
    lfc_thr_st = float(meta_pb_outer.get("lfc_threshold", result.get("lfc_threshold", 0.0)))
    mu_shift_st = float(meta_pb_outer.get("mu_scale_shift", result.get("mu_scale_shift", 0.0)))
    testable = result.get("testable")
    n_tests = int(np.sum(np.asarray(testable, dtype=bool))) if testable is not None else G
    testable_g = bool(np.asarray(testable, dtype=bool)[g_idx]) if testable is not None else True
    sep_arr = (
        fit_dict.get("is_separated", fit_dict.get("separated"))
        if isinstance(fit_dict, Mapping)
        else result.get("separated")
    )
    is_sep_g = bool(np.asarray(sep_arr, dtype=bool)[g_idx]) if sep_arr is not None else False
    mode_sel = str(result.get("mode_selected", ""))

    if use_scale:
        d_thr = max(abs(eff) - max(0.0, lfc_thr_st), 0.0) if math.isfinite(eff) else math.nan
        if math.isfinite(d_thr) and math.isfinite(se) and se > 0.0:
            stat = math.copysign(d_thr / se, eff) if d_thr > 0.0 else 0.0
        else:
            stat = math.nan
    else:
        if isinstance(fit_dict, Mapping) and "t_stat" in fit_dict and math.isfinite(float(fit_dict["t_stat"][g_idx])):
            stat = float(fit_dict["t_stat"][g_idx])
        else:
            stat = (eff / se) if (math.isfinite(eff) and math.isfinite(se) and se > 0.0) else math.nan
        # Preserve Firth profile-deviance SE independently of mu_scale_shift
        if (
            testable_g
            and math.isfinite(stat)
            and stat != 0.0
            and math.isfinite(eff)
            and eff != 0.0
            and math.isfinite(se)
            and se > 0.0
        ):
            se_null = abs(eff) / abs(stat)
            if se_null < se * (1.0 - 1e-6):
                se = se_null

    gamma_star_arr = result.get("gamma_star")
    gamma_star_g = None if gamma_star_arr is None else float(gamma_star_arr[g_idx])
    gamma_scale_g = None if result.get("gamma_scale") is None else float(result["gamma_scale"])

    df_res_g: float | None = None
    df_prior_g: float | None = None
    if testable_g and (not is_sep_g):
        if isinstance(fit_dict, Mapping) and "df_raw" in fit_dict and fit_dict["df_raw"] is not None:
            df_cand = float(fit_dict["df_raw"][g_idx])
            if math.isfinite(df_cand):
                df_res_g = df_cand
        elif (
            isinstance(fit_dict, Mapping)
            and isinstance(result.get("_receipt_meta"), Mapping)
            and result.get("Y_pb") is not None
        ):
            meta_pb = result["_receipt_meta"]
            off_pb_src = meta_pb.get("log_offset")
            if off_pb_src is None and result.get("_log_offset_2d") is not None:
                off_pb_src = np.asarray(result["_log_offset_2d"][g_idx], dtype=np.float64)
            if off_pb_src is not None:
                from .receipts import _apply_exact_copy_reduction_single_gene, _single_gene_nb_cr2_df_res
                from .huber_nb import _shift_contrast_for_origin

                Y_pb_arr = np.asarray(result["Y_pb"], dtype=np.float64)
                X_pb_m = np.asarray(meta_pb["X"], dtype=np.float64)
                c_pb_m = np.asarray(meta_pb["contrast"], dtype=np.float64).reshape(-1)
                off_pb_m = np.asarray(off_pb_src, dtype=np.float64).reshape(-1)
                U_pb = int(X_pb_m.shape[0])
                beta_all_pb = np.asarray(fit_dict["beta"], dtype=np.float64)
                origin_sh = fit_dict.get("_origin_shift")
                if origin_sh is not None and len(origin_sh) == 3:
                    s_o, u_o, b_sh = origin_sh
                    X_eff_pb = X_pb_m - np.asarray(s_o, dtype=np.float64)[None, :]
                    c_eff_pb = _shift_contrast_for_origin(c_pb_m, s_o, u_o)
                    beta_g_pb = np.asarray(b_sh[g_idx : g_idx + 1], dtype=np.float64)
                else:
                    X_eff_pb = X_pb_m
                    c_eff_pb = c_pb_m
                    beta_g_pb = beta_all_pb[g_idx : g_idx + 1]
                phi_g_pb = np.asarray(fit_dict["phi_group"][g_idx : g_idx + 1], dtype=np.float64)
                phi_raw_src = fit_dict.get("phi_raw_group")
                phi_raw_pb = (
                    np.asarray(phi_raw_src[g_idx : g_idx + 1], dtype=np.float64)
                    if phi_raw_src is not None
                    else phi_g_pb.copy()
                )
                K_pb = int(phi_g_pb.shape[1])
                grp_pb = fit_dict.get("groups_effective") if fit_dict.get("groups_effective") is not None else meta_pb.get("groups")
                if grp_pb is not None and K_pb > 1:
                    _, grp_inv_pb = factor_ids(grp_pb, "groups")
                    grp_inv_pb = np.clip(grp_inv_pb.astype(np.int64, copy=False), 0, K_pb - 1)
                else:
                    grp_inv_pb = np.zeros(U_pb, dtype=np.int64)
                cl_pb = meta_pb.get("clusters")
                if cl_pb is not None:
                    u_cl_pb, cl_inv_pb = factor_ids(cl_pb, "clusters")
                    cl_inv_pb = cl_inv_pb.astype(np.int64, copy=False)
                    P_pb = len(u_cl_pb)
                else:
                    cl_inv_pb = None
                    P_pb = U_pb
                sw_pb = np.asarray(fit_dict.get("sample_weights", np.ones(U_pb)), dtype=np.float64).reshape(U_pb)
                cl_w_pb = fit_dict.get("cluster_weights")
                cl_w_pb_arr = None if cl_w_pb is None else np.asarray(cl_w_pb, dtype=np.float64).reshape(U_pb)
                y_g_pb = np.asarray(Y_pb_arr[g_idx : g_idx + 1], dtype=np.float64)
                if bool(np.all(np.isfinite(y_g_pb))) and bool(np.all(np.isfinite(off_pb_m))) and bool(np.all(np.isfinite(beta_g_pb))):
                    y_red, X_red, off_red, grp_red, cl_red, sw_red, clw_red = _apply_exact_copy_reduction_single_gene(
                        y_g_pb, X_eff_pb, off_pb_m, grp_inv_pb, cl_inv_pb, sw_pb, cl_w_pb_arr, fit_dict
                    )
                    df_cand, _, _, _, _, _ = _single_gene_nb_cr2_df_res(
                        y_red,
                        X_red,
                        off_red,
                        beta_g_pb,
                        c_eff_pb,
                        phi_g_pb,
                        phi_raw_pb,
                        grp_red,
                        cl_red,
                        P_pb,
                        sw_red,
                        clw_red,
                        float(meta_pb.get("c_huber", 1.8)),
                        fast_moments=bool(meta_pb.get("fast_moments", True)),
                        use_native_moments=(str(meta_pb.get("backend", "auto")).lower() != "python"),
                    )
                    if math.isfinite(df_cand):
                        df_res_g = df_cand

    if df_res_g is not None and math.isfinite(df):
        df_tol_st = 1e-9 * max(1.0, abs(df_res_g))
        if df >= df_res_g - df_tol_st:
            df_prior_g = 0.0 if abs(df - df_res_g) <= df_tol_st else max(0.0, df - df_res_g)

    scale_boundary_guarded = bool(
        use_scale
        and testable_g
        and math.isfinite(p_param)
        and p_param >= 1.0 - 1e-12
        and math.isfinite(stat)
        and abs(stat) > 1e-6
        and (gamma_star_g is None or gamma_star_g == 0.0)
    )
    extra_w_st: list[str] = []
    if not testable_g:
        extra_w_st.append(
            "Feature flagged untestable (separated, zero-count, non-finite, or unit-leverage cluster); "
            "receipt reflects null sentinel."
        )
    elif is_sep_g and mode_sel != "streaming_cell_cr2":
        extra_w_st.append(
            "Separated / Firth-penalized feature: df and SE reflect Firth profile-likelihood rescue "
            "rather than ordinary NB sandwich."
        )
    if scale_boundary_guarded:
        extra_w_st.append(
            "Empty-arm scale boundary safeguard: scale_propagate_from_fit forced p_scale=1.0 and "
            "gamma_star=0.0 so a scale shift opposing an unbounded empty-arm estimate cannot "
            "manufacture false significance."
        )

    return generate_feature_receipt(
        ev,
        feature=g_idx,
        effect=eff,
        se=se,
        stat=stat,
        df=df,
        df_residual=df_res_g,
        df_prior=df_prior_g,
        p_param=p_param,
        q_val=q_val,
        gamma_star=gamma_star_g,
        gamma_scale=gamma_scale_g,
        scale_test=bool(use_scale),
        mu_scale_shift=(mu_shift_st if use_scale else None),
        lfc_threshold=(lfc_thr_st if use_scale else None),
        scale_boundary_guarded=scale_boundary_guarded,
        extra_warnings=extra_w_st or None,
        max_flips=max_flips,
        seed=seed,
        alpha=alpha,
        n_tests=max(n_tests, 1),
        backend=backend,
    )
