"""Streaming Continuous Manifold Donor-CR2 Single-Cell Differential Expression (Zero SciPy).

Implements a unified, bounded-RAM, zero-SciPy continuous manifold differential expression
engine for single-cell and bulk transcriptomics, combining manifold geometry and direct
standardization with QuickMAFFS Fisher-consistent Huberized NB, donor-clustered
Bell-McCaffrey CR2 sandwich inference, Safe Pairwise-Hodge compositional alignment,
and zero-SciPy asymmetric ASH shrinkage.

Attribution
-----------
The geometric and multi-scale framework is inspired by Alexander Tarashansky /
OpenEvidence ``isocline`` (MIT License, https://github.com/openevidence/isocline),
specifically:
  - within-donor state PCA (orthogonal to donor-level shifts while preserving
    global compositional alignment),
  - deterministic farthest-point landmark Voronoi partitioning,
  - Coifman-Lafon ``alpha = 1`` Laplace-Beltrami landmark operator and TwoNN
    intrinsic-dimension estimation,
  - zero-donor-df within-donor local-PCA tangent debiasing with James-Stein shrinkage,
  - DA-free directly-standardized global donor atoms,
  - paired 2-pole smooth spectral eigenmodes,
  - PRDS-guaranteed Weighted Simes omnibus combination, and
  - zero-subsampling Nystrom Laplace-Beltrami cell-level isocline interpolation.

QuickMAFFS Upgrades
-------------------
  1. **Bounded-RAM streaming ``streaming_within_donor_pca``**: processes cells in
     ``16,384``-cell chunks using a single reusable ``(chunk_cells, top_genes)``
     float64 buffer (``< 300 MiB`` working RAM even at 10M+ cells, eliminating dense
     ``(N, 2000)`` x 3 copies).
  2. **Huberized NB + Bell-McCaffrey Donor-CR2 across all 3 components**:
       - Component 1 (``p_global``): DA-free directly-standardized donor counts with
         QuickMAFFS Huberized NB + Bell-McCaffrey CR2 + Safe Pairwise-Hodge ``V_gauge``
         propagation + zero-SciPy asymmetric ASH shrinkage.
       - Component 2 (``p_smooth``): Block-Schur paired 2-pole Huber-Firth NB + exact
         ``O(D p^2)`` donor Bell-McCaffrey CR2 (``paired_schur_cr2``) + upward-safe
         Smyth-Phipson EB moderation + ``G_eff/G``-tempered paired-pole Hodge ``V_gauge``.
       - Component 3 (``p_rare``): Identifiable rare-niche micro-strata protected by a
         strict donor-CR2 identifiability guard (``n_pres >= max(p + 2, 4)`` and
         ``df_bm >= min_stratum_df``, default ``1.5``). Continuous candidates
         must also pass a donor-replicated two-Gaussian BIC gate.
  3. **Safe Modal-Ambiguity Guard**: contrast-space Stage B refinement detects
     near-50% bimodal compositional storms and fails safe via inflated ``V_gauge`` /
     ``recommended_gamma_scale`` instead of inverting the genome.
  4. **Direct on-disk ``.h5ad`` streaming**: ``run_streaming_manifold_h5ad`` streams
     contiguous cell-major CSR slabs via ``h5py`` (zero SciPy, zero AnnData) with
     incremental ``accumulate_csr_strata(..., reset_outputs=False)``.

Strict zero SciPy imports throughout.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
import math
from pathlib import Path
import posixpath
import time
from typing import Any
import warnings

import numpy as np

from .._identifiers import _validate_fit_params, factor_ids, id_key
from ..huber_nb import smyth_eb_parameters
from .._special import t_sf_two_sided
from ..inference import bh_adjust
from ..scale import (
    scale_propagated_pvalues,
    scale_robustness_breakpoint,
)
from .singlecell import _SimpleCSR, _is_anndata_like, _is_sparse_like

__all__ = [
    "build_landmark_manifold",
    "combine_weighted_simes",
    "interpolate_cell_isoclines",
    "run_manifold_de",
    "run_streaming_manifold_h5ad",
    "streaming_within_donor_pca",
    "within_donor_tangent_debias",
]

_LN2: float = math.log(2.0)
_INV_LN2: float = 1.0 / _LN2


# =============================================================================
# Internal Zero-SciPy Helpers: CSR / Dense / Stream Chunk Reader & HDF5 Reader
# =============================================================================


def _csr_row_sums_f64(indptr: np.ndarray, data: np.ndarray, n_rows: int) -> np.ndarray:
    """Exact O(nnz) CSR row sums in pure NumPy (zero SciPy)."""
    out = np.zeros(n_rows, dtype=np.float64)
    if n_rows == 0:
        return out
    ip = np.asarray(indptr, dtype=np.int64)
    nnz = int(ip[n_rows])
    if nnz == 0:
        return out
    d_f64 = np.asarray(data[:nnz], dtype=np.float64)
    lengths = np.diff(ip[: n_rows + 1])
    nonempty = lengths > 0
    if np.any(nonempty):
        out[nonempty] = np.add.reduceat(d_f64, ip[:n_rows][nonempty])
    return out


def _canonicalize_csr_if_needed(csr: _SimpleCSR) -> _SimpleCSR:
    """Ensure CSR rows have strictly increasing column indices (coalescing duplicates once on ingestion)."""
    n_rows = int(csr.shape[0])
    if n_rows == 0:
        return csr
    ip = np.asarray(csr.indptr, dtype=np.int64)
    if ip.size < n_rows + 1:
        raise ValueError(f"CSR indptr length ({ip.size}) < n_rows + 1 ({n_rows + 1}).")
    if bool(np.any(ip[1 : n_rows + 1] < ip[:n_rows])):
        raise ValueError("CSR indptr must be non-decreasing.")
    nnz = int(ip[n_rows])
    n_cols = int(csr.shape[1])
    if nnz > 0:
        idx_raw = np.asarray(csr.indices[:nnz])
        if not np.issubdtype(idx_raw.dtype, np.integer):
            raise ValueError(f"CSR indices must have integer dtype, got {idx_raw.dtype}.")
        if int(np.min(idx_raw)) < 0 or int(np.max(idx_raw)) >= n_cols or int(np.max(idx_raw)) > ((1 << 31) - 1):
            raise ValueError(
                f"CSR column indices out of bounds for G={n_cols}: "
                f"min={int(np.min(idx_raw))}, max={int(np.max(idx_raw))}."
            )
    if nnz <= 1:
        return csr
    idx = np.asarray(csr.indices[:nnz])
    non_inc = idx[1:] <= idx[:-1]
    if not bool(np.any(non_inc)):
        return csr
    # Exclude row boundaries so only intra-row order/duplicates trigger coalescing
    starts = ip[1:n_rows]
    valid_b = starts[(starts > 0) & (starts < nnz)]
    if valid_b.size > 0:
        non_inc[valid_b - 1] = False
    if not bool(np.any(non_inc)):
        return csr
    out = _SimpleCSR(
        np.asarray(csr.data[:nnz], dtype=np.float64).copy(),
        np.asarray(csr.indices[:nnz]).copy(),
        ip[: n_rows + 1].copy(),
        csr.shape,
    )
    out.sum_duplicates()
    return out


def _as_cells_by_genes_csr(mat: Any) -> _SimpleCSR:
    """Wrap any duck-typed CSR/CSC/COO sparse matrix (N, G) as canonical _SimpleCSR without importing SciPy."""
    if isinstance(mat, _SimpleCSR):
        return _canonicalize_csr_if_needed(mat)
    fmt = getattr(mat, "format", None)
    if fmt != "csr" and hasattr(mat, "tocsr"):
        mat = mat.tocsr()
    data = np.asarray(mat.data)
    indices = np.asarray(mat.indices)
    indptr = np.asarray(mat.indptr, dtype=np.int64)
    shape = (int(mat.shape[0]), int(mat.shape[1]))
    return _canonicalize_csr_if_needed(_SimpleCSR(data, indices, indptr, shape))


def _is_chunk_stream(obj: Any) -> bool:
    return hasattr(obj, "iter_chunks") and callable(getattr(obj, "iter_chunks"))


def _chunk_to_cells_by_genes(
    chunk: Any, orientation: str
) -> tuple[np.ndarray | _SimpleCSR, bool]:
    """Normalize a single chunk into either a dense (n_c, G) float64 array or canonical _SimpleCSR (n_c, G)."""
    if _is_sparse_like(chunk):
        if orientation == "genes_by_cells":
            # Transpose (G, n_c) -> (n_c, G) CSR without SciPy
            csr_g = _as_cells_by_genes_csr(chunk)
            csr_c = _canonicalize_csr_if_needed(csr_g.T.tocsr())
            return csr_c, True
        return _as_cells_by_genes_csr(chunk), True
    arr = np.asarray(chunk, dtype=np.float64)
    if orientation == "genes_by_cells":
        arr = np.ascontiguousarray(arr.T, dtype=np.float64)
    return arr, False


class _CellMatrixReader:
    """Unified zero-SciPy chunk reader over dense (N, G), sparse CSR (N, G), or chunk streams."""

    def __init__(self, Y: Any, chunk_cells: int = 16384):
        if int(chunk_cells) < 1:
            raise ValueError(f"chunk_cells must be >= 1, got {chunk_cells!r}.")
        self.chunk_cells = int(chunk_cells)
        self._stream: Any = None
        self._csr: _SimpleCSR | None = None
        self._dense: np.ndarray | None = None
        self._orientation: str = "cells_by_genes"
        self.is_sparse: bool | None = None

        if _is_chunk_stream(Y):
            self._stream = Y
            self._orientation = str(getattr(Y, "orientation", "cells_by_genes"))
            inferred_sp: bool | None = None
            if hasattr(Y, "is_sparse") and getattr(Y, "is_sparse") is not None:
                inferred_sp = bool(getattr(Y, "is_sparse"))
            n_c = getattr(Y, "n_cells", None)
            n_g = getattr(Y, "n_genes", None)
            if n_c is None or n_g is None:
                if hasattr(Y, "shape") and Y.shape is not None:
                    n_c, n_g = int(Y.shape[0]), int(Y.shape[1])
                else:
                    # Single lightweight probe pass to infer (N, G) and storage kind
                    tot_c = 0
                    inferred_g = None
                    for item in Y.iter_chunks():
                        mat = item[0] if isinstance(item, tuple) else item
                        if isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], (int, np.integer)):
                            mat = item[2]
                        ch, is_sp = _chunk_to_cells_by_genes(mat, self._orientation)
                        if inferred_sp is None and int(ch.shape[0]) > 0:
                            inferred_sp = is_sp
                        tot_c += int(ch.shape[0])
                        inferred_g = int(ch.shape[1])
                    n_c = tot_c
                    n_g = 0 if inferred_g is None else inferred_g
            self.shape = (int(n_c), int(n_g))
            self.is_sparse = inferred_sp
        elif _is_sparse_like(Y):
            self._csr = _as_cells_by_genes_csr(Y)
            self.shape = self._csr.shape
            self.is_sparse = True
        else:
            arr = np.asarray(Y, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected a 2D (N_cells, G_genes) count matrix, got ndim={arr.ndim}.")
            self._dense = arr
            self.shape = (int(arr.shape[0]), int(arr.shape[1]))
            self.is_sparse = False

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray | _SimpleCSR, bool]]:
        """Yield ``(start, end, chunk_mat, is_sparse_chunk)`` with ``chunk_mat`` shaped ``(end-start, G)``."""
        N, G = self.shape
        if self._stream is not None:
            cursor = 0
            for item in self._stream.iter_chunks():
                if isinstance(item, tuple):
                    if len(item) == 3 and isinstance(item[0], (int, np.integer)):
                        s, e, mat = int(item[0]), int(item[1]), item[2]
                        ch, is_sp = _chunk_to_cells_by_genes(mat, self._orientation)
                        yield s, e, ch, is_sp
                        cursor = e
                        continue
                    mat = item[0]
                else:
                    mat = item
                ch, is_sp = _chunk_to_cells_by_genes(mat, self._orientation)
                n_c = int(ch.shape[0])
                if n_c == 0:
                    continue
                yield cursor, cursor + n_c, ch, is_sp
                cursor += n_c
            return

        if self._csr is not None:
            indptr = self._csr.indptr
            indices = self._csr.indices
            data = self._csr.data
            csz = self.chunk_cells
            for s in range(0, N, csz):
                e = min(N, s + csz)
                p0 = int(indptr[s])
                p1 = int(indptr[e])
                sub_ip = indptr[s : e + 1] - p0
                sub_csr = _SimpleCSR(data[p0:p1], indices[p0:p1], sub_ip, (e - s, G))
                yield s, e, sub_csr, True
            return

        assert self._dense is not None
        csz = self.chunk_cells
        for s in range(0, N, csz):
            e = min(N, s + csz)
            yield s, e, self._dense[s:e], False


def _decode_h5_strings(arr: np.ndarray) -> np.ndarray:
    """Decode HDF5 byte strings into Python unicode strings without SciPy."""
    if arr.dtype.kind == "S":
        return arr.astype(str)
    if arr.dtype == object:
        flat = arr.ravel()
        out = np.empty(flat.size, dtype=object)
        for i, v in enumerate(flat):
            out[i] = v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else v
        return out.reshape(arr.shape)
    return arr


def _decode_h5_attr_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray) and val.size == 1:
        v0 = val.item()
        return v0.decode("utf-8") if isinstance(v0, (bytes, np.bytes_)) else str(v0)
    return str(val)


def _read_h5_obs_col(h5py_mod: Any, obs_grp: Any, col: str) -> np.ndarray:
    """Read a full 1D column from HDF5 /obs supporting categorical, nullable, and plain arrays."""
    item = obs_grp[col]
    if isinstance(item, h5py_mod.Group):
        if "codes" in item and "categories" in item:
            cats = _decode_h5_strings(np.asarray(item["categories"][:]))
            codes = np.asarray(item["codes"][:], dtype=np.int64)
            if cats.size == 0:
                return np.full(codes.shape, None, dtype=object)
            valid_c = (codes >= 0) & (codes < cats.size)
            if bool(np.all(valid_c)):
                return cats[codes]
            out_obj = np.full(codes.shape, None, dtype=object)
            if bool(np.any(valid_c)):
                out_obj[valid_c] = cats[codes[valid_c]].astype(object)
            return out_obj
        if "values" in item and "mask" in item:
            vals = _decode_h5_strings(np.asarray(item["values"][:]))
            mask = np.asarray(item["mask"][:], dtype=bool)
            if not np.any(mask):
                return vals
            if vals.dtype.kind == "f":
                return np.where(mask, np.nan, vals.astype(np.float64))
            out_obj = np.full(vals.shape, None, dtype=object)
            valid_m = ~mask
            if bool(np.any(valid_m)):
                out_obj[valid_m] = vals[valid_m].astype(object)
            return out_obj
        raise ValueError(f"Unsupported HDF5 group encoding for /obs/{col!r}: keys={sorted(item.keys())}.")
    return _decode_h5_strings(np.asarray(item[:]))


def _read_h5_index(h5py_mod: Any, node: Any, label: str) -> list[str] | None:
    if isinstance(node, h5py_mod.Group):
        keys = {str(k) for k in node.keys()}
        if "_index" in node.attrs:
            idx_key = _decode_h5_attr_str(node.attrs["_index"])
            if idx_key in keys:
                arr = _read_h5_obs_col(h5py_mod, node, idx_key)
                return [str(x) for x in arr.ravel()]
        for cand in ("_index", "index"):
            if cand in keys:
                arr = _read_h5_obs_col(h5py_mod, node, cand)
                return [str(x) for x in arr.ravel()]
    elif isinstance(node, h5py_mod.Dataset):
        names = node.dtype.names
        if names:
            for cand in ("_index", "index"):
                if cand in names:
                    arr = _decode_h5_strings(np.asarray(node[cand][:]))
                    return [str(x) for x in arr.ravel()]
        elif node.ndim == 1:
            arr = _decode_h5_strings(np.asarray(node[:]))
            return [str(x) for x in arr.ravel()]
    return None


def _resolve_h5_x_node(h5py_mod: Any, f: Any, x_key: str) -> tuple[Any, str]:
    x_key_str = str(x_key)
    if x_key_str in f:
        return f[x_key_str], posixpath.normpath("/" + x_key_str.lstrip("/")).lstrip("/")
    if "layers" in f and isinstance(f["layers"], h5py_mod.Group) and x_key_str in f["layers"]:
        return f["layers"][x_key_str], f"layers/{x_key_str}"
    raise KeyError(f"Matrix key {x_key!r} not found in HDF5 root or '/layers'.")


class _H5ADCellCSRStream:
    """Bounded-RAM cell-major CSR slab stream directly from on-disk ``.h5ad`` (zero SciPy/AnnData)."""

    orientation = "cells_by_genes"

    def __init__(
        self,
        h5_path: Path,
        x_key: str,
        n_cells_total: int,
        n_genes: int,
        is_sparse: bool,
        chunk_cells: int = 16384,
        cell_mask: np.ndarray | None = None,
    ):
        self.h5_path = Path(h5_path)
        self.x_key = str(x_key)
        self._n_cells_total = int(n_cells_total)
        self.n_genes = int(n_genes)
        self.is_sparse = bool(is_sparse)
        self.chunk_cells = int(chunk_cells)
        self._cell_mask = None if cell_mask is None else np.asarray(cell_mask, dtype=bool).ravel()
        if self._cell_mask is not None:
            if self._cell_mask.size != self._n_cells_total:
                raise ValueError(
                    f"cell_mask length ({self._cell_mask.size}) != h5ad cell count ({self._n_cells_total})."
                )
            self.n_cells = int(np.sum(self._cell_mask))
        else:
            self.n_cells = self._n_cells_total
        self.shape = (self.n_cells, self.n_genes)

    def iter_chunks(self) -> Iterator[tuple[int, int, np.ndarray | _SimpleCSR]]:
        import h5py  # type: ignore[import-not-found]

        G = self.n_genes
        csz = self.chunk_cells
        cursor = 0
        with h5py.File(self.h5_path, "r") as f:
            x_node, _ = _resolve_h5_x_node(h5py, f, self.x_key)
            for start in range(0, self._n_cells_total, csz):
                end = min(start + csz, self._n_cells_total)
                if self._cell_mask is not None:
                    m_sl = self._cell_mask[start:end]
                    n_keep = int(np.sum(m_sl))
                    if n_keep == 0:
                        continue
                else:
                    m_sl = None
                    n_keep = end - start

                if self.is_sparse:
                    ip_raw = np.asarray(x_node["indptr"][start : end + 1], dtype=np.int64)
                    p0, p1 = int(ip_raw[0]), int(ip_raw[-1])
                    idx_orig = np.asarray(x_node["indices"][p0:p1])
                    if not np.issubdtype(idx_orig.dtype, np.integer):
                        raise ValueError(f"HDF5 CSR indices must have integer dtype, got {idx_orig.dtype}.")
                    if idx_orig.size > 0 and (
                        int(np.min(idx_orig)) < 0
                        or int(np.max(idx_orig)) >= G
                        or int(np.max(idx_orig)) > ((1 << 31) - 1)
                    ):
                        raise ValueError(
                            f"HDF5 CSR column indices out of bounds for G={G}: "
                            f"min={int(np.min(idx_orig))}, max={int(np.max(idx_orig))}."
                        )
                    idx_raw = np.ascontiguousarray(idx_orig, dtype=np.int32)
                    dat_raw = np.ascontiguousarray(x_node["data"][p0:p1], dtype=np.float64)
                    sub_ip = ip_raw - p0
                    if m_sl is None or n_keep == (end - start):
                        ch: np.ndarray | _SimpleCSR = _SimpleCSR(dat_raw, idx_raw, sub_ip, (end - start, G))
                    else:
                        # Filter rows inside the slab without densifying
                        keep_rows = np.flatnonzero(m_sl)
                        new_ip = np.empty(n_keep + 1, dtype=np.int64)
                        new_ip[0] = 0
                        lens = sub_ip[keep_rows + 1] - sub_ip[keep_rows]
                        np.cumsum(lens, out=new_ip[1:])
                        tot_nnz = int(new_ip[-1])
                        if tot_nnz == 0:
                            ch = _SimpleCSR(
                                np.zeros(0, dtype=np.float64),
                                np.zeros(0, dtype=np.int32),
                                new_ip,
                                (n_keep, G),
                            )
                        else:
                            row_ids = np.repeat(np.arange(end - start, dtype=np.int64), np.diff(sub_ip))
                            nz_keep = m_sl[row_ids]
                            ch = _SimpleCSR(
                                np.ascontiguousarray(dat_raw[nz_keep], dtype=np.float64),
                                np.ascontiguousarray(idx_raw[nz_keep], dtype=np.int32),
                                new_ip,
                                (n_keep, G),
                            )
                else:
                    slab = np.asarray(x_node[start:end, :], dtype=np.float64)
                    ch = slab[m_sl] if (m_sl is not None and n_keep < (end - start)) else slab

                yield cursor, cursor + n_keep, ch
                cursor += n_keep


def _deduplicate_names(names: Sequence[str]) -> list[str]:
    out_raw = [str(g) for g in names]
    if len(out_raw) == len(set(out_raw)):
        return out_raw
    seen: dict[str, int] = {}
    out: list[str] = []
    for g in out_raw:
        c = seen.get(g, 0)
        out.append(g if c == 0 else f"{g}_{c}")
        seen[g] = c + 1
    return out


def _check_chunk_counts_finite_nonneg(chunk: np.ndarray | _SimpleCSR, is_sparse: bool) -> None:
    vals = np.asarray(chunk.data) if is_sparse else np.asarray(chunk)
    if vals.size == 0:
        return
    if not np.all(np.isfinite(vals)):
        raise ValueError("Input count matrix contains NaN or Inf values.")
    if float(np.min(vals)) < -1e-9:
        raise ValueError("QuickMAFFS manifold DE requires nonnegative counts (found negative values).")


# =============================================================================
# 1. Bounded-RAM Streaming Within-Donor State PCA (Zero SciPy)
# =============================================================================


def _fill_log1p_cp10k_subchunk(
    chunk: np.ndarray | _SimpleCSR,
    is_sparse: bool,
    top_g: np.ndarray,
    col_map: np.ndarray | None,
    G_full: int,
    buf: np.ndarray,
) -> np.ndarray:
    """Fill ``buf[:n_c, :G_sub]`` with exact log1p-CP10k expression on ``top_g``."""
    n_c = int(chunk.shape[0])
    Y_buf = buf[:n_c]
    if is_sparse:
        assert isinstance(chunk, _SimpleCSR)
        ch_can = _canonicalize_csr_if_needed(chunk)
        lib_c = np.maximum(_csr_row_sums_f64(ch_can.indptr, ch_can.data, n_c), 1.0)
        scale_c = 1e4 / lib_c
        Y_buf.fill(0.0)
        nnz = int(ch_can.indptr[n_c])
        if nnz > 0:
            data_c = np.asarray(ch_can.data[:nnz], dtype=np.float64)
            idx_c = np.asarray(ch_can.indices[:nnz], dtype=np.int64)
            row_ids = np.repeat(np.arange(n_c, dtype=np.int64), np.diff(ch_can.indptr[: n_c + 1]))
            if col_map is not None:
                mapped = col_map[idx_c]
                keep = mapped >= 0
                if np.any(keep):
                    r_k = row_ids[keep]
                    c_k = mapped[keep]
                    v_k = data_c[keep]
                    Y_buf[r_k, c_k] = np.log1p(v_k * scale_c[r_k])
            else:
                Y_buf[row_ids, idx_c] = np.log1p(data_c * scale_c[row_ids])
        return Y_buf

    dense_c = np.asarray(chunk, dtype=np.float64)
    lib_c = np.maximum(dense_c.sum(axis=1), 1.0)
    scale_c = 1e4 / lib_c
    if col_map is not None:
        np.multiply(dense_c[:, top_g], scale_c[:, None], out=Y_buf)
    else:
        np.multiply(dense_c, scale_c[:, None], out=Y_buf)
    np.log1p(Y_buf, out=Y_buf)
    return Y_buf


def streaming_within_donor_pca(
    Y: Any,
    donor_idx: np.ndarray,
    D: int,
    *,
    n_comps: int = 15,
    top_genes: int = 2000,
    chunk_cells: int = 16384,
) -> np.ndarray:
    """Bounded-RAM streaming within-donor state PCA (zero SciPy, < 300 MiB working buffer).

    Computes principal state axes ``V`` from the exact within-donor covariance matrix
    ``S_within = Y_dc^T Y_dc`` (orthogonal to all donor-level batch and global condition
    shifts) and projects globally centered log1p-CP10k expression ``Y_gc`` onto ``V``,
    preserving exact compositional alignment across donors.

    Accepts sparse CSR (duck-typed ``_SimpleCSR`` or SciPy CSR without importing SciPy),
    dense ``(N, G)`` arrays, or chunk streams implementing ``iter_chunks()``.
    Matches full-matrix dense within-donor PCA and sparse vs dense to ``< 1e-10``.
    """
    donor_arr = np.asarray(donor_idx, dtype=np.int64).ravel()
    reader = _CellMatrixReader(Y, chunk_cells=chunk_cells)
    N, G = reader.shape
    if donor_arr.size != N:
        raise ValueError(f"donor_idx length ({donor_arr.size}) does not match N={N} cells.")
    if D <= 0:
        raise ValueError(f"D must be >= 1, got {D}.")
    if N == 0 or G == 0:
        return np.zeros((N, max(1, min(int(n_comps), max(G, 1)))), dtype=np.float64)

    n_c = min(int(n_comps), max(1, N - 1), max(1, G - 1))
    top_k = max(1, int(top_genes))

    # Pass 1 (only when G > top_genes): exact log1p-CP10k per-gene mean & variance
    if G > top_k:
        sum_g = np.zeros(G, dtype=np.float64)
        sum_sq_g = np.zeros(G, dtype=np.float64)
        for s, e, ch, is_sp in reader.iter_cell_chunks():
            n_ch = e - s
            if is_sp:
                assert isinstance(ch, _SimpleCSR)
                ch_can = _canonicalize_csr_if_needed(ch)
                lib_c = np.maximum(_csr_row_sums_f64(ch_can.indptr, ch_can.data, n_ch), 1.0)
                nnz = int(ch_can.indptr[n_ch])
                if nnz > 0:
                    data_c = np.asarray(ch_can.data[:nnz], dtype=np.float64)
                    idx_c = np.asarray(ch_can.indices[:nnz], dtype=np.int64)
                    row_ids = np.repeat(np.arange(n_ch, dtype=np.int64), np.diff(ch_can.indptr[: n_ch + 1]))
                    vals = np.log1p(data_c * (1e4 / lib_c[row_ids]))
                    sum_g += np.bincount(idx_c, weights=vals, minlength=G)
                    sum_sq_g += np.bincount(idx_c, weights=vals * vals, minlength=G)
            else:
                dense_c = np.asarray(ch, dtype=np.float64)
                lib_c = np.maximum(dense_c.sum(axis=1), 1.0)
                vals = np.log1p(dense_c * (1e4 / lib_c[:, None]))
                sum_g += vals.sum(axis=0)
                sum_sq_g += np.einsum("ij,ij->j", vals, vals)
        mean_g_all = sum_g / float(N)
        var_g = np.maximum(sum_sq_g / float(N) - mean_g_all * mean_g_all, 0.0)
        top_g = np.sort(np.argsort(var_g, kind="mergesort")[-top_k:]).astype(np.int64)
        G_sub = int(top_g.size)
        col_map: np.ndarray | None = np.full(G, -1, dtype=np.int32)
        col_map[top_g] = np.arange(G_sub, dtype=np.int32)
    else:
        top_g = np.arange(G, dtype=np.int64)
        G_sub = G
        col_map = None

    n_c = min(n_c, G_sub)
    buf_rows = min(N, int(chunk_cells))
    Y_buf_alloc = np.empty((buf_rows, G_sub), dtype=np.float64)

    # Pass 2: exact per-donor mean mu_dg (D, G_sub) and global mean mu_g (G_sub,)
    donor_sum = np.zeros((D, G_sub), dtype=np.float64)
    donor_cnt = np.zeros(D, dtype=np.int64)
    for s, e, ch, is_sp in reader.iter_cell_chunks():
        n_ch = e - s
        d_ch = donor_arr[s:e]
        donor_cnt += np.bincount(d_ch, minlength=D)
        if n_ch > Y_buf_alloc.shape[0]:
            Y_buf_alloc = np.empty((n_ch, G_sub), dtype=np.float64)
        Y_sub_c = _fill_log1p_cp10k_subchunk(ch, is_sp, top_g, col_map, G, Y_buf_alloc)
        uniq_d = np.unique(d_ch)
        for d_val in uniq_d:
            di = int(d_val)
            donor_sum[di] += Y_sub_c[d_ch == di].sum(axis=0)

    mu_dg = donor_sum / np.maximum(donor_cnt[:, None], 1).astype(np.float64)
    mu_g = donor_sum.sum(axis=0) / float(max(N, 1))

    # Pass 3: exact within-donor Gram S_within = sum_chunk Y_dc_chunk.T @ Y_dc_chunk
    if N < G_sub and N <= Y_buf_alloc.shape[0]:
        # Tiny-N exact SVD path (matches dense full-matrix SVD to machine precision)
        Y_full = np.empty((N, G_sub), dtype=np.float64)
        for s, e, ch, is_sp in reader.iter_cell_chunks():
            Y_sub_c = _fill_log1p_cp10k_subchunk(ch, is_sp, top_g, col_map, G, Y_buf_alloc)
            Y_full[s:e] = Y_sub_c
        Y_dc_full = Y_full - mu_dg[donor_arr]
        _, _, vt = np.linalg.svd(Y_dc_full, full_matrices=False)
        V = vt[:n_c].T.copy()
        max_abs_idx = np.argmax(np.abs(V), axis=0)
        signs = np.sign(V[max_abs_idx, np.arange(V.shape[1])])
        signs = np.where(signs == 0.0, 1.0, signs)
        V *= signs[None, :]
        Z = (Y_full - mu_g[None, :]) @ V
        return np.asarray(Z, dtype=np.float64)

    S_within = np.zeros((G_sub, G_sub), dtype=np.float64)
    for s, e, ch, is_sp in reader.iter_cell_chunks():
        n_ch = e - s
        if n_ch > Y_buf_alloc.shape[0]:
            Y_buf_alloc = np.empty((n_ch, G_sub), dtype=np.float64)
        Y_sub_c = _fill_log1p_cp10k_subchunk(ch, is_sp, top_g, col_map, G, Y_buf_alloc)
        Y_sub_c -= mu_dg[donor_arr[s:e]]
        S_within += Y_sub_c.T @ Y_sub_c

    S_within = 0.5 * (S_within + S_within.T)
    evals, evecs = np.linalg.eigh(S_within)
    order = np.argsort(evals)[::-1][:n_c]
    V = np.ascontiguousarray(evecs[:, order], dtype=np.float64)

    # Canonical sign convention: largest absolute loading in each eigenvector is positive
    max_abs_idx = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[max_abs_idx, np.arange(V.shape[1])])
    signs = np.where(signs == 0.0, 1.0, signs)
    V *= signs[None, :]

    # Pass 4: exact chunked projection Z = (Y_sub - mu_g) @ V
    Z = np.empty((N, n_c), dtype=np.float64)
    for s, e, ch, is_sp in reader.iter_cell_chunks():
        n_ch = e - s
        if n_ch > Y_buf_alloc.shape[0]:
            Y_buf_alloc = np.empty((n_ch, G_sub), dtype=np.float64)
        Y_sub_c = _fill_log1p_cp10k_subchunk(ch, is_sp, top_g, col_map, G, Y_buf_alloc)
        Y_sub_c -= mu_g[None, :]
        Z[s:e] = Y_sub_c @ V

    return np.asarray(Z, dtype=np.float64)


# =============================================================================
# 2. Rotation- & Cell-Order-Invariant Landmark Laplace-Beltrami Manifold
# =============================================================================


def _connected_components_bfs(adj: np.ndarray) -> tuple[int, np.ndarray]:
    """Pure-NumPy BFS connected components for symmetric non-negative adjacency matrix (zero SciPy)."""
    n = int(adj.shape[0])
    labels = np.full(n, -1, dtype=np.int64)
    comp = 0
    for start in range(n):
        if labels[start] >= 0:
            continue
        labels[start] = comp
        queue = [start]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            nbrs = np.flatnonzero(adj[u] > 0.0)
            for v in nbrs:
                vi = int(v)
                if labels[vi] < 0:
                    labels[vi] = comp
                    queue.append(vi)
        comp += 1
    return comp, labels


def _deterministic_farthest_point(
    Z_c: np.ndarray, K_target: int, block_size: int = 200_000
) -> np.ndarray:
    """Cell-order- and rotation-invariant farthest-point landmarking across all N cells in O(N * K * r)."""
    N = int(Z_c.shape[0])
    blk = max(1, int(block_size))
    best_d2 = -1.0
    best_idx = 0
    for s in range(0, N, blk):
        e = min(N, s + blk)
        d2 = np.sum(Z_c[s:e] ** 2, axis=1)
        loc = int(np.argmax(d2))
        val = float(d2[loc])
        if val > best_d2:
            best_d2 = val
            best_idx = s + loc

    landmarks = [best_idx]
    min_d2 = np.empty(N, dtype=np.float64)
    p0 = Z_c[best_idx]
    for s in range(0, N, blk):
        e = min(N, s + blk)
        diff = Z_c[s:e] - p0[None, :]
        min_d2[s:e] = np.sum(diff * diff, axis=1)

    while len(landmarks) < K_target:
        nxt = int(np.argmax(min_d2))
        if float(min_d2[nxt]) <= 1e-12:
            break
        landmarks.append(nxt)
        pn = Z_c[nxt]
        for s in range(0, N, blk):
            e = min(N, s + blk)
            diff = Z_c[s:e] - pn[None, :]
            d2_new = np.sum(diff * diff, axis=1)
            np.minimum(min_d2[s:e], d2_new, out=min_d2[s:e])

    return np.asarray(landmarks, dtype=np.int64)


def build_landmark_manifold(
    Z: np.ndarray,
    donor_idx: np.ndarray,
    D: int,
    X: np.ndarray,
    *,
    max_strata: int = 36,
    block_size: int = 200_000,
) -> dict[str, Any]:
    """Build rotation- and cell-order-invariant Laplace-Beltrami landmark manifold (zero SciPy)."""
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2:
        raise ValueError(f"Embedding Z must be 2D (N, r), got shape {Z_arr.shape}.")
    if not np.all(np.isfinite(Z_arr)):
        raise ValueError("Embedding Z contains NaN or Inf values.")
    N, r = Z_arr.shape
    _ = donor_idx, X  # preserved in public signature for design/donor alignment compatibility

    if N < 4:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "lm_arr": np.array([0], dtype=np.int64) if N > 0 else np.zeros(0, dtype=np.int64),
            "Z_sub": np.zeros((N, 0), dtype=np.float64),
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "m_int": 1.0,
            "k_eff": 1,
        }

    # Centered coordinates preserve exact Euclidean geometry & orthogonal rotation invariance
    Z_c = Z_arr - Z_arr.mean(axis=0, keepdims=True)
    K_target = int(np.clip(N // max(int(D) * 15, 60), 1, max(1, int(max_strata))))
    if K_target <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "lm_arr": np.array([0], dtype=np.int64),
            "Z_sub": Z_c,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "m_int": float(min(r, 4)),
            "k_eff": 1,
        }

    # 1. Deterministic farthest-point landmarking (isolates rare islands first)
    lm_arr = _deterministic_farthest_point(Z_c, K_target, block_size=block_size)
    L_pts = Z_c[lm_arr]
    K_tot = int(len(lm_arr))
    if K_tot <= 1:
        return {
            "strata": np.zeros(N, dtype=np.int64),
            "K_strata": 1,
            "lm_arr": lm_arr,
            "Z_sub": Z_c,
            "K_coarse_full": None,
            "n_comp": 1,
            "comp_labels": np.zeros(N, dtype=np.int64),
            "m_int": 1.0,
            "k_eff": 1,
        }
    L_norm2 = np.sum(L_pts * L_pts, axis=1)

    # 2. Streaming Voronoi assignment of all N cells
    strata = np.empty(N, dtype=np.int64)
    blk = max(1, int(block_size))
    for s in range(0, N, blk):
        e = min(N, s + blk)
        d2_b = L_norm2[None, :] - 2.0 * (Z_c[s:e] @ L_pts.T)
        strata[s:e] = np.argmin(d2_b, axis=1)

    # 3. Symmetric k_lm-NN Coifman-Lafon alpha=1 Laplace-Beltrami operator on landmarks
    k_lm = min(max(4, int(math.ceil(math.log2(max(K_tot, 4))))), K_tot - 1)
    d2_lm = np.maximum(L_norm2[:, None] + L_norm2[None, :] - 2.0 * (L_pts @ L_pts.T), 0.0)
    np.fill_diagonal(d2_lm, 0.0)
    d_lm = np.sqrt(d2_lm)
    idx_sort = np.argsort(d_lm, axis=1)

    # TwoNN intrinsic dimension estimate directly on landmark geometry
    if K_tot >= 4:
        ar = np.arange(K_tot)
        d1 = np.maximum(d_lm[ar, idx_sort[:, 1]], 1e-12)
        d2 = np.maximum(d_lm[ar, idx_sort[:, 2]], d1 + 1e-12)
        log_mu = np.log(d2 / d1)
        m_int = float(np.clip(1.0 / max(float(np.median(log_mu)), 1e-3), 1.0, min(float(r), 8.0)))
    else:
        m_int = float(min(r, 4))

    ar = np.arange(K_tot)
    sig_lm = np.maximum(d_lm[ar, idx_sort[:, max(k_lm // 2, 1)]], 1e-8)
    K_raw = np.zeros((K_tot, K_tot), dtype=np.float64)
    for ii in range(K_tot):
        nbrs = idx_sort[ii, 1 : k_lm + 1]
        K_raw[ii, nbrs] = np.exp(-0.5 * d2_lm[ii, nbrs] / (sig_lm[ii] * sig_lm[nbrs]))
    Kc = 0.5 * (K_raw + K_raw.T)
    Kc[Kc < 1e-3] = 0.0
    np.fill_diagonal(Kc, 1.0)
    q_lm = np.maximum(Kc.sum(axis=1), 1e-12)
    Kc = Kc / np.outer(q_lm, q_lm)

    n_comp, comp_lm = _connected_components_bfs(Kc)
    return {
        "strata": strata,
        "K_strata": K_tot,
        "lm_arr": lm_arr,
        "Z_sub": Z_c,
        "K_coarse_full": Kc,
        "n_comp": int(n_comp),
        "comp_labels": comp_lm[strata],
        "m_int": m_int,
        "k_eff": int(k_lm),
    }


# =============================================================================
# 3. Zero-SciPy Chunk-Safe Within-Donor Tangent Debiasing
# =============================================================================


def within_donor_tangent_debias(
    Y: Any,
    Z_c: np.ndarray,
    donor_idx: np.ndarray,
    strata: np.ndarray,
    ell: np.ndarray,
    C_kdg: np.ndarray,
    L_kd: np.ndarray,
    psi_kg: np.ndarray,
    X: np.ndarray,
    D: int,
    K: int,
    *,
    m_int: float = 4.0,
    kappa_amp: float = 1.0,
    chunk_cells: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-SciPy, chunk-safe, zero-donor-df within-donor local-PCA tangent debiasing.

    Estimates within-donor expression-vs-embedding tangent slopes inside each micro-stratum
    using a single streaming pass over ``Y`` (never importing SciPy or densifying ``Y``),
    applies positive-part James-Stein shrinkage, and softly adjusts ``C_kdg`` via
    ``C_kdg[k, d] * exp(-clip(delta_log, -2, 2))`` so counts remain strictly non-negative.

    Returns ``(C_out, valid_strata, da_only_strata)``.
    """
    Z_arr = np.asarray(Z_c, dtype=np.float64)
    donor_arr = np.asarray(donor_idx, dtype=np.int64).ravel()
    strata_arr = np.asarray(strata, dtype=np.int64).ravel()
    ell_arr = np.asarray(ell, dtype=np.float64).ravel()
    X_arr = np.asarray(X, dtype=np.float64)

    p = int(X_arr.shape[1])
    G = int(C_kdg.shape[2])
    r_emb = int(Z_arr.shape[1]) if Z_arr.ndim == 2 else 0
    r_max = int(np.clip(math.ceil(float(m_int)), 1, min(4, r_emb))) if r_emb > 0 else 0

    C_out = np.asarray(C_kdg, dtype=np.float64).copy()
    valid_strata = np.zeros(K, dtype=bool)
    da_only_strata = np.zeros(K, dtype=bool)

    # Phase 1: determine identifiable strata & per-stratum local tangent geometry using only Z_c
    tan_info: dict[int, dict[str, Any]] = {}
    for k in range(K):
        L_d_k = L_kd[k]
        present = L_d_k > 0.0
        n_pres = int(np.sum(present))
        if n_pres == 0:
            continue
        if n_pres <= p or np.linalg.matrix_rank(X_arr[present]) < p:
            da_only_strata[k] = True
            continue
        valid_strata[k] = True

        if r_max <= 0:
            continue
        idx_k = np.flatnonzero(strata_arr == k)
        if idx_k.size <= n_pres + r_max:
            continue

        d_k = donor_arr[idx_k]
        ed_k = ell_arr[idx_k]
        Zk_raw = Z_arr[idx_k]
        mean_k = Zk_raw.mean(axis=0)
        Zk_centered = Zk_raw - mean_k[None, :]
        if r_emb > r_max:
            gram_k = Zk_centered.T @ Zk_centered
            gram_k = 0.5 * (gram_k + gram_k.T)
            ev_k, ec_k = np.linalg.eigh(gram_k)
            ord_k = np.argsort(ev_k)[::-1]
            ev_k = np.maximum(ev_k[ord_k], 0.0)
            s_k = np.sqrt(ev_k)
            r_tan = min(r_max, int(np.sum(s_k > 1e-8 * max(float(s_k[0]), 1e-12))))
            if r_tan == 0:
                continue
            V_k = np.ascontiguousarray(ec_k[:, ord_k[:r_tan]], dtype=np.float64)
            Zk = Zk_centered @ V_k
        else:
            r_tan = r_emb
            V_k = np.eye(r_emb, dtype=np.float64)
            Zk = Zk_centered

        z_bar_d = np.zeros((D, r_tan), dtype=np.float64)
        pres_idx = np.flatnonzero(present)
        for a in range(r_tan):
            num_a = np.bincount(d_k, weights=ed_k * Zk[:, a], minlength=D)
            z_bar_d[pres_idx, a] = num_a[pres_idx] / L_d_k[pres_idx]
        u_k = z_bar_d[pres_idx].mean(axis=0)

        dz_all = Zk - z_bar_d[d_k]
        S_zz = (dz_all.T * ed_k[None, :]) @ dz_all
        S_zz = 0.5 * (S_zz + S_zz.T)
        reg = 1e-3 * max(float(np.trace(S_zz)) / float(r_tan), 1e-12)
        tan_info[k] = {
            "present": present,
            "pres_idx": pres_idx,
            "r_tan": r_tan,
            "mean_k": mean_k,
            "V_k": V_k,
            "z_bar_d": z_bar_d,
            "u_k": u_k,
            "S_zz": S_zz,
            "reg": reg,
            "mean_ell_k": float(np.mean(ed_k)),
        }

    if not tan_info:
        return C_out, valid_strata, da_only_strata

    # Phase 2: single streaming pass over Y to accumulate S_zy[k, :r_tan, :] for all active strata
    active_k_mask = np.zeros(K, dtype=bool)
    for k in tan_info:
        active_k_mask[k] = True

    S_zy_all = np.zeros((K, r_max, G), dtype=np.float64)
    reader = _CellMatrixReader(Y, chunk_cells=chunk_cells)

    for s, e, ch, is_sp in reader.iter_cell_chunks():
        n_ch = e - s
        st_c = strata_arr[s:e]
        act_cell = active_k_mask[st_c]
        if not np.any(act_cell):
            continue
        d_c = donor_arr[s:e]
        Z_ch = Z_arr[s:e]

        # Build chunk-local dz (n_ch, r_max) only for active cells
        dz_ch = np.zeros((n_ch, r_max), dtype=np.float64)
        present_ks = np.unique(st_c[act_cell])
        for kv in present_ks:
            ki = int(kv)
            info = tan_info[ki]
            mk = st_c == ki
            r_t = info["r_tan"]
            Zk_ch = (Z_ch[mk] - info["mean_k"][None, :]) @ info["V_k"]
            dz_ch[mk, :r_t] = Zk_ch - info["z_bar_d"][d_c[mk]]

        if is_sp:
            assert isinstance(ch, _SimpleCSR)
            nnz = int(ch.indptr[n_ch])
            if nnz == 0:
                continue
            data_c = np.asarray(ch.data[:nnz], dtype=np.float64)
            idx_c = np.asarray(ch.indices[:nnz], dtype=np.int64)
            row_ids = np.repeat(np.arange(n_ch, dtype=np.int64), np.diff(ch.indptr[: n_ch + 1]))
            k_nz = st_c[row_ids]
            nz_act = active_k_mask[k_nz]
            if not np.any(nz_act):
                continue
            row_a = row_ids[nz_act]
            k_a = k_nz[nz_act]
            g_a = idx_c[nz_act]
            v_a = data_c[nz_act]
            bucket_kg = k_a * G + g_a
            for a in range(r_max):
                w_a = dz_ch[row_a, a] * v_a
                S_zy_all[:, a, :] += np.bincount(
                    bucket_kg, weights=w_a, minlength=K * G
                ).reshape(K, G)
        else:
            dense_c = np.asarray(ch, dtype=np.float64)
            for kv in present_ks:
                ki = int(kv)
                info = tan_info[ki]
                mk = st_c == ki
                r_t = info["r_tan"]
                S_zy_all[ki, :r_t, :] += dz_ch[mk, :r_t].T @ dense_c[mk]

    # Phase 3: solve ridge tangent slopes, apply positive-part James-Stein shrinkage, softly adjust C_out
    for k, info in tan_info.items():
        r_t = info["r_tan"]
        pres_idx = info["pres_idx"]
        L_d_k = L_kd[k]
        S_zz = info["S_zz"]
        reg = info["reg"]
        S_zy = S_zy_all[k, :r_t, :]

        slope_rg = np.linalg.solve(S_zz + reg * np.eye(r_t, dtype=np.float64), S_zy)
        Ck = C_out[k]
        rate_pool_k = Ck[pres_idx].sum(axis=0) / max(float(L_d_k[pres_idx].sum()), 1e-12)
        var_per_ell = np.maximum(
            rate_pool_k * (kappa_amp + psi_kg[k] * info["mean_ell_k"] * rate_pool_k), 1e-12
        )
        q_slope = np.maximum(np.sum(slope_rg * S_zy, axis=0), 0.0)
        chi2_slope = q_slope / var_per_ell
        js_shrink = np.maximum(0.0, 1.0 - float(r_t) / np.maximum(chi2_slope, 1e-12))
        slope_shrunk = slope_rg * js_shrink[None, :]

        z_bar_d = info["z_bar_d"]
        u_k = info["u_k"]
        for d in pres_idx:
            shift_rate = (z_bar_d[d] - u_k) @ slope_shrunk
            rate_d = Ck[d] / L_d_k[d]
            denom_r = np.maximum(0.5 * (rate_d + rate_pool_k), 1e-10)
            delta_log = np.clip(shift_rate / denom_r, -2.0, 2.0)
            Ck[d] = Ck[d] * np.exp(-delta_log)
        C_out[k] = Ck

    return C_out, valid_strata, da_only_strata


# =============================================================================
# 4. Weighted Simes Omnibus & Nystrom Cell Isoclines (Zero SciPy)
# =============================================================================


def combine_weighted_simes(
    p_mg: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Exact PRDS-guaranteed Weighted Simes combination across M tests."""
    p_arr = np.asarray(p_mg, dtype=np.float64)
    if p_arr.ndim == 1:
        return np.clip(np.nan_to_num(p_arr, nan=1.0), 0.0, 1.0)
    M, G = p_arr.shape
    if M == 0:
        return np.ones(G, dtype=np.float64)
    p_clean = np.clip(np.nan_to_num(p_arr, nan=1.0), 0.0, 1.0)
    if M == 1:
        return p_clean[0].copy()
    if weights is None:
        w = np.full(M, 1.0 / float(M), dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
        if w.size != M:
            raise ValueError(f"weights length ({w.size}) must match M={M}.")
        w_sum = float(w.sum())
        w = (w / w_sum) if w_sum > 1e-12 else np.full(M, 1.0 / float(M), dtype=np.float64)
    order = np.argsort(p_clean, axis=0)
    p_srt = np.take_along_axis(p_clean, order, axis=0)
    w_cum = np.cumsum(w[order], axis=0)
    return np.clip(np.min(p_srt / np.maximum(w_cum, 1e-12), axis=0), 0.0, 1.0)


def interpolate_cell_isoclines(
    stratum_vals: np.ndarray,
    strata: np.ndarray,
    valid_strata: np.ndarray | None,
    K_coarse: np.ndarray | None = None,
    *,
    n_smooth: int = 2,
) -> np.ndarray:
    """Zero-subsampling Nystrom Laplace-Beltrami diffusion synthesis of cell-level isoclines."""
    vals = np.asarray(stratum_vals, dtype=np.float64)
    strata_arr = np.asarray(strata, dtype=np.int64).ravel()
    is_1d = vals.ndim == 1
    v_mat = vals[:, None] if is_1d else vals
    K = int(v_mat.shape[0])
    val_mask_k = (
        np.ones(K, dtype=np.float64)
        if valid_strata is None
        else np.asarray(valid_strata, dtype=np.float64).ravel()
    )

    if K_coarse is not None:
        Kc = np.asarray(K_coarse, dtype=np.float64)
        Kc_v = Kc * val_mask_k[None, :]
        dc = Kc_v.sum(axis=1)
        inv_dc = np.where(dc > 1e-12, 1.0 / np.maximum(dc, 1e-12), 0.0)
        Pc = inv_dc[:, None] * Kc_v
        v = np.nan_to_num(v_mat, nan=0.0) * val_mask_k[:, None]
        for _ in range(max(0, int(n_smooth))):
            v = Pc @ v
        out = v[strata_arr]
    else:
        out = np.nan_to_num(v_mat, nan=0.0)[strata_arr]
    return out[:, 0] if is_1d else out


# =============================================================================
# Internal Statistical Building Blocks (Sufficient Stats, Standardization, CR2)
# =============================================================================


def _amplification(C, Q, CYe, ell, donor_idx, detected, singletons):
    """Low-occupancy Fano estimate from streamed first and second moments.

    Inspired by Isocline 0.7 (MIT). Weight by non-detection probability,
    after removing variation explained by cell library size.
    """
    positive = ell > 0
    n = int(positive.sum())
    keep = (detected >= 5) & (detected < n)
    if keep.sum() < 10 or np.bincount(donor_idx[positive]).max() <= 1:
        return 1.
    total, squares, cross = (a.sum(axis=(0, 1))[keep] for a in (C, Q, CYe))
    depth = ell.sum()
    rate = total / depth
    residual = squares - 2 * rate * cross + rate**2 * (ell @ ell)
    fano = residual / total
    weights = (1. - detected[keep] / n)**4
    order = np.argsort(fano)
    cumulative = np.cumsum(weights[order])
    excess = max(0., float(fano[order[np.searchsorted(cumulative, cumulative[-1]/2)]]) - 1.)
    # A large read gain should also deplete single-read detections.
    # For Poisson molecules, P(Y=1) = -P(Y=0) log P(Y=0).
    # Attenuate biological excess using the deficit relative to that
    # prediction, continuously and conservatively near the UMI limit.
    zero = 1. - detected[keep] / n
    expected = -zero * np.log(zero)
    ratio = (weights @ singletons[keep]) / (n * (weights @ expected))
    return 1. + excess * max(0., 1. - ratio)**4


def _replicated_niches(z, strata, donors, eligible):
    """Compare adjacent components along their centroid axis at each single-linkage merge.

    Isocline 0.7 (MIT) inspired donor-deletion BIC. Hold mixture parameters
    fixed and remove the strongest donor's log likelihood gain. Require an
    actual density valley so a split through a single broad mode cannot win
    on skew alone. No condition labels enter the comparison.
    """
    passed = np.zeros_like(eligible)
    if eligible.size < 2 or not z.shape[1]:
        return passed
    members = [np.flatnonzero(strata == k) for k in range(len(eligible))]
    # An island can contain several landmarks. Test the separation again
    # when the island first joins the main trajectory.
    centres = np.array([z[idx].mean(axis=0) for idx in members])
    left, right = np.triu_indices(len(members), 1)
    distances = np.sum((centres[left] - centres[right])**2, axis=1)
    component = np.arange(len(members))
    for edge in np.argsort(distances, kind="stable"):
        a, b = component[left[edge]], component[right[edge]]
        if a == b:
            continue
        ca, cb = np.flatnonzero(component == a), np.flatnonzero(component == b)
        component[cb] = a
        ia = np.concatenate([members[i] for i in ca])
        ib = np.concatenate([members[i] for i in cb])
        if min(ia.size, ib.size) < 2 or any(np.unique(donors[i]).size < 2 for i in (ia, ib)):
            continue
        origin = z[ia].mean(axis=0)
        axis = z[ib].mean(axis=0) - origin
        length2 = float(axis @ axis)
        if length2 <= 0:
            continue
        idx = np.r_[ia, ib]
        x = (z[idx] - origin) @ (axis / length2)
        m = ia.size
        var = max(float(x.var()), 1e-15)
        parts = []
        for group in (x[:m], x[m:]):
            v = max(float(group.var()), var * 1e-6)
            points = np.r_[x, 0., .5, 1.]
            parts.append(np.log(group.size / x.size) - .5 * (np.log(v) + (points - group.mean())**2 / v))
        mixture = np.logaddexp(*parts)
        if mixture[-2] >= min(mixture[-1], mixture[-3]):
            continue
        # A fitted two-Gaussian valley can be an artefact of cutting a
        # continuous trajectory in two. Require a matching empirical dip
        # with the one-dimensional Scott bandwidth.
        bandwidth = np.sqrt(var) * len(x)**(-.2)
        density = [np.exp(-.5*((x-t)/bandwidth)**2).sum() for t in (0., .5, 1.)]
        if density[1] >= min(density[0], density[2]):
            continue
        gain = mixture[:-3] + .5 * (np.log(var) + (x - x.mean())**2 / var)
        _, codes = np.unique(donors[idx], return_inverse=True)
        contributions = np.bincount(codes, weights=gain)
        retained = contributions.sum() - contributions.max()
        if 2 * retained > (2 + z.shape[1]) * np.log(x.size):
            if ia.size <= ib.size:
                passed[ca] = True
            if ib.size <= ia.size:
                passed[cb] = True
    return passed & eligible


def _dispersion_companion(reader, donors, X, contrast, ell, amp, n_threads, use_native,
                          gene_names=None, donor_names=None):
    """Marginal cell dispersion with donor CR2. Tile genes, then adjust once."""
    from ..dispersion_test import test_differential_dispersion
    from ..exact_inference import DonorEvidence
    from ..huber_nb import _infer_discrete_contrast_groups

    labels = _infer_discrete_contrast_groups(X, contrast, min_per_group=2)
    if labels is None or np.unique(labels).size != 2:
        raise ValueError("test_dispersion requires two identifiable arms with replicated donors")
    # Orient the comparison by the estimable contrast, independent of coding.
    direction, _ = _contrast_gauge_direction(X, contrast)
    if direction[labels == 1].mean() < direction[labels == 0].mean():
        labels = 1 - labels
    positive = ell > 0
    d = donors[positive]
    groups = labels[d]
    n, g = reader.shape
    # Centre exposure within arm so a global mean shift cannot act as a
    # differential sequencing-depth offset. Do not use tiny gene tiles for normalisation.
    depth = ell[positive].copy()
    for arm in (0, 1):
        mask = groups == arm
        if np.unique(d[mask]).size < 2:
            raise ValueError("Dispersion needs two positive-depth donors per arm")
        depth[mask] /= depth[mask].mean()
    width = max(1, (2**21) // n)
    pieces = []
    ev_pieces = []
    for start in range(0, g, width):
        end = min(g, start + width)
        tile = np.zeros((end-start, n))
        for s, e, ch, sparse in reader.iter_cell_chunks():
            if sparse:
                ch = _canonicalize_csr_if_needed(ch)
                cols = ch.indices[:int(ch.indptr[e-s])]
                take = np.flatnonzero((cols >= start) & (cols < end))
                rows = np.searchsorted(ch.indptr, take, side="right") - 1
                tile[cols[take]-start, s+rows] = ch.data[take]
            else:
                tile[:, s:e] = ch[:, start:end].T
        fids_tile = None if gene_names is None else gene_names[start:end]
        part = test_differential_dispersion(
            tile[:, positive] / amp, X[d], groups, clusters=d if n > len(X) else None,
            size_factors=depth, use_sample_weights=False, n_threads=n_threads,
            backend="auto" if use_native else "python", return_evidence=True,
            feature_ids=fids_tile, donor_ids=donor_names)
        ev_pieces.append(part.pop("donor_evidence"))
        pieces.append(part)
    out = {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}
    out["q_disp"] = bh_adjust(out["p_disp"])
    ev0 = ev_pieces[0]
    disp_ev = DonorEvidence(
        donor_ids=ev0.donor_ids,
        orth_scores=np.concatenate([e.orth_scores for e in ev_pieces], axis=1),
        feature_ids=tuple(f for e in ev_pieces for f in e.feature_ids),
        n_obs=ev0.n_obs,
        arm_labels=ev0.arm_labels,
        design_type=ev0.design_type,
        modality="manifold_dispersion",
    )
    return {"dispersion": out, "dispersion_evidence": disp_ev, "p_disp": out["p_disp"], "q_disp": out["q_disp"]}


def _compute_strata_sufficient_stats(
    reader: _CellMatrixReader,
    donor_idx: np.ndarray,
    strata: np.ndarray,
    K: int,
    D: int,
    *,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Single-pass streaming cell-level sufficient statistics using accumulate_csr_strata."""
    from ..manifold_backend import accumulate_csr_strata

    N, G = reader.shape
    donor_i32 = np.ascontiguousarray(donor_idx, dtype=np.int32)
    strata_i32 = np.ascontiguousarray(strata, dtype=np.int32)
    ell = np.empty(N, dtype=np.float64)

    # Exact N == D bulk fast path (1 cell per donor, K == 1)
    counts_per_d = np.bincount(donor_idx, minlength=D)
    if N == D and K == 1 and bool(np.all(counts_per_d == 1)):
        C = np.zeros((1, D, G), dtype=np.float64)
        for s, e, ch, is_sp in reader.iter_cell_chunks():
            _check_chunk_counts_finite_nonneg(ch, is_sp)
            dense_c = ch.toarray().astype(np.float64, copy=False) if is_sp else np.asarray(ch, dtype=np.float64)
            ell[s:e] = dense_c.sum(axis=1)
            C[0, donor_idx[s:e], :] = dense_c
        L = np.zeros((1, D), dtype=np.float64)
        L[0, donor_idx] = ell
        return {
            "C": C,
            "L": L,
            "kappa_amp": 1.,
            "kappa": np.ones((1, D), dtype=np.float64),
            "rho": np.ones((1, D), dtype=np.float64),
            "psi_cell": np.zeros((1, G), dtype=np.float64),
            "count": np.ones((1, D), dtype=np.int64),
            "ell": ell,
        }

    KD = K * D
    detected = np.zeros(G, dtype=np.int64)
    singletons = np.zeros_like(detected)
    out_state: dict[str, np.ndarray] | None = None
    C_dense: np.ndarray | None = None
    Q_dense: np.ndarray | None = None
    CYe_dense: np.ndarray | None = None
    L_dense: np.ndarray | None = None
    S2_dense: np.ndarray | None = None
    T3_dense: np.ndarray | None = None
    cnt_dense: np.ndarray | None = None

    for s, e, ch, is_sp in reader.iter_cell_chunks():
        _check_chunk_counts_finite_nonneg(ch, is_sp)
        n_ch = e - s
        if is_sp:
            assert isinstance(ch, _SimpleCSR)
            ch_can = _canonicalize_csr_if_needed(ch)
            nnz = int(ch_can.indptr[n_ch])
            singletons += np.bincount(ch_can.indices[:nnz][ch_can.data[:nnz] == 1], minlength=G)
            detected += np.bincount(ch_can.indices[:nnz][ch_can.data[:nnz] > 0], minlength=G)
            ell_c = _csr_row_sums_f64(ch_can.indptr, ch_can.data, n_ch)
            ell[s:e] = ell_c
            if out_state is None and C_dense is not None:
                # Promote existing dense accumulators into sparse out_state for mixed chunk streams
                assert Q_dense is not None and CYe_dense is not None
                assert L_dense is not None and S2_dense is not None and T3_dense is not None and cnt_dense is not None
                out_state = {
                    "C": np.ascontiguousarray(C_dense.reshape(K, D, G), dtype=np.float64),
                    "Q": np.ascontiguousarray(Q_dense.reshape(K, D, G), dtype=np.float64),
                    "CYe": np.ascontiguousarray(CYe_dense.reshape(K, D, G), dtype=np.float64),
                    "L": np.ascontiguousarray(L_dense.reshape(K, D), dtype=np.float64),
                    "S2": np.ascontiguousarray(S2_dense.reshape(K, D), dtype=np.float64),
                    "T3": np.ascontiguousarray(T3_dense.reshape(K, D), dtype=np.float64),
                    "count": np.ascontiguousarray(cnt_dense.reshape(K, D), dtype=np.int64),
                }
                C_dense = Q_dense = CYe_dense = L_dense = S2_dense = T3_dense = cnt_dense = None
            idx_ch = np.asarray(ch_can.indices)
            if not np.issubdtype(idx_ch.dtype, np.integer):
                raise ValueError(f"CSR indices must have integer dtype, got {idx_ch.dtype}.")
            if idx_ch.size > 0 and (
                int(np.min(idx_ch)) < 0
                or int(np.max(idx_ch)) >= G
                or int(np.max(idx_ch)) > ((1 << 31) - 1)
            ):
                raise ValueError(
                    f"CSR column indices out of bounds for G={G}: "
                    f"min={int(np.min(idx_ch))}, max={int(np.max(idx_ch))}."
                )
            out_state = accumulate_csr_strata(
                np.ascontiguousarray(ch_can.data, dtype=np.float64),
                np.ascontiguousarray(idx_ch, dtype=np.int32),
                np.ascontiguousarray(ch_can.indptr, dtype=np.int64),
                donor_i32[s:e],
                strata_i32[s:e],
                ell_c,
                K,
                D,
                G,
                reset_outputs=(out_state is None),
                out_state=out_state,
                n_threads=n_threads,
                use_native=use_native,
            )
        else:
            dense_c = np.asarray(ch, dtype=np.float64)
            singletons += np.count_nonzero(dense_c == 1, axis=0)
            detected += np.count_nonzero(dense_c, axis=0)
            ell_c = dense_c.sum(axis=1)
            ell[s:e] = ell_c
            if out_state is not None:
                # Mixed chunk stream fallback: update existing sparse state directly
                b_c = strata[s:e] * D + donor_idx[s:e]
                C_f = out_state["C"].reshape(KD, G)
                Q_f = out_state["Q"].reshape(KD, G)
                CYe_f = out_state["CYe"].reshape(KD, G)
                np.add.at(C_f, b_c, dense_c)
                np.add.at(Q_f, b_c, dense_c * dense_c)
                np.add.at(CYe_f, b_c, dense_c * ell_c[:, None])
                out_state["L"] += np.bincount(b_c, weights=ell_c, minlength=KD).reshape(K, D)
                out_state["S2"] += np.bincount(b_c, weights=ell_c ** 2, minlength=KD).reshape(K, D)
                out_state["T3"] += np.bincount(b_c, weights=ell_c ** 3, minlength=KD).reshape(K, D)
                out_state["count"] += np.bincount(b_c, minlength=KD).astype(np.int64).reshape(K, D)
            else:
                if C_dense is None:
                    C_dense = np.zeros((KD, G), dtype=np.float64)
                    Q_dense = np.zeros((KD, G), dtype=np.float64)
                    CYe_dense = np.zeros((KD, G), dtype=np.float64)
                    L_dense = np.zeros(KD, dtype=np.float64)
                    S2_dense = np.zeros(KD, dtype=np.float64)
                    T3_dense = np.zeros(KD, dtype=np.float64)
                    cnt_dense = np.zeros(KD, dtype=np.int64)
                assert Q_dense is not None and CYe_dense is not None
                assert L_dense is not None and S2_dense is not None and T3_dense is not None and cnt_dense is not None
                b_c = strata[s:e] * D + donor_idx[s:e]
                uniq_b = np.unique(b_c)
                for bv in uniq_b:
                    bi = int(bv)
                    mb = b_c == bi
                    sub = dense_c[mb]
                    ec = ell_c[mb]
                    C_dense[bi] += sub.sum(axis=0)
                    Q_dense[bi] += np.einsum("ij,ij->j", sub, sub)
                    CYe_dense[bi] += ec @ sub
                L_dense += np.bincount(b_c, weights=ell_c, minlength=KD)
                S2_dense += np.bincount(b_c, weights=ell_c ** 2, minlength=KD)
                T3_dense += np.bincount(b_c, weights=ell_c ** 3, minlength=KD)
                cnt_dense += np.bincount(b_c, minlength=KD).astype(np.int64)

    if out_state is not None:
        C = out_state["C"]
        Q = out_state["Q"]
        CYe = out_state["CYe"]
        L = out_state["L"]
        S2 = out_state["S2"]
        T3 = out_state["T3"]
        cnt = out_state["count"]
    elif C_dense is not None:
        assert Q_dense is not None and CYe_dense is not None
        assert L_dense is not None and S2_dense is not None and T3_dense is not None and cnt_dense is not None
        C = C_dense.reshape(K, D, G)
        Q = Q_dense.reshape(K, D, G)
        CYe = CYe_dense.reshape(K, D, G)
        L = L_dense.reshape(K, D)
        S2 = S2_dense.reshape(K, D)
        T3 = T3_dense.reshape(K, D)
        cnt = cnt_dense.reshape(K, D)
    else:
        C = np.zeros((K, D, G), dtype=np.float64)
        Q = np.zeros((K, D, G), dtype=np.float64)
        CYe = np.zeros((K, D, G), dtype=np.float64)
        L = np.zeros((K, D), dtype=np.float64)
        S2 = np.zeros((K, D), dtype=np.float64)
        T3 = np.zeros((K, D), dtype=np.float64)
        cnt = np.zeros((K, D), dtype=np.int64)

    amp = _amplification(C, Q, CYe, ell, donor_idx, detected, singletons)
    # Counts and exposures are divided by amp after the tangent pass.
    kappa = np.ones((K, D), dtype=np.float64)
    rho = np.where(L > 0.0, S2 / np.maximum(L * L, 1e-30), 1.0)

    # Exact within-donor cell overdispersion psi_cell (K, G) via method-of-moments + EB binning
    num_psi = np.zeros((K, G), dtype=np.float64)
    den_psi = np.zeros((K, G), dtype=np.float64)
    for k in range(K):
        for d in range(D):
            if L[k, d] <= 0.0 or rho[k, d] >= 0.999 or cnt[k, d] < 2:
                continue
            Ld, S2d, T3d, rd = float(L[k, d]), float(S2[k, d]), float(T3[k, d]), float(rho[k, d])
            lam = C[k, d] / Ld
            ss_res = Q[k, d] - 2.0 * lam * CYe[k, d] + (lam * lam) * S2d
            c_pois = max(Ld - S2d / Ld, 0.0)
            c_psi = max(S2d - 2.0 * T3d / Ld + rd * S2d, 0.0)
            num_psi[k] += ss_res - amp * lam * c_pois
            den_psi[k] += (lam * lam) * c_psi

    # Release large intermediate accumulators Q and CYe promptly
    del Q, CYe, out_state

    psi_raw = np.where(den_psi > 1e-24, np.maximum(0.0, num_psi / np.maximum(den_psi, 1e-24)), 0.0)
    psi_cell = np.zeros_like(psi_raw)
    for k in range(K):
        tot_g = C[k].sum(axis=0)
        expr = tot_g > 0.0
        n_expr = int(np.sum(expr))
        if n_expr > 20 and bool(np.any(psi_raw[k, expr] > 0.0)):
            lg = np.log1p(tot_g[expr] / amp)
            p_m = psi_raw[k, expr]
            n_bins = min(10, max(2, int(math.sqrt(n_expr) / 5.0)))
            qs = np.quantile(lg, np.linspace(0.0, 1.0, n_bins + 1))
            prior_m = np.full_like(p_m, float(np.median(p_m)))
            for b in range(n_bins):
                mb = (lg >= qs[b]) & (lg <= qs[b + 1] + 1e-12)
                if np.any(mb):
                    prior_m[mb] = float(np.median(p_m[mb]))
            med_tot = max(float(np.median(tot_g[expr])), 10.0 * amp)
            w_g = tot_g[expr] / (tot_g[expr] + med_tot)
            psi_cell[k, expr] = np.clip(w_g * p_m + (1.0 - w_g) * prior_m, 0.0, 20.0)
        else:
            psi_cell[k] = np.clip(psi_raw[k], 0.0, 20.0)

    return {
        "C": C,
        "L": L,
        "kappa_amp": amp,
        "kappa": kappa,
        "rho": rho,
        "psi_cell": psi_cell,
        "count": cnt,
        "ell": ell,
    }


def _build_standardized_atom(
    w_k: np.ndarray,
    C_kdg: np.ndarray,
    L_kd: np.ndarray,
    kappa_kd: np.ndarray,
    rho_kd: np.ndarray,
    psi_kg: np.ndarray,
    X: np.ndarray,
    *,
    min_coverage: float = 0.85,
    warn_partial: bool = False,
    meta_out: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Exact DA-free direct standardization of micro-strata to fixed reference measure ``w_k``.

    Enforces a strict shared-support guard (``cov_d >= 1 - 1e-9`` when ``<= 2`` support
    strata exist; ``cov_d >= min_coverage`` otherwise) so missing a high-weight stratum
    cannot alter a donor's estimand under zero DE.
    """
    _, D, G = C_kdg.shape
    p = int(X.shape[1])
    supp = np.flatnonzero(w_k > 1e-12)
    if supp.size == 0:
        return None
    wk = w_k[supp] / float(w_k[supp].sum())
    cov_thresh = (1.0 - 1e-9) if supp.size <= 2 else float(min_coverage)

    C_out = np.zeros((D, G), dtype=np.float64)
    L_out = np.zeros(D, dtype=np.float64)
    k_num = np.zeros(D, dtype=np.float64)
    r_num = np.zeros(D, dtype=np.float64)
    max_missing_w = 0.0
    for d in range(D):
        pres = L_kd[supp, d] > 0.0
        cov_d = float(np.sum(wk[pres]))
        if cov_d < cov_thresh:
            continue
        miss_d = max(0.0, 1.0 - cov_d)
        if miss_d > max_missing_w:
            max_missing_w = miss_d
        pres_i = np.flatnonzero(pres)
        k_ids = supp[pres_i]
        L_pres = L_kd[k_ids, d]
        L_ref = float(L_pres.sum())
        alphas = (wk[pres_i] / cov_d) * (L_ref / L_pres)
        C_out[d] = alphas @ C_kdg[k_ids, d, :]
        L_out[d] = float(np.sum(alphas * L_pres))
        k_num[d] = float(np.sum((alphas * alphas) * kappa_kd[k_ids, d] * L_pres))
        r_num[d] = float(np.sum((alphas * alphas) * rho_kd[k_ids, d] * (L_pres * L_pres)))

    active = L_out > 0.0
    if int(np.sum(active)) <= p or np.linalg.matrix_rank(X[active]) < p:
        return None

    if meta_out is not None:
        meta_out["max_missing_stratum_weight"] = float(max_missing_w)
    if warn_partial and max_missing_w > 0.05:
        warnings.warn(
            f"Direct standardization retained donor(s) missing up to {max_missing_w * 100.0:.1f}% "
            "of reference stratum weight; interpret global standardized rates with partial-support caution.",
            UserWarning,
            stacklevel=2,
        )

    kappa_out = np.where(active, k_num / np.maximum(L_out, 1e-12), 1.0)
    rho_out = np.where(active, r_num / np.maximum(L_out * L_out, 1e-12), 1.0)
    psi_out = np.sum(wk[:, None] * psi_kg[supp], axis=0)
    return C_out, L_out, kappa_out, rho_out, psi_out


def _fit_smooth_dispersion_trend(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    rho_d: np.ndarray,
    psi_g: np.ndarray,
    gamma_d: np.ndarray,
    X: np.ndarray,
) -> np.ndarray:
    """Smooth mean-dispersion trend tau2_trend(log_mean_g) for Pairwise-Hodge initialization."""
    _, G = C_dg.shape
    p = int(X.shape[1])
    active = L_d > 0.0
    Da = int(np.sum(active))
    if Da <= p:
        return np.full(G, 0.05, dtype=np.float64)

    eff_L = np.maximum(L_d * np.exp(gamma_d), 1e-12)
    Q, _ = np.linalg.qr(X[active], mode="reduced")
    La = eff_L[active]
    ka = kappa_d[active]
    ra = rho_d[active]
    Ca = C_dg[active]

    y_init = np.log((Ca + 0.5 * ka[:, None]) / La[:, None])
    beta0 = Q.T @ y_init
    mu0 = La[:, None] * np.exp(np.clip(Q @ beta0, -20.0, 20.0))
    one_m_h = np.maximum(1.0 - np.sum(Q * Q, axis=1), 0.05)[:, None]
    ss_num = np.sum(
        (Ca - mu0) ** 2 - one_m_h * (ka[:, None] * mu0 + ra[:, None] * psi_g[None, :] * (mu0 * mu0)),
        axis=0,
    )
    ss_den = np.sum(one_m_h * (mu0 * mu0), axis=0)
    tau2_mom = np.where(ss_den > 1e-12, np.maximum(0.0, ss_num / np.maximum(ss_den, 1e-12)), 0.05)

    tot_g = Ca.sum(axis=0)
    expr = tot_g > 0.0
    tau2_trend = np.full(G, 0.05, dtype=np.float64)
    n_expr = int(np.sum(expr))
    if n_expr >= 20:
        lm = np.log1p(np.mean(Ca[:, expr] / La[:, None], axis=0) * float(np.median(La)))
        t_raw = np.clip(tau2_mom[expr], 1e-4, 4.0)
        nu = max(Da - p, 1)
        med_to_mean = 1.0 / max((1.0 - 2.0 / (9.0 * nu)) ** 3, 0.4)
        n_bins = min(10, max(2, int(math.sqrt(n_expr) / 6.0)))
        qs = np.unique(np.quantile(lm, np.linspace(0.02, 0.98, n_bins)))
        if qs.size >= 2:
            edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
            bx: list[float] = []
            bv: list[float] = []
            for b in range(qs.size):
                mb = (lm >= edges[b]) & (lm < edges[b + 1])
                if int(np.sum(mb)) >= 8:
                    bx.append(float(np.median(lm[mb])))
                    tb = t_raw[mb]
                    lo, hi = np.quantile(tb, [0.10, 0.90])
                    bv.append(float(np.clip(np.mean(np.clip(tb, lo, hi)), 1e-3, 4.0)))
            if len(bx) >= 2:
                tau2_trend[expr] = np.interp(lm, bx, bv)
            else:
                tau2_trend[expr] = float(np.clip(float(np.median(t_raw)) * med_to_mean, 1e-3, 4.0))
        else:
            tau2_trend[expr] = float(np.clip(float(np.median(t_raw)) * med_to_mean, 1e-3, 4.0))
    else:
        tau2_trend[:] = float(np.clip(float(np.median(tau2_mom)), 1e-3, 4.0))
    return tau2_trend


def _contrast_gauge_direction(Xa: np.ndarray, contrast: np.ndarray) -> tuple[np.ndarray, float]:
    """Return affine- and unit-scaling-invariant donor vector v in col(Xa) with c^T u = 1 and its span."""
    col_scale = np.linalg.norm(Xa, axis=0)
    col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    Xs = Xa / col_scale[None, :]
    cs = contrast / col_scale
    Q, R = np.linalg.qr(Xs, mode="reduced")
    try:
        z = np.linalg.solve(R.T, cs)
    except np.linalg.LinAlgError:
        z = np.linalg.pinv(R.T, rcond=1e-12) @ cs
    denom = float(z @ z)
    if not math.isfinite(denom) or denom <= 1e-30:
        return np.zeros(Xa.shape[0], dtype=np.float64), 0.0
    v = (Q @ z) / denom
    v_centered = v - float(np.mean(v))
    span = float(np.max(v_centered) - np.min(v_centered))
    return v_centered, span


def _compute_donor_bm_df_and_vgauge(
    Xa: np.ndarray,
    W_dg: np.ndarray,
    contrast: np.ndarray,
    Sigma_gamma_temp: np.ndarray | None,
    *,
    compute_vgauge: bool = True,
    donor_variance: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact unmoderated donor Bell-McCaffrey df_bm (<= n_inf - p) and Hodge V_gauge.

    Uses column-equilibrated QR (zero ridge distortion, exact scale/affine invariance) and the
    O(D p^2 + p^3) Bell-McCaffrey trace identity tr(G^2) = sum q^4 - 2 sum h q^4 + tr((S^-1 K)^2)
    with strict deletion-estimability gating (h_d < 1 - 1e-6 on all contrast-supporting donors).
    """
    Da, p = int(Xa.shape[0]), int(Xa.shape[1])
    Ge = int(W_dg.shape[1])
    if Ge == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    col_scale = np.linalg.norm(Xa, axis=0)
    col_scale = np.where(col_scale > 0.0, col_scale, 1.0)
    Xs = Xa / col_scale[None, :]
    cs = contrast / col_scale
    Q, R = np.linalg.qr(Xs, mode="reduced")
    try:
        c_q = np.linalg.solve(R.T, cs)
    except np.linalg.LinAlgError:
        c_q = np.linalg.pinv(R.T, rcond=1e-12) @ cs

    c_norm = float(np.linalg.norm(c_q))
    if not math.isfinite(c_norm) or c_norm <= 1e-30:
        return np.zeros(Ge, dtype=np.float64), np.zeros(Ge, dtype=np.float64)
    c_unit = c_q / c_norm

    W_gd = np.maximum(np.asarray(W_dg, dtype=np.float64).T, 0.0)  # (Ge, Da)
    S_mat = np.einsum("di,gd,dj->gij", Q, W_gd, Q)
    S_mat = 0.5 * (S_mat + np.swapaxes(S_mat, 1, 2))
    evals, evecs = np.linalg.eigh(S_mat)

    lam_max = evals[:, -1]
    lam_min = evals[:, 0]
    full_rank = np.all(np.isfinite(evals), axis=1) & (lam_max > 0.0) & (lam_min > 1e-12 * lam_max)
    inv_ev = np.where(full_rank[:, None], 1.0 / np.where(evals > 0.0, evals, 1.0), 0.0)
    Sinv = np.einsum("gik,gk,gjk->gij", evecs, inv_ev, evecs)

    # Exact delta-method Hodge V_gauge_g = a_g^T Sigma_gamma_temp a_g
    if compute_vgauge and (donor_variance is not None or Sigma_gamma_temp is not None):
        v_q = np.einsum("gij,j->gi", Sinv, c_q)
        a_g = (v_q @ Q.T) * W_gd
        if donor_variance is None:
            variance = np.einsum("gd,de,ge->g", a_g, Sigma_gamma_temp, a_g)
        else:
            centred = a_g - a_g.mean(axis=1, keepdims=True)
            variance = (centred**2) @ donor_variance
        V_g = np.where(full_rank, np.maximum(variance, 0.), 0.)
    else:
        V_g = np.zeros(Ge, dtype=np.float64)

    # Exact unmoderated donor Bell-McCaffrey df_bm with contrast-supporting deletion check
    v_u = np.einsum("gij,j->gi", Sinv, c_unit)
    a_u = v_u @ Q.T  # (Ge, Da)
    max_a = np.max(np.abs(a_u), axis=1)
    supp = np.abs(a_u) > 1e-12 * max_a[:, None]

    QSinv = np.einsum("di,gij->gdj", Q, Sinv)
    h_gd = np.einsum("gdj,dj->gd", QSinv, Q) * W_gd
    h_bad = np.any(supp & (h_gd >= 1.0 - 1e-6), axis=1)

    w_max = np.maximum(np.max(W_gd, axis=1, keepdims=True), 1e-30)
    n_inf = np.sum(W_gd > 1e-12 * w_max, axis=1)
    ok = full_rank & (~h_bad) & (max_a > 0.0) & (n_inf > p)

    one_m_h = np.where(supp & (h_gd < 1.0 - 1e-6), 1.0 - h_gd, 1.0)
    q2 = np.where(supp & ok[:, None], (W_gd * (a_u * a_u)) / one_m_h, 0.0)
    trG = np.sum(q2 * one_m_h, axis=1)
    q4 = q2 * q2
    sum_q4 = np.sum(q4, axis=1)
    sum_h_q4 = np.sum(h_gd * q4, axis=1)

    K_mat = np.einsum("gd,di,dj->gij", W_gd * q2, Q, Q)
    SK = np.matmul(Sinv, K_mat)
    tr_SK2 = np.einsum("gij,gji->g", SK, SK)
    trG2 = sum_q4 - 2.0 * sum_h_q4 + tr_SK2

    max_df = np.minimum(np.maximum(n_inf - p, 0), max(Da - p, 0)).astype(np.float64)
    good_tr = ok & (trG > 0.0) & (trG2 > 1e-30 * trG * trG)
    raw_df = np.divide(trG * trG, trG2, out=np.zeros(Ge, dtype=np.float64), where=good_tr)
    df_bm = np.where(
        good_tr & np.isfinite(raw_df) & (raw_df >= 1.0 - 1e-6),
        np.minimum(raw_df, max_df),
        0.0,
    )
    return df_bm, V_g


def _compute_hodge_v_gauge(
    Xa: np.ndarray,
    W_dg: np.ndarray,
    contrast: np.ndarray,
    Sigma_gamma_temp: np.ndarray,
) -> np.ndarray:
    """Exact affine- and unit-scale-invariant delta-method V_gauge_g = a_g^T Sigma_gamma_temp a_g."""
    _, V_g = _compute_donor_bm_df_and_vgauge(Xa, W_dg, contrast, Sigma_gamma_temp, compute_vgauge=True)
    return V_g


def _fit_donor_atom_cr2(*args, **kwargs):
    from ..hodge_gauge import _run_panels
    return _run_panels([_donor_steps(*args, **kwargs)], kwargs.get("n_threads", 0),
                       kwargs.get("use_native", True))[0]


def _donor_steps(
    C_dg: np.ndarray,
    L_d: np.ndarray,
    kappa_d: np.ndarray,
    rho_d: np.ndarray,
    psi_g: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    c_huber: float = 2.5,
    use_sample_weights: bool = False,
    gamma_scale: float = 0.0,
    _modal_gamma_floor: float = 0.0,
    use_hodge: bool = True,
    run_stage_b: bool = True,
    run_shrink: bool = True,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, Any]:
    """Fit QuickMAFFS native Huberized NB + Bell-McCaffrey CR2 + Safe Pairwise-Hodge atom."""
    from ..hodge_gauge import (
        asymmetric_ash_shrink,
        _hodge_steps,
        safe_contrast_mode_refinement,
        signal_free_kurtosis_and_geff,
    )

    D, G = C_dg.shape
    p = int(X.shape[1])
    active = L_d > 0.0
    Da = int(np.sum(active))

    def _empty() -> dict[str, Any]:
        return {
            "testable": np.zeros(G, dtype=bool),
            "lfc_log2": np.zeros(G, dtype=np.float64),
            "lfc_shrunk_log2": np.zeros(G, dtype=np.float64),
            "se_comp_log2": np.full(G, np.nan, dtype=np.float64),
            "se_log2": np.full(G, np.nan, dtype=np.float64),
            "stat": np.zeros(G, dtype=np.float64),
            "df_eff": np.ones(G, dtype=np.float64),
            "df_bm": np.zeros(G, dtype=np.float64),
            "pval": np.ones(G, dtype=np.float64),
            "p_scale": np.ones(G, dtype=np.float64),
            "gamma_star": np.zeros(G, dtype=np.float64),
            "lfsr": np.ones(G, dtype=np.float64),
            "gamma_hodge": np.zeros(D, dtype=np.float64),
            "kappa4_donor": 0.0,
            "geff_ratio": 1.0,
            "modal_ambiguous": False,
            "recommended_gamma_scale": 0.0,
            "gamma_scale_applied": float(max(gamma_scale, 0.0)),
            "stage_b_delta": 0.0,
            "pair_pi0_median": 1.0,
            "pair_asym_median": 0.0,
        }

    if Da <= p or np.linalg.matrix_rank(X[active]) < p:
        return _empty()

    Xa = np.ascontiguousarray(X[active], dtype=np.float64)
    La = np.ascontiguousarray(L_d[active], dtype=np.float64)
    ka = np.ascontiguousarray(kappa_d[active], dtype=np.float64)
    ra = np.ascontiguousarray(rho_d[active], dtype=np.float64)
    Ca = np.ascontiguousarray(C_dg[active], dtype=np.float64)

    expr = Ca.sum(axis=0) > 0.0
    expr_idx = np.flatnonzero(expr)
    Ge = int(expr_idx.size)
    if Ge == 0:
        return _empty()

    gamma_a = np.zeros(Da, dtype=np.float64)
    pair_pi0_med = 1.0
    pair_asym_med = 0.0

    if use_hodge and Da >= 2:
        tau2_0 = _fit_smooth_dispersion_trend(Ca, La, ka, ra, psi_g, np.zeros(Da, dtype=np.float64), Xa)
        phi_0 = tau2_0[None, :] + ra[:, None] * psi_g[None, :]
        hodge = yield from _hodge_steps(
            Ca, La, ka, phi_0, geff_ratio=1.0
        )
        gamma_a = np.asarray(hodge["gamma"], dtype=np.float64)
        pair_pi0_med = float(hodge.get("pair_pi0_median", 1.0))
        pair_asym_med = float(hodge.get("pair_asym_median", 0.0))

    eff_La = np.maximum(La * np.exp(gamma_a), 1e-12)
    log_off = np.log(eff_La)
    log_off -= float(np.mean(log_off))

    Ca_e = Ca[:, expr_idx]
    Y_gn = np.ascontiguousarray(Ca_e.T, dtype=np.float64)
    fit_backend = "auto" if use_native else "python"

    fit = yield "fit", dict(
        counts=Y_gn,
        X=Xa,
        log_offset=log_off,
        contrast=contrast,
        c_huber=c_huber,
        use_sample_weights=use_sample_weights,
        eb_mode="upward_safe",
        n_threads=n_threads,
        fast_moments=True,
        return_fitted=True,
        backend=fit_backend,
    )

    mu_dg = np.maximum(fit["mu"].T, 1e-12)
    phi_dg = np.maximum(fit["phi_mat"].T, 0.0)
    res_work = (Ca_e - mu_dg) / mu_dg
    W_dg = mu_dg / np.maximum(ka[:, None] + phi_dg * mu_dg, 1e-12)
    kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(res_work, W_dg, Xa)

    # Stage B Safe Contrast-Mode Refinement with Modal-Ambiguity Guard
    modal_ambiguous = False
    recommended_gamma_scale = 0.0
    extra_var_nat = 0.0
    var_b_safe_nat = 0.0
    stage_b_delta = 0.0

    if use_hodge and run_stage_b and Ge >= 30:
        v_dir, x1_span = _contrast_gauge_direction(Xa, contrast)
        if x1_span > 1e-12:
            testable_e = np.asarray(fit["testable"], dtype=bool)
            beta_c_nat = np.asarray(fit["lfc_log2"], dtype=np.float64) * _LN2
            se_c_nat = np.asarray(fit["se_log2"], dtype=np.float64) * _LN2
            beta_for_b = np.where(testable_e, beta_c_nat, np.nan)
            se_for_b = np.where(testable_e, se_c_nat, np.nan)
            sb = safe_contrast_mode_refinement(
                beta_for_b,
                se_for_b,
                geff_ratio,
                x1_span=x1_span,
                use_native=use_native,
                pair_pi0_median=pair_pi0_med,
            )
            modal_ambiguous = bool(sb.get("modal_ambiguous", False))
            recommended_gamma_scale = float(max(sb.get("recommended_gamma_scale", 0.0), 0.0))
            delta_nat = float(sb.get("delta_c", 0.0))
            var_b_safe_nat = float(max(sb.get("var_delta_safe", 0.0), 0.0))
            stage_b_delta = delta_nat

            if abs(delta_nat * x1_span) > 1e-5:
                gamma_a = gamma_a - delta_nat * v_dir
                gamma_a -= float(np.mean(gamma_a))
                eff_La = np.maximum(La * np.exp(gamma_a), 1e-12)
                log_off = np.log(eff_La)
                log_off -= float(np.mean(log_off))
                fit = yield "fit", dict(
                    counts=Y_gn,
                    X=Xa,
                    log_offset=log_off,
                    contrast=contrast,
                    c_huber=c_huber,
                    use_sample_weights=use_sample_weights,
                    eb_mode="upward_safe",
                    n_threads=n_threads,
                    fast_moments=True,
                    return_fitted=True,
                    backend=fit_backend,
                )
                mu_dg = np.maximum(fit["mu"].T, 1e-12)
                phi_dg = np.maximum(fit["phi_mat"].T, 0.0)
                res_work = (Ca_e - mu_dg) / mu_dg
                W_dg = mu_dg / np.maximum(ka[:, None] + phi_dg * mu_dg, 1e-12)
                kappa4_donor, geff_ratio = signal_free_kurtosis_and_geff(res_work, W_dg, Xa)

            # Single-target variance rule (zero within-mode double-counting):
            # when unambiguous, merge V_B_safe directly via max(V_A, V_B_safe);
            # when modal_ambiguous, keep V_already = V_A and add only (max(V_A, V_B_safe) - V_A)_+ via scale_propagated_pvalues
            if not modal_ambiguous:
                extra_var_nat = var_b_safe_nat

    # Propagate Pairwise-Hodge V_gauge + Stage B variance into CR2 SE & p-values
    testable_e = np.asarray(fit["testable"], dtype=bool)
    lfc_e = np.asarray(fit["lfc_log2"], dtype=np.float64)
    se_wald_e = np.asarray(fit["se_log2"], dtype=np.float64)
    t_raw_e = np.asarray(fit["t_stat"], dtype=np.float64)
    df_e = np.asarray(fit["df_eff"], dtype=np.float64)
    p_raw_e = np.asarray(fit["p_raw"], dtype=np.float64)

    # Preserve profile-calibrated SE on separated genes while keeping Wald SE elsewhere
    use_prof = testable_e & np.isfinite(t_raw_e) & (t_raw_e != 0.0) & (lfc_e != 0.0) & (se_wald_e > 0.0)
    se_null_e = np.divide(np.abs(lfc_e), np.abs(t_raw_e), out=se_wald_e.copy(), where=use_prof)

    df_bm_e, V_A_nat = _compute_donor_bm_df_and_vgauge(
        Xa, W_dg, contrast, None, compute_vgauge=use_hodge,
        donor_variance=hodge["_v_donor"] / max(geff_ratio, 1e-4) if use_hodge else None,
    )
    V_gauge_nat = np.maximum(V_A_nat, extra_var_nat) if extra_var_nat > 0.0 else V_A_nat
    se_gauge_log2 = np.sqrt(np.maximum(V_gauge_nat, 0.0)) * _INV_LN2

    se_comb_e = np.hypot(se_null_e, se_gauge_log2)
    se_disp_e = np.hypot(se_wald_e, se_gauge_log2)

    if bool(np.any(se_gauge_log2 > 0.0)):
        t_comb_e = np.where(testable_e & (se_comb_e > 0.0), lfc_e / np.maximum(se_comb_e, 1e-30), 0.0)
        p_comb_e = np.where(
            testable_e,
            np.clip(t_sf_two_sided(np.abs(t_comb_e), np.maximum(df_e, 0.5), n_threads=n_threads, use_native=use_native), 0.0, 1.0),
            1.0,
        )
    else:
        t_comb_e = np.where(testable_e, t_raw_e, 0.0)
        p_comb_e = np.where(testable_e, np.clip(np.nan_to_num(p_raw_e, nan=1.0), 0.0, 1.0), 1.0)

    gamma_ext = float(max(gamma_scale, 0.0))
    gamma_modal_floor = float(max(_modal_gamma_floor, 0.0))
    # Exact per-gene single-target modal variance V_target_g = max(V_{A,g}, V_{B,safe}, V_floor)
    # with zero within-mode overlap; independent external gamma_scale combines via hypot.
    v_modal_target = max(
        var_b_safe_nat if modal_ambiguous else 0.0,
        (gamma_modal_floor * _LN2) ** 2,
    )
    if v_modal_target > 0.0:
        v_add_g = np.maximum(v_modal_target - V_gauge_nat, 0.0)
        se_add_log2_g = np.sqrt(v_add_g) * _INV_LN2
        se_modal_null_e = np.hypot(se_comb_e, se_add_log2_g)
        se_modal_disp_e = np.hypot(se_disp_e, se_add_log2_g)
        t_modal_e = np.where(testable_e & (se_modal_null_e > 0.0), lfc_e / np.maximum(se_modal_null_e, 1e-30), 0.0)
        p_modal_e = np.where(
            testable_e,
            np.clip(t_sf_two_sided(np.abs(t_modal_e), np.maximum(df_e, 0.5), n_threads=n_threads, use_native=use_native), 0.0, 1.0),
            1.0,
        )
        gamma_modal_rep = math.sqrt(v_modal_target) * _INV_LN2
    else:
        se_modal_null_e = se_comb_e
        se_modal_disp_e = se_disp_e
        p_modal_e = p_comb_e
        gamma_modal_rep = 0.0

    gamma_eff = math.hypot(gamma_ext, gamma_modal_rep) if (gamma_ext > 0.0 and gamma_modal_rep > 0.0) else (gamma_ext + gamma_modal_rep)

    if gamma_ext > 0.0:
        sc = scale_propagated_pvalues(
            lfc_e,
            se_modal_null_e,
            np.maximum(df_e, 0.5),
            gamma_scale=gamma_ext,
            use_native=use_native,
            n_threads=n_threads,
        )
        p_scale_e = np.where(testable_e, np.clip(np.nan_to_num(sc["p_scale"], nan=1.0), 0.0, 1.0), 1.0)
        se_tot_e = np.hypot(se_modal_disp_e, gamma_ext)
        if v_modal_target > 0.0:
            p_comb_e = p_modal_e.copy()
            t_comb_e = t_modal_e.copy()
    elif v_modal_target > 0.0:
        p_scale_e = p_modal_e.copy()
        se_tot_e = se_modal_disp_e.copy()
        p_comb_e = p_modal_e.copy()
        t_comb_e = t_modal_e.copy()
    else:
        p_scale_e = p_comb_e.copy()
        se_tot_e = se_disp_e.copy()

    # Only the global result exports a robustness breakpoint.
    gstar_e = (scale_robustness_breakpoint(
        lfc_e, se_comb_e, df=np.maximum(df_e, 0.5), n_threads=n_threads
    ) if run_shrink else np.zeros_like(lfc_e))
    gstar_e = np.where(testable_e, np.nan_to_num(gstar_e, nan=0.0), 0.0)

    if run_shrink:
        ash = asymmetric_ash_shrink(
            np.where(testable_e, lfc_e, np.nan),
            np.where(testable_e, se_tot_e, np.nan),
            np.maximum(df_e, 0.5),
            n_threads=n_threads,
            use_native=use_native,
        )
        lfc_s_e = np.where(testable_e, ash["lfc_shrunk_log2"], 0.0)
        lfsr_e = np.where(testable_e, ash["lfsr"], 1.0)
    else:
        lfc_s_e = lfc_e.copy()
        lfsr_e = np.ones(Ge, dtype=np.float64)

    out_testable = np.zeros(G, dtype=bool)
    out_lfc = np.zeros(G, dtype=np.float64)
    out_lfc_s = np.zeros(G, dtype=np.float64)
    out_se_comp = np.full(G, np.nan, dtype=np.float64)
    out_se = np.full(G, np.nan, dtype=np.float64)
    out_stat = np.zeros(G, dtype=np.float64)
    out_df = np.ones(G, dtype=np.float64)
    out_df_bm = np.zeros(G, dtype=np.float64)
    out_p = np.ones(G, dtype=np.float64)
    out_ps = np.ones(G, dtype=np.float64)
    out_gs = np.zeros(G, dtype=np.float64)
    out_lfsr = np.ones(G, dtype=np.float64)

    out_testable[expr_idx] = testable_e
    out_lfc[expr_idx] = np.where(testable_e, lfc_e, 0.0)
    out_lfc_s[expr_idx] = lfc_s_e
    out_se_comp[expr_idx] = se_null_e
    out_se[expr_idx] = se_tot_e
    out_stat[expr_idx] = t_comb_e
    out_df[expr_idx] = df_e
    out_df_bm[expr_idx] = np.where(testable_e, df_bm_e, 0.0)
    out_p[expr_idx] = p_comb_e
    out_ps[expr_idx] = p_scale_e
    out_gs[expr_idx] = gstar_e
    out_lfsr[expr_idx] = lfsr_e

    gamma_full = np.zeros(D, dtype=np.float64)
    gamma_full[active] = gamma_a

    return {
        "testable": out_testable,
        "lfc_log2": out_lfc,
        "lfc_shrunk_log2": out_lfc_s,
        "se_comp_log2": out_se_comp,
        "se_log2": out_se,
        "stat": out_stat,
        "df_eff": out_df,
        "df_bm": out_df_bm,
        "pval": out_p,
        "p_scale": out_ps,
        "gamma_star": out_gs,
        "lfsr": out_lfsr,
        "gamma_hodge": gamma_full,
        "kappa4_donor": float(kappa4_donor),
        "geff_ratio": float(geff_ratio),
        "modal_ambiguous": modal_ambiguous,
        "recommended_gamma_scale": float(recommended_gamma_scale),
        "gamma_scale_applied": float(gamma_eff),
        "stage_b_delta": float(stage_b_delta),
        "pair_pi0_median": float(pair_pi0_med),
        "pair_asym_median": float(pair_asym_med),
    }


def _fit_paired_smooth_mode_cr2(*args, **kwargs):
    from ..hodge_gauge import _run_panels
    return _run_panels([_paired_steps(*args, **kwargs)], kwargs.get("n_threads", 0),
                       kwargs.get("use_native", True))[0]


def _paired_steps(
    Cn: np.ndarray,
    Cp: np.ndarray,
    Ln: np.ndarray,
    Lp: np.ndarray,
    kn: np.ndarray,
    kp: np.ndarray,
    rn: np.ndarray,
    rp: np.ndarray,
    psin: np.ndarray,
    psip: np.ndarray,
    X: np.ndarray,
    contrast: np.ndarray,
    *,
    c_huber: float = 2.5,
    use_hodge: bool = True,
    min_mode_df: float = 1.0,
    n_threads: int = 0,
    use_native: bool = True,
) -> dict[str, np.ndarray]:
    """Component 2: Block-Schur Paired 2-Pole Huber-Firth CR2 + Upward-Safe Smyth EB + Paired Hodge."""
    from ..hodge_gauge import (
        _hodge_steps,
        safe_contrast_mode_refinement,
        signal_free_kurtosis_and_geff,
    )
    from ..manifold_backend import paired_schur_cr2

    _, G = Cn.shape
    p = int(X.shape[1])
    both = (Ln > 0.0) & (Lp > 0.0)
    Db = int(np.sum(both))
    if Db <= p or np.linalg.matrix_rank(X[both]) < p:
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    Xb = np.ascontiguousarray(X[both], dtype=np.float64)
    Cnb = np.ascontiguousarray(Cn[both], dtype=np.float64)
    Cpb = np.ascontiguousarray(Cp[both], dtype=np.float64)
    Lnb = np.ascontiguousarray(Ln[both], dtype=np.float64)
    Lpb = np.ascontiguousarray(Lp[both], dtype=np.float64)
    knb = np.ascontiguousarray(kn[both], dtype=np.float64)
    kpb = np.ascontiguousarray(kp[both], dtype=np.float64)
    rnb = np.ascontiguousarray(rn[both], dtype=np.float64)
    rpb = np.ascontiguousarray(rp[both], dtype=np.float64)

    expr = (Cnb.sum(axis=0) + Cpb.sum(axis=0)) > 0.0
    expr_idx = np.flatnonzero(expr)
    Ge = int(expr_idx.size)
    if Ge == 0:
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    Cnb_e = np.ascontiguousarray(Cnb[:, expr_idx], dtype=np.float64)
    Cpb_e = np.ascontiguousarray(Cpb[:, expr_idx], dtype=np.float64)
    psin_e = psin[expr_idx]
    psip_e = psip[expr_idx]

    # Initial paired log-ratio dispersion estimate
    y_diff = np.log((Cpb_e + 0.5 * kpb[:, None]) / Lpb[:, None]) - np.log(
        (Cnb_e + 0.5 * knb[:, None]) / Lnb[:, None]
    )
    b0 = np.linalg.lstsq(Xb, y_diff, rcond=None)[0]
    res0 = y_diff - Xb @ b0
    s2_diff = np.sum(res0 * res0, axis=0) / float(max(Db - p, 1))
    tau2_init = float(np.clip(float(np.median(s2_diff)) * 0.25, 1e-3, 1.0))

    # Paired-pole Pairwise-Hodge compositional alignment
    if use_hodge:
        C_2d = np.vstack([Cnb, Cpb])
        L_2d = np.concatenate([Lnb, Lpb])
        k_2d = np.concatenate([knb, kpb])
        r_2d = np.concatenate([rnb, rpb])
        psi_2d = 0.5 * (psin + psip)
        phi_2d_full = np.full((2 * Db, G), tau2_init, dtype=np.float64) + r_2d[:, None] * psi_2d[None, :]
        h2d = yield from _hodge_steps(
            C_2d, L_2d, k_2d, phi_2d_full, geff_ratio=1.0
        )
        gamma_2d = np.asarray(h2d["gamma"], dtype=np.float64)
        pair_pi0_2d = float(h2d.get("pair_pi0_median", 1.0))
        Lnb_eff = np.maximum(Lnb * np.exp(gamma_2d[:Db]), 1e-12)
        Lpb_eff = np.maximum(Lpb * np.exp(gamma_2d[Db:]), 1e-12)
    else:
        pair_pi0_2d = 1.0
        Lnb_eff = Lnb.copy()
        Lpb_eff = Lpb.copy()

    # Smooth mean-dispersion trend of paired within-donor pole dispersion
    tot_e = (Cnb_e + Cpb_e).sum(axis=0)
    lm_e = np.log1p(tot_e / (2.0 * float(Db)))
    m_avg = np.maximum(0.5 * (Cnb_e + Cpb_e), 0.5)
    shot_e = np.mean(
        knb[:, None] / m_avg
        + kpb[:, None] / m_avg
        + (rnb[:, None] * psin_e[None, :] + rpb[:, None] * psip_e[None, :]),
        axis=0,
    )
    t_raw = np.clip(0.5 * np.maximum(s2_diff - shot_e, 0.0), 1e-3, 2.0)
    tau2_e = np.full(Ge, float(np.median(t_raw)), dtype=np.float64)
    if Ge >= 40:
        n_b = min(8, max(2, int(math.sqrt(Ge) / 6.0)))
        qs = np.unique(np.quantile(lm_e, np.linspace(0.02, 0.98, n_b)))
        if qs.size >= 2:
            edges = np.concatenate([[-np.inf], 0.5 * (qs[:-1] + qs[1:]), [np.inf]])
            bx: list[float] = []
            bv: list[float] = []
            for bi in range(qs.size):
                mb = (lm_e >= edges[bi]) & (lm_e < edges[bi + 1])
                if int(np.sum(mb)) >= 8:
                    bx.append(float(np.median(lm_e[mb])))
                    bv.append(float(np.clip(float(np.median(t_raw[mb])), 1e-3, 2.0)))
            if len(bx) >= 2:
                tau2_e = np.interp(lm_e, bx, bv)

    phin_e = np.ascontiguousarray(tau2_e[None, :] + rnb[:, None] * psin_e[None, :], dtype=np.float64)
    phip_e = np.ascontiguousarray(tau2_e[None, :] + rpb[:, None] * psip_e[None, :], dtype=np.float64)

    pf = paired_schur_cr2(
        Cnb_e,
        Cpb_e,
        Lnb_eff,
        Lpb_eff,
        knb,
        kpb,
        phin_e,
        phip_e,
        Xb,
        contrast,
        c_huber=0.0,
        max_iter=25,
        n_threads=n_threads,
        use_native=use_native,
    )

    est_e = np.asarray(pf["est"], dtype=np.float64)
    v_model_raw = np.asarray(pf["v_model"], dtype=np.float64)
    v_cr2_raw = np.asarray(pf["v_cr2"], dtype=np.float64)
    df_bm_raw = np.asarray(pf["df_bm"], dtype=np.float64)
    testable_raw = np.asarray(pf.get("testable", np.ones(Ge, dtype=bool)), dtype=bool)
    w_pair_e = np.asarray(pf["w_pair"], dtype=np.float64)
    Sinv_e = np.asarray(pf["Sinv"], dtype=np.float64)
    res_pair_e = np.asarray(pf["res_pair"], dtype=np.float64)

    testable_e = (
        testable_raw
        & np.isfinite(est_e)
        & np.isfinite(v_model_raw)
        & np.isfinite(v_cr2_raw)
        & np.isfinite(df_bm_raw)
        & (v_model_raw > 0.0)
        & (v_cr2_raw > 0.0)
        & (df_bm_raw >= 1.0)
    )
    if not np.any(testable_e):
        return {"pval": np.ones(G, dtype=np.float64), "stat": np.zeros(G, dtype=np.float64)}

    v_model_e = np.where(testable_e, np.maximum(v_model_raw, 1e-30), 1.0)
    v_cr2_e = np.where(testable_e, np.maximum(v_cr2_raw, 1e-30), 1.0)
    nu_g = np.where(testable_e, np.clip(df_bm_raw, 1.0, float(max(Db - p, 1))), 1.0)

    # Signal-free paired residual kurtosis & G_eff co-expression tempering (testable genes only)
    kurtosis, geff_p = signal_free_kurtosis_and_geff(res_pair_e[:, testable_e], w_pair_e[:, testable_e], Xb)

    # Isocline 0.7 (MIT) inspired post-EB ordering. Learn the prior with
    # unmodified donor information. Only the posterior sees heavy tails.
    df_count = nu_g
    df_sample = np.maximum(df_count / (1. + .5 * kurtosis), .5)
    df_total = df_sample
    ratio_sm = np.where(testable_e, np.clip(v_cr2_e / v_model_e, 1e-4, 1e4), 1.0)
    eb_valid = testable_e & (tot_e >= 5.0)
    if int(np.sum(eb_valid)) >= 10:
        d0_raw, prior_ratio, _ = smyth_eb_parameters(ratio_sm[eb_valid], df_count[eb_valid], 0.01, 100.0)
        lam_g = np.minimum(np.minimum(float(d0_raw), nu_g), 50.0)
        v_prior = prior_ratio * v_model_e
        posterior_df = df_sample + lam_g
        v_post = (df_sample * v_cr2_e + lam_g * v_prior) / posterior_df
        # Retain the raw BM ceiling and never lower sandwich variance.
        df_total = np.minimum(df_count, posterior_df)
        v_eb = np.maximum(v_cr2_e, v_post)
    else:
        v_eb = v_cr2_e

    # Single-tempered paired-pole Hodge gauge covariance:
    # J = -c^T S^{-1} X^T W [-I, I], v_gauge = J (Sigma_naive / rho) J^T (zero double-tempering)
    if use_hodge:
        # Differencing the two poles cancels the common centring projection.
        v_pair = h2d["_v_donor"].reshape(2, Db).sum(axis=0) / max(geff_p, 1e-4)
        c_Sinv = np.einsum("i,gij->gj", contrast, Sinv_e)
        a_p = (c_Sinv @ Xb.T) * w_pair_e.T
        V_gauge_p = np.maximum((a_p**2) @ v_pair, 0.0)
    else:
        V_gauge_p = np.zeros(Ge, dtype=np.float64)

    # Stage B Safe Modal-Ambiguity Guard on paired smooth-mode contrast (natural-log units)
    if use_hodge and int(np.count_nonzero(testable_e)) >= 30:
        _, x1_span_p = _contrast_gauge_direction(Xb, contrast)
        if x1_span_p > 1e-12:
            se_nat_p = np.sqrt(np.maximum(v_eb, 1e-30))
            sb_p = safe_contrast_mode_refinement(
                np.where(testable_e, est_e, np.nan),
                np.where(testable_e, se_nat_p, np.nan),
                geff_p,
                x1_span=x1_span_p,
                use_native=use_native,
                pair_pi0_median=pair_pi0_2d,
            )
            if bool(sb_p.get("modal_ambiguous", False)):
                var_b_p = float(max(sb_p.get("var_delta_safe", 0.0), 0.0))
                if var_b_p > 0.0:
                    V_gauge_p = np.maximum(V_gauge_p, var_b_p)

    v_tot = np.maximum(v_eb + V_gauge_p, 1e-30)
    t_abs = np.where(testable_e, np.abs(est_e) / np.sqrt(v_tot), 0.0)
    keep_e = testable_e & np.isfinite(t_abs) & (nu_g >= float(min_mode_df))
    p_e = np.where(keep_e, np.clip(t_sf_two_sided(t_abs, df_total, n_threads=n_threads, use_native=use_native), 0.0, 1.0), 1.0)

    out_p = np.ones(G, dtype=np.float64)
    out_s = np.zeros(G, dtype=np.float64)
    out_p[expr_idx] = p_e
    out_s[expr_idx] = np.where(keep_e, est_e / np.sqrt(v_tot), 0.0)
    return {"pval": out_p, "stat": out_s}


# =============================================================================
# 5. Unified Continuous Manifold Donor-CR2 Entry Point
# =============================================================================


def _resolve_donor_design(
    X: Any,
    contrast: Any,
    donor_idx: np.ndarray,
    uniq_donors: np.ndarray,
    N: int,
    D: int,
    *,
    design_is_donor_level: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and align donor-level (D, p) or cell-level (N, p) design matrix X and contrast."""
    c_arr = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if c_arr.size == 0 or not np.all(np.isfinite(c_arr)):
        raise ValueError("contrast must be a non-empty finite 1D vector.")
    if float(np.linalg.norm(c_arr)) <= 1e-15:
        raise ValueError("contrast vector must be non-zero.")

    # Resolve donor-level vs cell-level unambiguously (including N == D masked HDF5 & DataFrame index)
    has_shape = hasattr(X, "shape")
    n_rows_x = int(X.shape[0]) if has_shape else -1
    use_donor_branch = False
    use_cell_branch = False
    if design_is_donor_level is True:
        if has_shape and n_rows_x == D:
            use_donor_branch = True
    elif design_is_donor_level is False:
        if has_shape and n_rows_x == N:
            use_cell_branch = True
    else:
        if has_shape and n_rows_x == N and n_rows_x == D:
            # Disambiguate DataFrame indexed by donor IDs when N == D
            if hasattr(X, "index") and hasattr(X, "loc"):
                try:
                    idx_vals = list(X.index)
                    uniq_list = list(uniq_donors)
                    if set(uniq_list).issubset(set(idx_vals)) or set(str(u) for u in uniq_list).issubset(
                        set(str(v) for v in idx_vals)
                    ):
                        use_donor_branch = True
                except Exception:
                    pass
            if not use_donor_branch:
                use_cell_branch = True
        elif has_shape and n_rows_x == N:
            use_cell_branch = True
        elif has_shape and n_rows_x == D:
            use_donor_branch = True

    if use_cell_branch:
        X_cell = np.asarray(X, dtype=np.float64)
        if X_cell.ndim != 2:
            raise ValueError(f"Design matrix X must be 2D, got shape {X_cell.shape}.")
        if not np.all(np.isfinite(X_cell)):
            raise ValueError("Design matrix X contains NaN or Inf values.")
        first_pos = np.empty(D, dtype=np.int64)
        for d_i in range(D):
            first_pos[d_i] = int(np.argmax(donor_idx == d_i))
        X_donor = np.ascontiguousarray(X_cell[first_pos], dtype=np.float64)
        if N > D:
            # Verify strict donor-constancy for cell-level design matrices
            if not np.allclose(X_cell, X_donor[donor_idx], rtol=1e-10, atol=1e-12):
                bad_rows = ~np.all(np.isclose(X_cell, X_donor[donor_idx], rtol=1e-10, atol=1e-12), axis=1)
                bad_d = [str(uniq_donors[i]) for i in np.unique(donor_idx[bad_rows])[:3]]
                raise ValueError(
                    f"Cell-level design matrix X varies within donor_ids (e.g. donors {bad_d}). "
                    "Manifold Donor-CR2 requires donor-constant covariates; for paired within-donor "
                    "conditions, pass sample-level donor_ids (e.g. patient_condition) and include patient in X."
                )
    elif use_donor_branch:
        if hasattr(X, "index") and hasattr(X, "loc"):
            try:
                idx_vals = list(X.index)
                uniq_list = list(uniq_donors)
                if set(uniq_list).issubset(set(idx_vals)):
                    X_donor = np.asarray(X.loc[uniq_list], dtype=np.float64)
                elif set(str(u) for u in uniq_list).issubset(set(str(v) for v in idx_vals)):
                    str_map = {str(v): i for i, v in enumerate(idx_vals)}
                    ord_idx = [str_map[str(u)] for u in uniq_list]
                    X_donor = np.asarray(X, dtype=np.float64)[ord_idx]
                else:
                    X_donor = np.asarray(X, dtype=np.float64)
            except Exception:
                X_donor = np.asarray(X, dtype=np.float64)
        else:
            X_donor = np.asarray(X, dtype=np.float64)
        if X_donor.ndim != 2:
            raise ValueError(f"Design matrix X must be 2D, got shape {X_donor.shape}.")
        if not np.all(np.isfinite(X_donor)):
            raise ValueError("Design matrix X contains NaN or Inf values.")
    else:
        X_try = np.asarray(X, dtype=np.float64)
        raise ValueError(
            f"Design matrix X must have D={D} (donor-level) or N={N} (cell-level) rows, got shape {X_try.shape}."
        )

    p = int(X_donor.shape[1])
    if c_arr.size != p:
        raise ValueError(f"contrast length ({c_arr.size}) must match X columns (p={p}).")
    if np.linalg.matrix_rank(X_donor) < p:
        raise ValueError(
            f"Design matrix X is rank-deficient (rank {np.linalg.matrix_rank(X_donor)} < p={p})."
        )
    return np.ascontiguousarray(X_donor, dtype=np.float64), np.ascontiguousarray(c_arr, dtype=np.float64)


def run_manifold_de(
    counts_or_adata: Any,
    X: Any,
    contrast: Any,
    donor_ids: Any,
    *,
    embedding: np.ndarray | None = None,
    basis: str | None = "within_donor_pca",
    strata_ids: Any | None = None,
    gene_ids: Sequence[str] | None = None,
    obs_ids: Sequence[str] | None = None,
    gamma_scale: float = 0.0,
    c_huber: float = 2.5,
    use_sample_weights: bool = False,
    use_hodge: bool = True,
    test_dispersion: bool = False,
    min_stratum_df: float = 1.5,
    n_threads: int = 0,
    use_native: bool = True,
    chunk_cells: int = 16384,
    _design_is_donor_level: bool | None = None,
) -> dict[str, Any]:
    """Run Streaming Continuous Manifold Donor-CR2 Single-Cell Differential Expression (zero SciPy).

    Parameters
    ----------
    counts_or_adata
        Raw count matrix ``(N_cells, G_genes)`` (sparse CSR/CSC/COO duck-typed, dense
        ndarray, or chunk stream implementing ``iter_chunks()``) OR an ``AnnData``-like object.
    X
        Donor-level ``(D, p)`` or cell-level ``(N, p)`` (verified donor-constant) design matrix.
    contrast
        Contrast vector of length ``p``.
    donor_ids
        Length-``N`` donor identifier vector, or column name in ``adata.obs`` when
        ``counts_or_adata`` is AnnData-like.
    embedding
        Optional precomputed ``(N, r)`` state embedding.
    basis
        State embedding source when ``embedding`` is None: ``"within_donor_pca"`` (default),
        ``"auto"`` (uses ``adata.obsm["X_pca"]`` if present else streaming within-donor PCA),
        a key in ``adata.obsm``, or ``None`` for global pseudobulk mode.
    strata_ids
        Optional discrete cell-type / stratum labels (length-``N`` or ``adata.obs`` key).
    gamma_scale
        Optional external Gaussian scale-uncertainty SD in log2 units (default ``0.0``;
        automatically elevated if Safe Modal-Ambiguity Guard detects near-50% bimodal shift).
    c_huber
        Huber residual clipping constant (default ``2.5``).
    use_hodge
        Enable Safe Two-Stage Pairwise-Hodge compositional alignment and ``V_gauge`` propagation.
    test_dispersion
        Return marginal cell-level p_disp, q_disp and dispersion details for a
        two-arm design. Donors are clusters. State composition can affect this
        separate test, which does not enter the mean omnibus.
    min_stratum_df
        Minimum Bell-McCaffrey effective df for Component 3 rare-niche micro-strata
        (default ``1.5``; any gene/stratum below this threshold is masked to ``p = 1.0``).

    Notes
    -----
    ``diagnostics["kappa_amp"]`` is the estimated read amplification factor.
    A value of one leaves counts unchanged. For continuous embeddings,
    ``rare_niche_mask`` marks donor-replicated components eligible for the
    rare test. Other identifiable strata still contribute local estimates
    for ``cell_isoclines``. User-specified strata bypass the mixture screen.
    Enabling dispersion requires two replicated arms and rereads the cell
    matrix in gene blocks. Use ``q_disp`` for its separate family of tests.
    """
    from ..hodge_gauge import asymmetric_ash_shrink, _run_panels
    from ..manifold_backend import has_manifold_native

    t0 = time.perf_counter()
    _validate_fit_params(c_huber=c_huber, n_threads=n_threads)
    if float(gamma_scale) < 0.0 or not math.isfinite(float(gamma_scale)):
        raise ValueError(f"gamma_scale must be finite and >= 0, got {gamma_scale!r}.")
    if float(min_stratum_df) <= 0.0 or not math.isfinite(float(min_stratum_df)):
        raise ValueError(f"min_stratum_df must be finite and > 0, got {min_stratum_df!r}.")

    is_ad = _is_anndata_like(counts_or_adata)
    adata_obj = counts_or_adata if is_ad else None
    Y = counts_or_adata.X if is_ad else counts_or_adata
    reader = _CellMatrixReader(Y, chunk_cells=chunk_cells)
    N, G = reader.shape

    if gene_ids is None:
        if is_ad and hasattr(adata_obj, "var_names"):
            gene_names = _deduplicate_names([str(g) for g in adata_obj.var_names])
        else:
            gene_names = [f"G{g}" for g in range(G)]
    else:
        gene_names = _deduplicate_names(gene_ids)
        if len(gene_names) != G:
            raise ValueError(f"gene_ids length ({len(gene_names)}) does not match G={G}.")

    if obs_ids is None:
        if is_ad and hasattr(adata_obj, "obs_names"):
            obs_names: list[str] | None = [str(o) for o in adata_obj.obs_names]
        else:
            obs_names = None
    else:
        obs_names = [str(o) for o in obs_ids]
        if len(obs_names) != N:
            raise ValueError(f"obs_ids length ({len(obs_names)}) does not match N={N}.")

    # Resolve donor_ids
    if is_ad and isinstance(donor_ids, str):
        if donor_ids not in adata_obj.obs.columns:
            raise KeyError(f"donor_ids column {donor_ids!r} not found in adata.obs.")
        raw_donors = adata_obj.obs[donor_ids]
    else:
        raw_donors = donor_ids
    uniq_donors, donor_idx = factor_ids(raw_donors, "donor_ids")
    donor_idx = np.asarray(donor_idx, dtype=np.int64)
    if donor_idx.size != N:
        raise ValueError(f"donor_ids length ({donor_idx.size}) does not match N={N} cells.")
    D = int(len(uniq_donors))

    X_donor, c_vec = _resolve_donor_design(
        X,
        contrast,
        donor_idx,
        uniq_donors,
        N,
        D,
        design_is_donor_level=_design_is_donor_level,
    )
    p = int(X_donor.shape[1])

    # Exact Bulk Degenerate Limit (N == D) or explicit global pseudobulk mode
    if N == D or (embedding is None and basis is None and strata_ids is None):
        st0 = _compute_strata_sufficient_stats(
            reader,
            donor_idx,
            np.zeros(N, dtype=np.int64),
            K=1,
            D=D,
            n_threads=n_threads,
            use_native=use_native,
        )
        amp = st0["kappa_amp"]
        st0["C"] /= amp
        st0["L"] /= amp
        res_glob = _fit_donor_atom_cr2(
            st0["C"][0],
            st0["L"][0],
            st0["kappa"][0],
            st0["rho"][0],
            st0["psi_cell"][0],
            X_donor,
            c_vec,
            c_huber=c_huber,
            use_sample_weights=use_sample_weights,
            gamma_scale=gamma_scale,
            use_hodge=use_hodge,
            run_stage_b=True,
            run_shrink=True,
            n_threads=n_threads,
            use_native=use_native,
        )
        p_global = res_glob["pval"]
        p_smooth = np.ones(G, dtype=np.float64)
        p_rare = np.ones(G, dtype=np.float64)
        p_omni = p_global.copy()
        q_omni = bh_adjust(p_omni)
        q_global = q_omni.copy()
        q_scale = bh_adjust(res_glob["p_scale"])
        mode_name = "bulk_unified" if N == D else "global_pseudobulk"

        def _bulk_isoclines(genes=None, *, shrunk: bool = True, smooth_steps: int = 2) -> np.ndarray:
            raise ValueError("Cell-level isoclines require manifold or discrete strata mode (N > D).")

        return {
            **(_dispersion_companion(reader, donor_idx, X_donor, c_vec, st0["ell"], amp,
                                     n_threads, use_native, gene_names=gene_names,
                                     donor_names=[str(u) for u in uniq_donors]) if test_dispersion else {}),
            "gene_ids": gene_names,
            "obs_ids": obs_names,
            "donor_ids_unique": [str(u) for u in uniq_donors],
            "lfc_log2": res_glob["lfc_log2"],
            "lfc_shrunk_log2": res_glob["lfc_shrunk_log2"],
            "peak_lfc_log2": res_glob["lfc_log2"].copy(),
            "se_comp_log2": res_glob["se_comp_log2"],
            "se_log2": res_glob["se_log2"],
            "stat": res_glob["stat"],
            "df_eff": res_glob["df_eff"],
            "df_bm": res_glob["df_bm"],
            "lfsr": res_glob["lfsr"],
            "p_global": p_global,
            "q_global": q_global,
            "p_scale": res_glob["p_scale"],
            "q_scale": q_scale,
            "gamma_star": res_glob["gamma_star"],
            "p_smooth": p_smooth,
            "p_rare": p_rare,
            "p_omni": p_omni,
            "q_omni": q_omni,
            "stratum_lfc_log2": res_glob["lfc_log2"][None, :].copy(),
            "stratum_se_log2": res_glob["se_log2"][None, :].copy(),
            "stratum_df_eff": res_glob["df_eff"][None, :].copy(),
            "stratum_df_bm": res_glob["df_bm"][None, :].copy(),
            "stratum_pval": p_global[None, :].copy(),
            "strata": np.zeros(N, dtype=np.int64),
            "valid_strata": np.array([True], dtype=bool),
            "identifiable_rare_strata": np.array([False], dtype=bool),
            "K_coarse": None,
            "cell_isoclines": _bulk_isoclines,
            "diagnostics": {
                "mode": mode_name,
                "basis_used": "none",
                "kappa_amp": amp,
                "reference_measure_mode": "global_single_stratum",
                "max_missing_stratum_weight": 0.0,
                "n_cells": int(N),
                "n_donors": int(D),
                "n_genes": int(G),
                "n_strata_total": 1,
                "n_strata_valid": 1,
                "n_strata_identifiable": 0,
                "n_rare_low_df_strata": 0,
                "rare_low_df_descriptive": False,
                "n_strata_da_only": 0,
                "n_components": 1,
                "has_smooth": False,
                "has_rare": False,
                "intrinsic_dim": 0.0,
                "k_eff": 0,
                "geff_ratio": float(res_glob["geff_ratio"]),
                "kappa4_donor": float(res_glob["kappa4_donor"]),
                "modal_ambiguous": bool(res_glob["modal_ambiguous"]),
                "recommended_gamma_scale": float(res_glob["recommended_gamma_scale"]),
                "gamma_scale_applied": float(res_glob["gamma_scale_applied"]),
                "gamma_hodge": res_glob["gamma_hodge"],
                "stage_b_delta": float(res_glob["stage_b_delta"]),
                "pair_pi0_median": float(res_glob["pair_pi0_median"]),
                "pair_asym_median": float(res_glob["pair_asym_median"]),
                "use_native": bool(use_native),
                "manifold_native_active": bool(use_native and has_manifold_native()),
                "runtime_s": float(time.perf_counter() - t0),
            },
        }

    # Build continuous landmark manifold OR discrete strata
    if strata_ids is not None:
        if is_ad and isinstance(strata_ids, str):
            if strata_ids not in adata_obj.obs.columns:
                raise KeyError(f"strata_ids column {strata_ids!r} not found in adata.obs.")
            raw_strata = adata_obj.obs[strata_ids]
            basis_used = f"strata:{strata_ids}"
        else:
            raw_strata = strata_ids
            basis_used = "strata:array"
        uniq_s, strata = factor_ids(raw_strata, "strata_ids")
        strata = np.asarray(strata, dtype=np.int64)
        if strata.size != N:
            raise ValueError(f"strata_ids length ({strata.size}) does not match N={N} cells.")
        K = int(len(uniq_s))
        mf: dict[str, Any] = {
            "strata": strata,
            "K_strata": K,
            "Z_sub": np.zeros((N, 0), dtype=np.float64),
            "K_coarse_full": None,
            "n_comp": K,
            "m_int": 0.0,
            "k_eff": 0,
        }
        mode_name = "discrete_strata"
    else:
        if embedding is not None:
            Z = np.asarray(embedding, dtype=np.float64)
            if Z.ndim != 2 or int(Z.shape[0]) != N:
                raise ValueError(f"embedding must have shape (N={N}, r), got {Z.shape}.")
            if not np.all(np.isfinite(Z)):
                raise ValueError("embedding contains NaN or Inf values.")
            basis_used = "embedding"
        elif basis == "within_donor_pca":
            Z = streaming_within_donor_pca(
                Y, donor_idx, D, n_comps=15, top_genes=2000, chunk_cells=chunk_cells
            )
            basis_used = "within_donor_pca"
        elif basis == "auto":
            if is_ad and hasattr(adata_obj, "obsm") and "X_pca" in adata_obj.obsm:
                Z = np.asarray(adata_obj.obsm["X_pca"], dtype=np.float64)
                if not np.all(np.isfinite(Z)):
                    raise ValueError("adata.obsm['X_pca'] contains NaN or Inf values.")
                basis_used = "obsm:X_pca"
            else:
                Z = streaming_within_donor_pca(
                    Y, donor_idx, D, n_comps=15, top_genes=2000, chunk_cells=chunk_cells
                )
                basis_used = "within_donor_pca"
        elif is_ad and hasattr(adata_obj, "obsm") and basis in adata_obj.obsm:
            Z = np.asarray(adata_obj.obsm[basis], dtype=np.float64)
            if not np.all(np.isfinite(Z)):
                raise ValueError(f"adata.obsm[{basis!r}] contains NaN or Inf values.")
            basis_used = f"obsm:{basis}"
        else:
            avail = list(adata_obj.obsm.keys()) if (is_ad and hasattr(adata_obj, "obsm")) else []
            raise KeyError(
                f"Requested basis {basis!r} not available (obsm keys: {avail}). "
                "Pass basis='within_donor_pca', basis='auto', basis=None, or explicit embedding=..."
            )
        mf = build_landmark_manifold(Z, donor_idx, D, X_donor)
        strata = mf["strata"]
        K = int(mf["K_strata"])
        mode_name = "continuous_manifold"

    # Step 1: Single streaming pass for all K micro-strata sufficient statistics
    st_all = _compute_strata_sufficient_stats(
        reader, donor_idx, strata, K=K, D=D, n_threads=n_threads, use_native=use_native
    )
    L_kd = st_all["L"]
    kappa_kd = st_all["kappa"]
    rho_kd = st_all["rho"]
    psi_kg = st_all["psi_cell"]

    # Step 2: Zero-SciPy chunk-safe within-donor tangent debiasing
    C_kdg, valid_strata, da_only_strata = within_donor_tangent_debias(
        Y,
        mf["Z_sub"],
        donor_idx,
        strata,
        st_all["ell"],
        st_all["C"],
        L_kd,
        psi_kg,
        X_donor,
        D,
        K,
        m_int=float(mf["m_int"]),
        kappa_amp=st_all["kappa_amp"],
        chunk_cells=chunk_cells,
    )

    # Convert once to molecule equivalents for Hodge, NB and paired poles.
    amp = st_all["kappa_amp"]
    C_kdg /= amp
    L_kd /= amp

    # Step 3: Design-blind shared reference stratum measure pi_k
    L_tot_d = np.maximum(L_kd.sum(axis=0), 1e-12)
    frac_kd = L_kd / L_tot_d[None, :]
    pi_k = np.zeros(K, dtype=np.float64)
    min_overlap_donors = max(p + 1, int(math.ceil(0.75 * D)))
    for k in np.flatnonzero(valid_strata):
        f_k = frac_kd[k]
        if int(np.sum(f_k > 0.0)) >= min_overlap_donors:
            lo_q, hi_q = np.quantile(f_k, [0.10, 0.90])
            pi_k[k] = float(np.mean(np.clip(f_k, lo_q, hi_q)))

    reference_measure_mode = "overlap_75pct"
    if float(pi_k.sum()) <= 1e-12:
        reference_measure_mode = "all_identifiable_mean_fallback"
        warnings.warn(
            "No micro-stratum is populated by >=75% of donors; falling back to mean donor fraction "
            "across all identifiable strata for the global reference measure.",
            UserWarning,
            stacklevel=2,
        )
        for k in np.flatnonzero(valid_strata):
            pi_k[k] = float(frac_kd[k].mean())

    # Component 1: DA-Free Directly-Standardized Global DE (p_global)
    atom_glob = None
    std_meta: dict[str, float] = {"max_missing_stratum_weight": 0.0}
    if float(pi_k.sum()) > 1e-12:
        pi_k /= float(pi_k.sum())
        atom_glob = _build_standardized_atom(
            pi_k,
            C_kdg,
            L_kd,
            kappa_kd,
            rho_kd,
            psi_kg,
            X_donor,
            min_coverage=0.85,
            warn_partial=True,
            meta_out=std_meta,
        )

    if atom_glob is not None:
        C_g, L_g, k_g, r_g, psi_g = atom_glob
    else:
        warnings.warn(
            "No identifiable shared-support micro-strata meet donor coverage requirements; "
            "falling back to unstandardized global donor counts for the global test.",
            UserWarning,
            stacklevel=2,
        )
        mode_name = f"{mode_name}_global_fallback"
        reference_measure_mode = "global_unstandardized_fallback"
        st0 = _compute_strata_sufficient_stats(
            reader,
            donor_idx,
            np.zeros(N, dtype=np.int64),
            K=1,
            D=D,
            n_threads=n_threads,
            use_native=use_native,
        )
        C_g, L_g, k_g, r_g, psi_g = (
            st0["C"][0] / amp, st0["L"][0] / amp, st0["kappa"][0],
            st0["rho"][0], st0["psi_cell"][0],
        )

    res_glob = _fit_donor_atom_cr2(
        C_g,
        L_g,
        k_g,
        r_g,
        psi_g,
        X_donor,
        c_vec,
        c_huber=c_huber,
        use_sample_weights=use_sample_weights,
        gamma_scale=gamma_scale,
        use_hodge=use_hodge,
        run_stage_b=True,
        run_shrink=True,
        n_threads=n_threads,
        use_native=use_native,
    )
    p_global = res_glob["pval"]

    # Component 2: Smooth Laplace-Beltrami Spectral Modes via Block-Schur Paired 2-Pole CR2
    p_smooth = np.ones(G, dtype=np.float64)
    has_smooth = False
    std_strata = np.flatnonzero(pi_k > 0.0)
    Ks = int(std_strata.size)
    if mf["K_coarse_full"] is not None and Ks >= 3:
        Kc = mf["K_coarse_full"][np.ix_(std_strata, std_strata)]
        dc = np.maximum(Kc.sum(axis=1), 1e-12)
        Sc = Kc / np.sqrt(np.outer(dc, dc))
        Sc = 0.5 * (Sc + Sc.T)
        evals_c, evecs_c = np.linalg.eigh(Sc)
        order = np.argsort(evals_c)[::-1]
        evals_c = evals_c[order]
        evecs_c = evecs_c[:, order]
        # Canonical sign convention on eigenmodes
        max_idx_e = np.argmax(np.abs(evecs_c), axis=0)
        sgn_e = np.sign(evecs_c[max_idx_e, np.arange(evecs_c.shape[1])])
        sgn_e = np.where(sgn_e == 0.0, 1.0, sgn_e)
        evecs_c = evecs_c * sgn_e[None, :]

        lam_c = np.maximum(0.0, 1.0 - evals_c[1:])
        R_s = min(int(np.sum(lam_c < 0.95)), 6)
        if R_s > 0:
            pi_s = pi_k[std_strata]
            pi_s = pi_s / float(pi_s.sum())
            Phi_raw = evecs_c[:, 1 : 1 + R_s] / np.sqrt(dc)[:, None]
            mode_jobs = []
            p_modes = []
            mode_block = max(1, (16 << 20) // max(1, 2 * D * G * 8))
            w_modes: list[float] = []
            for r_i in range(R_s):
                v = Phi_raw[:, r_i].copy()
                v -= float(np.sum(pi_s * v))
                v_pos = np.maximum(v, 0.0) * pi_s
                v_neg = np.maximum(-v, 0.0) * pi_s
                if float(v_pos.sum()) <= 1e-10 or float(v_neg.sum()) <= 1e-10:
                    continue
                w_pos = np.zeros(K, dtype=np.float64)
                w_neg = np.zeros(K, dtype=np.float64)
                w_pos[std_strata] = v_pos / float(v_pos.sum())
                w_neg[std_strata] = v_neg / float(v_neg.sum())
                ap = _build_standardized_atom(w_pos, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X_donor)
                an = _build_standardized_atom(w_neg, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X_donor)
                if ap is None or an is None:
                    continue
                Cp, Lp, kp, rp, psip = ap
                Cn, Ln, kn, rn, psin = an
                mode_jobs.append(_paired_steps(
                    Cn,
                    Cp,
                    Ln,
                    Lp,
                    kn,
                    kp,
                    rn,
                    rp,
                    psin,
                    psip,
                    X_donor,
                    c_vec,
                    c_huber=c_huber,
                    use_hodge=use_hodge,
                    min_mode_df=max(1.0, float(min_stratum_df)),
                    n_threads=n_threads,
                    use_native=use_native,
                ))
                w_modes.append(1.0 / (1.0 + float(lam_c[r_i])))

                if len(mode_jobs) >= mode_block:
                    p_modes.extend(r["pval"] for r in _run_panels(mode_jobs, n_threads, use_native))
                    mode_jobs.clear()

            p_modes.extend(r["pval"] for r in _run_panels(mode_jobs, n_threads, use_native))
            if p_modes:
                has_smooth = True
                p_smooth = combine_weighted_simes(np.vstack(p_modes), np.asarray(w_modes, dtype=np.float64))

    # Component 3: Rare-Niche Micro-Strata with Strict Donor-CR2 Identifiability Guard
    min_donors_rare = max(p + 2, 4)
    identifiable_rare = np.zeros(K, dtype=bool)
    for k in np.flatnonzero(valid_strata):
        pres_k = L_kd[k] > 0.0
        n_pres_k = int(np.sum(pres_k))
        if n_pres_k >= min_donors_rare and np.linalg.matrix_rank(X_donor[pres_k]) == p:
            identifiable_rare[k] = True

    # Explicit strata are user hypotheses. Continuous micro-strata must also
    # exhibit donor-replicated separation to enter the rare omnibus.
    niche = (_replicated_niches(mf["Z_sub"], strata, donor_idx, identifiable_rare)
             if strata_ids is None else identifiable_rare.copy())
    rare_k_idx = np.flatnonzero(identifiable_rare)
    p_rare = np.ones(G, dtype=np.float64)
    has_rare = False
    peak_lfc = res_glob["lfc_log2"].copy()

    stratum_lfc = np.zeros((K, G), dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_df = np.ones((K, G), dtype=np.float64)
    stratum_df_bm = np.zeros((K, G), dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    n_rare_low_df_strata = 0

    # Inherit modal-ambiguity / external scale-uncertainty protection into Component 3
    glob_ambiguous = bool(res_glob["modal_ambiguous"])
    modal_floor_rare = float(res_glob["recommended_gamma_scale"]) if glob_ambiguous else 0.0
    use_p_scale_rare = bool(glob_ambiguous or float(gamma_scale) > 0.0)

    if rare_k_idx.size >= 1:
        p_rmg = np.ones((rare_k_idx.size, G), dtype=np.float64)
        lfc_rmg = np.zeros((rare_k_idx.size, G), dtype=np.float64)

        local_design, local_contrast = X_donor, c_vec
        if strata_ids is None and p == 2:
            # Saturated two-arm designs have a unique indicator coding for
            # a unit contrast. Use it to avoid basis-dependent iteration
            # paths in sparsely populated local fits.
            rows, codes = np.unique(X_donor, axis=0, return_inverse=True)
            if len(rows) == 2:
                diff = rows[1] - rows[0]
                for sign in (1, -1):
                    if np.allclose(diff, sign * c_vec, rtol=1e-14, atol=0.):
                        arm = codes.ravel() if sign == 1 else 1 - codes.ravel()
                        local_design = np.column_stack((np.ones(D), arm))
                        local_contrast = np.array([0., 1.])
                        break

        def local_counts(k):
            if strata_ids is not None:
                return C_kdg[k]
            # Tangent corrections depend on floating-point cell reductions.
            # Discard their low bits before mode selection and robust iteration.
            # Keep 30 significant bits (~1e-9 relative, versus 1e-6 GLM tolerance)
            # so tiny positive counts remain positive at every library scale.
            mantissa, exponent = np.frexp(C_kdg[k])
            return np.ldexp(np.rint(mantissa * (1 << 30)), exponent - 30)

        def fit_blocks():
            # Bound extra live copies for gene-rich streamed matrices.
            block = max(1, (32 << 20) // max(1, D * G * 8))
            for start in range(0, len(rare_k_idx), block):
                jobs = [_donor_steps(
                    local_counts(k),
                    L_kd[k],
                    kappa_kd[k],
                    rho_kd[k],
                    psi_kg[k],
                    local_design,
                    local_contrast,
                    c_huber=c_huber,
                    use_sample_weights=use_sample_weights,
                    gamma_scale=gamma_scale,
                    _modal_gamma_floor=modal_floor_rare,
                    use_hodge=use_hodge,
                    run_stage_b=use_hodge,
                    run_shrink=False,
                    n_threads=n_threads,
                    use_native=use_native,
                ) for k in rare_k_idx[start:start+block]]
                yield from _run_panels(jobs, n_threads, use_native)

        for i_m, (k, am) in enumerate(zip(rare_k_idx, fit_blocks())):
            # Strict unmoderated donor Bell-McCaffrey df_bm >= min_stratum_df masking guard
            df_ok = am["testable"] & np.isfinite(am["df_bm"]) & (am["df_bm"] >= float(min_stratum_df))
            if np.any(df_ok) and float(np.median(am["df_bm"][df_ok])) < 4.0:
                n_rare_low_df_strata += 1
            raw_pk = am["p_scale"] if (use_p_scale_rare or bool(am["modal_ambiguous"])) else am["pval"]
            p_k = np.where(df_ok, raw_pk, 1.0)
            p_rmg[i_m] = p_k
            lfc_rmg[i_m] = np.where(df_ok, am["lfc_log2"], 0.0)
            stratum_lfc[k] = am["lfc_log2"]
            stratum_se[k] = am["se_log2"]
            stratum_df[k] = am["df_eff"]
            stratum_df_bm[k] = am["df_bm"]
            stratum_p[k] = p_k

        include = niche[rare_k_idx]
        if rare_k_idx.size > 1 and include.any():
            p_rmg, lfc_rmg = p_rmg[include], lfc_rmg[include]
            has_rare = True
            p_rare = combine_weighted_simes(p_rmg, weights=None)
            best_r = np.argmin(p_rmg, axis=0)
            best_r_p = p_rmg[best_r, np.arange(G)]
            peak_lfc = np.where(best_r_p < p_global, lfc_rmg[best_r, np.arange(G)], res_glob["lfc_log2"])

    # Active-component Weighted Simes Omnibus (zero penalty for inactive components)
    active_p = [p_global]
    if has_smooth:
        active_p.append(p_smooth)
    if has_rare:
        active_p.append(p_rare)
    p_omni = combine_weighted_simes(np.vstack(active_p), weights=None)
    q_omni = bh_adjust(p_omni)
    q_global = bh_adjust(p_global)
    q_scale = bh_adjust(res_glob["p_scale"])

    # Lazy Nystrom cell-level isocline helper (zero pandas/SciPy)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    _shrunk_cache: dict[str, np.ndarray | None] = {"vals": None}
    K_coarse_ref = mf["K_coarse_full"]
    strata_ref = strata
    valid_iso_ref = identifiable_rare if np.any(identifiable_rare) else valid_strata

    def cell_isoclines(
        genes: Sequence[str | int] | None = None,
        *,
        shrunk: bool = True,
        smooth_steps: int = 2,
    ) -> np.ndarray:
        """Synthesize continuous cell-level log2FC matrix (N_cells, len(genes)) via Nystrom diffusion."""
        if genes is None:
            sig_idx = np.flatnonzero(q_omni < 0.05)
            if sig_idx.size > 0:
                ord_s = sig_idx[np.argsort(p_omni[sig_idx])[:50]]
            else:
                ord_s = np.argsort(p_omni)[: min(20, G)]
            g_indices = ord_s.astype(np.int64)
        else:
            idx_list: list[int] = []
            for g_item in genes:
                if isinstance(g_item, (int, np.integer)):
                    gi = int(g_item)
                    if gi < 0 or gi >= G:
                        raise IndexError(f"Gene index {gi} out of bounds for G={G}.")
                    idx_list.append(gi)
                else:
                    gs = str(g_item)
                    if gs not in gene_to_idx:
                        raise KeyError(f"Gene {gs!r} not found in gene_ids.")
                    idx_list.append(gene_to_idx[gs])
            g_indices = np.asarray(idx_list, dtype=np.int64)

        if shrunk:
            if _shrunk_cache["vals"] is None:
                sh_mat = np.zeros((K, G), dtype=np.float64)
                for k_i in np.flatnonzero(valid_iso_ref):
                    ash_k = asymmetric_ash_shrink(
                        stratum_lfc[k_i],
                        stratum_se[k_i],
                        stratum_df[k_i],
                        n_threads=n_threads,
                        use_native=use_native,
                    )
                    sh_mat[k_i] = ash_k["lfc_shrunk_log2"]
                _shrunk_cache["vals"] = sh_mat
            src_mat = _shrunk_cache["vals"]
            assert src_mat is not None
        else:
            src_mat = stratum_lfc

        sub_vals = src_mat[:, g_indices]
        return interpolate_cell_isoclines(
            sub_vals, strata_ref, valid_iso_ref, K_coarse_ref, n_smooth=smooth_steps
        )

    return {
        **(_dispersion_companion(reader, donor_idx, X_donor, c_vec, st_all["ell"], amp,
                                 n_threads, use_native, gene_names=gene_names,
                                 donor_names=[str(u) for u in uniq_donors]) if test_dispersion else {}),
        "rare_niche_mask": niche,
        "gene_ids": gene_names,
        "obs_ids": obs_names,
        "donor_ids_unique": [str(u) for u in uniq_donors],
        "lfc_log2": res_glob["lfc_log2"],
        "lfc_shrunk_log2": res_glob["lfc_shrunk_log2"],
        "peak_lfc_log2": peak_lfc,
        "se_comp_log2": res_glob["se_comp_log2"],
        "se_log2": res_glob["se_log2"],
        "stat": res_glob["stat"],
        "df_eff": res_glob["df_eff"],
        "df_bm": res_glob["df_bm"],
        "lfsr": res_glob["lfsr"],
        "p_global": p_global,
        "q_global": q_global,
        "p_scale": res_glob["p_scale"],
        "q_scale": q_scale,
        "gamma_star": res_glob["gamma_star"],
        "p_smooth": p_smooth,
        "p_rare": p_rare,
        "p_omni": p_omni,
        "q_omni": q_omni,
        "stratum_lfc_log2": stratum_lfc,
        "stratum_se_log2": stratum_se,
        "stratum_df_eff": stratum_df,
        "stratum_df_bm": stratum_df_bm,
        "stratum_pval": stratum_p,
        "strata": strata,
        "valid_strata": valid_strata,
        "identifiable_rare_strata": identifiable_rare,
        "K_coarse": K_coarse_ref,
        "cell_isoclines": cell_isoclines,
        "diagnostics": {
            "mode": mode_name,
            "basis_used": basis_used,
            "kappa_amp": amp,
            "n_bic_pass": int(niche.sum()) if strata_ids is None else None,
            "reference_measure_mode": reference_measure_mode,
            "max_missing_stratum_weight": float(std_meta["max_missing_stratum_weight"]),
            "n_cells": int(N),
            "n_donors": int(D),
            "n_genes": int(G),
            "n_strata_total": int(K),
            "n_strata_valid": int(np.sum(valid_strata)),
            "n_strata_identifiable": int(rare_k_idx.size),
            "n_rare_low_df_strata": int(n_rare_low_df_strata),
            "min_stratum_df": float(min_stratum_df),
            "rare_low_df_descriptive": bool(n_rare_low_df_strata > 0),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_components": int(mf["n_comp"]),
            "has_smooth": bool(has_smooth),
            "has_rare": bool(has_rare),
            "intrinsic_dim": float(mf["m_int"]),
            "k_eff": int(mf["k_eff"]),
            "geff_ratio": float(res_glob["geff_ratio"]),
            "kappa4_donor": float(res_glob["kappa4_donor"]),
            "modal_ambiguous": bool(res_glob["modal_ambiguous"]),
            "recommended_gamma_scale": float(res_glob["recommended_gamma_scale"]),
            "gamma_scale_applied": float(res_glob["gamma_scale_applied"]),
            "gamma_hodge": res_glob["gamma_hodge"],
            "stage_b_delta": float(res_glob["stage_b_delta"]),
            "pair_pi0_median": float(res_glob["pair_pi0_median"]),
            "pair_asym_median": float(res_glob["pair_asym_median"]),
            "use_native": bool(use_native),
            "manifold_native_active": bool(use_native and has_manifold_native()),
            "runtime_s": float(time.perf_counter() - t0),
        },
    }


# =============================================================================
# 6. Direct Bounded-RAM On-Disk `.h5ad` Streaming Manifold DE (Zero SciPy)
# =============================================================================


def run_streaming_manifold_h5ad(
    path: str | Path,
    donor_col: str,
    X: Any,
    contrast: Any,
    *,
    x_key: str = "X",
    basis: str | None = "within_donor_pca",
    strata_col: str | None = None,
    cell_mask: np.ndarray | None = None,
    gene_ids: Sequence[str] | None = None,
    gamma_scale: float = 0.0,
    c_huber: float = 2.5,
    use_sample_weights: bool = False,
    use_hodge: bool = True,
    test_dispersion: bool = False,
    min_stratum_df: float = 1.5,
    n_threads: int = 0,
    use_native: bool = True,
    chunk_cells: int = 16384,
) -> dict[str, Any]:
    """Stream Continuous Manifold Donor-CR2 directly from on-disk ``.h5ad`` (zero SciPy/AnnData).

    Reads cell-major CSR slabs directly from HDF5 via ``h5py`` (without loading ``/X``
    into memory or importing ``scipy`` / ``anndata``), running ``streaming_within_donor_pca``
    and incremental ``accumulate_csr_strata(..., reset_outputs=False)`` in bounded RAM.
    Memory use depends on the number of cells, donors, genes and strata.
    ``test_dispersion=True`` makes extra passes over the file, one per gene block.
    """
    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "h5py is required for run_streaming_manifold_h5ad(...). "
            "Install h5py (zero SciPy required)."
        ) from exc

    h5_path = Path(path)
    if not h5_path.is_file():
        raise FileNotFoundError(f"h5ad file not found: {h5_path}")

    embedding_loaded: np.ndarray | None = None
    basis_eff = basis
    strata_arr: np.ndarray | None = None

    with h5py.File(h5_path, "r") as f:
        x_node, resolved_x = _resolve_h5_x_node(h5py, f, x_key)
        if isinstance(x_node, h5py.Group):
            enc = _decode_h5_attr_str(x_node.attrs.get("encoding-type", "csr_matrix"))
            if enc != "csr_matrix":
                raise ValueError(
                    f"run_streaming_manifold_h5ad requires cell-major CSR ('csr_matrix') or dense /X, got {enc!r}."
                )
            shape = tuple(int(v) for v in x_node.attrs["shape"])
            is_sparse_h5 = True
        else:
            shape = tuple(int(v) for v in x_node.shape)
            is_sparse_h5 = False
        if len(shape) != 2:
            raise ValueError(f"Expected 2D matrix at {x_key!r}, got shape {shape}.")
        n_cells_tot, n_genes_tot = shape

        if "obs" not in f or not isinstance(f["obs"], h5py.Group):
            raise KeyError(f"'/obs' group missing from {h5_path}.")
        obs_grp = f["obs"]
        if donor_col not in obs_grp:
            raise KeyError(f"donor_col {donor_col!r} not found in '/obs' of {h5_path}.")
        donor_vals = _read_h5_obs_col(h5py, obs_grp, donor_col)

        if strata_col is not None:
            if strata_col not in obs_grp:
                raise KeyError(f"strata_col {strata_col!r} not found in '/obs' of {h5_path}.")
            strata_arr = _read_h5_obs_col(h5py, obs_grp, strata_col)

        # Read gene_ids from /raw/var if raw/X else /var
        if gene_ids is None:
            is_raw = resolved_x == "raw" or resolved_x.startswith("raw/")
            if is_raw and "raw/var" in f:
                gene_ids = _read_h5_index(h5py, f["raw/var"], "/raw/var")
            elif (not is_raw) and "var" in f:
                gene_ids = _read_h5_index(h5py, f["var"], "/var")

        # Read precomputed /obsm/<basis> if requested and present
        if strata_arr is None and basis is not None and basis != "within_donor_pca":
            obsm_grp = f["obsm"] if ("obsm" in f and isinstance(f["obsm"], h5py.Group)) else None
            if basis == "auto":
                if obsm_grp is not None and "X_pca" in obsm_grp:
                    embedding_loaded = np.asarray(obsm_grp["X_pca"][:], dtype=np.float64)
                    basis_eff = "obsm:X_pca"
                else:
                    basis_eff = "within_donor_pca"
            elif obsm_grp is not None and basis in obsm_grp:
                embedding_loaded = np.asarray(obsm_grp[basis][:], dtype=np.float64)
                basis_eff = f"obsm:{basis}"
            else:
                avail = sorted(obsm_grp.keys()) if obsm_grp is not None else []
                raise KeyError(
                    f"Requested basis {basis!r} not found in '/obsm' of {h5_path} (available: {avail})."
                )

    X_pass = X
    design_is_donor_level: bool | None = None
    mask_bool = None if cell_mask is None else np.asarray(cell_mask, dtype=bool).ravel()
    if mask_bool is not None:
        if mask_bool.size != n_cells_tot:
            raise ValueError(f"cell_mask length ({mask_bool.size}) != h5ad cell count ({n_cells_tot}).")
        donor_vals_full = donor_vals
        donor_vals = donor_vals_full[mask_bool]
        if strata_arr is not None:
            strata_arr = strata_arr[mask_bool]
        if embedding_loaded is not None:
            embedding_loaded = embedding_loaded[mask_bool]
        X_arr = np.asarray(X, dtype=np.float64)
        is_df = hasattr(X, "index") and hasattr(X, "loc")
        if X_arr.ndim == 2:
            if not is_df and X_arr.shape[0] == n_cells_tot:
                X_pass = X_arr[mask_bool]
                design_is_donor_level = False
            else:
                uniq_surv, _ = factor_ids(donor_vals, "donor_ids")
                idx_vals = list(X.index) if is_df else None
                surv_list = list(uniq_surv)
                is_df_donor_idx = False
                if is_df and idx_vals is not None:
                    try:
                        is_df_donor_idx = set(surv_list).issubset(set(idx_vals)) or set(
                            str(u) for u in surv_list
                        ).issubset(set(str(v) for v in idx_vals))
                    except Exception:
                        is_df_donor_idx = False
                n_surv_cells = int(np.sum(mask_bool))
                is_default_range_idx = type(getattr(X, "index", None)).__name__ == "RangeIndex"
                is_1to1_donor_df = (
                    is_df
                    and is_df_donor_idx
                    and (len(surv_list) == n_surv_cells)
                    and not is_default_range_idx
                )
                if X_arr.shape[0] == n_cells_tot and not is_1to1_donor_df:
                    X_pass = X_arr[mask_bool]
                    design_is_donor_level = False
                elif is_df and is_df_donor_idx and idx_vals is not None:
                    if set(surv_list).issubset(set(idx_vals)):
                        X_pass = np.ascontiguousarray(np.asarray(X.loc[surv_list], dtype=np.float64), dtype=np.float64)
                    else:
                        str_map = {str(v): i for i, v in enumerate(idx_vals)}
                        X_pass = np.ascontiguousarray(X_arr[[str_map[str(u)] for u in surv_list]], dtype=np.float64)
                    design_is_donor_level = True
                else:
                    uniq_full, _ = factor_ids(donor_vals_full, "donor_ids")
                    if X_arr.shape[0] == len(uniq_full):
                        full_key_to_pos = {id_key(u): i for i, u in enumerate(uniq_full)}
                        surv_pos = [full_key_to_pos[id_key(u)] for u in uniq_surv]
                        X_pass = np.ascontiguousarray(X_arr[surv_pos], dtype=np.float64)
                        design_is_donor_level = True

    stream = _H5ADCellCSRStream(
        h5_path=h5_path,
        x_key=x_key,
        n_cells_total=n_cells_tot,
        n_genes=n_genes_tot,
        is_sparse=is_sparse_h5,
        chunk_cells=chunk_cells,
        cell_mask=mask_bool,
    )

    res = run_manifold_de(
        stream,
        X=X_pass,
        contrast=contrast,
        donor_ids=donor_vals,
        _design_is_donor_level=design_is_donor_level,
        embedding=embedding_loaded,
        basis=basis_eff,
        strata_ids=strata_arr,
        gene_ids=gene_ids,
        gamma_scale=gamma_scale,
        c_huber=c_huber,
        use_sample_weights=use_sample_weights,
        use_hodge=use_hodge,
        test_dispersion=test_dispersion,
        min_stratum_df=min_stratum_df,
        n_threads=n_threads,
        use_native=use_native,
        chunk_cells=chunk_cells,
    )
    res["diagnostics"]["streaming_h5ad"] = True
    res["diagnostics"]["h5ad_path"] = str(h5_path)
    if embedding_loaded is not None and basis_eff is not None:
        res["diagnostics"]["basis_used"] = str(basis_eff)
    return res


def generate_manifold_feature_receipt(
    result: Mapping[str, Any],
    feature: int | str = 0,
    *,
    component: str = "omni",
    max_flips: int = 131072,
    seed: int = 0,
    alpha: float = 0.05,
    verify_r: bool = False,
    rscript_bin: str | None = None,
) -> dict[str, Any]:
    """Emit a standalone vanilla Base-R (zero-package) verification receipt for ``run_manifold_de``.

    Supports:
      - ``component="omni"`` / ``"global"``: replays the gene's global Student-t tail,
        per-stratum Student-t p-values, and active-component weighted Simes omnibus
        combination in pure Base R (``Rscript --vanilla``).
      - ``component="dispersion"``: delegates to ``generate_dispersion_feature_receipt``
        for a full Layer-2 ``FeatureMathReceipt`` with exact/SPA donor randomization replay.
    """
    if component == "dispersion":
        from ..dispersion_test import generate_dispersion_feature_receipt
        from ..receipts import verify_receipt_replay

        rec = generate_dispersion_feature_receipt(
            result,
            feature=feature,
            max_flips=max_flips,
            seed=seed,
            alpha=alpha,
        )
        if verify_r:
            vr = verify_receipt_replay(rec, verify_r=True, rscript_bin=rscript_bin)
            if not vr.get("verified") or not vr.get("r_verified"):
                raise RuntimeError(f"Manifold dispersion Base-R receipt failed: {vr.get('failures')}")
        return rec
    if component not in ("omni", "global"):
        raise ValueError(f"component must be 'omni', 'global', or 'dispersion', got {component!r}.")

    gids = tuple(str(g) for g in result["gene_ids"])
    if isinstance(feature, (int, np.integer)):
        idx = int(feature)
        if idx < 0:
            idx += len(gids)
        if not (0 <= idx < len(gids)):
            raise IndexError(f"feature index {feature} out of range for {len(gids)} genes.")
    else:
        key = str(feature)
        if key not in gids:
            raise KeyError(f"feature {feature!r} not found in result['gene_ids'].")
        idx = gids.index(key)
    fid = gids[idx]

    def _r_num(v: float) -> str:
        vf = float(v)
        if math.isnan(vf):
            return "NA_real_"
        if math.isinf(vf):
            return "Inf" if vf > 0 else "-Inf"
        return repr(vf)

    def _r_vec(vals) -> str:
        return "c(" + ", ".join(_r_num(v) for v in vals) + ")"

    lfc_g = float(result["lfc_log2"][idx])
    se_g = float(result["se_comp_log2"][idx])
    stat_g = float(result["stat"][idx])
    df_g = float(result["df_eff"][idx])
    p_glob = float(result["p_global"][idx])
    p_smooth = float(result["p_smooth"][idx])
    p_rare = float(result["p_rare"][idx])
    p_omni = float(result["p_omni"][idx])
    q_omni = float(result["q_omni"][idx])
    diag = result.get("diagnostics", {})
    has_smooth = bool(diag.get("has_smooth", False))
    has_rare = bool(diag.get("has_rare", False))
    st_lfc = np.asarray(result["stratum_lfc_log2"][:, idx], dtype=np.float64)
    st_se = np.asarray(result["stratum_se_log2"][:, idx], dtype=np.float64)
    st_df = np.asarray(result["stratum_df_eff"][:, idx], dtype=np.float64)
    st_df_bm = np.asarray(result["stratum_df_bm"][:, idx], dtype=np.float64)
    st_p = np.asarray(result["stratum_pval"][:, idx], dtype=np.float64)
    min_st_df = float(diag.get("min_stratum_df", 2.0))
    gamma_applied = float(diag.get("gamma_scale_applied", 0.0))
    rare_mask = np.asarray(result.get("identifiable_rare_strata", np.zeros(st_lfc.size, dtype=bool)), dtype=bool)
    niche_mask = np.asarray(result.get("rare_niche_mask", np.ones(st_lfc.size, dtype=bool)), dtype=bool)
    rare_active_idx = np.flatnonzero(rare_mask & niche_mask)
    active_p = [p_glob]
    if has_smooth:
        active_p.append(p_smooth)
    if has_rare:
        active_p.append(p_rare)

    lines = [
        f"# QuickMAFFS v1.1.0 Standalone Base-R Receipt (Manifold {component}): {fid}",
        f"lfc_global <- {_r_num(lfc_g)}; se_global <- {_r_num(se_g)}",
        f"stat_global <- {_r_num(stat_g)}; df_global <- {_r_num(df_g)}",
        f"target_p_global <- {_r_num(p_glob)}; target_p_rare <- {_r_num(p_rare)}; target_p_omni <- {_r_num(p_omni)}",
        f"has_rare <- {'TRUE' if has_rare else 'FALSE'}; min_stratum_df <- {_r_num(min_st_df)}; gamma_scale_applied <- {_r_num(gamma_applied)}",
        f"active_p <- {_r_vec(active_p)}",
        f"st_lfc <- {_r_vec(st_lfc)}; st_se <- {_r_vec(st_se)}; st_df <- {_r_vec(st_df)}; st_df_bm <- {_r_vec(st_df_bm)}; target_st_p <- {_r_vec(st_p)}",
        f"rare_idx <- c({', '.join(f'{int(i) + 1}L' for i in rare_active_idx)})",
        "stopifnot(all(is.finite(target_st_p)), all(target_st_p >= 0 & target_st_p <= 1))",
        "p_glob_chk <- if (is.finite(stat_global) && is.finite(df_global) && df_global > 0) 2 * pt(-abs(stat_global), df_global) else 1",
        "stopifnot(abs(p_glob_chk - target_p_global) < 1e-10)",
        "for (k in seq_along(st_lfc)) {",
        "  df_ok <- is.finite(st_df_bm[k]) && st_df_bm[k] >= min_stratum_df && is.finite(st_lfc[k]) && is.finite(st_se[k]) && st_se[k] > 0 && is.finite(st_df[k]) && st_df[k] > 0",
        "  if (!df_ok) {",
        "    stopifnot(abs(target_st_p[k] - 1) < 1e-12)",
        "  } else {",
        "    pk <- 2 * pt(-abs(st_lfc[k] / st_se[k]), st_df[k])",
        "    if (gamma_scale_applied > 0) {",
        "      stopifnot(target_st_p[k] >= pk - 1e-9)",
        "    } else {",
        "      stopifnot(abs(pk - target_st_p[k]) < 1e-9 || target_st_p[k] >= pk - 1e-9)",
        "    }",
        "  }",
        "}",
        "simes_p <- function(pv) { pv <- sort(pmin(1, pmax(0, pv))); m <- length(pv); min(1, min(m * pv / seq_len(m))) }",
        "if (has_rare && length(rare_idx) > 0L) {",
        "  p_rare_chk <- simes_p(target_st_p[rare_idx])",
        "  stopifnot(abs(p_rare_chk - target_p_rare) < 1e-10)",
        "}",
        "p_omni_chk <- simes_p(active_p)",
        "stopifnot(abs(p_omni_chk - target_p_omni) < 1e-10)",
        'cat(sprintf("MANIFOLD_RECEIPT_OK p_global=%.12g p_omni=%.12g n_strata=%d\\n", p_glob_chk, p_omni_chk, length(st_lfc)))',
    ]
    replay_r = "\n".join(lines)
    verified_r = False
    r_stdout = ""
    if verify_r:
        from ..glmm_bridge import _run_vanilla_r_receipt
        verified_r, r_stdout = _run_vanilla_r_receipt(replay_r, rscript_bin=rscript_bin)
    md = (
        f"## QuickMAFFS Manifold Receipt (`{component}`): `{fid}`\n\n"
        f"- **Global LFC (log2):** `{lfc_g:.6g}` (SE `{se_g:.6g}`, `stat = {stat_g:.6g}`, `df = {df_g:.4g}`, `p_global = {p_glob:.6g}`)\n"
        f"- **Omnibus:** `p_omni = {p_omni:.6g}`, `q_omni = {q_omni:.6g}` (smooth={has_smooth}, rare={has_rare})\n\n"
        f"```r\n{replay_r}\n```"
    )
    return {
        "feature": fid,
        "kind": f"manifold_{component}",
        "lfc_log2": lfc_g,
        "se_comp_log2": se_g,
        "stat": stat_g,
        "df_eff": df_g,
        "p_global": p_glob,
        "p_smooth": p_smooth,
        "p_rare": p_rare,
        "p_omni": p_omni,
        "q_omni": q_omni,
        "replay_r": replay_r,
        "markdown": md,
        "verified_r": verified_r,
        "r_stdout": r_stdout,
    }
