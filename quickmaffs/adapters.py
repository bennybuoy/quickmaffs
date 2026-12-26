"""Zero-SciPy, zero-copy ecosystem adapters for QuickMAFFS v4.

Provides duck-typed adapters and convenience wrappers for:
  - ``AnnData`` (real or duck-typed ``.X``, ``.obs``, ``.var``, ``.layers``, ``.obsm``)
  - ``MuData`` (real or duck-typed ``.mod`` mapping with shared-donor alignment)
  - ``SpatialData`` (real or duck-typed ``.tables`` / ``.table`` with 2D/3D coordinates)
  - Bioconductor ``SingleCellExperiment`` / ``SummarizedExperiment`` lossless dict interchange

Hard invariants:
  - Zero SciPy imports anywhere (``sys.modules["scipy"] = None`` is guaranteed to pass).
  - Zero hard imports of ``anndata``, ``mudata``, ``spatialdata``, or ``pandas``.
  - Sparse matrices are NEVER densified during extraction, transposition, alignment,
    interchange serialization, or delegation to sparse QuickMAFFS engines.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from ._identifiers import factor_ids, id_key, identifier_values
from .formula import (
    _coerce_pandas_extension_1d,
    _duplicate_column_names,
    _extract_aligned_metadata_column,
    _result_to_columns_dict,
    _snap_block_constant_noise,
    design_from_formula,
    from_dataframe,
    parse_formula,
)
from .pipeline import run_de
from .plugins.singlecell import _SimpleCSC, _SimpleCSR

from .glmm_bridge import run_bridge_tmt_proteomics, run_glmm_dataframe

__all__ = [
    "run_bridge_tmt_proteomics", "run_glmm_dataframe",
    "extract_anndata",
    "extract_mudata",
    "extract_spatialdata",
    "from_summarized_experiment_dict",
    "run_crossmodal_mudata",
    "run_de_anndata",
    "run_de_dataframe",
    "run_longitudinal_dataframe",
    "run_multiome_mudata",
    "run_perturb_anndata",
    "run_proteomics_dataframe",
    "run_spatial_anndata",
    "run_splicing_counts",
    "run_streaming_h5ad",
    "run_survival_dataframe",
    "to_singlecell_experiment_dict",
]


# ---------------------------------------------------------------------------
# Internal Duck-Typed Helpers (Zero SciPy / Zero Pandas / Zero AnnData)
# ---------------------------------------------------------------------------


def _is_sparse_like(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return False
    if not hasattr(obj, "shape"):
        return False
    if hasattr(obj, "tocsr"):
        return True
    if hasattr(obj, "data") and hasattr(obj, "indices") and hasattr(obj, "indptr"):
        return True
    if hasattr(obj, "data") and hasattr(obj, "row") and hasattr(obj, "col"):
        return True
    return False


def _is_scipy_sparse(obj: Any) -> bool:
    return type(obj).__module__.startswith("scipy.sparse")


def _validate_compressed_buffers(
    data: Any,
    indices: Any,
    indptr: Any,
    n_major: int,
    n_minor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data_a = np.asarray(data)
    idx_a = np.asarray(indices)
    ptr_raw = np.asarray(indptr)
    if data_a.ndim != 1 or idx_a.ndim != 1 or ptr_raw.ndim != 1:
        raise ValueError("Sparse buffers data, indices, and indptr must be 1-D arrays.")
    if not np.issubdtype(ptr_raw.dtype, np.integer):
        raise ValueError(f"Sparse indptr must have an integer dtype, got {ptr_raw.dtype}.")
    if not np.issubdtype(idx_a.dtype, np.integer):
        raise ValueError(f"Sparse indices must have an integer dtype, got {idx_a.dtype}.")
    ptr_a = ptr_raw.astype(np.int64, copy=False)
    if data_a.size != idx_a.size:
        raise ValueError(
            f"Sparse buffer length mismatch: data ({data_a.size}) != indices ({idx_a.size})."
        )
    if ptr_a.size != n_major + 1:
        raise ValueError(
            f"Sparse indptr length ({ptr_a.size}) must equal major_dim + 1 ({n_major + 1})."
        )
    if ptr_a.size > 0:
        if int(ptr_a[0]) != 0 or int(ptr_a[-1]) != data_a.size:
            raise ValueError(
                f"Sparse indptr endpoints ({int(ptr_a[0])}, {int(ptr_a[-1])}) "
                f"must be (0, {data_a.size})."
            )
        if ptr_a.size > 1 and bool(np.any(np.diff(ptr_a) < 0)):
            raise ValueError("Sparse indptr must be monotonically non-decreasing.")
    if idx_a.size > 0 and (int(np.min(idx_a)) < 0 or int(np.max(idx_a)) >= n_minor):
        raise ValueError(
            f"Sparse indices out of bounds for minor dimension {n_minor}."
        )
    return data_a, idx_a, ptr_a


def _coo_to_csr(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
) -> _SimpleCSR:
    """Convert COO triplets into canonical sorted ``_SimpleCSR`` without SciPy."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    d = np.asarray(data)
    r = np.asarray(rows, dtype=np.int64)
    c = np.asarray(cols, dtype=np.int64)
    if d.ndim != 1 or r.ndim != 1 or c.ndim != 1 or not (d.size == r.size == c.size):
        raise ValueError("COO arrays data, row, col must be 1-D of equal length.")
    if d.size == 0:
        return _SimpleCSR(
            np.zeros(0, dtype=d.dtype),
            np.zeros(0, dtype=np.int32),
            np.zeros(n_rows + 1, dtype=np.int64),
            (n_rows, n_cols),
        )
    if int(np.min(r)) < 0 or int(np.max(r)) >= n_rows or int(np.min(c)) < 0 or int(np.max(c)) >= n_cols:
        raise ValueError(f"COO coordinates out of bounds for shape {(n_rows, n_cols)}.")
    order = np.lexsort((c, r))
    r_s = r[order]
    c_s = c[order].astype(np.int32 if n_cols < (1 << 31) else np.int64, copy=False)
    d_s = d[order]
    counts = np.bincount(r_s, minlength=n_rows)
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    csr = _SimpleCSR(d_s, c_s, indptr, (n_rows, n_cols))
    csr.sum_duplicates()
    return csr


def _sparse_to_genes_by_cells_csr(mat: Any, *, transpose: bool = True) -> Any:
    """Convert a sparse matrix to canonical ``(G, N)`` CSR without ever densifying.

    Zero-copy fast path:
      - When ``transpose=True`` and input is CSC ``(N, G)``, transposing CSC directly
        yields CSR ``(G, N)`` sharing ``data``, ``indices``, and ``indptr`` buffers.
      - When ``transpose=False`` and input is already CSR ``(G, N)``, returns it
        directly (zero copy).
    """
    shape = tuple(int(x) for x in mat.shape)
    if len(shape) != 2:
        raise ValueError(f"Expected 2-D sparse matrix, got shape {shape}.")
    n_rows, n_cols = shape
    fmt = getattr(mat, "format", None)

    # Preserve SciPy sparse container if already a live SciPy sparse matrix
    if _is_scipy_sparse(mat):
        if transpose:
            t_mat = mat.T
            return t_mat if getattr(t_mat, "format", None) == "csr" else t_mat.tocsr()
        return mat if fmt == "csr" else mat.tocsr()

    # Fast zero-copy paths for _SimpleCSR / _SimpleCSC
    if isinstance(mat, _SimpleCSR):
        return mat.T.tocsr() if transpose else mat
    if isinstance(mat, _SimpleCSC):
        return mat.T if transpose else mat.tocsr()

    # COO-like duck-typed sparse object
    if (
        fmt == "coo"
        or (hasattr(mat, "row") and hasattr(mat, "col") and hasattr(mat, "data") and not hasattr(mat, "indptr"))
    ):
        if transpose:
            return _coo_to_csr(mat.data, mat.col, mat.row, (n_cols, n_rows))
        return _coo_to_csr(mat.data, mat.row, mat.col, (n_rows, n_cols))

    # Duck-typed compressed sparse object with .data, .indices, .indptr
    if hasattr(mat, "data") and hasattr(mat, "indices") and hasattr(mat, "indptr"):
        ptr_len = int(np.asarray(mat.indptr).size)
        if fmt is None and n_rows == n_cols:
            raise ValueError(
                f"Ambiguous square sparse matrix of shape {shape} without a `.format` attribute; "
                "set `.format = 'csr'` or `'csc'`."
            )
        is_csc = fmt == "csc" or (fmt is None and ptr_len == n_cols + 1 and ptr_len != n_rows + 1)
        is_csr = fmt == "csr" or (fmt is None and ptr_len == n_rows + 1)
        if is_csc:
            data_a, idx_a, ptr_a = _validate_compressed_buffers(
                mat.data, mat.indices, mat.indptr, n_cols, n_rows
            )
            if transpose:
                # Zero-copy CSC (N, G) -> CSR (G, N)
                return _SimpleCSR(data_a, idx_a, ptr_a, (n_cols, n_rows))
            return _SimpleCSC(data_a, idx_a, ptr_a, (n_rows, n_cols)).tocsr()
        if is_csr:
            data_a, idx_a, ptr_a = _validate_compressed_buffers(
                mat.data, mat.indices, mat.indptr, n_rows, n_cols
            )
            if transpose:
                return _SimpleCSC(data_a, idx_a, ptr_a, (n_cols, n_rows)).tocsr()
            return _SimpleCSR(data_a, idx_a, ptr_a, (n_rows, n_cols))

    # Generic fallback for any other duck-typed .tocsr() object
    if hasattr(mat, "tocsr"):
        if transpose and hasattr(mat, "T"):
            return mat.T.tocsr()
        csr = mat.tocsr()
        if transpose:
            return _sparse_to_genes_by_cells_csr(csr, transpose=True)
        return csr

    raise TypeError(f"Unsupported sparse matrix type {type(mat).__name__}.")


def _subset_columns(mat: Any, col_idx: np.ndarray) -> Any:
    """Slice columns ``col_idx`` from canonical ``(G, N)`` matrix without densifying sparse."""
    idx = np.asarray(col_idx, dtype=np.int64).ravel()
    if _is_sparse_like(mat):
        if _is_scipy_sparse(mat) or isinstance(mat, _SimpleCSR):
            return mat[:, idx].tocsr()
        return _sparse_to_genes_by_cells_csr(mat, transpose=False)[:, idx].tocsr()
    arr = np.asarray(mat, dtype=np.float64)
    return arr[:, idx]


def _preserve_1d_table_col(raw_v: Any) -> np.ndarray:
    """Convert a metadata column to a 1D ndarray without coercing mixed scalar types (e.g. 0 vs '0')."""
    if isinstance(raw_v, (np.ma.MaskedArray, np.ndarray)):
        return raw_v
    if hasattr(raw_v, "to_numpy"):
        return _coerce_pandas_extension_1d(raw_v)
    vals = list(raw_v)
    if not vals:
        return np.empty(0, dtype=object)
    kinds: set[str] = set()
    for v in vals:
        if isinstance(v, (bool, np.bool_)):
            kinds.add("bool")
        elif isinstance(v, (int, float, np.integer, np.floating)):
            kinds.add("num")
        elif isinstance(v, (str, np.str_)):
            kinds.add("str")
        elif isinstance(v, (bytes, np.bytes_)):
            kinds.add("bytes")
        else:
            kinds.add(type(v).__qualname__)
    if len(kinds) > 1 or any(isinstance(v, tuple) for v in vals):
        out = np.empty(len(vals), dtype=object)
        out[:] = vals
        return out
    return np.asarray(vals)


def _extract_table_columns(
    table: Any,
    expected_len: int,
    cols: Sequence[str] | None = None,
    *,
    table_name: str = "obs",
) -> dict[str, np.ndarray]:
    """Extract metadata table (pandas DataFrame, dict, structured array, or None) into dict[str, ndarray]."""
    if table is None:
        if cols is not None and len(cols) > 0:
            raise ValueError(f"Requested columns {list(cols)!r}, but {table_name} is None.")
        return {}

    if isinstance(table, Mapping):
        avail = list(table.keys())
        selected = avail if cols is None else list(cols)
        out: dict[str, np.ndarray] = {}
        for k in selected:
            if k not in table:
                raise KeyError(f"Column {k!r} not found in {table_name} (available: {avail!r}).")
            raw_v = table[k]
            arr = _preserve_1d_table_col(raw_v)
            if arr.ndim != 1 or arr.shape[0] != expected_len:
                raise ValueError(
                    f"{table_name}[{k!r}] length ({arr.shape}) does not match expected length {expected_len}."
                )
            out[str(k)] = arr
        return out

    # Structured numpy array
    if isinstance(table, np.ndarray) and table.dtype.names is not None:
        avail = list(table.dtype.names)
        if table.shape[0] != expected_len:
            raise ValueError(
                f"{table_name} length ({table.shape[0]}) does not match expected length {expected_len}."
            )
        selected = avail if cols is None else list(cols)
        out = {}
        for k in selected:
            if k not in avail:
                raise KeyError(f"Column {k!r} not found in {table_name} (available: {avail!r}).")
            out[str(k)] = np.asarray(table[k])
        return out

    # Duck-typed DataFrame (pandas, polars, etc.)
    if hasattr(table, "columns") and hasattr(table, "__getitem__"):
        avail = [str(c) for c in table.columns]
        avail_set = set(avail)
        dup_cols = _duplicate_column_names(table)
        if hasattr(table, "__len__") and len(table) != expected_len:
            raise ValueError(
                f"{table_name} length ({len(table)}) does not match expected length {expected_len}."
            )
        if cols is None:
            # Skip unreferenced duplicated columns rather than failing on 2-D sub-DataFrames;
            # any explicitly referenced duplicate column raises a clear ValueError below.
            selected: list[str] = []
            seen_sel: set[str] = set()
            for c in avail:
                if c not in dup_cols and c not in seen_sel:
                    selected.append(c)
                    seen_sel.add(c)
        else:
            selected = [str(c) for c in cols]
        out = {}
        for k in selected:
            if k not in avail_set:
                raise KeyError(f"Column {k!r} not found in {table_name} (available: {avail!r}).")
            if k in dup_cols:
                raise ValueError(
                    f"{table_name} contains duplicate column name {k!r}; "
                    f"disambiguate or drop duplicate columns."
                )
            col_obj = table[k]
            arr = _preserve_1d_table_col(col_obj)
            if arr.ndim != 1 or arr.shape[0] != expected_len:
                raise ValueError(
                    f"{table_name}[{k!r}] length ({arr.shape}) does not match expected length {expected_len}."
                )
            out[k] = arr
        return out

    raise TypeError(
        f"Unsupported {table_name} table type {type(table).__name__}; expected dict, DataFrame, or None."
    )


def _extract_axis_ids(
    obj: Any,
    primary_attr: str,
    table_attr: str,
    expected_len: int,
    default_prefix: str,
) -> np.ndarray:
    raw = getattr(obj, primary_attr, None)
    if raw is None:
        tbl = getattr(obj, table_attr, None)
        if tbl is not None and hasattr(tbl, "index"):
            raw = tbl.index
    if raw is None:
        return np.array([f"{default_prefix}_{i}" for i in range(expected_len)], dtype=object)
    vals = raw.to_numpy() if hasattr(raw, "to_numpy") else np.asarray(list(raw) if not isinstance(raw, np.ndarray) else raw)
    vals = np.asarray(vals)
    if vals.ndim != 1 or vals.shape[0] != expected_len:
        raise ValueError(
            f"{primary_attr} length ({vals.shape}) does not match expected dimension {expected_len}."
        )
    return vals


def _extract_coords_from_obsm(
    adata: Any,
    spatial_key: str | None,
    n_obs: int,
) -> np.ndarray | None:
    if spatial_key is None:
        return None
    obsm = getattr(adata, "obsm", None)
    if obsm is None:
        return None
    has_key = False
    if isinstance(obsm, Mapping):
        has_key = spatial_key in obsm
    elif hasattr(obsm, "keys"):
        has_key = spatial_key in set(obsm.keys())
    if not has_key:
        return None
    raw_coords = obsm[spatial_key]
    if hasattr(raw_coords, "to_numpy"):
        raw_coords = raw_coords.to_numpy()
    coords = np.asarray(raw_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != n_obs or coords.shape[1] < 2:
        raise ValueError(
            f"obsm[{spatial_key!r}] must have shape (N={n_obs}, D>=2), got {coords.shape}."
        )
    return coords


def _is_anndata_like(obj: Any) -> bool:
    return hasattr(obj, "obs") and (hasattr(obj, "X") or hasattr(obj, "layers"))


def _is_spatialdata_like(obj: Any) -> bool:
    return (hasattr(obj, "tables") and isinstance(getattr(obj, "tables"), Mapping)) or (
        hasattr(obj, "table") and getattr(obj, "table") is not None
    )


def _csr_donor_mean_dense(
    counts: Any,
    donor_codes: np.ndarray,
    n_donors: int,
) -> np.ndarray:
    """Aggregate cell-level ``(G, N)`` matrix to donor-level mean ``(G, P)`` without densifying CSR."""
    G, N = int(counts.shape[0]), int(counts.shape[1])
    codes = np.asarray(donor_codes, dtype=np.int64)
    if codes.shape != (N,):
        raise ValueError(f"donor_codes length ({codes.shape}) must match N={N}.")
    counts_per_donor = np.bincount(codes, minlength=n_donors).astype(np.float64)
    if np.any(counts_per_donor <= 0.0):
        raise ValueError("Every shared donor must have at least one observation.")

    out = np.zeros((G, n_donors), dtype=np.float64)
    if _is_sparse_like(counts):
        csr = counts if getattr(counts, "format", None) == "csr" else _sparse_to_genes_by_cells_csr(counts, transpose=False)
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int64)
        data = np.asarray(csr.data, dtype=np.float64)
        for g in range(G):
            s0 = int(indptr[g])
            s1 = int(indptr[g + 1])
            if s0 < s1:
                np.add.at(out[g], codes[indices[s0:s1]], data[s0:s1])
    else:
        arr = np.asarray(counts, dtype=np.float64)
        for p in range(n_donors):
            out[:, p] = np.sum(arr[:, codes == p], axis=1)
    out /= counts_per_donor[None, :]
    return out


# ---------------------------------------------------------------------------
# Public Ecosystem Adapters
# ---------------------------------------------------------------------------


def extract_anndata(
    adata: Any,
    layer: str | None = None,
    obs_cols: Sequence[str] | None = None,
    spatial_key: str | None = "spatial",
) -> dict[str, Any]:
    """Extract canonical ``(G, N)`` counts and metadata from an AnnData or duck-typed object.

    Preserves sparsity without densification:
      - CSC ``(N, G)`` inputs are transposed zero-copy to CSR ``(G, N)``.
      - CSR ``(N, G)`` inputs are transposed to CSR ``(G, N)`` in sparse format.
      - Dense ``float64`` inputs return a zero-copy transposed ``(G, N)`` view.

    Parameters
    ----------
    adata:
        ``anndata.AnnData`` or duck-typed object exposing ``X`` / ``layers``, ``obs``,
        optional ``var``, ``obs_names``, ``var_names``, and ``obsm``.
    layer:
        Optional key in ``adata.layers`` to extract instead of ``adata.X``.
    obs_cols:
        Optional subset of column names to extract from ``adata.obs``. When ``None``,
        all columns in ``adata.obs`` are extracted.
    spatial_key:
        Optional key in ``adata.obsm`` containing 2D/3D spatial coordinates (default ``"spatial"``).

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``counts``, ``gene_ids``, ``cell_ids``, ``obs``, ``coords``,
        ``is_sparse``, ``shape``, and ``layer``.
    """
    if not hasattr(adata, "obs"):
        raise TypeError("adata must be an AnnData or duck-typed object with an `.obs` attribute.")

    if layer is not None:
        layers = getattr(adata, "layers", None)
        if layers is None or layer not in layers:
            raise KeyError(f"Layer {layer!r} not found in adata.layers.")
        raw_mat = layers[layer]
    else:
        raw_mat = getattr(adata, "X", None)
        if raw_mat is None:
            raise ValueError("adata.X is missing or None; provide `layer=...` or populate `adata.X`.")

    # Transparently materialize backed AnnData datasets without densifying sparse storage
    if (
        not isinstance(raw_mat, np.ndarray)
        and not _is_sparse_like(raw_mat)
        and callable(getattr(raw_mat, "to_memory", None))
    ):
        raw_mat = raw_mat.to_memory()

    if not hasattr(raw_mat, "shape") or len(raw_mat.shape) != 2:
        raise ValueError(f"adata matrix must be 2-D, got shape {getattr(raw_mat, 'shape', None)!r}.")
    n_obs, n_vars = int(raw_mat.shape[0]), int(raw_mat.shape[1])

    is_sparse = _is_sparse_like(raw_mat)
    if is_sparse:
        counts = _sparse_to_genes_by_cells_csr(raw_mat, transpose=True)
    else:
        arr = np.asarray(raw_mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"adata matrix must be 2-D, got shape {arr.shape}.")
        counts = arr.T  # Zero-copy view when raw_mat is already float64 ndarray

    obs_dict = _extract_table_columns(getattr(adata, "obs", None), n_obs, obs_cols, table_name="adata.obs")
    cell_ids = _extract_axis_ids(adata, "obs_names", "obs", n_obs, "cell")
    gene_ids = _extract_axis_ids(adata, "var_names", "var", n_vars, "gene")
    coords = _extract_coords_from_obsm(adata, spatial_key, n_obs)

    return {
        "counts": counts,
        "gene_ids": gene_ids,
        "cell_ids": cell_ids,
        "obs": obs_dict,
        "coords": coords,
        "is_sparse": bool(is_sparse),
        "shape": (n_vars, n_obs),
        "layer": layer,
    }


def extract_mudata(
    mdata: Any,
    modalities: Sequence[str] | None = None,
    donor_col: str | None = None,
    layer_by_mod: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Extract and donor-align paired multi-omic modalities from MuData or duck-typed ``.mod`` dict.

    Aligns all selected modalities to their ordered intersection of shared donors
    (preserving the order of the first modality) without densifying sparse matrices.
    """
    if hasattr(mdata, "mod") and isinstance(getattr(mdata, "mod"), Mapping):
        mod_map: Mapping[str, Any] = mdata.mod
        top_obs = getattr(mdata, "obs", None)
        top_obs_names = getattr(mdata, "obs_names", None)
    elif isinstance(mdata, Mapping):
        mod_map = mdata
        top_obs = None
        top_obs_names = None
    else:
        raise TypeError("mdata must be a MuData object with `.mod` mapping or a dict of AnnData objects.")

    if len(mod_map) == 0:
        raise ValueError("mdata contains no modalities.")

    mod_names = tuple(str(m) for m in (mod_map.keys() if modalities is None else modalities))
    if len(mod_names) == 0:
        raise ValueError("modalities selection must be non-empty.")
    for m in mod_names:
        if m not in mod_map:
            raise KeyError(f"Modality {m!r} not found in mdata (available: {list(mod_map.keys())!r}).")

    layer_map = dict(layer_by_mod or {})

    # Optional global obs lookup by top-level obs_names when donor_col lives on mdata.obs
    top_obs_dict: dict[str, np.ndarray] = {}
    top_id_to_pos: dict[tuple[Any, ...], int] = {}
    if top_obs is not None:
        if top_obs_names is not None:
            t_ids = np.asarray(
                top_obs_names.to_numpy() if hasattr(top_obs_names, "to_numpy") else list(top_obs_names)
            )
            n_top = int(t_ids.shape[0])
        elif hasattr(top_obs, "__len__") and not isinstance(top_obs, Mapping):
            n_top = int(len(top_obs))
            t_ids = _extract_axis_ids(mdata, "obs_names", "obs", n_top, "obs")
        elif isinstance(top_obs, Mapping) and len(top_obs) > 0:
            first_v = np.asarray(next(iter(top_obs.values())))
            n_top = int(first_v.shape[0])
            t_ids = _extract_axis_ids(mdata, "obs_names", "obs", n_top, "obs")
        else:
            n_top = 0
            t_ids = np.array([], dtype=object)
        if n_top > 0:
            t_ids_val = identifier_values(t_ids, "mdata.obs_names")
            top_obs_dict = _extract_table_columns(top_obs, n_top, None, table_name="mdata.obs")
            top_id_to_pos = {id_key(x): i for i, x in enumerate(t_ids_val)}

    extracted_raw: dict[str, dict[str, Any]] = {}
    mod_donor_vals: dict[str, np.ndarray] = {}
    mod_donor_keys: dict[str, list[tuple[Any, ...]]] = {}
    mod_unique_sets: list[set[tuple[Any, ...]]] = []
    first_order: list[tuple[Any, ...]] = []
    key_to_repr: dict[tuple[Any, ...], Any] = {}

    for idx_m, m in enumerate(mod_names):
        ex = extract_anndata(mod_map[m], layer=layer_map.get(m, None), obs_cols=None, spatial_key=None)
        extracted_raw[m] = ex
        if donor_col is not None:
            if donor_col in ex["obs"]:
                d_vals = identifier_values(ex["obs"][donor_col], f"{m}.obs[{donor_col!r}]")
            elif donor_col in top_obs_dict and top_id_to_pos:
                top_d_vals = identifier_values(top_obs_dict[donor_col], f"mdata.obs[{donor_col!r}]")
                cell_vals = identifier_values(ex["cell_ids"], f"{m}.obs_names")
                mapped: list[Any] = []
                for cid in cell_vals:
                    pos = top_id_to_pos.get(id_key(cid))
                    if pos is None:
                        raise KeyError(
                            f"Observation {cid!r} in modality {m!r} not found in mdata.obs_names "
                            f"when resolving donor_col={donor_col!r}."
                        )
                    mapped.append(top_d_vals[pos])
                d_vals = np.asarray(mapped, dtype=object)
            else:
                raise KeyError(
                    f"donor_col={donor_col!r} not found in modality {m!r}.obs or mdata.obs."
                )
        else:
            d_vals = identifier_values(ex["cell_ids"], f"{m}.obs_names")

        d_keys = [id_key(x) for x in d_vals]
        mod_donor_vals[m] = d_vals
        mod_donor_keys[m] = d_keys

        seen_here: set[tuple[Any, ...]] = set()
        if idx_m == 0:
            for dk, dv in zip(d_keys, d_vals):
                if dk not in seen_here:
                    seen_here.add(dk)
                    first_order.append(dk)
                    key_to_repr[dk] = dv
        else:
            seen_here = set(d_keys)
        mod_unique_sets.append(seen_here)

    common_set = set.intersection(*mod_unique_sets) if mod_unique_sets else set()
    shared_keys = [dk for dk in first_order if dk in common_set]
    if len(shared_keys) == 0:
        raise ValueError(
            f"No shared donors found across modalities {list(mod_names)!r} (donor_col={donor_col!r})."
        )
    shared_donors = np.asarray([key_to_repr[dk] for dk in shared_keys], dtype=object)
    donor_rank = {dk: i for i, dk in enumerate(shared_keys)}

    aligned_mods: dict[str, dict[str, Any]] = {}
    is_donor_level: dict[str, bool] = {}

    for m in mod_names:
        ex = extracted_raw[m]
        d_vals = mod_donor_vals[m]
        d_keys = mod_donor_keys[m]
        keep_positions = [i for i, dk in enumerate(d_keys) if dk in donor_rank]
        # Order observations by shared_donors order (stable within each donor)
        keep_positions.sort(key=lambda i: donor_rank[d_keys[i]])
        col_idx = np.asarray(keep_positions, dtype=np.int64)
        aligned_donors = d_vals[col_idx]
        aligned_keys = [d_keys[i] for i in keep_positions]
        donor_level_m = (col_idx.size == len(shared_keys)) and (len(set(aligned_keys)) == len(shared_keys))
        is_donor_level[m] = bool(donor_level_m)

        aligned_counts = _subset_columns(ex["counts"], col_idx)
        aligned_obs = {k: v[col_idx] for k, v in ex["obs"].items()}
        aligned_mods[m] = {
            "counts": aligned_counts,
            "gene_ids": ex["gene_ids"],
            "cell_ids": ex["cell_ids"][col_idx],
            "obs": aligned_obs,
            "donor_ids": aligned_donors,
            "donor_codes": np.asarray([donor_rank[dk] for dk in aligned_keys], dtype=np.int64),
            "is_sparse": ex["is_sparse"],
            "is_donor_level": bool(donor_level_m),
            "shape": (int(ex["shape"][0]), int(col_idx.size)),
            "layer": ex["layer"],
        }

    # Build donor-level metadata aligned to shared_donors
    shared_obs: dict[str, np.ndarray] = {}
    if top_obs_dict:
        if donor_col is not None and donor_col in top_obs_dict:
            top_d_all = identifier_values(top_obs_dict[donor_col], f"mdata.obs[{donor_col!r}]")
            first_top_idx: dict[tuple[Any, ...], int] = {}
            for i, d_val in enumerate(top_d_all):
                dk = id_key(d_val)
                if dk not in first_top_idx:
                    first_top_idx[dk] = i
            if all(dk in first_top_idx for dk in shared_keys):
                t_idx = np.asarray([first_top_idx[dk] for dk in shared_keys], dtype=np.int64)
                shared_obs = {k: v[t_idx] for k, v in top_obs_dict.items()}
        elif top_id_to_pos and all(dk in top_id_to_pos for dk in shared_keys):
            t_idx = np.asarray([top_id_to_pos[dk] for dk in shared_keys], dtype=np.int64)
            shared_obs = {k: v[t_idx] for k, v in top_obs_dict.items()}

    if not shared_obs:
        first_m = aligned_mods[mod_names[0]]
        if first_m["is_donor_level"]:
            shared_obs = dict(first_m["obs"])
        else:
            # Take first observation per shared donor from first modality
            first_pos: list[int] = []
            seen_d: set[tuple[Any, ...]] = set()
            for i, d_val in enumerate(first_m["donor_ids"]):
                dk = id_key(d_val)
                if dk not in seen_d:
                    seen_d.add(dk)
                    first_pos.append(i)
            idx_fp = np.asarray(first_pos, dtype=np.int64)
            shared_obs = {k: v[idx_fp] for k, v in first_m["obs"].items()}

    return {
        "modalities": aligned_mods,
        "modality_names": mod_names,
        "shared_donors": shared_donors,
        "n_shared_donors": int(shared_donors.size),
        "donor_col": donor_col,
        "obs": shared_obs,
        "is_donor_level": is_donor_level,
    }


def _align_coords_to_cell_ids(
    coords: np.ndarray,
    elem_index: Any,
    cell_ids: np.ndarray,
) -> np.ndarray | None:
    if elem_index is None:
        return coords if coords.shape[0] == cell_ids.shape[0] else None
    idx_vals = (
        elem_index.to_numpy()
        if hasattr(elem_index, "to_numpy")
        else np.asarray(list(elem_index) if not isinstance(elem_index, np.ndarray) else elem_index)
    )
    if idx_vals.ndim != 1 or idx_vals.shape[0] != coords.shape[0]:
        return None
    pos_map = {id_key(v): i for i, v in enumerate(idx_vals)}
    order: list[int] = []
    for cid in cell_ids:
        p = pos_map.get(id_key(cid))
        if p is None:
            return None
        order.append(p)
    return coords[np.asarray(order, dtype=np.int64)]


def _extract_spatialdata_fallback_coords(
    sdata: Any,
    n_obs: int,
    cell_ids: np.ndarray,
) -> np.ndarray | None:
    """Fallback coordinate lookup from duck-typed ``.shapes`` or ``.points`` elements."""
    for container_attr in ("shapes", "points"):
        container = getattr(sdata, container_attr, None)
        if not isinstance(container, Mapping) or len(container) == 0:
            continue
        for elem in container.values():
            elem_index = getattr(elem, "index", None)
            if isinstance(elem, Mapping) and "index" in elem:
                elem_index = elem["index"]
            if hasattr(elem, "coords"):
                arr = np.asarray(elem.coords, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] >= 2:
                    aligned = _align_coords_to_cell_ids(arr, elem_index, cell_ids)
                    if aligned is not None:
                        return aligned
            if isinstance(elem, Mapping) and "x" in elem and "y" in elem:
                cols = [np.asarray(elem["x"], dtype=np.float64), np.asarray(elem["y"], dtype=np.float64)]
                if "z" in elem:
                    cols.append(np.asarray(elem["z"], dtype=np.float64))
                if all(c.ndim == 1 and c.shape[0] == cols[0].shape[0] for c in cols):
                    aligned = _align_coords_to_cell_ids(np.column_stack(cols), elem_index, cell_ids)
                    if aligned is not None:
                        return aligned
            if hasattr(elem, "columns") and hasattr(elem, "__getitem__"):
                col_set = {str(c) for c in elem.columns}
                if {"x", "y"}.issubset(col_set):
                    axis_cols = ["x", "y", "z"] if "z" in col_set else ["x", "y"]
                    arrs = [
                        np.asarray(elem[c].to_numpy() if hasattr(elem[c], "to_numpy") else elem[c], dtype=np.float64)
                        for c in axis_cols
                    ]
                    if all(a.ndim == 1 and a.shape[0] == arrs[0].shape[0] for a in arrs):
                        aligned = _align_coords_to_cell_ids(np.column_stack(arrs), elem_index, cell_ids)
                        if aligned is not None:
                            return aligned
    return None


def extract_spatialdata(
    sdata: Any,
    table_key: str | None = None,
    spatial_key: str = "spatial",
    *,
    layer: str | None = None,
    obs_cols: Sequence[str] | None = None,
    require_coords: bool = True,
) -> dict[str, Any]:
    """Extract canonical ``(G, N)`` counts and 2D/3D coordinates from SpatialData or duck-typed equivalents.

    Supports ``sdata.tables[table_key]`` (SpatialData >= 0.1) and legacy ``sdata.table``.
    Never densifies sparse count matrices.
    """
    resolved_key: str
    tbl: Any

    tables = getattr(sdata, "tables", None)
    if isinstance(tables, Mapping) and len(tables) > 0:
        if table_key is not None:
            if table_key not in tables:
                raise KeyError(
                    f"table_key={table_key!r} not found in sdata.tables (available: {list(tables.keys())!r})."
                )
            resolved_key = str(table_key)
        elif "table" in tables:
            resolved_key = "table"
        else:
            resolved_key = str(next(iter(tables.keys())))
        tbl = tables[resolved_key]
    elif hasattr(sdata, "table") and getattr(sdata, "table") is not None:
        if table_key is not None and table_key != "table":
            raise KeyError(f"table_key={table_key!r} requested, but sdata only exposes `.table`.")
        resolved_key = "table"
        tbl = sdata.table
    else:
        raise TypeError(
            "sdata must be a SpatialData or duck-typed object with a non-empty `.tables` mapping or `.table`."
        )

    ex = extract_anndata(tbl, layer=layer, obs_cols=obs_cols, spatial_key=spatial_key)
    coords = ex["coords"]
    if coords is None:
        coords = _extract_spatialdata_fallback_coords(sdata, ex["shape"][1], ex["cell_ids"])
    if coords is None:
        if require_coords:
            raise ValueError(
                f"Could not locate spatial coordinates under obsm[{spatial_key!r}] or sdata.shapes/points."
            )
    else:
        if coords.shape[1] not in (2, 3):
            raise ValueError(
                f"Spatial coordinates must be 2D or 3D (shape (N, 2) or (N, 3)), got {coords.shape}."
            )
        if not np.all(np.isfinite(coords)):
            raise ValueError("Spatial coordinates must contain only finite floating-point values.")

    return {
        "counts": ex["counts"],
        "coords": coords,
        "gene_ids": ex["gene_ids"],
        "cell_ids": ex["cell_ids"],
        "obs": ex["obs"],
        "table_key": resolved_key,
        "is_sparse": ex["is_sparse"],
        "is_3d": bool(coords is not None and coords.shape[1] == 3),
        "shape": ex["shape"],
        "layer": ex["layer"],
    }


# ---------------------------------------------------------------------------
# Bioconductor SingleCellExperiment / SummarizedExperiment Interchange
# ---------------------------------------------------------------------------


def _encode_assay_zero_copy(mat: Any) -> Any:
    if _is_sparse_like(mat):
        fmt = getattr(mat, "format", None)
        if fmt in ("csr", "csc") and hasattr(mat, "data") and hasattr(mat, "indices") and hasattr(mat, "indptr"):
            return {
                "format": str(fmt),
                "shape": (int(mat.shape[0]), int(mat.shape[1])),
                "data": mat.data,
                "indices": mat.indices,
                "indptr": mat.indptr,
                "dtype": str(np.asarray(mat.data).dtype),
            }
        csr = _sparse_to_genes_by_cells_csr(mat, transpose=False)
        return {
            "format": "csr",
            "shape": (int(csr.shape[0]), int(csr.shape[1])),
            "data": csr.data,
            "indices": csr.indices,
            "indptr": csr.indptr,
            "dtype": str(np.asarray(csr.data).dtype),
        }
    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"Assay matrix must be 2-D, got shape {arr.shape}.")
    return arr


def _decode_assay_zero_copy(raw: Any) -> tuple[Any, bool]:
    if isinstance(raw, Mapping):
        is_r_dgc_keys = ("x" in raw or "i" in raw or "p" in raw or "Dim" in raw) and "data" not in raw
        if "format" in raw and raw["format"] is not None:
            fmt = str(raw["format"]).lower()
        else:
            fmt = "csc" if is_r_dgc_keys else "csr"
        # Support both Python {data, indices, indptr, shape} and R dgCMatrix {x, i, p, Dim}
        data = raw["data"] if "data" in raw else raw.get("x")
        indices = raw["indices"] if "indices" in raw else raw.get("i")
        indptr = raw["indptr"] if "indptr" in raw else raw.get("p")
        shape_raw = raw["shape"] if "shape" in raw else raw.get("Dim")
        if data is None or indices is None or indptr is None or shape_raw is None:
            raise ValueError(
                "Sparse assay dict must contain (data/x, indices/i, indptr/p, shape/Dim)."
            )
        shape = (int(shape_raw[0]), int(shape_raw[1]))
        if fmt == "csr":
            data_a, idx_a, ptr_a = _validate_compressed_buffers(data, indices, indptr, shape[0], shape[1])
            return _SimpleCSR(data_a, idx_a, ptr_a, shape), True
        if fmt in ("csc", "dgcmatrix"):
            data_a, idx_a, ptr_a = _validate_compressed_buffers(data, indices, indptr, shape[1], shape[0])
            return _SimpleCSC(data_a, idx_a, ptr_a, shape).tocsr(), True
        raise ValueError(f"Unsupported sparse assay format {fmt!r}.")

    if _is_sparse_like(raw):
        return _sparse_to_genes_by_cells_csr(raw, transpose=False), True

    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"Dense assay matrix must be 2-D, got shape {arr.shape}.")
    return arr, False


def to_singlecell_experiment_dict(
    counts: Any,
    *,
    gene_ids: Sequence[Any] | np.ndarray | None = None,
    cell_ids: Sequence[Any] | np.ndarray | None = None,
    col_data: Mapping[str, Any] | None = None,
    row_data: Mapping[str, Any] | None = None,
    reduced_dims: Mapping[str, Any] | None = None,
    assay_name: str = "counts",
    extra_assays: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a lossless zero-copy interchange dict compatible with Bioconductor SCE / SE objects.

    Accepts canonical ``(G, N)`` sparse/dense matrices, ``extract_anndata`` / ``extract_spatialdata``
    output dicts, or AnnData-like objects directly. Underlying dense and sparse buffers are
    referenced without copying or densification.
    """
    inferred_obs: dict[str, np.ndarray] = {}
    inferred_rdims: dict[str, np.ndarray] = {}

    if isinstance(counts, Mapping) and "counts" in counts:
        mat = counts["counts"]
        if gene_ids is None:
            gene_ids = counts.get("gene_ids")
        if cell_ids is None:
            cell_ids = counts.get("cell_ids")
        if col_data is None and isinstance(counts.get("obs"), Mapping):
            inferred_obs = dict(counts["obs"])
        if counts.get("coords") is not None:
            inferred_rdims["spatial"] = np.asarray(counts["coords"], dtype=np.float64)
    elif _is_anndata_like(counts):
        ex = extract_anndata(counts)
        mat = ex["counts"]
        if gene_ids is None:
            gene_ids = ex["gene_ids"]
        if cell_ids is None:
            cell_ids = ex["cell_ids"]
        if col_data is None:
            inferred_obs = ex["obs"]
        if ex["coords"] is not None:
            inferred_rdims["spatial"] = ex["coords"]
    else:
        mat = counts

    primary_enc = _encode_assay_zero_copy(mat)
    if isinstance(primary_enc, Mapping):
        G, N = primary_enc["shape"]
        is_sparse = True
    else:
        G, N = int(primary_enc.shape[0]), int(primary_enc.shape[1])
        is_sparse = False

    assays: dict[str, Any] = {str(assay_name): primary_enc}
    if extra_assays:
        for k, v in extra_assays.items():
            enc = _encode_assay_zero_copy(v)
            eshape = enc["shape"] if isinstance(enc, Mapping) else (int(enc.shape[0]), int(enc.shape[1]))
            if eshape != (G, N):
                raise ValueError(f"extra_assays[{k!r}] shape {eshape} must match primary shape {(G, N)}.")
            assays[str(k)] = enc

    row_names = (
        np.asarray(gene_ids)
        if gene_ids is not None
        else np.array([f"gene_{i}" for i in range(G)], dtype=object)
    )
    col_names = (
        np.asarray(cell_ids)
        if cell_ids is not None
        else np.array([f"cell_{i}" for i in range(N)], dtype=object)
    )
    if row_names.ndim != 1 or row_names.shape[0] != G:
        raise ValueError(f"gene_ids length ({row_names.shape}) must match G={G}.")
    if col_names.ndim != 1 or col_names.shape[0] != N:
        raise ValueError(f"cell_ids length ({col_names.shape}) must match N={N}.")

    col_data_out = _extract_table_columns(
        col_data if col_data is not None else inferred_obs, N, None, table_name="col_data"
    )
    row_data_out = _extract_table_columns(row_data, G, None, table_name="row_data")

    rdims_out: dict[str, np.ndarray] = dict(inferred_rdims)
    if reduced_dims is not None:
        for k, v in reduced_dims.items():
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != N:
                raise ValueError(f"reduced_dims[{k!r}] must have shape (N={N}, D), got {arr.shape}.")
            rdims_out[str(k)] = arr

    return {
        "schema": "quickmaffs.SingleCellExperiment.v1",
        "shape": (G, N),
        "assay_name": str(assay_name),
        "assays": assays,
        "row_names": row_names,
        "col_names": col_names,
        "col_data": col_data_out,
        "row_data": row_data_out,
        "reduced_dims": rdims_out,
        "is_sparse": is_sparse,
        "metadata": dict(metadata or {}),
    }


def from_summarized_experiment_dict(
    se_dict: Mapping[str, Any],
    *,
    assay_name: str | None = None,
    spatial_key: str = "spatial",
) -> dict[str, Any]:
    """Reconstruct canonical QuickMAFFS adapter dict losslessly from an SE / SCE interchange dict.

    Supports both Python ``to_singlecell_experiment_dict`` output and R Bioconductor
    ``SummarizedExperiment`` / ``SingleCellExperiment`` interchange dicts (including ``colData``,
    ``rowData``, ``rownames``, ``colnames``, ``reducedDims``, and R ``dgCMatrix`` CSC slot dicts).
    """
    if not isinstance(se_dict, Mapping):
        raise TypeError(f"se_dict must be a Mapping, got {type(se_dict).__name__}.")

    assays = se_dict.get("assays")
    selected_name: str
    if isinstance(assays, Mapping) and len(assays) > 0:
        if assay_name is not None:
            if assay_name not in assays:
                raise KeyError(
                    f"assay_name={assay_name!r} not found in se_dict['assays'] "
                    f"(available: {list(assays.keys())!r})."
                )
            selected_name = str(assay_name)
        else:
            default_name = se_dict.get("assay_name")
            if default_name is not None and default_name in assays:
                selected_name = str(default_name)
            elif "counts" in assays:
                selected_name = "counts"
            else:
                selected_name = str(next(iter(assays.keys())))
        raw_assay = assays[selected_name]
    elif "counts" in se_dict:
        selected_name = str(assay_name or se_dict.get("assay_name") or "counts")
        raw_assay = se_dict["counts"]
    elif "assay" in se_dict:
        selected_name = str(assay_name or se_dict.get("assay_name") or "assay")
        raw_assay = se_dict["assay"]
    else:
        raise ValueError("se_dict must provide 'assays', 'counts', or 'assay'.")

    counts, is_sparse = _decode_assay_zero_copy(raw_assay)
    G, N = int(counts.shape[0]), int(counts.shape[1])

    raw_row_names = se_dict.get("row_names", se_dict.get("rownames", se_dict.get("gene_ids")))
    raw_col_names = se_dict.get("col_names", se_dict.get("colnames", se_dict.get("cell_ids")))
    gene_ids = (
        np.asarray(raw_row_names)
        if raw_row_names is not None
        else np.array([f"gene_{i}" for i in range(G)], dtype=object)
    )
    cell_ids = (
        np.asarray(raw_col_names)
        if raw_col_names is not None
        else np.array([f"cell_{i}" for i in range(N)], dtype=object)
    )
    if gene_ids.ndim != 1 or gene_ids.shape[0] != G:
        raise ValueError(f"row_names length ({gene_ids.shape}) must match G={G}.")
    if cell_ids.ndim != 1 or cell_ids.shape[0] != N:
        raise ValueError(f"col_names length ({cell_ids.shape}) must match N={N}.")

    raw_col_data = se_dict.get("col_data", se_dict.get("colData", se_dict.get("obs")))
    raw_row_data = se_dict.get("row_data", se_dict.get("rowData", se_dict.get("var")))
    col_data = _extract_table_columns(raw_col_data, N, None, table_name="col_data")
    row_data = _extract_table_columns(raw_row_data, G, None, table_name="row_data")

    raw_rdims = se_dict.get("reduced_dims", se_dict.get("reducedDims"))
    reduced_dims: dict[str, np.ndarray] = {}
    if isinstance(raw_rdims, Mapping):
        for k, v in raw_rdims.items():
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != N:
                raise ValueError(f"reduced_dims[{k!r}] must have shape (N={N}, D), got {arr.shape}.")
            reduced_dims[str(k)] = arr

    coords = reduced_dims.get(spatial_key)
    if coords is None and se_dict.get("coords") is not None:
        coords = np.asarray(se_dict["coords"], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[0] != N or coords.shape[1] < 2:
            raise ValueError(f"coords must have shape (N={N}, D>=2), got {coords.shape}.")

    return {
        "counts": counts,
        "gene_ids": gene_ids,
        "cell_ids": cell_ids,
        "obs": col_data,
        "row_data": row_data,
        "reduced_dims": reduced_dims,
        "coords": coords,
        "assay_name": selected_name,
        "is_sparse": bool(is_sparse),
        "shape": (G, N),
        "metadata": dict(se_dict.get("metadata") or {}),
    }


# ---------------------------------------------------------------------------
# High-Level Convenience Wrappers (Zero Densification on Sparse Inputs)
# ---------------------------------------------------------------------------


def run_de_anndata(
    adata: Any,
    formula: str,
    *,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float] | None = None,
    contrasts: Mapping[str, str | tuple[str, Any, Any] | Mapping[str, float]] | None = None,
    layer: str | None = None,
    reference_levels: Mapping[str, Any] | None = None,
    clusters: str | Sequence[Any] | np.ndarray | None = None,
    singlecell_mode: str = "auto",
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """Run differential expression directly on an AnnData (or duck-typed) object.

    Dense inputs delegate to ``quickmaffs.run_de`` (supporting single ``contrast=...``
    or single-pass multi-contrast ``contrasts={name: spec, ...}``); sparse inputs
    delegate to ``quickmaffs.plugins.singlecell.fit_singlecell_cr2`` directly on CSR
    buffers without ever densifying the count matrix.
    """
    spec = parse_formula(formula)
    needed_obs_cols: list[str] = list(spec.variables)
    if spec.cluster_var is not None and spec.cluster_var not in needed_obs_cols:
        needed_obs_cols.append(spec.cluster_var)
    if isinstance(clusters, str) and clusters not in needed_obs_cols:
        needed_obs_cols.append(clusters)

    ex = extract_anndata(adata, layer=layer, obs_cols=needed_obs_cols, spatial_key=None)
    cl_arr: np.ndarray | None
    if isinstance(clusters, str):
        if clusters not in ex["obs"]:
            raise KeyError(f"Cluster column {clusters!r} not found in adata.obs.")
        cl_arr = ex["obs"][clusters]
    elif clusters is not None:
        cl_arr = clusters if isinstance(clusters, np.ndarray) else list(clusters)
    else:
        cl_arr = None

    des = design_from_formula(
        formula,
        adata.obs,
        contrast=contrast,
        contrasts=contrasts,
        reference_levels=reference_levels,
        _snap_clusters=cl_arr,
    )
    X = des["X"]
    c_vec = des["contrast_vector"]
    c_map = des["contrasts"]
    if c_vec is None and c_map is None:
        raise ValueError(
            "A contrast must be specified via `contrast=...` (column name, tuple (var, a, b), "
            "or weight dict) or `contrasts={name: spec, ...}`."
        )

    if cl_arr is None:
        cl_arr = des["clusters"]

    counts = ex["counts"]
    sc_mode_l = str(singlecell_mode).strip().lower()
    if not isinstance(fdr_method, str) or fdr_method not in ("bh", "ihw", "np_lfdr"):
        raise ValueError(f"fdr_method must be 'bh', 'ihw', or 'np_lfdr', got {fdr_method!r}.")
    if not isinstance(ortho_multi, str) or ortho_multi not in ("off", "auto", "on"):
        raise ValueError(f"ortho_multi must be 'off', 'auto', or 'on', got {ortho_multi!r}.")
    if fdr_method == "ihw" and ortho_multi == "on":
        raise ValueError(
            "ortho_multi='on' cannot be combined with fdr_method='ihw'; "
            "use fdr_method='np_lfdr' or fdr_method='bh'."
        )
    if c_map is not None:
        if sc_mode_l == "manifold" or ex["is_sparse"]:
            raise ValueError(
                "Multi-contrast `contrasts=...` in run_de_anndata is currently supported for "
                "dense count matrices (bulk/pseudobulk); for sparse single-cell or manifold "
                "mode, pass a single `contrast=...`."
            )
        res = run_de(
            counts,
            X,
            contrasts=c_map,
            clusters=cl_arr,
            col_names=des["column_names"],
            fdr_method=fdr_method,
            ortho_multi=ortho_multi,
            **kwargs,
        )
    elif sc_mode_l == "manifold":
        if fdr_method == "np_lfdr" or ortho_multi == "on":
            raise ValueError(
                "fdr_method='np_lfdr' / ortho_multi='on' in run_de_anndata is currently supported "
                "for dense bulk/pseudobulk count matrices, not singlecell_mode='manifold'."
            )
        from .plugins.manifold import run_manifold_de

        if cl_arr is None:
            raise ValueError(
                "singlecell_mode='manifold' requires donor/cluster IDs via `clusters=...` "
                "or `(1 | donor)` in formula."
            )
        call_kw = dict(kwargs)
        call_kw.setdefault("gene_ids", ex["gene_ids"])
        call_kw.setdefault("obs_ids", ex["cell_ids"])
        if layer is None:
            res = run_manifold_de(adata, X, c_vec, cl_arr, **call_kw)
        else:
            # Preserve requested layer without densifying; pass adata.obsm embedding if requested by basis key
            layer_mat = adata.layers[layer]
            if call_kw.get("embedding") is None and hasattr(adata, "obsm") and adata.obsm is not None:
                b_key = call_kw.get("basis", "within_donor_pca")
                if b_key == "auto" and "X_pca" in adata.obsm:
                    call_kw["embedding"] = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
                elif isinstance(b_key, str) and b_key not in ("within_donor_pca", "auto") and b_key in adata.obsm:
                    call_kw["embedding"] = np.asarray(adata.obsm[b_key], dtype=np.float64)
            res = run_manifold_de(layer_mat, X, c_vec, cl_arr, **call_kw)
    elif ex["is_sparse"]:
        if fdr_method == "np_lfdr" or ortho_multi == "on":
            raise ValueError(
                "fdr_method='np_lfdr' / ortho_multi='on' in run_de_anndata is currently supported "
                "for dense bulk/pseudobulk count matrices, not sparse single-cell CSR matrices."
            )
        from .plugins.singlecell import fit_singlecell_cr2

        n_obs = ex["shape"][1]
        if cl_arr is None:
            # Singleton clusters give exact HC2 per-observation inference on CSR without densifying
            cl_use = np.arange(n_obs, dtype=np.int64)
            mode_use = "cell_csr" if singlecell_mode == "auto" else singlecell_mode
        else:
            cl_use = cl_arr
            mode_use = singlecell_mode
        res = fit_singlecell_cr2(
            counts,
            X,
            c_vec,
            clusters=cl_use,
            mode=mode_use,
            **kwargs,
        )
    else:
        res = run_de(
            counts,
            X,
            c_vec,
            clusters=cl_arr,
            col_names=des["column_names"],
            fdr_method=fdr_method,
            ortho_multi=ortho_multi,
            **kwargs,
        )

    from ._identifiers import _raw_scalar_tuple, _unique_str_labels

    res = dict(res)
    res.setdefault("gene_ids", ex["gene_ids"])
    res.setdefault("cell_ids", ex["cell_ids"])
    res.setdefault("column_names", des["column_names"])
    _ad_gids_raw = _raw_scalar_tuple(ex["gene_ids"])
    _ad_gids_str = _unique_str_labels(_ad_gids_raw)
    _ad_cids_raw = _raw_scalar_tuple(ex["cell_ids"])
    _ad_cids_str = _unique_str_labels(_ad_cids_raw)
    if isinstance(res.get("_receipt_meta"), dict):
        res["_receipt_meta"] = dict(res["_receipt_meta"])
        _meta_x = res["_receipt_meta"].get("X")
        _n_fit = int(np.asarray(_meta_x).shape[0]) if _meta_x is not None else -1
        if isinstance(res.get("pseudobulk"), dict) and res["pseudobulk"].get("donor_ids") is not None:
            _pb_ids = res["pseudobulk"]["donor_ids"]
            if len(_pb_ids) == _n_fit:
                _pb_raw = _raw_scalar_tuple(_pb_ids)
                res["_receipt_meta"].setdefault("sample_ids", _unique_str_labels(_pb_raw))
                res["_receipt_meta"].setdefault("sample_ids_raw", _pb_raw)
        elif len(_ad_cids_raw) == _n_fit:
            res["_receipt_meta"].setdefault("sample_ids", _ad_cids_str)
            res["_receipt_meta"].setdefault("sample_ids_raw", _ad_cids_raw)
        res["_receipt_meta"].setdefault("gene_ids", _ad_gids_str)
        res["_receipt_meta"].setdefault("gene_ids_raw", _ad_gids_raw)
        res["_receipt_meta"].setdefault("layer", layer)
    if isinstance(res.get("contrasts"), dict):
        for _cname, _sub in res["contrasts"].items():
            if isinstance(_sub, dict) and isinstance(_sub.get("_receipt_meta"), dict):
                _sub["_receipt_meta"] = dict(_sub["_receipt_meta"])
                _meta_x = _sub["_receipt_meta"].get("X")
                _n_fit = int(np.asarray(_meta_x).shape[0]) if _meta_x is not None else -1
                if len(_ad_cids_raw) == _n_fit:
                    _sub["_receipt_meta"].setdefault("sample_ids", _ad_cids_str)
                    _sub["_receipt_meta"].setdefault("sample_ids_raw", _ad_cids_raw)
                _sub["_receipt_meta"].setdefault("gene_ids", _ad_gids_str)
                _sub["_receipt_meta"].setdefault("gene_ids_raw", _ad_gids_raw)
                _sub["_receipt_meta"].setdefault("layer", layer)
    return res


class _LabeledArrayTable:
    """Minimal zero-pandas 2-D table carrying explicit `.index` and `.columns` for alignment."""

    def __init__(self, arr: np.ndarray, index: Sequence[Any], columns: Sequence[Any]) -> None:
        self._arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        self.index = list(index)
        self.columns = list(columns)
        self.shape = self._arr.shape

    def to_numpy(self) -> np.ndarray:
        return self._arr


def _extract_aligned_cluster_vector(
    clusters: Any,
    sample_ids: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Extract a 1-D cluster vector without stringifying NaN/None or ignoring Series indices."""
    if np.ma.isMaskedArray(clusters):
        if bool(np.any(np.ma.getmaskarray(clusters))):
            raise ValueError("`clusters` contains masked/missing values.")
        raw_vals = np.ma.getdata(clusters)
        if np.asarray(raw_vals).ndim != 1 or len(raw_vals) != n_samples:
            raise ValueError(
                f"`clusters` must be 1-D with length N={n_samples}, got shape {np.asarray(raw_vals).shape}."
            )
        cl_arr = np.empty(n_samples, dtype=object)
        cl_arr[:] = [x.item() if isinstance(x, np.generic) else x for x in raw_vals]
        _validate_nonmissing_obs_array(cl_arr, "clusters")
        return cl_arr

    has_series_index = hasattr(clusters, "index") and hasattr(clusters, "to_numpy") and not isinstance(clusters, np.ndarray)
    if has_series_index:
        c_idx = [x.item() if isinstance(x, np.generic) else x for x in clusters.index]
        c_vals_raw = list(clusters.to_numpy(dtype=object))
        if len(c_vals_raw) != n_samples:
            raise ValueError(f"`clusters` length ({len(c_vals_raw)}) must match N={n_samples}.")
        c_keys = [id_key(x) for x in c_idx]
        if len(set(c_keys)) != n_samples:
            raise ValueError("`clusters` index contains duplicate sample IDs.")
        s_list = [x.item() if isinstance(x, np.generic) else x for x in sample_ids]
        s_keys = [id_key(x) for x in s_list]
        if set(c_keys) == set(s_keys):
            c_pos = {k: i for i, k in enumerate(c_keys)}
            ordered = [c_vals_raw[c_pos[k]] for k in s_keys]
        else:
            is_default_c = all(
                (not isinstance(v, (bool, np.bool_))) and isinstance(v, (int, np.integer)) and int(v) == i
                for i, v in enumerate(c_idx)
            )
            disjoint = len(set(c_keys).intersection(s_keys)) == 0
            s_non_int = all(
                not (isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)))
                for v in s_list
            )
            if not (is_default_c and disjoint and s_non_int):
                raise ValueError(
                    "`clusters` index does not match counts sample IDs; align cluster labels first."
                )
            ordered = c_vals_raw
        cl_arr = np.empty(n_samples, dtype=object)
        cl_arr[:] = [x.item() if isinstance(x, np.generic) else x for x in ordered]
        _validate_nonmissing_obs_array(cl_arr, "clusters")
        return cl_arr

    if isinstance(clusters, np.ndarray):
        if clusters.ndim != 1 or clusters.shape[0] != n_samples:
            raise ValueError(
                f"`clusters` must be 1-D with length N={n_samples}, got shape {clusters.shape}."
            )
        _validate_nonmissing_obs_array(clusters, "clusters")
        return clusters

    vals_list = list(clusters)
    if len(vals_list) != n_samples:
        raise ValueError(f"`clusters` length ({len(vals_list)}) must match N={n_samples}.")
    cl_arr = np.empty(n_samples, dtype=object)
    cl_arr[:] = [x.item() if isinstance(x, np.generic) else x for x in vals_list]
    _validate_nonmissing_obs_array(cl_arr, "clusters")
    return cl_arr


def run_de_dataframe(
    counts_df: Any,
    metadata: Any,
    formula: str,
    *,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float] | None = None,
    contrasts: Mapping[str, str | tuple[str, Any, Any] | Mapping[str, float]] | None = None,
    reference_levels: Mapping[str, Any] | None = None,
    cluster_col: str | None = None,
    clusters: str | Sequence[Any] | np.ndarray | None = None,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line bulk RNA-seq differential expression from a `(G, N)` counts table and metadata.

    Accepts a `pandas.DataFrame` or 2-D NumPy array `(genes x samples)` together with a
    `pandas.DataFrame` or column `dict` of sample metadata, aligns sample IDs automatically,
    supports single (`contrast=...`) or single-pass multi-contrast (`contrasts={...}`), and
    attaches both `summary_dict` (plain NumPy dict) and `summary` (`pandas.DataFrame` when
    pandas is installed) plus full `_receipt_meta` provenance for `generate_bulk_feature_receipt`.
    """
    if cluster_col is not None and clusters is not None:
        raise ValueError("Pass at most one of `cluster_col` or `clusters`.")

    has_df_labels = hasattr(counts_df, "columns") and hasattr(counts_df, "index")
    counts_input: Any = counts_df
    if has_df_labels:
        if feature_ids is not None:
            df_fids = [id_key(x) for x in identifier_values(counts_df.index, "counts_df.index")]
            ex_fids = [id_key(x) for x in identifier_values(feature_ids, "feature_ids")]
            if df_fids != ex_fids:
                raise ValueError(
                    "Explicit `feature_ids` conflicts with `counts_df.index`; omit `feature_ids` "
                    "or update `counts_df.index` before calling run_de_dataframe."
                )
        if sample_ids is not None:
            df_sids = [id_key(x) for x in identifier_values(counts_df.columns, "counts_df.columns")]
            ex_sids = [id_key(x) for x in identifier_values(sample_ids, "sample_ids")]
            if df_sids != ex_sids:
                raise ValueError(
                    "Explicit `sample_ids` conflicts with `counts_df.columns`; omit `sample_ids` "
                    "or update `counts_df.columns` before calling run_de_dataframe."
                )
    elif feature_ids is not None or sample_ids is not None:
        arr_raw = np.asarray(counts_df, dtype=np.float64)
        if arr_raw.ndim != 2:
            raise ValueError(f"counts_df must be 2-D (G, N), got shape {arr_raw.shape}.")
        G_raw, N_raw = arr_raw.shape
        f_lbl = list(feature_ids) if feature_ids is not None else list(range(G_raw))
        s_lbl = list(sample_ids) if sample_ids is not None else list(range(N_raw))
        if len(f_lbl) != G_raw:
            raise ValueError(f"`feature_ids` length ({len(f_lbl)}) must match G={G_raw}.")
        if len(s_lbl) != N_raw:
            raise ValueError(f"`sample_ids` length ({len(s_lbl)}) must match N={N_raw}.")
        counts_input = _LabeledArrayTable(arr_raw, index=f_lbl, columns=s_lbl)

    spec = parse_formula(formula)
    cl_pre: np.ndarray | None = None
    if cluster_col is not None or isinstance(clusters, str):
        cl_name = str(cluster_col if cluster_col is not None else clusters)
        if spec.cluster_var is not None and spec.cluster_var != cl_name:
            raise ValueError(
                f"Conflicting cluster specification: formula has `(1 | {spec.cluster_var})` "
                f"while argument requested {cl_name!r}."
            )
        cl_pre = _extract_aligned_metadata_column(counts_input, metadata, cl_name)
        _validate_nonmissing_obs_array(cl_pre, f"metadata[{cl_name!r}]")
    elif clusters is not None:
        if spec.cluster_var is not None:
            raise ValueError(
                f"Cluster IDs specified in both formula `(1 | {spec.cluster_var})` and `clusters=...`; pass only one."
            )

    inp = from_dataframe(
        counts_input,
        metadata,
        formula,
        contrast=contrast,
        contrasts=contrasts,
        reference_levels=reference_levels,
        _snap_clusters=cl_pre,
    )
    if inp["contrast"] is None and inp["contrasts"] is None:
        raise ValueError(
            "A contrast must be specified via `contrast=...` (column name, tuple (var, case, ref), "
            "or weight dict) or `contrasts={name: spec, ...}`."
        )

    cl_arr: np.ndarray | None
    if cl_pre is not None:
        cl_arr = cl_pre
    elif clusters is not None:
        cl_arr = _extract_aligned_cluster_vector(clusters, inp["sample_ids"], inp["counts"].shape[1])
        # Snap block-constant float64 covariates against explicit cluster vector as well
        if inp["X"].ndim == 2 and cl_arr is not None:
            for j_col in range(inp["X"].shape[1]):
                if inp["column_names"][j_col] != "Intercept":
                    inp["X"][:, j_col] = _snap_block_constant_noise(inp["X"][:, j_col], [cl_arr])
    else:
        cl_arr = inp["clusters"]
        if cl_arr is not None:
            _validate_nonmissing_obs_array(cl_arr, f"metadata[{spec.cluster_var!r}]")

    if inp["contrasts"] is not None:
        res = run_de(
            inp["counts"],
            inp["X"],
            contrasts=inp["contrasts"],
            clusters=cl_arr,
            col_names=inp["column_names"],
            fdr_method=fdr_method,
            ortho_multi=ortho_multi,
            **kwargs,
        )
    else:
        res = run_de(
            inp["counts"],
            inp["X"],
            inp["contrast"],
            clusters=cl_arr,
            col_names=inp["column_names"],
            fdr_method=fdr_method,
            ortho_multi=ortho_multi,
            **kwargs,
        )

    from ._identifiers import _raw_scalar_tuple, _unique_str_labels

    fids_use = inp["feature_ids"]
    sids_use = inp["sample_ids"]

    res = dict(res)
    res["feature_ids"] = fids_use
    res["gene_ids"] = fids_use
    res["sample_ids"] = sids_use
    res["column_names"] = inp["column_names"]

    _gids_raw = _raw_scalar_tuple(fids_use)
    _gids_str = _unique_str_labels(_gids_raw)
    _sids_raw = _raw_scalar_tuple(sids_use)
    _sids_str = _unique_str_labels(_sids_raw)

    if isinstance(res.get("_receipt_meta"), dict):
        res["_receipt_meta"] = dict(res["_receipt_meta"])
        res["_receipt_meta"].setdefault("gene_ids", _gids_str)
        res["_receipt_meta"].setdefault("gene_ids_raw", _gids_raw)
        res["_receipt_meta"].setdefault("sample_ids", _sids_str)
        res["_receipt_meta"].setdefault("sample_ids_raw", _sids_raw)
    if isinstance(res.get("contrasts"), dict):
        new_cmap = {}
        for _cname, _sub in res["contrasts"].items():
            if isinstance(_sub, dict) and isinstance(_sub.get("_receipt_meta"), dict):
                _sub_copy = dict(_sub)
                _sub_copy["_receipt_meta"] = dict(_sub["_receipt_meta"])
                _sub_copy["_receipt_meta"].setdefault("gene_ids", _gids_str)
                _sub_copy["_receipt_meta"].setdefault("gene_ids_raw", _gids_raw)
                _sub_copy["_receipt_meta"].setdefault("sample_ids", _sids_str)
                _sub_copy["_receipt_meta"].setdefault("sample_ids_raw", _sids_raw)
                new_cmap[_cname] = _sub_copy
            else:
                new_cmap[_cname] = _sub
        res["contrasts"] = new_cmap

    summary_dict = _result_to_columns_dict(res, feature_ids=fids_use)
    res["summary_dict"] = summary_dict
    res["summary"] = _maybe_to_pandas_df(summary_dict)
    return res


def run_spatial_anndata(
    adata_or_sdata: Any,
    *,
    mode: str = "gradient",
    layer: str | None = None,
    table_key: str | None = None,
    spatial_key: str = "spatial",
    donor_col: str | None = None,
    section_col: str | None = None,
    domain_col: str | None = None,
    gradient_col: str | None = None,
    covariate_cols: Sequence[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run spatial QuickMAFFS inference on an AnnData or SpatialData object without densifying sparse counts."""
    from .plugins.spatial import run_spatial_cr2, run_spatial_gradient_cr2

    explicit_coords = kwargs.pop("coords", None)
    if _is_spatialdata_like(adata_or_sdata):
        ex = extract_spatialdata(
            adata_or_sdata,
            table_key=table_key,
            spatial_key=spatial_key,
            layer=layer,
            require_coords=(explicit_coords is None),
        )
    else:
        ex = extract_anndata(adata_or_sdata, layer=layer, spatial_key=spatial_key)

    coords = explicit_coords if explicit_coords is not None else ex["coords"]
    if coords is None:
        raise ValueError(
            f"Spatial coordinates not found under spatial_key={spatial_key!r}; pass `coords=...` explicitly."
        )

    obs = ex["obs"]
    call_kwargs = dict(kwargs)

    if donor_col is not None and "donor_ids" not in call_kwargs:
        if donor_col not in obs:
            raise KeyError(f"donor_col={donor_col!r} not found in obs.")
        call_kwargs["donor_ids"] = obs[donor_col]
    if section_col is not None and "section_ids" not in call_kwargs:
        if section_col not in obs:
            raise KeyError(f"section_col={section_col!r} not found in obs.")
        call_kwargs["section_ids"] = obs[section_col]
    if domain_col is not None and "domain_labels" not in call_kwargs:
        if domain_col not in obs:
            raise KeyError(f"domain_col={domain_col!r} not found in obs.")
        call_kwargs["domain_labels"] = obs[domain_col]
    if gradient_col is not None and "gradient_values" not in call_kwargs:
        if gradient_col not in obs:
            raise KeyError(f"gradient_col={gradient_col!r} not found in obs.")
        call_kwargs["gradient_values"] = np.asarray(obs[gradient_col], dtype=np.float64)
    if covariate_cols is not None and "covariates" not in call_kwargs:
        cov_list = []
        for c in covariate_cols:
            if c not in obs:
                raise KeyError(f"covariate column {c!r} not found in obs.")
            cov_list.append(np.asarray(obs[c], dtype=np.float64))
        if cov_list:
            call_kwargs["covariates"] = np.column_stack(cov_list)

    call_kwargs.setdefault("gene_names", [str(g) for g in ex["gene_ids"]])

    if mode in ("gradient", "niche_gradient"):
        res = run_spatial_gradient_cr2(ex["counts"], coords, **call_kwargs)
    else:
        res = run_spatial_cr2(ex["counts"], coords, mode=mode, **call_kwargs)

    res = dict(res)
    res.setdefault("gene_ids", ex["gene_ids"])
    res.setdefault("cell_ids", ex["cell_ids"])
    return res


def run_crossmodal_mudata(
    mdata: Any,
    D: str | np.ndarray | Sequence[float],
    W: str | Sequence[str] | np.ndarray | None = None,
    *,
    modalities: Sequence[str] | None = None,
    donor_col: str | None = None,
    layer_by_mod: Mapping[str, str | None] | None = None,
    provenance: str | None = None,
    module_ids: Sequence[Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run donor-cross-fitted DML-CR2 directly on a paired MuData or duck-typed multi-omic mapping.

    Aligns shared donors across modalities and aggregates cell-level sparse modalities
    to donor-level means directly from CSR buffers without densifying ``(G, N_cells)``.
    """
    from .plugins.multiomic import run_crossmodal_dml_cr2

    ex = extract_mudata(
        mdata,
        modalities=modalities,
        donor_col=donor_col,
        layer_by_mod=layer_by_mod,
    )
    mod_names = ex["modality_names"]
    if len(mod_names) < 2:
        raise ValueError(f"run_crossmodal_mudata requires at least 2 modalities, got {list(mod_names)!r}.")

    shared_donors = ex["shared_donors"]
    n_donors = ex["n_shared_donors"]
    shared_obs = ex["obs"]

    if isinstance(D, str):
        if D not in shared_obs:
            raise KeyError(f"Treatment/exposure column D={D!r} not found in aligned donor obs.")
        D_arr = np.asarray(shared_obs[D], dtype=np.float64)
    else:
        D_arr = np.asarray(D, dtype=np.float64)

    W_arr: np.ndarray | None
    if W is None:
        W_arr = None
    elif isinstance(W, str):
        if W not in shared_obs:
            raise KeyError(f"Covariate column W={W!r} not found in aligned donor obs.")
        W_arr = np.asarray(shared_obs[W], dtype=np.float64).reshape(n_donors, 1)
    elif isinstance(W, (list, tuple)) and len(W) > 0 and all(isinstance(c, str) for c in W):
        cols_w = []
        for c in W:
            if c not in shared_obs:
                raise KeyError(f"Covariate column {c!r} not found in aligned donor obs.")
            cols_w.append(np.asarray(shared_obs[c], dtype=np.float64))
        W_arr = np.column_stack(cols_w)
    else:
        W_arr = np.asarray(W, dtype=np.float64)

    # Align rows (modules/features) across modalities by gene_ids so reordered rows never mispair
    mod_feat_maps: dict[str, dict[tuple[Any, ...], int]] = {}
    first_feat_keys: list[tuple[Any, ...]] = []
    first_feat_repr: dict[tuple[Any, ...], str] = {}
    for idx_m, m in enumerate(mod_names):
        g_vals = identifier_values(ex["modalities"][m]["gene_ids"], f"{m}.var_names")
        fmap: dict[tuple[Any, ...], int] = {}
        for r_idx, gv in enumerate(g_vals):
            gk = id_key(gv)
            if gk in fmap:
                raise ValueError(
                    f"Modality {m!r} contains duplicate feature/module identifier {gv!r}."
                )
            fmap[gk] = r_idx
            if idx_m == 0:
                first_feat_keys.append(gk)
                first_feat_repr[gk] = str(gv)
        mod_feat_maps[m] = fmap

    shared_feat_keys = [gk for gk in first_feat_keys if all(gk in mod_feat_maps[m] for m in mod_names)]
    if len(shared_feat_keys) == 0:
        raise ValueError(
            f"No shared feature/module IDs found across modalities {list(mod_names)!r}."
        )

    Y_modalities: dict[str, np.ndarray] = {}
    for m in mod_names:
        m_ex = ex["modalities"][m]
        mat = m_ex["counts"]
        if m_ex["is_donor_level"]:
            if m_ex["is_sparse"]:
                dense_m = _csr_donor_mean_dense(mat, m_ex["donor_codes"], n_donors)
            else:
                dense_m = np.asarray(mat, dtype=np.float64)
        else:
            dense_m = _csr_donor_mean_dense(mat, m_ex["donor_codes"], n_donors)
        row_order = np.asarray([mod_feat_maps[m][gk] for gk in shared_feat_keys], dtype=np.int64)
        Y_modalities[m] = np.ascontiguousarray(dense_m[row_order, :], dtype=np.float64)

    resolved_mod_ids = module_ids
    if resolved_mod_ids is None:
        resolved_mod_ids = [first_feat_repr[gk] for gk in shared_feat_keys]

    res = run_crossmodal_dml_cr2(
        Y_modalities,
        D_arr,
        W_arr,
        provenance=provenance,
        donor_ids=shared_donors,
        module_ids=resolved_mod_ids,
        **kwargs,
    )
    res = dict(res)
    res.setdefault("shared_donors", shared_donors)
    res.setdefault("modality_names", mod_names)
    return res


# ---------------------------------------------------------------------------
# QuickMAFFS v5 1-Line Drop-In Wrappers (Zero SciPy, Duck-Typed DataFrame/Dict)
# ---------------------------------------------------------------------------


_UCSC_PEAK_RE = re.compile(r"^([^:\s]+)[:\-](\d+)[-:](\d+)$")


def _maybe_to_pandas_df(col_dict: Mapping[str, np.ndarray]) -> Any:
    """Return a pandas.DataFrame if pandas is importable, otherwise dict[str, ndarray]."""
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError:
        return {str(k): np.asarray(v) for k, v in col_dict.items()}
    return pd.DataFrame({str(k): np.asarray(v) for k, v in col_dict.items()})


def _table_len_and_index(
    table: Any,
    *,
    probe_cols: Sequence[str] = (),
    table_name: str = "table",
) -> tuple[int, np.ndarray | None]:
    """Infer row count and optional 1-D index from a DataFrame, dict, or structured array."""
    if table is None:
        raise ValueError(f"{table_name} must not be None.")

    if isinstance(table, Mapping):
        if len(table) == 0:
            raise ValueError(f"{table_name} mapping is empty.")
        for c in probe_cols:
            if c in table:
                arr = np.asarray(table[c])
                if arr.ndim != 1:
                    raise ValueError(f"{table_name}[{c!r}] must be 1-D, got shape {arr.shape}.")
                return int(arr.shape[0]), None
        first_k = next(iter(table.keys()))
        arr = np.asarray(table[first_k])
        if arr.ndim != 1:
            raise ValueError(f"{table_name}[{first_k!r}] must be 1-D, got shape {arr.shape}.")
        return int(arr.shape[0]), None

    if isinstance(table, np.ndarray) and table.dtype.names is not None:
        if table.ndim != 1:
            raise ValueError(f"Structured array {table_name} must be 1-D, got shape {table.shape}.")
        return int(table.shape[0]), None

    if hasattr(table, "columns") and hasattr(table, "__getitem__"):
        n_rows = int(len(table))
        idx_arr: np.ndarray | None = None
        if hasattr(table, "index"):
            raw_idx = table.index
            idx_vals = raw_idx.to_numpy() if hasattr(raw_idx, "to_numpy") else np.asarray(list(raw_idx))
            idx_arr = np.asarray(idx_vals)
            if idx_arr.ndim != 1 or idx_arr.shape[0] != n_rows:
                idx_arr = None
        return n_rows, idx_arr

    raise TypeError(
        f"Unsupported {table_name} type {type(table).__name__}; "
        "expected a DataFrame, dict[str, Sequence], or structured numpy array."
    )


def _is_default_int_range(vals: np.ndarray) -> bool:
    if vals.ndim != 1:
        return False
    n = int(vals.shape[0])
    for i, raw in enumerate(vals.tolist()):
        v = raw.item() if isinstance(raw, np.generic) else raw
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) != i:
            return False
    return True


def _extract_feature_sample_matrix(
    table: Any,
    *,
    n_samples: int,
    sample_index: np.ndarray | None = None,
    orientation: str = "auto",
    name: str = "matrix",
    allow_positional: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract a contiguous float64 ``(G, N)`` matrix, feature IDs, sample IDs, and metadata alignment.

    Accepts ``pandas.DataFrame`` (features x samples or samples x features),
    ``dict[str, Sequence]`` (keys as feature names with length-N rows, or sample names),
    or 2-D ``np.ndarray``. When both matrix labels and ``sample_index`` are present,
    returns ``meta_row_perm`` to reorder sample metadata to match matrix column order.
    If both sides carry sample labels whose label sets do not match (including a default
    ``0..N-1`` ``RangeIndex`` paired against contradictory ``1..N`` or explicit sample IDs),
    raises ``ValueError`` unless ``allow_positional=True`` is passed explicitly.
    """
    if orientation not in ("auto", "features_by_samples", "samples_by_features"):
        raise ValueError(
            f"orientation must be 'auto', 'features_by_samples', or 'samples_by_features', got {orientation!r}."
        )

    meta_keys: list[tuple[Any, ...]] | None = None
    meta_pos: dict[tuple[Any, ...], int] | None = None
    if sample_index is not None:
        s_vals = identifier_values(sample_index, "metadata.index")
        meta_keys = [id_key(v) for v in s_vals]
        if len(set(meta_keys)) != len(meta_keys):
            raise ValueError("Sample metadata index contains duplicate sample IDs.")
        meta_pos = {k: i for i, k in enumerate(meta_keys)}

    # 1. DataFrame-like container
    if hasattr(table, "columns") and hasattr(table, "index") and not isinstance(table, Mapping):
        if hasattr(table, "to_numpy"):
            try:
                raw_vals = table.to_numpy(dtype=np.float64, na_value=np.nan)
            except TypeError:
                raw_vals = table.to_numpy()
        else:
            raw_vals = np.asarray(table)
        arr = np.asarray(raw_vals, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D, got shape {arr.shape}.")
        n_rows, n_cols = arr.shape
        row_ids = np.asarray(
            table.index.to_numpy() if hasattr(table.index, "to_numpy") else list(table.index)
        )
        col_ids = np.asarray(
            table.columns.to_numpy() if hasattr(table.columns, "to_numpy") else list(table.columns)
        )
        row_keys = [id_key(v) for v in identifier_values(row_ids, f"{name}.index")]
        col_keys = [id_key(v) for v in identifier_values(col_ids, f"{name}.columns")]

        def _match_axis(axis_keys: list[tuple[Any, ...]]) -> np.ndarray | None:
            if meta_pos is None or meta_keys is None:
                return None
            if len(axis_keys) == len(meta_keys) and len(set(axis_keys)) == len(axis_keys):
                if set(axis_keys) == set(meta_keys):
                    return np.asarray([meta_pos[k] for k in axis_keys], dtype=np.int64)
            return None

        col_perm = _match_axis(col_keys)
        row_perm = _match_axis(row_keys)

        if orientation == "features_by_samples":
            use_transpose = False
            meta_perm = col_perm
        elif orientation == "samples_by_features":
            use_transpose = True
            meta_perm = row_perm
        else:
            if col_perm is not None:
                use_transpose = False
                meta_perm = col_perm
            elif row_perm is not None:
                use_transpose = True
                meta_perm = row_perm
            elif n_cols == n_samples:
                use_transpose = False
                meta_perm = None
            elif n_rows == n_samples:
                use_transpose = True
                meta_perm = None
            else:
                raise ValueError(
                    f"{name} shape {arr.shape} does not match sample count N={n_samples}."
                )

        if use_transpose:
            mat = np.ascontiguousarray(arr.T, dtype=np.float64)
            feat_ids = col_ids
            samp_ids = row_ids
            samp_keys = row_keys
        else:
            mat = np.ascontiguousarray(arr, dtype=np.float64)
            feat_ids = row_ids
            samp_ids = col_ids
            samp_keys = col_keys

        if mat.shape[1] != n_samples:
            raise ValueError(
                f"{name} aligned sample count ({mat.shape[1]}) does not match metadata rows ({n_samples})."
            )
        if len(set(samp_keys)) != n_samples:
            raise ValueError(f"{name} contains duplicate sample identifiers.")
        if meta_pos is not None and meta_perm is None and sample_index is not None:
            if not allow_positional:
                raise ValueError(
                    f"Sample IDs in {name} do not match metadata.index; align sample labels "
                    f"(for example via `.set_index(...)`) or pass `allow_positional=True` "
                    f"to force positional alignment."
                )
        return mat, feat_ids, samp_ids, meta_perm

    # 2. Mapping (dict[str, Sequence])
    if isinstance(table, Mapping):
        if len(table) == 0:
            raise ValueError(f"{name} mapping is empty.")
        keys = list(table.keys())
        key_arr = np.asarray(keys, dtype=object)
        vals = [np.asarray(table[k], dtype=np.float64).reshape(-1) for k in keys]
        v_len = int(vals[0].shape[0])
        if any(int(v.shape[0]) != v_len for v in vals):
            raise ValueError(f"All entries in {name} dict must have equal 1-D length.")

        key_id_keys = [id_key(v) for v in identifier_values(key_arr, f"{name}.keys()")]
        keys_match_meta = (
            meta_pos is not None
            and meta_keys is not None
            and len(key_id_keys) == len(meta_keys)
            and len(set(key_id_keys)) == len(key_id_keys)
            and set(key_id_keys) == set(meta_keys)
        )

        if orientation == "samples_by_features" or (
            orientation == "auto" and (keys_match_meta or (v_len != n_samples and len(keys) == n_samples))
        ):
            # Keys are sample IDs, values are per-sample feature vectors
            if len(keys) != n_samples:
                raise ValueError(
                    f"{name} sample key count ({len(keys)}) does not match metadata rows ({n_samples})."
                )
            if meta_pos is not None and not keys_match_meta and sample_index is not None:
                if not allow_positional:
                    raise ValueError(
                        f"Sample IDs in {name} dict keys do not match metadata.index; "
                        "align sample labels before calling or pass `allow_positional=True`."
                    )
            mat = np.ascontiguousarray(np.column_stack(vals), dtype=np.float64)
            feat_ids = np.array([f"feature_{g}" for g in range(mat.shape[0])], dtype=object)
            samp_ids = key_arr
            meta_perm = (
                np.asarray([meta_pos[k] for k in key_id_keys], dtype=np.int64)
                if (keys_match_meta and meta_pos is not None)
                else None
            )
            return mat, feat_ids, samp_ids, meta_perm

        # Default: keys are feature names, each value has length N_samples
        if v_len != n_samples:
            raise ValueError(
                f"{name} dict entries have length {v_len}, expected N={n_samples} samples."
            )
        mat = np.ascontiguousarray(np.vstack(vals), dtype=np.float64)
        feat_ids = np.empty(len(keys), dtype=object)
        feat_ids[:] = keys
        samp_ids = (
            sample_index.copy()
            if sample_index is not None
            else np.array([f"sample_{i}" for i in range(n_samples)], dtype=object)
        )
        return mat, feat_ids, samp_ids, None

    # 3. Dense numpy ndarray / sequence
    arr = np.asarray(table, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != n_samples:
            raise ValueError(f"1-D {name} length ({arr.shape[0]}) must match N={n_samples}.")
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {arr.shape}.")

    if orientation == "samples_by_features" or (
        orientation == "auto" and arr.shape[1] != n_samples and arr.shape[0] == n_samples
    ):
        arr = arr.T
    if arr.shape[1] != n_samples:
        raise ValueError(f"{name} shape {arr.shape} does not match sample count N={n_samples}.")

    mat = np.ascontiguousarray(arr, dtype=np.float64)
    feat_ids = np.array([f"feature_{g}" for g in range(mat.shape[0])], dtype=object)
    samp_ids = (
        sample_index.copy()
        if sample_index is not None
        else np.array([f"sample_{i}" for i in range(n_samples)], dtype=object)
    )
    return mat, feat_ids, samp_ids, None


def _extract_covariates_matrix(
    table_dict: Mapping[str, np.ndarray],
    covariate_cols: str | Sequence[str] | None,
    n_rows: int,
    *,
    table_name: str = "metadata",
) -> np.ndarray | None:
    """Extract numeric or categorical covariates into a ``(N, q)`` float64 matrix without SciPy."""
    if covariate_cols is None:
        return None
    cols = [covariate_cols] if isinstance(covariate_cols, str) else [str(c) for c in covariate_cols]
    if len(cols) == 0:
        return None

    missing = [c for c in cols if c not in table_dict]
    if missing:
        raise KeyError(
            f"Covariate column(s) {missing!r} not found in {table_name} "
            f"(available: {sorted(table_dict.keys())!r})."
        )

    all_numeric = True
    num_cols: list[np.ndarray] = []
    for c in cols:
        arr = np.asarray(table_dict[c])
        if arr.ndim != 1 or arr.shape[0] != n_rows:
            raise ValueError(f"{table_name}[{c!r}] must have length {n_rows}, got {arr.shape}.")
        if arr.dtype.kind in ("i", "u", "f", "b"):
            num_cols.append(arr.astype(np.float64, copy=False))
        else:
            all_numeric = False
            break

    if all_numeric:
        Z = np.ascontiguousarray(np.column_stack(num_cols), dtype=np.float64)
        if not np.all(np.isfinite(Z)):
            raise ValueError(f"Covariate columns {cols!r} in {table_name} contain non-finite values.")
        return Z

    # Categorical or mixed covariates: encode cleanly via QuickMAFFS's zero-SciPy Wilkinson formula builder
    rhs = " + ".join(f"`{c}`" for c in cols)
    des = design_from_formula(f"~ {rhs}", {c: table_dict[c] for c in cols})
    X_cov = np.asarray(des["X"], dtype=np.float64)
    if X_cov.shape[1] <= 1:
        return None
    return np.ascontiguousarray(X_cov[:, 1:], dtype=np.float64)


def _decode_h5_1d(arr: np.ndarray) -> np.ndarray:
    """Decode HDF5 byte-string or object-bytes 1-D arrays into clean unicode/numeric arrays."""
    if arr.dtype.kind == "S":
        return np.char.decode(arr, "utf-8", errors="replace")
    if arr.dtype == object and arr.size > 0:
        out = np.empty(arr.shape, dtype=object)
        for i, v in enumerate(arr.tolist()):
            out[i] = v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else v
        if all(isinstance(x, str) for x in out.tolist()):
            return np.asarray(out.tolist(), dtype=str)
        return out
    return arr


def _validate_nonmissing_obs_array(arr: Any, name: str) -> None:
    """Reject missing (None/NaN/NaT/masked), non-finite, complex, or empty/whitespace string values."""
    if np.ma.is_masked(arr):
        raise ValueError(f"Column {name!r} contains missing/masked values.")
    a = np.asarray(arr)
    if a.ndim != 1:
        raise ValueError(f"Column {name!r} must be 1-D, got shape {a.shape}.")
    kind = a.dtype.kind
    if kind == "c":
        raise ValueError(f"Column {name!r} contains complex values, which are not supported.")
    if kind == "f":
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Column {name!r} contains missing (NaN) or non-finite values.")
        return
    if kind in ("M", "m"):
        if np.any(np.isnat(a)):
            raise ValueError(f"Column {name!r} contains missing (NaT) values.")
        return
    if kind in ("U", "S"):
        if a.size > 0:
            empty_tok: Any = b"" if kind == "S" else ""
            if bool(np.any(np.char.strip(a) == empty_tok)):
                raise ValueError(f"Column {name!r} contains empty or whitespace-only string values.")
        return
    if kind in ("O", "T"):
        for v in a.tolist():
            if v is None or v is np.ma.masked:
                raise ValueError(f"Column {name!r} contains missing values (None/NA).")
            if isinstance(v, (complex, np.complexfloating)):
                raise ValueError(f"Column {name!r} contains complex values, which are not supported.")
            if isinstance(v, (float, np.floating)):
                if not math.isfinite(float(v)):
                    raise ValueError(f"Column {name!r} contains missing (NaN) or non-finite values.")
                continue
            if isinstance(v, (np.datetime64, np.timedelta64)) and bool(np.isnat(v)):
                raise ValueError(f"Column {name!r} contains missing (NaT) values.")
            if type(v).__name__ in ("NAType", "NaTType", "MaskedConstant"):
                raise ValueError(f"Column {name!r} contains missing values (NA/NaT).")
            if isinstance(v, str) and not v.strip():
                raise ValueError(f"Column {name!r} contains empty or whitespace-only string values.")
            if isinstance(v, (bytes, np.bytes_)) and not bytes(v).strip():
                raise ValueError(f"Column {name!r} contains empty or whitespace-only byte values.")


def _read_h5_obs_column(obs_grp: Any, col: str, h5py_mod: Any) -> np.ndarray:
    """Read one 1-D /obs column from an .h5ad HDF5 group (supporting categorical & nullable arrays).

    Preserves native category/value dtypes when all entries are valid. Missing categorical
    codes (``codes < 0``, e.g. ``-1`` for NaN) and masked nullable entries are mapped to
    ``np.nan`` (numeric) or ``None`` inside an ``object`` array (never silently coerced to ``""``).
    """
    def _decode_cat_codes(cats: np.ndarray, raw_codes: np.ndarray) -> np.ndarray:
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
        if cats.dtype.kind in ("i", "u", "f"):
            out_f = np.full(codes.shape, np.nan, dtype=np.float64)
            if bool(np.any(valid_c)):
                out_f[valid_c] = cats[codes[valid_c]].astype(np.float64, copy=False)
            return out_f
        out_obj = np.full(codes.shape, None, dtype=object)
        if bool(np.any(valid_c)):
            out_obj[valid_c] = cats[codes[valid_c]].astype(object)
        return out_obj

    item = obs_grp[col]
    if isinstance(item, h5py_mod.Group):
        if "codes" in item and "categories" in item:
            cats = _decode_h5_1d(np.asarray(item["categories"][:]))
            raw_codes = np.asarray(item["codes"][:])
            return _decode_cat_codes(cats, raw_codes)
        if "values" in item and "mask" in item:
            vals = _decode_h5_1d(np.asarray(item["values"][:]))
            mask = np.asarray(item["mask"][:], dtype=bool)
            if vals.ndim != 1 or mask.ndim != 1 or vals.shape != mask.shape:
                raise ValueError(
                    f"HDF5 nullable /obs/{col!r} must have matching 1-D values and mask."
                )
            if not bool(np.any(mask)):
                return vals
            if vals.dtype.kind in ("i", "u", "f"):
                return np.where(mask, np.nan, vals.astype(np.float64))
            out_obj = np.full(vals.shape, None, dtype=object)
            valid_m = ~mask
            if bool(np.any(valid_m)):
                out_obj[valid_m] = vals[valid_m].astype(object)
            return out_obj
        raise ValueError(
            f"Unsupported HDF5 encoding for /obs/{col!r}: keys={sorted(item.keys())!r}."
        )
    # Legacy AnnData <= 0.7 categorical dataset: integer codes + attr['categories'] ref or /obs/__categories/<col>
    if np.issubdtype(item.dtype, np.integer) and not np.issubdtype(item.dtype, np.bool_):
        cat_ds = None
        ref = item.attrs.get("categories") if hasattr(item, "attrs") else None
        if ref is not None:
            if isinstance(ref, h5py_mod.Reference):
                try:
                    cat_ds = obs_grp.file[ref]
                except Exception:
                    cat_ds = None
            elif isinstance(ref, (str, bytes, np.bytes_)):
                ref_name = ref.decode("utf-8") if isinstance(ref, (bytes, np.bytes_)) else str(ref)
                if (
                    "__categories" in obs_grp
                    and isinstance(obs_grp["__categories"], h5py_mod.Group)
                    and ref_name in obs_grp["__categories"]
                ):
                    cat_ds = obs_grp["__categories"][ref_name]
                elif ref_name in obs_grp and ref_name != col:
                    cat_ds = obs_grp[ref_name]
        if cat_ds is None and "__categories" in obs_grp and isinstance(obs_grp["__categories"], h5py_mod.Group):
            if col in obs_grp["__categories"]:
                cat_ds = obs_grp["__categories"][col]
        if cat_ds is not None:
            cats = _decode_h5_1d(np.asarray(cat_ds[:]))
            raw_codes = np.asarray(item[:])
            return _decode_cat_codes(cats, raw_codes)
    return _decode_h5_1d(np.asarray(item[:]))


def run_streaming_h5ad(
    path: str | Path,
    formula: str,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float],
    cluster_col: str | None = None,
    *,
    x_key: str = "X",
    mode: str = "pseudobulk",
    chunk_cells: int = 16384,
    reference_levels: Mapping[str, Any] | None = None,
    cell_type_col: str | None = None,
    groups_col: str | None = None,
    cell_mask: Sequence[bool] | np.ndarray | None = None,
    gene_ids: Sequence[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line out-of-core differential expression directly from an on-disk ``.h5ad`` file.

    Streams cell-major CSR slabs off disk using ``ChunkedCSRStream.from_h5ad`` without
    ever loading ``/X`` into memory and with zero SciPy or AnnData imports. Reads only
    the required 1-D ``/obs`` columns once to guarantee globally consistent Wilkinson
    formula coding across all chunks, and respects ``v5.0.8`` ``/raw/var`` binding when
    ``x_key="raw/X"``.
    """
    from .streaming import ChunkedCSRStream, run_streaming_cell_cr2, run_streaming_pseudobulk_cr2

    try:
        import h5py  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "h5py is required for run_streaming_h5ad(...). Install h5py (zero SciPy required)."
        ) from exc

    mode_l = str(mode).strip().lower()
    if mode_l in ("pseudobulk", "pb"):
        mode_norm = "pseudobulk"
    elif mode_l in ("cell_cr2", "cell", "cell_csr"):
        mode_norm = "cell_cr2"
    elif mode_l == "manifold":
        mode_norm = "manifold"
    else:
        raise ValueError(
            "mode must be 'pseudobulk', 'cell_cr2', or 'manifold' "
            f"(aliases 'pb', 'cell', 'cell_csr'), got {mode!r}."
        )
    if mode_norm == "cell_cr2" and cell_type_col is not None:
        raise ValueError(
            "cell_type_col is supported with mode='pseudobulk' or mode='manifold'; for mode='cell_cr2', "
            "include cell_type in formula or subset cells beforehand."
        )
    if mode_norm == "manifold" and groups_col is not None:
        raise ValueError(
            "groups_col is not supported with mode='manifold'; omit groups_col or use mode='pseudobulk'."
        )

    h5_path = Path(path)
    if not h5_path.is_file():
        raise FileNotFoundError(f"h5ad file not found: {h5_path}")

    spec = parse_formula(formula)
    cl_col = cluster_col if cluster_col is not None else spec.cluster_var
    if cl_col is None:
        raise ValueError(
            "cluster_col must be provided explicitly or specified via `(1 | cluster)` in formula."
        )

    needed_cols: list[str] = []
    for c in (*spec.variables, cl_col, cell_type_col, groups_col):
        if c is not None and str(c) not in needed_cols:
            needed_cols.append(str(c))

    obs_all: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as f:
        if "obs" not in f or not isinstance(f["obs"], h5py.Group):
            raise KeyError(f"HDF5 group '/obs' not found in {h5_path}.")
        obs_grp = f["obs"]
        avail = {str(k) for k in obs_grp.keys()}
        missing = [c for c in needed_cols if ("/" in c) or (c not in avail)]
        if missing:
            raise KeyError(
                f"Required /obs column(s) {missing!r} not found in {h5_path}; "
                f"available columns: {sorted(avail)!r}."
            )
        for c in needed_cols:
            col_arr = _read_h5_obs_column(obs_grp, c, h5py)
            obs_all[c] = col_arr

    obs_lens = {c: int(v.shape[0]) for c, v in obs_all.items()}
    if len(set(obs_lens.values())) > 1:
        raise ValueError(f"Mismatched /obs column lengths in {h5_path}: {obs_lens!r}.")
    n_obs_total = next(iter(obs_lens.values()))

    mask_b: np.ndarray | None = None
    if cell_mask is not None:
        m_arr = np.asarray(cell_mask)
        if m_arr.dtype != np.bool_ or m_arr.ndim != 1 or m_arr.size != n_obs_total:
            raise ValueError(
                f"cell_mask must be a 1-D boolean array of length {n_obs_total}, "
                f"got shape={m_arr.shape}, dtype={m_arr.dtype}."
            )
        if int(np.sum(m_arr)) == 0:
            raise ValueError("cell_mask selected 0 cells; at least 1 cell must be retained.")
        mask_b = m_arr
        obs_all = {c: v[mask_b] for c, v in obs_all.items()}

    for c in needed_cols:
        _validate_nonmissing_obs_array(obs_all[c], f"/obs/{c}")

    des = design_from_formula(
        formula,
        obs_all,
        contrast=contrast,
        reference_levels=reference_levels,
    )
    c_vec = des["contrast_vector"]
    if c_vec is None:
        raise ValueError(
            "A contrast must be specified via `contrast=...` (column name, tuple (var, case, ref), or weight dict)."
        )

    X_all = np.ascontiguousarray(des["X"], dtype=np.float64)
    donor_all = obs_all[str(cl_col)]
    ct_all = obs_all[str(cell_type_col)] if cell_type_col is not None else None
    grp_all = obs_all[str(groups_col)] if groups_col is not None else None

    if mode_norm == "manifold":
        from .plugins.manifold import run_streaming_manifold_h5ad

        if mask_b is not None:
            X_man = np.zeros((n_obs_total, X_all.shape[1]), dtype=np.float64)
            X_man[mask_b] = X_all
        else:
            X_man = X_all
        res = run_streaming_manifold_h5ad(
            h5_path,
            str(cl_col),
            X_man,
            c_vec,
            x_key=x_key,
            strata_col=cell_type_col,
            cell_mask=mask_b,
            gene_ids=gene_ids,
            chunk_cells=chunk_cells,
            **kwargs,
        )
        res = dict(res)
        res.setdefault("column_names", des["column_names"])
        return res

    if mask_b is None:
        def _meta_fn(_raw_meta: dict[str, Any], start: int, end: int) -> dict[str, Any]:
            out_m: dict[str, Any] = {
                "donor_ids": donor_all[start:end],
                "X": X_all[start:end],
            }
            if ct_all is not None:
                out_m["cell_type"] = ct_all[start:end]
            if grp_all is not None:
                out_m["groups"] = grp_all[start:end]
            return out_m

        stream = ChunkedCSRStream.from_h5ad(
            h5_path,
            chunk_cells=chunk_cells,
            obs_cols=[],
            x_key=x_key,
            gene_ids=gene_ids,
            meta_fn=_meta_fn,
        )
    else:
        raw_stream = ChunkedCSRStream.from_h5ad(
            h5_path,
            chunk_cells=chunk_cells,
            obs_cols=[],
            x_key=x_key,
            gene_ids=gene_ids,
            meta_fn=lambda _rm, s, e: {"_s": s, "_e": e},
        )
        n_kept_tot = int(np.sum(mask_b))

        def _masked_factory():
            kept_off = 0
            for csr_ch, meta_ch in raw_stream:
                s_i = int(meta_ch["_s"])
                e_i = int(meta_ch["_e"])
                m_ch = mask_b[s_i:e_i]
                k_n = int(np.sum(m_ch))
                if k_n == 0:
                    continue
                sub_csr = csr_ch if k_n == (e_i - s_i) else csr_ch.slice(cols=m_ch)
                out_m: dict[str, Any] = {
                    "donor_ids": donor_all[kept_off : kept_off + k_n],
                    "X": X_all[kept_off : kept_off + k_n],
                }
                if ct_all is not None:
                    out_m["cell_type"] = ct_all[kept_off : kept_off + k_n]
                if grp_all is not None:
                    out_m["groups"] = grp_all[kept_off : kept_off + k_n]
                kept_off += k_n
                yield sub_csr, out_m

        stream = ChunkedCSRStream(
            _masked_factory,
            n_genes=raw_stream.n_genes,
            gene_ids=raw_stream.gene_ids,
            n_cells=n_kept_tot,
            chunk_cells=chunk_cells,
            source_type="h5ad_masked",
            orientation="genes_by_cells",
        )

    if mode_norm == "pseudobulk":
        res = run_streaming_pseudobulk_cr2(
            stream,
            c_vec,
            donor_key="donor_ids",
            design_key="X",
            cell_type_key=("cell_type" if ct_all is not None else None),
            groups_key=("groups" if grp_all is not None else None),
            **kwargs,
        )
    else:
        res = run_streaming_cell_cr2(
            stream,
            c_vec,
            donor_key="donor_ids",
            design_key="X",
            groups_key=("groups" if grp_all is not None else None),
            **kwargs,
        )

    out = dict(res)
    out.setdefault("column_names", des["column_names"])
    out.setdefault("contrast_vector", c_vec)
    out["cluster_col"] = str(cl_col)
    out["mode"] = mode_norm
    out["x_key"] = str(x_key)
    return out


def _run_unclustered_finegray_batch(
    Y: np.ndarray,
    time: np.ndarray,
    status: np.ndarray,
    *,
    covariates: np.ndarray | None = None,
    feature_ids: Sequence[str] | None = None,
    sample_ids: Sequence[Any] | None = None,
    is_counts: bool = False,
    size_factors: np.ndarray | None = None,
    norm_method: str = "unbiased",
    primary_event: int = 1,
    competing_event: int = 2,
    max_ipcw_weight: float = 50.0,
    min_events: int = 10,
    return_donor_evidence: bool = True,
    backend: str = "auto",
    modality: str = "survival_finegray",
    model_label: str = "unclustered_finegray",
    require_binary_cox: bool = False,
) -> dict[str, Any]:
    """Exact unclustered Fine-Gray (or Breslow Cox when require_binary_cox=True) batch runner."""
    from ._special import t_sf_two_sided
    from .exact_inference import DonorEvidence
    from .inference import bh_adjust
    from .plugins.survival import _normalize_competing_status, fit_finegray_single
    from .scale import (
        dispersion_unbiased_size_factors,
        library_size_factors,
        median_of_ratios_size_factors,
        normalize_norm_method,
    )

    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[None, :]
    G, N = Y_arr.shape
    fids = tuple(str(x) for x in feature_ids) if feature_ids is not None else tuple(f"feature_{g}" for g in range(G))
    sids = tuple(str(x) for x in sample_ids) if sample_ids is not None else tuple(f"patient_{i}" for i in range(N))

    t_arr = np.asarray(time, dtype=np.float64).reshape(-1)
    if t_arr.shape != (N,) or not np.all(np.isfinite(t_arr)) or np.any(t_arr < 0.0):
        raise ValueError(f"time must be finite, non-negative, and length N={N}.")

    if require_binary_cox:
        st_raw = np.asarray(status).reshape(-1)
        if st_raw.shape != (N,):
            raise ValueError(f"status length ({st_raw.shape[0]}) must match N={N}.")
        if st_raw.dtype == np.bool_:
            st_arr = st_raw.astype(np.int64)
        else:
            st_f = np.asarray(st_raw, dtype=np.float64)
            if not np.all(np.isfinite(st_f)) or not np.all((st_f == 0.0) | (st_f == 1.0)):
                raise ValueError("For endpoint='cox', status must be strictly binary {0, 1} or boolean.")
            st_arr = st_f.astype(np.int64)
        pe_norm, ce_norm = 1, 2
    else:
        st_arr = _normalize_competing_status(
            status, N, primary_event=int(primary_event), competing_event=int(competing_event)
        )
        pe_norm, ce_norm = 1, 2

    Z_arr: np.ndarray | None = None
    if covariates is not None:
        Z_arr = np.asarray(covariates, dtype=np.float64)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr[:, None]
        if Z_arr.shape[0] != N or not np.all(np.isfinite(Z_arr)):
            raise ValueError(f"covariates must be finite with N={N} rows, got {Z_arr.shape}.")

    sf_out: np.ndarray | None = None
    if is_counts:
        nm = normalize_norm_method(norm_method)
        valid_sf = np.all(np.isfinite(Y_arr) & (Y_arr >= 0.0), axis=1)
        if size_factors is not None:
            sf = np.asarray(size_factors, dtype=np.float64).reshape(-1)
            if sf.shape != (N,) or not np.all(np.isfinite(sf)) or np.any(sf <= 0.0):
                raise ValueError(f"size_factors must be finite, strictly positive, and length N={N}.")
        elif np.any(valid_sf):
            Yv = Y_arr[valid_sf]
            if nm == "mor":
                sf = median_of_ratios_size_factors(Yv)
            elif nm == "library_size":
                sf = library_size_factors(Yv)
            else:
                sf = dispersion_unbiased_size_factors(Yv)
        else:
            sf = np.ones(N, dtype=np.float64)
        sf_c = np.exp(np.log(sf) - float(np.mean(np.log(sf))))
        sf_out = sf_c
        E = np.where(valid_sf[:, None], np.log2(np.maximum(Y_arr, 0.0) / sf_c[None, :] + 1.0), np.nan)
    else:
        E = Y_arr

    n_primary = int(np.sum(st_arr == pe_norm))
    n_competing = int(np.sum(st_arr == ce_norm))

    # Shared null covariate fit for exact null orthogonalized score vector
    beta_z_null: np.ndarray | None = None
    if return_donor_evidence and Z_arr is not None and Z_arr.shape[1] > 0 and n_primary >= int(min_events):
        null_fit = fit_finegray_single(
            Z_arr,
            t_arr,
            st_arr,
            primary_event=pe_norm,
            competing_event=ce_norm,
            max_ipcw_weight=max_ipcw_weight,
            backend=backend,
        )
        if null_fit.get("converged", False) and np.all(np.isfinite(null_fit["beta"])):
            beta_z_null = np.asarray(null_fit["beta"], dtype=np.float64)

    log_hr = np.full(G, np.nan, dtype=np.float64)
    se_comp = np.full(G, np.nan, dtype=np.float64)
    t_stat = np.full(G, np.nan, dtype=np.float64)
    df_eff = np.full(G, np.nan, dtype=np.float64)
    p_comp = np.full(G, 1.0, dtype=np.float64)
    testable = np.zeros(G, dtype=bool)
    orth_soa = np.full((N, G), np.nan, dtype=np.float64) if return_donor_evidence else None

    for g in range(G):
        yg = E[g]
        if n_primary < int(min_events) or not np.all(np.isfinite(yg)) or float(np.std(yg)) <= 1e-12:
            continue
        X_g = yg[:, None] if Z_arr is None else np.column_stack([yg, Z_arr])
        p_dim = int(X_g.shape[1])
        if n_primary <= p_dim:
            continue
        fit = fit_finegray_single(
            X_g,
            t_arr,
            st_arr,
            primary_event=pe_norm,
            competing_event=ce_norm,
            max_ipcw_weight=max_ipcw_weight,
            backend=backend,
        )
        if not fit.get("converged", False):
            continue
        beta_g = np.asarray(fit["beta"], dtype=np.float64)
        H_g = np.asarray(fit["hessian"], dtype=np.float64)
        U_g = np.asarray(fit["u_fg"], dtype=np.float64)
        if not (np.all(np.isfinite(beta_g)) and np.all(np.isfinite(H_g)) and np.all(np.isfinite(U_g))):
            continue
        try:
            inv_H = np.linalg.solve(H_g, np.eye(p_dim, dtype=np.float64))
        except np.linalg.LinAlgError:
            continue
        V_rob = inv_H @ (U_g.T @ U_g) @ inv_H
        v0 = float(V_rob[0, 0])
        if not (math.isfinite(v0) and v0 > 1e-30):
            continue
        se_g = math.sqrt(v0)
        df_g = float(max(n_primary - p_dim, 1))
        t_g = float(beta_g[0]) / se_g
        p_g = float(t_sf_two_sided(abs(t_g), df_g))

        log_hr[g] = float(beta_g[0])
        se_comp[g] = se_g
        t_stat[g] = t_g
        df_eff[g] = df_g
        p_comp[g] = p_g
        testable[g] = True

        if orth_soa is not None:
            b_null = np.zeros(p_dim, dtype=np.float64)
            if beta_z_null is not None:
                b_null[1:] = beta_z_null
            eval0 = fit_finegray_single(
                X_g,
                t_arr,
                st_arr,
                primary_event=pe_norm,
                competing_event=ce_norm,
                max_ipcw_weight=max_ipcw_weight,
                beta_init=b_null,
                fit_mle=False,
                backend=backend,
            )
            U0 = np.asarray(eval0["u_fg"], dtype=np.float64)
            H0 = np.asarray(eval0["hessian"], dtype=np.float64)
            if p_dim == 1:
                u_orth = U0[:, 0]
            else:
                try:
                    proj = np.linalg.solve(H0[1:, 1:], H0[1:, 0])
                    u_orth = U0[:, 0] - U0[:, 1:] @ proj
                except np.linalg.LinAlgError:
                    u_orth = U0[:, 0]
            if np.all(np.isfinite(u_orth)):
                orth_soa[:, g] = u_orth

    q_comp = bh_adjust(np.where(testable, p_comp, np.nan))
    q_comp = np.where(testable, q_comp, 1.0)
    hazard_ratio = np.where(testable, np.exp(np.clip(log_hr, -50.0, 50.0)), np.nan)

    donor_ev: Any = None
    if orth_soa is not None and np.any(testable):
        donor_ev = DonorEvidence(
            donor_ids=sids,
            orth_scores=orth_soa,
            feature_ids=fids,
            n_obs=np.ones(N, dtype=np.int64),
            design_type="cr2",
            modality=modality,
            metadata={"model": model_label, "unclustered": True},
        )

    return {
        "feature_ids": fids,
        "log_hr": log_hr,
        "hazard_ratio": hazard_ratio,
        "log_shr": log_hr.copy(),
        "subdist_hr": hazard_ratio.copy(),
        "se_comp": se_comp,
        "t_stat": t_stat,
        "df_eff": df_eff,
        "p_comp": p_comp,
        "q_comp": q_comp,
        "p_raw": p_comp.copy(),
        "q_bh": q_comp.copy(),
        "p_ph": p_comp.copy(),
        "q_ph": q_comp.copy(),
        "p_spa_ph": np.full(G, np.nan, dtype=np.float64),
        "p_el_spa": np.full(G, np.nan, dtype=np.float64),
        "q_el_spa": np.full(G, 1.0, dtype=np.float64),
        "testable": testable,
        "size_factors": sf_out,
        "n_samples": int(N),
        "n_events": int(n_primary),
        "n_competing": int(n_competing),
        "n_clusters": int(N),
        "insufficient_events": bool(n_primary < int(min_events)),
        "frailty_tau2": 0.0,
        "donor_evidence": donor_ev,
    }


def run_survival_dataframe(
    expr_df: Any,
    clinical_df: Any,
    *,
    time_col: str,
    status_col: str,
    cluster_col: str | None = None,
    covariate_cols: str | Sequence[str] | None = None,
    mode: str = "finegray",
    orientation: str = "auto",
    is_counts: bool = False,
    allow_positional: bool = False,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    estimator: str = "auto",
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line survival / competing-risks screening from expression and clinical DataFrames or dicts.

    Select estimator="marginal" on continuous expression to match R's
    cluster sandwich analysis. The default retains hospital frailty when
    clusters are supplied.

    Supports:
      - ``mode="finegray"`` (default): Fine-Gray competing risks via ``run_survival_finegray_cr2``
        (when ``cluster_col`` is given) or exact unclustered ``fit_finegray_single`` (when
        ``cluster_col is None``).
      - ``mode="cox"`` (aliases ``"mundlak"``, ``"cox_frailty"``): Mundlak hospital-frailty Cox
        via ``run_survival_mundlak_frailty_cr2`` (when ``cluster_col`` is given) or
        ``run_survival_cr2`` (when ``cluster_col is None``).
    """
    from .plugins.survival import (
        run_survival_cr2,
        run_survival_finegray_cr2,
        run_survival_mundlak_frailty_cr2,
    )

    if str(fdr_method).strip().lower() != "bh":
        raise ValueError(
            f"run_survival_dataframe currently supports fdr_method='bh' only (got {fdr_method!r}); "
            "use run_de_dataframe / run_de for fdr_method='ihw' or 'np_lfdr'."
        )
    if str(ortho_multi).strip().lower() not in ("off", "auto"):
        raise ValueError(
            f"run_survival_dataframe does not support ortho_multi={ortho_multi!r}; "
            "OrthoMulti v2.1 is supported on count-DE multi-contrast workflows (run_de_dataframe / run_de)."
        )

    mode_l = str(mode).strip().lower()
    if mode_l in ("finegray", "fg", "competing_risks"):
        mode_norm = "finegray"
    elif mode_l in ("cox", "mundlak", "cox_frailty"):
        mode_norm = "cox"
    else:
        raise ValueError(
            f"mode must be 'finegray' or 'cox' (aliases 'fg', 'mundlak', 'cox_frailty'), got {mode!r}."
        )

    n_clin, clin_idx = _table_len_and_index(
        clinical_df, probe_cols=(time_col, status_col), table_name="clinical_df"
    )
    req_clin_cols: list[str] = [time_col, status_col]
    if cluster_col is not None and cluster_col not in req_clin_cols:
        req_clin_cols.append(cluster_col)
    if covariate_cols is not None:
        cov_list_req = [covariate_cols] if isinstance(covariate_cols, str) else [str(c) for c in covariate_cols]
        for c in cov_list_req:
            if c not in req_clin_cols:
                req_clin_cols.append(c)
    clin_cols = _extract_table_columns(clinical_df, n_clin, req_clin_cols, table_name="clinical_df")
    if cluster_col is not None:
        _validate_nonmissing_obs_array(clin_cols[cluster_col], f"clinical_df[{cluster_col!r}]")

    Y, feat_ids, samp_ids, meta_perm = _extract_feature_sample_matrix(
        expr_df,
        n_samples=n_clin,
        sample_index=clin_idx,
        orientation=orientation,
        name="expr_df",
        allow_positional=allow_positional,
    )
    if meta_perm is not None:
        clin_aligned = {k: v[meta_perm] for k, v in clin_cols.items()}
    else:
        clin_aligned = clin_cols

    time_arr = np.asarray(clin_aligned[time_col], dtype=np.float64)
    status_arr = np.asarray(clin_aligned[status_col])
    Z = _extract_covariates_matrix(clin_aligned, covariate_cols, n_clin, table_name="clinical_df")
    if feature_ids is not None:
        if len(feature_ids) != Y.shape[0]:
            raise ValueError(f"`feature_ids` length ({len(feature_ids)}) must match G={Y.shape[0]}.")
        feat_ids = np.asarray(feature_ids, dtype=object)
    if sample_ids is not None:
        if len(sample_ids) != Y.shape[1]:
            raise ValueError(f"`sample_ids` length ({len(sample_ids)}) must match N={Y.shape[1]}.")
        samp_ids = np.asarray(sample_ids, dtype=object)
    fids_str = [str(f) for f in feat_ids]

    if estimator not in ("auto", "marginal"):
        raise ValueError("Expected estimator='auto' or 'marginal'")
    if estimator == "marginal":
        from ._marginal import marginal_survival
        if is_counts:
            raise ValueError("Marginal models require continuous expression")
        res = marginal_survival(Y, time_arr, status_arr, Z, mode_norm,
                                clin_aligned.get(cluster_col), fids_str, samp_ids, **kwargs)
    elif mode_norm == "finegray":
        if cluster_col is not None:
            res = run_survival_finegray_cr2(
                Y,
                time_arr,
                status_arr,
                hospitals=clin_aligned[cluster_col],
                covariates=Z,
                feature_ids=fids_str,
                is_counts=is_counts,
                **kwargs,
            )
        else:
            res = _run_unclustered_finegray_batch(
                Y,
                time_arr,
                status_arr,
                covariates=Z,
                feature_ids=fids_str,
                sample_ids=samp_ids,
                is_counts=is_counts,
                size_factors=kwargs.get("size_factors", None),
                norm_method=str(kwargs.get("norm_method", "unbiased")),
                primary_event=int(kwargs.get("primary_event", 1)),
                competing_event=int(kwargs.get("competing_event", 2)),
                max_ipcw_weight=float(kwargs.get("max_ipcw_weight", 50.0)),
                min_events=int(kwargs.get("min_events", 10)),
                return_donor_evidence=bool(kwargs.get("return_donor_evidence", True)),
                backend=str(kwargs.get("backend", "auto")),
            )
    else:
        if cluster_col is not None:
            res = run_survival_mundlak_frailty_cr2(
                Y,
                time_arr,
                status_arr,
                clusters=clin_aligned[cluster_col],
                covariates=Z,
                feature_ids=fids_str,
                is_counts=is_counts,
                **kwargs,
            )
        else:
            res = run_survival_cr2(
                Y,
                time_arr,
                status_arr,
                covariates=Z,
                clusters=None,
                is_counts=is_counts,
                feature_ids=fids_str,
                **kwargs,
            )

    out = dict(res)
    out.setdefault("feature_ids", tuple(fids_str))
    out["sample_ids"] = samp_ids
    out["mode"] = mode_norm
    out["time_col"] = str(time_col)
    out["status_col"] = str(status_col)
    out["cluster_col"] = str(cluster_col) if cluster_col is not None else None
    if mode_norm == "finegray":
        if "log_shr" not in out and "log_hr" in out:
            out["log_shr"] = np.asarray(out["log_hr"], dtype=np.float64)
        if "subdist_hr" not in out and "hazard_ratio" in out:
            out["subdist_hr"] = np.asarray(out["hazard_ratio"], dtype=np.float64)
        if "log_hr" not in out and "log_shr" in out:
            out["log_hr"] = np.asarray(out["log_shr"], dtype=np.float64)
        if "hazard_ratio" not in out and "subdist_hr" in out:
            out["hazard_ratio"] = np.asarray(out["subdist_hr"], dtype=np.float64)
        if "p_comp" not in out and "p_raw" in out:
            out["p_comp"] = np.asarray(out["p_raw"], dtype=np.float64)
        if "q_comp" not in out and "q_bh" in out:
            out["q_comp"] = np.asarray(out["q_bh"], dtype=np.float64)
        if "p_raw" not in out and "p_comp" in out:
            out["p_raw"] = np.asarray(out["p_comp"], dtype=np.float64)
        if "q_bh" not in out and "q_comp" in out:
            out["q_bh"] = np.asarray(out["q_comp"], dtype=np.float64)
    else:
        if "p_ph" not in out and "p_comp" in out:
            out["p_ph"] = np.asarray(out["p_comp"], dtype=np.float64)
        if "q_ph" not in out and "q_comp" in out:
            out["q_ph"] = np.asarray(out["q_comp"], dtype=np.float64)
        out.setdefault("frailty_tau2", 0.0)
    summary_dict = _result_to_columns_dict(out, feature_ids=fids_str)
    out["summary_dict"] = summary_dict
    out["summary"] = _maybe_to_pandas_df(summary_dict)
    return out


def _build_longitudinal_summary_dict(res: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Assemble tidy conditional (slope | level, level | slope) and marginal summary columns."""
    fids = np.asarray([str(x) for x in res["feature_ids"]], dtype=object)
    G = int(fids.shape[0])

    def _arr(key: str, default: float = np.nan, dtype: Any = np.float64) -> np.ndarray:
        v = res.get(key)
        if v is None:
            return np.full(G, default, dtype=dtype)
        return np.asarray(v, dtype=dtype)

    return {
        "feature_id": fids,
        "beta_slope_given_level": _arr("beta_slope_given_level"),
        "se_slope_given_level": _arr("se_slope_given_level"),
        "t_stat_slope_given_level": _arr("t_stat_slope_given_level"),
        "p_slope_given_level": _arr("p_slope_given_level", 1.0),
        "q_slope_given_level": _arr("q_slope_given_level", 1.0),
        "p_el_spa_slope_given_level": _arr("p_el_spa_slope_given_level"),
        "beta_level_given_slope": _arr("beta_level_given_slope"),
        "se_level_given_slope": _arr("se_level_given_slope"),
        "p_level_given_slope": _arr("p_level_given_slope", 1.0),
        "q_level_given_slope": _arr("q_level_given_slope", 1.0),
        "log_hr_level": _arr("log_hr_level"),
        "se_level": _arr("se_level"),
        "p_level": _arr("p_level", 1.0),
        "q_level": _arr("q_level", 1.0),
        "p_el_spa_level": _arr("p_el_spa_level"),
        "log_hr_slope": _arr("log_hr_slope"),
        "se_slope": _arr("se_slope"),
        "p_slope": _arr("p_slope", 1.0),
        "q_slope": _arr("q_slope", 1.0),
        "p_el_spa_slope": _arr("p_el_spa_slope"),
        "f_stat_joint": _arr("f_stat_joint"),
        "p_joint": _arr("p_joint", 1.0),
        "q_joint": _arr("q_joint", 1.0),
        "attenuation_level": _arr("attenuation_level"),
        "attenuation_slope": _arr("attenuation_slope"),
        "slope_identifiable": _arr("slope_identifiable", False, dtype=bool),
        "testable_slope_given_level": _arr("testable_slope_given_level", False, dtype=bool),
        "testable_level": _arr("testable_level", False, dtype=bool),
    }


def run_longitudinal_dataframe(
    obs_df: Any,
    surv_df: Any,
    *,
    patient_col: str,
    obs_time_col: str,
    value_cols: str | Sequence[str],
    surv_time_col: str,
    status_col: str,
    landmark_time: float,
    cluster_col: str | None = None,
    covariate_cols: str | Sequence[str] | None = None,
    endpoint: str = "cox",
    surv_patient_col: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line zero-immortal-time longitudinal-survival landmark bridge from DataFrames or dicts.

    Returns the full longitudinal survival result dictionary (compatible directly with
    ``generate_finegray_feature_receipt(..., component="slope_given_level")`` when
    ``cluster_col`` is provided) plus tidy ``summary`` (``pandas.DataFrame`` if pandas is
    importable, else ``dict[str, ndarray]``) and ``summary_dict`` tables containing both
    conditional (``slope | level``, ``level | slope``) and marginal (``level``, ``slope``)
    estimates. When ``cluster_col=None``, runs patient-level Huber/HC3 survival inference
    (``clustered=False``, ``inference_mode="unclustered_hc3"``, ``donor_evidence=None``).

    Notes
    -----
    ``n_obs_per_patient`` reports the union of pre-landmark clinical visits per landmarked
    patient having at least one finite observation across ``value_cols``. When multiple
    biomarkers have asynchronous visit-level missingness, ``n_obs_per_feature_patient``
    provides the exact ``(len(value_cols), n_patients_landmark)`` per-feature finite
    pre-landmark visit counts.
    """
    from .plugins.survival import (
        _canonicalize_patient_id,
        run_longitudinal_survival_cr2,
    )

    if endpoint not in ("cox", "finegray"):
        raise ValueError(f"endpoint must be 'cox' or 'finegray', got {endpoint!r}.")
    t_L = float(landmark_time)
    if not math.isfinite(t_L) or t_L < 0.0:
        raise ValueError(f"landmark_time must be a finite float >= 0.0, got {landmark_time!r}.")

    val_cols = [value_cols] if isinstance(value_cols, str) else [str(c) for c in value_cols]
    if len(val_cols) == 0:
        raise ValueError("value_cols must specify at least one longitudinal biomarker column.")

    m_obs, _ = _table_len_and_index(
        obs_df, probe_cols=(patient_col, obs_time_col, val_cols[0]), table_name="obs_df"
    )
    obs_cols_need = [patient_col, obs_time_col, *val_cols]
    obs_dict = _extract_table_columns(obs_df, m_obs, obs_cols_need, table_name="obs_df")

    n_surv, surv_idx = _table_len_and_index(
        surv_df, probe_cols=(surv_time_col, status_col), table_name="surv_df"
    )
    surv_dict = _extract_table_columns(surv_df, n_surv, None, table_name="surv_df")

    if surv_patient_col is not None:
        if surv_patient_col not in surv_dict:
            raise KeyError(
                f"surv_patient_col={surv_patient_col!r} not found in surv_df "
                f"(available: {sorted(surv_dict.keys())!r})."
            )
        surv_pids = surv_dict[surv_patient_col]
    elif patient_col in surv_dict:
        surv_pids = surv_dict[patient_col]
    elif surv_idx is not None:
        surv_idx_name = getattr(getattr(surv_df, "index", None), "name", None)
        if _is_default_int_range(surv_idx) and surv_idx_name != patient_col:
            raise KeyError(
                f"Patient ID column {patient_col!r} not found in surv_df "
                f"(available: {sorted(surv_dict.keys())!r}) and surv_df.index is a default "
                f"0..N-1 integer RangeIndex. Pass `surv_patient_col=...` or set the patient "
                f"ID index via `surv_df.set_index(...)`."
            )
        surv_pids = surv_idx
    else:
        raise KeyError(
            f"Patient ID column {patient_col!r} not found in surv_df "
            f"(available: {sorted(surv_dict.keys())!r})."
        )

    for req_s in (surv_time_col, status_col):
        if req_s not in surv_dict:
            raise KeyError(
                f"Required column {req_s!r} not found in surv_df (available: {sorted(surv_dict.keys())!r})."
            )
    if cluster_col is not None:
        if cluster_col not in surv_dict:
            raise KeyError(
                f"cluster_col={cluster_col!r} not found in surv_df (available: {sorted(surv_dict.keys())!r})."
            )
        _validate_nonmissing_obs_array(surv_dict[cluster_col], f"surv_df[{cluster_col!r}]")

    obs_pids = obs_dict[patient_col]
    obs_times = np.asarray(obs_dict[obs_time_col], dtype=np.float64)
    obs_values = np.ascontiguousarray(
        np.vstack([np.asarray(obs_dict[c], dtype=np.float64) for c in val_cols]),
        dtype=np.float64,
    )
    surv_times = np.asarray(surv_dict[surv_time_col], dtype=np.float64)
    surv_status = np.asarray(surv_dict[status_col])
    Z = _extract_covariates_matrix(surv_dict, covariate_cols, n_surv, table_name="surv_df")

    res = run_longitudinal_survival_cr2(
        obs_pids,
        obs_times,
        obs_values,
        surv_pids,
        surv_times,
        surv_status,
        hospitals=surv_dict[cluster_col] if cluster_col is not None else None,
        covariates=Z,
        landmark_time=t_L,
        endpoint=endpoint,
        feature_ids=val_cols,
        **kwargs,
    )
    out = dict(res)

    landmark_pids_out = tuple(out.get("landmark_patient_ids", ()))
    n_land_out = len(landmark_pids_out)
    n_feat_out = len(val_cols)
    n_obs_feat_pat = np.zeros((n_feat_out, n_land_out), dtype=np.int64)
    if n_land_out > 0 and n_feat_out > 0 and m_obs > 0:
        pid_to_loc = {pid: idx for idx, pid in enumerate(landmark_pids_out)}
        obs_keys_all = [
            _canonicalize_patient_id(x, "patient_ids")
            for x in np.asarray(obs_pids, dtype=object).tolist()
        ]
        pre_mask_all = obs_times <= t_L
        locs = np.fromiter(
            (pid_to_loc.get(obs_keys_all[k], -1) if pre_mask_all[k] else -1 for k in range(m_obs)),
            dtype=np.int64,
            count=m_obs,
        )
        valid_l = locs >= 0
        if bool(np.any(valid_l)):
            v_locs = locs[valid_l]
            fin_sub = np.isfinite(obs_values[:, valid_l])
            for g in range(n_feat_out):
                fg = fin_sub[g]
                if bool(np.any(fg)):
                    n_obs_feat_pat[g] = np.bincount(v_locs[fg], minlength=n_land_out)
    out["n_obs_per_feature_patient"] = n_obs_feat_pat

    summary_dict = _build_longitudinal_summary_dict(out)
    out["summary_dict"] = summary_dict
    out["summary"] = _maybe_to_pandas_df(summary_dict)
    out["cluster_col"] = str(cluster_col) if cluster_col is not None else None
    return out


def run_proteomics_dataframe(
    intensity_df: Any,
    design_df: Any,
    formula: str,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float],
    *,
    cluster_col: str | None = None,
    mnar: bool = True,
    reference_levels: Mapping[str, Any] | None = None,
    orientation: str = "auto",
    allow_positional: bool = False,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    eb_moderate: bool | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line proteomics differential abundance from log2 intensity and design DataFrames or dicts.

    When ``mnar=True`` (default), delegates to ``run_proteomics_gh_mnar_de`` (which wires
    ``clusters`` through both Step 1 TMT-plex CR2 and Step 3 hierarchical GH-16 MNAR
    composite quasi-likelihood). When ``mnar=False``, delegates to ``run_tmt_plex_proteomics``
    and attaches ``donor_evidence`` for Layer 2 receipt export.
    """
    if str(fdr_method).strip().lower() != "bh":
        raise ValueError(
            f"run_proteomics_dataframe currently supports fdr_method='bh' only (got {fdr_method!r}); "
            "use run_de_dataframe / run_de for fdr_method='ihw' or 'np_lfdr'."
        )
    if str(ortho_multi).strip().lower() not in ("off", "auto"):
        raise ValueError(
            f"run_proteomics_dataframe does not support ortho_multi={ortho_multi!r}; "
            "OrthoMulti v2.1 is supported on count-DE multi-contrast workflows (run_de_dataframe / run_de)."
        )

    from .plugins.cross_cohort import run_tmt_plex_proteomics
    from .plugins.peptide_proteomics import (
        build_proteomics_donor_evidence,
        run_proteomics_gh_mnar_de,
    )

    spec_prot = parse_formula(formula)
    req_prot_cols: list[str] = list(spec_prot.variables)
    if spec_prot.cluster_var is not None and spec_prot.cluster_var not in req_prot_cols:
        req_prot_cols.append(spec_prot.cluster_var)
    if cluster_col is not None and cluster_col not in req_prot_cols:
        req_prot_cols.append(cluster_col)
    n_des, des_idx = _table_len_and_index(design_df, table_name="design_df")
    des_cols = _extract_table_columns(design_df, n_des, req_prot_cols, table_name="design_df")
    if cluster_col is not None:
        _validate_nonmissing_obs_array(des_cols[cluster_col], f"design_df[{cluster_col!r}]")

    Y, feat_ids, samp_ids, meta_perm = _extract_feature_sample_matrix(
        intensity_df,
        n_samples=n_des,
        sample_index=des_idx,
        orientation=orientation,
        name="intensity_df",
        allow_positional=allow_positional,
    )
    des_aligned = {k: v[meta_perm] for k, v in des_cols.items()} if meta_perm is not None else des_cols

    des = design_from_formula(
        formula,
        des_aligned,
        contrast=contrast,
        reference_levels=reference_levels,
        _snap_clusters=(des_aligned[cluster_col] if cluster_col is not None else None),
    )
    c_vec = des["contrast_vector"]
    if c_vec is None:
        raise ValueError(
            "A contrast must be specified via `contrast=...` (column name, tuple (var, case, ref), or weight dict)."
        )

    cl_arr = des_aligned[cluster_col] if cluster_col is not None else des["clusters"]
    if cl_arr is not None:
        _validate_nonmissing_obs_array(cl_arr, f"design_df[{cluster_col or 'clusters'!r}]")
    if feature_ids is not None:
        if len(feature_ids) != Y.shape[0]:
            raise ValueError(f"`feature_ids` length ({len(feature_ids)}) must match G={Y.shape[0]}.")
        feat_ids = np.asarray(feature_ids, dtype=object)
    if sample_ids is not None:
        if len(sample_ids) != Y.shape[1]:
            raise ValueError(f"`sample_ids` length ({len(sample_ids)}) must match N={Y.shape[1]}.")
        samp_ids = np.asarray(sample_ids, dtype=object)
    fids_str = [str(f) for f in feat_ids]
    sids_str = [str(s) for s in samp_ids]

    if bool(mnar):
        res = run_proteomics_gh_mnar_de(
            Y,
            des["X"],
            c_vec,
            clusters=cl_arr,
            feature_ids=fids_str,
            sample_ids=sids_str,
            **kwargs,
        )
        out = dict(res)
    else:
        call_kw = dict(kwargs)
        ret_ev = bool(call_kw.pop("return_evidence", True))
        _tmt_only_keys = {
            "variance_estimator",
            "eb_mode",
            "precursor_counts",
            "singleton_arm_backstop",
            "eb_small_n_threshold",
            "max_iter",
            "tol",
            "use_native",
            "mode_shift_warn_threshold",
        }
        use_cont_eb = (
            cl_arr is None
            and (
                (eb_moderate is True)
                or (eb_moderate is None and not bool(_tmt_only_keys.intersection(call_kw.keys())))
            )
        )
        if use_cont_eb:
            from .continuous import run_continuous_de

            cont_kw: dict[str, Any] = {}
            for _k in (
                "c_huber",
                "eb_robust",
                "eb_trend",
                "lfc_threshold",
                "gamma_scale",
                "mu_scale_shift",
                "normalization",
                "weights",
                "n_threads",
            ):
                if _k in call_kw:
                    cont_kw[_k] = call_kw.pop(_k)
            if call_kw:
                raise TypeError(
                    f"run_proteomics_dataframe(..., mnar=False, eb_moderate=True) received unsupported kwargs: {sorted(call_kw)}"
                )
            res = run_continuous_de(
                Y,
                des["X"],
                c_vec,
                clusters=None,
                fdr_method=fdr_method,
                ortho_multi=ortho_multi,
                compute_omnibus=False,
                **cont_kw,
            )
            out = dict(res)
            out["converged"] = np.asarray(out["testable"], dtype=bool).copy()
        else:
            res = run_tmt_plex_proteomics(
                Y,
                des["X"],
                c_vec,
                plex_ids=cl_arr,
                **call_kw,
            )
            out = dict(res)
        if ret_ev and "donor_evidence" not in out:
            Y_ev = Y
            if out.get("normalization") == "mode" and out.get("mode_shifts") is not None:
                Y_ev = Y - np.asarray(out["mode_shifts"], dtype=np.float64)[None, :]
            if use_cont_eb and "weights" in cont_kw and cont_kw["weights"] is not None:
                w_ev = np.asarray(cont_kw["weights"], dtype=np.float64)
                if w_ev.ndim == 1 and w_ev.shape == (Y_ev.shape[1],):
                    Y_ev = np.where(w_ev[None, :] > 0.0, Y_ev, np.nan)
                elif w_ev.shape == Y_ev.shape:
                    Y_ev = np.where(w_ev > 0.0, Y_ev, np.nan)
            out["donor_evidence"] = build_proteomics_donor_evidence(
                Y_ev,
                des["X"],
                c_vec,
                feature_ids=fids_str,
                sample_ids=sids_str,
                clusters=cl_arr,
            )

    if "testable" not in out and "valid_protein" in out:
        t_bool = np.asarray(out["valid_protein"], dtype=bool).copy()
        if "converged" in out:
            t_bool &= np.asarray(out["converged"], dtype=bool)
        p_raw_p = out.get("p_raw")
        se_p = out.get("se_log2", out.get("se_cr2_log2"))
        if p_raw_p is not None:
            p_f = np.asarray(p_raw_p, dtype=np.float64)
            t_bool &= np.isfinite(p_f)
            if se_p is not None:
                s_f = np.asarray(se_p, dtype=np.float64)
                t_bool &= np.isfinite(s_f) & ~((s_f >= 1e6 - 1.0) & (p_f >= 1.0 - 1e-12))
        out["testable"] = t_bool
    if "valid_protein" not in out and "testable" in out:
        out["valid_protein"] = np.asarray(out["testable"], dtype=bool)
    out.setdefault("feature_ids", tuple(fids_str))
    out.setdefault("sample_ids", tuple(sids_str))
    out["column_names"] = des["column_names"]
    out["contrast_vector"] = c_vec
    out["mnar"] = bool(mnar)
    summary_dict = _result_to_columns_dict(out, feature_ids=fids_str)
    out["summary_dict"] = summary_dict
    out["summary"] = _maybe_to_pandas_df(summary_dict)
    return out


def run_perturb_anndata(
    adata: Any,
    *,
    guide_col: str,
    target_col: str,
    nt_label: str | Sequence[str] = "non-targeting",
    covariate_cols: str | Sequence[str] | None = None,
    target: str | Sequence[str] | None = None,
    donor_col: str | None = None,
    layer: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line guide-clustered CRISPR Perturb-seq CR2 on an AnnData or duck-typed object.

    Preserves sparse CSR counts without densification and runs zero-SciPy ``run_perturb_v4_cr2``
    with Leave-One-Guide-Out (LOGO) off-target flagging.

    If ``target`` is a single string (or the dataset contains exactly one non-control target
    when ``target is None``), returns the single ``run_perturb_v4_cr2`` result dict directly.
    When multiple targets are requested or present, returns a mapping with keys
    ``targets``, ``results`` (``dict[str, dict]``), and ``gene_ids``.
    """
    from .plugins.perturb import run_perturb_v4_cr2

    ex = extract_anndata(adata, layer=layer, obs_cols=None, spatial_key=None)
    obs = ex["obs"]
    n_obs = ex["shape"][1]

    for req_col in (guide_col, target_col):
        if req_col not in obs:
            raise KeyError(
                f"Column {req_col!r} not found in adata.obs (available: {sorted(obs.keys())!r})."
            )
    if donor_col is not None and donor_col not in obs:
        raise KeyError(
            f"donor_col={donor_col!r} not found in adata.obs (available: {sorted(obs.keys())!r})."
        )

    guides = obs[guide_col]
    targets_raw = np.asarray([str(x) for x in obs[target_col].tolist()], dtype=object)
    nt_set = {str(nt_label)} if isinstance(nt_label, str) else {str(x) for x in nt_label}
    control_mask = np.asarray([t in nt_set for t in targets_raw.tolist()], dtype=bool)
    if not np.any(control_mask):
        raise ValueError(
            f"No control cells matched nt_label={nt_label!r} in adata.obs[{target_col!r}]."
        )

    donor_ids = obs[donor_col] if donor_col is not None else None
    cov_mat = _extract_covariates_matrix(obs, covariate_cols, n_obs, table_name="adata.obs")
    gene_ids_list = [str(g) for g in ex["gene_ids"]]

    single_mode: bool
    target_list: list[str]
    if isinstance(target, str):
        single_mode = True
        target_list = [target]
    elif target is not None:
        single_mode = False
        target_list = [str(t) for t in target]
        if len(target_list) == 0:
            raise ValueError("target sequence must be non-empty.")
    else:
        seen_t: list[str] = []
        seen_set: set[str] = set()
        for t in targets_raw.tolist():
            if t not in nt_set and t not in ("", "nan", "None", "NA") and t not in seen_set:
                seen_set.add(t)
                seen_t.append(t)
        if len(seen_t) == 0:
            raise ValueError(
                f"No non-control targets found in adata.obs[{target_col!r}] outside nt_label={nt_label!r}."
            )
        target_list = seen_t
        single_mode = len(target_list) == 1

    def _run_one(t_name: str) -> dict[str, Any]:
        t_mask = np.asarray([x == t_name for x in targets_raw.tolist()], dtype=bool)
        if not np.any(t_mask):
            raise ValueError(f"Target {t_name!r} has zero cells in adata.obs[{target_col!r}].")
        res_t = run_perturb_v4_cr2(
            ex["counts"],
            guides,
            t_mask,
            control_mask,
            donor_ids=donor_ids,
            gene_ids=gene_ids_list,
            covariates=cov_mat,
            **kwargs,
        )
        out_t = dict(res_t)
        out_t.setdefault("gene_ids", tuple(gene_ids_list))
        out_t["target"] = t_name
        out_t["nt_label"] = nt_label
        return out_t

    if single_mode:
        return _run_one(target_list[0])

    results_by_target = {t: _run_one(t) for t in target_list}
    return {
        "targets": tuple(target_list),
        "results": results_by_target,
        "gene_ids": tuple(gene_ids_list),
        "nt_label": nt_label,
        "guide_col": str(guide_col),
        "target_col": str(target_col),
    }


def _extract_var_column(
    adata: Any,
    n_vars: int,
    candidates: Sequence[str],
    *,
    label: str,
) -> np.ndarray | None:
    var_tbl = getattr(adata, "var", None)
    if var_tbl is None:
        return None
    var_dict = _extract_table_columns(var_tbl, n_vars, None, table_name=label)
    lower_map = {k.lower(): k for k in var_dict}
    for cand in candidates:
        if cand in var_dict:
            return var_dict[cand]
        if cand.lower() in lower_map:
            return var_dict[lower_map[cand.lower()]]
    return None


def _parse_ucsc_peak_coords(
    peak_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    chroms: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    for pid in peak_ids:
        m = _UCSC_PEAK_RE.match(str(pid).strip())
        if m is None:
            return None
        chroms.append(m.group(1))
        starts.append(float(m.group(2)))
        ends.append(float(m.group(3)))
    return np.asarray(chroms, dtype=object), np.asarray(starts, dtype=np.float64), np.asarray(ends, dtype=np.float64)


def _normalize_peak_gene_pairs(pairs: Any) -> list[tuple[str, str]]:
    """Parse explicit peak_gene_pairs from list of tuples, dict, or DataFrame."""
    if isinstance(pairs, Mapping):
        p_col = next((k for k in ("peak_id", "peak", "peaks") if k in pairs), None)
        g_col = next((k for k in ("gene_id", "gene", "genes") if k in pairs), None)
        if p_col is None or g_col is None:
            raise ValueError(
                "peak_gene_pairs mapping must contain ('peak_id'/'peak') and ('gene_id'/'gene') keys."
            )
        p_vals = [str(x) for x in np.asarray(pairs[p_col]).tolist()]
        g_vals = [str(x) for x in np.asarray(pairs[g_col]).tolist()]
        if len(p_vals) != len(g_vals):
            raise ValueError("peak_gene_pairs peak and gene arrays must have identical length.")
        return list(zip(p_vals, g_vals))

    if hasattr(pairs, "columns") and hasattr(pairs, "__getitem__"):
        cols = [str(c) for c in pairs.columns]
        p_col = next((c for c in ("peak_id", "peak", "peaks") if c in cols), None)
        g_col = next((c for c in ("gene_id", "gene", "genes") if c in cols), None)
        if p_col is None or g_col is None:
            raise ValueError(
                "peak_gene_pairs DataFrame must contain ('peak_id'/'peak') and ('gene_id'/'gene') columns."
            )
        p_raw = pairs[p_col].to_numpy() if hasattr(pairs[p_col], "to_numpy") else np.asarray(pairs[p_col])
        g_raw = pairs[g_col].to_numpy() if hasattr(pairs[g_col], "to_numpy") else np.asarray(pairs[g_col])
        return [(str(p), str(g)) for p, g in zip(p_raw.tolist(), g_raw.tolist())]

    out: list[tuple[str, str]] = []
    for item in pairs:
        if isinstance(item, str) and "->" in item:
            p, g = item.split("->", 1)
            out.append((p.strip(), g.strip()))
        elif isinstance(item, Sequence) and len(item) == 2:
            out.append((str(item[0]), str(item[1])))
        else:
            raise ValueError(
                f"Unsupported peak_gene_pairs entry {item!r}; expected (peak_id, gene_id) or 'peak->gene'."
            )
    return out


def _subset_multiome_result(res: dict[str, Any], keep_idx: np.ndarray) -> dict[str, Any]:
    """Slice a run_multiome_peak_gene_cr2 result dictionary and its DonorEvidence to keep_idx."""
    from .exact_inference import DonorEvidence
    from .inference import bh_adjust

    n_orig = int(res["n_pairs"])
    idx = np.asarray(keep_idx, dtype=np.int64)
    n_new = int(idx.size)
    out = dict(res)

    pair_keys_arr = (
        "peak_idx", "gene_idx", "distance_bp", "abs_distance_bp", "testable",
        "beta", "se_cr2", "t_stat", "df_bm", "p_cr2", "p_spa", "p_exact", "p_rand",
        "overlap_ratio", "max_leverage", "J_denom", "bg_n_used", "bg_n_exact_stratum",
        "p_trans_emp", "bg_mean_t", "bg_sd_t", "bg_z_mean", "bg_inflation_sd",
        "bg_z_calibrated", "p_trans_z_cal", "crispri_tested", "crispri_lfc",
        "crispri_p", "crispri_concordant", "p_iut_causal", "q_iut_causal",
    )
    for k in pair_keys_arr:
        v = res.get(k)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n_orig:
            out[k] = v[idx]

    pair_keys_tup = ("peak_ids", "gene_ids", "pair_ids", "chrom", "untestable_reason", "exact_method")
    for k in pair_keys_tup:
        v = res.get(k)
        if isinstance(v, (tuple, list)) and len(v) == n_orig:
            out[k] = tuple(v[int(i)] for i in idx.tolist())

    out["n_pairs"] = n_new
    testable_sub = np.asarray(out["testable"], dtype=bool)
    out["n_testable"] = int(np.sum(testable_sub))

    p_sub = np.asarray(out["p_cr2"], dtype=np.float64)
    q_bh_sub = bh_adjust(np.where(testable_sub, p_sub, np.nan))
    out["q_bh"] = np.where(testable_sub, q_bh_sub, np.nan)
    # Benjamini-Yekutieli correction over testable subset
    n_t = int(np.sum(testable_sub))
    if n_t > 0:
        c_m = float(np.sum(1.0 / np.arange(1, n_t + 1, dtype=np.float64)))
        out["q_by"] = np.where(testable_sub, np.minimum(1.0, q_bh_sub * c_m), np.nan)
    else:
        out["q_by"] = np.full(n_new, np.nan, dtype=np.float64)

    p_tr = np.asarray(out["p_trans_emp"], dtype=np.float64)
    ok_tr = testable_sub & np.isfinite(p_tr)
    out["q_trans_bh"] = np.where(ok_tr, bh_adjust(np.where(ok_tr, p_tr, np.nan)), np.nan)

    p_iut = np.asarray(out.get("p_iut_causal", np.full(n_new, np.nan)), dtype=np.float64)
    ok_iut = testable_sub & np.isfinite(p_iut)
    out["q_iut_causal"] = np.where(ok_iut, bh_adjust(np.where(ok_iut, p_iut, np.nan)), np.nan)

    ev = res.get("evidence")
    if isinstance(ev, DonorEvidence):
        new_ev = DonorEvidence(
            donor_ids=ev.donor_ids,
            orth_scores=np.ascontiguousarray(ev.orth_scores[:, idx], dtype=np.float64),
            feature_ids=tuple(ev.feature_ids[int(i)] for i in idx.tolist()),
            n_obs=ev.n_obs,
            beta_d=(None if ev.beta_d is None else np.ascontiguousarray(ev.beta_d[:, idx], dtype=np.float64)),
            precision_d=(
                None if ev.precision_d is None else np.ascontiguousarray(ev.precision_d[:, idx], dtype=np.float64)
            ),
            design_type=ev.design_type,
            arm_labels=ev.arm_labels,
            modality=ev.modality,
            metadata=dict(ev.metadata),
        )
        out["evidence"] = new_ev
        out["donor_evidence"] = new_ev

    return out


def run_multiome_mudata(
    mdata: Any,
    *,
    donor_col: str,
    cell_type_col: str | None = None,
    peak_gene_pairs: Any | None = None,
    rna_key: str | None = None,
    atac_key: str | None = None,
    layer_rna: str | None = None,
    layer_atac: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line donor-clustered scATAC + scRNA cis-regulatory peak-to-gene linkage on MuData.

    Aligns paired cells by barcode without densifying sparse CSR/CSC count matrices,
    reads genomic coordinates from ``rna.var`` / ``atac.var`` (or UCSC peak IDs / explicit
    ``peak_gene_pairs``), and delegates to ``run_multiome_peak_gene_cr2`` under strict
    zero-SciPy execution.
    """
    from .plugins.multiome import run_multiome_peak_gene_cr2

    if hasattr(mdata, "mod") and isinstance(getattr(mdata, "mod"), Mapping):
        mod_map: Mapping[str, Any] = mdata.mod
        top_obs = getattr(mdata, "obs", None)
        top_obs_names = getattr(mdata, "obs_names", None)
    elif isinstance(mdata, Mapping):
        mod_map = mdata
        top_obs = None
        top_obs_names = None
    else:
        raise TypeError("mdata must be a MuData object with `.mod` or a dict mapping modality names to AnnData.")

    avail_mods = list(mod_map.keys())
    lower_mods = {str(k).lower(): k for k in avail_mods}

    if rna_key is None:
        r_key = next((lower_mods[c] for c in ("rna", "gex", "gene_expression") if c in lower_mods), None)
        if r_key is None:
            raise KeyError(
                f"Could not auto-detect RNA modality in mdata (available: {avail_mods!r}); pass rna_key=..."
            )
    else:
        if rna_key not in mod_map:
            raise KeyError(f"rna_key={rna_key!r} not found in mdata (available: {avail_mods!r}).")
        r_key = rna_key

    if atac_key is None:
        a_key = next((lower_mods[c] for c in ("atac", "peaks", "chromatin") if c in lower_mods), None)
        if a_key is None:
            raise KeyError(
                f"Could not auto-detect ATAC modality in mdata (available: {avail_mods!r}); pass atac_key=..."
            )
    else:
        if atac_key not in mod_map:
            raise KeyError(f"atac_key={atac_key!r} not found in mdata (available: {avail_mods!r}).")
        a_key = atac_key

    rna_ad = mod_map[r_key]
    atac_ad = mod_map[a_key]
    ex_rna = extract_anndata(rna_ad, layer=layer_rna, obs_cols=None, spatial_key=None)
    ex_atac = extract_anndata(atac_ad, layer=layer_atac, obs_cols=None, spatial_key=None)

    # Align paired single cells on shared obs_names without densifying sparse counts
    rna_bc = [id_key(v) for v in identifier_values(ex_rna["cell_ids"], f"{r_key}.obs_names")]
    atac_bc = [id_key(v) for v in identifier_values(ex_atac["cell_ids"], f"{a_key}.obs_names")]
    if len(set(rna_bc)) != len(rna_bc):
        raise ValueError(f"Modality {r_key!r} contains duplicate cell barcodes in obs_names.")
    if len(set(atac_bc)) != len(atac_bc):
        raise ValueError(f"Modality {a_key!r} contains duplicate cell barcodes in obs_names.")
    atac_pos = {k: i for i, k in enumerate(atac_bc)}
    rna_keep: list[int] = []
    atac_keep: list[int] = []
    shared_bc_keys: list[tuple[Any, ...]] = []
    for i, bk in enumerate(rna_bc):
        j = atac_pos.get(bk)
        if j is not None:
            rna_keep.append(i)
            atac_keep.append(j)
            shared_bc_keys.append(bk)
    if len(rna_keep) == 0:
        raise ValueError("Zero shared cell barcodes found between RNA and ATAC modalities.")

    rna_idx_arr = np.asarray(rna_keep, dtype=np.int64)
    atac_idx_arr = np.asarray(atac_keep, dtype=np.int64)
    rna_counts = _subset_columns(ex_rna["counts"], rna_idx_arr)
    atac_counts = _subset_columns(ex_atac["counts"], atac_idx_arr)

    top_obs_dict: dict[str, np.ndarray] = {}
    top_pos: dict[tuple[Any, ...], int] = {}
    if top_obs is not None:
        n_top, top_idx = _table_len_and_index(top_obs, table_name="mdata.obs")
        top_obs_dict = _extract_table_columns(top_obs, n_top, None, table_name="mdata.obs")
        if top_obs_names is not None:
            t_names = np.asarray(
                top_obs_names.to_numpy() if hasattr(top_obs_names, "to_numpy") else list(top_obs_names)
            )
        elif top_idx is not None:
            t_names = top_idx
        else:
            t_names = None
        if t_names is not None and t_names.shape[0] == n_top:
            top_pos = {id_key(v): i for i, v in enumerate(identifier_values(t_names, "mdata.obs_names"))}

    def _resolve_cell_col(col: str) -> np.ndarray:
        if col in ex_rna["obs"]:
            vals_r = ex_rna["obs"][col][rna_idx_arr]
            if col in ex_atac["obs"]:
                vals_a = ex_atac["obs"][col][atac_idx_arr]
                if [str(x) for x in vals_r.tolist()] != [str(x) for x in vals_a.tolist()]:
                    raise ValueError(
                        f"Column {col!r} disagrees between {r_key}.obs and {a_key}.obs on shared cells."
                    )
            return vals_r
        if col in ex_atac["obs"]:
            return ex_atac["obs"][col][atac_idx_arr]
        if col in top_obs_dict and top_pos and all(bk in top_pos for bk in shared_bc_keys):
            t_idx = np.asarray([top_pos[bk] for bk in shared_bc_keys], dtype=np.int64)
            return top_obs_dict[col][t_idx]
        raise KeyError(
            f"Column {col!r} not found in {r_key}.obs, {a_key}.obs, or mdata.obs."
        )

    donor_ids = _resolve_cell_col(donor_col)
    cell_states = _resolve_cell_col(cell_type_col) if cell_type_col is not None else None

    gene_ids_list = [str(g) for g in ex_rna["gene_ids"]]
    peak_ids_list = [str(p) for p in ex_atac["gene_ids"]]
    G = len(gene_ids_list)
    M = len(peak_ids_list)

    call_kw = dict(kwargs)
    gene_chrom = call_kw.pop("gene_chrom", None)
    gene_tss = call_kw.pop("gene_tss", None)
    peak_chrom = call_kw.pop("peak_chrom", None)
    peak_start = call_kw.pop("peak_start", None)
    peak_end = call_kw.pop("peak_end", None)
    peak_gc = call_kw.pop("peak_gc", None)

    if gene_chrom is None:
        gene_chrom = _extract_var_column(rna_ad, G, ("chrom", "chr", "seqnames", "chromosome"), label=f"{r_key}.var")
    if gene_tss is None:
        gene_tss = _extract_var_column(rna_ad, G, ("tss", "gene_tss", "start", "tx_start"), label=f"{r_key}.var")
    if peak_chrom is None:
        peak_chrom = _extract_var_column(atac_ad, M, ("chrom", "chr", "seqnames", "chromosome"), label=f"{a_key}.var")
    if peak_start is None:
        peak_start = _extract_var_column(atac_ad, M, ("start", "peak_start", "chromStart"), label=f"{a_key}.var")
    if peak_end is None:
        peak_end = _extract_var_column(atac_ad, M, ("end", "peak_end", "chromEnd"), label=f"{a_key}.var")
    if peak_gc is None:
        peak_gc = _extract_var_column(atac_ad, M, ("gc", "peak_gc", "gc_content"), label=f"{a_key}.var")

    if peak_chrom is None or peak_start is None or peak_end is None:
        parsed_ucsc = _parse_ucsc_peak_coords(peak_ids_list)
        if parsed_ucsc is not None:
            if peak_chrom is None:
                peak_chrom = parsed_ucsc[0]
            if peak_start is None:
                peak_start = parsed_ucsc[1]
            if peak_end is None:
                peak_end = parsed_ucsc[2]

    req_pairs: list[tuple[str, str]] | None = None
    used_synthetic_coords = False
    if peak_gene_pairs is not None:
        req_pairs = _normalize_peak_gene_pairs(peak_gene_pairs)
        if len(req_pairs) == 0:
            raise ValueError("peak_gene_pairs must be non-empty when provided.")
        peak_map = {pid: i for i, pid in enumerate(peak_ids_list)}
        gene_map = {gid: i for i, gid in enumerate(gene_ids_list)}
        for pid, gid in req_pairs:
            if pid not in peak_map:
                raise KeyError(f"Peak {pid!r} from peak_gene_pairs not found in {a_key}.var_names.")
            if gid not in gene_map:
                raise KeyError(f"Gene {gid!r} from peak_gene_pairs not found in {r_key}.var_names.")

        # If genomic coordinates are absent from .var, assign synthetic connected-component chromosomes
        # strictly for pair dispatch, and disable unidentifiable trans-background & genomic distances
        if any(x is None for x in (gene_chrom, gene_tss, peak_chrom, peak_start, peak_end)):
            used_synthetic_coords = True
            parent = list(range(M + G))

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for pid, gid in req_pairs:
                ra, rb = _find(peak_map[pid]), _find(M + gene_map[gid])
                if ra != rb:
                    parent[rb] = ra
            comp_id_map: dict[int, str] = {}
            p_chr = np.empty(M, dtype=object)
            g_chr = np.empty(G, dtype=object)
            for p_i in range(M):
                rt = _find(p_i)
                if rt not in comp_id_map:
                    comp_id_map[rt] = f"chr_pair_{len(comp_id_map) + 1}"
                p_chr[p_i] = comp_id_map[rt]
            for g_i in range(G):
                rt = _find(M + g_i)
                if rt not in comp_id_map:
                    comp_id_map[rt] = f"chr_pair_{len(comp_id_map) + 1}"
                g_chr[g_i] = comp_id_map[rt]
            peak_chrom = p_chr
            peak_start = np.full(M, 1000.0, dtype=np.float64)
            peak_end = np.full(M, 1500.0, dtype=np.float64)
            gene_chrom = g_chr
            gene_tss = np.full(G, 1250.0, dtype=np.float64)
            call_kw["n_bg_peaks"] = 0
        else:
            # Ensure window_bp covers every requested same-chromosome pair
            p_mid = 0.5 * (np.asarray(peak_start, dtype=np.float64) + np.asarray(peak_end, dtype=np.float64))
            g_t = np.asarray(gene_tss, dtype=np.float64)
            max_dist = float(call_kw.get("window_bp", 250000))
            for pid, gid in req_pairs:
                pi, gi = peak_map[pid], gene_map[gid]
                if str(peak_chrom[pi]) != str(gene_chrom[gi]):
                    raise ValueError(
                        f"Requested pair ({pid!r}, {gid!r}) lies on different chromosomes "
                        f"({peak_chrom[pi]!r} vs {gene_chrom[gi]!r})."
                    )
                max_dist = max(max_dist, abs(float(p_mid[pi]) - float(g_t[gi])) + 1.0)
            call_kw["window_bp"] = max_dist

    if any(x is None for x in (gene_chrom, gene_tss, peak_chrom, peak_start, peak_end)):
        raise ValueError(
            "Genomic coordinates (gene chrom/tss and peak chrom/start/end) must be present in "
            "rna.var / atac.var, passed via kwargs, or supplied via explicit peak_gene_pairs."
        )

    res = run_multiome_peak_gene_cr2(
        rna_counts,
        atac_counts,
        donor_ids,
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        cell_states=cell_states,
        gene_ids=gene_ids_list,
        peak_ids=peak_ids_list,
        peak_gc=peak_gc,
        **call_kw,
    )

    out = dict(res)
    if req_pairs is not None:
        pair_pos = {
            (str(p), str(g)): i for i, (p, g) in enumerate(zip(out["peak_ids"], out["gene_ids"]))
        }
        keep_indices: list[int] = []
        for pid, gid in req_pairs:
            pos = pair_pos.get((pid, gid))
            if pos is None:
                raise ValueError(
                    f"Requested cis pair ({pid!r}, {gid!r}) was not enumerated within window_bp."
                )
            keep_indices.append(pos)
        out = _subset_multiome_result(out, np.asarray(keep_indices, dtype=np.int64))

    if used_synthetic_coords:
        n_p_out = int(out["n_pairs"])
        out["distance_bp"] = np.full(n_p_out, np.nan, dtype=np.float64)
        out["abs_distance_bp"] = np.full(n_p_out, np.nan, dtype=np.float64)
        out["chrom"] = tuple("unassigned" for _ in range(n_p_out))
        out["bg_n_used"] = np.zeros(n_p_out, dtype=np.int64)
        out["bg_n_exact_stratum"] = np.zeros(n_p_out, dtype=np.int64)
        out["p_trans_emp"] = np.full(n_p_out, np.nan, dtype=np.float64)
        out["q_trans_bh"] = np.full(n_p_out, np.nan, dtype=np.float64)
        out["synthetic_coordinates"] = True
    else:
        out["synthetic_coordinates"] = False

    out["rna_key"] = str(r_key)
    out["atac_key"] = str(a_key)
    out["donor_col"] = str(donor_col)
    out["cell_type_col"] = str(cell_type_col) if cell_type_col is not None else None
    return out


def run_splicing_counts(
    counts_k: Any,
    counts_n: Any | None,
    design_df: Any,
    formula: str,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float],
    *,
    intron_cluster_ids: Sequence[Any] | np.ndarray | None = None,
    cluster_ids: Sequence[Any] | np.ndarray | None = None,
    donor_col: str | None = None,
    method: str = "auto",
    reference_levels: Mapping[str, Any] | None = None,
    orientation: str = "auto",
    allow_positional: bool = False,
    return_donor_evidence: bool = True,
    feature_ids: Sequence[Any] | None = None,
    sample_ids: Sequence[Any] | None = None,
    phi: Any | None = None,
    fdr_method: str = "bh",
    ortho_multi: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """1-line alternative splicing / DTU inference from inclusion/total count tables and design metadata.

    Automatically aligns sample columns across ``counts_k``, ``counts_n`` (optional when
    ``intron_cluster_ids`` / ``cluster_ids`` is supplied for ``method="ql_cm"``), and ``design_df``,
    builds the Wilkinson design matrix and contrast, and delegates to ``run_splicing_de``.
    When ``method="auto"``, selects ``"ql_cm"`` if ``intron_cluster_ids`` / ``cluster_ids`` is
    provided and ``"ql_bb"`` otherwise (both emitting ``donor_evidence`` for Layer 2 receipts).

    A numeric phi (scalar or one per event or intron group in first-seen
    order) selects the fixed-dispersion profile and donor CR2 guard used by
    native R. Leave phi unset for trend fitting, empirical Bayes and tail guards.

    Notes
    -----
    - ``intron_cluster_ids`` (alias ``cluster_ids``) specifies per-feature intron cluster IDs
      (length ``E``, number of junctions/isoforms) used exclusively by ``method="ql_cm"``.
    - Sample/donor/patient clusters MUST be passed via ``donor_col="..."`` (a column in
      ``design_df``) or ``(1 | donor)`` in ``formula``, NOT via ``cluster_ids``. Passing
      ``cluster_ids`` with ``method="ql_bb"`` or ``method="huber_bb"`` raises ``ValueError``.
    """
    if str(fdr_method).strip().lower() != "bh":
        raise ValueError(
            f"run_splicing_counts currently supports fdr_method='bh' only (got {fdr_method!r}); "
            "use run_de_dataframe / run_de for fdr_method='ihw' or 'np_lfdr'."
        )
    if str(ortho_multi).strip().lower() not in ("off", "auto"):
        raise ValueError(
            f"run_splicing_counts does not support ortho_multi={ortho_multi!r}; "
            "OrthoMulti v2.1 is supported on count-DE multi-contrast workflows (run_de_dataframe / run_de)."
        )

    from .plugins.splicing import run_splicing_de

    if intron_cluster_ids is not None and cluster_ids is not None:
        raise ValueError(
            "Pass at most one of `intron_cluster_ids` or `cluster_ids` (both specify per-feature "
            "intron clusters for method='ql_cm'; pass sample/donor clusters via `donor_col=...` "
            "or `(1 | donor)` in `formula`)."
        )
    intron_cl = intron_cluster_ids if intron_cluster_ids is not None else cluster_ids

    spec_spl = parse_formula(formula)
    req_spl_cols: list[str] = list(spec_spl.variables)
    if spec_spl.cluster_var is not None and spec_spl.cluster_var not in req_spl_cols:
        req_spl_cols.append(spec_spl.cluster_var)
    if donor_col is not None and donor_col not in req_spl_cols:
        req_spl_cols.append(donor_col)
    n_des, des_idx = _table_len_and_index(design_df, table_name="design_df")
    des_cols = _extract_table_columns(design_df, n_des, req_spl_cols, table_name="design_df")
    if donor_col is not None:
        _validate_nonmissing_obs_array(des_cols[donor_col], f"design_df[{donor_col!r}]")

    k_mat, feat_ids, samp_ids, meta_perm = _extract_feature_sample_matrix(
        counts_k,
        n_samples=n_des,
        sample_index=des_idx,
        orientation=orientation,
        name="counts_k",
        allow_positional=allow_positional,
    )
    des_aligned = {k: v[meta_perm] for k, v in des_cols.items()} if meta_perm is not None else des_cols

    k_fkeys = [id_key(v) for v in identifier_values(feat_ids, "counts_k.feature_ids")]
    k_fstrs = [str(f) for f in feat_ids]
    if len(set(k_fkeys)) != len(k_fkeys) or len(set(k_fstrs)) != len(k_fstrs):
        raise ValueError("counts_k contains duplicate feature identifiers; feature IDs must be unique.")

    def _is_feat_keyed_mapping(tbl: Any, n_rows: int, extracted_fkeys: list[tuple[Any, ...]]) -> bool:
        if not isinstance(tbl, Mapping) or len(tbl) != n_rows:
            return False
        t_keys = [id_key(k) for k in tbl.keys()]
        return t_keys == extracted_fkeys

    def _has_explicit_feature_labels(tbl: Any, n_rows: int, extracted_fkeys: list[tuple[Any, ...]]) -> bool:
        if hasattr(tbl, "columns") and hasattr(tbl, "index") and not isinstance(tbl, Mapping):
            return True
        return _is_feat_keyed_mapping(tbl, n_rows, extracted_fkeys)

    k_is_feat_dict = _is_feat_keyed_mapping(counts_k, k_mat.shape[0], k_fkeys)
    k_has_samp_labels = (
        (hasattr(counts_k, "columns") and hasattr(counts_k, "index") and not isinstance(counts_k, Mapping))
        or (des_idx is not None)
        or (isinstance(counts_k, Mapping) and not k_is_feat_dict)
    )

    n_mat: np.ndarray | None = None
    if counts_n is not None:
        n_raw, n_feat_ids, n_samp_ids, _ = _extract_feature_sample_matrix(
            counts_n,
            n_samples=n_des,
            sample_index=(samp_ids if k_has_samp_labels else None),
            orientation=orientation,
            name="counts_n",
            allow_positional=allow_positional,
        )
        if n_raw.shape != k_mat.shape:
            raise ValueError(
                f"counts_n shape {n_raw.shape} must match counts_k shape {k_mat.shape}."
            )
        # Validate uniqueness and align counts_n columns if sample order differed from counts_k
        k_skeys = [id_key(v) for v in identifier_values(samp_ids, "counts_k.sample_ids")]
        n_skeys = [id_key(v) for v in identifier_values(n_samp_ids, "counts_n.sample_ids")]
        if len(set(n_skeys)) != len(n_skeys):
            raise ValueError("counts_n contains duplicate sample identifiers.")
        if k_has_samp_labels and n_skeys != k_skeys:
            if set(n_skeys) == set(k_skeys):
                n_spos = {k: i for i, k in enumerate(n_skeys)}
                n_raw = np.ascontiguousarray(n_raw[:, [n_spos[k] for k in k_skeys]], dtype=np.float64)
            elif not allow_positional:
                raise ValueError(
                    "Sample IDs in counts_n do not match counts_k; align sample labels "
                    "or pass `allow_positional=True`."
                )
        # Validate uniqueness and align feature rows ONLY when counts_n has explicit feature labels
        n_fkeys = [id_key(v) for v in identifier_values(n_feat_ids, "counts_n.feature_ids")]
        k_has_feat = _has_explicit_feature_labels(counts_k, k_mat.shape[0], k_fkeys)
        n_has_feat = _has_explicit_feature_labels(counts_n, n_raw.shape[0], n_fkeys)
        if n_has_feat:
            n_fstrs = [str(f) for f in n_feat_ids]
            if len(set(n_fkeys)) != len(n_fkeys) or len(set(n_fstrs)) != len(n_fstrs):
                raise ValueError("counts_n contains duplicate feature identifiers; feature IDs must be unique.")
            if k_has_feat and n_fkeys != k_fkeys:
                if set(n_fkeys) == set(k_fkeys):
                    n_fpos = {k: i for i, k in enumerate(n_fkeys)}
                    n_raw = np.ascontiguousarray(n_raw[[n_fpos[k] for k in k_fkeys], :], dtype=np.float64)
                elif not allow_positional:
                    raise ValueError(
                        "Feature IDs in counts_n do not match counts_k; align feature labels "
                        "or pass `allow_positional=True`."
                    )
        n_mat = n_raw

    des = design_from_formula(
        formula,
        des_aligned,
        contrast=contrast,
        reference_levels=reference_levels,
        _snap_clusters=(des_aligned[donor_col] if donor_col is not None else None),
    )
    c_vec = des["contrast_vector"]
    if c_vec is None:
        raise ValueError(
            "A contrast must be specified via `contrast=...` (column name, tuple (var, case, ref), or weight dict)."
        )

    donor_clusters = des_aligned[donor_col] if donor_col is not None else des["clusters"]
    method_use = ("ql_cm" if intron_cl is not None else "ql_bb") if method == "auto" else str(method)
    if intron_cl is not None:
        intron_cl_arr = np.asarray(intron_cl)
        if intron_cl_arr.ndim != 1:
            raise ValueError(
                f"intron_cluster_ids / cluster_ids must be 1D with length E={k_mat.shape[0]}, "
                f"got shape {intron_cl_arr.shape}."
            )
        n_icl = int(intron_cl_arr.shape[0])
        if method_use != "ql_cm":
            hint = (
                f" Got length {n_icl} == N={n_des} (number of samples, while E={k_mat.shape[0]} features); "
                "did you mean to pass sample/donor clusters via `donor_col='...'` (or `(1 | donor)` in `formula`)?"
                if (n_icl == n_des and n_icl != k_mat.shape[0])
                else " Pass sample/donor clusters via `donor_col='...'` (or `(1 | donor)` in `formula`) instead."
            )
            raise ValueError(
                f"`intron_cluster_ids` / `cluster_ids` is only used by method='ql_cm' (not method={method_use!r}).{hint}"
            )
        if n_icl != k_mat.shape[0]:
            hint = (
                f" Got length {n_icl} == N={n_des} (number of samples); "
                "if these are sample/donor cluster IDs, pass `donor_col='...'` (or `(1 | donor)` in `formula`) "
                "instead of `cluster_ids`."
                if n_icl == n_des
                else ""
            )
            raise ValueError(
                f"`intron_cluster_ids` / `cluster_ids` must have length E={k_mat.shape[0]} matching counts_k rows, "
                f"got {n_icl}.{hint}"
            )
        if (
            cluster_ids is not None
            and intron_cluster_ids is None
            and method == "auto"
            and counts_n is not None
            and n_icl == n_des == k_mat.shape[0]
        ):
            raise ValueError(
                f"Ambiguous `cluster_ids` of length {n_icl} when E == N == {n_des} with `counts_n` supplied "
                "and `method='auto'`. Pass `intron_cluster_ids=...` with `method='ql_cm'` for per-feature "
                "intron clusters, or pass `donor_col='...'` with `method='ql_bb'` for sample/donor clusters."
            )

    if feature_ids is not None:
        if len(feature_ids) != k_mat.shape[0]:
            raise ValueError(f"`feature_ids` length ({len(feature_ids)}) must match E={k_mat.shape[0]}.")
        feat_ids = np.asarray(feature_ids, dtype=object)
    if sample_ids is not None:
        if len(sample_ids) != k_mat.shape[1]:
            raise ValueError(f"`sample_ids` length ({len(sample_ids)}) must match N={k_mat.shape[1]}.")
        samp_ids = np.asarray(sample_ids, dtype=object)

    fids_str = [str(f) for f in feat_ids]
    if donor_clusters is not None:
        u_donors, _ = factor_ids(donor_clusters, "donor_col")
        dids_str = [str(d) for d in u_donors]
    else:
        dids_str = [str(s) for s in samp_ids]

    if phi is not None:
        from ._marginal import fixed_splicing
        res = fixed_splicing(k_mat, n_mat, des["X"], c_vec, method_use, intron_cl,
                             donor_clusters, fids_str, samp_ids, return_donor_evidence,
                             phi, **kwargs)
    else:
        res = run_splicing_de(
            k_mat,
            n_mat,
            des["X"],
            c_vec,
            clusters=donor_clusters,
            cluster_ids=intron_cl,
            feature_ids=fids_str,
            donor_ids=dids_str,
            method=method_use,
            return_donor_evidence=return_donor_evidence,
            **kwargs,
        )

    out = dict(res)
    out.setdefault("feature_ids", tuple(fids_str))
    out["sample_ids"] = samp_ids
    out["column_names"] = des["column_names"]
    out["contrast_vector"] = c_vec
    out["method"] = method_use
    return out
