"""Junction-to-Event Builders for recount3_jx and STAR SJ.out.tab inputs.

Zero-pandas implementation using pure Python + NumPy (and optional lazy ``pyarrow.parquet``
column-to-NumPy reads for ``recount3_jx`` parquet files).

Converts raw splice-junction count tables into dense, sample-aligned ``(k_inc, n_tot)``
``float64`` matrices ready to pass directly into :func:`quickmaffs.plugins.splicing.run_splicing_de`.

Supported workflows:
  1. :func:`build_targeted_events_from_recount3_jx` - Targeted mutually exclusive exon
     (``"mxe"``, e.g., *GRIA1-4* Flip/Flop) and cassette exon skipping (``"se"``, e.g.,
     *GABBR1* Ex15 / *GABBR1e*) event matrices from ``recount3_jx`` parquet files.
  2. :func:`build_intron_clusters_from_recount3_jx` - Genome-wide LeafCutter-style
     competing donor/acceptor intron-cluster matrices from ``recount3_jx`` parquet files,
     returning an :class:`EventMetaTable` (or ``pd.DataFrame`` when ``as_dataframe=True``)
     with ``gene_id`` and ``cluster_id`` for ``stageR`` DTU.
  3. :func:`build_events_from_star_sj` - Competing donor/acceptor intron-cluster matrices
     parsed directly from standard 9-column STAR ``SJ.out.tab`` files (plain or ``.gz``)
     using pure Python + NumPy (zero ``pandas``, zero ``pyarrow``).
"""
from __future__ import annotations

import gzip
from collections import defaultdict, namedtuple
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from ._identifiers import factor_ids, id_key, identifier_values


# Canonical GRCh38 recount3_jx coordinates for AMPA Flip/Flop (GRIA1-4) and GABBR1 Ex15 (GABBR1e)
CNS_CANONICAL_EVENT_SPECS: dict[str, dict[str, Any]] = {
    "GRIA1_flip": {
        "type": "mxe",
        "gene_id": "GRIA1",
        "inc_coords": [("chr5", "+", 153770416, 153795475), ("chr5", "+", 153795591, 153802355)],
        "exc_coords": [("chr5", "+", 153770416, 153794620), ("chr5", "+", 153794736, 153802355)],
    },
    "GRIA2_flip": {
        "type": "mxe",
        "gene_id": "GRIA2",
        "inc_coords": [("chr4", "+", 157360144, 157361537), ("chr4", "+", 157361653, 157362798)],
        "exc_coords": [("chr4", "+", 157360144, 157361009), ("chr4", "+", 157361125, 157362798)],
    },
    "GRIA3_flip": {
        "type": "mxe",
        "gene_id": "GRIA3",
        "inc_coords": [("chrX", "+", 123465113, 123480062), ("chrX", "+", 123480178, 123482798)],
        "exc_coords": [("chrX", "+", 123465113, 123465673), ("chrX", "+", 123465789, 123482798)],
    },
    "GRIA4_flip": {
        "type": "mxe",
        "gene_id": "GRIA4",
        "inc_coords": [("chr11", "+", 105933970, 105971913), ("chr11", "+", 105972029, 105974309)],
        "exc_coords": [("chr11", "+", 105933970, 105965946), ("chr11", "+", 105966062, 105974309)],
    },
    "GABBR1e_skip": {
        "type": "se",
        "gene_id": "GABBR1",
        "inc_left_coords": [("chr6", "-", 29609380, 29610923)],
        "inc_right_coords": [("chr6", "-", 29608734, 29609228)],
        "skip_coords": [("chr6", "-", 29608734, 29610923)],
        "target": "skip",
    },
}


# ---------------------------------------------------------------------------
# Lightweight zero-pandas columnar event metadata table
# ---------------------------------------------------------------------------

def _rail_keys(labels):
    """Resolve integer parquet keys and reject ambiguous aliases for one key."""
    keys = np.empty(len(labels), dtype=np.int64)
    seen = {}
    for i, label in enumerate(labels):
        if isinstance(label, (bool, np.bool_)) or not isinstance(label, (str, int, np.integer, float, np.floating)):
            raise ValueError(f"Expected an integer rail_id, got {label!r}.")
        if isinstance(label, (float, np.floating)) and not (np.isfinite(label) and label.is_integer()):
            raise ValueError(f"Expected an integer rail_id, got {label!r}.")
        rail_id = int(label)
        if not -(1 << 63) <= rail_id < (1 << 63):
            raise ValueError(f"rail_id is outside int64 range: {label!r}")
        key = id_key(label)
        if seen.setdefault(rail_id, key) != key:
            raise ValueError(f"Distinct sample_ids resolve to the same integer rail_id {rail_id}.")
        keys[i] = rail_id
    return keys


def _to_py_scalar(val: Any) -> Any:
    return val.item() if isinstance(val, np.generic) else val


class _EventMetaColumn:
    """Thin NumPy-backed column view supporting both array and pandas-Series ergonomics."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @property
    def values(self) -> np.ndarray:
        return self._arr

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def __len__(self) -> int:
        return int(len(self._arr))

    def __iter__(self) -> Iterator[Any]:
        return iter(self._arr)

    def __getitem__(self, idx: Any) -> Any:
        res = self._arr[idx]
        return _EventMetaColumn(res) if isinstance(res, np.ndarray) else _to_py_scalar(res)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if copy is True:
            return np.array(self._arr, dtype=dtype, copy=True)
        return np.asarray(self._arr, dtype=dtype)

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        if copy:
            return np.array(self._arr, dtype=dtype, copy=True)
        return np.asarray(self._arr, dtype=dtype)

    def tolist(self) -> list[Any]:
        return self._arr.tolist()

    def unique(self) -> np.ndarray:
        return factor_ids(self._arr, "metadata")[0] if self._arr.dtype.kind == "O" else np.unique(self._arr)

    def nunique(self) -> int:
        return len(self.unique())

    def min(self) -> Any:
        return _to_py_scalar(np.min(self._arr))

    def max(self) -> Any:
        return _to_py_scalar(np.max(self._arr))

    def sum(self) -> Any:
        return _to_py_scalar(np.sum(self._arr))

    def mean(self) -> Any:
        return _to_py_scalar(np.mean(self._arr))

    def all(self) -> bool:
        return bool(np.all(self._arr))

    def any(self) -> bool:
        return bool(np.any(self._arr))

    def __eq__(self, other: Any) -> np.ndarray:  # type: ignore[override]
        return self._arr == other

    def __ne__(self, other: Any) -> np.ndarray:  # type: ignore[override]
        return self._arr != other

    def __lt__(self, other: Any) -> np.ndarray:
        return self._arr < other

    def __le__(self, other: Any) -> np.ndarray:
        return self._arr <= other

    def __gt__(self, other: Any) -> np.ndarray:
        return self._arr > other

    def __ge__(self, other: Any) -> np.ndarray:
        return self._arr >= other

    def __repr__(self) -> str:
        return f"_EventMetaColumn(len={len(self._arr)}, dtype={self._arr.dtype})"


class _EventMetaGroupBy:
    def __init__(self, col_arr: np.ndarray) -> None:
        self._arr = col_arr

    def size(self) -> _EventMetaColumn:
        if len(self._arr) == 0:
            return _EventMetaColumn(np.empty(0, dtype=np.int64))
        _, codes = factor_ids(self._arr, "grouping column")
        counts = np.bincount(codes)
        return _EventMetaColumn(counts.astype(np.int64, copy=False))


class _EventMetaILoc:
    def __init__(self, table: EventMetaTable) -> None:
        self._table = table

    def __getitem__(self, idx: Any) -> dict[str, Any] | EventMetaTable:
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            return {c: _to_py_scalar(self._table._data[c][i]) for c in self._table._columns}
        sliced = {c: self._table._data[c][idx] for c in self._table._columns}
        return EventMetaTable(sliced, columns=self._table._columns)


class EventMetaTable:
    """Zero-pandas columnar table backed by 1D NumPy arrays.

    Supports both lightweight dict-of-arrays access (``tbl.keys()``, ``tbl["gene_id"]``,
    ``tbl.to_dict("records")``) and common pandas-like inspection patterns
    (``len(tbl)``, ``tbl.iloc[i]``, ``tbl.itertuples(index=False)``, ``tbl.groupby(col).size()``,
    ``tbl[col].nunique()``, ``tbl[col].to_numpy()``), plus optional lazy ``to_dataframe()``.
    """

    def __init__(
        self,
        data: Mapping[str, np.ndarray | Sequence[Any]],
        columns: Sequence[str] | None = None,
    ) -> None:
        cols = list(columns) if columns is not None else list(data.keys())
        self._columns: list[str] = cols
        self._data: dict[str, np.ndarray] = {}
        n_rows: int | None = None
        for c in cols:
            arr = (identifier_values(data[c], c) if c.endswith("_id") and not isinstance(data[c], np.ndarray)
                   else np.asarray(data[c]))
            if n_rows is None:
                n_rows = int(len(arr))
            elif int(len(arr)) != n_rows:
                raise ValueError(f"Column {c!r} length {len(arr)} != expected {n_rows}.")
            self._data[c] = arr
        self._n_rows: int = 0 if n_rows is None else n_rows

    @classmethod
    def empty_with_columns(cls, columns: Sequence[str], dtypes: Mapping[str, Any] | None = None) -> EventMetaTable:
        dt = dtypes or {}
        data = {c: np.empty(0, dtype=dt.get(c, object)) for c in columns}
        return cls(data, columns=columns)

    @property
    def columns(self) -> list[str]:
        return list(self._columns)

    @property
    def shape(self) -> tuple[int, int]:
        return (self._n_rows, len(self._columns))

    @property
    def empty(self) -> bool:
        return self._n_rows == 0

    @property
    def iloc(self) -> _EventMetaILoc:
        return _EventMetaILoc(self)

    def __len__(self) -> int:
        return self._n_rows

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __getitem__(self, key: str) -> _EventMetaColumn:
        return _EventMetaColumn(self._data[key])

    def keys(self) -> list[str]:
        return list(self._columns)

    def values(self) -> list[np.ndarray]:
        return [self._data[c] for c in self._columns]

    def items(self) -> list[tuple[str, np.ndarray]]:
        return [(c, self._data[c]) for c in self._columns]

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._data:
            return _EventMetaColumn(self._data[key])
        return default

    def groupby(self, col: str) -> _EventMetaGroupBy:
        return _EventMetaGroupBy(self._data[col])

    def itertuples(self, index: bool = True, name: str = "EventMetaRow") -> Iterator[Any]:
        fields = (["Index"] + self._columns) if index else list(self._columns)
        RowCls = namedtuple(name, fields)
        col_arrays = [self._data[c] for c in self._columns]
        if index:
            for i in range(self._n_rows):
                yield RowCls(i, *(_to_py_scalar(a[i]) for a in col_arrays))
        else:
            for i in range(self._n_rows):
                yield RowCls(*(_to_py_scalar(a[i]) for a in col_arrays))

    def to_dict(self, orient: str = "columns") -> dict[str, Any] | list[dict[str, Any]]:
        if orient in ("columns", "arrays"):
            return {c: self._data[c].copy() for c in self._columns}
        if orient == "list":
            return {c: self._data[c].tolist() for c in self._columns}
        if orient == "records":
            return [
                {c: _to_py_scalar(self._data[c][i]) for c in self._columns}
                for i in range(self._n_rows)
            ]
        raise ValueError(f"Unsupported orient={orient!r}; expected 'columns', 'list', or 'records'.")

    def to_dataframe(self) -> Any:
        import pandas as pd  # Lazy optional import only when caller explicitly asks for DataFrame

        return pd.DataFrame(self._data, columns=self._columns)

    def __repr__(self) -> str:
        return f"EventMetaTable(rows={self._n_rows}, columns={self._columns})"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_path_list(p: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(p, (str, Path)):
        return [Path(p)]
    return [Path(x) for x in p]


def _norm_coord(coord: Sequence[Any]) -> tuple[str, str, int, int]:
    if len(coord) != 4:
        raise ValueError(f"Expected 4-tuple (chr, strand, start, end), got {coord!r}")
    return (str(coord[0]), str(coord[1]), int(coord[2]), int(coord[3]))


def _normalize_event_specs(
    event_specs: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(event_specs, Mapping):
        return [(str(name), dict(spec)) for name, spec in event_specs.items()]
    out: list[tuple[str, dict[str, Any]]] = []
    for idx, spec in enumerate(event_specs):
        d = dict(spec)
        name = str(d.get("name", f"event_{idx}"))
        out.append((name, d))
    return out


class _UnionFind:
    """Path-compressed union-find for grouping competing junctions sharing 5'/3' splice sites."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _build_splice_clusters(
    chroms: Sequence[str],
    strands: Sequence[str],
    starts: Sequence[int],
    ends: Sequence[int],
) -> np.ndarray:
    """Group junctions sharing a 5' donor (chr, strand, start) or 3' acceptor (chr, strand, end).

    Returns an integer array ``comp_id`` of length ``M`` mapping each junction to its connected
    component root index.
    """
    m = len(chroms)
    uf = _UnionFind(m)
    donor_first: dict[tuple[str, str, int], int] = {}
    acceptor_first: dict[tuple[str, str, int], int] = {}

    for idx in range(m):
        ch = chroms[idx]
        st = strands[idx]
        d_key = (ch, st, int(starts[idx]))
        a_key = (ch, st, int(ends[idx]))
        prev_d = donor_first.get(d_key)
        if prev_d is None:
            donor_first[d_key] = idx
        else:
            uf.union(prev_d, idx)
        prev_a = acceptor_first.get(a_key)
        if prev_a is None:
            acceptor_first[a_key] = idx
        else:
            uf.union(prev_a, idx)

    return np.fromiter((uf.find(i) for i in range(m)), dtype=np.int64, count=m)


def _clean_gene_name(raw: Any, fallback: str) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return fallback
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "na", "."):
        return fallback
    # recount3_jx sometimes stores comma/semicolon-separated gene names; take first non-empty symbol
    for sep in (",", ";"):
        if sep in s:
            parts = [p.strip() for p in s.split(sep) if p.strip()]
            if parts:
                return parts[0]
    return s


def _col_to_i64(col: Any) -> np.ndarray:
    return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.int64)


def _col_to_f64(col: Any) -> np.ndarray:
    return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)


def _map_jx_to_uid(jx_raw: np.ndarray, lut: np.ndarray | None, rmap: dict[int, int] | None) -> np.ndarray:
    if lut is not None:
        max_jx = len(lut) - 1
        in_bounds = (jx_raw >= 0) & (jx_raw <= max_jx)
        uids_mapped = np.full(len(jx_raw), -1, dtype=np.int64)
        uids_mapped[in_bounds] = lut[jx_raw[in_bounds]]
        return uids_mapped
    assert rmap is not None
    return np.fromiter((rmap.get(int(k), -1) for k in jx_raw), dtype=np.int64, count=len(jx_raw))


# ---------------------------------------------------------------------------
# 1. Targeted Event Builder (recount3_jx, zero-pandas Arrow -> NumPy)
# ---------------------------------------------------------------------------

def build_targeted_events_from_recount3_jx(
    features_parquet: str | Path | Sequence[str | Path],
    counts_parquet: str | Path | Sequence[str | Path],
    event_specs: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    sample_ids: Sequence[Any] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Build dense ``(k_inc, n_tot)`` matrices for targeted MXE and SE splicing events from recount3_jx.

    Reads ``pyarrow.parquet`` columns directly into NumPy arrays without ``.to_pandas()``.

    Returns
    -------
    k_inc : ndarray of shape (E, N), float64
    n_tot : ndarray of shape (E, N), float64
    event_names : list[str] of length E
    sample_ids_out : ndarray of length N
    """
    import pyarrow.parquet as pq

    feat_paths = _as_path_list(features_parquet)
    cnt_paths = _as_path_list(counts_parquet)
    if len(feat_paths) != len(cnt_paths) or len(feat_paths) == 0:
        raise ValueError("features_parquet and counts_parquet must have matching non-empty lengths.")

    specs = _normalize_event_specs(event_specs)
    event_names = [name for name, _ in specs]
    E = len(specs)

    coord_to_targets: dict[tuple[str, str, int, int], list[tuple[int, str]]] = defaultdict(list)
    event_types: list[str] = []
    se_targets: list[str] = []

    for e_idx, (name, spec) in enumerate(specs):
        etype = str(spec.get("type", "")).strip().lower()
        if etype == "mxe":
            inc_coords = [_norm_coord(c) for c in spec.get("inc_coords", ())]
            exc_coords = [_norm_coord(c) for c in spec.get("exc_coords", ())]
            if not inc_coords or not exc_coords:
                raise ValueError(f"MXE event {name!r} requires non-empty inc_coords and exc_coords.")
            for c in inc_coords:
                coord_to_targets[c].append((e_idx, "inc"))
            for c in exc_coords:
                coord_to_targets[c].append((e_idx, "exc"))
            event_types.append("mxe")
            se_targets.append("inc")
        elif etype == "se":
            in1_coords = [_norm_coord(c) for c in spec.get("inc_left_coords", ())]
            in2_coords = [_norm_coord(c) for c in spec.get("inc_right_coords", ())]
            skip_coords = [_norm_coord(c) for c in spec.get("skip_coords", ())]
            if not in1_coords or not in2_coords or not skip_coords:
                raise ValueError(
                    f"SE event {name!r} requires non-empty inc_left_coords, inc_right_coords, and skip_coords."
                )
            for c in in1_coords:
                coord_to_targets[c].append((e_idx, "in1"))
            for c in in2_coords:
                coord_to_targets[c].append((e_idx, "in2"))
            for c in skip_coords:
                coord_to_targets[c].append((e_idx, "skip"))
            tgt = str(spec.get("target", spec.get("numerator", "inc"))).strip().lower()
            if tgt not in ("inc", "skip"):
                raise ValueError(f"SE event {name!r} target must be 'inc' or 'skip', got {tgt!r}.")
            event_types.append("se")
            se_targets.append(tgt)
        else:
            raise ValueError(f"Unsupported event type {etype!r} for event {name!r}; expected 'mxe' or 'se'.")

    all_rail_ids_seen: set[int] = set()
    slot_accum: dict[tuple[int, str], dict[int, float]] = defaultdict(lambda: defaultdict(float))
    needed_coords = set(coord_to_targets.keys())
    needed_starts = np.asarray(sorted({c[2] for c in needed_coords}), dtype=np.int64)
    needed_ends = np.asarray(sorted({c[3] for c in needed_coords}), dtype=np.int64)

    for f_path, c_path in zip(feat_paths, cnt_paths):
        ftbl = pq.ParquetFile(f_path).read(
            columns=["jx_row_idx", "chromosome", "strand", "start", "end"],
        )
        start_arr = _col_to_i64(ftbl.column("start"))
        end_arr = _col_to_i64(ftbl.column("end"))
        cand_idx = np.where(np.isin(start_arr, needed_starts) & np.isin(end_arr, needed_ends))[0]

        row_to_targets: dict[int, list[tuple[int, str]]] = {}
        if len(cand_idx) > 0:
            jx_idx_arr = _col_to_i64(ftbl.column("jx_row_idx"))
            chrom_col = ftbl.column("chromosome")
            strand_col = ftbl.column("strand")
            for idx in cand_idx:
                i = int(idx)
                ch = str(chrom_col[i].as_py())
                st = str(strand_col[i].as_py())
                key = (ch, st, int(start_arr[i]), int(end_arr[i]))
                if key in needed_coords:
                    row_to_targets[int(jx_idx_arr[i])] = coord_to_targets[key]
        del ftbl

        if sample_ids is None:
            pf = pq.ParquetFile(c_path)
            for rg in range(pf.num_row_groups):
                rids_col = _col_to_i64(pf.read_row_group(rg, columns=["rail_id"]).column("rail_id"))
                all_rail_ids_seen.update(int(x) for x in np.unique(rids_col))

        if not row_to_targets:
            continue

        matched_ids = sorted(row_to_targets.keys())
        ctbl = pq.read_table(
            c_path,
            columns=["jx_row_idx", "rail_id", "raw_split_reads"],
            filters=[("jx_row_idx", "in", matched_ids)],
        )
        if ctbl.num_rows == 0:
            del ctbl
            continue

        c_jx = _col_to_i64(ctbl.column("jx_row_idx"))
        c_rid = _col_to_i64(ctbl.column("rail_id"))
        c_val = _col_to_f64(ctbl.column("raw_split_reads"))
        del ctbl

        for jx_id, rid, val in zip(c_jx, c_rid, c_val):
            rid_i = int(rid)
            val_f = float(val)
            for e_idx, slot in row_to_targets[int(jx_id)]:
                slot_accum[(e_idx, slot)][rid_i] += val_f

    if sample_ids is not None:
        sample_ids_out = identifier_values(sample_ids, "sample_ids")
        sample_id_keys = _rail_keys(sample_ids_out)
    else:
        sorted_rids = sorted(all_rail_ids_seen)
        sample_ids_out = np.asarray(sorted_rids, dtype=np.int64)
        sample_id_keys = sorted_rids

    N = len(sample_id_keys)
    rid_to_col: dict[int, list[int]] = defaultdict(list)
    for col_i, rid in enumerate(sample_id_keys):
        rid_to_col[rid].append(col_i)

    def _fill_row(e_idx: int, slot: str) -> np.ndarray:
        row = np.zeros(N, dtype=np.float64)
        d = slot_accum.get((e_idx, slot))
        if not d:
            return row
        for rid, val in d.items():
            cols = rid_to_col.get(rid)
            if cols is not None:
                for ci in cols:
                    row[ci] = val
        return row

    k_inc = np.zeros((E, N), dtype=np.float64)
    n_tot = np.zeros((E, N), dtype=np.float64)

    for e_idx in range(E):
        if event_types[e_idx] == "mxe":
            inc_v = _fill_row(e_idx, "inc")
            exc_v = _fill_row(e_idx, "exc")
            k_inc[e_idx] = inc_v
            n_tot[e_idx] = inc_v + exc_v
        else:
            in1_v = _fill_row(e_idx, "in1")
            in2_v = _fill_row(e_idx, "in2")
            skip_v = _fill_row(e_idx, "skip")
            inc_eff = np.rint(0.5 * (in1_v + in2_v))
            n_tot[e_idx] = skip_v + inc_eff
            if se_targets[e_idx] == "skip":
                k_inc[e_idx] = skip_v
            else:
                k_inc[e_idx] = inc_eff

    return (
        np.ascontiguousarray(k_inc, dtype=np.float64),
        np.ascontiguousarray(n_tot, dtype=np.float64),
        event_names,
        sample_ids_out,
    )


# ---------------------------------------------------------------------------
# 2. Genome-Wide Competing Intron-Cluster Builder (recount3_jx, streaming Arrow -> NumPy)
# ---------------------------------------------------------------------------

def build_intron_clusters_from_recount3_jx(
    features_parquet: str | Path | Sequence[str | Path],
    counts_parquet: str | Path | Sequence[str | Path],
    min_total_reads: int = 20,
    min_samples: int = 10,
    max_events: int | None = None,
    sample_ids: Sequence[Any] | np.ndarray | None = None,
    min_cluster_ratio: float = 0.005,
    as_dataframe: bool = False,
) -> tuple[np.ndarray, np.ndarray, EventMetaTable | Any, np.ndarray]:
    """Build LeafCutter-style competing donor/acceptor intron-cluster matrices from recount3_jx.

    Streams ``pyarrow.parquet`` row groups directly into NumPy arrays without ``.to_pandas()``
    copies: Pass 1 accumulates per-junction totals and sample support, clusters & prunes
    competing junctions, and Pass 2 retains only surviving clustered junction triples.

    Returns
    -------
    k_inc : ndarray of shape (E, N), float64
        Junction split-read counts for each event in each sample.
    n_tot : ndarray of shape (E, N), float64
        Total cluster split-read counts for each event's cluster in each sample.
    event_meta : EventMetaTable (or ``pd.DataFrame`` if ``as_dataframe=True``)
        Event metadata with ``event_id``, ``cluster_id``, ``gene_id``, ``chromosome``,
        ``strand``, ``start``, ``end``, ``n_junctions_in_cluster``, ``total_reads``,
        and ``n_samples_ge_min``, ready for ``stageR`` gene-level DTU.
    sample_ids_out : ndarray of length N
    """
    import pyarrow.parquet as pq

    feat_paths = _as_path_list(features_parquet)
    cnt_paths = _as_path_list(counts_parquet)
    if len(feat_paths) != len(cnt_paths) or len(feat_paths) == 0:
        raise ValueError("features_parquet and counts_parquet must have matching non-empty lengths.")
    if max_events is not None and int(max_events) < 0:
        raise ValueError(f"max_events must be >= 0 or None, got {max_events!r}.")

    empty_cols = [
        "event_id",
        "cluster_id",
        "gene_id",
        "chromosome",
        "strand",
        "start",
        "end",
        "n_junctions_in_cluster",
        "total_reads",
        "n_samples_ge_min",
    ]
    empty_dtypes = {
        "start": np.int64,
        "end": np.int64,
        "n_junctions_in_cluster": np.int64,
        "total_reads": np.float64,
        "n_samples_ge_min": np.int64,
    }

    def _empty_result(s_out: np.ndarray) -> tuple[np.ndarray, np.ndarray, Any, np.ndarray]:
        meta = EventMetaTable.empty_with_columns(empty_cols, empty_dtypes)
        if as_dataframe:
            meta = meta.to_dataframe()
        return (
            np.empty((0, len(s_out)), dtype=np.float64),
            np.empty((0, len(s_out)), dtype=np.float64),
            meta,
            s_out,
        )

    # Step 1: Unify features across cohort files by (chr, strand, start, end) directly from Arrow
    coord_to_uid: dict[tuple[str, str, int, int], int] = {}
    uid_chroms: list[str] = []
    uid_strands: list[str] = []
    uid_starts: list[int] = []
    uid_ends: list[int] = []
    uid_genes: list[str] = []
    cohort_maps: list[tuple[np.ndarray | None, dict[int, int] | None]] = []

    for f_path in feat_paths:
        pf_feat = pq.ParquetFile(f_path)
        schema_cols = set(pf_feat.schema_arrow.names)
        read_cols = ["jx_row_idx", "chromosome", "strand", "start", "end"]
        has_gene = "gene_names" in schema_cols
        if has_gene:
            read_cols.append("gene_names")
        ftbl = pf_feat.read(columns=read_cols)

        jx_arr = _col_to_i64(ftbl.column("jx_row_idx"))
        ch_list = ftbl.column("chromosome").to_pylist()
        st_list = ftbl.column("strand").to_pylist()
        s_arr = _col_to_i64(ftbl.column("start"))
        e_arr = _col_to_i64(ftbl.column("end"))
        g_list = ftbl.column("gene_names").to_pylist() if has_gene else [None] * len(jx_arr)
        del ftbl

        row_uids = np.empty(len(jx_arr), dtype=np.int64)
        for row_i, (ch, st, s0, e0, gname) in enumerate(zip(ch_list, st_list, s_arr, e_arr, g_list)):
            ch_s = str(ch)
            st_s = str(st)
            s_i = int(s0)
            e_i = int(e0)
            key = (ch_s, st_s, s_i, e_i)
            uid = coord_to_uid.get(key)
            if uid is None:
                uid = len(uid_chroms)
                coord_to_uid[key] = uid
                uid_chroms.append(ch_s)
                uid_strands.append(st_s)
                uid_starts.append(s_i)
                uid_ends.append(e_i)
                uid_genes.append(_clean_gene_name(gname, ""))
            elif not uid_genes[uid]:
                uid_genes[uid] = _clean_gene_name(gname, "")
            row_uids[row_i] = uid

        if len(jx_arr) == 0:
            cohort_maps.append((np.empty(0, dtype=np.int64), None))
        else:
            min_jx = int(np.min(jx_arr))
            max_jx = int(np.max(jx_arr))
            if min_jx >= 0 and max_jx < 50_000_000:
                lut = np.full(max_jx + 1, -1, dtype=np.int64)
                lut[jx_arr] = row_uids
                cohort_maps.append((lut, None))
            else:
                rmap = {int(k): int(u) for k, u in zip(jx_arr, row_uids)}
                cohort_maps.append((None, rmap))

    M = len(uid_chroms)
    if M == 0:
        s_out = identifier_values(sample_ids, "sample_ids") if sample_ids is not None else np.empty(0, dtype=np.int64)
        return _empty_result(s_out)

    # Pre-index sample_ids if explicitly provided
    if sample_ids is not None:
        sample_ids_out = identifier_values(sample_ids, "sample_ids")
        sample_id_keys, gather = np.unique(_rail_keys(sample_ids_out), return_inverse=True)
        N = len(sample_id_keys)
        if N == 0:
            return _empty_result(sample_ids_out)
        sort_order = np.argsort(sample_id_keys, kind="mergesort")
        sorted_keys = sample_id_keys[sort_order]
    else:
        sample_ids_out = np.empty(0, dtype=np.int64)
        sample_id_keys = np.empty(0, dtype=np.int64)
        sort_order = np.empty(0, dtype=np.int64)
        sorted_keys = np.empty(0, dtype=np.int64)
        N = 0

    # Step 2 (Streaming Pass 1): accumulate per-junction totals & sample support without materializing all rows
    uid_totals = np.zeros(M, dtype=np.float64)
    supported = defaultdict(set)
    all_rids_set: set[int] = set()
    any_rows = False

    for c_path, (lut, rmap) in zip(cnt_paths, cohort_maps):
        pf = pq.ParquetFile(c_path)
        for rg in range(pf.num_row_groups):
            rgt = pf.read_row_group(rg, columns=["jx_row_idx", "rail_id", "raw_split_reads"])
            if rgt.num_rows == 0:
                del rgt
                continue
            jx_raw = _col_to_i64(rgt.column("jx_row_idx"))
            rids = _col_to_i64(rgt.column("rail_id"))
            vals = _col_to_f64(rgt.column("raw_split_reads"))
            del rgt

            if sample_ids is None:
                all_rids_set.update(int(x) for x in np.unique(rids))

            uids_mapped = _map_jx_to_uid(jx_raw, lut, rmap)
            keep = uids_mapped >= 0
            if sample_ids is not None:
                pos = np.searchsorted(sorted_keys, rids)
                in_s = (pos < N) & (sorted_keys[np.minimum(pos, N - 1)] == rids)
                keep &= in_s

            if np.any(keep):
                any_rows = True
                u_k = uids_mapped[keep]
                v_k = vals[keep]
                uid_totals += np.bincount(u_k, weights=v_k, minlength=M)
                for uid, rail in zip(u_k[v_k > 0], rids[keep][v_k > 0]):
                    if len(supported[uid]) < min_samples:
                        supported[uid].add(rail)

    if sample_ids is None:
        sample_id_keys = np.asarray(sorted(all_rids_set), dtype=np.int64)
        sample_ids_out = sample_id_keys.copy()
        N = len(sample_id_keys)
        if N == 0 or not any_rows:
            return _empty_result(sample_ids_out)
        sort_order = np.argsort(sample_id_keys, kind="mergesort")
        sorted_keys = sample_id_keys[sort_order]
    elif not any_rows:
        return _empty_result(sample_ids_out)

    uid_nsamp = np.fromiter((len(supported.get(u, ())) for u in range(M)), dtype=int, count=M)
    del supported
    cand_uids = np.where((uid_nsamp >= int(min_samples)) & (uid_totals >= float(min_total_reads)))[0]
    if len(cand_uids) < 2:
        return _empty_result(sample_ids_out)

    # Step 3: LeafCutter clustering + iterative min_cluster_ratio bridge pruning
    def _cluster_subset(uid_subset: np.ndarray) -> np.ndarray:
        return _build_splice_clusters(
            [uid_chroms[u] for u in uid_subset],
            [uid_strands[u] for u in uid_subset],
            [uid_starts[u] for u in uid_subset],
            [uid_ends[u] for u in uid_subset],
        )

    cur_uids = cand_uids
    for _ in range(2):
        roots = _cluster_subset(cur_uids)
        root_sum: dict[int, float] = defaultdict(float)
        root_cnt: dict[int, int] = defaultdict(int)
        for u, r in zip(cur_uids, roots):
            ri = int(r)
            root_sum[ri] += float(uid_totals[u])
            root_cnt[ri] += 1
        keep_mask = np.fromiter(
            (
                (root_cnt[int(r)] >= 2)
                and (float(uid_totals[u]) >= float(min_cluster_ratio) * root_sum[int(r)])
                for u, r in zip(cur_uids, roots)
            ),
            dtype=bool,
            count=len(cur_uids),
        )
        if np.all(keep_mask):
            break
        cur_uids = cur_uids[keep_mask]
        if len(cur_uids) < 2:
            return _empty_result(sample_ids_out)

    roots_final = _cluster_subset(cur_uids)
    root_to_uids: dict[int, list[int]] = defaultdict(list)
    for u, r in zip(cur_uids, roots_final):
        root_to_uids[int(r)].append(int(u))

    def genomic_members(root):
        return sorted((uid_chroms[u], uid_strands[u], uid_starts[u], uid_ends[u])
                      for u in root_to_uids[root])

    multi_roots = sorted((r for r, ul in root_to_uids.items() if len(ul) >= 2), key=genomic_members)
    if not multi_roots:
        return _empty_result(sample_ids_out)

    root_to_cid = {r: idx for idx, r in enumerate(multi_roots)}
    uid_to_cid = np.full(M, -1, dtype=np.int64)
    for r in multi_roots:
        c_i = root_to_cid[r]
        for u in root_to_uids[r]:
            uid_to_cid[u] = c_i
    C_total = len(multi_roots)

    # Step 4 (Streaming Pass 2): retain ONLY surviving clustered junction triples
    uids_chunks: list[np.ndarray] = []
    cols_chunks: list[np.ndarray] = []
    vals_chunks: list[np.ndarray] = []
    cids_chunks: list[np.ndarray] = []

    for c_path, (lut, rmap) in zip(cnt_paths, cohort_maps):
        # Pre-compose jx -> cid lookup when dense LUT is available
        jx_to_cid = None
        if lut is not None:
            jx_to_cid = np.where(lut >= 0, uid_to_cid[np.maximum(lut, 0)], -1)
        pf = pq.ParquetFile(c_path)
        for rg in range(pf.num_row_groups):
            rgt = pf.read_row_group(rg, columns=["jx_row_idx", "rail_id", "raw_split_reads"])
            if rgt.num_rows == 0:
                del rgt
                continue
            jx_raw = _col_to_i64(rgt.column("jx_row_idx"))
            if jx_to_cid is not None:
                max_jx = len(jx_to_cid) - 1
                in_b = (jx_raw >= 0) & (jx_raw <= max_jx)
                cids_rg = np.full(len(jx_raw), -1, dtype=np.int64)
                cids_rg[in_b] = jx_to_cid[jx_raw[in_b]]
                in_clu = cids_rg >= 0
                if not np.any(in_clu):
                    del rgt
                    continue
                uids_rg = lut[jx_raw[in_clu]]
                cids_sub = cids_rg[in_clu]
            else:
                uids_all_rg = _map_jx_to_uid(jx_raw, None, rmap)
                in_u = uids_all_rg >= 0
                cids_rg = np.full(len(jx_raw), -1, dtype=np.int64)
                cids_rg[in_u] = uid_to_cid[uids_all_rg[in_u]]
                in_clu = cids_rg >= 0
                if not np.any(in_clu):
                    del rgt
                    continue
                uids_rg = uids_all_rg[in_clu]
                cids_sub = cids_rg[in_clu]

            rids_sub = _col_to_i64(rgt.column("rail_id"))[in_clu]
            vals_sub = _col_to_f64(rgt.column("raw_split_reads"))[in_clu]
            del rgt

            pos = np.searchsorted(sorted_keys, rids_sub)
            in_s = (pos < N) & (sorted_keys[np.minimum(pos, N - 1)] == rids_sub)
            if np.any(in_s):
                uids_chunks.append(uids_rg[in_s])
                cols_chunks.append(sort_order[pos[in_s]])
                vals_chunks.append(vals_sub[in_s])
                cids_chunks.append(cids_sub[in_s])

    if not uids_chunks:
        return _empty_result(sample_ids_out)

    uids_f = uids_chunks[0] if len(uids_chunks) == 1 else np.concatenate(uids_chunks)
    cols_f = cols_chunks[0] if len(cols_chunks) == 1 else np.concatenate(cols_chunks)
    vals_f = vals_chunks[0] if len(vals_chunks) == 1 else np.concatenate(vals_chunks)
    cids_f = cids_chunks[0] if len(cids_chunks) == 1 else np.concatenate(cids_chunks)
    del uids_chunks, cols_chunks, vals_chunks, cids_chunks

    # Per-cluster sample coverage check (cluster total >= min_total_reads in >= min_samples)
    # Pure NumPy implementation (zero SciPy): aggregate split reads by (cluster_id, sample_col).
    if cids_f.size > 0:
        flat_k = cids_f.astype(np.int64) * int(N) + cols_f.astype(np.int64)
        ord_k = np.argsort(flat_k, kind="mergesort")
        fk_s = flat_k[ord_k]
        vf_s = vals_f[ord_k]
        chg = np.empty(fk_s.size, dtype=bool)
        chg[0] = True
        chg[1:] = fk_s[1:] != fk_s[:-1]
        starts = np.flatnonzero(chg)
        pair_tot = np.add.reduceat(vf_s, starts)
        pair_cid = fk_s[starts] // int(N)
        n_samp_ge = np.bincount(
            pair_cid[pair_tot >= float(min_total_reads)], minlength=C_total
        ).astype(np.int64)
        cluster_tot_reads = np.bincount(
            cids_f.astype(np.int64), weights=vals_f, minlength=C_total
        ).astype(np.float64)
    else:
        n_samp_ge = np.zeros(C_total, dtype=np.int64)
        cluster_tot_reads = np.zeros(C_total, dtype=np.float64)

    cid_to_uids: dict[int, list[int]] = {}
    valid_cids: list[int] = []
    for c_i, r in enumerate(multi_roots):
        if n_samp_ge[c_i] >= int(min_samples):
            cid_to_uids[c_i] = root_to_uids[r]
            valid_cids.append(c_i)

    if not valid_cids:
        return _empty_result(sample_ids_out)

    # Sort clusters deterministically by total reads descending (important when max_events is set)
    valid_cids.sort(
        key=lambda c_i: (
            -float(cluster_tot_reads[c_i]),
            c_i,
        )
    )

    selected_uids: list[int] = []
    selected_cids: list[int] = []
    if max_events is None or int(max_events) > 0:
        for c_i in valid_cids:
            ulist = sorted(cid_to_uids[c_i], key=lambda u: (uid_starts[u], uid_ends[u]))
            if max_events is not None and len(selected_uids) + len(ulist) > int(max_events):
                if len(selected_uids) == 0:
                    ulist = ulist[: int(max_events)]
                else:
                    break
            selected_uids.extend(ulist)
            selected_cids.extend([c_i] * len(ulist))
            if max_events is not None and len(selected_uids) >= int(max_events):
                break

    if not selected_uids:
        return _empty_result(sample_ids_out)

    E = len(selected_uids)
    uid_to_row = np.full(M, -1, dtype=np.int64)
    for row_i, u in enumerate(selected_uids):
        uid_to_row[u] = row_i

    # Step 5: Assemble dense (E, N) k_inc and n_tot matrices cleanly
    row_idx = uid_to_row[uids_f]
    in_sel = row_idx >= 0
    k_inc = np.zeros((E, N), dtype=np.float64)
    np.add.at(k_inc, (row_idx[in_sel], cols_f[in_sel]), vals_f[in_sel])

    uniq_sel_cids = sorted(set(selected_cids))
    cid_to_local = np.full(C_total, -1, dtype=np.int64)
    for local_i, c_i in enumerate(uniq_sel_cids):
        cid_to_local[c_i] = local_i
    cluster_dense = np.zeros((len(uniq_sel_cids), N), dtype=np.float64)
    if cids_f.size > 0:
        loc_c = cid_to_local[cids_f.astype(np.int64)]
        in_sel_c = loc_c >= 0
        np.add.at(cluster_dense, (loc_c[in_sel_c], cols_f[in_sel_c]), vals_f[in_sel_c])
    row_local_cid = cid_to_local[np.asarray(selected_cids, dtype=np.int64)]
    n_tot = np.ascontiguousarray(cluster_dense[row_local_cid], dtype=np.float64)

    if sample_ids is not None:
        k_inc = k_inc[:, gather]
        n_tot = n_tot[:, gather]

    # Step 6: Build EventMetaTable with clean cluster_id and gene_id
    cid_to_label: dict[int, str] = {}
    cid_to_gene: dict[int, str] = {}
    for rank_idx, c_i in enumerate(uniq_sel_cids, start=1):
        ulist = cid_to_uids[c_i]
        ch = uid_chroms[ulist[0]]
        st = uid_strands[ulist[0]]
        clabel = f"clu_{rank_idx}_{ch}_{st}"
        cid_to_label[c_i] = clabel
        gene_cand = ""
        for u in ulist:
            if uid_genes[u]:
                gene_cand = uid_genes[u]
                break
        cid_to_gene[c_i] = gene_cand if gene_cand else clabel

    ev_ids: list[str] = []
    clu_ids: list[str] = []
    g_ids: list[str] = []
    chroms_out: list[str] = []
    strands_out: list[str] = []
    starts_out = np.empty(E, dtype=np.int64)
    ends_out = np.empty(E, dtype=np.int64)
    n_jx_out = np.empty(E, dtype=np.int64)
    tot_reads_out = np.empty(E, dtype=np.float64)
    n_samp_out = np.empty(E, dtype=np.int64)

    for row_i, (u, c_i) in enumerate(zip(selected_uids, selected_cids)):
        clabel = cid_to_label[c_i]
        ch = uid_chroms[u]
        st = uid_strands[u]
        s0 = uid_starts[u]
        e0 = uid_ends[u]
        g_id = uid_genes[u] if uid_genes[u] else cid_to_gene[c_i]
        ev_ids.append(f"{ch}:{s0}-{e0}:{st}|{clabel}")
        clu_ids.append(clabel)
        g_ids.append(g_id)
        chroms_out.append(ch)
        strands_out.append(st)
        starts_out[row_i] = s0
        ends_out[row_i] = e0
        n_jx_out[row_i] = len(cid_to_uids[c_i])
        tot_reads_out[row_i] = float(uid_totals[u])
        n_samp_out[row_i] = int(n_samp_ge[c_i])

    event_meta: Any = EventMetaTable(
        {
            "event_id": np.asarray(ev_ids, dtype=object),
            "cluster_id": np.asarray(clu_ids, dtype=object),
            "gene_id": np.asarray(g_ids, dtype=object),
            "chromosome": np.asarray(chroms_out, dtype=object),
            "strand": np.asarray(strands_out, dtype=object),
            "start": starts_out,
            "end": ends_out,
            "n_junctions_in_cluster": n_jx_out,
            "total_reads": tot_reads_out,
            "n_samples_ge_min": n_samp_out,
        },
        columns=empty_cols,
    )
    if as_dataframe:
        event_meta = event_meta.to_dataframe()

    return (
        np.ascontiguousarray(k_inc, dtype=np.float64),
        np.ascontiguousarray(n_tot, dtype=np.float64),
        event_meta,
        sample_ids_out,
    )


# ---------------------------------------------------------------------------
# 3. STAR SJ.out.tab Competing Intron-Cluster Builder (pure Python + NumPy)
# ---------------------------------------------------------------------------

def _decode_star_strand(raw: str) -> str:
    s = raw.strip()
    if s == "1":
        return "+"
    if s == "2":
        return "-"
    if s in ("+", "-"):
        return s
    return "*"


def build_events_from_star_sj(
    sj_paths: Sequence[str | Path],
    sample_ids: Sequence[Any] | np.ndarray,
    min_total_reads: int = 10,
    min_samples: int = 3,
    as_dataframe: bool = False,
) -> tuple[np.ndarray, np.ndarray, EventMetaTable | Any, np.ndarray]:
    """Parse standard 9-column STAR ``SJ.out.tab`` files and build competing intron-cluster matrices.

    Pure Python + NumPy implementation (zero ``pandas``, zero ``pyarrow``). Uses column 7
    (1-indexed; uniquely mapping split reads) from each STAR ``SJ.out.tab`` (supports plain
    text or ``.gz``), groups junctions sharing a 5' donor ``(chr, strand, start)`` or 3'
    acceptor ``(chr, strand, end)`` splice site into LeafCutter-style clusters, and filters
    to clusters with ``>= 2`` junctions and total reads ``>= min_total_reads`` in at least
    ``min_samples`` samples.

    Returns
    -------
    k_inc : ndarray of shape (E, N), float64
    n_tot : ndarray of shape (E, N), float64
    event_meta : EventMetaTable (or ``pd.DataFrame`` if ``as_dataframe=True``)
    sample_ids_out : ndarray of length N
    """
    paths = [Path(p) for p in sj_paths]
    sample_ids_out = identifier_values(sample_ids, "sample_ids")
    N = len(sample_ids_out)
    if len(paths) != N:
        raise ValueError(f"len(sj_paths) ({len(paths)}) != len(sample_ids) ({N}).")

    empty_cols = [
        "event_id",
        "cluster_id",
        "gene_id",
        "chromosome",
        "strand",
        "start",
        "end",
        "annotated",
        "n_junctions_in_cluster",
        "total_reads",
        "n_samples_ge_min",
    ]
    empty_dtypes = {
        "start": np.int64,
        "end": np.int64,
        "annotated": np.int64,
        "n_junctions_in_cluster": np.int64,
        "total_reads": np.float64,
        "n_samples_ge_min": np.int64,
    }

    def _empty_result() -> tuple[np.ndarray, np.ndarray, Any, np.ndarray]:
        meta: Any = EventMetaTable.empty_with_columns(empty_cols, empty_dtypes)
        if as_dataframe:
            meta = meta.to_dataframe()
        return (
            np.empty((0, N), dtype=np.float64),
            np.empty((0, N), dtype=np.float64),
            meta,
            sample_ids_out,
        )

    coord_to_uid: dict[tuple[str, str, int, int], int] = {}
    uid_chroms: list[str] = []
    uid_strands: list[str] = []
    uid_starts: list[int] = []
    uid_ends: list[int] = []
    uid_annotated: list[int] = []

    triples_u: list[int] = []
    triples_col: list[int] = []
    triples_val: list[float] = []

    for col_i, p in enumerate(paths):
        opener = gzip.open if str(p).endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for line_number, line in enumerate(fh, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 7:
                    raise ValueError(f"Expected >= 7 tab-separated columns in STAR SJ file {p}, got {len(parts)}.")
                try:
                    read_counts = [int(field) for field in parts[6:8]]
                    if min(read_counts) < 0:
                        raise ValueError
                    uniq_reads = float(read_counts[0])
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"{p}:{line_number}: expected finite non-negative integer STAR read counts") from exc
                if uniq_reads <= 0.0:
                    continue
                ch = parts[0]
                s0 = int(parts[1])
                e0 = int(parts[2])
                st = _decode_star_strand(parts[3])
                ann = int(parts[5]) if len(parts) >= 6 else 0

                key = (ch, st, s0, e0)
                uid = coord_to_uid.get(key)
                if uid is None:
                    uid = len(uid_chroms)
                    coord_to_uid[key] = uid
                    uid_chroms.append(ch)
                    uid_strands.append(st)
                    uid_starts.append(s0)
                    uid_ends.append(e0)
                    uid_annotated.append(ann)
                elif ann > uid_annotated[uid]:
                    uid_annotated[uid] = ann

                triples_u.append(uid)
                triples_col.append(col_i)
                triples_val.append(uniq_reads)

    M = len(uid_chroms)
    if M == 0 or N == 0:
        return _empty_result()

    comp_roots = _build_splice_clusters(uid_chroms, uid_strands, uid_starts, uid_ends)
    root_to_uids: dict[int, list[int]] = defaultdict(list)
    for u, r in enumerate(comp_roots):
        root_to_uids[int(r)].append(u)

    multi_roots = sorted(r for r, ulist in root_to_uids.items() if len(ulist) >= 2)
    if not multi_roots:
        return _empty_result()

    root_to_cid = {r: idx for idx, r in enumerate(multi_roots)}
    uid_to_cid = np.full(M, -1, dtype=np.int64)
    for r in multi_roots:
        c_i = root_to_cid[r]
        for u in root_to_uids[r]:
            uid_to_cid[u] = c_i
    C_total = len(multi_roots)

    u_arr = np.asarray(triples_u, dtype=np.int64)
    col_arr = np.asarray(triples_col, dtype=np.int64)
    val_arr = np.asarray(triples_val, dtype=np.float64)

    keep_m = uid_to_cid[u_arr] >= 0
    u_arr = u_arr[keep_m]
    col_arr = col_arr[keep_m]
    val_arr = val_arr[keep_m]

    uid_totals = np.bincount(u_arr, weights=val_arr, minlength=M)

    cluster_totals = np.zeros((C_total, N), dtype=np.float64)
    np.add.at(cluster_totals, (uid_to_cid[u_arr], col_arr), val_arr)
    n_samp_ge = np.sum(cluster_totals >= float(min_total_reads), axis=1)

    valid_cids: list[int] = []
    cid_to_active_uids: dict[int, list[int]] = {}
    for c_i, r in enumerate(multi_roots):
        if n_samp_ge[c_i] < int(min_samples):
            continue
        act = sorted([u for u in root_to_uids[r] if uid_totals[u] > 0.0], key=lambda u: (uid_starts[u], uid_ends[u]))
        if len(act) >= 2:
            valid_cids.append(c_i)
            cid_to_active_uids[c_i] = act

    if not valid_cids:
        return _empty_result()

    def cluster_key(cid):
        members = cid_to_active_uids[cid]
        first = members[0]
        return (uid_chroms[first], uid_starts[first], uid_strands[first],
                tuple((uid_starts[u], uid_ends[u]) for u in members))
    valid_cids.sort(key=cluster_key)

    selected_uids: list[int] = []
    selected_cids: list[int] = []
    for c_i in valid_cids:
        act = cid_to_active_uids[c_i]
        selected_uids.extend(act)
        selected_cids.extend([c_i] * len(act))

    E = len(selected_uids)
    uid_to_row = np.full(M, -1, dtype=np.int64)
    for row_i, u in enumerate(selected_uids):
        uid_to_row[u] = row_i

    row_arr = uid_to_row[u_arr]
    in_sel = row_arr >= 0
    k_inc = np.zeros((E, N), dtype=np.float64)
    np.add.at(k_inc, (row_arr[in_sel], col_arr[in_sel]), val_arr[in_sel])
    n_tot = np.ascontiguousarray(cluster_totals[selected_cids], dtype=np.float64)

    cid_to_label = {
        c_i: f"clu_{rank}_{uid_chroms[cid_to_active_uids[c_i][0]]}_{uid_strands[cid_to_active_uids[c_i][0]]}"
        for rank, c_i in enumerate(valid_cids, start=1)
    }

    ev_ids: list[str] = []
    clu_ids: list[str] = []
    chroms_out: list[str] = []
    strands_out: list[str] = []
    starts_out = np.empty(E, dtype=np.int64)
    ends_out = np.empty(E, dtype=np.int64)
    ann_out = np.empty(E, dtype=np.int64)
    n_jx_out = np.empty(E, dtype=np.int64)
    tot_reads_out = np.empty(E, dtype=np.float64)
    n_samp_out = np.empty(E, dtype=np.int64)

    for row_i, (u, c_i) in enumerate(zip(selected_uids, selected_cids)):
        clabel = cid_to_label[c_i]
        ch = uid_chroms[u]
        st = uid_strands[u]
        s0 = uid_starts[u]
        e0 = uid_ends[u]
        ev_ids.append(f"{ch}:{s0}-{e0}:{st}|{clabel}")
        clu_ids.append(clabel)
        chroms_out.append(ch)
        strands_out.append(st)
        starts_out[row_i] = s0
        ends_out[row_i] = e0
        ann_out[row_i] = int(uid_annotated[u])
        n_jx_out[row_i] = len(cid_to_active_uids[c_i])
        tot_reads_out[row_i] = float(uid_totals[u])
        n_samp_out[row_i] = int(n_samp_ge[c_i])

    clu_arr = np.asarray(clu_ids, dtype=object)
    event_meta: Any = EventMetaTable(
        {
            "event_id": np.asarray(ev_ids, dtype=object),
            "cluster_id": clu_arr,
            "gene_id": clu_arr.copy(),
            "chromosome": np.asarray(chroms_out, dtype=object),
            "strand": np.asarray(strands_out, dtype=object),
            "start": starts_out,
            "end": ends_out,
            "annotated": ann_out,
            "n_junctions_in_cluster": n_jx_out,
            "total_reads": tot_reads_out,
            "n_samples_ge_min": n_samp_out,
        },
        columns=empty_cols,
    )
    if as_dataframe:
        event_meta = event_meta.to_dataframe()

    return (
        np.ascontiguousarray(k_inc, dtype=np.float64),
        np.ascontiguousarray(n_tot, dtype=np.float64),
        event_meta,
        sample_ids_out,
    )


__all__ = [
    "CNS_CANONICAL_EVENT_SPECS",
    "EventMetaTable",
    "build_targeted_events_from_recount3_jx",
    "build_intron_clusters_from_recount3_jx",
    "build_events_from_star_sj",
]
