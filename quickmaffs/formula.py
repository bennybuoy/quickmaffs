"""Zero-dependency Wilkinson formula parser and thin AnnData / DataFrame adapters.

Pure NumPy + Python stdlib (ZERO hard imports of `pandas`, `anndata`, `patsy`, or `scipy`).

Provides:
  - `parse_formula(formula)`: recursive-descent Wilkinson-Rogers RHS parser supporting
    main effects (`+`), intercept removal (`0 + ...`, `... - 1`, `-1 + ...`),
    crossing (`*`), interactions (`:`), term subtraction (`a * b - a:b`),
    explicit categorical coding with optional reference level
    (`C(condition)`, `C(condition, ref='ctrl')`, `C(condition, Treatment('ctrl'))`),
    and random-intercept cluster terms (`(1 | donor)`).
  - `design_from_formula(formula, metadata, *, contrast=None, reference_levels=None)`:
    builds a validated, full-rank float64 design matrix `X`, deterministic column names,
    optional cluster vector, and ergonomic contrast vector (`str`, `(var, case, ref)`,
    or `{col_name: weight}`).
  - `from_anndata(adata, formula, ...)`: duck-typed dense & sparse CSR/CSC AnnData adapter
    that preserves CSR buffers and transposes `cells x genes -> genes x cells` without SciPy.
  - `from_dataframe(df_or_counts, metadata, formula, ...)`: duck-typed counts/expression
    table adapter with automatic sample-ID alignment against `metadata`.
  - `to_dataframe(result, feature_ids=None)`: converts any QuickMAFFS result dict
    (`run_de`, `run_ql_deviance_de`, `run_tobit_mnar_de`, `run_precursor_huber_tobit_de`,
    `run_splicing_ql_bb_de`, `run_survival_cr2`, `run_tmt_plex_proteomics`,
    `fit_singlecell_cr2`, etc.) into a unit-consistent normalized `pandas.DataFrame`
    when `pandas` is installed, or `dict[str, np.ndarray]`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

_UNSET = object()
_INT32_MAX = (1 << 31) - 1


# ---------------------------------------------------------------------------
# Canonical Scalar Key & 1-D ID Array Helpers
# ---------------------------------------------------------------------------


def _canonical_key(val: Any) -> tuple[Any, Any]:
    """Canonical hashable key distinguishing bools, strings, and numbers cleanly."""
    v = val.item() if isinstance(val, np.generic) else val
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", v)
    return (type(v), v)


def _to_1d_id_array(seq: Any, expected_len: int | None = None, name: str = "ids") -> np.ndarray:
    """Convert any 1-D sequence/Index (including MultiIndex or mixed types) into a 1-D ndarray."""
    vals = [x.item() if isinstance(x, np.generic) else x for x in seq]
    n = len(vals)
    if expected_len is not None and n != expected_len:
        raise ValueError(f"{name} length ({n}) does not match expected length ({expected_len}).")
    if n == 0:
        return np.empty(0, dtype=object)
    # Preserve exact Python types & tuples without string-coercing `[1, '1']` or creating 2-D MultiIndex
    first_t = type(vals[0])
    has_tuple = any(isinstance(v, tuple) for v in vals)
    mixed_types = any(type(v) is not first_t for v in vals)
    if has_tuple or mixed_types:
        out = np.empty(n, dtype=object)
        out[:] = vals
        return out
    arr = np.asarray(vals)
    if arr.ndim != 1:
        out = np.empty(n, dtype=object)
        out[:] = vals
        return out
    return arr


# ---------------------------------------------------------------------------
# Minimal Pure-NumPy Sparse CSR Container (Zero SciPy)
# ---------------------------------------------------------------------------


def _validate_compressed_buffers(
    data: Any,
    indices: Any,
    indptr: Any,
    n_major: int,
    n_minor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate compressed sparse buffers BEFORE narrowing to int32 (prevents wrap/negative bugs)."""
    data_a = np.asarray(data)
    idx_raw = np.asarray(indices)
    ptr_raw = np.asarray(indptr)
    if data_a.ndim != 1 or idx_raw.ndim != 1 or ptr_raw.ndim != 1:
        raise ValueError("Sparse buffers (data, indices, indptr) must be 1-D arrays.")
    if not np.issubdtype(idx_raw.dtype, np.integer) or np.issubdtype(idx_raw.dtype, np.bool_):
        raise ValueError(f"Sparse indices must have an integer dtype, got {idx_raw.dtype}.")
    if not np.issubdtype(ptr_raw.dtype, np.integer) or np.issubdtype(ptr_raw.dtype, np.bool_):
        raise ValueError(f"Sparse indptr must have an integer dtype, got {ptr_raw.dtype}.")
    if ptr_raw.size != n_major + 1:
        raise ValueError(
            f"Sparse indptr length ({ptr_raw.size}) does not match major axis + 1 ({n_major + 1})."
        )
    if data_a.size != idx_raw.size:
        raise ValueError(
            f"Sparse data length ({data_a.size}) does not match indices length ({idx_raw.size})."
        )
    ptr_a = ptr_raw.astype(np.int64, copy=False)
    if int(ptr_a[0]) != 0 or int(ptr_a[-1]) != data_a.size or bool(np.any(np.diff(ptr_a) < 0)):
        raise ValueError("Sparse indptr must start at 0, be non-decreasing, and end at nnz.")
    if idx_raw.size > 0:
        min_i = int(np.min(idx_raw))
        max_i = int(np.max(idx_raw))
        if min_i < 0 or max_i >= n_minor:
            raise ValueError(
                f"Sparse indices out of bounds for minor axis size {n_minor} (got [{min_i}, {max_i}])."
            )
        if max_i > _INT32_MAX:
            raise ValueError(f"Sparse index {max_i} exceeds int32 range.")
    idx_a = idx_raw.astype(np.int32, copy=False)
    return data_a, idx_a, ptr_a


class _PureCSRMatrix:
    """Minimal pure-NumPy CSR matrix container preserving `(data, indices, indptr)`."""

    __slots__ = ("data", "indices", "indptr", "shape", "dtype")
    format = "csr"

    def __init__(
        self,
        data: np.ndarray,
        indices: np.ndarray,
        indptr: np.ndarray,
        shape: tuple[int, int],
    ) -> None:
        n_rows, n_cols = int(shape[0]), int(shape[1])
        if n_rows < 0 or n_cols < 0:
            raise ValueError(f"Sparse matrix shape must be non-negative, got {(n_rows, n_cols)}.")
        data_a, idx_a, ptr_a = _validate_compressed_buffers(data, indices, indptr, n_rows, n_cols)
        self.data = data_a
        self.indices = idx_a
        self.indptr = ptr_a
        self.shape = (n_rows, n_cols)
        self.dtype = self.data.dtype

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def tocsr(self) -> "_PureCSRMatrix":
        return self

    def copy(self) -> "_PureCSRMatrix":
        return _PureCSRMatrix(
            self.data.copy(), self.indices.copy(), self.indptr.copy(), self.shape
        )

    def astype(self, dtype: Any) -> "_PureCSRMatrix":
        return _PureCSRMatrix(
            self.data.astype(dtype),
            self.indices.copy(),
            self.indptr.copy(),
            self.shape,
        )

    def sum_duplicates(self) -> None:
        n_rows, _ = self.shape
        if n_rows == 0 or self.data.size == 0:
            return
        new_indptr = np.empty(n_rows + 1, dtype=np.int64)
        new_indptr[0] = 0
        idx_parts: list[np.ndarray] = []
        dat_parts: list[np.ndarray] = []
        orig_dtype = self.data.dtype
        for r in range(n_rows):
            s0 = int(self.indptr[r])
            s1 = int(self.indptr[r + 1])
            if s0 == s1:
                new_indptr[r + 1] = new_indptr[r]
                continue
            ci = self.indices[s0:s1]
            dv = self.data[s0:s1]
            if ci.size > 1 and bool(np.any(ci[1:] <= ci[:-1])):
                order = np.argsort(ci, kind="mergesort")
                ci = ci[order]
                dv = dv[order]
                if bool(np.any(ci[1:] == ci[:-1])):
                    is_new = np.concatenate(([True], ci[1:] != ci[:-1]))
                    starts = np.flatnonzero(is_new)
                    ci = ci[starts]
                    dv = np.add.reduceat(dv, starts, dtype=orig_dtype)
            idx_parts.append(ci)
            dat_parts.append(dv)
            new_indptr[r + 1] = new_indptr[r] + ci.size
        self.indptr = new_indptr
        if idx_parts:
            self.indices = np.concatenate(idx_parts).astype(np.int32, copy=False)
            self.data = np.concatenate(dat_parts).astype(orig_dtype, copy=False)
        else:
            self.indices = np.zeros(0, dtype=np.int32)
            self.data = np.zeros(0, dtype=orig_dtype)
        self.dtype = self.data.dtype

    def eliminate_zeros(self) -> None:
        n_rows, _ = self.shape
        if self.data.size == 0:
            return
        keep = self.data != 0
        if bool(np.all(keep)):
            return
        row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(self.indptr))
        counts = np.bincount(row_ids[keep], minlength=n_rows)
        self.indptr = np.empty(n_rows + 1, dtype=np.int64)
        self.indptr[0] = 0
        np.cumsum(counts, out=self.indptr[1:])
        self.indices = self.indices[keep]
        self.data = self.data[keep]
        self.dtype = self.data.dtype

    @property
    def T(self) -> "_PureCSRMatrix":
        return _csr_transpose_to_csr(self.data, self.indices, self.indptr, self.shape)

    def toarray(self) -> np.ndarray:
        n_rows, n_cols = self.shape
        out = np.zeros((n_rows, n_cols), dtype=self.data.dtype)
        if self.data.size > 0:
            row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(self.indptr))
            np.add.at(out, (row_ids, self.indices), self.data)
        return out

    def _parse_axis_index(self, axis_key: Any, axis_len: int, axis_name: str) -> tuple[np.ndarray, bool]:
        """Parse an axis selector returning `(index_array, is_fancy_array)`."""
        if isinstance(axis_key, slice):
            return np.arange(*axis_key.indices(axis_len), dtype=np.int64), False
        if isinstance(axis_key, (int, np.integer)) and not isinstance(axis_key, (bool, np.bool_)):
            ri = int(axis_key)
            if ri < 0:
                ri += axis_len
            if ri < 0 or ri >= axis_len:
                raise IndexError(f"{axis_name} index {axis_key} out of bounds for size {axis_len}.")
            return np.array([ri], dtype=np.int64), False
        ak = np.asarray(axis_key)
        if ak.dtype == np.bool_:
            if ak.ndim != 1 or ak.size != axis_len:
                raise IndexError(f"boolean {axis_name} mask length {ak.size} does not match {axis_len}.")
            return np.flatnonzero(ak), True
        if not np.issubdtype(ak.dtype, np.integer):
            raise IndexError(f"{axis_name} indices must be integers or booleans, got dtype {ak.dtype}.")
        idx = ak.astype(np.int64).ravel()
        idx = np.where(idx < 0, idx + axis_len, idx)
        if np.any((idx < 0) | (idx >= axis_len)):
            raise IndexError(f"{axis_name} index out of bounds for size {axis_len}.")
        return idx, True

    def __getitem__(self, key: Any) -> "_PureCSRMatrix":
        n_rows, n_cols = self.shape
        row_key = key
        col_key = None
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("CSR indexing expects 1 or 2 dimensions.")
            row_key, col_key = key

        r_idx, r_fancy = self._parse_axis_index(row_key, n_rows, "row")
        has_col = col_key is not None and not (isinstance(col_key, slice) and col_key == slice(None))
        if has_col:
            c_idx, c_fancy = self._parse_axis_index(col_key, n_cols, "column")
            if r_fancy and c_fancy:
                raise IndexError(
                    "Simultaneous 2-D fancy indexing A[row_array, col_array] is not supported "
                    "in _PureCSRMatrix; slice rows and columns separately."
                )
        else:
            c_idx = None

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
        sub_indices = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int32)
        sub_data = np.concatenate(dat_parts) if dat_parts else np.zeros(0, dtype=self.data.dtype)
        sub = _PureCSRMatrix(sub_data, sub_indices, new_indptr, (n_out_r, n_cols))
        if c_idx is None:
            return sub

        n_out_c = int(c_idx.size)
        if n_out_c == 0 or sub.data.size == 0:
            return _PureCSRMatrix(
                np.zeros(0, dtype=sub.data.dtype),
                np.zeros(0, dtype=np.int32),
                np.zeros(n_out_r + 1, dtype=np.int64),
                (n_out_r, n_out_c),
            )
        if np.unique(c_idx).size == n_out_c:
            col_map = np.full(n_cols, -1, dtype=np.int64)
            col_map[c_idx] = np.arange(n_out_c, dtype=np.int64)
            mapped = col_map[sub.indices]
            keep = mapped >= 0
            row_ids = np.repeat(np.arange(n_out_r, dtype=np.int64), np.diff(sub.indptr))
            counts = np.bincount(row_ids[keep], minlength=n_out_r)
            out_indptr = np.empty(n_out_r + 1, dtype=np.int64)
            out_indptr[0] = 0
            np.cumsum(counts, out=out_indptr[1:])
            return _PureCSRMatrix(sub.data[keep], mapped[keep].astype(np.int32), out_indptr, (n_out_r, n_out_c))

        # Support repeated column indices identically to SciPy CSR slicing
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
                    v = sub.data[p_idx]
                    for oc in poss:
                        row_cols.append(oc)
                        row_vals.append(v)
            if row_cols:
                rc = np.array(row_cols, dtype=np.int32)
                rv = np.array(row_vals, dtype=sub.data.dtype)
                order = np.argsort(rc, kind="mergesort")
                c_parts.append(rc[order])
                d_parts.append(rv[order])
            out_indptr[r + 1] = out_indptr[r] + len(row_cols)
        out_idx = np.concatenate(c_parts) if c_parts else np.zeros(0, dtype=np.int32)
        out_dat = np.concatenate(d_parts) if d_parts else np.zeros(0, dtype=sub.data.dtype)
        return _PureCSRMatrix(out_dat, out_idx, out_indptr, (n_out_r, n_out_c))


def _csr_transpose_to_csr(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
) -> _PureCSRMatrix:
    """Transpose an `(R, C)` CSR buffer into a `(C, R)` CSR matrix in pure NumPy O(nnz)."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    data_a, idx_a, ptr_a = _validate_compressed_buffers(data, indices, indptr, n_rows, n_cols)
    if data_a.size == 0:
        return _PureCSRMatrix(
            np.zeros(0, dtype=data_a.dtype),
            np.zeros(0, dtype=np.int32),
            np.zeros(n_cols + 1, dtype=np.int64),
            (n_cols, n_rows),
        )
    if n_rows - 1 > _INT32_MAX:
        raise ValueError(f"Row count {n_rows} exceeds int32 index range.")
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(ptr_a))
    order = np.argsort(idx_a, kind="mergesort")
    new_rows = idx_a[order]
    new_cols = row_ids[order]
    new_data = data_a[order]
    counts = np.bincount(new_rows, minlength=n_cols)
    new_indptr = np.empty(n_cols + 1, dtype=np.int64)
    new_indptr[0] = 0
    np.cumsum(counts, out=new_indptr[1:])
    return _PureCSRMatrix(new_data, new_cols, new_indptr, (n_cols, n_rows))


def _is_sparse_like(obj: Any) -> bool:
    return (
        not isinstance(obj, np.ndarray)
        and hasattr(obj, "shape")
        and (
            hasattr(obj, "tocsr")
            or (
                hasattr(obj, "data")
                and hasattr(obj, "indices")
                and hasattr(obj, "indptr")
            )
        )
    )


def _convert_sparse_matrix(mat: Any, *, transpose: bool) -> Any:
    """Convert/transpose a duck-typed CSR/CSC matrix to CSR without importing SciPy."""
    shape = tuple(int(x) for x in mat.shape)
    if len(shape) != 2:
        raise ValueError(f"Expected 2-D sparse matrix, got shape {shape}.")
    n_rows, n_cols = shape
    fmt = getattr(mat, "format", None)

    # Fast path: preserve native scipy.sparse or _SimpleCSR container type via duck-typed .T / .tocsr()
    if hasattr(mat, "tocsr") and (not transpose or hasattr(mat, "T")):
        if transpose:
            t_mat = mat.T
            return t_mat.tocsr() if hasattr(t_mat, "tocsr") else _convert_sparse_matrix(t_mat, transpose=False)
        return mat.tocsr()

    # Pure-NumPy fallback for bare (data, indices, indptr, shape) objects
    ptr_len = int(np.asarray(mat.indptr).size)
    if fmt is None and n_rows == n_cols:
        raise ValueError(
            f"Ambiguous square sparse matrix (shape {shape}) without a `.format` attribute; "
            f"set `.format = 'csr'` or `.format = 'csc'`."
        )

    if fmt == "csc" or (fmt is None and ptr_len == n_cols + 1 and ptr_len != n_rows + 1):
        # Validate CSC buffers (major=n_cols, minor=n_rows) BEFORE constructing CSR view
        data_a, idx_a, ptr_a = _validate_compressed_buffers(
            mat.data, mat.indices, mat.indptr, n_cols, n_rows
        )
        if transpose:
            return _PureCSRMatrix(data_a.copy(), idx_a.copy(), ptr_a.copy(), (n_cols, n_rows))
        return _csr_transpose_to_csr(data_a, idx_a, ptr_a, (n_cols, n_rows))

    if fmt == "csr" or (fmt is None and ptr_len == n_rows + 1):
        data_a, idx_a, ptr_a = _validate_compressed_buffers(
            mat.data, mat.indices, mat.indptr, n_rows, n_cols
        )
        if transpose:
            return _csr_transpose_to_csr(data_a, idx_a, ptr_a, (n_rows, n_cols))
        return _PureCSRMatrix(data_a.copy(), idx_a.copy(), ptr_a.copy(), (n_rows, n_cols))

    raise ValueError(
        f"Unsupported sparse matrix format {fmt!r} with shape {shape} and indptr length {ptr_len}."
    )


# ---------------------------------------------------------------------------
# Wilkinson RHS Formula Lexer & Recursive-Descent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str
    value: Any
    pos: int


@dataclass(frozen=True)
class FormulaSpec:
    """Parsed Wilkinson right-hand-side formula specification."""

    formula: str
    include_intercept: bool
    terms: tuple[tuple[str, ...], ...]
    variables: tuple[str, ...]
    categorical_vars: tuple[str, ...]
    reference_levels: dict[str, Any]
    cluster_var: str | None


def _tokenize_formula(formula: str) -> list[_Token]:
    if not isinstance(formula, str):
        raise ValueError(f"formula must be a string, got {type(formula).__name__}.")
    s = formula
    n = len(s)
    i = 0
    tokens: list[_Token] = []
    single_map = {
        "~": "TILDE",
        "+": "PLUS",
        "-": "MINUS",
        "*": "STAR",
        ":": "COLON",
        "|": "PIPE",
        "(": "LPAREN",
        ")": "RPAREN",
        ",": "COMMA",
        "=": "EQ",
    }
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in single_map:
            tokens.append(_Token(single_map[ch], ch, i))
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            start = i
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = s[i]
                if c == "\\" and i + 1 < n:
                    buf.append(s[i + 1])
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    closed = True
                    break
                buf.append(c)
                i += 1
            if not closed:
                raise ValueError(f"Unterminated string literal at position {start} in formula {formula!r}.")
            tokens.append(_Token("STRING", "".join(buf), start))
            continue
        if ch == "`":
            start = i
            i += 1
            buf_bt: list[str] = []
            closed = False
            while i < n:
                c = s[i]
                if c == "`":
                    i += 1
                    closed = True
                    break
                buf_bt.append(c)
                i += 1
            if not closed or not buf_bt:
                raise ValueError(f"Malformed backtick identifier at position {start} in formula {formula!r}.")
            tokens.append(_Token("BACKTICK", "".join(buf_bt), start))
            continue
        if ch.isdigit():
            start = i
            has_dot = False
            while i < n and (s[i].isdigit() or (s[i] == "." and not has_dot)):
                if s[i] == ".":
                    has_dot = True
                i += 1
            if i < n and (s[i].isalpha() or s[i] == "_"):
                raise ValueError(
                    f"Invalid identifier starting with digit at position {start} in formula {formula!r}."
                )
            raw_num = s[start:i]
            if has_dot:
                tokens.append(_Token("FLOAT", float(raw_num), start))
            else:
                tokens.append(_Token("INT", int(raw_num), start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (s[i].isalnum() or s[i] in ("_", ".")):
                i += 1
            tokens.append(_Token("IDENT", s[start:i], start))
            continue
        raise ValueError(
            f"Unexpected character {ch!r} at position {i} in formula {formula!r}."
        )
    tokens.append(_Token("EOF", None, n))
    return tokens


def _merge_cat_annotations(
    a: dict[str, Any], b: dict[str, Any], formula: str
) -> dict[str, Any]:
    out = dict(a)
    for var, ref in b.items():
        if var not in out:
            out[var] = ref
        elif ref is _UNSET:
            continue
        elif out[var] is _UNSET:
            out[var] = ref
        elif _canonical_key(out[var]) != _canonical_key(ref):
            raise ValueError(
                f"Conflicting reference levels ({out[var]!r} vs {ref!r}) "
                f"specified for variable {var!r} in formula {formula!r}."
            )
    return out


class _FormulaParser:
    def __init__(self, formula: str, tokens: list[_Token]) -> None:
        self.formula = formula
        self.tokens = tokens
        self.pos = 0
        self.cluster_var: str | None = None

    def _peek(self, offset: int = 0) -> _Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _advance(self) -> _Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _expect(self, kind: str) -> _Token:
        tok = self._peek()
        if tok.kind != kind:
            raise ValueError(
                f"Expected {kind} but got {tok.kind} ({tok.value!r}) at position {tok.pos} "
                f"in formula {self.formula!r}."
            )
        return self._advance()

    def _parse_literal(self) -> Any:
        tok = self._peek()
        if tok.kind == "STRING":
            self._advance()
            return tok.value
        if tok.kind == "INT":
            self._advance()
            return tok.value
        if tok.kind == "FLOAT":
            self._advance()
            return tok.value
        if tok.kind == "MINUS":
            self._advance()
            nxt = self._peek()
            if nxt.kind in ("INT", "FLOAT"):
                self._advance()
                return -nxt.value
            raise ValueError(
                f"Expected numeric literal after '-' at position {tok.pos} in formula {self.formula!r}."
            )
        if tok.kind == "IDENT" and tok.value in ("True", "False"):
            self._advance()
            return tok.value == "True"
        raise ValueError(
            f"Expected literal value (string, number, or bool) at position {tok.pos} "
            f"in formula {self.formula!r}, got {tok.value!r}."
        )

    def _parse_var_name(self) -> str:
        tok = self._peek()
        if tok.kind in ("IDENT", "BACKTICK"):
            self._advance()
            return str(tok.value)
        raise ValueError(
            f"Expected variable name at position {tok.pos} in formula {self.formula!r}, "
            f"got {tok.value!r}."
        )

    def _parse_c_wrapper(self) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        """Parse `C(var)`, `C(var, ref='ctrl')`, or `C(var, Treatment(reference='ctrl'))`."""
        self._expect("IDENT")  # 'C'
        self._expect("LPAREN")
        var = self._parse_var_name()
        ref: Any = _UNSET
        if self._peek().kind == "COMMA":
            self._advance()
            tok = self._peek()
            if tok.kind == "IDENT" and tok.value == "ref" and self._peek(1).kind == "EQ":
                self._advance()
                self._advance()
                ref = self._parse_literal()
            elif tok.kind == "IDENT" and tok.value == "Treatment" and self._peek(1).kind == "LPAREN":
                self._advance()
                self._advance()
                if (
                    self._peek().kind == "IDENT"
                    and self._peek().value in ("ref", "reference")
                    and self._peek(1).kind == "EQ"
                ):
                    self._advance()
                    self._advance()
                    # Explicit keyword `reference=` MUST be followed by a literal value!
                    ref = self._parse_literal()
                elif self._peek().kind != "RPAREN":
                    ref = self._parse_literal()
                self._expect("RPAREN")
            else:
                raise ValueError(
                    f"Unsupported argument {tok.value!r} inside C(...) at position {tok.pos} "
                    f"in formula {self.formula!r}; expected ref=<value> or Treatment(<value>)."
                )
        self._expect("RPAREN")
        return [((var,), {var: ref})]

    def _parenthesized_contains_pipe(self) -> bool:
        depth = 0
        idx = self.pos
        while idx < len(self.tokens):
            k = self.tokens[idx].kind
            if k == "LPAREN":
                depth += 1
            elif k == "RPAREN":
                depth -= 1
                if depth == 0:
                    return False
            elif k == "PIPE" and depth == 1:
                return True
            elif k == "EOF":
                return False
            idx += 1
        return False

    def _parse_random_effect(self) -> str:
        """Parse `(1 | group)` and reject random slopes `(x | group)` or malformed groups."""
        start_tok = self._expect("LPAREN")
        lhs_tokens: list[_Token] = []
        depth = 0
        while True:
            tok = self._peek()
            if tok.kind == "EOF":
                raise ValueError(
                    f"Unclosed '(' at position {start_tok.pos} in formula {self.formula!r}."
                )
            if tok.kind == "PIPE" and depth == 0:
                self._advance()
                break
            if tok.kind == "LPAREN":
                depth += 1
            elif tok.kind == "RPAREN":
                depth -= 1
            lhs_tokens.append(self._advance())

        rhs_tokens: list[_Token] = []
        depth = 0
        while True:
            tok = self._peek()
            if tok.kind == "EOF":
                raise ValueError(
                    f"Unclosed '(' at position {start_tok.pos} in formula {self.formula!r}."
                )
            if tok.kind == "RPAREN" and depth == 0:
                self._advance()
                break
            if tok.kind == "LPAREN":
                depth += 1
            elif tok.kind == "RPAREN":
                depth -= 1
            rhs_tokens.append(self._advance())

        if not (len(lhs_tokens) == 1 and lhs_tokens[0].kind == "INT" and lhs_tokens[0].value == 1):
            lhs_repr = " ".join(str(t.value) for t in lhs_tokens)
            raise ValueError(
                f"Random slopes or non-intercept random effects '({lhs_repr} | ...)' are not supported; "
                f"only random intercepts '(1 | group)' are supported."
            )
        if not (len(rhs_tokens) == 1 and rhs_tokens[0].kind in ("IDENT", "BACKTICK")):
            rhs_repr = " ".join(str(t.value) for t in rhs_tokens)
            raise ValueError(
                f"Random-intercept grouping '(1 | {rhs_repr})' must name a single grouping column."
            )
        return str(rhs_tokens[0].value)

    def _interact_term_lists(
        self,
        left: list[tuple[tuple[str, ...], dict[str, Any]]],
        right: list[tuple[tuple[str, ...], dict[str, Any]]],
    ) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        out: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        seen: set[frozenset[str]] = set()
        for t1, c1 in left:
            s1 = set(t1)
            for t2, c2 in right:
                overlap = s1.intersection(t2)
                if overlap:
                    dup = sorted(overlap)[0]
                    raise ValueError(
                        f"Duplicate variable {dup!r} in interaction term in formula {self.formula!r}."
                    )
                merged = t1 + t2
                key = frozenset(merged)
                if key in seen:
                    raise ValueError(
                        f"Duplicate interaction term '{':'.join(merged)}' in formula {self.formula!r}."
                    )
                seen.add(key)
                out.append((merged, _merge_cat_annotations(c1, c2, self.formula)))
        return out

    def _cross_term_lists(
        self,
        left: list[tuple[tuple[str, ...], dict[str, Any]]],
        right: list[tuple[tuple[str, ...], dict[str, Any]]],
    ) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        out: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        seen: set[frozenset[str]] = set()
        for t, cats in left + right + self._interact_term_lists(left, right):
            key = frozenset(t)
            if key in seen:
                raise ValueError(
                    f"Duplicate term '{':'.join(t)}' produced by '*' crossing in formula {self.formula!r}."
                )
            seen.add(key)
            out.append((t, dict(cats)))
        return out

    def _parse_fixed_atom(self) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        tok = self._peek()
        if tok.kind == "IDENT" and tok.value == "C" and self._peek(1).kind == "LPAREN":
            return self._parse_c_wrapper()
        if tok.kind in ("IDENT", "BACKTICK"):
            self._advance()
            return [((str(tok.value),), {})]
        if tok.kind == "LPAREN":
            if self._parenthesized_contains_pipe():
                raise ValueError(
                    f"Random-effect term '(1 | group)' cannot appear inside an interaction, "
                    f"crossing, or nested group in formula {self.formula!r}."
                )
            self._advance()
            inner = self._parse_fixed_sum()
            self._expect("RPAREN")
            return inner
        if tok.kind in ("INT", "FLOAT"):
            raise ValueError(
                f"Numeric literal {tok.value!r} cannot be used inside a fixed-effect term "
                f"at position {tok.pos} in formula {self.formula!r}."
            )
        raise ValueError(
            f"Unexpected token {tok.value!r} at position {tok.pos} in formula {self.formula!r}."
        )

    def _parse_fixed_inter(self) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        left = self._parse_fixed_atom()
        while self._peek().kind == "COLON":
            self._advance()
            right = self._parse_fixed_atom()
            left = self._interact_term_lists(left, right)
        return left

    def _parse_fixed_prod(self) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        left = self._parse_fixed_inter()
        while self._peek().kind == "STAR":
            self._advance()
            right = self._parse_fixed_inter()
            left = self._cross_term_lists(left, right)
        return left

    def _parse_fixed_sum(self) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        """Parse parenthesized fixed-effect additive group `(a + b)`."""
        entries = list(self._parse_fixed_prod())
        keys = [frozenset(t) for t, _ in entries]
        while self._peek().kind in ("PLUS", "MINUS"):
            op = self._advance().kind
            rhs = self._parse_fixed_prod()
            if op == "PLUS":
                for t, cats in rhs:
                    k = frozenset(t)
                    if k in keys:
                        raise ValueError(
                            f"Duplicate term '{':'.join(t)}' in formula {self.formula!r}."
                        )
                    entries.append((t, dict(cats)))
                    keys.append(k)
            else:
                for t, _ in rhs:
                    k = frozenset(t)
                    if k not in keys:
                        raise ValueError(
                            f"Cannot subtract term '{':'.join(t)}' that is not present in group "
                            f"in formula {self.formula!r}."
                        )
                    idx = keys.index(k)
                    entries.pop(idx)
                    keys.pop(idx)
        if not entries:
            raise ValueError(f"Empty parenthesized expression in formula {self.formula!r}.")
        return entries

    def parse(self) -> FormulaSpec:
        if self._peek().kind != "TILDE":
            raise ValueError(
                f"Formula must be a right-hand-side Wilkinson formula starting with '~', "
                f"got {self.formula!r}."
            )
        self._advance()
        if self._peek().kind == "EOF":
            raise ValueError(f"Formula {self.formula!r} has an empty right-hand side.")

        explicit_intercept: bool | None = None
        entries: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        term_keys: list[frozenset[str]] = []

        def _set_intercept(val: bool) -> None:
            nonlocal explicit_intercept
            if explicit_intercept is not None:
                raise ValueError(
                    f"Duplicate or conflicting intercept directive in formula {self.formula!r}."
                )
            explicit_intercept = val

        first = True
        while True:
            sign = "+"
            tok = self._peek()
            if first:
                if tok.kind == "MINUS":
                    if self._peek(1).kind == "INT" and self._peek(1).value == 1:
                        self._advance()
                        sign = "-"
                    else:
                        raise ValueError(
                            f"Unexpected leading '-' at position {tok.pos} in formula {self.formula!r}."
                        )
                elif tok.kind == "PLUS":
                    raise ValueError(
                        f"Unexpected leading '+' at position {tok.pos} in formula {self.formula!r}."
                    )
                first = False
            else:
                if tok.kind == "EOF":
                    break
                if tok.kind == "PLUS":
                    self._advance()
                    sign = "+"
                elif tok.kind == "MINUS":
                    self._advance()
                    sign = "-"
                else:
                    raise ValueError(
                        f"Expected '+' or '-' before {tok.value!r} at position {tok.pos} "
                        f"in formula {self.formula!r}."
                    )

            cur = self._peek()
            if cur.kind == "EOF":
                raise ValueError(
                    f"Trailing operator {sign!r} at end of formula {self.formula!r}."
                )

            if cur.kind == "INT":
                if self._peek(1).kind in ("STAR", "COLON"):
                    raise ValueError(
                        f"Intercept literal {cur.value!r} cannot be combined with '*' or ':' "
                        f"in formula {self.formula!r}."
                    )
                val = cur.value
                self._advance()
                if val == 0:
                    if sign == "-":
                        raise ValueError(f"Invalid '- 0' directive in formula {self.formula!r}.")
                    _set_intercept(False)
                elif val == 1:
                    _set_intercept(sign == "+")
                else:
                    raise ValueError(
                        f"Unexpected integer literal {val!r} in formula {self.formula!r}; "
                        f"only 0 and 1 are valid intercept directives."
                    )
                continue

            if cur.kind == "LPAREN" and self._parenthesized_contains_pipe():
                if sign == "-":
                    raise ValueError(
                        f"Cannot subtract random-intercept term in formula {self.formula!r}."
                    )
                grp = self._parse_random_effect()
                if self._peek().kind in ("STAR", "COLON"):
                    raise ValueError(
                        f"Random-intercept term '(1 | {grp})' cannot be combined with '*' or ':' "
                        f"in formula {self.formula!r}."
                    )
                if self.cluster_var is not None:
                    raise ValueError(
                        f"Multiple random-intercept cluster terms ('{self.cluster_var}' and '{grp}') "
                        f"are not supported in formula {self.formula!r}."
                    )
                self.cluster_var = grp
                continue

            parsed = self._parse_fixed_prod()
            if sign == "+":
                for t, cats in parsed:
                    k = frozenset(t)
                    if k in term_keys:
                        raise ValueError(
                            f"Duplicate term '{':'.join(t)}' in formula {self.formula!r}."
                        )
                    entries.append((t, dict(cats)))
                    term_keys.append(k)
            else:
                for t, _ in parsed:
                    k = frozenset(t)
                    if k not in term_keys:
                        raise ValueError(
                            f"Cannot subtract term '{':'.join(t)}' that is not present in formula "
                            f"{self.formula!r}."
                        )
                    idx = term_keys.index(k)
                    entries.pop(idx)
                    term_keys.pop(idx)

        include_intercept = True if explicit_intercept is None else explicit_intercept
        if not include_intercept and not entries:
            raise ValueError(
                f"Formula {self.formula!r} produces an empty design matrix "
                f"(no intercept and no fixed-effect terms)."
            )

        # Canonical Wilkinson ordering: lower-order terms before higher-order interactions
        ordered_entries = [
            e for _, e in sorted(enumerate(entries), key=lambda pair: (len(pair[1][0]), pair[0]))
        ]
        ordered_terms = tuple(t for t, _ in ordered_entries)

        # Aggregate C(...) annotations strictly from surviving terms (subtracted C(x) never leaks!)
        merged_cats: dict[str, Any] = {}
        for _, cats in ordered_entries:
            merged_cats = _merge_cat_annotations(merged_cats, cats, self.formula)

        ordered_vars: list[str] = []
        seen_vars: set[str] = set()
        for t in ordered_terms:
            for v in t:
                if v not in seen_vars:
                    seen_vars.add(v)
                    ordered_vars.append(v)

        cat_vars_out = tuple(v for v in ordered_vars if v in merged_cats)
        cat_refs_out = {
            v: merged_cats[v]
            for v in ordered_vars
            if v in merged_cats and merged_cats[v] is not _UNSET
        }

        return FormulaSpec(
            formula=self.formula,
            include_intercept=include_intercept,
            terms=ordered_terms,
            variables=tuple(ordered_vars),
            categorical_vars=cat_vars_out,
            reference_levels=cat_refs_out,
            cluster_var=self.cluster_var,
        )


def parse_formula(formula: str) -> FormulaSpec:
    """Parse an R/Wilkinson-style RHS formula into a validated `FormulaSpec`.

    Examples
    --------
    - ``"~ condition"``
    - ``"~ condition + lab"``
    - ``"~ 0 + condition"`` or ``"~ condition + lab - 1"``
    - ``"~ condition * batch"`` or ``"~ condition + batch + condition:batch"``
    - ``"~ condition + lab + (1 | donor)"``
    - ``"~ C(condition, ref='ctrl') + age + (1 | hospital)"``
    """
    tokens = _tokenize_formula(formula)
    return _FormulaParser(formula, tokens).parse()


# ---------------------------------------------------------------------------
# Metadata Duck-Typing & Missing/Type Validation (Zero Pandas)
# ---------------------------------------------------------------------------


def _is_scalar_missing(val: Any) -> bool:
    if val is None or val is np.ma.masked:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(math.isnan(float(val)))
    if isinstance(val, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(val))
    tname = type(val).__name__
    if tname in ("NAType", "NaTType", "MaskedConstant"):
        return True
    return False


def _duplicate_column_names(table: Any) -> set[str]:
    """Return the set of duplicated column names (as strings) for DataFrame-like tables."""
    if isinstance(table, Mapping) or not hasattr(table, "columns"):
        return set()
    counts: dict[str, int] = {}
    for c in table.columns:
        k = str(c)
        counts[k] = counts.get(k, 0) + 1
    return {k for k, cnt in counts.items() if cnt > 1}


def _coerce_pandas_extension_1d(raw_col: Any) -> np.ndarray:
    """Coerce a 1-D Series/ExtensionArray (including pandas 3.x & PyArrow dtypes) to a clean NumPy array.

    Handles `Int8`..`Int64`, `UInt8`..`UInt64`, `Float32`/`Float64`, `boolean`, `string`/`StringDtype`,
    and `ArrowDtype` (`int64[pyarrow]`, `double[pyarrow]`, `bool[pyarrow]`, `string[pyarrow]`, etc.)
    without importing pandas or pyarrow.
    """
    if isinstance(raw_col, (np.ma.MaskedArray, np.ndarray)):
        return raw_col
    dtype = getattr(raw_col, "dtype", None)
    dtype_cls = type(dtype).__name__ if dtype is not None else ""
    dtype_str = str(dtype) if dtype is not None else ""
    dtype_low = dtype_str.lower()
    is_arrow = (
        dtype_cls == "ArrowDtype"
        or hasattr(dtype, "pyarrow_dtype")
        or "[pyarrow]" in dtype_low
    )
    is_ext_int = dtype_cls in (
        "Int8Dtype",
        "Int16Dtype",
        "Int32Dtype",
        "Int64Dtype",
        "UInt8Dtype",
        "UInt16Dtype",
        "UInt32Dtype",
        "UInt64Dtype",
    ) or (
        is_arrow
        and any(
            tok in dtype_low
            for tok in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
        )
    )
    is_ext_float = dtype_cls in ("Float32Dtype", "Float64Dtype") or (
        is_arrow and any(tok in dtype_low for tok in ("float", "double", "halffloat", "decimal"))
    )
    is_ext_bool = dtype_cls == "BooleanDtype" or (is_arrow and ("bool" in dtype_low))
    is_ext_str = (
        dtype_cls == "StringDtype"
        or dtype_low in ("string", "str")
        or (is_arrow and any(tok in dtype_low for tok in ("string", "utf8", "binary")))
    )

    if hasattr(raw_col, "to_numpy"):
        if is_ext_float:
            try:
                return np.asarray(
                    raw_col.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64
                )
            except TypeError:
                pass
        elif is_ext_int:
            target_dt: Any = np.uint64 if "uint64" in dtype_low else np.int64
            try:
                return np.asarray(raw_col.to_numpy(dtype=target_dt))
            except (TypeError, ValueError):
                try:
                    return np.asarray(
                        raw_col.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64
                    )
                except TypeError:
                    pass
        elif is_ext_bool:
            try:
                return np.asarray(raw_col.to_numpy(dtype=bool), dtype=bool)
            except (TypeError, ValueError):
                pass
        elif is_ext_str:
            try:
                arr_s = np.asarray(raw_col.to_numpy(dtype=object), dtype=object)
                if arr_s.size > 0 and any(hasattr(v, "as_py") for v in arr_s.flat):
                    out_s = np.empty(arr_s.shape, dtype=object)
                    out_s.flat[:] = [v.as_py() if hasattr(v, "as_py") else v for v in arr_s.flat]
                    return out_s
                return arr_s
            except TypeError:
                pass
        arr = np.asarray(raw_col.to_numpy())
        if arr.dtype == object and arr.size > 0 and any(hasattr(v, "as_py") for v in arr.flat):
            unboxed = [v.as_py() if hasattr(v, "as_py") else v for v in arr.flat]
            if all(isinstance(v, (bool, np.bool_)) for v in unboxed):
                return np.asarray(unboxed, dtype=bool).reshape(arr.shape)
            if all(
                isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
                for v in unboxed
            ):
                return np.asarray(unboxed, dtype=np.int64).reshape(arr.shape)
            if all(
                isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, (bool, np.bool_))
                for v in unboxed
            ):
                return np.asarray(unboxed, dtype=np.float64).reshape(arr.shape)
            out_o = np.empty(arr.shape, dtype=object)
            out_o.flat[:] = unboxed
            return out_o
        return arr
    return np.asarray(raw_col)


def _snap_block_constant_noise(
    vals: np.ndarray,
    block_groups: Sequence[np.ndarray],
    *,
    rtol: float = 1e-12,
) -> np.ndarray:
    """Snap IEEE-754 floating-point aggregation noise (e.g. `groupby('donor').mean()`) on block-constant float64 covariates.

    When a numeric covariate is constant within every block of a supplied partition up to
    relative IEEE-754 rounding tolerance, replaces each block's entries with a single exact,
    permutation-invariant float64 representative (`mean(sort(block_vals))`).
    """
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not block_groups:
        return arr
    col_absmax = float(np.max(np.abs(arr)))
    if not math.isfinite(col_absmax) or col_absmax <= 0.0:
        return arr
    col_ptp = float(np.ptp(arr))

    out = arr
    for grp in block_groups:
        if grp is None or len(grp) != arr.size:
            continue
        buckets: dict[tuple[Any, Any], list[int]] = {}
        for idx_i, raw_b in enumerate(grp):
            b_val = raw_b.item() if isinstance(raw_b, np.generic) else raw_b
            buckets.setdefault(_canonical_key(b_val), []).append(idx_i)
        if len(buckets) >= arr.size:
            continue

        all_blocks_const = True
        any_noise = False
        block_snaps: list[tuple[np.ndarray, float]] = []
        for idx_list in buckets.values():
            if len(idx_list) < 2:
                continue
            idx_arr = np.asarray(idx_list, dtype=np.int64)
            v_b = out[idx_arr]
            span_b = float(np.ptp(v_b))
            if span_b == 0.0:
                continue
            scale_b = max(float(np.max(np.abs(v_b))), col_absmax)
            tol_b = rtol * scale_b
            if span_b > tol_b or (col_ptp > tol_b and span_b > 1e-10 * col_ptp):
                all_blocks_const = False
                break
            any_noise = True
            block_snaps.append((idx_arr, float(np.mean(np.sort(v_b)))))

        if all_blocks_const and any_noise:
            if out is arr:
                out = arr.copy()
            for idx_arr, rep in block_snaps:
                out[idx_arr] = rep
    return out


def _extract_column_values(
    metadata: Any,
    col_name: str,
    *,
    row_perm: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Extract a validated 1-D numpy array for `col_name` without losing missingness or masks."""
    if col_name in _duplicate_column_names(metadata):
        raise ValueError(
            f"Metadata contains duplicate column name {col_name!r}; disambiguate or drop duplicate columns."
        )
    raw_col = metadata[col_name]
    is_explicit_cat = hasattr(raw_col, "cat") or (
        hasattr(raw_col, "categories") and hasattr(raw_col, "codes")
    )

    # 1. NumPy MaskedArray: check mask BEFORE np.asarray drops it!
    if isinstance(raw_col, np.ma.MaskedArray):
        if raw_col.ndim != 1:
            raise ValueError(
                f"Metadata column {col_name!r} must be 1-D, got shape {raw_col.shape}."
            )
        mask = np.ma.getmaskarray(raw_col)
        if row_perm is not None:
            mask = mask[row_perm]
        if bool(np.any(mask)):
            raise ValueError(f"Column {col_name!r} contains missing/masked values.")
        arr = np.asarray(raw_col.data)
        if row_perm is not None:
            arr = arr[row_perm]
    else:
        # 2. Pandas Series / ExtensionArray / Index: check .isna() first
        has_isna_method = callable(getattr(raw_col, "isna", None))
        if has_isna_method:
            na_mask = np.asarray(raw_col.isna(), dtype=bool).reshape(-1)
            if row_perm is not None:
                na_mask = na_mask[row_perm]
            if bool(np.any(na_mask)):
                raise ValueError(
                    f"Column {col_name!r} contains missing values (NaN/None/NA)."
                )
        elif not isinstance(raw_col, np.ndarray):
            # 3. Plain Python sequence: inspect raw elements BEFORE np.asarray stringifies np.nan!
            seq_vals = list(raw_col)
            if row_perm is not None:
                seq_vals = [seq_vals[int(i)] for i in row_perm]
            for v in seq_vals:
                if _is_scalar_missing(v):
                    raise ValueError(
                        f"Column {col_name!r} contains missing values (None/NaN/NA)."
                    )
                if isinstance(v, (complex, np.complexfloating)):
                    raise ValueError(
                        f"Column {col_name!r} contains complex values, which are not supported."
                    )
                if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                    raise ValueError(
                        f"Column {col_name!r} contains non-finite values (Inf/-Inf)."
                    )
            raw_col = seq_vals
            row_perm = None

        if hasattr(raw_col, "to_numpy"):
            arr = _coerce_pandas_extension_1d(raw_col)
        elif isinstance(raw_col, list) and len(raw_col) > 0:
            kinds_col: set[str] = set()
            for _v in raw_col:
                if isinstance(_v, (bool, np.bool_)):
                    kinds_col.add("bool")
                elif isinstance(_v, (int, float, np.integer, np.floating)):
                    kinds_col.add("num")
                elif isinstance(_v, (str, np.str_)):
                    kinds_col.add("str")
                elif isinstance(_v, (bytes, np.bytes_)):
                    kinds_col.add("bytes")
                else:
                    kinds_col.add(type(_v).__qualname__)
            if len(kinds_col) > 1 or any(isinstance(_v, tuple) for _v in raw_col):
                arr = np.empty(len(raw_col), dtype=object)
                arr[:] = raw_col
            else:
                arr = np.asarray(raw_col)
        else:
            arr = np.asarray(raw_col)
        if arr.ndim != 1:
            raise ValueError(
                f"Metadata column {col_name!r} must be 1-D, got shape {arr.shape}."
            )
        if row_perm is not None:
            arr = arr[row_perm]

    # 4. Validate dtypes & missing/non-finite/complex values on the final ndarray
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(
            f"Column {col_name!r} contains complex values, which are not supported."
        )
    if np.issubdtype(arr.dtype, np.floating):
        if bool(np.any(np.isnan(arr))):
            raise ValueError(f"Column {col_name!r} contains missing values (NaN).")
        if bool(np.any(np.isinf(arr))):
            raise ValueError(f"Column {col_name!r} contains non-finite values (Inf/-Inf).")
    elif np.issubdtype(arr.dtype, np.datetime64) or np.issubdtype(arr.dtype, np.timedelta64):
        if bool(np.any(np.isnat(arr))):
            raise ValueError(f"Column {col_name!r} contains missing values (NaT).")
    elif arr.dtype == object:
        for v in arr:
            if _is_scalar_missing(v):
                raise ValueError(
                    f"Column {col_name!r} contains missing values (None/NaN/NA)."
                )
            if isinstance(v, (complex, np.complexfloating)):
                raise ValueError(
                    f"Column {col_name!r} contains complex values, which are not supported."
                )
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                raise ValueError(
                    f"Column {col_name!r} contains non-finite values (Inf/-Inf)."
                )

    return arr, is_explicit_cat


def _metadata_schema(metadata: Any) -> tuple[set[str], int, Any]:
    """Return `(available_columns, n_rows, column_accessor)` for dict, structured ndarray, or DataFrame."""
    if isinstance(metadata, Mapping):
        cols = set(str(k) for k in metadata.keys())
        if not cols:
            raise ValueError("metadata mapping is empty.")
        n_rows: int | None = None
        for k, v in metadata.items():
            if isinstance(v, np.ma.MaskedArray):
                if v.ndim != 1:
                    raise ValueError(f"metadata column {k!r} must be 1-D, got shape {v.shape}.")
                cur_len = int(v.shape[0])
            elif isinstance(v, np.ndarray):
                if v.ndim != 1:
                    raise ValueError(f"metadata column {k!r} must be 1-D, got shape {v.shape}.")
                cur_len = int(v.shape[0])
            elif hasattr(v, "to_numpy") and hasattr(v, "__len__"):
                if getattr(v, "ndim", 1) != 1:
                    raise ValueError(
                        f"metadata column {k!r} must be 1-D, got shape {getattr(v, 'shape', None)}."
                    )
                cur_len = int(len(v))
            else:
                seq = list(v)
                cur_len = len(seq)
            if n_rows is None:
                n_rows = cur_len
            elif cur_len != n_rows:
                raise ValueError(
                    f"metadata column {k!r} has length {cur_len}, expected {n_rows}."
                )
        assert n_rows is not None
        if n_rows < 1:
            raise ValueError("metadata must contain at least 1 observation.")
        return cols, n_rows, metadata

    if isinstance(metadata, np.ndarray) and metadata.dtype.names is not None:
        if metadata.ndim != 1:
            raise ValueError(
                f"Structured numpy metadata must be 1-D, got shape {metadata.shape}."
            )
        if metadata.shape[0] < 1:
            raise ValueError("metadata must contain at least 1 observation.")
        return set(metadata.dtype.names), int(metadata.shape[0]), metadata

    if hasattr(metadata, "columns") and hasattr(metadata, "__getitem__") and hasattr(metadata, "__len__"):
        cols_list = [str(c) for c in metadata.columns]
        n_rows = int(len(metadata))
        if n_rows < 1:
            raise ValueError("metadata must contain at least 1 observation.")
        return set(cols_list), n_rows, metadata

    raise TypeError(
        "metadata must be a dict/Mapping of 1-D sequences, a structured NumPy array, "
        f"or a DataFrame-like object with `.columns`, got {type(metadata).__name__}."
    )


def _classify_and_encode_column(
    col_name: str,
    arr: np.ndarray,
    *,
    force_categorical: bool,
    ref_level: Any,
) -> tuple[str, np.ndarray, list[Any] | None]:
    """Classify column as 'numeric' or 'categorical' and return deterministic coding inputs."""
    if not force_categorical:
        if np.issubdtype(arr.dtype, np.bool_):
            force_categorical = True
        elif np.issubdtype(arr.dtype, np.complexfloating):
            raise ValueError(
                f"Numeric column {col_name!r} contains complex values, which are not supported."
            )
        elif np.issubdtype(arr.dtype, np.number):
            vals = arr.astype(np.float64, copy=False)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Numeric column {col_name!r} contains non-finite values.")
            if float(np.ptp(vals)) == 0.0:
                raise ValueError(
                    f"Numeric column {col_name!r} is constant (zero variance)."
                )
            return "numeric", vals, None
        elif arr.dtype == object:
            all_num = all(
                isinstance(x, (int, float, np.integer, np.floating))
                and not isinstance(x, (bool, np.bool_))
                for x in arr
            )
            if all_num:
                vals = np.array([float(x) for x in arr], dtype=np.float64)
                if not np.all(np.isfinite(vals)):
                    raise ValueError(f"Numeric column {col_name!r} contains non-finite values.")
                if float(np.ptp(vals)) == 0.0:
                    raise ValueError(
                        f"Numeric column {col_name!r} is constant (zero variance)."
                    )
                return "numeric", vals, None
            force_categorical = True
        else:
            force_categorical = True

    py_vals = [x.item() if isinstance(x, np.generic) else x for x in arr]
    unique_raw: list[Any] = []
    seen_keys: set[tuple[Any, Any]] = set()
    for v in py_vals:
        k = _canonical_key(v)
        if k not in seen_keys:
            seen_keys.add(k)
            unique_raw.append(v)

    try:
        sorted_levels = sorted(unique_raw)
    except TypeError as exc:
        raise ValueError(
            f"Categorical column {col_name!r} contains mutually incomparable mixed types: {unique_raw!r}."
        ) from exc

    if len(sorted_levels) < 2:
        raise ValueError(
            f"Categorical column {col_name!r} is constant (only 1 unique level: {sorted_levels[0]!r})."
        )

    if ref_level is not _UNSET:
        ref_k = _canonical_key(ref_level)
        matched_idx: int | None = None
        for idx, lv in enumerate(sorted_levels):
            if _canonical_key(lv) == ref_k:
                matched_idx = idx
                break
        if matched_idx is None:
            raise ValueError(
                f"Reference level {ref_level!r} not found in column {col_name!r}; "
                f"available levels: {sorted_levels!r}."
            )
        ref_canonical = sorted_levels[matched_idx]
        levels = [ref_canonical] + [
            lv for j, lv in enumerate(sorted_levels) if j != matched_idx
        ]
    else:
        levels = sorted_levels

    level_lookup: dict[tuple[Any, Any], int] = {
        _canonical_key(lv): idx for idx, lv in enumerate(levels)
    }
    codes = np.array([level_lookup[_canonical_key(v)] for v in py_vals], dtype=np.int64)
    return "categorical", codes, levels


# ---------------------------------------------------------------------------
# Design Matrix & Contrast Builder (`design_from_formula`)
# ---------------------------------------------------------------------------


def _build_contrast_vector(
    contrast: str | tuple[str, Any, Any] | Mapping[str, float],
    column_names: list[str],
    main_var_info: dict[str, dict[str, Any]],
) -> np.ndarray:
    F = len(column_names)
    col_to_idx = {name: i for i, name in enumerate(column_names)}
    c = np.zeros(F, dtype=np.float64)

    if isinstance(contrast, str):
        if contrast in col_to_idx:
            c[col_to_idx[contrast]] = 1.0
            return c
        if contrast in main_var_info:
            info = main_var_info[contrast]
            if info["kind"] == "numeric":
                c[info["col_idx"]] = 1.0
                return c
            levels = info["levels"]
            if len(levels) != 2:
                raise ValueError(
                    f"Contrast variable {contrast!r} has {len(levels)} levels ({levels!r}); "
                    f"specify a 3-tuple contrast=({contrast!r}, case_level, ref_level) "
                    f"or a dict mapping column names to weights."
                )
            lv_map = info["level_col_idx"]
            k_case = _canonical_key(levels[1])
            k_ref = _canonical_key(levels[0])
            if k_case in lv_map:
                c[lv_map[k_case]] += 1.0
            if k_ref in lv_map:
                c[lv_map[k_ref]] -= 1.0
            return c
        raise ValueError(
            f"Unknown contrast {contrast!r}; available design columns: {column_names!r}."
        )

    if isinstance(contrast, tuple):
        if len(contrast) != 3:
            raise ValueError(
                f"Tuple contrast must have 3 elements (variable, case_level, ref_level), "
                f"got length {len(contrast)}: {contrast!r}."
            )
        var, lv_case, lv_ref = contrast
        if not isinstance(var, str):
            raise ValueError(
                f"First element of tuple contrast must be a variable name string, got {var!r}."
            )
        if var not in main_var_info:
            raise ValueError(
                f"Variable {var!r} does not have a main-effect term in the formula."
            )
        info = main_var_info[var]
        if info["kind"] != "categorical":
            raise ValueError(
                f"Tuple contrast ({var!r}, {lv_case!r}, {lv_ref!r}) requires a categorical variable; "
                f"{var!r} is numeric (use contrast={var!r} instead)."
            )
        levels = info["levels"]
        valid_keys = {_canonical_key(lv) for lv in levels}
        k_case = _canonical_key(lv_case)
        k_ref = _canonical_key(lv_ref)
        if k_case not in valid_keys:
            raise ValueError(
                f"Level {lv_case!r} not found in categorical variable {var!r}; "
                f"available levels: {levels!r}."
            )
        if k_ref not in valid_keys:
            raise ValueError(
                f"Level {lv_ref!r} not found in categorical variable {var!r}; "
                f"available levels: {levels!r}."
            )
        if k_case == k_ref:
            raise ValueError(
                f"Case and reference levels in contrast ({var!r}, {lv_case!r}, {lv_ref!r}) must differ."
            )

        lv_map = info["level_col_idx"]
        if k_case in lv_map:
            c[lv_map[k_case]] += 1.0
        if k_ref in lv_map:
            c[lv_map[k_ref]] -= 1.0
        return c

    if isinstance(contrast, Mapping):
        if len(contrast) == 0:
            raise ValueError("Dict contrast must not be empty.")
        for col_name, weight in contrast.items():
            if not isinstance(col_name, str) or col_name not in col_to_idx:
                raise ValueError(
                    f"Unknown design column {col_name!r} in dict contrast; "
                    f"available columns: {column_names!r}."
                )
            if isinstance(weight, (bool, np.bool_)):
                raise ValueError(f"Contrast weight for {col_name!r} must be numeric, not bool.")
            w_f = float(weight)
            if not math.isfinite(w_f):
                raise ValueError(f"Contrast weight for {col_name!r} must be finite, got {weight!r}.")
            c[col_to_idx[col_name]] += w_f
        if not np.any(c != 0.0):
            raise ValueError("Contrast vector is identically zero.")
        return c

    raise TypeError(
        "contrast must be None, a string, a (variable, case_level, ref_level) 3-tuple, "
        f"or a dict mapping column names to weights; got {type(contrast).__name__}."
    )


def design_from_formula(
    formula: str,
    metadata: Any,
    *,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float] | None = None,
    contrasts: Mapping[str, str | tuple[str, Any, Any] | Mapping[str, float]] | None = None,
    reference_levels: Mapping[str, Any] | None = None,
    _row_perm: np.ndarray | None = None,
    _snap_clusters: Any = None,
) -> dict[str, Any]:
    """Build a full-rank float64 design matrix `X`, clusters, and contrast(s) from a Wilkinson formula.

    Parameters
    ----------
    formula : str
        Right-hand-side Wilkinson formula (e.g., ``"~ condition + lab + (1 | donor)"``).
    metadata : dict | structured ndarray | DataFrame-like
        Sample metadata table with 1-D columns of equal length `N`.
    contrast : str | tuple[str, Any, Any] | dict[str, float] | None, optional
        Single ergonomic contrast specification:
          - ``"condition"`` (2-level categorical or numeric covariate, or exact column name)
          - ``("condition", "treated", "ctrl")`` (exact level-vs-level difference vector)
          - ``{"condition[T.treated]": 1.0, "condition[T.basal]": -1.0}`` (linear combination)
    contrasts : dict[str, contrast_spec] | None, optional
        Named mapping of multiple ergonomic contrast specifications (mutually exclusive with
        ``contrast``), returned as ``{"contrasts": {name: vector}}`` ready for single-pass
        multi-contrast ``run_de(..., contrasts=des["contrasts"])``.
    reference_levels : dict[str, Any] | None, optional
        Explicit reference levels per categorical variable (forces categorical coding).

    Returns
    -------
    dict
        ``{"X", "column_names", "clusters", "cluster_name", "contrast_vector", "contrasts", "formula_spec", "levels"}``.
    """
    if contrast is not None and contrasts is not None:
        raise ValueError("Pass either 'contrast' or 'contrasts', not both.")
    spec = parse_formula(formula)
    avail_cols, n_rows, accessor = _metadata_schema(metadata)

    ref_map: dict[str, Any] = dict(spec.reference_levels)
    forced_cats: set[str] = set(spec.categorical_vars)
    if reference_levels is not None:
        if not isinstance(reference_levels, Mapping):
            raise TypeError(
                f"reference_levels must be a dict/Mapping, got {type(reference_levels).__name__}."
            )
        for k, v in reference_levels.items():
            if k not in spec.variables:
                raise ValueError(
                    f"reference_levels contains variable {k!r} not used in formula {formula!r}."
                )
            if k in ref_map and _canonical_key(ref_map[k]) != _canonical_key(v):
                raise ValueError(
                    f"Conflicting reference levels for {k!r}: formula C(..., ref={ref_map[k]!r}) "
                    f"vs reference_levels={v!r}."
                )
            ref_map[k] = v
            forced_cats.add(k)

    needed_cols = list(spec.variables)
    if spec.cluster_var is not None and spec.cluster_var not in needed_cols:
        needed_cols.append(spec.cluster_var)
    missing_cols = [c for c in needed_cols if c not in avail_cols]
    if missing_cols:
        raise ValueError(
            f"Formula references missing metadata column(s): {missing_cols!r}. "
            f"Available columns: {sorted(avail_cols)!r}."
        )
    dup_cols = _duplicate_column_names(metadata)
    bad_dups = [c for c in needed_cols if c in dup_cols]
    if bad_dups:
        raise ValueError(
            f"Metadata contains duplicate column name(s) referenced by formula: {bad_dups!r}. "
            f"Disambiguate or drop duplicate columns before parsing."
        )

    N = int(_row_perm.size) if _row_perm is not None else n_rows

    var_data: dict[str, tuple[str, np.ndarray, list[Any] | None]] = {}
    levels_out: dict[str, list[Any]] = {}
    for var in spec.variables:
        arr, is_exp_cat = _extract_column_values(accessor, var, row_perm=_row_perm)
        kind, vals, lvls = _classify_and_encode_column(
            var,
            arr,
            force_categorical=(var in forced_cats or is_exp_cat),
            ref_level=ref_map.get(var, _UNSET),
        )
        var_data[var] = (kind, vals, lvls)
        if lvls is not None:
            levels_out[var] = list(lvls)

    clusters: np.ndarray | None = None
    if spec.cluster_var is not None:
        cl_arr, _ = _extract_column_values(accessor, spec.cluster_var, row_perm=_row_perm)
        clusters = np.asarray(cl_arr).copy()

    # Snap IEEE-754 floating-point aggregation noise (e.g. `groupby('donor').mean()`)
    # on numeric float64 covariates that are constant within cluster/categorical blocks.
    snap_groups: list[np.ndarray] = []
    if clusters is not None:
        snap_groups.append(clusters)
    if _snap_clusters is not None:
        snap_groups.append(np.asarray(_snap_clusters))
    for var in spec.variables:
        kind_v, vals_v, _ = var_data[var]
        if kind_v == "categorical":
            snap_groups.append(vals_v)
    if snap_groups:
        for var in spec.variables:
            kind_v, vals_v, lvls_v = var_data[var]
            if kind_v == "numeric":
                snapped = _snap_block_constant_noise(vals_v, snap_groups)
                if float(np.ptp(snapped)) == 0.0:
                    raise ValueError(
                        f"Numeric column {var!r} is constant (zero variance after snapping "
                        f"IEEE-754 floating-point aggregation noise)."
                    )
                var_data[var] = (kind_v, snapped, lvls_v)

    col_arrays: list[np.ndarray] = []
    column_names: list[str] = []
    spanned_subsets: set[frozenset[str]] = set()
    main_var_info: dict[str, dict[str, Any]] = {}

    if spec.include_intercept:
        col_arrays.append(np.ones(N, dtype=np.float64))
        column_names.append("Intercept")
        spanned_subsets.add(frozenset())

    for term in spec.terms:
        term_set = frozenset(term)
        factor_blocks: list[list[tuple[str, np.ndarray, Any]]] = []
        full_coded_cat_vars: list[str] = []
        all_categorical = True

        for var in term:
            kind, vals, lvls = var_data[var]
            if kind == "numeric":
                all_categorical = False
                factor_blocks.append([(var, vals, None)])
            else:
                assert lvls is not None
                sub_without = term_set - {var}
                use_reduced = sub_without in spanned_subsets
                block: list[tuple[str, np.ndarray, Any]] = []
                if use_reduced:
                    for code_idx in range(1, len(lvls)):
                        block.append(
                            (
                                f"{var}[T.{lvls[code_idx]}]",
                                (vals == code_idx).astype(np.float64),
                                lvls[code_idx],
                            )
                        )
                else:
                    full_coded_cat_vars.append(var)
                    for code_idx in range(len(lvls)):
                        block.append(
                            (
                                f"{var}[{lvls[code_idx]}]",
                                (vals == code_idx).astype(np.float64),
                                lvls[code_idx],
                            )
                        )
                factor_blocks.append(block)

        # Cartesian product across factors in term
        cur_cols: list[tuple[str, np.ndarray, Any]] = factor_blocks[0]
        for nxt_block in factor_blocks[1:]:
            combined: list[tuple[str, np.ndarray, Any]] = []
            for n1, v1, _ in cur_cols:
                for n2, v2, _ in nxt_block:
                    combined.append((f"{n1}:{n2}", v1 * v2, None))
            cur_cols = combined

        # Exact Patsy/Wilkinson marginality for pure-categorical interactions when Intercept
        # is already spanned (e.g. `~ a:b` with intercept -> drop baseline cell `(L0, M0)`).
        if (
            len(term) >= 2
            and all_categorical
            and len(full_coded_cat_vars) == len(term)
            and frozenset() in spanned_subsets
        ):
            cur_cols = cur_cols[1:]

        start_col = len(column_names)
        for cname, cvec, _ in cur_cols:
            column_names.append(cname)
            col_arrays.append(cvec)

        # Record exact column indices for main effects (never collides with similarly-named columns!)
        if len(term) == 1:
            v0 = term[0]
            kind0, _, lvls0 = var_data[v0]
            if kind0 == "numeric":
                main_var_info[v0] = {"kind": "numeric", "col_idx": start_col}
            else:
                assert lvls0 is not None
                lv_idx_map = {
                    _canonical_key(lv_val): start_col + offset
                    for offset, (_, _, lv_val) in enumerate(cur_cols)
                }
                main_var_info[v0] = {
                    "kind": "categorical",
                    "coding": "full" if len(cur_cols) == len(lvls0) else "reduced",
                    "levels": lvls0,
                    "level_col_idx": lv_idx_map,
                }

        # Exact spanning closure
        spanned_subsets.add(term_set)
        if full_coded_cat_vars:
            k_fc = len(full_coded_cat_vars)
            for mask_bits in range(1, 1 << k_fc):
                dropped = {
                    full_coded_cat_vars[b] for b in range(k_fc) if (mask_bits >> b) & 1
                }
                spanned_subsets.add(term_set - dropped)

    # Reject duplicate generated column names (e.g. factor `g` colliding with backtick `` `g[T.b]` ``)
    if len(set(column_names)) != len(column_names):
        seen_cn: set[str] = set()
        dups: list[str] = []
        for cn in column_names:
            if cn in seen_cn and cn not in dups:
                dups.append(cn)
            seen_cn.add(cn)
        raise ValueError(
            f"Duplicate design column name(s) generated: {dups!r}. Rename colliding metadata columns."
        )

    X = np.ascontiguousarray(np.column_stack(col_arrays), dtype=np.float64)
    F = X.shape[1]

    # Overflow/underflow-safe column equilibration (handles 1e-200 .. 1e200 cleanly!)
    col_max = np.max(np.abs(X), axis=0)
    zero_cols = [column_names[i] for i in range(F) if col_max[i] <= 0.0]
    if zero_cols:
        raise ValueError(
            f"Design matrix contains all-zero column(s) {zero_cols!r} "
            f"(for example, an empty interaction cell)."
        )
    if F > N:
        raise ValueError(
            f"Design matrix has more columns (F={F}) than observations (N={N}); "
            f"design is rank-deficient."
        )
    X_sc = X / col_max[None, :]
    col_norms = np.linalg.norm(X_sc, axis=0)
    X_eq = X_sc / col_norms[None, :]
    sv = np.linalg.svd(X_eq, compute_uv=False)
    if sv.size < F or float(sv[-1]) <= 1e-10 * float(sv[0]):
        raise ValueError(
            f"Design matrix is rank-deficient / collinear (F={F}, smallest equilibrated "
            f"singular value ratio={float(sv[-1]) / max(float(sv[0]), 1e-300):.2e}). "
            f"Check for aliased covariates, confounded batch/condition levels, or "
            f"missing main effects with an intercept."
        )

    contrast_vec: np.ndarray | None = None
    if contrast is not None:
        contrast_vec = _build_contrast_vector(contrast, column_names, main_var_info)

    contrasts_map: dict[str, np.ndarray] | None = None
    if contrasts is not None:
        if not isinstance(contrasts, Mapping) or len(contrasts) == 0:
            raise ValueError("contrasts must be a non-empty mapping of {name: contrast_spec}.")
        contrasts_map = {}
        for cname, cspec in contrasts.items():
            if not isinstance(cname, str) or not cname.strip():
                raise ValueError(f"Contrast names must be non-empty strings, got {cname!r}.")
            contrasts_map[cname] = _build_contrast_vector(cspec, column_names, main_var_info)

    return {
        "X": X,
        "column_names": column_names,
        "clusters": clusters,
        "cluster_name": spec.cluster_var,
        "contrast_vector": contrast_vec,
        "contrasts": contrasts_map,
        "formula_spec": spec,
        "levels": levels_out,
    }


# ---------------------------------------------------------------------------
# Thin AnnData & DataFrame Adapters (Zero Hard Imports of pandas / anndata / scipy)
# ---------------------------------------------------------------------------


def _extract_anndata_names(
    adata: Any,
    primary_attr: str,
    table_attr: str,
    expected_len: int,
) -> np.ndarray:
    val = getattr(adata, primary_attr, None)
    if val is not None:
        return _to_1d_id_array(val, expected_len=expected_len, name=f"adata.{primary_attr}")
    tbl = getattr(adata, table_attr, None)
    if tbl is not None and hasattr(tbl, "index"):
        return _to_1d_id_array(tbl.index, expected_len=expected_len, name=f"adata.{table_attr}.index")
    return np.arange(expected_len)


def from_anndata(
    adata: Any,
    formula: str,
    *,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float] | None = None,
    contrasts: Mapping[str, str | tuple[str, Any, Any] | Mapping[str, float]] | None = None,
    layer: str | None = None,
    reference_levels: Mapping[str, Any] | None = None,
    transpose: bool = True,
    _snap_clusters: Any = None,
) -> dict[str, Any]:
    """Duck-typed AnnData adapter producing inputs ready for `run_de` or `fit_singlecell_cr2`.

    Handles dense NumPy arrays, in-memory & backed AnnData matrices (`.to_memory()`),
    and sparse CSR/CSC matrices cleanly without importing `scipy`, `anndata`, or `pandas`.
    When `transpose=True` (default), transposes AnnData's `cells x genes` orientation into
    QuickMAFFS's `genes x cells` orientation while preserving CSR sparsity.
    """
    if not hasattr(adata, "obs"):
        raise TypeError("adata must be an AnnData-like object with an `.obs` table.")
    if layer is not None:
        if not hasattr(adata, "layers") or adata.layers is None:
            raise ValueError(f"Requested layer {layer!r}, but adata has no `.layers` mapping.")
        if layer not in adata.layers:
            raise ValueError(f"Layer {layer!r} not found in adata.layers.")
        raw_mat = adata.layers[layer]
    else:
        if not hasattr(adata, "X") or adata.X is None:
            raise ValueError("adata.X is missing or None; provide `layer=...` or populate `adata.X`.")
        raw_mat = adata.X

    # Support AnnData backed CSR/CSC/dense datasets transparently
    if (
        not isinstance(raw_mat, np.ndarray)
        and not _is_sparse_like(raw_mat)
        and callable(getattr(raw_mat, "to_memory", None))
    ):
        raw_mat = raw_mat.to_memory()

    if not hasattr(raw_mat, "shape") or len(raw_mat.shape) != 2:
        raise ValueError(f"adata matrix must be 2-D, got shape {getattr(raw_mat, 'shape', None)!r}.")
    n_obs, n_vars = int(raw_mat.shape[0]), int(raw_mat.shape[1])

    des = design_from_formula(
        formula,
        adata.obs,
        contrast=contrast,
        contrasts=contrasts,
        reference_levels=reference_levels,
        _snap_clusters=_snap_clusters,
    )
    if des["X"].shape[0] != n_obs:
        raise ValueError(
            f"adata.obs length ({des['X'].shape[0]}) does not match adata matrix rows ({n_obs})."
        )

    if _is_sparse_like(raw_mat):
        counts = _convert_sparse_matrix(raw_mat, transpose=bool(transpose))
    else:
        arr = np.asarray(raw_mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"adata matrix must be 2-D, got shape {arr.shape}.")
        counts = np.ascontiguousarray(arr.T if transpose else arr, dtype=np.float64)

    sample_ids = _extract_anndata_names(adata, "obs_names", "obs", n_obs)
    feature_ids = _extract_anndata_names(adata, "var_names", "var", n_vars)

    return {
        "counts": counts,
        "X": des["X"],
        "contrast": des["contrast_vector"],
        "contrasts": des["contrasts"],
        "clusters": des["clusters"],
        "column_names": des["column_names"],
        "feature_ids": feature_ids,
        "sample_ids": sample_ids,
    }


def _is_default_range_index(idx_vals: list[Any], n: int) -> bool:
    if len(idx_vals) != n:
        return False
    for i, v in enumerate(idx_vals):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) != i:
            return False
    return True


def _metadata_row_perm_for_counts(
    has_df_cols: bool,
    metadata: Any,
    col_list: list[Any] | None,
    col_keys: list[tuple[Any, ...]] | None,
    N: int,
) -> np.ndarray | None:
    if not (has_df_cols and hasattr(metadata, "index")):
        return None
    meta_idx_raw = [x.item() if isinstance(x, np.generic) else x for x in metadata.index]
    meta_keys = [_canonical_key(x) for x in meta_idx_raw]
    if len(set(meta_keys)) != len(meta_keys):
        raise ValueError("metadata index contains duplicate sample IDs.")
    meta_pos = {k: i for i, k in enumerate(meta_keys)}
    assert col_keys is not None and col_list is not None

    if set(meta_keys) == set(col_keys):
        return np.array([meta_pos[k] for k in col_keys], dtype=np.int64)

    # Allow positional match ONLY when metadata has a default 0..N-1 RangeIndex AND
    # df.columns contains exclusively non-integer labels (e.g. string sample names).
    meta_is_range = _is_default_range_index(meta_idx_raw, N)
    cols_disjoint = len(set(meta_keys).intersection(col_keys)) == 0
    cols_all_non_int = all(
        not (isinstance(c, (int, np.integer)) and not isinstance(c, (bool, np.bool_)))
        for c in col_list
    )
    if not (meta_is_range and cols_disjoint and cols_all_non_int):
        missing_in_meta = [c for c, k in zip(col_list, col_keys) if k not in meta_pos]
        extra_in_meta = [m for m, k in zip(meta_idx_raw, meta_keys) if k not in set(col_keys)]
        raise ValueError(
            "Sample IDs in df_or_counts.columns do not match metadata.index "
            f"(missing from metadata: {missing_in_meta[:5]!r}; "
            f"extra in metadata: {extra_in_meta[:5]!r})."
        )
    return None


def _extract_aligned_metadata_column(
    df_or_counts: Any,
    metadata: Any,
    col_name: str,
) -> np.ndarray:
    """Extract a single metadata column aligned to `df_or_counts` sample order."""
    has_df_cols = hasattr(df_or_counts, "columns") and hasattr(df_or_counts, "index")
    if has_df_cols:
        col_list = [x.item() if isinstance(x, np.generic) else x for x in df_or_counts.columns]
        col_keys = [_canonical_key(c) for c in col_list]
        N = len(col_list)
        if len(set(col_keys)) != N:
            raise ValueError("df_or_counts contains duplicate sample column names.")
    else:
        arr = np.asarray(df_or_counts)
        if arr.ndim != 2:
            raise ValueError(f"df_or_counts must be 2-D (G, N), got shape {arr.shape}.")
        N = int(arr.shape[1])
        col_list = None
        col_keys = None

    row_perm = _metadata_row_perm_for_counts(has_df_cols, metadata, col_list, col_keys, N)
    avail_cols, n_rows, accessor = _metadata_schema(metadata)
    if col_name not in avail_cols:
        raise KeyError(
            f"Column {col_name!r} not found in metadata (available: {sorted(avail_cols)!r})."
        )
    if row_perm is None and n_rows != N:
        raise ValueError(
            f"Number of metadata rows ({n_rows}) does not match df_or_counts columns ({N})."
        )
    vals, _ = _extract_column_values(accessor, col_name, row_perm=row_perm)
    return np.asarray(vals).copy()


def from_dataframe(
    df_or_counts: Any,
    metadata: Any,
    formula: str,
    *,
    contrast: str | tuple[str, Any, Any] | Mapping[str, float] | None = None,
    contrasts: Mapping[str, str | tuple[str, Any, Any] | Mapping[str, float]] | None = None,
    reference_levels: Mapping[str, Any] | None = None,
    _snap_clusters: Any = None,
) -> dict[str, Any]:
    """Build QuickMAFFS inputs from a `(G, N)` counts/expression DataFrame or ndarray + metadata.

    Automatically aligns `metadata` row order to `df_or_counts.columns` when `metadata`
    exposes a sample-ID `.index`, raising `ValueError` on missing, extra, or duplicate
    sample IDs.
    """
    has_df_cols = hasattr(df_or_counts, "columns") and hasattr(df_or_counts, "index")
    if has_df_cols:
        col_list = [x.item() if isinstance(x, np.generic) else x for x in df_or_counts.columns]
        if hasattr(df_or_counts, "to_numpy"):
            try:
                raw_vals = df_or_counts.to_numpy(dtype=np.float64, na_value=np.nan)
            except TypeError:
                raw_vals = df_or_counts.to_numpy()
        else:
            raw_vals = np.asarray(df_or_counts)
        counts_arr = np.ascontiguousarray(raw_vals, dtype=np.float64)
        if counts_arr.ndim != 2:
            raise ValueError(f"df_or_counts must be 2-D (G, N), got shape {counts_arr.shape}.")
        G, N = counts_arr.shape
        sample_ids = _to_1d_id_array(col_list, expected_len=N, name="df_or_counts.columns")
        feature_ids = _to_1d_id_array(df_or_counts.index, expected_len=G, name="df_or_counts.index")
        col_keys = [_canonical_key(c) for c in col_list]
        if len(set(col_keys)) != N:
            raise ValueError("df_or_counts contains duplicate sample column names.")
        feat_list = [x.item() if isinstance(x, np.generic) else x for x in df_or_counts.index]
        feat_keys = [_canonical_key(f) for f in feat_list]
        if len(set(feat_keys)) != G:
            raise ValueError("df_or_counts contains duplicate feature identifiers in index.")
    else:
        counts_arr = np.ascontiguousarray(np.asarray(df_or_counts, dtype=np.float64))
        if counts_arr.ndim != 2:
            raise ValueError(f"df_or_counts must be 2-D (G, N), got shape {counts_arr.shape}.")
        G, N = counts_arr.shape
        col_list = None
        col_keys = None
        sample_ids = np.arange(N)
        feature_ids = np.arange(G)

    row_perm = _metadata_row_perm_for_counts(has_df_cols, metadata, col_list, col_keys, N)

    des = design_from_formula(
        formula,
        metadata,
        contrast=contrast,
        contrasts=contrasts,
        reference_levels=reference_levels,
        _row_perm=row_perm,
        _snap_clusters=_snap_clusters,
    )
    if des["X"].shape[0] != N:
        raise ValueError(
            f"Number of metadata rows ({des['X'].shape[0]}) does not match "
            f"df_or_counts columns ({N})."
        )

    return {
        "counts": counts_arr,
        "X": des["X"],
        "contrast": des["contrast_vector"],
        "contrasts": des["contrasts"],
        "clusters": des["clusters"],
        "column_names": des["column_names"],
        "feature_ids": feature_ids,
        "sample_ids": sample_ids,
    }


def _first_present_1d(
    result: Mapping[str, Any],
    keys: Sequence[str],
    expected_len: int | None = None,
) -> tuple[str | None, np.ndarray | None]:
    for k in keys:
        if k in result and result[k] is not None:
            raw = result[k]
            if isinstance(raw, np.ndarray):
                arr = raw
            else:
                arr = _to_1d_id_array(raw) if isinstance(raw, (list, tuple)) else np.asarray(raw)
            if arr.ndim == 1 and (expected_len is None or arr.shape[0] == expected_len):
                return k, arr
    return None, None


def _single_result_to_columns(
    result: Mapping[str, Any],
    feature_ids: Sequence[Any] | None = None,
) -> dict[str, np.ndarray]:
    _, probe = _first_present_1d(
        result,
        (
            "lfc_log2",
            "log_hr",
            "delta_logit",
            "delta_psi",
            "p_comp",
            "p_raw",
            "p_omnibus",
            "q_comp",
            "q_fdr",
        ),
    )
    if probe is None:
        raise ValueError(
            "Could not infer feature count from result dict; expected at least one 1-D "
            "per-feature vector such as 'lfc_log2', 'log_hr', 'delta_logit', 'p_comp', or 'p_raw'."
        )
    G = int(probe.shape[0])

    if feature_ids is not None:
        fids = _to_1d_id_array(feature_ids, expected_len=G, name="feature_ids")
    else:
        _, existing_ids = _first_present_1d(
            result, ("feature_ids", "gene_ids", "genes", "protein_ids", "features"), G
        )
        fids = existing_ids if existing_ids is not None else np.arange(G)

    fit_sub = result.get("fit") if isinstance(result.get("fit"), Mapping) else {}

    def _lookup(keys: Sequence[str]) -> tuple[str | None, np.ndarray | None]:
        k, v = _first_present_1d(result, keys, G)
        if v is not None:
            return k, v
        return _first_present_1d(fit_sub, keys, G)

    # Select unit-consistent (effect, se, stat, pvalue, qvalue) per engine family:
    # - Splicing: pair delta_logit with se_logit (identical log-odds scale; delta_psi preserved separately)
    # - run_de / fit_singlecell_cr2 / run_survival_cr2: pair top-level lfc_log2 (or log_hr) with
    #   scale-consistent (se_total_log2/se_total, p_scale, q_scale) whenever scale shift/propagation is present
    #   (reduces identically to se_comp/p_comp/q_comp when gamma_scale == 0 and mu_scale_shift == 0!).
    has_scale_fields = (
        ("p_scale" in result and "q_scale" in result)
        and ("se_total_log2" in result or "se_total" in result)
    )
    if has_scale_fields:
        eff_k, eff_v = _lookup(("lfc_log2", "log_hr"))
        _, se_v = _lookup(("se_total_log2", "se_total"))
        _, p_v = _lookup(("p_scale",))
        _, q_v = _lookup(("q_scale",))
        _, df_v = _lookup(("df_eff", "df2"))
        # Use native t_stat only when scale-adjusted fields match compositional fields;
        # otherwise report exact Wald ratio effect / se matching (effect, se, p_scale).
        _, se_comp_v = _lookup(("se_comp_log2", "se_comp"))
        _, p_comp_v = _lookup(("p_comp",))
        _, raw_stat_v = _lookup(("t_stat", "f_stat"))
        _, fit_eff_v = _first_present_1d(fit_sub, (eff_k,) if eff_k is not None else (), G)
        eff_changed = (
            eff_v is not None
            and fit_eff_v is not None
            and not np.allclose(
                np.asarray(eff_v, dtype=np.float64),
                np.asarray(fit_eff_v, dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
        )
        sign_flipped = False
        if eff_v is not None and raw_stat_v is not None:
            e_chk = np.asarray(eff_v, dtype=np.float64)
            r_chk = np.asarray(raw_stat_v, dtype=np.float64)
            fin_er = np.isfinite(e_chk) & np.isfinite(r_chk)
            if np.any(fin_er):
                sign_flipped = bool(
                    np.any((np.sign(e_chk[fin_er]) * np.sign(r_chk[fin_er])) < 0.0)
                )
        scale_changed = (
            (
                se_comp_v is not None
                and se_v is not None
                and p_comp_v is not None
                and p_v is not None
                and (
                    not np.allclose(se_v, se_comp_v, rtol=1e-12, atol=1e-12, equal_nan=True)
                    or not np.allclose(p_v, p_comp_v, rtol=1e-12, atol=1e-12, equal_nan=True)
                )
            )
            or eff_changed
            or sign_flipped
        )
        if scale_changed and eff_v is not None and se_v is not None:
            e_f = np.asarray(eff_v, dtype=np.float64)
            s_f = np.asarray(se_v, dtype=np.float64)
            raw_f = (
                np.asarray(raw_stat_v, dtype=np.float64)
                if raw_stat_v is not None
                else np.full_like(e_f, np.nan)
            )
            valid_ratio = np.isfinite(e_f) & np.isfinite(s_f) & (s_f > 0.0)
            stat_v = np.where(valid_ratio, e_f / np.where(valid_ratio, s_f, 1.0), raw_f)
        else:
            stat_v = raw_stat_v
    else:
        # Pair delta_logit with se_logit before delta_psi so effect & se share identical units
        _, eff_v = _lookup(("lfc_log2", "log_hr", "delta_logit", "delta_psi"))
        _, se_v = _lookup(("se_comp_log2", "se_log2", "se_comp", "se_logit"))
        _, stat_v = _lookup(("t_stat", "f_stat"))
        _, df_v = _lookup(("df_eff", "df2"))
        _, p_v = _lookup(("p_comp", "p_raw", "p_omnibus"))
        _, q_v = _lookup(("q_comp", "q_fdr", "q_bh", "q_ihw", "q_omnibus"))

    test_k, test_v = _lookup(("testable", "valid_protein", "valid_event", "valid_gene"))

    cols: dict[str, np.ndarray] = {"feature_id": fids}
    if eff_v is not None:
        cols["effect"] = np.asarray(eff_v, dtype=np.float64)
    if se_v is not None:
        cols["se"] = np.asarray(se_v, dtype=np.float64)
    if stat_v is not None:
        cols["stat"] = np.asarray(stat_v, dtype=np.float64)
    if df_v is not None:
        cols["df_eff"] = np.asarray(df_v, dtype=np.float64)
    if p_v is not None:
        cols["pvalue"] = np.asarray(p_v, dtype=np.float64)
    if q_v is not None:
        cols["qvalue"] = np.asarray(q_v, dtype=np.float64)

    if test_v is not None:
        t_bool = np.asarray(test_v, dtype=bool).copy()
        # For engines without explicit `testable` (e.g. TMT `valid_protein`), exclude neutralized
        # or non-finite rows (p=NaN or neutral se>=1e6 with p=1) from `testable=True`.
        if test_k != "testable":
            if test_k == "valid_protein":
                _, conv_v = _lookup(("converged",))
                if conv_v is not None:
                    t_bool &= np.asarray(conv_v, dtype=bool)
            if p_v is not None:
                p_f = np.asarray(p_v, dtype=np.float64)
                t_bool &= np.isfinite(p_f)
                if se_v is not None:
                    s_f = np.asarray(se_v, dtype=np.float64)
                    t_bool &= np.isfinite(s_f) & ~((s_f >= 1e6 - 1.0) & (p_f >= 1.0 - 1e-12))
        cols["testable"] = t_bool
    elif p_v is not None:
        cols["testable"] = np.isfinite(np.asarray(p_v, dtype=np.float64))

    native_preserve = (
        "lfc_log2",
        "lfc_shrunk_log2",
        "se_comp_log2",
        "se_total_log2",
        "se_log2",
        "se_model_log2",
        "log_hr",
        "hazard_ratio",
        "log_hr_sd",
        "hazard_ratio_sd",
        "log_shr",
        "subdist_hr",
        "se_comp",
        "se_total",
        "se_model",
        "delta_psi",
        "delta_logit",
        "se_logit",
        "t_stat",
        "f_stat",
        "delta_deviance",
        "s2_ql_post",
        "p_comp",
        "q_comp",
        "p_scale",
        "q_scale",
        "p_el_spa",
        "q_el_spa",
        "p_raw",
        "q_fdr",
        "q_bh",
        "q_ihw",
        "s_value",
        "lfsr",
        "gamma_star",
        "is_gh_mnar_rescued",
        "is_tobit_rescued",
        "p_mcar_est",
    )
    for nk in native_preserve:
        if nk in cols:
            continue
        if nk in result and result[nk] is not None:
            arr = np.asarray(result[nk])
            if arr.ndim == 1 and arr.shape[0] == G:
                cols[nk] = arr

    return cols


def _result_to_columns_dict(
    result: Mapping[str, Any],
    feature_ids: Sequence[Any] | None = None,
    *,
    contrast: str | int | None = None,
) -> dict[str, np.ndarray]:
    if not isinstance(result, Mapping):
        raise TypeError(f"result must be a mapping/dict, got {type(result).__name__}.")

    if result.get("mode") == "multi_contrast" and isinstance(result.get("contrasts"), Mapping):
        cmap = result["contrasts"]
        raw_names = result.get("contrast_names")
        names = list(raw_names) if isinstance(raw_names, (list, tuple)) and len(raw_names) > 0 else list(cmap.keys())
        if len(names) == 0:
            raise ValueError("Multi-contrast result contains no contrasts.")

        fids_base = feature_ids
        if fids_base is None:
            for fk in ("feature_ids", "gene_ids", "genes", "protein_ids", "features"):
                if fk in result and result[fk] is not None:
                    fids_base = result[fk]
                    break

        if contrast is not None:
            if isinstance(contrast, (int, np.integer)) and not isinstance(contrast, (bool, np.bool_)):
                idx = int(contrast)
                if idx < -len(names) or idx >= len(names):
                    raise IndexError(
                        f"Contrast index {idx} out of range for {len(names)} contrasts."
                    )
                sel_name = names[idx]
            elif isinstance(contrast, str):
                if contrast not in cmap:
                    raise KeyError(f"Unknown contrast {contrast!r}; available contrasts: {names!r}.")
                sel_name = contrast
            else:
                raise TypeError(
                    f"contrast selector must be a str, int, or None; got {type(contrast).__name__}."
                )
            return _single_result_to_columns(cmap[sel_name], feature_ids=fids_base)

        per_cols = [_single_result_to_columns(cmap[nm], feature_ids=fids_base) for nm in names]
        col_keys = list(per_cols[0].keys())
        cols: dict[str, np.ndarray] = {
            "contrast": np.concatenate(
                [np.full(pc["feature_id"].shape[0], nm, dtype=object) for nm, pc in zip(names, per_cols)]
            )
        }
        for ck in col_keys:
            cols[ck] = np.concatenate([pc[ck] for pc in per_cols])
        return cols

    if contrast is not None:
        raise ValueError(
            "contrast=... selector is only valid for multi-contrast run_de() results."
        )
    return _single_result_to_columns(result, feature_ids=feature_ids)


def to_dataframe(
    result: Mapping[str, Any],
    feature_ids: Sequence[Any] | None = None,
    *,
    contrast: str | int | None = None,
) -> Any:
    """Convert any QuickMAFFS result dictionary into a unit-consistent normalized table.

    Supports single-contrast and multi-contrast outputs of `run_de`, as well as
    `fit_singlecell_cr2`, `run_ql_deviance_de`, `run_tobit_mnar_de`,
    `run_precursor_huber_tobit_de`, `run_splicing_ql_bb_de`, `run_splicing_de`,
    `run_survival_cr2`, and `run_tmt_plex_proteomics`.

    For multi-contrast `run_de()` outputs, pass ``contrast=<name_or_index>`` to extract a
    single contrast table, or leave ``contrast=None`` to return a tidy long table with a
    leading ``"contrast"`` column stacked across all contrasts.

    Returns a `pandas.DataFrame` when `pandas` is importable, otherwise a clean
    `dict[str, np.ndarray]` with identical columns.
    """
    cols = _result_to_columns_dict(result, feature_ids=feature_ids, contrast=contrast)

    try:
        import pandas as pd  # type: ignore[import-not-found]

        return pd.DataFrame(cols)
    except ImportError:
        return cols


__all__ = [
    "FormulaSpec",
    "parse_formula",
    "design_from_formula",
    "from_anndata",
    "from_dataframe",
    "to_dataframe",
]
