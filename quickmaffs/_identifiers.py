"""Validation and type-preserving factorization of biological identifiers."""
import numpy as np


def id_key(value):
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return ("number", value.item() if isinstance(value, np.generic) else value)
    if isinstance(value, (str, np.str_)):
        return ("str", str(value))
    return (type(value).__qualname__, value)


def missing_id(value):
    present = value is not None and value == value
    return (not isinstance(present, (bool, np.bool_)) or not present
            or isinstance(value, (str, bytes)) and not value.strip())


def identifier_values(ids, name):
    if np.ma.is_masked(ids):
        raise ValueError(f"{name} must not contain missing identifiers.")
    if isinstance(ids, np.ndarray) and ids.ndim == 1 and ids.dtype.kind in "biuf":
        if ids.dtype.kind == "f" and np.isnan(ids).any():
            raise ValueError(f"{name} must not contain missing identifiers.")
        return np.asarray(ids)
    values = np.asarray(ids, dtype=object)
    if values.ndim != 1:
        raise ValueError(f"{name} must be a vector of identifiers.")
    for value in values:
        if missing_id(value):
            raise ValueError(f"{name} must not contain missing identifiers.")
    return values


def factor_ids(ids, name):
    values = identifier_values(ids, name)
    if values.dtype.kind in "biuf":
        return np.unique(values, return_inverse=True)
    keys = [id_key(value) for value in values]
    representatives = {}
    for key, value in zip(keys, values):
        representatives.setdefault(key, value)
    try:
        ordered = sorted(representatives)
    except TypeError:
        ordered = list(representatives)
    codes = {key: i for i, key in enumerate(ordered)}
    return (np.asarray([representatives[key] for key in ordered], dtype=object),
            np.fromiter((codes[key] for key in keys), dtype=np.intp, count=len(keys)))


def _validate_unit_ids(ids, name, *, preserve_types=False):
    if preserve_types:
        return identifier_values(ids, name)
    return factor_ids(ids, name)[1]


def _validate_bool_mask(arr: object, name: str, expected_len: int | None = None) -> np.ndarray:
    if np.ma.is_masked(arr):
        raise ValueError(f"{name} contains masked entries.")
    raw = np.asarray(arr)
    if raw.dtype == bool:
        out = raw.reshape(-1)
    elif np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating):
        vals = raw.reshape(-1)
        if not np.all(np.isfinite(vals)) or not np.all((vals == 0.0) | (vals == 1.0)):
            raise ValueError(f"{name} must contain only boolean or finite binary {{0, 1}} values.")
        out = vals == 1
    else:
        raise ValueError(f"{name} must be a boolean or binary {{0, 1}} array, got dtype {raw.dtype}.")
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(f"{name} length ({len(out)}) must match N={expected_len} samples.")
    return out


def _validate_fit_params(
    *,
    c_huber: float | None = None,
    max_iter: int | None = None,
    n_threads: int | None = None,
) -> None:
    if c_huber is not None:
        if isinstance(c_huber, (bool, np.bool_)):
            raise ValueError(f"c_huber must be a positive number or inf, got {c_huber!r}.")
        try:
            c_val = float(c_huber)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"c_huber must be a positive number or inf, got {c_huber!r}.") from exc
        if np.isnan(c_val) or c_val <= 0.0:
            raise ValueError(f"c_huber must be > 0 (or inf), got {c_huber!r}.")
    if max_iter is not None:
        if (
            isinstance(max_iter, (bool, np.bool_))
            or not isinstance(max_iter, (int, np.integer))
            or int(max_iter) < 0
            or int(max_iter) > 2**31 - 1
        ):
            raise ValueError(f"max_iter must be a non-negative integer <= 2^31-1, got {max_iter!r}.")
    if n_threads is not None:
        if (
            isinstance(n_threads, (bool, np.bool_))
            or not isinstance(n_threads, (int, np.integer))
            or int(n_threads) < 0
            or int(n_threads) > 2**31 - 1
        ):
            raise ValueError(f"n_threads must be a non-negative integer <= 2^31-1, got {n_threads!r}.")


def _raw_scalar_tuple(items) -> tuple:
    """Convert any 1D sequence/Index/ndarray into a tuple of native Python scalars preserving types."""
    return tuple(x.item() if isinstance(x, np.generic) else x for x in items)


def _unique_str_labels(items) -> tuple[str, ...]:
    """Stringify biological unit IDs, disambiguating mixed-type collisions (e.g. 0 vs '0')."""
    vals = _raw_scalar_tuple(items)
    raw = tuple(str(x) for x in vals)
    if len(set(raw)) < len(raw):
        # Only disambiguate when distinct typed keys collide on str()
        str_to_keys: dict[str, set] = {}
        for v, s in zip(vals, raw):
            str_to_keys.setdefault(s, set()).add(id_key(v))
        if any(len(ks) > 1 for ks in str_to_keys.values()):
            return tuple(f"{type(v).__name__}:{v}" for v in vals)
    return raw


def _offset_row_fingerprint(off: np.ndarray) -> np.ndarray:
    """Compute a compact immutable (G, 6) provenance fingerprint for 2D per-gene log offsets."""
    arr = np.asarray(off, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    G, N = arr.shape
    fin = np.isfinite(arr)
    safe = np.where(fin, arr, 0.0)
    fp = np.empty((G, 6), dtype=np.float64)
    if N == 0:
        fp.fill(0.0)
    else:
        v0 = np.full(N, 1.0 / np.sqrt(float(N)), dtype=np.float64)
        v1 = np.linspace(-1.0, 1.0, N, dtype=np.float64)
        n1 = float(np.linalg.norm(v1))
        if n1 > 0.0:
            v1 /= n1
        rng = np.random.default_rng(20260401 + int(N))
        r2 = rng.standard_normal((N, 2))
        for j in range(2):
            nj = float(np.linalg.norm(r2[:, j]))
            if nj > 0.0:
                r2[:, j] /= nj
        V = np.column_stack([v0, v1, r2[:, 0], r2[:, 1]])
        fp[:, 0] = np.linalg.norm(safe, axis=1)
        fp[:, 1:5] = safe @ V
        idx_w = np.arange(1, N + 1, dtype=np.float64)
        nf_code = np.where(np.isnan(arr), 1.0, np.where(np.isposinf(arr), 2.0, np.where(np.isneginf(arr), 3.0, 0.0)))
        fp[:, 5] = nf_code @ idx_w
    fp.setflags(write=False)
    return fp


def _allclose_scale_rel(
    a: np.ndarray,
    b: np.ndarray,
    *,
    rtol: float = 1e-10,
    per_column: bool = False,
    per_entry: bool = False,
) -> bool:
    """Scale-relative np.allclose that rejects sign flips even at 1e-14 magnitude (columnwise/entrywise)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        return False
    if per_column and bb.ndim == 2:
        for j in range(bb.shape[1]):
            if not _allclose_scale_rel(aa[:, j], bb[:, j], rtol=rtol, per_column=False, per_entry=False):
                return False
        return True
    if per_entry:
        # Compare each nonzero entry strictly with atol=0 so mixed-scale contrasts [1.0, 1e-14] never mask flips
        nan_a, nan_b = np.isnan(aa), np.isnan(bb)
        if not bool(np.array_equal(nan_a, nan_b)):
            return False
        inf_a, inf_b = np.isinf(aa), np.isinf(bb)
        if not bool(np.array_equal(inf_a, inf_b)):
            return False
        if bool(np.any(inf_b)) and not bool(np.array_equal(np.sign(aa[inf_b]), np.sign(bb[inf_b]))):
            return False
        fin = np.isfinite(bb)
        if not bool(np.any(fin)):
            return True
        af, bf = aa[fin], bb[fin]
        nz = bf != 0.0
        if bool(np.any(nz)) and not bool(np.allclose(af[nz], bf[nz], rtol=rtol, atol=0.0)):
            return False
        if bool(np.any(~nz)):
            scale = float(np.max(np.abs(bf[nz]))) if bool(np.any(nz)) else 0.0
            if not bool(np.all(np.abs(af[~nz]) <= 1e-15 * scale)):
                return False
        return True
    fin_b = np.isfinite(bb)
    scale = float(np.max(np.abs(bb[fin_b]))) if bool(np.any(fin_b)) else 0.0
    atol = 1e-12 * scale if scale > 0.0 else 0.0
    return bool(np.allclose(aa, bb, rtol=rtol, atol=atol, equal_nan=True))
