"""Pillar 1. Dense matrices are cells by genes. No SciPy dependency.

Pass only discovery to structure learning. Supply stable global IDs for slices.
Exactness depends on the stated null, external exposures and frozen selection.
A pilot NB size remains approximate even when independently estimated.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import operator
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from ._identifiers import factor_ids, id_key, identifier_values
from ._native_loader import find_native_library

_ABI = 0x20000
_FAMILY = {"poisson": 1, "nb_known": 2, "nb_plugin": 3, "binomial_conditional": 4}
_TYPES = {
    "i": ct.c_int32,
    "l": ct.c_int64,
    "u": ct.c_uint32,
    "U": ct.c_uint64,
    "d": ct.c_double,
    "p": ct.c_void_p,
}
_SIG = {
    "rng_vector": "Uuuuuip",
    "thin_csr_u64": "lllpppppiiUUppUuipp",
    "thin_gaussian_diag": "llppppdUuipp",
    "thin_gaussian_block": "lppdUuuipp",
    "gaussian_partial_f": "liipppppppp",
    "conditional_pair_mc": "lippppuUuUipp",
    "allocation_mc": "liipppUppuUuUipp",
    "thinned_bimodality": "iippppppUiuip",
    "thinned_bimodality_bc": "iippppppUiuuip",
    "donor_sign": "ipuUuUpp",
}


@lru_cache(None)
def _lib():
    path = find_native_library("quickmaffs_thinning", env_var="QUICKMAFFS_THINNING_SO")
    if path is None:
        raise RuntimeError(
            "Build native/libquickmaffs_thinning.so before using thinning"
        )
    lib = ct.CDLL(str(path))
    if lib.qm_thinning_abi() != _ABI:
        raise RuntimeError("Incompatible thinning ABI")
    for name, sig in _SIG.items():
        f = getattr(lib, f"qm_{name}_v1")
        f.argtypes = [_TYPES[t] for t in sig]
        f.restype = ct.c_int32
    return lib


def _int(x, bits=64, minimum=0):
    if isinstance(x, (bool, np.bool_)) or not minimum <= operator.index(x) < 1 << bits:
        raise ValueError(f"integer outside [{minimum}, 2**{bits})")
    return int(x)


def _call(name, *args):
    argv = []
    for t, x in zip(_SIG[name], args, strict=True):
        if t == "p":
            argv.append(x.ctypes.data if x is not None else None)
        elif t == "d":
            argv.append(float(x))
        else:
            argv.append(_int(x, {"l": 63, "i": 31, "u": 32, "U": 64}[t]))
    rc = getattr(_lib(), f"qm_{name}_v1")(*argv)
    if rc == -5:
        raise MemoryError(name)
    if rc == -4:
        raise OverflowError(name)
    if rc not in (0, -7):
        raise ValueError(f"{name} rejected inputs (status {rc})")
    return rc


def _uint(x, dtype=np.uint64, shape=None):
    if np.ma.is_masked(x):
        raise ValueError("masked entries cannot be used as counts or indices")
    v = np.asarray(x)
    if not isinstance(x, np.ndarray) and v.dtype.kind == "f":
        # NumPy promotes mixed Python integers and floats before range checks.
        for original, cast in zip(np.asarray(x, dtype=object).flat, v.flat):
            if isinstance(original, (int, np.integer)) and int(original) != int(cast):
                raise ValueError("lossy count promotion")
    if shape is not None and v.shape != shape:
        raise ValueError(f"expected shape {shape}, got {v.shape}")
    if v.dtype.kind not in "iuf" or (v.size and v.min() < 0):
        raise ValueError("non-negative integers required")
    if v.dtype.kind == "f" and (
        not np.isfinite(v).all()
        or np.any(v != np.floor(v))
        or np.any(v >= float(2**64))
    ):
        raise ValueError("non-finite, fractional or overflowing integer")
    if v.size and int(v.max()) > np.iinfo(dtype).max:
        raise OverflowError(dtype)
    return np.require(v, dtype=dtype, requirements=["C", "A"])


def _ids(x, n):
    return np.arange(n, dtype=np.uint32) if x is None else _uint(x, np.uint32, (n,))


def _fraction(x):
    if isinstance(x, (list, tuple)):
        num, den = x
        r = Fraction(_int(num, minimum=1), _int(den, minimum=1))
    else:
        r = Fraction(str(x))
    return _int(r.numerator, minimum=1), _int(r.denominator, minimum=1)


def _hash(x):
    return hashlib.sha256(memoryview(x.ravel()).cast("B")).hexdigest()


class Folds(NamedTuple):
    discovery: np.ndarray
    inference: np.ndarray
    receipt: MappingProxyType


def _folds(a, b, ci, gi, seed, split_id, rho, family, sampler, **extra):
    mode = {
        "nb_plugin": "approximate",
        "binomial_conditional": "conditional",
        "gaussian_conditional": "conditional",
    }.get(family, "independent")
    rec = dict(
        abi=_ABI,
        rng="pcg64-xsl-rr-qm-v1",
        sampler=sampler,
        seed=str(seed),
        split_id=int(split_id),
        rho=rho,
        family=family,
        split_mode=mode,
        discovery_hash=_hash(a),
        inference_hash=_hash(b),
        cell_id_hash=_hash(ci),
        gene_id_hash=_hash(gi),
        gene_ids=tuple(map(int, gi)),
        **extra,
    )
    a.setflags(write=False)
    b.setflags(write=False)
    return Folds(a, b, MappingProxyType(rec))


def thin_csr(
    data,
    indices,
    indptr,
    shape,
    *,
    family="poisson",
    rho=(1, 2),
    size=None,
    seed=0,
    split_id=0,
    cell_ids=None,
    gene_ids=None,
    orientation="cells_by_genes",
    n_threads=1,
):
    """Return fold data arrays in the original CSR structure, including zeros.

    size is NB2 inverse dispersion r, a rational tuple or per-gene list of
    rationals. Inference dispersion is 1/(r*(1-rho)). For unknown size use
    binomial_conditional, then conditional_pairs under pair exchangeability.
    """
    rows, cols = (_int(x, 31, 1) for x in shape)
    trans = ("cells_by_genes", "genes_by_cells").index(orientation)
    n, g = (cols, rows) if trans else (rows, cols)
    y = _uint(data)
    if y.ndim != 1 or family not in _FAMILY:
        raise ValueError("expected flat CSR and a supported family")
    ix = _uint(indices, np.int32, y.shape)
    ptr = _uint(indptr, np.int64, (rows + 1,))
    ci, gi = _ids(cell_ids, n), _ids(gene_ids, g)
    num, den = _fraction(rho)
    c = d = None
    extra = {
        "orientation": orientation,
        "indices_hash": _hash(ix),
        "indptr_hash": _hash(ptr),
    }
    if family in ("nb_known", "nb_plugin"):
        vals = size if isinstance(size, (list, np.ndarray)) else [size] * g
        if size is None or len(vals) != g:
            raise ValueError("one NB size required per gene")
        c, d = np.array([_fraction(v) for v in vals], dtype=np.uint64).T.copy()
        extra.update(
            dispersion_source="known" if family == "nb_known" else "estimated",
            size_num_hash=_hash(c),
            size_den_hash=_hash(d),
        )
    elif size is not None:
        raise ValueError("size requires an NB family")
    else:
        extra.update(
            dispersion_source="unknown"
            if family == "binomial_conditional"
            else "poisson"
        )
    a, b = np.empty_like(y), np.empty_like(y)
    _call(
        "thin_csr_u64",
        n,
        g,
        y.size,
        y,
        ix,
        ptr,
        ci,
        gi,
        trans,
        _FAMILY[family],
        num,
        den,
        c,
        d,
        seed,
        split_id,
        n_threads,
        a,
        b,
    )
    return _folds(
        a,
        b,
        ci,
        gi,
        seed,
        split_id,
        (num, den),
        family,
        "polya-rational-v1" if c is not None else "binomial-rational-v1",
        **extra,
    )


def thin_counts(y, **kwargs):
    y = _uint(y)
    n, g = y.shape
    if not n or not g or "orientation" in kwargs:
        raise ValueError("expected nonempty cells by genes")
    f = thin_csr(
        y.ravel(),
        np.tile(np.arange(g, dtype=np.int32), n),
        np.arange(n + 1, dtype=np.int64) * g,
        y.shape,
        **kwargs,
    )
    return Folds(f.discovery.reshape(y.shape), f.inference.reshape(y.shape), f.receipt)


def thin_stream(stream, *, cell_ids=None, metadata=(), **kwargs):
    """Re-iterable fold streams. Specify only externally fixed metadata keys.
    Source order must be stable. Unlike the ABI, hide structural zeros so a
    selector cannot recover the full-data sparsity mask from CSR indices.
    """
    metadata = tuple(metadata)
    from .streaming import ChunkedCSRStream, _SimpleCSR

    if cell_ids is not None:
        cell_ids = _uint(cell_ids, np.uint32)
        if cell_ids.ndim != 1 or np.unique(cell_ids).size != len(cell_ids):
            raise ValueError("duplicate or invalid cell IDs")

    def fold(which):
        def factory():
            start = 0
            for chunk, meta in stream:
                end = start + chunk.shape[1]
                ids = (
                    np.arange(start, end, dtype=np.int64)
                    if cell_ids is None
                    else cell_ids[start:end]
                )
                if np.any(chunk.data > 2**53):
                    raise ValueError(
                        "stream counts exceed exact binary64 integer range"
                    )
                f = thin_csr(
                    chunk.data,
                    chunk.indices,
                    chunk.indptr,
                    chunk.shape,
                    orientation="genes_by_cells",
                    cell_ids=ids,
                    **kwargs,
                )
                keep = f[which] != 0
                ptr = np.r_[0, keep.cumsum(dtype=np.int64)][chunk.indptr]
                yield (
                    _SimpleCSR(
                        f[which][keep].astype(float),
                        chunk.indices[keep],
                        ptr,
                        chunk.shape,
                    ),
                    {key: np.array(meta[key], copy=True) for key in metadata},
                )
                start = end
            if cell_ids is not None and start != len(cell_ids):
                raise ValueError("cell ID length mismatch")

        return ChunkedCSRStream.from_callable(
            factory,
            n_genes=stream.n_genes,
            gene_ids=stream.gene_ids,
            n_cells=stream.n_cells,
            chunk_cells=stream.chunk_cells,
        )

    return StreamFolds(fold(0), fold(1))


class StreamFolds(NamedTuple):
    discovery: object
    inference: object


def _double(x, ndim):
    if np.ma.is_masked(x) or np.iscomplexobj(x):
        raise ValueError("expected unmasked real data")
    v = np.require(x, dtype=np.float64, requirements=["C", "A"])
    if v.ndim != ndim:
        raise ValueError(f"expected {ndim} dimensions")
    return v


def thin_gaussian(
    y,
    *,
    noise_sd=None,
    chol=None,
    conditional=False,
    rho=0.5,
    seed=0,
    split_id=0,
    block_id=0,
    n_threads=1,
    cell_ids=None,
    gene_ids=None,
):
    """Independent only for known full covariance. chol covers vec_C(y).
    For unknown variance use fixed injection, known shape and conditional F.
    """
    y = _double(y, 2)
    n, g = y.shape
    a, b = np.empty_like(y), np.empty_like(y)
    ci, gi = _ids(cell_ids, n), _ids(gene_ids, g)
    if chol is None:
        if noise_sd is None:
            raise ValueError("specify the injection standard deviation")
        sd = _double(np.broadcast_to(noise_sd, (g,)), 1)
        _call(
            "thin_gaussian_diag",
            n,
            g,
            y,
            sd,
            ci,
            gi,
            rho,
            seed,
            split_id,
            n_threads,
            a,
            b,
        )
        params = {"noise_hash": _hash(sd)}
    else:
        L = _double(chol, 2)
        if (
            noise_sd is not None
            or L.shape != (y.size, y.size)
            or cell_ids is not None
            or gene_ids is not None
        ):
            raise ValueError("supply one complete covariance factor in canonical order")
        _call(
            "thin_gaussian_block",
            y.size,
            y,
            L,
            rho,
            seed,
            split_id,
            block_id,
            n_threads,
            a,
            b,
        )
        params = {"noise_hash": _hash(L), "block_id": block_id}
    return _folds(
        a,
        b,
        ci,
        gi,
        seed,
        split_id,
        float(rho),
        "gaussian_conditional" if conditional else "gaussian_known",
        "box-muller-v1",
        **params,
    )


def _design(x, n):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    x = _double(x, 2)
    if len(x) != n or not np.isfinite(x).all():
        raise ValueError("expected a finite design with one row per observation")
    return x


def _frozen(x):
    x = _double(x, 2)
    return np.frombuffer(x.tobytes(), dtype=float).reshape(x.shape)


class Discovery(NamedTuple):
    """Immutable reduced and added designs. Build before opening inference."""

    x0: np.ndarray
    z: np.ndarray
    estimand: str
    digest: str


def freeze(z, *, x0=None, estimand="association"):
    n = len(z)
    z = _frozen(_design(z, n))
    x0 = _frozen(np.ones((n, 1)) if x0 is None else _design(x0, n))
    digest = hashlib.sha256(
        repr((estimand, x0.shape, z.shape, _hash(x0), _hash(z))).encode()
    )
    return Discovery(x0, z, estimand, digest.hexdigest())


def cluster_design(labels, *, x0=None):
    """Omnibus cluster test against the first sorted level."""
    levels, labels = factor_ids(labels, "clusters")
    return freeze(
        labels[:, None] == np.arange(1, len(levels)), x0=x0, estimand="cluster"
    )


def manifold_design(time, branch=None, *, x0=None):
    """Natural cubic spline with interior knots at discovery tertiles.
    Return global, branch (given common time) and curvature (given lines) tests.
    """
    t = _double(time, 1)
    n = len(t)
    if not np.isfinite(t).all() or np.ptp(t) <= 0:
        raise ValueError("time must be finite and varying")
    t = (t - t.min()) / np.ptp(t)
    knots = np.unique(np.quantile(t, [0, 1 / 3, 2 / 3, 1]))
    d = np.maximum(t[:, None] - knots[:-1], 0) ** 3 / (1 - knots[:-1])
    curve = d[:, :-1] - d[:, -1:]
    spline = np.column_stack((t, curve))
    base = np.ones((n, 1)) if x0 is None else _design(x0, n)
    lines = [base, t]
    curves = [curve]
    branches = []
    if branch is not None:
        indicators = cluster_design(branch).z
        if len(indicators) != n:
            raise ValueError("branch length mismatch")
        for v in indicators.T:
            lines.extend((v, v * t))
            curves.append(v[:, None] * curve)
            branches.extend((v, v[:, None] * spline))
    result = {
        "global": freeze(
            np.column_stack([spline] + branches), x0=base, estimand="global"
        ),
        "shape": freeze(
            np.column_stack(curves), x0=np.column_stack(lines), estimand="shape"
        ),
    }
    if branches:
        result["branch"] = freeze(
            np.column_stack(branches),
            x0=np.column_stack((base, spline)),
            estimand="branch",
        )
    return MappingProxyType(result)


def factor_design(factors, *, treatment=None, x0=None):
    """Pass A-only PCA-BE or protected SVA scores. Test factors or treatment."""
    if treatment is None:
        return freeze(factors, x0=x0, estimand="factor")
    n = len(treatment)
    base = np.ones((n, 1)) if x0 is None else _design(x0, n)
    return freeze(
        treatment,
        x0=np.column_stack((base, _design(factors, n))),
        estimand="adjusted_treatment",
    )


def gaussian_test(b, design, *, a=None, chol_shape=None):
    """Partial F for one gene. Include a for fixed injection/unknown variance.
    Requires the conditional Gaussian model given *all* discovery information.
    chol_shape is the lower Cholesky factor of the known row covariance shape.
    """
    b = _double(b, 1)
    n = len(b)
    x, z = _design(design.x0, n), _design(design.z, n)
    if a is not None:
        a = _double(a, 1)
        if a.shape != b.shape:
            raise ValueError("discovery length mismatch")
    if chol_shape is not None:
        L = _double(chol_shape, 2)
        if (
            L.shape != (n, n)
            or not np.isfinite(L).all()
            or np.any(np.triu(L, 1))
            or np.any(np.diag(L) <= 0)
        ):
            raise ValueError("invalid covariance factor")
        b, x, z, a = (
            None if v is None else np.ascontiguousarray(np.linalg.solve(L, v))
            for v in (b, x, z, a)
        )
    f, p = np.full(1, np.nan), np.full(1, np.nan)
    df = np.zeros(2, np.int32)
    rc = (
        -7
        if not z.shape[1]
        else _call(
            "gaussian_partial_f",
            n,
            x.shape[1],
            z.shape[1],
            b,
            x,
            a,
            z,
            f,
            df[:1],
            df[1:],
            p,
        )
    )
    return {
        "testable": rc == 0,
        "f_stat": float(f[0]),
        "df_num": int(df[0]),
        "df_den": int(df[1]),
        "p_value": float(p[0]),
        "reference_law": "partial_F",
        "design_hash": design.digest,
        "mode": "independent" if a is None else "conditional",
    }


def _mc(name, args, gene_id, seed, split_id, draws, n_threads, law):
    ge, p = np.zeros(1, np.uint64), np.full(1, np.nan)
    rc = _call(name, *args, gene_id, seed, split_id, draws, n_threads, ge, p)
    return {
        "testable": rc == 0,
        "p_value": float(p[0]),
        "n_ge": int(ge[0]) if not rc else None,
        "n_draws": draws,
        "reference_law": law,
        "seed": str(seed),
        "gene_id": gene_id,
        "split_id": split_id,
        "guarantee": "finite_sample_conditional" if not rc else "untestable",
    }


def conditional_pairs(
    original,
    discovery,
    basis,
    *,
    donors,
    exchangeable,
    metric=None,
    gene_id=0,
    seed=0,
    split_id=0,
    draws=131072,
    n_threads=1,
):
    """Consecutive, prespecified, conditionally exchangeable within-donor pairs.
    Only for ordinary binomial splitting. Equal covariates alone do not suffice.
    """
    y = _uint(original)
    a = _uint(discovery, shape=y.shape)
    n = len(y)
    _, ids = factor_ids(donors, "donors")
    if (
        exchangeable is not True
        or y.ndim != 1
        or n % 2
        or ids.shape != y.shape
        or np.any(ids[::2] != ids[1::2])
    ):
        raise ValueError("require exchangeable prespecified pairs within donors")
    z = _design(basis, n)
    k = z.shape[1]
    m = np.eye(k) if metric is None else _double(metric, 2)
    if m.shape != (k, k):
        raise ValueError("metric dimension mismatch")
    # Centre within pairs. The unordered pair total is fixed on this orbit.
    z = (z - z.reshape(-1, 2, k)[:, ::-1].reshape(n, k)) * 0.5
    return _mc(
        "conditional_pair_mc",
        (n // 2, k, y, a, z, m),
        gene_id,
        seed,
        split_id,
        draws,
        n_threads,
        "weighted_pair_conditional",
    )


def allocation_test(
    b,
    basis,
    *,
    donors,
    exposure=None,
    inference_size=None,
    gene_id=0,
    seed=0,
    split_id=0,
    draws=131072,
    n_threads=1,
):
    """Within-stratum conditional allocation. Integer external Poisson exposures
    or homogeneous known NB2 with inference_size=(1-rho)*r. No plug-in sizes.
    """
    n = len(b)
    y = _uint(b, shape=(n,))
    z = _design(basis, n)
    _, ids = factor_ids(donors, "donors")
    if not n or ids.shape != (n,):
        raise ValueError("invalid strata")
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    off = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, n].astype(np.int64)
    z, y = z[order], y[order]
    if inference_size is not None:
        if exposure is not None:
            raise ValueError("NB requires homogeneous means within strata")
        mass, step = _fraction(inference_size)
        w = np.full(n, mass, np.uint64)
    else:
        w = (
            np.ones(n, np.uint64)
            if exposure is None
            else _uint(exposure, shape=(n,))[order]
        )
        step = 0
    if np.any(w == 0):
        raise ValueError("positive exposures required")
    k = z.shape[1]
    if not k:
        return {"testable": False, "p_value": np.nan, "guarantee": "untestable"}
    # Remove the stratum intercepts before choosing units for the Gram matrix.
    # Subtract a local reference first to preserve small within-donor changes.
    weights = np.empty(n)
    for lo, hi in pairwise(off):
        total = float(y[lo:hi].sum(dtype=float))
        weight = w[lo:hi].astype(float)
        mass = weight.sum()
        pi = weight / mass
        part = z[lo:hi]
        part -= part[:1].copy()
        part -= pi @ part
        weights[lo:hi] = total * ((mass + step * total) / (mass + step)) * pi
    scale = np.max(np.abs(z), axis=0)
    z /= np.where(scale > 0, scale, 1)
    cov = (z.T * weights) @ z
    m = np.linalg.pinv(cov, hermitian=True)
    m = np.ascontiguousarray((m + m.T) * 0.5)
    return _mc(
        "allocation_mc",
        (n, len(off) - 1, k, off, y, w, step, z, m),
        gene_id,
        seed,
        split_id,
        draws,
        n_threads,
        "dirichlet_multinomial" if step else "multinomial",
    )


def donor_holdout(donors, training_ids):
    """Return disjoint discovery and validation row indices before selection."""
    levels, ids = factor_ids(donors, "donors")
    keys = {id_key(v) for v in identifier_values(list(training_ids), "training_ids")}
    train = np.array([id_key(v) in keys for v in levels], dtype=bool)[ids]
    if not train.any() or len(np.unique(ids[~train])) < 2:
        raise ValueError("require training and at least two validation donors")
    return np.flatnonzero(train), np.flatnonzero(~train)


def donor_replication(
    effects, *, sign_invariant, gene_id=0, seed=0, split_id=0, draws=0
):
    """One independent effect per held-out donor. Zero draws enumerates signs."""
    if sign_invariant is not True:
        raise ValueError("joint sign invariance required")
    x = _double(effects, 1)
    ge, p = np.zeros(1, np.uint64), np.full(1, np.nan)
    rc = _call("donor_sign", len(x), x, gene_id, seed, split_id, draws, ge, p)
    return {
        "testable": not rc,
        "p_replication": float(p[0]),
        "n_ge": int(ge[0]) if not rc else None,
        "n_draws": draws or 2 ** (len(x) - 1),
        "reference_law": "donor_sign_flip",
    }


def adjust(p, method="holm"):
    """Keep untestable members in the declared family, with no rejection."""
    p = _double(p, 1)
    if not len(p) or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid family")
    order = np.argsort(p)
    ranked = np.nan_to_num(p[order], nan=1.0)
    m = len(p)
    if method == "holm":
        adj = np.maximum.accumulate(ranked * np.arange(m, 0, -1))
    elif method in ("bh", "by"):
        ranks = np.arange(1, m + 1)
        correction = (1 / ranks).sum() if method == "by" else 1
        adj = np.minimum.accumulate((ranked * m * correction / ranks)[::-1])[::-1]
    else:
        raise ValueError("choose holm, bh or by")
    out = np.empty_like(p)
    out[order] = np.minimum(1, adj)
    return out


def merge_splits(p, method="e"):
    """Predeclared equal weights, common or intersection null, splits on axis 0."""
    p = np.asarray(p, float)
    if not p.size or not p.ndim or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid split p-values")
    p = np.nan_to_num(p, nan=1.0)
    if method == "e":
        with np.errstate(divide="ignore"):
            return np.minimum(1, 2 / np.mean(1 / np.sqrt(p), axis=0))
    if method == "quantile":
        return np.minimum(1, 2 * np.sort(p, axis=0)[(len(p) - 1) // 2])
    raise ValueError("choose e or quantile")


def selective_de(
    folds,
    discover,
    *,
    donors=None,
    exchangeable=False,
    exposure=None,
    inference_size=None,
    block_chol=None,
    draws=131072,
    n_threads=1,
):
    """Test a frozen design or named Gaussian contrasts from discover(A).

    Dense, cells by genes. The caller specifies model assumptions at splitting.
    Never close over the original observations or inference fold in discover.
    Count laws test a flat within-stratum null, so adjusted regressions and
    nested branch/shape tests require a Gaussian design. For block splitting
    supply the original Cholesky factor again as block_chol for whitening.
    Cell-level tests alone do not establish donor population effects.
    """
    a, b, receipt = folds
    family = receipt["family"]
    if family == "nb_plugin":
        raise ValueError("plug-in NB is approximate; use approximate_de")
    if (
        a.ndim != 2
        or a.shape != b.shape
        or _hash(a) != receipt.get("discovery_hash")
        or _hash(b) != receipt.get("inference_hash")
    ):
        raise ValueError("require intact dense folds")
    gaussian = family.startswith("gaussian")
    if gaussian and donors is not None:
        raise ValueError("encode Gaussian donor effects in the design or covariance")
    if not gaussian and donors is None:
        raise ValueError("count allocation requires prespecified strata")
    if family == "nb_known":
        # Recover the exact split size from the caller and verify its origin.
        vals = (
            inference_size
            if isinstance(inference_size, (list, np.ndarray))
            else [inference_size] * a.shape[1]
        )
        if inference_size is None or len(vals) != a.shape[1]:
            raise ValueError("supply the inference-fold NB sizes")
        q = 1 - Fraction(*receipt["rho"])
        original = [Fraction(*_fraction(v)) / q for v in vals]
        for name in ("numerator", "denominator"):
            key = "size_num_hash" if name == "numerator" else "size_den_hash"
            if (
                _hash(np.array([getattr(r, name) for r in original], np.uint64))
                != receipt[key]
            ):
                raise ValueError("inference size must equal (1-rho)*original size")
    elif inference_size is not None:
        raise ValueError("only known NB accepts inference_size")
    if exposure is not None and family != "poisson":
        raise ValueError("external exposures supported by Poisson allocation only")
    shapes = [None] * a.shape[1]
    if "block_id" in receipt:
        if block_chol is None:
            raise ValueError(
                "resupply the complete injection Cholesky factor for whitening"
            )
        L = _double(block_chol, 2)
        if L.shape != (a.size, a.size) or _hash(L) != receipt["noise_hash"]:
            raise ValueError("injection and whitening covariance factors disagree")
        for j in range(a.shape[1]):
            rows = L[j :: a.shape[1]]
            # Only independent gene-wise shapes admit conditioning on A_g alone.
            if family == "gaussian_conditional" and np.any(
                rows[:, np.arange(a.size) % a.shape[1] != j]
            ):
                raise ValueError(
                    "conditional Gaussian tests require independent gene errors"
                )
            shapes[j] = np.linalg.cholesky(rows @ rows.T)
    elif block_chol is not None:
        raise ValueError("block_chol requires a Gaussian block split")
    # Preserve integer precision when the callback works on count data.
    view = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
    selected = discover(view)
    # A callback can retain references to the originals via a closure.
    if _hash(a) != receipt["discovery_hash"] or _hash(b) != receipt["inference_hash"]:
        raise ValueError("require intact dense folds")
    if isinstance(selected, Discovery):
        selected = {selected.estimand: selected}
    designs = dict(selected)
    if not designs:
        raise ValueError("empty contrast family")
    if not gaussian and any(
        d.x0.shape != (len(a), 1) or np.any(d.x0 != 1) for d in designs.values()
    ):
        raise ValueError("conditional counts require a flat stratum null")
    if not gaussian and (
        a.dtype != np.uint64 or b.dtype != np.uint64 or np.any(a > 2**64 - 1 - b)
    ):
        raise ValueError("invalid count folds")
    rows = []
    for name, d in designs.items():
        current = []
        for j in range(a.shape[1]):
            opts = {
                "seed": int(receipt["seed"]),
                "split_id": receipt["split_id"],
                "gene_id": receipt["gene_ids"][j],
                "draws": draws,
                "n_threads": n_threads,
            }
            if gaussian:
                cond = family == "gaussian_conditional"
                r = gaussian_test(
                    b[:, j], d, a=a[:, j] if cond else None, chol_shape=shapes[j]
                )
            elif d.z.shape[1] == 0:
                r = {"p_value": np.nan, "testable": False, "reference_law": "zero_rank"}
            elif family == "binomial_conditional":
                r = conditional_pairs(
                    a[:, j] + b[:, j],
                    a[:, j],
                    d.z,
                    donors=donors,
                    exchangeable=exchangeable,
                    **opts,
                )
            else:
                size = vals[j] if family == "nb_known" else None
                r = allocation_test(
                    b[:, j],
                    d.z,
                    donors=donors,
                    exposure=exposure,
                    inference_size=size,
                    **opts,
                )
            current.append(dict(r, contrast=name, design_hash=d.digest))
        rows.append(current)
    p = np.array([[r["p_value"] for r in row] for row in rows])
    out = {f"p_{name}": v for name, v in zip(designs, p)}
    out["holm"] = adjust(p.ravel()).reshape(p.shape)
    out["by"] = adjust(p.ravel(), "by").reshape(p.shape)
    out["testable"] = np.isfinite(p)
    out["receipt"] = dict(
        receipt,
        biological_unit="observation" if gaussian else "within_stratum",
        downstream="finite_sample_under_stated_null",
        tests=rows,
        multiplicity=("holm", "by"),
        family_size=p.size,
    )
    return out


def approximate_de(folds, design, contrast, *, donors, **kwargs):
    """Huber-NB/CR2 effect estimation on the inference fold. Asymptotic only."""
    from .pipeline import run_de

    if folds.receipt["family"] != "nb_plugin":
        raise ValueError("requires an explicitly approximate NB plug-in split")
    fit = run_de(
        folds.inference.T.astype(float), design, contrast, clusters=donors, **kwargs
    )
    fit["thinning_receipt"] = dict(folds.receipt, downstream="approximate_huber_nb_cr2")
    return fit


_BIMODALITY = np.dtype(
    [(key, np.float64) for key in "mu_star mu_cap effect statistic df p_welch p_perm".split()]
    + [("hits", np.uint64), ("assignments", np.uint64)]
    + [(key, np.int32) for key in "n0 n1 n_blocks monte_carlo status".split()],
    align=True,
)


def thinned_bimodality(
    counts, arm, library_size, *, donor=None, cell_ids=None, gene_ids=None,
    seed=0, repeats=4, draws=1_000_000, h_stop=20, n_threads=1,
):
    """Compare factorial dispersion between two arms using disjoint pilots.

    Supply cells x genes integer counts, binary arm, positive external depths
    and optional donor labels nested in arm. Use at least 24 cells per donor
    or 288 per arm without donors. Preserve uint32 IDs when reordering data.

    effect is the arm 1 minus arm 0 mean of the asinh scores. A change in
    dispersion can arise without bimodality. The ratio of population moments
    cancels mean shifts, but the finite-sample transformed ratio can be biased.
    The permutation tail is exact under exchangeability of the active units,
    which does not follow from equal latent CV alone.

    Deal max(1, n_cells_in_donor // 288) blocks per donor or 12 per arm
    without donors. Every third cell estimates its block's rate. Pool pilot
    predictions for the other cells to set mu_star (15th percentile). For
    multiple draws first thin once to at most mu_cap (sorted index n // 4),
    then thin to mu_star. Each unit pools factorial excess and cross-products
    separately across eligible blocks and draws before taking one asinh
    ratio. n_blocks counts contributing blocks, not independent replicates.

    Monte Carlo stops on hit h_stop and reports h_stop / assignments,
    including when that hit occurs on the final draw. Otherwise p_perm
    is (hits + 1) / (draws + 1). Set h_stop=0 for a fixed draw count.
    Small orbits are always enumerated exactly.

    q_bh and q_by adjust p_perm over all input genes. q_welch_bh and
    q_welch_by adjust p_welch separately. status -7 denotes an untestable
    gene (both p-values one). Distinct constant arms retain permutation
    inference with df NaN and p_welch one. n0 and n1 count active donors or blocks.
    """
    y = _uint(counts, np.uint32)
    if y.ndim != 2 or not y.size:
        raise ValueError("Expected a nonempty cells x genes matrix")
    n, g = y.shape
    depth = _double(library_size, 1)
    if len(depth) != n:
        raise ValueError("Expected one library size per cell")
    if np.ma.is_masked(arm):
        raise ValueError("Masked arm")
    if np.asarray(arm).dtype.kind == "b":
        arm = np.asarray(arm, dtype=np.int32)
    labels = _uint(arm, np.int32, (n,))
    codes = None
    if donor is not None:
        values = identifier_values(donor, "donor")
        if len(values) != n or (values.dtype.kind == "f" and not np.isfinite(values).all()):
            raise ValueError("Expected one finite donor identifier per cell")
        codes = _uint(factor_ids(values, "donor")[1].reshape(-1), np.int32, (n,))
    result = np.empty(g, _BIMODALITY)
    _call("thinned_bimodality_bc", n, g, np.ascontiguousarray(y.T), depth, labels,
          codes, _ids(cell_ids, n), _ids(gene_ids, g), seed, repeats, draws,
          h_stop, n_threads, result)
    out = {key: result[key].copy() for key in result.dtype.names}
    out["testable"] = out["status"] == 0
    out["monte_carlo"] = out["monte_carlo"].astype(bool)
    for method in ("bh", "by"):
        out["q_" + method] = adjust(out["p_perm"], method)
        out["q_welch_" + method] = adjust(out["p_welch"], method)
    return out
