"""Donor-nested spatial contrasts. The primary test is randomisation, not REML.

Use (donor, slide, FOV) identifiers or supply raw FOVs with slide_ids.
Pass canonical gene-by-cell CSR as (indptr, indices, data) or a CSR object.
All donor-level arrays follow plan.donor_ids (sorted unique labels).
Sign flips require independent symmetric contrasts, the binomial sign test
requires fair nonzero signs, and label tests require exchangeability inside
blocks. Clinical labels do not establish exchangeability. Model SEs and
p_model assume independent donors even for the component sensitivity test.
"""

import ctypes as ct
import operator
import weakref
from functools import lru_cache

import numpy as np

from ._native_loader import load_native_library

_I, _L, _P = ct.c_int32, ct.c_int64, ct.c_void_p
_MODES = ("matched", "between", "broad")
_TESTS = ("exact_signflip", "component", "sign_test", "el_owen", "el_bartlett", "ael")


def _inference(name):
    if isinstance(name, (int, np.integer)) and 3 <= name <= 5:
        return _TESTS[name]
    if name == "el":
        return "ael"
    return "exact_signflip" if name == "donor" else name


def _fields(names, kind=_P):
    return [(name, kind) for name in names.split()]


class _Config(ct.Structure):
    _fields_ = _fields(
        "version donors sections min_cells min_fovs threads inference", _I
    ) + [("cells", _L), ("width", ct.c_double), ("seed", ct.c_uint64)]


class _Cells(ct.Structure):
    _fields_ = _fields("x y library donor section niche")


class _CSR(ct.Structure):
    _fields_ = _fields("genes nnz", _L) + _fields("ptr indices data")


class _Result(ct.Structure):
    _fields_ = _fields(
        "effect se df p_exact p_model donor_effect p_min "
        "n_active status n_extreme n_assignments"
    )


class _Support(ct.Structure):
    _fields_ = (
        _fields("n_tiles n_fovs n_active n_components", _I)
        + _fields("n_included n_excluded", _L)
        + [("tile_width", ct.c_double)]
        + _fields("weight tile component fovs")
    )


@lru_cache(None)
def _lib():
    lib = load_native_library(
        "quickmaffs_spatial",
        env_var="QUICKMAFFS_SPATIAL_SO",
        required_symbol="qm_spatial_plan_create_ex",
    )
    if lib is None:
        raise RuntimeError("Build native/libquickmaffs_spatial.so first")
    for name, args in {
        "radial_scaled_v1": [_L, _P, _P, _P, ct.c_double, _P, _P],
        "plan_create_ex": [_P, _P, _I, _P, _P],
        "plan_free": [_P],
        "diagnostics": [_P, _P],
        "accumulate": [_P, _P, _I, _P],
        "infer": [_P, _L, _I, _I, _P],
        "fit_ex": [_P, _P, _I, _I, _P],
        "by": [_P, _L, _P],
        "model": [_P, _L, _I, _P, _I, _P, _P],
        "donor_el_v1": [_P, _L, _I, _P, ct.c_double, _I, _I, _P],
        "donor_test_ex": [_P, _L, _I, _P, _P, _I, ct.c_uint64, _P],
        "is_mc": [_I, _P, _P],
    }.items():
        fn = getattr(lib, "qm_spatial_" + name)
        fn.argtypes = args
        fn.restype = None if name == "plan_free" else ct.c_int
    return lib


def _check(rc):
    if rc == -2:
        raise MemoryError("Spatial allocation failed")
    if rc:
        raise ValueError("Invalid spatial design, counts or noncanonical CSR")


def _positive(x):
    n = operator.index(x)
    if not 0 < n <= 2**31 - 1:
        raise ValueError("Expected a positive int32")
    return n


def _numeric(x, dtype=np.float64, ndim=1):
    a = np.asarray(x)
    if a.ndim != ndim or a.dtype.kind not in "biuf":
        raise ValueError("Incorrect array shape or non-numeric data")
    if np.dtype(dtype).kind == "i" and a.size:
        info = np.iinfo(dtype)
        if a.dtype.kind == "f" and (
            not np.isfinite(a).all() or (a != np.floor(a)).any()
        ):
            raise ValueError("Expected finite integral values")
        if int(a.min()) < info.min or int(a.max()) > info.max:
            raise ValueError("Integer out of range")
    return np.require(a, dtype=dtype, requirements=["C", "A"])


def _labels(x, n):
    # Preserve Python types before NumPy can promote mixed identifiers.
    a = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=object)
    if a.shape != (n,) or a.dtype.kind not in "biufOUS":
        raise ValueError("Expected one label per observation")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError("Nonfinite label")
    if a.dtype.kind == "O" and any(
        v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v))
        for v in a
    ):
        raise ValueError("Missing label")
    if a.dtype.kind == "O":
        keys = [(type(v), v) for v in a]
        try:
            ordered = sorted(set(keys), key=lambda k: (k[0].__module__, k[0].__qualname__, k[1]))
        except TypeError as exc:
            raise ValueError("Expected sortable scalar labels") from exc
        lookup = {key: i for i, key in enumerate(ordered)}
        labels = np.empty(len(ordered), dtype=object)
        labels[:] = [v for _, v in ordered]
        return labels, np.fromiter((lookup[k] for k in keys), np.int32, count=n)
    labels, codes = np.unique(a, return_inverse=True)
    return labels, codes.reshape(-1).astype(np.int32)


def _ptr(a):
    return None if a is None else a.ctypes.data


class SpatialPlan:
    """Reusable immutable native design. Diagnostic arrays are detached copies."""

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError("Spatial plans are immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        raise AttributeError("Spatial plans are immutable")

    def __init__(self, handle, mode, labels, n, seed):
        self.seed = seed
        self._handle = handle
        self._n_donors = len(labels)
        weakref.finalize(self, _lib().qm_spatial_plan_free, handle)
        labels.flags.writeable = False
        self.mode, self.donor_ids, self.n_cells = mode, labels, n
        s = _Support()
        _check(_lib().qm_spatial_diagnostics(handle, ct.byref(s)))
        self.support = {key: getattr(s, key) for key, _ in s._fields_[:7]}
        for name, dtype, size in (
            ("weight", ct.c_double, n),
            ("tile", _I, n),
            ("component", _I, len(labels)),
            ("fovs", _I, len(labels)),
        ):
            addr = ct.cast(getattr(s, name), ct.POINTER(dtype))
            view = np.ctypeslib.as_array(addr, (size,)).copy()
            view.flags.writeable = False
            setattr(self, name, view)


def spatial_plan(
    coords,
    donor_ids,
    section_ids,
    niche,
    library_size,
    *,
    slide_ids=None,
    tile_width=2048,
    min_cells=3,
    min_fovs=2,
    mode="matched",
    seed=0,
):
    """Freeze geometry. Niche is -1 excluded, 0 reference, 1 target.

    matched weights tiles and FOVs equally inside donors. broad pools the
    two niches separately within each donor. between averages all included
    cells within each FOV, then FOVs within donor (niche=None includes all).
    min_cells applies to each niche in matched tiles or broad donors, and
    to total included cells per FOV in between mode.
    """
    coords = _numeric(coords, ndim=2)
    n = _positive(len(coords))
    if coords.shape != (n, 2) or not 0 <= operator.index(seed) < 2**64:
        raise ValueError("Expected N x 2 coordinates and a uint64 seed")
    labels, d = _labels(donor_ids, n)
    _, f = _labels(section_ids, n)
    s = None
    if slide_ids is not None:
        _, s = _labels(slide_ids, n)
        # Unambiguous tuple encoding even for FOV numbers reused across slides.
        key = d.astype(np.int64) * (int(s.max()) + 1) + s
        if int(key.max()) > (2**63 - 1 - int(f.max())) // (int(f.max()) + 1):
            raise ValueError("Too many distinct section labels")
        _, f = _labels(key * (int(f.max()) + 1) + f, n)
    if niche is None and mode == "between":
        niche = np.zeros(n, np.int8)
    arrays = (
        _numeric(coords[:, 0]),
        _numeric(coords[:, 1]),
        _numeric(library_size),
        d,
        f,
        _numeric(niche, np.int8),
    )
    if any(len(a) != n for a in arrays):
        raise ValueError("Mismatched cell array lengths")
    cfg = _Config(
        1,
        len(labels),
        int(f.max()) + 1,
        _positive(min_cells),
        _positive(min_fovs),
        1,
        0,
        n,
        tile_width,
        seed,
    )
    cells = _Cells(*map(_ptr, arrays))
    handle = _P()
    _check(
        _lib().qm_spatial_plan_create_ex(
            ct.byref(cfg),
            ct.byref(cells),
            _MODES.index(mode),
            _ptr(s),
            ct.byref(handle),
        )
    )
    return SpatialPlan(handle, mode, labels, n, seed)


def _csr(csr, n):
    if hasattr(csr, "indptr"):
        if getattr(csr, "format", "csr") != "csr" or tuple(csr.shape) != (
            len(csr.indptr) - 1,
            n,
        ):
            raise ValueError("Expected gene x cell CSR")
        csr = csr.indptr, csr.indices, csr.data
    ptr, idx, data = csr
    arrays = _numeric(ptr, np.int64), _numeric(idx, np.int32), _numeric(data)
    if len(arrays[0]) < 2 or len(arrays[1]) != len(arrays[2]):
        raise ValueError("Invalid CSR lengths")
    a = _CSR(len(arrays[0]) - 1, len(arrays[1]), *map(_ptr, arrays))
    a.buffers = arrays
    return a


def _outputs(g, d):
    out = {}
    for key, _ in _Result._fields_:
        dtype = (
            np.uint64
            if key in ("n_extreme", "n_assignments")
            else np.int32
            if key in ("n_active", "status")
            else np.float64
        )
        out[key] = np.empty((g, d) if key == "donor_effect" else g, dtype)
    return out, _Result(*map(_ptr, out.values()))


def spatial_by(p):
    """BY adjustment over the entire family, including untestable rows."""
    p = _numeric(p)
    q = np.empty_like(p)
    _check(_lib().qm_spatial_by(_ptr(p), len(p), _ptr(q)))
    return q


def _finish(out, units, mc, adjust, *, el=False):
    if adjust not in ("BY", None):
        raise ValueError("adjust must be BY or None")
    out["testable"] = out["status"] == 0
    out["n_independent"] = units
    out["monte_carlo"] = bool(mc)
    out["p_el" if el else "p_randomisation"] = out["p_exact"]
    # True if even the largest BY threshold (alpha=0.05) is unreachable.
    m = len(out["effect"])
    harmonic = np.sum(1.0 / np.arange(1, m + 1)) if adjust else 1.0
    out["resolution_limited"] = out["p_min"] > 0.05 / harmonic
    if adjust:
        out["q_by"] = spatial_by(out["p_exact"])
    return out


def donor_el_test(
    effects, *, active_mask=None, mu0=0.0, inference="ael", adjust="BY", n_threads=4
):
    """Test a mean across independent donors in each row of G x D effects.

    'el_owen' uses a chi-square tail. 'el_bartlett' and 'ael' (alias 'el')
    use an excess Bartlett correction and an F tail. These are approximate
    p-values, returned as p_el and in the common p_exact field. Unadjusted
    empirical likelihood assigns zero outside the open donor range. AEL
    adds one pseudo-observation. The reported mean and SE use real donors.
    p_min=0 marks the absence of a permutation grid. Small samples can
    still bound how small an adjusted empirical likelihood tail can be.

    By default each row uses its finite entries. An explicit length-D mask
    fixes the donor set, so any nonfinite selected value invalidates the row.
    Constant rows and rows with fewer than three active donors are neutral.
    """
    mode = _TESTS.index(_inference(inference))
    if mode < 3:
        raise ValueError("Expected el_owen, el_bartlett, ael or el")
    y = _numeric(effects, ndim=2)
    g, d = y.shape
    mask = None
    if active_mask is not None:
        mask = _numeric(active_mask, np.int8)
        if len(mask) != d or not np.isin(mask, (0, 1)).all():
            raise ValueError("Expected one binary active flag per donor")
    out, result = _outputs(g, d)
    _check(_lib().qm_spatial_donor_el_v1(
        _ptr(y), g, _positive(d), _ptr(mask), float(mu0), mode,
        _positive(n_threads), ct.byref(result)
    ))
    out["donor_effect"] = y
    return _finish(out, out["n_active"], False, adjust, el=True)


def donor_test(effects, treatment, blocks=None, *, adjust="BY", seed=0, n_threads=4):
    """Test a binary donor contrast or niche interaction, standardised by block size."""
    y = _numeric(effects, ndim=2)
    g, d = y.shape
    _positive(d)
    t = _numeric(treatment, np.int32)
    if t.size != d:
        raise ValueError("One treatment per donor required")
    b = None if blocks is None else _labels(blocks, d)[1]
    out, result = _outputs(g, d)
    if not 0 <= operator.index(seed) < 2**64:
        raise ValueError("Expected a uint64 seed")
    _check(
        _lib().qm_spatial_donor_test_ex(
            _ptr(y),
            g,
            d,
            _ptr(t),
            _ptr(b),
            _positive(n_threads),
            seed,
            ct.byref(result),
        )
    )
    out["donor_effect"] = y
    mc = _lib().qm_spatial_is_mc(d, _ptr(t), _ptr(b))
    if mc < 0:
        _check(mc)
    return _finish(out, d, mc, adjust)


def spatial_effects(csr_gene_cell, plan, *, n_threads=4):
    """Return G x D summaries without running tests. Inactive donors are NaN."""
    csr = _csr(csr_gene_cell, plan.n_cells)
    y = np.empty((csr.genes, plan._n_donors))
    _check(
        _lib().qm_spatial_accumulate(
            plan._handle, ct.byref(csr), _positive(n_threads), _ptr(y)
        )
    )
    return y


def spatial_de(
    csr_gene_cell,
    plan,
    *,
    inference="exact_signflip",
    adjust="BY",
    n_threads=4,
    treatment=None,
    blocks=None,
):
    """Test matched/broad donor contrasts, between-donor DE or interactions.

    'el_owen', 'el_bartlett' and 'ael' ('el') test a zero mean across
    independent donors. See donor_el_test for calibration and hull limits.
    inference='donor' aliases 'exact_signflip'.
    inference='component' flips sums over connected donor-slide components.
    'sign_test' tests directional balance, excluding zero differences. Above
    20 flip units or 2**20 assignments p_exact holds the plus-one Monte Carlo
    estimate, identified by monte_carlo=True. For gene batches set adjust=None
    and call spatial_by on the concatenated p-values.
    """
    inference = _inference(inference)
    if treatment is not None:
        if inference != "exact_signflip":
            raise ValueError("Treatment uses whole-donor assignment inference")
        y = spatial_effects(csr_gene_cell, plan, n_threads=n_threads)
        mask = plan.fovs > 0
        t = _numeric(treatment, np.int32)
        if t.shape != mask.shape:
            raise ValueError("Provide all donors in plan order")
        b = None if blocks is None else _labels(blocks, len(t))[1][mask]
        if mask.any():
            out = donor_test(
                y[:, mask],
                t[mask],
                b,
                adjust=adjust,
                seed=plan.seed,
                n_threads=n_threads,
            )
        else:
            out = donor_test(
                y, t, blocks, adjust=adjust, seed=plan.seed, n_threads=n_threads
            )
            out["n_independent"] = 0
            out["n_active"].fill(0)
        out["donor_effect"] = y
        return out
    if blocks is not None or plan.mode == "between":
        raise ValueError("Treatment required")
    csr = _csr(csr_gene_cell, plan.n_cells)
    out, result = _outputs(csr.genes, plan._n_donors)
    _check(
        _lib().qm_spatial_fit_ex(
            plan._handle,
            ct.byref(csr),
            _TESTS.index(inference),
            _positive(n_threads),
            ct.byref(result),
        )
    )
    return _finish_niche(out, plan, inference, adjust)


def spatial_infer(
    effects, plan, *, inference="exact_signflip", adjust="BY", n_threads=4
):
    """Reuse G x D niche effects in plan order with spatial_de inference modes."""
    inference = _inference(inference)
    y = _numeric(effects, ndim=2)
    g, d = y.shape
    if d != plan._n_donors:
        raise ValueError("Mismatched donor count")
    out, result = _outputs(g, d)
    out["donor_effect"] = y
    result.donor_effect = _ptr(y)
    _check(
        _lib().qm_spatial_infer(
            plan._handle,
            g,
            _TESTS.index(inference),
            _positive(n_threads),
            ct.byref(result),
        )
    )
    return _finish_niche(out, plan, inference, adjust)


def _finish_niche(out, plan, inference, adjust):
    if inference in _TESTS[3:]:
        return _finish(out, out["n_active"], False, adjust, el=True)
    units = plan.support["n_components" if inference == "component" else "n_active"]
    if inference == "sign_test":
        y = out["donor_effect"]
        return _finish(
            out,
            np.sum(np.isfinite(y) & (y != 0) & (plan.fovs > 0), axis=1),
            False,
            adjust,
        )
    return _finish(out, units, units > 20, adjust)


def donor_model(effects, design, contrast):
    """Secondary OLS/CR2 inference on G x D summaries with a D x P design.

    Include the intercept explicitly. Collinearity, leverage one, and
    nonfinite outcomes neutralise the test. No exchangeability is assumed.
    """
    y = _numeric(effects, ndim=2)
    x = _numeric(design, ndim=2)
    c = _numeric(contrast)
    g, d = y.shape
    if x.shape != (_positive(d), _positive(len(c))):
        raise ValueError("Expected a donor-by-covariate design and matching contrast")
    out, result = _outputs(g, d)
    _check(
        _lib().qm_spatial_model(
            _ptr(y), g, d, _ptr(x), len(c), _ptr(c), ct.byref(result)
        )
    )
    return {key: out[key] for key in ("effect", "se", "df", "p_model")} | {
        "testable": out["status"] == 0,
        "n_independent": d,
    }


def radial_niche(coords, positive, frame_ids, *, um_per_unit=1.0):
    """Return (distance_um, niche) to the nearest positive centroid per frame.

    Use unique donor-slide or run IDs for registered global coordinates.
    Use separate frames for unrelated local coordinate systems. Freeze the
    positive mask from morphology or a discovery fold. Apply lineage and QC
    exclusions separately before spatial_plan. Distances below 15 or above
    250 microns get -1, [15, 60) gets 1 and [60, 250] gets 0.
    """
    if any(np.ma.is_masked(a) for a in (coords, positive, frame_ids)):
        raise ValueError("Masked geometry or labels")
    xy = _numeric(coords, ndim=2)
    n = _positive(len(xy))
    scale = float(um_per_unit)
    if xy.shape != (n, 2) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected N x 2 coordinates and positive finite scale")
    mask = _numeric(positive, np.int8)
    if len(mask) != n:
        raise ValueError("Expected one positive flag per cell")
    frames = _labels(frame_ids, n)[1]
    distance, niche = np.empty(n), np.empty(n, np.int8)
    _check(_lib().qm_spatial_radial_scaled_v1(
        n, _ptr(xy), _ptr(frames), _ptr(mask), scale, _ptr(distance), _ptr(niche)
    ))
    return distance, niche
