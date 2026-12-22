"""Comprehensive tests for QuickMAFFS v1.1 C++20 Manifold, Safe Pairwise-Hodge & Asymmetric ASH.

Verifies:
  1. Strict zero-SciPy execution (``sys.modules["scipy"] = None``) across all new v1.1 modules
     and top-level wired APIs (``manifold_backend``, ``hodge_gauge``, ``plugins.manifold``,
     ``run_de(norm_method="hodge", shrinkage="ash")``, ``run_de_anndata(singlecell_mode="manifold")``,
     and ``run_streaming_h5ad(mode="manifold")``).
  2. Exact C++20 native vs pure-NumPy parity (``< 1e-8``) across all 4 native kernels and
     end-to-end ``run_manifold_de``, plus exact dense-matrix Bell-McCaffrey ``tr(G^2)`` / ``df_bm``
     and Astra P0 regression guards.
  3. Exact mathematical invariances: donor/sample permutation (``D=8`` & ``D=40``),
     gene permutation, cell-order permutation, embedding orthogonal rotation & shift,
     covariate affine shift & unit scaling (``1e-6 .. 1e4``), contrast scaling (``1e-9 .. 1e9``),
     and sparse-vs-dense parity.
  4. Bulk degenerate limit identity (``N = D`` / ``basis=None``).
  5. Compositional storm defense: ``30%`` clean recovery, ``50%`` symmetric no false alarm,
     and ``40% / 45% / 50%`` asymmetric fail-safe non-inversion with elevated ``gamma_scale_effective``.
  6. Adversarial single-cell manifold & outlier calibration: opposing continuous gradient,
     rare 1% niche, pure-DA + zero-DE curved trajectory, rogue-donor 20x outlier burst,
     and sparse clinical-biopsy ``p_rare`` donor-identifiability guard.
  7. Streaming on-disk ``.h5ad`` manifold parity vs in-memory manifold (``run_streaming_manifold_h5ad``
     and ``run_streaming_h5ad(..., mode="manifold")``, including ``cell_mask``) plus
     ``run_de_anndata(..., singlecell_mode="manifold")``.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs.hodge_gauge import (
    asymmetric_ash_shrink,
    pairwise_hodge_gauge,
    pairwise_hodge_size_factors,
    safe_contrast_mode_refinement,
    signal_free_kurtosis_and_geff,
)
from quickmaffs.manifold_backend import (
    accumulate_csr_strata,
    active_manifold_backend_path,
    asymmetric_ash_em,
    has_manifold_native,
    manifold_native_isa,
    paired_schur_cr2,
    pairwise_hodge_shifts,
)
from quickmaffs.plugins.manifold import (
    build_landmark_manifold,
    combine_weighted_simes,
    interpolate_cell_isoclines,
    run_manifold_de,
    run_streaming_manifold_h5ad,
    streaming_within_donor_pca,
)
from quickmaffs.plugins.singlecell import _SimpleCSR

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Local zero-SciPy helpers (no scipy import anywhere in this test module!)
# ---------------------------------------------------------------------------


def _dense_to_simple_csr(arr: np.ndarray) -> _SimpleCSR:
    """Convert a 2D dense array into ``_SimpleCSR`` without importing SciPy."""
    a = np.asarray(arr, dtype=np.float64)
    n_rows, n_cols = a.shape
    rows, cols = np.nonzero(a)
    data = np.ascontiguousarray(a[rows, cols], dtype=np.float64)
    indices = np.ascontiguousarray(cols, dtype=np.int32)
    counts = np.bincount(rows, minlength=n_rows)
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return _SimpleCSR(data=data, indices=indices, indptr=indptr, shape=(n_rows, n_cols))


class _DuckAnnData:
    """Minimal zero-SciPy / zero-AnnData duck-typed AnnData container for testing."""

    def __init__(self, X, obs: dict[str, np.ndarray], var_names: list[str], obsm: dict[str, np.ndarray] | None = None):
        self.X = X
        self.obs = obs
        self.var = {"gene": np.asarray(var_names)}
        self.obs_names = [f"cell_{i}" for i in range(X.shape[0])]
        self.var_names = list(var_names)
        self.obsm = obsm if obsm is not None else {}
        self.layers = {}
        self.shape = X.shape
        self.n_obs = X.shape[0]
        self.n_vars = X.shape[1]


def _write_h5ad_zero_scipy(
    path: Path,
    csr: _SimpleCSR,
    obs: dict[str, np.ndarray],
    var_names: list[str],
    obsm: dict[str, np.ndarray] | None = None,
) -> None:
    """Write a compliant cell-major CSR ``.h5ad`` file using ``h5py`` only (zero SciPy/AnnData)."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        x_grp = f.create_group("X")
        x_grp.attrs["encoding-type"] = "csr_matrix"
        x_grp.attrs["encoding-version"] = "0.1.0"
        x_grp.attrs["shape"] = np.array(csr.shape, dtype=np.int64)
        x_grp.create_dataset("data", data=np.asarray(csr.data, dtype=np.float32))
        x_grp.create_dataset("indices", data=np.asarray(csr.indices, dtype=np.int32))
        x_grp.create_dataset("indptr", data=np.asarray(csr.indptr, dtype=np.int64))

        obs_grp = f.create_group("obs")
        obs_grp.attrs["encoding-type"] = "dataframe"
        obs_grp.attrs["_index"] = "_index"
        obs_grp.create_dataset("_index", data=np.array([f"cell_{i}" for i in range(csr.shape[0])], dtype="S"))
        for k, v in obs.items():
            arr = np.asarray(v)
            if arr.dtype.kind in ("U", "O"):
                obs_grp.create_dataset(k, data=np.array([str(x).encode("utf-8") for x in arr], dtype="S"))
            else:
                obs_grp.create_dataset(k, data=arr)

        var_grp = f.create_group("var")
        var_grp.attrs["encoding-type"] = "dataframe"
        var_grp.attrs["_index"] = "_index"
        var_grp.create_dataset("_index", data=np.array([str(g).encode("utf-8") for g in var_names], dtype="S"))

        if obsm:
            obsm_grp = f.create_group("obsm")
            for k, mat in obsm.items():
                obsm_grp.create_dataset(k, data=np.asarray(mat, dtype=np.float64))


def _make_bulk_data(seed: int = 42, D: int = 8, G: int = 240, n_de: int = 24):
    rng = np.random.default_rng(seed)
    cond = np.array([0.0] * (D // 2) + [1.0] * (D - D // 2), dtype=np.float64)
    batch = np.array([float(i % 2) for i in range(D)], dtype=np.float64)
    age = rng.normal(50.0, 10.0, size=D)
    base = np.exp(rng.normal(-6.5, 1.2, size=G))
    lfc = np.zeros(G, dtype=np.float64)
    lfc[:n_de] = rng.choice([-1.0, 1.0], size=n_de) * rng.uniform(1.0, 1.8, size=n_de)
    log_r = np.log(base)[None, :] + np.outer(cond, lfc * np.log(2.0)) + rng.normal(0.0, 0.15, size=(D, G))
    rates = np.exp(log_r)
    rates /= rates.sum(axis=1, keepdims=True)
    lib = rng.uniform(2e5, 6e5, size=D)
    Y = rng.poisson(lib[:, None] * rates).astype(np.float64)
    X = np.column_stack([np.ones(D), cond, batch, age])
    c_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    donors = [f"D{d:02d}" for d in range(D)]
    genes = [f"G{g:04d}" for g in range(G)]
    return Y, X, c_vec, donors, genes


def _make_storm_counts(frac_de: float, seed: int, D: int = 16, G: int = 2000):
    rng = np.random.default_rng(seed)
    n_de = int(round(frac_de * G))
    mu = np.full((D, G), 50.0, dtype=np.float64)
    mu[D // 2 :, :n_de] *= 4.0
    mu = mu / mu.sum(axis=1, keepdims=True) * 1e5
    Y = rng.poisson(rng.gamma(4.0, mu / 4.0)).astype(np.float64)
    X = np.column_stack([np.ones(D), np.array([0.0] * (D // 2) + [1.0] * (D - D // 2))])
    c_vec = np.array([0.0, 1.0], dtype=np.float64)
    donors = [f"S{d:02d}" for d in range(D)]
    return Y, X, c_vec, donors, n_de


# ---------------------------------------------------------------------------
# 1. Strict Zero-SciPy Subprocess Gate Across All New v1.1 Modules & Adapters
# ---------------------------------------------------------------------------


def test_zero_scipy_strict_across_all_v11_modules_and_adapters(tmp_path: Path) -> None:
    """Block ``scipy`` completely via ``sys.modules['scipy'] = None`` and exercise every v1.1 API."""
    h5_file = tmp_path / "zero_scipy_stream.h5ad"
    has_h5py = True
    try:
        import h5py  # noqa: F401
    except ImportError:
        has_h5py = False

    code = f"""
import sys
sys.modules["scipy"] = None
for mod_name in list(sys.modules):
    if mod_name == "scipy" or mod_name.startswith("scipy."):
        sys.modules[mod_name] = None

import numpy as np
import quickmaffs as qm
from quickmaffs.manifold_backend import (
    has_manifold_native,
    pairwise_hodge_shifts,
    accumulate_csr_strata,
    paired_schur_cr2,
    asymmetric_ash_em,
)
from quickmaffs.hodge_gauge import (
    pairwise_hodge_gauge,
    pairwise_hodge_size_factors,
    safe_contrast_mode_refinement,
    asymmetric_ash_shrink,
    signal_free_kurtosis_and_geff,
)
from quickmaffs.plugins.manifold import (
    streaming_within_donor_pca,
    build_landmark_manifold,
    run_manifold_de,
    run_streaming_manifold_h5ad,
)
from quickmaffs.plugins.singlecell import _SimpleCSR

assert sys.modules.get("scipy") is None
assert has_manifold_native() is True
assert qm.has_manifold_native() is True

rng = np.random.default_rng(123)
D, n_per, G = 8, 80, 120
N = D * n_per
donor_idx = np.repeat(np.arange(D), n_per)
donors = np.array([f"D{{d}}" for d in donor_idx])
cond_d = np.array([0.0] * 4 + [1.0] * 4)
cond_c = np.array(["B" if c > 0.5 else "A" for c in cond_d[donor_idx]])
X = np.column_stack([np.ones(D), cond_d])
c_vec = np.array([0.0, 1.0])
t_val = rng.uniform(-1.0, 1.0, size=N)
Z = np.column_stack([2.0 * t_val, t_val ** 2, rng.normal(0, 0.15, (N, 2))])
base = rng.normal(-5.5, 0.8, size=G)
lr = base[None, :] + rng.normal(0, 0.12, (D, G))[donor_idx]
lr[:, :15] += np.outer(cond_d[donor_idx] * t_val, np.full(15, 1.5 * np.log(2.0)))
rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
Y = rng.poisson(1500.0 * rates).astype(np.float64)

# 1. hodge_gauge + run_de(norm_method="hodge", shrinkage="ash")
C_bulk = np.vstack([Y[donor_idx == d].sum(axis=0) for d in range(D)])
L_bulk = C_bulk.sum(axis=1)
hg = pairwise_hodge_gauge(C_bulk, L_bulk, np.ones(D), np.full((D, G), 0.1))
assert np.all(np.isfinite(hg["gamma"]))
sf = pairwise_hodge_size_factors(C_bulk.T, X=X)
assert np.all(np.isfinite(sf["size_factors"]))
ref = safe_contrast_mode_refinement(rng.normal(0.0, 0.2, G), np.full(G, 0.15), geff_ratio=0.8)
assert np.isfinite(ref["delta_c"]) and np.isfinite(ref["var_delta_safe"])
ash = asymmetric_ash_shrink(rng.normal(0.0, 0.5, G), np.full(G, 0.2), np.full(G, 10.0))
assert np.all(np.isfinite(ash["lfc_shrunk_log2"]))

r_de = qm.run_de(C_bulk.T, X, c_vec, norm_method="hodge", gamma_scale=0.0, shrinkage="ash")
assert np.all(np.isfinite(r_de["p_scale"]))
assert "hodge_gauge" in r_de

# 2. run_manifold_de (within_donor_pca and explicit embedding) + cell_isoclines
res1 = qm.run_manifold_de(Y, X, c_vec, donors, basis="within_donor_pca")
res2 = qm.run_manifold_de(Y, X, c_vec, donors, embedding=Z)
assert res1["diagnostics"]["manifold_native_active"] is True
assert np.all(np.isfinite(res1["p_omni"])) and np.all(np.isfinite(res2["p_omni"]))
iso = res2["cell_isoclines"]([0, 1, 2], shrunk=True)
assert iso.shape == (N, 3) and np.all(np.isfinite(iso))

# 3. run_de_anndata(..., singlecell_mode="manifold") on zero-SciPy duck-typed AnnData
rows, cols = np.nonzero(Y)
indptr = np.zeros(N + 1, dtype=np.int64)
np.cumsum(np.bincount(rows, minlength=N), out=indptr[1:])
csr = _SimpleCSR(Y[rows, cols].astype(np.float64), cols.astype(np.int32), indptr, (N, G))

class _DuckAD:
    pass
ad_obj = _DuckAD()
ad_obj.X = csr
ad_obj.obs = {{"donor": donors, "condition": cond_c}}
ad_obj.var = {{"gene": np.array([f"G{{g}}" for g in range(G)])}}
ad_obj.obs_names = [f"cell_{{i}}" for i in range(N)]
ad_obj.var_names = [f"G{{g}}" for g in range(G)]
ad_obj.obsm = {{"X_pca": Z}}
ad_obj.layers = {{}}
ad_obj.shape = (N, G)

res_ad = qm.run_de_anndata(
    ad_obj, "~ condition", contrast=("condition", "B", "A"),
    clusters="donor", singlecell_mode="manifold", basis="X_pca",
)
assert np.allclose(res_ad["p_omni"], res2["p_omni"], rtol=1e-12, atol=1e-12)

# 4. run_streaming_h5ad(..., mode="manifold") with zero SciPy
if {has_h5py!r}:
    import h5py
    with h5py.File({str(h5_file)!r}, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array([N, G], dtype=np.int64)
        xg.create_dataset("data", data=csr.data.astype(np.float32))
        xg.create_dataset("indices", data=csr.indices)
        xg.create_dataset("indptr", data=csr.indptr)
        og = f.create_group("obs")
        og.attrs["encoding-type"] = "dataframe"
        og.attrs["_index"] = "_index"
        og.create_dataset("_index", data=np.array([f"c{{i}}".encode() for i in range(N)]))
        og.create_dataset("donor", data=np.array([s.encode() for s in donors]))
        og.create_dataset("condition", data=np.array([s.encode() for s in cond_c]))
        vg = f.create_group("var")
        vg.attrs["encoding-type"] = "dataframe"
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array([f"G{{g}}".encode() for g in range(G)]))
        mg = f.create_group("obsm")
        mg.create_dataset("X_pca", data=Z)
    r_sh = qm.run_streaming_h5ad(
        {str(h5_file)!r}, "~ condition", ("condition", "B", "A"),
        cluster_col="donor", mode="manifold", basis="X_pca",
    )
    assert np.allclose(r_sh["p_omni"], res2["p_omni"], rtol=1e-10, atol=1e-10)

assert sys.modules.get("scipy") is None
print("ZERO_SCIPY_V11_OK")
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert proc.returncode == 0, f"Zero-SciPy test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_SCIPY_V11_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Exact C++20 Native vs Pure-NumPy Parity & Astra P0 Kernel Regressions
# ---------------------------------------------------------------------------


def test_native_manifold_library_loaded() -> None:
    assert has_manifold_native() is True
    assert qm.has_manifold_native() is True
    assert manifold_native_isa() >= 0
    path = active_manifold_backend_path()
    assert path is not None and Path(path).is_file()


def test_pairwise_hodge_shifts_parity_antisymmetry_and_edge_cases() -> None:
    rng = np.random.default_rng(101)
    D, G = 10, 300
    C = rng.poisson(25.0, size=(D, G)).astype(np.float64)
    L = np.maximum(C.sum(axis=1), 1.0)
    k = rng.uniform(1.0, 2.5, size=D)
    phi = rng.uniform(0.02, 0.3, size=(D, G))
    pairs = np.array([[i, (i + s) % D] for i in range(D) for s in (1, 2, 3)], dtype=np.int32)

    out_cpp = pairwise_hodge_shifts(C, L, k, phi, pairs, use_native=True)
    out_np = pairwise_hodge_shifts(C, L, k, phi, pairs, use_native=False)
    for key in ("deltas", "curvs", "pi0", "asym"):
        assert np.allclose(out_cpp[key], out_np[key], rtol=1e-8, atol=1e-8), f"mismatch in {key}"

    # Astra P0 #1: bit-exact antisymmetry on a 50:50 split tie + tiny L=1e-310 + Poisson phi=0 branch
    C_tie = np.full((2, 100), 40.0, dtype=np.float64)
    C_tie[1, :50] = 160.0
    L_tie = np.array([1.0, 1.0], dtype=np.float64)
    k_tie = np.array([1.0, 1.0], dtype=np.float64)
    phi_zero = np.zeros((2, 100), dtype=np.float64)
    fwd = pairwise_hodge_shifts(C_tie, L_tie, k_tie, phi_zero, np.array([[0, 1]], dtype=np.int32), use_native=True)
    rev = pairwise_hodge_shifts(C_tie, L_tie, k_tie, phi_zero, np.array([[1, 0]], dtype=np.int32), use_native=True)
    assert fwd["deltas"][0] == -rev["deltas"][0]
    assert fwd["asym"][0] == -rev["asym"][0]
    assert abs(fwd["curvs"][0] - rev["curvs"][0]) < 1e-14

    # Tiny L = 1e-310 must stay finite (zero overflow/NaN)
    L_tiny = np.array([1e-310, 2e-310], dtype=np.float64)
    out_tiny = pairwise_hodge_shifts(C_tie, L_tiny, k_tie, phi_zero, np.array([[0, 1]], dtype=np.int32), use_native=True)
    assert np.all(np.isfinite(out_tiny["deltas"]))
    assert np.all(np.isfinite(out_tiny["curvs"]))


def test_accumulate_csr_strata_parity_streaming_and_bounds_guard() -> None:
    rng = np.random.default_rng(202)
    N, K, D, G = 400, 6, 8, 90
    Y = rng.poisson(0.6, size=(N, G)).astype(np.float64)
    csr = _dense_to_simple_csr(Y)
    donor_idx = rng.integers(0, D, size=N, dtype=np.int32)
    stratum_idx = rng.integers(0, K, size=N, dtype=np.int32)
    ell = np.maximum(Y.sum(axis=1), 1.0)

    out_cpp = accumulate_csr_strata(
        csr.data, csr.indices, csr.indptr, donor_idx, stratum_idx, ell, K, D, G, use_native=True
    )
    out_np = accumulate_csr_strata(
        csr.data, csr.indices, csr.indptr, donor_idx, stratum_idx, ell, K, D, G, use_native=False
    )
    for key in ("C", "Q", "CYe", "L", "S2", "T3", "count"):
        assert np.allclose(out_cpp[key], out_np[key], rtol=1e-12, atol=1e-12), f"mismatch in {key}"

    # Incremental chunk streaming (reset_outputs=False) matches single pass identically
    state = None
    for s0 in range(0, N, 137):
        s1 = min(s0 + 137, N)
        p0, p1 = int(csr.indptr[s0]), int(csr.indptr[s1])
        sub_data = csr.data[p0:p1]
        sub_idx = csr.indices[p0:p1]
        sub_ip = csr.indptr[s0 : s1 + 1] - p0
        state = accumulate_csr_strata(
            sub_data, sub_idx, sub_ip,
            donor_idx[s0:s1], stratum_idx[s0:s1], ell[s0:s1],
            K, D, G,
            reset_outputs=(state is None),
            out_state=state,
            use_native=True,
        )
    assert state is not None
    for key in ("C", "Q", "CYe", "L", "S2", "T3", "count"):
        assert np.allclose(state[key], out_cpp[key], rtol=1e-13, atol=1e-13)

    # Out-of-bounds indptr must raise ValueError WITHOUT mutating out_state
    snap_C = state["C"].copy()
    bad_ip = csr.indptr.copy()
    bad_ip[-1] = csr.data.size + 5
    with pytest.raises(ValueError):
        accumulate_csr_strata(
            csr.data, csr.indices, bad_ip, donor_idx, stratum_idx, ell, K, D, G,
            reset_outputs=True, out_state=state, use_native=True,
        )
    assert np.array_equal(state["C"], snap_C)


def test_paired_schur_cr2_parity_exact_dense_trG2_and_p0_guards() -> None:
    rng = np.random.default_rng(303)
    D, G = 12, 80
    Cn = rng.poisson(30.0, size=(D, G)).astype(np.float64)
    Cp = rng.poisson(30.0, size=(D, G)).astype(np.float64)
    # Edge cases in last 3 genes:
    # -3: all-zero; -2: one pole completely zero; -1: single donor active
    Cn[:, -3] = 0.0; Cp[:, -3] = 0.0
    Cn[:, -2] = 0.0
    Cn[:, -1] = 0.0; Cp[:, -1] = 0.0; Cn[0, -1] = 15.0; Cp[0, -1] = 20.0

    Ln = np.maximum(Cn.sum(axis=1), 100.0)
    Lp_skew = Ln * 4.0  # verify all-zero with Ln != Lp is still rejected!
    kn = np.ones(D, dtype=np.float64)
    kp = np.ones(D, dtype=np.float64)
    phin = np.full((D, G), 0.1, dtype=np.float64)
    phip = np.full((D, G), 0.1, dtype=np.float64)
    X = np.column_stack([np.ones(D), np.array([0.0] * 6 + [1.0] * 6), rng.normal(0, 1, D)])
    c_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    r_cpp = paired_schur_cr2(Cn, Cp, Ln, Lp_skew, kn, kp, phin, phip, X, c_vec, use_native=True)
    r_np = paired_schur_cr2(Cn, Cp, Ln, Lp_skew, kn, kp, phin, phip, X, c_vec, use_native=False)

    assert np.array_equal(r_cpp["testable"], r_np["testable"])
    assert np.all(r_cpp["testable"][-3:] == False)
    assert np.all(np.isnan(r_cpp["v_cr2"][-3:]))
    assert np.all(np.isnan(r_cpp["df_bm"][-3:]))

    # Genuine leverage-one donor (h_d = 1.0): singleton donor indicator AND 1-treated-donor present (L=0 on others)
    X_lev1 = np.column_stack([np.ones(D), np.eye(D)[:, 0]])
    r_lev1 = paired_schur_cr2(Cn[:, :8], Cp[:, :8], Ln, Lp_skew, kn, kp, phin[:, :8], phip[:, :8], X_lev1, np.array([0.0, 1.0]))
    assert np.all(~r_lev1["testable"])
    Ln_1t = Ln.copy(); Lp_1t = Lp_skew.copy(); Ln_1t[7:] = 0.0; Lp_1t[7:] = 0.0
    Cn_1t = Cn[:, :8].copy(); Cp_1t = Cp[:, :8].copy(); Cn_1t[7:] = 0.0; Cp_1t[7:] = 0.0
    r_1t = paired_schur_cr2(
        Cn_1t, Cp_1t, Ln_1t, Lp_1t, kn, kp, phin[:, :8], phip[:, :8],
        np.column_stack([np.ones(D), np.array([0.0] * 6 + [1.0] * 6)]), np.array([0.0, 1.0]),
    )
    assert np.all(~r_1t["testable"])

    ok = r_cpp["testable"]
    assert int(ok.sum()) >= G - 5
    for key in ("beta", "est", "v_model", "v_cr2", "df_bm"):
        a = r_cpp[key][..., ok] if r_cpp[key].ndim == 2 else r_cpp[key][ok]
        b = r_np[key][..., ok] if r_np[key].ndim == 2 else r_np[key][ok]
        assert np.allclose(a, b, rtol=1e-8, atol=1e-8), f"mismatch in {key}"

    # Verify O(D p^2 + p^3) Block-Schur Bell-McCaffrey df_bm against explicit dense W^{1/2}(I - H)W^{-1/2} matrix!
    wpair = r_cpp["w_pair"]
    for g in range(5):
        if not ok[g]:
            continue
        w = wpair[:, g]
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        Sinv = np.linalg.inv(Xw.T @ Xw)
        H = Xw @ Sinv @ Xw.T
        h = np.diag(H)
        a_d = (X @ (Sinv @ c_vec)) * sw
        # Exact dense Bell-McCaffrey G_mat = (I - H) diag(a_d / sqrt(1 - h_d))
        scale_bm = a_d / np.sqrt(1.0 - h)
        M_bm = np.eye(D) - H
        G_mat = M_bm * scale_bm[None, :]
        # G^T G has eigenvalues of G_mat G_mat^T; tr(G_mat^T G_mat) and tr((G_mat^T G_mat)^2)
        A = G_mat.T @ G_mat
        tr1 = float(np.trace(A))
        tr2 = float(np.sum(A * A))
        df_dense = (tr1 * tr1) / tr2
        assert abs(r_cpp["df_bm"][g] - df_dense) < 1e-11, f"dense BM mismatch g={g}: {r_cpp['df_bm'][g]} vs {df_dense}"

    # Contrast scaling invariance (1e-9 .. 1e+9) for df_bm
    r_small = paired_schur_cr2(Cn, Cp, Ln, Lp_skew, kn, kp, phin, phip, X, c_vec * 1e-9, use_native=True)
    r_large = paired_schur_cr2(Cn, Cp, Ln, Lp_skew, kn, kp, phin, phip, X, c_vec * 1e9, use_native=True)
    assert np.allclose(r_cpp["df_bm"][ok], r_small["df_bm"][ok], rtol=1e-10, atol=1e-10)
    assert np.allclose(r_cpp["df_bm"][ok], r_large["df_bm"][ok], rtol=1e-10, atol=1e-10)

    # Nonzero c_huber must raise (never silently run uncentred clipping)
    with pytest.raises((ValueError, RuntimeError)):
        paired_schur_cr2(Cn, Cp, Ln, Lp_skew, kn, kp, phin, phip, X, c_vec, c_huber=1.345, use_native=True)

    # Rank-deficient X must fail cleanly (raise or mark untestable)
    X_bad = np.column_stack([np.ones(D), np.ones(D)])
    try:
        r_bad = paired_schur_cr2(Cn[:, :5], Cp[:, :5], Ln, Lp_skew, kn, kp, phin[:, :5], phip[:, :5], X_bad, np.array([0.0, 1.0]))
        assert np.all(~r_bad["testable"])
    except ValueError:
        pass


def test_asymmetric_ash_parity_extreme_tails_and_no_truncation() -> None:
    # Astra P0 #4: b=40, s=1, w=1 -> exact mean=20.0, sd=sqrt(0.5)=0.707107, lfsr < 1e-100
    bv = np.array([40.0, -40.0, 0.0, 2.5, -1.5], dtype=np.float64)
    se = np.ones_like(bv)
    w_grid = np.array([1.0], dtype=np.float64)
    m_c, s_c, l_c = asymmetric_ash_em(bv, se, w_grid, use_native=True)
    m_n, s_n, l_n = asymmetric_ash_em(bv, se, w_grid, use_native=False)
    assert np.allclose(m_c, m_n, rtol=1e-10, atol=1e-10)
    assert np.allclose(s_c, s_n, rtol=1e-10, atol=1e-10)
    assert np.allclose(l_c, l_n, rtol=1e-10, atol=1e-10)
    assert abs(m_c[0] - 20.0) < 1e-4
    assert abs(s_c[0] - np.sqrt(0.5)) < 1e-4
    assert l_c[0] < 1e-100
    assert abs(m_c[1] + 20.0) < 1e-4
    assert l_c[1] < 1e-100

    # Tiny se[0]=2e-4 must not truncate beta=6.0
    bv2 = np.zeros(1000, dtype=np.float64)
    se2 = np.full(1000, 0.25, dtype=np.float64)
    df2 = np.full(1000, 50.0, dtype=np.float64)
    se2[0] = 2e-4
    bv2[1:31] = 6.0
    sh_cpp = asymmetric_ash_shrink(bv2, se2, df2, use_native=True)
    sh_np = asymmetric_ash_shrink(bv2, se2, df2, use_native=False)
    for k in ("lfc_shrunk_log2", "post_sd_log2", "lfsr"):
        assert np.allclose(sh_cpp[k], sh_np[k], rtol=1e-8, atol=1e-8)
    assert float(np.mean(sh_cpp["lfc_shrunk_log2"][1:31])) > 5.5

    # Extreme Student-t tail |t| = 250 at df = 500: zero underflow (unlike SciPy t.logsf -> -inf!)
    # Exact log_p ~ -1212.4 => z_eq ~ 49.17 => se_eff = 5.0 / 49.17 ~ 0.1017
    bv3 = np.zeros(200, dtype=np.float64)
    se3 = np.full(200, 0.02, dtype=np.float64)
    df3 = np.full(200, 500.0, dtype=np.float64)
    bv3[:5] = 5.0
    sh3 = asymmetric_ash_shrink(bv3, se3, df3, use_native=True)
    assert np.all(np.isfinite(sh3["lfc_shrunk_log2"]))
    assert np.all(sh3["lfc_shrunk_log2"][:5] > 4.95)
    assert np.all((sh3["post_sd_log2"][:5] > 0.05) & (sh3["post_sd_log2"][:5] < 0.15))
    assert np.all(sh3["lfsr"][:5] < 1e-100)


def test_run_manifold_de_native_vs_numpy_exact_parity() -> None:
    rng = np.random.default_rng(404)
    D, n_per, G = 8, 120, 120
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    donors = [f"D{d}" for d in d_idx]
    cond_d = np.array([0.0] * 4 + [1.0] * 4)
    X = np.column_stack([np.ones(D), cond_d])
    c_vec = np.array([0.0, 1.0])
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([2.0 * t_val, t_val ** 2, rng.normal(0, 0.15, (N, 3))])
    base = rng.normal(-5.8, 0.9, size=G)
    lr = base[None, :] + rng.normal(0, 0.12, (D, G))[d_idx]
    lr[:, :15] += np.outer(cond_d[d_idx] * t_val, np.full(15, 1.5 * np.log(2.0)))
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y = _dense_to_simple_csr(rng.poisson(1800.0 * rates).astype(np.float64))

    r_cpp = run_manifold_de(Y, X, c_vec, donors, embedding=Z, use_native=True)
    r_np = run_manifold_de(Y, X, c_vec, donors, embedding=Z, use_native=False)
    for key in ("lfc_log2", "lfc_shrunk_log2", "p_global", "p_smooth", "p_rare", "p_omni", "q_omni", "lfsr"):
        assert np.allclose(r_cpp[key], r_np[key], rtol=1e-8, atol=1e-8), f"native vs numpy mismatch in {key}"


# ---------------------------------------------------------------------------
# 3. Exact Mathematical Invariances & Bulk Degenerate Limit Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("D_test", [8, 40])
def test_sample_and_gene_permutation_invariance(D_test: int) -> None:
    """Exact donor & gene permutation invariance both below (D=8) and above (D=40) the Fibonacci expander."""
    Y, X, c_vec, donors, genes = _make_bulk_data(seed=50 + D_test, D=D_test, G=160)
    r1 = run_manifold_de(Y, X, c_vec, donors, basis=None, gene_ids=genes, use_native=True)

    rng = np.random.default_rng(99 + D_test)
    p_d = rng.permutation(D_test)
    p_g = rng.permutation(len(genes))
    inv_g = np.argsort(p_g)
    r2 = run_manifold_de(
        Y[p_d][:, p_g],
        X[p_d],
        c_vec,
        [donors[i] for i in p_d],
        basis=None,
        gene_ids=[genes[i] for i in p_g],
        use_native=True,
    )
    assert np.max(np.abs(r1["lfc_log2"] - r2["lfc_log2"][inv_g])) < 1e-8
    assert np.max(np.abs(r1["p_omni"] - r2["p_omni"][inv_g])) < 1e-8
    assert np.max(np.abs(r1["lfsr"] - r2["lfsr"][inv_g])) < 1e-8


def test_covariate_affine_shift_and_unit_scaling_invariance() -> None:
    """Affine covariate shift (year+2019, cond+100) and unit scaling (1e-6, 1e4) preserve p-values."""
    Y, X, c_vec, donors, genes = _make_bulk_data(seed=321, D=12, G=180)
    r0 = run_manifold_de(Y, X, c_vec, donors, basis=None, gene_ids=genes, use_native=True)

    X_shift = X.copy()
    X_shift[:, 1] += 100.0
    X_shift[:, 3] += 2019.0
    r_shift = run_manifold_de(Y, X_shift, c_vec, donors, basis=None, gene_ids=genes, use_native=True)
    assert np.max(np.abs(r0["p_omni"] - r_shift["p_omni"])) < 1e-8
    assert np.max(np.abs(r0["lfc_log2"] - r_shift["lfc_log2"])) < 1e-8

    c_age = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    r_age0 = run_manifold_de(Y, X, c_age, donors, basis=None, gene_ids=genes, use_native=True)
    for scale in (1e-6, 1e4):
        X_sc = X.copy()
        X_sc[:, 3] *= scale
        r_sc = run_manifold_de(Y, X_sc, c_age, donors, basis=None, gene_ids=genes, use_native=True)
        assert np.max(np.abs(r_age0["p_omni"] - r_sc["p_omni"])) < 1e-7
        assert np.max(np.abs(r_age0["stat"] - r_sc["stat"])) < 1e-6


def test_cell_permutation_embedding_rotation_shift_and_sparse_dense_invariance() -> None:
    rng = np.random.default_rng(777)
    D, n_per, G = 8, 250, 150
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    donors = np.array([f"D{d}" for d in d_idx])
    cond_d = np.array([0.0] * 4 + [1.0] * 4)
    X_cell = np.column_stack([np.ones(N), cond_d[d_idx]])
    c_vec = np.array([0.0, 1.0])
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([2.0 * t_val, t_val ** 2, rng.normal(0, 0.15, (N, 4))])
    Y_dense = rng.poisson(2.5, size=(N, G)).astype(np.float64)
    Y_csr = _dense_to_simple_csr(Y_dense)

    # 1. Exact orthogonal rotation + affine shift invariance of embedding Z
    Q_rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    shift = rng.normal(10.0, 5.0, size=(1, 6))
    # Without Hodge HSM rounding ties, full manifold is rotation/shift invariant to < 1e-10
    r_nh1 = run_manifold_de(Y_csr, X_cell, c_vec, donors, embedding=Z, use_hodge=False, use_native=True)
    r_nh2 = run_manifold_de(Y_csr, X_cell, c_vec, donors, embedding=Z @ Q_rot + shift, use_hodge=False, use_native=True)
    assert np.max(np.abs(r_nh1["p_omni"] - r_nh2["p_omni"])) < 1e-10
    assert np.max(np.abs(r_nh1["p_smooth"] - r_nh2["p_smooth"])) < 1e-10

    # With full Safe Hodge enabled: strata, lfc, p_global, p_rare stay < 1e-10 (0 BH call flips)
    r_orig = run_manifold_de(Y_csr, X_cell, c_vec, donors, embedding=Z, use_native=True)
    r_rot = run_manifold_de(Y_csr, X_cell, c_vec, donors, embedding=Z @ Q_rot + shift, use_native=True)
    assert np.array_equal(r_orig["strata"], r_rot["strata"])
    assert np.max(np.abs(r_orig["lfc_log2"] - r_rot["lfc_log2"])) < 1e-10
    assert np.max(np.abs(r_orig["p_global"] - r_rot["p_global"])) < 1e-10
    assert np.max(np.abs(r_orig["p_rare"] - r_rot["p_rare"])) < 1e-10
    assert np.max(np.abs(r_orig["p_omni"] - r_rot["p_omni"])) < 1e-3
    assert np.array_equal(r_orig["q_omni"] < 0.05, r_rot["q_omni"] < 0.05)

    # 2. Cell-order permutation invariance (exact < 1e-10 without Hodge HSM tie-breaks;
    #    with Safe Hodge: lfc, p_global, p_rare < 1e-10, p_omni < 1e-3, 0 BH call flips across BLAS backends)
    perm = rng.permutation(N)
    Y_perm = _dense_to_simple_csr(Y_dense[perm])
    r_nh_perm = run_manifold_de(
        Y_perm, X_cell[perm], c_vec, donors[perm], embedding=Z[perm], use_hodge=False, use_native=True
    )
    assert np.max(np.abs(r_nh1["p_omni"] - r_nh_perm["p_omni"])) < 1e-10
    assert np.max(np.abs(r_nh1["p_smooth"] - r_nh_perm["p_smooth"])) < 1e-10

    r_perm = run_manifold_de(Y_perm, X_cell[perm], c_vec, donors[perm], embedding=Z[perm], use_native=True)
    assert np.max(np.abs(r_orig["lfc_log2"] - r_perm["lfc_log2"])) < 1e-10
    assert np.max(np.abs(r_orig["p_global"] - r_perm["p_global"])) < 1e-10
    assert np.max(np.abs(r_orig["p_rare"] - r_perm["p_rare"])) < 1e-10
    assert np.max(np.abs(r_orig["p_omni"] - r_perm["p_omni"])) < 1e-3
    assert np.array_equal(r_orig["q_omni"] < 0.05, r_perm["q_omni"] < 0.05)

    # 3. Sparse CSR vs dense within_donor_pca invariance
    r_sp_nh = run_manifold_de(Y_csr, X_cell, c_vec, donors, basis="within_donor_pca", use_hodge=False, use_native=True)
    r_dn_nh = run_manifold_de(Y_dense, X_cell, c_vec, donors, basis="within_donor_pca", use_hodge=False, use_native=True)
    assert np.max(np.abs(r_sp_nh["p_omni"] - r_dn_nh["p_omni"])) < 1e-10
    r_sp = run_manifold_de(Y_csr, X_cell, c_vec, donors, basis="within_donor_pca", use_native=True)
    r_dn = run_manifold_de(Y_dense, X_cell, c_vec, donors, basis="within_donor_pca", use_native=True)
    assert np.max(np.abs(r_sp["lfc_log2"] - r_dn["lfc_log2"])) < 1e-10
    assert np.max(np.abs(r_sp["p_global"] - r_dn["p_global"])) < 1e-10
    assert np.max(np.abs(r_sp["p_omni"] - r_dn["p_omni"])) < 1e-3
    assert np.array_equal(r_sp["q_omni"] < 0.05, r_dn["q_omni"] < 0.05)


def test_bulk_degenerate_limit_identity() -> None:
    """N=D (1 cell/donor) produces identical results under basis='within_donor_pca' and basis=None."""
    Y, X, c_vec, donors, genes = _make_bulk_data(seed=11, D=10, G=200)
    r_none = run_manifold_de(Y, X, c_vec, donors, basis=None, gene_ids=genes, use_native=True)
    r_auto = run_manifold_de(Y, X, c_vec, donors, basis="within_donor_pca", gene_ids=genes, use_native=True)
    assert r_none["diagnostics"]["mode"] == "bulk_unified"
    assert r_auto["diagnostics"]["mode"] == "bulk_unified"
    for key in ("lfc_log2", "lfc_shrunk_log2", "p_global", "p_omni", "q_omni", "lfsr"):
        assert np.max(np.abs(r_none[key] - r_auto[key])) < 1e-11


# ---------------------------------------------------------------------------
# 4. Safe Modal-Ambiguity Guard: 30% Recovery & 40%/45%/50% Fail-Safe Non-Inversion
# ---------------------------------------------------------------------------


def test_safe_modal_ambiguity_guard_30_40_45_50pct_storms() -> None:
    """30% recovers >95% cleanly; 40%/45%/50% asymmetric fire modal_ambiguous + elevate gamma_scale with 0 inversions."""
    # 30% asymmetric 4x storm: clean recovery, no false modal-ambiguity (both run_de and run_manifold_de)
    for seed in (530, 531):
        Y, X, c_vec, donors, n_de = _make_storm_counts(0.30, seed)
        r_mf = run_manifold_de(Y, X, c_vec, donors, basis=None, use_native=True)
        assert r_mf["diagnostics"]["modal_ambiguous"] is False
        assert float(np.mean(r_mf["p_omni"][n_de:] < 0.05)) < 0.08
        assert float(np.mean(r_mf["q_omni"][:n_de] < 0.05)) > 0.95
        assert abs(float(np.median(r_mf["lfc_log2"][n_de:]))) < 0.10

        r_de = qm.run_de(Y.T, X, c_vec, norm_method="hodge", gamma_scale=0.0, shrinkage="ash")
        assert r_de["hodge_gauge"]["stage_b"]["modal_ambiguous"] is False
        assert float(np.mean(r_de["p_scale"][n_de:] < 0.05)) < 0.08
        assert float(np.mean(r_de["q_scale"][:n_de] < 0.05)) > 0.95

    # 40%, 45%, 50% asymmetric 4x storms: Safe Modal-Ambiguity Guard fires & prevents genome inversion!
    for frac in (0.40, 0.45, 0.50):
        Y, X, c_vec, donors, n_de = _make_storm_counts(frac, seed=530)
        r_de = qm.run_de(Y.T, X, c_vec, norm_method="hodge", gamma_scale=0.0, shrinkage="ash")
        sb = r_de["hodge_gauge"]["stage_b"]
        assert sb["modal_ambiguous"] is True, f"{int(frac*100)}% missed modal_ambiguous"
        assert r_de["hodge_gauge"]["gamma_scale_effective"] > 0.30
        assert float(np.mean(r_de["p_scale"][n_de:] < 0.05)) < 0.08
        assert int(np.sum(r_de["q_scale"][n_de:] < 0.05)) == 0

        r_mf = run_manifold_de(Y, X, c_vec, donors, basis=None, use_native=True)
        assert r_mf["diagnostics"]["modal_ambiguous"] is True
        assert r_mf["diagnostics"]["recommended_gamma_scale"] > 0.30
        assert float(np.mean(r_mf["p_omni"][n_de:] < 0.05)) < 0.01
        assert int(np.sum(r_mf["q_omni"][n_de:] < 0.05)) == 0
        if frac == 0.40:
            # P0 #6 withhold-shift contract: retains Stage A's anchor instead of inverting to ~-2.0!
            assert float(np.median(r_mf["lfc_log2"][n_de:])) > -1.35

    # 50% symmetric 4x storm (25% up + 25% down): must NOT raise a false modal-ambiguity alarm!
    rng = np.random.default_rng(540)
    D, G = 16, 2000
    mu = np.full((D, G), 50.0, dtype=np.float64)
    mu[D // 2 :, :500] *= 4.0
    mu[D // 2 :, 500:1000] /= 4.0
    mu = mu / mu.sum(axis=1, keepdims=True) * 1e5
    Y_sym = rng.poisson(rng.gamma(4.0, mu / 4.0)).astype(np.float64)
    X = np.column_stack([np.ones(D), np.array([0.0] * 8 + [1.0] * 8)])
    r_sym = qm.run_de(Y_sym.T, X, np.array([0.0, 1.0]), norm_method="hodge", gamma_scale=0.0, shrinkage="ash")
    assert r_sym["hodge_gauge"]["stage_b"]["modal_ambiguous"] is False
    assert float(np.mean(r_sym["p_scale"][1000:] < 0.05)) < 0.08


# ---------------------------------------------------------------------------
# 5. Adversarial Single-Cell Manifold, Outlier Burst & Clinical Biopsy Guard
# ---------------------------------------------------------------------------


def test_opposing_gradient_and_rare_1pct_niche_recovery_with_isoclines() -> None:
    """Recovers globally canceling opposing gradients and rare 1% niche genes while holding null calibrated."""
    rng = np.random.default_rng(2026)
    D, n_per, G = 8, 600, 400
    N = D * n_per
    donor_idx = np.repeat(np.arange(D), n_per)
    cond_d = np.array([0.0] * 4 + [1.0] * 4)
    cond_c = cond_d[donor_idx]

    # Exact 1% rare niche (48 of 4,800 cells, 6 per donor)
    niche = np.zeros(N, dtype=bool)
    for d in range(D):
        niche[d * n_per : d * n_per + 6] = True

    t_val = rng.uniform(-1.0, 1.0, size=N)
    t_val[niche] = 0.0
    Z = np.zeros((N, 6), dtype=np.float64)
    Z[~niche, 0] = 2.0 * t_val[~niche]
    Z[~niche, 1] = t_val[~niche] ** 2
    Z[niche, 0] = rng.normal(0.0, 0.10, size=int(niche.sum()))
    Z[niche, 1] = 3.2 + rng.normal(0.0, 0.10, size=int(niche.sum()))
    Z[:, 2:] = rng.normal(0.0, 0.15, size=(N, 4))

    base = rng.normal(-5.8, 0.8, size=G)
    lr = base[None, :] + rng.normal(0.0, 0.14, size=(D, G))[donor_idx]
    lr[:, :25] += np.outer(cond_c * t_val, np.full(25, 1.4 * np.log(2.0)))
    lr[:, 25:50] += np.outer(cond_c * niche.astype(float), np.full(25, 2.5 * np.log(2.0)))
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y = _dense_to_simple_csr(rng.poisson(2200.0 * rates).astype(np.float64))

    X = np.column_stack([np.ones(D), cond_d])
    res = run_manifold_de(Y, X, np.array([0.0, 1.0]), [f"D{d}" for d in donor_idx], embedding=Z, use_native=True)

    grad_rec = float(np.mean(res["q_omni"][:25] < 0.05))
    niche_rec = float(np.mean(res["q_omni"][25:50] < 0.05))
    null_fpr = float(np.mean(res["p_omni"][50:] < 0.05))
    null_bh = int(np.sum(res["q_omni"][50:] < 0.05))
    assert grad_rec >= 0.80, f"grad_rec={grad_rec:.3f}"
    assert niche_rec >= 0.80, f"niche_rec={niche_rec:.3f}"
    assert null_fpr <= 0.08, f"null_fpr={null_fpr:.3f}"
    assert null_bh <= 5, f"null_bh={null_bh}"

    iso = res["cell_isoclines"]([0, 1, 25], shrunk=True)
    assert iso.shape == (N, 3) and np.all(np.isfinite(iso))
    r_corr = float(np.corrcoef(iso[~niche, 0], t_val[~niche])[0, 1])
    assert r_corr > 0.65, f"isocline correlation with trajectory too low: {r_corr:.3f}"


def test_pure_da_curved_trajectory_calibration() -> None:
    """Pure DA along a curved trajectory (zero DE) stays calibrated under direct standardization + debiasing."""
    rng = np.random.default_rng(3031)
    D, n_per, G = 12, 350, 400
    N = D * n_per
    donor_idx = np.repeat(np.arange(D), n_per)
    cond_d = np.array([0.0] * 6 + [1.0] * 6)
    cond_c = cond_d[donor_idx]

    t_val = np.empty(N, dtype=np.float64)
    m0 = cond_c == 0.0
    t_val[m0] = 2.0 * rng.beta(2.0, 4.0, size=int(m0.sum())) - 1.0
    t_val[~m0] = 2.0 * rng.beta(4.0, 2.0, size=int((~m0).sum())) - 1.0
    Z = np.column_stack([2.0 * t_val, 1.5 * (t_val ** 2), rng.normal(0.0, 0.15, size=(N, 4))])

    base = rng.normal(-5.8, 0.9, size=G)
    lr = base[None, :] + rng.normal(0.0, 0.15, size=(D, G))[donor_idx]
    slopes = rng.choice([-1.0, 1.0], size=120) * rng.uniform(1.0, 1.6, size=120) * np.log(2.0)
    lr[:, :120] += np.outer(t_val, slopes)
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y = _dense_to_simple_csr(rng.poisson(2000.0 * rates).astype(np.float64))

    X = np.column_stack([np.ones(D), cond_d])
    donors = [f"D{d:02d}" for d in donor_idx]
    res_pb = run_manifold_de(Y, X, np.array([0.0, 1.0]), donors, basis=None, use_native=True)
    res_mf = run_manifold_de(Y, X, np.array([0.0, 1.0]), donors, embedding=Z, use_native=True)

    pb_grad_bh = int(np.sum(res_pb["q_omni"][:120] < 0.05))
    mf_grad_fpr = float(np.mean(res_mf["p_omni"][:120] < 0.05))
    mf_grad_bh = int(np.sum(res_mf["q_omni"][:120] < 0.05))
    assert pb_grad_bh >= 60, f"Pure-DA fixture should confound global PB strongly (got {pb_grad_bh})"
    assert mf_grad_fpr < 0.12, f"mf_grad_fpr={mf_grad_fpr:.3f}"
    assert mf_grad_bh <= 5, f"mf_grad_bh={mf_grad_bh}"


def test_rogue_donor_20x_outlier_burst_and_sparse_biopsy_stratum_guard() -> None:
    """Huberized NB + CR2 neutralizes 20x rogue-donor bursts and sparse clinical-biopsy islands."""
    rng = np.random.default_rng(202)
    D, G = 20, 1000
    cond = np.array([0.0] * 10 + [1.0] * 10)
    base = np.exp(rng.normal(-6.5, 1.2, size=G))
    lr = np.log(base)[None, :] + rng.normal(0.0, 0.20, size=(D, G))
    for g in range(100):
        lr[rng.choice(D, size=1), g] += np.log(20.0)
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y = rng.poisson(rng.uniform(3e5, 8e5, size=D)[:, None] * rates).astype(np.float64)
    X = np.column_stack([np.ones(D), cond])
    r = run_manifold_de(Y, X, np.array([0.0, 1.0]), [f"S{i:02d}" for i in range(D)], basis=None, use_native=True)
    assert float(np.mean(r["p_omni"][:100] < 0.05)) <= 0.10
    assert int(np.sum(r["q_omni"] < 0.05)) == 0

    # Sparse clinical-biopsy stratum guard: 3-donor island (n_pres=3 < max(p+2, 4)) AND 1v5 low-df island
    D2, G2 = 12, 80
    Y_main = rng.poisson(100.0, size=(D2 * 20, G2)).astype(np.float64)
    Y_island = rng.poisson(100.0, size=(3 * 20, G2)).astype(np.float64)
    Y_island[20:, :20] *= 10.0  # 1 ctrl vs 2 trt rogue island
    Y_all = np.vstack([Y_main, Y_island])
    d_all = np.concatenate([np.repeat(np.arange(D2), 20), np.repeat([0, 6, 7], 20)])
    s_all = np.array(["main"] * (D2 * 20) + ["island"] * (3 * 20))
    X2 = np.column_stack([np.ones(D2), np.array([0.0] * 6 + [1.0] * 6)])
    r_sp = run_manifold_de(
        Y_all, X2, np.array([0.0, 1.0]), [f"D{d:02d}" for d in d_all], strata_ids=s_all, min_stratum_df=1.5
    )
    assert r_sp["diagnostics"]["n_strata_identifiable"] == 1
    assert np.all(r_sp["p_rare"] == 1.0)
    assert int(np.sum(r_sp["q_omni"] < 0.05)) == 0

    # Also test 1v5 rogue island (n_pres=6 >= 4, but df_bm < min_stratum_df=1.5 -> masked to p=1.0!)
    # Note: sorted unique strata names are ["island_1v5", "main"] so island_1v5 is index 0!
    Y_1v5 = rng.poisson(100.0, size=(6 * 20, G2)).astype(np.float64)
    Y_1v5[20:, :20] *= 10.0  # 1 ctrl (donor 0) vs 5 trt (donors 6..10)
    Y_all2 = np.vstack([Y_main, Y_1v5])
    d_all2 = np.concatenate([np.repeat(np.arange(D2), 20), np.repeat([0, 6, 7, 8, 9, 10], 20)])
    s_all2 = np.array(["main"] * (D2 * 20) + ["island_1v5"] * (6 * 20))
    r_1v5 = run_manifold_de(
        Y_all2, X2, np.array([0.0, 1.0]), [f"D{d:02d}" for d in d_all2], strata_ids=s_all2, min_stratum_df=1.5
    )
    assert np.all(r_1v5["stratum_pval"][0] == 1.0)
    assert int(np.sum(r_1v5["q_omni"] < 0.05)) == 0


# ---------------------------------------------------------------------------
# 6. Streaming On-Disk `.h5ad` Parity & High-Level Adapter Integration
# ---------------------------------------------------------------------------


def test_streaming_h5ad_and_anndata_manifold_adapters_exact_parity(tmp_path: Path) -> None:
    """Verify ``run_streaming_manifold_h5ad``, ``run_streaming_h5ad(mode='manifold')``, and ``run_de_anndata``."""
    pytest.importorskip("h5py")
    rng = np.random.default_rng(808)
    D, n_per, G = 8, 120, 100
    N = D * n_per
    d_idx = np.repeat(np.arange(D), n_per)
    donors = np.array([f"D{d}" for d in d_idx])
    cond_d = np.array([0.0] * 4 + [1.0] * 4)
    cond_c = np.array(["B" if c > 0.5 else "A" for c in cond_d[d_idx]])
    t_val = rng.uniform(-1.0, 1.0, size=N)
    Z = np.column_stack([2.0 * t_val, t_val ** 2, rng.normal(0, 0.15, size=(N, 3))])
    base = rng.normal(-5.6, 0.8, size=G)
    lr = base[None, :] + rng.normal(0.0, 0.12, size=(D, G))[d_idx]
    lr[:, :12] += np.outer(cond_d[d_idx] * t_val, np.full(12, 1.5 * np.log(2.0)))
    rates = np.exp(lr); rates /= rates.sum(axis=1, keepdims=True)
    Y_dense = rng.poisson(1600.0 * rates).astype(np.float32).astype(np.float64)
    Y_csr = _dense_to_simple_csr(Y_dense)
    genes = [f"G{g:03d}" for g in range(G)]

    h5_path = tmp_path / "manifold_stream_test.h5ad"
    _write_h5ad_zero_scipy(
        h5_path, Y_csr, obs={"donor_id": donors, "condition": cond_c}, var_names=genes, obsm={"X_pca": Z}
    )

    X = np.column_stack([np.ones(D), cond_d])
    c_vec = np.array([0.0, 1.0])

    # A. Direct run_streaming_manifold_h5ad vs in-memory (within_donor_pca + obsm:X_pca + cell_mask)
    r_mem_pca = run_manifold_de(Y_csr, X, c_vec, donors, basis="within_donor_pca", gene_ids=genes, chunk_cells=173)
    r_str_pca = run_streaming_manifold_h5ad(
        h5_path, "donor_id", X, c_vec, basis="within_donor_pca", chunk_cells=173
    )
    assert r_str_pca["diagnostics"]["streaming_h5ad"] is True
    for key in ("lfc_log2", "lfc_shrunk_log2", "p_global", "p_smooth", "p_rare", "p_omni", "lfsr"):
        assert np.allclose(r_mem_pca[key], r_str_pca[key], rtol=1e-10, atol=1e-10), f"PCA stream mismatch in {key}"

    r_mem_z = run_manifold_de(Y_csr, X, c_vec, donors, embedding=Z, gene_ids=genes, chunk_cells=173)
    r_str_z = run_streaming_manifold_h5ad(h5_path, "donor_id", X, c_vec, basis="X_pca", chunk_cells=173)
    for key in ("lfc_log2", "p_global", "p_smooth", "p_rare", "p_omni", "lfsr"):
        assert np.allclose(r_mem_z[key], r_str_z[key], rtol=1e-10, atol=1e-10), f"X_pca stream mismatch in {key}"

    mask = np.ones(N, dtype=bool)
    mask[::7] = False
    Y_sub = _dense_to_simple_csr(Y_dense[mask])
    r_mem_m = run_manifold_de(Y_sub, X, c_vec, donors[mask], embedding=Z[mask], gene_ids=genes, chunk_cells=173)
    r_str_m = run_streaming_manifold_h5ad(
        h5_path, "donor_id", X, c_vec, basis="X_pca", cell_mask=mask, chunk_cells=173
    )
    for key in ("lfc_log2", "p_global", "p_smooth", "p_rare", "p_omni", "lfsr"):
        assert np.allclose(r_mem_m[key], r_str_m[key], rtol=1e-10, atol=1e-10), f"cell_mask stream mismatch in {key}"

    # B. High-level run_streaming_h5ad(..., mode="manifold") with and without cell_mask
    r_adapt = qm.run_streaming_h5ad(
        h5_path, "~ condition", ("condition", "B", "A"),
        cluster_col="donor_id", mode="manifold", basis="X_pca", chunk_cells=173,
    )
    assert np.allclose(r_adapt["p_omni"], r_mem_z["p_omni"], rtol=1e-10, atol=1e-10)

    r_adapt_m = qm.run_streaming_h5ad(
        h5_path, "~ condition", ("condition", "B", "A"),
        cluster_col="donor_id", mode="manifold", basis="X_pca", cell_mask=mask, chunk_cells=173,
    )
    assert np.allclose(r_adapt_m["p_omni"], r_mem_m["p_omni"], rtol=1e-10, atol=1e-10)

    # C. High-level run_de_anndata(..., singlecell_mode="manifold") on duck-typed AnnData
    ad_duck = _DuckAnnData(Y_csr, obs={"donor_id": donors, "condition": cond_c}, var_names=genes, obsm={"X_pca": Z})
    r_ad = qm.run_de_anndata(
        ad_duck, "~ condition", contrast=("condition", "B", "A"),
        clusters="donor_id", singlecell_mode="manifold", basis="X_pca", chunk_cells=173,
    )
    assert np.allclose(r_ad["p_omni"], r_mem_z["p_omni"], rtol=1e-10, atol=1e-10)
    assert np.allclose(r_ad["lfc_log2"], r_mem_z["lfc_log2"], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 7. Turn 2 Codex Astra P0 #1-#8 & P1 Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_astra_p0_1_rare_stratum_inherits_modal_ambiguity_guard() -> None:
    """P0 #1: Stacked two-40%-storm strata (seeds 530, 531) must NOT leak inversions via p_rare."""
    Y1, X, c_vec, donors, n_de = _make_storm_counts(0.40, seed=530, D=16, G=2000)
    Y2, _, _, _, _ = _make_storm_counts(0.40, seed=531, D=16, G=2000)
    Y_stack = np.vstack([Y1, Y2])
    d_stack = donors + donors
    s_stack = np.array(["stratum_0"] * 16 + ["stratum_1"] * 16)
    res = run_manifold_de(Y_stack, X, c_vec, d_stack, strata_ids=s_stack, gamma_scale=0.0, use_native=True)
    assert res["diagnostics"]["modal_ambiguous"] is True
    assert int(np.sum(res["p_global"][n_de:] < 0.05)) == 0
    assert int(np.sum(res["p_rare"][n_de:] < 0.05)) == 0
    assert int(np.sum(res["q_omni"][n_de:] < 0.05)) == 0


def test_astra_p0_2_min_stratum_df_gates_raw_donor_bm_df() -> None:
    """P0 #2: min_stratum_df must gate raw unmoderated donor Bell-McCaffrey df_bm (<= D - p), not EB df."""
    rng = np.random.default_rng(702)
    D, G = 8, 100
    Y_s0 = rng.poisson(120.0, size=(D * 10, G)).astype(np.float64)
    Y_s1 = rng.poisson(120.0, size=(D * 10, G)).astype(np.float64)
    Y_all = np.vstack([Y_s0, Y_s1])
    d_all = np.concatenate([np.repeat(np.arange(D), 10), np.repeat(np.arange(D), 10)])
    s_all = np.array(["s0"] * (D * 10) + ["s1"] * (D * 10))
    X = np.column_stack([np.ones(D), np.array([0.0] * 4 + [1.0] * 4)])
    res = run_manifold_de(
        Y_all, X, np.array([0.0, 1.0]), [f"D{d}" for d in d_all],
        strata_ids=s_all, min_stratum_df=7.0, use_native=True,
    )
    assert "stratum_df_bm" in res
    assert float(np.nanmax(res["stratum_df_bm"])) <= 6.0 + 1e-6
    assert np.all(res["p_rare"] == 1.0)


@pytest.mark.parametrize("use_native", [True, False])
def test_astra_p0_3_paired_schur_separation_empty_pairs_max_iter_and_constant_arms(use_native: bool) -> None:
    """P0 #3a/b/c: Exact rejection on arm separation, empty pairs, max_iter=1, and collapsed CR2 meat."""
    D = 8
    X = np.column_stack([np.ones(D), np.array([0.0] * 4 + [1.0] * 4)])
    c_vec = np.array([0.0, 1.0], dtype=np.float64)
    Ln = np.full(D, 1000.0, dtype=np.float64)
    Lp = np.full(D, 1000.0, dtype=np.float64)
    kn = np.ones(D, dtype=np.float64)
    kp = np.ones(D, dtype=np.float64)
    ph = np.full((D, 4), 0.1, dtype=np.float64)

    Cn = np.zeros((D, 4), dtype=np.float64)
    Cp = np.zeros((D, 4), dtype=np.float64)
    # g=0: arm-separated Control=(10,0), Treat=(0,10)
    Cn[:4, 0] = 10.0; Cp[4:, 0] = 10.0
    # g=1: empty treated pairs (only 1 expressed treated donor)
    Cn[:, 1] = np.array([2, 3, 5, 4, 10, 0, 0, 0], dtype=np.float64)
    Cp[:, 1] = np.array([4, 5, 3, 2, 3, 0, 0, 0], dtype=np.float64)
    # g=2: degenerate constant arms (zero within-arm variance -> collapsed CR2 meat)
    Cn[:, 2] = np.array([10, 10, 10, 10, 20, 20, 20, 20], dtype=np.float64)
    Cp[:, 2] = np.array([20, 20, 20, 20, 10, 10, 10, 10], dtype=np.float64)
    # g=3: normal well-behaved noisy gene
    rng = np.random.default_rng(703)
    Cn[:, 3] = rng.poisson(25.0, size=D).astype(np.float64) + 1.0
    Cp[:, 3] = rng.poisson(30.0, size=D).astype(np.float64) + 1.0

    r = paired_schur_cr2(Cn, Cp, Ln, Lp, kn, kp, ph, ph, X, c_vec, use_native=use_native)
    assert r["testable"][0] == False, "Arm-separated gene must be untestable"
    assert r["testable"][1] == False, "Empty-pair single-treated-donor gene must be untestable"
    assert r["testable"][2] == False, "Degenerate constant-arm zero-CR2 gene must be untestable"
    assert r["testable"][3] == True

    # P0 #3c: max_iter=1 partial convergence must be rejected
    r_mi1 = paired_schur_cr2(Cn[:, 3:4], Cp[:, 3:4], Ln, Lp, kn, kp, ph[:, 3:4], ph[:, 3:4], X, c_vec, max_iter=1, use_native=use_native)
    assert r_mi1["testable"][0] == False


def test_astra_p0_4_ash_stephens_s_value_and_p1_small_panel_hodge() -> None:
    """P0 #4: run_de(shrinkage='ash') computes tie-aware cumulative Stephens s_value; P1: G=20 populates hodge_gauge."""
    Y, X, c_vec, _, _ = _make_bulk_data(seed=704, D=10, G=160, n_de=30)
    r = qm.run_de(Y.T, X, c_vec, norm_method="hodge", gamma_scale=0.0, shrinkage="ash")
    assert "lfsr" in r and "s_value" in r
    lfsr = np.asarray(r["lfsr"], dtype=np.float64)
    sval = np.asarray(r["s_value"], dtype=np.float64)
    # Compute exact tie-aware cumulative mean of sorted lfsr
    order = np.argsort(lfsr, kind="mergesort")
    l_sorted = lfsr[order]
    cmean = np.cumsum(l_sorted) / np.arange(1, lfsr.size + 1, dtype=np.float64)
    # Tie-aware: tied lfsr values share the max-rank cumulative mean of their tie block
    s_exact_sorted = cmean.copy()
    i = 0
    while i < l_sorted.size:
        j = i + 1
        while j < l_sorted.size and l_sorted[j] == l_sorted[i]:
            j += 1
        s_exact_sorted[i:j] = cmean[j - 1]
        i = j
    s_exact = np.empty_like(sval)
    s_exact[order] = s_exact_sorted
    assert np.allclose(sval, s_exact, rtol=1e-12, atol=1e-12)
    assert float(np.max(sval - lfsr)) <= 1e-12

    # lfc_threshold > 0 with shrinkage='ash' must raise ValueError
    with pytest.raises(ValueError):
        qm.run_de(Y.T, X, c_vec, norm_method="hodge", shrinkage="ash", lfc_threshold=0.5)

    # P1: Small panel G=20 still populates hodge_gauge & propagates Stage A variance
    r_small = qm.run_de(Y[:, :20].T, X, c_vec, norm_method="hodge", gamma_scale=0.0, shrinkage="ash")
    assert "hodge_gauge" in r_small and r_small["hodge_gauge"] is not None
    assert np.isfinite(r_small["hodge_gauge"]["var_stage_a_nat"])
    assert np.all(np.isfinite(r_small["p_scale"]))


def test_astra_p0_5_ash_no_10x_se_cap_and_p1_1e160_scaling() -> None:
    """P0 #5: t=250, df=1 has exact se_eff ~ 82.84*s (lfsr > 1e-4, NOT 3.96e-136); P1: 1e160/1e-160 finite."""
    bv = np.zeros(200, dtype=np.float64)
    se = np.ones(200, dtype=np.float64)
    df = np.ones(200, dtype=np.float64)
    bv[:10] = 250.0  # t=250, df=1 -> exact z_eq ~ 3.018, se_eff ~ 82.84
    sh = asymmetric_ash_shrink(bv, se, df, use_native=True)
    assert np.all(np.isfinite(sh["lfsr"]))
    assert float(np.min(sh["lfsr"][:10])) > 1e-4, f"10x SE cap leaked: lfsr={sh['lfsr'][0]:.3e}"
    assert float(np.min(sh["post_sd_log2"][:10])) > 20.0

    # P1: extreme scale 1e160 and 1e-160 in asymmetric_ash_em (native & NumPy)
    b0 = np.array([2.0, -1.5, 0.0, 4.0, -0.5], dtype=np.float64)
    s0 = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w0 = np.array([0.5, 1.0, 2.0], dtype=np.float64)
    m_base, sd_base, lf_base = asymmetric_ash_em(b0, s0, w0, use_native=True)
    for sc in (1e160, 1e-160):
        for nat in (True, False):
            m_s, sd_s, lf_s = asymmetric_ash_em(b0 * sc, s0 * sc, w0 * sc, use_native=nat)
            assert np.all(np.isfinite(m_s)) and np.all(np.isfinite(sd_s)) and np.all(np.isfinite(lf_s))
            assert np.allclose(m_s / sc, m_base, rtol=1e-10, atol=1e-10)
            assert np.allclose(sd_s / sc, sd_base, rtol=1e-10, atol=1e-10)
            assert np.allclose(lf_s, lf_base, rtol=1e-10, atol=1e-10)


def test_astra_p0_6_stage_b_heterogeneous_se_withholds_minority_shift() -> None:
    """P0 #6: Heterogeneous-SE 40% storm (600 nulls SE=1.0 + 400 4x DE SE=0.04) withholds directional shift."""
    rng = np.random.default_rng(7)
    beta_c = np.concatenate([
        rng.normal(0.0, 1.0, size=600),
        rng.normal(np.log(4.0), 0.04, size=400),
    ])
    se_c = np.concatenate([np.full(600, 1.0), np.full(400, 0.04)])
    ref = safe_contrast_mode_refinement(beta_c, se_c, geff_ratio=1.0, x1_span=1.0)
    assert ref["modal_ambiguous"] is True
    assert ref["delta_c"] == 0.0
    assert float(ref["recommended_gamma_scale"]) > 0.5


def test_astra_p0_7_direct_standardization_excludes_missing_high_weight_stratum() -> None:
    """P0 #7: On w=(0.6, 0.4), a donor missing stratum 2 must be excluded (L_out==0), not shifted -2.2 log2FC."""
    from quickmaffs.plugins.manifold import _build_standardized_atom

    K, D, G = 2, 8, 10
    w_k = np.array([0.6, 0.4], dtype=np.float64)
    L_kd = np.full((K, D), 1000.0, dtype=np.float64)
    L_kd[1, 7] = 0.0  # Donor 7 missing 40%-weight stratum 1!
    C_kdg = np.empty((K, D, G), dtype=np.float64)
    C_kdg[0] = 0.01 * L_kd[0, :, None]
    C_kdg[1] = 0.10 * L_kd[1, :, None]
    kappa_kd = np.ones((K, D), dtype=np.float64)
    rho_kd = np.zeros((K, D), dtype=np.float64)
    psi_kg = np.zeros((K, G), dtype=np.float64)
    X = np.column_stack([np.ones(D), np.array([0.0] * 4 + [1.0] * 4)])

    atom = _build_standardized_atom(w_k, C_kdg, L_kd, kappa_kd, rho_kd, psi_kg, X)
    assert atom is not None
    C_out, L_out, _, _, _ = atom
    assert L_out[7] == 0.0, f"Incomplete donor 7 should be excluded (got L_out[7]={L_out[7]})"
    rates_ok = C_out[:7, 0] / L_out[:7]
    assert np.allclose(rates_ok, 0.046, rtol=1e-12, atol=1e-12)


def test_astra_p0_8_csr_bounds_readonly_overflow_duplicates_dense_stream_and_donor_mask(tmp_path: Path) -> None:
    """P0 #8a/b: int64 index narrowing, read-only output, INT64_MAX overflow, dup CSR, dense stream, whole-donor mask."""
    # P0 #8a-1: int64 col index 2**32 must raise ValueError (never wrap to 0!)
    data = np.array([5.0], dtype=np.float64)
    indptr = np.array([0, 1], dtype=np.int64)
    d_idx = np.array([0], dtype=np.int64)
    s_idx = np.array([0], dtype=np.int64)
    ell = np.array([5.0], dtype=np.float64)
    for nat in (True, False):
        with pytest.raises(ValueError):
            accumulate_csr_strata(data, np.array([1 << 32], dtype=np.int64), indptr, d_idx, s_idx, ell, 1, 1, 4, use_native=nat)

    # P0 #8a-2: read-only output buffer must raise ValueError
    ro_state = accumulate_csr_strata(data, np.array([0], dtype=np.int32), indptr, d_idx, s_idx, ell, 1, 1, 4, use_native=True)
    ro_state["C"].setflags(write=False)
    for nat in (True, False):
        with pytest.raises(ValueError):
            accumulate_csr_strata(
                data, np.array([0], dtype=np.int32), indptr, d_idx, s_idx, ell, 1, 1, 4,
                reset_outputs=False, out_state=ro_state, use_native=nat,
            )

    # P0 #8a-3: INT64_MAX count overflow must raise OverflowError WITHOUT mutating out_state
    ov_state = accumulate_csr_strata(data, np.array([0], dtype=np.int32), indptr, d_idx, s_idx, ell, 1, 1, 4, use_native=True)
    ov_state["count"][0, 0] = (1 << 63) - 1
    snap_C = ov_state["C"].copy()
    for nat in (True, False):
        with pytest.raises(OverflowError):
            accumulate_csr_strata(
                data, np.array([0], dtype=np.int32), indptr, d_idx, s_idx, ell, 1, 1, 4,
                reset_outputs=False, out_state=ov_state, use_native=nat,
            )
        assert np.array_equal(ov_state["C"], snap_C)

    # P0 #8b-1: Non-adjacent duplicate CSR column indices [0, 1, 0] match dense exactly!
    rng = np.random.default_rng(708)
    D, n_per, G = 8, 40, 20
    N = D * n_per
    donors = np.array([f"D{d}" for d in np.repeat(np.arange(D), n_per)])
    X_d = np.column_stack([np.ones(D), np.array([0.0] * 4 + [1.0] * 4)])
    c_vec = np.array([0.0, 1.0])
    Y_dense = rng.poisson(2.0, size=(N, G)).astype(np.float64)
    # Build CSR where every row splits col 0 across non-adjacent entries [0, 1, 0]
    dup_data: list[float] = []
    dup_idx: list[int] = []
    dup_ip = [0]
    for r_i in range(N):
        v0 = float(Y_dense[r_i, 0])
        v1 = float(Y_dense[r_i, 1])
        if v0 > 0:
            dup_data.append(v0 * 0.4); dup_idx.append(0)
        if v1 > 0:
            dup_data.append(v1); dup_idx.append(1)
        if v0 > 0:
            dup_data.append(v0 * 0.6); dup_idx.append(0)
        for g_i in range(2, G):
            vg = float(Y_dense[r_i, g_i])
            if vg > 0:
                dup_data.append(vg); dup_idx.append(g_i)
        dup_ip.append(len(dup_data))
    csr_dup = _SimpleCSR(
        np.asarray(dup_data, dtype=np.float64),
        np.asarray(dup_idx, dtype=np.int32),
        np.asarray(dup_ip, dtype=np.int64),
        (N, G),
    )
    r_dn = run_manifold_de(Y_dense, X_d, c_vec, donors, basis="within_donor_pca")
    r_dup = run_manifold_de(csr_dup, X_d, c_vec, donors, basis="within_donor_pca")
    assert np.allclose(r_dn["p_omni"], r_dup["p_omni"], rtol=1e-12, atol=1e-12)

    # P0 #8b-2: Custom dense iter_chunks() omitting .is_sparse attribute matches dense exactly!
    class _DenseChunkStream:
        shape = (N, G)
        def iter_chunks(self):
            for s in range(0, N, 64):
                yield Y_dense[s : min(s + 64, N)]

    r_ds = run_manifold_de(_DenseChunkStream(), X_d, c_vec, donors, basis="within_donor_pca")
    assert np.allclose(r_dn["p_omni"], r_ds["p_omni"], rtol=1e-12, atol=1e-12)

    # P0 #8b-3: run_streaming_manifold_h5ad with cell_mask dropping an entire donor (8 -> 7 donors)
    pytest.importorskip("h5py")
    h5_path = tmp_path / "drop_donor.h5ad"
    csr_clean = _dense_to_simple_csr(Y_dense)
    _write_h5ad_zero_scipy(h5_path, csr_clean, obs={"donor_id": donors}, var_names=[f"G{g}" for g in range(G)])
    keep_mask = donors != "D0"  # drops donor D0 completely!
    r_drop = run_streaming_manifold_h5ad(h5_path, "donor_id", X_d, c_vec, basis="within_donor_pca", cell_mask=keep_mask)
    assert r_drop["diagnostics"]["n_donors"] == 7
    assert np.all(np.isfinite(r_drop["p_omni"]))


def test_astra_turn3_local_storm_quasi_sep_and_plugin_csr_index_guard() -> None:
    """Turn 3 Astra sign-off regressions: local-only 40% storm, one-arm quasi-separation, plugin CSR int64(2**32)."""
    # 1. Local-only 40% storm stacked with 10x quiet stratum (global modal_ambiguous=False, local True -> 0 null q_omni)
    Y_storm, X_s, c_vec, donors_s, n_de = _make_storm_counts(0.40, seed=530, D=16, G=2000)
    Y_quiet, _, _, _, _ = _make_storm_counts(0.0, seed=531, D=16, G=2000)
    Y_mix = np.vstack([Y_storm, 10.0 * Y_quiet])
    d_mix = donors_s + donors_s
    s_mix = np.array(["storm"] * 16 + ["quiet"] * 16)
    res_loc = run_manifold_de(Y_mix, X_s, c_vec, d_mix, strata_ids=s_mix, gamma_scale=0.0, use_native=True)
    assert res_loc["diagnostics"]["modal_ambiguous"] is False
    assert int(np.sum(res_loc["q_omni"][n_de:] < 0.05)) == 0

    # 2. One-arm quasi-complete separation in paired_schur_cr2 (both C++20 and NumPy reject)
    D = 8
    X = np.column_stack([np.ones(D), np.array([0.0] * 4 + [1.0] * 4)])
    Cn = np.array([[10, 11, 9, 10, 10, 10, 10, 10]], dtype=np.float64).T
    Cp = np.array([[10, 10, 10, 11, 0, 0, 0, 0]], dtype=np.float64).T
    Ln = np.full(D, 1000.0, dtype=np.float64)
    Lp = np.full(D, 1000.0, dtype=np.float64)
    kn = np.ones(D, dtype=np.float64)
    kp = np.ones(D, dtype=np.float64)
    ph = np.full((D, 1), 0.1, dtype=np.float64)
    for nat in (True, False):
        r_qs = paired_schur_cr2(Cn, Cp, Ln, Lp, kn, kp, ph, ph, X, np.array([0.0, 1.0]), use_native=nat)
        assert r_qs["testable"][0] == False
        assert np.isnan(r_qs["v_cr2"][0]) and np.isnan(r_qs["df_bm"][0])

    # 3. Plugin CSR int64(2**32) index wrapping rejected with ValueError before int32 narrowing
    N_bad, G_bad = 8, 10
    bad_data = np.ones(N_bad, dtype=np.float64)
    bad_indices = np.array([1 << 32] + [0] * (N_bad - 1), dtype=np.int64)
    bad_indptr = np.arange(N_bad + 1, dtype=np.int64)
    with pytest.raises(ValueError):
        _SimpleCSR(data=bad_data, indices=bad_indices, indptr=bad_indptr, shape=(N_bad, G_bad))

    class _RawBadCSR:
        format = "csr"
        data = bad_data
        indices = bad_indices
        indptr = bad_indptr
        shape = (N_bad, G_bad)

    with pytest.raises(ValueError):
        run_manifold_de(
            _RawBadCSR(), X, np.array([0.0, 1.0]), [f"D{i}" for i in range(N_bad)], basis=None
        )


def test_astra_turn4_covariate_sep_masked_h5ad_small_panel_and_stat_parity(tmp_path: Path) -> None:
    """Turn 4 live Codex Astra regressions: covariate-adjusted separation, masked N==D HDF5 alignment, G=40 local storm, stat-vs-p_global parity."""
    from quickmaffs.scale import _pure_student_sf_pos

    # 1. Covariate-adjusted one-arm quasi-complete separation (r=1, r=2, r=3 nullity + unseparated control)
    D = 8
    arm = np.array([0.0] * 4 + [1.0] * 4)
    X_cov = np.column_stack([np.ones(D), arm, np.arange(D, dtype=np.float64)])
    Cn = np.array([[10, 11, 9, 10, 10, 10, 10, 10]], dtype=np.float64).T
    Cp_sep = np.array([[10, 10, 10, 11, 0, 0, 0, 0]], dtype=np.float64).T
    Cp_ok = np.array([[10, 10, 10, 11, 9, 11, 10, 12]], dtype=np.float64).T
    Ln = np.full(D, 1000.0, dtype=np.float64)
    Lp = np.full(D, 1000.0, dtype=np.float64)
    kn = np.ones(D, dtype=np.float64)
    kp = np.ones(D, dtype=np.float64)
    ph = np.full((D, 1), 0.1, dtype=np.float64)
    for nat in (True, False):
        r_sep = paired_schur_cr2(Cn, Cp_sep, Ln, Lp, kn, kp, ph, ph, X_cov, np.array([0.0, 1.0, 0.0]), use_native=nat)
        assert r_sep["testable"][0] == False
        assert np.isnan(r_sep["v_cr2"][0]) and np.isnan(r_sep["df_bm"][0])
        r_ok = paired_schur_cr2(Cn, Cp_ok, Ln, Lp, kn, kp, ph, ph, X_cov, np.array([0.0, 1.0, 0.0]), use_native=nat)
        assert r_ok["testable"][0] == True and np.isfinite(r_ok["v_cr2"][0])

    # Multi-covariate r=3 separation check (2 extra nuisance covariates, all donors boundary-separated along arm)
    D2 = 12
    arm2 = np.array([0.0] * 6 + [1.0] * 6)
    X_r3 = np.column_stack([np.ones(D2), arm2, np.arange(D2, dtype=np.float64), (np.arange(D2) % 3).astype(float)])
    Cn2 = np.full((D2, 1), 10.0, dtype=np.float64)
    Cp2 = np.array([[10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float64).T  # n_I=1 => r=3
    Ln2 = np.full(D2, 1000.0, dtype=np.float64)
    kn2 = np.ones(D2, dtype=np.float64)
    ph2 = np.full((D2, 1), 0.1, dtype=np.float64)
    for nat in (True, False):
        r_m = paired_schur_cr2(Cn2, Cp2, Ln2, Ln2, kn2, kn2, ph2, ph2, X_r3, np.array([0.0, 1.0, 0.0, 0.0]), use_native=nat)
        assert r_m["testable"][0] == False

    # 2. Masked HDF5 donor-design alignment when N_kept == D in reversed donor order
    pytest.importorskip("h5py")
    rng = np.random.default_rng(404)
    D_h, G_h = 8, 240
    # 16 cells: first 8 in forward D0..D7, last 8 in reversed D7..D0
    donors_full = np.array([f"D{i}" for i in range(D_h)] + [f"D{D_h - 1 - i}" for i in range(D_h)])
    cond_donor = np.array([0.0] * 4 + [1.0] * 4)
    X_donor_8 = np.column_stack([np.ones(D_h), cond_donor])
    donor_map = {f"D{i}": i for i in range(D_h)}
    cell_d_idx = np.array([donor_map[d] for d in donors_full])
    X_cell_16 = X_donor_8[cell_d_idx]
    lam = np.full((2 * D_h, G_h), 40.0, dtype=np.float64)
    lam[cell_d_idx >= 4, :] *= 4.0  # strong positive signal in treated arm
    Y_16 = rng.poisson(lam).astype(np.float64)
    h5_rev = tmp_path / "masked_rev_nd.h5ad"
    _write_h5ad_zero_scipy(h5_rev, _dense_to_simple_csr(Y_16), obs={"donor_id": donors_full}, var_names=[f"G{g}" for g in range(G_h)])
    mask_rev = np.array([False] * D_h + [True] * D_h)  # keeps 8 cells in reversed D7..D0 order (N == D!)
    for nat in (True, False):
        r_d = run_streaming_manifold_h5ad(h5_rev, "donor_id", X_donor_8, np.array([0.0, 1.0]), basis=None, cell_mask=mask_rev, use_native=nat)
        r_c = run_streaming_manifold_h5ad(h5_rev, "donor_id", X_cell_16, np.array([0.0, 1.0]), basis=None, cell_mask=mask_rev, use_native=nat)
        assert float(np.max(np.abs(r_d["lfc_log2"] - r_c["lfc_log2"]))) < 1e-12
        assert np.allclose(r_d["p_omni"], r_c["p_omni"], rtol=1e-12, atol=1e-12)

    # 3. Small-panel local 40% storm (D=32, G=40, Ge >= 30 triggers Stage B)
    Y_st40, X_32, c_32, d_32, n_de40 = _make_storm_counts(0.40, seed=530, D=32, G=40)
    Y_q40, _, _, _, _ = _make_storm_counts(0.0, seed=531, D=32, G=40)
    Y_mix40 = np.vstack([Y_st40, 10.0 * Y_q40])
    d_mix40 = d_32 + d_32
    s_mix40 = np.array(["storm"] * 32 + ["quiet"] * 32)
    for nat in (True, False):
        r_40 = run_manifold_de(Y_mix40, X_32, c_32, d_mix40, strata_ids=s_mix40, gamma_scale=0.0, use_native=nat)
        assert int(np.sum(r_40["q_omni"][n_de40:] < 0.05)) == 0, f"small-panel storm FPs (nat={nat})"

    # 4. Returned stat agrees with protected p_global under modal-ambiguity protection (both gamma_scale=0 and 0.25)
    Y_st_g, X_16, c_16, d_16, _ = _make_storm_counts(0.40, seed=530, D=16, G=400)
    for g_ext in (0.0, 0.25):
        r_st = run_manifold_de(Y_st_g, X_16, c_16, d_16, basis=None, gamma_scale=g_ext, use_native=True)
        assert r_st["diagnostics"]["modal_ambiguous"] is True
        t_mask = np.isfinite(r_st["se_log2"]) & (r_st["stat"] != 0.0)
        assert int(np.sum(t_mask)) > 100
        p_from_stat = np.clip(
            2.0 * _pure_student_sf_pos(np.abs(r_st["stat"][t_mask]), np.maximum(r_st["df_eff"][t_mask], 0.5)),
            0.0,
            1.0,
        )
        assert float(np.max(np.abs(p_from_stat - r_st["p_global"][t_mask]))) < 1e-12

    # 5. Column-permutation invariance of quasi-separation check (16-donor covariate design)
    D16 = 16
    arm16 = np.array([0.0] * 8 + [1.0] * 8)
    nuis16 = np.linspace(-3.0, 5.0, D16)
    batch16 = (np.arange(D16) % 2).astype(float)
    X16_a = np.column_stack([np.ones(D16), arm16, nuis16, batch16])
    X16_b = np.column_stack([np.ones(D16), nuis16, arm16, batch16])
    Cn16 = np.full((D16, 1), 15.0, dtype=np.float64)
    Cp16 = np.array([[15] * 8 + [0] * 8], dtype=np.float64).T
    Ln16 = np.full(D16, 1000.0, dtype=np.float64)
    k16 = np.ones(D16, dtype=np.float64)
    p16 = np.full((D16, 1), 0.1, dtype=np.float64)
    for nat in (True, False):
        ra = paired_schur_cr2(Cn16, Cp16, Ln16, Ln16, k16, k16, p16, p16, X16_a, np.array([0.0, 1.0, 0.0, 0.0]), use_native=nat)
        rb = paired_schur_cr2(Cn16, Cp16, Ln16, Ln16, k16, k16, p16, p16, X16_b, np.array([0.0, 0.0, 1.0, 0.0]), use_native=nat)
        assert ra["testable"][0] == False and rb["testable"][0] == False

    # 6. Smooth-mode 40% storm protection (4 embedded strata: 2 storms + 2 quiet, continuous landmark path)
    Y_s1, X_32, c_32, d_32, n_de40 = _make_storm_counts(0.40, seed=530, D=32, G=40)
    Y_s2, _, _, _, _ = _make_storm_counts(0.40, seed=531, D=32, G=40)
    Y_q1, _, _, _, _ = _make_storm_counts(0.0, seed=532, D=32, G=40)
    Y_q2, _, _, _, _ = _make_storm_counts(0.0, seed=533, D=32, G=40)
    Y_4s = np.vstack([Y_s1, Y_s2, 4.0 * Y_q1, 4.0 * Y_q2])
    d_4s = d_32 * 4
    Z_4s = np.zeros((128, 3), dtype=np.float64)
    Z_4s[0:32, 0] = -2.0; Z_4s[32:64, 0] = -1.0; Z_4s[64:96, 0] = 1.0; Z_4s[96:128, 0] = 2.0
    Z_4s[:, 1:] = rng.normal(0.0, 0.05, size=(128, 2))
    r_sm = run_manifold_de(Y_4s, X_32, c_32, d_4s, embedding=Z_4s, gamma_scale=0.0, use_native=True)
    assert int(np.sum(r_sm["q_omni"][n_de40:] < 0.05)) == 0


