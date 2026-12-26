"""Comprehensive tests for QuickMAFFS v4 packaging, ecosystem adapters, and GPU backend.

Enforces:
  - Zero SciPy dependency (``sys.modules["scipy"] = None``) across adapters, loader, and GPU backend.
  - Zero densification of sparse matrices across AnnData, MuData, SpatialData, SE/SCE interchange,
    and convenience wrappers (``run_de_anndata``, ``run_spatial_anndata``, ``run_crossmodal_mudata``).
  - GPU compute capability >= 7.0 guard (rejecting Pascal sm_61 / Quadro P2000), ``QUICKMAFFS_GPU=0``
    disable flag, transparent CPU fallback, and ``< 1e-12`` numerical parity.
  - Real PEP 517 platform-tagged ``.whl`` build bundling ``quickmaffs/_native/libquickmaffs_*.so``
    without polluting the source tree.
  - Packaging and adapter hygiene checks (zero SciPy imports, zero private paths).
"""
from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
import zipfile

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Duck-Typed Test Fixtures (Zero SciPy / Zero AnnData / Zero MuData)
# ---------------------------------------------------------------------------


class _NoDensifyCSR:
    """Duck-typed CSR matrix whose ``.toarray()`` / ``.todense()`` traps any densification."""

    format = "csr"

    def __init__(self, data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]):
        self.data = np.asarray(data, dtype=np.float64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = self.data.dtype

    def toarray(self) -> np.ndarray:
        raise AssertionError("Sparse matrix was unexpectedly densified via .toarray()!")

    def todense(self) -> np.ndarray:
        raise AssertionError("Sparse matrix was unexpectedly densified via .todense()!")


class _NoDensifyCSC:
    """Duck-typed CSC matrix whose ``.toarray()`` / ``.todense()`` traps any densification."""

    format = "csc"

    def __init__(self, data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: tuple[int, int]):
        self.data = np.asarray(data, dtype=np.float64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = self.data.dtype

    def toarray(self) -> np.ndarray:
        raise AssertionError("Sparse matrix was unexpectedly densified via .toarray()!")

    def todense(self) -> np.ndarray:
        raise AssertionError("Sparse matrix was unexpectedly densified via .todense()!")


class _NoDensifyCOO:
    """Duck-typed COO matrix with no SciPy dependency."""

    format = "coo"

    def __init__(self, data: np.ndarray, row: np.ndarray, col: np.ndarray, shape: tuple[int, int]):
        self.data = np.asarray(data, dtype=np.float64)
        self.row = np.asarray(row, dtype=np.int32)
        self.col = np.asarray(col, dtype=np.int32)
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = self.data.dtype

    def toarray(self) -> np.ndarray:
        raise AssertionError("COO matrix was unexpectedly densified!")


class _DuckAnnData:
    def __init__(
        self,
        X,
        obs: dict[str, np.ndarray],
        *,
        var: dict[str, np.ndarray] | None = None,
        obs_names: list[str] | np.ndarray | None = None,
        var_names: list[str] | np.ndarray | None = None,
        layers: dict[str, object] | None = None,
        obsm: dict[str, np.ndarray] | None = None,
    ):
        self.X = X
        self.obs = obs
        self.var = var if var is not None else {}
        self.obs_names = obs_names
        self.var_names = var_names
        self.layers = layers if layers is not None else {}
        self.obsm = obsm if obsm is not None else {}


class _DuckMuData:
    def __init__(self, mod: dict[str, object], obs: dict[str, np.ndarray] | None = None, obs_names=None):
        self.mod = mod
        self.obs = obs
        self.obs_names = obs_names


class _DuckSpatialData:
    def __init__(self, tables: dict[str, object], shapes: dict[str, object] | None = None):
        self.tables = tables
        self.shapes = shapes if shapes is not None else {}


def _dense_to_duck_csr(arr: np.ndarray) -> _NoDensifyCSR:
    arr = np.asarray(arr, dtype=np.float64)
    n_rows, n_cols = arr.shape
    rows, cols = np.nonzero(arr)
    vals = arr[rows, cols]
    counts = np.bincount(rows, minlength=n_rows)
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return _NoDensifyCSR(vals, cols.astype(np.int32), indptr, (n_rows, n_cols))


def _dense_to_duck_csc(arr: np.ndarray) -> _NoDensifyCSC:
    arr = np.asarray(arr, dtype=np.float64)
    n_rows, n_cols = arr.shape
    cols, rows = np.nonzero(arr.T)
    vals = arr[rows, cols]
    counts = np.bincount(cols, minlength=n_cols)
    indptr = np.empty(n_cols + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return _NoDensifyCSC(vals, rows.astype(np.int32), indptr, (n_rows, n_cols))


# ---------------------------------------------------------------------------
# 1. Zero-SciPy Isolation Test (Subprocess)
# ---------------------------------------------------------------------------


def test_zero_scipy_isolation_subprocess():
    """Verify _native_loader, adapters, and gpu_backend import and run with scipy blocked."""
    code = (
        "import sys\n"
        "sys.modules['scipy'] = None\n"
        "sys.modules['scipy.sparse'] = None\n"
        "import numpy as np\n"
        "from quickmaffs._native_loader import find_native_library, native_search_dirs\n"
        "from quickmaffs.adapters import (\n"
        "    extract_anndata, extract_mudata, extract_spatialdata,\n"
        "    to_singlecell_experiment_dict, from_summarized_experiment_dict,\n"
        ")\n"
        "from quickmaffs.gpu_backend import (\n"
        "    gpu_available, gpu_device_info, gpu_csr_gram_accumulate,\n"
        "    gpu_nystrom_matern_eigh, gpu_dgemm_ridge_batch,\n"
        ")\n"
        "assert len(native_search_dirs()) >= 2\n"
        "info = gpu_device_info()\n"
        "assert 'backend' in info and info['min_compute_capability'] == (7, 0)\n"
        "X = np.ones((10, 2), dtype=np.float64)\n"
        "Y = np.arange(20, dtype=np.float64).reshape(10, 2)\n"
        "r = gpu_dgemm_ridge_batch(X, Y, [0.1, 1.0], use_gpu=False)\n"
        "assert r['coef_grid'].shape == (2, 2, 2)\n"
    )
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-SciPy subprocess failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Native Library Loader Tests
# ---------------------------------------------------------------------------


def test_native_loader_search_order_and_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs._native_loader import (
        find_native_library,
        list_available_native_libraries,
        load_native_library,
        native_search_dirs,
    )

    # Create dummy library files in override directories to test strict precedence
    env_dir = tmp_path / "env_native"
    env_dir.mkdir()
    fake_env_lib = env_dir / "libquickmaffs_dummy.so"
    fake_env_lib.write_bytes(b"fake")

    direct_file = tmp_path / "direct_dummy.so"
    direct_file.write_bytes(b"direct")

    monkeypatch.setenv("QUICKMAFFS_NATIVE_DIR", str(env_dir))
    dirs = native_search_dirs()
    assert dirs[0] == env_dir
    assert dirs[1].name == "_native"
    assert dirs[2].name == "native"

    assert find_native_library("quickmaffs_dummy") == fake_env_lib.resolve()
    assert find_native_library("libquickmaffs_dummy.so") == fake_env_lib.resolve()

    # Per-library explicit env_var beats QUICKMAFFS_NATIVE_DIR
    monkeypatch.setenv("QUICKMAFFS_DUMMY_SO", str(direct_file))
    assert find_native_library("quickmaffs_dummy", env_var="QUICKMAFFS_DUMMY_SO") == direct_file.resolve()

    # Path traversal rejected
    with pytest.raises(ValueError, match="not a path"):
        find_native_library("../libquickmaffs_core.so")

    # Real compiled dev libraries discovered cleanly
    monkeypatch.delenv("QUICKMAFFS_NATIVE_DIR", raising=False)
    avail = list_available_native_libraries()
    assert "quickmaffs_core" in avail
    assert "quickmaffs_exact" in avail
    core_path = find_native_library("quickmaffs_core", required_symbol="quickmaffs_fit_huber_nb_f64")
    assert core_path is not None and core_path.is_file()
    lib = load_native_library("quickmaffs_exact", required_symbol="quickmaffs_exact_signflip_f64")
    assert lib is not None


# ---------------------------------------------------------------------------
# 3. Ecosystem Adapter Tests (Zero SciPy, Zero Densification, Zero Copy)
# ---------------------------------------------------------------------------


def test_extract_anndata_dense_and_sparse_zero_densify(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs.adapters import extract_anndata
    from quickmaffs.plugins.singlecell import _SimpleCSR

    rng = np.random.default_rng(101)
    N, G = 12, 8
    dense_ng = rng.poisson(3.0, size=(N, G)).astype(np.float64)
    coords = rng.uniform(0.0, 100.0, size=(N, 2))
    obs = {
        "condition": np.array(["ctrl"] * 6 + ["trt"] * 6),
        "donor": np.array([f"d{i % 4}" for i in range(N)]),
    }
    obs_names = [f"cell_{i}" for i in range(N)]
    var_names = [f"GENE_{g}" for g in range(G)]

    # Dense float64 zero-copy transpose view
    ad_dense = _DuckAnnData(
        dense_ng,
        obs,
        obs_names=obs_names,
        var_names=var_names,
        layers={"raw": dense_ng * 2.0},
        obsm={"spatial": coords},
    )
    ex_d = extract_anndata(ad_dense, obs_cols=["condition"])
    assert ex_d["shape"] == (G, N)
    assert ex_d["is_sparse"] is False
    assert np.shares_memory(ex_d["counts"], dense_ng)
    np.testing.assert_allclose(ex_d["counts"], dense_ng.T, rtol=0.0, atol=0.0)
    assert list(ex_d["obs"].keys()) == ["condition"]
    np.testing.assert_allclose(ex_d["coords"], coords)
    assert ex_d["gene_ids"].tolist() == var_names
    assert ex_d["cell_ids"].tolist() == obs_names

    # Layer extraction
    ex_layer = extract_anndata(ad_dense, layer="raw")
    np.testing.assert_allclose(ex_layer["counts"], (dense_ng * 2.0).T)

    # Sparse CSC (N, G) -> zero-copy CSR (G, N), never densified
    csc_ng = _dense_to_duck_csc(dense_ng)
    ad_csc = _DuckAnnData(csc_ng, obs, obs_names=obs_names, var_names=var_names)
    ex_csc = extract_anndata(ad_csc)
    assert ex_csc["is_sparse"] is True
    assert isinstance(ex_csc["counts"], _SimpleCSR)
    assert ex_csc["counts"].shape == (G, N)
    assert np.shares_memory(ex_csc["counts"].data, csc_ng.data)
    np.testing.assert_allclose(ex_csc["counts"].toarray(), dense_ng.T)

    # Sparse CSR (N, G) -> CSR (G, N), never densified
    csr_ng = _dense_to_duck_csr(dense_ng)
    ad_csr = _DuckAnnData(csr_ng, obs, obs_names=obs_names, var_names=var_names)
    ex_csr = extract_anndata(ad_csr)
    assert ex_csr["is_sparse"] is True
    assert isinstance(ex_csr["counts"], _SimpleCSR)
    assert ex_csr["counts"].shape == (G, N)
    np.testing.assert_allclose(ex_csr["counts"].toarray(), dense_ng.T)

    # Sparse COO (N, G) -> CSR (G, N), never densified
    rr, cc = np.nonzero(dense_ng)
    coo_ng = _NoDensifyCOO(dense_ng[rr, cc], rr, cc, (N, G))
    ad_coo = _DuckAnnData(coo_ng, obs, obs_names=obs_names, var_names=var_names)
    ex_coo = extract_anndata(ad_coo)
    assert ex_coo["is_sparse"] is True
    np.testing.assert_allclose(ex_coo["counts"].toarray(), dense_ng.T)


def test_extract_mudata_shared_donor_alignment_and_zero_densify(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs.adapters import extract_mudata

    rng = np.random.default_rng(202)
    # RNA has donors D2, D0, D3, D1, D4 (sparse); Protein has D4, D1, D0, D5 (dense)
    rna_donors = ["D2", "D0", "D3", "D1", "D4"]
    prot_donors = ["D4", "D1", "D0", "D5"]
    rna_mat = rng.poisson(5.0, size=(len(rna_donors), 6)).astype(np.float64)
    prot_mat = rng.normal(10.0, 1.0, size=(len(prot_donors), 6))

    ad_rna = _DuckAnnData(
        _dense_to_duck_csc(rna_mat),
        obs={"donor": np.array(rna_donors), "arm": np.array([1, 0, 1, 0, 1])},
        obs_names=rna_donors,
        var_names=[f"M{k}" for k in range(6)],
    )
    ad_prot = _DuckAnnData(
        prot_mat,
        obs={"donor": np.array(prot_donors)},
        obs_names=prot_donors,
        var_names=[f"M{k}" for k in range(6)],
    )
    mdata = _DuckMuData({"rna": ad_rna, "protein": ad_prot})

    ex = extract_mudata(mdata, donor_col="donor")
    assert ex["modality_names"] == ("rna", "protein")
    # Intersection preserves first-modality order: D0, D1, D4
    assert ex["shared_donors"].tolist() == ["D0", "D1", "D4"]
    assert ex["n_shared_donors"] == 3
    assert ex["modalities"]["rna"]["is_sparse"] is True
    assert ex["modalities"]["rna"]["counts"].shape == (6, 3)
    assert ex["modalities"]["protein"]["counts"].shape == (6, 3)

    # Verify exact column alignment against original rows
    np.testing.assert_allclose(ex["modalities"]["rna"]["counts"].toarray(), rna_mat[[1, 3, 4], :].T)
    np.testing.assert_allclose(ex["modalities"]["protein"]["counts"], prot_mat[[2, 1, 0], :].T)


def test_extract_spatialdata_2d_and_3d_zero_densify(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs.adapters import extract_spatialdata

    rng = np.random.default_rng(303)
    N, G = 20, 5
    mat = rng.poisson(2.0, size=(N, G)).astype(np.float64)
    coords_3d = rng.uniform(0.0, 50.0, size=(N, 3))

    tbl = _DuckAnnData(
        _dense_to_duck_csr(mat),
        obs={"donor": np.array(["D1"] * 10 + ["D2"] * 10)},
        obsm={"spatial": coords_3d},
        var_names=[f"G{i}" for i in range(G)],
    )
    sdata = _DuckSpatialData({"table": tbl})
    ex = extract_spatialdata(sdata)
    assert ex["table_key"] == "table"
    assert ex["is_sparse"] is True
    assert ex["is_3d"] is True
    assert ex["coords"].shape == (N, 3)
    np.testing.assert_allclose(ex["counts"].toarray(), mat.T)

    # Fallback coords from sdata.shapes when obsm is absent
    tbl_no_obsm = _DuckAnnData(_dense_to_duck_csc(mat), obs={"donor": np.array(["D1"] * N)})
    sdata_fb = _DuckSpatialData(
        {"spots": tbl_no_obsm},
        shapes={"spots_geom": {"x": coords_3d[:, 0], "y": coords_3d[:, 1]}},
    )
    ex_fb = extract_spatialdata(sdata_fb, table_key="spots")
    assert ex_fb["is_3d"] is False
    assert ex_fb["coords"].shape == (N, 2)
    np.testing.assert_allclose(ex_fb["coords"], coords_3d[:, :2])


def test_sce_se_interchange_roundtrip_zero_copy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs.adapters import from_summarized_experiment_dict, to_singlecell_experiment_dict
    from quickmaffs.plugins.singlecell import _SimpleCSR

    rng = np.random.default_rng(404)
    G, N = 7, 10
    dense_gn = rng.poisson(4.0, size=(G, N)).astype(np.float64)
    coords = rng.uniform(0.0, 10.0, size=(N, 2))
    obs = {"group": np.array(["A"] * 5 + ["B"] * 5)}
    genes = [f"G{g}" for g in range(G)]
    cells = [f"C{n}" for n in range(N)]

    # Dense zero-copy round-trip
    sce_d = to_singlecell_experiment_dict(
        dense_gn,
        gene_ids=genes,
        cell_ids=cells,
        col_data=obs,
        reduced_dims={"spatial": coords},
    )
    back_d = from_summarized_experiment_dict(sce_d)
    assert back_d["is_sparse"] is False
    assert np.shares_memory(back_d["counts"], dense_gn)
    np.testing.assert_allclose(back_d["counts"], dense_gn)
    np.testing.assert_allclose(back_d["coords"], coords)

    # Sparse CSR zero-copy round-trip
    rows, cols = np.nonzero(dense_gn)
    cnts = np.bincount(rows, minlength=G)
    indptr = np.empty(G + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(cnts, out=indptr[1:])
    csr_gn = _SimpleCSR(dense_gn[rows, cols], cols.astype(np.int32), indptr, (G, N))

    sce_s = to_singlecell_experiment_dict(csr_gn, gene_ids=genes, cell_ids=cells, col_data=obs)
    back_s = from_summarized_experiment_dict(sce_s)
    assert back_s["is_sparse"] is True
    assert isinstance(back_s["counts"], _SimpleCSR)
    assert np.shares_memory(back_s["counts"].data, csr_gn.data)
    assert np.shares_memory(back_s["counts"].indices, csr_gn.indices)
    np.testing.assert_allclose(back_s["counts"].toarray(), dense_gn)

    # R dgCMatrix CSC slot dict decoding without densifying
    csc_gn = _dense_to_duck_csc(dense_gn)
    r_se_dict = {
        "counts": {
            "format": "csc",
            "x": csc_gn.data,
            "i": csc_gn.indices,
            "p": csc_gn.indptr,
            "Dim": list(csc_gn.shape),
        },
        "rownames": genes,
        "colnames": cells,
        "colData": obs,
    }
    back_r = from_summarized_experiment_dict(r_se_dict)
    assert back_r["is_sparse"] is True
    np.testing.assert_allclose(back_r["counts"].toarray(), dense_gn)


def test_convenience_wrappers_end_to_end_zero_scipy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs.adapters import run_crossmodal_mudata, run_de_anndata, run_spatial_anndata

    rng = np.random.default_rng(505)

    # 1. run_de_anndata (dense + sparse CSR without densification)
    n_donors = 6
    cells_per_donor = 8
    N = n_donors * cells_per_donor
    G = 14
    donor_arr = np.repeat([f"D{i}" for i in range(n_donors)], cells_per_donor)
    cond_arr = np.repeat(["ctrl", "ctrl", "ctrl", "trt", "trt", "trt"], cells_per_donor)
    mu = np.full((N, G), 8.0, dtype=np.float64)
    mu[cond_arr == "trt", :3] *= 2.5
    counts_ng = rng.poisson(mu).astype(np.float64)

    ad_sparse = _DuckAnnData(
        _dense_to_duck_csc(counts_ng),
        obs={"condition": cond_arr, "donor": donor_arr},
        var_names=[f"gene_{g}" for g in range(G)],
    )
    res_sc = run_de_anndata(
        ad_sparse,
        "~ condition + (1|donor)",
        contrast=("condition", "trt", "ctrl"),
        singlecell_mode="cell_csr",
    )
    assert len(res_sc["lfc_log2"]) == G
    assert np.all(np.isfinite(res_sc["lfc_log2"]))
    assert res_sc["lfc_log2"][0] > 0.5

    ad_dense = _DuckAnnData(
        counts_ng[:12, :],
        obs={"condition": np.array(["ctrl"] * 6 + ["trt"] * 6)},
        var_names=[f"gene_{g}" for g in range(G)],
    )
    res_bulk = run_de_anndata(
        ad_dense,
        "~ condition",
        contrast=("condition", "trt", "ctrl"),
        check_latent_clusters=False,
    )
    assert len(res_bulk["lfc_log2"]) == G
    assert np.all(np.isfinite(res_bulk["p_comp"]))

    # 2. run_spatial_anndata on SpatialData with sparse counts
    n_sec = 4
    spots_per_sec = 25
    N_sp = n_sec * spots_per_sec
    G_sp = 8
    gx, gy = np.meshgrid(np.linspace(0.0, 4.0, 5), np.linspace(0.0, 4.0, 5))
    sec_coords = np.column_stack([gx.ravel(), gy.ravel()])
    coords_sp = np.vstack([sec_coords for _ in range(n_sec)])
    donor_sp = np.repeat([f"S{i}" for i in range(n_sec)], spots_per_sec)
    grad_sp = coords_sp[:, 0] / 4.0
    mu_sp = np.full((N_sp, G_sp), 6.0)
    mu_sp[:, 0] = 6.0 * np.exp(0.8 * grad_sp)
    counts_sp = rng.poisson(mu_sp).astype(np.float64)

    sdata = _DuckSpatialData(
        {
            "table": _DuckAnnData(
                _dense_to_duck_csc(counts_sp),
                obs={"donor": donor_sp, "depth": grad_sp},
                obsm={"spatial": coords_sp},
                var_names=[f"SP_{g}" for g in range(G_sp)],
            )
        }
    )
    res_sp = run_spatial_anndata(
        sdata,
        mode="gradient",
        donor_col="donor",
        gradient_col="depth",
        matern_max_rank=12,
    )
    assert len(res_sp["p_spatial"]) == G_sp
    assert len(res_sp["p_pc_dir"]) == G_sp
    assert np.all(np.isfinite(res_sp["p_spatial"]))
    assert res_sp["gene_ids"][0] == "SP_0"

    # 3. run_crossmodal_mudata with sparse cell-level RNA + donor-level protein
    P = 12
    K = 5
    donors_m = [f"P{i:02d}" for i in range(P)]
    D_treat = np.array([0.0, 1.0] * (P // 2), dtype=np.float64)
    W_cov = rng.normal(0.0, 1.0, size=(P,))

    # Modality 1: cell-level sparse CSR (3 cells per donor)
    rna_cells_don = np.repeat(donors_m, 3)
    rna_cells_d = np.repeat(D_treat, 3)
    rna_cells_mat = rng.normal(5.0, 0.3, size=(len(rna_cells_don), K))
    rna_cells_mat[:, 0] += 1.5 * rna_cells_d
    rna_cells_mat = np.maximum(rna_cells_mat, 0.0)

    # Modality 2: donor-level dense (shuffled donor order!)
    perm = rng.permutation(P)
    prot_don = [donors_m[i] for i in perm]
    prot_mat = rng.normal(5.0, 0.3, size=(P, K))
    prot_mat[:, 0] += 1.5 * D_treat[perm]

    mdata = _DuckMuData(
        {
            "rna": _DuckAnnData(
                _dense_to_duck_csr(rna_cells_mat),
                obs={"donor": rna_cells_don},
                var_names=[f"MOD_{k}" for k in range(K)],
            ),
            "protein": _DuckAnnData(
                prot_mat,
                obs={"donor": np.array(prot_don)},
                obs_names=prot_don,
                var_names=[f"MOD_{k}" for k in range(K)],
            ),
        },
        obs={"donor": np.array(donors_m), "treat": D_treat, "age": W_cov},
        obs_names=donors_m,
    )
    res_cm = run_crossmodal_mudata(
        mdata,
        D="treat",
        W="age",
        donor_col="donor",
        provenance="curated",
        compute_wild_signflip=False,
    )
    assert res_cm["shared_donors"].tolist() == donors_m
    assert len(res_cm["p_omnibus"]) == K
    assert np.all(np.isfinite(res_cm["p_omnibus"]))


# ---------------------------------------------------------------------------
# 4. GPU Backend Guards, Fallback, and < 1e-12 Numerical Parity Tests
# ---------------------------------------------------------------------------


def _make_fake_cupy_module(cc: tuple[int, int], *, fail_on_op: bool = False) -> types.ModuleType:
    """Pure-NumPy shim implementing the CuPy subset used by gpu_backend for deterministic parity testing."""
    mod = types.ModuleType("cupy")
    mod.float64 = np.float64
    mod.int64 = np.int64
    mod.asarray = lambda x, dtype=None: np.array(x, dtype=dtype, copy=True)
    mod.asnumpy = lambda x: np.asarray(x)
    mod.zeros = np.zeros
    mod.empty = np.empty
    mod.sum = np.sum
    mod.sqrt = np.sqrt
    mod.exp = np.exp
    mod.maximum = np.maximum
    mod.argmin = np.argmin
    mod.add = np.add

    if fail_on_op:
        def _boom(*args, **kwargs):
            raise RuntimeError("Simulated CUDA OOM")

        mod.zeros = _boom
        mod.empty = _boom
        mod.sqrt = _boom

    linalg_mod = types.SimpleNamespace(
        eigh=np.linalg.eigh,
        svd=np.linalg.svd,
        qr=np.linalg.qr,
    )
    mod.linalg = linalg_mod

    class _Device:
        def __init__(self, dev_id: int = 0):
            self.compute_capability = f"{cc[0]}{cc[1]}"

    runtime_mod = types.SimpleNamespace(
        getDeviceCount=lambda: 1,
        getDeviceProperties=lambda idx: {"name": b"Mock CUDA GPU", "totalGlobalMem": 8 * 1024**3},
    )
    mod.cuda = types.SimpleNamespace(Device=_Device, runtime=runtime_mod)
    return mod


def test_gpu_capability_guard_and_env_disable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs import gpu_backend

    # 1. Compute capability 6.1 (Quadro P2000 sm_61) MUST be rejected cleanly
    fake_cp_61 = _make_fake_cupy_module((6, 1))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp_61)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delenv("QUICKMAFFS_GPU", raising=False)

    info_61 = gpu_backend.gpu_device_info()
    assert info_61["available"] is False
    assert info_61["backend"] == "cpu"
    assert info_61["compute_capability"] == (6, 1)
    assert info_61["reason"] == "compute_capability_below_7.0"
    assert gpu_backend.gpu_available() is False

    # 2. Compute capability 8.0 (Ampere sm_80) accepted
    fake_cp_80 = _make_fake_cupy_module((8, 0))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp_80)
    info_80 = gpu_backend.gpu_device_info()
    assert info_80["available"] is True
    assert info_80["backend"] == "cupy"
    assert info_80["compute_capability"] == (8, 0)
    assert gpu_backend.gpu_available() is True

    # 3. QUICKMAFFS_GPU=0 overrides even compatible sm_80 GPU
    monkeypatch.setenv("QUICKMAFFS_GPU", "0")
    info_off = gpu_backend.gpu_device_info()
    assert info_off["available"] is False
    assert info_off["disabled_by_env"] is True
    assert info_off["reason"] == "disabled_by_env"
    assert gpu_backend.gpu_available() is False


def test_gpu_kernels_strict_1e12_parity_and_runtime_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs import gpu_backend
    from quickmaffs.plugins.singlecell import _SimpleCSR
    from quickmaffs.plugins.spatial import build_matern32_spectral_basis

    rng = np.random.default_rng(606)
    fake_cp = _make_fake_cupy_module((8, 0))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delenv("QUICKMAFFS_GPU", raising=False)

    # 1. gpu_csr_gram_accumulate parity (< 1e-12 vs exact dense reference and CPU vs GPU)
    G, N, F = 15, 40, 4
    Y_dense = rng.poisson(2.0, size=(G, N)).astype(np.float64)
    Y_dense[Y_dense < 2.0] = 0.0
    rows, cols = np.nonzero(Y_dense)
    cnts = np.bincount(rows, minlength=G)
    indptr = np.empty(G + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(cnts, out=indptr[1:])
    csr = _SimpleCSR(Y_dense[rows, cols], cols.astype(np.int32), indptr, (G, N))
    X = rng.normal(0.0, 1.0, size=(N, F))
    col_w = rng.uniform(0.5, 2.0, size=N)

    res_cpu = gpu_backend.gpu_csr_gram_accumulate(csr, X, col_weights=col_w, use_gpu=False)
    res_gpu = gpu_backend.gpu_csr_gram_accumulate(csr, X, col_weights=col_w, use_gpu=True)
    assert res_cpu["backend"] == "cpu"
    assert res_gpu["backend"] == "cupy"

    # Exact dense reference
    W_eff = Y_dense * col_w[None, :]
    ref_row_sums = np.sum(W_eff, axis=1)
    ref_xty = W_eff @ X
    ref_gram = np.einsum("gn,ni,nj->gij", W_eff, X, X)

    assert np.max(np.abs(res_cpu["gram"] - ref_gram)) < 1e-12
    assert np.max(np.abs(res_cpu["xty"] - ref_xty)) < 1e-12
    assert np.max(np.abs(res_cpu["row_sums"] - ref_row_sums)) < 1e-12
    assert np.max(np.abs(res_gpu["gram"] - res_cpu["gram"])) < 1e-12
    assert np.max(np.abs(res_gpu["xty"] - res_cpu["xty"])) < 1e-12
    assert np.max(np.abs(res_gpu["row_sums"] - res_cpu["row_sums"])) < 1e-12

    # 2. gpu_nystrom_matern_eigh parity (< 1e-12 vs build_matern32_spectral_basis; exact & Nystrom)
    gx, gy = np.meshgrid(np.linspace(0.0, 9.0, 10), np.linspace(0.0, 5.0, 6))
    coords = np.column_stack([gx.ravel(), gy.ravel()])  # N = 60
    N_sp = coords.shape[0]
    Q0 = np.ones((N_sp, 1), dtype=np.float64) / np.sqrt(N_sp)

    for thresh in (1000, 30):  # exact eigh and Nystrom path
        ref_m = build_matern32_spectral_basis(
            coords, Q0, max_rank=16, nystrom_threshold=thresh, nystrom_landmarks=32
        )
        m_cpu = gpu_backend.gpu_nystrom_matern_eigh(
            coords, Q0, max_rank=16, nystrom_threshold=thresh, nystrom_landmarks=32, use_gpu=False
        )
        m_gpu = gpu_backend.gpu_nystrom_matern_eigh(
            coords, Q0, max_rank=16, nystrom_threshold=thresh, nystrom_landmarks=32, use_gpu=True
        )
        assert m_cpu["backend"] == "cpu"
        assert m_gpu["backend"] == "cupy"
        assert m_cpu["used_nystrom"] == ref_m["used_nystrom"]
        assert m_gpu["rank"] == ref_m["rank"]
        assert np.max(np.abs(m_cpu["eigenvalues"] - ref_m["eigenvalues"])) < 1e-12
        assert np.max(np.abs(m_gpu["eigenvalues"] - ref_m["eigenvalues"])) < 1e-12
        # Compare eigenspace projectors U @ U^T (sign-invariant for eigenvectors)
        P_ref = ref_m["U"] @ ref_m["U"].T
        P_cpu = m_cpu["U"] @ m_cpu["U"].T
        P_gpu = m_gpu["U"] @ m_gpu["U"].T
        assert np.max(np.abs(P_cpu - P_ref)) < 1e-12
        assert np.max(np.abs(P_gpu - P_ref)) < 1e-12
        # Orthonormality & orthogonality against Q0
        assert np.max(np.abs(m_gpu["U"].T @ m_gpu["U"] - np.eye(m_gpu["rank"]))) < 1e-12
        assert np.max(np.abs(Q0.T @ m_gpu["U"])) < 1e-12

    # 3. gpu_dgemm_ridge_batch parity (< 1e-12 vs exact normal equations)
    X_r = rng.normal(0.0, 1.0, size=(50, 8))
    Y_r = rng.normal(0.0, 1.0, size=(50, 6))
    lambdas = np.array([1e-3, 0.1, 1.0, 10.0], dtype=np.float64)

    r_cpu = gpu_backend.gpu_dgemm_ridge_batch(X_r, Y_r, lambdas, use_gpu=False)
    r_gpu = gpu_backend.gpu_dgemm_ridge_batch(X_r, Y_r, lambdas, use_gpu=True)
    assert r_cpu["backend"] == "cpu"
    assert r_gpu["backend"] == "cupy"
    assert np.max(np.abs(r_gpu["coef_grid"] - r_cpu["coef_grid"])) < 1e-12
    assert np.max(np.abs(r_gpu["gcv"] - r_cpu["gcv"])) < 1e-12
    assert np.array_equal(r_gpu["best_lambda_idx"], r_cpu["best_lambda_idx"])

    XtX = X_r.T @ X_r
    XtY = X_r.T @ Y_r
    for l_i, lam in enumerate(lambdas):
        ref_b = np.linalg.solve(XtX + lam * np.eye(X_r.shape[1]), XtY)
        assert np.max(np.abs(r_cpu["coef_grid"][l_i] - ref_b)) < 1e-12
        # Explicit GCV check
        H_l = X_r @ np.linalg.solve(XtX + lam * np.eye(X_r.shape[1]), X_r.T)
        df_l = np.trace(H_l)
        resid = Y_r - X_r @ ref_b
        ref_gcv = np.mean(resid * resid, axis=0) / ((1.0 - df_l / X_r.shape[0]) ** 2)
        assert np.max(np.abs(r_cpu["gcv"][l_i] - ref_gcv)) < 1e-12

    # 4. Runtime CUDA error transparently falls back to CPU
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy_module((8, 0), fail_on_op=True))
    fb = gpu_backend.gpu_dgemm_ridge_batch(X_r, Y_r, lambdas, use_gpu=True)
    assert fb["backend"] == "cpu"
    assert np.max(np.abs(fb["coef_grid"] - r_cpu["coef_grid"])) < 1e-12


# ---------------------------------------------------------------------------
# 5. PEP 517 Platform-Tagged Wheel Packaging Test
# ---------------------------------------------------------------------------


def _find_wheel_builder() -> tuple[str, str]:
    """Return ``(mode, python_exe)`` capable of building a PEP 517 wheel offline."""
    # Preferred: current interpreter with pip + setuptools + wheel
    has_pip = importlib.util.find_spec("pip") is not None
    has_st = importlib.util.find_spec("setuptools") is not None
    has_wh = importlib.util.find_spec("wheel") is not None
    if has_pip and has_st and has_wh:
        return ("pip", sys.executable)
    if has_st and has_wh:
        return ("build_meta", sys.executable)

    # Fallback: system python3 with setuptools + wheel
    for cand in (shutil.which("python3"), shutil.which("python")):
        if not cand:
            continue
        chk = subprocess.run(
            [cand, "-c", "import setuptools, wheel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode == 0:
            has_p = subprocess.run(
                [cand, "-c", "import pip"],
                capture_output=True,
                text=True,
                check=False,
            ).returncode == 0
            return ("pip" if has_p else "build_meta", cand)

    pytest.skip("No Python interpreter with setuptools + wheel available for wheel build test.")


def test_setup_py_dynamic_target_discovery(tmp_path: Path):
    """Verify setup.py dynamically discovers quickmaffs_*.cpp including quickmaffs_survival.cpp."""
    _, py_exe = _find_wheel_builder()
    fake_native = tmp_path / "native"
    fake_native.mkdir()
    for name in (
        "quickmaffs_core.cpp",
        "quickmaffs_sparse.cpp",
        "quickmaffs_splicing.cpp",
        "quickmaffs_linalg.cpp",
        "quickmaffs_exact.cpp",
        "quickmaffs_survival.cpp",
        "quickmaffs_continuous.c",
    ):
        (fake_native / name).write_text("// stub\n", encoding="utf-8")

    code = (
        "import importlib.util, pathlib, sys\n"
        "spec = importlib.util.spec_from_file_location('quickmaffs_setup_test', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "targets = mod._discover_cpp_targets(pathlib.Path(sys.argv[2]))\n"
        "lib_names = [lib for _, lib in targets]\n"
        "ext = '.dylib' if sys.platform == 'darwin' else ('.dll' if sys.platform == 'win32' else '.so')\n"
        "pref = '' if sys.platform == 'win32' else 'lib'\n"
        "assert f'{pref}quickmaffs_survival{ext}' in lib_names, lib_names\n"
        "assert f'{pref}quickmaffs_continuous{ext}' in lib_names, lib_names\n"
        "assert f'{pref}quickmaffs_core{ext}' in lib_names, lib_names\n"
        "assert len(lib_names) == 7, lib_names\n"
        "assert mod.BinaryDistribution().has_ext_modules() is True\n"
    )
    proc = subprocess.run(
        [py_exe, "-c", code, str(REPO_ROOT / "setup.py"), str(fake_native)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"setup.py discovery test failed:\n{proc.stdout}\n{proc.stderr}"


def test_build_platform_tagged_wheel_bundles_native_libs(tmp_path: Path):
    """Build an actual platform-tagged .whl in tmp_path and verify quickmaffs/_native/*.so bundling."""
    mode, py_exe = _find_wheel_builder()
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    build_dir = REPO_ROOT / "build"
    egg_info_dir = REPO_ROOT / "quickmaffs.egg-info"
    had_build_dir = build_dir.exists()
    had_egg_info = egg_info_dir.exists()

    try:
        if mode == "pip":
            cmd = [
                py_exe,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(wheel_dir),
                str(REPO_ROOT),
            ]
        else:
            cmd = [
                py_exe,
                "-c",
                "import sys, setuptools.build_meta as bm; bm.build_wheel(sys.argv[1])",
                str(wheel_dir),
            ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Wheel build failed:\n{proc.stdout}\n{proc.stderr}"

        wheels = list(wheel_dir.glob("quickmaffs-*.whl"))
        assert len(wheels) == 1, f"Expected 1 wheel, found {wheels}"
        whl = wheels[0]

        # Platform-tagged (not pure-Python -any.whl)
        assert not whl.name.endswith("-any.whl"), f"Wheel must be platform-tagged, got {whl.name}"

        expected_native_stems = sorted(
            p.stem
            for pat in ("quickmaffs_*.cpp", "quickmaffs_*.c")
            for p in (REPO_ROOT / "native").glob(pat)
        )
        assert len(expected_native_stems) == 16, expected_native_stems
        expected_ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
        prefix = "" if sys.platform == "win32" else "lib"
        expected_bundled = {f"quickmaffs/_native/{prefix}{stem}{expected_ext}" for stem in expected_native_stems}

        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            missing = expected_bundled - names
            assert not missing, f"Missing native libraries in wheel {whl.name}: {sorted(missing)}"

            # Extract bundled _native libs and verify _native_loader discovers & loads them
            extract_dir = tmp_path / "extracted"
            for member in sorted(expected_bundled):
                zf.extract(member, path=extract_dir)
            bundled_native_dir = extract_dir / "quickmaffs" / "_native"
            core_member = f"quickmaffs/_native/{prefix}quickmaffs_core{expected_ext}"
            lib = ctypes.CDLL(str(extract_dir / core_member))
            assert hasattr(lib, "quickmaffs_fit_huber_nb_f64")

            from quickmaffs._native_loader import find_native_library, load_native_library

            old_env = os.environ.get("QUICKMAFFS_NATIVE_DIR")
            try:
                os.environ["QUICKMAFFS_NATIVE_DIR"] = str(bundled_native_dir)
                found_core = find_native_library("quickmaffs_core", verify_load=True)
                assert found_core == (bundled_native_dir / f"{prefix}quickmaffs_core{expected_ext}").resolve()
                loaded_core = load_native_library("quickmaffs_core", required_symbol="quickmaffs_fit_huber_nb_f64")
                assert loaded_core is not None
            finally:
                if old_env is None:
                    os.environ.pop("QUICKMAFFS_NATIVE_DIR", None)
                else:
                    os.environ["QUICKMAFFS_NATIVE_DIR"] = old_env

        # Source tree must remain completely clean (no quickmaffs/_native/ created)
        assert not (REPO_ROOT / "quickmaffs" / "_native").exists()
    finally:
        if not had_build_dir and build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
        if not had_egg_info and egg_info_dir.exists():
            shutil.rmtree(egg_info_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. Packaging & Adapter Hygiene Checks
# ---------------------------------------------------------------------------


def test_v4_files_hygiene_no_dashes_no_private_paths_no_scipy():
    owned_files = (
        REPO_ROOT / "quickmaffs" / "adapters.py",
        REPO_ROOT / "quickmaffs" / "_native_loader.py",
        REPO_ROOT / "quickmaffs" / "gpu_backend.py",
        REPO_ROOT / "setup.py",
        REPO_ROOT / "tests" / "test_v4_adapters_and_packaging.py",
    )
    em_dash = "\u2014"
    en_dash = "\u2013"
    priv_home = "/" + "home/"
    priv_mnt = "/" + "mnt/"
    for path in owned_files:
        txt = path.read_text(encoding="utf-8")
        assert em_dash not in txt, f"Found em-dash in {path.name}"
        assert en_dash not in txt, f"Found en-dash in {path.name}"
        assert priv_home not in txt, f"Found private path in {path.name}"
        assert priv_mnt not in txt, f"Found private path in {path.name}"
        if path.suffix == ".py" and path.name != "test_v4_adapters_and_packaging.py":
            assert "import scipy" not in txt and "from scipy" not in txt, f"SciPy import in {path.name}"


def test_real_anndata_interoperability():
    """Verify real anndata.AnnData extraction and DE delegation when anndata is installed."""
    anndata = pytest.importorskip("anndata")
    from quickmaffs.adapters import extract_anndata, run_de_anndata

    rng = np.random.default_rng(707)
    N, G = 16, 10
    X_dense = rng.poisson(10.0, size=(N, G)).astype(np.float64)
    X_dense[8:, :2] *= 2.0
    adata = anndata.AnnData(
        X=X_dense,
        obs={"condition": ["ctrl"] * 8 + ["trt"] * 8},
        var={"symbol": [f"SYM_{g}" for g in range(G)]},
    )
    adata.obs_names = [f"S{i}" for i in range(N)]
    adata.var_names = [f"G{g}" for g in range(G)]
    adata.obsm["spatial"] = rng.uniform(0.0, 10.0, size=(N, 2))

    ex = extract_anndata(adata, obs_cols=["condition"])
    assert ex["shape"] == (G, N)
    assert ex["is_sparse"] is False
    assert ex["gene_ids"].tolist() == [f"G{g}" for g in range(G)]
    assert ex["cell_ids"].tolist() == [f"S{i}" for i in range(N)]
    assert ex["coords"].shape == (N, 2)

    res = run_de_anndata(
        adata,
        "~ condition",
        contrast=("condition", "trt", "ctrl"),
        check_latent_clusters=False,
    )
    assert len(res["lfc_log2"]) == G
    assert res["lfc_log2"][0] > 0.3


def test_codex_qa_regression_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Regression suite covering numerical, alignment, sparse, and loader edge cases."""
    monkeypatch.setitem(sys.modules, "scipy", None)
    from quickmaffs._native_loader import find_native_library, load_native_library
    from quickmaffs.adapters import (
        extract_mudata,
        from_summarized_experiment_dict,
        run_crossmodal_mudata,
        run_spatial_anndata,
    )
    from quickmaffs.gpu_backend import gpu_csr_gram_accumulate, gpu_dgemm_ridge_batch

    # 1. Cancellation-free Ridge GCV: X = I_4, Y = ones(4) has exact GCV == 1.0 for every lam > 0
    X_id = np.eye(4, dtype=np.float64)
    Y_ones = np.ones(4, dtype=np.float64)
    r_gcv = gpu_dgemm_ridge_batch(X_id, Y_ones, [1e-12, 1e-9, 1e-6, 1.0], use_gpu=False)
    np.testing.assert_allclose(r_gcv["gcv"], np.ones(4, dtype=np.float64), rtol=1e-12, atol=1e-12)

    # 2. Non-monotonic unsigned indptr rejected in both adapters and gpu_backend
    bad_indptr_u32 = np.array([0, 2, 1, 2], dtype=np.uint32)
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        from_summarized_experiment_dict(
            {
                "counts": {
                    "format": "csr",
                    "data": np.array([2.0, 3.0]),
                    "indices": np.array([0, 1], dtype=np.int32),
                    "indptr": bad_indptr_u32,
                    "shape": (3, 2),
                }
            }
        )
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        gpu_csr_gram_accumulate(
            (np.array([2.0, 3.0]), np.array([0, 1], dtype=np.int32), np.array([0, 2, 1, 2], dtype=np.int64), (3, 2)),
            np.ones((2, 2), dtype=np.float64),
            use_gpu=False,
        )

    # 3. Untagged square R dgCMatrix {x, i, p, Dim} decodes as CSC (never silently transposed)
    sq = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 3.0], [4.0, 0.0, 5.0]], dtype=np.float64)
    sq_csc = _dense_to_duck_csc(sq)
    dec_r = from_summarized_experiment_dict(
        {"counts": {"x": sq_csc.data, "i": sq_csc.indices, "p": sq_csc.indptr, "Dim": [3, 3]}}
    )
    np.testing.assert_allclose(dec_r["counts"].toarray(), sq)

    # 4. Missing NaN/None donor IDs rejected; int 1 and str "1" never collide
    ad_nan_1 = _DuckAnnData(np.ones((2, 2)), obs={"donor": np.array(["D1", np.nan], dtype=object)})
    ad_nan_2 = _DuckAnnData(np.ones((2, 2)), obs={"donor": np.array(["D1", np.nan], dtype=object)})
    with pytest.raises(ValueError, match="missing identifiers"):
        extract_mudata(_DuckMuData({"a": ad_nan_1, "b": ad_nan_2}), donor_col="donor")

    ad_int = _DuckAnnData(np.ones((2, 2)), obs={"donor": np.array([1, 2], dtype=object)})
    ad_str = _DuckAnnData(np.ones((2, 2)), obs={"donor": np.array(["1", "2"], dtype=object)})
    with pytest.raises(ValueError, match="No shared donors"):
        extract_mudata(_DuckMuData({"a": ad_int, "b": ad_str}), donor_col="donor")

    # 5. Cross-modal feature alignment: reversing modality 2 rows yields identical results
    rng = np.random.default_rng(808)
    P, K = 10, 4
    d_ids = [f"D{i}" for i in range(P)]
    D_vec = np.array([0.0, 1.0] * (P // 2), dtype=np.float64)
    m1 = rng.normal(0.0, 1.0, size=(P, K))
    m2 = rng.normal(0.0, 1.0, size=(P, K))
    m1[:, 0] += 2.0 * D_vec
    m2[:, 0] += 2.0 * D_vec
    f_names = [f"F{k}" for k in range(K)]

    res_orig = run_crossmodal_mudata(
        _DuckMuData(
            {
                "rna": _DuckAnnData(m1, obs={"d": np.array(d_ids)}, obs_names=d_ids, var_names=f_names),
                "prot": _DuckAnnData(m2, obs={"d": np.array(d_ids)}, obs_names=d_ids, var_names=f_names),
            }
        ),
        D=D_vec,
        donor_col="d",
        provenance="curated",
        compute_wild_signflip=False,
    )
    res_rev = run_crossmodal_mudata(
        _DuckMuData(
            {
                "rna": _DuckAnnData(m1, obs={"d": np.array(d_ids)}, obs_names=d_ids, var_names=f_names),
                "prot": _DuckAnnData(
                    m2[:, ::-1], obs={"d": np.array(d_ids)}, obs_names=d_ids, var_names=f_names[::-1]
                ),
            }
        ),
        D=D_vec,
        donor_col="d",
        provenance="curated",
        compute_wild_signflip=False,
    )
    np.testing.assert_allclose(res_rev["p_omnibus"], res_orig["p_omnibus"], rtol=1e-12, atol=1e-12)

    # 6. Explicit coords= override works on SpatialData lacking obsm["spatial"]
    gx, gy = np.meshgrid(np.linspace(0.0, 4.0, 5), np.linspace(0.0, 4.0, 5))
    sec_xy = np.column_stack([gx.ravel(), gy.ravel()])
    coords_ov = np.vstack([sec_xy, sec_xy, sec_xy])
    N_ov = coords_ov.shape[0]
    sdata_no_coords = _DuckSpatialData(
        {
            "table": _DuckAnnData(
                _dense_to_duck_csc(rng.poisson(5.0, size=(N_ov, 4)).astype(np.float64)),
                obs={"donor": np.repeat(["S0", "S1", "S2"], 25), "depth": coords_ov[:, 0] / 4.0},
            )
        }
    )
    res_ov = run_spatial_anndata(
        sdata_no_coords,
        coords=coords_ov,
        mode="gradient",
        donor_col="donor",
        gradient_col="depth",
        matern_max_rank=8,
    )
    assert len(res_ov["p_spatial"]) == 4

    # 7. Unloadable stub in QUICKMAFFS_NATIVE_DIR does not mask working libquickmaffs_core (no warning)
    import warnings
    bad_dir = tmp_path / "bad_native"
    bad_dir.mkdir()
    (bad_dir / "libquickmaffs_core.so").write_bytes(b"not-an-elf-binary")
    monkeypatch.setenv("QUICKMAFFS_NATIVE_DIR", str(bad_dir))
    with warnings.catch_warnings(record=True) as caught_ok:
        warnings.simplefilter("always")
        assert find_native_library("quickmaffs_core", verify_load=True) != (bad_dir / "libquickmaffs_core.so").resolve()
        lib_ok = load_native_library("quickmaffs_core")
    assert lib_ok is not None and hasattr(lib_ok, "quickmaffs_fit_huber_nb_f64")
    assert not [w for w in caught_ok if issubclass(w.category, RuntimeWarning)]

    # 8. Unloadable native binary with NO working fallback emits a one-time RuntimeWarning
    (bad_dir / "libquickmaffs_broken_probe.so").write_bytes(b"not-an-elf-binary")
    with warnings.catch_warnings(record=True) as caught_fail:
        warnings.simplefilter("always")
        assert load_native_library("quickmaffs_broken_probe") is None
        assert load_native_library("quickmaffs_broken_probe") is None  # deduplicated
    rt_warns = [w for w in caught_fail if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1
    assert "quickmaffs_broken_probe" in str(rt_warns[0].message)
    assert "quickmaffs doctor" in str(rt_warns[0].message)
