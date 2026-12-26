"""Regression, packaging, CLI, and launch-polish tests for QuickMAFFS v5.1.2.

Covers:
  1. Astra Round-3: `fit_singlecell_cr2(..., mode="auto")` routes to `"cell_csr"`
     when fewer than 2 donors (or an entire contrast arm) survive `min_cells_pseudobulk`
     (e.g. singleton donors with 1 cell/donor), while explicit `mode="pseudobulk"`
     continues to fail closed with `ValueError`.
  2. Carbon Round-3: `run_streaming_cell_cr2` and `run_streaming_pseudobulk_cr2`
     reject missing/empty/whitespace/NaN/masked cluster and group IDs via `missing_id`,
     and `ChunkedCSRStream.from_h5ad` maps HDF5 categorical `codes < 0` to `None`
     inside an `object` array (never `""`) so missing categories are caught even when
     callers bypass `run_streaming_h5ad`.
  3. Wheel-safe `quickmaffs doctor` / `collect_doctor_report` resolving all 6/6 native
     C++17 libraries via `find_native_library`.
  4. v1.0.0 version parity, `pyproject.toml` URLs, `MANIFEST.in`, `CITATION.cff`,
     `.github/workflows/ci.yml`, and `README.md` hygiene (zero em/en-dashes, zero
     private leaks).
  5. Strict zero-SciPy subprocess execution (`sys.modules["scipy"] = None`).
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    tomllib = None  # type: ignore[assignment]

import numpy as np
import pytest

import quickmaffs
import quickmaffs.cli as cli_mod
from quickmaffs.plugins.singlecell import _dense_to_csr, fit_singlecell_cr2
from quickmaffs.streaming import (
    ChunkedCSRStream,
    run_streaming_cell_cr2,
    run_streaming_pseudobulk_cr2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_csr_h5_group(grp: Any, mat: np.ndarray) -> None:
    grp.attrs["encoding-type"] = "csr_matrix"
    grp.attrs["shape"] = list(mat.shape)
    indptr = np.zeros(mat.shape[0] + 1, dtype=np.int64)
    idx_l: list[np.ndarray] = []
    dat_l: list[np.ndarray] = []
    for i in range(mat.shape[0]):
        nz = np.flatnonzero(mat[i] > 0)
        idx_l.append(nz.astype(np.int32))
        dat_l.append(mat[i, nz])
        indptr[i + 1] = indptr[i] + nz.size
    grp.create_dataset("indices", data=np.concatenate(idx_l) if idx_l else np.zeros(0, dtype=np.int32))
    grp.create_dataset("data", data=np.concatenate(dat_l) if dat_l else np.zeros(0, dtype=np.float32))
    grp.create_dataset("indptr", data=indptr)


# =============================================================================
# 1. Astra Round-3: fit_singlecell_cr2 mode="auto" min_cells_pseudobulk routing
# =============================================================================


def test_singlecell_auto_routes_singleton_donors_to_cell_csr() -> None:
    """12 singleton donors (1 cell/donor) with default min_cells_pseudobulk=10 route to cell_csr."""
    rng = np.random.default_rng(51201)
    G, P = 12, 12
    arm = np.array([0] * 6 + [1] * 6, dtype=np.float64)
    X = np.column_stack([np.ones(P, dtype=np.float64), arm])
    donors = np.array([f"D{i:02d}" for i in range(P)])
    mu = np.full((G, P), 18.0, dtype=np.float64)
    mu[0, 6:] *= 3.0
    Y = rng.poisson(mu).astype(np.float64)
    csr = _dense_to_csr(Y)

    res_auto = fit_singlecell_cr2(
        csr,
        X,
        np.array([0.0, 1.0]),
        clusters=donors,
        mode="auto",
        min_cells_pseudobulk=10,
    )
    res_csr = fit_singlecell_cr2(
        csr,
        X,
        np.array([0.0, 1.0]),
        clusters=donors,
        mode="cell_csr",
        min_cells_pseudobulk=10,
    )
    assert res_auto["mode_selected"] == "cell_csr"
    assert np.all(np.isfinite(res_auto["lfc_log2"]))
    assert np.all(np.isfinite(res_auto["p_comp"]))
    np.testing.assert_allclose(res_auto["lfc_log2"], res_csr["lfc_log2"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_auto["p_comp"], res_csr["p_comp"], rtol=0.0, atol=0.0)

    # Explicit mode="pseudobulk" must still raise ValueError
    with pytest.raises(ValueError, match="min_cells_pseudobulk"):
        fit_singlecell_cr2(
            csr,
            X,
            np.array([0.0, 1.0]),
            clusters=donors,
            mode="pseudobulk",
            min_cells_pseudobulk=10,
        )


def test_singlecell_auto_routes_arm_depleted_min_cells_to_cell_csr() -> None:
    """When one arm has >=10 cells/donor and the other has 4 cells/donor, mode='auto' routes to cell_csr."""
    rng = np.random.default_rng(51202)
    G = 10
    don_list: list[str] = []
    arm_list: list[float] = []
    for d in range(6):
        don_list.extend([f"CTRL_{d}"] * 12)
        arm_list.extend([0.0] * 12)
    for d in range(6):
        don_list.extend([f"CASE_{d}"] * 4)
        arm_list.extend([1.0] * 4)
    N = len(don_list)
    donors = np.array(don_list)
    arm = np.array(arm_list, dtype=np.float64)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    mu = np.full((G, N), 10.0, dtype=np.float64)
    mu[0, arm == 1.0] *= 2.5
    csr = _dense_to_csr(rng.poisson(mu).astype(np.float64))

    res_auto = fit_singlecell_cr2(
        csr, X, np.array([0.0, 1.0]), clusters=donors, mode="auto", min_cells_pseudobulk=10
    )
    assert res_auto["mode_selected"] == "cell_csr"
    assert np.all(np.isfinite(res_auto["lfc_log2"]))

    with pytest.raises(ValueError, match="not estimable"):
        fit_singlecell_cr2(
            csr, X, np.array([0.0, 1.0]), clusters=donors, mode="pseudobulk", min_cells_pseudobulk=10
        )


def test_singlecell_auto_collinear_batch_fallback_and_donor_sf_preserved() -> None:
    """Codex Astra regressions: arm==batch collinearity after filtering routes to cell_csr,
    while 11 surviving estimable donors with donor-level size_factors stay in pseudobulk."""
    rng = np.random.default_rng(51204)

    # 1. 6 donors per arm x batch cell: 10 cells when arm==batch, 1 cell otherwise -> collinear after filter
    don_l: list[str] = []
    arm_l: list[float] = []
    bat_l: list[float] = []
    idx = 0
    for a in (0.0, 1.0):
        for b in (0.0, 1.0):
            n_c = 10 if a == b else 1
            for _ in range(6):
                don_l.extend([f"D{idx:02d}"] * n_c)
                arm_l.extend([a] * n_c)
                bat_l.extend([b] * n_c)
                idx += 1
    N1 = len(don_l)
    X1 = np.column_stack([np.ones(N1), np.array(arm_l), np.array(bat_l)])
    csr1 = _dense_to_csr(rng.poisson(12.0, size=(8, N1)).astype(np.float64))
    res1 = fit_singlecell_cr2(
        csr1, X1, np.array([0.0, 1.0, 0.0]), clusters=np.array(don_l), mode="auto", min_cells_pseudobulk=10
    )
    assert res1["mode_selected"] == "cell_csr"
    assert np.all(np.isfinite(res1["lfc_log2"]))

    # 2. 6v6 donors, 1 singleton + 11 ten-cell donors with 11 donor-level size_factors -> stays pseudobulk
    d2 = np.repeat(np.arange(12), [1] + [10] * 11)
    X2 = np.column_stack([np.ones(len(d2)), (d2 >= 6).astype(np.float64)])
    csr2 = _dense_to_csr(rng.poisson(15.0, size=(8, len(d2))).astype(np.float64))
    res2 = fit_singlecell_cr2(
        csr2, X2, np.array([0.0, 1.0]), clusters=d2, mode="auto", min_cells_pseudobulk=10, size_factors=np.ones(11)
    )
    assert res2["mode_selected"] == "pseudobulk"
    assert res2["n_clusters"] == 11


def test_run_de_anndata_sparse_singleton_donors_succeeds() -> None:
    """run_de_anndata on a sparse CSR AnnData with 12 singleton donors succeeds cleanly."""
    rng = np.random.default_rng(51203)
    N, G = 12, 10
    arm = np.array(["ctrl"] * 6 + ["case"] * 6)
    donors = np.array([f"P{i:02d}" for i in range(N)])
    mu = np.full((N, G), 15.0, dtype=np.float64)
    mu[6:, 0] *= 3.0
    csr_nxg = _dense_to_csr(rng.poisson(mu).astype(np.float64))

    class _DuckAD:
        X = csr_nxg
        obs = {"arm": arm, "donor": donors}
        var: dict[str, Any] = {}
        obs_names = [f"C{i}" for i in range(N)]
        var_names = [f"G{g}" for g in range(G)]
        layers: dict[str, Any] = {}
        obsm: dict[str, Any] = {}

    res = quickmaffs.run_de_anndata(
        _DuckAD(),
        "~ arm",
        contrast=("arm", "case", "ctrl"),
        clusters="donor",
    )
    assert res["mode_selected"] == "cell_csr"
    assert res["lfc_log2"][0] > 0.5


# =============================================================================
# 2. Carbon Round-3: Streaming missing ID rejection & HDF5 categorical codes < 0
# =============================================================================


def _make_streaming_fixture(seed: int = 51210):
    rng = np.random.default_rng(seed)
    G, P, m = 8, 8, 6
    N = P * m
    donors = np.repeat([f"D{i}" for i in range(P)], m)
    arm = np.repeat([0.0] * (P // 2) + [1.0] * (P // 2), m)
    groups = np.where(arm > 0.5, "case", "ctrl")
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    Y = rng.poisson(np.full((G, N), 10.0)).astype(np.float64)
    csr = _dense_to_csr(Y)
    return csr, X, donors, groups


@pytest.mark.parametrize("bad_val", [None, "", "   ", float("nan")])
def test_streaming_cell_and_pseudobulk_reject_missing_cluster_and_group_ids(bad_val: Any) -> None:
    """run_streaming_cell_cr2 and run_streaming_pseudobulk_cr2 reject None/empty/whitespace/NaN IDs."""
    csr, X, donors, groups = _make_streaming_fixture()
    c_vec = np.array([0.0, 1.0])

    # Missing donor ID
    bad_donors = donors.astype(object).copy()
    bad_donors[3] = bad_val
    st_bad_d = ChunkedCSRStream.from_csr(
        csr,
        meta={"donor_ids": bad_donors, "X": X, "groups": groups},
        chunk_cells=16,
    )
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_cell_cr2(st_bad_d, c_vec, donor_key="donor_ids", groups_key="groups", use_native=False)
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_pseudobulk_cr2(st_bad_d, c_vec, donor_key="donor_ids", groups_key="groups")

    # Missing group ID
    bad_groups = groups.astype(object).copy()
    bad_groups[5] = bad_val
    st_bad_g = ChunkedCSRStream.from_csr(
        csr,
        meta={"donor_ids": donors, "X": X, "groups": bad_groups},
        chunk_cells=16,
    )
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_cell_cr2(st_bad_g, c_vec, donor_key="donor_ids", groups_key="groups", use_native=False)
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_pseudobulk_cr2(st_bad_g, c_vec, donor_key="donor_ids", groups_key="groups")


def test_streaming_rejects_masked_chunk_meta() -> None:
    """MaskedArray metadata in chunks fails closed instead of silently unmasking."""
    csr, X, donors, groups = _make_streaming_fixture(seed=51211)
    mask = np.zeros(len(donors), dtype=bool)
    mask[2] = True
    masked_donors = np.ma.array(donors, mask=mask)
    with pytest.raises(ValueError, match="masked"):
        st = ChunkedCSRStream.from_csr(
            csr,
            meta={"donor_ids": masked_donors, "X": X, "groups": groups},
            chunk_cells=16,
        )
        run_streaming_cell_cr2(st, np.array([0.0, 1.0]), donor_key="donor_ids", use_native=False)

    # Also test MaskedArray yielded directly via ChunkedCSRStream.from_callable
    st_cb = ChunkedCSRStream.from_callable(
        lambda: iter([(csr, {"donor_ids": masked_donors, "X": X, "groups": groups})]),
        n_genes=csr.shape[0],
        n_cells=csr.shape[1],
    )
    with pytest.raises(ValueError, match="masked"):
        run_streaming_cell_cr2(st_cb, np.array([0.0, 1.0]), donor_key="donor_ids", use_native=False)


def test_streaming_rejects_python_list_nan_and_short_group_broadcast() -> None:
    """Codex Astra regressions: Python list ['D0', ..., np.nan] is NOT coerced to 'nan';
    short group metadata raises ValueError instead of broadcasting."""
    csr, X, donors, groups = _make_streaming_fixture(seed=51213)
    c_vec = np.array([0.0, 1.0])

    # Python list of strings with one float('nan') entry (NOT dtype=object!)
    donor_list: list[Any] = donors.tolist()
    donor_list[3] = float("nan")
    st_list_nan = ChunkedCSRStream.from_csr(
        csr, meta={"donor_ids": donor_list, "X": X, "groups": groups.tolist()}, chunk_cells=16
    )
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_cell_cr2(st_list_nan, c_vec, donor_key="donor_ids", groups_key="groups", use_native=False)
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_pseudobulk_cr2(st_list_nan, c_vec, donor_key="donor_ids", groups_key="groups")

    # Short length-1 groups metadata must not silently broadcast in pseudobulk
    st_short_grp = ChunkedCSRStream.from_csr(
        csr, meta={"donor_ids": donors, "X": X, "groups": np.array(["treated"])}, chunk_cells=48
    )
    with pytest.raises(ValueError, match="shape"):
        run_streaming_pseudobulk_cr2(st_short_grp, c_vec, donor_key="donor_ids", groups_key="groups")


def test_h5ad_read_obs_slice_maps_negative_codes_to_none_and_blocks_bypass(tmp_path: Path) -> None:
    """_read_obs_slice maps HDF5 categorical codes < 0 to None (object array) so bypassing run_streaming_h5ad still fails closed."""
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(51212)
    P, m, G = 8, 6, 8
    N = P * m
    arm = np.repeat([0.0] * (P // 2) + [1.0] * (P // 2), m)
    X_des = np.column_stack([np.ones(N, dtype=np.float64), arm])
    mat = rng.poisson(8.0, size=(N, G)).astype(np.float32)

    p_h5 = tmp_path / "cat_missing.h5ad"
    with h5py.File(p_h5, "w") as f:
        _write_csr_h5_group(f.create_group("X"), mat)
        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array([f"G{g}" for g in range(G)], dtype="S"))
        og = f.create_group("obs")

        # String categorical with code -1
        dg = og.create_group("donor_id")
        dg.create_dataset("categories", data=np.array([f"D{d}" for d in range(P)], dtype="S"))
        d_codes = np.repeat(np.arange(P, dtype=np.int8), m)
        d_codes[4] = -1
        dg.create_dataset("codes", data=d_codes)

        # Numeric categorical with code -1
        ig = og.create_group("int_cat")
        ig.create_dataset("categories", data=np.array([10, 20], dtype=np.int64))
        i_codes = np.zeros(N, dtype=np.int8)
        i_codes[1] = -1
        ig.create_dataset("codes", data=i_codes)

        # Nullable masked string column
        ng = og.create_group("null_str")
        ng.create_dataset("values", data=np.array(["A"] * N, dtype="S"))
        nm = np.zeros(N, dtype=bool)
        nm[2] = True
        ng.create_dataset("mask", data=nm)

        # Nullable masked int64 with large values (> 2**53) must not lose precision to float64
        ni = og.create_group("null_i64")
        ni_vals = np.full(N, 1, dtype=np.int64)
        ni_vals[0] = 2**53
        ni_vals[1] = 2**53 + 1
        ni.create_dataset("values", data=ni_vals)
        ni_m = np.zeros(N, dtype=bool)
        ni_m[2] = True
        ni.create_dataset("mask", data=ni_m)

        # Out-of-range positive categorical code
        oob = og.create_group("oob_cat")
        oob.create_dataset("categories", data=np.array(["x", "y"], dtype="S"))
        oob_codes = np.zeros(N, dtype=np.int8)
        oob_codes[0] = 5
        oob.create_dataset("codes", data=oob_codes)

    # 1. Inspect _read_obs_slice output directly via ChunkedCSRStream.from_h5ad
    st_raw = ChunkedCSRStream.from_h5ad(
        p_h5, chunk_cells=16, obs_cols=["donor_id", "int_cat", "null_str", "null_i64"]
    )
    first_meta = next(iter(st_raw))[1]
    assert first_meta["donor_id"].dtype == object
    assert first_meta["donor_id"][4] is None
    assert first_meta["donor_id"][0] == "D0"
    assert first_meta["int_cat"].dtype == object
    assert first_meta["int_cat"][1] is None
    assert first_meta["null_str"].dtype == object
    assert first_meta["null_str"][2] is None
    assert first_meta["null_i64"].dtype == object
    assert first_meta["null_i64"][0] == 2**53
    assert first_meta["null_i64"][1] == 2**53 + 1
    assert first_meta["null_i64"][2] is None

    # 2. Out-of-range positive code raises ValueError
    st_oob = ChunkedCSRStream.from_h5ad(p_h5, chunk_cells=16, obs_cols=["oob_cat"])
    with pytest.raises(ValueError, match="out-of-range"):
        next(iter(st_oob))

    # 3. Direct streaming DE (bypassing run_streaming_h5ad) rejects missing donor_id codes < 0
    st_bypass = ChunkedCSRStream.from_h5ad(
        p_h5,
        chunk_cells=16,
        obs_cols=["donor_id"],
        meta_fn=lambda m_c, s, e: {"donor_ids": m_c["donor_id"], "X": X_des[s:e]},
    )
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_cell_cr2(st_bypass, np.array([0.0, 1.0]), donor_key="donor_ids", use_native=False)
    with pytest.raises(ValueError, match="missing identifiers"):
        run_streaming_pseudobulk_cr2(st_bypass, np.array([0.0, 1.0]), donor_key="donor_ids")


# =============================================================================
# 3. Wheel-Safe `quickmaffs doctor` (6/6 Native Libraries, Optional R Bridge)
# =============================================================================


def test_doctor_probes_all_six_native_libs_wheel_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """collect_doctor_report checks all 16/16 C99/C++20 libs via find_native_library cleanly in wheel mode."""
    from quickmaffs._native_loader import NATIVE_LIBRARY_SPECS

    rep = cli_mod.collect_doctor_report()
    assert rep["quickmaffs_version"] == "1.1.0"
    by_name = {b["name"]: b for b in rep["binaries"]}
    required_all = tuple(name for name, _, _ in NATIVE_LIBRARY_SPECS)
    assert len(required_all) == 16
    for lib_name in required_all:
        assert lib_name in by_name, f"Missing {lib_name} from doctor report"
        assert by_name[lib_name]["optional"] is False
        assert by_name[lib_name]["loaded"] is True
        assert by_name[lib_name]["symbols_ok"] is True
    assert rep["required_binaries_total"] == 16
    assert rep["required_binaries_ok"] == 16
    assert rep["all_binaries_ok"] is True

    # Simulate wheel site-packages root outside the repo tree
    fake_site = tmp_path / "site_packages"
    fake_site.mkdir()
    core_path = quickmaffs.find_native_library("quickmaffs_core")
    assert core_path is not None and core_path.is_file()
    monkeypatch.setattr(cli_mod, "_repo_root", lambda: fake_site)
    monkeypatch.setenv("QUICKMAFFS_NATIVE_DIR", str(core_path.parent))
    wheel_rep = cli_mod.collect_doctor_report()
    assert wheel_rep["required_binaries_total"] == 16
    assert wheel_rep["required_binaries_ok"] == 16
    assert wheel_rep["all_binaries_ok"] is True

    # Negative check: missing one of the new v1.1.0 C99 libraries must degrade doctor
    real_find = cli_mod.find_native_library
    monkeypatch.setattr(
        cli_mod,
        "find_native_library",
        lambda name, **kw: None if name == "libquickmaffs_proof_carrier" else real_find(name, **kw),
    )
    deg_rep = cli_mod.collect_doctor_report()
    assert deg_rep["all_binaries_ok"] is False
    assert deg_rep["required_binaries_ok"] == 15
    monkeypatch.setattr(cli_mod, "find_native_library", real_find)

    # Verify per-library env override (QUICKMAFFS_CORE_SO) is honored identically to runtime backend
    import shutil

    alt_core = tmp_path / f"alt_libquickmaffs_core{core_path.suffix}"
    shutil.copy2(core_path, alt_core)
    monkeypatch.setenv("QUICKMAFFS_CORE_SO", str(alt_core))
    env_rep = cli_mod.collect_doctor_report()
    core_rec = next(b for b in env_rep["binaries"] if b["name"] == "libquickmaffs_core")
    assert Path(core_rec["path"]).resolve() == alt_core.resolve()
    assert core_rec["loaded"] is True and core_rec["symbols_ok"] is True


# =============================================================================
# 4. v1.0.0 Metadata, Packaging, CI & README Hygiene
# =============================================================================


def test_v512_metadata_packaging_readme_and_ci_hygiene() -> None:
    assert quickmaffs.__version__ == "1.1.0"

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    manifest_txt = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    setup_txt = (REPO_ROOT / "setup.py").read_text(encoding="utf-8")
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_txt = ci_path.read_text(encoding="utf-8") if ci_path.is_file() else None

    # Zero em-dashes or en-dashes across launch docs and config
    checked_docs: list[tuple[str, str]] = [
        ("pyproject.toml", pyproject_txt),
        ("CITATION.cff", citation_txt),
        ("MANIFEST.in", manifest_txt),
        ("README.md", readme_txt),
        ("setup.py", setup_txt),
    ]
    if ci_txt is not None:
        checked_docs.append(("ci.yml", ci_txt))
    for fname, txt in checked_docs:
        assert "\u2014" not in txt, f"em-dash found in {fname}"
        assert "\u2013" not in txt, f"en-dash found in {fname}"

    # Zero private machine path leaks in README
    for leak in ("/home/", "/mnt/", "/Users/"):
        assert leak not in readme_txt, f"private path {leak!r} found in README.md"

    if tomllib is not None:
        parsed_pp = tomllib.loads(pyproject_txt)
        reqs = parsed_pp["build-system"]["requires"]
        assert any("setuptools>=77" in r for r in reqs), reqs
        proj = parsed_pp["project"]
        assert proj["name"] == "quickmaffs"
        assert proj["version"] == "1.1.0"
        urls = proj.get("urls", {})
        for k in ("Homepage", "Repository", "Issues"):
            assert k in urls and urls[k].startswith("https://"), f"Missing URL {k}"
        assert all("scipy" not in d.lower() for d in proj["dependencies"])
    else:
        assert 'version = "1.1.0"' in pyproject_txt
        assert "setuptools>=77" in pyproject_txt
        assert "[project.urls]" in pyproject_txt

    assert 'version: "1.1.0"' in citation_txt
    for req_line in (
        "include CITATION.cff",
        "include README.md",
        "include LICENSE",
        "include pyproject.toml",
        "include setup.py",
        "include native/Makefile",
        "include native/*.cpp",
        "include native/*.hpp",
        "include native/*.c",
        "include native/*.h",
    ):
        assert req_line in manifest_txt, f"Missing {req_line!r} in MANIFEST.in"

    assert "paper/QuickMAFFS_v1_Technical_Report.pdf" in readme_txt
    assert "Linux x86-64" in readme_txt
    assert "pip install quickmaffs" in readme_txt

    if ci_txt is not None:
        assert "pip install --no-deps ." in ci_txt
        assert "tests/test_v5*.py" in ci_txt
        assert "verify_all_receipts.py --skip-build --require-r" in ci_txt
        assert "verify_zero_scipy.json" in ci_txt
        assert "h5py" in ci_txt


# =============================================================================
# 5. Strict Zero-SciPy Subprocess Verification
# =============================================================================


def test_v512_fixes_strict_zero_scipy_subprocess() -> None:
    code = r"""
import sys
sys.modules["scipy"] = None
sys.modules["scipy.sparse"] = None
sys.modules["scipy.stats"] = None
sys.modules["scipy.special"] = None

import numpy as np
import quickmaffs
from quickmaffs.plugins.singlecell import _dense_to_csr, fit_singlecell_cr2
from quickmaffs.streaming import ChunkedCSRStream, run_streaming_cell_cr2

assert quickmaffs.__version__ == "1.1.0"

# Singleton donors route cleanly to cell_csr under mode="auto"
rng = np.random.default_rng(7)
Y = rng.poisson(15.0, size=(8, 12)).astype(np.float64)
X = np.column_stack([np.ones(12), np.array([0]*6 + [1]*6, dtype=np.float64)])
donors = np.array([f"D{i}" for i in range(12)])
res = fit_singlecell_cr2(_dense_to_csr(Y), X, np.array([0.0, 1.0]), clusters=donors, mode="auto")
assert res["mode_selected"] == "cell_csr"

# Missing cluster ID raises ValueError in run_streaming_cell_cr2
bad_d = donors.astype(object)
bad_d[0] = None
st = ChunkedCSRStream.from_csr(_dense_to_csr(Y), meta={"donor_ids": bad_d, "X": X}, chunk_cells=6)
try:
    run_streaming_cell_cr2(st, np.array([0.0, 1.0]), donor_key="donor_ids", use_native=False)
except ValueError:
    pass
else:
    raise AssertionError("Expected ValueError for None donor_id")

assert sys.modules.get("scipy") is None
print("V512_ZERO_SCIPY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(quickmaffs.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "V512_ZERO_SCIPY_OK" in proc.stdout
