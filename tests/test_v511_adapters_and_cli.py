"""v5.1.1 regression and adversarial tests for adapter input-safety traps,
zero-SciPy `quickmaffs verify` (18/18), tightened seal verification,
`QUICKMAFFS_REQUIRE_R=1` fail-closed receipt audits, and package metadata.

All adapter and verification tests run strictly zero-SciPy.
"""
from __future__ import annotations

import copy
import json
import os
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
from quickmaffs.adapters import _read_h5_obs_column, _validate_nonmissing_obs_array
from quickmaffs.cli import (
    _check_seal,
    compute_content_seal,
    compute_run_seal,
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


def _make_base_h5ad(
    path: Path,
    *,
    n_donors: int = 12,
    cells_per_donor: int = 16,
    n_genes: int = 12,
    seed: int = 814,
) -> tuple[np.ndarray, np.ndarray]:
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(seed)
    n_cells = n_donors * cells_per_donor
    genes = [f"G{g:02d}" for g in range(n_genes)]
    donors = np.repeat(np.arange(n_donors, dtype=np.int8), cells_per_donor)
    donor_cats = np.array([f"D{d:02d}" for d in range(n_donors)], dtype="S")
    arm = np.repeat(np.array([0] * (n_donors // 2) + [1] * (n_donors // 2), dtype=np.int8), cells_per_donor)
    arm_cats = np.array(["ctrl", "case"], dtype="S")

    mu = np.full((n_cells, n_genes), 2.0, dtype=np.float64)
    mu[arm == 1, 0] *= 3.0
    mat = rng.poisson(mu).astype(np.float32)

    with h5py.File(path, "w") as f:
        _write_csr_h5_group(f.create_group("X"), mat)
        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array(genes, dtype="S"))
        og = f.create_group("obs")
        dg = og.create_group("donor_id")
        dg.create_dataset("categories", data=donor_cats)
        dg.create_dataset("codes", data=donors)
        ag = og.create_group("arm")
        ag.create_dataset("categories", data=arm_cats)
        ag.create_dataset("codes", data=arm)
    return donors, arm


# =============================================================================
# 1. Defect 1 (Astra MAJOR + Carbon F-05): HDF5 Missing Categorical Codes & Masks
# =============================================================================


def test_read_h5_obs_column_preserves_missing_as_none_or_nan(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "obs_types.h5ad"
    with h5py.File(p, "w") as f:
        og = f.create_group("obs")
        # Valid string categorical -> preserves unicode dtype
        g1 = og.create_group("cat_str_ok")
        g1.create_dataset("categories", data=np.array(["ctrl", "case"], dtype="S"))
        g1.create_dataset("codes", data=np.array([0, 1, 0], dtype=np.int8))

        # Missing string categorical (code == -1) -> object array with None, never ""
        g2 = og.create_group("cat_str_missing")
        g2.create_dataset("categories", data=np.array(["ctrl", "case"], dtype="S"))
        g2.create_dataset("codes", data=np.array([0, -1, 1], dtype=np.int8))

        # Valid int categorical -> preserves int64 dtype
        g3 = og.create_group("cat_int_ok")
        g3.create_dataset("categories", data=np.array([10, 20], dtype=np.int64))
        g3.create_dataset("codes", data=np.array([0, 1, 0], dtype=np.int8))

        # Missing int categorical (code == -1) -> float64 with np.nan, never string coercion
        g4 = og.create_group("cat_int_missing")
        g4.create_dataset("categories", data=np.array([10, 20], dtype=np.int64))
        g4.create_dataset("codes", data=np.array([0, -1, 1], dtype=np.int8))

        # Out-of-range positive code -> ValueError
        g5 = og.create_group("cat_oob")
        g5.create_dataset("categories", data=np.array(["a", "b"], dtype="S"))
        g5.create_dataset("codes", data=np.array([0, 2], dtype=np.int8))

        # Masked nullable string -> object with None, never ""
        g6 = og.create_group("null_str")
        g6.create_dataset("values", data=np.array(["D0", "D1", "D2"], dtype="S"))
        g6.create_dataset("mask", data=np.array([False, True, False], dtype=bool))

        # Masked nullable bool -> object with None
        g7 = og.create_group("null_bool")
        g7.create_dataset("values", data=np.array([False, True, False], dtype=bool))
        g7.create_dataset("mask", data=np.array([False, True, False], dtype=bool))

        # Empty categories with all -1 codes -> object array of None
        g8 = og.create_group("empty_cats_missing")
        g8.create_dataset("categories", data=np.array([], dtype="S"))
        g8.create_dataset("codes", data=np.array([-1, -1], dtype=np.int8))

        # Non-integer float codes -> ValueError (never truncated!)
        g9 = og.create_group("cat_float_codes")
        g9.create_dataset("categories", data=np.array([12, 34], dtype=np.int64))
        g9.create_dataset("codes", data=np.array([-0.5, 1.5], dtype=np.float64))

        # uint64 code >= 2**63 -> out-of-range ValueError (never wrapped negative!)
        g10 = og.create_group("cat_u64_wrap")
        g10.create_dataset("categories", data=np.array([12, 34], dtype=np.int64))
        g10.create_dataset("codes", data=np.array([0, 1 << 63], dtype=np.uint64))

    with h5py.File(p, "r") as f:
        og = f["obs"]
        a1 = _read_h5_obs_column(og, "cat_str_ok", h5py)
        assert a1.dtype.kind == "U" and a1.tolist() == ["ctrl", "case", "ctrl"]

        a2 = _read_h5_obs_column(og, "cat_str_missing", h5py)
        assert a2.dtype == object and a2.tolist() == ["ctrl", None, "case"]

        a3 = _read_h5_obs_column(og, "cat_int_ok", h5py)
        assert a3.dtype == np.int64 and a3.tolist() == [10, 20, 10]

        a4 = _read_h5_obs_column(og, "cat_int_missing", h5py)
        assert a4.dtype == np.float64 and a4[0] == 10.0 and np.isnan(a4[1]) and a4[2] == 20.0

        with pytest.raises(ValueError, match="out-of-range"):
            _read_h5_obs_column(og, "cat_oob", h5py)

        a6 = _read_h5_obs_column(og, "null_str", h5py)
        assert a6.dtype == object and a6.tolist() == ["D0", None, "D2"]

        a7 = _read_h5_obs_column(og, "null_bool", h5py)
        assert a7.dtype == object and a7.tolist() == [False, None, False]

        a8 = _read_h5_obs_column(og, "empty_cats_missing", h5py)
        assert a8.dtype == object and a8.tolist() == [None, None]

        with pytest.raises(ValueError, match="integer dtype"):
            _read_h5_obs_column(og, "cat_float_codes", h5py)

        with pytest.raises(ValueError, match="out-of-range"):
            _read_h5_obs_column(og, "cat_u64_wrap", h5py)

    # NumPy 2 StringDType ("T") empty/whitespace validation + MaskedArray dict column check
    if hasattr(np.dtypes, "StringDType"):
        with pytest.raises(ValueError, match="empty|whitespace"):
            _validate_nonmissing_obs_array(np.array(["   ", "D1"], dtype="T"), "donor")
    with pytest.raises(ValueError, match="masked"):
        quickmaffs.run_proteomics_dataframe(
            np.ones((4, 6)),
            {"cond": np.array(["a", "a", "a", "b", "b", "b"]), "plex": np.ma.array([1, 1, 2, 2, 3, 3], mask=[True, False, False, False, False, False])},
            "~ cond",
            contrast=("cond", "b", "a"),
            cluster_col="plex",
            mnar=False,
        )


def test_run_streaming_h5ad_rejects_missing_donor_arm_and_empty_strings(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")

    # 1. Astra MAJOR counterexample: first two donors replaced by missing categorical code -1
    p_donor = tmp_path / "missing_donor.h5ad"
    _make_base_h5ad(p_donor, n_donors=12, cells_per_donor=16, n_genes=10)
    with h5py.File(p_donor, "a") as f:
        codes = f["obs/donor_id/codes"][:]
        codes[:32] = -1  # first 2 donors missing
        f["obs/donor_id/codes"][:] = codes
    with pytest.raises(ValueError, match="missing"):
        quickmaffs.run_streaming_h5ad(
            p_donor,
            "~ arm",
            contrast=("arm", "case", "ctrl"),
            cluster_col="donor_id",
        )

    # 2. Carbon F-05 counterexample: 2 cells have codes == -1 in /obs/arm (must NOT create 3rd arm "")
    p_arm = tmp_path / "missing_arm.h5ad"
    _make_base_h5ad(p_arm, n_donors=8, cells_per_donor=12, n_genes=10)
    with h5py.File(p_arm, "a") as f:
        acodes = f["obs/arm/codes"][:]
        acodes[0] = -1
        acodes[1] = -1
        f["obs/arm/codes"][:] = acodes
    with pytest.raises(ValueError, match="missing"):
        quickmaffs.run_streaming_h5ad(
            p_arm,
            "~ arm",
            contrast=("arm", "case", "ctrl"),
            cluster_col="donor_id",
        )

    # 3. Masked nullable string in cluster_col -> ValueError
    p_null_str = tmp_path / "nullable_str_donor.h5ad"
    _make_base_h5ad(p_null_str, n_donors=6, cells_per_donor=10, n_genes=8)
    with h5py.File(p_null_str, "a") as f:
        del f["obs/donor_id"]
        ng = f["obs"].create_group("donor_id")
        ng.create_dataset("values", data=np.repeat([f"D{i}" for i in range(6)], 10).astype("S"))
        m = np.zeros(60, dtype=bool)
        m[5] = True
        ng.create_dataset("mask", data=m)
    with pytest.raises(ValueError, match="missing"):
        quickmaffs.run_streaming_h5ad(
            p_null_str,
            "~ arm",
            contrast=("arm", "case", "ctrl"),
            cluster_col="donor_id",
        )

    # 4. Literal empty or whitespace-only string in cluster_col or formula column -> ValueError
    p_empty = tmp_path / "empty_str.h5ad"
    _make_base_h5ad(p_empty, n_donors=6, cells_per_donor=10, n_genes=8)
    with h5py.File(p_empty, "a") as f:
        del f["obs/donor_id"]
        dvals = np.repeat([f"D{i}" for i in range(6)], 10)
        dvals[0] = "   "
        f["obs"].create_dataset("donor_id", data=dvals.astype("S"))
    with pytest.raises(ValueError, match="empty|whitespace"):
        quickmaffs.run_streaming_h5ad(
            p_empty,
            "~ arm",
            contrast=("arm", "case", "ctrl"),
            cluster_col="donor_id",
        )


# =============================================================================
# 2. Defect 2 (Carbon F-02 & F-10): Longitudinal RangeIndex Join & Per-Feature Counts
# =============================================================================


def _make_longitudinal_tables(seed: int = 816, n_pat: int = 80) -> tuple[Any, Any]:
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    pids = np.arange(1, n_pat + 1, dtype=np.int64)  # 1-based patient IDs (Carbon F-02)
    hospitals = np.repeat([f"H{h}" for h in range(4)], n_pat // 4)
    a1 = rng.normal(0.0, 1.0, size=n_pat)
    g1 = rng.normal(0.0, 1.0, size=n_pat)
    t_surv = 1.0 + rng.exponential(1.0 / (0.18 * np.exp(0.7 * a1 + 0.9 * g1)))
    t_cens = rng.uniform(2.5, 8.0, size=n_pat)
    ev = (t_surv <= t_cens).astype(int)
    t_obs = np.minimum(t_surv, t_cens)

    rows = []
    for i in range(n_pat):
        for v_idx, vt in enumerate((0.0, 0.35, 0.70, 1.0, 1.5)):
            if vt > t_obs[i]:
                continue
            dt = vt - 1.0
            b1 = float(a1[i] + g1[i] * dt + rng.normal(0.0, 0.1))
            # Asynchronous NaN on biomarker 2 at visit 0 for even patients
            b2 = np.nan if (v_idx == 0 and i % 2 == 0) else float(rng.normal(0.0, 1.0))
            rows.append((int(pids[i]), vt, b1, b2))

    obs_df = pd.DataFrame(rows, columns=["patient_id", "visit_time", "b1", "b2"])
    # surv_df intentionally names ID column "subject_id" and uses default RangeIndex(0..79)
    surv_df = pd.DataFrame(
        {"subject_id": pids, "time": t_obs, "event": ev, "hosp": hospitals}
    )
    return obs_df, surv_df


def test_run_longitudinal_dataframe_rejects_rangeindex_fallback_and_reports_per_feature_counts() -> None:
    obs_df, surv_df = _make_longitudinal_tables()

    # 1. Explicit misspelled surv_patient_col MUST raise KeyError unconditionally (never fall back to index)
    with pytest.raises(KeyError, match="wrong_id_col"):
        quickmaffs.run_longitudinal_dataframe(
            obs_df,
            surv_df,
            patient_col="patient_id",
            surv_patient_col="wrong_id_col",
            obs_time_col="visit_time",
            value_cols=["b1", "b2"],
            surv_time_col="time",
            status_col="event",
            landmark_time=1.0,
            cluster_col="hosp",
            endpoint="cox",
        )

    # 2. Carbon F-02: missing patient_col in surv_df with default RangeIndex(0..79) MUST raise KeyError
    with pytest.raises(KeyError, match="RangeIndex"):
        quickmaffs.run_longitudinal_dataframe(
            obs_df,
            surv_df,
            patient_col="patient_id",
            obs_time_col="visit_time",
            value_cols=["b1", "b2"],
            surv_time_col="time",
            status_col="event",
            landmark_time=1.0,
            cluster_col="hosp",
            endpoint="cox",
        )

    # 3. Explicit surv_patient_col works cleanly and reports exact per-feature visit counts (F-10)
    res_col = quickmaffs.run_longitudinal_dataframe(
        obs_df,
        surv_df,
        patient_col="patient_id",
        surv_patient_col="subject_id",
        obs_time_col="visit_time",
        value_cols=["b1", "b2"],
        surv_time_col="time",
        status_col="event",
        landmark_time=1.0,
        cluster_col="hosp",
        endpoint="cox",
    )
    n_land = res_col["n_patients_landmark"]
    assert res_col["n_obs_per_patient"].shape == (n_land,)
    assert res_col["n_obs_per_feature_patient"].shape == (2, n_land)
    assert np.all(res_col["n_obs_per_feature_patient"][0] == 4)
    assert np.all(res_col["n_obs_per_patient"] == 4)  # union across value_cols
    # Even-indexed 1-based patients (indices 0, 2, ... -> IDs 1, 3, ...) had visit 0 NaN in b2 -> 3 finite visits
    assert np.any(res_col["n_obs_per_feature_patient"][1] == 3)
    assert np.any(res_col["n_obs_per_feature_patient"][1] == 4)

    # 4. Non-default index (set_index("subject_id")) is accepted when surv_patient_col is None
    surv_indexed = surv_df.set_index("subject_id")
    res_idx = quickmaffs.run_longitudinal_dataframe(
        obs_df,
        surv_indexed,
        patient_col="patient_id",
        obs_time_col="visit_time",
        value_cols=["b1", "b2"],
        surv_time_col="time",
        status_col="event",
        landmark_time=1.0,
        cluster_col="hosp",
        endpoint="cox",
    )
    assert np.allclose(res_idx["beta_slope_given_level"], res_col["beta_slope_given_level"], atol=1e-12)

    # 5. Default 0..N-1 RangeIndex IS accepted ONLY when index.name == patient_col
    obs_0 = obs_df.copy()
    obs_0["patient_id"] = obs_0["patient_id"] - 1
    surv_named = surv_df.drop(columns=["subject_id"]).copy()
    surv_named.index.name = "patient_id"
    res_named = quickmaffs.run_longitudinal_dataframe(
        obs_0,
        surv_named,
        patient_col="patient_id",
        obs_time_col="visit_time",
        value_cols=["b1", "b2"],
        surv_time_col="time",
        status_col="event",
        landmark_time=1.0,
        cluster_col=None,
        endpoint="cox",
    )
    assert res_named["n_obs_per_feature_patient"].shape == (2, res_named["n_patients_landmark"])
    assert np.all(res_named["n_obs_per_feature_patient"][0] == 4)
    assert np.any(res_named["n_obs_per_feature_patient"][1] == 3)


# =============================================================================
# 3. Defect 3 (Astra MAJOR + Carbon F-06): Contradictory Sample Labels
# =============================================================================


def test_contradictory_sample_labels_rejected_across_dataframe_adapters() -> None:
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(815)

    # 1. Astra MAJOR counterexample (run_survival_dataframe): 0..39 vs 1..40 (and reversed 40..1)
    N_s, G_s = 40, 6
    Y_s = rng.normal(0.0, 1.0, size=(G_s, N_s))
    time_s = rng.uniform(0.5, 5.0, size=N_s)
    status_s = rng.choice([0, 1, 2], size=N_s, p=[0.3, 0.45, 0.25])
    expr_0 = pd.DataFrame(Y_s, index=[f"G{g}" for g in range(G_s)], columns=range(N_s))
    clin_1 = pd.DataFrame({"time": time_s, "status": status_s}, index=range(1, N_s + 1))

    with pytest.raises(ValueError, match="do not match metadata.index"):
        quickmaffs.run_survival_dataframe(expr_0, clin_1, time_col="time", status_col="status", mode="finegray")
    with pytest.raises(ValueError, match="do not match metadata.index"):
        quickmaffs.run_survival_dataframe(expr_0, clin_1.iloc[::-1], time_col="time", status_col="status", mode="finegray")

    # Matching 1..40 labels: reversing clinical rows with labels attached gives IDENTICAL p_comp
    expr_1 = pd.DataFrame(Y_s, index=[f"G{g}" for g in range(G_s)], columns=range(1, N_s + 1))
    r_a = quickmaffs.run_survival_dataframe(expr_1, clin_1, time_col="time", status_col="status", mode="finegray")
    r_b = quickmaffs.run_survival_dataframe(expr_1, clin_1.iloc[::-1], time_col="time", status_col="status", mode="finegray")
    assert np.allclose(r_a["p_comp"], r_b["p_comp"], atol=1e-12, rtol=1e-12)
    assert np.allclose(r_a["log_hr"], r_b["log_hr"], atol=1e-12, rtol=1e-12)

    # Matching default RangeIndex(0..39) on both sides succeeds automatically
    clin_0 = pd.DataFrame({"time": time_s, "status": status_s})
    r_both_range = quickmaffs.run_survival_dataframe(expr_0, clin_0, time_col="time", status_col="status", mode="finegray")
    assert np.allclose(r_both_range["p_comp"], r_a["p_comp"], atol=1e-12, rtol=1e-12)

    # Explicit opt-in allow_positional=True works when user requests it explicitly
    r_opt = quickmaffs.run_survival_dataframe(
        expr_0, clin_1, time_col="time", status_col="status", mode="finegray", allow_positional=True
    )
    assert np.allclose(r_opt["p_comp"], r_a["p_comp"], atol=1e-12, rtol=1e-12)

    # 2. Carbon F-06 counterexample (run_proteomics_dataframe): [32..1] vs RangeIndex(0..31)
    N_p, G_p = 32, 10
    cond = np.repeat(["ctrl", "case"], N_p // 2)
    plex = np.repeat([f"PLX_{p}" for p in range(8)], 4)
    Y_p = rng.normal(22.0, 0.25, size=(G_p, N_p))
    Y_p[0, cond == "case"] += 2.8
    int_rev = pd.DataFrame(
        Y_p[:, ::-1],
        index=[f"P{g}" for g in range(G_p)],
        columns=list(range(N_p, 0, -1)),
    )
    des_range = pd.DataFrame({"sample_id": list(range(1, N_p + 1)), "condition": cond, "plex": plex})

    with pytest.raises(ValueError, match="do not match metadata.index"):
        quickmaffs.run_proteomics_dataframe(
            int_rev, des_range, "~ condition", contrast=("condition", "case", "ctrl"), cluster_col="plex", mnar=False
        )

    # Once caller aligns via .set_index("sample_id"), true +2.8 LFC is recovered (never inverted!)
    r_prot = quickmaffs.run_proteomics_dataframe(
        int_rev,
        des_range.set_index("sample_id"),
        "~ condition",
        contrast=("condition", "case", "ctrl"),
        cluster_col="plex",
        mnar=False,
    )
    assert r_prot["lfc_log2"][0] > 2.0

    # String sample columns vs default RangeIndex metadata also raises unless allow_positional=True
    int_str = pd.DataFrame(Y_p, index=[f"P{g}" for g in range(G_p)], columns=[f"S{i}" for i in range(N_p)])
    with pytest.raises(ValueError, match="do not match metadata.index"):
        quickmaffs.run_proteomics_dataframe(
            int_str, des_range, "~ condition", contrast=("condition", "case", "ctrl"), cluster_col="plex", mnar=False
        )
    r_prot_pos = quickmaffs.run_proteomics_dataframe(
        int_str,
        des_range,
        "~ condition",
        contrast=("condition", "case", "ctrl"),
        cluster_col="plex",
        mnar=False,
        allow_positional=True,
    )
    assert np.allclose(r_prot_pos["lfc_log2"], r_prot["lfc_log2"], atol=1e-12)

    # Unlabeled numpy array + DataFrame metadata continues to work cleanly without allow_positional
    r_np = quickmaffs.run_proteomics_dataframe(
        Y_p, des_range, "~ condition", contrast=("condition", "case", "ctrl"), cluster_col="plex", mnar=False
    )
    assert np.allclose(r_np["lfc_log2"], r_prot["lfc_log2"], atol=1e-12)


# =============================================================================
# 4. Defect 4 (Astra MODERATE): Duplicate Feature IDs in run_splicing_counts
# =============================================================================


def test_run_splicing_counts_rejects_duplicate_and_mismatched_feature_ids() -> None:
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(901)
    N = 12
    sids = [f"S{i:02d}" for i in range(N)]
    cond = np.array(["wt"] * 6 + ["mut"] * 6)
    des_df = pd.DataFrame({"condition": cond}, index=sids)

    n_mat = rng.integers(50, 120, size=(3, N)).astype(np.float64)
    k_mat = np.vstack([
        rng.binomial(n_mat[0].astype(int), 0.25),
        rng.binomial(n_mat[1].astype(int), np.where(cond == "mut", 0.55, 0.15)),
        rng.binomial(n_mat[2].astype(int), 0.35),
    ]).astype(np.float64)

    # Astra MODERATE counterexample: duplicate feature IDs ['j', 'j', 'k']
    k_dup = pd.DataFrame(k_mat, index=["j", "j", "k"], columns=sids)
    n_dup = pd.DataFrame(n_mat, index=["j", "j", "k"], columns=sids)
    with pytest.raises(ValueError, match="duplicate feature"):
        quickmaffs.run_splicing_counts(
            k_dup, n_dup, des_df, "~ condition", contrast=("condition", "mut", "wt")
        )
    # Also rejected when counts_n is None (QL-CM mode)
    with pytest.raises(ValueError, match="duplicate feature"):
        quickmaffs.run_splicing_counts(
            k_dup, None, des_df, "~ condition", contrast=("condition", "mut", "wt"), cluster_ids=["C0", "C0", "C1"]
        )

    # Unique counts_k paired with duplicate counts_n -> ValueError
    k_uniq = pd.DataFrame(k_mat, index=["j1", "j2", "j3"], columns=sids)
    n_dup2 = pd.DataFrame(n_mat, index=["j1", "j1", "j3"], columns=sids)
    with pytest.raises(ValueError, match="duplicate feature"):
        quickmaffs.run_splicing_counts(
            k_uniq, n_dup2, des_df, "~ condition", contrast=("condition", "mut", "wt")
        )

    # Contradictory integer feature indices [0, 1, 2] vs [1, 2, 3] -> ValueError unless allow_positional=True
    k_int0 = pd.DataFrame(k_mat, index=[0, 1, 2], columns=sids)
    n_int1 = pd.DataFrame(n_mat, index=[1, 2, 3], columns=sids)
    with pytest.raises(ValueError, match="Feature IDs in counts_n do not match counts_k"):
        quickmaffs.run_splicing_counts(
            k_int0, n_int1, des_df, "~ condition", contrast=("condition", "mut", "wt")
        )

    # Unique permuted counts_n rows & columns reproduce identical p_raw
    n_uniq = pd.DataFrame(n_mat, index=["j1", "j2", "j3"], columns=sids)
    n_reord = n_uniq.iloc[[2, 0, 1], ::-1]
    r1 = quickmaffs.run_splicing_counts(k_uniq, n_uniq, des_df, "~ condition", contrast=("condition", "mut", "wt"))
    r2 = quickmaffs.run_splicing_counts(k_uniq, n_reord, des_df, "~ condition", contrast=("condition", "mut", "wt"))
    assert np.allclose(r1["p_raw"], r2["p_raw"], atol=1e-12, rtol=1e-12)
    assert np.allclose(r1["delta_psi"], r2["delta_psi"], atol=1e-12, rtol=1e-12)

    # Codex QA regressions:
    # (a) Colliding stringified feature IDs [1, "1"] rejected in both QL-BB and QL-CM
    k_str_col = pd.DataFrame(k_mat[:2], index=[1, "1"], columns=sids)
    n_str_col = pd.DataFrame(n_mat[:2], index=[1, "1"], columns=sids)
    with pytest.raises(ValueError, match="duplicate feature"):
        quickmaffs.run_splicing_counts(k_str_col, n_str_col, des_df, "~ condition", contrast=("condition", "mut", "wt"))
    with pytest.raises(ValueError, match="duplicate feature"):
        quickmaffs.run_splicing_counts(
            k_str_col, None, des_df, "~ condition", contrast=("condition", "mut", "wt"), cluster_ids=["C0", "C0"]
        )

    # (b) Unlabeled ndarray counts_n must NOT swap rows when counts_k uses ["feature_1", "feature_0"]
    k_fnames = pd.DataFrame(
        np.vstack([np.arange(1, N + 1, dtype=np.float64), np.arange(1, N + 1, dtype=np.float64)]),
        index=["feature_1", "feature_0"],
        columns=sids,
    )
    n_pos_arr = np.vstack([np.full(N, 30.0), np.full(N, 60.0)])
    n_pos_df = pd.DataFrame(n_pos_arr, index=["feature_1", "feature_0"], columns=sids)
    r_nd = quickmaffs.run_splicing_counts(k_fnames, n_pos_arr, des_df, "~ condition", contrast=("condition", "mut", "wt"))
    r_lb = quickmaffs.run_splicing_counts(k_fnames, n_pos_df, des_df, "~ condition", contrast=("condition", "mut", "wt"))
    assert np.allclose(r_nd["delta_psi"], r_lb["delta_psi"], atol=1e-12)

    # (c) Sample-keyed dict (n_uniq.to_dict("list")) and integer-keyed dict align cleanly
    r_sdict = quickmaffs.run_splicing_counts(
        k_uniq, n_uniq.to_dict("list"), des_df, "~ condition", contrast=("condition", "mut", "wt")
    )
    assert np.allclose(r_sdict["delta_psi"], r1["delta_psi"], atol=1e-12)
    k_int_df = pd.DataFrame(k_mat[:2], index=[1, 2], columns=sids)
    n_int_dict = {1: n_mat[0], 2: n_mat[1]}
    r_idict = quickmaffs.run_splicing_counts(
        k_int_df, n_int_dict, des_df, "~ condition", contrast=("condition", "mut", "wt")
    )
    assert np.allclose(r_idict["delta_psi"], r1["delta_psi"][:2], atol=1e-12)


# =============================================================================
# 5. Defect 5 (Astra MAJOR + Carbon F-07): Truly Zero-SciPy `quickmaffs verify`
# =============================================================================


def test_quickmaffs_verify_zero_scipy_21_of_21_and_identical_seal() -> None:
    import quickmaffs as _qm
    pkg_root = Path(_qm.__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pkg_root)

    code_zero = (
        "import json, sys; "
        "sys.modules['scipy'] = None; "
        "sys.modules['scipy.sparse'] = None; "
        "sys.modules['scipy.stats'] = None; "
        "sys.modules['scipy.special'] = None; "
        "from quickmaffs.cli import run_verify; "
        "r, rc = run_verify(quiet=True); "
        "assert sys.modules.get('scipy') is None; "
        "print(json.dumps({'rc': rc, 'passed': r['gates_passed'], 'total': r['gates_total'], "
        "'content_seal': r['content_seal_sha256'], 'run_seal': r['run_seal_sha256']}))"
    )
    p_zero = subprocess.run(
        [sys.executable, "-B", "-c", code_zero],
        cwd=str(pkg_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert p_zero.returncode == 0, f"STDOUT:\n{p_zero.stdout}\nSTDERR:\n{p_zero.stderr}"
    d_zero = json.loads(p_zero.stdout.strip().splitlines()[-1])
    assert d_zero["rc"] == 0
    # 21 mathematical verification gates (distinct from the 18 unified harness
    # checks: 1 build + 16 receipts + 1 verify in audits/verify_all_receipts.py).
    assert d_zero["passed"] == 21
    assert d_zero["total"] == 21
    assert len(d_zero["content_seal"]) == 64

    # Compare against normal run (with SciPy present if installed in test env)
    code_norm = (
        "import json; "
        "from quickmaffs.cli import run_verify; "
        "r, rc = run_verify(quiet=True); "
        "print(json.dumps({'rc': rc, 'passed': r['gates_passed'], 'total': r['gates_total'], "
        "'content_seal': r['content_seal_sha256']}))"
    )
    p_norm = subprocess.run(
        [sys.executable, "-B", "-c", code_norm],
        cwd=str(pkg_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert p_norm.returncode == 0, f"STDOUT:\n{p_norm.stdout}\nSTDERR:\n{p_norm.stderr}"
    d_norm = json.loads(p_norm.stdout.strip().splitlines()[-1])
    assert d_norm["rc"] == 0 and d_norm["passed"] == 21
    assert d_zero["content_seal"] == d_norm["content_seal"]


# =============================================================================
# 6. Defect 6 (Astra MODERATE): Tightened Legacy & Modern Seal Verification
# =============================================================================


def test_check_seal_rejects_modern_strip_downgrade_and_mutated_legacy(tmp_path: Path) -> None:
    base_payload: dict[str, Any] = {
        "schema_version": "quickmaffs.verify.v1",
        "quickmaffs_version": "5.1.0",
        "timestamp_utc": "2026-12-15T12:00:00Z",
        "status": "PASS",
        "gates_passed": 1,
        "gates_total": 1,
        "elapsed_sec": 0.1234,
        "environment": {"platform": "linux"},
        "binaries": [],
        "gates": [{"id": "g1", "status": "PASS", "elapsed_ms": 1.2, "metrics": {"x": 1.0}}],
    }
    c_seal = compute_content_seal(base_payload)
    r_seal = compute_run_seal(base_payload)
    modern = {
        **base_payload,
        "content_seal_sha256": c_seal,
        "run_seal_sha256": r_seal,
        "seal_sha256": c_seal,
    }

    def _write_and_check(obj: Any, fname: str) -> int:
        fp = tmp_path / fname
        fp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return _check_seal(str(fp))

    # 1. Intact modern dual-seal passes
    assert _write_and_check(modern, "modern_ok.json") == 0

    # 2. Astra MODERATE attack: strip BOTH modern seal fields and mutate timestamp_utc
    #    (leaving seal_sha256 == computed_content) MUST FAIL!
    strip_both_mut = copy.deepcopy(modern)
    strip_both_mut.pop("content_seal_sha256")
    strip_both_mut.pop("run_seal_sha256")
    strip_both_mut["timestamp_utc"] = "1999-01-01T00:00:00Z"
    assert _write_and_check(strip_both_mut, "strip_both_mut.json") == 1

    # 3. Strip BOTH modern seal fields even WITHOUT mutating timestamp -> STILL FAILS
    strip_both_same = copy.deepcopy(modern)
    strip_both_same.pop("content_seal_sha256")
    strip_both_same.pop("run_seal_sha256")
    assert _write_and_check(strip_both_same, "strip_both_same.json") == 1

    # 3b. Codex QA attack: stripping modern envelope down to the 6 content-hashed fields + seal_sha256
    #     (so compute_run_seal == compute_content_seal) MUST STILL FAIL!
    proj_only = {
        "schema_version": modern["schema_version"],
        "quickmaffs_version": modern["quickmaffs_version"],
        "status": modern["status"],
        "gates_passed": modern["gates_passed"],
        "gates_total": modern["gates_total"],
        "gates": [{"id": "g1", "status": "PASS", "metrics": {"x": 1.0}}],
        "seal_sha256": modern["seal_sha256"],
    }
    assert compute_run_seal(proj_only) == compute_content_seal(proj_only) == modern["seal_sha256"]
    assert _write_and_check(proj_only, "proj_downgrade.json") == 1

    # 4. Strip only content_seal_sha256 or only run_seal_sha256 -> FAILS
    strip_content = copy.deepcopy(modern)
    strip_content.pop("content_seal_sha256")
    assert _write_and_check(strip_content, "strip_content.json") == 1

    strip_run = copy.deepcopy(modern)
    strip_run.pop("run_seal_sha256")
    assert _write_and_check(strip_run, "strip_run.json") == 1

    # 5. seal_format_version >= 2 without dual seals MUST FAIL even if seal_sha256 == compute_run_seal
    v2_missing = copy.deepcopy(base_payload)
    v2_missing["seal_format_version"] = 2
    v2_missing["seal_sha256"] = compute_run_seal(v2_missing)
    assert _write_and_check(v2_missing, "v2_missing.json") == 1

    # 6. Invalid seal_format_version -> FAILS
    for bad_ver in (0, -1, True, "2"):
        bad_obj = copy.deepcopy(modern)
        bad_obj["seal_format_version"] = bad_ver
        assert _write_and_check(bad_obj, f"bad_sfv_{bad_ver}.json") == 1

    # 7. True legacy v1 envelope (full-envelope seal_sha256): intact PASSES, mutated timestamp FAILS
    legacy_v1 = copy.deepcopy(base_payload)
    legacy_v1["seal_sha256"] = compute_run_seal(legacy_v1)
    assert _write_and_check(legacy_v1, "legacy_ok.json") == 0

    legacy_mut = copy.deepcopy(legacy_v1)
    legacy_mut["timestamp_utc"] = "1999-01-01T00:00:00Z"
    assert _write_and_check(legacy_mut, "legacy_mut.json") == 1


# =============================================================================
# 7. Defect 7 (Astra MODERATE): QUICKMAFFS_REQUIRE_R=1 Fail-Closed Receipt Audits
# =============================================================================


def test_receipt_10_and_v5_harness_fail_closed_on_missing_r(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import quickmaffs as _qm
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(_qm.__file__).resolve().parents[1])

    # 1. Explicit nonexistent RSCRIPT_BIN fails closed even without QUICKMAFFS_REQUIRE_R
    env_bad_bin = dict(env)
    env_bad_bin.pop("QUICKMAFFS_REQUIRE_R", None)
    env_bad_bin["RSCRIPT_BIN"] = "/nonexistent/missing/Rscript"
    p_bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "audits" / "verify_receipt_10_multiome_v5.py")],
        env=env_bad_bin,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_bad.returncode != 0

    # 2. QUICKMAFFS_REQUIRE_R=1 with failing Rscript binary (/usr/bin/false) fails closed
    if Path("/usr/bin/false").is_file():
        env_false = dict(env)
        env_false["QUICKMAFFS_REQUIRE_R"] = "1"
        env_false["RSCRIPT_BIN"] = "/usr/bin/false"
        p_false = subprocess.run(
            [sys.executable, "-OB", str(REPO_ROOT / "audits" / "verify_receipt_10_multiome_v5.py")],
            env=env_false,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert p_false.returncode != 0

    # 2b. Codex QA regression: fake Rscript printing NaN stat MUST fail closed (even under python -OB)
    fake_nan_r = tmp_path / "fake_nan_r.sh"
    fake_nan_r.write_text("#!/bin/sh\necho 'stat=NaN b=19/8192 p_exact=NaN p_spa=NaN'\n", encoding="utf-8")
    fake_nan_r.chmod(0o755)
    env_nan = dict(env)
    env_nan["QUICKMAFFS_REQUIRE_R"] = "1"
    env_nan["RSCRIPT_BIN"] = str(fake_nan_r)
    p_nan = subprocess.run(
        [sys.executable, "-OB", str(REPO_ROOT / "audits" / "verify_receipt_10_multiome_v5.py")],
        env=env_nan,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_nan.returncode != 0

    # 3. verify_all_receipts harness fails closed with QUICKMAFFS_REQUIRE_R=1 when RSCRIPT_BIN is missing
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    import audits.verify_all_receipts as v5_har

    monkeypatch.setenv("QUICKMAFFS_REQUIRE_R", "1")
    monkeypatch.setenv("RSCRIPT_BIN", "/nonexistent/missing/Rscript")
    r10_res = v5_har.run_receipt_script_v5(
        "receipt_10_multiome_v5",
        "audits/verify_receipt_10_multiome_v5.py",
        require_r=True,
    )
    assert r10_res["passed"] is False
    assert r10_res["r_verified"] is False
    assert r10_res["returncode"] != 0

    # Also verify run_all() propagates require_r=True and fails closed when receipt_10 fails
    monkeypatch.setattr(
        v5_har,
        "RECEIPT_SCRIPTS",
        (("receipt_10_multiome_v5", "audits/verify_receipt_10_multiome_v5.py"),),
    )
    summary = v5_har.run_all(skip_build=True, require_r=True)
    assert summary["all_passed"] is False
    assert summary["status"] == "FAIL"
    assert summary["require_r"] is True
    assert summary["receipts"][0]["passed"] is False
    assert summary["receipts"][0]["r_verified"] is False
    assert summary["quickmaffs_verify"]["passed"] is True
    assert summary["quickmaffs_verify"]["scipy_blocked"] is True
    assert summary["quickmaffs_verify"]["gates_passed"] == 21


# =============================================================================
# 8. Defect 8 (Readability QA): pyproject.toml, CITATION.cff, CI Hygiene
# =============================================================================


def test_package_metadata_and_ci_hygiene() -> None:
    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_txt = ci_path.read_text(encoding="utf-8") if ci_path.is_file() else None

    checked: list[tuple[str, str]] = [("pyproject.toml", pyproject_txt), ("CITATION.cff", citation_txt)]
    if ci_txt is not None:
        checked.append(("ci.yml", ci_txt))
    for name, txt in checked:
        assert "\u2014" not in txt, f"em-dash found in {name}"
        assert "\u2013" not in txt, f"en-dash found in {name}"

    if tomllib is not None:
        proj = tomllib.loads(pyproject_txt)["project"]
        assert proj["authors"] == [{"name": "Ben Kamholtz"}]
        assert all("scipy" not in d.lower() for d in proj["dependencies"])
        opt = proj["optional-dependencies"]
        assert any("h5py" in d.lower() for d in opt["streaming"])
        assert any("h5py" in d.lower() for d in opt["singlecell"])
        assert all("scipy" not in d.lower() for d in opt["singlecell"])
        assert all("scipy" not in d.lower() for d in opt["junctions"])
        assert all("scipy" not in d.lower() for d in opt["streaming"])
        assert any("scipy" in d.lower() for d in opt["dev"])
        assert any("scipy" in d.lower() for d in opt["bench"])
        assert any("scipy" in d.lower() for d in opt["scipy"])
    else:  # Python 3.10 fallback
        assert 'name = "Ben Kamholtz"' in pyproject_txt
        assert "h5py>=3.8" in pyproject_txt

    assert "supports biological replicate clustering (CR2)" in citation_txt
    assert "enforces biological replicate clustering" not in citation_txt
    if ci_txt is not None:
        assert "verify_zero_scipy.json" in ci_txt
        assert "h5py" in ci_txt
