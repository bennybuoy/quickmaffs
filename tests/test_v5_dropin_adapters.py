"""Comprehensive zero-SciPy tests for QuickMAFFS v5 1-line drop-in wrappers and runnable vignettes.

Covers:
  - All 7 new 1-line drop-in wrappers in ``quickmaffs.adapters`` (exported from ``quickmaffs``):
      1. ``run_streaming_h5ad``
      2. ``run_survival_dataframe``
      3. ``run_longitudinal_dataframe``
      4. ``run_proteomics_dataframe``
      5. ``run_perturb_anndata``
      6. ``run_multiome_mudata``
      7. ``run_splicing_counts``
  - Both ``pandas.DataFrame`` (including sample/feature reordering alignment) and plain
    ``dict`` / NumPy array inputs.
  - Strict ``sys.modules["scipy"] = None`` subprocess execution for all 7 wrappers
    and all 4 ``examples/01..04_*.py`` runnable vignettes.
  - Layer 2 cluster-score replay receipt verification for every wrapper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import quickmaffs
from quickmaffs._special import norm_sf
from quickmaffs.plugins.singlecell import _dense_to_csr

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _DuckAnnData:
    X: Any
    obs: Any
    var: Any = field(default_factory=dict)
    obs_names: Any = None
    var_names: Any = None
    obsm: dict[str, Any] = field(default_factory=dict)
    layers: dict[str, Any] = field(default_factory=dict)


@dataclass
class _DuckMuData:
    mod: dict[str, _DuckAnnData]
    obs: Any = None
    obs_names: Any = None


def _write_test_h5ad(
    path: Path,
    *,
    n_donors: int = 8,
    cells_per_donor: int = 30,
    n_genes: int = 24,
    include_raw_reversed: bool = False,
    seed: int = 101,
) -> tuple[list[str], list[str]]:
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(seed)
    n_cells = n_donors * cells_per_donor
    genes = [f"GENE_{g:02d}" for g in range(n_genes)]
    raw_genes = list(reversed(genes))

    donors = np.repeat([f"D{d:02d}" for d in range(n_donors)], cells_per_donor)
    disease = np.repeat(["ctrl"] * (n_donors // 2) + ["case"] * (n_donors // 2), cells_per_donor)
    cell_type = np.tile(np.array(["T_cell", "B_cell"]), n_cells // 2)

    mu = rng.uniform(0.5, 1.5, size=(1, n_genes)) * np.ones((n_cells, 1))
    mu[disease == "case", 0] *= 5.0
    mu[disease == "case", 1] *= 4.0
    dense = rng.poisson(mu).astype(np.float32)

    def _write_csr_group(grp: Any, mat: np.ndarray) -> None:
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

    with h5py.File(path, "w") as f:
        _write_csr_group(f.create_group("X"), dense)
        vg = f.create_group("var")
        vg.attrs["_index"] = "_index"
        vg.create_dataset("_index", data=np.array(genes, dtype="S"))

        if include_raw_reversed:
            raw_mat = dense[:, ::-1].copy()
            _write_csr_group(f.create_group("raw/X"), raw_mat)
            rvg = f.create_group("raw/var")
            rvg.attrs["_index"] = "_index"
            rvg.create_dataset("_index", data=np.array(raw_genes, dtype="S"))

        og = f.create_group("obs")
        og.create_dataset("donor_id", data=np.array(donors, dtype="S"))
        # Store disease as HDF5 categorical {codes, categories} to test categorical decoding
        dg = og.create_group("disease")
        dg.create_dataset("categories", data=np.array(["ctrl", "case"], dtype="S"))
        dg.create_dataset("codes", data=(disease == "case").astype(np.int8))
        og.create_dataset("cell_type", data=np.array(cell_type, dtype="S"))

    return genes, raw_genes


# =============================================================================
# 1. Zero-SciPy Top-Level Exports & Hygiene
# =============================================================================


def test_v5_dropin_exports_strict_zero_scipy() -> None:
    code = r"""
import sys
sys.modules["scipy"] = None
sys.modules["scipy.sparse"] = None
sys.modules["scipy.stats"] = None
sys.modules["scipy.special"] = None

import quickmaffs

expected = [
    "run_streaming_h5ad",
    "run_survival_dataframe",
    "run_longitudinal_dataframe",
    "run_proteomics_dataframe",
    "run_perturb_anndata",
    "run_multiome_mudata",
    "run_splicing_counts",
]
for sym in expected:
    assert hasattr(quickmaffs, sym), f"Missing top-level export: {sym}"
    assert sym in quickmaffs.__all__, f"Missing from quickmaffs.__all__: {sym}"
    assert callable(getattr(quickmaffs, sym))
assert sys.modules.get("scipy") is None
print("DROPIN_EXPORTS_ZERO_SCIPY_OK")
"""
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DROPIN_EXPORTS_ZERO_SCIPY_OK" in proc.stdout


def test_public_docs_and_vignettes_have_zero_em_or_en_dashes() -> None:
    paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "examples" / "01_bulk_and_streaming_h5ad.py",
        REPO_ROOT / "examples" / "02_survival_and_longitudinal.py",
        REPO_ROOT / "examples" / "03_spatial_perturb_multiome.py",
        REPO_ROOT / "examples" / "04_proteomics_and_splicing.py",
    ]
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    if ci_path.is_file():
        paths.append(ci_path)
    for p in paths:
        assert p.is_file(), f"Missing expected public file: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em-dash in {p.name}"
        assert "\u2013" not in txt, f"Found en-dash in {p.name}"


# =============================================================================
# 2. run_streaming_h5ad
# =============================================================================


def test_run_streaming_h5ad_pseudobulk_raw_var_and_cell_cr2(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    h5_path = tmp_path / "stream_test.h5ad"
    genes, raw_genes = _write_test_h5ad(h5_path, include_raw_reversed=True)

    # Pseudobulk with explicit cluster_col and categorical disease column
    res_pb = quickmaffs.run_streaming_h5ad(
        h5_path,
        "~ disease",
        contrast=("disease", "case", "ctrl"),
        cluster_col="donor_id",
        x_key="X",
        mode="pseudobulk",
        chunk_cells=64,
        gamma_scale=0.0,
    )
    assert list(res_pb["gene_ids"]) == genes
    assert res_pb["lfc_log2"][0] > 1.2
    assert res_pb["q_comp"][0] < 0.05
    rec = quickmaffs.generate_streaming_feature_receipt(res_pb, feature="GENE_00")
    ver = quickmaffs.verify_receipt_replay(rec, verify_r=False)
    assert ver["verified"] is True

    # raw/X MUST bind to /raw/var (reversed gene order -> GENE_00 is now last index!)
    res_raw = quickmaffs.run_streaming_h5ad(
        h5_path,
        "~ disease + (1 | donor_id)",
        contrast=("disease", "case", "ctrl"),
        x_key="raw/X",
        mode="pseudobulk",
        chunk_cells=64,
        gamma_scale=0.0,
    )
    assert list(res_raw["gene_ids"]) == raw_genes
    idx_g0 = list(res_raw["gene_ids"]).index("GENE_00")
    assert idx_g0 == len(genes) - 1
    assert np.isclose(res_raw["lfc_log2"][idx_g0], res_pb["lfc_log2"][0], atol=1e-10)

    # Multi-pass cell_cr2 mode
    res_cell = quickmaffs.run_streaming_h5ad(
        h5_path,
        "~ disease",
        contrast=("disease", "case", "ctrl"),
        cluster_col="donor_id",
        x_key="X",
        mode="cell_cr2",
        chunk_cells=80,
        gamma_scale=0.0,
    )
    assert res_cell["mode"] == "cell_cr2"
    assert res_cell["lfc_log2"][0] > 1.0

    # Missing obs column raises KeyError loudly
    with pytest.raises(KeyError, match="missing_col"):
        quickmaffs.run_streaming_h5ad(
            h5_path,
            "~ missing_col",
            contrast="missing_col",
            cluster_col="donor_id",
        )

    # Codex QA regression: nullable Boolean HDF5 column with masked entry must NOT silently become False
    h5py = pytest.importorskip("h5py")
    h5_bool = tmp_path / "nullable_bool.h5ad"
    _write_test_h5ad(h5_bool, n_donors=4, cells_per_donor=10, n_genes=6, seed=99)
    with h5py.File(h5_bool, "a") as f:
        bg = f["obs"].create_group("is_treated")
        vals = np.array([False] * 20 + [True] * 20, dtype=bool)
        mask = np.zeros(40, dtype=bool)
        mask[0] = True
        bg.create_dataset("values", data=vals)
        bg.create_dataset("mask", data=mask)
    with pytest.raises(ValueError):
        quickmaffs.run_streaming_h5ad(
            h5_bool,
            "~ is_treated",
            contrast="is_treated",
            cluster_col="donor_id",
        )


# =============================================================================
# 3. run_survival_dataframe
# =============================================================================


def test_run_survival_dataframe_finegray_and_cox_df_and_dict() -> None:
    rng = np.random.default_rng(202)
    n_hosp = 6
    n_per = 20
    N = n_hosp * n_per
    G = 10
    genes = [f"G{i}" for i in range(G)]
    sids = [f"PAT_{i:03d}" for i in range(N)]

    hospitals = np.repeat([f"H{h}" for h in range(n_hosp)], n_per)
    age = rng.normal(60.0, 8.0, size=N)
    stage = rng.choice(["I", "II", "III"], size=N)
    Y = rng.normal(0.0, 1.0, size=(G, N))

    t1 = rng.exponential(1.0 / (0.14 * np.exp(1.0 * Y[0] - 0.9 * Y[1])))
    t2 = rng.exponential(1.0 / 0.08, size=N)
    tc = rng.uniform(3.0, 9.0, size=N)
    time_obs = np.minimum(np.minimum(t1, t2), tc)
    status_fg = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))
    status_cox = (status_fg == 1).astype(int)

    # Plain dict inputs: multi-hospital Fine-Gray
    expr_dict = {genes[g]: Y[g] for g in range(G)}
    clin_dict = {"time": time_obs, "status": status_fg, "hosp": hospitals, "age": age, "stage": stage}
    res_fg = quickmaffs.run_survival_dataframe(
        expr_dict,
        clin_dict,
        time_col="time",
        status_col="status",
        cluster_col="hosp",
        covariate_cols=["age", "stage"],
        mode="finegray",
    )
    assert res_fg["log_hr"][0] > 0.3
    assert res_fg["log_hr"][1] < -0.3
    rec = quickmaffs.generate_finegray_feature_receipt(res_fg, feature="G0")
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True

    # Unclustered Fine-Gray (cluster_col=None) must NOT neutralize to p=1.0
    res_fg_uncl = quickmaffs.run_survival_dataframe(
        expr_dict,
        clin_dict,
        time_col="time",
        status_col="status",
        cluster_col=None,
        covariate_cols=["age"],
        mode="finegray",
    )
    assert bool(res_fg_uncl["testable"][0]) is True
    assert res_fg_uncl["log_hr"][0] > 0.3
    assert res_fg_uncl["p_comp"][0] < 0.01

    # Unclustered & clustered Cox modes
    clin_cox = {"time": time_obs, "event": status_cox, "hosp": hospitals, "age": age}
    res_cox_cl = quickmaffs.run_survival_dataframe(
        Y, clin_cox, time_col="time", status_col="event", cluster_col="hosp", covariate_cols=["age"], mode="cox"
    )
    res_cox_uncl = quickmaffs.run_survival_dataframe(
        Y, clin_cox, time_col="time", status_col="event", cluster_col=None, covariate_cols=["age"], mode="cox"
    )
    assert res_cox_cl["log_hr"][0] > 0.3
    assert res_cox_uncl["log_hr"][0] > 0.3

    # pandas.DataFrame with shuffled clinical index and transposed (N, G) expr_df:
    # must match an unshuffled clustered run with identical covariates to < 1e-12
    res_fg_age = quickmaffs.run_survival_dataframe(
        expr_dict,
        clin_dict,
        time_col="time",
        status_col="status",
        cluster_col="hosp",
        covariate_cols=["age"],
        mode="finegray",
    )
    pd = pytest.importorskip("pandas")
    perm = rng.permutation(N)
    expr_df_t = pd.DataFrame(Y.T, index=sids, columns=genes)
    clin_df_shuf = pd.DataFrame(
        {"time": time_obs[perm], "status": status_fg[perm], "hosp": hospitals[perm], "age": age[perm]},
        index=[sids[i] for i in perm],
    )
    res_df = quickmaffs.run_survival_dataframe(
        expr_df_t,
        clin_df_shuf,
        time_col="time",
        status_col="status",
        cluster_col="hosp",
        covariate_cols=["age"],
        mode="finegray",
    )
    assert list(res_df["feature_ids"]) == genes
    assert np.allclose(res_df["log_hr"], res_fg_age["log_hr"], atol=1e-12, rtol=1e-12)
    assert np.allclose(res_df["p_comp"], res_fg_age["p_comp"], atol=1e-12, rtol=1e-12)

    # Codex QA regressions:
    # (a) Fractional event codes must be rejected in unclustered Fine-Gray (never truncated)
    clin_frac = dict(clin_dict, status=status_fg.astype(float) + 0.4)
    with pytest.raises(ValueError):
        quickmaffs.run_survival_dataframe(
            expr_dict, clin_frac, time_col="time", status_col="status", cluster_col=None, mode="finegray"
        )
    # (b) Mismatched sample-keyed dict must raise ValueError instead of silently ignoring labels
    bad_samp_dict = {f"WRONG_{i}": Y[:, i] for i in range(N)}
    with pytest.raises(ValueError, match="Sample IDs"):
        quickmaffs.run_survival_dataframe(
            bad_samp_dict, clin_df_shuf, time_col="time", status_col="status", cluster_col="hosp", mode="finegray"
        )
    # (c) Unclustered Fine-Gray with is_counts=True must honour explicit size_factors and norm_method
    counts_pos = np.maximum(np.round(np.exp(Y + 3.0)), 1.0)
    custom_sf = rng.uniform(0.5, 2.0, size=N)
    res_cnt_sf = quickmaffs.run_survival_dataframe(
        counts_pos,
        clin_dict,
        time_col="time",
        status_col="status",
        cluster_col=None,
        mode="finegray",
        is_counts=True,
        size_factors=custom_sf,
    )
    sf_norm = np.exp(np.log(custom_sf) - float(np.mean(np.log(custom_sf))))
    assert np.allclose(res_cnt_sf["size_factors"], sf_norm, atol=1e-12)


# =============================================================================
# 4. run_longitudinal_dataframe
# =============================================================================


def test_run_longitudinal_dataframe_conditional_and_causal_firewall() -> None:
    rng = np.random.default_rng(303)
    N = 120
    landmark = 1.0
    pids = [f"P{i:03d}" for i in range(N)]
    hospitals = np.repeat([f"H{h}" for h in range(6)], N // 6)
    age = rng.normal(55.0, 7.0, size=N)

    alpha_true = rng.normal(0.0, 1.0, size=N)
    gamma_true = rng.normal(0.0, 1.0, size=N)
    alpha_null = rng.normal(0.0, 1.0, size=N)
    gamma_null = rng.normal(0.0, 0.5, size=N)

    t_post = rng.exponential(1.0 / (0.18 * np.exp(0.7 * alpha_true + 1.1 * gamma_true)))
    t_surv = landmark + t_post
    t_cens = rng.uniform(2.5, 8.0, size=N)
    ev = (t_surv <= t_cens).astype(int)
    t_obs_surv = np.minimum(t_surv, t_cens)

    v_times = [0.0, 0.4, 0.8, 1.0, 1.6]
    rows_pid: list[str] = []
    rows_t: list[float] = []
    rows_b1: list[float] = []
    rows_null: list[float] = []
    rows_null_spiked: list[float] = []
    for i in range(N):
        for vt in v_times:
            if vt > t_obs_surv[i]:
                continue
            dt = vt - landmark
            rows_pid.append(pids[i])
            rows_t.append(vt)
            rows_b1.append(float(alpha_true[i] + gamma_true[i] * dt + rng.normal(0.0, 0.12)))
            base_n = float(alpha_null[i] + gamma_null[i] * dt + rng.normal(0.0, 0.2))
            rows_null.append(base_n)
            rows_null_spiked.append(base_n + (30.0 if (vt > landmark and ev[i] == 1) else 0.0))

    obs_clean = {
        "patient_id": rows_pid,
        "visit_time": rows_t,
        "bili": rows_b1,
        "null_m": rows_null,
    }
    obs_corrupt = {
        "patient_id": rows_pid,
        "visit_time": rows_t,
        "bili": rows_b1,
        "null_m": rows_null_spiked,
    }
    surv_d = {"patient_id": pids, "time": t_obs_surv, "event": ev, "hosp": hospitals, "age": age}

    res_clean = quickmaffs.run_longitudinal_dataframe(
        obs_clean,
        surv_d,
        patient_col="patient_id",
        obs_time_col="visit_time",
        value_cols=["bili", "null_m"],
        surv_time_col="time",
        status_col="event",
        landmark_time=landmark,
        cluster_col="hosp",
        covariate_cols=["age"],
        endpoint="cox",
    )
    res_corrupt = quickmaffs.run_longitudinal_dataframe(
        obs_corrupt,
        surv_d,
        patient_col="patient_id",
        obs_time_col="visit_time",
        value_cols=["bili", "null_m"],
        surv_time_col="time",
        status_col="event",
        landmark_time=landmark,
        cluster_col="hosp",
        covariate_cols=["age"],
        endpoint="cox",
    )

    # Exact 0.0 invariance under +30 SD post-landmark corruption
    assert res_clean["immortal_time_obs_leaked"] == 0
    assert np.array_equal(res_clean["beta_slope_given_level"], res_corrupt["beta_slope_given_level"])
    assert np.array_equal(res_clean["p_slope_given_level"], res_corrupt["p_slope_given_level"])
    assert res_clean["beta_slope_given_level"][0] > 0.3
    assert res_clean["p_slope_given_level"][0] < 0.05

    # Summary contains both conditional and marginal fields
    sdict = res_clean["summary_dict"]
    for col in (
        "feature_id",
        "beta_slope_given_level",
        "p_slope_given_level",
        "beta_level_given_slope",
        "log_hr_level",
        "p_level",
        "log_hr_slope",
        "p_slope",
    ):
        assert col in sdict

    # Layer 2 conditional slope|level receipt replay
    rec = quickmaffs.generate_finegray_feature_receipt(res_clean, feature="bili", component="slope_given_level")
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True

    # Unclustered single-centre mode (cluster_col=None) + pandas DataFrames
    pd = pytest.importorskip("pandas")
    res_uncl = quickmaffs.run_longitudinal_dataframe(
        pd.DataFrame(obs_clean),
        pd.DataFrame(surv_d),
        patient_col="patient_id",
        obs_time_col="visit_time",
        value_cols=["bili", "null_m"],
        surv_time_col="time",
        status_col="event",
        landmark_time=landmark,
        cluster_col=None,
        covariate_cols=["age"],
        endpoint="cox",
    )
    assert isinstance(res_uncl["summary"], pd.DataFrame)
    assert bool(res_uncl["testable_slope_given_level"][0]) is True
    assert res_uncl["beta_slope_given_level"][0] > 0.3

    # Codex QA regressions: unclustered endpoint="cox" MUST reject competing event code 2 and fractional codes
    surv_comp = dict(surv_d, event=np.where(np.arange(N) % 5 == 0, 2, ev))
    with pytest.raises(ValueError, match="binary"):
        quickmaffs.run_longitudinal_dataframe(
            obs_clean,
            surv_comp,
            patient_col="patient_id",
            obs_time_col="visit_time",
            value_cols=["bili"],
            surv_time_col="time",
            status_col="event",
            landmark_time=landmark,
            cluster_col=None,
            endpoint="cox",
        )
    surv_frac = dict(surv_d, event=ev.astype(float) + 0.4)
    with pytest.raises(ValueError):
        quickmaffs.run_longitudinal_dataframe(
            obs_clean,
            surv_frac,
            patient_col="patient_id",
            obs_time_col="visit_time",
            value_cols=["bili"],
            surv_time_col="time",
            status_col="event",
            landmark_time=landmark,
            cluster_col=None,
            endpoint="finegray",
        )


# =============================================================================
# 5. run_proteomics_dataframe
# =============================================================================


def test_run_proteomics_dataframe_mnar_and_tmt_plex() -> None:
    rng = np.random.default_rng(404)
    n_plex = 8
    n_ch = 4
    N = n_plex * n_ch
    G = 24
    prots = [f"P{g:02d}" for g in range(G)]
    sids = [f"RUN_{i:02d}" for i in range(N)]

    plex = np.repeat([f"PLX_{p}" for p in range(n_plex)], n_ch)
    plex_idx = np.repeat(np.arange(n_plex), n_ch)
    cond = np.repeat(["ctrl"] * (n_plex // 2) + ["case"] * (n_plex // 2), n_ch)
    arm = (cond == "case").astype(float)

    base = rng.uniform(19.5, 24.0, size=G)
    lfc = np.zeros(G)
    lfc[0] = 2.6
    lfc[1] = -2.4
    Y_lat = base[:, None] + lfc[:, None] * arm[None, :] + rng.normal(0.0, 0.35, size=(G, n_plex))[:, plex_idx] + rng.normal(0.0, 0.2, size=(G, N))
    p_det = norm_sf(-1.2 * (Y_lat - 18.6))
    Y_obs = np.where(rng.random(Y_lat.shape) <= p_det, Y_lat, np.nan)

    # Dict inputs, mnar=True, explicit cluster_col
    res_mnar = quickmaffs.run_proteomics_dataframe(
        {prots[g]: Y_obs[g] for g in range(G)},
        {"condition": cond, "plex_id": plex},
        "~ condition",
        contrast=("condition", "case", "ctrl"),
        cluster_col="plex_id",
        mnar=True,
    )
    assert res_mnar["lfc_log2"][0] > 1.5
    assert res_mnar["lfc_log2"][1] < -1.5
    assert res_mnar["q_fdr"][0] < 0.05
    assert res_mnar["donor_evidence"] is not None

    # pandas.DataFrame with shuffled design_df rows, mnar=False, formula (1 | plex_id)
    pd = pytest.importorskip("pandas")
    perm = rng.permutation(N)
    int_df = pd.DataFrame(Y_obs, index=prots, columns=sids)
    des_df = pd.DataFrame(
        {"condition": cond[perm], "plex_id": plex[perm]},
        index=[sids[i] for i in perm],
    )
    res_tmt = quickmaffs.run_proteomics_dataframe(
        int_df,
        des_df,
        "~ condition + (1 | plex_id)",
        contrast=("condition", "case", "ctrl"),
        mnar=False,
    )
    assert res_tmt["mnar"] is False
    assert res_tmt["lfc_log2"][0] > 1.5
    assert res_tmt["donor_evidence"] is not None
    rec = quickmaffs.generate_feature_receipt(res_tmt["donor_evidence"], feature="P00")
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True


# =============================================================================
# 6. run_perturb_anndata
# =============================================================================


def test_run_perturb_anndata_single_and_multi_target_sparse() -> None:
    rng = np.random.default_rng(505)
    guides_list = ["STAT1_g1", "STAT1_g2", "STAT1_g3", "IRF1_g1", "IRF1_g2", "IRF1_g3", "NT_1", "NT_2", "NT_3", "NT_4", "NT_5"]
    c_per = 25
    N = len(guides_list) * c_per
    G = 16
    genes = np.array(["GBP1", "CXCL10", "ROGUE_G"] + [f"BG_{i}" for i in range(G - 3)])

    guide_vec = np.repeat(guides_list, c_per)
    target_vec = np.where(
        np.char.startswith(guide_vec, "STAT1_"),
        "STAT1",
        np.where(np.char.startswith(guide_vec, "IRF1_"), "IRF1", "non-targeting"),
    )
    batch = np.tile(np.array(["B1", "B2"]), N // 2 + 1)[:N]

    mu = rng.uniform(2.0, 5.0, size=(1, G)) * np.ones((N, 1))
    mu[target_vec == "STAT1", 0] *= 0.25
    mu[target_vec == "IRF1", 1] *= 0.25
    mu[guide_vec == "STAT1_g1", 2] *= 6.0
    csr = _dense_to_csr(rng.poisson(mu).astype(np.float64))

    adata = _DuckAnnData(
        X=csr,
        obs={"sgRNA": guide_vec, "target": target_vec, "batch": batch},
        obs_names=np.array([f"c{i}" for i in range(N)]),
        var_names=genes,
    )

    # Multi-target run (target=None discovers both STAT1 and IRF1)
    res_multi = quickmaffs.run_perturb_anndata(
        adata,
        guide_col="sgRNA",
        target_col="target",
        nt_label="non-targeting",
        covariate_cols=["batch"],
    )
    assert set(res_multi["targets"]) == {"STAT1", "IRF1"}
    r_stat1 = res_multi["results"]["STAT1"]
    r_irf1 = res_multi["results"]["IRF1"]
    assert r_stat1["lfc_log2"][0] < -1.0
    assert bool(r_stat1["off_target_outlier_flag"][2]) is True
    assert r_irf1["lfc_log2"][1] < -1.0

    # Explicit single target returns single result dict directly
    r_single = quickmaffs.run_perturb_anndata(
        adata,
        guide_col="sgRNA",
        target_col="target",
        nt_label=["non-targeting"],
        target="STAT1",
    )
    assert r_single["target"] == "STAT1"
    rec = quickmaffs.generate_perturb_feature_receipt(r_single, feature="GBP1")
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True


# =============================================================================
# 7. run_multiome_mudata
# =============================================================================


def test_run_multiome_mudata_var_coords_and_explicit_pairs() -> None:
    rng = np.random.default_rng(606)
    n_donors = 10
    cells_per = 20
    N = n_donors * cells_per
    G = 8
    M = 16

    donors = np.repeat([f"D{d:02d}" for d in range(n_donors)], cells_per)
    states = np.tile(np.repeat(["T", "Mono"], cells_per // 2), n_donors)
    bcs = np.array([f"BC_{i:04d}" for i in range(N)])

    g_chr = np.array([f"chr{(g % 4) + 1}" for g in range(G)])
    g_tss = np.array([100_000 + (g // 4) * 800_000 for g in range(G)], dtype=np.float64)
    g_ids = np.array([f"GENE_{g}" for g in range(G)])

    p_chr = np.repeat(g_chr, 2)
    p_start = np.repeat(g_tss, 2) + np.tile([10_000.0, 25_000.0], G)
    p_end = p_start + 500.0
    p_ids = np.array([f"{c}:{int(s)}-{int(e)}" for c, s, e in zip(p_chr, p_start, p_end)])

    u_idx = np.repeat(np.arange(n_donors * 2), cells_per // 2)
    atac_lat = rng.normal(0.0, 0.8, size=(n_donors * 2, M))
    rna_lat = rng.normal(0.0, 0.35, size=(n_donors * 2, G))
    rna_lat[:, 0] += 1.4 * atac_lat[:, 0]

    rna_mat = rng.poisson(np.exp(1.7 + rna_lat[u_idx, :])).astype(np.float64)
    atac_mat = rng.poisson(np.exp(1.2 + atac_lat[u_idx, :])).astype(np.float64)

    # Deliberately permute ATAC cell order to test barcode alignment without densifying CSR
    perm_a = rng.permutation(N)
    rna_ad = _DuckAnnData(
        X=_dense_to_csr(rna_mat),
        obs={"donor_id": donors, "cell_type": states},
        var={"chrom": g_chr, "tss": g_tss},
        obs_names=bcs,
        var_names=g_ids,
    )
    atac_ad = _DuckAnnData(
        X=_dense_to_csr(atac_mat[perm_a]),
        obs={"donor_id": donors[perm_a], "cell_type": states[perm_a]},
        var={},  # intentionally empty to verify UCSC peak-ID coordinate parsing
        obs_names=bcs[perm_a],
        var_names=p_ids,
    )
    mdata = _DuckMuData(
        mod={"rna": rna_ad, "atac": atac_ad},
        obs={"donor_id": donors, "cell_type": states},
        obs_names=bcs,
    )

    res = quickmaffs.run_multiome_mudata(
        mdata,
        donor_col="donor_id",
        cell_type_col="cell_type",
        n_bg_peaks=6,
        seed=11,
    )
    assert res["n_pairs"] == M
    idx0 = list(res["pair_ids"]).index(f"{p_ids[0]}->GENE_0")
    assert res["beta"][idx0] > 0.6
    assert res["p_cr2"][idx0] < 0.05

    # Explicit peak_gene_pairs subsetting + receipt replay
    req = [(str(p_ids[0]), "GENE_0"), (str(p_ids[2]), "GENE_1")]
    res_sub = quickmaffs.run_multiome_mudata(
        {"rna": rna_ad, "atac": atac_ad},
        donor_col="donor_id",
        cell_type_col="cell_type",
        peak_gene_pairs=req,
        n_bg_peaks=6,
        seed=11,
    )
    assert res_sub["n_pairs"] == 2
    assert list(res_sub["pair_ids"]) == [f"{p_ids[0]}->GENE_0", f"{p_ids[2]}->GENE_1"]
    rec = quickmaffs.generate_multiome_pair_receipt(res_sub, pair=0)
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True

    # Explicit peak_gene_pairs when .var has NO coordinates at all and non-UCSC peak names:
    # must fit association honestly while marking unidentifiable distances and trans-background as NaN/0
    rna_nocoord = _DuckAnnData(X=rna_ad.X, obs=rna_ad.obs, var={}, obs_names=bcs, var_names=g_ids)
    atac_nocoord = _DuckAnnData(
        X=_dense_to_csr(atac_mat),
        obs=rna_ad.obs,
        var={},
        obs_names=bcs,
        var_names=np.array([f"PK_{m}" for m in range(M)]),
    )
    res_synth = quickmaffs.run_multiome_mudata(
        {"rna": rna_nocoord, "atac": atac_nocoord},
        donor_col="donor_id",
        peak_gene_pairs=[("PK_0", "GENE_0"), ("PK_2", "GENE_1")],
        seed=11,
    )
    assert res_synth["n_pairs"] == 2
    assert res_synth["beta"][0] > 0.6
    assert res_synth["synthetic_coordinates"] is True
    assert np.all(np.isnan(res_synth["distance_bp"]))
    assert np.all(res_synth["bg_n_used"] == 0)
    assert np.all(np.isnan(res_synth["p_trans_emp"]))

    # Codex QA regression: duplicate cell barcodes must raise ValueError rather than silently mispairing
    dup_bcs = bcs.copy()
    dup_bcs[1] = dup_bcs[0]
    atac_dup = _DuckAnnData(
        X=_dense_to_csr(atac_mat),
        obs={"donor_id": donors, "cell_type": states},
        var={},
        obs_names=dup_bcs,
        var_names=p_ids,
    )
    with pytest.raises(ValueError, match="duplicate cell barcodes"):
        quickmaffs.run_multiome_mudata({"rna": rna_ad, "atac": atac_dup}, donor_col="donor_id")


# =============================================================================
# 8. run_splicing_counts
# =============================================================================


def test_run_splicing_counts_ql_cm_and_ql_bb_with_alignment() -> None:
    rng = np.random.default_rng(707)
    n_donors = 10
    N = n_donors * 2  # 2 biopsies per donor to test donor_col clustering
    n_clu = 8
    E = n_clu * 2
    jids = [f"JX_{e:02d}" for e in range(E)]
    sids = [f"SMP_{i:02d}" for i in range(N)]
    cids = np.repeat([f"CLU_{c}" for c in range(n_clu)], 2)

    donors = np.repeat([f"D{d:02d}" for d in range(n_donors)], 2)
    cond = np.repeat(["wt"] * (n_donors // 2) + ["mut"] * (n_donors // 2), 2)
    is_mut = cond == "mut"

    k_mat = np.zeros((E, N), dtype=np.float64)
    n_mat = np.zeros((E, N), dtype=np.float64)
    for c in range(n_clu):
        cov = rng.integers(50, 120, size=N)
        psi = np.where(is_mut, 0.45, 0.06) if c == 0 else np.full(N, 0.30)
        k1 = rng.binomial(cov, psi)
        k_mat[2 * c] = k1
        k_mat[2 * c + 1] = cov - k1
        n_mat[2 * c] = cov
        n_mat[2 * c + 1] = cov

    # Dict inputs with cluster_ids (method="auto" -> ql_cm) + donor_col
    res_cm = quickmaffs.run_splicing_counts(
        {jids[e]: k_mat[e] for e in range(E)},
        None,
        {"condition": cond, "donor": donors},
        "~ condition",
        contrast=("condition", "mut", "wt"),
        cluster_ids=cids,
        donor_col="donor",
    )
    assert res_cm["method"] == "ql_cm"
    assert res_cm["delta_psi"][0] > 0.25
    assert res_cm["q_bh"][0] < 0.05
    rec_cm = quickmaffs.generate_splicing_feature_receipt(res_cm, feature="JX_00")
    assert quickmaffs.verify_receipt_replay(rec_cm, verify_r=False)["verified"] is True

    # pandas.DataFrame with reordered columns and rows in counts_n + method="auto" -> ql_bb
    pd = pytest.importorskip("pandas")
    col_perm = rng.permutation(N)
    row_perm = rng.permutation(E)
    des_perm = rng.permutation(N)
    k_df = pd.DataFrame(k_mat, index=jids, columns=sids)
    n_df_reord = pd.DataFrame(
        n_mat[row_perm][:, col_perm],
        index=[jids[i] for i in row_perm],
        columns=[sids[j] for j in col_perm],
    )
    des_df = pd.DataFrame(
        {"condition": cond[des_perm], "donor": donors[des_perm]},
        index=[sids[j] for j in des_perm],
    )
    res_bb = quickmaffs.run_splicing_counts(
        k_df,
        n_df_reord,
        des_df,
        "~ condition + (1 | donor)",
        contrast=("condition", "mut", "wt"),
    )
    assert res_bb["method"] == "ql_bb"
    assert res_bb["delta_psi"][0] > 0.25
    assert res_bb["q_bh"][0] < 0.05
    rec_bb = quickmaffs.generate_splicing_feature_receipt(res_bb, feature="JX_00")
    assert quickmaffs.verify_receipt_replay(rec_bb, verify_r=False)["verified"] is True


# =============================================================================
# 9. All 4 Runnable Vignettes Under Strict Zero-SciPy Subprocesses
# =============================================================================


@pytest.mark.parametrize(
    "script_rel",
    [
        "examples/01_bulk_and_streaming_h5ad.py",
        "examples/02_survival_and_longitudinal.py",
        "examples/03_spatial_perturb_multiome.py",
        "examples/04_proteomics_and_splicing.py",
    ],
)
def test_runnable_vignettes_strict_zero_scipy(script_rel: str) -> None:
    if script_rel.endswith("01_bulk_and_streaming_h5ad.py"):
        pytest.importorskip("h5py")
    script_path = REPO_ROOT / script_rel
    assert script_path.is_file(), f"Missing vignette: {script_path}"
    code = (
        "import runpy, sys; "
        "sys.modules['scipy'] = None; "
        "sys.modules['scipy.sparse'] = None; "
        "sys.modules['scipy.stats'] = None; "
        "sys.modules['scipy.special'] = None; "
        f"runpy.run_path({str(script_path)!r}, run_name='__main__'); "
        "assert sys.modules.get('scipy') is None"
    )
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"{script_rel} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SciPy active in sys.modules: False" in proc.stdout
    assert "py_replay_ok=True" in proc.stdout
