"""Zero-SciPy regression tests for v1.0.0 field-feedback improvements:

1. Single-pass multi-contrast `run_de()` (2-D matrix and named mapping inputs,
   shared GLM + shared CR2 sandwich caches, Stage B Hodge refinement, IHW,
   PCA-BE, formula/DataFrame/AnnData adapters, and tidy `to_dataframe()`).
2. Top-level `testable` and `t_stat` keys plus `np.nan` untestable SEs
   (`se_comp_log2` / `se_total_log2`) at the `run_de()` and pseudobulk surface
   while preserving internal `fit["se_log2"] == 1e6` sentinel compatibility.
"""
from __future__ import annotations

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs import (
    design_from_formula,
    from_anndata,
    from_dataframe,
    run_de,
    run_de_anndata,
    to_dataframe,
)
from quickmaffs.plugins.singlecell import fit_singlecell_cr2


def _sim_multiarm_counts(
    *,
    seed: int = 202601,
    G: int = 80,
    n_per_arm: int = 6,
    n_arms: int = 3,
    n_clusters: int | None = None,
    asymmetric_arm1: bool = False,
):
    rng = np.random.default_rng(seed)
    N = n_per_arm * n_arms
    arms = np.repeat(np.arange(n_arms, dtype=np.int64), n_per_arm)
    X = np.zeros((N, n_arms), dtype=np.float64)
    for k in range(n_arms):
        X[arms == k, k] = 1.0

    base = rng.uniform(3.0, 6.0, size=G)
    beta = np.zeros((G, n_arms), dtype=np.float64)
    beta[:, 0] = base
    beta[:, 1] = base
    beta[:, 2] = base
    if asymmetric_arm1:
        # 35% strongly up-regulated genes in arm 1 -> induces real compositional shift
        n_up = int(0.35 * G)
        beta[:n_up, 1] += 1.6
    else:
        n_de = min(12, G // 3)
        beta[:n_de, 1] += rng.choice([-1.2, 1.2], size=n_de)
        beta[n_de : 2 * n_de, 2] += rng.choice([-1.1, 1.1], size=n_de)

    clusters = None
    cl_eff = np.zeros((G, N), dtype=np.float64)
    if n_clusters is not None:
        # Assign clusters nested within arms (P clusters total, P/n_arms per arm)
        p_per_arm = n_clusters // n_arms
        assert p_per_arm >= 2
        clusters = np.empty(N, dtype=np.int64)
        cid = 0
        for k in range(n_arms):
            idx_k = np.flatnonzero(arms == k)
            for j, pos in enumerate(idx_k):
                clusters[pos] = cid + (j % p_per_arm)
            cid += p_per_arm
        u_cl = rng.normal(0.0, 0.2, size=(G, cid))
        cl_eff = u_cl[:, clusters]

    lib_log = rng.normal(0.0, 0.25, size=N)
    lib_log -= lib_log.mean()
    eta = beta @ X.T + cl_eff + lib_log[None, :]
    mu = np.exp(eta)
    phi = rng.uniform(0.08, 0.25, size=(G, 1))
    r = 1.0 / phi
    p = r / (r + mu)
    Y = rng.negative_binomial(r, p).astype(np.float64)
    return Y, X, arms, clusters


def _assert_contrast_parity(
    single: dict,
    multi_one: dict,
    *,
    rtol: float = 2e-2,
    atol: float = 1e-2,
    med_atol: float = 1.5e-3,
    lfc_atol: float = 1e-11,
):
    assert np.array_equal(single["testable"], multi_one["testable"])
    np.testing.assert_allclose(
        multi_one["lfc_log2"],
        single["lfc_log2"],
        rtol=min(rtol, lfc_atol) if lfc_atol < 1e-6 else rtol,
        atol=lfc_atol,
        equal_nan=True,
        err_msg="Mismatch on key 'lfc_log2'",
    )
    for key in (
        "lfc_shrunk_log2",
        "se_comp_log2",
        "se_total_log2",
        "t_stat",
        "df_eff",
        "p_comp",
        "q_comp",
        "p_scale",
        "q_scale",
        "s_value",
        "lfsr",
        "gamma_star",
    ):
        a = np.asarray(multi_one[key], dtype=np.float64)
        b = np.asarray(single[key], dtype=np.float64)
        np.testing.assert_allclose(
            a,
            b,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"Mismatch on key {key!r}",
        )
        fin = np.isfinite(a) & np.isfinite(b)
        if np.any(fin) and key in ("se_comp_log2", "se_total_log2", "p_comp", "p_scale", "q_comp", "q_scale"):
            assert float(np.median(np.abs(a[fin] - b[fin]))) <= med_atol, (
                f"Median mismatch on {key!r}: {float(np.median(np.abs(a[fin] - b[fin]))):.3e} > {med_atol:.3e}"
            )
    assert np.isclose(float(multi_one["gamma_scale"]), float(single["gamma_scale"]), rtol=rtol, atol=atol)


def test_multicontrast_run_de_exact_parity_hc2_and_cr2():
    """Multi-contrast run_de() matches looping single-contrast run_de() (exact at c_huber=inf, tight at c_huber=1.8)."""
    # 1. Unclustered HC2 with 3 arms, 3 pairwise contrasts, explicit & pooled groups
    Y, X, arms, _ = _sim_multiarm_counts(seed=101, G=60, n_per_arm=5, n_arms=3)
    # Inject one all-zero gene and one empty-arm gene to test untestable NaN parity
    Y[0, :] = 0.0
    Y[1, arms == 1] = 0.0
    Y[1, arms != 1] = 25.0

    C = np.array(
        [
            [-1.0, 1.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    c_dict = {"B_vs_A": C[0], "C_vs_A": C[1], "C_vs_B": C[2]}

    # 1a. Exact machine-precision parity at c_huber=np.inf (HC2)
    res_inf_m = run_de(Y, X, contrasts=c_dict, groups=arms, c_huber=np.inf, eb_small_n_threshold=0.0, gamma_scale=0.25)
    for r, nm in enumerate(res_inf_m["contrast_names"]):
        res_inf_s = run_de(Y, X, C[r], groups=arms, c_huber=np.inf, eb_small_n_threshold=0.0, gamma_scale=0.25)
        _assert_contrast_parity(
            res_inf_s, res_inf_m["contrasts"][nm], rtol=1e-7, atol=1e-9, med_atol=1e-10, lfc_atol=1e-11
        )

    # 1b. Exact cache invariance: multi-contrast Q=3 matches Q=1 multi-contrast to < 1e-13!
    res_m1 = run_de(Y, X, contrasts={"C_vs_A": C[1]}, groups=arms, gamma_scale=0.25)
    res_m3 = run_de(Y, X, contrasts=c_dict, groups=arms, gamma_scale=0.25)
    _assert_contrast_parity(
        res_m1["contrasts"]["C_vs_A"],
        res_m3["contrasts"]["C_vs_A"],
        rtol=1e-12,
        atol=1e-13,
        med_atol=1e-14,
        lfc_atol=1e-14,
    )

    # 1c. Default Huber (c_huber=1.8): exact lfc_log2 parity + tight CR2/HC2 parity across group modes
    for grp_arg in (arms, "pooled", None):
        res_m = run_de(Y, X, contrasts=c_dict, groups=grp_arg, gamma_scale=0.25)
        res_m_arr = run_de(Y, X, C, groups=grp_arg, gamma_scale=0.25)
        assert res_m["mode"] == "multi_contrast"
        assert res_m["contrast_names"] == ["B_vs_A", "C_vs_A", "C_vs_B"]
        assert res_m_arr["contrast_names"] == ["contrast_0", "contrast_1", "contrast_2"]
        assert res_m["lfc_log2"].shape == (60, 3)
        assert res_m["testable"].shape == (60, 3)
        assert res_m["gamma_scale"].shape == (3,)
        np.testing.assert_allclose(res_m["p_scale"], res_m_arr["p_scale"], rtol=0.0, atol=0.0, equal_nan=True)

        for r, nm in enumerate(res_m["contrast_names"]):
            res_s = run_de(Y, X, C[r], groups=grp_arg, gamma_scale=0.25)
            _assert_contrast_parity(res_s, res_m["contrasts"][nm])
            np.testing.assert_allclose(
                res_m["se_comp_log2"][:, r], res_s["se_comp_log2"], rtol=2e-2, atol=1e-2, equal_nan=True
            )
            np.testing.assert_allclose(
                res_m["q_scale"][:, r], res_s["q_scale"], rtol=2e-2, atol=1e-2, equal_nan=True
            )

    # 2. Clustered Bell-McCaffrey CR2 (12 clusters across 3 arms, 4 clusters/arm, 2 obs/cluster)
    Yc, Xc, armsc, clc = _sim_multiarm_counts(seed=202, G=50, n_per_arm=8, n_arms=3, n_clusters=12)
    res_mc_inf = run_de(
        Yc, Xc, contrasts=c_dict, groups=armsc, clusters=clc, c_huber=np.inf, eb_small_n_threshold=0.0, gamma_scale=0.2
    )
    for r, nm in enumerate(res_mc_inf["contrast_names"]):
        res_sc_inf = run_de(
            Yc, Xc, C[r], groups=armsc, clusters=clc, c_huber=np.inf, eb_small_n_threshold=0.0, gamma_scale=0.2
        )
        _assert_contrast_parity(
            res_sc_inf, res_mc_inf["contrasts"][nm], rtol=1e-7, atol=1e-9, med_atol=1e-10, lfc_atol=1e-11
        )

    res_mc = run_de(Yc, Xc, contrasts=c_dict, groups=armsc, clusters=clc, gamma_scale=0.2)
    for r, nm in enumerate(res_mc["contrast_names"]):
        res_sc = run_de(Yc, Xc, C[r], groups=armsc, clusters=clc, gamma_scale=0.2)
        _assert_contrast_parity(res_sc, res_mc["contrasts"][nm])


def test_multicontrast_hodge_ash_ihw_and_pooled_hodge_fix():
    """Exact parity for norm_method='hodge' + shrinkage='ash' + fdr_method='ihw' (incl. Stage B refit & pooled groups)."""
    Y, X, arms, _ = _sim_multiarm_counts(seed=303, G=90, n_per_arm=6, n_arms=3, asymmetric_arm1=True)
    c_dict = {
        "asym_1_vs_0": np.array([-1.0, 1.0, 0.0]),
        "null_2_vs_0": np.array([-1.0, 0.0, 1.0]),
    }

    # Test BOTH group-specific and groups="pooled" (exercises latent groups_effective KeyError fix!)
    for grp_arg in (arms, "pooled"):
        res_m = run_de(
            Y,
            X,
            contrasts=c_dict,
            groups=grp_arg,
            norm_method="hodge",
            shrinkage="ash",
            fdr_method="ihw",
            gamma_scale=0.1,
        )
        for nm, c_vec in c_dict.items():
            res_s = run_de(
                Y,
                X,
                c_vec,
                groups=grp_arg,
                norm_method="hodge",
                shrinkage="ash",
                fdr_method="ihw",
                gamma_scale=0.1,
            )
            _assert_contrast_parity(res_s, res_m["contrasts"][nm], rtol=5e-3, atol=5e-3, lfc_atol=1e-4)
            assert res_m["contrasts"][nm]["hodge_gauge"] is not None
            assert np.isclose(
                float(res_m["contrasts"][nm]["hodge_gauge"]["gamma_hodge_log2"]),
                float(res_s["hodge_gauge"]["gamma_hodge_log2"]),
                rtol=5e-3,
                atol=5e-4,
            )


def test_multicontrast_pca_be_q1_zero_contrast_and_empty_genes():
    """Verify add_pca_be (with/without negative controls), Q=1 consistency, zero row, and G=0."""
    Y, X, arms, _ = _sim_multiarm_counts(seed=404, G=70, n_per_arm=6, n_arms=3)
    # Inject a strong latent batch factor orthogonal to arm
    rng = np.random.default_rng(405)
    batch = np.tile(np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]), 3)
    load = rng.normal(0.0, 0.8, size=70)
    load[:20] = 0.0  # first 20 genes act as negative controls
    Y_b = np.round(Y * np.exp(np.outer(load, batch))).astype(np.float64)
    nc = np.zeros(70, dtype=bool)
    nc[:20] = True
    C = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float64)

    res_pca = run_de(Y_b, X, contrasts=C, groups=arms, add_pca_be=True)
    assert res_pca["pca_be"] is not None
    assert res_pca["lfc_log2"].shape == (70, 2)
    assert np.all(np.isfinite(res_pca["p_comp"][res_pca["testable"]]))

    res_pca_nc = run_de(
        Y_b, X, contrasts=C, groups=arms, add_pca_be=True, negative_control_mask=nc
    )
    assert res_pca_nc["pca_be"] is not None
    assert res_pca_nc["lfc_log2"].shape == (70, 2)

    # Q=1 via contrasts= stays in multi_contrast mode and matches single-contrast identically
    res_q1 = run_de(Y, X, contrasts={"only": C[0]}, groups=arms)
    res_s0 = run_de(Y, X, C[0], groups=arms)
    assert res_q1["mode"] == "multi_contrast"
    assert res_q1["lfc_log2"].shape == (70, 1)
    _assert_contrast_parity(res_s0, res_q1["contrasts"]["only"])

    # Mix one zero contrast row with a valid contrast row
    C_mix = np.vstack([C[0], np.zeros(3, dtype=np.float64)])
    res_mix = run_de(Y, X, contrasts={"valid": C_mix[0], "zero": C_mix[1]}, groups=arms)
    z_out = res_mix["contrasts"]["zero"]
    assert not np.any(z_out["testable"])
    assert np.all(np.isnan(z_out["se_comp_log2"]))
    assert np.all(np.isnan(z_out["se_total_log2"]))
    assert np.all(z_out["p_comp"] == 1.0)
    assert np.all(z_out["q_comp"] == 1.0)
    assert np.all(z_out["s_value"] == 0.5)
    assert np.all(z_out["lfsr"] == 0.5)
    assert np.all(z_out["gamma_star"] == 0.0)
    _assert_contrast_parity(res_s0, res_mix["contrasts"]["valid"])

    # Empty 0-gene count matrix
    res_empty = run_de(np.empty((0, X.shape[0]), dtype=np.float64), X, contrasts=C)
    assert res_empty["mode"] == "multi_contrast"
    assert res_empty["lfc_log2"].shape == (0, 2)
    assert res_empty["testable"].shape == (0, 2)


def test_untestable_nan_se_and_top_level_testable_across_run_de_and_pseudobulk():
    """Untestable rows report testable=False at top level and np.nan for se_comp_log2/se_total_log2."""
    rng = np.random.default_rng(505)
    # 1. n=1 arm (unreplicated) -> every gene untestable, SEs must be NaN, internal fit keeps 1e6
    G = 25
    X_n1 = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    Y_n1 = rng.poisson(20.0, size=(G, 4)).astype(np.float64)
    res_n1 = run_de(Y_n1, X_n1, np.array([0.0, 1.0]), gamma_scale=0.25)
    assert "testable" in res_n1 and "t_stat" in res_n1
    assert not np.any(res_n1["testable"])
    assert np.all(np.isnan(res_n1["se_comp_log2"]))
    assert np.all(np.isnan(res_n1["se_total_log2"]))
    # Internal fit sentinel preserved for verify Gate 2 / low-level callers
    assert np.all(res_n1["fit"]["se_log2"] == 1e6)

    # 2. Mix of valid, all-zero, and invalid-input (NaN) rows
    Y, X, arms, _ = _sim_multiarm_counts(seed=506, G=30, n_per_arm=5, n_arms=3)
    Y[0, :] = 0.0
    Y[1, 0] = np.nan
    res_mix = run_de(Y, X, np.array([-1.0, 1.0, 0.0]), groups=arms)
    assert bool(res_mix["testable"][0]) is False
    assert bool(res_mix["testable"][1]) is False
    assert np.isnan(res_mix["se_comp_log2"][0]) and np.isnan(res_mix["se_total_log2"][0])
    assert np.isnan(res_mix["se_comp_log2"][1]) and np.isnan(res_mix["se_total_log2"][1])
    assert np.isnan(res_mix["p_comp"][1]) and np.isnan(res_mix["t_stat"][1])
    assert float(res_mix["p_comp"][0]) == 1.0 and float(res_mix["t_stat"][0]) == 0.0
    # Valid testable rows must all have finite positive SEs (no 1e6 leakage anywhere!)
    t_mask = res_mix["testable"]
    assert int(np.sum(t_mask)) >= 20
    assert np.all(np.isfinite(res_mix["se_comp_log2"][t_mask]))
    assert np.all(np.isfinite(res_mix["se_total_log2"][t_mask]))
    assert np.all(res_mix["se_comp_log2"][t_mask] < 1e3)
    assert np.all(np.isnan(res_mix["se_comp_log2"][~t_mask]))
    assert np.all(np.isnan(res_mix["se_total_log2"][~t_mask]))

    # 3. Pseudobulk unreplicated_pb=True (2 donors: 1 ctrl vs 1 trt)
    n_cells = 40
    donors = np.array(["d0"] * 20 + ["d1"] * 20)
    cond = np.array([0.0] * 20 + [1.0] * 20)
    X_sc = np.column_stack([np.ones(n_cells), cond])
    Y_sc = rng.poisson(5.0, size=(20, n_cells)).astype(np.float64)
    res_pb = fit_singlecell_cr2(
        Y_sc, X_sc, np.array([0.0, 1.0]), clusters=donors, mode="pseudobulk"
    )
    assert not np.any(res_pb["testable"])
    assert np.all(np.isnan(res_pb["se_comp_log2"]))
    assert np.all(np.isnan(res_pb["se_total_log2"]))
    assert np.all(res_pb["t_stat"] == 0.0)
    assert np.all(res_pb["lfsr"] == 0.5)
    assert np.all(res_pb["fit"]["se_log2"] == 1e6)


def test_formula_adapters_and_to_dataframe_multicontrast():
    """Verify design_from_formula, from_dataframe, from_anndata, run_de_anndata, and to_dataframe."""
    pd = pytest.importorskip("pandas")
    Y, _, arms, _ = _sim_multiarm_counts(seed=606, G=40, n_per_arm=5, n_arms=3)
    Y[0, :] = 0.0
    labels = np.array(["A", "B", "C"])[arms]
    sample_ids = [f"S{i:02d}" for i in range(Y.shape[1])]
    gene_ids = [f"GENE_{g:03d}" for g in range(Y.shape[0])]
    df_counts = pd.DataFrame(Y, index=gene_ids, columns=sample_ids)
    meta = pd.DataFrame({"grp": labels}, index=sample_ids)

    c_specs = {"B_vs_A": ("grp", "B", "A"), "C_vs_A": ("grp", "C", "A"), "C_vs_B": ("grp", "C", "B")}

    des = design_from_formula("~ 0 + grp", meta, contrasts=c_specs)
    assert des["contrast_vector"] is None
    assert list(des["contrasts"].keys()) == ["B_vs_A", "C_vs_A", "C_vs_B"]

    inp = from_dataframe(df_counts, meta, "~ 0 + grp", contrasts=c_specs)
    res = run_de(inp["counts"], inp["X"], contrasts=inp["contrasts"], gamma_scale=0.2)

    # Full long tidy DataFrame
    tbl_all = to_dataframe(res, feature_ids=inp["feature_ids"])
    assert len(tbl_all) == 40 * 3
    assert list(tbl_all.columns[:2]) == ["contrast", "feature_id"]
    assert list(tbl_all["contrast"].unique()) == ["B_vs_A", "C_vs_A", "C_vs_B"]
    assert "lfsr" in tbl_all.columns
    # Row 0 (all-zero gene) untestable with NaN SE across every contrast
    zero_rows = tbl_all[tbl_all["feature_id"] == "GENE_000"]
    assert len(zero_rows) == 3
    assert not bool(zero_rows["testable"].any())
    assert bool(zero_rows["se"].isna().all())
    assert bool(zero_rows["se_comp_log2"].isna().all())

    # Single-contrast extraction by name and by index
    tbl_b = to_dataframe(res, feature_ids=inp["feature_ids"], contrast="B_vs_A")
    tbl_0 = to_dataframe(res, feature_ids=inp["feature_ids"], contrast=0)
    assert len(tbl_b) == 40
    assert "contrast" not in tbl_b.columns
    np.testing.assert_allclose(tbl_b["pvalue"].to_numpy(), tbl_0["pvalue"].to_numpy(), equal_nan=True)

    # Duck-typed AnnData dense multi-contrast + sparse rejection
    class _DuckAnnData:
        def __init__(self, X_mat, obs_df, var_names, obs_names):
            self.X = X_mat
            self.obs = obs_df
            self.var_names = var_names
            self.obs_names = obs_names

    adata = _DuckAnnData(Y.T, meta, gene_ids, sample_ids)
    ad_inp = from_anndata(adata, "~ 0 + grp", contrasts=c_specs)
    assert list(ad_inp["contrasts"].keys()) == ["B_vs_A", "C_vs_A", "C_vs_B"]
    res_ad = run_de_anndata(adata, "~ 0 + grp", contrasts=c_specs, gamma_scale=0.2)
    assert res_ad["mode"] == "multi_contrast"
    tbl_ad = to_dataframe(res_ad, contrast="C_vs_B")
    assert list(tbl_ad["feature_id"][:3]) == ["GENE_000", "GENE_001", "GENE_002"]

    with pytest.raises(ValueError, match="dense count matrices"):
        run_de_anndata(adata, "~ 0 + grp", contrasts=c_specs, singlecell_mode="manifold")


def test_multicontrast_validation_errors():
    """Fail fast with actionable errors on bad multi-contrast inputs."""
    Y, X, _, _ = _sim_multiarm_counts(seed=707, G=15, n_per_arm=4, n_arms=3)
    c0 = np.array([-1.0, 1.0, 0.0])
    C = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="not both"):
        run_de(Y, X, contrast=c0, contrasts=C)
    with pytest.raises(ValueError, match="Must provide"):
        run_de(Y, X)
    with pytest.raises(ValueError, match="Transpose with contrasts.T"):
        run_de(Y, X, contrasts=C.T)  # (F=3, Q=2) transposed mistake
    with pytest.raises(ValueError, match="must not be empty"):
        run_de(Y, X, contrasts={})
    with pytest.raises(ValueError, match="finite"):
        run_de(Y, X, contrasts={"bad": np.array([1.0, np.nan, 0.0])})
    with pytest.raises(ValueError, match="subpopulation"):
        run_de(Y, X, contrasts=C, case_mask=np.ones(X.shape[0], dtype=bool))
    with pytest.raises(ValueError, match="permutation calibration"):
        run_de(Y, X, contrasts=C, n_perm_cert=5)
    with pytest.raises(ValueError, match="lfc_threshold=0.0"):
        run_de(Y, X, contrasts=C, shrinkage="ash", lfc_threshold=0.5)

    # Multi-contrast to_dataframe selector errors
    res_m = run_de(Y, X, contrasts={"a": C[0], "b": C[1]})
    with pytest.raises(KeyError, match="Unknown contrast"):
        to_dataframe(res_m, contrast="missing")
    with pytest.raises(IndexError, match="out of range"):
        to_dataframe(res_m, contrast=9)

    res_s = run_de(Y, X, c0)
    with pytest.raises(ValueError, match="multi-contrast"):
        to_dataframe(res_s, contrast="a")


# ---------------------------------------------------------------------------
# Field-Feedback Round 1 Regression Suite (Astra P1-1..P2-9 + Carbon audits)
# ---------------------------------------------------------------------------


def test_r1_p1_1_failed_firth_not_testable_in_multicontrast_and_omnibus():
    """P1-1: Unconverged Firth fits stay untestable/neutral in single, multi, and q>=2 omnibus (Python & C++)."""
    from quickmaffs.multicontrast import run_multicontrast_cr2
    from quickmaffs.native_backend import native_available

    # Astra's exact reproducer: final Firth step ~1.34e-4 > 1e-6 -> firth_converged=False
    Y_bad = np.array([[216.0, 729.0, 27.0, 125.0, 729.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    # Converged separated gene (must stay testable=True!)
    Y_ok = np.array([[30.0, 35.0, 28.0, 32.0, 31.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    X = np.eye(2).repeat(5, axis=0)
    c = np.array([-1.0, 1.0])

    backends = ["python", "native"] if native_available() else ["python"]
    for bk in backends:
        kw = dict(
            groups="pooled",
            use_sample_weights=False,
            size_factors=np.ones(10),
            backend=bk,
            fast_moments=False,
            eb_mode="upward_safe",
        )
        s = run_de(Y_bad, X, c, **kw)
        m = run_de(Y_bad, X, contrasts=[c, -c], **kw)
        assert bool(s["fit"]["firth_converged"][0]) is False
        assert bool(m["fit"]["firth_converged"][0]) is False
        assert bool(s["testable"][0]) is False
        assert not np.any(m["testable"])
        assert np.all(m["p_comp"] == 1.0)
        assert np.all(m["q_scale"] == 1.0)
        assert np.all(m["t_stat"] == 0.0)
        assert np.all(m["lfc_log2"] == 0.0)
        assert np.all(np.isnan(m["se_comp_log2"]))
        assert np.all(np.isnan(m["se_total_log2"]))

        # Converged separated gene must remain testable in both single and multi
        s_ok = run_de(Y_ok, X, c, **kw)
        m_ok = run_de(Y_ok, X, contrasts=[c, -c], **kw)
        assert bool(s_ok["fit"]["firth_converged"][0]) is True
        assert bool(m_ok["fit"]["firth_converged"][0]) is True
        assert bool(s_ok["testable"][0]) is True
        assert bool(m_ok["testable"][0, 0]) is True
        assert bool(m_ok["testable"][0, 1]) is True
        _assert_contrast_parity(s_ok, m_ok["contrasts"]["contrast_0"], rtol=1e-6, atol=1e-8)

        # q >= 2 omnibus test must NOT leak Wald T2 for an unconverged Firth gene
        X3 = np.eye(3).repeat(5, axis=0)
        Y3 = np.array(
            [
                [216.0, 729.0, 27.0, 125.0, 729.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 31.0, 29.0, 32.0, 28.0],
                [30.0, 35.0, 28.0, 32.0, 31.0, 32.0, 29.0, 33.0, 31.0, 30.0, 30.0, 31.0, 29.0, 32.0, 28.0],
            ],
            dtype=np.float64,
        )
        C3 = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
        mc3 = run_multicontrast_cr2(
            Y3,
            X3,
            C3,
            groups="pooled",
            use_sample_weights=False,
            size_factors=np.ones(15),
            backend=bk,
            fast_moments=False,
        )
        assert bool(mc3["fit"]["firth_converged"][0]) is False
        assert bool(mc3["testable"][0]) is False
        assert float(mc3["F_stat"][0]) == 0.0
        assert float(mc3["p_omnibus"][0]) == 1.0
        assert not np.any(mc3["contrast_testable"][0])
        assert bool(mc3["testable"][1]) is True


def test_r1_p1_2_pca_be_contrast_order_and_nonestimable_invariance():
    """P1-2: PCA-BE is strictly invariant to contrast row order and ignores non-estimable sibling rows."""
    # Astra's exact reproducer
    a, b, d, z = [(-1.0) ** (np.arange(32) // (2**k)) for k in range(4)]
    X = np.c_[np.ones(32), a, b, b + 0.2 * d]
    C = np.eye(4)[[1, 2]]
    Y = np.exp(5.0 + np.tile(z - d, (60, 1))).round()
    kw = dict(
        add_pca_be=True,
        size_factors=np.ones(32),
        negative_control_mask=np.ones(60, dtype=bool),
    )

    r1 = run_de(Y, X, contrasts=C, **kw)
    r2 = run_de(Y, X, contrasts=C[::-1], **kw)
    assert int(r1["pca_be"]["k_selected"]) == int(r2["pca_be"]["k_selected"])
    np.testing.assert_allclose(r1["p_comp"][:, 0], r2["p_comp"][:, 1], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(r1["p_comp"][:, 1], r2["p_comp"][:, 0], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(r1["lfc_log2"][:, 0], r2["lfc_log2"][:, 1], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(r1["lfc_log2"][:, 1], r2["lfc_log2"][:, 0], rtol=1e-12, atol=1e-13, equal_nan=True)

    # Adding a non-estimable contrast row on a rank-deficient design must not contaminate PCA-BE
    X_dup = np.c_[X, X[:, 1]]  # col 4 duplicates col 1 -> [0, 1, 0, 0, 0] is non-estimable
    C_ok = np.array([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    C_with_bad = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_ok = run_de(Y, X_dup, contrasts=C_ok, **kw)
    r_bad = run_de(Y, X_dup, contrasts=C_with_bad, **kw)
    assert int(r_ok["pca_be"]["k_selected"]) == int(r_bad["pca_be"]["k_selected"])
    np.testing.assert_allclose(r_ok["p_comp"][:, 0], r_bad["p_comp"][:, 0], rtol=1e-12, atol=1e-13, equal_nan=True)
    assert not np.any(r_bad["testable"][:, 1])


def test_r1_p1_3_balanced_and_per_gene_exact_copies():
    """P1-3: Balanced whole-panel copies, reused fit copies, and per-gene mixed copies match exact reduced inference."""
    from quickmaffs.multicontrast import run_multicontrast_cr2

    # 1. Astra's exact balanced whole-panel copy reproducer
    Y = np.random.default_rng(0).poisson(20, (200, 10)).astype(np.float64)
    X = np.eye(2).repeat(5, axis=0)
    C = np.array([[-1.0, 1.0], [1.0, -1.0]], dtype=np.float64)

    def _eval(k: int):
        return run_de(
            Y.repeat(k, axis=1),
            X.repeat(k, axis=0),
            contrasts=C,
            clusters=np.arange(10 * k) // k,
            size_factors=np.ones(10 * k),
            groups="pooled",
            c_huber=np.inf,
            use_sample_weights=False,
        )

    r1 = _eval(1)
    r2 = _eval(2)
    r3 = _eval(3)
    for rk in (r2, r3):
        assert np.array_equal(r1["testable"], rk["testable"])
        for key in ("lfc_log2", "se_comp_log2", "df_eff", "p_comp", "q_comp", "t_stat"):
            np.testing.assert_allclose(
                rk[key], r1[key], rtol=1e-11, atol=1e-12, equal_nan=True, err_msg=f"Copy drift on {key}"
            )

    # 2. Pre-fitted `fit=` reuse on balanced copies matches k=1
    mc1 = run_multicontrast_cr2(
        Y, X, C, clusters=np.arange(10), size_factors=np.ones(10),
        groups="pooled", c_huber=np.inf, use_sample_weights=False, fast_moments=True,
    )
    mc2_fit = run_multicontrast_cr2(
        Y.repeat(2, axis=1), X.repeat(2, axis=0), C,
        clusters=np.arange(20) // 2, size_factors=np.ones(20),
        groups="pooled", c_huber=np.inf, use_sample_weights=False, fast_moments=True,
        fit=r2["fit"],
    )
    np.testing.assert_allclose(mc2_fit["contrast_p_raw"], mc1["contrast_p_raw"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(mc2_fit["contrast_se_log2"], mc1["contrast_se_log2"], rtol=1e-11, atol=1e-12)
    assert mc2_fit["mu"].shape == (200, 20)
    assert mc2_fit["sample_weights"].shape == (20,)

    # 3. Per-gene mixed copies: gene 0 has distinct within-cluster counts, genes 1..199 have exact 2x copies,
    #    plus one separated gene inside the 2x-copied layout!
    Y_pg = Y.repeat(2, axis=1).copy()
    Y_pg[0, 0] = 23.0
    Y_pg[0, 1] = 20.0
    Y_pg[2, 10:] = 0.0  # separated gene in arm 1 with exact 2x copies
    X2 = X.repeat(2, axis=0)
    cl2 = np.arange(20) // 2

    # 3a. Exact machine-precision parity on non-tied size factors (no integer quantile-edge tie flips)
    sf20 = np.random.default_rng(1).uniform(0.8, 1.2, size=10).repeat(2)
    s_pg = run_de(
        Y_pg, X2, C[0], clusters=cl2, size_factors=sf20,
        groups="pooled", c_huber=np.inf, use_sample_weights=False,
    )
    m_pg = run_de(
        Y_pg, X2, contrasts=[C[0], C[1]], clusters=cl2, size_factors=sf20,
        groups="pooled", c_huber=np.inf, use_sample_weights=False,
    )
    _assert_contrast_parity(
        s_pg, m_pg["contrasts"]["contrast_0"], rtol=1e-8, atol=1e-10, med_atol=1e-11, lfc_atol=1e-13
    )

    # 3b. Unit size factors (Carbon's exact Y_pg reproducer: old bug had max |dp_comp| = 8.93e-2!)
    s_pg1 = run_de(
        Y_pg, X2, C[0], clusters=cl2, size_factors=np.ones(20),
        groups="pooled", c_huber=np.inf, use_sample_weights=False,
    )
    m_pg1 = run_de(
        Y_pg, X2, contrasts=[C[0], C[1]], clusters=cl2, size_factors=np.ones(20),
        groups="pooled", c_huber=np.inf, use_sample_weights=False,
    )
    np.testing.assert_allclose(
        m_pg1["p_comp"][:, 0], s_pg1["p_comp"], rtol=5e-3, atol=2e-3, equal_nan=True
    )

    # Also check finite c_huber + matrix_eb on per-gene mixed copies
    s_pg_meb = run_de(
        Y_pg[:60], X2, C[0], clusters=cl2, size_factors=np.ones(20),
        groups="pooled", eb_mode="matrix_eb", use_sample_weights=False,
    )
    m_pg_meb = run_de(
        Y_pg[:60], X2, contrasts=[C[0]], clusters=cl2, size_factors=np.ones(20),
        groups="pooled", eb_mode="matrix_eb", use_sample_weights=False,
    )
    _assert_contrast_parity(s_pg_meb, m_pg_meb["contrasts"]["contrast_0"], rtol=2e-2, atol=2e-2)


def test_r1_p1_4_nonestimable_contrast_rows_do_not_contaminate_valid_contrasts():
    """P1-4: Non-estimable contrast rows do not degrade auto-groups or valid rows; omnibus stays untestable."""
    from quickmaffs.multicontrast import run_multicontrast_cr2

    # Astra's exact reproducer
    X = np.eye(3).repeat(4, axis=0)
    X = np.c_[X, X[:, 0]]
    Y = np.random.default_rng(42).poisson(10, (30, 12)).astype(np.float64)
    c = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.float64)
    c_bad = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    a = run_de(Y, X, contrasts=[c])
    b = run_de(Y, X, contrasts=[c, c_bad])
    assert a["fit"]["phi_group"].shape == (30, 3)
    assert b["fit"]["phi_group"].shape == (30, 3)
    assert np.array_equal(a["testable"][:, 0], b["testable"][:, 0])
    np.testing.assert_allclose(a["p_comp"][:, 0], b["p_comp"][:, 0], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(a["lfc_log2"][:, 0], b["lfc_log2"][:, 0], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(a["se_comp_log2"][:, 0], b["se_comp_log2"][:, 0], rtol=1e-12, atol=1e-13, equal_nan=True)

    # Invalid sibling row is cleanly untestable
    assert not np.any(b["testable"][:, 1])
    assert np.all(b["p_comp"][:, 1] == 1.0)
    assert np.all(np.isnan(b["se_comp_log2"][:, 1]))

    # Joint omnibus remains untestable when any nonzero contrast row is non-estimable
    mc_bad = run_multicontrast_cr2(Y, X, np.vstack([c, c_bad]))
    assert mc_bad["q_eff"] == 0
    assert not np.any(mc_bad["testable"])
    assert np.any(mc_bad["contrast_testable"][:, 0])
    assert not np.any(mc_bad["contrast_testable"][:, 1])

    # All-non-estimable contrast matrix must not crash and returns clean untestable results
    r_all_bad = run_de(Y, X, contrasts=[c_bad, -c_bad])
    assert not np.any(r_all_bad["testable"])
    assert np.all(np.isnan(r_all_bad["se_comp_log2"]))
    assert np.all(r_all_bad["p_comp"] == 1.0)


def test_r1_p1_5_hodge_stage_b_contrast_scale_invariance():
    """P1-5: Hodge Stage B refit, diagnostics, and p-values are invariant to arbitrary contrast scaling."""
    X = np.eye(3).repeat(6, axis=0)
    Y = np.random.default_rng(0).poisson(50, (60, 18)).astype(np.float64)
    c = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    scales = [1.0, 1e-4, 1e-12, 1e12]

    r = run_de(
        Y,
        X,
        contrasts=[s * c for s in scales],
        norm_method="hodge",
        groups="pooled",
        gamma_scale=0.0,
    )
    base = r["contrasts"]["contrast_0"]
    assert base["hodge_gauge"] is not None
    assert base["hodge_gauge"]["stage_b"] is not None

    for idx, s in enumerate(scales[1:], start=1):
        cur = r["contrasts"][f"contrast_{idx}"]
        assert cur["hodge_gauge"] is not None
        assert cur["hodge_gauge"]["stage_b"] is not None
        np.testing.assert_allclose(cur["p_comp"], base["p_comp"], rtol=1e-7, atol=1e-9, equal_nan=True)
        np.testing.assert_allclose(cur["p_scale"], base["p_scale"], rtol=1e-7, atol=1e-9, equal_nan=True)
        np.testing.assert_allclose(cur["t_stat"], base["t_stat"], rtol=1e-7, atol=1e-9, equal_nan=True)
        np.testing.assert_allclose(cur["df_eff"], base["df_eff"], rtol=1e-7, atol=1e-9, equal_nan=True)
        np.testing.assert_allclose(cur["lfc_log2"], s * base["lfc_log2"], rtol=1e-7, atol=1e-12 * s, equal_nan=True)
        np.testing.assert_allclose(
            cur["se_comp_log2"], s * base["se_comp_log2"], rtol=1e-7, atol=1e-12 * s, equal_nan=True
        )
        assert np.isclose(
            float(cur["hodge_gauge"]["gamma_hodge_log2"]),
            s * float(base["hodge_gauge"]["gamma_hodge_log2"]),
            rtol=1e-7,
        )
        assert np.isclose(
            float(cur["hodge_gauge"]["stage_b"]["delta_c"]),
            s * float(base["hodge_gauge"]["stage_b"]["delta_c"]),
            rtol=1e-7,
            atol=1e-12 * s,
        )

    # Single-contrast extreme scale matches single-contrast base to machine precision AND multi-contrast
    s_base = run_de(Y, X, c, norm_method="hodge", groups="pooled", gamma_scale=0.0)
    s_tiny = run_de(Y, X, 1e-12 * c, norm_method="hodge", groups="pooled", gamma_scale=0.0)
    assert s_tiny["hodge_gauge"] is not None and s_tiny["hodge_gauge"]["stage_b"] is not None
    np.testing.assert_allclose(s_tiny["p_comp"], s_base["p_comp"], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(s_tiny["t_stat"], s_base["t_stat"], rtol=1e-12, atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(
        s_tiny["p_comp"], r["contrasts"]["contrast_2"]["p_comp"], rtol=1e-3, atol=1e-4, equal_nan=True
    )


def test_r1_p1_6_hodge_stage_b_gauge_identifiability_rule():
    """P1-6: Stage B runs iff sum(l_unit)==0; non-centered contrasts skip Stage B with zero size-factor distortion."""
    X = np.eye(3).repeat(6, axis=0)
    Y = np.random.default_rng(0).poisson(50, (60, 18)).astype(np.float64)

    r = run_de(
        Y,
        X,
        contrasts={"arm0": np.array([1.0, 0.0, 0.0]), "sum_all": np.array([1.0, 1.0, 1.0])},
        norm_method="hodge",
        groups="pooled",
        gamma_scale=0.0,
    )
    r_arm0 = r["contrasts"]["arm0"]
    r_sum = r["contrasts"]["sum_all"]
    assert r_arm0["hodge_gauge"] is not None and r_arm0["hodge_gauge"]["stage_b"] is None
    assert r_sum["hodge_gauge"] is not None and r_sum["hodge_gauge"]["stage_b"] is None
    # Arm 0 baseline abundance must stay near log2(50) ~ 5.64 (not collapsed to 0 by fake size factors!)
    assert abs(float(np.median(r_arm0["lfc_log2"])) - np.log2(50.0)) < 0.2
    # Stage A covariance still propagates for [1, 0, 0], and vanishes for constant loading [1, 1, 1]
    assert float(r_arm0["hodge_gauge"]["var_stage_a_nat"]) > 0.0
    assert float(r_sum["hodge_gauge"]["var_stage_a_nat"]) < 1e-12

    # Unbalanced cell-means [-1, 1, 0] still has sum(l_unit) == 0 -> Stage B runs!
    X_unbal = np.vstack([np.tile([1, 0, 0], (4, 1)), np.tile([0, 1, 0], (8, 1)), np.tile([0, 0, 1], (6, 1))]).astype(float)
    r_unbal = run_de(
        Y, X_unbal, np.array([-1.0, 1.0, 0.0]), norm_method="hodge", groups="pooled", gamma_scale=0.0
    )
    assert r_unbal["hodge_gauge"] is not None and r_unbal["hodge_gauge"]["stage_b"] is not None

    # Treatment-coded + uncentered continuous covariate: slope runs Stage B, intercept skips Stage B
    rng = np.random.default_rng(7)
    trt = np.array([0.0] * 9 + [1.0] * 9)
    cov = rng.normal(10.0, 2.0, size=18)
    X_trt = np.column_stack([np.ones(18), trt, cov])
    r_trt = run_de(
        Y,
        X_trt,
        contrasts={"intercept": [1.0, 0.0, 0.0], "trt_slope": [0.0, 1.0, 0.0]},
        norm_method="hodge",
        groups="pooled",
        gamma_scale=0.0,
    )
    assert r_trt["contrasts"]["intercept"]["hodge_gauge"]["stage_b"] is None
    assert r_trt["contrasts"]["trt_slope"]["hodge_gauge"]["stage_b"] is not None


def test_r1_p2_7_p2_8_p2_9_cr2_boundary_neg_info_and_csr_memory():
    """P2-7/P2-8/P2-9: Unit-leverage boundary agreement, negative-info diagonal solver, and O(N) CSR memory."""
    import quickmaffs.huber_nb as h

    # P2-7: Astra's exact unit-leverage boundary reproducer
    X = np.eye(2).repeat(2, axis=0)
    c = np.array([1.0, 0.0])
    cl = np.array([0, 1, 2, 2])
    w = np.array([1.999998, 0.000002, 2.0, 2.0])
    u = np.ones(4)

    layout = h._build_cluster_csr_layout(cl, 3, X.shape[1])
    direct = h._cr2_single_gene_firth(X, c, cl, 3, w, u, w, cl_layout=layout)
    cache = h._cr2_single_gene_firth_prepare(X, layout, w, u)
    cached = h._cr2_single_gene_firth_from_cache(X, c, w, cache)
    direct_diag = h._cr2_single_gene_firth(X, c, cl, 3, w, u, w, cl_layout=layout, is_diag_X=True)
    cache_diag = h._cr2_single_gene_firth_prepare(X, layout, w, u, is_diag_X=True)
    cached_diag = h._cr2_single_gene_firth_from_cache(X, c, w, cache_diag)
    assert direct[0] is False
    assert cached[0] is False
    assert direct_diag[0] is False
    assert cached_diag[0] is False

    # Singleton low-rank boundary case (cl = [0, 1, 2, 3], P = 4) must also reject
    cl_sing = np.arange(4, dtype=np.int64)
    layout_s = h._build_cluster_csr_layout(cl_sing, 4, X.shape[1])
    assert h._cr2_single_gene_firth(X, c, cl_sing, 4, w, u, w, cl_layout=layout_s)[0] is False
    cache_s = h._cr2_single_gene_firth_prepare(X, layout_s, w, u)
    assert h._cr2_single_gene_firth_from_cache(X, c, w, cache_s)[0] is False

    # P2-8: Astra's exact negative-information diagonal separation reproducer
    args = (
        np.eye(2),
        np.array([1.0, 0.0]),
        np.zeros(2),
        np.array([1.0, 4.0]),
        np.zeros(2),
        np.zeros(2),
        np.array([1.0, -1.0]),
    )
    mu_diag, ok_diag = h._separation_null(*args, _is_diag_design=True)
    mu_dense, ok_dense = h._separation_null(*args, _is_diag_design=False)
    mu_batch, ok_batch = h._separation_null_diag_batch(
        args[0],
        args[1],
        args[2][None, :],
        args[3][None, :],
        args[4][None, :],
        args[5][None, :],
        args[6][None, :],
    )
    assert ok_diag and ok_dense and bool(ok_batch[0])
    np.testing.assert_allclose(mu_diag, mu_dense, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mu_batch[0], mu_dense, rtol=1e-12, atol=1e-12)

    # P2-9: Astra's skewed cluster layout must use O(N + P) memory (< 100 KB, vs ~9 MB padded)
    cl_skew = np.r_[np.zeros(1000, dtype=np.int64), np.arange(1, 1001, dtype=np.int64)]
    layout_skew = h._build_cluster_csr_layout(cl_skew, 1001, 4)

    def _total_nbytes(obj) -> int:
        if isinstance(obj, np.ndarray):
            return int(obj.nbytes)
        if isinstance(obj, dict):
            return sum(_total_nbytes(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(_total_nbytes(v) for v in obj)
        return 0

    assert _total_nbytes(layout_skew) < 100_000

    # Mixed cluster sizes (m=1, 2 <= m < F, m >= F): cached == direct parity
    rng = np.random.default_rng(99)
    F_mix = 5
    cl_mix = np.array([0, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4], dtype=np.int64)
    N_mix = cl_mix.size
    X_mix = rng.normal(size=(N_mix, F_mix))
    c_mix = rng.normal(size=F_mix)
    bw_mix = rng.uniform(0.5, 3.0, size=N_mix)
    u_mix = rng.normal(size=N_mix)
    mw_mix = rng.uniform(0.5, 3.0, size=N_mix)
    lay_mix = h._build_cluster_csr_layout(cl_mix, 5, F_mix)
    d_res = h._cr2_single_gene_firth(X_mix, c_mix, cl_mix, 5, bw_mix, u_mix, mw_mix, cl_layout=lay_mix)
    c_res = h._cr2_single_gene_firth_from_cache(
        X_mix, c_mix, mw_mix, h._cr2_single_gene_firth_prepare(X_mix, lay_mix, bw_mix, u_mix)
    )
    assert d_res[0] == c_res[0] is True
    np.testing.assert_allclose(d_res[1:], c_res[1:], rtol=1e-12, atol=1e-12)


def test_r1_carbon_to_dataframe_stat_consistency():
    """Carbon audit: to_dataframe() reports stat=0.0 on complete untestable rows and stat=NaN on invalid rows."""
    pytest.importorskip("pandas")
    Y, X, arms, _ = _sim_multiarm_counts(seed=808, G=30, n_per_arm=5, n_arms=3)
    Y[0, :] = 0.0  # complete untestable row
    Y[1, 0] = np.nan  # invalid-input row
    c_valid = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    c_zero = np.zeros(3, dtype=np.float64)

    for gs in (0.0, 0.25):
        # Single-contrast table
        res_s = run_de(Y, X, c_valid, groups=arms, gamma_scale=gs)
        df_s = to_dataframe(res_s)
        assert float(df_s.loc[0, "stat"]) == 0.0
        assert np.isnan(float(df_s.loc[0, "se"]))
        assert np.isnan(float(df_s.loc[1, "stat"]))

        # Stacked multi-contrast table mixing a valid contrast and an all-untestable zero contrast
        res_m = run_de(Y, X, contrasts={"valid": c_valid, "zero": c_zero}, groups=arms, gamma_scale=gs)
        df_m = to_dataframe(res_m)
        sub_v = df_m[df_m["contrast"] == "valid"].reset_index(drop=True)
        sub_z = df_m[df_m["contrast"] == "zero"].reset_index(drop=True)
        assert float(sub_v.loc[0, "stat"]) == 0.0
        assert float(sub_z.loc[0, "stat"]) == 0.0
        assert float(sub_z.loc[5, "stat"]) == 0.0
        assert np.isnan(float(sub_v.loc[1, "stat"]))
        assert np.isnan(float(sub_z.loc[1, "stat"]))


def test_r1_carbon_orthonormal_diagonal_separation_fast_path_parity():
    """Carbon speedup: orthonormal-diagonal X_od separation fast path matches dense X_work to < 1e-11."""
    from quickmaffs.multicontrast import run_multicontrast_cr2

    # Disjoint 6-arm clustered cell-means design (triggers X_od + _separation_null_diag_batch + is_diag_X=True)
    rng = np.random.default_rng(202606)
    n_arms = 6
    n_per_arm = 6
    N = n_arms * n_per_arm
    G = 40
    arms = np.repeat(np.arange(n_arms, dtype=np.int64), n_per_arm)
    X_cell = np.zeros((N, n_arms), dtype=np.float64)
    for k in range(n_arms):
        X_cell[arms == k, k] = 1.0
    # 3 clusters per arm (2 obs/cluster -> P=18)
    clusters = np.empty(N, dtype=np.int64)
    for k in range(n_arms):
        idx_k = np.flatnonzero(arms == k)
        for j, pos in enumerate(idx_k):
            clusters[pos] = 3 * k + (j % 3)

    Y = rng.negative_binomial(5.0, 5.0 / (5.0 + 35.0), size=(G, N)).astype(np.float64)
    # Inject several converged empty-arm separated genes across different arms
    for g_sep in range(8):
        empty_arm = g_sep % n_arms
        Y[g_sep, arms == empty_arm] = 0.0
        Y[g_sep, arms != empty_arm] = rng.poisson(40.0, size=int(np.sum(arms != empty_arm)))

    C = np.array(
        [
            [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Exact invertible non-diagonal reparameterization A -> X_dense = X_cell @ A has non-disjoint rows
    # so it takes the dense X_work separation path while representing the EXACT same model & contrasts!
    A = np.eye(n_arms, dtype=np.float64)
    A[:, 0] = 1.0  # treatment-coded column 0 (all rows have >= 1 or 2 nonzeros -> disables X_od!)
    X_dense = X_cell @ A
    C_dense = C @ A

    # Reuse the exact same transformed fit to isolate Step 2 + Step 4 separation fast-path parity cleanly!
    mc_od = run_multicontrast_cr2(
        Y, X_cell, C, groups=arms, clusters=clusters, size_factors=np.ones(N),
        c_huber=1.8, use_sample_weights=False, backend="python",
    )
    # Map fitted beta_cell to X_dense coordinates: X_cell @ beta_cell^T == X_dense @ beta_dense^T
    # => beta_dense = beta_cell @ A^{-T}
    fit_dense = dict(mc_od["fit"])
    fit_dense["beta"] = mc_od["beta"] @ np.linalg.inv(A).T
    mc_dense = run_multicontrast_cr2(
        Y, X_dense, C_dense, groups=arms, clusters=clusters, size_factors=np.ones(N),
        c_huber=1.8, use_sample_weights=False, backend="python", fit=fit_dense,
    )

    assert np.array_equal(mc_od["contrast_testable"], mc_dense["contrast_testable"])
    assert np.any(mc_od["contrast_testable"][:8])  # separated genes actually evaluated!
    for key in (
        "contrast_lfc_log2",
        "contrast_se_log2",
        "contrast_t_stat",
        "contrast_df_eff",
        "contrast_p_raw",
        "F_stat",
        "df2",
        "p_omnibus",
    ):
        np.testing.assert_allclose(
            mc_od[key],
            mc_dense[key],
            rtol=1e-11,
            atol=1e-11,
            equal_nan=True,
            err_msg=f"X_od fast-path drift on {key}",
        )


# ---------------------------------------------------------------------------
# Field-Feedback Round 2 Regression Suite (Astra R2 #1..#6 + Carbon R2 audits)
# ---------------------------------------------------------------------------


def test_r2_1_post_firth_is_separated_flip_and_quasi_sep_parity():
    """R2-1: Exported is_separated prevents both failed-Firth leaks and valid quasi-separated gene drops."""
    from quickmaffs.multicontrast import run_multicontrast_cr2
    from quickmaffs.native_backend import native_available

    # 1. Astra R2 #1 exact reproducer (converged=True, firth_converged=False, post-Firth pv<=12)
    Y = np.array(
        [
            [343.0, 343.0, 27.0, 343.0, 8.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [343.0, 125.0, 512.0, 1.0, 27.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    X = np.c_[np.ones(10), np.r_[np.linspace(0.0, 1.0, 6), [3.0] * 4]]
    c = np.array([0.0, 1.0], dtype=np.float64)

    backends = ["python", "native"] if native_available() else ["python"]
    for bk in backends:
        kw = dict(
            groups="pooled",
            use_sample_weights=False,
            size_factors=np.ones(10),
            backend=bk,
            fast_moments=False,
            eb_mode="upward_safe",
        )
        s = run_de(Y, X, c, **kw)
        m = run_de(Y, X, contrasts=[c, -c], **kw)
        mc = run_multicontrast_cr2(Y, X, np.vstack([c, -c]), **{k: v for k, v in kw.items() if k != "eb_mode"})

        # Gene 0 is quasi-separated and Firth-converged (post-Firth pv drops <= 12):
        # exported is_separated keeps exact profile-deviance parity (~5.35e-6 vs wrong Wald ~0.0165)
        # AND preserves testability even if pre-Firth IRLS converged[0] was False (Carbon 16S taxon-60 case)!
        assert bool(s["fit"]["is_separated"][0]) is True
        assert bool(m["fit"]["is_separated"][0]) is True
        assert bool(s["fit"]["firth_converged"][0]) is True
        assert bool(s["testable"][0]) is True
        assert bool(m["testable"][0, 0]) is True
        np.testing.assert_allclose(m["p_comp"][0, 0], s["p_comp"][0], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(m["df_eff"][0, 0], s["df_eff"][0], rtol=1e-10, atol=1e-12)

        fit_q1 = dict(s["fit"])
        fit_q1["converged"] = np.array([False, True], dtype=bool)
        kw_mc_q1 = {k: v for k, v in kw.items() if k != "eb_mode"}
        mc_q1 = run_multicontrast_cr2(Y, X, c, fit=fit_q1, **kw_mc_q1)
        assert bool(mc_q1["contrast_testable"][0, 0]) is True
        assert bool(mc_q1["contrast_testable"][1, 0]) is False
        np.testing.assert_allclose(mc_q1["contrast_p_raw"][0, 0], s["p_comp"][0], rtol=1e-10, atol=1e-12)

        # Gene 1 failed Firth convergence and must stay untestable in single, multi, and omnibus
        assert bool(s["fit"]["is_separated"][1]) is True
        assert bool(m["fit"]["is_separated"][1]) is True
        assert bool(s["fit"]["firth_converged"][1]) is False
        assert bool(s["testable"][1]) is False
        assert bool(m["testable"][1, 0]) is False
        assert bool(m["testable"][1, 1]) is False
        assert float(m["p_comp"][1, 0]) == 1.0
        assert float(m["q_scale"][1, 0]) == 1.0
        assert np.isnan(float(m["se_comp_log2"][1, 0]))
        assert bool(mc["testable"][1]) is False
        assert float(mc["p_omnibus"][1]) == 1.0


def test_r2_2_missing_firth_converged_and_v6_fallback():
    """R2-2: Reused fit missing firth_converged and legacy v6 fallback still verify Firth convergence."""
    from unittest.mock import patch

    import quickmaffs.native_backend as nb
    from quickmaffs.multicontrast import run_multicontrast_cr2

    Y_bad = np.array([[216.0, 729.0, 27.0, 125.0, 729.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    Y_ok = np.array([[30.0, 35.0, 28.0, 32.0, 31.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    Y_both = np.vstack([Y_bad, Y_ok])
    X = np.eye(2).repeat(5, axis=0)
    c = np.array([-1.0, 1.0], dtype=np.float64)
    kw = dict(groups="pooled", use_sample_weights=False, size_factors=np.ones(10), fast_moments=False, eb_mode="upward_safe")

    backends = ["python", "native"] if nb.native_available() else ["python"]
    for bk in backends:
        s = run_de(Y_both, X, c, backend=bk, **kw)
        fit_no_fc = dict(s["fit"])
        fit_no_fc.pop("firth_converged", None)

        kw_mc = {k: v for k, v in kw.items() if k != "eb_mode"}
        m_pop = run_multicontrast_cr2(Y_both, X, np.vstack([c, -c]), fit=fit_no_fc, backend=bk, **kw_mc)
        assert bool(m_pop["contrast_testable"][0, 0]) is False
        assert float(m_pop["contrast_p_raw"][0, 0]) == 1.0
        assert bool(m_pop["testable"][0]) is False
        assert float(m_pop["p_omnibus"][0]) == 1.0
        assert bool(m_pop["contrast_testable"][1, 0]) is True
        assert float(m_pop["contrast_p_raw"][1, 0]) < 1e-2

        # Also strip both is_separated and firth_converged (fully legacy custom fit dict)
        fit_legacy = dict(fit_no_fc)
        fit_legacy.pop("is_separated", None)
        m_leg = run_multicontrast_cr2(Y_both, X, np.vstack([c, -c]), fit=fit_legacy, backend=bk, **kw_mc)
        assert bool(m_leg["contrast_testable"][0, 0]) is False
        assert float(m_leg["contrast_p_raw"][0, 0]) == 1.0
        assert bool(m_leg["contrast_testable"][1, 0]) is True

        # Astra R3 Reproducer A: borderline failed Firth (iter 25 step 1.86e-6; extra step would cross 1e-6!)
        Y_border = np.array([[16.0, 6561.0, 625.0, 1.0, 256.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        s_bd = run_de(Y_border, X, c, backend=bk, **kw)
        assert bool(s_bd["testable"][0]) is False
        fit_bd_nofc = dict(s_bd["fit"])
        fit_bd_nofc.pop("firth_converged", None)
        m_bd = run_multicontrast_cr2(Y_border, X, np.vstack([c, -c]), fit=fit_bd_nofc, backend=bk, **kw_mc)
        assert bool(m_bd["contrast_testable"][0, 0]) is False
        assert float(m_bd["contrast_p_raw"][0, 0]) == 1.0
        assert bool(m_bd["testable"][0]) is False
        assert float(m_bd["p_omnibus"][0]) == 1.0

        # Astra R3 Reproducer B: quasi-separated gene 0 (valid Firth) + gene 1 (failed Firth)
        # with BOTH is_separated and firth_converged stripped from reused fit!
        Y_q = np.array(
            [
                [343.0, 343.0, 27.0, 343.0, 8.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [343.0, 125.0, 512.0, 1.0, 27.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        X_q = np.c_[np.ones(10), np.r_[np.linspace(0.0, 1.0, 6), [3.0] * 4]]
        c_q = np.array([0.0, 1.0], dtype=np.float64)
        s_q = run_de(Y_q, X_q, c_q, backend=bk, **kw)
        fit_q_strip = dict(s_q["fit"])
        fit_q_strip.pop("is_separated", None)
        fit_q_strip.pop("firth_converged", None)
        m_q = run_multicontrast_cr2(Y_q, X_q, np.vstack([c_q, -c_q]), fit=fit_q_strip, backend=bk, **kw_mc)
        assert bool(m_q["contrast_testable"][0, 0]) is True
        np.testing.assert_allclose(m_q["contrast_p_raw"][0, 0], s_q["p_comp"][0], rtol=1e-10, atol=1e-12)
        assert bool(m_q["contrast_testable"][1, 0]) is False
        assert float(m_q["contrast_p_raw"][1, 0]) == 1.0
        assert bool(m_q["testable"][1]) is False
        assert float(m_q["p_omnibus"][1]) == 1.0

    # Hide BOTH v7 and v8 symbols to exercise actual C++ v6 entry point (P1-1)
    if nb.native_available():
        real_lib = nb._load_lib()

        class _V6OnlyLib:
            def __getattr__(self, name: str):
                if name.endswith(("_v7", "_v8")):
                    raise AttributeError(name)
                return getattr(real_lib, name)

        Y_border_v6 = np.array([[16.0, 6561.0, 625.0, 1.0, 256.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        with patch.object(nb, "_load_lib", return_value=_V6OnlyLib()):
            s_v6 = run_de(Y_both, X, c, backend="native", **kw)
            m_v6 = run_de(Y_both, X, contrasts=[c, -c], backend="native", **kw)
            assert bool(s_v6["testable"][0]) is False
            assert float(s_v6["p_comp"][0]) == 1.0
            assert bool(s_v6["testable"][1]) is True
            assert bool(m_v6["testable"][0, 0]) is False
            assert float(m_v6["p_comp"][0, 0]) == 1.0
            assert bool(m_v6["testable"][1, 0]) is True

            s_bd_v6 = run_de(Y_border_v6, X, c, backend="native", **kw)
            m_bd_v6 = run_de(Y_border_v6, X, contrasts=[c, -c], backend="native", **kw)
            assert bool(s_bd_v6["testable"][0]) is False
            assert float(s_bd_v6["p_comp"][0]) == 1.0
            assert bool(m_bd_v6["testable"][0, 0]) is False
            assert float(m_bd_v6["p_comp"][0, 0]) == 1.0


def test_r2_3_balanced_copies_auto_groups_single_and_multi():
    """R2-3: Whole-panel exact-copy reduction precedes auto-group inference in both single and multi run_de()."""
    from quickmaffs.native_backend import native_available

    # 1. Astra R2 #3 exact reproducer: 2 obs/arm duplicated k=2 must NOT cross the 3-obs auto-group threshold
    Y = np.random.default_rng(0).poisson(20, (60, 4)).astype(np.float64)
    X = np.eye(2).repeat(2, axis=0)
    c = np.array([-1.0, 1.0], dtype=np.float64)

    backends = ["python", "native"] if native_available() else ["python"]
    for bk in backends:
        def _eval_pair(k: int):
            kw = dict(
                clusters=np.arange(4 * k) // k,
                size_factors=np.ones(4 * k),
                use_sample_weights=False,
                backend=bk,
                fast_moments=False,
            )
            s_k = run_de(Y.repeat(k, axis=1), X.repeat(k, axis=0), c, **kw)
            m_k = run_de(Y.repeat(k, axis=1), X.repeat(k, axis=0), contrasts=[c, -c], **kw)
            return s_k, m_k

        s1, m1 = _eval_pair(1)
        s2, m2 = _eval_pair(2)
        assert s1["fit"]["phi_group"].shape == (60, 1)
        assert s2["fit"]["phi_group"].shape == (60, 1)
        assert m1["fit"]["phi_group"].shape == (60, 1)
        assert m2["fit"]["phi_group"].shape == (60, 1)
        np.testing.assert_allclose(s2["p_comp"], s1["p_comp"], rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(m2["p_comp"], m1["p_comp"], rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(m2["p_comp"][:, 0], s2["p_comp"], rtol=1e-6, atol=1e-7, equal_nan=True)

    # 2. When reduced panel DOES auto-infer groups (5 obs/arm >= 3), groups_effective expands back to length N
    #    cleanly (exact copy invariance on fixed size_factors AND clean Hodge _phi_by_sample execution!).
    Y10 = np.random.default_rng(11).poisson(30, (60, 10)).astype(np.float64)
    X10 = np.eye(2).repeat(5, axis=0)
    s_u1 = run_de(Y10, X10, c, clusters=np.arange(10), size_factors=np.ones(10), use_sample_weights=False, fast_moments=False)
    s_u2 = run_de(
        Y10.repeat(2, axis=1), X10.repeat(2, axis=0), c,
        clusters=np.arange(20) // 2, size_factors=np.ones(20), use_sample_weights=False, fast_moments=False,
    )
    m_u2 = run_de(
        Y10.repeat(2, axis=1), X10.repeat(2, axis=0), contrasts=[c, -c],
        clusters=np.arange(20) // 2, size_factors=np.ones(20), use_sample_weights=False, fast_moments=False,
    )
    assert s_u1["fit"]["phi_group"].shape == (60, 2)
    assert s_u2["fit"]["phi_group"].shape == (60, 2)
    assert m_u2["fit"]["phi_group"].shape == (60, 2)
    assert np.asarray(s_u2["fit"]["groups_effective"]).shape == (20,)
    assert np.asarray(m_u2["fit"]["groups_effective"]).shape == (20,)
    np.testing.assert_allclose(s_u2["p_comp"], s_u1["p_comp"], rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(m_u2["p_comp"][:, 0], s_u1["p_comp"], rtol=1e-5, atol=1e-6, equal_nan=True)

    # Also exercise norm_method="hodge" on k=2 auto-2-group (verifies expanded length-20 groups_effective in _phi_by_sample)
    s_h2 = run_de(
        Y10.repeat(2, axis=1), X10.repeat(2, axis=0), c,
        clusters=np.arange(20) // 2, norm_method="hodge", use_sample_weights=False, fast_moments=False,
    )
    m_h2 = run_de(
        Y10.repeat(2, axis=1), X10.repeat(2, axis=0), contrasts=[c, -c],
        clusters=np.arange(20) // 2, norm_method="hodge", use_sample_weights=False, fast_moments=False,
    )
    assert np.asarray(s_h2["fit"]["groups_effective"]).shape == (20,)
    assert np.asarray(m_h2["fit"]["groups_effective"]).shape == (20,)
    np.testing.assert_allclose(m_h2["p_comp"][:, 0], s_h2["p_comp"], rtol=1e-5, atol=1e-6, equal_nan=True)


def test_r2_4_hodge_design_scale_and_heterogeneous_reparam_invariance():
    """R2-4: Hodge Stage B is invariant under simultaneous (k*X, k*c) and heterogeneous (X D, D c) scaling."""
    Y = np.random.default_rng(0).poisson(50, (60, 18)).astype(np.float64)
    X = np.eye(3).repeat(6, axis=0)
    c = np.array([-1.0, 1.0, 0.0], dtype=np.float64)

    base_s = run_de(Y, X, c, norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False)
    base_m = run_de(
        Y, X, contrasts=[c, -c], norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False
    )["contrasts"]["contrast_0"]
    assert base_s["hodge_gauge"] is not None and base_s["hodge_gauge"]["stage_b"] is not None
    assert base_m["hodge_gauge"] is not None and base_m["hodge_gauge"]["stage_b"] is not None

    # Simultaneous (k * X, k * c) scaling across 24 orders of magnitude (exact single-to-single & multi-to-multi)
    for k in (1e-12, 1e12):
        rs = run_de(Y, k * X, k * c, norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False)
        rm = run_de(
            Y, k * X, contrasts=[k * c, -k * c],
            norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False,
        )["contrasts"]["contrast_0"]
        for cur, ref in ((rs, base_s), (rm, base_m)):
            assert cur["hodge_gauge"] is not None and cur["hodge_gauge"]["stage_b"] is not None
            assert np.isclose(
                float(cur["hodge_gauge"]["stage_b"]["delta_c"]),
                float(ref["hodge_gauge"]["stage_b"]["delta_c"]),
                rtol=1e-11,
                atol=1e-12,
            )
            assert np.isclose(
                float(cur["hodge_gauge"]["gamma_hodge_log2"]),
                float(ref["hodge_gauge"]["gamma_hodge_log2"]),
                rtol=1e-11,
            )
            np.testing.assert_allclose(cur["lfc_log2"], ref["lfc_log2"], rtol=1e-10, atol=1e-11, equal_nan=True)
            np.testing.assert_allclose(cur["p_comp"], ref["p_comp"], rtol=1e-10, atol=1e-11, equal_nan=True)

    # Also verify forced backend="python" on k=1e-12 stays within 1e-10 (Astra R3 check)
    base_py = run_de(
        Y, X, c, norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False, backend="python"
    )
    k_py = run_de(
        Y, 1e-12 * X, 1e-12 * c,
        norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False, backend="python",
    )
    np.testing.assert_allclose(k_py["p_comp"], base_py["p_comp"], rtol=1e-10, atol=1e-10, equal_nan=True)

    # Heterogeneous per-column scaling (X @ diag(d), d * c)
    d = np.array([1e-6, 1e6, 1.0], dtype=np.float64)
    r_het = run_de(
        Y, X * d[None, :], c * d, norm_method="hodge", groups="pooled", gamma_scale=0.0, fast_moments=False
    )
    assert r_het["hodge_gauge"] is not None and r_het["hodge_gauge"]["stage_b"] is not None
    np.testing.assert_allclose(r_het["p_comp"], base_s["p_comp"], rtol=1e-7, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(r_het["lfc_log2"], base_s["lfc_log2"], rtol=1e-7, atol=1e-9, equal_nan=True)


def test_r2_5_to_dataframe_sign_reversal_under_mu_scale_shift():
    """R2-5: to_dataframe() updates stat sign when mu_scale_shift flips effect sign at gamma_scale=0."""
    pytest.importorskip("pandas")
    Y = np.array([[10.0, 11.0, 12.0, 9.0, 10.0, 20.0, 21.0, 22.0, 19.0, 20.0]])
    X = np.eye(2).repeat(5, axis=0)
    c = np.array([-1.0, 1.0], dtype=np.float64)
    kw = dict(
        groups="pooled",
        use_sample_weights=False,
        size_factors=np.ones(10),
        gamma_scale=0.0,
        fast_moments=False,
    )

    a = run_de(Y, X, c, **kw)
    shift = -2.0 * float(a["lfc_log2"][0])
    r_s = run_de(Y, X, c, mu_scale_shift=shift, **kw)
    df_s = to_dataframe(r_s)
    assert float(df_s.loc[0, "effect"]) < 0.0
    assert float(df_s.loc[0, "stat"]) < 0.0
    assert np.isclose(
        float(df_s.loc[0, "stat"]),
        float(df_s.loc[0, "effect"]) / float(df_s.loc[0, "se"]),
        rtol=1e-12,
    )

    # Multi-contrast to_dataframe with equal-magnitude sign reversal
    r_m = run_de(Y, X, contrasts={"pos": c, "neg": -c}, mu_scale_shift=shift, **kw)
    df_m = to_dataframe(r_m, contrast="pos")
    assert float(df_m.loc[0, "effect"]) < 0.0
    assert float(df_m.loc[0, "stat"]) < 0.0
    assert np.isclose(
        float(df_m.loc[0, "stat"]),
        float(df_m.loc[0, "effect"]) / float(df_m.loc[0, "se"]),
        rtol=1e-12,
    )


def test_r2_6_python_only_exact_copy_reused_fit_parity():
    """R2-6: Exact-copy reused-fit parity test passes identically when native library is unavailable."""
    from unittest.mock import patch

    import quickmaffs.native_backend as nb

    with patch.object(nb, "_load_lib", return_value=None):
        test_r1_p1_3_balanced_and_per_gene_exact_copies()


# ---------------------------------------------------------------------------
# High-p Scaling Phase 1 Regression Suite (Pillar C.1/C.2 Streaming + VIF)
# ---------------------------------------------------------------------------


def test_r3_confounding_preflight_single_pass_vif_parity_and_speed():
    """Single-pass confounding_preflight_gate matches exact lstsq VIF (< 1e-10) and runs fast on 300x80."""
    import time

    from quickmaffs.confounding import _standardized_columns, confounding_preflight_gate

    def _ref_vifs_lstsq(X_sub: np.ndarray) -> np.ndarray:
        Xc = _standardized_columns(X_sub)
        M = Xc.shape[1]
        out = np.empty(M, dtype=np.float64)
        for j in range(M):
            y = Xc[:, j]
            Z = np.delete(Xc, j, axis=1)
            coef, _, _, _ = np.linalg.lstsq(Z, y, rcond=None)
            rss = float(np.sum((y - Z @ coef) ** 2))
            tss = float(np.sum(y * y))
            r2 = 1.0 - rss / max(tss, 1e-30)
            out[j] = np.inf if (1.0 - r2) <= 1e-12 else 1.0 / (1.0 - r2)
        return out

    rng = np.random.default_rng(202607)

    # 1. Full-rank with explicit intercept
    X_raw = rng.standard_normal((80, 6))
    X_raw[:, 1] = 0.7 * X_raw[:, 0] + 0.7 * X_raw[:, 1]
    X_int = np.column_stack([np.ones(80), X_raw])
    g_int = confounding_preflight_gate(X_int)
    ref_int = _ref_vifs_lstsq(X_raw)
    got_int = np.array([g_int["vifs"][f"x{j}"] for j in range(1, 7)], dtype=np.float64)
    np.testing.assert_allclose(got_int, ref_int, rtol=1e-10, atol=1e-10)

    # 2. Full-rank without intercept
    g_noint = confounding_preflight_gate(X_raw)
    got_noint = np.array([g_noint["vifs"][f"x{j}"] for j in range(6)], dtype=np.float64)
    np.testing.assert_allclose(got_noint, ref_int, rtol=1e-10, atol=1e-10)

    # 3. Rank-deficient: exact duplicate + 3-way collinearity + independent column
    X_dep = np.column_stack(
        [
            np.ones(60),
            X_raw[:60, 0],
            X_raw[:60, 0],  # exact duplicate of x1
            X_raw[:60, 2],
            X_raw[:60, 3],
            X_raw[:60, 2] - 2.5 * X_raw[:60, 3],  # exact 3-way collinearity
            X_raw[:60, 4],  # independent finite-VIF column
        ]
    )
    g_dep = confounding_preflight_gate(X_dep)
    for k_inf in ("x1", "x2", "x3", "x4", "x5"):
        assert np.isinf(g_dep["vifs"][k_inf]), f"Expected inf VIF for {k_inf}, got {g_dep['vifs'][k_inf]}"
    ref_dep_x6 = _ref_vifs_lstsq(X_dep[:, 1:])[-1]
    assert np.isfinite(g_dep["vifs"]["x6"])
    np.testing.assert_allclose(g_dep["vifs"]["x6"], ref_dep_x6, rtol=1e-10, atol=1e-10)

    # 4. Speed check on N=300, p=80 (< 0.2 s)
    X_big = np.column_stack([np.ones(300), rng.standard_normal((300, 79))])
    t0 = time.perf_counter()
    g_big = confounding_preflight_gate(X_big)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2, f"Single-pass VIF on 300x80 took {elapsed:.3f}s (expected < 0.2s)"
    assert np.isfinite(g_big["max_vif"]) and g_big["max_vif"] > 1.0


def test_r3_multicontrast_gene_chunk_streaming_parity():
    """Pillar C.1/C.2: Forced small-chunk (G_chunk=17) streaming matches unchunked to < 1e-13 across all modes."""
    from quickmaffs.multicontrast import (
        _compute_gene_chunk_size,
        _recover_phi_raw_group,
        run_multicontrast_cr2,
    )

    # 1. C1 sizing checks: min_chunk=1 (not clamped to 32!), q-aware, 1 chunk on small/WEHI panels
    assert _compute_gene_chunk_size(40545, 1075, 128, 7, clustered=False) < 32
    assert _compute_gene_chunk_size(40545, 1075, 128, 1, clustered=True) < 32
    assert _compute_gene_chunk_size(5313, 48, 8, 1, clustered=True) == 5313
    assert _compute_gene_chunk_size(40545, 5000, 128, 16, clustered=False) >= 1

    # 2. C2 exact chunk-invariance of _recover_phi_raw_group on Astra's reproducer
    Y_c2 = np.tile([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], (2, 1))
    phi_c2 = np.array([[0.1], [0.8]])
    gmed_c2 = np.median(np.maximum(phi_c2, 1e-4), axis=0)
    joint_c2 = _recover_phi_raw_group(
        Y_c2, phi_c2, np.full_like(Y_c2, 6.0), np.ones_like(Y_c2),
        np.zeros(6, dtype=int), np.ones(2, bool), obs_weights=None, global_med_phi=gmed_c2,
    )
    chunk0_c2 = _recover_phi_raw_group(
        Y_c2[0:1], phi_c2[0:1], np.full((1, 6), 6.0), np.ones((1, 6)),
        np.zeros(6, dtype=int), np.ones(1, bool), obs_weights=None, global_med_phi=gmed_c2,
    )
    chunk1_c2 = _recover_phi_raw_group(
        Y_c2[1:2], phi_c2[1:2], np.full((1, 6), 6.0), np.ones((1, 6)),
        np.zeros(6, dtype=int), np.ones(1, bool), obs_weights=None, global_med_phi=gmed_c2,
    )
    np.testing.assert_allclose(joint_c2, np.vstack([chunk0_c2, chunk1_c2]), rtol=1e-13, atol=1e-14)

    def _assert_mc_bit_exact(ref: dict, got: dict, label: str) -> None:
        for bkey in ("testable", "contrast_testable"):
            assert np.array_equal(got[bkey], ref[bkey]), f"{label}: boolean mismatch on {bkey}"
        for key in (
            "F_stat",
            "df1",
            "df2",
            "eta_htz",
            "p_omnibus",
            "q_omnibus",
            "contrast_lfc_log2",
            "contrast_se_log2",
            "contrast_t_stat",
            "contrast_df_eff",
            "contrast_p_raw",
            "contrast_q_fdr",
            "mu",
        ):
            np.testing.assert_allclose(
                got[key],
                ref[key],
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{label}: chunked vs unchunked drift on {key}",
            )
        if "matrix_eb_info" in ref and ref["matrix_eb_info"] is not None:
            for mkey in ("nu0_raw", "nu0_eff", "g_eff", "pr_ratio", "nu0_gene", "omega0"):
                np.testing.assert_allclose(
                    got["matrix_eb_info"][mkey],
                    ref["matrix_eb_info"][mkey],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"{label}: matrix_eb_info drift on {mkey}",
                )

    rng = np.random.default_rng(202608)
    G = 60
    N = 24
    arms = np.repeat(np.arange(3, dtype=np.int64), 8)
    X = np.zeros((N, 3), dtype=np.float64)
    for k in range(3):
        X[arms == k, k] = 1.0
    clusters = np.repeat(np.arange(12, dtype=np.int64), 2)
    sf = rng.uniform(0.8, 1.25, size=N)
    C = np.array(
        [
            [-1.0, 1.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )

    Y = rng.negative_binomial(4.0, 4.0 / (4.0 + 35.0), size=(G, N)).astype(np.float64)
    # Inject converged separated genes across multiple chunks (indices 0, 17, 34, 51) + invalid gene 59
    for gs in (0, 17, 34, 51):
        Y[gs, arms == 0] = 0.0
        Y[gs, arms != 0] = rng.poisson(45.0, size=16)
    # Inject a failed-Firth separated gene at index 18
    Y[18, arms == 0] = 0.0
    Y[18, arms == 1] = np.array([16.0, 6561.0, 625.0, 1.0, 256.0, 16.0, 6561.0, 1.0])
    Y[18, arms == 2] = np.array([30.0, 32.0, 28.0, 35.0, 31.0, 29.0, 34.0, 30.0])
    Y[59, 0] = np.nan

    # 3. Unclustered HC2 (c_huber=1.8 AND c_huber=np.inf; small_n_threshold=30 triggers chunked V_prior!)
    for ch in (1.8, np.inf):
        base_hc2 = run_multicontrast_cr2(
            Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
            eb_small_n_threshold=30.0, eb_mode="upward_safe", backend="python",
        )
        for eb_m in ("upward_safe", "two_sided", "matrix_eb"):
            ref = (
                base_hc2
                if eb_m == "upward_safe"
                else run_multicontrast_cr2(
                    Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
                    eb_small_n_threshold=30.0, eb_mode=eb_m, backend="python",
                    fit=base_hc2["fit"],
                )
            )
            got = run_multicontrast_cr2(
                Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
                eb_small_n_threshold=30.0, eb_mode=eb_m, backend="python",
                fit=base_hc2["fit"], _chunk_size=17,
            )
            _assert_mc_bit_exact(ref, got, f"HC2 c={ch} eb={eb_m}")

    # 4. Clustered CR2 across all 3 eb_modes + _compute_omnibus=False + reused fit without is_separated/firth_converged
    base_cl = run_multicontrast_cr2(
        Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
        eb_small_n_threshold=30.0, eb_mode="upward_safe", backend="python",
    )
    for eb_m in ("upward_safe", "two_sided", "matrix_eb"):
        ref_cl = (
            base_cl
            if eb_m == "upward_safe"
            else run_multicontrast_cr2(
                Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
                eb_small_n_threshold=30.0, eb_mode=eb_m, backend="python",
                fit=base_cl["fit"],
            )
        )
        got_cl = run_multicontrast_cr2(
            Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
            eb_small_n_threshold=30.0, eb_mode=eb_m, backend="python",
            fit=base_cl["fit"], _chunk_size=17,
        )
        _assert_mc_bit_exact(ref_cl, got_cl, f"CR2 eb={eb_m}")

    ref_no_omni = run_multicontrast_cr2(
        Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
        backend="python", fit=base_cl["fit"], _compute_omnibus=False,
    )
    got_no_omni = run_multicontrast_cr2(
        Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
        backend="python", fit=base_cl["fit"], _compute_omnibus=False, _chunk_size=17,
    )
    _assert_mc_bit_exact(ref_no_omni, got_no_omni, "CR2 no-omnibus")

    # Stripped fit dict chunk parity
    fit_strip = dict(base_cl["fit"])
    fit_strip.pop("is_separated", None)
    fit_strip.pop("firth_converged", None)
    ref_st = run_multicontrast_cr2(
        Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
        backend="python", fit=fit_strip,
    )
    got_st = run_multicontrast_cr2(
        Y, X, C, groups=arms, clusters=clusters, size_factors=sf, c_huber=1.8,
        backend="python", fit=fit_strip, _chunk_size=17,
    )
    _assert_mc_bit_exact(ref_st, got_st, "CR2 stripped-fit")

    # 5. Per-gene mixed exact copies (some genes copied 2x, others unique) + chunk_size=17!
    rng_pg = np.random.default_rng(202609)
    G_pg = 45
    Y_base = rng_pg.negative_binomial(5.0, 5.0 / (5.0 + 30.0), size=(G_pg, 12)).astype(np.float64)
    Y_pg = Y_base.repeat(2, axis=1)
    # Break exact copies on second half of genes so 2 mixed layouts exist
    Y_pg[22:, 1::2] = rng_pg.negative_binomial(5.0, 5.0 / (5.0 + 30.0), size=(G_pg - 22, 12)).astype(np.float64)
    Y_pg[0, :8] = 0.0  # separated gene in layout 0
    Y_pg[25, :8] = 0.0  # separated gene in layout 1
    X_pg = np.eye(3).repeat(4, axis=0).repeat(2, axis=0)
    cl_pg = np.arange(12).repeat(2)
    sf_pg = rng_pg.uniform(0.85, 1.15, size=12).repeat(2)
    base_pg = run_multicontrast_cr2(
        Y_pg, X_pg, C, groups="pooled", clusters=cl_pg, size_factors=sf_pg,
        use_sample_weights=False, c_huber=1.8, eb_mode="upward_safe", backend="python",
    )
    for eb_m in ("upward_safe", "matrix_eb"):
        ref_pg = (
            base_pg
            if eb_m == "upward_safe"
            else run_multicontrast_cr2(
                Y_pg, X_pg, C, groups="pooled", clusters=cl_pg, size_factors=sf_pg,
                use_sample_weights=False, c_huber=1.8, eb_mode=eb_m, backend="python",
                fit=base_pg["fit"],
            )
        )
        got_pg = run_multicontrast_cr2(
            Y_pg, X_pg, C, groups="pooled", clusters=cl_pg, size_factors=sf_pg,
            use_sample_weights=False, c_huber=1.8, eb_mode=eb_m, backend="python",
            fit=base_pg["fit"], _chunk_size=17,
        )
        _assert_mc_bit_exact(ref_pg, got_pg, f"per-gene-copies eb={eb_m}")


# ---------------------------------------------------------------------------
# High-p Scaling Phase 2 Regression Suite (Native 1-D MC, v8 phi_raw, Schur FE, OMP)
# ---------------------------------------------------------------------------


def test_r3_phase2_native_mc1d_parity_and_v8_phi_raw():
    """Phase 2: Native eval_multicontrast_1d_native routing, v8 phi_raw_group consumption,
    Schur FE F > 16, balanced/unbalanced clustered CR2, separated genes, and ext_pois SVD fallback."""
    from unittest.mock import patch

    import quickmaffs.multicontrast as mc_mod
    from quickmaffs.multicontrast import run_multicontrast_cr2
    from quickmaffs.native_backend import native_multicontrast_1d_available

    if not native_multicontrast_1d_available("native"):
        pytest.skip("Native quickmaffs_eval_multicontrast_1d_f64 not available.")

    def _assert_mc1d_parity(nat: dict, py: dict, label: str, *, rtol: float = 1e-10, atol: float = 1e-11) -> None:
        assert np.array_equal(nat["contrast_testable"], py["contrast_testable"]), (
            f"{label}: contrast_testable mismatch"
        )
        for key in (
            "contrast_lfc_log2",
            "contrast_se_log2",
            "contrast_t_stat",
            "contrast_df_eff",
            "contrast_p_raw",
            "contrast_q_fdr",
        ):
            np.testing.assert_allclose(
                nat[key],
                py[key],
                rtol=rtol,
                atol=atol,
                equal_nan=True,
                err_msg=f"{label}: native vs python drift on {key}",
            )

    rng = np.random.default_rng(202612)
    G, N = 45, 24
    arms = np.repeat(np.arange(3, dtype=np.int64), 8)
    X = np.eye(3, dtype=np.float64).repeat(8, axis=0)
    # Include a zero contrast row alongside valid rows
    C = np.array(
        [
            [-1.0, 1.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, -1.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    Y = rng.negative_binomial(4.0, 4.0 / 39.0, size=(G, N)).astype(np.float64)
    # Converged separated gene (0), failed-Firth separated gene (1), invalid NaN gene (44)
    Y[0, arms == 0] = 0.0
    Y[0, arms != 0] = rng.poisson(45.0, size=16)
    Y[1, arms == 0] = 0.0
    Y[1, arms == 1] = np.array([16.0, 6561.0, 625.0, 1.0, 256.0, 16.0, 6561.0, 1.0])
    Y[1, arms == 2] = np.array([30.0, 32.0, 28.0, 35.0, 31.0, 29.0, 34.0, 30.0])
    Y[44, 0] = np.nan
    sf = rng.uniform(0.8, 1.2, size=N)

    # 1. Dense HC2 (c_huber=1.8 and c_huber=np.inf; upward_safe & two_sided; allow_underdispersion=True)
    for ch in (1.8, np.inf):
        r_nat_base = run_multicontrast_cr2(
            Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
            fast_moments=False, backend="native", _compute_omnibus=False,
        )
        assert "phi_raw_group" in r_nat_base["fit"]
        assert bool(r_nat_base["fit"]["is_separated"][0]) is True
        assert bool(r_nat_base["contrast_testable"][0, 0]) is True
        assert not np.any(r_nat_base["contrast_testable"][:, 3])
        assert np.all(np.isnan(r_nat_base["contrast_p_raw"][44]))

        # Also verify failed-Firth separated gene (gene 1 forced firth_converged=False) stays untestable in both!
        fit_ff = dict(r_nat_base["fit"])
        fc_ff = np.asarray(r_nat_base["fit"]["firth_converged"], dtype=bool).copy()
        fc_ff[1] = False
        fit_ff["firth_converged"] = fc_ff
        r_nat_ff = run_multicontrast_cr2(
            Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
            fast_moments=False, backend="native", fit=fit_ff, _compute_omnibus=False,
        )
        r_py_ff = run_multicontrast_cr2(
            Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
            fast_moments=False, backend="python", fit=fit_ff, _compute_omnibus=False,
        )
        assert bool(r_nat_ff["contrast_testable"][1, 0]) is False
        assert float(r_nat_ff["contrast_p_raw"][1, 0]) == 1.0
        _assert_mc1d_parity(r_nat_ff, r_py_ff, f"Dense HC2 failed-Firth c={ch}")

        for eb_m, au in (("upward_safe", False), ("two_sided", False), ("upward_safe", True)):
            r_nat = (
                r_nat_base
                if (eb_m == "upward_safe" and not au)
                else run_multicontrast_cr2(
                    Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
                    eb_mode=eb_m, allow_underdispersion=au, fast_moments=False,
                    backend="native", fit=r_nat_base["fit"], _compute_omnibus=False,
                )
            )
            r_py = run_multicontrast_cr2(
                Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
                eb_mode=eb_m, allow_underdispersion=au, fast_moments=False,
                backend="python", fit=r_nat_base["fit"], _compute_omnibus=False,
            )
            _assert_mc1d_parity(r_nat, r_py, f"Dense HC2 c={ch} eb={eb_m} au={au}")

        # Verify v8 phi_raw_group skips _recover_phi_raw_group on BOTH native 1-D AND Python omnibus!
        if np.isfinite(ch):
            with patch.object(mc_mod, "_recover_phi_raw_group", side_effect=AssertionError("unexpected call")):
                _ = run_multicontrast_cr2(
                    Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
                    fast_moments=False, backend="native", fit=r_nat_base["fit"], _compute_omnibus=False,
                )
                _ = run_multicontrast_cr2(
                    Y, X, C, groups=arms, size_factors=sf, c_huber=ch,
                    fast_moments=False, backend="python", fit=r_nat_base["fit"], _compute_omnibus=True,
                )

    # 2. Schur FE F > 16 unclustered (N=120, F=35: 4 arms + 31 patient FE blocks, Q=4 + zero row + separated gene)
    N_s, p1, p2 = 120, 4, 32
    X_s = np.zeros((N_s, p1 + p2), dtype=np.float64)
    grp_s = np.repeat(np.arange(p1, dtype=np.int64), N_s // p1)
    X_s[np.arange(N_s), grp_s] = 1.0
    for i in range(N_s):
        X_s[i, p1 + (i % p2)] = 1.0
    X_s = X_s[:, :-1]  # F=35 full-rank FE design (triggers Schur FE Path A in C++!)
    F_s = X_s.shape[1]
    C_s = np.zeros((5, F_s), dtype=np.float64)
    C_s[0, [0, 1]] = [-1.0, 1.0]
    C_s[1, [0, 2]] = [-1.0, 1.0]
    C_s[2, [0, 3]] = [-1.0, 1.0]
    C_s[3, [1, 3]] = [-1.0, 1.0]
    # C_s[4] stays all-zero
    Y_s = rng.negative_binomial(5.0, 5.0 / 45.0, size=(30, N_s)).astype(np.float64)
    Y_s[0, grp_s == 0] = 0.0
    Y_s[0, grp_s != 0] = rng.poisson(50.0, size=90)
    sf_s = rng.uniform(0.85, 1.15, size=N_s)

    rs_nat = run_multicontrast_cr2(
        Y_s, X_s, C_s, groups="pooled", size_factors=sf_s,
        fast_moments=False, backend="native", _compute_omnibus=False,
    )
    rs_py = run_multicontrast_cr2(
        Y_s, X_s, C_s, groups="pooled", size_factors=sf_s,
        fast_moments=False, backend="python", fit=rs_nat["fit"], _compute_omnibus=False,
    )
    assert bool(rs_nat["contrast_testable"][0, 0]) is True
    assert not np.any(rs_nat["contrast_testable"][:, 4])
    _assert_mc1d_parity(rs_nat, rs_py, "Schur FE 120x35 Q=5", rtol=1e-9, atol=1e-10)

    # 3. Clustered CR2 (balanced cl_w=None AND unbalanced cl_w!=None -> obs_weights!) + separated genes
    cl_bal = np.repeat(np.arange(12, dtype=np.int64), 2)
    # Unbalanced clusters inside each arm: sizes [1, 1, 2, 4] per arm -> triggers cluster_weights!
    cl_unbal = np.array(
        [0, 1, 2, 2, 3, 3, 3, 3, 4, 5, 6, 6, 7, 7, 7, 7, 8, 9, 10, 10, 11, 11, 11, 11],
        dtype=np.int64,
    )
    for cl_name, cl_arr in (("balanced", cl_bal), ("unbalanced", cl_unbal)):
        rc_nat = run_multicontrast_cr2(
            Y, X, C[:3], groups=arms, clusters=cl_arr, size_factors=sf,
            fast_moments=False, backend="native", _compute_omnibus=False,
        )
        rc_py = run_multicontrast_cr2(
            Y, X, C[:3], groups=arms, clusters=cl_arr, size_factors=sf,
            fast_moments=False, backend="python", fit=rc_nat["fit"], _compute_omnibus=False,
        )
        _assert_mc1d_parity(rc_nat, rc_py, f"Clustered CR2 ({cl_name})")

    # 4. ext_pois NaN fallback (mu dynamic range > 1e8 triggers NaN in native poisson_var -> Python SVD!)
    Y_ep = Y.copy()
    Y_ep[5, arms == 2] = 1e10
    re_nat = run_multicontrast_cr2(
        Y_ep, X, C[:3], groups=arms, size_factors=sf,
        fast_moments=False, backend="native", _compute_omnibus=False,
    )
    re_py = run_multicontrast_cr2(
        Y_ep, X, C[:3], groups=arms, size_factors=sf,
        fast_moments=False, backend="python", fit=re_nat["fit"], _compute_omnibus=False,
    )
    _assert_mc1d_parity(re_nat, re_py, "ext_pois NaN fallback", rtol=1e-10, atol=1e-10)


def test_r3_phase2_schur_fe_end_to_end_run_de_and_omp_override():
    """Phase 2: End-to-end Schur FE run_de() parity vs Python AND OMP_NUM_THREADS=1 explicit n_threads override."""
    import os
    import subprocess
    import sys

    from quickmaffs.native_backend import native_multicontrast_1d_available

    if not native_multicontrast_1d_available("native"):
        pytest.skip("Native quickmaffs_eval_multicontrast_1d_f64 not available.")

    # 1. End-to-end Schur FE run_de() (single & multi-contrast) native vs python
    rng = np.random.default_rng(202613)
    N_s, p1, p2 = 120, 4, 32
    X_s = np.zeros((N_s, p1 + p2), dtype=np.float64)
    grp_s = np.repeat(np.arange(p1, dtype=np.int64), N_s // p1)
    X_s[np.arange(N_s), grp_s] = 1.0
    for i in range(N_s):
        X_s[i, p1 + (i % p2)] = 1.0
    X_s = X_s[:, :-1]  # F=35 FE design -> Schur FE Path A!
    F_s = X_s.shape[1]
    C_s = np.zeros((3, F_s), dtype=np.float64)
    C_s[0, [0, 1]] = [-1.0, 1.0]
    C_s[1, [0, 2]] = [-1.0, 1.0]
    C_s[2, [0, 3]] = [-1.0, 1.0]
    Y_s = rng.negative_binomial(5.0, 5.0 / 45.0, size=(20, N_s)).astype(np.float64)
    Y_s[0, grp_s == 0] = 0.0
    Y_s[0, grp_s != 0] = rng.poisson(50.0, size=90)
    sf_s = rng.uniform(0.85, 1.15, size=N_s)

    s_py = run_de(Y_s, X_s, C_s[0], groups="pooled", size_factors=sf_s, fast_moments=False, backend="python")
    s_nat = run_de(Y_s, X_s, C_s[0], groups="pooled", size_factors=sf_s, fast_moments=False, backend="native")
    m_nat = run_de(Y_s, X_s, contrasts=C_s, groups="pooled", size_factors=sf_s, fast_moments=False, backend="native")

    assert np.array_equal(s_nat["testable"], s_py["testable"])
    assert np.array_equal(m_nat["testable"][:, 0], s_py["testable"])
    for key in ("lfc_log2", "se_comp_log2", "df_eff", "p_comp"):
        np.testing.assert_allclose(s_nat[key], s_py[key], rtol=1e-9, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(m_nat[key][:, 0], s_py[key], rtol=1e-9, atol=1e-10, equal_nan=True)

    # 2. OMP_NUM_THREADS=1 explicit n_threads > 1 override (zero-SciPy subprocess)
    n_cpus = os.cpu_count() or 1
    n_par = min(8, n_cpus)
    code = f"""
import sys, time
sys.modules['scipy'] = None
import numpy as np, quickmaffs as qm
rng = np.random.default_rng(202614)
G, N = 350, 60
X = np.column_stack([np.eye(3).repeat(20, axis=0), rng.standard_normal((N, 17))])
C = np.zeros((4, 20))
C[0, :2] = [-1., 1.]; C[1, [0, 2]] = [-1., 1.]; C[2, [1, 2]] = [-1., 1.]; C[3, 3] = 1.0
Y = rng.negative_binomial(5.0, 5.0 / 45.0, size=(G, N)).astype(np.float64)
sf = np.ones(N)
# Warmup
_ = qm.run_multicontrast_cr2(Y[:20], X, C, groups='pooled', size_factors=sf, fast_moments=True, backend='native', n_threads={n_par}, _compute_omnibus=False)
t0 = time.perf_counter()
r1 = qm.run_multicontrast_cr2(Y, X, C, groups='pooled', size_factors=sf, fast_moments=True, backend='native', n_threads=1, _compute_omnibus=False)
t1 = time.perf_counter() - t0
t0 = time.perf_counter()
rp = qm.run_multicontrast_cr2(Y, X, C, groups='pooled', size_factors=sf, fast_moments=True, backend='native', n_threads={n_par}, _compute_omnibus=False)
tp = time.perf_counter() - t0
np.testing.assert_allclose(rp['contrast_p_raw'], r1['contrast_p_raw'], rtol=1e-13, atol=1e-14, equal_nan=True)
np.testing.assert_allclose(rp['contrast_se_log2'], r1['contrast_se_log2'], rtol=1e-13, atol=1e-14, equal_nan=True)
print(f'OMP_OVERRIDE t1={{t1:.4f}} tp={{tp:.4f}} ratio={{t1/max(tp,1e-9):.2f}}')
if {n_par} >= 4:
    assert tp < t1 * 0.85, f'Expected explicit n_threads={n_par} to beat OMP_NUM_THREADS=1 (t1={{t1:.3f}}s, tp={{tp:.3f}}s)'
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"OMP_NUM_THREADS=1 override subprocess failed:\n{proc.stdout}\n{proc.stderr}"


def test_r3_phase2b_stage2_native_v_prior_and_separation_parity():
    """Phase 2b: Stage-2 native V_prior (small-N), eval_sep_fisher_h_native, and eval_sep_null_1d_native parity vs Python."""
    from unittest.mock import patch

    import quickmaffs.multicontrast as mc_mod
    from quickmaffs.multicontrast import run_multicontrast_cr2
    from quickmaffs.native_backend import (
        native_sep_helpers_available,
        native_v_prior_1d_available,
    )

    if not (native_v_prior_1d_available("native") and native_sep_helpers_available("native")):
        pytest.skip("Native Stage-2 V_prior / separation helpers not available.")

    def _assert_stage2_parity(nat: dict, py: dict, label: str, *, rtol: float = 1e-9, atol: float = 1e-10):
        assert np.array_equal(nat["contrast_testable"], py["contrast_testable"]), f"{label}: testable mismatch"
        for k in (
            "contrast_lfc_log2",
            "contrast_se_log2",
            "contrast_t_stat",
            "contrast_df_eff",
            "contrast_p_raw",
            "contrast_q_fdr",
        ):
            np.testing.assert_allclose(
                nat[k], py[k], rtol=rtol, atol=atol, equal_nan=True, err_msg=f"{label}: {k} mismatch"
            )

    rng = np.random.default_rng(202620)

    # 1. High-p Schur FE (N=120, F=35) WITH small-N arm (n=5 -> med_df < 30 triggering V_prior!)
    #    AND multiple converged + failed-Firth separated genes (both _compute_omnibus=False and True).
    N_s, p1, p2 = 120, 4, 32
    grp_s = np.concatenate(
        [
            np.zeros(5, dtype=np.int64),
            np.ones(35, dtype=np.int64),
            np.full(40, 2, dtype=np.int64),
            np.full(40, 3, dtype=np.int64),
        ]
    )
    X_s = np.zeros((N_s, p1 + p2), dtype=np.float64)
    X_s[np.arange(N_s), grp_s] = 1.0
    for i in range(N_s):
        X_s[i, p1 + (i % p2)] = 1.0
    X_s = X_s[:, :-1]  # F=35 full-rank FE design (triggers Schur FE!)
    F_s = X_s.shape[1]
    C_s = np.zeros((4, F_s), dtype=np.float64)
    C_s[0, [0, 1]] = [-1.0, 1.0]  # small-N arm 0 (n=5) vs arm 1 -> med_df < 30 -> V_prior!
    C_s[1, [0, 2]] = [-1.0, 1.0]  # small-N arm 0 (n=5) vs arm 2 -> med_df < 30 -> V_prior!
    C_s[2, [1, 2]] = [-1.0, 1.0]  # large-N contrast
    C_s[3, [0, 3]] = [-1.0, 1.0]
    G_s = 120
    Y_s = rng.negative_binomial(4.0, 4.0 / 40.0, size=(G_s, N_s)).astype(np.float64)
    # Genes 0..5: complete separation in small-N arm 0; gene 6: separated in arm 1
    Y_s[:6, grp_s == 0] = 0.0
    Y_s[:6, grp_s != 0] = rng.poisson(45.0, size=(6, N_s - 5))
    Y_s[6, grp_s == 1] = 0.0
    Y_s[6, grp_s != 1] = rng.poisson(35.0, size=N_s - 35)
    sf_s = rng.uniform(0.85, 1.15, size=N_s)

    base_s = run_multicontrast_cr2(
        Y_s, X_s, C_s, groups="pooled", size_factors=sf_s,
        fast_moments=False, backend="native", _compute_omnibus=False,
    )
    fit_s = dict(base_s["fit"])
    # Verify genuine separated genes exist AND arm-0 contrast triggered small-N med_df < 30
    assert int(np.sum(fit_s["is_separated"][:7])) >= 5
    nonsep_s = ~fit_s["is_separated"]
    assert float(np.median(base_s["contrast_df_eff"][nonsep_s, 0])) < 30.0
    # Mark gene 5 as failed-Firth to verify failed-Firth gating in uncl_fast!
    fth_s = np.asarray(fit_s["firth_converged"], dtype=bool).copy()
    fth_s[5] = False
    fit_s["firth_converged"] = fth_s

    vp_calls = [0]
    fh_calls = [0]
    nl_calls = [0]
    orig_vp = mc_mod._eval_v_prior_1d_native
    orig_fh = mc_mod._eval_sep_fisher_h_native
    orig_nl = mc_mod._eval_sep_null_1d_native

    def _spy_vp(*a, **kw):
        vp_calls[0] += 1
        return orig_vp(*a, **kw)

    def _spy_fh(*a, **kw):
        fh_calls[0] += 1
        return orig_fh(*a, **kw)

    def _spy_nl(*a, **kw):
        nl_calls[0] += 1
        return orig_nl(*a, **kw)

    for comp_omni, chk_sz in ((False, None), (True, None), (True, 13)):
        vp_calls[0] = fh_calls[0] = nl_calls[0] = 0
        with (
            patch.object(mc_mod, "_eval_v_prior_1d_native", side_effect=_spy_vp),
            patch.object(mc_mod, "_eval_sep_fisher_h_native", side_effect=_spy_fh),
            patch.object(mc_mod, "_eval_sep_null_1d_native", side_effect=_spy_nl),
        ):
            r_nat = run_multicontrast_cr2(
                Y_s, X_s, C_s, groups="pooled", size_factors=sf_s,
                fast_moments=False, backend="native", fit=fit_s,
                _compute_omnibus=comp_omni, _chunk_size=chk_sz,
            )
        assert vp_calls[0] > 0, f"Expected eval_v_prior_1d_native call (omni={comp_omni}, chunk={chk_sz})"
        assert fh_calls[0] > 0, f"Expected eval_sep_fisher_h_native call (omni={comp_omni}, chunk={chk_sz})"
        assert nl_calls[0] > 0, f"Expected eval_sep_null_1d_native call (omni={comp_omni}, chunk={chk_sz})"
        r_py = run_multicontrast_cr2(
            Y_s, X_s, C_s, groups="pooled", size_factors=sf_s,
            fast_moments=False, backend="python", fit=fit_s,
            _compute_omnibus=comp_omni, _chunk_size=chk_sz,
        )
        assert not np.any(r_nat["contrast_testable"][5])  # failed Firth stays untestable
        assert bool(r_nat["contrast_testable"][0, 0]) is True  # converged separated gene recovered
        _assert_stage2_parity(r_nat, r_py, f"Schur FE Stage2 omni={comp_omni} chunk={chk_sz}")

    # 2. Dense non-Schur F=20 unclustered (small-N V_prior + separated genes, Q=3 AND Q=1!)
    N_d, F_d, G_d = 48, 20, 30
    arm_d = np.concatenate(
        [np.zeros(5, dtype=np.int64), np.ones(21, dtype=np.int64), np.full(22, 2, dtype=np.int64)]
    )
    X_d = np.zeros((N_d, F_d), dtype=np.float64)
    X_d[np.arange(N_d), arm_d] = 1.0
    X_d[:, 3:] = rng.standard_normal((N_d, F_d - 3))
    C_d = np.zeros((3, F_d), dtype=np.float64)
    C_d[0, [0, 1]] = [-1.0, 1.0]
    C_d[1, [0, 2]] = [-1.0, 1.0]
    C_d[2, [1, 2]] = [-1.0, 1.0]
    Y_d = rng.negative_binomial(4.0, 4.0 / 35.0, size=(G_d, N_d)).astype(np.float64)
    Y_d[:4, arm_d == 0] = 0.0
    Y_d[:4, arm_d != 0] = rng.poisson(40.0, size=(4, N_d - 5))
    sf_d = rng.uniform(0.85, 1.15, size=N_d)

    rd_base = run_multicontrast_cr2(
        Y_d, X_d, C_d, groups="pooled", size_factors=sf_d,
        fast_moments=False, backend="native", _compute_omnibus=False,
    )
    assert int(np.sum(rd_base["fit"]["is_separated"][:4])) >= 3
    for C_sub, lbl in ((C_d, "Dense F=20 Q=3"), (C_d[:1], "Dense F=20 Q=1")):
        rd_nat = run_multicontrast_cr2(
            Y_d, X_d, C_sub, groups="pooled", size_factors=sf_d,
            fast_moments=False, backend="native", fit=rd_base["fit"], _compute_omnibus=False,
        )
        rd_py = run_multicontrast_cr2(
            Y_d, X_d, C_sub, groups="pooled", size_factors=sf_d,
            fast_moments=False, backend="python", fit=rd_base["fit"], _compute_omnibus=False,
        )
        _assert_stage2_parity(rd_nat, rd_py, lbl, rtol=1e-10, atol=1e-11)

    # 3. Clustered dense F=20 (P=24 balanced clusters + separated genes -> exercises clustered eval_sep_null_1d_native!)
    cl_d = np.repeat(np.arange(24, dtype=np.int64), 2)
    arm_cl = np.repeat(np.array([0, 1, 2], dtype=np.int64), 16)
    X_cl = np.zeros((N_d, F_d), dtype=np.float64)
    X_cl[np.arange(N_d), arm_cl] = 1.0
    X_cl[:, 3:] = rng.standard_normal((N_d, F_d - 3))
    Y_cl = rng.negative_binomial(4.0, 4.0 / 35.0, size=(24, N_d)).astype(np.float64)
    Y_cl[:4, arm_cl == 0] = 0.0
    Y_cl[:4, arm_cl != 0] = rng.poisson(40.0, size=(4, N_d - 16))

    rc_base = run_multicontrast_cr2(
        Y_cl, X_cl, C_d, groups="pooled", clusters=cl_d, size_factors=sf_d,
        fast_moments=False, backend="native", _compute_omnibus=False,
    )
    assert int(np.sum(rc_base["fit"]["is_separated"][:4])) >= 3
    nl_calls[0] = 0
    with patch.object(mc_mod, "_eval_sep_null_1d_native", side_effect=_spy_nl):
        rc_nat = run_multicontrast_cr2(
            Y_cl, X_cl, C_d, groups="pooled", clusters=cl_d, size_factors=sf_d,
            fast_moments=False, backend="native", fit=rc_base["fit"], _compute_omnibus=False,
        )
    assert nl_calls[0] > 0, "Expected clustered eval_sep_null_1d_native call"
    rc_py = run_multicontrast_cr2(
        Y_cl, X_cl, C_d, groups="pooled", clusters=cl_d, size_factors=sf_d,
        fast_moments=False, backend="python", fit=rc_base["fit"], _compute_omnibus=False,
    )
    _assert_stage2_parity(rc_nat, rc_py, "Clustered dense F=20 Q=3", rtol=1e-10, atol=1e-11)


def test_r4_final_qa_p1_and_p2_regressions():
    """Final QA regressions: P1-2, P1-3b, P1-4, P1-5, P1-6, P1-7, P2-2, P2-3, and P2-4 (zero-SciPy)."""
    from unittest.mock import patch

    import quickmaffs.multicontrast as mc_mod
    import quickmaffs.native_backend as nb
    from quickmaffs.multicontrast import run_multicontrast_cr2

    has_nat = nb.native_available()
    backends = ["python", "native"] if has_nat else ["python"]

    # 1. P1-2: Missing BOTH is_separated and firth_converged when failed Firth has s_f >= 0.1 * s_u
    Y_p2 = np.array(
        [
            [4096.0, 625.0, 81.0, 1.0, 81.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 16.0, 4096.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    X_p2 = np.c_[np.ones(10), np.r_[np.linspace(0.0, 1.0, 6), [3.0] * 4]]
    c_p2 = np.array([0.0, 1.0], dtype=np.float64)
    for bk in backends:
        kw2 = dict(
            groups="pooled",
            use_sample_weights=False,
            size_factors=np.ones(10),
            backend=bk,
            fast_moments=False,
            eb_mode="upward_safe",
        )
        s2 = run_de(Y_p2, X_p2, c_p2, **kw2)
        assert bool(s2["testable"][0]) is False
        assert float(s2["p_comp"][0]) == 1.0
        f2 = dict(s2["fit"])
        f2.pop("is_separated", None)
        f2.pop("firth_converged", None)
        m2 = run_multicontrast_cr2(Y_p2, X_p2, np.vstack([c_p2, -c_p2]), fit=f2, **{k: v for k, v in kw2.items() if k != "eb_mode"})
        assert bool(m2["contrast_testable"][0, 0]) is False
        assert float(m2["contrast_p_raw"][0, 0]) == 1.0
        assert bool(m2["testable"][0]) is False
        assert float(m2["p_omnibus"][0]) == 1.0
        np.testing.assert_allclose(m2["contrast_p_raw"][1, 0], s2["p_comp"][1], rtol=1e-10, atol=1e-12)

    # 2. P1-4: Schur single-contrast preserves exact Poisson variance floor with 10^14 third arm
    X_p4 = np.eye(17).repeat(4, axis=0)
    Y_p4 = np.full((1, 68), 10.0, dtype=np.float64)
    Y_p4[0, 4:8] = 11.0
    Y_p4[0, 8:12] = 1e14
    c_p4 = X_p4[0] - X_p4[4]
    se_analytic = float(np.sqrt(1.0 / 40.0 + 1.0 / 44.0) / np.log(2.0))
    for bk in backends:
        kw4 = dict(
            groups="pooled",
            size_factors=np.ones(68),
            use_sample_weights=False,
            fast_moments=False,
            c_huber=np.inf,
            backend=bk,
        )
        s4 = run_de(Y_p4, X_p4, c_p4, **kw4)
        m4 = run_de(Y_p4, X_p4, contrasts=np.vstack([c_p4, -c_p4]), **kw4)
        np.testing.assert_allclose(s4["se_comp_log2"][0], se_analytic, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(m4["se_comp_log2"][0, 0], se_analytic, rtol=1e-3, atol=1e-4)
        assert float(s4["p_comp"][0]) > 0.65
        assert float(m4["p_comp"][0, 0]) > 0.65

    # 3. P1-5: Native single-contrast CR2 applies dominance guard unconditionally (dense F=2 & Schur F=17)
    for d_arms in (2, 17):
        X_p5 = np.eye(d_arms).repeat(4, axis=0)
        Y_p5 = np.tile([500.0, 534.0, 499.0, 520.0], d_arms)[None, :]
        Y_p5[0, :4] = [30.0, 33.0, 0.0, 0.0]
        c_p5 = X_p5[0] - X_p5[4]
        off_p5 = np.zeros(4 * d_arms, dtype=np.float64)
        off_p5[2:4] = np.log(0.001)
        for bk in backends:
            kw5 = dict(
                clusters=np.arange(4 * d_arms) // 2,
                groups="pooled",
                log_offset=off_p5,
                use_sample_weights=False,
                fast_moments=False,
                backend=bk,
            )
            s5 = run_de(Y_p5, X_p5, c_p5, **kw5)
            m5 = run_de(Y_p5, X_p5, contrasts=np.vstack([c_p5, -c_p5]), **kw5)
            assert bool(s5["testable"][0]) is False, f"P1-5 single d={d_arms} bk={bk}"
            assert float(s5["p_comp"][0]) == 1.0
            assert bool(m5["testable"][0, 0]) is False, f"P1-5 multi d={d_arms} bk={bk}"
            assert float(m5["p_comp"][0, 0]) == 1.0

    # 4. P1-3b: Schur rank detection preserves estimable slope under 1e14 origin shift (full-partition & treatment-coded)
    X_fp = np.c_[np.tile([0.0, 1.0, 2.0, 3.0], 17), np.eye(17).repeat(4, axis=0)]
    X_tc = np.c_[np.tile([0.0, 1.0, 2.0, 3.0], 17), np.ones(68), np.eye(17).repeat(4, axis=0)[:, 1:]]
    Y_p3 = np.tile([10.0, 20.0, 40.0, 80.0], 17)[None, :]
    c_p3 = np.eye(18)[0]
    for des_lbl, X_base in (("full_partition", X_fp), ("treatment_coded", X_tc)):
        ref_py = run_de(
            Y_p3, X_base, c_p3, groups="pooled", size_factors=np.ones(68),
            backend="python", use_sample_weights=False, fast_moments=False,
        )
        Z_sh = X_base.copy()
        Z_sh[:, 0] += 1e14
        for bk in backends:
            r_sh = run_de(
                Y_p3, Z_sh, c_p3, groups="pooled", size_factors=np.ones(68),
                backend=bk, use_sample_weights=False, fast_moments=False,
            )
            assert bool(r_sh["testable"][0]) is True, f"P1-3b {des_lbl} bk={bk} dropped slope"
            np.testing.assert_allclose(r_sh["lfc_log2"][0], ref_py["lfc_log2"][0], rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(r_sh["p_comp"][0], ref_py["p_comp"][0], rtol=1e-6, atol=1e-35)

    # 5. P1-6: Exported phi_raw_group preserved with (A) NaN gene and (B) mixed exact-copy layouts
    c6 = np.array([-1.0, 1.0], dtype=np.float64)
    Y6a = np.random.default_rng(156).negative_binomial(1, 0.1, (128, 10)).astype(np.float64)
    Y6a[-1] = np.nan
    X6a = np.eye(2).repeat(5, axis=0)
    for bk in backends:
        m6a = run_multicontrast_cr2(
            Y6a, X6a, np.vstack([c6, -c6]), groups="pooled", use_sample_weights=False,
            fast_moments=False, c_huber=1.345, backend=bk, size_factors=np.ones(10),
        )
        np.testing.assert_allclose(m6a["contrast_p_raw"][122, 0], m6a["fit"]["p_raw"][122], rtol=1e-9, atol=1e-10)

    Y6b = np.random.default_rng(14).negative_binomial(1, 0.1, (128, 10)).astype(np.float64).repeat(2, axis=1)
    Y6b[0, 0] += 1.0
    X6b = np.eye(2).repeat(10, axis=0)
    sf6b = np.random.default_rng(1).uniform(0.8, 1.2, 10).repeat(2)
    for bk in backends:
        m6b = run_multicontrast_cr2(
            Y6b, X6b, np.vstack([c6, -c6]), groups="pooled", clusters=np.arange(20) // 2,
            size_factors=sf6b, use_sample_weights=False, fast_moments=False, c_huber=1.345, backend=bk,
        )
        np.testing.assert_allclose(m6b["contrast_p_raw"][107, 0], m6b["fit"]["p_raw"][107], rtol=1e-9, atol=1e-10)

    # 6. P1-7: eval_multicontrast_1d_native rejects undersized groups/clusters buffers before C++ call
    if nb.native_multicontrast_1d_available("native"):
        with pytest.raises(ValueError, match="groups"):
            nb.eval_multicontrast_1d_native(
                np.ones((1, 10)), np.ones((10, 1)), np.zeros(10),
                np.ones((1, 1)), np.ones((1, 1)), np.ones(10),
                np.ones(1), groups=[0],
            )
        with pytest.raises(ValueError, match="clusters"):
            nb.eval_multicontrast_1d_native(
                np.ones((1, 10)), np.ones((10, 1)), np.zeros(10),
                np.ones((1, 1)), np.ones((1, 1)), np.ones(10),
                np.ones(1), clusters=[0, 1],
            )

    # 7. P2-3 & P2-2: Saturated (1, 2e-12) Case-3 Fisher leverage & signed-weight constrained-null parity
    if nb.native_sep_helpers_available("native"):
        # P2-3: 26 blocks x 2 rows + 1 slope active only on row 1 -> exact saturated leverage h[0]=h[1]=1.0, trace=27
        N_p23, p2_p23 = 52, 26
        X_raw_23 = np.zeros((N_p23, 1 + p2_p23), dtype=np.float64)
        X_raw_23[1, 0] = 1.0
        for b in range(p2_p23):
            X_raw_23[2 * b : 2 * b + 2, 1 + b] = 1.0
        Q_23, _ = np.linalg.qr(X_raw_23, mode="reduced")
        X_work_23 = np.sqrt(N_p23) * Q_23
        w_23 = np.ones((1, N_p23), dtype=np.float64)
        w_23[0, 1] = 2e-12
        h_schur_23, _ = nb.eval_sep_fisher_h_native(X_work_23, w_23, X_raw=X_raw_23, need_h=True)
        h_dense_23, _ = nb.eval_sep_fisher_h_native(X_work_23, w_23, X_raw=None, need_h=True)
        assert h_schur_23 is not None and h_dense_23 is not None
        np.testing.assert_allclose(h_schur_23[0, :2], [1.0, 1.0], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(float(np.sum(h_schur_23[0])), 27.0, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(h_schur_23, h_dense_23, rtol=1e-10, atol=1e-10)

        # P2-2: Signed-weight constrained-null Schur vs dense parity (Case 1 r1=0 and Case 3 r1>0)
        rng_s = np.random.default_rng(202699)
        for X_raw_sw in (
            np.eye(17).repeat(4, axis=0),
            np.c_[np.tile([0.0, 1.0, 2.0, 3.0], 17), np.eye(17).repeat(4, axis=0)],
        ):
            N_sw, F_sw = X_raw_sw.shape
            Q_sw, _ = np.linalg.qr(X_raw_sw, mode="reduced")
            X_w_sw = np.sqrt(N_sw) * Q_sw
            M_sw = np.linalg.lstsq(X_w_sw, X_raw_sw, rcond=None)[0]
            c_raw_sw = np.zeros(F_sw, dtype=np.float64)
            c_raw_sw[0] = 1.0
            if F_sw == 17:
                c_raw_sw[1] = -1.0
            c_w_sw = np.linalg.lstsq(M_sw.T, c_raw_sw, rcond=None)[0]
            Y_sw = rng_s.poisson(15.0, size=(2, N_sw)).astype(np.float64)
            Y_sw[:, :4] = 0.0
            O_sw = np.zeros(N_sw, dtype=np.float64)
            phi_sw = np.full((2, N_sw), 0.2, dtype=np.float64)
            B_sw = np.zeros((2, F_sw), dtype=np.float64)
            rw_sw = np.ones((2, N_sw), dtype=np.float64)
            rw_sw[:, :2] = -0.5
            mu0_sch, nc_sch = nb.eval_sep_null_1d_native(
                X_w_sw, c_w_sw, Y_sw, O_sw, phi_sw, B_sw, rw_sw, X_raw=X_raw_sw, c_raw=c_raw_sw
            )
            mu0_den, nc_den = nb.eval_sep_null_1d_native(
                X_w_sw, c_w_sw, Y_sw, O_sw, phi_sw, B_sw, rw_sw, X_raw=None, c_raw=None
            )
            assert np.array_equal(nc_sch, nc_den)
            np.testing.assert_allclose(mu0_sch, mu0_den, rtol=1e-9, atol=1e-10)

    # 8. P2-4: Clustered omnibus G4_s tiled memory cap (<= 32 MiB at F=128, q=64) + numerical parity
    rng4 = np.random.default_rng(42)
    N4, F4, q4, P4 = 384, 128, 64, 192
    X4 = np.zeros((N4, F4), dtype=np.float64)
    for i in range(N4):
        X4[i, i % F4] = 1.0
    C4 = np.eye(q4, F4, dtype=np.float64)
    Y4 = rng4.poisson(30.0, size=(1, N4)).astype(np.float64)
    cl4 = np.repeat(np.arange(P4, dtype=np.int64), 2)
    fit4 = {
        "beta": np.full((1, F4), np.log(30.0), dtype=np.float64),
        "phi_group": np.full((1, 1), 0.1, dtype=np.float64),
        "sample_weights": np.ones(N4, dtype=np.float64),
        "converged": np.array([True]),
        "firth_converged": np.array([True]),
        "is_separated": np.array([False]),
    }
    orig_matmul = np.matmul
    max_out_bytes = [0]

    def _spy_matmul(a, b, *args, **kwargs):
        out = orig_matmul(a, b, *args, **kwargs)
        max_out_bytes[0] = max(max_out_bytes[0], out.nbytes)
        return out

    with patch.object(mc_mod.np, "matmul", side_effect=_spy_matmul):
        r4 = run_multicontrast_cr2(
            Y4, X4, C4, groups="pooled", clusters=cl4, size_factors=np.ones(N4),
            fit=fit4, c_huber=np.inf, backend="python", _compute_omnibus=True,
        )
    assert max_out_bytes[0] <= 32 * 1024 * 1024, f"G4_s matmul exceeded 32 MiB: {max_out_bytes[0]}"
    assert np.isfinite(float(r4["eta_htz"][0])) and float(r4["eta_htz"][0]) >= float(q4)


def test_r5_final_signoff_origin_and_v6_regressions():
    """Final sign-off regressions: P1-S1 implicit intercept +1e14, P2-S1 ±1e308 shear, P1-S2 v6 unequal clusters, P1-S3 multicontrast +1e15."""
    from unittest.mock import patch

    import quickmaffs.native_backend as nb
    from quickmaffs.multicontrast import run_multicontrast_cr2

    has_nat = nb.native_available()
    backends = ["python", "native"] if has_nat else ["python"]

    # 1. P1-S2: Legacy _v6 fallback with unequal cluster sizes [1, 1, 2, 4] * 2 matches _v8 (no extra cl_w factor)
    if has_nat:
        real_lib = nb._load_lib()

        class _V6OnlyLib:
            def __getattr__(self, name: str):
                if name.endswith(("_v7", "_v8")):
                    raise AttributeError(name)
                return getattr(real_lib, name)

        Y_v6 = np.array([[4096.0, 4098.0, 81.0, 82.0, 3.0, 2.0, 2.0, 3.0] + [0.0] * 8], dtype=np.float64)
        X_v6 = np.eye(2).repeat(8, axis=0)
        c_v6 = np.array([-1.0, 1.0], dtype=np.float64)
        cl_v6 = np.repeat(np.arange(8, dtype=np.int64), [1, 1, 2, 4] * 2)
        for bk_lib in (real_lib, _V6OnlyLib()):
            with patch.object(nb, "_load_lib", return_value=bk_lib):
                m_v6 = run_de(
                    Y_v6, X_v6, contrasts=[c_v6, -c_v6], clusters=cl_v6,
                    groups="pooled", size_factors=np.ones(16), backend="native",
                    use_sample_weights=False, fast_moments=False,
                )
                assert bool(m_v6["fit"]["firth_converged"][0]) is False
                assert not np.any(m_v6["testable"])
                assert np.all(m_v6["p_comp"] == 1.0)

    # 2. P1-S1: Schur multi-column implicit intercept + reference-coded FE blocks at +1e14 origin (single & multi)
    Y_o = np.tile([10.0, 20.0, 40.0, 80.0], 17)[None, :]
    D_o = np.eye(17).repeat(4, axis=0)
    arm0 = np.r_[np.ones(36), np.zeros(32)]
    arm1 = 1.0 - arm0
    imp_cases = [
        ("astra_implicit", np.c_[np.tile(np.eye(2), (34, 1)), D_o[:, 1:]], 1e14),
        ("carbon_rankdef_implicit", np.c_[arm0, arm1, D_o[:, 1:]], 1e14),
    ]
    for lbl, A_mat, shift_k in imp_cases:
        c_o = np.eye(A_mat.shape[1] + 1)[0]
        for multi in (False, True):
            for bk in backends:
                res_pair = {}
                for t_val in (0.0, shift_k):
                    X_t = np.c_[np.tile(np.arange(4.0), 17) + t_val, A_mat]
                    mode = dict(contrasts=[c_o, -c_o]) if multi else dict(contrast=c_o)
                    r_t = run_de(
                        Y_o, X_t, groups="pooled", size_factors=np.ones(68),
                        backend=bk, use_sample_weights=False, fast_moments=False, **mode,
                    )
                    res_pair[t_val] = (
                        bool(r_t["testable"].flat[0]),
                        float(r_t["lfc_log2"].flat[0]),
                        float(r_t["se_comp_log2"].flat[0]),
                        float(r_t["p_comp"].flat[0]),
                    )
                assert res_pair[0.0][0] is True and res_pair[shift_k][0] is True, f"P1-S1 {lbl} multi={multi} bk={bk}"
                np.testing.assert_allclose(res_pair[shift_k][1:], res_pair[0.0][1:], rtol=1e-10, atol=1e-35)

    # 3. P1-S3: Multicontrast & omnibus + reused fit origin invariance at +1e15 on both native and python
    X_0 = np.c_[np.tile(np.arange(4.0), 17), D_o]
    X_15 = np.c_[np.tile(np.arange(4.0), 17) + 1e15, D_o]
    c_sl = np.eye(18)[0]
    c_arm = np.zeros(18, dtype=np.float64)
    c_arm[1] = 1.0
    c_arm[2] = -1.0
    for bk in backends:
        # Astra exact full-partition multi 1e15
        r0 = run_de(
            Y_o, X_0, contrasts=[c_sl, -c_sl], groups="pooled", size_factors=np.ones(68),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        r15 = run_de(
            Y_o, X_15, contrasts=[c_sl, -c_sl], groups="pooled", size_factors=np.ones(68),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        assert bool(r15["testable"][0, 0]) is True
        np.testing.assert_allclose(r15["lfc_log2"], r0["lfc_log2"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(r15["se_comp_log2"], r0["se_comp_log2"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(r15["p_comp"], r0["p_comp"], rtol=1e-11, atol=1e-35)

        # Omnibus + arm-difference contrast + lossless reused fit handoff at 1e15
        m0 = run_multicontrast_cr2(
            Y_o, X_0, np.vstack([c_sl, c_arm]), groups="pooled", size_factors=np.ones(68),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        m15 = run_multicontrast_cr2(
            Y_o, X_15, np.vstack([c_sl, c_arm]), groups="pooled", size_factors=np.ones(68),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        m15_re = run_multicontrast_cr2(
            Y_o, X_15, np.vstack([c_sl, c_arm]), fit=m15["fit"], groups="pooled", size_factors=np.ones(68),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        np.testing.assert_allclose(m15["p_omnibus"], m0["p_omnibus"], rtol=1e-11, atol=1e-35)
        np.testing.assert_allclose(m15["contrast_p_raw"], m0["contrast_p_raw"], rtol=1e-11, atol=1e-35)
        np.testing.assert_allclose(m15_re["contrast_p_raw"], m0["contrast_p_raw"], rtol=1e-11, atol=1e-35)

    # 4. P2-S1: Opposite-sign ±1e308 covariate Schur shear guard keeps block_means & beta finite (explicit & implicit intercept)
    if has_nat:
        cov_ext = np.empty(68, dtype=np.float64)
        cov_ext[:4] = -1e308
        for b_i in range(1, 17):
            cov_ext[4 * b_i : 4 * b_i + 4] = np.array([0.95e308, 1.0e308, 1.05e308, 1.0e308])
        for X_308 in (
            np.c_[cov_ext, np.ones(68), D_o[:, 1:]],
            np.c_[cov_ext, arm0, arm1, D_o[:, 1:]],
        ):
            c_308 = np.eye(X_308.shape[1])[0]
            r_308 = run_de(
                Y_o, X_308, c_308, groups="pooled", size_factors=np.ones(68),
                backend="native", use_sample_weights=False, fast_moments=False,
            )
            assert bool(r_308["testable"][0]) is True
            assert bool(np.all(np.isfinite(r_308["fit"]["beta"])))


def test_r5_final_signoff_origin_detach_edge_cases():
    """Final sign-off R2 regressions: scaled-indicator c@u snapping, per-contrast _origin_shift reuse, and rank-deficient beta restoration."""
    import quickmaffs.native_backend as nb
    from quickmaffs.multicontrast import run_multicontrast_cr2

    has_nat = nb.native_available()
    backends = ["python", "native"] if has_nat else ["python"]
    x = np.tile(np.arange(4.0), 4)

    # 1. P1-1: Scaled indicator c @ u == 0 must not amplify FP residual by 1e15 (single & multi, both backends)
    Y1 = np.tile([1000.0, 2000.0, 4000.0, 8000.0], 4)[None, :]
    D1 = np.eye(2).repeat(8, axis=0) * np.array([1.0, 49.0])
    c1 = np.array([0.0, 1.0, -49.0], dtype=np.float64)
    for bk in backends:
        kw = dict(
            groups="pooled", size_factors=np.ones(16),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        for t_val in (0.0, 1e15):
            X1 = np.c_[x + t_val, D1]
            s1 = run_de(Y1, X1, c1, **kw)
            m1 = run_de(Y1, X1, contrasts=[c1, -c1], **kw)
            np.testing.assert_allclose(s1["p_comp"], [1.0], rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(m1["p_comp"], [[1.0, 1.0]], rtol=0.0, atol=1e-12)

    # 2. P1-2: Per-contrast fit dict preserves _origin_shift and matches shared fit reuse exactly on gene 139
    Y2 = np.random.default_rng(14).poisson(20.0 * np.exp(0.1 * x), (500, 16)).astype(np.float64)
    X2 = np.c_[np.ones(16), x + 1e15]
    c2 = np.array([0.0, 1.0], dtype=np.float64)
    for bk in backends:
        kw = dict(
            groups="pooled", size_factors=np.ones(16),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        r2 = run_de(Y2, X2, contrasts=[c2, -c2], **kw)
        f_sub = r2["contrasts"]["contrast_0"]["fit"]
        assert "_origin_shift" in f_sub
        m_shared = run_multicontrast_cr2(Y2, X2, np.vstack([c2, -c2]), fit=r2["fit"], **kw)
        m_sub = run_multicontrast_cr2(Y2, X2, np.vstack([c2, -c2]), fit=f_sub, **kw)
        np.testing.assert_allclose(
            m_sub["contrast_p_raw"], m_shared["contrast_p_raw"], rtol=0.0, atol=1e-14, equal_nan=True
        )
        np.testing.assert_allclose(
            m_sub["contrast_p_raw"][139, 0], m_shared["contrast_p_raw"][139, 0], rtol=0.0, atol=1e-14
        )

    # 3. P1-3: Rank-deficient shifted + unshifted collinear design restores beta consistent with fitted mu
    Y3 = np.tile([10.0, 20.0, 40.0, 80.0], 4)[None, :]
    X3 = np.c_[np.ones(16), x + 4e15, x]
    c3 = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    for bk in backends:
        kw = dict(
            groups="pooled", size_factors=np.ones(16),
            backend=bk, use_sample_weights=False, fast_moments=False,
        )
        m3 = run_multicontrast_cr2(Y3, X3, c3, **kw)
        mu_recon = np.exp(m3["beta"] @ X3.T)
        np.testing.assert_allclose(mu_recon, m3["mu"], rtol=1e-12, atol=1e-12)




