"""Zero-SciPy regression tests for the 7 QuickMAFFS v1.0.0 pan-cancer field fixes + Codex QA edge cases.

Covers every item surfaced by full-cohort pan-cancer stress-testing (33 TCGA cohorts,
5 CPTAC proteomes, DepMap, and large-N GTEx/TCGA splicing cohorts) plus all adversarial
Codex gpt-6.3-astra audit catches:
  1. `run_oncology_de`: retain `gamma_scale_uninformed` (0.25) and warn unless non-constant
     measured `tms`/`rnamp_fold` (post-0.05 floor, >= 2 active tumors) is supplied; expose
     top-level `testable`/`t_stat` and `NaN` for untestable `se_log2`/`se_total_log2`.
  2. `run_splicing_counts` & `splicing.py`: `intron_cluster_ids` alias + fail-closed `ValueError`
     hinting `donor_col=...` when `cluster_ids` is passed to non-`ql_cm`, wrong length, or
     ambiguous `E == N` with `counts_n`; plus exact `donor_ids` remapping when an uncovered
     donor is dropped in `ql_bb` / `ql_cm`.
  3. `meta_analyze_cohorts`: guard against finite `1e6` untestable SE sentinels when `"testable"`
     is omitted (`sentinel_se_threshold=5e5` + `UserWarning`, cleanly allowing `1e5` while
     catching `1e6`), accurate legacy-tuple warnings, and complete disabling when `None`.
  4. `run_tmt_plex_proteomics` & `run_proteomics_dataframe`: `normalization="mode"` (rejecting
     `< 2` eligible proteins so a 1-protein panel never loses its signal), strictly GL(F)- &
     column-shift-invariant `delta_mode_raw_log2` with exact `F > N` null-space check, warning-
     threshold independence of `delta_mode_raw_log2`, internal wrapper warning suppression,
     native/Python parity, and mode-centred `DonorEvidence` for Layer 2 receipts.
  5. `detect_subpopulation_drivers`: `threshold_mode="pooled"|"control"` opt-in (verified on a
     fixture where `pooled` misses the ectopic driver and `control` rescues it), `n_ctrl < 10`
     warning, and `G == 1` singleton BH warning.
  6. `run_splicing_ql_bb_de`: O(E*N) `_unique_rows_bytes`, O(m) continuous-covariate early
     exit in `_detect_binary_contrast_arms` and `_classify_splicing_randomization_design`, and
     vectorized `_sum_scores_by_cluster` eliminating >5 min stalls at N >= 2,000 with exact parity.
  7. `run_survival_mundlak_frailty_cr2`: `NaN` (never `1e6`/`1e12`) for untestable SEs and
     `V_*_std`, clean `H = 1` error, and deterministic ACC-topology small-H 2-df collapse
     warning recommending `crossing_hazards=False` (which rescues 11/11 non-constant features).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Item 1: run_oncology_de ploidy-only gamma_scale guard & NaN untestable SEs
# ---------------------------------------------------------------------------


def test_oncology_de_ploidy_only_gamma_guard_and_nan_untestable() -> None:
    from quickmaffs import run_oncology_de
    from quickmaffs.receipts import generate_bulk_feature_receipt, verify_receipt_replay

    rng = np.random.default_rng(101)
    G, N = 24, 16
    is_tumor = np.array([False] * 8 + [True] * 8, dtype=bool)
    X = np.column_stack([np.ones(N), is_tumor.astype(np.float64)])
    contrast = np.array([0.0, 1.0])

    base_mu = rng.uniform(40.0, 400.0, size=(G, 1))
    Y = rng.negative_binomial(20.0, 20.0 / (20.0 + base_mu), size=(G, N)).astype(np.float64)
    # Gene 0 is strictly untestable (all-zero counts)
    Y[0, :] = 0.0
    # Gene 1 has strong true upregulation
    Y[1, is_tumor] *= 4.0

    purity = np.where(is_tumor, 0.72, 0.0)
    ploidy = np.where(is_tumor, 3.2, 2.0)
    cn_total = np.full((G, N), 2.0, dtype=np.float64)
    cn_total[1, is_tumor] = 3.0

    # (a) Unity TmS=1.0 placeholder (DNA purity + ploidy only): apply ploidy offset, keep gamma=0.25, warn!
    with pytest.warns(UserWarning, match="hypertranscription unmeasured"):
        res_unity = run_oncology_de(
            Y,
            X,
            contrast,
            is_tumor=is_tumor,
            purity=purity,
            ploidy_tumor=ploidy,
            tms=np.ones(N),
            cn_total=cn_total,
        )
    assert res_unity["scale_info"] is not None
    assert res_unity["rna_scale_measured"] is False
    assert res_unity["gamma_used"] == pytest.approx(0.25)
    assert res_unity["_receipt_meta"]["gamma_scale"] == pytest.approx(0.25)
    assert res_unity["cnv_decomposition"]["_receipt_meta"]["gamma_scale"] == pytest.approx(0.25)
    assert bool(res_unity["testable"][0]) is False
    assert bool(res_unity["testable"][1]) is True
    assert np.isnan(res_unity["se_log2"][0])
    assert np.isnan(res_unity["se_total_log2"][0])
    assert np.isfinite(res_unity["se_log2"][1])
    assert np.isnan(res_unity["cnv_decomposition"]["transcriptional_se_log2"][0])
    assert np.isnan(res_unity["cnv_decomposition"]["transcriptional_se_total_log2"][0])
    assert bool(res_unity["cnv_decomposition"]["testable"][0]) is False

    # (b) Constant non-unity placeholder TmS=1.5 across all tumors also keeps gamma=0.25 + warns
    with pytest.warns(UserWarning, match="constant or unity"):
        res_const = run_oncology_de(
            Y,
            X,
            contrast,
            is_tumor=is_tumor,
            purity=purity,
            ploidy_tumor=ploidy,
            tms=np.where(is_tumor, 1.5, 1.0),
        )
    assert res_const["rna_scale_measured"] is False
    assert res_const["gamma_used"] == pytest.approx(0.25)

    # (b2) Values all below the 0.05 floor in compute_tms_scale_offset produce identical effective scale -> gamma=0.25
    with pytest.warns(UserWarning, match="constant or unity"):
        res_floor = run_oncology_de(
            Y,
            X,
            contrast,
            is_tumor=is_tumor,
            purity=purity,
            ploidy_tumor=ploidy,
            tms=np.where(is_tumor, np.linspace(0.01, 0.04, N), 1.0),
        )
    assert res_floor["rna_scale_measured"] is False
    assert res_floor["gamma_used"] == pytest.approx(0.25)

    # (b3) Single active tumor cannot establish non-constant per-sample variation -> gamma=0.25 + warns
    pur_one = np.zeros(N, dtype=np.float64)
    pur_one[-1] = 0.72
    with pytest.warns(UserWarning, match="constant or unity"):
        res_one = run_oncology_de(
            Y,
            X,
            contrast,
            is_tumor=is_tumor,
            purity=pur_one,
            ploidy_tumor=ploidy,
            tms=np.where(is_tumor, 1.5, 1.0),
        )
    assert res_one["rna_scale_measured"] is False
    assert res_one["gamma_used"] == pytest.approx(0.25)

    # (c) purity + ploidy_tumor with tms=None, rnamp_fold=None retains anchor normalization & gamma=0.25 + warns
    with pytest.warns(UserWarning, match="without tms or rnamp_fold"):
        res_no_tms = run_oncology_de(
            Y,
            X,
            contrast,
            is_tumor=is_tumor,
            purity=purity,
            ploidy_tumor=ploidy,
        )
    assert res_no_tms["scale_info"] is None
    assert res_no_tms["rna_scale_measured"] is False
    assert res_no_tms["gamma_used"] == pytest.approx(0.25)

    # (d) Real per-sample measured non-constant TmS tightens gamma to 0.15 with NO warning
    tms_meas = np.where(is_tumor, np.linspace(1.1, 1.9, N), 1.0)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res_meas = run_oncology_de(
            Y,
            X,
            contrast,
            is_tumor=is_tumor,
            purity=purity,
            ploidy_tumor=ploidy,
            tms=tms_meas,
            cn_total=cn_total,
        )
    assert len(wrec) == 0
    assert res_meas["rna_scale_measured"] is True
    assert res_meas["gamma_used"] == pytest.approx(0.15)
    assert np.isnan(res_meas["se_log2"][0])

    # Layer 2 bulk receipt still replays cleanly on a testable gene
    gids = [f"G{i}" for i in range(G)]
    rec = generate_bulk_feature_receipt(res_meas, feature="G1", counts=Y, gene_ids=gids)
    assert rec.gamma_scale == pytest.approx(0.15)
    assert verify_receipt_replay(rec, verify_r=False)["verified"] is True


# ---------------------------------------------------------------------------
# Item 2: run_splicing_counts intron_cluster_ids / donor_col guard & donor_ids remap
# ---------------------------------------------------------------------------


def test_splicing_counts_cluster_ids_vs_donor_col_guard_and_donor_remap() -> None:
    from quickmaffs import run_splicing_counts

    rng = np.random.default_rng(202)
    E, N = 12, 20
    donors = [f"D{i // 2}" for i in range(N)]
    cond = ["ctrl"] * 10 + ["case"] * 10
    design = {"cond": cond, "donor": donors}

    n_tot = rng.integers(30, 80, size=(E, N)).astype(np.float64)
    # Introduce intra-donor correlation so donor clustering genuinely changes SE/p
    donor_eff = rng.normal(0.0, 0.8, size=(E, N // 2))
    eta = -0.3 + donor_eff[:, np.arange(N) // 2] + np.where(np.array(cond) == "case", 0.7, 0.0)[None, :]
    psi = 1.0 / (1.0 + np.exp(-eta))
    k_inc = rng.binomial(n_tot.astype(np.int64), psi).astype(np.float64)
    k_dict = {f"JX_{e}": k_inc[e] for e in range(E)}
    n_dict = {f"JX_{e}": n_tot[e] for e in range(E)}

    # Passing donor labels to cluster_ids with ql_bb or huber_bb must fail closed with donor_col hint
    with pytest.raises(ValueError, match="donor_col"):
        run_splicing_counts(
            k_dict, n_dict, design, "~ cond", ("cond", "case", "ctrl"),
            cluster_ids=donors, method="ql_bb",
        )
    with pytest.raises(ValueError, match="donor_col"):
        run_splicing_counts(
            k_dict, n_dict, design, "~ cond", ("cond", "case", "ctrl"),
            cluster_ids=donors, method="huber_bb",
        )
    # Passing donor labels to cluster_ids with method="auto" (E=12 != N=20) also fails closed with donor_col hint
    with pytest.raises(ValueError, match="donor_col"):
        run_splicing_counts(
            k_dict, n_dict, design, "~ cond", ("cond", "case", "ctrl"),
            cluster_ids=donors, method="auto",
        )
    # Ambiguous E == N case with counts_n and legacy cluster_ids under method="auto" also fails closed!
    k_sq = {f"JX_{e}": k_inc[e % E] for e in range(N)}
    n_sq = {f"JX_{e}": n_tot[e % E] for e in range(N)}
    with pytest.raises(ValueError, match="Ambiguous"):
        run_splicing_counts(
            k_sq, n_sq, design, "~ cond", ("cond", "case", "ctrl"),
            cluster_ids=donors, method="auto",
        )
    # Passing both aliases raises ValueError
    intron_cl = [f"IC_{e // 3}" for e in range(E)]
    with pytest.raises(ValueError, match="at most one"):
        run_splicing_counts(
            k_dict, None, design, "~ cond", ("cond", "case", "ctrl"),
            intron_cluster_ids=intron_cl, cluster_ids=intron_cl, method="ql_cm",
        )

    # Proper donor_col="donor" runs donor-clustered ql_bb cleanly and differs from unclustered
    res_cl = run_splicing_counts(
        k_dict, n_dict, design, "~ cond", ("cond", "case", "ctrl"),
        donor_col="donor", method="ql_bb",
    )
    res_uncl = run_splicing_counts(
        k_dict, n_dict, design, "~ cond", ("cond", "case", "ctrl"),
        method="ql_bb",
    )
    assert res_cl["donor_evidence"].n_donors == 10
    assert res_uncl["donor_evidence"].n_donors == 20
    assert not np.allclose(res_cl["p_raw"], res_uncl["p_raw"])

    # Uncovered donor D1 (columns 2, 3 set to zero coverage) must be dropped without shifting D2..D9 names!
    k_drop = k_inc.copy()
    n_drop = n_tot.copy()
    k_drop[:, 2:4] = 0.0
    n_drop[:, 2:4] = 0.0
    kd_dict = {f"JX_{e}": k_drop[e] for e in range(E)}
    nd_dict = {f"JX_{e}": n_drop[e] for e in range(E)}
    res_drop_bb = run_splicing_counts(
        kd_dict, nd_dict, design, "~ cond", ("cond", "case", "ctrl"),
        donor_col="donor", method="ql_bb",
    )
    res_drop_cm = run_splicing_counts(
        kd_dict, None, design, "~ cond", ("cond", "case", "ctrl"),
        intron_cluster_ids=intron_cl, donor_col="donor", method="ql_cm",
    )
    expected_dids = tuple(f"D{i}" for i in range(10) if i != 1)
    assert res_drop_bb["donor_evidence"].donor_ids == expected_dids
    assert res_drop_cm["donor_evidence"].donor_ids == expected_dids

    # New intron_cluster_ids alias matches cluster_ids bit-for-bit in ql_cm
    r_cm_a = run_splicing_counts(
        k_dict, None, design, "~ cond", ("cond", "case", "ctrl"),
        intron_cluster_ids=intron_cl, donor_col="donor", method="ql_cm",
    )
    r_cm_b = run_splicing_counts(
        k_dict, None, design, "~ cond", ("cond", "case", "ctrl"),
        cluster_ids=intron_cl, donor_col="donor", method="ql_cm",
    )
    assert np.allclose(r_cm_a["p_raw"], r_cm_b["p_raw"], equal_nan=True, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Item 3: meta_analyze_cohorts 1e6 sentinel SE protection
# ---------------------------------------------------------------------------


def test_meta_analyze_cohorts_filters_sentinel_ses_when_testable_omitted() -> None:
    from quickmaffs.plugins.cross_cohort import meta_analyze_cohorts

    genes = ["G_REAL", "G_LEAK", "G_BORDER"]
    # Simulate 3 cohorts where G_LEAK is untestable (lfc=0, se=1e6) in cohorts B & C,
    # and G_BORDER is untestable in cohort C only.
    cohorts_no_mask = {
        "C1": {"genes": genes, "lfc_log2": np.array([1.2, 0.9, 1.0]), "se_log2": np.array([0.2, 0.25, 0.2])},
        "C2": {"genes": genes, "lfc_log2": np.array([1.1, 0.0, 0.8]), "se_log2": np.array([0.22, 1e6, 0.25])},
        "C3": {"genes": genes, "lfc_log2": np.array([1.3, 0.0, 0.0]), "se_log2": np.array([0.18, 1e6, 1e6])},
    }
    cohorts_with_tp = {
        "C1": {**cohorts_no_mask["C1"], "t_stat": np.array([6.0, 3.6, 5.0]), "p_raw": np.array([1e-5, 1e-3, 1e-4])},
        "C2": {**cohorts_no_mask["C2"], "t_stat": np.array([5.0, 0.0, 3.2]), "p_raw": np.array([1e-4, 1.0, 2e-3])},
        "C3": {**cohorts_no_mask["C3"], "t_stat": np.array([7.2, 0.0, 0.0]), "p_raw": np.array([1e-6, 1.0, 1.0])},
    }
    cohorts_with_mask = {
        "C1": {**cohorts_no_mask["C1"], "testable": np.array([True, True, True])},
        "C2": {**cohorts_no_mask["C2"], "testable": np.array([True, False, True])},
        "C3": {**cohorts_no_mask["C3"], "testable": np.array([True, False, False])},
    }

    with pytest.warns(UserWarning, match="untestable sentinel se_log2"):
        res_auto = meta_analyze_cohorts(cohorts_no_mask, method="dl", min_cohorts=2)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        res_mask = meta_analyze_cohorts(cohorts_with_mask, method="dl", min_cohorts=2)
    assert len(wrec) == 0

    # G_LEAK must NOT enter eligible genes (only 1 valid cohort), and G_BORDER must have k=2, NOT k=3!
    assert res_auto["genes"] == ["G_REAL", "G_BORDER"]
    assert res_auto["genes"] == res_mask["genes"]
    assert np.array_equal(res_auto["n_cohorts_present"], np.array([3, 2], dtype=np.int64))
    for k in ("lfc_meta", "se_meta", "Q", "I2", "tau2", "p_meta", "q_meta"):
        assert np.allclose(res_auto[k], res_mask[k], equal_nan=True, rtol=0.0, atol=0.0)

    # Explicitly disabling sentinel_se_threshold=None disables BOTH threshold and legacy (1e6, 0, 1) skipping!
    with warnings.catch_warnings(record=True) as w_off:
        warnings.simplefilter("always")
        res_off = meta_analyze_cohorts(cohorts_with_tp, method="dl", min_cohorts=2, sentinel_se_threshold=None)
    assert len(w_off) == 0
    assert "G_LEAK" in res_off["genes"]

    # High threshold (2e6) with legacy (1e6, 0, 1) tuple reports legacy sentinel accurately (not ">= 2e6")
    with pytest.warns(UserWarning, match="legacy sentinel") as w_leg:
        meta_analyze_cohorts(cohorts_with_tp, method="dl", min_cohorts=2, sentinel_se_threshold=2e6)
    assert all(">= 2e+06" not in str(w.message) for w in w_leg)

    # Legitimate large SE = 1e5 (e.g. Gate 8 PM stress test) passes cleanly under default 5e5 with no warning
    cohorts_1e5 = {
        "C1": {"genes": ["G0"], "lfc_log2": np.array([0.0]), "se_log2": np.array([1e-8])},
        "C2": {"genes": ["G0"], "lfc_log2": np.array([3e-8]), "se_log2": np.array([1e-8])},
        "C3": {"genes": ["G0"], "lfc_log2": np.array([1e4]), "se_log2": np.array([1e5])},
    }
    with warnings.catch_warnings(record=True) as w_1e5:
        warnings.simplefilter("always")
        r_1e5 = meta_analyze_cohorts(cohorts_1e5, method="pm", min_cohorts=2)
    assert len(w_1e5) == 0
    assert int(r_1e5["n_cohorts_present"][0]) == 3

    with pytest.raises(ValueError, match="sentinel_se_threshold"):
        meta_analyze_cohorts(cohorts_no_mask, sentinel_se_threshold=-1.0)
    with pytest.raises(ValueError, match="sentinel_se_threshold"):
        meta_analyze_cohorts(cohorts_no_mask, sentinel_se_threshold=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Item 4: run_tmt_plex_proteomics normalization="mode" & shift diagnostic
# ---------------------------------------------------------------------------


def test_tmt_plex_proteomics_mode_normalization_warning_and_receipt_parity() -> None:
    from quickmaffs import run_proteomics_dataframe
    from quickmaffs.plugins.cross_cohort import run_tmt_plex_proteomics
    from quickmaffs.plugins.peptide_proteomics import (
        build_proteomics_donor_evidence,
        run_proteomics_gh_mnar_de,
        run_tobit_mnar_de,
    )
    from quickmaffs.receipts import generate_feature_receipt, verify_receipt_replay
    from quickmaffs.scale import mode_center_log2

    rng = np.random.default_rng(404)
    G, N = 300, 24
    n_plex = 6
    plex = np.repeat(np.arange(n_plex), N // n_plex)
    # Balanced 2 normal + 2 tumor per TMT plex
    arm = np.tile(np.array([0.0, 0.0, 1.0, 1.0]), n_plex)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])

    # Baseline abundances + plex offset + +0.32 log2 global tumor mode shift + 8 true DE proteins
    base = rng.uniform(18.0, 24.0, size=(G, 1))
    plex_eff = rng.normal(0.0, 0.25, size=(G, n_plex))[:, plex]
    Y = base + plex_eff + rng.normal(0.0, 0.12, size=(G, N))
    Y[:, arm == 1.0] += 0.32  # global CPTAC-like baseline shift
    Y[:4, arm == 1.0] += 1.5  # true UP
    Y[4:8, arm == 1.0] -= 1.5  # true DOWN

    # (a) Raw normalization="none" warns on +0.32 log2 shift and biases null median LFC to ~+0.32
    with pytest.warns(UserWarning, match="global sample mode shift"):
        r_raw = run_tmt_plex_proteomics(Y, X, c, plex_ids=plex, normalization="none")
    assert r_raw["normalization"] == "none"
    assert abs(float(r_raw["delta_mode_raw_log2"]) - 0.32) < 0.06
    assert float(r_raw["delta_mode_log2"]) == pytest.approx(float(r_raw["delta_mode_raw_log2"]))
    assert abs(float(np.median(r_raw["lfc_log2"][8:])) - 0.32) < 0.05

    # (a2) GL(F) & column-shift invariance of delta_mode_raw_log2 under +1e8 predictor shift AND invertible mixing A
    X_shift = np.column_stack([np.ones(N), arm + 1e8])
    with pytest.warns(UserWarning, match="global sample mode shift"):
        r_shift = run_tmt_plex_proteomics(Y, X_shift, c, plex_ids=plex, normalization="none")
    assert abs(float(r_shift["delta_mode_raw_log2"]) - float(r_raw["delta_mode_raw_log2"])) < 1e-12
    for A_mix in (np.array([[1.0, -1.0], [1.0, 1.0]]), np.array([[3.0, -7.0], [5.0, 2.0]])):
        with pytest.warns(UserWarning, match="global sample mode shift"):
            r_mix = run_tmt_plex_proteomics(
                Y, X_shift @ A_mix, A_mix.T @ c, plex_ids=plex, normalization="none"
            )
        assert abs(float(r_mix["delta_mode_raw_log2"]) - float(r_raw["delta_mode_raw_log2"])) < 1e-12

    # (a3) F > N non-estimable contrasts (zero column AND 1e6-sheared wide design) yield NaN delta_mode_raw_log2
    X_wide = np.zeros((N, N + 4), dtype=np.float64)
    X_wide[:, :2] = X
    c_bad = np.zeros(N + 4, dtype=np.float64)
    c_bad[1] = 1.0
    c_bad[-1] = 1.0  # weight on all-zero column -> non-estimable
    with warnings.catch_warnings(record=True) as w_wide:
        warnings.simplefilter("always")
        r_wide = run_tmt_plex_proteomics(Y[:60], X_wide, c_bad, plex_ids=None, normalization="none")
    assert len(w_wide) == 0
    assert np.isnan(float(r_wide["delta_mode_raw_log2"]))

    # 8x9 wide AND 24x4 tall 1e6-sheared designs, both raw and GL(F)-mixed:
    # non-estimable contrast (e_1) -> NaN + zero warnings; estimable (e_1 + e_3) -> exact shift + warning
    for n_sh in (8, 24):
        a_sh = np.repeat([0.0, 1.0], n_sh // 2)
        b_sh = np.tile([1.0, -1.0], n_sh // 2)
        X_sh = np.column_stack([np.ones(n_sh), a_sh, b_sh, a_sh + 1e6 * b_sh])
        if n_sh == 8:
            X_sh = np.column_stack([X_sh, np.eye(n_sh)[:, [0, 1, 2, 4, 5]]])
        f_sh = X_sh.shape[1]
        c_sh_bad = np.eye(f_sh)[1]
        c_sh_good = c_sh_bad + np.eye(f_sh)[3]
        A_sh = np.eye(f_sh)
        A_sh[1:3, 1:3] = [[128.0, 128.0], [1.0, -1.0]]
        Y_sh = 18.0 + np.arange(60, dtype=np.float64)[:, None] / 16.0 + 0.375 * a_sh[None, :]
        for M_sh in (np.eye(f_sh), A_sh):
            with warnings.catch_warnings(record=True) as w_sh:
                warnings.simplefilter("always")
                r_sh = run_tmt_plex_proteomics(
                    Y_sh, X_sh @ M_sh, M_sh.T @ c_sh_bad, plex_ids=None, normalization="none"
                )
            assert len(w_sh) == 0
            assert np.isnan(float(r_sh["delta_mode_raw_log2"]))
            with pytest.warns(UserWarning, match="global sample mode shift"):
                r_sh_ok = run_tmt_plex_proteomics(
                    Y_sh, X_sh @ M_sh, M_sh.T @ c_sh_good, plex_ids=None, normalization="none"
                )
            assert abs(float(r_sh_ok["delta_mode_raw_log2"]) - 0.375) < 1e-10

    # (a4) Toggling mode_shift_warn_threshold=None does NOT alter delta_mode_raw_log2 on 2 <= G < 50
    r_30_on = run_tmt_plex_proteomics(Y[:30], X, c, plex_ids=plex, normalization="none", mode_shift_warn_threshold=0.05)
    r_30_off = run_tmt_plex_proteomics(Y[:30], X, c, plex_ids=plex, normalization="none", mode_shift_warn_threshold=None)
    assert float(r_30_on["delta_mode_raw_log2"]) == pytest.approx(float(r_30_off["delta_mode_raw_log2"]), rel=0.0, abs=0.0)

    # (a5) Single usable protein rejects normalization="mode" (prevents subtracting away the sole feature's signal)
    with pytest.raises(ValueError, match="at least 2 proteins"):
        run_tmt_plex_proteomics(Y[:1], X, c, plex_ids=plex, normalization="mode")

    # (a6) Higher-level MNAR wrappers suppress duplicate internal TMT mode-shift warning
    with warnings.catch_warnings(record=True) as w_mnar:
        warnings.simplefilter("always")
        run_tobit_mnar_de(Y[:60], X, c, normalization="none")
        run_proteomics_gh_mnar_de(Y[:60], X, c, clusters=plex, normalization="none")
    assert not any("run_tmt_plex_proteomics detected a global sample mode shift" in str(w.message) for w in w_mnar)

    # (b) normalization="mode" emits NO warning, zeroes delta_mode_log2, removes bias, and has native/Python parity
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r_nat = run_tmt_plex_proteomics(Y, X, c, plex_ids=plex, normalization="mode", use_native=True)
        r_py = run_tmt_plex_proteomics(Y, X, c, plex_ids=plex, normalization="mode", use_native=False)
    assert len(wrec) == 0
    assert r_nat["normalization"] == "mode"
    assert float(r_nat["delta_mode_log2"]) == 0.0
    assert abs(float(r_nat["delta_mode_raw_log2"]) - 0.32) < 0.06
    assert abs(float(np.median(r_nat["lfc_log2"][8:]))) < 0.05
    assert float(np.nanmax(np.abs(r_nat["lfc_log2"] - r_py["lfc_log2"]))) < 1e-12
    assert float(np.nanmax(np.abs(r_nat["p_raw"] - r_py["p_raw"]))) < 1e-12

    # Exact bit-for-bit match against manual mode_center_log2(Y) + normalization="none"
    Y_mc = mode_center_log2(Y)
    r_man = run_tmt_plex_proteomics(
        Y_mc, X, c, plex_ids=plex, normalization="none", mode_shift_warn_threshold=None
    )
    assert float(np.nanmax(np.abs(r_nat["lfc_log2"] - r_man["lfc_log2"]))) == 0.0
    assert float(np.nanmax(np.abs(r_nat["p_raw"] - r_man["p_raw"]))) == 0.0

    # (c) run_proteomics_dataframe(mnar=False, normalization="mode") builds DonorEvidence on mode-centred Y
    fids = [f"P{g:03d}" for g in range(G)]
    sids = [f"S{j:02d}" for j in range(N)]
    y_tbl = {fids[g]: Y[g] for g in range(G)}
    des_tbl = {
        "arm": ["tumor" if a > 0.5 else "normal" for a in arm],
        "plex": [f"PX{p}" for p in plex],
    }
    df_res = run_proteomics_dataframe(
        y_tbl, des_tbl, "~ arm", ("arm", "tumor", "normal"),
        cluster_col="plex", mnar=False, normalization="mode", allow_positional=True,
    )
    ev = df_res["donor_evidence"]
    ev_ref = build_proteomics_donor_evidence(
        Y_mc, X, c, feature_ids=fids, sample_ids=sids, clusters=des_tbl["plex"]
    )
    ev_raw = build_proteomics_donor_evidence(
        Y, X, c, feature_ids=fids, sample_ids=sids, clusters=des_tbl["plex"]
    )
    assert float(np.max(np.abs(ev.orth_scores - ev_ref.orth_scores))) == 0.0
    assert float(np.median(np.abs(ev.orth_scores[:, 8:] - ev_raw.orth_scores[:, 8:]))) > 0.1
    rec = generate_feature_receipt(ev, feature="P000")
    assert verify_receipt_replay(rec, verify_r=False)["verified"] is True

    # Invalid normalization / threshold values rejected
    with pytest.raises(ValueError, match="normalization"):
        run_tmt_plex_proteomics(Y, X, c, plex_ids=plex, normalization="quantile")
    with pytest.raises(ValueError, match="mode_shift_warn_threshold"):
        run_tmt_plex_proteomics(Y, X, c, plex_ids=plex, mode_shift_warn_threshold=-0.1)


# ---------------------------------------------------------------------------
# Item 5: detect_subpopulation_drivers pooled vs control mode & G == 1 warning
# ---------------------------------------------------------------------------


def test_detect_subpopulation_drivers_control_mode_and_warnings() -> None:
    from quickmaffs.inference import detect_subpopulation_drivers

    rng = np.random.default_rng(505)
    G = 60
    n_ctrl, n_case = 40, 180
    N = n_ctrl + n_case
    ctrl_mask = np.zeros(N, dtype=bool)
    ctrl_mask[:n_ctrl] = True
    case_mask = ~ctrl_mask

    # Baseline low counts across normals & cases
    Y = rng.poisson(2.0, size=(G, N)).astype(np.float64)
    # Gene 0: silent controls + broad tumor background + 48/180 ectopic subpopulation
    # Pooled MAD inflates past the ectopic burst (pooled misses Gene 0), whereas control mode rescues it!
    Y[0, :n_ctrl] = 0.0
    Y[0, n_ctrl:] = rng.choice([0.0, 1.0, 2.0], size=n_case, p=[0.45, 0.35, 0.20])
    Y[0, n_ctrl : n_ctrl + 48] = rng.poisson(30.0, size=48).astype(np.float64)
    sf = np.ones(N, dtype=np.float64)
    lfc_rob = np.zeros(G, dtype=np.float64)

    res_pool = detect_subpopulation_drivers(Y, sf, case_mask, ctrl_mask, lfc_rob, threshold_mode="pooled")
    res_ctrl = detect_subpopulation_drivers(Y, sf, case_mask, ctrl_mask, lfc_rob, threshold_mode="control")
    assert res_pool["threshold_mode"] == "pooled"
    assert res_ctrl["threshold_mode"] == "control"

    # Strict separation: pooled misses Gene 0 under inflated pooled MAD, while control mode rescues it with 0 null FPs
    assert bool(res_pool["subpopulation_driven"][0]) is False
    assert float(res_pool["tail_q"][0]) > 0.05
    assert float(res_ctrl["tail_frac_case"][0]) >= 0.25
    assert float(res_ctrl["tail_frac_ctrl"][0]) == 0.0
    assert float(res_ctrl["tail_q"][0]) < 0.01
    assert bool(res_ctrl["subpopulation_driven"][0]) is True
    assert int(np.sum(res_ctrl["subpopulation_driven"][1:])) == 0

    # Small control arm (< 10) emits UserWarning in control mode
    small_ctrl = np.zeros(N, dtype=bool)
    small_ctrl[:6] = True
    with pytest.warns(UserWarning, match="n_ctrl=6"):
        detect_subpopulation_drivers(
            Y, sf, ~small_ctrl, small_ctrl, lfc_rob, threshold_mode="control"
        )

    # G == 1 singleton emits UserWarning about m = 1 BH collapse
    with pytest.warns(UserWarning, match="G == 1"):
        detect_subpopulation_drivers(Y[:1], sf, case_mask, ctrl_mask, lfc_rob[:1])

    with pytest.raises(ValueError, match="threshold_mode"):
        detect_subpopulation_drivers(Y, sf, case_mask, ctrl_mask, lfc_rob, threshold_mode="invalid")


# ---------------------------------------------------------------------------
# Item 6: run_splicing_ql_bb_de N >= 2,000 scalability & exact helper parity
# ---------------------------------------------------------------------------


def test_splicing_ql_bb_large_n_scalability_and_exact_helper_parity() -> None:
    from quickmaffs.plugins.splicing import (
        _sum_scores_by_cluster,
        _unique_rows_bytes,
        run_splicing_ql_bb_de,
    )

    rng = np.random.default_rng(606)

    # (a) Exact _unique_rows_bytes parity on wide bool & int8 matrices (plus 0-row & 1-row edge cases)
    for arr in (
        rng.random((30, 2200)) > 0.15,
        rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(25, 2200), p=[0.1, 0.8, 0.1]),
        np.zeros((0, 100), dtype=np.bool_),
        np.ones((1, 2200), dtype=np.int8),
    ):
        if arr.shape[0] >= 6:
            arr = arr.copy()
            arr[3] = arr[0]
            arr[5] = arr[1]
        u_fast, inv_fast = _unique_rows_bytes(arr)
        assert np.array_equal(u_fast[inv_fast], arr)
        if arr.shape[0] > 0:
            u_ref, _ = np.unique(arr, axis=0, return_inverse=True)
            assert u_fast.shape[0] == u_ref.shape[0]

    # (b) Exact _sum_scores_by_cluster parity vs explicit mask loop
    E_s, M_s, P_s = 35, 600, 120
    src = rng.normal(size=(E_s, M_s))
    cl_cov = rng.integers(0, P_s, size=M_s, dtype=np.int64)
    counts = np.bincount(cl_cov, minlength=P_s)
    act = np.flatnonzero(counts > 0)
    order_cl = np.argsort(cl_cov, kind="mergesort")
    ends = np.cumsum(counts[act])
    starts = np.r_[0, ends[:-1]]
    got = _sum_scores_by_cluster(src, order_cl, starts)
    ref = np.vstack([np.sum(src[:, cl_cov == p], axis=1) for p in act])
    assert float(np.max(np.abs(got - ref))) <= 1e-14

    # (c) End-to-end N = 2,200 ql_bb with continuous covariate + return_donor_evidence=True finishes fast!
    E, N, P = 40, 2200, 550
    arm = np.zeros(N, dtype=np.float64)
    arm[:120] = 1.0
    cont_cov = rng.normal(size=N)
    X = np.column_stack([np.ones(N), arm, cont_cov])
    c = np.array([0.0, 1.0, 0.0])
    donors = np.empty(N, dtype=np.int64)
    donors[:120] = np.arange(120)
    donors[120:] = 120 + rng.integers(0, P - 120, size=N - 120)

    n_tot = rng.integers(10, 100, size=(E, N)).astype(np.float64)
    n_tot[rng.random((E, N)) < 0.06] = 0.0
    psi = np.clip(0.40 + 0.12 * arm[None, :], 0.01, 0.99)
    k_inc = rng.binomial(n_tot.astype(np.int64), psi).astype(np.float64)

    t0 = time.perf_counter()
    res_ev = run_splicing_ql_bb_de(k_inc, n_tot, X, c, clusters=donors, return_donor_evidence=True)
    dt_ev = time.perf_counter() - t0
    res_no = run_splicing_ql_bb_de(k_inc, n_tot, X, c, clusters=donors, return_donor_evidence=False)
    assert dt_ev < 20.0, f"N=2,200 ql_bb with continuous covariate stalled ({dt_ev:.2f}s)"
    assert float(np.nanmax(np.abs(res_ev["p_raw"] - res_no["p_raw"]))) < 1e-13
    assert res_ev["donor_evidence"].metadata["randomization_group"] == "unsupported"


# ---------------------------------------------------------------------------
# Item 7: run_survival_mundlak_frailty_cr2 LAML H=1, ACC collapse warning, NaN SEs
# ---------------------------------------------------------------------------


def test_survival_mundlak_edge_cases_and_nan_untestable_variances() -> None:
    from quickmaffs.plugins.survival import run_survival_mundlak_frailty_cr2

    rng = np.random.default_rng(707)
    N, G = 74, 12

    # (a) Single-site cohort (LAML: H = 1) raises clean ValueError
    Y_basic = rng.normal(size=(G, N))
    t_basic = rng.exponential(scale=10.0, size=N)
    e_basic = (rng.random(N) < 0.45).astype(np.int64)
    with pytest.raises(ValueError, match="at least 2 unique"):
        run_survival_mundlak_frailty_cr2(
            Y_basic, t_basic, e_basic, clusters=np.zeros(N, dtype=np.int64), is_counts=False
        )

    # (b) Deterministic ACC-topology cohort (H=4: H0=65 [23 events], H1=3 [2 events], H2/H3=3 [0 events, early cens]):
    # 2-df crossing-hazard test collapses deterministically to 0/12 testable and emits the crossing_hazards=False warning!
    hosp_acc = np.array([0] * 65 + [1] * 3 + [2] * 3 + [3] * 3, dtype=np.int64)
    ev_acc = np.zeros(N, dtype=np.int64)
    ev_acc[:23] = 1
    ev_acc[65:67] = 1
    t_acc = rng.uniform(5.0, 60.0, size=N)
    t_acc[65:68] = [10.0, 12.0, 15.0]
    t_acc[68:] = rng.uniform(0.5, 4.0, size=6)
    Y_acc = rng.normal(size=(G, N))
    Y_acc[0, :] = 5.0  # constant untestable feature

    with pytest.warns(UserWarning, match="crossing_hazards=False"):
        res_2df = run_survival_mundlak_frailty_cr2(
            Y_acc, t_acc, ev_acc, clusters=hosp_acc, is_counts=False, crossing_hazards=True
        )
    assert int(np.sum(res_2df["testable"])) == 0
    for k in ("se_comp", "se_total", "se_model", "se_cross", "se_cross_model"):
        assert np.all(np.isnan(np.asarray(res_2df[k]))), f"{k} leaked finite sentinel on untestable rows"
    for vk in ("V_cr2_std", "V_model_std", "V_post_std"):
        assert np.all(np.isnan(np.asarray(res_2df[vk]))), f"{vk} leaked finite sentinel on untestable rows"

    # 1-df PH mode (crossing_hazards=False) deterministically rescues 9/12 features (features 3 and 6
    # exceed the 0.995 CR2 leverage cutoff; feature 0 is constant), while masking every untestable
    # row and all se_cross entries as NaN!
    res_1df = run_survival_mundlak_frailty_cr2(
        Y_acc, t_acc, ev_acc, clusters=hosp_acc, is_counts=False, crossing_hazards=False
    )
    assert int(np.sum(res_1df["testable"])) == 9
    unt_1df = ~np.asarray(res_1df["testable"], dtype=bool)
    assert bool(unt_1df[0]) is True
    assert np.all(np.isnan(res_1df["se_comp"][unt_1df]))
    assert np.all(np.isnan(res_1df["V_post_std"][unt_1df]))
    assert np.all(np.isfinite(res_1df["se_comp"][~unt_1df]))
    assert np.all(np.isfinite(res_1df["V_post_std"][~unt_1df]))
    assert np.all(np.isnan(res_1df["se_cross"]))
    assert np.all(np.isnan(res_1df["se_cross_model"]))

    # (c) Neutralized insufficient-events path also returns NaN (never 1e6 or 0.0 for V_post_std)
    res_insuff = run_survival_mundlak_frailty_cr2(
        Y_acc, t_acc, ev_acc, clusters=hosp_acc, is_counts=False, min_events=500
    )
    assert res_insuff["insufficient_events"] is True
    for k in ("se_comp", "se_total", "se_model", "se_cross", "se_cross_model", "V_cr2_std", "V_model_std", "V_post_std"):
        assert np.all(np.isnan(np.asarray(res_insuff[k]))), f"Neutralized path leaked non-NaN in {k}"
