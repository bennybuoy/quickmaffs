"""Zero-SciPy tests for QuickMAFFS v1.2 Track B:
Exact McCarthy-Smyth TREAT, TMM + Geometric-Mean Log-WLS, and Continuous Pre-Normalised DE.
"""
from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs import (
    compute_continuous_ortho_multi_features,
    mccarthy_smyth_treat_p,
    run_continuous_de,
    run_de,
    run_de_dataframe,
    run_log_wls_de,
    run_proteomics_dataframe,
    tmm_norm_factors,
)
from quickmaffs._special import t_sf_two_sided


# ---------------------------------------------------------------------------
# 1. Exact McCarthy-Smyth (2009) Composite-Null TREAT
# ---------------------------------------------------------------------------


def test_mccarthy_smyth_treat_exact_identities_and_monotonicity() -> None:
    lfc = np.array([0.0, 0.1, 0.25, 0.5, 0.8, 1.5, -0.8], dtype=np.float64)
    se = np.full_like(lfc, 0.20)
    df = np.full_like(lfc, 12.0)

    # tau == 0 matches t_sf_two_sided to 0 ULP / < 1e-15
    p0 = mccarthy_smyth_treat_p(lfc, se, df, lfc_threshold=0.0)
    p_ref = np.asarray(t_sf_two_sided(np.abs(lfc) / se, df), dtype=np.float64)
    np.testing.assert_allclose(p0, p_ref, rtol=1e-14, atol=1e-15)

    # tau = 0.50: exact properties
    tau = 0.50
    p_tr = mccarthy_smyth_treat_p(lfc, se, df, lfc_threshold=tau)
    # lfc == 0 -> identically 1.0
    assert float(p_tr[0]) == 1.0
    # Sign symmetry: p(+0.8) == p(-0.8)
    assert float(p_tr[4]) == pytest.approx(float(p_tr[6]), rel=1e-14, abs=1e-15)
    # Boundary |lfc| == tau: exact 0.5 + 0.5 * t_sf_two_sided(2*tau/se, df)
    expected_bd = 0.5 + 0.5 * float(t_sf_two_sided(2.0 * tau / 0.20, 12.0))
    assert float(p_tr[3]) == pytest.approx(expected_bd, rel=1e-13, abs=1e-14)
    # Strictly decreasing across 0 < 0.1 < 0.25 < 0.5 < 0.8 < 1.5 (smooth below AND above tau!)
    for i in range(5):
        assert float(p_tr[i]) > float(p_tr[i + 1]), f"Not strictly monotone at index {i}: {p_tr}"
    # Strictly more powerful (smaller p) than crude 2*P(T >= (|lfc|-tau)/se) above tau
    p_crude_hi = float(t_sf_two_sided((0.8 - tau) / 0.20, 12.0))
    assert float(p_tr[4]) < p_crude_hi

    # Monotonicity in gamma_scale >= 0
    p_g0 = mccarthy_smyth_treat_p(1.2, 0.2, 12.0, lfc_threshold=0.5, gamma_scale=0.0)
    p_g1 = mccarthy_smyth_treat_p(1.2, 0.2, 12.0, lfc_threshold=0.5, gamma_scale=0.2)
    p_g2 = mccarthy_smyth_treat_p(1.2, 0.2, 12.0, lfc_threshold=0.5, gamma_scale=0.5)
    assert 0.0 < p_g0 < p_g1 < p_g2 < 1.0
    # At |theta| == 0 with gamma_scale > 0: still identically 1.0
    assert mccarthy_smyth_treat_p(0.0, 0.2, 12.0, lfc_threshold=0.5, gamma_scale=0.25) == pytest.approx(1.0, abs=1e-14)


def test_pipeline_run_de_wires_exact_treat_into_p_comp_and_p_scale() -> None:
    rng = np.random.default_rng(1201)
    G, N = 80, 16
    arm = np.array([0.0] * 8 + [1.0] * 8)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])
    mu = np.full((G, N), 120.0)
    mu[:15, 8:] *= 2.0 ** 0.20   # tiny real shift (< tau=0.50)
    mu[15:30, 8:] *= 2.0 ** 1.50  # large real shift (> tau=0.50)
    r = 1.0 / 0.08
    Y = rng.negative_binomial(r, r / (r + mu)).astype(np.float64)

    res0 = run_de(Y, X, c, gamma_scale=0.20, lfc_threshold=0.0, check_latent_clusters=False)
    res_tr = run_de(Y, X, c, gamma_scale=0.20, lfc_threshold=0.50, check_latent_clusters=False)

    # p_comp MUST change when lfc_threshold > 0 (fixes v1.1 bug where p_comp ignored lfc_threshold!)
    assert float(np.max(np.abs(res_tr["p_comp"] - res0["p_comp"]))) > 0.2
    # Exact formula check on testable rows for p_comp
    ok = res_tr["testable"]
    p_expected_comp = mccarthy_smyth_treat_p(
        res_tr["fit"]["lfc_log2"][ok],
        res_tr["se_comp_log2"][ok],
        res_tr["df_eff"][ok],
        lfc_threshold=0.50,
        gamma_scale=0.0,
    )
    np.testing.assert_allclose(res_tr["p_comp"][ok], p_expected_comp, rtol=1e-12, atol=1e-13)
    # Genes with |lfc| < 0.50 should NOT collapse to flat 1.0 (smooth ranking preserved!)
    small_mask = ok & (np.abs(res_tr["lfc_log2"]) > 0.10) & (np.abs(res_tr["lfc_log2"]) < 0.45)
    assert np.any(small_mask)
    assert np.all(res_tr["p_comp"][small_mask] < 0.999)
    # Scale p-value strictly >= compositional p-value for large genes above threshold
    big_mask = ok & (np.abs(res_tr["lfc_log2"]) > 1.0)
    assert np.any(big_mask)
    assert np.all(res_tr["p_scale"][big_mask] >= res_tr["p_comp"][big_mask] - 1e-12)

    # Multi-contrast run_de also wires exact TREAT identically to single-contrast
    X3 = np.column_stack([np.ones(N), arm, rng.normal(0.0, 1.0, size=N)])
    C3 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    res_m = run_de(
        Y, X3, contrasts={"arm": C3[0], "cov": C3[1]}, gamma_scale=0.15, lfc_threshold=0.50,
        c_huber=np.inf, eb_small_n_threshold=0.0, check_latent_clusters=False,
    )
    res_s = run_de(
        Y, X3, C3[0], gamma_scale=0.15, lfc_threshold=0.50,
        c_huber=np.inf, eb_small_n_threshold=0.0, check_latent_clusters=False,
    )
    np.testing.assert_allclose(res_m["p_comp"][:, 0], res_s["p_comp"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(res_m["p_scale"][:, 0], res_s["p_scale"], rtol=1e-7, atol=1e-8)
    # And at default c_huber=1.8, multi-contrast p_comp matches exact McCarthy-Smyth formula to < 1e-12
    res_m_def = run_de(
        Y, X3, contrasts={"arm": C3[0], "cov": C3[1]}, gamma_scale=0.15, lfc_threshold=0.50,
        check_latent_clusters=False,
    )
    ok_m = res_m_def["testable"][:, 0]
    p_m_exp = mccarthy_smyth_treat_p(
        res_m_def["lfc_log2"][ok_m, 0], res_m_def["se_comp_log2"][ok_m, 0],
        res_m_def["df_eff"][ok_m, 0], lfc_threshold=0.50, gamma_scale=0.0,
    )
    np.testing.assert_allclose(res_m_def["p_comp"][ok_m, 0], p_m_exp, rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Exact TMM Normalization
# ---------------------------------------------------------------------------


def test_tmm_norm_factors_invariance_and_asymmetry() -> None:
    rng = np.random.default_rng(1202)
    G, N = 500, 10
    base = rng.lognormal(4.5, 1.0, size=G)
    mu = np.tile(base[:, None], (1, N))
    # 20% of genes strongly up-regulated in second half -> raw library size is inflated!
    mu[:100, 5:] *= 6.0
    Y = rng.poisson(mu).astype(np.float64)

    nf = tmm_norm_factors(Y)
    assert nf.shape == (N,)
    assert float(np.exp(np.mean(np.log(nf)))) == pytest.approx(1.0, rel=1e-12, abs=1e-12)
    # Effective library size L = lib * nf should cancel the asymmetric library inflation on null genes!
    lib = np.sum(Y, axis=0)
    L_tmm = lib * nf
    # Ratio of mean(L_tmm[5:]) / mean(L_tmm[:5]) should be much closer to 1.0 than raw lib ratio (~2.0)
    raw_ratio = float(np.mean(lib[5:]) / np.mean(lib[:5]))
    tmm_ratio = float(np.mean(L_tmm[5:]) / np.mean(L_tmm[:5]))
    assert raw_ratio > 1.5
    assert abs(tmm_ratio - 1.0) < 0.15

    # Strict S_N (sample) and S_G (gene) permutation invariance < 1e-13
    pn = rng.permutation(N)
    pg = rng.permutation(G)
    nf_sn = tmm_norm_factors(Y[:, pn])
    nf_sg = tmm_norm_factors(Y[pg, :])
    np.testing.assert_allclose(nf_sn, nf[pn], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(nf_sg, nf, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Exact Algebraic Invariants (GL(P), S_N, S_G) & Exact Per-Feature WLS / Omnibus F
# ---------------------------------------------------------------------------


def test_continuous_and_log_wls_exact_algebraic_invariants() -> None:
    rng = np.random.default_rng(1203)
    G, N = 120, 18
    grp = np.repeat([0, 1, 2], 6)
    X = np.column_stack([(grp == 0).astype(float), (grp == 1).astype(float), (grp == 2).astype(float)])
    C = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    Y_cont = rng.normal(8.0, 0.5, size=(G, N))
    Y_cont[:15, 6:12] += 1.2
    Y_cont[10:25, 12:18] -= 1.0
    Y_cont[0, 2] += 6.0  # outlier to exercise Huber branch too!

    M = np.array([[2.3, -1.1, 0.5], [0.4, 3.7, -0.9], [-1.2, 0.8, 2.9]])
    pn = rng.permutation(N)
    pg = rng.permutation(G)
    inv_g = np.argsort(pg)

    r0 = run_continuous_de(Y_cont, X, contrasts=C, lfc_threshold=0.25, gamma_scale=0.1)
    r_gl = run_continuous_de(Y_cont, X @ M, contrasts=C @ M, lfc_threshold=0.25, gamma_scale=0.1)
    r_sn = run_continuous_de(Y_cont[:, pn], X[pn], contrasts=C, lfc_threshold=0.25, gamma_scale=0.1)
    r_sg = run_continuous_de(Y_cont[pg], X, contrasts=C, lfc_threshold=0.25, gamma_scale=0.1)

    for key in ("lfc_log2", "se_comp_log2", "p_comp", "p_scale", "omnibus_f_stat", "omnibus_p_raw"):
        np.testing.assert_allclose(r_gl[key], r0[key], rtol=1e-11, atol=1e-12, err_msg=f"GL(P) drift on {key}")
        np.testing.assert_allclose(r_sn[key], r0[key], rtol=1e-11, atol=1e-12, err_msg=f"S_N drift on {key}")
        np.testing.assert_allclose(r_sg[key][inv_g], r0[key], rtol=1e-11, atol=1e-12, err_msg=f"S_G drift on {key}")

    # GL(Q) contrast-space invariance of omnibus F (redundant + linearly mixed contrasts!)
    C_red = np.vstack([C, C[0] - C[1], 2.5 * C[0] + 0.7 * C[1]])
    r_red = run_continuous_de(Y_cont, X, contrasts=C_red)
    np.testing.assert_allclose(r_red["omnibus_f_stat"], r0["omnibus_f_stat"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r_red["omnibus_p_raw"], r0["omnibus_p_raw"], rtol=1e-11, atol=1e-12)

    # Same invariants on run_log_wls_de (counts -> TMM -> voom-LOWESS -> WLS -> EB -> TREAT)
    Y_cnt = rng.poisson(np.exp(np.clip(Y_cont * 0.6, 1.0, 8.0))).astype(np.float64)
    lw0 = run_log_wls_de(Y_cnt, X, contrasts=C, lfc_threshold=0.25, gamma_scale=0.1)
    lw_gl = run_log_wls_de(Y_cnt, X @ M, contrasts=C @ M, lfc_threshold=0.25, gamma_scale=0.1)
    lw_sn = run_log_wls_de(Y_cnt[:, pn], X[pn], contrasts=C, lfc_threshold=0.25, gamma_scale=0.1)
    lw_sg = run_log_wls_de(Y_cnt[pg], X, contrasts=C, lfc_threshold=0.25, gamma_scale=0.1)
    for key in ("lfc_log2", "se_comp_log2", "p_comp", "p_scale", "omnibus_f_stat", "omnibus_p_raw"):
        np.testing.assert_allclose(lw_gl[key], lw0[key], rtol=1e-11, atol=1e-12, err_msg=f"log_wls GL(P) on {key}")
        np.testing.assert_allclose(lw_sn[key], lw0[key], rtol=1e-11, atol=1e-12, err_msg=f"log_wls S_N on {key}")
        np.testing.assert_allclose(lw_sg[key][inv_g], lw0[key], rtol=1e-11, atol=1e-12, err_msg=f"log_wls S_G on {key}")


def test_exact_per_feature_weighted_covariance_and_single_contrast_f_identity() -> None:
    """Verify exact per-gene (X^T W_g X)^{-1} covariance (fixing limma's averaged cov.coefficients bug)."""
    rng = np.random.default_rng(1204)
    G, N = 40, 12
    arm = np.array([0.0] * 6 + [1.0] * 6)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])
    Y = rng.normal(5.0, 0.4, size=(G, N))
    W = np.ones((G, N), dtype=np.float64)
    # Gene 0 has 10x higher precision weight in arm 1; Gene 1 has 0.1x weight in arm 1!
    W[0, 6:] = 10.0
    W[1, 6:] = 0.1

    res = run_continuous_de(Y, X, c, weights=W, c_huber=np.inf, eb_robust=False, eb_trend=False)
    s2_post = res["eb_info"]["s2_post"]
    # Exact analytical c^T (X^T W_g X)^{-1} c = 1/sum(w_arm0) + 1/sum(w_arm1)
    vc0_exact = 1.0 / 6.0 + 1.0 / 60.0
    vc1_exact = 1.0 / 6.0 + 1.0 / 0.6
    assert float(res["se_comp_log2"][0]) == pytest.approx(math.sqrt(float(s2_post[0]) * vc0_exact), rel=1e-12)
    assert float(res["se_comp_log2"][1]) == pytest.approx(math.sqrt(float(s2_post[1]) * vc1_exact), rel=1e-12)
    # Single-contrast omnibus F == t^2 and omnibus_p_raw == p_comp to < 1e-13
    np.testing.assert_allclose(res["omnibus_f_stat"], res["t_stat"] ** 2, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(res["omnibus_p_raw"], res["p_comp"], rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Calibration, Outliers, Missingness, CR2 Clusters & OrthoMulti v2.1
# ---------------------------------------------------------------------------


def test_continuous_calibration_outliers_missingness_and_cr2() -> None:
    rng = np.random.default_rng(1205)
    G, npg = 600, 12
    N = 2 * npg
    arm = np.concatenate([np.zeros(npg), np.ones(npg)])
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])

    # Heteroskedastic + 5% giant outliers with 60 true DE genes
    is_de = np.zeros(G, dtype=bool)
    is_de[:60] = True
    sd0 = rng.uniform(0.25, 0.55, size=G)
    sd1 = sd0 * 2.5
    Y = np.empty((G, N), dtype=np.float64)
    Y[:, :npg] = rng.normal(7.0, sd0[:, None], size=(G, npg))
    Y[:, npg:] = rng.normal(7.0, sd1[:, None], size=(G, npg))
    Y[:60, npg:] += rng.choice([-1.0, 1.0], size=(60, 1)) * rng.uniform(0.7, 1.3, size=(60, 1))
    for gi in rng.choice(G, size=30, replace=False):
        Y[gi, int(rng.integers(0, N))] += rng.choice([-1.0, 1.0]) * 6.0

    # Inject NaN missingness on row 70 (partial, still testable) and row 71 (all-NaN -> untestable)
    Y[70, [0, 1, 12]] = np.nan
    Y[71, :] = np.nan

    res = run_continuous_de(Y, X, c)
    assert bool(res["testable"][70]) is True
    assert bool(res["testable"][71]) is False
    assert np.isnan(res["se_comp_log2"][71])
    called = res["testable"] & (res["q_comp"] <= 0.05)
    tp = int(np.sum(called & is_de))
    fp = int(np.sum(called & (~is_de)))
    assert tp >= 25, f"Expected strong TPR on het+outlier 12v12, got tp={tp}/60"
    assert fp / max(tp + fp, 1) <= 0.12, f"FDP inflated on het+outlier: fp={fp}, tp={tp}"

    # Clustered pure null: 12 clusters x 4 reps, strong cluster RE -> CR2 must yield 0 FPs!
    n_cl, m_cl = 12, 4
    N_cl = n_cl * m_cl
    cl = np.repeat(np.arange(n_cl), m_cl)
    arm_cl = np.repeat([0.0] * 6 + [1.0] * 6, m_cl)
    X_cl = np.column_stack([np.ones(N_cl), arm_cl])
    Y_cl = 10.0 + rng.normal(0.0, 0.8, size=(300, n_cl))[:, cl] + rng.normal(0.0, 0.25, size=(300, N_cl))
    r_cr2 = run_continuous_de(Y_cl, X_cl, c, clusters=cl)
    assert int(np.sum(r_cr2["q_comp"] <= 0.05)) == 0


def test_continuous_orthomulti_2g_noop_and_3g_boost() -> None:
    rng = np.random.default_rng(1206)
    G = 400
    # 1. Exact 0.0-ULP no-op on 2-group design
    N2 = 12
    X2 = np.column_stack([np.ones(N2), np.array([0.0] * 6 + [1.0] * 6)])
    c2 = np.array([0.0, 1.0])
    Y2 = rng.normal(7.0, 0.4, size=(G, N2))
    Y2[:40, 6:] += 0.9
    r_off = run_continuous_de(Y2, X2, c2, fdr_method="bh", ortho_multi="off")
    r_on = run_continuous_de(Y2, X2, c2, fdr_method="bh", ortho_multi="on")
    assert r_on["ortho_multi_info"]["active"] is False
    np.testing.assert_array_equal(r_on["q_comp"], r_off["q_comp"])

    # 2. 3-group correlated module boost + null calibration
    npg = 5
    N3 = 3 * npg
    grp = np.repeat([0, 1, 2], npg)
    X3 = np.column_stack([(grp == 0).astype(float), (grp == 1).astype(float), (grp == 2).astype(float)])
    c3 = np.array([-1.0, 1.0, 0.0])
    Y3 = rng.normal(7.0, 0.4, size=(G, N3))
    signs = rng.choice([-1.0, 1.0], size=50)
    Y3[:50, npg : 2 * npg] += signs[:, None] * 0.85
    Y3[:50, 2 * npg :] += signs[:, None] * 1.15
    feat = compute_continuous_ortho_multi_features(Y3, X3, c3, ortho_multi="on")
    assert feat["active"] is True
    r3_bh = run_continuous_de(Y3, X3, c3, fdr_method="bh", ortho_multi="off")
    r3_om = run_continuous_de(Y3, X3, c3, fdr_method="bh", ortho_multi="on")
    tp_bh = int(np.sum(r3_bh["q_comp"][:50] <= 0.05))
    tp_om = int(np.sum(r3_om["q_comp"][:50] <= 0.05))
    assert tp_om >= tp_bh, f"OrthoMulti should match or boost 3-group TPR: om={tp_om} vs bh={tp_bh}"


# ---------------------------------------------------------------------------
# 5. Adapters Integration & Zero-SciPy Subprocess Proof
# ---------------------------------------------------------------------------


def test_adapters_estimand_geometric_and_proteomics_eb_upgrade() -> None:
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1207)
    G, N = 120, 12
    sids = [f"S{j:02d}" for j in range(N)]
    gids = [f"G{i:03d}" for i in range(G)]
    arm = ["ctrl"] * 6 + ["trt"] * 6
    meta = pd.DataFrame({"arm": arm}, index=sids)

    # 1. run_de_dataframe(..., estimand="geometric", lfc_threshold=0.25)
    mu = np.full((G, N), 100.0)
    mu[:20, 6:] *= 3.0
    Y_cnt = rng.poisson(mu).astype(np.float64)
    df_cnt = pd.DataFrame(Y_cnt, index=gids, columns=sids)
    res_g = run_de_dataframe(df_cnt, meta, "~ arm", contrast=("arm", "trt", "ctrl"), estimand="geometric", lfc_threshold=0.25)
    assert res_g["estimand"] == "geometric"
    assert "summary" in res_g and len(res_g["summary"]) == G
    assert int(np.sum(res_g["q_comp"][:20] <= 0.05)) >= 15

    # 2. Unclustered run_proteomics_dataframe(..., mnar=False) default Phipson-Smyth EB upgrade vs eb_moderate=False
    Y_cont = rng.normal(7.0, 0.35, size=(G, N))
    Y_cont[:20, 6:] += 0.9
    df_y = pd.DataFrame(Y_cont, index=gids, columns=sids)
    rp_eb = run_proteomics_dataframe(df_y, meta, "~ arm", contrast=("arm", "trt", "ctrl"), mnar=False)
    rp_hc = run_proteomics_dataframe(df_y, meta, "~ arm", contrast=("arm", "trt", "ctrl"), mnar=False, eb_moderate=False)
    assert rp_eb["donor_evidence"] is not None
    assert "eb_info" in rp_eb
    assert int(np.sum(rp_eb["q_fdr"][:20] <= 0.05)) >= int(np.sum(rp_hc["q_fdr"][:20] <= 0.05))


def test_zero_scipy_strict_subprocess() -> None:
    code = (
        "import sys, numpy as np\n"
        "sys.modules['scipy'] = None\n"
        "import quickmaffs as qm\n"
        "rng = np.random.default_rng(7)\n"
        "X = np.column_stack([np.ones(12), [0]*6 + [1]*6])\n"
        "c = np.array([0.0, 1.0])\n"
        "Y = rng.poisson(50.0, size=(60, 12)).astype(float)\n"
        "r1 = qm.run_de(Y, X, c, estimand='geometric', lfc_threshold=0.25)\n"
        "r2 = qm.run_continuous_de(rng.normal(7.0, 0.4, size=(60, 12)), X, c, lfc_threshold=0.25)\n"
        "assert 'scipy' not in sys.modules or sys.modules['scipy'] is None\n"
        "assert np.all(np.isfinite(r1['p_comp'])) and np.all(np.isfinite(r2['p_comp']))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero-SciPy check failed: {proc.stderr}"


def test_codex_astra_edge_case_regressions() -> None:
    """Regression tests for all concrete Codex Astra math/numerical edge cases."""
    # 1. Exact cyclic-tie TMM S_N permutation invariance
    a = np.arange(1.0, 7.0)
    y_cyc = np.stack([a, np.roll(a, 1), np.roll(a, 2)], axis=1)
    nf0 = tmm_norm_factors(y_cyc)
    perm = [1, 0, 2]
    nf_p = tmm_norm_factors(y_cyc[:, perm])
    np.testing.assert_allclose(nf_p, nf0[perm], rtol=1e-13, atol=1e-13)

    # 2. Constant row must produce exact lfc=0, t=0, p=1 across arbitrary GL(P) codings
    X = np.eye(2).repeat(8, axis=0)
    M = np.array([[1.0, 0.0], [1.0, 1.0]])
    c = np.array([-1.0, 1.0])
    d1 = run_continuous_de(np.ones((1, 16)), X, c)
    d2 = run_continuous_de(np.ones((1, 16)), X @ M, c @ M)
    assert float(d1["t_stat"][0]) == 0.0 and float(d2["t_stat"][0]) == 0.0
    assert float(d1["p_comp"][0]) == 1.0 and float(d2["p_comp"][0]) == 1.0

    # 3. All-zero count gene under unequal library sizes MUST be untestable in run_log_wls_de
    rng = np.random.default_rng(77)
    Y_cnt = rng.poisson(50.0, size=(30, 12)).astype(np.float64)
    Y_cnt[:, 6:] *= 10.0  # 10x deeper sequencing in arm 1
    Y_cnt[0, :] = 0.0     # all-zero gene
    X2 = np.column_stack([np.ones(12), [0.0] * 6 + [1.0] * 6])
    r_lw = run_log_wls_de(Y_cnt, X2, np.array([0.0, 1.0]))
    assert bool(r_lw["testable"][0]) is False
    assert np.isnan(r_lw["se_comp_log2"][0])

    # 4. Partial-NaN row omnibus F matches t_stat^2 identically AND matches complete-row local bread variance
    Y_obs = rng.normal(7.0, 0.4, size=(40, 12))
    Y_obs[0, 0] += 5.5  # outlier triggering Huber!
    r_full = run_continuous_de(Y_obs, X2, np.array([0.0, 1.0]))
    Y_pad = np.hstack([Y_obs, np.full((40, 1), np.nan)])
    X_pad = np.vstack([X2, [1.0, 1.0]])
    r_pad = run_continuous_de(Y_pad, X_pad, np.array([0.0, 1.0]))
    assert float(r_pad["omnibus_f_stat"][0]) == pytest.approx(float(r_pad["t_stat"][0] ** 2), rel=1e-11, abs=1e-12)
    assert float(r_pad["eb_info"]["s2_raw"][0]) == pytest.approx(float(r_full["eb_info"]["s2_raw"][0]), rel=1e-11, abs=1e-12)

    # 5. estimand="geometric" rejects unsupported fdr_method="ihw" explicitly (no silent downgrade)
    with pytest.raises(ValueError, match="ihw"):
        run_de(Y_cnt, X2, np.array([0.0, 1.0]), estimand="geometric", fdr_method="ihw")


def test_limma415_vectorized_treat_gamma_star_and_zero_df_adjust() -> None:
    """Verify vectorized treat_gamma_star exact parity and Lun-Smyth exact-zero residual-df adjustment."""
    from quickmaffs.continuous import mccarthy_smyth_treat_p, treat_gamma_star

    # 1. Vectorized treat_gamma_star must match scalar bisection to < 1e-12 across diverse genes
    lfc = np.array([2.4, -1.8, 0.9, 0.1, 4.2], dtype=np.float64)
    se = np.array([0.15, 0.22, 0.12, 0.30, 0.08], dtype=np.float64)
    df = np.array([12.0, 6.0, 50.0, 8.0, 500.0], dtype=np.float64)
    gs_vec = treat_gamma_star(lfc, se, df, lfc_threshold=0.50, alpha=0.05)
    assert gs_vec[3] == 0.0
    for j in [0, 1, 2, 4]:
        p_at_g = float(
            mccarthy_smyth_treat_p(
                float(lfc[j]), float(se[j]), float(df[j]),
                lfc_threshold=0.50, gamma_scale=float(gs_vec[j]),
            )
        )
        assert abs(p_at_g - 0.05) < 1e-8

    # 2. Exact-zero residual-df loss on all-zero arm drops df_residual from 6 to 3 and is GL(P)/S_N invariant
    rng = np.random.default_rng(415)
    Y = rng.poisson(80.0, size=(80, 8)).astype(np.float64)
    Y[0, :4] = 0.0
    Y[0, 4:] = [74.0, 240.0, 109.0, 85.0]
    Y[1, :4] = [54.0, 23.0, 43.0, 28.0]
    Y[1, 4:] = 0.0
    X = np.column_stack([[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]]).astype(np.float64)
    c = np.array([-1.0, 1.0])
    r_adj = run_log_wls_de(Y, X, c, zero_df_adjust=True)
    r_raw = run_log_wls_de(Y, X, c, zero_df_adjust=False)
    assert float(r_adj["eb_info"]["df_residual"][0]) == 3.0
    assert float(r_adj["eb_info"]["df_residual"][1]) == 3.0
    assert float(r_adj["eb_info"]["df_residual"][2]) == 6.0
    assert float(r_raw["eb_info"]["df_residual"][0]) == 6.0
    # GL(P) + S_N invariance under exact-zero df adjustment
    M = np.array([[1.0, 0.0], [1.0, 1.0]])
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3])
    r_inv = run_log_wls_de(Y[:, perm], (X @ M)[perm], c @ M, zero_df_adjust=True)
    np.testing.assert_allclose(r_inv["p_comp"], r_adj["p_comp"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r_inv["eb_info"]["df_residual"], r_adj["eb_info"]["df_residual"], rtol=0, atol=0)

    # 3. Clean all-positive counts: zero_df_adjust=True must be 0.0-ULP identical to zero_df_adjust=False
    Y_clean = rng.poisson(80.0, size=(60, 8)).astype(np.float64) + 1.0
    rc1 = run_log_wls_de(Y_clean, X, c, zero_df_adjust=True)
    rc0 = run_log_wls_de(Y_clean, X, c, zero_df_adjust=False)
    assert np.array_equal(rc1["p_comp"], rc0["p_comp"])


def test_continuous_voom_and_cr2_openmp_thread_determinism() -> None:
    """Regression: 1-thread vs 4-thread OpenMP parity in qm_voom_weights_c & qm_continuous_cr2_huber_batch_c."""
    import quickmaffs._native_continuous as nc

    rng = np.random.default_rng(20261225)
    G, N = 512, 24
    arm = np.repeat([0.0, 1.0], N // 2)
    cov = np.linspace(-1.0, 1.0, N)
    X = np.column_stack([np.ones(N), arm, cov])
    Q_des, _ = np.linalg.qr(X, mode="reduced")
    Y_cnt = rng.poisson(50.0, size=(G, N)).astype(np.float64)
    lib = Y_cnt.sum(axis=0)
    E = np.log2((Y_cnt + 0.5) / (lib[None, :] + 1.0) * 1e6)
    valid_e = np.ones(G, dtype=bool)
    df_v = float(N - X.shape[1])

    try:
        nc.set_threads(1)
        w_ref = nc.voom_weights(E, valid_e, Q_des, df_v, lib, None)
        assert w_ref is not None
        nc.set_threads(4)
        for _ in range(4):
            w_mt = nc.voom_weights(E, valid_e, Q_des, df_v, lib, None)
            assert w_mt is not None
            np.testing.assert_allclose(w_mt, w_ref, rtol=1e-13, atol=1e-13)

        Y_cr2 = rng.normal(6.0, 0.7, size=(G, N))
        Y_cr2[rng.random((G, N)) < 0.08] = np.nan
        Y_cr2[:20, 0] += 12.0
        W_in = rng.uniform(0.5, 2.0, size=(G, N))
        beta_int = np.array([1.0, 0.0, 0.0])

        nc.set_threads(1)
        res_1 = nc.cr2_huber_batch(Y_cr2, W_in, X, beta_int, ch_w=1.8)
        assert res_1 is not None
        yc_1, wt_1, ys_1 = res_1
        nc.set_threads(4)
        for _ in range(4):
            res_4 = nc.cr2_huber_batch(Y_cr2, W_in, X, beta_int, ch_w=1.8)
            assert res_4 is not None
            yc_4, wt_4, ys_4 = res_4
            np.testing.assert_allclose(yc_4, yc_1, rtol=1e-13, atol=1e-13, equal_nan=True)
            np.testing.assert_allclose(wt_4, wt_1, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(ys_4, ys_1, rtol=1e-13, atol=1e-13)
    finally:
        nc.set_threads(1)



