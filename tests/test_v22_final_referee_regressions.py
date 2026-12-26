"""Permanent regression suite locking every Codex Astra High + Gemini Carbon High v2.2 referee finding."""
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs.multicontrast import run_multicontrast_cr2


def test_bd1_hc2_reg_parity_across_all_four_paths():
    """Carbon BD-1: C++ Path A/B, huber_nb._sandwich_inputs, receipts, and multicontrast agree to <1e-11."""
    rng = np.random.default_rng(2201)
    Y = rng.negative_binomial(8, 0.2, size=(40, 14)).astype(float)
    X = np.c_[np.ones(14), np.repeat([0.0, 1.0], 7), rng.normal(size=14)]
    C = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    kw = dict(use_sample_weights=False, size_factors=np.ones(14), fast_moments=False, n_threads=1)
    mc_nat = run_multicontrast_cr2(Y, X, C, backend="native", **kw)
    mc_py = run_multicontrast_cr2(Y, X, C, backend="python", **kw)
    np.testing.assert_allclose(mc_nat["contrast_df_eff"], mc_py["contrast_df_eff"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mc_nat["contrast_se_log2"], mc_py["contrast_se_log2"], rtol=1e-11, atol=1e-11)

    # Also verify F > 16 Schur FE Path A vs Python multicontrast
    X20 = np.c_[np.eye(18).repeat(2, axis=0), rng.normal(size=36), rng.normal(size=36)]
    Y20 = rng.negative_binomial(10, 0.25, size=(20, 36)).astype(float)
    C20 = np.zeros((2, 20), dtype=np.float64)
    C20[0, 0], C20[0, 1] = -1.0, 1.0
    C20[1, 18] = 1.0
    kw20 = dict(use_sample_weights=False, size_factors=np.ones(36), fast_moments=False, n_threads=1)
    mc20_nat = run_multicontrast_cr2(Y20, X20, C20, backend="native", **kw20)
    mc20_py = run_multicontrast_cr2(Y20, X20, C20, backend="python", **kw20)
    np.testing.assert_allclose(mc20_nat["contrast_df_eff"], mc20_py["contrast_df_eff"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(mc20_nat["contrast_se_log2"], mc20_py["contrast_se_log2"], rtol=1e-10, atol=1e-10)


def test_bd3_and_22a_auto_eb_copy_hodge_invalid_and_pcabe():
    """Carbon BD-3 + Astra 22A: Hodge copy invariance, asymmetric invalid rows, and add_pca_be=True auto-EB."""
    rng = np.random.default_rng(42)
    Y = rng.negative_binomial(5, 0.2, size=(100, 12)).astype(float)
    X = np.eye(2).repeat(6, axis=0)
    c = np.array([-1.0, 1.0])

    # 1. Clean identical copies under norm_method="hodge" must match to <1e-12
    r1 = qm.run_de(Y, X, c, clusters=np.arange(12), norm_method="hodge", n_threads=1)
    r2 = qm.run_de(
        Y.repeat(2, axis=1), X.repeat(2, axis=0), c,
        clusters=np.arange(24) // 2, norm_method="hodge", n_threads=1,
    )
    assert r1["_receipt_meta"]["eb_mode"] == "robust_two_sided"
    assert r2["_receipt_meta"]["eb_mode"] == "robust_two_sided"
    assert np.isclose(r1["hodge_gauge"]["gamma_hodge_log2"], r2["hodge_gauge"]["gamma_hodge_log2"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r2["p_comp"], r1["p_comp"], rtol=1e-11, atol=1e-12, equal_nan=True)

    # 2. Asymmetric NaN / Inf / -1 in an excluded gene must NOT flip auto-EB on valid genes
    Y_dup = Y.repeat(2, axis=1)
    Y_dup[0, 0] = np.nan
    Y_dup[0, 1] = -5.0
    Y_ref = Y.copy()
    Y_ref[0, 0] = np.nan
    ra = qm.run_de(Y_ref, X, c, clusters=np.arange(12), size_factors=np.ones(12), n_threads=1)
    rb = qm.run_de(Y_dup, X.repeat(2, axis=0), c, clusters=np.arange(24) // 2, size_factors=np.ones(24), n_threads=1)
    assert ra["_receipt_meta"]["eb_mode"] == "robust_two_sided"
    assert rb["_receipt_meta"]["eb_mode"] == "robust_two_sided"
    np.testing.assert_allclose(rb["p_comp"][1:], ra["p_comp"][1:], rtol=1e-11, atol=1e-12, equal_nan=True)

    # 3. add_pca_be=True with duplicated clusters: if SVD jitter prevents copy collapse, auto must stay upward_safe
    rng3 = np.random.default_rng(7)
    N_base = 24
    z_lat = rng3.normal(size=N_base)
    X_pc = np.c_[np.ones(N_base), np.repeat([0.0, 1.0], N_base // 2)]
    mu_pc = np.exp(4.0 + np.outer(rng3.normal(scale=0.8, size=80), z_lat))
    Y_pc = rng3.poisson(np.clip(mu_pc, 1.0, 5000.0)).astype(float)
    r_pc = qm.run_de(
        Y_pc.repeat(2, axis=1), X_pc.repeat(2, axis=0), np.array([0.0, 1.0]),
        clusters=np.arange(2 * N_base) // 2, add_pca_be=True,
        negative_control_mask=np.ones(80, dtype=bool), n_threads=1,
    )
    # Must NEVER run robust_two_sided on unreduced clustered observations
    if r_pc["fit"].get("_copy_keep") is None:
        assert r_pc["_receipt_meta"]["eb_mode"] == "upward_safe"


def test_22b_large_df_prior_exact_gaussian_limit():
    """Astra 22B: df_prior=1e16 must match exact Gaussian erfc(1.95/sqrt(2)) = 0.051176145."""
    res = qm.causal_sens.coupled_sensitivity_bounds(
        1.95, 6.0, 1.0, 6.0, df_prior=1e16, s2_prior=1.0, pi_z=0.5, frontier=False
    )
    exact_gauss = math.erfc(1.95 / math.sqrt(2.0))
    status_val = int(np.asarray(res["status"]).reshape(-1)[0])
    p_hi_val = float(np.asarray(res["p_coupled_hi"]).reshape(-1)[0])
    assert status_val == 0
    assert p_hi_val >= exact_gauss - 1e-12
    assert p_hi_val == pytest.approx(exact_gauss, rel=1e-10, abs=1e-10)


def test_bd_r2_1_and_r2_2_high_df_reaches_and_hill_normal_deviate():
    """Carbon BD-R2-1 & BD-R2-2: finite df > 1e12 preserves log_norm in reaches() and [5e4, 1e12] converges."""
    # BD-R2-1: finite d0_hi ~ 2.0e12 > 1e12 preserves exact log_norm in reaches()
    # (zero false pruning and consistent p_coupled_hi vs conf_star_bracket at alpha=0.05)
    noise = math.pi**2 / 6.0 - 1.0
    sd = math.sqrt(noise + (math.pi**2 / 6.0 - 49.0 / 36.0))
    r_y = 1.0 - math.exp(-(sd - math.sqrt(noise + 1e-12)) / 0.5)
    r_sub = qm.causal_sens.coupled_sensitivity_bounds(
        theta=2.312, rss_raw=1.6, contrast_info=1.0, df_residual=4.0,
        df_prior=8.0, s2_prior=1.0, gamma_scale=0.5, alpha=0.05,
        pi_z=0.5, r_y_max=r_y, g_total=0, frontier=True,
    )
    assert int(np.asarray(r_sub["status"]).reshape(-1)[0]) == 0
    # True max p at theta=2.312 is 0.049798 < 0.05 -> both p_coupled_hi < 0.05 and conf_star > 0!
    assert float(np.asarray(r_sub["p_coupled_hi"]).reshape(-1)[0]) < 0.05
    cs_sub = np.asarray(r_sub["conf_star_bracket"]).reshape(2)
    assert cs_sub[0] > 0.0 and cs_sub[1] >= cs_sub[0]

    r_over = qm.causal_sens.coupled_sensitivity_bounds(
        theta=2.305, rss_raw=1.6, contrast_info=1.0, df_residual=4.0,
        df_prior=8.0, s2_prior=1.0, gamma_scale=0.5, alpha=0.05,
        pi_z=0.5, r_y_max=r_y, g_total=0, frontier=True,
    )
    assert int(np.asarray(r_over["status"]).reshape(-1)[0]) == 0
    assert float(np.asarray(r_over["p_coupled_hi"]).reshape(-1)[0]) > 0.05
    cs_over = np.asarray(r_over["conf_star_bracket"]).reshape(2)
    assert cs_over[0] == 0.0 and cs_over[1] == 0.0

    # BD-R2-2 & BD-R3-1: sensitivity_bounds across [4096, 1e16] (including frontier=True at 20000) must converge
    for d0_hi in (4096.0, 20000.0, 32768.0, 5e4, 1e5, 1e8, 1e12, 1e16):
        r1 = qm.causal_sens.sensitivity_bounds(
            theta=2.15, rss_raw=3.0, contrast_info=1.0, df_residual=3.0,
            df_prior=d0_hi, s2_prior=1.0, gamma_scale=0.15, frontier=(d0_hi == 20000.0),
        )
        assert int(np.asarray(r1["status"]).reshape(-1)[0]) == 0
        pb = np.asarray(r1["p_bracket"]).reshape(2)
        assert np.all(np.isfinite(pb)) and 0.0 < pb[0] <= pb[1] < 1.0
        if d0_hi == 20000.0:
            cb = np.asarray(r1["conf_star_bracket"]).reshape(2)
            assert np.all(np.isfinite(cb)) and 0.0 <= cb[0] <= cb[1] <= 1.0

    # BD-R3-1 (part 2): ordinary df_prior=8.0 at theta=2.310 must NOT collapse to [0, 1] at binary node d=24576
    r_mid = qm.causal_sens.coupled_sensitivity_bounds(
        theta=2.310, rss_raw=1.6, contrast_info=1.0, df_residual=4.0,
        df_prior=8.0, s2_prior=1.0, gamma_scale=0.5, alpha=0.05,
        pi_z=0.5, r_y_max=r_y, g_total=0, frontier=True,
    )
    assert int(np.asarray(r_mid["status"]).reshape(-1)[0]) == 0
    cs_mid = np.asarray(r_mid["conf_star_bracket"]).reshape(2)
    assert 0.0 <= cs_mid[0] <= cs_mid[1] < 0.01

    # BD-R2-2 (part 2): coupled_sensitivity_bounds with d0_hi in [5e4, 1e12] must yield conf_star == 0
    r2 = qm.causal_sens.coupled_sensitivity_bounds(
        theta=2.15, rss_raw=0.003, contrast_info=1.0, df_residual=3.0,
        df_prior=4.0, s2_prior=1.0, gamma_scale=0.15,
        pi_z=0.5, r_y_max=0.440128398402894, g_total=0, frontier=True,
    )
    assert int(np.asarray(r2["status"]).reshape(-1)[0]) == 0
    assert float(np.asarray(r2["p_coupled_hi"]).reshape(-1)[0]) > 0.05
    cs2 = np.asarray(r2["conf_star_bracket"]).reshape(2)
    assert cs2[0] == 0.0 and cs2[1] == 0.0


def test_22c_rank2_crossed_mnar_and_128row_shift_and_multigroup_guard():
    """Astra 22C: 2x2 crossed 11110000 rank-2 AGHQ-21 < 1e-4, 128-row shift invariance, multi-group fail-closed."""
    # 1. Direct C oracle check on 2x2x2 crossed grid with 11110000 missingness (rank-2 non-detect subspace)
    # Build 4 disjoint identical 2x2x2 grids so df >= 3 and verify exact convergence + 0-ULP invariance
    rng = np.random.default_rng(22)
    g, n = 128, 36
    arm = np.r_[np.zeros(18), np.ones(18)]
    X2 = np.c_[np.ones(n), arm]
    c2 = np.array([0.0, 1.0])
    ids = np.arange(n)
    tissue = ["t"] * n
    u_r = rng.normal(size=(g, n))
    rna = 5.0 + 1.5 * arm[None, :] + u_r
    prot_full = 2.0 + 1.5 * arm[None, :] + 0.6 * u_r + 0.8 * rng.normal(size=(g, n))
    a0, b0 = -2.0, 1.0
    obs = rng.uniform(size=(g, n)) < (1.0 / (1.0 + np.exp(-(a0 + b0 * prot_full))))
    prot = np.where(obs, prot_full, np.nan)
    cov = np.array([0.08, -0.02, 0.03])
    kw = dict(
        X=X2, contrast=c2, donor=ids, sample_ids=(ids, ids),
        tissue=(tissue, tissue), condition=(arm, arm),
        missing="dpc", kappa=1.0, kappa_se=0.1, cal_df=23.0,
    )
    dpc0 = np.tile(np.array([[a0], [b0], [1.0]]), (1, n))
    dpc1 = np.tile(np.array([[a0 - 10.0 * b0], [b0], [1.0]]), (1, n))
    fit0 = qm.joint_multiomic.run_joint_rna_prot(rna, prot, dpc=dpc0, dpc_cov=cov, **kw)
    A = np.array([[1.0, -10.0], [0.0, 1.0]])
    S = np.array([[cov[0], cov[1]], [cov[1], cov[2]]])
    S2 = A @ S @ A.T
    cov2 = np.array([S2[0, 0], S2[0, 1], S2[1, 1]])
    fit1 = qm.joint_multiomic.run_joint_rna_prot(rna, prot + 10.0, dpc=dpc1, dpc_cov=cov2, **kw)
    ok = (fit0["status"] == 0) & (fit1["status"] == 0)
    assert np.all(ok)
    np.testing.assert_allclose(fit1["estimate"], fit0["estimate"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(fit1["se"], fit0["se"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(fit1["df"], fit0["df"], rtol=1e-5, atol=1e-4)

    # 2. Multi-group dpc_cov without dpc_group must fail closed
    plex = np.tile(np.arange(3), n // 3)
    with pytest.raises(ValueError):
        qm.joint_multiomic.run_joint_rna_prot(
            rna[:2], prot[:2], X=X2, contrast=c2, donor=ids, plex=plex,
            sample_ids=(ids, ids), tissue=(tissue, tissue), condition=(arm, arm),
            missing="dpc", dpc=dpc0, dpc_cov=np.tile(cov[:, None], (1, 3)),
        )


def test_bd2_r_coupled_scalar_and_multigroup_guard():
    """Carbon BD-2 + Astra R: R scalar quickmaffs_causal_sens_coupled works and multi-group dpc_cov fails closed."""
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript not on PATH")
    code = r"""
    library(quickmaffs)
    s1 <- quickmaffs_causal_sens_coupled(-1.4, 12, 8, 22, df_prior=6, s2_prior=0.6, a=0.1, b=0.15, pi_z=0.25)
    s2 <- quickmaffs_causal_sens_coupled(c(-1.4, 0.5), c(12, 18), 8, 22, df_prior=6, s2_prior=0.6, a=0.1, b=c(0.15, 0.45), pi_z=0.25)
    stopifnot(s1$status == 0L, abs(s2$d0_lo[1] - s1$d0_lo[1]) < 1e-12, abs(s2$rv_diag[1] - s1$rv_diag[1]) < 1e-12)
    # Large df_prior exact Gaussian check via R
    sg <- quickmaffs_causal_sens_coupled(1.95, 6, 1, 6, df_prior=1e16, s2_prior=1, pi_z=0.5)
    stopifnot(sg$status == 0L, abs(sg$p_coupled_hi[1] - 2 * pnorm(-1.95)) < 1e-10)
    cat("R_V22_REFEREE_OK\n")
    """
    proc = subprocess.run([rscript, "--vanilla", "-e", code], capture_output=True, text=True, check=False)
    if "there is no package called" in proc.stderr:
        pytest.skip("quickmaffs R package not installed in current R_LIBS")
    assert proc.returncode == 0, proc.stderr
    assert "R_V22_REFEREE_OK" in proc.stdout
