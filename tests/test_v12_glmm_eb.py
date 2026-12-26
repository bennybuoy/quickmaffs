"""Comprehensive unit, invariance, KR97 parity, calibration, and edge-case tests for QuickMAFFS v1.2 GLMM-EB."""
from __future__ import annotations

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs.glmm_eb import fit_smyth_eb_robust, run_glmm_pair_eb, run_glmm_reml_eb
from quickmaffs.receipts import _resolve_rscript_bin


def _has_r() -> bool:
    return _resolve_rscript_bin() is not None


def test_glp_and_sn_invariance_complete_and_missing() -> None:
    """Verify exact GL(P) shear/scaling and S_N sample-permutation invariance (< 1e-12)."""
    rng = np.random.default_rng(1201)
    m_sizes = np.array([3, 5, 4, 6, 3, 7])
    N = int(m_sizes.sum())
    cl = np.repeat(np.arange(len(m_sizes)), m_sizes)
    arm = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])[cl]
    cov = rng.normal(size=N)
    X = np.column_stack([np.ones(N), arm, cov])
    c = np.array([0.0, 1.0, 0.0])

    F = 40
    u_cl = rng.normal(0.0, 0.5, size=(F, len(m_sizes)))
    Y = 6.0 + u_cl[:, cl] + rng.normal(0.0, 0.35, size=(F, N))
    Y[:5] += 1.2 * arm[None, :]

    for add_missing in (False, True):
        Ym = Y.copy()
        if add_missing:
            miss = rng.random(Ym.shape) < 0.20
            Ym[miss] = np.nan

        base = qm.run_glmm_dataframe(Ym, X, c, cluster_id=cl, eb_moderate=True)

        # 1. GL(P) shear + extreme decade rescaling
        T = np.array([[1e-5, 2.0, -0.3], [0.5e-5, 3.0, 1.1], [0.0, -0.7, 1e5]])
        X_t = X @ T
        c_t = T.T @ c
        res_glp = qm.run_glmm_dataframe(Ym, X_t, c_t, cluster_id=cl, eb_moderate=True)
        for key in ("delta", "se", "df", "t_stat", "p_bh", "q_bh", "p_fwer", "var_residual", "var_cluster_1"):
            np.testing.assert_allclose(res_glp[key], base[key], rtol=1e-12, atol=1e-12, equal_nan=True)

        # 2. S_N sample permutation
        perm = rng.permutation(N)
        res_sn = qm.run_glmm_dataframe(Ym[:, perm], X[perm], c, cluster_id=cl[perm], eb_moderate=True)
        for key in ("delta", "se", "df", "t_stat", "p_bh", "q_bh", "p_fwer", "var_residual", "var_cluster_1"):
            np.testing.assert_allclose(res_sn[key], base[key], rtol=1e-12, atol=1e-12, equal_nan=True)


def test_exact_dense_kr97_and_reml_fisher_parity() -> None:
    """Verify unmoderated REML + Kenward-Roger SE and df match brute-force dense N x N KR97 to < 1e-12."""
    rng = np.random.default_rng(1202)
    m_sizes = np.array([2, 4, 6, 3, 5, 7, 4])
    N = int(m_sizes.sum())
    cl = np.repeat(np.arange(len(m_sizes)), m_sizes)
    arm = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])[cl]
    within = (np.arange(N) % 2).astype(float)
    X = np.column_stack([np.ones(N), arm, within])
    c = np.array([0.0, 1.0, 0.0])

    # Single feature with 20% missingness and strongly positive tau^2
    u = rng.normal(0.0, 1.2, size=(1, len(m_sizes)))
    Y = 5.0 + u[:, cl] + rng.normal(0.0, 0.3, size=(1, N))
    Y[0, rng.random(N) < 0.20] = np.nan

    res = run_glmm_reml_eb(Y, X, c, cl, eb_moderate=False)
    assert int(res["status"][0]) == 0
    sig2 = float(res["var_residual"][0])
    tau2 = float(res["var_cluster_1"][0])

    # Dense N_o x N_o KR97 reference on observed rows
    obs = np.isfinite(Y[0])
    y_o = Y[0, obs]
    X_o = X[obs]
    cl_o = cl[obs]
    u_cl, cl_inv = np.unique(cl_o, return_inverse=True)
    N_o, G_o = y_o.size, u_cl.size
    Z_o = np.zeros((N_o, G_o))
    Z_o[np.arange(N_o), cl_inv] = 1.0
    V = sig2 * np.eye(N_o) + tau2 * (Z_o @ Z_o.T)
    Vinv = np.linalg.inv(V)
    Phi = np.linalg.inv(X_o.T @ Vinv @ X_o)
    beta = Phi @ (X_o.T @ (Vinv @ y_o))
    delta_ref = float(c @ beta)

    dV1 = np.eye(N_o)
    dV2 = Z_o @ Z_o.T
    P_V = Vinv - Vinv @ X_o @ Phi @ X_o.T @ Vinv
    I_d = 0.5 * np.array([
        [np.trace(P_V @ dV1 @ P_V @ dV1), np.trace(P_V @ dV1 @ P_V @ dV2)],
        [np.trace(P_V @ dV2 @ P_V @ dV1), np.trace(P_V @ dV2 @ P_V @ dV2)],
    ])
    W_d = np.linalg.inv(I_d)
    P1 = -X_o.T @ Vinv @ dV1 @ Vinv @ X_o
    P2 = -X_o.T @ Vinv @ dV2 @ Vinv @ X_o
    Q11 = X_o.T @ Vinv @ dV1 @ Vinv @ dV1 @ Vinv @ X_o
    Q12 = X_o.T @ Vinv @ dV1 @ Vinv @ dV2 @ Vinv @ X_o
    Q22 = X_o.T @ Vinv @ dV2 @ Vinv @ dV2 @ Vinv @ X_o
    Lam = (
        W_d[0, 0] * (Q11 - P1 @ Phi @ P1)
        + W_d[0, 1] * (Q12 + Q12.T - P1 @ Phi @ P2 - P2 @ Phi @ P1)
        + W_d[1, 1] * (Q22 - P2 @ Phi @ P2)
    )
    Phi_kr = Phi + 2.0 * Phi @ Lam @ Phi
    v_kr_ref = float(c @ Phi_kr @ c)
    se_ref = float(np.sqrt(v_kr_ref))
    g1 = float(-(c @ Phi @ P1 @ Phi @ c))
    g2 = float(-(c @ Phi @ P2 @ Phi @ c))
    var_v_ref = W_d[0, 0] * g1 * g1 + 2.0 * W_d[0, 1] * g1 * g2 + W_d[1, 1] * g2 * g2
    df_ref = 2.0 * (v_kr_ref ** 2) / var_v_ref

    assert abs(float(res["delta"][0]) - delta_ref) < 1e-12
    assert abs(float(res["se"][0]) - se_ref) < 1e-12
    assert abs(float(res["df"][0]) - df_ref) < 1e-11


def test_small_g_calibration_eliminates_fp_leakage() -> None:
    """At G=4 heterogeneous-ICC null, eb_moderate=True must prevent small-G FP explosion & df collapse."""
    rng = np.random.default_rng(1203)
    G_feat, n_donors, reps = 600, 4, 5
    N = n_donors * reps
    cl = np.repeat(np.arange(n_donors), reps)
    arm = np.array([0.0, 0.0, 1.0, 1.0])[cl]
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])

    rho = rng.uniform(0.05, 0.85, size=G_feat)
    tot_sd = rng.uniform(0.3, 0.8, size=G_feat)
    u = rng.normal(size=(G_feat, n_donors)) * (tot_sd * np.sqrt(rho))[:, None]
    e = rng.normal(size=(G_feat, N)) * (tot_sd * np.sqrt(1.0 - rho))[:, None]
    Y = 7.0 + u[:, cl] + e

    res_eb = qm.run_glmm_dataframe(Y, X, c, cluster_id=cl, eb_moderate=True)
    res_raw = qm.run_glmm_dataframe(Y, X, c, cluster_id=cl, eb_moderate=False)

    fp_eb = int(np.sum(res_eb["q_bh"] <= 0.05))
    fp_raw = int(np.sum(res_raw["q_bh"] <= 0.05))
    assert fp_eb <= 1, f"Expected <=1 null FP with eb_moderate=True at G=4, got {fp_eb}"
    assert fp_raw > 10, f"Sanity check: unmoderated v1.1 GLMM leaks FPs at G=4 (got {fp_raw})"
    # Verify df respects finite-cluster identifiability (never blows up to N - P + 15 = 33!)
    assert float(np.median(res_eb["df"])) < float(N - X.shape[1])
    assert float(np.median(res_eb["df"])) < float(np.median(res_raw["df"])) - 10.0


def test_within_cluster_paired_contrast_power_and_df() -> None:
    """Within-cluster paired contrast must cancel tau^2 and attain high power with within-cluster df."""
    rng = np.random.default_rng(1204)
    G_feat, n_donors = 400, 6
    N = n_donors * 4
    cl = np.repeat(np.arange(n_donors), 4)
    trt = np.tile(np.array([0.0, 0.0, 1.0, 1.0]), n_donors)
    X = np.column_stack([np.ones(N), trt])
    c = np.array([0.0, 1.0])

    # Huge donor intercept variance (sd=3.0) + small within-donor noise (sd=0.3)
    u = rng.normal(0.0, 3.0, size=(G_feat, n_donors))
    Y = 10.0 + u[:, cl] + rng.normal(0.0, 0.3, size=(G_feat, N))
    Y[:40] += 0.9 * trt[None, :]

    res = qm.run_glmm_dataframe(Y, X, c, cluster_id=cl, eb_moderate=True)
    tp = int(np.sum(res["q_bh"][:40] <= 0.05))
    fp = int(np.sum(res["q_bh"][40:] <= 0.05))
    assert tp >= 35, f"Expected strong within-cluster paired power (>=35/40), got {tp}"
    assert fp <= 5, f"Expected controlled FDP on nulls, got {fp}"
    # Exact within-cluster df is N - G - 1 = 17 plus d0_within
    assert float(np.median(res["df"])) >= 17.0


def test_edge_cases_and_base_r_receipt() -> None:
    """Verify all-NaN, constant, under-observed rows mask cleanly and Base-R GLS receipt passes."""
    rng = np.random.default_rng(1205)
    cl = np.repeat(np.arange(6), 4)
    arm = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])[cl]
    X = np.column_stack([np.ones(24), arm])
    c = np.array([0.0, 1.0])
    Y = 8.0 + rng.normal(0.0, 0.4, size=(20, 6))[:, cl] + rng.normal(0.0, 0.3, size=(20, 24))
    Y[0] += 1.5 * arm
    Y[-1] = np.nan            # all-NaN row -> status 1
    Y[-2, arm == 1.0] = np.nan  # missing entire arm -> rank deficient -> status 1
    Y[-3] = 5.0               # constant zero-variance row

    res = qm.run_glmm_dataframe(Y, X, c, cluster_id=cl, eb_moderate=True)
    assert int(res["status"][0]) == 0
    assert int(res["status"][-1]) == 1 and res["p_bh"][-1] == 1.0 and res["p_fwer"][-1] == 1.0
    assert int(res["status"][-2]) == 1 and res["p_bh"][-2] == 1.0 and res["p_fwer"][-2] == 1.0
    assert int(res["status"][-3]) == 0 and np.isfinite(res["p_bh"][-3])

    rec = qm.generate_glmm_receipt(res, feature=0, verify_r=_has_r())
    assert rec["verifies_raw_estimator"] is True
    assert rec["verification_scope"] == "glmm_exact_gls"
    if _has_r():
        assert rec["verified_r"] is True

    # Invalid inputs raise ValueError
    Y_inf = Y.copy()
    Y_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        qm.run_glmm_dataframe(Y_inf, X, c, cluster_id=cl, eb_moderate=True)
    with pytest.raises(ValueError):
        qm.run_glmm_dataframe(Y, np.ones_like(X), c, cluster_id=cl, eb_moderate=True)


def test_run_glmm_pair_eb_parity_with_shared_design() -> None:
    """When all pairs share one predictor x, run_glmm_pair_eb must match run_glmm_reml_eb to < 1e-12."""
    rng = np.random.default_rng(1206)
    K, U = 30, 48
    cl = np.repeat(np.arange(8), 6)
    W = rng.normal(size=(U, 3))
    x = rng.normal(size=U)
    Y = 5.0 + rng.normal(0.0, 0.5, size=(K, 8))[:, cl] + rng.normal(0.0, 0.4, size=(K, U))
    Y[:5] += 0.6 * x[None, :]

    X_shared = np.column_stack([np.ones(U), W, x])
    c_shared = np.zeros(X_shared.shape[1])
    c_shared[-1] = 1.0

    r_shared = run_glmm_reml_eb(Y, X_shared, c_shared, cl, eb_moderate=True)
    r_pair = run_glmm_pair_eb(Y, np.tile(x[None, :], (K, 1)), W, cl, eb_moderate=True)

    np.testing.assert_allclose(r_pair["beta"], r_shared["delta"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_pair["se"], r_shared["se"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_pair["df"], r_shared["df"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(r_pair["p_bh"], r_shared["p_bh"], rtol=1e-12, atol=1e-12)


def test_fit_smyth_eb_robust_outlier_protection() -> None:
    """Hyper-variable outlier variances must get attenuated d0_g without distorting bulk d0."""
    rng = np.random.default_rng(1207)
    F = 500
    df = np.full(F, 4.0)
    # Bulk: true sigma^2 ~ Scaled-Inv-Chi2(d0=8, s0^2=0.25) -> s2 ~ 0.25 * F(4, 8)
    s2 = 0.25 * (rng.chisquare(4.0, size=F) / 4.0) / (rng.chisquare(8.0, size=F) / 8.0)
    # Inject 5 extreme hyper-variable outliers
    s2[:5] = 250.0
    d0_g, d0_vec, s2_post, _ = fit_smyth_eb_robust(s2, df, eb_robust=True)
    assert 3.0 < d0_g < 20.0
    # Extreme outliers must have drastically reduced prior df so they aren't shrunk downward
    assert np.all(d0_vec[:5] < 0.05 * d0_g)
    assert np.all(s2_post[:5] > 200.0)


def test_codex_astra_adversarial_edge_cases() -> None:
    """Regression tests for all concrete mathematical edge cases surfaced by Codex Astra audit."""
    # 1. Extreme unbalanced (2, 2, 100, 100) between-group contrast at tau^2 -> 0 boundary:
    #    must cap df at finite-cluster identifiability nu_b = 2.0 (never leak 163.31 df!)
    cl = np.repeat(np.arange(4), [2, 2, 100, 100])
    arm = (cl >= 2).astype(float)
    X = np.column_stack([np.ones(len(cl)), arm])
    rng = np.random.default_rng(1208)
    # Zero between-cluster variance (pure within-cluster noise so tau^2 hits floor)
    Y = rng.normal(0.0, 1.0, size=(1, len(cl)))
    # Force exact boundary: center cluster means to 0 so MSB == 0
    for c_i in range(4):
        Y[0, cl == c_i] -= np.mean(Y[0, cl == c_i])
    r_unbal = run_glmm_reml_eb(Y, X, np.array([0.0, 1.0]), cl, eb_moderate=False)
    assert int(r_unbal["status"][0]) == 0
    assert float(r_unbal["df"][0]) <= 2.0 + 1e-9, f"Boundary df leaked to {r_unbal['df'][0]}"

    # 2. Mixed within/between Henderson m_B < 1.0 (not clamped to 1.0!), with N - P = 4 >= IG_MIN_RESIDUAL_DF
    cl2 = np.array([0, 0, 0, 1, 1, 1])
    x2 = np.array([-11.0, -10.0, -9.0, 9.0, 10.0, 11.0])
    X2 = np.column_stack([np.ones(6), x2])
    # Exact Henderson m_B = 3/151 << 1; verify positive tau^2 is NOT underestimated ~50x!
    y2 = np.array([[10.0, 10.5, 11.0, 12.0, 13.0, 14.0]])
    r_mb = run_glmm_reml_eb(y2, X2, np.array([0.0, 1.0]), cl2, eb_moderate=False)
    assert float(r_mb["var_cluster_1"][0]) > 1.0

    # 3. Heterogeneous df mixture [1, 20] with true d0 = 10 must NOT collapse to cap 50!
    rng3 = np.random.default_rng(1209)
    F3 = 1000
    df3 = np.array([1.0, 20.0] * (F3 // 2))
    s2_3 = (rng3.chisquare(df3) / df3) / (rng3.chisquare(10.0, size=F3) / 10.0)
    d0_het, _, _, _ = fit_smyth_eb_robust(s2_3, df3, eb_robust=True, d0_cap=50.0)
    assert 4.0 < d0_het < 25.0, f"Heterogeneous df [1,20] collapsed d0 to {d0_het}"

    # 4. Zero within-cluster variance cancellation invariance under S_N permutation
    cl4 = np.repeat(np.arange(4), 3)
    y4 = np.repeat([10.1, 10.2, 10.3, 10.4], 3)[None, :]
    x4 = np.tile([-1.0, 0.0, 1.0], 4)
    X4 = np.column_stack([np.ones(12), x4])
    r4_a = run_glmm_reml_eb(y4, X4, np.array([0.0, 1.0]), cl4, eb_moderate=False)
    perm4 = np.random.default_rng(1210).permutation(12)
    r4_b = run_glmm_reml_eb(y4[:, perm4], X4[perm4], np.array([0.0, 1.0]), cl4[perm4], eb_moderate=False)
    assert int(r4_a["status"][0]) == int(r4_b["status"][0]) == 1

    # 5. Pair-specific predictor scale invariance (1e-12 scaling must NOT mask valid regression!)
    rng5 = np.random.default_rng(1211)
    cl5 = np.repeat(np.arange(6), 4)
    W5 = rng5.normal(size=(24, 2))
    Xp5 = rng5.normal(size=(20, 24))
    Y5 = 5.0 + 0.8 * Xp5 + rng5.normal(0.0, 0.3, size=(20, 24))
    rp_1 = run_glmm_pair_eb(Y5, Xp5, W5, cl5)
    rp_sc = run_glmm_pair_eb(Y5, Xp5 * 1e-12, W5 * np.array([1e-6, 1e6]), cl5)
    assert np.all(rp_sc["status"] == 0)
    np.testing.assert_allclose(rp_sc["t_stat"], rp_1["t_stat"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(rp_sc["p_bh"], rp_1["p_bh"], rtol=1e-11, atol=1e-11)

