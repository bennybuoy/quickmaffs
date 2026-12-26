"""Regression tests locking all 13 cross-track merge-seam findings from Codex GPT-6.3 Astra High QA."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest


def _setup():
    d = np.arange(8) % 2
    cl = np.arange(8) // 2
    X = np.c_[np.ones(8), d.astype(float)]
    c = np.array([0.0, 1.0])
    Y = np.random.default_rng(1).poisson(100, (40, 8)).astype(float)
    A = np.array([[1.0, 4.0, 3.0, 5.0, 2.0, 6.0, 2.0, 5.0]])
    return d, cl, X, c, Y, A


def test_qa01_glmm_eb_enforces_4df_observed_residual_floor():
    import quickmaffs as qm

    _, cl, X, c, _, A = _setup()
    a = A.copy()
    a[:, 5:] = np.nan  # 5 obs - rank 2 = 3 residual df < 4
    r_eb = qm.run_glmm_dataframe(a, X, c, cl, eb_moderate=True)
    r_no = qm.run_glmm_dataframe(a, X, c, cl, eb_moderate=False)
    assert r_eb["status"][0] == 1 and r_no["status"][0] == 1
    assert np.isnan(r_eb["delta"][0]) and np.isnan(r_eb["se"][0])
    assert r_eb["p_bh"][0] == 1.0 and r_eb["q_bh"][0] == 1.0


def test_qa02_glmm_eb_bh_retains_masked_rows_in_family():
    import quickmaffs as qm

    _, cl, X, c, _, A = _setup()
    r = qm.run_glmm_dataframe(np.vstack([A, np.full_like(A, np.nan)]), X, c, cl)
    assert r["status"][0] == 0 and r["status"][1] == 1
    assert r["p_bh"][1] == 1.0 and r["q_bh"][1] == 1.0
    assert abs(r["q_bh"][0] - min(1.0, 2.0 * r["p_bh"][0])) < 1e-12


def test_qa03_and_qa09_robust_multicontrast_string_and_invalid_clusters():
    import quickmaffs as qm

    d, _, X, c, Y, _ = _setup()
    # Bug 3: string donor IDs must work cleanly
    res = qm.run_de_dataframe(
        Y,
        {"d": d, "donor": list("aabbccdd")},
        "~ d + (1 | donor)",
        contrasts={"t": "d"},
        eb_mode="robust_two_sided",
    )
    assert res["contrasts"]["t"]["testable"].shape == (40,)
    assert int(np.sum(res["contrasts"]["t"]["testable"])) > 0

    # Bug 9: NaN or mismatched-length clusters must raise ValueError
    with pytest.raises(ValueError):
        qm.run_de(Y, X, contrasts={"t": c}, eb_mode="robust_two_sided", clusters=np.r_[np.arange(7), np.nan])
    with pytest.raises(ValueError):
        qm.run_de(Y, X, contrasts={"t": c}, eb_mode="robust_two_sided", clusters=np.r_[np.arange(8), 0])


def test_qa04_treat_np_lfdr_comp_scale_parity_at_gamma_zero():
    import quickmaffs as qm

    _, _, X, c, _, _ = _setup()
    y = np.random.default_rng(0).poisson(100, (100, 8)).astype(float)
    y[:30, 1::2] = np.round(y[:30, 1::2] * 1.44)
    r = qm.run_de(
        y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25,
        gamma_scale=0.0, fdr_method="np_lfdr", log_offset=np.zeros(8),
        check_latent_clusters=False,
    )
    np.testing.assert_allclose(r["p_comp"], r["p_scale"], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(r["q_comp"], r["q_scale"], rtol=0.0, atol=1e-14)


def test_qa05_comp_treat_independent_of_mu_scale_shift_on_separated_gene():
    import quickmaffs as qm

    _, _, X, c, Y, _ = _setup()
    y = Y.copy()
    y[0, ::2] = 0.0
    r0 = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, mu_scale_shift=0.0, log_offset=np.zeros(8), check_latent_clusters=False)
    r9 = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, mu_scale_shift=-9.0, log_offset=np.zeros(8), check_latent_clusters=False)
    np.testing.assert_allclose(r0["p_comp"], r9["p_comp"], rtol=0.0, atol=1e-14)


def test_qa06_geometric_honors_explicit_log_offset():
    import quickmaffs as qm

    d, _, X, c, Y, _ = _setup()
    y = Y.copy()
    y[0, 1::2] *= 2.0
    r_none = qm.run_de(y, X, c, estimand="geometric")
    r_off = qm.run_de(y, X, c, estimand="geometric", log_offset=np.log(2.0) * d)
    r_sf = qm.run_de(y, X, c, estimand="geometric", size_factors=2.0 ** d)
    assert abs(r_off["lfc_log2"][0] - r_sf["lfc_log2"][0]) < 1e-12
    assert abs(r_off["lfc_log2"][0] - r_none["lfc_log2"][0]) > 0.5


def test_qa07_clustered_geometric_masks_unreplicated_contrasts():
    import quickmaffs as qm

    d, _, X, c, Y, _ = _setup()
    r = qm.run_de(Y, X, c, estimand="geometric", clusters=d, lfc_threshold=0.25)
    assert not np.any(r["testable"])
    assert np.all(np.isnan(r["se_comp_log2"]))
    assert np.all(np.isnan(r["p_comp"]))


def test_qa08_gamma_star_consistent_with_exact_treat():
    import quickmaffs as qm

    _, _, X, c, Y, _ = _setup()
    y = Y.copy()
    y[0, 1::2] *= 2.0
    for kw in (
        dict(eb_mode="robust_two_sided", lfc_threshold=0.7, gamma_scale=0.01, check_latent_clusters=False),
        dict(estimand="geometric", lfc_threshold=0.7, gamma_scale=0.01),
    ):
        r = qm.run_de(y, X, c, **kw)
        assert r["p_scale"][0] < 0.05
        assert r["gamma_star"][0] > 0.01


def test_qa10_robust_eb_receipt_metadata_records_effective_cutoffs():
    import quickmaffs as qm

    _, _, X, c, Y, _ = _setup()
    y = Y.copy()
    y[0, 0] = 300.0
    r = qm.run_de(y, X, c, eb_mode="robust_two_sided", log_offset=np.zeros(8), check_latent_clusters=False)
    meta = r["_receipt_meta"]
    assert meta["use_sample_weights"] is False
    assert abs(meta["c_huber"] - 2.4) < 1e-12


def test_qa11_clustered_continuous_honors_positive_precision_weights():
    import quickmaffs as qm

    _, cl, X, c, _, A = _setup()
    w = np.r_[100.0, np.ones(7)]
    r = qm.run_continuous_de(A, X, c, clusters=cl, c_huber=np.inf, weights=w)
    # Exact WLS beta_1 for A with weights [100, 1, 1, 1, 1, 1, 1, 1]
    W = np.diag(w)
    beta_wls = np.linalg.solve(X.T @ W @ X, X.T @ W @ A[0])
    assert abs(r["lfc_log2"][0] - float(beta_wls[1])) < 1e-10


def test_qa12_zero_weight_proteomics_zero_leak_into_eb_and_evidence():
    import quickmaffs as qm

    d, _, _, _, _, _ = _setup()
    a1 = np.random.default_rng(1).normal(7.0, 0.3, (40, 8))
    a2 = a1.copy()
    a1[:, 0] = np.arange(40, dtype=float)
    a2[:, 0] = np.arange(39, -1, -1, dtype=float)
    w = np.r_[0.0, np.ones(7)]
    r1 = qm.run_proteomics_dataframe(a1, {"d": d}, "~ d", "d", mnar=False, weights=w, eb_trend=True)
    r2 = qm.run_proteomics_dataframe(a2, {"d": d}, "~ d", "d", mnar=False, weights=w, eb_trend=True)
    assert int(r1["n_obs"][0]) == 7
    np.testing.assert_allclose(r1["p_raw"], r2["p_raw"], rtol=0.0, atol=1e-14)
    rec1 = qm.generate_proteomics_feature_receipt(r1, feature=0)
    rec2 = qm.generate_proteomics_feature_receipt(r2, feature=0)
    assert abs(rec1.p_exact - rec2.p_exact) < 1e-14


def test_qa13_glmm_pair_eb_rejects_nan_covariate():
    from quickmaffs.glmm_eb import run_glmm_pair_eb

    d, cl, _, _, _, A = _setup()
    w = np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        run_glmm_pair_eb(A, d[None, :].astype(float), w, cl)


# ---------------------------------------------------------------------------
# Gemini Carbon (High) Formal Math Audit Regression Tests (Bugs #1-#7)
# ---------------------------------------------------------------------------


def test_carbon01_clustered_weighted_huber_shift_invariance_and_eb():
    import quickmaffs as qm

    rng = np.random.default_rng(7)
    N = 16
    G = 40
    d = np.arange(N) % 2
    cl = np.arange(N) // 2
    X = np.c_[np.ones(N), d.astype(float)]
    c = np.array([0.0, 1.0])

    # (a) Weighted clustered Huber must strongly downweight a +3.0 outlier even at w=50
    Y = rng.normal(10.0, 0.1, (G, N))
    Y[0, 15] += 3.0
    w = np.ones(N)
    w[15] = 50.0
    r_rob = qm.run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=1.8)
    r_ols = qm.run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=np.inf)
    assert abs(r_ols["lfc_log2"][0]) > 2.0
    assert abs(r_rob["lfc_log2"][0]) < 0.8

    # (b) Exact shift invariance under Y + 1e4 and Y + 1e6 with weighted clustered CR2
    r_base = qm.run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=1.8)
    for shift in (1e4, 1e6):
        r_sh = qm.run_continuous_de(Y + shift, X, c, clusters=cl, weights=w, c_huber=1.8)
        np.testing.assert_allclose(r_sh["lfc_log2"], r_base["lfc_log2"], rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(r_sh["p_comp"], r_base["p_comp"], rtol=0.0, atol=1e-7)

    # (c) 2-D weights differing by 1e-6 on a single gene must NOT disable across-gene EB
    W_const = np.ones((G, N), dtype=float)
    W_pert = W_const.copy()
    W_pert[0, 0] = 1.0 + 1e-6
    r_c = qm.run_continuous_de(Y, X, c, clusters=cl, weights=W_const, c_huber=np.inf)
    r_p = qm.run_continuous_de(Y, X, c, clusters=cl, weights=W_pert, c_huber=np.inf)
    assert abs(float(r_c["p_comp"][1]) - float(r_p["p_comp"][1])) < 1e-4

    # (d) eb_trend="on" uses unweighted mean abundance, not sqrt(w)-weighted mean:
    #     must be both shift-invariant (Y + 1e4) and weight-scale-invariant (10 * w)
    w_big = np.r_[100.0, np.ones(N - 1)]
    Y_t = 10.0 + rng.normal(0.0, 0.2, (G, N)) / np.sqrt(w_big)[None, :]
    Y_t[:20, 0] = np.nan
    r_tr_on = qm.run_continuous_de(Y_t, X, c, clusters=cl, weights=w_big, c_huber=np.inf, eb_trend="on")
    r_tr_sh = qm.run_continuous_de(Y_t + 1e4, X, c, clusters=cl, weights=w_big, c_huber=np.inf, eb_trend="on")
    r_tr_sc = qm.run_continuous_de(Y_t, X, c, clusters=cl, weights=10.0 * w_big, c_huber=np.inf, eb_trend="on")
    np.testing.assert_allclose(r_tr_sh["se_comp_log2"], r_tr_on["se_comp_log2"], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(r_tr_sh["p_comp"], r_tr_on["p_comp"], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(r_tr_sc["se_comp_log2"], r_tr_on["se_comp_log2"], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(r_tr_sc["p_comp"], r_tr_on["p_comp"], rtol=0.0, atol=1e-7)


def test_carbon02_separated_gene_treat_continuity_monotonicity_and_shift_independence():
    import quickmaffs as qm

    _, _, X, c, Y, _ = _setup()
    y = Y.copy()
    y[0, ::2] = 0.0

    # (a) p_scale monotone non-decreasing in gamma_scale from 0.0 -> 1e-12 -> 0.05
    r_g0 = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, gamma_scale=0.0, log_offset=np.zeros(8), check_latent_clusters=False)
    r_geps = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, gamma_scale=1e-12, log_offset=np.zeros(8), check_latent_clusters=False)
    r_g05 = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, gamma_scale=0.05, log_offset=np.zeros(8), check_latent_clusters=False)
    assert r_geps["p_scale"][0] >= r_g0["p_scale"][0] - 1e-14
    assert r_g05["p_scale"][0] >= r_geps["p_scale"][0] - 1e-14
    assert abs(r_geps["p_scale"][0] - r_g0["p_scale"][0]) < 1e-9

    # (b) p_comp continuous at tau -> 0+
    r_t0 = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.0, gamma_scale=0.0, log_offset=np.zeros(8), check_latent_clusters=False)
    r_teps = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=1e-12, gamma_scale=0.0, log_offset=np.zeros(8), check_latent_clusters=False)
    assert abs(r_teps["p_comp"][0] - r_t0["p_comp"][0]) < 1e-9

    # (c) q_comp == q_scale under fdr_method="np_lfdr" at gamma_scale=0, mu_scale_shift=0
    r_np = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, gamma_scale=0.0, mu_scale_shift=0.0, fdr_method="np_lfdr", log_offset=np.zeros(8), check_latent_clusters=False)
    np.testing.assert_allclose(r_np["p_comp"], r_np["p_scale"], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(r_np["q_comp"], r_np["q_scale"], rtol=0.0, atol=1e-14)

    # (d) se_comp_log2 and p_comp strictly independent of mu_scale_shift
    r_sh = qm.run_de(y, X, c, eb_mode="robust_two_sided", lfc_threshold=0.25, mu_scale_shift=-9.0, log_offset=np.zeros(8), check_latent_clusters=False)
    np.testing.assert_allclose(r_sh["se_comp_log2"], r_g0["se_comp_log2"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(r_sh["p_comp"], r_g0["p_comp"], rtol=0.0, atol=0.0)


def test_carbon03_geometric_1d_vs_broadcast_2d_log_offset_exact_parity():
    import quickmaffs as qm

    _, _, X, c, Y, _ = _setup()
    off_1d = np.log(np.array([1.0, 10.0, 1.0, 10.0, 1.0, 10.0, 1.0, 10.0]))
    off_2d = np.broadcast_to(off_1d, Y.shape).copy()
    r1 = qm.run_de(Y, X, c, estimand="geometric", log_offset=off_1d)
    r2 = qm.run_de(Y, X, c, estimand="geometric", log_offset=off_2d)
    np.testing.assert_allclose(r1["lfc_log2"], r2["lfc_log2"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(r1["se_comp_log2"], r2["se_comp_log2"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(r1["p_comp"], r2["p_comp"], rtol=0.0, atol=1e-12)


def test_carbon04_zero_weight_entries_cannot_leak_into_mode_orthomulti_or_nplfdr():
    import quickmaffs as qm

    # (a) Proteomics mode_center_log2 with 2-D zero weights
    rng = np.random.default_rng(11)
    G, N = 60, 8
    d = np.arange(N) % 2
    Y1 = rng.normal(10.0, 0.3, (G, N))
    Y2 = Y1.copy()
    Y2[:45, 0] = 0.0
    W2d = np.ones((G, N), dtype=float)
    W2d[:45, 0] = 0.0
    r1 = qm.run_proteomics_dataframe(Y1, {"d": d}, "~ d", "d", mnar=False, weights=W2d, normalization="mode")
    r2 = qm.run_proteomics_dataframe(Y2, {"d": d}, "~ d", "d", mnar=False, weights=W2d, normalization="mode")
    np.testing.assert_allclose(r1["lfc_log2"], r2["lfc_log2"], rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(r1["p_raw"], r2["p_raw"], rtol=0.0, atol=1e-13)

    # (b) run_continuous_de zero-weight column must not leak into OrthoMulti or np_lfdr
    N3 = 12
    g3 = np.repeat([0, 1, 2], 4)
    X3 = np.c_[np.ones(N3), (g3 == 1).astype(float), (g3 == 2).astype(float)]
    A1 = rng.normal(7.0, 0.3, (50, N3))
    A2 = A1.copy()
    A2[:, 0] = 1e6
    w0 = np.r_[0.0, np.ones(N3 - 1)]
    ro1 = qm.run_continuous_de(A1, X3, contrasts={"g1": [0, 1, 0], "g2": [0, 0, 1]}, weights=w0, ortho_multi="on")
    ro2 = qm.run_continuous_de(A2, X3, contrasts={"g1": [0, 1, 0], "g2": [0, 0, 1]}, weights=w0, ortho_multi="on")
    for k in ("g1", "g2"):
        np.testing.assert_allclose(ro1["contrasts"][k]["q_comp"], ro2["contrasts"][k]["q_comp"], rtol=0.0, atol=1e-13)

    X2 = np.c_[np.ones(N), d.astype(float)]
    B1 = rng.normal(7.0, 0.3, (50, N))
    B2 = B1.copy()
    B2[:, 0] = 1e6
    w0_2 = np.r_[0.0, np.ones(N - 1)]
    rn1 = qm.run_continuous_de(B1, X2, [0, 1], weights=w0_2, fdr_method="np_lfdr")
    rn2 = qm.run_continuous_de(B2, X2, [0, 1], weights=w0_2, fdr_method="np_lfdr")
    np.testing.assert_allclose(rn1["q_comp"], rn2["q_comp"], rtol=0.0, atol=1e-13)


def test_carbon05_glmm_pair_eb_bh_family_and_4df_floor():
    from quickmaffs.glmm_eb import run_glmm_pair_eb

    d, cl, _, _, _, A = _setup()
    w = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])

    # (a) Full-family BH: 1 valid + 1 collinear/masked pair -> q_bh[0] = min(1, 2 * p_bh[0])
    A2 = np.vstack([A, A])
    E2 = np.vstack([d.astype(float), np.zeros(8, dtype=float)])
    r = run_glmm_pair_eb(A2, E2, w, cl)
    assert r["status"][0] == 0 and r["status"][1] == 1
    assert r["p_bh"][1] == 1.0 and r["q_bh"][1] == 1.0
    assert abs(float(r["q_bh"][0]) - min(1.0, 2.0 * float(r["p_bh"][0]))) < 1e-12

    # (b) 4-df residual floor: U=6, P=4 (intercept + e + w1 + w2) -> U - P = 2 < 4 -> status=1
    U6 = 6
    A6 = np.array([[1.0, 4.0, 3.0, 5.0, 2.0, 6.0]])
    E6 = np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]])
    W6 = np.column_stack([np.array([0, 0, 1, 1, 0, 0], dtype=float), np.array([0, 0, 0, 0, 1, 1], dtype=float)])
    cl6 = np.array([0, 0, 1, 1, 2, 2])
    r6 = run_glmm_pair_eb(A6, E6, W6, cl6)
    assert r6["status"][0] == 1
    assert np.isnan(r6["beta"][0]) and np.isnan(r6["se"][0])
    assert r6["p_bh"][0] == 1.0 and r6["q_bh"][0] == 1.0


def test_carbon06_contrast_specific_leverage_guard_ignores_nuisance_covariates():
    from quickmaffs.huber_nb import _effective_c_huber_for_robust_eb, _small_n_sample_weight_guard

    # (a) 20v20 + continuous age with extreme age outlier -> arm contrast stays large-n
    rng = np.random.default_rng(3)
    N = 40
    arm = np.r_[np.zeros(20), np.ones(20)]
    age = rng.normal(50.0, 5.0, N)
    age[0] = 120.0
    X_age = np.c_[np.ones(N), arm, age]
    c_arm = np.array([0.0, 1.0, 0.0])
    assert _small_n_sample_weight_guard(True, X_age, None, contrast=c_arm) is True
    assert _effective_c_huber_for_robust_eb(1.8, X_age, None, contrast=c_arm) < 2.0

    # (b) 50v50 + 2-sample nuisance batch -> arm contrast stays large-n
    N2 = 100
    arm2 = np.r_[np.zeros(50), np.ones(50)]
    batch2 = np.zeros(N2)
    batch2[:2] = 1.0
    X_b = np.c_[np.ones(N2), arm2, batch2]
    assert _small_n_sample_weight_guard(True, X_b, None, contrast=c_arm) is True
    assert _effective_c_huber_for_robust_eb(1.8, X_b, None, contrast=c_arm) < 2.0

    # (c) 4v4 two-group retains exact small-n guard (sw=False, c_eff=2.40)
    X_4v4 = np.c_[np.ones(8), np.r_[np.zeros(4), np.ones(4)]]
    c_2 = np.array([0.0, 1.0])
    assert _small_n_sample_weight_guard(True, X_4v4, None, contrast=c_2) is False
    assert abs(_effective_c_huber_for_robust_eb(1.8, X_4v4, None, contrast=c_2) - 2.4) < 1e-12


def test_carbon07_run_de_geometric_sparse_csr_and_validation_guards():
    import quickmaffs as qm

    _, _, X, c, Y, _ = _setup()
    rows, cols = np.nonzero(Y)
    indptr = np.r_[0, np.cumsum(np.count_nonzero(Y, axis=1))]
    Y_csr = qm.SparseCSR(Y[rows, cols], cols.astype(np.int32), indptr, Y.shape)
    r_dense = qm.run_de(Y, X, c, estimand="geometric")
    r_csr = qm.run_de(Y_csr, X, c, estimand="geometric")
    np.testing.assert_allclose(r_csr["lfc_log2"], r_dense["lfc_log2"], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(r_csr["p_comp"], r_dense["p_comp"], rtol=0.0, atol=1e-14)

    # Unsupported arithmetic-only flags must raise ValueError under estimand="geometric"
    with pytest.raises(ValueError, match="add_pca_be"):
        qm.run_de(Y, X, c, estimand="geometric", add_pca_be=True)
    with pytest.raises(ValueError, match="negative_control_mask"):
        qm.run_de(Y, X, c, estimand="geometric", negative_control_mask=np.ones(Y.shape[0], dtype=bool))
    with pytest.raises(ValueError, match="anchor_mask"):
        qm.run_de(Y, X, c, estimand="geometric", anchor_mask=np.ones(Y.shape[0], dtype=bool))
    with pytest.raises(ValueError, match="shrinkage"):
        qm.run_de(Y, X, c, estimand="geometric", shrinkage="ash")

    # Non-finite or negative lfc_threshold must raise ValueError on both estimands
    for est in ("arithmetic", "geometric"):
        for bad_tau in (np.inf, -np.inf, np.nan, -0.1):
            with pytest.raises(ValueError, match="lfc_threshold"):
                qm.run_de(Y, X, c, estimand=est, lfc_threshold=bad_tau, check_latent_clusters=False)
