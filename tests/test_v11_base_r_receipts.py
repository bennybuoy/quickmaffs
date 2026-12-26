"""Tests for QuickMAFFS v1.1.0 standalone vanilla Base-R receipts across all new engines."""
from __future__ import annotations

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs.receipts import _resolve_rscript_bin, verify_receipt_replay


def _has_r() -> bool:
    return _resolve_rscript_bin() is not None


def test_bridge_tmt_base_r_raw_estimator_receipt() -> None:
    rng = np.random.default_rng(1101)
    G, B, C = 10, 4, 6
    Y = rng.normal(20.0, 0.35, size=(G, B * C))
    plex = np.repeat(np.arange(B), C)
    is_br = np.tile(np.array([1, 0, 0, 0, 0, 0]), B)
    arm = np.tile(np.array([0, 0, 0, 1, 1, 1]), B)
    X = np.column_stack([np.ones(B * C), arm.astype(float)])
    Y[:3, (arm == 1) & (is_br == 0)] += 1.5
    for m in range(B):
        Y[:, plex == m] += 0.7 * (m - 1.5)
    Y[:, 6] = np.nan        # dropped bridge pool
    Y[0, 14] = np.nan       # reporter missingness
    Y[1, 18:24] = np.nan    # full-plex MS1 missingness

    res = qm.run_bridge_tmt_proteomics(Y, X, np.array([0.0, 1.0]), plex, is_br)
    run_r = _has_r()
    for gi in (0, 1, 5):
        rec = qm.generate_bridge_tmt_receipt(res, feature=gi, verify_r=run_r)
        assert rec["verifies_raw_estimator"] is True
        assert rec["verification_scope"] == "bridge_tmt_raw_estimator"
        assert "BRIDGE_TMT_RECEIPT_OK" in rec["replay_r"]
        if run_r:
            assert rec["verified_r"] is True


def test_glmm_base_r_receipts_all_topologies_and_mnar() -> None:
    rng = np.random.default_rng(1102)
    N = 40
    cl = np.repeat(np.arange(10), 4)
    bt_nest = np.repeat(np.arange(5), 8)
    bt_cross = np.tile(np.arange(4), 10)
    trt = np.tile(np.array([0.0, 0.0, 1.0, 1.0]), 10)
    X = np.column_stack([np.ones(N), trt])
    Y = 18.0 + rng.normal(0.0, 0.35, size=(12, N)) + rng.normal(0.0, 0.45, size=(12, 10))[:, cl]
    Y[:3, trt == 1.0] += 1.25
    run_r = _has_r()

    for top, bid in (("single", None), ("nested", bt_nest), ("crossed", bt_cross)):
        res = qm.run_glmm_dataframe(Y, X, np.array([0.0, 1.0]), cl, batch_id=bid, topology=top)
        rec = qm.generate_glmm_receipt(res, feature=0, verify_r=run_r)
        assert rec["verifies_raw_estimator"] is True
        assert rec["verification_scope"] == "glmm_exact_gls"
        if run_r:
            assert rec["verified_r"] is True

    # MNAR random-slope GLMM
    Y_mnar = Y.copy()
    Y_mnar[Y_mnar < 17.5] = np.nan
    Z = np.column_stack([np.ones(N), trt])
    res_mnar = qm.run_glmm_dataframe(Y_mnar, X, np.array([0.0, 1.0]), cl, Z=Z, topology="single")
    rec_mnar = qm.generate_glmm_receipt(res_mnar, feature=0, verify_r=run_r)
    assert rec_mnar["verification_scope"] == "glmm_mnar_tail_and_dpc"
    if run_r:
        assert rec_mnar["verified_r"] is True


def test_manifold_omni_and_dispersion_base_r_receipts() -> None:
    rng = np.random.default_rng(1103)
    D, cpd, G = 12, 16, 24
    N = D * cpd
    donors = np.repeat([f"D{i:02d}" for i in range(D)], cpd)
    arm_d = np.array([0.0] * 6 + [1.0] * 6)
    X = np.column_stack([np.ones(D), arm_d])
    emb = rng.normal(0.0, 1.0, size=(N, 3))
    mu = np.full((N, G), 0.8)
    mu[:, :8] = 6.0
    a1 = np.flatnonzero(np.repeat(arm_d, cpd) == 1.0)
    mu[a1, :4] *= 3.0
    mu[a1[::2], 4:8] *= 3.5
    mu[a1[1::2], 4:8] *= 0.15
    Y = rng.poisson(mu).astype(np.float64)

    res = qm.run_manifold_de(Y, X, np.array([0.0, 1.0]), donor_ids=donors, embedding=emb, test_dispersion=True)
    run_r = _has_r()
    rc_omni = qm.generate_manifold_feature_receipt(res, feature=0, component="omni", verify_r=run_r)
    assert "MANIFOLD_RECEIPT_OK" in rc_omni["replay_r"]
    if run_r:
        assert rc_omni["verified_r"] is True

    rc_disp = qm.generate_manifold_feature_receipt(res, feature=4, component="dispersion", verify_r=run_r)
    rep = verify_receipt_replay(rc_disp, verify_r=run_r)
    assert rep["verified"] is True
    if run_r:
        assert rep["r_verified"] is True


def test_orthomulti_bulk_base_r_receipt() -> None:
    rng = np.random.default_rng(1104)
    N, G = 18, 60
    grp = np.repeat([0, 1, 2], 6)
    X = np.column_stack([np.ones(N), (grp == 1).astype(float), (grp == 2).astype(float)])
    c = np.array([0.0, 1.0, 0.0])
    mu = np.full((G, N), 45.0)
    mu[:12, grp == 1] *= 2.3
    mu[:12, grp == 2] *= 2.8
    Y = rng.negative_binomial(10.0, 10.0 / (10.0 + mu)).astype(np.float64)

    res = qm.run_de(Y, X, c, ortho_multi="on", fdr_method="np_lfdr")
    rec = qm.generate_bulk_feature_receipt(res, feature=0, counts=Y, X=X, contrast=c)
    run_r = _has_r()
    rep = verify_receipt_replay(rec, verify_r=run_r)
    assert rep["verified"] is True
    if run_r:
        assert rep["r_verified"] is True


def test_dispersion_signed_scores_paired_effect_and_empty_tile_preservation() -> None:
    """Regression tests for Codex QA findings: signed dispersion scores, balanced paired clusters, and empty/saturated tiles."""
    rng = np.random.default_rng(1105)
    # 1. Balanced paired donors with strong dispersion shift in arm 1 (genes 0..3) and constant background
    #    (genes 4..19) so library size factors remain ~1.0 and do not absorb the bimodal variance shift.
    P = 12
    N = 8 * P
    cl = np.repeat(np.arange(P), 8)
    grp = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1]), P)
    X = np.column_stack([np.ones(N), grp.astype(float)])
    Y = rng.poisson(25.0, size=(20, N)).astype(np.float64)
    for j in range(N):
        if grp[j] == 1:
            Y[:4, j] = rng.poisson(70.0 if (j % 2 == 0) else 3.0, size=4)
    res_p = qm.test_differential_dispersion(
        Y, X, grp, clusters=cl, return_evidence=True, donor_ids=[f"D{i}" for i in range(P)]
    )
    ev = res_p["donor_evidence"]
    assert ev.design_type == "paired"
    assert abs(float(np.sum(ev.orth_scores[:, 0]))) > 0.1, "Paired dispersion scores must not cancel to zero"
    rec_p = qm.generate_dispersion_feature_receipt(res_p, feature=0)
    assert rec_p.p_exact < 0.05
    rep_p = verify_receipt_replay(rec_p, verify_r=_has_r())
    assert rep_p["verified"] is True
    if _has_r():
        assert rep_p["r_verified"] is True

    # 2. All-zero untestable tile must preserve two_arm design_type & donor_ids cleanly
    Y_zero = np.zeros((4, 12), dtype=np.float64)
    grp2 = np.array([0] * 6 + [1] * 6)
    X2 = np.column_stack([np.ones(12), grp2.astype(float)])
    res_z = qm.test_differential_dispersion(
        Y_zero, X2, grp2, return_evidence=True, donor_ids=[f"S{i}" for i in range(12)]
    )
    assert res_z["donor_evidence"].design_type == "two_arm"
    assert res_z["donor_evidence"].arm_labels is not None
    assert res_z["donor_evidence"].donor_ids == tuple(f"S{i}" for i in range(12))

    # 3. Untestable Bridge-TMT row must reject corrupted target p-values in Base-R replay
    if _has_r():
        Y_bt = rng.normal(20.0, 0.3, size=(4, 12))
        plex = np.array([0] * 6 + [1] * 6)
        is_br = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
        arm = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1])
        X_bt = np.column_stack([np.ones(12), arm.astype(float)])
        Y_bt[0, arm == 1] = np.nan  # make protein 0 untestable (status=1)
        res_bt = qm.run_bridge_tmt_proteomics(Y_bt, X_bt, np.array([0.0, 1.0]), plex, is_br)
        assert int(res_bt["status"][0]) == 1
        rc_ok = qm.generate_bridge_tmt_receipt(res_bt, feature=0, verify_r=True)
        assert rc_ok["verified_r"] is True
        # Tamper target p_bh and confirm Base-R replay rejects it
        res_bad = {**res_bt, "p_bh": res_bt["p_bh"].copy()}
        res_bad["p_bh"][0] = 0.01
        with pytest.raises(RuntimeError, match="Base-R receipt verification failed"):
            qm.generate_bridge_tmt_receipt(res_bad, feature=0, verify_r=True)
