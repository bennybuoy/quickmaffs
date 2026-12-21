"""v5.0.8 regression & adversarial tests for D-04 (receipt honesty & R replay),
C-09 (studentized 2-arm permutation, tightened SPA peeling, skewness diagnostics &
EL-SPA small-sample calibration), and F14 (deterministic verify seal).

All core statistical kernels and receipt verifiers run strictly zero-SciPy.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from quickmaffs.cli import (
    _check_seal,
    compute_content_seal,
    compute_run_seal,
    compute_verify_seal,
    run_verify,
)
from quickmaffs.exact_inference import (
    DonorEvidence,
    exact_perm_2arm_cr2,
    exact_signflip_cr2,
    spa_signflip_cr2,
)
from quickmaffs.receipts import (
    _resolve_rscript_bin,
    generate_feature_receipt,
    verify_receipt_replay,
)
from quickmaffs.survival_backend import el_spa_cr2

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# D-04: Honest Receipts, Zero Python Float Echo, Live R Replay & Tamper Tests
# ---------------------------------------------------------------------------


def test_d04_no_hardcoded_python_p_exact_and_honest_provenance() -> None:
    """Non-exact replays must NEVER echo Python's p_exact and must expose honest scope metadata."""
    rng = np.random.default_rng(404)

    # 1. Non-exact two_arm unstudentized MC (12v12 -> C(24,12) = 2,704,156 > 5000)
    s_bal = np.concatenate([rng.normal(0.0, 1.0, 12), rng.normal(0.7, 1.0, 12)])
    arm_bal = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    ev_bal = DonorEvidence.from_scores(
        s_bal,
        donor_ids=[f"D{i}" for i in range(24)],
        feature_ids=["F_two_arm_mc"],
        arm_labels=arm_bal,
        design_type="two_arm",
    )
    rec_bal = generate_feature_receipt(ev_bal, max_flips=5000, seed=11, studentized=False)
    assert rec_bal.is_exact is False
    assert rec_bal.two_arm_studentized is False
    assert rec_bal.verification_scope == "cluster_score_replay"
    assert rec_bal.verifies_raw_estimator is False
    assert rec_bal.r_replay_mode == "independent_r_mc"
    assert rec_bal.diff_obs is not None
    # Must NEVER echo Python's p_exact literal inside R or Python replay
    for fmt in (f"{rec_bal.p_exact:.17g}", f"{rec_bal.p_exact:.15g}", f"{rec_bal.p_exact:.10g}"):
        assert fmt not in rec_bal.replay_r
        assert fmt not in rec_bal.replay_python
    assert "B_r <- 10000L" in rec_bal.replay_r
    assert "p_mc_r" in rec_bal.replay_r

    # 2. Non-exact two_arm studentized MC (20v4 -> C(24,4) = 10,626 > 5000)
    s_bf = np.concatenate([rng.normal(0.0, 1.0, 20), rng.normal(0.5, 4.0, 4)])
    arm_bf = np.array([0] * 20 + [1] * 4, dtype=np.int64)
    ev_bf = DonorEvidence.from_scores(
        s_bf,
        donor_ids=[f"D{i}" for i in range(24)],
        feature_ids=["F_two_arm_stud_mc"],
        arm_labels=arm_bf,
        design_type="two_arm",
    )
    rec_bf = generate_feature_receipt(ev_bf, max_flips=5000, seed=12, studentized="auto")
    assert rec_bf.is_exact is False
    assert rec_bf.two_arm_studentized is True
    assert rec_bf.r_replay_mode == "independent_r_mc"
    for fmt in (f"{rec_bf.p_exact:.17g}", f"{rec_bf.p_exact:.15g}"):
        assert fmt not in rec_bf.replay_r
        assert fmt not in rec_bf.replay_python
    assert "welch_p" in rec_bf.replay_r

    # 3. Non-exact signflip MC (P=20 -> 2^19 = 524,288 > 5000)
    s_sf = rng.normal(0.35, 1.0, 20)
    ev_sf = DonorEvidence.from_scores(
        s_sf,
        donor_ids=[f"D{i}" for i in range(20)],
        feature_ids=["F_signflip_mc"],
        design_type="signflip",
    )
    rec_sf = generate_feature_receipt(ev_sf, max_flips=5000, seed=13)
    assert rec_sf.is_exact is False
    assert rec_sf.r_replay_mode == "spa_only"
    assert rec_sf.verification_scope == "cluster_score_replay"
    assert rec_sf.verifies_raw_estimator is False
    for fmt in (f"{rec_sf.p_exact:.17g}", f"{rec_sf.p_exact:.15g}"):
        assert fmt not in rec_sf.replay_r
        assert fmt not in rec_sf.replay_python

    # 4. Exact receipts have r_replay_mode == "exact_enum" & clean markdown/dict hygiene
    ev_ex = DonorEvidence.from_scores(
        s_sf[:10],
        donor_ids=[f"D{i}" for i in range(10)],
        feature_ids=["F_signflip_ex"],
        design_type="signflip",
    )
    rec_ex = generate_feature_receipt(ev_ex, max_flips=4096)
    assert rec_ex.is_exact is True
    assert rec_ex.r_replay_mode == "exact_enum"

    for rec in (rec_bal, rec_bf, rec_sf, rec_ex):
        d = rec.to_dict()
        md = rec.to_markdown()
        assert d["verification_scope"] == "cluster_score_replay"
        assert d["verifies_raw_estimator"] is False
        assert d["r_replay_mode"] == rec.r_replay_mode
        assert "cluster_score_replay" in md
        assert "verifies_raw_estimator=False" in md
        # Strict formatting hygiene (no em/en-dashes or local user paths)
        for text in (md, json.dumps(d), rec.replay_python, rec.replay_r):
            assert "\u2014" not in text
            assert "\u2013" not in text
            assert "/home/" not in text


def test_d04_live_r_replay_exact_and_mc() -> None:
    """Live Base-R and isolated Python replay verify exact, MC, studentized, and near-dominant SPA."""
    r_bin = _resolve_rscript_bin()
    if r_bin is None:
        pytest.skip("Rscript not available for live R replay verification"), "Expected Rscript to be available for live D-04 verification"

    rng = np.random.default_rng(20261215)
    cases = []

    # 1. Exact signflip
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                rng.normal(0.5, 1.0, 10),
                donor_ids=[f"D{i}" for i in range(10)],
                feature_ids=["exact_sf"],
            ),
            max_flips=4096,
        )
    )
    # 2. Exact two_arm unstudentized (6v6)
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                np.concatenate([rng.normal(0.0, 1.0, 6), rng.normal(1.2, 1.0, 6)]),
                donor_ids=[f"D{i}" for i in range(12)],
                feature_ids=["exact_2arm_unstud"],
                arm_labels=[0] * 6 + [1] * 6,
                design_type="two_arm",
            ),
            max_flips=4096,
            studentized="auto",
        )
    )
    # 3. Exact two_arm studentized (8v4 -> C(12,4) = 495)
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                np.concatenate([rng.normal(0.0, 1.0, 8), rng.normal(1.5, 3.0, 4)]),
                donor_ids=[f"D{i}" for i in range(12)],
                feature_ids=["exact_2arm_stud"],
                arm_labels=[0] * 8 + [1] * 4,
                design_type="two_arm",
            ),
            max_flips=4096,
            studentized="auto",
        )
    )
    # 4. Non-exact two_arm unstudentized MC (12v12)
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                np.concatenate([rng.normal(0.0, 1.0, 12), rng.normal(0.75, 1.0, 12)]),
                donor_ids=[f"D{i}" for i in range(24)],
                feature_ids=["mc_2arm_unstud"],
                arm_labels=[0] * 12 + [1] * 12,
                design_type="two_arm",
            ),
            max_flips=5000,
            seed=7,
            studentized=False,
        )
    )
    # 5. Non-exact two_arm studentized MC (20v4)
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                np.concatenate([rng.normal(0.0, 1.0, 20), rng.normal(1.0, 4.0, 4)]),
                donor_ids=[f"D{i}" for i in range(24)],
                feature_ids=["mc_2arm_stud"],
                arm_labels=[0] * 20 + [1] * 4,
                design_type="two_arm",
            ),
            max_flips=5000,
            seed=9,
            studentized="auto",
        )
    )
    # 6. Near-dominant exact signflip (P=16) and multimodal SPA-only (P=20)
    near_dom_16 = np.array([14.0] + [1.0] * 14 + [-1.0], dtype=np.float64)
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                near_dom_16,
                donor_ids=[f"D{i}" for i in range(16)],
                feature_ids=["near_dom_16"],
            ),
            max_flips=65536,
        )
    )
    three_big_20 = np.array([6.0, 5.0, 4.0] + [0.3] * 15 + [-0.3, -0.3], dtype=np.float64)
    cases.append(
        generate_feature_receipt(
            DonorEvidence.from_scores(
                three_big_20,
                donor_ids=[f"D{i}" for i in range(20)],
                feature_ids=["three_big_20"],
            ),
            max_flips=5000,
            seed=17,
        )
    )

    for rec in cases:
        rep = verify_receipt_replay(rec, verify_r=True, rscript_bin=r_bin)
        assert rep["verified"] is True, f"{rec.feature_id}: {rep['failures']}"
        assert rep["r_verified"] is True, f"{rec.feature_id}: R failed {rep['failures']}"
        assert rep["stat_diff"] < 1e-10
        if rec.design_type == "two_arm":
            assert rep["diff_obs_diff"] is not None and rep["diff_obs_diff"] < 1e-10
            if not rec.is_exact:
                assert rep["p_mc_py"] is not None and math.isfinite(rep["p_mc_py"])
                assert rep["p_mc_r"] is not None and math.isfinite(rep["p_mc_r"])
        if rec.p_spa is not None:
            assert rep["p_spa_diff"] is not None and rep["p_spa_diff"] < 1e-11


def test_d04_negative_tamper_tests_fail_replay() -> None:
    """Corrupting p_exact, forged MC counts, stat, diff_obs, or provenance MUST fail replay."""
    r_bin = _resolve_rscript_bin()
    if r_bin is None:
        pytest.skip("Rscript not available for live R replay verification")

    rng = np.random.default_rng(777)
    s_mc = np.concatenate([rng.normal(0.0, 1.0, 12), rng.normal(0.55, 1.0, 12)])
    ev_mc = DonorEvidence.from_scores(
        s_mc,
        donor_ids=[f"D{i}" for i in range(24)],
        feature_ids=["tamper_mc"],
        arm_labels=[0] * 12 + [1] * 12,
        design_type="two_arm",
    )
    rec_mc = generate_feature_receipt(ev_mc, max_flips=5000, seed=3, studentized=False)
    assert rec_mc.is_exact is False
    assert rec_mc.p_exact > 0.05  # ensure wide separation from forged p ~ 0.0002

    # 1. Corrupt p_exact alone -> FAIL
    bad_p = replace(rec_mc, p_exact=0.001)
    rep1 = verify_receipt_replay(bad_p, raise_on_fail=False, verify_r=True, rscript_bin=r_bin)
    assert rep1["verified"] is False
    assert rep1["r_verified"] is False

    # 2. Forge p_exact AND b_strict/b_tie/p_mid consistently with Phipson-Smyth while preserving donor_scores!
    forged_p = 1.0 / (rec_mc.n_total + 1.0)
    forged_mid = 0.5 / (rec_mc.n_total + 1.0)
    forged = replace(rec_mc, b_strict=0, b_tie=0, p_exact=forged_p, p_mid=forged_mid)
    rep2 = verify_receipt_replay(forged, raise_on_fail=False, verify_r=True, rscript_bin=r_bin)
    assert rep2["verified"] is False
    assert rep2["r_verified"] is False
    joined = " | ".join(rep2["failures"])
    assert "p_mc_py" in joined
    assert "p_mc_r" in joined

    # 3. Corrupt score_stat -> FAIL in both Python and R
    bad_stat = replace(rec_mc, score_stat=rec_mc.score_stat + 1.0)
    rep3 = verify_receipt_replay(bad_stat, raise_on_fail=False, verify_r=True, rscript_bin=r_bin)
    assert rep3["verified"] is False
    assert rep3["r_verified"] is False
    assert any("stat mismatch" in f for f in rep3["failures"])
    assert any("R stat mismatch" in f for f in rep3["failures"])

    # 4. Corrupt diff_obs -> FAIL in both Python and R
    assert rec_mc.diff_obs is not None
    bad_diff = replace(rec_mc, diff_obs=rec_mc.diff_obs + 0.5)
    rep4 = verify_receipt_replay(bad_diff, raise_on_fail=False, verify_r=True, rscript_bin=r_bin)
    assert rep4["verified"] is False
    assert rep4["r_verified"] is False
    assert any("diff_obs mismatch" in f for f in rep4["failures"])
    assert any("R diff mismatch" in f for f in rep4["failures"])

    # 5. Corrupt provenance metadata -> FAIL
    for bad_prov in (
        replace(rec_mc, verification_scope="raw_estimator"),
        replace(rec_mc, verifies_raw_estimator=True),
        replace(rec_mc, r_replay_mode="exact_enum"),
        replace(rec_mc, diff_obs=None),
        replace(rec_mc, p_floor=-1.0),
    ):
        with pytest.raises(AssertionError):
            verify_receipt_replay(bad_prov, raise_on_fail=True)

    # 6. Forged MC signflip receipt, removed p_spa, forged skew, all-zero MC forging, and float counts -> FAIL
    ev_sf = DonorEvidence.from_scores(
        rng.normal(0.2, 1.0, 20),
        donor_ids=[f"D{i}" for i in range(20)],
        feature_ids=["tamper_sf_mc"],
    )
    rec_sf = generate_feature_receipt(ev_sf, max_flips=5000, seed=5)
    assert rec_sf.is_exact is False and rec_sf.p_exact > 0.1
    forged_sf = replace(
        rec_sf,
        b_strict=0,
        b_tie=0,
        p_exact=1.0 / (rec_sf.n_total + 1.0),
        p_mid=0.5 / (rec_sf.n_total + 1.0),
    )
    rep6 = verify_receipt_replay(forged_sf, raise_on_fail=False)
    assert rep6["verified"] is False
    assert any("p_mc_py" in f for f in rep6["failures"])

    assert verify_receipt_replay(replace(rec_sf, p_spa=None), raise_on_fail=False)["verified"] is False
    assert verify_receipt_replay(replace(rec_sf, score_skewness=999.0, skew_warning=True), raise_on_fail=False)["verified"] is False
    assert verify_receipt_replay(
        replace(rec_mc, b_strict=rec_mc.b_strict + 0.9, n_total=rec_mc.n_total + 0.9),
        raise_on_fail=False,
    )["verified"] is False

    # 7. All-zero MC count/mid-p forging rejected
    ev_z8 = DonorEvidence.from_scores(np.zeros(8), donor_ids=[f"D{i}" for i in range(8)], feature_ids=["z8"])
    rec_z8 = generate_feature_receipt(ev_z8, max_flips=8)
    assert verify_receipt_replay(rec_z8)["verified"] is True
    assert verify_receipt_replay(replace(rec_z8, b_strict=8, b_tie=0, p_mid=8.5 / 9.0), raise_on_fail=False)["verified"] is False
    rec_z1 = generate_feature_receipt(ev_z8, max_flips=1)
    assert verify_receipt_replay(replace(rec_z1, b_strict=0, b_tie=0, p_exact=0.5, p_mid=0.25), raise_on_fail=False)["verified"] is False

    # 8. Non-executable rscript_bin fails cleanly without PermissionError
    rep_ne = verify_receipt_replay(rec_z8, raise_on_fail=False, verify_r=True, rscript_bin=str(REPO_ROOT / "quickmaffs" / "cli.py"))
    assert rep_ne["verified"] is False and rep_ne["r_verified"] is False


def test_d04_edge_cases_n1_gt_n0_extreme_scale_and_nonfinite() -> None:
    """Honest receipts for n1>n0, extreme scales 1e-200..1e200, and non-finite scores self-verify in Py & R."""
    r_bin = _resolve_rscript_bin()
    if r_bin is None:
        pytest.skip("Rscript not available for live R replay verification")

    # n1 > n0 with cancelling 1e16 pair
    ev_10 = DonorEvidence.from_scores(
        [1e16, -1e16, 1.0, 2.0, -1.0],
        donor_ids=[f"D{i}" for i in range(5)],
        feature_ids=["n1_gt_n0"],
        arm_labels=[0, 0, 1, 1, 1],
        design_type="two_arm",
    )
    rec_10 = generate_feature_receipt(ev_10, studentized=False, backend="python")
    rep_10 = verify_receipt_replay(rec_10, verify_r=True, rscript_bin=r_bin)
    assert rep_10["verified"] and rep_10["r_verified"]

    # Extreme two-arm scales 1e-200 and 1e200 in R replay
    for sc in (1e-200, 1e200):
        ev_sc = DonorEvidence.from_scores(
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]) * sc,
            donor_ids=[f"D{i}" for i in range(5)],
            feature_ids=[f"scale_{sc}"],
            arm_labels=[0, 0, 1, 1, 1],
            design_type="two_arm",
        )
        rec_sc = generate_feature_receipt(ev_sc, studentized=False)
        rep_sc = verify_receipt_replay(rec_sc, verify_r=True, rscript_bin=r_bin)
        assert rep_sc["verified"] and rep_sc["r_verified"], (sc, rep_sc["failures"])

    # Non-finite donor scores self-verify in Python and R
    for bad_v in ([math.nan, 1.0, 2.0, 3.0], [math.inf, 1.0, 2.0, 3.0]):
        ev_nf = DonorEvidence.from_scores(bad_v, donor_ids=[f"D{i}" for i in range(4)], feature_ids=["nf"])
        rec_nf = generate_feature_receipt(ev_nf, backend="python")
        rep_nf = verify_receipt_replay(rec_nf, verify_r=True, rscript_bin=r_bin)
        assert rep_nf["verified"] and rep_nf["r_verified"], (bad_v, rep_nf["failures"])


def test_d04_verify_receipt_10_require_r_guard() -> None:
    """verify_receipt_10_multiome_v5.py exposes r_verified=True and fails loudly when QUICKMAFFS_REQUIRE_R=1 & R missing."""
    import quickmaffs as _qm
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(_qm.__file__).resolve().parents[1])

    # 1. Default run resolves R cleanly and reports r_verified=True (when R is installed)
    res_ok = subprocess.run(
        [sys.executable, str(REPO_ROOT / "audits" / "verify_receipt_10_multiome_v5.py")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert res_ok.returncode == 0, f"STDOUT:\n{res_ok.stdout}\nSTDERR:\n{res_ok.stderr}"
    if _resolve_rscript_bin() is not None:
        assert "ALL_RECEIPT_10_MULTIOME_V5_VERIFIED (r_verified=True)" in res_ok.stdout

    # 2. QUICKMAFFS_REQUIRE_R=1 with missing RSCRIPT_BIN MUST fail (never silently PASS)
    env_fail = dict(env)
    env_fail["QUICKMAFFS_REQUIRE_R"] = "1"
    env_fail["RSCRIPT_BIN"] = "/nonexistent/path/to/Rscript"
    res_fail = subprocess.run(
        [sys.executable, str(REPO_ROOT / "audits" / "verify_receipt_10_multiome_v5.py")],
        env=env_fail,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert res_fail.returncode != 0
    assert "QUICKMAFFS_REQUIRE_R=1" in (res_fail.stderr + res_fail.stdout)

    # 3. Under python -OB with RSCRIPT_BIN=/usr/bin/true (empty output), MUST still fail (assertions not stripped!)
    if Path("/usr/bin/true").is_file():
        env_true = dict(env)
        env_true["QUICKMAFFS_REQUIRE_R"] = "1"
        env_true["RSCRIPT_BIN"] = "/usr/bin/true"
        res_true = subprocess.run(
            [sys.executable, "-OB", str(REPO_ROOT / "audits" / "verify_receipt_10_multiome_v5.py")],
            env=env_true,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert res_true.returncode != 0


# ---------------------------------------------------------------------------
# C-09: Behrens-Fisher Studentized 2-Arm, Tightened SPA Peeling & Skewness
# ---------------------------------------------------------------------------


def test_c09_behrens_fisher_studentized_2arm_calibration() -> None:
    """Studentized 2-arm permutation fixes Neon's Behrens-Fisher FPR blowup while keeping balanced parity."""
    rng = np.random.default_rng(20260909)
    n_draws = 2000

    # Scenario 1: n=(20, 4), sd=(1, 4) -> unstudentized ~36%, studentized ~5%
    arm1 = np.array([0] * 20 + [1] * 4, dtype=np.int64)
    S1 = np.vstack([rng.normal(0.0, 1.0, (20, n_draws)), rng.normal(0.0, 4.0, (4, n_draws))])
    r_un1 = exact_perm_2arm_cr2(S1, arm1, max_perms=1000, seed=1, studentized=False)
    r_st1 = exact_perm_2arm_cr2(S1, arm1, max_perms=1000, seed=1, studentized="auto")
    assert bool(np.all(~r_un1["studentized"]))
    assert bool(np.all(r_st1["studentized"]))
    fpr_un1 = float(np.mean(r_un1["p_exact"] <= 0.05))
    fpr_st1 = float(np.mean(r_st1["p_exact"] <= 0.05))
    assert fpr_un1 > 0.28, f"Expected severe Behrens-Fisher inflation unstudentized, got {fpr_un1:.4f}"
    assert 0.025 <= fpr_st1 <= 0.080, f"Studentized Behrens-Fisher FPR out of band: {fpr_st1:.4f}"

    # Scenario 2: n=(15, 5), sd=(1, 3) -> unstudentized ~23%, studentized ~5%
    arm2 = np.array([0] * 15 + [1] * 5, dtype=np.int64)
    S2 = np.vstack([rng.normal(0.0, 1.0, (15, n_draws)), rng.normal(0.0, 3.0, (5, n_draws))])
    r_un2 = exact_perm_2arm_cr2(S2, arm2, max_perms=1000, seed=2, studentized=False)
    r_st2 = exact_perm_2arm_cr2(S2, arm2, max_perms=1000, seed=2, studentized=True)
    fpr_un2 = float(np.mean(r_un2["p_exact"] <= 0.05))
    fpr_st2 = float(np.mean(r_st2["p_exact"] <= 0.05))
    assert fpr_un2 > 0.18, f"Expected Behrens-Fisher inflation unstudentized, got {fpr_un2:.4f}"
    assert 0.025 <= fpr_st2 <= 0.080, f"Studentized Behrens-Fisher FPR out of band: {fpr_st2:.4f}"

    # Balanced (6v6): studentized="auto" stays unstudentized with exact parity;
    # Unequal arms with min_arm >= 3 (e.g., 7v6): studentized="auto" activates Behrens-Fisher studentization (v5.1.1 F-09)
    arm_bal = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    Sb = rng.normal(0.0, 1.0, (12, 20))
    ra = exact_perm_2arm_cr2(Sb, arm_bal, max_perms=4096, studentized="auto")
    rf = exact_perm_2arm_cr2(Sb, arm_bal, max_perms=4096, studentized=False)
    assert bool(np.all(~ra["studentized"]))
    np.testing.assert_array_equal(ra["p_exact"], rf["p_exact"])
    np.testing.assert_array_equal(ra["b_strict"], rf["b_strict"])
    np.testing.assert_array_equal(ra["b_tie"], rf["b_tie"])

    arm_unb = np.array([0] * 7 + [1] * 6, dtype=np.int64)
    Su = rng.normal(0.0, 1.0, (13, 20))
    ra_u = exact_perm_2arm_cr2(Su, arm_unb, max_perms=4096, studentized="auto")
    rt_u = exact_perm_2arm_cr2(Su, arm_unb, max_perms=4096, studentized=True)
    assert bool(np.all(ra_u["studentized"]))
    np.testing.assert_array_equal(ra_u["p_exact"], rt_u["p_exact"])

    # Shift invariance, scale invariance, and arm-swap symmetry for exact studentized 2-arm (8v4)
    arm_ex = np.array([0] * 8 + [1] * 4, dtype=np.int64)
    s_ex = np.concatenate([rng.normal(0.0, 1.0, 8), rng.normal(1.2, 3.0, 4)])
    r0 = exact_perm_2arm_cr2(s_ex, arm_ex, max_perms=10000, studentized=True)
    r_shift = exact_perm_2arm_cr2(s_ex + 1e6, arm_ex, max_perms=10000, studentized=True)
    r_scale = exact_perm_2arm_cr2(s_ex * 1e8, arm_ex, max_perms=10000, studentized=True)
    r_swap = exact_perm_2arm_cr2(s_ex, 1 - arm_ex, max_perms=10000, studentized=True)
    assert bool(r0["is_exact"]) and bool(r0["studentized"])
    assert abs(float(r0["p_exact"]) - float(r_shift["p_exact"])) == 0.0
    assert abs(float(r0["p_exact"]) - float(r_scale["p_exact"])) == 0.0
    assert abs(float(r0["p_exact"]) - float(r_swap["p_exact"])) == 0.0

    # Balanced exact studentized=True works without IndexError; singleton arm raises ValueError
    r_bal_st = exact_perm_2arm_cr2([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1], studentized=True)
    assert bool(r_bal_st["is_exact"]) and bool(r_bal_st["studentized"]) and math.isfinite(float(r_bal_st["p_exact"]))
    with pytest.raises(ValueError, match="at least 2 observations per arm"):
        exact_perm_2arm_cr2(range(5), [1, 0, 0, 0, 0], studentized=True)


def test_c09_spa_near_dominant_peeling_and_native_parity() -> None:
    """Tightened SPA peeling eliminates Neon's 0.61x dip and preserves native==python parity."""
    vectors = {
        "near_dom_pos_16": np.array([14.0] + [1.0] * 14 + [-1.0], dtype=np.float64),
        "near_dom_neg_16": np.array([14.0] + [1.0] * 13 + [-1.0, -1.0], dtype=np.float64),
        "near_dom_half_16": np.array([8.0] + [1.0] * 13 + [-1.0, -1.0], dtype=np.float64),
        "near_dom_09_16": np.array([13.5] + [1.0] * 14 + [-1.0], dtype=np.float64),
        "bimodal_16": np.array([5.0, 5.0] + [0.5] * 12 + [-0.5, -0.5], dtype=np.float64),
        "two_big_16": np.array([8.0, 7.0] + [0.5] * 12 + [-0.5, -0.5], dtype=np.float64),
        "three_big_20": np.array([6.0, 5.0, 4.0] + [0.3] * 15 + [-0.3, -0.3], dtype=np.float64),
        "near_dom_cont_20": np.array([16.0] + [float(1.0 + 0.03 * i) for i in range(17)] + [-1.1, -1.2], dtype=np.float64),
    }

    def _exact_signflip_p_oracle(v: np.ndarray) -> float:
        P = len(v)
        if P <= 18:
            r_ex = exact_signflip_cr2(v, max_flips=1 << 20)
            assert bool(r_ex["is_exact"])
            return float(r_ex["p_exact"])
        # Direct exact 2^(P-1) enumeration oracle for P=20 (524,288 flips)
        M = 1 << (P - 1)
        au = abs(float(np.sum(v)))
        tol = 1e-12 * float(np.sum(np.abs(v)))
        bits = np.arange(P - 1, dtype=np.uint64)[None, :]
        ge = 0
        for m0 in range(0, M, 16384):
            ix = np.arange(m0, min(M, m0 + 16384), dtype=np.uint64)[:, None]
            fl = np.abs(v[0] + np.where(((ix >> bits) & 1) != 0, -1.0, 1.0) @ v[1:])
            ge += int(np.sum(fl >= au - tol))
        return ge / float(M)

    for name, v in vectors.items():
        p_ex = _exact_signflip_p_oracle(v)
        r_nat = spa_signflip_cr2(v, backend="native")
        r_py = spa_signflip_cr2(v, backend="python")
        p_nat = float(r_nat["p_spa"])
        p_py = float(r_py["p_spa"])
        assert abs(p_nat - p_py) < 1e-12, f"{name}: native={p_nat} vs py={p_py}"
        ratio = p_nat / p_ex
        assert 0.85 <= ratio <= 1.25, f"{name}: ratio={ratio:.4f} (p_spa={p_nat:.6e}, p_ex={p_ex:.6e})"

    # Scale invariance, zero catastrophic cancellation on cancelling big pair, and Astra lattice/zero-mass regressions
    for v_extra in (
        np.array([1024.0, -1024.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0], dtype=np.float64),
        np.array([1e10, -1e10, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0], dtype=np.float64),
        np.array([2.0, 1.0, 1.0, -0.999999999991], dtype=np.float64),
        np.array([10.0, 2.0] + [1.0] * 7 + [-1.0] * 9, dtype=np.float64),
    ):
        p_c_ex = float(exact_signflip_cr2(v_extra, max_flips=1 << 18)["p_exact"])
        p_c_nat = float(spa_signflip_cr2(v_extra, backend="native")["p_spa"])
        p_c_py = float(spa_signflip_cr2(v_extra, backend="python")["p_spa"])
        assert abs(p_c_nat - p_c_py) < 1e-12
        assert abs(p_c_nat - p_c_ex) < 1e-12, (v_extra[:4], p_c_nat, p_c_ex)

    v_big = vectors["near_dom_pos_16"] * 1e100
    v_sml = vectors["near_dom_pos_16"] * 1e-100
    p0 = float(spa_signflip_cr2(vectors["near_dom_pos_16"], backend="native")["p_spa"])
    assert abs(float(spa_signflip_cr2(v_big, backend="native")["p_spa"]) - p0) < 1e-12
    assert abs(float(spa_signflip_cr2(v_sml, backend="native")["p_spa"]) - p0) < 1e-12


def test_c09_skewness_diagnostics_across_kernels() -> None:
    """score_skewness & skew_warning trigger iff P <= 12 and |skew| > 1.0 across all kernels."""
    skewed_small = np.array([10.0, 0.2, 0.1, 0.0, -0.1, -0.2, -0.1, 0.1], dtype=np.float64)
    sym_small = np.array([-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0], dtype=np.float64)
    skewed_large = np.concatenate([skewed_small, np.zeros(8, dtype=np.float64)])

    for fn in (exact_signflip_cr2, spa_signflip_cr2):
        r1 = fn(skewed_small)
        r2 = fn(sym_small)
        r3 = fn(skewed_large)
        assert float(r1["score_skewness"]) > 1.0 and bool(r1["skew_warning"]) is True
        assert abs(float(r2["score_skewness"])) < 1e-12 and bool(r2["skew_warning"]) is False
        assert float(r3["score_skewness"]) > 1.0 and bool(r3["skew_warning"]) is False

    # Scale invariance on extreme magnitudes & constant [0.1, 0.1, 0.1] exact zero skewness
    r_hi = spa_signflip_cr2(skewed_small * 1e150)
    r_lo = spa_signflip_cr2(skewed_small * 1e-150)
    assert abs(float(r_hi["score_skewness"]) - float(r_lo["score_skewness"])) < 1e-12
    assert bool(r_hi["skew_warning"]) is True
    assert float(exact_signflip_cr2(np.full(3, 0.1), backend="python")["score_skewness"]) == 0.0
    assert float(spa_signflip_cr2(np.full(3, 0.1), backend="python")["score_skewness"]) == 0.0

    # Receipt exposes skewness warning for small skewed CR2 scores
    rec = generate_feature_receipt(
        DonorEvidence.from_scores(skewed_small, donor_ids=[f"D{i}" for i in range(8)], feature_ids=["skewed_g"])
    )
    assert rec.score_skewness is not None and rec.score_skewness > 1.0
    assert rec.skew_warning is True
    assert any("skewness" in w.lower() for w in rec.warnings)

    # EL-SPA survival backend takes SoA (H_clusters, F_features) and exposes score_skewness & skew_warning
    U_mat = np.column_stack([skewed_small, sym_small])
    el_r = el_spa_cr2(U_mat, eb_mode="none", backend="native")
    assert float(el_r["score_skewness"][0]) > 1.0 and bool(el_r["skew_warning"][0]) is True
    assert abs(float(el_r["score_skewness"][1])) < 1e-12 and bool(el_r["skew_warning"][1]) is False


def test_c09_el_spa_small_sample_skew_calibration() -> None:
    """Small-sample EL-SPA calibration curbs Astra's Exp(1)-1 inflation while keeping Normal calibrated."""
    rng = np.random.default_rng(20261209)
    n_draws = 2000

    for G in (4, 6, 8, 10):
        # el_spa_cr2 layout is SoA (H_clusters, F_features)
        U_norm = rng.normal(0.0, 1.0, size=(G, n_draws))
        U_exp = rng.exponential(1.0, size=(G, n_draws)) - 1.0

        r_norm_cal = el_spa_cr2(U_norm, eb_mode="none", backend="native", skew_calibration="auto")
        r_exp_raw = el_spa_cr2(U_exp, eb_mode="none", backend="native", skew_calibration=False)
        r_exp_cal = el_spa_cr2(U_exp, eb_mode="none", backend="native", skew_calibration="auto")
        r_exp_py = el_spa_cr2(U_exp, eb_mode="none", backend="python", skew_calibration="auto")

        # Native == Python exact parity
        assert float(np.max(np.abs(r_exp_cal["p_el_spa"] - r_exp_py["p_el_spa"]))) < 1e-12
        assert float(np.max(np.abs(r_exp_cal["score_skewness"] - r_exp_py["score_skewness"]))) < 1e-12
        assert bool(np.array_equal(r_exp_cal["skew_warning"], r_exp_py["skew_warning"]))

        fpr_norm = float(np.mean(r_norm_cal["p_el_spa"] <= 0.05))
        fpr_exp_raw = float(np.mean(r_exp_raw["p_el_spa"] <= 0.05))
        fpr_exp_cal = float(np.mean(r_exp_cal["p_el_spa"] <= 0.05))

        assert fpr_norm <= 0.065, f"G={G} Normal FPR too high: {fpr_norm:.4f}"
        assert fpr_exp_raw > 0.085, f"G={G} expected uncalibrated Exp(1)-1 inflation, got {fpr_exp_raw:.4f}"
        max_exp_fpr = 0.085 if G == 4 else 0.070
        assert fpr_exp_cal <= max_exp_fpr, (
            f"G={G} calibrated Exp(1)-1 FPR={fpr_exp_cal:.4f} > {max_exp_fpr} (raw={fpr_exp_raw:.4f})"
        )
        assert fpr_exp_cal < fpr_exp_raw - 0.025

    # Overflow safety (including +-1e308), Hall (1992) a_h/2 constant term, and scale invariance under over="raise"
    U_ext = np.array([[1e150], [-1e149], [2e149], [-5e149], [3e149], [1e148]], dtype=np.float64)
    U_unit = U_ext * 1e-150
    with np.errstate(over="raise"):
        r_ext = el_spa_cr2(U_ext, eb_mode="none", backend="native", skew_calibration="auto")
        r_unit = el_spa_cr2(U_unit, eb_mode="none", backend="native", skew_calibration="auto")
        r_308 = el_spa_cr2(np.array([1e308, -1e308, 1e308, -1e308]), eb_mode="none", backend="native")
        r_c01 = el_spa_cr2(np.array([0.1, 0.1, 0.1]), eb_mode="none", backend="native")
    assert abs(float(r_ext["p_el_spa"][0]) - float(r_unit["p_el_spa"][0])) < 1e-12
    assert float(r_308["score_skewness"][0]) == 0.0
    assert float(r_c01["score_skewness"][0]) == 0.0
    # Hall (1992) / Zhou & Dinh (2005) constant term is a_h/2 (not a_h/3)
    p_hall_ref = float(el_spa_cr2(np.array([-2.0, -2.0, -2.0, -0.998]), eb_mode="none", backend="native")["p_el_spa"][0])
    assert p_hall_ref > 0.05


# ---------------------------------------------------------------------------
# F14: Deterministic Content Seal vs Run Envelope Seal
# ---------------------------------------------------------------------------


def test_f14_deterministic_content_seal_and_tamper_detection(tmp_path: Path) -> None:
    """content_seal_sha256 & seal_sha256 are deterministic across runs and invariant to timestamps/timings."""
    r1, rc1 = run_verify(quiet=True)
    r2, rc2 = run_verify(quiet=True)
    assert rc1 == 0 and rc2 == 0
    assert r1["gates_passed"] == r1["gates_total"] == 18

    # Deterministic content seal identical across consecutive runs
    assert r1["content_seal_sha256"] == r2["content_seal_sha256"]
    assert r1["seal_sha256"] == r1["content_seal_sha256"]
    assert r2["seal_sha256"] == r2["content_seal_sha256"]
    assert compute_content_seal(r1) == r1["content_seal_sha256"]
    assert compute_verify_seal(r1) == r1["seal_sha256"]
    assert compute_run_seal(r1) == r1["run_seal_sha256"]
    assert r1["run_seal_sha256"] != r2["run_seal_sha256"]

    p1 = tmp_path / "verify_1.json"
    p1.write_text(json.dumps(r1, indent=2) + "\n", encoding="utf-8")
    assert _check_seal(str(p1)) == 0

    # Mutating wall-clock timestamp & timings keeps content_seal identical, invalidates run_seal
    r_mut = copy.deepcopy(r1)
    r_mut["timestamp_utc"] = "1999-01-01T00:00:00Z"
    r_mut["elapsed_sec"] = 12345.67
    for g in r_mut["gates"]:
        g["elapsed_ms"] = 999.99
    assert compute_content_seal(r_mut) == r1["content_seal_sha256"]
    assert compute_verify_seal(r_mut) == r1["seal_sha256"]
    assert compute_run_seal(r_mut) != r1["run_seal_sha256"]
    p_mut = tmp_path / "verify_mut.json"
    p_mut.write_text(json.dumps(r_mut, indent=2) + "\n", encoding="utf-8")
    assert _check_seal(str(p_mut)) == 1

    # Mutating a gate status or metric breaks content_seal_sha256, seal_sha256, and _check_seal
    r_bad = copy.deepcopy(r1)
    r_bad["gates"][0]["status"] = "FAIL"
    assert compute_content_seal(r_bad) != r1["content_seal_sha256"]
    assert compute_verify_seal(r_bad) != r1["seal_sha256"]
    p_bad = tmp_path / "verify_bad.json"
    p_bad.write_text(json.dumps(r_bad, indent=2) + "\n", encoding="utf-8")
    assert _check_seal(str(p_bad)) == 1

    # Stripping run_seal_sha256 from dual-seal payload must FAIL _check_seal; legacy single-seal remains valid
    r_strip = copy.deepcopy(r1)
    r_strip.pop("run_seal_sha256")
    r_strip["timestamp_utc"] = "1999-01-01T00:00:00Z"
    p_strip = tmp_path / "verify_strip.json"
    p_strip.write_text(json.dumps(r_strip, indent=2) + "\n", encoding="utf-8")
    assert _check_seal(str(p_strip)) == 1

    r_legacy = copy.deepcopy(r1)
    r_legacy.pop("content_seal_sha256")
    r_legacy.pop("run_seal_sha256")
    r_legacy["seal_sha256"] = compute_run_seal(r_legacy)
    p_leg = tmp_path / "verify_legacy.json"
    p_leg.write_text(json.dumps(r_legacy, indent=2) + "\n", encoding="utf-8")
    assert _check_seal(str(p_leg)) == 0

    # Host paths in failed-gate error messages do not leak into content_seal_sha256
    fail_a = {
        "schema_version": "quickmaffs.verify.v1",
        "quickmaffs_version": "5.0.8",
        "status": "FAIL",
        "gates_passed": 0,
        "gates_total": 1,
        "gates": [{"id": "g1", "status": "FAIL", "error": "TimeoutExpired: /tmp/host-a/run"}],
    }
    fail_b = copy.deepcopy(fail_a)
    fail_b["gates"][0]["error"] = "TimeoutExpired: /tmp/host-b/run"
    assert compute_content_seal(fail_a) == compute_content_seal(fail_b)


# ---------------------------------------------------------------------------
# End-to-End Zero-SciPy Isolation Gate
# ---------------------------------------------------------------------------


def test_zero_scipy_end_to_end_v508() -> None:
    """Every D-04, C-09, and F14 API executes cleanly under active sys.modules['scipy'] = None."""
    import quickmaffs as _qm
    pkg_root = Path(_qm.__file__).resolve().parents[1]
    verify_r_flag = _resolve_rscript_bin() is not None
    code = f"""
import sys
sys.modules["scipy"] = None
sys.path.insert(0, {str(pkg_root)!r})

import numpy as np
from quickmaffs.exact_inference import DonorEvidence, exact_perm_2arm_cr2, exact_signflip_cr2, spa_signflip_cr2
from quickmaffs.receipts import generate_feature_receipt, verify_receipt_replay
from quickmaffs.survival_backend import el_spa_cr2
from quickmaffs.cli import compute_content_seal, compute_run_seal, compute_verify_seal

rng = np.random.default_rng(123)
# 1. D-04 studentized MC receipt + live R replay
s2 = np.concatenate([rng.normal(0.0, 1.0, 20), rng.normal(1.2, 4.0, 4)])
ev = DonorEvidence.from_scores(s2, donor_ids=[f"D{{i}}" for i in range(24)], feature_ids=["G0"], arm_labels=[0]*20+[1]*4, design_type="two_arm")
rec = generate_feature_receipt(ev, max_flips=4000, seed=42, studentized="auto")
rep = verify_receipt_replay(rec, verify_r={verify_r_flag!r})
assert rep["verified"] and ({not verify_r_flag!r} or rep["r_verified"])
assert rec.verification_scope == "cluster_score_replay" and rec.verifies_raw_estimator is False

# 2. C-09 near-dominant SPA & EL-SPA calibration
nd = np.array([14.0] + [1.0]*14 + [-1.0], dtype=np.float64)
p_spa = float(spa_signflip_cr2(nd)["p_spa"])
p_ex = float(exact_signflip_cr2(nd)["p_exact"])
assert abs(p_spa - p_ex) < 1e-12
U = rng.exponential(1.0, size=(6, 20)) - 1.0
el = el_spa_cr2(U, eb_mode="none")
assert "score_skewness" in el and "skew_warning" in el
assert el["score_skewness"].shape == (20,) and el["skew_warning"].shape == (20,)

# 3. F14 seal helpers
stub = {{
    "schema_version": "quickmaffs.verify.v1",
    "quickmaffs_version": "5.0.8",
    "timestamp_utc": "2026-12-15T00:00:00Z",
    "status": "PASS",
    "gates_passed": 1,
    "gates_total": 1,
    "elapsed_sec": 0.5,
    "gates": [{{"id": "g1", "status": "PASS", "elapsed_ms": 10.0, "metrics": {{"x": 1.0}}}}],
}}
stub2 = dict(stub, timestamp_utc="2099-01-01T00:00:00Z", elapsed_sec=9.9)
assert compute_content_seal(stub) == compute_content_seal(stub2) == compute_verify_seal(stub)
assert compute_run_seal(stub) != compute_run_seal(stub2)
assert sys.modules.get("scipy") is None
print("ZERO_SCIPY_V508_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_SCIPY_V508_OK" in proc.stdout
