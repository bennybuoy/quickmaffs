#!/usr/bin/env python3
"""QuickMAFFS v1.1.0 Vignette 05: Six New Mathematical Frontiers, Base-R Receipt & Lean 4 Inventory (Zero SciPy).

Demonstrates end-to-end on synthetic data (runs in ~3 s on CPU, zero SciPy):
  1. Tier-decoupled 0.0-ULP multi-contrast Kish leverage + geometric exact-zero-df voom + TREAT
  2. Few-cluster heterogeneous-ICC repeated measures via GLMM-EB (run_glmm_reml_eb)
  3. Genome-wide coupled-prior causal sensitivity bounds (summary & panel modes)
  4. Post-selection count thinning & exact Besag-Clifford sequential Monte Carlo stopping
  5. Skewed-donor spatial Adjusted Empirical Likelihood (inference="ael")
  6. Crossed donor x plex MNAR multi-omic joint likelihood + calibration-uncertainty propagation
  7. Standalone vanilla Base-R receipt replay & 14 Lean 4 theorem module inventory
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
if importlib.util.find_spec("quickmaffs") is None:
    _REPO_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

import numpy as np
import quickmaffs as qm
from quickmaffs import causal_sens, glmm_eb, joint_multiomic, spatial_reml, thinning


def section_1_bulk_tier_and_geometric() -> None:
    print("\n=== 1. Tier-Decoupled Multi-Contrast & Geometric Exact-Zero-df voom + TREAT ===")
    rng = np.random.default_rng(1101)
    # 3-group design: 8v8 primary arm + 3-sample extra arm (distinct Kish tiers!)
    n_per = [8, 8, 3]
    N = sum(n_per)
    grp = np.repeat([0, 1, 2], n_per)
    X = np.zeros((N, 3), dtype=np.float64)
    for j in range(3):
        X[grp == j, j] = 1.0
    G = 250
    Y = rng.poisson(60.0, size=(G, N)).astype(np.float64)
    Y[:25, grp == 1] = rng.poisson(160.0, size=(25, 8)).astype(np.float64)
    # Inject one all-zero-arm gene to exercise Lun-Smyth exact-zero residual df adjustment
    Y[249, grp == 0] = 0.0
    Y[249, grp == 1] = [55.0, 82.0, 61.0, 74.0, 90.0, 68.0, 77.0, 63.0]

    c_main = np.array([-1.0, 1.0, 0.0])
    c_small = np.array([-1.0, 0.0, 1.0])
    r_single = qm.run_de(Y, X, contrast=c_main, n_threads=4, check_latent_clusters=False)
    r_joint = qm.run_de(
        Y, X, contrasts={"main": c_main, "small": c_small},
        n_threads=4, check_latent_clusters=False,
    )
    max_drift = float(np.nanmax(np.abs(r_single["p_comp"] - r_joint["contrasts"]["main"]["p_comp"])))
    assert max_drift == 0.0, f"Expected 0.0-ULP drift, got {max_drift}"

    r_geom = qm.run_de(
        Y, X, contrast=c_main, estimand="geometric", lfc_threshold=0.50,
        n_threads=4, check_latent_clusters=False,
    )
    df_zero_gene = float(r_geom["eb_info"]["df_residual"][249])
    df_clean_gene = float(r_geom["eb_info"]["df_residual"][0])
    print(f"  Single-vs-joint max |dp| (2 distinct Kish tiers): {max_drift:.1e} (exact 0.0 ULP)")
    print(f"  Geometric TREAT(0.50) true-DE hits (top 25): {int(np.sum(r_geom['q_comp'][:25] <= 0.05))}/25")
    print(f"  Exact-zero-arm residual df: clean={df_clean_gene:.0f} -> all-zero-arm={df_zero_gene:.0f}")
    assert df_zero_gene < df_clean_gene


def section_2_glmm_eb() -> None:
    print("\n=== 2. Few-Cluster Hetero-ICC Repeated Measures (GLMM-EB) ===")
    rng = np.random.default_rng(1102)
    G, D, reps = 300, 8, 3
    N = D * reps
    donor = np.repeat(np.arange(D), reps)
    trt = np.repeat(np.array([0.0] * (D // 2) + [1.0] * (D // 2)), reps)
    X = np.column_stack([np.ones(N), trt])
    c = np.array([0.0, 1.0])
    rho = rng.uniform(0.1, 0.85, size=G)
    u = rng.normal(0.0, 1.0, size=(G, D)) * (0.45 * np.sqrt(rho))[:, None]
    e = rng.normal(0.0, 1.0, size=(G, N)) * (0.45 * np.sqrt(1.0 - rho))[:, None]
    Y = 8.0 + u[:, donor] + e
    Y[:20] += 1.4 * trt[None, :]
    r = glmm_eb.run_glmm_reml_eb(Y, X, c, cluster_id=donor)
    tp = int(np.sum(r["q_bh"][:20] <= 0.05))
    fp = int(np.sum(r["q_bh"][20:] <= 0.05))
    print(f"  GLMM-EB (D={D} donors, hetero-ICC): TP={tp}/20, FP={fp}/280, median_df={float(np.nanmedian(r['df'])):.2f}")
    assert tp >= 10 and fp <= 5


def section_3_coupled_sensitivity() -> None:
    print("\n=== 3. Genome-Wide Coupled-Prior Causal Sensitivity Bounds ===")
    rng = np.random.default_rng(1103)
    G = 400
    df_res = np.full(G, 6.0)
    rss = rng.chisquare(6.0, size=G) * 0.4
    theta = np.zeros(G)
    theta[:10] = 2.2
    c_info = np.full(G, 0.5)
    res_sum = causal_sens.coupled_sensitivity_bounds(
        theta, rss_raw=rss, contrast_info=c_info, df_residual=df_res,
        df_prior=12.0, s2_prior=0.4, a=0.2, b=0.35, pi_z=0.30,
        panel_mode=False, frontier=False,
    )
    res_pan = causal_sens.coupled_sensitivity_bounds(
        theta, rss_raw=rss, contrast_info=c_info, df_residual=df_res,
        df_prior=12.0, s2_prior=0.4, a=0.2, b=0.35, pi_z=0.30,
        panel_mode=True, frontier=True,
    )
    print(f"  Summary mode d0 bracket: [{float(res_sum['d0_lo'][0]):.2f}, {float(res_sum['d0_hi'][0]):.2f}], p_coupled_hi[0]={float(res_sum['p_coupled_hi'][0]):.3e}")
    print(f"  Panel mode   d0 bracket: [{float(res_pan['d0_lo'][0]):.2f}, {float(res_pan['d0_hi'][0]):.2f}], p_coupled_hi[0]={float(res_pan['p_coupled_hi'][0]):.3e}")
    assert np.all(np.isfinite(res_pan["p_coupled_hi"]))


def section_4_thinning_besag_clifford() -> None:
    print("\n=== 4. Post-Selection Count Thinning & Besag-Clifford Sequential MC ===")
    rng = np.random.default_rng(1104)
    G, n_donors, cells_per_donor = 40, 12, 30  # >= 24 cells per donor required
    N = n_donors * cells_per_donor
    donor = np.repeat(np.arange(n_donors, dtype=np.int32), cells_per_donor)
    arm = np.repeat(np.array([0] * (n_donors // 2) + [1] * (n_donors // 2), dtype=np.int32), cells_per_donor)
    lib = rng.uniform(0.8, 1.3, size=N)
    Y = rng.poisson(12.0 * lib[None, :], size=(G, N)).astype(np.float64)
    # Gene 0: true bimodal shift in arm 1
    arm1 = arm == 1
    Y[0, arm1] = rng.poisson(np.where(rng.random(int(np.sum(arm1))) < 0.5, 2.0, 45.0) * lib[arm1])
    # thinned_bimodality expects integer (cells x genes) counts; returns p_perm, q_bh, q_by, p_welch
    res = thinning.thinned_bimodality(
        Y.T.astype(np.int64), arm=arm, library_size=lib, donor=donor,
        seed=42, repeats=2, draws=200_000, h_stop=20, n_threads=4,
    )
    p = np.asarray(res["p_perm"], dtype=np.float64)
    print(f"  Bimodal gene 0 p_perm={p[0]:.3e}, null median p_perm={float(np.median(p[1:])):.3f}")
    assert np.isfinite(p[0]) and p[0] < 0.05


def section_5_spatial_ael() -> None:
    print("\n=== 5. Skewed-Donor Spatial Adjusted Empirical Likelihood (AEL) ===")
    rng = np.random.default_rng(1105)
    G, D = 100, 32
    # Zero-mean strongly right-skewed donor shocks (Exp(1) - 1)
    effects = rng.exponential(1.0, size=(G, D)) - 1.0
    effects[:5] += 2.2  # 5 true positive spatial gradients
    active_mask = np.ones(D, dtype=bool)
    res = spatial_reml.donor_el_test(effects, active_mask=active_mask, inference="ael", adjust="BY")
    q = np.asarray(res["q_by"], dtype=np.float64)
    print(f"  Spatial AEL (D={D} skewed donors): TP={int(np.sum(q[:5] <= 0.05))}/5, null BY FP={int(np.sum(q[5:] <= 0.05))}/95")
    assert int(np.sum(q[:5] <= 0.05)) == 5 and int(np.sum(q[5:] <= 0.05)) == 0


def section_6_joint_mnar_multiomic() -> None:
    print("\n=== 6. Crossed Donor x Plex MNAR Multi-Omic Joint Likelihood ===")
    rng = np.random.default_rng(1106)
    N = 24
    donor = np.repeat(np.arange(12, dtype=np.int32), 2)
    plex = np.tile(np.arange(4, dtype=np.int32), 6)
    arm = np.tile(np.array([0, 1], dtype=np.int32), 12)
    X = np.column_stack([np.ones(N), arm.astype(float)])
    c = np.array([0.0, 1.0])
    G = 8
    rna = 5.0 + 1.0 * arm[None, :] + rng.normal(0.0, 0.5, size=(G, N))
    prot_full = 2.0 + 1.0 * arm[None, :] + 0.6 * (rna - 5.0) + rng.normal(0.0, 0.35, size=(G, N))
    prot_full[0, arm == 1] += 2.0  # discordant protein-level shift
    a0, b0 = -2.0, 1.0
    obs = rng.uniform(size=(G, N)) < (1.0 / (1.0 + np.exp(-(a0 + b0 * prot_full))))
    prot = np.where(obs, prot_full, np.nan)
    tissue = np.array(["T"] * N)
    # dpc rows are [a0, b0, p_max] with shape (3, 1) or (3, N); dpc_cov is [var_a, cov_ab, var_b]
    dpc0 = np.array([[a0], [b0], [1.0]], dtype=np.float64)
    res = joint_multiomic.run_joint_rna_prot(
        rna, prot, X=X, contrast=c, donor=donor, plex=plex,
        sample_ids=(np.arange(N), np.arange(N)), tissue=(tissue, tissue), condition=(arm, arm),
        missing="dpc", dpc=dpc0, kappa=1.0, kappa_se=0.08,
        dpc_cov=np.array([0.04, 0.0, 0.03]), cal_df=30.0,
    )
    print(f"  Discordant feature 0: status={int(res['status'][0])}, estimate={float(res['estimate'][0]):.3f}, p={float(res['p'][0]):.3e}, df_raw={float(res['df_raw'][0]):.2f}")
    assert int(res["status"][0]) == 0 and np.isfinite(res["estimate"][0]) and float(res["p"][0]) < 0.05


def section_7_receipt_and_lean4_inventory() -> None:
    print("\n=== 7. Standalone Vanilla Base-R Receipt Replay & 14 Lean 4 Theorem Modules ===")
    rng = np.random.default_rng(1107)
    N = 16
    arm = np.array([0] * 8 + [1] * 8, dtype=np.float64)
    X = np.column_stack([np.ones(N), arm])
    Y = rng.poisson(60.0, size=(30, N)).astype(np.float64)
    Y[0, arm == 1] = rng.poisson(220.0, size=8).astype(np.float64)
    r_bulk = qm.run_de(Y, X, contrast=np.array([0.0, 1.0]), n_threads=4, check_latent_clusters=False)
    rec = qm.generate_bulk_feature_receipt(r_bulk, feature=0, counts=Y)
    ver = qm.verify_receipt_replay(rec, verify_r=False)
    assert ver["verified"] is True, ver.get("failures")
    print(f"  Bulk Base-R receipt (gene 0): scope={rec.verification_scope}, verified={ver['verified']}, p_exact_diff={ver['p_exact_diff']}")

    formal_root = pathlib.Path(__file__).resolve().parent.parent / "formal"
    theorems = sorted((formal_root / "QuickMAFFS").glob("Theorem*.lean"))
    theorem_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in theorems)
    root_loc = len((formal_root / "QuickMAFFS.lean").read_text(encoding="utf-8").splitlines())
    print(f"  Found {len(theorems)} Lean 4 theorem modules ({theorem_loc + root_loc:,} total LOC: {theorem_loc:,} theorem + {root_loc:,} root) in formal/")
    assert len(theorems) == 14


if __name__ == "__main__":
    section_1_bulk_tier_and_geometric()
    section_2_glmm_eb()
    section_3_coupled_sensitivity()
    section_4_thinning_besag_clifford()
    section_5_spatial_ael()
    section_6_joint_mnar_multiomic()
    section_7_receipt_and_lean4_inventory()
    print("\nALL 7 v1.1.0 VIGNETTE SECTIONS PASSED (ZERO SCIPY).")
