"""Unit tests for quickmaffs.multicontrast (run_multicontrast_cr2, spline_basis, f_sf, detect_latent_clusters)."""
from __future__ import annotations

import csv
import gzip
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from quickmaffs.huber_nb import fit_huber_nb_glm
from quickmaffs.multicontrast import (
    detect_latent_clusters,
    f_sf,
    run_multicontrast_cr2,
    spline_basis,
)
from quickmaffs.pipeline import run_de


def _sim_nb(rng: np.random.Generator, mu: np.ndarray, phi: float | np.ndarray) -> np.ndarray:
    ph = np.broadcast_to(np.asarray(phi, dtype=np.float64), mu.shape)
    lam = np.where(ph > 0.0, rng.gamma(1.0 / np.maximum(ph, 1e-12), np.maximum(ph, 1e-12) * mu), mu)
    return rng.poisson(lam).astype(np.float64)


def test_f_sf_parity_against_scipy_extreme_grid():
    """Pure-NumPy f_sf matches scipy.stats.f.sf to < 1e-11 across extreme (df1, df2, x) grid."""
    stats = pytest.importorskip("scipy.stats")

    d1_grid = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 50.0, 500.0, 5000.0]
    d2_grid = [0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 500.0, 1e4]
    x_grid = [0.0, 1e-8, 1e-4, 0.05, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1e4]

    max_abs = 0.0
    max_rel = 0.0
    for d1 in d1_grid:
        for d2 in d2_grid:
            x_arr = np.array(x_grid, dtype=np.float64)
            got = np.asarray(f_sf(x_arr, d1, d2), dtype=np.float64)
            ref = stats.f.sf(x_arr, d1, d2)
            ae = float(np.max(np.abs(got - ref)))
            max_abs = max(max_abs, ae)
            mask = ref > 1e-12
            if np.any(mask):
                re = float(np.max(np.abs(got[mask] - ref[mask]) / ref[mask]))
                max_rel = max(max_rel, re)

    assert max_abs < 1e-11, f"f_sf max abs error {max_abs:.3e} >= 1e-11"
    assert max_rel < 1e-11, f"f_sf max rel error {max_rel:.3e} >= 1e-11"

    # Special edge values
    assert f_sf(0.0, 3.0, 10.0) == 1.0
    assert f_sf(-1.0, 3.0, 10.0) == 1.0
    assert f_sf(np.inf, 3.0, 10.0) == 0.0
    assert np.isnan(f_sf(np.nan, 3.0, 10.0))
    assert np.isnan(f_sf(2.0, 0.0, 10.0))
    assert abs(float(f_sf(2.0, 5.0, np.inf)) - float(stats.chi2.sf(10.0, 5.0))) < 1e-12


def test_zero_scipy_subprocess():
    """Importing and running multicontrast functions requires ZERO SciPy."""
    import quickmaffs as _qm
    repo_root = str(Path(_qm.__file__).resolve().parents[1])
    code = f"""
import sys
sys.path.insert(0, {repo_root!r})
sys.modules["scipy"] = None
sys.modules["scipy.special"] = None
sys.modules["scipy.stats"] = None
sys.modules["scipy.linalg"] = None
import numpy as np
from quickmaffs.multicontrast import f_sf, spline_basis, run_multicontrast_cr2, detect_latent_clusters

rng = np.random.default_rng(11)
N = 20
t = np.repeat(np.arange(5, dtype=float), 4)
B = spline_basis(t, df=3)
X = np.column_stack([np.ones(N), B])
C = np.hstack([np.zeros((3, 1)), np.eye(3)])
Y = rng.poisson(30.0, size=(30, N)).astype(float)
res = run_multicontrast_cr2(Y, X, C, log_offset=np.zeros(N), backend="auto")
assert res["F_stat"].shape == (30,)
assert res["contrast_p_raw"].shape == (30, 3)
assert np.all(np.isfinite(res["p_omnibus"]))
p = f_sf(np.array([0.5, 2.0, 10.0]), 3.0, 15.0)
assert np.all((p >= 0.0) & (p <= 1.0))
diag = detect_latent_clusters(Y, X)
assert isinstance(diag["warning"], bool)
print("ZERO_SCIPY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-SciPy subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ZERO_SCIPY_OK" in proc.stdout


def test_q1_exact_identity_hc2_and_cr2():
    """q = 1 contrast matches fit_huber_nb_glm (F == t^2, df2 == df_eff, p_omnibus == p_raw)."""
    rng = np.random.default_rng(101)
    G, N = 80, 16
    arm = np.array([0] * 8 + [1] * 8, dtype=np.float64)
    X = np.column_stack([np.ones(N), arm])
    base = rng.lognormal(3.6, 0.6, size=(G, 1))
    mu = np.repeat(base, N, axis=1)
    mu[:15, 8:] *= 2.5
    Y = _sim_nb(rng, mu, 0.15)
    off = np.zeros(N)
    c = np.array([0.0, 1.0])
    cl_ids = np.repeat(np.arange(8), 2)

    # Exact machine-precision parity at c_huber = inf (no iterative phi_raw damping discrepancy)
    for clusters in (None, cl_ids):
        ref = fit_huber_nb_glm(
            Y, X, off, c, groups=arm.astype(int), clusters=clusters,
            c_huber=np.inf, eb_small_n_threshold=0.0, backend="python", return_fitted=True,
        )
        mc = run_multicontrast_cr2(
            Y, X, c, log_offset=off, groups=arm.astype(int), clusters=clusters,
            c_huber=np.inf, eb_small_n_threshold=0.0, fit=ref,
        )
        assert np.array_equal(mc["testable"], ref["testable"])
        tm = ref["testable"]
        assert np.allclose(mc["F_stat"][tm], ref["t_stat"][tm] ** 2, rtol=1e-10, atol=1e-10)
        assert np.allclose(mc["df2"][tm], ref["df_eff"][tm], rtol=1e-7, atol=1e-7)
        assert np.allclose(mc["p_omnibus"][tm], ref["p_raw"][tm], rtol=1e-9, atol=1e-10)
        assert np.allclose(mc["contrast_lfc_log2"][tm, 0], ref["lfc_log2"][tm], rtol=1e-12, atol=1e-12)
        assert np.allclose(mc["contrast_se_log2"][tm, 0], ref["se_log2"][tm], rtol=1e-12, atol=1e-12)
        assert np.allclose(mc["contrast_t_stat"][tm, 0], ref["t_stat"][tm], rtol=1e-11, atol=1e-11)

    # Default Huber (c_huber = 1.8) with EB moderation enabled: tight parity + exact internal identity
    for clusters in (None, cl_ids):
        ref = fit_huber_nb_glm(
            Y, X, off, c, groups=arm.astype(int), clusters=clusters,
            c_huber=1.8, eb_small_n_threshold=30.0, backend="python", return_fitted=True,
        )
        mc = run_multicontrast_cr2(
            Y, X, c, log_offset=off, groups=arm.astype(int), clusters=clusters,
            c_huber=1.8, eb_small_n_threshold=30.0, fit=ref,
        )
        tm = ref["testable"] & mc["testable"]
        assert np.array_equal(mc["testable"], ref["testable"])
        # Internal q=1 identity: F == t^2 and p_omnibus == p_raw to machine precision
        assert np.allclose(mc["F_stat"][tm], mc["contrast_t_stat"][tm, 0] ** 2, rtol=1e-12, atol=1e-12)
        assert np.allclose(mc["df2"][tm], mc["contrast_df_eff"][tm, 0], rtol=1e-12, atol=1e-12)
        assert np.allclose(mc["p_omnibus"][tm], mc["contrast_p_raw"][tm, 0], rtol=1e-12, atol=1e-12)
        # Tight parity with fit_huber_nb_glm (median < 1e-4, max < 1e-2)
        assert float(np.median(np.abs(mc["p_omnibus"][tm] - ref["p_raw"][tm]))) < 1e-4
        assert float(np.max(np.abs(mc["p_omnibus"][tm] - ref["p_raw"][tm]))) < 1e-2
        assert np.allclose(mc["contrast_lfc_log2"][tm, 0], ref["lfc_log2"][tm], rtol=1e-12, atol=1e-12)


def test_row_space_invariance_hc2_and_cr2():
    """Multiplying C by any invertible q x q matrix M leaves F_stat, df1, df2, p_omnibus invariant."""
    rng = np.random.default_rng(202)
    G, N = 70, 24
    t = np.repeat(np.arange(4, dtype=np.float64), 6)
    X = np.column_stack([np.ones(N), spline_basis(t, df=3)])
    C = np.hstack([np.zeros((3, 1)), np.eye(3)])
    M = np.array(
        [
            [2.4, -1.7, 0.6],
            [0.5, 3.2, -1.1],
            [-1.3, 0.8, 2.1],
        ],
        dtype=np.float64,
    )
    assert abs(np.linalg.det(M)) > 1.0

    mu = np.repeat(rng.lognormal(3.8, 0.5, size=(G, 1)), N, axis=1)
    mu[:15, t == 2] *= 2.2
    Y = _sim_nb(rng, mu, 0.15)
    off = np.zeros(N)
    cl = np.tile(np.arange(6), 4)

    for clusters in (None, cl):
        for eb_mode in ("upward_safe", "two_sided"):
            r1 = run_multicontrast_cr2(Y, X, C, log_offset=off, clusters=clusters, eb_mode=eb_mode)
            r2 = run_multicontrast_cr2(
                Y, X, M @ C, log_offset=off, clusters=clusters, eb_mode=eb_mode, fit=r1["fit"]
            )
            assert r1["q_eff"] == r2["q_eff"] == 3
            assert np.array_equal(r1["testable"], r2["testable"])
            assert np.allclose(r1["F_stat"], r2["F_stat"], rtol=1e-11, atol=1e-11)
            assert np.allclose(r1["df1"], r2["df1"], rtol=1e-12, atol=1e-12)
            assert np.allclose(r1["df2"], r2["df2"], rtol=1e-11, atol=1e-11)
            assert np.allclose(r1["eta_htz"], r2["eta_htz"], rtol=1e-11, atol=1e-11)
            assert np.allclose(r1["p_omnibus"], r2["p_omnibus"], rtol=1e-11, atol=1e-12)


def test_rank_deficient_and_unreplicated_contrasts():
    """Duplicate/linearly-dependent contrast rows reduce cleanly to q_eff; P <= q safely neutralizes omnibus."""
    rng = np.random.default_rng(303)
    G, N = 50, 20
    arm = np.repeat(np.arange(4), 5)
    X = np.column_stack([np.ones(N)] + [(arm == k).astype(float) for k in range(1, 4)])
    mu = np.repeat(rng.lognormal(3.5, 0.5, size=(G, 1)), N, axis=1)
    mu[:10, arm == 2] *= 2.5
    Y = _sim_nb(rng, mu, 0.12)
    off = np.zeros(N)

    # Full-rank 2-row contrast vs 5-row rank-2 contrast (linear combos + duplicate + zero row)
    C_base = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    C_dup = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 2.0, -3.0, 0.0],  # linear combination
            [0.0, 1.0, 0.0, 0.0],   # exact duplicate
            [0.0, 0.0, 0.0, 0.0],   # zero row
        ]
    )
    r_base = run_multicontrast_cr2(Y, X, C_base, log_offset=off)
    r_dup = run_multicontrast_cr2(Y, X, C_dup, log_offset=off, fit=r_base["fit"])

    assert r_base["q_eff"] == 2
    assert r_dup["q_eff"] == 2
    assert np.allclose(r_base["F_stat"], r_dup["F_stat"], rtol=1e-11, atol=1e-11)
    assert np.allclose(r_base["df2"], r_dup["df2"], rtol=1e-11, atol=1e-11)
    assert np.allclose(r_base["p_omnibus"], r_dup["p_omnibus"], rtol=1e-11, atol=1e-12)
    assert r_dup["contrast_p_raw"].shape == (G, 5)
    # Zero row is neutralized cleanly
    assert np.all(r_dup["contrast_p_raw"][:, 4] == 1.0)
    assert not np.any(r_dup["contrast_testable"][:, 4])

    # Unreplicated cluster omnibus: P = 3 clusters with q = 3 contrasts -> P - 1 = 2 < q = 3!
    # Omnibus must safely neutralize (no singular inversion crash), while 1-D per-contrast tests still run.
    cl_3 = np.tile(np.array([0, 0, 1, 1, 2]), 4)
    C_3 = np.hstack([np.zeros((3, 1)), np.eye(3)])
    r_unrep = run_multicontrast_cr2(Y, X, C_3, log_offset=off, clusters=cl_3)
    assert not np.any(r_unrep["testable"])
    assert np.all(r_unrep["F_stat"] == 0.0)
    assert np.all(r_unrep["p_omnibus"] == 1.0)
    assert np.mean(r_unrep["contrast_testable"]) > 0.90


def test_transient_u_shaped_trajectory_lost_to_linear_de():
    """5-point time-series peaking at t=2 and returning to baseline by t=4:
    linear run_de gets ~0% TPR, while spline_basis + run_multicontrast_cr2 recovers >85% TPR at <=5% FDR."""
    rng = np.random.default_rng(404)
    G = 400
    n_de = 60
    t_levels = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    n_rep = 6
    t = np.repeat(t_levels, n_rep)
    N = t.size

    # Symmetric inverted-U wave: [0, +0.9, +1.5, +0.9, 0] in log-mean -> exact OLS slope on t is ZERO!
    wave = np.array([0.0, 0.9, 1.5, 0.9, 0.0])
    wave_per_sample = np.repeat(wave, n_rep)
    assert abs(float(np.corrcoef(t, wave_per_sample)[0, 1])) < 1e-12

    base_mu = rng.lognormal(4.0, 0.5, size=(G, 1))
    mu = np.repeat(base_mu, N, axis=1)
    # Alternate peak (+wave) and dip (-wave) for the 60 true transient genes
    signs = np.where(np.arange(n_de) % 2 == 0, 1.0, -1.0)[:, None]
    mu[:n_de] *= np.exp(signs * wave_per_sample[None, :])
    Y = _sim_nb(rng, mu, 0.12)

    # 1. Linear DE misses the symmetric transient wave completely
    X_lin = np.column_stack([np.ones(N), t - np.mean(t)])
    res_lin = run_de(Y, X_lin, np.array([0.0, 1.0]), log_offset=np.zeros(N))
    lin_calls = res_lin["q_comp"] < 0.05
    lin_tpr = float(np.mean(lin_calls[:n_de]))
    assert lin_tpr < 0.05, f"Expected linear DE to miss symmetric transient wave, got TPR={lin_tpr:.3f}"

    # 2. Multi-contrast B-spline omnibus CR2 recovers >85% TPR with <=5% FDR
    B = spline_basis(t, df=3, degree=3)
    assert B.shape == (N, 3)
    X_sp = np.column_stack([np.ones(N), B])
    C_sp = np.hstack([np.zeros((3, 1)), np.eye(3)])
    res_sp = run_multicontrast_cr2(Y, X_sp, C_sp, log_offset=np.zeros(N))

    sp_calls = res_sp["q_omnibus"] < 0.05
    sp_tpr = float(np.mean(sp_calls[:n_de]))
    n_tp = int(np.sum(sp_calls[:n_de]))
    n_fp = int(np.sum(sp_calls[n_de:]))
    sp_fdr = n_fp / max(n_tp + n_fp, 1)
    assert sp_tpr > 0.85, f"Expected spline omnibus TPR > 0.85, got {sp_tpr:.3f}"
    assert sp_fdr <= 0.05, f"Expected spline omnibus FDR <= 0.05, got {sp_fdr:.3f} (TP={n_tp}, FP={n_fp})"


def test_clustered_cr2_htz_null_and_signal():
    """Clustered CR2 HTZ (q=2 and q=3) maintains calibrated null Type-I <= 0.055 and 0 BH FPs,
    while detecting genuine multi-arm cluster signals."""
    rng = np.random.default_rng(505)
    G = 350

    for q in (2, 3):
        K = q + 1
        P = 12  # 12 independent donors, each measured across all K conditions
        N = P * K
        donor = np.repeat(np.arange(P), K)
        cond = np.tile(np.arange(K), P)
        X = np.column_stack([np.ones(N)] + [(cond == k).astype(float) for k in range(1, K)])
        C = np.hstack([np.zeros((q, 1)), np.eye(q)])

        # Strong donor random effects (sigma_donor = 0.6) -> unclustered tests would explode!
        base = rng.lognormal(3.8, 0.5, size=(G, 1))
        donor_eff = rng.normal(0.0, 0.6, size=(G, P))
        mu_null = base * np.exp(donor_eff[:, donor])
        Y_null = _sim_nb(rng, mu_null, 0.12)

        res_null = run_multicontrast_cr2(Y_null, X, C, log_offset=np.zeros(N), clusters=donor)
        tm = res_null["testable"]
        assert np.mean(tm) > 0.95
        type1 = float(np.mean(res_null["p_omnibus"][tm] <= 0.05))
        n_fp = int(np.sum(res_null["q_omnibus"][tm] < 0.05))
        assert type1 <= 0.055, f"Clustered HTZ null q={q} inflated Type-I={type1:.4f}"
        assert n_fp <= 1, f"Clustered HTZ null q={q} had {n_fp} BH FPs"

    # Signal recovery with q = 3 and 12 correlated donors
    q, K, P = 3, 4, 12
    N = P * K
    donor = np.repeat(np.arange(P), K)
    cond = np.tile(np.arange(K), P)
    X = np.column_stack([np.ones(N)] + [(cond == k).astype(float) for k in range(1, K)])
    C = np.hstack([np.zeros((q, 1)), np.eye(q)])
    n_sig = 50
    base = rng.lognormal(4.0, 0.5, size=(G, 1))
    donor_eff = rng.normal(0.0, 0.6, size=(G, P))
    mu_sig = base * np.exp(donor_eff[:, donor])
    mu_sig[:25, cond == 2] *= 2.5
    mu_sig[25:n_sig, cond == 3] *= 0.4
    Y_sig = _sim_nb(rng, mu_sig, 0.10)

    res_sig = run_multicontrast_cr2(Y_sig, X, C, log_offset=np.zeros(N), clusters=donor)
    calls = res_sig["q_omnibus"] < 0.05
    tpr = float(np.mean(calls[:n_sig]))
    n_tp = int(np.sum(calls[:n_sig]))
    n_fp = int(np.sum(calls[n_sig:]))
    fdr = n_fp / max(n_tp + n_fp, 1)
    assert tpr > 0.80, f"Expected clustered HTZ TPR > 0.80, got {tpr:.3f}"
    assert fdr <= 0.08, f"Expected clustered HTZ FDR <= 0.08, got {fdr:.3f}"


def test_poisson_loewner_floor_allow_underdispersion():
    """allow_underdispersion=False enforces full V_poisson Loewner floor on sub-Poisson counts."""
    rng = np.random.default_rng(606)
    G, N = 80, 24
    arm = np.repeat(np.arange(3), 8)
    X = np.column_stack([np.ones(N), (arm == 1).astype(float), (arm == 2).astype(float)])
    C = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    # Artificially underdispersed counts (variance << mean)
    means = np.full((G, N), 50.0, dtype=np.float64)
    means[:20, arm == 1] = 56.0
    Y_sub = np.round(means + rng.normal(0.0, 1.2, size=(G, N))).clip(1.0)

    r_std = run_multicontrast_cr2(
        Y_sub, X, C, log_offset=np.zeros(N), allow_underdispersion=False, eb_small_n_threshold=0.0
    )
    r_sub = run_multicontrast_cr2(
        Y_sub, X, C, log_offset=np.zeros(N), allow_underdispersion=True, eb_small_n_threshold=0.0, fit=r_std["fit"]
    )
    # Full Poisson floor yields strictly larger variance -> smaller or equal F_stat
    assert np.all(r_std["F_stat"] <= r_sub["F_stat"] + 1e-10)
    assert float(np.median(r_sub["F_stat"][:20])) > 2.0 * float(np.median(r_std["F_stat"][:20]))


def test_detect_latent_clusters_synthetic_null_and_blocks():
    """detect_latent_clusters is silent on independent nulls (3v3, 9v9, 40v40, residuals)
    and reliably flags hidden 3-lab blocks and paired donors."""
    rng = np.random.default_rng(707)

    # 1. Independent NB nulls across small, medium, and large N -> warning == False
    for n_arm in (3, 9, 40):
        N = 2 * n_arm
        X = np.column_stack([np.ones(N), np.array([0] * n_arm + [1] * n_arm, dtype=float)])
        mu = np.repeat(rng.lognormal(3.6, 0.9, size=(1500, 1)), N, axis=1)
        Y = _sim_nb(rng, mu, 0.15)
        diag = detect_latent_clusters(Y, X)
        assert diag["warning"] is False, f"False latent-cluster warning on indep {n_arm}v{n_arm}: {diag['message']}"
        assert diag["n_eff_ratio"] > 0.85

    # 2. Independent pre-computed Gaussian residuals -> warning == False
    N_res = 20
    X_res = np.column_stack([np.ones(N_res), np.array([0] * 10 + [1] * 10, dtype=float)])
    E_null = rng.standard_normal((1000, N_res))
    diag_res = detect_latent_clusters(E_null, X_res)
    assert diag_res["warning"] is False

    # 3. Synthetic 3-lab correlated 9v9 -> warning == True and recovers the 3 labs
    N_lab = 18
    X_lab = np.column_stack([np.ones(N_lab), np.array([0] * 9 + [1] * 9, dtype=float)])
    lab_idx = np.tile(np.repeat([0, 1, 2], 3), 2)
    base = rng.lognormal(3.6, 0.9, size=(1500, 1))
    lab_eff = rng.normal(0.0, 0.55, size=(1500, 3))
    Y_lab = _sim_nb(rng, base * np.exp(lab_eff[:, lab_idx]), 0.15)
    diag_lab = detect_latent_clusters(Y_lab, X_lab)
    assert diag_lab["warning"] is True
    assert diag_lab["n_suspected_blocks"] == 3
    assert diag_lab["max_excess_corr"] > 0.35
    assert "clusters=" in diag_lab["message"]
    expected_blocks = {
        (0, 1, 2, 9, 10, 11),
        (3, 4, 5, 12, 13, 14),
        (6, 7, 8, 15, 16, 17),
    }
    found_blocks = {tuple(c) for c in diag_lab["suspected_clusters"]}
    assert found_blocks == expected_blocks

    # 4. Synthetic paired donors (10 donors x 2 arms) -> warning == True and recovers all 10 donor pairs
    n_don = 10
    N_pair = 2 * n_don
    X_pair = np.column_stack([np.ones(N_pair), np.array([0] * n_don + [1] * n_don, dtype=float)])
    don_idx = np.tile(np.arange(n_don), 2)
    don_eff = rng.normal(0.0, 0.7, size=(1500, n_don))
    Y_pair = _sim_nb(rng, base * np.exp(don_eff[:, don_idx]), 0.12)
    diag_pair = detect_latent_clusters(Y_pair, X_pair)
    assert diag_pair["warning"] is True
    assert diag_pair["n_suspected_blocks"] == n_don
    found_pairs = {tuple(c) for c in diag_pair["suspected_clusters"]}
    assert found_pairs == {(d, d + n_don) for d in range(n_don)}


def test_detect_latent_clusters_real_cptac6_and_seqc_if_staged():
    """Verify detect_latent_clusters on real CPTAC6 9v9 (warns & catches 3 labs)
    and real SEQC-A 40v40 (silent) when staged datasets are present."""
    data_root = os.environ.get("QUICKMAFFS_DATA_ROOT", "").strip()
    if not data_root:
        pytest.skip("Optional external CPTAC6/SEQC staging directory not configured via QUICKMAFFS_DATA_ROOT.")
    cptac_path = Path(data_root) / "proteomics_benchmarks" / "cptac6" / "proteinGroups.txt"
    seqc_path = Path(data_root) / "seqc_ercc" / "GSE47774_SEQC_ILM_BGI.txt.gz"

    if cptac_path.is_file():
        with open(cptac_path, "r", encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            hdr = next(reader)
            cols_ab = [hdr.index(f"MS/MS Count 6A_{i}") for i in range(1, 10)] + [
                hdr.index(f"MS/MS Count 6B_{i}") for i in range(1, 10)
            ]
            rev_idx = hdr.index("Reverse")
            cont_idx = hdr.index("Potential contaminant") if "Potential contaminant" in hdr else hdr.index("Contaminant")
            rows = [
                [float(row[c]) for c in cols_ab]
                for row in reader
                if row[rev_idx] != "+" and row[cont_idx] != "+"
            ]
        Y_ab = np.asarray(rows, dtype=np.float64)
        X_ab = np.column_stack([np.ones(18), np.array([0] * 9 + [1] * 9, dtype=float)])
        diag_cptac = detect_latent_clusters(Y_ab, X_ab)
        assert diag_cptac["warning"] is True
        assert diag_cptac["n_suspected_blocks"] >= 3
        assert diag_cptac["max_excess_corr"] > 0.35

    if seqc_path.is_file():
        with gzip.open(seqc_path, "rt", encoding="utf-8") as fh:
            hdr = fh.readline().strip().split("\t")
            a_cols = [i for i, h in enumerate(hdr) if "_A_" in h][:80]
            rows = []
            for line in fh:
                parts = line.strip().split("\t")
                vals = [float(parts[i]) for i in a_cols]
                if sum(v > 0.0 for v in vals) >= 10:
                    rows.append(vals)
        Y_seqc = np.asarray(rows, dtype=np.float64)
        X_seqc = np.column_stack([np.ones(80), np.array([0] * 40 + [1] * 40, dtype=float)])
        diag_seqc = detect_latent_clusters(Y_seqc, X_seqc)
        assert diag_seqc["warning"] is False, f"Unexpected warning on SEQC-A 40v40: {diag_seqc['message']}"


def test_astra_qa_regressions():
    """Regression suite for all 6 independent Codex Astra QA edge-case counterexamples."""
    stats = pytest.importorskip("scipy.stats")

    rng = np.random.default_rng(909)

    # 1. Subspace-deficient cluster replication: 6-arm design where arms 4 & 5 share only 2 donors
    arms_l, donors_l = [], []
    d_id = 0
    for a in range(4):
        for _ in range(4):
            arms_l.append(a)
            donors_l.append(d_id)
            d_id += 1
    for d_sub in range(2):
        arms_l.append(4)
        donors_l.append(d_id + d_sub)
        arms_l.append(5)
        donors_l.append(d_id + d_sub)
    arms_a = np.asarray(arms_l, dtype=np.int64)
    donors_a = np.asarray(donors_l, dtype=np.int64)
    X6 = np.column_stack([(arms_a == a).astype(float) for a in range(6)])
    Y6 = rng.poisson(25.0, size=(5, arms_a.size)).astype(float)
    r6 = run_multicontrast_cr2(
        Y6, X6, np.eye(6), log_offset=np.zeros(arms_a.size),
        clusters=donors_a, c_huber=np.inf, eb_small_n_threshold=0.0,
    )
    assert not np.any(r6["testable"]), "Subspace-deficient 6-arm 2-donor omnibus must not be testable"

    # 2. q = 1 parity on separated gene (one all-zero arm)
    N2 = 16
    arm2 = np.array([0] * 8 + [1] * 8, dtype=float)
    X2 = np.column_stack([np.ones(N2), arm2])
    Y2 = rng.poisson(30.0, size=(30, N2)).astype(float)
    Y2[0, :8] = 0.0
    Y2[0, 8:] = 40.0
    ref2 = fit_huber_nb_glm(Y2, X2, np.zeros(N2), np.array([0.0, 1.0]), backend="python", return_fitted=True)
    mc2 = run_multicontrast_cr2(Y2, X2, np.array([0.0, 1.0]), log_offset=np.zeros(N2), fit=ref2)
    assert mc2["testable"][0] and ref2["testable"][0]
    assert np.isclose(mc2["F_stat"][0], ref2["t_stat"][0] ** 2, rtol=1e-4)
    assert np.isclose(mc2["df2"][0], ref2["df_eff"][0], rtol=1e-4)
    assert np.isclose(mc2["p_omnibus"][0], ref2["p_raw"][0], rtol=1e-3, atol=1e-12)
    assert np.isclose(mc2["contrast_t_stat"][0, 0] ** 2, mc2["F_stat"][0], rtol=1e-12)

    # 3. Tiny-scale contrast invariance (1e-16 and 1e-12 scaling)
    c0 = np.array([0.0, 1.0])
    r_base = run_multicontrast_cr2(Y2[1:], X2, c0, log_offset=np.zeros(N2))
    for scale in (1e-16, 1e-12, 1e12):
        r_sc = run_multicontrast_cr2(Y2[1:], X2, scale * c0, log_offset=np.zeros(N2), fit=r_base["fit"])
        assert r_sc["q_eff"] == 1
        assert np.allclose(r_sc["F_stat"], r_base["F_stat"], rtol=1e-12, atol=1e-12)
        assert np.allclose(r_sc["contrast_t_stat"], r_base["contrast_t_stat"], rtol=1e-12, atol=1e-12)
        assert np.allclose(r_sc["p_omnibus"], r_base["p_omnibus"], rtol=1e-12, atol=1e-12)

    # 4. Poisson Loewner covariance floor under extreme dynamic range mu = (10, 20, 1e16)
    arm4 = np.repeat([0, 1, 2], 8)
    X4 = np.column_stack([np.ones(24), (arm4 == 1).astype(float), (arm4 == 2).astype(float)])
    C4 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    Y4 = np.tile(np.where(arm4 == 0, 10.0, np.where(arm4 == 1, 20.0, 1e16)), (4, 1))
    beta4 = np.tile(np.array([np.log(10.0), np.log(2.0), np.log(1e15)]), (4, 1))
    fit4 = {"beta": beta4, "phi_group": np.full((4, 1), 1e-4), "sample_weights": np.ones(24)}
    r4 = run_multicontrast_cr2(
        Y4, X4, C4, log_offset=np.zeros(24),
        allow_underdispersion=False, eb_small_n_threshold=0.0, fit=fit4,
    )
    # Exact analytical V_poisson for 8 samples/arm at mu=(10, 20, 1e16):
    V_pois_exact = np.array([[1.0 / 80.0 + 1.0 / 160.0, 1.0 / 80.0], [1.0 / 80.0, 1.0 / 80.0 + 1.0 / (8.0 * 1e16)]])
    theta4 = C4 @ beta4[0]
    T2_max_allowed = float(theta4 @ np.linalg.solve(V_pois_exact, theta4))
    # Since V_final >= V_poisson in Loewner order, T2_actual <= T2_max_allowed -> F_stat <= (df2/(eta*q)) * T2_max_allowed
    F_max_allowed = (r4["df2"][0] / (r4["eta_htz"][0] * 2.0)) * T2_max_allowed
    assert r4["testable"].all()
    assert r4["F_stat"][0] <= F_max_allowed * (1.0 + 1e-8)

    # 5. Extreme F survival accuracy: reciprocal symmetry at huge df and extreme tail without ValueError
    assert abs(float(f_sf(1.0, 1e10, 1e10)) - 0.5) < 1e-13
    p_tail = float(f_sf(1e20, 20.0, 20.0))
    ref_tail = float(stats.f.sf(1e20, 20.0, 20.0))
    assert np.isfinite(p_tail) and p_tail >= 0.0
    assert abs(p_tail - ref_tail) <= 1e-12 * max(ref_tail, 1.0)

    # 6. Heteroskedastic independent-sample null calibration (one sample 8x SD across 25 seeds)
    X12 = np.column_stack([np.ones(12), np.array([0] * 6 + [1] * 6, dtype=float)])
    n_warn = 0
    for s in range(25):
        Z = np.random.default_rng(1000 + s).standard_normal((2000, 12))
        Z[:, 0] *= 8.0
        if detect_latent_clusters(Z, X12)["warning"]:
            n_warn += 1
    assert n_warn == 0, f"Heteroskedastic 8x-SD independent null warned {n_warn}/25 times"

