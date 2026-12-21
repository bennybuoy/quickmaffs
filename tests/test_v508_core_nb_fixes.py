"""Hostile regression tests for v5.0.8 core NB/CR2/FDR fixes (C-03, C-04, C-05, C-10b).

All tests are strictly zero-SciPy and verify exact mathematical invariants, adversarial
calibration, runtime bounds, and cross-backend parity.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from quickmaffs.huber_nb import (
    _infer_discrete_contrast_groups,
    _warn_continuous_heteroskedasticity,
    estimate_sample_quality_weights,
    fit_huber_nb_glm,
)
from quickmaffs.inference import bh_adjust
from quickmaffs.multicontrast import matrix_eb_cr2, run_multicontrast_cr2
from quickmaffs.native_backend import fit_huber_nb_glm_native, native_available
from quickmaffs.pipeline import run_de


def _sim_nb(rng: np.random.Generator, mu: np.ndarray, phi: np.ndarray | float) -> np.ndarray:
    phi_arr = np.asarray(phi, dtype=np.float64)
    lam = rng.gamma(1.0 / phi_arr, phi_arr * mu)
    return rng.poisson(lam).astype(np.float64)


# ---------------------------------------------------------------------------
# C-10b: Consistent NaN / Inf validation on design X and contrast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_c10b_nonfinite_X_and_contrast_raise_valueerror(bad_val: float) -> None:
    Y = np.full((4, 6), 15.0, dtype=np.float64)
    off = np.zeros(6, dtype=np.float64)
    X_ok = np.column_stack([np.ones(6), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    c_ok = np.array([0.0, 1.0], dtype=np.float64)

    X_bad = X_ok.copy()
    X_bad[2, 1] = bad_val
    c_bad = np.array([0.0, bad_val], dtype=np.float64)

    backends = ("python", "auto") + (("native",) if native_available() else ())
    for bk in backends:
        with pytest.raises(ValueError, match="finite"):
            fit_huber_nb_glm(Y, X_bad, off, c_ok, backend=bk)
        with pytest.raises(ValueError, match="finite"):
            fit_huber_nb_glm(Y, X_ok, off, c_bad, backend=bk)

    if native_available():
        with pytest.raises(ValueError, match="finite"):
            fit_huber_nb_glm_native(Y, X_bad, off, c_ok)
        with pytest.raises(ValueError, match="finite"):
            fit_huber_nb_glm_native(Y, X_ok, off, c_bad)

    with pytest.raises(ValueError, match="finite"):
        run_de(Y, X_bad, c_ok, size_factors=np.ones(6), check_latent_clusters=False)
    with pytest.raises(ValueError, match="finite"):
        run_de(Y, X_ok, c_bad, size_factors=np.ones(6), check_latent_clusters=False)

    with pytest.raises(ValueError, match="finite"):
        run_multicontrast_cr2(Y, X_bad, c_ok, log_offset=off)
    with pytest.raises(ValueError, match="finite"):
        run_multicontrast_cr2(Y, X_ok, c_bad, log_offset=off)


# ---------------------------------------------------------------------------
# C-05: Zero-row multiplicity invariance in bh_adjust
# ---------------------------------------------------------------------------


def test_c05_zero_row_invariance_run_de_and_multicontrast() -> None:
    rng = np.random.default_rng(20261215)
    N = 20
    arm = np.array([0] * 10 + [1] * 10, dtype=np.float64)
    X = np.column_stack([np.ones(N), arm])
    mu = np.full((500, N), 35.0, dtype=np.float64)
    mu[:50, 10:] *= 2.2
    Y500 = _sim_nb(rng, mu, 0.25)
    Y5000 = np.vstack([Y500, np.zeros((4500, N), dtype=np.float64)])

    r500 = run_de(Y500, X, [0.0, 1.0], size_factors=np.ones(N), check_latent_clusters=False)
    r5000 = run_de(Y5000, X, [0.0, 1.0], size_factors=np.ones(N), check_latent_clusters=False)

    assert float(np.max(np.abs(r500["q_comp"] - r5000["q_comp"][:500]))) < 1e-14
    assert float(np.max(np.abs(r500["q_scale"] - r5000["q_scale"][:500]))) < 1e-14
    assert int(np.sum(r500["q_comp"] <= 0.05)) == int(np.sum(r5000["q_comp"] <= 0.05))
    assert np.all(r5000["q_comp"][500:] == 1.0)
    assert np.all(r5000["q_scale"][500:] == 1.0)
    assert np.all(~r5000["fit"]["testable"][500:])

    mc500 = run_multicontrast_cr2(Y500, X, [0.0, 1.0], log_offset=np.zeros(N))
    mc5000 = run_multicontrast_cr2(Y5000, X, [0.0, 1.0], log_offset=np.zeros(N))
    assert float(np.max(np.abs(mc500["q_omnibus"] - mc5000["q_omnibus"][:500]))) < 1e-14
    assert float(np.max(np.abs(mc500["contrast_q_fdr"][:, 0] - mc5000["contrast_q_fdr"][:500, 0]))) < 1e-14
    assert np.all(mc5000["q_omnibus"][500:] == 1.0)
    assert np.all(mc5000["contrast_q_fdr"][500:, 0] == 1.0)

    # Invalid NaN-count rows must remain untestable without diluting q_comp of valid genes
    Y_nan = Y500[:40].copy()
    Y_nan_aug = np.vstack([Y_nan, np.full((10, N), np.nan, dtype=np.float64)])
    r_clean = run_de(Y_nan, X, [0.0, 1.0], size_factors=np.ones(N), check_latent_clusters=False)
    r_aug = run_de(Y_nan_aug, X, [0.0, 1.0], size_factors=np.ones(N), check_latent_clusters=False)
    assert float(np.max(np.abs(r_clean["q_comp"] - r_aug["q_comp"][:40]))) < 1e-13
    assert np.all(~r_aug["fit"]["testable"][40:])


# ---------------------------------------------------------------------------
# C-04: Equal-mean heteroskedastic Huber NB bias with groups=None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tot", [160, 400])
def test_c04_equal_mean_heteroskedastic_groups_none(n_tot: int) -> None:
    rng = np.random.default_rng(202603)
    G = 300
    arm = np.array([0] * (n_tot // 2) + [1] * (n_tot // 2), dtype=np.float64)
    X = np.column_stack([np.ones(n_tot), arm])
    phi_m = np.where(arm[None, :] == 0, 0.05, 2.5)
    Y = _sim_nb(rng, np.full((G, n_tot), 20.0), phi_m)

    res_def = fit_huber_nb_glm(Y, X, np.zeros(n_tot), [0.0, 1.0], groups=None)
    assert "groups_effective" in res_def
    assert int(res_def["phi_group"].shape[1]) == 2

    mean_lfc = float(np.mean(res_def["lfc_log2"]))
    fpr05 = float(np.mean(res_def["p_raw"] <= 0.05))
    q_def = bh_adjust(res_def["p_raw"])
    bh_fps = int(np.sum(q_def <= 0.05))
    assert abs(mean_lfc) < 0.03, f"Expected |mean_lfc| < 0.03, got {mean_lfc:+.4f}"
    assert fpr05 <= 0.07, f"Expected FPR@0.05 <= 0.07, got {fpr05:.4f}"
    assert bh_fps == 0, f"Expected 0 BH FPs, got {bh_fps}"

    # Explicit opt-out groups="pooled" retains legacy pooled dispersion behavior
    res_pool = fit_huber_nb_glm(Y, X, np.zeros(n_tot), [0.0, 1.0], groups="pooled")
    assert int(res_pool["phi_group"].shape[1]) == 1
    assert abs(float(np.mean(res_pool["lfc_log2"]))) > 0.35
    assert float(np.mean(res_pool["p_raw"] <= 0.05)) > 0.40


def test_c04_reparameterization_and_covariate_invariance() -> None:
    rng = np.random.default_rng(202604)
    G, N = 80, 120
    arm = np.array([0] * 60 + [1] * 60, dtype=np.float64)
    age = rng.normal(0.0, 1.0, size=N)
    phi_m = np.where(arm[None, :] == 0, 0.05, 2.0)
    Y = _sim_nb(rng, np.full((G, N), 20.0), phi_m)
    off = np.zeros(N, dtype=np.float64)

    # 2-column intercept+indicator vs cell-means
    r1 = fit_huber_nb_glm(Y, np.column_stack([np.ones(N), arm]), off, [0.0, 1.0], groups=None)
    r2 = fit_huber_nb_glm(Y, np.column_stack([1.0 - arm, arm]), off, [-1.0, 1.0], groups=None)
    assert np.allclose(r1["lfc_log2"], r2["lfc_log2"], atol=1e-10)
    assert np.allclose(r1["p_raw"], r2["p_raw"], atol=1e-10)

    # Additive continuous covariate + sheared reparameterization
    X_cov = np.column_stack([np.ones(N), arm, age])
    X_shear = np.column_stack([np.ones(N), arm + 0.5 * age, age])
    r3 = fit_huber_nb_glm(Y, X_cov, off, [0.0, 1.0, 0.0], groups=None)
    r4 = fit_huber_nb_glm(Y, X_shear, off, [0.0, 1.0, 0.0], groups=None)
    assert int(r3["phi_group"].shape[1]) == 2
    assert int(r4["phi_group"].shape[1]) == 2
    assert np.allclose(r3["lfc_log2"], r4["lfc_log2"], atol=1e-9)
    assert abs(float(np.mean(r3["lfc_log2"]))) < 0.04


def test_c04_multilevel_3arm_and_multicontrast_groups_none() -> None:
    rng = np.random.default_rng(202605)
    G = 200
    arm = np.repeat([0, 1, 2], 40)
    N = len(arm)
    X = np.column_stack([np.ones(N), (arm == 1).astype(float), (arm == 2).astype(float)])
    phi_vec = np.where(arm == 0, 0.05, np.where(arm == 1, 1.0, 2.5))
    Y = _sim_nb(rng, np.full((G, N), 20.0), phi_vec[None, :])

    C = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mc = run_multicontrast_cr2(Y, X, C, log_offset=np.zeros(N), groups=None)
    mc_pool = run_multicontrast_cr2(Y, X, C, log_offset=np.zeros(N), groups="pooled")
    assert int(mc["fit"]["phi_group"].shape[1]) == 3
    assert int(mc_pool["fit"]["phi_group"].shape[1]) == 1
    assert abs(float(np.mean(mc["contrast_lfc_log2"][:, 1]))) < 0.04
    assert abs(float(np.mean(mc_pool["contrast_lfc_log2"][:, 1]))) > 0.30
    assert float(np.mean(mc["p_omnibus"] <= 0.05)) <= 0.08
    assert int(np.sum(mc["q_omnibus"] <= 0.05)) <= 1
    assert int(np.sum(mc_pool["q_omnibus"] <= 0.05)) >= 10


def test_c04_continuous_heteroskedastic_warning_and_unclipped_optout() -> None:
    rng = np.random.default_rng(42)
    N = 120
    x_cont = np.linspace(-2.0, 2.0, N)
    X_cont = np.column_stack([np.ones(N), x_cont])
    phi_het = np.exp(0.9 * x_cont - 0.5)
    Y_het = _sim_nb(rng, np.full((200, N), 25.0), phi_het[None, :])

    with warnings.catch_warnings(record=True) as rec_het:
        warnings.simplefilter("always")
        res_het = fit_huber_nb_glm(Y_het, X_cont, np.zeros(N), [0.0, 1.0], groups=None)
    assert int(res_het["phi_group"].shape[1]) == 1
    assert any("heteroskedasticity" in str(w.message).lower() for w in rec_het)

    # Homoskedastic continuous contrast must NOT warn
    Y_hom = _sim_nb(rng, np.full((200, N), 25.0), 0.30)
    with warnings.catch_warnings(record=True) as rec_hom:
        warnings.simplefilter("always")
        fit_huber_nb_glm(Y_hom, X_cont, np.zeros(N), [0.0, 1.0], groups=None)
    assert not any("heteroskedasticity" in str(w.message).lower() for w in rec_hom)

    # c_huber=np.inf stays pooled and silent
    arm = np.array([0] * 40 + [1] * 40, dtype=np.float64)
    X_bin = np.column_stack([np.ones(80), arm])
    Y_bin = _sim_nb(rng, np.full((40, 80), 20.0), np.where(arm[None, :] == 0, 0.05, 2.5))
    with warnings.catch_warnings(record=True) as rec_inf:
        warnings.simplefilter("always")
        res_inf = fit_huber_nb_glm(Y_bin, X_bin, np.zeros(80), [0.0, 1.0], groups=None, c_huber=np.inf)
    assert int(res_inf["phi_group"].shape[1]) == 1
    assert not any("heteroskedasticity" in str(w.message).lower() for w in rec_inf)


# ---------------------------------------------------------------------------
# C-03: Imbalanced cell-level CR2 + matrix_eb speed & calibration
# ---------------------------------------------------------------------------


def test_c03_carbon_50_to_1_imbalanced_speed_and_calibration() -> None:
    rng = np.random.default_rng(20261215)
    sizes = [1000, 20, 20, 20, 20, 20, 20, 20, 20, 20]
    P = len(sizes)
    donors = np.repeat(np.arange(P), sizes)
    arm = (donors >= P // 2).astype(np.float64)
    N = len(donors)
    X = np.column_stack([np.ones(N), arm])
    G = 300
    re = rng.normal(0.0, 0.6, size=(G, P))
    Y = _sim_nb(rng, 8.0 * np.exp(re[:, donors]), 0.30)

    for mode in ("upward_safe", "matrix_eb"):
        t0 = time.perf_counter()
        res = fit_huber_nb_glm(Y, X, np.zeros(N), [0.0, 1.0], clusters=donors, eb_mode=mode)
        dt = time.perf_counter() - t0
        tm = res["testable"]
        fpr05 = float(np.mean(res["p_raw"][tm] <= 0.05))
        q = bh_adjust(np.where(tm, res["p_raw"], np.nan))
        bh_fps = int(np.sum(np.isfinite(q) & (q <= 0.05)))
        assert float(res.get("cluster_rho", 0.0)) > 0.15
        assert dt < 3.0, f"Carbon 50:1 [{mode}] too slow: {dt:.2f}s"
        assert fpr05 <= 0.07, f"Carbon 50:1 [{mode}] FPR@0.05={fpr05:.4f} > 0.07"
        assert bh_fps == 0, f"Carbon 50:1 [{mode}] BH FPs={bh_fps} != 0"


@pytest.mark.parametrize(
    "seed,sizes,sd",
    [
        (202601, [200, 10, 10, 10, 10, 200, 10, 10, 10, 10], 0.8),
        (202607, [200, 10, 10, 10, 10, 10, 10, 10], 0.8),
    ],
)
def test_c03_neon_imbalanced_donor_re_calibration_and_speed(
    seed: int, sizes: list[int], sd: float
) -> None:
    rng = np.random.default_rng(seed)
    P = len(sizes)
    donors = np.repeat(np.arange(P), sizes)
    arm = (donors >= P // 2).astype(np.float64)
    N = len(donors)
    X = np.column_stack([np.ones(N), arm])
    G = 500
    re = rng.normal(0.0, sd, size=(G, P))
    Y = _sim_nb(rng, 10.0 * np.exp(re[:, donors]), 0.50)

    for mode in ("upward_safe", "matrix_eb"):
        t0 = time.perf_counter()
        res = fit_huber_nb_glm(Y, X, np.zeros(N), [0.0, 1.0], clusters=donors, eb_mode=mode)
        dt = time.perf_counter() - t0
        tm = res["testable"]
        fpr05 = float(np.mean(res["p_raw"][tm] <= 0.05))
        q = bh_adjust(np.where(tm, res["p_raw"], np.nan))
        bh_fps = int(np.sum(np.isfinite(q) & (q <= 0.05)))
        assert dt < 3.0, f"Neon [{mode}] too slow: {dt:.2f}s"
        assert fpr05 <= 0.07, f"Neon [{mode}] FPR@0.05={fpr05:.4f} > 0.07"
        assert bh_fps == 0, f"Neon [{mode}] BH FPs={bh_fps} != 0"


def test_c03_balanced_exact_cr2_parity_and_de_power() -> None:
    # 1. Exact balanced 2v2 Bell-McCaffrey CR2 parity (< 1e-12 on df_bm) and no reweighting
    rng = np.random.default_rng(77)
    donors_2v2 = np.repeat(np.arange(4), 10)
    arm_2v2 = (donors_2v2 >= 2).astype(np.float64)
    X_2v2 = np.column_stack([np.ones(40), arm_2v2])
    # Equal-mean balanced 2v2 with pooled dispersion -> exact analytical Bell-McCaffrey CR2 df == 2.0
    Y_eq = np.full((6, 40), 25.0, dtype=np.float64)
    Y_eq[:, donors_2v2 == 0] = 20.0
    Y_eq[:, donors_2v2 == 1] = 30.0
    Y_eq[:, donors_2v2 == 2] = 20.0
    Y_eq[:, donors_2v2 == 3] = 30.0
    r_bm = fit_huber_nb_glm(
        Y_eq, X_2v2, np.zeros(40), [0.0, 1.0],
        groups="pooled", clusters=donors_2v2, use_sample_weights=False,
        eb_small_n_threshold=0.0, backend="python", fast_moments=True,
    )
    assert "cluster_weights" not in r_bm
    assert float(np.max(np.abs(r_bm["df_eff"] - 2.0))) < 1e-12
    Y_2v2 = _sim_nb(rng, 25.0 * np.exp(rng.normal(0.0, 0.3, (15, 4))[:, donors_2v2]), 0.20)
    r_py = fit_huber_nb_glm(Y_2v2, X_2v2, np.zeros(40), [0.0, 1.0], clusters=donors_2v2, backend="python", fast_moments=True)
    assert "cluster_weights" not in r_py
    if native_available():
        r_nat = fit_huber_nb_glm(Y_2v2, X_2v2, np.zeros(40), [0.0, 1.0], clusters=donors_2v2, backend="native", fast_moments=True)
        assert float(np.max(np.abs(r_py["lfc_log2"] - r_nat["lfc_log2"]))) < 1e-9
        assert float(np.max(np.abs(r_py["df_eff"] - r_nat["df_eff"]))) < 1e-9
        assert float(np.max(np.abs(r_py["p_raw"] - r_nat["p_raw"]))) < 1e-9

    # 2. Power preserved on both balanced and imbalanced 5v5 designs under true DE signal
    for sizes in ([50] * 10, [200, 10, 10, 10, 10, 200, 10, 10, 10, 10]):
        rng_p = np.random.default_rng(999)
        don = np.repeat(np.arange(10), sizes)
        a = (don >= 5).astype(np.float64)
        Xp = np.column_stack([np.ones(len(don)), a])
        G_p = 100
        re_p = rng_p.normal(0.0, 0.4, size=(G_p, 10))
        mu_p = 15.0 * np.exp(re_p[:, don] + (1.5 * np.log(2.0)) * a[None, :])
        Yp = _sim_nb(rng_p, mu_p, 0.25)
        res_p = fit_huber_nb_glm(Yp, Xp, np.zeros(len(don)), [0.0, 1.0], clusters=don, eb_mode="matrix_eb")
        power = float(np.mean(res_p["p_raw"][res_p["testable"]] <= 0.05))
        assert power >= 0.85, f"Expected DE power >= 0.85 for sizes={sizes[:3]}..., got {power:.3f}"


def test_c03_cluster_leverage_dominance_and_matrix_eb_attenuation() -> None:
    # 1. Single donor owns entire arm 1 -> cell leverage h_ii = 0.01 << 1, but cluster leverage == 1.0 -> untestable
    rng = np.random.default_rng(123)
    sizes = [20, 20, 20, 20, 100]
    donors = np.repeat(np.arange(5), sizes)
    arm = (donors == 4).astype(np.float64)
    N = len(donors)
    X = np.column_stack([np.ones(N), arm])
    Y = _sim_nb(rng, 20.0 * np.exp(rng.normal(0.0, 0.4, (20, 5))[:, donors]), 0.3)
    for mode in ("upward_safe", "matrix_eb"):
        res = fit_huber_nb_glm(Y, X, np.zeros(N), [0.0, 1.0], clusters=donors, eb_mode=mode)
        assert not np.any(res["testable"])
        assert np.all(res["p_raw"] == 1.0)

    # 2. Direct matrix_eb_cr2 high-leverage attenuation prevents df_post inflation over df_bm
    G = 120
    v_mod = np.full(G, 0.05)
    v_cr2 = v_mod * rng.chisquare(df=3.0, size=G) / 3.0
    eta = np.full(G, 3.0)
    meb_dom = matrix_eb_cr2(v_cr2, v_mod, eta, n_clusters=6, max_cluster_leverage=0.85)
    assert meb_dom["nu0_eff"] == 0.0
    assert np.allclose(meb_dom["eta_post"], eta, atol=1e-12)
    meb_bal = matrix_eb_cr2(v_cr2, v_mod, eta, n_clusters=6, max_cluster_leverage=0.25)
    assert meb_bal["nu0_eff"] > 0.0
    assert float(np.median(meb_bal["eta_post"])) > 3.0


def test_c03_multicontrast_and_copy_invariance_imbalanced() -> None:
    rng = np.random.default_rng(202608)
    sizes = [120, 10, 10, 10, 120, 10, 10, 10]
    P = len(sizes)
    donors = np.repeat(np.arange(P), sizes)
    arm = (donors >= P // 2).astype(np.float64)
    N = len(donors)
    X = np.column_stack([np.ones(N), arm])
    G = 150
    Y = _sim_nb(rng, 10.0 * np.exp(rng.normal(0.0, 0.6, (G, P))[:, donors]), 0.4)

    mc = run_multicontrast_cr2(Y, X, [0.0, 1.0], log_offset=np.zeros(N), clusters=donors, eb_mode="matrix_eb")
    tm = mc["testable"]
    assert float(np.mean(mc["p_omnibus"][tm] <= 0.05)) <= 0.08
    assert int(np.sum(mc["q_omnibus"][tm] <= 0.05)) == 0

    # Exact observation-copy invariance on imbalanced clusters (both fit_huber_nb_glm & multicontrast)
    Y_sm = Y[:25]
    Y_rep = np.repeat(Y_sm, 3, axis=1)
    X_rep = np.repeat(X, 3, axis=0)
    don_rep = np.repeat(donors, 3)
    for mode in ("upward_safe", "matrix_eb"):
        r1 = fit_huber_nb_glm(Y_sm, X, np.zeros(N), [0.0, 1.0], clusters=donors, eb_mode=mode)
        r3 = fit_huber_nb_glm(Y_rep, X_rep, np.zeros(3 * N), [0.0, 1.0], clusters=don_rep, eb_mode=mode)
        assert float(np.max(np.abs(r1["lfc_log2"] - r3["lfc_log2"]))) < 1e-10
        assert float(np.max(np.abs(r1["se_log2"] - r3["se_log2"]))) < 1e-10
        assert float(np.max(np.abs(r1["p_raw"] - r3["p_raw"]))) < 1e-10
    mc1 = run_multicontrast_cr2(Y_sm, X, [0.0, 1.0], log_offset=np.zeros(N), clusters=donors, eb_mode="matrix_eb")
    mc3 = run_multicontrast_cr2(Y_rep, X_rep, [0.0, 1.0], log_offset=np.zeros(3 * N), clusters=don_rep, eb_mode="matrix_eb")
    assert float(np.max(np.abs(mc1["p_omnibus"] - mc3["p_omnibus"]))) < 1e-12
    assert float(np.max(np.abs(mc1["df2"] - mc3["df2"]))) < 1e-12


def test_astra_qa_edge_case_regressions() -> None:
    """Lock down edge-case invariants verified during read-only Codex Astra QA."""
    rng = np.random.default_rng(202612)

    # 1. Python == Native on single-donor extreme predictor dominance
    d1 = np.repeat(np.arange(5), 10)
    x1 = np.tile([-1.0, 1.0], 25) * np.where(d1 == 0, 30.0, 1.0)
    X1 = np.column_stack([np.ones(50), x1])
    Y1 = rng.poisson(20.0, (8, 50)).astype(np.float64)
    r_py = fit_huber_nb_glm(
        Y1, X1, np.zeros(50), [0.0, 1.0], clusters=d1, groups="pooled",
        c_huber=np.inf, backend="python", fast_moments=True,
        use_sample_weights=False, eb_small_n_threshold=0.0,
    )
    assert not np.any(r_py["testable"])
    if native_available():
        r_na = fit_huber_nb_glm(
            Y1, X1, np.zeros(50), [0.0, 1.0], clusters=d1, groups="pooled",
            c_huber=np.inf, backend="native", fast_moments=True,
            use_sample_weights=False, eb_small_n_threshold=0.0,
        )
        assert not np.any(r_na["testable"])

    # 2. Multicontrast row-reorder & 1e-12 contrast scaling invariance under donor fixed effects
    sizes2 = [60, 10, 10, 60, 10, 10]
    d2 = np.repeat(np.arange(6), sizes2)
    N2 = len(d2)
    D2 = np.eye(6)[d2][:, 1:]
    s1, s2 = rng.normal(size=N2), rng.normal(size=N2)
    X2 = np.column_stack([np.ones(N2), s1, s2, D2])
    C_a = np.zeros((2, X2.shape[1]), dtype=np.float64)
    C_a[0, 1] = C_a[1, 2] = 1.0
    Y2 = rng.poisson(15.0 * np.exp(rng.normal(0.0, 0.7, (30, 6))[:, d2] * s1[None, :])).astype(np.float64)
    m_a = run_multicontrast_cr2(Y2, X2, C_a, log_offset=np.zeros(N2), clusters=d2, eb_mode="matrix_eb")
    m_b = run_multicontrast_cr2(Y2, X2, C_a[::-1], log_offset=np.zeros(N2), clusters=d2, eb_mode="matrix_eb")
    m_s = run_multicontrast_cr2(Y2, X2, C_a * 1e-12, log_offset=np.zeros(N2), clusters=d2, eb_mode="matrix_eb")
    assert np.allclose(m_a["p_omnibus"], m_b["p_omnibus"], atol=1e-12)
    assert np.allclose(m_a["p_omnibus"], m_s["p_omnibus"], atol=1e-12)

    # 3. Per-gene high leverage suppresses Matrix-EB lift even when panel median is low
    d5 = np.repeat(np.arange(8), 10)
    X5 = np.column_stack([np.ones(80), (d5 >= 4).astype(np.float64)])
    off5 = np.zeros((60, 80), dtype=np.float64)
    off5[:6, d5 == 0] = 6.0
    Y5 = rng.poisson(np.exp(np.log(10.0) + off5)).astype(np.float64)
    r5 = fit_huber_nb_glm(Y5, X5, off5, [0.0, 1.0], clusters=d5, eb_mode="matrix_eb", use_sample_weights=False)
    assert np.all(r5["matrix_eb_info"]["nu0_gene"][:6] == 0.0)
    assert float(np.median(r5["matrix_eb_info"]["nu0_gene"][6:])) > 1.0

    # 4. Within-donor centering does not confound sample quality weight with donor size
    d7 = np.repeat(np.arange(4), [1, 2, 10, 10])
    mu7 = np.full((300, len(d7)), 20.0, dtype=np.float64)
    w7 = estimate_sample_quality_weights(rng.poisson(mu7).astype(np.float64), mu7, np.full_like(mu7, 1e-4), cl_inv=d7)
    assert 0.85 <= w7[0] <= 1.15 and 0.85 <= float(np.mean(w7[1:3])) <= 1.15

    # 5. 3-arm design shear recovers all 3 arms identically
    arm9 = np.repeat([0, 1, 2], 12)
    D1, D2_ = (arm9 == 1).astype(np.float64), (arm9 == 2).astype(np.float64)
    z9 = rng.normal(size=36)
    C9 = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    g9a = _infer_discrete_contrast_groups(np.column_stack([np.ones(36), D1, D2_, z9]), C9)
    g9b = _infer_discrete_contrast_groups(np.column_stack([np.ones(36), D1 + 0.3 * z9, D2_ + 0.7 * z9, z9]), C9)
    assert g9a is not None and g9b is not None and np.array_equal(g9a, g9b) and int(g9b.max()) + 1 == 3

    # 6. Fit reuse with reversed numeric groups [1]*20+[0]*20 never swaps dispersion columns,
    #    and finite-zero compaction preserves groups_effective
    g10 = np.array([1] * 20 + [0] * 20)
    X10 = np.column_stack([np.ones(40), np.array([0] * 20 + [1] * 20, dtype=np.float64)])
    phi10 = np.where(g10[None, :] == 1, 0.05, 2.0)
    Y10 = _sim_nb(rng, np.full((24, 40), 20.0), phi10)
    fit10 = fit_huber_nb_glm(Y10, X10, np.zeros(40), [0.0, 1.0], groups=g10)
    mc_exp = run_multicontrast_cr2(Y10, X10, [0.0, 1.0], log_offset=np.zeros(40), groups=g10, fit=fit10)
    mc_imp = run_multicontrast_cr2(Y10, X10, [0.0, 1.0], log_offset=np.zeros(40), groups=None, fit=fit10)
    assert float(np.max(np.abs(mc_exp["p_omnibus"] - mc_imp["p_omnibus"]))) == 0.0
    fit10_z = fit_huber_nb_glm(np.vstack([Y10, np.zeros((2, 40))]), X10, np.zeros(40), [0.0, 1.0], groups=None)
    assert "groups_effective" in fit10_z

    # 7. Constant-phi low-mu continuous contrast is silent & 2-D continuous warning is GL(q)-invariant
    x11 = np.linspace(0.0, 1.0, 90)
    mu11 = np.tile(np.exp(-6.0 + 10.0 * x11), (120, 1))
    Y11 = _sim_nb(rng, mu11, 0.2)
    with warnings.catch_warnings(record=True) as w11:
        warnings.simplefilter("always")
        _warn_continuous_heteroskedasticity(
            Y11, mu11, np.full_like(mu11, 0.2), np.column_stack([np.ones(90), x11]),
            np.array([[0.0, 1.0]]), np.ones(120, bool), np.ones(120, bool), 1.8,
        )
    assert len(w11) == 0

    # 8. Unconverged fits excluded from multicontrast testable / BH family
    Y13 = rng.poisson(np.full((12, 20), 20.0)).astype(np.float64)
    X13 = np.column_stack([np.ones(20), [0] * 10 + [1] * 10])
    f13 = fit_huber_nb_glm(Y13, X13, np.zeros(20), [0.0, 1.0], max_iter=1, backend="python")
    m13 = run_multicontrast_cr2(Y13, X13, [0.0, 1.0], log_offset=np.zeros(20), fit=f13)
    assert not np.any(m13["testable"]) and np.all(m13["q_omnibus"] == 1.0)


# ---------------------------------------------------------------------------
# Strict zero-SciPy end-to-end subprocess check
# ---------------------------------------------------------------------------


def test_zero_scipy_subprocess_all_four_fixes() -> None:
    import quickmaffs as _qm
    repo_root = str(Path(_qm.__file__).resolve().parents[1])
    code = """
import sys
sys.modules["scipy"] = None
import numpy as np
from quickmaffs.huber_nb import (
    _infer_discrete_contrast_groups,
    _warn_continuous_heteroskedasticity,
    estimate_sample_quality_weights,
    fit_huber_nb_glm,
)
from quickmaffs.pipeline import run_de
from quickmaffs.multicontrast import run_multicontrast_cr2
from quickmaffs.inference import bh_adjust

# C-10b
try:
    fit_huber_nb_glm(np.full((3, 4), 10.0), np.array([[1., 0.], [1., np.nan], [1., 1.], [1., 1.]]), np.zeros(4), [0., 1.])
    raise AssertionError("NaN X did not raise")
except ValueError:
    pass

# C-05
rng = np.random.default_rng(7)
X20 = np.column_stack([np.ones(20), [0]*10 + [1]*10])
Y60 = rng.poisson(rng.gamma(4.0, 5.0, (60, 20))).astype(np.float64)
Y500 = np.vstack([Y60, np.zeros((440, 20))])
r1 = run_de(Y60, X20, [0., 1.], size_factors=np.ones(20), check_latent_clusters=False)
r2 = run_de(Y500, X20, [0., 1.], size_factors=np.ones(20), check_latent_clusters=False)
assert np.max(np.abs(r1["q_comp"] - r2["q_comp"][:60])) < 1e-14

# C-04
arm = np.array([0]*60 + [1]*60, dtype=float)
X120 = np.column_stack([np.ones(120), arm])
phi = np.where(arm[None, :] == 0, 0.05, 2.5)
Yhet = rng.poisson(rng.gamma(1.0 / phi, phi * 20.0, (80, 120))).astype(np.float64)
rh = fit_huber_nb_glm(Yhet, X120, np.zeros(120), [0., 1.], groups=None)
assert abs(float(np.mean(rh["lfc_log2"]))) < 0.05

# C-03
don = np.repeat(np.arange(8), [150, 10, 10, 10, 150, 10, 10, 10])
Xi = np.column_stack([np.ones(len(don)), (don >= 4).astype(float)])
Yi = rng.poisson(rng.gamma(2.5, 0.4 * 10.0 * np.exp(rng.normal(0.0, 0.7, (60, 8))[:, don]))).astype(np.float64)
ri = fit_huber_nb_glm(Yi, Xi, np.zeros(len(don)), [0., 1.], clusters=don, eb_mode="matrix_eb")
assert float(np.mean(ri["p_raw"][ri["testable"]] <= 0.05)) <= 0.12
assert "scipy" not in sys.modules or sys.modules["scipy"] is None
print("ZERO_SCIPY_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert "ZERO_SCIPY_OK" in proc.stdout


def test_within_cluster_mixed_paired_unpaired_skips_scalar_exchangeable_weights() -> None:
    """TCGA-style mixed 1T+1N paired + 1T unpaired designs must NOT trigger scalar
    between-cluster w_p = 1/(1+(n_p-1)*rho) downweighting (which has wrong sign of rho
    on within-cluster contrasts and bypasses C++17 native backend), while pure
    between-cluster contrasts (even with correlated within-cluster nuisance covariates
    and arbitrary GL(F) / GL(q) shears) still trigger working-exchangeable weighting."""
    from quickmaffs.huber_nb import _within_cluster_contrast_info_ratio_from_grams
    from quickmaffs.plugins.singlecell import _dense_to_csr, fit_singlecell_cr2, sparse_native_available
    from quickmaffs.streaming import ChunkedCSRStream, run_streaming_cell_cr2

    rng = np.random.default_rng(20261216)

    # 1. Exact GL(F), GL(q), and observation-copy invariance of within-cluster info ratio
    n_pair, n_unp = 40, 120
    cl_mix = np.concatenate([np.repeat(np.arange(n_pair), 2), np.arange(n_pair, n_pair + n_unp)])
    is_tum = np.concatenate([np.tile([0.0, 1.0], n_pair), np.ones(n_unp)])
    N_mix = cl_mix.size
    X_mix = np.column_stack([np.ones(N_mix), is_tum])
    c_mix = np.array([0.0, 1.0])

    def _ratio(X_in: np.ndarray, C_in: np.ndarray, cl_in: np.ndarray) -> float:
        _, inv = np.unique(cl_in, return_inverse=True)
        P_loc = int(inv.max()) + 1
        sz = np.bincount(inv, minlength=P_loc).astype(np.float64)
        Xm = np.zeros((P_loc, X_in.shape[1]), dtype=np.float64)
        np.add.at(Xm, inv, X_in)
        Xm /= sz[:, None]
        Xw = X_in - Xm[inv]
        return _within_cluster_contrast_info_ratio_from_grams(X_in.T @ X_in, Xw.T @ Xw, C_in)

    expected_mix = (n_pair * 0.5) / ((n_pair + n_unp) * n_pair / float(N_mix))
    r_mix = _ratio(X_mix, c_mix, cl_mix)
    assert abs(r_mix - expected_mix) < 1e-12 and r_mix > 0.5

    # Arbitrary GL(2) shear of X_mix & c_mix + 3x observation copy invariance
    A2 = np.array([[1.7, -0.8], [0.4, 2.3]])
    r_mix_shear = _ratio(X_mix @ A2, A2.T @ c_mix, cl_mix)
    r_mix_copy = _ratio(np.repeat(X_mix, 3, axis=0), c_mix, np.repeat(cl_mix, 3))
    assert abs(r_mix_shear - r_mix) < 1e-12
    assert abs(r_mix_copy - r_mix) < 1e-12

    # Pure between-cluster contrast + correlated within-cluster nuisance covariate -> strictly 0.0 under GL(3)
    cl_bw = np.repeat(np.arange(10), [80, 10, 10, 10, 10, 80, 10, 10, 10, 10])
    arm_bw = (cl_bw >= 5).astype(np.float64)
    z_nuis = 0.6 * arm_bw + rng.normal(0.0, 1.0, size=cl_bw.size)
    X_bw = np.column_stack([np.ones(cl_bw.size), arm_bw, z_nuis])
    c_bw = np.array([0.0, 1.0, 0.0])
    A3 = np.array([[1.2, 0.5, -0.3], [-0.4, 2.1, 0.7], [0.2, -0.9, 1.5]])
    assert _ratio(X_bw, c_bw, cl_bw) == 0.0
    assert _ratio(X_bw @ A3, A3.T @ c_bw, cl_bw) == 0.0

    # Multicontrast GL(q) mixing invariance: [between, within] vs [[1, 1], [1, -1]] @ C
    C_multi = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    B_mix = np.array([[1.0, 1.0], [1.0, -1.0]])
    r_m1 = _ratio(X_bw, C_multi, cl_bw)
    r_m2 = _ratio(X_bw, B_mix @ C_multi, cl_bw)
    assert r_m1 > 0.5 and abs(r_m1 - r_m2) < 1e-12

    # Codex Astra edge-case invariants: non-estimable, 1e-7 col scale, 1e-200 contrast scale,
    # near-singular GL(q) basis, small positive within-cluster eigenvalue, and 2^52 offset parity
    assert _within_cluster_contrast_info_ratio_from_grams(
        np.diag([0.0, 1.0]), np.diag([0.0, 1.0]), np.array([1.0, 1.0])
    ) == 0.0
    assert _within_cluster_contrast_info_ratio_from_grams(
        np.eye(2), np.diag([0.0, 1.0]), np.array([1e-5, 1.0])
    ) == 0.0
    assert abs(_within_cluster_contrast_info_ratio_from_grams(
        np.diag([1.0, 1e-14]), np.diag([0.0, 1e-14]), np.array([0.0, 1e-7])
    ) - 1.0) < 1e-12
    assert abs(_within_cluster_contrast_info_ratio_from_grams(
        np.eye(2), np.diag([0.0, 1.0]), np.array([[1.0, 0.0], [1.0, 1e-11]])
    ) - 1.0) < 1e-12
    assert abs(_within_cluster_contrast_info_ratio_from_grams(
        np.eye(2), np.diag([0.0, 1.0]), np.array([0.0, 1e-200])
    ) - 1.0) < 1e-12
    r_small_w = _within_cluster_contrast_info_ratio_from_grams(
        np.eye(2), np.diag([5e-9, 1.0]), np.array([2e-4, 1.0])
    )
    assert abs(r_small_w - ((1.0 + (2e-4) ** 2) / (1.0 + (2e-4) ** 2 / 5e-9))) < 1e-12

    # 2. End-to-end mixed paired+unpaired cohort: NO cluster_weights across dense/singlecell/streaming,
    #    exact native vs python parity, and fast native path active
    G_m = 40
    re_m = rng.normal(0.0, 0.8, size=(G_m, n_pair + n_unp))
    Y_m = _sim_nb(rng, 20.0 * np.exp(re_m[:, cl_mix] + 0.5 * is_tum[None, :]), 0.30)
    off_m = np.zeros(N_mix, dtype=np.float64)
    fit_py = fit_huber_nb_glm(
        Y_m, X_mix, off_m, c_mix, clusters=cl_mix, groups=is_tum.astype(np.int64),
        use_sample_weights=False, backend="python", fast_moments=True,
    )
    assert "cluster_weights" not in fit_py and "cluster_rho" not in fit_py
    if native_available():
        fit_nat = fit_huber_nb_glm(
            Y_m, X_mix, off_m, c_mix, clusters=cl_mix, groups=is_tum.astype(np.int64),
            use_sample_weights=False, backend="native", fast_moments=True,
        )
        assert "cluster_weights" not in fit_nat and "cluster_rho" not in fit_nat
        assert float(np.max(np.abs(fit_py["lfc_log2"] - fit_nat["lfc_log2"]))) < 1e-10
        assert float(np.max(np.abs(fit_py["se_log2"] - fit_nat["se_log2"]))) < 1e-10
        assert float(np.max(np.abs(fit_py["p_raw"] - fit_nat["p_raw"]))) < 1e-10

    csr_m = _dense_to_csr(Y_m)
    if sparse_native_available():
        res_sc = fit_singlecell_cr2(
            csr_m, X_mix, c_mix, clusters=cl_mix, groups=is_tum.astype(np.int64),
            mode="cell_csr", size_factors=np.ones(N_mix), fast_moments=True,
        )
        assert "cluster_rho" not in res_sc
        assert float(np.max(np.abs(res_sc["lfc_log2"] - fit_py["lfc_log2"]))) < 1e-9
        assert float(np.max(np.abs(res_sc["p_comp"] - fit_py["p_raw"]))) < 1e-9
    res_st = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(
            csr_m,
            {"donor_ids": cl_mix, "X": X_mix, "grp": is_tum.astype(np.int64), "log_offset": off_m},
            chunk_cells=64,
        ),
        c_mix,
        groups_key="grp",
        log_offset_key="log_offset",
        fast_moments=True,
        use_native=sparse_native_available(),
        compute_spa=False,
        compute_el_spa=False,
        compute_exact=False,
    )
    assert "cluster_rho" not in res_st
    assert float(np.max(np.abs(res_st["lfc_log2"] - fit_py["lfc_log2"]))) < 1e-9
    assert float(np.max(np.abs(res_st["p_comp"] - fit_py["p_raw"]))) < 1e-9

    # 2b. Shifted-origin 2^52 parity: dense, CSR, and streaming all agree (skip weighting)
    X_big = np.column_stack([np.ones(N_mix), (2.0**52) + is_tum])
    fit_big = fit_huber_nb_glm(
        Y_m[:6], X_big, off_m, c_mix, clusters=cl_mix, groups=is_tum.astype(np.int64),
        use_sample_weights=False, backend="python", fast_moments=True,
    )
    res_st_big = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(
            _dense_to_csr(Y_m[:6]),
            {"donor_ids": cl_mix, "X": X_big, "grp": is_tum.astype(np.int64), "log_offset": off_m},
            chunk_cells=64,
        ),
        c_mix,
        groups_key="grp",
        log_offset_key="log_offset",
        fast_moments=True,
        use_native=sparse_native_available(),
        compute_spa=False,
        compute_el_spa=False,
        compute_exact=False,
    )
    assert "cluster_rho" not in fit_big and "cluster_rho" not in res_st_big

    # 3. Pure between-cluster 8:1 imbalanced design + correlated within-cluster nuisance covariate STILL weights
    re_bw = rng.normal(0.0, 0.7, size=(60, 10))
    Y_bw = _sim_nb(rng, 15.0 * np.exp(re_bw[:, cl_bw] + 0.1 * z_nuis[None, :]), 0.30)
    fit_bw = fit_huber_nb_glm(Y_bw, X_bw, np.zeros(cl_bw.size), c_bw, clusters=cl_bw)
    assert float(fit_bw.get("cluster_rho", 0.0)) > 0.15


def _assert_weighted_fit_parity(nat: dict, py: dict, *, tol: float = 1e-10, label: str = "") -> None:
    """Assert < tol parity across all 12 core fit outputs between native C++ and pure Python."""
    assert np.array_equal(nat["converged"], py["converged"]), f"{label}: converged mismatch"
    assert np.array_equal(nat["n_iter"], py["n_iter"]), f"{label}: n_iter mismatch"
    assert np.array_equal(nat["testable"], py["testable"]), f"{label}: testable mismatch"
    for key in ("beta", "lfc_log2", "se_log2", "se_model_log2", "t_stat", "df_eff", "p_raw", "phi_group", "sample_weights"):
        a = np.asarray(nat[key], dtype=np.float64)
        b = np.asarray(py[key], dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{label}: NaN mask mismatch on {key}"
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), f"{label}: finite mask mismatch on {key}"
        assert np.array_equal(np.isposinf(a), np.isposinf(b)), f"{label}: +inf mask mismatch on {key}"
        assert np.array_equal(np.isneginf(a), np.isneginf(b)), f"{label}: -inf mask mismatch on {key}"
        fin = np.isfinite(a) & np.isfinite(b)
        if np.any(fin):
            diff = float(np.max(np.abs(a[fin] - b[fin])))
            scale = float(np.max(np.abs(b[fin]))) if key == "df_eff" else 1.0
            lim = tol * max(scale, 1.0)
            assert diff < lim, f"{label}: max |{key}_nat - {key}_py| = {diff:.3e} >= {lim:.1e}"


def test_v513_native_obs_weights_exact_parity_dense_and_csr() -> None:
    """Verify <1e-10 native-vs-Python parity for C++17 dense (v5/v6) and CSR (v7) obs_weights."""
    from quickmaffs.native_backend import native_meb_stats_available, native_obs_weights_available
    from quickmaffs.plugins.singlecell import (
        _dense_to_csr,
        fit_huber_nb_csr_native,
        fit_singlecell_cr2,
        sparse_native_available,
    )

    if not (native_available() and native_obs_weights_available()):
        pytest.skip("Native core v5 obs_weights symbol not compiled")

    rng = np.random.default_rng(20261216)

    # 1. Imbalanced 50:1_asym & 50:1_sym across sample_weights, c_huber, eb_mode, and groups
    for name, sizes in (
        ("50:1_asym", [250, 5, 5, 5, 5, 5, 5, 5, 5, 5]),
        ("50:1_sym", [250, 5, 5, 5, 5, 250, 5, 5, 5, 5]),
    ):
        P = len(sizes)
        donors = np.repeat(np.arange(P), sizes)
        arm = (donors >= P // 2).astype(np.float64)
        N = donors.size
        X = np.column_stack([np.ones(N), arm])
        c = np.array([0.0, 1.0], dtype=np.float64)
        off = rng.normal(0.0, 0.15, size=N)
        off -= float(np.mean(off))
        G = 24
        re = rng.normal(0.0, 0.70, size=(G, P))
        Y = _sim_nb(rng, 12.0 * np.exp(off[None, :] + re[:, donors]), 0.35)
        # Include an empty-arm separated gene to verify Firth unit_w (without obs_weights) parity
        Y[G - 1, arm == 1.0] = 0.0
        Y[G - 1, arm == 0.0] = np.maximum(Y[G - 1, arm == 0.0], 1.0)
        csr = _dense_to_csr(Y)
        sf = np.exp(off)

        configs = [
            (False, 1.8, "upward_safe", None),
            (True, 1.8, "upward_safe", None),
            (False, 1.8, "matrix_eb", None),
            (True, 1.8, "matrix_eb", None),
            (False, np.inf, "upward_safe", None),
            (True, np.inf, "matrix_eb", None),
            (False, 1.8, "two_sided", "pooled"),
            (True, 1.8, "upward_safe", arm.astype(np.int64)),
        ]
        for usw, ch, ebm, grp in configs:
            nat = fit_huber_nb_glm(
                Y, X, off, c, groups=grp, clusters=donors, c_huber=ch,
                use_sample_weights=usw, eb_mode=ebm, fast_moments=True, backend="native", n_threads=2,
            )
            py = fit_huber_nb_glm(
                Y, X, off, c, groups=grp, clusters=donors, c_huber=ch,
                use_sample_weights=usw, eb_mode=ebm, fast_moments=True, backend="python",
            )
            assert float(nat.get("cluster_rho", 0.0)) > 0.15, f"{name}: expected working-exchangeable weighting"
            assert float(np.max(np.abs(nat["cluster_weights"] - py["cluster_weights"]))) < 1e-12
            _assert_weighted_fit_parity(nat, py, tol=1e-8, label=f"{name} sw={usw} c={ch} eb={ebm} g={grp is not None}")
            if ebm == "matrix_eb" and native_meb_stats_available() and py.get("matrix_eb_info") is not None:
                assert nat["matrix_eb_info"] is not None
                nu_ref = max(abs(float(py["matrix_eb_info"]["nu0_eff"])), 1.0)
                assert abs(nat["matrix_eb_info"]["nu0_eff"] - py["matrix_eb_info"]["nu0_eff"]) < 1e-8 * nu_ref

            if (not usw) and sparse_native_available() and ebm in ("upward_safe", "matrix_eb"):
                sc = fit_singlecell_cr2(
                    csr, X, c, clusters=donors, groups=grp, mode="cell_csr",
                    size_factors=sf, c_huber=ch, eb_mode=ebm, fast_moments=True, n_threads=2,
                )
                assert sc["mode_selected"] == "cell_csr"
                assert float(np.max(np.abs(sc["lfc_log2"] - py["lfc_log2"]))) < 1e-8
                assert float(np.max(np.abs(sc["fit"]["se_log2"] - py["se_log2"]))) < 1e-8
                assert float(np.max(np.abs(sc["fit"]["beta"] - py["beta"]))) < 1e-8
                assert float(np.max(np.abs(sc["fit"]["phi_group"] - py["phi_group"]))) < 1e-8
                assert float(np.max(np.abs(sc["df_eff"] - py["df_eff"]))) < 1e-7
                assert float(np.max(np.abs(sc["p_comp"] - py["p_raw"]))) < 1e-8

        # Strict < 1e-10 exact-moment parity (fast_moments=False) across dense v5/v6 & CSR v7
        Y_ex = Y[:6]
        csr_ex = _dense_to_csr(Y_ex)
        for usw_e, ebm_e in ((False, "upward_safe"), (True, "matrix_eb")):
            nat_e = fit_huber_nb_glm(
                Y_ex, X, off, c, clusters=donors, c_huber=1.8,
                use_sample_weights=usw_e, eb_mode=ebm_e, fast_moments=False, backend="native", n_threads=2,
            )
            py_e = fit_huber_nb_glm(
                Y_ex, X, off, c, clusters=donors, c_huber=1.8,
                use_sample_weights=usw_e, eb_mode=ebm_e, fast_moments=False, backend="python",
            )
            _assert_weighted_fit_parity(nat_e, py_e, tol=1e-10, label=f"{name} exact sw={usw_e} eb={ebm_e}")
            if (not usw_e) and sparse_native_available():
                sc_e = fit_singlecell_cr2(
                    csr_ex, X, c, clusters=donors, mode="cell_csr",
                    size_factors=sf, c_huber=1.8, eb_mode=ebm_e, fast_moments=False, n_threads=2,
                )
                assert float(np.max(np.abs(sc_e["lfc_log2"] - py_e["lfc_log2"]))) < 1e-10
                assert float(np.max(np.abs(sc_e["fit"]["se_log2"] - py_e["se_log2"]))) < 1e-10
                assert float(np.max(np.abs(sc_e["p_comp"] - py_e["p_raw"]))) < 1e-10

    # 2. Singleton + multi-cell clusters: verifies within-cluster residual centering + singleton masking in C++
    sizes_s = [1, 1, 2, 12, 40, 1, 2, 12, 40]
    don_s = np.repeat(np.arange(len(sizes_s)), sizes_s)
    arm_s = (don_s >= 5).astype(np.float64)
    N_s = don_s.size
    X_s = np.column_stack([np.ones(N_s), arm_s])
    Y_s = _sim_nb(rng, 18.0 * np.exp(rng.normal(0.0, 0.75, size=(30, len(sizes_s)))[:, don_s]), 0.30)
    off_s = np.zeros(N_s, dtype=np.float64)
    nat_s = fit_huber_nb_glm(
        Y_s, X_s, off_s, [0.0, 1.0], clusters=don_s, use_sample_weights=True,
        eb_mode="matrix_eb", fast_moments=True, backend="native", n_threads=2,
    )
    py_s = fit_huber_nb_glm(
        Y_s, X_s, off_s, [0.0, 1.0], clusters=don_s, use_sample_weights=True,
        eb_mode="matrix_eb", fast_moments=True, backend="python",
    )
    assert float(nat_s.get("cluster_rho", 0.0)) > 0.15
    _assert_weighted_fit_parity(nat_s, py_s, tol=1e-10, label="singleton+multicell sw=True")

    # 3. 2-cell unequal weight dispersion group Stefanski-Boos parity (Kish n_eff < 2)
    sizes_2c = [30, 10, 10, 10, 2]
    don_2c = np.repeat(np.arange(len(sizes_2c)), sizes_2c)
    arm_2c = (don_2c >= 3).astype(np.float64)
    N_2c = don_2c.size
    X_2c = np.column_stack([np.ones(N_2c), arm_2c])
    grp_2c = np.zeros(N_2c, dtype=np.int64)
    grp_2c[0] = 1
    grp_2c[-1] = 1  # exactly 2 cells from clusters of size 30 and 2 -> unequal weights!
    Y_2c = _sim_nb(rng, 15.0 * np.exp(rng.normal(0.0, 0.7, size=(16, len(sizes_2c)))[:, don_2c]), 0.30)
    off_2c = np.zeros(N_2c, dtype=np.float64)
    for ebm in ("upward_safe", "matrix_eb"):
        nat_2c = fit_huber_nb_glm(
            Y_2c, X_2c, off_2c, [0.0, 1.0], groups=grp_2c, clusters=don_2c,
            use_sample_weights=False, eb_mode=ebm, fast_moments=True, backend="native", n_threads=2,
        )
        py_2c = fit_huber_nb_glm(
            Y_2c, X_2c, off_2c, [0.0, 1.0], groups=grp_2c, clusters=don_2c,
            use_sample_weights=False, eb_mode=ebm, fast_moments=True, backend="python",
        )
        assert float(nat_2c.get("cluster_rho", 0.0)) > 0.0
        _assert_weighted_fit_parity(nat_2c, py_2c, tol=1e-10, label=f"2-cell unequal weight group SB [{ebm}]")
        if sparse_native_available():
            sc_2c = fit_singlecell_cr2(
                _dense_to_csr(Y_2c), X_2c, [0.0, 1.0], clusters=don_2c, groups=grp_2c,
                mode="cell_csr", size_factors=np.ones(N_2c), eb_mode=ebm, fast_moments=True, n_threads=2,
            )
            assert float(np.max(np.abs(sc_2c["lfc_log2"] - py_2c["lfc_log2"]))) < 1e-10
            assert float(np.max(np.abs(sc_2c["se_comp_log2"] - py_2c["se_log2"]))) < 1e-10
            assert float(np.max(np.abs(sc_2c["p_comp"] - py_2c["p_raw"]))) < 1e-10

    # 4. Rescaled contrast (1e-180) scale invariance in weighted dense Matrix-EB
    nat_tiny = fit_huber_nb_glm(
        Y_2c[:6], X_2c, off_2c, np.array([0.0, 1e-180]), clusters=don_2c,
        use_sample_weights=False, eb_mode="matrix_eb", fast_moments=True, backend="native", n_threads=2,
    )
    nat_unit = fit_huber_nb_glm(
        Y_2c[:6], X_2c, off_2c, np.array([0.0, 1.0]), clusters=don_2c,
        use_sample_weights=False, eb_mode="matrix_eb", fast_moments=True, backend="native", n_threads=2,
    )
    assert np.array_equal(nat_tiny["testable"], nat_unit["testable"]) and np.all(nat_tiny["testable"])
    assert float(np.max(np.abs(nat_tiny["p_raw"] - nat_unit["p_raw"]))) < 1e-12

    # 5. Direct obs_weights validation (NaN, Inf, negative -> ValueError) on both dense & CSR native wrappers
    for bad_w in (np.nan, np.inf, -0.5):
        w_bad = np.ones(N_2c, dtype=np.float64)
        w_bad[0] = bad_w
        with pytest.raises(ValueError, match="obs_weights"):
            fit_huber_nb_glm_native(Y_2c[:2], X_2c, off_2c, [0.0, 1.0], clusters=don_2c, obs_weights=w_bad)
        if sparse_native_available():
            with pytest.raises(ValueError, match="obs_weights"):
                fit_huber_nb_csr_native(
                    _dense_to_csr(Y_2c[:2]), X_2c, off_2c, [0.0, 1.0], clusters=don_2c, obs_weights=w_bad
                )


def test_v513_native_obs_weights_zero_scipy_subprocess() -> None:
    """Confirm weighted native dense & CSR paths run strictly under sys.modules['scipy'] = None."""
    if not native_available():
        pytest.skip("Native backend unavailable")
    code = """
import sys
sys.modules["scipy"] = None
import numpy as np
from quickmaffs.huber_nb import fit_huber_nb_glm
from quickmaffs.plugins.singlecell import _dense_to_csr, fit_singlecell_cr2, fit_singlecell_cr2_chunked

rng = np.random.default_rng(20261217)
sizes = [120, 8, 8, 8, 8, 120, 8, 8, 8, 8]
donors = np.repeat(np.arange(len(sizes)), sizes)
arm = (donors >= 5).astype(np.float64)
N = donors.size
X = np.column_stack([np.ones(N), arm])
c = np.array([0.0, 1.0])
mu = 12.0 * np.exp(rng.normal(0.0, 0.7, size=(12, len(sizes)))[:, donors])
Y = rng.poisson(rng.gamma(1.0 / 0.35, 0.35 * mu)).astype(np.float64)
off = np.zeros(N)
csr = _dense_to_csr(Y)

for ebm in ("upward_safe", "matrix_eb"):
    r_nat = fit_huber_nb_glm(Y, X, off, c, clusters=donors, use_sample_weights=False, eb_mode=ebm, fast_moments=True, backend="native")
    r_py  = fit_huber_nb_glm(Y, X, off, c, clusters=donors, use_sample_weights=False, eb_mode=ebm, fast_moments=True, backend="python")
    r_sc  = fit_singlecell_cr2(csr, X, c, clusters=donors, mode="cell_csr", size_factors=np.ones(N), eb_mode=ebm, fast_moments=True)
    r_ch  = fit_singlecell_cr2_chunked(csr, X, c, clusters=donors, chunk_size=12, size_factors=np.ones(N), eb_mode=ebm, fast_moments=True)
    assert float(r_nat["cluster_rho"]) > 0.15
    assert float(np.max(np.abs(r_nat["p_raw"] - r_py["p_raw"]))) < 1e-10
    assert float(np.max(np.abs(r_sc["p_comp"] - r_py["p_raw"]))) < 1e-10
    assert float(np.max(np.abs(r_ch["p_comp"] - r_py["p_raw"]))) < 1e-10
assert sys.modules["scipy"] is None
print("ZERO_SCIPY_WEIGHTED_NATIVE_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "ZERO_SCIPY_WEIGHTED_NATIVE_OK" in proc.stdout


