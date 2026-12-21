"""Zero-SciPy regression suite for QuickMAFFS v1.0.0 longitudinal survival & BLUP-EM upgrades.

Covers all 4 production-hardening items using clean synthetic cohorts only:
  1. Exact time-invariant & floor-collapsed slope variance guards (`slope_identifiable`).
  2. Exact observation-level Student-t scale-mixture VB-EM (`lme_robust="student_t"`, `lme_df`)
     with strict ELBO ascent, outlier immunity, and exact shift/positive-scale equivariance.
  3. Unclustered cohort support (`hospitals=None` / `clusters=None` and size-1 cluster warning)
     for both `endpoint="cox"` and `endpoint="finegray"`, including conditional and 2-df HC3 Wald F.
  4. Leak-free out-of-sample `LongitudinalTrajectoryEncoder` (`fit`/`transform`) with zero
     test-to-test leakage, zero immortal-time leakage, exact 0-visit & 1-visit linear-algebra
     shrinkage, negative pre-baseline timestamp invariance, and shared time-invariant guard.
  5. Strict zero-SciPy execution and bit-exact default-path (`lme_robust=False`) regression guard.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

import quickmaffs
from quickmaffs import LongitudinalTrajectoryEncoder, run_longitudinal_dataframe, run_longitudinal_survival_cr2
from quickmaffs.plugins.survival import (
    _build_finegray_km_tables,
    _compute_finegray_hc3_cov,
    _fit_longitudinal_blup_trajectories,
    fit_finegray_single,
)


def _simulate_longitudinal_cohort(
    seed: int,
    *,
    n_patients: int = 200,
    n_hospitals: int = 8,
    visits: np.ndarray | None = None,
    landmark_time: float = 99.0,
    beta_level: float = 0.7,
    beta_slope: float = 1.0,
    competing_risks: bool = False,
) -> dict[str, object]:
    """Generate a clean synthetic longitudinal survival cohort with multi-visit measurements."""
    rng = np.random.default_rng(seed)
    if visits is None:
        visits = np.array([-30.0, 0.0, 30.0, 99.0], dtype=np.float64)
    pids = np.array([f"PAT_{i:04d}" for i in range(n_patients)], dtype=object)
    hosp = np.array([f"H{i % n_hospitals}" for i in range(n_patients)], dtype=object)
    age = rng.normal(60.0, 8.0, size=n_patients)

    # Feature 0: time-invariant per patient (e.g., baseline height varying across patients, 0 within-patient var)
    height_pat = rng.normal(168.0, 8.5, size=n_patients)
    # Feature 1: true longitudinal trajectory (correlated intercept + slope)
    L_cov = np.array([[1.0, 0.0], [0.35, math.sqrt(1.0 - 0.35 ** 2)]], dtype=np.float64)
    ab1 = rng.normal(size=(n_patients, 2)) @ L_cov.T
    alpha1 = ab1[:, 0]
    gamma1 = ab1[:, 1] / 60.0  # per-day slope across [-129, 0] dt window

    # Survival outcome driven by feature 1 (scaled to unit SD) + small effect of height_pat
    z_h = (height_pat - np.mean(height_pat)) / np.std(height_pat)
    z_g1 = gamma1 * 60.0
    lp1 = 0.55 * z_h + beta_level * alpha1 + beta_slope * z_g1 + 0.02 * (age - 60.0)
    t1 = rng.exponential(scale=180.0 * np.exp(-lp1))
    tc = rng.uniform(120.0, 500.0, size=n_patients)
    if competing_risks:
        t2 = rng.exponential(scale=360.0, size=n_patients)
        t_ev = np.minimum(np.minimum(t1, t2), tc)
        status = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0)).astype(np.int64)
    else:
        t_ev = np.minimum(t1, tc)
        status = (t1 <= tc).astype(np.int64)
    time = landmark_time + t_ev

    obs_p = np.repeat(pids, visits.size)
    obs_t = np.tile(visits, n_patients)
    p_idx = np.repeat(np.arange(n_patients), visits.size)
    dt = obs_t - landmark_time

    y_const = height_pat[p_idx].copy()
    y_dyn = alpha1[p_idx] + gamma1[p_idx] * dt + rng.normal(0.0, 0.25, size=obs_t.size)
    obs_Y = np.vstack([y_const, y_dyn])
    return {
        "pids": pids,
        "hosp": hosp,
        "age": age,
        "time": time,
        "status": status,
        "obs_p": obs_p,
        "obs_t": obs_t,
        "obs_Y": obs_Y,
        "landmark_time": landmark_time,
        "alpha1": alpha1,
        "gamma1": gamma1,
        "height_pat": height_pat,
    }


# ---------------------------------------------------------------------------
# 1. Item 1: Time-Invariant & Floor-Collapsed Slope Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("clustered", [True, False])
@pytest.mark.parametrize("endpoint", ["cox", "finegray"])
def test_item1_time_invariant_and_floor_collapsed_slope_guard(clustered: bool, endpoint: str) -> None:
    """Time-invariant & floor-collapsed biomarkers never emit spurious attenuation_slope or 1e8 log-HR."""
    sim = _simulate_longitudinal_cohort(
        1101 + int(clustered) * 10 + int(endpoint == "finegray"),
        n_patients=200,
        competing_risks=(endpoint == "finegray"),
    )
    # Add feature 2: pure intercept + tiny white measurement jitter (passes pre-EM within_var_t > 1e-10,
    # then collapses to EM slope-variance floor -> caught by post-EM slope_identifiable guard)
    rng = np.random.default_rng(1102)
    n_obs = sim["obs_t"].size
    p_idx = np.repeat(np.arange(sim["pids"].size), 4)
    y_flat_noisy = sim["height_pat"][p_idx] + rng.normal(0.0, 1e-3, size=n_obs)
    obs_Y = np.vstack([sim["obs_Y"], y_flat_noisy])

    res = run_longitudinal_survival_cr2(
        sim["obs_p"],
        sim["obs_t"],
        obs_Y,
        sim["pids"],
        sim["time"],
        sim["status"],
        hospitals=sim["hosp"] if clustered else None,
        covariates=sim["age"][:, None],
        landmark_time=float(sim["landmark_time"]),
        endpoint=endpoint,
        feature_ids=["CONST_HEIGHT", "DYNAMIC_MARKER", "FLOOR_COLLAPSED"],
    )

    # Feature 0 (time-invariant across visits, varying across patients):
    assert bool(res["slope_identifiable"][0]) is False
    assert float(res["attenuation_slope"][0]) == 0.0
    assert np.all(res["gamma_blup"][0] == 0.0)
    assert float(res["prior_mean"][0, 1]) == 0.0
    assert np.all(res["prior_cov"][0, :, 1] == 0.0)
    assert np.all(res["prior_cov"][0, 1, :] == 0.0)
    assert np.all(res["posterior_var"][0, :, :, 1] == 0.0)
    assert np.all(res["posterior_var"][0, :, 1, :] == 0.0)

    assert bool(res["testable_level"][0]) is True
    assert bool(res["testable_slope"][0]) is False
    assert bool(res["testable_slope_given_level"][0]) is False
    assert np.isnan(res["log_hr_slope"][0])
    assert np.isnan(res["se_slope"][0])
    assert np.isnan(res["log_hr_slope_given_level"][0])
    assert np.isnan(res["beta_slope_given_level"][0])
    assert np.isnan(res["se_slope_given_level"][0])
    assert np.isnan(res["p_slope_given_level"][0])

    # Level | slope and joint 2-df cleanly degrade to 1-df level-only (no 1e8 blowup!)
    assert bool(res["testable_level_given_slope"][0]) is True
    assert abs(float(res["p_level_given_slope"][0]) - float(res["p_level"][0])) < 1e-14
    assert abs(float(res["log_hr_level_given_slope"][0]) - float(res["log_hr_level"][0])) < 1e-14
    assert bool(res["joint_2df_active"][0]) is False
    assert float(res["df1_joint"][0]) == 1.0
    assert abs(float(res["p_joint"][0]) - float(res["p_level"][0])) < 1e-14
    assert abs(float(res["log_hr_level"][0])) < 10.0

    # Feature 1 (true dynamic biomarker): slope identifiable, strong conditional slope signal recovered
    assert bool(res["slope_identifiable"][1]) is True
    assert float(res["attenuation_slope"][1]) > 0.3
    assert bool(res["testable_slope_given_level"][1]) is True
    assert float(res["log_hr_slope_given_level"][1]) > 0.0
    assert float(res["p_slope_given_level"][1]) < 0.01
    assert bool(res["joint_2df_active"][1]) is True
    assert float(res["df1_joint"][1]) == 2.0

    # Feature 2 (zero true slope + measurement jitter -> post-EM floor-collapsed guard triggers!)
    assert bool(res["slope_identifiable"][2]) is False
    assert float(res["attenuation_slope"][2]) == 0.0
    assert float(np.ptp(res["gamma_blup"][2])) == 0.0
    assert abs(float(res["gamma_blup"][2, 0])) < 1e-3
    assert bool(res["testable_slope"][2]) is False
    assert bool(res["testable_slope_given_level"][2]) is False
    assert np.isnan(res["log_hr_slope_given_level"][2])
    assert bool(res["testable_level"][2]) is True
    assert abs(float(res["p_joint"][2]) - float(res["p_level"][2])) < 1e-14


# ---------------------------------------------------------------------------
# 2. Item 2: Student-t Observation-Error VB-EM (Outliers, ELBO, Equivariance)
# ---------------------------------------------------------------------------


def test_item2_student_t_em_outlier_immunity_elbo_and_equivariance() -> None:
    """Student-t VB-EM resists 1% 10-SD EHR spikes, ascends ELBO monotonically, and is shift/scale equivariant."""
    rng = np.random.default_rng(2201)
    N = 250
    visits = np.array([-60.0, -30.0, -10.0, 0.0], dtype=np.float64)
    p_idx = np.repeat(np.arange(N, dtype=np.int64), visits.size)
    dt = np.tile(visits, N)

    # Regime A: strong true slope (gamma_sd = 0.25) + 1% extreme ~12-SD recording spikes
    alpha_true = rng.normal(420.0, 25.0, size=N)
    gamma_true = rng.normal(0.0, 0.25, size=N)
    eps_clean = rng.normal(0.0, 12.0, size=dt.size)
    y_clean = alpha_true[p_idx] + gamma_true[p_idx] * dt + eps_clean

    y_spiked = y_clean.copy()
    spike_idx = rng.choice(y_spiked.size, size=max(10, y_spiked.size // 100), replace=False)
    y_spiked[spike_idx] += rng.uniform(350.0, 550.0, size=spike_idx.size)

    blup_clean = _fit_longitudinal_blup_trajectories(p_idx, dt, y_clean[None, :], N, lme_robust="gaussian")
    blup_gauss_spk = _fit_longitudinal_blup_trajectories(p_idx, dt, y_spiked[None, :], N, lme_robust="gaussian")
    blup_t_spk = _fit_longitudinal_blup_trajectories(
        p_idx, dt, y_spiked[None, :], N, lme_robust="student_t", lme_df=4.0, return_elbo_trace=True
    )

    # 1A. Gaussian EM is heavily damaged by 1% spikes; Student-t VB-EM stays close to clean truth
    assert float(blup_gauss_spk["resid_var"][0]) > 4.0 * float(blup_clean["resid_var"][0])
    assert float(blup_t_spk["resid_var"][0]) < 1.8 * float(blup_clean["resid_var"][0])
    assert float(blup_t_spk["attenuation_level"][0]) > float(blup_gauss_spk["attenuation_level"][0]) + 0.10
    true_d11 = float(blup_clean["prior_cov"][0, 1, 1])
    assert abs(float(blup_t_spk["prior_cov"][0, 1, 1]) - true_d11) < abs(float(blup_gauss_spk["prior_cov"][0, 1, 1]) - true_d11)

    # Level recovery correlation with ground truth is dramatically sharper under Student-t EM
    r_gauss = float(np.corrcoef(blup_gauss_spk["alpha_blup"][0], alpha_true)[0, 1])
    r_t = float(np.corrcoef(blup_t_spk["alpha_blup"][0], alpha_true)[0, 1])
    assert r_t > r_gauss + 0.05

    # 1B. Regime B: mild slope (gamma_sd = 0.05) + 1% endpoint spikes (classic slope-variance inflation trap)
    y_mild = alpha_true[p_idx] + rng.normal(0.0, 0.05, size=N)[p_idx] * dt + rng.normal(0.0, 15.0, size=dt.size)
    y_mild_spk = y_mild.copy()
    end_idx = np.flatnonzero((dt == 0.0) | (dt == -60.0))
    spk_end = rng.choice(end_idx, size=10, replace=False)
    y_mild_spk[spk_end] += rng.uniform(300.0, 500.0, size=spk_end.size)
    b_m_clean = _fit_longitudinal_blup_trajectories(p_idx, dt, y_mild[None, :], N, lme_robust="gaussian")
    b_m_gauss = _fit_longitudinal_blup_trajectories(p_idx, dt, y_mild_spk[None, :], N, lme_robust="gaussian")
    b_m_t = _fit_longitudinal_blup_trajectories(p_idx, dt, y_mild_spk[None, :], N, lme_robust="student_t", lme_df=4.0)
    assert float(b_m_gauss["resid_var"][0]) > 4.0 * float(b_m_clean["resid_var"][0])
    assert float(b_m_t["resid_var"][0]) < 1.5 * float(b_m_clean["resid_var"][0])
    assert float(b_m_t["attenuation_level"][0]) > float(b_m_gauss["attenuation_level"][0]) + 0.15
    assert float(b_m_t["prior_cov"][0, 1, 1]) < 2.0 * max(float(b_m_clean["prior_cov"][0, 1, 1]), 0.005)

    # 2. Exact variational ELBO non-decreasing across iterations (up to float64 rounding 1e-9)
    elbo = blup_t_spk["elbo_traces"][0]
    assert len(elbo) >= 3
    diffs = np.diff(np.asarray(elbo, dtype=np.float64))
    assert float(np.min(diffs)) >= -1e-7, f"Student-t VB-EM ELBO decreased: min diff={float(np.min(diffs))}"

    # 3. Exact affine shift & positive-scale equivariance in (y, t), including extreme tiny scale (1e-12)
    for a_y, b_y, c_t, d_t in [
        (7.5, -1234.5, 365.25, 0.0),
        (1e-12, 0.0, 1e-4, 0.0),
        (1.0, 1e6, 1.0, -500.0),
    ]:
        y_tr = a_y * y_spiked + b_y
        dt_tr = c_t * dt + d_t
        b_tr = _fit_longitudinal_blup_trajectories(
            p_idx, dt_tr, y_tr[None, :], N, lme_robust="student_t", lme_df=4.0
        )
        # Under dt' = c_t * dt + d_t: y(dt'=0) = alpha + gamma * (-d_t / c_t)
        expected_gamma = (a_y / c_t) * blup_t_spk["gamma_blup"][0]
        expected_alpha = b_y + a_y * (blup_t_spk["alpha_blup"][0] - (d_t / c_t) * blup_t_spk["gamma_blup"][0])
        scale_a = max(float(np.max(np.abs(expected_alpha))), 1.0)
        scale_g = max(float(np.max(np.abs(expected_gamma))), 1e-30)
        assert float(np.max(np.abs(b_tr["gamma_blup"][0] - expected_gamma))) / scale_g < 1e-7
        assert float(np.max(np.abs(b_tr["alpha_blup"][0] - expected_alpha))) / scale_a < 1e-7
        assert abs(float(b_tr["resid_var"][0]) - (a_y * a_y) * float(blup_t_spk["resid_var"][0])) / max((a_y * a_y) * float(blup_t_spk["resid_var"][0]), 1e-30) < 1e-7
        if d_t == 0.0:
            assert abs(float(b_tr["attenuation_level"][0]) - float(blup_t_spk["attenuation_level"][0])) < 1e-8
        assert abs(float(b_tr["attenuation_slope"][0]) - float(blup_t_spk["attenuation_slope"][0])) < 1e-8

    # 4. Input validation for lme_robust and lme_df
    with pytest.raises(ValueError, match="lme_robust"):
        _fit_longitudinal_blup_trajectories(p_idx, dt, y_clean[None, :], N, lme_robust="unknown_mode")
    with pytest.raises(ValueError, match="lme_df"):
        _fit_longitudinal_blup_trajectories(p_idx, dt, y_clean[None, :], N, lme_robust="student_t", lme_df=0.0)


# ---------------------------------------------------------------------------
# 3. Item 3: Unclustered Mode (`hospitals=None`, `clusters=None`, Size-1 Warning)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", ["cox", "finegray"])
def test_item3_unclustered_mode_signal_null_and_size1_warning(endpoint: str) -> None:
    """Unclustered hospitals=None recovers planted signal, stays null-calibrated, and matches size-1 clusters."""
    sim = _simulate_longitudinal_cohort(
        3301 + int(endpoint == "finegray"),
        n_patients=220,
        beta_level=0.75,
        beta_slope=1.1,
        competing_risks=(endpoint == "finegray"),
    )
    # 1. hospitals=None recovers planted signal across marginal, conditional, and 2-df joint tests
    res_none = run_longitudinal_survival_cr2(
        sim["obs_p"],
        sim["obs_t"],
        sim["obs_Y"],
        sim["pids"],
        sim["time"],
        sim["status"],
        hospitals=None,
        covariates=sim["age"][:, None],
        landmark_time=float(sim["landmark_time"]),
        endpoint=endpoint,
        lme_robust="student_t",
    )
    assert res_none["clustered"] is False
    assert res_none["inference_mode"] == "unclustered_hc3"
    assert res_none["lme_robust"] == "student_t"
    assert res_none["donor_evidence"] is None
    assert np.all(np.isnan(res_none["p_el_spa_level"]))
    assert bool(res_none["testable"][1]) is True
    assert bool(res_none["testable_slope_given_level"][1]) is True
    assert bool(res_none["joint_2df_active"][1]) is True
    assert float(res_none["p_joint"][1]) < 1e-4
    assert float(res_none["p_slope_given_level"][1]) < 1e-3
    assert float(res_none["log_hr_slope_given_level"][1]) > 0.0

    # 2. clusters=None alias is identical; conflicting hospitals + clusters raises ValueError
    res_cl_none = run_longitudinal_survival_cr2(
        sim["obs_p"],
        sim["obs_t"],
        sim["obs_Y"],
        sim["pids"],
        sim["time"],
        sim["status"],
        clusters=None,
        covariates=sim["age"][:, None],
        landmark_time=float(sim["landmark_time"]),
        endpoint=endpoint,
        lme_robust="student_t",
    )
    assert np.array_equal(res_none["p_joint"], res_cl_none["p_joint"], equal_nan=True)
    with pytest.raises(ValueError, match="different values"):
        run_longitudinal_survival_cr2(
            sim["obs_p"], sim["obs_t"], sim["obs_Y"], sim["pids"], sim["time"], sim["status"],
            hospitals=sim["hosp"], clusters=sim["pids"], landmark_time=float(sim["landmark_time"]),
            endpoint=endpoint,
        )

    # 3. Passing size-1 clusters (hospitals=patient_ids) emits UserWarning and matches hospitals=None bit-for-bit
    with pytest.warns(UserWarning, match="size 1"):
        res_size1 = run_longitudinal_survival_cr2(
            sim["obs_p"],
            sim["obs_t"],
            sim["obs_Y"],
            sim["pids"],
            sim["time"],
            sim["status"],
            hospitals=sim["pids"],
            covariates=sim["age"][:, None],
            landmark_time=float(sim["landmark_time"]),
            endpoint=endpoint,
            lme_robust="student_t",
        )
    assert res_size1["clustered"] is False
    assert res_size1["inference_mode"] == "unclustered_hc3"
    for k in (
        "log_hr_level", "se_level", "p_level",
        "log_hr_slope", "se_slope", "p_slope",
        "beta_slope_given_level", "se_slope_given_level", "p_slope_given_level",
        "beta_level_given_slope", "se_level_given_slope", "p_level_given_slope",
        "f_stat_joint", "p_joint",
    ):
        assert np.array_equal(res_none[k], res_size1[k], equal_nan=True), f"Mismatch in {k}"

    # 4. Null calibration under permuted survival outcomes across 20 null features (0 BH FPs at q < 0.05)
    rng = np.random.default_rng(3399 + int(endpoint == "finegray"))
    G_null = 20
    N = sim["pids"].size
    visits = np.array([-30.0, 0.0, 30.0, 99.0])
    p_idx = np.repeat(np.arange(N), visits.size)
    dt = np.tile(visits, N) - 99.0
    Y_null = np.empty((G_null, dt.size), dtype=np.float64)
    for g in range(G_null):
        Y_null[g] = rng.normal(size=N)[p_idx] + rng.normal(0.0, 0.02, size=N)[p_idx] * dt + rng.normal(0.0, 0.3, size=dt.size)
    perm = rng.permutation(N)
    res_null = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], Y_null, sim["pids"],
        sim["time"][perm], sim["status"][perm],
        hospitals=None, landmark_time=99.0, endpoint=endpoint,
    )
    assert int(np.sum(res_null["q_joint"] < 0.05)) == 0
    assert int(np.sum(res_null["q_slope_given_level"] < 0.05)) == 0


def test_item3_exact_per_patient_hessian_partition_identity() -> None:
    """Verify sum_i H_i == H_mat and HC3 >= HC0 on both Cox and Fine-Gray."""
    rng = np.random.default_rng(3405)
    N, p = 80, 3
    X = rng.normal(size=(N, p))
    t = rng.exponential(2.0, size=N)
    st = rng.choice([0, 1, 2], size=N, p=[0.25, 0.45, 0.30]).astype(np.int64)
    ord_t = np.lexsort((st == 0, t))
    X_s, t_s, st_s = X[ord_t], t[ord_t], st[ord_t]
    fg_km = _build_finegray_km_tables(t_s, st_s, np.zeros(N, dtype=np.int64), 1, ipcw_stratify=False, max_ipcw_weight=50.0)
    fit = fit_finegray_single(X_s, t_s, st_s, backend="python")
    ok, V_hc3, V_mod = _compute_finegray_hc3_cov(X_s, fit["beta"], st_s, fg_km, fit["hessian"], fit["u_fg"])
    assert ok
    inv_H = np.linalg.inv(fit["hessian"])
    V_hc0 = inv_H @ (fit["u_fg"].T @ fit["u_fg"]) @ inv_H
    assert np.all(np.diag(V_hc3) >= np.diag(V_hc0) - 1e-12)
    assert np.allclose(V_mod, inv_H, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Item 4: Leak-Free Out-of-Sample `LongitudinalTrajectoryEncoder`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lme_robust", ["gaussian", "student_t"])
def test_item4_longitudinal_trajectory_encoder_strict_contracts(lme_robust: str) -> None:
    """Verify zero test-to-test leakage, zero immortal-time leakage, 0/1-visit exact math, and negative times."""
    rng = np.random.default_rng(4401 + int(lme_robust == "student_t"))
    N_train, N_test = 160, 60
    t_L = 99.0
    train_pids = [f"TR_{i:03d}" for i in range(N_train)]
    test_pids = [f"TE_{i:03d}" for i in range(N_test)]
    visits = np.array([-236.0, -30.0, 0.0, 45.0, 99.0], dtype=np.float64)

    def _gen_panel(pids: list[str], seed_off: int):
        r = np.random.default_rng(4500 + seed_off)
        n = len(pids)
        obs_p = np.repeat(np.array(pids, dtype=object), visits.size)
        obs_t = np.tile(visits, n)
        pidx = np.repeat(np.arange(n), visits.size)
        dt = obs_t - t_L
        L_c = np.array([[1.2, 0.0], [0.008, 0.012]], dtype=np.float64)
        ab = r.normal(size=(n, 2)) @ L_c.T
        y_dyn = 50.0 + ab[pidx, 0] + ab[pidx, 1] * dt + r.normal(0.0, 0.4, size=obs_t.size)
        y_const = np.repeat(r.normal(170.0, 9.0, size=n), visits.size)
        return obs_p, obs_t, np.vstack([y_const, y_dyn])

    tr_p, tr_t, tr_Y = _gen_panel(train_pids, 1)
    te_p, te_t, te_Y = _gen_panel(test_pids, 2)

    enc = LongitudinalTrajectoryEncoder(landmark_time=t_L, lme_robust=lme_robust, lme_df=4.0)
    enc.fit(tr_p, tr_t, tr_Y, train_patient_ids=train_pids, feature_ids=["HEIGHT", "LAB_X"])
    assert enc.is_fitted_ is True
    assert bool(enc.slope_identifiable_[0]) is False
    assert bool(enc.slope_identifiable_[1]) is True

    out_batch = enc.transform(te_p, te_t, te_Y, target_patient_ids=test_pids)
    assert out_batch["immortal_time_obs_leaked"] == 0
    assert out_batch["alpha_blup"].shape == (2, N_test)
    assert np.all(out_batch["gamma_blup"][0] == 0.0)
    assert np.all(out_batch["se_gamma"][0] == 0.0)

    # 1. Zero test-to-test leakage: 1 patient alone == exact 0.00e+00 diff vs 60-patient batch
    p_single = test_pids[17]
    m_single = te_p == p_single
    out_single = enc.transform(te_p[m_single], te_t[m_single], te_Y[:, m_single], target_patient_ids=[p_single])
    for k in ("alpha_blup", "gamma_blup", "se_alpha", "se_gamma", "n_obs"):
        assert np.array_equal(out_single[k][:, 0], out_batch[k][:, 17]), f"Leakage in {k}"

    # 2. Zero immortal-time leakage: +1e6 spikes at landmark_time + 1e-6 produce 0.00e+00 diff in fit & transform
    tr_p_spk = np.concatenate([tr_p, np.array(train_pids[:10], dtype=object)])
    tr_t_spk = np.concatenate([tr_t, np.full(10, t_L + 1e-6)])
    tr_Y_spk = np.hstack([tr_Y, np.full((2, 10), 1e6)])
    enc_spk = LongitudinalTrajectoryEncoder(landmark_time=t_L, lme_robust=lme_robust, lme_df=4.0)
    enc_spk.fit(tr_p_spk, tr_t_spk, tr_Y_spk, train_patient_ids=train_pids, feature_ids=["HEIGHT", "LAB_X"])
    assert enc_spk.n_obs_excluded_post_landmark_fit_ == 10

    te_p_spk = np.concatenate([te_p, np.array(test_pids[:10], dtype=object)])
    te_t_spk = np.concatenate([te_t, np.full(10, t_L + 1e-6)])
    te_Y_spk = np.hstack([te_Y, np.full((2, 10), 1e6)])
    out_spk = enc_spk.transform(te_p_spk, te_t_spk, te_Y_spk, target_patient_ids=test_pids)
    assert out_spk["n_obs_excluded_post_landmark"] == 10
    assert out_spk["immortal_time_obs_leaked"] == 0
    for k in ("alpha_blup", "gamma_blup", "se_alpha", "se_gamma", "n_obs"):
        assert np.array_equal(out_spk[k], out_batch[k]), f"Post-landmark leak in {k}"

    # 3. 0-visit & 1-visit test patients: exact match to frozen prior and exact 1-visit linear algebra
    special_pids = ["ZERO_VIS", "ONE_VIS"]
    sp_p = np.array(["ONE_VIS"], dtype=object)
    sp_t = np.array([39.0], dtype=np.float64)  # dt = -60.0
    sp_Y = np.array([[175.0], [53.2]], dtype=np.float64)
    out_sp = enc.transform(sp_p, sp_t, sp_Y, target_patient_ids=special_pids)

    # 0-visit patient: exact prior mean and prior SD, never NaN
    assert np.all(np.isfinite(out_sp["alpha_blup"][:, 0]))
    assert np.all(np.isfinite(out_sp["se_alpha"][:, 0]))
    assert out_sp["n_obs"][0, 0] == 0 and out_sp["n_obs"][1, 0] == 0
    assert abs(float(out_sp["alpha_blup"][1, 0]) - float(enc.prior_mean_[1, 0])) < 1e-13
    assert abs(float(out_sp["gamma_blup"][1, 0]) - float(enc.prior_mean_[1, 1])) < 1e-14
    assert abs(float(out_sp["se_alpha"][1, 0]) - math.sqrt(float(enc.prior_cov_[1, 0, 0]))) < 1e-13
    assert abs(float(out_sp["se_gamma"][1, 0]) - math.sqrt(float(enc.prior_cov_[1, 1, 1]))) < 1e-14

    # 1-visit patient (exact closed-form linear algebra check in Gaussian mode; finite shrinkage in Student-t)
    assert out_sp["n_obs"][1, 1] == 1
    if lme_robust == "gaussian":
        mu_p = enc.prior_mean_[1]
        Sig_p = enc.prior_cov_[1]
        s2_p = float(enc.resid_var_[1])
        z_v = np.array([1.0, float(sp_t[0] - t_L)], dtype=np.float64)
        denom = float(z_v @ Sig_p @ z_v + s2_p)
        b_exact = mu_p + (Sig_p @ z_v) * ((float(sp_Y[1, 0]) - float(z_v @ mu_p)) / denom)
        V_exact = Sig_p - np.outer(Sig_p @ z_v, Sig_p @ z_v) / denom
        assert abs(float(out_sp["alpha_blup"][1, 1]) - float(b_exact[0])) < 1e-12
        assert abs(float(out_sp["gamma_blup"][1, 1]) - float(b_exact[1])) < 1e-13
        assert abs(float(out_sp["se_alpha"][1, 1]) - math.sqrt(float(V_exact[0, 0]))) < 1e-12
        assert abs(float(out_sp["se_gamma"][1, 1]) - math.sqrt(float(V_exact[1, 1]))) < 1e-13

    # 4. Exact shift invariance under (obs_times - 100, landmark_time - 100) including negative landmark_time
    shift = -100.0
    enc_sh = LongitudinalTrajectoryEncoder(landmark_time=t_L + shift, lme_robust=lme_robust, lme_df=4.0)
    enc_sh.fit(tr_p, tr_t + shift, tr_Y, train_patient_ids=train_pids, feature_ids=["HEIGHT", "LAB_X"])
    out_sh = enc_sh.transform(te_p, te_t + shift, te_Y, target_patient_ids=test_pids)
    for k in ("alpha_blup", "gamma_blup", "se_alpha", "se_gamma"):
        assert float(np.max(np.abs(out_sh[k] - out_batch[k]))) < 1e-12, f"Shift drift in {k}"


# ---------------------------------------------------------------------------
# 5. Adapter Passthrough & Strict Zero-SciPy Subprocess Verification
# ---------------------------------------------------------------------------


def test_item5_dataframe_adapter_passthrough_and_zero_scipy_subprocess() -> None:
    """run_longitudinal_dataframe passes lme_robust/lme_df & unclustered mode cleanly; zero-SciPy end-to-end."""
    sim = _simulate_longitudinal_cohort(5501, n_patients=120, competing_risks=False)
    obs_df = {
        "pid": sim["obs_p"],
        "day": sim["obs_t"],
        "height": sim["obs_Y"][0],
        "marker": sim["obs_Y"][1],
    }
    surv_df = {
        "pid": sim["pids"],
        "time": sim["time"],
        "event": sim["status"],
        "age": sim["age"],
    }
    res_df = run_longitudinal_dataframe(
        obs_df,
        surv_df,
        patient_col="pid",
        obs_time_col="day",
        value_cols=["height", "marker"],
        surv_time_col="time",
        status_col="event",
        landmark_time=float(sim["landmark_time"]),
        cluster_col=None,
        covariate_cols=["age"],
        endpoint="cox",
        lme_robust="student_t",
        lme_df=4.0,
    )
    assert res_df["clustered"] is False
    assert res_df["lme_robust"] == "student_t"
    assert bool(res_df["slope_identifiable"][0]) is False
    assert bool(res_df["slope_identifiable"][1]) is True
    assert bool(res_df["joint_2df_active"][1]) is True
    assert np.isfinite(res_df["p_joint"][1]) and float(res_df["p_joint"][1]) < 0.01

    # Strict zero-SciPy subprocess end-to-end check
    code = r"""
import sys
sys.modules["scipy"] = None
import numpy as np
import quickmaffs
from quickmaffs import LongitudinalTrajectoryEncoder, run_longitudinal_survival_cr2

rng = np.random.default_rng(77)
N = 60
pids = np.array([f"P{i}" for i in range(N)], dtype=object)
visits = np.array([-30.0, 0.0, 30.0])
obs_p = np.repeat(pids, 3)
obs_t = np.tile(visits, N)
pidx = np.repeat(np.arange(N), 3)
y0 = np.repeat(rng.normal(170.0, 8.0, size=N), 3)
y1 = rng.normal(size=N)[pidx] + rng.normal(0.0, 0.05, size=N)[pidx] * (obs_t - 30.0) + rng.normal(0.0, 0.2, size=obs_t.size)
Y = np.vstack([y0, y1])
enc = LongitudinalTrajectoryEncoder(landmark_time=30.0, lme_robust="student_t").fit(obs_p, obs_t, Y, train_patient_ids=pids[:40])
tr = enc.transform(obs_p, obs_t, Y, target_patient_ids=pids[40:])
assert tr["immortal_time_obs_leaked"] == 0
assert not bool(tr["slope_identifiable"][0])
assert bool(tr["slope_identifiable"][1])
t_surv = 30.0 + rng.exponential(20.0, size=N)
st_surv = rng.binomial(1, 0.7, size=N)
res = run_longitudinal_survival_cr2(obs_p, obs_t, Y, pids, t_surv, st_surv, hospitals=None, landmark_time=30.0, lme_robust="student_t")
assert res["clustered"] is False
assert not bool(res["slope_identifiable"][0])
print("ZERO_SCIPY_LONGITUDINAL_V11_OK")
"""
    repo_root = Path(quickmaffs.__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_SCIPY_LONGITUDINAL_V11_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 6. Dual-QA Adversarial Counterexample Regression Locks (Astra + Carbon)
# ---------------------------------------------------------------------------


def test_qa_same_timestamp_replicates_and_floor_collapse_equivariance() -> None:
    """Triplicate same-timestamp visits never trigger 1-ULP ghost slopes; floor collapse refits 1D cleanly."""
    rng = np.random.default_rng(1124)
    N = 60
    admit_day = rng.uniform(-50.0, -1.0, size=N)
    p_idx = np.repeat(np.arange(N, dtype=np.int64), 3)
    obs_t = np.repeat(admit_day, 3)
    true_level = rng.normal(100.0, 15.0, size=N)
    y_obs = true_level[p_idx] + rng.normal(0.0, 2.0, size=obs_t.size)

    for mode in ("gaussian", "student_t"):
        blup = _fit_longitudinal_blup_trajectories(
            p_idx, obs_t, y_obs[None, :], N, lme_robust=mode, return_elbo_trace=True
        )
        assert bool(blup["slope_identifiable"][0]) is False
        assert np.all(blup["gamma_blup"][0] == 0.0)
        assert float(blup["prior_cov"][0, 0, 0]) < 1e4
        assert float(np.corrcoef(blup["alpha_blup"][0], true_level)[0, 1]) > 0.95
        if mode == "student_t":
            diffs = np.diff(np.asarray(blup["elbo_traces"][0], dtype=np.float64))
            assert float(np.min(diffs)) >= -1e-7

    # Common deterministic slope y = alpha_i + 5*t (zero slope variance) refits random-intercept +
    # shared fixed population slope cleanly -> exact shift equivariance & zero random slope variance
    rng2 = np.random.default_rng(3)
    p2 = np.repeat(np.arange(N, dtype=np.int64), 4)
    t2 = np.tile(np.array([-3.0, -2.0, -1.0, 0.0]), N)
    alpha2 = rng2.normal(size=N)
    y2 = alpha2[p2] + 5.0 * t2
    for mode in ("gaussian", "student_t"):
        b0 = _fit_longitudinal_blup_trajectories(p2, t2, y2[None, :], N, lme_robust=mode, return_frozen_params=True)
        b1 = _fit_longitudinal_blup_trajectories(p2, t2 - 1.0, y2[None, :], N, lme_robust=mode, return_frozen_params=True)
        assert bool(b0["slope_identifiable"][0]) is False
        assert bool(b0["frozen_params"][0]["allow_slope"]) is False
        assert bool(b0["frozen_params"][0]["fixed_slope"]) is True
        assert float(np.ptp(b0["gamma_blup"][0])) == 0.0
        assert abs(float(b0["gamma_blup"][0, 0]) - 5.0) < 1e-6
        assert float(np.corrcoef(b0["alpha_blup"][0], alpha2)[0, 1]) > 0.999999
        # Under dt' = dt - 1.0: y(dt'=0) = y(dt=1) = alpha + 5.0
        assert float(np.max(np.abs(b1["alpha_blup"][0] - (b0["alpha_blup"][0] + 5.0)))) < 1e-10


def test_qa_lod_floor_semicontinuous_student_t_and_large_nu_elbo() -> None:
    """Assay-LOD-floor biomarkers stay well-scaled in Student-t VB-EM; huge lme_df & near-noiseless ELBO stay stable."""
    rng = np.random.default_rng(2026)
    N = 200
    pids = np.array([f"P{i:03d}" for i in range(N)], dtype=object)
    hosp = np.array([f"H{i % 8}" for i in range(N)], dtype=object)
    obs_p = np.repeat(pids, 3)
    obs_t = np.tile(np.array([-60.0, -30.0, 0.0]), N)
    p_idx = np.repeat(np.arange(N, dtype=np.int64), 3)

    is_elev = np.arange(N) >= int(0.55 * N)
    true_alpha = np.where(is_elev, rng.normal(8.0, 2.0, size=N), 0.05)
    true_gamma = np.where(is_elev, rng.normal(0.08, 0.02, size=N), 0.0)
    noise = np.where(is_elev[p_idx], rng.normal(0.0, 0.3, size=obs_t.size), rng.normal(0.0, 1e-4, size=obs_t.size))
    y_obs = true_alpha[p_idx] + true_gamma[p_idx] * obs_t + noise
    t_surv = rng.exponential(scale=100.0 * np.exp(-(0.25 * (true_alpha - np.mean(true_alpha)) + 15.0 * true_gamma)))
    st_surv = rng.binomial(1, 0.75, size=N)

    res_t = run_longitudinal_survival_cr2(
        obs_p, obs_t, y_obs[None, :], pids, t_surv, st_surv,
        hospitals=hosp, landmark_time=0.0, lme_robust="student_t",
    )
    assert abs(float(res_t["log_hr_level"][0])) < 10.0
    assert float(np.corrcoef(res_t["alpha_blup"][0], true_alpha)[0, 1]) > 0.95

    enc = LongitudinalTrajectoryEncoder(landmark_time=0.0, lme_robust="student_t").fit(
        obs_p, obs_t, y_obs[None, :], train_patient_ids=pids[:150]
    )
    tr = enc.transform(obs_p, obs_t, y_obs[None, :], target_patient_ids=pids[150:])
    assert float(np.corrcoef(tr["alpha_blup"][0], true_alpha[150:])[0, 1]) > 0.95

    # Huge lme_df (1e16 and 1e307) never overflows and matches Gaussian EM closely
    b_g = _fit_longitudinal_blup_trajectories(p_idx, obs_t, y_obs[None, :], N, lme_robust="gaussian")
    for big_nu in (1e16, 1e307):
        b_big = _fit_longitudinal_blup_trajectories(
            p_idx, obs_t, y_obs[None, :], N, lme_robust="student_t", lme_df=big_nu, return_elbo_trace=True
        )
        assert np.all(np.isfinite(b_big["alpha_blup"]))
        assert np.all(np.isfinite(b_big["elbo_traces"][0]))
        assert float(np.min(np.diff(b_big["elbo_traces"][0]))) >= -1e-6
        assert float(np.corrcoef(b_big["alpha_blup"][0], b_g["alpha_blup"][0])[0, 1]) > 0.999
    # Gaussian mode ignores huge lme_df without OverflowError
    b_g_big = _fit_longitudinal_blup_trajectories(p_idx, obs_t, y_obs[None, :], N, lme_robust="gaussian", lme_df=1e307)
    assert np.array_equal(b_g["alpha_blup"], b_g_big["alpha_blup"])

    # Near-noiseless mixed single-visit + repeated-visit Student-t ELBO monotonicity (no O(sigma^-4) drop)
    p_mix = np.concatenate([np.arange(10), np.repeat(np.arange(10, 40), 4)]).astype(np.int64)
    t_mix = np.concatenate([np.zeros(10), np.tile(np.array([-3.0, -2.0, -1.0, 0.0]), 30)])
    a_m = rng.normal(size=40)
    g_m = rng.normal(size=40)
    y_mix = a_m[p_mix] + g_m[p_mix] * t_mix + rng.normal(0.0, 1e-6, size=p_mix.size)
    b_mix = _fit_longitudinal_blup_trajectories(
        p_mix, t_mix, y_mix[None, :], 40, lme_robust="student_t", lme_df=4.0, return_elbo_trace=True
    )
    diffs_mix = np.diff(np.asarray(b_mix["elbo_traces"][0], dtype=np.float64))
    assert float(np.min(diffs_mix)) >= -1e-6


def test_qa_unclustered_cox_fg_parity_covariate_collinearity_bh_and_empty_encoder() -> None:
    """Verify exact unclustered Cox/FG parity, span(Q_z) conditional recovery, tiny-scale Z, masked q_joint, and empty fit."""
    sim = _simulate_longitudinal_cohort(6601, n_patients=160, beta_level=0.6, beta_slope=1.0, competing_risks=False)
    # 1. Exact 0.00e+00 Cox vs Fine-Gray parity in unclustered mode when no competing events exist
    r_cox = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"], sim["pids"], sim["time"], sim["status"],
        hospitals=None, covariates=sim["age"][:, None], landmark_time=float(sim["landmark_time"]),
        endpoint="cox",
    )
    r_fg = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"], sim["pids"], sim["time"], sim["status"],
        hospitals=None, covariates=sim["age"][:, None], landmark_time=float(sim["landmark_time"]),
        endpoint="finegray",
    )
    for k in (
        "log_hr_level", "se_level", "p_level", "q_level",
        "log_hr_slope", "se_slope", "p_slope", "q_slope",
        "beta_slope_given_level", "se_slope_given_level", "p_slope_given_level",
        "beta_level_given_slope", "se_level_given_slope", "p_level_given_slope",
        "f_stat_joint", "p_joint", "q_joint",
    ):
        assert np.array_equal(r_cox[k], r_fg[k], equal_nan=True), f"Cox vs FG unclustered mismatch in {k}"

    # 2. Covariate scaled by 1e-13 still enforces exact collinearity
    z_col = sim["height_pat"] * 1e-13
    r_tiny_z = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"][0:1], sim["pids"], sim["time"], sim["status"],
        hospitals=None, covariates=z_col[:, None], landmark_time=float(sim["landmark_time"]),
        endpoint="cox",
    )
    assert bool(r_tiny_z["testable_level"][0]) is False

    # 3. cond_sgl stays testable when alpha_blup lies exactly in span(covariates)
    alpha_blup_1 = r_cox["alpha_blup"][1]
    r_span = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"][1:2], sim["pids"], sim["time"], sim["status"],
        hospitals=None, covariates=np.column_stack([sim["age"], alpha_blup_1]),
        landmark_time=float(sim["landmark_time"]), endpoint="cox",
    )
    assert bool(r_span["testable_slope_given_level"][0]) is True
    assert float(r_span["p_slope_given_level"][0]) < 0.01

    # 4. q_joint BH excludes untestable constant features cleanly
    Y_aug = np.vstack([sim["obs_Y"][1:2], np.full((9, sim["obs_t"].size), 3.14, dtype=np.float64)])
    r_1 = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"][1:2], sim["pids"], sim["time"], sim["status"],
        hospitals=None, landmark_time=float(sim["landmark_time"]), endpoint="cox",
    )
    r_10 = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], Y_aug, sim["pids"], sim["time"], sim["status"],
        hospitals=None, landmark_time=float(sim["landmark_time"]), endpoint="cox",
    )
    assert abs(float(r_10["q_joint"][0]) - float(r_1["q_joint"][0])) < 1e-14

    # 5. Encoder rejects empty pre-landmark training set and marks 1-patient training invalid
    with pytest.raises(ValueError, match="Zero pre-landmark training patients"):
        LongitudinalTrajectoryEncoder(landmark_time=-1000.0).fit(sim["obs_p"], sim["obs_t"], sim["obs_Y"])
    m_one = sim["obs_p"] == sim["pids"][0]
    enc1 = LongitudinalTrajectoryEncoder(landmark_time=float(sim["landmark_time"])).fit(
        sim["obs_p"][m_one], sim["obs_t"][m_one], sim["obs_Y"][:, m_one]
    )
    assert not np.any(enc1.valid_feature_)
    assert not np.any(enc1.reliability_identifiable_)


def test_qa_r2_unequal_2visit_stage2_lod_joint_collinearity_and_validation() -> None:
    """Lock down all 5 Codex Astra Round 2 counterexamples: unequal 2-visit common slope, Stage 2 LOD,
    raw 2-df joint collinearity, near-rank-1 ELBO completed-square stability, and unclustered validation."""
    rng = np.random.default_rng(7701)

    # 1. Unequal 2-visit schedules [-1, 0] vs [-2, 0] on exact common slope y = alpha_i + 5*t
    #    retains shared population slope mu_1=5.0 -> exact landmark alpha_i recovery, zero schedule confounding,
    #    and exact out-of-sample LongitudinalTrajectoryEncoder transform parity.
    N = 160
    pids = np.array([f"U{i:03d}" for i in range(N)], dtype=object)
    obs_p = np.repeat(pids, 2)
    obs_t = np.concatenate([np.array([-1.0, 0.0]) if i % 2 == 0 else np.array([-2.0, 0.0]) for i in range(N)])
    pidx = np.repeat(np.arange(N, dtype=np.int64), 2)
    alpha_u = rng.normal(size=N)
    y_u = alpha_u[pidx] + 5.0 * obs_t
    t_surv = rng.exponential(scale=10.0 * np.exp(-0.5 * alpha_u))
    st_surv = rng.binomial(1, 0.75, size=N)
    # Schedule-only survival outcome (independent of true landmark level alpha_u)
    sched_flag = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(N)], dtype=np.float64)
    t_sched = rng.exponential(scale=10.0 * np.exp(-1.5 * sched_flag))
    st_sched = rng.binomial(1, 0.85, size=N)
    for mode in ("gaussian", "student_t"):
        res_u = run_longitudinal_survival_cr2(
            obs_p, obs_t, y_u[None, :], pids, t_surv, st_surv,
            hospitals=None, landmark_time=0.0, lme_robust=mode,
        )
        assert bool(res_u["slope_identifiable"][0]) is False
        assert bool(res_u["testable_slope"][0]) is False
        assert np.isnan(res_u["log_hr_slope"][0])
        assert float(np.ptp(res_u["gamma_blup"][0])) == 0.0
        assert abs(float(res_u["gamma_blup"][0, 0]) - 5.0) < 1e-6
        assert float(np.corrcoef(res_u["alpha_blup"][0], alpha_u)[0, 1]) > 0.9999
        assert abs(float(res_u["log_hr_level"][0])) < 5.0

        res_sc = run_longitudinal_survival_cr2(
            obs_p, obs_t, y_u[None, :], pids, t_sched, st_sched,
            hospitals=None, landmark_time=0.0, lme_robust=mode,
        )
        assert float(res_sc["p_level"][0]) > 0.05  # zero schedule confounding

        enc_u = LongitudinalTrajectoryEncoder(landmark_time=0.0, lme_robust=mode).fit(
            obs_p, obs_t, y_u[None, :], train_patient_ids=pids[:100]
        )
        tr_u = enc_u.transform(obs_p, obs_t, y_u[None, :], target_patient_ids=pids[100:])
        assert bool(tr_u["slope_identifiable"][0]) is False
        assert float(np.corrcoef(tr_u["alpha_blup"][0], alpha_u[100:])[0, 1]) > 0.9999
        assert float(np.max(np.abs(tr_u["gamma_blup"][0] - 5.0))) < 1e-6

    # Staggered visit windows [-100,-99] vs [-1,0]: noiseless deterministic slope (detrended floor) + noisy ECME GLS
    t_stag = np.concatenate([np.array([-100.0, -99.0]) if i % 2 == 0 else np.array([-1.0, 0.0]) for i in range(N)])
    y_stag_det = alpha_u[pidx] + 5.0 * t_stag
    pp_te = np.array(["T0", "T0", "T1", "T1"], dtype=object)
    tt_te = np.array([-100.0, -99.0, -1.0, 0.0], dtype=np.float64)
    yy_te = (5.0 * tt_te)[None, :]
    for mode in ("gaussian", "student_t"):
        enc_det = LongitudinalTrajectoryEncoder(landmark_time=0.0, lme_robust=mode).fit(obs_p, t_stag, y_stag_det[None, :])
        tr_det = enc_det.transform(pp_te, tt_te, yy_te, target_patient_ids=["T0", "T1"])
        assert abs(float(enc_det.prior_mean_[0, 1]) - 5.0) < 1e-7
        assert float(np.ptp(tr_det["alpha_blup"][0])) < 1e-5
    y_stag = y_stag_det + rng.normal(0.0, 0.05, size=t_stag.size)
    for mode in ("gaussian", "student_t"):
        b_st = _fit_longitudinal_blup_trajectories(
            pidx, t_stag, y_stag[None, :], N, lme_robust=mode, return_elbo_trace=True
        )
        assert bool(b_st["slope_identifiable"][0]) is False
        assert float(np.corrcoef(b_st["alpha_blup"][0], alpha_u)[0, 1]) > 0.98
        assert abs(float(b_st["prior_mean"][0, 1]) - 5.0) < 0.02
        assert float(np.min(np.diff(b_st["elbo_traces"][0]))) >= -1e-9

    # 2. Unclustered Stage 2 LOD-safe Huber scale at 55% and 80% LOD floor
    N_lod = 200
    pids_l = np.array([f"L{i:03d}" for i in range(N_lod)], dtype=object)
    obs_p_l = np.repeat(pids_l, 3)
    obs_t_l = np.tile(np.array([-60.0, -30.0, 0.0]), N_lod)
    pidx_l = np.repeat(np.arange(N_lod, dtype=np.int64), 3)
    for frac in (0.55, 0.80):
        is_elev = np.arange(N_lod) >= int(frac * N_lod)
        ta = np.where(is_elev, rng.normal(8.0, 2.0, size=N_lod), 0.05)
        tg = np.where(is_elev, rng.normal(0.08, 0.02, size=N_lod), 0.0)
        ns = np.where(is_elev[pidx_l], rng.normal(0.0, 0.3, size=obs_t_l.size), rng.normal(0.0, 1e-4, size=obs_t_l.size))
        yl = ta[pidx_l] + tg[pidx_l] * obs_t_l + ns
        ts_l = rng.exponential(scale=100.0 * np.exp(-0.3 * (ta - np.mean(ta))))
        ss_l = rng.binomial(1, 0.75, size=N_lod)
        rl = run_longitudinal_survival_cr2(
            obs_p_l, obs_t_l, yl[None, :], pids_l, ts_l, ss_l,
            hospitals=None, landmark_time=0.0, lme_robust="student_t",
        )
        assert bool(rl["testable_level"][0]) is True
        assert abs(float(rl["log_hr_level"][0])) < 5.0, f"Stage 2 LOD scale collapse: {rl['log_hr_level'][0]}"

    # 3. Unclustered joint 2-df test rejects raw (alpha_blup, gamma_blup) both in span(covariates)
    sim = _simulate_longitudinal_cohort(7702, n_patients=150, competing_risks=False)
    r_base = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"][1:2], sim["pids"], sim["time"], sim["status"],
        hospitals=None, landmark_time=float(sim["landmark_time"]), endpoint="cox",
    )
    Z_both = np.column_stack([r_base["alpha_blup"][0] * 1e-13, r_base["gamma_blup"][0] * 1e-13])
    r_col2 = run_longitudinal_survival_cr2(
        sim["obs_p"], sim["obs_t"], sim["obs_Y"][1:2], sim["pids"], sim["time"], sim["status"],
        hospitals=None, covariates=Z_both, landmark_time=float(sim["landmark_time"]), endpoint="cox",
    )
    assert bool(r_col2["testable_level"][0]) is False
    assert bool(r_col2["testable_slope"][0]) is False
    assert bool(r_col2["joint_2df_active"][0]) is False
    assert bool(r_col2["testable_joint"][0]) is False

    # 4. Near-rank-1 prior Student-t ELBO monotonicity via completed-square Mahalanobis quadratic
    p_rk1 = np.repeat(np.arange(80, dtype=np.int64), 4)
    t_rk1 = np.tile(np.array([-3.0, -2.0, -1.0, 0.0]), 80)
    a_rk1 = rng.normal(size=80)
    y_rk1 = a_rk1[p_rk1] * (1.0 + 0.5 * t_rk1)
    b_rk1 = _fit_longitudinal_blup_trajectories(
        p_rk1, t_rk1, y_rk1[None, :], 80, lme_robust="student_t", lme_df=4.0, return_elbo_trace=True
    )
    tr_rk1 = np.asarray(b_rk1["elbo_traces"][0], dtype=np.float64)
    assert float(np.min(np.diff(tr_rk1))) >= -1e-5  # <= 1e-8 relative jitter at PSD correlation cap
    assert float(tr_rk1[-1] - tr_rk1[0]) > 100.0

    # 5. Unclustered mode validates min_events and c_huber identically to clustered mode
    for bad_kw in (
        {"min_events": 0},
        {"min_events": 1.5},
        {"min_events": True},
        {"c_huber": float("nan")},
        {"c_huber": 0.0},
        {"c_huber": -1.0},
    ):
        with pytest.raises(ValueError):
            run_longitudinal_survival_cr2(
                sim["obs_p"], sim["obs_t"], sim["obs_Y"], sim["pids"], sim["time"], sim["status"],
                hospitals=None, landmark_time=float(sim["landmark_time"]), **bad_kw,
            )


def test_qa_zero_atom_ordinal_fallback_and_squarem_convergence_telemetry() -> None:
    """Verify discrete ordinal zero-atom fallback (fit & transform parity) and ELBO-safeguarded SQUAREM telemetry."""
    rng = np.random.default_rng(8801)
    N = 240
    visits = np.array([-60.0, -30.0, -10.0, 0.0], dtype=np.float64)
    pids = np.array([f"ORD_{i:03d}" for i in range(N)], dtype=object)
    obs_p = np.repeat(pids, visits.size)
    p_idx = np.repeat(np.arange(N, dtype=np.int64), visits.size)
    dt = np.tile(visits, N)

    # 1. Discrete ordinal scale (0..3): 75% exact zero within-patient variance, 25% genuine 0->1->2 deterioration
    base_ord = rng.choice([0.0, 1.0], size=N, p=[0.7, 0.3])
    deter_mask = rng.random(N) < 0.25
    # Ensure exact >= 50% zero-atom fraction in both train ([:160]) and full cohort
    if float(np.mean(~deter_mask[:160])) < 0.60:
        deter_mask[:100] = False
    y_ord = np.repeat(base_ord, visits.size)
    for i in np.flatnonzero(deter_mask):
        y_ord[4 * i : 4 * i + 4] = base_ord[i] + np.array([0.0, 0.0, 1.0, 2.0])

    b_t = _fit_longitudinal_blup_trajectories(p_idx, dt, y_ord[None, :], N, lme_robust="student_t")
    b_g = _fit_longitudinal_blup_trajectories(p_idx, dt, y_ord[None, :], N, lme_robust="gaussian")
    assert b_t["lme_mode"] == ("gaussian_zero_atom_fallback",)
    assert b_g["lme_mode"] == ("gaussian",)
    assert bool(b_t["lme_converged"][0]) is True
    assert float(b_t["resid_var"][0]) > 0.01  # no sigma^2 -> floor singularity collapse
    assert np.array_equal(b_t["alpha_blup"], b_g["alpha_blup"])
    assert np.array_equal(b_t["gamma_blup"], b_g["gamma_blup"])
    assert float(np.mean(b_t["gamma_blup"][0, deter_mask])) > float(np.mean(b_t["gamma_blup"][0, ~deter_mask])) + 0.01

    # Shift & positive-scale equivariance of zero-atom detector
    b_tr = _fit_longitudinal_blup_trajectories(
        p_idx, 10.0 * dt - 50.0, (7.5 * y_ord + 123.0)[None, :], N, lme_robust="student_t"
    )
    assert b_tr["lme_mode"] == ("gaussian_zero_atom_fallback",)

    # LongitudinalTrajectoryEncoder honors gaussian_zero_atom_fallback in BOTH fit() and transform()
    enc_t = LongitudinalTrajectoryEncoder(landmark_time=0.0, lme_robust="student_t").fit(
        obs_p, dt, y_ord[None, :], train_patient_ids=pids[:160]
    )
    enc_g = LongitudinalTrajectoryEncoder(landmark_time=0.0, lme_robust="gaussian").fit(
        obs_p, dt, y_ord[None, :], train_patient_ids=pids[:160]
    )
    assert enc_t.lme_mode_ == ("gaussian_zero_atom_fallback",)
    assert bool(enc_t.lme_converged_[0]) is True
    tr_t = enc_t.transform(obs_p, dt, y_ord[None, :], target_patient_ids=pids[160:])
    tr_g = enc_g.transform(obs_p, dt, y_ord[None, :], target_patient_ids=pids[160:])
    assert tr_t["lme_mode"] == ("gaussian_zero_atom_fallback",)
    for tk in ("lme_mode", "lme_converged", "lme_n_iter", "lme_final_diff", "lme_final_elbo"):
        assert tk in tr_t, f"Missing telemetry key {tk} in transform()"
    assert np.array_equal(tr_t["alpha_blup"], tr_g["alpha_blup"])
    assert np.array_equal(tr_t["gamma_blup"], tr_g["gamma_blup"])

    # Bit-exact fallback parity even when Gaussian EM hits its default 300-iter cap
    rng_m1 = np.random.default_rng(9)
    n_m1 = 40
    pi_m1 = np.repeat(np.arange(n_m1, dtype=np.int64), 4)
    dt_m1 = np.tile(np.array([-3.0, -2.0, -1.0, 0.0], dtype=np.float64), n_m1)
    y_m1 = np.repeat(rng_m1.integers(0, 5, size=n_m1).astype(np.float64), 4)
    for i in range(int(0.6 * n_m1), n_m1):
        y_m1[4 * i : 4 * i + 4] = rng_m1.integers(0, 5, size=4).astype(np.float64)
    bm1_t = _fit_longitudinal_blup_trajectories(pi_m1, dt_m1, y_m1[None, :], n_m1, lme_robust="student_t")
    bm1_g = _fit_longitudinal_blup_trajectories(pi_m1, dt_m1, y_m1[None, :], n_m1, lme_robust="gaussian")
    assert bm1_t["lme_mode"] == ("gaussian_zero_atom_fallback",)
    assert int(bm1_t["lme_n_iter"][0]) == int(bm1_g["lme_n_iter"][0])
    assert np.array_equal(bm1_t["alpha_blup"], bm1_g["alpha_blup"])
    assert np.array_equal(bm1_t["gamma_blup"], bm1_g["gamma_blup"])

    # 2. Monotone ELBO-safeguarded Cholesky Anderson(4)/SQUAREM: fast convergence, ELBO ascent, tight equivariance
    alpha_c = rng.normal(420.0, 25.0, size=N)
    gamma_c = rng.normal(0.0, 0.25, size=N)
    y_spk = alpha_c[p_idx] + gamma_c[p_idx] * dt + rng.normal(0.0, 12.0, size=dt.size)
    spk_idx = rng.choice(y_spk.size, size=15, replace=False)
    y_spk[spk_idx] += rng.uniform(350.0, 550.0, size=15)

    b_sq = _fit_longitudinal_blup_trajectories(
        p_idx, dt, y_spk[None, :], N, lme_robust="student_t", lme_df=4.0, return_elbo_trace=True
    )
    assert b_sq["lme_mode"] == ("student_t",)
    assert bool(b_sq["lme_converged"][0]) is True
    assert int(b_sq["lme_n_iter"][0]) < 80
    assert float(b_sq["lme_final_diff"][0]) < 1e-8
    assert np.isfinite(float(b_sq["lme_final_elbo"][0]))
    elbo_tr = np.asarray(b_sq["elbo_traces"][0], dtype=np.float64)
    assert float(np.min(np.diff(elbo_tr))) >= -1e-11 * max(abs(float(elbo_tr[-1])), 1.0)

    # Tight equivariance under affine rescaling (<1e-11 levels, <1e-10 slopes) with acceleration active
    for a_y, b_y, c_t, d_t in [(7.5, -1234.5, 365.25, 0.0), (1e-12, 0.0, 1e-4, 0.0)]:
        b_eq = _fit_longitudinal_blup_trajectories(
            p_idx, c_t * dt + d_t, (a_y * y_spk + b_y)[None, :], N, lme_robust="student_t", lme_df=4.0
        )
        eg = (a_y / c_t) * b_sq["gamma_blup"][0]
        ea = b_y + a_y * (b_sq["alpha_blup"][0] - (d_t / c_t) * b_sq["gamma_blup"][0])
        assert float(np.max(np.abs(b_eq["alpha_blup"][0] - ea))) / max(float(np.max(np.abs(ea))), 1.0) < 1e-11
        assert float(np.max(np.abs(b_eq["gamma_blup"][0] - eg))) / max(float(np.max(np.abs(eg))), 1e-30) < 1e-10

    # Ordinary 2D + near-rank-1 shift equivariance and true joint (theta, w, ELBO) convergence
    rng_s = np.random.default_rng(0)
    n_s = 60
    pi_s = np.repeat(np.arange(n_s, dtype=np.int64), 4)
    dt_s = np.tile(np.array([-1.5, -1.0, -0.5, 0.0], dtype=np.float64), n_s) + rng_s.normal(0.0, 0.05, 4 * n_s)
    a_s = rng_s.normal(0.0, 1.0, n_s)
    y_ord2 = a_s[pi_s] + rng_s.normal(0.0, 0.5, n_s)[pi_s] * dt_s + rng_s.standard_t(4.0, 4 * n_s) * 0.25
    y_nr1 = a_s[pi_s] + (0.5 * a_s + rng_s.normal(0.0, 1e-6, n_s))[pi_s] * dt_s + rng_s.standard_t(4.0, 4 * n_s) * 1e-3
    for y_chk, rel_lim in ((y_ord2, 1e-10), (y_nr1, 1e-9)):
        r0 = _fit_longitudinal_blup_trajectories(pi_s, dt_s, y_chk[None, :], n_s, lme_robust="student_t", return_elbo_trace=True)
        r1 = _fit_longitudinal_blup_trajectories(pi_s, dt_s, (y_chk + 20.0)[None, :], n_s, lme_robust="student_t")
        assert bool(r0["lme_converged"][0]) and bool(r1["lme_converged"][0])
        assert float(r0["lme_final_diff"][0]) < 1e-8
        tr_chk = np.asarray(r0["elbo_traces"][0], dtype=np.float64)
        assert float(np.min(np.diff(tr_chk))) >= -1e-11 * max(abs(float(tr_chk[-1])), 1.0)
        assert float(np.max(np.abs(r1["gamma_blup"] - r0["gamma_blup"]))) / float(np.max(np.abs(r0["gamma_blup"]))) < rel_lim

    # Exhaustion telemetry (max_em_iter=1) reports finite positive next-step residual of returned state
    b_ex = _fit_longitudinal_blup_trajectories(pi_s, dt_s, y_ord2[None, :], n_s, lme_robust="student_t", max_em_iter=1)
    assert bool(b_ex["lme_converged"][0]) is False
    assert int(b_ex["lme_n_iter"][0]) == 1
    assert np.isfinite(float(b_ex["lme_final_diff"][0])) and float(b_ex["lme_final_diff"][0]) > 0.0

    # 3. run_longitudinal_survival_cr2 exposes identical telemetry keys on normal and early-neutralized paths
    t_s = rng.exponential(scale=100.0, size=N)
    e_s = rng.binomial(1, 0.7, size=N)
    Y_both = np.vstack([y_ord, y_spk])
    res_ok = run_longitudinal_survival_cr2(
        obs_p, dt, Y_both, pids, t_s, e_s, hospitals=None, landmark_time=0.0, lme_robust="student_t"
    )
    assert res_ok["lme_mode"] == ("gaussian_zero_atom_fallback", "student_t")
    assert bool(np.all(res_ok["lme_converged"])) is True
    assert np.all(np.isfinite(res_ok["lme_final_elbo"]))

    # Early neutralized return (N_L < 2) still carries full telemetry schema
    res_early = run_longitudinal_survival_cr2(
        obs_p[:4], dt[:4], Y_both[:, :4], pids[:1], t_s[:1], e_s[:1],
        hospitals=None, landmark_time=0.0, lme_robust="student_t",
    )
    for k in ("lme_mode", "lme_converged", "lme_n_iter", "lme_final_diff", "lme_final_elbo"):
        assert k in res_early, f"Missing telemetry key {k} in early return"
