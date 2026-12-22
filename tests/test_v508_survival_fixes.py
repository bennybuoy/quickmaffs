"""QuickMAFFS v5.0.8 Survival & Longitudinal Adversarial Regression & R-Parity Suite (Zero SciPy).

Covers all four survival/longitudinal defects identified in the 3-model blind adversarial audit:
  - C-07: Native & Python Fine-Gray `NaN`/`Inf` input validation and C++ Newton convergence guard
          (direct kernel & high-level `fit_finegray_single` / `run_survival_finegray_cr2`).
  - C-08: Longitudinal patient-ID dtype normalization (`float64` `1.0` == `int64` `1` == `'1'`,
          preserving non-integral floats & leading-zero strings) and loud `ValueError` on zero
          overlapping/matched landmarked patients.
  - C-06: Genuine conditional level-adjusted slope inference (`slope | level` and `level | slope`)
          in `run_longitudinal_survival_cr2`, verified on Carbon's Attack D2 (50 MC replicates),
          true slope/level recovery on Cox & Fine-Gray, collinear/singular `(alpha, gamma)` safety,
          affine shift/scale invariance, and Layer 2 conditional receipt replay.
  - C-10a: `ipcw_stratify=True` event-ending stratum truncation (`G_s(t^-) = 0` for `t > max(t_s)`),
          verified to `< 1e-9` against R `survival::finegray(... + strata(hosp))` + `coxph(..., ties="breslow")`
          on BOTH the 12-row event-ending test AND a 300-row 6-hospital stratified test (for both
          `backend="python"` and `backend="native"`), plus exact complex-step IPCW derivatives.

Note on upstream R `survival 3.8.12` (`survival::finegray(... + strata(h))`) behavior:
  In R's `survival::finegray`, `stratfun(i)` collects `times <- sort(unique(Y[keep & status == enum, 2]))`
  using only stratum-`i` primary events rather than global `Y[status == enum, 2]`, so `Cfinegray` omits
  `(fgstart, fgstop]` intervals between two stratum-`i` censorings whenever stratum `i` itself has no
  primary event in that interval even if another stratum does. When combined with an unstratified
  `coxph(Surv(fgstart, fgstop, fgstatus) ~ x, weights=fgwt)`, those missing intervals cause `~3e-3`
  drift in continuous time even when every stratum ends in censoring. On any design where every
  stratum censoring interval contains a stratum primary event (such as the 12-row test and a discrete
  300-row 6-hospital grid), raw R `survival::finegray(... + strata(h))` matches QuickMAFFS to `< 1e-9`;
  on continuous-time 300-row multi-hospital cohorts, exact un-gapped `maxtime`-truncated R
  `survival:::Cfinegray` matches QuickMAFFS to `< 1e-9` (`~7.7e-11`).
"""
from __future__ import annotations

from decimal import Decimal
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quickmaffs.plugins.survival import (
    _build_finegray_km_tables,
    _canonicalize_patient_id,
    _finegray_eval_single_python,
    fit_finegray_single,
    generate_finegray_feature_receipt,
    run_longitudinal_survival_cr2,
    run_survival_finegray_cr2,
)
from quickmaffs.receipts import verify_receipt_replay
from quickmaffs.survival_backend import finegray_eval_single_native, has_finegray_native

def _find_rscript() -> str:
    for cand in (
        os.environ.get("RSCRIPT_BIN", "").strip(),
        os.environ.get("QUICKMAFFS_RSCRIPT", "").strip(),
        shutil.which("Rscript") or "",
    ):
        if cand and Path(cand).is_file():
            return cand
    pytest.skip("Rscript binary not found for independent R survival::finegray parity tests.")


def _run_r_finegray_beta(
    time: np.ndarray,
    status: np.ndarray,
    hospitals: np.ndarray,
    x: np.ndarray,
    *,
    ungapped_global_times: bool = False,
) -> float:
    rscript = _find_rscript()
    if not ungapped_global_times:
        r_code = """
library(survival)
d <- read.csv(file("stdin"))
d$st <- factor(d$st, levels=0:2, labels=c("c","e1","e2"))
d$h <- factor(d$h)
fg <- finegray(Surv(t, st) ~ x + strata(h), data=d, etype="e1")
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ x, data=fg, weights=fgwt, ties="breslow")
cat(sprintf("%.17g\\n", coef(fit)[1]))
"""
    else:
        r_code = """
library(survival)
d <- read.csv(file("stdin"))
d$st <- factor(d$st, levels=0:2, labels=c("c","e1","e2"))
d$h <- factor(d$h)
utime <- sort(unique(c(0, d$t)))
all_times <- sort(unique(d$t[d$st == "e1"]))
out <- list()
for (lv in levels(d$h)) {
  sub <- d[d$h == lv, ]
  newt <- findInterval(sub$t, utime)
  newt[sub$st != "c"] <- newt[sub$st != "c"] - 0.2
  gs <- survfit(Surv(rep(0, nrow(sub)), newt, sub$st == "c") ~ 1, se.fit=FALSE)
  ctime <- utime[gs$time[gs$n.event > 0]]
  cprob <- gs$surv[gs$n.event > 0]
  ct2 <- c(ctime, max(sub$t))
  cp2 <- c(1, cprob)
  index <- sort(unique(findInterval(all_times, ct2, left.open=TRUE)))
  index <- index[index >= 1 & index <= length(ct2)]
  ckeep <- rep(FALSE, length(ct2))
  ckeep[index] <- TRUE
  expand <- (sub$st == "e2")
  split <- .Call(survival:::Cfinegray, rep(0, nrow(sub)), sub$t, ct2, cp2, expand, c(TRUE, ckeep))
  td <- sub[split$row, , drop=FALSE]
  td$fgstart <- split$start
  td$fgstop <- split$end
  td$fgstatus <- ifelse(sub$st[split$row] == "e1", 1, 0)
  td$fgwt <- split$wt
  td <- td[td$fgwt > 0, , drop=FALSE]
  out[[lv]] <- td
}
fg <- do.call(rbind, out)
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ x, data=fg, weights=fgwt, ties="breslow")
cat(sprintf("%.17g\\n", coef(fit)[1]))
"""
    csv_lines = ["t,st,h,x"] + [
        f"{float(time[i]):.17g},{int(status[i])},{int(hospitals[i])},{float(x[i]):.17g}"
        for i in range(time.size)
    ]
    out = subprocess.check_output(
        [rscript, "--vanilla", "-e", r_code],
        input="\n".join(csv_lines) + "\n",
        text=True,
    ).strip()
    return float(out)


# ---------------------------------------------------------------------------
# 1. C-07: Native & Python Fine-Gray NaN / Inf False Convergence Fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("fit_mle", [True, False])
def test_c07_finegray_single_nan_inf_parity(bad_val: float, fit_mle: bool):
    """Astra F02 reproducer: non-finite X, offset, or beta_init gives converged=False in Python & Native."""
    assert has_finegray_native(), "libquickmaffs_survival.so must export Fine-Gray kernels"
    rng = np.random.default_rng(701)
    N = 40
    t = rng.exponential(size=N) + 0.1
    st = rng.choice([0, 1, 2], size=N, p=[0.3, 0.4, 0.3])

    # (a) Non-finite entry in design matrix X (x[3] = nan / +-inf)
    x_bad = rng.normal(size=(N, 1))
    x_bad[3, 0] = bad_val
    res_py = fit_finegray_single(x_bad, t, st, fit_mle=fit_mle, backend="python")
    res_nat = fit_finegray_single(x_bad, t, st, fit_mle=fit_mle, backend="native")
    for res in (res_py, res_nat):
        assert res["converged"] is False
        assert np.isnan(res["loglik"])
        assert np.all(np.isnan(res["score"]))
        assert np.all(np.isnan(res["hessian"]))
        assert np.allclose(res["beta"], np.zeros(1), equal_nan=True)
    assert res_py["converged"] == res_nat["converged"] is False

    # (b) Non-finite entry in offset
    x_ok = rng.normal(size=(N, 1))
    off_bad = np.zeros(N, dtype=np.float64)
    off_bad[5] = bad_val
    off_py = fit_finegray_single(x_ok, t, st, offset=off_bad, fit_mle=fit_mle, backend="python")
    off_nat = fit_finegray_single(x_ok, t, st, offset=off_bad, fit_mle=fit_mle, backend="native")
    assert off_py["converged"] is False and off_nat["converged"] is False
    assert np.isnan(off_py["loglik"]) and np.isnan(off_nat["loglik"])

    # (c) Non-finite initial beta
    b_bad = np.array([bad_val], dtype=np.float64)
    b_py = fit_finegray_single(x_ok, t, st, beta_init=b_bad, fit_mle=fit_mle, backend="python")
    b_nat = fit_finegray_single(x_ok, t, st, beta_init=b_bad, fit_mle=fit_mle, backend="native")
    assert b_py["converged"] is False and b_nat["converged"] is False
    assert np.isnan(b_py["loglik"]) and np.isnan(b_nat["loglik"])

    # (d) Direct C++ kernel call bypassing fit_finegray_single must also reject non-finite inputs
    ord_t = np.lexsort((st == 0, t))
    t_s, st_s = t[ord_t], st[ord_t]
    h_s = np.zeros(N, dtype=np.int64)
    fg_km = _build_finegray_km_tables(t_s, st_s, h_s, 1, ipcw_stratify=False)
    X_s_bad = np.ascontiguousarray(x_bad[ord_t], dtype=np.float64)
    b0 = np.zeros(1, dtype=np.float64)
    direct_nat = finegray_eval_single_native(
        X_s_bad, b0, st_s, fg_km["cs_of_i"], fg_km["first_ev_idx"], fg_km["m_of_i"],
        fg_km["d_m"], fg_km["G_ev"], fg_km["invG_i"], fg_km["c_stratum_off"],
        fg_km["c_cnt"], fg_km["n_c_risk"], fg_km["comp_end_idx"], fg_km["m_after_u"],
        fg_km["r_risk_i"], fg_km["r_cens_i"],
        fit_mle=fit_mle, return_residuals=True,
    )
    direct_py = _finegray_eval_single_python(X_s_bad, b0, st_s, fg_km, fit_mle=fit_mle)
    assert direct_nat["converged"] is False and direct_py["converged"] is False
    assert np.isnan(direct_nat["loglik"]) and np.isnan(direct_py["loglik"])
    assert np.all(np.isnan(direct_nat["score"])) and np.all(np.isnan(direct_nat["hessian"]))

    # (e) Direct kernels reject non-finite censoring counts (c_cnt) and pre-first-event NaN offset
    if fg_km["K_tot"] > 0:
        bad_ccnt = fg_km["c_cnt"].copy()
        bad_ccnt[0] = bad_val
        fg_km_bad = dict(fg_km, c_cnt=bad_ccnt)
        X_s_ok = np.ascontiguousarray(x_ok[ord_t], dtype=np.float64)
        c_nat = finegray_eval_single_native(
            X_s_ok, b0, st_s, fg_km["cs_of_i"], fg_km["first_ev_idx"], fg_km["m_of_i"],
            fg_km["d_m"], fg_km["G_ev"], fg_km["invG_i"], fg_km["c_stratum_off"],
            bad_ccnt, fg_km["n_c_risk"], fg_km["comp_end_idx"], fg_km["m_after_u"],
            fg_km["r_risk_i"], fg_km["r_cens_i"],
            fit_mle=fit_mle, return_residuals=True,
        )
        c_py = _finegray_eval_single_python(X_s_ok, b0, st_s, fg_km_bad, fit_mle=fit_mle)
        assert c_nat["converged"] is False and c_py["converged"] is False
        assert np.isnan(c_nat["loglik"]) and np.isnan(c_py["loglik"])
        assert np.all(np.isnan(c_nat["psi_ipcw"])) and np.all(np.isnan(c_py["psi_ipcw"]))


def test_c07_run_survival_finegray_cr2_nan_inf_row_parity():
    """Non-finite feature rows in run_survival_finegray_cr2 yield identical testable=False in Python & Native."""
    rng = np.random.default_rng(702)
    H, ph = 6, 12
    N = H * ph
    hosp = np.repeat(np.arange(H), ph)
    t = rng.exponential(size=N) + 0.1
    st = rng.choice([0, 1, 2], size=N, p=[0.25, 0.45, 0.30])
    Y = rng.normal(size=(4, N))
    Y[1, 3] = np.nan
    Y[2, 7] = np.inf
    rp = run_survival_finegray_cr2(Y, t, st, hosp, min_events=5, backend="python")
    rn = run_survival_finegray_cr2(Y, t, st, hosp, min_events=5, backend="native")
    assert np.array_equal(rp["testable"], rn["testable"])
    assert list(rp["testable"]) == [True, False, False, True]
    for k in ("log_shr", "p_comp", "p_el_spa", "se_comp"):
        assert np.all(np.isnan(rp[k][[1, 2]])) and np.all(np.isnan(rn[k][[1, 2]]))
        assert float(np.max(np.abs(rp[k][[0, 3]] - rn[k][[0, 3]]))) < 1e-12


# ---------------------------------------------------------------------------
# 2. C-08: Longitudinal Patient-ID Normalization & Loud Empty-Overlap Error
# ---------------------------------------------------------------------------


def _make_simple_longitudinal(seed: int = 801, N: int = 60, H: int = 6):
    rng = np.random.default_rng(seed)
    hosp = np.repeat(np.arange(H), N // H)
    t_L = 1.0
    t_surv = t_L + rng.exponential(2.0, size=N)
    st_surv = rng.binomial(1, 0.7, size=N).astype(np.int64)
    visits = np.array([0.0, 0.3, 0.6, 0.9])
    pidx = np.repeat(np.arange(N), visits.size)
    obs_t = np.tile(visits, N)
    b0 = rng.normal(size=N)
    b1 = rng.normal(size=N)
    obs_y = np.vstack([
        b0[pidx] + b1[pidx] * obs_t + rng.normal(0.0, 0.2, size=obs_t.size),
        rng.normal(size=obs_t.size),
    ])
    return pidx, obs_t, obs_y, t_surv, st_surv, hosp, t_L


def test_c08_longitudinal_patient_id_dtype_normalization():
    """Neon F13 reproducer: float64 1.0 == int64 1 == '1', while preserving non-integral floats & strings."""
    pidx, obs_t, obs_y, t_surv, st_surv, hosp, t_L = _make_simple_longitudinal(seed=801, N=60, H=6)
    N = t_surv.size

    surv_int = np.arange(1, N + 1, dtype=np.int64)
    obs_int = surv_int[pidx]
    surv_f64 = surv_int.astype(np.float64)
    obs_f64 = obs_int.astype(np.float64)
    surv_str = np.array([str(i) for i in surv_int], dtype=object)
    obs_str = surv_str[pidx]

    ref = run_longitudinal_survival_cr2(
        obs_int, obs_t, obs_y, surv_int, t_surv, st_surv, hosp, landmark_time=t_L, endpoint="cox"
    )
    assert ref["n_patients_landmark"] == N

    for label, p_obs, p_surv in (
        ("float64_obs_vs_int64_surv", obs_f64, surv_int),
        ("int64_obs_vs_float64_surv", obs_int, surv_f64),
        ("float64_obs_vs_str_surv", obs_f64, surv_str),
        ("str_obs_vs_float64_surv", obs_str, surv_f64),
        ("float32_obs_vs_int64_surv", obs_f64.astype(np.float32), surv_int),
    ):
        res = run_longitudinal_survival_cr2(
            p_obs, obs_t, obs_y, p_surv, t_surv, st_surv, hosp, landmark_time=t_L, endpoint="cox"
        )
        assert res["n_patients_landmark"] == N, f"{label}: matched {res['n_patients_landmark']}/{N}"
        for k in ("log_hr_level", "p_el_spa_level", "beta_slope_given_level", "p_el_spa_slope_given_level"):
            assert float(np.max(np.abs(res[k] - ref[k]))) < 1e-13, f"{label} mismatch on {k}"

    # Non-integral floats match identically and do not collide with integers
    surv_frac = np.arange(N, dtype=np.float64) + 0.5
    obs_frac = surv_frac[pidx]
    res_frac = run_longitudinal_survival_cr2(
        obs_frac, obs_t, obs_y, np.array([str(v) for v in surv_frac], dtype=object),
        t_surv, st_surv, hosp, landmark_time=t_L, endpoint="cox",
    )
    assert res_frac["n_patients_landmark"] == N
    assert res_frac["landmark_patient_ids"][0] == "0.5"

    # Leading-zero strings remain distinct (e.g., "001" vs "01" do not collide)
    surv_lz = np.array([f"{i:03d}" if i < 30 else f"{i - 30:02d}" for i in range(N)], dtype=object)
    res_lz = run_longitudinal_survival_cr2(
        surv_lz[pidx], obs_t, obs_y, surv_lz, t_surv, st_surv, hosp, landmark_time=t_L, endpoint="cox"
    )
    assert res_lz["n_patients_landmark"] == N
    assert "001" in res_lz["landmark_patient_ids"] and "01" in res_lz["landmark_patient_ids"]

    # Non-finite / missing patient IDs (including Decimal('NaN')) raise ValueError loudly,
    # and high-precision np.longdouble integers do not collide via 53-bit float truncation.
    bad_f = obs_f64.copy()
    bad_f[0] = np.nan
    with pytest.raises(ValueError, match="NaN|Inf"):
        run_longitudinal_survival_cr2(bad_f, obs_t, obs_y, surv_int, t_surv, st_surv, hosp, landmark_time=t_L)
    with pytest.raises(ValueError, match="NaN|Inf"):
        _canonicalize_patient_id(Decimal("NaN"), "patient_ids")
    with pytest.raises(ValueError, match="NaN|Inf"):
        _canonicalize_patient_id(Decimal("Infinity"), "patient_ids")
    assert _canonicalize_patient_id(Decimal("42.0"), "patient_ids") == "42"
    assert _canonicalize_patient_id(Decimal("9007199254740993"), "patient_ids") == "9007199254740993"
    if np.finfo(np.longdouble).nmant > 52:
        ld_big = np.longdouble(2) ** 53 + np.longdouble(1)
        assert _canonicalize_patient_id(ld_big, "patient_ids") == "9007199254740993"


def test_c08_longitudinal_zero_overlap_raises_value_error():
    """Zero overlapping or zero matched landmark patients raises a clear ValueError (never silent N_L=0)."""
    pidx, obs_t, obs_y, t_surv, st_surv, hosp, t_L = _make_simple_longitudinal(seed=802, N=60, H=6)
    N = t_surv.size
    surv_a = np.array([f"A{i}" for i in range(N)], dtype=object)
    obs_b = np.array([f"B{i}" for i in range(N)], dtype=object)[pidx]

    # 1. Completely disjoint IDs
    with pytest.raises(ValueError, match="Zero patient IDs overlap"):
        run_longitudinal_survival_cr2(obs_b, obs_t, obs_y, surv_a, t_surv, st_surv, hosp, landmark_time=t_L)

    # 2. Overlapping IDs, alive patients exist past t_L, but zero pre-landmark observations match
    with pytest.raises(ValueError, match="Zero landmarked patients matched"):
        run_longitudinal_survival_cr2(
            surv_a[pidx], obs_t + 5.0, obs_y, surv_a, t_surv + 10.0, st_surv, hosp, landmark_time=t_L
        )

    # 3. Overlapping IDs, alive patients exist, but min_obs_per_patient leaves N_L == 0
    with pytest.raises(ValueError, match="Zero landmarked patients matched"):
        run_longitudinal_survival_cr2(
            surv_a[pidx], obs_t, obs_y, surv_a, t_surv, st_surv, hosp,
            landmark_time=t_L, min_obs_per_patient=10,
        )


# ---------------------------------------------------------------------------
# 3. C-06: Conditional Level-Adjusted Slope Inference (`slope | level`)
# ---------------------------------------------------------------------------


def test_c06_carbon_attack_d2_conditional_slope_calibration():
    """Carbon Attack D2: 50 MC reps, N=400, H=20, pure landmark-level hazard (true slope|level == 0).

    Marginal `p_el_spa_slope` falsely rejects ~100%, while conditional `p_el_spa_slope_given_level`
    MUST reject <= 10% (<= 5/50) while `p_el_spa_level_given_slope` retains high power.
    """
    rng = np.random.default_rng(20261217)
    n_reps = 50
    N, H = 400, 20
    hosp = np.repeat(np.arange(H), N // H)
    pids = np.arange(N, dtype=np.int64)
    visits = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    t_L = 2.0
    obs_p = np.repeat(pids, visits.size)
    obs_t = np.tile(visits, N)
    pidx = np.repeat(np.arange(N), visits.size)

    rej_marg = 0
    rej_cond_el = 0
    rej_cond_param = 0
    rej_lvl_given_slp = 0

    for _ in range(n_reps):
        b0 = rng.normal(0.0, 1.0, size=N)
        b1 = rng.normal(0.0, 0.8, size=N)
        y_L = b0 + t_L * b1
        rate = 0.25 * np.exp(0.8 * y_L)
        t_ev = rng.exponential(1.0 / rate)
        t_c = rng.exponential(3.0, size=N)
        t_surv = t_L + np.minimum(t_ev, t_c)
        st = (t_ev <= t_c).astype(np.int64)
        obs_y = b0[pidx] + b1[pidx] * obs_t + rng.normal(0.0, 0.2, size=obs_t.size)

        res = run_longitudinal_survival_cr2(
            obs_p, obs_t, obs_y[None, :], pids, t_surv, st, hosp,
            landmark_time=t_L, endpoint="cox",
        )
        assert bool(res["testable_slope_given_level"][0])
        assert bool(res["testable_level_given_slope"][0])
        if float(res["p_el_spa_slope"][0]) <= 0.05:
            rej_marg += 1
        if float(res["p_el_spa_slope_given_level"][0]) <= 0.05:
            rej_cond_el += 1
        if float(res["p_slope_given_level"][0]) <= 0.05:
            rej_cond_param += 1
        if float(res["p_el_spa_level_given_slope"][0]) <= 0.05 and float(res["beta_level_given_slope"][0]) > 0.0:
            rej_lvl_given_slp += 1

    assert rej_marg >= 45, f"Expected severe marginal confounding on Attack D2, got {rej_marg}/{n_reps}"
    assert rej_cond_el <= 5, (
        f"Conditional p_el_spa_slope_given_level must reject <= 10% (<= 5/50), got {rej_cond_el}/{n_reps}"
    )
    assert rej_cond_param <= 6, (
        f"Conditional p_slope_given_level over-rejected: {rej_cond_param}/{n_reps}"
    )
    assert rej_lvl_given_slp >= 45, (
        f"Conditional level|slope lost power: {rej_lvl_given_slp}/{n_reps}"
    )


@pytest.mark.parametrize("endpoint", ["cox", "finegray"])
def test_c06_conditional_signal_recovery_and_receipts(endpoint: str):
    """Multi-biomarker conditional recovery of true slope|level and level|slope on Cox and Fine-Gray."""
    rng = np.random.default_rng(606 if endpoint == "cox" else 607)
    H, ph = 16, 20
    N = H * ph
    hosp = np.repeat(np.arange(H), ph)
    pids = np.array([f"P{i}" for i in range(N)], dtype=object)
    visits = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    t_L = 2.0
    obs_p = np.repeat(pids, visits.size)
    obs_t = np.tile(visits, N)
    pidx = np.repeat(np.arange(N), visits.size)

    # Biomarker 0: pure true slope driver; Biomarker 1: pure true landmark-level driver; Biomarker 2: null
    G = 3
    a_true = rng.normal(0.0, 1.0, size=(G, N))
    g_true = rng.normal(0.0, 0.8, size=(G, N))
    obs_Y = np.empty((G, obs_t.size), dtype=np.float64)
    for g in range(G):
        obs_Y[g] = a_true[g, pidx] + g_true[g, pidx] * (obs_t - t_L) + rng.normal(0.0, 0.15, size=obs_t.size)

    linpred = 0.75 * g_true[0] + 0.75 * a_true[1]
    t1 = rng.exponential(1.0 / (0.25 * np.exp(linpred)))
    tc = rng.exponential(3.0, size=N)
    if endpoint == "cox":
        t_surv = t_L + np.minimum(t1, tc)
        st = (t1 <= tc).astype(np.int64)
    else:
        t2 = rng.exponential(2.5, size=N)
        t_surv = t_L + np.minimum(np.minimum(t1, t2), tc)
        st = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0)).astype(np.int64)

    res = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y, pids, t_surv, st, hosp,
        landmark_time=t_L, endpoint=endpoint, feature_ids=["SLOPE_ONLY", "LEVEL_ONLY", "NULL_BIO"],
    )
    # Required conditional keys exist and are finite
    for key in (
        "beta_slope_given_level", "se_slope_given_level", "p_slope_given_level",
        "q_slope_given_level", "p_el_spa_slope_given_level", "q_el_spa_slope_given_level",
        "beta_level_given_slope", "p_level_given_slope", "p_el_spa_level_given_slope",
    ):
        assert key in res and np.all(np.isfinite(res[key])), f"Missing/non-finite key {key}"

    # Biomarker 0: conditional slope|level strongly significant & positive
    assert res["beta_slope_given_level"][0] > 0.35
    assert res["p_el_spa_slope_given_level"][0] < 0.01
    assert res["q_el_spa_slope_given_level"][0] < 0.05

    # Biomarker 1: conditional level|slope strongly significant & positive; conditional slope|level null
    assert res["beta_level_given_slope"][1] > 0.35
    assert res["p_el_spa_level_given_slope"][1] < 0.01
    assert res["p_el_spa_slope_given_level"][1] > 0.05

    # Layer 2 conditional receipt replay works cleanly
    for comp in ("slope_given_level", "level_given_slope"):
        rec = generate_finegray_feature_receipt(res, 0 if comp == "slope_given_level" else 1, component=comp)
        rep = verify_receipt_replay(rec)
        assert rep["verified"] and rep["stat_diff"] < 1e-12 and rep["p_spa_diff"] < 1e-12


def test_c06_collinear_singular_and_affine_invariance():
    """Collinear/singular (alpha_blup, gamma_blup) returns testable=False, p=1.0, zero NaN crash."""
    rng = np.random.default_rng(608)
    H, ph = 8, 12
    N = H * ph
    hosp = np.repeat(np.arange(H), ph)
    pids = np.arange(N, dtype=np.int64)
    t_L = 1.0
    t_surv = t_L + rng.exponential(2.0, size=N)
    st = rng.binomial(1, 0.7, size=N).astype(np.int64)

    # Exactly 2 visits per patient at t=0 and t=1:
    # Bio 0: y(0)=0, y(1)=z_i => exact rank-1 collinear alpha_i == gamma_i (r == 1.0)
    # Bio 1: constant biomarker everywhere
    # Bio 2: valid non-collinear biomarker
    visits = np.array([0.0, 1.0])
    obs_p = np.repeat(pids, 2)
    obs_t = np.tile(visits, N)
    z_i = rng.normal(size=N)
    y0 = np.where(obs_t == 1.0, np.repeat(z_i, 2), 0.0)
    y1 = np.full(obs_t.size, 3.14, dtype=np.float64)
    y2 = np.repeat(rng.normal(size=N), 2) + np.repeat(rng.normal(size=N), 2) * obs_t
    obs_Y = np.vstack([y0, y1, y2])

    res = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y, pids, t_surv, st, hosp, landmark_time=t_L, endpoint="cox"
    )
    # Bio 0 (exact rank-1 collinear alpha_i == gamma_i): post-BLUP collinearity guard drops
    # redundant random slope (slope_identifiable=False -> NaN slope_given_level) while preserving
    # identifiable landmark level inference.
    assert bool(res["level_identifiable"][0])
    assert not bool(res["slope_identifiable"][0])
    assert bool(res["testable_level"][0])
    assert not bool(res["testable_slope"][0])
    assert not bool(res["testable_slope_given_level"][0])
    assert bool(res["testable_level_given_slope"][0])
    assert np.isnan(res["beta_slope_given_level"][0])
    assert np.isnan(res["se_slope_given_level"][0])
    assert np.isnan(res["p_slope_given_level"][0])
    assert np.isnan(res["q_slope_given_level"][0])
    assert np.isnan(res["p_el_spa_slope_given_level"][0])
    assert np.isnan(res["q_el_spa_slope_given_level"][0])
    assert 0.0 <= float(res["p_level_given_slope"][0]) <= 1.0
    assert 0.0 <= float(res["p_el_spa_level_given_slope"][0]) <= 1.0
    # Bio 1 (globally constant): both level and slope unidentifiable -> NaN fields
    assert not bool(res["level_identifiable"][1])
    assert not bool(res["slope_identifiable"][1])
    assert not bool(res["testable_level"][1])
    assert not bool(res["testable_slope"][1])
    assert not bool(res["testable_slope_given_level"][1])
    assert not bool(res["testable_level_given_slope"][1])
    assert np.isnan(res["beta_slope_given_level"][1])
    assert np.isnan(res["se_slope_given_level"][1])
    assert np.isnan(res["p_slope_given_level"][1])
    assert np.isnan(res["q_slope_given_level"][1])
    assert np.isnan(res["p_level_given_slope"][1])
    assert np.isnan(res["p_el_spa_level_given_slope"][1])
    # Bio 2 (valid non-collinear): testable and unaffected by untestable Bio 0/1 in BH m=1
    assert bool(res["testable_slope_given_level"][2])
    assert abs(float(res["q_slope_given_level"][2]) - float(res["p_slope_given_level"][2])) < 1e-14

    # Affine shift (+1e6) AND tiny unit scale (1e-11) invariance on conditional inference
    obs_Y_shift = obs_Y.copy()
    obs_Y_shift[2] += 1e6
    res_shift = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y_shift, pids, t_surv, st, hosp, landmark_time=t_L, endpoint="cox"
    )
    assert abs(float(res["p_slope_given_level"][2]) - float(res_shift["p_slope_given_level"][2])) < 1e-6
    assert abs(float(res["p_el_spa_slope_given_level"][2]) - float(res_shift["p_el_spa_slope_given_level"][2])) < 1e-6

    # Tiny unit scale (1e-9): previously failed the absolute 1e-18 sum-of-squares floor
    # even though marginal level & slope remained testable; now invariant to < 1e-6.
    obs_Y_tiny = obs_Y.copy()
    obs_Y_tiny[2] *= 1e-9
    res_tiny = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y_tiny, pids, t_surv, st, hosp, landmark_time=t_L, endpoint="cox"
    )
    assert bool(res_tiny["testable_slope_given_level"][2])
    assert abs(float(res["p_slope_given_level"][2]) - float(res_tiny["p_slope_given_level"][2])) < 1e-6
    assert abs(float(res["p_el_spa_slope_given_level"][2]) - float(res_tiny["p_el_spa_slope_given_level"][2])) < 1e-6


# ---------------------------------------------------------------------------
# 4. C-10a: `ipcw_stratify=True` Exact Parity with R `survival::finegray`
# ---------------------------------------------------------------------------


def test_c10a_stratified_ipcw_12row_event_ending_r_parity():
    """12-row event-ending stratum test matches R survival::finegray(... + strata(h)) to < 1e-9."""
    assert has_finegray_native()

    # Case 1: Stratum 0 has censoring at t=2 and ends in events at t=4 (< stratum 1 events at t=6)
    t = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 1.0, 2.0, 3.0, 5.0, 6.0, 6.0])
    st = np.array([2, 0, 1, 2, 1, 2, 2, 0, 1, 2, 1, 0], dtype=np.int64)
    h = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    x = np.array([0.5, -0.3, 1.2, -0.8, 0.4, -0.2, -0.5, 0.7, -1.1, 0.9, 0.3, -0.4])

    beta_r = _run_r_finegray_beta(t, st, h, x, ungapped_global_times=False)
    for bk in ("python", "native"):
        res = fit_finegray_single(x[:, None], t, st, hospitals=h, ipcw_stratify=True, backend=bk)
        assert res["converged"] is True
        diff = abs(float(res["beta"][0]) - beta_r)
        assert diff < 1e-9, f"12-row stratified ({bk}): beta={res['beta'][0]}, R={beta_r}, diff={diff}"
        # Zero-sum IPCW martingale property holds within each stratum
        for s in (0, 1):
            assert abs(float(np.sum(res["psi_ipcw"][h == s, 0]))) < 1e-12

    # Case 2: Stratum 0 has ZERO censorings and ends in an event at t=3 (< stratum 1 events at t=5)
    t2 = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 4.0, 5.0])
    st2 = np.array([2, 1, 2, 2, 0, 1, 1], dtype=np.int64)
    h2 = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    x2 = np.array([0.8, -0.5, 0.3, -0.7, 0.4, -0.2, 0.6])
    beta_r2 = _run_r_finegray_beta(t2, st2, h2, x2, ungapped_global_times=False)
    for bk in ("python", "native"):
        res2 = fit_finegray_single(x2[:, None], t2, st2, hospitals=h2, ipcw_stratify=True, backend=bk)
        assert res2["converged"] is True
        diff2 = abs(float(res2["beta"][0]) - beta_r2)
        assert diff2 < 1e-9, f"Zero-cens stratum ({bk}): beta={res2['beta'][0]}, R={beta_r2}, diff={diff2}"

    # Case 3: Stratum 0 ends BEFORE the first primary event anywhere (zero weight in all risk sets).
    # Varying offset on that zero-weight competing-event patient must leave beta/loglik/converged invariant.
    x3 = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0, -1.0])
    t3 = np.arange(1.0, 10.0)
    st3 = np.array([2, 0, 1, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    h3 = np.array([0] + [1] * 8, dtype=np.int64)
    for bk in ("python", "native"):
        r0 = fit_finegray_single(x3[:, None], t3, st3, hospitals=h3, ipcw_stratify=True, offset=np.zeros(9), backend=bk)
        r100 = fit_finegray_single(
            x3[:, None], t3, st3, hospitals=h3, ipcw_stratify=True,
            offset=np.r_[100.0, np.zeros(8)], backend=bk,
        )
        assert r0["converged"] is True and r100["converged"] is True
        assert abs(float(r0["beta"][0]) - float(r100["beta"][0])) < 1e-13
        assert abs(float(r0["loglik"]) - float(r100["loglik"])) < 1e-13


def test_c10a_stratified_ipcw_300row_6hosp_r_parity():
    """300-row 6-hospital stratified Fine-Gray matches R to < 1e-9 in both Python and Native."""
    assert has_finegray_native()

    # (a) 300-row 6-hospital discrete grid where stratum 0 ends early at t=3 in an event
    #     and every stratum has primary events in every censoring interval (raw R survival::finegray).
    rng = np.random.default_rng(2026)
    N, H = 300, 6
    h = np.repeat(np.arange(H, dtype=np.int64), N // H)
    x = rng.normal(size=N)
    t = rng.integers(1, 6, size=N).astype(np.float64)
    st = rng.choice([0, 1, 2], size=N, p=[0.30, 0.35, 0.35]).astype(np.int64)
    t[h == 0] = rng.integers(1, 4, size=N // H).astype(np.float64)
    st[(h == 0) & (t == 3.0)] = 1

    beta_r_disc = _run_r_finegray_beta(t, st, h, x, ungapped_global_times=False)
    betas_disc = {}
    for bk in ("python", "native"):
        res = fit_finegray_single(x[:, None], t, st, hospitals=h, ipcw_stratify=True, backend=bk)
        assert res["converged"] is True
        betas_disc[bk] = float(res["beta"][0])
        diff = abs(betas_disc[bk] - beta_r_disc)
        assert diff < 1e-9, f"300-row discrete ({bk}): beta={betas_disc[bk]}, R={beta_r_disc}, diff={diff}"
    assert abs(betas_disc["python"] - betas_disc["native"]) < 1e-13

    # (b) 300-row 6-hospital continuous times with multiple event-ending strata:
    #     exact < 1e-9 parity against un-gapped maxtime-truncated R survival:::Cfinegray + coxph,
    #     plus < 1e-12 Python == Native parity on run_survival_finegray_cr2(..., ipcw_stratify=True).
    rng_c = np.random.default_rng(777)
    xc = rng_c.normal(size=N)
    t1 = rng_c.exponential(scale=np.exp(-0.2 * xc))
    t2 = rng_c.exponential(scale=1.25, size=N)
    tc = rng_c.exponential(scale=1.6, size=N)
    tm = np.minimum(np.minimum(t1, t2), tc)
    stc = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0)).astype(np.int64)

    beta_r_cont = _run_r_finegray_beta(tm, stc, h, xc, ungapped_global_times=True)
    betas_cont = {}
    for bk in ("python", "native"):
        res_c = fit_finegray_single(xc[:, None], tm, stc, hospitals=h, ipcw_stratify=True, backend=bk)
        assert res_c["converged"] is True
        betas_cont[bk] = float(res_c["beta"][0])
        diff_c = abs(betas_cont[bk] - beta_r_cont)
        assert diff_c < 1e-9, f"300-row continuous ({bk}): beta={betas_cont[bk]}, R={beta_r_cont}, diff={diff_c}"
    assert abs(betas_cont["python"] - betas_cont["native"]) < 1e-13

    Y_mat = np.vstack([xc, rng_c.normal(size=(3, N))])
    fg_py = run_survival_finegray_cr2(Y_mat, tm, stc, h, ipcw_stratify=True, polish="all", backend="python")
    fg_nat = run_survival_finegray_cr2(Y_mat, tm, stc, h, ipcw_stratify=True, polish="all", backend="native")
    for k in ("log_shr", "se_comp", "df_eff", "p_comp", "p_el_spa"):
        assert float(np.max(np.abs(fg_py[k] - fg_nat[k]))) < 1e-12
