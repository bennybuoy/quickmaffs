"""Vignette 02: Competing-Risks Survival & Landmark Longitudinal Bridge (Zero SciPy).

Demonstrates:
  1. 1-line multi-hospital Fine-Gray competing-risks survival screening
     (``run_survival_dataframe`` with ``mode="finegray"``), separating primary
     cancer mortality from competing non-cancer deaths.
  2. 1-line zero-immortal-time longitudinal-survival landmarking
     (``run_longitudinal_dataframe``), returning both conditional
     ``slope | level`` and marginal summaries while guaranteeing zero
     post-landmark leakage even under a +25 SD post-landmark spike.
  3. Exporting and verifying Layer 2 cluster-score Base-R replay receipts
     (``generate_finegray_feature_receipt`` + ``render_replay_r``).

Run with strict zero-SciPy enforcement:
  python -c "import runpy, sys; sys.modules['scipy'] = None; runpy.run_path('examples/02_survival_and_longitudinal.py', run_name='__main__')"
"""
from __future__ import annotations

import sys
import time

import numpy as np

import quickmaffs


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202602)

    print(f"QuickMAFFS v{quickmaffs.__version__} | Vignette 02: Competing Risks & Longitudinal Landmarking")
    print(f"SciPy active in sys.modules: {'scipy' in sys.modules and sys.modules['scipy'] is not None}")

    # ------------------------------------------------------------------
    # Part A: 1-line Fine-Gray competing-risks survival across 6 hospitals
    # ------------------------------------------------------------------
    n_hosp = 6
    per_hosp = 25
    n_pat = n_hosp * per_hosp
    n_genes = 14

    gene_names = ["MKI67", "ESR1"] + [f"NULL_G{i:02d}" for i in range(n_genes - 2)]
    hospitals = np.repeat([f"HOSP_{h:02d}" for h in range(n_hosp)], per_hosp)
    hosp_idx = np.repeat(np.arange(n_hosp), per_hosp)
    age = rng.normal(60.0, 9.0, size=n_pat)
    hosp_frailty = rng.normal(0.0, 0.35, size=n_hosp)

    expr = rng.normal(0.0, 1.0, size=(n_genes, n_pat))
    # Cause 1 (cancer death) driven positively by MKI67 and negatively by ESR1
    rate1 = 0.14 * np.exp(0.95 * expr[0] - 0.85 * expr[1] + 0.02 * (age - 60.0) + hosp_frailty[hosp_idx])
    # Cause 2 (competing non-cancer death) driven primarily by age
    rate2 = 0.08 * np.exp(0.06 * (age - 60.0))

    t1 = rng.exponential(1.0 / rate1)
    t2 = rng.exponential(1.0 / rate2)
    t_cens = rng.uniform(3.0, 10.0, size=n_pat)

    obs_time = np.minimum(np.minimum(t1, t2), t_cens)
    status = np.where(
        (t1 <= t2) & (t1 <= t_cens),
        1,
        np.where((t2 < t1) & (t2 <= t_cens), 2, 0),
    )

    expr_dict = {g: expr[i] for i, g in enumerate(gene_names)}
    clinical_dict = {
        "time_years": obs_time,
        "status": status,
        "hospital": hospitals,
        "age": age,
    }

    res_fg = quickmaffs.run_survival_dataframe(
        expr_dict,
        clinical_dict,
        time_col="time_years",
        status_col="status",
        cluster_col="hospital",
        covariate_cols=["age"],
        mode="finegray",
    )

    print("\n[Part A] Multi-Hospital Fine-Gray Competing Risks (150 patients, 6 hospitals):")
    print(
        f"  Events: primary={int(np.sum(status == 1))}, "
        f"competing={int(np.sum(status == 2))}, censored={int(np.sum(status == 0))}"
    )
    for g_name in ("MKI67", "ESR1", "NULL_G00"):
        idx = list(res_fg["feature_ids"]).index(g_name)
        print(
            f"  {g_name:<10s} log_hr={res_fg['log_hr'][idx]:+.3f}  "
            f"p_comp={res_fg['p_comp'][idx]:.3e}  q_comp={res_fg['q_comp'][idx]:.3e}  "
            f"p_el_spa={res_fg['p_el_spa'][idx]:.3e}"
        )

    rec_fg = quickmaffs.generate_finegray_feature_receipt(res_fg, feature="MKI67")
    ver_fg = quickmaffs.verify_receipt_replay(rec_fg, verify_r=False)
    print(
        f"  Layer 2 receipt (MKI67): scope={rec_fg.verification_scope}, "
        f"p_exact={rec_fg.p_exact:.4g}, py_replay_ok={ver_fg['verified']}"
    )

    # ------------------------------------------------------------------
    # Part B: 1-line landmark longitudinal survival (conditional slope | level)
    # ------------------------------------------------------------------
    landmark = 1.0
    n_pat_l = 144
    hospitals_l = np.repeat([f"SITE_{h:02d}" for h in range(6)], n_pat_l // 6)
    patient_ids_surv = [f"PAT_{i:03d}" for i in range(n_pat_l)]
    age_l = rng.normal(58.0, 8.0, size=n_pat_l)

    # True patient-level trajectories (intercept at landmark t_L = 1.0 and slope)
    alpha_bili = rng.normal(0.0, 1.0, size=n_pat_l)
    gamma_bili = rng.normal(0.0, 1.0, size=n_pat_l)

    # Level-only biomarker: hazard depends strictly on level, NOT slope
    # Positive correlation between level and slope mimics real right-boundary clinic data
    alpha_lvl = rng.normal(0.0, 1.0, size=n_pat_l)
    gamma_lvl = 1.1 * alpha_lvl + rng.normal(0.0, 0.45, size=n_pat_l)

    # Null biomarker (corrupted post-landmark to verify causal firewall)
    alpha_null = rng.normal(0.0, 1.0, size=n_pat_l)
    gamma_null = rng.normal(0.0, 0.5, size=n_pat_l)

    # Survival times strictly after landmark for most patients, plus a few early events
    hazard_l = 0.16 * np.exp(
        0.70 * alpha_bili + 0.90 * gamma_bili + 1.10 * alpha_lvl + 0.02 * (age_l - 58.0)
    )
    t_post = rng.exponential(1.0 / hazard_l)
    surv_time = landmark + t_post
    surv_time[:8] = rng.uniform(0.2, 0.9, size=8)  # pre-landmark events excluded by firewall
    cens_l = rng.uniform(2.5, 9.0, size=n_pat_l)
    event_l = (surv_time <= cens_l).astype(int)
    surv_time = np.minimum(surv_time, cens_l)

    # Repeated pre-landmark (t <= 1.0) and post-landmark (t > 1.0) clinic visits
    visit_grid = np.array([0.0, 0.35, 0.70, 1.0, 1.5, 2.0])
    obs_pid: list[str] = []
    obs_t: list[float] = []
    obs_bili: list[float] = []
    obs_lvl: list[float] = []
    obs_null: list[float] = []

    for i in range(n_pat_l):
        for vt in visit_grid:
            if vt > surv_time[i]:
                continue
            dt = vt - landmark
            obs_pid.append(patient_ids_surv[i])
            obs_t.append(float(vt))
            obs_bili.append(float(alpha_bili[i] + gamma_bili[i] * dt + rng.normal(0.0, 0.15)))
            obs_lvl.append(float(alpha_lvl[i] + gamma_lvl[i] * dt + rng.normal(0.0, 0.15)))
            spike = 25.0 if (vt > landmark and event_l[i] == 1) else 0.0
            obs_null.append(float(alpha_null[i] + gamma_null[i] * dt + spike + rng.normal(0.0, 0.25)))

    obs_dict = {
        "patient_id": obs_pid,
        "visit_year": obs_t,
        "bilirubin": obs_bili,
        "level_only_marker": obs_lvl,
        "null_post_spike": obs_null,
    }
    surv_dict = {
        "patient_id": patient_ids_surv,
        "time_years": surv_time,
        "event": event_l,
        "hospital": hospitals_l,
        "age": age_l,
    }

    res_long = quickmaffs.run_longitudinal_dataframe(
        obs_dict,
        surv_dict,
        patient_col="patient_id",
        obs_time_col="visit_year",
        value_cols=["bilirubin", "level_only_marker", "null_post_spike"],
        surv_time_col="time_years",
        status_col="event",
        landmark_time=landmark,
        cluster_col="hospital",
        covariate_cols=["age"],
        endpoint="cox",
    )

    print("\n[Part B] Landmark Longitudinal-Survival Bridge (t_L = 1.0 yr, +25 SD post-landmark spike):")
    print(
        f"  Landmarked patients: {res_long['n_patients_landmark']} / {res_long['n_patients_total']} | "
        f"Post-landmark obs excluded: {res_long['n_obs_excluded_post_landmark']} | "
        f"Immortal-time leaked: {res_long['immortal_time_obs_leaked']}"
    )
    summary = res_long["summary_dict"]
    for idx, feat in enumerate(summary["feature_id"]):
        print(
            f"  {str(feat):<18s} "
            f"slope|level: beta={summary['beta_slope_given_level'][idx]:+.3f}, "
            f"p={summary['p_slope_given_level'][idx]:.3e} | "
            f"marginal slope p={summary['p_slope'][idx]:.3e} | "
            f"level p={summary['p_level'][idx]:.3e}"
        )

    rec_cond = quickmaffs.generate_finegray_feature_receipt(
        res_long, feature="bilirubin", component="slope_given_level"
    )
    ver_cond = quickmaffs.verify_receipt_replay(rec_cond, verify_r=False)
    r_cond = quickmaffs.render_replay_r(rec_cond)
    print(
        f"  Layer 2 conditional receipt (bilirubin slope|level): "
        f"p_exact={rec_cond.p_exact:.4g}, r_mode={rec_cond.r_replay_mode}, py_replay_ok={ver_cond['verified']}"
    )
    print("  Base-R replay preview:")
    for line in r_cond.splitlines()[:5]:
        print(f"    {line}")

    print(f"\nCompleted Vignette 02 cleanly in {time.perf_counter() - t0:.2f} s.")


if __name__ == "__main__":
    main()
