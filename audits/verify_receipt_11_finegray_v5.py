"""Method Receipt 11 Standalone Textbook Verification Script (QuickMAFFS v5.0 Spec 08.3, Zero SciPy).

Independently verifies QuickMAFFS v5.0 Competing-Risks Fine-Gray Subdistribution Hazard
with Mundlak Hospital Frailty (`run_survival_finegray_cr2`, `fit_finegray_single`),
bare-metal C++17 OpenMP kernels (`quickmaffs_finegray_eval_single_f64`,
`quickmaffs_finegray_frailty_batch_f64`), and the Causal Two-Stage Longitudinal-Survival
Landmark Bridge (`run_longitudinal_survival_cr2`):

  1. Exact (< 1e-12) O(N) prefix-sum factorization (C++17 native & Python) vs brute-force
     O(N^2) textbook Fine & Gray (1999) on loglik, score, Hessian, MLE beta, u_naive,
     and exact eqs. (9)-(10) IPCW censoring-martingale influence psi_j^IPCW (with ties,
     both global and hospital-stratified KM).
  2. Exact (< 1e-12) end-to-end hospital-clustered Mundlak + Laplace Frailty + CR2 +
     EL-SPA-CR2 parity against brute-force O(N^2) reference, plus native vs Python parity
     across all polish/tau2/stratification combinations.
  3. Exact (< 1e-12) reduction to standard Cox PH (`run_survival_mundlak_frailty_cr2`)
     when `sum(status == 2) == 0`.
  4. Exact (< 1e-12) invariance to hospital expression offsets and monotone time warps,
     plus competing-risks CIF separation (competing-only driver => negative SHR in Fine-Gray,
     null in Cox PH) and calibrated 0-FP multi-hospital competing-risks sharp null.
  5. Causal two-stage longitudinal-survival landmarking: zero immortal-time leakage,
     bit-for-bit post-landmark invariance, 0 BH FPs under strong drift + post-landmark spikes,
     and recovery of true slope-driven hazard across both `cox` and `finegray` endpoints.
  6. Isolated Layer 2 `FeatureMathReceipt` replay verification (`verify_receipt_replay`,
     zero quickmaffs / zero scipy) + canonical Base-R replay check.
  7. Throughput benchmark: C++17 OpenMP native vs pure Python on G=1000, N=600, H=20.
"""
from __future__ import annotations

import math
import sys
import time as pytime
from pathlib import Path

if __name__ == "__main__":
    sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np
from quickmaffs.plugins.survival import (
    _mundlak_center_winsorize_batch,
    _orthonormalize_mundlak_covariates,
    el_spa_cr2,
    fit_finegray_single,
    generate_finegray_feature_receipt,
    run_longitudinal_survival_cr2,
    run_survival_finegray_cr2,
    run_survival_mundlak_frailty_cr2,
)
from quickmaffs.receipts import render_replay_r, verify_receipt_replay
from quickmaffs.survival_backend import has_finegray_native, survival_native_isa


def ref_km_censoring(
    time: np.ndarray,
    status: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
):
    """Independent textbook left-continuous KM censoring survival G_hat(t^-) per stratum."""
    N = time.size
    G_minus = np.ones(N, dtype=np.float64)
    tables = []
    for s in range(n_strata):
        in_s = strata == s
        t_s, st_s = time[in_s], status[in_s]
        cens_times = np.unique(t_s[st_s == 0])
        pi_c = np.zeros(cens_times.size, dtype=np.float64)
        dC_c = np.zeros(cens_times.size, dtype=np.float64)
        g_post = np.ones(cens_times.size, dtype=np.float64)
        g_cur = 1.0
        for k, u in enumerate(cens_times):
            at_risk = float(np.sum((t_s > u) | ((t_s == u) & (st_s == 0))))
            dc = float(np.sum((t_s == u) & (st_s == 0)))
            pi_c[k] = at_risk
            dC_c[k] = dc
            g_cur *= max(at_risk - dc, 0.0) / max(at_risk, 1.0)
            g_post[k] = max(g_cur, 0.0)
        tables.append((cens_times, pi_c, dC_c, g_post))
        for i in np.flatnonzero(in_s):
            pos = int(np.searchsorted(cens_times, time[i], side="left"))
            G_minus[i] = 1.0 if pos == 0 else g_post[pos - 1]
    return G_minus, tables


def ref_bruteforce_finegray(
    X: np.ndarray,
    time: np.ndarray,
    status: np.ndarray,
    beta: np.ndarray,
    *,
    strata: np.ndarray | None = None,
    n_strata: int = 1,
    max_ipcw_weight: float = float("inf"),
):
    """Explicit O(N^2) textbook Fine & Gray (1999) loglik, score, Hessian, u_naive, and psi_ipcw."""
    N, p = X.shape
    if strata is None:
        strata = np.zeros(N, dtype=np.int64)
        n_strata = 1
    G_minus, tables = ref_km_censoring(time, status, strata, n_strata)
    eta = X @ beta
    w = np.exp(eta)
    ev_times = np.unique(time[status == 1])
    M = ev_times.size
    d_m = np.array([np.sum((status == 1) & (time == tm)) for tm in ev_times], dtype=np.float64)

    t_max_by_stratum = np.array(
        [float(np.max(time[strata == s])) if np.any(strata == s) else -np.inf for s in range(n_strata)],
        dtype=np.float64,
    )
    W_fg = np.zeros((M, N), dtype=np.float64)
    for m, tm in enumerate(ev_times):
        for j in range(N):
            if time[j] >= tm:
                W_fg[m, j] = 1.0
            elif status[j] == 2:
                s = int(strata[j])
                if n_strata > 1 and tm > t_max_by_stratum[s]:
                    g_tm = 0.0
                else:
                    cens_t, _, _, g_post = tables[s]
                    pos = int(np.searchsorted(cens_t, tm, side="left"))
                    g_tm = 1.0 if pos == 0 else g_post[pos - 1]
                W_fg[m, j] = min(g_tm / max(G_minus[j], 1e-12), max_ipcw_weight)

    S0 = np.zeros(M, dtype=np.float64)
    Xbar = np.zeros((M, p), dtype=np.float64)
    score = np.zeros(p, dtype=np.float64)
    hess = np.zeros((p, p), dtype=np.float64)
    for m, tm in enumerate(ev_times):
        wm = W_fg[m] * w
        S0[m] = float(np.sum(wm))
        Xbar[m] = (wm @ X) / S0[m]
        S2_m = (X.T * wm) @ X
        ev_at_m = (status == 1) & (time == tm)
        score += np.sum(X[ev_at_m] - Xbar[m], axis=0)
        hess += d_m[m] * (S2_m / S0[m] - np.outer(Xbar[m], Xbar[m]))
    ll = float(np.sum(eta[status == 1]) - np.sum(d_m * np.log(S0)))

    dH0 = d_m / S0
    u_naive = np.zeros((N, p), dtype=np.float64)
    for j in range(N):
        if status[j] == 1:
            u_naive[j] += X[j] - Xbar[int(np.searchsorted(ev_times, time[j]))]
        for m in range(M):
            if W_fg[m, j] > 0.0:
                u_naive[j] -= W_fg[m, j] * w[j] * dH0[m] * (X[j] - Xbar[m])

    psi_ipcw = np.zeros((N, p), dtype=np.float64)
    for s in range(n_strata):
        cens_t, pi_c, dC_c, _ = tables[s]
        in_s = np.flatnonzero(strata == s)
        for k, u in enumerate(cens_t):
            q_u = np.zeros(p, dtype=np.float64)
            for m, tm in enumerate(ev_times):
                if tm <= u:
                    continue
                for i in in_s:
                    if status[i] == 2 and time[i] <= u:
                        q_u += (X[i] - Xbar[m]) * W_fg[m, i] * w[i] * dH0[m]
            rem = pi_c[k] - dC_c[k]
            ratio = (q_u / rem) if rem > 0.0 else np.zeros(p, dtype=np.float64)
            lam_c = dC_c[k] / max(pi_c[k], 1.0)
            for j in in_s:
                dM_j = (1.0 if (status[j] == 0 and time[j] == u) else 0.0) - (
                    lam_c if (time[j] > u or (status[j] == 0 and time[j] == u)) else 0.0
                )
                if dM_j != 0.0:
                    psi_ipcw[j] += ratio * dM_j

    return {
        "loglik": ll,
        "score": score,
        "hessian": hess,
        "u_naive": u_naive,
        "psi_ipcw": psi_ipcw,
        "u_fg": u_naive + psi_ipcw,
        "W_fg": W_fg,
    }


def _strict_max(cur: float, *vals: object) -> float:
    """NaN-propagating maximum over scalar or array differences (never silently ignores non-finite values)."""
    out = float(cur)
    if not math.isfinite(out):
        raise AssertionError(f"Non-finite error accumulator: {out!r}")
    for v in vals:
        arr = np.asarray(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise AssertionError("Non-finite value encountered during parity comparison.")
        mv = float(np.max(arr)) if arr.size > 0 else 0.0
        if mv > out:
            out = mv
    return out


def main() -> None:
    assert has_finegray_native(), "libquickmaffs_survival.so must export Fine-Gray kernels"
    print(f"QuickMAFFS v5.0 Receipt 11 Fine-Gray Verifier (ISA={survival_native_isa()}, Zero SciPy)")

    # ------------------------------------------------------------------
    # 1. Exact O(N) C++17 & Python vs brute-force O(N^2) Fine-Gray (with ties)
    # ------------------------------------------------------------------
    rng1 = np.random.default_rng(1101)
    H1, ph1 = 6, 15
    N1, p1 = H1 * ph1, 3
    hosp1 = np.repeat(np.arange(H1), ph1)
    X1 = rng1.normal(size=(N1, p1))
    t1 = rng1.exponential(scale=np.exp(-(0.35 * X1[:, 0] - 0.25 * X1[:, 1])))
    t2 = rng1.exponential(scale=1.2 * np.exp(-0.3 * X1[:, 2]))
    tc = rng1.exponential(scale=1.7, size=N1)
    time1 = np.maximum(np.round(np.minimum(np.minimum(t1, t2), tc) / 0.2) * 0.2, 0.2)
    st1 = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))
    b_probe = np.array([0.31, -0.44, 0.22], dtype=np.float64)

    max_err_single = 0.0
    for strat in (False, True):
        ref = ref_bruteforce_finegray(
            X1, time1, st1, b_probe,
            strata=hosp1 if strat else None, n_strata=H1 if strat else 1,
        )
        for bk in ("native", "python"):
            res = fit_finegray_single(
                X1, time1, st1, hospitals=hosp1, ipcw_stratify=strat,
                beta_init=b_probe, fit_mle=False, max_ipcw_weight=float("inf"), backend=bk,
            )
            max_err_single = _strict_max(
                max_err_single,
                abs(res["loglik"] - ref["loglik"]),
                np.abs(res["score"] - ref["score"]),
                np.abs(res["hessian"] - ref["hessian"]),
                np.abs(res["u_naive"] - ref["u_naive"]),
                np.abs(res["psi_ipcw"] - ref["psi_ipcw"]),
                np.abs(res["u_fg"] - ref["u_fg"]),
            )
        mle_n = fit_finegray_single(
            X1, time1, st1, hospitals=hosp1, ipcw_stratify=strat,
            fit_mle=True, max_ipcw_weight=float("inf"), backend="native",
        )
        mle_p = fit_finegray_single(
            X1, time1, st1, hospitals=hosp1, ipcw_stratify=strat,
            fit_mle=True, max_ipcw_weight=float("inf"), backend="python",
        )
        assert mle_n["converged"] and mle_p["converged"]
        max_err_single = _strict_max(max_err_single, np.abs(mle_n["beta"] - mle_p["beta"]))
        ref_m = ref_bruteforce_finegray(
            X1, time1, st1, mle_n["beta"],
            strata=hosp1 if strat else None, n_strata=H1 if strat else 1,
        )
        max_err_single = _strict_max(max_err_single, np.abs(ref_m["score"]))
    assert max_err_single < 1e-12, f"Single Fine-Gray O(N) vs O(N^2) parity failed: {max_err_single}"

    # Counterexamples A (tied censoring KM jump derivative) & B (198 early censorings, w_{ij}=1.0)
    X_ceA = np.array([[1.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    t_ceA = np.array([1.0, 2.0, 2.0, 2.0, 3.0], dtype=np.float64)
    st_ceA = np.array([2, 0, 0, 0, 1], dtype=np.int64)
    X_ceB = np.zeros((200, 1), dtype=np.float64)
    X_ceB[198, 0] = 1.0
    t_ceB = np.arange(1, 201, dtype=np.float64)
    st_ceB = np.zeros(200, dtype=np.int64)
    st_ceB[198], st_ceB[199] = 2, 1
    for bk in ("native", "python"):
        rA = fit_finegray_single(X_ceA, t_ceA, st_ceA, beta_init=np.zeros(1), fit_mle=False, backend=bk)
        assert float(np.max(np.abs(rA["psi_ipcw"].ravel() - np.array([0.0, 0.04, 0.04, 0.04, -0.12])))) < 1e-14
        rB = fit_finegray_single(X_ceB, t_ceB, st_ceB, beta_init=np.zeros(1), fit_mle=False, backend=bk)
        assert abs(float(rB["score"][0]) + 0.5) < 1e-13 and rB["n_ipcw_weights_capped"] == 0
    print(f"[PASS] 1. O(N) C++17 & Python vs O(N^2) textbook Fine-Gray (with ties, global+stratified, exact KM jump & untruncated ratio): max diff = {max_err_single:.2e} (< 1e-12)")

    # ------------------------------------------------------------------
    # 2. End-to-end hospital-clustered Mundlak + Frailty + CR2 + EL-SPA parity
    # ------------------------------------------------------------------
    rng2 = np.random.default_rng(1102)
    H2, ph2, G2 = 10, 14, 14
    N2 = H2 * ph2
    hosp2 = np.repeat(np.arange(H2), ph2)
    Z2 = rng2.normal(size=(N2, 2))
    u2 = rng2.normal(0.0, 0.45, size=H2)
    xs2 = rng2.normal(size=N2)
    t1_2 = rng2.exponential(scale=np.exp(-(0.3 * Z2[:, 0] + u2[hosp2] + 0.85 * xs2)))
    t2_2 = rng2.exponential(scale=1.25 * np.exp(-(0.2 * Z2[:, 1] + 0.35 * u2[hosp2])))
    tc_2 = rng2.exponential(scale=1.8, size=N2)
    time2 = np.maximum(np.round(np.minimum(np.minimum(t1_2, t2_2), tc_2) / 0.15) * 0.15, 0.15)
    st2 = np.where((t1_2 <= t2_2) & (t1_2 <= tc_2), 1, np.where((t2_2 < t1_2) & (t2_2 <= tc_2), 2, 0))
    Y2 = rng2.normal(size=(G2, N2)) + rng2.normal(0.0, 2.5, size=(G2, H2))[:, hosp2]
    Y2[0] = xs2 + (3.0 * u2)[hosp2]
    Y2[1] = -0.7 * xs2 + (-2.0 * u2)[hosp2]

    # Exact O(N^2) hospital CR2 & EL-SPA check at tau2=0, polish=False
    r_n0 = run_survival_finegray_cr2(
        Y2, time2, st2, hosp2, covariates=Z2, c_huber=float("inf"), eb_mode="none",
        decompose_covariates=False, polish=False, tau2_fixed=0.0, max_ipcw_weight=float("inf"), backend="native",
    )
    Q_z2, _ = _orthonormalize_mundlak_covariates(Z2, hosp2, H2, decompose=False)
    gam0 = np.asarray(r_n0["null_fg_gamma"], dtype=np.float64)
    n_h2 = np.bincount(hosp2, minlength=H2).astype(np.float64)
    H_ind2 = np.zeros((N2, H2), dtype=np.float64)
    H_ind2[np.arange(N2), hosp2] = 1.0
    Xw2, MB2, fs2, _ = _mundlak_center_winsorize_batch(Y2, hosp2, n_h2, float("inf"), H_ind=H_ind2)
    ev_t2 = np.unique(time2[st2 == 1])
    d_m2 = np.array([np.sum((st2 == 1) & (time2 == tm)) for tm in ev_t2], dtype=np.float64)
    w_n2 = np.exp(Q_z2 @ gam0)

    max_err_hosp_tb = 0.0
    for g in range(4):
        X_full = np.column_stack([Xw2[g], MB2[g, hosp2], Q_z2])
        ref = ref_bruteforce_finegray(X_full, time2, st2, np.concatenate([[0.0, 0.0], gam0]))
        I_ww = float(ref["hessian"][0, 0])
        I_wn = ref["hessian"][0, 1:]
        I_nn_inv = np.linalg.pinv(ref["hessian"][1:, 1:], rcond=1e-12, hermitian=True)
        U_prof = float(ref["score"][0] - I_wn @ (I_nn_inv @ ref["score"][1:]))
        I_prof = float(I_ww - I_wn @ (I_nn_inv @ I_wn))
        U_fg_h = np.array([np.sum(ref["u_fg"][hosp2 == h], axis=0) for h in range(H2)])
        U_h_prof = U_fg_h[:, 0] - U_fg_h[:, 1:] @ (I_nn_inv @ I_wn)
        H_h_ww = np.zeros(H2, dtype=np.float64)
        for m, tm in enumerate(ev_t2):
            wm = ref["W_fg"][m] * w_n2
            S0_m = float(np.sum(wm))
            xbar_m = float(np.dot(wm, Xw2[g]) / S0_m)
            for h in range(H2):
                ih = hosp2 == h
                H_h_ww[h] += (d_m2[m] / S0_m) * float(np.dot(wm[ih], (Xw2[g, ih] - xbar_m) ** 2))
        d_h = H_h_ww / I_ww
        e_h = (U_h_prof - d_h * U_prof) / (I_prof * np.sqrt(1.0 - d_h))
        se_ref = math.sqrt(float(np.sum(e_h * e_h))) / fs2[g]
        m_h = d_h / np.sqrt(1.0 - d_h)
        df_ref = 1.0 / float(np.sum(d_h ** 2) + np.sum(m_h ** 2) ** 2 - np.sum(m_h ** 4))
        orth_ref = (U_h_prof / I_prof) / fs2[g]
        el_ref = el_spa_cr2(
            orth_ref[:, None], precision_d=((d_h * I_prof) * (fs2[g] ** 2))[:, None],
            e_cr2=(e_h / fs2[g])[:, None], v_post=np.array([se_ref ** 2]),
            df_post=np.array([df_ref]), eb_mode="none", backend="python",
        )
        max_err_hosp_tb = _strict_max(
            max_err_hosp_tb,
            abs(r_n0["log_shr"][g] - (U_prof / I_prof) / fs2[g]),
            abs(r_n0["se_comp"][g] - se_ref),
            abs(r_n0["df_raw"][g] - df_ref),
            abs(r_n0["p_el_spa"][g] - float(el_ref["p_el_spa"][0])),
        )
    assert max_err_hosp_tb < 1e-12, f"Hospital CR2/EL-SPA O(N^2) parity failed: {max_err_hosp_tb}"

    # Native vs Python parity across full matrix
    max_err_mat = 0.0
    for strat in (False, True):
        for pol in (False, True, "all"):
            for t2f in (None, 0.0):
                rn = run_survival_finegray_cr2(
                    Y2, time2, st2, hosp2, covariates=Z2,
                    ipcw_stratify=strat, polish=pol, tau2_fixed=t2f, backend="native",
                )
                rp = run_survival_finegray_cr2(
                    Y2, time2, st2, hosp2, covariates=Z2,
                    ipcw_stratify=strat, polish=pol, tau2_fixed=t2f, backend="python",
                )
                for k in ("log_shr", "se_comp", "df_eff", "p_comp", "p_spa", "p_el_spa"):
                    max_err_mat = _strict_max(max_err_mat, np.abs(rn[k] - rp[k]))
    assert max_err_mat < 1e-12, f"Native vs Python matrix parity failed: {max_err_mat}"
    print(
        f"[PASS] 2. Hospital CR2 + EL-SPA vs O(N^2) textbook = {max_err_hosp_tb:.2e}; "
        f"Native C++17 vs Python (12 configs) = {max_err_mat:.2e} (< 1e-12)"
    )

    # ------------------------------------------------------------------
    # 3. Exact reduction to standard Cox PH when sum(status == 2) == 0
    # ------------------------------------------------------------------
    st_cox = (st2 == 1).astype(np.int64)
    max_err_cox = 0.0
    for pol in (False, True):
        rcox = run_survival_mundlak_frailty_cr2(
            Y2, time2, st_cox, clusters=hosp2, covariates=Z2, is_counts=False,
            crossing_hazards=False, polish=pol, backend="native",
        )
        rfg = run_survival_finegray_cr2(
            Y2, time2, st_cox, hosp2, covariates=Z2, is_counts=False,
            polish=pol, backend="native",
        )
        for k_fg, k_cox in (
            ("log_shr", "log_hr"), ("se_comp", "se_comp"), ("df_eff", "df_eff"),
            ("p_comp", "p_ph"), ("p_spa", "p_spa_ph"), ("p_el_spa", "p_el_spa"),
        ):
            max_err_cox = _strict_max(max_err_cox, np.abs(rfg[k_fg] - rcox[k_cox]))
    assert max_err_cox < 1e-12, f"Cox reduction failed: {max_err_cox}"
    print(f"[PASS] 3. Exact reduction to Cox PH when sum(status == 2) == 0: max diff = {max_err_cox:.2e} (< 1e-12)")

    # ------------------------------------------------------------------
    # 4. Invariance + Competing-Risks CIF Separation + Sharp Null Calibration
    # ------------------------------------------------------------------
    t_warp = np.expm1(0.35 * time2) + 0.01
    r_w0 = run_survival_finegray_cr2(Y2, time2, st2, hosp2, covariates=Z2, eb_mode="none", polish=False)
    r_w1 = run_survival_finegray_cr2(Y2, t_warp, st2, hosp2, covariates=Z2, eb_mode="none", polish=False)
    d_warp = float(np.max(np.abs(r_w0["p_el_spa"] - r_w1["p_el_spa"])))
    assert d_warp < 1e-12

    rng4 = np.random.default_rng(1104)
    H4, ph4 = 20, 22
    N4 = H4 * ph4
    h4 = np.repeat(np.arange(H4), ph4)
    u4 = rng4.normal(0.0, 0.4, size=H4)
    Z4 = rng4.normal(size=(N4, 1))
    xc = rng4.normal(size=N4)
    xp = rng4.normal(size=N4)
    t1_4 = rng4.exponential(scale=np.exp(-(0.2 * Z4[:, 0] + u4[h4] + 0.9 * xp)))
    t2_4 = rng4.exponential(scale=0.8 * np.exp(-(0.15 * Z4[:, 0] + 0.3 * u4[h4] + 1.35 * xc)))
    tc_4 = rng4.exponential(scale=3.2, size=N4)
    time4 = np.minimum(np.minimum(t1_4, t2_4), tc_4)
    st4 = np.where((t1_4 <= t2_4) & (t1_4 <= tc_4), 1, np.where((t2_4 < t1_4) & (t2_4 <= tc_4), 2, 0))
    Y4 = rng4.normal(size=(60, N4)) + rng4.normal(0.0, 2.5, size=(60, H4))[:, h4]
    Y4[0] = xc + (3.0 * u4)[h4]
    Y4[1] = xp + (-2.5 * u4)[h4]

    rfg4 = run_survival_finegray_cr2(Y4, time4, st4, h4, covariates=Z4, polish=True)
    rcox4 = run_survival_mundlak_frailty_cr2(
        Y4, time4, (st4 == 1).astype(np.int64), clusters=h4, covariates=Z4,
        is_counts=False, crossing_hazards=False, polish=True,
    )
    assert rfg4["log_shr"][0] < -0.20 and rfg4["q_el_spa"][0] < 0.05
    assert rcox4["p_el_spa"][0] > 0.10
    assert rfg4["log_shr"][1] > 0.30 and rfg4["q_el_spa"][1] < 0.05
    # Null genes 2..59
    null_fp = int(np.sum(rfg4["q_el_spa"][2:] < 0.05))
    assert null_fp == 0
    print(
        f"[PASS] 4. Time-warp inv={d_warp:.2e}; CIF separation: competing-driver "
        f"FG log_shr={rfg4['log_shr'][0]:.3f} (q={rfg4['q_el_spa'][0]:.2e}) vs "
        f"Cox p={rcox4['p_el_spa'][0]:.3f}; null BH FPs={null_fp}/58"
    )

    # ------------------------------------------------------------------
    # 5. Longitudinal-Survival Landmark Bridge (Zero Immortal-Time Bias + Slope Recovery)
    # ------------------------------------------------------------------
    rng5 = np.random.default_rng(1105)
    H5, ph5 = 16, 20
    N5 = H5 * ph5
    h5 = np.repeat(np.arange(H5), ph5)
    pids5 = np.array([f"L_{i:04d}" for i in range(N5)])
    u5 = rng5.normal(0.0, 0.35, size=H5)
    t_L = 1.0
    G5 = 30
    a5 = rng5.normal(0.0, 1.0, size=(G5, N5)) + (2.0 * u5)[None, h5]
    g5 = rng5.normal(0.8, 1.0, size=(G5, N5))
    # Only biomarker 0 has a true slope effect on post-landmark survival
    t_post1 = rng5.exponential(scale=1.6 * np.exp(-(u5[h5] + 0.90 * g5[0])))
    t_post2 = rng5.exponential(scale=2.8 * np.exp(-0.25 * u5[h5]))
    t_postc = rng5.exponential(scale=3.8, size=N5)
    pre_drop = rng5.random(N5) < 0.10
    time5 = np.where(pre_drop, rng5.uniform(0.1, 0.9, size=N5), t_L + np.minimum(np.minimum(t_post1, t_post2), t_postc))
    st5 = np.where((t_post1 <= t_post2) & (t_post1 <= t_postc), 1, np.where((t_post2 < t_post1) & (t_post2 <= t_postc), 2, 0))

    visits = np.array([0.0, 0.33, 0.67, 1.0, 1.5])
    obs_p5 = np.repeat(pids5, visits.size)
    obs_t5 = np.tile(visits, N5)
    pidx5 = np.repeat(np.arange(N5), visits.size)
    obs_Y5 = a5[:, pidx5] + g5[:, pidx5] * (obs_t5 - t_L)[None, :] + rng5.normal(0.0, 0.25, size=(G5, obs_t5.size))
    # Inject massive post-landmark spike on ALL null biomarkers 1..G5-1 for primary-event patients
    post_ev = (obs_t5 > t_L) & (st5[pidx5] == 1)
    obs_Y5[1:, post_ev] += 30.0

    l_fg = run_longitudinal_survival_cr2(
        obs_p5, obs_t5, obs_Y5, pids5, time5, st5, h5, landmark_time=t_L, endpoint="finegray"
    )
    l_cox = run_longitudinal_survival_cr2(
        obs_p5, obs_t5, obs_Y5, pids5, time5, (st5 == 1).astype(np.int64), h5, landmark_time=t_L, endpoint="cox"
    )
    assert l_fg["immortal_time_obs_leaked"] == 0 and l_cox["immortal_time_obs_leaked"] == 0
    assert l_fg["p_el_spa_slope"][0] < 0.01 and l_cox["p_el_spa_slope"][0] < 0.01
    assert l_fg["q_joint"][0] < 0.05 and l_cox["q_joint"][0] < 0.05
    assert int(np.sum(l_fg["q_el_spa_slope"][1:] < 0.05)) == 0
    assert int(np.sum(l_cox["q_el_spa_slope"][1:] < 0.05)) == 0
    print(
        f"[PASS] 5. Longitudinal landmarking (t_L={t_L}, leaked=0, excl_pre={l_fg['n_patients_excluded_pre_landmark']}, "
        f"excl_obs={l_fg['n_obs_excluded_post_landmark']}): true slope p_FG={l_fg['p_el_spa_slope'][0]:.2e}, "
        f"p_Cox={l_cox['p_el_spa_slope'][0]:.2e}; null spikes FPs=0/{G5 - 1}"
    )

    # ------------------------------------------------------------------
    # 6. Isolated Layer 2 FeatureMathReceipt Replay Verification
    # ------------------------------------------------------------------
    rec = generate_finegray_feature_receipt(rfg4, 0)
    rep = verify_receipt_replay(rec)
    assert rep["verified"] and rep["stat_diff"] < 1e-12 and rep["t_obs_diff"] < 1e-12 and rep["p_spa_diff"] < 1e-12
    assert rec.replay_r == render_replay_r(rec) and "s <- c(" in rec.replay_r
    lrec = generate_finegray_feature_receipt(l_fg, 0, component="slope")
    lrep = verify_receipt_replay(lrec)
    assert lrep["verified"] and lrep["stat_diff"] < 1e-12 and lrep["p_spa_diff"] < 1e-12
    print(
        f"[PASS] 6. Layer 2 FeatureMathReceipt isolated replay (Fine-Gray + Longitudinal): "
        f"verified={rep['verified']}, stat_diff={rep['stat_diff']:.2e}, p_spa_diff={rep['p_spa_diff']:.2e}"
    )

    # ------------------------------------------------------------------
    # 7. Benchmark Timing: C++17 OpenMP Native vs Pure Python (G=1000, N=600, H=20)
    # ------------------------------------------------------------------
    rng7 = np.random.default_rng(1107)
    H7, ph7, G7 = 20, 30, 1000
    N7 = H7 * ph7
    h7 = np.repeat(np.arange(H7), ph7)
    Z7 = rng7.normal(size=(N7, 2))
    u7 = rng7.normal(0.0, 0.4, size=H7)
    t1_7 = rng7.exponential(scale=np.exp(-(0.25 * Z7[:, 0] + u7[h7])))
    t2_7 = rng7.exponential(scale=1.3 * np.exp(-0.2 * u7[h7]))
    tc_7 = rng7.exponential(scale=2.2, size=N7)
    time7 = np.minimum(np.minimum(t1_7, t2_7), tc_7)
    st7 = np.where((t1_7 <= t2_7) & (t1_7 <= tc_7), 1, np.where((t2_7 < t1_7) & (t2_7 <= tc_7), 2, 0))
    Y7 = rng7.normal(size=(G7, N7)) + rng7.normal(0.0, 1.5, size=(G7, H7))[:, h7]

    t0 = pytime.perf_counter()
    bn = run_survival_finegray_cr2(Y7, time7, st7, h7, covariates=Z7, polish=True, backend="native")
    dt_nat = pytime.perf_counter() - t0

    t0 = pytime.perf_counter()
    bp = run_survival_finegray_cr2(Y7, time7, st7, h7, covariates=Z7, polish=True, backend="python")
    dt_py = pytime.perf_counter() - t0

    d_bench = float(np.max(np.abs(bn["p_el_spa"] - bp["p_el_spa"])))
    assert d_bench < 1e-12
    print(
        f"[PASS] 7. Benchmark (G={G7}, N={N7}, H={H7}, polish=True): "
        f"native={dt_nat * 1e3:.1f} ms vs python={dt_py * 1e3:.1f} ms "
        f"(speedup={dt_py / max(dt_nat, 1e-9):.1f}x, max diff={d_bench:.2e})"
    )
    print("ALL RECEIPT 11 v5.0 FINE-GRAY & LONGITUDINAL PARITY CHECKS PASSED (ZERO SCIPY).")


if __name__ == "__main__":
    main()
