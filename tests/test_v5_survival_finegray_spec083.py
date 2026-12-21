"""QuickMAFFS v5.0 Spec 08.3 Tests: Fine-Gray Competing Risks + Longitudinal-Survival Landmarking.

Verifies all Spec 08.3 mathematical, statistical, and engineering invariants with strict
zero-SciPy enforcement:
  1. Exact (< 1e-12) parity between O(N) C++17 native, O(N) Python, and brute-force O(N^2)
     textbook Fine-Gray (log-likelihood, score, Hessian, log_shr, naive score residuals,
     Fine & Gray 1999 eqs. 9-10 IPCW censoring-martingale influence psi_j^IPCW, hospital
     Bell-McCaffrey CR2 SE, and EL-SPA-CR2), including tied event/censoring times.
  2. Exact (< 1e-12) reduction to standard Cox PH (`run_survival_mundlak_frailty_cr2`) when
     `sum(status == 2) == 0`.
  3. Right-tail IPCW weight capping (`max_ipcw_weight`), custom event codes, `is_counts=True`,
     hospital-offset invariance, monotone time invariance, and Wave 0C V1/V5 parity.
  4. Competing-risks bias separation (competing-mortality driver causes negative SHR / CIF
     reduction in Fine-Gray while Cox PH calls it null) & multi-hospital null calibration.
  5. Causal two-stage longitudinal-survival landmarking (`run_longitudinal_survival_cr2`):
     zero immortal-time bias, exact invariance to post-landmark measurements, true slope &
     level recovery, exact 2-df joint omnibus test, and both `cox` and `finegray` endpoints.
  6. Layer 2 `generate_finegray_feature_receipt` passing isolated `verify_receipt_replay`
     (zero quickmaffs, zero scipy) with canonical Base-R replay snippet.
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from quickmaffs._special import t_sf_two_sided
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
from quickmaffs.receipts import (
    format_receipt_markdown,
    render_replay_r,
    verify_receipt_replay,
)
from quickmaffs.survival_backend import has_finegray_native, has_survival_native

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Independent Brute-Force O(N^2) Textbook Fine-Gray (1999) Reference
# ---------------------------------------------------------------------------


def _ref_km_censoring_left_continuous(
    time: np.ndarray,
    status: np.ndarray,
    strata: np.ndarray,
    n_strata: int,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Textbook left-continuous KM censoring survival G_hat(t^-) per stratum.

    Breaks ties with events (status in {1, 2}) strictly BEFORE censorings (status == 0),
    per Fine & Gray (1999) / R `cmprsk::crr`.
    """
    N = time.size
    G_minus = np.ones(N, dtype=np.float64)
    tables: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s in range(n_strata):
        in_s = strata == s
        t_s = time[in_s]
        st_s = status[in_s]
        cens_times = np.unique(t_s[st_s == 0])
        n_c = cens_times.size
        pi_c = np.zeros(n_c, dtype=np.float64)
        dC_c = np.zeros(n_c, dtype=np.float64)
        g_post = np.ones(n_c, dtype=np.float64)
        g_cur = 1.0
        for k, u in enumerate(cens_times):
            # At risk for censoring at u: all T_j > u plus censored T_j == u
            # (since events at u occur strictly before censorings at u).
            at_risk = np.sum((t_s > u) | ((t_s == u) & (st_s == 0)))
            dc = np.sum((t_s == u) & (st_s == 0))
            pi_c[k] = float(at_risk)
            dC_c[k] = float(dc)
            g_cur = g_cur * max(float(at_risk - dc), 0.0) / max(float(at_risk), 1.0)
            g_post[k] = max(g_cur, 0.0)
        tables.append((cens_times, pi_c, dC_c))
        for i in np.flatnonzero(in_s):
            # Left-continuous G(T_i^-): product over all censoring times u < T_i
            pos = int(np.searchsorted(cens_times, time[i], side="left"))
            G_minus[i] = 1.0 if pos == 0 else g_post[pos - 1]
    return G_minus, tables


def _ref_eval_G_left(t_val: float, cens_times: np.ndarray, pi_c: np.ndarray, dC_c: np.ndarray) -> float:
    g = 1.0
    for k in range(cens_times.size):
        if cens_times[k] < t_val:
            g *= max(pi_c[k] - dC_c[k], 0.0) / max(pi_c[k], 1.0)
        else:
            break
    return max(g, 0.0)


def ref_bruteforce_finegray_o_n2(
    X: np.ndarray,
    time: np.ndarray,
    status: np.ndarray,
    beta: np.ndarray,
    *,
    strata: np.ndarray | None = None,
    n_strata: int = 1,
    max_ipcw_weight: float = float("inf"),
) -> dict[str, np.ndarray | float]:
    """Explicit O(N^2) pairwise Fine-Gray (1999) reference (no prefix/suffix factorization)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    N, p = X.shape
    time = np.asarray(time, dtype=np.float64)
    status = np.asarray(status, dtype=np.int64)
    beta = np.asarray(beta, dtype=np.float64).reshape(p)
    if strata is None:
        strata = np.zeros(N, dtype=np.int64)
        n_strata = 1
    else:
        strata = np.asarray(strata, dtype=np.int64)

    G_minus, tables = _ref_km_censoring_left_continuous(time, status, strata, n_strata)
    eta = X @ beta
    w = np.exp(eta)

    ev_times = np.unique(time[status == 1])
    M = ev_times.size
    d_m = np.array([np.sum((status == 1) & (time == tm)) for tm in ev_times], dtype=np.float64)

    # Explicit pairwise Fine-Gray weight matrix W_fg[m, j]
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
                g_tm = 0.0 if (n_strata > 1 and tm > t_max_by_stratum[s]) else _ref_eval_G_left(tm, *tables[s])
                W_fg[m, j] = min(g_tm / max(G_minus[j], 1e-12), max_ipcw_weight)

    S0 = np.zeros(M, dtype=np.float64)
    S1 = np.zeros((M, p), dtype=np.float64)
    S2 = np.zeros((M, p, p), dtype=np.float64)
    Xbar = np.zeros((M, p), dtype=np.float64)
    for m in range(M):
        wj = W_fg[m] * w
        S0[m] = float(np.sum(wj))
        S1[m] = wj @ X
        Xbar[m] = S1[m] / S0[m]
        S2[m] = (X.T * wj) @ X

    ll = float(np.sum(eta[status == 1]) - np.sum(d_m * np.log(S0)))
    score = np.zeros(p, dtype=np.float64)
    hess = np.zeros((p, p), dtype=np.float64)
    for m, tm in enumerate(ev_times):
        ev_at_m = (status == 1) & (time == tm)
        score += np.sum(X[ev_at_m] - Xbar[m], axis=0)
        hess += d_m[m] * (S2[m] / S0[m] - np.outer(Xbar[m], Xbar[m]))

    # Explicit pairwise naive score residuals u_j^naive
    u_naive = np.zeros((N, p), dtype=np.float64)
    dH0 = d_m / S0
    for j in range(N):
        if status[j] == 1:
            m_j = int(np.searchsorted(ev_times, time[j]))
            u_naive[j] += X[j] - Xbar[m_j]
        for m in range(M):
            if W_fg[m, j] > 0.0:
                u_naive[j] -= W_fg[m, j] * w[j] * dH0[m] * (X[j] - Xbar[m])

    # Explicit O(N^2) Fine & Gray (1999) eqs. 9-10 IPCW censoring-martingale influence psi_j^IPCW
    psi_ipcw = np.zeros((N, p), dtype=np.float64)
    for s in range(n_strata):
        cens_times, pi_c, dC_c = tables[s]
        in_s = np.flatnonzero(strata == s)
        for k, u in enumerate(cens_times):
            # q(u) = + sum_{m: t_m > u} sum_{i in s: T_i <= u, st_i == 2} (X_i - Xbar_m) * W_fg[m, i] * w_i * dH0[m]
            # (since d log W_fg[m, i] / d Lambda^C(u) = -1 and d U / d Xbar_m = -d_m => (-1)*(-1) = +1)
            q_u = np.zeros(p, dtype=np.float64)
            for m, tm in enumerate(ev_times):
                if tm <= u:
                    continue
                for i in in_s:
                    if status[i] == 2 and time[i] <= u:
                        q_u += (X[i] - Xbar[m]) * W_fg[m, i] * w[i] * dH0[m]
            # Exact finite-sample KM jump derivative: Q(u) / (Y_C(u) - d_C(u)) times dM_j^{C,s}(u)
            rem = pi_c[k] - dC_c[k]
            ratio = (q_u / rem) if rem > 0.0 else np.zeros(p, dtype=np.float64)
            lam_c = dC_c[k] / max(pi_c[k], 1.0)
            for j in in_s:
                is_cens_at_u = 1.0 if (status[j] == 0 and time[j] == u) else 0.0
                at_risk_u = 1.0 if (time[j] > u or (status[j] == 0 and time[j] == u)) else 0.0
                dM_j = is_cens_at_u - at_risk_u * lam_c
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
        "G_minus": G_minus,
    }


def _simulate_competing_risks_cohort(
    seed: int = 2026,
    H: int = 12,
    per_h: int = 14,
    G: int = 16,
    *,
    tau_frailty: float = 0.45,
    beta_primary_0: float = 0.85,
    beta_comp_1: float = 1.15,
    tie_grid: float | None = None,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    N = H * per_h
    hospitals = np.repeat(np.arange(H), per_h)
    Z = rng.normal(size=(N, 2))
    u_h = rng.normal(0.0, tau_frailty, size=H)

    x_sig0 = rng.normal(size=N)
    x_sig1 = rng.normal(size=N)

    # Cause-specific hazards for primary (1) and competing (2)
    eta1 = 0.30 * Z[:, 0] - 0.20 * Z[:, 1] + u_h[hospitals] + beta_primary_0 * x_sig0
    eta2 = -0.25 * Z[:, 0] + 0.15 * Z[:, 1] + 0.4 * u_h[hospitals] + beta_comp_1 * x_sig1
    t1 = rng.exponential(scale=np.exp(-eta1))
    t2 = rng.exponential(scale=1.25 * np.exp(-eta2))
    tc = rng.exponential(scale=1.9, size=N)

    time = np.minimum(np.minimum(t1, t2), tc)
    status = np.zeros(N, dtype=np.int64)
    status[(t1 <= t2) & (t1 <= tc)] = 1
    status[(t2 < t1) & (t2 <= tc)] = 2
    if tie_grid is not None:
        time = np.maximum(np.round(time / tie_grid) * tie_grid, tie_grid)

    # Strong hospital batch offsets to test Mundlak invariance
    Y = rng.normal(size=(G, N)) + rng.normal(0.0, 2.5, size=(G, H))[:, hospitals]
    Y[0] = x_sig0 + (3.0 * u_h)[hospitals]
    Y[1] = x_sig1 + (-2.5 * u_h)[hospitals]
    return {
        "Y": Y,
        "time": time,
        "status": status,
        "hospitals": hospitals,
        "Z": Z,
        "u_h": u_h,
    }


# ---------------------------------------------------------------------------
# 1. Strict Zero-SciPy Subprocess Verification
# ---------------------------------------------------------------------------


def test_zero_scipy_subprocess_end_to_end():
    """All Spec 08.3 APIs + isolated receipt replay execute with scipy/pandas/anndata blocked."""
    code = r"""
import sys
for mod in ("scipy", "pandas", "anndata", "patsy"):
    sys.modules[mod] = None

import numpy as np
from quickmaffs.plugins.survival import (
    fit_finegray_single,
    generate_finegray_feature_receipt,
    run_longitudinal_survival_cr2,
    run_survival_finegray_cr2,
)
from quickmaffs.receipts import verify_receipt_replay

rng = np.random.default_rng(7)
H, per_h, G = 8, 12, 6
N = H * per_h
hosp = np.repeat(np.arange(H), per_h)
t = rng.exponential(1.2, size=N)
st = rng.choice([0, 1, 2], size=N, p=[0.3, 0.4, 0.3])
Y = rng.normal(size=(G, N))

fg_single = fit_finegray_single(Y[:2].T, t, st, backend="auto")
assert fg_single["converged"] and np.all(np.isfinite(fg_single["beta"]))

res = run_survival_finegray_cr2(Y, t, st, hosp, backend="auto")
assert res["testable"].all()
rec = generate_finegray_feature_receipt(res, 0)
rep = verify_receipt_replay(rec)
assert rep["verified"] and rep["stat_diff"] < 1e-12 and rep["p_spa_diff"] < 1e-12

pids = np.array([f"P{i}" for i in range(N)])
obs_p = np.repeat(pids, 3)
obs_t = np.tile(np.array([0.0, 0.2, 0.4]), N)
obs_v = rng.normal(size=(3, obs_t.size))
lres = run_longitudinal_survival_cr2(
    obs_p, obs_t, obs_v, pids, t, st, hosp, landmark_time=0.35, endpoint="finegray"
)
assert lres["immortal_time_obs_leaked"] == 0
assert lres["n_obs_excluded_post_landmark"] == N
print("ZERO_SCIPY_OK")
"""
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_SCIPY_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Exact (< 1e-12) O(N) C++17 & Python vs Brute-Force O(N^2) Textbook Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ipcw_stratify", [False, True])
@pytest.mark.parametrize("tie_grid", [None, 0.25])
def test_finegray_single_o_n_vs_bruteforce_o_n2_parity(ipcw_stratify: bool, tie_grid: float | None):
    """Exact < 1e-12 parity on loglik, score, Hessian, u_naive, psi_ipcw, and MLE beta."""
    assert has_finegray_native(), "libquickmaffs_survival.so must export Fine-Gray kernels"
    rng = np.random.default_rng(1083 + int(ipcw_stratify) * 17 + (0 if tie_grid is None else 9))
    H, per_h = 5, 18
    N, p = H * per_h, 3
    hosp = np.repeat(np.arange(H), per_h)
    X = rng.normal(size=(N, p))
    t1 = rng.exponential(scale=np.exp(-(0.4 * X[:, 0] - 0.3 * X[:, 1])))
    t2 = rng.exponential(scale=1.2 * np.exp(-0.35 * X[:, 2]))
    tc = rng.exponential(scale=1.6, size=N)
    time = np.minimum(np.minimum(t1, t2), tc)
    status = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))
    if tie_grid is not None:
        time = np.maximum(np.round(time / tie_grid) * tie_grid, tie_grid)
    beta_probe = np.array([0.35, -0.42, 0.27], dtype=np.float64)

    ref = ref_bruteforce_finegray_o_n2(
        X, time, status, beta_probe,
        strata=hosp if ipcw_stratify else None,
        n_strata=H if ipcw_stratify else 1,
    )
    nat = fit_finegray_single(
        X, time, status, hospitals=hosp, ipcw_stratify=ipcw_stratify,
        beta_init=beta_probe, fit_mle=False, max_ipcw_weight=float("inf"), backend="native",
    )
    py = fit_finegray_single(
        X, time, status, hospitals=hosp, ipcw_stratify=ipcw_stratify,
        beta_init=beta_probe, fit_mle=False, max_ipcw_weight=float("inf"), backend="python",
    )

    for label, res in (("native", nat), ("python", py)):
        assert abs(res["loglik"] - ref["loglik"]) < 1e-12, f"{label} loglik mismatch"
        assert float(np.max(np.abs(res["score"] - ref["score"]))) < 1e-12, f"{label} score mismatch"
        assert float(np.max(np.abs(res["hessian"] - ref["hessian"]))) < 1e-12, f"{label} hessian mismatch"
        assert float(np.max(np.abs(res["u_naive"] - ref["u_naive"]))) < 1e-12, f"{label} u_naive mismatch"
        assert float(np.max(np.abs(res["psi_ipcw"] - ref["psi_ipcw"]))) < 1e-12, f"{label} psi_ipcw mismatch"
        assert float(np.max(np.abs(res["u_fg"] - ref["u_fg"]))) < 1e-12, f"{label} u_fg mismatch"
        # Exact zero-sum IPCW martingale property & total score identity
        assert float(np.max(np.abs(np.sum(res["psi_ipcw"], axis=0)))) < 1e-12
        assert float(np.max(np.abs(np.sum(res["u_fg"], axis=0) - res["score"]))) < 1e-12

    # Newton-Raphson MLE parity between native, Python, and textbook score == 0 check
    mle_nat = fit_finegray_single(
        X, time, status, hospitals=hosp, ipcw_stratify=ipcw_stratify,
        fit_mle=True, max_ipcw_weight=float("inf"), backend="native",
    )
    mle_py = fit_finegray_single(
        X, time, status, hospitals=hosp, ipcw_stratify=ipcw_stratify,
        fit_mle=True, max_ipcw_weight=float("inf"), backend="python",
    )
    assert mle_nat["converged"] and mle_py["converged"]
    assert float(np.max(np.abs(mle_nat["beta"] - mle_py["beta"]))) < 1e-12
    assert float(np.max(np.abs(mle_nat["score"]))) < 1e-11
    ref_mle = ref_bruteforce_finegray_o_n2(
        X, time, status, mle_nat["beta"],
        strata=hosp if ipcw_stratify else None,
        n_strata=H if ipcw_stratify else 1,
    )
    assert abs(mle_nat["loglik"] - ref_mle["loglik"]) < 1e-12
    assert float(np.max(np.abs(ref_mle["score"]))) < 1e-11
    assert float(np.max(np.abs(mle_nat["psi_ipcw"] - ref_mle["psi_ipcw"]))) < 1e-12


def test_finegray_batch_vs_bruteforce_hospital_cr2_and_el_spa():
    """Verify end-to-end hospital-clustered Fine-Gray + IPCW + CR2 + EL-SPA against O(N^2) textbook."""
    dat = _simulate_competing_risks_cohort(seed=3141, H=8, per_h=12, G=6, tie_grid=0.2)
    Y, time, status, hosp, Z = dat["Y"], dat["time"], dat["status"], dat["hospitals"], dat["Z"]
    H = 8
    N = time.size

    res_nat = run_survival_finegray_cr2(
        Y, time, status, hosp, covariates=Z,
        c_huber=float("inf"), eb_mode="none", decompose_covariates=False,
        polish=False, tau2_fixed=0.0, max_ipcw_weight=float("inf"), backend="native",
    )
    res_py = run_survival_finegray_cr2(
        Y, time, status, hosp, covariates=Z,
        c_huber=float("inf"), eb_mode="none", decompose_covariates=False,
        polish=False, tau2_fixed=0.0, max_ipcw_weight=float("inf"), backend="python",
    )
    assert res_nat["survival_backend"] == "native"
    assert res_py["survival_backend"] == "python"

    # Build explicit O(N^2) null & per-gene profiled score/CR2/EL-SPA reference
    Q_z, _ = _orthonormalize_mundlak_covariates(Z, hosp, H, decompose=False)
    r = Q_z.shape[1]
    gam0 = np.asarray(res_nat["null_fg_gamma"], dtype=np.float64)
    n_h = np.bincount(hosp, minlength=H).astype(np.float64)
    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), hosp] = 1.0
    Xw_all, MB_all, fscale_all, _ = _mundlak_center_winsorize_batch(Y, hosp, n_h, float("inf"), H_ind=H_ind)

    for g in range(Y.shape[0]):
        xw = Xw_all[g]
        xb = MB_all[g, hosp]
        X_full = np.column_stack([xw, xb, Q_z])
        beta_null = np.concatenate([[0.0, 0.0], gam0])
        ref = ref_bruteforce_finegray_o_n2(X_full, time, status, beta_null)

        I_full = ref["hessian"]
        U_full = ref["score"]
        I_ww = float(I_full[0, 0])
        I_wn = I_full[0, 1:]
        I_nn = I_full[1:, 1:]
        I_nn_inv = np.linalg.pinv(I_nn, rcond=1e-12, hermitian=True)
        U_prof = float(U_full[0] - I_wn @ (I_nn_inv @ U_full[1:]))
        I_prof = float(I_ww - I_wn @ (I_nn_inv @ I_wn))
        beta_std = U_prof / I_prof
        log_shr_ref = beta_std / fscale_all[g]

        # Hospital-summed IPCW-corrected score residuals & CR2
        U_fg_h = np.zeros((H, 1 + 1 + r), dtype=np.float64)
        for h in range(H):
            U_fg_h[h] = np.sum(ref["u_fg"][hosp == h], axis=0)
        U_h_prof = U_fg_h[:, 0] - U_fg_h[:, 1:] @ (I_nn_inv @ I_wn)

        # Per-hospital leverage H_{h,ww} from explicit pairwise weights
        W_fg = ref["W_fg"]
        w_null = np.exp(Q_z @ gam0)
        ev_times = np.unique(time[status == 1])
        d_m = np.array([np.sum((status == 1) & (time == tm)) for tm in ev_times], dtype=np.float64)
        H_h_ww = np.zeros(H, dtype=np.float64)
        for m, tm in enumerate(ev_times):
            wm = W_fg[m] * w_null
            S0_m = float(np.sum(wm))
            xbar_m = float(np.dot(wm, xw) / S0_m)
            dH0_m = d_m[m] / S0_m
            for h in range(H):
                ih = hosp == h
                H_h_ww[h] += dH0_m * float(np.dot(wm[ih], (xw[ih] - xbar_m) ** 2))

        d_h = H_h_ww / I_ww
        e_h = (U_h_prof - d_h * U_prof) / (I_prof * np.sqrt(1.0 - d_h))
        V_cr2_ref = float(np.sum(e_h * e_h))
        m_h = d_h / np.sqrt(1.0 - d_h)
        df_ref = 1.0 / float(np.sum(d_h ** 2) + np.sum(m_h ** 2) ** 2 - np.sum(m_h ** 4))
        se_ref = math.sqrt(V_cr2_ref) / fscale_all[g]

        # Compare both native and Python against O(N^2) textbook
        for res in (res_nat, res_py):
            assert abs(res["score_u_prof"][g] - U_prof) < 1e-12
            assert abs(res["info_prof_std"][g] - I_prof) < 1e-12
            assert abs(res["log_shr"][g] - log_shr_ref) < 1e-12
            assert abs(res["V_cr2_std"][g] - V_cr2_ref) < 1e-12
            assert abs(res["se_comp"][g] - se_ref) < 1e-12
            assert abs(res["df_raw"][g] - df_ref) < 1e-12
            orth_ref = (U_h_prof / I_prof) / fscale_all[g]
            assert float(np.max(np.abs(res["donor_evidence"].orth_scores[:, g] - orth_ref))) < 1e-12
            el_ref = el_spa_cr2(
                orth_ref[:, None],
                precision_d=((d_h * I_prof) * (fscale_all[g] ** 2))[:, None],
                e_cr2=(e_h / fscale_all[g])[:, None],
                v_post=np.array([se_ref ** 2]),
                df_post=np.array([df_ref]),
                eb_mode="none",
                backend="python",
            )
            assert abs(res["p_el_spa"][g] - float(el_ref["p_el_spa"][0])) < 1e-12


@pytest.mark.parametrize("ipcw_stratify", [False, True])
@pytest.mark.parametrize("polish", [False, True, "all"])
@pytest.mark.parametrize("tau2_fixed", [None, 0.0])
def test_finegray_native_vs_python_full_matrix_parity(ipcw_stratify: bool, polish: bool | str, tau2_fixed: float | None):
    """Exact < 1e-12 native C++17 OpenMP vs Python parity across all Fine-Gray configurations."""
    dat = _simulate_competing_risks_cohort(seed=5050, H=10, per_h=14, G=16, tie_grid=0.25)
    rn = run_survival_finegray_cr2(
        dat["Y"], dat["time"], dat["status"], dat["hospitals"], covariates=dat["Z"],
        ipcw_stratify=ipcw_stratify, polish=polish, tau2_fixed=tau2_fixed,
        eb_mode="matrix_eb", backend="native",
    )
    rp = run_survival_finegray_cr2(
        dat["Y"], dat["time"], dat["status"], dat["hospitals"], covariates=dat["Z"],
        ipcw_stratify=ipcw_stratify, polish=polish, tau2_fixed=tau2_fixed,
        eb_mode="matrix_eb", backend="python",
    )
    assert rn["survival_backend"] == "native" and rp["survival_backend"] == "python"
    assert rn["n_polished_null"] == rp["n_polished_null"]
    assert rn["n_polished_full"] == rp["n_polished_full"]
    if polish == "all":
        assert rn["n_polished_full"] == dat["Y"].shape[0]
    for k in (
        "log_shr", "se_comp", "se_model", "t_stat", "df_eff", "df_raw",
        "p_comp", "p_spa", "p_el_spa", "score_u_prof", "info_prof_std",
        "V_cr2_std", "loglik",
    ):
        diff = float(np.max(np.abs(np.asarray(rn[k]) - np.asarray(rp[k]))))
        assert diff < 1e-12, f"Native vs Python mismatch on {k} ({ipcw_stratify=}, {polish=}, {tau2_fixed=}): {diff}"
    assert float(np.max(np.abs(rn["donor_evidence"].orth_scores - rp["donor_evidence"].orth_scores))) < 1e-12


# ---------------------------------------------------------------------------
# 3. Exact (< 1e-12) Reduction to Cox PH When sum(status == 2) == 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("polish", [False, True])
@pytest.mark.parametrize("tau2_fixed", [None, 0.0])
def test_finegray_exact_reduction_to_cox_when_no_competing_events(polish: bool, tau2_fixed: float | None):
    """When sum(status == 2) == 0, Fine-Gray MUST match Cox PH to < 1e-12."""
    assert has_survival_native() and has_finegray_native()
    rng = np.random.default_rng(9090)
    H, per_h, G = 12, 16, 18
    N = H * per_h
    hosp = np.repeat(np.arange(H), per_h)
    Z = rng.normal(size=(N, 2))
    u_h = rng.normal(0.0, 0.5, size=H)
    xs = rng.normal(size=N)
    te = rng.exponential(scale=np.exp(-(0.3 * Z[:, 0] + u_h[hosp] + 0.9 * xs)))
    tc = rng.exponential(scale=2.0, size=N)
    time = np.maximum(np.round(np.minimum(te, tc) / 0.1) * 0.1, 0.1)
    event = (te <= tc).astype(np.int64)
    Y = rng.normal(size=(G, N)) + rng.normal(0.0, 2.0, size=(G, H))[:, hosp]
    Y[0] = xs + (3.0 * u_h)[hosp]
    Y[1] = -0.75 * xs + (-2.0 * u_h)[hosp]

    rcox = run_survival_mundlak_frailty_cr2(
        Y, time, event, clusters=hosp, covariates=Z, is_counts=False,
        crossing_hazards=False, polish=polish, tau2_fixed=tau2_fixed, backend="native",
    )
    rfg_nat = run_survival_finegray_cr2(
        Y, time, event, hosp, covariates=Z, is_counts=False,
        polish=polish, tau2_fixed=tau2_fixed, backend="native",
    )
    rfg_py = run_survival_finegray_cr2(
        Y, time, event, hosp, covariates=Z, is_counts=False,
        polish=polish, tau2_fixed=tau2_fixed, backend="python",
    )

    assert rfg_nat["n_competing_events"] == 0
    for rfg in (rfg_nat, rfg_py):
        assert abs(rfg["frailty_tau2"] - rcox["frailty_tau2"]) < 1e-12
        assert abs(rfg["frailty_laplace_ll"] - rcox["frailty_laplace_ll"]) < 1e-12
        assert float(np.max(np.abs(rfg["frailty_u"] - rcox["frailty_u"]))) < 1e-12
        assert rfg["n_polished_full"] == rcox["n_polished_full"]
        for k_fg, k_cox in (
            ("log_shr", "log_hr"),
            ("subdist_hr", "hazard_ratio"),
            ("se_comp", "se_comp"),
            ("se_model", "se_model"),
            ("t_stat", "t_stat"),
            ("df_eff", "df_eff"),
            ("p_comp", "p_ph"),
            ("p_spa", "p_spa_ph"),
            ("p_el_spa", "p_el_spa"),
        ):
            diff = float(np.max(np.abs(np.asarray(rfg[k_fg]) - np.asarray(rcox[k_cox]))))
            assert diff < 1e-12, f"Cox reduction mismatch on {k_fg}/{k_cox}: {diff}"


# ---------------------------------------------------------------------------
# 4. Invariance, Capping, Custom Codes, Counts, and Wave 0C V1/V5 Hardening
# ---------------------------------------------------------------------------


def test_finegray_invariance_capping_and_wave0c_streaming(monkeypatch):
    """Hospital-offset invariance, monotone time invariance, IPCW capping, custom codes, and V5 streaming."""
    import quickmaffs.plugins.survival as surv_mod

    dat = _simulate_competing_risks_cohort(seed=4242, H=10, per_h=16, G=14)
    Y, time, status, hosp, Z = dat["Y"], dat["time"], dat["status"], dat["hospitals"], dat["Z"]
    G, N = Y.shape
    H = 10

    # 1. Exact monotone time invariance
    t_mono = np.expm1(0.4 * time) + 0.05
    r_base = run_survival_finegray_cr2(Y, time, status, hosp, covariates=Z, eb_mode="none", polish=False)
    r_mono = run_survival_finegray_cr2(Y, t_mono, status, hosp, covariates=Z, eb_mode="none", polish=False)
    for k in ("log_shr", "se_comp", "p_comp", "p_el_spa", "frailty_laplace_ll"):
        assert float(np.max(np.abs(np.asarray(r_base[k]) - np.asarray(r_mono[k])))) < 1e-12

    # 2. Exact hospital offset invariance (when between-hospital expression is shifted arbitrarily)
    rng = np.random.default_rng(99)
    Y_shift = Y + rng.uniform(-250.0, 250.0, size=(G, H))[:, hosp]
    n_h = np.bincount(hosp, minlength=H).astype(np.float64)
    H_ind = np.zeros((N, H), dtype=np.float64)
    H_ind[np.arange(N), hosp] = 1.0
    Xw1, _, fs1, _ = _mundlak_center_winsorize_batch(Y, hosp, n_h, 1.8, H_ind=H_ind)
    Xw2, _, fs2, _ = _mundlak_center_winsorize_batch(Y_shift, hosp, n_h, 1.8, H_ind=H_ind)
    assert float(np.max(np.abs(Xw1 - Xw2))) < 1e-12
    assert float(np.max(np.abs(fs1 - fs2))) < 1e-12

    # 3. Custom event codes (primary=3, competing=7)
    st_custom = np.where(status == 1, 3, np.where(status == 2, 7, 0))
    r_cust = run_survival_finegray_cr2(
        Y, time, st_custom, hosp, covariates=Z, primary_event=3, competing_event=7,
        eb_mode="none", polish=False,
    )
    assert float(np.max(np.abs(r_cust["log_shr"] - r_base["log_shr"]))) < 1e-12
    assert float(np.max(np.abs(r_cust["p_el_spa"] - r_base["p_el_spa"]))) < 1e-12

    # 4. Heavy early censoring: complete weight ratio w_{ij} = G(t_i^-)/G(T_j^-) <= 1.0 is never truncated
    st_cap = status.copy()
    ord_t = np.argsort(time)
    # Mark early 60% as censored except a few competing events, late times as primary + competing
    st_cap[ord_t[: int(0.6 * N)]] = 0
    st_cap[ord_t[int(0.58 * N) : int(0.65 * N)]] = 2
    st_cap[ord_t[int(0.70 * N) :]] = 1
    rcap_nat = run_survival_finegray_cr2(
        Y, time, st_cap, hosp, max_ipcw_weight=2.0, backend="native"
    )
    rcap_py = run_survival_finegray_cr2(
        Y, time, st_cap, hosp, max_ipcw_weight=2.0, backend="python"
    )
    rcap_inf = run_survival_finegray_cr2(
        Y, time, st_cap, hosp, max_ipcw_weight=float("inf"), backend="native"
    )
    assert rcap_nat["n_ipcw_weights_capped"] == 0
    assert float(np.max(np.abs(rcap_nat["log_shr"] - rcap_py["log_shr"]))) < 1e-12
    assert float(np.max(np.abs(rcap_nat["p_el_spa"] - rcap_py["p_el_spa"]))) < 1e-12
    assert float(np.max(np.abs(rcap_nat["log_shr"] - rcap_inf["log_shr"]))) < 1e-12
    assert float(np.max(np.abs(rcap_nat["p_el_spa"] - rcap_inf["p_el_spa"]))) < 1e-12

    # 5. Wave 0C V5 bounded-memory streaming (force store_ev=False via threshold) exact parity
    r_ev = run_survival_finegray_cr2(
        Y, time, status, hosp, covariates=Z, eb_mode="matrix_eb",
        return_donor_evidence=True, backend="native",
    )
    r_ev_none = run_survival_finegray_cr2(
        Y, time, status, hosp, covariates=Z, eb_mode="none",
        return_donor_evidence=True, backend="native",
    )
    monkeypatch.setattr(surv_mod, "_SURVIVAL_EVIDENCE_MAX_ELEMENTS", 10)
    r_stream = run_survival_finegray_cr2(
        Y, time, status, hosp, covariates=Z, eb_mode="matrix_eb",
        return_donor_evidence=False, backend="native",
    )
    r_stream_none = run_survival_finegray_cr2(
        Y, time, status, hosp, covariates=Z, eb_mode="none",
        return_donor_evidence=False, backend="native",
    )
    assert r_stream["donor_evidence"] is None and r_stream_none["donor_evidence"] is None
    for k in ("log_shr", "se_comp", "df_eff", "p_comp", "p_spa", "p_el_spa"):
        assert float(np.max(np.abs(np.asarray(r_ev[k]) - np.asarray(r_stream[k])))) < 1e-12
        assert float(np.max(np.abs(np.asarray(r_ev_none[k]) - np.asarray(r_stream_none[k])))) < 1e-12

    # 6. All EB modes & is_counts=True & NaN/constant rows
    for eb_mode in ("upward_safe", "two_sided", "none"):
        rn_e = run_survival_finegray_cr2(Y, time, status, hosp, eb_mode=eb_mode, backend="native")
        rp_e = run_survival_finegray_cr2(Y, time, status, hosp, eb_mode=eb_mode, backend="python")
        assert float(np.max(np.abs(rn_e["p_el_spa"] - rp_e["p_el_spa"]))) < 1e-12

    Y_counts = rng.negative_binomial(5, 0.3, size=(8, N)).astype(np.float64)
    r_cnt = run_survival_finegray_cr2(Y_counts, time, status, hosp, is_counts=True)
    assert r_cnt["testable"].all() and r_cnt["size_factors"] is not None

    Y_dirty = Y.copy()
    Y_dirty[2, :] = 5.0  # constant
    Y_dirty[3, 0] = np.nan  # NaN row
    r_dirty = run_survival_finegray_cr2(Y_dirty, time, status, hosp, eb_mode="none")
    assert not r_dirty["testable"][2] and not r_dirty["testable"][3]
    assert np.isnan(r_dirty["p_comp"][3])
    assert r_dirty["testable"][0] and np.isfinite(r_dirty["p_el_spa"][0])


# ---------------------------------------------------------------------------
# 5. Competing-Risks Bias Separation & Multi-Hospital Null Calibration
# ---------------------------------------------------------------------------


def test_competing_risks_cif_separation_and_null_calibration():
    """Fine-Gray detects competing-mortality CIF reduction that Cox PH calls null; 0 FPs on sharp null."""
    rng = np.random.default_rng(8301)
    H, per_h = 20, 22
    N = H * per_h
    hosp = np.repeat(np.arange(H), per_h)
    u_h = rng.normal(0.0, 0.4, size=H)
    Z = rng.normal(size=(N, 1))

    # Biomarker 0: ONLY drives competing mortality (beta_comp = +1.35, beta_primary = 0.0)
    # Biomarker 1: ONLY drives primary event (beta_primary = +0.95, beta_comp = 0.0)
    x_comp = rng.normal(size=N)
    x_prim = rng.normal(size=N)
    t1 = rng.exponential(scale=np.exp(-(0.25 * Z[:, 0] + u_h[hosp] + 0.95 * x_prim)))
    t2 = rng.exponential(scale=0.8 * np.exp(-(0.15 * Z[:, 0] + 0.3 * u_h[hosp] + 1.35 * x_comp)))
    tc = rng.exponential(scale=3.2, size=N)
    time = np.minimum(np.minimum(t1, t2), tc)
    status = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))

    G = 40
    Y = rng.normal(size=(G, N)) + rng.normal(0.0, 2.0, size=(G, H))[:, hosp]
    Y[0] = x_comp + (2.5 * u_h)[hosp]
    Y[1] = x_prim + (-2.0 * u_h)[hosp]

    rfg = run_survival_finegray_cr2(Y, time, status, hosp, covariates=Z, polish=True)
    rcox = run_survival_mundlak_frailty_cr2(
        Y, time, (status == 1).astype(np.int64), clusters=hosp, covariates=Z,
        is_counts=False, crossing_hazards=False, polish=True,
    )

    # Biomarker 0 (competing-only driver): negative subdistribution HR in Fine-Gray, null in Cox PH
    assert rfg["log_shr"][0] < -0.20, f"Expected negative log_shr for competing-only driver, got {rfg['log_shr'][0]}"
    assert rfg["subdist_hr"][0] < 0.82
    assert rfg["q_el_spa"][0] < 0.05, f"Expected significant Fine-Gray call on competing driver: q={rfg['q_el_spa'][0]}"
    assert rcox["p_el_spa"][0] > 0.10, f"Cox cause-specific PH should call competing-only driver null: p={rcox['p_el_spa'][0]}"

    # Biomarker 1 (primary driver): positive SHR & HR in both models
    assert rfg["log_shr"][1] > 0.30 and rfg["q_el_spa"][1] < 0.05
    assert rcox["log_hr"][1] > 0.30 and rcox["q_el_spa"][1] < 0.05

    # Multi-hospital sharp null calibration (G=120 null biomarkers with strong hospital confounding)
    rng_null = np.random.default_rng(8302)
    G_null = 120
    Y_null = rng_null.normal(size=(G_null, N)) + rng_null.normal(0.0, 3.0, size=(G_null, H))[:, hosp]
    # Add hospital-level correlation with frailty u_h (pure confounding that Mundlak must neutralize)
    Y_null += (rng_null.uniform(-3.0, 3.0, size=(G_null, 1)) * u_h[None, :])[:, hosp]
    r_null = run_survival_finegray_cr2(Y_null, time, status, hosp, covariates=Z, polish=True)
    assert int(np.sum(r_null["q_comp"] < 0.05)) == 0
    assert int(np.sum(r_null["q_el_spa"] < 0.05)) == 0
    fpr_nom = float(np.mean(r_null["p_el_spa"] < 0.05))
    assert fpr_nom < 0.12, f"Elevated nominal FPR on competing-risks sharp null: {fpr_nom:.3f}"


# ---------------------------------------------------------------------------
# 6. Causal Two-Stage Longitudinal-Survival Landmarking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", ["cox", "finegray"])
def test_longitudinal_zero_immortal_time_bias_and_post_landmark_invariance(endpoint: str):
    """Strict null with longitudinal drift + post-landmark informative spikes produces 0 FPs & exact post-landmark invariance."""
    rng = np.random.default_rng(8310 if endpoint == "cox" else 8311)
    H, per_h = 16, 20
    N = H * per_h
    hosp = np.repeat(np.arange(H), per_h)
    pids = np.array([f"PAT_{i:04d}" for i in range(N)])
    u_h = rng.normal(0.0, 0.35, size=H)
    t_L = 1.0

    # Survival times independent of biomarkers
    t1 = rng.exponential(scale=2.2 * np.exp(-u_h[hosp]))
    tc = rng.exponential(scale=4.0, size=N)
    if endpoint == "cox":
        time = np.minimum(t1, tc)
        status = (t1 <= tc).astype(np.int64)
    else:
        t2 = rng.exponential(scale=3.0 * np.exp(-0.3 * u_h[hosp]))
        time = np.minimum(np.minimum(t1, t2), tc)
        status = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))

    # Repeated measurements across t in [0.0, 2.5]; patients only measured while alive (< time_i)
    # Strong global upward drift (+1.5 * t) AND massive post-landmark spike (+25) for patients
    # who subsequently suffer primary events (classic immortal-time / future-leakage trap!)
    G = 80
    obs_p_list, obs_t_list, obs_y_list = [], [], []
    alpha_true = rng.normal(0.0, 1.0, size=(G, N)) + (2.0 * u_h)[None, hosp]
    gamma_true = rng.normal(1.5, 0.6, size=(G, N))  # strong shared longitudinal drift
    grid = np.array([0.0, 0.25, 0.50, 0.75, 1.00, 1.40, 1.80, 2.20])
    for i in range(N):
        ts_i = grid[grid < time[i]]
        if ts_i.size == 0:
            ts_i = np.array([0.0])
        for tm in ts_i:
            obs_p_list.append(pids[i])
            obs_t_list.append(float(tm))
            y_vec = alpha_true[:, i] + gamma_true[:, i] * (tm - t_L) + rng.normal(0.0, 0.35, size=G)
            if tm > t_L and status[i] == 1:
                y_vec = y_vec + 25.0  # extreme post-landmark leakage trap
            obs_y_list.append(y_vec)

    obs_p = np.array(obs_p_list, dtype=object)
    obs_t = np.array(obs_t_list, dtype=np.float64)
    obs_Y = np.column_stack(obs_y_list)

    res = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y, pids, time, status, hosp,
        landmark_time=t_L, endpoint=endpoint,
    )
    assert res["immortal_time_obs_leaked"] == 0
    assert res["n_patients_excluded_pre_landmark"] == int(np.sum(time <= t_L))
    assert res["n_obs_excluded_post_landmark"] == int(np.sum(obs_t > t_L))
    assert res["n_patients_landmark"] == int(np.sum(time > t_L))
    assert int(np.sum(res["q_level"] < 0.05)) == 0
    assert int(np.sum(res["q_slope"] < 0.05)) == 0
    assert int(np.sum(res["q_joint"] < 0.05)) == 0
    assert int(np.sum(res["q_el_spa_level"] < 0.05)) == 0
    assert int(np.sum(res["q_el_spa_slope"] < 0.05)) == 0
    assert float(np.mean(res["p_el_spa_level"] < 0.05)) < 0.12
    assert float(np.mean(res["p_el_spa_slope"] < 0.05)) < 0.12
    assert float(np.mean(res["p_joint"] < 0.05)) < 0.12

    # Exact bit-for-bit invariance to arbitrary mutation of post-landmark observations!
    obs_Y_mut = obs_Y.copy()
    obs_Y_mut[:, obs_t > t_L] = -99999.0
    res_mut = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y_mut, pids, time, status, hosp,
        landmark_time=t_L, endpoint=endpoint,
    )
    for k in ("log_hr_level", "log_hr_slope", "p_level", "p_slope", "p_joint", "alpha_blup", "gamma_blup"):
        assert float(np.max(np.abs(np.asarray(res[k]) - np.asarray(res_mut[k])))) == 0.0


@pytest.mark.parametrize("endpoint", ["cox", "finegray"])
def test_longitudinal_recovers_true_slope_and_level_risk(endpoint: str):
    """Recovers true pre-landmark slope-driven and level-driven hazard across both Cox and Fine-Gray."""
    rng = np.random.default_rng(8320 if endpoint == "cox" else 8321)
    H, per_h = 16, 20
    N = H * per_h
    hosp = np.repeat(np.arange(H), per_h)
    pids = np.array([f"S_{i:04d}" for i in range(N)])
    u_h = rng.normal(0.0, 0.35, size=H)
    Z = rng.normal(size=(N, 1))
    t_L = 1.0
    G = 12

    # True patient intercepts & slopes at t = t_L
    alpha_true = rng.normal(0.0, 1.0, size=(G, N))
    gamma_true = rng.normal(0.0, 1.0, size=(G, N))
    # Make biomarker 0 purely slope-driven (zero true intercept effect, independent of alpha_true[0])
    # Make biomarker 1 purely level-driven (zero true slope effect)
    # Make biomarker 2 driven by both level and slope
    eta_post = (
        0.25 * Z[:, 0]
        + u_h[hosp]
        + 0.90 * gamma_true[0]
        + 0.85 * alpha_true[1]
        + 0.65 * alpha_true[2]
        + 0.65 * gamma_true[2]
    )
    # Guarantee most patients survive past t_L, plus a few pre-landmark events to test exclusion
    pre_drop = rng.random(N) < 0.08
    t_post_1 = rng.exponential(scale=1.6 * np.exp(-eta_post))
    t_post_c = rng.exponential(scale=3.5, size=N)
    if endpoint == "cox":
        t_post = np.minimum(t_post_1, t_post_c)
        st = (t_post_1 <= t_post_c).astype(np.int64)
    else:
        t_post_2 = rng.exponential(scale=2.5 * np.exp(-0.2 * u_h[hosp]))
        t_post = np.minimum(np.minimum(t_post_1, t_post_2), t_post_c)
        st = np.where((t_post_1 <= t_post_2) & (t_post_1 <= t_post_c), 1, np.where((t_post_2 < t_post_1) & (t_post_2 <= t_post_c), 2, 0))
    time = np.where(pre_drop, rng.uniform(0.1, 0.9, size=N), t_L + t_post)

    # 4 pre-landmark visits per patient (t in {0.0, 0.33, 0.67, 1.0}) + 1 post-landmark visit
    visits = np.array([0.0, 0.33, 0.67, 1.0, 1.5])
    obs_p = np.repeat(pids, visits.size)
    obs_t = np.tile(visits, N)
    dt_all = obs_t - t_L
    pat_idx = np.repeat(np.arange(N), visits.size)
    obs_Y = alpha_true[:, pat_idx] + gamma_true[:, pat_idx] * dt_all[None, :] + rng.normal(0.0, 0.25, size=(G, obs_t.size))

    fids = [f"BIO_{g}" for g in range(G)]
    res = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y, pids, time, st, hosp, covariates=Z,
        landmark_time=t_L, endpoint=endpoint, feature_ids=fids,
    )
    assert res["immortal_time_obs_leaked"] == 0
    assert res["joint_2df_active"].all()

    # BLUP posterior variance & regression-calibration attenuation checks
    pv = res["posterior_var"]
    assert pv.shape == (G, res["n_patients_landmark"], 2, 2)
    assert np.all(pv[:, :, 0, 0] > 0.0) and np.all(pv[:, :, 1, 1] > 0.0)
    assert np.all(pv[:, :, 0, 0] * pv[:, :, 1, 1] - pv[:, :, 0, 1] ** 2 >= -1e-12)
    assert np.all((res["attenuation_level"] > 0.5) & (res["attenuation_level"] <= 1.0))
    assert np.all((res["attenuation_slope"] > 0.4) & (res["attenuation_slope"] <= 1.0))

    # Recovery checks
    assert res["log_hr_slope"][0] > 0.35 and res["p_el_spa_slope"][0] < 0.01
    assert res["log_hr_level"][1] > 0.35 and res["p_el_spa_level"][1] < 0.01
    assert res["p_joint"][0] < 0.01 and res["p_joint"][1] < 0.01 and res["p_joint"][2] < 0.01
    assert res["q_joint"][0] < 0.05 and res["q_joint"][1] < 0.05 and res["q_joint"][2] < 0.05

    # Single-biomarker 1-D input and single-visit fallback (no slopes -> 1-df fallback)
    one_visit_mask = obs_t == 0.0
    res_1d = run_longitudinal_survival_cr2(
        obs_p[one_visit_mask], obs_t[one_visit_mask], obs_Y[1, one_visit_mask],
        pids, time, st, hosp, landmark_time=t_L, endpoint=endpoint,
    )
    assert res_1d["alpha_blup"].shape[0] == 1
    assert not bool(res_1d["joint_2df_active"][0])
    assert not bool(res_1d["reliability_identifiable"][0])
    assert np.isnan(res_1d["attenuation_level"][0]) and np.isnan(res_1d["resid_var"][0])
    assert bool(res_1d["testable_level"][0])
    assert float(res_1d["df1_joint"][0]) == 1.0


def test_codex_hardening_edge_cases():
    """Verify common-offset invariance, LME translation invariance (+1e8), empty landmark, all-NaN visits, and ctypes shape checks."""
    from quickmaffs.survival_backend import finegray_eval_single_native

    # 1. Exact invariance to large common additive offset (+100.0) in fit_finegray_single
    X_o = np.array([[1.0], [0.0], [0.5], [-0.5]], dtype=np.float64)
    t_o = np.array([1.0, 2.0, 2.5, 3.0], dtype=np.float64)
    st_o = np.array([1, 0, 2, 1], dtype=np.int64)
    b_o = np.array([1.0], dtype=np.float64)
    for bk in ("native", "python"):
        r0 = fit_finegray_single(X_o, t_o, st_o, beta_init=b_o, fit_mle=False, offset=np.zeros(4), backend=bk)
        r100 = fit_finegray_single(X_o, t_o, st_o, beta_init=b_o, fit_mle=False, offset=np.full(4, 100.0), backend=bk)
        assert abs(r0["loglik"] - r100["loglik"]) < 1e-13
        assert float(np.max(np.abs(r0["score"] - r100["score"]))) < 1e-13
        assert float(np.max(np.abs(r0["hessian"] - r100["hessian"]))) < 1e-13
        assert float(np.max(np.abs(r0["u_fg"] - r100["u_fg"]))) < 1e-13

    # 2. Exact LME translation invariance under huge constant shift (+1e8)
    rng = np.random.default_rng(8)
    H, ph = 6, 8
    N = H * ph
    hosp = np.repeat(np.arange(H), ph)
    pids = np.array([f"Q{i}" for i in range(N)])
    t_surv = rng.exponential(2.5, size=N) + 1.0
    st_surv = rng.choice([0, 1, 2], size=N, p=[0.25, 0.45, 0.30])
    visits = np.array([0.0, 0.3, 0.6, 0.9])
    obs_p = np.repeat(pids, visits.size)
    obs_t = np.tile(visits, N)
    pidx = np.repeat(np.arange(N), visits.size)
    y_base = (
        rng.normal(size=N)[pidx]
        + rng.normal(size=N)[pidx] * (obs_t - 0.9)
        + rng.normal(0.0, 0.3, size=obs_t.size)
    )
    l0 = run_longitudinal_survival_cr2(obs_p, obs_t, y_base[None, :], pids, t_surv, st_surv, hosp, landmark_time=0.9, endpoint="finegray")
    l8 = run_longitudinal_survival_cr2(obs_p, obs_t, (y_base + 1e8)[None, :], pids, t_surv, st_surv, hosp, landmark_time=0.9, endpoint="finegray")
    # Input float64(y_base + 1e8) has ULP ~ 1.49e-8; verify no catastrophic cancellation
    assert abs(l0["resid_var"][0] - l8["resid_var"][0]) < 1e-8
    assert float(np.max(np.abs(l0["gamma_blup"] - l8["gamma_blup"]))) < 1e-7
    assert float(np.max(np.abs(l0["p_slope"] - l8["p_slope"]))) < 1e-7

    # 3. Empty landmark risk set (all T_i <= landmark_time) returns clean neutralized dict (no IndexError)
    l_empty = run_longitudinal_survival_cr2(
        obs_p, obs_t, y_base[None, :], pids, np.full(N, 0.5), st_surv, hosp, landmark_time=1.0, endpoint="finegray"
    )
    assert l_empty["n_patients_landmark"] == 0
    assert l_empty["insufficient_events"] is True
    assert not bool(l_empty["testable"][0])

    # 4. All-NaN visit rows do not admit a patient with zero finite biomarker values
    obs_p_nan = np.concatenate([obs_p[obs_p != "Q0"], np.array(["Q0", "Q0"], dtype=object)])
    obs_t_nan = np.concatenate([obs_t[obs_p != "Q0"], np.array([0.0, 0.5])])
    y_nan = np.concatenate([y_base[obs_p != "Q0"], np.array([np.nan, np.nan])])
    l_nan = run_longitudinal_survival_cr2(
        obs_p_nan, obs_t_nan, y_nan[None, :], pids, t_surv, (st_surv == 1).astype(np.int64), hosp, landmark_time=0.9, endpoint="cox"
    )
    assert "Q0" not in l_nan["landmark_patient_ids"]
    assert l_nan["n_patients_excluded_no_obs"] == 1

    # 5. Native ctypes wrapper rejects mismatched array extents cleanly with ValueError
    with pytest.raises(ValueError):
        finegray_eval_single_native(
            X_o, b_o, st_o, np.zeros(4, dtype=np.int64),
            np.array([0], dtype=np.int64),  # wrong length (1 != M=2)
            np.array([1, 1, 1, 2], dtype=np.int64),
            np.array([1.0, 1.0], dtype=np.float64),
            np.ones((1, 2), dtype=np.float64),
            np.ones(4, dtype=np.float64),
            np.array([0, 0], dtype=np.int64),
            np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            np.zeros(4, dtype=np.int64), np.full(4, -1, dtype=np.int64),
        )


# ---------------------------------------------------------------------------
# 7. Layer 2 FeatureMathReceipt Isolated Replay Verification
# ---------------------------------------------------------------------------


def test_finegray_and_longitudinal_layer2_receipts():
    """`generate_finegray_feature_receipt` passes isolated zero-quickmaffs/zero-scipy replay + canonical Base-R."""
    dat = _simulate_competing_risks_cohort(seed=777, H=10, per_h=14, G=8)
    fids = [f"GENE_{g}" for g in range(8)]
    res = run_survival_finegray_cr2(
        dat["Y"], dat["time"], dat["status"], dat["hospitals"],
        covariates=dat["Z"], feature_ids=fids, polish=True,
    )

    # Test by integer index and by string feature ID
    rec0 = generate_finegray_feature_receipt(res, 0)
    rec1 = generate_finegray_feature_receipt(res, "GENE_1")
    for idx, rec in ((0, rec0), (1, rec1)):
        assert rec.modality == "survival_finegray"
        assert rec.feature_id == fids[idx]
        rep = verify_receipt_replay(rec)
        assert rep["verified"], rep
        assert rep["stat_diff"] < 1e-12
        assert rep["t_obs_diff"] < 1e-12
        assert rep["p_spa_diff"] < 1e-12
        assert abs(rec.t_obs - float(res["log_shr"][idx])) < 1e-12
        assert rec.replay_r == render_replay_r(rec)
        assert "s <- c(" in rec.replay_r and "t_obs <- " in rec.replay_r and "sum(s)" in rec.replay_r
        md = format_receipt_markdown(rec)
        assert f"# Feature Math Receipt: `{fids[idx]}`" in md

    # Longitudinal receipt for both level and slope components
    N = dat["time"].size
    pids = np.array([f"P{i}" for i in range(N)])
    obs_p = np.repeat(pids, 3)
    obs_t = np.tile(np.array([0.0, 0.1, 0.2]), N)
    obs_Y = np.repeat(dat["Y"][:3], 3, axis=1) + np.tile(np.array([-0.2, 0.0, 0.2]), N)[None, :]
    lres = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_Y, pids, dat["time"] + 0.3, dat["status"], dat["hospitals"],
        landmark_time=0.25, endpoint="finegray", feature_ids=["B0", "B1", "B2"],
    )
    for comp in ("level", "slope"):
        lrec = generate_finegray_feature_receipt(lres, "B0", component=comp)
        lrep = verify_receipt_replay(lrec)
        assert lrep["verified"] and lrep["stat_diff"] < 1e-12 and lrep["p_spa_diff"] < 1e-12


# ---------------------------------------------------------------------------
# 8. Finding #6A & #6B Regressions: Exact Tied-Censoring KM Derivative &
#    Untruncated Weight Ratio w_{ij} = G(t_i^-) / G(T_j^-) <= 1
# ---------------------------------------------------------------------------


def _ref_weighted_fg_score(
    X: np.ndarray,
    time: np.ndarray,
    status: np.ndarray,
    beta: np.ndarray,
    case_w: np.ndarray,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """Direct textbook case-weighted Fine-Gray score U_w(beta) with weighted KM G_w(t^-)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    N, p = X_arr.shape
    if strata is None:
        strata = np.zeros(N, dtype=np.int64)
    is_complex = np.iscomplexobj(case_w)
    dtype = np.complex128 if is_complex else np.float64

    # Precompute weighted left-continuous KM G_w(t^-) table once per stratum
    n_strata = int(np.max(strata)) + 1
    ev_times = np.unique(time[status == 1])
    M = ev_times.size
    G_minus = np.ones(N, dtype=dtype)
    G_ev = np.ones((n_strata, M), dtype=dtype)
    for s in range(n_strata):
        in_s = strata == s
        t_s, st_s, w_s = time[in_s], status[in_s], case_w[in_s]
        t_max_s = float(np.max(t_s)) if t_s.size > 0 else -np.inf
        u_times = np.unique(t_s[st_s == 0])
        if u_times.size == 0:
            if n_strata > 1 and M > 0:
                G_ev[s] = np.where(ev_times <= t_max_s, dtype(1.0), dtype(0.0))
            continue
        g_pad = np.ones(u_times.size + 1, dtype=dtype)
        g_cur = dtype(1.0)
        for k, u in enumerate(u_times):
            yc = np.sum(w_s[(t_s > u) | ((t_s == u) & (st_s == 0))])
            dc = np.sum(w_s[(t_s == u) & (st_s == 0)])
            if np.real(yc - dc) <= 0.0:
                g_cur = dtype(0.0)
            else:
                g_cur = g_cur * ((yc - dc) / yc)
            g_pad[k + 1] = g_cur
        G_minus[in_s] = g_pad[np.searchsorted(u_times, t_s, side="left")]
        if M > 0:
            g_ev_s = g_pad[np.searchsorted(u_times, ev_times, side="left")]
            if n_strata > 1:
                g_ev_s = np.where(ev_times <= t_max_s, g_ev_s, dtype(0.0))
            G_ev[s] = g_ev_s

    ew = np.exp(X_arr @ beta)
    score = np.zeros(p, dtype=dtype)
    is_comp = status == 2
    for m, tm in enumerate(ev_times):
        W_m = np.where(time >= tm, dtype(1.0), np.where(is_comp, G_ev[strata, m] / G_minus, dtype(0.0)))
        wm = case_w * W_m * ew
        S0 = np.sum(wm)
        xbar = (wm @ X_arr) / S0
        ev_at_m = (status == 1) & (time == tm)
        score = score + np.sum(case_w[ev_at_m, None] * (X_arr[ev_at_m] - xbar[None, :]), axis=0)
    return score


def _exact_case_weight_derivatives(
    X: np.ndarray,
    time: np.ndarray,
    status: np.ndarray,
    beta: np.ndarray,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """Exact dU_w(beta)/dw_j|_{w=1} via complex-step differentiation (machine-precision exact)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    N, p = X_arr.shape
    h = 1e-30
    w0 = np.ones(N, dtype=np.complex128)
    out = np.zeros((N, p), dtype=np.float64)
    for j in range(N):
        wc = w0.copy()
        wc[j] += 1j * h
        out[j] = np.imag(_ref_weighted_fg_score(X_arr, time, status, beta, wc, strata)) / h
    return out


def test_finding6a_tied_censoring_exact_km_jump_derivative():
    """Counterexample A + general tied censorings match exact case-weight derivatives to < 1e-11."""
    # Counterexample A: X=[1,0,0,0,0], time=[1,2,2,2,3], status=[2,0,0,0,1] at beta=0
    # U(eps) = -1/(5+eps) => U'(0) = +0.04 per censored patient, -0.12 IPCW (-0.16 total) for primary.
    X_a = np.array([[1.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    t_a = np.array([1.0, 2.0, 2.0, 2.0, 3.0], dtype=np.float64)
    st_a = np.array([2, 0, 0, 0, 1], dtype=np.int64)
    b_a = np.array([0.0], dtype=np.float64)

    deriv_exact = _exact_case_weight_derivatives(X_a, t_a, st_a, b_a)
    # Cross-check with direct central finite difference on real U(w) as well
    eps = 1e-6
    for j in range(5):
        wp = np.ones(5); wp[j] += eps
        wm = np.ones(5); wm[j] -= eps
        fd_j = (_ref_weighted_fg_score(X_a, t_a, st_a, b_a, wp) - _ref_weighted_fg_score(X_a, t_a, st_a, b_a, wm)) / (2.0 * eps)
        assert float(np.max(np.abs(fd_j - deriv_exact[j]))) < 1e-10

    expected_psi = np.array([0.0, 0.04, 0.04, 0.04, -0.12], dtype=np.float64)
    expected_ufg = np.array([-0.16, 0.04, 0.04, 0.04, -0.16], dtype=np.float64)
    for bk in ("python", "native"):
        res = fit_finegray_single(X_a, t_a, st_a, beta_init=b_a, fit_mle=False, backend=bk)
        assert abs(float(res["score"][0]) + 0.2) < 1e-14
        assert float(np.max(np.abs(res["psi_ipcw"].ravel() - expected_psi))) < 1e-14, f"{bk}: {res['psi_ipcw']}"
        assert float(np.max(np.abs(res["u_fg"].ravel() - expected_ufg))) < 1e-14
        assert float(np.max(np.abs(res["u_fg"] - deriv_exact))) < 1e-14
        assert abs(float(np.sum(res["psi_ipcw"]))) < 1e-14

    # General multi-covariate, non-zero beta, tied censorings + event-censoring ties + emptied stratum
    rng = np.random.default_rng(6001)
    N, p = 24, 3
    X_c = rng.normal(size=(N, p))
    t_c = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=N)
    st_c = rng.choice([0, 1, 2], size=N, p=[0.4, 0.3, 0.3])
    hosp_c = np.repeat(np.arange(3), 8)
    # Stratum 0 has 4 tied censorings exhausting its risk set at t=3.0 before stratum 2's primary at t=5.0
    t_c[:8] = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0])
    st_c[:8] = np.array([2, 1, 2, 0, 0, 0, 0, 0])
    t_c[23] = 5.0
    st_c[23] = 1
    b_c = np.array([0.4, -0.35, 0.25], dtype=np.float64)

    for strat in (False, True):
        deriv_c = _exact_case_weight_derivatives(X_c, t_c, st_c, b_c, strata=hosp_c if strat else None)
        for bk in ("python", "native"):
            r = fit_finegray_single(
                X_c, t_c, st_c, hospitals=hosp_c, ipcw_stratify=strat,
                beta_init=b_c, fit_mle=False, backend=bk,
            )
            assert float(np.max(np.abs(r["u_fg"] - deriv_c))) < 1e-11
            assert float(np.max(np.abs(np.sum(r["psi_ipcw"], axis=0)))) < 1e-12

    # Hospital-clustered batch IPCW (Stage 0 + Stage A + Stage B) parity under tied censorings
    H_b, ph_b = 6, 8
    N_b = H_b * ph_b
    hosp_b = np.repeat(np.arange(H_b), ph_b)
    t_b = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5], size=N_b)
    st_b = rng.choice([0, 1, 2], size=N_b, p=[0.45, 0.30, 0.25])
    Z_b = rng.normal(size=(N_b, 2))
    Y_b = rng.normal(size=(4, N_b))
    for pol in (False, True, "all"):
        rn = run_survival_finegray_cr2(
            Y_b, t_b, st_b, hosp_b, covariates=Z_b, c_huber=float("inf"),
            eb_mode="none", decompose_covariates=False, polish=pol,
            tau2_fixed=0.0, min_events=2, backend="native",
        )
        rp = run_survival_finegray_cr2(
            Y_b, t_b, st_b, hosp_b, covariates=Z_b, c_huber=float("inf"),
            eb_mode="none", decompose_covariates=False, polish=pol,
            tau2_fixed=0.0, min_events=2, backend="python",
        )
        assert float(np.max(np.abs(rn["donor_evidence"].orth_scores - rp["donor_evidence"].orth_scores))) < 1e-12
        assert float(np.max(np.abs(rn["V_cr2_std"] - rp["V_cr2_std"]))) < 1e-12
        if pol is False:
            ord_b = np.lexsort((st_b == 0, t_b))
            Q_z_s, _ = _orthonormalize_mundlak_covariates(Z_b[ord_b], hosp_b[ord_b], H_b, decompose=False)
            Q_z = np.empty_like(Q_z_s)
            Q_z[ord_b] = Q_z_s
            gam0 = np.asarray(rn["null_fg_gamma"], dtype=np.float64)
            n_h = np.bincount(hosp_b, minlength=H_b).astype(np.float64)
            H_ind = np.zeros((N_b, H_b), dtype=np.float64)
            H_ind[np.arange(N_b), hosp_b] = 1.0
            Xw, MB, fs, _ = _mundlak_center_winsorize_batch(Y_b, hosp_b, n_h, float("inf"), H_ind=H_ind)
            for g in range(4):
                Xf = np.column_stack([Xw[g], MB[g, hosp_b], Q_z])
                b0 = np.concatenate([[0.0, 0.0], gam0])
                d_g = _exact_case_weight_derivatives(Xf, t_b, st_b, b0)
                U_h = np.array([np.sum(d_g[hosp_b == h], axis=0) for h in range(H_b)])
                r1 = fit_finegray_single(Xf, t_b, st_b, beta_init=b0, fit_mle=False, backend="native")
                I_mat = r1["hessian"]
                I_nn_inv = np.linalg.pinv(I_mat[1:, 1:], rcond=1e-12, hermitian=True)
                proj = I_nn_inv @ I_mat[1:, 0]
                I_prof = float(I_mat[0, 0] - I_mat[0, 1:] @ proj)
                orth_ref = ((U_h[:, 0] - U_h[:, 1:] @ proj) / I_prof) / fs[g]
                assert float(np.max(np.abs(rn["donor_evidence"].orth_scores[:, g] - orth_ref))) < 1e-11


def test_finding6b_untruncated_weight_ratio_198_early_censorings():
    """Counterexample B: 198 early censorings give G(t_i^-)=G(T_j^-)=0.01 => w_{ij}=1.0, exact score -0.5."""
    X_b = np.zeros((200, 1), dtype=np.float64)
    X_b[198, 0] = 1.0
    st_b = np.zeros(200, dtype=np.int64)
    st_b[198] = 2
    st_b[199] = 1
    b0 = np.array([0.0], dtype=np.float64)

    # Test both distinct early censoring times [1..198] and tied early censorings [1]*198
    for t_b in (
        np.arange(1, 201, dtype=np.float64),
        np.concatenate([np.ones(198, dtype=np.float64), np.array([199.0, 200.0])]),
    ):
        deriv_b = _exact_case_weight_derivatives(X_b, t_b, st_b, b0)
        for bk in ("python", "native"):
            # Default max_ipcw_weight=50.0 MUST NOT truncate 1/G(T_j^-)=100 before multiplying by G(t_i^-)=0.01
            r_def = fit_finegray_single(X_b, t_b, st_b, beta_init=b0, fit_mle=False, backend=bk)
            r_inf = fit_finegray_single(
                X_b, t_b, st_b, beta_init=b0, fit_mle=False, max_ipcw_weight=float("inf"), backend=bk
            )
            assert abs(float(r_def["score"][0]) + 0.5) < 1e-13, f"{bk}: got {r_def['score'][0]}, expected -0.5"
            assert abs(float(r_inf["score"][0]) + 0.5) < 1e-13
            assert r_def["n_ipcw_weights_capped"] == 0
            assert float(np.max(np.abs(r_def["psi_ipcw"]))) < 1e-14
            assert float(np.max(np.abs(r_def["u_fg"] - deriv_b))) < 1e-12
            assert float(np.max(np.abs(r_def["score"] - r_inf["score"]))) < 1e-14


def test_v502_polish_all_default_and_cox_reduction_parity():
    """QuickMAFFS v5.0.2: Fine-Gray & longitudinal default polish='all'; Cox supports 'all' with <1e-11 parity."""
    import inspect

    assert inspect.signature(run_survival_finegray_cr2).parameters["polish"].default == "all"
    assert inspect.signature(run_longitudinal_survival_cr2).parameters["polish"].default == "all"
    assert inspect.signature(run_survival_mundlak_frailty_cr2).parameters["polish"].default is True

    rng = np.random.default_rng(502)
    H, per_h, G = 8, 20, 12
    N = H * per_h
    hosp = np.repeat(np.arange(H), per_h)
    Z = rng.normal(size=(N, 1))
    Y = rng.normal(size=(G, N))
    eta = 0.3 * Z[:, 0] + 0.45 * Y[0] - 0.35 * Y[1]
    t_ev = rng.exponential(scale=np.exp(-eta))
    t_c = rng.exponential(scale=1.5, size=N)
    time = np.minimum(t_ev, t_c)
    status = (t_ev <= t_c).astype(np.int64)  # No competing events (status == 2 absent)

    for pol in (False, True, "all"):
        r_cox = run_survival_mundlak_frailty_cr2(
            Y, time, status, clusters=hosp, covariates=Z, is_counts=False,
            crossing_hazards=False, polish=pol, backend="native",
        )
        r_fg = run_survival_finegray_cr2(
            Y, time, status, hospitals=hosp, covariates=Z, is_counts=False,
            primary_event=1, competing_event=2, polish=pol, backend="native",
        )
        assert float(np.max(np.abs(r_cox["log_hr"] - r_fg["log_shr"]))) < 1e-11
        assert float(np.max(np.abs(r_cox["p_el_spa"] - r_fg["p_el_spa"]))) < 1e-11
        assert float(np.max(np.abs(r_cox["V_cr2_std"].ravel() - r_fg["V_cr2_std"].ravel()))) < 1e-11
        if pol == "all":
            assert int(r_cox["n_polished_full"]) == G
            assert int(r_fg["n_polished_full"]) == G
            assert int(r_cox["n_polished_null"]) == 0
            assert int(r_fg["n_polished_null"]) == 0


def test_v503_blup_em_escapes_rank1_trap_and_unit_equivariance():
    """QuickMAFFS v5.0.3: BLUP-EM escapes rank-1 OLS-MoM saddles, is exactly time/y-unit equivariant,
    guards near-collinear 2-df tests, and passes polish='all' cleanly through endpoint='cox'.
    """
    from quickmaffs.plugins.survival import _fit_longitudinal_blup_trajectories

    rng = np.random.default_rng(503)
    H, per_h = 12, 25
    N = H * per_h
    hosp = np.repeat(np.arange(H), per_h)
    pids = np.array([f"P{i:04d}" for i in range(N)])
    t_L = 2.0

    # Correlated true intercepts and slopes (rho = +0.55), true hazard driven by slope (+0.85)
    L_cov = np.array([[1.0, 0.0], [0.55, math.sqrt(1.0 - 0.55 ** 2)]], dtype=np.float64)
    ab = rng.normal(size=(N, 2)) @ L_cov.T
    alpha_true = ab[:, 0]
    gamma_true = ab[:, 1]

    t1 = rng.exponential(scale=1.8 * np.exp(-0.85 * gamma_true))
    t2 = rng.exponential(scale=3.5, size=N)
    tc = rng.exponential(scale=5.0, size=N)
    time = t_L + np.minimum(np.minimum(t1, t2), tc)
    status = np.where((t1 <= t2) & (t1 <= tc), 1, np.where((t2 < t1) & (t2 <= tc), 2, 0))

    # Build irregular pre-landmark visits where 12% of patients have two very closely-spaced
    # visits (dt gap = 0.002 yr), making unweighted OLS-MoM subtraction strongly indefinite!
    obs_p_list, obs_t_list, obs_y_list = [], [], []
    for i in range(N):
        if i % 8 == 0:
            ts = np.array([1.998, 2.000])  # tiny dt gap => massive OLS slope noise
        else:
            ts = np.array([0.0, 0.7, 1.4, 2.0])
        for tm in ts:
            obs_p_list.append(pids[i])
            obs_t_list.append(float(tm))
            obs_y_list.append(float(alpha_true[i] + gamma_true[i] * (tm - t_L) + rng.normal(0.0, 0.45)))

    obs_p = np.array(obs_p_list, dtype=object)
    obs_t = np.array(obs_t_list, dtype=np.float64)
    obs_y = np.array(obs_y_list, dtype=np.float64)[None, :]

    # Verify the OLS-MoM subtraction really IS strongly indefinite on this dataset
    p_idx = np.repeat(np.arange(N), [2 if i % 8 == 0 else 4 for i in range(N)])
    dt = obs_t - t_L
    yc = obs_y[0] - float(np.mean(obs_y[0]))
    ni = np.bincount(p_idx, minlength=N).astype(np.float64)
    st = np.bincount(p_idx, weights=dt, minlength=N).astype(np.float64)
    stt = np.bincount(p_idx, weights=dt * dt, minlength=N).astype(np.float64)
    sy = np.bincount(p_idx, weights=yc, minlength=N).astype(np.float64)
    sty = np.bincount(p_idx, weights=dt * yc, minlength=N).astype(np.float64)
    det = ni * stt - st * st
    a_ols = (stt * sy - st * sty) / det
    g_ols = (-st * sy + ni * sty) / det
    cov_ols = np.cov(np.column_stack([a_ols, g_ols]), rowvar=False, ddof=1)
    rss = np.bincount(p_idx, weights=(yc - (a_ols[p_idx] + g_ols[p_idx] * dt)) ** 2, minlength=N)
    s2_ols = float(np.sum(rss[ni >= 3]) / np.sum(ni[ni >= 3] - 2.0))
    mean_inv = np.array(
        [[float(np.mean(stt / det)), float(np.mean(-st / det))],
         [float(np.mean(-st / det)), float(np.mean(ni / det))]],
        dtype=np.float64,
    )
    min_eig_mom = float(np.min(np.linalg.eigvalsh(cov_ols - s2_ols * mean_inv)))
    assert min_eig_mom < -10.0, f"Expected strongly indefinite OLS-MoM, got min_eig={min_eig_mom}"

    # 1. QuickMAFFS v5.0.3 escapes rank-1 boundary and recovers true positive slope hazard
    res_fg = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_y, pids, time, status, hosp,
        landmark_time=t_L, endpoint="finegray", polish="all",
    )
    corr_ag = float(np.corrcoef(res_fg["alpha_blup"][0], res_fg["gamma_blup"][0])[0, 1])
    assert abs(corr_ag) < 0.90, f"BLUP-EM stuck near rank-1 boundary: corr={corr_ag}"
    assert corr_ag > 0.25, f"Expected positive intercept-slope correlation, got corr={corr_ag}"
    assert bool(res_fg["joint_2df_active"][0])
    assert float(res_fg["log_hr_slope"][0]) > 0.30
    assert float(res_fg["p_el_spa_slope"][0]) < 0.01

    # 2. Exact equivariance under simultaneous time-unit (x 365.25) and y-unit (7.5*y - 123.4) rescaling
    scale_t = 365.25
    scale_y, shift_y = 7.5, -123.4
    res_scaled = run_longitudinal_survival_cr2(
        obs_p, obs_t * scale_t, obs_y * scale_y + shift_y,
        pids, time * scale_t, status, hosp,
        landmark_time=t_L * scale_t, endpoint="finegray", polish="all",
    )
    assert float(np.max(np.abs(res_scaled["alpha_blup"] - (scale_y * res_fg["alpha_blup"] + shift_y)))) < 1e-10
    assert float(np.max(np.abs(res_scaled["gamma_blup"] - (scale_y / scale_t) * res_fg["gamma_blup"]))) < 1e-11
    assert abs(float(res_scaled["resid_var"][0]) - (scale_y ** 2) * float(res_fg["resid_var"][0])) < 1e-10
    assert abs(float(res_scaled["attenuation_level"][0]) - float(res_fg["attenuation_level"][0])) < 1e-11
    assert abs(float(res_scaled["attenuation_slope"][0]) - float(res_fg["attenuation_slope"][0])) < 1e-11
    assert abs(float(res_scaled["p_el_spa_level"][0]) - float(res_fg["p_el_spa_level"][0])) < 1e-10
    assert abs(float(res_scaled["p_el_spa_slope"][0]) - float(res_fg["p_el_spa_slope"][0])) < 1e-10
    assert abs(float(res_scaled["p_joint"][0]) - float(res_fg["p_joint"][0])) < 1e-10

    # 3. endpoint='cox' passes polish='all' cleanly (full Newton polish on every feature)
    res_cox = run_longitudinal_survival_cr2(
        obs_p, obs_t, obs_y, pids, time, (status == 1).astype(np.int64), hosp,
        landmark_time=t_L, endpoint="cox", polish="all",
    )
    assert int(res_cox["level_result"]["n_polished_full"]) == 1
    assert int(res_cox["slope_result"]["n_polished_full"]) == 1
    assert int(res_cox["level_result"]["n_polished_null"]) == 0
    assert int(res_cox["slope_result"]["n_polished_null"]) == 0

    # 4. Near-collinear BLUP 2-df guard rejects |corr| >= 0.9999 cleanly
    from quickmaffs.plugins.survival import (
        _build_finegray_km_tables,
        _eval_longitudinal_joint_2df_cr2,
        _fit_null_finegray_laplace_frailty,
        _orthonormalize_mundlak_covariates,
    )

    t_post = time - t_L
    ord_p = np.lexsort((status == 0, t_post))
    t_ps, st_ps, h_ps = t_post[ord_p], status[ord_p], hosp[ord_p]
    fg_km = _build_finegray_km_tables(t_ps, st_ps, h_ps, H, ipcw_stratify=False, max_ipcw_weight=float("inf"))
    Q_zp, _ = _orthonormalize_mundlak_covariates(None, h_ps, H, decompose=True)
    null_p = _fit_null_finegray_laplace_frailty(t_ps, st_ps, Q_zp, h_ps, H, fg_km, tau2_fixed=0.0, tau2_max=25.0)
    a_col = res_fg["alpha_blup"][:, ord_p]
    g_col = -a_col + 1e-4 * rng.normal(size=a_col.shape)  # |corr| ~ 0.999999995 (rank-1 artifact)
    j2_col = _eval_longitudinal_joint_2df_cr2(
        a_col, g_col, np.array([True]), t_ps, st_ps, h_ps, H, Q_zp, fg_km, null_p,
        c_huber=1.8, eb_mode="matrix_eb", eb_thresh=15.0,
    )
    assert not bool(j2_col["ok_2df"][0]), "Expected near-collinear BLUPs (|corr|>0.9999) to fall back from 2-df!"

    # 5. Extreme time rescaling (1e-7), large time shift (-5000 noiseless), and single-obs missing patient prior_var
    p_s = np.repeat(np.arange(20), 3)
    t_s = np.tile(np.array([-2.0, -1.0, 0.0]), 20)
    y_n = rng.normal(size=20)[p_s] + rng.normal(size=20)[p_s] * t_s
    b_base = _fit_longitudinal_blup_trajectories(p_s, t_s, y_n[None, :], 20)
    b_tiny = _fit_longitudinal_blup_trajectories(p_s, t_s * 1e-7, y_n[None, :], 20)
    b_shft = _fit_longitudinal_blup_trajectories(p_s, t_s - 5000.0, y_n[None, :], 20)
    assert float(np.max(np.abs(b_tiny["gamma_blup"] * 1e-7 - b_base["gamma_blup"]))) < 1e-12
    assert float(np.max(np.abs(b_shft["gamma_blup"] - b_base["gamma_blup"]))) < 1e-11
    assert float(np.max(np.abs(b_shft["alpha_blup"] - (b_base["alpha_blup"] + 5000.0 * b_base["gamma_blup"])))) < 1e-8
    b_miss = _fit_longitudinal_blup_trajectories(
        np.array([0, 1, 2], dtype=np.int64), np.zeros(3), np.array([[1.0, 3.0, np.nan]]), 3
    )
    assert abs(float(b_miss["posterior_var"][0, 2, 0, 0]) - float(b_miss["prior_cov"][0, 0, 0])) < 1e-14


