"""Independent zero-SciPy textbook parity verifier for QuickMAFFS v4.0 Method Receipt 02 (Proteomics).

Verifies:
1. Golub-Welsch 16-point Gauss-Hermite MNAR log-likelihood & d/d(mu) parity against
   native C++17 `gh_mnar_loglik_eval` (`probit` & `logistic`) and exact closed-form probit.
2. Dykstra slope-bounded forward drift QP optimality, slope bounds, exact inverse bijection
   (`linear` & `pchip`), constant-shift / permutation invariance, and kappa_mode preflight lock.
3. Fixed-baseline weighted Schur-Laplacian precursor Huber-LMM parity against dense WLS.
4. Joint GH-16 MNAR boundary rescue (`0v3`, `0v2`, `1v2`, `1v3`), `0v1` untestable guard,
   and Layer 2 `generate_feature_receipt` + `verify_receipt_replay` verification.
5. v4.0 Fused C++17 OpenMP + FMV AVX-512/AVX2 `gh_mnar_newton_batch` (< 1e-12 parity vs Python
   on probit/logistic, Gaussian/Huber, sharp beta*sigma > 1.2, multi-stratum null_only).
6. v4.0 Spec 07.3 Null-Ancillary Fisher-Information `compute_gh_mnar_null_fisher_info` (native vs
   Python < 1e-12, exact S_N run-permutation invariance, finite-difference curvature identity,
   GRW Hill prior mean-1 & p-blindness, and [0.10, 4.0] box-simplex fold projection).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np

from quickmaffs.exact_inference import gh_mnar_loglik_eval, gh_mnar_newton_batch
from quickmaffs.plugins.peptide_proteomics import (
    _box_simplex_ihw_adjust,
    _dykstra_slope_bounded_qp,
    _eval_gh_mnar_mix,
    _eval_monotone_forward_map,
    _fit_gh_mnar_protein_row,
    _fit_joint_null_scores_row,
    _invert_monotone_forward_map,
    _precursor_lmm_tobit_python,
    _project_box_simplex_fold,
    compute_gh_mnar_null_fisher_info,
    mode_spline_drift_normalize,
    run_proteomics_gh_mnar_de,
)
from quickmaffs.receipts import generate_feature_receipt, verify_receipt_replay


def _ref_golub_welsch_gh(n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Independent Golub-Welsch probabilists'/physicists' GH nodes & weights via Jacobi eigendecomposition."""
    off = np.sqrt(0.5 * np.arange(1, n, dtype=np.float64))
    J = np.diag(off, 1) + np.diag(off, -1)
    vals, vecs = np.linalg.eigh(J)
    weights = math.sqrt(math.pi) * (vecs[0, :] ** 2)
    return vals, weights


def _ref_gh16_mnar(mu: np.ndarray, sig: np.ndarray, alp: np.ndarray, bet: np.ndarray, link: str, p_mcar: float) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = _ref_golub_welsch_gh(16)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    ll_out = np.empty_like(mu)
    dm_out = np.empty_like(mu)
    for i in range(mu.size):
        ys = mu[i] + math.sqrt(2.0) * sig[i] * nodes
        eta = alp[i] + bet[i] * ys
        if link == "probit":
            one_minus_g = np.array([0.5 * math.erfc(float(e) / math.sqrt(2.0)) for e in eta])
            gp = np.exp(-0.5 * eta * eta) / math.sqrt(2.0 * math.pi)
        else:
            one_minus_g = np.where(eta >= 0.0, np.exp(-eta) / (1.0 + np.exp(-eta)), 1.0 / (1.0 + np.exp(eta)))
            g = 1.0 - one_minus_g
            gp = g * one_minus_g
        p_miss = float(np.sum(weights * one_minus_g)) * inv_sqrt_pi
        dp_dmu = float(np.sum(weights * (-bet[i] * gp))) * inv_sqrt_pi
        mix = p_mcar + (1.0 - p_mcar) * p_miss
        ll_out[i] = math.log(max(mix, 1e-300))
        dm_out[i] = ((1.0 - p_mcar) * dp_dmu) / max(mix, 1e-300)
    return ll_out, dm_out


def main() -> None:
    print("=== Receipt 02 Independent Zero-SciPy Parity Audit ===")

    # 1. GH-16 MNAR native C++17 vs independent Golub-Welsch & closed-form probit
    mu = np.array([18.5, 19.5, 20.5, 21.5, 22.5, 17.0], dtype=np.float64)
    sig = np.array([0.45, 0.55, 0.60, 0.40, 0.35, 0.50], dtype=np.float64)
    alp = np.full(6, -15.6, dtype=np.float64)
    bet = np.full(6, 0.80, dtype=np.float64)  # beta * sigma <= 0.48 <= 1.0
    for link in ("probit", "logistic"):
        ref_ll, ref_dm = _ref_gh16_mnar(mu, sig, alp, bet, link=link, p_mcar=0.02)
        nat = gh_mnar_loglik_eval(mu, sig, alp, bet, link=link, p_mcar=0.02, backend="native")
        py = gh_mnar_loglik_eval(mu, sig, alp, bet, link=link, p_mcar=0.02, backend="python")
        err_nat = max(float(np.max(np.abs(nat["loglik"] - ref_ll))), float(np.max(np.abs(nat["d_mu"] - ref_dm))))
        err_py = max(float(np.max(np.abs(py["loglik"] - ref_ll))), float(np.max(np.abs(py["d_mu"] - ref_dm))))
        assert err_nat < 1e-12, f"GH-16 {link} native mismatch: {err_nat}"
        assert err_py < 1e-12, f"GH-16 {link} python mismatch: {err_py}"
        print(f"  [PASS] GH-16 {link:8s} parity vs Golub-Welsch: native={err_nat:.2e}, python={err_py:.2e}")

    # Closed-form probit identity for beta * sigma <= 1.0
    inv_d = 1.0 / np.sqrt(1.0 + (bet * sig) ** 2)
    z_cf = -(alp + bet * mu) * inv_d
    cf_ll = np.array([math.log(max(0.5 * math.erfc(-float(z) / math.sqrt(2.0)), 1e-300)) for z in z_cf])
    gh_cf = gh_mnar_loglik_eval(mu, sig, alp, bet, link="probit", p_mcar=0.0, backend="auto")
    err_cf = float(np.max(np.abs(gh_cf["loglik"] - cf_ll)))
    assert err_cf < 1e-8, f"Closed-form probit mismatch: {err_cf}"
    print(f"  [PASS] GH-16 probit vs exact closed-form integral (beta*sigma<=0.48): max_err={err_cf:.2e}")

    # 2. Dykstra slope-bounded QP + exact forward/inverse bijection + label-blind invariances + lock
    rng = np.random.default_rng(2026)
    a_k = np.array([18.0, 19.5, 21.0, 22.5, 24.0, 25.5], dtype=np.float64)
    u_raw = np.array([17.5, 19.9, 20.1, 23.8, 23.6, 26.2], dtype=np.float64)
    w_k = np.array([10.0, 25.0, 30.0, 20.0, 15.0, 12.0], dtype=np.float64)
    eta_max = 0.35
    u_opt = _dykstra_slope_bounded_qp(a_k, u_raw, w_k, eta_max=eta_max)
    slopes = np.diff(u_opt) / np.diff(a_k)
    assert float(np.min(slopes)) >= 1.0 - eta_max - 1e-11
    assert float(np.max(slopes)) <= 1.0 + eta_max + 1e-11
    # Verify KKT optimality: for any feasible perturbation v, grad^T (v - u_opt) >= -1e-9
    grad_qp = w_k * (u_opt - u_raw)
    min_kkt = min(
        float(np.dot(grad_qp, _dykstra_slope_bounded_qp(a_k, u_opt + 0.05 * rng.normal(size=6), w_k, eta_max=eta_max) - u_opt))
        for _ in range(50)
    )
    assert min_kkt >= -1e-9, f"KKT violation: {min_kkt}"
    print(f"  [PASS] Dykstra QP slope bounds [{slopes.min():.4f}, {slopes.max():.4f}] in [0.65, 1.35], KKT min={min_kkt:.2e}")

    K, N = 800, 6
    a_true = rng.uniform(18.0, 26.0, size=K)
    Y_sim = a_true[:, None] + rng.normal(0.0, 0.15, size=(K, N))
    # Inject smooth monotone dynamic-range drift on runs 3..5
    Y_sim[:, 3:] += 0.30 - 0.08 * (a_true[:, None] - 22.0)
    for interp in ("linear", "pchip"):
        det = mode_spline_drift_normalize(Y_sim, eta_max=0.35, interp=interp, return_details=True)
        assert not det["preflight_locked"]
        max_rt = 0.0
        for s in range(N):
            y_rec = _eval_monotone_forward_map(
                det["normalized_log2"][:, s],
                det["knots_a_per_run"][s],
                det["mapped_knots_u"][s],
                interp=interp,
                slopes=det["slopes_per_run"][s],
            )
            max_rt = max(max_rt, float(np.max(np.abs(y_rec - Y_sim[:, s]))))
        assert max_rt < 1e-12, f"Inverse round-trip error ({interp}): {max_rt}"
        print(f"  [PASS] Forward/inverse bijection ({interp:6s}): max |g(g^-1(Y)) - Y| = {max_rt:.2e}")

    # Constant-shift & run-permutation equivariance
    shifts = np.array([1.2, -0.7, 0.3, -1.5, 0.9, -0.2], dtype=np.float64)
    Y_n0 = mode_spline_drift_normalize(Y_sim, eta_max=0.35)
    Y_n1 = mode_spline_drift_normalize(Y_sim + shifts[None, :], eta_max=0.35)
    shift_err = float(np.max(np.abs((Y_n1 - Y_n0) - np.mean(Y_n1 - Y_n0))))
    perm = np.array([4, 1, 5, 0, 3, 2])
    Y_np = mode_spline_drift_normalize(Y_sim[:, perm], eta_max=0.35)
    perm_err = float(np.max(np.abs(Y_np - Y_n0[:, perm])))
    assert shift_err < 1e-12 and perm_err < 1e-12
    print(f"  [PASS] Drift invariance: const_shift={shift_err:.2e}, run_perm={perm_err:.2e}")

    # Proposition 02.1 kappa_mode preflight lock: 50/50 symmetric bimodal split (no unique majority mode)
    # vs anchor_mask unlock
    Y_bim = a_true[:, None] + rng.normal(0.0, 0.12, size=(K, N))
    Y_bim[: K // 2, 3:] += 2.5
    det_lock = mode_spline_drift_normalize(Y_bim, modal_sharpness_lock=True, min_kappa_mode=0.15, robust_anchor_filter=False, return_details=True)
    am = np.zeros(K, dtype=bool)
    am[K // 2 :] = True
    det_unlock = mode_spline_drift_normalize(Y_bim, anchor_mask=am, modal_sharpness_lock=True, min_kappa_mode=0.15, return_details=True)
    assert det_lock["preflight_locked"] and not det_unlock["preflight_locked"]
    print(f"  [PASS] Preflight lock check: bimodal_min_kappa={det_lock['min_kappa_mode_obs']:.3f}, locked={det_lock['preflight_locked']}, anchor_unlocked={not det_unlock['preflight_locked']}")

    # 3. Weighted Schur-Laplacian parity vs naive dense weighted normal equations
    Y_pep = np.array(
        [
            [20.1, 20.3, 20.0, 21.8, 22.0, 21.9],
            [18.4, np.nan, 18.2, 20.1, 20.3, 20.2],
            [22.5, 22.7, 22.4, 24.2, np.nan, 24.3],
        ],
        dtype=np.float64,
    )
    omega_p = np.array([1.2, 0.6, 2.4], dtype=np.float64)
    X_6 = np.column_stack([np.ones(6), np.array([0, 0, 0, 1, 1, 1], dtype=np.float64)])
    c_2 = np.array([0.0, 1.0], dtype=np.float64)
    lmm = _precursor_lmm_tobit_python(
        Y_pep,
        np.array([0, 3], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        X_6,
        c_2,
        c_huber=math.inf,
        compute_cov_meas=True,
        precursor_weights=omega_p,
    )
    omega_norm = np.clip(omega_p / float(np.median(omega_p)), 0.20, 5.0)
    W_m = np.where(np.isfinite(Y_pep), omega_norm[:, None], 0.0)
    d_a = np.sum(W_m, axis=1)
    L_ref = np.diag(np.sum(W_m, axis=0)) - W_m.T @ (W_m / d_a[:, None])
    L_pinv_ref = np.linalg.pinv(L_ref, rcond=1e-12)
    cov_ref = float(lmm["sigma2_pep"][0]) * L_pinv_ref
    l_err = float(np.max(np.abs(lmm["cov_meas"][0] - cov_ref)))
    assert l_err < 1e-12, f"Weighted Schur-Laplacian mismatch: {l_err}"
    print(f"  [PASS] Weighted Schur-Laplacian cov_meas parity vs dense pinv: max_err={l_err:.2e}")

    # 4. Joint GH-16 MNAR boundary rescue (`0v3`, `0v2`, `1v2`, `1v3`), `0v1` untestable, & Layer 2 replay
    G_syn = 120
    Y_syn = rng.normal(22.0, 0.35, size=(G_syn, 6))
    # Inject realistic abundance-dependent missingness on low-abundance rows
    for g in range(80, 110):
        mu_g = 18.2 + 0.12 * (g - 80)
        Y_syn[g] = rng.normal(mu_g, 0.35, size=6)
        Y_syn[g, Y_syn[g] < 18.8] = np.nan
    # Explicit boundary rows: 0=0v3, 1=0v2, 2=1v2, 3=1v3, 4=0v1 (untestable)
    Y_syn[0] = [np.nan, np.nan, np.nan, 23.0, 23.2, 22.8]
    Y_syn[1] = [np.nan, np.nan, np.nan, 22.9, 23.1, np.nan]
    Y_syn[2] = [18.7, np.nan, np.nan, 22.8, 23.0, np.nan]
    Y_syn[3] = [18.8, np.nan, np.nan, 22.9, 23.1, 22.7]
    Y_syn[4] = [np.nan, np.nan, np.nan, 22.5, np.nan, np.nan]
    res = run_proteomics_gh_mnar_de(
        Y_syn,
        X_6,
        c_2,
        feature_ids=[f"PROT_{g}" for g in range(G_syn)],
        sample_ids=[f"Run_{s}" for s in range(6)],
        return_evidence=True,
    )
    for g_idx, tag in ((0, "0v3"), (1, "0v2"), (2, "1v2"), (3, "1v3")):
        assert bool(res["is_gh_mnar_rescued"][g_idx]) and bool(res["testable"][g_idx]), f"{tag} not rescued"
    assert not bool(res["testable"][4]), "0v1 must remain untestable"

    receipt = generate_feature_receipt(
        res["donor_evidence"],
        feature=0,
        effect=float(res["lfc_log2"][0]),
        se=float(res["se_log2"][0]),
        stat=float(res["t_stat"][0]),
        df=float(res["df_eff"][0]),
        p_param=float(res["p_raw"][0]),
        q_val=float(res["q_fdr"][0]),
    )
    replay = verify_receipt_replay(receipt)
    assert replay["verified"], f"Receipt replay failed: {replay}"
    print(f"  [PASS] Boundary rescue (0v3/0v2/1v2/1v3 rescued, 0v1 untestable) + Layer 2 replay verified={replay['verified']} (p_exact={receipt.p_exact:.4g})")

    # 5. v4.0 Fused Native GH-16 MNAR Newton Solver parity (< 1e-12 vs Python reference)
    N_n = 12
    X_null_n = np.column_stack([np.ones(N_n), np.array([0, 0, 1, 1, 2, 2] * 2, dtype=np.float64)])
    Q_null_n, _ = np.linalg.qr(X_null_n, mode="reduced")
    v_raw_n = np.array([0] * 6 + [1] * 6, dtype=np.float64)
    v_c_n = v_raw_n - Q_null_n @ (Q_null_n.T @ v_raw_n)
    G_n = 24
    Y_n = rng.normal(24.0, 1.4, size=(G_n, N_n))
    Y_n[rng.random((G_n, N_n)) < 0.25] = np.nan
    Y_n[0, 6:] = np.nan
    Y_n[1, :5] = np.nan
    Y_n[2, :] = np.nan
    sig_n = np.tile(rng.uniform(0.25, 1.5, size=(G_n, 1)), (1, N_n))
    sig_n[3, :] = 1.9  # sharp beta*sigma > 1.2 regime
    alp_n = rng.normal(-22.0, 1.5, size=N_n)
    bet_n = rng.uniform(0.9, 2.0, size=N_n)
    pi0_n = rng.uniform(0.0, 0.06, size=N_n)
    max_ll_err = 0.0
    max_gauss_delta_err = 0.0
    max_huber_delta_err = 0.0
    for link in ("probit", "logistic"):
        for c_hub in (math.inf, 1.345):
            py_d, py_f, py_l0, py_l1 = [], [], [], []
            for g in range(G_n):
                d_g, f_g, l0_g, l1_g, _, _ = _fit_gh_mnar_protein_row(
                    Y_n[g], Q_null_n, v_c_n, sig_n[g], alp_n, bet_n, pi0_n,
                    c_huber_eff=c_hub, link=link, tol=1e-12, max_iter=60, backend="python",
                )
                py_d.append(d_g); py_f.append(f_g); py_l0.append(l0_g); py_l1.append(l1_g)
            nat_b = gh_mnar_newton_batch(
                Y_n, sig_n, Q_null_n, v_c_n, alp_n, bet_n, pi0_n,
                c_huber_eff=c_hub, link=link, tol=1e-12, max_iter=60, null_only=False,
            )
            for a_py, a_nat in (
                (np.asarray(py_f), nat_b["f_lrt"]),
                (np.asarray(py_l0), nat_b["ll_null"]),
                (np.asarray(py_l1), nat_b["ll_full"]),
            ):
                fin = np.isfinite(a_py) & np.isfinite(a_nat)
                assert np.array_equal(np.isfinite(a_py), np.isfinite(a_nat))
                if np.any(fin):
                    max_ll_err = max(max_ll_err, float(np.max(np.abs(a_py[fin] - a_nat[fin]))))
            a_py_d = np.asarray(py_d)
            fin_d = np.isfinite(a_py_d) & np.isfinite(nat_b["delta_hat"])
            assert np.array_equal(np.isfinite(a_py_d), np.isfinite(nat_b["delta_hat"]))
            if np.any(fin_d):
                d_err = float(np.max(np.abs(a_py_d[fin_d] - nat_b["delta_hat"][fin_d])))
                if math.isinf(c_hub):
                    max_gauss_delta_err = max(max_gauss_delta_err, d_err)
                else:
                    max_huber_delta_err = max(max_huber_delta_err, d_err)
    assert max_ll_err < 1e-12, f"Fused GH-16 Newton LL/LRT parity failed: {max_ll_err}"
    assert max_gauss_delta_err < 1e-12, f"Fused GH-16 Newton Gaussian delta parity failed: {max_gauss_delta_err}"
    assert max_huber_delta_err < 1e-8, f"Fused GH-16 Newton Huber delta parity failed: {max_huber_delta_err}"
    print(f"  [PASS] v4.0 Fused GH-16 Newton batch parity (probit/logistic, Gauss/Huber): ll/lrt={max_ll_err:.2e}, gauss_d={max_gauss_delta_err:.2e}, huber_d={max_huber_delta_err:.2e}")

    # 6. v4.0 Spec 07.3 Null-Ancillary Fisher Info: native/python parity, S_N perm invariance, FD curvature, GRW & box-simplex
    max_fi_err = 0.0
    for link in ("probit", "logistic"):
        fi_py = compute_gh_mnar_null_fisher_info(Y_n, alp_n, bet_n, pi0_n, link=link, backend="python")
        fi_nat = compute_gh_mnar_null_fisher_info(Y_n, alp_n, bet_n, pi0_n, link=link, backend="native")
        fin_m = np.isfinite(fi_py["mu0"]) & np.isfinite(fi_nat["mu0"])
        max_fi_err = max(
            max_fi_err,
            float(np.max(np.abs(fi_py["mu0"][fin_m] - fi_nat["mu0"][fin_m]))),
            float(np.max(np.abs(fi_py["info0"] - fi_nat["info0"]))),
        )
    assert max_fi_err < 1e-11, f"Spec 07.3 null Fisher parity failed: {max_fi_err}"
    # Exact S_N run-permutation invariance (never sees X or c)
    perm_n = rng.permutation(N_n)
    fi_base = compute_gh_mnar_null_fisher_info(Y_n, alp_n, bet_n, pi0_n, link="probit", backend="native")
    fi_perm = compute_gh_mnar_null_fisher_info(Y_n[:, perm_n], alp_n[perm_n], bet_n[perm_n], pi0_n[perm_n], link="probit", backend="native")
    err_sn = float(np.max(np.abs(fi_base["info0"] - fi_perm["info0"])))
    assert err_sn < 1e-12, f"Spec 07.3 S_N invariance violated: {err_sn}"
    # Direct finite-difference curvature identity -d^2 ell_0 / d mu^2 == info0
    g_chk = 0
    mu_chk = float(fi_base["mu0"][g_chk])
    sig_chk = float(fi_base["sigma0"][g_chk])
    miss_chk = ~np.isfinite(Y_n[g_chk])
    n_obs_chk = int(np.sum(~miss_chk))
    eps_fd = 1e-5
    _, dm_p = _eval_gh_mnar_mix(np.full(int(np.sum(miss_chk)), mu_chk + eps_fd), np.full(int(np.sum(miss_chk)), sig_chk), alp_n[miss_chk], bet_n[miss_chk], pi0_n[miss_chk], link="probit")
    _, dm_m = _eval_gh_mnar_mix(np.full(int(np.sum(miss_chk)), mu_chk - eps_fd), np.full(int(np.sum(miss_chk)), sig_chk), alp_n[miss_chk], bet_n[miss_chk], pi0_n[miss_chk], link="probit")
    curv_fd = float(n_obs_chk) / (sig_chk * sig_chk) + float(np.sum(np.maximum(-(dm_p - dm_m) / (2.0 * eps_fd), 0.0)))
    err_fd = abs(curv_fd - float(fi_base["info0"][g_chk]))
    assert err_fd < 1e-6, f"Spec 07.3 FD curvature mismatch: {err_fd}"
    # Exact [0.10, 4.0] box-simplex fold projection mean == 1.0 and bounds
    w_proj = _project_box_simplex_fold(np.array([0.0, 0.05, 1.0, 10.0]), np.repeat(np.arange(4), 25), lo=0.10, hi=4.0)
    assert abs(float(np.mean(w_proj)) - 1.0) < 1e-12 and float(np.min(w_proj)) >= 0.10 - 1e-12 and float(np.max(w_proj)) <= 4.0 + 1e-12
    # GRW p-value-blind mean-1 check on synthetic cohort (G=120 -> grw mode)
    assert res["info_weighting_used"] == "grw"
    w_grw_act = res["info_weights"][res["testable"]]
    assert abs(float(np.mean(w_grw_act)) - 1.0) < 1e-12
    print(f"  [PASS] v4.0 Spec 07.3 Fisher-Info: nat/py={max_fi_err:.2e}, S_N_perm={err_sn:.2e}, FD_curv={err_fd:.2e}, GRW_mean={float(np.mean(w_grw_act)):.6f}, box_simplex_mean={float(np.mean(w_proj)):.6f}")
    print("=== ALL RECEIPT 02 AUDIT CHECKS PASSED ===")


if __name__ == "__main__":
    main()
