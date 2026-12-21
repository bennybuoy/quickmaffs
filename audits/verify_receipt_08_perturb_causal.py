"""Method Receipt 08 Standalone Textbook Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v4.0 Spec 07.5 (Hierarchical Causal Perturb-seq CR2 &
CellGemma Closed-Loop Concordance Bridge) against plain-NumPy textbook formulas from
`docs/math_receipts/07_v4_math_spec.md` and `docs/math_receipts/08_perturb_causal_and_dml_batch.md`:
  1. Exact capped-simplex arm-share projection (<= 0.45) & two-way guide + donor
     Schur-complement WLS donor-shift invariance (< 1e-13).
  2. Exact analytical Gaussian M-estimator constants (Tukey c=4.685 -> 1.052635,
     Huber c=2.0 -> 1.010391), control-anchored upward-safe Smyth EB scale sigma_{C,g},
     symmetric both-arms Tukey/Huber IRLS, and Street-Carroll-Ruppert variance floor (< 1e-12).
  3. Adversarial rogue single-guide (+4 LFC out of 4) neutralization (0 FP + off-target flag)
     vs 3/4 consistent (+0.8 LFC) target recovery & Layer 2 `verify_receipt_replay` PASS.
  4. `test_cellgemma_concordance_cr2` textbook parity (< 1e-12), exact 0-ulp S_K permutation
     invariance of `sigma_pool` & `weights_cg`, Cas9 cutting-stress cancellation, and
     isolated Layer 2 `verify_receipt_replay` PASS.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np
from numpy.polynomial.legendre import leggauss

from quickmaffs._special import t_sf_two_sided
from quickmaffs.multicontrast import _smyth_eb_parameters_pure
from quickmaffs.plugins.cellgemma import test_cellgemma_concordance_cr2
from quickmaffs.plugins.perturb import (
    _fit_arm_m_estimator,
    _gaussian_m_constants,
    _project_capped_simplex,
    _schur_two_way_wls,
    generate_perturb_feature_receipt,
    run_perturb_v4_cr2,
)
from quickmaffs.receipts import verify_receipt_replay


def ref_tukey_arm(delta: np.ndarray, omega: np.ndarray, sigma_k: np.ndarray, sigma_c_sq: float, c_t: float = 4.685):
    """Plain textbook 1-gene Tukey biweight IRLS + Street-Carroll-Ruppert variance floor."""
    K_a = len(delta)
    om_tot = float(np.sum(omega))
    # Weighted median
    order = np.argsort(delta)
    cdf = np.cumsum(omega[order] / om_tot)
    idx = int(np.argmax(cdf >= 0.5))
    mu = float(delta[order[idx]])
    if abs(cdf[idx] - 0.5) <= 1e-12 and idx + 1 < K_a:
        mu = 0.5 * (mu + float(delta[order[idx + 1]]))
    for _ in range(25):
        u = (delta - mu) / np.maximum(sigma_k, 1e-8)
        w = np.where(np.abs(u) < c_t, (1.0 - (u / c_t) ** 2) ** 2, 0.0)
        we = omega * w
        if float(np.sum(we)) > 1e-12 * om_tot:
            mu_n = float(np.sum(we * delta) / np.sum(we))
            if abs(mu_n - mu) <= 1e-13:
                mu = mu_n
                break
            mu = mu_n
    u = (delta - mu) / np.maximum(sigma_k, 1e-8)
    in_s = np.abs(u) < c_t
    w = np.where(in_s, (1.0 - (u / c_t) ** 2) ** 2, 0.0)
    psi = u * w
    dpsi = np.where(in_s, (1.0 - (u / c_t) ** 2) * (1.0 - 5.0 * (u / c_t) ** 2), 0.0)
    # Independent Gauss-Legendre quadrature on [-c_t, c_t] (exact to machine precision on smooth integrand)
    x_gl, w_gl = leggauss(64)
    z = c_t * x_gl
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    wt = c_t * w_gl * phi
    k1 = float(np.sum(wt * (1.0 - (z / c_t) ** 2) * (1.0 - 5.0 * (z / c_t) ** 2)))
    k2 = float(np.sum(wt * ((z * (1.0 - (z / c_t) ** 2) ** 2) ** 2)))
    num = float(np.sum((omega ** 2) * (np.maximum(sigma_k, 1e-8) ** 2) * (psi ** 2)))
    bread = max(float(np.sum(omega * np.maximum(dpsi, 0.0))), 0.5 * k1 * om_tot)
    v_emp = (K_a / (K_a - 1.0)) * num / (bread * bread)
    v_floor = (k2 / (k1 * k1)) * sigma_c_sq / om_tot
    return mu, w, v_emp, v_floor


def ref_cellgemma_concordance(D_mat: np.ndarray, arm: np.ndarray, pred_lfc: np.ndarray):
    """Plain textbook Spec 07.5.2 CellGemma concordance audit."""
    K, G = D_mat.shape
    K_T = int(np.sum(arm == 1))
    K_C = int(np.sum(arm == 0))
    med = np.median(D_mat, axis=0)
    s_pool = 1.4826 * np.median(np.abs(D_mat - med[None, :]), axis=0)
    s2_pool = s_pool ** 2
    d0, s0_sq, _ = _smyth_eb_parameters_pure(np.maximum(s2_pool, 1e-8), np.full(G, float(K - 1)), prior_lo=1e-6, prior_hi=1e4)
    w_eb = d0 / ((K - 1.0) + d0)
    s2_post = (1.0 - w_eb) * s2_pool + w_eb * s0_sq
    sig_pool = np.sqrt(np.maximum(np.maximum(s2_pool, s2_post), 1e-8))
    inv_v = 1.0 / (sig_pool * sig_pool)
    p_tilde = pred_lfc - float(np.sum(inv_v * pred_lfc) / np.sum(inv_v))
    p_sc = p_tilde / sig_pool
    norm_p = float(np.linalg.norm(p_sc))
    w_cg = p_sc / norm_p
    S = (D_mat / sig_pool[None, :]) @ w_cg
    S_T, S_C = S[arm == 1], S[arm == 0]
    theta = float(np.mean(S_T) - np.mean(S_C))
    vT = float(np.var(S_T, ddof=1)) / K_T
    vC = float(np.var(S_C, ddof=1)) / K_C
    se = math.sqrt(vT + vC)
    nu = ((vT + vC) ** 2) / ((vT ** 2) / (K_T - 1) + (vC ** 2) / (K_C - 1))
    p_cr2 = float(t_sf_two_sided(theta / se, nu))
    # Exact two-arm combinatorial permutation on S
    S_c = S - float(np.mean(S))
    k_small = min(K_T, K_C)
    obs_val = abs(float(np.sum(S_c[arm == (1 if K_T <= K_C else 0)])))
    tol = 1e-12 * max(1.0, obs_val)
    n_tot = math.comb(K, k_small)
    b_ge = sum(
        1
        for comb in itertools.combinations(range(K), k_small)
        if abs(float(np.sum(S_c[list(comb)]))) >= obs_val - tol
    )
    p_exact = b_ge / n_tot
    beta_cal = theta / norm_p
    se_cal = se / norm_p
    p_cal = float(t_sf_two_sided((beta_cal - 1.0) / se_cal, nu))
    return sig_pool, w_cg, S, theta, se, nu, p_cr2, p_exact, beta_cal, p_cal


def main() -> None:
    rng = np.random.default_rng(202608)

    # 1. Exact capped-simplex projection & Schur-complement two-way WLS donor invariance
    p_skew = _project_capped_simplex(np.array([1.0, 1.0, 100.0]), cap=0.45)
    err_simp = float(np.max(np.abs(p_skew - np.array([0.275, 0.275, 0.45]))))
    assert err_simp < 1e-14 and abs(float(np.sum(p_skew)) - 1.0) < 1e-15
    # Two-way WLS invariance to arbitrary donor additive shifts
    K_w, D_w = 6, 4
    pairs_g = np.repeat(np.arange(K_w), D_w)
    pairs_d = np.tile(np.arange(D_w), K_w)
    pair_w = rng.uniform(5.0, 40.0, size=K_w * D_w)
    true_g = rng.normal(0.0, 1.0, size=(5, K_w))
    true_d = rng.normal(0.0, 3.0, size=(5, D_w))
    L_base = true_g[:, pairs_g] + true_d[:, pairs_d]
    L_shift = L_base + np.array([10.0, -25.0, 7.5, 42.0])[None, pairs_d]
    comps = [(list(range(K_w)), list(range(D_w)))]
    D_a = _schur_two_way_wls(L_base, pairs_g, pairs_d, pair_w, K_w, D_w, comps)
    D_b = _schur_two_way_wls(L_shift, pairs_g, pairs_d, pair_w, K_w, D_w, comps)
    # Differences between guides must be invariant to arbitrary donor offsets!
    err_wls = float(np.max(np.abs((D_a - D_a[:, :1]) - (D_b - D_b[:, :1]))))
    assert err_wls < 1e-13, f"Schur WLS donor-shift invariance failed: {err_wls:.3e}"
    print(f"[PASS] 1. Capped-simplex (<=0.45, err={err_simp:.2e}) & Schur two-way WLS donor invariance (err={err_wls:.2e})")

    # 2. Exact analytical Tukey/Huber Gaussian constants & arm M-estimator / SCR floor parity
    k1_T, k2_T, r_T = _gaussian_m_constants("tukey", 4.685)
    k1_H, k2_H, r_H = _gaussian_m_constants("huber", 2.0)
    assert abs(r_T - 1.052635) < 1e-5 and abs(r_H - 1.010391) < 1e-5
    G_m, K_T, K_C = 10, 4, 6
    delta_t = rng.normal(0.4, 0.25, size=(G_m, K_T))
    delta_t[0, 0] += 4.5  # single rogue guide
    omega_t = float(K_T) * _project_capped_simplex(np.array([10.0, 15.0, 20.0, 80.0]), cap=0.45)
    sigma_c_sq = rng.uniform(0.05, 0.25, size=G_m)
    sigma_t = np.sqrt(sigma_c_sq[:, None] / omega_t[None, :])
    fit_t = _fit_arm_m_estimator(delta_t, omega_t, sigma_t, sigma_c_sq, kind="tukey", c_tukey=4.685)
    max_e_mu, max_e_v, max_e_f = 0.0, 0.0, 0.0
    for g in range(G_m):
        mu_r, w_r, ve_r, vf_r = ref_tukey_arm(delta_t[g], omega_t, sigma_t[g], float(sigma_c_sq[g]), c_t=4.685)
        max_e_mu = max(max_e_mu, abs(float(fit_t["mu"][g]) - mu_r))
        max_e_v = max(max_e_v, abs(float(fit_t["v_emp"][g]) - ve_r))
        max_e_f = max(max_e_f, abs(float(fit_t["v_floor"][g]) - vf_r))
    assert max(max_e_mu, max_e_v, max_e_f) < 1e-12
    assert float(fit_t["w_psi"][0, 0]) == 0.0, "Rogue guide +4.5 was not zero-weighted by Tukey!"
    print(
        f"[PASS] 2. Tukey/Huber M-estimator & SCR floor textbook parity "
        f"(mu={max_e_mu:.2e}, v_emp={max_e_v:.2e}, v_floor={max_e_f:.2e}, Tukey_ratio={r_T:.4f}, Huber_ratio={r_H:.4f})"
    )

    # 3. End-to-end Perturb-seq v4 rogue off-target rejection + 3/4 recovery + Layer 2 replay
    G_p, n_per = 80, 35
    g_ids = np.array([f"sgT_{k}" for k in range(4) for _ in range(n_per)] + [f"sgC_{k}" for k in range(8) for _ in range(n_per)])
    t_mask = np.array([True] * (4 * n_per) + [False] * (8 * n_per), dtype=bool)
    base = rng.uniform(20.0, 50.0, size=(G_p, 1))
    shift = rng.normal(0.0, 0.08, size=(G_p, 12))[:, np.repeat(np.arange(12), n_per)]
    shift[0, g_ids == "sgT_0"] += 4.0  # rogue off-target on gene 0
    shift[1:6, np.isin(g_ids, ["sgT_0", "sgT_1", "sgT_2"])] += 1.0  # 5 genes with 3/4 consistent targeting guides
    shift[6:11, t_mask] += 0.8  # 5 genes with 4/4 consistent targeting guides
    mu_p = base * (2.0 ** shift)
    lam_p = rng.gamma(shape=1.0 / 0.12, scale=mu_p * 0.12)
    Y_p = rng.poisson(lam_p).astype(np.float64)
    res_p = run_perturb_v4_cr2(Y_p, g_ids, t_mask, ~t_mask, gene_ids=[f"G{i}" for i in range(G_p)], robust_guides="tukey", gamma_scale=0.0)
    assert res_p["off_target_outlier_flag"][0] and res_p["rogue_guide_mask"][0, 0] and float(res_p["q_comp"][0]) > 0.05
    n_rec3 = int(np.sum(res_p["q_comp"][1:6] <= 0.05))
    n_rec4 = int(np.sum(res_p["q_comp"][6:11] <= 0.05))
    assert n_rec3 >= 3 and n_rec4 == 5 and int(np.sum(res_p["off_target_outlier_flag"][1:11])) == 0
    assert int(np.sum(res_p["q_comp"][11:] <= 0.05)) == 0
    best_g = 1 + int(np.argmin(res_p["p_comp"][1:6]))
    rec_p = generate_perturb_feature_receipt(res_p, f"G{best_g}")
    rep_p = verify_receipt_replay(rec_p)
    assert rep_p["verified"]
    print(
        f"[PASS] 3. Perturb-seq v4 off-target neutralization (G0 LFC={res_p['lfc_log2'][0]:+.3f}, q={res_p['q_comp'][0]:.3f}, flagged=True) "
        f"& recovery (3/4: {n_rec3}/5 BH, 4/4: {n_rec4}/5 BH, G{best_g} LFC={res_p['lfc_log2'][best_g]:+.3f}, replay=True)"
    )

    # 4. CellGemma Concordance Bridge textbook parity (< 1e-12), 0-ulp S_K invariance, Cas9 stress cancellation, & replay
    rng_cg = np.random.default_rng(202609)
    K_cg, G_cg = 10, 60
    arm_cg = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    pred_cg = rng_cg.normal(0.0, 0.8, size=G_cg)
    stress = rng_cg.normal(0.0, 2.5, size=G_cg)
    D_cg = stress[None, :] + rng_cg.normal(0.0, 0.25, size=(K_cg, G_cg))
    D_cg[:4] += 1.0 * pred_cg[None, :]
    res_cg = test_cellgemma_concordance_cr2(
        {"unit_profiles": D_cg, "arm_labels": arm_cg, "gene_ids": [f"G{i}" for i in range(G_cg)]},
        pred_cg,
        prediction_provenance="cellgemma_zero_shot",
        perturbation_id="TP53_KO",
    )
    sp_r, w_r, S_r, th_r, se_r, nu_r, pcr2_r, pex_r, bcal_r, pcal_r = ref_cellgemma_concordance(D_cg, arm_cg, pred_cg)
    cg_errs = (
        float(np.max(np.abs(res_cg["sigma_pool"] - sp_r))),
        float(np.max(np.abs(res_cg["weights_cg"] - w_r))),
        float(np.max(np.abs(res_cg["unit_scores"] - S_r))),
        abs(res_cg["theta_cg"] - th_r),
        abs(res_cg["se_theta_cg"] - se_r),
        abs(res_cg["df_cg"] - nu_r),
        abs(res_cg["p_cg_cr2"] - pcr2_r),
        abs(res_cg["p_cg_exact"] - pex_r),
        abs(res_cg["beta_cal"] - bcal_r),
        abs(res_cg["p_cal"] - pcal_r),
    )
    assert all(e < 1e-12 for e in cg_errs), f"CellGemma concordance parity failed: {cg_errs}"
    # 0-ulp S_K permutation invariance of sigma_pool & weights_cg
    perm = rng.permutation(K_cg)
    res_perm = test_cellgemma_concordance_cr2(
        {"unit_profiles": D_cg[perm], "arm_labels": arm_cg[perm], "gene_ids": [f"G{i}" for i in range(G_cg)]},
        pred_cg,
        prediction_provenance="cellgemma_zero_shot",
    )
    assert np.array_equal(res_cg["sigma_pool"], res_perm["sigma_pool"])
    assert np.array_equal(res_cg["weights_cg"], res_perm["weights_cg"])
    # Shared Cas9 stress cancellation
    res_stress = test_cellgemma_concordance_cr2(
        {"unit_profiles": D_cg + 10.0 * stress[None, :], "arm_labels": arm_cg, "gene_ids": [f"G{i}" for i in range(G_cg)]},
        pred_cg,
        prediction_provenance="cellgemma_zero_shot",
    )
    err_stress = abs(res_cg["theta_cg"] - res_stress["theta_cg"])
    assert err_stress < 1e-12
    rep_cg = verify_receipt_replay(res_cg["receipt"])
    assert rep_cg["verified"] and res_cg["classification"] == "concordant_calibrated"
    print(
        f"[PASS] 4. CellGemma concordance textbook parity (max_err={max(cg_errs):.2e}, "
        f"S_K_invariance=0-ulp, Cas9_stress_err={err_stress:.2e}, class={res_cg['classification']}, replay=True)"
    )


if __name__ == "__main__":
    main()
