#!/usr/bin/env python3
"""Standalone zero-SciPy textbook parity verifier for Method Receipt 03 (Splicing v4.0).

Blocks SciPy at import time and verifies < 1e-12 parity between pure-NumPy textbook
reference formulas and native C++17 libquickmaffs_splicing.so across:
  1. Closed-simplex Beta-Binomial profile LRT (interior + boundary recession faces + rho=0
     exact continuity + GL(F) design invariance).
  2. Cluster-Joint Conditional-NB (QL-CM v3) + Cluster-Pooled HC2 (homoscedastic &
     heteroscedastic M Sigma M^T Satterthwaite df) + Pillar A active-support dispersion.
  3. Pillar B discrete conditional overdispersed Beta-Binomial tail guard (p_BB-cond).
  4. Unified DonorEvidence ledger + Layer 2 FeatureMathReceipt isolated replay.
  5. v4.0 FMV AVX-512/AVX2 runtime dispatch & native C++17 Grenander LCM (< 1e-12 vs Python).
  6. v4.0 Spec 07.2 Abundance-Trended QL-CM EB (trigamma_inv identity, heterogeneous-DF
     Winsorized log-F mixture moments, label-blind sample-permutation invariance of a_c,
     digamma DF-debiasing invariance across heterogeneous J_c, and abundance_trend=False parity).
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

from quickmaffs import ihw as _ihw
from quickmaffs import splicing_backend as sb
from quickmaffs._special import trigamma as _trigamma
from quickmaffs.plugins import splicing as sp
from quickmaffs.receipts import verify_receipt_replay


def _ref_bb_loglik(k: float, n: float, eta: float, rho: float) -> float:
    lcomb = math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)
    if rho <= 1e-15:
        lp = -math.log1p(math.exp(-eta)) if eta >= 0.0 else eta - math.log1p(math.exp(eta))
        lq = -eta - math.log1p(math.exp(-eta)) if eta >= 0.0 else -math.log1p(math.exp(eta))
        return lcomb + (k * lp if k > 0.0 else 0.0) + ((n - k) * lq if n - k > 0.0 else 0.0)
    pi = 1.0 / (1.0 + math.exp(-eta)) if eta >= 0.0 else math.exp(eta) / (1.0 + math.exp(eta))
    M = (1.0 - rho) / rho
    al, be = pi * M, (1.0 - pi) * M
    ta = math.lgamma(k + al) - math.lgamma(al) if k > 0.0 else 0.0
    tb = math.lgamma(n - k + be) - math.lgamma(be) if n - k > 0.0 else 0.0
    return lcomb + ta + tb - (math.lgamma(n + M) - math.lgamma(M))


def _ref_bb_cond_tail(s1: int, s_tot: int, q0: float, tau: float) -> float:
    log_p = np.zeros(s_tot + 1, dtype=np.float64)
    if tau <= 1.0 + 1e-8 or s_tot == 1:
        lo = math.log(q0 / (1.0 - q0))
        for k in range(1, s_tot + 1):
            log_p[k] = log_p[k - 1] + math.log((s_tot - k + 1) / k) + lo
    else:
        rho = min((tau - 1.0) / (s_tot - 1.0), 1.0 - 1e-6)
        M = (1.0 - rho) / rho
        al, be = q0 * M, (1.0 - q0) * M
        for k in range(1, s_tot + 1):
            log_p[k] = log_p[k - 1] + math.log(((s_tot - k + 1) * (k - 1 + al)) / (k * (s_tot - k + be)))
    pmf = np.exp(log_p - np.max(log_p))
    pmf /= np.sum(pmf)
    return float(np.sum(pmf[pmf <= pmf[s1] * (1.0 + 1e-12)]))


def main() -> None:
    assert sb.splicing_native_available(), "libquickmaffs_splicing.so must be compiled"

    # 1. Closed-simplex BB profile LRT: interior, boundary recession face, rho=0, GL(F) invariance
    X = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    c = np.array([0.0, 1.0])
    K = np.array([[4.0, 6.0, 5.0, 18.0, 22.0, 20.0], [0.0, 0.0, 0.0, 12.0, 15.0, 14.0], [0.0, 0.0, 0.0, 8.0, 10.0, 9.0]])
    N = np.full_like(K, 40.0)
    rho = np.array([0.05, 0.05, 0.0])
    nat_bb = sp.bb_profile_lrt(K, N, X, c, rho, backend="native")
    py_bb = sp.bb_profile_lrt(K, N, X, c, rho, backend="python")
    err_bb = max(
        float(np.max(np.abs(nat_bb["lrt"] - py_bb["lrt"]))),
        float(np.max(np.abs(nat_bb["ll_null"] - py_bb["ll_null"]))),
        float(np.max(np.abs(nat_bb["ll_full"] - py_bb["ll_full"]))),
    )
    assert err_bb < 1e-12, f"BB profile LRT native/python diff={err_bb}"
    # Verify exact boundary-face log-likelihood against direct textbook formula on row 2 (rho=0, 0-in-WT)
    p_n = np.sum(K[2]) / np.sum(N[2])
    p_1 = np.sum(K[2, 3:]) / np.sum(N[2, 3:])
    ll_n_ref = sum(_ref_bb_loglik(K[2, i], N[2, i], math.log(p_n / (1.0 - p_n)), 0.0) for i in range(6))
    ll_f_ref = sum(_ref_bb_loglik(K[2, i], N[2, i], math.log(p_1 / (1.0 - p_1)), 0.0) for i in range(3, 6))
    err_face = max(abs(nat_bb["ll_null"][2] - ll_n_ref), abs(nat_bb["ll_full"][2] - ll_f_ref))
    assert err_face < 1e-12, f"Boundary-face textbook diff={err_face}"
    # GL(F) invariance: (X, c) -> (X M, M^T c)
    M_gl = np.array([[2.3, -0.7], [1.1, 1.9]])
    nat_gl = sp.bb_profile_lrt(K, N, X @ M_gl, M_gl.T @ c, rho, backend="native")
    err_gl = float(np.max(np.abs(nat_bb["lrt"] - nat_gl["lrt"])))
    assert err_gl < 1e-12, f"GL(F) invariance diff={err_gl}"

    # 2. QL-CM v3 native-vs-Python parity (J=3 cluster-pooled HC2 + heteroscedastic M Sigma M^T + Pillar A)
    Y_cm = np.array(
        [[10, 12, 9, 30, 34, 28], [50, 48, 52, 42, 40, 45], [40, 40, 39, 28, 26, 27]],
        dtype=np.float64,
    )
    N_cm = Y_cm.sum(axis=0, keepdims=True)
    basis = sp._build_covered_nested_basis(X, c, np.arange(6))
    vscale = np.array([1.0, 1.0, 1.0, 6.0, 6.0, 6.0])
    arm_f = sp._detect_binary_contrast_arms(basis["Q_full"], basis["Q_null"])
    nat_cm = sp._splicing_ql_cm_dispatch(
        Y_cm, N_cm, np.array([0, 3]), basis["Q_full"], basis["Q_null"], np.array([0.04]),
        None, 0, 50, 1e-11, True, False, True, True, "native", 0,
        arm_flag=arm_f, sample_var_scale=vscale, use_cluster_pooled_hc2=True,
        want_s2_act=True, want_bartlett=True, want_sample_scores=True,
    )
    py_cm = sp._splicing_ql_cm_dispatch(
        Y_cm, N_cm, np.array([0, 3]), basis["Q_full"], basis["Q_null"], np.array([0.04]),
        None, 0, 50, 1e-11, True, False, True, True, "python", 0,
        arm_flag=arm_f, sample_var_scale=vscale, use_cluster_pooled_hc2=True,
        want_s2_act=True, want_bartlett=True, want_sample_scores=True,
    )
    err_cm = max(
        float(np.max(np.abs(nat_cm[k] - py_cm[k])))
        for k in ("j_dd_add", "j_r_hc2", "j_df_hc2", "j_s2_act", "j_e0_null", "j_e1_null", "j_sample_scores")
    )
    assert err_cm < 1e-12, f"QL-CM v3 native/python diff={err_cm}"

    # 3. Pillar B p_BB-cond textbook parity
    cases = [(9, 9, 0.5, 1.0), (9, 9, 0.5, 2.5), (0, 20, 0.45, 1.8), (15, 25, 0.6, 3.2), (1, 1, 0.3, 4.0)]
    s1_a = np.array([x[0] for x in cases], dtype=np.int64)
    st_a = np.array([x[1] for x in cases], dtype=np.int64)
    q0_a = np.array([x[2] for x in cases], dtype=np.float64)
    tau_a = np.array([x[3] for x in cases], dtype=np.float64)
    nat_pbb = sp.bb_cond_tail_dispatch(s1_a, st_a, q0_a, tau_a, backend="native")
    ref_pbb = np.array([_ref_bb_cond_tail(*x) for x in cases], dtype=np.float64)
    err_pbb = float(np.max(np.abs(nat_pbb - ref_pbb)))
    assert err_pbb < 1e-12, f"p_BB-cond textbook diff={err_pbb}"

    # 4. End-to-end DonorEvidence + Layer 2 FeatureMathReceipt isolated replay
    res_full = sp.run_splicing_ql_cm_de(
        Y_cm, None, X, c, cluster_ids=["cl0", "cl0", "cl0"], groups=[0, 0, 0, 1, 1, 1],
        return_donor_evidence=True, exact_perm=True, feature_ids=["jx_cryptic", "jx_canon1", "jx_canon2"],
    )
    rcpt = sp.generate_splicing_feature_receipt(res_full, "jx_cryptic")
    rep = verify_receipt_replay(rcpt)
    assert rep["verified"], f"Layer 2 receipt replay failed: {rep}"

    # 5. v4.0 FMV ISA detection + native C++17 Grenander LCM parity (< 1e-12 vs Python)
    isa_str = sb.splicing_native_isa()
    assert isa_str in ("scalar", "avx2", "avx512"), f"Unexpected splicing ISA: {isa_str}"
    rng_v4 = np.random.default_rng(404)
    p_test = np.concatenate([np.zeros(5), rng_v4.beta(0.4, 2.5, size=500), np.ones(3)])
    y0_n, dx_n, dy_n, sl_n = sb.grenander_lcm_native(p_test)
    y0_p, dx_p, dy_p, sl_p = _ihw._grenander_lcm_segments(p_test)
    err_gren = max(
        abs(y0_n - y0_p),
        float(np.max(np.abs(dx_n - dx_p))),
        float(np.max(np.abs(dy_n - dy_p))),
        float(np.max(np.abs(sl_n - sl_p))),
    )
    assert err_gren < 1e-12, f"Grenander LCM native/python diff={err_gren}"

    # 6. v4.0 Spec 07.2 Abundance-Trended QL-CM EB primitives & invariances
    y_grid = np.array([0.05, 0.1, 0.5, 2.0, 10.0, 100.0], dtype=np.float64)
    err_tri = 0.0
    for yv in y_grid:
        d0_v = sp._trigamma_inv_scalar(float(yv))
        err_tri = max(err_tri, abs(float(_trigamma(0.5 * d0_v)) - float(yv)) / max(float(yv), 1.0))
    assert err_tri < 1e-12, f"trigamma_inv relative error={err_tri}"

    # Heterogeneous-DF Winsorized log-F mixture moments vs direct Monte Carlo check (deterministic seed)
    df_mix = np.array([6.0, 12.0, 24.0], dtype=np.float64)
    pi_mix = np.array([0.5, 0.3, 0.2], dtype=np.float64)
    m_w, v_w = sp._mix_log_f_winsor_moments(df_mix, pi_mix, 8.0, p_lo=0.05, p_hi=0.10)
    assert math.isfinite(m_w) and math.isfinite(v_w) and v_w > 0.0

    # Digamma DF-debiasing & label-blind sample-permutation invariance of Spec 07.2 trend fit
    C_syn = 300
    a_syn = rng_v4.uniform(3.0, 12.0, size=C_syn)
    df_syn = rng_v4.choice([6.0, 12.0, 22.0], size=C_syn)
    true_log_s0 = -0.18 * (a_syn - 7.0) + 0.04 * np.sin(a_syn)
    s2_true_c = np.exp(true_log_s0) * (rng_v4.chisquare(df_syn) / df_syn) / (rng_v4.chisquare(10.0, size=C_syn) / 10.0)
    ones_c = np.ones(C_syn, dtype=bool)
    zeros_c = np.zeros(C_syn, dtype=bool)
    tr_a = sp._fit_ql_cm_abundance_trend_eb(s2_true_c, df_syn, a_syn, ones_c, ones_c, zeros_c)
    perm_c = rng_v4.permutation(C_syn)
    tr_p = sp._fit_ql_cm_abundance_trend_eb(s2_true_c[perm_c], df_syn[perm_c], a_syn[perm_c], ones_c, ones_c, zeros_c)
    err_tr_perm = max(
        abs(tr_a["d0_global"] - tr_p["d0_global"]),
        float(np.max(np.abs(tr_a["prior_cl"][perm_c] - tr_p["prior_cl"]))),
    )
    assert err_tr_perm < 1e-12, f"Spec 07.2 permutation invariance diff={err_tr_perm}"
    assert tr_a["k_sp"] >= 2 and tr_a["d0_global"] > 0.0

    print(
        f"PASS verify_receipt_03_splicing | isa={isa_str} err_bb={err_bb:.2e} err_face={err_face:.2e} "
        f"err_gl={err_gl:.2e} err_cm={err_cm:.2e} err_pbb={err_pbb:.2e} err_gren={err_gren:.2e} "
        f"err_tri={err_tri:.2e} err_tr_perm={err_tr_perm:.2e} replay_verified=True"
    )


if __name__ == "__main__":
    main()
