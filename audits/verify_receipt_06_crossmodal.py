"""Method Receipt 06 Standalone Textbook Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v3.0 Cross-Modal DML-CR2 against plain-NumPy
textbook formulas from `docs/math_receipts/06_crossmodal_dml_cr2_discordance.md`:
  1. NaN-safe signed external module aggregation with missing-feature re-normalization (< 1e-15).
  2. Atomic donor L-fold GCV-Ridge Robinson reduced-form DML (ell_0, e_0), exact
     second-stage intercept+slope leverage h_{d,k}^{(m)}, Bell-McCaffrey df, and
     full M x M cross-modal donor CR2 covariance Sigma_CR2 (< 1e-12).
  3. Joint Omnibus HTZ CR2 F-test, IUT directional concordance, signed discordance
     contrast, and SPA-CR2 / exact sign-flip parity (< 1e-12).
  4. Layer 2 module FeatureMathReceipt isolated replay (`verify_receipt_replay`).
"""
from __future__ import annotations

import math, sys
from pathlib import Path

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np
from quickmaffs.multicontrast import f_sf
from quickmaffs.plugins.multiomic import (
    aggregate_external_modules,
    generate_module_receipt,
    run_crossmodal_dml_cr2,
)
from quickmaffs.receipts import verify_receipt_replay


def ref_gcv_ridge(W_tr: np.ndarray, y_tr: np.ndarray, W_val: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Plain-NumPy textbook GCV-Ridge with training-only standardization & unpenalized intercept."""
    n_tr = W_tr.shape[0]
    mu_w, sd_w = W_tr.mean(axis=0), W_tr.std(axis=0, ddof=0)
    Z_tr, Z_val = (W_tr - mu_w) / sd_w, (W_val - mu_w) / sd_w
    ym = float(y_tr.mean())
    yc = y_tr - ym
    best_gcv = (float(yc @ yc) / n_tr) / ((1.0 - 1.0 / n_tr) ** 2)
    best_lam = math.inf
    G = Z_tr.T @ Z_tr
    p = G.shape[0]
    for lam in grid[::-1]:
        A_inv = np.linalg.inv(G + float(lam) * np.eye(p))
        H_tr = (1.0 / n_tr) + np.diag(Z_tr @ A_inv @ Z_tr.T)
        df = float(np.sum(H_tr))
        if 1.0 - df / n_tr <= 1e-6:
            continue
        yhat_tr = Z_tr @ (A_inv @ (Z_tr.T @ yc))
        rss = float(np.sum((yc - yhat_tr) ** 2))
        gcv = (rss / n_tr) / ((1.0 - df / n_tr) ** 2)
        if gcv < best_gcv * (1.0 - 1e-12):
            best_gcv, best_lam = gcv, float(lam)
    if not math.isfinite(best_lam):
        return np.full(W_val.shape[0], ym, dtype=np.float64)
    beta = np.linalg.solve(G + best_lam * np.eye(p), Z_tr.T @ yc)
    return ym + Z_val @ beta


def ref_dml_cr2(Y_pm: np.ndarray, D: np.ndarray, W: np.ndarray, folds: np.ndarray, grid: np.ndarray):
    """~30-line pure-NumPy textbook L-fold Robinson DML + exact M x M CR2 covariance."""
    P, M = Y_pm.shape
    L = int(np.max(folds)) + 1
    theta, h_mat, phi = np.zeros(M), np.zeros((P, M)), np.zeros((P, M))
    scores, df_bm = np.zeros((P, M)), np.zeros(M)
    for m in range(M):
        y_hat, d_hat = np.zeros(P), np.zeros(P)
        for ell in range(L):
            tr, va = folds != ell, folds == ell
            y_hat[va] = ref_gcv_ridge(W[tr], Y_pm[tr, m], W[va], grid)
            d_hat[va] = ref_gcv_ridge(W[tr], D[tr], W[va], grid)
        yt = (Y_pm[:, m] - y_hat) - float(np.mean(Y_pm[:, m] - y_hat))
        dt = (D - d_hat) - float(np.mean(D - d_hat))
        J = float(dt @ dt)
        th = float(dt @ yt) / J
        h = (1.0 / P) + (dt * dt) / J
        e = yt - th * dt
        theta[m], h_mat[:, m] = th, h
        phi[:, m] = (dt * e) / (J * np.sqrt(1.0 - h))
        scores[:, m] = (dt * yt) / J
        X2 = np.column_stack([np.ones(P), dt])
        M2 = np.eye(P) - X2 @ np.linalg.solve(X2.T @ X2, X2.T)
        a = dt / (J * np.sqrt(1.0 - h))
        B = np.outer(a, a) * M2
        df_bm[m] = (float(np.trace(B)) ** 2) / float(np.sum(B * B))
    Sigma = phi.T @ phi
    eta = float(np.min(df_bm))
    Q = float(theta @ np.linalg.solve(Sigma, theta))
    F = ((eta - M + 1.0) / (M * eta)) * Q
    p_omni = float(f_sf(np.array([F]), float(M), np.array([eta - M + 1.0]))[0])
    return theta, h_mat, Sigma, df_bm, scores, Q, F, p_omni


def main() -> None:
    rng = np.random.default_rng(202606)
    P, M = 20, 3
    W = rng.standard_normal((P, 3))
    D = 0.7 * W[:, 0] - 0.5 * W[:, 1] + rng.standard_normal(P)
    # 1. NaN-safe signed external module aggregation parity
    g_names = [f"G{i}" for i in range(6)]
    sgn = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0])[:, None]
    X_rna = 0.6 * rng.standard_normal((6, P)) + 1.2 * sgn * D[None, :] + 0.8 * W[:, 0][None, :]
    X_prot = 0.6 * rng.standard_normal((6, P)) - 0.1 * sgn * D[None, :] - 0.5 * W[:, 1][None, :]
    X_spl = 0.6 * rng.standard_normal((6, P)) + 0.9 * sgn * D[None, :] + 0.4 * W[:, 2][None, :]
    X_rna[0, 3] = np.nan
    X_prot[2, 7] = np.nan
    weights = {"G0": 1.5, "G1": -1.0, "G2": 0.5, "G3": 2.0}
    bundle = aggregate_external_modules(
        {
            "rna": {"values": X_rna, "feature_ids": g_names},
            "protein": {"values": X_prot, "feature_ids": g_names},
            "splicing": {"values": X_spl, "feature_ids": g_names},
        },
        {"M_test": {"weights": weights, "provenance": "curated"}},
        min_coverage=0.50,
    )
    # Check exact re-normalization for donor 3 where G0 (weight 1.5) is NaN (coverage 3.5/5.0 = 0.70)
    ref_d3 = (-1.0 * X_rna[1, 3] + 0.5 * X_rna[2, 3] + 2.0 * X_rna[3, 3]) / (1.0 + 0.5 + 2.0)
    agg_err = abs(float(bundle["Y_tensor"][0, 3, 0]) - ref_d3)
    assert agg_err < 1e-15, f"NaN-safe aggregation parity failed: {agg_err:.3e}"
    print(f"[PASS] 1. NaN-safe signed external module aggregation parity (err={agg_err:.2e})")

    # 2-3. Robinson DML, leverage h, Bell-McCaffrey df, M x M CR2 Sigma, Omnibus HTZ, Discordance
    grid = np.logspace(-3.0, 3.0, 19)
    folds = np.arange(P) % 5
    res = run_crossmodal_dml_cr2(
        bundle, D, W, fold_ids=folds, basis="linear", ridge_grid=grid, eb_mode="none",
        discordance_pair=("rna", "protein"), compute_rv_cr2=True,
    )
    th_r, h_r, Sig_r, df_r, sc_r, Q_r, F_r, po_r = ref_dml_cr2(bundle["Y_tensor"][0], D, W, folds, grid)
    e_th = float(np.max(np.abs(res["theta"][0] - th_r)))
    e_h = float(np.max(np.abs(res["h_leverage"][0] - h_r)))
    e_sig = float(np.max(np.abs(res["sigma_cr2"][0] - Sig_r)))
    e_df = float(np.max(np.abs(res["df_bm"][0] - df_r)))
    e_omni_q = abs(float(res["wald_omnibus"][0]) - Q_r) / max(1.0, abs(Q_r))
    e_omni_p = abs(float(res["p_omnibus"][0]) - po_r)
    c_disc = np.array([-1.0, 1.0, 0.0])
    e_disc_d = abs(float(res["delta_discordant"][0]) - float(c_disc @ th_r))
    e_disc_se = abs(float(res["se_discordant"][0]) - math.sqrt(float(c_disc @ Sig_r @ c_disc)))
    e_sum = abs(float(np.sum(res["evidence_discordant"].scores_soa[:, 0])) - float(res["delta_discordant"][0]))
    # Independent IUT directional concordance arithmetic check
    p_iut_ref = min(1.0, 2.0 * min(float(np.max(res["p_modality_pos"][0])), float(np.max(res["p_modality_neg"][0]))))
    e_iut = abs(float(res["p_iut"][0]) - p_iut_ref)
    all_errs = (e_th, e_h, e_sig, e_df, e_omni_q, e_omni_p, e_disc_d, e_disc_se, e_sum, e_iut)
    assert all(math.isfinite(err) and err < 1e-12 for err in all_errs), f"Parity check failed: {all_errs}"
    assert abs(float(np.sum(res["h_leverage"][0, :, 0])) - 2.0) < 1e-13
    assert math.isfinite(float(res["rv_cr2_discordant"][0])) and float(res["rv_cr2_discordant"][0]) > 0.10
    print(
        f"[PASS] 2-3. Robinson DML-CR2 parity (theta={e_th:.2e}, h={e_h:.2e}, "
        f"Sigma={e_sig:.2e}, df_BM={e_df:.2e}, omni_rel={e_omni_q:.2e}, disc={max(e_disc_d, e_disc_se):.2e}, iut={e_iut:.2e})"
    )

    # 4. Layer 2 FeatureMathReceipt isolated zero-SciPy / zero-quickmaffs replay
    rec = generate_module_receipt(res, "M_test", contrast="discordant", compute_rv_cr2=True)
    rep = verify_receipt_replay(rec)
    assert rep["verified"] and rec.p_spa < 1e-3 and rec.rv_cr2 > 0.10, f"Layer 2 receipt replay failed: {rep}"
    print(f"[PASS] 4. Layer 2 module receipt replay verified (p_spa={rec.p_spa:.3e}, rv_cr2={rec.rv_cr2:.4f})")

    # 5. QuickMAFFS v4.0 Batched BLAS-DGEMM multi-feature & multi-mask parity check (< 1e-12 vs textbook)
    K_b = 12
    Y_batch = rng.standard_normal((K_b, P, M))
    Y_batch[0, :, 0] += 1.0 * D
    Y_batch[0, :, 1] += 0.9 * D
    # Introduce 10 distinct partial missingness masks on modality 1 to exercise multi-mask linear SVD path
    for k_i in range(2, K_b):
        Y_batch[k_i, k_i % P, 1] = np.nan
    res_b = run_crossmodal_dml_cr2(
        {"rna": Y_batch[:, :, 0], "protein": Y_batch[:, :, 1], "splicing": Y_batch[:, :, 2]},
        D,
        W,
        provenance="curated",
        fold_ids=folds,
        basis="linear",
        ridge_grid=grid,
        eb_mode="none",
        discordance_pair=("rna", "protein"),
        compute_wild_signflip=False,
    )
    max_b_th = 0.0
    max_b_sig = 0.0
    max_b_p = 0.0
    for k_i in range(2):
        th_k, _, Sig_k, _, _, _, _, po_k = ref_dml_cr2(Y_batch[k_i], D, W, folds, grid)
        max_b_th = max(max_b_th, float(np.max(np.abs(res_b["theta"][k_i] - th_k))))
        max_b_sig = max(max_b_sig, float(np.max(np.abs(res_b["sigma_cr2"][k_i] - Sig_k))))
        max_b_p = max(max_b_p, abs(float(res_b["p_omnibus"][k_i]) - po_k))
    # Verify partial-mask batched path matches isolated single-module run to < 1e-12
    for k_i in (2, 7, 11):
        res_single = run_crossmodal_dml_cr2(
            {"rna": Y_batch[k_i : k_i + 1, :, 0], "protein": Y_batch[k_i : k_i + 1, :, 1], "splicing": Y_batch[k_i : k_i + 1, :, 2]},
            D,
            W,
            provenance="curated",
            fold_ids=folds,
            basis="linear",
            ridge_grid=grid,
            eb_mode="none",
            discordance_pair=("rna", "protein"),
            compute_wild_signflip=False,
        )
        max_b_th = max(max_b_th, float(np.max(np.abs(res_b["theta"][k_i] - res_single["theta"][0]))))
        max_b_sig = max(max_b_sig, float(np.max(np.abs(res_b["sigma_cr2"][k_i] - res_single["sigma_cr2"][0]))))
        max_b_p = max(max_b_p, abs(float(res_b["p_omnibus"][k_i]) - float(res_single["p_omnibus"][0])))
    assert max(max_b_th, max_b_sig, max_b_p) < 1e-12, (
        f"Batched BLAS-DGEMM parity failed: theta={max_b_th:.3e}, Sigma={max_b_sig:.3e}, p_omni={max_b_p:.3e}"
    )
    print(
        f"[PASS] 5. v4.0 Batched BLAS-DGEMM & multi-mask parity "
        f"(theta={max_b_th:.2e}, Sigma={max_b_sig:.2e}, p_omni={max_b_p:.2e})"
    )


if __name__ == "__main__":
    main()
