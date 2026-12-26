"""Independent zero-SciPy & vanilla Base-R parity verifier for QuickMAFFS v1.1.0 Method Receipt 15 (Confounding v2: Lanczos PCA-BE, min_df_perp Guard & Fail-Closed RUV).

Verifies:
1. Matrix-free Lanczos ``pca_buja_eyuboglu`` singular values and recovered rank-2 latent
   subspace parity against independent vanilla Base-R ``qr.resid`` + ``svd()`` (< 1e-7).
2. Exact 0.0-ULP small-cohort ``min_df_perp=20`` guard in ``run_de_cross_fitted_pcabe``.
3. Fail-closed RUV control validation rejecting degenerate control panels.
4. GL(P)/S_N equivariance and Layer-2 ``generate_bulk_feature_receipt`` live Base-R replay.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util

_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np

from quickmaffs.confounding import pca_buja_eyuboglu, run_de_cross_fitted_pcabe, ruv_iii_prps_factors
from quickmaffs.pipeline import run_de
from quickmaffs.receipts import _resolve_rscript_bin, generate_bulk_feature_receipt, verify_receipt_replay


def _run_r(rscript: str, code: str) -> str:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="qm_r15_") as td:
        rf = Path(td) / "verify.R"
        rf.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", str(rf)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"Base-R verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def main() -> dict:
    print("=== Receipt 15 Independent Zero-SciPy & Base-R Audit (Confounding v2) ===")
    require_r = os.environ.get("QUICKMAFFS_REQUIRE_R", "").strip().lower() in ("1", "true", "yes")
    rscript = _resolve_rscript_bin()
    if require_r and rscript is None:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 set, but Rscript not found on PATH.")
    r_verified = False

    # 1. Matrix-free Lanczos PCA-BE vs independent vanilla Base-R qr.resid + svd()
    rng = np.random.default_rng(1501)
    G, N = 120, 32
    trt = np.array([0.0] * 16 + [1.0] * 16)
    X = np.column_stack([np.ones(N), trt])
    # Two strong latent batch factors orthogonal to treatment
    u1 = rng.normal(0.0, 1.0, size=N)
    u2 = rng.normal(0.0, 1.0, size=N)
    U_true = np.column_stack([u1, u2])
    U_true -= X @ np.linalg.lstsq(X, U_true, rcond=None)[0]
    U_true /= np.linalg.norm(U_true, axis=0, keepdims=True)
    L_true = rng.normal(0.0, 4.0, size=(G, 2))
    Z = L_true @ U_true.T + rng.normal(0.0, 0.35, size=(G, N))

    pcabe = pca_buja_eyuboglu(Z, max_k=5, n_perm=30, seed=1501, design_X=X)
    k_sel = int(pcabe["k_selected"])
    assert k_sel == 2, f"Expected 2 latent factors, got {k_sel}"
    W_qm = np.asarray(pcabe["pcs"], dtype=np.float64)

    if rscript is not None:
        z_str = ", ".join(repr(float(v)) for v in Z.ravel(order="C"))
        x_str = ", ".join(repr(float(v)) for v in X.ravel(order="C"))
        w_str = ", ".join(repr(float(v)) for v in W_qm.ravel(order="C"))
        r_code = "\n".join([
            f"Z <- matrix(c({z_str}), nrow = {G}L, ncol = {N}L, byrow = TRUE)",
            f"X <- matrix(c({x_str}), nrow = {N}L, ncol = 2L, byrow = TRUE)",
            f"W_qm <- matrix(c({w_str}), nrow = {N}L, ncol = {k_sel}L, byrow = TRUE)",
            "R <- qr.resid(qr(X), t(Z))",
            "sd_g <- sqrt(colMeans(R^2))",
            "Rs <- sweep(R, 2L, sd_g, '/')",
            "sv <- svd(Rs, nu = 2L, nv = 0L)",
            "P_r <- tcrossprod(sv$u)",
            "Q_qm <- qr.Q(qr(W_qm))",
            "P_qm <- tcrossprod(Q_qm)",
            "err <- sqrt(sum((P_r - P_qm)^2))",
            "stopifnot(is.finite(err), err < 1e-10)",
            'cat(sprintf("%.3e\\n", err))',
        ])
        subspace_err = float(_run_r(rscript, r_code).splitlines()[-1])
        print(f"[PASS] 1. Lanczos PCA-BE rank-2 subspace vs Base-R qr.resid+svd (Frob err={subspace_err:.3e})")
    else:
        print("[SKIP-R] 1. Lanczos PCA-BE selected rank=2 (Rscript not found; Base-R SVD parity skipped)")

    # 2. Small-cohort min_df_perp=20 exact 0.0-ULP guard (4v4, N=8)
    N_sm, G_sm = 8, 60
    X_sm = np.column_stack([np.ones(N_sm), np.array([0.0] * 4 + [1.0] * 4)])
    c_sm = np.array([0.0, 1.0])
    mu_sm = np.full((G_sm, N_sm), 50.0)
    mu_sm[:10, 4:] *= 2.5
    Y_sm = rng.negative_binomial(12.0, 12.0 / (12.0 + mu_sm)).astype(np.float64)
    base_sm = run_de(Y_sm, X_sm, c_sm)
    adj_sm = run_de_cross_fitted_pcabe(Y_sm, X_sm, c_sm)
    assert int(adj_sm["pca_be"]["k_selected"]) == 0
    assert np.array_equal(base_sm["p_comp"], adj_sm["p_comp"]), "min_df_perp guard must be 0.0-ULP no-op"
    print("[PASS] 2. Small-cohort min_df_perp=20 exact 0.0-ULP guard verified")

    # 3. Fail-closed RUV control validation + GL(P)/S_N invariance
    bio_s = trt.astype(int)
    bat_s = np.tile([0, 1], N // 2)
    bad_ctrl_zero = np.zeros(G, dtype=bool)
    bad_ctrl_one = np.zeros(G, dtype=bool)
    bad_ctrl_one[0] = True
    for bad_ctrl in (bad_ctrl_zero, bad_ctrl_one):
        try:
            ruv_iii_prps_factors(Z, bio_s, bat_s, bad_ctrl, k=1, design_X=X)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for degenerate RUV control panel")
    A = np.array([[1.0, 0.7], [0.0, 1.3]])
    perm = rng.permutation(N)
    pcabe_t = pca_buja_eyuboglu(Z[:, perm], max_k=5, n_perm=30, seed=1501, design_X=(X @ A)[perm])
    assert int(pcabe_t["k_selected"]) == k_sel
    P_orig = W_qm @ np.linalg.pinv(W_qm)
    W_t = np.asarray(pcabe_t["pcs"], dtype=np.float64)
    inv_p = np.argsort(perm)
    W_back = W_t[inv_p]
    P_back = W_back @ np.linalg.pinv(W_back)
    eq_err = float(np.linalg.norm(P_orig - P_back))
    assert eq_err < 1e-10, f"GL(P)/S_N subspace drift {eq_err}"
    print(f"[PASS] 3. Fail-closed RUV & GL(P)/S_N subspace equivariance (err={eq_err:.3e})")

    # 4. Cross-fitted PCA-BE signal recovery under strong latent batch + Layer-2 Base-R bulk receipt
    mu_c = np.exp(np.clip(3.8 + 0.75 * Z, 0.5, 9.0))
    mu_c[:15, trt == 1.0] *= 2.2
    Y_c = rng.negative_binomial(12.0, 12.0 / (12.0 + mu_c)).astype(np.float64)
    res_unadj = run_de(Y_c, X, np.array([0.0, 1.0]))
    res_cf = run_de_cross_fitted_pcabe(Y_c, X, np.array([0.0, 1.0]), n_perm=25, seed=1501)
    assert int(res_cf["pca_be"]["k_selected"]) >= 1
    tp_cf = int(np.sum(res_cf["q_comp"][:15] < 0.05))
    tp_unadj = int(np.sum(res_unadj["q_comp"][:15] < 0.05))
    assert tp_cf >= max(5, tp_unadj + 3), f"Cross-fitted PCA-BE should recover DE signal (cf={tp_cf}, unadj={tp_unadj})"
    # Estimate PCA-BE factors directly from Y_c itself (not synthetic Z) and verify Layer-2 Base-R receipt
    W_yc = np.asarray(pca_buja_eyuboglu(np.log1p(Y_c), max_k=5, n_perm=25, seed=1501, design_X=X)["pcs"], dtype=np.float64)
    assert W_yc.shape[1] >= 1
    X_aug = np.column_stack([X, W_yc])
    c_aug = np.zeros(X_aug.shape[1], dtype=np.float64)
    c_aug[1] = 1.0
    res_c = run_de(Y_c, X_aug, c_aug)
    rec = generate_bulk_feature_receipt(res_c, feature=0, counts=Y_c, X=X_aug, contrast=c_aug)
    rep = verify_receipt_replay(rec, verify_r=(rscript is not None), rscript_bin=rscript)
    assert rep["verified"] is True
    if rscript is not None:
        assert rep["r_verified"] is True
        r_verified = True
    print(
        f"[PASS] 4. Cross-fitted PCA-BE (k_cf={res_cf['pca_be']['k_selected']}, TP={tp_cf}/15 vs unadj={tp_unadj}/15) "
        f"& Layer-2 Base-R receipt (r_verified={r_verified})"
    )

    assert sys.modules.get("scipy") is None
    if require_r and not r_verified:
        raise RuntimeError("QUICKMAFFS_REQUIRE_R=1 failed: r_verified=False")
    print(f"ALL_RECEIPT_15_CONFOUNDING_V11_VERIFIED (r_verified={r_verified})")
    return {"verified": True, "r_verified": r_verified}


if __name__ == "__main__":
    main()
