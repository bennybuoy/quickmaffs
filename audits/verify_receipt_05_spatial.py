"""Method Receipt 05 Standalone Textbook Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v3.0 spatial primitives against plain-NumPy textbook
formulas from `docs/math_receipts/05_spatial_gradient_partial_conjunction.md`:
  1. Rotation- and reflection-invariant 2-D/3-D signed niche-boundary distance (< 1e-12).
  2. Matérn (nu=3/2) contrast-orthogonal spectral band variance & Welch-Satterthwaite df (< 1e-12).
  3. Benjamini-Heller r-of-P directional partial conjunction (Bonferroni/Simes/Fisher) &
     exact 2r <= P bidirectional tie guard (< 1e-12).
  4. Layer 2 spatial FeatureMathReceipt isolated replay (`verify_receipt_replay`).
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
from quickmaffs._special import chi2_sf
from quickmaffs.plugins.spatial import (
    build_matern32_spectral_basis,
    compute_matern_spectral_variance,
    compute_signed_boundary_distance,
    generate_spatial_gene_receipt,
    partial_conjunction_donors,
    run_spatial_gradient_cr2,
)
from quickmaffs.receipts import verify_receipt_replay


def ref_signed_dist_and_matern(coords: np.ndarray, is_t: np.ndarray, R_mat: np.ndarray, weighting: str):
    """~35-line pure-NumPy textbook reference for signed distance + Matérn nu=3/2 spectral variance."""
    N = coords.shape[0]
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    pitch = float(np.median(np.min(np.where(D > 1e-12, D, np.inf), axis=1)))
    delta = np.where(is_t, np.min(D[:, ~is_t], axis=1), -np.min(D[:, is_t], axis=1))
    t_lin = np.tanh(delta / (3.0 * pitch))

    Q0 = np.ones((N, 1)) / math.sqrt(N)
    t_tilde = t_lin - Q0 @ (Q0.T @ t_lin)
    nt = float(np.linalg.norm(t_tilde))
    u_t = t_tilde / nt

    s3 = math.sqrt(3.0) / (4.0 * pitch)
    K = (1.0 + s3 * D) * np.exp(-s3 * D)
    P0 = Q0 @ Q0.T
    Kt = (np.eye(N) - P0) @ K @ (np.eye(N) - P0)
    ev, V = np.linalg.eigh(0.5 * (Kt + Kt.T))
    idx = np.argsort(ev)[::-1]
    ev, V = ev[idx], V[:, idx]
    R_eff = min(32, N - 1 - 6)
    while R_eff > 1 and abs(ev[R_eff - 1] - ev[R_eff]) <= 1e-8 * max(ev[R_eff - 1], 1e-30):
        R_eff -= 1
    lam, U = ev[:R_eff], V[:, :R_eff]
    U = U - Q0 @ (Q0.T @ U)
    U, _ = np.linalg.qr(U, mode="reduced")

    a_all, C_all = U.T @ u_t, R_mat @ U
    dot_u, r2 = R_mat @ u_t, np.sum(R_mat * R_mat, axis=1)
    v_sum, dws = np.zeros(R_mat.shape[0]), np.zeros(R_mat.shape[0])
    b0 = 0
    while b0 < R_eff:
        b1 = min(R_eff, b0 + 8)
        while b1 < R_eff and abs(lam[b1 - 1] - lam[b1]) <= 1e-8 * max(lam[b1 - 1], 1e-30):
            b1 += 1
        if R_eff - b1 < 8:
            b1 = R_eff
        sq = np.sqrt(lam[b0:b1]) if weighting == "matern" else np.ones(b1 - b0)
        ab, vsig, Cb = a_all[b0:b1] * sq, a_all[b0:b1] / sq, C_all[:, b0:b1] / sq[None, :]
        ab2 = float(ab @ ab)
        e1 = ab / math.sqrt(ab2)
        psq = (Cb @ e1) ** 2
        q_sub = 1
        if weighting == "matern" and (b1 - b0) > 2:
            vo = vsig - float(e1 @ vsig) * e1
            vn2 = float(vo @ vo)
            if vn2 > 1e-18 * max(float(vsig @ vsig), 1e-30):
                psq = psq + (Cb @ (vo / math.sqrt(vn2))) ** 2
                q_sub = 2
        df_b = float(b1 - b0 - q_sub)
        s2 = np.maximum(0.0, (np.sum(Cb * Cb, axis=1) - psq) / df_b)
        v_sum += ab2 * s2
        dws += ((ab2 * s2) ** 2) / df_b
        b0 = b1
    ap2 = max(0.0, 1.0 - float(a_all @ a_all))
    dp = N - 1 - R_eff
    proj_p = (dot_u - C_all @ a_all) / math.sqrt(ap2)
    s2p = (r2 - np.sum(C_all * C_all, axis=1) - proj_p ** 2) / (dp - 1)
    v_sum += ap2 * s2p
    dws += ((ap2 * s2p) ** 2) / (dp - 1)
    return delta, t_lin, dot_u / nt, v_sum / (nt ** 2), dws / (nt ** 4)


def main() -> None:
    rng = np.random.default_rng(202605)
    gx, gy = np.meshgrid(np.arange(8, dtype=float), np.arange(8, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 64 spots
    is_t = xy[:, 0] >= 4.0
    Z = rng.standard_normal((12, xy.shape[0]))
    R_mat = Z - np.mean(Z, axis=1, keepdims=True)
    Q0 = np.ones((xy.shape[0], 1)) / math.sqrt(xy.shape[0])

    # 1. Signed niche-boundary distance + 2D rotation/reflection invariance
    sd = compute_signed_boundary_distance(xy, is_t)
    theta_rot = 1.13
    R_orth = np.array([[math.cos(theta_rot), -math.sin(theta_rot)], [math.sin(theta_rot), math.cos(theta_rot)]])
    R_refl = R_orth @ np.diag([1.0, -1.0])
    sd_rot = compute_signed_boundary_distance(xy @ R_refl.T + np.array([17.3, -9.2]), is_t)
    rot_err = float(np.max(np.abs(sd["t_lin"] - sd_rot["t_lin"])))
    assert rot_err < 1e-12, f"Rotation/reflection invariance failed: {rot_err:.3e}"

    # 2. Matérn spectral variance parity (both matern and uniform weighting)
    t_tilde = sd["t_lin"] - Q0 @ (Q0.T @ sd["t_lin"])
    nt = float(np.linalg.norm(t_tilde))
    u_t = t_tilde / nt
    basis = build_matern32_spectral_basis(xy, Q0, max_rank=32, length_scale_mult=4.0, nystrom_threshold=1500)
    for wmode in ("matern", "uniform"):
        d_ref, tl_ref, th_ref, v_ref, dws_ref = ref_signed_dist_and_matern(xy, is_t, R_mat, wmode)
        th, v, dws = compute_matern_spectral_variance(
            R_mat, u_t, nt, basis["U"], basis["eigenvalues"], 1, band_width=8, spectral_weighting=wmode
        )
        assert float(np.max(np.abs(sd["signed_distance"] - d_ref))) < 1e-12
        assert float(np.max(np.abs(sd["t_lin"] - tl_ref))) < 1e-12
        assert float(np.max(np.abs(th - th_ref))) < 1e-12
        assert float(np.max(np.abs(v - v_ref))) < 1e-12
        assert float(np.max(np.abs(dws - dws_ref))) < 1e-12
        # Verify zero H1 signal leakage on noiseless pure-gradient signal R = u_t
        _, v_sig, _ = compute_matern_spectral_variance(
            u_t[None, :], u_t, nt, basis["U"], basis["eigenvalues"], 1, band_width=8, spectral_weighting=wmode
        )
        assert float(v_sig[0]) < 1e-12, f"H1 signal leakage under {wmode}: {v_sig[0]:.3e}"
    print(f"[PASS] 1-2. Signed distance & Matérn spectral variance parity (< 1e-12; rot/refl err={rot_err:.2e})")

    # 3. Benjamini-Heller partial conjunction & 2r <= P bidirectional tie guard
    p_pos = np.array([[1e-4, 1e-4, 0.9999], [2e-4, 2e-4, 0.9998], [0.9999, 0.9999, 1e-4], [0.9998, 0.9998, 2e-4]])
    p_neg = 1.0 - p_pos
    # Column 0: 2 pos (1e-4, 2e-4) vs 2 neg (1e-4, 2e-4) at r=2, P=4 (2r <= P!) -> bidirectional tie guard!
    pc_b = partial_conjunction_donors(p_pos=p_pos, p_neg=p_neg, r=2, method="bonferroni", alpha=0.05)
    assert pc_b["direction"][0] == 0 and bool(pc_b["bidirectional_heterogeneous"][0])
    assert abs(float(pc_b["p_pc_pos"][0]) - 3.0 * 2e-4) < 1e-15
    assert abs(float(pc_b["p_pc_dir"][0]) - 2.0 * 3.0 * 2e-4) < 1e-15
    # Verify Simes & Fisher formulas on P=3, r=2
    p3_pos = np.array([[1e-5], [2e-3], [0.4]])
    p3_neg = 1.0 - p3_pos
    pc_s = partial_conjunction_donors(p_pos=p3_pos, p_neg=p3_neg, r=2, method="simes")
    pc_f = partial_conjunction_donors(p_pos=p3_pos, p_neg=p3_neg, r=2, method="fisher")
    assert abs(float(pc_s["p_pc_pos"][0]) - min(1.0, min(2.0 * 2e-3, 1.0 * 0.4))) < 1e-15
    fisher_ref = float(chi2_sf(-2.0 * (math.log(2e-3) + math.log(0.4)), 4.0))
    assert abs(float(pc_f["p_pc_pos"][0]) - fisher_ref) < 1e-14
    print("[PASS] 3. Benjamini-Heller r-of-P partial conjunction (Bonf/Simes/Fisher) & 2r<=P tie guard")

    # 4. End-to-end 3-donor gradient + Layer 2 FeatureMathReceipt isolated replay
    gx2, gy2 = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
    xy2 = np.column_stack([gx2.ravel(), gy2.ravel()])
    is_t2 = xy2[:, 0] >= 6.0
    sd2 = compute_signed_boundary_distance(xy2, is_t2)
    coords3 = np.vstack([xy2, xy2, xy2])
    donors3 = np.repeat(["D0", "D1", "D2"], xy2.shape[0])
    dom3 = np.tile(np.where(is_t2, "WM", "L3"), 3)
    mu = np.full((24, coords3.shape[0]), 20.0)
    mu[0] = 20.0 * np.exp(1.4 * np.tile(sd2["t_lin"], 3))
    Y3 = rng.poisson(mu).astype(np.float64)
    res = run_spatial_gradient_cr2(
        Y3, coords3, donor_ids=donors3, domain_labels=dom3, target_domain="WM", reference_domain="L3",
        gene_names=[f"G{i}" for i in range(24)], r=2,
    )
    rec = generate_spatial_gene_receipt(res, "G0")
    rep = verify_receipt_replay(rec)
    assert rep["verified"] and res["p_pc_dir"][0] < 1e-3 and res["direction"][0] == 1
    print(f"[PASS] 4. End-to-end 3-donor gradient (p_pc_dir={res['p_pc_dir'][0]:.2e}) & Layer 2 replay verified")


if __name__ == "__main__":
    main()
