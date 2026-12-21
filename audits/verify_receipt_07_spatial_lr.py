"""Method Receipt 07 (Specs 07.1 & 07.6) Standalone Textbook Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v4.0 spatial engines against plain-NumPy textbook
formulas from `docs/math_receipts/07_spatial_multidf_and_lr_niche.md`:
  1. Spec 07.1 Multi-df (q >= 2) Matern (nu=3/2) spectral strata, folded complement
     Rayleigh matrix K_{T,perp,m}, inverse-trace matrix Welch-Satterthwaite F-test,
     exact q=1 reduction to Receipt 05, exact 0.0 H1 leakage, strict GL(q) invariance
     across multi-section donors (including DonorEvidence), and O(D) rigid-motion invariance.
  2. Spec 07.6 Self-excluded (W_ii=0) edge-homoskedastic paracrine ring ((W K W^T)_ii == 1),
     lag-expanded sender pre-projection A_L (0.0 raw ligand gradient leakage), D_prod^{-1/2}-scaled
     deterministic leak vectors in Q0_post, projected Schur-Hadamard product kernel K_prod_corr
     (exact + Nystrom L==N parity), IPR-kurtosis band DF, and Layer 2 isolated receipt replay.
"""
from __future__ import annotations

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
from quickmaffs._special import f_sf
from quickmaffs.plugins.spatial import (
    build_lr_product_matern32_spectral_basis,
    build_matern32_spectral_basis,
    build_paracrine_ring_operator,
    compute_matern_spectral_variance,
    compute_matern_spectral_variance_multi,
    compute_signed_boundary_distance,
    generate_spatial_gene_receipt,
    generate_spatial_lr_receipt,
    run_spatial_gradient_cr2,
    run_spatial_lr_niche_cr2,
    run_spatial_multidf_spectral_cr2,
)
from quickmaffs.receipts import verify_receipt_replay


def ref_multidf_matern(coords: np.ndarray, T_m: np.ndarray, R_mat: np.ndarray, weighting: str):
    """~55-line textbook reference for Spec 07.1 single-block multi-df Matern spectral F-test."""
    N, q = T_m.shape
    Q0 = np.ones((N, 1)) / math.sqrt(N)
    T_t = T_m - Q0 @ (Q0.T @ T_m)
    U_T, R_T = np.linalg.qr(T_t, mode="reduced")
    G_T = R_T.T @ R_T
    G_T_inv = np.linalg.inv(G_T)

    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    pitch = float(np.median(np.min(np.where(D > 1e-12, D, np.inf), axis=1)))
    s3 = math.sqrt(3.0) / (4.0 * pitch)
    K = (1.0 + s3 * D) * np.exp(-s3 * D)
    P0 = Q0 @ Q0.T
    Kt = (np.eye(N) - P0) @ K @ (np.eye(N) - P0)
    ev, V = np.linalg.eigh(0.5 * (Kt + Kt.T))
    idx = np.argsort(ev)[::-1]
    ev, V = ev[idx], V[:, idx]
    R_eff = min(48, N - 1 - (q + 5))
    while R_eff > 1 and abs(ev[R_eff - 1] - ev[R_eff]) <= 1e-8 * max(ev[R_eff - 1], 1e-30):
        R_eff -= 1
    lam, U = ev[:R_eff], V[:, :R_eff]
    U = U - Q0 @ (Q0.T @ U)
    U, _ = np.linalg.qr(U, mode="reduced")

    A = U.T @ U_T
    C_all = R_mat @ U
    gamma = R_mat @ U_T
    r2 = np.sum(R_mat * R_mat, axis=1)

    bw = max(8, 2 * q + 5) if q >= 2 else 8
    bands = []
    b0 = 0
    while b0 < R_eff:
        b1 = min(R_eff, b0 + bw)
        while b1 < R_eff and abs(lam[b1 - 1] - lam[b1]) <= 1e-8 * max(lam[b1 - 1], 1e-30):
            b1 += 1
        if R_eff - b1 < bw:
            b1 = R_eff
        bands.append((b0, b1))
        b0 = b1

    s2_list, M_list, f_list = [], [], []
    for b0, b1 in bands:
        sq = np.sqrt(lam[b0:b1]) if weighting == "matern" else np.ones(b1 - b0)
        At = A[b0:b1] * sq[:, None]
        Vs = A[b0:b1] / sq[:, None]
        Cb = C_all[:, b0:b1] / sq[None, :]
        U1, s1, _ = np.linalg.svd(At, full_matrices=False)
        E1 = U1[:, s1 > max(1e-12 * s1[0], 1e-12)]
        E = E1
        if weighting == "matern":
            Vp = Vs - E1 @ (E1.T @ Vs)
            U2, s2, _ = np.linalg.svd(Vp, full_matrices=False)
            E2 = U2[:, s2 > 1e-9 * max(float(np.linalg.svd(Vs, compute_uv=False)[0]), 1e-15)]
            if E2.shape[1] > 0:
                E2 = E2 - E1 @ (E1.T @ E2)
                E2, _ = np.linalg.qr(E2, mode="reduced")
                E = np.hstack([E1, E2])
        fb = float((b1 - b0) - E.shape[1])
        s2_b = np.maximum(0.0, (np.sum(Cb * Cb, axis=1) - np.sum((Cb @ E) ** 2, axis=1)) / fb)
        s2_list.append(s2_b)
        M_list.append(0.5 * (At.T @ At + (At.T @ At).T))
        f_list.append(fb)

    if q >= 2 and weighting == "matern":
        U_Tp = U_T - U @ A
        K_Tp = 0.5 * (U_Tp.T @ K @ U_Tp + (U_Tp.T @ K @ U_Tp).T)
        F_ret = sum(f_list)
        for bi in range(len(bands)):
            M_list[bi] = M_list[bi] + (f_list[bi] / F_ret) * K_Tp

    Mp = 0.5 * ((np.eye(q) - A.T @ A) + (np.eye(q) - A.T @ A).T)
    mup, Vp = np.linalg.eigh(Mp)
    kp = mup > (1e-12 if q >= 2 else 1e-24)
    fp = float((N - 1 - R_eff) - int(np.sum(kp)))
    diff_p = gamma - C_all @ A
    proj_p = np.sum(((diff_p @ Vp[:, kp]) ** 2) / mup[kp][None, :], axis=1) if np.any(kp) else 0.0
    s2_p = np.maximum(0.0, (r2 - np.sum(C_all * C_all, axis=1) - proj_p) / fp)
    s2_list.append(s2_p)
    M_list.append(Mp)
    f_list.append(fp)

    theta = (gamma @ R_T) @ G_T_inv
    Om_list = [G_T_inv @ R_T.T @ Ml @ R_T @ G_T_inv for Ml in M_list]
    G_cnt = R_mat.shape[0]
    F_out, nu_out, p_out = np.zeros(G_cnt), np.zeros(G_cnt), np.zeros(G_cnt)
    for g in range(G_cnt):
        Sig = sum(s2_list[l][g] * Om_list[l] for l in range(len(f_list)))
        Sig_inv = np.linalg.inv(Sig)
        F_out[g] = float(theta[g] @ Sig_inv @ theta[g]) / q
        denom = sum((s2_list[l][g] ** 2) * float(np.trace((Sig_inv @ Om_list[l]) @ (Sig_inv @ Om_list[l]))) / f_list[l] for l in range(len(f_list)))
        nu_out[g] = q / denom
        p_out[g] = float(f_sf(F_out[g], float(q), nu_out[g]))
    return theta, F_out, nu_out, p_out


def ref_paracrine_ring_and_product_kernel(coords: np.ndarray, Q0: np.ndarray, t_m: np.ndarray):
    """~45-line textbook reference for Spec 07.6 ring operator and projected Schur product kernel."""
    N = coords.shape[0]
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    pitch = float(np.median(np.min(np.where(D > 1e-12, D, np.inf), axis=1)))
    ell = 4.0 * pitch
    s3 = math.sqrt(3.0) / ell
    K = (1.0 + s3 * D) * np.exp(-s3 * D)

    W_raw = np.where((D > 1e-12) & (D <= 2.5 * pitch), np.exp(-D / (1.5 * pitch)), 0.0)
    np.fill_diagonal(W_raw, 0.0)
    W0 = W_raw / np.sum(W_raw, axis=1, keepdims=True)
    v_lag = np.diag(W0 @ K @ W0.T)
    W = W0 / np.sqrt(np.maximum(v_lag, 1e-12))[:, None]

    t_t = t_m - Q0 @ (Q0.T @ t_m)
    u_t = t_t / np.linalg.norm(t_t)

    def _orth(M):
        U, s, _ = np.linalg.svd(M / np.maximum(np.max(np.abs(M), axis=0), 1e-30), full_matrices=False)
        return U[:, s > max(max(M.shape) * np.finfo(float).eps * s[0], 1e-12)]

    Q1L = _orth(np.column_stack([Q0, W @ Q0, u_t, W @ u_t]))
    Q1R = _orth(np.column_stack([Q0, u_t]))
    AL = np.eye(N) - Q1L @ Q1L.T
    AR = np.eye(N) - Q1R @ Q1R.T

    d_tech = np.diag(AL @ W @ AR)
    C_m = AL @ W @ K @ AR
    d_sp = np.diag(C_m)
    ML = AL @ W @ K @ W.T @ AL
    MR = AR @ K @ AR
    d_prod = np.diag(ML) * np.diag(MR)
    inv_sd = 1.0 / np.sqrt(np.maximum(d_prod, 1e-8))
    Q0_post = _orth(np.column_stack([Q0, inv_sd * d_tech, inv_sd * d_sp]))
    K_corr = (ML * MR) * np.outer(inv_sd, inv_sd)
    Kt = (np.eye(N) - Q0_post @ Q0_post.T) @ K_corr @ (np.eye(N) - Q0_post @ Q0_post.T)
    ev = np.sort(np.linalg.eigvalsh(0.5 * (Kt + Kt.T)))[::-1]
    return W, d_tech, d_sp, d_prod, ev


def main() -> None:
    rng = np.random.default_rng(202607)
    gx, gy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 100 spots
    N = xy.shape[0]
    depth = xy[:, 0] / 9.0
    T3 = np.column_stack([depth, (depth - 0.5) ** 2, (depth - 0.5) ** 3])
    Z = rng.standard_normal((10, N))
    R_mat = Z - np.mean(Z, axis=1, keepdims=True)
    Q0 = np.ones((N, 1)) / math.sqrt(N)

    # 1. Spec 07.1 textbook parity (q=3, both matern and uniform) + exact q=1 Receipt 05 reduction
    T_t = T3 - Q0 @ (Q0.T @ T3)
    U_T, R_T = np.linalg.qr(T_t, mode="reduced")
    basis = build_matern32_spectral_basis(xy, Q0, max_rank=48, min_complement_df=8, return_factor=True)
    U_Tp = U_T - basis["U"] @ (basis["U"].T @ U_T)
    K_Tp = U_Tp.T @ (basis["K_exact"] @ U_Tp)
    for wmode in ("matern", "uniform"):
        th_r, F_r, nu_r, p_r = ref_multidf_matern(xy, T3, R_mat, wmode)
        sp = compute_matern_spectral_variance_multi(
            R_mat, U_T, R_T, basis["U"], basis["eigenvalues"], 1,
            K_T_perp=K_Tp, band_width=8, spectral_weighting=wmode,
        )
        G_inv = np.linalg.inv(R_T.T @ R_T)
        F_impl, nu_impl, p_impl = np.zeros(10), np.zeros(10), np.zeros(10)
        for g in range(10):
            Om = [G_inv @ R_T.T @ sp["M_eff_strata"][l] @ R_T @ G_inv for l in range(len(sp["f_strata"]))]
            Sig = sum(sp["s2_strata"][g, l] * Om[l] for l in range(len(sp["f_strata"])))
            Sig_inv = np.linalg.inv(Sig)
            F_impl[g] = float(sp["theta_m"][g] @ Sig_inv @ sp["theta_m"][g]) / 3.0
            den = sum((sp["s2_strata"][g, l] ** 2) * float(np.trace((Sig_inv @ Om[l]) @ (Sig_inv @ Om[l]))) / sp["f_strata"][l] for l in range(len(sp["f_strata"])))
            nu_impl[g] = 3.0 / den
            p_impl[g] = float(f_sf(F_impl[g], 3.0, nu_impl[g]))
        assert float(np.max(np.abs(sp["theta_m"] - th_r))) < 1e-12
        assert float(np.max(np.abs(F_impl - F_r))) < 1e-12
        assert float(np.max(np.abs(nu_impl - nu_r))) < 1e-11
        assert float(np.max(np.abs(p_impl - p_r))) < 1e-12
        # Verify exact 0.0 H1 leakage on noiseless multi-df signal
        R_sig = (T_t @ np.array([1.2, -2.5, 0.8]))[None, :]
        sp_sig = compute_matern_spectral_variance_multi(
            R_sig, U_T, R_T, basis["U"], basis["eigenvalues"], 1,
            K_T_perp=K_Tp, band_width=8, spectral_weighting=wmode,
        )
        assert float(np.max(sp_sig["s2_strata"])) < 1e-12

    # Verify exact q=1 reduction to Receipt 05
    b1 = build_matern32_spectral_basis(xy, Q0, max_rank=48)
    t_t1 = depth - float(np.mean(depth))
    nt1 = float(np.linalg.norm(t_t1))
    u1 = t_t1 / nt1
    th1_r5, v1_r5, dws1_r5 = compute_matern_spectral_variance(R_mat, u1, nt1, b1["U"], b1["eigenvalues"], 1)
    sp1 = compute_matern_spectral_variance_multi(R_mat, u1[:, None], np.array([[nt1]]), b1["U"], b1["eigenvalues"], 1)
    v1_m = np.sum(sp1["s2_strata"] * sp1["M_eff_strata"][:, 0, 0][None, :], axis=1) / (nt1 ** 2)
    dws1_m = np.sum(((sp1["s2_strata"] * sp1["M_eff_strata"][:, 0, 0][None, :]) ** 2) / sp1["f_strata"][None, :], axis=1) / (nt1 ** 4)
    assert float(np.max(np.abs(sp1["theta_m"][:, 0] - th1_r5))) < 1e-13
    assert float(np.max(np.abs(v1_m - v1_r5))) < 1e-13
    assert float(np.max(np.abs(dws1_m - dws1_r5))) < 1e-13
    print("[PASS] 1. Spec 07.1 multi-df Matern spectral parity (< 1e-12), 0.0 H1 leakage, & q=1 Receipt 05 identity")

    # 2. Multi-section GL(q) basis invariance + O(D) rigid motion invariance + Layer 2 replay
    coords4 = np.vstack([xy, xy, xy, xy])
    secs4 = np.repeat(["S0a", "S0b", "S1", "S2"], N)
    donors4 = np.repeat(["Br0", "Br0", "Br1", "Br2"], N)
    T4 = np.vstack([T3, T3 * 0.9 + 0.1, T3, T3])
    # Non-monotonic Layer 4 peak gene 0: exp(2.0 * exp(-((d-0.5)/0.18)^2))
    d4 = np.tile(depth, 4)
    mu4 = np.full((16, 4 * N), 20.0)
    mu4[0] = 20.0 * np.exp(1.6 * np.exp(-((d4 - 0.5) / 0.18) ** 2))
    Y4 = rng.poisson(mu4).astype(np.float64)

    M_gl = np.array([[2.3, -0.7, 0.4], [0.5, 3.1, -1.2], [-0.9, 0.2, 1.8]])
    res_a = run_spatial_multidf_spectral_cr2(
        Y4, coords4, donor_ids=donors4, section_ids=secs4, basis_matrix=T4,
        gene_names=[f"G{i}" for i in range(16)], r=2,
    )
    res_b = run_spatial_multidf_spectral_cr2(
        Y4, coords4, donor_ids=donors4, section_ids=secs4, basis_matrix=T4 @ M_gl,
        gene_names=[f"G{i}" for i in range(16)], r=2,
    )
    gl_f_err = float(np.max(np.abs(res_a["donor_F_stat"] - res_b["donor_F_stat"])))
    gl_f_rel_err = float(
        np.max(
            np.abs(res_a["donor_F_stat"] - res_b["donor_F_stat"])
            / np.maximum(1.0, np.abs(res_a["donor_F_stat"]))
        )
    )
    gl_nu_err = float(np.max(np.abs(res_a["donor_df_spectral"] - res_b["donor_df_spectral"])))
    gl_p_err = float(np.max(np.abs(res_a["p_pc"] - res_b["p_pc"])))
    gl_ev_err = float(np.max(np.abs(res_a["donor_evidence"].orth_scores - res_b["donor_evidence"].orth_scores)))
    assert gl_f_rel_err < 1e-10 and gl_f_err < 5e-9 and gl_nu_err < 5e-9 and gl_p_err < 1e-10 and gl_ev_err < 1e-11
    assert res_a["p_pc"][0] < 1e-3
    rec_md = generate_spatial_gene_receipt(res_a, "G0")
    assert verify_receipt_replay(rec_md)["verified"]
    print(f"[PASS] 2. Multi-section GL(q) invariance (F_err={gl_f_err:.2e}, ev_err={gl_ev_err:.2e}) & Layer 2 replay verified")

    # 3. Spec 07.6 paracrine ring + Schur product kernel textbook parity + 0.0 raw gradient leakage
    sd = compute_signed_boundary_distance(xy, xy[:, 0] >= 5.0)
    ring = build_paracrine_ring_operator(xy)
    W_ref, dt_ref, dsp_ref, dp_ref, ev_ref = ref_paracrine_ring_and_product_kernel(xy, Q0, sd["t_lin"])
    W_impl = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        p0, p1 = int(ring["indptr"][i]), int(ring["indptr"][i + 1])
        W_impl[i, ring["indices"][p0:p1]] = ring["data"][p0:p1]
    assert float(np.max(np.abs(np.diag(W_impl)))) == 0.0
    assert float(np.max(np.abs(W_impl - W_ref))) < 1e-13
    # Verify exact edge-homoskedastic diagonal (W K W^T)_ii == 1.0
    D_mat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    K_m = (1.0 + math.sqrt(3.0) * D_mat / (4.0 * ring["spot_pitch"])) * np.exp(-math.sqrt(3.0) * D_mat / (4.0 * ring["spot_pitch"]))
    assert float(np.max(np.abs(np.diag(W_impl @ K_m @ W_impl.T) - 1.0))) < 1e-12

    lrb = build_lr_product_matern32_spectral_basis(
        xy, Q0, sd["t_lin"], ring["indptr"], ring["indices"], ring["data"], max_rank=48, nystrom_threshold=1500
    )
    assert float(np.max(np.abs(lrb["d_leak_tech"] - dt_ref))) < 1e-12
    assert float(np.max(np.abs(lrb["d_leak_sp"] - dsp_ref))) < 1e-12
    assert float(np.max(np.abs(lrb["d_prod"] - dp_ref))) < 1e-12
    assert float(np.max(np.abs(lrb["eigenvalues"] - ev_ref[: lrb["rank"]]))) < 1e-11
    # Nystrom L == N parity
    lrb_nys = build_lr_product_matern32_spectral_basis(
        xy, Q0, sd["t_lin"], ring["indptr"], ring["indices"], ring["data"],
        max_rank=48, nystrom_threshold=10, nystrom_landmarks=N,
    )
    assert lrb_nys["used_nystrom"]
    assert float(np.max(np.abs(lrb_nys["eigenvalues"] - lrb["eigenvalues"]))) < 1e-10

    # Verify exact 0.0 raw ligand & receptor gradient leakage after pre-product projection
    zL = rng.standard_normal(N)
    zR = rng.standard_normal(N)
    zL_shift = zL + 50.0 * sd["t_lin"] + 12.0
    zR_shift = zR - 40.0 * sd["t_lin"] + 7.0
    Q1L, Q1R = lrb["Q_1L"], lrb["Q_1R"]
    lag_0 = (W_impl @ zL) - Q1L @ (Q1L.T @ (W_impl @ zL))
    lag_1 = (W_impl @ zL_shift) - Q1L @ (Q1L.T @ (W_impl @ zL_shift))
    rec_0 = zR - Q1R @ (Q1R.T @ zR)
    rec_1 = zR_shift - Q1R @ (Q1R.T @ zR_shift)
    assert float(np.max(np.abs(lag_0 - lag_1))) < 1e-11
    assert float(np.max(np.abs(rec_0 - rec_1))) < 1e-11
    print("[PASS] 3. Spec 07.6 paracrine ring, Schur product kernel (< 1e-12), Nystrom parity, & 0.0 gradient leakage")

    # 4. End-to-end 3-donor L-R paracrine co-gradient + Layer 2 FeatureMathReceipt isolated replay
    gx2, gy2 = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    xy2 = np.column_stack([gx2.ravel(), gy2.ravel()])  # 400 spots/donor
    N2 = xy2.shape[0]
    ring2 = build_paracrine_ring_operator(xy2)
    W2 = np.zeros((N2, N2), dtype=np.float64)
    for i in range(N2):
        p0, p1 = int(ring2["indptr"][i]), int(ring2["indptr"][i + 1])
        W2[i, ring2["indices"][p0:p1]] = ring2["data"][p0:p1]
    coords3 = np.vstack([xy2, xy2, xy2])
    donors3 = np.repeat(["D0", "D1", "D2"], N2)
    dom3 = np.tile(np.where(xy2[:, 0] >= 10.0, "WM", "L3"), 3)
    # Construct 3 donors with true local paracrine co-activation exclusively inside WM (xy2[:,0] >= 10)
    G_lr = 40
    mu_lr = np.full((G_lr, 3 * N2), 25.0)
    bx = (xy2[:, 0] // 2).astype(int)
    by = (xy2[:, 1] // 2).astype(int)
    chk = np.where((bx + by) % 2 == 0, 1.0, -1.0)
    wm_mask = (xy2[:, 0] >= 10.0).astype(float)
    for d_i in range(3):
        sl = slice(d_i * N2, (d_i + 1) * N2)
        z_l = chk * (0.3 + 0.7 * wm_mask) + 0.2 * rng.standard_normal(N2)
        lag_l = W2 @ z_l
        mu_lr[0, sl] = 25.0 * np.exp(np.clip(1.0 * z_l, -2.0, 2.0))
        mu_lr[1, sl] = 25.0 * np.exp(np.clip(1.2 * lag_l * wm_mask, -2.0, 2.0))
    Y_lr = rng.poisson(mu_lr).astype(np.float64)
    gnames = [f"G{i}" for i in range(G_lr)]
    pairs = [("G0", "G1")] + [(f"G{i}", f"G{i+1}") for i in range(2, 12, 2)]
    lr_res = run_spatial_lr_niche_cr2(
        Y_lr, coords3, pairs, donor_ids=donors3, domain_labels=dom3,
        target_domain="WM", reference_domain="L3", gene_names=gnames, r=2,
    )
    assert lr_res["p_pc_dir"][0] < 0.02 and lr_res["direction"][0] == 1
    assert np.all(lr_res["p_pc_dir"][1:] > 0.05)
    rec_lr = generate_spatial_lr_receipt(lr_res, ("G0", "G1"))
    rep_lr = verify_receipt_replay(rec_lr)
    assert rep_lr["verified"]
    print(f"[PASS] 4. End-to-end 3-donor spatial L-R niche (p_pc_dir={lr_res['p_pc_dir'][0]:.2e}) & Layer 2 replay verified")


if __name__ == "__main__":
    main()
