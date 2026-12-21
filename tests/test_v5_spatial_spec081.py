"""Comprehensive unit, parity, invariance, and calibration tests for QuickMAFFS v5.0 Spec 08.1.

Covers every Spec 08.1 mathematical upgrade and `astra63` spatial audit fix (zero SciPy):
  1. Strict zero-SciPy subprocess execution across all v5.0 Spec 08.1 spatial APIs.
  2. Memory-bounded exact tiled Matern-3/2 matvec `_tiled_matern32_matvec` (< 1e-13 vs dense).
  3. S1: Exact full-kernel 1-df complement Rayleigh variance (16x16 grid, u_{R+1} counterexample
     calibrated <= 6% vs ~16% legacy; plus white-noise high-frequency Loewner guard).
  4. S2: Exact tiled full-kernel multi-df Nystrom complement & cross-covariance (40x40 grid,
     R=128, L=256 counterexample: 0.5995 / 0.5484 captured to < 1e-12, NOT ~1e-30!).
  5. S3: Multi-df post-degeneracy retained-rank guard + exact full-kernel fallback (q=3, R=8).
  6. S4: Dynamic narrow-band merging with 0.0 H1 leakage (U=[e1, e2], Lambda=diag(4,1), r=u_t ->
     < 1e-15 across 1-df, multi-df, and L-R, plus actual Matern grid at band_width=2).
  7. S5: Permutation-equivariant radial-shell landmarks (< 1e-12 projector diff on 40x40 grid).
  8. N1: Native CSR multi-contrast excludes non-converged GLM fits from CR2, EB, and omnibus.
  9. N2: Scale-invariant contrast row-space equilibration across `_check_design_cluster_replicated_multi`,
     native C++ `quickmaffs_csr_multicontrast_cr2_f64`, `_run_sparse_multicontrast_spatial_cr2`, and
     dense `run_multicontrast_cr2` under `diag(1, 1e-7) @ C` and `diag(1, 1e-10) @ C`.
 10. L1: Exact full-kernel Nystrom L-R spatial autocrine annihilation (< 1e-12 residual norm).
 11. L2 / CosMx Power Unlock: Exact tiled product-kernel contrast Rayleigh variance (< 1e-12 vs dense
     for heterophilic, homophilic, permuted order, and CSR fallback), exact `rho_perp_exact <
     rho_perp_spectral_edge`, and exchangeable dual-field Monte Carlo `lr_calibration="mc_field"`.
 12. Label-blind `background_covariate` optical background offset: drops `NegPrb` FPs to exact 0
     under 2.5x Tumor-vs-Stroma UMI shift + 1.3x area shift while preserving real markers.
"""
from __future__ import annotations

import ctypes as c
import math
import subprocess
import sys

import numpy as np
import pytest

from quickmaffs._special import f_sf, t_sf_two_sided
from quickmaffs.multicontrast import (
    _check_design_cluster_replicated_multi,
    run_multicontrast_cr2,
)
from quickmaffs.plugins import spatial as sp_mod
from quickmaffs.plugins.spatial import (
    _compute_lr_spectral_variance,
    _compute_matern_full_kernel_complement,
    _run_sparse_multicontrast_spatial_cr2,
    _sparse_csr_matmul,
    _sparse_csr_rmatmul_T,
    _tiled_lr_product_contrast_quadform,
    _tiled_matern32_matvec,
    build_lr_product_matern32_spectral_basis,
    build_matern32_spectral_basis,
    build_paracrine_ring_operator,
    compute_matern_spectral_variance,
    compute_matern_spectral_variance_multi,
    compute_signed_boundary_distance,
    run_spatial_gradient_cr2,
    run_spatial_lr_niche_cr2,
    run_spatial_multidf_spectral_cr2,
)


class _SimpleCSR:
    """Minimal zero-SciPy duck-typed CSR matrix."""

    format = "csr"
    dtype = np.dtype(np.float64)

    def __init__(self, dense: np.ndarray) -> None:
        arr = np.asarray(dense, dtype=np.float64)
        self.shape = arr.shape
        indptr = [0]
        indices = []
        data = []
        for row in arr:
            nz = np.flatnonzero((row != 0.0) | (~np.isfinite(row)))
            indices.append(nz.astype(np.int32))
            data.append(row[nz].astype(np.float64))
            indptr.append(indptr[-1] + int(nz.size))
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.concatenate(indices) if indices else np.empty(0, dtype=np.int32)
        self.data = np.concatenate(data) if data else np.empty(0, dtype=np.float64)

    def tocsr(self) -> "_SimpleCSR":
        return self

    def toarray(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=np.float64)
        for r in range(self.shape[0]):
            s, e = int(self.indptr[r]), int(self.indptr[r + 1])
            if e > s:
                out[r, self.indices[s:e]] = self.data[s:e]
        return out

    def __getitem__(self, key) -> "_SimpleCSR":
        return _SimpleCSR(self.toarray()[key])


def _dense_matern32(coords: np.ndarray, ell: float) -> np.ndarray:
    c = coords - np.mean(coords, axis=0, keepdims=True)
    c2 = np.sum(c * c, axis=1)
    d = np.sqrt(np.maximum(c2[:, None] + c2[None, :] - 2.0 * (c @ c.T), 0.0))
    sd = (math.sqrt(3.0) / ell) * d
    K = (1.0 + sd) * np.exp(-sd)
    np.fill_diagonal(K, 1.0)
    return K


# ===========================================================================
# 1. Strict Zero-SciPy Subprocess Verification
# ===========================================================================


def test_v5_spatial_spec081_strict_zero_scipy_subprocess():
    """All Spec 08.1 v5 spatial primitives & engines run cleanly with SciPy blocked."""
    code = r"""
import pathlib, sys, types
sys.modules["scipy"] = None
sys.modules["scipy.sparse"] = None
sys.modules["scipy.stats"] = None
sys.modules["scipy.special"] = None

import quickmaffs
plugins_dir = pathlib.Path(quickmaffs.__file__).resolve().parent / "plugins"
pkg = types.ModuleType("quickmaffs.plugins")
pkg.__path__ = [str(plugins_dir)]
sys.modules["quickmaffs.plugins"] = pkg

import numpy as np
from quickmaffs.plugins.spatial import (
    _tiled_matern32_matvec,
    build_lr_product_matern32_spectral_basis,
    build_paracrine_ring_operator,
    run_spatial_gradient_cr2,
    run_spatial_lr_niche_cr2,
    run_spatial_multidf_spectral_cr2,
)

rng = np.random.default_rng(5081)
gx, gy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
xy = np.column_stack([gx.ravel(), gy.ravel()])  # 100 spots/donor
coords = np.vstack([xy, xy, xy])
donors = np.repeat(["D0", "D1", "D2"], 100)
dom = np.tile(np.where(xy[:, 0] >= 5.0, "Tumor", "Stroma"), 3)
area = np.where(dom == "Tumor", 1.3, 1.0)
sf = np.where(dom == "Tumor", 2.5, 1.0)
Y = rng.poisson(10.0 * sf[None, :], size=(19, 300)).astype(np.float64)
Y = np.vstack([rng.poisson(0.8 * area)[None, :], Y])
gnames = ["NegPrb0"] + [f"G{i}" for i in range(1, 20)]

kv = _tiled_matern32_matvec(xy, 4.0, rng.standard_normal((100, 4)), tile_size=32)
assert kv.shape == (100, 4) and np.all(np.isfinite(kv))

r1 = run_spatial_gradient_cr2(
    Y, coords, donor_ids=donors, domain_labels=dom, target_domain="Tumor",
    reference_domain="Stroma", background_covariate=area, gene_names=gnames, r=2,
)
assert r1["p_pc_dir"].shape == (20,)

r3 = run_spatial_multidf_spectral_cr2(
    Y, coords, donor_ids=donors, domain_labels=dom, target_domain="Tumor",
    reference_domain="Stroma", spline_df=3, background_covariate=area, gene_names=gnames, r=2,
)
assert r3["p_pc"].shape == (20,)

rlr = run_spatial_lr_niche_cr2(
    Y, coords, [("G1", "G2"), ("G3", "G4")], donor_ids=donors, domain_labels=dom,
    target_domain="Tumor", reference_domain="Stroma", background_covariate=area,
    gene_names=gnames, r=2, lr_calibration="mc_field", mc_draws=49, mc_seed=7,
)
assert rlr["lr_calibration"] == "mc_field" and rlr["mc_draws"] == 49
assert all(d["mc_field_used"] is True for d in rlr["block_diagnostics"].values())
assert np.all(np.isfinite(rlr["p_pc_dir"]))

import warnings
with warnings.catch_warnings(record=True) as w_fb:
    warnings.simplefilter("always")
    rlr_fb = run_spatial_lr_niche_cr2(
        Y, coords, [("G1", "G2"), ("G3", "G4")], donor_ids=donors, domain_labels=dom,
        target_domain="Tumor", reference_domain="Stroma", background_covariate=area,
        gene_names=gnames, r=2, lr_calibration="mc_field", mc_draws=49, mc_seed=7,
        mc_exact_max_n=50,
    )
assert len(w_fb) == 3
assert all(
    (d["mc_field_used"] is False and d["mc_field_fallback_reason"] == "N_exceeds_exact_cholesky_limit")
    for d in rlr_fb["block_diagnostics"].values()
)
print("V5_SPEC081_ZERO_SCIPY_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "V5_SPEC081_ZERO_SCIPY_OK" in proc.stdout


# ===========================================================================
# 2. Memory-Bounded Exact Tiled Matérn-3/2 Action
# ===========================================================================


def test_tiled_matern32_matvec_exact_parity_2d_3d_shifted():
    rng = np.random.default_rng(8101)
    for D in (2, 3):
        N = 320
        coords = rng.uniform(0.0, 20.0, size=(N, D)) + np.full((1, D), 1e7)
        V = rng.standard_normal((N, 7))
        v1 = V[:, 0]
        K_dense = _dense_matern32(coords, 3.7)
        KV_ref = K_dense @ V
        KV_tiled = _tiled_matern32_matvec(coords, 3.7, V, tile_size=64)
        kv1_tiled = _tiled_matern32_matvec(coords, 3.7, v1, tile_size=64)
        assert float(np.max(np.abs(KV_tiled - KV_ref))) < 1e-12
        assert float(np.max(np.abs(kv1_tiled - KV_ref[:, 0]))) < 1e-12

    # Cancellation-free distance under extreme coordinate span ([[0,0],[1,0],[1e9,0]])
    xy_ext = np.array([[0.0, 0.0], [1.0, 0.0], [1e9, 0.0]], dtype=np.float64)
    K_ext = _tiled_matern32_matvec(xy_ext, 1.0, np.eye(3), tile_size=32)
    k1_ref = (1.0 + math.sqrt(3.0)) * math.exp(-math.sqrt(3.0))
    assert abs(float(K_ext[0, 1]) - k1_ref) < 1e-14


# ===========================================================================
# 3. S1: Exact Full-Kernel 1-df Complement Rayleigh Variance
# ===========================================================================


def test_s1_scalar_complement_rayleigh_calibration_and_white_noise():
    """Reproduce astra63 S1 (16x16 grid, R=128, u_{R+1}): 16.26% -> <= 6%, plus white-noise guard."""
    gx, gy = np.meshgrid(np.arange(16, dtype=float), np.arange(16, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 256 spots
    N = xy.shape[0]
    Q0 = np.ones((N, 1), dtype=np.float64) / math.sqrt(N)
    basis = build_matern32_spectral_basis(xy, Q0, max_rank=128, nystrom_threshold=1500, return_factor=True)
    R = basis["rank"]
    U = basis["U"]
    lam = basis["eigenvalues"]
    K = basis["K_exact"]
    Kt = (np.eye(N) - Q0 @ Q0.T) @ K @ (np.eye(N) - Q0 @ Q0.T)
    Kt = 0.5 * (Kt + Kt.T)
    ev, V = np.linalg.eigh(Kt)
    order = np.argsort(ev)[::-1]
    V = V[:, order]

    # First omitted eigenvector u_{R+1}
    u_edge = V[:, R]
    u_edge = u_edge - Q0 @ (Q0.T @ u_edge)
    u_edge /= float(np.linalg.norm(u_edge))

    comp = _compute_matern_full_kernel_complement(
        xy, basis["length_scale"], Q0, U, lam, u_edge[:, None], used_nystrom=False, K_exact=K
    )

    rng = np.random.default_rng(7)
    L_chol = np.linalg.cholesky(K + 1e-10 * np.eye(N))
    Z = rng.standard_normal((10000, N)) @ L_chol.T
    Rm = Z - (Z @ Q0) @ Q0.T

    # Legacy isotropic complement (without C_perp / tr_perp): severely anti-conservative (~16%)
    th_old, v_old, dws_old = compute_matern_spectral_variance(Rm, u_edge, 1.0, U, lam, 1)
    nu_old = (v_old * v_old) / np.maximum(dws_old, 1e-30)
    p_old = t_sf_two_sided(np.abs(th_old / np.sqrt(np.maximum(v_old, 1e-30))), nu_old)
    fpr_old = float(np.mean(p_old <= 0.05))
    assert fpr_old > 0.14, f"Expected legacy S1 inflation > 14%, got {fpr_old:.4f}"

    # Spec 08.1 exact full-kernel complement Rayleigh variance: calibrated (<= 6%)
    th_new, v_new, dws_new = compute_matern_spectral_variance(
        Rm,
        u_edge,
        1.0,
        U,
        lam,
        1,
        C_perp=float(comp["C_perp"][0, 0]),
        tr_perp=float(comp["tr_perp"]),
        C_tot=float(comp["C_tot"][0, 0]),
        tr_K_tilde=float(comp["tr_K_tilde"]),
    )
    nu_new = (v_new * v_new) / np.maximum(dws_new, 1e-30)
    p_new = t_sf_two_sided(np.abs(th_new / np.sqrt(np.maximum(v_new, 1e-30))), nu_new)
    fpr_new = float(np.mean(p_new <= 0.05))
    assert fpr_new <= 0.06, f"Spec 08.1 S1 FPR should be <= 6%, got {fpr_new:.4f}"

    # White-noise (ell=0) highest-frequency omitted mode u_{N-1}: Loewner max with a_perp2 keeps FPR <= 6%
    u_hi = V[:, N - 2]
    u_hi = u_hi - Q0 @ (Q0.T @ u_hi)
    u_hi /= float(np.linalg.norm(u_hi))
    comp_hi = _compute_matern_full_kernel_complement(
        xy, basis["length_scale"], Q0, U, lam, u_hi[:, None], used_nystrom=False, K_exact=K
    )
    Z_wn = rng.standard_normal((5000, N))
    Rm_wn = Z_wn - (Z_wn @ Q0) @ Q0.T
    th_w, v_w, dws_w = compute_matern_spectral_variance(
        Rm_wn,
        u_hi,
        1.0,
        U,
        lam,
        1,
        C_perp=float(comp_hi["C_perp"][0, 0]),
        tr_perp=float(comp_hi["tr_perp"]),
    )
    nu_w = (v_w * v_w) / np.maximum(dws_w, 1e-30)
    p_w = t_sf_two_sided(np.abs(th_w / np.sqrt(np.maximum(v_w, 1e-30))), nu_w)
    assert float(np.mean(p_w <= 0.05)) <= 0.06

    # Adversarial clustered geometry (10 clusters of 3, R=8, u_{R+1}): post-removal trace + f_satt_perp
    pts_cl = np.array([[10.0 * j + h, 0.0] for j in range(10) for h in (0.0, 0.01, 0.03)], dtype=np.float64)
    N_cl = pts_cl.shape[0]
    Q0_cl = np.ones((N_cl, 1), dtype=np.float64) / math.sqrt(N_cl)
    b_cl = build_matern32_spectral_basis(
        pts_cl, Q0_cl, max_rank=8, length_scale_mult=3.0, spot_pitch=1.0, nystrom_threshold=100, return_factor=True
    )
    K_cl = b_cl["K_exact"]
    Kt_cl = (np.eye(N_cl) - Q0_cl @ Q0_cl.T) @ K_cl @ (np.eye(N_cl) - Q0_cl @ Q0_cl.T)
    _, V_cl = np.linalg.eigh(0.5 * (Kt_cl + Kt_cl.T))
    u_cl = V_cl[:, ::-1][:, b_cl["rank"]]
    comp_cl = _compute_matern_full_kernel_complement(
        pts_cl, b_cl["length_scale"], Q0_cl, b_cl["U"], b_cl["eigenvalues"], u_cl,
        used_nystrom=False, K_exact=K_cl,
    )
    L_cl = np.linalg.cholesky(K_cl + 1e-12 * np.eye(N_cl))
    R_cl = (L_cl @ np.random.default_rng(0).standard_normal((N_cl, 4000))).T
    R_cl -= (R_cl @ Q0_cl) @ Q0_cl.T
    th_c, v_c, dw_c = compute_matern_spectral_variance(
        R_cl, u_cl, 1.0, b_cl["U"], b_cl["eigenvalues"], 1,
        C_perp=float(comp_cl["C_perp"][0, 0]), tr_perp=float(comp_cl["tr_perp"]),
        C_tot=float(comp_cl["C_tot"][0, 0]), tr_K_tilde=float(comp_cl["tr_K_tilde"]),
        f_satt_res=float(comp_cl["f_satt_res"]), f_satt_perp=float(comp_cl["f_satt_perp"]),
    )
    nu_c = np.maximum((v_c * v_c) / np.maximum(dw_c, 1e-30), 1.0)
    p_c = t_sf_two_sided(np.abs(th_c / np.sqrt(np.maximum(v_c, 1e-30))), nu_c)
    assert abs(float(np.mean(v_c)) - float(u_cl @ K_cl @ u_cl)) / float(u_cl @ K_cl @ u_cl) < 0.06
    assert float(np.mean(p_c <= 0.05)) <= 0.065

    # Unconditional Loewner upper envelope check (E >= M and E >= R for ill-conditioned PSD pair)
    M_ill = np.diag([1.0, 5e-13])
    R_ill = np.array([[1.0, 5e-7], [5e-7, 5e-13]])
    E_ill = sp_mod._loewner_max_psd(M_ill, R_ill)
    assert float(np.min(np.linalg.eigvalsh(E_ill - M_ill))) >= -1e-15
    assert float(np.min(np.linalg.eigvalsh(E_ill - R_ill))) >= -1e-15


# ===========================================================================
# 4. S2: Exact Full-Kernel Multi-df Nyström Complement & Cross-Covariance
# ===========================================================================


def test_s2_nystrom_multidf_full_kernel_complement_and_cross_cov():
    """Reproduce astra63 S2 (40x40 grid, R=128, L=256): capture exact full-kernel Rayleigh variance."""
    gx, gy = np.meshgrid(np.arange(40, dtype=float), np.arange(40, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 1600 spots
    N = xy.shape[0]
    Q0 = np.ones((N, 1), dtype=np.float64) / math.sqrt(N)
    basis = build_matern32_spectral_basis(
        xy, Q0, max_rank=128, nystrom_threshold=1500, nystrom_landmarks=256, return_factor=True
    )
    assert basis["used_nystrom"] is True
    U = basis["U"]
    lam = basis["eigenvalues"]
    F = basis["nystrom_factor"]
    K = _dense_matern32(xy, basis["length_scale"])

    # Leading 2 residual directions orthogonal to [Q0, F]
    E = K - F @ F.T
    Q_QF, _ = np.linalg.qr(np.column_stack([Q0, F]), mode="reduced")
    Ep = E - Q_QF @ (Q_QF.T @ E)
    Ep = Ep - (Ep @ Q_QF) @ Q_QF.T
    Ep = 0.5 * (Ep + Ep.T)
    _, vecE = np.linalg.eigh(Ep)
    U_T = vecE[:, -2:][:, ::-1]
    U_T = U_T - Q0 @ (Q0.T @ U_T)
    U_T, _ = np.linalg.qr(U_T, mode="reduced")

    # Tiled full-kernel complement must match dense K to < 1e-12 (NOT Nystrom ~1e-30!)
    comp = _compute_matern_full_kernel_complement(
        xy, basis["length_scale"], Q0, U, lam, U_T, used_nystrom=True, K_exact=None
    )
    A = U.T @ U_T
    U_Tp = U_T - U @ A
    C_perp_dense = U_Tp.T @ K @ U_Tp
    assert float(np.max(np.abs(comp["C_perp"] - C_perp_dense))) < 1e-12
    assert float(comp["C_perp"][0, 0]) > 0.50 and float(comp["C_perp"][1, 1]) > 0.45
    assert float(np.max(np.abs((U_Tp.T @ F) @ (F.T @ U_Tp)))) < 1e-25  # confirm old Nystrom was ~0

    # Verify calibrated F-test FPR on Matern null draws using compute_matern_spectral_variance_multi
    rng = np.random.default_rng(42)
    L_chol = np.linalg.cholesky(K + 1e-10 * np.eye(N))
    Z = rng.standard_normal((1500, N)) @ L_chol.T
    Rm = Z - (Z @ Q0) @ Q0.T
    sp = compute_matern_spectral_variance_multi(
        Rm,
        U_T,
        np.eye(2),
        U,
        lam,
        1,
        K_T_perp=comp["C_perp"],
        tr_perp=comp["tr_perp"],
        C_tot=comp["C_tot"],
        tr_K_tilde=comp["tr_K_tilde"],
        Delta_nys_plus=comp["Delta_nys_plus"],
    )
    Sig = np.einsum("gl,lij->gij", sp["s2_strata"], sp["M_eff_strata"])
    # Expected covariance matches full-kernel C_tot accurately
    assert np.allclose(np.mean(Sig, axis=0), C_perp_dense, rtol=0.06, atol=0.03)
    p_vals = np.empty(len(Rm), dtype=np.float64)
    for g in range(len(Rm)):
        S_inv = np.linalg.inv(Sig[g])
        fv = float(sp["theta_m"][g] @ S_inv @ sp["theta_m"][g]) / 2.0
        den = sum(
            (sp["s2_strata"][g, l] ** 2)
            * float(np.trace((S_inv @ sp["M_eff_strata"][l]) @ (S_inv @ sp["M_eff_strata"][l])))
            / sp["f_strata"][l]
            for l in range(len(sp["f_strata"]))
        )
        p_vals[g] = float(f_sf(fv, 2.0, 2.0 / den))
    assert float(np.mean(p_vals <= 0.05)) <= 0.065

    # Also test mixed contrast spanning BOTH U and complement (non-zero Nystrom cross-covariance)
    U_mix = np.column_stack([
        (U[:, 0] + U_T[:, 0]) / math.sqrt(2.0),
        (U[:, 1] + U_T[:, 1]) / math.sqrt(2.0),
    ])
    U_mix = U_mix - Q0 @ (Q0.T @ U_mix)
    U_mix, _ = np.linalg.qr(U_mix, mode="reduced")
    comp_mix = _compute_matern_full_kernel_complement(
        xy, basis["length_scale"], Q0, U, lam, U_mix, used_nystrom=True, K_exact=None
    )
    # Loewner non-underestimation check: A^T Lambda A + Delta_nys_plus + C_perp >= C_tot!
    A_mix = U.T @ U_mix
    M_ret = (A_mix.T * lam[None, :]) @ A_mix
    gap = (M_ret + comp_mix["Delta_nys_plus"] + comp_mix["C_perp"]) - comp_mix["C_tot"]
    assert float(np.min(np.linalg.eigvalsh(0.5 * (gap + gap.T)))) >= -1e-12


# ===========================================================================
# 5. S3: Multi-df Post-Degeneracy Retained-Rank Guard & Full-Kernel Fallback
# ===========================================================================


def test_s3_multidf_retained_rank_guard_and_full_kernel_fallback():
    """For q=3, R=8 (< 2q+5 = 11), never silently drop Matern correction."""
    gx, gy = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 144 spots
    N = xy.shape[0]
    Q0 = np.ones((N, 1), dtype=np.float64) / math.sqrt(N)
    depth = xy[:, 0] / 11.0
    T3 = np.column_stack([depth, (depth - 0.5) ** 2, (depth - 0.5) ** 3])
    T_t = T3 - Q0 @ (Q0.T @ T3)
    U_T, R_T = np.linalg.qr(T_t, mode="reduced")

    b_low = build_matern32_spectral_basis(xy, Q0, max_rank=8, min_complement_df=8, return_factor=True)
    assert b_low["rank"] <= 8
    comp = _compute_matern_full_kernel_complement(
        xy, b_low["length_scale"], Q0, b_low["U"], b_low["eigenvalues"], U_T,
        used_nystrom=False, K_exact=b_low["K_exact"],
    )

    # 1. Without C_tot / tr_K_tilde: explicitly flagged as neutralized (never silently unwhitened!)
    out_no_k = compute_matern_spectral_variance_multi(
        U_T.T, U_T, R_T, b_low["U"], b_low["eigenvalues"], 1
    )
    assert out_no_k["sufficient_retained_rank"] is False
    assert out_no_k["matern_correction_applied"] is False
    assert out_no_k["block_neutralized"] is True
    assert float(np.max(out_no_k["s2_strata"])) < 1e-15  # exact 0.0 H1 leakage preserved (float64 roundoff)

    # 2. With C_tot / tr_K_tilde: exact full-kernel fallback calibrates Matern GRF!
    rng = np.random.default_rng(8103)
    K = b_low["K_exact"]
    L_chol = np.linalg.cholesky(K + 1e-10 * np.eye(N))
    Z = rng.standard_normal((1500, N)) @ L_chol.T
    Rm = Z - (Z @ Q0) @ Q0.T
    out_fb = compute_matern_spectral_variance_multi(
        Rm, U_T, R_T, b_low["U"], b_low["eigenvalues"], 1,
        K_T_perp=comp["C_perp"], tr_perp=comp["tr_perp"],
        C_tot=comp["C_tot"], tr_K_tilde=comp["tr_K_tilde"],
    )
    assert out_fb["used_full_kernel_fallback"] is True
    assert out_fb["matern_correction_applied"] is True
    assert out_fb["block_neutralized"] is False
    # Check expected covariance matches exact C_tot (vs unwhitened I_3 which is off by >10x!)
    Sig_fb = np.einsum("gl,lij->gij", out_fb["s2_strata"], out_fb["M_eff_strata"])
    assert np.allclose(np.mean(Sig_fb, axis=0), comp["C_tot"], rtol=0.08, atol=0.1)

    # 3. Spec 08.1 line 42: q=2 requires R_eff >= 2*q + 6 = 10, and anisotropic S3 fallback neutralizes low f_satt_res
    pts_an = np.array([[10.0 * j + 0.003 * k, 0.0] for j in range(4) for k in range(8)], dtype=np.float64)
    Q0_an = np.ones((32, 1), dtype=np.float64) / math.sqrt(32.0)
    b_an = build_matern32_spectral_basis(
        pts_an, Q0_an, max_rank=2, length_scale_mult=3.0, spot_pitch=1.0, nystrom_threshold=100, return_factor=True
    )
    K_an = b_an["K_exact"]
    Kt_an = (np.eye(32) - Q0_an @ Q0_an.T) @ K_an @ (np.eye(32) - Q0_an @ Q0_an.T)
    _, V_an = np.linalg.eigh(0.5 * (Kt_an + Kt_an.T))
    UT_an = V_an[:, ::-1][:, :2]
    comp_an = _compute_matern_full_kernel_complement(
        pts_an, b_an["length_scale"], Q0_an, b_an["U"], b_an["eigenvalues"], UT_an,
        used_nystrom=False, K_exact=K_an,
    )
    out_an = compute_matern_spectral_variance_multi(
        np.zeros((2, 32)), UT_an, np.eye(2), b_an["U"], b_an["eigenvalues"], 1,
        K_T_perp=comp_an["C_perp"], tr_perp=comp_an["tr_perp"],
        C_tot=comp_an["C_tot"], tr_K_tilde=comp_an["tr_K_tilde"], f_satt_res=comp_an["f_satt_res"],
    )
    assert abs(comp_an["f_satt_res"] - 1.00013) < 0.01 and out_an["block_neutralized"] is True


# ===========================================================================
# 6. S4: Dynamic Narrow-Band Merging - Exact 0.0 H1 Signal Leakage
# ===========================================================================


def test_s4_narrow_band_merging_zero_h1_leakage():
    """Reproduce astra63 S4: U=[e1, e2], Lambda=diag(4,1), r=u_t gives < 1e-15 (NOT 0.5625!)."""
    N = 12
    U2 = np.zeros((N, 2), dtype=np.float64)
    U2[0, 0] = 1.0
    U2[1, 1] = 1.0
    lam2 = np.array([4.0, 1.0], dtype=np.float64)
    u_t = (U2[:, 0] + U2[:, 1]) / math.sqrt(2.0)
    r_sig = u_t[None, :]  # pure H1 signal

    # 1. Scalar 1-df Matern spectral variance
    th1, v1, dws1 = compute_matern_spectral_variance(r_sig, u_t, 1.0, U2, lam2, 1, band_width=2)
    assert abs(float(th1[0]) - 1.0) < 1e-14
    assert float(v1[0]) < 1e-15, f"S4 1-df H1 leakage: {v1[0]}"
    assert float(dws1[0]) < 1e-28

    # 2. Multi-df spectral variance at q=1
    sp_m = compute_matern_spectral_variance_multi(
        r_sig, u_t[:, None], np.array([[1.0]]), U2, lam2, 1, band_width=2
    )
    assert float(np.max(sp_m["s2_strata"])) < 1e-15

    # 3. L-R product spectral variance
    th_lr, v_lr, dws_lr = _compute_lr_spectral_variance(
        r_sig, u_t, 1.0, U2, lam2, 1, mean_degree=6.0, rho_perp=1.0, band_width=2
    )
    assert abs(float(th_lr[0]) - 1.0) < 1e-14
    assert float(v_lr[0]) < 1e-15, f"S4 L-R H1 leakage: {v_lr[0]}"
    assert float(dws_lr[0]) < 1e-28

    # 4. Real Matern grid with spectral_band_width=2 (merges 2-mode bands into 4-mode bands!)
    gx, gy = np.meshgrid(np.arange(10, dtype=float), np.arange(10, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    Q0 = np.ones((100, 1), dtype=np.float64) / 10.0
    sd = compute_signed_boundary_distance(xy, xy[:, 0] >= 5.0)
    t_t = sd["t_lin"] - Q0 @ (Q0.T @ sd["t_lin"])
    nt = float(np.linalg.norm(t_t))
    ug = t_t / nt
    basis = build_matern32_spectral_basis(xy, Q0, max_rank=32)
    _, vg, _ = compute_matern_spectral_variance(
        (3.0 * ug)[None, :], ug, nt, basis["U"], basis["eigenvalues"], 1, band_width=2
    )
    assert float(vg[0]) < 1e-15, f"S4 real-grid band_width=2 H1 leakage: {vg[0]}"

    # 5. Spec 08.1 line 41: min_df=4 merges two 4-mode bands [(0,4),(4,8)] (each with 2 residual df) into [(0,8)]
    mb = sp_mod._merge_narrow_spectral_bands(
        [(0, 4), (4, 8)], np.ones((8, 1)), np.arange(8, 0, -1, dtype=np.float64), True
    )
    assert len(mb) == 1 and mb[0][0] == 0 and mb[0][1] == 8


# ===========================================================================
# 7. S5: Strictly S_N Permutation-Equivariant Nyström Landmarks
# ===========================================================================


def test_s5_permutation_equivariant_nystrom_landmarks():
    """Reproduce astra63 S5 (40x40 grid): projector diff drops from 0.2512 to < 1e-12."""
    gx, gy = np.meshgrid(np.arange(40, dtype=float), np.arange(40, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 1600 spots
    N = xy.shape[0]
    Q0 = np.ones((N, 1), dtype=np.float64) / math.sqrt(N)

    b0 = build_matern32_spectral_basis(xy, Q0, max_rank=128, nystrom_threshold=1500, nystrom_landmarks=256)
    assert b0["used_nystrom"] is True
    U0 = b0["U"]
    P0 = U0 @ U0.T

    for seed in (1, 2):
        perm = np.random.default_rng(seed).permutation(N)
        inv_perm = np.argsort(perm)
        b1 = build_matern32_spectral_basis(
            xy[perm], Q0[perm], max_rank=128, nystrom_threshold=1500, nystrom_landmarks=256
        )
        assert b1["rank"] == b0["rank"]
        U1_back = b1["U"][inv_perm]
        P1 = U1_back @ U1_back.T
        diff = float(np.linalg.norm(P0 - P1, "fro")) / math.sqrt(b0["rank"])
        assert diff < 1e-12, f"S5 projector diff={diff:.3e} on seed={seed}"

    # Also verify S5 on L-R product Nystrom basis (20x20 grid forced through Nystrom)
    gx2, gy2 = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    xy2 = np.column_stack([gx2.ravel(), gy2.ravel()])
    N2 = xy2.shape[0]
    Q0_2 = np.ones((N2, 1), dtype=np.float64) / math.sqrt(N2)
    t2 = xy2[:, 0] - np.mean(xy2[:, 0])
    ring0 = build_paracrine_ring_operator(xy2)
    lrb0 = build_lr_product_matern32_spectral_basis(
        xy2, Q0_2, t2, ring0["indptr"], ring0["indices"], ring0["data"],
        max_rank=48, nystrom_threshold=10, nystrom_landmarks=96,
    )
    perm2 = np.random.default_rng(1).permutation(N2)
    inv_p2 = np.argsort(perm2)
    ring1 = build_paracrine_ring_operator(xy2[perm2])
    lrb1 = build_lr_product_matern32_spectral_basis(
        xy2[perm2], Q0_2[perm2], t2[perm2], ring1["indptr"], ring1["indices"], ring1["data"],
        max_rank=48, nystrom_threshold=10, nystrom_landmarks=96,
    )
    assert lrb0["rank"] == lrb1["rank"]
    U0_lr = lrb0["U"]
    U1_lr = lrb1["U"][inv_p2]

    # Boundary-clamped full degeneracy (K == I): never arbitrarily slice tied eigenspace (rank -> 0)
    xy_id = np.indices((6, 6)).reshape(2, -1).T.astype(np.float64)
    Q0_id = np.ones((36, 1), dtype=np.float64) / 6.0
    perm_id = np.random.default_rng(5).permutation(36)
    for nys_t in (100, 1):
        bi0 = build_matern32_spectral_basis(
            xy_id, Q0_id, spot_pitch=1.0, length_scale_mult=0.001, max_rank=8, nystrom_threshold=nys_t, nystrom_landmarks=36
        )
        bi1 = build_matern32_spectral_basis(
            xy_id[perm_id], Q0_id, spot_pitch=1.0, length_scale_mult=0.001, max_rank=8, nystrom_threshold=nys_t, nystrom_landmarks=36
        )
        assert bi0["rank"] == bi1["rank"] == 0
    diff_lr = float(np.linalg.norm(U0_lr @ U0_lr.T - U1_lr @ U1_lr.T, "fro")) / math.sqrt(lrb0["rank"])
    assert diff_lr < 1e-12, f"S5 L-R projector diff={diff_lr:.3e}"


# ===========================================================================
# 8. N1 & N2: Native CSR Multi-Contrast Convergence & Scale-Invariance
# ===========================================================================


def test_n1_native_csr_multicontrast_excludes_nonconverged_fits():
    """Reproduce astra63 N1: 0 non-converged GLM fits enter CR2, EB, or omnibus inference."""
    rng = np.random.default_rng(0)
    G, N, P = 500, 120, 12
    clusters = np.repeat(np.arange(P, dtype=np.int32), N // P)
    x1 = rng.standard_normal(N)
    x2 = rng.standard_normal(N)
    X = np.column_stack([np.ones(N), x1, x2])
    C = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Sparse low-mean Poisson counts that induce non-convergent IRLS rows at max_iter=25
    lam = rng.uniform(0.05, 4.0, size=(G, 1))
    Y = rng.poisson(lam, size=(G, N)).astype(np.float64)
    # Add an explicit extreme separation row to guarantee non-convergence
    Y[0, :] = 0.0
    Y[0, np.argsort(x1)[-3:]] = 500.0
    Y_csr = _SimpleCSR(Y)

    # Check both native C++ and Python fallback paths
    res_nat = _run_sparse_multicontrast_spatial_cr2(Y_csr, X, C, clusters=clusters, eb_mode="matrix_eb")
    conv = res_nat["converged"]
    assert np.any(~conv), "Test setup should produce at least one non-converged GLM row"
    assert not np.any(res_nat["testable"][~conv]), "Non-converged fits entered testable set!"
    assert np.all(res_nat["F_stat"][~conv] == 0.0)
    assert np.all(res_nat["p_omnibus"][~conv] == 1.0)

    orig_mc = sp_mod._SPARSE_MC_FN
    sp_mod._SPARSE_MC_FN = None
    sp_mod._SPARSE_MC_CHECKED = True
    try:
        res_py = _run_sparse_multicontrast_spatial_cr2(Y_csr, X, C, clusters=clusters, eb_mode="matrix_eb")
    finally:
        sp_mod._SPARSE_MC_FN = orig_mc

    assert np.array_equal(res_nat["testable"], res_py["testable"])
    assert not np.any(res_py["testable"][~res_py["converged"]])
    fin = res_nat["testable"]
    if np.any(fin):
        assert float(np.max(np.abs(res_nat["F_stat"][fin] - res_py["F_stat"][fin]))) < 1e-11
        assert float(np.max(np.abs(res_nat["p_omnibus"][fin] - res_py["p_omnibus"][fin]))) < 1e-12


def test_n2_scale_invariant_contrast_replication_and_inference():
    """Reproduce astra63 N2: replacing C with diag(1, 1e-7) @ C preserves exact testable/F/p."""
    rng = np.random.default_rng(11)
    G, N, P = 64, 120, 12
    clusters = np.repeat(np.arange(P, dtype=np.int32), N // P)
    x1 = rng.standard_normal(N)
    x2 = rng.standard_normal(N)
    X = np.column_stack([np.ones(N), x1, x2])
    C0 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_sc = np.diag([1.0, 1e-7])
    C_scaled = D_sc @ C0
    C_extreme = np.diag([1.0, 1e-10]) @ C0

    # 1. _check_design_cluster_replicated_multi
    assert _check_design_cluster_replicated_multi(X, C0, clusters) is True
    assert _check_design_cluster_replicated_multi(X, C_scaled, clusters) is True
    assert _check_design_cluster_replicated_multi(X, C_extreme, clusters) is True

    # 2. Direct ctypes call to native C++ quickmaffs_csr_multicontrast_cr2_f64
    mu = np.full((G, N), 15.0)
    mu[0] = 15.0 * np.exp(0.7 * x1 - 0.5 * x2)
    Y = rng.poisson(mu).astype(np.float64)
    Y_csr = _SimpleCSR(Y)

    mc_fn = sp_mod._get_sparse_multicontrast_fn()
    assert mc_fn is not None
    beta_t = np.zeros((G, 3), dtype=np.float64)
    beta_t[:, 0] = math.log(15.0)
    phi_t = np.full(G, 0.05, dtype=np.float64)
    fv_t = np.ones(G, dtype=np.uint8)
    off_t = np.zeros(N, dtype=np.float64)

    def _call_native(C_in: np.ndarray):
        C_c = np.ascontiguousarray(C_in, dtype=np.float64)
        vs = np.zeros((G, 2, 2), dtype=np.float64)
        vm = np.zeros((G, 2, 2), dtype=np.float64)
        et = np.zeros(G, dtype=np.float64)
        rp = np.zeros(G, dtype=np.uint8)
        vi = np.ones(G, dtype=np.uint8)
        mm = np.zeros(G, dtype=np.float64)
        zc = np.zeros((G, P, 2), dtype=np.float64)

        def _p(a):
            return a.ctypes.data_as(c.POINTER(np.ctypeslib.as_ctypes_type(a.dtype)))

        rc = mc_fn(
            _p(Y_csr.indptr), _p(Y_csr.indices), _p(Y_csr.data),
            _p(X), _p(off_t), _p(C_c), _p(clusters),
            _p(beta_t), _p(phi_t), _p(fv_t),
            G, N, 3, 2, P, 1.8, 1, 1,
            _p(vs), _p(vm), _p(et), _p(rp), _p(vi), _p(mm), _p(zc),
        )
        assert rc == 0
        return vs, vm, et, rp, zc

    vs0, vm0, et0, rp0, zc0 = _call_native(C0)
    vs1, vm1, et1, rp1, zc1 = _call_native(C_scaled)
    assert int(np.sum(rp0)) == G
    assert np.array_equal(rp0, rp1)
    assert float(np.max(np.abs(et0 - et1))) < 1e-12
    vs0_scaled = np.einsum("ai,gij,bj->gab", D_sc, vs0, D_sc)
    vm0_scaled = np.einsum("ai,gij,bj->gab", D_sc, vm0, D_sc)
    assert np.allclose(vs1, vs0_scaled, rtol=1e-11, atol=1e-30)
    assert np.allclose(vm1, vm0_scaled, rtol=1e-11, atol=1e-30)
    assert np.allclose(zc1, zc0 @ D_sc.T, rtol=1e-11, atol=1e-30)

    # Near-collinear full-rank [[0,1,0],[0,1,1e-9]] and subnormal-safe [0, 0, 1e-180] in native C++
    C_col = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 1e-9]], dtype=np.float64)
    C_tiny = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1e-180]], dtype=np.float64)
    assert _check_design_cluster_replicated_multi(X, C_col, clusters) is True
    assert _check_design_cluster_replicated_multi(X, C_tiny, clusters) is True
    _, _, _, rp_col, _ = _call_native(C_col)
    _, _, _, rp_tiny, _ = _call_native(C_tiny)
    assert int(np.sum(rp_col)) == G and int(np.sum(rp_tiny)) == G

    # 3. End-to-end _run_sparse_multicontrast_spatial_cr2 across all EB modes
    for eb_mode in ("upward_safe", "matrix_eb"):
        r0 = _run_sparse_multicontrast_spatial_cr2(Y_csr, X, C0, clusters=clusters, eb_mode=eb_mode)
        r1 = _run_sparse_multicontrast_spatial_cr2(Y_csr, X, C_scaled, clusters=clusters, eb_mode=eb_mode)
        r2 = _run_sparse_multicontrast_spatial_cr2(Y_csr, X, C_extreme, clusters=clusters, eb_mode=eb_mode)
        assert int(np.sum(r0["testable"])) > 50
        assert np.array_equal(r0["testable"], r1["testable"])
        assert np.array_equal(r0["testable"], r2["testable"])
        t_m = r0["testable"]
        assert float(np.max(np.abs(r0["F_stat"][t_m] - r1["F_stat"][t_m]))) < 1e-10
        assert float(np.max(np.abs(r0["p_omnibus"][t_m] - r1["p_omnibus"][t_m]))) < 1e-11
        assert float(np.max(np.abs(r0["F_stat"][t_m] - r2["F_stat"][t_m]))) < 1e-10
        assert float(np.max(np.abs(r0["contrast_t_stat"][t_m] - r1["contrast_t_stat"][t_m]))) < 1e-10

    # 4. Dense run_multicontrast_cr2 scale invariance (including diag(1, 1e-15) and 1e-180!)
    C_15 = np.diag([1.0, 1e-15]) @ C0
    rd0 = run_multicontrast_cr2(Y[:20], X, C0, clusters=clusters)
    rd1 = run_multicontrast_cr2(Y[:20], X, C_scaled, clusters=clusters)
    rd15 = run_multicontrast_cr2(Y[:20], X, C_15, clusters=clusters)
    rd_t = run_multicontrast_cr2(Y[:20], X, C_tiny, clusters=clusters)
    assert rd0["q_eff"] == rd1["q_eff"] == rd15["q_eff"] == rd_t["q_eff"] == 2
    assert np.array_equal(rd0["testable"], rd1["testable"])
    assert np.array_equal(rd0["testable"], rd15["testable"])
    td = rd0["testable"]
    assert float(np.max(np.abs(rd0["F_stat"][td] - rd1["F_stat"][td]))) < 1e-10
    assert float(np.max(np.abs(rd0["p_omnibus"][td] - rd1["p_omnibus"][td]))) < 1e-11
    assert float(np.max(np.abs(rd0["p_omnibus"][td] - rd15["p_omnibus"][td]))) < 1e-11
    assert float(np.max(np.abs(rd0["p_omnibus"][td] - rd_t["p_omnibus"][td]))) < 1e-11


# ===========================================================================
# 9. L1 & L2 / CosMx Power Unlock: Exact Tiled Autocrine + Product Rayleigh + MC Field
# ===========================================================================


def test_l1_nystrom_lr_exact_full_kernel_autocrine_annihilation():
    """Verify L1: Nystrom branch matches dense full-kernel autocrine leak vector to < 1e-12."""
    rng = np.random.default_rng(8111)
    gx, gy = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.12, (400, 2))
    N = xy.shape[0]
    Q0 = np.column_stack([np.ones(N), rng.standard_normal(N)])
    Q0, _ = np.linalg.qr(Q0, mode="reduced")
    t_m = np.tanh((xy[:, 0] - 10.0) / 3.0)
    ring = build_paracrine_ring_operator(xy)
    xy_act = xy[ring["active_idx"]]
    Q0_act = Q0[ring["active_idx"]]
    Q0_act, _ = np.linalg.qr(Q0_act, mode="reduced")
    t_act = t_m[ring["active_idx"]]

    b_exact = build_lr_product_matern32_spectral_basis(
        xy_act, Q0_act, t_act, ring["indptr"], ring["indices"], ring["data"],
        max_rank=64, nystrom_threshold=1500, allow_homophilic=True,
    )
    # Force low-landmark Nystrom (L=64 << N=400) where old Nystrom leaked ~0.20!
    b_nys = build_lr_product_matern32_spectral_basis(
        xy_act, Q0_act, t_act, ring["indptr"], ring["indices"], ring["data"],
        max_rank=64, nystrom_threshold=10, nystrom_landmarks=64, allow_homophilic=True,
    )
    assert b_nys["used_nystrom"] is True
    assert float(np.max(np.abs(b_nys["d_leak_sp"] - b_exact["d_leak_sp"]))) < 1e-12
    assert float(np.max(np.abs(b_nys["d_prod"] - b_exact["d_prod"]))) < 1e-12
    assert float(np.max(np.abs(b_nys["inv_sqrt_d"] - b_exact["inv_sqrt_d"]))) < 1e-12

    # Post-projection residual norm of exact scaled spatial autocrine leak vector MUST be < 1e-12!
    v_leak_exact = b_exact["inv_sqrt_d"] * b_exact["d_leak_sp"]
    Q0_p = b_nys["Q0_post"]
    resid = v_leak_exact - Q0_p @ (Q0_p.T @ v_leak_exact)
    assert float(np.linalg.norm(resid)) < 1e-12, f"L1 residual norm={np.linalg.norm(resid):.3e}"


def test_l2_tiled_lr_product_rayleigh_parity_power_and_mc_field():
    """Verify exact tiled product quadform (< 1e-12), CosMx rho_perp drop, and mc_field calibration."""
    rng = np.random.default_rng(8112)
    gx, gy = np.meshgrid(np.arange(18, dtype=float), np.arange(18, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.08, (324, 2))
    # Permute spot rows randomly to verify strip-serpentine ordering invariance
    xy = xy[rng.permutation(324)]
    ring = build_paracrine_ring_operator(xy)
    xy_a = xy[ring["active_idx"]]
    N = xy_a.shape[0]
    ell = ring["length_scale"]
    Q0 = np.ones((N, 1), dtype=np.float64) / math.sqrt(N)
    t_m = np.tanh((xy_a[:, 0] - np.mean(xy_a[:, 0])) / 3.0)

    # 1. Exact tiled vs dense quadratic form parity (heterophilic + homophilic)
    b_ex = build_lr_product_matern32_spectral_basis(
        xy_a, Q0, t_m, ring["indptr"], ring["indices"], ring["data"],
        max_rank=48, nystrom_threshold=1500, allow_homophilic=True,
    )
    b_ny = build_lr_product_matern32_spectral_basis(
        xy_a, Q0, t_m, ring["indptr"], ring["indices"], ring["data"],
        max_rank=48, nystrom_threshold=10, nystrom_landmarks=96, allow_homophilic=True,
    )
    # Exact q_tot is invariant to Nystrom vs exact (both equal u_t_post^T K_prod_corr u_t_post!)
    assert abs(b_ny["q_tot"] - b_ex["q_tot"]) < 1e-11
    assert abs(b_ny["tr_kt"] - b_ex["tr_kt"]) < 1e-10
    assert abs(b_ny["homophilic_basis"]["q_tot"] - b_ex["homophilic_basis"]["q_tot"]) < 1e-11

    # Direct tiled quadform parity check on arbitrary vectors (heterophilic & homophilic)
    Q1L, Q1R = b_ex["Q_1L"], b_ex["Q_1R"]
    WT_Q1L = _sparse_csr_rmatmul_T(ring["indptr"], ring["indices"], ring["data"], N, N, Q1L)
    KV = _tiled_matern32_matvec(xy_a, ell, np.hstack([Q1R, WT_Q1L]), tile_size=64)
    GR, GL = KV[:, : Q1R.shape[1]], KV[:, Q1R.shape[1] :]
    W_GL = _sparse_csr_matmul(ring["indptr"], ring["indices"], ring["data"], N, GL)
    W_GR = _sparse_csr_matmul(ring["indptr"], ring["indices"], ring["data"], N, GR)
    V_test = rng.standard_normal((N, 5))

    K_d = _dense_matern32(xy_a, ell)
    W_d = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        p0, p1 = int(ring["indptr"][i]), int(ring["indptr"][i + 1])
        W_d[i, ring["indices"][p0:p1]] = ring["data"][p0:p1]
    AL = np.eye(N) - Q1L @ Q1L.T
    AR = np.eye(N) - Q1R @ Q1R.T
    SL = AL @ W_d @ K_d @ W_d.T @ AL
    SR = AR @ K_d @ AR
    C_d = AL @ W_d @ K_d @ AR

    q_het_ref = np.sum(V_test * ((SL * SR) @ V_test), axis=0)
    q_hom_ref = np.sum(V_test * ((SL * SR + C_d * C_d.T) @ V_test), axis=0)
    q_het_t = _tiled_lr_product_contrast_quadform(
        xy_a, ell, ring["indptr"], ring["indices"], ring["data"],
        Q1L, Q1R, GL, GR, W_GL, W_GR, V_test, include_homophilic=False, tile_size=64,
    )
    q_hom_t = _tiled_lr_product_contrast_quadform(
        xy_a, ell, ring["indptr"], ring["indices"], ring["data"],
        Q1L, Q1R, GL, GR, W_GL, W_GR, V_test, include_homophilic=True, tile_size=64,
    )
    assert float(np.max(np.abs(q_het_t - q_het_ref))) < 1e-12
    assert float(np.max(np.abs(q_hom_t - q_hom_ref))) < 1e-12

    # 2. Verify CosMx-like power unlock: exact rho_perp_exact < worst-case spectral-edge rho_perp
    gx3, gy3 = np.meshgrid(np.arange(30, dtype=float), np.arange(30, dtype=float))
    xy3 = np.column_stack([gx3.ravel(), gy3.ravel()])  # 900 spots
    ring3 = build_paracrine_ring_operator(xy3)
    Q0_3 = np.ones((xy3.shape[0], 1), dtype=np.float64) / math.sqrt(xy3.shape[0])
    # Mixed high/low frequency boundary contrast (tumor-stroma islands)
    dom_isl = ((xy3[:, 0] // 5 + xy3[:, 1] // 5) % 2 == 0)
    t3 = compute_signed_boundary_distance(xy3, dom_isl)["t_lin"]
    b_pwr = build_lr_product_matern32_spectral_basis(
        xy3, Q0_3, t3, ring3["indptr"], ring3["indices"], ring3["data"],
        max_rank=64, nystrom_threshold=10, nystrom_landmarks=128,
        use_exact_product_rayleigh=True,
    )
    assert b_pwr["rho_perp_exact"] < b_pwr["rho_perp_spectral_edge"]
    assert abs(b_pwr["rho_perp"] - b_pwr["rho_perp_exact"]) < 1e-14

    # 3. Verify lr_calibration="mc_field" determinism, null calibration, and true paracrine recovery
    rng_mc = np.random.default_rng(8113)
    gx4, gy4 = np.meshgrid(np.arange(16, dtype=float), np.arange(16, dtype=float))
    xy4 = np.column_stack([gx4.ravel(), gy4.ravel()])  # 256 spots/donor
    N4 = xy4.shape[0]
    ring4 = build_paracrine_ring_operator(xy4)
    W4 = np.zeros((N4, N4), dtype=np.float64)
    for i in range(N4):
        p0, p1 = int(ring4["indptr"][i]), int(ring4["indptr"][i + 1])
        W4[i, ring4["indices"][p0:p1]] = ring4["data"][p0:p1]
    coords3 = np.vstack([xy4, xy4, xy4])
    donors3 = np.repeat(["D0", "D1", "D2"], N4)
    dom3 = np.tile(np.where(xy4[:, 0] >= 8.0, "WM", "L3"), 3)
    wm = (xy4[:, 0] >= 8.0).astype(float)
    bx = (xy4[:, 0] // 2).astype(int)
    by = (xy4[:, 1] // 2).astype(int)
    chk = np.where((bx + by) % 2 == 0, 1.0, -1.0)

    G_mc = 24
    mu_mc = np.full((G_mc, 3 * N4), 24.0)
    for d_i in range(3):
        sl = slice(d_i * N4, (d_i + 1) * N4)
        zl = chk * (0.3 + 0.7 * wm) + 0.2 * rng_mc.standard_normal(N4)
        mu_mc[0, sl] = 24.0 * np.exp(np.clip(1.0 * zl, -2.0, 2.0))
        mu_mc[1, sl] = 24.0 * np.exp(np.clip(1.3 * (W4 @ zl) * wm, -2.0, 2.0))
    Y_mc = rng_mc.poisson(mu_mc).astype(np.float64)
    gnames = [f"G{i}" for i in range(G_mc)]
    pairs = [("G0", "G1")] + [(f"G{i}", f"G{i + 1}") for i in range(2, 16, 2)]

    r_mc1 = run_spatial_lr_niche_cr2(
        Y_mc, coords3, pairs, donor_ids=donors3, domain_labels=dom3,
        target_domain="WM", reference_domain="L3", gene_names=gnames, r=2,
        lr_calibration="mc_field", mc_draws=199, mc_seed=42,
    )
    r_mc2 = run_spatial_lr_niche_cr2(
        Y_mc, coords3, pairs, donor_ids=donors3, domain_labels=dom3,
        target_domain="WM", reference_domain="L3", gene_names=gnames, r=2,
        lr_calibration="mc_field", mc_draws=199, mc_seed=42,
    )
    assert np.allclose(r_mc1["p_pc_dir"], r_mc2["p_pc_dir"], rtol=0.0, atol=0.0)  # deterministic
    assert r_mc1["p_pc_dir"][0] < 0.03 and int(r_mc1["direction"][0]) == 1
    assert int(np.sum(r_mc1["q_pc_bh"][1:] <= 0.05)) == 0
    # Unsigned partial conjunction uses exact two-sided MC donor p-values directly (never doubled)
    pc_u = sp_mod.partial_conjunction_donors(
        p_donors=np.full((2, 1), 0.05), p_pos=np.full((2, 1), 0.05), p_neg=np.ones((2, 1)), r=2
    )
    assert abs(float(pc_u["p_pc_unsigned"][0]) - 0.05) < 1e-15

    # 4. Duplicate CSR column equivalence + R=1 whole-space Rayleigh multiplier fallback + exact mc_chol on Nystrom
    xy_d = np.indices((6, 6)).reshape(2, -1).T.astype(np.float64)
    ip1 = np.arange(37, dtype=np.int64)
    ix1 = (np.arange(36, dtype=np.int32) + 1) % 36
    ip2 = np.arange(0, 73, 2, dtype=np.int64)
    ix2 = np.repeat(ix1, 2)
    Z0 = np.zeros((36, 0), dtype=np.float64)
    v_e0 = np.eye(36, 1)
    q1 = _tiled_lr_product_contrast_quadform(xy_d, 4.0, ip1, ix1, np.ones(36), Z0, Z0, Z0, Z0, Z0, Z0, v_e0, tile_size=16)
    q2 = _tiled_lr_product_contrast_quadform(xy_d, 4.0, ip2, ix2, np.full(72, 0.5), Z0, Z0, Z0, Z0, Z0, Z0, v_e0, tile_size=16)
    assert abs(float(q1[0]) - float(q2[0])) < 1e-14

    xy_12 = np.indices((12, 12)).reshape(2, -1).T.astype(np.float64)
    Q0_12 = np.ones((144, 1), dtype=np.float64) / 12.0
    ring_12 = build_paracrine_ring_operator(xy_12)
    b_r1 = build_lr_product_matern32_spectral_basis(
        xy_12, Q0_12, xy_12[:, 0], ring_12["indptr"], ring_12["indices"], ring_12["data"],
        spot_pitch=1.0, max_rank=1, nystrom_threshold=500,
    )
    exp_rho = (144 - b_r1["Q0_post"].shape[1] - 1) * b_r1["q_tot"] / (b_r1["tr_kt"] - b_r1["q_tot"])
    xi_eye = np.eye(144) - b_r1["Q0_post"] @ b_r1["Q0_post"].T
    _, v_r1, _ = _compute_lr_spectral_variance(
        xi_eye, b_r1["u_t_post"], 1.0, b_r1["U"], b_r1["eigenvalues"], b_r1["Q0_post"].shape[1],
        mean_degree=ring_12["mean_degree"], rho_perp=b_r1["rho_perp"], q_tot=b_r1["q_tot"], tr_kt=b_r1["tr_kt"],
    )
    assert abs(float(np.sum(v_r1)) - exp_rho) < 1e-10

    b_mc_ny = build_lr_product_matern32_spectral_basis(
        xy_12, Q0_12, xy_12[:, 0], ring_12["indptr"], ring_12["indices"], ring_12["data"],
        spot_pitch=1.0, max_rank=8, nystrom_threshold=10, nystrom_landmarks=8, return_mc_factor=True,
    )
    assert "mc_chol" in b_mc_ny
    assert b_mc_ny["mc_exact_available"] is True
    assert float(np.max(np.abs(b_mc_ny["mc_chol"] @ b_mc_ny["mc_chol"].T - _dense_matern32(xy_12, 4.0)))) < 1e-9


def test_mc_field_exceeds_exact_cholesky_limit_falls_back_to_analytic():
    """Finding #7 regression: N > mc_exact_max_n never uses diagonal-Nystrom MC; warns & uses calibrated analytic."""
    xy_12 = np.indices((12, 12)).reshape(2, -1).T.astype(np.float64)  # 144 spots
    N1 = xy_12.shape[0]
    Q0_12 = np.ones((N1, 1), dtype=np.float64) / math.sqrt(N1)
    ring_12 = build_paracrine_ring_operator(xy_12)

    # 1. Basis-level check on BOTH exact and Nystrom branches: no mc_chol and no diagonal-Nystrom factors!
    for nys_thr in (500, 10):
        b_over = build_lr_product_matern32_spectral_basis(
            xy_12, Q0_12, xy_12[:, 0], ring_12["indptr"], ring_12["indices"], ring_12["data"],
            spot_pitch=1.0, max_rank=24, nystrom_threshold=nys_thr, nystrom_landmarks=16,
            return_mc_factor=True, mc_exact_max_n=100,
        )
        assert "mc_chol" not in b_over
        assert "mc_nystrom_F" not in b_over
        assert "mc_nystrom_diag_sd" not in b_over
        assert b_over["mc_exact_available"] is False
        assert b_over["mc_unavailable_reason"] == "N_exceeds_exact_cholesky_limit"

    # 2. End-to-end correlated Matern-3/2 exact-null test on 144-spot grid (3 donors) with mc_exact_max_n=100
    rng = np.random.default_rng(8107)
    K_true = _dense_matern32(xy_12, ring_12["length_scale"])
    L_true = np.linalg.cholesky(K_true + 1e-10 * np.eye(N1))
    coords3 = np.vstack([xy_12, xy_12, xy_12])
    donors3 = np.repeat(["D0", "D1", "D2"], N1)
    dom3 = np.tile(np.where(xy_12[:, 0] >= 6.0, "WM", "L3"), 3)

    n_null_pairs = 50
    G_null = 2 * n_null_pairs
    Y_null = np.empty((G_null, 3 * N1), dtype=np.float64)
    for d_i in range(3):
        sl = slice(d_i * N1, (d_i + 1) * N1)
        fields = L_true @ rng.standard_normal((N1, G_null))
        mu_d = 25.0 * np.exp(np.clip(0.35 * fields.T, -1.5, 1.5))
        Y_null[:, sl] = rng.poisson(mu_d).astype(np.float64)
    gnames = [f"G{i}" for i in range(G_null)]
    pairs = [(f"G{2 * k}", f"G{2 * k + 1}") for k in range(n_null_pairs)]

    # Test both Nystrom (previously hit diagonal-Nystrom fallback) and exact basis branches
    for nys_thr in (10, 500):
        res_an = run_spatial_lr_niche_cr2(
            Y_null, coords3, pairs, donor_ids=donors3, domain_labels=dom3,
            target_domain="WM", reference_domain="L3", gene_names=gnames, r=2,
            matern_max_rank=24, nystrom_threshold=nys_thr, nystrom_landmarks=16,
            lr_calibration="analytic",
        )
        with pytest.warns(UserWarning, match="N_exceeds_exact_cholesky_limit") as rec:
            res_fb = run_spatial_lr_niche_cr2(
                Y_null, coords3, pairs, donor_ids=donors3, domain_labels=dom3,
                target_domain="WM", reference_domain="L3", gene_names=gnames, r=2,
                matern_max_rank=24, nystrom_threshold=nys_thr, nystrom_landmarks=16,
                lr_calibration="mc_field", mc_draws=49, mc_seed=11, mc_exact_max_n=100,
            )
        assert len(rec) == 3
        assert res_fb["mc_exact_max_n"] == 100
        for b_diag in res_fb["block_diagnostics"].values():
            assert b_diag["mc_field_used"] is False
            assert b_diag["mc_field_fallback_reason"] == "N_exceeds_exact_cholesky_limit"
        # Exact bit-for-bit match to calibrated Spec 08.1 analytic tiled-Rayleigh p-values
        assert np.allclose(res_fb["donor_p_two"], res_an["donor_p_two"], rtol=0.0, atol=0.0)
        assert np.allclose(res_fb["donor_p_pos"], res_an["donor_p_pos"], rtol=0.0, atol=0.0)
        assert np.allclose(res_fb["donor_p_neg"], res_an["donor_p_neg"], rtol=0.0, atol=0.0)
        assert np.allclose(res_fb["p_pc_dir"], res_an["p_pc_dir"], rtol=0.0, atol=0.0)
        # Calibrated empirical 5% donor-level FPR (well below the ~12.3% diagonal-Nystrom inflation)
        fpr_05 = float(np.nanmean(res_fb["donor_p_two"] <= 0.05))
        assert fpr_05 <= 0.08, f"Analytic fallback FPR inflated: {fpr_05:.3f}"

    # 3. Within limit (mc_exact_max_n=200 >= 144): exact Cholesky MC is used with no fallback
    res_ok = run_spatial_lr_niche_cr2(
        Y_null[:10], coords3, pairs[:5], donor_ids=donors3, domain_labels=dom3,
        target_domain="WM", reference_domain="L3", gene_names=gnames[:10], r=2,
        matern_max_rank=24, nystrom_threshold=10, nystrom_landmarks=16,
        lr_calibration="mc_field", mc_draws=49, mc_seed=11, mc_exact_max_n=200,
    )
    for b_diag in res_ok["block_diagnostics"].values():
        assert b_diag["mc_field_used"] is True
        assert b_diag["mc_field_fallback_reason"] is None

    # 4. Mixed multi-section donor: S0 (64 spots <= 100) uses exact MC, S1 (144 spots > 100) falls back
    xy_8 = np.indices((8, 8)).reshape(2, -1).T.astype(np.float64)
    coords_mix = np.vstack([xy_8, xy_12])
    donors_mix = np.repeat(["D_mix"], 64 + N1)
    secs_mix = np.array(["S_small"] * 64 + ["S_large"] * N1)
    dom_mix = np.concatenate([
        np.where(xy_8[:, 0] >= 4.0, "WM", "L3"),
        np.where(xy_12[:, 0] >= 6.0, "WM", "L3"),
    ])
    Y_mix = rng.poisson(20.0, size=(4, 64 + N1)).astype(np.float64)
    mix_pairs = [("G0", "G1"), ("G2", "G3")]
    res_mix_an = run_spatial_lr_niche_cr2(
        Y_mix, coords_mix, mix_pairs, donor_ids=donors_mix, section_ids=secs_mix,
        domain_labels=dom_mix, target_domain="WM", reference_domain="L3",
        gene_names=["G0", "G1", "G2", "G3"], r=1, lr_calibration="analytic",
    )
    with pytest.warns(UserWarning, match="N_exceeds_exact_cholesky_limit") as rec_mix:
        res_mix_mc = run_spatial_lr_niche_cr2(
            Y_mix, coords_mix, mix_pairs, donor_ids=donors_mix, section_ids=secs_mix,
            domain_labels=dom_mix, target_domain="WM", reference_domain="L3",
            gene_names=["G0", "G1", "G2", "G3"], r=1,
            lr_calibration="mc_field", mc_draws=49, mc_seed=11, mc_exact_max_n=100,
        )
    assert len(rec_mix) == 1
    assert res_mix_mc["block_diagnostics"]["S_small"]["mc_field_used"] is True
    assert res_mix_mc["block_diagnostics"]["S_small"]["mc_field_fallback_reason"] is None
    assert res_mix_mc["block_diagnostics"]["S_large"]["mc_field_used"] is False
    assert res_mix_mc["block_diagnostics"]["S_large"]["mc_field_fallback_reason"] == "N_exceeds_exact_cholesky_limit"
    # Donor pooling over (S_small, S_large) must fall back to exact analytical pooled p-values
    assert np.allclose(res_mix_mc["donor_p_two"], res_mix_an["donor_p_two"], rtol=0.0, atol=0.0)

    # 5. Parameter validation on mc_exact_max_n
    for bad_max_n in (0, -10, True, 12.5):
        with pytest.raises(ValueError, match="mc_exact_max_n"):
            build_lr_product_matern32_spectral_basis(
                xy_12, Q0_12, xy_12[:, 0], ring_12["indptr"], ring_12["indices"], ring_12["data"],
                mc_exact_max_n=bad_max_n,
            )
        with pytest.raises(ValueError, match="mc_exact_max_n"):
            run_spatial_lr_niche_cr2(
                Y_mix, coords_mix, mix_pairs, donor_ids=donors_mix, section_ids=secs_mix,
                domain_labels=dom_mix, target_domain="WM", reference_domain="L3",
                gene_names=["G0", "G1", "G2", "G3"], r=1,
                lr_calibration="mc_field", mc_exact_max_n=bad_max_n,
            )


# ===========================================================================
# 10. Label-Blind Optical Background Offset (`background_covariate`)
# ===========================================================================


def test_background_covariate_eliminates_negprb_while_preserving_biology():
    """Under 2.5x Tumor-vs-Stroma UMI shift + 1.3x area shift, background_covariate drops NegPrb FPs to 0."""
    rng = np.random.default_rng(8114)
    gx, gy = np.meshgrid(np.arange(20, dtype=float), np.arange(20, dtype=float))
    xy = np.column_stack([gx.ravel(), gy.ravel()])  # 400 cells/donor
    N1 = xy.shape[0]
    coords3 = np.vstack([xy, xy, xy])
    donors3 = np.repeat(["P0", "P1", "P2"], N1)
    is_tum = np.tile(xy[:, 0] >= 10.0, 3)
    dom3 = np.where(is_tum, "Tumor", "Stroma")

    # CosMx NSCLC physical regime: Tumor has 2.5x total mRNA/cell and 1.3x cell area vs Stroma
    sf_true = np.where(is_tum, 2.5, 1.0) * rng.lognormal(0.0, 0.12, size=3 * N1)
    cell_area = np.where(is_tum, 1.3, 1.0) * rng.lognormal(0.0, 0.10, size=3 * N1)

    n_neg = 20
    n_bio_true = 4  # 2 Tumor-up + 2 Stroma-up markers
    n_bio_null = 40
    G = n_neg + n_bio_true + n_bio_null
    mu = np.empty((G, 3 * N1), dtype=np.float64)

    # Optical NegPrb probes scale purely with cell_area (NOT total mRNA library size sf_true!)
    for g in range(n_neg):
        mu[g] = rng.uniform(1.8, 3.2) * cell_area
    # True Tumor/Stroma biological markers scale with sf_true * biological fold change
    t_sig = np.tile(compute_signed_boundary_distance(xy, xy[:, 0] >= 10.0)["t_lin"], 3)
    mu[n_neg + 0] = 12.0 * sf_true * np.exp(1.1 * t_sig)
    mu[n_neg + 1] = 12.0 * sf_true * np.exp(1.0 * t_sig)
    mu[n_neg + 2] = 12.0 * sf_true * np.exp(-1.1 * t_sig)
    mu[n_neg + 3] = 12.0 * sf_true * np.exp(-1.0 * t_sig)
    # Null biological genes scale purely with total mRNA sf_true
    for g in range(n_neg + n_bio_true, G):
        mu[g] = rng.uniform(6.0, 15.0) * sf_true

    Y = rng.poisson(mu).astype(np.float64)
    gnames = (
        [f"NegPrb{i}" for i in range(n_neg)]
        + ["TumMarker0", "TumMarker1", "StrMarker0", "StrMarker1"]
        + [f"NullBio{i}" for i in range(n_bio_null)]
    )

    # 1. Without background_covariate: NegPrb probes suffer severe false positives!
    r_no_bg = run_spatial_gradient_cr2(
        Y, coords3, donor_ids=donors3, domain_labels=dom3,
        target_domain="Tumor", reference_domain="Stroma",
        size_factors=sf_true, gene_names=gnames, r=2,
    )
    neg_fp_no_bg = int(np.sum(r_no_bg["q_pc_bh"][:n_neg] <= 0.05))
    assert neg_fp_no_bg >= 10, f"Expected substantial NegPrb FPs without background_covariate, got {neg_fp_no_bg}"

    # 2. With background_covariate=cell_area (1-df gradient): 0 NegPrb FPs, 4/4 true markers preserved!
    r_bg1 = run_spatial_gradient_cr2(
        Y, coords3, donor_ids=donors3, domain_labels=dom3,
        target_domain="Tumor", reference_domain="Stroma",
        size_factors=sf_true, background_covariate=cell_area, gene_names=gnames, r=2,
    )
    assert int(np.sum(r_bg1["q_pc_bh"][:n_neg] <= 0.05)) == 0
    assert int(np.sum(r_bg1["q_pc_bh"][n_neg : n_neg + n_bio_true] <= 0.05)) == n_bio_true
    assert np.all(r_bg1["direction"][n_neg : n_neg + 2] == 1)
    assert np.all(r_bg1["direction"][n_neg + 2 : n_neg + 4] == -1)
    assert int(np.sum(r_bg1["q_pc_bh"][n_neg + n_bio_true :] <= 0.05)) == 0

    # 3. With background_covariate=cell_area (multi-df spline_df=3): 0 NegPrb FPs, 4/4 markers preserved!
    r_bg3 = run_spatial_multidf_spectral_cr2(
        Y, coords3, donor_ids=donors3, domain_labels=dom3,
        target_domain="Tumor", reference_domain="Stroma", spline_df=3,
        size_factors=sf_true, background_covariate=cell_area, gene_names=gnames, r=2,
    )
    assert int(np.sum(r_bg3["q_pc_bh"][:n_neg] <= 0.05)) == 0
    assert int(np.sum(r_bg3["q_pc_bh"][n_neg : n_neg + n_bio_true] <= 0.05)) == n_bio_true

    # 4. With background_covariate=cell_area in run_spatial_lr_niche_cr2: 0 NegPrb L-R FPs!
    neg_pairs = [(f"NegPrb{i}", f"NegPrb{(i + 1) % n_neg}") for i in range(n_neg)]
    r_lr_bg = run_spatial_lr_niche_cr2(
        Y, coords3, neg_pairs, donor_ids=donors3, domain_labels=dom3,
        target_domain="Tumor", reference_domain="Stroma",
        size_factors=sf_true, background_covariate=cell_area, gene_names=gnames, r=2,
    )
    assert int(np.sum(r_lr_bg["q_pc_bh"] <= 0.05)) == 0

    # Exact KKT interior optimum check on convex profile Poisson MLE (never drops interior optimum!)
    y_kkt = np.array([[20.0, 1.0, 13.0, 18.0, 2.0]], dtype=np.float64)
    s_kkt = np.array([10.0, 1.0, 11.0, 28.0, 39.0], dtype=np.float64)
    s_kkt = s_kkt / np.mean(s_kkt)
    a_kkt = np.array([2.0, 3.0, 26.0, 34.0, 33.0], dtype=np.float64)
    a_kkt = a_kkt / np.mean(a_kkt)
    mu_kkt, _ = sp_mod._fit_null_mean_with_background(y_kkt, np.array([True]), s_kkt, a_kkt)
    p_kkt, q_kkt = s_kkt / np.sum(s_kkt), a_kkt / np.sum(a_kkt)
    t_kkt = float((mu_kkt[0, 0] / np.sum(y_kkt) - p_kkt[0]) / (q_kkt[0] - p_kkt[0]))
    grad_kkt = float(np.sum(y_kkt[0] * (q_kkt - p_kkt) / ((1.0 - t_kkt) * p_kkt + t_kkt * q_kkt)))
    assert abs(t_kkt - 0.0497254) < 1e-6 and abs(grad_kkt) < 1e-11

    # Invalid background_covariate raises ValueError
    with pytest.raises(ValueError, match="strictly positive"):
        run_spatial_gradient_cr2(
            Y, coords3, donor_ids=donors3, domain_labels=dom3,
            target_domain="Tumor", reference_domain="Stroma",
            background_covariate=np.zeros(3 * N1),
        )
