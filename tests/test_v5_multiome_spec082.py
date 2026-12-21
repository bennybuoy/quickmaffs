"""Comprehensive tests for Spec 08.2 Single-Cell Multiome Peak-to-Gene Causal Linkage (Zero SciPy).

Verifies:
  1. Exact textbook parity (< 1e-12) vs unbatched donor-clustered Robinson DML-CR2
     (beta, se_cr2, t_stat, df_bm, p_cr2, p_exact, p_spa) for:
       - cell_states=None with auto_confounders=True
       - cell_states=None with auto_confounders=False, W=None (Wave 0D D2 bypass)
       - unbalanced multi-state (donor, cell_state) designs clustered at donor level
       - P > 18 SPA-CR2 branch
  2. Pseudoreplication killer proof: 10 donors x 500 cells/donor with strong donor-level
     library-depth + cell-type-proportion confounding and ZERO true cis enhancer effect:
     cell-level Pearson explodes (> 50% FPs), while run_multiome_peak_gene_cr2 holds
     0 BH FPs and calibrated nominal FPR; plus unmeasured trans-confounder detection.
  3. True cis enhancer-promoter & silencer recovery at q_bh <= 0.05 & p_trans_emp <= 0.05
     while rejecting GC/accessibility-matched trans peaks and confounded decoys.
  4. Zero-densification sparse CSR (_SimpleCSR, minimal duck-typed CSR without .toarray(),
     AnnData-like .X/.obs/.var) exact parity (< 1e-12), Wave 0D D3/D4/min_donors guards,
     fast cis-window search parity, CRISPRi Perturb-seq IUT triangulation, and Layer 2
     generate_multiome_pair_receipt isolated verify_receipt_replay() + live Rscript replay.
"""
from __future__ import annotations

import itertools
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from quickmaffs._special import t_sf_two_sided
from quickmaffs.exact_inference import exact_perm_2arm_cr2, spa_signflip_cr2
from quickmaffs.inference import bh_adjust
from quickmaffs.plugins.multiome import (
    _precompute_peak_cr2_geometry,
    find_cis_peak_gene_pairs,
    generate_multiome_pair_receipt,
    run_multiome_peak_gene_cr2,
)
from quickmaffs.plugins.singlecell import _SimpleCSR, _dense_to_csr
from quickmaffs.receipts import verify_receipt_replay


@pytest.fixture(autouse=True)
def _block_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce strict zero-SciPy inside every test without polluting other collected modules."""
    monkeypatch.setitem(sys.modules, "scipy", None)


def _find_rscript() -> str | None:
    env_bin = os.environ.get("RSCRIPT_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("Rscript")
    if found:
        return found
    return None


# ---------------------------------------------------------------------------
# Independent Pure-NumPy Textbook Reference for Donor-Clustered Robinson DML-CR2
# ---------------------------------------------------------------------------


def _ref_gcv_ridge_unbatched(
    W_tr: np.ndarray, y_tr: np.ndarray, W_val: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """Direct unbatched textbook GCV-Ridge with training-only scaling & unpenalized intercept."""
    n_tr = W_tr.shape[0]
    n_val = W_val.shape[0]
    ym = float(np.mean(y_tr))
    if W_tr.shape[1] == 0:
        return np.full(n_val, ym, dtype=np.float64)
    mu = np.mean(W_tr, axis=0)
    sd = np.std(W_tr, axis=0, ddof=0)
    keep = sd > 1e-12
    if not np.any(keep):
        return np.full(n_val, ym, dtype=np.float64)
    Z_tr = (W_tr[:, keep] - mu[keep][None, :]) / sd[keep][None, :]
    Z_val = (W_val[:, keep] - mu[keep][None, :]) / sd[keep][None, :]
    yc = y_tr - ym
    y2 = float(yc @ yc)
    if y2 <= 1e-28 * (float(n_tr) * ym * ym):
        return np.full(n_val, ym, dtype=np.float64)

    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    pos = s > 1e-12 * max(float(s[0]), 1.0)
    U, s, Vt = U[:, pos], s[pos], Vt[pos, :]
    s2 = s * s
    z = U.T @ yc
    r_perp2 = max(0.0, y2 - float(z @ z))

    best_gcv = (y2 / float(n_tr)) / ((1.0 - 1.0 / float(n_tr)) ** 2)
    best_lam = math.inf
    for lam in grid[::-1]:
        lf = float(lam)
        inv_d = 1.0 / (s2 + lf)
        df = 1.0 + float(np.sum(s2 * inv_d))
        if df > float(n_tr - 1) + 1e-9 or 1.0 - df / float(n_tr) <= 1e-6:
            continue
        rss = r_perp2 + float(np.sum(((lf * inv_d) ** 2) * (z * z)))
        gcv = (rss / float(n_tr)) / ((1.0 - df / float(n_tr)) ** 2)
        if gcv < best_gcv * (1.0 - 1e-12):
            best_gcv = gcv
            best_lam = lf
    if not math.isfinite(best_lam):
        return np.full(n_val, ym, dtype=np.float64)
    coef = Vt.T @ ((s / (s2 + best_lam)) * z)
    return ym + Z_val @ coef


def _ref_donor_clustered_dml_cr2_pair(
    e_u: np.ndarray,
    a_u: np.ndarray,
    W_eff: np.ndarray,
    unit_donor: np.ndarray,
    unit_folds: np.ndarray,
    grid: np.ndarray,
) -> dict[str, Any]:
    """Direct brute-force textbook donor-clustered Robinson DML-CR2 for one (peak, gene) pair."""
    U = int(e_u.size)
    P = int(np.max(unit_donor)) + 1
    p_w = int(W_eff.shape[1])

    if p_w == 0:
        e_hat = np.full(U, float(np.mean(e_u)), dtype=np.float64)
        a_hat = np.full(U, float(np.mean(a_u)), dtype=np.float64)
    else:
        e_hat = np.empty(U, dtype=np.float64)
        a_hat = np.empty(U, dtype=np.float64)
        for ell in np.unique(unit_folds):
            va = unit_folds == ell
            tr = ~va
            e_hat[va] = _ref_gcv_ridge_unbatched(W_eff[tr], e_u[tr], W_eff[va], grid)
            a_hat[va] = _ref_gcv_ridge_unbatched(W_eff[tr], a_u[tr], W_eff[va], grid)

    yt = (e_u - e_hat) - float(np.mean(e_u - e_hat))
    at = (a_u - a_hat) - float(np.mean(a_u - a_hat))
    J = float(at @ at)

    X = np.column_stack([np.ones(U, dtype=np.float64), at])
    XtX_inv = np.linalg.inv(X.T @ X)
    b_vec = XtX_inv @ (X.T @ yt)
    beta = float(b_vec[1])
    resid = yt - X @ b_vec
    H = X @ XtX_inv @ X.T
    M_mat = np.eye(U, dtype=np.float64) - H
    bread_c = XtX_inv @ np.array([0.0, 1.0], dtype=np.float64)

    phi = np.zeros(P, dtype=np.float64)
    G_vecs = np.zeros((U, P), dtype=np.float64)
    s_d = np.zeros(P, dtype=np.float64)
    for d in range(P):
        idx = np.flatnonzero(unit_donor == d)
        Xd = X[idx]
        ed = resid[idx]
        Mdd = np.eye(idx.size, dtype=np.float64) - H[np.ix_(idx, idx)]
        ev, V = np.linalg.eigh(0.5 * (Mdd + Mdd.T))
        Ad = (V / np.sqrt(ev)) @ V.T
        wd = Ad @ Xd @ bread_c
        phi[d] = float(wd @ ed)
        G_vecs[:, d] = M_mat[:, idx] @ wd
        s_d[d] = float(at[idx] @ yt[idx]) / J

    se_cr2 = math.sqrt(float(phi @ phi))
    t_stat = beta / se_cr2
    B_bm = G_vecs.T @ G_vecs
    df_bm = (float(np.trace(B_bm)) ** 2) / float(np.sum(B_bm * B_bm))
    p_cr2 = float(t_sf_two_sided(abs(t_stat), df_bm))
    p_spa = float(spa_signflip_cr2(s_d)["p_spa"])
    return {
        "beta": beta,
        "se_cr2": se_cr2,
        "t_stat": t_stat,
        "df_bm": df_bm,
        "p_cr2": p_cr2,
        "p_spa": p_spa,
        "scores_d": s_d,
    }


def _make_paired_counts(
    rng: np.random.Generator,
    *,
    P: int,
    cells_per_donor: int,
    G: int,
    M: int,
    n_states: int = 1,
    unbalanced_drop: bool = False,
) -> dict[str, Any]:
    """Generate paired synthetic multiome counts with donor/state structure and cis coordinates."""
    donor_list: list[str] = []
    state_list: list[str] = []
    for d in range(P):
        for s in range(n_states):
            if unbalanced_drop and ((d == 0 and s == n_states - 1) or (d == 2 and s == 1)):
                continue
            nc = cells_per_donor + (3 * ((d + s) % 4) if unbalanced_drop else 0)
            donor_list.extend([f"D{d:02d}"] * nc)
            state_list.extend([f"S{s}"] * nc)
    N = len(donor_list)
    donor_arr = np.asarray(donor_list)
    state_arr = np.asarray(state_list)

    # Chromosomes and coordinates
    n_chr = 4
    gene_chrom = np.array([f"chr{(g % n_chr) + 1}" for g in range(G)])
    gene_tss = np.array([(g // n_chr + 1) * 500_000.0 for g in range(G)])
    peak_chrom = np.array([f"chr{(m % n_chr) + 1}" for m in range(M)])
    peak_mid = np.array([((m // n_chr) % max(G // n_chr, 1) + 1) * 500_000.0 + ((m % 5) - 2) * 40_000.0 for m in range(M)])
    peak_start = peak_mid - 250.0
    peak_end = peak_mid + 250.0

    # Donor-level depth and latent chromatin-gene effects
    d_code = np.array([int(x[1:]) for x in donor_arr])
    s_code = np.array([int(x[1:]) for x in state_arr])
    depth_rna = np.exp(rng.normal(0.0, 0.35, size=P))[d_code] * np.exp(0.3 * s_code)
    depth_atac = np.exp(rng.normal(0.0, 0.40, size=P))[d_code] * np.exp(-0.25 * s_code)

    base_rna = rng.uniform(0.3, 3.0, size=G)
    base_atac = rng.uniform(0.2, 2.0, size=M)
    rna_mu = base_rna[:, None] * depth_rna[None, :] * np.exp(rng.normal(0.0, 0.25, size=(G, P))[:, d_code])
    atac_mu = base_atac[:, None] * depth_atac[None, :] * np.exp(rng.normal(0.0, 0.35, size=(M, P))[:, d_code])

    Y_rna = rng.poisson(rna_mu).astype(np.float64)
    Y_atac = rng.poisson(atac_mu).astype(np.float64)
    return {
        "Y_rna": Y_rna,
        "Y_atac": Y_atac,
        "donor_ids": donor_arr,
        "cell_states": state_arr if n_states > 1 else None,
        "gene_chrom": gene_chrom,
        "gene_tss": gene_tss,
        "peak_chrom": peak_chrom,
        "peak_start": peak_start,
        "peak_end": peak_end,
        "gene_ids": [f"G{g}" for g in range(G)],
        "peak_ids": [f"P{m}" for m in range(M)],
    }


# ---------------------------------------------------------------------------
# 1. Exact Textbook Parity (< 1e-12) for Single-Unit & Multi-State Donor-Clustered Designs
# ---------------------------------------------------------------------------


def test_exact_textbook_parity_single_and_multistate() -> None:
    """Verify < 1e-12 exact parity vs direct unbatched donor-clustered Robinson DML-CR2."""
    rng = np.random.default_rng(20260821)
    grid = np.logspace(-3.0, 3.0, 19)

    # (1a) cell_states=None, auto_confounders=True (P=10 biological donors)
    sim1 = _make_paired_counts(rng, P=10, cells_per_donor=25, G=16, M=32, n_states=1)
    W_u1 = rng.standard_normal((10, 1))
    res1 = run_multiome_peak_gene_cr2(
        sim1["Y_rna"],
        sim1["Y_atac"],
        sim1["donor_ids"],
        sim1["gene_chrom"],
        sim1["gene_tss"],
        sim1["peak_chrom"],
        sim1["peak_start"],
        sim1["peak_end"],
        W=W_u1,
        auto_confounders=True,
        gene_ids=sim1["gene_ids"],
        peak_ids=sim1["peak_ids"],
        ridge_grid=grid,
        n_bg_peaks=0,
        seed=7,
    )
    assert res1["n_donors"] == 10 and res1["n_units"] == 10
    assert res1["exact_method"] == "exact_perm_unavailable_with_confounders"
    assert res1["n_testable"] >= 8
    checked = 0
    for k in np.flatnonzero(res1["testable"])[:12]:
        m_idx = int(res1["peak_idx"][k])
        g_idx = int(res1["gene_idx"][k])
        ref = _ref_donor_clustered_dml_cr2_pair(
            res1["gene_profiles"][g_idx],
            res1["peak_profiles"][m_idx],
            res1["W_effective"],
            res1["unit_donor_idx"],
            res1["unit_fold_ids"],
            grid,
        )
        assert abs(res1["beta"][k] - ref["beta"]) < 1e-12
        assert abs(res1["se_cr2"][k] - ref["se_cr2"]) < 1e-12
        assert abs(res1["t_stat"][k] - ref["t_stat"]) < 1e-12
        assert abs(res1["df_bm"][k] - ref["df_bm"]) < 1e-12
        assert abs(res1["p_cr2"][k] - ref["p_cr2"]) < 1e-12
        assert abs(res1["p_spa"][k] - ref["p_spa"]) < 1e-12
        assert math.isnan(float(res1["p_exact"][k]))
        assert abs(float(res1["p_rand"][k]) - ref["p_spa"]) < 1e-12
        assert abs(float(np.sum(res1["evidence"].scores_soa[:, k])) - float(res1["beta"][k])) < 1e-12
        checked += 1
    assert checked >= 8

    # (1b) cell_states=None, auto_confounders=False, W=None (Wave 0D D2 bypass + donor permutation!)
    res_d2 = run_multiome_peak_gene_cr2(
        sim1["Y_rna"],
        sim1["Y_atac"],
        sim1["donor_ids"],
        sim1["gene_chrom"],
        sim1["gene_tss"],
        sim1["peak_chrom"],
        sim1["peak_start"],
        sim1["peak_end"],
        W=None,
        auto_confounders=False,
        gene_ids=sim1["gene_ids"],
        peak_ids=sim1["peak_ids"],
        n_bg_peaks=0,
    )
    assert res_d2["W_effective"].shape == (10, 0)
    assert res_d2["exact_method"] == "mc_perm"
    for k in np.flatnonzero(res_d2["testable"])[:8]:
        ref = _ref_donor_clustered_dml_cr2_pair(
            res_d2["gene_profiles"][int(res_d2["gene_idx"][k])],
            res_d2["peak_profiles"][int(res_d2["peak_idx"][k])],
            res_d2["W_effective"],
            res_d2["unit_donor_idx"],
            res_d2["unit_fold_ids"],
            grid,
        )
        assert abs(res_d2["beta"][k] - ref["beta"]) < 1e-12
        assert abs(res_d2["se_cr2"][k] - ref["se_cr2"]) < 1e-12
        assert abs(res_d2["df_bm"][k] - ref["df_bm"]) < 1e-12
        assert abs(res_d2["p_cr2"][k] - ref["p_cr2"]) < 1e-12
        assert 0.0 < float(res_d2["p_exact"][k]) <= 1.0
        assert float(res_d2["p_rand"][k]) == float(res_d2["p_exact"][k])

    # (1b-exact) Exact exhaustive P! donor permutation parity for P <= 8, W=None, auto_confounders=False
    sim_p6 = _make_paired_counts(rng, P=6, cells_per_donor=25, G=8, M=16, n_states=1)
    res_p6 = run_multiome_peak_gene_cr2(
        sim_p6["Y_rna"],
        sim_p6["Y_atac"],
        sim_p6["donor_ids"],
        sim_p6["gene_chrom"],
        sim_p6["gene_tss"],
        sim_p6["peak_chrom"],
        sim_p6["peak_start"],
        sim_p6["peak_end"],
        W=None,
        auto_confounders=False,
        n_bg_peaks=0,
    )
    assert res_p6["exact_method"] == "exact_perm"
    for k in np.flatnonzero(res_p6["testable"])[:4]:
        a_k = res_p6["peak_profiles"][int(res_p6["peak_idx"][k])]
        e_k = res_p6["gene_profiles"][int(res_p6["gene_idx"][k])]
        ac = a_k - float(np.mean(a_k))
        ec = e_k - float(np.mean(e_k))
        obs = abs(float(ac @ ec))
        tol = 1e-12 * max(float(np.linalg.norm(ac) * np.linalg.norm(ec)), obs)
        b_ge = sum(1 for perm in itertools.permutations(range(6)) if abs(float(ac[list(perm)] @ ec)) >= obs - tol)
        assert abs(float(res_p6["p_exact"][k]) - b_ge / 720.0) < 1e-12

    # (1c) Unbalanced multi-state (donor, cell_state) design strictly clustered at donor level!
    sim2 = _make_paired_counts(
        rng, P=10, cells_per_donor=12, G=16, M=32, n_states=3, unbalanced_drop=True
    )
    W_donor = rng.standard_normal((10, 1))  # Donor-level confounder automatically broadcast to units
    res2 = run_multiome_peak_gene_cr2(
        sim2["Y_rna"],
        sim2["Y_atac"],
        sim2["donor_ids"],
        sim2["gene_chrom"],
        sim2["gene_tss"],
        sim2["peak_chrom"],
        sim2["peak_start"],
        sim2["peak_end"],
        cell_states=sim2["cell_states"],
        W=W_donor,
        auto_confounders=True,
        gene_ids=sim2["gene_ids"],
        peak_ids=sim2["peak_ids"],
        ridge_grid=grid,
        n_bg_peaks=0,
        seed=11,
    )
    assert res2["n_donors"] == 10
    assert res2["n_units"] == 28  # 10*3 - 2 dropped donor-state pairs
    assert res2["n_cell_states"] == 3
    assert res2["exact_method"] == "exact_perm_unavailable_with_confounders"
    # Verify NO donor is ever split across folds
    for d in range(res2["n_donors"]):
        u_d = np.flatnonzero(res2["unit_donor_idx"] == d)
        assert np.unique(res2["unit_fold_ids"][u_d]).size == 1
    assert "cell_state_S1" in res2["W_col_names"] and "cell_state_S2" in res2["W_col_names"]

    for k in np.flatnonzero(res2["testable"])[:12]:
        m_idx = int(res2["peak_idx"][k])
        g_idx = int(res2["gene_idx"][k])
        ref = _ref_donor_clustered_dml_cr2_pair(
            res2["gene_profiles"][g_idx],
            res2["peak_profiles"][m_idx],
            res2["W_effective"],
            res2["unit_donor_idx"],
            res2["unit_fold_ids"],
            grid,
        )
        assert abs(res2["beta"][k] - ref["beta"]) < 1e-12
        assert abs(res2["se_cr2"][k] - ref["se_cr2"]) < 1e-12
        assert abs(res2["t_stat"][k] - ref["t_stat"]) < 1e-12
        assert abs(res2["df_bm"][k] - ref["df_bm"]) < 1e-12
        assert abs(res2["p_cr2"][k] - ref["p_cr2"]) < 1e-12
        assert abs(res2["p_spa"][k] - ref["p_spa"]) < 1e-12
        assert math.isnan(float(res2["p_exact"][k]))
        assert abs(float(res2["p_rand"][k]) - ref["p_spa"]) < 1e-12
        assert abs(float(np.sum(res2["evidence"].scores_soa[:, k])) - float(res2["beta"][k])) < 1e-12

    # (1d) P > 18 confounded branch uses calibrated SPA-CR2 with p_exact = NaN
    sim_big = _make_paired_counts(rng, P=21, cells_per_donor=8, G=12, M=24, n_states=1)
    res_big = run_multiome_peak_gene_cr2(
        sim_big["Y_rna"],
        sim_big["Y_atac"],
        sim_big["donor_ids"],
        sim_big["gene_chrom"],
        sim_big["gene_tss"],
        sim_big["peak_chrom"],
        sim_big["peak_start"],
        sim_big["peak_end"],
        n_bg_peaks=0,
    )
    assert res_big["exact_method"] == "exact_perm_unavailable_with_confounders"
    ok_big = np.flatnonzero(res_big["testable"])
    assert ok_big.size > 0
    assert np.all(np.isnan(res_big["p_exact"][ok_big]))
    assert np.all(np.isfinite(res_big["p_spa"][ok_big]))
    assert np.allclose(res_big["p_rand"][ok_big], res_big["p_spa"][ok_big], atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Pseudoreplication Killer Proof (10 donors x 500 cells/donor, Global Null)
# ---------------------------------------------------------------------------


def test_pseudoreplication_killer_and_confounder_control() -> None:
    """10 donors x 500 cells/donor with depth + cell-type-proportion confounding and ZERO cis effect.

    Cell-level Pearson correlation explodes (> 50% FPs), while run_multiome_peak_gene_cr2 holds
    0 BH FPs and calibrated nominal FPR; unmeasured trans confounding is flagged by bg_inflation_sd.
    """
    rng = np.random.default_rng(20260822)
    P = 10
    n_per_donor = 500
    N_cells = P * n_per_donor
    G = 80
    M = 160  # 2 cis peaks per gene across 4 chromosomes

    donor_ids = np.repeat(np.arange(P, dtype=np.int64), n_per_donor)
    # Strong donor-level cell-type composition shift orthogonal to library depth
    donor_prop = np.array([0.15, 0.85, 0.20, 0.80, 0.25, 0.75, 0.20, 0.80, 0.15, 0.85])
    cell_type_code = np.empty(N_cells, dtype=np.int64)
    for d in range(P):
        sl = slice(d * n_per_donor, (d + 1) * n_per_donor)
        cell_type_code[sl] = (rng.uniform(size=n_per_donor) < donor_prop[d]).astype(np.int64)
    cell_states = np.where(cell_type_code == 1, "T_cell", "Myeloid")

    # Strong shared donor-level & cell-level library depth factor (4x spread)
    donor_depth_lat = np.linspace(-0.7, 0.7, P)
    cell_rna_depth = np.exp(donor_depth_lat[donor_ids] + rng.normal(0.0, 0.40, size=N_cells))
    cell_atac_depth = np.exp(0.95 * donor_depth_lat[donor_ids] + rng.normal(0.0, 0.40, size=N_cells))

    # Realistic mixture of cell-type-differential (~60%) and housekeeping (~40%) genes/peaks
    gene_ct_eff = rng.choice([-1.1, 0.0, 1.1], size=G, p=[0.30, 0.40, 0.30])
    peak_ct_eff = rng.choice([-1.1, 0.0, 1.1], size=M, p=[0.30, 0.40, 0.30])
    # Independent donor random effects (ZERO true cis peak->gene coupling!)
    gene_donor_re = rng.normal(0.0, 0.35, size=(G, P))
    peak_donor_re = rng.normal(0.0, 0.35, size=(M, P))

    gene_base = rng.uniform(0.4, 1.8, size=G)
    peak_base = rng.uniform(0.3, 1.4, size=M)

    mu_rna = (
        gene_base[:, None]
        * cell_rna_depth[None, :]
        * np.exp(gene_ct_eff[:, None] * cell_type_code[None, :] + gene_donor_re[:, donor_ids])
    )
    mu_atac = (
        peak_base[:, None]
        * cell_atac_depth[None, :]
        * np.exp(peak_ct_eff[:, None] * cell_type_code[None, :] + peak_donor_re[:, donor_ids])
    )
    Y_rna = rng.poisson(mu_rna).astype(np.float64)
    Y_atac = rng.poisson(mu_atac).astype(np.float64)

    # 4 chromosomes, 20 genes/chr, 2 cis peaks per gene within +-50 kb
    n_chr = 4
    gene_chrom = np.array([f"chr{(g % n_chr) + 1}" for g in range(G)])
    gene_tss = np.array([(g // n_chr + 1) * 1_000_000.0 for g in range(G)])
    peak_chrom = np.repeat(gene_chrom, 2)
    peak_mid = np.repeat(gene_tss, 2) + np.tile([-30_000.0, 30_000.0], G)
    peak_start = peak_mid - 250.0
    peak_end = peak_mid + 250.0

    # Baseline: naive cell-level Pearson correlation (Signac/ArchR/FigR-style)
    cis = find_cis_peak_gene_pairs(gene_chrom, gene_tss, peak_chrom, peak_start, peak_end, window_bp=250_000)
    assert cis["n_pairs"] == M
    rna_log = np.log1p(Y_rna)
    atac_log = np.log1p(Y_atac)
    rna_c = rna_log - rna_log.mean(axis=1, keepdims=True)
    atac_c = atac_log - atac_log.mean(axis=1, keepdims=True)
    rna_n = np.linalg.norm(rna_c, axis=1)
    atac_n = np.linalg.norm(atac_c, axis=1)
    r_cell = np.einsum("ij,ij->i", atac_c[cis["peak_idx"]], rna_c[cis["gene_idx"]]) / (
        atac_n[cis["peak_idx"]] * rna_n[cis["gene_idx"]]
    )
    t_cell = r_cell * np.sqrt((N_cells - 2.0) / np.maximum(1.0 - r_cell * r_cell, 1e-12))
    p_cell = t_sf_two_sided(np.abs(t_cell), float(N_cells - 2))
    q_cell = bh_adjust(p_cell)
    cell_fp_rate = float(np.mean(q_cell <= 0.05))
    assert cell_fp_rate > 0.50, f"Expected naive cell-level Pearson to explode (>50% FPs), got {cell_fp_rate:.2%}"

    # QuickMAFFS Spec 08.2: (donor, cell_state) units strictly clustered at biological donor level!
    res_ms = run_multiome_peak_gene_cr2(
        Y_rna,
        Y_atac,
        donor_ids,
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        cell_states=cell_states,
        auto_confounders=True,
        n_bg_peaks=60,
        bg_seed=1,
    )
    ok_ms = res_ms["testable"]
    assert int(np.sum(ok_ms)) >= int(0.90 * M)
    n_bh_fp_ms = int(np.sum(res_ms["q_bh"][ok_ms] <= 0.05))
    n_by_fp_ms = int(np.sum(res_ms["q_by"][ok_ms] <= 0.05))
    nom_fpr_ms = float(np.mean(res_ms["p_cr2"][ok_ms] <= 0.05))
    assert n_bh_fp_ms == 0, f"Expected 0 BH FPs, got {n_bh_fp_ms}"
    assert n_by_fp_ms == 0, f"Expected 0 BY FPs, got {n_by_fp_ms}"
    assert nom_fpr_ms <= 0.10, f"Expected calibrated nominal FPR <= 0.10, got {nom_fpr_ms:.3f}"
    assert 0.65 <= res_ms["bg_inflation_sd_global"] <= 1.45

    # Donor-only pseudobulk with donor cell-type proportion passed in W ALSO holds 0 BH FPs
    res_donor_w = run_multiome_peak_gene_cr2(
        Y_rna,
        Y_atac,
        donor_ids,
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        W=donor_prop[:, None],
        auto_confounders=True,
        n_bg_peaks=40,
        bg_seed=2,
    )
    ok_dw = res_donor_w["testable"]
    assert int(np.sum(res_donor_w["q_bh"][ok_dw] <= 0.05)) == 0

    # Omitting BOTH cell_states and W leaves unmeasured trans cell-type proportion confounding:
    # verify trans-background diagnostic flags elevated dispersion AND p_trans_emp stays calibrated!
    res_unmeas = run_multiome_peak_gene_cr2(
        Y_rna,
        Y_atac,
        donor_ids,
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        W=None,
        cell_states=None,
        auto_confounders=True,
        n_bg_peaks=60,
        bg_seed=3,
    )
    ct_gene_mask = (gene_ct_eff[res_unmeas["gene_idx"]] != 0.0) & res_unmeas["testable"]
    bg_rms = np.sqrt(res_unmeas["bg_z_mean"] ** 2 + res_unmeas["bg_inflation_sd"] ** 2)
    assert float(np.nanmedian(bg_rms[ct_gene_mask])) > 1.25
    assert int(np.sum(res_unmeas["q_trans_bh"][res_unmeas["testable"]] <= 0.05)) == 0


# ---------------------------------------------------------------------------
# 3. True Cis Enhancer-Promoter & Silencer Recovery + Trans Background Matching
# ---------------------------------------------------------------------------


def test_true_cis_recovery_and_matched_trans_calibration() -> None:
    """Recover true cis enhancers/silencers while rejecting GC/depth-matched trans & decoy peaks."""
    rng = np.random.default_rng(20260823)
    P = 18
    n_per_donor = 80
    N_cells = P * n_per_donor
    n_chr = 6
    G = 60  # 10 genes/chr
    M_cis = 360  # 60 cis peaks/chr (6 peaks per gene locus; 360 cis pairs)
    M_bg = 2040  # Intergenic genome-wide ATAC peaks so every exact (GC, ATAC) stratum has >= 20 trans peaks
    M = M_cis + M_bg

    donor_ids = np.repeat(np.arange(P, dtype=np.int64), n_per_donor)
    gene_chrom = np.array([f"chr{(g % n_chr) + 1}" for g in range(G)])
    gene_tss = np.array([(g // n_chr + 1) * 1_000_000.0 for g in range(G)])
    peak_chrom_cis = np.repeat(gene_chrom, 6)
    peak_mid_cis = np.repeat(gene_tss, 6) + np.tile([-120_000.0, -60_000.0, -15_000.0, 15_000.0, 60_000.0, 120_000.0], G)
    peak_chrom_bg = np.array([f"chr{(m % n_chr) + 1}" for m in range(M_bg)])
    peak_mid_bg = np.full(M_bg, 50_000_000.0, dtype=np.float64)
    peak_chrom = np.concatenate([peak_chrom_cis, peak_chrom_bg])
    peak_mid = np.concatenate([peak_mid_cis, peak_mid_bg])
    peak_start = peak_mid - 250.0
    peak_end = peak_mid + 250.0
    peak_gc = rng.uniform(0.30, 0.72, size=M)

    # Donor-level depth & shared technical confounder W0
    w_tech = rng.standard_normal(P)
    rna_depth = np.exp(0.5 * w_tech + rng.normal(0.0, 0.25, size=P))
    atac_depth = np.exp(0.55 * w_tech + rng.normal(0.0, 0.25, size=P))

    # Peak accessibility donor latent factors (wide accessibility spread across peaks)
    peak_base = np.exp(rng.uniform(-0.3, 1.5, size=M))
    peak_lat = rng.normal(0.0, 0.75, size=(M, P))
    # Decoy peaks (m = 12, 18, 24) strongly driven ONLY by observed technical confounder w_tech
    decoy_genes = [2, 3, 4]
    decoy_peaks = [g * 6 for g in decoy_genes]
    for dp in decoy_peaks:
        peak_lat[dp] = 1.6 * w_tech + rng.normal(0.0, 0.35, size=P)

    gene_base = np.exp(rng.uniform(-0.5, 1.2, size=G))
    gene_lat = rng.normal(0.0, 0.18, size=(G, P))
    for dg in decoy_genes:
        gene_lat[dg] += 1.5 * w_tech

    # Plant 6 true activating cis enhancers (beta > 0) and 2 true repressive silencers (beta < 0)
    true_act = [(g * 6 + 2, g) for g in [6, 7, 8, 9, 10, 11]]
    true_rep = [(g * 6 + 3, g) for g in [12, 13]]
    for m_t, g_t in true_act:
        gene_lat[g_t] += 1.15 * peak_lat[m_t]
    for m_t, g_t in true_rep:
        gene_lat[g_t] -= 1.15 * peak_lat[m_t]

    mu_rna = gene_base[:, None] * rna_depth[None, donor_ids] * np.exp(gene_lat[:, donor_ids])
    mu_atac = peak_base[:, None] * atac_depth[None, donor_ids] * np.exp(peak_lat[:, donor_ids])
    Y_rna = rng.poisson(mu_rna).astype(np.float64)
    Y_atac = rng.poisson(mu_atac).astype(np.float64)

    res = run_multiome_peak_gene_cr2(
        Y_rna,
        Y_atac,
        donor_ids,
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        W=w_tech[:, None],
        peak_gc=peak_gc,
        n_bg_peaks=100,
        bg_seed=42,
        gene_ids=[f"G{g}" for g in range(G)],
        peak_ids=[f"P{m}" for m in range(M)],
    )

    pair_lookup = {(int(m), int(g)): k for k, (m, g) in enumerate(zip(res["peak_idx"], res["gene_idx"]))}

    # Verify all 6 activating enhancers and 2 repressive silencers recovered cleanly!
    for m_t, g_t in true_act:
        k = pair_lookup[(m_t, g_t)]
        assert res["testable"][k]
        assert res["beta"][k] > 0.5
        assert res["q_bh"][k] <= 0.05, f"Activating cis pair {(m_t, g_t)} missed q_bh={res['q_bh'][k]:.3e}"
        assert res["p_trans_emp"][k] <= 0.05, f"Activating cis pair missed p_trans_emp={res['p_trans_emp'][k]:.3e}"
        assert res["bg_n_used"][k] == res["bg_n_exact_stratum"][k] >= 20
    for m_t, g_t in true_rep:
        k = pair_lookup[(m_t, g_t)]
        assert res["testable"][k]
        assert res["beta"][k] < -0.5
        assert res["q_bh"][k] <= 0.05, f"Repressive cis pair {(m_t, g_t)} missed q_bh={res['q_bh'][k]:.3e}"
        assert res["p_trans_emp"][k] <= 0.05
        assert res["bg_n_used"][k] == res["bg_n_exact_stratum"][k] >= 20

    # Verify confounded technical decoy pairs are rejected!
    for dp, dg in zip(decoy_peaks, decoy_genes):
        k = pair_lookup[(dp, dg)]
        assert res["testable"][k]
        assert res["q_bh"][k] > 0.05, f"Confounded decoy {(dp, dg)} falsely called q_bh={res['q_bh'][k]:.3e}"

    # Verify global background inflation SD stays near 1.0 under clean null
    assert 0.75 <= res["bg_inflation_sd_global"] <= 1.30

    # Verify cis-pair results are bit-for-bit invariant to n_bg_peaks=0 vs 100
    res_nobg = run_multiome_peak_gene_cr2(
        Y_rna,
        Y_atac,
        donor_ids,
        gene_chrom,
        gene_tss,
        peak_chrom,
        peak_start,
        peak_end,
        W=w_tech[:, None],
        peak_gc=peak_gc,
        n_bg_peaks=0,
        gene_ids=[f"G{g}" for g in range(G)],
        peak_ids=[f"P{m}" for m in range(M)],
    )
    ok = res["testable"]
    assert np.array_equal(ok, res_nobg["testable"])
    assert np.max(np.abs(res["beta"][ok] - res_nobg["beta"][ok])) < 1e-14
    assert np.max(np.abs(res["p_cr2"][ok] - res_nobg["p_cr2"][ok])) < 1e-14


# ---------------------------------------------------------------------------
# 4. Sparse CSR Zero-Densification Parity, D3/D4 Guards, CRISPRi IUT & Layer 2 Receipt + R Replay
# ---------------------------------------------------------------------------


class _MinimalDuckCSR:
    """Minimal zero-SciPy duck-typed CSR without .toarray() or .tocsr()."""

    def __init__(self, csr: _SimpleCSR) -> None:
        self.data = csr.data
        self.indices = csr.indices
        self.indptr = csr.indptr
        self.shape = csr.shape
        self.format = "csr"


class _DuckAnnData:
    """Minimal AnnData-like wrapper storing (N_cells, F) CSR .X + .obs/.var."""

    def __init__(self, X_cells_by_feat: _SimpleCSR, obs: dict[str, Any], var_names: list[str]) -> None:
        self.X = X_cells_by_feat
        self.obs = obs
        self.var = {"names": var_names}
        self.var_names = var_names


def test_sparse_csr_parity_and_anndata_duck_typing() -> None:
    """_SimpleCSR, minimal duck-typed CSR (no .toarray), and AnnData match dense to < 1e-12."""
    rng = np.random.default_rng(20260824)
    sim = _make_paired_counts(rng, P=8, cells_per_donor=15, G=20, M=40, n_states=2)
    # Introduce NaN in 1 gene row and negative entry in 1 peak row to verify row isolation parity
    Y_rna = sim["Y_rna"].copy()
    Y_atac = sim["Y_atac"].copy()
    Y_rna[0, 5] = np.nan
    Y_atac[1, 3] = -2.0

    # Build CSR preserving NaN/negatives (use _dense_to_csr directly)
    rna_csr = _dense_to_csr(Y_rna)
    atac_csr = _dense_to_csr(Y_atac)
    rna_duck = _MinimalDuckCSR(rna_csr)
    atac_duck = _MinimalDuckCSR(atac_csr)
    rna_ad = _DuckAnnData(
        _dense_to_csr(Y_rna.T),
        {"donor": sim["donor_ids"], "state": sim["cell_states"]},
        sim["gene_ids"],
    )
    atac_ad = _DuckAnnData(
        _dense_to_csr(Y_atac.T),
        {"donor": sim["donor_ids"], "state": sim["cell_states"]},
        sim["peak_ids"],
    )

    kw = dict(
        gene_chrom=sim["gene_chrom"],
        gene_tss=sim["gene_tss"],
        peak_chrom=sim["peak_chrom"],
        peak_start=sim["peak_start"],
        peak_end=sim["peak_end"],
        gene_ids=sim["gene_ids"],
        peak_ids=sim["peak_ids"],
        n_bg_peaks=20,
        bg_seed=9,
    )
    r_dense = run_multiome_peak_gene_cr2(
        Y_rna, Y_atac, sim["donor_ids"], cell_states=sim["cell_states"], **kw
    )
    r_csr = run_multiome_peak_gene_cr2(
        rna_csr, atac_csr, sim["donor_ids"], cell_states=sim["cell_states"], **kw
    )
    r_duck = run_multiome_peak_gene_cr2(
        rna_duck, atac_duck, sim["donor_ids"], cell_states=sim["cell_states"], **kw
    )
    r_ad = run_multiome_peak_gene_cr2(
        rna_ad,
        atac_ad,
        "donor",
        cell_states="state",
        gene_chrom=sim["gene_chrom"],
        gene_tss=sim["gene_tss"],
        peak_chrom=sim["peak_chrom"],
        peak_start=sim["peak_start"],
        peak_end=sim["peak_end"],
        n_bg_peaks=20,
        bg_seed=9,
    )

    ok = r_dense["testable"]
    assert int(np.sum(ok)) > 0
    # Invalid gene 0 and invalid peak 1 rows are properly marked untestable
    g0_pairs = np.flatnonzero(r_dense["gene_idx"] == 0)
    p1_pairs = np.flatnonzero(r_dense["peak_idx"] == 1)
    assert np.all(~r_dense["testable"][g0_pairs])
    assert all(r_dense["untestable_reason"][k] == "invalid_gene_counts" for k in g0_pairs)
    assert np.all(~r_dense["testable"][p1_pairs])

    for label, r_sp in (("SimpleCSR", r_csr), ("MinimalDuckCSR", r_duck), ("AnnData", r_ad)):
        assert np.array_equal(r_sp["testable"], ok), f"{label} testable mismatch"
        assert r_sp["untestable_reason"] == r_dense["untestable_reason"], f"{label} reason mismatch"
        for field in ("beta", "se_cr2", "t_stat", "df_bm", "p_cr2", "p_exact", "p_spa", "p_trans_emp"):
            v_sp = r_sp[field][ok]
            v_dn = r_dense[field][ok]
            assert np.array_equal(np.isnan(v_sp), np.isnan(v_dn)), f"{label} {field} NaN mask mismatch"
            fin = np.isfinite(v_dn)
            if np.any(fin):
                err = float(np.max(np.abs(v_sp[fin] - v_dn[fin])))
                assert err < 1e-12, f"{label} {field} parity error {err:.3e}"


def test_wave0d_guards_and_cis_window_exactness() -> None:
    """Verify Wave 0D D3 exact confounding, D4 saturation, min_donors guard, and cis search parity."""
    rng = np.random.default_rng(20260825)

    # Cis-window exactness against brute-force O(G*M), including exact boundary |mid - tss| == window_bp
    G_c, M_c = 50, 200
    g_chr = np.array([f"chr{(g % 5) + 1}" for g in range(G_c)])
    g_tss = rng.integers(100_000, 2_000_000, size=G_c).astype(np.float64)
    p_chr = np.array([f"chr{(m % 5) + 1}" for m in range(M_c)])
    p_mid = rng.integers(0, 2_200_000, size=M_c).astype(np.float64)
    # Force exact boundary hit on gene 0, peak 0
    p_chr[0] = g_chr[0]
    p_mid[0] = g_tss[0] + 250_000.0
    p_start = p_mid - 200.0
    p_end = p_mid + 200.0

    fast = find_cis_peak_gene_pairs(g_chr, g_tss, p_chr, p_start, p_end, window_bp=250_000)
    brute = []
    for g in range(G_c):
        for m in range(M_c):
            if p_chr[m] == g_chr[g] and abs(p_mid[m] - g_tss[g]) <= 250_000.0:
                brute.append((g, m))
    brute.sort()
    fast_list = list(zip(fast["gene_idx"].tolist(), fast["peak_idx"].tolist()))
    assert fast_list == brute
    assert (0, 0) in fast_list

    # Wave 0D D3: exact peak collinearity with W -> neutralized as overlap_violation
    sim = _make_paired_counts(rng, P=10, cells_per_donor=10, G=8, M=8, n_states=1)
    # First get peak 0 profile to put exact copy in W
    r_pre = run_multiome_peak_gene_cr2(
        sim["Y_rna"], sim["Y_atac"], sim["donor_ids"],
        ["chr1"] * 8, np.zeros(8), ["chr1"] * 8, np.zeros(8), np.full(8, 100.0),
        auto_confounders=False, n_bg_peaks=0,
    )
    W_collin = r_pre["peak_profiles"][0][:, None]
    r_d3 = run_multiome_peak_gene_cr2(
        sim["Y_rna"], sim["Y_atac"], sim["donor_ids"],
        ["chr1"] * 8, np.zeros(8), ["chr1"] * 8, np.zeros(8), np.full(8, 100.0),
        W=W_collin, auto_confounders=False, n_bg_peaks=0,
    )
    p0_mask = r_d3["peak_idx"] == 0
    assert np.all(~r_d3["testable"][p0_mask])
    assert all(r_d3["untestable_reason"][k] == "overlap_violation" for k in np.flatnonzero(p0_mask))

    # Wave 0D D4: exact deterministic linear relationship Y_rna[0] == Y_atac[0] -> numerically_saturated
    Y_det = sim["Y_atac"].copy()
    r_d4 = run_multiome_peak_gene_cr2(
        Y_det, Y_det, sim["donor_ids"],
        ["chr1"] * 8, np.arange(8) * 1_000_000.0,
        ["chr1"] * 8, np.arange(8) * 1_000_000.0 - 10.0, np.arange(8) * 1_000_000.0 + 10.0,
        window_bp=1000, auto_confounders=False, n_bg_peaks=0,
    )
    assert r_d4["n_pairs"] == 8
    assert np.all(~r_d4["testable"])
    assert all(r == "numerically_saturated" for r in r_d4["untestable_reason"])

    # min_donors guard (P=4 < 6 -> cleanly neutralized)
    sim_small = _make_paired_counts(rng, P=4, cells_per_donor=10, G=6, M=6, n_states=1)
    r_sm = run_multiome_peak_gene_cr2(
        sim_small["Y_rna"], sim_small["Y_atac"], sim_small["donor_ids"],
        ["chr1"] * 6, np.zeros(6), ["chr1"] * 6, np.zeros(6), np.full(6, 100.0),
        n_bg_peaks=0,
    )
    assert r_sm["n_testable"] == 0
    assert all(r == "insufficient_donors" for r in r_sm["untestable_reason"])


def test_crispri_triangulation_and_layer2_receipt_with_live_r_replay() -> None:
    """Verify CRISPRi directional concordance + IUT and Layer 2 Python + Base-R receipt replay."""
    rng = np.random.default_rng(20260826)
    P = 10
    n_per_donor = 40
    N_cells = P * n_per_donor
    donor_ids = np.repeat([f"Donor_{d:02d}" for d in range(P)], n_per_donor)
    d_idx = np.repeat(np.arange(P), n_per_donor)

    G, M = 10, 10
    gene_ids = [f"GENE{g}" for g in range(G)]
    peak_ids = [f"ENH{m}" for m in range(M)]
    chrom = ["chr1"] * 5 + ["chr2"] * 5
    tss = np.array([100_000.0 * (i + 1) for i in range(G)])

    peak_lat = rng.normal(0.0, 0.9, size=(M, P))
    gene_lat = rng.normal(0.0, 0.2, size=(G, P))
    # Pair 0 (ENH0->GENE0): strong activating enhancer (beta > 0)
    gene_lat[0] += 1.4 * peak_lat[0]
    # Pair 1 (ENH1->GENE1): strong repressive silencer (beta < 0)
    gene_lat[1] -= 1.4 * peak_lat[1]
    # Pair 2 (ENH2->GENE2): strong activating enhancer (beta > 0), will get DISCORDANT CRISPRi
    gene_lat[2] += 1.4 * peak_lat[2]

    Y_atac = rng.poisson(2.0 * np.exp(peak_lat[:, d_idx])).astype(np.float64)
    Y_rna = rng.poisson(3.0 * np.exp(gene_lat[:, d_idx])).astype(np.float64)

    perturb_effects = {
        "ENH0": {"GENE0": (-1.15, 2.5e-4)},  # Concordant activating enhancer (beta > 0, lfc < 0)
        "ENH1": {"GENE1": (+0.95, 8.0e-4)},  # Concordant repressive silencer (beta < 0, lfc > 0)
        "ENH2": {"GENE2": (+0.80, 1.0e-4)},  # DISCORDANT (beta > 0, lfc > 0) -> p_iut_causal = 1.0
    }

    res = run_multiome_peak_gene_cr2(
        Y_rna,
        Y_atac,
        donor_ids,
        chrom,
        tss,
        chrom,
        tss - 250.0,
        tss + 250.0,
        window_bp=5_000,
        gene_ids=gene_ids,
        peak_ids=peak_ids,
        perturb_effects=perturb_effects,
        n_bg_peaks=5,
        bg_seed=0,
    )
    assert res["n_pairs"] == 10

    # Check CRISPRi triangulation math
    k0 = res["pair_ids"].index("ENH0->GENE0")
    k1 = res["pair_ids"].index("ENH1->GENE1")
    k2 = res["pair_ids"].index("ENH2->GENE2")
    k3 = res["pair_ids"].index("ENH3->GENE3")

    assert res["beta"][k0] > 0.5 and res["crispri_tested"][k0] and res["crispri_concordant"][k0]
    assert abs(res["p_iut_causal"][k0] - max(float(res["p_cr2"][k0]), 2.5e-4)) < 1e-15

    assert res["beta"][k1] < -0.5 and res["crispri_tested"][k1] and res["crispri_concordant"][k1]
    assert abs(res["p_iut_causal"][k1] - max(float(res["p_cr2"][k1]), 8.0e-4)) < 1e-15

    assert res["beta"][k2] > 0.5 and res["crispri_tested"][k2] and (not res["crispri_concordant"][k2])
    assert res["p_iut_causal"][k2] == 1.0

    assert (not res["crispri_tested"][k3]) and math.isnan(float(res["p_iut_causal"][k3]))

    # Layer 2 FeatureMathReceipt by index, string, and (peak, gene) tuple (confounded -> cr2 receipt)
    assert res["exact_method"] == "exact_perm_unavailable_with_confounders"
    assert math.isnan(float(res["p_exact"][k0]))
    rec_idx = generate_multiome_pair_receipt(res, k0)
    rec_str = generate_multiome_pair_receipt(res, "ENH0->GENE0")
    rec_tup = generate_multiome_pair_receipt(res, ("ENH0", "GENE0"))
    assert rec_idx.to_json() == rec_str.to_json() == rec_tup.to_json()
    assert rec_idx.modality == "multiome_peak_gene"
    assert rec_idx.design_type == "cr2"
    assert abs(rec_idx.effect - float(res["beta"][k0])) < 1e-14
    assert abs(rec_idx.p_param - float(res["p_cr2"][k0])) < 1e-14
    assert abs(rec_idx.p_spa - float(res["p_spa"][k0])) < 1e-14
    assert any("exact_perm_unavailable_with_confounders" in w for w in rec_idx.warnings)
    assert "ENH0->GENE0" in rec_idx.to_markdown()

    # Isolated zero-quickmaffs, zero-scipy Python replay verification
    rep = verify_receipt_replay(rec_idx)
    assert rep["verified"] is True

    # Live Base-R replay verification via Rscript --vanilla
    rscript = _find_rscript()
    if rscript is not None:
        proc = subprocess.run(
            [rscript, "--vanilla", "-"],
            input=rec_idx.replay_r + "\n",
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = proc.stdout.strip()
        m_stat = re.search(r"stat=([^\s]+)", out)
        m_b = re.search(r"b=(\d+)/(\d+)", out)
        m_pex = re.search(r"p_exact=([^\s]+)", out)
        m_pspa = re.search(r"p_spa=([^\s]+)", out)
        assert m_stat and m_b and m_pex and m_pspa, f"Unexpected R replay output: {out!r}"
        assert abs(float(m_stat.group(1)) - rec_idx.score_stat) < 1e-9
        assert int(m_b.group(1)) == rec_idx.b_strict + rec_idx.b_tie
        assert int(m_b.group(2)) == rec_idx.n_total
        assert abs(float(m_pex.group(1)) - rec_idx.p_exact) < 1e-10
        assert abs(float(m_pspa.group(1)) - rec_idx.p_spa) < 1e-9


def test_zero_scipy_subprocess_isolation() -> None:
    """Importing and running multiome in a fresh subprocess with scipy blocked succeeds."""
    code = (
        "import sys, numpy as np; "
        "sys.modules['scipy'] = None; "
        "from quickmaffs.plugins.multiome import run_multiome_peak_gene_cr2, generate_multiome_pair_receipt; "
        "from quickmaffs.receipts import verify_receipt_replay; "
        "rng = np.random.default_rng(0); "
        "P = 8; d = np.repeat(np.arange(P), 5); "
        "Yr = rng.poisson(4.0, size=(6, 40)).astype(float); "
        "Ya = rng.poisson(3.0, size=(6, 40)).astype(float); "
        "r = run_multiome_peak_gene_cr2(Yr, Ya, d, ['chr1']*6, np.zeros(6), ['chr1']*6, np.zeros(6), np.full(6, 50.0), n_bg_peaks=0); "
        "rec = generate_multiome_pair_receipt(r, 0); "
        "assert verify_receipt_replay(rec)['verified']; "
        "assert sys.modules.get('scipy') is None; "
        "print('ZERO_SCIPY_MULTIOME_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "ZERO_SCIPY_MULTIOME_OK" in proc.stdout


def test_codex_astra_math_and_edgecase_hardening() -> None:
    """Dedicated regressions for every mathematical and edge-case finding from Codex Astra QA."""
    rng = np.random.default_rng(20260829)

    # Finding 1: Custom imbalanced fold_ids with W present neutralized per Wave 0D D2
    P_f = 8
    f_imb = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    v_imb = np.where(f_imb == 1, 16.0, 4.0)
    w_imb = np.tile([-1.0, 1.0], 4)
    y_imb = np.array([8.0, 2.0, 8.0, 2.0, 2.0, 8.0, 2.0, 8.0])
    r_imb = run_multiome_peak_gene_cr2(
        np.vstack([y_imb, 20.0 - y_imb]),
        np.vstack([v_imb, 20.0 - v_imb]),
        np.arange(P_f),
        ["chr1", "chr4"], [0.0, 0.0],
        ["chr1", "chr3"], [0.0, 0.0], [0.0, 0.0],
        W=w_imb, auto_confounders=False, fold_ids=f_imb, n_bg_peaks=0,
    )
    assert not bool(r_imb["testable"][0])
    assert r_imb["untestable_reason"][0] == "imbalanced_fold_assignment"

    # Finding 3: D3 rejects saturated nuisance W whose centered rank == U - 1 (span([1, W]) == R^U)
    y_sat = np.array([1.0, 4.0, 6.0, 2.0, 8.0, 3.0, 5.0])
    a_sat = np.array([5.0, 6.0, 10.0, 8.0, 17.0, 4.0, 6.0])
    r_sat = run_multiome_peak_gene_cr2(
        np.vstack([y_sat, 20.0 - y_sat]),
        np.vstack([a_sat, 20.0 - a_sat]),
        np.arange(7),
        ["chr1", "chr4"], [0.0, 0.0],
        ["chr1", "chr3"], [0.0, 0.0], [0.0, 0.0],
        W=np.eye(7)[:, 1:], auto_confounders=False, fold_ids=[0, 0, 0, 1, 1, 1, 1], n_bg_peaks=0,
    )
    assert not bool(r_sat["testable"][0])
    assert r_sat["untestable_reason"][0] == "overlap_violation"

    # Finding 4: Training-fold support checks biological donors (1 donor x 3 states != sufficient fold!)
    don_4 = np.repeat(np.arange(6), 3)
    st_4 = np.tile(["S0", "S1", "S2"], 6)
    Y_r4 = rng.poisson(5.0, size=(3, 18)).astype(np.float64)
    Y_a4 = rng.poisson(5.0, size=(3, 18)).astype(np.float64)
    r_f4 = run_multiome_peak_gene_cr2(
        Y_r4, Y_a4, don_4, ["chr1"] * 3, [0.0] * 3, ["chr1"] * 3, [0.0] * 3, [10.0] * 3,
        cell_states=st_4, W=np.arange(6, dtype=float), auto_confounders=False,
        fold_ids=[0, 0, 0, 0, 0, 1], n_bg_peaks=0,
    )
    assert r_f4["n_testable"] == 0
    assert all(reason == "insufficient_fold_support" for reason in r_f4["untestable_reason"])

    # Finding 5: Constant covariate W=ones(7) triggers exact same D2 bypass as W=None
    r_wnone = run_multiome_peak_gene_cr2(
        np.vstack([y_sat, 20.0 - y_sat]),
        np.vstack([a_sat, 20.0 - a_sat]),
        np.arange(7),
        ["chr1", "chr4"], [0.0, 0.0],
        ["chr1", "chr3"], [0.0, 0.0], [0.0, 0.0],
        W=None, auto_confounders=False, fold_ids=[0, 0, 0, 1, 1, 1, 1], n_bg_peaks=0,
    )
    r_wconst = run_multiome_peak_gene_cr2(
        np.vstack([y_sat, 20.0 - y_sat]),
        np.vstack([a_sat, 20.0 - a_sat]),
        np.arange(7),
        ["chr1", "chr4"], [0.0, 0.0],
        ["chr1", "chr3"], [0.0, 0.0], [0.0, 0.0],
        W=np.ones(7), auto_confounders=False, fold_ids=[0, 0, 0, 1, 1, 1, 1], n_bg_peaks=0,
    )
    assert r_wconst["W_effective"].shape == (7, 0)
    assert abs(float(r_wnone["beta"][0]) - float(r_wconst["beta"][0])) < 1e-15

    # Finding 8: Empty zero-depth libraries do NOT satisfy min_donors=6 (only 3 nonempty donors)
    a_emp = np.zeros((2, 8))
    y_emp = np.zeros((2, 8))
    a_emp[:, :3] = [[5.0, 8.0, 9.0], [15.0, 12.0, 11.0]]
    y_emp[:, :3] = [[8.0, 3.0, 9.0], [12.0, 17.0, 11.0]]
    r_emp = run_multiome_peak_gene_cr2(
        y_emp, a_emp, np.arange(8),
        ["chr1", "chr2"], [0.0, 0.0], ["chr1", "chr3"], [0.0, 0.0], [0.0, 0.0],
        n_bg_peaks=0,
    )
    assert r_emp["n_nonempty_donors"] == 3
    assert r_emp["n_testable"] == 0
    assert r_emp["untestable_reason"][0] == "insufficient_donors"

    # Finding 9: Extreme leverage Bell-McCaffrey df maintains < 1e-12 precision at h_max=0.9999937
    a_ext = np.array([1.0, 0.0, 0.0006, 0.0012, 0.0018, 0.0024, 0.003], dtype=np.float64)
    a_ext -= a_ext.mean()
    P_ext = a_ext.size
    geom_ext = _precompute_peak_cr2_geometry(
        a_ext[None, :], a_ext[None, :], np.empty((P_ext, 0)),
        np.arange(P_ext, dtype=np.int64), np.ones(P_ext), True,
        basis_mode="linear", min_overlap_ratio=0.01, max_leverage=0.9999999,
    )
    J_ext = float(a_ext @ a_ext)
    h_ext = (1.0 / P_ext) + (a_ext * a_ext) / J_ext
    X2 = np.column_stack([np.ones(P_ext), a_ext])
    M2 = np.eye(P_ext) - X2 @ np.linalg.solve(X2.T @ X2, X2.T)
    aw = a_ext / (J_ext * np.sqrt(1.0 - h_ext))
    B_ref = np.outer(aw, aw) * M2
    df_ext_ref = (float(np.trace(B_ref)) ** 2) / float(np.sum(B_ref * B_ref))
    assert abs(float(geom_ext["df_bm"][0]) - df_ext_ref) < 1e-12

    # Finding 10: Per-pair independent trans RNG (toggling pair 0 testability never alters pair 1!)
    P10 = 10
    Y_r10 = np.vstack([
        rng.poisson(6.0, size=(1, P10)),
        rng.poisson(6.0, size=(1, P10)),
        np.full((1, P10), 20.0),
    ]).astype(np.float64)
    Y_r10[2] = 40.0 - Y_r10[0] - Y_r10[1]  # Fix library total per donor to 40
    Y_a10 = rng.poisson(6.0, size=(32, P10)).astype(np.float64)
    p_chr10 = ["chr1", "chr2"] + ["chr3"] * 30
    p_pos10 = [0.0, 0.0] + [0.0] * 30
    r_both = run_multiome_peak_gene_cr2(
        Y_r10, Y_a10, np.arange(P10),
        ["chr1", "chr2", "chr4"], [0.0, 0.0, 0.0], p_chr10, p_pos10, p_pos10,
        n_bg_peaks=4, bg_seed=0, auto_confounders=False,
    )
    Y_r10_alt = Y_r10.copy()
    Y_r10_alt[0, :] = 6.0  # Zero variance on gene 0 -> pair 0 untestable; keep donor RNA total fixed at 40!
    Y_r10_alt[2] = 40.0 - Y_r10_alt[0] - Y_r10_alt[1]
    r_one = run_multiome_peak_gene_cr2(
        Y_r10_alt, Y_a10, np.arange(P10),
        ["chr1", "chr2", "chr4"], [0.0, 0.0, 0.0], p_chr10, p_pos10, p_pos10,
        n_bg_peaks=4, bg_seed=0, auto_confounders=False,
    )
    assert bool(r_both["testable"][0]) and (not bool(r_one["testable"][0])) and bool(r_one["testable"][1])
    assert r_both["bg_n_exact_stratum"][1] >= 1 and r_both["bg_n_used"][1] == r_both["bg_n_exact_stratum"][1]
    assert math.isfinite(float(r_both["p_trans_emp"][1]))
    assert r_both["p_trans_emp"][1] == r_one["p_trans_emp"][1]
    assert r_both["bg_mean_t"][1] == r_one["bg_mean_t"][1]
    assert r_both["bg_n_exact_stratum"][1] == r_one["bg_n_exact_stratum"][1]

    # Finding 13: Paired AnnData with mismatched cell barcodes raises ValueError
    class _BCAnnData(_DuckAnnData):
        def __init__(self, X_c, obs, var_names, obs_names):
            super().__init__(X_c, obs, var_names)
            self.obs_names = obs_names

    X_small = _dense_to_csr(np.ones((6, 2), dtype=np.float64))
    ad_r = _BCAnnData(X_small, {"donor": np.arange(6)}, ["G0", "G1"], ["c0", "c1", "c2", "c3", "c4", "c5"])
    ad_a = _BCAnnData(X_small, {"donor": np.arange(6)}, ["P0", "P1"], ["c1", "c0", "c2", "c3", "c4", "c5"])
    with pytest.raises(ValueError, match="mismatched cell barcode"):
        run_multiome_peak_gene_cr2(
            ad_r, ad_a, "donor", ["chr1", "chr1"], [0.0, 0.0], ["chr1", "chr1"], [0.0, 0.0], [10.0, 10.0]
        )

    # Finding 14: Malformed AnnData CSR (non-monotonic indptr, float indices, short arrays) raises ValueError
    class _BadCSR:
        def __init__(self, data, indices, indptr, shape):
            self.data = np.asarray(data)
            self.indices = np.asarray(indices)
            self.indptr = np.asarray(indptr)
            self.shape = shape
            self.format = "csr"

    for bad_csr in (
        _BadCSR([6.0], [0], [0, 1, 0], (2, 1)),         # non-monotonic indptr
        _BadCSR([6.0], [-0.5], [0, 1, 1], (2, 1)),      # float indices
        _BadCSR([6.0], [0], [0, 1, 2], (2, 1)),         # indices/data shorter than indptr[-1]
    ):
        ad_bad = _DuckAnnData(bad_csr, {"donor": [0, 1]}, ["G0"])
        with pytest.raises(ValueError):
            run_multiome_peak_gene_cr2(
                ad_bad, ad_bad, "donor", ["chr1"], [0.0], ["chr1"], [0.0], [10.0], min_donors=3
            )

    # Finding 15: Subnormal positive pseudocount yields finite profiles (no ratio underflow to -inf)
    r_sub = run_multiome_peak_gene_cr2(
        np.tile([[0.0, 4.0], [4.0, 0.0]], (1, 4)),
        np.tile([[1.0, 3.0], [3.0, 1.0]], (1, 4)),
        np.arange(8),
        ["chr1", "chr2"], [0.0, 0.0], ["chr1", "chr2"], [0.0, 0.0], [0.0, 0.0],
        pseudocount=float(np.nextafter(0.0, 1.0)), auto_confounders=False, n_bg_peaks=0,
    )
    assert np.all(np.isfinite(r_sub["gene_profiles"]))

    # Finding 16: Tuple lookup in generate_multiome_pair_receipt is delimiter-collision-free
    Y_c16 = rng.poisson(5.0, size=(2, 8)).astype(np.float64)
    A_c16 = rng.poisson(5.0, size=(2, 8)).astype(np.float64)
    r_c16 = run_multiome_peak_gene_cr2(
        Y_c16, A_c16, np.arange(8),
        ["chr1", "chr2"], [0.0, 0.0], ["chr1", "chr2"], [0.0, 0.0], [0.0, 0.0],
        peak_ids=["a->b", "a"], gene_ids=["c", "b->c"],
        auto_confounders=False, n_bg_peaks=0,
    )
    rec0 = generate_multiome_pair_receipt(r_c16, ("a->b", "c"))
    rec1 = generate_multiome_pair_receipt(r_c16, ("a", "b->c"))
    assert abs(rec0.effect - float(r_c16["beta"][0])) < 1e-14
    assert abs(rec1.effect - float(r_c16["beta"][1])) < 1e-14
    assert abs(rec0.effect - rec1.effect) > 1e-6


def test_astra63_v5_signoff_findings_3_4_5() -> None:
    """Dedicated regressions for GPT-6.3 Astra v5.0 Sign-Off Findings #3, #4, and #5."""
    # -----------------------------------------------------------------------
    # Finding #3: Exact donor permutation calibration (6-donor C(6,3)=20 counterexample)
    # -----------------------------------------------------------------------
    rna_row = np.array([20.0, 21.0, 22.0, 80.0, 81.0, 82.0], dtype=np.float64)
    Y_rna3 = np.vstack([rna_row, 1000.0 - rna_row])

    for auto_conf in (False, True):
        p_exact_20 = []
        for comb in itertools.combinations(range(6), 3):
            atac_row = np.full(6, 20.0, dtype=np.float64)
            atac_row[list(comb)] = 80.0
            Y_atac3 = np.vstack([atac_row, 1000.0 - atac_row])
            r3 = run_multiome_peak_gene_cr2(
                Y_rna3,
                Y_atac3,
                np.arange(6),
                ["chr1", "chr2"],
                [0.0, 0.0],
                ["chr1", "chr3"],
                [0.0, 0.0],
                [10.0, 10.0],
                auto_confounders=auto_conf,
                n_bg_peaks=0,
            )
            assert bool(r3["testable"][0])
            assert r3["exact_method"] == "exact_perm_2arm"
            p_exact_20.append(float(r3["p_exact"][0]))
            if not auto_conf and comb == (3, 4, 5):
                # Receipt emits exact two-arm donor permutation replay matching 2/20 = 0.10
                rec3 = generate_multiome_pair_receipt(r3, 0)
                assert rec3.design_type == "two_arm"
                assert rec3.n_total == 20
                assert rec3.b_strict + rec3.b_tie == 2
                assert abs(rec3.p_exact - 0.10) < 1e-14
                assert abs(rec3.p_exact - float(r3["p_exact"][0])) < 1e-14
                assert verify_receipt_replay(rec3)["verified"] is True
                rscript = _find_rscript()
                if rscript is not None:
                    proc = subprocess.run(
                        [rscript, "--vanilla", "-e", rec3.replay_r],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    out_r = proc.stdout.strip()
                    mb = re.search(r"b=(\d+)/(\d+)", out_r)
                    mp = re.search(r"p_exact=([^\s]+)", out_r)
                    assert mb and mp, f"Unexpected two-arm R replay output: {out_r!r}"
                    assert int(mb.group(1)) == 2 and int(mb.group(2)) == 20
                    assert abs(float(mp.group(1)) - 0.10) < 1e-10

        p_arr = np.asarray(p_exact_20, dtype=np.float64)
        assert float(np.min(p_arr)) >= 2.0 / 20.0 - 1e-12
        assert float(np.mean(p_arr <= 0.05)) == 0.0
        for alpha_chk in (0.05, 0.10, 0.20, 0.50):
            assert float(np.mean(p_arr <= alpha_chk)) <= alpha_chk + 1e-12

    # Continuous P=6 exact P!=720 permutation is also strictly super-uniform
    a_cont6 = np.array([10.0, 22.0, 35.0, 55.0, 70.0, 95.0], dtype=np.float64)
    e_cont6 = np.array([15.0, 25.0, 31.0, 60.0, 72.0, 90.0], dtype=np.float64)
    Y_rc6 = np.vstack([e_cont6, 500.0 - e_cont6])
    p_cont_all = []
    for perm in itertools.permutations(range(6)):
        ap = a_cont6[list(perm)]
        r_c6 = run_multiome_peak_gene_cr2(
            Y_rc6,
            np.vstack([ap, 500.0 - ap]),
            np.arange(6),
            ["chr1", "chr2"],
            [0.0, 0.0],
            ["chr1", "chr3"],
            [0.0, 0.0],
            [10.0, 10.0],
            auto_confounders=False,
            n_bg_peaks=0,
        )
        assert r_c6["exact_method"] == "exact_perm"
        p_cont_all.append(float(r_c6["p_exact"][0]))
    p_cont_arr = np.asarray(p_cont_all, dtype=np.float64)
    for alpha_chk in (0.01, 0.05, 0.10, 0.25):
        assert float(np.mean(p_cont_arr <= alpha_chk)) <= alpha_chk + 1e-12

    # Confounded design returns p_exact = NaN with clear exact_method while retaining p_cr2 & p_spa
    r3_conf = run_multiome_peak_gene_cr2(
        Y_rna3,
        np.vstack([np.array([20.0, 20.0, 20.0, 80.0, 80.0, 80.0]), np.array([980.0, 980.0, 980.0, 920.0, 920.0, 920.0])]),
        np.arange(6),
        ["chr1", "chr2"],
        [0.0, 0.0],
        ["chr1", "chr3"],
        [0.0, 0.0],
        [10.0, 10.0],
        W=np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0])[:, None],
        auto_confounders=False,
        n_bg_peaks=0,
    )
    assert bool(r3_conf["testable"][0])
    assert r3_conf["exact_method"] == "exact_perm_unavailable_with_confounders"
    assert math.isnan(float(r3_conf["p_exact"][0]))
    assert math.isfinite(float(r3_conf["p_cr2"][0])) and math.isfinite(float(r3_conf["p_spa"][0]))
    assert float(r3_conf["p_rand"][0]) == float(r3_conf["p_spa"][0])

    # -----------------------------------------------------------------------
    # Finding #4: Empty multiome libraries excluded BEFORE normalization/profiling/CR2
    # -----------------------------------------------------------------------
    a8 = np.array([49.0, 49.0, 51.0, 51.0, 49.0, 49.0, 51.0, 51.0], dtype=np.float64)
    r8 = np.array([49.0, 51.0, 49.0, 51.0, 49.0, 51.0, 49.0, 51.0], dtype=np.float64)
    Ya8 = np.vstack([a8, 100.0 - a8])
    Yr8 = np.vstack([r8, 100.0 - r8])

    res4_orig = run_multiome_peak_gene_cr2(
        Yr8,
        Ya8,
        np.arange(8),
        ["chr1", "chr2"],
        [0.0, 0.0],
        ["chr1", "chr3"],
        [0.0, 0.0],
        [10.0, 10.0],
        auto_confounders=False,
        n_bg_peaks=0,
    )
    res4_empty8 = run_multiome_peak_gene_cr2(
        np.hstack([Yr8, np.zeros((2, 8), dtype=np.float64)]),
        np.hstack([Ya8, np.zeros((2, 8), dtype=np.float64)]),
        np.arange(16),
        ["chr1", "chr2"],
        [0.0, 0.0],
        ["chr1", "chr3"],
        [0.0, 0.0],
        [10.0, 10.0],
        auto_confounders=False,
        n_bg_peaks=0,
    )
    assert res4_orig["n_donors"] == 8 and res4_empty8["n_donors"] == 8
    assert res4_empty8["n_empty_units_dropped"] == 8
    assert abs(float(res4_orig["beta"][0])) < 1e-14
    assert abs(float(res4_orig["df_bm"][0]) - 6.0) < 1e-12
    assert abs(float(res4_orig["p_cr2"][0]) - 1.0) < 1e-12
    assert abs(float(res4_empty8["beta"][0]) - float(res4_orig["beta"][0])) < 1e-15
    assert abs(float(res4_empty8["df_bm"][0]) - float(res4_orig["df_bm"][0])) < 1e-15
    assert abs(float(res4_empty8["p_cr2"][0]) - float(res4_orig["p_cr2"][0])) < 1e-15

    # Half-empty paired units (rna_lib > 0 with atac_lib == 0, or vice versa) are also excluded
    Yr_half = np.hstack([Yr8, [[50.0, 0.0], [50.0, 0.0]]])
    Ya_half = np.hstack([Ya8, [[0.0, 50.0], [0.0, 50.0]]])
    res4_half = run_multiome_peak_gene_cr2(
        Yr_half,
        Ya_half,
        np.arange(10),
        ["chr1", "chr2"],
        [0.0, 0.0],
        ["chr1", "chr3"],
        [0.0, 0.0],
        [10.0, 10.0],
        auto_confounders=False,
        n_bg_peaks=0,
    )
    assert res4_half["n_donors"] == 8 and res4_half["n_empty_units_dropped"] == 2
    assert abs(float(res4_half["beta"][0])) < 1e-14
    assert abs(float(res4_half["df_bm"][0]) - 6.0) < 1e-12
    assert abs(float(res4_half["p_cr2"][0]) - 1.0) < 1e-12

    # -----------------------------------------------------------------------
    # Finding #5: Strictly exact-stratum trans calibration (no unmatched dilution)
    # -----------------------------------------------------------------------
    rng5 = np.random.default_rng(20260505)
    P5 = 12
    base_sig = np.linspace(10.0, 90.0, P5)
    Y_r5 = np.vstack([base_sig, 200.0 - base_sig])
    a_cis = base_sig.copy()
    a_unm = rng5.poisson(20.0, size=(99, P5)).astype(np.float64)
    Y_a5 = np.vstack([a_cis[None, :], a_cis[None, :], a_unm])
    comp_a = 5000.0 - np.sum(Y_a5, axis=0)
    Y_a5 = np.vstack([Y_a5, comp_a[None, :]])
    p_chr5 = ["chr1"] + ["chr2"] * 100 + ["chr3"]
    p_gc5 = np.array([0.8, 0.8] + [0.2] * 99 + [0.2], dtype=np.float64)

    res5_bg1 = run_multiome_peak_gene_cr2(
        Y_r5,
        Y_a5,
        np.arange(P5),
        ["chr1", "chr4"],
        [0.0, 0.0],
        p_chr5,
        np.zeros(102),
        np.full(102, 10.0),
        peak_gc=p_gc5,
        n_bg_peaks=1,
        bg_seed=0,
        auto_confounders=False,
    )
    res5_bg100 = run_multiome_peak_gene_cr2(
        Y_r5,
        Y_a5,
        np.arange(P5),
        ["chr1", "chr4"],
        [0.0, 0.0],
        p_chr5,
        np.zeros(102),
        np.full(102, 10.0),
        peak_gc=p_gc5,
        n_bg_peaks=100,
        bg_seed=0,
        auto_confounders=False,
    )
    assert int(res5_bg1["bg_n_exact_stratum"][0]) == 1 and int(res5_bg1["bg_n_used"][0]) == 1
    assert int(res5_bg100["bg_n_exact_stratum"][0]) == 1 and int(res5_bg100["bg_n_used"][0]) == 1
    assert abs(float(res5_bg1["p_trans_emp"][0]) - 1.0) < 1e-15
    assert abs(float(res5_bg100["p_trans_emp"][0]) - 1.0) < 1e-15

    # Zero exact-stratum trans peaks (remove the 1 matched trans peak) -> p_trans_emp = NaN!
    Y_a5_zero = np.delete(Y_a5, 1, axis=0)
    p_chr5_zero = ["chr1"] + ["chr2"] * 99 + ["chr3"]
    p_gc5_zero = np.delete(p_gc5, 1)
    res5_zero = run_multiome_peak_gene_cr2(
        Y_r5,
        Y_a5_zero,
        np.arange(P5),
        ["chr1", "chr4"],
        [0.0, 0.0],
        p_chr5_zero,
        np.zeros(101),
        np.full(101, 10.0),
        peak_gc=p_gc5_zero,
        n_bg_peaks=100,
        bg_seed=0,
        auto_confounders=False,
    )
    assert int(res5_zero["bg_n_exact_stratum"][0]) == 0 and int(res5_zero["bg_n_used"][0]) == 0
    assert math.isnan(float(res5_zero["p_trans_emp"][0]))


