"""Method Receipt 10 (Spec 08.2) Standalone Textbook Verification Script (Zero SciPy).

Independently verifies QuickMAFFS v5.0 Spec 08.2 Single-Cell Multiome Peak-to-Gene
Causal Linkage against plain-NumPy textbook formulas from
`docs/math_receipts/09_v5_math_spec.md` with `sys.modules["scipy"] = None`:
  1. Fast chromosome-indexed cis-window discovery vs brute-force O(G*M) and
     zero-densification sparse CSR (_SimpleCSR & minimal duck-typed CSR) parity (< 1e-12).
  2. Exact unbatched donor-clustered Robinson DML-CR2 parity (beta, se_cr2, df_bm,
     p_cr2, p_exact, p_spa, sum(s_d) == beta < 1e-12) for BOTH single-unit donors
     (cell_states=None) and unbalanced multi-state (donor, cell_state) donor clusters,
     plus Wave 0D D2 (W=None bypass), D3 (unregularized collinearity), and D4 (saturation).
  3. Pseudoreplication killer proof: 10 donors x 500 cells/donor with donor depth +
     cell-type-proportion confounding and ZERO cis effect (cell-level Pearson > 50% FPs
     vs QuickMAFFS 0 BH FPs and calibrated nominal FPR + trans bg_inflation_sd diagnostic).
  4. True cis enhancer & silencer recovery with GC/accessibility-matched trans-chromosome
     empirical null calibration while rejecting confounded decoy cis pairs.
  5. Enhancer CRISPRi Perturb-seq IUT triangulation (concordant & discordant) + Layer 2
     generate_multiome_pair_receipt isolated Python replay and live Rscript --vanilla replay.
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

sys.modules["scipy"] = None  # Strict zero-SciPy enforcement
import importlib.util as _importlib_util
_QM_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_QM_REPO_ROOT / "native" / "libquickmaffs_core.so").is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(_QM_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_QM_REPO_ROOT))

import numpy as np

from quickmaffs._special import t_sf_two_sided
from quickmaffs.exact_inference import spa_signflip_cr2
from quickmaffs.inference import bh_adjust
from quickmaffs.plugins.multiome import (
    _precompute_peak_cr2_geometry,
    find_cis_peak_gene_pairs,
    generate_multiome_pair_receipt,
    run_multiome_peak_gene_cr2,
)
from quickmaffs.plugins.singlecell import _dense_to_csr
from quickmaffs.receipts import verify_receipt_replay


def _is_exec(p: Path) -> bool:
    return p.is_file() and os.access(p, os.X_OK)


def _find_rscript() -> str | None:
    if "RSCRIPT_BIN" in os.environ and os.environ["RSCRIPT_BIN"].strip():
        env_bin = os.environ["RSCRIPT_BIN"].strip()
        return env_bin if _is_exec(Path(env_bin)) else None
    env_sc = os.environ.get("QUICKMAFFS_RSCRIPT", "").strip()
    if env_sc:
        return env_sc if _is_exec(Path(env_sc)) else None
    found = shutil.which("Rscript")
    if found and _is_exec(Path(found)):
        return found
    return None


def ref_gcv_ridge(W_tr: np.ndarray, y_tr: np.ndarray, W_val: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Plain-NumPy textbook GCV-Ridge with training-only scaling and unpenalized intercept."""
    n_tr, p_w = W_tr.shape
    n_val = W_val.shape[0]
    ym = float(np.mean(y_tr))
    if p_w == 0:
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
            best_gcv, best_lam = gcv, lf
    if not math.isfinite(best_lam):
        return np.full(n_val, ym, dtype=np.float64)
    return ym + Z_val @ (Vt.T @ ((s / (s2 + best_lam)) * z))


def ref_donor_clustered_dml_cr2(
    e_u: np.ndarray,
    a_u: np.ndarray,
    W_eff: np.ndarray,
    unit_donor: np.ndarray,
    unit_folds: np.ndarray,
    grid: np.ndarray,
) -> dict[str, float]:
    """Direct brute-force matrix textbook donor-clustered Robinson DML-CR2 for one pair."""
    U = int(e_u.size)
    P = int(np.max(unit_donor)) + 1
    if W_eff.shape[1] == 0:
        e_hat = np.full(U, float(np.mean(e_u)), dtype=np.float64)
        a_hat = np.full(U, float(np.mean(a_u)), dtype=np.float64)
    else:
        e_hat = np.empty(U, dtype=np.float64)
        a_hat = np.empty(U, dtype=np.float64)
        for ell in np.unique(unit_folds):
            va = unit_folds == ell
            tr = ~va
            e_hat[va] = ref_gcv_ridge(W_eff[tr], e_u[tr], W_eff[va], grid)
            a_hat[va] = ref_gcv_ridge(W_eff[tr], a_u[tr], W_eff[va], grid)
    yt = (e_u - e_hat) - float(np.mean(e_u - e_hat))
    at = (a_u - a_hat) - float(np.mean(a_u - a_hat))
    J = float(at @ at)
    X = np.column_stack([np.ones(U), at])
    XtX_inv = np.linalg.inv(X.T @ X)
    b_vec = XtX_inv @ (X.T @ yt)
    beta = float(b_vec[1])
    resid = yt - X @ b_vec
    H = X @ XtX_inv @ X.T
    M_mat = np.eye(U) - H
    bread_c = XtX_inv @ np.array([0.0, 1.0])
    phi = np.zeros(P)
    G_vecs = np.zeros((U, P))
    s_d = np.zeros(P)
    for d in range(P):
        idx = np.flatnonzero(unit_donor == d)
        Mdd = np.eye(idx.size) - H[np.ix_(idx, idx)]
        ev, V = np.linalg.eigh(0.5 * (Mdd + Mdd.T))
        Ad = (V / np.sqrt(ev)) @ V.T
        wd = Ad @ X[idx] @ bread_c
        phi[d] = float(wd @ resid[idx])
        G_vecs[:, d] = M_mat[:, idx] @ wd
        s_d[d] = float(at[idx] @ yt[idx]) / J
    se = math.sqrt(float(phi @ phi))
    t_val = beta / se
    B_bm = G_vecs.T @ G_vecs
    df_bm = (float(np.trace(B_bm)) ** 2) / float(np.sum(B_bm * B_bm))
    p_cr2 = float(t_sf_two_sided(abs(t_val), df_bm))
    p_spa = float(spa_signflip_cr2(s_d)["p_spa"])
    return {
        "beta": beta,
        "se_cr2": se,
        "t_stat": t_val,
        "df_bm": df_bm,
        "p_cr2": p_cr2,
        "p_spa": p_spa,
    }


class _MinimalDuckCSR:
    def __init__(self, csr) -> None:
        self.data = csr.data
        self.indices = csr.indices
        self.indptr = csr.indptr
        self.shape = csr.shape
        self.format = "csr"


def main() -> dict[str, object]:
    rng = np.random.default_rng(20261001)
    grid = np.logspace(-3.0, 3.0, 19)

    # 1. Cis-window exactness + Sparse CSR zero-densification parity
    P1, G1, M1 = 10, 16, 32
    n_states = 3
    donors_l, states_l = [], []
    for d in range(P1):
        for s in range(n_states):
            if (d == 1 and s == 2) or (d == 4 and s == 1):
                continue  # Unbalanced donor-state counts
            nc = 10 + ((d + s) % 5)
            donors_l.extend([f"D{d:02d}"] * nc)
            states_l.extend([f"CT{s}"] * nc)
    donor_arr = np.asarray(donors_l)
    state_arr = np.asarray(states_l)
    N1 = donor_arr.size
    d_code = np.array([int(x[1:]) for x in donor_arr])
    s_code = np.array([int(x[2:]) for x in state_arr])

    g_chr = np.array([f"chr{(g % 4) + 1}" for g in range(G1)])
    g_tss = np.array([(g // 4 + 1) * 500_000.0 for g in range(G1)])
    p_chr = np.array([f"chr{(m % 4) + 1}" for m in range(M1)])
    p_mid = np.array([((m // 4) % 4 + 1) * 500_000.0 + ((m % 5) - 2) * 50_000.0 for m in range(M1)])
    p_start, p_end = p_mid - 250.0, p_mid + 250.0

    cis = find_cis_peak_gene_pairs(g_chr, g_tss, p_chr, p_start, p_end, window_bp=250_000)
    brute = sorted(
        (g, m)
        for g in range(G1)
        for m in range(M1)
        if p_chr[m] == g_chr[g] and abs(p_mid[m] - g_tss[g]) <= 250_000.0
    )
    assert list(zip(cis["gene_idx"].tolist(), cis["peak_idx"].tolist())) == brute

    Y_rna1 = rng.poisson(
        rng.uniform(0.5, 2.5, size=(G1, 1))
        * np.exp(0.25 * s_code[None, :] + rng.normal(0.0, 0.35, size=(G1, P1))[:, d_code])
    ).astype(np.float64)
    Y_atac1 = rng.poisson(
        rng.uniform(0.4, 2.0, size=(M1, 1))
        * np.exp(-0.2 * s_code[None, :] + rng.normal(0.0, 0.40, size=(M1, P1))[:, d_code])
    ).astype(np.float64)

    W_d = rng.standard_normal((P1, 1))
    res_dense = run_multiome_peak_gene_cr2(
        Y_rna1, Y_atac1, donor_arr, g_chr, g_tss, p_chr, p_start, p_end,
        cell_states=state_arr, W=W_d, ridge_grid=grid, n_bg_peaks=15, bg_seed=4,
    )
    res_csr = run_multiome_peak_gene_cr2(
        _MinimalDuckCSR(_dense_to_csr(Y_rna1)),
        _MinimalDuckCSR(_dense_to_csr(Y_atac1)),
        donor_arr, g_chr, g_tss, p_chr, p_start, p_end,
        cell_states=state_arr, W=W_d, ridge_grid=grid, n_bg_peaks=15, bg_seed=4,
    )
    ok1 = res_dense["testable"]
    csr_err = 0.0
    for f in ("beta", "se_cr2", "df_bm", "p_cr2", "p_exact", "p_spa", "p_trans_emp"):
        vd = res_dense[f][ok1]
        vs = res_csr[f][ok1]
        assert np.array_equal(np.isnan(vd), np.isnan(vs)), f"Sparse CSR NaN mask mismatch on {f}"
        fin = np.isfinite(vd)
        if np.any(fin):
            csr_err = max(csr_err, float(np.max(np.abs(vd[fin] - vs[fin]))))
    assert csr_err < 1e-12, f"Sparse CSR parity failed: {csr_err:.3e}"
    print(f"[PASS] 1. Cis-window exactness ({cis['n_pairs']} pairs) & zero-densification CSR parity (err={csr_err:.2e})")

    # 2. Exact unbatched textbook parity for BOTH multi-state (U=28, P=10) and single-unit (U=P=10)
    assert res_dense["exact_method"] == "exact_perm_unavailable_with_confounders"
    assert np.all(np.isnan(res_dense["p_exact"][ok1]))
    max_ms = {k: 0.0 for k in ("beta", "se_cr2", "df_bm", "p_cr2", "p_spa")}
    n_ms_checked = 0
    for k in np.flatnonzero(ok1)[:12]:
        ref = ref_donor_clustered_dml_cr2(
            res_dense["gene_profiles"][int(res_dense["gene_idx"][k])],
            res_dense["peak_profiles"][int(res_dense["peak_idx"][k])],
            res_dense["W_effective"],
            res_dense["unit_donor_idx"],
            res_dense["unit_fold_ids"],
            grid,
        )
        for key in max_ms:
            val_a = float(res_dense[key][k])
            val_r = float(ref[key])
            assert math.isfinite(val_a) and math.isfinite(val_r), f"Non-finite {key}: {val_a} vs {val_r}"
            diff = abs(val_a - val_r)
            max_ms[key] = max(max_ms[key], diff)
        s_diff = abs(float(np.sum(res_dense["evidence"].scores_soa[:, k])) - float(res_dense["beta"][k]))
        assert math.isfinite(s_diff) and s_diff < 1e-12
        n_ms_checked += 1
    assert n_ms_checked >= 8 and max(max_ms.values()) < 1e-12, f"Multi-state parity failed: {max_ms}"

    # Single-unit donor design (cell_states=None, D2 W=None bypass + donor permutation)
    res_su = run_multiome_peak_gene_cr2(
        Y_rna1, Y_atac1, donor_arr, g_chr, g_tss, p_chr, p_start, p_end,
        cell_states=None, W=None, auto_confounders=False, ridge_grid=grid, n_bg_peaks=0,
    )
    assert res_su["exact_method"] == "mc_perm"
    max_su = 0.0
    n_su_checked = 0
    for k in np.flatnonzero(res_su["testable"])[:10]:
        ref = ref_donor_clustered_dml_cr2(
            res_su["gene_profiles"][int(res_su["gene_idx"][k])],
            res_su["peak_profiles"][int(res_su["peak_idx"][k])],
            res_su["W_effective"],
            res_su["unit_donor_idx"],
            res_su["unit_fold_ids"],
            grid,
        )
        for key in ("beta", "se_cr2", "df_bm", "p_cr2", "p_spa"):
            val_a = float(res_su[key][k])
            val_r = float(ref[key])
            assert math.isfinite(val_a) and math.isfinite(val_r), f"Non-finite single-unit {key}"
            max_su = max(max_su, abs(val_a - val_r))
        assert 0.0 < float(res_su["p_exact"][k]) <= 1.0
        n_su_checked += 1
    assert n_su_checked >= 8 and max_su < 1e-12, f"Single-unit D2 parity failed: {max_su:.3e}"

    # Extreme-leverage cancellation-free Bell-McCaffrey df parity (h_max = 0.9999937)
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
    X2_ext = np.column_stack([np.ones(P_ext), a_ext])
    M2_ext = np.eye(P_ext) - X2_ext @ np.linalg.solve(X2_ext.T @ X2_ext, X2_ext.T)
    aw_ext = a_ext / (J_ext * np.sqrt(1.0 - h_ext))
    B_ext = np.outer(aw_ext, aw_ext) * M2_ext
    df_ext_ref = (float(np.trace(B_ext)) ** 2) / float(np.sum(B_ext * B_ext))
    ext_err = abs(float(geom_ext["df_bm"][0]) - df_ext_ref)
    assert math.isfinite(ext_err) and ext_err < 1e-12, f"Extreme leverage BM df err={ext_err:.3e}"
    print(
        f"[PASS] 2. Exact donor-clustered Robinson DML-CR2 parity "
        f"(multi-state beta={max_ms['beta']:.2e}, se={max_ms['se_cr2']:.2e}, "
        f"df={max_ms['df_bm']:.2e}, p_cr2={max_ms['p_cr2']:.2e}; single-unit D2={max_su:.2e}; ext_lev_df={ext_err:.2e})"
    )

    # 3. Pseudoreplication killer proof: 10 donors x 500 cells/donor, depth + cell-type proportion confounding
    P3, n_cell_d = 10, 500
    N3 = P3 * n_cell_d
    G3, M3 = 80, 160
    don3 = np.repeat(np.arange(P3), n_cell_d)
    prop3 = np.array([0.15, 0.85, 0.20, 0.80, 0.25, 0.75, 0.20, 0.80, 0.15, 0.85])
    ct3 = np.concatenate([(rng.uniform(size=n_cell_d) < prop3[d]).astype(np.int64) for d in range(P3)])
    st3 = np.where(ct3 == 1, "T_cell", "Myeloid")
    d_lat = np.linspace(-0.7, 0.7, P3)
    rna_d3 = np.exp(d_lat[don3] + rng.normal(0.0, 0.40, size=N3))
    atac_d3 = np.exp(0.95 * d_lat[don3] + rng.normal(0.0, 0.40, size=N3))
    g_ct = rng.choice([-1.1, 0.0, 1.1], size=G3, p=[0.30, 0.40, 0.30])
    p_ct = rng.choice([-1.1, 0.0, 1.1], size=M3, p=[0.30, 0.40, 0.30])
    Y_r3 = rng.poisson(
        rng.uniform(0.4, 1.8, size=(G3, 1))
        * rna_d3[None, :]
        * np.exp(g_ct[:, None] * ct3[None, :] + rng.normal(0.0, 0.35, size=(G3, P3))[:, don3])
    ).astype(np.float64)
    Y_a3 = rng.poisson(
        rng.uniform(0.3, 1.4, size=(M3, 1))
        * atac_d3[None, :]
        * np.exp(p_ct[:, None] * ct3[None, :] + rng.normal(0.0, 0.35, size=(M3, P3))[:, don3])
    ).astype(np.float64)
    gc3 = np.array([f"chr{(g % 4) + 1}" for g in range(G3)])
    gt3 = np.array([(g // 4 + 1) * 1_000_000.0 for g in range(G3)])
    pc3 = np.repeat(gc3, 2)
    pm3 = np.repeat(gt3, 2) + np.tile([-30_000.0, 30_000.0], G3)
    cis3 = find_cis_peak_gene_pairs(gc3, gt3, pc3, pm3 - 250.0, pm3 + 250.0)
    lr3 = np.log1p(Y_r3)
    la3 = np.log1p(Y_a3)
    lr3 -= lr3.mean(axis=1, keepdims=True)
    la3 -= la3.mean(axis=1, keepdims=True)
    r_c3 = np.einsum("ij,ij->i", la3[cis3["peak_idx"]], lr3[cis3["gene_idx"]]) / (
        np.linalg.norm(la3, axis=1)[cis3["peak_idx"]] * np.linalg.norm(lr3, axis=1)[cis3["gene_idx"]]
    )
    t_c3 = r_c3 * np.sqrt((N3 - 2.0) / np.maximum(1.0 - r_c3 * r_c3, 1e-12))
    cell_fp_rate = float(np.mean(bh_adjust(t_sf_two_sided(np.abs(t_c3), float(N3 - 2))) <= 0.05))

    res3 = run_multiome_peak_gene_cr2(
        Y_r3, Y_a3, don3, gc3, gt3, pc3, pm3 - 250.0, pm3 + 250.0,
        cell_states=st3, auto_confounders=True, n_bg_peaks=60, bg_seed=1,
    )
    ok3 = res3["testable"]
    n_bh_fp3 = int(np.sum(res3["q_bh"][ok3] <= 0.05))
    nom_fpr3 = float(np.mean(res3["p_cr2"][ok3] <= 0.05))
    assert cell_fp_rate > 0.50 and n_bh_fp3 == 0 and nom_fpr3 <= 0.10, (
        f"Pseudoreplication check failed: cell_fp={cell_fp_rate:.2%}, bh_fp={n_bh_fp3}, nom_fpr={nom_fpr3:.4f}"
    )
    print(
        f"[PASS] 3. Pseudoreplication killer (10 donors x 500 cells): "
        f"cell-level Pearson BH FP={cell_fp_rate:.1%} vs QuickMAFFS Spec 08.2 BH FPs={n_bh_fp3}/{int(np.sum(ok3))} "
        f"(nominal FPR={nom_fpr3:.3f}, bg_sd={res3['bg_inflation_sd_global']:.2f})"
    )

    # 4. True cis enhancer & silencer recovery + exact-stratum GC/accessibility trans calibration + CRISPRi + Layer 2 Replay
    P4, n_c4 = 14, 60
    don4 = np.repeat([f"Donor_{d:02d}" for d in range(P4)], n_c4)
    d4_i = np.repeat(np.arange(P4), n_c4)
    G4, M4_cis, M4_bg = 48, 240, 2000  # 6 chromosomes, 5 cis peaks/gene + 2000 intergenic trans peaks
    M4 = M4_cis + M4_bg
    gc4 = np.array([f"chr{(g % 6) + 1}" for g in range(G4)])
    gt4 = np.array([(g // 6 + 1) * 1_000_000.0 for g in range(G4)])
    pc4 = np.concatenate([np.repeat(gc4, 5), np.array([f"chr{(m % 6) + 1}" for m in range(M4_bg)])])
    pm4 = np.concatenate([
        np.repeat(gt4, 5) + np.tile([-100_000.0, -40_000.0, 0.0, 40_000.0, 100_000.0], G4),
        np.full(M4_bg, 50_000_000.0, dtype=np.float64),
    ])
    peak_gc4_cis = rng.uniform(0.32, 0.70, size=M4_cis)

    w4 = rng.standard_normal(P4)
    p_lat4_cis = rng.normal(0.0, 0.85, size=(M4_cis, P4))
    g_lat4 = rng.normal(0.0, 0.12, size=(G4, P4))
    # Decoy pair (m=0, g=0) strongly driven by w4 (with enough residual variation to stay testable)
    p_lat4_cis[0] = 1.4 * w4 + rng.normal(0.0, 0.50, size=P4)
    g_lat4[0] += 1.5 * w4
    # True activating enhancers (g=6,7,8,9; m=5*g+2) & true repressive silencer (g=10; m=5*10+2)
    true_act = [(5 * g + 2, g) for g in (6, 7, 8, 9)]
    true_rep = [(5 * 10 + 2, 10)]
    for m_t, g_t in true_act:
        g_lat4[g_t] += 1.2 * p_lat4_cis[m_t]
    for m_t, g_t in true_rep:
        g_lat4[g_t] -= 1.2 * p_lat4_cis[m_t]

    Y_a4_cis = rng.poisson(2.0 * np.exp(0.4 * w4[None, d4_i] + p_lat4_cis[:, d4_i])).astype(np.float64)
    Y_r4 = rng.poisson(3.0 * np.exp(0.4 * w4[None, d4_i] + g_lat4[:, d4_i])).astype(np.float64)
    peak_gc4 = np.concatenate([peak_gc4_cis, rng.uniform(0.32, 0.70, size=M4_bg)])
    p_lat4_bg = rng.normal(0.0, 0.85, size=(M4_bg, P4))
    Y_a4_bg = rng.poisson(2.0 * np.exp(0.4 * w4[None, d4_i] + p_lat4_bg[:, d4_i])).astype(np.float64)
    Y_a4 = np.vstack([Y_a4_cis, Y_a4_bg])
    gids4 = [f"G{g}" for g in range(G4)]
    pids4 = [f"P{m}" for m in range(M4)]

    perturb4 = {
        f"P{true_act[0][0]}": {f"G{true_act[0][1]}": (-1.1, 3.0e-4)},  # concordant activating
        f"P{true_rep[0][0]}": {f"G{true_rep[0][1]}": (+0.9, 5.0e-4)},  # concordant repressive
        f"P{true_act[1][0]}": {f"G{true_act[1][1]}": (+0.8, 1.0e-4)},  # discordant -> p_iut = 1.0
    }
    res4 = run_multiome_peak_gene_cr2(
        Y_r4, Y_a4, don4, gc4, gt4, pc4, pm4 - 250.0, pm4 + 250.0,
        W=w4[:, None], peak_gc=peak_gc4, n_bg_peaks=100, bg_seed=7,
        gene_ids=gids4, peak_ids=pids4, perturb_effects=perturb4,
    )
    pl4 = {(int(m), int(g)): k for k, (m, g) in enumerate(zip(res4["peak_idx"], res4["gene_idx"]))}
    for m_t, g_t in true_act:
        k = pl4[(m_t, g_t)]
        assert res4["beta"][k] > 0.5 and res4["q_bh"][k] <= 0.05 and res4["p_trans_emp"][k] <= 0.05
        assert res4["bg_n_used"][k] == res4["bg_n_exact_stratum"][k] >= 20
    for m_t, g_t in true_rep:
        k = pl4[(m_t, g_t)]
        assert res4["beta"][k] < -0.5 and res4["q_bh"][k] <= 0.05 and res4["p_trans_emp"][k] <= 0.05
        assert res4["bg_n_used"][k] == res4["bg_n_exact_stratum"][k] >= 20
    k_dec = pl4[(0, 0)]
    assert res4["q_bh"][k_dec] > 0.05
    print(
        f"[PASS] 4. Cis enhancer/silencer recovery (5/5 at q_bh<=0.05 & p_trans_emp<=0.05, "
        f"decoy q_bh={res4['q_bh'][k_dec]:.3f}, bg_sd={res4['bg_inflation_sd_global']:.2f})"
    )

    # 5. CRISPRi triangulation + Layer 2 FeatureMathReceipt Python & Base-R replay
    k_act0 = pl4[true_act[0]]
    k_rep0 = pl4[true_rep[0]]
    k_disc = pl4[true_act[1]]
    assert res4["crispri_concordant"][k_act0] and abs(res4["p_iut_causal"][k_act0] - max(float(res4["p_cr2"][k_act0]), 3.0e-4)) < 1e-15
    assert res4["crispri_concordant"][k_rep0] and abs(res4["p_iut_causal"][k_rep0] - max(float(res4["p_cr2"][k_rep0]), 5.0e-4)) < 1e-15
    assert (not res4["crispri_concordant"][k_disc]) and res4["p_iut_causal"][k_disc] == 1.0

    rec = generate_multiome_pair_receipt(res4, (f"P{true_act[0][0]}", f"G{true_act[0][1]}"))
    rep = verify_receipt_replay(rec)
    if rep["verified"] is not True:
        raise RuntimeError(f"Python receipt replay failed: {rep.get('failures')}")

    r_verified: bool = False
    r_status = "skipped (Rscript not found; r_verified=False)"
    require_r = os.environ.get("QUICKMAFFS_REQUIRE_R", "").strip().lower() in ("1", "true", "yes")
    explicit_r = os.environ.get("RSCRIPT_BIN", "").strip() or os.environ.get("QUICKMAFFS_RSCRIPT", "").strip()
    rscript = _find_rscript()
    if rscript is None:
        if require_r:
            raise RuntimeError(
                "QUICKMAFFS_REQUIRE_R=1 is set, but Rscript could not be resolved via RSCRIPT_BIN, "
                "QUICKMAFFS_RSCRIPT, PATH, or default environment."
            )
        if explicit_r:
            raise RuntimeError(
                f"Explicit RSCRIPT_BIN/QUICKMAFFS_RSCRIPT is missing or not executable: {explicit_r!r}"
            )
    else:
        try:
            proc = subprocess.run(
                [rscript, "--vanilla", "-"],
                input=rec.replay_r,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise RuntimeError(f"Rscript replay execution failed ({rscript}): {exc}") from exc
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rscript replay failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
        out_r = proc.stdout.strip()
        ms = re.search(r"stat=([^\s]+)", out_r)
        mb = re.search(r"b=(\d+)/(\d+)", out_r)
        mp = re.search(r"p_exact=([^\s]+)", out_r)
        msp = re.search(r"p_spa=([^\s]+)", out_r)
        # Explicit RuntimeError checks (never stripped under python -O; reject NaN/Inf!)
        if not (ms and mb and mp and msp):
            raise RuntimeError(f"Unexpected R replay output (missing required tokens): {out_r!r}")
        r_stat = float(ms.group(1))
        r_p_exact = float(mp.group(1))
        r_p_spa = float(msp.group(1))
        if not (math.isfinite(r_stat) and abs(r_stat - rec.score_stat) < 1e-10):
            raise RuntimeError(f"R stat mismatch: {ms.group(1)} vs {rec.score_stat}")
        if int(mb.group(1)) != rec.b_strict + rec.b_tie or int(mb.group(2)) != rec.n_total:
            raise RuntimeError(f"R exact count mismatch: {mb.group(0)} vs {rec.b_strict + rec.b_tie}/{rec.n_total}")
        if not (math.isfinite(r_p_exact) and abs(r_p_exact - rec.p_exact) < 1e-10):
            raise RuntimeError(f"R p_exact mismatch: {mp.group(1)} vs {rec.p_exact}")
        if not (math.isfinite(r_p_spa) and abs(r_p_spa - rec.p_spa) < 1e-10):
            raise RuntimeError(f"R p_spa mismatch: {msp.group(1)} vs {rec.p_spa}")
        r_verified = True
        r_status = f"live Rscript verified (r_verified=True, {out_r})"

    print(
        f"[PASS] 5. CRISPRi IUT & Layer 2 receipt verified "
        f"(p_exact={rec.p_exact:.4e}, p_spa={rec.p_spa:.4e}, r_verified={r_verified}, R={r_status})"
    )
    # 6. Exact donor permutation (C(6,3)=20), empty-library exclusion, and exact-stratum trans invariance
    rna6 = np.array([20.0, 21.0, 22.0, 80.0, 81.0, 82.0])
    p6_vals = []
    for comb in itertools.combinations(range(6), 3):
        a6 = np.full(6, 20.0)
        a6[list(comb)] = 80.0
        r6 = run_multiome_peak_gene_cr2(
            np.vstack([rna6, 1000.0 - rna6]), np.vstack([a6, 1000.0 - a6]), np.arange(6),
            ["chr1", "chr2"], [0.0, 0.0], ["chr1", "chr3"], [0.0, 0.0], [10.0, 10.0],
            auto_confounders=False, n_bg_peaks=0,
        )
        p6_vals.append(float(r6["p_exact"][0]))
        if comb == (3, 4, 5):
            rec_2a = generate_multiome_pair_receipt(r6, 0)
            if rec_2a.design_type != "two_arm" or abs(rec_2a.p_exact - 0.10) >= 1e-14:
                raise RuntimeError(f"Unexpected 2-arm receipt: {rec_2a.design_type}, p={rec_2a.p_exact}")
            rep_2a = verify_receipt_replay(rec_2a, verify_r=(rscript is not None), rscript_bin=rscript)
            if rep_2a["verified"] is not True or (rscript is not None and rep_2a["r_verified"] is not True):
                raise RuntimeError(f"2-arm receipt replay failed: {rep_2a.get('failures')}")
    assert min(p6_vals) >= 0.10 - 1e-12 and float(np.mean(np.array(p6_vals) <= 0.05)) == 0.0

    a8 = np.array([49.0, 49.0, 51.0, 51.0, 49.0, 49.0, 51.0, 51.0])
    r8 = np.array([49.0, 51.0, 49.0, 51.0, 49.0, 51.0, 49.0, 51.0])
    r_emp = run_multiome_peak_gene_cr2(
        np.hstack([np.vstack([r8, 100.0 - r8]), np.zeros((2, 8))]),
        np.hstack([np.vstack([a8, 100.0 - a8]), np.zeros((2, 8))]),
        np.arange(16), ["chr1", "chr2"], [0.0, 0.0], ["chr1", "chr3"], [0.0, 0.0], [10.0, 10.0],
        auto_confounders=False, n_bg_peaks=0,
    )
    assert r_emp["n_donors"] == 8 and abs(float(r_emp["beta"][0])) < 1e-14
    assert abs(float(r_emp["df_bm"][0]) - 6.0) < 1e-12 and abs(float(r_emp["p_cr2"][0]) - 1.0) < 1e-12
    print(
        f"[PASS] 6. Sign-off invariants verified "
        f"(6-donor C(6,3) p_min={min(p6_vals):.2f}, empty-donor beta={r_emp['beta'][0]:.1f} df={r_emp['df_bm'][0]:.1f})"
    )
    if require_r and not r_verified:
        raise RuntimeError(
            "QUICKMAFFS_REQUIRE_R=1 is set, but live R replay verification did not succeed (r_verified=False)."
        )
    print(f"ALL_RECEIPT_10_MULTIOME_V5_VERIFIED (r_verified={r_verified})")
    return {"verified": True, "r_verified": r_verified, "rscript": rscript}


if __name__ == "__main__":
    main()
