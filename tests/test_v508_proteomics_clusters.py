"""Regression, calibration, numerical-reference, power, and identifiability tests for QuickMAFFS v5.0.8 C-01.

Verifies that ``run_proteomics_gh_mnar_de(..., clusters=...)``:
1. Matches independent high-resolution numerical quadrature references for probit and logistic
   channel integrals, logistic symmetry (0.5 with zero jump at beta*sig_eps=1.2), signed
   negative curvature across the MCAR transition, 24-pt outer plex quadrature, and exact
   moving-node finite-quadrature gradients.
2. Wires ``clusters`` through Step 1 (``run_tmt_plex_proteomics(..., plex_ids=...)``)
   and Step 3 (hierarchical 24-pt GH MNAR cluster marginal likelihood + contrast-specific &
   full-space Bell-McCaffrey CR2 cluster overdispersion + Satterthwaite df + panel-wide Phipson EB).
3. Neutralizes Carbon Attack D1 (16 TMT plexes x 8 channels = 128 samples, G=1,000
   pure null, sigma_plex=0.70, sigma_eps=0.25, 15% plex-block missingness + 30%
   abundance-anchored Probit MNAR censoring) with FPR@0.05 <= 0.07 and 0/1,000 BH FPs.
4. Recovers strong true-signal power (TPR >= 0.70, empirical FDR <= 0.08) including
   MNAR boundary-censored DE proteins rescued in Step 3 and giant 0v8 biomarkers.
5. Cleanly marks unreplicated / single-cluster / pure-MCAR-singleton / H1 unit-leverage
   boundary proteins untestable rather than emitting fake small p-values.
6. Matches exact Pustejovsky-Tipton (2018) CR2 contrast dispersion on unbalanced heteroscedastic
   4v12 designs, preserves GL(F) invariance on both binary and continuous designs (including
   dose rescalings of 0.1 and 1e-6), preserves feature-order invariance and unbiasedness of
   pooled Baltagi variance components and anchor-matched block MCAR, and preserves exact
   zero-SciPy unclustered parity (``audits/verify_receipt_02_proteomics.py`` PASS).
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import importlib.util as _importlib_util

REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_NATIVE := (REPO_ROOT / "native" / "libquickmaffs_core.so")).is_file() or _importlib_util.find_spec("quickmaffs") is None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

from quickmaffs._special import norm_sf
from quickmaffs.plugins import peptide_proteomics as pp
from quickmaffs.plugins.peptide_proteomics import run_proteomics_gh_mnar_de, run_tobit_mnar_de
from quickmaffs.receipts import generate_feature_receipt, verify_receipt_replay


def _sim_tmt_mnar_panel(
    seed: int,
    *,
    G: int = 1000,
    n_plex: int = 16,
    n_ch: int = 8,
    sig_plex: float = 0.70,
    sig_eps: float = 0.25,
    p_plex_mcar: float = 0.15,
    target_mnar: float = 0.30,
    n_de: int = 0,
    de_lfc: float = 2.2,
    low_only: bool = False,
    within_plex: bool = False,
    heavy_t3: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    N = n_plex * n_ch
    plex_ids = np.repeat(np.arange(n_plex, dtype=np.int64), n_ch)
    if within_plex:
        arm = np.tile(np.array([0] * (n_ch // 2) + [1] * (n_ch // 2), dtype=np.float64), n_plex)
    else:
        arm = np.repeat(np.array([0] * (n_plex // 2) + [1] * (n_plex // 2), dtype=np.float64), n_ch)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)

    if low_only:
        n_anchor = min(150, G // 4)
        base_mu = np.concatenate(
            [
                rng.uniform(21.0, 25.0, size=n_anchor),
                rng.uniform(17.5, 19.3, size=G - n_anchor),
            ]
        )
    else:
        base_mu = rng.uniform(18.0, 25.0, size=G)

    is_de = np.zeros(G, dtype=bool)
    lfc_true = np.zeros(G, dtype=np.float64)
    if n_de > 0:
        is_de[:n_de] = True
        n_low = n_de // 2
        base_mu[:n_low] = rng.uniform(17.5, 19.3, size=n_low)
        base_mu[n_low:n_de] = rng.uniform(20.0, 24.5, size=n_de - n_low)
        signs = rng.choice([-1.0, 1.0], size=n_de)
        lfc_true[:n_de] = signs * de_lfc
        neg_low = (np.arange(G) < n_low) & (lfc_true < 0.0)
        base_mu[neg_low] += de_lfc

    if heavy_t3:
        plex_re = rng.standard_t(3.0, size=(G, n_plex)) * (sig_plex / math.sqrt(3.0))
    else:
        plex_re = rng.normal(0.0, sig_plex, size=(G, n_plex))
    eps = rng.normal(0.0, sig_eps, size=(G, N))
    Y_lat = base_mu[:, None] + lfc_true[:, None] * arm[None, :] + plex_re[:, plex_ids] + eps
    Y = Y_lat.copy()

    if p_plex_mcar > 0.0:
        plex_drop = rng.random((G, n_plex)) < p_plex_mcar
        Y[plex_drop[:, plex_ids]] = np.nan

    beta_det = 1.2
    y50 = float(np.quantile(Y_lat, target_mnar)) if not low_only else 19.8
    p_det = 1.0 - norm_sf(-beta_det * y50 + beta_det * Y_lat)
    Y[rng.random((G, N)) > p_det] = np.nan
    return Y, X, c, plex_ids, is_de


def test_gh_quadrature_exact_numerical_references() -> None:
    """Independent high-res quadrature reference for channel/plex integrals, signed curvature & moving-node grad."""
    # 1. Logistic symmetry identity: P(miss | mu=0, alp=0, pi0=0) == 0.5 with zero jump across beta*sig=1.2
    for sig_val in (0.5, 1.1999, 1.2, 1.2001, 1.3, 3.0):
        lm_s, _, _ = pp._eval_mnar_channel_vec(
            np.array([0.0]), sig_val, np.zeros(1), np.ones(1), np.zeros(1), link="logistic", backend="python"
        )
        assert abs(math.exp(float(lm_s[0])) - 0.5) < 1e-11, f"Logistic symmetry broken at sig={sig_val}: {math.exp(lm_s[0])}"

    # 2. Pure-NumPy high-res trapezoidal reference for probit & logistic (smooth beta*sig=0.5 & sharp beta*sig=2.0)
    z_grid = np.linspace(-10.0, 10.0, 20001)
    dz = float(z_grid[1] - z_grid[0])
    phi_z = np.exp(-0.5 * z_grid * z_grid) / math.sqrt(2.0 * math.pi)

    def _ref_log_pmiss(mu_val: float, alp: float, bet: float, sig: float, pi0: float, link: str) -> float:
        eta = alp + bet * (mu_val + sig * z_grid)
        if link == "logistic":
            p_obs = 1.0 / (1.0 + np.exp(-np.clip(eta, -50.0, 50.0)))
        else:
            p_obs = 1.0 - norm_sf(eta)
        p_miss = (1.0 - pi0) * (1.0 - p_obs) + pi0
        return math.log(float(np.sum(p_miss * phi_z) * dz))

    eps_d = 1e-5
    for link in ("probit", "logistic"):
        for bet_val in (1.0, 4.0):
            lm_v, dm_v, cv_v = pp._eval_mnar_channel_vec(
                np.array([2.0]), 0.5, np.array([0.0]), np.array([bet_val]), np.array([0.2]), link=link
            )
            lm_ref = _ref_log_pmiss(2.0, 0.0, bet_val, 0.5, 0.2, link)
            dm_fd = (
                _ref_log_pmiss(2.0 + eps_d, 0.0, bet_val, 0.5, 0.2, link)
                - _ref_log_pmiss(2.0 - eps_d, 0.0, bet_val, 0.5, 0.2, link)
            ) / (2.0 * eps_d)
            # Centered FD of analytic dm gives machine-accurate second derivative reference
            _, dm_p, _ = pp._eval_mnar_channel_vec(
                np.array([2.0 + eps_d]), 0.5, np.array([0.0]), np.array([bet_val]), np.array([0.2]), link=link
            )
            _, dm_m, _ = pp._eval_mnar_channel_vec(
                np.array([2.0 - eps_d]), 0.5, np.array([0.0]), np.array([bet_val]), np.array([0.2]), link=link
            )
            cv_fd = -float(dm_p[0] - dm_m[0]) / (2.0 * eps_d)
            assert abs(float(lm_v[0]) - lm_ref) < 1e-10, f"{link} bet={bet_val} lm err"
            assert abs(float(dm_v[0]) - dm_fd) < 1e-8, f"{link} bet={bet_val} dm err"
            assert float(cv_v[0]) < 0.0, f"{link} bet={bet_val} must retain genuine negative signed curvature"
            assert abs(float(cv_v[0]) - cv_fd) < 1e-5, f"{link} bet={bet_val} cv={cv_v[0]} vs fd={cv_fd}"

    # 3. Direct 24-pt importance-shifted outer plex GH integral vs 8001-pt trapezoidal + moving-node exact gradient
    sig_b, sig_eps = 0.65, 0.25
    inv_sb2, inv_se2 = 1.0 / (sig_b * sig_b), 1.0 / (sig_eps * sig_eps)
    y_o = np.array([19.8, 19.3, 20.1], dtype=np.float64)
    x_o = np.array([[1.0, -0.5], [1.0, -0.5], [1.0, -0.5]], dtype=np.float64)
    x_m = np.array([[1.0, -0.5], [1.0, -0.5], [1.0, -0.5]], dtype=np.float64)
    alp_m = np.full(3, -28.0)
    bet_m = np.full(3, 1.5)
    pi0_m = np.full(3, 0.05)

    def _eval_plex_24gh(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu_o = x_o @ theta
        mu_m = x_m @ theta
        n_o = y_o.size
        prec_p = inv_sb2 + n_o * inv_se2
        sd_p = 1.0 / math.sqrt(prec_p)
        res_o = y_o - mu_o
        b_hat = (inv_se2 / prec_p) * float(np.sum(res_o))
        b_nodes = b_hat + (math.sqrt(2.0) * sd_p) * pp._GH24_X
        ll_obs = -0.5 * (float(np.sum(res_o * res_o)) * inv_se2 - prec_p * b_hat * b_hat)
        ll_obs += -0.5 * n_o * math.log(2.0 * math.pi * sig_eps * sig_eps) + 0.5 * math.log(inv_sb2 / prec_p)
        lm, dm, _ = pp._eval_mnar_channel_vec(
            mu_m[:, None] + b_nodes[None, :], sig_eps, alp_m[:, None], bet_m[:, None], pi0_m[:, None], link="probit"
        )
        log_kern = pp._GH24_LOG_W + np.sum(lm, axis=0)
        mk = float(np.max(log_kern))
        wk = np.exp(log_kern - mk)
        sw = float(np.sum(wk))
        ll = ll_obs + mk + math.log(sw)
        gam = wk / sw
        mean_dm_j = dm @ gam
        r_quad = float(np.sum(mean_dm_j))
        g_obs = inv_se2 * (x_o.T @ (res_o - b_hat))
        g_m = x_m.T @ mean_dm_j
        g_shift = -((inv_se2 / prec_p) * r_quad) * np.sum(x_o, axis=0)
        return ll, g_obs + g_m + g_shift

    theta0 = np.array([19.2, 0.4], dtype=np.float64)
    ll_gh24, g_an = _eval_plex_24gh(theta0)
    b_grid = np.linspace(-8.0, 8.0, 8001)
    db = float(b_grid[1] - b_grid[0])
    mu_o0 = x_o @ theta0
    mu_m0 = x_m @ theta0
    ll_b = -0.5 * (b_grid / sig_b) ** 2 - 0.5 * math.log(2.0 * math.pi * sig_b * sig_b)
    for i in range(y_o.size):
        ll_b += -0.5 * ((y_o[i] - (mu_o0[i] + b_grid)) / sig_eps) ** 2 - 0.5 * math.log(2.0 * math.pi * sig_eps * sig_eps)
    for j in range(3):
        lm_j, _, _ = pp._eval_mnar_channel_vec(
            mu_m0[j] + b_grid, sig_eps, np.full_like(b_grid, alp_m[j]), np.full_like(b_grid, bet_m[j]), np.full_like(b_grid, pi0_m[j]), link="probit"
        )
        ll_b += lm_j
    mx_b = float(np.max(ll_b))
    ll_trap = mx_b + math.log(float(np.sum(np.exp(ll_b - mx_b)) * db))
    assert abs(ll_gh24 - ll_trap) < 1e-10, f"24-pt outer GH integral error: {abs(ll_gh24 - ll_trap):.2e}"

    eps_g = 1e-6
    g_fd = np.zeros(2, dtype=np.float64)
    for k in range(2):
        d = np.zeros(2, dtype=np.float64)
        d[k] = eps_g
        g_fd[k] = (_eval_plex_24gh(theta0 + d)[0] - _eval_plex_24gh(theta0 - d)[0]) / (2.0 * eps_g)
    assert float(np.max(np.abs(g_an - g_fd))) < 1e-7, f"Moving-node grad mismatch: an={g_an}, fd={g_fd}"


def test_carbon_attack_d1_16plex_tmt_pure_null() -> None:
    """Carbon Attack D1: 16x8 TMT pure null with sig_plex=0.70, sig_eps=0.25, 15% plex MCAR + 30% Probit MNAR."""
    Y, X, c, plex_ids, _ = _sim_tmt_mnar_panel(
        20261217,
        G=1000,
        n_plex=16,
        n_ch=8,
        sig_plex=0.70,
        sig_eps=0.25,
        p_plex_mcar=0.15,
        target_mnar=0.30,
        n_de=0,
    )
    res_cl = run_proteomics_gh_mnar_de(Y, X, c, clusters=plex_ids, return_evidence=True)
    res_no = run_proteomics_gh_mnar_de(Y, X, c, clusters=None, return_evidence=False)

    ok_cl = res_cl["testable"]
    gh_cl = res_cl["is_gh_mnar_rescued"]
    ok_no = res_no["testable"]
    assert int(np.sum(ok_cl)) >= 900
    assert int(np.sum(gh_cl)) >= 20, "Expected genuine MNAR boundary rescues in Step 3"

    fpr_cl = float(np.mean(res_cl["p_raw"][ok_cl] <= 0.05))
    fpr_gh = float(np.mean(res_cl["p_raw"][gh_cl] <= 0.05))
    n_bh_cl = int(np.sum(ok_cl & (res_cl["q_bh"] <= 0.05)))
    n_fdr_cl = int(np.sum(ok_cl & (res_cl["q_fdr"] <= 0.05)))

    fpr_no = float(np.mean(res_no["p_raw"][ok_no] <= 0.05))
    n_bh_no = int(np.sum(ok_no & (res_no["q_bh"] <= 0.05)))
    both = ok_cl & ok_no
    max_p_diff = float(np.max(np.abs(res_cl["p_raw"][both] - res_no["p_raw"][both])))
    med_p_diff = float(np.median(np.abs(res_cl["p_raw"][both] - res_no["p_raw"][both])))

    assert fpr_cl <= 0.07, f"Clustered FPR@0.05 inflated: {fpr_cl:.4f}"
    assert fpr_gh <= 0.10, f"Clustered Step 3 GH-16 FPR@0.05 inflated: {fpr_gh:.4f}"
    assert n_bh_cl == 0, f"Expected 0 BH FPs on Attack D1 null, got {n_bh_cl}"
    assert n_fdr_cl == 0, f"Expected 0 q_fdr FPs on Attack D1 null, got {n_fdr_cl}"

    # Verify Attack D1 really breaks unclustered inference and clusters=plex_ids differs dramatically
    assert fpr_no >= 0.30 and n_bh_no >= 200, f"Attack D1 unclustered baseline too mild: fpr={fpr_no:.3f}, bh={n_bh_no}"
    assert max_p_diff > 0.50 and med_p_diff > 0.15, f"p_raw barely changed: max={max_p_diff:.4f}, med={med_p_diff:.4f}"

    # Verify Layer 2 DonorEvidence signflip receipt replay on BOTH Step 1 and Step 3 proteins
    ev = res_cl["donor_evidence"]
    assert ev is not None and ev.design_type == "signflip" and len(ev.donor_ids) == 16
    p2_idx = int(np.flatnonzero(ok_cl & (~gh_cl))[0])
    gh_idx = int(np.flatnonzero(gh_cl)[0])
    for idx in (p2_idx, gh_idx):
        rec = generate_feature_receipt(
            ev,
            feature=idx,
            effect=float(res_cl["lfc_log2"][idx]),
            se=float(res_cl["se_log2"][idx]),
            stat=float(res_cl["t_stat"][idx]),
            df=float(res_cl["df_eff"][idx]),
            p_param=float(res_cl["p_raw"][idx]),
            q_val=float(res_cl["q_fdr"][idx]),
        )
        rep = verify_receipt_replay(rec)
        assert rep["verified"], f"Layer 2 clustered receipt replay failed for idx={idx}: {rep}"


def test_heavy_mnar_boundary_and_heavy_tail_t3_pure_nulls() -> None:
    """Dedicated Step 3 stress test: hundreds of low-abundance boundary rows under Gaussian & heavy-tail t3 plex RE."""
    for seed, heavy_t3, eb_mode in ((42, False, "two_sided"), (101, True, "upward_safe")):
        Y, X, c, plex_ids, _ = _sim_tmt_mnar_panel(
            seed,
            G=500,
            n_plex=16,
            n_ch=8,
            sig_plex=0.70,
            sig_eps=0.25,
            p_plex_mcar=0.15,
            low_only=True,
            heavy_t3=heavy_t3,
        )
        res = run_proteomics_gh_mnar_de(
            Y, X, c, clusters=plex_ids, eb_mode=eb_mode, return_evidence=False
        )
        ok = res["testable"]
        gh = res["is_gh_mnar_rescued"]
        assert int(np.sum(gh)) >= 80, f"Expected >= 80 Step 3 boundary rows, got {int(np.sum(gh))}"
        fpr_all = float(np.mean(res["p_raw"][ok] <= 0.05))
        fpr_gh = float(np.mean(res["p_raw"][gh] <= 0.05))
        n_bh = int(np.sum(ok & (res["q_bh"] <= 0.05)))
        assert fpr_all <= 0.075, f"seed={seed} heavy_t3={heavy_t3}: FPR_all={fpr_all:.4f}"
        assert fpr_gh <= 0.08, f"seed={seed} heavy_t3={heavy_t3}: FPR_gh={fpr_gh:.4f}"
        assert n_bh == 0, f"seed={seed} heavy_t3={heavy_t3}: {n_bh} BH FPs"


def test_true_signal_power_and_mnar_boundary_de_recovery() -> None:
    """16-plex TMT with 50 true DE proteins (incl. MNAR boundary-censored): TPR >= 0.70, FDR <= 0.08."""
    Y, X, c, plex_ids, is_de = _sim_tmt_mnar_panel(
        777,
        G=1000,
        n_plex=16,
        n_ch=8,
        sig_plex=0.50,
        sig_eps=0.25,
        p_plex_mcar=0.15,
        target_mnar=0.30,
        n_de=50,
        de_lfc=2.2,
    )
    # Also inject an explicit giant +8 log2FC 0v8 boundary biomarker at row 0 (H0 sits on MCAR plateau!)
    rng_g = np.random.default_rng(778)
    Y[0, :64] = np.nan
    Y[0, 64:] = 25.0 + np.repeat(rng_g.normal(0.0, 0.50, size=8), 8) + rng_g.normal(0.0, 0.25, size=64)

    res = run_proteomics_gh_mnar_de(Y, X, c, clusters=plex_ids, return_evidence=False)
    ok = res["testable"]
    gh = res["is_gh_mnar_rescued"]
    disc = ok & (res["q_bh"] <= 0.05)

    tp = int(np.sum(disc & is_de))
    fp = int(np.sum(disc & (~is_de)))
    tpr = tp / float(np.sum(is_de))
    fdr = fp / float(max(tp + fp, 1))

    gh_de_resc = int(np.sum(gh & is_de))
    gh_de_tp = int(np.sum(disc & gh & is_de))

    assert tpr >= 0.70, f"Expected TPR >= 0.70 at BH 0.05, got {tpr:.3f} ({tp}/50)"
    assert fdr <= 0.08, f"Expected empirical FDR <= 0.08, got {fdr:.3f} (fp={fp}, tp={tp})"
    assert gh_de_resc >= 5, f"Expected >= 5 MNAR boundary DE proteins rescued in Step 3, got {gh_de_resc}"
    assert gh_de_tp >= 4, f"Expected >= 4 Step 3 MNAR boundary DE proteins discovered at BH 0.05, got {gh_de_tp}/{gh_de_resc}"

    # Verify giant 0v8 biomarker escaped H0 MCAR plateau and was cleanly rescued & discovered
    assert bool(gh[0]) and bool(ok[0]) and bool(disc[0]), "Giant 0v8 biomarker must be rescued and BH-discovered"
    assert res["lfc_log2"][0] > 3.0 and res["p_raw"][0] < 0.005


def test_cluster_identifiability_and_untestable_guards() -> None:
    """Boundary proteins lacking >= 2 informative/replicated clusters (including H1 unit-leverage) must be untestable."""
    rng = np.random.default_rng(314)
    G, n_plex, n_ch = 120, 16, 8
    N = n_plex * n_ch
    plex_ids = np.repeat(np.arange(n_plex, dtype=np.int64), n_ch)
    arm = np.repeat(np.array([0] * 8 + [1] * 8, dtype=np.float64), n_ch)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)

    base_mu = rng.uniform(18.5, 25.0, size=G)
    Y = base_mu[:, None] + rng.normal(0.0, 0.5, size=(G, n_plex))[:, plex_ids] + rng.normal(0.0, 0.2, size=(G, N))
    Y[rng.random((G, n_plex))[:, plex_ids] < 0.15] = np.nan
    Y[rng.random((G, N)) > (1.0 - norm_sf(-1.2 * 19.5 + 1.2 * Y))] = np.nan

    # Row 0: 0v1 plex (8 observed channels all inside ONE single plex!) -> UNTESTABLE
    Y[0] = np.nan
    Y[0, 64:72] = 24.0 + rng.normal(0.0, 0.15, size=8)
    # Row 1: All-NaN -> UNTESTABLE
    Y[1] = np.nan
    # Row 2: Single observed channel -> UNTESTABLE
    Y[2] = np.nan
    Y[2, 70] = 23.5
    # Row 3: High-abundance pure-MCAR 1v6 trap (1 obs ctrl plex at 25.5 + 7 missing ctrl plexes vs 6 obs trt plexes at 25.5)
    Y[3] = np.nan
    Y[3, 0:8] = 25.5 + rng.normal(0.0, 0.15, size=8)
    Y[3, 64:112] = 25.5 + rng.normal(0.0, 0.15, size=48)

    res = run_proteomics_gh_mnar_de(Y, X, c, clusters=plex_ids, return_evidence=False)
    for row_idx, label in ((0, "0v1 single-plex"), (1, "all-NaN"), (2, "n_obs=1"), (3, "high-abund 1v6 MCAR")):
        assert not bool(res["testable"][row_idx]), f"{label} must be untestable (got p={res['p_raw'][row_idx]})"
        assert not bool(res["is_gh_mnar_rescued"][row_idx])
        assert np.isnan(res["p_raw"][row_idx])

    # H1 unit-leverage trap (4 ctrl vs 8 trt plexes: 1 obs ctrl plex at 24.0 + 3 missing ctrl vs 8 trt at 19.0) -> UNTESTABLE!
    P_c, P_t, m_ul = 4, 8, 8
    N_ul = (P_c + P_t) * m_ul
    px_ul = np.repeat(np.arange(P_c + P_t, dtype=np.int64), m_ul)
    arm_ul = np.repeat(np.array([0] * P_c + [1] * P_t, dtype=np.float64), m_ul)
    X_ul = np.column_stack([np.ones(N_ul, dtype=np.float64), arm_ul])
    Y_ul = np.empty((105, N_ul), dtype=np.float64)
    for g in range(100):
        Y_ul[g] = 20.0 + rng.normal(0.0, 0.5, P_c + P_t)[px_ul] + rng.normal(0.0, 0.25, N_ul)
        p_o = 1.0 / (1.0 + np.exp(-(Y_ul[g] - 19.0) * 1.5))
        Y_ul[g, rng.random(N_ul) > p_o] = np.nan
    for g in range(100, 105):
        Y_ul[g] = np.nan
        Y_ul[g, :m_ul] = 24.0 + rng.normal(0.0, 0.2, m_ul)
        Y_ul[g, P_c * m_ul :] = 19.0 + rng.normal(0.0, 0.2, P_t * m_ul)
    res_ul = run_proteomics_gh_mnar_de(Y_ul, X_ul, c, clusters=px_ul, return_evidence=False)
    for g in range(100, 105):
        assert not bool(res_ul["testable"][g]), f"H1 unit-leverage row {g} must be untestable (got p={res_ul['p_raw'][g]})"
        assert not bool(res_ul["is_gh_mnar_rescued"][g])
        assert np.isnan(res_ul["p_raw"][g])

    # 2-cluster unreplicated design (1 ctrl plex vs 1 trt plex, 8 channels each) -> ALL untestable!
    Y2 = Y[:, :16].copy()
    X2 = np.column_stack([np.ones(16), np.array([0] * 8 + [1] * 8, dtype=np.float64)])
    px2 = np.array([0] * 8 + [1] * 8, dtype=np.int64)
    Y2[0, :8] = np.nan
    Y2[0, 8:] = 22.0 + rng.normal(0.0, 0.2, size=8)
    res2 = run_proteomics_gh_mnar_de(Y2, X2, c, clusters=px2, return_evidence=False)
    assert int(np.sum(res2["testable"])) == 0, "1v1 two-cluster design has zero cluster replication and must be untestable"

    # Unbalanced 1 ctrl plex vs 7 trt plexes: 0v7 boundary protein has unit leverage on ctrl arm -> UNTESTABLE!
    Y_ub = Y[:, 56:120].copy()
    X_ub = X[56:120].copy()
    px_ub = plex_ids[56:120].copy()
    Y_ub[0, :8] = np.nan
    Y_ub[0, 8:] = 22.0 + rng.normal(0.0, 0.2, size=56)
    res_ub = run_proteomics_gh_mnar_de(Y_ub, X_ub, c, clusters=px_ub, return_evidence=False)
    assert not bool(res_ub["testable"][0]), "1-ctrl-plex vs 7-trt-plex 0v7 must be untestable"


def test_unbalanced_heteroscedastic_4v12_cr2_calibration() -> None:
    """Contrast-specific Pustejovsky-Tipton CR2 dispersion & Satterthwaite df match exact formulas on 4v12 hetero."""
    n0, n1 = 4, 12
    cl16 = np.arange(16, dtype=np.int64)
    arm = (cl16 >= n0).astype(np.float64)
    v_c = arm - float(np.mean(arm))
    q_null = np.full((16, 1), 1.0 / 4.0, dtype=np.float64)
    v_m = 1.0 / n0 + 1.0 / n1
    df_exact = (v_m * v_m) / ((1.0 / n0) ** 2 / (n0 - 1) + (1.0 / n1) ** 2 / (n1 - 1))

    rng = np.random.default_rng(100)
    Y_draws = rng.standard_normal((200, 16)) * np.concatenate([np.full(n0, 3.0), np.full(n1, 0.3)])
    deffs = []
    for i in range(200):
        y_i = Y_draws[i]
        r = pp._fit_hier_gh_mnar_clustered_row(
            y_i,
            q_null,
            v_c,
            cl16,
            16,
            None,
            0.0,
            1.0,
            np.zeros(16),
            np.ones(16),
            np.zeros(16),
            0.0,
            tau_beta=10000.0,
        )
        assert r is not None
        s0 = float(np.var(y_i[:n0], ddof=1))
        s1 = float(np.var(y_i[n0:], ddof=1))
        deff_c_ex = (s0 / n0 + s1 / n1) / v_m
        deff_tr_ex = 0.5 * (s0 + s1)
        deff_ex = max(deff_c_ex, deff_tr_ex)
        assert abs(r["deff_h1"] - deff_ex) < 1e-5, f"row {i}: got {r['deff_h1']} vs exact {deff_ex}"
        assert abs(r["df_raw"] - df_exact) < 1e-5, f"row {i}: got df {r['df_raw']} vs exact {df_exact}"
        deffs.append(r["deff_h1"])
    mean_deff = float(np.mean(deffs))
    assert 5.5 <= mean_deff <= 8.2, f"Expected mean contrast CR2 dispersion near 6.77, got {mean_deff:.3f}"

    # End-to-end 4v12 heteroscedastic MNAR null (SD=1.0 vs 0.5): 0 Step 3 BH FPs & calibrated FPR
    rng_m = np.random.default_rng(1001)
    N_m = (n0 + n1) * 8
    px_m = np.repeat(np.arange(n0 + n1, dtype=np.int64), 8)
    arm_m = np.repeat(np.array([0] * n0 + [1] * n1, dtype=np.float64), 8)
    X_m = np.column_stack([np.ones(N_m), arm_m])
    c_m = np.array([0.0, 1.0])
    G_m = 450
    base_mu = np.concatenate([rng_m.uniform(21.0, 24.5, 110), rng_m.uniform(17.8, 19.5, G_m - 110)])
    b_m = np.hstack([rng_m.normal(0.0, 1.0, (G_m, n0)), rng_m.normal(0.0, 0.5, (G_m, n1))])
    Y_m = base_mu[:, None] + b_m[:, px_m] + rng_m.normal(0.0, 0.25, (G_m, N_m))
    Y_m[rng_m.random((G_m, n0 + n1))[:, px_m] < 0.10] = np.nan
    Y_m[rng_m.random((G_m, N_m)) > (1.0 - norm_sf(-1.2 * 19.5 + 1.2 * Y_m))] = np.nan
    res_m = run_proteomics_gh_mnar_de(Y_m, X_m, c_m, clusters=px_m, return_evidence=False)
    gh_m = res_m["is_gh_mnar_rescued"]
    assert int(np.sum(gh_m)) >= 80
    assert float(np.mean(res_m["p_raw"][gh_m] <= 0.05)) <= 0.08
    assert int(np.sum(gh_m & (res_m["q_bh"] <= 0.05))) == 0


def test_clustered_invariances_validation_and_tobit_forwarding() -> None:
    """Binary & continuous GL(F), contrast-scale, cluster-label, permutation invariances + validation + tobit forwarding."""
    Y, X, c, plex_ids, _ = _sim_tmt_mnar_panel(2026, G=160, n_plex=12, n_ch=6, sig_plex=0.60, low_only=True)
    r0 = run_proteomics_gh_mnar_de(Y, X, c, clusters=plex_ids, return_evidence=False)
    assert int(np.sum(r0["is_gh_mnar_rescued"])) >= 10

    # Binary GL(F) transformation X' = X A, c' = A^T c
    A = np.array([[1.2, -0.5], [0.4, 2.3]], dtype=np.float64)
    r_gl = run_proteomics_gh_mnar_de(Y, X @ A, A.T @ c, clusters=plex_ids, return_evidence=False)
    assert np.array_equal(r0["testable"], r_gl["testable"])
    ok = r0["testable"]
    gh = r0["is_gh_mnar_rescued"]
    assert float(np.max(np.abs(r0["p_raw"][ok] - r_gl["p_raw"][ok]))) < 1e-5
    assert float(np.max(np.abs(r0["p_raw"][gh] - r_gl["p_raw"][gh]))) < 1e-10
    assert float(np.max(np.abs(r0["lfc_log2"][ok] - r_gl["lfc_log2"][ok]))) < 1e-5
    assert float(np.max(np.abs(r0["lfc_log2"][gh] - r_gl["lfc_log2"][gh]))) < 1e-10

    # Contrast scaling c' = 3.5 * c
    lam = 3.5
    r_sc = run_proteomics_gh_mnar_de(Y, X, lam * c, clusters=plex_ids, return_evidence=False)
    assert float(np.max(np.abs(r0["p_raw"][ok] - r_sc["p_raw"][ok]))) < 1e-6
    assert float(np.max(np.abs(r0["p_raw"][gh] - r_sc["p_raw"][gh]))) < 1e-10
    assert float(np.max(np.abs(lam * r0["lfc_log2"][ok] - r_sc["lfc_log2"][ok]))) < 1e-5
    assert float(np.max(np.abs(lam * r0["se_log2"][ok] - r_sc["se_log2"][ok]))) < 1e-5

    # Continuous-design GL(F) recoding invariance (dose * 0.1 & dose * 1e-6) WITH Step 3 rescues & effect check
    rng_c = np.random.default_rng(123)
    P_c, m_c = 12, 6
    N_c = P_c * m_c
    px_c = np.repeat(np.arange(P_c, dtype=np.int64), m_c)
    dose = np.repeat(np.linspace(-1.0, 1.0, P_c), m_c)
    Xc1 = np.column_stack([np.ones(N_c), dose])
    Xc2 = np.column_stack([np.ones(N_c), dose * 0.1])
    Xc3 = np.column_stack([np.ones(N_c), dose * 1e-6])
    Yc = np.empty((80, N_c), dtype=np.float64)
    for g in range(80):
        b = rng_c.normal(0.0, 0.45, P_c)
        eff = 2.0 if g < 15 else 0.0
        base = 18.0 if g < 35 else 21.5
        Yc[g] = base + eff * dose + b[px_c] + rng_c.normal(0.0, 0.25, N_c)
        Yc[g, rng_c.random(N_c) > (1.0 - norm_sf(-1.3 * 19.2 + 1.3 * Yc[g]))] = np.nan
    # Explicit Step 3 MNAR boundary dose-response protein at row 0 (low-dose plexes 0..5 all missing, high-dose rising)
    Yc[0, : 6 * m_c] = np.nan
    Yc[0, 6 * m_c :] = 21.5 + 1.8 * dose[6 * m_c :] + rng_c.normal(0.0, 0.3, 6)[px_c[6 * m_c :] - 6] + rng_c.normal(0.0, 0.2, 6 * m_c)
    rc1 = run_proteomics_gh_mnar_de(Yc, Xc1, np.array([0.0, 1.0]), clusters=px_c, return_evidence=False)
    rc2 = run_proteomics_gh_mnar_de(Yc, Xc2, np.array([0.0, 0.1]), clusters=px_c, return_evidence=False)
    rc3 = run_proteomics_gh_mnar_de(Yc, Xc3, np.array([0.0, 1e-6]), clusters=px_c, return_evidence=False)
    rc2u = run_proteomics_gh_mnar_de(Yc, Xc2, np.array([0.0, 1.0]), clusters=px_c, return_evidence=False)
    # Full GL(F) extreme global design+contrast rescaling (1e-11 * X, 1e-11 * c) with strong dose trend
    Yc_tr = Yc + 2.0 * dose[None, :]
    rt1 = run_proteomics_gh_mnar_de(Yc_tr, Xc1, np.array([0.0, 1.0]), clusters=px_c, return_evidence=False)
    rt_sm = run_proteomics_gh_mnar_de(Yc_tr, 1e-11 * Xc1, 1e-11 * np.array([0.0, 1.0]), clusters=px_c, return_evidence=False)
    gh_c = rc1["is_gh_mnar_rescued"]
    ok_c = rc1["testable"]
    assert int(np.sum(gh_c)) >= 2, "Expected genuine Step 3 rescues on continuous design"
    assert np.array_equal(ok_c, rc2["testable"]) and np.array_equal(gh_c, rc2["is_gh_mnar_rescued"])
    assert np.array_equal(ok_c, rc3["testable"]) and np.array_equal(gh_c, rc3["is_gh_mnar_rescued"])
    assert np.array_equal(ok_c, rc2u["testable"]) and np.array_equal(gh_c, rc2u["is_gh_mnar_rescued"])
    assert np.array_equal(rt1["testable"], rt_sm["testable"])
    assert np.array_equal(rt1["is_gh_mnar_rescued"], rt_sm["is_gh_mnar_rescued"])
    ok_rt = rt1["testable"]
    assert float(np.max(np.abs(rt1["p_raw"][ok_rt] - rt_sm["p_raw"][ok_rt]))) < 1e-9
    assert float(np.max(np.abs(rt1["lfc_log2"][ok_rt] - rt_sm["lfc_log2"][ok_rt]))) < 1e-9
    assert float(np.max(np.abs(rc1["p_raw"][ok_c] - rc2["p_raw"][ok_c]))) < 1e-9
    assert float(np.max(np.abs(rc1["p_raw"][ok_c] - rc3["p_raw"][ok_c]))) < 1e-9
    assert float(np.max(np.abs(rc1["p_raw"][ok_c] - rc2u["p_raw"][ok_c]))) < 1e-9
    assert float(np.max(np.abs(rc1["lfc_log2"][ok_c] - rc2["lfc_log2"][ok_c]))) < 1e-9
    assert float(np.max(np.abs(rc1["lfc_log2"][ok_c] - rc3["lfc_log2"][ok_c]))) < 1e-9
    assert bool(ok_c[0]) and rc1["lfc_log2"][0] > 1.0 and rc1["p_raw"][0] < 0.05

    # String cluster relabeling + column permutation invariance
    rng = np.random.default_rng(999)
    perm = rng.permutation(Y.shape[1])
    str_labels = [f"TMT_Plex_{int(p):02d}" for p in plex_ids[perm]]
    r_perm = run_proteomics_gh_mnar_de(Y[:, perm], X[perm], c, clusters=str_labels, return_evidence=False)
    assert np.array_equal(r0["testable"], r_perm["testable"])
    assert float(np.max(np.abs(r0["p_raw"][ok] - r_perm["p_raw"][ok]))) < 1e-6
    assert float(np.max(np.abs(r0["p_raw"][gh] - r_perm["p_raw"][gh]))) < 1e-10
    assert float(np.max(np.abs(r0["lfc_log2"][ok] - r_perm["lfc_log2"][ok]))) < 1e-5

    # Forwarding via run_tobit_mnar_de(..., mnar_engine="gh_mnar", clusters=...)
    r_fwd = run_tobit_mnar_de(
        Y,
        X,
        c,
        mnar_engine="gh_mnar",
        clusters=plex_ids,
        lod_variance_inflation=1.0,
        tol=1e-7,
        return_evidence=False,
    )
    assert float(np.max(np.abs(r0["p_raw"][ok] - r_fwd["p_raw"][ok]))) < 1e-12

    # Input validation errors (including tau_beta underflow guard)
    with pytest.raises(ValueError, match="clusters length"):
        run_proteomics_gh_mnar_de(Y, X, c, clusters=plex_ids[:-1], return_evidence=False)
    with pytest.raises(ValueError, match="at least 2 unique clusters"):
        run_proteomics_gh_mnar_de(Y, X, c, clusters=np.zeros(Y.shape[1], dtype=np.int64), return_evidence=False)
    bad_cl = [None if i == 0 else f"P{int(p)}" for i, p in enumerate(plex_ids)]
    with pytest.raises(ValueError, match="missing identifiers"):
        run_proteomics_gh_mnar_de(Y, X, c, clusters=bad_cl, return_evidence=False)
    with pytest.raises(ValueError, match="tau_beta"):
        run_proteomics_gh_mnar_de(Y[:5], X, c, clusters=plex_ids, tau_beta=1e-200, return_evidence=False)


def test_pooled_nuisance_invariance_and_panel_phipson() -> None:
    """Pooled Baltagi variance components are feature-order invariant & unbiased; block MCAR matches anchor pool; Phipson is panel-wide."""
    rng = np.random.default_rng(7)
    P6, m6 = 16, 6
    N6 = P6 * m6
    plex6 = np.repeat(np.arange(P6, dtype=np.int64), m6)
    X6a = np.column_stack([np.ones(N6), np.repeat(np.array([0] * 8 + [1] * 8, dtype=np.float64), m6)])

    # 1. Feature-order reversal on 800 alternating low/high-variance rows -> bit-exact match
    Y6a = np.empty((800, N6), dtype=np.float64)
    for g in range(800):
        sb = 0.2 if g % 2 == 0 else 1.2
        se = 0.15 if g % 2 == 0 else 0.55
        Y6a[g] = 20.0 + rng.normal(0.0, sb, P6)[plex6] + rng.normal(0.0, se, N6)
    vp6 = np.ones(800, dtype=bool)
    ma6 = np.nanmean(Y6a, axis=1)
    sb1, se1, pp1 = pp._estimate_cluster_variance_components(Y6a, X6a, vp6, ma6, plex6, P6, pi0_glob=0.10)
    sb2, se2, pp2 = pp._estimate_cluster_variance_components(Y6a[::-1], X6a, vp6[::-1], ma6[::-1], plex6, P6, pi0_glob=0.10)
    assert sb1 == sb2 and se1 == se2 and pp1 == pp2

    # 2. Mixed within+between covariate: Baltagi FE eliminates b_p leakage into sig_eps (both nonzero & zero sig_eps)
    x_mix = np.repeat(rng.normal(0.0, 1.0, P6), m6) + rng.normal(0.0, 1.0, N6)
    X6b = np.column_stack([np.ones(N6), x_mix])
    Y6b = 20.0 + 0.5 * x_mix[None, :] + rng.normal(0.0, 0.80, (400, P6))[:, plex6] + rng.normal(0.0, 0.10, (400, N6))
    sb_m, se_m, _ = pp._estimate_cluster_variance_components(
        Y6b, X6b, np.ones(400, dtype=bool), np.mean(Y6b, axis=1), plex6, P6, pi0_glob=0.05
    )
    assert 0.68 <= sb_m <= 0.92, f"Expected sig_b near 0.80, got {sb_m:.4f}"
    assert 0.085 <= se_m <= 0.115, f"Expected unbiased sig_eps near 0.10, got {se_m:.4f}"

    Y6_zero = np.repeat(rng.normal(0.0, 1.0, (400, P6)), m6, axis=1)
    sb_z, se_z, _ = pp._estimate_cluster_variance_components(
        Y6_zero, X6b, np.ones(400, dtype=bool), np.mean(Y6_zero, axis=1), plex6, P6, pi0_glob=0.05
    )
    assert sb_z > 0.75 and abs(se_z - 0.01) < 1e-12, f"Zero-eps recovery failed: sb={sb_z}, se={se_z}"

    # 3. 40 complete anchors + 20 high-abundance one-arm-all-missing proteins -> block MCAR stays bounded by anchor pool
    Y6c = np.empty((60, N6), dtype=np.float64)
    Y6c[:40] = 20.0 + rng.normal(0.0, 0.5, (40, P6))[:, plex6] + rng.normal(0.0, 0.2, (40, N6))
    Y6c[40:] = 25.0 + rng.normal(0.0, 0.2, (20, N6))
    Y6c[40:, : 8 * m6] = np.nan
    vp6c = np.zeros(60, dtype=bool)
    vp6c[:40] = True
    _, _, pp_c = pp._estimate_cluster_variance_components(Y6c, X6a, vp6c, np.nanmean(Y6c, axis=1), plex6, P6, pi0_glob=0.10)
    assert pp_c <= 0.01, f"One-arm-missing rows contaminated pi_plex: {pp_c:.4f}"

    # 4. Panel-wide Phipson attenuation vs singleton regression check
    r_arr = np.ones(100, dtype=np.float64)
    r_arr[-1] = 6.0
    att_vec = pp._phipson_arm_attenuation(r_arr, np.full(100, 7.0), 20.0)
    att_one = pp._phipson_arm_attenuation(np.array([6.0]), np.array([7.0]), 20.0)
    assert float(att_vec[-1]) > 0.45 and float(att_one[0]) < 0.05


def test_within_plex_logistic_stratified_continuous_1col_and_outlier() -> None:
    """Exercise within-plex, logistic link (native vs python), stratified, 1-col Step 3, and same-link outlier spike."""
    # 1. Within-plex null (16 plexes, 4 ctrl + 4 trt inside each plex, strong sig_plex=0.70 cancels!)
    Yw, Xw, cw, pxw, _ = _sim_tmt_mnar_panel(
        888, G=300, n_plex=16, n_ch=8, sig_plex=0.70, sig_eps=0.25, low_only=True, within_plex=True
    )
    rw = run_proteomics_gh_mnar_de(Yw, Xw, cw, clusters=pxw, return_evidence=False)
    ok_w = rw["testable"]
    gh_w = rw["is_gh_mnar_rescued"]
    assert int(np.sum(gh_w)) >= 20
    assert float(np.mean(rw["p_raw"][ok_w] <= 0.05)) <= 0.075
    assert int(np.sum(ok_w & (rw["q_bh"] <= 0.05))) == 0

    # 2. Logistic link native vs pure-Python parity on small clustered panel
    Yl, Xl, cl, pxl, _ = _sim_tmt_mnar_panel(512, G=32, n_plex=8, n_ch=4, sig_plex=0.55, low_only=True)
    rl_nat = run_proteomics_gh_mnar_de(Yl, Xl, cl, clusters=pxl, gh_link="logistic", use_native=True, return_evidence=False)
    rl_py = run_proteomics_gh_mnar_de(Yl, Xl, cl, clusters=pxl, gh_link="logistic", use_native=False, return_evidence=False)
    assert np.array_equal(rl_nat["testable"], rl_py["testable"])
    ok_l = rl_nat["testable"]
    assert int(np.sum(rl_nat["is_gh_mnar_rescued"])) >= 3
    assert float(np.max(np.abs(rl_nat["p_raw"][ok_l] - rl_py["p_raw"][ok_l]))) < 1e-6

    # 3. Stratified multi-lab + 1-column paired-ratio (r0=0) clustered designs with explicit Step 3 validation
    rng = np.random.default_rng(606)
    N_s = 48
    px_s = np.repeat(np.arange(12, dtype=np.int64), 4)
    lab2 = np.repeat(np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.float64), 4)
    trt_s = np.repeat(np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=np.float64), 4)
    X_st = np.column_stack([np.ones(N_s), trt_s, lab2])
    c_st = np.array([0.0, 1.0, 0.0])
    Y_st = rng.uniform(18.5, 24.0, size=(80, 1)) + 0.8 * lab2[None, :] + rng.normal(0.0, 0.5, size=(80, 12))[:, px_s] + rng.normal(0.0, 0.2, size=(80, N_s))
    Y_st[rng.random((80, N_s)) > (1.0 - norm_sf(-1.2 * 19.5 + 1.2 * Y_st))] = np.nan
    Y_st[0, trt_s == 0] = np.nan
    Y_st[0, trt_s == 1] = 22.5 + 0.8 * lab2[trt_s == 1] + rng.normal(0.0, 0.25, size=24)
    r_st = run_proteomics_gh_mnar_de(Y_st, X_st, c_st, clusters=px_s, return_evidence=False)
    assert bool(r_st["testable"][0]) and bool(r_st["is_gh_mnar_rescued"][0])
    assert r_st["lfc_log2"][0] > 1.5 and r_st["p_raw"][0] < 0.05

    X_1c = np.ones((N_s, 1), dtype=np.float64)
    c_1c = np.array([1.0], dtype=np.float64)
    Y_1c = rng.normal(0.0, 0.4, size=(40, 12))[:, px_s] + rng.normal(0.0, 0.2, size=(40, N_s))
    Y_1c[0, :24] = np.nan
    Y_1c[0, 24:] = 3.0 + rng.normal(0.0, 0.2, size=24)
    r_1c = run_proteomics_gh_mnar_de(Y_1c, X_1c, c_1c, clusters=px_s, return_evidence=False)
    assert int(np.sum(r_1c["testable"])) >= 30
    assert bool(r_1c["testable"][0]) and r_1c["lfc_log2"][0] > 1.5 and r_1c["p_raw"][0] < 0.01

    # 4. Same-link single-channel +20 SD outlier spike inside a clustered pure-null Step 3 protein stays protected
    Yo, Xo, co, pxo, _ = _sim_tmt_mnar_panel(512, G=80, n_plex=8, n_ch=6, sig_plex=0.55, low_only=True)
    r_prob = run_proteomics_gh_mnar_de(Yo, Xo, co, clusters=pxo, gh_link="probit", return_evidence=False)
    gh_rows = np.flatnonzero(r_prob["is_gh_mnar_rescued"])
    assert gh_rows.size >= 5
    g_sp = int(gh_rows[0])
    Y_out = Yo.copy()
    obs_sp = np.flatnonzero(np.isfinite(Y_out[g_sp]))
    Y_out[g_sp, obs_sp[0]] += 10.0  # +20 SD single-channel spike
    r_out = run_proteomics_gh_mnar_de(Y_out, Xo, co, clusters=pxo, gh_link="probit", return_evidence=False)
    assert bool(r_out["testable"][g_sp]) and bool(r_out["is_gh_mnar_rescued"][g_sp])
    assert float(r_out["q_bh"][g_sp]) > 0.05, f"Outlier spike created false BH discovery: q={r_out['q_bh'][g_sp]}"


def test_unclustered_parity_and_receipt_02_zero_scipy() -> None:
    """Unclustered clusters=None passes audits/verify_receipt_02_proteomics.py cleanly under strict zero-SciPy."""
    runner = (
        "import runpy, sys; "
        "sys.modules['scipy'] = None; "
        f"runpy.run_path({str(REPO_ROOT / 'audits' / 'verify_receipt_02_proteomics.py')!r}, run_name='__main__')"
    )
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "ALL RECEIPT 02 AUDIT CHECKS PASSED" in proc.stdout
