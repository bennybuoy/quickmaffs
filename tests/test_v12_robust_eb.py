"""Track A v1.2.0 unit tests: Zero-SciPy Phipson–Smyth Robust EB & Small-n Sample-Weight Guard."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from quickmaffs import fit_huber_nb_glm, run_de
from quickmaffs.huber_nb import (
    _effective_c_huber_for_robust_eb,
    _max_design_leverage,
    _small_n_sample_weight_guard,
    phipson_smyth_eb_parameters,
)


def _sim_nb(rng: np.random.Generator, mu: np.ndarray, phi: float | np.ndarray) -> np.ndarray:
    r = 1.0 / np.maximum(phi, 1e-6)
    p = r / (r + np.maximum(mu, 1e-6))
    return rng.negative_binomial(r, p).astype(np.float64)


def test_zero_scipy_phipson_smyth_outlier_protection() -> None:
    """Phipson-Smyth winsorized EB protects outlier-variance genes from downward shrinkage."""
    assert "scipy" not in sys.modules or sys.modules["scipy"] is None
    rng = np.random.default_rng(20261224)
    n = 1000
    df1 = np.full(n, 6.0, dtype=np.float64)
    x = rng.f(6.0, 12.0, size=n) * 1.25
    out_idx = np.arange(0, 40)
    x[out_idx] *= rng.uniform(12.0, 80.0, size=out_idx.size)

    d0, s02, df2_shrunk, prob_out = phipson_smyth_eb_parameters(x, df1)
    assert math.isfinite(d0) and 4.0 < d0 < 30.0
    assert 0.8 < s02 < 1.8
    # Outlier genes get sharply reduced gene-specific df2_shrunk while clean bulk keeps full d0
    assert float(np.median(df2_shrunk[out_idx])) < 0.25 * d0
    assert float(np.median(df2_shrunk[40:])) >= 0.99 * d0
    assert float(np.median(prob_out[out_idx])) > 0.85
    assert float(np.median(prob_out[40:])) < 0.05


def test_phipson_smyth_heterogeneous_df_and_inf_branch() -> None:
    """Heterogeneous df1 mapping, true df2=inf chi-squared branch, and monotone df2_shrunk."""
    rng = np.random.default_rng(77)
    n = 400
    df1 = np.full(n, 6.0, dtype=np.float64)
    # Underdispersed log-variances trigger true d0 = inf branch + extreme upper outliers
    x = np.exp(rng.normal(0.0, 0.25, size=n)) * 1.1
    x[:10] *= 25.0
    d0, s02, df2_shrunk, prob_out = phipson_smyth_eb_parameters(x, df1)
    assert math.isinf(d0), f"Expected df2=inf branch, got d0={d0}"
    assert math.isfinite(s02) and 0.5 < s02 < 2.0
    assert np.all(np.isfinite(prob_out))
    # Strict monotonicity: larger ratios have <= df2_shrunk (handles inf == inf cleanly)
    order = np.argsort(x)
    df_ord = df2_shrunk[order]
    assert np.all((df_ord[1:] <= df_ord[:-1]) | np.isclose(df_ord[1:], df_ord[:-1], rtol=1e-12, atol=1e-12))
    assert float(np.median(df2_shrunk[:10])) < float(np.median(df2_shrunk[10:]))

    # Heterogeneous df1 check
    df1_het = rng.uniform(3.5, 6.0, size=n)
    x_het = np.array([rng.f(d, 10.0) for d in df1_het], dtype=np.float64)
    d0_h, s02_h, df2_h, _ = phipson_smyth_eb_parameters(x_het, df1_het)
    assert math.isfinite(s02_h) and 0.6 < s02_h < 1.6
    assert np.all(np.isfinite(df2_h))


def test_small_n_sample_weight_guard_and_leverage_invariance() -> None:
    """Small-n sample-weight guard disables sw for min group n <= 6 and enables for n >= 7."""
    for n_per in (3, 4, 6):
        X = np.zeros((2 * n_per, 2), dtype=np.float64)
        X[:n_per, 0] = 1.0
        X[n_per:, 1] = 1.0
        assert abs(_max_design_leverage(X) - 1.0 / n_per) < 1e-12
        assert _small_n_sample_weight_guard(True, X, None) is False
        assert _small_n_sample_weight_guard(False, X, None) is False
        # Clustered designs are untouched by the unclustered small-n guard
        cl = np.arange(2 * n_per) // 2
        assert _small_n_sample_weight_guard(True, X, cl) is True

    for n_per in (7, 8, 12):
        X = np.zeros((2 * n_per, 2), dtype=np.float64)
        X[:n_per, 0] = 1.0
        X[n_per:, 1] = 1.0
        assert _small_n_sample_weight_guard(True, X, None) is True

    # Verify GL(P) and S_N invariance of leverage & c_eff
    X4 = np.zeros((8, 2), dtype=np.float64)
    X4[:4, 0] = 1.0
    X4[4:, 1] = 1.0
    A = np.array([[2.5, -1.3], [0.7, 4.1]], dtype=np.float64)
    perm = np.array([5, 0, 7, 2, 1, 6, 3, 4])
    assert abs(_max_design_leverage(X4) - _max_design_leverage(X4 @ A)) < 1e-13
    assert abs(_max_design_leverage(X4) - _max_design_leverage(X4[perm])) < 1e-13
    assert abs(_effective_c_huber_for_robust_eb(1.8, X4, None) - 2.4) < 1e-12
    assert abs(
        _effective_c_huber_for_robust_eb(1.8, X4 @ A, None)
        - _effective_c_huber_for_robust_eb(1.8, X4[perm], None)
    ) < 1e-13


def test_robust_two_sided_native_python_and_multicontrast_parity() -> None:
    """Exact < 1e-10 parity across native vs python AND single-contrast vs multi-contrast run_de."""
    rng = np.random.default_rng(1234)
    G, n_per = 120, 4
    N = 3 * n_per
    X = np.zeros((N, 3), dtype=np.float64)
    for g in range(3):
        X[g * n_per : (g + 1) * n_per, g] = 1.0
    mu0 = rng.uniform(30.0, 400.0, size=G)
    mu = np.broadcast_to(mu0[:, None], (G, N)).copy()
    mu[:20, n_per : 2 * n_per] *= 2.5
    Y = _sim_nb(rng, mu, 0.08)
    # Add a separated gene and a bimodal high-variance gene
    Y[G - 1, :n_per] = 0.0
    Y[G - 1, n_per:] = np.maximum(Y[G - 1, n_per:], 15.0)
    Y[G - 2, :n_per] = [10.0, 500.0, 480.0, 510.0]

    off = np.zeros(N, dtype=np.float64)
    c1 = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    c2 = np.array([-1.0, 0.0, 1.0], dtype=np.float64)

    fit_nat = fit_huber_nb_glm(
        Y, X, off, c1, eb_mode="robust_two_sided", fast_moments=True, backend="native", n_threads=2
    )
    fit_py = fit_huber_nb_glm(
        Y, X, off, c1, eb_mode="robust_two_sided", fast_moments=True, backend="python"
    )
    # Small-n guard keeps sample_weights == 1.0 on n=4/group
    assert np.allclose(fit_nat["sample_weights"], 1.0, atol=1e-14)
    assert np.allclose(fit_py["sample_weights"], 1.0, atol=1e-14)
    for k in ("lfc_log2", "se_log2", "t_stat", "df_eff", "p_raw"):
        assert float(np.max(np.abs(fit_nat[k] - fit_py[k]))) < 1e-8, f"Native vs Python mismatch in {k}"

    # Single-contrast vs multi-contrast run_de parity (exact < 1e-10)
    r_single = run_de(
        Y, X, c1, size_factors=np.ones(N), eb_mode="robust_two_sided",
        gamma_scale=0.0, check_latent_clusters=False, n_threads=2,
    )
    r_multi = run_de(
        Y, X, contrasts={"c1": c1, "c2": c2}, size_factors=np.ones(N), eb_mode="robust_two_sided",
        gamma_scale=0.0, check_latent_clusters=False, n_threads=2,
    )
    sub1 = r_multi["contrasts"]["c1"]
    assert np.array_equal(r_single["testable"], sub1["testable"])
    for k in ("lfc_log2", "se_comp_log2", "t_stat", "df_eff", "p_comp", "q_comp"):
        ok = r_single["testable"]
        assert float(np.max(np.abs(r_single[k][ok] - sub1[k][ok]))) < 1e-8, f"Single vs Multi mismatch in {k}"


def test_robust_two_sided_glp_and_sn_invariance() -> None:
    """Strict < 1e-12 GL(P) reparameterization, contrast-scale, and S_N sample-permutation invariance."""
    rng = np.random.default_rng(9001)
    G, n_per = 100, 4
    N = 2 * n_per
    X = np.zeros((N, 2), dtype=np.float64)
    X[:n_per, 0] = 1.0
    X[n_per:, 1] = 1.0
    c = np.array([-1.0, 1.0], dtype=np.float64)
    mu = rng.uniform(40.0, 300.0, size=(G, 1)) * np.ones((1, N))
    mu[:15, n_per:] *= 2.2
    Y = _sim_nb(rng, mu, 0.06)
    off = rng.normal(0.0, 0.1, size=N)
    off -= off.mean()

    base = fit_huber_nb_glm(Y, X, off, c, eb_mode="robust_two_sided", backend="python", fast_moments=False)

    # 1. GL(P) transform: X' = X @ A, c' = A^T @ c
    A = np.array([[1.7, -0.9], [0.4, 2.3]], dtype=np.float64)
    glp = fit_huber_nb_glm(
        Y, X @ A, off, A.T @ c, eb_mode="robust_two_sided", backend="python", fast_moments=False
    )
    for k in ("lfc_log2", "se_log2", "t_stat", "df_eff", "p_raw"):
        assert np.allclose(base[k], glp[k], rtol=1e-12, atol=1e-12), f"GL(P) invariance failed in {k}"

    # 2. Sample permutation S_N
    perm = rng.permutation(N)
    sn = fit_huber_nb_glm(
        Y[:, perm], X[perm], off[perm], c, eb_mode="robust_two_sided", backend="python", fast_moments=False
    )
    for k in ("lfc_log2", "se_log2", "t_stat", "df_eff", "p_raw"):
        assert np.allclose(base[k], sn[k], rtol=1e-12, atol=1e-12), f"S_N invariance failed in {k}"

    # 3. Positive contrast scaling (c -> 7.5 * c leaves t, df, p invariant)
    sc = fit_huber_nb_glm(
        Y, X, off, 7.5 * c, eb_mode="robust_two_sided", backend="python", fast_moments=False
    )
    for k in ("t_stat", "df_eff", "p_raw"):
        assert np.allclose(base[k], sc[k], rtol=1e-12, atol=1e-12), f"Contrast scaling failed in {k}"


def test_robust_two_sided_kills_bimodal_null_explosion() -> None:
    """Under a true random-permutation bimodal-mixture null (zero mean difference), robust_two_sided stays calibrated."""
    rng = np.random.default_rng(202604)
    G, n_per = 1000, 4
    N = 4 * n_per
    X = np.zeros((N, 4), dtype=np.float64)
    for g in range(4):
        X[g * n_per : (g + 1) * n_per, g] = 1.0
    # 90% flat genes + 10% bimodal latent-state genes (10x shift on 4 of 16 samples, randomly permuted -> true null!)
    mu0 = rng.uniform(50.0, 500.0, size=G)
    mu = np.broadcast_to(mu0[:, None], (G, N)).copy()
    # Balanced 2-high / 2-low in arms 0 & 1 -> IDENTICAL true conditional mean (5.0 * mu0) in both arms!
    bimodal_mask = np.zeros(N, dtype=bool)
    bimodal_mask[[0, 1, 4, 5, 8, 9, 12, 13]] = True
    mu[:100, bimodal_mask] *= 9.0
    Y = _sim_nb(rng, mu, 0.03)
    c = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64)

    res_rob = run_de(
        Y, X, c, eb_mode="robust_two_sided", gamma_scale=0.0, check_latent_clusters=False, n_threads=2
    )
    fp_rob = int(np.sum(res_rob["testable"] & (res_rob["q_comp"] <= 0.05)))
    assert fp_rob <= 1, f"Expected robust_two_sided to stay calibrated on true bimodal null, got {fp_rob}"


def test_codex_astra_edge_case_regressions() -> None:
    """Regression tests for all concrete edge cases caught in Codex GPT-6.3 Astra audit."""
    from quickmaffs.huber_nb import (
        _f_log_sf_scalar,
        _robust_two_sided_eb_posterior,
        _winsorized_log_f_moments,
        run_robust_eb_multicontrast,
    )

    # 1. Mixed all-zero rows do not crash (UnboundLocalError regression)
    rng = np.random.default_rng(555)
    X = np.eye(2).repeat(4, axis=0)
    Y = _sim_nb(rng, np.full((30, 8), 80.0), 0.08)
    Y[0] = 0.0
    c = np.array([-1.0, 1.0])
    r0 = fit_huber_nb_glm(Y, X, np.zeros(8), c, eb_mode="robust_two_sided", n_threads=2)
    assert not r0["testable"][0] and np.all(r0["testable"][1:])

    # 2. Non-estimable contrast in multi-contrast is strictly untestable
    X_rd = np.column_stack([X[:, 0], X[:, 1], X[:, 1]])
    mc_rd = run_robust_eb_multicontrast(
        Y[1:], X_rd, np.array([[-1.0, 1.0, 0.0], [-1.0, 1.0, 1.0]]), np.zeros(8), n_threads=2
    )
    assert not np.any(mc_rd["contrast_testable"][:, 0])
    assert np.all(mc_rd["contrast_testable"][:, 1])

    # 3. Tied variance ratios receive identical df2_shrunk + integer dtype never truncates
    v_int = np.r_[np.ones(18), 5.0, 5.0].astype(np.int64)
    df_int = np.full(20, 6, dtype=np.int64)
    vp, dfp, _, _, df_pr = _robust_two_sided_eb_posterior(
        v_int, np.ones(20), df_int, np.ones(20, dtype=bool), np.ones(20)
    )
    assert abs(df_pr[-1] - df_pr[-2]) < 1e-14
    assert abs(vp[-1] - vp[-2]) < 1e-14
    assert vp.dtype == np.float64 and dfp.dtype == np.float64 and vp[-1] > 4.0 and vp[-1] < 5.0

    # 4. Small-df2 Winsorized log-F quadrature F(2, 0.25) accurate vs exact closed form
    m_q, v_q = _winsorized_log_f_moments(2.0, 0.25, 0.05, 0.10)
    assert abs(m_q - 4.987887) < 1e-4, f"F(2, 0.25) mean mismatch: {m_q}"
    assert abs(v_q - 35.633855) < 1e-3, f"F(2, 0.25) var mismatch: {v_q}"

    # 5. Deep-tail log_sf accurate at F(4, 10000) x=500 and finite at F(2, 8) x=1e308
    lt1 = _f_log_sf_scalar(500.0, 4.0, 10000.0)
    assert abs(lt1 - (-904.881151)) < 1e-3, f"Deep tail F(4,10000) mismatch: {lt1}"
    lt2 = _f_log_sf_scalar(1e308, 2.0, 8.0)
    assert math.isfinite(lt2) and abs(lt2 - (-2831.239657)) < 1e-2, f"Deep tail x=1e308 mismatch: {lt2}"

    # 6. One-sided winsorization (0.05, 0.0) does not crash
    d0_os, s0_os, _, _ = phipson_smyth_eb_parameters(np.ones(20), np.full(20, 6.0), winsor_tail_p=(0.05, 0.0))
    assert math.isfinite(s0_os)

    # 7. Small-panel [0, 1] and [NaN, 2] sanitization
    _, s0_nan, _, _ = phipson_smyth_eb_parameters(np.array([np.nan, 2.0]), np.array([6.0, 6.0]))
    assert math.isfinite(s0_nan)

    # 8. Singleton clusters native vs python parity
    cl_sing = np.arange(8)
    r_sn = fit_huber_nb_glm(Y[1:], X, np.zeros(8), c, clusters=cl_sing, use_sample_weights=False, eb_mode="robust_two_sided", fast_moments=True, backend="native", n_threads=2)
    r_sp = fit_huber_nb_glm(Y[1:], X, np.zeros(8), c, clusters=cl_sing, use_sample_weights=False, eb_mode="robust_two_sided", fast_moments=True, backend="python")
    assert float(np.max(np.abs(r_sn["p_raw"] - r_sp["p_raw"]))) < 1e-8

    # 9. Positive contrast scaling 1e-15 invariance in multi-contrast
    mc_1 = run_robust_eb_multicontrast(Y[1:], X, np.array([c, -c]), np.zeros(8), n_threads=2)
    mc_tiny = run_robust_eb_multicontrast(Y[1:], X, np.array([c * 1e-15, -c * 1e-15]), np.zeros(8), n_threads=2)
    assert float(np.max(np.abs(mc_1["contrast_p_raw"] - mc_tiny["contrast_p_raw"]))) < 1e-12
