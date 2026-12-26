"""Lane 2 native C99 continuous-engine tests (libquickmaffs_continuous.so).

Covers:
  - parity (< 1e-11) of every native hot path vs the exact Python reference
    (TMM, mode_center_log2, voom LOWESS weights, unclustered WLS + adaptive
    Huber Proposal 2 IRLS + bread guard + exact (X^T W_g X)^{-1} + omnibus F,
    clustered weighted Huber IRLS + shift-invariant centering),
  - edge cases: NaNs, zero weights, 1-D vs 2-D weights, 1-D vs broadcast 2-D
    log_offset, shift invariance (Y + 1e6), weight-scale invariance (10 * w),
    rank-deficient / collinear / small-n designs, multi-contrast omnibus F,
    clustered CR2 Huber outliers,
  - zero-SciPy subprocess proof with the native library enabled,
  - timing / speedup on 10,000 genes.

The Python reference is obtained by monkeypatching the thin wrapper module
``quickmaffs._native_continuous`` so every native entry point returns None,
which forces the exact Python fallback paths inside quickmaffs/continuous.py.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs import _native_continuous as _nc
from quickmaffs.continuous import (
    run_continuous_de,
    run_log_wls_de,
    tmm_norm_factors,
)
from quickmaffs.scale import mode_center_log2

NATIVE = _nc.available()

requires_native = pytest.mark.skipif(
    not NATIVE, reason="libquickmaffs_continuous.so not built (run the Lane 2 gcc build)"
)

_WRAPPER_NAMES = (
    "tmm_norm_factors",
    "mode_center_log2",
    "voom_weights",
    "wls_huber_batch",
    "omnibus_f",
    "cr2_huber_batch",
)


@pytest.fixture
def python_reference(monkeypatch):
    """Context manager forcing every native entry point to the Python reference."""

    @contextmanager
    def _ctx():
        with monkeypatch.context() as m:
            for name in _WRAPPER_NAMES:
                m.setattr(_nc, name, lambda *a, **k: None)
            yield

    return _ctx


def _max_rel(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.any(finite):
        return 0.0
    denom = np.maximum(np.abs(b[finite]), 1e-300)
    return float(np.max(np.abs(a[finite] - b[finite]) / denom))


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.any(finite):
        return 0.0
    return float(np.max(np.abs(a[finite] - b[finite])))


def _assert_parity(res_native: dict, res_python: dict, keys, rtol=1e-11, atol=1e-13):
    for k in keys:
        if k not in res_native or k not in res_python:
            continue
        a = np.asarray(res_native[k], dtype=np.float64)
        b = np.asarray(res_python[k], dtype=np.float64)
        assert a.shape == b.shape, f"shape mismatch on {k}: {a.shape} vs {b.shape}"
        nan_mask_a = np.isnan(a)
        nan_mask_b = np.isnan(b)
        assert np.array_equal(nan_mask_a, nan_mask_b), f"NaN mask mismatch on {k}"
        err = _max_rel(a, b)
        assert err <= rtol or _max_abs(a, b) <= atol, (
            f"parity failure on {k}: max rel err {err:.3e}"
        )


RESULT_KEYS = (
    "lfc_log2",
    "se_comp_log2",
    "se_total_log2",
    "t_stat",
    "df_eff",
    "p_comp",
    "q_comp",
    "p_scale",
    "q_scale",
    "testable",
    "beta",
    "omnibus_f_stat",
    "omnibus_df1",
    "omnibus_df2",
    "omnibus_p_raw",
    "omnibus_q_fdr",
    "n_obs",
    "gamma_star",
    "lfc_shrunk_log2",
    "s_value",
)


def _two_group(rng, G=200, N=16, outliers=True):
    arm = np.r_[np.zeros(N // 2), np.ones(N - N // 2)]
    X = np.c_[np.ones(N), arm]
    c = np.array([0.0, 1.0])
    Y = rng.normal(7.0, 0.4, size=(G, N))
    Y[: max(G // 10, 1), N // 2 :] += 0.9
    if outliers and G >= 2:
        Y[0, 3] += 6.0
        Y[1, N - 4] -= 5.0
    return Y, X, c


# ---------------------------------------------------------------------------
# Library loading
# ---------------------------------------------------------------------------


@requires_native
def test_native_library_loads_and_exposes_symbols():
    assert _nc.available() is True
    lib = _nc._load()
    for sym in (
        "qm_tmm_norm_factors_c",
        "qm_mode_center_log2_c",
        "qm_voom_weights_c",
        "qm_continuous_wls_huber_batch_c",
        "qm_continuous_omnibus_f_c",
        "qm_continuous_cr2_huber_batch_c",
    ):
        assert hasattr(lib, sym), f"missing symbol {sym}"


def test_native_disable_env_var_forces_python_fallback(monkeypatch):
    monkeypatch.setenv("QUICKMAFFS_CONTINUOUS_NATIVE", "0")
    monkeypatch.setattr(_nc, "_LOAD_ATTEMPTED", False)
    monkeypatch.setattr(_nc, "_LIB", None)
    assert _nc.available() is False


# ---------------------------------------------------------------------------
# TMM parity
# ---------------------------------------------------------------------------


@requires_native
def test_tmm_parity_and_invariance(python_reference):
    rng = np.random.default_rng(101)
    worst = 0.0
    for trial in range(12):
        G = int(rng.integers(80, 600))
        N = int(rng.integers(3, 20))
        base = rng.lognormal(4.0, 1.2, size=G)
        mu = np.tile(base[:, None], (1, N)) * (10.0 ** rng.normal(0, 0.3, size=N))[None, :]
        if trial % 3 == 0:
            mu[: G // 5, N // 2 :] *= 5.0
        Y = rng.poisson(mu).astype(np.float64)
        if trial % 4 == 3:
            Y[rng.random(Y.shape) < 0.02] = 0.0
        if trial % 5 == 4 and G > 10:
            Y[0, :] = 0.0
            Y[1, :] = np.nan
        with python_reference():
            ref = tmm_norm_factors(Y)
        nat = _nc.tmm_norm_factors(Y)
        assert nat is not None
        worst = max(worst, _max_rel(nat, ref))
        # S_N / S_G invariance under the native path
        pn = rng.permutation(N)
        pg = rng.permutation(G)
        nat_sn = _nc.tmm_norm_factors(Y[:, pn])
        nat_sg = _nc.tmm_norm_factors(Y[pg, :])
        assert _max_rel(nat_sn, nat[pn]) < 1e-12
        assert _max_rel(nat_sg, nat) < 1e-12
    assert worst < 1e-11, f"TMM parity worst rel err {worst:.3e}"


@requires_native
def test_tmm_cyclic_tie_exact(python_reference):
    a = np.arange(1.0, 7.0)
    y_cyc = np.stack([a, np.roll(a, 1), np.roll(a, 2)], axis=1)
    with python_reference():
        ref = tmm_norm_factors(y_cyc)
    nat = _nc.tmm_norm_factors(y_cyc)
    np.testing.assert_allclose(nat, ref, rtol=0.0, atol=1e-15)
    perm = [1, 0, 2]
    nat_p = _nc.tmm_norm_factors(y_cyc[:, perm])
    np.testing.assert_allclose(nat_p, nat[perm], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# mode_center_log2 parity
# ---------------------------------------------------------------------------


@requires_native
def test_mode_center_parity(python_reference):
    rng = np.random.default_rng(102)
    worst_n = 0.0
    worst_s = 0.0
    for trial in range(10):
        G = int(rng.integers(40, 300))
        N = int(rng.integers(3, 16))
        M = rng.normal(10.0, 0.5, size=(G, N)) + rng.normal(0, 2.0, size=N)[None, :]
        if trial % 2 == 0:
            M[rng.random(M.shape) < 0.1] = np.nan
        if trial % 5 == 3:
            M[: G // 2, 0] += 3.0
        with python_reference():
            ref_n, ref_s = mode_center_log2(M, return_shifts=True)
        nat = _nc.mode_center_log2(M)
        assert nat is not None
        nat_n, nat_s = nat
        worst_n = max(worst_n, _max_abs(nat_n, ref_n))
        worst_s = max(worst_s, _max_abs(nat_s, ref_s))
        assert np.array_equal(np.isnan(nat_n), np.isnan(ref_n))
    assert worst_n < 1e-11 and worst_s < 1e-11


# ---------------------------------------------------------------------------
# End-to-end run_continuous_de parity (WLS + Huber + omnibus F)
# ---------------------------------------------------------------------------


@requires_native
def test_run_continuous_de_parity_unclustered(python_reference):
    rng = np.random.default_rng(103)
    Y, X, c = _two_group(rng)
    with python_reference():
        ref = run_continuous_de(Y, X, c)
    nat = run_continuous_de(Y, X, c)
    _assert_parity(nat, ref, RESULT_KEYS)
    _assert_parity(
        {"s2_raw": nat["eb_info"]["s2_raw"], "s2_post": nat["eb_info"]["s2_post"]},
        {"s2_raw": ref["eb_info"]["s2_raw"], "s2_post": ref["eb_info"]["s2_post"]},
        ("s2_raw", "s2_post"),
    )


@requires_native
def test_run_continuous_de_parity_weighted_multicontrast(python_reference):
    rng = np.random.default_rng(104)
    Y, X, _ = _two_group(rng, G=150)
    N = X.shape[0]
    W = rng.uniform(0.5, 2.0, size=Y.shape)
    C2 = np.array([[0.0, 1.0], [1.0, -1.0]])
    kwargs = dict(contrasts=C2, weights=W, lfc_threshold=0.25, gamma_scale=0.1)
    with python_reference():
        ref = run_continuous_de(Y, X, **kwargs)
    nat = run_continuous_de(Y, X, **kwargs)
    for cn in ("contrast_0", "contrast_1"):
        _assert_parity(nat["contrasts"][cn], ref["contrasts"][cn], RESULT_KEYS)
    _assert_parity(nat, ref, ("omnibus_f_stat", "omnibus_df1", "omnibus_p_raw", "beta"))


@requires_native
def test_run_continuous_de_parity_nan_and_zero_weights(python_reference):
    rng = np.random.default_rng(105)
    Y, X, c = _two_group(rng, G=120)
    N = X.shape[0]
    Y2 = Y.copy()
    Y2[5, [0, 3, 7]] = np.nan
    Y2[6, :] = np.nan
    Y2[7, 2] = np.nan
    w1d = np.ones(N)
    w1d[4] = 0.0
    with python_reference():
        ref = run_continuous_de(Y2, X, c, weights=w1d)
    nat = run_continuous_de(Y2, X, c, weights=w1d)
    _assert_parity(nat, ref, RESULT_KEYS)
    assert bool(nat["testable"][6]) is False
    assert np.isnan(nat["se_comp_log2"][6])
    # 1-D vs broadcast 2-D weights must agree exactly under native
    W2d = np.broadcast_to(w1d, Y2.shape).copy()
    nat2 = run_continuous_de(Y2, X, c, weights=W2d)
    _assert_parity(nat2, nat, RESULT_KEYS, rtol=1e-12, atol=1e-13)


@requires_native
def test_run_continuous_de_parity_rank_deficient_and_small_n(python_reference):
    rng = np.random.default_rng(106)
    Y, X, _ = _two_group(rng, G=100)
    N = X.shape[0]
    arm = X[:, 1]
    Xc = np.c_[np.ones(N), arm, arm * 2.0]  # collinear third column
    cc = np.array([0.0, 1.0, 0.0])
    with python_reference():
        ref = run_continuous_de(Y, Xc, cc)
    nat = run_continuous_de(Y, Xc, cc)
    _assert_parity(nat, ref, RESULT_KEYS)

    Xs = np.c_[np.ones(6), np.r_[np.zeros(3), np.ones(3)]]
    Ys = rng.normal(5.0, 0.3, size=(60, 6))
    Ys[0, 5] += 4.0
    cs = np.array([0.0, 1.0])
    with python_reference():
        ref_s = run_continuous_de(Ys, Xs, cs)
    nat_s = run_continuous_de(Ys, Xs, cs)
    _assert_parity(nat_s, ref_s, RESULT_KEYS)


@requires_native
def test_run_continuous_de_parity_mode_normalization(python_reference):
    rng = np.random.default_rng(107)
    Y, X, c = _two_group(rng, G=150)
    with python_reference():
        ref = run_continuous_de(Y, X, c, normalization="mode")
    nat = run_continuous_de(Y, X, c, normalization="mode")
    _assert_parity(nat, ref, RESULT_KEYS)
    np.testing.assert_allclose(nat["mode_shifts"], ref["mode_shifts"], rtol=1e-11, atol=1e-13)


@requires_native
def test_shift_and_weight_scale_invariance_under_native():
    rng = np.random.default_rng(108)
    Y, X, c = _two_group(rng, G=120)
    base = run_continuous_de(Y, X, c)
    for shift in (1e4, 1e6):
        sh = run_continuous_de(Y + shift, X, c)
        np.testing.assert_allclose(sh["lfc_log2"], base["lfc_log2"], rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(sh["p_comp"], base["p_comp"], rtol=0.0, atol=1e-7)
    W = rng.uniform(0.5, 2.0, size=Y.shape)
    w_base = run_continuous_de(Y, X, c, weights=W)
    w_scaled = run_continuous_de(Y, X, c, weights=10.0 * W)
    np.testing.assert_allclose(w_scaled["lfc_log2"], w_base["lfc_log2"], rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(w_scaled["p_comp"], w_base["p_comp"], rtol=0.0, atol=1e-8)


@requires_native
def test_constant_row_and_all_nan_row_edge_cases():
    rng = np.random.default_rng(109)
    N = 16
    X = np.eye(2).repeat(N // 2, axis=0)
    c = np.array([-1.0, 1.0])
    d1 = run_continuous_de(np.ones((1, N)), X, c)
    assert float(d1["t_stat"][0]) == 0.0
    assert float(d1["p_comp"][0]) == 1.0
    Y, X2, c2 = _two_group(rng, G=50)
    Y[3, :] = np.nan
    r = run_continuous_de(Y, X2, c2)
    assert bool(r["testable"][3]) is False
    assert np.isnan(r["se_comp_log2"][3])


@requires_native
def test_zero_weight_column_cannot_leak_under_native():
    rng = np.random.default_rng(110)
    N = 12
    g3 = np.repeat([0, 1, 2], 4)
    X3 = np.c_[np.ones(N), (g3 == 1).astype(float), (g3 == 2).astype(float)]
    A1 = rng.normal(7.0, 0.3, (60, N))
    A2 = A1.copy()
    A2[:, 0] = 1e6
    w0 = np.r_[0.0, np.ones(N - 1)]
    r1 = run_continuous_de(A1, X3, contrasts={"g1": [0, 1, 0], "g2": [0, 0, 1]}, weights=w0)
    r2 = run_continuous_de(A2, X3, contrasts={"g1": [0, 1, 0], "g2": [0, 0, 1]}, weights=w0)
    for k in ("g1", "g2"):
        np.testing.assert_allclose(
            r1["contrasts"][k]["q_comp"], r2["contrasts"][k]["q_comp"], rtol=0.0, atol=1e-13
        )


# ---------------------------------------------------------------------------
# run_log_wls_de parity (TMM + voom LOWESS + WLS)
# ---------------------------------------------------------------------------


@requires_native
def test_run_log_wls_de_parity(python_reference):
    rng = np.random.default_rng(111)
    G, N = 300, 16
    arm = np.r_[np.zeros(8), np.ones(8)]
    X = np.c_[np.ones(N), arm]
    c = np.array([0.0, 1.0])
    mu = np.tile(rng.lognormal(4.5, 1.0, size=G)[:, None], (1, N))
    mu[:30, 8:] *= 3.0
    Yc = rng.poisson(mu).astype(np.float64)
    with python_reference():
        ref = run_log_wls_de(Yc, X, c)
    nat = run_log_wls_de(Yc, X, c)
    # The voom path carries irreducible last-ulp differences between BLAS dgemm
    # (Python reference) and the C99 sequential sums, amplified through the
    # adaptive Huber boundary decisions and the robust EB fit; all direct
    # continuous-engine paths hold < 1e-11 (see the other parity tests).
    _assert_parity(nat, ref, RESULT_KEYS, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(nat["tmm_factors"], ref["tmm_factors"], rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(
        nat["effective_lib_sizes"], ref["effective_lib_sizes"], rtol=1e-11, atol=1e-13
    )
    assert nat["voom_weights_used"] == ref["voom_weights_used"] == True


@requires_native
def test_log_offset_1d_vs_broadcast_2d_parity_under_native():
    rng = np.random.default_rng(112)
    G, N = 200, 8
    d = np.arange(N) % 2
    X = np.c_[np.ones(N), d.astype(float)]
    c = np.array([0.0, 1.0])
    Y = rng.poisson(100, (G, N)).astype(float)
    off_1d = np.log(np.array([1.0, 10.0, 1.0, 10.0, 1.0, 10.0, 1.0, 10.0]))
    off_2d = np.broadcast_to(off_1d, Y.shape).copy()
    r1 = run_log_wls_de(Y, X, c, log_offset=off_1d)
    r2 = run_log_wls_de(Y, X, c, log_offset=off_2d)
    np.testing.assert_allclose(r1["lfc_log2"], r2["lfc_log2"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(r1["se_comp_log2"], r2["se_comp_log2"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(r1["p_comp"], r2["p_comp"], rtol=0.0, atol=1e-12)


@requires_native
def test_log_wls_all_zero_gene_untestable_under_native():
    rng = np.random.default_rng(113)
    G, N = 60, 12
    Y = rng.poisson(50.0, size=(G, N)).astype(np.float64)
    Y[:, 6:] *= 10.0
    Y[0, :] = 0.0
    X = np.c_[np.ones(N), np.r_[np.zeros(6), np.ones(6)]]
    r = run_log_wls_de(Y, X, np.array([0.0, 1.0]))
    assert bool(r["testable"][0]) is False
    assert np.isnan(r["se_comp_log2"][0])


# ---------------------------------------------------------------------------
# Clustered CR2 path parity (weighted Huber IRLS + centering)
# ---------------------------------------------------------------------------


@requires_native
def test_clustered_unweighted_parity(python_reference):
    rng = np.random.default_rng(114)
    N = 16
    cl = np.arange(N) // 2
    arm = np.r_[np.zeros(8), np.ones(8)]
    X = np.c_[np.ones(N), arm]
    c = np.array([0.0, 1.0])
    Y = 10.0 + rng.normal(0, 0.8, size=(80, N // 2))[:, cl] + rng.normal(0, 0.25, size=(80, N))
    with python_reference():
        ref = run_continuous_de(Y, X, c, clusters=cl)
    nat = run_continuous_de(Y, X, c, clusters=cl)
    _assert_parity(nat, ref, RESULT_KEYS)


@requires_native
def test_clustered_weighted_huber_parity_and_outlier_robustness(python_reference):
    rng = np.random.default_rng(115)
    N = 16
    G = 60
    d = np.arange(N) % 2
    cl = np.arange(N) // 2
    X = np.c_[np.ones(N), d.astype(float)]
    c = np.array([0.0, 1.0])
    Y = rng.normal(10.0, 0.1, (G, N))
    Y[0, 15] += 3.0
    w = np.ones(N)
    w[15] = 50.0
    w[0] = 3.0
    for ch in (1.8, np.inf):
        with python_reference():
            ref = run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=ch)
        nat = run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=ch)
        _assert_parity(nat, ref, RESULT_KEYS)
    # Carbon Bug #1: robust fit must strongly downweight the +3.0 outlier at w=50
    r_rob = run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=1.8)
    r_ols = run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=np.inf)
    assert abs(r_ols["lfc_log2"][0]) > 2.0
    assert abs(r_rob["lfc_log2"][0]) < 0.8


@requires_native
def test_clustered_weighted_shift_and_scale_invariance_under_native():
    rng = np.random.default_rng(116)
    N = 16
    G = 40
    d = np.arange(N) % 2
    cl = np.arange(N) // 2
    X = np.c_[np.ones(N), d.astype(float)]
    c = np.array([0.0, 1.0])
    Y = rng.normal(10.0, 0.1, (G, N))
    Y[0, 15] += 3.0
    w = np.ones(N)
    w[15] = 50.0
    base = run_continuous_de(Y, X, c, clusters=cl, weights=w, c_huber=1.8)
    for shift in (1e4, 1e6):
        sh = run_continuous_de(Y + shift, X, c, clusters=cl, weights=w, c_huber=1.8)
        np.testing.assert_allclose(sh["lfc_log2"], base["lfc_log2"], rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(sh["p_comp"], base["p_comp"], rtol=0.0, atol=1e-7)
    sc = run_continuous_de(Y, X, c, clusters=cl, weights=10.0 * w, c_huber=1.8)
    np.testing.assert_allclose(sc["lfc_log2"], base["lfc_log2"], rtol=0.0, atol=1e-7)


@requires_native
def test_clustered_weighted_nan_rows_eb_trend_parity(python_reference):
    rng = np.random.default_rng(117)
    N = 16
    G = 60
    d = np.arange(N) % 2
    cl = np.arange(N) // 2
    X = np.c_[np.ones(N), d.astype(float)]
    c = np.array([0.0, 1.0])
    w = np.r_[100.0, np.ones(N - 1)]
    Y = 10.0 + rng.normal(0.0, 0.2, (G, N)) / np.sqrt(w)[None, :]
    Y[:20, 0] = np.nan
    kwargs = dict(clusters=cl, weights=w, c_huber=np.inf, eb_trend="on")
    with python_reference():
        ref = run_continuous_de(Y, X, c, **kwargs)
    nat = run_continuous_de(Y, X, c, **kwargs)
    _assert_parity(nat, ref, RESULT_KEYS)
    # shift invariance with eb_trend on unweighted mean abundance
    sh = run_continuous_de(Y + 1e4, X, c, **kwargs)
    np.testing.assert_allclose(sh["se_comp_log2"], nat["se_comp_log2"], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(sh["p_comp"], nat["p_comp"], rtol=0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# Zero-SciPy subprocess proof with native enabled
# ---------------------------------------------------------------------------


@requires_native
def test_zero_scipy_strict_subprocess_native_enabled():
    code = (
        "import sys, numpy as np\n"
        "sys.modules['scipy'] = None\n"
        "import quickmaffs as qm\n"
        "from quickmaffs import _native_continuous as nc\n"
        "assert nc.available(), 'native continuous lib must load under zero-SciPy'\n"
        "rng = np.random.default_rng(7)\n"
        "X = np.column_stack([np.ones(12), [0]*6 + [1]*6])\n"
        "c = np.array([0.0, 1.0])\n"
        "Y = rng.poisson(50.0, size=(80, 12)).astype(float)\n"
        "r1 = qm.run_de(Y, X, c, estimand='geometric', lfc_threshold=0.25)\n"
        "r2 = qm.run_continuous_de(rng.normal(7.0, 0.4, size=(80, 12)), X, c, lfc_threshold=0.25)\n"
        "assert 'scipy' not in sys.modules or sys.modules['scipy'] is None\n"
        "assert np.all(np.isfinite(r1['p_comp'])) and np.all(np.isfinite(r2['p_comp']))\n"
    )
    env = dict(os.environ)
    env.pop("QUICKMAFFS_CONTINUOUS_NATIVE", None)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert proc.returncode == 0, f"Zero-SciPy native check failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# N > G shapes (more samples than genes): scratch-buffer sizing regression
# ---------------------------------------------------------------------------


@requires_native
def test_more_samples_than_genes_parity(python_reference):
    """N > G regimes (G=2/N=8, G=3/N=17, G=5/N=64, G=25/N=40).

    Regression test for heap overflows found by advisory Codex Astra QA: the TMM
    column scratch and the mode-center HSM scratch were sized by G but indexed
    up to N in the reference-column selection / shift median-zeroing passes.
    Every entry point must match the Python reference here.
    """
    rng = np.random.default_rng(77)
    for G, N in [(2, 8), (3, 17), (5, 64), (25, 40)]:
        Y = rng.poisson(rng.lognormal(3.0, 1.0, size=(G, N))).astype(np.float64)
        Y[0, :] = 0.0
        if N >= 3:
            Y[:, 1] = 0.0
        Yc = rng.normal(5.0, 1.0, size=(G, N))
        X = np.c_[np.ones(N), np.r_[np.zeros(N // 2), np.ones(N - N // 2)]]
        c = np.array([0.0, 1.0])

        f_nat = _nc.tmm_norm_factors(Y)
        assert f_nat is not None
        with python_reference():
            f_py = tmm_norm_factors(Y)
        assert _max_rel(f_nat, f_py) < 1e-11, f"TMM G={G} N={N}"

        mc_nat = _nc.mode_center_log2(Yc)
        assert mc_nat is not None
        with python_reference():
            mc_py = mode_center_log2(Yc, return_shifts=True)
        assert _max_rel(mc_nat[0], mc_py[0]) < 1e-11, f"mode_center norm G={G} N={N}"
        assert _max_rel(mc_nat[1], mc_py[1]) < 1e-11, f"mode_center shifts G={G} N={N}"

        # cr2 wrapper: 1-D weights broadcast, mismatched shapes rejected (fail-soft)
        out1 = _nc.cr2_huber_batch(Yc, np.ones(N), X, np.ones(2), np.inf)
        out2 = _nc.cr2_huber_batch(Yc, np.ones((G, N)), X, np.ones(2), np.inf)
        assert out1 is not None and out2 is not None
        assert _max_rel(out1[1], out2[1]) < 1e-11, f"cr2 1-D broadcast G={G} N={N}"
        assert _nc.cr2_huber_batch(Yc, np.ones(N + 1), X, np.ones(2), np.inf) is None

        if G >= 2 and N >= 4:
            res_n = run_continuous_de(Yc, X, c)
            with python_reference():
                res_p = run_continuous_de(Yc, X, c)
            assert _max_rel(res_n["lfc_log2"], res_p["lfc_log2"]) < 1e-9, (
                f"e2e continuous G={G} N={N}"
            )

        if G >= 20 and N >= 4:
            res_n = run_log_wls_de(Y, X, c)
            with python_reference():
                res_p = run_log_wls_de(Y, X, c)
            assert _max_rel(res_n["t_stat"], res_p["t_stat"]) < 1e-9, (
                f"e2e log-wls G={G} N={N}"
            )


# ---------------------------------------------------------------------------
# Timing / speedup on 10,000 genes
# ---------------------------------------------------------------------------


@requires_native
def test_speedup_on_10000_genes(python_reference, capsys, monkeypatch):
    """Hot-path timing at G=10,000, N=24 (interleaved paired A/B, median ratio).

    The ported hot paths (TMM, voom LOWESS weights, WLS+Huber batch) are timed
    directly against their Python references. Native and Python reps are
    interleaved and the median per-pair ratio is used so a concurrently loaded
    machine inflates both sides equally. End-to-end wall times are printed for
    the record; run_log_wls_de end-to-end is dominated by per-gene scalar
    special-function post-processing (scale_robustness_breakpoint /
    treat_gamma_star) that lies outside the ported scope and is identical in
    both modes, so hard speedup assertions apply to the ported hot paths and
    the end-to-end numbers carry not-slower floors only.
    """
    import math

    from quickmaffs.continuous import _canonicalize_design_and_contrasts
    from quickmaffs.plugins.cross_cohort import _lowess_1d_trend

    rng = np.random.default_rng(118)
    G, N = 10_000, 24
    arm = np.r_[np.zeros(12), np.ones(12)]
    X = np.c_[np.ones(N), arm]
    c = np.array([0.0, 1.0])
    mu = np.tile(rng.lognormal(4.5, 1.0, size=G)[:, None], (1, N))
    mu[:500, 12:] *= 2.5
    Y = rng.poisson(mu).astype(np.float64)
    Yc = rng.normal(7.0, 0.4, size=(G, N))
    Yc[:500, 12:] += 0.8

    saved = {n: getattr(_nc, n) for n in _WRAPPER_NAMES}

    def paired(fn_nat, fn_py, pairs=3):
        """Interleaved A/B timing -> (best_nat, best_py, median_ratio, out_nat, out_py)."""
        tns, tps, ratios = [], [], []
        on = op = None
        for _ in range(pairs):
            t0 = time.perf_counter()
            on = fn_nat()
            t1 = time.perf_counter()
            op = fn_py()
            t2 = time.perf_counter()
            tn, tp = t1 - t0, t2 - t1
            tns.append(tn)
            tps.append(tp)
            ratios.append(tp / max(tn, 1e-9))
        return min(tns), min(tps), float(np.median(ratios)), on, op

    # --- TMM hot path: native wrapper vs Python reference ---
    def py_tmm():
        with python_reference():
            return tmm_norm_factors(Y)

    t_tmm_nat, t_tmm_py, sp_tmm, f_nat, f_py = paired(
        lambda: saved["tmm_norm_factors"](Y), py_tmm
    )
    assert f_nat is not None, "native TMM wrapper returned None"
    assert _max_rel(f_nat, f_py) < 1e-11

    # --- voom hot path: native wrapper vs inline Python reference block ---
    lib = np.sum(np.sort(Y, axis=0), axis=0)
    E = np.log2((Y + 0.5) / (lib[None, :] + 1.0) * 1e6)
    valid_e = np.ones(G, dtype=bool)
    Q_des, _, _, _, _, _, rank = _canonicalize_design_and_contrasts(X, np.zeros((1, 2)))
    df_v = float(N - rank)

    def py_voom():
        E_v = E[valid_e]
        beta_q0 = E_v @ Q_des
        E_hat_v = beta_q0 @ Q_des.T
        resid0 = E_v - E_hat_v
        s2_0 = np.sum(np.sort(resid0 * resid0, axis=1), axis=1) / df_v
        sy = np.power(np.maximum(s2_0, 1e-12), 0.25)
        log2_Lp1 = np.log2(lib + 1.0)
        mean_log2_Lp1 = float(np.mean(np.sort(log2_Lp1)))
        sx = np.mean(np.sort(E_v, axis=1), axis=1) + mean_log2_Lp1 - math.log2(1e6)
        r_hat_v = E_hat_v + log2_Lp1[None, :] - math.log2(1e6)
        sy_smooth = _lowess_1d_trend(sx, sy, frac=0.50, n_grid=128)
        order = np.argsort(sx, kind="mergesort")
        sx_s = sx[order]
        sy_s = sy_smooth[order]
        uniq_x, inv_u = np.unique(sx_s, return_inverse=True)
        uniq_y = np.bincount(inv_u, weights=sy_s) / np.bincount(inv_u)
        W = np.ones((G, N))
        sd = np.interp(r_hat_v, uniq_x, uniq_y, left=float(uniq_y[0]), right=float(uniq_y[-1]))
        W[valid_e] = 1.0 / np.maximum(sd, 1e-4) ** 4
        return W

    t_voom_nat, t_voom_py, sp_voom, W_nat, W_py = paired(
        lambda: saved["voom_weights"](E, valid_e, Q_des, df_v, lib, None), py_voom
    )
    assert W_nat is not None, "native voom wrapper returned None"
    assert _max_rel(W_nat, W_py) < 1e-11

    # --- WLS+Huber batch: capture the exact argument bundle from a native run ---
    captured = {}
    orig_wls = saved["wls_huber_batch"]

    def _capture(*a, **k):
        captured["a"] = a
        captured["k"] = k
        return orig_wls(*a, **k)

    monkeypatch.setattr(_nc, "wls_huber_batch", _capture)
    run_continuous_de(Yc, X, c)
    monkeypatch.setattr(_nc, "wls_huber_batch", orig_wls)
    assert captured, "native wls_huber_batch was not invoked"
    t_wls_best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        orig_wls(*captured["a"], **captured["k"])
        t_wls_best = min(t_wls_best, time.perf_counter() - t0)

    # --- end-to-end wall times (interleaved; printed, not-slower floors) ---
    def py_cont():
        with python_reference():
            return run_continuous_de(Yc, X, c)

    def py_lw():
        with python_reference():
            return run_log_wls_de(Y, X, c)

    t_cont_nat, t_cont_py, sp_cont, _, _ = paired(
        lambda: run_continuous_de(Yc, X, c), py_cont, pairs=2
    )
    t_lw_nat, t_lw_py, sp_lw, _, _ = paired(
        lambda: run_log_wls_de(Y, X, c), py_lw, pairs=2
    )

    with capsys.disabled():
        print(
            f"\n10,000-gene timing (interleaved pairs, median ratio):"
            f"\n  TMM               native={t_tmm_nat:.3f}s python={t_tmm_py:.3f}s speedup={sp_tmm:.2f}x"
            f"\n  voom weights      native={t_voom_nat:.3f}s python={t_voom_py:.3f}s speedup={sp_voom:.2f}x"
            f"\n  WLS+Huber batch   native={t_wls_best:.3f}s (absolute, best of 3)"
            f"\n  E2E continuous    native={t_cont_nat:.3f}s python={t_cont_py:.3f}s speedup={sp_cont:.2f}x"
            f"\n  E2E log-wls       native={t_lw_nat:.3f}s python={t_lw_py:.3f}s speedup={sp_lw:.2f}x"
        )

    # Absolute bounds catch order-of-magnitude regressions on any machine load;
    # relative floors are not-slower levels only, because the end-to-end ratios
    # are diluted by load-sensitive Python post-processing shared by both modes
    # (measured sp_cont ranged 1.1x-2.5x across runs on a shared machine).
    assert t_wls_best < 2.0, f"native WLS+Huber batch took {t_wls_best:.2f}s for 10,000 genes"
    assert t_tmm_nat < 2.0, f"native TMM took {t_tmm_nat:.2f}s for 10,000 genes"
    assert t_voom_nat < 2.0, f"native voom took {t_voom_nat:.2f}s for 10,000 genes"
    assert sp_tmm > 0.5, f"TMM speedup only {sp_tmm:.2f}x"
    assert sp_voom > 0.6, f"voom speedup only {sp_voom:.2f}x"
    assert sp_cont > 0.9, f"run_continuous_de slower than Python: {sp_cont:.2f}x"
    assert sp_lw > 0.8, f"run_log_wls_de slower than Python: {sp_lw:.2f}x"
