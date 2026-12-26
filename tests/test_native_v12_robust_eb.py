"""Lane 1 v1.2 tests: pure-C99 native port of robust EB / TREAT / Kish leverage.

Compares ``native/libquickmaffs_robust_eb.so`` (pure ISO C99 + OpenMP,
``native/quickmaffs_robust_eb.c``) against the pure-Python reference
implementations at commit a531196:

- ``huber_nb.phipson_smyth_eb_parameters``  -> ``qm_fit_f_dist_robustly_c``
- ``continuous.mccarthy_smyth_treat_p``     -> ``qm_mccarthy_smyth_treat_p_c`` /
  ``qm_mccarthy_smyth_treat_p_batch_c`` (exact gamma_scale == 0 Student-t path)
- ``huber_nb._contrast_effective_arm_leverage`` / ``_max_design_leverage``
  -> ``qm_contrast_arm_leverage_c`` / ``qm_max_design_leverage_c``

Parity model
------------
The C99 kernel transcribes the reference operation order exactly, including
CPython 3.12's custom Lanczos ``math.lgamma`` (gh-70309; glibc's lgamma differs
by 1-6 ulps), numpy pairwise summation, numpy ``_lerp`` quantiles, ``linspace``
and ``arr_interp`` semantics, and tie-averaged rank / monotone-smoothing logic.

Known irreducible noise: on AVX-512 hosts numpy 2.5 dispatches float64
``np.exp`` / ``np.log`` / ``np.expm1`` / ``np.log1p`` to bundled Intel SVML
routines (``__svml_exp8_ha`` etc.), which differ from the libm calls used by
the ISO C99 kernel by at most 1 ulp on ~4.8% (exp), ~0.02% (log) and ~2.7%
(expm1) of inputs.  Every edge-case category listed in the lane specification
(extreme / winsorized / NaN / zero-df / huge-df / infinite-d0 / scalar-vs-array)
stays well under 1e-12.  The heterogeneous-df mapping branch of the reference
amplifies 1-ulp exp noise through its ill-conditioned tail-quantile inversion
(``_qbeta_scalar`` at p = 1 - 1e-12, where the beta density vanishes), so those
cases carry a documented relaxed bound against the default-env reference plus a
decisive attribution test (``test_heterodf_parity_vs_libm_reference_subprocess``)
showing the C kernel matches the same reference running with SVML dispatch
disabled (np.exp/np.log bit-identical to libm) to < 1e-12.
"""
from __future__ import annotations

import math
import struct
import subprocess
import sys
import time

import numpy as np
import pytest

from quickmaffs import _native_robust_eb as nat
from quickmaffs.continuous import mccarthy_smyth_treat_p as treat_ref
from quickmaffs.eb import fit_f_dist_robustly, mccarthy_smyth_treat_p
from quickmaffs.huber_nb import (
    _contrast_effective_arm_leverage,
    _contrast_effective_arm_leverage_py,
    _effective_c_huber_for_robust_eb,
    _max_design_leverage,
    _small_n_sample_weight_guard,
    phipson_smyth_eb_parameters,
)
from quickmaffs._special import t_sf_two_sided

NATIVE_OK = nat.available()
requires_native = pytest.mark.skipif(not NATIVE_OK, reason="libquickmaffs_robust_eb.so not built")


def _bits(v: float) -> str:
    return struct.pack(">d", float(v)).hex()


def _max_abs(a, b) -> float:
    """Max abs diff treating matching NaNs and same-sign infs as equal."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    assert a.shape == b.shape
    both_nan = np.isnan(a) & np.isnan(b)
    both_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    d[both_nan | both_inf] = 0.0
    d[np.isnan(d)] = 0.0
    return float(np.max(d)) if d.size else 0.0


def _max_rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    both_nan = np.isnan(a) & np.isnan(b)
    both_inf = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.abs(a - b) / np.maximum(np.abs(a), 1e-300)
    r[both_nan | both_inf] = 0.0
    r[np.isnan(r)] = 0.0
    return float(np.max(r)) if r.size else 0.0


def _eb_pair(x, df, winsor=(0.05, 0.10), prior_lo=0.01, prior_hi=100.0):
    """Run reference and native EB fits; return both result tuples."""
    ref = phipson_smyth_eb_parameters(x, df, winsor, prior_lo, prior_hi)
    got = nat.fit_f_dist_robustly_native(x, df, winsor, prior_lo, prior_hi)
    assert got is not None
    return ref, got


# ---------------------------------------------------------------------------
# Library availability
# ---------------------------------------------------------------------------


def test_native_library_available() -> None:
    assert NATIVE_OK, "native/libquickmaffs_robust_eb.so failed to load"


# ---------------------------------------------------------------------------
# TREAT parity (qm_mccarthy_smyth_treat_p_c / _batch_c)
# ---------------------------------------------------------------------------


@requires_native
def test_treat_parity_random_scalar_and_batch() -> None:
    rng = np.random.default_rng(20261225)
    worst = 0.0
    for _ in range(120):
        n = int(rng.integers(1, 64))
        lfc = rng.normal(0.0, 2.0, n) * rng.choice([0.0, 1.0, 10.0], n, p=[0.1, 0.8, 0.1])
        se = np.abs(rng.normal(0.5, 0.4, n))
        se[rng.random(n) < 0.05] = 0.0
        df = rng.uniform(0.001, 1e6, n)
        big = rng.random(n) < 0.05
        df[big] = rng.choice([1e-3, 1e12, 1e150], int(big.sum()))
        tau = float(rng.choice([0.0, 0.25, 1.0, 5.0]))
        mu = float(rng.choice([0.0, -0.5, 2.0]))
        if n > 3:
            lfc[0] = np.nan
            se[1] = np.nan
            df[2] = -1.0
            lfc[3] = np.inf
        ref = np.asarray(treat_ref(lfc, se, df, tau, mu_scale_shift=mu), dtype=np.float64).ravel()
        got = nat.mccarthy_smyth_treat_p_native(lfc, se, df, tau, mu, n_threads=4)
        assert got is not None
        worst = max(worst, _max_abs(ref, got))
        # scalar ABI must agree with the batch ABI elementwise
        for i in range(min(n, 8)):
            s = nat.mccarthy_smyth_treat_p_scalar_native(
                float(lfc[i]), float(se[i]), float(df[i]), tau, mu
            )
            assert s is not None
            assert _bits(s) == _bits(got[i]) or (math.isnan(s) and math.isnan(got[i]))
    assert worst < 1e-12, f"TREAT parity worst abs diff {worst:.3e}"


@requires_native
def test_treat_extreme_grid() -> None:
    """df in [1e-3, 1e12], |t| in [0, 1e300], tau >= 0 — includes the |t| > 1e150
    overflow-safe log-space branch and the tau == 0 exact reduction."""
    worst = 0.0
    for dfv in (1e-3, 0.01, 0.5, 1.0, 2.0, 10.0, 1e3, 1e8, 1e12):
        for tv in (0.0, 1e-8, 0.1, 1.0, 10.0, 1e3, 1e8, 1e12, 1e150, 1e151, 1e200, 1e300):
            for tau in (0.0, 0.5, 3.0):
                lfc = np.array([tv])
                se = np.array([1.0])
                df = np.array([dfv])
                ref = float(np.asarray(treat_ref(lfc, se, df, tau)).ravel()[0])
                got = nat.mccarthy_smyth_treat_p_native(lfc, se, df, tau)[0]
                worst = max(worst, _max_abs([ref], [got]))
    assert worst < 1e-12, f"TREAT extreme grid worst {worst:.3e}"


@requires_native
def test_treat_tau_zero_reduces_to_two_sided_t() -> None:
    rng = np.random.default_rng(5)
    t = rng.normal(0.0, 3.0, 500) * rng.choice([1.0, 100.0], 500)
    df = rng.uniform(0.5, 500.0, 500)
    se = np.abs(rng.normal(1.0, 0.3, 500)) + 1e-6
    lfc = t * se
    got = mccarthy_smyth_treat_p(lfc, se, df, 0.0)
    ref = np.asarray(t_sf_two_sided(np.abs(lfc) / se, df), dtype=np.float64)
    assert _max_abs(got, ref) < 1e-12


@requires_native
def test_treat_edge_cases_and_validation() -> None:
    # zero standard error
    assert mccarthy_smyth_treat_p(2.0, 0.0, 5.0, 1.0) == 0.0
    assert mccarthy_smyth_treat_p(0.5, 0.0, 5.0, 1.0) == 1.0
    assert mccarthy_smyth_treat_p(1.0, 0.0, 5.0, 1.0) == 1.0  # |theta| == tau
    # |theta| == 0 identically 1.0 for any tau
    assert mccarthy_smyth_treat_p(0.0, 0.3, 5.0, 2.0) == 1.0
    # invalid inputs -> NaN (matches reference)
    assert math.isnan(mccarthy_smyth_treat_p(np.nan, 1.0, 5.0, 0.5))
    assert math.isnan(mccarthy_smyth_treat_p(1.0, np.nan, 5.0, 0.5))
    assert math.isnan(mccarthy_smyth_treat_p(1.0, -1.0, 5.0, 0.5))
    assert math.isnan(mccarthy_smyth_treat_p(1.0, 1.0, 0.0, 0.5))
    assert math.isnan(mccarthy_smyth_treat_p(1.0, 1.0, -2.0, 0.5))
    assert math.isnan(mccarthy_smyth_treat_p(1.0, 1.0, np.inf, 0.5))
    # validation errors preserved verbatim
    with pytest.raises(ValueError):
        mccarthy_smyth_treat_p(1.0, 1.0, 5.0, -0.1)
    with pytest.raises(ValueError):
        mccarthy_smyth_treat_p(1.0, 1.0, 5.0, np.inf)
    with pytest.raises(ValueError):
        mccarthy_smyth_treat_p(1.0, 1.0, 5.0, 0.5, gamma_scale=-1.0)
    with pytest.raises(ValueError):
        mccarthy_smyth_treat_p(1.0, 1.0, 5.0, 0.5, gamma_scale=np.nan)
    with pytest.raises(ValueError):
        mccarthy_smyth_treat_p(1.0, 1.0, 5.0, 0.5, mu_scale_shift=np.inf)
    # broadcasting + empty input
    out = mccarthy_smyth_treat_p(np.array([1.0, 2.0]), 0.5, 8.0, 0.25)
    assert out.shape == (2,)
    empty = mccarthy_smyth_treat_p(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3)), 0.5)
    assert empty.shape == (0, 3)
    # gamma_scale > 0 delegates to the reference convolution path exactly
    rng = np.random.default_rng(11)
    lfc = rng.normal(0, 1, 64)
    se = np.abs(rng.normal(0.5, 0.2, 64))
    dfv = np.full(64, 9.0)
    got = mccarthy_smyth_treat_p(lfc, se, dfv, 0.5, gamma_scale=0.1)
    ref = treat_ref(lfc, se, dfv, 0.5, gamma_scale=0.1)
    assert _max_abs(got, ref) == 0.0
    # gamma_scale = inf -> 1.0 on valid entries (reference semantics)
    got_inf = mccarthy_smyth_treat_p(lfc, se, dfv, 0.5, gamma_scale=np.inf)
    ref_inf = treat_ref(lfc, se, dfv, 0.5, gamma_scale=np.inf)
    assert _max_abs(got_inf, ref_inf) == 0.0


@requires_native
def test_treat_thread_count_invariance_and_monotonicity() -> None:
    rng = np.random.default_rng(13)
    n = 5000
    lfc = rng.normal(0, 1, n)
    se = np.abs(rng.normal(0.4, 0.1, n)) + 1e-3
    df = rng.uniform(1.0, 100.0, n)
    a = nat.mccarthy_smyth_treat_p_native(lfc, se, df, 0.5, 0.0, n_threads=1)
    b = nat.mccarthy_smyth_treat_p_native(lfc, se, df, 0.5, 0.0, n_threads=4)
    assert a is not None and b is not None
    assert np.array_equal(a, b), "batch TREAT must be bit-identical across thread counts"
    # strictly monotone decreasing in |theta| for fixed se/df/tau
    tt = np.linspace(0.0, 5.0, 200)
    p = mccarthy_smyth_treat_p(tt, 0.3, 10.0, 0.5)
    assert np.all(np.diff(p) <= 1e-15)


# ---------------------------------------------------------------------------
# Robust EB parity (qm_fit_f_dist_robustly_c)
# ---------------------------------------------------------------------------


def _assert_eb_parity(x, df, tol: float = 1e-12, winsor=(0.05, 0.10)) -> None:
    ref, got = _eb_pair(x, df, winsor)
    d0r, s02r, df2r, poutr = ref
    d0g, s02g, df2g, poutg = got
    assert _max_abs([d0r], [d0g]) <= tol, f"d0 diff {_max_abs([d0r], [d0g]):.3e}"
    assert _max_abs([s02r], [s02g]) <= tol, f"s02 diff {_max_abs([s02r], [s02g]):.3e}"
    assert _max_rel(df2r, df2g) <= tol, f"d0_eff rel diff {_max_rel(df2r, df2g):.3e}"
    assert _max_abs(poutr, poutg) <= tol, f"prob_out diff {_max_abs(poutr, poutg):.3e}"


@requires_native
def test_eb_parity_winsorized_outliers_uniform_df() -> None:
    rng = np.random.default_rng(20261224)
    for trial in range(25):
        n = int(rng.integers(50, 800))
        x = rng.f(6.0, 12.0, n) * 1.25
        k = min(40, n // 4)
        x[:k] *= rng.uniform(12.0, 80.0, k)
        df = np.full(n, 6.0)
        _assert_eb_parity(x, df)


@requires_native
def test_eb_parity_infinite_d0_branch() -> None:
    """d0 = inf when the winsorized residual variance is at or below the
    infinite-df (chi-square limit) theoretical winsorized variance — i.e.
    low-dispersion ratios, not outliers."""
    rng = np.random.default_rng(77)
    for _ in range(15):
        n = int(rng.integers(50, 500))
        x = 1.0 + rng.normal(0.0, 1e-6, n)  # nearly constant ratios
        x = np.maximum(x, 1e-12)
        df = np.full(n, 6.0)
        ref, got = _eb_pair(x, df)
        assert math.isinf(ref[0]) and math.isinf(got[0]), "expected d0 = inf branch"
        _assert_eb_parity(x, df)
        # monotone non-increasing df2_shrunk in the ratio (reference property)
        order = np.argsort(x, kind="mergesort")
        d_ord = got[2][order]
        finite = np.isfinite(d_ord)
        assert np.all((d_ord[1:][finite[1:] & finite[:-1]] <= d_ord[:-1][finite[1:] & finite[:-1]] + 1e-9))


@requires_native
def test_eb_parity_edge_categories() -> None:
    rng = np.random.default_rng(99)
    # huge df
    for _ in range(8):
        n = int(rng.integers(50, 400))
        _assert_eb_parity(rng.f(6.0, 1e6, n), np.full(n, 1e6))
    # tiny df2 (heavy-tailed F)
    for _ in range(8):
        n = int(rng.integers(50, 400))
        _assert_eb_parity(rng.f(2.0, 0.5, n), np.full(n, 2.0))
    # tiny n (Smyth fallback, n < 3)
    for n in (0, 1, 2):
        x = rng.f(6.0, 12.0, n)
        _assert_eb_parity(x, np.full(n, 6.0))
    # all-zero ratios -> median <= 0 branch
    _assert_eb_parity(np.zeros(50), np.full(50, 6.0))
    # NaN / negative / inf inputs -> filter + scatter-back semantics
    for _ in range(8):
        n = int(rng.integers(20, 300))
        x = np.abs(rng.normal(1.0, 3.0, n))
        df = np.full(n, 4.0)
        x[0] = np.nan
        x[1] = -1.0
        df[2] = np.nan
        df[3] = 0.0
        x[4] = np.inf
        df[5] = 1e-9
        _assert_eb_parity(x, df)
    # zero-df / negative-df mixed with valid entries
    for _ in range(8):
        n = int(rng.integers(20, 300))
        x = rng.f(6.0, 12.0, n)
        df = np.full(n, 6.0)
        df[0] = 1e-9
        df[1] = 0.0
        df[2] = -3.0
        x[3] = np.nan
        _assert_eb_parity(x, df)
    # all inputs invalid -> inf/1.0/inf/0 sentinel return
    x = np.array([np.nan, -1.0, np.inf])
    df = np.array([np.nan, 0.0, -1.0])
    ref, got = _eb_pair(x, df)
    assert math.isinf(ref[0]) and math.isinf(got[0])
    assert ref[1] == got[1] == 1.0
    assert np.all(np.isinf(got[2])) and np.all(got[3] == 0.0)
    # custom winsor tails and prior clips
    rng2 = np.random.default_rng(1234)
    x = rng2.f(6.0, 12.0, 300)
    df = np.full(300, 6.0)
    _assert_eb_parity(x, df, winsor=(0.01, 0.25))
    _assert_eb_parity(x, df, winsor=(0.2, 0.2))


@requires_native
def test_eb_tied_ratios_identical_df2_shrunk() -> None:
    rng = np.random.default_rng(555)
    n = 120
    x = rng.f(6.0, 12.0, n)
    x[10:15] = 5.0  # exact ties
    x[20:25] = 5.0
    df = np.full(n, 6.0)
    ref, got = _eb_pair(x, df)
    assert _max_abs(ref[2], got[2]) < 1e-12
    assert abs(got[2][10] - got[2][14]) < 1e-12
    assert abs(got[2][10] - got[2][20]) < 1e-12


@requires_native
def test_eb_parity_heterogeneous_df_documented_bound() -> None:
    """Heterogeneous-df mapping branch: documented relaxed bound.

    The reference maps each gene's ratio onto the max-df1 F reference through
    a 256-point log-grid inversion of the F survival function; near p = 1e-12
    the beta density vanishes, so the inversion amplifies 1-ulp exp/log noise
    (numpy SVML vs libm, see module docstring) by up to ~1e6.  d0 stays within
    a few ulps relative (its absolute error grows only when d0 itself is large);
    s02 / d0_eff / prob_out carry the amplified noise.  The bound
    below is set from a 600-trial sweep (worst observed 2.1e-7 abs) with 5x
    margin, and ``test_heterodf_parity_vs_libm_reference_subprocess`` below
    proves the residual is pure SVML dispatch noise (the C kernel matches the
    libm-reference to < 1e-12 on the same inputs).
    """
    rng = np.random.default_rng(31337)
    worst = 0.0
    worst_d0_rel = 0.0
    for _ in range(40):
        n = int(rng.integers(50, 500))
        df = rng.uniform(3.5, 6.0, n)
        x = np.array([rng.f(d, 10.0) for d in df])
        ref, got = _eb_pair(x, df)
        # d0 can be ~1e6 on this branch, where the u-bisection derivative
        # 1/(1-u)^2 amplifies 1-ulp noise in absolute terms while the relative
        # error stays at the few-ulp level; accept min(abs, rel) for d0.
        worst_d0_rel = max(worst_d0_rel, _max_rel([ref[0]], [got[0]]))
        worst = max(
            worst,
            min(_max_abs([ref[0]], [got[0]]), _max_rel([ref[0]], [got[0]])),
            _max_abs([ref[1]], [got[1]]),
            _max_rel(ref[2], got[2]),
            _max_abs(ref[3], got[3]),
        )
    print(f"\nheterodf vs default ref: worst {worst:.3e} (d0 worst rel {worst_d0_rel:.3e})")
    assert worst < 1e-6, f"heterodf worst amplified diff {worst:.3e}"


@requires_native
def test_heterodf_parity_vs_libm_reference_subprocess() -> None:
    """Decisive noise-attribution test for the heterogeneous-df branch.

    On this AVX-512 host, default-env numpy dispatches float64 np.exp/np.log to
    Intel SVML (<= 1 ulp from libm), and the reference's ill-conditioned
    tail-quantile inversion amplifies that to ~1e-7 in s02/df2_shrunk/prob_out.
    Running the *same reference code* in a subprocess with SVML dispatch disabled
    (NPY_DISABLE_CPU_FEATURES) makes np.exp/np.log bit-identical to libm — the
    same libm the ISO C99 kernel calls.  The C kernel must then match that
    libm-reference to < 1e-12 (expected bit-exact), proving the port is faithful
    and 100% of the residual vs the default-env reference is SVML dispatch noise.
    """
    import os
    import tempfile

    rng = np.random.default_rng(31337)
    cases = []
    for _ in range(12):
        n = int(rng.integers(80, 400))
        df = rng.uniform(3.5, 6.0, n)
        x = np.array([rng.f(d, 10.0) for d in df])
        cases.append((x, df))

    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, "cases.npz")
        out_path = os.path.join(td, "ref_out.npz")
        np.savez(
            in_path,
            **{f"x{i}": c[0] for i, c in enumerate(cases)},
            **{f"df{i}": c[1] for i, c in enumerate(cases)},
        )
        code = (
            "import numpy as np\n"
            "import quickmaffs.huber_nb as H\n"
            # Pin the reference to the pure-Python scalar f_sf path so this\n"
            # comparison is identical whether or not libquickmaffs_core.so\n"
            # (whose C++ f_sf kernel is NOT bit-identical to the Python scalar\n"
            # path, worst ~6e-15) is built in the checkout.\n"
            "_orig_f_sf = H.f_sf\n"
            "H.f_sf = lambda *a, **k: _orig_f_sf(*a, use_native=False, **k)\n"
            "from quickmaffs.huber_nb import phipson_smyth_eb_parameters as ref\n"
            f"d = np.load('{in_path}')\n"
            "out = {}\n"
            f"for i in range({len(cases)}):\n"
            "    r = ref(d[f'x{i}'], d[f'df{i}'])\n"
            "    out[f'd0_{i}'] = r[0]\n"
            "    out[f's02_{i}'] = r[1]\n"
            "    out[f'df2_{i}'] = r[2]\n"
            "    out[f'pout_{i}'] = r[3]\n"
            f"np.savez('{out_path}', **out)\n"
            "print('SUBPROCESS_REF_OK')\n"
        )
        env = dict(os.environ)
        env["NPY_DISABLE_CPU_FEATURES"] = "X86_V4 X86_V3 AVX512_ICL AVX512_SPR"
        env["PYTHONPATH"] = _repo_root()
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=_repo_root(),
            env=env,
            timeout=300,
        )
        assert res.returncode == 0, res.stderr[-2000:]
        assert "SUBPROCESS_REF_OK" in res.stdout
        libm = np.load(out_path)

        worst_c_vs_libm = 0.0
        worst_default_vs_libm = 0.0
        for i, (x, df) in enumerate(cases):
            got = nat.fit_f_dist_robustly_native(x, df)
            assert got is not None
            worst_c_vs_libm = max(
                worst_c_vs_libm,
                _max_abs([got[0]], [float(libm[f"d0_{i}"])]),
                _max_abs([got[1]], [float(libm[f"s02_{i}"])]),
                _max_rel(got[2], libm[f"df2_{i}"]),
                _max_abs(got[3], libm[f"pout_{i}"]),
            )
            default = phipson_smyth_eb_parameters(x, df)
            worst_default_vs_libm = max(
                worst_default_vs_libm,
                _max_abs([default[1]], [float(libm[f"s02_{i}"])]),
                _max_rel(default[2], libm[f"df2_{i}"]),
            )
        print(
            f"\nheterodf: C-vs-libm-ref worst {worst_c_vs_libm:.3e}; "
            f"default(SVML)-ref-vs-libm-ref worst {worst_default_vs_libm:.3e}"
        )
        assert worst_c_vs_libm < 1e-12, (
            f"C kernel deviates from the libm reference by {worst_c_vs_libm:.3e}"
        )


@requires_native
def test_eb_wrapper_fit_f_dist_robustly() -> None:
    rng = np.random.default_rng(2024)
    n = 400
    x = rng.f(6.0, 12.0, n) * 1.25
    x[:30] *= rng.uniform(10.0, 60.0, 30)
    df = np.full(n, 6.0)
    r_nat = fit_f_dist_robustly(x, df)
    r_py = fit_f_dist_robustly(x, df, use_native=False)
    assert r_nat["native"] is True
    assert r_py["native"] is False
    for key in ("d0", "s02"):
        assert _max_abs([r_nat[key]], [r_py[key]]) < 1e-12
    for key in ("d0_eff", "df2_shrunk", "s2_post", "prob_outlier"):
        assert _max_rel(r_nat[key], r_py[key]) < 1e-12, key
    assert r_nat["trend"] is None
    # s2_post lies between the observed variance and the prior scale
    s02 = r_nat["s02"]
    lo = np.minimum(x, s02)
    hi = np.maximum(x, s02)
    ok = np.isfinite(r_nat["s2_post"])
    assert np.all(r_nat["s2_post"][ok] >= lo[ok] - 1e-9)
    assert np.all(r_nat["s2_post"][ok] <= hi[ok] + 1e-9)
    # invalid entries -> NaN s2_post, scatter-back d0_eff
    x_bad = x.copy()
    x_bad[0] = np.nan
    r_bad = fit_f_dist_robustly(x_bad, df)
    assert math.isnan(r_bad["s2_post"][0])
    assert r_bad["d0_eff"][0] == r_bad["d0"]
    assert r_bad["prob_outlier"][0] == 0.0
    # covariate trend path: native and pure-Python wrapper agree
    cov = rng.uniform(0.0, 10.0, n)
    rc_nat = fit_f_dist_robustly(x, df, covariate=cov)
    rc_py = fit_f_dist_robustly(x, df, covariate=cov, use_native=False)
    assert rc_nat["native"] is True and rc_py["native"] is False
    assert rc_nat["trend"] is not None and rc_nat["trend"].shape == (n,)
    assert np.shape(rc_nat["s02"]) == (n,)
    assert _max_abs([rc_nat["d0"]], [rc_py["d0"]]) < 1e-12
    assert _max_rel(rc_nat["d0_eff"], rc_py["d0_eff"]) < 1e-12
    assert _max_rel(rc_nat["s2_post"], rc_py["s2_post"]) < 1e-12
    # length validation
    with pytest.raises(ValueError):
        fit_f_dist_robustly(x, df[:-1])
    with pytest.raises(ValueError):
        fit_f_dist_robustly(x, df, covariate=cov[:-1])


# ---------------------------------------------------------------------------
# Kish contrast arm leverage (qm_contrast_arm_leverage_c / qm_max_design_leverage_c)
# ---------------------------------------------------------------------------


@requires_native
def test_leverage_parity_random_designs() -> None:
    rng = np.random.default_rng(6060)
    worst_lev = 0.0
    worst_mlev = 0.0
    for trial in range(150):
        m = int(rng.integers(2, 80))
        p = int(rng.integers(1, 9))
        X = rng.normal(size=(m, p))
        kind = trial % 6
        if kind == 1 and p >= 2:
            X[:, 1] = X[:, 0]  # collinear
        elif kind == 2:
            X[:] = 0.0  # all-zero design
        elif kind == 3 and p >= 2:
            X[:, -1] = 0.0  # zero column
        elif kind == 4:
            X = np.abs(X) + 0.1
        elif kind == 5 and m > p:
            X[p:] = X[: m - p]  # duplicated rows (rank-deficient-ish)
        nc = int(rng.integers(1, 4))
        C = rng.normal(size=(nc, p))
        if trial % 7 == 0:
            C[0] = 0.0  # zero contrast row
        if trial % 11 == 0 and nc > 1:
            C[1] = np.nan  # NaN contrast row
        ref = _contrast_effective_arm_leverage_py(X, C)
        got = nat.contrast_arm_leverage_native(X, C)
        assert got is not None
        worst_lev = max(worst_lev, abs(ref - got))
        ref_m = _max_design_leverage(X)
        got_m = nat.max_design_leverage_native(X)
        assert got_m is not None
        worst_mlev = max(worst_mlev, abs(ref_m - got_m))
        # wide designs (m < p) exercise the transposed SVD path
        if trial % 9 == 0:
            Xw = rng.normal(size=(3, 7))
            Cw = rng.normal(size=(2, 7))
            rw = _contrast_effective_arm_leverage_py(Xw, Cw)
            gw = nat.contrast_arm_leverage_native(Xw, Cw)
            assert gw is not None
            worst_lev = max(worst_lev, abs(rw - gw))
    assert worst_lev < 1e-12, f"leverage worst {worst_lev:.3e}"
    assert worst_mlev < 1e-12, f"max-design leverage worst {worst_mlev:.3e}"


@requires_native
def test_leverage_balanced_designs_exact() -> None:
    for n_per in (3, 4, 6, 7, 12, 20, 50):
        X = np.zeros((2 * n_per, 2))
        X[:n_per, 0] = 1.0
        X[n_per:, 1] = 1.0
        c = np.array([-1.0, 1.0])
        got = nat.contrast_arm_leverage_native(X, c.reshape(1, -1))
        assert got is not None
        assert abs(got - 1.0 / n_per) < 1e-12, f"n_per={n_per}: {got}"
        # 8-group balanced design
    X8 = np.zeros((64, 8))
    for g in range(8):
        X8[g * 8 : (g + 1) * 8, g] = 1.0
    c8 = np.zeros(8)
    c8[0] = -1.0
    c8[1] = 1.0
    got8 = nat.contrast_arm_leverage_native(X8, c8.reshape(1, -1))
    assert got8 is not None
    assert abs(got8 - 1.0 / 8.0) < 1e-12


@requires_native
def test_leverage_invariances_and_wired_guard() -> None:
    rng = np.random.default_rng(77)
    n_per = 6
    X = np.zeros((2 * n_per, 2))
    X[:n_per, 0] = 1.0
    X[n_per:, 1] = 1.0
    c = np.array([-1.0, 1.0])
    base = _contrast_effective_arm_leverage(X, c)
    A = np.array([[2.5, -1.3], [0.7, 4.1]])
    perm = rng.permutation(2 * n_per)
    assert abs(base - _contrast_effective_arm_leverage(X @ A, A.T @ c)) < 1e-12  # GL(P)
    assert abs(base - _contrast_effective_arm_leverage(X[perm], c)) < 1e-12  # S_N
    assert abs(base - _contrast_effective_arm_leverage(X, 7.5 * c)) < 1e-12  # scale
    # contrast=None keeps the pure-Python _max_design_leverage path
    assert _contrast_effective_arm_leverage(X, None) == _max_design_leverage(X)
    # wired small-n guard + effective Huber cutoff c/(1 - min(h_c, 0.5))
    # (Carbon-06 regression shape); 6v6 balanced -> h_c = 1/6 -> c_eff = 1.8/(5/6) = 2.16
    assert _small_n_sample_weight_guard(True, X, None, contrast=c) is False
    assert abs(_effective_c_huber_for_robust_eb(1.8, X, None, contrast=c) - 2.16) < 1e-12
    # 4v4 balanced -> h_c = 1/4 -> c_eff = 1.8/0.75 = 2.4
    X4 = np.zeros((8, 2))
    X4[:4, 0] = 1.0
    X4[4:, 1] = 1.0
    assert abs(_effective_c_huber_for_robust_eb(1.8, X4, None, contrast=c) - 2.4) < 1e-12
    N = 40
    arm = np.r_[np.zeros(20), np.ones(20)]
    age = rng.normal(50.0, 5.0, N)
    age[0] = 120.0
    X_age = np.c_[np.ones(N), arm, age]
    c_arm = np.array([0.0, 1.0, 0.0])
    assert _small_n_sample_weight_guard(True, X_age, None, contrast=c_arm) is True
    assert _effective_c_huber_for_robust_eb(1.8, X_age, None, contrast=c_arm) < 2.0
    # 1-D contrast input routes through the native kernel and matches the reference
    assert abs(_contrast_effective_arm_leverage(X, c) - _contrast_effective_arm_leverage_py(X, c)) < 1e-12
    bad = np.zeros((1, 3))
    assert _contrast_effective_arm_leverage(X, bad) == _max_design_leverage(X)


@requires_native
def test_leverage_fallback_without_native() -> None:
    import quickmaffs.huber_nb as H

    rng = np.random.default_rng(5)
    X = rng.normal(size=(12, 3))
    C = rng.normal(size=(2, 3))
    orig = H._native_contrast_arm_leverage
    H._native_contrast_arm_leverage = lambda Xa, Ca: None
    try:
        got = _contrast_effective_arm_leverage(X, C)
    finally:
        H._native_contrast_arm_leverage = orig
    assert got == _contrast_effective_arm_leverage_py(X, C)


# ---------------------------------------------------------------------------
# eb.py TREAT wrapper parity (scalar + vectorized)
# ---------------------------------------------------------------------------


@requires_native
def test_eb_module_treat_wrapper_parity() -> None:
    rng = np.random.default_rng(808)
    worst = 0.0
    for _ in range(40):
        n = int(rng.integers(1, 100))
        lfc = rng.normal(0, 2, n)
        se = np.abs(rng.normal(0.5, 0.3, n)) + 1e-4
        df = rng.uniform(0.5, 200.0, n)
        tau = float(rng.choice([0.0, 0.3, 1.5]))
        mu = float(rng.choice([0.0, -1.0, 0.7]))
        got = mccarthy_smyth_treat_p(lfc, se, df, tau, mu_scale_shift=mu)
        # Check the default core path too, but reserve bitwise checks for
        # the Python reference whose scalar arithmetic the C99 kernel ports.
        core = treat_ref(lfc, se, df, tau, mu_scale_shift=mu)
        worst = max(worst, _max_abs(got, core))
        ref = treat_ref(lfc, se, df, tau, mu_scale_shift=mu, use_native=False)
        worst = max(worst, _max_abs(got, ref))
        # scalar input returns a Python float
        s = mccarthy_smyth_treat_p(float(lfc[0]), float(se[0]), float(df[0]), tau, mu_scale_shift=mu)
        assert isinstance(s, float)
        assert _bits(s) == _bits(np.asarray(ref).ravel()[0]) or (
            math.isnan(s) and math.isnan(np.asarray(ref).ravel()[0])
        )
    assert worst < 1e-12, f"wrapper TREAT worst {worst:.3e}"


# ---------------------------------------------------------------------------
# Zero-SciPy isolation
# ---------------------------------------------------------------------------


def test_zero_scipy_subprocess() -> None:
    code = (
        "import sys; sys.modules['scipy'] = None;"
        "import numpy as np;"
        "from quickmaffs.eb import fit_f_dist_robustly, mccarthy_smyth_treat_p;"
        "from quickmaffs import _native_robust_eb as nat;"
        "assert nat.available();"
        "rng = np.random.default_rng(1);"
        "x = rng.f(6.0, 12.0, 200); df = np.full(200, 6.0);"
        "r = fit_f_dist_robustly(x, df); assert r['native'];"
        "p = mccarthy_smyth_treat_p(np.array([1.0, 2.0]), 0.5, 8.0, 0.25);"
        "assert p.shape == (2,);"
        "assert 'scipy' not in [k for k, v in sys.modules.items() if v is not None];"
        "print('ZERO_SCIPY_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=_repo_root(),
        timeout=180,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ZERO_SCIPY_OK" in res.stdout


def _repo_root() -> str:
    from pathlib import Path

    return str(Path(__file__).resolve().parent.parent)


# ---------------------------------------------------------------------------
# Timing / speedup
# ---------------------------------------------------------------------------


@requires_native
def test_timing_speedup() -> None:
    """Best-of-3 wall-clock comparison (min isolates the measurement from
    background CPU contention); the pure-Python reference loops per element."""
    rng = np.random.default_rng(31415)
    n = 20000
    x = rng.f(6.0, 12.0, n) * 1.25
    x[: n // 20] *= rng.uniform(10.0, 50.0, n // 20)
    df = np.full(n, 6.0)

    def _best_of_3(fn) -> float:
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    ref = phipson_smyth_eb_parameters(x, df, use_native=False)
    t_py = _best_of_3(lambda: phipson_smyth_eb_parameters(x, df, use_native=False))
    nat.fit_f_dist_robustly_native(x, df)  # warmup
    t_c = _best_of_3(lambda: nat.fit_f_dist_robustly_native(x, df))
    got = nat.fit_f_dist_robustly_native(x, df)
    assert got is not None
    assert _max_abs([ref[0]], [got[0]]) < 1e-12

    m = 40000
    lfc = rng.normal(0, 1, m)
    se = np.abs(rng.normal(0.5, 0.2, m)) + 1e-3
    dfv = rng.uniform(1.0, 50.0, m)
    t_py_treat = _best_of_3(lambda: treat_ref(lfc, se, dfv, 0.5, use_native=False))
    nat.mccarthy_smyth_treat_p_native(lfc, se, dfv, 0.5, 0.0, n_threads=4)  # warmup
    t_c_treat = _best_of_3(
        lambda: nat.mccarthy_smyth_treat_p_native(lfc, se, dfv, 0.5, 0.0, n_threads=4)
    )

    speed_eb = t_py / max(t_c, 1e-9)
    speed_treat = t_py_treat / max(t_c_treat, 1e-9)
    print(f"\nEB fit n={n}: python {t_py:.3f}s native {t_c:.4f}s speedup {speed_eb:.1f}x")
    print(f"TREAT n={m}: python {t_py_treat:.3f}s native {t_c_treat:.4f}s speedup {speed_treat:.1f}x")
    assert speed_eb > 3.0, f"EB speedup only {speed_eb:.2f}x"
    assert speed_treat > 3.0, f"TREAT speedup only {speed_treat:.2f}x"


def test_concentrated_high_df_log_f_density_not_capped_at_one() -> None:
    """Regression: log-F densities > 1 (e.g. F(100,100), F(500,500)) must not clip at log_pdf=0."""
    from quickmaffs.huber_nb import _winsorized_log_f_moments as nb_wm
    from quickmaffs.ql_deviance import _winsorized_log_f_moments as ql_wm

    for d1, d2 in ((100.0, 100.0), (500.0, 500.0), (200.0, 400.0)):
        m_ql, v_ql = ql_wm(d1, d2, 0.05, 0.10)
        m_nb, v_nb = nb_wm(d1, d2, 0.05, 0.10)
        assert abs(m_ql - m_nb) < 1e-11, f"mean mismatch at F({d1},{d2}): {m_ql} vs {m_nb}"
        assert abs(v_ql - v_nb) < 1e-11, f"var mismatch at F({d1},{d2}): {v_ql} vs {v_nb}"
