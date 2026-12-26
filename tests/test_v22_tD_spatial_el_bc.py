"""Track 22D. Run pytest -s to print the calibration and timing receipts."""

import math
from time import perf_counter

import numpy as np
import pytest

from quickmaffs import spatial_reml as sp
from quickmaffs import thinning as th


def _reference(x, mode):
    """Independent bisection, direct log sum and Student density quadrature."""
    n = len(x)
    z = np.asarray(x, dtype=float)
    if mode == "ael":
        z = np.append(z, -max(1, math.log(n) / 2) * z.mean())
    lo, hi = -1 / max(z), -1 / min(z)
    for _ in range(80):
        mid = (lo + hi) / 2
        if (z / (1 + mid * z)).sum() > 0:
            lo = mid
        else:
            hi = mid
    ratio = 2 * np.log1p(mid * z).sum()
    if mode == "el_owen":
        return math.erfc(math.sqrt(ratio / 2))
    v = (x - x.mean()) / x.std()
    b = (v**4).mean() / 2 - (v**3).mean() ** 2 / 3
    f = ratio / (1 + np.clip(b - 1.5, 0, n / 2) / n)
    # Substitution t = sqrt(df) * tan(theta) in the two-sided t tail.
    grid, weights = np.polynomial.legendre.leggauss(48)

    def area(limit):
        return limit * (weights @ np.sin((1 + grid) * limit / 2) ** (n - 2))

    return area(math.atan(math.sqrt((n - 1) / f))) / area(math.pi / 2)


@pytest.mark.parametrize("mode", ["el_owen", "el_bartlett", "ael"])
def test_donor_el_reference_and_scale(mode):
    x = np.r_[np.full(24, -1.), 4.]
    y = np.linspace(-2., 2.4, 25)
    out = sp.donor_el_test([x, y], inference=mode)
    np.testing.assert_allclose(out["p_el"], [_reference(v, mode) for v in (x, y)],
                               rtol=2e-12)
    np.testing.assert_allclose(out["effect"], [-0.8, 0.2])
    np.testing.assert_allclose(out["se"], np.std([x, y], axis=1, ddof=1) / 5)
    assert (out["df"] == 24).all() and not out["monte_carlo"]
    assert not out["n_assignments"].any() and not out["p_min"].any()
    scaled = sp.donor_el_test([x * 1e-200, x * -1e200], inference=mode)
    for key in ("p_model", "p_el"):
        np.testing.assert_allclose(scaled[key], out[key][0], rtol=1e-12)
    shifted = sp.donor_el_test([x + 7], mu0=7, inference=mode)
    assert shifted["effect"][0] == 6.2
    for key in ("p_model", "p_el"):
        assert shifted[key][0] == pytest.approx(out[key][0], rel=2e-13)


def test_hull_guard_mask_and_tiny_shift():
    x = [[1, 1, 1 + 1e-15, 1], [1, 2, np.nan, np.inf],
         [-1, 0, 1, np.nan], [0, 1, 2, 3]]
    for mode in ("el_owen", "el_bartlett", "el"):
        r = sp.donor_el_test(x, inference=mode)
        np.testing.assert_equal(r["status"], [1, 1, 0, 0])
        np.testing.assert_equal(r["n_active"], [4, 2, 3, 4])
        np.testing.assert_equal(r["p_el"][:3], 1.)
        assert (r["p_el"][3] > 0) == (mode == "el")
    assert not sp.donor_el_test(x, active_mask=[1]*4)["testable"][2]
    assert sp.donor_el_test(x, active_mask=[1, 1, 1, 0])["testable"][2]
    for bad in (dict(active_mask=[1]), dict(active_mask=[0, 1, 1, 2]),
                dict(mu0=np.inf), dict(inference="component")):
        with pytest.raises(ValueError):
            sp.donor_el_test(x, **bad)
    assert not sp.donor_el_test(np.full((1, 1000), 0.9))["testable"][0]
    remote = sp.donor_el_test([[-1, 0, 1]], mu0=1e155, inference=5)
    # At this scale the limiting residuals are [-1, -1, -1, +1].
    f = 2 * (3 * math.log(1.5) + math.log(0.5))
    assert remote["p_el"][0] == pytest.approx(1 - math.sqrt(f / (f + 2)), rel=1e-13)
    # At |t| ~ 1e-14 both the chi-square and reflected F tail must resolve
    # the shift. A naive direct log sum loses the leading quadratic term.
    delta = 2.**-47
    z = np.array([-1, -1, 1, 1]) + delta
    for mode in ("el_owen", "el_bartlett", "ael"):
        p = sp.donor_el_test([z, -z], inference=mode)["p_el"]
        root = (1.5 if mode == "ael" else 2) * delta
        density = math.sqrt(2 / math.pi) if mode == "el_owen" else 4 / (math.pi * math.sqrt(3))
        np.testing.assert_allclose(p, 1 - density * root, atol=2e-16, rtol=0)
    # A root close to a very distant pole cannot be reached by doubling
    # the first Newton step 60 times.
    far = sp.donor_el_test([[-1e-100, 1, 1]], inference="el_owen")
    ratio = 2 * (2 * math.log(2e100 / 3) + math.log(1 / 3))
    assert far["p_el"][0] == pytest.approx(math.erfc(math.sqrt(ratio / 2)), rel=1e-12, abs=0)


def _shocks(rng, n, donors):
    shocks = rng.random((n, donors)) < 0.2
    return np.where(shocks, 4., -1.) + rng.normal(0., 0.15, shocks.shape)


def _plan(donors):
    d = np.repeat(np.arange(donors), 2)
    return sp.spatial_plan(np.zeros((d.size, 2)), d, d, np.tile([0, 1], donors),
                           np.ones(d.size), min_cells=1, min_fovs=1)


def _families(p):
    return sum(np.min(sp.spatial_by(row)) <= 0.05 for row in p.reshape(-1, 500))


def test_plan_el_reuse_and_aliases():
    plan = _plan(25)
    y = np.random.default_rng(22).poisson(4, (32, 50))
    rows, cols = np.nonzero(y)
    csr = np.r_[0, np.bincount(rows).cumsum()], cols, y[rows, cols]
    effects = sp.spatial_effects(csr, plan)
    for mode in ("el_owen", "el_bartlett", "ael", "el"):
        a = sp.spatial_de(csr, plan, inference=mode, n_threads=1)
        b = sp.spatial_infer(effects, plan, inference=mode, n_threads=8)
        c = sp.donor_el_test(effects, inference="ael" if mode == "el" else mode)
        for name in ("p_el", "p_exact", "q_by", "effect", "se", "n_active", "p_model"):
            np.testing.assert_equal(a[name], b[name])
            np.testing.assert_equal(a[name], c[name])
        assert not a["monte_carlo"] and not b["monte_carlo"]


def test_skewed_shocks():
    x = _shocks(np.random.default_rng(2204), 50_000, 25)
    inside = (x.min(1) < 0) & (x.max(1) > 0)
    # All-one-sign samples have exactly two extreme assignments. This
    # gives a rigorous lower bound on exact sign-flip BY family errors.
    exact_bound = _families(np.where(inside, 1., 2 / 2**25))
    assert exact_bound > 50
    # At D=25 the production sign-flip API actually uses 9999 draws.
    flip = sp.spatial_infer(x, _plan(25), inference="exact_signflip", adjust=None)
    assert flip["monte_carlo"]
    p = flip["p_exact"]
    bh = sum(np.min(th.adjust(row, "bh")) <= .05 for row in p.reshape(-1, 500))
    assert bh > 50
    # Clipping changes the target mean to about -0.44 under the raw null.
    clipped = sp.donor_el_test(np.clip(x, -1.8, 1.8), adjust=None)
    huber = _families(clipped["p_model"])
    assert huber > 90
    print("100 null panels, outside rows, exact BY lower bound, MC BH, MC BY, clipped BY",
          (~inside).sum(), exact_bound, bh, _families(p), huber)
    x40 = _shocks(np.random.default_rng(2240), 50_000, 40)
    for mode in ("el_bartlett", "ael"):
        p = sp.donor_el_test(x, inference=mode, adjust=None)["p_el"]
        # Keep all 500 slots in the BY denominator. Also check BY on
        # families restricted to their straddling genes only.
        errors = _families(np.where(inside, p, 1.))
        subset = sum(sp.spatial_by(row[keep]).min() <= .05
                     for row, keep in zip(p.reshape(-1, 500), inside.reshape(-1, 500)))
        p40 = sp.donor_el_test(x40, inference=mode, adjust=None)["p_el"]
        print(mode, "BY all, straddling, subset, D40 raw out of 50000",
              _families(p), errors, subset, (p40 <= .05).sum())
        assert max(errors, subset) / 100 <= .055
        assert np.mean(p40 <= .05) <= .055


def _blocks():
    # 12 blocks per arm, dealt cyclically after sorting by depth and ID.
    # Condition on equal pilot totals to retain all 24 exchangeable units.
    arm = np.repeat([0, 1], 288)
    depth = np.tile(np.repeat([6., 8.], 144), 2)
    pilot = np.arange(576) // 12 % 3 == 0
    rng = np.random.default_rng(2204)
    y = rng.poisson(depth[:, None], size=(576, 4000)).astype(np.uint32)
    y[pilot] = depth[pilot, None]
    return y, arm, depth


def test_bc_calibration_threads_and_single_hit():
    y, arm, depth = _blocks()
    a, b = (th.thinned_bimodality(y, arm, depth, seed=2204, n_threads=t) for t in (1, 8))
    assert a["monte_carlo"].all() and a["testable"].all()
    for key in ("p_perm", "hits", "assignments"):
        assert a[key].tobytes() == b[key].tobytes()
    p = a["p_perm"]
    print("4000 nulls, calls at .05 and .005, mean draws",
          (p <= .05).sum(), (p <= .005).sum(), a["assignments"].mean())
    assert np.mean(p <= .05) <= .05 and np.mean(p <= .005) <= .006
    # One gene has the same pilot and mean, alternating zero and twice
    # the depth within each inference block of the second arm.
    signal = depth.copy()
    signal[288:] *= np.tile(np.repeat([1, 0, 2], 12), 8)
    # Retain the exploratory stream as a sensitivity check. At this
    # cap two extreme draws can cost a lone hit its q < .01 threshold.
    first = y[:, 0].copy()
    y[:, 0] = signal
    trial = th.thinned_bimodality(y, arm, depth, seed=2204, n_threads=4)
    print("seed 2204, gene 0, hits, p and BH q", *(trial[k][0] for k in
          ("hits", "p_perm", "q_bh")))
    assert trial["p_perm"][0] == (trial["hits"][0] + 1) / 1_000_001
    y[:, 0] = first
    y[:, -1] = signal
    mixed = th.thinned_bimodality(y, arm, depth, donor=None, n_threads=4)
    print("signal hits, draws, p and BH q", *(mixed[k][-1] for k in
          ("hits", "assignments", "p_perm", "q_bh")))
    assert mixed["assignments"][-1] == 1_000_000
    assert mixed["p_perm"][-1] <= 2e-6 and mixed["q_bh"][-1] < .01
    assert (mixed["q_bh"] < .01).sum() == 1


def test_bc_speed():
    y, arm, depth = _blocks()
    y = y[:, :1000]
    th.thinned_bimodality(y[:, :8], arm, depth, n_threads=4)

    def timed(draws, stop):
        start = perf_counter()
        out = th.thinned_bimodality(y, arm, depth, seed=2204, draws=draws,
                                   h_stop=stop, n_threads=4)
        elapsed = perf_counter() - start
        assert out["monte_carlo"].all()
        if not stop:
            np.testing.assert_equal(out["assignments"], draws)
        return elapsed

    sequential = timed(1_000_000, 20)
    fixed = timed(65_535, 0)
    print("1000 nulls, seconds sequential, fixed, speedup", sequential, fixed, fixed / sequential)
    assert fixed >= 5 * sequential


def test_bc_replay_counter_draws_and_stopping_boundaries():
    # Equal depths and fixed pilots imply retention one. Reconstruct the
    # 24 unit scores independently and replay every allocation from its ID.
    y = np.random.default_rng(78).poisson(6, (2, 24, 12))
    y[:, ::3] = 6
    values = y[:, np.arange(24) % 3 != 0].transpose(0, 2, 1).reshape(24, 16)
    cross = (values.sum(1)**2 - (values**2).sum(1)) / (16 * 15)
    scores = np.arcsinh(((values * (values - 1)).mean(1) - cross) / cross)
    cut = abs(scores[:12].sum() - scores[12:].sum())
    hits = []
    for j in range(200):
        words = np.empty(12, np.uint64)
        th._call("rng_vector", 78, 8, 0, j, 0, len(words), words)
        idx = list(range(24))
        for i, word in enumerate(words):
            assert word >= 2**64 % (24-i)
            pos = i + int(word) % (24-i)
            idx[i], idx[pos] = idx[pos], idx[i]
        # Balanced Welch ranks equal absolute differences of sums.
        if abs(scores[idx[:12]].sum() - scores[idx[12:]].sum()) >= cut - 1e-13:
            hits.append(j + 1)

    args = y.reshape(-1, 1), np.repeat([0, 1], 288), np.ones(576)
    for stop, cap in ((20, 200), (20, hits[19]), (20, hits[19]-1), (20, 7), (0, 200)):
        out = th.thinned_bimodality(*args, seed=78, h_stop=stop, draws=cap)
        stopped = stop > 0 and hits[stop-1] <= cap
        n = hits[stop-1] if stopped else cap
        count = sum(j <= n for j in hits)
        assert out["monte_carlo"][0]
        assert (out["assignments"][0], out["hits"][0]) == (n, count)
        assert out["p_perm"][0] == (stop / n if stopped else (count + 1) / (cap + 1))
    for invalid in (-1, 2**32, True):
        with pytest.raises(ValueError):
            th.thinned_bimodality(*args, h_stop=invalid)
