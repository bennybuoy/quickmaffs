"""Track 22B. Deterministic refits with no SciPy dependency."""

from itertools import combinations
import math

import numpy as np
import pytest

from quickmaffs._special import digamma, t_sf_two_sided, trigamma
from quickmaffs.causal_sens import coupled_sensitivity_bounds, sensitivity_bounds
from quickmaffs.huber_nb import smyth_eb_parameters


def test_exact_reduction():
    args = (np.array([2., -3.]), [20., 10.], 5., [20., 6.])
    params = dict(df_prior=8., s2_prior=2., a=.2, b=.2, gamma_scale=.1, tau_min=.05)
    fixed = sensitivity_bounds(*args, **params)
    for panel in [False, True]:
        for cap in [0., .4, .9]:
            r = coupled_sensitivity_bounds(*args, **params, panel_mode=panel, r_y_max=cap)
            for key, val in fixed.items():
                np.testing.assert_array_equal(r[key], val)
            for name in ["rv_alpha_diag", "rv_alpha_box"]:
                np.testing.assert_array_equal(r[name + "_coupled"], fixed[name])
            np.testing.assert_array_equal(r["s02_contracted"], 2.)
            np.testing.assert_array_equal(r["d0_lo"], 8.)
            np.testing.assert_array_equal(r["d0_hi"], 8.)
            full = coupled_sensitivity_bounds(
                *args, **params, panel_mode=panel, r_y_max=cap, pi_z=1., frontier=False
            )
            assert not full["status"].any()
            np.testing.assert_allclose(full["s02_contracted"], 2*(1-max(cap, .2)), rtol=1e-14)


@pytest.mark.parametrize("panel", [True, False])
def test_robustness_grid(panel):
    # A skewed panel whose extremising subset keeps growing beyond 95%.
    ss = np.r_[np.full(20, 6.), 6*np.exp(4)]
    d0, s02, _ = smyth_eb_parameters(ss/6, np.full(len(ss), 6))
    assert d0 > 0
    values = []
    for pi in np.linspace(0, 1, 21):
        r = coupled_sensitivity_bounds(
            np.r_[np.zeros(20), 14.], ss, 1., 6., df_prior=d0, s2_prior=s02,
            pi_z=pi, panel_mode=panel, frontier=False,
        )
        assert not r["status"].any()
        values.append([r["rv_alpha_diag_coupled"][-1], r["rv_alpha_box_coupled"][-1]])
    diff = np.diff(values, axis=0)
    assert np.all(diff <= 0)
    if panel:
        assert np.all(diff < 0)
    else:
        # Carbon's summary radius uses min(pi, 1/2) exactly.
        assert np.all(diff[:10] < 0)
        assert np.all(diff[10:] == 0)


def test_fractional_winsor_ranks_and_exhaustive_variance():
    z = np.array([-1.4, -1., -.2, .3, .35, .7, 1.5])
    ss = np.exp(z)*6
    d0, s02, _ = smyth_eb_parameters(ss/6, np.full(len(ss), 6))
    cap, pi, tails = .5, 2.4/len(z), (.2, .27)
    delta = -np.log1p(-cap)
    params = dict(df_prior=d0, s2_prior=s02, r_y_max=cap, winsor_tail_p=tails,
                  pi_z=pi, panel_mode=True, frontier=False)
    r = coupled_sensitivity_bounds(1., ss, 1., 6., **params)
    assert not r["status"].any()

    def winsor(z):
        return np.clip(z, *np.quantile(z, [tails[0], 1-tails[1]])).mean()

    def shift(k):
        return winsor(z) - winsor(np.maximum(z-delta, np.r_[np.full(k, -np.inf), z[:-k]]))

    def vmax(k):
        return max(
            np.var(z - delta*np.isin(np.arange(len(z)), sub), ddof=1)
            for size in range(k+1) for sub in combinations(range(len(z)), size)
        )

    np.testing.assert_allclose(r["s02_contracted"], s02*np.exp(-.6*shift(2)-.4*shift(3)), rtol=1e-14)
    np.testing.assert_allclose(trigamma(r["d0_lo"]/2) + trigamma(3.), .6*vmax(2)+.4*vmax(3),
                               rtol=1e-11)
    assert np.all(r["s02_lo"] <= r["s02_hi"])
    perm = np.array([2, 4, 5, 1, 0, 6, 3])
    shuffled = coupled_sensitivity_bounds(1., ss[perm], 1., 6., **params, n_threads=1)
    for key in ["s02_contracted", "d0_lo", "d0_hi", "p_coupled_hi", "t_adj_lo"]:
        np.testing.assert_allclose(shuffled[key], r[key][perm], rtol=1e-14)


def test_summary_scale_df_and_gaussian_endpoint():
    r = coupled_sensitivity_bounds(
        3., 1., 2., 6., a=.2, b=.4, df_prior=8., s2_prior=2., g_total=20,
        pi_z=.4, winsor_tail_p=(.1, .1), frontier=False,
    )
    assert r["status"] == 0
    np.testing.assert_allclose(r["s02_contracted"], 2*np.sqrt(.6), rtol=1e-15)
    sd = np.sqrt(trigamma(4.) + trigamma(3.))
    inflated = sd - np.sqrt(.4*.6*20/19)*np.log(.6)
    np.testing.assert_allclose(trigamma(r["d0_lo"]/2), inflated**2-trigamma(3.), rtol=1e-11)
    assert r["d0_hi"] == r["d0_worst"] == np.inf
    scale = 2*np.exp(np.log(4.)-digamma(4.))
    np.testing.assert_allclose(r["s02_worst"], scale, rtol=1e-11)
    np.testing.assert_allclose(r["se"], np.sqrt(scale/(2*.8)), rtol=1e-11)
    assert r["p_coupled_hi"] >= math.erfc(r["t_adj_lo"]/np.sqrt(2)) - 1e-14


@pytest.mark.parametrize("kw", [
    dict(pi_z=-.1), dict(pi_z=np.nan), dict(pi_z=1.01), dict(r_y_max=1.),
    dict(g_total=1), dict(g_total=-2), dict(winsor_tail_p=(0., .45)),
    dict(panel_mode=True, pi_z=.2), dict(panel_mode=True, conf_grid=[.1, .2]),
])
def test_reject_bad_configuration(kw):
    with pytest.raises(ValueError):
        coupled_sensitivity_bounds(1., 5., 1., 6., **kw)


@pytest.mark.parametrize("pi", [.25, .5, 1.])
def test_pervasive_batch(pi):
    rng = np.random.default_rng(2202)
    g = 2000
    d = np.repeat([-1., 1.], 4) / np.sqrt(8)
    u = np.tile([-1., 1.], 4) / np.sqrt(8)
    z = np.sqrt(.3)*d + np.sqrt(.7)*u
    short = np.column_stack((np.ones(8), d))
    long = np.column_stack((short, z))
    e = rng.normal(size=(g, 8))
    e -= e @ long @ np.linalg.pinv(long)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    rss = 6 * np.exp(.72 * rng.normal(size=g))
    ranks = rss.argsort().argsort()
    b = np.where(ranks < int(min(pi, .5)*g), .6, 0.)
    if pi == 1:
        b[b == 0] = .01
    theta = rng.uniform(1.6, 4.0, size=g)
    y = theta[:, None]*d + np.sqrt(rss*b)[:, None]*u + np.sqrt(rss*(1-b))[:, None]*e

    def refit(design):
        beta = np.linalg.lstsq(design, y.T, rcond=None)[0]
        resid = y.T - design @ beta
        df = len(d) - design.shape[1]
        ss = np.sum(resid**2, axis=0)
        info = 1 / np.linalg.inv(design.T @ design)[1, 1]
        d0, s02, _ = smyth_eb_parameters(ss/df, np.full(g, df))
        return beta[1], ss, info, df, d0, s02

    t, ss, info, df, d0, s02 = refit(short)
    effect, residual, design_info, nu, prior, scale = refit(long)
    oracle = np.abs(effect) * np.sqrt(design_info*(nu+prior)/(residual+prior*scale))
    p = t_sf_two_sided(oracle, nu+prior, use_native=False)
    params = dict(df_prior=d0, s2_prior=s02, a=.3, b=b, frontier=False)
    fixed = sensitivity_bounds(t, ss, info, df, **params)
    high = ss >= np.quantile(ss, .75)
    t_fixed = np.maximum(0, abs(t)-fixed["bias"])/fixed["se"]
    np.testing.assert_allclose((d @ z)**2, .3, atol=1e-15)
    np.testing.assert_allclose(1-residual/ss, b, atol=2e-14)
    assert np.count_nonzero(b) == pi*g
    assert prior < d0
    assert high.sum() == 500
    assert not fixed["status"].any()
    misses = high & (t_fixed > oracle) & (p > fixed["p"])
    assert misses.sum() > .2*high.sum()
    for panel in [True, False]:
        r = coupled_sensitivity_bounds(
            t, ss, info, df, pi_z=pi, panel_mode=panel, r_y_max=.6, **params
        )
        assert not r["status"].any()
        assert np.all((r["d0_lo"] <= prior) & (prior <= r["d0_hi"]))
        assert np.all(r["t_adj_lo"] <= oracle)
        assert np.all(r["p_coupled_hi"] >= p)


def test_flat_optimum_interval_budget_and_log_tail():
    values = []
    for pi in np.linspace(0, 1, 21):
        r = coupled_sensitivity_bounds(
            4.800349282091254, 7.8932223166833415, 1., 6., df_prior=12., s2_prior=1.,
            pi_z=pi, frontier=False,
        )
        assert r["status"] == 0
        values.append([r["rv_diag"], r["rv_box"]])
    assert np.all(np.diff(values, axis=0) <= 0)
    extreme = coupled_sensitivity_bounds(
        1e60, 10., 1., 6., df_prior=10., s2_prior=1., b=.15, pi_z=.2, frontier=False,
    )
    assert extreme["status"] == 0
    assert np.isfinite(extreme["log_p"]) and extreme["log_p"] < -745


def test_convolved_frontiers_and_finite_prior_witnesses():
    params = dict(a=.2, b=.2, gamma_scale=.1)
    r = coupled_sensitivity_bounds(
        2., 20., 5., 20., df_prior=8., s2_prior=2., pi_z=.5, r_y_max=.9, **params,
    )
    assert r["status"] == 0
    assert np.isinf(r["d0_hi"])
    d = np.r_[r["d0_lo"], 8., 25., 100.]
    scale = 2*np.exp(np.log(4.)-digamma(4.)-np.log(d/2)+digamma(d/2))
    witnesses = sensitivity_bounds(2., 20., 5., 20., df_prior=d, s2_prior=scale, **params)
    assert not witnesses["status"].any()
    assert np.all(r["p_coupled_hi"] >= witnesses["p"] - 1e-11)
    assert np.all(r["joint_margin_bracket"][1] >= witnesses["joint_margin"] - 1e-9)
    for key in ["gamma_star", "short_gamma", "long_gamma"]:
        assert np.all(r[key + "_bracket"][0] <= witnesses[key] + 1e-9)


def test_dense_prior_grid_outward_bounds():
    rng = np.random.default_rng(20261225)
    n = 60
    a, b = rng.uniform(.01, .75, (2, n))
    df = rng.integers(3, 30, n).astype(float)
    d0 = rng.uniform(.7, 50, n)
    ss = rng.uniform(.2, 40, n)
    s = rng.uniform(.05, 4, n)
    r = coupled_sensitivity_bounds(
        4., ss, 1., df, df_prior=d0, s2_prior=s, a=a, b=b, pi_z=.35, frontier=False,
    )
    assert not r["status"].any()
    d = np.geomspace(r["d0_lo"], np.minimum(r["d0_hi"], 1e5), 151)
    scale = s*np.exp(np.log(d0/2)-digamma(d0/2)+digamma(d/2)-np.log(d/2))
    se = np.sqrt((d*scale+ss*(1-b))/((df-1+d)*(1-a)))
    t = np.maximum(0, 4-np.sqrt(ss*a*b/(1-a)))/se
    p = t_sf_two_sided(t, df-1+d, use_native=False)
    assert np.all(r["t_adj_lo"] <= t)
    assert np.all(r["p_coupled_hi"] >= p)
