"""Independent refits and golden fixtures for the Pillar 4 native kernels."""

import numpy as np
import pytest

from quickmaffs.causal_sens import (
    benchmark_covariates,
    orthogonal_latent,
    sensitivity_bounds,
    thin_counts,
    weighted_geometry,
)

close = np.testing.assert_allclose


def golden(**kwargs):
    return sensitivity_bounds(2.0, 20.0, 5.0, 20.0, df_prior=8.0, s2_prior=2.0, **kwargs)


def test_golden_and_baseline_df():
    r = golden(a=0.2, b=0.2, scale_bound=0.3)
    assert r["status"] == 0
    assert r["nu"] == 27 and r["short_df"] == 28
    close(
        [r["rv_q"], r["rv_alpha_box"], r["point_lo"], r["se"], r["p"]],
        [
            0.618033988749895,
            0.336744228161328,
            1.552786404500042,
            0.544331053951817,
            0.008218803978341,
        ],
        rtol=0,
        atol=1e-13,
    )
    for key, truth in [
        ("gamma_star", 0.552481406646668),
        ("short_gamma", 0.873622858191595),
        ("long_gamma", 0.867183560274339),
        ("conf_star", 0.336744228161328),
    ]:
        lo, hi = r[key + "_bracket"]
        assert lo <= truth <= hi and hi - lo <= 1e-8
    close(r["lower"], r["point_lo"] - 0.3)
    close(r["scale_bound_star"], 2 - r["margin"])
    close(sensitivity_bounds(2, 20, 5, 20)["rv_box"], 0.40198868346887423, atol=1e-13, rtol=0)


def test_direct_weighted_refits_and_adverse_signs():
    rng = np.random.default_rng(4461)
    for _ in range(40):
        n = rng.integers(9, 65)
        X = np.c_[np.ones(n), rng.normal(size=(n, 2))]
        z, t = rng.normal(size=(2, n))
        t += 0.6 * z
        Y = rng.normal(size=(25, n)) + t + z
        w = rng.uniform(0.2, 2, Y.shape)
        full = np.c_[X, t, z]
        short = weighted_geometry(Y, full[:, :-1], [0, 0, 0, 1], weights=w, n_threads=1)
        long = weighted_geometry(Y, full, [0, 0, 0, 1, 0], weights=w, omit=[4], n_threads=1)
        a, b = long["x"], long["y"]
        prior = rng.choice([0.0, 1.7, 15.0], size=len(Y))
        res = sensitivity_bounds(
            short, df_prior=prior, s2_prior=1.2, a=a, b=b, frontier=False, n_threads=1
        )
        assert not np.any(res["status"])
        A = np.sqrt(w)[:, :, None] * full
        beta = (np.linalg.pinv(A) @ (np.sqrt(w) * Y)[:, :, None])[:, :, 0]
        rss = np.sum(w * (Y - beta @ full.T) ** 2, axis=1)
        info_inv = np.linalg.inv(A.transpose(0, 2, 1) @ A)[:, 3, 3]
        close(res["bias"], abs(short["theta"] - beta[:, 3]), atol=1e-11, rtol=1e-11)
        close(
            res["se"],
            np.sqrt((rss + prior * 1.2) * info_inv / (n - 5 + prior)),
            atol=1e-11,
            rtol=1e-11,
        )


def test_arbitrary_contrast_and_redundant_nuisance():
    rng = np.random.default_rng(99)
    X = np.c_[np.eye(3)[np.arange(33) % 3], np.ones(33)]
    y = rng.normal(size=33)
    w = rng.uniform(0.2, 2, size=33)
    c = np.array([0.5, 0.5, -1, 0])
    g = weighted_geometry(y, X, c, weights=w)
    A = np.sqrt(w)[:, None] * X
    omega = c @ np.linalg.pinv(A)
    close(g["theta"], omega @ (np.sqrt(w) * y))
    close(g["info"], 1 / (omega @ omega))
    assert g["df"] == 30
    assert weighted_geometry(y, X, [1, 0, 0, 0])["status_name"] == "ALIAS"


def test_finite_df_tails_and_log_tails():
    # Base R log(2) + pt(-x, df, log.p=TRUE), including underflow in linear space.
    df = np.array([1, 3.5, 27, 56, 2000, 100, 500])
    r = sensitivity_bounds([0.01, 1.8, 5.2, 8, 27, 1e6, 1e12], df, 1, df + 1, frontier=False)
    logs = [
        -0.0063863348238784035,
        -1.8553625150912274,
        -10.93628077988725,
        -23.283122836627381,
        -314.15578606820941,
        -1153.8234229059508,
        -12265.192128760249,
    ]
    close(r["p"], np.exp(logs), atol=1e-12, rtol=0)
    close(r["log_p"], logs, atol=1e-11, rtol=0)


def test_box_interior_and_monotone_frontier():
    # Very strong effects require unequal associations.
    r = sensitivity_bounds(9.0, 1.0, 1.0, 5.0, gamma_scale=0.2, a=0.98, b=0.98)
    assert r["status"] == 0 and r["rv_box"] < r["rv_diag"]
    close(r["rv_box"], (81 - (2.7764451051977987 / 2) ** 2) / 82, rtol=0, atol=1e-11)
    assert r["witness_b"] < 0.98
    grid = np.linspace(0, 0.45, 6)
    s = golden(conf_grid=grid, gamma_scale=grid)
    assert np.all(s["status"] == 0)
    assert np.all(np.diff(s["gamma_star"], axis=-1) <= 0)
    assert np.all(np.diff(s["conf_star"], axis=0) <= 0)
    f = golden(gamma_scale=0.552481406646668, a=0.2, b=0.2)
    close([f["p"], f["conf_star"]], [0.05, 0.2], rtol=0, atol=1e-9)


def test_benchmark_block_competition():
    rng = np.random.default_rng(21)
    b = np.eye(3)[np.arange(120) % 3][:, :-1]
    x, p, t = rng.normal(size=(3, 120))
    X = np.c_[np.ones(120), b, x, p, np.zeros(120), t + 0.37 * x]
    Y = rng.normal(size=(3, 120)) + np.array([0.2, 20, 0.3])[:, None] * x
    blocks = {"batch": [1, 2], "age": [3], "purity": [4], "empty": [5]}
    table = benchmark_covariates(Y, X, [0] * 6 + [1], blocks)
    assert len(table["table"]) == 12
    for j, row in enumerate(table["table"][:3]):
        assert row["conservative"].all()
        x, y = row["x"], row["y"]
        k = j + 1
        close(row["a"], k * x / (1 - x))
        h = np.sqrt(k * x / (1 - k * x) * x / (1 - x))
        close(row["b"], np.minimum(1, (np.sqrt(k) + h) ** 2 / (1 - h * h) * y / (1 - y)))
    assert table["table"][5]["saturated"][1]
    assert np.all(table["table"][-1]["status_name"] == "UNAVAILABLE")
    assert table["winner"][1] == "age"
    X[:, -1] += 100 * X[:, 3]
    assert np.all(
        benchmark_covariates(Y, X, [0] * 6 + [1], {"age": 3})["table"][0]["status_name"]
        == "UNBOUNDED"
    )


def dataset(n=80):
    rng = np.random.default_rng(74)
    x = np.c_[np.ones(n), rng.normal(size=n)]
    t = rng.normal(size=n)
    z = rng.normal(size=(n, 2)) + t[:, None] * [0.7, -0.4]
    y = rng.normal(size=(4, n)) + t + z[:, 0] - 2 * z[:, 1]
    return y, t, x, z


@pytest.mark.parametrize("m", [4, 90])
def test_recovered_space_and_precision(m):
    y, t, x, z = dataset()
    rng = np.random.default_rng(m)
    controls = z @ rng.normal(size=(2, m)) + x @ rng.normal(size=(2, m))
    w = rng.uniform(0.1, 3, y.shape)
    res = orthogonal_latent(y, t, x, controls, weights=w, k=2)
    oracle = weighted_geometry(y, np.c_[x, z, t], [0] * 4 + [1], weights=w)
    close(res["theta"], oracle["theta"], atol=1e-11, rtol=0)
    close(res["se"], np.sqrt(oracle["rss"] / oracle["info"] / oracle["df"]))
    assert res["testable"].all() and not res["uncalibrated"].any()
    r = orthogonal_latent(
        y,
        t,
        x,
        controls,
        mode="precision_only",
        weights=w,
        k=2,
        allow_uncalibrated_gene_split=True,
    )
    close(r["theta"], r["unadjusted"], atol=1e-10, rtol=0)
    close(r["overlap"], 1.0)


def test_gene_split_requires_explicit_diagnostic_opt_in():
    y, t, x, _ = dataset()
    targets, proxy = y[::2], y[1, :, None]
    for options in (
        {},
        {"allow_uncalibrated_gene_split": False},
        {"allow_uncalibrated_gene_split": "False"},
    ):
        with pytest.raises(
            ValueError, match="co-expression leakage.*allow_uncalibrated_gene_split=True"
        ):
            orthogonal_latent(targets, t, x, proxy, mode="PRECISION_ONLY", **options)
    replay = orthogonal_latent(
        targets, t, x, proxy, mode="precision_only", allow_uncalibrated_gene_split=True
    )
    assert (replay["status_name"] == "OK").all() and np.isfinite(replay["p"]).all()
    assert replay["uncalibrated"].all() and not replay["testable"].any()
    with pytest.raises(ValueError, match="unsupported"):
        sensitivity_bounds(replay)


def test_native_precision_requires_opt_in(monkeypatch):
    # Simulate an ABI 1 caller sending the bare mode, bypassing the Python guard.
    import quickmaffs.causal_sens as cs

    y, t, x, z = dataset()
    monkeypatch.setattr(cs, "_ALLOW_UNCALIBRATED_GENE_SPLIT", 0)
    with pytest.raises(ValueError, match="UNSUPPORTED"):
        orthogonal_latent(y, t, x, z, mode="precision_only", allow_uncalibrated_gene_split=True)


def test_fail_closed_and_proxy():
    y, t, x, z = dataset()
    for controls, k, code in [
        (None, 1, "NO_ANCHOR"),
        (t[:, None], 1, "UNIDENTIFIED"),
        (np.c_[z[:, 0], z[:, 0]], 2, "NO_ANCHOR"),
        ((t + 0.01 * z[:, 0])[:, None], 1, "WEAK_IDENTIFICATION"),
    ]:
        r = orthogonal_latent(y, t, x, controls, k=k)
        assert np.all(r["status_name"] == code)
        assert not r["testable"].any()
        assert np.isfinite(r["unadjusted"]).all()
        for key in ("theta", "se", "p"):
            assert np.isnan(r[key]).all()
    for args, code in [
        ({}, "UNBOUNDED"),
        ({"noise_op": 20, "signal_cap": 2}, "WEAK_IDENTIFICATION"),
    ]:
        r = orthogonal_latent(y, t, x, z, mode="bounded_proxy", **args)
        assert np.all(r["status_name"] == code)
    r = orthogonal_latent(
        y, t, x, z, mode="bounded_proxy", k=2, noise_op=0.1, signal_cap=2, delta=0.02
    )
    close(r["bias_cap"], 2 * r["eta"] / np.sqrt(r["info"]))
    close(r["lower_overlap"], (np.sqrt(r["overlap"]) - r["eta"]) ** 2)
    assert np.all(r["p"] >= 0.02)


def test_treatment_confined_to_batches_withholds_both_adjusted_fits():
    y, _, _, _ = dataset()
    batch = np.arange(y.shape[1]) % 4
    t = (batch >= 2).astype(float)
    indicators = np.eye(4)[batch, 1:]
    anchored = orthogonal_latent(y, t, z=indicators, k=3)
    measured = orthogonal_latent(y, t, np.c_[np.ones_like(t), indicators], mode="wls")
    for fit, status in [(anchored, "UNIDENTIFIED"), (measured, "ALIAS")]:
        assert (fit["status_name"] == status).all()
        assert not fit["testable"].any()
        assert np.isnan(fit["p"]).all()


def test_dml_donor_score_and_train_only_predictions():
    y, t, x, z = dataset()
    ids = np.arange(len(t)) // 2
    fold = ids % 5
    x[:, 0] += np.sign(t) * np.finfo(float).eps
    r = orthogonal_latent(y, t, x, z, mode="dml", k=2, fold=fold, clusters=ids, ridge=0.5)
    assert not np.any(r["status"])
    target = np.c_[t, y.T]
    residual = np.empty_like(target)
    for f in range(5):
        train = fold != f
        a = np.c_[x[:, 1], z]
        a = (a - a[train].mean(axis=0)) / a[train].std(axis=0)
        a = np.c_[np.ones(len(t)), a]
        coef = np.linalg.solve(
            a[train].T @ a[train] + np.diag([0, 0.5, 0.5, 0.5]), a[train].T @ target[train]
        )
        residual[~train] = target[~train] - a[~train] @ coef
    v, u = residual[:, 0], residual[:, 1:]
    theta = v @ u / (v @ v)
    score = v[:, None] * (u - np.outer(v, theta))
    close(r["theta"], theta, rtol=1e-11)
    close(r["se"], np.linalg.norm(score.reshape(40, 2, -1).sum(axis=1), axis=0) / (v @ v))
    with pytest.raises(ValueError):
        orthogonal_latent(y, t, x, z, mode="dml", fold=np.arange(len(t)) % 2, clusters=ids)
    invalid = orthogonal_latent(y, (fold == 1).astype(float), x, mode="dml", fold=fold)
    assert np.all(invalid["status_name"] == "UNIDENTIFIED")


def test_thread_parity_and_thinning():
    y, t, x, z = dataset()
    for mode in ["wls", "control_ruv", "precision_only", "dml"]:
        one, many = [
            orthogonal_latent(
                y,
                t,
                x,
                z,
                mode=mode,
                ridge=None,
                n_threads=i,
                allow_uncalibrated_gene_split=mode == "precision_only",
            )
            for i in (1, 4)
        ]
        for k in ("theta", "p", "status", "scores", "se"):
            np.testing.assert_array_equal(one[k], many[k])
    rng = np.random.default_rng(9)
    counts = np.vstack((rng.poisson(50, 30000), rng.negative_binomial(5, 5 / 55, 30000)))
    one, many = [thin_counts(counts, [0, 0.2], fraction=0.4, n_threads=i) for i in (1, 4)]
    np.testing.assert_array_equal(one["train"], many["train"])
    np.testing.assert_array_equal(one["train"] + one["test"], counts)
    close(one["phi_test"], [0, 1 / 3])
    close(one["offset_test"], np.log(0.6))
    for a, b in zip(one["train"], one["test"]):
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.03
        close(a.mean(), 20, atol=0.35)


def test_boundary_inputs():
    assert np.all(golden(a=[1, -1, np.nan], frontier=False)["status"] == [8, 1, 1])
    assert sensitivity_bounds(1, 0, 1, 2)["status_name"] == "DEGENERATE"
    assert sensitivity_bounds(1, 1, 1, 1)["status_name"] == "INSUFFICIENT_DF"
    assert golden(q=0)["rv_box"] == 0
    with pytest.raises(ValueError):
        sensitivity_bounds({"moderation_kind": "cr2"})
    with pytest.raises(ValueError):
        thin_counts([[1.5]])


def test_prior_and_contrast_scale_regressions():
    r = sensitivity_bounds(1e-10, 1, 1, 10, df_prior=1, s2_prior=1e-18, b=1, frontier=False)
    close(r["se"], np.sqrt(1e-19), rtol=1e-14)
    x = np.ones((12, 2))
    g = weighted_geometry(np.arange(12.0), x, [49, 49])
    assert g["status"] == 0
    close(g["theta"], 49 * 5.5)
    extreme = sensitivity_bounds(12, 1e-10, 1, 101, gamma_scale=1, frontier=False)
    close(extreme["p"], 3.5529642241554e-33, rtol=1e-7)


def test_discarded_signal_and_held_out_support():
    y, t, x, z = dataset()
    r = orthogonal_latent(y, t, x, z, k=1, mode="bounded_proxy", signal_cap=1, noise_op=0)
    assert (r["status_name"] == "BAD_INPUT").all() and np.isnan(r["p"]).all()
    fold = np.arange(len(t)) % 2
    unsupported = orthogonal_latent(y, t, np.c_[x, fold], mode="dml", fold=fold)
    assert (unsupported["status_name"] == "UNIDENTIFIED").all()
    # Construct an orthogonal training signal, so standardisation selects the duplicated proxy.
    u, v, w = np.linalg.qr(np.random.default_rng(672).normal(size=(40, 3)))[0].T
    controls = np.tile(np.c_[u * 10, v + 0.001 * w, v + 0.001 * w], (2, 1))
    weak = orthogonal_latent(y, np.tile(v, 2), z=controls, mode="dml", fold=np.repeat([0, 1], 40))
    assert (weak["status_name"] == "WEAK_IDENTIFICATION").all()


def test_hypothetical_proxy_curve_and_missing_controls():
    from quickmaffs.causal_sens import proxy_sensitivity_curve

    y, t, x, z = dataset()
    r = proxy_sensitivity_curve(y, t, x, z, k=2, noise_grid=[0, 0.1, 10], signal_grid=[0, 2])
    assert r["sensitivity_only"] and r["p"].shape == (3, 2, len(y))
    assert np.all(r["p"][1, 1] >= r["p"][1, 0])
    assert np.isnan(r["p"][2]).all()
    missing = orthogonal_latent(y, t, x, k=0)
    assert np.all(missing["status_name"] == "NO_ANCHOR")
    assert np.isfinite(missing["unadjusted"]).all()


def test_wide_dml_and_all_scenario_thread_parity():
    y, t, x, z = dataset(24)
    rng = np.random.default_rng(222)
    wide = z @ rng.normal(size=(2, 31))
    fold = np.arange(24) % 4
    r = orthogonal_latent(y, t, x, wide, mode="dml", k=2, fold=fold, ridge=0)
    ref = orthogonal_latent(y, t, x, z, mode="dml", k=2, fold=fold, ridge=0)
    assert r["testable"].all()
    close(r["theta"], ref["theta"], rtol=1e-10)
    one, many = [golden(a=[0, 0.1, 0.2], b=0.2, gamma_scale=0.25, n_threads=j) for j in (1, 4)]
    for key in one:
        np.testing.assert_array_equal(one[key], many[key])


def test_convolved_margin_certificate_and_interior_witness():
    r = golden(a=0.2, b=0.2, gamma_scale=0.552481406646668)
    lo, hi = r["joint_margin_bracket"]
    assert lo <= 2 <= hi and hi - lo <= 1e-8
    s = sensitivity_bounds(3, 1, 1, 5, a=0.7, b=0.95, gamma_scale=0.3)
    assert s["status"] == 0
    lo, hi = s["joint_margin_bracket"]
    assert 0 < s["witness_b"] < 0.95 and hi - lo <= 1e-8
    fixed = sensitivity_bounds(
        lo, 1, 1, 5, a=0.7, b=s["witness_b"], gamma_scale=0.3, frontier=False
    )
    close(fixed["p"], 0.05, rtol=0, atol=1e-9)
    grid = sensitivity_bounds(
        hi, 1, 1, 5, a=0.7, b=np.linspace(0, 0.95, 101), gamma_scale=0.3, frontier=False
    )
    assert np.max(grid["p"]) <= 0.05 + 1e-12
