"""Track 22A. Inference on a row must be independent of its neighbours."""
import inspect
import shutil

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs import huber_nb as nb


FIELDS = ("lfc_log2", "se_comp_log2", "se_total_log2", "df_eff", "t_stat",
          "p_comp", "p_scale", "q_comp", "q_scale", "testable")


def _panel(case):
    rng = np.random.default_rng(1201)
    options = {}
    tiers = None
    if case == "21D":
        # Original Track 21D TREAT reproducer (also exercise the zero-EB guard).
        mu = np.full((80, 16), 120.)
        mu[:15, 8:] *= 2.**.20
        mu[15:30, 8:] *= 2.**1.50
        y = rng.negative_binomial(12.5, 12.5 / (12.5 + mu)).astype(float)
        x = np.c_[np.ones(16), np.repeat([0., 1.], 8), rng.normal(size=16)]
        options.update(c_huber=np.inf, eb_small_n_threshold=0., lfc_threshold=.5,
                       gamma_scale=.15, check_latent_clusters=False)
        return y, x, np.eye(3)[1:], options, 2
    if case == "mixed_arms":
        x = np.eye(4).repeat([20, 20, 3, 3], axis=0)
        c = np.array([[-1., 1., 0., 0.], [0., 0., -1., 1.], [0., -1., 1., 0.]])
        tiers = 2
    elif case == "balanced":
        x = np.eye(3).repeat(4, axis=0)
        c = np.array([[-1., 1., 0.], [-1., 0., 1.], [0., -1., 1.]])
        tiers = 1
    elif case == "clusters":
        cl = np.repeat(np.arange(10), [2, 4] * 5)
        x = np.c_[np.ones(cl.size), cl >= 5, np.arange(cl.size) % 2]
        options.update(clusters=cl, groups="pooled")
        c = np.eye(3)[1:]
        tiers = 2
    else:
        a = np.repeat([0., 1.], 12)
        b = np.tile(np.repeat([0., 1.], 6), 2) if case == "orthogonal" else rng.normal(size=24)
        x = np.c_[np.ones(24), a, b]
        c = np.array([[0., 1., 0.], [0., 0., 1.], [0., 1., -1.]])
        if case == "hodge":
            options["norm_method"] = "hodge"
    y = rng.negative_binomial(10, .1, size=(45, len(x))).astype(float)
    y[0] = 0.
    y[1, :4] = 0.
    y[2, 0] *= 12
    return y, x, c, options, tiers


@pytest.mark.parametrize("backend", ["native", "python"])
@pytest.mark.parametrize("case", ["balanced", "mixed_arms", "21D", "continuous", "orthogonal",
                                  "clusters", "hodge"])
def test_set_operations(case, backend):
    y, x, c, kw, expected = _panel(case)
    kw.update(backend=backend)
    singles = [qm.run_de(y, x, row, **kw) for row in c]
    idx = list(range(len(c)))
    for order in [idx, idx[::-1], [0, 0, *idx[1:]], idx[:-1], [0]]:
        res = qm.run_de(y, x, contrasts=c[order], **kw)
        if expected and len(set(order)) == len(c):
            assert res["fit"]["tier_count"] == expected
        for j, r in enumerate(order):
            sub = res["contrasts"][res["contrast_names"][j]]
            assert np.any(sub["testable"])
            for key in FIELDS:
                assert np.array_equal(sub[key], singles[r][key], equal_nan=True), (case, order, r, key)
                assert np.array_equal(res[key][:, j], sub[key], equal_nan=True)
            for key in ("beta", "sample_weights", "phi_group"):
                assert np.array_equal(sub["fit"][key], singles[r]["fit"][key], equal_nan=True)
            for key in ("eb_mode", "c_huber", "use_sample_weights"):
                assert sub["_receipt_meta"][key] == singles[r]["_receipt_meta"][key]


def test_dyadic_cutoffs_auto_and_neutral_rows(monkeypatch):
    y, x, c, _, _ = _panel("mixed_arms")
    assert inspect.signature(nb.fit_huber_nb_glm).parameters["eb_mode"].default == "upward_safe"
    calls = []
    original = nb.fit_huber_nb_glm

    def track(*args, **kw):
        calls.append(args[3])
        return original(*args, **kw)

    monkeypatch.setattr(nb, "fit_huber_nb_glm", track)
    out = qm.run_de(y, x, contrasts={"a": c[0], "b": c[1], "copy": c[0], "zero": c[0]*0})
    assert len(calls) == 2
    assert np.array_equal(calls[0], calls[1])
    assert np.array_equal(out["fit"]["contrast_tier_ids"], [0, 1, 0, -1])
    for key, size in (("a", 20), ("b", 3)):
        meta = out["contrasts"][key]["_receipt_meta"]
        assert meta["eb_mode"] == "robust_two_sided"
        assert meta["c_huber"] == 1.8 / (1 - np.ldexp(np.rint(np.ldexp(1/size, 30)), -30))
        assert meta["use_sample_weights"] is (size == 20)
    calls.clear()
    z = qm.run_de(y, x, c[0]*0)
    assert not calls and not z["testable"].any() and z["fit"]["tier_count"] == 0
    for cl, mode in [(np.arange(len(x)), "robust_two_sided"), (np.arange(len(x))//2, "upward_safe")]:
        a = qm.run_de(y, x, c[0], clusters=cl)
        assert a["_receipt_meta"]["eb_mode"] == mode
        b = qm.run_de(y, x, c[0], clusters=cl, eb_mode=mode)
        assert np.array_equal(a["p_comp"], b["p_comp"], equal_nan=True)


def test_mask_specific_log_cache(monkeypatch):
    y, x, c, _, _ = _panel("balanced")
    seen = []
    original = nb._compute_full_design_log_var_ratio

    def track(*args):
        seen.append(args[-1].tobytes())
        return original(*args)

    monkeypatch.setattr(nb, "_compute_full_design_log_var_ratio", track)
    y[1] = 80.
    out = qm.run_de(y, x, c)
    assert out["fit"]["tier_count"] == 1
    assert len(seen) == 1
    # A different replication mask must fit its own log-residual prior.
    cache = {}
    mask = np.ones(len(y), bool)
    for j in (1, 2, 2):
        nb._robust_two_sided_eb_posterior(
            np.ones(len(y)), np.ones(len(y)), np.full(len(y), 5.), mask & (np.arange(len(y)) != j),
            y.mean(1), Y=y, X=x, off=np.zeros_like(y), log_cache=cache,
        )
    assert len(cache) == 2 and len(seen) == 3 and seen[-1] != seen[-2]


@pytest.mark.skipif(not shutil.which("Rscript"), reason="requires vanilla R")
@pytest.mark.parametrize("backend", ["native", "python"])
def test_default_receipt_replays_both_priors(backend):
    y, x, c, _, _ = _panel("balanced")
    y[2, 0] = 450.
    out = qm.run_de(y, x, contrasts={"first": c[0], "other": c[1]}, backend=backend)
    assert out["contrasts"]["first"]["fit"]["se_model_log2"][1] < 1e6
    rec = qm.generate_bulk_feature_receipt(out, feature=3, counts=y, contrast_name="first")
    assert rec.eb_mode == "robust_two_sided"
    assert "residual <- robust_prior" in rec.replay_r
    report = qm.verify_receipt_replay(rec, verify_r=True)
    assert report["verified"] and report["r_verified"], report
    values = dict(pair.split("=") for pair in report["r_stdout"].split() if "=" in pair)
    assert float(values["df_prior"]) == pytest.approx(rec.df_prior, rel=1e-6, abs=1e-7)
    assert float(values["se_comp"]) == pytest.approx(out["se_comp_log2"][3, 0], rel=1e-6)


def test_large_nonestimable_contrast_needs_no_fit():
    x = np.eye(2).repeat(4, axis=0)
    x = np.c_[x, x[:, 1]]
    y = np.full((12, 8), 80.)
    res = qm.run_de(y, x, [0., 1e200, 0.])
    assert res["fit"]["tier_count"] == 0
    assert not np.any(res["testable"])


@pytest.mark.parametrize("backend", ["native", "python"])
def test_mixed_copy_layouts_reuse_tier_fit(backend, monkeypatch):
    y = np.random.default_rng(0).poisson(20, (40, 10)).astype(float).repeat(2, axis=1)
    y[0, :2] = [23, 20]
    y[2, 10:] = 0.
    x = np.eye(2).repeat(10, axis=0)
    c = np.array([-1., 1.])
    kw = dict(clusters=np.arange(20)//2, groups="pooled", use_sample_weights=False,
              c_huber=np.inf, size_factors=np.ones(20), backend=backend)
    original = nb._fit_python_nb
    calls = []

    def track(*args, **kwargs):
        if not kwargs.get("reduced"):
            calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(nb, "_fit_python_nb", track)
    solo = qm.run_de(y, x, c, **kw)
    assert len(calls) <= 1
    calls.clear()
    joint = qm.run_de(y, x, contrasts=[-c, c], **kw)
    assert len(calls) <= 1 and joint["fit"]["tier_count"] == 1
    assert solo["testable"][2]
    for key in FIELDS:
        assert np.array_equal(joint[key][:, 1], solo[key], equal_nan=True)
