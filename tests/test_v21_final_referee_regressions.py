"""Release referee cases. Replay the emitted C99 and vanilla Base R verifiers."""
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
import pytest

from quickmaffs import proof_carrier as pc
from quickmaffs.joint_multiomic import e2g_split, run_joint_rna_prot
from quickmaffs.spatial_reml import radial_niche
from quickmaffs.thinning import thinned_bimodality
from test_v21_tB_aghq_multiomic import ROOT, _problem, native_value


def _rscript() -> str:
    cand = os.environ.get("QUICKMAFFS_RSCRIPT") or shutil.which("Rscript")
    if cand is None or (not Path(cand).is_file() and shutil.which(cand) is None):
        pytest.skip("Rscript unavailable")
    return cand


def replay(tmp_path, fit, scope=4, feature=0):
    rscript = _rscript()
    bundle = pc.emit_proof(fit, [feature], directory=tmp_path, scope=scope)
    try:
        timings = pc.verify_proof(tmp_path, bundle["manifest_sha256"], scope=scope, rscript=rscript)
    except subprocess.CalledProcessError as err:
        pytest.fail(f"{err.cmd} failed: {err.stderr}")
    assert set(timings) == {"C", "R"}
    return json.loads((tmp_path / "receipt.json").read_text())["headline_features"][0]


def clustered(y, a, u, **options):
    return pc.run_certified(y, np.c_[1+0*a, a], [0, 1], units=u, family="log",
                            selection="none", assignment="cluster", **options)


def test_arm_must_be_the_tested_binary_assignment():
    i = np.arange(16)
    u, a = i//2, i//8
    y = np.random.default_rng(3).normal(size=(1, 16))
    for dose, contrast in [(u/7, 1), (a, 2), (u % 2, 1)]:
        r = pc.run_certified(y, np.c_[1+0*a, dose, i % 2], [0, contrast, 0],
                             arm=a, units=u, family="log", assignment="cluster", selection="none")
        assert r["reason"] == "INVALID_ARM_CONTRAST"
        assert r["fit"] is r["calibration"] is None


@pytest.mark.parametrize("intercept", [.5, 1.])
@pytest.mark.parametrize("explicit", [False, True])
def test_arm_contrast_rejects_intercept(intercept, explicit, tmp_path):
    u = np.repeat(np.arange(8), 3)
    a = u//4
    y = np.random.default_rng(7).normal(0, .2, (30, 24))
    y[0] += 10  # High expression in both arms, no treatment effect.
    fit = pc.autopilot(y, np.c_[1+0*a, a], [intercept, 1], units=u,
                       arm=a if explicit else None, family="log", tau=.1,
                       assignment="cluster", selection="none",
                       proof_dir=tmp_path, scope=4, features=[0])
    assert not list(tmp_path.iterdir())
    assert not fit["fingerprint"]["supported"] and not fit["confirmatory"]
    assert fit["fit"] is fit["calibration"] is None
    if explicit:
        assert fit["reason"] == "INVALID_ARM_CONTRAST"
    else:
        assert "arm" not in fit["_job"].arrays


def test_arm_requires_constant_in_design():
    i = np.arange(16)
    a = i//8
    fit = pc.run_certified(np.cos(i)[None], np.c_[i % 2, a], [0, 1], units=i//2, arm=a,
                           family="log", assignment="cluster", selection="none")
    assert fit["reason"] == "INVALID_ARM_CONTRAST"
    assert fit["fit"] is None


@pytest.mark.parametrize("forge", ["dose", "intercept"])
def test_resealed_arm_contrast_rejected(tmp_path, forge):
    from test_v21_tA_s4_replay import reseal

    u = np.arange(16)//2
    fit = clustered(np.random.default_rng(3).normal(size=(1, 16)), u//4, u)
    pc.emit_proof(fit, [0], directory=tmp_path, scope=4)
    evidence = np.fromfile(tmp_path / "evidence.qmb", "<f8")
    # Keep the binary arm, assignment stream and unit blocks intact.
    if forge == "dose":
        evidence[16:16+32].reshape(16, 2)[:, 1] = u/7
    else:
        evidence[16+32] = .5
    assert reseal(tmp_path, evidence) == -6
    subprocess.run(["cc", "-std=c99", "verify.c", "-lm", "-o", "verify"],
                   cwd=tmp_path, check=True)
    rscript = _rscript()
    for command in (["./verify"], [rscript, "--vanilla", "verify.R"]):
        run = subprocess.run([*command, "receipt.json", "evidence.qmb"], cwd=tmp_path,
                             capture_output=True, text=True)
        assert run.returncode == 1 and not run.stdout
        if command[0] == rscript:
            assert ("arm" if forge == "dose" else "u1") in run.stderr


def test_signed_contrasts_and_cell_means(tmp_path):
    i = np.arange(16)
    u, a = i//2, i//8
    y = np.random.default_rng(3).normal(size=(1, 16)) + 1.1*a
    x = np.c_[1+0*a, a, i % 2]
    base = None
    transform = np.array([[2, 1, 0], [1, -1, 2], [1, 0, 1]])
    for design, contrast, arm in [(x @ transform, transform[1].tolist(), a),
                                  (np.c_[1+0*a, 2*a-1, i % 2], [0, 2, 0], a),
                                  (x, [0, 1, 0], None), (x, [0, -1, 0], None),
                                  (x, [0, -1, 0], a), (np.c_[a, 1-a, i % 2], [1, -1, 0], None)]:
        r = pc.run_certified(y, design, contrast, arm=arm, units=u, family="log",
                             assignment="cluster", selection="none")
        if arm is None:
            expected = 1-a if contrast == [0, -1, 0] else a
            np.testing.assert_array_equal(r["_job"].arrays["arm"], expected)
        hit = replay(tmp_path, r)
        assert hit["p_randomisation_exact"] == 2/70
        if base is None:
            base = hit
        assert hit["p_parametric"] == pytest.approx(base["p_parametric"])
        assert hit["effect"] == pytest.approx(base["effect"] * (-1 if contrast == [0, -1, 0] else 1))


@pytest.mark.parametrize("topology", ["independent", "repeated"])
def test_shift_invariance(topology, tmp_path):
    u = np.repeat(np.arange(6), 3)
    a = u//3
    # Dyadic responses remain exactly representable at every shift.
    y = np.round(np.random.default_rng(1).normal(size=(1, len(u)))*16)/16
    kw = dict(topology=topology, weight=np.linspace(.8, 1.2, len(u)))
    base = clustered(y, a, u, **kw)
    ref = replay(tmp_path, base)
    for shift in (1e4, 1e7, 2**44):
        shifted = clustered(y+shift, a, u, **kw)
        assert shifted["fit"] == base["fit"]
        assert replay(tmp_path, shifted) == ref


def test_treat_upper_bound(tmp_path):
    u = np.repeat(np.arange(6), 3)
    a = u//3
    # On the unpatched binary64 path the two tails add to 1 + 2**-52.
    y = np.array([[0, 3, -2, 4, -3, 2, 1, -3, 1]*2])
    fit = clustered(y, a, u, tau=.41367000000000004)
    assert fit["fit"][0]["testable"]
    assert replay(tmp_path, fit)["p_parametric"] == 1


def test_zero_counts_excluded_before_moderation(tmp_path):
    a = np.arange(10) % 2
    def fit(y):
        return pc.run_certified(y, np.c_[1+0*a, a], [0, 1], units=np.arange(10),
                                family="counts", exposure=50**a, selection="none", assignment="random")
    empty = np.zeros((1, 10))
    assert not fit(empty)["fit"][0]["testable"]
    panel = np.random.default_rng(123).poisson(10 * 50**a, (10, 10))
    base = fit(panel)
    full = fit(np.vstack([empty, panel]))
    assert not full["fit"][0]["testable"]
    assert not any(row["testable"] for row in pc.influence(full, [0]))
    for left, right in zip(base["fit"], full["fit"][1:]):
        for key in ("prior_df", "prior_variance", "p_parametric"):
            assert left[key] == right[key]
    replay(tmp_path, full, feature=1)


def test_cancelling_cluster_scores(tmp_path):
    y = np.random.default_rng(1).integers(-50, 51, (19, 6, 6))[-1]
    y[:, -1] = -y[:, :5].sum(1)
    u = np.arange(36)//6
    assert not clustered(y.reshape(1, -1), u//3, u)["fit"][0]["testable"]
    fit = clustered(np.vstack([y.ravel(), u]), u//3, u)
    assert not fit["fit"][0]["testable"]
    replay(tmp_path, fit, feature=1)


def test_million_count_score_tolerance(tmp_path):
    a = np.arange(8) % 2
    y = np.random.default_rng(0).poisson(10**6, (1, 8))
    fit = pc.run_certified(y, np.c_[1+0*a, a], [0, 1], units=np.arange(8),
                           family="counts", selection="none", exposure=np.ones(8), assignment="random")
    for scope in (3, 4):
        hit = replay(tmp_path, fit, scope)
        assert hit["p_parametric"] == fit["fit"][0]["p_parametric"]
        if scope == 4:
            assert hit["ties"] == 2


@pytest.mark.parametrize("distribution", ["poisson", "nb"])
def test_million_count_moderation(distribution, tmp_path):
    rng = np.random.default_rng(1)
    a = np.arange(8) % 2
    y = (rng.poisson(10**6, (12, 8)) if distribution == "poisson" else
         rng.negative_binomial(10, 10/(10**6+10), (12, 8)))
    fit = pc.run_certified(y, np.c_[1+0*a, a], [0, 1], units=np.arange(8),
                           family="counts", selection="none", exposure=np.ones(8), assignment="random")
    assert replay(tmp_path, fit)["prior_df"] > 0


def test_shuffled_singletons(tmp_path):
    a, u = np.arange(10) % 2, np.arange(10)
    u[1:3] = [2, 1]
    fit = clustered(np.random.default_rng(1).normal(size=(1, 10)), a, u, strata=np.arange(10)//2)
    assert fit["calibration"]["assignments"] == 32
    replay(tmp_path, fit)


def test_three_cluster_s3(tmp_path):
    a, u = np.arange(12) % 2, np.arange(12)//4
    fit = pc.run_certified(np.random.default_rng(2).normal(size=(1, 12)),
                           np.c_[1+0*a, a], [0, 1], units=u, family="log", selection="none")
    assert fit["fit"][0]["warning"] == "LOW_CR2_DF"
    assert replay(tmp_path, fit, 3)["df"] == 2


def split_panel():
    i = np.arange(24)
    d, lineage = i//6, i % 6
    rng = np.random.default_rng(1)
    x = rng.normal(size=24)+lineage
    y = rng.normal(size=(1, 24))+rng.normal(size=6)[lineage]+5*lineage
    return y, x, d, lineage


def test_split_df_boundary():
    y, x, d, lineage = split_panel()
    for step in (1, -1):
        z = e2g_split(y[:, ::step], x[::step], d[::step], lineage[::step], eb=False)
        assert z["df_between_raw"][0] == z["df_between_cap"][0] == 4
        assert z["p_between"][0] == pytest.approx(.00009439, abs=1e-8)


def test_live_r_split(tmp_path):
    rscript = _rscript()
    probe = subprocess.run(
        [rscript, "--vanilla", "-e", "quit(status = !requireNamespace('quickmaffs', quietly = TRUE))"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("Native R quickmaffs package not installed")
    y, x, d, lineage = split_panel()
    np.savetxt(tmp_path / "panel", np.c_[y.T, x, d, lineage])
    subprocess.run([rscript, "--vanilla", "-e", """
        library(quickmaffs)
        z <- read.table("panel")
        run <- function(mode) quickmaffs_glmm_crossed_eb(
            t(as.matrix(z[1])), matrix(1, nrow(z), 1), donor=z$V3, second_factor=z$V4,
            predictor=z$V2, topology="crossed", kr=TRUE, cap=TRUE, eb=FALSE, mode=mode)
        fit <- run("e2g_split")
        stopifnot(identical(fit, run("split")), ncol(fit)==40L, fit$testable)
        write.table(fit, "fit", row.names=FALSE, quote=FALSE)
    """], cwd=tmp_path, check=True)
    ref = e2g_split(y, x, d, lineage, eb=False)
    keys, values = (tmp_path / "fit").read_text().splitlines()
    assert keys.split() == list(ref)
    for key, value in zip(keys.split(), values.split(), strict=True):
        if key != "testable":
            actual = np.nan if value == "NA" else float(value)
            np.testing.assert_allclose(actual, ref[key][0], rtol=1e-12, atol=1e-12, err_msg=key)


def test_empty_retained_plex_symmetry():
    rng = np.random.default_rng(0)
    i = np.arange(48)
    plex, a = i//4, (i//4) % 2
    r = rng.normal(size=48)
    y = rng.normal(size=48)*.5+rng.normal(size=12)[plex]+2*a
    y[plex < 8] = np.nan
    def run(slope):
        loss = np.zeros((2, 12))
        loss[1, :8] = slope
        return run_joint_rna_prot(r[None], y[None], np.c_[1+0*a, a], [0, 1], donor=i,
                                  plex=plex, sample_ids=[i, i], condition=[a, a], tissue=[a, a],
                                  state=2*(plex < 8), plex_loss=loss)
    base, steep = run(0), run(50)
    assert base["testable"][0] and steep["testable"][0]
    for key in ("var_P", "estimate", "p"):
        np.testing.assert_array_equal(base[key], steep[key])


def test_steep_pure_dpc_timing():
    rng = np.random.default_rng(3)
    i = np.arange(60)
    a = i % 2
    r = rng.normal(size=60)-.15*a
    y = rng.normal(size=60)+.5*a
    y[rng.random(60) > 1/(1+np.exp(-20*y))] = np.nan
    start = perf_counter()
    result = run_joint_rna_prot(r[None], y[None], np.c_[1+0*a, a], [0, 1], donor=i,
                                tissue=(a, a), condition=(a, a), sample_ids=(i, i),
                                missing="dpc", dpc=[[0], [20], [1.]])
    elapsed = perf_counter()-start
    assert result["testable"][0] and result["p"][0] == pytest.approx(.10591107, abs=1e-4)
    assert elapsed < 2.0


def test_one_missing_reporter_against_gaussian_conditioning(native_value):
    # The independent 64-node reference integrates the full donor model.
    for rho in (.3, .55, .8):
        inputs, reference = _problem(2, 1, rho, "nested")
        for beta in (.25, -.5, 1.):
            assert abs(native_value(*inputs(21, beta))-reference(beta)) < 1e-10


@pytest.mark.parametrize("singleton", [False, True])
def test_nested_steep_dpc_timing(singleton):
    # Exercise the same non-detection with and without a measured sibling.
    rng = np.random.default_rng(0)
    i = np.arange(48)
    a, plex, donor = i % 2, i//6, i//2
    if singleton:
        donor[0] = 24
    n = donor.max()+1
    r = rng.normal(size=48) + rng.normal(size=n)[donor]
    y = (.4*r + rng.normal(size=48)*.45 + rng.normal(size=8)[plex]*.4
         + rng.normal(size=n)[donor]*.45)
    y[0] = np.nan
    start = perf_counter()
    result = run_joint_rna_prot(r[None], y[None], np.c_[1+0*a, a], [0, 1], donor=donor,
                                plex=plex, tissue=[a, a], condition=[a, a], sample_ids=[i, i],
                                missing="dpc", dpc=[[0], [20], [1.]])
    elapsed = perf_counter()-start
    assert result["testable"][0] and result["integration_flags"][0] == 16
    assert result["p"][0] == pytest.approx(.02572647 if singleton else .43392185, abs=2e-5)
    assert elapsed < 2.0


def test_nested_dpc_high_missingness():
    # Carbon's four-gene fixture. Draw the three masks from the same RNG stream.
    rng = np.random.default_rng(2026)
    i = np.arange(48)
    donor = i//3
    plex, arm = donor % 4, (donor >= 8).astype(float)
    rna = rng.normal(0, .8, (4, 48)) + rng.normal(0, .5, (4, 16))[:, donor]
    y = (.6*rna + rng.normal(0, .4, (4, 16))[:, donor] + rng.normal(0, .4, (4, 48))
         + rng.normal(0, .3, (4, 4))[:, plex])
    y[0, arm == 1] -= 1.2
    ids = np.array([f"S{j:02d}" for j in i])
    tissue = np.full(48, "tumor")
    cond = np.where(arm == 1, "trt", "ctl")
    options = dict(X=np.c_[np.ones(48), arm], contrast=[0., 1.], donor=(donor, donor),
                   plex=plex, sample_ids=(ids, ids), tissue=(tissue, tissue),
                   condition=(cond, cond), kappa=.8, missing="dpc", threads=4)
    steep_seconds = 0.
    for slope, missing in [(1., 117), (3., 120), (8., 118)]:
        a = -slope*np.quantile(y, .60)
        mask = rng.random(y.shape) > 1/(1+np.exp(-(a+slope*y)))
        assert mask.sum() == missing
        protein = np.where(mask, np.nan, y)
        curve = np.broadcast_to([[a], [slope], [1.]], (3, 48))
        start = perf_counter()
        fit = run_joint_rna_prot(rna, protein, dpc=curve, **options)
        if slope >= 3:
            steep_seconds += perf_counter() - start
        np.testing.assert_array_equal(fit["status"], np.zeros(4))
        assert np.all(np.isfinite(fit["se"]) & (fit["se"] > 0))
        assert fit["estimate"][0] == pytest.approx(-1.2, abs=.3)
        np.testing.assert_array_equal(fit["df"], (~mask).reshape(4, 16, 3).any(2).sum(1)-2)
    assert steep_seconds < 15

    # The last mask leaves five measured donors in row zero (three df).
    # Structural absences provide no detection likelihood for the other donors.
    assert fit["df"][0] == 3
    structural = run_joint_rna_prot(rna[:1], protein[:1], state=2*mask[:1],
                                    dpc=curve, **options)
    assert structural["status"][0] == 5 and not structural["testable"][0]


@pytest.fixture(scope="module")
def nondetect(tmp_path_factory):
    # Test the static kernel and its per-fit interpolation without exporting an ABI.
    path = tmp_path_factory.mktemp("dpc")/"dpc.so"
    source = r"""
    #include "quickmaffs_joint_multiomic.c"
    double value(double mu, double sd, double pi, double slope, int cached, double *gh) {
      static LossCache cache = {.s=-1};
      double dpc[] = {0, slope, pi};
      qm_pair q = {.h={.n=1}, .missing=2, .dpc=dpc};
      if (cached)
        return nondetect_impl(&q, 0, mu, sd, &cache, gh, gh+1);
      return nondetect(&q, 0, mu, sd, gh, gh+1);
    }
    """
    subprocess.run(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared",
                    "-fPIC", "-I", ROOT/"native", "-x", "c", "-", "-lm", "-o", path],
                   input=source, check=True, text=True)
    fn = ct.CDLL(str(path)).value
    fn.argtypes = [ct.c_double]*4 + [ct.c_int, ct.c_void_p]
    fn.restype = ct.c_double
    return fn


@pytest.mark.parametrize("pi", [.85, 1.])
def test_nondetect_likelihood_and_derivatives(nondetect, pi):
    # Independent 64-point Legendre integration over unit Gaussian intervals.
    # The logistic tilt can move the mode as far left as -s.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    for s in (.1, .54, .55, .769, .77, 1.1, 1.5, 1.99, 2., 2.49, 2.5, 3., 4., 8.,
              10., 15., 20., 25., 30.):
        left = np.arange(-np.ceil(s)-12, 12)
        z = (left[:, None] + (1+nodes)/2).ravel()
        lw = np.tile(np.log(weights/(2*np.sqrt(2*np.pi))), len(left)) - z*z/2
        u = np.unique(np.clip(np.r_[-20, -12, -3, 0, .3, 1, 5, 35, 45, 80, 150, 200,
                                   440, 500, s*s/2, s*s, s*s+12, s*s+39], -20, 500))
        terms = lw - np.logaddexp(0, u[:, None]+s*z)
        peak = terms.max(1)
        log_j = peak + np.log(np.exp(terms-peak[:, None]).sum(1))
        expected = -log_j if pi == 1 else -np.logaddexp(np.log1p(-pi), np.log(pi)+log_j)

        def evaluate(points, cached, slope=1.):
            out = np.empty((len(points), 3))
            for row, v in zip(out, points):
                row[0] = nondetect(v/slope, s/slope, pi, slope, cached, row[1:].ctypes.data)
            return out

        for cached in (False, True):
            result = evaluate(u, cached)
            assert np.isfinite(result).all()
            np.testing.assert_allclose(result[:, 0], expected, rtol=0, atol=1e-10)
            # Fourth-order central differences of loss and gradient w.r.t. mu.
            step = .005
            left2, left1, right1, right2 = (evaluate(u+j*step, cached) for j in (-2, -1, 1, 2))
            fd = ((left2-right2) + 8*(right1-left1))/(12*step)
            np.testing.assert_allclose(result[:, 1:], fd[:, :2], rtol=0, atol=1e-8)
            scaled = evaluate(u, cached, slope=8.)
            np.testing.assert_allclose(scaled, result*[1, 8, 64], rtol=0, atol=1e-12)


def test_identical_donor_scores():
    d = np.repeat(np.arange(5010), 24)
    r = thinned_bimodality(np.full((len(d), 1), 2), d >= 10, np.ones(len(d)),
                           donor=d, draws=5, n_threads=4)
    assert r["effect"][0] == r["statistic"][0] == 0
    assert r["p_welch"][0] == r["q_welch_bh"][0] == r["p_perm"][0] == 1


@pytest.mark.parametrize("ids", [[2**63-1, 2**63], [1, "1"], [1, 1.]])
def test_distinct_spatial_frames(ids):
    distance, niche = radial_niche([[0, 0], [20, 0]], [1, 0], ids)
    np.testing.assert_array_equal(distance, [0, np.inf])
    np.testing.assert_array_equal(niche, [-1, -1])


@pytest.mark.parametrize("origin", [0, 174, 2**44])
def test_physical_distance_boundaries(origin):
    xy = [[origin+dx, 0] for dx in (0, 150, 600, 2500)]
    distance, niche = radial_niche(xy, [1, 0, 0, 0], [0]*4, um_per_unit=.1)
    np.testing.assert_array_equal(distance, [0, 15, 60, 250])
    np.testing.assert_array_equal(niche, [-1, 1, 0, 0])
