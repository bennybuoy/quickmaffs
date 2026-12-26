"""Wave 4 Carbon and Mistral reproducers. Synthetic data, NumPy and Base R."""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from quickmaffs import _native_glmm_eb as glmm
from quickmaffs import _native_robust_eb as robust
from quickmaffs import huber_nb, joint_multiomic as joint
from quickmaffs import proof_carrier, spatial_reml as spatial, thinning

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = (30., 1e4, 1e8, 2.**44)
EB = dict(eb_moderate=True, eb_trend=True, eb_robust=True, d0_cap=50.)


def design(arm):
    return np.c_[np.ones(len(arm)), arm]


@pytest.mark.parametrize("df", [4, 8])
def test_composition_hotelling_null(df):
    # Each cohort draws new donors, fractions and abundances under the same
    # distribution in both arms. One two-component test per cohort.
    rng = np.random.default_rng(2024 + df)
    ids = np.arange(df + 2)
    p, wald = np.empty((2, 2000))
    for k in range(len(p)):
        z, u = rng.standard_normal((2, len(ids)))
        frac = .5 + .05*z
        y = u[:, None] + [5., 15.]
        fit = joint.run_composition_decompose(
            y[None], np.c_[frac, 1-frac], ids % 2, ids, mode="pseudobulk", threads=1)
        assert fit["testable"][0] and fit["df"][0] == df
        p[k], wald[k] = fit["p_joint"][0], fit["wald_joint"][0]
    print(f"df={df} joint rejections {sum(p < .05)}/2000, "
          f"chi-square {sum(np.exp(-wald/2) < .05)}/2000")
    np.testing.assert_allclose(p, (df/(df+wald))**((df-1)/2), atol=1e-14, rtol=1e-13)
    assert abs(np.mean(p < .05) - .05) < .017  # about 3.5 binomial SEs


def panel():
    # Dyadic data isolate solver cancellation from rounding the inputs at 2^44.
    rng = np.random.default_rng(404)
    i = np.arange(48)
    donor, plex = i//4, i % 4
    arm = (donor + plex) % 2
    r = rng.normal(size=(32, len(i))) + .5*arm
    y = .3*r + rng.normal(size=r.shape) + .75*arm
    y += rng.normal(size=(32, 12))[:, donor] + rng.normal(size=(32, 4))[:, plex]
    return np.rint(r*64)/64, np.rint(y*64)/64, arm, donor, plex


@pytest.mark.parametrize("missing", ["complete", "limit", "dpc", "crossed"])
def test_joint_shifts(missing):
    r, y, arm, donor, plex = panel()
    ids = np.arange(len(arm))
    if missing in ("limit", "dpc"):
        y[y <= 0] = np.nan

    def fit(shift):
        opts = {}
        if missing == "limit":
            opts.update(missing=missing, limit=shift)
        if missing == "dpc":
            opts.update(missing=missing, dpc=[[.25 - shift], [1.], [.875]])
        if missing == "crossed":
            opts.update(plex=plex)
        return joint.run_joint_rna_prot(
            r+shift, y+shift, design(arm), [0, 1], donor=donor if missing == "crossed" else ids,
            sample_ids=(ids, ids), condition=(arm, arm), tissue=(arm*0, arm*0), **opts)

    base = fit(0.)
    counts = [int(sum(base["testable"]))]
    for shift in SHIFTS:
        out = fit(shift)
        counts.append(int(sum(out["testable"])))
        np.testing.assert_array_equal(out["status"], base["status"])
        for name in ("estimate", "beta_R", "beta_P", "var_R", "var_P", "cov_RP", "se", "p"):
            np.testing.assert_array_equal(out[name], base[name])
    print(missing, "testable", counts)
    assert counts == [32]*5


def test_crossed_joint_unrounded_protein():
    r, y, arm, donor, plex = panel()
    y += np.random.default_rng(44).normal(size=y.shape)/128
    ids = np.arange(len(arm))

    def fit(shift):
        return joint.run_joint_rna_prot(
            r+shift, y+shift, design(arm), [0, 1], donor=donor, plex=plex,
            sample_ids=(ids, ids), condition=(arm, arm), tissue=(arm*0, arm*0))

    base = fit(0.)
    assert base["testable"].all()
    for shift in SHIFTS:
        out = fit(shift)
        assert out["testable"].all()
        # At 2^44 binary64 spacing is 1/256, so the input itself changes.
        np.testing.assert_allclose(out["p"], base["p"], atol=max(2e-5, np.spacing(shift)), rtol=0)


def test_glmm_shifts():
    predictor, y, arm, donor, plex = panel()
    X = design(arm)
    g = len(np.unique(donor))

    def fit(shift):
        response = y + shift
        rc, pair = glmm.pair_batch(response, predictor, None, donor, g, **EB)
        assert rc == 0
        response[0, :3] = np.nan
        stage = glmm.reml_batch(response, X, [0, 1], donor, g)
        reml = glmm.fit_batch(stage, len(y), 2, g, np.full(len(y), stage["scale"]), **EB)
        crossed = joint.run_glmm_crossed_eb(response, X, [0, 1], donor, plex)
        assert crossed["testable"].all()
        assert not pair["status"].any() and not reml["status"].any()
        return (stage["msw"], stage["msb"], pair["p_bh"], reml["p_bh"],
                crossed["estimate"], crossed["se"], crossed["p"])

    base = fit(0.)
    for shift in SHIFTS:
        np.testing.assert_array_equal(fit(shift), base)
    # A level contrast must retain its location after centring.
    cells = np.c_[1-arm, arm]
    def level(v):
        return joint.run_glmm_crossed_eb(v, cells, [1, 0], donor, plex)

    np.testing.assert_allclose(level(y+30)["estimate"], level(y)["estimate"]+30, atol=1e-12, rtol=0)
    centred = glmm.reml_batch(y, cells, [1, 0], donor, g)
    shifted = glmm.reml_batch(y+2**44, cells, [1, 0], donor, g)
    np.testing.assert_array_equal(shifted["msb"], centred["msb"])
    np.testing.assert_array_equal(shifted["Y_bar"], centred["Y_bar"]+2**44)


@pytest.mark.parametrize("shift", [0, 2**44])
def test_cell_means_and_s4(shift, tmp_path):
    ids = np.arange(8)
    arm = ids % 2
    X, cells = design(arm), np.c_[1-arm, arm]
    y = np.rint(np.random.default_rng(404).normal(size=(16, 8))*16)/16
    z = ids//2
    for row in y:
        ref = thinning.gaussian_test(row, thinning.freeze(z, x0=X))
        out = thinning.gaussian_test(row+shift, thinning.freeze(z, x0=cells))
        assert ref["testable"] and out["testable"]
        for key in ("f_stat", "p_value"):
            assert out[key] == pytest.approx(ref[key], abs=1e-12, rel=1e-12)
    ref = spatial.donor_model(y, X, [0, 1])
    out = spatial.donor_model(y+shift, cells, [-1, 1])
    assert out["testable"].all()
    for key in ("effect", "se", "p_model"):
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-12, atol=1e-12)
    level = spatial.donor_model(y+shift, cells, [1, 0])
    np.testing.assert_array_equal(level["effect"], y[:, arm == 0].mean(1) + shift)
    opts = dict(units=ids, family="log", selection="none", assignment="random")
    ref = proof_carrier.run_certified(y, X, [0, 1], **opts)
    out = proof_carrier.run_certified(y+shift, cells, [-1, 1], **opts)
    transform = np.array([[2., -3.], [1., 4.]])
    rotated = proof_carrier.run_certified(y+shift, X @ transform, transform[1], **opts)
    assert rotated["calibration"]["assignments"] == 70
    mismatched = proof_carrier.run_certified(y+shift, cells, [-1, 1], arm=ids//4, **opts)
    assert mismatched["calibration"]["assignments"] == 0
    assert out["calibration"]["assignments"] == 70
    for key in ("fpr", "fwer", "parametric_fpr", "mask_frequency", "assignment_sha256"):
        assert out["calibration"][key] == ref["calibration"][key]
    for a, b in zip(out["fit"], ref["fit"]):
        assert a["testable"] and b["testable"]
        for key in ("effect", "se", "p_parametric"):
            assert a[key] == pytest.approx(b[key], abs=1e-12, rel=1e-12)
    proof = proof_carrier.emit_proof(out, [0, 1], directory=tmp_path, scope=4)
    rscript = os.environ.get("QUICKMAFFS_RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript unavailable for proof replay")
    assert set(proof_carrier.verify_proof(tmp_path, proof["manifest_sha256"], scope=4, rscript=rscript)) == {"C", "R"}


@pytest.mark.parametrize("bridge", ["excluded", "small_tile", "inactive", "active"])
def test_slide_components(bridge):
    # Each active donor has three valid fields on its own slide.
    i = np.arange(36)
    donors, slides, fields, niches = i//18, i//18, i//6, i % 2
    if bridge in ("inactive", "active"):
        extra = np.arange(12 if bridge == "inactive" else 18)
        d, s, z = extra*0+2, (extra//6) % 2, extra % 2
    else:
        d, s, z = [0], [1], [-1 if bridge == "excluded" else 1]
        extra = np.arange(1)
    n = len(i) + len(extra)
    plan = spatial.spatial_plan(np.zeros((n, 2)), np.r_[donors, d],
                                np.r_[fields, 6 + extra//6], np.r_[niches, z],
                                np.ones(n), slide_ids=np.r_[slides, s], min_fovs=3)
    active = bridge == "active"
    assert plan.support["n_components"] == (1 if active else 2)
    if not active:
        assert not plan.weight[len(i):].any()
    effects = np.arange(1, 1 + 5*len(plan.fovs)).reshape(5, -1)
    out = spatial.spatial_infer(effects, plan, inference="component")
    assert sum(out["testable"]) == (0 if active else 5)


def test_nonestimable_contrast():
    arm = np.arange(16) % 2
    duplicate = np.c_[design(arm), arm]
    assert robust.contrast_arm_leverage_native(duplicate, [[0, 1, -1]]) == pytest.approx(.125)
    assert huber_nb._contrast_effective_arm_leverage_py(duplicate, [0, 1, -1]) == pytest.approx(.125)
    X = np.c_[design(arm), arm, np.arange(16) == 0]
    fallback = huber_nb._max_design_leverage(X)
    for c in ([0, 1, -1, 0], [0, 1, 0, 0], [0, 1, 1+1e-8, 0]):
        assert robust.contrast_arm_leverage_native(X, [c]) == pytest.approx(fallback)
        assert huber_nb._contrast_effective_arm_leverage_py(X, c) == pytest.approx(fallback)
    # A true estimable contrast still uses the smaller effective arm.
    c = [0, 1, 1, 0]
    assert robust.contrast_arm_leverage_native(X, [c]) == pytest.approx(1/7)
    assert huber_nb._contrast_effective_arm_leverage_py(X, c) == pytest.approx(1/7)


def test_treat_preserves_omp_defaults():
    lib = robust._load()
    if not hasattr(lib, "omp_get_max_threads"):
        pytest.skip("Serial build")
    before = lib.omp_get_max_threads(), lib.omp_get_dynamic()
    x = np.ones(2048)
    for threads in (2 if before[0] != 2 else 3, 0, -1):
        p = robust.mccarthy_smyth_treat_p_native(x, x, x*10, .5, n_threads=threads)
        assert np.isfinite(p).all()
        assert (lib.omp_get_max_threads(), lib.omp_get_dynamic()) == before


def test_r_radix_and_mnar():
    # The same script exports the limit and DPC fields to verify_v20_r.py.
    rscript = os.environ.get("QUICKMAFFS_RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript unavailable")
    probe = subprocess.run(
        [rscript, "--vanilla", "-e", "quit(status = !requireNamespace('quickmaffs', quietly = TRUE))"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip("Native R quickmaffs package not installed")
    subprocess.run([rscript, "--vanilla", str(ROOT / "r/tests/test_v20_native.R")],
                   check=True)


@pytest.mark.parametrize("bad", [-1, 4, 2**32, .25, np.nan])
def test_cluster_indices(bad):
    i = np.arange(16)
    y = np.ones((2, len(i)))
    cl = np.r_[bad, i[1:]//4]
    with pytest.raises(ValueError, match="cl_inv"):
        glmm.reml_batch(y, design(i), [0, 1], cl, 4)
    with pytest.raises(ValueError, match="cl_inv"):
        glmm.pair_batch(y, y, None, cl, 4, **EB)
    if bad in (-1, 4):
        # Call both ABIs directly. These probes should reject the cluster
        # before the nonfinite design and pair residual-floor checks.
        lib = glmm._load()
        codes = cl.astype(np.int32).ctypes.data_as(ct.POINTER(ct.c_int))
        x = glmm._ptr(np.full(16, np.nan))
        assert lib.qm_glmm_eb_reml_batch_c(
            2, 16, 1, 4, x, x, x, codes, *([None]*16)) == -7
        assert lib.qm_glmm_pair_eb_batch_c(
            2, 5, 4, 0, x, x, None, codes, 0, 0, 0, 50, .1, .05, .1, .5, *([None]*13)) == -7


def test_glmm_buffer_shapes():
    i = np.arange(16)
    y = np.ones((2, len(i)))
    X, c, cl = design(i), np.array([0, 1]), i//4
    for args in [(X[:-1], c, cl), (X, c[None], cl), (X, c, cl[:-1])]:
        with pytest.raises(ValueError):
            glmm.reml_batch(y, *args, 4)
    stage = glmm.reml_batch(y, X, c, cl, 4)
    with pytest.raises(ValueError, match="scale"):
        glmm.fit_batch(stage, 2, 2, 4, np.ones(1), **EB)
    with pytest.raises(ValueError, match="Q_bar"):
        glmm.fit_batch(dict(stage, Q_bar=stage["Q_bar"][:1]), 2, 2, 4, np.ones(2), **EB)
    with pytest.raises(ValueError, match="cl_inv"):
        glmm.fit_batch(dict(stage, G_obs=np.full(2, 5.)), 2, 2, 4, np.ones(2), **EB)
    for args in [(y, y[:, :-1], None), (y*np.nan, y, None), (y, y*np.inf, None),
                 (y, y, X[:-1]), (y, y, X*np.nan)]:
        with pytest.raises(ValueError):
            glmm.pair_batch(*args, cl, 4, **EB)
