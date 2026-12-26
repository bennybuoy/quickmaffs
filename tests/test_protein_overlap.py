"""Matrix-only native bindings, including masked tests and unmatched plex widths."""
from pathlib import Path

import numpy as np
import pytest

import quickmaffs as qm
from quickmaffs._native_loader import load_native_library


def test_shared_r_sources():
    root = Path(__file__).resolve().parents[1]
    checked = 0
    for path in sorted((root / "r" / "src").iterdir()):
        if path.is_file() and (root / "native" / path.name).is_file():
            assert (root / "native" / path.name).read_bytes() == path.read_bytes(), path.name
            checked += 1
    assert checked == 22, f"Expected 22 mirrored files in r/src/, got {checked}"
    hpp_checked = 0
    for path in sorted((root / "r" / "src" / "include").glob("*.hpp")):
        assert (root / "native" / path.name).read_bytes() == path.read_bytes(), path.name
        hpp_checked += 1
    assert hpp_checked == 4, f"Expected 4 mirrored headers in r/src/include/, got {hpp_checked}"


@pytest.fixture
def measurements():
    if load_native_library("quickmaffs_overlap") is None:
        pytest.skip("Build the native overlap library")
    rng = np.random.default_rng(78)
    ids = np.repeat(np.arange(12), 4)
    t = np.tile([-1.5, -.5, .5, 1.5], 12)
    x = np.column_stack((np.ones(len(ids)), t))
    y = rng.normal(size=(12, len(t))) + rng.normal(size=(12, 12))[:, ids]
    y[0] += 3*t
    y[-1] = np.nan
    return y, x, ids


@pytest.mark.parametrize("q", (1, 2, 3))
def test_censored_mixed_invariance(measurements, q):
    y, x, ids = measurements
    z = np.column_stack((x, x[:, 1]**2))[:, :q]
    y[y < -1] = np.nan
    def fit(ix, scale):
        return qm.run_glmm_dataframe(y[:, ix], x[ix]*scale, np.array([0, 1])*scale,
                                     ids[ix], Z=z[ix], limit=-1.)
    a = fit(slice(None), 1)
    b = fit(np.random.default_rng(33).permutation(len(x)), [1e-6, 1e6])
    assert a["status"][-1] == a["p_fwer"][-1] == a["p_bh"][-1] == 1
    assert a["delta"][0] > 1
    for key in a["summary_dict"]:
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("censoring", [dict(dpc=(0, 1, 1)), dict(limit=0)])
def test_glmm_observed_residual_df(strict, censoring):
    ids = np.repeat(np.arange(6), 2)
    x = np.column_stack((np.ones(12), np.tile([0, 1], 6)))
    values = np.array([1, 4, 3, 2, 4, 6, 2, 4, 1, 5, 3, 6])
    y = np.full((9, 12), np.nan)
    for n in range(2, 7):  # observed rank 2, residual df 0 through 4
        y[n-2, :n] = values[:n]
    y[5, :10:2] = values[:10:2]  # rank 1, residual df 4, allowed only if permissive
    y[6, 0] = values[0]          # rank 1, saturated even if permissive
    y[7] = values                # complete control, followed by an empty row

    fit = qm.run_glmm_dataframe(y, x, [0, 1], ids, require_obs_estimable=strict,
                                **censoring)
    masked = np.array([True, True, True, True, False, strict, True, False, True])
    np.testing.assert_array_equal(fit["status"], masked)
    assert fit["diagnostics"]["masked"] == masked.sum()
    assert (fit["diagnostics"]["iterations"][masked] == 0).all()
    for key in ("delta", "se", "df", "t_stat", "var_residual", "var_cluster_1"):
        assert np.isnan(fit[key][masked]).all()
        assert np.isfinite(fit[key][~masked]).all()
    for key in ("p_bh", "q_bh", "p_fwer"):
        assert (fit[key][masked] == 1).all()
    assert (fit["se"][~masked] > 0).all()
    assert fit["delta"][7] > 1
    if "limit" in censoring:
        # The Tobit prior uses every successful pilot.
        assert fit["diagnostics"]["eligible"] == (~masked).sum()


def test_glmm_saturated_only_receipt():
    from quickmaffs.receipts import _resolve_rscript_bin

    # The cohort design has full rank, but this protein has ten observations
    # spanning all ten columns. No protein remains to train the variance prior.
    x = np.vstack((np.eye(10), np.eye(10)[:2]))
    y = np.arange(12, dtype=float)[None, :]
    y[:, 10:] = np.nan
    fit = qm.run_glmm_dataframe(y, x, x[0] - x[1], np.repeat(np.arange(6), 2),
                                require_obs_estimable=True, limit=-1)
    assert fit["status"][0] == 1 and fit["diagnostics"]["eligible"] == 0
    assert fit["q_bh"][0] == 1 and np.isnan(fit["se"][0])
    run_r = _resolve_rscript_bin() is not None
    receipt = qm.generate_glmm_receipt(fit, verify_r=run_r)
    assert receipt["verification_scope"] == "glmm_masked"
    if run_r:
        assert receipt["verified_r"]


def test_mixed_invalid(measurements):
    y, x, ids = measurements
    for opts in [dict(batch_id=np.arange(48), topology="nested"),
                 dict(dpc=[1, -1, 1]), dict(limit=0, dpc=[1, 1, 1]),
                 dict(Z=np.ones((48, 4))), dict(topology="crossed")]:
        with pytest.raises(ValueError):
            qm.run_glmm_dataframe(y, x, [0, 1], ids, **opts)
    with pytest.raises(ValueError):
        qm.run_glmm_dataframe(y, np.ones_like(x), [0, 1], ids)


def test_bridge_ragged_dropout(measurements):
    y, x, plex = measurements
    ref = np.arange(len(plex))%4 == 3
    x[:, 1] = np.arange(len(plex))%2
    y[:, ref & (plex < 3)] = np.nan
    y[2, plex == 5] = np.nan
    y[3, 12] = np.nan
    ix = np.random.default_rng(88).permutation(len(plex))
    ix = ix[ix != 7]
    a = qm.run_bridge_tmt_proteomics(y[:, ix], x[ix], [0, 1], plex[ix], ref[ix])
    assert a['diagnostics']['n_clinical'] == a['n_obs_clinical'][0] == 36
    assert a['diagnostics']['ms1_missing'][2] > 0
    assert a['diagnostics']['reporter_missing'][3] > 0
    assert a['status'][-1] == a['p_fwer'][-1] == 1
    with pytest.raises(ValueError):
        qm.run_bridge_tmt_proteomics(y, x, [1, 0], plex, ref)


def test_fixed_effect_units_across_decades(measurements):
    """An evenly spaced visit grid and its contrast must change units together."""
    rng = np.random.default_rng(571)
    ids = np.repeat(np.arange(16), 4)
    visit = np.tile([-1.5, -.5, .5, 1.5], 16)
    x = np.column_stack((np.ones(len(ids)), visit))
    u, v = rng.normal(size=(2, 8, 16))
    y = u[:, ids] + .5*(u+v)[:, ids]*visit + rng.normal(size=(8, len(ids)))

    def fit(transform):
        return qm.run_glmm_dataframe(y, x @ transform, [0., 1.] @ transform,
                                     ids, Z=x)["summary_dict"]

    expected = fit(np.eye(2))
    assert not expected["status"].any()
    for exponent in range(-6, 7):
        actual = fit(np.diag([10.**exponent, 10.**-exponent]))
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
    shear = fit(np.array([[1., 1.], [.5, 2.]]))
    for key in expected:
        np.testing.assert_allclose(expected[key], shear[key], rtol=0., atol=1e-12)


def test_bridge_tmt_confounded_missing_bridges_fail_closed():
    """Single-arm-per-plex designs with all bridges missing must fail closed."""
    import quickmaffs
    rng = np.random.default_rng(302)
    g, n_plex = 10, 4
    cols = []
    X_rows = []
    plex_codes = []
    is_bridge = []
    for p in range(n_plex):
        arm_val = float(p % 2)
        for _ in range(4):
            cols.append(rng.normal(20.0 + 2.0 * arm_val, 0.2, size=g))
            X_rows.append([1.0, arm_val])
            plex_codes.append(f"P{p}")
            is_bridge.append(0)
        for _ in range(2):
            cols.append(np.full(g, np.nan))
            X_rows.append([1.0, 0.0])
            plex_codes.append(f"P{p}")
            is_bridge.append(1)
    Y = np.column_stack(cols)
    with pytest.raises(ValueError, match="confounded with plex offsets"):
        quickmaffs.run_bridge_tmt_proteomics(
            Y, np.asarray(X_rows), np.array([0.0, 1.0]), np.asarray(plex_codes), np.asarray(is_bridge)
        )
