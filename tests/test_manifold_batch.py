"""Track 1 regressions. All reference calculations run without SciPy."""
import numpy as np
import pytest

from quickmaffs import run_manifold_de
from quickmaffs._special import betainc_reg
from quickmaffs.hodge_gauge import _stage_b_em_from_init, pairwise_hodge_gauge
from quickmaffs.huber_nb import fit_huber_nb_glm
from quickmaffs.native_backend import _manifold_nb_batch
from quickmaffs.plugins.manifold import _replicated_niches


def test_stage_b_and_beta_numpy_parity():
    rng = np.random.default_rng(821)
    b = np.r_[rng.normal(size=400), 1e4, -1e5]
    s = rng.uniform(.1, 1., len(b))
    native, reference = [_stage_b_em_from_init(b, s, 1/s**2, .1, use_native=flag)
                         for flag in (True, False)]
    for key in ("delta", "pi0", "ll", "info", "asym_em"):
        np.testing.assert_allclose(native[key], reference[key], rtol=1e-9, atol=1e-10)
    x = np.array([0., 1e-30, .3, .8, 1., np.nan, -1.])
    a = np.array([.25, 1., 10., 1e4, np.inf])[:, None]
    np.testing.assert_allclose(betainc_reg(a, 3., x), betainc_reg(a, 3., x, use_native=False),
                               rtol=2e-12, atol=1e-300)


def test_ragged_batch_matches_independent_nb():
    rng = np.random.default_rng(706)
    jobs = []
    for n in (5, 8, 11):
        y = rng.poisson(20., (57+n, n)).astype(float)
        y[:4, :n//2] = 0.
        c = np.ndarray((2,), dtype=float, buffer=bytearray(17), offset=1)
        c[:] = 0., 1.
        jobs.append(dict(counts=y, X=np.c_[np.ones(n), np.arange(n) >= n//2],
                         log_offset=rng.normal(size=n), contrast=c.copy(), c_huber=2.5,
                         use_sample_weights=False, n_threads=2, fast_moments=True,
                         return_fitted=True, backend="auto"))
    reference = [fit_huber_nb_glm(**job) for job in jobs]
    jobs[-1]["contrast"] = c
    for obs, expected in zip(_manifold_nb_batch(jobs), reference):
        for key in obs:
            np.testing.assert_allclose(obs[key], expected[key], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("n", [12, 32, 33, 100])
def test_star_gauge_common_reference_and_permutation(n):
    y = np.array([[6400]*10+[3200]] + [[100]*10+[1100]]*(n-1), float)

    def gauge(a):
        return pairwise_hodge_gauge(a, a.sum(1), np.ones(len(a)), .0)

    result = gauge(y)
    assert result["n_pairs"] == (n if n > 32 else n*(n-1)//2)
    gamma = result["gamma"]
    assert abs(gamma[0]-gamma[1]-np.log(2)) < 1e-4
    np.testing.assert_array_equal(gamma, gauge(y[::-1])["gamma"][::-1])
    tied = np.array([[10]*5+[100]*5, [100]*5+[10]*5], float)
    np.testing.assert_array_equal(gauge(tied)["gamma"], gauge(tied[:, ::-1])["gamma"])


def test_replicated_niches_reject_single_donor():
    z = np.repeat([0., 10.], [120, 30])[:, None]
    strata = (z[:, 0] > 0).astype(int)
    donors = np.arange(len(z)) % 6
    eligible = np.ones(2, bool)
    np.testing.assert_array_equal(_replicated_niches(z, strata, donors, eligible), [False, True])
    donors[-30:] = 0
    assert not _replicated_niches(z, strata, donors, eligible).any()


def test_depth_is_not_amplification_and_dispersion_is_opt_in():
    donors = np.repeat(np.arange(8), 40)
    x = np.c_[np.ones(8), np.arange(8) >= 4]
    y = np.ones((320, 20))
    y[:16] *= 100
    kwargs = dict(X=x, contrast=[0., 1.], donor_ids=donors, basis=None, use_hodge=False)
    r = run_manifold_de(y, **kwargs)
    assert r["diagnostics"]["kappa_amp"] == 1. and "p_disp" not in r
    umi = np.random.default_rng(460).poisson(.1, y.shape)
    amp = run_manifold_de(100*umi, **kwargs)
    assert 90. < amp["diagnostics"]["kappa_amp"] < 110.
    disp = run_manifold_de(umi, test_dispersion=True, **kwargs)
    assert disp["q_disp"].shape == (20,)
    np.testing.assert_array_equal(disp["q_omni"], run_manifold_de(umi, **kwargs)["q_omni"])


def test_amplification_rejects_umi_overdispersion():
    rng = np.random.default_rng(3101)
    donors = np.repeat(np.arange(12), 500)
    x = np.c_[np.ones(12), np.arange(12) >= 6]
    counts = rng.negative_binomial(5, 2/3, (6000, 80))
    result = run_manifold_de(counts, x, [0., 1.], donors, basis=None, use_hodge=False)
    assert 1. <= result["diagnostics"]["kappa_amp"] < 1.001


def test_full_design_change_and_donor_gene_reordering():
    rng = np.random.default_rng(866)
    n = 40
    x = np.c_[np.ones(n), np.arange(n) % 2, rng.normal(size=n)]
    y = rng.poisson(40, (n, 160))
    c = np.array([0., 1., 0.])
    donors = np.arange(n)
    rows, cols = rng.permutation(n), rng.permutation(y.shape[1])
    a = np.array([[2., -1., 1.], [.2, 1., .7], [.7, 1., 3.]])
    before = run_manifold_de(y, x, c, donors, basis=None)
    after = run_manifold_de(y[rows][:, cols], x[rows] @ a, c @ a, donors[rows], basis=None)
    for key in ("lfc_log2", "p_omni", "q_omni"):
        np.testing.assert_allclose(before[key][cols], after[key], atol=1e-10, rtol=1e-10)


def test_dispersion_streaming_preserves_dense_results(tmp_path):
    h5py = pytest.importorskip("h5py")
    from quickmaffs.plugins.manifold import run_streaming_manifold_h5ad

    donors = np.repeat(np.arange(8), 40)
    design = np.c_[np.ones(8), np.arange(8) >= 4]
    y = np.random.default_rng(674).poisson(.3, (320, 60))
    y[0] = 0
    path = tmp_path / "disp.h5ad"
    with h5py.File(path, "w") as handle:
        x = handle.create_group("X")
        x.attrs["encoding-type"] = "csr_matrix"
        x.attrs["shape"] = y.shape
        x["indices"] = np.nonzero(y)[1].astype("i")
        x["indptr"] = np.r_[0, np.count_nonzero(y, axis=1).cumsum()]
        x["data"] = y[y > 0]
        obs = handle.create_group("obs")
        obs["donor"] = donors
        obs["_index"] = np.arange(len(y))
        obs.attrs["_index"] = "_index"
        var = handle.create_group("var")
        var["_index"] = np.arange(y.shape[1])
        var.attrs["_index"] = "_index"
    kw = dict(X=design, contrast=[0., 1.], basis=None, use_hodge=False,
              test_dispersion=True, n_threads=2)
    dense = run_manifold_de(y, donor_ids=donors, **kw)
    disk = run_streaming_manifold_h5ad(path, "donor", chunk_cells=23, **kw)
    for key in ("p_disp", "q_disp", "q_omni"):
        np.testing.assert_allclose(disk[key], dense[key], rtol=1e-11, atol=1e-12)


def test_smooth_prior_uses_raw_df_then_moderates_with_deflated_df(monkeypatch):
    from quickmaffs import hodge_gauge, manifold_backend
    from quickmaffs.plugins import manifold

    n, g = 10, 12
    y = np.ones((n, g))
    x = np.c_[np.ones(n), np.arange(n) >= 5]
    a, b = np.ones(n), np.ones(g)
    panel = dict(est=b, v_model=b, v_cr2=b, df_bm=8*b, w_pair=y,
                 Sinv=np.zeros((g, 2, 2)), res_pair=y)
    monkeypatch.setattr(manifold_backend, "paired_schur_cr2", lambda *args, **kw: panel)
    monkeypatch.setattr(hodge_gauge, "signal_free_kurtosis_and_geff", lambda *args: (6., 1.))

    def prior(ratios, df, *args):
        np.testing.assert_array_equal(df, 8*b)
        return 1., 4., None

    monkeypatch.setattr(manifold, "smyth_eb_parameters", prior)
    r = manifold._fit_paired_smooth_mode_cr2(
        y, y, g*a, g*a, a, a, a, a, b, b, x, np.array([0., 1.]), use_hodge=False)
    # Effective sample df = 8 / (1 + 6/2) = 2, posterior variance = (2 + 4)/3.
    np.testing.assert_allclose(r["stat"], b/np.sqrt(2.))
    np.testing.assert_allclose(r["pval"], manifold.t_sf_two_sided(b/np.sqrt(2.), 3*b))


def test_local_fits_stable_under_cell_order_and_arm_recoding():
    rng = np.random.default_rng(892)
    donors = np.repeat(np.arange(12), 80)
    design = np.c_[np.ones(12), np.arange(12) >= 6]
    c = np.array([0., 1.])
    transform = np.array([[1., .5], [-.5, 2.]])
    state = rng.normal(size=(len(donors), 4))
    y = rng.poisson(np.exp(state[:, :1] * rng.uniform(-1., 1., (1, 80))))
    order = rng.permutation(len(y))
    base = run_manifold_de(y, design, c, donors, embedding=state, n_threads=2)
    permuted = run_manifold_de(y[order], design @ transform, c @ transform, donors[order],
                               embedding=state[order], n_threads=2)
    assert np.any(base["stratum_pval"] < .5)
    for key in ("stratum_pval", "stratum_lfc_log2", "q_omni"):
        np.testing.assert_allclose(base[key], permuted[key], atol=1e-9, rtol=1e-9)
