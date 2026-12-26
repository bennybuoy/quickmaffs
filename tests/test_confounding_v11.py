"""Independent checks of conditional Fisher algebra, screening and DE."""
import numpy as np
import pytest

from quickmaffs import run_de
from quickmaffs.confounding import (
    joint_factor_variance,
    pca_be_surrogate_factors,
    pca_buja_eyuboglu,
    randomized_svd,
    run_de_cross_fitted_pcabe,
    ruv_iii_prps_factors,
)


def panel(n=48):
    rng = np.random.default_rng(15)
    x = np.arange(n) % 2
    X = np.c_[np.ones(n), x]
    z = rng.normal(size=n) + x
    log_y = 5 + rng.normal(0, .6, (240, 1)) * z + rng.normal(0, .12, (240, n))
    return rng.poisson(np.exp(log_y)), X, np.array([0., 1.])


def test_joint_fisher_direct_inverse_and_recoding():
    rng = np.random.default_rng(1)
    X = np.c_[np.ones(50), rng.normal(size=(50, 2))]
    c = np.array([0., 1., -.3])
    W = X[:, 1:] + rng.normal(size=(50, 2))
    va = np.array([[.03, .01], [.01, .02]])
    gamma = rng.normal(size=(12, 2))
    weights = rng.lognormal(size=(12, 50))
    actual = joint_factor_variance(X, c, W, gamma, va, weights)
    D = np.c_[X, W]
    expected = []
    for g, w in zip(gamma, weights):
        v = np.linalg.inv(D.T @ (D * w[:, None]))
        expected.append(c @ v[:3, :3] @ c + g @ va @ g + np.trace(v[3:, 3:] @ va))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    A = rng.normal(size=(3, 3)) * [1e-6, 1., 1e6]
    B = np.array([[.7, .1], [-.3, 2.]]) * [1e6, 1e-6]
    i, j = rng.permutation(50), rng.permutation(12)
    other = joint_factor_variance(
        X[i] @ A, c @ A, W[i] @ B, np.linalg.solve(B, gamma[j].T).T,
        B.T @ va @ B, weights[j][:, i]
    )
    np.testing.assert_allclose(other, actual[j], atol=1e-10, rtol=0)


@pytest.mark.parametrize("n", [8, 12])
def test_guard_matches_unadjusted_bitwise(n):
    y, X, c = panel(n)
    base = run_de(y, X, c, n_threads=1)
    for result in (
        run_de(y, X, c, add_pca_be=True, n_threads=1),
        run_de_cross_fitted_pcabe(y, X, c, joint_fisher=True, unorthogonalize=True, n_threads=1),
    ):
        assert result["pca_be"]["guard_triggered"]
        assert result["pca_be"]["df_perp"] == n - 2
        for key, value in base.items():
            if isinstance(value, np.ndarray):
                assert result[key].tobytes() == value.tobytes(), key


def test_guard_rank_threshold_and_override():
    for n in (18, 22):
        y, X, c = panel(n)
        alias = np.c_[X, X[:, 1] * 1e-6]
        info = pca_be_surrogate_factors(np.log1p(y), alias)
        assert info["df_perp"] == n - 2
        assert info["guard_triggered"] == (n == 18)
        assert run_de(y, X, c, add_pca_be=True, min_df_perp=0, n_threads=1)["pca_be"]["k_selected"]
    with pytest.raises(ValueError, match="min_df_perp"):
        pca_buja_eyuboglu(y, min_df_perp=-1)


@pytest.mark.parametrize("controls", [False, True])
def test_joint_fit_permutation_and_scaling(controls):
    y, X, c = panel()
    rng = np.random.default_rng(10)
    i, j = rng.permutation(len(y)), rng.permutation(len(X))
    nc = np.arange(len(y)) % 2 == 0
    scales = np.array([1e-6, 1e6])

    def fit(g, s, scale, joint):
        return run_de_cross_fitted_pcabe(
            y[g][:, s], X[s] * scale, c * scale, n_threads=1,
            negative_control_mask=nc[g] if controls else None,
            unorthogonalize=not controls, joint_fisher=joint, size_factors=np.ones(len(X)),
        )

    a = fit(slice(None), slice(None), 1, True)
    b = fit(i, j, scales, True)
    plugin = fit(slice(None), slice(None), 1, False)
    assert all(a["pca_be"]["joint_fisher_folds"])
    assert np.any(a["se_comp_log2"] > plugin["se_comp_log2"])
    np.testing.assert_array_equal(a["lfc_log2"], plugin["lfc_log2"])
    np.testing.assert_array_equal(a["pca_be"]["gene_fold_ids"][i], b["pca_be"]["gene_fold_ids"])
    for key in ["lfc_log2", "se_comp_log2", "p_comp", "q_comp", "p_scale", "q_scale"]:
        np.testing.assert_allclose(a[key][i], b[key], atol=1e-10, rtol=0)


def test_directional_programme_aligned_with_loadings_is_vetoed():
    rng = np.random.default_rng(44)
    X = np.c_[np.ones(60), np.arange(60) % 2]
    y = rng.normal(0, .15, (400, 60))
    y[:100] += rng.normal(size=60) + X[:, 1] * 2.
    res = pca_be_surrogate_factors(y, X, [0, 1], unorthogonalize=True)
    assert res["biology_veto"] and res["veto_action"] == "orthogonal"
    assert res["k_selected"] > 0
    np.testing.assert_allclose(X.T @ res["pcs"], 0, atol=1e-12)


@pytest.mark.parametrize("bad", ["empty", "few", "constant", "collinear", "nonfinite", "pseudo"])
def test_bad_controls(bad):
    y, X, _ = panel()
    y = y.astype(float)
    nc = np.arange(len(y)) < {"empty": 0, "few": 2}.get(bad, 20)
    if bad == "constant":
        y[nc] = 1
    if bad == "collinear":
        y[nc] = np.arange(1, 21)[:, None] * np.arange(48)
    if bad == "nonfinite":
        y[0, 0] = np.nan
    if bad == "pseudo":
        y[nc, 24:] = -y[nc, :24]
    with pytest.raises(ValueError, match="control"):
        ruv_iii_prps_factors(y, X[:, 1], np.arange(48) % 6, nc, k=2)


def test_ruv_joint_and_permutation():
    rng = np.random.default_rng(33)
    y = rng.normal(size=(160, 60))
    bio, batch = np.arange(60) % 2, np.arange(60) % 6
    nc = np.arange(len(y)) < 40
    X = np.c_[np.ones(60), bio]
    i, j = rng.permutation(len(y)), rng.permutation(60)

    def fit(g, s):
        return ruv_iii_prps_factors(
            y[g][:, s], bio[s], batch[s], nc[g], k=2, design_X=X[s], contrast=[0, 1]
        )
    a, b = fit(slice(None), slice(None)), fit(i, j)
    assert np.all(np.isfinite(a["contrast_se"][~nc]))
    assert np.all(np.isnan(a["contrast_se"][nc]))
    for key in ["contrast_se", "contrast_estimate"]:
        np.testing.assert_allclose(a[key][i], b[key], rtol=0, atol=1e-10)
    np.testing.assert_allclose(a["Y_adj"][i][:, j], b["Y_adj"], rtol=0, atol=1e-10)


def test_lanczos_both_orientations_and_large_screen():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(700, 4)) @ rng.normal(size=(4, 650))
    for M in (A, A.T):
        u, d, vt = randomized_svd(M, 4)
        np.testing.assert_allclose((u * d) @ vt, M, atol=1e-10, rtol=0)
    A += rng.normal(size=A.shape)
    i, j = rng.permutation(700), rng.permutation(650)
    a = pca_buja_eyuboglu(A, max_k=5, n_perm=4, alpha=.2)
    b = pca_buja_eyuboglu(A[i][:, j], max_k=5, n_perm=4, alpha=.2)
    assert a["k_selected"] == b["k_selected"] == 4
    np.testing.assert_allclose(a["pve"], b["pve"], atol=1e-10, rtol=0)
    u, v = a["pcs"][j], b["pcs"]
    np.testing.assert_allclose(u @ u.T, v @ v.T, atol=1e-10, rtol=0)


def test_lanczos_breakdown_does_not_duplicate_converged_vectors():
    A = np.ones((640, 640))
    u, d, vt = randomized_svd(A, 3)
    np.testing.assert_allclose(d, [640., 0., 0.], rtol=0, atol=1e-10)
    np.testing.assert_allclose(u.T @ u, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(vt @ vt.T, np.eye(3), atol=1e-10)


def test_joint_fisher_rejects_aliased_columns():
    X = np.c_[np.ones(40), np.arange(40) % 2]
    a = X[:, 1] + 1e-6 * np.arange(40)
    with pytest.raises(ValueError, match="independent"):
        joint_factor_variance(X, [0, 1], np.c_[a, a+1], [[1, 1]], np.eye(2), np.ones((1, 40)))
    with pytest.raises(ValueError, match="estimable"):
        joint_factor_variance(X * [1, 0], [0, 1e-15], a[:, None], [[1]], np.eye(1), np.ones((1, 40)))


def test_balanced_binary_ties_and_implicit_intercept():
    rng = np.random.default_rng(2026)
    A = rng.permuted(np.tile(np.arange(100) % 2, (80, 1)), axis=1).T
    i, j = rng.permutation(100), rng.permutation(80)
    a = randomized_svd(A, 2)[1]
    b = randomized_svd(A[i][:, j], 2)[1]
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    assert pca_buja_eyuboglu(A[:, :21], design_X=np.arange(21))["guard_triggered"]
    with pytest.raises(ValueError, match="positive semidefinite"):
        joint_factor_variance(np.ones((100, 1)), [1], A[:, :1], [[1e7]], [[-1e-13]], np.ones((1, 100)))
