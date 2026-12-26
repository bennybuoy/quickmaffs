"""Track 2 (QuickMAFFS v1.1.0) Unit & Invariance Tests: OrthoMulti v2.1 + 5-Fold Canonical-Rank NP-lfdr-BH.

Strictly zero-SciPy (`sys.modules['scipy'] = None` safe).
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

import quickmaffs
from quickmaffs import (
    compute_ortho_multi_features,
    np_lfdr_adjust,
    run_de,
    run_de_anndata,
    run_de_dataframe,
    run_multicontrast_cr2,
)
from quickmaffs.ihw import _om_residual_fold


def _sim_nb_multigroup(
    k_groups: int,
    n_per_group: int = 5,
    G: int = 240,
    n_de: int = 50,
    lfc_target: float = 0.9,
    lfc_off: float = 1.2,
    unidirectional: bool = False,
    phi: float = 0.08,
    seed: int = 1400,
    with_batch: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a k-group NB count matrix with optional off-target module sharing."""
    rng = np.random.default_rng(seed)
    N = k_groups * n_per_group
    grp = np.repeat(np.arange(k_groups), n_per_group)
    # Cell-means design matrix (full rank k_groups)
    X_grp = np.eye(k_groups, dtype=np.float64)[grp]
    if with_batch:
        batch = (np.arange(N) % 2).astype(np.float64)
        X = np.column_stack([X_grp, batch])
        c = np.zeros(k_groups + 1, dtype=np.float64)
    else:
        X = X_grp
        c = np.zeros(k_groups, dtype=np.float64)
    c[1] = 1.0
    c[0] = -1.0

    base_mu = np.exp(rng.normal(4.8, 0.9, size=(G, 1)))
    lib_sf = np.exp(rng.normal(0.0, 0.15, size=(1, N)))
    log_mu = np.log(base_mu * lib_sf)

    if with_batch:
        b_eff = rng.normal(0.0, 0.25, size=(G, 1))
        log_mu += b_eff * X[:, -1][None, :]

    signs = np.ones(n_de) if unidirectional else rng.choice([-1.0, 1.0], size=n_de)
    # Target effect on group 1 vs group 0
    log_mu[:n_de, grp == 1] += (signs * lfc_target * np.log(2.0))[:, None]
    # Shared off-target module on last group (k_groups - 1)
    if k_groups >= 3:
        n_off_shared = min(G, n_de + 25)
        off_signs = np.ones(n_off_shared) if unidirectional else np.concatenate(
            [signs, rng.choice([-1.0, 1.0], size=n_off_shared - n_de)]
        )
        log_mu[:n_off_shared, grp == (k_groups - 1)] += (
            off_signs * lfc_off * np.log(2.0)
        )[:, None]

    mu = np.exp(log_mu)
    r = 1.0 / phi
    lam = rng.gamma(shape=r, scale=mu / r)
    counts = rng.poisson(lam).astype(np.float64)
    return counts, X, c, grp


class _DuckAnnData:
    """Minimal zero-anndata, zero-pandas dense AnnData-like object."""

    def __init__(self, X_obs_by_var: np.ndarray, obs: dict[str, np.ndarray]):
        self.X = X_obs_by_var
        self.obs = obs
        self.obs_names = np.array([f"S{i}" for i in range(X_obs_by_var.shape[0])], dtype=object)
        self.var_names = np.array([f"G{i}" for i in range(X_obs_by_var.shape[1])], dtype=object)


class _DuckSparseCSR:
    """Minimal zero-SciPy duck-typed CSR matrix."""

    format = "csr"

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.data = np.array([1.0, 2.0], dtype=np.float64)
        self.indices = np.array([0, 1], dtype=np.int32)
        self.indptr = np.zeros(shape[0] + 1, dtype=np.int64)
        self.indptr[1:] = 2


def test_zero_scipy_strict():
    assert "scipy" not in sys.modules or sys.modules["scipy"] is None
    counts, X, c, _ = _sim_nb_multigroup(4, n_per_group=4, G=160, seed=101)
    res = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="auto", backend="python")
    assert res["ortho_multi_info"]["active"] is True
    assert res["ortho_multi_info"]["r_aux"] == 1
    assert res["ortho_multi_info"]["max_beta_norm"] <= 2.5 + 1e-12
    assert "scipy" not in sys.modules or sys.modules["scipy"] is None


@pytest.mark.parametrize("k_groups", [2, 3, 4, 5])
def test_multigroup_basis_and_two_group_zero_ulp_noop(k_groups: int):
    counts, X, c, _ = _sim_nb_multigroup(k_groups, n_per_group=4, G=200, seed=1400 + k_groups)
    feat_auto = compute_ortho_multi_features(counts, X, c, ortho_multi="auto")
    feat_off = compute_ortho_multi_features(counts, X, c, ortho_multi="off")
    feat_on = compute_ortho_multi_features(counts, X, c, ortho_multi="on")

    expected_r = {2: 0, 3: 1, 4: 1, 5: 2}[k_groups]
    assert feat_auto["r_aux"] == expected_r
    assert feat_on["r_aux"] == expected_r
    assert feat_off["r_aux"] == 0
    assert feat_auto["ortho_overlap"] == (k_groups == 3)
    assert feat_auto["active"] == (k_groups >= 3)

    # Full run_de parity checks
    res_bh_off = run_de(counts, X, c, fdr_method="bh", ortho_multi="off")
    res_bh_auto = run_de(counts, X, c, fdr_method="bh", ortho_multi="auto")
    res_bh_on = run_de(counts, X, c, fdr_method="bh", ortho_multi="on")
    res_np_off = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="off")
    res_np_auto = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="auto")
    res_np_on = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="on")

    # Default fdr_method="bh" with ortho_multi="auto" is always 0.0-ULP identical to "off"
    np.testing.assert_array_equal(res_bh_auto["q_comp"], res_bh_off["q_comp"])
    np.testing.assert_array_equal(res_bh_auto["q_scale"], res_bh_off["q_scale"])
    # Raw p-values are never altered by ortho_multi or fdr_method
    np.testing.assert_array_equal(res_np_auto["p_comp"], res_bh_off["p_comp"])
    np.testing.assert_array_equal(res_np_auto["q_comp"], res_np_on["q_comp"])

    if k_groups == 2:
        # Strict 0.0-ULP no-op on 2-group designs across BOTH bh and np_lfdr!
        np.testing.assert_array_equal(res_bh_on["q_comp"], res_bh_off["q_comp"])
        np.testing.assert_array_equal(res_bh_on["q_scale"], res_bh_off["q_scale"])
        np.testing.assert_array_equal(res_np_auto["q_comp"], res_np_off["q_comp"])
        np.testing.assert_array_equal(res_np_auto["q_scale"], res_np_off["q_scale"])
        assert res_bh_on["ortho_multi_info"]["active"] is False
        assert res_np_auto["ortho_multi_info"]["active"] is False
        assert res_np_auto["ortho_multi_info"]["r_aux"] == 0
    else:
        assert res_np_auto["ortho_multi_info"]["active"] is True
        assert res_np_auto["ortho_multi_info"]["r_aux"] == expected_r
        assert res_np_auto["ortho_multi_info"]["max_beta_norm"] <= 2.5 + 1e-12
        assert res_bh_on["ortho_multi_info"]["active"] is True
        np.testing.assert_array_equal(res_bh_on["q_comp"], res_np_auto["q_comp"])


@pytest.mark.parametrize("k_groups", [2, 3, 4])
def test_crossed_batch_nuisance_separation(k_groups: int):
    counts, X, c, _ = _sim_nb_multigroup(
        k_groups, n_per_group=4, G=180, with_batch=True, seed=1500 + k_groups
    )
    feat = compute_ortho_multi_features(counts, X, c, ortho_multi="auto")
    if k_groups == 2:
        # 2-group + batch has p_null == 2, but batch varies within target arms -> z == 2 -> r_aux == 0!
        assert feat["active"] is False
        assert feat["r_aux"] == 0
        r_off = run_de(counts, X, c, fdr_method="bh", ortho_multi="off")
        r_on = run_de(counts, X, c, fdr_method="bh", ortho_multi="on")
        np.testing.assert_array_equal(r_on["q_comp"], r_off["q_comp"])
        np.testing.assert_array_equal(r_on["q_scale"], r_off["q_scale"])
    elif k_groups == 3:
        assert feat["active"] is True
        assert feat["r_aux"] == 1
        assert feat["ortho_overlap"] is True
    else:
        assert feat["active"] is True
        assert feat["r_aux"] == 1
        assert feat["ortho_overlap"] is False


def test_target_disjoint_support_for_four_groups():
    """On >= 4 groups, U depends strictly on off-target counts (zero target-arm leakage)."""
    counts, X, c, grp = _sim_nb_multigroup(4, n_per_group=5, G=150, seed=2025)
    sf = np.ones(counts.shape[1], dtype=np.float64)
    # Fix log_offset=0 and compare with perturbed target arms vs identical off-target arms
    # Note: global blind tau0 is estimated across all samples, so check directly that
    # swapping counts ONLY between arms A and B (keeping per-gene blind distribution identical!)
    # leaves U bit-for-bit identical!
    perm_ab = np.arange(counts.shape[1])
    idx_a = np.flatnonzero(grp == 0)
    idx_b = np.flatnonzero(grp == 1)
    perm_ab[idx_a] = idx_b
    perm_ab[idx_b] = idx_a
    counts_swapped = counts[:, perm_ab]

    f1 = compute_ortho_multi_features(counts, X, c, size_factors=sf, ortho_multi="auto")
    f2 = compute_ortho_multi_features(counts_swapped, X, c, size_factors=sf, ortho_multi="auto")
    assert f1["ortho_overlap"] is False
    assert f1["r_aux"] == 1
    # Strict invariance of U under target-arm permutation (machine precision, zero target leakage)
    np.testing.assert_allclose(f1["U"], f2["U"], rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("k_groups", [3, 4, 5])
def test_glp_column_scaling_and_basis_invariance(k_groups: int):
    counts, X, c, _ = _sim_nb_multigroup(k_groups, n_per_group=4, G=200, seed=2100 + k_groups)
    rng = np.random.default_rng(77 + k_groups)

    # 1) Extreme diagonal column scaling X -> X @ D, c -> D @ c
    scales = 10.0 ** rng.uniform(-5.0, 5.0, size=k_groups)
    X_diag = X * scales[None, :]
    c_diag = c * scales

    # 2) General invertible basis transform X -> X @ M, c -> M.T @ c
    M = np.eye(k_groups) + 0.35 * rng.normal(size=(k_groups, k_groups))
    while abs(np.linalg.det(M)) < 0.2:
        M = np.eye(k_groups) + 0.35 * rng.normal(size=(k_groups, k_groups))
    X_gl = X @ M
    c_gl = M.T @ c

    r0 = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="auto")
    rd = run_de(counts, X_diag, c_diag, fdr_method="np_lfdr", ortho_multi="auto")
    rg = run_de(counts, X_gl, c_gl, fdr_method="np_lfdr", ortho_multi="auto")

    np.testing.assert_allclose(rd["q_comp"], r0["q_comp"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rg["q_comp"], r0["q_comp"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        rd["ortho_multi_info"]["max_beta_norm"],
        r0["ortho_multi_info"]["max_beta_norm"],
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        rg["ortho_multi_info"]["max_beta_norm"],
        r0["ortho_multi_info"]["max_beta_norm"],
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("k_groups", [3, 4, 5])
def test_sn_sample_and_sg_gene_permutation_invariance(k_groups: int):
    counts, X, c, _ = _sim_nb_multigroup(k_groups, n_per_group=4, G=200, seed=2200 + k_groups)
    rng = np.random.default_rng(88 + k_groups)
    perm_n = rng.permutation(counts.shape[1])
    perm_g = rng.permutation(counts.shape[0])
    inv_g = np.argsort(perm_g)

    r0 = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="auto")
    rn = run_de(counts[:, perm_n], X[perm_n], c, fdr_method="np_lfdr", ortho_multi="auto")
    rg = run_de(counts[perm_g], X, c, fdr_method="np_lfdr", ortho_multi="auto")

    # S_N sample permutation invariance
    np.testing.assert_allclose(rn["q_comp"], r0["q_comp"], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(rn["q_scale"], r0["q_scale"], rtol=1e-9, atol=1e-11)
    # S_G gene permutation invariance (canonical rank ordering!)
    np.testing.assert_allclose(rg["q_comp"][inv_g], r0["q_comp"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(rg["q_scale"][inv_g], r0["q_scale"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        rg["np_lfdr_info"]["comp"]["weights"][inv_g],
        r0["np_lfdr_info"]["comp"]["weights"],
        rtol=1e-12,
        atol=1e-14,
    )


def test_unidirectional_3group_l2_ball_prevents_blowup():
    counts, X, c, _ = _sim_nb_multigroup(
        3, n_per_group=6, G=400, n_de=80, lfc_target=0.85, lfc_off=1.4,
        unidirectional=True, phi=0.07, seed=3030,
    )
    r_bh = run_de(counts, X, c, fdr_method="bh", ortho_multi="off")
    r_om = run_de(counts, X, c, fdr_method="np_lfdr", ortho_multi="auto")
    info = r_om["ortho_multi_info"]

    assert info["active"] is True
    assert info["ortho_overlap"] is True
    assert 0.0 < info["max_beta_norm"] <= 2.5 + 1e-12
    assert np.all(np.isfinite(r_om["q_comp"][r_om["testable"]]))

    tp_bh = int(np.sum(r_bh["q_comp"][:80] <= 0.05))
    tp_om = int(np.sum(r_om["q_comp"][:80] <= 0.05))
    fp_om = int(np.sum(r_om["q_comp"][80:] <= 0.05))
    fdp_om = fp_om / max(tp_om + fp_om, 1)
    assert tp_om >= tp_bh
    assert fdp_om <= 0.12


def test_within_fold_gram_schmidt_orthogonality():
    rng = np.random.default_rng(404)
    m = 300
    x_dir = rng.normal(0.0, 1.5, size=m)
    chi = 0.5 + 0.8 * x_dir + 0.4 * np.minimum(x_dir ** 2, 16.0) + rng.normal(0.0, 0.3, size=m)
    tr_mask = np.arange(m) % 5 != 0
    chi_res = _om_residual_fold(chi, x_dir, tr_mask)

    # Strictly orthogonal on training rows to [1, x_dir] while preserving even magnitude signal
    assert abs(float(np.dot(chi_res[tr_mask], np.ones(int(np.sum(tr_mask)))))) < 1e-11
    assert abs(float(np.dot(chi_res[tr_mask], x_dir[tr_mask]))) < 1e-11
    assert float(np.corrcoef(chi_res[tr_mask], np.minimum(x_dir[tr_mask] ** 2, 16.0))[0, 1]) > 0.5


def test_multicontrast_and_adapters_integration():
    counts, X, _, grp = _sim_nb_multigroup(4, n_per_group=5, G=200, n_de=40, seed=505)
    C = np.array(
        [
            [-1.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mc_bh = run_multicontrast_cr2(counts, X, C, fdr_method="bh", ortho_multi="auto")
    mc_np = run_multicontrast_cr2(counts, X, C, fdr_method="np_lfdr", ortho_multi="auto")
    mc_on = run_multicontrast_cr2(counts, X, C, fdr_method="bh", ortho_multi="on")

    assert "ortho_multi_info" not in mc_bh
    assert len(mc_np["ortho_multi_info"]) == 3
    for r in range(3):
        assert mc_np["ortho_multi_info"][r]["active"] is True
        assert mc_np["ortho_multi_info"][r]["r_aux"] == 1
        assert mc_np["ortho_multi_info"][r]["max_beta_norm"] <= 2.5 + 1e-12
    np.testing.assert_array_equal(mc_on["contrast_q_fdr"], mc_np["contrast_q_fdr"])

    # run_de multi-contrast + adapters (run_de_dataframe & run_de_anndata)
    cond_labels = np.array(["A", "B", "C", "D"])[grp]
    meta = {"condition": cond_labels}
    c_specs = {
        "B_vs_A": ("condition", "B", "A"),
        "C_vs_A": ("condition", "C", "A"),
    }
    res_df = run_de_dataframe(
        counts,
        meta,
        "~ condition",
        contrasts=c_specs,
        fdr_method="np_lfdr",
        ortho_multi="auto",
    )
    assert res_df["mode"] == "multi_contrast"
    assert res_df["ortho_multi_info"]["B_vs_A"]["active"] is True
    assert res_df["ortho_multi_info"]["B_vs_A"]["r_aux"] == 1
    assert res_df["ortho_multi_info"]["B_vs_A"]["max_beta_norm"] <= 2.5 + 1e-12
    assert "summary_dict" in res_df

    adata = _DuckAnnData(counts.T, obs=meta)
    res_ad = run_de_anndata(
        adata,
        "~ condition",
        contrasts=c_specs,
        fdr_method="np_lfdr",
        ortho_multi="auto",
    )
    np.testing.assert_allclose(res_ad["q_comp"], res_df["q_comp"], rtol=1e-12, atol=1e-14)

    # Validation error checks
    with pytest.raises(ValueError, match="ortho_multi"):
        run_de(counts, X, C[0], ortho_multi="invalid")
    with pytest.raises(ValueError, match="fdr_method"):
        run_de(counts, X, C[0], fdr_method="invalid")
    with pytest.raises(ValueError, match="cannot be combined"):
        run_de(counts, X, C[0], fdr_method="ihw", ortho_multi="on")
    with pytest.raises(ValueError, match="ortho_multi"):
        run_multicontrast_cr2(counts, X, C, ortho_multi="invalid")

    sparse_ad = _DuckAnnData(_DuckSparseCSR((counts.shape[1], 10)), obs=meta)
    with pytest.raises(ValueError, match="dense bulk/pseudobulk"):
        run_de_anndata(
            sparse_ad,
            "~ condition",
            contrast=("condition", "B", "A"),
            fdr_method="np_lfdr",
        )


def test_clustered_nested_and_crossed_donors():
    # Nested clusters: 4 groups x 4 donors/group x 2 reps = 32 samples
    counts, X, c, grp = _sim_nb_multigroup(4, n_per_group=8, G=160, n_de=30, seed=606)
    nested_donors = np.repeat(np.arange(16), 2)
    res_nested = run_de(
        counts, X, c, clusters=nested_donors, fdr_method="np_lfdr", ortho_multi="auto"
    )
    assert res_nested["ortho_multi_info"]["active"] is True
    assert res_nested["ortho_multi_info"]["max_beta_norm"] <= 2.5 + 1e-12

    # Crossed/paired donors: 8 donors, each measured once in each of the 4 conditions
    crossed_donors = np.tile(np.arange(8), 4)
    res_crossed = run_de(
        counts, X, c, clusters=crossed_donors, fdr_method="np_lfdr", ortho_multi="auto"
    )
    assert res_crossed["ortho_multi_info"]["active"] is True
    assert res_crossed["ortho_multi_info"]["max_beta_norm"] <= 2.5 + 1e-12


def test_np_lfdr_small_gene_count_fallback():
    rng = np.random.default_rng(707)
    t = rng.normal(0.0, 1.0, size=20)
    df = np.full(20, 10.0)
    p = np.asarray(quickmaffs._special.t_sf_two_sided(t, df), dtype=np.float64)
    se = np.full(20, 0.2)
    res = np_lfdr_adjust(t, df, p, blind_se=se)
    assert res["used_fallback"] is True
    np.testing.assert_allclose(res["q_np"], quickmaffs.bh_adjust(p), rtol=1e-14, atol=1e-15)
