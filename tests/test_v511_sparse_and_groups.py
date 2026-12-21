"""Regression and calibration tests for QuickMAFFS v5.1.1 Round-2 audit fixes (Team P1).

Covers:
  - Carbon F-01 (C-03): Working-exchangeable cluster weights + contrast-coupled cluster
    leverage guard & Matrix-EB attenuation in sparse CSR (`fit_singlecell_cr2`,
    `fit_singlecell_cr2_chunked`, `run_de_anndata`) and streaming (`run_streaming_cell_cr2`).
  - Carbon F-01 (C-04): Auto-grouped discrete contrast-arm dispersions (`groups=None` /
    `groups_key=None`) and explicit `"pooled"` opt-out in sparse CSR and streaming.
  - Carbon F-01 (C-05): Zero-row BH masking invariance (`max |dq_comp| == 0.0` and
    `max |dq_scale| == 0.0`) across `fit_singlecell_cr2`, `fit_singlecell_cr2_chunked`,
    `fit_singlecell_moment_compressed_cr2`, `run_streaming_cell_cr2`, and
    `run_streaming_pseudobulk_cr2`.
  - Carbon F-04: Multi-arm discrete dispersion grouping (3-arm bystander isolation,
    9-arm recovery, `max_groups=32` default, and `UserWarning` on `K > 32` fallback).
  - Astra C-02 partial + Carbon F-08: Strict `/raw/var` binding across direct paths and
    HDF5 `SoftLink` aliases (`KeyError` when `/raw/var` missing without explicit `gene_ids`),
    and all-or-none identical `gene_ids` enforcement in `ChunkedCSRStream.from_npz_shards`.
  - Carbon F-09: Lowered `studentized="auto"` threshold (`n1 != n0 and min_arm >= 3`) in
    `exact_perm_2arm_cr2`.

All tests are strictly zero-SciPy.
"""
from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from quickmaffs.adapters import run_de_anndata
from quickmaffs.exact_inference import exact_perm_2arm_cr2
from quickmaffs.huber_nb import (
    _infer_discrete_contrast_groups,
    _resolve_groups_arg,
    fit_huber_nb_glm,
)
from quickmaffs.plugins.singlecell import (
    _dense_to_csr,
    fit_singlecell_cr2,
    fit_singlecell_cr2_chunked,
    fit_singlecell_moment_compressed_cr2,
)
from quickmaffs.streaming import (
    ChunkedCSRStream,
    run_streaming_cell_cr2,
    run_streaming_pseudobulk_cr2,
    write_csr_shards,
)


def _sim_nb(rng: np.random.Generator, mu: np.ndarray, phi: np.ndarray | float) -> np.ndarray:
    phi_arr = np.asarray(phi, dtype=np.float64)
    lam = rng.gamma(1.0 / phi_arr, phi_arr * mu)
    return rng.poisson(lam).astype(np.float64)


class _ZeroScipyAnnData:
    """Minimal zero-SciPy AnnData-like wrapper storing a cells-by-genes `_SimpleCSR`."""

    def __init__(self, csr_cells_by_genes, obs: dict, var_names: list[str]) -> None:
        self.X = csr_cells_by_genes
        self.obs = obs
        self.var_names = var_names
        self.n_obs = csr_cells_by_genes.shape[0]
        self.n_vars = csr_cells_by_genes.shape[1]


# ---------------------------------------------------------------------------
# 1. Carbon F-01 (C-03): Imbalanced-cluster sparse CSR & streaming CR2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,sizes",
    [
        ("20:1_sym", [200, 10, 10, 10, 10, 200, 10, 10, 10, 10]),
        ("50:1_asym", [500, 10, 10, 10, 10, 10, 10, 10, 10, 10]),
        ("50:1_sym", [500, 10, 10, 10, 10, 500, 10, 10, 10, 10]),
    ],
)
def test_c03_imbalanced_5v5_singlecell_and_streaming_calibration(
    name: str, sizes: list[int]
) -> None:
    rng = np.random.default_rng(20260303)
    P = len(sizes)
    donors = np.repeat(np.arange(P), sizes)
    arm = (donors >= P // 2).astype(np.float64)
    N = donors.size
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)
    base_mu = np.exp(rng.uniform(1.0, 4.0, size=(400, 1)))
    re = rng.normal(0.0, 0.70, size=(400, P))
    Y = _sim_nb(rng, base_mu * np.exp(re[:, donors]), 0.50)
    csr = _dense_to_csr(Y)
    sf = np.ones(N, dtype=np.float64)
    log_off = np.zeros(N, dtype=np.float64)

    for eb_mode in ("upward_safe", "matrix_eb"):
        res_sc = fit_singlecell_cr2(
            csr, X, c, clusters=donors, mode="auto", size_factors=sf, eb_mode=eb_mode
        )
        assert res_sc["mode_selected"] == "cell_csr"
        assert float(res_sc.get("cluster_rho", 0.0)) > 0.15
        tm_sc = res_sc["fit"]["testable"]
        fpr_sc = float(np.mean(res_sc["p_comp"][tm_sc] <= 0.05))
        bh_sc = int(np.sum(res_sc["q_comp"][tm_sc] <= 0.05))
        assert fpr_sc <= 0.08, f"{name} [{eb_mode}] singlecell FPR={fpr_sc:.4f} > 0.08"
        assert bh_sc == 0, f"{name} [{eb_mode}] singlecell BH FPs={bh_sc} != 0"

        stream = ChunkedCSRStream.from_csr(
            csr, {"donor_ids": donors, "X": X, "log_offset": log_off}, chunk_cells=256
        )
        res_st = run_streaming_cell_cr2(
            stream,
            c,
            log_offset_key="log_offset",
            eb_mode=eb_mode,
            compute_spa=False,
            compute_el_spa=False,
            compute_exact=False,
        )
        assert float(res_st.get("cluster_rho", 0.0)) > 0.15
        tm_st = res_st["testable"]
        fpr_st = float(np.mean(res_st["p_comp"][tm_st] <= 0.05))
        bh_st = int(np.sum(res_st["q_comp"][tm_st] <= 0.05))
        assert fpr_st <= 0.08, f"{name} [{eb_mode}] streaming FPR={fpr_st:.4f} > 0.08"
        assert bh_st == 0, f"{name} [{eb_mode}] streaming BH FPs={bh_st} != 0"

        # Exact parity between singlecell CSR and chunked streaming CSR
        assert float(np.max(np.abs(res_sc["lfc_log2"] - res_st["lfc_log2"]))) < 1e-10
        assert float(np.max(np.abs(res_sc["se_comp_log2"] - res_st["se_comp_log2"]))) < 1e-10
        assert float(np.max(np.abs(res_sc["p_comp"] - res_st["p_comp"]))) < 1e-10


def test_c03_weighted_dense_singlecell_chunked_streaming_exact_parity() -> None:
    rng = np.random.default_rng(20260303)
    sizes = [120, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    P = len(sizes)
    donors = np.repeat([f"D{i}" for i in range(P)], sizes)
    arm = np.repeat([0.0] * 5 + [1.0] * 5, sizes)
    N = donors.size
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)
    re = rng.normal(0.0, 0.70, size=(12, P))
    don_idx = np.repeat(np.arange(P), sizes)
    Y = _sim_nb(rng, 10.0 * np.exp(re[:, don_idx]), 0.30)
    sf = np.ones(N, dtype=np.float64)
    off = np.zeros(N, dtype=np.float64)
    csr = _dense_to_csr(Y)

    ref_dense = fit_huber_nb_glm(
        Y, X, off, c, clusters=donors, use_sample_weights=False, eb_mode="matrix_eb", fast_moments=True
    )
    res_sc = fit_singlecell_cr2(
        csr, X, c, clusters=donors, mode="cell_csr", size_factors=sf, eb_mode="matrix_eb", fast_moments=True
    )
    res_ch = fit_singlecell_cr2_chunked(
        csr, X, c, clusters=donors, chunk_size=5, size_factors=sf, eb_mode="matrix_eb", fast_moments=True
    )
    res_st_nat = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr, {"donor_ids": donors, "X": X, "log_offset": off}, chunk_cells=61),
        c,
        log_offset_key="log_offset",
        eb_mode="matrix_eb",
        fast_moments=True,
        use_native=True,
        compute_spa=False,
        compute_el_spa=False,
        compute_exact=False,
    )
    # Also verify pure-Python fallback vs native on a compact 4-gene slice
    csr4 = _dense_to_csr(Y[:4])
    res_st_n4 = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr4, {"donor_ids": donors, "X": X, "log_offset": off}, chunk_cells=61),
        c,
        log_offset_key="log_offset",
        eb_mode="matrix_eb",
        fast_moments=False,
        use_native=True,
        compute_spa=False,
        compute_el_spa=False,
        compute_exact=False,
    )
    res_st_p4 = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr4, {"donor_ids": donors, "X": X, "log_offset": off}, chunk_cells=61),
        c,
        log_offset_key="log_offset",
        eb_mode="matrix_eb",
        fast_moments=False,
        use_native=False,
        compute_spa=False,
        compute_el_spa=False,
        compute_exact=False,
    )

    rho_ref = float(ref_dense["cluster_rho"])
    assert abs(float(res_sc["cluster_rho"]) - rho_ref) < 1e-12
    assert abs(float(res_ch["cluster_rho"]) - rho_ref) < 1e-12
    assert abs(float(res_st_nat["cluster_rho"]) - rho_ref) < 1e-12

    for other in (res_sc, res_st_nat):
        assert float(np.max(np.abs(other["lfc_log2"] - ref_dense["lfc_log2"]))) < 1e-9
        assert float(np.max(np.abs(other["se_comp_log2"] - ref_dense["se_log2"]))) < 1e-9
        assert float(np.max(np.abs(other["df_eff"] - ref_dense["df_eff"]))) < 1e-8
        assert float(np.max(np.abs(other["p_comp"] - ref_dense["p_raw"]))) < 1e-9
    assert float(np.max(np.abs(res_sc["lfc_log2"] - res_st_nat["lfc_log2"]))) < 1e-12
    assert float(np.max(np.abs(res_sc["p_comp"] - res_st_nat["p_comp"]))) < 1e-12

    # Chunked singlecell (chunk_size=5 on G=12) keeps exact ICC parity (<1e-12) and tight LFC agreement
    assert float(np.max(np.abs(res_ch["lfc_log2"] - ref_dense["lfc_log2"]))) < 0.02
    res_ch_full = fit_singlecell_cr2_chunked(
        csr, X, c, clusters=donors, chunk_size=12, size_factors=sf, eb_mode="matrix_eb", fast_moments=True
    )
    assert float(np.max(np.abs(res_ch_full["lfc_log2"] - ref_dense["lfc_log2"]))) < 1e-9
    assert float(np.max(np.abs(res_ch_full["p_comp"] - ref_dense["p_raw"]))) < 1e-9

    assert float(np.max(np.abs(res_st_n4["lfc_log2"] - res_st_p4["lfc_log2"]))) < 1e-11
    assert float(np.max(np.abs(res_st_n4["se_comp_log2"] - res_st_p4["se_comp_log2"]))) < 1e-10
    assert float(np.max(np.abs(res_st_n4["p_comp"] - res_st_p4["p_comp"]))) < 1e-10


def test_c03_de_power_balanced_clean_dominance_and_sparse_anndata() -> None:
    rng = np.random.default_rng(20260303)

    # 1. DE power preserved on imbalanced 50:1_asym
    sizes_imb = [500, 10, 10, 10, 10, 10, 10, 10, 10, 10]
    don_imb = np.repeat(np.arange(10), sizes_imb)
    arm_imb = (don_imb >= 5).astype(np.float64)
    N_imb = don_imb.size
    X_imb = np.column_stack([np.ones(N_imb), arm_imb])
    re_de = rng.normal(0.0, 0.40, size=(100, 10))
    Y_de = _sim_nb(rng, 12.0 * np.exp(re_de[:, don_imb] + 1.5 * np.log(2.0) * arm_imb[None, :]), 0.25)
    r_de = fit_singlecell_cr2(
        _dense_to_csr(Y_de), X_imb, [0.0, 1.0], clusters=don_imb, mode="auto",
        size_factors=np.ones(N_imb), eb_mode="matrix_eb",
    )
    power = float(np.mean(r_de["p_comp"][r_de["fit"]["testable"]] <= 0.05))
    assert power >= 0.85, f"Expected DE power >= 0.85 on imbalanced 50:1_asym, got {power:.3f}"

    # 2. Balanced clusters stay clean with no working-exchangeable reweighting
    don_bal = np.repeat(np.arange(10), 40)
    arm_bal = (don_bal >= 5).astype(np.float64)
    X_bal = np.column_stack([np.ones(400), arm_bal])
    Y_bal = _sim_nb(rng, 10.0 * np.exp(rng.normal(0.0, 0.70, (150, 10))[:, don_bal]), 0.30)
    r_bal = fit_singlecell_cr2(
        _dense_to_csr(Y_bal), X_bal, [0.0, 1.0], clusters=don_bal, mode="auto",
        size_factors=np.ones(400), eb_mode="matrix_eb",
    )
    assert "cluster_rho" not in r_bal
    assert float(np.mean(r_bal["p_comp"][r_bal["fit"]["testable"]] <= 0.05)) <= 0.08
    assert int(np.sum(r_bal["q_comp"][r_bal["fit"]["testable"]] <= 0.05)) == 0

    # 3. Single-donor arm dominance neutralized cleanly in both singlecell and streaming
    sizes_dom = [20, 20, 20, 20, 100]
    don_dom = np.repeat(np.arange(5), sizes_dom)
    arm_dom = (don_dom == 4).astype(np.float64)
    X_dom = np.column_stack([np.ones(don_dom.size), arm_dom])
    Y_dom = _sim_nb(rng, 20.0 * np.exp(rng.normal(0.0, 0.4, (20, 5))[:, don_dom]), 0.30)
    csr_dom = _dense_to_csr(Y_dom)
    r_dom_sc = fit_singlecell_cr2(
        csr_dom, X_dom, [0.0, 1.0], clusters=don_dom, mode="cell_csr",
        size_factors=np.ones(don_dom.size), eb_mode="matrix_eb",
    )
    r_dom_st = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr_dom, {"donor_ids": don_dom, "X": X_dom, "log_offset": np.zeros(don_dom.size)}),
        [0.0, 1.0], log_offset_key="log_offset", eb_mode="matrix_eb",
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert not np.any(r_dom_sc["fit"]["testable"])
    assert np.all(r_dom_sc["p_comp"] == 1.0)
    assert not np.any(r_dom_st["testable"])
    assert np.all(r_dom_st["p_comp"] == 1.0)

    # 4. Sparse AnnData adapter delegates to C-03-hardened sparse CSR engine
    base_ad = np.exp(rng.uniform(1.0, 4.0, size=(150, 1)))
    Y_ad = _sim_nb(rng, base_ad * np.exp(rng.normal(0.0, 0.70, (150, 10))[:, don_imb]), 0.50)
    ad = _ZeroScipyAnnData(
        _dense_to_csr(Y_ad.T),
        {"arm": arm_imb, "donor": [f"D{d}" for d in don_imb]},
        [f"gene_{i}" for i in range(150)],
    )
    r_ad = run_de_anndata(
        ad, "~ arm", contrast="arm", clusters="donor",
        size_factors=np.ones(N_imb), eb_mode="matrix_eb",
    )
    tm_ad = r_ad["fit"]["testable"]
    assert float(r_ad.get("cluster_rho", 0.0)) > 0.15
    assert float(np.mean(r_ad["p_comp"][tm_ad] <= 0.05)) <= 0.08
    assert int(np.sum(r_ad["q_comp"][tm_ad] <= 0.05)) == 0


# ---------------------------------------------------------------------------
# 2. Carbon F-01 (C-04): Auto-grouped discrete arm dispersions in sparse/streaming
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tot", [160, 400])
def test_c04_equal_mean_heteroskedastic_singlecell_and_streaming(n_tot: int) -> None:
    rng = np.random.default_rng(20260404)
    G = 300
    arm = np.array([0] * (n_tot // 2) + [1] * (n_tot // 2), dtype=np.float64)
    X = np.column_stack([np.ones(n_tot), arm])
    phi_m = np.where(arm[None, :] == 0, 0.05, 2.5)
    Y = _sim_nb(rng, np.full((G, n_tot), 25.0), phi_m)
    csr = _dense_to_csr(Y)
    don = np.arange(n_tot)

    # Sparse CSR auto-grouping (groups=None)
    res_sc = fit_singlecell_cr2(
        csr, X, [0.0, 1.0], clusters=don, groups=None, mode="cell_csr", size_factors=np.ones(n_tot)
    )
    assert res_sc["groups_auto_inferred"] is True
    assert int(res_sc["fit"]["phi_group"].shape[1]) == 2
    tm_sc = res_sc["fit"]["testable"]
    assert abs(float(np.mean(res_sc["lfc_log2"][tm_sc]))) < 0.05
    assert float(np.mean(res_sc["p_comp"][tm_sc] <= 0.05)) <= 0.08
    assert int(np.sum(res_sc["q_comp"][tm_sc] <= 0.05)) == 0

    # Streaming cell-CR2 auto-grouping (groups_key=None)
    st = ChunkedCSRStream.from_csr(
        csr, {"donor_ids": don, "X": X, "log_offset": np.zeros(n_tot)}, chunk_cells=100
    )
    res_st = run_streaming_cell_cr2(
        st, [0.0, 1.0], log_offset_key="log_offset", groups_key=None,
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert res_st["groups_auto_inferred"] is True
    assert int(res_st["phi_group"].shape[1]) == 2
    tm_st = res_st["testable"]
    assert abs(float(np.mean(res_st["lfc_log2"][tm_st]))) < 0.05
    assert float(np.mean(res_st["p_comp"][tm_st] <= 0.05)) <= 0.08
    assert int(np.sum(res_st["q_comp"][tm_st] <= 0.05)) == 0

    # Explicit "pooled" opt-out restores legacy K=1 pooled dispersion
    res_sc_pool = fit_singlecell_cr2(
        csr[:60], X, [0.0, 1.0], clusters=don, groups="pooled", mode="cell_csr", size_factors=np.ones(n_tot)
    )
    st_pool = ChunkedCSRStream.from_csr(
        csr[:60], {"donor_ids": don, "X": X, "log_offset": np.zeros(n_tot)}, chunk_cells=100
    )
    res_st_pool = run_streaming_cell_cr2(
        st_pool, [0.0, 1.0], log_offset_key="log_offset", groups_key="pooled",
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert int(res_sc_pool["fit"]["phi_group"].shape[1]) == 1
    assert int(res_st_pool["phi_group"].shape[1]) == 1
    assert abs(float(np.mean(res_sc_pool["lfc_log2"]))) > 0.30
    assert abs(float(np.mean(res_st_pool["lfc_log2"]))) > 0.30


def test_c04_streaming_with_continuous_covariate_and_sheared_reparam() -> None:
    rng = np.random.default_rng(20260405)
    N = 200
    arm = np.array([0] * 100 + [1] * 100, dtype=np.float64)
    age = rng.normal(0.0, 1.0, size=N)
    X_cov = np.column_stack([np.ones(N), arm, age])
    X_shear = np.column_stack([np.ones(N), arm + 0.5 * age, age])
    Y = _sim_nb(rng, np.full((120, N), 25.0), np.where(arm[None, :] == 0, 0.05, 2.0))
    csr = _dense_to_csr(Y)
    don = np.arange(N)

    rd = fit_huber_nb_glm(Y, X_cov, np.zeros(N), [0.0, 1.0, 0.0], groups=None, use_sample_weights=False)
    r1 = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr, {"donor_ids": don, "X": X_cov, "log_offset": np.zeros(N)}, chunk_cells=50),
        [0.0, 1.0, 0.0], log_offset_key="log_offset", groups_key=None,
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    r2 = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr, {"donor_ids": don, "X": X_shear, "log_offset": np.zeros(N)}, chunk_cells=50),
        [0.0, 1.0, 0.0], log_offset_key="log_offset", groups_key=None,
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert int(r1["phi_group"].shape[1]) == 2
    assert int(r2["phi_group"].shape[1]) == 2
    assert float(np.max(np.abs(r1["lfc_log2"] - rd["lfc_log2"]))) < 1e-9
    assert float(np.max(np.abs(r1["lfc_log2"] - r2["lfc_log2"]))) < 1e-9
    assert abs(float(np.mean(r1["lfc_log2"]))) < 0.05


# ---------------------------------------------------------------------------
# 3. Carbon F-01 (C-05): Zero-row BH masking invariance across all sparse/streaming paths
# ---------------------------------------------------------------------------


def test_c05_zero_row_bh_invariance_sparse_and_streaming() -> None:
    rng = np.random.default_rng(20260505)
    don = np.repeat(np.arange(10), 20)
    arm = (don >= 5).astype(np.float64)
    N = don.size
    X = np.column_stack([np.ones(N), arm])
    mu = np.full((500, N), 20.0, dtype=np.float64)
    mu[:60, 100:] *= 2.0
    Y500 = _sim_nb(rng, mu, 0.25)
    Y5000 = np.vstack([Y500, np.zeros((4500, N), dtype=np.float64)])
    csr500 = _dense_to_csr(Y500)
    csr5000 = _dense_to_csr(Y5000)
    sf = np.ones(N, dtype=np.float64)

    # 1. fit_singlecell_cr2
    sc_500 = fit_singlecell_cr2(csr500, X, [0.0, 1.0], clusters=don, mode="cell_csr", size_factors=sf)
    sc_5000 = fit_singlecell_cr2(csr5000, X, [0.0, 1.0], clusters=don, mode="cell_csr", size_factors=sf)
    assert float(np.max(np.abs(sc_500["q_comp"] - sc_5000["q_comp"][:500]))) == 0.0
    assert float(np.max(np.abs(sc_500["q_scale"] - sc_5000["q_scale"][:500]))) == 0.0
    assert np.all(sc_5000["q_comp"][500:] == 1.0)
    assert np.all(sc_5000["q_scale"][500:] == 1.0)

    # 2. fit_singlecell_cr2_chunked
    ch_500 = fit_singlecell_cr2_chunked(csr500, X, [0.0, 1.0], clusters=don, chunk_size=300, size_factors=sf)
    ch_5000 = fit_singlecell_cr2_chunked(csr5000, X, [0.0, 1.0], clusters=don, chunk_size=300, size_factors=sf)
    assert float(np.max(np.abs(ch_500["q_comp"] - ch_5000["q_comp"][:500]))) == 0.0
    assert float(np.max(np.abs(ch_500["q_scale"] - ch_5000["q_scale"][:500]))) == 0.0

    # 3. run_streaming_cell_cr2
    st_500 = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr500, {"donor_ids": don, "X": X, "log_offset": np.zeros(N)}, chunk_cells=100),
        [0.0, 1.0], log_offset_key="log_offset", compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    st_5000 = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr5000, {"donor_ids": don, "X": X, "log_offset": np.zeros(N)}, chunk_cells=100),
        [0.0, 1.0], log_offset_key="log_offset", compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert float(np.max(np.abs(st_500["q_comp"] - st_5000["q_comp"][:500]))) == 0.0
    assert float(np.max(np.abs(st_500["q_scale"] - st_5000["q_scale"][:500]))) == 0.0

    # 4. run_streaming_pseudobulk_cr2
    pb_500 = run_streaming_pseudobulk_cr2(
        ChunkedCSRStream.from_csr(csr500, {"donor_ids": don, "X": X}, chunk_cells=100),
        [0.0, 1.0], norm_method="libsize", compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    pb_5000 = run_streaming_pseudobulk_cr2(
        ChunkedCSRStream.from_csr(csr5000, {"donor_ids": don, "X": X}, chunk_cells=100),
        [0.0, 1.0], norm_method="libsize", compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert float(np.max(np.abs(pb_500["q_comp"] - pb_5000["q_comp"][:500]))) == 0.0
    assert float(np.max(np.abs(pb_500["q_scale"] - pb_5000["q_scale"][:500]))) == 0.0

    # 5. fit_singlecell_moment_compressed_cr2
    cond_by_don = {p: float(p >= 5) for p in range(10)}
    libs_mc = np.full(N, 1000.0, dtype=np.float64)
    cm500 = _dense_to_csr(Y500.T)
    cm5000 = _dense_to_csr(Y5000.T)
    mc_500 = fit_singlecell_moment_compressed_cr2(
        [(cm500.indptr, cm500.indices, cm500.data, don, None, libs_mc)],
        n_genes=500, condition_by_donor=cond_by_don, n_lib_bins=1, norm_method="libsize",
    )
    mc_5000 = fit_singlecell_moment_compressed_cr2(
        [(cm5000.indptr, cm5000.indices, cm5000.data, don, None, libs_mc)],
        n_genes=5000, condition_by_donor=cond_by_don, n_lib_bins=1, norm_method="libsize",
    )
    assert float(np.max(np.abs(mc_500["q_comp"] - mc_5000["q_comp"][:500]))) == 0.0
    assert float(np.max(np.abs(mc_500["q_scale"] - mc_5000["q_scale"][:500]))) == 0.0


# ---------------------------------------------------------------------------
# 4. Carbon F-04: Multi-arm discrete dispersion grouping & max_groups=32 warning
# ---------------------------------------------------------------------------


def test_f04_three_arm_bystander_nine_arm_and_max_groups_warning() -> None:
    rng = np.random.default_rng(20260404)

    # 1. 3-arm null: Arm 0 & Arm 2 NB(25, 0.05), bystander Arm 1 NB(25, 2.5), c = [0, 0, 1]
    arm3 = np.repeat([0, 1, 2], 80)
    X3 = np.column_stack([np.ones(240), (arm3 == 1).astype(float), (arm3 == 2).astype(float)])
    phi3 = np.where(arm3 == 1, 2.5, 0.05)
    Y3 = _sim_nb(rng, np.full((300, 240), 25.0), phi3[None, :])

    r3_dense = fit_huber_nb_glm(Y3, X3, np.zeros(240), [0.0, 0.0, 1.0], groups=None)
    assert int(r3_dense["phi_group"].shape[1]) == 3
    assert abs(float(np.mean(r3_dense["lfc_log2"]))) < 0.05
    assert float(np.mean(r3_dense["p_raw"] <= 0.05)) <= 0.08

    r3_sc = fit_singlecell_cr2(
        _dense_to_csr(Y3), X3, [0.0, 0.0, 1.0], clusters=np.arange(240),
        groups=None, mode="cell_csr", size_factors=np.ones(240),
    )
    assert int(r3_sc["fit"]["phi_group"].shape[1]) == 3
    assert abs(float(np.mean(r3_sc["lfc_log2"]))) < 0.05
    assert float(np.mean(r3_sc["p_comp"] <= 0.05)) <= 0.08

    r3_st = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(_dense_to_csr(Y3), {"donor_ids": np.arange(240), "X": X3, "log_offset": np.zeros(240)}, chunk_cells=120),
        [0.0, 0.0, 1.0], log_offset_key="log_offset", groups_key=None,
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert int(r3_st["phi_group"].shape[1]) == 3
    assert abs(float(np.mean(r3_st["lfc_log2"]))) < 0.05
    assert float(np.mean(r3_st["p_comp"] <= 0.05)) <= 0.08

    # 2. 9-arm design (N=360) recovers K=9 cleanly (previously fell back to pooled at max_groups=8!)
    arm9 = np.repeat(np.arange(9), 40)
    X9 = np.column_stack([np.ones(360)] + [(arm9 == k).astype(float) for k in range(1, 9)])
    phi9 = np.where(arm9 == 8, 2.5, 0.05)
    Y9 = _sim_nb(rng, np.full((300, 360), 25.0), phi9[None, :])
    c9 = np.zeros(9, dtype=np.float64)
    c9[8] = 1.0
    r9 = fit_huber_nb_glm(Y9, X9, np.zeros(360), c9, groups=None)
    assert int(r9["phi_group"].shape[1]) == 9
    assert abs(float(np.mean(r9["lfc_log2"]))) < 0.05
    assert float(np.mean(r9["p_raw"] <= 0.05)) <= 0.08

    # 3. K=35 > max_groups=32 emits exactly 1 UserWarning (even with all-zero rows!) and falls back to pooled
    arm35 = np.repeat(np.arange(35), 4)
    X35 = np.column_stack([np.ones(140)] + [(arm35 == k).astype(float) for k in range(1, 35)])
    c35 = np.zeros(35, dtype=np.float64)
    c35[34] = 1.0
    Y35 = np.vstack([_sim_nb(rng, np.full((8, 140), 20.0), 0.2), np.zeros((4, 140))])
    with warnings.catch_warnings(record=True) as w_dense:
        warnings.simplefilter("always")
        r35 = fit_huber_nb_glm(Y35, X35, np.zeros(140), c35, groups=None)
    assert int(r35["phi_group"].shape[1]) == 1
    u_warns = [w for w in w_dense if issubclass(w.category, UserWarning) and "35" in str(w.message)]
    assert len(u_warns) == 1, f"Expected 1 UserWarning for K=35 > 32, got {len(u_warns)}"

    with warnings.catch_warnings(record=True) as w_st:
        warnings.simplefilter("always")
        r35_st = run_streaming_cell_cr2(
            ChunkedCSRStream.from_csr(_dense_to_csr(Y35), {"donor_ids": np.arange(140), "X": X35, "log_offset": np.zeros(140)}, chunk_cells=70),
            c35, log_offset_key="log_offset", groups_key=None,
            compute_spa=False, compute_el_spa=False, compute_exact=False,
        )
    assert int(r35_st["phi_group"].shape[1]) == 1
    u_warns_st = [w for w in w_st if issubclass(w.category, UserWarning) and "35" in str(w.message)]
    assert len(u_warns_st) == 1

    # Continuous covariate with N=140 must NOT emit max_groups warning
    x_cont = np.linspace(-2.0, 2.0, 140)
    X_cont = np.column_stack([np.ones(140), x_cont])
    with warnings.catch_warnings(record=True) as w_cont:
        warnings.simplefilter("always")
        g_cont = _infer_discrete_contrast_groups(X_cont, np.array([[0.0, 1.0]]))
    assert g_cont is None
    assert not any("max_groups" in str(w.message) for w in w_cont)


# ---------------------------------------------------------------------------
# 5. Astra C-02 partial + Carbon F-08: Strict /raw/var SoftLink & NPZ shard gene_ids
# ---------------------------------------------------------------------------


def test_c02_h5ad_raw_softlink_and_missing_raw_var_raises_keyerror(tmp_path: Path) -> None:
    h5p = tmp_path / "softlink_raw.h5ad"
    Y_h = np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [2.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    with h5py.File(h5p, "w") as f:
        f.create_dataset("X", data=Y_h)
        g_var = f.create_group("var")
        g_var.create_dataset("_index", data=np.array([b"VAR_0", b"VAR_1", b"VAR_2"]))
        g_raw = f.create_group("raw")
        g_raw.create_dataset("X", data=Y_h)
        g_lay = f.create_group("layers")
        g_lay["raw_direct"] = h5py.SoftLink("/raw/X")
        g_lay["raw_chained"] = h5py.SoftLink("/layers/raw_direct")
        g_raw["X_relative"] = h5py.SoftLink("X")

    # Direct raw/X AND every SoftLink alias MUST raise KeyError when /raw/var is missing (even with equal-width /var!)
    for xk in ("raw/X", "/raw/X", "layers/raw_direct", "layers/raw_chained", "raw/X_relative"):
        with pytest.raises(KeyError, match="/raw/var"):
            ChunkedCSRStream.from_h5ad(h5p, x_key=xk)

    # Explicit gene_ids succeeds cleanly on SoftLink -> /raw/X
    st_exp = ChunkedCSRStream.from_h5ad(h5p, x_key="layers/raw_chained", gene_ids=["R0", "R1", "R2"])
    assert st_exp.gene_ids == ("R0", "R1", "R2")

    # When /raw/var IS present, SoftLink -> /raw/X strictly binds /raw/var (NOT /var!)
    with h5py.File(h5p, "a") as f:
        g_rv = f["raw"].create_group("var")
        g_rv.create_dataset("_index", data=np.array([b"RAW_A", b"RAW_B", b"RAW_C"]))
    st_rv = ChunkedCSRStream.from_h5ad(h5p, x_key="layers/raw_chained")
    assert st_rv.gene_ids == ("RAW_A", "RAW_B", "RAW_C")


def test_f08_npz_shards_strict_gene_ids_consistency(tmp_path: Path) -> None:
    Y_g = np.array([[1.0, 0.0, 2.0, 3.0], [0.0, 4.0, 1.0, 0.0], [2.0, 1.0, 0.0, 5.0]], dtype=np.float64)
    csr = _dense_to_csr(Y_g)
    meta = {"donor_ids": np.array([0, 0, 1, 1])}

    # Case 1: Shard 0 carries gene_ids, shard 1 omits gene_ids -> ValueError
    d_omit = tmp_path / "omit_later"
    paths1 = write_csr_shards(csr, meta, d_omit, chunk_cells=2, gene_ids=["G0", "G1", "G2"])
    with np.load(paths1[1], allow_pickle=False) as s1:
        pay1 = {k: s1[k] for k in s1.files if k != "gene_ids"}
    np.savez(paths1[1], **pay1)
    with pytest.raises(ValueError, match="gene_ids"):
        ChunkedCSRStream.from_npz_shards(d_omit)

    # Case 2: Shard 0 omits gene_ids, shard 1 carries gene_ids -> ValueError
    d_first_omit = tmp_path / "omit_first"
    paths2 = write_csr_shards(csr, meta, d_first_omit, chunk_cells=2, gene_ids=["G0", "G1", "G2"])
    with np.load(paths2[0], allow_pickle=False) as s0:
        pay0 = {k: s0[k] for k in s0.files if k != "gene_ids"}
    np.savez(paths2[0], **pay0)
    with pytest.raises(ValueError, match="gene_ids"):
        ChunkedCSRStream.from_npz_shards(d_first_omit)

    # Case 3: Reordered gene_ids in shard 1 -> ValueError
    d_reord = tmp_path / "reordered"
    paths3 = write_csr_shards(csr, meta, d_reord, chunk_cells=2, gene_ids=["G0", "G1", "G2"])
    with np.load(paths3[1], allow_pickle=False) as s1:
        pay3 = {k: s1[k] for k in s1.files}
    pay3["gene_ids"] = np.array(["G0", "G2", "G1"], dtype=str)
    np.savez(paths3[1], **pay3)
    with pytest.raises(ValueError, match="gene_ids"):
        ChunkedCSRStream.from_npz_shards(d_reord)

    # Case 4: All shards omit gene_ids -> still allowed cleanly
    d_none = tmp_path / "none_all"
    write_csr_shards(csr, meta, d_none, chunk_cells=2, gene_ids=None)
    st_none = ChunkedCSRStream.from_npz_shards(d_none)
    assert st_none.gene_ids == ("gene_0", "gene_1", "gene_2")


# ---------------------------------------------------------------------------
# 6. Carbon F-09: Lowered studentized="auto" threshold in exact_perm_2arm_cr2
# ---------------------------------------------------------------------------


def test_f09_exact_perm_2arm_auto_studentizes_unequal_arms() -> None:
    rng = np.random.default_rng(20260909)
    arm = np.array([0] * 11 + [1] * 6, dtype=np.uint8)
    S = np.vstack([rng.normal(0.0, 1.0, (11, 500)), rng.normal(0.0, 4.0, (6, 500))])

    res_un = exact_perm_2arm_cr2(S, arm, studentized=False, max_perms=10000, seed=1)
    res_auto = exact_perm_2arm_cr2(S, arm, studentized="auto", max_perms=10000, seed=1)

    fpr_un = float(np.mean(res_un["p_exact"] <= 0.05))
    fpr_auto = float(np.mean(res_auto["p_exact"] <= 0.05))
    assert np.all(res_auto["studentized"])
    assert fpr_un > 0.12
    assert fpr_auto <= 0.08, f"Expected studentized='auto' FPR <= 0.08 on (11,6), got {fpr_auto:.4f}"

    # Verify threshold boundary: 7v6 studentizes, balanced 6v6 and tiny min_arm=2 stay unstudentized
    S_7v6 = rng.normal(0.0, 1.0, (13, 8))
    r_7v6 = exact_perm_2arm_cr2(S_7v6, np.array([0] * 7 + [1] * 6), studentized="auto")
    assert np.all(r_7v6["studentized"])

    S_6v6 = rng.normal(0.0, 1.0, (12, 8))
    r_6v6 = exact_perm_2arm_cr2(S_6v6, np.array([0] * 6 + [1] * 6), studentized="auto")
    assert np.all(~r_6v6["studentized"])

    S_5v2 = rng.normal(0.0, 1.0, (7, 8))
    r_5v2 = exact_perm_2arm_cr2(S_5v2, np.array([0] * 5 + [1] * 2), studentized="auto")
    assert np.all(~r_5v2["studentized"])


# ---------------------------------------------------------------------------
# 7. Zero-SciPy subprocess import check
# ---------------------------------------------------------------------------


def test_zero_scipy_imports_all_owned_modules() -> None:
    repo = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; sys.modules['scipy'] = None; "
        "import quickmaffs.huber_nb, quickmaffs.exact_inference, quickmaffs.streaming, quickmaffs.plugins.singlecell; "
        "assert sys.modules['scipy'] is None; print('OK')"
    )
    import quickmaffs as _qm
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(_qm.__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-SciPy import failed:\n{proc.stderr}"
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# 8. Codex Astra Read-Only QA Regression Catches
# ---------------------------------------------------------------------------


def test_codex_qa_2cell_unequal_weight_group_sb_parity() -> None:
    """2-cell group with Kish n_eff < 2.0 must still enter SB matching dense huber_nb."""
    rng = np.random.default_rng(7711)
    # Imbalanced clusters: P=6 donors across 2 arms -> cluster weights trigger,
    # while explicit group 2 has exactly 2 cells from one small and one large cluster (n_eff < 2).
    cl_sizes = [30, 10, 2, 30, 10, 2]
    donors = np.concatenate([np.full(sz, i, dtype=np.int64) for i, sz in enumerate(cl_sizes)])
    N = int(donors.size)
    arm = (donors >= 3).astype(np.float64)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])
    # Assign group 0 to arm 0, group 1 to arm 1, except 2 cells (one from donor 0, one from donor 2) -> group 2
    groups = arm.astype(np.int64).copy()
    groups[0] = 2
    groups[40] = 2  # donor 2 cell

    G = 24
    mu = np.exp(2.0 + rng.normal(0.0, 0.7, (G, 6))[:, donors])
    Y = _sim_nb(rng, mu, np.full((G, N), 0.4))
    log_off = np.zeros(N, dtype=np.float64)

    dense = fit_huber_nb_glm(
        Y, X, log_off, c,
        groups=groups, clusters=donors,
        eb_mode="matrix_eb", use_sample_weights=False, backend="python", fast_moments=False,
    )
    assert float(dense.get("cluster_rho", 0.0)) > 0.0

    csr = _dense_to_csr(Y)
    meta = {"X": X, "donor_ids": donors, "grp": groups, "log_off": log_off}
    for use_nat in (True, False):
        st = ChunkedCSRStream.from_csr(csr, meta, chunk_cells=25)
        res_s = run_streaming_cell_cr2(
            st, c,
            groups_key="grp", log_offset_key="log_off",
            eb_mode="matrix_eb", use_native=use_nat, fast_moments=False,
            compute_spa=False, compute_el_spa=False, compute_exact=False,
        )["fit"]
        assert float(np.max(np.abs(res_s["lfc_log2"] - dense["lfc_log2"]))) < 1e-9
        assert float(np.max(np.abs(res_s["se_log2"] - dense["se_log2"]))) < 1e-8
        assert float(np.max(np.abs(res_s["df_eff"] - dense["df_eff"]))) < 1e-8
        assert float(np.max(np.abs(res_s["p_raw"] - dense["p_raw"]))) < 1e-8


def test_codex_qa_29_expressed_plus_1_zero_unbiased_sf_invariance() -> None:
    """29 expressed genes + 1 finite zero row must NOT flip >=30 unbiased SF gate."""
    rng = np.random.default_rng(7712)
    donors = np.repeat(np.arange(8, dtype=np.int64), 10)
    N = int(donors.size)
    arm = (donors >= 4).astype(np.float64)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])

    G_expr = 29
    Y_expr = _sim_nb(rng, np.full((G_expr, N), 12.0), np.full((G_expr, N), 0.3))
    Y_pad = np.vstack([Y_expr, np.zeros((1, N), dtype=np.float64)])
    csr_e = _dense_to_csr(Y_expr)
    csr_p = _dense_to_csr(Y_pad)

    r_sc_e = fit_singlecell_cr2(csr_e, X, c, clusters=donors, mode="cell_csr", norm_method="unbiased")
    r_sc_p = fit_singlecell_cr2(csr_p, X, c, clusters=donors, mode="cell_csr", norm_method="unbiased")
    assert float(np.max(np.abs(r_sc_p["q_comp"][:G_expr] - r_sc_e["q_comp"]))) == 0.0
    assert float(np.max(np.abs(r_sc_p["q_scale"][:G_expr] - r_sc_e["q_scale"]))) == 0.0

    r_ch_e = fit_singlecell_cr2_chunked(csr_e, X, c, clusters=donors, chunk_size=15, norm_method="unbiased")
    r_ch_p = fit_singlecell_cr2_chunked(csr_p, X, c, clusters=donors, chunk_size=15, norm_method="unbiased")
    assert float(np.max(np.abs(r_ch_p["q_comp"][:G_expr] - r_ch_e["q_comp"]))) == 0.0
    assert float(np.max(np.abs(r_ch_p["q_scale"][:G_expr] - r_ch_e["q_scale"]))) == 0.0

    meta = {"X": X, "donor_ids": donors}
    r_st_e = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr_e, meta, chunk_cells=40), c,
        norm_method="unbiased", compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    r_st_p = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr_p, meta, chunk_cells=40), c,
        norm_method="unbiased", compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert float(np.max(np.abs(r_st_p["q_comp"][:G_expr] - r_st_e["q_comp"]))) == 0.0
    assert float(np.max(np.abs(r_st_p["q_scale"][:G_expr] - r_st_e["q_scale"]))) == 0.0


def test_codex_qa_duck_typed_csr_and_sample_weights_warning() -> None:
    """Non-subscriptable duck-typed CSR must work across all paths; weighted sw=True warns."""
    from types import SimpleNamespace
    from quickmaffs.plugins.singlecell import fit_huber_nb_csr_native

    rng = np.random.default_rng(7713)
    cl_sizes = [25, 2, 25, 2, 25, 2]
    donors = np.concatenate([np.full(sz, i, dtype=np.int64) for i, sz in enumerate(cl_sizes)])
    N = int(donors.size)
    arm = (donors >= 3).astype(np.float64)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])

    Y = np.vstack([
        _sim_nb(rng, np.exp(2.0 + rng.normal(0.0, 0.7, (12, 6))[:, donors]), np.full((12, N), 0.4)),
        np.zeros((4, N), dtype=np.float64),
    ])
    csr = _dense_to_csr(Y)
    duck = SimpleNamespace(
        data=csr.data, indices=csr.indices, indptr=csr.indptr, shape=csr.shape, dtype=csr.dtype
    )

    fit_nat = fit_huber_nb_csr_native(duck, X, np.zeros(N), c, clusters=donors)
    assert fit_nat["lfc_log2"].shape == (16,)
    assert np.all(~fit_nat["testable"][12:])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_sc = fit_singlecell_cr2(
            duck, X, c, clusters=donors, mode="cell_csr",
            use_sample_weights=True,
        )
    assert any("use_sample_weights=True is ignored" in str(w.message) for w in caught)
    assert res_sc["fit"]["lfc_log2"].shape == (16,)

    with warnings.catch_warnings(record=True) as caught_ch:
        warnings.simplefilter("always")
        res_ch = fit_singlecell_cr2_chunked(
            duck, X, c, clusters=donors, chunk_size=8, use_sample_weights=True,
        )
    assert any("use_sample_weights=True is ignored" in str(w.message) for w in caught_ch)
    assert res_ch["fit"]["lfc_log2"].shape == (16,)


def test_codex_qa_streaming_pooled_sentinel_and_h5ad_hardlink_x(tmp_path: Path) -> None:
    """groups_key='pooled' beats metadata col named 'pooled'; hardlinked /raw/X==/X respects x_key='X'."""
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(7714)
    N = 60
    arm = np.array([0] * 30 + [1] * 30, dtype=np.float64)
    X = np.column_stack([np.ones(N), arm])
    c = np.array([0.0, 1.0])
    Y = _sim_nb(rng, np.full((8, N), 15.0), np.where(arm[None, :] < 0.5, 0.1, 1.5))
    csr = _dense_to_csr(Y)
    # Include a metadata column literally named "pooled" with 2 distinct values
    meta = {"X": X, "donor_ids": np.arange(N), "pooled": arm.astype(np.int64)}
    res = run_streaming_cell_cr2(
        ChunkedCSRStream.from_csr(csr, meta, chunk_cells=30), c,
        groups_key="pooled",
        compute_spa=False, compute_el_spa=False, compute_exact=False,
    )
    assert res["fit"]["phi_group"].shape[1] == 1

    # HDF5 file where /raw/X is a hardlink to /X and /raw/var is absent -> explicit x_key="X" reads /var
    h5_path = tmp_path / "hardlink_x.h5ad"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("X", data=np.ones((4, 3), dtype=np.float64))
        g_raw = f.create_group("raw")
        g_raw["X"] = f["X"]  # hardlink to /X; no /raw/var!
        g_var = f.create_group("var")
        g_var.create_dataset("_index", data=np.array([b"VAR0", b"VAR1", b"VAR2"]))
    st = ChunkedCSRStream.from_h5ad(h5_path, x_key="X", chunk_cells=2)
    assert st.gene_ids == ("VAR0", "VAR1", "VAR2")


def test_codex_qa_perturbed_35_arm_emits_warning() -> None:
    """35 discrete arms with tiny <=4e-8 row jitter inside tol=1e-7 must still warn when K>32."""
    n_arms = 35
    per_arm = 3
    N = n_arms * per_arm
    arm_id = np.repeat(np.arange(n_arms), per_arm)
    X = np.zeros((N, n_arms), dtype=np.float64)
    X[:, 0] = 1.0
    for j in range(1, n_arms):
        X[arm_id == j, j] = 1.0
    # Add sub-tol jitter [0, 2e-8, 4e-8] to each arm triple so raw unique buckets exceed 35+64=99
    jitter = np.tile(np.array([0.0, 2e-8, 4e-8]), n_arms)
    X[:, 1] += jitter
    c = np.zeros((1, n_arms), dtype=np.float64)
    c[0, 1] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grp, auto_used, _ = _resolve_groups_arg(None, X, c, 2.5)
    assert grp is None and (not auto_used)
    assert any("max_groups=32" in str(w.message) for w in caught)


def test_weighted_streaming_native_gt_256_donors_parity() -> None:
    """Cohorts with >256 imbalanced donors (e.g. Perez lupus P=261) must use native C++17
    streaming dispersion accumulators rather than falling back to slow Python IRLS."""
    rng = np.random.default_rng(7715)
    P = 264
    sizes = [12] * 4 + [2] * (P - 4)
    donors = np.concatenate([np.full(sz, i, dtype=np.int64) for i, sz in enumerate(sizes)])
    N = int(donors.size)
    arm = (donors >= P // 2).astype(np.float64)
    X = np.column_stack([np.ones(N, dtype=np.float64), arm])
    c = np.array([0.0, 1.0], dtype=np.float64)
    G = 3
    re = rng.normal(0.0, 0.7, size=(G, P))
    Y = _sim_nb(rng, 10.0 * np.exp(re[:, donors]), np.full((G, N), 0.35))
    csr = _dense_to_csr(Y)
    meta = {"X": X, "donor_ids": donors, "log_off": np.zeros(N, dtype=np.float64)}

    for disp_m in ("mom", "huber"):
        res_nat = run_streaming_cell_cr2(
            ChunkedCSRStream.from_csr(csr, meta, chunk_cells=200),
            c,
            log_offset_key="log_off",
            disp_method=disp_m,
            eb_mode="upward_safe",
            fast_moments=False,
            use_native=True,
            compute_spa=False,
            compute_el_spa=False,
            compute_exact=False,
        )
        res_py = run_streaming_cell_cr2(
            ChunkedCSRStream.from_csr(csr, meta, chunk_cells=200),
            c,
            log_offset_key="log_off",
            disp_method=disp_m,
            eb_mode="upward_safe",
            fast_moments=False,
            use_native=False,
            compute_spa=False,
            compute_el_spa=False,
            compute_exact=False,
        )
        assert float(res_nat.get("cluster_rho", 0.0)) > 0.15
        assert float(np.max(np.abs(res_nat["lfc_log2"] - res_py["lfc_log2"]))) < 1e-10
        assert float(np.max(np.abs(res_nat["se_comp_log2"] - res_py["se_comp_log2"]))) < 1e-10
        assert float(np.max(np.abs(res_nat["p_comp"] - res_py["p_comp"]))) < 1e-10

