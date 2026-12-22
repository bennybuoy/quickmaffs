"""Regression tests locking the 6 pre-launch polish fixes surfaced by blind multi-model audits."""
from __future__ import annotations

import warnings
import numpy as np
import pytest

import quickmaffs
from quickmaffs import (
    SparseCSC,
    SparseCSR,
    audit_spatial_negative_controls,
    format_receipt_markdown,
    generate_spatial_gene_receipt,
    generate_spatial_lr_receipt,
    run_de,
    run_spatial_gradient_cr2,
    run_spatial_lr_niche_cr2,
    run_spatial_multidf_spectral_cr2,
    summarize_spatial_border_peaks,
)


def _make_synthetic_spatial(n_donors: int = 4, spots_per_donor: int = 48, n_genes: int = 8):
    rng = np.random.default_rng(20261221)
    coords_list, donors_list, sec_list, tgt_list, area_list = [], [], [], [], []
    for d in range(n_donors):
        x = rng.uniform(-60.0, 60.0, size=spots_per_donor)
        y = rng.uniform(-40.0, 40.0, size=spots_per_donor)
        coords_list.append(np.column_stack([x, y]))
        donors_list.extend([f"D{d}"] * spots_per_donor)
        sec_list.extend([f"D{d}_S1"] * spots_per_donor)
        tgt_list.append(x >= 0.0)
        area_list.append(rng.uniform(80.0, 140.0, size=spots_per_donor))
    coords = np.vstack(coords_list)
    donors = np.array(donors_list, dtype=object)
    sections = np.array(sec_list, dtype=object)
    is_target = np.concatenate(tgt_list)
    area = np.concatenate(area_list)
    N = coords.shape[0]
    counts = rng.poisson(6.0, size=(n_genes, N)).astype(np.float64)
    # Gene 0: strong positive tumour gradient; Gene 1: border-wall peak near x=0
    counts[0] = rng.poisson(np.exp(1.8 + 1.0 * np.tanh(coords[:, 0] / 25.0)))
    counts[1] = rng.poisson(np.exp(1.4 + 1.4 * np.exp(-0.5 * (coords[:, 0] / 12.0) ** 2)))
    genes = [f"G{i}" for i in range(n_genes)]
    return counts, genes, coords, donors, sections, is_target, area


def test_public_sparse_csr_csc_roundtrip_and_validation():
    dense = np.array([[0.0, 3.0, 0.0], [1.0, 0.0, 4.0]], dtype=np.float64)
    indptr = np.array([0, 1, 3], dtype=np.int64)
    indices = np.array([1, 0, 2], dtype=np.int32)
    data = np.array([3.0, 1.0, 4.0], dtype=np.float64)
    csr = SparseCSR(data, indices, indptr, dense.shape)
    assert csr.format == "csr"
    assert csr.nnz == 3
    csc = csr.tocsc()
    assert isinstance(csc, SparseCSC)
    assert csc.format == "csc"
    csr2 = csc.tocsr()
    assert np.array_equal(csr2.indptr, csr.indptr)
    assert np.array_equal(csr2.indices, csr.indices)
    assert np.array_equal(csr2.data, csr.data)
    # Transpose produces CSC then CSR of transposed shape
    csr_t = csr.T.tocsr()
    assert csr_t.shape == (3, 2)
    with pytest.raises(ValueError, match="indptr length"):
        SparseCSR(data, indices, np.array([0, 1], dtype=np.int64), (2, 3))
    with pytest.raises(ValueError, match="equal length"):
        SparseCSR(data[:2], indices, indptr, (2, 3))
    with pytest.raises(ValueError, match="non-decreasing"):
        SparseCSR(data, indices, np.array([0, 3, 2], dtype=np.int64), (2, 3))
    with pytest.raises(ValueError, match="column indices"):
        SparseCSR(data, np.array([-1, 0, 2], dtype=np.int32), indptr, (2, 3))


def test_spatial_receipt_df_footnote_uses_within_section_not_eb():
    counts, genes, coords, donors, sections, is_target, area = _make_synthetic_spatial()
    domains = np.where(is_target, "T", "R")
    res = run_spatial_gradient_cr2(
        counts,
        coords,
        donor_ids=donors,
        domain_labels=domains,
        target_domain="T",
        reference_domain="R",
        section_ids=sections,
        gene_names=genes,
        decay_scale=25.0,
        background_covariate=area,
    )
    rec = generate_spatial_gene_receipt(res, feature="G0")
    md = format_receipt_markdown(rec)
    assert "across-feature empirical Bayes df moderation" not in md
    if rec.df > max(rec.n_donors - 1, 0) + 1e-6:
        assert "within-section spatial residual df" in md


def test_spatial_lr_receipt_accepts_pair_or_feature_alias():
    counts, genes, coords, donors, sections, is_target, area = _make_synthetic_spatial()
    domains = np.where(is_target, "T", "R")
    res_lr = run_spatial_lr_niche_cr2(
        counts,
        coords,
        donor_ids=donors,
        gene_names=genes,
        lr_pairs=[("G0", "G1")],
        domain_labels=domains,
        target_domain="T",
        reference_domain="R",
        section_ids=sections,
        decay_scale=25.0,
    )
    r_pair = generate_spatial_lr_receipt(res_lr, pair="G0->G1")
    r_feat = generate_spatial_lr_receipt(res_lr, feature="G0->G1")
    assert r_pair.feature_id == r_feat.feature_id == "G0->G1"
    assert r_pair.p_exact == r_feat.p_exact
    with pytest.raises(ValueError, match="not both"):
        generate_spatial_lr_receipt(res_lr, pair="G0->G1", feature="G0->G1")


def test_summarize_spatial_border_peaks_decay_scale_dict_section_ids_and_error():
    counts, genes, coords, donors, sections, is_target, area = _make_synthetic_spatial()
    domains = np.where(is_target, "T", "R")
    res_m = run_spatial_multidf_spectral_cr2(
        counts,
        coords,
        donor_ids=donors,
        domain_labels=domains,
        target_domain="T",
        reference_domain="R",
        section_ids=sections,
        gene_names=genes,
        decay_scale=25.0,
        spline_df=3,
    )
    sdist = res_m["signed_distance"]
    # Keyed by donor_ids works directly
    donor_map = {f"D{i}": 25.0 for i in range(4)}
    pk_d = summarize_spatial_border_peaks(res_m, counts, donors, sdist, decay_scale=donor_map)
    assert "G1" in pk_d
    # Keyed by section_ids works when section_ids is passed
    sec_map = {f"D{i}_S1": 25.0 for i in range(4)}
    pk_s = summarize_spatial_border_peaks(
        res_m, counts, donors, sdist, decay_scale=sec_map, section_ids=sections
    )
    assert pk_s["G1"]["med_peak_d"] == pk_d["G1"]["med_peak_d"]
    # NaN section decay scale raises ValueError
    sec_nan = dict(sec_map)
    sec_nan["D0_S1"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        summarize_spatial_border_peaks(
            res_m, counts, donors, sdist, decay_scale=sec_nan, section_ids=sections
        )
    # Missing donor key without section_ids gives clear KeyError
    with pytest.raises(KeyError, match="donor_ids"):
        summarize_spatial_border_peaks(res_m, counts, donors, sdist, decay_scale=sec_map)


def test_audit_spatial_negative_controls_catches_global_uniform_probe_blowup():
    rng = np.random.default_rng(12345)
    n_bio, n_neg, N = 20, 6, 400
    G = n_bio + n_neg
    counts = np.zeros((G, N), dtype=np.float64)
    counts[:n_bio] = rng.poisson(10.0, size=(n_bio, N))
    # Normal low negative probes (~0.5 counts/cell)
    counts[n_bio:] = rng.poisson(0.5, size=(n_neg, N))
    donors = np.array([f"D{i // 100}" for i in range(N)], dtype=object)
    is_target = np.tile([True, False], N // 2)
    area = rng.uniform(90.0, 110.0, size=N)
    # Inject a uniform NegPrb blowup in D0 and D1 (~8% of library, uniform across target & ref!)
    blowup_mask = np.isin(donors, ["D0", "D1"])
    counts[n_bio, blowup_mask] = rng.poisson(18.0, size=int(np.sum(blowup_mask)))
    genes = [f"Bio{i}" for i in range(n_bio)] + [f"NegPrb{j}" for j in range(n_neg)]
    neg_mask = np.array([g.startswith("NegPrb") for g in genes], dtype=bool)

    audit = audit_spatial_negative_controls(
        counts, genes, neg_mask, is_target, donors, area
    )
    # Uniform blowup does not trigger compartment enrichment, but DOES trigger global spike!
    assert audit["n_flagged_compartment_enriched"] == 0
    assert audit["n_flagged_global_spikes"] == 1
    spike = audit["flagged_global_spikes"][0]
    assert spike["feature"] == "NegPrb0"
    assert spike["max_donor_library_share"] > 0.05
    assert "library_share" in spike["reasons"]
    assert "median_probe_excess" in spike["reasons"]

    # Duplicate CSR entries must accumulate rather than overwrite
    dup_indptr = np.array([0, 1, 2, 4], dtype=np.int64)
    dup_indices = np.array([0, 1, 0, 0], dtype=np.int32)
    dup_data = np.array([10.0, 10.0, 40.0, 40.0], dtype=np.float64)
    dup_csr = SparseCSR(dup_data, dup_indices, dup_indptr, (3, 2))
    dup_audit = audit_spatial_negative_controls(
        dup_csr,
        ["Bio0", "Bio1", "NegDup"],
        np.array([False, False, True]),
        np.array([True, False]),
        np.array(["D0", "D0"]),
        np.array([100.0, 100.0]),
        min_donor_counts=50,
    )
    assert dup_audit["n_flagged_global_spikes"] == 1
    assert dup_audit["flagged_global_spikes"][0]["total_counts"] == 80


def test_hodge_modal_ambiguity_emits_user_warning():
    rng = np.random.default_rng(77)
    G, N = 200, 12
    X = np.column_stack([np.ones(N), np.array([0] * 6 + [1] * 6, dtype=np.float64)])
    mu = np.full((G, N), 80.0)
    # 50% of genes shifted by +3 log2 -> triggers modal_ambiguous widening
    mu[:100, 6:] *= 8.0
    counts = rng.poisson(mu).astype(np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_de(
            counts, X, contrast=np.array([0.0, 1.0]),
            norm_method="hodge", gamma_scale=0.25,
        )
    assert res["hodge_gauge"]["stage_b"]["modal_ambiguous"] is True
    assert any(
        issubclass(w.category, UserWarning) and "modal ambiguity" in str(w.message)
        for w in caught
    )


def test_two_arm_receipt_large_p_completes_fast_and_verifies():
    import time
    from quickmaffs import DonorEvidence, generate_feature_receipt, verify_receipt_replay

    rng = np.random.default_rng(42)
    # 18 vs 62 unbalanced two-arm (exact TCGA-UVM splicing shape)
    scores_80 = np.concatenate([rng.normal(2.2, 0.8, 18), rng.normal(0.0, 0.8, 62)])
    arms_80 = np.array([1] * 18 + [0] * 62, dtype=np.int64)
    ev_80 = DonorEvidence.from_scores(
        scores_80,
        donor_ids=[f"P{i}" for i in range(80)],
        feature_ids=["JX_TOP"],
        arm_labels=arms_80,
        design_type="two_arm",
    )
    t0 = time.perf_counter()
    rec_80 = generate_feature_receipt(ev_80, feature=0, max_flips=131072, seed=0)
    dt_80 = time.perf_counter() - t0
    assert dt_80 < 20.0, f"80-donor two-arm receipt took {dt_80:.2f}s (regression)"
    ver_80 = verify_receipt_replay(rec_80, verify_r=False)
    assert ver_80["verified"] is True

    # 20 vs 20 balanced two-arm (exact Perturb-seq control contrast shape; LOO drops to 19 vs 20)
    scores_40 = rng.normal(0.0, 1.0, 40)
    arms_40 = np.array([1] * 20 + [0] * 20, dtype=np.int64)
    ev_40 = DonorEvidence.from_scores(
        scores_40,
        donor_ids=[f"G{i}" for i in range(40)],
        feature_ids=["CTRL_GENE"],
        arm_labels=arms_40,
        design_type="two_arm",
    )
    t1 = time.perf_counter()
    rec_40 = generate_feature_receipt(ev_40, feature=0, max_flips=131072, seed=0)
    dt_40 = time.perf_counter() - t1
    assert dt_40 < 20.0, f"40-guide two-arm receipt took {dt_40:.2f}s (regression)"
    ver_40 = verify_receipt_replay(rec_40, verify_r=False)
    assert ver_40["verified"] is True


def test_confined_normal_guard_handles_pandas3_string_dtype():
    pd = pytest.importorskip("pandas")
    is_t = np.array([True, True, False, False, True, False])
    s_batch = pd.Series(["BH", "E9", "BH", None, "A7", "BH"], dtype="string")
    res_s = quickmaffs.confined_normal_guard(is_t, s_batch)
    res_v = quickmaffs.confined_normal_guard(is_t, s_batch.values)
    assert res_s["n_batches"] == 3
    assert res_s["overlap_batches"] == 1
    assert res_v["n_batches"] == res_s["n_batches"]


def test_run_oncology_de_forwards_max_iter_tol_n_threads():
    rng = np.random.default_rng(101)
    G, N = 40, 12
    is_t = np.array([False] * 6 + [True] * 6, dtype=bool)
    X = np.column_stack([np.ones(N), is_t.astype(np.float64)])
    Y = rng.poisson(50.0, size=(G, N)).astype(np.float64)
    res = quickmaffs.run_oncology_de(
        Y, X, np.array([0.0, 1.0]), is_t, max_iter=80, tol=1e-6, n_threads=1
    )
    assert res["testable"].shape == (G,)
    assert int(np.sum(res["testable"])) == G


def test_streaming_h5ad_legacy_categories_and_noncount_x_warning(tmp_path):
    h5py = pytest.importorskip("h5py")
    h5p = tmp_path / "legacy_cat.h5ad"
    with h5py.File(h5p, "w") as f:
        # Float/negative scaled /X alongside integer /raw/X
        f.create_dataset("X", data=np.array([[-1.5, 2.3], [0.4, -0.8], [1.1, 0.2], [-0.2, 0.9]], dtype=np.float32))
        raw = f.create_group("raw")
        raw.create_dataset("X", data=np.array([[10, 0], [5, 2], [0, 8], [3, 4]], dtype=np.float32))
        rvar = raw.create_group("var")
        rvar.create_dataset("_index", data=np.array([b"G0", b"G1"]))
        var = f.create_group("var")
        var.create_dataset("_index", data=np.array([b"G0", b"G1"]))
        obs = f.create_group("obs")
        obs.create_dataset("_index", data=np.array([b"c0", b"c1", b"c2", b"c3"]))
        cats_grp = obs.create_group("__categories")
        cat_ds = cats_grp.create_dataset("disease", data=np.array([b"normal", b"SLE"]))
        code_ds = obs.create_dataset("disease", data=np.array([0, 1, -1, 1], dtype=np.int8))
        code_ds.attrs["categories"] = cat_ds.ref

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream_x = quickmaffs.ChunkedCSRStream.from_h5ad(h5p, x_key="X", obs_cols=["disease"])
    assert any("x_key='raw/X'" in str(w.message) for w in caught)

    stream_raw = quickmaffs.ChunkedCSRStream.from_h5ad(h5p, x_key="raw/X", obs_cols=["disease"])
    chunks = list(stream_raw)
    assert len(chunks) == 1
    dis = chunks[0][1]["disease"]
    assert list(dis) == ["normal", "SLE", None, "SLE"]

    # String-typed category attr equal to column name must resolve to __categories/<col>, not self
    h5p2 = tmp_path / "legacy_cat_str.h5ad"
    with h5py.File(h5p2, "w") as f:
        f.create_dataset("X", data=np.array([[10, 0], [5, 2], [0, 8], [3, 4]], dtype=np.float32))
        var = f.create_group("var")
        var.create_dataset("_index", data=np.array([b"G0", b"G1"]))
        obs = f.create_group("obs")
        obs.create_dataset("_index", data=np.array([b"c0", b"c1", b"c2", b"c3"]))
        cats_grp = obs.create_group("__categories")
        cats_grp.create_dataset("disease", data=np.array([b"normal", b"SLE"]))
        code_ds = obs.create_dataset("disease", data=np.array([0, 1, -1, 1], dtype=np.int8))
        code_ds.attrs["categories"] = "disease"
    s2 = quickmaffs.ChunkedCSRStream.from_h5ad(h5p2, x_key="X", obs_cols=["disease"])
    assert list(list(s2)[0][1]["disease"]) == ["normal", "SLE", None, "SLE"]


def test_longitudinal_untestable_se_is_nan_and_proteomics_exports():
    # Top-level exports added from blind POC 4 & POC 7 audit
    assert callable(quickmaffs.run_tmt_plex_proteomics)
    assert callable(quickmaffs.aggregate_pseudobulk)

    # run_proteomics_dataframe(mnar=False) exposes testable matching valid_protein
    rng = np.random.default_rng(202)
    N = 12
    Y = rng.normal(0.0, 1.0, size=(10, N))
    des = {
        "arm": np.array(["ctrl"] * 6 + ["case"] * 6, dtype=object),
        "plex": np.array(["P1", "P2", "P3"] * 4, dtype=object),
    }
    res_p = quickmaffs.run_proteomics_dataframe(
        Y, des, "~ arm", contrast=("arm", "case", "ctrl"), cluster_col="plex", mnar=False
    )
    assert "testable" in res_p
    assert np.array_equal(res_p["testable"], res_p["valid_protein"])

    # Neutralized longitudinal survival emits NaN SEs (never 1e6 sentinel)
    res_l = quickmaffs.run_longitudinal_survival_cr2(
        patient_ids=np.array(["P0", "P1"]),
        obs_times=np.array([0.0, 0.0]),
        obs_values=np.array([[1.0, 2.0]]),
        surv_patient_ids=np.array(["P0", "P1"]),
        time=np.array([0.5, 0.5]),
        status=np.array([1, 0]),
        landmark_time=1.0,
        hospitals=None,
    )
    assert np.all(np.isnan(res_l["se_level"]))
    assert np.all(np.isnan(res_l["se_slope_given_level"]))
    assert np.all(np.isnan(res_l["se_level_given_slope"]))


def test_multiome_orientation_error_hints_features_by_cells():
    rna = SparseCSR(
        np.array([1.0, 2.0]), np.array([0, 1], dtype=np.int32),
        np.array([0, 1, 2, 2], dtype=np.int64), (3, 2),
    )
    atac = SparseCSR(
        np.array([1.0, 2.0]), np.array([0, 2], dtype=np.int32),
        np.array([0, 1, 2, 2], dtype=np.int64), (3, 4),
    )
    with pytest.raises(ValueError, match=r"\(features, cells\)"):
        quickmaffs.run_multiome_peak_gene_cr2(
            rna, atac,
            donor_ids=np.array(["D1", "D2"]),
            cell_states=np.array(["T", "B"]),
            gene_chrom=np.array(["chr1", "chr1", "chr1"]),
            gene_tss=np.array([1000, 2000, 3000]),
            peak_chrom=np.array(["chr1", "chr1", "chr1"]),
            peak_start=np.array([1050, 2050, 3050]),
            peak_end=np.array([1150, 2150, 3150]),
            peak_gc=np.array([0.45, 0.50, 0.55]),
        )


def test_codex_postfix_loo_validation_welch_parity_legacy_h5ad_and_joint_cov(tmp_path):
    h5py = pytest.importorskip("h5py")
    from quickmaffs import leave_one_donor_out

    # 1. leave_one_donor_out validates max_flips, seed, backend even on analytical fallback
    rng = np.random.default_rng(7)
    s_big = rng.normal(0.0, 1.0, (24, 1))
    arms_big = np.array([1] * 10 + [0] * 14, dtype=np.int64)
    with pytest.raises(ValueError, match="max_flips"):
        leave_one_donor_out(s_big, arm_labels=arms_big, max_flips=0)
    with pytest.raises(ValueError, match="seed"):
        leave_one_donor_out(s_big, arm_labels=arms_big, seed=-1)
    with pytest.raises(ValueError, match="backend"):
        leave_one_donor_out(s_big, arm_labels=arms_big, backend="invalid_xyz")

    # 2. studentized=True raises ValueError on singleton post-LOO arm even when comb > max_flips or method='param'
    s_sing = np.array([[1.0], [2.0], [0.1], [0.2], [0.3], [0.4], [0.5], [0.6]])
    arms_sing = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="studentized=True"):
        leave_one_donor_out(s_sing, arm_labels=arms_sing, studentized=True, max_flips=1)
    with pytest.raises(ValueError, match="studentized=True"):
        leave_one_donor_out(s_sing, arm_labels=arms_sing, studentized=True, method="param")

    # 3. Studentized permutation LOO loo_se and loo_stat match analytical Welch regardless of max_flips
    #    and tiny positive variance stays finite (loo_stat == loo_t_sum / loo_se)
    s_unbal = np.array([[10.0], [11.0], [12.0], [13.0], [0.0], [0.1], [0.2], [0.3], [0.4], [0.5]])
    arms_unbal = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    r_ex = leave_one_donor_out(s_unbal, arm_labels=arms_unbal, studentized=True, max_flips=100000)
    r_an = leave_one_donor_out(s_unbal, arm_labels=arms_unbal, studentized=True, max_flips=1)
    np.testing.assert_allclose(r_ex["loo_se"], r_an["loo_se"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_ex["loo_stat"], r_an["loo_stat"], rtol=1e-12, atol=1e-12)
    s_tiny = np.array([[1.0], [1.0], [1.0], [1.0], [0.0], [0.0], [0.0], [0.0], [0.0], [2.0**-45]])
    r_tiny = leave_one_donor_out(s_tiny, arm_labels=arms_unbal, studentized=True, max_flips=1)
    assert np.isfinite(r_tiny["loo_stat"][0, 0]) and r_tiny["loo_se"][0, 0] > 0.0
    np.testing.assert_allclose(
        r_tiny["loo_stat"][0, 0], r_tiny["loo_t_sum"][0, 0] / r_tiny["loo_se"][0, 0], rtol=1e-12
    )

    # 4. run_streaming_h5ad decodes legacy AnnData <= 0.7 /obs/__categories named contrasts
    h5p = tmp_path / "legacy_run_streaming.h5ad"
    n_cells, n_genes = 160, 8
    donors_c = np.repeat(np.arange(8, dtype=np.int8), 20)
    dis_c = (donors_c >= 4).astype(np.int8)
    counts = rng.poisson(6.0, size=(n_cells, n_genes)).astype(np.float32)
    counts[dis_c == 1, 0] = rng.poisson(24.0, size=int(np.sum(dis_c == 1))).astype(np.float32)
    rows_l, cols_l = np.nonzero(counts)
    data_l = counts[rows_l, cols_l]
    indptr_l = np.zeros(n_cells + 1, dtype=np.int64)
    np.add.at(indptr_l[1:], rows_l, 1)
    np.cumsum(indptr_l, out=indptr_l)
    with h5py.File(h5p, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array([n_cells, n_genes], dtype=np.int64)
        xg.create_dataset("data", data=data_l)
        xg.create_dataset("indices", data=cols_l.astype(np.int32))
        xg.create_dataset("indptr", data=indptr_l)
        obs = f.create_group("obs")
        cats = obs.create_group("__categories")
        c_dis = cats.create_dataset("disease", data=np.array([b"healthy", b"lupus"]))
        c_don = cats.create_dataset("donor", data=np.array([f"D{i}".encode() for i in range(8)]))
        d_dis = obs.create_dataset("disease", data=dis_c)
        d_dis.attrs["categories"] = c_dis.ref
        d_don = obs.create_dataset("donor", data=donors_c)
        d_don.attrs["categories"] = c_don.ref
        var = f.create_group("var")
        var.create_dataset("_index", data=np.array([f"G{i}".encode() for i in range(n_genes)]))
    res_h5 = quickmaffs.run_streaming_h5ad(
        h5p,
        "~ disease + (1 | donor)",
        contrast=("disease", "lupus", "healthy"),
        mode="pseudobulk",
        chunk_cells=64,
        gamma_scale=0.0,
    )
    assert float(res_h5["lfc_log2"][0]) > 1.0

    # 5. run_proteomics_dataframe(mnar=False) marks non-converged proteins testable=False
    Y_p = rng.normal(20.0, 2.0, (12, 16))
    Y_p[0, :8] += 50.0  # extreme spike so max_iter=1 does not converge
    meta_p = {"group": ["A"] * 8 + ["B"] * 8, "plex": [f"P{i % 4}" for i in range(16)]}
    res_p = quickmaffs.run_proteomics_dataframe(
        Y_p, meta_p, "~ group + (1 | plex)", ("group", "B", "A"),
        mnar=False, max_iter=1, tol=1e-12, return_evidence=False,
    )
    assert np.all(res_p["testable"] <= res_p["converged"])

    # 6. Clustered longitudinal joint covariance uses NaN (never 1e12) on inactive joint rows
    pids = [f"P{i}" for i in range(30)]
    hosps = [f"H{i % 3}" for i in range(30)]
    obs_p = np.repeat(pids, 2)
    obs_t = np.tile(np.array([0.0, 0.5]), 30)
    # Feature 0 varies in level & slope; Feature 1 is constant (inactive joint 2-df)
    y_obs = np.vstack([rng.normal(0.0, 1.0, 60), np.zeros(60)])
    surv_t = rng.uniform(1.2, 4.0, 30)
    surv_st = np.array([1 if i % 2 == 0 else 0 for i in range(30)], dtype=np.int64)
    res_jc = quickmaffs.run_longitudinal_survival_cr2(
        patient_ids=obs_p,
        obs_times=obs_t,
        obs_values=y_obs,
        surv_patient_ids=pids,
        time=surv_t,
        status=surv_st,
        landmark_time=1.0,
        hospitals=hosps,
    )
    assert not bool(res_jc["joint_2df_active"][1])
    assert np.all(np.isnan(res_jc["V_cr2_joint_std"][1]))
    assert np.all(np.isnan(res_jc["V_post_joint_std"][1]))


def test_wave3_zero_scipy_everywhere_and_pure_python_hypergeom():
    import pathlib
    import re
    from unittest import mock

    pkg_root = pathlib.Path(quickmaffs.__file__).resolve().parent
    offenders = []
    for pyf in pkg_root.rglob("*.py"):
        txt = pyf.read_text(encoding="utf-8")
        if re.search(r"^\s*(from\s+scipy\b|import\s+scipy\b)", txt, re.M):
            offenders.append(str(pyf))
    assert offenders == [], f"Unexpected scipy imports in quickmaffs/: {offenders}"

    # Pure-Python hypergeom fallback in detect_subpopulation_drivers works without native core
    rng = np.random.default_rng(11)
    Y_cnt = rng.poisson(20.0, (10, 30)).astype(np.float64)
    Y_cnt[0, :6] += 400.0
    sf = np.ones(30, dtype=np.float64)
    case_m = np.array([True] * 20 + [False] * 10)
    lfc_r = np.zeros(10, dtype=np.float64)
    res_nat = quickmaffs.detect_subpopulation_drivers(Y_cnt, sf, case_m, ~case_m, lfc_r)
    with mock.patch("quickmaffs.inference.has_core_symbol", return_value=False):
        res_py = quickmaffs.detect_subpopulation_drivers(Y_cnt, sf, case_m, ~case_m, lfc_r)
    np.testing.assert_allclose(res_py["tail_p"], res_nat["tail_p"], rtol=1e-12, atol=1e-12)


def test_wave3_proteomics_tie_floor_guard_fast_evidence_and_receipt():
    import time

    rng = np.random.default_rng(42)
    N = 96
    arm = np.array([1] * 32 + [0] * 64, dtype=np.float64)
    X = np.column_stack([np.ones(N), arm, rng.normal(0.0, 1.0, N)])
    c = np.array([0.0, 1.0, 0.0])
    Y = rng.normal(8.0, 1.0, (120, N))
    # First 15 rows: >=85% exact 0.0 (pre-logged RSEM zero floor)
    for g in range(15):
        Y[g] = 0.0
        Y[g, rng.choice(N, size=10, replace=False)] = rng.uniform(0.5, 4.0, size=10)
    res_hc2 = quickmaffs.run_tmt_plex_proteomics(
        Y, X, c, plex_ids=None, variance_estimator="moderated_hc2", eb_trend=True, eb_robust=True
    )
    assert float(np.nanmin(res_hc2["se_log2"][:15])) > 0.01
    assert float(np.nanmax(np.abs(res_hc2["t_stat"][:15]))) < 10.0

    # Vectorized build_proteomics_donor_evidence with large clusters is fast & matches reference
    N_big = 600
    G_big = 400
    Y_big = rng.normal(10.0, 1.0, (G_big, N_big))
    Y_big[0, :300] += 2.5
    meta_big = {
        "arm": ["case"] * 300 + ["ctrl"] * 300,
        "cohort": [f"C{i % 5}" for i in range(N_big)],
    }
    t0 = time.perf_counter()
    res_df = quickmaffs.run_proteomics_dataframe(
        Y_big, meta_big, "~ arm + (1 | cohort)", ("arm", "case", "ctrl"), mnar=False
    )
    dt = time.perf_counter() - t0
    assert dt < 15.0, f"Large-cluster proteomics dataframe took {dt:.2f}s"
    assert "summary" in res_df and "summary_dict" in res_df
    rec = quickmaffs.generate_proteomics_feature_receipt(res_df, feature=0)
    assert abs(rec.effect - float(res_df["lfc_log2"][0])) < 1e-12
    assert quickmaffs.verify_receipt_replay(rec, verify_r=False)["verified"] is True

    # mechanistic_decomposition accepts 'feature_ids' directly without remapping (also exported top-level)
    res_df2 = dict(res_df)
    res_df2["lfc_log2"] = np.asarray(res_df["lfc_log2"], dtype=np.float64) * 0.8
    dec = quickmaffs.mechanistic_decomposition(res_df, res_df2)
    assert len(dec["gene_ids"]) == G_big


def test_wave3_longitudinal_binary_guard_collapse_guard_and_sparse_obs_warning():
    rng = np.random.default_rng(19)
    N = 120
    pids = [f"P{i}" for i in range(N)]
    # Feature 0: change-only binary {0, 1} smoking (0% zero within-patient variance, real between-patient split)
    # Feature 1: sparse asynchronous lab observed in only 20/120 patients (<80% warning)
    # Feature 2: pure iid white noise (zero between-patient variance -> collapse guard)
    # Feature 3: rank-1 collinear trajectory (y = a * (1 + 0.5 * t) -> slope_identifiable=False)
    obs_p, obs_t = [], []
    y0, y1, y2, y3 = [], [], [], []
    a_rk1 = rng.normal(0.0, 1.0, N)
    for i, pid in enumerate(pids):
        for k, t_v in enumerate([-2.0, -1.0, -0.2]):
            obs_p.append(pid)
            obs_t.append(t_v)
            # Half transition 0->0->1 (low mean), half transition 1->1->0 (high mean)
            y0.append(float(1 if (k == 2) else 0) if (i % 2 == 0) else float(0 if (k == 2) else 1))
            y1.append(float(rng.normal(2.0 + 0.05 * i, 0.2)) if i < 20 else np.nan)
            y2.append(float(rng.normal(0.0, 1.0)))
            y3.append(float(a_rk1[i] * (1.0 + 0.5 * t_v)))
    Y_obs = np.vstack([y0, y1, y2, y3])
    surv_t = rng.uniform(0.5, 5.0, N)
    surv_st = np.array([1 if i % 3 == 0 else 0 for i in range(N)], dtype=np.int64)
    with pytest.warns(UserWarning, match=r"<80% of landmarked patients"):
        res = quickmaffs.run_longitudinal_survival_cr2(
            patient_ids=obs_p,
            obs_times=np.asarray(obs_t),
            obs_values=Y_obs,
            surv_patient_ids=pids,
            time=surv_t,
            status=surv_st,
            landmark_time=0.0,
            hospitals=None,
            lme_robust="student_t",
            lme_df=4.0,
        )
    assert res["lme_mode"][0] == "gaussian_zero_atom_fallback"
    assert int(res["n_patients_observed"][1]) == 20
    assert bool(res["slope_identifiable"][3]) is False
    # No 1e5-1e7 log_hr explosion on any feature
    fin_hr = res["log_hr_level"][np.isfinite(res["log_hr_level"])]
    assert np.all(np.abs(fin_hr) < 100.0)


def test_wave3_survival_summary_schema_parity_perturb_unrep_sparse_slice_and_h5ad_mask(tmp_path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(123)

    # 1. run_survival_dataframe exposes summary, summary_dict, and unified keys across clustered & unclustered
    N = 60
    G = 8
    Y_s = rng.normal(6.0, 1.0, (G, N))
    clin = {
        "time": rng.uniform(0.5, 10.0, N),
        "status_fg": np.array([1 if i % 3 == 0 else (2 if i % 5 == 0 else 0) for i in range(N)]),
        "status_cox": np.array([1 if i % 3 == 0 else 0 for i in range(N)]),
        "hosp": [f"H{i % 3}" for i in range(N)],
    }
    r_fg_u = quickmaffs.run_survival_dataframe(
        Y_s, clin, time_col="time", status_col="status_fg", cluster_col=None, mode="finegray"
    )
    r_fg_c = quickmaffs.run_survival_dataframe(
        Y_s, clin, time_col="time", status_col="status_fg", cluster_col="hosp", mode="finegray"
    )
    r_cx_u = quickmaffs.run_survival_dataframe(
        Y_s, clin, time_col="time", status_col="status_cox", cluster_col=None, mode="cox"
    )
    for r_chk in (r_fg_u, r_fg_c, r_cx_u):
        assert "summary" in r_chk and "summary_dict" in r_chk
    for k_fg in ("log_shr", "subdist_hr", "log_hr", "hazard_ratio", "p_comp", "q_comp", "frailty_tau2"):
        assert k_fg in r_fg_u and k_fg in r_fg_c
    assert "p_ph" in r_cx_u and "q_ph" in r_cx_u and "frailty_tau2" in r_cx_u

    # 2. Unreplicated Perturb-seq (K_T=1) returns complete schema + NaN SE (not 1e6)
    counts_p = rng.poisson(5.0, (12, 80)).astype(np.float64)
    g_ids_p = np.array(["T_G1"] * 20 + ["NT1"] * 20 + ["NT2"] * 20 + ["NT3"] * 20)
    with pytest.warns(UserWarning):
        res_u = quickmaffs.run_perturb_v4_cr2(
            counts_p, g_ids_p, target_mask=(g_ids_p == "T_G1"), control_mask=(g_ids_p != "T_G1")
        )
    for k_p in ("n_target_cells", "n_control_cells", "phi0_c", "lfc_ratio_log2", "signed_scores", "unit_profiles_perm"):
        assert k_p in res_u
    assert int(res_u["n_target_cells"]) == 20 and int(res_u["n_control_cells"]) == 60
    assert np.all(np.isnan(res_u["se_comp_log2"])) and np.all(np.isnan(res_u["se_total_log2"]))

    # 3. SparseCSR.slice(rows, cols) matches dense indexing exactly (zero SciPy)
    D = rng.poisson(1.2, (15, 25)).astype(np.float64)
    r_nz, c_nz = np.nonzero(D)
    indptr = np.zeros(16, dtype=np.int64)
    np.add.at(indptr[1:], r_nz, 1)
    np.cumsum(indptr, out=indptr)
    csr = SparseCSR(D[r_nz, c_nz], c_nz.astype(np.int32), indptr, D.shape)
    sub_r = [0, 4, 14, 2]
    sub_c = [1, 5, 19, 24]
    sl = csr.slice(rows=sub_r, cols=sub_c)
    D_sub = np.zeros(sl.shape, dtype=np.float64)
    for ri in range(sl.shape[0]):
        s0, s1 = int(sl.indptr[ri]), int(sl.indptr[ri + 1])
        D_sub[ri, sl.indices[s0:s1]] = sl.data[s0:s1]
    np.testing.assert_array_equal(D_sub, D[np.ix_(sub_r, sub_c)])

    # 4. Duplicate feature_ids warning in DonorEvidence.feature_index
    ev_dup = quickmaffs.DonorEvidence.from_scores(
        rng.normal(0.0, 1.0, (6, 2)),
        donor_ids=[f"D{i}" for i in range(6)],
        feature_ids=["POLR2J3", "POLR2J3"],
    )
    with pytest.warns(UserWarning, match="appears 2 times"):
        assert ev_dup.feature_index("POLR2J3") == 0

    # 5. run_streaming_h5ad(..., cell_mask=...) filters cells out-of-core cleanly
    h5p = tmp_path / "masked_stream.h5ad"
    n_c, n_g = 120, 8
    donors = np.repeat([f"D{i}" for i in range(6)], 20)
    arm_h = np.array(["case" if int(d[1:]) >= 3 else "ctrl" for d in donors])
    # Inject a corrupted QC_fail cell with missing metadata that cell_mask removes
    arm_h[0] = ""
    X_cnt = rng.poisson(5.0, (n_c, n_g)).astype(np.float32)
    X_cnt[60:, 0] = rng.poisson(20.0, 60).astype(np.float32)
    rz, cz = np.nonzero(X_cnt)
    ip = np.zeros(n_c + 1, dtype=np.int64)
    np.add.at(ip[1:], rz, 1)
    np.cumsum(ip, out=ip)
    with h5py.File(h5p, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array([n_c, n_g], dtype=np.int64)
        xg.create_dataset("data", data=X_cnt[rz, cz])
        xg.create_dataset("indices", data=cz.astype(np.int32))
        xg.create_dataset("indptr", data=ip)
        og = f.create_group("obs")
        og.create_dataset("donor", data=np.array([d.encode() for d in donors]))
        og.create_dataset("arm", data=np.array([a.encode() for a in arm_h]))
        vg = f.create_group("var")
        vg.create_dataset("_index", data=np.array([f"G{i}".encode() for i in range(n_g)]))
    keep_m = np.ones(n_c, dtype=bool)
    keep_m[0] = False
    res_m = quickmaffs.run_streaming_h5ad(
        h5p, "~ arm + (1 | donor)", contrast=("arm", "case", "ctrl"),
        cell_mask=keep_m, chunk_cells=40, gamma_scale=0.0,
    )
    assert float(res_m["lfc_log2"][0]) > 1.0


def test_wave3_multiome_p_trans_z_cal_never_inflates_null_cis():
    # Synthetic opposite-sign trans background bias must not make a null cis pair significant
    rng = np.random.default_rng(77)
    n_donors, n_states = 8, 3
    N = n_donors * n_states * 10
    donors = np.repeat(np.arange(n_donors), n_states * 10)
    states = np.tile(np.repeat(["A", "B", "C"], 10), n_donors)
    G, P = 6, 40
    rna = rng.poisson(10.0, (G, N)).astype(np.float64)
    atac = rng.poisson(5.0, (P, N)).astype(np.float64)
    # Create shared cell-state inverse pattern across trans peaks (chr2) vs gene 0 (chr1)
    st_a = states == "A"
    rna[0, st_a] = rng.poisson(30.0, int(np.sum(st_a))).astype(np.float64)
    atac[1:, st_a] = rng.poisson(1.0, (P - 1, int(np.sum(st_a)))).astype(np.float64)
    res = quickmaffs.run_multiome_peak_gene_cr2(
        rna, atac,
        donor_ids=donors,
        cell_states=states,
        auto_confounders=False,
        W=np.ones((n_donors * n_states, 1), dtype=np.float64),
        gene_chrom=np.array(["chr1"] * G),
        gene_tss=np.array([10000 + 1000 * i for i in range(G)]),
        peak_chrom=np.array(["chr1"] + ["chr2"] * (P - 1)),
        peak_start=np.array([10500] + [10000 + 2000 * j for j in range(P - 1)]),
        peak_end=np.array([11000] + [10500 + 2000 * j for j in range(P - 1)]),
        peak_gc=np.full(P, 0.50),
        n_bg_peaks=20,
        compute_exact_signflip=False,
    )
    ok = res["testable"] & np.isfinite(res["p_trans_z_cal"])
    assert np.any(ok)
    assert np.all(res["p_trans_z_cal"][ok] >= res["p_cr2"][ok] - 1e-15)


def test_wave3_codex_astra_10_edge_cases(tmp_path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(2026)

    # 1. Longitudinal trajectories y_i(t) = b_i * t crossing at landmark dt=0:
    #    level collapses to dust (level_identifiable=False) while genuine slope is preserved!
    N = 90
    pids = [f"P{i}" for i in range(N)]
    b_true = rng.normal(0.0, 1.0, N)
    obs_p = np.repeat(pids, 4)
    obs_t = np.tile(np.array([-3.0, -2.0, -1.0, 0.0]), N)
    y_cross = (np.repeat(b_true, 4) * obs_t)[None, :]
    surv_t = rng.exponential(scale=np.exp(-0.8 * b_true)) + 0.5
    surv_st = np.ones(N, dtype=np.int64)
    res_cross = quickmaffs.run_longitudinal_survival_cr2(
        patient_ids=obs_p,
        obs_times=obs_t,
        obs_values=y_cross,
        surv_patient_ids=pids,
        time=surv_t,
        status=surv_st,
        landmark_time=0.0,
        hospitals=None,
    )
    assert bool(res_cross["level_identifiable"][0]) is False
    assert bool(res_cross["testable_level"][0]) is False
    assert bool(res_cross["slope_identifiable"][0]) is True
    assert bool(res_cross["testable_slope"][0]) is True
    assert np.isnan(res_cross["log_hr_level"][0]) or abs(float(res_cross["log_hr_level"][0])) < 10.0
    assert float(res_cross["log_hr_slope"][0]) > 0.2

    # 1b. Small independent level + large slope (y = 0.02*a + b*t) retains slope AND clustered
    #     degrade_sgl copies donor_evidence cleanly + q_level_given_slope stays NaN on slope-only rows
    a_ind = rng.normal(0.0, 1.0, N)
    Y_3 = np.vstack([
        np.repeat(b_true, 4) * obs_t,
        np.repeat(a_ind, 4),
        0.02 * np.repeat(a_ind, 4) + np.repeat(b_true, 4) * obs_t,
    ])
    hosps_c = np.array([f"H{i % 9}" for i in range(N)])
    res_c3 = quickmaffs.run_longitudinal_survival_cr2(
        patient_ids=obs_p,
        obs_times=obs_t,
        obs_values=Y_3,
        surv_patient_ids=pids,
        time=surv_t,
        status=surv_st,
        landmark_time=0.0,
        hospitals=hosps_c,
        return_donor_evidence=True,
    )
    assert bool(res_c3["slope_identifiable"][2]) is True
    assert np.isnan(res_c3["q_level_given_slope"][0])
    assert np.isnan(res_c3["q_el_spa_level_given_slope"][0])
    p_ex_slp = quickmaffs.generate_feature_receipt(res_c3["donor_evidence_slope"], feature=0).p_exact
    p_ex_sgl = quickmaffs.generate_feature_receipt(res_c3["donor_evidence_slope_given_level"], feature=0).p_exact
    np.testing.assert_allclose(p_ex_sgl, p_ex_slp, rtol=1e-12, atol=1e-12)

    # 2. Longitudinal neutralized early return (H_p < 2) reports true n_patients_observed
    res_early = quickmaffs.run_longitudinal_survival_cr2(
        patient_ids=["P0", "P1", "P2", "P3"],
        obs_times=np.array([0.0, 0.0, 0.0, 0.0]),
        obs_values=np.array([[1.0, 2.0, np.nan, 4.0]]),
        surv_patient_ids=["P0", "P1", "P2", "P3"],
        time=np.array([1.0, 2.0, 3.0, 4.0]),
        status=np.array([1, 1, 0, 1]),
        landmark_time=0.0,
        hospitals=["H1", "H1", "H1", "H1"],
    )
    assert int(res_early["n_patients_observed"][0]) == 3

    # 3 & 4. Proteomics exact-50% floor ties trigger OLS (no t=3e5 blowup) AND native vs Python shared EB parity
    X_t = np.column_stack([np.ones(20), np.arange(20) >= 10])
    Y_t = np.vstack([
        np.r_[np.zeros(10), np.ones(8), np.array([5.0, 6.0])],
        rng.normal(10.0, 1.0, (39, 20)),
    ])
    r_nat = quickmaffs.run_tmt_plex_proteomics(
        Y_t, X_t, [0.0, 1.0], None, eb_small_n_threshold=30.0, mode_shift_warn_threshold=None, use_native=True
    )
    r_py = quickmaffs.run_tmt_plex_proteomics(
        Y_t, X_t, [0.0, 1.0], None, eb_small_n_threshold=30.0, mode_shift_warn_threshold=None, use_native=False
    )
    assert abs(float(r_nat["t_stat"][0])) < 20.0
    np.testing.assert_allclose(r_nat["se_log2"], r_py["se_log2"], rtol=1e-10, atol=1e-12)

    # 5. Untestable protein receipt preserves explicit NaN (never fabricated effect=0, se=0, df=58, p=1)
    Y_na = rng.normal(10.0, 1.0, (4, 24))
    Y_na[0, :] = np.nan
    meta_na = {"arm": ["case"] * 12 + ["ctrl"] * 12, "plex": [f"P{i % 4}" for i in range(24)]}
    res_na = quickmaffs.run_proteomics_dataframe(
        Y_na, meta_na, "~ arm + (1 | plex)", ("arm", "case", "ctrl"), mnar=False
    )
    rec_na = quickmaffs.generate_proteomics_feature_receipt(res_na, feature=0)
    assert np.isnan(rec_na.effect) and np.isnan(rec_na.se) and np.isnan(rec_na.p_param)

    # 6. SparseCSR.slice rejects float/overflowing uint64 selectors and preserves int64 column width
    csr64 = SparseCSR(
        np.array([1.0, 2.0]),
        np.array([0, 2**32 + 5], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        (2, 2**32 + 10),
    )
    with pytest.raises(TypeError):
        csr64.slice(rows=[0.9])
    with pytest.raises(IndexError):
        csr64.slice(rows=np.array([np.uint64(2**64 - 1)], dtype=np.uint64))
    sl64 = csr64.slice(rows=[1])
    assert sl64.indices.dtype == np.int64 and int(sl64.indices[0]) == 2**32 + 5
    # Wide virtual column space must not allocate O(N) lookup table on empty or sparse col slices
    sl64_empty = csr64.slice(cols=[])
    assert sl64_empty.shape == (2, 0) and sl64_empty.data.size == 0
    sl64_one = csr64.slice(cols=[2**32 + 5])
    assert sl64_one.shape == (2, 1) and sl64_one.data.size == 1 and float(sl64_one.data[0]) == 2.0
    # Adjacent uint64 columns above 2**53 must never promote to float64 during sparse searchsorted
    csr_u64 = SparseCSR(
        np.array([10.0, 20.0]),
        np.array([2**53, 2**53 + 1], dtype=np.uint64),
        np.array([0, 2], dtype=np.int64),
        (1, 2**53 + 10),
    )
    sl_u64 = csr_u64.slice(cols=np.array([2**53, 2**53 + 1], dtype=np.uint64))
    np.testing.assert_array_equal(sl_u64.data, np.array([10.0, 20.0]))
    np.testing.assert_array_equal(sl_u64.indices, np.array([0, 1]))

    # 7. Skipped streaming exact two-arm MC sets p_exact/p_mid = NaN and exact_skipped=True
    h5_big = tmp_path / "skip_exact.h5ad"
    n_c, n_g = 90, 505
    donors_s = np.repeat([f"D{i}" for i in range(9)], 10)
    arm_s = np.array(["case" if int(d[1:]) < 4 else "ctrl" for d in donors_s])
    X_s = rng.poisson(3.0, (n_c, n_g)).astype(np.float32)
    X_s[:40, 0] = rng.poisson(20.0, 40).astype(np.float32)
    rz, cz = np.nonzero(X_s)
    ip = np.zeros(n_c + 1, dtype=np.int64)
    np.add.at(ip[1:], rz, 1)
    np.cumsum(ip, out=ip)
    with h5py.File(h5_big, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array([n_c, n_g], dtype=np.int64)
        xg.create_dataset("data", data=X_s[rz, cz])
        xg.create_dataset("indices", data=cz.astype(np.int32))
        xg.create_dataset("indptr", data=ip)
        og = f.create_group("obs")
        og.create_dataset("donor", data=np.array([d.encode() for d in donors_s]))
        og.create_dataset("arm", data=np.array([a.encode() for a in arm_s]))
        vg = f.create_group("var")
        vg.create_dataset("_index", data=np.array([f"G{i}".encode() for i in range(n_g)]))
    with pytest.warns(UserWarning, match="skipped full-transcriptome studentized two-arm"):
        r_sk = quickmaffs.run_streaming_h5ad(
            h5_big, "~ arm + (1 | donor)", ("arm", "case", "ctrl"),
            mode="pseudobulk", max_flips=100, gamma_scale=0.0,
        )
    assert bool(r_sk["exact_skipped"]) is True
    assert np.all(np.isnan(r_sk["p_exact"])) and np.all(np.isnan(r_sk["p_mid"]))

    # 8. Manifold streaming cell_mask ignores missing donor IDs in masked-out QC-fail cells
    h5_man = tmp_path / "man_mask.h5ad"
    n_cm, n_gm = 121, 10
    donors_m = np.array([""] + [f"D{i // 20}" for i in range(120)])
    arm_m = np.array(["ctrl"] + ["case" if (i // 20) >= 3 else "ctrl" for i in range(120)])
    Xm = rng.poisson(5.0, (n_cm, n_gm)).astype(np.float32)
    Xm[61:, 0] = rng.poisson(20.0, 60).astype(np.float32)
    rz, cz = np.nonzero(Xm)
    ip = np.zeros(n_cm + 1, dtype=np.int64)
    np.add.at(ip[1:], rz, 1)
    np.cumsum(ip, out=ip)
    with h5py.File(h5_man, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array([n_cm, n_gm], dtype=np.int64)
        xg.create_dataset("data", data=Xm[rz, cz])
        xg.create_dataset("indices", data=cz.astype(np.int32))
        xg.create_dataset("indptr", data=ip)
        og = f.create_group("obs")
        og.create_dataset("donor", data=np.array([d.encode() for d in donors_m]))
        og.create_dataset("arm", data=np.array([a.encode() for a in arm_m]))
        vg = f.create_group("var")
        vg.create_dataset("_index", data=np.array([f"G{i}".encode() for i in range(n_gm)]))
        obsm = f.create_group("obsm")
        obsm.create_dataset("X_pca", data=rng.normal(0.0, 1.0, (n_cm, 4)))
    km = np.ones(n_cm, dtype=bool)
    km[0] = False
    r_man = quickmaffs.run_streaming_h5ad(
        h5_man, "~ arm + (1 | donor)", ("arm", "case", "ctrl"),
        mode="manifold", cell_mask=km, chunk_cells=40, gamma_scale=0.0,
    )
    assert float(r_man["lfc_log2"][0]) > 1.0
    # Cell-level pandas DataFrame design also ignores missing donor IDs in masked-out cells
    pd = pytest.importorskip("pandas")
    X_df_cell = pd.DataFrame({"intercept": np.ones(n_cm), "arm": (arm_m == "case").astype(np.float64)})
    r_man_df = quickmaffs.run_streaming_manifold_h5ad(
        h5_man, "donor", X_df_cell, np.array([0.0, 1.0]),
        cell_mask=km, chunk_cells=40, gamma_scale=0.0,
    )
    assert float(r_man_df["lfc_log2"][0]) > 1.0
    # 1-cell-per-donor reverse-indexed donor DataFrame with 1 masked cell preserves exact donor alignment
    h5_1to1 = tmp_path / "man_1to1.h5ad"
    n_d1 = 13
    don_1 = np.array([f"D{i:02d}" for i in range(n_d1)])
    arm_1 = np.array([0] + [0] * 6 + [1] * 6, dtype=np.float64)
    X_1 = rng.poisson(5.0, (n_d1, 8)).astype(np.float32)
    X_1[7:, 0] = rng.poisson(30.0, 6).astype(np.float32)
    rz1, cz1 = np.nonzero(X_1)
    ip1 = np.zeros(n_d1 + 1, dtype=np.int64)
    np.add.at(ip1[1:], rz1, 1)
    np.cumsum(ip1, out=ip1)
    with h5py.File(h5_1to1, "w") as f:
        xg = f.create_group("X")
        xg.attrs["encoding-type"] = "csr_matrix"
        xg.attrs["shape"] = np.array([n_d1, 8], dtype=np.int64)
        xg.create_dataset("data", data=X_1[rz1, cz1])
        xg.create_dataset("indices", data=cz1.astype(np.int32))
        xg.create_dataset("indptr", data=ip1)
        og = f.create_group("obs")
        og.create_dataset("donor", data=np.array([d.encode() for d in don_1]))
        vg = f.create_group("var")
        vg.create_dataset("_index", data=np.array([f"G{i}".encode() for i in range(8)]))
        obsm = f.create_group("obsm")
        obsm.create_dataset("X_pca", data=rng.normal(0.0, 1.0, (n_d1, 2)))
    km1 = np.ones(n_d1, dtype=bool)
    km1[0] = False
    X_df_rev = pd.DataFrame(
        {"intercept": np.ones(n_d1), "arm": arm_1[::-1]},
        index=don_1[::-1],
    )
    r_1to1 = quickmaffs.run_streaming_manifold_h5ad(
        h5_1to1, "donor", X_df_rev, np.array([0.0, 1.0]),
        cell_mask=km1, chunk_cells=7, gamma_scale=0.0,
    )
    assert float(r_1to1["lfc_log2"][0]) > 1.5


def test_wave3_junctions_recount3_step5_pure_numpy_and_max_events_guard(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from quickmaffs.junctions import build_intron_clusters_from_recount3_jx

    feat_pq = tmp_path / "mini_feat.parquet"
    cnt_pq = tmp_path / "mini_cnt.parquet"
    pq.write_table(
        pa.table(
            {
                "jx_row_idx": [0, 1, 2],
                "chromosome": ["chr1", "chr1", "chr1"],
                "strand": ["+", "+", "+"],
                "start": [100, 100, 100],
                "end": [200, 300, 400],
                "gene_names": ["GENE_A", "GENE_A", "GENE_A"],
            }
        ),
        feat_pq,
    )
    cnt_rows = []
    for s_i in range(4):
        rail = 1000 + s_i
        cnt_rows.append((0, rail, 20 + 5 * s_i))
        cnt_rows.append((1, rail, 20))
        cnt_rows.append((2, rail, 30 - 5 * s_i))
    pq.write_table(
        pa.table(
            {
                "jx_row_idx": [r[0] for r in cnt_rows],
                "rail_id": [r[1] for r in cnt_rows],
                "raw_split_reads": [r[2] for r in cnt_rows],
            }
        ),
        cnt_pq,
    )
    k_jx, n_jx, meta_jx, sids_jx = build_intron_clusters_from_recount3_jx(
        feat_pq, cnt_pq, min_total_reads=10, min_samples=2, min_cluster_ratio=0.01
    )
    assert k_jx.shape == (3, 4) and n_jx.shape == (3, 4) and sids_jx.shape == (4,)
    np.testing.assert_allclose(n_jx[0], np.full(4, 70.0))
    np.testing.assert_allclose(k_jx.sum(axis=0), n_jx[0])

    # max_events=0 returns clean empty result; negative max_events raises ValueError (no negative slicing)
    k0, n0, _, _ = build_intron_clusters_from_recount3_jx(
        feat_pq, cnt_pq, min_total_reads=10, min_samples=2, max_events=0
    )
    assert k0.shape == (0, 4) and n0.shape == (0, 4)
    with pytest.raises(ValueError, match="max_events"):
        build_intron_clusters_from_recount3_jx(
            feat_pq, cnt_pq, min_total_reads=10, min_samples=2, max_events=-1
        )
