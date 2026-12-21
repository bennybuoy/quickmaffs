"""Domain-specific plugins for quickmaffs (lazy-loaded to keep core/zero-SciPy plugins lightweight)."""
from __future__ import annotations

import importlib

_EXPORTS: dict[str, tuple[str, str]] = {
    # Oncology
    "build_cnv_dosage_offset": (".oncology", "build_cnv_dosage_offset"),
    "compute_tms_scale_offset": (".oncology", "compute_tms_scale_offset"),
    "confined_normal_guard": (".oncology", "confined_normal_guard"),
    "run_oncology_de": (".oncology", "run_oncology_de"),
    # Alternative Splicing / DTU
    "bb_cond_tail_dispatch": (".splicing", "bb_cond_tail_dispatch"),
    "bb_huber_bread_sensitivity": (".splicing", "bb_huber_bread_sensitivity"),
    "bb_huber_moments_ext_vec": (".splicing", "bb_huber_moments_ext_vec"),
    "bb_huber_moments_vec": (".splicing", "bb_huber_moments_vec"),
    "bb_profile_lrt": (".splicing", "bb_profile_lrt"),
    "detect_aberrant_splicing_drivers": (".splicing", "detect_aberrant_splicing_drivers"),
    "estimate_robust_group_bb_dispersions": (".splicing", "estimate_robust_group_bb_dispersions"),
    "estimate_splicing_sample_weights": (".splicing", "estimate_splicing_sample_weights"),
    "fit_huber_bb_glm": (".splicing", "fit_huber_bb_glm"),
    "generate_splicing_feature_receipt": (".splicing", "generate_splicing_feature_receipt"),
    "run_splicing_de": (".splicing", "run_splicing_de"),
    "run_splicing_ql_bb_de": (".splicing", "run_splicing_ql_bb_de"),
    "run_splicing_ql_cm_de": (".splicing", "run_splicing_ql_cm_de"),
    "stage_r_gene_dtu": (".splicing", "stage_r_gene_dtu"),
    # Composition Deconvolution & Propensity Matching
    "caliper_propensity_match": (".composition", "caliper_propensity_match"),
    "collinearity_guarded_covariates": (".composition", "collinearity_guarded_covariates"),
    "nnls_deconvolve": (".composition", "nnls_deconvolve"),
    "run_composition_controlled_de": (".composition", "run_composition_controlled_de"),
    "score_lineage_panels": (".composition", "score_lineage_panels"),
    # Cross-Cohort Meta-Analysis & TMT-Plex Proteomics
    "cross_cohort_sensitivity_suite": (".cross_cohort", "cross_cohort_sensitivity_suite"),
    "meta_analyze_cohorts": (".cross_cohort", "meta_analyze_cohorts"),
    "run_tmt_plex_proteomics": (".cross_cohort", "run_tmt_plex_proteomics"),
    # Sparse CSR Single-Cell & Pseudobulk CR2 + Ambient Audit + Streaming
    "SparseCSC": (".singlecell", "SparseCSC"),
    "SparseCSR": (".singlecell", "SparseCSR"),
    "active_sparse_backend_path": (".singlecell", "active_sparse_backend_path"),
    "aggregate_pseudobulk": (".singlecell", "aggregate_pseudobulk"),
    "audit_ambient_rna_leak": (".singlecell", "audit_ambient_rna_leak"),
    "bulk_vs_singlecell_attribution": (".singlecell", "bulk_vs_singlecell_attribution"),
    "fit_huber_nb_csr_native": (".singlecell", "fit_huber_nb_csr_native"),
    "fit_singlecell_cr2": (".singlecell", "fit_singlecell_cr2"),
    "fit_singlecell_cr2_chunked": (".singlecell", "fit_singlecell_cr2_chunked"),
    "fit_singlecell_moment_compressed_cr2": (".singlecell", "fit_singlecell_moment_compressed_cr2"),
    "sparse_library_size_factors": (".singlecell", "sparse_library_size_factors"),
    "sparse_native_available": (".singlecell", "sparse_native_available"),
    # Scale-Safe Correlation-Adjusted Pathway Enrichment & Co-Expression Rewiring
    "load_gmt": (".pathway", "load_gmt"),
    "run_pathway_enrichment": (".pathway", "run_pathway_enrichment"),
    "run_pathway_from_de": (".pathway", "run_pathway_from_de"),
    "test_coexpression_rewiring": (".pathway", "test_coexpression_rewiring"),
    # Directional Multi-Omic Fusion, Mechanistic Decomposition & Cross-Modal DML-CR2
    "aggregate_external_modules": (".multiomic", "aggregate_external_modules"),
    "combine_modalities": (".multiomic", "combine_modalities"),
    "generate_module_receipt": (".multiomic", "generate_module_receipt"),
    "mechanistic_decomposition": (".multiomic", "mechanistic_decomposition"),
    "run_crossmodal_dml_cr2": (".multiomic", "run_crossmodal_dml_cr2"),
    # Zero-Inflated / MNAR CR2 Hurdle
    "run_hurdle_cr2": (".hurdle", "run_hurdle_cr2"),
    # Spatial Transcriptomics CR2, Matern Spectral 1-df/Multi-df, Partial Conjunction & L-R Niche
    "audit_spatial_negative_controls": (".spatial", "audit_spatial_negative_controls"),
    "build_lr_product_matern32_spectral_basis": (".spatial", "build_lr_product_matern32_spectral_basis"),
    "build_matern32_spectral_basis": (".spatial", "build_matern32_spectral_basis"),
    "build_paracrine_ring_operator": (".spatial", "build_paracrine_ring_operator"),
    "compute_matern_spectral_variance": (".spatial", "compute_matern_spectral_variance"),
    "compute_matern_spectral_variance_multi": (".spatial", "compute_matern_spectral_variance_multi"),
    "compute_signed_boundary_distance": (".spatial", "compute_signed_boundary_distance"),
    "compute_spot_pitch": (".spatial", "compute_spot_pitch"),
    "generate_spatial_gene_receipt": (".spatial", "generate_spatial_gene_receipt"),
    "generate_spatial_lr_receipt": (".spatial", "generate_spatial_lr_receipt"),
    "partial_conjunction_donors": (".spatial", "partial_conjunction_donors"),
    "run_spatial_cr2": (".spatial", "run_spatial_cr2"),
    "run_spatial_donor_conjunction": (".spatial", "run_spatial_donor_conjunction"),
    "run_spatial_gradient_cr2": (".spatial", "run_spatial_gradient_cr2"),
    "run_spatial_lr_niche_cr2": (".spatial", "run_spatial_lr_niche_cr2"),
    "run_spatial_multidf_spectral_cr2": (".spatial", "run_spatial_multidf_spectral_cr2"),
    "summarize_spatial_border_peaks": (".spatial", "summarize_spatial_border_peaks"),
    # CRISPR / Perturb-seq Guide-Clustered CR2 (v3 & Causal v4)
    "generate_perturb_feature_receipt": (".perturb", "generate_perturb_feature_receipt"),
    "run_perturb_cr2": (".perturb", "run_perturb_cr2"),
    "run_perturb_v4_cr2": (".perturb", "run_perturb_v4_cr2"),
    # Censored Clinical Survival Cox-CR2, Mundlak Laplace Frailty Cox-CR2, Fine-Gray Competing Risks & Longitudinal Bridge
    "LongitudinalTrajectoryEncoder": (".survival", "LongitudinalTrajectoryEncoder"),
    "el_spa_cr2": (".survival", "el_spa_cr2"),
    "fit_finegray_single": (".survival", "fit_finegray_single"),
    "generate_finegray_feature_receipt": (".survival", "generate_finegray_feature_receipt"),
    "run_longitudinal_survival_cr2": (".survival", "run_longitudinal_survival_cr2"),
    "run_survival_cr2": (".survival", "run_survival_cr2"),
    "run_survival_finegray_cr2": (".survival", "run_survival_finegray_cr2"),
    "run_survival_mundlak_frailty_cr2": (".survival", "run_survival_mundlak_frailty_cr2"),
    # Single-Cell Multiome (scATAC + scRNA) Cis-Regulatory Causal Linkage (Spec 08.2)
    "find_cis_peak_gene_pairs": (".multiome", "find_cis_peak_gene_pairs"),
    "generate_multiome_pair_receipt": (".multiome", "generate_multiome_pair_receipt"),
    "run_multiome_peak_gene_cr2": (".multiome", "run_multiome_peak_gene_cr2"),
    # Peptide-Level Summarization, GH-16 MNAR, Monotone Drift, Fisher IHW & Tobit-EB Proteomics
    "build_proteomics_donor_evidence": (".peptide_proteomics", "build_proteomics_donor_evidence"),
    "compute_gh_mnar_null_fisher_info": (".peptide_proteomics", "compute_gh_mnar_null_fisher_info"),
    "mode_spline_drift_normalize": (".peptide_proteomics", "mode_spline_drift_normalize"),
    "run_precursor_huber_tobit_de": (".peptide_proteomics", "run_precursor_huber_tobit_de"),
    "run_precursor_lmm_tobit_de": (".peptide_proteomics", "run_precursor_lmm_tobit_de"),
    "run_proteomics_gh_mnar_de": (".peptide_proteomics", "run_proteomics_gh_mnar_de"),
    "run_tobit_mnar_de": (".peptide_proteomics", "run_tobit_mnar_de"),
    "summarize_peptides_huber": (".peptide_proteomics", "summarize_peptides_huber"),
    # Streaming Continuous Manifold Donor-CR2 (Zero SciPy, Inspired by isocline MIT)
    "build_landmark_manifold": (".manifold", "build_landmark_manifold"),
    "combine_weighted_simes": (".manifold", "combine_weighted_simes"),
    "interpolate_cell_isoclines": (".manifold", "interpolate_cell_isoclines"),
    "run_manifold_de": (".manifold", "run_manifold_de"),
    "run_streaming_manifold_h5ad": (".manifold", "run_streaming_manifold_h5ad"),
    "streaming_within_donor_pca": (".manifold", "streaming_within_donor_pca"),
    "within_donor_tangent_debias": (".manifold", "within_donor_tangent_debias"),
    # Calibrated CellGemma (google/cellgemma-e4b) Perturbation Bridge
    "CalibratedGeneHit": (".cellgemma", "CalibratedGeneHit"),
    "build_calibrated_prompt": (".cellgemma", "build_calibrated_prompt"),
    "build_colab_notebook": (".cellgemma", "build_colab_notebook"),
    "cellgemma_signed_prior_scores": (".cellgemma", "cellgemma_signed_prior_scores"),
    "infer_platform": (".cellgemma", "infer_platform"),
    "parse_residual_tokens": (".cellgemma", "parse_residual_tokens"),
    "pseudobulk_log1p_cp10k": (".cellgemma", "pseudobulk_log1p_cp10k"),
    "score_against_negative_controls": (".cellgemma", "score_against_negative_controls"),
    "test_cellgemma_concordance_cr2": (".cellgemma", "test_cellgemma_concordance_cr2"),
}

_SUBMODULES = {
    "oncology",
    "splicing",
    "composition",
    "cross_cohort",
    "singlecell",
    "pathway",
    "multiomic",
    "multiome",
    "hurdle",
    "spatial",
    "perturb",
    "survival",
    "peptide_proteomics",
    "manifold",
    "cellgemma",
}


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | _SUBMODULES)


__all__ = list(_EXPORTS.keys())
