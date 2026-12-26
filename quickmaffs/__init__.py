"""quickmaffs (QuickMAFFS): Multi-modal Audited Fast Finite-Sample Statistics."""
__version__ = "1.1.0"

import importlib

from .pipeline import run_de
from .eb import fit_f_dist_robustly, mccarthy_smyth_treat_p
from .continuous import (
    compute_continuous_ortho_multi_features,
    run_continuous_de,
    run_log_wls_de,
    tmm_norm_factors,
)
from .huber_nb import fit_huber_nb_glm, nb_huber_moments_vec
from .native_backend import wild_cluster_pvalues
from .scale import (
    auto_hsm_scale,
    dispersion_unbiased_size_factors,
    half_sample_mode,
    median_of_ratios_size_factors,
    mode_center_log2,
    mode_size_factors,
    molania_library_size_audit,
    scale_propagated_pvalues,
    scale_robustness_breakpoint,
    test_equivalence,
)
from .inference import adaptive_cauchy_shrinkage, bh_adjust, detect_subpopulation_drivers, efron_empirical_null
from .ihw import (
    compute_ortho_multi_features,
    ihw_adjust,
    independent_abundance_covariate,
    np_lfdr_adjust,
)
from .dispersion_test import generate_dispersion_feature_receipt, test_differential_dispersion
from .multicontrast import (
    classify_trajectories,
    detect_latent_clusters,
    f_sf,
    matrix_eb_cr2,
    run_multicontrast_cr2,
    spline_basis,
)
from .confounding import confounding_preflight_gate, pca_buja_eyuboglu, run_de_cross_fitted_pcabe, ruv_iii_prps_factors
from .mash import mash_cr2
from .subtypes import discover_responder_subpopulations, knockoff_select, test_location_scale
from .audit import audit_discoveries, design_power, discover, recommend_sample_size
from .ql_deviance import run_ql_deviance_de
from .formula import (
    FormulaSpec,
    design_from_formula,
    from_anndata,
    from_dataframe,
    parse_formula,
    to_dataframe,
)
from .sensitivity import (
    benchmark_observed_confounders,
    cr2_refit_with_confounder,
    cr2_robustness_frontier,
    delta_beta_max,
    epistemic_robustness_certificate,
    working_linearization_from_nb_fit,
)
from .fm_cr2 import (
    ai_eb_shrinkage,
    ai_ihw_adjust,
    ai_mash_cr2,
    pcv_cr2,
)
from .anytime import (
    count_thin_split_cr2,
    e_bh_adjust,
    e_cr2_sequential,
    e_process_update,
    thin_counts,
)
from .exact_inference import (
    DonorEvidence,
    active_exact_backend_path,
    exact_native_isa,
    exact_perm_2arm_cr2,
    exact_signflip_cr2,
    gh_mnar_loglik_eval,
    gh_mnar_newton_batch,
    gh_mnar_null_fisher_native,
    has_exact_native,
    leave_one_donor_out,
    spa_signflip_cr2,
)
from .survival_backend import (
    active_survival_backend_path,
    el_spa_cr2,
    has_survival_native,
    survival_native_isa,
)
from .manifold_backend import (
    accumulate_csr_strata,
    active_manifold_backend_path,
    asymmetric_ash_em,
    has_manifold_native,
    manifold_native_isa,
    paired_schur_cr2,
    pairwise_hodge_shifts,
)
from .hodge_gauge import (
    asymmetric_ash_shrink,
    fit_smooth_dispersion_trend,
    pairwise_hodge_gauge,
    pairwise_hodge_size_factors,
    safe_contrast_mode_refinement,
    signal_free_kurtosis_and_geff,
)
from .adapters import (
    extract_anndata,
    extract_mudata,
    extract_spatialdata,
    from_summarized_experiment_dict,
    run_crossmodal_mudata,
    run_de_anndata,
    run_de_dataframe,
    run_longitudinal_dataframe,
    run_multiome_mudata,
    run_perturb_anndata,
    run_proteomics_dataframe,
    run_spatial_anndata,
    run_splicing_counts,
    run_streaming_h5ad,
    run_survival_dataframe,
    to_singlecell_experiment_dict,
)
from .gpu_backend import (
    gpu_available,
    gpu_csr_gram_accumulate,
    gpu_device_info,
    gpu_dgemm_ridge_batch,
    gpu_nystrom_matern_eigh,
)
from ._native_loader import (
    find_native_library,
    list_available_native_libraries,
    load_native_library,
)
from .receipts import (
    DonorLedgerRow,
    FeatureMathReceipt,
    format_receipt_markdown,
    generate_bulk_feature_receipt,
    generate_feature_receipt,
    generate_proteomics_feature_receipt,
    render_replay_python,
    render_replay_r,
    verify_receipt_replay,
)

# Lazy top-level forwarding for Wave 2-3 zero-SciPy plugin APIs (keeps `import quickmaffs` lightweight)
_LAZY_PLUGIN_EXPORTS: dict[str, tuple[str, str]] = {
    # Proteomics v3/v4 (GH-16 MNAR, monotone drift & Fisher-info GRW/IHW)
    "mode_spline_drift_normalize": (".plugins.peptide_proteomics", "mode_spline_drift_normalize"),
    "compute_gh_mnar_null_fisher_info": (".plugins.peptide_proteomics", "compute_gh_mnar_null_fisher_info"),
    "run_proteomics_gh_mnar_de": (".plugins.peptide_proteomics", "run_proteomics_gh_mnar_de"),
    "build_proteomics_donor_evidence": (".plugins.peptide_proteomics", "build_proteomics_donor_evidence"),
    # Splicing v3 (boundary-profile BB LRT, conditional tail & receipts)
    "bb_huber_moments_ext_vec": (".plugins.splicing", "bb_huber_moments_ext_vec"),
    "bb_huber_bread_sensitivity": (".plugins.splicing", "bb_huber_bread_sensitivity"),
    "bb_profile_lrt": (".plugins.splicing", "bb_profile_lrt"),
    "bb_cond_tail_dispatch": (".plugins.splicing", "bb_cond_tail_dispatch"),
    "estimate_robust_group_bb_dispersions": (".plugins.splicing", "estimate_robust_group_bb_dispersions"),
    "estimate_splicing_sample_weights": (".plugins.splicing", "estimate_splicing_sample_weights"),
    "generate_splicing_feature_receipt": (".plugins.splicing", "generate_splicing_feature_receipt"),
    # Survival v3/v5 (Mundlak Laplace hospital-frailty Cox, 2-df crossing, Fine-Gray competing risks & longitudinal landmarking)
    "LongitudinalTrajectoryEncoder": (".plugins.survival", "LongitudinalTrajectoryEncoder"),
    "run_survival_mundlak_frailty_cr2": (".plugins.survival", "run_survival_mundlak_frailty_cr2"),
    "fit_finegray_single": (".plugins.survival", "fit_finegray_single"),
    "run_survival_finegray_cr2": (".plugins.survival", "run_survival_finegray_cr2"),
    "run_longitudinal_survival_cr2": (".plugins.survival", "run_longitudinal_survival_cr2"),
    "generate_finegray_feature_receipt": (".plugins.survival", "generate_finegray_feature_receipt"),
    # Spatial v3/v4 (Matern spectral 1-df/multi-df, r-of-P conjunction & L-R niche)
    "compute_spot_pitch": (".plugins.spatial", "compute_spot_pitch"),
    "compute_signed_boundary_distance": (".plugins.spatial", "compute_signed_boundary_distance"),
    "build_matern32_spectral_basis": (".plugins.spatial", "build_matern32_spectral_basis"),
    "compute_matern_spectral_variance": (".plugins.spatial", "compute_matern_spectral_variance"),
    "compute_matern_spectral_variance_multi": (".plugins.spatial", "compute_matern_spectral_variance_multi"),
    "partial_conjunction_donors": (".plugins.spatial", "partial_conjunction_donors"),
    "run_spatial_gradient_cr2": (".plugins.spatial", "run_spatial_gradient_cr2"),
    "run_spatial_multidf_spectral_cr2": (".plugins.spatial", "run_spatial_multidf_spectral_cr2"),
    "run_spatial_donor_conjunction": (".plugins.spatial", "run_spatial_donor_conjunction"),
    "generate_spatial_gene_receipt": (".plugins.spatial", "generate_spatial_gene_receipt"),
    "build_paracrine_ring_operator": (".plugins.spatial", "build_paracrine_ring_operator"),
    "build_lr_product_matern32_spectral_basis": (".plugins.spatial", "build_lr_product_matern32_spectral_basis"),
    "run_spatial_lr_niche_cr2": (".plugins.spatial", "run_spatial_lr_niche_cr2"),
    "generate_spatial_lr_receipt": (".plugins.spatial", "generate_spatial_lr_receipt"),
    "summarize_spatial_border_peaks": (".plugins.spatial", "summarize_spatial_border_peaks"),
    "audit_spatial_negative_controls": (".plugins.spatial", "audit_spatial_negative_controls"),
    # Cross-Modal v3/v4 (batched donor cross-fitted DML-CR2 & module discordance)
    "aggregate_external_modules": (".plugins.multiomic", "aggregate_external_modules"),
    "mechanistic_decomposition": (".plugins.multiomic", "mechanistic_decomposition"),
    "run_crossmodal_dml_cr2": (".plugins.multiomic", "run_crossmodal_dml_cr2"),
    "generate_module_receipt": (".plugins.multiomic", "generate_module_receipt"),
    # Causal Perturb-seq v4 & Closed-Loop CellGemma Concordance
    "run_perturb_v4_cr2": (".plugins.perturb", "run_perturb_v4_cr2"),
    "generate_perturb_feature_receipt": (".plugins.perturb", "generate_perturb_feature_receipt"),
    "test_cellgemma_concordance_cr2": (".plugins.cellgemma", "test_cellgemma_concordance_cr2"),
    # Single-Cell Multiome v5 (Spec 08.2: scATAC + scRNA cis-regulatory causal linkage)
    "find_cis_peak_gene_pairs": (".plugins.multiome", "find_cis_peak_gene_pairs"),
    "run_multiome_peak_gene_cr2": (".plugins.multiome", "run_multiome_peak_gene_cr2"),
    "generate_multiome_pair_receipt": (".plugins.multiome", "generate_multiome_pair_receipt"),
    # Oncology & Composition (Cancer Mode)
    "build_cnv_dosage_offset": (".plugins.oncology", "build_cnv_dosage_offset"),
    "compute_tms_scale_offset": (".plugins.oncology", "compute_tms_scale_offset"),
    "confined_normal_guard": (".plugins.oncology", "confined_normal_guard"),
    "run_oncology_de": (".plugins.oncology", "run_oncology_de"),
    "caliper_propensity_match": (".plugins.composition", "caliper_propensity_match"),
    "collinearity_guarded_covariates": (".plugins.composition", "collinearity_guarded_covariates"),
    "nnls_deconvolve": (".plugins.composition", "nnls_deconvolve"),
    "run_composition_controlled_de": (".plugins.composition", "run_composition_controlled_de"),
    "score_lineage_panels": (".plugins.composition", "score_lineage_panels"),
    # Out-of-Core Streaming 100M-Cell Atlas Engine v5 (Spec 08.4) & Zero-SciPy Sparse Containers
    "SparseCSC": (".plugins.singlecell", "SparseCSC"),
    "SparseCSR": (".plugins.singlecell", "SparseCSR"),
    "aggregate_pseudobulk": (".plugins.singlecell", "aggregate_pseudobulk"),
    "run_tmt_plex_proteomics": (".plugins.cross_cohort", "run_tmt_plex_proteomics"),
    "ChunkedCSRStream": (".streaming", "ChunkedCSRStream"),
    "write_csr_shards": (".streaming", "write_csr_shards"),
    "run_streaming_pseudobulk_cr2": (".streaming", "run_streaming_pseudobulk_cr2"),
    "run_streaming_cell_cr2": (".streaming", "run_streaming_cell_cr2"),
    "generate_streaming_feature_receipt": (".streaming", "generate_streaming_feature_receipt"),
    # Streaming Continuous Manifold Donor-CR2 (Zero SciPy, Inspired by isocline MIT)
    "build_landmark_manifold": (".plugins.manifold", "build_landmark_manifold"),
    "combine_weighted_simes": (".plugins.manifold", "combine_weighted_simes"),
    "generate_manifold_feature_receipt": (".plugins.manifold", "generate_manifold_feature_receipt"),
    "interpolate_cell_isoclines": (".plugins.manifold", "interpolate_cell_isoclines"),
    "run_manifold_de": (".plugins.manifold", "run_manifold_de"),
    "run_streaming_manifold_h5ad": (".plugins.manifold", "run_streaming_manifold_h5ad"),
    "streaming_within_donor_pca": (".plugins.manifold", "streaming_within_donor_pca"),
    "within_donor_tangent_debias": (".plugins.manifold", "within_donor_tangent_debias"),
}


_LAZY_MODULES = (
    "plugins", "junctions", "glmm_eb", "thinning", "spatial_reml",
    "joint_multiomic", "causal_sens", "proof_carrier",
)


def __getattr__(name: str):
    if name in _LAZY_MODULES:
        mod = importlib.import_module("." + name, __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_PLUGIN_EXPORTS:
        mod_name, attr_name = _LAZY_PLUGIN_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


from .glmm_bridge import (
    generate_bridge_tmt_receipt,
    generate_glmm_receipt,
    run_bridge_tmt_proteomics,
    run_glmm_dataframe,
)

__all__ = [
    "generate_bridge_tmt_receipt",
    "generate_dispersion_feature_receipt",
    "generate_glmm_receipt",
    "generate_manifold_feature_receipt",
    "run_bridge_tmt_proteomics", "run_glmm_dataframe",
    "run_de",
    "run_continuous_de",
    "run_log_wls_de",
    "mccarthy_smyth_treat_p",
    "tmm_norm_factors",
    "compute_continuous_ortho_multi_features",
    "fit_huber_nb_glm",
    "nb_huber_moments_vec",
    "wild_cluster_pvalues",
    "dispersion_unbiased_size_factors",
    "auto_hsm_scale",
    "half_sample_mode",
    "median_of_ratios_size_factors",
    "mode_center_log2",
    "mode_size_factors",
    "molania_library_size_audit",
    "scale_propagated_pvalues",
    "scale_robustness_breakpoint",
    "test_equivalence",
    "adaptive_cauchy_shrinkage",
    "bh_adjust",
    "ihw_adjust",
    "independent_abundance_covariate",
    "compute_ortho_multi_features",
    "np_lfdr_adjust",
    "test_differential_dispersion",
    "run_multicontrast_cr2",
    "matrix_eb_cr2",
    "classify_trajectories",
    "spline_basis",
    "f_sf",
    "detect_latent_clusters",
    "detect_subpopulation_drivers",
    "efron_empirical_null",
    "confounding_preflight_gate",
    "pca_buja_eyuboglu",
    "run_de_cross_fitted_pcabe",
    "ruv_iii_prps_factors",
    "mash_cr2",
    "discover_responder_subpopulations",
    "test_location_scale",
    "knockoff_select",
    "audit_discoveries",
    "design_power",
    "recommend_sample_size",
    "discover",
    "run_ql_deviance_de",
    "FormulaSpec",
    "parse_formula",
    "design_from_formula",
    "from_anndata",
    "from_dataframe",
    "to_dataframe",
    "cr2_refit_with_confounder",
    "delta_beta_max",
    "cr2_robustness_frontier",
    "epistemic_robustness_certificate",
    "benchmark_observed_confounders",
    "working_linearization_from_nb_fit",
    "pcv_cr2",
    "ai_ihw_adjust",
    "ai_eb_shrinkage",
    "ai_mash_cr2",
    "e_cr2_sequential",
    "e_process_update",
    "e_bh_adjust",
    "thin_counts",
    "count_thin_split_cr2",
    # Wave 1 Exact Inference, v4 Bare-Metal Survival/EL-SPA, Adapters, GPU & Layer 2 Receipts
    "DonorEvidence",
    "active_exact_backend_path",
    "exact_native_isa",
    "exact_perm_2arm_cr2",
    "exact_signflip_cr2",
    "gh_mnar_loglik_eval",
    "gh_mnar_newton_batch",
    "gh_mnar_null_fisher_native",
    "has_exact_native",
    "leave_one_donor_out",
    "spa_signflip_cr2",
    "active_survival_backend_path",
    "el_spa_cr2",
    "has_survival_native",
    "survival_native_isa",
    "accumulate_csr_strata",
    "active_manifold_backend_path",
    "asymmetric_ash_em",
    "has_manifold_native",
    "manifold_native_isa",
    "paired_schur_cr2",
    "pairwise_hodge_shifts",
    "asymmetric_ash_shrink",
    "fit_smooth_dispersion_trend",
    "pairwise_hodge_gauge",
    "pairwise_hodge_size_factors",
    "safe_contrast_mode_refinement",
    "signal_free_kurtosis_and_geff",
    "extract_anndata",
    "extract_mudata",
    "extract_spatialdata",
    "from_summarized_experiment_dict",
    "run_crossmodal_mudata",
    "run_de_anndata",
    "run_de_dataframe",
    "run_longitudinal_dataframe",
    "run_multiome_mudata",
    "run_perturb_anndata",
    "run_proteomics_dataframe",
    "run_spatial_anndata",
    "run_splicing_counts",
    "run_streaming_h5ad",
    "run_survival_dataframe",
    "to_singlecell_experiment_dict",
    "gpu_available",
    "gpu_csr_gram_accumulate",
    "gpu_device_info",
    "gpu_dgemm_ridge_batch",
    "gpu_nystrom_matern_eigh",
    "find_native_library",
    "list_available_native_libraries",
    "load_native_library",
    "DonorLedgerRow",
    "FeatureMathReceipt",
    "format_receipt_markdown",
    "generate_bulk_feature_receipt",
    "generate_feature_receipt",
    "generate_proteomics_feature_receipt",
    "render_replay_python",
    "render_replay_r",
    "verify_receipt_replay",
    # Wave 2-3 Domain APIs (lazy-forwarded from quickmaffs.plugins)
    *_LAZY_PLUGIN_EXPORTS.keys(),
    *_LAZY_MODULES,
    "fit_f_dist_robustly",
]
