---
name: quickmaffs
description: >-
  Run cluster-robust, outlier-resistant statistical inference across bulk RNA-seq
  (including small-n, sparse zero-inflated, multi-contrast, and geometric/TREAT),
  Cancer Mode oncology, continuous microarray/proteomics, few-cluster GLMM-EB,
  million-cell .h5ad streaming, post-selection count thinning & Besag-Clifford MC,
  competing-risks and longitudinal survival, spatial transcriptomics & AEL donor EL,
  CRISPR Perturb-seq, single-cell multiome, joint RNA+MNAR proteomics, alternative
  splicing, and genome-wide coupled-prior causal sensitivity using QuickMAFFS
  (Python or zero-Python native R), plus standalone vanilla Base-R receipts.
---

# QuickMAFFS v1.1.0 Statistical Inference Skill

Use `quickmaffs` (Python `pip install quickmaffs`, or zero-Python native R `R CMD INSTALL r` / `remotes::install_github("bennybuoy/quickmaffs", subdir = "r")`) for finite-sample, cluster-robust, outlier-resistant differential inference across small-`n` and large multi-donor biomedical cohorts.

QuickMAFFS requires **only NumPy** in Python (zero SciPy, zero pandas, zero AnnData required; **16 compiled C99/C++20/OpenMP libraries**) and **zero Python / zero `reticulate`** in R (**27 registered native `.Call()` routines / 31 exported R functions**, with `22/22` C/C++ source files in `r/src/` mirrored byte-for-byte with `native/`). Check installation and built-in verification gates via CLI: `python3 -m quickmaffs doctor` and `python3 -m quickmaffs verify` (`21/21` zero-SciPy gates).

---

## Step 1: Scope Check (Choosing the Right QuickMAFFS Mode)

- **QuickMAFFS covers both small-`n` and large clustered studies:**
  - **Small-`n` unclustered bulk (`3v3`-`8v8`, clean, spiked, or sparse/zero-inflated):** Default `run_de()` (`eb_mode="auto"`, Phipson-Smyth `robust_two_sided` empirical Bayes with `d0_cap=50`) delivers outlier-resistant, FDP-tight arithmetic NB-Huber inference; pass `estimand="geometric"` (`run_log_wls_de`, TMM + exact-zero-residual-df `voom` WLS + adaptive Huber-M + exact McCarthy-Smyth `TREAT`) for `log2`-CPM geometric fold changes and sparse/zero-inflated small-`n` designs.
  - **Clustered / multi-donor / many-covariate cohorts:** Biological units are patient, donor, hospital, CRISPR guide, or TMT plex (`clusters=` / `(1 | donor)` / `run_glmm_reml_eb`).
  - **Multi-group designs (`>= 3` groups):** Opt into `ortho_multi="on", fdr_method="np_lfdr"` for `+5` to `+9.4 pp` TPR at lower FDP (`ortho_multi="on"` alone is an exact `0.0`-ULP no-op on 2-group designs; note `fdr_method="np_lfdr"` still applies empirical-Bayes local FDR to `q_comp`/`q_scale` on 2-group designs).
  - **Out-of-core single-cell, post-selection thinning, spatial AEL, joint RNA+MNAR proteomics, survival, splicing, and coupled-prior confounding sensitivity:** All supported natively in C99/C++20 and R.
- **Only step outside QuickMAFFS when:** A downstream workflow strictly requires an upstream read aligner, peak caller, or batch-corrected count matrix rather than statistical inference.

---

## Step 2: Pre-Flight Data Integrity & QC Checklist (Run Before Modelling)

1. **Exact matrix-vs-metadata alignment:** Align sample/cell IDs explicitly and verify library sums against metadata totals (`nCount_RNA`) before fitting.
2. **Multi-panel / multi-batch gene coverage:** Restrict cross-batch analyses to the shared measured panel rather than encoding unmeasured genes as zeros, and strip negative-control probes (`NegPrb*`, `Negative*`, `SystemControl*`, `NegCodeword*`, ERCC spike-ins) before biological fits.
3. **Sample / sex-label swap audit:** Check `RPS4Y1`, `DDX3Y`, `KDM5D`, `UTY`, `XIST` against labelled `Sex`. In tumour single-cell/spatial data, check both epithelial and immune/stromal lineages to separate whole-sample swaps from somatic loss of Y (LOY).
4. **Spatial protein-stain vs RNA concordance:** Compute per-slide and per-FOV rank correlation or compartment AUROC between morphology channels and canonical RNA markers (`r < 0` or `AUROC < 0.5` flags collapsed staining or orientation artefacts).
5. **Spatial negative-control audit:** Run `quickmaffs.audit_spatial_negative_controls(counts, gene_names, neg_mask, is_target, donors, background_covariate)` and inspect both `flagged_features` and `flagged_global_spikes`.
6. **Collinearity & batch-confounding audit:** Run `quickmaffs.confounding_preflight_gate()` (VIF/collinearity) and `quickmaffs.confined_normal_guard(is_tumor=..., batch=...)` before dropping batches or filtering on upstream QC flags.
7. **Clinical / proteomics / splicing integrity checks:** Verify Fine-Gray status coding (`0=censored, 1=primary, 2=competing`), inspect single-visit lab outliers, check TMT plex-vs-arm balance and sample mode shifts, and check zero-coverage introns.

---

## Step 3: Exact Entry Points (Python & Zero-Python Native R)

| Domain / Task | Python Entry Point | Native R Entry Point (`library(quickmaffs)`, zero Python) |
| :--- | :--- | :--- |
| **Bulk RNA-seq (arithmetic NB-Huber or geometric `voom`+`TREAT`)** | `quickmaffs.run_de_dataframe(counts_df, meta_df, formula, contrast=...)` or `quickmaffs.run_de(counts, X, contrast, eb_mode="auto", estimand="arithmetic"\|"geometric", lfc_threshold=0.0)` | `quickmaffs_de(dds_or_counts, formula = ..., contrast = ...)` |
| **Continuous Microarray / Pre-Logged Omics** | `quickmaffs.run_continuous_de(Y, X, contrast=..., c_huber="adaptive", eb_robust=True, eb_trend="auto")` | `quickmaffs_continuous_wls_huber(Y, X, contrast, weights = NULL, c_huber = NULL)` |
| **Cancer Mode Oncology** | `quickmaffs.run_oncology_de(...)`, `confined_normal_guard(...)`, `run_composition_controlled_de(...)` | `quickmaffs_oncology(...)` |
| **Few-Cluster Repeated Measures & TMT `GLMM-EB`** | `quickmaffs.glmm_eb.run_glmm_reml_eb(Y, X, contrast, cluster_id)` / `run_glmm_pair_eb(...)` | `quickmaffs_glmm_eb_fit(Y, X, contrast, cluster, ...)`, `quickmaffs_glmm_pair_eb(...)`, `quickmaffs_glmm_crossed_eb(...)` |
| **Clinical TMT / DIA / Bridge-TMT / Crossed GLMM** | `quickmaffs.run_proteomics_dataframe(...)`, `run_bridge_tmt_proteomics(...)`, `run_glmm_dataframe(...)` | `quickmaffs_proteomics(...)`, `quickmaffs_bridge_tmt(...)`, `quickmaffs_glmm(...)` |
| **Joint RNA + MNAR Proteomics (Crossed Donor x Plex + Calibration)** | `quickmaffs.joint_multiomic.run_joint_rna_prot(rna, protein, X, contrast, donor=..., plex=..., sample_ids=(ids_r, ids_p), tissue=(t_r, t_p), condition=(c_r, c_p), missing="dpc", dpc=..., kappa=1.0, kappa_se=..., dpc_cov=..., dpc_group=..., cal_df=...)` | `quickmaffs_joint_rna_prot(rna, protein, X, contrast, donor, ...)` |
| **Streaming `.h5ad` & Continuous Manifold scRNA-seq** | `quickmaffs.run_streaming_h5ad(path, formula, contrast, cluster_col=..., mode="pseudobulk"\|"manifold")` / `run_de_anndata(...)` | Python recommended (`h5py`) |
| **Post-Selection Count Thinning & Besag-Clifford MC** | `quickmaffs.thinning.thin_counts(y, ...)`, `thin_gaussian(...)`, `selective_de(...)`, `thinned_bimodality(counts, arm, library_size, donor=..., draws=1000000, h_stop=20)` | `quickmaffs_thin_poisson_split(...)`, `quickmaffs_thin_gaussian_split(...)`, `quickmaffs_thinned_bimodality_bc(counts, depth, arm, donor = NULL, ...)` |
| **Spatial Gradients, Donor Matching & AEL Donor EL** | `quickmaffs.run_spatial_anndata(...)`, `run_spatial_gradient_cr2(...)`, `quickmaffs.spatial_reml.spatial_plan(...)`, `spatial_de(..., inference="ael")`, `donor_el_test(effects, active_mask=..., inference="ael", adjust="BY")` | `quickmaffs_spatial_match_eval(...)`, `quickmaffs_spatial_donor_el(effects, active_mask = NULL, mu0 = 0, el_mode = "ael_bartlett_f")` |
| **Coupled-Prior & Fixed-Prior Causal Sensitivity** | `quickmaffs.causal_sens.coupled_sensitivity_bounds(theta, rss_raw, contrast_info, df_residual, *, df_prior=..., s2_prior=..., a=..., b=..., pi_z=..., panel_mode=False, frontier=True)` / `sensitivity_bounds(...)` | `quickmaffs_causal_sens_coupled(theta, rss_raw, contrast_info, df_residual, df_prior = 0, ..., panel = FALSE)` / `quickmaffs_causal_sens_bounds(...)` |
| **Competing-Risks / Cox Survival & Longitudinal Landmarking** | `quickmaffs.run_survival_dataframe(...)`, `run_longitudinal_dataframe(...)`, `LongitudinalTrajectoryEncoder` | `quickmaffs_survival(...)`, `quickmaffs_longitudinal(...)` |
| **CRISPR Perturb-seq, Single-Cell Multiome & Splicing** | `quickmaffs.run_perturb_anndata(...)`, `run_multiome_mudata(...)`, `run_splicing_counts(...)` | `quickmaffs_splicing(...)` (Perturb/Multiome: Python) |
| **Certified Proof Carrier & Base-R Receipts** | `quickmaffs.proof_carrier.autopilot(...)`, `run_certified(...)`, `generate_bulk_feature_receipt(...)`, `verify_receipt_replay(...)` | `quickmaffs_proof_preflight(...)`, `quickmaffs_receipt(...)` |

---

## Step 4: Mandatory Guardrails & Exact API Conventions

1. **Always cluster on the true biological replicate:** Pass `(1 | donor)` in formulas or `clusters=` / `cluster_col=` / `cluster_id=` / `donor_col=`. Never treat individual cells, spatial spots, or repeated visits as independent replicates.
2. **Zero-SciPy / zero-pandas usage:**
   - Build sparse count matrices without SciPy via `quickmaffs.SparseCSR(data, indices, indptr, shape)` (or `SparseCSC`, `.T.tocsr()`, `.slice(rows=..., cols=...)`).
   - `quickmaffs.design_from_formula(formula, meta_dict)` works directly on a plain `dict` of NumPy arrays; `res["summary"]` falls back to a column `dict` when `pandas` is absent.
3. **Bulk RNA-seq, `eb_mode="auto"`, geometric `voom`+`TREAT`, and multi-contrast:**
   - **Orientation:** `run_de(counts, X, contrast)` and `run_de_dataframe(counts_df, meta_df, ...)` expect **`(genes x samples)`** count matrices (`G x N`) and `(N x P)` design matrix `X`.
   - `run_de()` defaults to `eb_mode="auto"` (selects Phipson-Smyth `robust_two_sided` on unclustered designs and `upward_safe` on genuinely clustered designs, with `d0_cap=50` and `[0.01, 100]` prior scale bounds). Tier-decoupled multi-contrast Kish arm leverage (with `2^-30` dyadic boundary snapping) guarantees `0.0`-ULP single-vs-joint contrast-set reproducibility when `add_pca_be=False`.
   - Use `estimand="geometric"` (`run_log_wls_de`) for `log2`-CPM geometric fold changes, exact McCarthy-Smyth `TREAT` (`lfc_threshold > 0`), or sparse/zero-inflated low-count matrices (`zero_df_adjust=True` by default, masking exact-zero fitted cells from residual df; inspect per-gene residual df at `res["eb_info"]["df_residual"]` and moderated df at top-level `res["df_eff"]`).
   - For pre-normalised continuous `log2` microarrays or continuous omics, use `quickmaffs.run_continuous_de(Y, X, contrast=..., c_huber="adaptive")` (or `run_proteomics_dataframe(..., mnar=False)` for DataFrame formulas).
   - `contrast` and `contrasts` are mutually exclusive. Cast integer-coded batch columns (`batch = 1..5`) to strings before passing to formulas.
   - Report both compositional (`p_comp`, `q_comp`) and scale-bounded (`p_scale`, `q_scale` at `gamma_scale=0.25`) results plus `gamma_star`. Respect `res["testable"]`; untestable SEs are `NaN` (untestable p-values are `NaN` in geometric mode and `1.0` in arithmetic mode).
   - Opt into `norm_method="hodge", shrinkage="ash"` for strongly asymmetric bulk differential-expression shifts (`>= 30` testable genes, typically `N <= 300`).
4. **Few-cluster repeated measures & TMT `GLMM-EB`:**
   - Call `quickmaffs.glmm_eb.run_glmm_reml_eb(Y, X, contrast, cluster_id)` on `log2`-CPM or `log2` protein matrices (`G x N`, `NA`/`NaN` supported) for per-feature FWL-REML + stratified Phipson-Smyth EB + Kenward-Roger SE/df.
   - Key return fields: `delta`, `se`, `df`, `t_stat`, `p_bh`, `q_bh`, `p_fwer`, `summary`.
5. **Coupled-prior causal sensitivity (`quickmaffs.causal_sens.coupled_sensitivity_bounds`):**
   - Required positional/per-gene inputs (length `G`): `theta` (short-fit effect), `rss_raw` (raw residual sum of squares), `contrast_info` (contrast quadratic form $c^T (X^T X)^{-1} c$), `df_residual` (residual df); plus short-fit EB prior `df_prior`, `s2_prior` and confounding parameters `a` ($R^2_{D \sim Z}$), `b` ($R^2_{Y \sim Z | D}$), `pi_z` (fraction of affected genes).
   - **Always use `p_coupled_hi` (R: `p_bracket[, 2]`)** for conservative tail certification rather than a midpoint `p`.
   - Summary mode (`panel_mode=False`) mathematically plateaus for `pi_z >= 0.5`; `panel_mode=True` uses sorted panel order statistics and gives tighter bounds than summary mode (though it can still plateau on symmetric/homogeneous RSS panels). Use `frontier=False` for fast genome-wide scans and `frontier=True` on candidate hits.
6. **Post-selection count thinning & Besag-Clifford MC (`quickmaffs.thinning`):**
   - Split raw counts via `thin_counts(Y, ...)` / `thin_csr(...)` (or Gaussian matrices via `thin_gaussian(...)`), discover clusters/trajectories on fold 0, and test on fold 1 (`selective_de(...)` or `thinned_bimodality(counts, arm, library_size, donor=..., draws=1000000, h_stop=20)`).
   - **Orientation & minimum block size:** Python `thinned_bimodality` expects integer `(cells x genes)` counts and returns `p_perm`, `q_bh`, `q_by`, `p_welch`; native R `quickmaffs_thinned_bimodality_bc(counts, depth, arm, donor=...)` expects `(genes x cells)` counts and argument `depth=`. Each donor must belong to a single arm and have `>= 24` cells (or `>= 288` cells per arm when `donor=None`). Small orbits are enumerated exactly (`hits / assignments`); larger orbits use Besag-Clifford stopping (`h_stop=20`, `draws=1_000_000`, `p_min = 1/(draws + 1)`, proven super-uniform in `formal/QuickMAFFS/Theorem11_BesagCliffordExactness.lean`).
7. **Spatial transcriptomics & Adjusted Empirical Likelihood (`quickmaffs.spatial_reml` & `run_spatial_anndata`):**
   - Low-level spatial engines take **gene-by-cell `(G, N)`** `SparseCSR` or dense arrays; `run_spatial_anndata` takes cell-by-gene `(N, G)` in `adata.X`.
   - For donor-level skewed-shock robustness, use `quickmaffs.spatial_reml.donor_el_test(effects, active_mask=..., inference="ael", adjust="BY")` (or `spatial_de(..., inference="ael")`). `effects` is `(G, D)` gene-by-donor; **`active_mask` is a 1-D length-`D` boolean donor mask** (not `G x D`); `adjust` accepts `"BY"` or `None` only (never `"BH"`), returning `p_el`, `q_by`, `effect`, `se`, `df`, `testable`. Prefer `inference="ael"` over unadjusted Owen EL when donor effects can be skewed or one-sided.
   - On multi-FOV CosMx/Xenium cohorts, pass donor-nested FOV `section_ids`, convert pixel coordinates to microns, pass `background_covariate=cell_area`, and pin `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` during Nyström spectral runs.
8. **Joint RNA + MNAR proteomics (`quickmaffs.joint_multiomic.run_joint_rna_prot`):**
   - Uses exact analytic RNA conditioning, exact 1-D/2-D Cholesky-whitened AGHQ-21 for non-detect loading rank `<= 2`, and deterministic antithetic Sobol Student-`t_7` QMC-SNIS for rank `>= 3`.
   - **Paired-mode required arguments:** pass `sample_ids=(ids_r, ids_p)`, `tissue=(tissue_r, tissue_p)`, `condition=(arm_r, arm_p)`, and RNA-protein slope `kappa` (scalar or length-`G`).
   - Pass detection-probability-curve `dpc` as shape `(3, 1)` or `(3, N)` with rows `[a0, b0, p_max]` (where `logit(P_obs / p_max) = a0 + b0 * y`, typically `p_max = 1.0`; passing `0.0` in row 3 marks 0% detection and returns `status = 7`). `status == 0` indicates a valid testable fit; read discordant shift results from `estimate`, `se`, `df`, `p`, `q`, `df_raw`, `p_scale`, `q_scale`, `gamma_star`, `status`.
   - Propagate calibration uncertainty via `kappa_se`, `dpc_cov` (packed 3-vector `[var_a, cov_ab, var_b]` or `(2, 2)` matrix, or `(3, n_groups)` per-group matrix), `dpc_group`, and `cal_df`. When supplying multi-group `dpc_cov` (`n_groups > 1`), you **must** also supply `dpc_group` unless `n_groups == n` (per-observation covariance, where `dpc_group` defaults to `0..n-1`; C, Python, and R fail closed for any other `n_groups > 1` without `dpc_group`). For small calibration panels (`n_cal <= 30`), supply feature-jackknife or bootstrap `dpc_cov`.
9. **Cancer Mode, streaming `.h5ad`, survival, longitudinal, splicing, Perturb-seq, Multiome:**
   - **Cancer Mode:** Run `confined_normal_guard()` first; retain `gamma_scale=0.25` unless measured `tms=` or `rnamp_fold=` is supplied; use `run_composition_controlled_de()` for stromal deconvolution.
   - **Streaming `.h5ad`:** Use `x_key="raw/X"` for CELLxGENE raw counts, `mode="pseudobulk"` under severe mega-donor imbalance (`10x-50x`), and note `mode="manifold"` returns `p_global`/`p_omni`.
   - **Survival & longitudinal:** Fine-Gray `status_col` is `0=censored, 1=primary, 2=competing`; set `tau2_fixed=0.0` when `H > 100` strata; pass `lme_robust="student_t", lme_df=4.0` for outlier-prone EHR labs and `LongitudinalTrajectoryEncoder` for leak-free CV.
   - **Splicing / Perturb / Multiome:** Pass `intron_cluster_ids=` (features) and `donor_col=` (samples) to `run_splicing_counts`; pass `(features, cells)` CSR to `run_perturb_v4_cr2` and `run_multiome_peak_gene_cr2` (filtering non-finite `peak_gc`).
10. **Zero-Python native R package (`library(quickmaffs)`):**
    - Compiles directly from `r/src/` (C99/C++20, zero Python / zero `reticulate`). `quickmaffs_de()` accepts `matrix`/`data.frame` + `col_data` OR `DESeqDataSet` / `SummarizedExperiment` / `DGEList`.
    - **Cross-language parity & R-vs-Python argument mappings:** All 19 `v1.1` low-level C99 R wrappers (`r/R/v20_native.R`) share the exact C99 kernels with Python and match Python to `<= 3.55e-15` max abs error across 333 numeric fields (bitwise `0.0` diff on `quickmaffs_glmm_eb_fit`, `quickmaffs_causal_sens_coupled`, `quickmaffs_spatial_donor_el`, and `quickmaffs_thinned_bimodality_bc`). Key R argument names where R differs from Python: `cluster=` (not `cluster_id=`), `depth=` (not `library_size=`), `el_mode="ael_bartlett_f"` (not `inference="ael"`; returns raw `$p_exact`, adjust in R via `p.adjust(res$p_exact, "BY")`), `panel=` (not `panel_mode=`), `winsor_lo`/`winsor_hi` (not `winsor_tail_p=`).
    - **High-level `quickmaffs_de()` parity:** High-level R `quickmaffs_de()` defaults to `eb_mode = "auto"` (matching Python `run_de()`: Phipson-Smyth `robust_two_sided` EB + leverage-adjusted `c_huber` + small-`n` sample-weight guard on unclustered designs, `upward_safe` on clustered designs; pass `eb_mode = "upward_safe"` for strict `v1.0.0` unclustered behaviour).

---

## Step 5: Export & Verify Base-R Math Receipts & Formal Proofs

Export a Layer 2 vanilla Base-R verification receipt (`Rscript --vanilla`, zero CRAN/Bioconductor packages) for headline findings (`verify_r=True` when `Rscript` is on `PATH`, `verify_r=False` for isolated Python replay):

```python
rec = quickmaffs.generate_bulk_feature_receipt(res, feature=0, counts=counts_df)
# Other receipt generators:
#   generate_spatial_gene_receipt, generate_spatial_lr_receipt,
#   generate_proteomics_feature_receipt, generate_bridge_tmt_receipt,
#   generate_glmm_receipt, generate_manifold_feature_receipt,
#   generate_streaming_feature_receipt, generate_finegray_feature_receipt,
#   generate_splicing_feature_receipt, generate_perturb_feature_receipt,
#   generate_multiome_pair_receipt, generate_feature_receipt
ver = quickmaffs.verify_receipt_replay(rec, verify_r=False)
assert ver["verified"] is True
print(quickmaffs.format_receipt_markdown(rec))
print(quickmaffs.render_replay_r(rec))
```

```r
# Native R (1-based index or feature name; set verify_r = TRUE to execute Rscript live)
rec <- quickmaffs_receipt(res, feature = res$feature_id[1], verify_r = TRUE)
cat(rec$replay_r)
```

- **Honest verification layers:** Distinguish **Layer 1** (`audits/verify_all_receipts.py` and `audits/verify_v20_r.py` in the source repository, verifying raw-estimator parity against textbook scripts and R), **Layer 2** (`FeatureMathReceipt`, vanilla Base-R replay of exported cluster-score / variance-ratio statistics), and **Formal Proofs** (`formal/QuickMAFFS/Theorem1..14.lean` in the source repository, 14 Lean 4 + Mathlib4 modules proving exact real-number/measure-theoretic theorems under standard axioms `[propext, Classical.choice, Quot.sound]`, zero `sorry`).
