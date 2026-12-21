---
name: quickmaffs
description: >-
  Run cluster-robust, outlier-resistant statistical inference across bulk RNA-seq,
  Cancer Mode oncology, million-cell .h5ad streaming and continuous-manifold single-cell DE,
  competing-risks and longitudinal survival, spatial transcriptomics, CRISPR Perturb-seq,
  single-cell multiome, clinical TMT/MNAR proteomics, and alternative splicing using QuickMAFFS
  (Python or R/Bioconductor), and export standalone vanilla Base-R verification receipts.
---

# QuickMAFFS Statistical Inference Skill

Use `quickmaffs` (Python `pip install quickmaffs`, or R `remotes::install_github("bennybuoy/quickmaffs", subdir = "r")`) for large, noisy, clustered, or multi-donor biomedical datasets where standard tools underestimate biological-replicate variance, choke on RAM, or collapse under outliers and compositional shifts.

---

## Step 1: Scope Check (Use QuickMAFFS vs Legacy Tools)

- **Use QuickMAFFS when:**
  - Data are clustered by patient, donor, hospital, CRISPR guide, or TMT plex (multiple cells, spots, junctions, visits, or samples per biological unit).
  - Bulk designs have many covariates/fixed effects (`p > 16`), multiple contrasts, outliers, tumour purity/ploidy/stroma confounding, or global RNA-load shifts.
  - Opening a single-cell `.h5ad` atlas exceeds laptop/workstation RAM (streams directly off disk in ~2 GiB peak RAM).
  - You need clinical Fine-Gray competing risks, leak-free longitudinal landmarking, MNAR proteomics, `SF3B1`/DTU splicing, or reviewer-verifiable Base-R receipts.
- **Prefer `edgeR` / `limma-voom` instead when:**
  - The study is a small, clean, unclustered `4 vs 4` cell-line or inbred-mouse experiment without outliers or clustering.
  - A downstream workflow strictly requires a batch-corrected count matrix rather than direct differential inference.

---

## Step 2: Pick the Exact Wrapper (Python & R)

| Domain / Data | Python Entry Point | R Entry Point (`library(quickmaffs)`) | Replaces |
| :--- | :--- | :--- | :--- |
| **Bulk RNA-seq** | `quickmaffs.run_de_dataframe(counts_df, meta_df, formula, contrast=...)` | `quickmaffs_de(dds_or_counts, formula = ..., contrast = ...)` | `DESeq2`, `edgeR`, `limma-voom` |
| **Cancer Mode Oncology** | `quickmaffs.run_oncology_de(...)`, `confined_normal_guard(...)`, `run_composition_controlled_de(...)` | `quickmaffs_oncology(...)` | Bulk tumour-normal DE + manual stroma checks |
| **Streaming `.h5ad` / scRNA-seq** | `quickmaffs.run_streaming_h5ad(path, formula, contrast, cluster_col=..., mode="pseudobulk"\|"manifold")` | Python recommended (`h5py`) | `anndata` + `decoupler` + `edgeR`, `isocline` |
| **In-memory `AnnData`** | `quickmaffs.run_de_anndata(adata, formula, contrast=..., singlecell_mode="auto"\|"manifold")` | Python recommended | `Scanpy` / `pydeseq2` |
| **Competing-Risks / Cox Survival** | `quickmaffs.run_survival_dataframe(expr_df, clinical_df, time_col=..., status_col=..., cluster_col=..., mode="finegray"\|"cox")` | `quickmaffs_survival(...)` | `survival::finegray`, `cmprsk` |
| **Longitudinal Landmarking** | `quickmaffs.run_longitudinal_dataframe(...)`, `LongitudinalTrajectoryEncoder` | `quickmaffs_longitudinal(...)` | `lme4::lmer` + `survival::coxph` |
| **Spatial Gradients** | `quickmaffs.run_spatial_anndata(adata, mode="gradient", donor_col=..., gradient_col=...)` | Python recommended | `SPARK-X`, `Squidpy` |
| **CRISPR Perturb-seq** | `quickmaffs.run_perturb_anndata(adata, guide_col=..., target_col=..., nt_label=...)` | Python recommended | Cell-level `Scanpy` / `MAST` |
| **Single-Cell Multiome** | `quickmaffs.run_multiome_mudata(mdata, donor_col=..., cell_type_col=...)` | Python recommended | `Signac::LinkPeaks` |
| **Clinical TMT / DIA Proteomics** | `quickmaffs.run_proteomics_dataframe(intensity_df, design_df, formula, contrast, cluster_col=..., mnar=True)` | `quickmaffs_proteomics(...)` | `limma` + `duplicateCorrelation`, `DEqMS` |
| **Alternative Splicing / DTU** | `quickmaffs.run_splicing_counts(counts_k, counts_n, design_df, formula, contrast, intron_cluster_ids=..., donor_col=...)` | `quickmaffs_splicing(...)` | `edgeR::diffSpliceDGE`, `satuRn` |

---

## Step 3: Mandatory Guardrails (Avoid Known Footguns)

1. **Always cluster on the true biological replicate:** Pass `(1 | donor)` in the formula or `cluster_col="donor_id"` / `donor_col="donor_id"` / `cluster_col="hospital"` / `cluster_col="plex_id"`. Never treat individual cells, spatial spots, or repeated patient visits as independent replicates.
2. **Bulk RNA-seq & multi-contrast:**
   - Input orientation for `run_de_dataframe` / `run_de` is `(genes x samples)`.
   - `contrast` and `contrasts` are mutually exclusive. For multiple contrasts on the same cohort, pass `contrasts={"name": ("var", "case", "ref"), ...}` once so QuickMAFFS shares one GLM fit and CR2 cache.
   - Report both compositional (`p_comp`, `q_comp`) and global RNA-load-bounded (`p_scale`, `q_scale` at `gamma_scale=0.25`) results, plus `gamma_star`. Respect `res["testable"]`; untestable SEs are clean `NaN`.
   - For severe asymmetric DE storms (`>= 30` testable genes), opt into `norm_method="hodge", shrinkage="ash"`.
3. **Cancer Mode oncology:**
   - Run `quickmaffs.confined_normal_guard(is_tumor=..., batch=...)` first on tumour-normal cohorts to catch hospital/TSS batch traps.
   - Do **not** manually tighten `gamma_scale` to `0.15` when you only have DNA purity + ploidy (`run_oncology_de` intentionally retains `0.25` unless measured `tms=` or `rnamp_fold=` is supplied).
   - Use `run_composition_controlled_de()` with lineage marker panels (e.g., CAF/stroma) and 1:1 caliper matching to distinguish tumour-intrinsic hits from stromal confounding.
4. **Single-cell `.h5ad` streaming vs continuous manifold:**
   - Under strong mega-donor cell-count imbalance (`10x-50x`) + donor correlation, prefer `mode="pseudobulk"`.
   - For CELLxGENE raw counts, pass `x_key="raw/X"` (strictly binds `/raw/var` in `pseudobulk`/`cell_cr2`).
   - `mode="manifold"` returns `p_global` and `p_omni` (not `p_comp`), and does not feed `generate_streaming_feature_receipt()`.
5. **Survival & longitudinal:**
   - `status_col` integer coding for Fine-Gray is `0 = censored, 1 = primary event, 2 = competing event`.
   - On clinical EHR labs with extreme recording spikes, pass `lme_robust="student_t", lme_df=4.0` (automatically falls back to Gaussian EM on discrete zero-atom ordinal scales). Always check `slope_identifiable`.
   - For cross-validated survival models, use `LongitudinalTrajectoryEncoder(landmark_time=...).fit(...)` / `.transform(...)` to guarantee zero post-landmark and zero test-batch leakage.
6. **Alternative splicing (`run_splicing_counts` / `quickmaffs_splicing`):**
   - Pass per-feature intron clusters via **`intron_cluster_ids=`** (used by `ql_cm`) and sample/donor clusters via **`donor_col=`**. Never pass donor IDs to `cluster_ids`.
7. **Proteomics & cross-cohort meta-analysis:**
   - Input `intensity_df` is `log2` intensities (`proteins x samples`); keep `mnar=True` for clinical TMT/DIA dropout.
   - If calling `quickmaffs.plugins.cross_cohort.run_tmt_plex_proteomics` directly, watch for mode-shift warnings or pass `normalization="mode"`.
   - In `quickmaffs.plugins.cross_cohort.meta_analyze_cohorts`, include `"testable"` masks when available (if omitted, SEs `>= 5e5` are filtered automatically).
8. **R helper conventions (`library(quickmaffs)`):**
   - `quickmaffs_de()` accepts `matrix`/`data.frame` + `col_data` OR Bioconductor `DESeqDataSet` / `SummarizedExperiment` / `DGEList` directly, preserves R `factor` `relevel()` reference levels automatically, and returns a standard R `data.frame` with receipt metadata attached.
   - Pin an explicit Python environment on HPC servers via `QUICKMAFFS_PYTHON=/path/to/python` or `quickmaffs_use_python("/path/to/python")`.

---

## Step 4: Export & Verify Base-R Math Receipts

For headline discoveries in clustered workflows, export a Layer 2 Base-R verification receipt and verify its replay:

```python
# Python (bulk / AnnData / Cancer Mode; pass 0-based index or gene name string)
rec = quickmaffs.generate_bulk_feature_receipt(res, feature=0, counts=counts_df)
ver = quickmaffs.verify_receipt_replay(rec, verify_r=False)  # set verify_r=True when Rscript is installed
print(quickmaffs.render_replay_r(rec))
```

```r
# R (1-based index or feature name string; set verify_r = TRUE to execute Rscript live)
rec <- quickmaffs_receipt(res, feature = res$feature_id[1], verify_r = TRUE)
cat(rec$replay_r)
```

**Honest verification scope:** Always distinguish **Layer 1** (`audits/verify_all_receipts.py`, verifying raw-estimator math parity against textbook scripts and R) from **Layer 2** (`rec.verification_scope == "cluster_score_replay"`, `rec.verifies_raw_estimator == False`, where vanilla Base R independently verifies the exported cluster-score statistic, saddlepoint tail, and exact/Monte Carlo permutation counts when applicable).
