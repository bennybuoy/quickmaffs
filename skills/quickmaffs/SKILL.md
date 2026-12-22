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

QuickMAFFS requires **only NumPy** (zero SciPy, zero pandas, zero AnnData required in minimal Python environments). Check installation and native C++20 libraries via CLI: `python3 -m quickmaffs doctor` and `python3 -m quickmaffs verify`.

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

## Step 2: Pre-Flight Data Integrity & QC Checklist (Run Before Modeling)

Before fitting any statistical model on a public or clinical dataset, run these fast, zero-assumption integrity checks on the raw matrices and metadata:

1. **Exact matrix-vs-metadata alignment:** Never assume matrix rows/columns are in the same order as a metadata table. Align explicitly by sample/cell ID and verify exact library sums against metadata total-count columns (e.g. `nCount_RNA`) before fitting.
2. **Multi-panel / multi-batch gene coverage:** Check whether different slides, runs, or batches use different gene/protein panels. Restrict cross-batch analyses to the shared panel rather than treating unmeasured panel genes as biological zeros, and strip control probes (`NegPrb*`, `Negative*`, `SystemControl*`, `NegCodeword*`, ERCC spike-ins) before biological DE/spatial fits.
3. **Sample / sex-label swap audit (RNA/multi-omic cohorts):** Whenever `Sex` metadata and sex-chromosome markers (`RPS4Y1`, `DDX3Y`, `KDM5D`, `UTY`, `XIST`) are present, verify per-sample concordance against labelled `Sex`. In single-cell or spatial tumour cohorts, check across both epithelial AND non-epithelial (immune/stromal) lineages: discordant `RPS4Y1`/`XIST` across **every** lineage and FOV indicates a whole-sample label swap, whereas low epithelial `RPS4Y1` with high immune/stromal `RPS4Y1` indicates somatic tumour loss of Y (LOY).
4. **Spatial protein-stain vs RNA marker concordance (imaging spatial):** On CosMx/Xenium/multiplex cohorts with protein morphology columns (`Mean.PanCK`, `CD45`, `CD68`, `CD3`, membrane/nuclear stains), do **not** stop at overall slide medians or missingness counts. Compute **per-slide and per-FOV** rank correlation or epithelial-vs-non-epithelial AUROC between each stain and its canonical RNA marker (e.g. `Mean.PanCK` vs `EPCAM`/`KRT8` or epithelial cell class). Flat or inverted (`r < 0` / `AUROC < 0.5`) channels expose collapsed staining, autofluorescence, or inverted/backwards-read slides even when RNA counts are completely valid.
5. **Spatial negative-control probe audit (both compartment AND global spikes):** Run `quickmaffs.audit_spatial_negative_controls(counts, gene_names, neg_mask, is_target, donors, background_covariate)` and inspect **both** `flagged_features` (compartment-enriched probes) AND `flagged_global_spikes` (single negative probes eating `>= 0.5%` of a donor's total library or spiking `>= 20x` above median negative probes uniformly across tissues).
6. **Quality-flag & batch-confounding audit:** Before filtering on upstream labels such as `Quality == "High"` or dropping batches:
   - Cross-tabulate QC labels and batch/slide/hospital IDs against clinical arms using `quickmaffs.confounding_preflight_gate()` (VIF/collinearity) and `quickmaffs.confined_normal_guard(is_tumor=..., batch=...)` (batch-confined normal traps).
   - Check whether a `Quality` flag imposes an **upper-tail** count/area cutoff (which can silently strip large proliferating cells) or drops 100% of one clinical subgroup.
7. **Clinical / longitudinal / proteomics integrity checks:** Check survival status coding and competing-event fractions before choosing Cox vs Fine-Gray; inspect extreme single-visit recording spikes in longitudinal labs before fitting unweighted LME; check TMT plex-vs-arm balance and sample mode shifts in proteomics; check whether splicing counts have zero-coverage introns or unbalanced mutation carriers.

---

## Step 3: Pick the Exact Wrapper (Python & R)

| Domain / Data | Python Entry Point | R Entry Point (`library(quickmaffs)`) | Replaces |
| :--- | :--- | :--- | :--- |
| **Bulk RNA-seq** | `quickmaffs.run_de_dataframe(counts_df, meta_df, formula, contrast=...)` or `quickmaffs.run_de(counts, X, contrast, clusters=...)` | `quickmaffs_de(dds_or_counts, formula = ..., contrast = ...)` | `DESeq2`, `edgeR`, `limma-voom` |
| **Cancer Mode Oncology** | `quickmaffs.run_oncology_de(...)`, `confined_normal_guard(...)`, `run_composition_controlled_de(...)` | `quickmaffs_oncology(...)` | Bulk tumour-normal DE + manual stroma checks |
| **Streaming `.h5ad` / scRNA-seq** | `quickmaffs.run_streaming_h5ad(path, formula, contrast, cluster_col=..., mode="pseudobulk"\|"manifold")` | Python recommended (`h5py`) | `anndata` + `decoupler` + `edgeR`, cell-level `Scanpy` |
| **In-memory `AnnData`** | `quickmaffs.run_de_anndata(adata, formula, contrast=..., singlecell_mode="auto"\|"manifold")` | Python recommended | `Scanpy` / `pydeseq2` |
| **Competing-Risks / Cox Survival** | `quickmaffs.run_survival_dataframe(expr_df, clinical_df, time_col=..., status_col=..., cluster_col=..., mode="finegray"\|"cox")` | `quickmaffs_survival(...)` | `survival::finegray`, `cmprsk` |
| **Longitudinal Landmarking** | `quickmaffs.run_longitudinal_dataframe(...)`, `LongitudinalTrajectoryEncoder` | `quickmaffs_longitudinal(...)` | `lme4::lmer` + `survival::coxph` |
| **Spatial Gradients & Niches** | `quickmaffs.run_spatial_anndata(...)`, `run_spatial_gradient_cr2(...)`, `run_spatial_multidf_spectral_cr2(...)`, `summarize_spatial_border_peaks(...)`, `run_spatial_lr_niche_cr2(...)` | Python recommended | `SPARK-X`, `Squidpy` |
| **CRISPR Perturb-seq** | `quickmaffs.run_perturb_anndata(adata, guide_col=..., target_col=..., nt_label=...)` or `run_perturb_v4_cr2(...)` | Python recommended | Cell-level `Scanpy` / `MAST` |
| **Single-Cell Multiome** | `quickmaffs.run_multiome_mudata(mdata, donor_col=..., cell_type_col=...)` or `run_multiome_peak_gene_cr2(...)` | Python recommended | `Signac::LinkPeaks` |
| **Clinical TMT / DIA Proteomics** | `quickmaffs.run_proteomics_dataframe(intensity_df, design_df, formula, contrast, cluster_col=..., mnar=True)` or `run_tmt_plex_proteomics(...)` | `quickmaffs_proteomics(...)` | `limma` + `duplicateCorrelation`, `DEqMS` |
| **Alternative Splicing / DTU** | `quickmaffs.run_splicing_counts(counts_k, counts_n, design_df, formula, contrast, intron_cluster_ids=..., donor_col=...)` | `quickmaffs_splicing(...)` | `edgeR::diffSpliceDGE`, `satuRn` |

---

## Step 4: Mandatory Guardrails & Zero-SciPy / Spatial Patterns

1. **Always cluster on the true biological replicate:** Pass `(1 | donor)` in the formula or `cluster_col="donor_id"` / `donor_col="donor_id"` / `cluster_col="hospital"` / `cluster_col="plex_id"`. Never treat individual cells, spatial spots, or repeated patient visits as independent replicates.
2. **Zero-SciPy / zero-pandas usage:**
   - Construct sparse count matrices without SciPy via `quickmaffs.SparseCSR(data, indices, indptr, shape)` (or `SparseCSC`; convert orientation via `.T.tocsr()`, and subset rows/columns in `O(nnz)` via `csr.slice(rows=..., cols=...)`).
   - `quickmaffs.design_from_formula(formula, meta_dict)` works directly on a plain Python `dict` of NumPy arrays (zero `pandas` required), and wrapper `res["summary"]` falls back cleanly to a plain column `dict` when `pandas` is absent.
   - `run_de_dataframe()` / `run_de()` expect `(genes x samples)` raw counts. For continuous `log2` microarrays or pre-logged non-count RNA-seq matrices, use `run_proteomics_dataframe(..., mnar=False)` (filtering out unexpressed `>= 50%` zero-floor rows first for clean variance priors).
3. **Bulk RNA-seq & multi-contrast:**
   - `contrast` and `contrasts` are mutually exclusive. For categorical factors pass `("var", "case", "ref")`; for numeric binary/continuous columns pass `contrast="var"`. Cast integer-coded batch columns (e.g. `COHORT = 1..5`) to strings before passing to formulas so they are encoded as categorical dummies rather than a linear trend.
   - For paired donor bulk cohorts (`1:1` tumour-normal across many donors), prefer `~ condition + (1 | donor)` CR2 clustering over fixed-effect donor dummies (`~ condition + donor`), which can drop thousands of genes to pair-level zero separation.
   - For multiple contrasts on one cohort, pass `contrasts={"name": ("var", "case", "ref"), ...}` once so QuickMAFFS shares one GLM fit and CR2 cache.
   - **`gamma_scale = 0.25` is already the built-in default** across `run_de`, `run_streaming_h5ad`, `run_oncology_de`, and R `quickmaffs_de` (representing an unmeasured `+/- 0.25 log2` ~ `+/- 19%` total-RNA shift SD, or `+/- 41%` at 2 SD; every run still returns both relative `p_comp`/`q_comp` and RNA-load-bounded `p_scale`/`q_scale` plus per-gene `gamma_star`, while `res["summary"]` `pvalue`/`qvalue` reflect the primary scale-propagated test). Leave `gamma_scale = 0.25` on standard RNA-seq without spike-ins; set `gamma_scale = 0` when you have external ERCC/SIRV spike-ins, know total mRNA per cell did not shift, or explicitly want relative-share changes only; tighten to `0.15` only in Cancer Mode with measured `tms=` or `rnamp_fold=`; raise to `0.35-0.50` only when large unmeasured hypertranscription (e.g. MYC amplification) is suspected. Respect `res["testable"]`; untestable SEs are `NaN`.
   - Opt into `norm_method="hodge", shrinkage="ash"` for asymmetric bulk DE storms (`>= 30` testable genes, typically `N <= 300`; pairwise Hodge scales `O(N^2 G)`, so prefer default `unbiased` on large `N > 500` bulk or multi-cell-type pseudobulk cohorts). Note: when `modal_ambiguous == True` (e.g. comparing two distinct cell types where `> 50%` of genes move), QuickMAFFS emits a `UserWarning` and widens `gamma_scale_effective` safely; compare with `norm_method="unbiased"` for cell-type contrasts.
4. **Cancer Mode oncology:**
   - Run `quickmaffs.confined_normal_guard(is_tumor=..., batch=...)` first on tumour-normal cohorts to catch hospital/TSS batch traps.
   - Do **not** manually tighten `gamma_scale` to `0.15` when you only have DNA purity + ploidy (`run_oncology_de` intentionally retains `0.25` unless measured `tms=` or `rnamp_fold=` is supplied; raise `max_iter=100` on high-`p` multi-batch oncology designs if genes hit the 50-iter default).
   - Use `run_composition_controlled_de()` with lineage marker panels (e.g., CAF/stroma) and 1:1 caliper matching to separate tumour-intrinsic hits from stromal confounding.
   - For 12%-26% amplicon/ectopic drivers (e.g. `ERBB2`) on tumour-heavy cohorts with a powered normal panel (`n_ctrl >= 10`), supplement default label-blind `detect_subpopulation_drivers(..., threshold_mode="pooled")` with `threshold_mode="control"`.
5. **Spatial transcriptomics (CosMx / Xenium / Visium):**
   - **Orientation:** Low-level engines (`run_spatial_gradient_cr2`, `run_spatial_multidf_spectral_cr2`, `summarize_spatial_border_peaks`, `run_spatial_lr_niche_cr2`, `audit_spatial_negative_controls`) take **gene-by-cell `(G, N)`** `SparseCSR` or dense arrays. `run_spatial_anndata` takes cell-by-gene `(N, G)` inside `adata.X` (and accepts a lightweight duck-typed object with `.X`, `.obs`, `.var`, `.obsm["spatial"]` when `anndata` is not installed).
   - **Automatic boundary distance:** Pass `domain_col="niche", target_domain="Tumor", reference_domain="Stroma"` to `run_spatial_anndata` (or `domain_labels=..., target_domain=..., reference_domain=...` to `run_spatial_gradient_cr2`) so QuickMAFFS computes exact signed Euclidean boundary distance automatically - do not substitute a crude binary indicator unless testing an explicit binary contrast.
   - **Scale to full cohorts with FOV-level `section_ids` and pinned BLAS threads:** On multi-FOV imaging slides (CosMx/Xenium), pass **donor-nested FOV section IDs** (`section_ids = Donor|Slide|FOV`, or `Donor|Slide` when a slide mixes multiple donors) and convert pixel coordinates to microns first so spatial defaults (`border_half_width=25.0`, `deep_threshold=40.0`) match physical units. Pin **`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`** even on single-process multi-FOV spatial Nyström runs (prevents 10x-18x OpenBLAS thrashing on `(2000, 256)` SVD/QR). Do not panic-subsample a 500k-cell cohort down to 1,400 cells.
   - **Always pass `background_covariate=cell_area`** when cell area is available: omitting area can shift stromal spatial slopes substantially when cell sizes differ across compartments.
   - **Non-monotonic border walls & L-R niches:** Use `run_spatial_multidf_spectral_cr2(..., spline_df=3)` + `summarize_spatial_border_peaks(...)` (note: `decay_scale` dict keys match `res_multidf["donor_ids"]`, or also pass `section_ids=...`) for interface-peaking genes, and `run_spatial_lr_niche_cr2(...)` for donor-replicated paracrine ligand-receptor co-gradients.
   - **Spatial p-value glossary:** Primary donor-replicated partial conjunction is `p_pc_dir` / `q_pc_bh` on 1-df gradient (or `p_pc` / `q_pc_bh` on multi-df splines; default replication threshold `r = ceil(2P/3)` for `P >= 2`, configurable via `r=`); `p_donor_signflip` / `q_donor_signflip_bh` is the secondary donor sign-flip test. Report them distinctly and never label sign-flip hits as partial-conjunction passes.
6. **Single-cell `.h5ad` streaming vs continuous manifold:**
   - Under strong mega-donor cell-count imbalance (`10x-50x`) + donor correlation, prefer `mode="pseudobulk"`.
   - For CELLxGENE raw counts, pass `x_key="raw/X"` (strictly binds `/raw/var` in `pseudobulk`/`cell_cr2`; QuickMAFFS warns if `/X` contains negative/non-integer values while `/raw/X` exists). Pass `cell_mask=` to filter QC-failed cells, outlier donors, or subgroups out-of-core without copying the `.h5ad`.
   - Note: `cell_type_col="cell_type"` creates `(donor, cell_type)` pseudobulk units clustered by `cluster_col` without automatically adding `cell_type` to `formula`; include `+ cell_type` in `formula` if adjusting for lineage means.
   - `mode="manifold"` returns `p_global` and `p_omni` (not `p_comp`), and does not feed `generate_streaming_feature_receipt()`.
7. **Survival & longitudinal:**
   - `status_col` integer coding for Fine-Gray is `0 = censored, 1 = primary event, 2 = competing event` (verify classic dataset coding such as Mayo `pbcseq`, where `1=transplant, 2=death`, and recode before fitting); for `mode="cox"` pass binary `0 = censored, 1 = event`.
   - Feature rows in `run_survival_dataframe` must be finite (impute or drop missing values per feature first). When clustering many matched strata (`H > 100`), pass **`tau2_fixed=0.0`** to bypass dense `(H, H)` Laplace frailty REML while retaining CR2 cluster variance, or use `cluster_col=None` for unclustered patient-level sandwich SEs.
   - On clinical EHR labs with extreme recording spikes, pass `lme_robust="student_t", lme_df=4.0` (automatically falls back to Gaussian EM on discrete zero-atom/binary scales or variance collapse). Always inspect `slope_identifiable` and `n_patients_observed`: on asynchronous multi-lab EHR panels where a test is only measured in `< 80%` of patients (e.g. `fib4`), fit that sparse lab separately on its observed patient subset to avoid informed-presence prior-mean imputation bias. Note that unclustered `run_longitudinal_dataframe(..., cluster_col=None)` sets `donor_evidence=None`; use years (or multiply `log_hr_slope * SD(gamma_blup)`) when reporting longitudinal slope log-HRs.
   - For cross-validated survival models, use `LongitudinalTrajectoryEncoder(landmark_time=...).fit(...)` / `.transform(...)` to guarantee zero post-landmark and zero test-batch leakage.
8. **Alternative splicing, Perturb-seq & Multiome:**
   - **Splicing (`run_splicing_counts`):** Set `design_df.index` to sample IDs; pass per-feature intron clusters via **`intron_cluster_ids=`** (used by `ql_cm`) and sample/donor clusters via **`donor_col=`**. Never pass donor IDs to `cluster_ids`. Note: `generate_splicing_feature_receipt` supports two-arm designs (`donor_two_arm`), not covariate-stratified two-arm designs (`donor_stratified_two_arm`).
   - **Perturb-seq (`run_perturb_anndata` / `run_perturb_v4_cr2`):** `run_perturb_v4_cr2` expects `(genes, cells)` CSR and defaults to `gamma_scale=0.0` (pass `gamma_scale=0.25` for scale-robust screening); `nt_label` accepts either a string or a list of control labels (e.g. `["non-targeting", "gene_desert"]`). For 100+ target genome-wide screens, set `compute_exact_perm=False` during screening and generate Layer 2 receipts on top hits.
   - **Multiome (`run_multiome_peak_gene_cr2`):** Low-level API expects `(features, cells)` CSR for both RNA and ATAC (`SparseCSR.T.tocsr()`) and finite `peak_gc` (filter out alt-contig `NaN` GC peaks via `np.isfinite(peak_gc)`). Note that `auto_confounders=True` with `cell_states` residualizes out cell-state indicators (testing within-cell-type donor co-variation), whereas `auto_confounders=False` with explicit technical `W` retains cross-cell-type regulatory variation under donor CR2 SEs. For `500k+`-pair genome-wide scans, run with `n_bg_peaks=0` first and run `n_bg_peaks=100` on candidate genes, reporting `p_trans_z_cal` alongside `p_trans_emp`.
9. **Proteomics & cross-cohort meta-analysis:**
   - Input `intensity_df` is `log2` intensities (`proteins x samples`); keep `mnar=True` for clinical TMT/DIA dropout.
   - If calling `quickmaffs.plugins.cross_cohort.run_tmt_plex_proteomics` directly, watch for mode-shift warnings or pass `normalization="mode"`.
   - In `quickmaffs.plugins.cross_cohort.meta_analyze_cohorts`, include `"testable"` masks when available (if omitted, SEs `>= 5e5` are filtered automatically).
10. **R helper conventions (`library(quickmaffs)`):**
    - `quickmaffs_de()` accepts `matrix`/`data.frame` + `col_data` OR Bioconductor `DESeqDataSet` / `SummarizedExperiment` / `DGEList` directly, preserves R `factor` `relevel()` reference levels automatically, and returns a standard R `data.frame` with receipt metadata attached.
    - Pin an explicit Python environment on HPC servers via `QUICKMAFFS_PYTHON=/path/to/python` or `quickmaffs_use_python("/path/to/python")`.

---

## Step 5: Export & Verify Base-R Math Receipts

For headline discoveries in clustered workflows, export a Layer 2 Base-R verification receipt and verify its replay (`verify_r=True` when `Rscript` is on `PATH`, or `verify_r=False` for isolated Python replay):

```python
# Bulk / AnnData / Cancer Mode (pass contrast_name=... for multi-contrast fits and gene_ids=... if naming by gene)
rec = quickmaffs.generate_bulk_feature_receipt(res, feature=0, counts=counts_df)

# Spatial gradient / multi-df / L-R receipts
rec_sp = quickmaffs.generate_spatial_gene_receipt(res_sp, feature="EPCAM")
rec_lr = quickmaffs.generate_spatial_lr_receipt(res_lr, pair="COL1A1->ITGB1")  # also accepts feature=...

# Proteomics / microarray receipts (auto-populates effect, se, df, p_param, q_val)
rec_prot = quickmaffs.generate_proteomics_feature_receipt(res_prot, feature="MLH1")

# Other modalities: generate_streaming_feature_receipt, generate_finegray_feature_receipt,
# generate_splicing_feature_receipt, generate_perturb_feature_receipt, generate_multiome_pair_receipt,
# or generic generate_feature_receipt(res["donor_evidence"], feature=...)
ver = quickmaffs.verify_receipt_replay(rec, verify_r=False)
print(quickmaffs.format_receipt_markdown(rec))
print(quickmaffs.render_replay_r(rec))
```

```r
# R (1-based index or feature name string; set verify_r = TRUE to execute Rscript live)
rec <- quickmaffs_receipt(res, feature = res$feature_id[1], verify_r = TRUE)
cat(rec$replay_r)
```

Key `FeatureMathReceipt` attributes: `feature_id`, `modality`, `n_donors`, `p_param`, `p_exact`, `donor_ledger` (list of `DonorLedgerRow` dataclass objects with `.donor_id`, `.orth_score`, `.influence_pct`), `verification_scope`, and `verifies_raw_estimator`.

**Honest verification scope:** Always distinguish **Layer 1** (`audits/verify_all_receipts.py`, verifying raw-estimator math parity against textbook scripts and R) from **Layer 2** (`rec.verification_scope == "cluster_score_replay"`, `rec.verifies_raw_estimator == False`, where vanilla Base R independently verifies the exported cluster-score statistic, saddlepoint tail, and exact/Monte Carlo permutation counts when applicable; it does not refit the upstream GLM or partial-conjunction model from raw counts).
