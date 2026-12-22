<p align="center">
  <img src="docs/assets/quickmaffs_puffer_duck.jpg" width="180" alt="QuickMAFFS Puffer-Jacket Duck Mascot" />
</p>

<h1 align="center">QuickMAFFS</h1>

<p align="center"><strong><code>quickmaffs v1.0.0</code></strong> (<em>Multi-modal Audited Fast Finite-Sample Statistics</em>)</p>

<p align="center">
  <a href="https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf"><img src="https://img.shields.io/badge/Paper-PDF-1b4965.svg" alt="Paper PDF" /></a>
  <a href="https://doi.org/10.5281/zenodo.25255461"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25255461-1e40af.svg" alt="Zenodo DOI" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs/blob/main/LICENSE"><img src="https://img.shields.io/badge/Licence-MIT-2a9d8f.svg" alt="Licence: MIT" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs#installation"><img src="https://img.shields.io/badge/SciPy-Zero%20Dependency-0f766e.svg" alt="Zero SciPy" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs#installation"><img src="https://img.shields.io/badge/Platforms-Linux%20x86--64%20%7C%20macOS%20arm64-334155.svg" alt="Linux x86-64 and Apple Silicon macOS arm64" /></a>
</p>

**Fast, cluster-robust statistical inference in Python & R (C++20 core) for large, messy, multi-donor biomedical datasets.**

Modern genomics and clinical cohorts routinely collect thousands of cells, spots, splice junctions, or mass-spectrometry measurements per patient, CRISPR guide, or TMT plex. Standard tools built for small homogeneous lab experiments often treat technical measurements as independent biological replicates, mistake tumour stromal contamination for tumour-intrinsic differential expression, run out of RAM opening million-cell `.h5ad` atlases, or glue together fragile R and Python pipelines with no audit trail.

`QuickMAFFS` replaces that patchwork with one compiled C++20/OpenMP engine (requiring only Python and NumPy; **zero SciPy dependency**), drop-in wrappers for Python (`DataFrame`, `AnnData`, `MuData`, `SpatialData`, on-disk `.h5ad`) and R/Bioconductor (`matrix`, `data.frame`, `DESeqDataSet`, `SummarizedExperiment`, `DGEList`), and standalone **Base-R verification receipts** so any collaborator or reviewer can independently replay your test statistics in vanilla R.

> **Who this is for (and who it isn't):** QuickMAFFS is built for **large, noisy, clustered, many-covariate cohorts** (clinical cohorts, multi-donor atlases, TCGA-style oncology, multi-centre survival, multi-plex TMT proteomics, CRISPR screens). If you are running a tidy, unclustered `4 vs 4` cell-line or inbred-mouse experiment without outliers or clustering, `edgeR` and `limma-voom` were built for that regime and already work well there.

---

## Installation

Prebuilt wheels bundle all seven C++20/OpenMP libraries for **Linux x86-64** (`manylinux_2_28_x86_64`) and **Apple Silicon macOS** (`macosx_12_0_arm64`, with bundled `libomp`). Requires Python `>= 3.10` and `numpy >= 1.24` (optional `h5py` for direct `.h5ad` streaming and `pandas` for DataFrame helpers).

```bash
# Prebuilt wheel (Linux x86-64 or Apple Silicon macOS arm64; zero SciPy)
pip install quickmaffs

# With on-disk .h5ad streaming support (adds h5py)
pip install "quickmaffs[streaming]"

# Check native libraries and run the 18 built-in mathematical verification gates (~2 s)
quickmaffs doctor
quickmaffs verify
```

**Using R / Bioconductor?** Install the thin R helper package (wraps the exact same compiled engine in-process via `reticulate`, accepting R matrices/data frames plus `DESeqDataSet`, `SummarizedExperiment`, and `DGEList` objects directly). Modern `reticulate` auto-provisions the `quickmaffs` wheel via `py_require("quickmaffs")`; on older `reticulate` or shared HPC servers, run `pip install quickmaffs` in your Python environment and optionally pin it with `quickmaffs_use_python("/path/to/python")`:

```r
remotes::install_github("bennybuoy/quickmaffs", subdir = "r")
library(quickmaffs)
```

**Using a coding agent?** Install the portable Agent Skill ([`skills/quickmaffs/SKILL.md`](https://github.com/bennybuoy/quickmaffs/blob/main/skills/quickmaffs/SKILL.md)) for Claude Code, Codex, Antigravity, Cursor, OpenClaw, or Hermes:

```bash
npx skills add bennybuoy/quickmaffs
```

<details>
<summary>Building from source, Clang builds, and CPU portability details</summary>

Prebuilt Linux x86-64 wheels target portable baseline x86-64 (`-march=x86-64 -mtune=generic`, `GLIBC_2.23`, verified on older pre-AVX2 Xeon servers) and automatically dispatch AVX2/AVX-512 SIMD instructions at runtime when supported by the host CPU.

```bash
# Build from source (compiles all 7 C++20 shared libraries automatically)
git clone https://github.com/bennybuoy/quickmaffs.git
cd quickmaffs
pip install .

# Optional: build with Clang on Linux (requires clang + libomp-dev)
CXX=clang++ pip install .

# Optional: tune native binaries specifically for the current machine
QUICKMAFFS_NATIVE_OPT=1 pip install .
```

</details>

---

## Choose Your Section

| Section | Your Data / Question | Replaces | Main Entry Points |
| :--- | :--- | :--- | :--- |
| [**1. Bulk RNA-seq & Cancer Mode**](#1-bulk-rna-seq--cancer-mode) | Multi-donor bulk counts, many-covariate designs, TCGA/tumour-normal cohorts with purity, ploidy, or stroma confounding | `DESeq2`, `edgeR`, `limma-voom` | `run_de_dataframe`, `run_oncology_de` (R: `quickmaffs_de`, `quickmaffs_oncology`) |
| [**2. Single-Cell & Streaming**](#2-single-cell--streaming) | Million-cell `.h5ad` atlases on laptop RAM; donor pseudobulk or cluster-free continuous manifold DE | `AnnData` + `decoupler` + `edgeR`, cell-level `Scanpy` | `run_streaming_h5ad`, `run_manifold_de`, `run_de_anndata` |
| [**3. Survival & Longitudinal**](#3-survival--longitudinal) | Multi-hospital competing-risks survival; repeated clinical lab measurements linked to time-to-event | `survival::finegray`, `cmprsk`, `lme4` + `coxph` | `run_survival_dataframe`, `run_longitudinal_dataframe` (R: `quickmaffs_survival`, `quickmaffs_longitudinal`) |
| [**4. Spatial, Perturb-seq, Multiome & Splicing**](#4-spatial-perturb-seq-multiome--splicing) | Spatial tumour-border gradients, guide-clustered CRISPR screens, scATAC+scRNA cis-linkage, alternative splicing | `SPARK-X`, `Squidpy`, `Signac::LinkPeaks`, `edgeR::diffSpliceDGE` | `run_spatial_anndata`, `run_perturb_anndata`, `run_multiome_mudata`, `run_splicing_counts` (R: `quickmaffs_splicing`) |
| [**5. Clinical Proteomics**](#5-clinical-proteomics) | Multi-plex TMT or DIA protein intensities with missing-not-at-random (MNAR) dropout | `limma` + `duplicateCorrelation`, `DEqMS` | `run_proteomics_dataframe` (R: `quickmaffs_proteomics`) |
| [**6. Base-R Math Receipts**](#6-base-r-math-receipts) | Independent per-feature verification scripts that execute in vanilla `Rscript` | Ad-hoc manual spot checks | `generate_bulk_feature_receipt`, `generate_streaming_feature_receipt`, `generate_feature_receipt` (R: `quickmaffs_receipt`) |

> **For Biostatisticians & Methodologists:** Want the full mathematical craft log for each section above (why standard estimators break, what we tried first that failed, and the exact equations that worked)? Read the six dedicated essays in [`docs/methods/README.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/methods/README.md).

---

## 10-Line Quickstart

Stream a million-cell `.h5ad` atlas straight from disk as donor pseudobulk in ~2 GiB RAM (requires `h5py`) and print a standalone Base-R verification receipt for the top gene:

```python
import numpy as np
import quickmaffs

res = quickmaffs.run_streaming_h5ad(
    "cohort_atlas.h5ad",
    formula="~ disease + age",
    contrast=("disease", "case", "ctrl"),
    cluster_col="donor_id",
    x_key="X",          # use x_key="raw/X" for CELLxGENE raw counts
    mode="pseudobulk",
)

# p_comp: compositional p-value (use p_scale for global RNA-load-bounded p-values)
top_gene = res["gene_ids"][int(np.nanargmin(res["p_comp"]))]
receipt = quickmaffs.generate_streaming_feature_receipt(res, feature=top_gene)
print(quickmaffs.render_replay_r(receipt))
```

---

## Migration Cheat Sheet (Before & After)

Domain wrappers accept standard `pandas.DataFrame` / NumPy / `dict` inputs (tabular workflows) or `AnnData` / `MuData` / `SpatialData` objects (single-cell and spatial workflows). Call `quickmaffs.to_dataframe(res, feature_ids=...)` for a tidy `pandas.DataFrame` (or a plain dict of NumPy arrays if `pandas` is not installed).

### 1. Bulk RNA-seq & Cancer Mode

Outlier-resistant (Huberised) Negative Binomial GLM with small-sample bias-corrected cluster-robust standard errors (`CR2`), single-pass multi-contrast fitting, and fast C++20 variance scaling for many-covariate designs. Defaults automatically to `gamma_scale = 0.25` (prior SD in `log2` units, bounding plausible `+/- 19%` unmeasured global total-RNA load shifts; always returns both relative `p_comp` and scale-bounded `p_scale` plus per-gene `gamma_star`; set `gamma_scale = 0` when spike-ins are present or for relative-only tests), with optional compositional-shift-resistant normalisation and empirical-Bayes LFC shrinkage (`norm_method="hodge"`, `shrinkage="ash"`).

```r
# Before (R: DESeq2, no donor CR2 or global RNA-load uncertainty bounds)
dds <- DESeqDataSetFromMatrix(counts, colData, design = ~ condition + batch)
res <- results(DESeq(dds), contrast = c("condition", "tumor", "normal"))

# After in R (1 line - accepts counts + colData OR your existing dds / SummarizedExperiment / DGEList)
# gamma_scale = 0.25 is built in by default (set gamma_scale = 0 for spike-ins / relative-only)
res <- quickmaffs_de(
  dds,
  formula = ~ condition + batch + (1 | donor),
  contrast = c("condition", "tumor", "normal")
)
```

```python
# After in Python (1 line - counts_df is genes x samples; gamma_scale=0.25 default built in)
res = quickmaffs.run_de_dataframe(
    counts_df, meta_df, "~ condition + batch + (1 | donor)",
    contrast=("condition", "tumor", "normal"),
)
table = res["summary"]  # tidy DataFrame ready to inspect

# Single-pass multi-contrast (shares one GLM fit and CR2 cache across all contrasts)
res_mc = quickmaffs.run_de_dataframe(
    counts_df, meta_df, "~ condition + batch + (1 | donor)",
    contrasts={
        "tumor_vs_norm": ("condition", "tumor", "normal"),
        "met_vs_norm": ("condition", "met", "normal"),
    },
)
tidy_df = res_mc["summary"]  # stacked across all contrasts with a leading "contrast" column
```

**Cancer Mode** (tumour purity/ploidy, tumour-specific total mRNA scaling [`TmS`], cis-CNV dosage offsets, hospital tissue-source-site [`TSS`] batch traps, and stromal composition control):

```python
# 1. Check whether normals are confined to a subset of hospital/TSS batches
guard = quickmaffs.confined_normal_guard(is_tumor=is_tumor, batch=tss_batch)

# 2. Cis-CNV & purity-aware oncology DE (also available in R via quickmaffs_oncology())
# Pass measured tms= or rnamp_fold= to tighten gamma_scale to 0.15; without them, safe gamma_scale=0.25 is kept
onc = quickmaffs.run_oncology_de(
    counts, X, contrast, is_tumor=is_tumor,
    purity=purity, ploidy_tumor=ploidy, cn_total=cn_matrix,
    batch=tss_batch, clusters=patient_ids,
)

# 3. Separate cell-intrinsic tumour drivers from CAF/stromal artefacts
# Uses collinearity (variance inflation factor, VIF) guards + 1:1 caliper matching
comp = quickmaffs.run_composition_controlled_de(
    counts, is_case=is_tumor, gene_names=gene_names,
    lineage_panels={"mycaf": ["ACTA2", "FAP", "COL11A1", "POSTN", "CTHRC1"]},
    clusters=patient_ids, caliper_panel="mycaf",
)
```

### 2. Single-Cell & Streaming

Stream million-cell `.h5ad` atlases directly off disk in ~2 GiB peak RAM without loading dense matrices into memory, either as donor pseudobulk (`mode="pseudobulk"`) or cluster-free continuous manifold Donor-CR2 (`mode="manifold"`).

```python
# Before (Python + R glue: opening a 12.2 GB .h5ad in AnnData takes ~41-43 GiB RAM)
import anndata
adata = anndata.read_h5ad("cohort_atlas_1.26m.h5ad")
# ... aggregate to pseudobulk -> export CSV -> load into R edgeR / DESeq2
```

```python
# After (QuickMAFFS: ~2.1 GiB peak RAM off disk, 0.0 difference vs backed AnnData; requires h5py)
res = quickmaffs.run_streaming_h5ad(
    "cohort_atlas_1.26m.h5ad", "~ disease",
    contrast=("disease", "case", "ctrl"),
    cluster_col="donor_id", x_key="X", mode="pseudobulk",
)

# Cluster-free Continuous Manifold Donor-CR2 (global + smooth spectral modes + rare niches)
res_mf = quickmaffs.run_streaming_h5ad(
    "cohort_atlas_1.26m.h5ad", "~ disease",
    contrast=("disease", "case", "ctrl"),
    cluster_col="donor_id", mode="manifold", basis="within_donor_pca",
)
# Also works on in-memory AnnData via quickmaffs.run_de_anndata(adata, ..., singlecell_mode="manifold")
```

### 3. Survival & Longitudinal

Native C++20 `O(N)` prefix-sum Fine-Gray competing-risks regression with hospital-clustered `CR2` / Mundlak frailty, plus strict zero-immortal-time longitudinal landmarking with robust Student-t variational Bayes EM (`VB-EM`, `lme_robust="student_t"`) and conditional `slope | level` testing.

```r
# Before (R: gene-by-gene loop over survival::finegray + coxph, ~1+ hr for 17k genes)
fg <- finegray(Surv(time, status_factor) ~ gene_g + age, data = df, etype = "cancer")
fit <- coxph(Surv(fgstart, fgstop, fgstatus) ~ gene_g + age + cluster(hospital), data = fg, weights = fgwt)

# After in R (1 line - status_col: 0 = censored, 1 = primary event, 2 = competing event)
res_surv <- quickmaffs_survival(
  expr_mat, clinical_df,
  time_col = "time_years", status_col = "status",
  cluster_col = "hospital", covariate_cols = "age", mode = "finegray"
)
```

```python
# After in Python (multi-hospital Fine-Gray competing risks)
# status_col coding: 0 = censored, 1 = primary event, 2 = competing event
res_surv = quickmaffs.run_survival_dataframe(
    expr_df, clinical_df,
    time_col="time_years", status_col="status",
    cluster_col="hospital", covariate_cols=["age"], mode="finegray",
)

# Longitudinal biomarker trajectories with hard landmark firewall + conditional slope | level
# (Also available in R via quickmaffs_longitudinal())
res_long = quickmaffs.run_longitudinal_dataframe(
    obs_df, surv_df,
    patient_col="patient_id", obs_time_col="visit_year",
    value_cols=["bilirubin", "protime"],
    surv_time_col="time_years", status_col="event",
    landmark_time=1.0, cluster_col="hospital", covariate_cols=["age"],
    endpoint="cox", lme_robust="student_t", lme_df=4.0,
)
summary_df = res_long["summary"]  # includes slope_identifiable, beta_slope_given_level, p_slope_given_level

# Leak-free out-of-sample encoder for cross-validated survival models
enc = quickmaffs.LongitudinalTrajectoryEncoder(landmark_time=1.0, lme_robust="student_t").fit(
    train_obs_pids, train_obs_times, train_obs_Y, train_patient_ids=train_pids,
)
test_feats = enc.transform(test_obs_pids, test_obs_times, test_obs_Y, target_patient_ids=test_pids)
```

### 4. Spatial, Perturb-seq, Multiome & Splicing

Donor-replicated spatial gradients, guide-clustered CRISPR Perturb-seq with leave-one-guide-out (`LOGO`) off-target checks, donor-clustered single-cell multiome cis-linkage via double/debiased ML (`DML-CR2`), and native C++20 quasi-likelihood multinomial / beta-binomial (`QL-CM` / `QL-BB`) alternative splicing.

```python
# Spatial transcriptomics: donor-replicated Matern spectral gradient on sparse CSR (zero SciPy via quickmaffs.SparseCSR)
# Either supply precomputed boundary_dist via gradient_col, or let QuickMAFFS compute signed boundary distance
# automatically via domain_col + target_domain + reference_domain (use FOV-level section_col on multi-FOV CosMx/Xenium)
res_sp = quickmaffs.run_spatial_anndata(
    adata, mode="gradient", donor_col="donor_id", section_col="donor_slide_fov",
    domain_col="niche", target_domain="Tumor", reference_domain="Stroma",
    background_covariate=cell_area,
)
# Also available: run_spatial_gradient_cr2 (direct gene-by-cell CSR), run_spatial_multidf_spectral_cr2,
# summarize_spatial_border_peaks, run_spatial_lr_niche_cr2, and audit_spatial_negative_controls

# CRISPR Perturb-seq: guide-level CR2 + exact guide permutations + LOGO off-target flagging
res_pt = quickmaffs.run_perturb_anndata(
    adata, guide_col="guide_id", target_col="target_gene", nt_label="non-targeting",
)

# Single-cell Multiome (scATAC + scRNA): donor-clustered cross-fitted DML-CR2 + trans decoys
res_mo = quickmaffs.run_multiome_mudata(
    mdata, donor_col="donor_id", cell_type_col="cell_type", window_bp=250000,
)

# Alternative Splicing / DTU: native C++20 QL-CM / QL-BB with zero-coverage masking & donor CR2
# (Also available in R via quickmaffs_splicing())
# counts_k_df: junction/inclusion counts; counts_n_df: cluster totals (can be None with intron_cluster_ids)
res_spl = quickmaffs.run_splicing_counts(
    counts_k_df, counts_n_df, design_df, "~ genotype",
    contrast=("genotype", "sf3b1_mut", "wt"),
    intron_cluster_ids=intron_clusters, donor_col="donor_id",
)
```

### 5. Clinical Proteomics

Plex-clustered `CR2` with hierarchical 16-point Gauss-Hermite (`GH-16`) missing-not-at-random (`MNAR`) censoring, preventing TMT plex-block missingness from creating false positives.

```r
# Before (R: limma + duplicateCorrelation; leaks plex-block missingness and ignores MNAR)
corfit <- duplicateCorrelation(expr_mat, design, block = meta$plex_id)
fit <- eBayes(lmFit(expr_mat, design, block = meta$plex_id, correlation = corfit$consensus))

# After in R (1 line - expr_mat is log2 protein intensities, proteins x samples)
res_prot <- quickmaffs_proteomics(
  expr_mat, meta, ~ condition,
  contrast = c("condition", "tumor", "normal"),
  cluster_col = "plex_id", mnar = TRUE
)
```

```python
# After in Python (intensity_df is log2 protein intensities, proteins x samples)
res_prot = quickmaffs.run_proteomics_dataframe(
    intensity_df, design_df, "~ condition",
    contrast=("condition", "tumor", "normal"),
    cluster_col="plex_id", mnar=True,
)
```

### 6. Base-R Math Receipts

Every major modality exports a `FeatureMathReceipt` containing the degrees-of-freedom decomposition, the scale-robustness breakpoint (`gamma_star`: the minimum unmeasured global RNA-load shift needed to overturn the hit), a per-donor evidence ledger with leave-one-donor-out sensitivity, and a self-contained **vanilla Base-R script** (`Rscript --vanilla`, zero CRAN or Bioconductor packages) that independently recomputes the cluster score test and saddlepoint tail (plus exact or Monte Carlo permutation counts when applicable):

```r
# In R: works on any clustered quickmaffs_*() result (set verify_r = TRUE to execute Rscript live)
rec <- quickmaffs_receipt(res, feature = res$feature_id[1])
cat(rec$replay_r)
```

```python
# In Python: Bulk, AnnData, or Cancer Mode (feature takes a 0-based index or gene name string)
rec = quickmaffs.generate_bulk_feature_receipt(
    res, feature=0, counts=counts_df,
)
print(quickmaffs.format_receipt_markdown(rec))
print(quickmaffs.render_replay_r(rec))
```

QuickMAFFS labels verification scope honestly across two layers:

- **Layer 1 (Raw-estimator parity):** Independent textbook scripts and raw-R reference suites verify the underlying GLM, Fine-Gray, quadrature, and streaming math directly (`Base-R CR2` parity `8.3e-16`; `survival::finegray` parity `<= 1.2e-11` synthetic / `5.85e-9` across 20 unpenalised METABRIC gene fits). Run the 14-check Layer 1 suite with live R enforcement via `QUICKMAFFS_REQUIRE_R=1 python audits/verify_all_receipts.py --require-r`.
- **Layer 2 (Per-discovery Base-R receipts, `quickmaffs/receipts.py`):** Given a feature's exported donor-score vector, vanilla Base R independently verifies the cluster-level statistic and saddlepoint tail (and exact/Monte Carlo permutation counts where enabled). It does not re-fit the upstream GLM or Fine-Gray model from raw matrices inside R (that is covered by Layer 1).

---

## Headline Benchmarks (`quickmaffs v1.0.0`)

All metrics below come from clean-room runs on `quickmaffs v1.0.0` with zero SciPy. Full cohort tables, methods, and per-study breakdowns are in the [Technical Report PDF](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf) and [Master Validation Dossier](https://github.com/bennybuoy/quickmaffs/blob/main/docs/MASTER_VALIDATION_DOSSIER_PUBLIC.md).

| Domain / Benchmark | QuickMAFFS `v1.0.0` Result | Baseline Comparison / Verification |
| :--- | :--- | :--- |
| **Bulk Oncology (`TCGA-BRCA`, `16.4k x 1,200`)** | **`0 / 0 / 0`** false positives across 3 real label permutations (`gamma_scale=0.25`); `9.6 s` unclustered robust SEs (`HC3`) / `19.7 s` cluster-robust SEs (`CR2`); #1 top-2000 split-half gene concordance (`0.8785`). | vs `DESeq2 1.54.2` (`1,380 / 496 / 713` FPs; `1.55.18` devel: `1,238 / 646 / 614`) and `edgeR 5.1.3` (`1,624 / 1,001 / 917` FPs); isolates `12/12` benchmark cell-intrinsic pan-cancer drivers across 33 TCGA cohorts and flags stromal CAF confounders via 1:1 caliper matching. |
| **Many-Covariate & Multi-Contrast Bulk (5 published cohorts)** | `TCGA-STAD` (`33.5k x 198`, `181` paired fixed effects): **`11.05 s`** (`364 MiB` RSS); `ARCHS4` (`40.5k x 1,075`, `128` covariates, `16` contrasts): **`258.7 s`** (`2.23 GiB` RSS). | **`2.09x` faster** than `limma 4.1.4` (`540 s`) on `ARCHS4`; `< 40 ms` collinearity (`VIF`) preflight; exact testable counts and `< 6.1e-12` parity vs reference fits. |
| **Million-Cell `.h5ad` Streaming (1.26M Lupus PBMCs, `12.22 GB`)** | **`1.82 GiB`** peak RAM (`2.10 GiB` via `run_streaming_h5ad`; `605.5 MiB` steady-state RSS) across all `30,172` genes and `261` donors. | **`0.00`** exact numerical difference over `1.00B` nonzeros vs `anndata backed="r"` and `142.6 GiB` float32 dense Colab reference (`284.1 GiB` float64 footprint). |
| **Continuous Manifold scRNA-seq (Perez Lupus, `236k` cells, `60` donors)** | **`159.3 s`**, **`1.30 GiB`** peak RAM (zero `AnnData`, zero `SciPy`); recovers `12/12` core interferon-stimulated genes (`ISGs`, `18/21` extended) + `9` local-state-only hits; `0/0/0` FDR-adjusted FPs on 30-donor null splits. | Eliminates cell-level pseudoreplication (`50%` to `60%` null FPs in naive cell tests) and stops pure curved-trajectory abundance shifts from faking DE (`0` FPs vs `309` in global pseudobulk); `0/6` sign inversions when `40%` of genes shift in one direction. |
| **Cox PH & Competing-Risks Survival (`METABRIC` & `TCGA`)** | Clustered Cox PH (`5k` genes, `500` patients, `33` hospitals) in **`0.31 s`** (`0.76 s` 1-thread; `0.38 s` with 2-df crossing); Fine-Gray (`200` genes) in **`0.28 s` to `0.40 s`**; `0/500` METABRIC and `0/54` TCGA null FPs. | **`50x` to `157x` faster** than R `survival::coxph` (`strata+cluster` / `+cox.zph`; `0` null FPs vs up to `91` LUAD / `391` BRCA in R) and **`251x` to `364x` faster** than R `survival::finegray` (`101.3 s`), matching R to `0.00` (unpenalised Cox) and `5.85e-9` (METABRIC Fine-Gray). |
| **Longitudinal Landmarking (Mayo NAFLD `110k` obs & PBC)** | **`3.85 s`**; `0` post-landmark leakage (`0.0` diff under `+20 SD` future corruption); conditional `slope \| level` + leak-free encoder. | Huberised / Student-t `VB-EM` resists a transient single-visit lab outlier (`id = 93`) in Mayo `pbcseq` that caused unadjusted cluster SEs (`CR0`) in R to flip sign (`p = 5.10e-8`). |
| **Clinical TMT & MNAR Proteomics (CPTAC Endometrial)** | **`1`** null FP across 10 physical plex nulls; `0/1,000` FDR-adjusted FPs on 16-plex MNAR nulls at `86.0%` power (`4.44%` FDR). | vs `335` FPs (`limma 4.1.5`) and `34` FPs (`limma 4.1.5::duplicateCorrelation`). |
| **Pan-Cancer `SF3B1` Splicing (19 TCGA cohorts, `6,438` patients)** | Recovers `67/69` known `SF3B1` cryptic targets (Darman et al., panel FDR < 0.05; `AUROC = 0.9891`); `0/1,421` negative-control (non-HEAT) missense FPs. | On `57k`-junction TCGA-UVM shuffled null: **`3` FPs** in `25.7 s` (2 threads) vs `50` (`edgeR 5.1.3`, `37.2 s`) and `61-67` (`satuRn`, `220.8 s`). |
| **Self-Verification & Cross-Platform CI** | `18/18` built-in math gates (`1.67 s`), `14/14` Layer 1 parity checks, **`224/224`** primary (`261/261` all-cohort) Base-R receipts PASS. | `323` strict zero-SciPy CI tests passing on portable Linux x86-64 (GCC & Clang) and Apple Silicon macOS `arm64`. |

---

## Runnable Examples (`examples/`)

All four examples generate small synthetic datasets, run in under 5 seconds on CPU with zero SciPy, verify the isolated Python receipt replay, and print a Base-R replay receipt preview (call `render_replay_r(rec)` for the full script, or pass `verify_r=True` to execute R live):

| Example | What It Demonstrates | Command |
| :--- | :--- | :--- |
| [`examples/01_bulk_and_streaming_h5ad.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/01_bulk_and_streaming_h5ad.py) | Bulk RNA-seq DE + on-disk `.h5ad` streaming (`h5py` required) + Base-R receipts | `python examples/01_bulk_and_streaming_h5ad.py` |
| [`examples/02_survival_and_longitudinal.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/02_survival_and_longitudinal.py) | Multi-hospital Fine-Gray survival + longitudinal landmark `slope \| level` | `python examples/02_survival_and_longitudinal.py` |
| [`examples/03_spatial_perturb_multiome.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/03_spatial_perturb_multiome.py) | Spatial gradients, CRISPR Perturb-seq, and Multiome peak-to-gene linkage | `python examples/03_spatial_perturb_multiome.py` |
| [`examples/04_proteomics_and_splicing.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/04_proteomics_and_splicing.py) | TMT-plex `GH-16` MNAR proteomics + alternative splicing (`QL-CM` / `QL-BB`) | `python examples/04_proteomics_and_splicing.py` |

---

## Honest Limits & Tradeoffs

- **Starts from count or intensity tables:** QuickMAFFS is a statistical inference engine, not a read aligner or peak caller. Alignment (`STAR`, `Cell Ranger`), peak calling, and mass-spectrometry peptide quantification still happen upstream.
- **Not built for tiny, clean `4 vs 4` bench studies:** QuickMAFFS is built for large, noisy, multi-donor, or clinical cohorts. For a tidy, unclustered `4 vs 4` cell-line or mouse experiment without outliers, `edgeR` and `limma-voom` were designed for that regime and already work well.
- **Fewer false positives means fewer hits when replicates are scarce:** Putting error bars honestly at the donor, guide, or hospital level is deliberately conservative when you only have 3 CRISPR guides per target or 5 hospital cohorts. You will see fewer raw hits than cell-level or unclustered tools because those extra calls are largely pseudoreplication.
- **Use pseudobulk when one donor dominates a single-cell atlas:** If a few donors contribute 10x to 50x more cells than everyone else, stick with `mode="pseudobulk"` rather than cell-level models so one mega-donor does not dominate the fit.
- **Targeted panels under 30 genes need an explicit scale reference:** Automatic compositional shift detection (`norm_method="hodge"`) needs at least 30 expressed genes to tell a global shift apart from noise. For tiny targeted panels, pass housekeeping genes or spike-ins as explicit `size_factors` (and set `gamma_scale` to bound any remaining unmeasured global shift).

*(For deeper statistical edge cases, rare-subclone cutoffs, and parameter guards, see [`AGENTS.md`](https://github.com/bennybuoy/quickmaffs/blob/main/AGENTS.md) and the [Technical Report PDF](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf).)*

---

## Documentation & Deep Dives

- **For Biostatisticians & Methodologists (6 Section-by-Section Craft Notes):** [`docs/methods/README.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/methods/README.md) (what we tried, what broke, and the exact equations across all six sections)
- **Technical Report (17-page PDF):** [`paper/QuickMAFFS_v1_Technical_Report.pdf`](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf)
- **Full 9-Benchmark Validation Dossier:** [`docs/MASTER_VALIDATION_DOSSIER_PUBLIC.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/MASTER_VALIDATION_DOSSIER_PUBLIC.md)
- **Mathematical Method Receipts (`00` to `12`):** [`docs/math_receipts/INDEX.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/math_receipts/INDEX.md)
- **Verified Literature & Equation References:** [`docs/VERIFIED_REFERENCES.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/VERIFIED_REFERENCES.md)
- **Portable Agent Skill (for Claude Code, Codex, Antigravity, Cursor, OpenClaw, Hermes):** [`skills/quickmaffs/SKILL.md`](https://github.com/bennybuoy/quickmaffs/blob/main/skills/quickmaffs/SKILL.md)
- **Coding Agent & Power-User Reference (exact schemas, flags, edge-case guards):** [`AGENTS.md`](https://github.com/bennybuoy/quickmaffs/blob/main/AGENTS.md)

---

## Development Timeline & Acknowledgements

QuickMAFFS was built independently from late November 2026 across bulk RNA-seq, oncology, streaming `.h5ad` single-cell, competing-risks/longitudinal survival, spatial transcriptomics, Perturb-seq, multiome, proteomics, and splicing. After OpenEvidence published `isocline` on 16 December 2026, we adopted and extended its continuous-manifold, Pairwise-Hodge, and asymmetric ASH ideas (under MIT Licence) as a seventh C++20 module:

| Date | Milestone |
| :--- | :--- |
| **30 Nov 2026** | Initial architecture and statistical specification drafted (Huberised NB-GLM, Bell-McCaffrey cluster-robust `CR2`, global RNA-load scale bounds `gamma_scale`). |
| **4 Dec 2026** | Core native C++17/OpenMP engine, Python package, and initial core mathematical tests committed. |
| **6-15 Dec 2026** | Built out clinical Fine-Gray survival and longitudinal landmarking, TMT/GH-16 MNAR proteomics, pan-cancer `SF3B1` splicing, spatial gradients, CRISPR Perturb-seq, single-cell multiome, Cancer Mode oncology, out-of-core million-cell `.h5ad` streaming, and standalone Base-R receipts. |
| **16 Dec 2026 (`06:54-13:26 UTC`)** | Packaged as `QuickMAFFS v1.0.0` across 6 native libraries (expanded to 7 on 17 Dec), all 9 public benchmarks (including Cancer Mode), Linux x86-64 and Apple Silicon macOS wheels, and Zenodo draft DOI `10.5281/zenodo.25255461` (nearly 3 hours before OpenEvidence created `isocline` at `16:09 UTC` and released `v0.1.0` at `16:44 UTC` on 16 Dec 2026). |
| **17 Dec 2026 (`01:04 UTC`)** | Upgraded the native core to C++20 and added a 7th library (`libquickmaffs_manifold`) integrating and extending `isocline`'s continuous-manifold, Pairwise-Hodge, and asymmetric ASH methods with bounded-RAM disk streaming, Huberised NB + Donor-CR2, and modal-ambiguity safety. |
| **18-21 Dec 2026** | Landed multi-cohort field hardening (many-covariate C++20 Schur/Woodbury CR2, single-pass multi-contrast, `< 40 ms` VIF preflight, Student-t VB-EM + leak-free `LongitudinalTrajectoryEncoder`, 10/10-modality Base-R receipts, pan-cancer field fixes, `run_de_dataframe()`, thin R/Bioconductor `r/` package, and portable Agent Skill). |

The continuous manifold geometry (within-donor state PCA, Coifman-Lafon `alpha = 1` landmark operator, within-donor tangent debiasing, direct standardisation, paired 2-pole smooth spectral modes, Weighted Simes omnibus, and Nystrom cell-level isoclines), the Pairwise-Hodge signed-NB-deviance shift estimator, and the asymmetric unimodal scale-mixture empirical-Bayes shrinkage in `libquickmaffs_manifold`, `quickmaffs/hodge_gauge.py`, and `quickmaffs/plugins/manifold.py` were inspired by Alexander Tarashansky and OpenEvidence's [`isocline`](https://github.com/openevidence/isocline) (MIT Licence). QuickMAFFS extends these methods with bounded-RAM chunked disk streaming, Fisher-consistent Huberised NB + exact Bell-McCaffrey Donor-CR2 variance, a Safe Modal-Ambiguity Guard near the 50% compositional cliff, exact deep-tail continued-fraction ASH moments and Stephens `s_value` computation, and a strict zero-SciPy C++20/OpenMP implementation.

---

## Citation & Licence

`QuickMAFFS` is released under the [MIT Licence](https://github.com/bennybuoy/quickmaffs/blob/main/LICENSE) (Copyright (c) 2026 Ben Kamholtz). Citation metadata in CFF 1.2.0 format are in [`CITATION.cff`](https://github.com/bennybuoy/quickmaffs/blob/main/CITATION.cff).
