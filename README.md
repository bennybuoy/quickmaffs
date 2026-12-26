<p align="center">
  <img src="docs/assets/quickmaffs_puffer_duck.jpg" width="180" alt="QuickMAFFS Puffer-Jacket Duck Mascot" />
</p>

<h1 align="center">QuickMAFFS</h1>

<p align="center"><strong><code>quickmaffs v1.1.0</code></strong> (<em>Multi-modal Audited Fast Finite-Sample Statistics</em>)</p>

<p align="center">
  <a href="https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf"><img src="https://img.shields.io/badge/Paper%20I-v1.0%20PDF-1b4965.svg" alt="Part I Technical Report PDF" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf"><img src="https://img.shields.io/badge/Paper%20II-v1.1%20Proofs%20PDF-0f4c81.svg" alt="Part II Formal Biostatistics and Proofs PDF" /></a>
  <a href="https://doi.org/10.5281/zenodo.25255460"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25255460-1e40af.svg" alt="Zenodo Concept DOI" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs/blob/main/formal/QuickMAFFS.lean"><img src="https://img.shields.io/badge/Lean%204-14%20Proofs%20%7C%200%20sorry-0d9488.svg" alt="14 Lean 4 Proofs" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs/blob/main/LICENSE"><img src="https://img.shields.io/badge/Licence-MIT-2a9d8f.svg" alt="Licence: MIT" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs#installation"><img src="https://img.shields.io/badge/SciPy-Zero%20Dependency-0f766e.svg" alt="Zero SciPy" /></a>
  <a href="https://github.com/bennybuoy/quickmaffs#installation"><img src="https://img.shields.io/badge/Native%20R-Zero%20Python%20.Call()-2563eb.svg" alt="Zero Python R Package" /></a>
</p>

**Fast, cluster-robust, formally verified statistical inference in Python & zero-Python native R (C99/C++20 core), from small-`n` clean/spiked/sparse `3v3` bulk designs to million-cell multi-donor clinical cohorts.**

Modern genomics and clinical cohorts routinely collect thousands of cells, spots, splice junctions, or mass-spectrometry measurements per patient, CRISPR guide, or TMT plex, while small-`n` bench studies suffer from single-sample outlier spikes, structural zeros, and multi-contrast coupling. Standard tools either treat technical measurements as independent biological replicates, leak false positives under skewed donor shocks and plex missingness, run out of RAM on million-cell `.h5ad` atlases, or glue together fragile Python/R pipelines with no audit trail.

`QuickMAFFS v1.1.0` replaces that patchwork with **16 compiled C99/C++20/OpenMP libraries** (requiring only Python and NumPy; **zero SciPy dependency**), a **zero-Python native R package with Bioconductor container support** (`27` registered `.Call()` routines / `31` exported R functions, zero `reticulate`, `3.55e-15` max abs R-Python parity error across 333 numeric fields on all 19 `v1.1` native C99 wrappers), **14 machine-checked Lean 4 + Mathlib4 theorem modules** (`formal/QuickMAFFS/Theorem1..14.lean`, `5,026` LOC, zero `sorry`), and standalone **Base-R verification receipts** so any collaborator or reviewer can independently replay your test statistics in vanilla R.

---

## Installation

Prebuilt wheels bundle the compiled C99/C++20/OpenMP libraries for **Linux x86-64** (`manylinux_2_28_x86_64`), **Apple Silicon macOS** (`macosx_12_0_arm64`, with bundled `libomp`), and **Windows x86-64** (`win_amd64`, with bundled MinGW UCRT64 OpenMP runtime). Requires Python `>= 3.10` and `numpy >= 1.24` (optional `h5py` for direct `.h5ad` streaming and `pandas` for DataFrame helpers).

```bash
# Prebuilt wheel (Linux x86-64, Apple Silicon macOS arm64, or Windows x86-64; zero SciPy)
pip install quickmaffs

# With on-disk .h5ad streaming support (adds h5py)
pip install "quickmaffs[streaming]"

# Check native libraries and run the 21 built-in mathematical verification gates (~3 s)
quickmaffs doctor
quickmaffs verify
```

**Using R / Bioconductor?** The native R package (`r/`) compiles directly from C99/C++20 (`26/26` shared C/C++/header files mirrored byte-for-byte with `native/`) and requires **zero Python runtime** (`R CMD check --no-manual`: `0` errors, `0` warnings, `0` notes on R 4.5.3). Run `R CMD INSTALL r` from this checkout (or `remotes::install_github("bennybuoy/quickmaffs", subdir = "r")`). It accepts R matrices and data frames plus `DESeqDataSet`, `SummarizedExperiment`, and `DGEList` objects, registering `27` native `.Call()` routines and exporting `31` R functions (`12` high-level wrappers + `19` `v1.1` C99 engine wrappers including `quickmaffs_de`, `quickmaffs_glmm_eb_fit`, `quickmaffs_causal_sens_coupled`, `quickmaffs_spatial_donor_el`, `quickmaffs_thinned_bimodality_bc`, `quickmaffs_joint_rna_prot`, `quickmaffs_proof_preflight`, `quickmaffs_receipt`, and more). See [the native R/Python overlap guide](https://github.com/bennybuoy/quickmaffs/blob/main/docs/native_r_overlap.md) and `?quickmaffs`.

**Using a coding agent?** Install the portable Agent Skill ([`skills/quickmaffs/SKILL.md`](https://github.com/bennybuoy/quickmaffs/blob/main/skills/quickmaffs/SKILL.md)) for Claude Code, Codex, Antigravity, Cursor, OpenClaw, or Hermes:

```bash
npx skills add bennybuoy/quickmaffs
```

<details>
<summary>Building from source, Clang builds, and CPU portability details</summary>

Prebuilt Linux x86-64 wheels target portable baseline x86-64 (`-march=x86-64 -mtune=generic`, `GLIBC_2.23`, verified on older pre-AVX2 Xeon servers) and automatically dispatch AVX2/AVX-512 SIMD instructions at runtime when supported by the host CPU.

```bash
# Build from source (compiles all 16 C99/C++20 shared libraries automatically)
git clone https://github.com/bennybuoy/quickmaffs.git
cd quickmaffs
pip install .

# Optional: build with Clang on Linux (requires clang + libomp-dev)
CC=clang CXX=clang++ pip install .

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
| [**5. Clinical Proteomics & Joint Multi-Omics**](#5-clinical-proteomics) | Multi-plex TMT or DIA protein intensities with MNAR dropout, dropped bridge pools, crossed/nested `GLMM-EB`, or joint RNA+MNAR proteomics with calibration uncertainty | `limma` + `duplicateCorrelation`, `DEqMS`, `lme4` | `run_proteomics_dataframe`, `run_bridge_tmt_proteomics`, `run_glmm_reml_eb`, `joint_multiomic.run_joint_rna_prot` (R: `quickmaffs_proteomics`, `quickmaffs_bridge_tmt`, `quickmaffs_glmm_eb_fit`, `quickmaffs_joint_rna_prot`) |
| [**6. Base-R Receipts, New `v1.1.0` Frontiers & Lean 4 Proofs**](#6-base-r-math-receipts) | Standalone vanilla Base-R receipts, count thinning + Besag-Clifford sequential MC, spatial AEL donor inference, genome-wide coupled-prior sensitivity bounds, certified proof carrier, and 14 Lean 4 + Mathlib4 proofs | Ad-hoc manual checks & fixed-prior bounds | `generate_bulk_feature_receipt`, `thinning.thinned_bimodality`, `spatial_reml.donor_el_test`, `causal_sens.coupled_sensitivity_bounds`, `proof_carrier.autopilot` (R: `quickmaffs_receipt`, `quickmaffs_thinned_bimodality_bc`, `quickmaffs_spatial_donor_el`, `quickmaffs_causal_sens_coupled`) |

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

QuickMAFFS labels verification scope honestly across three layers:

- **Layer 1 (Raw-estimator parity):** Independent textbook scripts and raw-R reference suites verify the underlying GLM, Fine-Gray, quadrature, and streaming math directly (`Base-R CR2` parity `8.3e-16`; `survival::finegray` parity `<= 1.2e-11` synthetic / `5.85e-9` across 20 unpenalised METABRIC gene fits). Run the 18-check Layer 1 suite with live R enforcement via `QUICKMAFFS_REQUIRE_R=1 python audits/verify_all_receipts.py --require-r`, and cross-language R-Python parity via `python audits/verify_v20_r.py`.
- **Layer 2 (Per-discovery Base-R receipts, `quickmaffs/receipts.py`):** Given a feature's exported donor-score vector (or variance ratios for unclustered empirical Bayes), vanilla Base R independently verifies the cluster-level statistic and saddlepoint tail (and exact/Monte Carlo permutation counts where enabled). It does not re-fit the upstream GLM or Fine-Gray model from raw matrices inside R (that is covered by Layer 1).
- **Formal proofs (`formal/QuickMAFFS/Theorem1..14.lean`):** 14 machine-checked Lean 4 + Mathlib4 modules verify the underlying exact real-number and measure-theoretic theorems under standard axioms only (`[propext, Classical.choice, Quot.sound]`, zero `sorry`); IEEE-754 binary64 fidelity is enforced separately by Layers 1 and 2.

---

## What Is New in `v1.1.0`: Formal Biostatistics & 14 Machine-Checked Lean 4 Proofs

`QuickMAFFS v1.1.0` introduces six new mathematical frontiers in pure C99/C++20 and zero-Python native R, backed by **14 machine-checked Lean 4 + Mathlib4 theorem modules** ([`formal/QuickMAFFS/Theorem1..14_*.lean`](https://github.com/bennybuoy/quickmaffs/tree/main/formal/QuickMAFFS), `5,026` total LOC, `0` `sorry`, `0` custom axioms, `0` `native_decide`, strictly `[propext, Classical.choice, Quot.sound]`):

| Mathematical Frontier (`v1.1.0`) | What It Solves | Verified Behaviour & Formal Proof |
| :--- | :--- | :--- |
| **Tier-Decoupled Multi-Contrast Kish Leverage & `eb_mode="auto"`** | Prevents unrelated low-`n` sibling contrasts from altering high-`n` contrasts in joint multi-contrast fits, and adapts empirical Bayes cleanly between unclustered (`robust_two_sided`) and clustered (`upward_safe`) designs in both Python and native R. | `Theorem 5` (GL(P)/S_N/scale-invariant Kish arm leverage) & `Theorem 14` (tiered multi-contrast invariance); uses `2^-30` dyadic boundary snapping (`_snap_dyadic`) for `0.0`-ULP single-vs-joint reproducibility (`add_pca_be=False`). |
| **Exact-Zero-df Geometric `voom` WLS + Adaptive Huber-M + `TREAT` & Scale Bounds** | Handles sparse/zero-inflated counts without inflating residual degrees of freedom on all-zero arms, adds adaptive Huber-M outlier protection, exact McCarthy-Smyth `TREAT`, and monotone Student-`t` + Normal scale propagation (`treat_gamma_star`). | `Theorem 8` (strict monotonicity & unique root for `gamma_star` and `TREAT` scale convolution); `~17x` vectorised `treat_gamma_star` speedup on `TCGA-LUAD` (`13.2 s`), exact `0.0`-ULP invariance on all-positive counts, `GL(P)`/`S_N` invariant. |
| **Per-Feature FWL-REML `GLMM-EB` & Crossed Woodbury-Hotelling** | Fits per-feature random-intercept variance components (`tau_g^2, sigma_g^2`) with df-stratified robust EB and Kenward-Roger SE/df instead of pooling a single scalar correlation across heterogeneous-ICC features. | `Theorem 3` (compressed Woodbury precision & exact finite-`nu` Hotelling-`T^2` vs chi-square anti-conservatism); `1` null FP across 10 physical 8v8 plex shuffles on `CPTAC-UCEC` (`9,863` proteins, `0.05 s`/contrast) and controlled FDP across `G = 4, 6, 8, 12` donors. |
| **Post-Selection Count Thinning & Besag-Clifford Sequential MC** | Eliminates data-snooping inflation after unsupervised clustering/feature selection and replaces coarse fixed-draw permutation floors with exact sequential stopping. | `Theorem 1`, `Theorem 6` (proving why disjoint proxy gene-splitting inflates `t^2` iff `R^2 > 1/d`), `Theorem 10` (NB2 thinning closure & depth-invariant U-statistics), & `Theorem 11` (exact discrete super-uniformity for all `1 <= h <= B`); `149x-170x` speedup (`draws=1_000_000, h_stop=20`, `p_min = 1/(10^6+1)`). |
| **Spatial CR2 Traces & Asymmetry-Robust Adjusted Empirical Likelihood (`AEL`)** | Prevents skewed zero-mean donor shocks from exploding sign-flip, Huber, or unadjusted Owen EL tests when all `D` donors land on one side of zero. | `Theorem 2` (Bell-McCaffrey CR2 traces & exact group/sign-flip/slide super-uniformity) & `Theorem 13` (AEL pseudo-observation straddling, unique dual root, primal-dual equivalence, Bartlett factor `>= 1/2`); `0/100` false Benjamini-Yekutieli panels across `50,000` skewed donor nulls. |
| **Crossed Donor x Plex MNAR Multi-Omics + Calibration Uncertainty** | Jointly models RNA + MNAR protein non-detection under crossed donor/plex random effects and propagates external calibration uncertainty in `(kappa, dpc)` from small calibration panels. | `Theorem 7` (strict convexity of pure logistic DPC, exponential-tilt & Chernoff saddle bounds, 1-D/2-D `AGHQ` exactness); exact analytic conditioning + `AGHQ-21` (`|AGHQ15 - AGHQ21| = 8.88e-16` on rank-2 grids) + deterministic antithetic Sobol Student-`t_7` QMC-SNIS (`7.50e-6` to `8.36e-6` on `2x2` to `4x4` grids); cuts `n_cal = 25` null FPR from `17.01%` to `5.21%`. |
| **Genome-Wide Coupled-Prior Causal Sensitivity Bounds** | Tracks simultaneous prior-variance (`s_0^2`) contraction and prior-df (`d_0`) collapse when an omitted batch/confounder affects a fraction `pi_Z` of the genome, with Hill's (1970, Alg. 395) normal-deviate continuum to `df = 1e16`. | `Theorem 4` (fixed-prior moderated Cinelli-Hazlett bounds & interior non-monotonic dips) & `Theorem 12` (coupled `s_0^2` contraction, cross-gene log-variance inflation, conservative clipped `t_C` box); `2,000/2,000` (`100%`) oracle coverage under `25%`/`50%`/`100%` batch collapse. |
| **`OrthoMulti`, `NP-lfdr-BH` & Prefix-Suffix Fine-Gray** | Cross-contrast borrowing for `>= 3` group designs (exact `0.0`-ULP no-op on 2-group designs) and `O(N)` competing-risks survival with Mundlak hospital frailty. | `Theorem 9` (exact algebraic equivalence of prefix-suffix scan to direct Fine-Gray risk-set sums, Cox reduction, Hessian PSD, Mundlak shift invariance); `+5` to `+9.4 pp` 3/4-group power at controlled FDP. |

*(Dedicated multi-package head-to-head benchmarking studies against external R/Bioconductor ecosystems are maintained separately as standalone benchmark publications rather than bundled inside this package's test suite. For all equations, proofs, and craft notes, see [Part II PDF (`v1.1.0`)](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf) and [`docs/methods/07_v11_formal_biostatistics_and_proofs.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/methods/07_v11_formal_biostatistics_and_proofs.md).)*

### Multi-Modal Public Cohort Benchmarks (Zero SciPy)

Full cohort tables, methods, and per-study breakdowns are in the [Part I Technical Report PDF (`v1.0.0`)](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf), the [Part II Formal Biostatistics & Proofs Paper PDF (`v1.1.0`)](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf), and the [Master Validation Dossier](https://github.com/bennybuoy/quickmaffs/blob/main/docs/MASTER_VALIDATION_DOSSIER_PUBLIC.md).

| Domain / Benchmark | QuickMAFFS Result | Baseline Comparison / Verification |
| :--- | :--- | :--- |
| **Bulk Oncology (`TCGA-BRCA`, `16.4k x 1,200`)** | **`0 / 0 / 0`** false positives across 3 real label permutations (`gamma_scale=0.25`); `9.6 s` unclustered robust SEs (`HC3`) / `19.7 s` cluster-robust SEs (`CR2`); #1 top-2000 split-half gene concordance (`0.8785`). | vs `DESeq2 1.54.2` (`1,380 / 496 / 713` FPs; `1.55.18` devel: `1,238 / 646 / 614`) and `edgeR 5.1.3` (`1,624 / 1,001 / 917` FPs); isolates `12/12` benchmark cell-intrinsic pan-cancer drivers across 33 TCGA cohorts and flags stromal CAF confounders via 1:1 caliper matching. |
| **Many-Covariate & Multi-Contrast Bulk (5 published cohorts)** | `TCGA-STAD` (`33.5k x 198`, `181` paired fixed effects): **`11.05 s`** (`364 MiB` RSS); `ARCHS4` (`40.5k x 1,075`, `128` covariates, `16` contrasts): **`258.7 s`** (`2.23 GiB` RSS). | **`2.09x` faster** than `limma 4.1.4` (`540 s`) on `ARCHS4`; `< 40 ms` collinearity (`VIF`) preflight; exact testable counts and `< 6.1e-12` parity vs reference fits. |
| **Million-Cell `.h5ad` Streaming (1.26M Lupus PBMCs, `12.22 GB`)** | **`1.82 GiB`** peak RAM (`2.10 GiB` via `run_streaming_h5ad`; `605.5 MiB` steady-state RSS) across all `30,172` genes and `261` donors. | **`0.00`** exact numerical difference over `1.00B` nonzeros vs `anndata backed="r"` and `142.6 GiB` float32 dense Colab reference (`284.1 GiB` float64 footprint). |
| **Continuous Manifold scRNA-seq (Perez Lupus, `236k` cells, `60` donors)** | **`159.3 s`**, **`1.30 GiB`** peak RAM (zero `AnnData`, zero `SciPy`); recovers `12/12` core interferon-stimulated genes (`ISGs`, `18/21` extended) + `9` local-state-only hits; `0/0/0` FDR-adjusted FPs on 30-donor null splits. | Eliminates cell-level pseudoreplication (`50%` to `60%` null FPs in naive cell tests) and prevents pure curved-trajectory abundance shifts from inducing false DE (`0` FPs vs `309` in global pseudobulk); `0/6` directional sign inversions across 6 asymmetric-shift scenarios (`40%` genes shifted in one direction). |
| **Cox PH & Competing-Risks Survival (`METABRIC` & `TCGA`)** | Clustered Cox PH (`5k` genes, `500` patients, `33` hospitals) in **`0.31 s`** (`0.76 s` 1-thread; `0.38 s` with 2-df crossing); Fine-Gray (`200` genes) in **`0.28 s` to `0.40 s`**; `0/500` METABRIC and `0/54` TCGA null FPs. | **`50x` to `157x` faster** than R `survival::coxph` (`strata+cluster` / `+cox.zph`; `0` null FPs vs up to `91` LUAD / `391` BRCA in R) and **`251x` to `364x` faster** than R `survival::finegray` (`101.3 s`), matching R to `0.00` (unpenalised Cox) and `5.85e-9` (METABRIC Fine-Gray). |
| **Longitudinal Landmarking (Mayo NAFLD `110k` obs & PBC)** | **`3.85 s`**; `0` post-landmark leakage (`0.0` diff under `+20 SD` future corruption); conditional `slope \| level` + leak-free encoder. | Huberised / Student-t `VB-EM` resists a transient single-visit lab outlier (`id = 93`) in Mayo `pbcseq` that caused unadjusted cluster SEs (`CR0`) in R to flip sign (`p = 5.10e-8`). |
| **Clinical TMT & MNAR Proteomics (CPTAC Endometrial, `run_proteomics_dataframe` GH-16 MNAR)** | **`1`** null FP across 10 physical plex nulls (`v1.0.0` `>= 80%` complete-case subset); on synthetic 16-plex MNAR benchmarks: `0/1,000` FDR-adjusted FPs on nulls and `86.0%` power (`4.44%` FDR) on signal panels. | vs `335` FPs (unclustered `limma`) and `34` FPs (`limma::duplicateCorrelation`) on the `v1.0.0` subset (on the broader `>= 50%` observed `9,863`-protein `v1.1.0` table above, `limma 4.1.5::duplicateCorrelation` leaks `73-74` FPs vs `run_glmm_reml_eb`'s `1` FP). |
| **Pan-Cancer `SF3B1` Splicing (19 TCGA cohorts, `6,438` patients)** | Recovers `67/69` known `SF3B1` cryptic targets (Darman et al. 2015, panel FDR < 0.05; `AUROC = 0.9891`); `0/1,421` negative-control (non-HEAT) missense junction tests false-positive. | On `57k`-junction TCGA-UVM shuffled null: **`3` FPs** in `25.7 s` (2 threads) vs `50` (`edgeR 5.1.3`, `37.2 s`) and `61-67` (`satuRn`, `220.8 s`). |
| **Self-Verification, Native R & Lean 4 Proofs** | `21/21` built-in math gates, `18/18` Layer 1 parity checks, **`16/16`** C99/C++20 libs (`26/26` byte-identical `native/` <-> `r/src/`), **`27`** registered `.Call()` routines / **`31`** exported R functions / **`19`** `v1.1` C99 R wrappers (`3.55e-15` max abs error across 333 numeric fields), and **`14/14`** Lean 4 + Mathlib4 theorem modules (`5,026` LOC, `0` `sorry`). | Zero-SciPy pytest suites + `36/36` C/C++ sanitiser suite (ASan/LSan/UBSan) + Native R `R CMD check --no-manual` (`0` errors, `0` warnings, `0` notes) + independent dual code/math audits. |

---

## Runnable Examples (`examples/`)

All six examples (5 zero-SciPy Python scripts + 1 zero-Python native R script) generate small synthetic datasets, run in seconds on CPU, and print reproducible outputs or standalone Base-R replay receipts:

| Example | What It Demonstrates | Command |
| :--- | :--- | :--- |
| [`examples/01_bulk_and_streaming_h5ad.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/01_bulk_and_streaming_h5ad.py) | Bulk RNA-seq DE + on-disk `.h5ad` streaming (`h5py` required) + Base-R receipts | `python examples/01_bulk_and_streaming_h5ad.py` |
| [`examples/02_survival_and_longitudinal.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/02_survival_and_longitudinal.py) | Multi-hospital Fine-Gray survival + longitudinal landmark `slope \| level` | `python examples/02_survival_and_longitudinal.py` |
| [`examples/03_spatial_perturb_multiome.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/03_spatial_perturb_multiome.py) | Spatial gradients, CRISPR Perturb-seq, and Multiome peak-to-gene linkage | `python examples/03_spatial_perturb_multiome.py` |
| [`examples/04_proteomics_and_splicing.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/04_proteomics_and_splicing.py) | TMT-plex `GH-16` MNAR proteomics + alternative splicing (`QL-CM` / `QL-BB`) | `python examples/04_proteomics_and_splicing.py` |
| [`examples/05_v11_frontiers_and_proofs.py`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/05_v11_frontiers_and_proofs.py) | `v1.1.0` frontiers: exact-zero-df geometric `voom`+`TREAT`, `GLMM-EB`, coupled-prior sensitivity, count thinning + Besag-Clifford MC, spatial AEL donor EL, and crossed MNAR multi-omics | `python examples/05_v11_frontiers_and_proofs.py` |
| [`examples/06_native_r_zero_python.R`](https://github.com/bennybuoy/quickmaffs/blob/main/examples/06_native_r_zero_python.R) | Zero-Python native R `.Call()` walkthrough (`GLMM-EB`, coupled sensitivity, spatial AEL, Besag-Clifford MC) | `Rscript --vanilla examples/06_native_r_zero_python.R` |

---

## Honest Limits & Tradeoffs

- **Starts from count or intensity tables:** QuickMAFFS is a statistical inference engine, not a read aligner or peak caller. Alignment (`STAR`, `Cell Ranger`), peak calling, and mass-spectrometry peptide quantification still happen upstream.
- **Documented empirical Bayes & scale-bound conventions:** QuickMAFFS's empirical Bayes moderation intentionally caps prior degrees of freedom at `d0_cap = 50.0` (preventing runaway prior certainty on homogeneous panels), bounds prior scale to `[0.01, 100.0]`, uses a conservative dual-fit `min(df_pr_c, df_pr_l)` combination in NB-Huber `eb_mode="auto"`, and applies `gamma_scale = 0.25` strictly to `p_scale` / `q_scale` while leaving `p_comp` / `q_comp` unshifted (`gamma_scale = 0`). On clean zero-outlier `3v3` to `6v6` bulk panels, default `run_de()` / `quickmaffs_de()` trades a small amount of raw recall for tighter FDP; pass `estimand="geometric"` when `log2`-CPM geometric fold changes and `voom` precision weighting are desired.
- **Native fallback warning & verification scope:** If a compiled native `.so`/`.dylib` is present on disk but cannot load (e.g., due to a shadowed `libstdc++` in `LD_LIBRARY_PATH`), QuickMAFFS emits a one-time `RuntimeWarning` before falling back to pure Python (run `quickmaffs doctor` to inspect all 16 libraries). Note that `quickmaffs verify` (`21/21` gates) verifies internal C99/C++20/Python/Base-R mathematical invariants and seal integrity, while Layer 1 receipts (`audits/verify_all_receipts.py`) verify textbook/Base-R/CRAN-`survival` raw-estimator parity; formal multi-package benchmark suites are published separately.
- **Fewer false positives means fewer hits when replicates are scarce:** Putting error bars honestly at the donor, guide, or hospital level is deliberately conservative when you only have 3 CRISPR guides per target or 5 hospital cohorts. You will see fewer raw hits than cell-level or unclustered tools because those extra calls often reflect pseudoreplication.
- **Coupled sensitivity & formal proof boundaries:** Coupled-prior sensitivity bounds (`causal_sens.coupled_sensitivity_bounds`) bound $(s_0^2, d_0)$ coupling algebraically holding short-fit residual df fixed (use `p_coupled_hi`; `panel_mode=True` uses sorted order statistics and is tighter than summary mode, though both can plateau on symmetric RSS panels). All 14 Lean 4 modules verify exact real-number/measure-theoretic propositions under standard axioms; IEEE-754 binary64 fidelity is enforced separately by the C99/R/Python parity suites.
- **Use pseudobulk when one donor dominates a single-cell atlas:** If a few donors contribute 10x to 50x more cells than everyone else, stick with `mode="pseudobulk"` rather than cell-level models so one mega-donor does not dominate the fit.
- **Targeted panels under 30 genes need an explicit scale reference:** Automatic compositional shift detection (`norm_method="hodge"`) needs at least 30 expressed genes to tell a global shift apart from noise. For tiny targeted panels, pass housekeeping genes or spike-ins as explicit `size_factors` (and set `gamma_scale` to bound any remaining unmeasured global shift).

*(For deeper statistical edge cases, rare-subclone cutoffs, and parameter guards, see [`AGENTS.md`](https://github.com/bennybuoy/quickmaffs/blob/main/AGENTS.md) and the [Technical Report PDF](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf).)*

---

## Documentation & Deep Dives

- **For Biostatisticians & Methodologists (7 Section-by-Section Craft Notes):** [`docs/methods/README.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/methods/README.md) (what we tried, what broke, and the exact equations across Sections 1-7, including [`07_v11_formal_biostatistics_and_proofs.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/methods/07_v11_formal_biostatistics_and_proofs.md))
- **Technical Report (Part I, `v1.0.0`, 17-page PDF):** [`paper/QuickMAFFS_v1_Technical_Report.pdf`](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_Technical_Report.pdf)
- **Formal Biostatistics & 14 Lean 4 Proofs Companion Paper (Part II, `v1.1.0`, 8-page PDF):** [`paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf`](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf)
- **Full 9-Benchmark Validation Dossier:** [`docs/MASTER_VALIDATION_DOSSIER_PUBLIC.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/MASTER_VALIDATION_DOSSIER_PUBLIC.md)
- **Mathematical Method Receipts (`00` to `16` + `v1.1.0` Formal Theorem Ledger):** [`docs/math_receipts/INDEX.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/math_receipts/INDEX.md), [`docs/math_receipts/10_v11_formal_theorems_and_kernels.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/math_receipts/10_v11_formal_theorems_and_kernels.md), and [`CHANGELOG.md`](https://github.com/bennybuoy/quickmaffs/blob/main/CHANGELOG.md)
- **Verified Literature & Equation References:** [`docs/VERIFIED_REFERENCES.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/VERIFIED_REFERENCES.md)
- **Portable Agent Skill (for Claude Code, Codex, Antigravity, Cursor, OpenClaw, Hermes):** [`skills/quickmaffs/SKILL.md`](https://github.com/bennybuoy/quickmaffs/blob/main/skills/quickmaffs/SKILL.md)
- **Coding Agent & Power-User Reference (exact schemas, flags, edge-case guards):** [`AGENTS.md`](https://github.com/bennybuoy/quickmaffs/blob/main/AGENTS.md)

---

## Acknowledgements

QuickMAFFS is an independent clean-room C99/C++20 implementation of foundational statistical methodology alongside our own cluster-robust, streaming, multi-omic, and formally verified extensions. Full peer-reviewed citations and DOIs appear in [`docs/VERIFIED_REFERENCES.md`](https://github.com/bennybuoy/quickmaffs/blob/main/docs/VERIFIED_REFERENCES.md) and [`paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf`](https://github.com/bennybuoy/quickmaffs/blob/main/paper/QuickMAFFS_v1_1_Formal_Biostatistics.pdf):

- **Foundational biostatistics & inference literature:** Smyth (2004, empirical Bayes moderated-t), McCarthy & Smyth (2009, composite-null TREAT), Robinson & Oshlack (2010, TMM), Law et al. (2014, mean-variance precision weighting), Phipson, Lee, Majewski, Alexander & Smyth (2016, Winsorised robust empirical Bayes), Bell & McCaffrey (2002) and Pustejovsky & Tipton (2018, CR2 cluster-robust Satterthwaite degrees of freedom), Kenward & Roger (1997, small-sample REML inference), Stephens (2017, adaptive shrinkage), Ignatiadis et al. (2016, independent hypothesis weighting), Benjamini & Heller (2008, partial conjunction), Fine & Gray (1999, competing risks), Cinelli & Hazlett (2020, omitted-variable sensitivity bounds), Neufeld et al. (2024, count thinning), Besag & Clifford (1991, sequential Monte Carlo), Barlow et al. (1972, PAVA isotonic regression), and DiDonato & Morris (1992, ACM TOMS Algorithm 708).
- **MIT-licensed design inspiration:** The continuous manifold geometry (within-donor state PCA, Coifman-Lafon `alpha = 1` landmark operator, within-donor tangent debiasing, direct standardisation, paired 2-pole smooth spectral modes, Weighted Simes omnibus, and Nyström cell-level isoclines), the Pairwise-Hodge signed-NB-deviance shift estimator, and the asymmetric unimodal scale-mixture empirical-Bayes shrinkage in `libquickmaffs_manifold`, `quickmaffs/hodge_gauge.py`, and `quickmaffs/plugins/manifold.py` were inspired by Alexander Tarashansky and OpenEvidence's [`isocline`](https://github.com/openevidence/isocline) (MIT Licence), extended here with bounded-RAM chunked disk streaming, Fisher-consistent Huberised NB + exact Bell-McCaffrey Donor-CR2 variance, a Safe Modal-Ambiguity Guard near the 50% compositional cliff, exact deep-tail continued-fraction ASH moments and Stephens `s_value` computation, and a strict zero-SciPy C++20/OpenMP implementation.
- **Third-party numerical constants & binary wheel runtimes:** `native/quickmaffs_robust_eb.c` (and its `r/src/` mirror) incorporates the Lanczos `lgamma` rational coefficients from CPython `Modules/mathmodule.c` (Copyright (c) 2001-2026 Python Software Foundation; PSF License 2.0). Prebuilt binary wheels bundle LLVM `libomp` on macOS (Apache-2.0 with LLVM Exception) and MinGW-w64 GCC runtime DLLs on Windows (GCC Runtime Library Exception 3.1; `libwinpthread` MIT/BSD).

---

## Citation & Licence

`QuickMAFFS` is released under the [MIT Licence](https://github.com/bennybuoy/quickmaffs/blob/main/LICENSE) (Copyright (c) 2026 Ben Kamholtz). Citation metadata in CFF 1.2.0 format are in [`CITATION.cff`](https://github.com/bennybuoy/quickmaffs/blob/main/CITATION.cff) (Zenodo Concept DOI: `10.5281/zenodo.25255460`, always resolving to the latest release; `v1.0.0` version DOI: `10.5281/zenodo.25255461`).
