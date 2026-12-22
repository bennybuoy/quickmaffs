# QuickMAFFS (`v1.0.0`) - Agent & Power-User Reference

This file provides exact API contracts, parameter guards, return schemas, native build flags, and zero-SciPy verification commands for coding agents and advanced users. For the human-oriented overview and migration examples, see [`README.md`](README.md).

## 1. Environment & Runtime Guarantees

- **Strict zero-SciPy core:** All `50` modules (`35` core + `15` plugins), all `12/12` Layer 1 method receipt scripts, all `4/4` examples, and `quickmaffs verify` (`18/18` gates) run under `sys.modules["scipy"] = None`. Runtime dependency is strictly `numpy >= 1.24` on Python `>= 3.10` (`h5py` optional for `.h5ad` streaming; `pandas` optional for DataFrame I/O).
- **Seven compiled C++20/OpenMP shared libraries:** `core`, `sparse`, `splicing`, `linalg`, `exact`, `survival`, `manifold` (compiled with `-std=c++20 -Wall -Wextra -Werror`, zero BLAS/SciPy).
- **Portability:** Prebuilt Linux wheels (`manylinux_2_28_x86_64`) compile with `-march=x86-64 -mtune=generic` (`GLIBC_2.23`, zero baseline non-SSE2 opcodes) with runtime AVX2/AVX-512 SIMD dispatch when available; Apple Silicon wheels (`macosx_12_0_arm64`) bundle `libomp`. Set `QUICKMAFFS_NATIVE_OPT=1` (or `make -C native NATIVE_OPT=1`) for single-machine `-march=native` builds.
- **Thread control:** Passing `n_threads > 1` or setting `QUICKMAFFS_NUM_THREADS` overrides parent `OMP_NUM_THREADS=1` throttling inside the high-`p` C++20 Schur/Woodbury CR2 kernels.

## 2. Quick Command Reference

```bash
# Check native libraries and ISA dispatch
quickmaffs doctor

# Run 18/18 zero-SciPy verification gates and validate SHA-256 seal
quickmaffs verify --out verify.json
quickmaffs verify --check-seal verify.json

# Run all 14 Layer 1 math/R parity checks (enforcing live Base R)
QUICKMAFFS_REQUIRE_R=1 python audits/verify_all_receipts.py --require-r

# Run examples under strict zero-SciPy isolation
python -c "import runpy, sys; sys.modules['scipy']=None; runpy.run_path('examples/01_bulk_and_streaming_h5ad.py', run_name='__main__')"

# Rebuild all 7 native C++20 libraries in-tree (GCC or CXX=clang++)
make -C native -j"$(nproc)"
```

## 3. Exact Entry-Point Contracts & Return Schemas

### Bulk RNA-seq & Multi-Contrast (`quickmaffs.run_de_dataframe`, `from_dataframe`, `run_de`, `to_dataframe`)
- **1-line DataFrame wrapper:** `run_de_dataframe(counts_df, metadata, formula, *, contrast=..., contrasts=..., cluster_col=..., clusters=..., feature_ids=..., sample_ids=..., **kwargs)` aligns sample IDs, runs `run_de`, propagates `_receipt_meta` gene/sample provenance for `generate_bulk_feature_receipt(res, feature=..., counts=counts_df)`, and attaches both `res["summary_dict"]` (always plain NumPy dict) and `res["summary"]` (`pandas.DataFrame` when pandas is installed).
- `counts` orientation for `run_de` / `run_de_dataframe`: **`(n_genes, n_samples)`** non-negative counts. `from_dataframe(counts_df, meta_df, formula, contrast=...)` (or `contrasts=...`; `contrast` and `contrasts` are mutually exclusive) aligns sample IDs and parses `(1 | donor)` random-effect cluster terms automatically into `inp["clusters"]`.
- **Top-level outputs of `run_de`:** surfaces `testable` (bool mask), `t_stat`, `lfc_log2`, `se_comp_log2`, `se_total_log2`, `p_comp`, `q_comp`, `p_scale`, `q_scale`, `gamma_star`. Untestable `se_comp_log2` / `se_total_log2` entries are clean `np.nan` (never `1e6` sentinels).
- **Single-pass multi-contrast:** formula adapters (`from_dataframe`, `from_anndata`, `run_de_anndata`) take `contrasts={"name": spec, ...}` where each `spec` is a column name, `(var, case_level, ref_level)` 3-tuple, or `{col_name: weight}` dict (not raw NumPy vectors); `run_de(..., contrasts=...)` takes numeric contrast vectors (or `inp["contrasts"]` from `from_dataframe`). Multi-contrast in `run_de_anndata` applies to dense bulk mode (sparse/manifold single-cell modes take a single contrast). `to_dataframe(res_mc, feature_ids=...)` stacks contrasts into a tidy long table with a leading `"contrast"` column; pass `contrast="name"` to extract one contrast. Without `pandas`, `to_dataframe` returns a plain `dict` of NumPy arrays.
- **High-`p` (`p > 16`) CR2 & VIF preflight:** `run_de` automatically dispatches the C++20 Orthonormal Partition Schur Complement + Low-Rank Woodbury CR2 kernel for high-`p` fixed-effect designs; `confounding_preflight_gate` runs in `< 40 ms` via self-certified Cholesky + Sterbenz-exact projector SVD.
- **Compositional storms:** pass `norm_method="hodge", shrinkage="ash"` for Safe Two-Stage Pairwise-Hodge alignment (with Modal-Ambiguity Guard near the 50% compositional cliff; requires `>= 30` testable expressed genes for stage-2 contrast mode refinement) and exact-tail asymmetric ASH shrinkage (with tie-aware Stephens `s_value` and `lfsr`).
- **Heteroskedastic / non-NB fallback:** pass `groups=...` (or rely on automatic discrete-arm dispersion inference) under equal-mean arm heteroskedasticity (`phi_1 >> phi_0`); `c_huber=np.inf` disables Huber clipping if unclipped MLE is explicitly required.

### Cancer Mode (`run_oncology_de`, `confined_normal_guard`, `run_composition_controlled_de`)
- `run_oncology_de(counts, X, contrast, is_tumor=..., purity=..., ploidy_tumor=..., tms=..., rnamp_fold=..., cn_total=..., batch=..., clusters=...)`:
  - **Ploidy-only safeguard:** retains anchor normalisation and `gamma_scale_uninformed = 0.25` (with a `UserWarning`) when only DNA `purity` + `ploidy_tumor` are passed without actual non-constant `tms` or `rnamp_fold` measurements (auto-tightening to `gamma_scale_informed = 0.15` only when measured RNA-load scaling is supplied, or if explicitly overridden).
  - Supports `compute_tms_scale_offset` and `build_cnv_dosage_offset`; returns both total and per-copy components.
- `confined_normal_guard(is_tumor=..., batch=...)` detects tissue-source-site (TSS) batch confounding where normals are restricted to a subset of batches.
- `run_composition_controlled_de(counts, is_case=..., gene_names=..., lineage_panels={...}, clusters=..., caliper_panel=...)` applies VIF-guarded lineage covariate control (`vif_max=5.0`) plus 1:1 caliper propensity matching (`caliper_sd=0.2`).

### Single-Cell Streaming & Continuous Manifold (`run_streaming_h5ad`, `run_manifold_de`, `run_streaming_manifold_h5ad`, `run_de_anndata`)
- `run_streaming_h5ad(path, formula, contrast, cluster_col=..., x_key="X", mode="pseudobulk", chunk_cells=16384)`:
  - `mode="pseudobulk"` streams exact donor pseudobulk (`ChunkedCSRStream`); `mode="manifold"` runs bounded-RAM within-donor PCA, Coifman-Lafon `alpha = 1` landmark diffusion, within-donor tangent debiasing, direct standardisation, Block-Schur paired 2-pole Donor-CR2 smooth spectral modes (`libquickmaffs_manifold`), `df_bm`-gated rare-niche micro-strata, and Nystrom cell isoclines (returning `p_global`, `p_omni`, etc., rather than `p_comp`).
  - **Strict `/raw/var` binding:** for `mode="pseudobulk"` and `mode="cell_cr2"`, `x_key="raw/X"` binds `/raw/var` strictly (raising `KeyError` if absent unless `gene_ids=` is supplied). In `mode="manifold"`, missing `/raw/var` falls back to synthetic `G0`, `G1`, ... gene IDs unless `gene_ids=` is supplied.
  - Under `10x-50x` mega-donor cell-count imbalance + strong donor ICC, prefer `mode="pseudobulk"` over working-independence cell-level `CR2`.

### Survival & Longitudinal (`run_survival_dataframe`, `run_longitudinal_dataframe`, `LongitudinalTrajectoryEncoder`)
- `run_survival_dataframe(expr_df, clinical_df, *, time_col, status_col, cluster_col=None, covariate_cols=None, mode="finegray")`:
  - Native C++20 `O(N)` prefix-sum Fine-Gray (`mode="finegray"`; `status_col` uses `0=censored, 1=primary_event, 2=competing_event`) + Mundlak Laplace hospital-frailty Cox (`mode="cox"` / `run_survival_mundlak_frailty_cr2`).
  - Single-cluster cohorts (`H = 1`, e.g., single-TSS TCGA-LAML) raise `ValueError` when clustering is requested; `run_survival_mundlak_frailty_cr2` returns clean `np.nan` variance (`V_post_std`) and emits a small-`H` high-`tau2` collapse warning (clustered Fine-Gray still marks untestable `V_post_std` as `1e12` alongside `testable=False`).
- `run_longitudinal_dataframe(obs_df, surv_df, *, patient_col, obs_time_col, value_cols, surv_time_col, status_col, landmark_time, cluster_col=None, covariate_cols=None, endpoint="cox", lme_robust=False, lme_df=4.0)`:
  - Enforces a hard landmark firewall (zero post-landmark observation leakage).
  - `lme_robust="student_t"` enables observation-level Student-t VB-EM with automatic discrete zero-atom ordinal fallback (`gaussian_zero_atom_fallback`), monotone ELBO-safeguarded Cholesky Anderson/SQUAREM acceleration, and convergence telemetry. Default `False` runs exact Gaussian EM.
  - Guards time-invariant and floor-collapsed biomarkers (`slope_identifiable` with 2x2 GLS/ECME shared-slope intercept recovery).
  - `cluster_col=None` (or `hospitals=None`) routes to unclustered MacKinnon-White `HC3` Cox/Fine-Gray (size-1 clusters emit a `UserWarning` fallback).
  - Return keys: `res["summary"]` (`pandas.DataFrame` when `pandas` is installed) and `res["summary_dict"]` (always a plain dict), including `slope_identifiable`, `beta_slope_given_level`, `p_slope_given_level`, `log_hr_level`.
- `LongitudinalTrajectoryEncoder(landmark_time=..., lme_robust=...)` provides leak-free `.fit()` / `.transform()` for cross-validated survival models (`0.0` batch dependence).

### Proteomics, Splicing, Spatial, Perturb-seq, Multiome & Cross-Cohort Meta-Analysis
- **Proteomics:**
  - `run_proteomics_dataframe(intensity_df, design_df, formula, contrast, *, cluster_col=None, mnar=True)`: expects `log2` protein intensities (`proteins x samples`) and wires `cluster_col` through both TMT-plex `CR2` and hierarchical adaptive `GH-16` MNAR inference.
  - `quickmaffs.plugins.cross_cohort.run_tmt_plex_proteomics(..., normalization="none"|"mode", mode_shift_warn_threshold=0.05)`: exposes explicit mode-centring for parity with `run_tobit_mnar_de`; when `normalization="none"` and `>= 50` features are present, emits a diagnostic warning if contrast-arm `|delta_mode|` exceeds `0.05 log2`.
- **Cross-cohort meta-analysis:**
  - `quickmaffs.plugins.cross_cohort.meta_analyze_cohorts(cohort_results, method="dl", min_cohorts=2, hksj=False, sentinel_se_threshold=500000.0)`: respects explicit `"testable"` boolean masks when supplied; when `"testable"` is omitted, filters non-finite and sentinel SEs (`>= 5e5`).
- **Alternative Splicing (`run_splicing_counts`):**
  - Use **`intron_cluster_ids=...`** for intron-cluster grouping (`ql_cm`) and **`donor_col=...`** for donor/sample clustering (`ql_bb` / `ql_cm`). Passing `cluster_ids=` under `ql_bb` raises `ValueError` with an explicit hint to use `donor_col=...`.
  - Large cohorts (`N >= 2,000`) use `O(m)` design classification (`56x` faster `ql_bb` at `N = 3,086`).
- **Spatial (`run_spatial_anndata`):** expects 2D/3D coordinates in `adata.obsm["spatial"]` (or `spatial_key=...`) and either numeric `gradient_col` in `adata.obs` or automatic signed boundary distance via `domain_col`, `target_domain`, and `reference_domain` (with optional FOV-level `section_col` and `background_covariate`; or compute manually via `quickmaffs.compute_signed_boundary_distance`).
- **Perturb-seq (`run_perturb_anndata`):** expects an `AnnData`-like object (`X`, `obs`); passing `target="GENE"` returns a single result dict, while omitting `target` on multi-target screens returns `{"targets": ..., "results": {t: ...}}`. Uses Chung-Romano studentised two-arm permutations by default on unequal arms with `>= 3` units per arm and flags single-guide off-target hits via Leave-One-Guide-Out (`LOGO`).
- **Multiome (`run_multiome_mudata`):** `rna.var` requires `chrom` + `tss` (or `start`), and `atac.var` requires `chrom`, `start`, `end` (or pass explicit `peak_gene_pairs=`).
- **Subpopulation drivers (`detect_subpopulation_drivers`):** default `threshold_mode="pooled"` (label-blind ~15% prevalence ceiling on tumour-heavy cohorts); opt-in `threshold_mode="control"` for common (12%-26%) ectopic spikes (warns if `n_ctrl < 10`); singleton `G == 1` emits a `UserWarning`.
- **Small-cluster sign-flip skewness:** `spa_signflip_cr2` assumes symmetric cluster scores around zero and emits `skew_warning` under heavy skew; switch to `el_spa_cr2` for strongly skewed small-cluster scores (`G = 6-10`).

## 4. Receipts & Independent Verification API

- **Bulk / AnnData / Cancer Mode:** `generate_bulk_feature_receipt(res, feature=..., counts=..., gene_ids=..., contrast_name=..., component="total"|"per_copy")` (note: `component="per_copy"` also requires `log_offset` or `cn_total`/`purity`/`is_tumor`)
- **Streaming `.h5ad` (pseudobulk / cell-CR2):** `generate_streaming_feature_receipt(res, feature=...)`
- **All 7 `DonorEvidence`-backed plugins** (survival, longitudinal, spatial, Perturb-seq, multiome, proteomics, splicing): `generate_feature_receipt(evidence, feature=...)` (or modality-specific wrappers `generate_*_receipt`)
- **Formatting & live replay:** `format_receipt_markdown(rec)`, `render_replay_r(rec)`, `render_replay_python(rec)`, `verify_receipt_replay(rec, verify_r=False|True)`.
- **Receipt scope fields:** `rec.verification_scope == "cluster_score_replay"` and `rec.verifies_raw_estimator == False`. Layer 2 scripts independently verify the exported length-`P` cluster-score vector in vanilla Base R (`Rscript --vanilla`, including exact/Monte Carlo permutation counts when applicable); raw-data estimator correctness is verified by Layer 1 (`docs/math_receipts/INDEX.md`, `audits/verify_all_receipts.py`).

## 5. Thin R Helper Package (`r/`)

- Installable directly from GitHub via `remotes::install_github("bennybuoy/quickmaffs", subdir = "r")` (wraps the compiled Python/C++20 engine in-process via `reticulate`, requiring zero pandas in Python).
- Exported functions: `quickmaffs_de` (accepts `matrix`/`data.frame` + `col_data`, or Bioconductor `DESeqDataSet` / `SummarizedExperiment` / `DGEList`), `quickmaffs_oncology`, `quickmaffs_survival`, `quickmaffs_longitudinal`, `quickmaffs_proteomics`, `quickmaffs_splicing`, `quickmaffs_receipt` (1-based integer index or feature name, optional `verify_r = TRUE`), `quickmaffs_doctor`, `quickmaffs_verify`, `quickmaffs_use_python`.
- Environment override: set `QUICKMAFFS_PYTHON=/path/to/python` (or `quickmaffs_use_python(...)`) to pin an explicit Python interpreter; otherwise modern `reticulate` calls `py_require("quickmaffs")` automatically on load.
- Local check command: `R CMD build r && _R_CHECK_FORCE_SUGGESTS_=false R CMD check --no-manual --no-examples quickmaffs_1.0.0.tar.gz`.

## 6. Portable Agent Skill (`skills/quickmaffs/SKILL.md`)

- Portable open-standard Agent Skill for external workspaces (`npx skills add bennybuoy/quickmaffs` or copy `skills/quickmaffs/SKILL.md` into `.agents/skills/quickmaffs/`). Covers scope gating, Python and R wrapper routing, field-learned guardrails, and Layer 1 vs Layer 2 Base-R receipt verification.
