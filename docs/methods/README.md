# QuickMAFFS: Notes for Biostatisticians & Methodologists

> **Audience: For Biostatisticians & Methodologists.**
> If you just want to run QuickMAFFS on count tables, `.h5ad` atlases, survival cohorts, proteomics matrices, or splice junctions, start with the main [README](../../README.md) or the [Agent Skill](../../skills/quickmaffs/SKILL.md). This directory is the statistical craft log behind `quickmaffs v1.0.0`: why textbook estimators quietly fail on messy multi-donor biomedical cohorts, what we tried first that broke in finite samples, and the exact mathematics that held up.

---

## Why Write This Separately?

Most bioinformatics software papers present only the final clean formula as though it dropped out of heaven on the first try. Anyone who has built and audited a real statistical package knows the craft lives in the finite-sample corner cases: asymmetric score bias on discrete counts, variance-floor singularities on ordinal clinical scores, $`O(p^3)`$ collapse on many-covariate clinical designs, exact-50% floor ties breaking Huber MAD scale, or an empirical-Bayes shrinkage prior silently borrowing variance across the wrong subset of features.

These six essays mirror the six sections of the main [README](../../README.md). Each essay is grounded directly in the live Python and C++20 code (`7` compiled native libraries, zero SciPy dependency) and follows the same five-part layout:

1. **Why standard estimators break on real messy cohorts**
2. **What we tried first that failed (with concrete finite-sample failure modes and verified numbers)**
3. **The mathematics that worked (exact equations, algebraic identities, invariance properties, and finite-sample guards)**
4. **Honest boundaries (where the estimator deliberately refuses to extrapolate)**
5. **Code & verification map (exact Python/C++ symbols and runnable zero-SciPy checks)**

---

## Section-by-Section Guide

| Section | Essay | What Breaks & The Core Statistical Idea | Primary Modules |
| :--- | :--- | :--- | :--- |
| **1** | [Bulk RNA-seq, High-$`p`$ CR2, Scale Uncertainty & Cancer Mode](01_bulk_high_p_and_cancer_mode.md) | Skewed NB outliers, $`O(p^3)`$ clinical designs, global RNA shifts, and tumour ploidy/CNV confounding; solved via Stein-identity Huber NB, centered Schur/Woodbury CR2, Student-$`t \otimes`$ Normal $`\gamma^*`$ tipping points, Pairwise-Hodge + Adaptive Shrinkage (ASH), and cis-CNV offsets. | `huber_nb.py`, `multicontrast.py`, `confounding.py`, `scale.py`, `hodge_gauge.py`, `plugins/oncology.py`, `native/quickmaffs_core.cpp`, `native/quickmaffs_schur_fe.hpp` |
| **2** | [Single-Cell Out-of-Core `.h5ad` Streaming & Continuous Manifold CR2](02_single_cell_streaming_and_manifold.md) | Million-cell RAM walls, cell-level pseudoreplication, and discrete-cluster state leakage; solved via single-pass pseudobulk, multi-pass CSR NB-CR2, and density-normalised landmark manifold DE with within-donor pole pairing (crediting `isocline`). | `streaming.py`, `plugins/manifold.py`, `plugins/singlecell.py`, `native/quickmaffs_sparse.cpp`, `native/quickmaffs_manifold.cpp` |
| **3** | [Multi-Centre Competing-Risks Survival & Leak-Free Longitudinal Landmarking](03_survival_and_longitudinal.md) | $`O(N^2)`$ Fine-Gray scaling, 0-event hospitals, crossing hazards, immortal-time bias, and Student-$`t`$ variance singularities; solved via $`O(N)`$ prefix-sum Fine-Gray with exact tied-censoring IPCW, Mundlak Laplace frailty, and safeguarded Student-$`t`$ VB-EM landmarking. | `plugins/survival.py`, `native/quickmaffs_survival.cpp` |
| **4** | [Spatial Transcriptomics, CRISPR Perturb-seq, Multiome & Splicing](04_spatial_perturb_multiome_splicing.md) | Spot/cell/junction pseudoreplication, optical bleed, rogue CRISPR guides, trans-null sign flips, and cryptic-site separation; solved via tiled Matern-3/2 spectral bases, exact 1-D optical-background MLE, Binomial-debiased guide CR2, donor-clustered Robinson DML-CR2, and closed-simplex Beta-Binomial profile LRT. | `plugins/spatial.py`, `plugins/perturb.py`, `plugins/multiome.py`, `plugins/splicing.py`, `junctions.py`, `native/quickmaffs_sparse.cpp`, `native/quickmaffs_splicing.cpp` |
| **5** | [Clinical TMT-Plex & MNAR Proteomics](05_clinical_proteomics.md) | TMT-plex correlation, MNAR censoring, global loading shifts, and exact-50% floor ties breaking Huber MAD; solved via plex matrix-CR2, unified tie-floor OLS + shared Smyth EB, decoupled `moderated_hc2`, 16-pt/24-pt Gauss-Hermite MNAR, and $`O(n_d r_0^2)`$ thin-SVD cluster evidence. | `plugins/cross_cohort.py`, `plugins/peptide_proteomics.py`, `plugins/multiomic.py`, `native/quickmaffs_core.cpp`, `native/quickmaffs_exact.cpp` |
| **6** | [Exact Finite-Sample Randomisation, `EL-SPA` & Base-R Receipts](06_exact_randomization_and_base_r_receipts.md) | Small-cluster $`t`$-error, unbalanced hospital leverage breaking both Rademacher SPA and Owen EL, and black-box C++ distrust; solved via exact studentised Gray-code sign-flips, Gaussian-Rademacher double-saddlepoint `EL-SPA-CR2`, and standalone vanilla Base-R replay scripts. | `exact_inference.py`, `survival_backend.py`, `receipts.py`, `native/quickmaffs_exact.cpp`, `native/quickmaffs_survival.cpp` |

---

## Architecture at a Glance (Zero SciPy, 7 C++20 Libraries)

QuickMAFFS depends only on Python and NumPy (with optional `h5py` for on-disk `.h5ad` streaming and `pandas` for DataFrame wrappers). Every special function, quadrature rule, linear-algebra kernel, and statistical verifier is self-contained across seven compiled C++20/OpenMP libraries with runtime AVX2/AVX-512 dispatch over a portable baseline `x86-64` / `arm64` floor:

- `libquickmaffs_core.so`: Fisher-consistent Huber NB-GLM, `SchurFeDesign` high-$`p`$ Schur/Woodbury CR2, single-pass multi-contrast, TMT-plex CR2, unbiased size factors, scale propagation.
- `libquickmaffs_sparse.so`: Streaming CSR pseudobulk, multi-pass cell-level NB-CR2, spatial multi-contrast CSR CR2.
- `libquickmaffs_splicing.so`: `QL-CM`, `QL-BB`, closed-simplex Beta-Binomial profile LRT, discrete conditional tail guards, Grenander LCM.
- `libquickmaffs_linalg.so`: Huber IRLS-NNLS composition deconvolution.
- `libquickmaffs_exact.so`: Gray-code sign-flips, revolving-door two-arm permutations, AVX-512 Lugannani-Rice `SPA-CR2`, fused GH-16 MNAR Newton & null Fisher information.
- `libquickmaffs_survival.so`: Mundlak Laplace-frailty Cox PH, 2-df crossing hazards, $`O(N)`$ Fine-Gray + tied-censoring IPCW, `EL-SPA-CR2`.
- `libquickmaffs_manifold.so`: Pairwise-Hodge shifts, Asymmetric ASH EM, paired Schur CR2 for continuous-manifold DE.

All seven native loaders verify ABI loadability (`verify_load=True` / `required_symbol`), so an incompatible binary (such as mounting a host-compiled `.so` inside an older-GLIBC container) cleanly skips to the next search path or falls back to a pure-NumPy reference path on every supported fallback route (note: unweighted in-memory `cell_csr` requires `libquickmaffs_sparse`).

For the formal line-by-line derivation specs and runnable parity harness (`12` standalone parity scripts + `18` `quickmaffs verify` gates = `14/14` checks in `audits/verify_all_receipts.py`), see [`docs/math_receipts/INDEX.md`](../math_receipts/INDEX.md).
