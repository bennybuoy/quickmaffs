# Section 2: Out-of-Core Million-Cell `.h5ad` Streaming & Continuous-Manifold Donor-CR2

> **Audience: For Biostatisticians & Methodologists.**
> For quickstart code, see [Section 2 of the README](../../README.md#2-single-cell--streaming).
> Navigation: [Prev: Section 1](01_bulk_high_p_and_cancer_mode.md) | [Method Notes Index](README.md) | Next: [Section 3 (Survival & Longitudinal)](03_survival_and_longitudinal.md)

---

## 1. Why Single-Cell DE Pipelines Break at Atlas Scale

Large clinical single-cell atlases (1M+ cells across 100 to 500 human donors) fail in two opposite ways:

1. **Memory wall vs pseudoreplication:** Loading a 1.26M-cell `.h5ad` matrix into dense or SciPy sparse memory routinely consumes 30 to 100+ GiB RAM. Conversely, cell-level Wilcoxon or Scanpy tests treat 50,000 cells from one donor as 50,000 independent observations, driving null false-positive rates toward 50% to 90%.
2. **Discrete clustering leaks continuous cell-state shifts:** Pseudobulking inside hard Leiden/Louvain clusters works well when cell types are discrete, but when disease shifts cells along a continuous activation or differentiation trajectory inside a cluster, discrete boundaries confound cell-state composition with intrinsic transcriptional change.

---

## 2. What We Tried First That Broke

1. **Global PCA pulling the cell-state manifold toward donor/disease batches:** Computing a standard global PCA before building the cell-state manifold lets between-donor treatment and batch shifts dominate the leading axes, turning cell-state coordinates into a proxy for disease status itself. **Fix:** Run a 4-pass **within-donor** PCA (`streaming_within_donor_pca`) that removes each donor's mean before forming the gene covariance matrix so the manifold reflects cell-state geometry rather than cohort covariates.
2. **Unpaired manifold pole contrasts confounded by donor baselines:** Comparing cells on the positive vs negative pole of a manifold eigenmode across pooled donors mixes donor-specific abundance shifts with state-specific DE. **Fix:** Form **within-donor paired pole contrasts** (positive vs negative spectral pole inside each donor) so donor baselines cancel out algebraically before donor-level CR2 regression.
3. **Default studentised two-arm Monte Carlo permutations on 261 unbalanced donors:** On the 1.26M-cell Lupus `.h5ad` atlas (`162` SLE vs `99` healthy donors), running default `compute_exact=True` studentised Welch two-arm MC across `25,000` genes projected **18.8 hours** of pure Python MC overhead. And our *first* skip guard accidentally left `p_exact = p_mid = 1.0`, making skipped tests look like perfect nulls! **Fix:** Automatically skip full-transcriptome studentised MC when `G > 500`, arms are unequal (`n1 != n0`, `min >= 3`), and $`\binom{N}{k} > \text{max\_flips}`$, explicitly returning `p_exact = p_mid = NaN` and `exact_skipped = True` with a `UserWarning` (directing callers to genome-wide `p_el_spa` and per-gene receipts, or `compute_exact="force"`).
4. **Native per-donor dispersion lookup cap throttling 261-donor atlases:** `run_streaming_cell_cr2` initially capped the native per-(donor, group) dispersion accumulator at `256` slots, silently kicking the `261`-donor Lupus atlas onto slow Python fallback. **Fix:** Lifted the cap to `16,384` (bounded by a `64 MiB` scratch budget).
5. **Out-of-core `cell_mask` colliding with masked-out missing donor IDs and 1-cell-per-donor DataFrames:** Factorising all donor IDs before applying `cell_mask` crashed whenever a QC-failed excluded cell carried an empty `""` donor ID. Conversely, naive positional slicing misclassified a 1-cell-per-donor reverse-indexed donor `DataFrame` (flipping LFC from `+2.092` to `-2.092`), while checking only donor-index containment misclassified default-`RangeIndex` cell-level DataFrames whose string donor IDs happened to be `"0".."11"`. **Fix:** Resolve cell-level vs donor-indexed DataFrames cleanly on surviving donors while keeping `RangeIndex` cell tables positional (`is_1to1_donor_df`).
6. **Zero-SciPy sparse container scaling & integer-width traps:** Transposing `251M`-nonzero CSC matrices with `mergesort` burned `702 s` (switched to NumPy 2.x radix `kind="stable"`). In `SparseCSR.slice()`, naive casting truncated floats (`[0.9] -> 0`), wrapped `uint64(2**64 - 1)` to `-1`, narrowed `int64` column indices to `int32`, allocated dense 32 GiB column LUTs on wide matrices, and promoted mixed `int64`/`uint64` `searchsorted` comparisons to `float64` (losing adjacent columns `[2**53, 2**53 + 1]`). **Fix:** Strict integer/unsigned validation, preserved index width, empty short-circuit, and common-integer-dtype sparse `searchsorted` (verified bit-exact up to `[2**63 - 1, 2**63]`).

---

## 3. The Mathematics That Actually Worked

### 3.1 Single-Pass $`O(\text{nnz})`$ Streaming Pseudobulk & Multi-Pass Cell-Level NB-CR2
- **Zero-SciPy, zero-AnnData HDF5 streaming (`ChunkedCSRStream.from_h5ad`):** Reads contiguous cell-major CSR slabs directly from HDF5 `indptr`/`indices`/`data` using only `h5py` (decoding both modern `/obs/<col>` and legacy AnnData `<= 0.7` `/obs/__categories`, binding `x_key="raw/X"` strictly to `/raw/var`, and warning if `/X` has non-integer or negative values when `/raw/X` exists).
- **Single-pass streaming pseudobulk (`run_streaming_pseudobulk_cr2`):** Streams chunks **once** in $`O(\text{nnz})`$ time and $`O(G \cdot K_{\text{unit}} + \text{chunk\_nnz})`$ RAM (`quickmaffs_pseudobulk_csr_f64`). Because uncanonical CSR chunks can hold duplicate `(gene, cell)` entries and $`(a + b)^2 \ne a^2 + b^2`$, we deduplicate column indices per row before squaring counts to compute exact within-unit cell variance and Fano burst diagnostics:

```math
\bar y_{gu} = \frac{Y_{\text{pb},gu}}{\max(n_u, 1)}, \qquad \mathrm{var}_{\text{cell},gu} = \frac{\max(S_{2,\text{pb},gu} - Y_{\text{pb},gu}^2 / \max(n_u, 1),\, 0)}{\max(n_u - 1, 1)}, \qquad \text{Fano}_{gu} = \frac{\mathrm{var}_{\text{cell},gu}}{\max(\bar y_{gu}, 10^{-12})}.
```

On a 1M-cell synthetic benchmark (`64` genes), streaming pseudobulk runs in `5.05 s` (`26.1 MB` Python allocation).

- **Multi-pass out-of-core cell-level NB-CR2 (`run_streaming_cell_cr2`):** Fits exact cell-level Huber NB-GLM + donor-clustered Bell-McCaffrey CR2 + full $`(F+K)\times(F+K)`$ Stefanski-Boos correction without loading the full matrix into RAM:
  - *Pass 1:* Shifted-origin design moments (`dX_c = X_c - x_anchor`), per-cluster Gram matrices, positive-cluster masks, and sparse OLS warm-start.
  - *Optional Pass 1b:* Pool-deconvolved unbiased or Relative Log Expression (RLE) size factors over $`M_{\text{pool}} \in [4, 4096]`$ pools (zero $`O(N)`$ RAM).
  - *IRLS & parallel bracketed dispersion passes:* `quickmaffs_csr_irls_chunk_accum_f64` and `quickmaffs_csr_disp_chunk_accum_f64` evaluate the 12-point dispersion log-grid in one pass and refine 16 native (or 6 Python) candidates per pass in parallel to minimise disk scans (`5 to 6` passes to log-bracket tolerance `1e-11` weighted / `1e-9` unweighted).
  - *CR2 + Stefanski-Boos pass:* `quickmaffs_csr_cr2_chunk_accum_f64` accumulates exact per-(gene, cluster) breads, scores, and Poisson floors in a single pass. On a 1M-cell, `16`-gene speed benchmark (moment dispersion, Stefanski-Boos disabled), cell-CR2 runs in `14.36 s` (`27.9 MB` Python, `+36.2 MB` RSS); on the separate `400`-cell, `24`-gene exact parity benchmark against in-memory NB-CR2, maximum discrepancy is `5.94e-12`. Boundary-separated genes are explicitly neutralised (`testable=False, p_comp=1.0`, `RuntimeWarning`) because streaming does not run in-memory Firth refits.

### 3.2 Continuous-Manifold Donor-CR2 (`plugins/manifold.py`, `native/quickmaffs_manifold.cpp`)
*Attribution:* Our continuous-manifold architecture was directly inspired by Alexander Tarashansky / OpenEvidence `isocline` (MIT License), adapted to strict zero-SciPy C++20 with biological-donor CR2 inference and Pairwise-Hodge modal-ambiguity protection.

1. **4-Pass Streaming Within-Donor PCA (`streaming_within_donor_pca`):** Processes cells in fixed-size chunks (`16,384` cells $`\times`$ up to `2,000` selected genes per chunk, never materialising an $`N \times G`$ dense expression matrix; the resulting `(N, 15)` float64 cell embedding scales linearly with $`N`$, e.g., `~1.12 GiB` at 10M cells) to select high-variance genes, compute donor means, accumulate within-donor gene covariance $`S_{\text{within}}`$, and project cells onto `n_comps = 15` components.
2. **Coifman-Lafon $`\alpha = 1`$ Landmark Laplace-Beltrami Manifold (`build_landmark_manifold`):** Places $`K = \mathrm{clip}(\lfloor N / \max(15 D, 60) \rfloor, 1, 36)`$ deterministic farthest-point landmarks across $`D`$ donors, estimates TwoNN intrinsic dimension $`\hat m_{\text{int}} = \mathrm{clip}(1 / \mathrm{median}(\ln(d_2 / d_1)), 1, \min(n_{\text{comps}}, 8))`$, and builds the Coifman-Lafon $`\alpha = 1`$ diffusion operator over adaptive local scales $`\sigma_i = d_{i, \max(k_{\text{lm}}//2, 1)}`$ ($`k_{\text{lm}} = \min(\max(4, \lceil\log_2 K\rceil), K-1)`$). Why $`\alpha = 1`$ specifically? Dividing the kernel by local sampling density removes uneven cell-count density so leading eigenmodes $`\psi_m`$ ($`1 \le m \le R`$) track biological cell-state geometry rather than sequencing density.
3. **Three-Component Donor-CR2 Decomposition & Paired Schur CR2 (`paired_schur_cr2`):**
   - **Component 1 (`p_global`):** Global donor-level pseudobulk DE via Huber NB-CR2 + Two-Stage Pairwise-Hodge + Asymmetric ASH.
   - **Component 2 (`p_smooth`, manifold eigenmodes):** For each spectral eigenmode $`m`$, partitions cells into positive vs negative spectral poles within each donor so donor baselines cancel out algebraically. Initial log-ratio regressions initialise dispersion, and `_fit_paired_smooth_mode_cr2` fits **paired Firth Negative Binomial counts** across donors and passes the resulting paired precision weights $`w_{\text{pair},d}`$ into `paired_schur_cr2` with donor design matrix $`X_d`$, bread $`S = \sum_d w_{\text{pair},d} x_d x_d^\top`$, contrast weights $`a_d = c^\top S^{-1} x_d`$, and Bell-McCaffrey df:

```math
h_d = w_{\text{pair},d} x_d^\top S^{-1} x_d, \qquad q_d^2 = \frac{a_d^2 w_{\text{pair},d}}{1 - h_d}, \qquad \tilde q_d^2 = \frac{q_d^2}{\sum_j q_j^2 (1 - h_j)},
```

```math
\mathrm{tr}(\tilde G^2) = \sum_d \tilde q_d^4 - 2\sum_d h_d \tilde q_d^4 + \mathrm{tr}\!\big((S^{-1} K)^2\big), \qquad df_{\text{BM}} = \mathrm{clip}\!\left(\frac{1}{\mathrm{tr}(\tilde G^2)},\, 1,\, n_{\text{active}} - p\right),
```

   where $`K = \sum_d w_{\text{pair},d} \tilde q_d^2 x_d x_d^\top`$. Upward-safe Smyth EB ($`\lambda_g = \min(d_0, \nu_g, 50)`$ with zero df boost) and a paired-pole Hodge gauge variance floor guard each mode before combining eigenmodes via Weighted Simes with weights $`1 / (1 + \lambda_m)`$ (prioritising smooth low-frequency state shifts over noisy high-frequency oscillations).
   - **Component 3 (`p_rare`):** Micro-strata (local Voronoi niches missed by smooth global modes) with $`n_{\text{pres}} \ge \max(p + 2, 4)`$ and full-rank $`X`$, masking any stratum with unmoderated $`df_{\text{BM}} < 1.5`$ and inheriting the global modal-ambiguity floor.
   - **Omnibus & cell isoclines:** Combines active `{p_global, p_smooth, p_rare}` via Weighted Simes and supports lazy Nystrom diffusion interpolation (`interpolate_cell_isoclines`, smoothing landmark gene effect profiles $`v \leftarrow P_c^{n_{\text{smooth}}} v`$ via the landmark-to-landmark transition matrix $`P_c`$ and then mapping smoothed landmark values onto cells via `v[strata_arr]`).

---

## 4. Honest Boundaries

- **Extreme donor cell-count imbalance (`10x to 50x`):** Although `run_streaming_cell_cr2` can apply exchangeable cluster weights under imbalance, when donor cell counts vary by `10x to 50x` alongside strong intra-donor correlation, prefer `mode="pseudobulk"` over cell-level CR2.
- **Streaming Firth separation:** `run_streaming_cell_cr2` intentionally neutralises boundary-separated genes (`testable=False`) rather than loading the full cell matrix into RAM for iterative Firth refits; inspect separated genes with `mode="pseudobulk"`.
- **Multi-donor replication is required:** Continuous-manifold DE requires multiple biological donors as replicates; on a single-donor dataset, no test can separate donor variation from cell-state variation.

---

## 5. Code & Verification Map

- **Core Python & C++20:** [`quickmaffs/streaming.py`](../../quickmaffs/streaming.py), [`quickmaffs/plugins/manifold.py`](../../quickmaffs/plugins/manifold.py), [`quickmaffs/plugins/singlecell.py`](../../quickmaffs/plugins/singlecell.py), [`quickmaffs/adapters.py`](../../quickmaffs/adapters.py), [`native/quickmaffs_sparse.cpp`](../../native/quickmaffs_sparse.cpp), [`native/quickmaffs_manifold.cpp`](../../native/quickmaffs_manifold.cpp).
- **Zero-SciPy Verification:** [`audits/verify_receipt_12_streaming_v5.py`](../../audits/verify_receipt_12_streaming_v5.py), [`tests/test_v5_streaming_spec084.py`](../../tests/test_v5_streaming_spec084.py), [`tests/test_v11_manifold_and_hodge.py`](../../tests/test_v11_manifold_and_hodge.py), [`tests/test_v5_blind_audit_polish.py`](../../tests/test_v5_blind_audit_polish.py).

---
[Prev: Section 1](01_bulk_high_p_and_cancer_mode.md) | [Method Notes Index](README.md) | Next: [Section 3 (Survival & Longitudinal)](03_survival_and_longitudinal.md)
