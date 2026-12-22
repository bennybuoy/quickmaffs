# Method Receipt 09: QuickMAFFS v5.0 Unified Formal Mathematical Specification (Specs 08.1 through 08.4)

**Status:** Shipped formal mathematical specification governing **QuickMAFFS `v5.0.0`** (following Wave 0 `gpt-6.3-astra` mathematical hardening across all 8 subsystems and `CLEAN PASS 7/7` final sign-off).  
**Constraint Standard:** Strict zero SciPy (`sys.modules["scipy"] = None` across all QuickMAFFS engines and all Method Receipt parity verifiers), portable `-march=x86-64 -mtune=generic` C++17 OpenMP + runtime FMV (`AVX-512` / `AVX2` / `SSE2`) native kernels, deterministic IEEE-754 `float64`, and unified Layer 1 textbook parity + Layer 2 `DonorEvidence` / `FeatureMathReceipt` Python + Base-R replay.

---

## Spec 08.1: Exact Tiled-Kernel Sub-Cellular Spatial Spectral & Paracrine L-R Engine + Cell-Area / Background Offset Modeling

### 08.1.1 Motivation & Primary-Data Forensic Grounding

External wet-lab validation of QuickMAFFS `v4.0.1` on the 5-patient sub-cellular **CosMx SMI FFPE Human NSCLC** cohort (`He et al. 2022`, `399,281` mixed Tumor-Stroma cells across `120` FOVs, `P = 5` lung cancer patients) and the independent `gpt-6.3-astra` audit exposed four concrete mathematical gaps in `v4.0` spatial inference:

1. **Sub-Cellular Loewner Tail Inflation (`rho_perp = 7.04` on CosMx):** In Spec 07.6, bounding the omitted complement variance by the spectral-edge ratio $`\rho_{\perp,m} = \max(1, \lambda_{R,m} d_{\perp,m} / (\widehat{\mathrm{tr}}(\tilde{K}_{\text{prod},m}) - \sum_{j \le R} \lambda_{j,m}))`$ divides the edge eigenvalue ($`\lambda_R = 4.645`$ on `Lung12_F01`) by the mean of `3,068` tiny high-frequency tail modes ($`\bar{\lambda}_\perp = 0.684`$), yielding $`\rho_\perp = 6.793`$ (`7.04` cohort median) even though the **actual exact normalized complement-contrast Rayleigh quotient on `Lung12_F01` is only `3.090`** (less than half the variance inflation!). This caused canonical `5/5`-patient concordant paracrine pairs (`COL1A1->ITGB1` $`p_{r4} = 0.0322`$, `COL3A1->ITGB1`, `HLA-DRB1->CD4`) and `4/5`-patient `COL1A1->CD44` ($`p_{r4} = 0.0652`$) to fail `96`-pair BH despite pure-tumor null `FPR@0.05 = 0.0000`.
2. **Exact Complement & Nystrom Underestimation (`S1`, `S2`) and L-R Residual Leakage (`L1`):**
   - For `q = 1` (1-df Matern spectral), assuming complement isotropy underestimates variance by up to `1.98x` when a contrast aligns with omitted mode $`R+1`$.
   - For `q >= 2` (Multi-df Matern Nystrom branch), evaluating $`U_{T,\perp}^\top (F F^\top) U_{T,\perp}`$ omits $`U_{T,\perp}^\top (K - F F^\top) U_{T,\perp} \succeq 0`$.
   - For Nystrom L-R spatial autocrine leakage, $`\mathrm{diag}(A_L W F F^\top A_R) + \mathrm{diag}(W (K - F F^\top))`$ omits the projector difference $`\mathrm{diag}(A_L W E A_R - W E)`$ (residual norm `0.2005` on CosMx `Lung12_F01`).
3. **Band Truncation, Tied Landmarks, and Native CSR Guards (`S3`, `S4`, `S5`, `N1`, `N2`):** Narrow 2-mode bands could leak `H_1` signal when suppressing the second orthogonalization; landmark selection had input-order tie dependence on regular lattices; native CSR multi-contrast omitted `& conv` in `fit_valid` and checked replication before equilibrating contrast row scales.
4. **Compartment Cell-Size / Optical-Background Compositional Shift on Sub-Cellular Imaging:** On CosMx NSCLC, `PanCK+` tumor cells carry `1.51x-2.88x` more total mRNA/cell than `PanCK-` stroma while optical/nonspecific `NegPrb` raw counts scale only `~1.30x` with cell area, causing a genuine physical `0.73x-0.87x` normalized concentration shift (`2/20` `NegPrb` at `r=4/5`, `0/20` at `r=5/5`).

### 08.1.2 Exact Mathematical Specification

#### 1. Memory-Bounded Exact Tiled Matern ($`\nu = 3/2`$) Action
For any tissue block $`m`$ with $`N_m`$ spots/cells and coordinates $`\mathbf{s}_1, \dots, \mathbf{s}_{N_m} \in \mathbb{R}^D`$, the Matern ($`\nu = 3/2`$) correlation kernel $`K_m(\mathbf{s}_i, \mathbf{s}_j) = (1 + \sqrt{3} r_{ij}/\ell_m)\exp(-\sqrt{3} r_{ij}/\ell_m)`$ is never materialized densely for large $`N_m`$. Instead, for any skinny matrix $`V \in \mathbb{R}^{N_m \times c}`$ ($`c \le 64`$) and tile size $`B = 512`$, compute exact full-kernel products in $`O(B^2)`$ peak memory:

```math
(K_m V)_{I,:} = \sum_{J} K_m(I, J) V_{J,:}, \qquad \mathrm{diag}(A K_m B^\top)_I = \sum_{J} \mathrm{rowsum}\!\left(A_{I,:} \circ (K_m(I, J) B_{J,:}^\top)\right).
```

Because $`c`$ is small (typically $`r_0 \le 12`$, $`q \le 8`$), exact full-kernel evaluation on a `4,000`-cell CosMx FOV takes only milliseconds in pure BLAS `DGEMM` without ever allocating a `128 MB` dense $`N_m \times N_m`$ matrix.

#### 2. Exact Full-Kernel Complement-Contrast Covariance (Unifying `q = 1` and `q >= 2`)
Let $`Q_{0,m} \in \mathbb{R}^{N_m \times r_{0,m}}`$ be the orthonormal nuisance basis, $`U_m \in \mathbb{R}^{N_m \times R_m}`$ be the orthonormal retained eigenbasis ($`Q_{0,m}^\top U_m = 0`$, $`U_m^\top U_m = I_{R_m}`$, using exact `eigh` or Nystrom + QR), and $`U_{T,m} \in \mathbb{R}^{N_m \times q}`$ be the orthonormal contrast basis ($`Q_{0,m}^\top U_{T,m} = 0`$). Decompose $`U_{T,m} = U_m A_m + U_{T,\perp,m}`$ with $`A_m = U_m^\top U_{T,m}`$ and $`U_{T,\perp,m} = (I - U_m U_m^\top) U_{T,m}`$.

Using exact tiled full-kernel products $`K_m Q_{0,m}`$, $`K_m U_m`$ (or exact diagonal eigenvalues on the exact-`eigh` branch), and $`K_m U_{T,\perp,m}`$:
1. **Exact Nuisance-Projected Trace:**

   ```math
   \mathrm{tr}(\tilde{K}_m) = N_m - \mathrm{tr}\!\left(Q_{0,m}^\top K_m Q_{0,m}\right), \qquad \mathrm{tr}_{\perp,m} = \max\!\left(\mathrm{tr}(\tilde{K}_m) - \sum_{j=1}^{R_m} \mathbf{u}_{m,j}^\top K_m \mathbf{u}_{m,j}, \; 10^{-12}\right).
   ```

2. **Exact Full-Kernel Complement-Contrast Covariance Matrix ($`q \times q`$, strictly PSD):**

   ```math
   C_{\perp,m} = U_{T,\perp,m}^\top \tilde{K}_m U_{T,\perp,m} = U_{T,\perp,m}^\top K_m U_{T,\perp,m} \succeq 0,
   ```

   and exact full-kernel complement Rayleigh inflation tensor:

   ```math
   R_{\perp,m} = \frac{d_{\perp,m}}{\mathrm{tr}_{\perp,m}} \, C_{\perp,m}, \qquad \bar{\lambda}_{\perp,m} = \frac{\mathrm{tr}_{\perp,m}}{d_{\perp,m}}, \qquad \rho_{\perp,\text{exact},m} = \frac{\lambda_{\max}(C_{\perp,m})}{\bar{\lambda}_{\perp,m} \cdot \max(\|U_{T,\perp,m}\|_2^2, 10^{-12})}.
   ```

   For both `q = 1` (resolving `S1`) and `q >= 2` Nystrom (resolving `S2`), replacing $`a_{\perp}^2`$ or Nystrom $`F F^\top`$ with the exact full-kernel matrix $`R_{\perp,m}`$ guarantees **zero underestimation** from $`K - F F^\top \succeq 0`$ and **zero spectral-edge over-inflation** from $`\lambda_R / \bar{\lambda}_\perp`$. Furthermore, to account for approximate Nystrom eigenvectors where $`U_m^\top K_m U_{T,\perp,m} \ne 0`$, we include the exact Cauchy-Schwarz cross-term bound or direct exact full-kernel projected covariance $`C_{\text{tot},m} = U_{T,m}^\top K_m U_{T,m}`$ when calibrating the retained + complement sum!
3. **Closing `S3`, `S4`, `S5`, `N1`, `N2`:**
   - **Band Merging (`S4`):** Merge adjacent frequency bands whenever $`d_{m,b} - q_{m,b} < 4`$ so no required signal direction in $`\mathrm{span}(\tilde{A}_{m,b}, V_{m,b}^{\text{sig}})`$ is ever truncated to manufacture residual df (`0.0` exact $`H_1`$ leakage across all band widths).
   - **Retained Rank Guard (`S3`):** Verify post-degeneracy retained rank $`R_m^{\text{eff}} \ge 2q + 6`$; if not satisfied, use exact full-kernel calibration or neutralize the block rather than silently falling back to unwhitened variance.
   - **Permutation-Equivariant Landmarks (`S5`):** Break geometric landmark ties deterministically using canonical coordinate-tuple hashes / persistent spot IDs (and symmetric tie-orbit inclusion where feasible) so permuting input rows never alters the landmark set.
   - **Native CSR Multi-Contrast (`N1`, `N2`):** Enforce `fit_valid = all(isfinite(beta)) & isfinite(phi) & conv` (excluding non-converged GLM iterates from CR2, EB, and omnibus tests), and row-equilibrate contrast matrix $`C`$ onto an orthonormal row-space basis before checking cluster replication and bread conditioning.

#### 3. Exact Tiled Product-Kernel Autocrine Annihilation (`L1`) & Exact Product-Kernel Contrast Variance (`L2` / CosMx Power Unlock)
In `build_lr_product_matern32_spectral_basis` and `_compute_lr_spectral_variance`:
1. **Exact Full-Kernel Spatial Autocrine Leakage (`L1`):** With $`Q_{1,L,m}`$ ($`r_{1L}`$ columns) and $`Q_{1,R,m}`$ ($`r_{1R}`$ columns), compute the exact tiled low-column products $`G_{R,m} = K_m Q_{1,R,m}`$ and $`G_{L,m} = K_m (W_m^\top Q_{1,L,m})`$. Using $`A_R = I - Q_{1,R} Q_{1,R}^\top`$ and $`A_L = I - Q_{1,L} Q_{1,L}^\top`$, expand $`\mathrm{diag}(A_L W K A_R)`$, $`\mathrm{diag}(A_L W K W^\top A_L)`$, and $`\mathrm{diag}(A_R K A_R)`$ **exactly to machine precision (`< 1e-13`)** in $`O(N_m^2 (r_{1L} + r_{1R})/B)`$ arithmetic, completely eliminating the `0.2005` residual leakage on `Lung12_F01`!
2. **Exact Tiled Product-Kernel Contrast Rayleigh Variance:** For any contrast vector $`\mathbf{u}_{t,m}^{\text{prod}}`$ orthogonal to $`Q_{0,m}^{\text{post}}`$, let $`\mathbf{v}_m = D_{\text{prod},m}^{-1/2} \mathbf{u}_{t,m}^{\text{prod}}`$ (and complement component $`\mathbf{v}_{\perp,m} = D_{\text{prod},m}^{-1/2} \mathbf{u}_{t,\perp,m}^{\text{prod}}`$). Compute the exact quadratic forms directly tile-by-tile ($`B \times B`$ tiles):

   ```math
   q_{\text{tot},m} = \mathbf{v}_m^\top \left(S_m^{(L)} \circ S_m^{(R)}\right) \mathbf{v}_m, \qquad q_{\perp,m} = \mathbf{v}_{\perp,m}^\top \left(S_m^{(L)} \circ S_m^{(R)}\right) \mathbf{v}_{\perp,m},
   ```

   where tile $`(I, J)`$ of $`S_m^{(L)} = A_{L,m} W_m K_m W_m^\top A_{L,m}`$ and $`S_m^{(R)} = A_{R,m} K_m A_{R,m}`$ are formed from $`K_m(I, J)`$ and the precomputed low-rank projector factors $`G_{L,m}, G_{R,m}`$! Because the exact normalized complement Rayleigh ratio $`\rho_{\perp,\text{exact},m} = \max(1.0, q_{\perp,m} / (\|\mathbf{u}_{t,\perp,m}\|_2^2 \bar{\lambda}_{\perp,m}))`$ replaces the worst-case spectral-edge bound $`\lambda_R / \bar{\lambda}_\perp`$, CosMx `Lung12_F01` drops immediately from **`6.793 -> 3.090`** with **zero** underestimation against the full product kernel!
3. **Optional Exchangeable Fixed-Geometry Dual-Field Monte Carlo Calibration (`lr_calibration in {"analytic", "mc_field"}`):** Because $`Z_i = (A_L W \mathbf{r}_L)_i \cdot (A_R \mathbf{r}_R)_i`$ is a product of two spatially correlated fields (non-Gaussian marginals), `lr_calibration="mc_field"` generates $`B`$ (default `999`) exchangeable null realizations of $`(\mathbf{r}_L^{(b)}, \mathbf{r}_R^{(b)})`$ from the exact Matern-$`3/2`$ correlation factor on the fixed tissue geometry, pushes them through the exact $`A_L W`$, $`A_R`$, and $`Q_0^{\text{post}}`$ operators, and calibrates the per-donor statistic against the exact finite-sample exchangeable null distribution (with shared block-level null draws reusable across all pairs in $`O(B R_m)`$!).

#### 4. Label-Blind Cell-Area / Negative-Probe Optical Background Offset (`background_covariate`)
When `background_covariate` (e.g., per-cell segmentation area $`a_i > 0`$ or mean negative-control probe count per cell, normalized to mean `1` within block $`m`$) is provided to `run_spatial_gradient_cr2`, `run_spatial_multidf_spectral_cr2`, or `run_spatial_lr_niche_cr2`:
- Fit the strictly **label-blind** two-component additive null mean model on all spots $`i \in \mathcal{I}_m`$ (without accessing domain or gradient labels):

  ```math
  \mu_{ig}^{(0)} = s_i \hat{\lambda}_{m,g} + a_i \hat{b}_{m,g}, \qquad \hat{\lambda}_{m,g} \ge 0, \quad \hat{b}_{m,g} \ge 0,
  ```

  via closed-form 2-variable non-negative Poisson-weighted least squares (checking the interior solution and both boundary rays $`\hat{\lambda}=0`$, $`\hat{b}=0`$, selecting the nonnegative minimizer of Pearson deviance).
- For genuine biological transcripts ($`\hat{b}_{m,g} \approx 0`$), this reduces identically to $`\mu_{ig}^{(0)} = s_i \hat{\lambda}_{m,g}`$. For optical/nonspecific probes whose counts track cell area $`a_i`$ rather than total mRNA library size $`s_i`$, $`\hat{\lambda}_{m,g} \approx 0`$ and $`\mu_{ig}^{(0)} = a_i \hat{b}_{m,g}`$, yielding exact zero conditional mean $`\mathbb{E}_{H_0}[Y_{ig} - \mu_{ig}^{(0)} \mid s_i, a_i] = 0`$ even under `3x` tumor-vs-stroma total-UMI shifts!

### 08.1.3 When NOT to Trust This
- When `cell_area` is tightly collinear with biological signal (e.g., true cell-size-regulated genes in hypertrophy), `background_covariate` can absorb genuine area-coupled biological expression; keep `background_covariate=None` as default and enable explicitly on imaging panels with verified `NegPrb` / area background.
- `lr_calibration="mc_field"` calibrates strictly under the independent Gaussian Matern-$`3/2`$ dual-field null; strong heavy-tailed single-cell dropout or unmodeled tissue-tear discontinuities still require multi-donor partial conjunction (`r >= 2` independent biological donors).

---

## Spec 08.2: Single-Cell Multiome (scATAC + scRNA) Cis-Regulatory Peak-to-Gene Causal Linkage

### 08.2.1 Biological Problem
Linking chromatin accessibility peaks (scATAC-seq) to target gene transcription (scRNA-seq) across paired single-cell multiome nuclei is currently dominated by cell-level Pearson/Spearman correlation tools (`Signac::LinkPeaks`, `ArchR`, `FigR`). Treating `10,000-100,000` nuclei from `P = 4-20` donors as independent observations produces catastrophic pseudoreplication false positives and confounds true cis-regulatory enhancer-promoter coupling with global chromatin openness (FRiP / ATAC depth), RNA library size, and shared cell-type composition.

### 08.2.2 Exact Mathematical Specification (`quickmaffs/plugins/multiome.py`: `run_multiome_peak_gene_cr2`)

Given paired single-cell counts $`Y^{\text{RNA}} \in \mathbb{R}^{G \times N_{\text{cell}}}`$, $`Y^{\text{ATAC}} \in \mathbb{R}^{M \times N_{\text{cell}}}`$, biological unit IDs $`u(i) \in \{1, \dots, U\}`$ (biological donors $`d`$, or `(donor, cell_type)` strata clustered by biological donor $`d`$), gene TSS coordinates `(chrom, tss)`, peak intervals `(chrom, start, end)`, cis search radius `window_bp` (default `250_000` bp), and optional unit-level confounders $`W \in \mathbb{R}^{U \times p_W}`$ (auto-augmented with log RNA depth, log ATAC depth, and ATAC FRiP / library ratio):

1. **Zero-Densification Donor-Unit Aggregation & Exact Poisson-Debiased Log Profiles:**
   Aggregate RNA and ATAC counts per biological unit $`u`$ via O(nnz) CSR summation without ever densifying cell matrices. Compute dispersion-unbiased size factors separately for RNA ($`s_u^{\text{RNA}}`$) and ATAC ($`s_u^{\text{ATAC}}`$), yielding unit-level profiles $`E_{g,u}`$ (gene) and $`A_{m,u}`$ (peak) with exact finite-count pseudocount de-biasing.
2. **Batched Donor-Cross-Fitted Robinson `DML-CR2` Cis-Linkage Test:**
   For each candidate cis pair $`(m, g)`$ with $`\text{chrom}_m = \text{chrom}_g`$ and $`|\text{mid}_m - \text{tss}_g| \le \text{window\_bp}`$:
   - Partition biological donors $`d \in \{1, \dots, P\}`$ into $`K_f`$ folds (default $`K_f = \min(5, P)`$, strictly never splitting a donor across folds; bypassing cross-fitting when $`W = \emptyset`$ per Wave 0 finding `D2`).
   - Fit batched GCV-Ridge nuisance predictors $`\hat{E}_g^{(-f)}(W)`$ and $`\hat{A}_m^{(-f)}(W)`$ using strictly training-fold standardization and SVD (`O(G + M)` nuisance fits, NOT `O(|cis pairs|)`!).
   - Form Neyman-orthogonal residuals $`\tilde{e}_{g,u} = E_{g,u} - \hat{E}_g^{(-f)}(W_u)`$ and $`\tilde{a}_{m,u} = A_{m,u} - \hat{A}_m^{(-f)}(W_u)`$, verify unregularized peak estimability (`D3`) and overlap, and compute the exact donor-clustered CR2 slope, Bell-McCaffrey `df` (exact tiled rank-2 contraction for all `P`), two-sided Student-$`t`$ $`p_{\text{cr2}}`$, and `SPA-CR2` / exact donor sign-flip tail $`p_{\text{exact}}`$.
3. **GC-Content & Accessibility-Matched Trans-Chromosome Background Calibration (`S_K`-Safe Empirical Null):**
   For each cis pair $`(m, g)`$, draw $`B_{\text{bg}}`$ (default `100`) strictly **trans-chromosome** peaks ($`\text{chrom}_{m'} \ne \text{chrom}_g`$) matched in both GC-content quantile (if provided) and mean ATAC accessibility decile to peak $`m`$ (computed strictly label-blind from peak metadata + total ATAC marginals). Evaluate the exact same batched DML-CR2 t-statistic across matched trans background pairs to report both:
   - Parametric/CR2 `q_bh` across all cis pairs, and
   - Empirical trans-calibrated $`p_{\text{bg},mg}`$ (guarding against unmeasured global trans-chromatin co-variation) + `DonorEvidence` / Layer 2 `FeatureMathReceipt` with standalone Python & Base-R replay!
4. **Optional Enhancer CRISPRi Causal Triangulation:** When paired Perturb-seq summary effects (`run_perturb_v4_cr2`) are provided for targeted enhancers, report directional concordance and joint Intersection-Union (`IUT`) causal cis-regulatory support.

### 08.2.3 When NOT to Trust This
- When biological donor count $`P < 6`$, cross-fitted `DML-CR2` has limited degrees of freedom; set `min_donors=6` (or aggregate donor-replicated `(donor, cell_type)` pseudobulks strictly clustered at the biological donor level, never treating metacells from 1 donor as independent replicates!).
- Cell-type-specific enhancers tested on unstratified whole-tissue pseudobulks without cell-type proportions in $`W`$ will reflect cell-type abundance co-variation; pass cell-type composition PCs or stratify by cell type first.

---

## Spec 08.3: Bare-Metal C++17 Competing-Risks Fine-Gray Subdistribution Hazard + Hospital Frailty & Longitudinal-Survival Bridge

### 08.3.1 Biological Problem
In clinical oncology and multi-center cohorts, treating competing mortality (e.g., non-cancer death, treatment toxicity, or secondary malignancy) as independent right-censoring in Cox PH regression biases cumulative incidence estimates and distorts biomarker hazard ratios. Standard `cmprsk::crr` runs naive $`O(N^2)`$ single-threaded loops with zero hospital random frailty, zero CR2 sandwich, and zero exact/saddlepoint calibration.

### 08.3.2 Exact Mathematical Specification (`native/quickmaffs_survival.cpp`, `quickmaffs/plugins/survival.py`)

#### 1. Exact $`O(N)`$ Prefix-Sum Factorized Fine-Gray Subdistribution Hazard with Mundlak Hospital Frailty
Let patient $`i \in \{1, \dots, N\}`$ in hospital $`h(i) \in \{1, \dots, H\}`$ have observed time $`T_i > 0`$, event status $`\delta_i \in \{0\text{ (censored)}, 1\text{ (primary event)}, 2\text{ (competing event)}\}`$, clinical covariates $`Z_i`$, and Mundlak-decomposed biomarker $`(x_i^{\text{within}}, \bar{x}_{h(i)})`$ with hospital frailty $`b_h \sim \mathcal{N}(0, \tau^2)`$.

1. **Left-Continuous Kaplan-Meier Censoring Survival $`\hat{G}(t)`$:**
   Sort patients by $`T_i`$ ascending. Treating $`\mathbb{I}(\delta_i = 0)`$ as the censoring event (breaking ties with events before censorings per Fine & Gray 1999), compute exact Kaplan-Meier $`\hat{G}(t^-)`$ (global or hospital-stratified when every hospital has sufficient censorings; floored at $`\epsilon_G = 10^{-8}`$).
2. **Exact $`O(N)`$ Prefix-Sum Factorization of Fine-Gray Risk Sets:**
   At each primary event time $`t_i`$ ($`\delta_i = 1`$), the Fine-Gray risk set combines at-risk patients ($`T_j \ge t_i`$, weight $`1`$) and prior competing-event patients ($`T_j < t_i, \delta_j = 2`$, weight $`w_{ij} = \hat{G}(t_i^-) / \hat{G}(T_j^-)`$). For linear predictor $`\eta_j = \theta^\top \mathbf{x}_j + b_{h(j)}`$, define:
   - Reverse suffix sums over all $`j`$ with $`T_j \ge t_i`$: $`S_0^{\text{at}}(t_i) = \sum_{T_j \ge t_i} e^{\eta_j}`$, $`S_1^{\text{at}}(t_i) = \sum_{T_j \ge t_i} e^{\eta_j} \mathbf{x}_j`$, $`S_2^{\text{at}}(t_i) = \sum_{T_j \ge t_i} e^{\eta_j} \mathbf{x}_j \mathbf{x}_j^\top`$.
   - Forward prefix sums over competing events $`\delta_j = 2`$ with $`T_j < t_i`$:

     ```math
     C_0(t_i) = \sum_{T_j < t_i, \delta_j = 2} \frac{e^{\eta_j}}{\hat{G}(T_j^-)}, \quad C_1(t_i) = \sum_{T_j < t_i, \delta_j = 2} \frac{e^{\eta_j} \mathbf{x}_j}{\hat{G}(T_j^-)}, \quad C_2(t_i) = \sum_{T_j < t_i, \delta_j = 2} \frac{e^{\eta_j} \mathbf{x}_j \mathbf{x}_j^\top}{\hat{G}(T_j^-)}.
     ```

   - Then the exact Fine-Gray risk-set moments at $`t_i`$ are **exact $`O(1)`$ combinations**:

     ```math
     S_k^{\text{FG}}(t_i) = S_k^{\text{at}}(t_i) + \hat{G}(t_i^-) \, C_k(t_i), \qquad k \in \{0, 1, 2\}!
     ```

   This matches the exact $`O(N^2)`$ Fine-Gray partial log-likelihood, score, and observed negative Hessian to **machine epsilon (`< 1e-13`)** in $`O(N)`$ per Newton step inside bare-metal C++17 OpenMP (`quickmaffs_finegray_frailty_batch_f64` in `libquickmaffs_survival.so`), seamlessly reusing our Laplace hospital-frailty profile estimator (`tau^2 >= 0`)!
3. **Exact Fine-Gray (1999) IPCW Censoring-Martingale Influence Correction + Hospital CR2 + `EL-SPA-CR2`:**
   For each patient $`j`$, the complete influence score for parameter $`\beta`$ is $`\mathbf{u}_j^{\text{FG}} = \mathbf{u}_j^{\text{naive}} + \boldsymbol{\psi}_j^{\text{IPCW}}`$, where:
   - $`\mathbf{u}_j^{\text{naive}}`$ is the standard weighted Fine-Gray score residual computed in $`O(N)`$ reverse/forward cumulative passes, and
   - $`\boldsymbol{\psi}_j^{\text{IPCW}} = \int_0^{\infty} \frac{\mathbf{q}(u)}{\pi(u)} \, d\hat{M}_j^C(u)`$ accounts exactly for the sampling variance of Kaplan-Meier $`\hat{G}(t)`$ (Fine & Gray 1999, eq. 9-10; also computed in $`O(N)`$ via cumulative sums over censoring times!).
   Summing $`\mathbf{u}_j^{\text{FG}}`$ within hospital $`h`$ yields hospital-clustered CR2 sandwiches, Bell-McCaffrey `df`, Matrix EB (with Wave 0 `V1` pre-EB degeneracy gate), `EL-SPA-CR2` (with Wave 0 `V2`/`V3`/`V4` hardening), `DonorEvidence`, and Layer 2 `FeatureMathReceipt` Python + Base-R replay!

#### 2. Causal Two-Stage Longitudinal-Survival Bridge (`run_longitudinal_survival_cr2`)
Given repeated-measures biomarker observations $`(i, t_{ik}, y_{ik})`$ nested in patients $`i`$ and hospitals $`h(i)`$ and a landmark time $`t_L \ge 0`$:
1. Strictly exclude all post-landmark observations ($`t_{ik} > t_L`$) and patients whose event/censoring occurred at or before $`t_L`$ ($`T_i \le t_L`$), guaranteeing **zero immortal-time bias**.
2. Fit empirical-Bayes shrunk within-patient linear trajectory models $`y_{ik} = \alpha_i + \gamma_i (t_{ik} - t_L) + \epsilon_{ik}`$ (random intercept + slope BLUP shrunk toward cohort prior across patients with `>= 2` measurements, propagating exact posterior variance $`\mathrm{Var}(\alpha_i, \gamma_i \mid \mathbf{y}_i)`$ into measurement-error-aware regression calibration).
3. Feed landmark level $`\hat{\alpha}_i`$ and trajectory velocity $`\hat{\gamma}_i`$ (with optional 2-df joint omnibus test) into the bare-metal C++17 Mundlak-frailty Cox or Fine-Gray competing-risks engine (`run_survival_finegray_cr2`), yielding hospital-clustered CR2 + `EL-SPA-CR2` + Layer 2 receipts.

### 08.3.3 When NOT to Trust This
- When competing events are absent (`sum(status == 2) == 0`), Fine-Gray reduces identically to standard Cox PH (verified to `< 1e-13`).
- When censoring survival $`\hat{G}(t)`$ approaches zero in extreme right tails (late competing events with tiny at-risk censoring counts), IPCW weights $`\hat{G}(t_i^-)/\hat{G}(T_j^-)`$ can inflate variance; truncate or stabilize weights above `max_ipcw_weight` (default `50.0`) and inspect `max_donor_influence_pct` in Layer 2 receipts.
- Never apply longitudinal landmark summaries without verifying $`T_i > t_L`$ and $`t_{ik} \le t_L`$; post-baseline measurements used without landmarking induce immortal-time bias.

---

## Spec 08.4: Out-of-Core Streaming `100M`-Cell Atlas Engine

### 08.4.1 Biological Problem
Modern single-cell atlases (CELLxGENE, Human Cell Atlas, Tahoe-100M) reach `10M-100M` cells across `100-5,000` biological donors. Materializing the full CSR count matrix in RAM requires `50-500 GB` even in sparse format. Yet every single sufficient statistic in QuickMAFFS's pseudobulk CR2, Perturb-seq IPF, and cell-level NB-CR2 algorithms is **strictly additive across disjoint cell chunks**!

### 08.4.2 Exact Mathematical Specification (`quickmaffs/streaming.py`, `native/quickmaffs_sparse.cpp`)

Define a minimal zero-SciPy chunk stream interface (`ChunkedCSRStream` supporting disk-backed `.npz` shard directories, `h5py` chunked `AnnData` `.h5ad` files read in contiguous CSR row/cell slabs without importing `scipy`, or any Python generator yielding `(chunk_csr, chunk_meta)` of at most `chunk_cells` cells, default `65_536`, bounded to `< 512 MB` RAM):

1. **Single-Pass Exact Streaming Pseudobulk + Burst-Safe Sum-of-Squares (`run_streaming_pseudobulk_cr2`):**
   Stream chunks $`c = 1, \dots, C`$ once in $`O(\text{nnz})`$:
   - Accumulate exact `(G, K_unit)` count sums $`Y_{\text{pb}} = \sum_c Y_{\text{pb}}^{(c)}`$, exact within-unit sum-of-squares $`S_2 = \sum_c S_2^{(c)}`$ (for Huber-White burst diagnostics), exact cell counts $`n_k`$, and exact library depths $`L_k`$.
   - Dispatch the compact `(G, K_unit)` matrix directly to `run_de` (NB-CR2 + Matrix EB + `SPA-CR2` / `EL-SPA-CR2`) or `run_perturb_v4_cr2`, achieving **exact bit-for-bit (`< 1e-13`) identity** with full in-memory aggregation at $`O(G \cdot K_{\text{unit}})`$ RAM regardless of whether $`N_{\text{cell}} = 10^4`$ or $`10^8`$!
2. **Exact Two-Pass + Additive-IRLS Out-of-Core Cell-Level NB-CR2 (`run_streaming_cell_cr2`):**
   - **Pass 1 (Size Factors & Initialization):** Stream chunks to accumulate per-cell library totals, exact gene means $`\bar{y}_g`$, and global reference profile (supporting `"libsize"` or exact `"rle"` dispersion-unbiased size factors via exact per-chunk ratio medians/sums).
   - **IRLS Passes ($`t = 1, \dots, T_{\max}`$, exact additive chunk accumulation):** For each chunk $`c`$, invoke a new native C++17 chunk-accumulator kernel `quickmaffs_csr_irls_chunk_accum_f64` in `libquickmaffs_sparse.so` that accumulates into shared `(G, p, p)` Gram matrices $`H_g = \sum_c X_c^\top W_{g,c} X_c`$, `(G, p)` score vectors $`\mathbf{s}_g = \sum_c X_c^\top \mathbf{r}_{g,c}`$, and exact dispersion moments ($`\sum_c \mu_{ig}^2`$, $`\sum_c (y_{ig} - \mu_{ig})^2`$). After each sweep across chunks, solve the compact `(G, p, p)` Newton step in RAM!
   - **Final CR2 Pass (Exact Additive Cluster Bread & Meat):** One final streaming pass invokes `quickmaffs_csr_cr2_chunk_accum_f64` to accumulate exact per-cluster breads $`A_{g,d} = \sum_c X_{c,d}^\top W_{g,c,d} X_{c,d}`$ and exact per-cluster score sums $`\mathbf{g}_{g,d} = \sum_c X_{c,d}^\top \mathbf{r}_{g,c,d}`$ into `(G, P, p, p)` and `(G, P, p)` buffers (for `P <= 2,000` donors, only tens of megabytes!), then applies the exact Bell-McCaffrey CR2 adjustment $`(I - H_{dd})^{-1/2}`$, Matrix EB, `DonorEvidence`, and `FeatureMathReceipt`!
   - **Exactness Theorem 08.4.1:** Because floating-point chunk accumulation uses canonical per-cluster Kahan/compensated summation (or exact double-precision chunk summation in fixed chunk order), `run_streaming_cell_cr2` reproduces in-memory `fit_singlecell_cr2(mode="cell_csr")` across arbitrary chunk sizes (`chunk_cells = 256, 1024, 65536`) to **`< 1e-11`** on every beta, dispersion, CR2 SE, `df_eff`, `p_comp`, and `p_exact` while holding peak RAM strictly $`O(G \cdot P \cdot p^2 + \text{chunk\_nnz})`$!

### 08.4.3 When NOT to Trust This
- Streaming cell-level IRLS requires multi-pass disk reads over chunks (`~6-10` passes); on slow network filesystems with `100M` cells, prefer single-pass `run_streaming_pseudobulk_cr2` (exact donor-level inference in 1 pass!) unless cell-level covariates vary continuously within every donor.
- Never shuffle chunk order across IRLS passes; deterministic chunk ordering ensures reproducible floating-point convergence.

---

## Summary Table of QuickMAFFS v5.0 New Specs (`08.1` to `08.4`)

| Spec | New Capability | Core Mathematical Guarantee | Native / Zero-SciPy Target |
| :---: | :--- | :--- | :--- |
| **08.1** | Exact Tiled-Kernel Sub-Cellular Spatial & L-R + Background Offset | Exact full-kernel complement Rayleigh (`3.09` vs `6.79` on CosMx `Lung12_F01`), `< 1e-13` Nystrom L-R autocrine annihilation (`L1`), zero `S1`-`S5`/`N1`-`N2` defects, optional `mc_field` & `NegPrb`/area offset | `quickmaffs/plugins/spatial.py`, `native/quickmaffs_sparse.cpp`, `quickmaffs/multicontrast.py` |
| **08.2** | Single-Cell Multiome (scATAC + scRNA) Cis-Regulatory Causal Linkage | Donor-clustered cross-fitted batched `DML-CR2` + GC/accessibility-matched trans-chromosome empirical null + CRISPRi triangulation + Layer 2 replay | `quickmaffs/plugins/multiome.py` (new `run_multiome_peak_gene_cr2`) |
| **08.3** | Bare-Metal C++17 Fine-Gray Competing-Risks + Hospital Frailty & Longitudinal Bridge | Exact $`O(N)`$ prefix-sum Fine-Gray likelihood/Hessian (`< 1e-13` vs $`O(N^2)`$ textbook) + IPCW censoring-martingale influence + Hospital CR2 + `EL-SPA-CR2` + zero-immortal-time landmarking | `native/quickmaffs_survival.cpp` (`libquickmaffs_survival.so`), `quickmaffs/plugins/survival.py` |
| **08.4** | Out-of-Core Streaming `100M`-Cell Atlas Engine | Single-pass exact pseudobulk+SS & multi-pass exact additive native CSR IRLS + CR2 (`< 1e-11` vs in-memory) at bounded `< 512 MB` RAM, zero SciPy | `quickmaffs/streaming.py`, `native/quickmaffs_sparse.cpp` (`libquickmaffs_sparse.so`) |
