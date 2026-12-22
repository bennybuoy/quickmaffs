# Method Receipt 07: Multi-df ($`q \ge 2`$) Matern Spectral Quadratic Forms, Bare-Metal CSR Multi-Contrast HTZ CR2, and Donor-Replicated Spatial Ligand-Receptor Niche Co-Gradients

**Components:** `quickmaffs/plugins/spatial.py`, `native/quickmaffs_sparse.cpp` (`native/libquickmaffs_sparse.so`)  
**Verification Script:** `audits/verify_receipt_07_spatial_lr.py`  
**Test Suite:** `tests/test_v4_spatial.py`  
**Constraint Standard:** Zero SciPy (C++17 OpenMP + runtime-dispatched AVX-512 FMV via `libquickmaffs_sparse.so` + pure `NumPy`/`math`), deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Method Receipt 05 (`docs/math_receipts/05_spatial_gradient_partial_conjunction.md`) solved monotonic 1-df donor-replicated spatial niche gradients (`MBP`, `PCP4`, `SNAP25`) with exact `0` false positives on unpermuted White Matter and permuted-depth nulls. Three critical spatial capabilities remained open in QuickMAFFS `v3.0`:

1. **Non-Monotonic Laminar Profiles with Donor-Level Matern Calibration (Spec 07.1):** Many biologically crucial spatial markers peak in an interior anatomical compartment rather than monotonically from edge to edge. In human dorsolateral prefrontal cortex (Maynard et al. 2021 DLPFC `Layer 1..6`), Layer 4 marker `RORB` rises from Layer 1 to Layer 4 and falls from Layer 4 to Layer 6, giving near-zero net linear slope (missed by 1-df `run_spatial_gradient_cr2`). Testing nonlinear B-spline bases ($`q \ge 2`$) across biological donors requires preserving exact `0.0` $`H_1`$ variance leakage, exact $`\mathrm{GL}(q)`$ basis invariance across multi-section donors, and accurate finite-sample Welch-Satterthwaite denominator degrees of freedom without inflating Type I error.
2. **Bare-Metal Multi-Contrast CSR CR2/HTZ Acceleration:** In QuickMAFFS `v3.0`, `run_spatial_cr2(mode="boundary", spline_df=3)` on DLPFC `Layer 1..6` (`14,552` spots x `7,715` genes) replaced the `~35,084 s` `v2.0` dense wall with a chunked Python loop that still required `112.12 s` (`~94 s` in the single-threaded Python per-cluster CR2/HTZ loop plus wasted 1-df PASS 4/Firth work). Replacing that loop with a dedicated OpenMP C++17 CSR kernel (`quickmaffs_csr_multicontrast_cr2_f64`) and a GLM-only CSR pass (`quickmaffs_fit_huber_nb_glm_only_csr_f64`) removes the Python bottleneck completely.
3. **Donor-Replicated Spatial Ligand-Receptor Paracrine Co-Gradients (Spec 07.6):** Standard spatial cell-cell communication tools score raw ligand-receptor products $`L_i R_i`$ or un-orthogonalized neighbor averages $`(W L)_i R_i`$, which trivially fire whenever $`L`$ and $`R`$ are individually enriched in the same tissue region (confounding genuine localized paracrine signaling with macroscopic regional marker co-enrichment), suffer autocrine same-spot confounding ($`W_{ii} > 0`$), and ignore both Matern spatial autocorrelation and cross-donor biological replication.

QuickMAFFS `v4.0` closes all three gaps with:
- **Native C++17 OpenMP Multi-Contrast CSR CR2/HTZ (`quickmaffs_csr_multicontrast_cr2_f64`):** Exact `(X_row, cluster)` bucketing with runtime-dispatched AVX-512DQ/FMA kernels and cancellation-free cluster-pair HTZ trace accumulation (`< 1e-12` parity vs dense/Python, `~10x` faster than `v3.0` and `> 2,600x` faster than `v2.0`).
- **Multi-df Matern ($`\nu = 3/2`$) Contrast-Orthogonal Spectral $`F`$-Test (`compute_matern_spectral_variance_multi`, `run_spatial_multidf_spectral_cr2`, and `spline_df > 1` / `basis_matrix` in `run_spatial_gradient_cr2`):** Dual two-stage SVD band projection ($`E_{m,b}`$, rank $`\le 2q`$), folded complement Matern Rayleigh covariance $`K_{T,\perp,m}`$, column-equilibrated $`\mathrm{GL}(q)`$-invariant multi-section donor Gram pooling, inverse-trace matrix Welch-Satterthwaite $`\nu_{\text{sp},dg}`$, unsigned Benjamini-Heller $`r`$-of-$`P`$ partial conjunction, and outcome-blind $`\mathrm{GL}(q)`$-invariant `DonorEvidence` / Layer 2 `FeatureMathReceipt`.
- **Spatial Paracrine L-R Niche Co-Gradient Test (`build_paracrine_ring_operator`, `build_lr_product_matern32_spectral_basis`, `run_spatial_lr_niche_cr2`, `generate_spatial_lr_receipt`):** Self-excluded ($`W_{ii} = 0`$) edge-homoskedastic Gaussian neighbor ring, lag-expanded sender pre-projection $`A_{L,m}`$ (`0.0` raw ligand gradient leakage), $`D_{\text{prod},m}^{-1/2}`$-scaled post-projection nuisance basis $`Q_{0,m}^{\text{post}}`$, pair-independent projected Schur-Hadamard product kernel $`K_{\text{prod},m}^{\text{corr}}`$ (exact `eigh` and matrix-free Nystrom with exact $`O(\text{nnz}(W_m))`$ sparse-ring diagonal correction), IPR-kurtosis band degrees of freedom, directional $`r`$-of-$`P`$ partial conjunction, joint per-donor marginal co-activation vs mutual co-depletion screening, and exact per-pair Layer 2 `FeatureMathReceipt` replay.

---

## 2. Exact Mathematical Specification

### 2.1 Native C++17 OpenMP Multi-Contrast CSR CR2/HTZ Kernel (`quickmaffs_csr_multicontrast_cr2_f64`)

Given a CSR count matrix $`Y \in \mathbb{R}_{\ge 0}^{G \times N}`$, design matrix $`X \in \mathbb{R}^{N \times F}`$, offsets $`\mathbf{o} \in \mathbb{R}^N`$, full-row-rank contrast matrix $`C \in \mathbb{R}^{q \times F}`$, and cluster labels $`c_i \in \{0, \dots, P-1\}`$:

1. **GLM-Only Sparse Pass (`quickmaffs_fit_huber_nb_glm_only_csr_f64`):** Runs PASS 1..3 of `fit_nb_layout` (exact deterministic increasing log-grid dispersion root scan with Illinois-modified regula falsi polishing and IRLS, skipping the discarded 1-df PASS 4/Firth block). Rows with `< 2` positive spots or non-finite inputs are marked `NaN` so unfitted singletons never enter CR2 or empirical Bayes.
2. **Single-Pass Exact Bucketed CSR CR2 Accumulation:** Groups identical `(X_row, cluster)` pairs by exact `memcmp` (up to `256` buckets; falls back seamlessly to cluster-contiguous layout for continuous covariates). Inside each bucket, runtime-dispatched AVX-512DQ/FMA (`mc_cr2_bucket_avx512`, strictly guarded by `quickmaffs_runtime_has_avx512dq()`; default TU is portable x86-64 SSE2) accumulates Huberized NB scores $`g_{p,g} = X_p^\top u_{p,g}`$, per-cluster breads $`M_{p,g} = X_p^\top W_{p,g} X_p`$, total bread $`H_g = \sum_p M_{p,g}`$, and model meat $`M_{\text{mod},g}`$ in one pass over the sparse row.
3. **Cancellation-Free Pustejovsky-Tipton HTZ Degrees of Freedom:** Letting $`B_g = H_g^+`$, $`V_w = C B_g^{1/2}`$, $`\tilde{V}_w = (V_w V_w^\top)^{-1/2} V_w`$, and $`S_p = B_g^{1/2} M_{p,g} B_g^{1/2} = Q_p \Lambda_p Q_p^\top`$ with $`V_{t,p} = \tilde{V}_w Q_p`$, the diagonal cluster residual-covariance block satisfies the exact algebraic cancellation identity:

   ```math
   G_{pp} = \sum_{i : \lambda_{p,i} < 1 - 10^{-6}} \lambda_{p,i} \, \mathbf{v}_{t,p,i} \mathbf{v}_{t,p,i}^\top, \qquad E_V = \sum_{p=1}^P G_{pp},
   ```

   completely avoiding $`(1 - \lambda_{p,i})^{-1}`$ blowup in $`E_V`$ and the diagonal HTZ terms. For $`P \le 256`$, the exact denominator

   ```math
   S_{\text{HTZ}} = \sum_{p=1}^P \left[(\mathrm{tr} G_{pp})^2 + \|G_{pp}\|_F^2\right] + 2 \sum_{1 \le p < p' \le P} \left[(\mathrm{tr} C_{pp'})^2 + \mathrm{tr}(C_{pp'}^2)\right], \qquad C_{pp'} = D_p^\top D_{p'},
   ```

   eliminates $`O((1 - h)^{-2})`$ catastrophic cancellation near unit cluster leverage (achieving `7.11e-15` accuracy at $`1 - h = 1.1 \times 10^{-6}`$).

### 2.2 Spec 07.1: Multi-df ($`q \ge 2`$) Contrast-Orthogonal Matern Spectral $`F`$-Test

Let block $`m \in \mathcal{S}_d`$ (a tissue section, or a registered 3D donor volume) contain $`N_m`$ spots with orthonormal nuisance basis $`Q_{0,m} \in \mathbb{R}^{N_m \times r_{0,m}}`$ ($`P_{0,m} = Q_{0,m} Q_{0,m}^\top`$, including the intercept $`\mathbf{1}_{N_m}`$), and contrast basis $`T_m \in \mathbb{R}^{N_m \times q}`$ (built from donor-aligned B-spline knots when `spline_df >= 2` or supplied via `basis_matrix`).

1. **Shift- and $`\mathrm{GL}(q)`$-Invariant Rank Gate & Equilibrated Thin QR:** Center $`T_m^{(c)} = T_m - \mathbf{1}\bar{\mathbf{t}}_m^\top`$ and project $`\widetilde{T}_m = (I_{N_m} - P_{0,m}) T_m^{(c)}`$. Column-equilibrated SVD of $`T_m^{(c)}`$ yields an orthonormal basis $`U_{\text{raw},m}`$ invariant to arbitrary column rescaling and $`\mathrm{GL}(q)`$ transforms; block $`m`$ is active iff $`\lambda_{\min}(U_{\text{raw},m}^\top (I_{N_m} - P_{0,m}) U_{\text{raw},m}) > 10^{-14}`$ and $`N_m - r_{0,m} \ge \max(24, 2(2q + 5) + q + 5)`$. Column-equilibrated thin QR yields $`\widetilde{T}_m = U_{T,m} R_{T,m}`$ with $`U_{T,m}^\top U_{T,m} = I_q`$ and $`G_{T,m} = R_{T,m}^\top R_{T,m}`$.
2. **Dual Two-Stage SVD Band Projection & Folded Complement Rayleigh Covariance:** Extract the top $`R_m`$ positive eigenpairs of $`\tilde{K}_m = (I_{N_m} - P_{0,m}) K_m (I_{N_m} - P_{0,m}) \approx U_m \Lambda_m U_m^\top`$ (preserving degenerate eigenspaces and using $`O(D)`$-invariant radial-shell farthest-point landmarks on the $`N_m > 1,500`$ Nystrom branch), with complement dimension $`d_{m,\perp} = N_m - r_{0,m} - R_m \ge q + 5`$. Partition $`\{1, \dots, R_m\}`$ into contiguous degenerate-preserving bands $`\mathcal{F}_{m,b}`$ of width $`d_{m,b} \ge \max(\text{band\_width}, 2q + 5)`$ (folding all $`R_m`$ modes into the complement if $`R_m < 2q + 5`$ so $`E_{m,b}`$ is never truncated). Within each band $`b`$, form:

   ```math
   \widetilde{A}_{m,b} = \Lambda_{m,\mathcal{F}_{m,b}}^{1/2} A_{m,\mathcal{F}_{m,b}}, \qquad V_{\text{sig},m,b} = \Lambda_{m,\mathcal{F}_{m,b}}^{-1/2} A_{m,\mathcal{F}_{m,b}}, \qquad \widetilde{C}_{m,b,g} = \Lambda_{m,\mathcal{F}_{m,b}}^{-1/2} C_{m,\mathcal{F}_{m,b},g},
   ```

   where $`A_m = U_m^\top U_{T,m}`$ and $`C_{m,g} = U_m^\top \tilde{\mathbf{r}}_{m,g}^{(0)}`$. Two-stage SVD produces an orthonormal basis $`E_{m,b} = [E_{1,m,b}, E_{2,m,b}] \in \mathbb{R}^{d_{m,b} \times q_{m,b}}`$ ($`q_{m,b} \le 2q`$, residual $`f_{m,b} = d_{m,b} - q_{m,b} \ge 5`$) spanning $`\mathrm{col}(\widetilde{A}_{m,b}) + \mathrm{col}(V_{\text{sig},m,b})`$, guaranteeing **both** exact $`H_0`$ numerator-denominator independence and **exact `0.0` $`H_1`$ variance leakage**:

   ```math
   \hat{s}_{m,b,g}^2 = \frac{\|\widetilde{C}_{m,b,g}\|_2^2 - \|E_{m,b}^\top \widetilde{C}_{m,b,g}\|_2^2}{f_{m,b}}, \qquad M_{m,b} = \widetilde{A}_{m,b}^\top \widetilde{A}_{m,b}.
   ```

   To account for omitted Matern covariance on $`U_{T,\perp,m} = (I_{N_m} - U_m U_m^\top) U_{T,m}`$, fold the PSD complement Rayleigh matrix $`K_{T,\perp,m} = U_{T,\perp,m}^\top K_m U_{T,\perp,m}`$ into the retained band covariance weights proportionally to $`f_{m,b} / F_{\text{ret}}`$ ($`F_{\text{ret}} = \sum_b f_{m,b}`$):

   ```math
   M_{m,b}^{\text{eff}} = M_{m,b} + \frac{f_{m,b}}{F_{\text{ret}}} K_{T,\perp,m},
   ```

   while the high-frequency complement stratum uses $`M_{m,\perp} = I_q - A_m^\top A_m`$ and $`\hat{s}_{m,\perp,g}^2 = (\|\tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\|_2^2 - \|\mathbf{p}_{m,\perp,g}\|_2^2) / (d_{m,\perp} - q_{m,\perp})`$.
3. **Multi-Section $`\mathrm{GL}(q)`$-Invariant Donor Pooling & Inverse-Trace Welch-Satterthwaite $`F`$-Test:** Stack $`\{R_{T,m}\}_{m \in \mathcal{S}_{d,+}}`$ via column-equilibrated QR to obtain a whitening map $`W_d`$ satisfying $`W_d^\top G_{T,d} W_d = I_q`$ ($`G_{T,d} = \sum_{m \in \mathcal{S}_{d,+}} G_{T,m}`$). The pooled donor trajectory and stratum covariance weights are:

   ```math
   \hat{\boldsymbol{\theta}}_{dg} = G_{T,d}^{-1} \sum_{m \in \mathcal{S}_{d,+}} R_{T,m}^\top \hat{\boldsymbol{\gamma}}_{m,g}, \qquad \Omega_{d,m,\ell} = G_{T,d}^{-1} R_{T,m}^\top M_{m,\ell}^{\text{eff}} R_{T,m} G_{T,d}^{-1}, \qquad \Sigma_{\text{sp},dg} = \sum_{m \in \mathcal{S}_{d,+}} \sum_{\ell} \hat{s}_{m,\ell,g}^2 \Omega_{d,m,\ell}.
   ```

   Working in whitened coordinates $`\widetilde{S}_{dg} = W_d^\top \Sigma_{\text{sp},dg} W_d`$ (checking the $`\mathrm{GL}(q)`$-invariant SPD gate $`\lambda_{\min}(\widetilde{S}_{dg}) > 10^{-12} \max(\lambda_{\max}(\widetilde{S}_{dg}), 10^{-30})`$) with $`\widetilde{H}_{d,m,\ell,g} = \hat{s}_{m,\ell,g}^2 \widetilde{S}_{dg}^{-1/2} (W_d^\top R_{T,m}^\top M_{m,\ell}^{\text{eff}} R_{T,m} W_d) \widetilde{S}_{dg}^{-1/2}`$:

   ```math
   F_{\text{sp},dg} = \frac{1}{q} \hat{\boldsymbol{\theta}}_{dg}^\top \Sigma_{\text{sp},dg}^{-1} \hat{\boldsymbol{\theta}}_{dg}, \qquad \nu_{\text{sp},dg} = \frac{q}{\sum_{m \in \mathcal{S}_{d,+}} \sum_{\ell} \mathrm{tr}(\widetilde{H}_{d,m,\ell,g}^2) / f_{m,\ell}}, \qquad p_{dg} = S_{F(q, \nu_{\text{sp},dg})}(F_{\text{sp},dg}).
   ```

   At $`q = 1`$, $`F_{\text{sp},dg} = t_{dg}^2`$, $`\nu_{\text{sp},dg}`$ equals Receipt 05's scalar Welch-Satterthwaite df identically, and $`p_{dg} \equiv p_{dg}^{\text{two}}`$ to `< 1e-12`.
4. **Unsigned Partial Conjunction & Outcome-Blind $`\mathrm{GL}(q)`$-Invariant `DonorEvidence`:** Per-donor $`p_{dg}`$ combine across $`r`$-of-$`P`$ independent biological donors via unsigned Benjamini-Heller partial conjunction (`bonferroni`, `simes`, `fisher`; reporting `q_pc_bh`, `q_pc_by`). For Layer 2 replay (`generate_spatial_gene_receipt`), the outcome-blind covariant functional $`\mathbf{c}_{\text{lin},d} = (\sum_m \widetilde{T}_m^\top \tilde{\mathbf{t}}_{\text{ref},m}) / (\sum_m \|\tilde{\mathbf{t}}_{\text{ref},m}\|_2^2)`$ produces strictly $`\mathrm{GL}(q)`$-invariant scalar donor projections $`\hat{\beta}_{\text{lin},dg} = \mathbf{c}_{\text{lin},d}^\top \hat{\boldsymbol{\theta}}_{dg}`$ and precisions $`w_{dg} = (\mathbf{c}_{\text{lin},d}^\top \Sigma_{\text{sp},dg} \mathbf{c}_{\text{lin},d})^{-1}`$.

### 2.3 Spec 07.6: Donor-Replicated Spatial Ligand-Receptor Paracrine Niche Co-Gradient

For each active spatial block $`m`$ with spot pitch $`h_{\text{pitch},m}`$ and Matern scale $`\ell_m = 4 h_{\text{pitch},m}`$:

1. **Self-Excluded Edge-Homoskedastic Paracrine Ring $`W_m`$ (`build_paracrine_ring_operator`):** Construct the sparse row-normalized Gaussian neighbor ring on $`r_{\min} < \|\mathbf{s}_i - \mathbf{s}_j\|_2 \le R_{\max,m}`$ (default $`R_{\max,m} = 2.5 h_{\text{pitch},m}`$, $`\sigma_{\text{LR},m} = 1.25 h_{\text{pitch},m}`$, strict $`W_{m,ii} = 0`$), excluding isolated spots (degree `0`) while passing the exact block pitch $`h_{\text{pitch},m}`$ downstream so $`W_m`$ and $`K_m`$ always share identical $`\ell_m`$. Rescale every connected row $`i`$ by $`(\mathbf{w}_i^\top K_{m,\mathcal{N}(i),\mathcal{N}(i)} \mathbf{w}_i)^{-1/2}`$ so $`(W_m K_m W_m^\top)_{ii} \equiv 1`$ at tissue edges and interior alike.
2. **Lag-Expanded Pre-Product Projectors & $`D_{\text{prod},m}^{-1/2}`$-Scaled Leak Annihilation:** Include standardized $`\ln s_i`$ (and $`(\ln s_i)^2`$ for $`N_m \ge 40`$) inside $`Q_{0,m}`$. Form orthonormal bases:

   ```math
   Q_{1,L,m} = \mathrm{orth}([Q_{0,m}, W_m Q_{0,m}, \mathbf{u}_{t,m}, W_m \mathbf{u}_{t,m}]), \qquad Q_{1,R,m} = \mathrm{orth}([Q_{0,m}, \mathbf{u}_{t,m}]),
   ```

   with $`A_{L,m} = I - Q_{1,L,m} Q_{1,L,m}^\top`$ and $`A_{R,m} = I - Q_{1,R,m} Q_{1,R,m}^\top`$, yielding $`\check{\mathbf{L}}_{\text{lag},m,L} = A_{L,m} W_m \mathbf{z}_{m,L}^{(0)}`$ and $`\check{\mathbf{z}}_{m,R} = A_{R,m} \mathbf{z}_{m,R}^{(0)}`$. Any raw ligand or receptor marginal shift $`Q_{0,m}\boldsymbol{\alpha} + \beta \mathbf{t}_m`$ produces **exact `0.0` change** in $`(\check{\mathbf{L}}_{\text{lag},m,L}, \check{\mathbf{z}}_{m,R})`$. Compute exact $`\mathbf{d}_{\text{leak,tech},m} = \mathrm{diag}(A_{L,m} W_m A_{R,m})`$, $`\mathbf{d}_{\text{leak,sp},m} = \mathrm{diag}(A_{L,m} W_m K_m A_{R,m})`$ (using exact $`O(\text{nnz}(W_m))`$ $`\mathrm{diag}(W_m K_m)`$ on the Nystrom branch), and $`d_{\text{prod},m,i} = (A_{L,m} W_m K_m W_m^\top A_{L,m})_{ii} (A_{R,m} K_m A_{R,m})_{ii}`$, then form:

   ```math
   Q_{0,m}^{\text{post}} = \mathrm{orth}\!\left(\left[Q_{0,m}, \; D_{\text{prod},m}^{-1/2} \mathbf{d}_{\text{leak,tech},m}, \; D_{\text{prod},m}^{-1/2} \mathbf{d}_{\text{leak,sp},m}\right]\right), \qquad \tilde{\boldsymbol{\xi}}_{m,p} = \left(I_{N_m} - P_{0,m}^{\text{post}}\right) D_{\text{prod},m}^{-1/2} \left(\check{\mathbf{L}}_{\text{lag},m,L} \odot \check{\mathbf{z}}_{m,R}\right).
   ```

3. **Pair-Independent Projected Schur-Hadamard Product Kernel $`K_{\text{prod},m}^{\text{corr}}`$ & IPR-Kurtosis DF:** By the Schur Product Theorem (1911),

   ```math
   K_{\text{prod},m}^{\text{corr}} = D_{\text{prod},m}^{-1/2} \left[\left(A_{L,m} W_m K_m W_m^\top A_{L,m}\right) \circ \left(A_{R,m} K_m A_{R,m}\right)\right] D_{\text{prod},m}^{-1/2} \succeq 0
   ```

   depends solely on tissue geometry and is eigendecomposed **once per block $`m`$** (exact `eigh` for $`N_m \le 1,500`$; matrix-free $`O(N_m L_{\text{lm}}^2)`$ Nystrom with radial-shell landmarks for $`N_m > 1,500`$). Retained band effective degrees of freedom apply the IPR-kurtosis adjustment $`f_{m,b}^{\text{eff}} = \max(2.0, f_{m,b} / (1 + 3 \, \overline{\deg}_m \mathrm{IPR}_{m,b}))`$, and the complement stratum applies $`\rho_{m,\perp} = \max(1.0, \lambda_{\text{prod},m,R_m} / \underline{\lambda}_{\text{prod},m,\perp})`$. Homophilic pairs ($`L = R`$) are blocked by default (`allow_homophilic=False`); when enabled, they use the Isserlis-corrected kernel $`K_{\text{prod},m}^{\text{proj}} + C_m \circ C_m^\top`$ with matching section weights and post-projection niche sides.
4. **Directional Partial Conjunction, Joint Marginal Co-Activation Guard, & Per-Pair Layer 2 Receipt:** Per-donor pooled co-gradient statistics $`(t_{d,p}, \nu_{\text{sp},d,p}, p_{d,p}^+, p_{d,p}^-)`$ combine across $`r`$-of-$`P`$ independent donors via directional Benjamini-Heller partial conjunction (`partial_conjunction_donors`). Significant directional calls require joint positive marginal niche enrichment ($`\bar{z}_{L,\text{niche}} \ge 0`$ and $`\bar{z}_{R,\text{niche}} \ge 0`$ in $`\ge r`$ direction-supporting donors) to be labeled `"paracrine_co_activated"`, separating true paracrine co-activation from `"mutual_co_depleted"` and `"mixed_marginal_enrichment"`. `generate_spatial_lr_receipt` exports exact per-pair contributing spot counts (`donor_n_obs[:, p]`) and `co_gradient` effect units, verified by `verify_receipt_replay`.

---

## 3. Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **Omitted-Mode Complement Isotropy (Spec 07.1):** Although folding $`K_{T,\perp,m}`$ into retained bands accounts for omitted Matern variance on the contrast subspace, the complement residual energy $`\hat{s}_{m,\perp,g}^2`$ is unwhitened and treated as isotropic with geometric residual DF $`d_{m,\perp} - q_{m,\perp}`$. If omitted eigenmodes carry strongly unequal eigenvalues, the complement chi-square approximation can degrade; keep `matern_max_rank` large enough (`128` default) so retained bands capture the smooth spatial spectrum.
2. **High Spline Dimension $`q`$ on Small Sections & Unsigned Omnibus Calls:** Sections with $`N_m - r_{0,m} < \max(24, 2(2q + 5) + q + 5)`$ are skipped with `UserWarning`; keep $`q \in \{2, 3, 4\}`$. Because $`q \ge 2`$ $`F`$-tests are unsigned, rejecting $`H_0^{r/P}`$ proves $`\ge r`$ donors have a non-flat spatial profile, not that all $`r`$ donors peak in the same layer; inspect `donor_theta` curves or pair with 1-df directional `run_spatial_gradient_cr2`.
3. **Spec 07.6 Complement Envelope & Tied-Band IPR Sensitivity:** The complement factor $`\rho_{m,\perp} = \max(1.0, \lambda_{R_m} / \bar{\lambda}_\perp)`$ is a heuristic upper envelope rather than a worst-case guarantee if the contrast aligns entirely with the leading omitted mode while remaining omitted eigenvalues vanish. Similarly, modewise $`\mathrm{IPR}_{m,b} = \frac{1}{d_{m,b}} \sum_{k \in \mathcal{F}_{m,b}} \sum_i U_{ik}^4`$ can vary slightly across arbitrary basis rotations inside an exactly degenerate eigenspace.
4. **Coarse-Resolution Spot Assays vs Localized Paracrine Niches (Spec 07.6):** On `55 um` (`100 um` center-to-center) Visium spots of healthy laminar cortex, removing single-gene marginal gradients ($`A_{L,m}, A_{R,m}`$) and same-spot autocrine coupling ($`W_{ii} = 0`$) leaves weak residual paracrine co-gradients across `P = 3` donors (see Section 6.2). Spec 07.6 is built to isolate **true localized cell-cell signaling hot-spots** (tumor-immune boundaries, lesion interfaces, or single-cell-resolution Xenium/MERFISH niches) rather than macroscopic regional co-expression.
5. **Homophilic/Cistronic Pairs, Endocrine Range, & Sub-Cellular Bleed-Through:** Keep `allow_homophilic=False` unless testing verified homophilic adhesion molecules; screen `high_cistronic_corr_flag` ($`|\hat{\rho}_{\text{sp}}| > 0.5`$) for co-transcribed complex subunits. Signaling beyond $`R_{\max,m}`$ is absorbed into marginal trends, and sub-cellular segmented assays with mRNA spillover should supply `min_ring_dist > r_spillover`.
6. **Nystrom Landmark Tie-Breaking on Perfectly Symmetric Regular Grids ($`N_m > 1{,}500`$):** Exact `eigh` ($`N_m \le 1{,}500`$) is rotation-invariant to `1.11e-15`, whereas on perfectly symmetric regular grids under Nystrom ($`N_m > 1{,}500`$), floating-point roundoff can break exact equidistant corner ties in `_select_radial_shell_landmarks` (`~1e-4` relative leading-eigenvalue perturbation).

---

## 4. Independent Zero-SciPy Verification (`audits/verify_receipt_07_spatial_lr.py`)

`audits/verify_receipt_07_spatial_lr.py` blocks SciPy (`sys.modules["scipy"] = None`) and verifies both Spec 07.1 and Spec 07.6 against independent pure-NumPy textbook implementations:

```text
$ python audits/verify_receipt_07_spatial_lr.py
[PASS] 1. Spec 07.1 multi-df Matern spectral parity (< 1e-12), 0.0 H1 leakage, & q=1 Receipt 05 identity
[PASS] 2. Multi-section GL(q) invariance (F_err=4.77e-11, ev_err=1.21e-14) & Layer 2 replay verified
[PASS] 3. Spec 07.6 paracrine ring, Schur product kernel (< 1e-12), Nystrom parity, & 0.0 gradient leakage
[PASS] 4. End-to-end 3-donor spatial L-R niche (p_pc_dir=6.20e-03) & Layer 2 replay verified
```

All `17` unit and regression tests in `tests/test_v4_spatial.py` + `tests/test_v3_spatial.py` pass with `0` warnings (`7.35 s` single-threaded), including native vs Python multi-contrast CSR parity (`F_err <= 2.5e-14`, `p_err <= 4.9e-15`), `7.11e-15` HTZ accuracy at $`1 - h = 1.1 \times 10^{-6}`$, singleton/invalid-CSR safety, `diag(1, 1e-8)` $`\mathrm{GL}(q)`$ invariance (`7.55e-15`), `1e10 + x` $`q=1`$ parity (`5.55e-16`), short-band `0.0` $`H_1`$ leakage, and per-pair Layer 2 L-R receipt replay. `objdump -d native/libquickmaffs_sparse.so` confirms `zmm` registers appear strictly inside runtime-dispatched AVX-512DQ/FMA functions.

---

## 5. Finite-Sample Null Calibration Proof

### 5.1 Spec 07.1 Synthetic Matern ($`\nu = 3/2`$) GRF Nulls (`q = 3`, `P = 3` Donors, `G = 1,000` Null Genes, `400` Spots/Donor)

| True Matern Length Scale $`\ell_{\text{true}}`$ | Single-Donor FPR@0.05 | `r=2/3` Bonf FPR@0.05 | `r=2/3` Bonf BH FPs | `r=2/3` Simes BH FPs | `r=2/3` Fisher BH FPs | `r=3/3` Max-P BH FPs |
|---|---:|---:|---:|---:|---:|---:|
| `0h` (white noise) | `0.0347` | `0.002` | **`0`** | **`0`** | **`0`** | **`0`** |
| `2h` (short-range) | `0.0373` | `0.001` | **`0`** | **`0`** | **`0`** | **`0`** |
| `4h` (matched Matern) | `0.0543` | `0.002` | **`0`** | **`0`** | **`0`** | **`0`** |
| `8h` (long-range) | `0.1003` | `0.011` | **`0`** | **`0`** | **`0`** | **`0`** |

### 5.2 Spec 07.6 Synthetic Independent Correlated Matern GRF L-R Nulls (`l = 4h`, `P = 3`, `200` Pairs, Half with Strong `+-1.6` Marginal Gradients)

| Null Configuration | Pairs | Runtime | Single-Donor FPR@0.05 | `r=2/3` Bonf FPR@0.05 | `r=2/3` Bonf BH FPs | `r=2/3` Simes BH FPs | `r=2/3` Fisher BH FPs | `r=3/3` Max-P BH FPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent Matern `l=4h` + `+-1.6` marginal WM gradients | `200` | `0.54 s` | `0.0267` | `0.000` | **`0`** | **`0`** | **`0`** | **`0`** |

### 5.3 Real-Tissue Complete Nulls on Maynard 2021 DLPFC (`P = 3` Brains, `4` Sections)

| Real-Tissue Null Benchmark | Spots / Features | Method | `r=2/3` Bonf BH FP | `r=2/3` Bonf BY FP | `r=2/3` Simes BH FP | `r=2/3` Fisher BH FP | `r=3/3` BH FP |
|---|---:|---|---:|---:|---:|---:|---:|
| **Permuted Depth Null (`seed=308`)** | `14,552` / `7,715` genes | Spec 07.1 `spline_df=3` Matern | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |
| **Unpermuted Pure WM Half-Plane** | `1,297` / `7,221` genes | Spec 07.1 `spline_df=3` Matern | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |
| **Unpermuted Pure Layer 3 Half-Plane** | `5,730` / `8,041` genes | Spec 07.1 `spline_df=3` Matern | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |
| **Permuted Depth Null (`seed=308`)** | `14,552` / `7,715` genes | Native CSR `boundary(df=3)` | **`0`** (Tile16 HTZ) | - | - | - | - |
| **Unpermuted Pure WM Half-Plane** | `1,297` / `7,221` genes | Native CSR `boundary(df=3)` | **`0`** (Tile16 HTZ) | - | - | - | - |
| **Unpermuted Pure Layer 3 Half-Plane** | `5,730` / `8,041` genes | Native CSR `boundary(df=3)` | `3` (Tile16 lateral drift) | - | - | - | - |
| **Unpermuted Pure WM Half-Plane** | `1,297` / `95` CNS L-R | Spec 07.6 `run_spatial_lr_niche_cr2` | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |
| **Unpermuted Pure Layer 3 Half-Plane** | `5,730` / `107` CNS L-R | Spec 07.6 `run_spatial_lr_niche_cr2` | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |
| **Permuted Depth Null (`seed=308`)** | `14,552` / `115` CNS L-R | Spec 07.6 `run_spatial_lr_niche_cr2` | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** |

Note the honest contrast on unpermuted pure Layer 3: tile-clustered `CSR boundary(df=3)` picks up `3` minor intra-Layer-3 lateral cortical drift calls, whereas donor-replicated Spec 07.1 Matern spectral calibration holds exact **`0`** FPs across all three real-tissue nulls.

---

## 6. Empirical Benchmarks on Real Maynard 2021 Human DLPFC (`4` Sections, `P = 3` Brains)

### 6.1 Non-Monotonic Cortical Laminar Recovery: `Layer 1..6` (`14,552` Spots, `7,715` Genes)

| Method | Replicability Scope | BH `q <= 0.05` | BY `q <= 0.05` | `seed=308` Null FP | Wall-Clock Runtime | Speedup vs `v2.0` (`~35,084 s`) |
|---|---|---:|---:|---:|---:|---:|
| `v2.0` Dense `boundary(df=3)` | Tile16 HTZ | - | - | - | `~35,084 s` (extrap.) | `1.0x` |
| `v3.0` Python-Loop CSR `boundary(df=3)` | Tile16 HTZ | `1,628` | - | - | `112.12 s` | `312.9x` |
| **`v4.0` Native C++17 CSR `boundary(df=3)`** | Tile16 HTZ | **`1,628`** (exact parity) | - | **`0`** | **`13.39 s`** (`0.58 s` CR2) | **`2,620x`** (`8.4x` vs v3) |
| **`v4.0` Spec 07.1 Matern `spline_df=3` (`r=2/3` Bonf)** | `>= 2/3` brains (dep-safe) | **`768`** | **`238`** | **`0`** | **`13.39 s`** | **`2,620x`** |
| **`v4.0` Spec 07.1 Matern `spline_df=3` (`r=2/3` Simes)** | `>= 2/3` indep. brains | **`790`** | - | **`0`** | **`13.39 s`** | **`2,620x`** |
| **`v4.0` Spec 07.1 Matern `spline_df=3` (`r=2/3` Fisher)** | `>= 2/3` indep. brains | **`1,125`** | **`583`** | **`0`** | **`13.39 s`** | **`2,620x`** |
| **`v4.0` Spec 07.1 Matern `spline_df=3` (`r=3/3` Max-P)** | All `3/3` brains | **`161`** | - | **`0`** | **`13.39 s`** | **`2,620x`** |

*(Timing note: `13.39 s` for `v4.0` Native CSR `boundary(df=3)` was recorded under concurrent multi-worker CPU load `~6.3` on a 12-thread Xeon W-2133; `quickmaffs_csr_multicontrast_cr2_f64` itself takes `0.58 s`, down `162x` from `94 s` in `v3.0`.)*

**Canonical Cortical Laminar Markers (`6 / 6` Recovered by Spec 07.1 `spline_df=3` with True Donor Replication):**

| Marker | Laminar Biology | `donor_F` (`Br5292`, `Br5595`, `Br8100`) | `donor_df` | `r=2/3` Bonf `q_bh` | `r=2/3` Bonf `q_by` | `r=2/3` Fisher `q_bh` | `r=3/3` Max-P `q_bh` | Fitted `range_log2` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`RORB`** | **Layer 4 (non-monotonic peak)** | `[14.60, 21.85, 16.78]` | `[14.84, 11.78, 8.08]` | **`6.12e-3`** | `0.0583` | **`6.11e-5`** | **`0.0434`** | `1.747` |
| **`AQP4`** | Layer 1 astrocyte (`Br5595` lacks L1/L2) | `[375.37, 1.63, 87.56]` | `[16.25, 9.09, 15.94]` | **`1.57e-6`** | **`1.49e-5`** | **`4.41e-7`** | `0.938` | `2.574` |
| **`GFAP`** | Layer 1 astrocyte (`Br5595` lacks L1/L2) | `[272.17, 1.71, 31.88]` | `[15.33, 8.73, 9.40]` | **`2.73e-3`** | **`0.0260`** | **`1.65e-3`** | `0.926` | `3.509` |
| **`MBP`** | Deep cortex / WM border | `[145.68, 76.71, 29.18]` | `[12.76, 9.64, 10.20]` | **`2.05e-4`** | **`1.96e-3`** | **`9.80e-8`** | **`6.37e-3`** | `2.417` |
| **`PCP4`** | Layer 5 pyramidal | `[73.87, 143.14, 41.07]` | `[14.22, 9.97, 8.64]` | **`2.19e-5`** | **`2.08e-4`** | **`5.30e-9`** | **`6.37e-3`** | `2.673` |
| **`SNAP25`** | Pan-neuronal cortical gradient | `[96.73, 27.95, 21.32]` | `[14.71, 9.14, 7.44]` | **`4.32e-3`** | **`0.0411`** | **`3.03e-5`** | **`0.0341`** | `0.653` |

Layer 2 receipt audit on non-monotonic Layer 4 **`RORB`** (`generate_spatial_gene_receipt` + `verify_receipt_replay`): isolated replay = **`True`**, confirming donor replication across all `3 / 3` brains (`q_r3_bh = 0.0434`). Notice also the biological fidelity of partial conjunction on `AQP4` and `GFAP`: donor `Br5595` (section `151669`) physically lacks Layers 1 and 2 (`donor_F = 1.63, 1.71`), so `r = 3/3` rightly does not fire while `r = 2/3` cleanly recovers both across `Br5292` and `Br8100`.

### 6.2 Spec 07.6 Spatial Ligand-Receptor Niche Co-Gradient on DLPFC Curated CNS Pairs

| DLPFC Contrast | Spots | Curated CNS L-R Pairs (Testable) | Runtime | BH `q <= 0.05` (Bonf / Simes / Fisher) | Top Nominal Pair (`dir`, `co_gradient`, Layer 2 Replay) |
|---|---:|---:|---:|---:|---|
| `WM vs Layer 3` | `7,027` | `110` (`110`) | `14.20 s` | `0` / `0` / `0` | `PSAP->GPR37` (`+1`, `+0.027`, replay **`True`**) |
| `Layer 1..6` depth | `14,552` | `115` (`115`) | `11.55 s` | `0` / `0` / `0` | `CNTN2->NRCAM` (`-1`, `-0.003`, replay **`True`**) |
| Intact `WM vs Rest` | `15,849` | `115` (`115`) | `41.55 s` | `0` / `0` / `0` | `RELN->LRP8` (`-1`, `-0.074`, `donor_t=[-0.27, -2.76, -3.07]`) |
| Physical `WM vs Layer 6` | `3,391` | `112` (`112`) | `30.52 s` | `0` / `0` / `0` | `SLIT2->ROBO1` (`+1`, `+0.013`, `donor_t=[+2.37, +0.52, +1.43]`) |

**Honest Interpretation:** On healthy human DLPFC Visium (`55 um` spots, `100 um` spacing), once Spec 07.6 removes single-gene macroscopic layer/WM gradients (`A_{L,m}`, `A_{R,m}`), same-spot autocrine overlap (`W_{ii} = 0`, `Q_{0,m}^{post}`), and Matern spatial autocorrelation (`K_{prod,m}^{corr}`), residual neighbor-ring co-gradients do not reach BH significance across `P = 3` brains (while positive synthetic localized paracrine micro-domain niches recover cleanly at `p_pc_dir = 6.20e-3` with `0` FPs across all synthetic and real nulls). This confirms that Spec 07.6 refuses to mistake regional co-enrichment of bulk marker genes for localized paracrine cell-cell signaling.

### 6.3 External Sub-Cellular Multi-Donor Stress Test: NanoString CosMx SMI FFPE Human NSCLC (`He et al. 2022`, `P = 5` Patients, `428,478` Single Cells)

To stress-test QuickMAFFS `v4.0` at single-cell imaging resolution on a completely unseen cohort without RNA double-dipping, we evaluated all `5` independent lung cancer patients (`Lung5_Rep1`, `Lung6`, `Lung9_Rep1`, `Lung12`, `Lung13`; `442,899` raw cells -> `428,478` QC cells at `total_counts >= 20`, `960` real genes + `20` embedded wet-lab `NegPrb` negative-control probes) with optical immunofluorescence `Mean.PanCK` (per-patient Otsu threshold, strictly orthogonal to RNA) defining `Tumor_PanCK+` vs `Stroma_PanCK-` across `120` mixed interface FOVs (`399,281` cells, `P = 5`, strictly zero SciPy):

| CosMx SMI NSCLC Test (`P = 5` Patients, `120` FOVs) | Scale & Runtime | Real Signal / Curated Pairs | Embedded `NegPrb` Controls (`20`) | Pure-Tumor Unpermuted Half-Plane Null (`257,782` Cells) | Live Layer 2 PY + Base-R Replay |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Spec 07.1 Multi-df Matern (`spline_df=3`)** | `399,281` cells x `980` genes; **`64.19 s`** (`rank=48`, `L=128`) | **`719 / 960`** BH (`622` BY) at `r=4/5`; **`471 / 960`** at `r=5/5` (`KRT7`, `KRT19`, `EPCAM`, `COL1A1`, `COL1A2`, `FN1`, `ACTA2`, `CD68`, `CD163`, `CD3E`, `CD8A`, `HLA-DRA`, `CD274`, `SPP1`, `MMP9`, `VEGFA`, `MIF` all `q_r5 <= 1.97e-3`) | **`0 / 20`** at `r=5/5`; `2 / 20` at `r=4/5` (`min p = 1.19e-3`; see compositional note below) | **`0` BH / `0` BY** (`FPR@0.05 = 0.0122`, `min p = 5.46e-3`, `41.17 s`) | **`COL1A1`**: `stat=-1.89123892114`, `b=1/16`, `p_exact=0.0625` (**PY+R exact**) |
| **Spec 07.6 Spatial L-R Niche (`rank=128`, `L=256`, default)** | `399,281` cells x `96` pairs (`76` curated immuno-oncology + `20` `NegPrb`); **`108.53 s`** | Top `5/5`-patient concordant paracrine pairs: `COL1A1->ITGB1` (`dir=-1` stroma, `t_d=[-1.11,-2.55,-5.70,-2.41,-3.02]`, `p_r4=0.0322`, `p_exact=0.0625`), `COL3A1->ITGB1` (`5/5` neg, `p_r4=0.1105`), `HLA-DRB1->CD4` (`5/5` neg, `p_r4=0.3207`); top `4/5`-patient concordant pair: `COL1A1->CD44` (`dir=+1` tumor boundary, `t_d=[-0.70,+4.76,+2.92,+2.14,+2.41]`, `p_r4=0.0652`); `0 / 76` clear 96-pair BH (`q_r4=1.00`) | **`0 / 20`** at `r=3/5`, `r=4/5`, Fisher & `r=5/5` | **`0` BH / `0` BY** (`FPR@0.05 = 0.0000`, `min p = 0.387`, `67.36 s`) | **`COL1A1->ITGB1`**: `stat=-1.73783402222`, `b=1/16`, `p_exact=0.0625` (**PY+R exact**) |

**Two Concrete Wet-Lab Findings from CosMx SMI NSCLC:**
1. **Physical Origin of the `2 / 20` `NegPrb` Calls at `r = 4/5` (`0 / 20` at `r = 5/5`):** Across all `5` NSCLC patients, `PanCK+` tumor cells carry `1.51x` to `2.88x` higher total mRNA transcripts/cell (`312-412` vs `117-255` UMIs/cell) than `PanCK-` stroma cells, whereas optical/nonspecific `NegPrb` raw hybridization scales only `~1.30x` (`1.25x-1.49x`) with cell area. After total-count library normalization, cohort-wide `NegPrb` probes exhibit a genuine physical `0.73x-0.87x` (median `0.79x`; per-patient range `0.73x-1.02x`) lower normalized concentration in `PanCK+` tumor than in `PanCK-` stroma, explaining why `2/20` clear `r=4/5` while `0/20` clear `r=5/5`. Under matched cell size inside pure `PanCK+` tumor (unpermuted half-plane null across `257,782` cells), both Multi-df Matern and Spatial L-R Niche hold exact **`0`** BH and **`0`** BY false positives.
2. **Sub-Cellular `rho_perp` Conservatism on Spec 07.6 Spatial L-R Niche:** Even at default `matern_max_rank = 128, nystrom_landmarks = 256` on `3,000-4,000`-cell CosMx FOVs, the Loewner complement envelope yields median `rho_perp = 7.04` (IQR `6.28-7.72`, driving pure-tumor null `FPR@0.05 = 0.0000`, `min p = 0.387`), so canonical `5/5`-patient (`COL1A1->ITGB1`, `COL3A1->ITGB1`, `HLA-DRB1->CD4`) and `4/5`-patient (`COL1A1->CD44`) paracrine pairs achieve nominal partial-conjunction concordance (`COL1A1->ITGB1` `p_r4 = 0.0322`) after marginal gradient removal (`A_L, A_R`) without surviving `96`-pair BH adjustment. Sharpening sub-cellular complement estimation (`rho_perp` band tapering / higher-rank fast Lanczos) is a clear priority for `v5.0`.
