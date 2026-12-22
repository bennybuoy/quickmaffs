# Method Receipt 05: Donor-Replicated 2D/3D Spatial Niche Gradients, Autocorrelation-Preserving Matern Spectral Nulls, and Directional Benjamini-Heller Partial Conjunction

**Component:** `quickmaffs/plugins/spatial.py`  
**Verification Script:** `audits/verify_receipt_05_spatial.py`  
**Test Suite:** `tests/test_v3_spatial.py`  
**Constraint Standard:** Zero SciPy (`C++17` sparse CSR via `libquickmaffs_sparse.so` + pure `NumPy`/`math`), deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Spatial transcriptomics cohorts (Visium, Xenium, Slide-seq, MERFISH) typically profile `1,500` to `50,000` spots or cells per tissue section across a small number of biological donors (`P = 3` to `10`), frequently including multiple serial sections from the same donor. For example, the Maynard et al. (2021) human dorsolateral prefrontal cortex (DLPFC) benchmark comprises `4` Visium sections across `P = 3` unique brains (`Br5292` contributing serial sections `151507` and `151508`; `Br5595` contributing `151669`; `Br8100` contributing `151673`).

Wave 0 empirical forensics (`audits/v3_wave0_forensics_receipt.md`, Autopsy 4) identified three concrete failure modes in existing spatial tools and in QuickMAFFS `v2.0`:

1. **Autocorrelation-Blind Single-Slide False Positives:** Single-slide SVG methods (`SPARK-X`, `nnSVG`) ignore biological donor replication and calibrate spatial covariance against uniform spot permutations that destroy intrinsic tissue diffusion autocorrelation. On Maynard 2021 DLPFC, `SPARK-X` calls `[162, 8, 121, 177]` significant genes across the four sections on **unpermuted pure White Matter** (where no cortical layer boundary exists), while within-WM Moran's $`I`$ for `MBP` remains `0.256` to `0.468` at nearest-neighbor ring `k = 1..6` (`~150 px`) and decays to near zero by `640` to `1,100 px`. Meanwhile, `nnSVG` requires `781.9 s` across 4 sections for `1,845` filtered genes.
2. **Small-$`P`$ Random-Effects Mean-Test Power Collapse:** In QuickMAFFS `v2.0`, strict donor-level `matrix_eb_cr2` (`P = 3` brains, median $`\text{df}_{\text{post}} = 3.19`$) and section-level `matrix_eb_cr2` (`P = 4` sections, median $`\text{df}_{\text{post}} = 3.70`$) achieved exact `0` false positives on within-WM nulls, but called **`0` genes at BH FDR `0.05`** on `WM vs Layer 3` (`7,660` genes, `7,027` spots): even canonical myelin markers (`MBP`, `MOBP`, `MOG`, `PLP1`, with $`\log_2\text{FC} = 3.70`$ to $`3.89`$) stalled at $`q = 0.3220`$ due to the $`t_{3.19}`$ multiplicity ceiling. Likewise, on the Wave 0 held-out `Layer 1..6` continuous cortical depth gradient (`14,552` spots, `7,715` genes), `v2.0` Donor Matrix-EB CR2 called **`0` genes**.
3. **Dense-Conversion Runtime Wall in Multi-Contrast Spline Modes:** In QuickMAFFS `v2.0`, `run_spatial_cr2(mode="boundary", spline_df=3)` converted sparse counts to dense `float64` and called dense `run_multicontrast_cr2`, taking **`909.5 s` for `200` genes** on DLPFC `Layer 1..6` (`14,552` spots), extrapolating to **`~35,084 s` (`~9.7 hours`)** for all `7,715` genes.

QuickMAFFS `v3.0` solves all three bottlenecks simultaneously via:
- **Sparse-CSR First `run_spatial_cr2`:** Eliminating full dense `(G, N)` materialization in `mode="svg"`, `mode="boundary"`, `mode="domain"`, and new `mode="gradient"` / `mode="basis"` / `mode="svg_replicated"` modes via native C++17 CSR fitting (`fit_singlecell_cr2(mode="cell_csr")` / `fit_huber_nb_csr_native`) and L3-cache-chunked BLAS `DGEMM` HTZ CR2 (`312x` to `1,004x` faster than `v2.0`).
- **Rotation-Invariant 2D/3D Niche-Boundary Gradients + Matern ($`\nu = 3/2`$) Spectral Null (`run_spatial_gradient_cr2`):** Testing directional niche-boundary and continuous laminar gradients calibrated against section-nested (or registered 3D donor-block) contrast-orthogonal Matern spectral variance, with zero-mean homoskedastic NB Pearson working residuals eliminating library-size Jensen bias.
- **Directional Benjamini-Heller Partial Conjunction (`partial_conjunction_donors` & `run_spatial_donor_conjunction`):** Testing whether a spatial gradient replicates concordantly across `r`-of-`P` independent biological donors (default `r = max(2, ceil(2P/3))`), with Carbon's exact $`2r \le P`$ bidirectional tie guard, BH & BY multiplicity control, and unified `DonorEvidence` / Layer 2 `FeatureMathReceipt` replay.

---

## 2. Exact Mathematical Specification

### 2.1 Nested Hierarchy & Orientation-Invariant 2D/3D Signed-Distance Basis

Let spots $`i \in \{1, \dots, N\}`$ carry physical coordinates $`\mathbf{s}_i \in \mathbb{R}^D`$ ($`D \in \{2, 3\}`$), strictly nested inside tissue section $`m(i) \in \{1, \dots, S\}`$ and biological donor $`d(m(i)) \in \{1, \dots, P\}`$ ($`\mathcal{S}_d = \{m : d(m) = d\}`$). Serial sections from the same donor map to a single donor index $`d`$ and never inflate biological replication $`P`$. When `registered_3d=True` with $`D = 3`$, all spots belonging to donor $`d`$ are pooled into one joint 3D spatial block $`m \equiv d`$ so cross-section $`(x, y, z)`$ covariance is captured directly inside the 3D Matern kernel while intra-donor section intercepts remain absorbed in $`Q_{0,d}`$.

For a binary niche contrast with nonempty target niche $`\mathcal{N}_1 \cap \mathcal{I}_m \ne \emptyset`$ and reference microenvironment $`\mathcal{N}_0 \cap \mathcal{I}_m \ne \emptyset`$ inside block $`m`$, define the median nearest-neighbor Euclidean spot pitch:

```math
h_{\text{pitch},m} = \mathrm{median}_{i \in \mathcal{I}_m} \left(\min_{j \in \mathcal{I}_m, \, \|\mathbf{s}_i - \mathbf{s}_j\|_2 > 0} \|\mathbf{s}_i - \mathbf{s}_j\|_2\right),
```

the exact Euclidean signed boundary distance $`\tilde{\delta}_i`$, and the bounded interface gradient $`t_{\text{lin},i}`$ with characteristic decay scale $`L_0 > 0`$ (default $`L_0 = 3 h_{\text{pitch},m}`$):

```math
\tilde{\delta}_i = \begin{cases} +\min_{j \in \mathcal{N}_0 \cap \mathcal{I}_m} \|\mathbf{s}_i - \mathbf{s}_j\|_2 & i \in \mathcal{N}_1 \cap \mathcal{I}_m, \\ -\min_{j \in \mathcal{N}_1 \cap \mathcal{I}_m} \|\mathbf{s}_i - \mathbf{s}_j\|_2 & i \in \mathcal{N}_0 \cap \mathcal{I}_m, \end{cases} \qquad t_{\text{lin},i} = \tanh\!\left(\frac{\tilde{\delta}_i}{L_0}\right) \in (-1, +1).
```

Because Euclidean distances depend only on $`\|\mathbf{s}_i - \mathbf{s}_j\|_2`$, both $`\tilde{\delta}_i`$ and $`t_{\text{lin},i}`$ are strictly invariant under arbitrary orthogonal transformations $`R \in O(D)`$ (2D/3D rotations and reflections) and translations $`\mathbf{s}_i \mapsto R\mathbf{s}_i + \mathbf{a}`$. For continuous coordinates (such as cortical depth `1..6`), `gradient_values` enters directly as $`t_m`$ (optionally standardized or `tanh`-mapped).

### 2.2 Zero-Mean Homoskedastic NB Pearson Working Residuals & Within-Donor Section Pooling

Let $`s_i > 0`$ denote strictly label-blind spot capture size factors normalized to $`\frac{1}{N_m} \sum_{i \in \mathcal{I}_m} s_i = 1`$ within block $`m`$. Concave transformations such as $`\log_2(Y_{ig} / s_i + 1)`$ suffer Jensen's inequality bias whenever spot library size $`s_i`$ correlates with tissue compartment (e.g., gray matter vs white matter UMI depth differences). Instead, under the label-blind null NB model $`\mathbb{E}_{H_0}[Y_{ig} \mid s_i] = \mu_{ig}^{(0)} = s_i \hat{\lambda}_{m,g}`$ with $`\hat{\lambda}_{m,g} = \sum_{i \in \mathcal{I}_m} Y_{ig} / \sum_{i \in \mathcal{I}_m} s_i`$ and label-blind method-of-moments dispersion $`\hat{\phi}_{m,g} = \mathrm{clip}\!\left(\frac{\frac{1}{N_m}\sum_{i \in \mathcal{I}_m} [(Y_{ig} - \mu_{ig}^{(0)})^2 - \mu_{ig}^{(0)}]}{\max(\frac{1}{N_m}\sum_{i \in \mathcal{I}_m} (\mu_{ig}^{(0)})^2, 10^{-12})}, \, 0, \, 100\right)`$, define the standardized NB Pearson residual and physical $`\log_2`$-scale residual:

```math
z_{ig}^{(0)} = \frac{Y_{ig} - \mu_{ig}^{(0)}}{\sqrt{\mu_{ig}^{(0)}\!\left(1 + \hat{\phi}_{m,g} \mu_{ig}^{(0)}\right)}}, \qquad c_{m,g} = \frac{1}{\ln 2 \cdot \sqrt{\frac{1}{N_m} \sum_{i \in \mathcal{I}_m} \frac{\mu_{ig}^{(0)}}{1 + \hat{\phi}_{m,g} \mu_{ig}^{(0)}}}}, \qquad r_{ig}^{\text{raw}} = c_{m,g} z_{ig}^{(0)}.
```

Under $`H_0`$, $`z_{ig}^{(0)}`$ satisfies **exact zero conditional mean** $`\mathbb{E}_{H_0}[z_{ig}^{(0)} \mid s_i] = 0`$ and asymptotically **unit variance** $`\mathrm{Var}_{H_0}(z_{ig}^{(0)} \mid s_i) = 1 - s_i / \sum_{j \in \mathcal{I}_m} s_j \approx 1`$ across all library sizes $`s_i > 0`$ (the plug-in intercept leverage $`s_i / \sum_j s_j`$ is negligible for $`N_m \ge 24`$), while the positive block-gene scalar $`c_{m,g}`$ maps slopes onto exact 1-step Fisher-scoring $`\log_2\text{FC}`$ per unit $`t_m`$ without altering per-spot homoskedasticity.

Let $`Q_{0,m} \in \mathbb{R}^{N_m \times r_{0,m}}`$ ($`Q_{0,m}^\top Q_{0,m} = I`$) be the orthonormal nuisance basis spanning the intercept, optional intra-donor section indicators (when `registered_3d=True`), and spot covariates $`Z_m`$, with projector $`P_{0,m} = Q_{0,m} Q_{0,m}^\top`$. Orthogonalize both contrast and residuals:

```math
\tilde{\mathbf{t}}_m = (I_{N_m} - P_{0,m}) \mathbf{t}_m, \qquad \mathbf{u}_{t,m} = \frac{\tilde{\mathbf{t}}_m}{\|\tilde{\mathbf{t}}_m\|_2}, \qquad \tilde{\mathbf{r}}_{m,g}^{(0)} = (I_{N_m} - P_{0,m}) \mathbf{r}_{m,g}^{\text{raw}}.
```

Block $`m`$'s physical slope and donor $`d`$'s precision-weighted pooled slope across active blocks $`\mathcal{S}_{d,+}`$ (with $`w_m = \|\tilde{\mathbf{t}}_m\|_2^2 / \sum_{m' \in \mathcal{S}_{d,+}} \|\tilde{\mathbf{t}}_{m'}\|_2^2`$, $`\sum_{m \in \mathcal{S}_{d,+}} w_m = 1`$) are:

```math
\hat{\theta}_{m,g} = \frac{\mathbf{u}_{t,m}^\top \tilde{\mathbf{r}}_{m,g}^{(0)}}{\|\tilde{\mathbf{t}}_m\|_2}, \qquad \hat{\theta}_{dg} = \sum_{m \in \mathcal{S}_{d,+}} w_m \hat{\theta}_{m,g} = \sum_{m \in \mathcal{S}_{d,+}} \frac{w_m}{\|\tilde{\mathbf{t}}_m\|_2} \left(\mathbf{u}_{t,m}^\top \tilde{\mathbf{r}}_{m,g}^{(0)}\right).
```

### 2.3 Autocorrelation-Preserving Matern ($`\nu = 3/2`$) Contrast-Orthogonal Spectral Variance

For each active block $`m`$ ($`N_m - r_{0,m} \ge 24`$), form the Matern ($`\nu = 3/2`$) spatial covariance kernel with correlation length $`\ell_m = 4 h_{\text{pitch},m}`$ and nuisance-projected operator:

```math
K_m(\mathbf{s}_i, \mathbf{s}_j) = \left(1 + \frac{\sqrt{3}\,\|\mathbf{s}_i - \mathbf{s}_j\|_2}{\ell_m}\right) \exp\!\left(-\frac{\sqrt{3}\,\|\mathbf{s}_i - \mathbf{s}_j\|_2}{\ell_m}\right), \qquad \tilde{K}_m = (I_{N_m} - P_{0,m}) K_m (I_{N_m} - P_{0,m}).
```

Extract the top $`R_m \le \min(128, N_m - r_{0,m} - 6)`$ positive eigenpairs $`\tilde{K}_m \approx U_m \Lambda_m U_m^\top`$ ($`\lambda_{m,1} \ge \dots \ge \lambda_{m,R_m} > 0`$, $`U_m^\top U_m = I_{R_m}`$, $`Q_{0,m}^\top U_m = 0`$) via exact `np.linalg.eigh` for $`N_m \le 1,500`$ or deterministic lexsort-stratified Nystrom landmark projection + QR re-orthogonalization for $`N_m > 1,500`$.

**Degenerate-Eigenspace Symmetry Preservation:** On symmetric spot lattices (square or hexagonal Visium grids), $`\tilde{K}_m`$ contains exact degenerate eigenvalue multiplicities ($`\lambda_{m,k} = \lambda_{m,k+1}`$). Both the truncation rank $`R_m`$ and all contiguous frequency band boundaries $`\mathcal{F}_{m,1}, \dots, \mathcal{F}_{m,B_f}`$ (width $`d_{m,b} = |\mathcal{F}_{m,b}| \ge 8`$) never split a degenerate eigenspace ($`|\lambda_{m,k-1} - \lambda_{m,k}| \le 10^{-8} \lambda_{m,k-1}`$), guaranteeing strict orthogonal rotation/reflection invariance of the spectral variance even on perfectly symmetric grids.

Project $`\mathbf{u}_{t,m}`$ and $`\tilde{\mathbf{r}}_{m,g}^{(0)}`$ onto $`U_m`$ via BLAS `DGEMM`: $`\mathbf{a}_m = U_m^\top \mathbf{u}_{t,m}`$ and $`\mathbf{c}_{m,g} = U_m^\top \tilde{\mathbf{r}}_{m,g}^{(0)}`$. Within each band $`b \in \{1, \dots, B_f\}`$, define the band-whitened contrast and residual vectors (`spectral_weighting="matern"`, default; set $`\sqrt{\lambda_{m,k}} \equiv 1`$ for `spectral_weighting="uniform"`):

```math
\tilde{\mathbf{a}}_{m,b} = \Lambda_{m,\mathcal{F}_{m,b}}^{1/2} \mathbf{a}_{m,\mathcal{F}_{m,b}}, \qquad \tilde{\mathbf{c}}_{m,b,g} = \Lambda_{m,\mathcal{F}_{m,b}}^{-1/2} \mathbf{c}_{m,\mathcal{F}_{m,b},g}.
```

Note that the band contrast inner product $`\tilde{\mathbf{a}}_{m,b}^\top \tilde{\mathbf{c}}_{m,b,g} = \mathbf{a}_{m,\mathcal{F}_{m,b}}^\top \mathbf{c}_{m,\mathcal{F}_{m,b},g}`$ is identically preserved, while under a Matern Gaussian random field $`\mathrm{Cov}(\tilde{\mathbf{r}}_{m,g}^{(0)}) = \sigma_g^2 \tilde{K}_m`$, $`\tilde{\mathbf{c}}_{m,b,g} \sim \mathcal{N}(\mathbf{0}, \sigma_g^2 I_{d_{m,b}})`$ is strictly isotropic inside every band (preventing low-frequency mode-0 eigenvalue dominance from underestimating variance). Under `spectral_weighting="matern"`, the $`H_0`$ numerator direction in whitened coordinates is $`\tilde{\mathbf{a}}_{m,b} = \Lambda_{m,\mathcal{F}_{m,b}}^{1/2} \mathbf{a}_{m,\mathcal{F}_{m,b}}`$, whereas pure $`H_1`$ gradient signal $`\tilde{\mathbf{r}}_{m,g} \propto \mathbf{u}_{t,m}`$ maps to $`\mathbf{v}_{m,b}^{\text{sig}} = \Lambda_{m,\mathcal{F}_{m,b}}^{-1/2} \mathbf{a}_{m,\mathcal{F}_{m,b}}`$. Projecting out an orthonormal basis $`E_{m,b} \in \mathbb{R}^{d_{m,b} \times q_{m,b}}`$ ($`q_{m,b} \in \{1, 2\}`$) spanning $`\mathrm{span}(\tilde{\mathbf{a}}_{m,b}, \mathbf{v}_{m,b}^{\text{sig}})`$ guarantees **both** exact $`H_0`$ numerator-denominator independence and **exact `0.0` $`H_1`$ signal contamination** (collapsing to $`q_{m,b} = 1`$ whenever eigenvalues within band $`b`$ are flat or `spectral_weighting="uniform"`):

```math
\hat{s}_{m,b,g}^2 = \frac{\|\tilde{\mathbf{c}}_{m,b,g}\|_2^2 - \|E_{m,b}^\top \tilde{\mathbf{c}}_{m,b,g}\|_2^2}{d_{m,b} - q_{m,b}}, \qquad \hat{s}_{m,\perp,g}^2 = \frac{\|\tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\|_2^2 - \left(\mathbf{e}_{m,\perp}^\top \tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\right)^2}{d_{m,\perp} - \mathbb{I}(a_{m,\perp} > 0)},
```

where $`d_{m,\perp} = N_m - r_{0,m} - R_m \ge 6`$, $`a_{m,\perp}^2 = \max(0, 1 - \|\mathbf{a}_m\|_2^2)`$, and $`\|\tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\|_2^2 = \max(0, \|\tilde{\mathbf{r}}_{m,g}^{(0)}\|_2^2 - \|\mathbf{c}_{m,g}\|_2^2)`$.

Pooling across bands and unaligned independent blocks $`m \in \mathcal{S}_{d,+}`$ yields the Welch-Satterthwaite donor variance, effective degrees of freedom, and one-sided / two-sided Student-$`t`$ $`p`$-values:

```math
V_{\text{sp},dg} = \sum_{m \in \mathcal{S}_{d,+}} \frac{w_m^2}{\|\tilde{\mathbf{t}}_m\|_2^2} \left( \sum_{b=1}^{B_f} \|\tilde{\mathbf{a}}_{m,b}\|_2^2 \, \hat{s}_{m,b,g}^2 + a_{m,\perp}^2 \, \hat{s}_{m,\perp,g}^2 \right),
```

```math
\nu_{\text{sp},dg} = \frac{V_{\text{sp},dg}^2}{\sum_{m \in \mathcal{S}_{d,+}} \dfrac{w_m^4}{\|\tilde{\mathbf{t}}_m\|_2^4} \left( \sum_{b=1}^{B_f} \dfrac{\|\tilde{\mathbf{a}}_{m,b}\|_2^4 \, \hat{s}_{m,b,g}^4}{d_{m,b} - q_{m,b}} + \dfrac{a_{m,\perp}^4 \, \hat{s}_{m,\perp,g}^4}{d_{m,\perp} - \mathbb{I}(a_{m,\perp} > 0)} \right)}, \qquad t_{dg} = \frac{\hat{\theta}_{dg}}{\sqrt{V_{\text{sp},dg}}},
```

```math
p_{dg}^+ = T_{\nu_{\text{sp},dg}}(-t_{dg}), \qquad p_{dg}^- = T_{\nu_{\text{sp},dg}}(+t_{dg}), \qquad p_{dg}^{\text{two}} = 2 \min(p_{dg}^+, p_{dg}^-).
```

### 2.4 Benjamini-Heller Partial Conjunction & Bidirectional $`2r \le P`$ Tie Guard

Let $`P_{\text{eff},g} \le P`$ be the number of active donors with finite $`p`$-values for gene $`g`$, and let $`r \in \{1, \dots, P\}`$ be the required donor replication threshold (default $`r = \max(2, \lceil 2P/3 \rceil)`$ for $`P \ge 2`$). Genes with $`P_{\text{eff},g} < r`$ are marked `testable = False` ($`p = \text{NaN}`$).

1. **Theorem 05.1 (Unsigned Partial Conjunction, Benjamini & Heller 2008):** Sorting finite donor $`p`$-values $`p_{(1),g} \le \dots \le p_{(P_{\text{eff}}),g}`$ with $`m = P_{\text{eff}} - r + 1`$:
   - `method="bonferroni"` (exact under **arbitrary** cross-donor dependence via Markov's inequality):

     ```math
     p_{r/P,g}^{\text{Bonf}} = \min\!\left(1.0, \; m \, p_{(r),g}\right).
     ```

   - `method="simes"` (valid under donor independence / PRDS):

     ```math
     p_{r/P,g}^{\text{Simes}} = \min\!\left(1.0, \; \min_{1 \le k \le m} \frac{m}{k} \, p_{(r + k - 1),g}\right).
     ```

   - `method="fisher"` (valid under independent donors):

     ```math
     p_{r/P,g}^{\text{Fisher}} = P\!\left(\chi^2_{2m} \ge -2 \sum_{j=r}^{P_{\text{eff}}} \ln p_{(j),g}\right).
     ```

2. **Theorem 05.2 (Directional Partial Conjunction & Exact $`2r \le P`$ Tie Guard):** Applying the combining rule separately to sorted one-sided $`p`$-values $`p_{(1),g}^+ \le \dots \le p_{(P_{\text{eff}}),g}^+`$ and $`p_{(1),g}^- \le \dots \le p_{(P_{\text{eff}}),g}^-`$ yields $`(p_{r/P,g}^+, p_{r/P,g}^-)`$ and:

   ```math
   p_{r/P,g}^{\text{dir}} = \min\!\left(1.0, \; 2 \min\!\left(p_{r/P,g}^+, \, p_{r/P,g}^-\right)\right),
   ```

   ```math
   \widehat{\mathrm{dir}}_{r/P,g} = \begin{cases} 0 & \text{if } p_{r/P,g}^+ = p_{r/P,g}^- \text{ or } \max(p_{r/P,g}^+, p_{r/P,g}^-) \le \alpha / 2, \\ +1 & \text{if } p_{r/P,g}^+ < p_{r/P,g}^- \text{ and } p_{r/P,g}^- > \alpha / 2, \\ -1 & \text{if } p_{r/P,g}^- < p_{r/P,g}^+ \text{ and } p_{r/P,g}^+ > \alpha / 2. \end{cases}
   ```

   Whenever $`r > P / 2`$ (strict majority), $`p_{(r),g}^+ < 1/2`$ and $`p_{(r),g}^- < 1/2`$ are mutually exclusive. When $`2r \le P`$ and both opposing directions pass $`\alpha / 2`$, QuickMAFFS sets `direction = 0` and `bidirectional_heterogeneous = True` rather than assigning an arbitrary sign.
3. **Genome-Wide Multiplicity & Layer 2 Ledger:** Both Benjamini-Hochberg (`q_pc_bh`) and Benjamini-Yekutieli (`q_pc_by`, guarding against order-statistic cross-gene non-PRDS dependence at $`r \ge 2`$; Bogomolov 2023) are reported. Each spatial call exports a unified `DonorEvidence` tensor with inverse-variance donor precisions $`w_{dg} = V_{\text{sp},dg}^{-1}`$ and additive orthogonalized scores $`s_{dg} = (w_{dg} / \sum_{d'} w_{d'g}) \hat{\theta}_{dg}`$ ($`\sum_d s_{dg} = \hat{\theta}_{\text{pooled},g}`$), supporting standalone Layer 2 `FeatureMathReceipt` replay (`generate_spatial_gene_receipt` + `verify_receipt_replay`, which independently audits the additive donor ledger and exact sign-flip/SPA-CR2 summary alongside the reported per-donor Matern-adjusted and partial-conjunction $`p`$-values).

### 2.5 Sparse-CSR Multi-Contrast HTZ CR2 (`run_spatial_cr2`)

Whenever input counts are sparse/AnnData or $`N \ge 1,024`$, `run_spatial_cr2` bypasses dense `(G, N)` allocation:
- For 1-df contrasts (`q_eff = 1`, e.g., binary `domain` or `boundary` with `spline_df=1`), it dispatches directly to `fit_singlecell_cr2(mode="cell_csr")` (`libquickmaffs_sparse.so`).
- For multi-contrast designs (`q_eff >= 2`, e.g., `boundary` with `spline_df=3`, `svg`, `basis`, or multi-domain `domain`), QuickMAFFS `v4.0` replaces the `v3.0` single-threaded Python chunk loop with a bare-metal OpenMP C++17 CSR pass (`quickmaffs_fit_huber_nb_glm_only_csr_f64` + `quickmaffs_csr_multicontrast_cr2_f64` in `libquickmaffs_sparse.so`, with exact `(X_row, cluster)` bucketing, runtime-dispatched AVX-512DQ/FMA kernels, and cancellation-free cluster-pair HTZ trace accumulation), achieving `< 1e-12` parity against dense `run_multicontrast_cr2` while accelerating DLPFC `Layer 1..6` `boundary(df=3)` from `112.12 s` (`v3.0`) and `~35,084 s` (`v2.0` dense) down to `~13.4 s` (`0.58 s` CR2 kernel). See Method Receipt 07 (`docs/math_receipts/07_spatial_multidf_and_lr_niche.md`) for full `v4.0` multi-df (`q >= 2`) Matern spectral quadratic forms and spatial ligand-receptor niche co-gradients.

---

## 3. Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **Biological Donor Independence vs Serial Sections:** Partial conjunction (`r`-of-`P` donors) tests cross-donor biological replication ONLY when `donor_ids` identifies distinct biological individuals. Passing serial tissue sections (`151507` and `151508` from `Br5292`) as distinct `donor_ids` violates biological donor independence. QuickMAFFS enforces strict `section_ids -> donor_ids` nesting (raising `ValueError` if any section spans multiple donors) and emits a `UserWarning` if multiple `section_ids` are passed without `donor_ids`.
2. **Minimum Residual Spot Count per Block (`N_m - rank(Q_{0,m}) >= 24`):** Contrast-orthogonal Matern spectral bands require at least `24` residual spots per active block (`>= 2` bands of width `>= 8` plus `>= 6` high-frequency complement modes). Smaller blocks emit a `UserWarning` and are skipped rather than fabricating unstable variance estimates.
3. **Long-Range Macroscopic Autocorrelation Beyond $`\ell_m = 4 h_{\text{pitch},m}`$ & High-Frequency Complement Isotropy:** The discarded $`d_{m,\perp}`$ tail modes are modeled as isotropic high-frequency noise (well satisfied when up to `128` leading Matern modes capture the dominant spatial spectrum). Under synthetic Matern fields with correlation length $`\ell_{\text{true}} \le 4 h_{\text{pitch}}`$, single-donor Type I error is controlled near nominal (`0.006` to `0.061` at $`\alpha = 0.05`$). Under extreme macroscopic drift ($`\ell_{\text{true}} = 8 h_{\text{pitch}}`$ spanning nearly the whole slide), single-donor nominal FPR rises (`0.130`), though `r=2/3` partial conjunction still maintains `0.010` FPR and `0` BH FPs; for tissue with ultra-long correlation ranges, increase `matern_length_scale_mult` or rely on strict `bonferroni` + `q_pc_by`.
4. **Linear Monotonicity vs Non-Monotonic Laminar Profiles:** The primary 1-df `run_spatial_gradient_cr2` test targets monotonic boundary/depth gradients (`MBP`, `PCP4`, `SNAP25`). Genes peaking sharply in an intermediate cortical layer (such as Layer 4 marker `RORB` across Layers `1..6`) have near-zero net linear slope and require nonlinear spline mode (`run_spatial_gradient_cr2(..., spline_df=3)` / `run_spatial_multidf_spectral_cr2` in Method Receipt 07 for donor-replicated Matern calibration, or `run_spatial_cr2(mode="boundary", spline_df=3)` for tile-clustered CSR HTZ CR2).
5. **Cross-Donor Dependence & Multiplicity Choice:** `method="bonferroni"` is valid under arbitrary cross-donor dependence; `method="simes"` and `method="fisher"` require independent donors and should not be used when donor residuals share technical batch artifacts. Use `q_pc_by` when strict FDR control under arbitrary cross-gene order-statistic dependence is required.

---

## 4. Independent ~60-Line Textbook Reference Script (`audits/verify_receipt_05_spatial.py`)

`audits/verify_receipt_05_spatial.py` enforces `sys.modules["scipy"] = None` and independently recomputes signed niche-boundary distance, Matern ($`\nu = 3/2`$) contrast-orthogonal spectral variance (both `"matern"` and `"uniform"` weighting), directional Benjamini-Heller partial conjunction (`bonferroni`, `simes`, `fisher`) with the $`2r \le P`$ bidirectional tie guard, and Layer 2 isolated receipt replay:

```text
$ python audits/verify_receipt_05_spatial.py
[PASS] 1-2. Signed distance & Matern spectral variance parity (< 1e-12; rot/refl err=1.11e-15)
[PASS] 3. Benjamini-Heller r-of-P partial conjunction (Bonf/Simes/Fisher) & 2r<=P tie guard
[PASS] 4. End-to-end 3-donor gradient (p_pc_dir=2.33e-04) & Layer 2 replay verified
```

All `16` unit and regression tests (`tests/test_v3_spatial.py` + spatial/plugin tests in `tests/test_wave3_domains.py`) pass with zero SciPy regressions, including exact `0.0` $`H_1`$ variance leakage on noiseless signals, `1e8` coordinate translation and gradient scaling invariance, NaN-row isolation, `eb_mode="matrix_eb"` sparse dispatch, `mode="svg_replicated"`, and cohort-level $`P`$ preservation.

---

## 5. Finite-Sample Null Calibration Proof

### 5.1 Synthetic Matern ($`\nu = 3/2`$) Autocorrelated Gaussian Random Field Nulls (`P = 3` Donors, `G = 1,000` Null Genes, `400` Spots/Donor)

| True Matern Length Scale $`\ell_{\text{true}}`$ | Single-Donor FPR@0.05 | `r=2/3` Bonf FPR@0.05 | `r=2/3` Bonf BH FPs | `r=2/3` Simes BH FPs | `r=3/3` Max-P BH FPs |
|---|---:|---:|---:|---:|---:|
| `0h` (white noise) | `0.006` | `0.000` | **`0`** | **`0`** | **`0`** |
| `2h` (short-range) | `0.016` | `0.000` | **`0`** | **`0`** | **`0`** |
| `4h` (matched Matern) | `0.061` | `0.001` | **`0`** | **`0`** | **`0`** |
| `8h` (long-range) | `0.130` | `0.010` | **`0`** | **`0`** | **`0`** |

Additionally, on a library-size-confounded strict NB null (`2.5x` UMI depth difference across compartments, `G = 200`, `P = 3` donors in `tests/test_v3_spatial.py`), `run_spatial_gradient_cr2` yields **`0` BH FPs** and near-zero median slope (`|median| < 0.05`), confirming elimination of Jensen's inequality library-size bias.

### 5.2 Real Tissue Complete Nulls on Maynard 2021 DLPFC (Training + Untouched Held-Out)

| Real-Tissue Null Benchmark | Spots / Genes | Method | `r=2/3` Bonf BH FP | `r=2/3` Simes BH FP | `r=2/3` Fisher BH FP | `r=3/3` BH FP |
|---|---:|---|---:|---:|---:|---:|
| **Within-WM Contiguous Half-Plane Split** (unpermuted native WM; `SPARK-X` leaks `[162, 8, 121, 177]`) | `1,297` / `7,221` | `v3` `run_spatial_gradient_cr2` | **`0`** | **`0`** | **`0`** | **`0`** |
| **Within-WM Random 50/50 Split** (frozen `v2` gauntlet seed `2026`) | `1,297` / `7,221` | `v3` `run_spatial_gradient_cr2` | **`0`** | **`0`** | **`0`** | **`0`** |
| **Within-WM Random 50/50 Split** (frozen `v2` gauntlet seed `2026`) | `1,297` / `7,221` | `v3` `donor_conjunction(tile_cr2)` | **`0`** | **`0`** | **`0`** | **`0`** |
| **Held-Out Within-Layer3 Random Null** (Wave 0 manifest seed `307`) | `5,730` / `8,041` | `v3` `run_spatial_gradient_cr2` | **`0`** | **`0`** | **`0`** | **`0`** |
| **Held-Out Within-Layer3 Random Null** (Wave 0 manifest seed `307`) | `5,730` / `8,041` | `v3` `donor_conjunction(tile_cr2)` | **`0`** | **`0`** | **`0`** | **`0`** |
| **Held-Out Permuted Depth Null** (Wave 0 manifest seed `308`) | `14,552` / `7,715` | `v3` `run_spatial_gradient_cr2` | **`0`** | **`0`** | **`0`** | **`0`** |
| **Held-Out Permuted Depth Null** (Wave 0 manifest seed `308`) | `14,552` / `7,715` | `v3` `run_spatial_cr2(boundary, df=1)` | **`0`** (1-df CSR) | - | - | - |
| **Held-Out Permuted Depth Null** (Wave 0 manifest seed `308`) | `14,552` / `7,715` | `v4` `run_spatial_cr2(boundary, df=3)` | **`0`** (3-df CSR HTZ) | - | - | - |
| **Within-WM Contiguous Half-Plane Split** (unpermuted native WM) | `1,297` / `7,221` | `v4` `run_spatial_cr2(boundary, df=3)` | **`0`** (3-df CSR HTZ) | - | - | - |
| **Within-Layer3 Contiguous Half-Plane Split** (unpermuted native L3) | `5,730` / `8,041` | `v4` `run_spatial_cr2(boundary, df=3)` | `3` (Tile16 lateral drift; `0` under Spec 07.1 Matern) | - | - | - |

---

## 6. Paired `v3` vs `v2` Empirical Delta (Training + Untouched Wave 0 Held-Out Panel)

### 6.1 Training Cohort: Maynard 2021 DLPFC `WM vs Layer 3` (`7,027` Spots, `7,660` Genes, `4` Sections, `P = 3` Biological Donors)

| Method | Replicability Scope | BH `q <= 0.05` | BY `q <= 0.05` | Within-WM Null FP | Runtime | Canonical Myelin/Glia Markers (`MBP`, `MOBP`, `MOG`, `PLP1`, `GFAP`) |
|---|---|---:|---:|---:|---:|---|
| `v2.0` Donor `matrix_eb_cr2` | `P = 3` donor mean | `0` | `0` | `0` | `~6 s` | `0 / 5` (all stalled at `q = 0.3220`) |
| `v2.0` Section `matrix_eb_cr2` | `4` sections | `0` | `0` | `0` | `~6 s` | `0 / 5` |
| **`v3.0` `run_spatial_gradient_cr2` (`r=2/3` Bonf)** | `>= 2/3` donors (dep-safe) | **`841`** | **`390`** | **`0`** (half-plane & rand) | `14.00 s` | **`5 / 5`** (`q_bh <= 4.06e-5`, `q_by <= 3.86e-4`, all `dir=+1`; `AQP4 +1 q_bh=0.0119`, `SNAP25 -1 q_bh=1.94e-4`) |
| **`v3.0` `run_spatial_gradient_cr2` (`r=2/3` Fisher)** | `>= 2/3` indep. donors | **`1,135`** | **`595`** | **`0`** | `14.00 s` | **`5 / 5`** (`q_bh <= 4.25e-7`, `q_by <= 4.05e-6`; `AQP4 +1 q_bh=7.55e-4`) |
| **`v3.0` `run_spatial_gradient_cr2` (`r=3/3` Max-P)** | All `3/3` donors | **`92`** | **`32`** | **`0`** | `14.00 s` | **`4 / 5`** (`MBP`, `MOBP`, `MOG`, `PLP1` at `q_bh <= 7.16e-3`, `MBP`/`MOG`/`PLP1` `q_by <= 0.0142`; `GFAP` `q_bh = 0.155`) |
| **`v3.0` `donor_conjunction(tile_cr2)` (`r=2/3` Simes)** | `>= 2/3` indep. donors | **`159`** | **`78`** | **`0`** | `9.10 s` | **`5 / 5`** (`q_bh <= 4.90e-3`, `q_by <= 0.0466`; exact match to Wave 0 `159`) |
| **`v3.0` `donor_conjunction(tile_cr2)` (`r=2/3` Fisher)** | `>= 2/3` indep. donors | **`299`** | **`129`** | **`0`** | `9.10 s` | **`5 / 5`** (`q_bh <= 2.88e-4`, `q_by <= 2.75e-3`; `AQP4 +1 q_bh=0.0241`) |

Layer 2 receipt audit on `MBP` from `run_spatial_gradient_cr2`: per-donor slopes `[+4.2665, +2.2683, +2.5385]` (`Br5292`, `Br5595`, `Br8100`), per-donor Matern-adjusted $`p = [1.48\times 10^{-9}, 3.56\times 10^{-8}, 3.51\times 10^{-6}]`$, directional `2/3` Bonferroni $`q_{\text{BH}} = 2.37\times 10^{-5}`$, isolated `verify_receipt_replay` = **`True`**.

### 6.2 Untouched Wave 0 Held-Out External Validation Panel (Evaluated ONCE at Freeze; Zero Tuning)

#### Held-Out Task 1: `dlpfc_layer23_vs_layer5_domain` (`9,178` Spots, `8,041` Genes, `4` Sections, `P = 3` Donors)

| Method | BH `q <= 0.05` | BY `q <= 0.05` | Within-Layer3 Null FP (`seed=307`) | Runtime | Key Cortical Layer Markers (`Layer 5` vs `Layer 2/3`) |
|---|---:|---:|---:|---:|---|
| `v2.0` Anchor: Donor `matrix_eb_cr2` | `105` | - | `0` | - | Frozen Wave 0 manifest anchor |
| `v2.0` Anchor: Section `matrix_eb_cr2` / Tile16 | `910` / `1,331` | - | `0` | - | `PCP4 +1.79 (q<1e-5)`, `RORB +0.87 (q=4.8e-3)`, `SNAP25 +0.34 (q=1e-5)`, `MBP +0.99 (q=2e-5)` |
| **`v3.0` `run_spatial_gradient_cr2` (`r=2/3` Bonf)** | **`250`** (`2.38x` vs v2 Donor) | **`70`** | **`0`** | `35.81 s` | `PCP4 +1 (q_bh=5.26e-4, q_by=5.03e-3)`, `SNAP25 +1 (q_bh=3.63e-3, q_by=0.0347)`, `MBP +1 (q_bh=5.26e-4)`; `AQP4`/`GFAP` `q=1.0` |
| **`v3.0` `run_spatial_gradient_cr2` (`r=2/3` Fisher)** | **`668`** | **`341`** | **`0`** | `35.81 s` | `PCP4 (q=4.17e-7)`, `RORB (q=1.83e-3)`, `SNAP25 (q=5.53e-6)`, `MBP (q=1.36e-7)`; `AQP4`/`GFAP` `q>=0.93` |
| **`v3.0` `run_spatial_gradient_cr2` (`r=3/3` Max-P)** | **`78`** | **`17`** | **`0`** | `35.81 s` | `PCP4 (q=0.0262)`, `SNAP25 (q=0.0382)`, `MBP (q=8.85e-3)` across all `3/3` donors |
| **`v3.0` `donor_conjunction(tile_cr2)` (`r=2/3` Simes / Fisher)** | **`148`** / **`494`** | **`26`** / **`247`** | **`0`** | `13.91 s` | `PCP4 (q=3.79e-5 / 6.75e-12)`, `SNAP25 (q=9.12e-3 / 5.34e-6)`, `MBP (q=9.01e-4 / 3.75e-7)`, `RORB (Fisher q=2.93e-3)` |

#### Held-Out Task 2: `dlpfc_layer1_to_6_continuous_depth_gradient` (`14,552` Spots, `7,715` Genes, `4` Sections, `P = 3` Donors)

| Method | BH `q <= 0.05` | BY `q <= 0.05` | Permuted Depth Null FP (`seed=308`) | Wall-Clock Runtime | Speedup vs `v2.0` `boundary` (`~35,084 s`) | Key Laminar Markers (`Layer 1..6`) |
|---|---:|---:|---:|---:|---:|---|
| `v2.0` Anchor: Donor `matrix_eb_cr2` | `0` | - | `0` | - | - | `0` donor-level discoveries |
| `v2.0` Anchor: `run_spatial_cr2(boundary, df=3)` | - | - | - | `~35,084 s` (`909.5 s` / 200g) | `1.0x` | Dense conversion bottleneck (`~9.7 h` extrapolated) |
| `v2.0` Anchor: Tile16 linear `cell_csr` | `1,296` | - | `0` | `~62 s` | `~567x` | `MBP (q=1.1e-4)`, `SNAP25 (q=1.9e-3)`, `PCP4 (q=0.044)`; nonlinear `RORB` `q=0.64`, `AQP4` `q=0.28`, `GFAP` `q=0.32` |
| **`v3.0` `run_spatial_gradient_cr2` (`r=2/3` Bonf / Fisher)** | **`192`** / **`575`** | **`31`** / **`240`** | **`0`** | **`34.94 s`** | **`1,004.0x`** | Donor-replicated monotonic depth: `MBP (q=0.0133 / 5.44e-5)`, `PCP4 (q=0.0340 / 6.08e-3)`, `SNAP25 (q=0.0431 / 2.06e-3)` |
| **`v3.0` `run_spatial_cr2(boundary, df=3)` (Python CSR HTZ)** | **`1,628`** | - | **`0`** (`v4` verified) | **`112.12 s`** | **`312.9x`** | **6/6 laminar markers recovered** incl. non-monotonic Layer 4 `RORB (q=1.37e-3)`, Layer 1 `AQP4 (q=2.41e-4)` & `GFAP (q=1.75e-4)`, `PCP4 (q=4.01e-4)`, `SNAP25 (q=9.23e-5)`, `MBP (q=4.75e-4)` |
| **`v4.0` `run_spatial_cr2(boundary, df=3)` (Native C++17 CSR HTZ)** | **`1,628`** | - | **`0`** (`13.10 s`) | **`13.39 s`** (`0.58 s` CR2) | **`2,620x`** | Exact parity to `v3.0` (`6/6` laminar markers; `8.4x` faster than `v3.0`, `0` FPs on `seed=308` & WM half-plane) |
| **`v4.0` `run_spatial_gradient_cr2(spline_df=3)` (Spec 07.1 Matern)** | **`768`** / **`1,125`** (Bonf / Fisher) | **`238`** / **`583`** | **`0`** | **`13.39 s`** | **`2,620x`** | Donor-replicated **6/6** incl. Layer 4 `RORB (q_bonf=6.12e-3, q_r3=0.0434)`, `AQP4`, `GFAP`, `MBP`, `PCP4`, `SNAP25`; `0` FPs on all 3 real nulls (see Receipt 07) |
| **`v3.0` `run_spatial_cr2(boundary, df=1)` (Sparse CSR 1-df)** | **`1,142`** | - | **`0`** | **`68.22 s`** | **`514.3x`** | Linear depth: `MBP (q=1.87e-4)`, `SNAP25 (q=4.73e-3)`, `PCP4 (q=0.0487)` |
