# Method Receipt 07: QuickMAFFS v4.0 Unified Formal Mathematical Specification (Specs 07.1 through 07.6)

**Scope:** Implementation-ready closed-form estimating equations, numerical-stability guards, invariance theorems, finite-sample null calibration proofs, and explicit failure modes ("When NOT to Trust This") for all six QuickMAFFS `v4.0.0` methodological advances across Spatial, Splicing, Proteomics, Survival, and Perturb-seq.  
**Companion Receipts:** `docs/math_receipts/01_donor_evidence_graycode_spa.md` through `docs/math_receipts/06_crossmodal_dml_cr2_discordance.md`.  
**Zero-SciPy Building Blocks:** `quickmaffs._special` (`f_sf`, `t_sf_two_sided`, `chi2_sf`, `norm_sf`, `norm_log_cdf`, `digamma`, `trigamma`), `quickmaffs.ihw` (`ihw_adjust`), `quickmaffs.exact_inference` (`DonorEvidence`, `exact_signflip_cr2`, `exact_perm_2arm_cr2`, `spa_signflip_cr2`, `gh_mnar_loglik_eval`), `quickmaffs.multicontrast` (`spline_basis`, `matrix_eb_cr2`, `_smyth_eb_parameters_pure`), and `quickmaffs.receipts` (`FeatureMathReceipt`, `generate_feature_receipt`, `verify_receipt_replay`).  
**Constraint Standard:** Strict zero SciPy (`sys.modules["scipy"] = None` guaranteed), portable `C++17` OpenMP + pure `NumPy`/`math`, deterministic IEEE-754 `float64`.

---

## Spec 07.1: Multi-df ($`q \ge 2`$) Contrast-Orthogonal Matern ($`\nu = 3/2`$) Spectral Quadratic Form and Donor Partial Conjunction (Spatial)

**Target Module:** `quickmaffs.plugins.spatial` (`compute_matern_spectral_variance_multi`, `q >= 2` basis mode in `run_spatial_gradient_cr2`)

### 07.1.1 Biological Problem and Motivation

In Receipt 05 (`run_spatial_gradient_cr2`), each donor's spatial gradient is tested along a 1-df scalar contrast $`\mathbf{t}_m \in \mathbb{R}^{N_m}`$ calibrated against contrast-orthogonal Matern ($`\nu = 3/2`$) spectral variance. That 1-df engine achieves exact `0` false positives across all within-White-Matter and permuted-depth DLPFC nulls while recovering monotonic boundary and cortical depth markers (`MBP`, `PCP4`, `SNAP25`), but has near-zero linear slope on non-monotonic laminar or interface profiles that peak in an intermediate zone (such as Layer 4 marker `RORB` across cortical Layers `1..6`, or narrow tumor-immune interface rings). Conversely, cell-level tile-clustered `run_spatial_cr2(mode="boundary", spline_df=3)` recovers non-monotonic trajectories (`1,628` BH genes on DLPFC `Layer 1..6`), but treats spatial tiles as clusters rather than calibrating each biological donor directly against a continuous 2D/3D Matern ($`\nu = 3/2`$) Gaussian Random Field (GRF) prior before cross-donor Benjamini-Heller partial conjunction.

Spec 07.1 generalizes Receipt 05 to an arbitrary $`q`$-column spatial contrast basis $`T_m \in \mathbb{R}^{N_m \times q}`$ ($`q \ge 1`$) such that:
1. Pure $`H_1`$ multi-df basis signal produces exact `0.0` contamination of every band variance estimator;
2. Under a Matern ($`\nu = 3/2`$) GRF null $`H_0`$, band residuals remain isotropic and statistically independent of the $`q`$-vector contrast numerator;
3. Multi-section donors pool with strict $`\mathrm{GL}(q)`$ basis invariance;
4. At $`q = 1`$, every vector, matrix, degree-of-freedom scalar, and $`p`$-value reduces identically (to machine precision, `< 1e-14`) to Receipt 05.

### 07.1.2 Exact Mathematical Specification

#### 1. Nested Donor-Section Hierarchy, Shared Basis Knots, and Nuisance Orthogonalization

Let spots $`i \in \{1, \dots, N\}`$ carry coordinates $`\mathbf{s}_i \in \mathbb{R}^D`$ ($`D \in \{2, 3\}`$), nested inside spatial block $`m(i) \in \{1, \dots, S\}`$ (individual 2D tissue sections, or one joint 3D donor block $`m \equiv d`$ when `registered_3d=True`) and biological donor $`d(m) \in \{1, \dots, P\}`$ ($`\mathcal{S}_d = \{m : d(m) = d\}`$).

Within block $`m`$ ($`N_m = |\mathcal{I}_m|`$), let $`Q_{0,m} \in \mathbb{R}^{N_m \times r_{0,m}}`$ ($`Q_{0,m}^\top Q_{0,m} = I_{r_{0,m}}`$, projector $`P_{0,m} = Q_{0,m} Q_{0,m}^\top`$) be the orthonormal nuisance basis spanning the intercept $`\mathbf{1}_{N_m}`$, optional intra-donor section indicators (in 3D mode), and spot covariates $`Z_m`$. Let $`\tilde{\mathbf{r}}_{m,g}^{(0)} = (I_{N_m} - P_{0,m}) \mathbf{r}_{m,g}^{\text{raw}} \in \mathbb{R}^{N_m}`$ be the nuisance-projected zero-mean homoskedastic NB Pearson physical $`\log_2`$-scale working residual vector from Receipt 05 Section 2.2 ($`r_{ig}^{\text{raw}} = c_{m,g} z_{ig}^{(0)}`$).

Let $`T_m \in \mathbb{R}^{N_m \times q}`$ ($`q \ge 1`$) be the $`q`$-column spatial contrast basis:
- **Spline Basis on 1D Niche / Depth Coordinate (`spline_df = q`):** Given block coordinate $`\mathbf{t}_m \in \mathbb{R}^{N_m}`$ (either signed Euclidean boundary gradient $`t_{\text{lin},i} = \tanh(\tilde{\delta}_i / L_0)`$ invariant under $`O(D)`$ rotations/reflections, or continuous `gradient_values`), at $`q = 1`$ set $`T_m = \mathbf{t}_m[:, \text{None}]`$ directly (preserving exact physical slope units without `1 / (t_max - t_min)` B-spline rescaling), and at $`q \ge 2`$ construct $`T_m`$ via Cox-de Boor recursion (`quickmaffs.multicontrast.spline_basis`, `include_intercept=False`, degree $`\min(3, q)`$). **Multi-section knot alignment rule:** Whenever donor $`d`$ has $`|\mathcal{S}_d| \ge 2`$ sections and $`q \ge 2`$, boundary and interior knots $`\boldsymbol{\xi}_d`$ MUST be computed once on the donor-pooled coordinate vector $`\{t_i : i \in \bigcup_{m \in \mathcal{S}_d} \mathcal{I}_m\}`$ and evaluated on each section $`m \in \mathcal{S}_d`$ (reducing identically to single-section `spline_basis(t_m, df=q)` when $`|\mathcal{S}_d| = 1`$), so column $`a \in \{1, \dots, q\}`$ represents the identical physical basis function $`B_a(t)`$ across serial sections of donor $`d`$.
- **General Spatial Basis Matrix:** User-supplied $`T \in \mathbb{R}^{N \times q}`$ sliced to $`T_m = T_{\mathcal{I}_m, :}`$.

Project $`T_m`$ orthogonal to nuisance $`Q_{0,m}`$ and compute thin QR factorization (with strictly $`\mathrm{GL}(q)`$-invariant Gram-whitened rank gate against raw $`G_{T,m}^{\text{raw}} = T_m^\top T_m`$):

```math
\widetilde{T}_m = (I_{N_m} - P_{0,m}) T_m \in \mathbb{R}^{N_m \times q}, \qquad \widetilde{T}_m = U_{T,m} R_{T,m},
```

where $`U_{T,m} \in \mathbb{R}^{N_m \times q}`$ satisfies $`U_{T,m}^\top U_{T,m} = I_q`$ and $`Q_{0,m}^\top U_{T,m} = \mathbf{0}`$, and $`R_{T,m} \in \mathbb{R}^{q \times q}`$ is upper triangular. Active block $`m`$ requires non-degenerate raw basis $`G_{T,m}^{\text{raw}} \succ 0`$ and $`\mathrm{GL}(q)`$-invariant generalized eigenvalue floor $`\lambda_{\min}((G_{T,m}^{\text{raw}})^{-1/2} \widetilde{T}_m^\top \widetilde{T}_m (G_{T,m}^{\text{raw}})^{-1/2}) > 10^{-14}`$ (equivalently $`\|\widetilde{T}_m \mathbf{v}\|_2 > 10^{-7} \|T_m \mathbf{v}\|_2`$ for all $`\mathbf{v} \in \mathbb{R}^q \setminus \{\mathbf{0}\}`$, strictly invariant under $`T_m \mapsto T_m M`$ for every $`M \in \mathrm{GL}(q)`$; at $`q = 1`$, require $`\|\tilde{\mathbf{t}}_m\|_2 > 10^{-8} \max(1, \|\mathbf{t}_m\|_2)`$ matching Receipt 05);
blocks failing this rank gate are marked inactive (`reason="contrast_collinear_with_nuisance"`). To preserve strictly $`> 4`$ residual degrees of freedom in every spectral band and in the high-frequency complement for arbitrary $`q \ge 1`$, define:

```math
bw_{\text{eff}}(q) = \begin{cases} \max(\text{band\_width}, \, 2) & q = 1, \\ \max(\text{band\_width}, \, 2q + 5) & q \ge 2, \end{cases} \qquad N_{\text{resid},\min}(q) = \max\!\left(24, \; 2 \, bw_{\text{eff}}(q) + q + 5\right),
```

requiring $`N_m - r_{0,m} \ge N_{\text{resid},\min}(q)`$ and spectral truncation rank $`R_m \le \min(R_{\max}, \, N_m - r_{0,m} - (q + 5))`$ so $`d_{m,\perp} = N_m - r_{0,m} - R_m \ge q + 5`$. Notice that at $`q = 1`$ with default `band_width = 8`, $`bw_{\text{eff}}(1) = 8`$, $`N_{\text{resid},\min}(1) = 24`$, and $`d_{m,\perp} \ge 6`$ match Receipt 05 identically.

#### 2. Dual $`H_0`$-Independent and Exact `0.0` $`H_1`$-Leakage-Free Spectral Band Projection

Let $`\tilde{K}_m = (I_{N_m} - P_{0,m}) K_m (I_{N_m} - P_{0,m}) \approx U_m \Lambda_m U_m^\top`$ ($`\Lambda_m = \mathrm{diag}(\lambda_{m,1}, \dots, \lambda_{m,R_m})`$, $`U_m^\top U_m = I_{R_m}`$, $`Q_{0,m}^\top U_m = \mathbf{0}`$) be the top-$`R_m`$ positive eigenpairs of the Matern ($`\nu = 3/2`$, $`\ell_m = 4 h_{\text{pitch},m}`$) operator from `build_matern32_spectral_basis`, partitioned into contiguous degenerate-eigenspace-preserving frequency bands $`\mathcal{F}_{m,1}, \dots, \mathcal{F}_{m,B_{f,m}}`$ of width $`d_{m,b} = |\mathcal{F}_{m,b}| \ge bw_{\text{eff}}(q)`$ (`_partition_frequency_bands`, never splitting $`|\lambda_{m,k-1} - \lambda_{m,k}| \le 10^{-8} \lambda_{m,k-1}`$).

Compute spectral projections once per block ($`A_m`$) and per gene chunk ($`C_m, \Gamma_m`$):

```math
A_m = U_m^\top U_{T,m} \in \mathbb{R}^{R_m \times q}, \qquad \mathbf{c}_{m,g} = U_m^\top \tilde{\mathbf{r}}_{m,g}^{(0)} \in \mathbb{R}^{R_m}, \qquad \hat{\boldsymbol{\gamma}}_{m,g} = U_{T,m}^\top \tilde{\mathbf{r}}_{m,g}^{(0)} \in \mathbb{R}^q.
```

For each band $`b \in \{1, \dots, B_{f,m}\}`$ with diagonal eigenvalue slice $`\Lambda_{m,b} = \Lambda_{m,\mathcal{F}_{m,b}} \succ 0`$ and $`A_{m,b} = A_{m,\mathcal{F}_{m,b},:} \in \mathbb{R}^{d_{m,b} \times q}`$ (under `spectral_weighting="matern"`, default; set $`\Lambda_{m,b} \equiv I_{d_{m,b}}`$ for `"uniform"`):

```math
\widetilde{A}_{m,b} = \Lambda_{m,b}^{1/2} A_{m,b} \in \mathbb{R}^{d_{m,b} \times q}, \qquad V_{m,b}^{\text{sig}} = \Lambda_{m,b}^{-1/2} A_{m,b} \in \mathbb{R}^{d_{m,b} \times q}, \qquad \tilde{\mathbf{c}}_{m,b,g} = \Lambda_{m,b}^{-1/2} \mathbf{c}_{m,\mathcal{F}_{m,b},g} \in \mathbb{R}^{d_{m,b}}.
```

Construct the dual orthonormal band basis $`E_{m,b} \in \mathbb{R}^{d_{m,b} \times q_{m,b}}`$ ($`0 \le q_{m,b} \le 2q`$) via two-stage SVD (strictly invariant to right-multiplication by any orthogonal matrix $`O_m \in O(q)`$):
1. Compute thin SVD $`\widetilde{A}_{m,b} = U_1 \mathrm{diag}(\mathbf{s}_1) V_1^\top`$; retain columns $`E_{m,b}^{(1)} = U_{1, :, \mathcal{K}_1}`$ where $`\mathcal{K}_1 = \{k : s_{1,k} > \max(10^{-12} s_{1,1}, 10^{-12})\}`$ ($`E_{m,b}^{(1)} \in \mathbb{R}^{d_{m,b} \times 0}`$ if $`\mathcal{K}_1 = \emptyset`$).
2. If `spectral_weighting == "matern"` (evaluated unconditionally even when $`\mathcal{K}_1 = \emptyset`$, covering tiny-$`\lambda_{m,b}`$ bands where $`\|\widetilde{A}_{m,b}\|_2 \le 10^{-12}`$ while $`\|V_{m,b}^{\text{sig}}\|_2 \gg 10^{-9}`$), project $`V_{m,b}^\perp = V_{m,b}^{\text{sig}} - E_{m,b}^{(1)} ((E_{m,b}^{(1)})^\top V_{m,b}^{\text{sig}})`$, compute thin SVD $`V_{m,b}^\perp = U_2 \mathrm{diag}(\mathbf{s}_2) V_2^\top`$, and retain columns $`E_{m,b}^{(2)} = U_{2, :, \mathcal{K}_2}`$ where $`\mathcal{K}_2 = \{k : s_{2,k} > 10^{-9} \max(\|V_{m,b}^{\text{sig}}\|_2, 10^{-15})\}`$ (matching Receipt 05's exact `vn2 > 1e-18 * max(vs2, 1e-30)` gate at $`q = 1`$). Set $`E_{m,b} = [E_{m,b}^{(1)}, E_{m,b}^{(2)}]`$ of rank $`q_{m,b} = |\mathcal{K}_1| + |\mathcal{K}_2| \le 2q`$ (ensuring $`f_{m,b} := d_{m,b} - q_{m,b} \ge 5`$ for $`q \ge 2`$).

Evaluate the band residual variance and $`q \times q`$ numerator Gram matrix:

```math
\hat{s}_{m,b,g}^2 = \max\!\left(0.0, \; \frac{\|\tilde{\mathbf{c}}_{m,b,g}\|_2^2 - \|E_{m,b}^\top \tilde{\mathbf{c}}_{m,b,g}\|_2^2}{f_{m,b}}\right), \qquad M_{m,b} = \widetilde{A}_{m,b}^\top \widetilde{A}_{m,b} = A_{m,b}^\top \Lambda_{m,b} A_{m,b} \in \mathbb{S}_+^{q \times q}.
```

For the $`d_{m,\perp}`$-dimensional high-frequency complement $`\perp \mathrm{col}([Q_{0,m}, U_m])`$, form the $`q \times q`$ complement Gram matrix $`M_{m,\perp} = \frac{1}{2}[(I_q - A_m^\top A_m) + (I_q - A_m^\top A_m)^\top] \succeq 0`$ and its eigendecomposition $`M_{m,\perp} = V_\perp \mathrm{diag}(\boldsymbol{\mu}_\perp) V_\perp^\top`$. Retain genuine complement directions $`\mathcal{K}_\perp = \{k : \mu_{\perp,k} > 10^{-12}\}`$ (filtering `float64` roundoff when $`\mathrm{col}(U_{T,m}) \subseteq \mathrm{col}(U_m)`$, with $`q_{m,\perp} = |\mathcal{K}_\perp| \le q`$ and $`f_{m,\perp} = d_{m,\perp} - q_{m,\perp} \ge 5`$). Using the matrix-free identity $`(U_{T,m} - U_m A_m)^\top \tilde{\mathbf{r}}_{m,\perp,g}^{(0)} = \hat{\boldsymbol{\gamma}}_{m,g} - A_m^\top \mathbf{c}_{m,g}`$ (zero $`N_m \times q`$ complement allocation):

```math
\left\|E_{m,\perp}^\top \tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\right\|_2^2 = \sum_{k \in \mathcal{K}_\perp} \frac{\left(\mathbf{v}_{\perp,k}^\top (\hat{\boldsymbol{\gamma}}_{m,g} - A_m^\top \mathbf{c}_{m,g})\right)^2}{\mu_{\perp,k}}, \qquad \hat{s}_{m,\perp,g}^2 = \max\!\left(0.0, \; \frac{\max(0.0, \|\tilde{\mathbf{r}}_{m,g}^{(0)}\|_2^2 - \|\mathbf{c}_{m,g}\|_2^2) - \|E_{m,\perp}^\top \tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\|_2^2}{f_{m,\perp}}\right).
```

To guard against adversarial high-frequency multi-df contrasts aligned with the leading omitted eigenmodes $`R_m + 1, \dots, R_m + q`$ (where rapid eigenvalue decay beyond mode $`R_m + q`$ can make $`\hat{s}_{m,\perp,g}^2 \ll \sigma_g^2 \lambda_{m,R_m+1}`$), compute the **exact $`q \times q`$ complement Matern Rayleigh matrix** $`K_{T,\perp,m} := U_{T,\perp,m}^\top K_m U_{T,\perp,m} \in \mathbb{S}_+^{q \times q}`$ ($`U_{T,\perp,m} = U_{T,m} - U_m A_m`$, evaluated once per block in $`O(N_m^2 q)`$ exact or $`O(N_m L_{\text{lm}} q)`$ via Nystrom factor $`F_m`$). Under Matern GRF $`H_0`$, the exact complement numerator covariance is $`\sigma_g^2 K_{T,\perp,m}`$, while the retained-band pooled estimator $`\hat{\sigma}_{\text{band},m,g}^2 = \sum_{b=1}^{B_{f,m}} (f_{m,b} / F_{\text{ret},m}) \hat{s}_{m,b,g}^2 \sim \sigma_g^2 \chi^2_{F_{\text{ret},m}} / F_{\text{ret},m}`$ ($`F_{\text{ret},m} = \sum_{b=1}^{B_{f,m}} f_{m,b}`$) is an exact scaled-$`\chi^2`$ unbiased estimator of $`\sigma_g^2`$ with `0.0` $`H_1`$ leakage! Folding $`\frac{f_{m,b}}{F_{\text{ret},m}} K_{T,\perp,m}`$ directly into each retained band's deterministic Gram matrix for $`q \ge 2`$ (`spectral_weighting == "matern"`):

```math
M_{m,b}^{\text{eff}} := M_{m,b} + \mathbb{I}\!\left(q \ge 2 \land \text{matern}\right) \frac{f_{m,b}}{F_{\text{ret},m}} \, K_{T,\perp,m} \in \mathbb{S}_+^{q \times q}, \qquad M_{m,\perp}^{\text{eff}} := M_{m,\perp},
```

keeps all $`B_{f,m} + 1`$ variance strata $`(m, \ell)`$ **mutually independent scalar-$`\chi^2`$ blocks** while upper-bounding both Matern GRF ($`\sigma_g^2 K_{T,\perp,m}`$) and unstructured white-noise ($`\tau_{\text{white},g}^2 M_{m,\perp}`$) complement covariance in exact Loewner order (with $`K_{T,\perp,m} \approx \mathbf{0}`$ on smooth splines and exact `1:1` Receipt 05 identity at $`q = 1`$).

**Proposition 07.1.1 (Dual $`H_0`$ Independence and Exact `0.0` $`H_1`$ Leakage):**
1. *Exact `0.0` $`H_1`$ Signal Leakage:* For any deterministic spline/basis signal $`\tilde{\mathbf{r}}_{m,g}^{(0)} = \widetilde{T}_m \boldsymbol{\theta}_{m,g} = U_{T,m} \boldsymbol{\gamma}_{m,g}`$ ($`\boldsymbol{\theta}_{m,g} \in \mathbb{R}^q`$), $`\tilde{\mathbf{c}}_{m,b,g} = V_{m,b}^{\text{sig}} \boldsymbol{\gamma}_{m,g} \in \mathrm{col}(E_{m,b})`$ and $`\tilde{\mathbf{r}}_{m,\perp,g}^{(0)} = (U_{T,m} - U_m A_m)\boldsymbol{\gamma}_{m,g} \in \mathrm{col}(E_{m,\perp})`$, so $`\hat{s}_{m,b,g}^2 = 0`$ across all $`b = 1, \dots, B_{f,m}`$ and $`\hat{s}_{m,\perp,g}^2 = 0`$ up to machine precision.
2. *$`H_0`$ Band Isotropy and Numerator-Denominator Independence:* Under the Matern GRF null $`\tilde{\mathbf{r}}_{m,g}^{(0)} \sim \mathcal{N}(\mathbf{0}, \sigma_g^2 \tilde{K}_m)`$ on $`\mathrm{col}(U_m)`$, $`\tilde{\mathbf{c}}_{m,b,g} \sim \mathcal{N}(\mathbf{0}, \sigma_g^2 I_{d_{m,b}})`$ is isotropic inside every band $`b`$. Because $`\mathrm{col}(\widetilde{A}_{m,b}) \subseteq \mathrm{col}(E_{m,b})`$, Cochran's theorem implies that the band numerator $`\widetilde{A}_{m,b}^\top \tilde{\mathbf{c}}_{m,b,g} \sim \mathcal{N}(\mathbf{0}, \sigma_g^2 M_{m,b})`$ and residual estimator $`f_{m,b} \hat{s}_{m,b,g}^2 / \sigma_g^2 \sim \chi^2_{f_{m,b}}`$ are statistically independent within and across bands.

#### 3. Multi-Section Gram Pooling, $`q \times q`$ Spectral Covariance $`\Sigma_{\text{sp},dg}`$, and Inverse-Trace Spectral $`F`$-Test

Across active blocks $`m \in \mathcal{S}_{d,+}`$ of biological donor $`d`$, form the donor Gram information matrices:

```math
G_{T,m} = \widetilde{T}_m^\top \widetilde{T}_m = R_{T,m}^\top R_{T,m} \in \mathbb{S}_{++}^{q \times q}, \qquad G_{T,d} = \sum_{m \in \mathcal{S}_{d,+}} G_{T,m} \in \mathbb{S}_{++}^{q \times q}, \qquad W_{d,m} = G_{T,d}^{-1} G_{T,m}
```

($`\sum_{m \in \mathcal{S}_{d,+}} W_{d,m} = I_q`$; note scalar weights $`w_m \propto \|\widetilde{T}_m\|_F^2`$ would violate $`\mathrm{GL}(q)`$ invariance on multi-section donors, whereas $`W_{d,m}`$ is strictly $`\mathrm{GL}(q)`$-equivariant and reduces at $`q = 1`$ to $`w_m = \|\tilde{\mathbf{t}}_m\|_2^2 / \sum_{m'} \|\tilde{\mathbf{t}}_{m'}\|_2^2`$). Donor $`d`$'s physical coefficient vector and $`q \times q`$ Matern spectral covariance are:

```math
\hat{\boldsymbol{\theta}}_{m,g} = R_{T,m}^{-1} \hat{\boldsymbol{\gamma}}_{m,g}, \qquad \hat{\boldsymbol{\theta}}_{dg} = \sum_{m \in \mathcal{S}_{d,+}} W_{d,m} \hat{\boldsymbol{\theta}}_{m,g} = G_{T,d}^{-1} \sum_{m \in \mathcal{S}_{d,+}} R_{T,m}^\top \hat{\boldsymbol{\gamma}}_{m,g},
```

```math
\Sigma_{\text{sp},dg} = \sum_{m \in \mathcal{S}_{d,+}} \sum_{\ell \in \{1,\dots,B_{f,m},\perp\}} \hat{s}_{m,\ell,g}^2 \, \Omega_{d,m,\ell} \in \mathbb{S}_+^{q \times q}, \qquad \Omega_{d,m,\ell} := G_{T,d}^{-1} R_{T,m}^\top M_{m,\ell}^{\text{eff}} R_{T,m} G_{T,d}^{-1}.
```

**Exact Inverse-Trace Matrix Welch-Satterthwaite Spectral $`F`$-Statistic (Why Scalar-$`\chi^2`$ Band Blocks Differ from Rank-1 Wishart CR2):**
In cluster-robust sandwich estimation ($`V_{\text{CR2}} = \sum_{h=1}^H \mathbf{e}_h \mathbf{e}_h^\top`$), each cluster contributes a rank-1 random outer product, inducing random off-diagonal rotations modeled by $`\frac{1}{\eta}\mathcal{W}_q(\eta, I_q)`$ with Hotelling factor $`(\eta - q + 1)/(\eta q)`$ and $`\mathbb{E}[\|W_{\text{Wish}} - I_q\|_F^2] = q(q+1)/\eta`$. By contrast, in $`\Sigma_{\text{sp},dg}`$, each variance stratum $`(m, \ell)`$ scales the **entire deterministic $`q \times q`$ PSD block** $`\Omega_{d,m,\ell}`$ by a **single independent scalar** $`\hat{s}_{m,\ell,g}^2 \sim \sigma_{m,\ell,g}^2 \chi^2_{f_{m,\ell}} / f_{m,\ell}`$! Writing the whitened covariance $`\widetilde{W}_{dg} = \Sigma_{\text{sp},dg}^{-1/2,\text{true}} \Sigma_{\text{sp},dg} \Sigma_{\text{sp},dg}^{-1/2,\text{true}} = I_q + \Delta`$ with $`\Delta = \sum_{m,\ell} (\xi_{m,\ell} - 1) H_{d,m,\ell}`$ ($`\mathrm{Var}(\xi_{m,\ell}) = 2 / f_{m,\ell}`$, $`\sum_{m,\ell} H_{d,m,\ell} = I_q`$), the exact second-order inverse expectation for $`\mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_q)`$ independent of $`\widetilde{W}_{dg}`$ is:

```math
\mathbb{E}\!\left[\mathbf{z}^\top \widetilde{W}_{dg}^{-1} \mathbf{z}\right] = \mathrm{tr}\!\left(I_q + \mathbb{E}[\Delta^2]\right) + O(f_{\min}^{-2}) = q + \sum_{m,\ell} \frac{2}{f_{m,\ell}} \mathrm{tr}\!\left(H_{d,m,\ell}^2\right) + O(f_{\min}^{-2})
```

(whereas applying the Wishart $`q(q+1)/2`$ numerator would overestimate denominator degrees of freedom by $`(q+1)/2`$ and anti-conservatively inflate tail Type I error at $`q \ge 3`$). Matching $`\mathbb{E}[q \, F_{q, \nu_{\text{sp},dg}}] = q(1 + 2/\nu_{\text{sp},dg}) + O(\nu^{-2})`$ with plug-in whitened stratum blocks $`\widetilde{H}_{d,m,\ell,g} = \hat{s}_{m,\ell,g}^2 \Sigma_{\text{sp},dg}^{-1/2} \Omega_{d,m,\ell} \Sigma_{\text{sp},dg}^{-1/2}`$ (requiring $`\mathrm{GL}(q)`$-invariant Gram-whitened SPD gate $`\lambda_{\min}(G_{T,d}^{1/2} \Sigma_{\text{sp},dg} G_{T,d}^{1/2}) > 10^{-12} \max(\lambda_{\max}(G_{T,d}^{1/2} \Sigma_{\text{sp},dg} G_{T,d}^{1/2}), 10^{-30})`$, else neutralizing $`F_{\text{sp},dg} = 0, p_{dg} = 1`$) yields:

```math
\mathrm{tr}\!\left(\widetilde{H}_{d,m,\ell,g}^2\right) = \hat{s}_{m,\ell,g}^4 \mathrm{tr}\!\left(\left(\Sigma_{\text{sp},dg}^{-1} \Omega_{d,m,\ell}\right)^2\right), \qquad \nu_{\text{sp},dg} = \frac{q}{\displaystyle \sum_{m \in \mathcal{S}_{d,+}} \sum_{\ell \in \{1,\dots,B_{f,m},\perp\}} \frac{\mathrm{tr}\!\left(\widetilde{H}_{d,m,\ell,g}^2\right)}{f_{m,\ell}}},
```

```math
F_{\text{sp},dg} = \frac{1}{q} \, \hat{\boldsymbol{\theta}}_{dg}^\top \Sigma_{\text{sp},dg}^{-1} \hat{\boldsymbol{\theta}}_{dg}, \qquad p_{dg} = S_{F(q, \, \nu_{\text{sp},dg})}\!\left(F_{\text{sp},dg}\right) \quad (\text{evaluated via } \texttt{quickmaffs.\_special.f\_sf}).
```

**Theorem 07.1.2 (Exact Two-Sided DF Sandwich, Single-Scale Exactness, and $`q = 1`$ Receipt 05 Identity):**
1. *Exact Two-Sided DF Bounds:* Because $`\widetilde{H}_{d,m,\ell,g} \succeq 0`$ and $`\sum_{m,\ell} \widetilde{H}_{d,m,\ell,g} = I_q`$, $`0 \preceq \widetilde{H}_{d,m,\ell,g} \preceq I_q`$ implies $`\frac{1}{q}(\mathrm{tr} \widetilde{H})^2 \le \mathrm{tr}(\widetilde{H}^2) \le \mathrm{tr}(\widetilde{H})`$, whence Cauchy-Schwarz yields:

   ```math
   4 \le \min_{m \in \mathcal{S}_{d,+}, \, \ell} f_{m,\ell} \le \nu_{\text{sp},dg} \le \sum_{m \in \mathcal{S}_{d,+}} \sum_{\ell} f_{m,\ell}.
   ```

2. *Exactness at Single-Band Limit & Dispersion Conservatism Across Split Orthogonal Bands:* When one homogeneous band dominates ($`\widetilde{H}_1 = I_q`$), $`\nu_{\text{sp},dg} = f_1`$ and $`F_{\text{sp},dg} \sim F(q, f_1)`$ is exact to all orders. When $`q`$ orthogonal directions split across $`q`$ independent bands of df $`f \ge 5`$ ($`\widetilde{H}_\ell = \mathbf{e}_\ell \mathbf{e}_\ell^\top`$), $`\nu_{\text{sp},dg} = f`$ matches the exact mean $`\frac{q f}{f - 2}`$ while strictly dominating the finite-sample variance:

   ```math
   \mathrm{Var}\!\left(q F_{q,f}\right) - \mathrm{Var}\!\left(\sum_{a=1}^q F_{1,f}\right) = \frac{2 q f^2 (f + q - 2)}{(f - 2)^2 (f - 4)} - \frac{2 q f^2 (f - 1)}{(f - 2)^2 (f - 4)} = \frac{2 q (q - 1) f^2}{(f - 2)^2 (f - 4)} > 0 \quad \forall q \ge 2, \; f > 4,
   ```

   yielding conservative upper significance tails ($`\alpha \le 0.05`$; equal-mean non-negative laws necessarily cross in the central bulk near $`p \approx 0.2`$) without anti-conservative DF inflation.
3. *Exact $`q = 1`$ Reduction to Receipt 05:* At $`q = 1`$, $`U_{T,m} = \mathbf{u}_{t,m}`$, $`R_{T,m} = [\|\tilde{\mathbf{t}}_m\|_2]`$, $`M_{m,b}^{\text{eff}} = M_{m,b}`$, $`\Omega_{d,m,b} = [w_m^2 \|\tilde{\mathbf{a}}_{m,b}\|_2^2 / \|\tilde{\mathbf{t}}_m\|_2^2]`$, $`\Sigma_{\text{sp},dg} = [V_{\text{sp},dg}]`$, $`\nu_{\text{sp},dg} = V_{\text{sp},dg}^2 / \sum_{m,\ell} (\text{term}_{m,\ell}^2 / f_{m,\ell})`$, $`F_{\text{sp},dg} = t_{dg}^2`$, and $`S_{F(1, \nu_{\text{sp},dg})}(t_{dg}^2) \equiv 2 T_{\nu_{\text{sp},dg}}(-|t_{dg}|) = p_{dg}^{\text{two}}`$.

#### 4. Unsigned Benjamini-Heller Partial Conjunction, Invariances, and Outcome-Blind `DonorEvidence`

- **Donor Replicability ($`q \ge 2`$):** Multi-df spline trajectories are intrinsically unsigned across basis coordinates; therefore per-donor $`p`$-values $`p_{dg} \in [0, 1]`$ ($`d = 1, \dots, P`$) dispatch directly to unsigned `partial_conjunction_donors(p_donors=p_d, r=r_eff, method=conjunction_method, alpha=alpha)` (Theorem 05.1: `"bonferroni"` exact under arbitrary cross-donor dependence, `"simes"` under PRDS, `"fisher"` under donor independence), emitting `p_pc`, `p_pc_unsigned`, `q_pc_bh`, and `q_pc_by`.
- **Outcome-Blind $`\mathrm{GL}(q)`$-Invariant `DonorEvidence` Ledger:** Projecting donor vectors onto the data-fitted pooled effect $`\hat{\boldsymbol{\theta}}_{\text{pool},g}`$ would break Rademacher sign-flip symmetry under $`H_0`$, while pre-multiplying by $`G_{T,d}^{-1}`$ would transform contravariantly under $`T_m \mapsto T_m M`$. Instead, let $`\mathbf{t}_{\text{ref},m} \in \mathbb{R}^{N_m}`$ be the underlying 1D spatial coordinate $`\mathbf{t}_{\text{lin},m}`$ when available (or the $`O(D)`$-invariant radial distance from donor coordinate centroid $`t_{\text{ref},m,i} = \|\mathbf{s}_i - \bar{\mathbf{s}}_d\|_2`$ when a general matrix $`T`$ is supplied), $`\tilde{\mathbf{t}}_{\text{ref},m} = (I_{N_m} - P_{0,m})\mathbf{t}_{\text{ref},m}`$, and define the **covariant outcome-blind reference functional**:

  ```math
  \mathbf{c}_{\text{lin},d} = \frac{\sum_{m \in \mathcal{S}_{d,+}} \widetilde{T}_m^\top \tilde{\mathbf{t}}_{\text{ref},m}}{\sum_{m \in \mathcal{S}_{d,+}} \|\tilde{\mathbf{t}}_{\text{ref},m}\|_2^2} \in \mathbb{R}^q
  ```

  (neutralizing scalar `DonorEvidence` entry $`(d, g)`$ via the strictly $`\mathrm{GL}(q)`$-invariant Gram-normalized check $`\sum_m \|\tilde{\mathbf{t}}_{\text{ref},m}\|_2^2 \le 10^{-16}`$ or $`\|G_{T,d}^{-1/2} \mathbf{c}_{\text{lin},d}\|_2 \le 10^{-12} (\sum_m \|\tilde{\mathbf{t}}_{\text{ref},m}\|_2^2)^{-1/2}`$). Under $`T_m \mapsto T_m M`$, $`\mathbf{c}_{\text{lin},d} \mapsto M^\top \mathbf{c}_{\text{lin},d}`$ while $`\hat{\boldsymbol{\theta}}_{dg} \mapsto M^{-1}\hat{\boldsymbol{\theta}}_{dg}`$, so $`\hat{\beta}_{\text{lin},dg} = \mathbf{c}_{\text{lin},d}^\top \hat{\boldsymbol{\theta}}_{dg}`$, $`v_{\text{lin},dg} = \mathbf{c}_{\text{lin},d}^\top \Sigma_{\text{sp},dg} \mathbf{c}_{\text{lin},d}`$, $`w_{dg} = v_{\text{lin},dg}^{-1}`$, and `orth_scores` $`s_{dg} = (w_{dg} / \sum_{d'} w_{d'g}) \hat{\beta}_{\text{lin},dg}`$ are **strictly $`\mathrm{GL}(q)`$-invariant**.

**Theorem 07.1.3 (Strict $`\mathrm{GL}(q)`$ Basis Invariance and $`O(D) \ltimes \mathbb{R}^D`$ Euclidean Invariance):**
1. For any invertible $`M \in \mathrm{GL}(q)`$, replacing $`T_m \mapsto T_m M`$ across all sections $`m`$ transforms $`U_{T,m} \mapsto U_{T,m} O_m`$ ($`O_m \in O(q)`$), $`R_{T,m} \mapsto O_m^\top R_{T,m} M`$, $`E_{m,b} E_{m,b}^\top \mapsto E_{m,b} E_{m,b}^\top`$, $`\hat{\boldsymbol{\theta}}_{dg} \mapsto M^{-1} \hat{\boldsymbol{\theta}}_{dg}`$, $`\Sigma_{\text{sp},dg} \mapsto M^{-1} \Sigma_{\text{sp},dg} M^{-\top}`$, and $`\mathbf{c}_{\text{lin},d} \mapsto M^\top \mathbf{c}_{\text{lin},d}`$, leaving $`F_{\text{sp},dg}`$, $`\nu_{\text{sp},dg}`$, $`p_{dg}`$, `p_pc`, `q_pc_bh`, `q_pc_by`, and `DonorEvidence` algebraically invariant.
2. Under any rigid transformation $`\mathbf{s}_i \mapsto R \mathbf{s}_i + \mathbf{a}`$ ($`R \in O(D)`$, $`\mathbf{a} \in \mathbb{R}^D`$), pairwise distances $`\|\mathbf{s}_i - \mathbf{s}_j\|_2`$, signed niche-boundary distances $`\tilde{\delta}_i`$, spline basis $`T_m`$, kernel $`\tilde{K}_m`$, and degenerate-eigenspace-preserving bands $`\mathcal{F}_{m,b}`$ are invariant, preserving $`F_{\text{sp},dg}`$ and $`p_{dg}`$ to machine precision on the exact `eigh` branch ($`N_m \le \text{nystrom\_threshold}`$, default `1,500`; on the $`N_m > 1,500`$ Nystrom branch, deterministic radial-shell landmark stratification preserves $`O(D)`$ invariance up to Nystrom landmark approximation error).

### 07.1.3 When NOT to Trust This (Failure Modes & Guards)

1. **High Spline Dimension $`q`$ on Small Tissue Sections:** If $`N_m - r_{0,m} < \max(24, 2(2q + 5) + q + 5)`$ (e.g. $`q = 6`$ requires $`\ge 45`$ residual spots per section), the section lacks spectral degrees of freedom to separate $`2q`$ contrast/signal directions per band and is safely skipped with `UserWarning`. Keep $`q \in \{2, 3, 4\}`$ for laminar and interface curves.
2. **Directional Sign Ambiguity of Multi-df Omnibus Calls:** Rejecting $`H_0^{r/P}`$ at $`q \ge 2`$ proves that $`\ge r`$ donors exhibit a non-flat spatial profile along $`T_m`$, NOT that all $`r`$ donors peak in the same layer! Inspect the exported `(P, G, q)` donor spline curves or pair with 1-df directional `run_spatial_gradient_cr2` / trajectory classification (`classify_trajectories`) to confirm shape concordance across donors.
3. **Serial Sections Mislabelled as Distinct `donor_ids`:** Just as in Receipt 05, passing multiple sections from one brain/tumor as separate `donor_ids` invalidates cross-donor partial conjunction; `section_ids -> donor_ids` nesting is strictly enforced.

---

## Spec 07.2: Abundance-Trended QL-CM Empirical Bayes Prior (Splicing)

**Target Module:** `quickmaffs.plugins.splicing` (`_fit_ql_cm_abundance_trend_eb`, `eb_trend=True` default in `run_splicing_ql_cm_de`)

### 07.2.1 Biological Problem and Wave 0 Forensic Motivation

Wave 0 primary-data forensics (`audits/v3_wave0_forensics_receipt.md`, Autopsy 1.2) partitioned all `68` Darman 2015 CLL (`7v6`) cryptic 3'SS junctions called by `edgeR::diffSpliceDGE` (`326`) and missed by QuickMAFFS `v2.0` BH (`271`). Receipt 03 (`v3.0`) fixed the `J_c >= 3` HC2 `df_guard` collapse (`13` misses) and active-support `0`-in-WT separation guards (`281` BH / `317` IHW cryptic calls, `0` FPs across all three WT Pancreas nulls), leaving the **`35 / 68` residual QL $`F`$-statistic bucket**.

Inspection of Step 4 of `run_splicing_ql_cm_de` reveals two coupled causes of that residual gap:
1. **Unadjusted Digamma DF Bias & `modal_df` Exclusion:** Under $`s^2_{\text{QL},c} \mid \sigma_c^2 \sim \sigma_c^2 \chi^2_{\text{df}_c} / \text{df}_c`$, $`\mathbb{E}[\ln s^2_{\text{QL},c} \mid \sigma_c^2] = \ln \sigma_c^2 + \psi(\text{df}_c / 2) - \ln(\text{df}_c / 2)`$ carries a strong negative small-df offset ($`-0.577`$ at $`\text{df}_c = 2`$ vs $`-0.030`$ at $`\text{df}_c = 33`$). To avoid that DF offset, `v3.0` restricted trend fitting strictly to `cl_df_resid == modal_df` whenever $`\ge 50`$ clusters shared `modal_df` ($`J_c = 2`$ clusters only, discarding all $`J_c \ge 3`$ clusters from the prior fit) and applied a wide `frac = 0.5` smoother, producing a nearly flat prior (`d0_global = 10.2`) that pulled clean high-depth clusters upward toward noisy low-depth clusters.
2. **Null-Submodel Information Covariate vs Pure Depth Ancillary:** Pass-1 `cl_v0_mean` depended on fitted null-submodel multinomial probabilities $`\hat{\pi}_{ji}^{(0)}`$ (`pi_null`) rather than a model-free, arm- and nuisance-design-free total cluster-depth ancillary statistic $`a_c`$.

### 07.2.2 Exact Mathematical Specification

#### 1. Strictly Label-Blind, Null-Ancillary Cluster-Depth Covariate $`a_c`$

For each splicing cluster $`c \in \{1, \dots, C\}`$ with total cluster read count $`N_{ci} = \sum_{j=1}^{J_c} Y_{ji} \ge 0`$ in sample $`i \in \{1, \dots, N\}`$ (including any residual complement category when `n_tot` exceeds $`\sum_j k_{\text{inc}}`$, averaged across all $`N`$ cohort columns without accessing $`X`$ or $`c`$):

```math
\bar{N}_c = \frac{1}{N} \sum_{i=1}^N N_{ci}, \qquad a_c = \log_2\!\left(\bar{N}_c + 1.0\right) \in [0, \infty).
```

**Theorem 07.2.1 (Exact Sample-Permutation Invariance and Conditional Ancillarity of $`a_c`$):**
1. For every sample permutation $`\pi \in \mathfrak{S}_N`$ (including any two-arm or cell-line-stratified arm relabelling under $`H_0`$) and every invertible design reparameterization $`(X, c) \mapsto (X M, M^\top c)`$ ($`M \in \mathrm{GL}(F)`$), $`a_c`$ depends solely on the symmetric sum $`\sum_{i=1}^N N_{ci}`$ and is algebraically invariant.
2. Under the Conditional-NB / Quasi-Multinomial null law conditioned on cluster depth totals $`\{N_{ci}\}_{i=1}^N`$, $`a_c`$ is deterministic given the conditioning sigma-algebra $`\sigma(\{N_{ci}\})`$, hence strictly ancillary to all junction composition contrasts $`\boldsymbol{\pi}_{ci}`$.

#### 2. DF-Debiased Log Quasi-Dispersion Response and Zero-SciPy Natural-Spline Huber Smoother

Let $`s^2_{\text{QL},c} = \max(D_{\text{full},c} / \text{df}_c, \, 10^{-4})`$ be the raw cluster quasi-dispersion on active residual degrees of freedom $`\text{df}_c = \text{cl\_df\_resid}_c`$. Define the eligible interior fitting set (incorporating **all** cluster multiplicities $`J_c \ge 2`$ without `modal_df` exclusion):

```math
\mathcal{C}_{\text{fit}} = \left\{c \in \{1, \dots, C\} : \text{valid\_cl}_c \land \text{conv}_{2,c} \land (\neg\text{has\_bd}_c) \land (\text{df}_c \ge 1.0) \land (\bar{N}_c > 0) \land \text{finite}(s^2_{\text{QL},c})\right\}
```

(relaxing $`\neg\text{has\_bd}_c`$ only if $`|\mathcal{C}_{\text{fit}}| < 20`$). Under the trended hierarchical scaled-$`F`$ prior $`\sigma_c^{-2} \mid a_c \sim \frac{\chi^2_{d_0}}{d_0 s_0^2(a_c)}`$ and $`s^2_{\text{QL},c} \mid \sigma_c^2 \sim \sigma_c^2 \frac{\chi^2_{\text{df}_c}}{\text{df}_c}`$, form the **DF-debiased response** $`y_c`$ and inverse-sampling-variance precision weight $`\omega_c`$ (using `quickmaffs._special.digamma` and `trigamma`):

```math
y_c := \ln s^2_{\text{QL},c} - \psi\!\left(\frac{\text{df}_c}{2}\right) + \ln\!\left(\frac{\text{df}_c}{2}\right), \qquad \omega_c := \frac{1}{\max\!\left(\psi_1(\text{df}_c / 2), \, 10^{-4}\right)}.
```

Then $`\mathbb{E}[y_c \mid a_c, \text{df}_c] = \ln s_0^2(a_c) - \psi(d_0 / 2) + \ln(d_0 / 2)`$ is **strictly independent of $`\text{df}_c`$**, eliminating cross-$`J_c`$ DF-bias tilt.

Fit the smooth abundance trend $`\hat{m}(a_c)`$ on $`\{(a_c, y_c, \omega_c)\}_{c \in \mathcal{C}_{\text{fit}}}`$ via zero-SciPy **Boundary-Clamped Natural Cubic Spline Huber IRLS** (`trend_mode="natural_spline"`, default; optional `"monotone"` follows IRLS with weighted non-increasing PAVA `_pava_nonincreasing`):
1. **Empty / Singleton / Small-$`C`$ / Tied-Depth Fallbacks:** If $`|\mathcal{C}_{\text{fit}}| < 2`$, return $`(\hat{d}_0 = 0.0, \hat{s}_0^2 \equiv 1.0)`$ (zero residual variance information, no shrinkage). Set boundary quantiles $`(\xi_{\min}, \xi_{\max}) = (Q_{0.02}(a_{\mathcal{C}_{\text{fit}}}), Q_{0.98}(a_{\mathcal{C}_{\text{fit}}}))`$; if $`|\mathcal{C}_{\text{fit}}| < 30`$, $`\#\mathrm{unique}(a_{\mathcal{C}_{\text{fit}}}) < 4`$, or $`\xi_{\max} \le \xi_{\min} + 10^{-8}`$, set $`K_{\text{sp}} = 1`$, $`\text{df}_{\text{tr}} = 1.0`$, and $`\hat{m}(a_c) \equiv \hat{\mu}_{\text{Huber}}(\{y_c, \omega_c\}_{c \in \mathcal{C}_{\text{fit}}})`$.
2. **Clamped Natural Spline Basis:** Clamp evaluation depth $`\tilde{a}_c = \mathrm{clip}(a_c, \xi_{\min}, \xi_{\max})`$ for all $`c \in \{1, \dots, C\}`$ (preventing runaway linear extrapolation in ultra-low- or ultra-high-depth tails). Deduplicate interior empirical quantile knots $`\xi_2 < \dots < \xi_{K-1}`$ strictly inside $`(\xi_{\min} + 10^{-8}, \xi_{\max} - 10^{-8})`$ up to target dimension $`K_{\text{sp}} \le \min(5, \max(3, \lfloor |\mathcal{C}_{\text{fit}}| / 400 \rfloor))`$ (falling back to $`K_{\text{sp}} = 2`$ clamped linear trend if no distinct interior knot exists), and construct the natural cubic regression spline design $`\Phi_{\text{ns}}(\tilde{a}) = [\mathbf{1}, \widetilde{B}_{\text{ns}}(\tilde{a})] \in \mathbb{R}^{|\mathcal{C}_{\text{fit}}| \times K_{\text{sp}}}`$ (using explicit truncated-power natural-cubic basis functions $`N_1(x) = x`$, $`N_{k+1}(x) = d_k(x) - d_{K-1}(x)`$ with $`d_k(x) = [(x - \xi_k)_+^3 - (x - \xi_K)_+^3]/(\xi_K - \xi_k)`$, column-standardized on $`\mathcal{C}_{\text{fit}}`$).
3. **50%-Breakdown Initialization & Damped Huber IRLS:** Initialize $`\hat{m}^{(0)}(\tilde{a}_c)`$ by linear interpolation across $`B_0 = \min(10, \max(2, |\mathcal{C}_{\text{fit}}| // 40))`$ equal-count quantile bin medians of $`y_c`$ (preventing gross outlier clusters at $`s^2_{\text{QL},c} = 10^{-4}`$ or $`s^2_{\text{QL},c} > 50`$ from corrupting Iteration 0). Run up to $`15`$ IRLS iterations ($`c_{\text{Huber}} = 1.345`$, convergence $`\max_c |\Delta \hat{m}_c| < 10^{-8}`$):

   ```math
   r_c^{(t)} = y_c - \hat{m}^{(t)}(\tilde{a}_c), \qquad \hat{\sigma}_r^{(t)} = \max\!\left(1.4826 \cdot \mathrm{median}_{c \in \mathcal{C}_{\text{fit}}} \left|r_c^{(t)} - \mathrm{median}(r^{(t)})\right|, \; 10^{-4}\right),
   ```

   ```math
   W_c^{(t)} = \omega_c \min\!\left(1.0, \; \frac{c_{\text{Huber}} \hat{\sigma}_r^{(t)}}{\max(|r_c^{(t)}|, 10^{-12})}\right), \qquad \hat{\boldsymbol{\beta}}_{\text{ns}}^{(t+1)} = \left(\Phi_{\text{ns}}^\top \mathrm{diag}(W^{(t)}) \Phi_{\text{ns}} + \lambda_{\text{sp}} \mathrm{diag}(0, 1, \dots, 1)\right)^{-1} \Phi_{\text{ns}}^\top \mathrm{diag}(W^{(t)}) \mathbf{y},
   ```

   with mild ridge stabilization $`\lambda_{\text{sp}} = 10^{-4} \sum_{c \in \mathcal{C}_{\text{fit}}} \omega_c / |\mathcal{C}_{\text{fit}}|`$ and frozen-weight smoother effective residual denominator $`\text{df}_{\text{resid,tr}} = \max(\mathrm{tr}((I - S_W)^\top C (I - S_W)), 1.0)`$ ($`C = I - \frac{1}{|\mathcal{C}_{\text{fit}}|}\mathbf{1}\mathbf{1}^\top`$, $`S_W = \Phi_{\text{ns}}(\Phi_{\text{ns}}^\top \mathrm{diag}(W) \Phi_{\text{ns}} + \Lambda_{\text{sp}})^{-1} \Phi_{\text{ns}}^\top \mathrm{diag}(W)`$, evaluated in $`O(|\mathcal{C}_{\text{fit}}| K_{\text{sp}}^2)`$).

#### 3. Exact Smyth `trigamma_inv` (& Heterogeneous-DF Winsorized Log-$`F`$) $`d_0`$ Estimation on Detrended Ratios

Form the detrended DF-debiased residuals $`e_c = y_c - \hat{m}(\tilde{a}_c)`$ ($`c \in \mathcal{C}_{\text{fit}}`$), equivalent to evaluating $`\ln(s^2_{\text{QL},c} / e^{\hat{m}(\tilde{a}_c)}) - \psi(\text{df}_c / 2) + \ln(\text{df}_c / 2)`$:
- **Exact Classical Smyth `trigamma_inv` (`eb_robust=False` or $`2 \le |\mathcal{C}_{\text{fit}}| < 30`$):**
  Compute excess variance $`\Delta V = \frac{1}{\text{df}_{\text{resid,tr}}} \sum_{c \in \mathcal{C}_{\text{fit}}} (e_c - \bar{e})^2 - \frac{1}{|\mathcal{C}_{\text{fit}}|} \sum_{c \in \mathcal{C}_{\text{fit}}} \psi_1(\text{df}_c / 2)`$ and invert $`\psi_1(\hat{d}_0 / 2) = \Delta V`$ on $`[d_{0,\min}, d_{0,\text{cap}}]`$ ($`d_{0,\min} = 0.1`$, default $`d_{0,\text{cap}} = 50.0`$):
  - If $`\Delta V \le \psi_1(d_{0,\text{cap}} / 2)`$, set $`\hat{d}_0 = d_{0,\text{cap}}`$; if $`\Delta V \ge \psi_1(d_{0,\min} / 2)`$, set $`\hat{d}_0 = d_{0,\min}`$.
  - Otherwise solve $`f(x) = \psi_1(x) - \Delta V = 0`$ for $`x = \hat{d}_0 / 2`$ via Smyth's asymptotic initializer $`x^{(0)} = \mathrm{clip}(\frac{1}{2} + \frac{1}{\Delta V}, d_{0,\min}/2, d_{0,\text{cap}}/2)`$ followed by safeguarded Newton-bisection in $`\ln x`$ to $`|f(x)| \le 10^{-13} \Delta V`$, and recover the exact unbiased prior curve:

    ```math
    \ln \hat{s}_0^2(a_c) = \mathrm{clip}\!\left(\hat{m}(\tilde{a}_c) + \bar{e} + \psi\!\left(\frac{\hat{d}_0}{2}\right) - \ln\!\left(\frac{\hat{d}_0}{2}\right), \; \ln(0.01), \; \ln(100.0)\right).
    ```

- **Robust Heterogeneous-DF Winsorized Log-$`F`$ Moment Matching (`eb_robust=True`, $`|\mathcal{C}_{\text{fit}}| \ge 30`$, default):**
  Winsorize $`\{e_c\}_{c \in \mathcal{C}_{\text{fit}}}`$ at quantiles $`(p_{\text{lo}}, 1 - p_{\text{hi}}) = (0.05, 0.90)`$ to get empirical Winsorized mean $`\bar{e}_{\text{win}}`$ and variance $`V_{\text{win}}`$. Group the distinct values of $`\text{df}_c`$ on $`\mathcal{C}_{\text{fit}}`$ (into at most $`16`$ quantile-representative DF strata $`(\text{df}_{(b)}, \pi_{(b)})`$): clamp $`\hat{d}_0 = d_{0,\text{cap}}`$ if $`V_{\text{win}} \le V_{\text{mix-win}}(\text{df}, \pi; d_{0,\text{cap}})`$ and $`\hat{d}_0 = d_{0,\min}`$ if $`V_{\text{win}} \ge V_{\text{mix-win}}(\text{df}, \pi; d_{0,\min})`$, else solve $`V_{\text{mix-win}}(\text{df}, \pi; \hat{d}_0) = V_{\text{win}}`$ on $`[d_{0,\min}, d_{0,\text{cap}}]`$ via bisection in $`\ln d_0`$ using `_mix_log_f_winsor_moments`, recovering $`\ln \hat{s}_0^2(a_c) = \mathrm{clip}(\hat{m}(\tilde{a}_c) + \bar{e}_{\text{win}} - \mu_{\text{mix-win}}(\hat{d}_0), \ln(0.01), \ln(100.0))`$.

#### 4. Outlier-Cluster Clipping, Multinomial Variance Floor, and Composition with HC2 & Pillars A/B

1. **Upper-Tail Hyper-Variable Cluster Clipping:** For each cluster $`c`$ with $`\text{df}_c \ge 1`$ and $`\hat{d}_0 > 0`$, evaluate $`p_{\text{upper},c} = S_{F(\text{df}_c, \hat{d}_0)}\!\left(s^2_{\text{QL},c} / \hat{s}_0^2(a_c)\right)`$ (`f_sf`). Set attenuated prior df:

   ```math
   d_{0,c} = \begin{cases} 0.0 & p_{\text{upper},c} < 10^{-4} \text{ and } s^2_{\text{QL},c} > \hat{s}_0^2(a_c), \\ \hat{d}_0 \cdot \mathrm{clip}(p_{\text{upper},c} / 0.05, \, 0.0, \, 1.0) & \text{otherwise,} \end{cases}
   ```

   and posterior cluster dispersion $`s^2_{\text{cl,post},c} = (\text{df}_c s^2_{\text{QL},c} + d_{0,c} \hat{s}_0^2(a_c)) / (\text{df}_c + d_{0,c})`$ with $`\text{df}_{\text{cl,post},c} = \text{df}_c + d_{0,c}`$.
2. **Exact Multinomial / Conditional-NB Shot-Noise Floor:** Map $`(s^2_{\text{cl,post},c(j)}, \text{df}_{\text{cl,post},c(j)}, \hat{s}_0^2(a_{c(j)}), d_{0,c(j)})`$ to junction $`j`$ and enforce the exact Multinomial variance floor $`f_{\text{bin},j}`$ (`bin_floor_ev`) when `allow_underdispersion=False` (default):

   ```math
   s^2_{\text{QL,post},j} = \max\!\left(s^2_{\text{cl,post},c(j)}, \; f_{\text{bin},j}\right)
   ```

   (or smooth active floor $`\max(\text{underdisp\_floor} \cdot f_{\text{bin},j}, \min(f_{\text{bin},j}, \hat{s}_0^2(a_{c(j)})) / [1 + (v_{0,c(j)}/4)^2])`$ when `allow_underdispersion=True`).
3. **Seamless Interaction with Cluster-Pooled HC2, Pillar A, and Pillar B:**
   - **Cluster-Pooled HC2:** Uses the abundance-trended prior $`\hat{s}_0^2(a_{c(j)})`$ inside $`r_{\text{sym},j} = (\text{df}_{\text{HC2},j} r_{\text{HC2},j} + d_{0,c(j)} \hat{s}_0^2(a_{c(j)})) / (\text{df}_{\text{HC2},j} + d_{0,c(j)})`$ and upper-tail weight $`p_{\text{upper,HC2},j} = S_{F(\text{df}_{\text{HC2},j}, \hat{d}_0)}(r_{\text{HC2},j} / \hat{s}_0^2(a_{c(j)}))`$, engaging strictly when **raw** $`r_{\text{HC2},j} > s^2_{\text{QL,post},j}`$ or $`w_{\text{BF},j} < 0.99`$.
   - **Pillar A & Pillar B:** Pillar A moderates single-junction active-support deviance $`s^2_{\text{act},j}`$ toward $`\hat{s}_0^2(a_{c(j)})`$ (engaging on $`J_c \ge 3`$ strictly when $`s^2_{\text{act},j} > s^2_{\text{QL,post},j}`$ and $`p_F(s^2_{\text{act},j}/s^2_{\text{QL,post},j}; \text{df}_{\text{act},j}, \text{df}_{\text{QL,post},j}) < 0.01`$), and Pillar B evaluates discrete conditional Beta-Binomial tail $`p_{\text{BB-cond},j}`$ using $`\tau_{\text{cond},j} = \max\!\left(1.0, \, \max(s^2_{\text{win},j}, \, s^2_{\text{act,mod},j} \mathbb{I}(\text{act\_engage}_j)) / f_{\text{bin},j}\right)`$.

**Proposition 07.2.2 (Structural Null Calibration Mechanism for Darman WT Pancreas `min20` + `min5` + `split2` = `194,912` Real Null Junction-Tests):**
Across Darman 2015 WT Pancreas `9v9` (`~ cond + line`), the three validation benchmarks total `45,639` (`min20`) + `103,643` (`min5` ultra-sparse) + `45,630` (`split2` held-out arm relabelling) = **`194,912` real wet-lab null junction-tests**. Because:
1. $`a_c`$ is strictly permutation-invariant and conditionally ancillary given $`\{N_{ci}\}`$ (Theorem 07.2.1), introducing zero contrast-dependent selection bias;
2. Under `allow_underdispersion=False`, $`s^2_{\text{QL,post},j} \ge f_{\text{bin},j}`$ never drops below the Multinomial/Conditional-NB shot-noise floor even at maximum depth $`a_c \gg 10`$ (where $`\hat{s}_0^2(a_c) \to 1.0`$, rescuing high-depth CLL junctions previously inflated to `1.17+`);
3. In the sparse low-depth regime ($`a_c \le 4`$, dominating the `103,643`-junction `min5` probe), $`\hat{s}_0^2(a_c) \ge s_{0,\text{flat}}^2`$ avoids downward variance shrinkage of noisy low-count clusters, while Pillar A and Pillar B (`p_BB-cond`) guard discrete small-count lattice tails;

the trended prior is structurally protected against low-depth variance collapse (requiring exact `0 / 194,912` BH, IHW, primary-driver, and `stageR` false positives as the hard v4 acceptance invariant alongside CLL cryptic 3'SS recall gain).

### 07.2.3 When NOT to Trust This (Failure Modes & Guards)

1. **Tiny Targeted Amplicon Panels ($`|\mathcal{C}_{\text{fit}}| < 30`$):** Fitting a 4-df spline on fewer than 30 splicing clusters overfits noise; the engine automatically locks $`K_{\text{sp}} = 1`$ (robust Huber scalar location) when $`|\mathcal{C}_{\text{fit}}| < 30`$.
2. **Severe Unmodeled Library-Depth Confounding With `allow_underdispersion=True`:** Enabling `allow_underdispersion=True` relaxes the $`f_{\text{bin},j}`$ Multinomial floor; do not enable `allow_underdispersion=True` on bulk RNA-seq splicing cohorts (keep it strictly for genuinely sub-binomial synthetic/UMI-deduplicated assays).

---

## Spec 07.3: Null-Ancillary Fisher-Information IHW for GH-16 Proteomics (CPTAC6 `9v9` & `3v3`)

**Target Module:** `quickmaffs.plugins.peptide_proteomics` (`compute_gh_mnar_null_fisher_info`, `fdr_method="fi_ihw"` / updated `"ihw"` in `run_proteomics_gh_mnar_de`)

### 07.3.1 Biological Problem and CPTAC6 Forensic Motivation

In Receipt 02, `run_proteomics_gh_mnar_de` rescues sparse boundary patterns (`0v2`, `1v2`, `0v3`, `1v3`) by maximizing the joint 16-point Gauss-Hermite MNAR quasi-likelihood with contrast ridge prior $`-\delta_g^2 / (2\tau_\beta^2)`$ ($`\tau_\beta = 6.0`$). On `CPTAC6 3v3 Lab 1`, this lifted recall from `8/20` (`v2` Tobit) to `9/20` at `0` FP (`704` testable vs `620`). However, on `CPTAC6 9v9 Multilab`, rescuing `+78` ultra-sparse boundary rows (`n_obs = 2` or `3` out of `18` runs, such as `2v1` `PP12_YEAST`) widened the unweighted BH denominator from `1,058` to `1,136`, shifting `31 TP / 1 FP` (`F1 = 0.8611`) to `30 TP / 2 FP` (`F1 = 0.8333`). Furthermore, `v3.0`'s `fdr_method="ihw"` masked `is_gh_rescued` rows to `NaN` in `cov_ihw`, which `ihw_adjust` imputed to the **median abundance bin**, pooling 2-observation boundary rescues directly with 18-observation proteins.

Two mathematical traps must be avoided when designing Fisher-information hypothesis weighting for moderated proteomics:
1. **Bourgon-Gentleman-Huber (2010) Moderated-$`t`$ Overall-Variance Trap:** While pooled sample variance $`S_{\text{pool},g}^2 = \frac{1}{n_{\text{obs},g}-1}\sum_{s \in O_g} (Y_{g,s} - \bar{Y}_g)^2`$ is independent of the *unmoderated* $`t`$-statistic under Gaussian $`H_0`$ by Basu's theorem, under empirical-Bayes *moderated* $`t`$-tests ($`d_0 > 0`$), large contrast random fluctuations inflate $`S_{\text{pool},g}^2 = \frac{1}{n-1}(\text{RSS}_{\text{full}} + \text{SS}_{\text{contrast}})`$ without proportionally inflating $`\tilde{\sigma}_g^2`$. Upweighting large $`S_{\text{pool},g}^2`$ therefore violates conditional null super-uniformity, whereas using $`1 / S_{\text{pool},g}^2`$ directly in Fisher information penalizes true large-LFC spike-ins (`CYC` `sd = 2.15`, `SODC` `sd = 1.47` vs Yeast `sd = 0.35`) by $`> 15\times`$!
2. **Small-$`G`$ Grenander Boundary Overfitting Trap:** Nonparametric Grenander LCM water-filling (`ihw_adjust`) requires hundreds of hypotheses per fold-bin (`G >= 2,500`). On `704`- to `1,136`-protein LFQ panels where `85%` of proteins share $`n_{\text{obs},g} = N`$, unconstrained multi-bin Grenander water-filling splits the `~150` partially missing proteins into tiny bins and overfits single minimum order statistics.

### 07.3.2 Exact Mathematical Specification

#### 1. Strictly Label-Blind Arm-Free GH-16 Null Curvature Covariate $`I_{0,g}`$

Let $`Y \in (\mathbb{R} \cup \{\text{NaN}\})^{G \times N}`$ be the normalized $`\log_2`$ protein matrix (prior to inspecting design $`X`$ or contrast $`c`$), with observation mask $`R_{g,s} = \mathbb{I}(Y_{g,s} \text{ finite})`$, $`O_g = \{s : R_{g,s} = 1\}`$, $`M_g = \{1, \dots, N\} \setminus O_g`$, $`n_{\text{obs},g} = |O_g|`$, observed mean $`\bar{Y}_{g,O_g} = \frac{1}{n_{\text{obs},g}} \sum_{s \in O_g} Y_{g,s}`$, and strictly label-blind run detection curves $`d_s(y) = (1 - \pi_{0,s}) G_{\text{link}}(\alpha_s + \beta_s y)`$ ($`\beta_s > 0`$, midpoint $`y_{50,\text{med}} = \mathrm{median}_s(-\alpha_s / \beta_s)`$) from `_fit_run_detection_curves(Y)`.

1. **Contrast-Protected Label-Blind Baseline Scale $`\sigma_{0,g}^2`$:**
   Let $`\mathcal{G}_{\ge 4} = \{g : n_{\text{obs},g} \ge 4\}`$. Across $`g \in \mathcal{G}_{\ge 4}`$, compute per-protein arm-blind MAD scale $`\tilde{s}_{\text{MAD},g} = 1.4826 \cdot \mathrm{median}_{s \in O_g} |Y_{g,s} - \mathrm{median}_{s' \in O_g} Y_{g,s'}|`$ and cohort baseline variance $`s_{0,\text{bg}}^2 = \max(\mathrm{median}_{g \in \mathcal{G}_{\ge 4}, \tilde{s}_{\text{MAD},g} > 10^{-4}}(\tilde{s}_{\text{MAD},g}^2), \, 10^{-4})`$ (falling back deterministically to $`s_{0,\text{bg}}^2 = 0.25`$ and constant $`\hat{v}_{0,\text{blind}} \equiv s_{0,\text{bg}}^2`$ whenever $`|\mathcal{G}_{\ge 4}| < 4`$ or no protein satisfies $`\tilde{s}_{\text{MAD},g} > 10^{-4}`$). When $`|\mathcal{G}_{\ge 4}| \ge 4`$, fit a strictly non-increasing 1D monotone PAVA abundance trend $`\hat{v}_{0,\text{blind}}(\bar{Y}_{g,O_g})`$ on $`\{(\bar{Y}_{g,O_g}, \mathrm{clip}(\tilde{s}_{\text{MAD},g}^2, 0.25 s_{0,\text{bg}}^2, 2.0 s_{0,\text{bg}}^2))\}_{g \in \mathcal{G}_{\ge 4}}`$ (clamping out-of-range $`\bar{Y}_{g,O_g}`$ for $`n_{\text{obs},g} \in \{2, 3\}`$ to the observed PAVA domain endpoints; the upper cap $`2.0 s_{0,\text{bg}}^2`$ and monotone non-increasing PAVA constraint prevent high-abundance large-LFC true positives from receiving an inflated $`\sigma_{0,g}^2`$ and prevent moderated-$`t`$ $`S_{\text{pool},g}^2`$ tail leakage under $`H_0`$), setting $`\sigma_{0,g} = \sqrt{\max(\hat{v}_{0,\text{blind}}(\bar{Y}_{g,O_g}), 10^{-4})}`$.
2. **Globally Bracketed Mode $`\hat{\mu}_{0,g}`$ of the Arm-Blind 1D GH-16 Null Log-Likelihood:**
   For each protein with $`n_{\text{obs},g} \ge 2`$, define the design-free 1-parameter intercept composite log-likelihood:

   ```math
   \ell_{0,g}^{\text{blind}}(\mu) = -\frac{1}{2 \sigma_{0,g}^2} \sum_{s \in O_g} \left(Y_{g,s} - \mu\right)^2 + \sum_{s \in M_g} \ln P_{\text{miss},s}\!\left(\mu, \sigma_{0,g}\right).
   ```

   - If $`M_g = \emptyset`$ ($`n_{\text{obs},g} = N`$), $`\hat{\mu}_{0,g} = \bar{Y}_{g,O_g}`$ in closed form.
   - If $`M_g \ne \emptyset`$: let $`y_{50,\min,g} = \min_{s \in M_g}(-\alpha_s / \beta_s)`$ and $`y_{50,\max,g} = \max_{s \in M_g}(-\alpha_s / \beta_s)`$, and form the global search bracket $`[\mu_{\text{lo},g}, \mu_{\text{hi},g}] = [\min(\min_{s \in O_g} Y_{g,s}, y_{50,\min,g}) - 6\sigma_{0,g} - 10 / \max(\min_s \beta_s, 0.1), \; \max(\max_{s \in O_g} Y_{g,s}, y_{50,\max,g}) + 6\sigma_{0,g} + (\sigma_{0,g}^2 / n_{\text{obs},g})\sum_{s \in M_g} \beta_s]`$ (guaranteeing $`\partial_\mu \ell_{0,g}^{\text{blind}}(\mu_{\text{lo},g}) > 0`$ and $`\partial_\mu \ell_{0,g}^{\text{blind}}(\mu_{\text{hi},g}) < 0`$ across all missingness midpoints and links, even when $`\pi_{0,s} > 0`$ creates a flat MCAR plateau near $`\bar{Y}_{g,O_g} \gg y_{50,\text{med}}`$). Evaluate $`\ell_{0,g}^{\text{blind}}`$ across the 5 deterministic anchors $`\{\mu_{\text{lo},g}, y_{50,\text{med}}, \frac{1}{2}(\bar{Y}_{g,O_g} + y_{50,\text{med}}), \bar{Y}_{g,O_g}, \mu_{\text{hi},g}\}`$ plus safeguarded Newton-bisection ($`25`$ iterations to $`|\partial_\mu \ell_{0,g}^{\text{blind}}| \le 10^{-8}`$) from $`\{\bar{Y}_{g,O_g}, \frac{1}{2}(\bar{Y}_{g,O_g} + y_{50,\text{med}}), y_{50,\text{med}}\}`$, selecting $`\hat{\mu}_{0,g} = \arg\max \ell_{0,g}^{\text{blind}}(\mu)`$.
3. **Exact Analytical Missing-Run GH-16 Curvature $`\kappa_{\text{miss},s}(\hat{\mu}_{0,g})`$ and Total Null Fisher Information $`I_{0,g}`$:**
   For each missing run $`s \in M_g`$, define the non-negative missingness curvature $`\kappa_{\text{miss},s}(\mu) := \max\!\left(0.0, \; -\frac{\partial^2 \ln P_{\text{miss},s}(\mu, \sigma_{0,g})}{\partial \mu^2}\right)`$:
   - **Exact Probit Closed Form (`gh_link == "probit"`):** With $`\tilde{\beta}_{s,g} = \beta_s / \sqrt{1 + \beta_s^2 \sigma_{0,g}^2}`$, $`z_{s,g} = -(\alpha_s + \beta_s \hat{\mu}_{0,g}) / \sqrt{1 + \beta_s^2 \sigma_{0,g}^2}`$, posterior MNAR responsibility $`w_{\text{MNAR},s,g} = (1 - \pi_{0,s})\Phi(z_{s,g}) / P_{\text{miss},s}(\hat{\mu}_{0,g}, \sigma_{0,g}) \in (0, 1]`$, and lower-tail inverse Mills ratio $`\lambda(z) = \phi(z)/\Phi(z)`$ (`_inv_mills_lower`):

     ```math
     \kappa_{\text{miss},s}^{\text{probit}}(\hat{\mu}_{0,g}) = \tilde{\beta}_{s,g}^2 \, w_{\text{MNAR},s,g} \, \lambda(z_{s,g}) \max\!\left(0.0, \; w_{\text{MNAR},s,g} \, \lambda(z_{s,g}) + z_{s,g}\right)
     ```

     *(note: when $`\pi_{0,s} = 0`$, $`w_{\text{MNAR}} = 1`$ and Sampford's inequality guarantees $`0 < \lambda(z)(\lambda(z) + z) < 1`$ everywhere; when $`\pi_{0,s} > 0`$ and $`z_{s,g} \ll 0`$ on the flat MCAR plateau, clamping at $`0.0`$ assigns exact zero Fisher information to uninformative MCAR dropouts).*
   - **Exact GH-16 Logistic Quadrature Curvature (`gh_link == "logistic"`):** For $`\beta_s \sigma_{0,g} \le 1.2`$, using the normalized GH-16 posterior node weights $`\gamma_k`$ ($`y_k = \hat{\mu}_{0,g} + \sqrt{2}\sigma_{0,g} x_k`$), $`p_k = \mathrm{expit}(\alpha_s + \beta_s y_k)`$, node log-missingness first derivative $`g_{m,k} = \frac{m'(y_k)}{m(y_k)} = -\frac{\beta_s (1 - \pi_{0,s}) p_k (1 - p_k)}{1 - (1 - \pi_{0,s}) p_k}`$, and exact node second-derivative ratio $`\frac{m''(y_k)}{m(y_k)} = g_{m,k} \beta_s (1 - 2 p_k)`$ ($`h_{m,k} = \frac{d g_m}{dy}(y_k) = g_{m,k} \beta_s (1 - 2 p_k) - g_{m,k}^2`$):

     ```math
     -\frac{\partial^2 \ln P_{\text{miss},s}}{\partial \mu^2} = \left(\sum_{k=1}^{16} \gamma_k g_{m,k}\right)^2 - \sum_{k=1}^{16} \gamma_k \, g_{m,k} \beta_s \left(1 - 2 p_k\right), \qquad \kappa_{\text{miss},s}^{\text{logistic}}(\hat{\mu}_{0,g}) = \max\!\left(0.0, \; -\frac{\partial^2 \ln P_{\text{miss},s}}{\partial \mu^2}\right)
     ```

     *(for sharp detection curves $`\beta_s \sigma_{0,g} > 1.2`$ where `_eval_gh_mnar_mix` switches to split GL-64 quadrature, evaluate centered finite difference $`-\frac{d_\mu(\hat{\mu}_{0,g} + \epsilon) - d_\mu(\hat{\mu}_{0,g} - \epsilon)}{2\epsilon}`$ of `gh_mnar_loglik_eval(..., link="logistic", p_mcar=pi_{0,s})["d_mu"]` at $`\epsilon = 10^{-4}`$ so the curvature matches the exact sharp quadrature branch).*

   Combine observed precision and missing-run GH-16 null curvature into the **strictly label-blind null Fisher-information covariate**:

   ```math
   I_{0,g} = \frac{n_{\text{obs},g}}{\sigma_{0,g}^2} + \sum_{s \in M_g} \kappa_{\text{miss},s}\!\left(\hat{\mu}_{0,g}\right) > 0 \quad (n_{\text{obs},g} \ge 2), \qquad I_{0,g} = 0 \quad (n_{\text{obs},g} < 2).
   ```

#### 2. Safe Cross-Fitted `ihw_adjust` with Automatic Small-$`G`$ Prior-Weight Fallback

Let $`\mathcal{A} = \{g : \text{testable}_g \land \text{finite}(p_{\text{raw},g}) \land (I_{0,g} > 0)\}`$ have size $`G_{\text{act}} = |\mathcal{A}|`$, and define the **absolute boundary-df Fisher-information knee** $`I_{\text{knee}} = \frac{\min(2.5, \, 0.15 N)}{s_{0,\text{bg}}^2}`$ (corresponding to `2.5` observed-equivalent runs on multi-run cohorts $`N \ge 17`$, scaling gently to `0.90` runs on tiny `3v3` $`N = 6`$ designs so `3v3` observed rows are never penalized). Define the **strictly $`p`$-value-blind saturating Hill prior weights** on $`g \in \mathcal{A}`$:

```math
w_{\text{prior},g}^{\text{raw}} = \frac{I_{0,g}^2}{I_{0,g}^2 + I_{\text{knee}}^2} \in (0, 1), \qquad w_{\text{prior},g} = \frac{w_{\text{prior},g}^{\text{raw}}}{\frac{1}{G_{\text{act}}} \sum_{g' \in \mathcal{A}} w_{\text{prior},g'}^{\text{raw}}} \quad \left(\frac{1}{G_{\text{act}}} \sum_{g \in \mathcal{A}} w_{\text{prior},g} = 1\right).
```

Dispatch deterministically by cohort size $`G_{\text{act}}`$:
1. **Tiny Panel / Complete-Matrix Fallback ($`G_{\text{act}} < 100`$ or $`\max_{g \in \mathcal{A}} w_{\text{prior},g} - \min_{g \in \mathcal{A}} w_{\text{prior},g} < 10^{-3}`$):** Set $`w_g \equiv 1.0`$ (exact unweighted `bh_adjust`).
2. **Small- to Medium-$`G`$ LFQ Regime ($`100 \le G_{\text{act}} < G_{\text{IHW},\min}`$ with $`G_{\text{IHW},\min} = 2,500`$, covering `CPTAC6 3v3` $`G_{\text{act}} = 704`$ and `CPTAC6 9v9` $`G_{\text{act}} = 1,136`$):**
   Use exact $`p`$-value-blind Genovese-Roeder-Wasserman weights $`w_g = w_{\text{prior},g}`$, computing $`p_{w,g} = \min(1.0, p_{\text{raw},g} / w_g)`$ and $`q_g = \mathrm{BH}(p_w)_g`$. (Zero access to $`p_{\text{raw}}`$ during weight construction eliminates small-bin Grenander overfitting completely; ultra-sparse `0v2`/`1v2`/`2v1` rescues at $`n_{\text{obs}} = 2..3`$ receive $`w_g \approx 0.40..0.65`$, while `n_obs >= 6` proteins saturate smoothly at $`w_g \approx 1.04..1.08`$, restoring the pre-rescue BH threshold.)
3. **Large-$`G`$ Proteome Regime ($`G_{\text{act}} \ge 2,500`$, covering `Navarro DIA` $`5,539`$, `Cox 2014` $`6,460`$, `MSstatsTMT` $`6,659`$):**
   Run 5-fold cross-fitted `ihw_adjust(p_raw, np.log(np.maximum(I_0, 1e-300)), alpha=alpha, min_bin_size=250, testable=testable)` with exact box-simplex weight projection (`weight_bounds=(0.10, 4.0)` in `v4.0` `ihw_adjust`: solving $`w_b = \mathrm{clip}(w_{\text{fold},b} + \gamma, 0.10, 4.0)`$ for unique scalar Lagrange shift $`\gamma \in \mathbb{R}`$ via $`O(B)`$ water-filling so $`\frac{1}{G_{\text{act}}}\sum_{g \in \mathcal{A}} w_g = 1`$ and $`0.10 \le w_b \le 4.0`$ hold **simultaneously** on every fold).

**Theorem 07.3.1 (Exact Run-Permutation Invariance of $`I_{0,g}`$ and Weighted-BH FDR Calibration):**
1. *Exact $`\mathfrak{S}_N`$ Run-Permutation Invariance of $`I_{0,g}`$:* Every ingredient of $`I_{0,g}`$ ($`n_{\text{obs},g}`$, $`\bar{Y}_{g,O_g}`$, $`\tilde{s}_{\text{MAD},g}`$, $`\hat{v}_{0,\text{blind}}`$, $`\{(\pi_{0,s}, \alpha_s, \beta_s)\}_{s=1}^N`$, and $`\sum_{s \in M_g} \kappa_{\text{miss},s}(\hat{\mu}_{0,g})`$) is symmetric under any simultaneous permutation $`\Pi`$ of the columns of $`Y`$ and rows of $`X`$. Under the randomization null $`H_0`$ where condition assignments $`(X, c)`$ are permuted across runs while $`Y`$ is fixed, $`I_{0,g}`$ and $`w_{\text{prior},g}^{\text{raw}}`$ are deterministic constants (`0` ulp variance across all $`N!`$ label permutations; normalized $`w_{\text{prior},g}`$ varies only if a label permutation changes full/null model convergence `testable_g`).
2. *Weighted-BH FDR Control ($`G_{\text{act}} < 2,500`$ Fixed-Weight & $`G_{\text{act}} \ge 2,500`$ Cross-Fitted Regimes):* Given active testable set $`\mathcal{A}`$, because $`w_{\text{prior},g} > 0`$ is constructed strictly from $`I_{0,g}`$ without inspecting $`p_{\text{raw}}`$ and satisfies $`\sum_{g \in \mathcal{A}} w_{\text{prior},g} = G_{\text{act}}`$, Genovese, Roeder, & Wasserman (2006, *Biometrika*, Theorem 1) guarantees $`\text{FDR} \le (\frac{1}{G_{\text{act}}} \sum_{g \in \mathcal{H}_0 \cap \mathcal{A}} w_{\text{prior},g}) \alpha \le \alpha`$ for fixed weights under independence / PRDS and conditional null super-uniformity $`\mathbb{P}_{H_0}(p_{\text{raw},g} \le t \mid I_{0,g}) \le t`$ (and asymptotic cross-fitted FDR control for $`G_{\text{act}} \ge 2,500`$ by Ignatiadis & Huber 2021), preserving `[0]*9` null FPs on both `CPTAC6 3v3` Yeast splits and `Navarro 2016 DIA` Human splits.

### 07.3.3 When NOT to Trust This (Failure Modes & Guards)

1. **Missingness Driven Purely by Condition-Specific Complete Silencing in $`> 40\%`$ of the Proteome:** If an extreme global perturbation (e.g. translation-arrested vs proliferating cells without spike-in normalization) silences half the proteome, `mode_spline_drift_normalize` preflight-locks (Proposition 02.1) and $`I_{0,g}`$ downweights `2`-run fragments in favor of reproducibly quantified proteins; inspect `is_gh_mnar_rescued` and unweighted `p_raw` directly if hunting purely binary `0v2` on/off candidates.
2. **Do Not Substitute Unshrunk Individual-Protein $`S_{\text{pool},g}^{-2}`$ or $`S_{\text{pool},g}^2`$ into $`I_{0,g}`$:** Individual-protein arm-blind variance $`S_{\text{pool},g}^2`$ couples with contrast effect $`\Delta_g^2`$ under $`H_1`$ and with moderated-$`t`$ tails under $`H_0`$; always use the capped monotone PAVA baseline scale $`\sigma_{0,g}^2 = \hat{v}_{0,\text{blind}}(\bar{Y}_{g,O_g})`$.

---

## Spec 07.4: CR2-Studentized / $`t`$-Tilted Empirical-Likelihood Saddlepoint (`EL-SPA-CR2`) for Medium-$`H`$ Clusters ($`H = 12..30`$, Survival KIRC & BRCA)

**Target Modules:** `quickmaffs.exact_inference` (`el_spa_cr2`), `quickmaffs.plugins.survival` (`p_el_spa_ph`, `q_el_spa_ph` in `run_survival_mundlak_frailty_cr2`), `quickmaffs.receipts`

### 07.4.1 Biological Problem and Primary-Data Forensic Diagnosis of TCGA-KIRC ($`H = 20`$)

On `TCGA-KIRC` (`16,192` genes, $`N = 531`$ primary tumors, $`E = 175`$ deaths across $`H = 20`$ TSS hospitals; Receipt 04 Table 6.1), `v3.0` 1-df Mundlak-Frailty CR2 called **`4,608` BH genes** (`[0, 0, 0, 0, 0]` within-TSS null FPs), whereas unstudentized Rademacher sign-flip `spa_signflip_cr2` collapsed to **`143` BH genes**.

Primary-data autopsy of the 20 KIRC TSS sites exposes the exact two-part failure mechanism:
1. **Extreme Hospital Event Skewness:** Four surgical centers (`B0`: $`n=107, E=70`$; `BP`: $`n=142, E=39`$; `CJ`: $`n=70, E=26`$; `CZ`: $`n=40, E=17`$) contribute **`152 / 175 = 86.9%` of all deaths** (`B0` alone contributes **`40.0%`**), while `9 / 20` sites have **`0` deaths** (including `7` singleton sites $`n_h = 1`$ where Mundlak within-site expression $`\tilde{x}_{ih,g}^{\text{W}} \equiv 0`$).
2. **$`H_1`$-Signal Conditioning & Discrete $`4`$-Coin Support Collapse in Rademacher `spa_signflip_cr2`:** `spa_signflip_cr2` conditions on the raw uncentered magnitudes $`|s_{h,g}|`$ as binary Rademacher atoms $`\pm |s_{h,g}|`$ ($`K_{\text{Rad}}(\zeta) = \sum_h \ln\cosh(\zeta s_{h,g})`$). Under $`H_1`$ ($`\beta_g \ne 0`$), `B0`'s huge observed score $`|s_{\text{B0},g}| \approx 0.40 |\hat{\beta}_g|`$ is $`4\times`$ larger than its null standard deviation $`\sqrt{d_{\text{B0},g} V_g}`$; treating $`\pm |s_{\text{B0},g}|`$ as a fixed 50/50 coin toss absorbs $`H_1`$ signal into the null variance and compresses effective cluster count to $`H_{\text{eff}} \approx 4.1`$, stalling `p_spa` around $`10^{-3}`$ above the 16,192-gene BH step-up line.

#### Proposition 07.4.1 (Why Unguarded Owen Empirical Likelihood and Raw $`r^*`$ Anti-Conservatively Explode Under Skewed Leverage at $`H = 15..20`$)

Consider testing $`H_0 : \mathbb{E}[s_h] = 0`$ via unstandardized Owen (1988) Empirical Likelihood $`\Lambda_{\text{EL}} = 2 \sum_{h=1}^H \ln(1 + \hat{\lambda} s_h)`$ with $`\sum_{h=1}^H s_h / (1 + \hat{\lambda} s_h) = 0`$ (or its Barndorff-Nielsen $`r^*`$ adjustment) when cluster variances $`\mathrm{Var}_{H_0}(s_h) = d_h \sigma^2`$ follow the KIRC leverage profile ($`d_1 = 0.40, d_2 = 0.22, d_3 = 0.15, d_4 = 0.10`$, and $`\sum_{h=5}^{20} d_h = 0.13`$ with $`d_h \le 0.03`$). Under Gaussian $`H_0`$, with probability $`2 \times (1/2)^4 = \mathbf{1/8 = 12.5\%}`$ ($`\approx 2,024`$ null genes per genome!), the top 4 sites share the same sign ($`s_1, s_2, s_3, s_4 > 0`$ with $`\sum_{h=1}^4 s_h \sim O(1)`$), while the remaining small sites satisfy $`\min_{h \ge 5} s_h = -m_- \approx -O(\sqrt{0.02}) \ll s_1`$. Enforcing $`\sum_{h=1}^{20} s_h / (1 + \hat{\lambda} s_h) = 0`$ drives $`\hat{\lambda} \uparrow 1 / m_- \gg 1`$ against the convex-hull boundary, causing $`\Lambda_{\text{EL}} \ge 2 \ln(1 + s_1 / m_-) \gg \chi^2_{1, 1-\alpha}`$ and producing catastrophic genome-wide false positives. The same convex-hull / variance underestimation failure afflicts i.i.d. Wang / Jing-Shao-Zhou self-normalized saddlepoints whenever heteroscedastic cluster leverages $`d_h`$ and finite Bell-McCaffrey degrees of freedom $`\nu_{\text{BM}} \ll H - 1`$ are ignored.

### 07.4.2 Exact Mathematical Specification of `EL-SPA-CR2` (`el_spa_cr2`)

`el_spa_cr2` eliminates **both** Rademacher $`H_1`$ support collapse and Owen EL convex-hull explosion by combining (i) $`H_1`$-deleveraged, leverage-standardized symmetric empirical-likelihood cumulants with (ii) an exact 2D Student-$`t_{\nu_{\text{eff}}}`$ double-saddlepoint integral over denominator variance estimation uncertainty.

#### 1. Self-Contained CR2 Leverage Extraction and Optional Cross-Feature Upward-Safe EB Moderation

Given `DonorEvidence` (or raw `(H, G)` arrays) with additive orthogonalized cluster scores $`s_{h,g}`$ ($`\sum_{h=1}^H s_{h,g} = \hat{\theta}_g`$) and non-negative cluster precisions $`w_{h,g} \ge 0`$ ($`\sum_{h=1}^H w_{h,g} = V_{\text{model},g}^{-1} > 0`$; defaulting to uniform $`w_{h,g} = 1`$ across finite clusters if `precision_d is None`):
1. Compute normalized working leverage shares $`d_{h,g} = w_{h,g} / \sum_{h'=1}^H w_{h',g} \in [0, 1)`$, active cluster set $`\mathcal{H}_{+,g} = \{h : d_{h,g} > 10^{-8}\}`$ ($`H_{+,g} = |\mathcal{H}_{+,g}|`$), re-normalized $`d_{h,g} \leftarrow d_{h,g} / \sum_{h' \in \mathcal{H}_{+,g}} d_{h',g}`$, and dominance gate: if $`H_{+,g} < 2`$ or $`\max_{h} d_{h,g} \ge 0.995`$, neutralize to $`p_{\text{EL-SPA},g} = 1.0`$.
2. Compute exact 1-df CR2-deleveraged residuals (accepting optional caller-supplied $`q \times q`$ deleveraged target coordinate `e_cr2`, e.g. `cluster_scores_meb[:, :, 0]` from $`q = 2`$ crossing-hazard survival models so $`2 \times 2`$ $`(I_2 - S_h)^{-1/2}`$ deleveraging is preserved), CR2 variance, and exact $`O(H)`$ 1-df Bell-McCaffrey degrees of freedom (matching $`(B B^\top)_{hh} = d_h`$ and $`(B B^\top)_{hh'} = -m_h m_{h'}`$ for $`h \ne h'`$):

   ```math
   e_{h,g}^{\text{CR2}} = \frac{s_{h,g} - d_{h,g} \hat{\theta}_g}{\sqrt{\max(1.0 - d_{h,g}, \, 10^{-6})}} \quad (h \in \mathcal{H}_{+,g}), \qquad V_{\text{CR2},g} = \sum_{h \in \mathcal{H}_{+,g}} \left(e_{h,g}^{\text{CR2}}\right)^2,
   ```

   ```math
   m_{h,g} = \frac{d_{h,g}}{\sqrt{\max(1.0 - d_{h,g}, \, 10^{-6})}}, \qquad \nu_{\text{BM},g} = \max\!\left(1.0, \; \frac{1}{\sum_{h \in \mathcal{H}_{+,g}} d_{h,g}^2 + \left(\sum_{h \in \mathcal{H}_{+,g}} m_{h,g}^2\right)^2 - \sum_{h \in \mathcal{H}_{+,g}} m_{h,g}^4}\right)
   ```

   *(note: on $`H`$ balanced clusters $`d_h = 1/H`$, $`m_h^2 = 1/[H(H-1)]`$ yields $`\nu_{\text{BM}} = [1/H + 1/(H(H-1))]^{-1} = H - 1`$ identically; on `TCGA-KIRC`, $`\mathrm{median}(\nu_{\text{BM},g}) = 3.37`$).*
3. **Reference Scale $`(V_{\text{ref},g}, \nu_{\text{ref},g})`$ and Scale-Relative Degeneracy Gate:**
   - When caller supplies moderated `(v_post, df_post)` (e.g. `run_survival_mundlak_frailty_cr2` passing `V_post_std[:, 0, 0] / fs_safe^2` and `df_ph_post` from `matrix_eb_cr2`, or Layer 2 `FeatureMathReceipt` replay passing recorded `(se^2, df)`), set $`V_{\text{ref},g} = v_{\text{post},g}`$ and $`\nu_{\text{ref},g} = \text{df}_{\text{post},g}`$.
   - When called standalone on a multi-feature `DonorEvidence` tensor ($`G_{\text{valid}} \ge 20`$, `eb_mode in {"auto", "upward_safe"}`, and $`\mathrm{median}(\nu_{\text{BM}}) < 30`$), fit upward-safe Smyth/Matrix-EB moderation across $`R_g = V_{\text{CR2},g} / V_{\text{model},g}`$ (`matrix_eb_cr2(..., allow_downward=False)` with `nu_cap = 20.0`) to obtain $`(V_{\text{ref},g}, \nu_{\text{ref},g})`$; whenever $`1 \le G_{\text{valid}} < 20`$ or `eb_mode == "none"`, set $`(V_{\text{ref},g}, \nu_{\text{ref},g}) = (V_{\text{CR2},g}, \nu_{\text{BM},g})`$.
   - Enforce scale-relative non-degeneracy: if $`V_{\text{ref},g} \le 10^{-24} V_{\text{model},g}`$ or $`|\hat{\theta}_g| = 0`$, return $`p_{\text{EL-SPA},g} = 1.0`$.

#### 2. Deleveraged Null-Shape Innovations and Exact Gaussian-Rademacher Convolution CGF

Extract standardized, $`H_1`$-free cluster innovations ($`h \in \mathcal{H}_{+,g}`$, when $`V_{\text{CR2},g} > 10^{-24} V_{\text{model},g}`$, else $`\tilde{u}_{h,g} \equiv 1`$):

```math
\tilde{u}_{h,g}^{\text{raw}} = \frac{e_{h,g}^{\text{CR2}}}{\sqrt{d_{h,g} \, V_{\text{CR2},g}}}, \qquad \tilde{u}_{h,g}^{\text{win}} = \mathrm{clip}\!\left(\tilde{u}_{h,g}^{\text{raw}}, \; -c_u, \; +c_u\right), \qquad \tilde{u}_{h,g} = \frac{\tilde{u}_{h,g}^{\text{win}}}{\sqrt{\sum_{j \in \mathcal{H}_{+,g}} d_{j,g} (\tilde{u}_{j,g}^{\text{win}})^2}}
```

(default innovation cap $`c_u = 4.0`$, falling back to $`\tilde{u}_{h,g} \equiv 1`$ if $`\sum_j d_{j,g} (\tilde{u}_{j,g}^{\text{win}})^2 \le 10^{-12}`$). Notice three exact invariants:
- $`\hat{\theta}_g`$ is subtracted inside $`e_{h,g}^{\text{CR2}}`$, so **pure $`H_1`$ mean shift $`s_{h,g} \mapsto s_{h,g} + d_{h,g} \Delta`$ produces `0.0` perturbation of $`\{\tilde{u}_{h,g}\}`$**;
- Boundedness $`|\tilde{u}_{h,g}| < \infty`$ guarantees the symmetrized Rademacher-mixture MGF is entire on $`\mathbb{C}`$ with zero convex-hull boundary singularity;
- $`\sum_{j \in \mathcal{H}_{+,g}} d_{j,g} \tilde{u}_{j,g}^2 \equiv 1`$ guarantees exact unit second cumulant.

Model each independent standardized cluster innovation as the **Gaussian-Rademacher convolution** $`\varepsilon_{h,g} = \sqrt{1 - \lambda_{\text{emp},g}} \, Z_h + \sqrt{\lambda_{\text{emp},g}} \, U_{h,g}`$ ($`Z_h \sim \mathcal{N}(0, 1)`$ independent of symmetric discrete $`U_{h,g} \sim \sum_{j \in \mathcal{H}_{+,g}} \frac{1}{2} d_{j,g} (\delta_{+\tilde{u}_{j,g}} + \delta_{-\tilde{u}_{j,g}})`$) with effective-cluster blend weight $`\lambda_{\text{emp},g} = \mathrm{clip}\!\left(\frac{\nu_{\text{BM},g} - 2.0}{\nu_{\text{BM},g} + 4.0}, \, 0.0, \, 1.0\right)`$. The **exact valid cumulant generating function** of $`Z_g = \sum_{h \in \mathcal{H}_{+,g}} \sqrt{d_{h,g}} \, \varepsilon_{h,g}`$ is:

```math
K_{0,g}(\zeta) = \left(1 - \lambda_{\text{emp},g}\right) \frac{\zeta^2}{2} + \sum_{h \in \mathcal{H}_{+,g}} \ln\!\left(\sum_{j \in \mathcal{H}_{+,g}} d_{j,g} \cosh\!\left(\zeta \sqrt{\lambda_{\text{emp},g} \, d_{h,g}} \, |\tilde{u}_{j,g}|\right)\right)
```

*(unlike a linear combination of log-MGFs, which raises an empirical MGF to fractional power $`\lambda_{\text{emp},g}`$ and fails positive-definiteness at complex zeros of $`\cosh`$, $`K_{0,g}(\zeta)`$ is the exact true CGF of an independent sum of real random variables for every $`\lambda_{\text{emp},g} \in [0, 1]`$!).*

**Overflow-Safe Evaluation of $`(K_{0,g}(\zeta), K'_{0,g}(\zeta), K''_{0,g}(\zeta))`$:** For each $`(h, j)`$, let $`a_{hj} = \zeta \sqrt{\lambda_{\text{emp},g} d_{h,g}} |\tilde{u}_{j,g}| \ge 0`$ and $`m_h = \max_j a_{hj}`$. Evaluate scaled hyperbolic weights $`c_{hj} = \frac{1}{2}(e^{a_{hj} - m_h} + e^{-a_{hj} - m_h}) \in (0, 1]`$ and $`s_{hj} = \frac{1}{2}(e^{a_{hj} - m_h} - e^{-a_{hj} - m_h}) \in [0, 1]`$ (zero `exp` overflow for arbitrarily large $`\zeta \to 10^6`$). With $`Z_h = \sum_j d_{j,g} c_{hj}`$, $`\mu_h = (\sum_j d_{j,g} |\tilde{u}_{j,g}| s_{hj}) / Z_h`$, and $`v_h = \max(0, (\sum_j d_{j,g} \tilde{u}_{j,g}^2 c_{hj})/Z_h - \mu_h^2)`$:

```math
K_{0,g}(\zeta) = (1 - \lambda_{\text{emp},g})\frac{\zeta^2}{2} + \sum_h \left(m_h + \ln Z_h\right), \qquad K'_{0,g}(\zeta) = (1 - \lambda_{\text{emp},g})\zeta + \sum_h \sqrt{\lambda_{\text{emp},g} d_{h,g}} \, \mu_h, \qquad K''_{0,g}(\zeta) = (1 - \lambda_{\text{emp},g}) + \lambda_{\text{emp},g} \sum_h d_{h,g} \, v_h.
```

At $`\zeta = 0`$: $`K_{0,g}(0) = 0`$, $`K'_{0,g}(0) = 0`$, $`K''_{0,g}(0) \equiv 1`$, and $`K''_{0,g}(\zeta) > 0`$ for all $`\zeta \in \mathbb{R}`$ (strict global convexity). Whenever $`\nu_{\text{BM},g} \le 2.0`$ ($`\lambda_{\text{emp},g} \le 10^{-12}`$) or $`\tau_g < 10^{-7}`$, `el_spa_cr2` short-circuits directly to `t_sf_two_sided(tau_g, nu_g)`.

#### 3. Closed-Form 1D Double-Saddlepoint Equation in Log-Scale Coordinates $`\theta_s = \ln s`$

Let $`\tau_g = |\hat{\theta}_g| / \sqrt{V_{\text{ref},g}} \ge 10^{-7}`$ and $`\nu_g = \nu_{\text{ref},g} \ge 1`$. Parameterizing the denominator scale $`s = \sqrt{\chi^2_{\nu_g} / \nu_g} = e^{\theta_s}`$ in unconstrained log-scale $`\theta_s = \ln s \in \mathbb{R}`$ (where the exact log-chi-square density is $`\propto \exp[-\frac{\nu_g}{2}(e^{2\theta_s} - 1 - 2\theta_s)] \, d\theta_s`$ with unit Lebesgue Jacobian!) yields the 2D double-saddlepoint exponent:

```math
\Phi_g(\zeta, \theta_s) = \zeta \tau_g e^{\theta_s} - K_{0,g}(\zeta) + \frac{\nu_g}{2}\left(e^{2\theta_s} - 1 - 2\theta_s\right), \qquad \zeta \ge 0, \; \theta_s \in \mathbb{R}.
```

Setting $`\partial_{\theta_s} \Phi_g = \zeta \tau_g s + \nu_g(s^2 - 1) = 0`$ ($`s = e^{\theta_s} > 0`$) solves $`\hat{s}(\zeta)`$ analytically:

```math
\hat{s}(\zeta) = \frac{2 \nu_g}{\tau_g \zeta + \sqrt{(\tau_g \zeta)^2 + 4 \nu_g^2}} \in (0, 1], \qquad \hat{s}'(\zeta) = -\frac{\tau_g \, \hat{s}(\zeta)}{\sqrt{(\tau_g \zeta)^2 + 4 \nu_g^2}} < 0.
```

Substituting $`\hat{s}(\zeta)`$ into $`\partial_\zeta \Phi_g = 0`$ reduces the 2D saddlepoint to a **single strictly increasing 1D root equation**:

```math
g_g(\zeta) := K'_{0,g}(\zeta) - \tau_g \, \hat{s}(\zeta) = 0, \qquad g'_g(\zeta) = K''_{0,g}(\zeta) - \tau_g \, \hat{s}'(\zeta) > 0.
```

Starting from the exact Gaussian root $`\zeta^{(0)} = \tau_g \hat{s}_{\text{Gauss},g}`$ ($`\hat{s}_{\text{Gauss},g} = \sqrt{\nu_g / (\nu_g + \tau_g^2)}`$), safeguarded Newton-bisection converges quadratically in $`4`$ to $`7`$ steps to $`|g_g(\hat{\zeta}_g)| \le 10^{-12} \max(1, \tau_g \hat{s}(\hat{\zeta}_g))`$.

At $`(\hat{\zeta}_g, \hat{\theta}_{s,g} = \ln \hat{s}_g)`$ (using $`\hat{\zeta}_g \tau_g \hat{s}_g = \nu_g(1 - \hat{s}_g^2)`$ so $`\partial^2_{\theta_s \theta_s} \Phi_g = \hat{\zeta}_g \tau_g \hat{s}_g + 2\nu_g \hat{s}_g^2 = \nu_g(1 + \hat{s}_g^2)`$), the exact $`(\zeta, \theta_s)`$ Hessian determinant ratio, Barndorff-Nielsen signed root, and **Sub-Gaussian-Protected Student-$`t_{\nu_g}`$ Quantile Map** are:

```math
D_{\text{emp},g} = \hat{s}_g^2 \left[K''_{0,g}(\hat{\zeta}_g) \, \nu_g \left(1 + \frac{1}{\hat{s}_g^2}\right) + \tau_g^2\right], \qquad D_{\text{Gauss},g} = 2 \, \hat{s}_{\text{Gauss},g}^2 \left(\nu_g + \tau_g^2\right) = 2 \nu_g, \qquad w_{\text{Gauss},g} = \sqrt{\nu_g \mathrm{log1p}\!\left(\frac{\tau_g^2}{\nu_g}\right)},
```

```math
R_g^* = \max\!\left(0.0, \; \hat{\zeta}_g \tau_g \hat{s}_g - K_{0,g}(\hat{\zeta}_g) + \frac{\nu_g}{2}\left(\hat{s}_g^2 - 1 - 2\ln\hat{s}_g\right)\right), \qquad w_g^* = \sqrt{2 R_g^*}, \qquad u_{\text{rel},g} = \frac{\hat{\zeta}_g}{\zeta^{(0)}} \sqrt{\frac{D_{\text{emp},g}}{D_{\text{Gauss},g}}},
```

```math
w_{\text{raw},g} = \begin{cases} w_g^* & w_g^* \le 0.25, \\ \max\!\left(0.0, \; w_g^* + \dfrac{\ln\max\!\left(u_{\text{rel},g} \, w_{\text{Gauss},g} / w_g^*, \, 10^{-6}\right)}{\max(w_g^*, \, 1.0)}\right) & w_g^* > 0.25, \end{cases} \qquad w_{\text{adj},g} = \min\!\left(w_{\text{raw},g}, \; w_{\text{Gauss},g}\right).
```

When $`w_{\text{adj},g} = w_{\text{Gauss},g}`$, return $`p_{\text{EL-SPA},g} = \texttt{t\_sf\_two\_sided}(\tau_g, \nu_g)`$ directly (exact for arbitrarily large $`\tau_g \to 10^{150}`$ without `700.0` exponent clamping); otherwise map $`\eta_g = w_{\text{adj},g}^2 / \nu_g`$ via $`\tau_{\text{eq},g} = \sqrt{\nu_g \mathrm{expm1}(\eta_g)}`$ ($`\eta_g \le 700`$) or $`\sqrt{\nu_g} \exp(\frac{1}{2}\min(\eta_g, 1400))`$ ($`\eta_g > 700`$) to $`p_{\text{EL-SPA},g} = \texttt{t\_sf\_two\_sided}(\tau_{\text{eq},g}, \nu_g)`$. Notice the dual finite-sample safety of $`w_{\text{adj},g} = \min(w_{\text{raw},g}, w_{\text{Gauss},g})`$: finite-$`H`$ bounded empirical support can never make $`p_{\text{EL-SPA},g}`$ anti-conservatively smaller than Student-$`t_{\nu_g}`$ under Gaussian $`H_0`$, while super-Gaussian heavy-tailed hospital innovations ($`K_{0,g}(\hat{\zeta}_g) > \frac{1}{2}\hat{\zeta}_g^2`$) automatically satisfy $`w_{\text{raw},g} < w_{\text{Gauss},g}`$ and receive heavier conservative tails!

**Theorem 07.4.2 (Exact Student-$`t_{\nu}`$ Gaussian Consistency, Scale Invariance, and TCGA-KIRC Prototype Verification):**
1. *Exact `0`-ulp Student-$`t_\nu`$ Reduction in Gaussian Limit:* Whenever $`K_{0,g}(\zeta) = \frac{1}{2}\zeta^2`$ (including $`\lambda_{\text{emp},g} = 0`$ at $`\nu_{\text{BM},g} \le 2`$), $`\hat{\zeta}_g = \zeta^{(0)}`$, $`\hat{s}_g = \hat{s}_{\text{Gauss},g}`$, $`D_{\text{emp},g} = D_{\text{Gauss},g} = 2\nu_g`$, $`w_g^* = w_{\text{Gauss},g}`$, $`u_{\text{rel},g} = 1`$, and $`w_{\text{adj},g} = w_{\text{Gauss},g}`$, so $`p_{\text{EL-SPA},g}`$ coincides to `0` ulp with `t_sf_two_sided(tau_g, nu_g)` across the entire IEEE-754 `float64` domain.
2. *Strict Unit-Rescaling Invariance:* Under $`(s_{h,g}, w_{h,g}, V_{\text{ref},g}) \mapsto (\alpha s_{h,g}, \alpha^{-2} w_{h,g}, \alpha^2 V_{\text{ref},g})`$ for any $`\alpha \ne 0`$, $`d_{h,g}`$, $`\tilde{u}_{h,g}`$, $`\tau_g`$, $`\nu_g`$, and $`p_{\text{EL-SPA},g}`$ are strictly invariant.
3. *Live Prototype Verification on Held-Out `TCGA-KIRC` ($`H = 20`$):* Evaluated directly via zero-SciPy prototype on staged `TCGA-KIRC` (`16,192` protein-coding genes, $`N = 531, E = 175, H = 20`$ TSS, $`\mathrm{median}(\nu_{\text{BM},g}) = 3.37, \mathrm{median}(\lambda_{\text{emp},g}) = 0.186`$), `el_spa_cr2` recovers **`4,604` BH discoveries** at `FDR <= 0.05` (`4,615` without the $`w_{\text{Gauss},g}`$ sub-Gaussian cap; `32.2x` increase over `v3.0` `spa_signflip_cr2`'s `143` hits) while achieving **`[0, 0, 0, 0, 0]` BH false positives** across all 5 locked within-TSS outcome permutation nulls (`seed = 301`, both capped and uncapped).

### 07.4.3 When NOT to Trust This (Failure Modes & Guards)

1. **Very Small Cluster Counts ($`H \le 10`$ Balanced Clusters Without EB Prior):** When $`H \le 12`$ and leverages are well balanced ($`H_{\text{eff}} \ge 0.7 H`$), exact Gray-code `exact_signflip_cr2` ($`H \le 18`$, exact finite-sample randomization without parametric $`\chi^2_\nu`$ variance approximation) remains the gold standard for strict distribution-free randomization tests. `el_spa_cr2` is specifically designed for medium-$`H`$ imbalanced cluster regimes ($`H = 12..40`$, or leverage-skewed hospital cohorts) where discrete Rademacher conditioning suffers support collapse.
2. **Single-Cluster Dominance ($`\max_h d_{h,g} \ge 0.995`$ or $`H_{+,g} < 2`$):** No multi-cluster inference is identifiable when one site carries $`\ge 99.5\%`$ of precision; `el_spa_cr2` returns $`p = 1.0`$.

---

## Spec 07.5: Hierarchical Guide-Clustered Causal Perturb-seq CR2 (`run_perturb_v4_cr2`) and CellGemma Closed-Loop Bridge

**Target Module:** `quickmaffs.plugins.perturb` (`run_perturb_v4_cr2`, `test_cellgemma_concordance_cr2`, `generate_perturb_feature_receipt`)

### 07.5.1 Biological Problem and Motivation

Pooled single-cell CRISPR Perturb-seq screens (CRISPRi, CRISPRa, CRISPRko across $`K_T = 3`$ to $`6`$ target sgRNAs and $`K_C = 10`$ to $`100`$ non-targeting / safe-harbor control sgRNAs, often transduced across $`D \ge 2`$ biological donors) face three unresolved statistical challenges beyond `v3.0` `run_perturb_cr2`:
1. **Active Off-Target / Dead-Guide Robustness Without $`H_0`$ Variance Collapse:** `run_perturb_cr2` flags rogue off-target guides via post-hoc LOGO (`off_target_outlier_flag`), but still estimates `lfc_log2` and `p_comp` from unweighted guide clusters: one potent seed-sequence off-target sgRNA (`+4.0 log2FC` while 3 sibling guides sit at `0.0`) can either forge a false hit (under EB variance shrinkage) or, conversely, one non-cutting dead sgRNA (`0.0` while 3 active guides sit at `+1.8`) inflates guide variance and kills true on-target power. However, naive M-estimation across $`K_T = 3..4`$ target guides using target-only MAD scale catastrophically inflates false positives under $`H_0`$ whenever $`2`$ of $`3`$ random null guides happen to fall close together!
2. **Missing Exact Randomization & Layer 2 Auditability:** `run_perturb_cr2` lacks `DonorEvidence` / guide-ledger export, exact two-arm guide permutation (`exact_perm_2arm_cr2` / `el_spa_cr2`), and `FeatureMathReceipt` replay.
3. **Uncalibrated Foundation-Model (`CellGemma`) Perturbation Comparisons:** Comparing Perturb-seq fold-change vectors $`\hat{\boldsymbol{\Delta}} \in \mathbb{R}^G`$ against `CellGemma` in-silico perturbation predictions via gene-level Pearson correlation treats $`G = 5,000`$ co-regulated genes as independent observations (inflating $`z`$-scores by $`5\times`$ to $`15\times`$) and confounds generic lentiviral/Cas9 cutting stress with target-specific transcriptional concordance.

### 07.5.2 Exact Mathematical Specification

#### 1. Hierarchical Guide-Donor Design Reduction and Guide-Level Adjusted Effects

Partition kept cells $`i \in \{1, \dots, N_{\text{sub}}\}`$ into target guides $`\mathcal{G}_T^{\text{raw}}`$ and disjoint negative-control guides $`\mathcal{G}_C^{\text{raw}}`$ (any guide appearing in both masks raises `ValueError`, dropping empty donors beforehand so $`D \ge 1`$ counts non-empty donors), and classify the bipartite `(guide, donor)` topology into one of two exhaustive, mutually exclusive identifiability regimes ($`K = K_T + K_C`$, $`\mathcal{G}_T = \{1, \dots, K_T\}`$, $`\mathcal{G}_C = \{K_T + 1, \dots, K\}`$, enforcing $`K_T \ge 2`$ and $`K_C \ge 2`$, else `testable = False, p = 1.0` with `UserWarning`):
- **Within-Donor Identified Guide Regime** ($`D = 1`$, or at least one donor receives **both** target and control cells): The independent cluster unit is **guide** $`k \in \{1, \dots, K\}`$. Include all $`D - 1`$ global centered donor fixed-effect indicators alongside cell covariates $`Z`$ in the orthonormal nuisance basis $`Q_0 \in \mathbb{R}^{N_{\text{sub}} \times r_0}`$ (which automatically projects any uncrossed single-arm donor block to zero contrast, preventing donor confounding from leaking into perturbation calls, while verifying $`\|(I - Q_0 Q_0^\top)\mathbf{t}\|_2 > 10^{-8} \|\mathbf{t} - \bar{t}\mathbf{1}\|_2`$). Fit the base cell-CSR / Huber-NB GLM (`fit_singlecell_cr2`) adjusting for $`Q_0`$, and extract donor-orthogonalized $`\log_2`$-scale guide profiles $`\hat{\delta}_{k,g}`$ via two-way additive guide + donor WLS on active within-donor `(guide, donor)` `dispersion_unbiased_size_factors` pseudobulks (solved via Schur complement on the $`D \times D`$ reduced donor system in $`O(\text{nnz}_{\text{gd}} + D^3 + G(\text{nnz}_{\text{gd}} + D^2))`$ time).
- **Strictly Donor-Nested Regime** ($`D \ge 2`$ and **every** donor receives exclusively target cells or exclusively control cells, including $`1`$-guide-per-donor $`D = K`$): Donor fixed effects are collinear with treatment arm and MUST NOT be included in $`Q_0`$; the independent experimental unit for CR2, M-estimation ($`K_T \equiv D_T \ge 2, K_C \equiv D_C \ge 2`$), `DonorEvidence`, and `exact_perm_2arm_cr2` is the **biological donor** $`k \equiv d \in \{1, \dots, D\}`$.

To guarantee that **no single ultra-deep cluster can ever hold $`\ge 50\%`$ of an arm's total precision weight** for $`K_A \ge 3`$ (preserving the exact $`\lceil K_A / 2 \rceil`$-unit breakdown point of weighted M-estimation even on $`(1, 1, 100)`$ cell-count skews), project per-arm normalized weights $`\tilde{p}_{k,g} = \omega_{0,kg}^{\text{raw}} / \sum_{k' \in \mathcal{G}_A} \omega_{0,k'g}^{\text{raw}}`$ onto the simplex cap $`\tilde{p}_{k,g} \le p_{\max}(K_A) := \min(0.45, \, 2.0 / K_A)`$ ($`K_A \ge 3`$; $`p_{\max}(2) = 0.75`$) via $`O(K_A)`$ water-filling and set $`\omega_{0,kg} = K_A \tilde{p}_{k,g}`$ ($`\sum_{k=1}^K \omega_{0,kg} = K`$, centering $`\hat{\delta}_{k,g}`$ so weighted control-arm mean is $`0`$).

#### 2. Control-Anchored Symmetric Huber / Tukey Bisquare Off-Target Guide Downweighting

**Proposition 07.5.1 ($`K_T \ge 3`$ Identifiability Threshold for Off-Target Guide Downweighting):**
With $`K_T = 2`$ target units $`(\hat{\delta}_{1,g}, \hat{\delta}_{2,g}) = (0, \Delta)`$ ($`\Delta \ne 0`$), an on-target perturbation with one non-cutting guide ($`\mu_T = \Delta`$) and a null perturbation with one off-target guide ($`\mu_T = 0`$) are observationally equivalent up to permutation. Therefore, automatic target-unit downweighting engages **strictly when $`K_T \ge 3`$** (majority consensus of $`\ge 2`$ units, strictly guaranteed by the $`\le 0.45`$ arm-share simplex cap above); whenever $`K_T = 2`$, target weights remain $`w_{k,g} \equiv 1.0`$ (standard unweighted CR2 + `off_target_outlier_flag` discordance audit).

For **all** valid designs ($`K_T \ge 2, K_C \ge 2`$), compute the **Non-Collapsing EB-Moderated Control Scale $`\tilde{\sigma}_{C,g}^2`$**:
Compute control-arm dispersion $`s^2_{C,g} = \frac{1}{K_C - 1} \sum_{k \in \mathcal{G}_C} \omega_{0,kg} (\hat{\delta}_{k,g} - \bar{\delta}_{C,g})^2`$ ($`\text{df}_C = K_C - 1 \ge 1`$; if $`K_C \le 3`$, pool raw control sum-of-squares with $`0.25 \times`$ median cohort variance floor before EB) and apply upward-safe Smyth (2004) Empirical Bayes across all testable genes $`g = 1, \dots, G`$ (`_smyth_eb_parameters_pure`, prior $`(d_{0,C}, s_{0,C}^2)`$) to obtain:

```math
\tilde{\sigma}_{C,g}^2 = \max\!\left(s^2_{C,g}, \; \frac{(K_C - 1) s^2_{C,g} + d_{0,C} s_{0,C}^2}{K_C - 1 + d_{0,C}}\right), \qquad \text{df}_{\text{bg},g} = (K_C - 1) + \min(d_{0,C}, 20.0), \qquad \tilde{\sigma}_{k,g} = \frac{\tilde{\sigma}_{C,g}}{\sqrt{\omega_{0,kg}}}.
```

Because $`\tilde{\sigma}_{C,g}`$ is anchored to the $`K_C`$ negative-control units + genome-wide EB prior (never to the sample MAD of $`K_T = 3`$ target guides alone), $`\tilde{\sigma}_{C,g}`$ **cannot collapse toward zero** when $`2`$ of $`3`$ null target guides happen to coincide by chance.

When $`K_T \ge 3`$ and `robust_guides in {"tukey", "huber"}` (default `"tukey"`, $`c_T = 4.685`$; or `"huber"`, $`c_H = 2.0`$):
1. **Symmetric Both-Arms Unit M-Estimation:**
   On **each** arm $`A \in \{T, C\}`$ independently (initialized from the $`\omega_{0,kg}`$-weighted arm median $`\hat{\mu}_{A,g}^{(0)}`$), run $`12`$ IRLS steps solving:

   ```math
   \sum_{k \in \mathcal{G}_A} \omega_{0,kg} \, w_\psi\!\left(u_{k,g}\right) \left(\hat{\delta}_{k,g} - \hat{\mu}_{A,g}\right) = 0, \qquad u_{k,g} = \frac{\hat{\delta}_{k,g} - \hat{\mu}_{A,g}}{\max(\tilde{\sigma}_{k,g}, 10^{-8})},
   ```

   with weight function:

   ```math
   w_{\text{Tukey}}(u; c_T) = \max\!\left(0.0, \; 1 - \left(\frac{u}{c_T}\right)^2\right)^2 \quad (c_T = 4.685), \qquad w_{\text{Huber}}(u; c_H) = \min\!\left(1.0, \; \frac{c_H}{\max(|u|, 10^{-12})}\right) \quad (c_H = 2.0)
   ```

   (safeguard: if $`\sum_{k \in \mathcal{G}_A} \omega_{0,kg} w_\psi(u_{k,g}) < 0.25 \sum_{k \in \mathcal{G}_A} \omega_{0,kg}`$, e.g. 3 widely scattered discordant guides with no majority cluster, revert arm $`A`$ smoothly to `w_Huber(u; 2.0)` so total weight never vanishes). The robust causal perturbation effect is $`\hat{\Delta}_{\text{M},g} = \hat{\mu}_{T,g} - \hat{\mu}_{C,g}`$.
2. **Upward-Safe Street-Carroll-Ruppert M-Sandwich Variance Floor (Strict $`H_0`$ Calibration Proof):**
   Let $`\psi(u) = u \, w_\psi(u)`$, $`\psi'(u) = \frac{d\psi}{du}`$, and let $`(\bar{\kappa}_1, \bar{\kappa}_2) = (\mathbb{E}[\psi'(Z)], \mathbb{E}[\psi(Z)^2])`$ under $`Z \sim \mathcal{N}(0, 1)`$ (exact verified Gaussian constants: $`\bar{\kappa}_1 = 0.7578, \bar{\kappa}_2 = 0.6044, \bar{\kappa}_2 / \bar{\kappa}_1^2 = \mathbf{1.0526}`$ for Tukey $`c_T = 4.685`$; $`\bar{\kappa}_1 = 0.9545, \bar{\kappa}_2 = 0.9205, \bar{\kappa}_2 / \bar{\kappa}_1^2 = \mathbf{1.0104}`$ for Huber $`c_H = 2.0`$). Define arm empirical M-sandwich variance and the control-anchored variance floor ($`\Omega_{A,g} = \sum_{k \in \mathcal{G}_A} \omega_{0,kg}`$):

   ```math
   V_{A,g}^{\text{emp}} = \frac{K_A}{K_A - 1} \frac{\sum_{k \in \mathcal{G}_A} \omega_{0,kg}^2 \tilde{\sigma}_{k,g}^2 \, \psi(u_{k,g})^2}{\left[\max\!\left(\sum_{k \in \mathcal{G}_A} \omega_{0,kg} \max(\psi'(u_{k,g}), 0), \; 0.5 \, \bar{\kappa}_1 \Omega_{A,g}\right)\right]^2},
   ```

   ```math
   V_{\text{M},g} = \max\!\left(V_{T,g}^{\text{emp}} + V_{C,g}^{\text{emp}}, \; \frac{\bar{\kappa}_2}{\bar{\kappa}_1^2} \, \tilde{\sigma}_{C,g}^2 \left(\frac{1}{\Omega_{T,g}} + \frac{1}{\Omega_{C,g}}\right)\right) + \gamma_{\text{scale}}^2,
   ```

   with conservative Satterthwaite degrees of freedom $`\nu_{\text{M},g} = \min(\text{df}_{\text{CR2,base},g} + \min(d_{0,C}, 10.0), \, \text{df}_{\text{bg},g})`$ when the floor binds and two-arm Welch-Satterthwaite $`\text{df}_{\text{emp},g} = (V_{T,g}^{\text{emp}} + V_{C,g}^{\text{emp}})^2 / [(V_{T,g}^{\text{emp}})^2 / (K_T - 1) + (V_{C,g}^{\text{emp}})^2 / (K_C - 1)] \ge \max(1.0, \min(K_T - 1, K_C - 1))`$ when $`V_{T,g}^{\text{emp}} + V_{C,g}^{\text{emp}}`$ exceeds the floor, yielding $`t_{\text{M},g} = \hat{\Delta}_{\text{M},g} / \sqrt{V_{\text{M},g}}`$ and $`p_{\text{M},g} = 2 T_{\nu_{\text{M},g}}(-|t_{\text{M},g}|)`$.
3. **Vectorized LOGO Consensus Guard & Guide-Level Randomization (`DonorEvidence`):**
   Compute all $`K_T`$ leave-one-target-unit-out estimates $`\hat{\Delta}_{\text{M},g}^{(-k)}`$ ($`k \in \mathcal{G}_T`$). Whenever $`\min_{k \in \mathcal{G}_T} (\mathrm{sign}(\hat{\Delta}_{\text{M},g}) \hat{\Delta}_{\text{M},g}^{(-k)}) \le 0.25 |\hat{\Delta}_{\text{M},g}|`$ on an apparent effect, flag `off_target_outlier_flag[g] = True`. Export a `(K, G)` `DonorEvidence` tensor (`design_type="two_arm"`, `arm_labels = [1]*K_T + [0]*K_C`, modality `"perturb_seq"`, storing arm-label-blind pooled-MAD Huber-bounded unit profiles $`\tilde{\delta}_{k,g}`$ so `exact_perm_2arm_cr2` is strictly $`\mathfrak{S}_K`$-equivariant across all $`\binom{K_T + K_C}{K_T}`$ two-arm permutations; when dispatching `el_spa_cr2` for $`K > 20`$, form additive signed scores $`s_{k,g} = (+\tilde{w}_{k,g}/\sum_{j\in\mathcal{G}_T}\tilde{w}_{j,g})\hat{\delta}_{k,g}`$ on $`\mathcal{G}_T`$ and $`(-\tilde{w}_{k,g}/\sum_{j\in\mathcal{G}_C}\tilde{w}_{j,g})\hat{\delta}_{k,g}`$ on $`\mathcal{G}_C`$ satisfying $`\sum_{k=1}^K s_{k,g} = \hat{\Delta}_{\text{M},g}`$) and `generate_perturb_feature_receipt`.

#### 3. Calibrated `CellGemma` Closed-Loop Concordance Bridge (`test_cellgemma_concordance_cr2`)

Given an observed `run_perturb_v4_cr2` fit across $`K_T`$ target units and $`K_C`$ paired negative-control units, and a predicted perturbation $`\log_2\text{FC}`$ vector $`\mathbf{p}^{\text{CG}} \in \mathbb{R}^G`$ from `CellGemma`:
1. **Hard External Provenance Gate:** Enforce `prediction_provenance in {"cellgemma_zero_shot", "foundation_frozen", "external_cohort"}` (raising `ValueError` on `"in_sample"`, `"unsplit"`, or `None`, preventing circular evaluation leakage; Receipt 06 Section 2.1).
2. **Strictly Arm-Label-Invariant Gene Scale $`\tilde{\sigma}_{\text{pool},g}`$ and Collapse onto Independent Unit Scores $`S_k`$:**
   Restrict to testable genes $`g \in \mathcal{E}`$ ($`|\mathcal{E}| \ge 10`$, optionally pre-filtered strictly by `|p_g^{CG}| >= min_pred_lfc` using **only** frozen `CellGemma` predictions, never observed $`p`$-values). Notice that scaling genes by control-only $`\tilde{\sigma}_{C,g}`$ would couple the projection weights $`\mathbf{w}_{\text{CG}}`$ to the observed control/target split and break exact finite-sample permutation exchangeability on unbalanced heteroscedastic screens! Instead, compute the **strictly arm-label-blind pooled scale** across the unordered multiset of all $`K = K_T + K_C`$ units:

   ```math
   \tilde{s}_{\text{pool},g} = 1.4826 \cdot \mathrm{median}_{1 \le k \le K} \left|\hat{\delta}_{k,g} - \mathrm{median}_{1 \le k' \le K} \hat{\delta}_{k',g}\right|, \qquad \tilde{\sigma}_{\text{pool},g} = \sqrt{\max\!\left(\tilde{s}_{\text{pool},g}^2, \; \frac{(K - 1)\tilde{s}_{\text{pool},g}^2 + d_{0,\text{pool}} s_{0,\text{pool}}^2}{K - 1 + d_{0,\text{pool}}}, \; 10^{-8}\right)}
   ```

   (moderated across $`g \in \mathcal{E}`$ via upward-safe Smyth EB prior $`(d_{0,\text{pool}}, s_{0,\text{pool}}^2)`$; because $`K_T < K / 2`$ on typical screens, 50%-breakdown MAD resists $`H_1`$ inflation while remaining **`0`-ulp invariant under all $`K!`$ unit permutations**!). Center $`\tilde{p}_g = p_g^{\text{CG}} - \bar{p}_{\mathcal{E}}^{\text{CG}}`$ (requiring $`\|\tilde{\mathbf{p}}\|_2 > 10^{-10}`$) and form the permutation-invariant projection weights and independent unit scores:

   ```math
   w_{\text{CG},g} = \frac{\tilde{p}_g / \tilde{\sigma}_{\text{pool},g}}{\sqrt{\sum_{g' \in \mathcal{E}} \left(\tilde{p}_{g'} / \tilde{\sigma}_{\text{pool},g'}\right)^2}} \quad \left(\sum_{g \in \mathcal{E}} w_{\text{CG},g}^2 = 1\right), \qquad S_k = \sum_{g \in \mathcal{E}} w_{\text{CG},g} \, \frac{\hat{\delta}_{k,g}}{\tilde{\sigma}_{\text{pool},g}} \quad (k = 1, \dots, K).
   ```

3. **Paired-Control Contrast, Exact Two-Arm Permutation, and Mutually Exclusive Calibration Decision Tree:**
   - **Linearly Commuting Concordance Contrast:** Define $`\hat{\Theta}_{\text{CG}} = \bar{S}_T - \bar{S}_C = \frac{1}{K_T}\sum_{k \in \mathcal{G}_T} S_k - \frac{1}{K_C}\sum_{k \in \mathcal{G}_C} S_k`$ (matching the exact difference-in-means statistic inside `exact_perm_2arm_cr2(S, arm_labels)` and commuting identically with gene-level $`\bar{\Delta}_g = \bar{\delta}_{T,g} - \bar{\delta}_{C,g}`$; also report M-robust `theta_cg_robust` separately for rogue-guide diagnostics), with two-arm Welch-Satterthwaite variance $`V_{\Theta,\text{CG}} = s_{S,T}^2 / K_T + s_{S,C}^2 / K_C`$, df $`\nu_{\text{CG}}`$, parametric $`p_{\text{CG,cr2}}`$, and **exact finite-sample two-arm permutation $`p`$-value** $`p_{\text{CG,exact}}`$ (`p_CG = p_CG,exact` when $`\binom{K}{K_T} \le \text{max\_perms}`$, else `p_CG,cr2`).
   - **Magnitude Calibration Slope & Mutually Exclusive Classification:** Define $`\hat{\beta}_{\text{cal}} = \frac{\sum_{g \in \mathcal{E}} (\tilde{p}_g / \tilde{\sigma}_{\text{pool},g})(\bar{\Delta}_g / \tilde{\sigma}_{\text{pool},g})}{\sum_{g \in \mathcal{E}} (\tilde{p}_g / \tilde{\sigma}_{\text{pool},g})^2} \equiv \frac{\hat{\Theta}_{\text{CG}}}{\|\tilde{\mathbf{p}} / \tilde{\boldsymbol{\sigma}}_{\text{pool}}\|_2}`$ with $`\text{SE}(\hat{\beta}_{\text{cal}}) = \sqrt{V_{\Theta,\text{CG}}} / \|\tilde{\mathbf{p}} / \tilde{\boldsymbol{\sigma}}_{\text{pool}}\|_2`$ and $`p_{\text{cal}} = 2 T_{\nu_{\text{CG}}}(-|\hat{\beta}_{\text{cal}} - 1| / \text{SE}(\hat{\beta}_{\text{cal}}))`$, classifying via strict sequential predicates: (i) if $`p_{\text{CG}} > \alpha`$ or $`\hat{\Theta}_{\text{CG}} = 0`$: `"null_unconfirmed"`; (ii) else if $`\hat{\Theta}_{\text{CG}} < 0`$: `"discordant_opposite"`; (iii) else if $`p_{\text{cal}} > \alpha`$: `"concordant_calibrated"`; (iv) else if $`\hat{\beta}_{\text{cal}} < 1`$: `"concordant_attenuated"`; (v) else: `"concordant_amplified"`.

**Theorem 07.5.2 (Exact Finite-Sample Exchangeability and Immunity to Arbitrary $`G \times G`$ Gene Co-Expression & Cas9 Cutting Stress):**
Let $`\hat{\boldsymbol{\delta}}_k = \boldsymbol{\mu}_{\text{stress}} + \mathbb{I}(k \in \mathcal{G}_T) \boldsymbol{\Delta}_{\text{true}} + \boldsymbol{\varepsilon}_k`$ where $`\{\boldsymbol{\varepsilon}_k\}_{k=1}^K`$ are exchangeable across units with **arbitrary positive semidefinite $`G \times G`$ gene-gene covariance $`\Sigma_{\text{gene}}`$** (e.g. rank-10 ribosomal/cell-cycle co-expression blocks, arbitrary genewise heteroscedasticity) and arbitrary shared lentiviral/Cas9 cutting stress $`\boldsymbol{\mu}_{\text{stress}} \in \mathbb{R}^G`$. Under $`H_0 : \boldsymbol{\Delta}_{\text{true}} = \mathbf{0}`$, because $`\tilde{\boldsymbol{\sigma}}_{\text{pool}}`$ and $`\mathbf{w}_{\text{CG}}`$ are symmetric functions of $`\{\hat{\boldsymbol{\delta}}_1, \dots, \hat{\boldsymbol{\delta}}_K\}`$ invariant to every $`\pi \in \mathfrak{S}_K`$ while $`\boldsymbol{\mu}_{\text{stress}}`$ cancels identically in $`\bar{S}_T - \bar{S}_C`$, $`\{S_k\}_{k=1}^K`$ remain **strictly exchangeable** across all $`\binom{K}{K_T}`$ arm assignments, guaranteeing $`\mathbb{P}_{H_0}(p_{\text{CG,exact}} \le \alpha) \le \alpha`$ **for all finite $`K_T, K_C \ge 2`$ and all $`\Sigma_{\text{gene}} \succeq 0`$**.

### 07.5.3 When NOT to Trust This (Failure Modes & Guards)

1. **$`K_T = 2`$ Target Guides With One Rogue Off-Target Guide:** By Proposition 07.5.1, 1-of-2 outlier downweighting is unidentifiable; inspect `off_target_outlier_flag` and require `guide_concordance == 1.0` (`logo_min_lfc_log2` concordant) before claiming causal target attribution on 2-guide libraries.
2. **High-MOI Multi-Guide Cells Without Co-Assignment Adjustment:** In high-MOI screens where single cells carry 3 to 5 sgRNAs simultaneously, passing `target_mask` vs `control_mask` without adjusting for co-transduced background guides in `covariates` can leak bystander perturbations if MOI differs across guides.
3. **Target Gene Knockdown Self-Inclusion in `CellGemma` Concordance:** Exclude the CRISPR-targeted gene itself (`exclude_target_gene=True`, default when `target_gene` is named) from $`\mathcal{E}`$ so trivial cis-knockdown of the target transcript cannot mask complete trans-regulatory failure of the predicted downstream network!

---

## Spec 07.6: Donor-Replicated Spatial Ligand-Receptor Niche Co-Gradient Test (`run_spatial_lr_niche_cr2`)

**Target Module:** `quickmaffs.plugins.spatial` (`build_paracrine_ring_operator`, `build_lr_product_matern32_spectral_basis`, `run_spatial_lr_niche_cr2`, `generate_spatial_lr_receipt`)

### 07.6.1 Biological Problem and Motivation

Existing spatial ligand-receptor (L-R) tools (`CellChat-spatial`, `COMMOT`, `SpaTalk`) score candidate pairs $`p = (L, R)`$ on a single tissue slide via spot-level products $`Y_{i,L} Y_{i,R}`$ or uncalibrated spatial permutations, suffering four severe false-positive mechanisms:
1. **Autocrine / Same-Spot Capture-Efficiency Coupling:** Within a `55 um` Visium spot $`i`$ (1 to 10 cells), unmodeled variations in cell density, RNA integrity, and permeabilization induce positive within-spot correlation $`\mathrm{Cov}(z_{i,L}^{(0)}, z_{i,R}^{(0)}) > 0`$, making $`z_{i,L}^{(0)} z_{i,R}^{(0)}`$ correlate strongly with tissue cellularity compartments even for non-interacting gene pairs.
2. **Single-Gene Marginal Gradient Leakage:** If Ligand $`L`$ has a strong niche gradient ($`\beta_L = 5.0`$) while Receptor $`R`$ is uncoupled random Matern noise ($`\beta_R = 0`$), or if two unrelated laminar markers (`SNAP25` and `PCP4`) both vary macroscopically with cortical depth without local cell-to-neighbor paracrine coupling, raw product scores confound marginal macro-anatomy with paracrine L-R signaling.
3. **Product-GRF Spatial Autocorrelation Mismatch:** The pointwise product of two independent Matern ($`\nu = 3/2`$) fields is spatially autocorrelated (violating uniform spot permutations), yet its correlation kernel is the **Hadamard product** $`(W_m K_m W_m^\top) \circ K_m`$ rather than single-gene $`K_m`$.
4. **Zero Biological Donor Replication:** Single-slide calls fail to verify concordant paracrine niche co-signaling across $`r`$-of-$`P`$ independent human donors.

### 07.6.2 Exact Mathematical Specification

#### 1. Strictly Self-Excluded ($`j \ne i`$), Edge-Homoskedastic Paracrine Neighbor-Ring Operator $`W_m`$

Within spatial block $`m`$ ($`\mathbf{s}_i \in \mathbb{R}^D`$, median nearest-neighbor pitch $`h_{\text{pitch},m}`$, Matern length scale $`\ell_m = 4 h_{\text{pitch},m}`$, base Matern $`\nu = 3/2`$ kernel $`K_m(\mathbf{s}_i, \mathbf{s}_j) = (1 + \frac{\sqrt{3} d_{ij}}{\ell_m}) \exp(-\frac{\sqrt{3} d_{ij}}{\ell_m})`$), construct the sparse paracrine sender-to-receiver ring matrix $`W_{0,m} \in \mathbb{R}_+^{N_m \times N_m}`$ with **strictly zero diagonal** $`W_{0,m,ii} \equiv 0`$ (default ring cutoff $`R_{\max,m} = 2.5 \, h_{\text{pitch},m}`$, decay $`\sigma_{\text{LR},m} = 1.5 \, h_{\text{pitch},m}`$):

```math
\widetilde{W}_{m,ij} = \mathbb{I}\!\left(0 < \|\mathbf{s}_i - \mathbf{s}_j\|_2 \le R_{\max,m}\right) \exp\!\left(-\frac{\|\mathbf{s}_i - \mathbf{s}_j\|_2}{\sigma_{\text{LR},m}}\right) \quad (j \ne i), \qquad \widetilde{W}_{m,ii} = 0,
```

```math
W_{0,m,ij} = \begin{cases} \dfrac{\widetilde{W}_{m,ij}}{\sum_{k \ne i} \widetilde{W}_{m,ik}} & \deg_m(i) = \sum_{k \ne i} \widetilde{W}_{m,ik} > 0, \\ 0 & \deg_m(i) = 0. \end{cases}
```

**Edge-Boundary Variance Equalization:** Spots on the tissue boundary average over fewer neighbors ($`\sim 4`$ to $`5`$) than interior spots ($`\sim 12`$ to $`18`$), making raw $`(W_{0,m} K_m W_{0,m}^\top)_{ii}`$ larger at tissue boundaries right where $`|\mathbf{u}_{t,m}|`$ is largest! Normalize each connected receiver row $`i`$ ($`\deg_m(i) > 0`$) by its exact null lag standard deviation $`v_{\text{lag},m,i} = \sum_{j,k} W_{0,m,ij} K_{m,jk} W_{0,m,ik} > 0`$ (computed in $`O(\text{nnz}(W_m) \cdot \overline{\text{deg}})`$ without dense $`N_m \times N_m`$ matrices when $`N_m > 1,500`$, because $`K_{m,jk}`$ is needed only for neighbor pairs $`(j, k)`$ sharing receiver $`i`$, i.e. $`\|\mathbf{s}_j - \mathbf{s}_k\|_2 \le 2 R_{\max,m}`$!):

```math
W_{m,ij} = \frac{W_{0,m,ij}}{\sqrt{\max(v_{\text{lag},m,i}, \, 10^{-12})}} \quad (\deg_m(i) > 0), \qquad \text{so } \left(W_m K_m W_m^\top\right)_{ii} \equiv 1 \quad \forall i : \deg_m(i) > 0.
```

Isolated spots with $`\deg_m(i) = 0`$ are masked out of block $`m`$ prior to orthogonalization so every active spot has $`\ge 1`$ paracrine neighbor.

#### 2. Exact Lag-Aware Pre-Product Orthogonalization and Deterministic Same-Spot Coupling Elimination

Include standardized $`\ln s_i`$ (and $`(\ln s_i)^2`$ when $`N_m \ge 40`$) alongside $`\mathbf{1}_{N_m}`$, 3D intra-donor section dummies, and user `covariates` inside the orthonormal block nuisance basis $`Q_{0,m} \in \mathbb{R}^{N_m \times r_{0,m}}`$ ($`P_{0,m} = Q_{0,m} Q_{0,m}^\top`$, eliminating both first- and second-order library-depth heteroscedasticity). Let $`\tilde{\mathbf{t}}_m = (I_{N_m} - P_{0,m}) \mathbf{t}_m`$ and $`\mathbf{u}_{t,m} = \tilde{\mathbf{t}}_m / \|\tilde{\mathbf{t}}_m\|_2`$.

1. **Lag-Expanded Sender & Receiver Pre-Product Projectors ($`A_{L,m}`$ and $`A_{R,m}`$):**
   Notice that adding a raw linear niche gradient $`\beta_L \mathbf{t}_m`$ (or nuisance shift $`Q_{0,m}\boldsymbol{\alpha}_L`$) to raw ligand expression $`\mathbf{z}_{m,L}^{(0)}`$ shifts $`\mathbf{L}_{\text{lag},m} = W_m \mathbf{z}_{m,L}^{(0)}`$ by $`\beta_L W_m \mathbf{t}_m + W_m Q_{0,m} \boldsymbol{\alpha}_L`$, which differs from $`\mathrm{col}([Q_{0,m}, \mathbf{u}_{t,m}])`$ near tissue edges due to asymmetric boundary rings! Therefore, construct the orthonormal pre-product sender basis $`Q_{1,L,m} = \mathrm{orth}([Q_{0,m}, W_m Q_{0,m}, \mathbf{u}_{t,m}, W_m \mathbf{u}_{t,m}]) \in \mathbb{R}^{N_m \times r_{1L,m}}`$ ($`A_{L,m} := I_{N_m} - Q_{1,L,m} Q_{1,L,m}^\top`$) and receiver basis $`Q_{1,R,m} = [Q_{0,m}, \mathbf{u}_{t,m}] \in \mathbb{R}^{N_m \times (r_{0,m}+1)}`$ ($`A_{R,m} := I_{N_m} - Q_{1,R,m} Q_{1,R,m}^\top`$). For every pair $`p = (L, R)`$:

   ```math
   \check{\mathbf{L}}_{\text{lag},m,L} = A_{L,m} W_m \mathbf{z}_{m,L}^{(0)}, \qquad \check{\mathbf{z}}_{m,R} = A_{R,m} \mathbf{z}_{m,R}^{(0)}.
   ```

   Because $`W_m Q_{0,m}`$ and $`W_m \mathbf{t}_m \in \mathrm{col}(Q_{1,L,m})`$, **any** raw ligand marginal shift $`\mathbf{z}_{m,L}^{(0)} \mapsto \mathbf{z}_{m,L}^{(0)} + Q_{0,m}\boldsymbol{\alpha}_L + \beta_L \mathbf{t}_m`$ or raw receptor shift $`\mathbf{z}_{m,R}^{(0)} \mapsto \mathbf{z}_{m,R}^{(0)} + Q_{0,m}\boldsymbol{\alpha}_R + \beta_R \mathbf{t}_m`$ produces **exact `0.0` change** in $`(\check{\mathbf{L}}_{\text{lag},m,L}, \check{\mathbf{z}}_{m,R})`$ (preventing $`O(\beta_L^2)`$ single-gene variance inflation completely).
2. **Deterministic Scaled Post-Projection Same-Spot Coupling Vectors & Spot Variance Equalization:**
   Although $`W_{m,ii} = 0`$ eliminates direct same-spot overlap, pre-projection by $`A_{L,m}`$ and $`A_{R,m}`$ introduces $`O(1/N_m)`$ deterministic diagonal entries whenever $`\mathrm{Cov}(\boldsymbol{\varepsilon}_{m,L}, \boldsymbol{\varepsilon}_{m,R}) = \tau_{\text{tech},p} I_{N_m} + \rho_{\text{sp},p} K_m`$ (unmodeled within-spot technical correlation $`\tau_{\text{tech},p}`$ or spatially correlated cross-gene co-expression $`\rho_{\text{sp},p}`$):

   ```math
   \mathbb{E}\!\left[\check{\mathbf{L}}_{\text{lag},m,L} \odot \check{\mathbf{z}}_{m,R}\right] = \tau_{\text{tech},p} \, \mathbf{d}_{\text{leak,tech},m} + \rho_{\text{sp},p} \, \mathbf{d}_{\text{leak,sp},m}, \qquad \mathbf{d}_{\text{leak,tech},m} := \mathrm{diag}\!\left(A_{L,m} W_m A_{R,m}\right), \quad \mathbf{d}_{\text{leak,sp},m} := \mathrm{diag}\!\left(A_{L,m} W_m K_m A_{R,m}\right)
   ```

   (both evaluated **once per block $`m`$ without $`N_m \times N_m`$ allocation** in $`O(\text{nnz}(W_m) r_{1L} + N_m L_{\text{lm}} r_{1R})`$ time by expanding $`A_{L,m} = I - Q_{1,L,m} Q_{1,L,m}^\top`$ and $`A_{R,m} = I - Q_{1,R,m} Q_{1,R,m}^\top`$). Compute the spotwise projected product variance $`d_{\text{prod},m,i} = (A_{L,m} W_m K_m W_m^\top A_{L,m})_{ii} (A_{R,m} K_m A_{R,m})_{ii}`$ and diagonal scaling $`D_{\text{prod},m}^{-1/2} = \mathrm{diag}(\max(d_{\text{prod},m,i}, 10^{-8})^{-1/2})`$. Because $`D_{\text{prod},m}^{-1/2}`$ is applied **prior** to post-product projection, construct the post-product orthonormal nuisance basis using the **$`D_{\text{prod},m}^{-1/2}`$-scaled** leak vectors:

   ```math
   Q_{0,m}^{\text{post}} = \mathrm{orth}\!\left(\left[Q_{0,m}, \; D_{\text{prod},m}^{-1/2} \mathbf{d}_{\text{leak,tech},m}, \; D_{\text{prod},m}^{-1/2} \mathbf{d}_{\text{leak,sp},m}\right]\right), \qquad P_{0,m}^{\text{post}} = Q_{0,m}^{\text{post}} (Q_{0,m}^{\text{post}})^\top,
   ```

   which **annihilates $`\mathbb{E}[D_{\text{prod},m}^{-1/2}(\check{\mathbf{L}}_{\text{lag},m,L} \odot \check{\mathbf{z}}_{m,R})]`$ to exact `0.0` roundoff** for arbitrary $`(\tau_{\text{tech},p}, \rho_{\text{sp},p})`$! With $`\tilde{\mathbf{t}}_m^{\text{post}} = (I_{N_m} - P_{0,m}^{\text{post}}) \mathbf{t}_m`$ ($`\mathbf{u}_{t,m}^{\text{post}} = \tilde{\mathbf{t}}_m^{\text{post}} / \|\tilde{\mathbf{t}}_m^{\text{post}}\|_2`$, requiring $`\|\tilde{\mathbf{t}}_m^{\text{post}}\|_2 > 10^{-8} \|\mathbf{t}_m\|_2`$), evaluate:

   ```math
   \tilde{\boldsymbol{\xi}}_{m,p} = \left(I_{N_m} - P_{0,m}^{\text{post}}\right) D_{\text{prod},m}^{-1/2} \left(\check{\mathbf{L}}_{\text{lag},m,L} \odot \check{\mathbf{z}}_{m,R}\right), \qquad \hat{\theta}_{m,p} = \frac{(\mathbf{u}_{t,m}^{\text{post}})^\top \tilde{\boldsymbol{\xi}}_{m,p}}{\|\tilde{\mathbf{t}}_m^{\text{post}}\|_2}.
   ```

#### 3. Exact Projected Schur-Hadamard Product-Matern Kernel $`K_{\text{prod},m}^{\text{corr}}`$ vs Conservative $`K_m`$ Theorem

Under the independent-field paracrine null $`H_0`$ where $`\mathbf{z}_{m,L}^{(0)} \sim (0, \sigma_L^2 K_m)`$ and $`\mathbf{z}_{m,R}^{(0)} \sim (0, \sigma_R^2 K_m)`$ are independent Matern ($`\nu = 3/2`$, $`\ell_m = 4 h_{\text{pitch},m}`$) random fields ($`L \ne R`$), the exact projected product covariance and normalized correlation operators (unit diagonal across all active non-floored spots $`d_{\text{prod},m,i} > 10^{-8}`$) are:

```math
K_{\text{prod},m}^{\text{proj}} := \left(A_{L,m} W_m K_m W_m^\top A_{L,m}\right) \circ \left(A_{R,m} K_m A_{R,m}\right) \in \mathbb{S}_+^{N_m \times N_m}, \qquad K_{\text{prod},m}^{\text{corr}} := D_{\text{prod},m}^{-1/2} K_{\text{prod},m}^{\text{proj}} D_{\text{prod},m}^{-1/2}.
```

**Theorem 07.6.1 (Positive Semidefiniteness, Continuum Correlation Area of $`K_{\text{prod},m}`$, IPR-Kurtosis Band DF, and Low-Frequency Conservatism of $`K_m`$):**
1. *Exact PSD & Strict Pair-Independence:* By the Schur Product Theorem (1911), $`K_{\text{prod},m}^{\text{proj}} \succeq 0`$ and $`\widetilde{K}_{\text{prod},m} := (I_{N_m} - P_{0,m}^{\text{post}}) K_{\text{prod},m}^{\text{corr}} (I_{N_m} - P_{0,m}^{\text{post}}) \succeq 0`$ depend **solely on tissue geometry $`(W_m, K_m, Q_{0,m}, \mathbf{t}_m)`$** and are eigendecomposed **once per spatial block $`m`$** ($`\widetilde{K}_{\text{prod},m} \approx U_{\text{prod},m} \Lambda_{\text{prod},m} U_{\text{prod},m}^\top`$), never per L-R pair.
2. *Continuum Radial Decay & Bochner Low-Frequency Ratio ($`3/8 = 0.375`$):* In the continuum limit ($`h_{\text{pitch}} / \ell_m \to 0`$, $`W_m \to I`$), the pointwise squared Matern ($`\nu = 3/2`$) kernel is:

   ```math
   k_{\text{sq}}(d; \ell_m) = \left[k_{3/2}(d; \ell_m)\right]^2 = \left(1 + u + \frac{1}{4} u^2\right) e^{-u}, \qquad u = \frac{2\sqrt{3}\,d}{\ell_m},
   ```

   whose exponential decay rate $`2\sqrt{3}/\ell_m`$ has half the spatial range ($`\ell_m / 2`$) and 2D correlation-area-equivalent length scale $`\ell_{\text{area}} = \sqrt{3/8} \, \ell_m \approx 0.6124 \, \ell_m`$. Specifically, while $`K_m - K_{\text{sq}}`$ is indefinite in global Loewner order, its 2D zero-frequency Bochner spectral density (integrated correlation area $`\mathcal{A} = \int_{\mathbb{R}^2} k(\|\mathbf{x}\|_2)\,d\mathbf{x}`$) satisfies:

   ```math
   \mathcal{A}_{\text{sq}} = 2\pi \int_0^\infty r \left(1 + \frac{\sqrt{3} r}{\ell_m}\right)^2 e^{-2\sqrt{3} r / \ell_m} \, dr = \frac{3}{4}\pi \ell_m^2 = \frac{3}{8} \, \mathcal{A}_{3/2} = 0.375 \, \mathcal{A}_{3/2}.
   ```

   Consequently, calibrating the interaction field against single-gene $`K_m`$ overweights low-frequency variance relative to high-frequency bands by up to $`8/3 \approx 2.67\times`$, making $`K_m`$ **conservative** on smooth macroscopic niche gradients, whereas calibrating against $`\widetilde{K}_{\text{prod},m}`$ (with Loewner upper-envelope complement factor $`\rho_{m,\perp} = \max(1.0, \lambda_{\text{prod},m,R_m} / \underline{\lambda}_{\text{prod},m,\perp})`$ from Spec 07.1 and non-Gaussian product-field band effective degrees of freedom $`f_{m,b}^{\text{eff}} = \max(2.0, f_{m,b} / (1 + 3 \, \overline{\deg}_m \mathrm{IPR}_{m,b}))`$, where $`\mathrm{IPR}_{m,b} = \frac{1}{d_{m,b}} \sum_{k \in \mathcal{F}_{m,b}} \sum_{i=1}^{N_m} U_{\text{prod},m,ik}^4`$ accounts for normal-product excess kurtosis $`\gamma_2 = 6`$ on localized modes and relaxes smoothly to $`f_{m,b}`$ via spatial CLT as $`N_m \to \infty`$) yields well-calibrated asymptotic/approximate single-donor Student-$`t_{\nu_{\text{sp},d,p}}`$ inference.
3. *Matrix-Free $`O(N_m L_{\text{lm}}^2)`$ Nystrom Factorization of $`K_{\text{prod},m}^{\text{corr}}`$ for $`N_m > 1,500`$:* On large sections ($`N_m > 1,500`$), select $`L_{\text{lm}} = \min(N_m, \max(2 R_{\text{target}}, 256))`$ stratified landmarks $`\mathcal{L}`$, form $`F_m = K_{N,\mathcal{L}} K_{\mathcal{L},\mathcal{L}}^{-1/2} \in \mathbb{R}^{N_m \times r_L}`$, project $`G_{L,m} = A_{L,m} (W_m F_m) \in \mathbb{R}^{N_m \times r_L}`$ ($`O(\text{nnz}(W_m) r_L + N_m r_{1L} r_L)`$) and $`G_{R,m} = A_{R,m} F_m \in \mathbb{R}^{N_m \times r_L}`$, compute exact Nystrom diagonal $`d_{\text{prod},m,i} = (\sum_a G_{L,m,ia}^2)(\sum_b G_{R,m,ib}^2)`$ in $`O(N_m r_L)`$, and evaluate the $`(N_m, L_{\text{lm}})`$ normalized cross-covariance block **without materializing $`N_m \times N_m`$**:

   ```math
   \left(K_{\text{prod},m}^{\text{corr}}\right)_{:, \mathcal{L}} \approx D_{\text{prod},m}^{-1/2} \left[\left(G_{L,m} G_{L,m,\mathcal{L}}^\top\right) \odot \left(G_{R,m} G_{R,m,\mathcal{L}}^\top\right)\right] D_{\text{prod},m,\mathcal{L}}^{-1/2} \in \mathbb{R}^{N_m \times L_{\text{lm}}},
   ```

   followed by landmark `eigh`, nuisance projection $`(I_{N_m} - P_{0,m}^{\text{post}})`$, and thin SVD.

#### 4. Donor Pooling, Directional Benjamini-Heller Partial Conjunction, and Layer 2 `FeatureMathReceipt`

Pool section co-gradient slopes $`\hat{\theta}_{m,p}`$, spectral variances $`V_{\text{sp},m,p}`$, and Welch-Satterthwaite denominators within each biological donor $`d \in \{1, \dots, P\}`$ identically to Receipt 05 Section 2.3 ($`w_m = \|\tilde{\mathbf{t}}_m^{\text{post}}\|_2^2 / \sum_{m' \in \mathcal{S}_{d,+}} \|\tilde{\mathbf{t}}_{m'}^{\text{post}}\|_2^2`$), yielding per-donor $`(t_{d,p}, \nu_{\text{sp},d,p}, p_{d,p}^+, p_{d,p}^-, p_{d,p}^{\text{two}})`$. Combine across $`r`$-of-$`P`$ independent biological donors via **directional Benjamini-Heller partial conjunction** (`partial_conjunction_donors`, Theorem 05.2 with the exact $`2r \le P`$ bidirectional tie guard, `bonferroni` / `simes` / `fisher`, reporting `p_pc_dir`, `q_pc_bh`, `q_pc_by`, `direction`, and `bidirectional_heterogeneous`), and emit a `(P, M_LR)` `DonorEvidence` tensor (`modality="spatial_lr"`, feature IDs `"L->R"`) supporting standalone `generate_spatial_lr_receipt` and `verify_receipt_replay`.

*(Directional Marginal Co-Activation Guard `require_marginal_presence=True`, default):* Because $`(-\delta_L)(-\delta_R) = +\delta_L \delta_R > 0`$, simultaneous *local co-depletion* of both $`L`$ and $`R`$ inside a niche also produces a positive product fluctuation if unscreened; therefore `run_spatial_lr_niche_cr2` records per-donor active-niche detection fractions and standardized niche means, requiring non-zero ligand and receptor counts in $`\ge \text{min\_spots\_expressed}`$ (default `5`) spots per active block **and** positive marginal niche enrichment ($`\bar{z}_{L,\text{niche}} \ge 0 \land \bar{z}_{R,\text{niche}} \ge 0`$ on the enriched side of $`\mathbf{t}_m`$) before labeling a directional call `"paracrine_co_activated"` (vs `"mutual_co_depleted"`).

### 07.6.3 When NOT to Trust This (Failure Modes & Guards)

1. **Homophilic Self-Pairs ($`L = R`$) or Strongly Co-Regulated Same-Cell Complex Subunits ($`|\hat{\rho}_{\text{sp},p}| > 0.5`$):** When $`L = R`$ (or when $`L`$ and $`R`$ are co-transcribed subunits within the same cell type with baseline cross-gene residual correlation $`\rho_{\text{sp},p}`$), Isserlis' theorem with $`C_m := A_{L,m} W_m K_m A_{R,m}`$ gives null mean $`\sigma_L \sigma_R \rho_{\text{sp},p} \mathbf{d}_{\text{leak,sp},m}`$ (annihilated identically after $`D_{\text{prod},m}^{-1/2}`$ scaling by $`Q_{0,m}^{\text{post}}`$) plus second-order covariance shift $`\rho_{\text{sp},p}^2 (C_m \circ C_m^\top)`$. Accordingly, `allow_homophilic=False` is the safe default (marking $`L == R`$ pairs `testable = False` with `"homophilic_self_pair"` and flagging pairs with $`|\hat{\rho}_{\text{sp},p}| > 0.5`$ via `high_cistronic_corr_flag = True`; if `allow_homophilic=True`, $`L == R`$ pairs are calibrated against $`K_{\text{prod},m}^{\text{hom}} = K_{\text{prod},m}^{\text{proj}} + C_m \circ C_m^\top`$ with matching diagonal normalizer $`D_{\text{hom},m}^{-1/2}`$).
2. **Long-Range Endocrine Signaling Beyond Ring $`R_{\max,m}`$:** `run_spatial_lr_niche_cr2` tests juxtacrine and short-range paracrine signaling within neighbor radius $`R_{\max,m}`$ (`2.5 h_pitch`, `~150 to 250 um` on Visium); long-range systemic/endocrine ligands diffusing across the entire organ are absorbed into the slide-wide intercept/marginal trend and will not trigger local ring co-gradients.
3. **Sub-Cellular Transcript Segmentation Leakage (< `5 um`):** On raw sub-cellular molecule tables (Xenium/MERFISH transcripts aggregated to small bins) where cell segmentation boundaries bleed mRNA from cell A into adjacent cell B's segmentation mask (`transcript spillover`), immediate touching neighbors ($`0 < d_{ij} \le 1.0 \, h_{\text{cell}}`$) can share mis-segmented transcripts from the same cell; pass `min_ring_dist` (`d_{ij} > r_{\text{spillover}}`, e.g. `10 um` annulus exclusion) on segmented single-cell spatial assays to guard against segmentation bleed-through.

---

## Summary Table of QuickMAFFS v4.0 Invariances, Null Guarantees, and Complexity

| Spec | Engine / Function | Core Null Calibration Mechanism | Exact Algebraic Invariances | Per-Cohort Time Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **07.1** | `run_spatial_gradient_cr2` ($`q \ge 2`$) | Dual band projection $`E_{m,b}`$ + folded complement Rayleigh $`K_{T,\perp,m}`$ + inverse-trace spectral $`F(q, \nu_{\text{sp},dg})`$ + unsigned $`r`$-of-$`P`$ PC | $`\mathrm{GL}(q)`$ basis transform $`T_m \mapsto T_m M`$ (incl. gates & `DonorEvidence`); $`O(D) \ltimes \mathbb{R}^D`$ rigid motion; exact $`q=1`$ Receipt 05 parity | $`O(S N_m L_{\text{lm}}^2 + G N R_{\max} + G S R_{\max} q^2)`$ |
| **07.2** | `run_splicing_ql_cm_de` (trended QL-EB) | Ancillary $`a_c = \log_2(\bar{N}_c + 1)`$ + DF-debiased natural-spline Huber IRLS + `trigamma_inv` + $`f_{\text{bin},j}`$ floor + Pillars A/B | $`\mathfrak{S}_N`$ sample/arm permutation of $`a_c`$; $`\mathrm{GL}(F)`$ design transform $`(X, c) \mapsto (XM, M^\top c)`$ | $`O(C K_{\text{sp}}^2 T_{\text{IRLS}} + E N)`$ (`< 0.02 s` EB overhead) |
| **07.3** | `run_proteomics_gh_mnar_de` (`fi_ihw`) | Arm-blind bracketed GH-16 null curvature $`I_{0,g}`$ + GRW saturating Hill prior ($`G < 2,500`$) / box-simplex $`[0.10, 4.0]`$ 5-fold IHW ($`G \ge 2,500`$) | Exact $`\mathfrak{S}_N`$ run-permutation invariance of $`I_{0,g}`$ and $`w_{\text{prior},g}^{\text{raw}}`$; zero moderated-$`t`$ $`S_{\text{pool}}^2`$ leakage | $`O(G N)`$ (`16`-pt GH / closed-form probit) |
| **07.4** | `el_spa_cr2` (`EL-SPA-CR2`) | $`H_1`$-deleveraged $`\tilde{u}_{h,g}`$ + exact Gaussian-Rademacher convolution CGF + $`(\zeta, \ln s)`$ Student-$`t_{\nu_{\text{ref}}}`$ double-saddlepoint $`w_{\text{adj},g}`$ | Feature unit rescaling; cluster reordering; exact `0`-ulp Student-$`t_\nu`$ parity at $`\lambda_{\text{emp}} = 0`$ | $`O(G H^2 N_{\text{NR}})`$ (`~6` NR steps, vectorizable/C++ OpenMP) |
| **07.5** | `run_perturb_v4_cr2` + `test_cellgemma_concordance_cr2` | Control-anchored EB scale $`\tilde{\sigma}_{C,g}`$ + $`\le 0.45`$-share Tukey/Huber M-estimator + SCR floor + $`\mathfrak{S}_K`$-invariant pooled-scale projection $`S_k`$ | Unit reordering; donor additive shifts; arbitrary $`G \times G`$ gene covariance $`\Sigma_{\text{gene}}`$ & Cas9 stress in `CellGemma` bridge | $`O(\text{nnz}(Y) + G(\text{nnz}_{\text{gd}} + D^2) + D^3)`$ + $`O(\binom{K}{K_T})`$ perm |
| **07.6** | `run_spatial_lr_niche_cr2` | Self-excluded ($`W_{ii}=0`$) lag + $`[W_m Q_{0,m}, W_m \mathbf{u}_{t,m}]`$ sender projection + $`D_{\text{prod}}^{-1/2}`$-scaled $`Q_{0,m}^{\text{post}}`$ + $`K_{\text{prod},m}^{\text{corr}}`$ + directional $`r`$-of-$`P`$ PC | $`O(D) \ltimes \mathbb{R}^D`$ rigid motion; raw ligand/receptor shift $`\mathbf{z}_L \mapsto \mathbf{z}_L + Q_0 \boldsymbol{\alpha} + \beta_L \mathbf{t}_m`$ | 1x block `eigh`/Nystrom + $`O(M_{\text{LR}} N R_{\max})`$ |
