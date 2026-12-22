# Method Receipt 06: Donor-Cross-Fitted Neyman-Orthogonal Cross-Modal `DML-CR2` for Externally Frozen Multi-Omic Modules and Signed RNA-Protein / RNA-Splicing Discordance

**Component:** `quickmaffs/plugins/multiomic.py` (`aggregate_external_modules`, `run_crossmodal_dml_cr2`, `generate_module_receipt`)  
**Verification Script:** `audits/verify_receipt_06_crossmodal.py`  
**Test Suite:** `tests/test_v3_crossmodal_dml.py` (plus backwards-compatibility suite `tests/test_multiomic.py`)  
**Constraint Standard:** Zero SciPy (pure `NumPy`/`math` + native QuickMAFFS `libquickmaffs_exact.so` / `libquickmaffs_core.so` kernels), deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Paired multi-omic studies measuring bulk or pseudobulk RNA-seq alongside proteomics or alternative splicing across the same $`P`$ human donors aim to "peer through the biological veil" in two ways that single-gene, single-assay differential expression cannot achieve:
1. **Recovering Subtle Coordinated Biological Programs:** A 30-gene pathway shifting coherently by `+0.25 SD` per gene in both RNA and protein is invisible to gene-level Benjamini-Hochberg (`0/30` genes significant individually at `FDR <= 0.05` in a `60`-donor cohort), yet pooling across an externally frozen module amplifies SNR by $`\sqrt{30} \approx 5.5\times`$ and reveals the coordinated program cleanly.
2. **Separating Concordant Regulation from Post-Transcriptional / Splicing Uncoupling:** Clinically actionable mechanisms often act specifically on translation, protein degradation, or alternative splicing while mRNA abundance remains flat (`RNA = 0, Protein = +0.35 SD`) or moves oppositely (`RNA > 0, Splicing < 0`).

Wave 0 empirical forensics (`audits/v3_wave0_heldout_manifest.json` and `benchmarks/v2_additional_specialist_results.json`) documented three failure modes in naive multi-omic pipelines and in `v2.0` summary-statistic fusion:

1. **In-Sample Module Double-Dipping:** Learning gene modules or cell clusters on the same unstimulated Kang 2018 control dataset tested downstream leaks `2,321` cell-Welch false positives and `66` donor-CR2 false positives (`0` FPs under out-of-sample split `count_thin_split_cr2`).
2. **Confounder Regularization Bias Under Pretreatment Covariates $`W_d`$:** Real cohorts exhibit technical and clinical confounding (for example, in the Wave 0 held-out `Gill 2014 SRP044668` `39v17` glioma cohort, non-neoplastic brain specimens have systematically higher sequencing depth, median `log10(lib_rna) = 7.501`, than contrast-enhancing glioma core specimens, median `7.356`). Ignoring $`W_d`$ leaks massive false positives (`>= 20/40` FPs under nonlinear confounding), while naive single-modality Ridge adjustment biases treatment slopes by $`O(P^{-\varphi})`$ unless both outcome and propensity nuisances are partialled out via a donor-cross-fitted Neyman-orthogonal score.
3. **Scalar-$`\hat{\rho}`$ Summary-Statistic Ceiling:** `v2.0` `combine_modalities` and `mechanistic_decomposition` rely on summary statistics and a single genome-wide scalar correlation $`\hat{\rho}`$ (for instance, `estimated_cross_omic_corr = -0.0552` on `Gill 2014 SRP044668` across `5,663` common genes), missing module-specific paired donor covariance $`\widehat{\Sigma}_{\text{CR2},k} \in \mathbb{S}_+^{M \times M}`$ that cancels shared donor biological noise directly inside cross-modal contrasts.

QuickMAFFS `v3.0` resolves all three failure modes with:
- **Hard External-Provenance & NaN-Safe Module Aggregation (`aggregate_external_modules`)** enforcing verified external/frozen module loadings (`"curated"`, `"external_cohort"`, or `"foundation_frozen"`),
- **Atomic Donor-Cross-Fitted Robinson `DML-CR2` (`run_crossmodal_dml_cr2`)** estimating full $`M \times M`$ per-module donor CR2 covariance $`\widehat{\Sigma}_{\text{CR2},k}`$ and exact Bell-McCaffrey degrees of freedom across Omnibus HTZ, IUT Directional Concordance, and Signed Discordance contrasts,
- **Layer 2 Auditability (`generate_module_receipt`)** exporting `DonorEvidence` tensors, optional `RV_CR2*` omitted-confounder breakdown certificates, and standalone zero-SciPy / zero-QuickMAFFS Python and base-R replay scripts.

---

## 2. Exact Mathematical Specification

### 2.1 External-Provenance & NaN-Safe Multi-Omic Module Aggregation

Let $`\mathcal{M}_{\text{ext}} = \{(\mathbf{v}_k^{(m)})_{m=1}^M\}_{k=1}^K`$ be $`K`$ multi-omic feature modules spanning $`M \ge 2`$ modalities (singleton modules $`\mathcal{G}_{g,m} = \{g\}`$ recover gene-by-gene paired multi-omic inference).

1. **Hard Provenance Gate:** Every module $`k`$ MUST carry verified external/frozen provenance `source in {"curated", "external_cohort", "foundation_frozen"}`. Passing `None`, `"in_sample"`, `"target_fitted"`, `"unsplit"`, `"unverified"`, or any unapproved provenance string raises `ValueError` at API entry in both `aggregate_external_modules` and `run_crossmodal_dml_cr2`.
2. **Zero-$`L_1`$-Mass Guard:** Every module weight vector $`\mathbf{v}_k^{(m)} = \{\omega_{g,k}^{(m)}\}_{g \in \mathcal{G}_{k,m}}`$ must contain strictly finite real weights with positive $`L_1`$ mass:

   ```math
   \Omega_{k,m}^{\text{tot}} := \sum_{g \in \mathcal{G}_{k,m}} \left|\omega_{g,k}^{(m)}\right| > 0.
   ```

3. **Within-Donor Multi-Sample Aggregation & NaN-Safe Indexing:** Multiple samples/cells $`i \in \mathcal{I}_{d,m}`$ belonging to biological donor $`d \in \{1, \dots, P\}`$ in modality $`m`$ are averaged strictly over finite observations to produce donor-level abundance $`\tilde{Y}_{d,g}^{(m)}`$ (optionally z-scored label-blind across observed donors when `standardize_features=True`). On observed features $`\mathcal{G}_{d,k,m}^{\text{obs}} = \{g \in \mathcal{G}_{k,m} : \tilde{Y}_{d,g}^{(m)} \text{ finite}\}`$, define observed weight coverage $`c_{d,k,m} = (\sum_{g \in \mathcal{G}_{d,k,m}^{\text{obs}}} |\omega_{g,k}^{(m)}|) / \Omega_{k,m}^{\text{tot}}`$. Whenever $`c_{d,k,m} \ge c_{\min}`$ (default `min_coverage = 0.50`), set $`R_{d,k}^{(m)} = 1`$ and compute (indexing strictly over $`\mathcal{G}_{d,k,m}^{\text{obs}}`$ so unobserved `NaN`s are never multiplied by `0.0`):

   ```math
   Y_{d,k}^{(m)} = \frac{\sum_{g \in \mathcal{G}_{d,k,m}^{\text{obs}}} \omega_{g,k}^{(m)} \tilde{Y}_{d,g}^{(m)}}{\sum_{g \in \mathcal{G}_{d,k,m}^{\text{obs}}} \left|\omega_{g,k}^{(m)}\right|} \quad \left(R_{d,k}^{(m)} = 1\right), \qquad Y_{d,k}^{(m)} = \text{NaN} \quad \left(R_{d,k}^{(m)} = 0\right).
   ```

### 2.2 Atomic Donor Cross-Fitting & Robinson Reduced-Form Neyman-Orthogonal `DML-CR2`

Under the partially linear multi-omic model for donor exposure $`D_d \in \mathbb{R}`$ and pretreatment donor confounders $`W_d \in \mathbb{R}^{p_w}`$ (Chernozhukov et al. 2018, Section 4.1):

```math
Y_{d,k}^{(m)} = \theta_{0,k}^{(m)} D_d + g_{0,k}^{(m)}(W_d) + \zeta_{d,k}^{(m)}, \qquad D_d = e_0(W_d) + \nu_d, \qquad \mathbb{E}\!\left[\zeta_{d,k}^{(m)} \mid D_d, W_d\right] = 0, \quad \mathbb{E}[\nu_d \mid W_d] = 0,
```

define the reduced-form conditional outcome expectation $`\ell_{0,k}^{(m)}(W_d) := \mathbb{E}[Y_{d,k}^{(m)} \mid W_d] = g_{0,k}^{(m)}(W_d) + \theta_{0,k}^{(m)} e_0(W_d)`$.

1. **Atomic Donor $`L`$-Fold Partition (Zero Outcome Access):** Partition the $`P`$ biological donors deterministically (given `seed`, stratified across binary arms or quantile-blocked across continuous $`D`$ with zero access to $`Y`$) into $`L = \min(5, \lfloor P / 2 \rfloor)`$ balanced folds when $`P_{\text{shared},k} \ge 10`$, and explicit leave-one-donor-out $`L = P`$ folds when $`6 \le P_{\text{shared},k} \le 9`$. All $`M`$ modalities of donor $`d`$ are assigned to the identical fold $`\ell(d)`$.
2. **Fold-Isolated Basis & Closed-Form SVD GCV-Ridge Nuisance Learners:** For each active fold $`\ell`$ and observed donor set $`\mathcal{O}_{k,m} = \{d : R_{d,k}^{(m)} = 1\}`$ of size $`n_{k,m} = |\mathcal{O}_{k,m}|`$, form the training donor set $`\mathcal{T}_{-\ell,k,m} = \mathcal{O}_{k,m} \setminus \mathcal{F}_\ell`$ (requiring $`|\mathcal{T}_{-\ell,k,m}| \ge 4`$ and positive training exposure variance $`\sum_{d \in \mathcal{T}_{-\ell,k,m}} (D_d - \bar{D}_{-\ell,k,m})^2 > 10^{-12}`$). Construct the standardized confounder basis $`\tilde{\Phi}_{-\ell}(W)`$ (`"linear"`, `"quadratic"`, or `"spline"` with quartile linear hinges + quadratic term; automatically downgraded to `"linear"` with $`\mathrm{df}_{\max} = |\mathcal{T}_{-\ell,k,m}| - 2`$ when $`6 \le P_{\text{shared},k} \le 9`$), fitting all means, SDs, and knots strictly on $`\mathcal{T}_{-\ell,k,m}`$. Via thin SVD $`\tilde{\Phi}_{-\ell} = U \mathrm{diag}(\mathbf{s}) V^\top`$ on $`\mathcal{T}_{-\ell,k,m}`$ (cached across modules sharing $`\mathcal{O}_{k,m}`$), select $`\hat{\lambda} \in \Lambda_{\text{grid}} \cup \{+\infty\}`$ with unpenalized intercept by minimizing exact Generalized Cross-Validation:

   ```math
   \mathrm{df}(\lambda) = 1 + \sum_j \frac{s_j^2}{s_j^2 + \lambda}, \qquad \mathrm{GCV}(\lambda) = \frac{\mathrm{RSS}(\lambda) / n_{\text{tr}}}{\left(1 - \mathrm{df}(\lambda) / n_{\text{tr}}\right)^2},
   ```

   yielding out-of-fold predictions $`\hat{\ell}_k^{(-\ell, m)}(W_d)`$ and $`\hat{e}_k^{(-\ell, m)}(W_d)`$. On $`\mathcal{O}_{k,m}`$, compute centered out-of-fold residuals:

   ```math
   \check{Y}_{d,k}^{(m)} = Y_{d,k}^{(m)} - \hat{\ell}_k^{(-\ell(d), m)}(W_d), \qquad \check{D}_{d,k}^{(m)} = D_d - \hat{e}_k^{(-\ell(d), m)}(W_d),
   ```

   ```math
   \tilde{Y}_{d,k}^{(m)} = \check{Y}_{d,k}^{(m)} - \frac{1}{n_{k,m}} \sum_{j \in \mathcal{O}_{k,m}} \check{Y}_{j,k}^{(m)}, \qquad \tilde{D}_{d,k}^{(m)} = \check{D}_{d,k}^{(m)} - \frac{1}{n_{k,m}} \sum_{j \in \mathcal{O}_{k,m}} \check{D}_{j,k}^{(m)}.
   ```

3. **Neyman Orthogonality & Product-Rate Condition:** With Robinson partialling-out score $`\psi_{d,k}^{(m)}(\theta; \eta) = \tilde{D}_{d,k}^{(m)}(\tilde{Y}_{d,k}^{(m)} - \theta \tilde{D}_{d,k}^{(m)})`$ for $`d \in \mathcal{O}_{k,m}`$ (and $`0`$ outside $`\mathcal{O}_{k,m}`$), the Gateaux derivative at $`\eta_0 = (\ell_{0,k}^{(m)}, e_0)`$ vanishes identically along every direction $`\delta = (\delta_\ell, \delta_e) \in L_2(W)^2`$:

   ```math
   \partial_\eta \mathbb{E}\!\left[\psi_{d,k}^{(m)}\!\left(\theta_{0,k}^{(m)}; \eta_0\right)\right][\delta] = \mathbb{E}\!\left[R^{(m)} \left(-\delta_e(W) \zeta^{(m)} - \nu \, \delta_\ell(W) + \theta_{0,k}^{(m)} \nu \, \delta_e(W)\right)\right] = 0
   ```

   under MAR observation $`R_{d,k}^{(m)} \perp (\zeta_{d,k}^{(m)}, \nu_d) \mid W_d`$. Whenever $`\|\hat{e} - e_0\|_{L_2}(\|\hat{\ell}_k^{(m)} - \ell_{0,k}^{(m)}\|_{L_2} + |\theta_{0,k}^{(m)}|\|\hat{e} - e_0\|_{L_2}) = o_p(P^{-1/2})`$, first-stage regularization bias is asymptotically negligible at $`\sqrt{P}`$ scale.

### 2.3 Second-Stage Leverage, Exact Bell-McCaffrey DF, and $`M \times M`$ CR2 Covariance

Requiring $`J_k^{(m)} = \sum_{d \in \mathcal{O}_{k,m}} (\tilde{D}_{d,k}^{(m)})^2 > 10^{-12}`$, overlap ratio $`J_k^{(m)} / \sum_{d \in \mathcal{O}_{k,m}} (D_d - \bar{D}_{\mathcal{O}_{k,m}})^2 \ge 0.05`$, and maximum leverage $`\max_{d \in \mathcal{O}_{k,m}} h_{d,k}^{(m)} < 0.80`$:

```math
\hat{\theta}_k^{(m)} = \frac{1}{J_k^{(m)}} \sum_{d \in \mathcal{O}_{k,m}} \tilde{D}_{d,k}^{(m)} \tilde{Y}_{d,k}^{(m)}, \qquad h_{d,k}^{(m)} = \frac{1}{n_{k,m}} + \frac{\left(\tilde{D}_{d,k}^{(m)}\right)^2}{J_k^{(m)}} \quad \left(d \in \mathcal{O}_{k,m}, \; \sum_{d \in \mathcal{O}_{k,m}} h_{d,k}^{(m)} = 2\right).
```

Form donor $`d`$'s HC2/CR2-adjusted $`M`$-vector influence score $`\boldsymbol{\phi}_{d,k}^{\text{CR2}} \in \mathbb{R}^M`$ ($`\phi_{d,k}^{\text{CR2},(m)} = 0`$ for $`d \notin \mathcal{O}_{k,m}`$) and full $`M \times M`$ PSD sandwich covariance:

```math
\phi_{d,k}^{\text{CR2},(m)} = \frac{\tilde{D}_{d,k}^{(m)} \left(\tilde{Y}_{d,k}^{(m)} - \hat{\theta}_k^{(m)} \tilde{D}_{d,k}^{(m)}\right)}{J_k^{(m)} \sqrt{\max\!\left(1 - h_{d,k}^{(m)}, \, 10^{-6}\right)}}, \qquad \widehat{\Sigma}_{\text{CR2},k} = \sum_{d=1}^P \boldsymbol{\phi}_{d,k}^{\text{CR2}} \left(\boldsymbol{\phi}_{d,k}^{\text{CR2}}\right)^\top \in \mathbb{S}_+^{M \times M}.
```

With $`w_d = (\tilde{D}_{d,k}^{(m)})^2 / [(J_k^{(m)})^2 (1 - h_{d,k}^{(m)})]`$, the exact Bell-McCaffrey (2002) Satterthwaite degrees of freedom for the 2-parameter second-stage regression $`[\mathbf{1}, \tilde{\mathbf{D}}_k^{(m)}]`$ is computed in $`O(n_{k,m})`$:

```math
\mathrm{tr}(B) = \frac{1}{J_k^{(m)}}, \qquad \mathrm{tr}(B^2) = \sum_{d \in \mathcal{O}_{k,m}} w_d^2 (1 - 2 h_{d,k}^{(m)}) + \frac{(\sum_d w_d)^2}{n_{k,m}^2} + \frac{2(\sum_d w_d \tilde{D}_{d,k}^{(m)})^2}{n_{k,m} J_k^{(m)}} + \frac{(\sum_d w_d (\tilde{D}_{d,k}^{(m)})^2)^2}{(J_k^{(m)})^2},
```

```math
\text{df}_{\text{BM},k}^{(m)} = \frac{\mathrm{tr}(B)^2}{\mathrm{tr}(B^2)} \in [1, \, n_{k,m} - 2]
```

(generalizing to $`B_{dd'}^{(\mathbf{c})} = \sum_{m,m'} c_m c_{m'} \hat{\omega}_{mm'} a_d^{(m)} a_{d'}^{(m')} (M^{(m)} M^{(m')})_{dd'}`$ for any cross-modal contrast $`\mathbf{c}`$ under heterogeneous modality missingness, and coinciding identically with $`\text{df}_{\text{BM},k}^{(0)}`$ whenever observed supports and $`\tilde{\mathbf{D}}`$ are shared across modalities). When `eb_mode="auto"` with $`P < 30`$ and testable $`K \ge 10`$ (or `eb_mode="matrix_eb"`), $`\widehat{\Sigma}_{\text{CR2},k}`$ is moderated upward-safely across $`k = 1, \dots, K`$ via `matrix_eb_cr2` (`allow_downward=False`) using PSD working covariance $`(V_{\text{model},k})_{mm'} = (\mathbf{u}_k^{(m)\top} \mathbf{u}_k^{(m')}) \widehat{\Omega}_{k,mm'}`$ to yield $`\widehat{\Sigma}_{\text{post},k}`$ and $`\eta_{\text{post},k}`$; otherwise $`\widehat{\Sigma}_{\text{post},k} = \widehat{\Sigma}_{\text{CR2},k}`$ and $`\eta_{\text{post},k} = \min_m \text{df}_{\text{BM},k}^{(m)}`$.

### 2.4 Joint Omnibus HTZ, IUT Directional Concordance, Signed Discordance, & Exclusive State Classifier

Requiring full rank $`\lambda_{\min}(\widehat{\Sigma}_{\text{post},k}) > 10^{-10} \mathrm{tr}(\widehat{\Sigma}_{\text{post},k})`$ and $`\eta_{\text{post},k} > M - 1`$, with optional per-modality compositional scale uncertainties $`\gamma_1, \dots, \gamma_M \ge 0`$:

1. **Omnibus Cross-Modal HTZ / Wald CR2 Test ($`H_{0,k}^{\text{omni}} : \boldsymbol{\theta}_{0,k} = \mathbf{0} \in \mathbb{R}^M`$):**

   ```math
   Q_{\text{omni},k} = \hat{\boldsymbol{\theta}}_k^\top \left(\widehat{\Sigma}_{\text{post},k} + \mathrm{diag}(\gamma_1^2, \dots, \gamma_M^2)\right)^{-1} \hat{\boldsymbol{\theta}}_k, \qquad F_{\text{omni},k} = \frac{\eta_{\text{post},k} - M + 1}{M \, \eta_{\text{post},k}} \, Q_{\text{omni},k} \stackrel{\text{approx}}{\sim} F\!\left(M, \; \eta_{\text{post},k} - M + 1\right).
   ```

2. **Weighted-Average Co-Regulation Contrast & Strict IUT Directional Concordance:**
   For non-negative weights $`\mathbf{c}_{\text{conc}}`$ ($`\sum_m c_{\text{conc},m} = 1`$, default $`1/M`$), $`\hat{\Delta}_{\text{conc},k} = \mathbf{c}_{\text{conc}}^\top \hat{\boldsymbol{\theta}}_k`$, $`V_{\text{conc},k} = \mathbf{c}_{\text{conc}}^\top \widehat{\Sigma}_{\text{post},k} \mathbf{c}_{\text{conc}} + \gamma_{\text{conc}}^2`$, tested via Student-$`t(\text{df}_{\text{conc},k})`$ (with exact Gauss-Legendre scale propagation when $`\gamma_{\text{conc}} > 0`$). Strict same-direction multi-modal activation requires the Berger (1982) Intersection-Union Test across all $`M`$ one-sided marginal $`p`$-values:

   ```math
   p_{\text{IUT},k}^+ = \max_{1 \le m \le M} p_k^{(m),+}, \qquad p_{\text{IUT},k}^- = \max_{1 \le m \le M} p_k^{(m),-}, \qquad p_{\text{IUT},k} = \min\!\left(1.0, \; 2 \min\!\left(p_{\text{IUT},k}^+, \, p_{\text{IUT},k}^-\right)\right).
   ```

3. **Signed Cross-Modal Discordance ($`\mathbf{c}_{\text{disc}} = (-1, +1)^\top`$ on `(primary, secondary)`):**

   ```math
   \hat{\Delta}_{\text{disc},k} = \hat{\theta}_k^{(\text{sec})} - \hat{\theta}_k^{(\text{pri})}, \qquad V_{\text{disc},k} = \mathbf{c}_{\text{disc}}^\top \widehat{\Sigma}_{\text{post},k} \mathbf{c}_{\text{disc}} + \gamma_{\text{diff}}^2.
   ```

   Equal additive donor biological noise shared on complete paired support cancels exactly inside $`\mathbf{c}_{\text{disc}}^\top \widehat{\Sigma}_{\text{CR2},k} \mathbf{c}_{\text{disc}}`$ when both modalities share the same nuisance smoother (e.g. `W=None` or identical selected $`\hat{\lambda}`$), and cancels approximately up to first-stage regularization differences $`\hat{\ell}^{(1)} - \hat{\ell}^{(2)}`$ when GCV selects distinct penalties per modality.
4. **Mutually Exclusive State Classification (BH FDR $`\alpha`$, default `0.05`, modality-agnostic labels):**
   - If not `testable`: `"untestable"`.
   - Else if $`q_{\text{disc},k} \le \alpha`$: `"opposite_regulation"` if $`\hat{\theta}_k^{(\text{pri})} \hat{\theta}_k^{(\text{sec})} < 0`$ with non-trivial opposite support (both significant, neither marginally significant, or the non-significant modality $`\ge 0.5\times`$ the significant magnitude, adopting the `v2.0` `mechanistic_decomposition` noise-flip guard so a zero-effect primary modality with random negative noise is not mislabeled opposite); else `"translational_buffered"` if $`|\hat{\theta}_k^{(\text{sec})}| < |\hat{\theta}_k^{(\text{pri})}|`$, else `"post_transcriptionally_amplified"`.
   - Else ($`q_{\text{disc},k} > \alpha`$): `"concordant"` if $`\hat{\theta}_k^{(\text{pri})} \hat{\theta}_k^{(\text{sec})} > 0`$ and (($`q_{\text{conc},k} \le \alpha`$ and ($`\max(q_k^{(\text{pri})}, q_k^{(\text{sec})}) \le 2\alpha`$ or $`q_{\text{IUT},k} \le \alpha`$)) or ($`q_k^{(\text{pri})} \le \alpha`$ and $`q_k^{(\text{sec})} \le \alpha`$)); else `"primary_only"` ($`q_k^{(\text{pri})} \le \alpha < q_k^{(\text{sec})}`$, corresponding to `rna_only` for RNA-Protein), `"secondary_only"` ($`q_k^{(\text{sec})} \le \alpha < q_k^{(\text{pri})}`$, corresponding to `protein_only`), `"opposite_regulation"` ($`q_k^{(\text{pri})}, q_k^{(\text{sec})} \le \alpha`$ with opposite sign), or `"unchanged"`.
5. **Unified `DonorEvidence`, `RV_CR2*`, & Layer 2 Replay:** For any contrast $`\mathbf{c}`$, donor scores $`s_{d,k}^{(\mathbf{c})} = \sum_{m : d \in \mathcal{O}_{k,m}} c_m \tilde{D}_{d,k}^{(m)} \tilde{Y}_{d,k}^{(m)} / J_k^{(m)}`$ satisfy $`\sum_{d=1}^P s_{d,k}^{(\mathbf{c})} = \hat{\Delta}_k^{(\mathbf{c})}`$ identically, powering wild sign-flip / `SPA-CR2` companion p-values, optional unmoderated `RV_CR2*` breakdown bounds via `cr2_robustness_frontier` on the exact second-stage regression $`[\mathbf{1}, \tilde{\mathbf{D}}]`$ (computed on complete shared contrast support; returns `NaN` under heterogeneous modality missingness rather than certifying a mismatched surrogate, and recomputed automatically whenever `generate_module_receipt(..., alpha=...)` changes $`\alpha`$), and standalone `generate_module_receipt` / `verify_receipt_replay`.

---

## 3. Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **External Module Provenance Required:** Any module weights learned from the evaluation cohort without strict donor-disjoint splitting violate $`\mathbb{E}[\zeta_{d,k}^{(m)} \mid D_d, W_d] = 0`$ and inflate false positives. QuickMAFFS blocks unapproved provenance strings with `ValueError`; callers MUST supply genuinely external frozen loadings.
2. **Positivity / Confounder Overlap & Single-Donor Leverage:** DML requires $`\mathrm{Var}(D \mid W) > 0`$ in every training fold ($`|\mathcal{T}_{-\ell,k,m}| \ge 4`$, positive training $`D`$ variance) and adequate overlap ($`J_k^{(m)} / S_{DD,k}^{(m)} \ge 0.05`$, $`\max_d h_{d,k}^{(m)} < 0.80`$). Violating modules are marked `testable = False` with explicit `untestable_reason` (`"insufficient_fold_support"`, `"overlap_violation"`, or `"leverage_violation"`).
3. **Minimum Shared Donor Count ($`P_{\text{shared},k} \ge 6`$):** Cohorts with $`P_{\text{shared},k} < 6`$ are refused (`"insufficient_shared_donors"`). Modules with $`6 \le P_{\text{shared},k} \le 9`$ automatically downgrade to explicit leave-one-donor-out ($`L = P`$) linear GCV-Ridge with $`\mathrm{df}_{\max} \le \min(n_{\text{tr}} - 2, P_{\text{shared},k} - 3)`$ (reported per module in `n_folds_module` and `basis_module`); nonlinear `"spline"`/`"quadratic"` nuisance learners require $`P_{\text{shared},k} \ge 10`$.
4. **Unmeasured Modality-Specific Confounding & Scale Comparability:** Equal additive donor confounders cancel in $`\hat{\Delta}_{\text{disc},k}`$ only on matched support and comparable units (when modalities differ in physical units, e.g., `log2(CPM+1)` RNA vs `logit(PSI)` splicing, apply label-blind `standardize_features=True` so discordance compares SD-scale effect sizes; note that pre-split cohort-wide standardization operates strictly on outcome $`Y`$ without accessing $`D`$ or $`W`$). Unmeasured modality-specific confounders (such as sample proteolysis or RNA degradation) do not cancel and should be audited with `compute_rv_cr2=True` and explicit `gamma_diff`. Note that on strongly unbalanced or depth-confounded observational cohorts, worst-case `RV_CR2*` can be far stricter than standard point-estimate `RV` because an adversarial confounder can target high-leverage specimens to compress Bell-McCaffrey df.
5. **Cross-Fitted Wild Sign-Flip Scope & Approximate Calibration Under Unequal Supports:** Primary inference uses the Bell-McCaffrey Student-$`t`$ / HTZ $`F`$ CR2 calibration (approximate under heterogeneous modality supports where cross-modal HC2 residual products depend on projector overlaps). Exported `p_concordant_exact` / `p_concordant_spa` are asymptotic wild-score companions, because cross-fitted nuisance fits and global residual centering ($`\sum_d \tilde{Y}_d = 0`$) induce $`O(1/P)`$ cross-donor dependence even when $`W`$ is empty.

---

## 4. Independent Textbook Reference Script (`audits/verify_receipt_06_crossmodal.py`)

`audits/verify_receipt_06_crossmodal.py` enforces `sys.modules["scipy"] = None` and independently recomputes NaN-safe signed external module aggregation, $`L`$-fold training-only GCV-Ridge Robinson DML, exact intercept+slope leverage $`h_{d,k}^{(m)}`$, Bell-McCaffrey $`\text{df}_{\text{BM}}`$, full $`M \times M`$ CR2 covariance $`\widehat{\Sigma}_{\text{CR2},k}`$, Omnibus HTZ Wald + $`F`$, signed discordance, `RV_CR2*`, and isolated Layer 2 receipt replay:

```text
$ python audits/verify_receipt_06_crossmodal.py
[PASS] 1. NaN-safe signed external module aggregation parity (err=0.00e+00)
[PASS] 2-3. Robinson DML-CR2 parity (theta=1.11e-16, h=1.11e-16, Sigma=8.67e-18, df_BM=1.78e-15, omni_rel=1.72e-15, disc=1.39e-17, iut=0.00e+00)
[PASS] 4. Layer 2 module receipt replay verified (p_spa=1.541e-05, rv_cr2=0.1871)
[PASS] 5. v4.0 Batched BLAS-DGEMM & multi-mask parity (theta=1.80e-16, Sigma=9.71e-17, p_omni=2.22e-16)
```

### 4.1 QuickMAFFS v4.0 Batched BLAS-DGEMM Acceleration & Exact Parity

In QuickMAFFS `v4.0.0`, `run_crossmodal_dml_cr2` eliminates the outer Python `for k in range(K):` bottleneck by:
1. Grouping `(k, m)` tasks sharing an observation mask, fold partition, and nuisance basis, projecting all `B` features onto the fold thin-SVD basis via single BLAS `DGEMM` calls (`Y_c @ U`, `Z2 @ shrink_r2`, `Z @ W_proj`) in `_gcv_ridge_predict_batch`.
2. Batching partial-missingness linear-basis masks across `L` folds via batched thin SVD (`_batch_linear_multimask_oof`, avoiding normal-equation Gram squaring) and vectorized descending-lambda GCV selection (`_select_gcv_lambdas_batch`) with exact `1e-12` sequential tie-breaking on near-tied rows.
3. Vectorizing `M x M` CR2 covariances, batched `eigh` Omnibus HTZ $`F`$-tests, marginal Student-$`t`$ / scale-propagated $`p`$-values, IUT directional concordance, and exact rank-2 batched Bell-McCaffrey contrast degrees of freedom (`_bell_mccaffrey_df_contrasts_batch`).

On held-out **Gill 2014 `SRP044668`** (`56` specimens, `6,566` paired RNA + Splicing genes across `1,043` unique splicing masks, `6,544` testable, `W = [log10(lib_RNA), log10(lib_Jx)]`, `seed=309`):
- **Wall-clock speedup (`compute_wild_signflip=False`):** dropped from `32.72 s` (`v3.0` single-load; `67.02 s` under multi-worker contention) to **`1.02 s`** (`32.0x` faster vs `v3.0` Receipt 06 baseline; `0.95 s` avg across 3 synced nulls; `107 ms` for 10 curated modules with wild sign-flips), while matching all `4,178` Omnibus, `143` IUT, and `1,987` discordant calls and holding **`[0, 0, 0]` BH FPs** across all 3 synchronized null permutations.
- **Exact numerical parity vs `v3.0` across all `6,544` testable genes:** `max |Delta theta| = 6.71e-14`, `max |Delta Sigma_CR2| = 3.78e-14`, `max |Delta h| = 1.02e-14`, `max |Delta df_BM| = 5.58e-13`, `max |Delta p_omni| = 4.15e-14`, `max |Delta p_conc| = 8.53e-14`, `max |Delta p_iut| = 6.63e-14`, `max |Delta p_disc| = 1.28e-13`, `max rel |Delta wald_omni| = 1.49e-13` (identical `testable` and `state` labels across `6,566 / 6,566` genes).

All unit/integration tests in `tests/test_v3_crossmodal_dml.py`, `tests/test_v4_perturb_and_dml.py`, and `tests/test_multiomic.py` pass with zero regressions and verified zero-SciPy subprocess execution.

---

## 5. Finite-Sample Null Calibration Proof

| Null Stress Regime | Design & Confounding | Modules / Features | Omnibus BH FPs (`q<=0.05`) | Concordant / IUT BH FPs | Discordant BH FPs | Nominal FPR (`p<=0.05`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Correlated Confounded Null (Linear `D`, 300 MC reps) | $`P=60`$, $`\rho=0.7`$, linear $`W \in \mathbb{R}^2`$ | `300` independent draws | `0` | `0` | `0` | `0.055` omni / `0.063` conc / `0.040` disc |
| Correlated Confounded Null (Probit Binary `D`, 500 modules) | $`P=60`$, $`\rho=0.7`$, heterogeneous $`W`$ loadings | `500` modules | `0` (`0/500`) | `0` / `0` | `0` | `<= 0.09` (`0.056` at `K=1000`) |
| Nonlinear Confounder Stress Null (`basis="spline"`) | $`P=60`$, $`\rho=0.7`$, $`1.5(W_0^2 - 1) + 1.2\sin(1.5 W_1)`$ | `40` modules | `0` (vs `>= 20` naive `W=None`) | `0` | `0` | Calibrated (`0` BH FPs) |
| Held-Out `Gill 2014 SRP044668` 3x Sync Nulls (Module Panel) | `56` matched specimens, arm-stratified `seed=309` | `10` canonical modules | `[0, 0, 0]` | `[0, 0, 0]` / `[0, 0, 0]` | `[0, 0, 0]` | `0` RNA & `0` Splicing FPs |
| Held-Out `Gill 2014 SRP044668` 3x Sync Nulls (Singleton Genes) | `56` matched specimens, arm-stratified `seed=309` | `6,566` paired genes | `[0, 0, 0]` | `[0, 0, 0]` / `[0, 0, 0]` | `[0, 0, 0]` | Strict `0` FPs across all 3 splits |

---

## 6. Paired `v3` vs `v2` Empirical Delta (Synthetic Veil + Held-Out `Gill 2014 SRP044668`)

### 6.1 Synthetic Coordinated-Veil Proof (`tests/test_v3_crossmodal_dml.py`)

In a confounded `60`-donor paired RNA + Protein cohort (`1,200` genes = `40` externally frozen 30-gene modules, cross-modal donor noise $`\rho = 0.70`$, pretreatment confounders $`W \in \mathbb{R}^2`$ driving both $`D`$ and expression):
- **Subtle Coordinated 30-Gene Program (`+0.25 SD/gene` in both RNA and Protein):** Marginal gene-level BH (even with exact OLS adjustment for $`W`$) calls **`0 / 30`** RNA genes and **`0 / 30`** Protein genes individually. Cross-Modal `DML-CR2` cleanly recovers the module at `FDR <= 0.05` across Omnibus HTZ, Average Concordance, and strict IUT Directional Concordance (`state = "concordant"`).
- **Post-Transcriptional Discordance 30-Gene Module (`RNA = 0.0`, `Protein = +0.35 SD/gene`):** Cleanly recovered by `DML-CR2` at `q_omnibus <= 0.05` and `q_discordant <= 0.05` (`is_discordant = True`, `state = "post_transcriptionally_amplified"`).
- **38 Correlated Confounded Null Modules:** **`0 / 38`** BH false positives across Omnibus, Concordant, IUT, and Discordant tests.
- **Shared-Donor Noise Cancellation Delta vs Scalar-$`\rho`$ `v2.0`:** Under shared additive donor variance ($`\sigma_u = 5.0`$, $`\sigma_\varepsilon = 0.1`$, true discordance $`-0.6`$), `DML-CR2` estimates module-specific $`\hat{\rho}_k > 0.99`$ directly from donor influence vectors $`\boldsymbol{\phi}_{d,k}^{\text{CR2}}`$, slashing discordance SE from `> 1.0` marginal SE to `< 0.15` (`p_disc < 1e-5`, `state = "translational_buffered"`).

### 6.2 Held-Out Real Paired Multi-Omic Cohort: `Gill 2014 SRP044668` (`39` Glioma Core vs `17` Normal Brain, `56` Unique Specimens)

Evaluated ONCE on `$QUICKMAFFS_DATA_ROOT/recount3_sra_gbm/SRP044668` (`BJ031` technical runs deduplicated identically to Wave 0) pairing label-blind `log2(CPM + 1)` RNA expression (`22,904` filtered genes) with label-blind canonical major-junction `logit(PSI)` alternative splicing (`6,587` mapped genes, `6,566` common HGNC symbols), adjusting for specimen-level sequencing depth $`W = [\log_{10}(\text{lib}_{\text{RNA}}), \log_{10}(\text{lib}_{\text{Jx}})]`$ across `10` externally frozen canonical neuro-biology / glioma modules (`provenance="curated"`, `standardize_features=True`, `min_coverage=0.15`):

| Externally Frozen Module (`curated`) | Matched (RNA / Spl) | $`\hat{\theta}_{\text{RNA}}`$ (`q_RNA`) | $`\hat{\theta}_{\text{Spl}}`$ (`q_Spl`) | `q_Omni` | `q_IUT` | `q_Disc` | `DML-CR2` State |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Extracellular_Matrix_EMT` | `25/25` / `13/25` | `+1.203` (`5.03e-7`) | `+0.610` (`6.41e-4`) | `6.12e-6` | `6.41e-4` | `3.41e-4` | `translational_buffered` |
| `Microglia_Innate_Immune` | `20/20` / `16/20` | `+1.920` (`1.52e-6`) | `+0.638` (`1.12e-2`) | `7.75e-6` | `1.12e-2` | `1.88e-5` | `translational_buffered` |
| `Spliceosome_RNA_Processing` | `25/25` / `24/25` | `+0.884` (`3.67e-5`) | `+0.123` (`2.81e-1`) | `4.39e-5` | `3.16e-1` | `4.79e-3` | `translational_buffered` |
| `Housekeeping_Ribosomal_Control` | `20/20` / `9/20` | `+1.810` (`5.96e-6`) | `+0.276` (`7.42e-2`) | `4.39e-5` | `8.66e-2` | `1.09e-4` | `translational_buffered` |
| `Neuronal_Synaptic_Transmission` | `25/25` / `19/25` | `-1.618` (`7.84e-6`) | `-0.646` (`1.78e-4`) | `4.54e-5` | `1.78e-4` | `1.09e-4` | `translational_buffered` |
| `Cell_Cycle_Mitotic_G2M` | `25/25` / `7/25` | `+1.326` (`2.05e-5`) | `+0.715` (`1.02e-2`) | `2.17e-4` | `1.02e-2` | `2.74e-2` | `translational_buffered` |
| `Astrocyte_Reactive_Gliosis` | `20/20` / `15/20` | `+0.495` (`2.46e-2`) | `-0.278` (`1.42e-1`) | `4.85e-4` | `1.00e+0` | `1.26e-4` | `opposite_regulation` |
| `Angiogenesis_Hypoxia_VEGF` | `20/20` / `10/20` | `+0.661` (`3.10e-3`) | `+0.175` (`3.77e-1`) | `9.52e-3` | `4.19e-1` | `2.47e-2` | `translational_buffered` |
| `Oxidative_Phosphorylation` | `20/20` / `12/20` | `-0.790` (`9.43e-3`) | `-0.388` (`2.94e-2`) | `1.69e-2` | `3.53e-2` | `1.33e-1` | `concordant` |
| `Oligodendrocyte_Myelin` | `20/20` / `13/20` | `-0.317` (`2.00e-1`) | `-0.567` (`1.37e-2`) | `2.91e-2` | `2.86e-1` | `2.93e-1` | `secondary_only` |

**Key Biological & Paired `v3` vs `v2` Highlights:**
- **Module-Level Biological Resolution:** Across the `10` externally frozen modules, `DML-CR2` identifies `10/10` Omnibus discoveries (`q_Omni <= 0.05`) vs `9` RNA-only and `6` Splicing-only, `5` strict IUT directionally concordant programs (`Extracellular_Matrix_EMT`, `Neuronal_Synaptic_Transmission`, `Cell_Cycle_Mitotic_G2M`, `Microglia_Innate_Immune`, `Oxidative_Phosphorylation`), `8` significant RNA-vs-Splicing discordant programs including **`Astrocyte_Reactive_Gliosis`** (`opposite_regulation`, RNA `+0.495` vs Splicing `-0.278`, `q_Disc = 1.26e-4`), and **`Oligodendrocyte_Myelin`** (`secondary_only`, RNA missed at `q = 0.200` while splicing loss `-0.567` drives `q_Omni = 0.0291`).
- **Gene-Level Singleton Comparison (`v3` `DML-CR2` vs `v2.0` Summary Fusion):** On `6,566` paired common genes (strictly label-blind cohort-wide splicing coverage filter `>= 12` specimens at `>= 10` reads, avoiding Wave 0's arm-aware `min_samples_per_arm=6` filter that produced `5,663` genes; `6,544` testable, `32.72 s`), `v3` `DML-CR2` (adjusting for paired library-depth confounding $`W`$ via donor cross-fitting) discovers `4,178` Omnibus genes (`4,031` RNA, `965` Splicing), `143` strict IUT same-direction genes, and `1,987` signed RNA-vs-Splicing discordant genes (`670` opposite regulation, `1,127` RNA-buffered, `190` splicing-amplified) while holding **`[0, 0, 0]` FPs** on all 3 synchronized arm-stratified null permutations (vs `v2.0`'s unadjusted `4,793` omnibus / `3,721` Stouffer concordant calls on `5,663` genes using a single scalar $`\hat{\rho} = -0.0552`$, which had `[1, 1, 0]` splicing null FPs and lacked donor-level confounder adjustment or signed discordance decomposition).
- **Verified Layer 2 Receipt Replay (`Extracellular_Matrix_EMT`):**
  - Concordant contrast: `effect = +0.9067`, `se = 0.1088`, `stat = 8.337`, `df = 16.28`, `p_param = 2.85e-7`, `p_spa = 9.16e-8`, `sign_concordance = 82.1%`, `max_donor_influence = 13.19%`, `rv_cr2 = 0.0010` (strict worst-case leverage bound reflecting `17 vs 39` depth-confounded imbalance), `verify_receipt_replay = True`.
  - Discordant contrast: `effect = -0.5927`, `se = 0.1223`, `stat = -4.847`, `df = 16.28`, `p_param = 1.70e-4`, `p_spa = 2.38e-4`, `sign_concordance = 71.4%`, `max_donor_influence = 12.65%`, `verify_receipt_replay = True`.
