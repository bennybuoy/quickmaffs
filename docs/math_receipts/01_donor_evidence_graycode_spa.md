# Method Receipt 01: Unified DonorEvidence Tensor, Exact Gray-Code Randomization, and SPA-CR2 Saddlepoint Tail Calibration

**Component:** `native/quickmaffs_exact.cpp`, `quickmaffs/exact_inference.py`, `quickmaffs/receipts.py`  
**Verification Script:** `audits/verify_receipt_01_exact.py`  
**Constraint Standard:** Zero SciPy (`C++17` SIMD + pure `NumPy`/`math`), deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Multi-donor single-cell atlases, multi-section spatial transcriptomics cohorts, multi-center clinical survival studies, and small-sample wet-lab perturbation screens face a structural statistical dilemma between **pseudoreplication false positives** and **small-sample parametric Student-$`t`$ power loss**:

1. **Cell- and Spot-Level Pseudoreplication Catastrophe:** Treating thousands of cells or spatial spots from a handful of human donors as independent observations mistakes within-donor correlation for biological replication. In the frozen `v2.0` specialist benchmark (`benchmarks/v2_specialist_results.json`), cell-level `nebula` NBGMM leaks `376` donor-null false positives (`6.11%` FPR) on Kang et al. (2018) CD4 T cells (`10,389` cells, `P = 8` donors, `6,154` genes) and `20` false positives on CD14+ Monocytes (`5,385` cells). In spatial DLPFC (`7,027` spots, `7,660` genes across `4` sections from `P = 3` brains), single-slide `SPARK-X` calls `8` to `177` within-White-Matter spatially varying genes on unpermuted pure White Matter slides (driven by intrinsic tissue diffusion autocorrelation despite the absence of cortical layer boundaries). In clinical survival (`benchmarks/v2_specialist_results.json`), `survival::coxph` with `strata(tss) + cluster(tss)` leaks `[36, 28, 19, 91, 44]` within-hospital permutation-null false positives in TCGA LUAD (`N = 502`, `P = 33` hospitals) and `[391, 101, 120, 310, 68]` null false positives in TCGA BRCA (`N = 1,073`, `P = 40` hospitals) under unmoderated CR0/CR1 sandwich variance without Bell-McCaffrey small-cluster leverage adjustment and EB variance moderation.
2. **Parametric Heavy-Tail Ceiling at Small-to-Moderate $`P`$:** QuickMAFFS `v2.0` achieved `0` realised complete-null false positives across all 6 benchmark verticals (`0` discoveries at BH `q <= 0.05` on Kang 4v4 donor nulls, DLPFC random-WM split null, LUAD/BRCA 5x within-TSS survival nulls, Navarro HYE124 9x human nulls, and WT Pancreas 9v9 splicing null) via Bell-McCaffrey CR2 sandwich inference and `matrix_eb_cr2`. However, calibrating bounded Rademacher-flipped donor score sums against heavy-tailed Student-$`t(\text{df}_{\text{BM}})`$ distributions over-penalizes clean donor-consistent signals when $`P \in [6, 40]`$. Specifically, conditional on fixed nonzero score magnitudes ($`\sum_{d=1}^P s_{dg}^2 > 0`$ with $`P_g^+`$ nonzero donors), a sum of $`P`$ independent fair Rademacher-flipped donor scores $`T_g(\varepsilon) = \sum_{d=1}^P \varepsilon_d s_{dg}`$ has **negative standardized fourth cumulant (excess kurtosis)** $`\kappa_{4,g} = -2 \sum_{d=1}^P s_{dg}^4 / (\sum_{d=1}^P s_{dg}^2)^2 \in [-2, -2/P_g^+] < 0`$ (strictly sub-Gaussian, compactly supported on $`[-\sum_d |s_{dg}|, +\sum_d |s_{dg}|]`$), whereas Student-$`t(\nu)`$ has **positive excess kurtosis** $`+6/(\nu - 4) > 0`$ for $`\nu > 4`$ (and infinite fourth moment for $`\nu \le 4`$). On Kang CD4 T cells (`P = 8` paired donors), paired pseudobulk CR2 calls `637` DE genes vs `1,414` for cell-CSR Matrix-EB; on CPTAC6 `3v3` proteomics (`704` proteins, `20` UPS1 positives), `proDA` Wald-$`t`$ calls `0/20` positives (`0.0%` recall) while QuickMAFFS `v2.0` calls `8/20`.
3. **Opaque Inference Without Per-Donor Auditability:** Biologists and biostatisticians reviewing a discovery (`q < 0.05`) need to inspect every biological donor's exact sample count $`n_{dg}`$, local contrast $`\hat{\beta}_{dg}`$, precision weight $`w_{dg}`$, orthogonalized score $`s_{dg}`$, and leave-one-donor-out jackknife stability $`p_g^{(-d)}`$, with a 15-line zero-dependency script that reproduces the exact $`p`$-value to 11+ digits.

Receipt 01 establishes three unified mathematical primitives for QuickMAFFS `v3.0`:
- The **`DonorEvidence` tensor**, reducing Huberized GLM-NB, Precursor Huber-LMM proteomics, right-censored Cox PH survival, and Quasi-Multinomial/Beta-Binomial splicing to one common additive per-donor score algebra stored in contiguous `[P x G]` Structure-of-Arrays (SoA) layout;
- **Exact Gray-Code Sign-Flip ($`P \le 18`$) and Two-Arm Revolving-Door / Gosper Combinatorial Randomization**, updating 8 features per clock cycle in AVX-512 with exact tie accounting and rigorous nuisance-invariance guarantees;
- **Exact Symmetric-Score Saddlepoint Approximation (`SPA-CR2`)** (plus Skovgaard-Robinson tilted cumulants for unequal-arm permutations), matching exact combinatorial randomization tails across $`P > 18`$ donors in microseconds per genome without SciPy.

---

## 2. Exact Mathematical Specification

### 2.1 Unified `DonorEvidence` Tensor & Frisch-Waugh-Lovell Working Metric

Consider $`G`$ features ($`g \in \{1, \dots, G\}`$) measured across $`N`$ samples partitioned into $`P \ge 2`$ disjoint biological clusters/donors $`\mathcal{I}_1 \sqcup \dots \sqcup \mathcal{I}_P = \{1, \dots, N\}`$. Let $`\mathcal{O}_g \subset \{1, \dots, N\}`$ denote the active (finite/covered) observation set for feature $`g`$, so donor $`d`$ contributes $`n_{dg} = |\mathcal{I}_d \cap \mathcal{O}_g|`$ active observations ($`\sum_{d=1}^P n_{dg} = N_g`$).

Let $`X \in \mathbb{R}^{N \times F}`$ be the design matrix and $`c \in \mathbb{R}^F \setminus \{\mathbf{0}\}`$ a nonzero scalar contrast vector (scaled to target reporting units such as $`\log_2\text{FC}`$, $`\log\text{HR}`$, or $`\Delta\text{logit-PSI}`$) testing $`H_{0,g} : \theta_g := c^\top \beta_g = 0`$ (for a nonzero null $`c^\top \beta_g = \theta_0`$, choose any $`b_0 \in \mathbb{R}^F`$ satisfying $`c^\top b_0 = \theta_0`$ and absorb $`X b_0`$ into the linear-predictor offset $`\eta_{0,ig}`$ so the shifted hypothesis reduces identically to $`c^\top \tilde{\beta}_g = 0`$ across any GLM link).

#### Definition 2.1 (Nuisance-Orthogonalized Contrast Covariate and Donor Ledger Quantities)

For any converged working M-estimator (or constrained null-model fit under $`H_{0,g}`$) with positive-semidefinite working Hessian $`H_g = \sum_{d=1}^P M_{dg} \succeq 0`$ (where $`M_{dg} = \sum_{i \in \mathcal{I}_d} b_{ig} x_i x_i^\top`$ for diagonal working bread weights $`b_{ig} \ge 0`$ with $`b_{ig} = 0`$ for $`i \notin \mathcal{O}_g`$, or the profiled design information matrix in non-diagonal GLS / shared-risk-set Cox models below), verify weighted contrast estimability $`c \in \mathrm{range}(H_g)`$ ($`\|(I_F - H_g H_g^+) c\|_2^2 \le 10^{-16} \|c\|_2^2`$; features failing weighted estimability after zero-weight masking are marked `testable = False`). With Moore-Penrose pseudoinverse $`B_g = H_g^+`$ on $`\mathrm{range}(H_g)`$ and contrast dual vector $`v_g = B_g c \ne \mathbf{0}`$:

1. **Total Working Contrast Precision:**

   ```math
   W_g = \left(c^\top B_g c\right)^{-1} = \left(v_g^\top H_g v_g\right)^{-1} > 0.
   ```

2. **Nuisance-Orthogonalized Contrast Predictor (Diagonal Working Bread):**

   ```math
   \tilde{t}_{ig} = W_g \left(x_i^\top v_g\right) = \frac{x_i^\top B_g c}{c^\top B_g c}, \qquad i \in \{1, \dots, N\}.
   ```

   Whenever $`c \in \mathrm{range}(H_g)`$, $`\tilde{t}_g`$ satisfies two exact projection identities:
   - *Strict $`b_g`$-orthogonality to the nuisance subspace $`\ker(c^\top)`$:* For every $`\delta \in \mathbb{R}^F`$ with $`c^\top \delta = 0`$,

     ```math
     \sum_{i=1}^N b_{ig} (x_i^\top \delta) \tilde{t}_{ig} = W_g \delta^\top H_g H_g^+ c = W_g (\delta^\top c) = 0.
     ```

   - *Exact precision normalization:*

     ```math
     \sum_{i=1}^N b_{ig} \tilde{t}_{ig}^2 = W_g^2 \left(c^\top B_g H_g B_g c\right) = W_g^2 W_g^{-1} = W_g.
     ```

3. **Per-Donor Contrast Precision $`w_{dg}`$ and Contrast Leverage Share $`h_{dg}`$:**

   ```math
   w_{dg} = \sum_{i \in \mathcal{I}_d} b_{ig} \tilde{t}_{ig}^2 = W_g^2 \left(v_g^\top M_{dg} v_g\right) \ge 0, \qquad h_{dg} = \frac{w_{dg}}{W_g} \in [0, 1], \qquad \sum_{d=1}^P w_{dg} = W_g, \quad \sum_{d=1}^P h_{dg} = 1.
   ```

4. **Orthogonalized Per-Donor Score Contribution $`s_{dg}`$ and Local Contrast $`\hat{\beta}_{dg}`$:**
   - **Working-Fit Influence Form (Additive Decomposition of $`\hat{\theta}_g = c^\top \hat{\beta}_g`$):** Let $`g_{dg}^{\text{fit}} \in \mathbb{R}^F`$ be donor $`d`$'s total M-estimation score vector at the converged full fit $`\hat{\beta}_g`$, satisfying the estimating equation $`\sum_{d=1}^P g_{dg}^{\text{fit}} = \mathbf{0}`$, and let $`\tilde{v}_g`$ be the contrast dual ($`\tilde{v}_g = \tilde{A}_g^{-\top} c`$ when Stefanski-Boos dispersion coupling is active, else $`\tilde{v}_g = v_g`$). Define:

     ```math
     s_{dg} = h_{dg} \hat{\theta}_g + \tilde{v}_g^\top g_{dg}^{\text{fit}}, \qquad \hat{\beta}_{dg} = \begin{cases} \dfrac{s_{dg}}{h_{dg}} = \hat{\theta}_g + \dfrac{\tilde{v}_g^\top g_{dg}^{\text{fit}}}{h_{dg}} & \text{if } w_{dg} > 0, \\ \text{NaN} & \text{if } w_{dg} = 0. \end{cases}
     ```

     Summing over $`d = 1, \dots, P`$ yields the **exact additive ledger identity**:

     ```math
     T_{\text{obs},g} := \sum_{d=1}^P s_{dg} = \left(\sum_{d=1}^P h_{dg}\right) \hat{\theta}_g + \tilde{v}_g^\top \left(\sum_{d=1}^P g_{dg}^{\text{fit}}\right) = \hat{\theta}_g,
     ```

     and whenever zero-precision donors satisfy $`s_{dg} = 0`$ (automatic in uncoupled models where $`M_{dg} = 0 \implies x_i^\top v_g = 0`$ on $`\{i \in \mathcal{I}_d : b_{ig} > 0\}`$), $`\left(\sum_{d: w_{dg} > 0} w_{dg} \hat{\beta}_{dg}\right) / W_g = \hat{\theta}_g`$. In the uncoupled working system ($`\tilde{v}_g = v_g`$), defining IRLS working responses $`y_{ig}^{\text{work}} = x_i^\top \hat{\beta}_g + u_{ig}(\hat{\beta}_g)/b_{ig}`$ on active observations $`\mathcal{I}_{d,+} = \{i \in \mathcal{I}_d : b_{ig} > 0\}`$ and nuisance-only predictor $`\hat{\eta}_{ig}^{(0)} = x_i^\top \hat{\beta}_g - \tilde{t}_{ig} \hat{\theta}_g \in X(\ker c^\top)`$ gives $`\hat{\beta}_{dg} = \left(\sum_{i \in \mathcal{I}_{d,+}} b_{ig} \tilde{t}_{ig} (y_{ig}^{\text{work}} - \hat{\eta}_{ig}^{(0)})\right) / w_{dg}`$ as donor $`d`$'s exact local weighted regression slope on the nuisance-partialled working response.
   - **Constrained Null-Score Form (Null-Subspace CR2 Score for Randomization):** Let $`(\hat{\beta}_{g,0}, b_{ig}^{(0)}, u_{ig}^{(0)})`$ be evaluated at the contrast-constrained null fit $`c^\top \beta_{g,0} = 0`$, with null design $`X_0`$ ($`\mathrm{col}(X_0) = X(\ker c^\top)`$). On active observations $`\mathcal{I}_{d,+} = \{i \in \mathcal{I}_d : b_{ig}^{(0)} > 0\}`$ with $`W_{0,d} = \mathrm{diag}(b_{ig}^{(0)})_{i \in \mathcal{I}_{d,+}}`$ and whitened null-design hat block $`H_{0,dd,g} = W_{0,d}^{1/2} X_{0,\mathcal{I}_{d,+}} (X_0^\top W_0 X_0)^+ X_{0,\mathcal{I}_{d,+}}^\top W_{0,d}^{1/2}`$, Bell-McCaffrey cluster CR2 applies the matrix inverse square root $`(I_{|\mathcal{I}_{d,+}|} - H_{0,dd,g})^{+1/2}`$ to the whitened null score vector before projecting onto the contrast direction (verifying zero unit-eigenvalue projection along $`W_{0,d}^{1/2} \tilde{t}_{\mathcal{I}_{d,+},g}^{(0)}`$):

     ```math
     s_{dg}^{(0)} = \frac{1}{W_g^{(0)}} \left(W_{0,d}^{1/2} \tilde{t}_{\mathcal{I}_{d,+},g}^{(0)}\right)^\top \left(I_{|\mathcal{I}_{d,+}|} - H_{0,dd,g}\right)^{+1/2} \left(W_{0,d}^{-1/2} u_{\mathcal{I}_{d,+},g}^{(0)}\right), \qquad T_{\text{obs},g}^{(0)} = \sum_{d=1}^P s_{dg}^{(0)},
     ```

     which simplifies to scalar division by $`\sqrt{1 - h_{dg}^{\text{nuis}}}`$ when $`|\mathcal{I}_{d,+}| = 1`$ or when $`W_{0,d}^{1/2} \tilde{t}_{\mathcal{I}_{d,+},g}^{(0)}`$ is an eigenvector of $`H_{0,dd,g}`$ with eigenvalue $`h_{dg}^{\text{nuis}} < 1`$. In fixed-weight unadjusted linear models without nuisance leverage adjustment, $`\tilde{t}_g \perp_{b_g} X_0 \implies \hat{\gamma}_{\text{full},g} \equiv \hat{\gamma}_{\text{null},g}`$, so unadjusted $`s_{dg}`$ and $`s_{dg}^{(0)}`$ coincide identically.

#### Modality-Specific Instantiations of `DonorEvidence`

| Modality | Working Bread / Information Operator $`H_g`$ | Donor Score Contribution & Coupling | Full-Matrix CR2 Residual $`e_{dg}^{\text{CR2}}`$ ($`V_{\text{CR2},g} = \sum_d (e_{dg}^{\text{CR2}})^2`$) |
| :--- | :--- | :--- | :--- |
| **Huberized GLM-NB** (`huber_nb.py`) | Diagonal $`b_{ig} = w_i^{\text{Mal}} \dfrac{\mu_{ig}^2}{\mu_{ig} + \phi_{ig}\mu_{ig}^2} m(\mu_{ig}, \phi_{ig}, c_H)`$, $`H_g = X^\top \mathrm{diag}(b_g) X`$ | $`u_{ig} = w_i^{\text{Mal}} \dfrac{\mu_{ig}}{\sqrt{\mu_{ig} + \phi_{ig}\mu_{ig}^2}} (\psi_{c_H}(r_{ig}) - a_{ig})`$ + Stefanski-Boos $`\psi_{\phi,ig}`$ | $`v_{\text{sb},g}^\top (I_F - S_{dg})^{+1/2} B_g^{1/2} g_{dg}^{\text{SB}}`$, $`S_{dg} = B_g^{1/2} M_{dg} B_g^{1/2}`$, $`c_{\log_2} = (\ln 2)^{-1} c`$ |
| **Linear / Precursor Huber-LMM** (`peptide_proteomics.py`) | Diagonal $`b_{ig} = w_{ig}^H / \hat{\sigma}_g^2`$, or 1-stage non-diagonal GLS $`H_g = X_c^\top \Omega_{\text{run},g} X_c`$ with $`\Omega_{\text{run},g} = (\hat{\sigma}_{\text{run},g}^2 I_{N_c} + \hat{\sigma}_{\text{pep},g}^2 L_{\mu,g}^+)^{-1}`$ on connected runs $`\mathcal{S}_{gc}`$ | $`u_{ig} = w_{ig}^H (y_{ig} - x_i^\top \hat{\beta}_g) / \hat{\sigma}_g^2`$, or GLS donor projection $`\ell_{\mathcal{I}_d,g}^\top (\hat{\mu}_{\mathcal{I}_d,g} - X_{\mathcal{I}_d}\hat{\beta}_g)`$ with $`\ell_g = W_g \Omega_{\text{run},g} X_c B_g c`$ (when donors partition runs cleanly) | $`v_g^\top H_g^{1/2} (I_F - S_{dg})^{+1/2} B_g^{1/2} g_{dg}^{\text{fit}}`$ (reduces to $`(s_{dg} - h_{dg}\hat{\theta}_g)/\sqrt{1 - h_{dg}}`$ in diagonal 1D) |
| **Cox PH Survival** (`survival.py` + v3 Mundlak) | Shared-risk-set profiled Breslow information $`\mathcal{I}_{\text{prof},g} = \mathcal{I}_{\text{WW},g} - \mathcal{I}_{\text{W},\text{nuis},g} K_{\text{nuis},g}^+ \mathcal{I}_{\text{nuis},\text{W},g}`$ (Section 04.2.3; not diagonal $`\sum b_i x_i x_i^\top`$) | Hospital sum of Lin-Wei martingale residuals $`u_{ig}^{(0)} = \tilde{x}_{ig}^{\text{W}} M_i^{(0)} - \delta_i \bar{x}_{m(i),g}^{\text{W}} + w_i A_{m(i),g}^{(0)}`$ minus profiled nuisance score | Profiled hospital CR2 vector $`\mathcal{I}_{\text{prof},g}^{-1} (I - S_{h,g})^{+1/2} U_{h,\text{prof},g}^{(0)}`$ |
| **Splicing QL-CM / BB** (`splicing.py`) | Null Fisher weight $`w_{0,ji} = v_{0,ji}(1-\hat{\pi}_{ji}^{(0)})^2 + (\hat{\pi}_{ji}^{(0)})^2 \sum_{k \ne j} v_{0,ki}`$, or BB bread $`\frac{N_{ci}\hat{\pi}_{ji}(1-\hat{\pi}_{ji})}{1+(N_{ci}-1)\hat{\rho}_{ci}} m_{b,ji}`$ | Conditional-NB / BB working score $`r_{1,ji} - \hat{\pi}_{ji}^{(1)} \sum_k r_{1,ki}`$ on covered basis $`U_j`$ | Covered-subspace Bell-McCaffrey $`z_{dj}^{\text{CR2}}`$ (`_bb_ql_cr2_null_py`) moderated via `matrix_eb_cr2` |

#### Exact Leave-One-Donor-Out (LOO) Jackknife Algebra

QuickMAFFS distinguishes three mathematically distinct LOO operations (avoiding conflation between frozen-IRLS working deletion, precision-reweighted contrast shifts, and raw randomization score deletion):

1. **Full $`F \times F`$ Frozen-Working-System Delete-1 Identity (1-Step Sherman-Morrison-Woodbury Approximation to Refitting):**
   At the converged diagonal-bread working normal equations $`H_g \hat{\beta}_g = \sum_{d'=1}^P (M_{d'g} \hat{\beta}_g + g_{d'g}^{\text{fit}})`$ with weights frozen at the full fit, deleting donor $`d`$ yields $`(H_g - M_{dg}) \hat{\beta}_g^{(-d)} = (H_g - M_{dg}) \hat{\beta}_g - g_{dg}^{\text{fit}}`$. Whenever $`c \in \mathrm{range}(H_g - M_{dg})`$ (equivalently $`\|Q_{dg,\text{unit}}^\top v_{w,g}\|_2 = 0`$, permitting unit eigenvalues of $`S_{dg} = B_g^{1/2} M_{dg} B_g^{1/2}`$ in orthogonal nuisance directions while forbidding unit leverage along $`v_{w,g} = B_g^{1/2} c`$), the Moore-Penrose pseudoinverse $`(I_F - S_{dg})^+`$ on $`\mathrm{range}(H_g)`$ gives the exact frozen-system delete-1 contrast shift:

   ```math
   \hat{\theta}_g - \hat{\theta}_g^{(-d),\text{frozen}} = v_{w,g}^\top (I_F - S_{dg})^+ B_g^{1/2} g_{dg}^{\text{fit}}.
   ```

2. **Precision-Reweighted 1D Contrast Ledger LOO (When `precision_d` $`w_{dg} \ge 0`$ is Supplied with $`\sum_{d' \ne d} \mathbb{I}(w_{d'g} > 0) \ge 2`$):**
   With $`W_g = \sum_{d'=1}^P w_{d'g} > 0`$, $`h_{dg} = w_{dg} / W_g < 1`$, and $`\hat{\theta}_g = \sum_{d'=1}^P s_{d'g}`$:

   ```math
   \hat{\theta}_g^{(-d)} = \frac{\hat{\theta}_g - s_{dg}}{1 - h_{dg}} = \hat{\theta}_g - \frac{s_{dg} - h_{dg} \hat{\theta}_g}{1 - h_{dg}}, \qquad h_{d'g}^{(-d)} = \frac{h_{d'g}}{1 - h_{dg}}, \qquad s_{d'g}^{(-d)} = \frac{s_{d'g}}{1 - h_{dg}} \quad (d' \ne d).
   ```

   Under the working variance model $`\mathrm{Cov}(s^{(-d)}) \propto \mathrm{diag}(h_g^{(-d)})`$, the centered residual vector is $`s_g^{(-d)} - \hat{\theta}_g^{(-d)} h_g^{(-d)} = (I_{P-1} - h_g^{(-d)} \mathbf{1}^\top) s_g^{(-d)}`$, so the Bell-McCaffrey Satterthwaite matrix is:

   ```math
   K_g^{(-d)} = A_g^{(-d)} \left(I_{P-1} - h_g^{(-d)} \mathbf{1}^\top\right) \mathrm{diag}\!\left(h_g^{(-d)}\right) \left(I_{P-1} - \mathbf{1} (h_g^{(-d)})^\top\right) A_g^{(-d)} = A_g^{(-d)} \left[\mathrm{diag}\!\left(h_g^{(-d)}\right) - h_g^{(-d)} (h_g^{(-d)})^\top\right] A_g^{(-d)},
   ```

   where $`A_g^{(-d)} = \mathrm{diag}((1 - h_{d'g}^{(-d)})^{-1/2})`$ (guarded whenever $`h_{d'g}^{(-d)} < 1`$), yielding held-out CR2 variance $`V_{\text{CR2},g}^{(-d)} = \sum_{d' \ne d} (s_{d'g}^{(-d)} - h_{d'g}^{(-d)} \hat{\theta}_g^{(-d)})^2 / (1 - h_{d'g}^{(-d)})`$ and $`\text{df}_{\text{BM},g}^{(-d)} = (\mathrm{tr} K_g^{(-d)})^2 / \mathrm{tr}((K_g^{(-d)})^2)`$ (returning `NaN` / $`p = 1.0`$ if fewer than 2 active donors remain or $`V_{\text{CR2},g}^{(-d)} \le 0`$).
3. **Raw-Score Randomization LOO (`quickmaffs.exact_inference.leave_one_donor_out` on Exported `DonorEvidence.orth_scores`):**
   Operating directly on the `[P x G]` orthogonalized score array $`s_{dg}`$ without re-estimating nuisance weights, deleting donor $`d`$ forms the exact held-out score sum, held-out score standard error (summed directly over $`d' \ne d`$ to prevent catastrophic cancellation when $`|s_{dg}|`$ dominates), standardized score statistic, and signed score share:

   ```math
   T_g^{(-d)} = \sum_{d' \ne d} s_{d'g} = T_{\text{obs},g} - s_{dg}, \qquad \text{SE}_{\text{score},g}^{(-d)} = \sqrt{\sum_{d' \ne d} s_{d'g}^2}, \qquad z_g^{(-d)} = \begin{cases} T_g^{(-d)} / \text{SE}_{\text{score},g}^{(-d)} & \text{SE}_{\text{score},g}^{(-d)} > 0, \\ 0 & \text{SE}_{\text{score},g}^{(-d)} = 0, \end{cases}
   ```

   ```math
   \text{influence\_pct}_{dg} = \begin{cases} 100 \times \dfrac{s_{dg}}{T_{\text{obs},g}} & |T_{\text{obs},g}| > 0, \\ 100 \times \dfrac{|s_{dg}|}{\sum_{k=1}^P |s_{kg}|} & T_{\text{obs},g} = 0 < \sum_{k=1}^P |s_{kg}|, \\ 0 & \sum_{k=1}^P |s_{kg}| = 0, \end{cases}
   ```

   evaluating all $`P`$ held-out $`p`$-values $`p_g^{(-d)}`$ in a single batch-stacked `[P - 1, P * G]` C++ call to `exact_signflip_cr2` ($`P - 1 \le 18`$), `spa_signflip_cr2` ($`P - 1 > 18`$), or `exact_perm_2arm_cr2` (two-arm designs).

#### Memory Layout for Lockstep SIMD (`SoA` Tensor `[P x G]`)

In `native/quickmaffs_exact.cpp`, `orth_score` is stored as a contiguous row-major `double` array `S[P * G]` where element $`(d, g)`$ resides at `S[d * G + g]`. Across-feature lanes `g .. g + 7` within donor `d` are unit-stride contiguous, allowing one 512-bit load (`_mm512_loadu_pd`) and one fused multiply-add (`_mm512_fmadd_pd`) to update 8 features per Gray-code transition (4 features per AVX2 `_mm256_fmadd_pd` lane).

---

### 2.2 Exact Gray-Code Sign-Flip & Two-Arm Combinatorial Randomization

#### Theorem 2.1 (Studentized-to-Linear Monotonicity Equivalence)

1. **Rademacher Sign-Flip Monotonicity ($`P \ge 2`$):** For any fixed score vector $`s_g \in \mathbb{R}^P`$ with $`Q_g = \sum_{d=1}^P s_{dg}^2 > 0`$ and any sign configuration $`\varepsilon \in \{-1, +1\}^P`$, let $`T_g(\varepsilon) = \sum_{d=1}^P \varepsilon_d s_{dg} \in [-\sqrt{P Q_g}, +\sqrt{P Q_g}]`$. Because $`\sum_{d=1}^P (\varepsilon_d s_{dg})^2 = Q_g`$ is strictly constant across all $`2^P`$ sign configurations, the squared one-sample Student-$`t`$ statistic on the flipped scores $`\{\varepsilon_d s_{dg}\}_{d=1}^P`$ (adopting $`t_{\text{pair},g}^2(\varepsilon) := +\infty`$ whenever zero sample variance $`P Q_g = T_g(\varepsilon)^2 > 0`$ occurs at equal-magnitude saturation) satisfies:

   ```math
   t_{\text{pair},g}^2(\varepsilon) = \frac{(P - 1) T_g(\varepsilon)^2}{P Q_g - T_g(\varepsilon)^2} \in [0, +\infty].
   ```

   Since $`x \mapsto \frac{(P-1)x}{P Q_g - x}`$ is strictly increasing from $`[0, P Q_g]`$ onto $`[0, +\infty]`$, $`|t_{\text{pair},g}(\varepsilon)| \ge |t_{\text{pair},g}(\mathbf{1})|`$ holds **if and only if** $`|T_g(\varepsilon)| \ge |T_g(\mathbf{1})|`$.
2. **Two-Arm Pooled-Variance Permutation Monotonicity ($`n_0 \ge 1, n_1 \ge 1, n = n_0 + n_1 > 2`$):** For $`n`$ units with centered scores $`\tilde{r}_{ig} = r_{ig} - \frac{1}{n}\sum_{j=1}^n r_{jg}`$ ($`\sum_{i=1}^n \tilde{r}_{ig} = 0`$, $`Q_{\text{tot},g} = \sum_{i=1}^n \tilde{r}_{ig}^2 > 0`$) and any arm-1 subset $`\mathcal{A}_1 \subset \{1, \dots, n\}`$ of size $`|\mathcal{A}_1| = n_1`$, the arm-mean contrast is $`D_g(\mathcal{A}_1) = \frac{1}{n_1}\sum_{i \in \mathcal{A}_1} \tilde{r}_{ig} - \frac{1}{n_0}\sum_{i \notin \mathcal{A}_1} \tilde{r}_{ig} = \frac{n}{n_0 n_1} \sum_{i \in \mathcal{A}_1} \tilde{r}_{ig}`$, and the pooled two-sample $`t`$-statistic (with $`t_{\text{pooled},g}^2 := +\infty`$ if $`Q_{\text{tot},g} = \frac{n_0 n_1}{n} D_g(\mathcal{A}_1)^2`$) satisfies:

   ```math
   t_{\text{pooled},g}^2(\mathcal{A}_1) = \frac{(n - 2) \frac{n_0 n_1}{n} D_g(\mathcal{A}_1)^2}{Q_{\text{tot},g} - \frac{n_0 n_1}{n} D_g(\mathcal{A}_1)^2} \in [0, +\infty].
   ```

   Hence $`|t_{\text{pooled},g}(\mathcal{A}_1)| \ge |t_{\text{pooled},g}(\mathcal{A}_1^{\text{obs}})|`$ holds **if and only if** $`|\Sigma_g(\mathcal{A}_1)| \ge |\Sigma_g(\mathcal{A}_1^{\text{obs}})|`$ where $`\Sigma_g(\mathcal{A}_1) = \sum_{i \in \mathcal{A}_1} \tilde{r}_{ig}`$. *(Caveat: Welch unequal-variance $`t_{\text{Welch}}(\mathcal{A}_1)`$ when $`n_0 \ne n_1`$ is NOT strictly monotone in $`|\Sigma_g(\mathcal{A}_1)|`$; see Section 2.2.3 Regime III.)*

#### 2.2.1 Exact Gray-Code Sign-Flip Enumeration (`quickmaffs_exact_signflip_f64`, $`P \le 18`$)

- **Antipodal Quotient Symmetry:** Under $`\mathcal{E} = \{-1, +1\}^P`$ ($`|\mathcal{E}| = 2^P`$), $`T_g(-\varepsilon) = -T_g(\varepsilon) \implies |T_g(-\varepsilon)| = |T_g(\varepsilon)|`$. Fixing donor $`0`$ to $`\varepsilon_0 = +1`$ selects an exact transversal $`\mathcal{E}_+ = \{\varepsilon \in \{-1, +1\}^P : \varepsilon_0 = +1\}`$ of the quotient $`\mathcal{E} / \{\pm 1\}`$ of cardinality $`M = 2^{P-1}`$, containing the observed identity sign vector $`\varepsilon^{(0)} = (+1, +1, \dots, +1)`$ at $`k = 0`$.
- **Binary Reflected Gray-Code (BRGC) Single-FMA Update:** Let $`G(k) = k \oplus (k \gg 1)`$ for $`k = 0, 1, \dots, M - 1`$. Normalize each nonzero feature column by $`s_{\max,g} = \max_{0 \le d < P} |s_{dg}|`$ so $`u_{dg} = s_{dg} / s_{\max,g} \in [-1, +1]`$ is strictly scale-invariant and immune to float64 overflow/underflow. At $`k = 0`$, $`U_g^{(0)} = \sum_{d=0}^{P-1} u_{dg} = U_{\text{obs},g}`$ and $`\varepsilon_d^{(0)} = +1`$. For each step $`k \in \{1, \dots, M - 1\}`$, $`G(k)`$ and $`G(k-1)`$ differ in exactly one bit $`b_k = \mathrm{ctz}(k) \in \{0, \dots, P - 2\}`$, corresponding to mutable donor index $`d_k = b_k + 1 \in \{1, \dots, P - 1\}`$:

  ```math
  \varepsilon_{d_k}^{(k)} = -\varepsilon_{d_k}^{(k-1)}, \qquad U_g^{(k)} = U_g^{(k-1)} + \left(2 \, \varepsilon_{d_k}^{(k)}\right) u_{d_k, g}.
  ```

  To bound float64 accumulation drift across $`2^{17} = 131,072`$ additions, $`U_g^{(k)}`$ is resynchronized from $`\sum_{d=0}^{P-1} \varepsilon_d^{(k)} u_{dg}`$ every $`K_{\text{sync}} = 4096`$ steps (and whenever `||U^{(k)}| - |U_obs||` falls inside the worst-case IEEE-754 forward rounding band $`2 K_{\text{sync}} \epsilon_{\text{mach}} \sum_d |u_{dg}| \approx 1.8 \times 10^{-12} \sum_d |u_{dg}|`$, exact resummation $`\sum_d \varepsilon_d^{(k)} u_{dg}`$ prevents drift-induced rank flips).
- **Scale-Equivariant Tie Accounting & Minimum Achievable $`p`$-Values:** With strictly scale-invariant tolerance $`\tau_{\text{tol},g} = \tau_{\text{rel}} \sum_{d=0}^{P-1} |u_{dg}|`$ (default $`\tau_{\text{rel}} = 10^{-12}`$ on normalized $`u_{dg}`$, equivalent to $`10^{-12} S_{1,g}`$ in raw units across all positive scales $`\alpha \in (0, \infty)`$), partition $`\{0, \dots, M - 1\}`$ into:

  ```math
  b_{\text{strict},g} = \sum_{k=0}^{M-1} \mathbb{I}\!\left(|U_g^{(k)}| > |U_{\text{obs},g}| + \tau_{\text{tol},g}\right), \qquad b_{\text{tie},g} = \sum_{k=0}^{M-1} \mathbb{I}\!\left(\big||U_g^{(k)}| - |U_{\text{obs},g}|\big| \le \tau_{\text{tol},g}\right),
  ```

  and $`b_{\text{ge},g} = b_{\text{strict},g} + b_{\text{tie},g}`$. Because $`k = 0`$ ($`\varepsilon^{(0)} = \mathbf{1}`$) always satisfies $`|U_g^{(0)}| = |U_{\text{obs},g}|`$, $`b_{\text{tie},g} \ge 1`$ and $`b_{\text{ge},g} = b_{\text{other},g} + 1`$, where $`b_{\text{other},g} \in \{0, \dots, M - 1\}`$ counts non-identity exceedances/ties:

  ```math
  p_{\text{exact},g} = \frac{b_{\text{ge},g}}{M} = \frac{b_{\text{strict},g} + b_{\text{tie},g}}{2^{P-1}} = \frac{b_{\text{other},g} + 1}{(M - 1) + 1}, \qquad p_{\text{mid},g} = \frac{b_{\text{strict},g} + \frac{1}{2} b_{\text{tie},g}}{2^{P-1}}.
  ```

  - Let $`P_g^+ = \#\{d \in \{0, \dots, P - 1\} : |s_{dg}| > 0\}`$ be the active nonzero donor count, and for $`T_{\text{obs},g} \ne 0`$ ($`\sigma_{\text{obs},g} = \mathrm{sign}(T_{\text{obs},g})`$) let $`P_{+,g} = \#\{d : \sigma_{\text{obs},g} s_{dg} > 0\}`$ and $`P_{-,g} = \#\{d : \sigma_{\text{obs},g} s_{dg} < 0\}`$ ($`P_{+,g} + P_{-,g} = P_g^+`$). Any zero-score donor ($`s_{dg} = 0`$) multiplies every sign-sum multiplicity by $`2^{P - P_g^+}`$; moreover, fixing all $`P_{+,g}`$ concordant donors to their observed sign while flipping the $`P_{-,g}`$ discordant donors arbitrarily produces $`2^{P_{-,g}}`$ distinct quotient states in $`\mathcal{E}_+`$ all satisfying $`|T_g(\varepsilon)| \ge |T_{\text{obs},g}|`$. Thus $`p_{\text{exact},g} \ge 2^{1 - P_{+,g}}`$ universally, and the sharp design-attained minimum two-sided sign-flip $`p`$-value (achieved when $`P_{-,g} = 0`$, i.e., all $`P_g^+`$ active donors share one sign) is:

    ```math
    p_{\min,\text{two-sided}}(P_g^+) = \begin{cases} 1.0 & \text{if } P_g^+ \le 1, \\ 2^{1 - P_g^+} & \text{if } P_g^+ \ge 2 \end{cases} \quad \left(\text{equaling } 2^{1-P} \text{ when all } P \text{ donors have } s_{dg} \ne 0\right),
    ```

    and the minimum achievable one-sided sign-flip $`p`$-value over $`\mathcal{E}`$ is $`2^{-P_g^+}`$ ($`2^{-P}`$ when $`P_g^+ = P`$).
- **Deterministic Monte Carlo Sign-Flip Fallback ($`P > 18`$ or $`B < 2^{P-1}`$, Phipson & Smyth 2010):**
  Drawing $`B`$ independent uniform sign vectors $`\varepsilon^{(1)}, \dots, \varepsilon^{(B)} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\mathcal{E})`$ via seeded `xoshiro256++`:

  ```math
  p_{\text{MC},g} = \frac{b_{\text{ge},g}^{\text{MC}} + 1}{B + 1} \in \left[\frac{1}{B + 1}, \, 1\right], \qquad p_{\text{MC,mid},g} = \frac{b_{\text{strict},g}^{\text{MC}} + \frac{1}{2}\left(b_{\text{tie},g}^{\text{MC}} + 1\right)}{B + 1}.
  ```

#### 2.2.2 Exact Two-Arm Combinatorial Permutation (`quickmaffs_exact_perm_2arm_f64`)

Given $`n = n_0 + n_1`$ ($`n_0 \ge 1, n_1 \ge 1`$) exchangeable unit scores $`r_{0,g}, \dots, r_{n-1,g}`$ centered to $`\tilde{r}_{ig} = r_{ig} - \frac{1}{n}\sum_{j=0}^{n-1} r_{jg}`$ ($`\sum_{i=0}^{n-1} \tilde{r}_{ig} = 0`$) and scale-normalized by $`r_{\max,g} = \max_{0 \le i < n} |\tilde{r}_{ig}|`$ (returning $`p_{\text{exact}} = 1.0, b_{\text{tie}} = M_{2\text{-arm}}`$ whenever $`r_{\max,g} = 0`$), with observed arm-1 index set $`\mathcal{A}_1^{\text{obs}}`$ ($`|\mathcal{A}_1^{\text{obs}}| = n_1`$, $`\Sigma_{\text{obs},g} = \sum_{i \in \mathcal{A}_1^{\text{obs}}} \tilde{r}_{ig}`$):

- **Exhaustive Revolving-Door Enumeration ($`\binom{n}{n_1} \le B_{\max}`$):** Enumerate all $`M_{2\text{-arm}} = \binom{n}{n_1}`$ subsets $`\mathcal{A}_1^{(k)}`$ ($`k = 0, \dots, M_{2\text{-arm}} - 1`$). Using Knuth's Revolving-Door combination generator (minimal-change Gray code on $`\binom{[n]}{n_1}`$), each step $`k-1 \to k`$ swaps **strictly one** outgoing index $`i_{\text{out}}`$ for **strictly one** incoming index $`i_{\text{in}}`$ in a single FMA difference:

  ```math
  \Sigma_g^{(k)} = \Sigma_g^{(k-1)} + \left(\tilde{r}_{i_{\text{in}}, g} - \tilde{r}_{i_{\text{out}}, g}\right)
  ```

  *(unlike lexicographic Gosper bitmasks, which can flip multiple bits per step and would require iterating all set bits of `v_next ^ v`)*. With scale-invariant tolerance $`\tau_{\text{tol},g} = \tau_{\text{rel}} \max(r_{\max,g}, |\Sigma_{\text{obs},g}|)`$:

  ```math
  p_{\text{exact,2arm},g} = \frac{b_{\text{ge},g}}{M_{2\text{-arm}}} = \frac{b_{\text{strict},g} + b_{\text{tie},g}}{\binom{n}{n_1}}, \qquad p_{\text{mid,2arm},g} = \frac{b_{\text{strict},g} + \frac{1}{2} b_{\text{tie},g}}{\binom{n}{n_1}}.
  ```

- **Sharp Design-Only Minimum Achievable $`p`$-Values (Attained Under Generic Tie-Free Scores):**
  With extremal subset-sum tie multiplicity $`m_{\max,g} \ge 1`$, the feature-specific minimum is $`m_{\max,g} / \binom{n}{n_1}`$, yielding the sharp design-only lower bounds:
  - *One-sided test:* $`p_{\min,\text{one-sided}} = 1 / \binom{n}{n_1}`$ for all $`(n_0, n_1)`$.
  - *Two-sided test with unbalanced arms ($`n_0 \ne n_1`$, e.g. CLL `7 vs 6`, $`\binom{13}{7} = 1,716`$):* Because $`\mathcal{A}_1^c`$ has size $`n_0 \ne n_1`$, generic continuous scores attain their unique maximum $`|\Sigma_g(\mathcal{A}_1)|`$ at $`m_{\max,g} = 1`$ subset, yielding:

    ```math
    p_{\min,\text{two-sided}}(n_0 \ne n_1) = \frac{1}{\binom{n}{n_1}}.
    ```

  - *Two-sided test with balanced arms ($`n_0 = n_1 = n / 2`$, e.g. `3 vs 3`, $`\binom{6}{3} = 20`$):* Because $`\sum_{i=0}^{n-1} \tilde{r}_{ig} = 0`$, every $`n_1`$-subset $`\mathcal{A}_1`$ pairs with its disjoint $`n_1`$-complement $`\mathcal{A}_1^c`$ satisfying $`\Sigma_g(\mathcal{A}_1^c) = -\Sigma_g(\mathcal{A}_1) \implies |\Sigma_g(\mathcal{A}_1^c)| = |\Sigma_g(\mathcal{A}_1)|`$. Thus $`b_{\text{ge},g}`$ is always even ($`m_{\max,g} \ge 2`$), yielding:

    ```math
    p_{\min,\text{two-sided}}(n_0 = n_1) = \frac{2}{\binom{n}{n/2}} = \frac{1}{\binom{n-1}{n/2 - 1}}.
    ```

    *(Fixing unit $`0 \in \mathcal{A}_1`$ halves balanced two-sided enumeration to $`\binom{n-1}{n/2 - 1}`$ configurations with zero loss of exactness.)*
- **Fisher-Yates Partial-Shuffle Monte Carlo Fallback ($`\binom{n}{n_1} > B_{\max}`$):** Perform $`\min(n_0, n_1)`$ steps of deterministic Fisher-Yates index swaps per draw $`b \in \{1, \dots, B\}`$ and return $`p_{\text{MC},g} = (b_{\text{ge},g}^{\text{MC}} + 1) / (B + 1)`$.

#### 2.2.3 Validity & Nuisance-Invariance Conditions (Three Regimes)

| Regime | Design & Nuisance Structure | Fixed-Score No-Refit Validity | Required Estimator / Calibration Rule |
| :--- | :--- | :--- | :--- |
| **I. Exact Finite-Sample Group Equivariance** | Paired within-donor sign-symmetric errors ($`\mathcal{G} = \{\pm 1\}^P`$) or randomized two-arm / stratified-block designs ($`\mathcal{G} = \prod_s S_{n_s}`$) where **both** the joint null data law is $`\mathcal{G}`$-invariant **and** the null-fitted score vector transforms equivariantly ($`s(g \cdot Y) = g \cdot s(Y)`$) | **Exact finite-sample super-uniformity** $`\mathbb{P}_{H_0}(p_{\text{exact}} \le \alpha) \le \alpha`$ for all $`P \ge 2`$ without refitting | All normalization offsets, Winsorization scales, dispersions, and null nuisance fits MUST be $`\mathcal{G}`$-invariant under $`H_0`$ (e.g., pooled intercept + block strata). Any assignment-dependent step (such as per-arm dispersions $`\hat{\phi}_0 \ne \hat{\phi}_1`$ or covariate residualization against a non-constant $`Z`$) breaks equivariance unless refitted per transformation. |
| **II. Continuous Nuisance Covariates ($`Z_d`$)** | Unpaired or longitudinal donors with continuous covariates $`Z_d \in \mathbb{R}^r`$ ($`Z`$ non-constant across permutation orbits) and independent mean-zero heteroskedastic donor clusters | **Asymptotic / CR2 wild-score validity as $`P \to \infty`$** (finite-sample exactness holds only under conditionally symmetric Gaussian/sign-invariant donor errors when $`Z`$ is orthogonal) | Apply cluster-CR2 null-subspace adjustment $`(I - H_{0,dd})^{+1/2}`$ on null scores (Kline & Santos 2012). When $`P < 8`$ and $`\text{VIF}_t > 4`$ or $`\max_d \|H_{0,dd}\|_2 > 0.5`$, use model-based Bell-McCaffrey $`t(\text{df}_{\text{BM}})`$ / `matrix_eb_cr2` or full Freedman-Lane refitting. |
| **III. Non-Exchangeable Observational Designs** | Unbalanced heteroskedastic arms ($`n_0 \ne n_1, \sigma_0^2 \ne \sigma_1^2`$; Behrens-Fisher) or multi-center cohorts with site-specific baseline/batch confounding | **Two-arm unstudentized label permutation is INVALID** (miscalibrates Type I error under unequal arm variances or cross-site confounding) | Use (a) **within-stratum block randomization** / Mundlak within-cluster centering $`x_{ih} - \bar{x}_h`$ to eliminate additive site shifts, and (b) **Rademacher wild sign-flip / `SPA-CR2`** (or Bell-McCaffrey $`t_{\text{df}_{\text{BM}}}`$), conditioning on each donor's heteroskedastic squared score $`s_{dg}^2`$. |

---

### 2.3 Exact Symmetric-Score Saddlepoint Approximation (`SPA-CR2`) & Tilted Permutation Cumulants

#### 2.3.1 Exact Rademacher CGF and Derivatives

Conditional on fixed donor scores $`s_g = (s_{1g}, \dots, s_{Pg}) \in \mathbb{R}^P`$ with active count $`P_g^+ = \#\{d : |s_{dg}| > 0\}`$, $`L_1`$ support bound $`S_{1,g} = \sum_{d=1}^P |s_{dg}|`$, and $`L_2`$ variance $`S_{2,g} = \sum_{d=1}^P s_{dg}^2`$, let $`\varepsilon_1, \dots, \varepsilon_P \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}\{-1, +1\}`$ and $`T_g(\varepsilon) = \sum_{d=1}^P \varepsilon_d s_{dg}`$. The exact MGF is $`M_g(\zeta) = \prod_{d=1}^P \frac{1}{2}(e^{\zeta s_{dg}} + e^{-\zeta s_{dg}}) = \prod_{d=1}^P \cosh(\zeta s_{dg})`$, yielding the exact CGF and cumulant derivatives for $`\zeta \in \mathbb{R}`$:

```math
K_g(\zeta) = \sum_{d=1}^P \log\cosh(\zeta s_{dg}),
```

```math
K'_g(\zeta) = \sum_{d=1}^P s_{dg} \tanh(\zeta s_{dg}), \qquad K''_g(\zeta) = \sum_{d=1}^P s_{dg}^2 \mathrm{sech}^2(\zeta s_{dg}),
```

```math
K'''_g(\zeta) = -2 \sum_{d=1}^P s_{dg}^3 \tanh(\zeta s_{dg}) \mathrm{sech}^2(\zeta s_{dg}), \qquad K^{(4)}_g(\zeta) = 2 \sum_{d=1}^P s_{dg}^4 \mathrm{sech}^2(\zeta s_{dg}) \left(3 \tanh^2(\zeta s_{dg}) - 1\right).
```

At $`\zeta = 0`$: $`K_g(0) = 0`$, $`K'_g(0) = 0`$, $`K''_g(0) = S_{2,g}`$, $`K'''_g(0) = 0`$, and $`K^{(4)}_g(0) = -2 \sum_{d=1}^P s_{dg}^4 < 0`$.

#### Theorem 2.2 (Strict Convexity, Analytical Root Brackets, and Global Monotone Quadratic Newton Convergence)

Assume $`P_g^+ \ge 1`$ ($`S_{1,g} > 0, S_{2,g} > 0`$). Then:
1. **Strict Convexity & Diffeomorphism:** Because $`\mathrm{sech}^2(x) > 0`$ for all $`x \in \mathbb{R}`$, $`K''_g(\zeta) = \sum_{d : s_{dg} \ne 0} s_{dg}^2 \mathrm{sech}^2(\zeta s_{dg}) > 0`$ for every $`\zeta \in \mathbb{R}`$. Hence $`K_g`$ is strictly convex on $`\mathbb{R}`$, and $`K'_g : \mathbb{R} \to (-S_{1,g}, +S_{1,g})`$ is a strictly increasing $`C^\infty`$ bijection. For every target $`t = |T_{\text{obs},g}| \in (0, S_{1,g})`$, the saddlepoint equation $`K'_g(\hat{\zeta}_g) = t`$ has a unique solution $`\hat{\zeta}_g \in (0, \infty)`$.
2. **Closed-Form Analytical Root Bracket $`[\zeta_{\text{lo}}(t), \zeta_{\text{hi}}(t)]`$:** Let $`s_{\max,g} = \max_{1 \le d \le P} |s_{dg}| > 0`$ and $`s_{\text{cut},g}(t) = \min\left\{|s_{dg}| : |s_{dg}| \ge \frac{S_{1,g} - t}{2 P_g^+}\right\} > 0`$. Using $`\tanh(x) \le \min(x, \tanh(\zeta s_{\max,g}))`$ and $`1 - \tanh(x) \le 2 e^{-2x}`$ for $`x \ge 0`$, $`\hat{\zeta}_g`$ is strictly bracketed by:

   ```math
   \zeta_{\text{lo}}(t) := \max\!\left(\frac{t}{S_{2,g}}, \; \frac{1}{2 s_{\max,g}} \ln\!\left(\frac{S_{1,g} + t}{S_{1,g} - t}\right)\right) \le \hat{\zeta}_g \le \zeta_{\text{hi}}(t) := \frac{1}{2 s_{\text{cut},g}(t)} \ln\!\left(\frac{4.01 \, S_{1,g}}{S_{1,g} - t}\right).
   ```

3. **Monotone Non-Overshooting Quadratic Convergence:** On $`(0, \infty)`$, $`K'_g`$ is strictly increasing ($`K''_g(\zeta) > 0`$) and strictly concave ($`K'''_g(\zeta) = -2 \sum_d |s_{dg}|^3 \tanh(\zeta |s_{dg}|) \mathrm{sech}^2(\zeta |s_{dg}|) < 0`$). By Taylor's theorem around $`\zeta^{(m)} \in (0, \hat{\zeta}_g]`$, there exists $`\xi \in [\zeta^{(m)}, \hat{\zeta}_g]`$ such that:

   ```math
   \zeta^{(m+1)} - \hat{\zeta}_g = \left(\zeta^{(m)} - \frac{K'_g(\zeta^{(m)}) - t}{K''_g(\zeta^{(m)})}\right) - \hat{\zeta}_g = \frac{K'''_g(\xi)}{2 K''_g(\zeta^{(m)})} \left(\hat{\zeta}_g - \zeta^{(m)}\right)^2 \le 0,
   ```

   while $`-\frac{K'_g(\zeta^{(m)}) - t}{K''_g(\zeta^{(m)})} \ge 0`$. Starting from $`\zeta^{(0)} = \zeta_{\text{lo}}(t)`$, pure Newton-Raphson iterates satisfy $`0 < \zeta^{(0)} \le \zeta^{(1)} \le \zeta^{(2)} \le \dots \le \hat{\zeta}_g`$ with global quadratic convergence (safeguarded by bisection on $`[\text{lo}, \text{hi}]`$ purely against IEEE-754 rounding near convergence $`|\Delta \zeta| \le 10^{-13} \max(1, \zeta)`$).

#### 2.3.2 Exact Lugannani-Rice Formula, Small-$`|T|`$ Continuity, Saturation, & Numerical Guards

1. **Overflow- and Cancellation-Free Primitive Evaluation (Rescaled by $`s_{\max,g} = \max_d |s_{dg}|`$):**
   First normalize $`u_{dg} = s_{dg} / s_{\max,g} \in [-1, +1]`$ (strictly invariant by the Scale-Invariance Theorem below, preventing float64 overflow or underflow in $`u_{dg}^2, u_{dg}^4`$ across all magnitudes $`10^{-300}`$ to $`10^{+300}`$). For $`a_d = |\zeta u_{dg}| \ge 0`$ ($`\zeta > 0`$):

   ```math
   \log\cosh(\zeta u_{dg}) = \begin{cases} \mathrm{log1p}\!\left(\dfrac{\mathrm{expm1}(-a_d)^2}{2 e^{-a_d}}\right) & 0 \le a_d < 0.5, \\ a_d + \mathrm{log1p}\!\left(e^{-2 a_d}\right) - \ln 2 & a_d \ge 0.5, \end{cases}
   ```

   ```math
   |u_{dg}| \tanh(a_d) = |u_{dg}| \frac{-\mathrm{expm1}(-2 a_d)}{1 + e^{-2 a_d}}, \qquad \mathrm{sech}^2(a_d) = \frac{4 e^{-2 a_d}}{\left(1 + e^{-2 a_d}\right)^2}.
   ```

   *(Critical IEEE-754 Guards: (i) For $`a_d \ll 1`$, $`a_d + \mathrm{log1p}(e^{-2a_d}) - \ln 2`$ cancels around $`\ln 2`$ and $`1 - e^{-2a_d}`$ cancels around $`1`$, whereas $`\mathrm{log1p}(\mathrm{expm1}(-a_d)^2 / (2 e^{-a_d})) = \mathrm{log1p}(\cosh(a_d) - 1)`$ and $`-\mathrm{expm1}(-2a_d)/(1 + e^{-2a_d})`$ retain full 53-bit relative precision down to $`a_d = 10^{-150}`$. (ii) Never evaluate $`\mathrm{sech}^2(x)`$ as $`1 - \tanh^2(x)`$, which cancels to `0.0` for $`|x| > 19.1`$, whereas $`4 e^{-2|x|}/(1+e^{-2|x|})^2`$ retains full precision to $`|x| = 350`$.)*
2. **Exact Concordant/Discordant Decomposition, Dominance Guard, & Zero-Cancellation Saturation:**
   For $`T_{\text{obs},g} \ne 0`$, orient signs by $`\sigma_{\text{obs}} = \mathrm{sign}(T_{\text{obs},g})`$ on rescaled scores $`\tilde{u}_d = \sigma_{\text{obs}} u_{dg}`$, partitioning active donors into concordant $`C_+ = \{d : \tilde{u}_d > 0\}`$ ($`P_{+,g} = |C_+|`$, $`S_+ = \sum_{d \in C_+} \tilde{u}_d`$) and discordant $`C_- = \{d : \tilde{u}_d < 0\}`$ ($`P_{-,g} = |C_-|`$, $`S_- = \sum_{d \in C_-} |\tilde{u}_d|`$). Then $`S_1 = S_+ + S_-`$, $`t = S_+ - S_- > 0`$, and the boundary gap is **$`S_1 - t = 2 S_-`$ with zero floating-point cancellation**:
   - *Degenerate & Reverse-Triangle Dominance Floor:* By the reverse triangle inequality, every $`\varepsilon \in \{-1, +1\}^P`$ satisfies $`|T(\varepsilon)| / s_{\max,g} \ge 2 - S_1`$. Thus if $`P_{+,g} \le 1`$ or $`t \le 0`$ or $`t \le 2 - S_1`$ (e.g., $`(1, -2^{-44}, \dots, -2^{-44})`$, where $`t = 2 - S_1`$ is the **minimum** of the orbit despite $`t / S_1 \approx 1`$!), return exact $`p_{\text{SPA},g} = 1.0`$, `saturated = int(P_{+,g} == 1 and P_{-,g} == 0)`.
   - *True All-Concordant Endpoint Saturation:* If $`P_{-,g} = 0`$ (equivalently $`S_- = 0`$; or optional user `boundary_tol` ONLY when $`P_{-,g} = 0`$): return exact $`p_{\text{SPA},g} = 2^{1 - P_{+,g}} = 2^{1 - P_g^+}`$ and `saturated = 1`. *(Never trigger $`2^{1 - P_g^+}`$ when $`P_{-,g} \ge 1`$, because flipping any subset of $`C_-`$ strictly exceeds $`t`$, forcing $`p_{\text{exact},g} \ge 2^{1 - P_{+,g}} \ge 2 \cdot 2^{1 - P_g^+}`$!)*
3. **Small-$`|T|`$ Hermite-Edgeworth Continuity ($`z_0 = t / \sqrt{S_2} < 10^{-4}`$):**
   Expanding $`w_g = z_0 (1 - \frac{\kappa_{4,g}}{24} z_0^2 + O(z_0^4))`$ and $`u_g = z_0 (1 + \frac{\kappa_{4,g}}{12} z_0^2 + O(z_0^4))`$ where $`\kappa_{4,g} = -2 \sum_{d=1}^P u_{dg}^4 / S_2^2`$ removes the $`1/w_g - 1/u_g`$ removable singularity at $`z_0 \to 0`$:

   ```math
   p_{\text{one-sided},g} = \Phi(-z_0) + \phi(z_0) \frac{\kappa_{4,g}}{24} \left(z_0^3 - 3 z_0\right), \qquad p_{\text{SPA},g} = \mathrm{clip}\!\left(2 \, p_{\text{one-sided},g}, \; 2^{1 - P_{+,g}}, \; 1.0\right).
   ```

4. **General Interior Lugannani-Rice Tail ($`z_0 \ge 10^{-4}`$, $`P_{+,g} \ge 2`$, $`P_{-,g} \ge 1`$, $`t > 2 - S_1`$):**
   Solve $`K'(\hat{\zeta}_g) = t`$ via safeguarded Newton-Raphson to $`|K'(\hat{\zeta}_g) - t| \le 10^{-14} \min(t, 2 S_-)`$, verify $`w_g = \sqrt{2(\hat{\zeta}_g t - K(\hat{\zeta}_g))} > 0`$ and $`u_g = \hat{\zeta}_g \sqrt{K''(\hat{\zeta}_g)} > 0`$ (evaluating extreme $`w_g > 8`$ via Laplace's continued-fraction Mills ratio so deep tails never underflow prematurely), and return:

   ```math
   p_{\text{one-sided},g} = \Phi(-w_g) - \phi(w_g)\left(\frac{1}{w_g} - \frac{1}{u_g}\right), \qquad p_{\text{SPA},g} = \mathrm{clip}\!\left(2 \, p_{\text{one-sided},g}, \; 2^{1 - P_{+,g}}, \; 1.0\right).
   ```

   *(Scale-Invariance Theorem: Under $`s_{dg} \mapsto \alpha s_{dg}`$ for any $`\alpha > 0`$, $`u_{dg}`$, $`\hat{\zeta}_g`$, $`w_g`$, $`u_g`$, and $`p_{\text{SPA},g}`$ are identically invariant.)*

#### 2.3.3 Skovgaard-Robinson Profiled Tilted Cumulants for Unequal-Arm Two-Arm Permutations

When $`\binom{n}{n_1}`$ is too large for exhaustive combination enumeration ($`n = n_0 + n_1`$, $`n_0, n_1 \ge 1`$, $`p = n_1 / n`$, $`\eta_0 = \ln(n_1 / n_0)`$, centered scores $`\sum_{i=1}^n \tilde{r}_{ig} = 0`$; return $`p = 1.0`$ immediately if $`\Sigma_{\text{obs},g} = 0`$ or $`\max_i |\tilde{r}_{ig}| = 0`$), the uniform permutation distribution of $`\Sigma_g = \sum_{i \in \mathcal{A}_1} \tilde{r}_{ig}`$ equals the conditional distribution of $`\sum_{i=1}^n I_i \tilde{r}_{ig}`$ for independent $`I_i \sim \mathrm{Bernoulli}(p)`$ given $`\sum_{i=1}^n I_i = n_1`$ (Robinson 1982; Skovgaard 1987). With joint CGF $`K_{\text{joint},g}(\lambda, \zeta) = \sum_{i=1}^n \ln(1 - p + p e^{\lambda + \zeta \tilde{r}_{ig}})`$:

1. **Inner Arm-Size Profile $`\hat{\lambda}_g(\zeta)`$:** For given $`\zeta \in \mathbb{R}`$, solve $`\sum_{i=1}^n p_{ig}(\hat{\lambda}_g(\zeta), \zeta) = n_1`$ via bracketed 1D Newton-Raphson on $`[\eta_{\min}(\zeta), \eta_{\max}(\zeta)]`$ where $`p_{ig}(\lambda, \zeta) = \mathrm{expit}(\eta_0 + \lambda + \zeta \tilde{r}_{ig})`$ and $`v_{ig}(\zeta) = p_{ig}(1 - p_{ig})`$.
2. **Profiled Legendre Exponent & Profile Derivatives:**

   ```math
   \Lambda_g(\zeta) = \sum_{i=1}^n \left[\ln(1 - p) + \max(x_{ig}, 0) + \mathrm{log1p}\!\left(e^{-|x_{ig}|}\right)\right] - n_1 \hat{\lambda}_g(\zeta), \qquad x_{ig} = \eta_0 + \hat{\lambda}_g(\zeta) + \zeta \tilde{r}_{ig},
   ```

   ```math
   \Lambda'_g(\zeta) = \sum_{i=1}^n p_{ig}(\zeta) \tilde{r}_{ig}, \qquad \Lambda''_g(\zeta) = \sum_{i=1}^n v_{ig}(\zeta) \left(\tilde{r}_{ig} - \bar{r}_{v,g}(\zeta)\right)^2 > 0, \qquad \bar{r}_{v,g}(\zeta) = \frac{\sum_{i=1}^n v_{ig}(\zeta) \tilde{r}_{ig}}{\sum_{i=1}^n v_{ig}(\zeta)}.
   ```

   *(Note: $`\Lambda_g`$ is the profiled joint exponent rather than the conditional CGF; at $`\zeta = 0`$, $`\Lambda''_g(0) = p(1-p)\sum_{i=1}^n \tilde{r}_{ig}^2`$, whereas the exact conditional permutation variance is $`\frac{n}{n-1} \Lambda''_g(0)`$, captured asymptotically in the Skovgaard determinant ratio below.)*
3. **Support-Aware Double-Saddlepoint Two-Sided Tail:** Let $`\Sigma_{\min,g} < 0 < \Sigma_{\max,g}`$ be the sum of the $`n_1`$ smallest and $`n_1`$ largest centered scores $`\tilde{r}_{ig}`$, and let $`a = |\Sigma_{\text{obs},g}| > 0`$. Evaluate the upper tail at $`+a`$ and lower tail at $`-a`$ separately against $`[\Sigma_{\min,g}, \Sigma_{\max,g}]`$:
   - For upper threshold $`+a`$: if $`+a > \Sigma_{\max,g}`$, $`p_{\text{upper},g} = 0`$; if $`+a = \Sigma_{\max,g}`$, $`p_{\text{upper},g} = m_{\max,g} / \binom{n}{n_1}`$ (exact endpoint tie multiplicity); if $`+a \in (0, \Sigma_{\max,g})`$, solve $`\Lambda'_g(\hat{\zeta}_+) = +a`$ ($`\hat{\zeta}_+ > 0`$) and evaluate:

     ```math
     w_+ = \sqrt{2\left(\hat{\zeta}_+ a - \Lambda_g(\hat{\zeta}_+)\right)}, \qquad u_+ = \hat{\zeta}_+ \sqrt{\Lambda''_g(\hat{\zeta}_+) \frac{\sum_{i=1}^n v_{ig}(\hat{\zeta}_+)}{n p (1 - p)}}, \qquad p_{\text{upper},g} = \Phi(-w_+) - \phi(w_+)\left(\frac{1}{w_+} - \frac{1}{u_+}\right).
     ```

   - Analogously for lower threshold $`-a`$: if $`-a < \Sigma_{\min,g}`$, $`p_{\text{lower},g} = 0`$; if $`-a = \Sigma_{\min,g}`$, $`p_{\text{lower},g} = m_{\min,g} / \binom{n}{n_1}`$; if $`-a \in (\Sigma_{\min,g}, 0)`$, solve $`\Lambda'_g(\hat{\zeta}_-) = -a`$ ($`\hat{\zeta}_- < 0`$, $`w_- = -\sqrt{2(\hat{\zeta}_- (-a) - \Lambda_g(\hat{\zeta}_-))} < 0`$, $`u_- < 0`$) and evaluate $`p_{\text{lower},g} = \Phi(w_-) + \phi(w_-)(1/w_- - 1/u_-)`$, returning $`\mathrm{clip}(p_{\text{upper},g} + p_{\text{lower},g}, \, p_{\min,\text{two-sided}}, \, 1.0)`$.

---

## 3. Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **Cluster Independence Requirement:** Both Gray-code sign-flip and `SPA-CR2` assume the $`P`$ donor clusters $`\mathcal{I}_1, \dots, \mathcal{I}_P`$ are mutually independent under $`H_0`$. If "clusters" are sub-tiles or serial sections of the *same* biological donor (`151507` and `151508` in `Br5292`), sign-flipping across sub-tiles tests within-tissue homogeneity rather than cross-donor biological replication. *QuickMAFFS Guard:* `DonorEvidence` validates top-level biological `donor_id` units and flags sub-donor tiling explicitly as exploratory (`cluster_strategy="section_spatial_tiles"`).
2. **Combinatorial Resolution Ceiling at Ultra-Small $`P`$:** For $`P`$ paired donors, $`p_{\min,\text{two-sided}} = 2^{1 - P_g^+}`$. At $`P = 4`$, $`p_{\min} = 0.125 > 0.05`$ (zero power even for single-hypothesis testing at $`\alpha = 0.05`$); at $`P = 8`$ across $`G = 6,000`$ genes, $`p_{(k)} \ge p_{\min} = 2^{-7} = 0.0078125`$, so Benjamini-Hochberg step-up ($`p_{(k)} \le \alpha k / G`$) at $`\alpha = 0.05`$ can reject **only if the total number of rejected hypotheses satisfies $`k \ge \lceil 6000 \times 0.0078125 / 0.05 \rceil = 938`$**. Similarly, a `3 vs 3` two-arm permutation has $`p_{\min,\text{two-sided}} = 2 / \binom{6}{3} = 0.10`$. *QuickMAFFS Guard:* When $`2^{1 - P} > \alpha / G`$ (or $`\binom{n}{n_1}^{-1} > \alpha / G`$) so discrete combinatorial granularity limits BH multiplicity, QuickMAFFS reports `p_exact` alongside `matrix_eb_cr2` / moderated parametric `p_param` in `FeatureMathReceipt` and warns whenever `min_achievable_p > alpha`.
3. **Single-Donor Dominance ($`h_{dg} \to 1`$) & Lattice Jumps in `SPA-CR2`:** When a single outlier donor opposes all remaining donors ($`P_{+,g} = 1`$, e.g. $`s = (100, -1, -1, -1)`$), $`|T_{\text{obs},g}| = 2 s_{\max,g} - S_{1,g}`$ is the global minimum on the sign-flip orbit ($`p_{\text{exact},g} = 1.0`$), whereas when all donors share the same sign despite one dominant outlier ($`s = (100, +1, +1, +1)`$), $`p_{\text{exact},g} = 2^{1-P}`$ even though deleting donor 1 collapses significance (`loo_max_p` and `max_abs_influence_pct = 97.1%`). Moreover, continuous `SPA-CR2` Lugannani-Rice requires Lindeberg-type diffuse leverage ($`\max_d |s_{dg}| / \sqrt{S_{2,g}} \ll 1`$) and can diverge from discrete jump probabilities on small-$`P`$ lattice vectors (e.g., equal $`\pm 1`$ scores at $`P = 12`$). *QuickMAFFS Guard:* QuickMAFFS **always** dispatches $`P \le 18`$ to exact Gray-code enumeration (`quickmaffs_exact_signflip_f64`), reserving `SPA-CR2` for $`P \ge 19`$ (enforcing the exact $`2 s_{\max,g} - S_{1,g}`$ dominance guard, the CR2 replication gate $`\max_d h_{dg} < 0.995`$, $`P_g^+ \ge 2`$, and `loo_max_p` / `max_abs_influence_pct > 50%` warnings in `FeatureMathReceipt`).
4. **Behrens-Fisher Heteroskedasticity in Unbalanced Two-Arm Permutations ($`n_0 \ne n_1`$):** Unstudentized two-arm score permutation (`exact_perm_2arm_cr2`) assumes full distributional exchangeability across arms under $`H_0`$. If $`n_0 = 112`$ normals have low variance $`\sigma_0^2`$ and $`n_1 = 1,095`$ tumors have high variance $`\sigma_1^2 \gg \sigma_0^2`$, permuting labels mixes variances across unequal sample sizes and miscalibrates Type I error. *QuickMAFFS Guard:* Two-arm combinatorial permutation is restricted to balanced or homoskedastic exchangeable designs; heteroskedastic unbalanced designs use CR2/HC2 studentized inference and `SPA-CR2` wild sign-flipping.

---

## 4. Independent 50-Line Textbook Reference Script (`audits/verify_receipt_01_exact.py`)

The following standalone pure-NumPy textbook reference implementation (zero SciPy, zero calls into `quickmaffs` C++ kernels) defines the exact mathematical ground truth against which `libquickmaffs_exact.so` must achieve `< 1e-12` continuous parity on `p_spa` and **exact integer parity** on `(b_strict, b_tie, M)`:

```python
import math
import numpy as np

def ref_exact_signflip(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Scale-invariant Gray-code reference on S[P, G] -> (p_exact, p_mid, b_strict, b_tie, M)."""
    P, G = S.shape
    M = 1 << (P - 1)
    s_max = np.max(np.abs(S), axis=0)
    U = np.where(s_max[None, :] > 0.0, S / np.where(s_max[None, :] > 0.0, s_max[None, :], 1.0), 0.0)
    u_obs = np.abs(np.sum(U, axis=0))
    tol = 1e-12 * np.sum(np.abs(U), axis=0)
    b_strict = np.zeros(G, dtype=np.int64)
    b_tie = np.zeros(G, dtype=np.int64)
    signs = np.ones(P, dtype=np.float64)
    cur = np.sum(U, axis=0).copy()
    for k in range(M):
        if k > 0:
            d = (k & -k).bit_length()  # ctz(k) + 1 in 1..P-1 (donor 0 fixed at +1)
            signs[d] = -signs[d]
            cur = (signs @ U) if (k & 4095) == 0 else (cur + (2.0 * signs[d]) * U[d])
        ac = np.abs(cur)
        b_strict += ac > (u_obs + tol)
        b_tie += np.abs(ac - u_obs) <= tol
    b_ge = b_strict + b_tie
    return b_ge / M, (b_strict + 0.5 * b_tie) / M, b_strict, b_tie, M

def ref_spa_signflip_scalar(s: np.ndarray) -> tuple[float, int]:
    """Exact zero-SciPy SPA-CR2 reference for a single feature donor vector s[P]."""
    s_arr = np.asarray(s, dtype=np.float64)
    sa_raw = np.abs(s_arr)
    p_act = int(np.sum(sa_raw > 0.0))
    t_raw = float(np.sum(s_arr))
    if p_act <= 1 or t_raw == 0.0:
        return 1.0, int(p_act == 1 and abs(t_raw) > 0.0)
    u_sig = (s_arr / float(np.max(sa_raw))) * (1.0 if t_raw > 0.0 else -1.0)
    sa = np.abs(u_sig)
    p_pos, p_neg = int(np.sum(u_sig > 0.0)), int(np.sum(u_sig < 0.0))
    S_pos, S_neg = float(np.sum(sa[u_sig > 0.0])), float(np.sum(sa[u_sig < 0.0]))
    S1, t, gap = S_pos + S_neg, S_pos - S_neg, 2.0 * S_neg
    if p_pos <= 1 or t <= 0.0 or t <= 2.0 - S1:
        return 1.0, int(p_pos == 1 and p_neg == 0)
    p_floor = math.ldexp(1.0, 1 - p_pos)
    if p_neg == 0 or gap <= 0.0:
        return p_floor, 1
    S2 = float(np.sum(sa * sa))
    z0 = t / math.sqrt(S2)
    if z0 < 1e-4:
        k4 = -2.0 * float(np.sum(sa ** 4)) / (S2 * S2)
        p1 = 0.5 * math.erfc(z0 / math.sqrt(2.0)) + (
            math.exp(-0.5 * z0 * z0) / math.sqrt(2.0 * math.pi)
        ) * (k4 / 24.0) * (z0 ** 3 - 3.0 * z0)
        return min(1.0, max(p_floor, 2.0 * p1)), 0
    s_cut = float(np.min(sa[sa >= gap / (2.0 * p_act)]))
    lo = max(t / S2, 0.5 * math.log((S1 + t) / gap))
    hi = (0.5 / s_cut) * math.log((4.01 * S1) / gap)
    z = lo
    for _ in range(50):
        a = z * sa
        e2 = np.exp(-2.0 * a)
        kp = float(np.sum(sa * (-np.expm1(-2.0 * a)) / (1.0 + e2)))
        kpp = float(np.sum((sa * sa) * (4.0 * e2) / ((1.0 + e2) ** 2)))
        err = kp - t
        if err <= 0.0: lo = max(lo, z)
        else: hi = min(hi, z)
        if abs(err) <= 1e-14 * min(t, gap): break
        zn = z - err / max(kpp, 1e-300)
        z = zn if (lo <= zn <= hi) else 0.5 * (lo + hi)
    a = z * sa
    e2, ea, em1 = np.exp(-2.0 * a), np.exp(-a), np.expm1(-a)
    K = float(np.sum(np.where(a < 0.5, np.log1p((em1 * em1) / np.maximum(2.0 * ea, 1e-300)), a + np.log1p(e2) - math.log(2.0))))
    kpp = float(np.sum((sa * sa) * (4.0 * e2) / ((1.0 + e2) ** 2)))
    w, u = math.sqrt(max(2.0 * (z * t - K), 0.0)), z * math.sqrt(max(kpp, 1e-300))
    if w <= 0.0 or u <= 0.0: return 1.0, 0
    p1 = 0.5 * math.erfc(w / math.sqrt(2.0)) - (math.exp(-0.5 * w * w) / math.sqrt(2.0 * math.pi)) * (1.0 / w - 1.0 / u)
    return min(1.0, max(p_floor, 2.0 * p1)), 0
```

Layer-2 interactive receipts (`quickmaffs/receipts.py`) embed each feature's exact exported `orth_score` vector into compact, self-contained pure-NumPy and base-R snippets; `verify_receipt_replay(receipt)` executes the Python snippet in an isolated namespace with zero `quickmaffs` or `scipy` imports (`|Δp_spa| < 1e-11`, exact integer match on `b_ge` and `M`), and base-R snippets are independently parity-checked under `Rscript`.

---

## 5. Finite-Sample Null Calibration Proof

### Theorem 5.1 (Exact Finite-Sample Super-Uniformity Under Group Exchangeability & Tie Conservatism)

Let $`Y \in \mathcal{Y}`$ be observed data and $`\mathcal{G}`$ be a finite group of transformations ($`\mathcal{G} = \{\pm 1\}^P`$ with antipodal stabilizer $`\{\pm \mathbf{1}\}`$ of size $`2`$ and left transversal $`\mathcal{E}_+`$ of size $`M = 2^{P-1}`$, or the symmetric group $`\mathcal{G} = S_n`$ with arm-stabilizer subgroup $`\mathcal{H} = S_{n_0} \times S_{n_1}`$ of size $`n_0! n_1!`$ and left coset transversal $`\mathcal{E}_+`$ of size $`M = |\mathcal{G}| / |\mathcal{H}| = \binom{n}{n_1}`$) such that under $`H_0`$, $`g \cdot Y \stackrel{d}{=} Y`$ for all $`g \in \mathcal{G}`$, and the two-sided test statistic $`u : \mathcal{Y} \to [0, \infty)`$ is constant on right stabilizer cosets ($`u((g h) \cdot Y) = u(g \cdot Y)`$ for all $`h \in \mathcal{H}`$). For any realized orbit $`\mathcal{O}(Y) = \{u(g \cdot Y) : g \in \mathcal{E}_+\}`$ of multiset size $`M`$ (with arbitrary ties), define $`p_{\text{exact}}(Y) = \frac{1}{M} \sum_{g \in \mathcal{E}_+} \mathbb{I}(u(g \cdot Y) \ge u(Y))`$. Then for every $`\alpha \in [0, 1]`$:

```math
\mathbb{P}_{H_0}\!\left(p_{\text{exact}}(Y) \le \alpha\right) \le \frac{\lfloor \alpha M \rfloor}{M} \le \alpha.
```

*Proof:* Condition on the orbit multiset $`\mathcal{O}(Y)`$, whose distinct sorted values are $`v_1 > v_2 > \dots > v_L`$ with integer multiplicities $`m_1, \dots, m_L \ge 1`$ ($`\sum_{\ell=1}^L m_\ell = M`$). By $`\mathcal{G}`$-invariance of the law of $`Y`$ under $`H_0`$, for uniformly random $`G \sim \mathrm{Unif}(\mathcal{G})`$, $`Y \stackrel{d}{=} G \cdot Y`$, so conditional on $`\mathcal{O}(Y)`$, $`u(Y)`$ takes value $`v_\ell`$ with probability $`m_\ell / M`$. Whenever $`u(Y) = v_\ell`$, inclusive tie counting yields $`p_{\text{exact}}(Y) = \frac{1}{M} \sum_{j=1}^\ell m_j =: F_\ell`$. Let $`\ell^* = \max\{\ell \in \{1, \dots, L\} : F_\ell \le \alpha\}`$ (if empty, $`\mathbb{P}(p_{\text{exact}} \le \alpha \mid \mathcal{O}) = 0 \le \alpha`$). Then:

```math
\mathbb{P}_{H_0}\!\left(p_{\text{exact}}(Y) \le \alpha \,\middle|\, \mathcal{O}(Y)\right) = \sum_{j=1}^{\ell^*} \frac{m_j}{M} = F_{\ell^*} \le \frac{\lfloor \alpha M \rfloor}{M} \le \alpha.
```

Taking expectations over $`\mathcal{O}(Y)`$ completes the proof; the Phipson-Smyth Monte Carlo result $`\mathbb{P}_{H_0}((b_{\text{ge}}^{\text{MC}} + 1)/(B + 1) \le \alpha) \le \lfloor \alpha(B + 1)\rfloor / (B + 1) \le \alpha`$ follows identically by conditional exchangeability of the $`B + 1`$ variables $`(u(Y), u(G_1 \cdot Y), \dots, u(G_B \cdot Y))`$. $`\square`$

### Frozen `v2.0` Complete-Null Calibration Baseline (`0` False Positives Maintained in `v3.0`)

| Vertical & Cohort | Null Design & Unit Count | Hypotheses Tested | `v2.0` Realised Null FPs (`BH q <= 0.05`) | Specialist Comparator Null FPs |
| :--- | :--- | :--- | :--- | :--- |
| **Bulk RNA-seq** (Yeast PRJEB5348) | 3x WT `21 vs 21` splits | `6,551` genes | `[0, 0, 0]` (`0.0%`) | PyDESeq2: `[0, 0, 0]` |
| **Proteomics** (Navarro HYE124 DIA) | 9x balanced `2A+1B vs 1A+2B` Human 1:1 null | `3,037` Human proteins | `[0, 0, 0, 0, 0, 0, 0, 0, 0]` | MSstats 3x diag: `[10, 13, 9]` |
| **Splicing** (Darman WT Pancreas) | Cell-line stratified `9 vs 9` null | `45,639` jx / `19,628` cl | `0` BH / `0` IHW / `0` stageR | satuRn: `2`; edgeR/DEXSeq/DRIMSeq: `0` |
| **Single-Cell** (Kang 2018 Lupus) | Unpaired `4v4` ctrl & paired `4v4` sign-flip | `6,387` (Mono) / `6,154` (CD4) | `0` (Mono) / `0` (CD4) | nebula NBGMM: `20` (Mono) / `376` (CD4) |
| **Spatial** (Maynard DLPFC Visium) | Random within-White-Matter split (`P = 3` brains) | `7,221` genes (`1,297` spots) | `0` (Donor/Section/Tile CR2) | SPARK-X unpermuted WM SVG calls: `[162, 8, 121, 177]` |
| **Survival** (TCGA LUAD & BRCA) | 5x within-hospital (`TSS`) outcome permutations | `16,391` (LUAD) / `16,292` (BRCA) | `[0,0,0,0,0]` LUAD & BRCA | `coxph(strata+cluster)`: up to `91` (LUAD), `391` (BRCA) |

---

## 6. Paired `v3` vs `v2` Empirical Delta (Frozen Baseline & Locked Acceptance Gates)

Wave 1 establishes the shared bare-metal randomization, `SPA-CR2`, and `FeatureMathReceipt` infrastructure consumed across Waves 2-3. All Wave 1-3 kernels are locked to the following quantitative parity, calibration, and throughput gates relative to the frozen `v2.0` baseline:

| Gate Metric | `v2.0` Baseline Status | `v3.0` Wave 1-3 Locked Target & Acceptance Criterion |
| :--- | :--- | :--- |
| **SciPy Dependency** | Zero top-level SciPy | Strict `sys.modules["scipy"] = None` pass across all exact, SPA, GH-16, and receipt modules |
| **Exact vs Reference Parity** | N/A (parametric Student-$`t`$ / $`F`$ only) | Exact integer match on `(b_strict, b_tie, M)` for $`P \le 18`$ Gray-code & 2-arm combinations; `|Δp_spa| < 1e-12` vs pure-NumPy reference |
| **SPA-CR2 vs Exact Tail Accuracy** | Parametric $`t_{\text{df}}`$ diverges $`2\times`$ to $`8\times`$ at $`P = 12..18`$ tails | Relative tail ratio `p_spa / p_exact` in `[0.85, 1.15]` for $`P \in [12, 18]`$ and `[0.90, 1.10]` for $`P \ge 19`$ on continuous diffuse-leverage vectors ($`\max_d h_{dg} \le 0.25`$, non-saturated tails), converging as $`O(P^{-3/2})`$ ($`P \le 18`$ dispatches to exact Gray-code) |
| **SoA AVX-512 / AVX2 Throughput** | N/A | `7v6` (`1,716` splits) across `25,000` features in `< 5 ms` pure C++; $`P = 16`$ (`32,768` Gray-code flips) across `10,000` features in `< 25 ms`; `SPA-CR2` across `25,000` features in `< 5 ms` pure C++ (`< 10 ms` Python end-to-end) |
| **Layer-2 Replay Audit (`receipts.py`)** | No per-donor replay export | 100% of audited discoveries emit `DonorEvidence` ledger + self-verifying compact Python & base-R replay (`< 1e-11` agreement) |
| **Frozen Complete-Null Calibration** | `0` realised discoveries (`BH q <= 0.05`) across all 6 vertical complete nulls | Maintain `0` realised discoveries on frozen splits + empirical complete-null FWER/FDR $`\Pr(R > 0) \le \alpha`$ and per-feature FPR $`\le \alpha`$ across multi-seed hospital-censoring & Moran spectral spatial stress nulls |
