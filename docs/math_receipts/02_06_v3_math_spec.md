# QuickMAFFS v3.0 Wave 2-3 Unified Mathematical Specification (Receipts 02 through 06)

**Scope:** Pre-implementation mathematical derivations, estimating equations, identifiability conditions, failure guards, and zero-SciPy numerical contracts for Waves 2 and 3 (`Proteomics`, `Splicing`, `Survival`, `Spatial`, and `Cross-Modal DML-CR2`).  
**Companion Receipt:** `docs/math_receipts/01_donor_evidence_graycode_spa.md` (Unified `DonorEvidence`, Gray-code randomization, and `SPA-CR2`).  
**Constraint Standard:** Zero SciPy (`C++17` + pure `NumPy`/`math`), deterministic IEEE-754 `float64`.

---

## 02. Proteomics: Joint Gauss-Hermite MNAR Detection Likelihood, Label-Blind Mode-Anchored Monotone Drift, and Intensity-Weighted Precursor Huber-LMM

### 02.1 Plain-English Biological Problem & `v2.0` Forensic Evidence

Mass-spectrometry proteomics (DDA, DIA, and TMT) exhibits three coupled physical distortions that limit sensitivity when modeled separately:
1. **Smooth Stochastic MNAR + MCAR Dropout:** Ion detection does not terminate at a hard step threshold $`L_s`$; near the limit of detection, precursor observation follows a smooth sigmoidal probability $`d_s(y)`$ overlaid with high-abundance MCAR chimeric interference $`\pi_{0,s}`$. In `benchmarks/v2_specialist_results.json` and `benchmarks/v2_additional_specialist_results.json`, `v2.0` hard-LOD Tobit (`quickmaffs_v2_tobit_moderated_hc2`) achieves `0` false positives and `8/20` (`40.0%`) recall on `cptac6_3v3_lab1_6C_vs_6B` (where `proDA` Wald-$`t`$ calls `0/20` and `proDA` moderated-$`F`$ calls `6/20` in `25.44 s`), and `31/40` (`77.5%`) recall at `3.12%` FDP (`1` FP) on `cptac6_9v9_multilab_6C_vs_6A` (where `proDA` leaks `40.35%` FDP and `DEqMS` leaks `50.0%` FDP). However, on `navarro2016_dia_hye124` (`34,868` precursors, `6,046` proteins, `3,009` Yeast/E. coli positives, `3,037` Human 1:1 nulls), `v2.0` Precursor LMM-2D calls `1,771/3,009` TPs (`58.86%` common-input recall, `3.28%` FDP, `0` FPs across all 9 balanced 2v1 human-null splits), leaving `1,238` low-abundance and partially missing proteins unrecovered.
2. **Non-Linear Dynamic-Range Run Drift Under Asymmetric Compositional Shifts:** On `cox2014_peptides_3v3` (`49,702` peptides, `6,503` proteins, `30.4%` E. coli spiked `+3x` unilaterally into 1:1 Human), standard median normalization (`msqrob2` `center.median` and `MSstats` `equalizeMedians`) shifts the 1:1 Human null median to `-0.5114` and `-0.5744` $`\log_2\text{FC}`$, driving `37.17%` to `46.23%` empirical FDP. Scalar Half-Sample Mode (HSM) centering in `v2.0` reduced Human null bias to `-0.0114` $`\log_2\text{FC}`$ (`4.85%` FDP, `71.35%` recall in `0.326 s`), but scalar run shifts cannot correct intensity-dependent dynamic-range compression (ion-trap space-charge saturation at high abundance and background floor compression near LOD in DIA).
3. **Heteroskedastic Precursor Shot Noise:** Low-intensity precursors exhibit substantially larger measurement variance than abundant ions of the same protein; unweighted additive precursor fits allow noisy near-LOD ions to dilute high-SNR transitions.

### 02.2 Exact Mathematical Specification

#### 02.2.1 Strictly Label-Blind Mode-Anchored Monotone Dynamic-Range Drift $`\delta_s(a)`$

Let $`Y_{k,s} \in \mathbb{R} \cup \{\text{NaN}\}`$ denote raw $`\log_2`$ precursor intensity for precursor $`k \in \{1, \dots, K\}`$ in MS run $`s \in \{1, \dots, N\}`$, with observation indicator $`R_{k,s} = \mathbb{I}(Y_{k,s} \text{ finite})`$. Normalization NEVER accesses design matrix $`X`$ or contrast $`c`$:

1. **Permutation-Invariant Reference Abundance:** Let $`\mathcal{K}_{\text{ref}} = \{k : \sum_{s=1}^N R_{k,s} \ge \max(2, \lceil 0.5 N \rceil)\}`$ (or restricted to explicit `anchor_mask` $`\mathcal{A}`$ when supplied). Define each reference feature's run-order-invariant baseline level:

   ```math
   a_k = \mathrm{median}_{s : R_{k,s} = 1} \left(Y_{k,s}\right), \qquad k \in \mathcal{K}_{\text{ref}}.
   ```

2. **Stratified Bin Half-Sample Mode (HSM) Anchors:** Partition $`\{a_k : k \in \mathcal{K}_{\text{ref}}\}`$ into $`B_{\text{bin}} = \min(12, \max(4, \lfloor |\mathcal{K}_{\text{ref}}| / 200 \rfloor))`$ equal-count quantile bins, merging any tied or near-tied anchor medians ($`\Delta\tilde{a}_b = \tilde{a}_b - \tilde{a}_{b-1} \le 10^{-8}`$) and dropping empty run-bins ($`n_{b,s} < 5`$) so effective knots $`\tilde{a}_1 < \dots < \tilde{a}_{B_s}`$ are strictly increasing. Within each active bin $`b`$ and run $`s`$, compute the asymmetric-spike-resistant HSM residual shift and precision weight:

   ```math
   m_{b,s} = \mathrm{HSM}\!\left(\left\{Y_{k,s} - a_k : k \in \mathcal{B}_b, \, R_{k,s} = 1\right\}\right), \qquad \omega_{b,s} = \frac{n_{b,s}}{\max\!\left(w_{50,b,s}^2, \, 10^{-4}\right)},
   ```

   where $`n_{b,s} = \sum_{k \in \mathcal{B}_b} R_{k,s}`$ and $`w_{50,b,s}`$ is the shortest half-sample interval width of $`\{Y_{k,s} - a_k\}_{k \in \mathcal{B}_b}`$.
3. **Order-Preserving Forward Drift Map & Exact Inverse Intensity Recovery:** Compute raw bin shifts $`m_{b,s}`$, center across runs at each knot $`\tilde{m}_{b,s} = m_{b,s} - \mathrm{median}_{s'} m_{b,s'}`$, and form target forward levels $`u_{b,s} = \tilde{a}_b + \tilde{m}_{b,s}`$. To guarantee that the **final centered forward map** $`\hat{g}_s(a) = a + \hat{\delta}_s(a)`$ is a strictly order-preserving bijection with bounded derivative $`0 < 1 - \eta_{\max} \le \hat{g}'_s(a) \le 1 + \eta_{\max}`$ (default $`\eta_{\max} = 0.35`$), solve the strictly convex weighted quadratic program on the centered targets:

   ```math
   \min_{u_{1,s}', \dots, u_{B,s}'} \sum_{b=1}^{B} \omega_{b,s} \left(u'_{b,s} - u_{b,s}\right)^2 \quad \text{s.t.} \quad (1 - \eta_{\max})\Delta\tilde{a}_b \le u'_{b,s} - u'_{b-1,s} \le (1 + \eta_{\max})\Delta\tilde{a}_b,
   ```

   via Dykstra's alternating dual Pool-Adjacent-Violators projections to convergence ($`\max_b |\Delta u'_{b,s}| \le 10^{-12}`$). Define the continuous piecewise-linear (or derivative-clamped Fritsch-Carlson $`|d_{b,s}| \le \eta_{\max}`$) forward map $`\hat{g}_s : \mathbb{R} \to \mathbb{R}`$ passing through $`(\tilde{a}_b, \hat{u}_{b,s})`$ with unit slope $`1`$ outside $`[\tilde{a}_1, \tilde{a}_B]`$ ($`\hat{g}_s(a) = a + (\hat{u}_{1,s} - \tilde{a}_1)`$ for $`a < \tilde{a}_1`$; $`\hat{g}_s(a) = a + (\hat{u}_{B,s} - \tilde{a}_B)`$ for $`a > \tilde{a}_B`$). Because drift is fitted on the latent reference-abundance axis $`a`$, recover normalized intensity by **exact closed-form inversion of the forward map** rather than evaluating $`\hat{\delta}_s`$ at the drifted intensity $`Y_{k,s}`$ (avoiding $`O(k^2)`$ axis-mismatch bias!):

   ```math
   Y_{k,s}^{\text{norm}} = \hat{g}_s^{-1}\!\left(Y_{k,s}\right),
   ```

   evaluated in $`O(\log B)`$ via exact piecewise-linear knot inversion on the strictly increasing mapped knots $`(\hat{u}_{b,s}, \tilde{a}_b)`$ (followed by 2 safeguarded Newton steps when derivative-clamped cubic Hermite is selected).

#### Proposition 02.1 (Identifiability Conditions for Dynamic-Range Run Drift vs Abundance-Correlated Biological Shift)

Under the structural generative model $`Y_{k,s} = \alpha_k + x_s^\top \beta_k + \delta_s^{\text{true}}(\alpha_k) + \varepsilon_{k,s}`$ with $`\mathrm{median}_s \delta_s^{\text{true}}(a) = 0`$, separating technical run drift $`\delta_s^{\text{true}}(\tilde{a}_b)`$ from biological contrast $`\Delta_k = c^\top \beta_k`$ within intensity stratum $`\mathcal{B}_b`$ requires at least one of two identifying conditions on the observed stratum residuals $`r_{k,s} = Y_{k,s} - a_k`$:
1. **Invariant Anchor Subpopulation:** An explicit anchor set $`\mathcal{A}`$ (`anchor_mask`, e.g. 1:1 spike-in background or invariant controls) with $`\Delta_k = 0`$ for $`k \in \mathcal{A}`$, symmetric zero-mode noise + selection residuals on $`\mathcal{A} \cap \mathcal{B}_b`$, and $`|\mathcal{A} \cap \mathcal{B}_b| \ge n_{\min}`$; **OR**
2. **Zero-Mode Dominance of Observed Stratum Residuals:** A non-shifted biological subpopulation ($`\pi_{0,b} > 0`$ with $`\Delta_k = 0`$) exists in $`\mathcal{B}_b`$ such that the marginal density $`f_{b,s}(r)`$ of observed residuals $`Y_{k,s} - a_k`$ (accounting for run-median centering and detection selection) attains its **unique strict global maximum at $`\delta_s^{\text{true}}(\tilde{a}_b)`$** (note that in continuous mixtures $`(1 - \pi_{1,b}) f_0(r - \delta_s) + \pi_{1,b} f_1(r - \delta_s - \Delta_{1,b})`$, an asymmetric secondary component perturbs the mode by $`O(\pi_{1,b} |f'_1(-\Delta_{1,b})| / |f''_0(0)|)`$, which vanishes asymptotically when $`|\Delta_{1,b}| \gg \sigma_1`$ or when shifted effects are symmetric around $`0`$).

*Non-Identifiability & Diagnostic Preflight Lock:* If an abundance-correlated perturbation shifts $`\ge 50\%`$ of proteins unimodally inside bin $`\mathcal{B}_b`$ without external spike-in anchors, $`\delta_s^{\text{true}}(\tilde{a}_b)`$ and stratum-mean biology are non-identifiable from internal intensities alone. As a conservative diagnostic safeguard (not a proof of identifiability), QuickMAFFS evaluates per-bin modal sharpness $`\kappa_{\text{mode},b}`$ (`w25 / w50` and `iqr / w50`); whenever $`\min_b \kappa_{\text{mode},b} < 0.15`$ without `anchor_mask`, QuickMAFFS locks non-linear slope parameters $`\hat{u}_{b,s} - \tilde{a}_b \equiv \hat{\delta}_{0,s}`$, reverts to global scalar mode shift, and widens scale uncertainty $`\gamma_{\text{scale}}`$.

#### 02.2.2 Intensity-Weighted 1-Stage Precursor Huber-LMM

1. **Label-Blind Precursor-Level Variance Trend (Evaluated at Fixed Precursor Baseline $`a_{gk}`$):** From preliminary within-protein centered precursor residuals $`r_{gki}^{(0)} = Y_{gki}^{\text{norm}} - \hat{\alpha}_{gk}^{(0)} - \hat{\mu}_{gi}^{(0)}`$ on proteins with $`\text{df}_{\text{pep},g} \ge 2`$, fit a positive non-increasing PAVA-regularized LOWESS variance curve $`\hat{v}_{\text{pep}}(a) \ge v_{\min} > 0`$ against precursor median intensity $`a_{gk} = \mathrm{median}_{i: R_{gki}=1} Y_{gki}^{\text{norm}}`$. Evaluate reliability weights strictly at the **fixed precursor median $`a_{gk}`$** (NEVER at the single noisy observation $`Y_{gki}^{\text{norm}}`$, which would correlate weights with observation noise $`\varepsilon_{gki}`$ and induce $`\mathbb{E}[\omega(Y)\varepsilon] > 0`$ bias!):

   ```math
   \omega_{gk} = \mathrm{clip}\!\left(\frac{\mathrm{median}_{k' \in \mathcal{K}_{gc}} \hat{v}_{\text{pep}}(a_{gk'})}{\max\!\left(\hat{v}_{\text{pep}}(a_{gk}), \, 10^{-6}\right)}, \; 0.20, \; 5.0\right).
   ```

2. **Connected-Component Weighted Schur-Complement LMM:** On the largest connected bipartite component $`(\mathcal{K}_{gc}, \mathcal{S}_{gc})`$ of protein $`g`$ ($`N_c = |\mathcal{S}_{gc}| \ge 2`$, disconnecting non-overlapping peptide islands to `NaN` so unidentifiable cross-island ratios are never fabricated), model:

   ```math
   Y_{gki}^{\text{norm}} = \alpha_{gk} + x_i^\top \beta_g + b_{gi} + \varepsilon_{gki}, \qquad b_{gi} \sim \mathcal{N}\!\left(0, \sigma_{\text{run},g}^2\right), \quad \varepsilon_{gki} \sim \mathcal{N}\!\left(0, \frac{\sigma_{\text{pep},g}^2}{\omega_{gk}}\right).
   ```

   With guarded DF-corrected MAD scale $`\hat{\sigma}_{\text{MAD},g} = \max(10^{-6}, \, 1.4826 \sqrt{n_{\text{obs},g} / \max(\text{df}_{\text{pep},g}, 1)} \mathrm{median}|\sqrt{\omega_{gk}} r_{gki}|)`$ and Huber weights $`w_{gki}^H = \min(1, c_{\text{pep}} \hat{\sigma}_{\text{MAD},g} / \max(|\sqrt{\omega_{gk}} r_{gki}|, 10^{-12}))`$, form combined weights $`W_{gki} = R_{gki} \omega_{gk} w_{gki}^H`$. Eliminating precursor effects $`\alpha_{gk}`$ via exact Schur complement yields the $`N_c \times N_c`$ weighted graph Laplacian $`L_{\mu,g}`$ (pseudoinverted strictly on the $`(N_c - 1)`$-dimensional zero-sum contrast subspace $`\mathbf{1}_{N_c}^\perp`$, guarding $`\mathrm{tr}(L_{\mu,g}^+) > 0`$; for single-precursor proteins $`|\mathcal{K}_{gc}| = 1`$, $`L_{\mu,g}^+ = 0`$ and $`K_g^{\text{eff}} = 1`$):

   ```math
   L_{\mu,g} = D_{\mu,g} - W_g^\top D_{\alpha,g}^{-1} W_g, \qquad \Sigma_{\text{run},g} = \sigma_{\text{run},g}^2 I_{N_c} + \sigma_{\text{pep},g}^2 L_{\mu,g}^+, \qquad K_g^{\text{eff}} = \begin{cases} \dfrac{N_c - 1}{\mathrm{tr}(L_{\mu,g}^+)} & \mathrm{tr}(L_{\mu,g}^+) > 0, \\ 1.0 & |\mathcal{K}_{gc}| = 1, \end{cases}
   ```

   solved in $`O(N_c^3)`$ via Harville REML updates for $`(\hat{\sigma}_{\text{run},g}^2, \hat{\sigma}_{\text{pep},g}^2) \ge 0`$ with Gaussian-Huber consistency factor $`\kappa_2(c_{\text{pep}}) = \mathbb{E}[\psi_{c_{\text{pep}}}(Z)^2]`$ on $`\hat{\sigma}_{\text{pep},g}^2`$.

#### 02.2.3 Joint Gauss-Hermite MNAR Composite Quasi-Likelihood & Small-$`n`$ 2D EB Shrinkage

1. **Run-Specific Probabilistic Detection Curve $`d_s(y)`$:** Conditional on latent run abundance $`Y_{gs} \sim \mathcal{N}(\mu_{gs}, \sigma_{gs}^2)`$ with $`\mu_{gs} = x_s^\top \beta_g`$ and marginal run variance $`\sigma_{gs}^2 = \tilde{\sigma}_{\text{bio},g}^2 + v_{\text{meas},gs}`$ (where $`v_{\text{meas},gs} = \tilde{\tau}_{\text{pep},g}^2 (L_{\mu,g}^+)_{ss}`$ for observed connected runs $`s \in \mathcal{S}_{gc}`$, and $`v_{\text{meas},gs} = \tilde{\tau}_{\text{pep},g}^2 / K_g^{\text{eff}}`$ for wholly unobserved runs $`s \in \mathcal{M}_g`$ that have no row in $`L_{\mu,g}`$), observation indicator $`R_{gs} \in \{0, 1\}`$ obeys:

   ```math
   d_s(y) := \mathbb{P}(R_{gs} = 1 \mid Y_{gs} = y) = (1 - \pi_{0,s}) \, G_{\text{link}}\!\left(\alpha_s + \beta_s y\right), \qquad \beta_s > 0, \quad \pi_{0,s} \in [10^{-4}, 0.50],
   ```

   with $`G_{\text{link}}(z) = \Phi(z)`$ (probit) or $`G_{\text{link}}(z) = \mathrm{expit}(z) = (1 + e^{-z})^{-1}`$ (logistic). Parameters $`(\hat{\pi}_{0,s}, \hat{\alpha}_s, \hat{\beta}_s)`$ are estimated **strictly label-blind** prior to testing: $`\hat{\pi}_{0,s}`$ from the missing fraction of the top-quartile abundance proteins, and $`(\hat{\alpha}_s, \hat{\beta}_s)`$ via 1D monotone IRLS of $`R_{gs}`$ on truncation-adjusted protein abundance $`\tilde{y}_g^{(0)}`$ across $`g = 1, \dots, G`$ with guarded dispersion bounds $`\beta_s \in [0.25/\max(\text{IQR}(Y), 0.1), \, 8.0/\max(\text{MAD}(Y), 0.05)]`$.
2. **Marginal Missingness Integral & Exact Zero-SciPy Quadrature (`quickmaffs_gh16_mnar_eval_f64`):**
   For missing run $`s \in \mathcal{M}_g = \{s : R_{gs} = 0\}`$ (excluding disconnected-island runs):

   ```math
   P_{\text{miss},s}(\mu, \sigma) = \int_{-\infty}^{\infty} \left[1 - d_s(y)\right] \frac{1}{\sqrt{2\pi}\sigma} \exp\!\left(-\frac{(y - \mu)^2}{2\sigma^2}\right) dy.
   ```

   - **Exact Probit Closed Form ($`G_{\text{link}} = \Phi`$, default exact production path & quadrature oracle):**

     ```math
     P_{\text{miss},s}^{\text{probit}}(\mu, \sigma) = \pi_{0,s} + (1 - \pi_{0,s}) \Phi\!\left(-\frac{\alpha_s + \beta_s \mu}{\sqrt{1 + \beta_s^2 \sigma^2}}\right).
     ```

   - **16-Point Gauss-Hermite Log-Sum-Exp Quadrature ($`G_{\text{link}} = \mathrm{expit}`$ or general smooth $`d_s`$):**
     Compute the 16 physicists' Hermite nodes and normalized log-weights without SciPy via the symmetric tridiagonal Golub-Welsch Jacobi matrix $`J \in \mathbb{R}^{16 \times 16}`$ ($`J_{k,k} = 0`$, $`J_{k,k+1} = J_{k+1,k} = \sqrt{k / 2}`$ for $`k = 1, \dots, 15`$; eigendecomposition $`J = V \mathrm{diag}(x) V^\top`$ yields nodes $`x_k`$ and normalized log-weights $`\ell_{w,k} = 2 \ln |V_{0,k}|`$ with $`\sum_{k=1}^{16} e^{\ell_{w,k}} = 1`$, embedded as `constexpr double` in C++17). At $`y_k = \mu + \sqrt{2}\sigma x_k`$ and $`z_k = \alpha_s + \beta_s y_k`$ with $`L_k^{\text{sig}} = \mathrm{expit}(z_k)`$, define node log-missingness $`\ell_{m,k} = \ln[1 - d_s(y_k)]`$ and its **exact overflow-free $`y_k`$-derivative** $`g_{m,k} = \frac{\partial \ell_{m,k}}{\partial y_k}`$:
     - For logistic:

       ```math
       \ell_{m,k} = \begin{cases} \ln\pi_{0,s} + \mathrm{log1p}\!\left(\dfrac{e^{-z_k}}{\pi_{0,s}}\right) - \mathrm{log1p}\!\left(e^{-z_k}\right) & z_k \ge 0, \; \pi_{0,s} > 0, \\ -z_k - \mathrm{log1p}\!\left(e^{-z_k}\right) & z_k \ge 0, \; \pi_{0,s} = 0, \\ \mathrm{log1p}\!\left(\pi_{0,s} e^{z_k}\right) - \mathrm{log1p}\!\left(e^{z_k}\right) & z_k < 0, \end{cases}
       ```

       ```math
       g_{m,k} = -\frac{\beta_s (1 - \pi_{0,s}) L_k^{\text{sig}}\left(1 - L_k^{\text{sig}}\right)}{1 - (1 - \pi_{0,s}) L_k^{\text{sig}}} = \begin{cases} -\dfrac{\beta_s (1 - \pi_{0,s}) e^{-z_k}}{\left(1 + e^{-z_k}\right)\left(e^{-z_k} + \pi_{0,s}\right)} & z_k \ge 0, \\ -\dfrac{\beta_s (1 - \pi_{0,s}) e^{z_k}}{\left(1 + e^{z_k}\right)\left(1 + \pi_{0,s} e^{z_k}\right)} & z_k < 0 \end{cases}
       ```

       *(reducing to $`-\beta_s \mathrm{expit}(z_k)`$ when $`\pi_{0,s} = 0`$, and decaying smoothly to $`0`$ as $`z_k \to +\infty`$ when $`\pi_{0,s} > 0`$).*
     - For probit quadrature mode: $`\ell_{m,k}`$ uses Laplace's 24-step continued-fraction Mills ratio $`\ln \Phi(-z_k) = -\frac{1}{2} z_k^2 - \frac{1}{2}\ln(2\pi) - \ln(z_k + \mathrm{cf}(z_k))`$ for $`z_k > 8`$ when $`\pi_{0,s} = 0`$, preventing underflow down to $`z_k \approx 500`$.
     Accumulating $`L_k = \ell_{w,k} + \ell_{m,k}`$ with $`L_{\max} = \max_{1 \le k \le 16} L_k`$ and $`\gamma_k = \exp(L_k - L_{\max}) / \sum_{j=1}^{16} \exp(L_j - L_{\max})`$ yields:

     ```math
     \ln P_{\text{miss},s}(\mu, \sigma) = L_{\max} + \ln \sum_{k=1}^{16} \exp(L_k - L_{\max}), \quad \frac{\partial \ln P_{\text{miss},s}}{\partial \mu} = \sum_{k=1}^{16} \gamma_k g_{m,k}, \quad \frac{\partial \ln P_{\text{miss},s}}{\partial \ln \sigma} = \sum_{k=1}^{16} \gamma_k \left(\sqrt{2}\,\sigma x_k\right) g_{m,k}.
     ```

3. **Penalized Composite Profile Quasi-Likelihood & Small-$`n`$ 2D Empirical Bayes Shrinkage:**
   - Moderate within-protein precursor variance $`\hat{\sigma}_{\text{pep},g}^2`$ via Winsorized log-$`F`$ Smyth EB (`_eb_moderate_tau2`), then fit the 2D monotone-non-increasing PAVA surface $`(s_0^2(A_g, \ln K_g^{\text{eff}}), d_0(A_g, \ln K_g^{\text{eff}}))`$ on run-level HC2/CR2 variances across observed proteins (`_fit_2d_ak_eb_surface`), applying Phipson outlier attenuation $`d_{0,g} = d_0(A_g, \ln K_g^{\text{eff}}) \cdot a_{\text{Phipson}}(\hat{s}_g^2 / s_{0,g}^2)`$ plus an explicit hyper-variable outlier guard ($`\tilde{\sigma}_g^2 = \hat{s}_g^2, d_{0,g} = 0`$ whenever $`a_{\text{Phipson}} < 10^{-4}`$ and $`\hat{s}_g^2 > s_{0,g}^2`$):

     ```math
     \tilde{\sigma}_g^2 = \frac{\text{df}_{\text{obs},g} \hat{s}_g^2 + d_{0,g} s_{0,g}^2}{\text{df}_{\text{obs},g} + d_{0,g}}, \qquad \text{df}_{\text{post},g} = \text{df}_{\text{obs},g} + d_{0,g}.
     ```

   - Because an unconstrained all-missing arm (`0 vs m`, $`m \ge 2`$) with strictly increasing $`d_s(y)`$ otherwise drives the missing-arm linear predictor toward $`-\infty`$, include a weak zero-centered Empirical-Bayes contrast ridge prior $`-\frac{1}{2 \tau_\beta^2} (c^\top \beta_g)^2`$ ($`\tau_\beta = 6.0`$ $`\log_2`$ units, matching `v2.0` regularized Tobit; equal to $`0`$ under $`H_0 : c^\top \beta_g = 0`$) in the marginal composite quasi-log-likelihood:

     ```math
     \ell_{\text{comp},g}(\beta_g; \tilde{\sigma}_g^2) = -\sum_{s \in \mathcal{O}_g} \frac{\rho_{\text{Huber}}\!\left((y_{gs} - x_s^\top \beta_g)/\tilde{\sigma}_{gs}\right)}{\kappa_2(c_H)} + \sum_{s \in \mathcal{M}_g} \ln P_{\text{miss},s}\!\left(x_s^\top \beta_g, \tilde{\sigma}_{gs}\right) - \frac{\left(c^\top \beta_g\right)^2}{2 \tau_\beta^2}.
     ```

     Maximize $`\ell_{\text{comp},g}`$ under unconstrained $`\hat{\beta}_g^{(1)}`$ and contrast-constrained $`\hat{\beta}_g^{(0)}`$ ($`c^\top \beta_g^{(0)} = 0`$) via damped Newton-Raphson, and calibrate the sandwich-adjusted quasi-LRT statistic against the moderated $`F(1, \text{df}_{\text{post},g})`$ reference distribution:

     ```math
     F_{\text{GH-MNAR},g} = \frac{2\left[\ell_{\text{comp},g}(\hat{\beta}_g^{(1)}; \tilde{\sigma}_g^2) - \ell_{\text{comp},g}(\hat{\beta}_g^{(0)}; \tilde{\sigma}_g^2)\right]}{\max\!\left(1.0, \, V_{\text{CR2},g} / V_{\text{model},g}\right)} \stackrel{\text{approx}}{\sim} F\!\left(1, \, \text{df}_{\text{post},g}\right)
     ```

     (using the full connected-run GLS/composite sandwich $`V_{\text{CR2},g}`$ when both arms have $`\ge 2`$ observed runs, and $`V_{\text{CR2},g} / V_{\text{model},g} = 1`$ on `0 vs m` / `1 vs m` penalized boundary-rescued proteins).

### 02.3 Explicit Assumptions & Failure Modes
- **Majority Shifted Proteome Without Spike-In Anchors:** Violates Theorem 02.1 condition (2); preflight modal-sharpness audit locks dynamic-range spline slopes to zero and widens `gamma_scale`.
- **Disconnected Peptide Islands Across Arms:** If arm 0 observes only peptides $`\{1, 2\}`$ and arm 1 observes only peptides $`\{3, 4\}`$ with zero shared bridge run, relative abundance is non-identifiable because $`\alpha_k`$ has arbitrary per-peptide ionization offset; bipartite BFS retains only the largest connected component and masks disconnected runs to `NaN` (not MNAR dropout!).
- **All-Missing / Ultra-Sparse Proteins ($`n_{\text{obs},g} < 2`$ or $`0\text{ vs }1`$):** Marked `testable = False` (`p_raw = NaN`) rather than fabricating fold-changes purely from prior detection curves.

### 02.4 Independent Verification, Null Calibration, & `v3` vs `v2` Gates
- **Reference Parity (`audits/verify_receipt_02_proteomics.py`):** 50-line pure-NumPy Golub-Welsch GH-16 + forward-map inverse spline + Schur-Laplacian script asserting `< 1e-13` agreement between Python and C++17 `quickmaffs_gh16_mnar_eval_f64` (both log-likelihood and analytical `d_mu`, `d_log_sigma` gradients) and `< 1e-8` agreement between 16-point GH probit quadrature and the exact closed-form probit integral across smooth detection regimes $`\beta_s \sigma \le 1.0`$ (with production `link="probit"` evaluating the exact closed form directly).
- **Null & Empirical Delta Gates:** `0` FPs across all 9 balanced `2A+1B vs 1A+2B` Human 1:1 null splits on `navarro2016_dia_hye124`; Human null median $`|\log_2\text{FC}| \le 0.02`$ and empirical FDP $`\le 0.05`$ on `cox2014_peptides_3v3`; paired common-input recall increase over `v2.0` (`40.0%` on CPTAC6 `3v3`, `58.86%` on Navarro HYE124) at controlled FDP $`\le 0.05`$.

---

## 03. Splicing: Boundary-Permitting Beta-Binomial / Quasi-Multinomial Profile LRT, Exact Small-Count Calibration, and Strict `ihw_covariate` Ancillarity

### 03.1 Plain-English Biological Problem & `v2.0` Forensic Evidence

Spliceosome mutations (such as *SF3B1* K700E in CLL and NALM-6) activate de novo cryptic 3' splice sites that have **exact zero reads (`k = 0`) across all wild-type replicates** and `5` to `30` reads across mutant replicates (complete separation on the boundary of the probability simplex). Forensic inspection of `quickmaffs/plugins/splicing.py` (`run_splicing_ql_cm_de`, lines 5172-5201, 6537, and 6704-6730) reveals two coupled `v2.0` limitations:
1. In `v2.0`, `valid_hc2` explicitly excluded contrast-separated junctions (`~is_csep_ev`) because `idx_full_j` dropped boundary zero-arm samples (`~bz_f[j]`), leaving single-replicate technical bursts (`[0,...,0]` vs `[6,0,...,0]` in `wt_pancreas_cellline_stratified_null_9v9`, `45,639` junctions) unguarded by HC2 against a cluster-pooled dispersion `s2_cl_post ~ 1.0`.
2. To prevent continuous $`\chi^2_1 / F`$ deviance over-rejection on ultra-sparse boundary junctions in WT Pancreas `9v9` (`0` FPs achieved), `v2.0` applied a heuristic cubic-window continuity penalty across *all* junctions with minority active count `s_min < 10` (`dd_cc = (sqrt(dd) - 0.50 * w_s / sqrt(s_min))^2`). That heuristic indiscriminately penalized **genuinely replicated** cryptic 3'SS switches (`[0, 0, 0]` vs `[3, 3, 3]`, $`s_{\min} = 9`$) where `v2.0` recovered `102` BH / `105` IHW cryptic 3'SS junctions on `isogenic_nalm6_k700e_3v3` (vs `108` for `edgeR::diffSpliceDGE`) and `271` BH / `303` IHW on `primary_cll_7v6` (vs `326` for `edgeR`, while `DRIMSeq` recovered only `69` and `228` in `184.9 s` and `490.3 s` vs `0.66 s` and `2.51 s` for QuickMAFFS).
3. Optional external prior covariates for Independent Hypothesis Weighting (`ihw_covariate`) risk silent FDR inflation or circular enrichment bias if null-ancillarity and benchmark-evaluation isolation are not mathematically enforced.

### 03.2 Exact Mathematical Specification

#### 03.2.1 Exact Boundary-Permitting Profile LRT on the Closed Simplex $`\bar{\Delta}_{J_c - 1}`$

For splicing cluster $`c`$ with $`J_c \ge 2`$ active junction categories and covered samples $`\mathcal{O}_c = \{i : N_{ci} > 0\}`$ ($`Y_{ji} \ge 0`$, $`\sum_{j=1}^{J_c} Y_{ji} = N_{ci}`$):

1. **Closed-Simplex Beta-Binomial Log-Likelihood ($`\pi_{ji} \in [0, 1]`$, intra-cluster correlation $`\rho_{ci} \in [0, 1)`$):**
   For any junction $`j`$ with count $`k = Y_{ji}`$, total $`n = N_{ci} \ge 1`$, branching explicitly on $`\rho_{ci} = 0`$ before forming $`M = (1 - \rho_{ci}) / \rho_{ci} \in (0, \infty)`$:

   ```math
   \ell_{\text{BB}}(k, n; \pi, \rho) = \begin{cases} \ln\binom{n}{k} + \ln B\!\left(k + \pi M, \, n - k + (1 - \pi) M\right) - \ln B\!\left(\pi M, \, (1 - \pi) M\right) & \pi \in (0, 1), \; \rho > 0, \\ \ln\binom{n}{k} + k \ln\pi + (n - k)\ln(1 - \pi) & \pi \in (0, 1), \; \rho = 0, \\ 0 & (\pi = 0 \text{ and } k = 0) \text{ or } (\pi = 1 \text{ and } k = n), \\ -\infty & (\pi = 0 \text{ and } k > 0) \text{ or } (\pi = 1 \text{ and } k < n). \end{cases}
   ```

   Verify continuity at the boundary: as $`\pi \to 0^+`$ with $`k = 0`$, $`\frac{B(\pi M, n + (1-\pi)M)}{B(\pi M, (1-\pi)M)} = \prod_{r=0}^{n-1} \frac{(1-\rho)(1-\pi) + r\rho}{(1-\rho) + r\rho} \to 1`$, so $`\lim_{\pi \to 0^+} \ell_{\text{BB}}(0, n; \pi, \rho) = 0`$ identically for all $`\rho \in [0, 1)`$.
2. **Closed-Simplex Conditional-NB / Quasi-Multinomial Deviance Element ($`\hat{\mu}_{ji} = N_{ci} \hat{\pi}_{ji} \in [0, N_{ci}]`$, branching on $`y = 0`$ before logarithms):**

   ```math
   d_{\text{NB}}(y, \mu; \phi) = \begin{cases} 0 & y = 0, \; \mu = 0, \\ +\infty & y > 0, \; \mu = 0, \\ 2 \phi^{-1} \ln(1 + \phi \mu) & y = 0, \; \mu > 0, \; \phi > 0, \\ 2 \mu & y = 0, \; \mu > 0, \; \phi = 0, \\ 2 \left[ y \ln\!\left(\dfrac{y}{\mu}\right) - \left(y + \phi^{-1}\right) \ln\!\left(\dfrac{1 + \phi y}{1 + \phi \mu}\right) \right] & y > 0, \; \mu > 0, \; \phi > 0, \\ 2 \left[ y \ln(y / \mu) - (y - \mu) \right] & y > 0, \; \mu > 0, \; \phi = 0. \end{cases}
   ```

3. **$`\mathrm{GL}(F)`$-Invariant Active-Cone Profile Optimization (Full & Null Recession Faces):**
   Let $`Q_{\text{full}} \in \mathbb{R}^{|\mathcal{O}_c| \times r}`$ ($`Q_{\text{full}}^\top Q_{\text{full}} = I_r`$) and $`Q_{\text{null}} \in \mathbb{R}^{|\mathcal{O}_c| \times (r - 1)}`$ be the orthonormal nested column bases of $`X_{\mathcal{O}_c}`$ and $`X_{\mathcal{O}_c}(\ker c^\top)`$. In **both** the full model ($`Q_{\text{full}}`$) and the null model ($`Q_{\text{null}}`$, where nuisance strata can also be all-zero or all-saturated even when $`S_j > 0`$), identify any boundary recession faces: all-zero faces $`\mathcal{Z}_j = \{i \in \mathcal{O}_c : (Q d)_i < 0\}`$ where $`Y_{ji} = 0 \; \forall i \in \mathcal{Z}_j`$, and all-saturated faces $`\mathcal{U}_j = \{i \in \mathcal{O}_c : (Q d)_i > 0\}`$ where $`Y_{ji} = N_{ci} \; \forall i \in \mathcal{U}_j`$ (`empty_arm_direction` witness $`d`$ vanishing on the remaining interior support $`\mathcal{A}_{j,\text{int}} = \mathcal{O}_c \setminus (\mathcal{Z}_j \cup \mathcal{U}_j)`$):
   - Along the recession ray $`\gamma(\tau) = \gamma_0 + \tau d`$ as $`\tau \to +\infty`$, $`\pi_{ji} \to 0`$ on $`\mathcal{Z}_j`$ and $`\pi_{ji} \to 1`$ on $`\mathcal{U}_j`$ (each contributing exact `0` boundary deviance / `0` BB log-likelihood), while leaving linear predictors on $`\mathcal{A}_{j,\text{int}}`$ invariant.
   - Profiling therefore maximizes the interior likelihood strictly on the reduced orthonormal bases $`U_{j,\text{int}}^{(1)} = \mathrm{orth}(Q_{\text{full}, \mathcal{A}_{j,\text{int}}^{(1)}})`$ and $`U_{j,\text{int}}^{(0)} = \mathrm{orth}(Q_{\text{null}, \mathcal{A}_{j,\text{int}}^{(0)}})`$ without artificial $`|\beta|`$ caps, producing a finite profile deviance drop $`\Delta D_j = D_j(\hat{\pi}^{(0)}) - D_j(\hat{\pi}^{(1)}) \ge 0`$ (or BB profile LRT $`\Lambda_{\text{BB},j} = 2[\ell_{\text{BB},j}(\hat{\pi}^{(1)}) - \ell_{\text{BB},j}(\hat{\pi}^{(0)})] \ge 0`$) that is **strictly invariant under $`(X, c) \mapsto (X M, M^\top c)`$ for every invertible $`M \in \mathrm{GL}(F)`$**.

#### 03.2.2 Clean Mathematical Replacement of Heuristic `s_min < 10` Penalty

QuickMAFFS `v3.0` removes the ad-hoc `s_min < 10` cubic spline penalty completely and replaces it with two principled mechanisms:

1. **Pillar A: Boundary-Valid Active-Support Replicate Quasi-Dispersion & Null-Score Leverage Guard (Separating `[0,0,0] vs [3,3,3]` from `[0,...,0] vs [9,0,...,0]`):**
   - *Null-Subspace HC2/CR2 + Active-Support Replicate Dispersion Across ALL Junctions (Including Separated `is_csep_ev`):* On the non-boundary interior full-model support $`\mathcal{A}_{j,\text{int}}^{(1)}`$ of size $`n_{j,+} = |\mathcal{A}_{j,\text{int}}^{(1)}|`$ and reduced rank $`r_{j,+} = \mathrm{rank}(Q_{\text{full},\mathcal{A}_{j,\text{int}}^{(1)}})`$, whenever $`\text{df}_{j,+} = n_{j,+} - r_{j,+} \ge 1`$, compute the active-support replicate quasi-dispersion from the paired binomial/conditional-NB deviance residuals $`d_{ji}^{\text{pair}}(\hat{\pi}^{(1)}) = d_{\text{NB}}(Y_{ji}, \hat{\mu}_{ji}^{(1)}; \hat{\phi}_i) + d_{\text{NB}}(N_{ci} - Y_{ji}, N_{ci} - \hat{\mu}_{ji}^{(1)}; \hat{\phi}_i)`$:

     ```math
     \hat{s}_{j,\text{act}}^2 = \frac{1}{\text{df}_{j,+}} \sum_{i \in \mathcal{A}_{j,\text{int}}^{(1)}} d_{ji}^{\text{pair}}\!\left(\hat{\pi}^{(1)}\right), \qquad \tilde{s}_{j,\text{act}}^2 = \max\!\left(f_{\text{bin},j}, \; \frac{\text{df}_{j,+} \hat{s}_{j,\text{act}}^2 + d_{0,j}^{\text{att}} s_{0,c}^2}{\text{df}_{j,+} + d_{0,j}^{\text{att}}}\right),
     ```

     where $`d_{0,j}^{\text{att}} = d_{0,c} \cdot a_{\text{Phipson}}(\hat{s}_{j,\text{act}}^2 / s_{0,c}^2, \text{df}_{j,+}, d_{0,c})`$ attenuates prior degrees of freedom toward zero whenever $`\hat{s}_{j,\text{act}}^2 \gg s_{0,c}^2`$ (paired with null-model HC2/CR2 leverage screening on $`\mathcal{A}_{j,\text{int}}^{(0)}`$).
   - *Diagnostic verification:* On a single-replicate technical burst $`Y_j = [0,\dots,0 \mid 9,0,\dots,0]`$ in a `9v9` equal-depth null ($`\text{df}_{j,+} = 8`$, active-arm fitted mean $`\hat{\mu}_{j,+} = 1.0`$, rare-junction Poisson limit), $`\sum_{i \in \mathcal{A}_{j,\text{int}}^{(1)}} d_{ji} \approx 2[(9 \ln 9 - 9 + 1) + 8(1)] = 2(9\ln 9) = 39.55 \implies \hat{s}_{j,\text{act}}^2 \approx 39.55 / 8 = 4.94 \gg 1`$, driving $`d_{0,j}^{\text{att}} \to 0`$ and deflating $`F_j = \Delta D_j / \max(\tilde{s}_{c,\text{post}}^2, \tilde{s}_{j,\text{act}}^2)`$ onto $`\text{df}_{j,+} = 8`$. Conversely, on a replicated *SF3B1* cryptic switch $`Y_j = [0,0,0 \mid 3,3,3]`$ ($`\text{df}_{j,+} = 2`$), $`\hat{s}_{j,\text{act}}^2 \approx 0`$, so $`\tilde{s}_{j,\text{act}}^2`$ remains at the cluster-moderated floor with zero artificial attenuation.
2. **Pillar B: Discrete Conditional Overdispersed Beta-Binomial Tail Guard $`p_{\text{BB-cond},j}`$ (Eliminating Small-Count Lattice $`G^2`$ Inflation Without `s_min` Cutoffs):**
   - For binary or stratified binary contrasts partitioning contrast-active samples into $`(\mathcal{A}_0, \mathcal{A}_1)`$ with observed arm junction totals $`S_{0,j} = \sum_{i \in \mathcal{A}_0} Y_{ji}`$, $`S_{1,j} = \sum_{i \in \mathcal{A}_1} Y_{ji}`$, and $`S_j = S_{0,j} + S_{1,j} \ge 1`$ (and positive null expected arm totals $`E_{0,j}^{(0)} = \sum_{i \in \mathcal{A}_0} \hat{\mu}_{ji}^{(0)} > 0`$, $`E_{1,j}^{(0)} = \sum_{i \in \mathcal{A}_1} \hat{\mu}_{ji}^{(0)} > 0`$):
     In the rare-junction conditional Poisson / Negative-Binomial limit ($`Y_{ji} \ll N_{ci}`$; whereas finite-$`N_{ci}`$ Binomial convolution yields a generalized hypergeometric law whose variance is strictly *smaller* than $`\mathrm{Binomial}(S_j, q_{0,j})`$, making the Binomial/Beta-Binomial envelope conservative!), define the null arm allocation share and overdispersion inflation factor:

     ```math
     q_{0,j} = \frac{E_{1,j}^{(0)}}{E_{0,j}^{(0)} + E_{1,j}^{(0)}} \in (0, 1), \qquad \tau_{\text{cond},j} = \max\!\left(1.0, \; \frac{\max(\tilde{s}_{c,\text{post}}^2, \tilde{s}_{j,\text{act}}^2)}{f_{\text{bin},j}}\right).
     ```

     Calibrate $`(S_{1,j} \mid S_j)`$ against the discrete $`\mathrm{BetaBinomial}(S_j; \, \alpha_{\text{cond},j}, \beta_{\text{cond},j})`$ distribution with mean $`S_j q_{0,j}`$ and variance $`S_j q_{0,j}(1 - q_{0,j}) \min(\tau_{\text{cond},j}, S_j)`$:
     - If $`\tau_{\text{cond},j} \le 1 + 10^{-8}`$ or $`S_j = 1`$: discrete $`\mathrm{Binomial}(S_j, q_{0,j})`$ two-sided likelihood/PMF tail `{k in 0..S_j : p_Bin(k) <= p_Bin(S_{1,j}) * (1 + 1e-12)}`.
     - If $`\tau_{\text{cond},j} > 1 + 10^{-8}`$ and $`S_j \ge 2`$: $`\rho_{\text{cond},j} = \min\!\left(\frac{\tau_{\text{cond},j} - 1}{S_j - 1}, \, 1 - 10^{-6}\right)`$, $`\alpha_{\text{cond},j} = q_{0,j} \frac{1 - \rho_{\text{cond},j}}{\rho_{\text{cond},j}}`$, $`\beta_{\text{cond},j} = (1 - q_{0,j}) \frac{1 - \rho_{\text{cond},j}}{\rho_{\text{cond},j}}`$, evaluated via discrete log-PMF recurrence over $`k \in \{0, \dots, S_j\}`$ (when $`S_j \le 512`$, else $`p_{\text{BB-cond},j} = 0`$ as continuous $`F`$-profile asymptotics are already accurate), summing $`\{k : p_{\text{BB}}(k) \le p_{\text{BB}}(S_{1,j})(1 + 10^{-12})\}`$.
   - For general continuous predictors $`X`$ (no binary arm partition): set $`p_{\text{BB-cond},j} = 0`$ and divide $`\Delta D_j`$ by the total-count-consistent Bartlett factor $`c_{\text{Bart},j} = 1 + \frac{1}{6 \max(E_{\text{eff},j}^{(0)}, 0.5)}`$ where $`E_{\text{eff},j}^{(0)} = \left(\sum_{i \in \mathcal{O}_c} (h_{ji}^{\text{contrast}} / \max(\hat{\mu}_{ji}^{(0)}, 10^{-8}))\right)^{-1}`$ scales linearly with total junction count $`S_j`$ ($`c_{\text{Bart},j} = 1 + O(S_j^{-1}) \to 1`$ as $`S_j \to \infty`$).
   - Final calibrated junction $`p`$-value (converting back to $`F_{\text{eff},j}`$ via upper-tail inverse survival function `f_isf(p_raw_j, 1.0, df_eff_j)` so small $`p \ll 10^{-16}`$ never suffer `1 - p` underflow):

     ```math
     p_{\text{raw},j} = \max\!\left(p_{F\text{-profile},j}, \; p_{\text{BB-cond},j}\right), \qquad F_{\text{eff},j} = S_{F(1, \text{df}_{\text{eff},j})}^{-1}\!\left(p_{\text{raw},j}\right).
     ```

     *(Verification on `0 vs 4` at $`q_0 = 0.5, \tau_{\text{cond}} = 1`$: $`p_{\text{BB-cond}} = 2 (0.5)^4 = 0.125`$, blocking discrete $`G^2`$ leakage; on replicated `0 vs [4,4,4]` ($`S_j = 12, \tilde{s}_{\text{act}}^2 = 1`$): $`p_{\text{BB-cond}} = 2(0.5)^{12} = 4.88 \times 10^{-4}`$, preserving cryptic-switch sensitivity with zero heuristic window!)*

#### 03.2.3 Null-Ancillarity & Non-Circularity Requirements for `ihw_covariate`

When an optional external or internal covariate $`A_j \in \mathbb{R}`$ (`ihw_covariate`) is supplied to `_cluster_grouped_ihw`:

1. **Proposition 03.1 (Sufficient Conditional Super-Uniformity & Weight Normalization for Cross-Fitted IHW):** Cross-fitted weighted BH with cluster-atomic fold weights $`W_j = w^{(-\text{fold}(c(j)))}(A_j)`$ normalized to $`\frac{1}{m_{\ell}} \sum_{j \in \mathcal{F}_\ell} W_j = 1`$ preserves asymptotic/finite-sample FDR control under the Ignatiadis & Huber (2021) regularity conditions whenever, for every null junction $`j \in \mathcal{H}_0`$, the calibrated $`p`$-value is conditionally super-uniform given $`A_j`$:

   ```math
   \mathbb{P}_{H_0}\!\left(P_{\text{raw},j} \le t \,\middle|\, A_j = a\right) \le t \qquad \forall t \in [0, 1], \; \text{a.e. } a.
   ```

   - *Admissible covariates:* (i) Functions of pooled null sufficient statistics $`(N_{c,\text{tot}}, S_{j,\text{tot}} = \sum_{i=1}^N Y_{ji}, \bar{\pi}_j^{(0)} = S_{j,\text{tot}} / N_{c,\text{tot}})`$ paired with Pillar B small-count calibration so low-$`S_j`$ bins remain super-uniform, and/or (ii) external sequence/annotation features frozen prior to the dataset (e.g. splice-site motif strength, intron length, conservation).
   - *Diagnostic Preflight Screen Against Contrast Leakage:* QuickMAFFS rejects direct contrast outputs (`|delta_psi|`, `s_min`, `p_raw`) and runs a fast diagnostic label-permutation rank-correlation screen when `ihw_covariate` is user-supplied, raising `ValueError` if $`|\rho_{\text{Spearman}}(A, |T_{\text{perm}}|)|`$ exceeds $`4\sigma`$ (a necessary diagnostic screen against contrast-leaked covariates, complementing Pillar B conditional null calibration).
2. **Cluster-Atomic Cross-Fitting:** Because junctions $`j_1, j_2 \in c`$ satisfy $`\sum_{j \in c} Y_{ji} = N_{ci}`$, their null $`p`$-values are strongly dependent ($`P_{j_1} = P_{j_2}`$ when $`J_c = 2`$). Cross-fitting folds $`\mathcal{F}_1, \dots, \mathcal{F}_K`$ MUST partition whole splicing clusters atomically ($`\text{fold}(j) = \text{fold}(c(j))`$) in canonical row-order-independent rank order.
3. **Zero Circular Benchmark Evaluation Leakage:** If discovery quality is scored by enrichment for an annotation $`G_j^{\text{eval}} \in \{0, 1\}`$ (e.g. `is_cryptic_3ss_10_35`), including $`G_j^{\text{eval}}`$ (or coordinates deterministic of $`G_j^{\text{eval}}`$) inside `ihw_covariate` assigns higher prior weights $`w_1 > w_0`$ to $`G_j^{\text{eval}} = 1`$, biasing even null false positives toward OR $`\approx w_1 / w_0 > 1`$. Default `run_splicing_ql_cm_de` MUST use only label-blind pooled usage/depth covariates; any benchmark using an external biological prior in `ihw_covariate` must evaluate enrichment strictly on held-out orthogonal validation markers or stratify enrichment by IHW weight bin.

### 03.3 Explicit Assumptions, Verification, & `v3` vs `v2` Gates
- **Failure Modes:** Unreplicated `1 vs 1` arms or clusters where all samples have $`N_{ci} = 0`$ are marked `testable = False`; donor-clustered splicing with $`P < 3`$ donors refuses `matrix_eb_cr2` df inflation (`nu_max = 0`).
- **Reference Parity (`audits/verify_receipt_03_splicing.py`):** 50-line pure-NumPy closed-simplex Beta-Binomial / conditional-NB profile LRT + discrete conditional Beta-Binomial recurrence asserting `< 1e-12` parity against `libquickmaffs_splicing.so`, exact $`\mathrm{GL}(F)`$ design-reparameterization invariance (`< 1e-12`), and junction row-permutation invariance.
- **Null & Empirical Delta Gates:** Strict `0` BH and `0` IHW false positives on `wt_pancreas_cellline_stratified_null_9v9` (`45,639` junctions), with zero `s_min < 10` heuristic code remaining and improved cryptic 3'SS recall on `isogenic_nalm6_k700e_3v3` (`> 102` BH) and `primary_cll_7v6` (`> 271` BH) at sub-3-second runtime.

---

## 04. Survival: Mundlak Within-Between Penalized Laplace Hospital-Frailty Cox Model, 2-df Crossing-Hazard Time Basis, and `O(N)` Cached Risk-Set Algebra

### 04.1 Plain-English Biological Problem & `v2.0` Forensic Evidence

Multi-center clinical oncology cohorts (such as TCGA, collected across $`H = 33`$ to $`40`$ Tissue Source Sites `TSS`) suffer simultaneous **between-hospital batch/referral confounding**, **sparse per-hospital event counts**, and **non-proportional crossing hazards**:
- In `benchmarks/v2_specialist_results.json` (`vertical_1_survival`), TCGA BRCA has $`N = 1,073`$ patients across $`H = 40`$ hospitals, but only $`E = 151`$ deaths (`3.78` deaths per hospital). Stratifying baseline hazards by hospital achieves `[0, 0, 0, 0, 0]` within-TSS null false positives, yet fragments risk sets into 40 small strata, calling **`0` genes at BH FDR `0.05`** (`3` genes at $`p < 10^{-3}`$ for `quickmaffs_v2_stratified_matrix_eb`, and `19` genes at $`p < 10^{-3}`$ for `quickmaffs_v2_stratified_tempered_matrix_eb`).
- Conversely, shared-baseline Gaussian frailty (`coxme` `(1 | tss)`) pools risk sets across all $`1,073`$ patients (`89` vs `19` genes at $`p < 10^{-3}`$ on the identical 400-gene benchmark subset of top-200 QuickMAFFS-ranked + 200 random genes), but (i) requires `191.7 s` extrapolated on 8 cores (`11.77 ms/gene`), and (ii) assumes random-effects orthogonality $`\mathrm{Cov}(\bar{x}_{hg}, u_h) = 0`$, risking confounding bias whenever hospital RNA batch shifts $`\bar{x}_{hg}`$ correlate with hospital mortality frailty $`u_h`$. Meanwhile, `survival::coxph` with `strata(tss) + cluster(tss)` leaks up to `391` null FPs in BRCA and `91` in LUAD.
- Finally, 1-df proportional-hazards tests cancel early deleterious vs late protective hazard phases (e.g. post-surgical inflammation vs adaptive anti-tumor immunity).

### 04.2 Exact Mathematical Specification

#### 04.2.1 Shared-Baseline Penalized Laplace Hospital-Frailty Null Model (Fit Once in $`O(N r_z + M H^2 + H^3)`$)

Order patients $`i \in \{1, \dots, N\}`$ by ascending follow-up time $`t_1 \le \dots \le t_N`$ with event indicators $`\delta_i \in \{0, 1\}`$, hospital memberships $`h(i) \in \{1, \dots, H\}`$ ($`\mathcal{I}_h = \{i : h(i) = h\}`$, $`n_h = |\mathcal{I}_h|`$), unique event times $`t_{(1)} < \dots < t_{(M)}`$ with tie multiplicities $`d_m = \sum_{i : t_i = t_{(m)}} \delta_i`$ ($`D = \sum_{m=1}^M d_m`$), and risk sets $`\mathcal{R}_m = \{i : t_i \ge t_{(m)}\}`$. Orthonormalize clinical covariates (decomposed into within- and between-hospital columns if site-varying) into $`Q_z \in \mathbb{R}^{N \times r_z}`$.

Under the global gene-free null $`H_0`$, hazard is $`\lambda_i^{(0)}(t \mid Q_{z,i}, u_{h(i)}) = \lambda_0(t) \exp(\eta_i^{(0)})`$ with $`\eta_i^{(0)} = q_{z,i}^\top \gamma + u_{h(i)}`$ and $`u_h \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)`$. For given $`\tau^2 > 0`$, maximize the penalized Breslow log-likelihood over $`(\gamma, u) \in \mathbb{R}^{r_z + H}`$:

```math
\ell_{\text{pen}}(\gamma, u; \tau^2) = \sum_{i=1}^N \delta_i \left(q_{z,i}^\top \gamma + u_{h(i)}\right) - \sum_{m=1}^M d_m \ln S_0(m; \gamma, u) - \frac{1}{2\tau^2} \sum_{h=1}^H u_h^2, \qquad S_0(m; \gamma, u) = \sum_{i \in \mathcal{R}_m} e^{\eta_i^{(0)}}.
```

With weights $`w_i = e^{\eta_i^{(0)}}`$, hospital risk-set shares $`\pi_{m,h} = (\sum_{i \in \mathcal{I}_h \cap \mathcal{R}_m} w_i) / S_0(m)`$, and cumulative baseline hazard $`H_{0,i}^{(0)} = \sum_{m : t_{(m)} \le t_i} \frac{d_m}{S_0(m)}`$, the penalized frailty Hessian block is:

```math
\left(K_{uu}(\gamma, u; \tau^2)\right)_{hh'} = \left(\mathcal{I}_{uu}\right)_{hh'} + \tau^{-2} \delta_{hh'} = \delta_{hh'} \sum_{i \in \mathcal{I}_h} w_i H_{0,i}^{(0)} - \sum_{m=1}^M d_m \pi_{m,h} \pi_{m,h'} + \tau^{-2} \delta_{hh'} \succ 0.
```

Select $`\hat{\tau}^2 \in [0, 4.0]`$ by maximizing the constant-matched Laplace marginal profile log-likelihood (Therneau, Grambsch, & Pankratz 2003; integrating $`u \in \mathbb{R}^H`$ at fixed $`\gamma`$ uses $`-\frac{1}{2}\ln\det(I_H + \tau^2 \mathcal{I}_{uu})`$, while full REML-like joint Laplace integration over $`(\gamma, u)`$ includes $`-\frac{1}{2}\ln\det^+(\mathcal{I}_{zz})`$ consistently at both $`\tau^2 > 0`$ and $`\tau^2 = 0`$):

```math
\ell_{\text{Lap}}(\tau^2) = \ell_{\text{pen}}\!\left(\hat{\gamma}(\tau^2), \hat{u}(\tau^2); \tau^2\right) - \frac{1}{2} \ln\det\nolimits^+\!\left(\mathcal{I}_{zz}(\hat{\gamma}, \hat{u})\right) - \frac{1}{2} \ln\det\!\left(I_H + \tau^2 \widetilde{\mathcal{I}}_{uu}(\hat{\gamma}, \hat{u})\right),
```

where $`\widetilde{\mathcal{I}}_{uu} = \mathcal{I}_{uu} - \mathcal{I}_{uz} \mathcal{I}_{zz}^+ \mathcal{I}_{zu}`$ (so $`\tau^2 \widetilde{K}_{uu} = I_H + \tau^2 \widetilde{\mathcal{I}}_{uu} \to I_H`$ continuously as $`\tau^2 \to 0^+`$, matching $`\ell_{\text{Lap}}(0) = \ell_{\text{Cox}}(\hat{\gamma}(0), \mathbf{0}) - \frac{1}{2}\ln\det^+(\mathcal{I}_{zz}(\hat{\gamma}(0), \mathbf{0}))`$ with zero constant mismatch), maximized via Brent search on $`\tau^2 \in [0, 4.0]`$ including explicit boundary evaluation at $`\tau^2 = 0`$.

#### 04.2.2 Mundlak Within-Between Decomposition & Prespecified Crossing-Hazard Basis $`g(t)`$

1. **Mundlak (1978) Orthogonal Decomposition (Within-Hospital Centering Before Winsorization):** For raw $`\log_2`$-normalized gene expression $`y_{ih,g}`$, first subtract the strictly outcome-blind hospital mean $`\bar{y}_{h,g} = \frac{1}{n_h} \sum_{i \in \mathcal{I}_h} y_{ih,g}`$ inside each hospital $`h`$, then apply Huber-Winsorization (re-centering within hospital $`h`$ so $`\sum_{i \in \mathcal{I}_h} \tilde{x}_{ih,g}^{\text{W}} = 0`$) and unit-SD scaling to form $`\tilde{x}_{ih,g}^{\text{W}}`$, alongside between-hospital mean $`x_{ih,g}^{\text{B}} = \bar{y}_{h,g}`$. Computing within-hospital centering *prior* to Winsorization and scaling ensures $`\tilde{x}_{ih,g}^{\text{W}}`$ is **algebraically invariant to arbitrary additive hospital technical offsets $`y_{ih,g} \mapsto y_{ih,g} + \Delta_{h,g}`$**.
2. **Prespecified $`d_m`$-Orthogonal Time Basis $`g(t)`$:** Let $`\hat{S}_{\text{KM}}(t_{(m)}-)`$ be the left-continuous cohort Kaplan-Meier survival estimate at unique event time $`t_{(m)}`$ ($`D = \sum_{m=1}^M d_m \ge 1`$). Center and standardize across observed events:

   ```math
   \bar{s}_{\text{KM}} = \frac{1}{D} \sum_{m=1}^M d_m \hat{S}_{\text{KM}}(t_{(m)}-), \qquad \sigma_{\text{KM}} = \sqrt{\frac{1}{D} \sum_{m=1}^M d_m \left(\hat{S}_{\text{KM}}(t_{(m)}-) - \bar{s}_{\text{KM}}\right)^2}, \qquad g_m := \frac{\hat{S}_{\text{KM}}(t_{(m)}-) - \bar{s}_{\text{KM}}}{\sigma_{\text{KM}}},
   ```

   satisfying $`\sum_{m=1}^M d_m g_m = 0`$ and $`\frac{1}{D} \sum_{m=1}^M d_m g_m^2 = 1`$ whenever $`\sigma_{\text{KM}} > 10^{-12}`$ (if $`M < 2`$ or $`\sigma_{\text{KM}} \le 10^{-12}`$, e.g. all deaths tied at one time, QuickMAFFS automatically downgrades to 1-df constant PH).
3. **Full Structural Hazard Model:**

   ```math
   \lambda_{ih,g}(t \mid x_g, Q_z, u_h) = \lambda_0(t) \exp\!\left( \left[\beta_{\text{W},0,g} + \beta_{\text{W},1,g} g(t)\right] \tilde{x}_{ih,g}^{\text{W}} + \beta_{\text{B},g} x_{ih,g}^{\text{B}} + q_{z,ih}^\top \gamma_g + u_h \right).
   ```

   Biological survival inference tests **strictly the within-hospital vector** $`\boldsymbol{\beta}_{\text{W},g} = (\beta_{\text{W},0,g}, \beta_{\text{W},1,g})^\top \in \mathbb{R}^2`$ ($`H_{0,g}^{\text{PH}} : \beta_{\text{W},0,g} = 0`$ for 1-df constant PH; $`H_{0,g}^{\text{2df}} : \boldsymbol{\beta}_{\text{W},g} = \mathbf{0}`$ for 2-df PH + crossing hazard), profiling out $`\boldsymbol{\eta}_{\text{nuis},g}`$ ($`\beta_{\text{B},g}, \gamma_g, u`$ when $`\hat{\tau}^2 > 0`$; $`\beta_{\text{B},g}, \gamma_g`$ with $`u \equiv \mathbf{0}`$ removed when $`\hat{\tau}^2 = 0`$). Within every hospital $`h`$, $`\sum_{i \in \mathcal{I}_h} \tilde{x}_{ih,g}^{\text{W}} M_i^{(k)} = \sum_{i \in \mathcal{I}_h} \tilde{x}_{ih,g}^{\text{W}} (M_i^{(k)} - \bar{M}_h^{(k)})`$ cancels any additive hospital-constant martingale offset $`\bar{M}_h^{(k)}`$ (note: time-dependent hospital-specific baseline hazard crossings or informative within-hospital censoring still require stratified sensitivity checks).

#### 04.2.3 Exact `O(N + H^2)` Per-Gene Cached Null Clinical Risk-Set Algebra

Precompute **once** from the converged gene-free null frailty model $`(\hat{\gamma}, \hat{u}, \hat{\tau}^2)`$ (with $`\Delta H_0(m) = d_m / S_0(m)`$ and $`m(i) = \max(\{0\} \cup \{m \ge 1 : t_{(m)} \le t_i\})`$, setting $`H_0^{(k)}(0) := 0, A_{0,g}^{(k)} := 0`$ for patients censored prior to $`t_{(1)}`$):
- Moment cumulative hazards $`H_0^{(k)}(m) = \sum_{1 \le m' \le m} g_{m'}^k \Delta H_0(m')`$ and patient exposures $`\Lambda_i^{(k)} = w_i H_0^{(k)}(m(i))`$ for $`k \in \{0, 1, 2\}`$;
- Dual martingale residual vectors $`M_i^{(0)} = \delta_i - \Lambda_i^{(0)}`$ and $`M_i^{(1)} = \delta_i g_{m(i)} - \Lambda_i^{(1)}`$ ($`i = 1, \dots, N`$, with $`\delta_i = 0`$ whenever $`m(i) = 0`$);
- Covariate risk-set projection operators $`D_{z,i}^{(k)} = \Lambda_i^{(k)} q_{z,i} - w_i \sum_{1 \le m \le m(i)} g_m^k \Delta H_0(m) \bar{Z}_m \in \mathbb{R}^{N \times r_z}`$ ($`k \in \{0, 1\}`$), hospital null martingale sums $`M_{\text{hosp},h}^{(0)} = \sum_{i \in \mathcal{I}_h} M_i^{(0)}`$, and pseudoinverse penalized gene-free nuisance Hessian $`K_{\text{base},0}^+`$ (of size $`(r_z + H) \times (r_z + H)`$ when $`\hat{\tau}^2 > 0`$, or $`r_z \times r_z`$ block $`\mathcal{I}_{zz}^+`$ when $`\hat{\tau}^2 = 0`$).

Then for every gene $`g`$ (processed in SIMD/BLAS batches of $`B = 1024`$ genes), **every step executes in strict $`O(N + H^2)`$ operations per gene** (zero $`O(M H)`$ matrix products!):

1. **Exact $`O(N)`$ Suffix/Prefix Risk-Set Sums & True $`O(N)`$ Hospital Cross-Information:**
   - Raw 2-df score vector via single BLAS `DGEMM`: $`U_{\text{W},g}^{(0)} = \begin{pmatrix} (\tilde{x}_g^{\text{W}})^\top M^{(0)} \\ (\tilde{x}_g^{\text{W}})^\top M^{(1)} \end{pmatrix} \in \mathbb{R}^2`$.
   - Single backward suffix sum ($`O(N)`$) on $`w_i \tilde{x}_{ig}^{\text{W}}`$ yields risk-set gene means $`\bar{x}_{m,g}^{\text{W}} = \frac{1}{S_0(m)} \sum_{i \in \mathcal{R}_m} w_i \tilde{x}_{ig}^{\text{W}}`$ ($`m = 1, \dots, M`$), and single forward prefix sum ($`O(M) \le O(N)`$) yields $`A_{m,g}^{(k)} = \sum_{1 \le m' \le m} g_{m'}^k \bar{x}_{m',g}^{\text{W}} \Delta H_0(m')`$ ($`k \in \{0, 1\}`$, $`A_{0,g}^{(k)} = 0`$).
   - Raw $`2 \times 2`$ within-hospital Hessian ($`k \in \{0, 1, 2\}`$):

     ```math
     \mathcal{I}_{\text{WW},g}^{(k)} = \sum_{i=1}^N \Lambda_i^{(k)} \left(\tilde{x}_{ig}^{\text{W}}\right)^2 - \sum_{m=1}^M \left(d_m g_m^k\right) \left(\bar{x}_{m,g}^{\text{W}}\right)^2, \qquad \mathcal{I}_{\text{WW},g} = \begin{pmatrix} \mathcal{I}_{\text{WW},g}^{(0)} & \mathcal{I}_{\text{WW},g}^{(1)} \\ \mathcal{I}_{\text{WW},g}^{(1)} & \mathcal{I}_{\text{WW},g}^{(2)} \end{pmatrix}.
     ```

   - **Exact $`O(N)`$ Fubini Identity for Hospital Cross-Information:** Exchanging summation over $`m`$ and $`i \in \mathcal{I}_h \cap \mathcal{R}_m`$ ($`\iff m \le m(i)`$) eliminates the $`M \times H`$ share product completely:

     ```math
     \sum_{m=1}^M \bar{x}_{m,g}^{\text{W}} d_m g_m^k \pi_{m,h} = \sum_{i \in \mathcal{I}_h} w_i A_{m(i),g}^{(k)} \implies \mathcal{I}_{W_k, u_h, g} = \sum_{i \in \mathcal{I}_h} \left(\Lambda_i^{(k)} \tilde{x}_{ig}^{\text{W}} - w_i A_{m(i),g}^{(k)}\right) \quad (h = 1, \dots, H),
     ```

     computed in one $`O(N)`$ scatter-add! From $`\mathcal{I}_{W_k, u_h, g}`$, form $`\mathcal{I}_{W_k, \beta_{\text{B}}, g} = \sum_{h=1}^H \bar{x}_{h,g} \mathcal{I}_{W_k, u_h, g}`$ in $`O(H)`$ and $`\mathcal{I}_{W_k, \gamma, g} = (\tilde{x}_g^{\text{W}})^\top D_z^{(k)}`$ in $`O(N r_z)`$.
2. **Profiled Score & Profiled $`2 \times 2`$ Information (Accounting for Nonzero Gene-Free Between-Hospital Score $`U_{\text{B},g}^{(0)}`$):**
   Because $`x_g^{\text{B}}`$ is gene-specific, its score at the gene-free null fit $`(\hat{\gamma}, \hat{u})`$ is $`U_{\text{B},g}^{(0)} = \sum_{h=1}^H \bar{x}_{h,g} M_{\text{hosp},h}^{(0)}`$ (generally nonzero!), while $`U_{\gamma}^{(0)} = \mathbf{0}`$ and $`U_u^{(0)} = \mathbf{0}`$. Augmenting $`K_{\text{base},0}^+`$ by the scalar border $`(\mathcal{I}_{\text{BB},g}, c_{\text{B},g})`$ via $`O(H^2)`$ rank-1 block inversion yields $`K_{\text{nuis},g}^+`$, giving **both** the profiled score adjustment and profiled $`2 \times 2`$ Fisher information:

   ```math
   U_{\text{W,prof},g} = U_{\text{W},g}^{(0)} - \mathcal{I}_{\text{W},\text{nuis},g} K_{\text{nuis},g}^+ U_{\text{nuis},g}^{(0)}, \qquad \mathcal{I}_{\text{prof},g} = \mathcal{I}_{\text{WW},g} - \mathcal{I}_{\text{W},\text{nuis},g} K_{\text{nuis},g}^+ \mathcal{I}_{\text{nuis},\text{W},g},
   ```

   where $`U_{\text{nuis},g}^{(0)} = (U_{\text{B},g}^{(0)}, \mathbf{0}^\top)^\top`$. Verify full rank ($`\lambda_{\min}(\mathcal{I}_{\text{prof},g}) > 10^{-10} \mathrm{tr}(\mathcal{I}_{\text{prof},g})`$) before computing $`\hat{\boldsymbol{\beta}}_{\text{W},g} = \mathcal{I}_{\text{prof},g}^{-1} U_{\text{W,prof},g}`$ (with joint restricted-null + full Breslow Newton polish triggered automatically whenever $`|U_{\text{B},g}^{(0)}| / \sqrt{\max(\mathcal{I}_{\text{BB},g}, 10^{-12})} > 1.5`$ or $`\|\hat{\boldsymbol{\beta}}_{\text{W},g}\|_2 > 0.35`$).
3. **Per-Hospital Profiled Lin-Wei Score Vectors & 2-df Approximate Hotelling-HTZ CR2 Test:**
   Patient $`i`$'s 2-vector Lin-Wei residual is $`u_{k,ig}^{(0)} = \tilde{x}_{ig}^{\text{W}} M_i^{(k)} - \delta_i g_{m(i)}^k \bar{x}_{m(i),g}^{\text{W}} + w_i A_{m(i),g}^{(k)}`$ (and nuisance Lin-Wei vector $`u_{\text{nuis},ig}^{(0)}`$). Aggregating by hospital $`h \in \{1, \dots, H\}`$ and partialling out the profiled nuisance influence yields hospital $`h`$'s profiled contrast influence vector $`\boldsymbol{\psi}_{h,g} = \mathcal{I}_{\text{prof},g}^{-1} (U_{h,\text{W},g}^{(0)} - \mathcal{I}_{\text{W},\text{nuis},g} K_{\text{nuis},g}^+ U_{h,\text{nuis},g}^{(0)}) \in \mathbb{R}^2`$, deleveraged via the working hospital block leverage $`(I - S_{h,g})^{+1/2}`$ to form $`V_{\text{CR2},g} \in \mathbb{S}_+^{2 \times 2}`$ and `matrix_eb_cr2`-moderated $`V_{\text{post},g} \succ 0`$ with Pustejovsky-Tipton degrees of freedom $`\eta_{\text{post},g}`$. Requiring $`\mathrm{rank}(V_{\text{post},g}) = 2`$ and $`\eta_{\text{post},g} > 1.0`$ (neutralizing to `testable = False` otherwise), evaluate the approximate HTZ $`F`$-statistic:

   ```math
   F_{\text{2df},g} = \frac{\eta_{\text{post},g} - 1}{2 \, \eta_{\text{post},g}} \, \hat{\boldsymbol{\beta}}_{\text{W},g}^\top V_{\text{post},g}^{-1} \hat{\boldsymbol{\beta}}_{\text{W},g} \stackrel{\text{approx}}{\sim} F\!\left(2, \, \eta_{\text{post},g} - 1\right),
   ```

   alongside the marginal 1-df PH test $`t_{\text{PH},g} = \hat{\beta}_{\text{W},0,g} / \sqrt{(V_{\text{post},g})_{00}}`$ (`DonorEvidence` exported for `exact_signflip_cr2` / `spa_signflip_cr2`) and 1-df crossing-hazard test $`t_{\text{cross},g} = \hat{\beta}_{\text{W},1,g} / \sqrt{(V_{\text{post},g})_{11}}`$.

### 04.3 Explicit Assumptions, Verification, & `v3` vs `v2` Gates
- **Failure Modes:** Hospitals with $`n_h = 1`$ have $`\tilde{x}_{ih,g}^{\text{W}} = 0`$, contributing zero direct within-hospital martingale score $`\tilde{x}_{ih,g}^{\text{W}} M_i^{(k)} = 0`$ (while remaining in shared risk-set baseline denominators $`S_0(m)`$ and risk-set centering $`-\delta_i \bar{x}_{m,g}^{\text{W}} + w_i A_{m(i),g}^{(k)}`$). Cohorts with $`< 10`$ total events (`min_events`) or $`< 2`$ multi-patient hospitals are neutralized (`testable = False`); crossing-hazard 2-df mode requires $`D \ge 20`$ events and $`\sigma_{\text{KM}} > 10^{-12}`$ (falling back to 1-df Mundlak PH otherwise).
- **Reference Parity (`audits/verify_receipt_04_survival.py`):** 50-line pure-NumPy uncached event-loop Breslow frailty + Mundlak 2-df reference script asserting `< 1e-12` parity against the `O(N + H^2)` cached risk-set engine on $`(U_{\text{W,prof},g}, \mathcal{I}_{\text{prof},g}, V_{\text{CR2},g}, F_{\text{2df},g})`$ and exact invariance of $`\tilde{x}_{ih,g}^{\text{W}}`$ under arbitrary additive hospital shifts $`y_{ih,g} \mapsto y_{ih,g} + \Delta_{h,g}`$.
- **Null & Empirical Delta Gates:** `0` false positives across 5x within-TSS outcome permutations AND hospital-differential Exponential/Weibull censoring stress nulls on LUAD and BRCA; substantial BRCA biological power recovery over `v2.0`'s `0` BH calls at `< 3 s` full-genome runtime (`> 60x` faster than `coxme`).

---

## 05. Spatial: Donor-Replicated 2D/3D Gradient & Niche-Boundary Test, Section-Nested Spectral Null, and Directional Benjamini-Heller Partial Conjunction

### 05.1 Plain-English Biological Problem & `v2.0` Forensic Evidence

Spatial transcriptomics cohorts typically profile $`1,500`$ to $`50,000`$ spots/cells per slide across a small number of human donors ($`P = 3`$ to $`10`$), often with multiple serial sections per donor (e.g. Maynard et al. 2021 DLPFC in `benchmarks/v2_specialist_results.json`: `4` sections across `P = 3` donors, `Br5292` contributing both `151507` and `151508`). Two opposing failures dominate existing spatial tools:
1. **Unreplicated Single-Slide SVG & Uniform-Permutation Autocorrelation Failure:** Single-slide tests (`SPARK-X`, `nnSVG`) ignore donor replication and compare spatial statistics against uniform spot permutations that destroy intrinsic tissue diffusion autocorrelation; `SPARK-X` calls `[162, 8, 121, 177]` within-White-Matter SVGs on **unpermuted pure White Matter** (where no cortical layer boundary exists), while `nnSVG` requires `781.9 s` across 4 sections for `1,845` filtered genes.
2. **Small-$`P`$ Random-Effects Mean-Test Power Collapse:** In `v2.0`, strict Donor-level Matrix-EB CR2 (`P = 3`, median $`\text{df}_{\text{post}} = 3.19`$) and Section-level Matrix-EB CR2 (`P = 4`, median $`\text{df}_{\text{post}} = 3.70`$) achieved `0` random-WM null FPs, but called **`0` genes at BH FDR `0.05`** across `7,660` genes (`MBP`, `MOBP`, `MOG`, `PLP1` with $`\log_2\text{FC} = 3.70`$ to $`3.89`$ stalled at $`q = 0.3220`$ due to the $`t_{3.19}`$ multiplicity ceiling). Testing whether a niche-boundary gradient replicates concordantly across **`r`-of-`P` independent donors** calibrated against an **autocorrelation-preserving within-section spatial null** unlocks true donor-replicated discoveries at $`P \ge 3`$ with strict Type I error control.

### 05.2 Exact Mathematical Specification

#### 05.2.1 Nested Hierarchy & Orientation-Invariant Signed-Distance Niche-Boundary Basis

Let spots $`i \in \{1, \dots, N\}`$ have physical coordinates $`\mathbf{s}_i \in \mathbb{R}^D`$ ($`D \in \{2, 3\}`$), nested strictly inside tissue section $`m(i) \in \{1, \dots, S\}`$ and biological donor $`d(m(i)) \in \{1, \dots, P\}`$ ($`\mathcal{S}_d = \{m : d(m) = d\}`$; serial sections of the same brain NEVER count as distinct donors).

1. **Signed-Distance Niche-Boundary Gradient (`mode="niche_gradient"`):** Given nonempty target niche $`\mathcal{N}_1 \cap \mathcal{I}_m \ne \emptyset`$ and reference microenvironment $`\mathcal{N}_0 \cap \mathcal{I}_m \ne \emptyset`$ within section $`m`$ (sections lacking either niche are skipped for that contrast), compute exact Euclidean signed distance across the interface:

   ```math
   \tilde{\delta}_i = \begin{cases} +\min_{j \in \mathcal{N}_0 \cap \mathcal{I}_m} \|\mathbf{s}_i - \mathbf{s}_j\|_2 & i \in \mathcal{N}_1 \cap \mathcal{I}_m, \\ -\min_{j \in \mathcal{N}_1 \cap \mathcal{I}_m} \|\mathbf{s}_i - \mathbf{s}_j\|_2 & i \in \mathcal{N}_0 \cap \mathcal{I}_m, \end{cases} \qquad t_{\text{lin},i} = \tanh\!\left(\frac{\tilde{\delta}_i}{L_0}\right),
   ```

   where $`L_0 > 0`$ is the characteristic interface decay scale (default $`3 \times`$ median spot pitch $`h_{\text{pitch},m}`$, or user-supplied $`\mu\text{m}`$). Unlike raw slide $`(x, y)`$ axes (whose orientation flips arbitrarily across tissue mounts), $`t_{\text{lin},i} \in (-1, +1)`$ is **strictly invariant under 2D/3D slide rotations and reflections**, giving the 1-df directional gradient slope $`\theta_{dg}`$ identical physical sign across all sections and donors (optionally augmented by $`t_{\text{lin}}`$-orthogonalized Cox-de Boor B-spline shape columns $`B_\perp(\tilde{\delta}_i) \in \mathbb{R}^{K_b - 1}`$).
2. **Registered 2D/3D Spatial Basis (`mode="svg_replicated"`):** For registered anatomical axes, construct tensor/additive Cox-de Boor B-spline basis $`B(\mathbf{s}_i) \in \mathbb{R}^q`$; for unregistered slides, per-donor omnibus gradient energy is tested via unsigned partial conjunction.
3. **Consistent Whitened Within-Donor Section Pooling:** Inside donor $`d`$, fit the null working model (Huberized NB GLM or log-normalized Huber WLS with unbiased size-factor offsets $`\ln s_i`$, working diagonal weights $`W_{m,g} = \mathrm{diag}(b_{ig})_{i \in \mathcal{I}_m}`$) absorbing section fixed effects $`\alpha_{m,g}`$ and spot covariates $`Z_i`$. In the whitened metric $`W_{m,g}^{1/2}`$, let $`Q_{0,m}`$ be the orthonormal null nuisance basis ($`Q_{0,m}^\top Q_{0,m} = I`$), $`\tilde{\mathbf{t}}_m = (I_{N_m} - Q_{0,m} Q_{0,m}^\top) W_{m,g}^{1/2} \mathbf{t}_{\text{lin},m}`$ (skipping section $`m`$ if $`\|\tilde{\mathbf{t}}_m\|_2 \le 10^{-8}`$), $`\mathbf{u}_{t,m} = \tilde{\mathbf{t}}_m / \|\tilde{\mathbf{t}}_m\|_2`$ the unit whitened contrast direction, and $`\tilde{\mathbf{r}}_{m,g}^{(0)} = (I_{N_m} - Q_{0,m} Q_{0,m}^\top) W_{m,g}^{-1/2} \mathbf{u}_{m,g}^{(0)}`$ the whitened nuisance-orthogonal null working residual. Section $`m`$'s physical gradient slope and donor $`d`$'s precision-pooled slope ($`\sum_{m \in \mathcal{S}_{d,+}} w_{m,g} = 1`$, e.g. $`w_{m,g} \propto \|\tilde{\mathbf{t}}_m\|_2^2`$) are:

   ```math
   \hat{\theta}_{m,g} = \frac{\tilde{\mathbf{t}}_m^\top \tilde{\mathbf{r}}_{m,g}^{(0)}}{\|\tilde{\mathbf{t}}_m\|_2^2} = \frac{\mathbf{u}_{t,m}^\top \tilde{\mathbf{r}}_{m,g}^{(0)}}{\|\tilde{\mathbf{t}}_m\|_2}, \qquad \hat{\theta}_{dg} = \sum_{m \in \mathcal{S}_{d,+}} w_{m,g} \hat{\theta}_{m,g} = \sum_{m \in \mathcal{S}_{d,+}} \frac{w_{m,g}}{\|\tilde{\mathbf{t}}_m\|_2} \left(\mathbf{u}_{t,m}^\top \tilde{\mathbf{r}}_{m,g}^{(0)}\right).
   ```

#### 05.2.2 Autocorrelation-Preserving Matérn / Moran Spectral Null (Preserving Nested Sections, Zero SciPy)

To test $`H_{0,dg}`$ ("gene $`g`$'s spatial field in donor $`d`$ has zero boundary slope given its intrinsic tissue spatial autocorrelation") without running $`10,000`$ slow spatial permutations per gene:

1. **Section- or 3D-Donor-Specific Matérn ($`\nu = 3/2`$) Eigenbasis (Computed Once via `np.linalg.eigh`):**
   For independent unaligned 2D sections $`m \in \mathcal{S}_{d,+}`$ (or as **one joint 3D donor block** $`m \equiv d`$ across all spots of donor $`d`$ when serial sections carry registered 3D $`(x, y, z)`$ coordinates, so cross-section spatial covariance is captured directly inside $`\tilde{K}_d`$!), with spot pitch $`h_{\text{pitch},m}`$, correlation length $`\ell_m = 4 \, h_{\text{pitch},m}`$, and nuisance projector $`P_{0,m} = Q_{0,m} Q_{0,m}^\top`$, form:

   ```math
   K_{m}(\mathbf{s}_i, \mathbf{s}_j) = \left(1 + \frac{\sqrt{3}\,\|\mathbf{s}_i - \mathbf{s}_j\|_2}{\ell_m}\right) \exp\!\left(-\frac{\sqrt{3}\,\|\mathbf{s}_i - \mathbf{s}_j\|_2}{\ell_m}\right), \qquad \tilde{K}_m = (I_{N_m} - P_{0,m}) K_m (I_{N_m} - P_{0,m}),
   ```

   and extract its top $`R_m = \min(128, N_m - \mathrm{rank}(Q_{0,m}) - 6)`$ positive eigenpairs $`\tilde{K}_m \approx U_m \Lambda_m U_m^\top`$ ($`\lambda_{m,1} \ge \dots \ge \lambda_{m,R_m} > 0`$, $`U_m^\top U_m = I_{R_m}`$, $`Q_{0,m}^\top U_m = 0`$; via Nyström landmark projection in $`O(N_m R_m^2)`$ when $`N_m > 1,500`$).
2. **Contrast-Orthogonal Frequency-Band Spectral Variance (Zero Signal Contamination Under $`H_1`$):**
   Partition $`\{1, \dots, R_m\}`$ into $`B_f`$ narrow contiguous frequency bands $`\mathcal{F}_{m,1}, \dots, \mathcal{F}_{m,B_f}`$ of width $`d_{m,b} = |\mathcal{F}_{m,b}| \ge 8`$ (within which eigenvalues $`\lambda_{m,k}`$ are locally quasi-isotropic), plus the high-frequency nugget orthogonal complement $`\mathcal{F}_{m,\perp}`$ of dimension $`d_{m,\perp} = N_m - \mathrm{rank}(Q_{0,m}) - R_m \ge 6`$. Project $`\mathbf{u}_{t,m}`$ and $`\tilde{\mathbf{r}}_{m,g}^{(0)}`$ onto $`U_m`$ in one BLAS `DGEMM`, and form the exact high-frequency residual $`\tilde{\mathbf{r}}_{m,\perp,g}^{(0)} = \tilde{\mathbf{r}}_{m,g}^{(0)} - U_m (U_m^\top \tilde{\mathbf{r}}_{m,g}^{(0)})`$ and $`\mathbf{a}_{m,\perp} = \mathbf{u}_{t,m} - U_m (U_m^\top \mathbf{u}_{t,m})`$:

   ```math
   \mathbf{a}_{m,b} = U_{m,\mathcal{F}_{m,b}}^\top \mathbf{u}_{t,m} \in \mathbb{R}^{d_{m,b}}, \qquad \mathbf{c}_{m,b,g} = U_{m,\mathcal{F}_{m,b}}^\top \tilde{\mathbf{r}}_{m,g}^{(0)} \in \mathbb{R}^{d_{m,b}}, \qquad a_{m,\perp} = \|\mathbf{a}_{m,\perp}\|_2.
   ```

   Within each band $`b`$, subtract the 1D contrast projection $`(\mathbf{e}_{m,b}^\top \mathbf{c}_{m,b,g})^2`$ where $`\mathbf{e}_{m,b} = \mathbf{a}_{m,b} / \|\mathbf{a}_{m,b}\|_2`$ when $`\|\mathbf{a}_{m,b}\|_2 > 0`$ (and set $`(\mathbf{e}_{m,b}^\top \mathbf{c}_{m,b,g}) := 0`$, denominator $`d_{m,b}`$ when $`\|\mathbf{a}_{m,b}\|_2 = 0`$; similarly for $`\mathbf{a}_{m,\perp}`$):

   ```math
   \hat{s}_{m,b,g}^2 = \frac{\|\mathbf{c}_{m,b,g}\|_2^2 - (\mathbf{e}_{m,b}^\top \mathbf{c}_{m,b,g})^2}{d_{m,b} - \mathbb{I}(\|\mathbf{a}_{m,b}\|_2 > 0)}, \qquad \hat{s}_{m,\perp,g}^2 = \frac{\|\tilde{\mathbf{r}}_{m,\perp,g}^{(0)}\|_2^2 - (\mathbf{e}_{m,\perp}^\top \tilde{\mathbf{r}}_{m,\perp,g}^{(0)})^2}{d_{m,\perp} - \mathbb{I}(a_{m,\perp} > 0)}.
   ```

3. **Welch-Satterthwaite Pooled Donor Variance & Band-Isotropic Student-$`t`$ Calibration:**
   Within a single locally isotropic band $`b`$, uniform orthogonal phase rotation on $`S^{d_{m,b}-1}`$ yields an exact Student-$`t(d_{m,b}-1)`$ pivot; pooling across bands $`b = 1, \dots, B_f, \perp`$ and across unaligned independent sections $`m \in \mathcal{S}_{d,+}`$ yields the Welch-Satterthwaite variance, effective spatial degrees of freedom, and approximate Student-$`t(\nu_{\text{sp},dg})`$ directional $`p`$-values (neutralizing to $`p_{dg}^\pm = 1.0`$ if $`V_{\text{sp},dg} \le 0`$):

   ```math
   V_{\text{sp},dg} = \sum_{m \in \mathcal{S}_{d,+}} \frac{w_{m,g}^2}{\|\tilde{\mathbf{t}}_m\|_2^2} \left( \sum_{b=1}^{B_f} \|\mathbf{a}_{m,b}\|_2^2 \, \hat{s}_{m,b,g}^2 + a_{m,\perp}^2 \, \hat{s}_{m,\perp,g}^2 \right),
   ```

   ```math
   \nu_{\text{sp},dg} = \frac{V_{\text{sp},dg}^2}{\sum_{m \in \mathcal{S}_{d,+}} \dfrac{w_{m,g}^4}{\|\tilde{\mathbf{t}}_m\|_2^4} \left( \sum_{b=1}^{B_f} \dfrac{\|\mathbf{a}_{m,b}\|_2^4 \, \hat{s}_{m,b,g}^4}{d_{m,b} - 1} + \dfrac{a_{m,\perp}^4 \, \hat{s}_{m,\perp,g}^4}{d_{m,\perp} - 1} \right)}, \qquad t_{dg} = \frac{\hat{\theta}_{dg}}{\sqrt{V_{\text{sp},dg}}},
   ```

   ```math
   p_{dg}^+ = T_{\nu_{\text{sp},dg}}\!\left(-t_{dg}\right), \qquad p_{dg}^- = T_{\nu_{\text{sp},dg}}\!\left(+t_{dg}\right), \qquad p_{dg}^{\text{two}} = 2 \min\!\left(p_{dg}^+, p_{dg}^-\right).
   ```

   *(Note: matching $`1 / \|\tilde{\mathbf{t}}_m\|_2`$ in $`\hat{\theta}_{dg}`$ with $`1 / \|\tilde{\mathbf{t}}_m\|_2^2`$ in $`V_{\text{sp},dg}`$ preserves exact dimensional invariance.)*

#### 05.2.3 Benjamini-Heller Partial Conjunction (`r`-of-`P` Donors) & Directional Concordance

Let $`P \ge 2`$ be the number of biological donors and $`r \in \{2, \dots, P\}`$ the required donor replication threshold (default $`r = \max(2, \lceil \frac{2}{3} P \rceil)`$, e.g. $`r = 3`$ or $`2`$ for $`P = 3`$; $`r = 4`$ for $`P = 6`$).

1. **Theorem 05.1 (Unsigned Partial Conjunction Under Arbitrary Cross-Donor Dependence, Benjamini & Heller 2008):**
   Assuming valid super-uniform donor null $`p`$-values ($`\mathbb{P}_{H_{0,dg}}(p_{dg} \le u) \le u`$), to test $`H_{0,g}^{r/P}`$ ("at most $`r - 1`$ donors are truly non-null", so the true null donor set $`\mathcal{N}_{0,g}`$ satisfies $`m_0 = |\mathcal{N}_{0,g}| \ge P - r + 1`$), sort donor $`p`$-values $`p_{(1),g} \le \dots \le p_{(P),g}`$ and define:

   ```math
   p_{r/P,g} = \min\!\left(1.0, \; (P - r + 1) \, p_{(r),g}\right).
   ```

   *Proof of Exact Validity Under Arbitrary Dependence:* If $`p_{(r),g} \le u := \frac{\alpha}{P - r + 1}`$, then at least $`r`$ total donors have $`p_{dg} \le u`$. Since at most $`P - m_0`$ donors are non-null, at least $`r - (P - m_0) = m_0 - (P - r) \ge 1`$ **null** donors must satisfy $`p_{dg} \le u`$. By Markov's inequality on $`S_0 = \sum_{d \in \mathcal{N}_{0,g}} \mathbb{I}(p_{dg} \le u)`$ (requiring ZERO independence assumptions across donors):

   ```math
   \mathbb{P}_{H_{0,g}^{r/P}}\!\left(p_{r/P,g} \le \alpha\right) \le \mathbb{P}\!\left(S_0 \ge m_0 - (P - r)\right) \le \frac{\mathbb{E}[S_0]}{m_0 - (P - r)} \le \frac{m_0}{m_0 - (P - r)} \cdot \frac{\alpha}{P - r + 1} \le \alpha,
   ```

   because $`m_0 \mapsto \frac{m_0}{m_0 - (P - r)} = 1 + \frac{P - r}{m_0 - (P - r)}`$ is non-increasing for $`m_0 \ge P - r + 1`$ (strictly decreasing for $`r < P`$, identically $`1`$ for $`r = P`$) and attains its maximum $`P - r + 1`$ at $`m_0 = P - r + 1`$. *(When biological donors are independent, the sharper Simes partial conjunction $`p_{r/P,g}^{\text{Simes}} = \min(1, \min_{r \le j \le P} \frac{P - r + 1}{j - r + 1} p_{(j),g})`$ is also valid and $`\le p_{r/P,g}`$, coinciding at $`r = P`$ where $`p_{P/P,g} = \max_{1 \le d \le P} p_{dg}`$.)*
2. **Theorem 05.2 (Two-Sided Directional Partial Conjunction & Bidirectional Tie Guard):**
   Under composite one-sided donor super-uniformity ($`\mathbb{P}_{\theta_{dg} \le 0}(p_{dg}^+ \le u) \le u`$ and $`\mathbb{P}_{\theta_{dg} \ge 0}(p_{dg}^- \le u) \le u`$, satisfied under symmetric/monotone location-family spatial residuals), to test $`H_{0,g}^{r/P, \text{dir}}`$ ("fewer than $`r`$ donors have $`\theta_{dg} > 0`$ AND fewer than $`r`$ donors have $`\theta_{dg} < 0`$"), sort $`p_{(1),g}^+ \le \dots \le p_{(P),g}^+`$ and $`p_{(1),g}^- \le \dots \le p_{(P),g}^-`$ separately:

   ```math
   p_{r/P,g}^+ = \min\!\left(1.0, \; (P - r + 1) \, p_{(r),g}^+\right), \qquad p_{r/P,g}^- = \min\!\left(1.0, \; (P - r + 1) \, p_{(r),g}^-\right),
   ```

   ```math
   p_{r/P,g}^{\text{dir}} = \min\!\left(1.0, \; 2 \min\!\left(p_{r/P,g}^+, \, p_{r/P,g}^-\right)\right), \qquad \widehat{\mathrm{dir}}_{r/P,g} = \begin{cases} 0 & \text{if } p_{r/P,g}^+ = p_{r/P,g}^- \text{ or } \max(p_{r/P,g}^+, p_{r/P,g}^-) \le \alpha / 2, \\ +1 & \text{if } p_{r/P,g}^+ < p_{r/P,g}^- \text{ and } p_{r/P,g}^- > \alpha / 2, \\ -1 & \text{if } p_{r/P,g}^- < p_{r/P,g}^+ \text{ and } p_{r/P,g}^+ > \alpha / 2. \end{cases}
   ```

   - *Type I Error & Sign Concordance Guarantee:* By union bound over $`H_{0,g}^{r/P,+} \cap H_{0,g}^{r/P,-}`$, $`\mathbb{P}(p_{r/P,g}^{\text{dir}} \le \alpha) \le \alpha`$ under arbitrary cross-donor dependence. Whenever $`r > P / 2`$ (strict majority, e.g. `2-of-3`, `3-of-3`, `4-of-6`), $`p_{(r),g}^+ < 1/2`$ and $`p_{(r),g}^- < 1/2`$ are mutually exclusive so $`\widehat{\mathrm{dir}}_{r/P,g} \in \{-1, +1\}`$ is always unique whenever $`p_{r/P,g}^{\text{dir}} < 1`$; when $`2r \le P`$ and both opposing directions pass $`\alpha / 2`$, $`\widehat{\mathrm{dir}}_{r/P,g} = 0`$ explicitly flags `"bidirectional_heterogeneous"` replication rather than picking an arbitrary sign.

### 05.3 Explicit Assumptions, Verification, & `v3` vs `v2` Gates
- **Failure Modes:** Requires `donor_ids` distinct from `section_ids` whenever serial sections exist (passing `section_ids` as `donor_ids` violates biological donor replication and is flagged if donor metadata exists); requires $`N_m - \mathrm{rank}(Q_{0,m}) \ge 24`$ spots per active section to form contrast-orthogonal spectral bands (else falls back to section-level `matrix_eb_cr2`). Across $`G`$ genes, reports both BH `q_pc_bh` and Benjamini-Yekutieli `q_pc_by` (guarding against order-statistic cross-gene non-PRDS dependence at $`r \ge 2`$; Bogomolov 2023).
- **Reference Parity (`audits/verify_receipt_05_spatial.py`):** 50-line pure-NumPy Euclidean signed distance + Matérn spectral band variance + directional Benjamini-Heller partial conjunction script asserting `< 1e-12` parity.
- **Null & Empirical Delta Gates:** `0` false positives under generated Matérn-autocorrelated null fields AND randomized within-White-Matter niche-interface splits on DLPFC (`1,297` WM spots, `7,221` genes; `0` calls on unpermuted WM random boundary splits, vs `[162, 8, 121, 177]` unpermuted within-WM SVG calls by `SPARK-X`); `5/5` canonical myelin niche-gradient markers (`MBP`, `MOBP`, `MOG`, `PLP1`, `GFAP`) recovered at `3-of-3` biological donor partial conjunction BH FDR `<= 0.05` (vs `0` BH calls for `v2.0` Donor Matrix-EB CR2) in `< 10 s`.

---

## 06. Cross-Modal `DML-CR2`: Donor-Cross-Fitted Neyman-Orthogonal Multi-Omic Module & Signed RNA-Protein Discordance Inference

### 06.1 Plain-English Biological Problem & `v2.0` Forensic Evidence

Multi-omic cohorts measuring paired RNA-seq, splicing, and proteomics across $`P`$ human donors aim to distinguish **concordant transcriptional-translational activation** from **post-transcriptional discordance** (translational buffering, ubiquitin-proteasome degradation, or NMD-coupled splice isoform turnover) while adjusting for clinical and cell-composition confounders $`W_d \in \mathbb{R}^{p_w}`$:
1. **In-Sample Module Learning Double-Dipping:** In `benchmarks/v2_additional_specialist_results.json` (`showcase_b_fm_cr2_and_count_thin`), learning modules/clusters on the same unstimulated Kang 2018 control cells tested downstream leaks `2,321` cell-Welch false positives and `66` donor-CR2 false positives (`0` FPs under out-of-sample split `count_thin_split_cr2`).
2. **Regularization Bias in Confounder Adjustment:** Adjusting for high-dimensional technical/clinical/deconvolution confounders $`W_d`$ via Ridge/spline learners inside separate single-modality regressions biases naive treatment slopes by $`O(P^{-\varphi})`$ unless propensity $`e_0(W_d) = \mathbb{E}[D_d \mid W_d]`$ and outcome $`g_0^{(m)}(W_d) = \mathbb{E}[Y_d^{(m)} \mid W_d]`$ are jointly partialled via a **donor-cross-fitted Neyman-orthogonal score**.
3. **Per-Feature Cross-Modal Donor Covariance:** Summary-statistic fusion (`v2.0` `combine_modalities` / `mechanistic_decomposition`) relies on a single genome-wide scalar correlation $`\hat{\rho}`$, losing module- and gene-specific paired donor covariance $`\widehat{\Sigma}_{\text{CR2},k} \in \mathbb{S}_+^{M \times M}`$.

### 06.2 Exact Mathematical Specification

#### 06.2.1 Externally Frozen Multi-Omic Module Aggregation (Zero Leakage Contract)

Let $`\mathcal{M}_{\text{ext}} = \{(\mathbf{v}_k^{(m)})_{m=1}^M\}_{k=1}^K`$ be $`K`$ multi-omic feature modules ($`M \ge 2`$, e.g. $`m=1`$: RNA $`\log_2`$ normalized expression, $`m=2`$: Splicing logit-PSI, $`m=3`$: Protein $`\log_2`$ Precursor Huber-LMM abundance; singleton modules $`\mathcal{G}_{g,m} = \{g\}`$ recover exact gene-by-gene paired RNA-protein inference).
- **Hard Provenance Gate:** Every module weight vector $`\mathbf{v}_k^{(m)}`$ MUST carry external/frozen provenance (`source in {"curated", "external_cohort", "foundation_frozen"}`). Passing weights fitted on the evaluation cohort's unsplit matrix raises `ValueError`.
- **Donor-Level Module Score (Zero-Mass & NaN-Safe Indexing):** Reject any module weight vector with zero $`L_1`$ mass ($`\Omega_{k,m}^{\text{tot}} := \sum_{g \in \mathcal{G}_{k,m}} |\omega_{g,k}^{(m)}| \le 0`$ raises `ValueError`). Aggregate multi-sample/multi-cell observations $`i \in \mathcal{I}_{d,m}`$ within donor $`d \in \{1, \dots, P\}`$ and modality $`m`$ to donor abundance $`\tilde{Y}_{d,g}^{(m)}`$ on observed features $`\mathcal{G}_{d,k,m}^{\text{obs}} = \{g \in \mathcal{G}_{k,m} : R_{d,g}^{(m)} = 1\}`$. Whenever observed weight coverage $`(\sum_{g \in \mathcal{G}_{d,k,m}^{\text{obs}}} |\omega_{g,k}^{(m)}|) / \Omega_{k,m}^{\text{tot}} \ge 0.50`$, set $`R_{d,k}^{(m)} = 1`$ and compute (indexing strictly over $`\mathcal{G}_{d,k,m}^{\text{obs}}`$ so unobserved `NaN` entries are never multiplied by `0.0`):

  ```math
  Y_{d,k}^{(m)} = \frac{\sum_{g \in \mathcal{G}_{d,k,m}^{\text{obs}}} \omega_{g,k}^{(m)} \tilde{Y}_{d,g}^{(m)}}{\sum_{g \in \mathcal{G}_{d,k,m}^{\text{obs}}} \left|\omega_{g,k}^{(m)}\right|} \quad (R_{d,k}^{(m)} = 1), \qquad Y_{d,k}^{(m)} = \text{NaN} \quad (R_{d,k}^{(m)} = 0).
  ```

#### 06.2.2 Atomic Donor Cross-Fitting & Robinson Neyman-Orthogonal `DML-CR2` Score

For donor exposure/treatment $`D_d \in \mathbb{R}`$ and baseline donor confounders $`W_d \in \mathbb{R}^{p_w}`$ under the partially linear multi-omic system (Chernozhukov et al. 2018, Section 4.1):

```math
Y_{d,k}^{(m)} = \theta_{0,k}^{(m)} D_d + g_{0,k}^{(m)}(W_d) + \zeta_{d,k}^{(m)}, \qquad D_d = e_0(W_d) + \nu_d, \qquad \mathbb{E}\!\left[\zeta_{d,k}^{(m)} \mid D_d, W_d\right] = 0, \quad \mathbb{E}[\nu_d \mid W_d] = 0,
```

let $`\ell_{0,k}^{(m)}(W_d) := \mathbb{E}[Y_{d,k}^{(m)} \mid W_d] = g_{0,k}^{(m)}(W_d) + \theta_{0,k}^{(m)} e_0(W_d)`$ denote the **reduced-form conditional outcome expectation** targeted by direct regression of $`Y^{(m)}`$ on $`W`$ (distinct from structural $`g_{0,k}^{(m)}`$):

1. **Atomic Donor $`L`$-Fold Partition:** Partition the $`P`$ biological donors into $`L = \min(5, \lfloor P / 2 \rfloor)`$ balanced folds $`\mathcal{F}_1 \sqcup \dots \sqcup \mathcal{F}_L = \{1, \dots, P\}`$ when $`P \ge 10`$, and use explicit leave-one-donor-out $`L = P`$ folds when $`6 \le P \le 9`$ (refitting basis standardization, GCV $`\hat{\lambda}`$, and optional Huber weights strictly inside each $`(P - 1)`$-donor training fold so zero held-out donor information leaks through GCV or scaling). **All modalities $`m = 1, \dots, M`$ of donor $`d`$ are assigned to the identical fold $`\ell(d)`$**.
2. **Zero-SciPy Out-of-Fold Nuisance Learners:** On observed training donors $`\mathcal{T}_{-\ell,k,m} = \{d \in \{1, \dots, P\} \setminus \mathcal{F}_\ell : R_{d,k}^{(m)} = 1\}`$ (requiring $`|\mathcal{T}_{-\ell,k,m}| \ge 4`$ and positive training exposure variance $`\sum_{d \in \mathcal{T}_{-\ell,k,m}} (D_d - \bar{D}_{-\ell,k,m})^2 > 10^{-12}`$ in every fold $`\ell`$, else marking module $`k`$ `testable = False`), standardize confounder basis $`\Phi(W)`$ strictly on $`\mathcal{T}_{-\ell,k,m}`$ and fit closed-form GCV-selected Ridge regressions for $`\ell_{0,k}^{(m)}`$ and $`e_0`$:

   ```math
   \hat{\ell}_k^{(-\ell, m)}(W_d) = \phi_{-\ell}(W_d)^\top \left(\Phi_{-\ell,m}^\top \Phi_{-\ell,m} + \hat{\lambda}_{\ell,m} I\right)^{-1} \Phi_{-\ell,m}^\top Y_{\mathcal{T}_{-\ell,k,m}}^{(m)}, \quad \hat{e}_k^{(-\ell, m)}(W_d) = \phi_{-\ell}(W_d)^\top \left(\Phi_{-\ell,m}^\top \Phi_{-\ell,m} + \hat{\lambda}_{e,m} I\right)^{-1} \Phi_{-\ell,m}^\top D_{\mathcal{T}_{-\ell,k,m}}.
   ```

   On the observed donor set $`\mathcal{O}_{k,m} = \{d \in \{1, \dots, P\} : R_{d,k}^{(m)} = 1\}`$ of size $`n_{k,m} = |\mathcal{O}_{k,m}|`$, form out-of-fold residuals $`\check{Y}_{d,k}^{(m)} = Y_{d,k}^{(m)} - \hat{\ell}_k^{(-\ell(d), m)}(W_d)`$ and $`\check{D}_{d,k}^{(m)} = D_d - \hat{e}_k^{(-\ell(d), m)}(W_d)`$, and mean-center both over $`\mathcal{O}_{k,m}`$ ($`\tilde{Y}_{d,k}^{(m)} = \check{Y}_{d,k}^{(m)} - \bar{\check{Y}}_{\mathcal{O}_{k,m}}^{(m)}`$, $`\tilde{D}_{d,k}^{(m)} = \check{D}_{d,k}^{(m)} - \bar{\check{D}}_{\mathcal{O}_{k,m}}^{(m)}`$).
3. **Robinson Partialling-Out Score, Gateaux Orthogonality, & Product-Rate Assumption:**
   For $`d \in \mathcal{O}_{k,m}`$, define $`\psi_{d,k}^{(m)}(\theta_k^{(m)}; \hat{\eta}^{(-\ell(d))}) = \tilde{D}_{d,k}^{(m)} (\tilde{Y}_{d,k}^{(m)} - \theta_k^{(m)} \tilde{D}_{d,k}^{(m)})`$ (and $`\psi_{d,k}^{(m)} := 0`$ for $`d \notin \mathcal{O}_{k,m}`$, without multiplying `0 * NaN`).
   *Proof of Neyman Orthogonality:* At the true reduced-form nuisance pair $`\eta_0 = (\ell_{0,k}^{(m)}, e_0)`$, $`Y^{(m)} - \ell_{0,k}^{(m)}(W) - \theta_{0,k}^{(m)}(D - e_0(W)) = \zeta^{(m)}`$ and $`D - e_0(W) = \nu`$. For any direction $`\delta = (\delta_\ell, \delta_e) \in L_2(W)^2`$:

   ```math
   \partial_\eta \mathbb{E}\!\left[\psi_{d,k}^{(m)}\!\left(\theta_{0,k}^{(m)}; \eta_0\right)\right][\delta] = \mathbb{E}\!\left[R^{(m)} \left(-\delta_e(W) \zeta^{(m)} - \nu \, \delta_\ell(W) + \theta_{0,k}^{(m)} \nu \, \delta_e(W)\right)\right] = 0
   ```

   under MAR observation $`R_{d,k}^{(m)} \perp (\zeta_{d,k}^{(m)}, \nu_d) \mid W_d`$. Assuming the **DML nuisance product-rate condition** $`\|\hat{e} - e_0\|_{L_2} (\|\hat{\ell}_k^{(m)} - \ell_{0,k}^{(m)}\|_{L_2} + |\theta_{0,k}^{(m)}| \|\hat{e} - e_0\|_{L_2}) = o_p(P^{-1/2})`$, first-stage regularization bias is asymptotically negligible at $`\sqrt{P}`$ scale.
4. **DML Estimator, Second-Stage Intercept+Slope Leverage, & Joint $`M \times M`$ Donor CR2 Covariance:**
   Requiring $`J_k^{(m)} = \sum_{d \in \mathcal{O}_{k,m}} (\tilde{D}_{d,k}^{(m)})^2 > 10^{-12}`$ (else `testable = False`):

   ```math
   \hat{\theta}_k^{(m)} = \frac{1}{J_k^{(m)}} \sum_{d \in \mathcal{O}_{k,m}} \tilde{D}_{d,k}^{(m)} \tilde{Y}_{d,k}^{(m)}, \qquad h_{d,k}^{(m)} = \frac{1}{n_{k,m}} + \frac{\left(\tilde{D}_{d,k}^{(m)}\right)^2}{J_k^{(m)}} \quad \left(d \in \mathcal{O}_{k,m}\right),
   ```

   where $`1 / n_{k,m} + (\tilde{D}_{d,k}^{(m)})^2 / J_k^{(m)}`$ is the exact second-stage 2-parameter (intercept + centered $`\tilde{D}`$) hat-matrix diagonal on $`\mathcal{O}_{k,m}`$. Define donor $`d`$'s second-stage HC2/CR2-adjusted $`M`$-vector influence score $`\boldsymbol{\phi}_{d,k}^{\text{CR2}} \in \mathbb{R}^M`$ ($`\phi_{d,k}^{\text{CR2},(m)} = 0`$ for $`d \notin \mathcal{O}_{k,m}`$) and joint $`M \times M`$ PSD sandwich covariance:

   ```math
   \phi_{d,k}^{\text{CR2}, (m)} = \frac{\tilde{D}_{d,k}^{(m)} \left(\tilde{Y}_{d,k}^{(m)} - \hat{\theta}_k^{(m)} \tilde{D}_{d,k}^{(m)}\right)}{J_k^{(m)} \sqrt{\max\!\left(1 - h_{d,k}^{(m)}, \, 10^{-6}\right)}} \quad (d \in \mathcal{O}_{k,m}), \qquad \widehat{\Sigma}_{\text{CR2},k} = \sum_{d=1}^P \boldsymbol{\phi}_{d,k}^{\text{CR2}} \left(\boldsymbol{\phi}_{d,k}^{\text{CR2}}\right)^\top \in \mathbb{S}_+^{M \times M}
   ```

   (moderated across $`k = 1, \dots, K`$ via `matrix_eb_cr2` when $`P < 30`$ and $`K \ge 10`$, yielding $`\widehat{\Sigma}_{\text{post},k}`$; otherwise $`\widehat{\Sigma}_{\text{post},k} = \widehat{\Sigma}_{\text{CR2},k}`$).

#### 06.2.3 Signed Concordant vs RNA-Protein Discordance Contrasts & Tail Calibration

For any cross-modal contrast vector $`\mathbf{c} \in \mathbb{R}^M`$, define $`\hat{\Delta}_k^{(\mathbf{c})} = \mathbf{c}^\top \hat{\boldsymbol{\theta}}_k`$, consistent contrast variance $`V_k^{(\mathbf{c})} = \mathbf{c}^\top \widehat{\Sigma}_{\text{post},k} \mathbf{c} + \gamma_{\text{scale},(\mathbf{c})}^2`$, and exported `DonorEvidence` orthogonalized scores $`s_{d,k}^{(\mathbf{c})} = \sum_{m : d \in \mathcal{O}_{k,m}} c_m \frac{\tilde{D}_{d,k}^{(m)} \tilde{Y}_{d,k}^{(m)}}{J_k^{(m)}}`$ ($`\sum_{d=1}^P s_{d,k}^{(\mathbf{c})} = \hat{\Delta}_k^{(\mathbf{c})}`$):

1. **Average Co-Regulation Contrast & Directional Intersection-Union Concordance:**
   - *Weighted-Average Contrast ($`\mathbf{c}_{\text{conc}} = (\frac{1}{M}, \dots, \frac{1}{M})^\top`$ or fixed prior weights $`\mathbf{w}`$):* Tests $`H_0 : \mathbf{c}_{\text{conc}}^\top \boldsymbol{\theta}_{0,k} = 0`$ via $`t_{\text{conc},k} = \hat{\Delta}_{\text{conc},k} / \sqrt{V_k^{(\mathbf{c}_{\text{conc}})}}`$ calibrated against Student-$`t(\text{df}_{\text{BM},k}^{(\mathbf{c}_{\text{conc}})})`$ (primary asymptotic DML inference; conditional wild Rademacher sign-flip `exact_signflip_cr2` / `spa_signflip_cr2` on $`s_{d,k}^{(\mathbf{c})}`$ is also exported as an asymptotic wild-score companion, noting that cross-fitted residuals share training folds so exact finite-sample sign invariance holds only when $`W_d`$ is empty/paired within-donor).
   - *Strict Same-Sign Directional Concordance (Intersection-Union Test):* Because a large single-modality effect can make $`\mathbf{c}_{\text{conc}}^\top \hat{\boldsymbol{\theta}}_k \ne 0`$ without all modalities sharing sign, strict multi-omic directional activation (`is_directionally_concordant`) additionally requires $`p_{\text{IUT},k} = \min(1, 2 \min(\max_m p_{k,m}^+, \max_m p_{k,m}^-)) \le \alpha`$.
2. **Signed RNA-Protein Post-Transcriptional Discordance ($`M = 2`$, $`\mathbf{c}_{\text{disc}} = (-1, +1)^\top`$ on `(RNA, Protein)`):**

   ```math
   \hat{\Delta}_{\text{disc},k} = \hat{\theta}_k^{\text{Prot}} - \hat{\theta}_k^{\text{RNA}}, \qquad V_{\text{disc},k} = \mathbf{c}_{\text{disc}}^\top \widehat{\Sigma}_{\text{post},k} \mathbf{c}_{\text{disc}} + \gamma_{\text{diff}}^2
   ```

   *(reducing to $`\sum_{d=1}^P (\phi_{d,k}^{\text{CR2},\text{Prot}} - \phi_{d,k}^{\text{CR2},\text{RNA}})^2 + \gamma_{\text{diff}}^2`$ when unmoderated, and using $`\widehat{\Sigma}_{\text{post},k}`$ consistently when `matrix_eb_cr2` is active)*. Equal additive donor biological noise shared on complete paired support ($`\mathcal{O}_{k,\text{RNA}} = \mathcal{O}_{k,\text{Prot}}`$) cancels donor-by-donor inside $`\mathbf{c}_{\text{disc}}^\top \widehat{\Sigma}_{\text{CR2},k} \mathbf{c}_{\text{disc}}`$. Modules are classified by **strict mutually exclusive precedence**:
   - If $`q_{\text{disc},k} \le \alpha`$ and $`\hat{\theta}_k^{\text{RNA}} \hat{\theta}_k^{\text{Prot}} < 0`$: `opposite_regulation`;
   - Else if $`q_{\text{disc},k} \le \alpha`$, $`\hat{\theta}_k^{\text{RNA}} \hat{\theta}_k^{\text{Prot}} \ge 0`$, and $`|\hat{\theta}_k^{\text{Prot}}| < |\hat{\theta}_k^{\text{RNA}}|`$: `translational_buffered`;
   - Else if $`q_{\text{disc},k} \le \alpha`$, $`\hat{\theta}_k^{\text{RNA}} \hat{\theta}_k^{\text{Prot}} \ge 0`$, and $`|\hat{\theta}_k^{\text{Prot}}| \ge |\hat{\theta}_k^{\text{RNA}}|`$: `post_transcriptionally_amplified`;
   - Else ($`q_{\text{disc},k} > \alpha`$): `concordant` if ($`q_{\text{conc},k} \le \alpha`$ and $`\hat{\theta}_k^{\text{RNA}} \hat{\theta}_k^{\text{Prot}} > 0`$ and $`\max(q_k^{\text{RNA}}, q_k^{\text{Prot}}) \le 2\alpha`$), else `rna_only` ($`q_k^{\text{RNA}} \le \alpha < q_k^{\text{Prot}}`$), `protein_only` ($`q_k^{\text{Prot}} \le \alpha < q_k^{\text{RNA}}`$), or `unchanged`.

### 06.3 Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **Positivity / Confounder Overlap & Per-Fold Exposure Variation:** Requires $`\sigma_\nu^2(W_d) > 0`$ and per-fold $`|\mathcal{T}_{-\ell,k,m}| \ge 4`$ with positive training exposure variance. If treatment $`D_d`$ is collinear with confounders $`W_d`$ ($`J_k^{(m)} / \sum_{d \in \mathcal{O}_{k,m}} (D_d - \bar{D})^2 < 0.05`$ or $`\max_{d \in \mathcal{O}_{k,m}} h_{d,k}^{(m)} \ge 0.80`$), `DML-CR2` marks the module `testable = False` and emits an overlap-violation diagnostic.
2. **Unmeasured Differential Confounding:** Conditional ignorability $`\mathbb{E}[\zeta_{d,k}^{(m)} \mid D_d, W_d] = 0`$ is untestable from observational data alone; equal additive donor confounders cancel in $`\Delta_{\text{disc},k}`$ only when RNA and Protein share observation support and unit scaling, while modality-specific confounders (e.g. unrecorded sample proteolysis) do not cancel and are bounded via `RV_CR2*` sensitivity certificates and $`\gamma_{\text{diff}}`$.
3. **Minimum Paired Donor Count ($`P_{\text{shared},k} \ge 6`$):** Let $`P_{\text{shared},k} = \sum_{d=1}^P \prod_{m : c_m \ne 0} R_{d,k}^{(m)}`$. Cross-fitted 5-fold nonlinear/spline DML requires $`P_{\text{shared},k} \ge 10`$; $`6 \le P_{\text{shared},k} \le 9`$ downgrades to explicit $`L = P`$ leave-one-donor-out linear GCV-Ridge Robinson partialling (`df_max <= P_shared - 3`); $`P_{\text{shared},k} < 6`$ refuses DML (`testable = False`).
4. **In-Sample Module Selection Forbidden:** Any module learned on the target dataset without donor-disjoint splitting violates $`\mathbb{E}[\zeta_{d,k}^{(m)} \mid D_d, W_d] = 0`$ and is blocked at API entry.

### 06.4 Independent Verification, Null Calibration, & `v3` vs `v2` Gates
- **Reference Parity (`audits/verify_receipt_06_crossmodal.py`):** 50-line pure-NumPy explicit $`L`$-fold donor loop GCV-Ridge Neyman-orthogonal DML + $`M \times M`$ CR2 outer-product script asserting `< 1e-12` parity on $`(\hat{\boldsymbol{\theta}}_k, \widehat{\Sigma}_{\text{CR2},k}, \hat{\Delta}_{\text{disc},k}, p_{\text{SPA},k})`$.
- **Null & Empirical Delta Gates:** `0` false positives under non-linear confounder-driven multi-omic nulls ($`Y^{(m)} = g_0^{(m)}(W) + \zeta^{(m)}`$ with correlated RNA-protein donor noise $`\rho = 0.7`$ and $`D = e_0(W) + \nu`$, where unadjusted multi-omic fusion leaks $`> 30\%`$ FDP) and `0` FPs on Kang donor-split controls, while recovering true translational-buffering and NMD-discordance modules with `> 25%` higher paired recall than `v2.0` summary-level scalar-$`\rho`$ difference tests.
