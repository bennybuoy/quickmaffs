# Method Receipt 03: Closed-Simplex Boundary Profile LRT, Cluster-Pooled Heteroscedastic HC2, and Exact Conditional Beta-Binomial Tail Calibration for Splicing

**Component:** `native/quickmaffs_splicing.cpp`, `quickmaffs/splicing_backend.py`, `quickmaffs/plugins/splicing.py`  
**Verification Script:** `audits/verify_receipt_03_splicing.py`  
**Test Suite:** `tests/test_v4_splicing_proteomics.py`, `tests/test_v3_splicing.py`, `tests/test_v2_splicing_ql_cm.py`, `tests/test_splicing_ql_bb.py`  
**Constraint Standard:** Zero SciPy (`C++17` portable `x86-64` baseline + runtime FMV `AVX-512`/`AVX2` + OpenMP + pure `NumPy`/`math`), zero `zmm` instructions outside FMV targets, deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Differential splicing and transcript usage (DTU) assays such as spliceosome-mutant cohorts (`SF3B1` K700E, H662Q, K666N in CLL and isogenic NALM-6 cells; Darman et al. 2015, `SRP063493`) present two opposing statistical hazards simultaneously:

1. **Zero-in-WT Cryptic Splice Sites (Complete Separation):** Pathogenic `SF3B1` mutations activate cryptic 3' splice sites located 10 to 35 bp upstream of canonical 3' acceptors. In wild-type controls, these cryptic junctions frequently have exact zero counts across every control replicate (`0`-in-WT), placing the full-model MLE on the simplex boundary ($`\hat{\pi}_{ji} = 0`$, $`\eta_{ji} \to -\infty`$). Standard Wald tests suffer Hauck-Donner standard-error explosion, whereas ad-hoc `|beta|` caps break $`\mathrm{GL}(F)`$ design invariance.
2. **Sparse Null Burst Control vs. Multi-Junction Power Collapse:** In wet-lab negative controls such as Darman 2015 WT Pancreas (`9v9`, `45,639` junctions adjusted for cell line `~ cond + line`), `satuRn` leaks `2` BH false positives (`edgeR::diffSpliceDGE`, `DEXSeq`, and `DRIMSeq` with `prec_adjust=FALSE` reach `0` on `min20`, though `DEXSeq` runs `167s` and `DRIMSeq` `1,200s` vs `~3s` for QuickMAFFS, while `edgeR` lags on CLL cryptic specificity `OR 60.19` vs QuickMAFFS IHW `65.32`). QuickMAFFS `v2.0` (`run_splicing_ql_cm_de`) eliminated all WT Pancreas false positives (`0 / 45,639` BH/IHW/primary/stageR FPs) while achieving `> 60x` cryptic enrichment in CLL (`271` BH / `303` IHW cryptic calls) and `> 160x` in NALM-6 K700E (`102` BH / `105` IHW), but trailed `edgeR` on raw CLL cryptic recall (`271` vs `326` BH, `68` cryptic junctions called by `edgeR` BH and missed by QuickMAFFS `v2.0` BH).

### Wave 0 Empirical Forensics (`audits/v3_wave0_forensics.json`)

Before designing `v3.0`, Wave 0 audited every one of the `68` CLL cryptic 3'SS junctions missed by `v2.0` BH (`50` missed by `v2.0` IHW) and ablated every guard on WT Pancreas `9v9`. The forensics disproved the prior hypothesis that `v2.0`'s sparse `s_min < 10` continuity guard caused the CLL recall gap:

- **`s_min < 10` continuity guard caused `0 / 68` missed CLL cryptic junctions** (not a single missed cryptic junction triggered `s_min < 10`).
- **Root Cause 1 (`J_c >= 3` HC2 `df_guard` collapse: `13` direct HC2 kills / `15` missed in `J_c >= 3` clusters):** In multi-junction clusters (`J_c >= 3`), `v2.0` computed the null-weight HC2 dispersion `r_hc2` from single-junction deviance residuals with single-junction Bell-McCaffrey degrees of freedom `df_hc2 <= m - f` (~`10.4` in CLL `7v6`), discarding `(J_c - 1)` cluster-pooled residual degrees of freedom (`22` to `44`). Worse, engaging HC2 on prior-shrunk `r_guard > s2_ql_post` triggered HC2 even on under-dispersed junctions where raw `r_hc2 < s2_ql_post` (e.g. `chr6:32118056-32118774:-`, `J = 3`: raw `r_hc2 = 0.880 < s2_ql_post = 0.921`, yet shrinking small-df `r_hc2` toward higher `prior = 1.172` inflated `r_sym = 1.025 > 0.921` and collapsed `df` from `32.2` to `20.6`). On depth-imbalanced `J = 3` clusters (`chr5:139388602-139389326:-`), single-junction `df_hc2 = 6.50` collapsed `df` from `30.2` to `9.82`, inflating `p` by `110x`.
- **Root Cause 2 (Complete-separation `0`-in-WT active support: `18` missed):** Junctions with exact zeros across all WT replicates genuinely have fewer active residual degrees of freedom on `J_c = 2` (faking `df_resid` on `0`-in-WT rows biases dispersion downward and breaks null calibration), while in `J_c >= 3` clusters the non-separated sibling junctions preserve cluster-pooled df and must not have their df collapsed by uncalibrated single-junction overrides.

Method Receipt 03 replaces heuristic `s_min < 10` / `s_min < 16` cubic-window penalties and single-junction `J_c >= 3` HC2 df collapse with four exact, zero-SciPy primitives:

1. **Closed-Simplex $`\mathrm{GL}(F)`$-Invariant Beta-Binomial Profile LRT (`bb_profile_lrt`)** across both full and null KKT recession faces with cancellation-free small-$`\rho`$ Stirling/digamma/trigamma differences;
2. **Cluster-Pooled Heteroscedasticity-Aware HC2 (`quickmaffs_splicing_ql_cm_v3_f64`)** on cluster-average deviance residuals with Cauchy-Schwarz-safe cluster-pooled Satterthwaite df `min(df_BM(I), df_BM(Sigma))` and raw-dispersion engagement;
3. **Pillar A (Active-Support Outlier Screen) + Pillar B (Exact Discrete Conditional Overdispersed Beta-Binomial Tail Guard `p_BB-cond` + Total-Count-Consistent Continuous Bartlett Scaling)**;
4. **Proposition 03.1 Null-Ancillary `ihw_covariate` Validation + Unified `DonorEvidence` / Layer 2 `FeatureMathReceipt` Replay**.

---

## 2. Exact Mathematical Specification

### 2.1 Closed-Simplex $`\mathrm{GL}(F)`$-Invariant Beta-Binomial Profile LRT

Consider $`m`$ covered samples with inclusion counts $`k_i \in [0, n_i]`$, total cluster depth $`n_i > 0`$, full design $`X \in \mathbb{R}^{m \times F}`$, contrast $`c \in \mathbb{R}^F \setminus \{0\}`$, and intra-cluster correlation $`\rho_i \in [0, 1)`$. Form the strictly $`\mathrm{GL}(F)`$-invariant nested orthonormal bases $`(Q_{\text{full}}, Q_{\text{null}})`$ via SVD of the covered design so $`\mathrm{col}(Q_{\text{full}}) = \mathrm{col}(X)`$, $`\mathrm{col}(Q_{\text{null}}) = X(\ker c^\top)`$, and the last column $`u_{\text{dir}} = Q_{\text{full}}[:, -1]`$ is the unit contrast direction orthogonal to $`\mathrm{col}(Q_{\text{null}})`$.

#### Exact KKT Recession-Cone Boundary Faces (Full and Null)

For both the null subspace $`\mathcal{V}_0 = \mathrm{col}(Q_{\text{null}})`$ and the full subspace $`\mathcal{V}_1 = \mathrm{col}(Q_{\text{full}})`$, solve the exact KKT recession-cone feasibility problem (`_analyze_bb_boundaries_batch`) to partition samples into boundary-face samples $`\mathcal{B}_h \subseteq \{1, \dots, m\}`$ ($`h \in \{0, 1\}`$, where $`k_i \in \{0, n_i\}`$ and there exists a recession direction $`v \in \mathcal{V}_h`$ driving $`\eta_i \to -\infty`$ if $`k_i = 0`$ or $`\eta_i \to +\infty`$ if $`k_i = n_i`$ without violating interior observations) and interior samples $`\mathcal{I}_h = \{1, \dots, m\} \setminus \mathcal{B}_h`$.

On the closed simplex $`[0, 1]^m`$, boundary observations $`i \in \mathcal{B}_h`$ contribute exact limiting log-likelihood $`\ell_i^{\text{bd}} = 0`$ (since $`\lim_{\pi \to 0^+} \mathbb{P}_{\text{BB}}(0 \mid n_i, \pi, \rho_i) = 1`$ and $`\lim_{\pi \to 1^-} \mathbb{P}_{\text{BB}}(n_i \mid n_i, \pi, \rho_i) = 1`$) without imposing artificial `|beta|` or `|eta|` caps. Interior observations $`i \in \mathcal{I}_h`$ are maximized on the orthonormalized sub-basis $`U_h`$ spanning $`\mathrm{col}(Q_h[\mathcal{I}_h, :])`$ via damped observed/expected Newton-Raphson so fitted $`\eta = U_h \gamma`$ remains strictly in $`\mathrm{col}(U_h)`$.

#### Exact $`\rho = 0`$ Branch and Cancellation-Free Small-$`\rho`$ Continuity

For any interior sample $`(k, n, \eta, \rho)`$ with $`\pi = \mathrm{expit}(\eta)`$, $`1 - \pi = \mathrm{expit}(-\eta)`$, and $`\ell_{\text{comb}} = \ln\Gamma(n+1) - \ln\Gamma(k+1) - \ln\Gamma(n-k+1)`$:

1. **Exact Binomial Branch ($`\rho \le 10^{-15}`$):** Evaluated directly before forming $`M = (1 - \rho) / \rho`$:

   ```math
   \ell(k, n, \eta, 0) = \ell_{\text{comb}} + k \ln \pi + (n - k) \ln(1 - \pi), \qquad u = k - n \pi, \qquad w = n \pi (1 - \pi).
   ```

2. **Per-Term Cancellation-Free Small-$`\rho`$ Stirling Difference ($`M \ge 10^4`$):** Subtracting $`\ln\Gamma(x + y) - \ln\Gamma(x)`$ directly in floating point loses up to 12 digits when $`M \sim 10^{12}`$. Factoring $`y \ln M`$ out of each rising-factorial term cancels $`k \ln M + (n - k) \ln M - n \ln M \equiv 0`$ analytically:

   ```math
   \ell(k, n, \eta, \rho) = \ell_{\text{comb}} + T(\alpha, k; \pi, M) + T(\beta, n - k; 1 - \pi, M) - R(M, n),
   ```

   where for $`x \ge 10^4`$, $`y > 0`$, $`t = y / x`$:

   ```math
   T(x, y; p, M) = y \ln p + R(x, y), \qquad R(x, y) = \left(y - \frac{1}{2}\right)\ln(1 + t) + x\left(\ln(1 + t) - t\right) - \frac{y}{12 x (x + y)} + \frac{1}{360}\left(\frac{1}{(x+y)^3} - \frac{1}{x^3}\right),
   ```

   evaluating $`\ln(1 + t) - t`$ via a 6-term Horner series for $`|t| < 10^{-2}`$. Whenever one shape parameter is small ($`x < 10^4`$, e.g. extreme $`\eta = -25`$ at $`\rho = 10^{-14}`$ where $`\alpha \ll 1`$ while $`\beta, M \gg 10^4`$), that single term uses exact extended-precision $`T(x, y; p, M) = \ln\Gamma(x + y) - \ln\Gamma(x) - y \ln M`$ while the large-$`x`$ terms still cancel $`y \ln M`$ analytically. Analogous per-term cancellation-free asymptotic differences evaluate $`\psi(x + y) - \psi(x)`$ and $`\psi_1(x) - \psi_1(x + y)`$ for $`x \ge 10^4`$ in the score and Hessian.
3. **General Beta-Binomial Branch ($`M < 10^4`$):** Evaluated in extended precision (`long double lgammal` in C++17):

   ```math
   \ell(k, n, \eta, \rho) = \ell_{\text{comb}} + \left(\ln\Gamma(k + \alpha) - \ln\Gamma(\alpha)\right) + \left(\ln\Gamma(n - k + \beta) - \ln\Gamma(\beta)\right) - \left(\ln\Gamma(n + M) - \ln\Gamma(M)\right).
   ```

The closed-simplex profile LRT statistic is $`\Lambda = 2 \max(\hat{\ell}_{\text{full}} - \hat{\ell}_{\text{null}}, 0)`$, strictly invariant under $`(X, c) \mapsto (X M, M^\top c)`$ for all $`M \in \mathrm{GL}(F)`$ and symmetric under complement flip $`k \mapsto n - k`$.

### 2.2 Cluster-Pooled Heteroscedasticity-Aware HC2 (`quickmaffs_splicing_ql_cm_v3_f64`)

For a splicing cluster $`c`$ with $`J_c \ge 2`$ active junctions and $`m`$ covered samples, the Conditional-NB / Quasi-Multinomial model fits the cluster-joint full and null profiles (`_cm_fit_cluster_on_basis`), yielding per-sample cluster-average full deviance residuals:

```math
\bar{d}_{ci} = \frac{1}{a_{ci} - 1} \sum_{j=1}^{J_c} d_{\text{NB}}\!\left(y_{ji}, \hat{\mu}_{ji}^{(1)}; \phi_{\text{eff},ci}\right), \qquad a_{ci} = \#\left\{j : \hat{\mu}_{ji}^{(1)} > 0 \text{ or } y_{ji} > 0\right\} \ge 2,
```

with cluster residual degrees of freedom $`\text{df}_{\text{cl},c} = \max\!\left(\sum_{i=1}^m (a_{ci} - 1) - p_{\text{eff},c}, \, 0\right)`$.

For each non-separated junction $`j`$ in a $`J_c \ge 3`$ cluster, on its interior sample subset $`\mathcal{I}_j`$ ($`m_j = |\mathcal{I}_j|`$) with orthonormal design basis $`U_j \in \mathbb{R}^{m_j \times r_j}`$, contrast vector $`c_j`$, and null Fisher weights $`w_{0,ji}`$ (normalized by $`w_{\max}`$), let $`H_j = U_j^\top \mathrm{diag}(w_{0,j}) U_j`$, $`v_j = H_j^{-1} c_j`$, $`a_{ji} = u_{ji}^\top v_j`$, hat projection matrix $`U_{\text{proj},j} = W_{0,j}^{1/2} U_j H_j^{-1/2}`$, leverage $`h_{ji} = \|U_{\text{proj},ji}\|_2^2`$, and $`g_{ji} = a_{ji} \sqrt{w_{0,ji} / (1 - h_{ji})}`$.

1. **Cluster-Pooled Null-Weight HC2 Dispersion Ratio:**

   ```math
   r_{\text{HC2},j} = \frac{\sum_{i \in \mathcal{I}_j} a_{ji}^2 w_{0,ji} \, \bar{d}_{ci} / (1 - h_{ji})}{c_j^\top H_j^{-1} c_j}.
   ```

   For $`J_c = 2`$, $`a_{ci} - 1 = 1`$ and $`\bar{d}_{ci}`$ equals the paired deviance $`d_{\text{pair},ji}`$, reducing identically to `v2.0`.
2. **Cauchy-Schwarz-Safe Cluster-Pooled Bell-McCaffrey Satterthwaite df with Heteroscedastic Contraction:**
   Let $`k_i = \max(a_{ci} - 1, 1)`$ denote the per-sample cluster deviance degrees of freedom and $`M = I_{m_j} - U_{\text{proj},j} U_{\text{proj},j}^\top`$. Under working homoscedasticity ($`\Sigma = I`$), the exact Cauchy-Schwarz-safe Satterthwaite df is:

   ```math
   \text{df}_{\text{hom},j} = \frac{\left(\sum_i g_{ji}^2 (M M^\top)_{ii}\right)^2}{\sum_{i,i'} g_{ji}^2 g_{ji'}^2 (M M^\top)_{ii'}^2 / \sqrt{k_i k_{i'}}}.
   ```

   When unmodeled sample heteroscedasticity is present (e.g., 25:1 unequal arm variance with `groups=None`), working homoscedasticity overstates the effective df of $`J_c \ge 3`$ clusters because high-variance samples carry nearly all variance. Pass 1 (`phi = 0`) estimates the cohort-wide per-sample scaled Pearson dispersion profile $`\hat{s}_i = \mathrm{median}_{c \in \mathcal{C}_{\text{disp}}} \left(\text{Pear}_{ci} / (J_c - 1)\right)`$ (shrunk smoothly to $`1.0`$ when fewer than $`20`$ clean clusters cover sample $`i`$, and normalized to unit median). Whenever $`\max_i \hat{s}_i > 1.05 \min_i \hat{s}_i`$, the exact heteroscedastic quadratic-form df under $`\Sigma = \mathrm{diag}(\hat{s}_i)`$ is evaluated via the cancellation-free identity

   ```math
   (M \Sigma M^\top)_{ii'} = \delta_{ii'} \hat{s}_i - (\hat{s}_i + \hat{s}_{i'})(U_{\text{proj},i} \cdot U_{\text{proj},i'}) + (U_{\text{proj}} (U_{\text{proj}}^\top \Sigma U_{\text{proj}}))_i \cdot U_{\text{proj},i'},
   ```

   yielding $`\text{df}_{\text{HC2},j} = \min(\text{df}_{\text{hom},j}, \text{df}_{\text{het},j}, \text{df}_{\text{cl},c}) \ge 1`$. Under homoscedasticity or when `groups` already models arm-specific dispersion, $`\hat{s}_i \approx 1`$ and $`\text{df}_{\text{HC2},j} = \text{df}_{\text{hom},j}`$ preserves full cluster-pooled df.
3. **Raw-Dispersion HC2 Engagement:** HC2 moderation engages only when **raw** $`r_{\text{HC2},j} > s^2_{\text{QL,post},j}`$ or structural/tail imbalance flags $`w_{\text{BF},j} < 0.99`$, eliminating the `v2.0` bug where prior-shrunk `r_sym > s2_ql_post` triggered df collapse on under-dispersed junctions.

### 2.3 Pillar A (Active-Support Outlier Screen) & Pillar B (`p_BB-cond` + Continuous Bartlett)

QuickMAFFS `v3.0` removes the heuristic `s_min < 10` (`ql_cm`) and `s_min < 16` (`ql_bb`) cubic-window continuity guards completely and replaces them with two exact finite-sample safeguards:

1. **Pillar A (Active-Support Replicate Quasi-Dispersion Outlier Guard):**
   For every junction $`j`$ (including contrast-separated `0`-in-WT junctions), compute single-junction active-support deviance $`s^2_{\text{act},j} = \frac{1}{m_j - r_j}\sum_{i \in \mathcal{I}_j} d_{\text{pair},ji}`$ with $`\text{df}_{\text{act},j} = m_j - r_j`$. On $`J_c \ge 3`$ clusters, Pillar A engages if and only if $`s^2_{\text{act},j} > s^2_{\text{QL,post},j}`$ AND $`p_F(s^2_{\text{act},j} / s^2_{\text{QL,post},j}; \text{df}_{\text{act},j}, \text{df}_{\text{QL,post},j}) < 0.01`$ (catching extreme single-replicate bursts such as `[0..0 | 9, 0..0]` inside an otherwise quiet cluster without collapsing df on cleanly replicated cryptic junctions).
2. **Pillar B (Discrete Conditional Overdispersed Beta-Binomial Tail Guard `p_BB-cond` & Continuous Bartlett Scaling):**
   - **Binary / Stratified-Binary Contrasts (Unclustered):** Detected strictly $`\mathrm{GL}(F)`$- and sign-flip-invariantly via `_detect_binary_contrast_arms(Q_full, Q_null)`. Let $`(S_0, S_1)`$ be the observed arm count sums ($`S_{\text{tot}} = S_0 + S_1`$) and $`(E_0^{(0)}, E_1^{(0)})`$ the null-model expected arm sums. To guarantee exact flip symmetry ($`k \leftrightarrow N - k`$), evaluate on the minority side $`\min(S_{\text{tot}}, N_{\text{tot}} - S_{\text{tot}})`$ (taking $`\max`$ on exact ties). Whenever $`1 \le S_{\min} \le 512`$, compute exact overdispersion ratio $`\tau_{\text{cond}} = \max(1, s^2_{\text{eff}} / f_{\text{bin}})`$ and exact conditional Beta-Binomial two-sided probability-mass-ordered tail probability:

     ```math
     p_{\text{BB-cond}} = \sum_{k=0}^{S_{\min}} \mathbb{P}_{\text{BB}}(k \mid S_{\min}, q_0, \rho_{\text{cond}}) \, \mathbb{I}\!\left(\mathbb{P}_{\text{BB}}(k) \le \mathbb{P}_{\text{BB}}(S_{1,\min}) (1 + 10^{-12})\right),
     ```

     where $`q_0 = E_{1,\min}^{(0)} / (E_{0,\min}^{(0)} + E_{1,\min}^{(0)})`$ and $`\rho_{\text{cond}} = 0`$ (exact conditional Poisson / conditional-NB Binomial law given total arm count $`S_{\min}`$, which also strictly upper-bounds finite-population Hypergeometric tails for fixed arm denominators $`N_0, N_1`$) if $`\tau_{\text{cond}} \le 1 + 10^{-8}`$ or $`S_{\min} = 1`$, else $`\rho_{\text{cond}} = \min((\tau_{\text{cond}} - 1)/(S_{\min} - 1), 1 - 10^{-6})`$. Set $`p_{\text{final}} = \max(p_{\text{QL}}, p_{\text{BB-cond}})`$ and synchronize $`F_{\text{final}} = S_{F(1, \text{df}_{\text{eff}})}^{-1}(p_{\text{final}})`$ via safeguarded Newton-Raphson in $`\ln F`$.
   - **Continuous Predictors (Unclustered):** Scale the profile deviance by the total-count-consistent, $`\mathrm{GL}(F)`$-invariant, flip-symmetric Bartlett factor

     ```math
     c_{\text{Bart}} = 1 + \frac{1}{6 \max(E_{\text{eff}}^{(0)}, 0.5)}, \qquad E_{\text{eff}}^{(0)} = \left(\sum_{i \in \mathcal{I}_{0,j}} \frac{p_{ji}^2}{\min(\hat{\mu}_{ji}^{(0)}, N_{ci} - \hat{\mu}_{ji}^{(0)})}\right)^{-1}, \qquad p_{ji} = \frac{w_{0,ji} u_{\text{dir},i}^2}{\sum_{i'} w_{0,ji'} u_{\text{dir},i'}^2}.
     ```

### 2.4 Proposition 03.1 (Strictly Null-Ancillary `ihw_covariate` Hook)

`run_splicing_ql_cm_de`, `run_splicing_ql_bb_de`, and `run_splicing_de` accept an optional 1D array `ihw_covariate` of length $`E`$ (defaulting to condition-pooled complement usage $`1 - \hat{\pi}_{\text{pool}}`$ in `ql_cm` and $`\ln(1 + \sum_i N_i)`$ in `ql_bb`). Under Proposition 03.1, a valid IHW covariate must be strictly null-ancillary (a function of condition-pooled counts or fixed external genomic annotation; never contrast outputs or evaluation cryptic labels). `_validate_splicing_ihw_covariate` enforces shape, finiteness, and two strictly column-permutation-invariant contrast-leakage screens: an upper-tail null-bulk ($`p_{\text{raw}} \ge 0.30`$) Spearman correlation screen against `p_raw`, `|t_stat|`, and `|delta_psi|`, plus a degenerate null-bulk discovery-indicator screen (rejecting covariates constant on $`p_{\text{raw}} \ge 0.30`$ while varying in the $`p_{\text{raw}} < 0.30`$ tail, such as binary $`\mathbb{I}(p_{\text{raw}} < 0.05)`$).

### 2.5 Unified `DonorEvidence` Ledger & Layer 2 `FeatureMathReceipt`

When `return_donor_evidence=True` or `exact_perm=True`, `run_splicing_ql_cm_de` and `run_splicing_ql_bb_de` export standardized null-fit score residuals $`z_{0,ji} = u_{0,ji} / \sqrt{w_{0,ji}}`$ restricted strictly to covered samples/donors into `DonorEvidence`. When `groups` specifies multiple dispersion arms, null-fit score residuals for `DonorEvidence` / `exact_perm` are evaluated under a single arm-pooled dispersion trend $`\hat{\phi}_{\text{pool}}`$ so arm relabellings remain strictly exchangeable under the permutation null:

- **Two-Arm Designs (unclustered or between-donor clustered, detected $`\mathrm{GL}(F)`$- and contrast-scale-invariantly via `_detect_binary_contrast_arms`):** Unsigned donor/sample sums $`\sum_{i \in d} z_{0,ji}`$ with `design_type="two_arm"` and `arm_labels` dispatched to `exact_perm_2arm_cr2`.
- **Within-Donor Paired or Continuous Designs:** Contrast-signed donor/sample sums $`\sum_{i \in d} u_{\text{dir},i} z_{0,ji}`$ with `design_type="cr2"` / `"signflip"` dispatched to `exact_signflip_cr2` (and `spa_signflip_cr2` for $`P > 18`$).

Calling `generate_splicing_feature_receipt(result, feature)` inherits the recorded `max_perms` and `perm_seed` from `DonorEvidence.metadata` (so the receipt `p_exact` matches `result["p_exact"]` identically) and emits a complete Layer 2 `FeatureMathReceipt` verifiable in isolation via `verify_receipt_replay`.

---

## 3. Failure Modes & Safeguards

| Failure Mode | Mechanism / Trigger | v3.0 Safeguard & Verification |
| :--- | :--- | :--- |
| **`J_c >= 3` HC2 `df_guard` collapse** | Single-junction `df_hc2 <= m - f` + prior-shrunk `r_sym > s2_ql_post` triggering on under-dispersed junctions | Cluster-pooled `cl_d_bar` HC2 + Cauchy-Schwarz-safe cluster Satterthwaite df + raw `r_hc2 > s2_ql_post` engagement (`test_v3_pillar_a_b_burst_vs_replicated_and_jc3_df_preservation`) |
| **Unmodeled 25:1 arm heteroscedasticity (`groups=None`)** | Working-homoscedastic `df_BM(I)` overstates effective df on `J_c >= 3` clusters when one arm has 25x variance | Cohort-wide Pass-1 sample variance profile $`\Sigma = \mathrm{diag}(\hat{s}_i)`$ + exact cancellation-free $`M \Sigma M^\top`$ df contraction `min(df_hom, df_het)` (`test_ql_cm_10k_25to1_heteroscedastic_dm_null[False-7-6]` = `0` FPs) |
| **Single-replicate sparse burst (`[0..0 \| 9, 0..0]`)** | Single outlier replicate creates large deviance LRT in a quiet cluster | Pillar A (`p_F(s2_act / s2_ql_post) < 0.01` on `J_c >= 3`) + Pillar B (`p_BB-cond` discrete overdispersed tail) crush single-replicate bursts while retaining replicated cryptic junctions (`[0..0 \| 2,2,2,2,2,2,2]`) |
| **Small-$`\rho`$ Beta-Binomial cancellation ($`\rho \to 0^+`$)** | Direct `lgamma(M + n) - lgamma(M)` loses ~11 digits at $`\rho = 10^{-12}`$ ($`M = 10^{12}`$) | Explicit $`\rho \le 10^{-15}`$ Binomial branch + analytical cancellation-free Stirling/digamma/trigamma differences for $`\min(\alpha, \beta, M) \ge 10^4`$ (`test_v3_bb_profile_lrt_parity_boundary_and_glf_invariance`) |
| **Clustered CR2 vs. Pillar B mismatch** | Passing donor-level `r_cr2` into read-level `p_BB-cond` inflates `tau` and breaks row-negation symmetry | Pillar B and continuous Bartlett apply strictly in unclustered mode (`cl_ids is None`); clustered mode is governed by Bell-McCaffrey CR2 + `matrix_eb_cr2` (`test_astra_audit_regressions_both_backends`) |
| **Full-fit zero-sum scores in `DonorEvidence`** | Full-fit CR2 residuals satisfy $`\sum_d s_d = 0`$, causing `exact_signflip_cr2` to return $`p = 1`$ | Export null-fit standardized score residuals (`sample_scores_unsigned` for two-arm permutation, `sample_scores_signed` for sign-flip) (`test_v3_donor_evidence_exact_perm_and_layer2_receipt_replay`) |
| **Circular / leaked IHW covariate** | Passing `p_raw`, `|t_stat|`, `|delta_psi|`, binary `1[p_raw < 0.05]`, or evaluation cryptic labels into `ihw_covariate` | Column-permutation-invariant Proposition 03.1 upper-tail null-bulk Spearman screen + degenerate null-bulk discovery-indicator screen raises `ValueError` (`test_v3_ihw_covariate_ancillarity_validation_and_rejection`) |

---

## 4. Textbook Reference & Parity Verification

`audits/verify_receipt_03_splicing.py` blocks SciPy at process startup (`sys.modules["scipy"] = None`) and verifies `< 1e-12` parity against the compiled portable `C++17` OpenMP library `native/libquickmaffs_splicing.so` (built with `-O3 -march=x86-64 -mtune=generic -Wall -Wextra -Werror`, `0` warnings, `0` AVX-512 `zmm` instructions):

```
PASS verify_receipt_03_splicing | err_bb=7.11e-14 err_face=6.04e-14 err_gl=5.68e-14 err_cm=1.42e-14 err_pbb=1.11e-16 replay_verified=True
```

- **Closed-Simplex BB Profile LRT (`err_bb = 7.11e-14`):** Native C++17 vs pure-NumPy across interior, `0`-in-WT boundary face, and $`\rho = 0`$.
- **Boundary-Face Textbook Parity (`err_face = 6.04e-14`):** Direct closed-form Binomial face log-likelihood vs native solver.
- **$`\mathrm{GL}(F)`$ Design Invariance (`err_gl = 5.68e-14`):** $`(X, c) \mapsto (X M, M^\top c)`$.
- **QL-CM v3 Cluster-Pooled HC2 + $`M \Sigma M^\top`$ + Pillar A (`err_cm = 1.42e-14`):** Native C++17 vs pure-NumPy mirror.
- **Pillar B `p_BB-cond` (`err_pbb = 1.11e-16`):** Native log-PMF recurrence vs pure-Python textbook recurrence.
- **Layer 2 Isolated Replay (`replay_verified = True`):** `generate_splicing_feature_receipt` verified via `verify_receipt_replay`.

---

## 5. Finite-Sample Null Calibration Proof

All real wet-lab and synthetic null benchmarks hold **exact `0` false positives** at `FDR <= 0.05` across BH, IHW, primary-driver BH, stageR gene/cluster confirmation, and cluster-level omnibus tests, with no heuristic `s_min` threshold:

| Null Cohort / Stress Test | Junctions ($`E`$) | Design | v2.0 BH / IHW / SR FPs | v3.0 BH / IHW / PR / SR / CL FPs | v3.0 `min p_raw` |
| :--- | ---: | :--- | :---: | :---: | :---: |
| **Darman 2015 WT Pancreas 9v9 (`min20`, frozen)** | 45,639 | `~ cond + line` (`9v9`) | `0 / 0 / 0` (`min p = 3.44e-5`) | **`0 / 0 / 0 / 0 / 0`** | **`6.92e-04`** (`20.1x` tighter) |
| **Darman 2015 WT Pancreas 9v9 (`min5`, ultra-sparse)** | 103,643 | `~ cond + line` (`9v9`) | `0 / 0 / 0` | **`0 / 0 / 0 / 0 / 0`** | **`4.00e-04`** |
| **Wave 0 Held-Out Split-2 WT Pancreas (`seed=305` arm relabelling, ONCE)** | 45,630 | `~ cond + line` (`9v9`) | `0 / 0 / 0` | **`0 / 0 / 0 / 0 / 0`** | **`5.54e-04`** |
| Synthetic 10k Sparse Binomial & DM Null (`3v3`, `7v6`) | 10,200 | `~ cond` | `0 / 0` | **`0 / 0`** | Calibrated (`p05 <= 0.05`) |
| Synthetic 10k 25:1 Heteroscedastic DM (`groups=True/False`, `3v3`/`7v6`) | 10,200 | `~ cond` | `0 / 0` | **`0 / 0`** (all 4 cells) | Calibrated (`p05 <= 0.05`) |
| Synthetic Clustered `P = 6` Donor-Correlated DM Null | 6,000 | `~ cond`, `clusters=donors` | `0 / 0` | **`0 / 0`** | Calibrated (`p05 <= 0.05`) |

---

## 6. Empirical Paired `v3.0` vs. `v2.0` Results

All `v2.0.0` anchors match `benchmarks/v2_specialist_results.json` and `audits/v3_wave0_heldout_manifest.json`. The four untouched Wave 0 held-out Darman 2015 cohorts were evaluated **strictly once after freezing `v3.0`** with zero post-evaluation tuning.

### 6.1 Frozen Training Benchmarks (Darman 2015 `SRP063493`)

| Cohort | Method | BH Sig | BH Cryptic 3'SS (10-35bp) | BH Cryptic OR | IHW Sig | IHW Cryptic 3'SS | IHW Cryptic OR | WT Pancreas FPs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Primary CLL (`7v6`, `72,327` jx, `865` cryptic)** | `edgeR::diffSpliceDGE` (ref) | 1,037 | 326 | 60.19 | n/a | n/a | n/a | 0 |
| **Primary CLL (`7v6`, `72,327` jx, `865` cryptic)** | QuickMAFFS `v2.0` (`ql_cm`) | 801 | 271 | 61.06 | 888 | 303 | 65.32 | 0 |
| **Primary CLL (`7v6`, `72,327` jx, `865` cryptic)** | **QuickMAFFS `v3.0` (`ql_cm`)** | **848** | **281 (+10)** | **60.15** | **961** | **317 (+14)** | **63.59** | **0** |
| **NALM-6 K700E (`3v3`, `25,502` jx, `133` cryptic)** | QuickMAFFS `v2.0` (`ql_cm`) | 613 | 102 | 160.06 | 663 | 105 | 166.74 | 0 |
| **NALM-6 K700E (`3v3`, `25,502` jx, `133` cryptic)** | **QuickMAFFS `v3.0` (`ql_cm`)** | **618** | **102 (0)** | **158.48** | **663** | **105 (0)** | **166.74** | **0** |

In CLL `7v6`, `v3.0` recovers `+10` BH and `+14` IHW raw cryptic 3'SS junctions (closing `14 / 23 = 60.9%` of the `v2.0` IHW gap to `edgeR` `326`), including Wave 0 top-15 `J_c >= 3` missed cryptic junctions (`chr1:100140515-100140844:+` `q_ihw: 0.0892 -> 0.0220`, `chr6:32118056-32118774:-` `0.0799 -> 0.0232`, `chr2:27035286-27035578:+` `0.0852 -> 0.0236`, `chr1:25228261-25228997:-` `0.0535 -> 0.0088`, `chr19:57371909-57398412:+` `0.0533 -> 0.0112`, `chr5:139388602-139389326:-` `q_bh: 0.0299 -> 0.0036`), while maintaining `> 60x` CLL OR (`60.15` BH / `63.59` IHW), `166.74x` NALM-6 K700E IHW OR (`1.10 s` runtime), and exact `0` WT Pancreas FPs.

### 6.2 Untouched Wave 0 Held-Out External Validation (Evaluated ONCE at Freeze)

| Held-Out Cohort (`v3_wave0_heldout_manifest.json`) | Version | BH Sig / Cryptic (Up) / OR | Primary BH Sig / Cryptic / OR | IHW Sig / Cryptic (Up) / OR | stageR Clusters | Runtime |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| **`darman2015_wt_pancreas_split2_null_9v9`** (`45,630` jx, `seed=305`) | `v2.0.0` | `0` FP | `0` FP | `0` FP | `0` FP | - |
| **`darman2015_wt_pancreas_split2_null_9v9`** (`45,630` jx, `seed=305`) | **`v3.0`** | **`0` FP** (`min p = 5.54e-4`) | **`0` FP** | **`0` FP** | **`0` FP** | `3.68 s` |
| **`darman2015_nalm6_h662q_vs_wt_3v3`** (`32,407` jx, `197` cryptic) | `v2.0.0` | `677 / 132 (131) / 117.99` | `656 / 132 / 122.80` | `731 / 139 (138) / 128.00` | 549 | - |
| **`darman2015_nalm6_h662q_vs_wt_3v3`** (`32,407` jx, `197` cryptic) | **`v3.0`** | **`685 / 134 (133) / 122.21`** | **`665 / 134 / 126.89`** | **`746 / 139 (138) / 124.77`** | **552** | **`1.07 s`** |
| **`darman2015_nalm6_k666n_vs_wt_3v3`** (`31,933` jx, `99` cryptic) | `v2.0.0` | `494 / 36 (36) / 39.15` | `477 / 36 / 40.68` | `560 / 37 (37) / 35.73` | 395 | - |
| **`darman2015_nalm6_k666n_vs_wt_3v3`** (`31,933` jx, `99` cryptic) | **`v3.0`** | **`498 / 36 (36) / 38.80`** | **`478 / 36 / 40.58`** | **`567 / 38 (38) / 36.86`** | **400** | **`1.30 s`** |
| **`darman2015_nalm6_k700e_chx_vs_wt_chx_3v3`** (`31,548` jx, `257` cryptic) | `v2.0.0` | `878 / 191 (189) / 128.92` | `860 / 191 / 132.46` | `954 / 192 (190) / 118.34` | 719 | - |
| **`darman2015_nalm6_k700e_chx_vs_wt_chx_3v3`** (`31,548` jx, `257` cryptic) | **`v3.0`** | **`911 / 192 (190) / 125.60`** | **`897 / 192 / 128.15`** | **`1025 / 196 (194) / 118.07`** | **740** | **`2.01 s`** |

On the primary held-out `Nalm-6 H662Q vs WT (3v3)` cohort (`1.07 s`), `v3.0` improves BH cryptic recall (`132 -> 134`, `133/134 = 99.3%` up in mutant) while **simultaneously increasing** BH enrichment OR from `117.99x` to `122.21x` (Primary BH OR `122.80x -> 126.89x`). Across all three held-out NALM-6 mutant cohorts (`H662Q`, `K666N`, `K700E+CHX`), `v3.0` increases cryptic recall (`+2` BH on H662Q, `+1` IHW on K666N with higher OR `35.73 -> 36.86`, `+1` BH / `+4` IHW on K700E+CHX) while holding exact `0 / 45,630` FPs on the untouched held-out Split-2 WT Pancreas null (`seed=305`, an unseen cell-line-stratified arm relabelling of the 18 WT Pancreas libraries).

---

## 7. QuickMAFFS v4.0 Upgrade: Bare-Metal FMV AVX-512/AVX2 Splicing & Spec 07.2 Abundance-Trended QL-CM Empirical Bayes

### 7.1 Bare-Metal Runtime FMV AVX-512/AVX2 & Python Bottleneck Elimination

Profiling `v3.0` on Darman 2015 CLL `7v6` (`72,327` junctions, `7.55 s`) identified that the slowdown originated from pure-Python `_cluster_grouped_ihw` (`3.23 s`), `stage_r_gene_dtu` (`1.92 s`), and duplicate `factor_ids` (`1.05 s`) rather than the C++ QL-CM solver (`0.55 s`). QuickMAFFS `v4.0` adds:

1. **Runtime FMV AVX-512/AVX2 SIMD Kernels in `native/quickmaffs_splicing.cpp`:** Isolated `splicing_cm_score_grad_*`, `splicing_bb_prof_grad_hess_*`, and `splicing_hc2_pair_trace_*` kernels dispatched via `__builtin_cpu_supports` (`splicing_native_isa()` reports `avx512`/`avx2`/`scalar`), plus a native C++17 $`O(n)`$ Grenander least-concave-majorant kernel (`quickmaffs_grenander_lcm_f64`, matching Python `_grenander_lcm_segments` to `2.42e-13`). Disassembly confirms zero `zmm` instructions outside `target("avx512f,avx512dq,fma")` functions.
2. **Vectorized Post-Processing & Small-Block Thread Gating:** Single-`lexsort` + `reduceat` `stage_r_gene_dtu` with pre-factored `gene_ids is cluster_ids` reuse, C-speed `_fast_factor_ids`, 64-bit `packbits` coverage grouping, native `grenander_lcm_native` inside `_cluster_grouped_ihw`, vectorized `f_sf_native` inside `_mix_log_f_winsor_moments`, and single-threaded dispatch (`n_threads=1`) on tiny coverage blocks (`< 32` clusters).
3. **End-to-End Runtime:** Primary Darman CLL `7v6` (`72,327` jx) drops from **`7.55 s` -> `2.01 s`** (`3.8x` faster, `< 2.5 s` gate); NALM-6 K700E (`3v3`) drops to **`0.46 s`** (`< 1.0 s` gate).

### 7.2 Spec 07.2 Abundance-Trended QL-CM Empirical Bayes (`abundance_trend=True`)

In `v3.0`, `run_splicing_ql_cm_de` shrunk all splicing clusters toward a single flat global quasi-dispersion prior $`s_0^2`$, over-shrinking quiet high-depth clusters while under-shrinking noisy low-depth clusters. QuickMAFFS `v4.0` defaults to `abundance_trend=True` (with `abundance_trend=False` reproducing exact `v3.0` results to the single junction):

1. **Label-Blind Abundance Covariate & Exact Digamma DF-Debiasing:** Define $`a_c = \log_2(\mathrm{mean}_{i} N_{ci} + 1)`$ (strictly invariant under sample permutations, independent of $`X`$ and $`c`$) and debiased log-dispersion $`y_c = \ln s^2_{\text{QL,raw},c} - [\psi(\text{df}_c / 2) - \ln(\text{df}_c / 2)]`$ so clusters with heterogeneous junction counts $`J_c \in \{2, 3, 4, \dots\}`$ share an unbiased mean on the same scale.
2. **Boundary-Clamped Natural Cubic Spline Huber IRLS (`trend_mode="natural_spline"` / `"monotone"`):** Fits a $`K`$-knot natural cubic spline (`K <= 5`, clamped outside `[q02, q98]` with exact linear-tail zero-curvature extrapolation) via Huber IRLS with DF-precision weights $`W_c = 1 / \psi_1(\text{df}_c / 2)`$ and exact $`O(n k^2)`$ effective residual denominator $`\mathrm{tr}((I - S_W)^\top C (I - S_W))`$.
3. **Heterogeneous-DF Winsorized Log-$`F`$ Moment Matching & Upper-Tail $`F`$-Clipping:** Solves for global prior degrees of freedom $`d_0 \in [0.1, 50.0]`$ via exact Smyth `trigamma_inv` (`rel_err = 6.77e-15`) and heterogeneous-DF Winsorized log-$`F`$ mixture moments (`_mix_log_f_winsor_moments`, 32-point Gauss-Legendre + safeguarded Newton-bisection), applies Phipson upper-tail outlier attenuation on hyper-variable clusters, and preserves exact Multinomial shot-noise floor $`f_{\text{bin},j}`$ plus Pillars A and B.

### 7.3 Independent v4.0 Verifier & Paired `v4.0` vs. `v3.0` Darman 2015 Results

`audits/verify_receipt_03_splicing.py` passes with `sys.modules["scipy"] = None`:
```
PASS verify_receipt_03_splicing | isa=avx512 err_bb=7.11e-14 err_face=6.04e-14 err_gl=5.68e-14 err_cm=1.42e-14 err_pbb=1.11e-16 err_gren=2.42e-13 err_tri=6.77e-15 err_tr_perm=9.24e-14 replay_verified=True
```

| Darman 2015 Cohort (`SRP063493`) | Version | Runtime | BH Sig (Cryptic, OR) | IHW Sig (Cryptic, OR) | Primary BH (Cryptic) | stageR Clusters |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| **Primary CLL (`7v6`, `72,327` jx)** | `v3.0` (`trend=False`) | `7.55 s` | `848 (281, OR 60.16)` | `961 (317, OR 63.61)` | `846 (281)` | `733` |
| **Primary CLL (`7v6`, `72,327` jx)** | **`v4.0` (`trend=True`)** | **`2.01 s`** | **`840 (287 [+6], OR 63.67)`** | **`946 (318 [+1], OR 65.57)`** | **`839 (287)`** | `729` |
| **NALM-6 K700E (`3v3`, `25,502` jx)** | `v3.0` (`trend=False`) | `1.10 s` | `618 (102, OR 158.48)` | `663 (105, OR 166.74)` | `601 (102)` | `494` |
| **NALM-6 K700E (`3v3`, `25,502` jx)** | **`v4.0` (`trend=True`)** | **`0.46 s`** | **`623 (102, OR 156.93)`** | **`659 (105, OR 167.97)`** | **`606 (102)`** | `503` |
| **Held-Out NALM-6 H662Q (`3v3`, `32,407` jx)** | `v3.0` (`trend=False`) | `1.07 s` | `685 (134, OR 122.21)` | `746 (139, OR 124.77)` | `665 (134)` | `552` |
| **Held-Out NALM-6 H662Q (`3v3`, `32,407` jx)** | **`v4.0` (`trend=True`)** | **`0.54 s`** | **`681 (135 [+1], OR 126.27)`** | **`745 (141 [+2], OR 131.75)`** | **`660 (135)`** | `560` |
| **Held-Out NALM-6 K666N (`3v3`, `31,933` jx)** | `v3.0` (`trend=False`) | `1.30 s` | `498 (36, OR 38.80)` | `567 (38, OR 36.86)` | `478 (36)` | `400` |
| **Held-Out NALM-6 K666N (`3v3`, `31,933` jx)** | **`v4.0` (`trend=True`)** | **`0.53 s`** | **`482 (37 [+1], OR 42.09)`** | **`545 (37, OR 36.80)`** | **`465 (37)`** | `394` |
| **Held-Out NALM-6 K700E+CHX (`3v3`, `31,548` jx)** | `v3.0` (`trend=False`) | `2.01 s` | `911 (192, OR 125.60)` | `1,025 (196, OR 118.07)` | `897 (192)` | `740` |
| **Held-Out NALM-6 K700E+CHX (`3v3`, `31,548` jx)** | **`v4.0` (`trend=True`)** | **`0.58 s`** | **`908 (192, OR 126.14)`** | **`998 (195, OR 119.41)`** | **`885 (192)`** | `726` |
| **WT Pancreas Null (`min20`, `45,639` jx)** | **`v4.0` (`trend=True`)** | `4.98 s` | **`0` BH FP** | **`0` IHW FP** | **`0` Primary FP** | **`0` stgR / `0` Clus** |
| **WT Pancreas Null (`min5`, `103,643` jx)** | **`v4.0` (`trend=True`)** | `17.93 s` | **`0` BH FP** | **`0` IHW FP** | **`0` Primary FP** | **`0` stgR / `0` Clus** |
| **WT Pancreas Null (`split2`, `45,630` jx, `seed=305`)** | **`v4.0` (`trend=True`)** | `3.87 s` | **`0` BH FP** | **`0` IHW FP** | **`0` Primary FP** | **`0` stgR / `0` Clus** |

Across all `194,912` real WT Pancreas null junction-tests (`min20` + `min5` + `split2`), QuickMAFFS `v4.0` maintains **exact `0` BH / `0` IHW / `0` Primary / `0` stageR / `0` Cluster false positives**, while on primary CLL `7v6` Spec 07.2 raises BH cryptic recall `+6` (`281 -> 287`), BH OR `60.16x -> 63.67x` (beating `edgeR` `60.19x`), and IHW cryptic recall `317 -> 318` with OR `63.61x -> 65.57x` at `2.01 s` wall time.
