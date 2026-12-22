# Section 1: Bulk RNA-seq, Many-Covariate (`p > 16`) CR2, Scale Uncertainty & Cancer Mode

> **Audience: For Biostatisticians & Methodologists.**
> For quickstart usage and one-line R/Python wrappers, see [Section 1 of the README](../../README.md#1-bulk-rna-seq--cancer-mode).
> Navigation: [Method Notes Index](README.md) | Next: [Section 2 (Single-Cell Streaming & Manifold)](02_single_cell_streaming_and_manifold.md)

---

## 1. Why Textbook Bulk DE Breaks on Large Clinical Cohorts

Standard bulk RNA-seq engines (`DESeq2`, `edgeR`, `limma-voom`) are extraordinarily effective on tidy, unclustered `4 vs 4` bench studies. On large, messy human and clinical cohorts, four quiet failure modes pile up at once:

1. **Outliers on skewed discrete counts:** Replacing ordinary Negative Binomial (NB) maximum likelihood with naive Huber clipping breaks Fisher consistency because NB counts are right-skewed; clipping the long right tail more often than the truncated left tail biases $`\hat\beta`$ downward even when the model is exact.
2. **Clustered biological replicates and high-$`p`$ clinical designs:** Repeated biopsies per patient, hospital tissue-source sites (TSS), or 100+ donor/batch fixed effects break independence assumptions. Standard Bell-McCaffrey CR2 forms and eigendecomposes $`F \times F`$ leverage blocks per cluster per gene, scaling as $`O(G \cdot P \cdot F^3)`$ once $`F \approx 100\text{ to }200`$.
3. **Unmeasured global total-RNA shifts:** Sequencing depth measures relative transcript proportions, not molecules per cell. On hypertranscribing tumours or large perturbation blocks, even an exact compositional test with near-zero sampling variance can produce thousands of false discoveries purely from an unmeasured shift in the denominator.
4. **Tumour-specific confounders:** DNA copy-number dosage, tumour purity and ploidy, hospital-confined normal biopsies, stromal composition shifts, and subpopulation-specific ectopic drivers routinely masquerade as tumour-intrinsic differential expression.

---

## 2. What We Tried First That Broke

Auditing this engine across 33 TCGA cohorts, 5 high-$`p`$ published production studies, and blind public-cohort stress tests exposed several genuine statistical dead ends:

- **Scalar working-exchangeable cluster weights on mixed paired + unpaired cohorts:** Early on, we weighted imbalanced clusters by the classic exchangeable GEE weight $`w_p = 1 / (1 + (n_p - 1)\hat\rho)`$. On TCGA-BRCA (which mixes paired `1T + 1N` patients alongside unpaired `1T` tumours), positive donor correlation $`\hat\rho > 0`$ cancels out inside a within-patient tumour-minus-normal difference, making paired patients *more* informative per sample, not redundant! Scalar weights had the wrong sign and actively downweighted paired patients. **Fix:** Bypass scalar exchangeable weights whenever within-cluster contrast information exceeds 5% (`_within_cluster_contrast_info_ratio_from_grams > 0.05`).
- **Auto-tightening $`\gamma_{\text{scale}}`$ from `0.25` to `0.15` using DNA purity + ploidy alone:** In Cancer Mode, we initially allowed `purity + ploidy_tumor` (without measured per-haploid hypertranscription `TmS` or `RNAmp`) to tighten the default scale-uncertainty prior $`\gamma_{\text{scale}}`$ from `0.25` to `0.15` log2. Across 16 TCGA cohorts, that shortcut jumped the fraction of genes called upregulated in $`\ge 10/16`$ cohorts from `5.7%` to `21.5%`, re-admitting `273` unscaled scale-fragile genes whose CPTAC epithelial protein sign concordance was only `47.1%` (worse than a coin flip, vs `71.5%` for `gamma_scale = 0.25` genes upregulated in $`\ge 12`$ cohorts). **Fix:** Keep $`\gamma_{\text{scale}} = 0.25`$ unless actual non-constant `tms` or `rnamp_fold` measurements are supplied (peak-to-peak range `> 1e-9` across $`\ge 2`$ active tumours), and emit a `UserWarning` when ploidy-only scaling leaves hypertranscription unmeasured.
- **Naive centering and reduced SVD in VIF preflight:** Standard column centering lost precision on large-origin covariates (`b + 1e14`), reporting finite $`\text{VIF} \approx 5.8 \times 10^5`$ instead of $`\infty`$ and causing PCA batch-effect extraction to invent spurious principal components at `a + 1e9`. On fat ($`M > N`$) designs, reduced SVD missed $`2^{-17}`$ to $`2^{-30}`$ exact linear dependencies. **Fix:** Exact power-of-2 `frexp`/`ldexp` scaling before subtracting row 0 (Sterbenz's Lemma: `0.0` bit error) plus a cancellation-free null-space norm check.
- **Naive 10x cap on effective SE in Adaptive Shrinkage (ASH) and precision-weighted mode selection:** Capping the exact Student-$`t`$-to-Normal effective SE at $`10s`$ leaked a local false sign rate ($`\text{lfsr}`$) of `3.96e-136` at $`t = 250, df = 1`$ (where exact $`s_{\text{eff}} = 82.843s`$ and $`\text{lfsr} > 10^{-4}`$). Likewise, in a simulation where 40% of genes were strongly DE with tiny SEs (`0.04`) and 60% were nulls with large SEs (`1.0`), precision-weighted likelihood jumped onto the minority DE block until we switched to unbiased Gaussian-core mode mass and modal-ambiguity withholding.
- **Pooled-MAD prevalence ceiling in ectopic subpopulation-driver screening:** When screening for rare cancer-testis antigens or oncogenic spikes (`detect_subpopulation_drivers`), label-blind pooled-MAD thresholds protect exact hypergeometric Type-I error under the null, but once an ectopic transcript (`CALCA`, `CGA`, `PCSK1`) turns on in 12% to 26% of a tumour-heavy cohort, pooled MAD inflates and drops sensitivity to zero. **Fix:** Keep `"pooled"` as the safe label-blind default and expose opt-in `threshold_mode="control"` anchored to powered normal panels (warning when $`n_{\text{ctrl}} < 10`$).
- **Untestable `1e6` sentinel SEs contaminating meta-analysis:** Earlier core fitters emitted finite `se = 1e6` sentinels on untestable genes, which silently entered downstream random-effects meta-analysis (`k`, $`Q`$, $`I^2`$, $`\tau^2`$). Core fitters and `run_de` now expose explicit `NaN` SEs and top-level `testable`.

---

## 3. The Mathematics That Actually Worked

### 3.1 Exact Stein-Identity Fisher-Consistent Huber NB-GLM
For count $`Y_{gi} \sim \text{NB}(\mu_{gi}, \phi_{g,k})`$ with log-link $`\eta_{gi} = \mathrm{clip}(O_{gi} + x_i^\top \beta_g, -20, 40)`$, $`\mu_{gi} = \exp(\eta_{gi})`$, heteroskedastic group variance $`V_{gi} = \mu_{gi}(1 + \phi_{g,k}\mu_{gi})`$, and Pearson residual $`r_{gi} = (y_{gi} - \mu_{gi}) / \sqrt{V_{gi}}`$, we use the Huber-clipped residual $`\psi_c(r) = \mathrm{clip}(r, -c, c)`$ (default $`c = 1.8`$).

Why can we restore exact **Fisher consistency** ($`\mathbb{E}[\psi_c(r) - a] = 0`$) and exact **expected-sensitivity bread** $`m = \mathbb{E}[\psi_c(r) r]`$ without numerical summation or finite differences? Because the Negative Binomial PMF satisfies the discrete recurrence $`(y + 1) P(Y = y + 1) = \mu \frac{1 + \phi y}{1 + \phi \mu} P(Y = y)`$, the discrete Stein sum telescopes cleanly onto the two integer clipping boundaries $`k_1 = \lceil \mu - c\sqrt{V}\rceil \mathbf{1}_{\mu - c\sqrt{V} > 0} - 1`$ and $`k_2 = \lfloor \mu + c\sqrt{V}\rfloor`$, reducing an infinite expectation to two boundary PMF evaluations $`K_b(k) = (1 + \phi k)\,\text{PMF}_{\text{NB}}(k; \mu, \phi)`$ ($`K_1 = K_b(k_1)`$, $`K_2 = K_b(k_2)`$). With NB CDF $`F_0(k) = P(Y \le k)`$, survival function $`S_0(k) = P(Y > k)`$, $`p_l = F_0(k_1)`$, $`p_u = S_0(k_2)`$, $`p_m = F_0(k_2) - F_0(k_1)`$, and $`t_{2,j} = (1 + \mu(k_j - \mu)/V) K_j`$:

```math
a(\mu,\phi,c) = \mathbb{E}[\psi_c(r)] = c(p_u - p_l) + \frac{\mu}{\sqrt{V}}(K_1 - K_2),
```

```math
r_{2M} = \max(0,\, p_m - t_{2,2} + t_{2,1}), \qquad q_2(\mu,\phi,c) = \mathbb{E}[\psi_c(r)^2] = \mathrm{clip}\!\big(c^2(p_l + p_u) + r_{2M},\, 0,\, \min(1, c^2)\big),
```

```math
m(\mu,\phi,c) = \mathbb{E}[\psi_c(r)\,r] = \mathrm{clip}\!\left(c\,\frac{\mu}{\sqrt{V}}(K_1 + K_2) + r_{2M},\; 0,\; \min(1, c)\right).
```

Exact branches handle the Poisson limit ($`\phi\mu < 10^{-8}`$), $`k_2 = 0`$ low-mean counts, and Gamma/Gaussian continua ($`\mu > 10^8`$). The Fisher-consistent IRLS score and expected-sensitivity bread are:

```math
g_{\beta,g} = \sum_{i=1}^N w_i^{\text{eff}} \frac{\mu_{gi}}{\sqrt{V_{gi}}}\big(\psi_c(r_{gi}) - a_{gi}\big) x_i, \qquad H_g = X^\top \mathrm{diag}\!\left(w_i^{\text{eff}} \frac{\mu_{gi}^2}{V_{gi}} \max(m_{gi}, 10^{-8})\right) X + \lambda I_F,
```

combining Mallows leverage weights ($`h_{w,i} = \sqrt{\tau / h_{ii}}`$ for $`h_{ii} > \tau = \min(0.5, \max(3\,\text{rank}(X)/N, 0.025))`$) and empirical sample quality weights (clipped to $`[0.2, 2.5]`$ before normalising to mean $`1`$). Group dispersions solve the leverage-corrected Huber variance equation $`U(\phi_{gk}) = \sum_{i \in k} \tilde w_i [\psi_{c_i}(r_{gi}/\sqrt{\max(1 - h_{gi}, 0.25)})^2 - q_2(\mu_{gi}, \phi_{gk}; c_i)] = 0`$ with adaptive low-mean cutoff $`c_{\text{eff}}(\mu) = \max(2.5, (2.5 - \mu)/\sqrt{\mu})`$ so pure Poisson counts $`Y \in \{0, 1, 2\}`$ do not diverge to $`\phi = 20`$.

**Zero-arm separation:** Complete or quasi-separation ($`y_{gi} = 0, \mu_{gi} < 10^{-3}, x_i^\top H_g^+ x_i > 12`$, or an empty arm detected by `empty_arm_direction`) automatically triggers a two-stage bounded Jeffreys-penalized Firth Newton refit followed by a constrained profile deviance test ($`c^\top \beta = 0`$) with donor-ICC weighting and a profile SE floor $`\text{se}_{\log_2} \ge |\text{lfc}| / |t|`$.

### 3.2 Full $`(F+K) \times (F+K)`$ Stefanski-Boos Sandwich & Pustejovsky-Tipton CR2
Treating $`\hat\phi_{gk}`$ as fixed underestimates variance when dispersion itself is estimated from noisy groups, because estimation error in $`\hat\phi_{gk}`$ feeds into $`\hat\beta_g`$ through the cross-derivative $`\partial g_{\beta,g} / \partial \phi_{gk}`$. `_sandwich_inputs` assembles the full $`(F+K)\times(F+K)`$ M-estimation stacked bread (including the exact leverage derivative $`\partial h_i / \partial \ln w_j = \delta_{ij} h_i - w_i w_j (x_i^\top H_g^+ x_j)^2`$ and log-EB Jacobian $`\partial \phi^{\text{EB}} / \partial \phi^{\text{raw}}`$), solves the Schur-adjusted contrast direction $`\tilde A^\top \tilde v = c`$, and forms full-matrix Bell-McCaffrey CR2 across $`P`$ clusters with $`H_g^{+1/2}`$ bread inverse square root, whitened contrast $`v_w = H_g^{+1/2} c`$, Stefanski-Boos contrast $`v_{\text{sb}} = H_g^{1/2}\tilde v`$, per-cluster score vector $`g_p`$, and cluster leverage $`S_p = H_g^{+1/2}(X_p^\top W_p X_p) H_g^{+1/2} = Q_p \Lambda_p Q_p^\top`$:

```math
s_p = \sum_{j=1}^F d_{\text{sb},pj} (Q_p^\top v_{\text{sb}})_j (Q_p^\top H_g^{+1/2} g_p)_j, \qquad \mathrm{tr}(K) = \sum_p (a_t^\top b_t - \|b_t\|_2^2),
```

```math
\mathrm{tr}(K^2) = \sum_p (a_t^\top b_t)^2 - 2\sum_p (a_t^\top b_t)\|b_t\|_2^2 + \Big\|\sum_p b_p b_p^\top\Big\|_F^2, \qquad df_{\text{BM}} = \mathrm{clip}\!\left(\frac{\mathrm{tr}(K)^2}{\mathrm{tr}(K^2)},\, 1,\, P - 1\right),
```

where $`d_{\text{sb},pj} = (1 - \lambda_{pj})^{-1/2}`$ on non-unit eigenvalues, $`a_t = (1 - \lambda_p)^{-1/2}(Q_p^\top v_w)`$, $`b_t = \lambda_p a_t`$, and $`b_p = Q_p b_t`$. On small-df regimes ($`\mathrm{median}(df) < 30`$), exact Smyth (2004) digamma/trigamma EB (`smyth_eb_parameters`, default `upward_safe` so $`V_{\text{final}} \ge V_{\text{sand}}`$ with no df boost on clustered fits) or $`\text{GL}(q)`$-invariant `matrix_eb_cr2` (which caps prior df using the effective rank of the averaged cross-gene cluster score Gram matrix so duplicating genes cannot fabricate df) moderates unstable variances, subject to a Poisson variance floor $`V_{\text{final}} \ge \alpha_{\text{floor}} c^\top(X^\top \mathrm{diag}(\mu) X)^+ c`$.

### 3.3 Many-Covariate (`p > 16`) C++20 Orthonormal Partition Schur Complement & Low-Rank Woodbury CR2
When $`F > 16`$ and the design contains a disjoint fixed-effect partition $`J_2`$ ($`p_2 \ge \max(8, \lfloor F/3 \rfloor)`$, $`p_1 = F - p_2 \le 64`$, such as patient or batch fixed effects), `SchurFeDesign` (`native/quickmaffs_schur_fe.hpp`) builds an exact orthonormal basis $`Q = [Q_1, Q_2]`$ with $`Q^\top Q = N I_r`$, $`Q_1^\top Q_2 = 0`$, $`r_1 = \text{rank}(Q_1)`$, and disjoint block indicator sets $`B_b`$ ($`b(i) = -1`$ for reference rows outside $`J_2`$, $`d_b = \gamma_b^2 w_{\text{sum},b} + \lambda`$).

Forming the Schur complement by subtraction $`S = A - B_{\text{off}}^\top D^{-1} B_{\text{off}}`$ suffers catastrophic cancellation when fixed effects explain most of the variance. Instead, `SchurFeWorkspace::factor` writes the exact same algebra as a sum of positive-semidefinite within-block centered outer products:

```math
S = \sum_{b=0}^{p_2 - 1} \sum_{i \in B_b} w_i (q_{1,i} - \bar q_{1,b})(q_{1,i} - \bar q_{1,b})^\top + \sum_{b(i) = -1} w_i q_{1,i} q_{1,i}^\top + \lambda I_{r_1} + \sum_{b: w_{\text{sum},b} > 0} \frac{\lambda w_{\text{sum},b}}{d_b}\,\bar q_{1,b}\bar q_{1,b}^\top.
```

Factoring $`S = L_S L_S^\top`$ costs $`O(r_1^3)`$ instead of $`O(F^3)`$, yielding an exact $`O(r_1)`$ inverse kernel, $`O(N r_1^2)`$ Stefanski-Boos Woodbury solves, and an observation-space dual-Gram CR2 ($`m_p \times m_p`$ instead of $`F \times F`$, certified via a Cauchy-Schwarz minimum-eigenvalue lower bound). Paired with single-pass multi-contrast evaluation (`run_de(..., contrasts=...)`, sharing one GLM fit and CR2 cache across $`Q`$ contrasts), production benchmarks under zero SciPy achieve:

- **TCGA-STAD (`33,511 x 198, F = 181`):** `11.05 s` (`10.38 s` at `n_threads = 12`, **`1,474x` speedup**, `364 MiB` RSS, 13-digit `df_eff = 17.99998049811` parity).
- **ARCHS4 (`40,545 x 1,075, F = 128, Q = 16` contrasts, 648,720 tests):** `258.74 s` (`2.23 GiB` RSS, `2.09x` faster than `limma 4.1.4`, `< 6.1e-12` LFC/SE/p parity).
- **30-donor, 74-contrast clustered cohort (`5,313 x 116, F = 24, P = 30, Q = 74`):** `17.93 s` (`183 MiB` RSS, `182x` faster than sequential single-contrast loops).
- **Sterbenz VIF preflight:** `4.8 to 36.3 ms` (`49x to 132x` faster than $`p`$ separate $`O(N p^2)`$ least-squares solves, i.e., $`O(N p^3)`$ total; self-certified Cholesky for $`\kappa_2(X_c) \le 10^3`$ with exact QR+SVD fallback).

### 3.4 Scale Uncertainty ($`\gamma_{\text{scale}}, \gamma_g^*`$), Pairwise-Hodge Gauge & Asymmetric ASH
- **Dispersion-unbiased size factors (`dispersion_unbiased_size_factors`):** Uses linear arithmetic mean ratios over stable non-extreme genes (eliminating the Jensen $`\mathbb{E}[\ln Y] < \ln\mathbb{E}[Y]`$ dispersion bias of log-geometric medians).
- **Scale propagation & tipping point $`\gamma_g^*`$ (`scale.py`):** Under an unobserved global log2 load shift $`\Lambda \sim \mathcal{N}(\mu_{\text{scale}}, \gamma_{\text{scale}}^2)`$ and effective distance $`d_{\text{eff}} = \max(|\hat\theta_g + \mu_{\text{scale}}| - \tau, 0)`$, QuickMAFFS integrates the exact Student-$`t \otimes`$ Normal tail $`p_{\text{scale},g} = 2\int \phi(z) F_{T,df_g}((\gamma_{\text{scale}} z - d_{\text{eff}})/s_g)\,dz`$ via panelled 48-node Gauss-Legendre quadrature with $`u^4`$ clustering, and root-solves the exact scale-robustness breakpoint $`\gamma_g^*`$ where $`p_{\text{scale}}(\gamma_g^*) = p_{\text{crit}}`$.
- **Two-Stage Pairwise-Hodge & Modal-Ambiguity Guard (`hodge_gauge.py`, inspired by Alexander Tarashansky / OpenEvidence `isocline`, MIT):**
  The intuitive idea is simple: first estimate unchanged-bulk pairwise shifts $`\delta_{ij}`$ across a sparse expander graph of sample pairs using a spike-and-slab NB deviance mixture, then reconcile those pairwise shifts into globally consistent sample offsets via the weighted graph Hodge Laplacian $`\gamma = P_\perp L^+ P_\perp \text{rhs}`$ (accounting for cross-gene correlation via finite-rank-debiased $`G_{\text{eff}}/G`$ and donor kurtosis). In Stage B, contrast-space refinement inspects multi-mode starts and triggers a **Modal-Ambiguity Guard** when an asymmetric DE block approaches ~50% of genes and "unchanged" vs "shifted" modes become genuinely ambiguous (checking Laplace entropy $`A > 0.05`$, between-mode variance share $`B > 0.25`$, mode disagreement $`\ge 0.30`$ nats, Gaussian-core null mass $`\pi_{0,\text{core}} < 0.46`$, competing-block fraction $`\ge 0.36`$ with separation $`\ge 0.30`$ or asymmetry $`\ge 0.36`$, or paired $`\pi_0 < 0.58`$ with competing fraction $`\ge 0.34`$ and separation $`\ge 0.30`$). When ambiguous, large or unsupported shifts are withheld ($`\delta_{\text{safe}} = 0`$) while smaller supported shifts are attenuated, Bernoulli between-mode variance is folded into $`\gamma_{\text{scale,eff}} = \mathrm{hypot}(\gamma_{\text{scale}}, \gamma_{\text{hodge}})`$, and a warning is emitted.
- **Asymmetric Unimodal Adaptive Shrinkage (`asymmetric_ash_shrink`):** Maps exact Student-$`t`$ tails to Normal-equivalent $`s_{\text{eff}} = \max(s, |\hat\beta| / z_{\text{eq}})`$ where $`z_{\text{eq}} = -\Phi^{-1}(P(T_{df} \ge |t|))`$ (using the smooth derivative-matched limit $`s \cdot \exp(\ln\Gamma(\nu/2) - \ln\Gamma((\nu+1)/2) + \frac{1}{2}\ln(\nu/2))`$ when $`z_{\text{eq}} \le 10^{-6}`$, with zero upper cap), fits a $`1 + 2K`$ asymmetric half-normal mixture with a $`+1`$ null pseudocount, and computes truncated-normal posterior moments via a 24-term Laplace continued fraction (`mills_tail_cf`) for stable local false sign rates ($`\text{lfsr}`$) and Stephens $`s`$-values.

### 3.5 Cancer Mode (`plugins/oncology.py`, `plugins/composition.py`)
- **Total-RNA scale offset:** Following Cao et al. (2022), with tumour purity $`\rho_n`$, ploidy $`\Psi_{T,n}`$, and per-copy RNA scale $`r_n`$, $`W_n^\perp = (1 - \rho_n) + \rho_n r_n (\Psi_{T,n}/2)`$ enters the total-sum-scaled (library-size) GLM offset $`\ln L_{\text{lib},n} - \ln W_n^\perp`$.
- **Cis-CNV dosage decomposition:** Per-(gene, sample) DNA dosage $`D_{gn} = ((1-\rho_n)\cdot 2 + \rho_n \max(\text{CN}_{gn}, 0.05))/2`$ enters the per-copy offset via $`\ln\max(D_{gn}, 0.05)`$ (with median centering on uninformed runs so tetraploid copy-neutral tumours do not suffer a spurious `-1.0` log2 shift), cleanly separating `cis_cnv_lfc_log2 = lfc_total - lfc_per_copy`. On synthetic `CN = 6` amplifications, false per-copy dosage calls drop from `50/50` to `0/50` while recovering `50/50` true transcriptional DE (`0/880` null FPs).
- **Batch & stromal guards:** `confined_normal_guard` catches hospital-confined normal biopsies (on TCGA-BRCA: `6/40` batches have normals, Cramer's $`V = 0.4450, p = 2.55 \times 10^{-30}`$); `collinearity_guarded_covariates` + `caliper_propensity_match` (1:1 Hungarian matching within $`0.2\,\text{SD}_{\text{pool}}`$; TCGA-BRCA myofibroblastic CAF [myCAF] signature standardized mean difference `+1.5049 -> +0.0003`) labels every hit as `cell_intrinsic`, `composition_confounded`, `scale_fragile`, `unresolved`, or `not_significant`.

---

## 4. Honest Boundaries

- **Small clean `4 vs 4` bench studies:** Use `edgeR` or `limma-voom`; Huber clipping and CR2 variance guards deliberately trade minor efficiency on textbook homogeneous 4v4 experiments for finite-sample protection on messy cohorts.
- **Unmeasured hypertranscription:** DNA purity and ploidy alone cannot identify per-haploid global hypertranscription (`TmS`). QuickMAFFS therefore keeps `gamma_scale = 0.25` unless `tms` / `rnamp_fold` is actually measured.
- **Tiny targeted panels (`< 30` expressed genes):** Unsupervised Pairwise-Hodge mode identification requires at least 30 testable expressed genes; on tiny panels, supply external `size_factors` or an explicit `gamma_scale > 0`.

---

## 5. Code & Verification Map

- **Core Python & C++20:** [`quickmaffs/huber_nb.py`](../../quickmaffs/huber_nb.py), [`quickmaffs/multicontrast.py`](../../quickmaffs/multicontrast.py), [`quickmaffs/confounding.py`](../../quickmaffs/confounding.py), [`quickmaffs/scale.py`](../../quickmaffs/scale.py), [`quickmaffs/hodge_gauge.py`](../../quickmaffs/hodge_gauge.py), [`quickmaffs/plugins/oncology.py`](../../quickmaffs/plugins/oncology.py), [`quickmaffs/plugins/composition.py`](../../quickmaffs/plugins/composition.py), [`native/quickmaffs_core.cpp`](../../native/quickmaffs_core.cpp), [`native/quickmaffs_schur_fe.hpp`](../../native/quickmaffs_schur_fe.hpp).
- **Zero-SciPy Verification:** `quickmaffs verify` (gates `nb_huber_moments`, `matrix_cr2_*`, `smyth_eb_exact`, `gamma_star_and_scale_monotonicity`, `multicontrast_htz_glq_invariance`, `huber_nnls_scale_invariance`), [`tests/test_v5_pancancer_field_fixes.py`](../../tests/test_v5_pancancer_field_fixes.py), [`tests/test_v513_vif_preflight.py`](../../tests/test_v513_vif_preflight.py), [`tests/test_v11_manifold_and_hodge.py`](../../tests/test_v11_manifold_and_hodge.py).

---
[Method Notes Index](README.md) | Next: [Section 2 (Single-Cell Streaming & Manifold)](02_single_cell_streaming_and_manifold.md)
