# Section 4: Spatial Transcriptomics, CRISPR Perturb-seq, Single-Cell Multiome & Alternative Splicing

> **Audience: For Biostatisticians & Methodologists.**
> For quickstart wrappers, see [Section 4 of the README](../../README.md#4-spatial-perturb-seq-multiome--splicing).
> Navigation: [Prev: Section 3](03_survival_and_longitudinal.md) | [Method Notes Index](README.md) | Next: [Section 5 (Clinical TMT-Plex & MNAR Proteomics)](05_clinical_proteomics.md)

These four modalities look very different biologically, but they share the same core statistical pathology: dense within-unit spatial, cellular, or splice-junction correlation that makes naive spot-, cell-, or junction-level p-values wildly anti-conservative.

---

## 1. Spatial Transcriptomics (`plugins/spatial.py`, `native/quickmaffs_sparse.cpp`)

### What Breaks & What We Tried First That Failed
- **Spot-level pseudoreplication:** Treating 100,000 spatially autocorrelated spots or cells across 10 patients as independent observations inflates null Type-I error by orders of magnitude.
- **Low-landmark Nystrom autocrine leakage and spectral-edge conservatism:** In early ligand-receptor (L-R) niche tests, a low-landmark Nystrom approximation leaked `~0.2005` residual spatial autocrine signal; meanwhile, bounding the unrepresented spectral tail by the raw spectral edge ($`\rho_\perp = 6.793`$, median `7.04` on CosMx) crushed statistical power on large tissue sections. **Fix:** Exact tiled product Rayleigh forms drive autocrine leakage to `< 1e-12` while tightening $`\rho_\perp`$ to `3.090` on CosMx `Lung12_F01`.
- **Optical cell-area bleed lighting up negative-control probes:** In imaging spatial transcriptomics, non-specific optical probe background scales roughly with physical cell area, whereas true transcript counts scale with total mRNA library size. When tumour cells carry `2.5x` the total mRNA and `1.3x` the cell area of neighbouring stroma, a library-only offset leaves area-proportional background unmodelled, turning negative-control probes (`NegPrb`) into spurious compartment hits. In our **synthetic** three-donor CosMx-like benchmark (`20` negative probes, `4` biological markers, `40` biological nulls; `tests/test_v5_spatial_spec081.py`), ignoring cell-area background produced `>= 10/20` negative-probe false positives at Benjamini-Hochberg adjusted partial-conjunction `q_pc_bh <= 0.05`. **Fix:** An exact 1-D profile Poisson MLE over cell-area background drops `NegPrb` false positives to `0/20` across 1-df gradient, 3-df spline, and L-R niche models while preserving `4/4` true markers (`0/40` null bio FPs).
- **Global uniform probe blowups & misleading receipt df footnotes:** A negative-control probe spiking uniformly across *both* tumour and stroma (`2.43M` counts) evaded compartment-enrichment-only checks; and `format_receipt_markdown` previously mislabelled within-section spatial residual degrees of freedom exceeding $`P - 1`$ as empirical-Bayes moderation. **Fix:** `audit_spatial_negative_controls` now flags both compartment-enriched probes and global spikes consuming `>= 0.5%` of a donor's library or exceeding `>= 20x` the median negative-probe count, and spatial receipts explicitly note median per-donor within-section spatial residual df.

### The Mathematics That Worked
1. **Tiled Matern-3/2 Spectral Basis & Permutation-Equivariant Landmarks:** Evaluates $`K_m(i, j) = (1 + \sqrt{3}\,d_{ij}/\ell)\exp(-\sqrt{3}\,d_{ij}/\ell)`$ and exact Frobenius norm $`\|K_m\|_F^2`$ in $`O(B^2)`$ (`B = 512`) upper-triangle tiles without materialising $`N_m \times N_m`$. Exact eigendecomposition runs for $`N_m \le 1500`$ spots per section; above `1500`, Nystrom + QR uses radial-shell farthest-point landmarks with quantized coordinate tie-breaking so results are strictly invariant to arbitrary row permutations ($`\mathfrak{S}_N`$ equivariant) even on regular hexagonal Visium grids.
2. **Nystrom Cross-Covariance Deficit Guard & $`O(q)`$-Covariant Loewner Maximum:** Any low-rank Nystrom basis misses spatial covariance orthogonal to its landmarks. Rather than bounding that entire unrepresented tail by a loose spectral-edge scalar, QuickMAFFS computes the exact full-kernel complement covariance via upper-triangle tiles, projects any positive-semidefinite Nystrom approximation deficit proportionally back onto the retained spectral bands, and combines the conservative band tail matrix $`M`$ with the unbiased complement Rayleigh matrix $`R`$ via the rotation-equivariant ($`O(q)`$-covariant) Loewner maximum $`\frac{1}{2}(M + R + |M - R|)`$. Narrow spectral bands with fewer than 4 residual degrees of freedom are merged without truncating projected signal (`0.0` $`H_1`$ leakage).
3. **Exact 1-D Strictly Concave Optical-Background Profile MLE (`_fit_null_mean_with_background`):** With library proportions $`p_i = s_i / \sum_j s_j`$ and cell-area proportions $`q_i = a_i / \sum_j a_j`$, Karush-Kuhn-Tucker (KKT) homogeneity $`\sum_i (\lambda s_i + b a_i) = Y_{\text{tot}}`$ reduces the 2-variable non-negative Poisson MLE cleanly to a strictly concave 1-D optimisation over mixture weight $`t \in [0, 1]`$ with $`\mu_i(t) = Y_{\text{tot}}((1 - t)p_i + t q_i)`$:

```math
f(t) = \sum_i y_i \ln\big((1 - t)p_i + t q_i\big), \qquad f'(0) = \sum_i y_i\!\left(\frac{q_i}{p_i} - 1\right), \qquad f'(1) = \sum_i y_i\!\left(1 - \frac{p_i}{q_i}\right).
```

Exact KKT boundary checks ($`f'(0) \le 0 \Rightarrow t^* = 0`$; $`f'(1) \ge 0 \Rightarrow t^* = 1`$) plus safeguarded Newton-bisection solve the unique interior optimum to `< 1e-11`.
4. **Directional Donor Partial-Conjunction (`partial_conjunction_donors`):** Following Benjamini & Heller (2008), combines per-donor one-sided p-values requiring replication in at least $`r = \max(2, \lceil 2P/3 \rceil)`$ of $`P`$ donors via $`p_{\text{pc,dir}} = \min(1, 2\min(p_{r/P}^+, p_{r/P}^-))`$, with a bidirectional heterogeneity guard whenever $`2r \le P`$, followed by Benjamini-Hochberg adjustment (`q_pc_bh`) across genes.
5. **Native CSR Multi-Contrast Equilibration:** Before cluster CR2 and Loewner flooring, contrast rows $`C = T_c Q_c`$ are equilibrated via overflow-safe row scaling and two-pass Daniel-Gragg-Kaufman-Stewart modified Gram-Schmidt (DGKS MGS) orthogonalisation, preserving exact invariance under arbitrary row rescaling (`diag(1, 1e-180) * C`).

---

## 2. CRISPR Perturb-seq (`plugins/perturb.py`)

### What Breaks & What We Tried First That Failed
- **Cell-level testing & rogue single-guide off-targets:** In Perturb-seq, the independent biological replicate is the **sgRNA guide** (or donor when guides are donor-nested), not the cell. A single rogue off-target guide with 500 cells easily overwhelms a pooled cell-level test.
- **Unconstrained Poisson Jensen bias at low counts:** When a guide has small total molecule count $`T`$, the log-pseudocount expectation under the exact conditional Binomial distribution $`Y_k \mid T \sim \mathrm{Bin}(T, p_k)`$ bends differently from an unconstrained Poisson expectation because $`Y_k`$ cannot exceed $`T`$. Our initial unconstrained Poisson correction over-corrected single-donor guides. **Fix:** Exact mode-centered Binomial PMF recurrence (`< 1e-15` error, zero `lgamma` calls) for $`T \le 200`$ or expected count $`E < 150`$, transitioning smoothly to a 6th-order central-moment expansion above that.
- **Tukey biweight instability on small arms and single-cell transcriptional bursts:** Redescending Tukey biweight has zero breakdown margin with only 2 guides and jumped discontinuously when a single cell carried a transcriptional burst. **Fix:** Disable M-estimation completely when there are only $`K_T = 2`$ targeting guides; per arm, disable redescending Tukey whenever $`K_a < 3`$ (while still permitting Huber M-estimation on the larger arm when $`K_T \ge 3`$ and $`K_C = 2`$); revert unconverged or burst-violated Tukey fits smoothly to exact dual-bracket 1-D Huber bisection (converging to `< 1e-15` even on flat zero-gradient plateaus); flag single-cell bursts when effective cell count `n_eff_cells < 1.5` with `>= 5` total reads and `>= 2` cells (adding leave-one-cell-out burst variance); and record the honest surviving-guide support count `k_eff = max(sum(in_supp), 1.0)` without artificially bumping support `1` to `2`.
- **Unreplicated `K_T < 2` schema drift & `1e6` sentinels:** Fixed to return the complete output schema with `NaN` SEs, `replicated = False`, and a `UserWarning`.

### The Mathematics That Worked
- **Arm-blind nuisance Poisson GLM:** Fits intercept + donor fixed effects + user covariates $`Z`$ **strictly without** the perturbation indicator, yielding an unbiased depth-weighted log-mean-exp offset before guide-level pseudobulk aggregation.
- **Capped-simplex weights & dual M + raw LOGO off-target flagging:** Guide weights live on a **capped simplex** (summing to 1 within each arm, with each individual guide capped at `min(0.45, 2.0 / K_A)` for $`K_A \ge 3`$ so no mega-guide dominates). Leave-one-guide-out (`LOGO`) collapse is checked under **both** M-estimated and raw unweighted summaries, catching rogue guides even when Tukey biweight already neutralised their influence on the final point estimate.
- **Separate arm-blind vs additive score exports:** Additive `signed_scores` satisfy $`\sum_k s_{k,g} = \hat\Delta_{M,g}`$ identically for `DonorEvidence` and `SPA-CR2`, while exact two-arm guide permutations (`exact_perm_2arm_cr2`) operate on the strictly arm-blind `scores_perm_soa` to preserve exact exchangeability under $`H_0`$.

---

## 3. Single-Cell Multiome (`plugins/multiome.py`)

### What Breaks & What We Tried First That Failed
- **Cell-level cis-linkage pseudoreplication & empty libraries:** Standard peak-gene correlation treats individual cells as independent, generating `87.5%` false positives across donor-replicated multiome cohorts. Retaining zero-depth paired `(donor, cell_state)` units inflated `n_donors` and distorted Bell-McCaffrey `df_bm`. **Fix:** Drop zero-depth paired units *before* normalisation, donor fold assignment, or CR2.
- **Diluting scarce trans-chromosome empirical nulls:** Padding a GC/accessibility stratum containing 1 exact-match trans peak with 99 unmatched peaks (`GC 0.8` vs `0.2`) artificially crushed `p_trans_emp` from `1.0` toward `0.01`. **Fix:** Strictly sample only trans-chromosome peaks from the exact `(gc_quintile, mean_atac_decile)` stratum (`bg_n_used == bg_n_exact_stratum`, returning `NaN` if the stratum is empty).
- **Naive `p_trans_z_cal` sign-shift inflation artifact (caught in blind multiome audit):** Computing `z_cal = (z_obs - bg_z_mean) / pred_scale` *subtracted a negative trans background mean* from a positive null cis `z_obs`, artificially inflating null `RNF135` from `p_cr2 = 0.122, p_trans_emp = 0.970` to `z_cal = +3.94, p_trans_z_cal = 1.50e-4`. **Fix:** A conservative one-sided intersection-union excess subtraction floored at `p_cr2`, where $`B_z`$ is the count of exact-stratum trans peaks used for z-calibration and `pred_scale` combines background SD with finite-sample mean uncertainty:

```math
z_{\text{excess}} = \begin{cases} z_{\text{obs}} - \bar z_{\text{bg}}, & z_{\text{obs}}\bar z_{\text{bg}} > 0 \text{ and } |z_{\text{obs}}| > |\bar z_{\text{bg}}|, \\ 0, & z_{\text{obs}}\bar z_{\text{bg}} > 0 \text{ and } |z_{\text{obs}}| \le |\bar z_{\text{bg}}|, \\ z_{\text{obs}}, & z_{\text{obs}}\bar z_{\text{bg}} \le 0, \end{cases} \qquad p_{\text{trans,z\_cal}} = \max\!\Big(2\,T_{B_z - 1}\big(-|z_{\text{excess}}|/\text{pred\_scale}\big),\; p_{\text{cr2}}\Big).
```

### The Mathematics That Worked
- **Multi-state donor-clustered Robinson DML-CR2:** Batched donor-cross-fitted generalised cross-validated ridge regression (GCV-Ridge) implements Robinson double/debiased machine learning (DML) to orthogonalise both scATAC peaks and scRNA genes against `log_rna_depth`, `log_atac_depth`, `log_atac_rna_ratio`, and cell-state indicators without ever splitting a biological donor across cross-fitting folds (`87.5% -> 0/160` BH FPs).
- **Exact closed-form $`O(U)`$-per-peak donor CR2 & cancellation-free `df_bm`:** Across $`U`$ active `(donor, cell_state)` units, each donor $`d`$'s $`2 \times 2`$ leverage projection matrix $`S_d`$ gives $`\gamma_d = (I_2 - S_d)^{-1/2} e_2`$ analytically in closed form, and isolating the max-norm donor $`d^*`$ cancels $`\|v_{d^*}\|^4`$ cleanly (exact to `< 1e-12` even at extreme leverage `h_max = 0.9999937`).

---

## 4. Alternative Splicing (`plugins/splicing.py`, `junctions.py`, `native/quickmaffs_splicing.cpp`)

### What Breaks & What We Tried First That Failed
- **Wald SE explosion on cryptic 3' splice sites (`SF3B1`):** When every control sample has zero reads on a mutant-specific cryptic 3' splice site (`3'ss`), the log-odds MLE diverges to $`-\infty`$ along the recession-cone boundary of the logit simplex. Standard Wald Beta-Binomial SEs explode under this complete separation, whereas artificial $`|\beta|`$ caps break $`\text{GL}(F)`$ design invariance. **Fix:** Closed-simplex Beta-Binomial profile likelihood ratio test (`bb_profile_lrt`) with exact KKT recession-cone boundary detection (`quickmaffs_bb_ql_boundaries_f64`) and cancellation-free Binet-remainder log-gamma differences (`< 1e-12` C++/Python parity, zero $`|\beta|`$ caps).
- **Multi-junction ($`J_c \ge 3`$) df collapse & single-replicate bursts:** On complex intron clusters containing $`J_c \ge 3`$ competing junctions, naive single-junction HC2 collapsed residual degrees of freedom, whereas naive cluster pooling let a single-replicate outlier burst pass. **Fix:** Cluster-pooled null-weight HC2 (scaling junction weights by cluster size $`J_c^{-1/4}`$ with a cohort heteroscedasticity guard) paired with two complementary outlier guards: an active-support single-junction deviance $`F`$-test ($`p_F < 0.01`$) and an exact flip-symmetric discrete conditional Beta-Binomial / hypergeometric tail guard (`bb_cond_tail_scalar`).
- **Hidden `scipy.sparse.coo_matrix` in `junctions.py` and `cluster_ids` vs `donor_col` naming trap:** Removed the last `scipy` import in `quickmaffs/junctions.py` via pure-NumPy `(cluster_id, sample_col)` sorting + `np.add.reduceat` + `np.add.at` (with explicit validation rejecting negative `max_events`). In `run_splicing_counts`, passing sample-level donor IDs to `cluster_ids` (which denotes intron clusters for `ql_cm`) previously dropped donor clustering silently on `ql_bb`; it now raises an explicit `ValueError` hinting `donor_col="..."` or `(1 | donor)`.

### The Mathematics That Worked
- **Paired-isoform Quasi-NB-Binomial (`QL-BB`) & Quasi-Multinomial (`QL-CM`):** For junction inclusion count $`k`$ out of cluster total $`n`$ with fitted proportion $`p`$ ($`q = 1 - p`$), uses effective dispersion $`\phi_{\text{eff}} = \phi(n - 1)/n`$ with score $`u = (kq - (n-k)p)\,\text{fac}`$ and working weight $`w = npq\,\text{fac}`$ where $`\text{fac} = q/(1+\phi_{\text{eff}}np) + p/(1+\phi_{\text{eff}}nq)`$, reducing identically to exact Binomial deviance when $`\phi = 0`$ (evaluated via 6-point Gauss-Legendre cancellation-free quadrature near $`k \approx np`$).
- **Abundance-Trended Empirical Bayes for `QL-CM`:** Regresses DF-debiased log quasi-dispersion $`y_c = \ln s_c^2 - \psi(\text{df}_c/2) + \ln(\text{df}_c/2)`$ on label-blind cluster read depth $`a_c = \log_2(\overline{N}_c + 1)`$ via clamped natural cubic splines (Huber IRLS + BFGS fallback + optional monotone Pool-Adjacent-Violators isotonic regression, PAVA), exact $`O(n k_{\text{sp}}^2)`$ frozen-smoother residual df, and heterogeneous-DF Winsorised log-$`F`$ moment matching (`32`-pt Gauss-Legendre across $`\le 16`$ DF strata).

---

## 5. Honest Boundaries

- **Coarse spatial resolution:** On `55 um` Visium healthy cortex with genuine lack of donor-replicated L-R signal, QuickMAFFS honestly returns `0` BH hits rather than inflating spot-level noise.
- **Unreplicated Perturb-seq (`K_T < 2`):** One sgRNA per gene cannot distinguish on-target biology from off-target guide effects; QuickMAFFS neutralises `K_T < 2` cleanly (`replicated=False, se=NaN`).
- **Multiome exact permutations with confounders:** Exact donor permutation is mathematically valid only under unconfounded exchangeability; when covariates $`W`$ are active, `p_exact = NaN` while `p_cr2` and `p_spa` remain valid.
- **Large-$`N`$ `ql_bb` donor evidence:** For $`N > 2,000`$ samples, set `return_donor_evidence = False` on genome-wide `ql_bb` scans and generate per-event receipts on candidate hits.

---

## 6. Code & Verification Map

- **Core Python & C++20:** [`quickmaffs/plugins/spatial.py`](../../quickmaffs/plugins/spatial.py), [`quickmaffs/plugins/perturb.py`](../../quickmaffs/plugins/perturb.py), [`quickmaffs/plugins/multiome.py`](../../quickmaffs/plugins/multiome.py), [`quickmaffs/plugins/splicing.py`](../../quickmaffs/plugins/splicing.py), [`quickmaffs/junctions.py`](../../quickmaffs/junctions.py), [`native/quickmaffs_sparse.cpp`](../../native/quickmaffs_sparse.cpp), [`native/quickmaffs_splicing.cpp`](../../native/quickmaffs_splicing.cpp).
- **Zero-SciPy Verification:** [`audits/verify_receipt_03_splicing.py`](../../audits/verify_receipt_03_splicing.py), [`audits/verify_receipt_05_spatial.py`](../../audits/verify_receipt_05_spatial.py), [`audits/verify_receipt_07_spatial_lr.py`](../../audits/verify_receipt_07_spatial_lr.py), [`audits/verify_receipt_08_perturb_causal.py`](../../audits/verify_receipt_08_perturb_causal.py), [`audits/verify_receipt_09_spatial_v5.py`](../../audits/verify_receipt_09_spatial_v5.py), [`audits/verify_receipt_10_multiome_v5.py`](../../audits/verify_receipt_10_multiome_v5.py).

---
[Prev: Section 3](03_survival_and_longitudinal.md) | [Method Notes Index](README.md) | Next: [Section 5 (Clinical TMT-Plex & MNAR Proteomics)](05_clinical_proteomics.md)
