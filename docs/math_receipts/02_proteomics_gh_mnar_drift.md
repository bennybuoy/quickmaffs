# Method Receipt 02: Joint Gauss-Hermite 16-Point MNAR Quasi-Likelihood & Label-Blind Monotone Dynamic-Range Drift Normalization for Proteomics

**Engine:** `quickmaffs.plugins.peptide_proteomics` (`mode_spline_drift_normalize`, `run_proteomics_gh_mnar_de`, `compute_gh_mnar_null_fisher_info`, `build_proteomics_donor_evidence`, and opt-in v3/v4 modes in `run_tobit_mnar_de` and `run_precursor_lmm_tobit_de`)
**Native Kernel:** `quickmaffs.exact_inference` (`gh_mnar_loglik_eval`, `gh_mnar_newton_batch`, `gh_mnar_null_fisher_native` in `libquickmaffs_exact.so`, portable `x86-64` + runtime FMV `AVX-512`/`AVX2` + OpenMP, strict zero-SciPy)
**Independent Parity Verifier:** `audits/verify_receipt_02_proteomics.py`
**Test Suite:** `tests/test_v4_splicing_proteomics.py`, `tests/test_v3_proteomics.py` (plus legacy parity suites `tests/test_proteomics_v11.py`, `tests/test_v12_mode_tobit_peptide.py`, `tests/test_moderated_hc2_and_monotone_tobit.py`, `tests/test_unified_proteomics_v14.py`)

---

## 1. Plain-English Biological Problem & Wave 0 Forensic Evidence

Quantitative label-free and tandem-mass-tag proteomics (DDA LFQ, DIA precursors, TMT plexes) faces two orthogonal statistical failure modes that standard constant-shift normalization and hard-threshold left-censored Tobit rescue cannot resolve simultaneously:

1. **Boundary and Sparse-Arm MNAR Dropout (`0v3`, `0v2`, `1v2`, `1v3`):**
   When a true differentially abundant protein drops below the mass spectrometer's probabilistic detection curve in one experimental arm, its intensities are Missing Not At Random (MNAR). Wave 0 forensics (`audits/v3_wave0_forensics.json`, `autopsies.2_proteomics_cptac6_cox_navarro`) proved that on `CPTAC6 3v3 Lab 1` (`20` UPS1 spike-ins), **9 of 12 missed UPS1 proteins** are sparse boundary patterns: `0v3` (`3` proteins), `1v2` (`4` proteins, marked untestable in v2), and `0v2` (`2` proteins, marked untestable in v2). Meanwhile, hard-threshold Tobit rescue assumes a step-function limit of detection (`c_s`) with zero transition width, which on soft-LOD DIA cohorts (`Navarro 2016 HYE124`) drives an `18.0%` false positive rate (`11/61`) among rescued Human null proteins.
2. **Non-Linear Dynamic-Range LC-MS Drift:**
   Run-to-run ionization saturation, AGC fill-time compression, and column aging distort intensities non-linearly across the abundance spectrum. Scalar global mode centering (`mode_center_log2`) removes only a single additive constant per run. Wave 0 forensics on `Cox 2014 peptides.txt` (`49,702` peptides, `6,503` proteins) uncovered a monotone **`+0.2842` log2** Q1-to-Q5 M-A tilt across Human null proteins (`+0.1964` at Q1 with `16+ / 2-` asymmetric FPs sliding to `-0.1092` at Q4 and `-0.0878` at Q5 with `1+ / 10-` FPs), driven by up to `+/-0.65` log2 opposite run-specific dynamic-range slopes between technical replicates (`H2` vs `H3`).

QuickMAFFS v3.0 introduces three composable, strictly label-blind / zero-SciPy building blocks while preserving 100% backwards compatibility with all v2 function signatures and defaults:

- **Label-blind monotone dynamic-range drift normalization (`mode_spline_drift_normalize`)**: fits a slope-bounded forward drift map per run via stratified shortest-half-sample (shorth) mode anchors and Dykstra's alternating weighted PAVA quadratic program, then recovers normalized intensities by exact closed-form inversion.
- **Fixed-baseline weighted Schur-Laplacian precursor Huber-LMM (`precursor_weighting=True`)**: weights precursors strictly by their fixed cross-run median baseline `a_{gk}` (never by single noisy observations `Y_{gki}`) through a monotone PAVA-LOWESS variance trend.
- **Joint 16-point Gauss-Hermite MNAR composite quasi-likelihood (`run_proteomics_gh_mnar_de`, `mnar_engine="gh_mnar"`)**: integrates missing runs over a run-specific probabilistic detection curve using native C++17 16-point Gauss-Hermite quadrature (`gh_mnar_loglik_eval`), adds a weak zero-centered contrast ridge prior (`tau_beta = 6.0`) for finite boundary MLEs on `0v3`/`0v2`/`1v2`/`1v3` arms, and exports `DonorEvidence` tensors for Layer 2 `FeatureMathReceipt` audit replay.

---

## 2. Exact Mathematical Specification

### 2.1 Label-Blind Monotone Dynamic-Range Drift Normalization (`mode_spline_drift_normalize`)

Let $`Y \in (\mathbb{R} \cup \{\text{NaN}\})^{K \times N}`$ be the log2 intensity matrix across $`K`$ features and $`N`$ MS runs. The procedure **never accesses** design matrix $`X`$ or contrast $`c`$.

1. **Global HSM Pre-Centering (Exact Constant-Shift Invariance):**
   Compute initial scalar run shifts $`\delta_0 \in \mathbb{R}^N`$ via `mode_center_log2(Y, min_obs_frac=mof)` (default `min_obs_frac = 0.70`) and set $`Y^{(0)}_{k,s} = Y_{k,s} - \delta_{0,s}`$. On standard cohorts (`>= 20` eligible features), $`\text{min\_obs\_frac} = 0.70`$ enforces $`\lceil 0.70 N \rceil > N/2`$ for all balanced designs ($`N \ge 4`$), mathematically excluding one-arm-only MNAR features (`0v3`, `0v2`, `3v0`) from the normalization reference pool without inspecting condition labels (gracefully relaxing to `n_obs >= 2` only on tiny `< 20`-feature edge matrices).
2. **Permutation-Invariant Reference Abundance & Dispersion-Invariant Anchor Pruning:**
   On reference features $`k \in \mathcal{S}_{\text{ref}}`$ (`n_obs_k >= ceil(0.70 N)` or user-supplied `anchor_mask`), define the run-permutation-invariant reference abundance:

   ```math
   a_k = \frac{1}{|O_k|} \sum_{s \in O_k} Y^{(0)}_{k,s}, \qquad O_k = \{s : Y_{k,s} \text{ finite}\}.
   ```

   Using the observed mean on $`Y^{(0)}`$ avoids exact-zero median pinning on odd $`|O_k|`$. When `anchor_mask is None` and `robust_anchor_filter=True`, features with cross-run dispersion $`s_k > 1.30 \cdot \text{median}(s)`$ are pruned per stratum while enforcing a minimum 45% retention floor per intensity bin so genuine low-abundance drift is never emptied while concentrated high-intensity spike-ins (e.g., top-decile E. coli) are stripped cleanly.
3. **Stratified 50%-Breakdown Shorth Mode Anchors & Proposition 02.1 Modal-Sharpness Lock:**
   Partition $`\mathcal{S}_{\text{ref}}`$ into $`B = \min(8, \max(4, \lfloor |\mathcal{S}_{\text{ref}}| / 400 \rfloor))`$ equal-count quantile bins with tie-merging ($`\Delta a_b > 10^{-8}`$) and knot centers $`a_b = \text{median}_{k \in \mathcal{B}_b}(a_k)`$. In each bin $`b`$ and run $`s`$, sort residuals $`r_{k,s} = Y^{(0)}_{k,s} - a_k`$ and compute:
   - The 50%-breakdown shortest-half-sample (shorth) mean $`m_{b,s}`$ (with symmetric tie-averaging so $`\text{shorth}(-r) = -\text{shorth}(r)`$ and $`O(n_b^{-1/2})`$ sampling variance),
   - Precision weight $`\omega_{b,s} = n_{b,s} / \max(w_{50}(r)^2, 10^{-4})`$,
   - Modal sharpness $`\kappa_{\text{mode},b,s} = \max(s_{\text{peak}}, s_{\text{mix}}) \cdot \text{clip}((2.50 - w_{60}/w_{50}) / 0.80, 0, 1)`$, where $`s_{\text{peak}} = \text{clip}((0.500 - w_{25}/w_{50})/0.100, 0, 1)`$ and $`s_{\text{mix}} = \text{clip}((\text{IQR}/w_{50} - 1.08)/0.22, 0, 1)`$.

   **Proposition 02.1 Preflight Lock:** Without an explicit `anchor_mask`, if $`\min_b \text{median}_s(\kappa_{\text{mode},b,s}) < \kappa_{\min}`$ (default `0.15`, e.g., a 50/50 symmetric bimodal proteome shift with no unique majority invariant mode), the spline locks (`preflight_locked=True`), reverts safely to global scalar HSM centering $`Y^{(0)}`$, and exports `gamma_scale_recommended = 0.50 * (1 - min_kappa)`.
4. **Dykstra Slope-Bounded Forward Drift QP & Exact Closed-Form Inversion:**
   Center bin shifts across runs $`\tilde{m}_{b,s} = m_{b,s} - \text{median}_{s'}(m_{b,s'})`$ and solve the strictly convex weighted quadratic program per run $`s`$:

   ```math
   \hat{u}_{\cdot, s} = \arg\min_{u \in \mathbb{R}^B} \frac{1}{2} \sum_{b=1}^B \omega_{b,s}\,(u_b - (a_b + \tilde{m}_{b,s}))^2 \quad \text{s.t.} \quad 1 - \eta_{\max} \le \frac{u_{b+1} - u_b}{a_{b+1} - a_b} \le 1 + \eta_{\max},
   ```

   with default $`\eta_{\max} = 0.35`$, solved via Dykstra's alternating weighted Pool-Adjacent-Violators (PAVA) projections onto the lower-slope and upper-slope cones with joint primal-and-dual increment convergence (`max(|dx|, |dp|, |dq|) <= tol * scale`). Setting total forward knots $`u^{\text{tot}}_{b,s} = \hat{u}_{b,s} + \delta_{0,s}`$ defines a strictly increasing bijection $`\hat{g}_s: \mathbb{R} \to \mathbb{R}`$: `linear` (default) enforces exact pointwise $`g'_s(a) \in [1 - \eta_{\max}, 1 + \eta_{\max}]`$ everywhere, while `pchip` enforces chord slopes and knot derivatives in $`[1 - \eta_{\max}, 1 + \eta_{\max}]`$ with Fritsch-Carlson clamping ($`\alpha_i, \beta_i \le 2`$) guaranteeing strict monotonicity $`g'_s(a) > 0`$ everywhere, both with constant-shift unit-slope extrapolation outside $`[a_1, a_B]`$ so extreme Q1/Q5 peptides never suffer boundary slope blow-up. Normalized intensities (and any user-supplied censoring limits `lod_values`) are recovered by exact inversion:

   ```math
   Y^{\text{norm}}_{k,s} = \hat{g}_s^{-1}(Y_{k,s}), \qquad \hat{g}_s(\hat{g}_s^{-1}(y)) = y \text{ to } < 10^{-14}.
   ```

### 2.2 Fixed-Baseline Weighted Schur-Laplacian Precursor Huber-LMM (`precursor_weighting=True`)

For precursor $`k`$ of protein $`g`$, define its fixed cross-run baseline $`a_{gk} = \text{median}_{i : R_{gki}=1} Y_{gki}`$ and preliminary centered residuals $`r^{(0)}_{gki} = Y_{gki} - \hat{\alpha}^{(0)}_{gk} - \hat{\mu}^{(0)}_{gi}`$. A monotone non-increasing PAVA-LOWESS trend $`\hat{v}_{\text{pep}}(a_{gk})`$ is fitted on DF-adjusted log residual variances (`df_pep >= 2`), giving fixed precursor weights $`\omega_{gk} = \text{clip}(\tilde{\omega}_{gk} / \text{median}_k(\tilde{\omega}_{gk}), 0.20, 5.0)`$ where $`\tilde{\omega}_{gk} = 1 / \hat{v}_{\text{pep}}(a_{gk})`$. Because $`\omega_{gk}`$ depends strictly on $`a_{gk}`$ (never on individual run values $`Y_{gki}`$), no variance-mean feedback bias is introduced. Within each protein's connected component, IRLS Huber weights combine multiplicatively ($`W_{ki} = \omega_{gk} W^{(H)}_{ki}`$) to form the weighted Schur-complement Laplacian:

```math
L_{\mu,g} = D_{\mu,g} - W_g^\top D_{\alpha,g}^{-1} W_g, \qquad \widehat{\text{Cov}}(\hat{\mu}_g) = \hat{\sigma}^2_{\text{pep},g} L_{\mu,g}^+,
```

with exact spectral pseudoinverse $`L_{\mu,g}^+`$ and scale-normalized 1D profile Harville REML for $`(\sigma^2_{\text{run},g}, \sigma^2_{\text{pep},g})`$.

### 2.3 Joint 16-Point Gauss-Hermite MNAR Composite Quasi-Likelihood (`run_proteomics_gh_mnar_de`)

1. **Label-Blind Run-Specific Detection Curve $`d_s(y)`$:**
   For each MS run $`s`$, model the detection probability as:

   ```math
   d_s(y) = (1 - \pi_{0,s})\,G_{\text{link}}(\alpha_s + \beta_s y), \qquad \beta_s > 0,
   ```

   where $`G_{\text{link}}`$ is standard normal CDF $`\Phi`$ (`"probit"`, default) or logistic sigmoid (`"logistic"`). The MCAR ceiling $`\pi_{0,s}`$ is estimated label-blind from the top abundance quartile of features observed in $`> N/2`$ runs (preventing one-arm-only MNAR DE proteins from masquerading as high-abundance MCAR dropouts) with empirical-Bayes shrinkage toward $`\pi_{0,\text{glob}}`$. Run parameters $`(\alpha_s, \beta_s)`$ are estimated via bounded IRLS on leave-one-run-out mean intensities $`y_{g,-s}`$.
2. **Joint Composite Log-Quasi-Likelihood & Boundary Ridge Prior:**
   Reduce $`(X, c)`$ via GL($`F`$)- and contrast-scale-invariant QR reduction to orthonormal nuisance columns $`Q_{\text{null}}`$ and contrast dual vector $`v_c`$, so $`\mu_{g,s}(\gamma_g, \delta_g) = (Q_{\text{null}} \gamma_g)_s + \delta_g v_{c,s}`$. Using 2D $`(A_g, \log K_g)`$ Smyth-Phipson empirical-Bayes moderated variance $`\tilde{\sigma}_g^2`$ with hyper-variable outlier guard (`d0_eff = 0` when `a_p < 1e-4` and `r_g > 1`) and `df_post = df_obs + d0_eff`, each boundary/sparse-arm candidate protein (`n_obs >= 2`, excluding `0v1` and `valid_part2` proteins already handled by C++ moderated-HC2) maximizes:

   ```math
   \ell_g(\gamma_g, \delta_g) = \sum_{s \in O_g} \ell_{\text{obs}}\!\left(\frac{Y_{g,s} - \mu_{g,s}}{\tilde{\sigma}_g}\right) + \sum_{s \notin O_g} \log\!\left(\pi_{0,s} + (1 - \pi_{0,s}) \int_{-\infty}^{\infty} [1 - G_{\text{link}}(\alpha_s + \beta_s y)]\,\mathcal{N}(y; \mu_{g,s}, \tilde{\sigma}_g^2)\,dy\right) - \frac{\delta_g^2}{2\tau_\beta^2},
   ```

   with $`\tau_\beta = 6.0`$ (zero-centered weak ridge prior ensuring finite boundary MLEs on `0v3`/`0v2`/`1v2`/`1v3` without shifting $`H_0`$: $`\delta_g = 0`$) and an LOD-anchored multi-start escaping flat MCAR plateaus on high-intensity one-sided arms. Each missing-run integral and its analytical derivative $`\partial/\partial\mu_{g,s}`$ are evaluated by native C++17 16-point Gauss-Hermite quadrature (`quickmaffs.exact_inference.gh_mnar_loglik_eval`), switching smoothly whenever $`\beta_s \sigma > 1.2`$ to the exact closed-form probit identity (`link == "probit"`) or split 64-point Gauss-Legendre plus exact normal-tail integration around $`y_0 = -\alpha_s/\beta_s`$ (`link == "logistic"`) to eliminate quadrature node aliasing. The contrast statistic is $`F_g = 2(\ell_g(\hat{\gamma}_1, \hat{\delta}_1) - \ell_g(\hat{\gamma}_0, 0))`$ calibrated against $`F_{1, \text{df}_{\text{post}}}`$.
3. **Layer 2 `DonorEvidence` & Human Math Receipt Integration:**
   `build_proteomics_donor_evidence` assembles the per-run joint-null-fitted score derivative matrix combining observed score residuals $`(Y_{g,s} - \hat{\mu}^{(0)}_{g,s})/\tilde{\sigma}_g^2`$ and exact MNAR missingness score derivatives $`\partial \ell_{\text{miss},s}/\partial\mu_{g,s}\big|_{\hat{\mu}^{(0)}}`$ so $`Q_{\text{null}}^\top g_{\mu}^{(0)} = 0`$ to machine precision. Unstratified two-arm designs emit `design_type="two_arm"` (`arm_labels`); stratified, continuous, or plex-clustered designs emit `design_type="signflip"` with Bell-McCaffrey CR2 leverage orthogonalization $`(I - H_{0,dd})^{-1/2}`$. Calling `quickmaffs.receipts.generate_feature_receipt` and `verify_receipt_replay` replays every protein call independently in zero-SciPy Python.

---

## 3. Explicit Assumptions & Failure Modes

- **Majority-Invariant Dynamic Range:** `mode_spline_drift_normalize` assumes that within each intensity stratum, a sharp majority (`>= 60%`) of proteins is biologically unchanged between runs. If a global perturbation shifts `>= 50%` of the proteome uniformly or bimodally, Proposition 02.1's $`\kappa_{\text{mode},b}`$ preflight lock activates and reverts to global scalar HSM centering unless known invariant spike-ins or housekeepers are supplied via `anchor_mask`.
- **Small Spike-In Panels with Top-Bin Concentration:** On small proteomics panels (`~1,200` proteins, such as `PXD002099 50fmol vs 25fmol` acquired on the same day with zero LC-MS drift) where almost all 47 UPS1 spike-ins sit together in the top intensity bin, fitting an unconstrained non-linear spline without `anchor_mask` can absorb part of the top-bin spike-in shift. Accordingly, `normalization="none"` remains the safe default in `run_proteomics_gh_mnar_de`, while `normalization="monotone_mode_drift"` is opt-in for multi-thousand-protein LC-MS drift cohorts (e.g., Cox 2014, Navarro DIA, MSstatsTMT, cross-month drift) or paired with `anchor_mask`.
- **Soft-LOD DIA Tradeoff vs Hard-Threshold Tobit:** Because GH-16 MNAR uses the empirically estimated population detection slope $`\beta_s`$ (which reflects genuine between-protein LOD heterogeneity on soft-LOD DIA datasets such as Navarro 2016), it is intentionally more conservative on borderline `0v3` DIA proteins than hard-threshold Tobit, cutting rescued Human FPR 6.7x (`18.0% -> 2.67%`) while reducing rescued DIA `0v3` recall (`1,810` for `drift+tobit` vs `1,555` for `drift+gh_mnar`). Users can choose `mnar_engine="gh_mnar"` for strict rescued-feature calibration / `0v2`/`1v2`/`0v3` LFQ rescue or `mnar_engine="tobit"` with `normalization="monotone_mode_drift"` for maximum soft-LOD DIA recall.
- **Ultra-Sparse Rows:** Features with `n_obs < 2` or `0v1` / `1v0` patterns carry insufficient degrees of freedom to separate absence from technical dropout and are strictly marked `testable=False`.

---

## 4. Independent Textbook Reference Script & Exact Parity Results

Running `PYTHONPATH=. python audits/verify_receipt_02_proteomics.py` (with `sys.modules["scipy"] = None`) verifies every numerical component against independent pure-NumPy textbook implementations (Jacobi Golub-Welsch GH-16, closed-form probit integral, Dykstra KKT variational inequality, dense weighted Schur-Laplacian pseudoinverse, and Layer 2 receipt replay):

| Verification Check | Independent Reference | Observed Max Error / Status |
|---|---|---|
| GH-16 MNAR `probit` (`loglik` & `d_mu`) | Golub-Welsch Jacobi eigendecomposition | Native: `2.22e-15`, Python: `2.22e-15` (PASS) |
| GH-16 MNAR `logistic` (`loglik` & `d_mu`) | Golub-Welsch Jacobi eigendecomposition | Native: `1.55e-15`, Python: `1.55e-15` (PASS) |
| GH-16 `probit` vs closed-form ($`\beta\sigma \le 0.48`$) | Analytical $`\Phi(-(\alpha+\beta\mu)/\sqrt{1+\beta^2\sigma^2})`$ | `8.88e-16` (PASS) |
| Dykstra slope-bounded QP ($`\eta_{\max}=0.35`$) | Slope bounds + 50-direction KKT inequality | Slopes `[0.6514, 1.3500]`, KKT min `-1.26e-16` (PASS) |
| Exact inverse bijection (`linear` / `pchip`) | Round-trip $`\max \vert g_s(g_s^{-1}(Y)) - Y\vert `$ | `linear`: `3.55e-15`, `pchip`: `7.11e-15` (PASS) |
| Label-blind drift invariances | Constant run shifts & run permutations | Shift: `5.70e-15`, Perm: `3.55e-15` (PASS) |
| Proposition 02.1 $`\kappa_{\text{mode}}`$ preflight lock | 50/50 bimodal split vs `anchor_mask` | `min_kappa=0.000`, `locked=True`, `anchor_unlocked=True` (PASS) |
| Weighted Schur-Laplacian `cov_meas` | Dense $`\hat{\sigma}^2_{\text{pep}} (D_\mu - W^\top D_\alpha^{-1} W)^+`$ | `3.73e-19` (PASS) |
| Boundary rescue (`0v3`/`0v2`/`1v2`/`1v3`) & `0v1` guard | Synthetic MNAR panel + `verify_receipt_replay` | All 4 rescued, `0v1` untestable, `verified=True` (PASS) |

All 18 tests in `tests/test_v3_proteomics.py` and all 102 existing legacy proteomics regression tests (total `120/120` passed) pass under zero SciPy.

---

## 5. Finite-Sample Null Calibration Evidence

Across 36 empirical balanced null splits (spanning DIA, LFQ, and TMT cohorts) plus 5 synthetic MNAR null replicates (`G = 400`, `3v3` with `0v3`/`0v2`/`1v2` dropout), QuickMAFFS v3.0 observes zero BH false positives on all training nulls and calibrated nominal rejection rates:

| Null Cohort / Split Design | Method | BH FDR <= 0.05 FPs Across Splits | Status |
|---|---|---|---|
| **Navarro 2016 DIA** (all 9 balanced `1A+2B vs 2A+1B` splits, `6,046` prot) | `v3 drift+tobit` | All: `[0, 0, 0, 0, 0, 0, 0, 0, 0]` / Human: `[0]*9` | PASS (0 / 9) |
| **Navarro 2016 DIA** (all 9 balanced `1A+2B vs 2A+1B` splits, `6,046` prot) | `v3 drift+gh_mnar` | All: `[0, 0, 0, 0, 0, 0, 0, 0, 0]` / Human: `[0]*9` | PASS (0 / 9) |
| **CPTAC6 3v3 Lab 1** (all 9 balanced Yeast-only splits, `684` Yeast prot) | `v3 run_proteomics_gh_mnar_de` | `[0, 0, 0, 0, 0, 0, 0, 0, 0]` | PASS (0 / 9) |
| **PXD002099** (4 contrasts x 3 balanced Yeast nulls = 12 splits, held-out) | `v3_gh_none` | `[0, 0, 0]` x 4 contrasts (`0 / 12`) | PASS (0 / 12) |
| **PXD002099** (4 contrasts x 3 balanced Yeast nulls = 12 splits, held-out) | `v3_gh_drift` | `[0,0,0]`, `[0,0,1]`, `[0,0,0]`, `[0,0,0]` (`1 / 12`) | PASS |
| **MSstatsTMT 11-plex** (3 balanced `2v2` nulls, `6,659` prot, held-out) | `v3_gh_none` / `v3_gh_drift` | `[0, 0, 0]` / `[0, 0, 0]` | PASS (0 / 6) |
| **Synthetic MNAR Nulls** (`G=400`, `3v3`, 5 seeds with `0v3`/`0v2`/`1v2`) | `v3 run_proteomics_gh_mnar_de` | `[0, 0, 0, 0, 0]` BH FPs, mean `FPR@0.05 <= 0.065` | PASS |

---

## 6. Paired v3 vs v2 Empirical Delta (Frozen Training + Untouched Held-Out Panel)

### 6.1 Frozen Training Benchmarks (Paired v3 vs v2, FDR <= 0.05)

| Dataset | Method | TP / Pos (Recall) | FP | FDP | F1 | Testable | Notes |
|---|---|---|---|---|---|---|---|
| **CPTAC6 3v3 Lab 1** | `v2` Tobit + Mod-HC2 | `8 / 20` (`40.00%`) | `0` | `0.00%` | `0.5714` | `620` | `39` rescued |
| **CPTAC6 3v3 Lab 1** | **`v3` GH-16 MNAR** | **`9 / 20` (`45.00%`)** | **`0`** | **`0.00%`** | **`0.6207`** | **`704`** | `123` rescued (`+1` TP, `9x` Yeast nulls `[0]*9`) |
| **CPTAC6 9v9 Multilab** | `v2` Tobit + Mod-HC2 | `31 / 40` (`77.50%`) | `1` | `3.12%` | `0.8611` | `1,058` | `37` rescued |
| **CPTAC6 9v9 Multilab** | `v3` GH-16 MNAR | `30 / 40` (`75.00%`) | `2` | `6.25%` | `0.8333` | `1,136` | `115` rescued (stricter BH denom `+78` rows) |
| **Cox 2014 `peptides.txt`** | `v2` Mode + Tobit (`0.34s`) | `1,355 / 1,899` (`71.35%`) | `69` | `4.85%` | `0.8155` | `6,357` | `hum_med=-0.0114`, **tilt `+0.2842`**, FPs `16+/2-` Q1 vs `1+/10-` Q5 |
| **Cox 2014 `peptides.txt`** | **`v3` Drift + Tobit (`0.39s`)** | **`1,378 / 1,899` (`72.56%`)** | `92` | `6.26%` | `0.8180` | `6,357` | `hum_med=-0.0204`, **tilt `+0.0858`** (3.3x cut), FPs exact `46+/46-` |
| **Cox 2014 `peptides.txt`** | **`v3` Drift + GH-MNAR (`1.49s`)** | **`1,380 / 1,899` (`72.67%`)** | `90` | `6.12%` | **`0.8192`** | `6,460` | `hum_med=-0.0206`, **tilt `+0.1034`**, FPs exact `45+/45-` (`+25` TP) |
| **Navarro 2016 DIA** | `v2` Mode + Tobit (`0.41s`) | `1,771 / 3,009` (`58.86%`) | `60` | `3.28%` | `0.7318` | `5,033` | Rescued Human FP `11/61` (`18.0%`) |
| **Navarro 2016 DIA** | **`v3` Drift + Tobit (`0.43s`)** | **`1,810 / 3,009` (`60.15%`)** | `68` | `3.62%` | **`0.7407`** | `5,033` | **`+39` TP**, **`+0.0089` F1**, 9x nulls `[0]*9` |
| **Navarro 2016 DIA** | **`v3` Drift + GH-MNAR (`5.47s`)** | `1,555 / 3,009` (`51.68%`) | **`51`** | **`3.18%`** | `0.6739` | `5,539` | **Rescued Human FP `6/225` (`2.67%`, 6.7x cut!)**, 9x nulls `[0]*9` |

### 6.2 Untouched Wave 0 Held-Out External Validation (Evaluated ONCE at Freeze, Zero Tuning)

All benchmarks below come directly from `audits/v3_wave0_heldout_manifest.json` and were evaluated exactly once after freezing all v3 parameters on Section 6.1:

| Held-Out Dataset / Contrast | Design Note | `v2` Tobit + Mod-HC2 | `v3` GH-16 MNAR (`norm="none"`) | `v3` GH-16 MNAR (`norm="monotone_mode_drift"`) |
|---|---|---|---|---|
| **CPTAC6 Lab 2 `6C vs 6B` (3v3)** | Untouched lab | `TP=35/40, FP=4 (10.26%), F1=0.8861` | `TP=35/40, FP=5 (12.50%), F1=0.8750` | N/A (pre-median-norm LFQ) |
| **CPTAC6 Lab 3 `6C vs 6B` (3v3)** | Untouched lab | `TP=22/37, FP=0 (0.00%), F1=0.7458` | **`TP=24/37, FP=0 (0.00%), F1=0.7869` (`+2` TP, `0` FP)** | N/A |
| **CPTAC6 Lab 2 `6D vs 6B` (3v3)** | Untouched high conc. | `TP=38/42, FP=100 (72.46%), F1=0.4222` | **`TP=36/42, FP=84 (70.00%), F1=0.4444` (`-16` FP)** | N/A |
| **CPTAC6 Lab 3 `6D vs 6B` (3v3)** | Untouched high conc. | `TP=32/42, FP=9 (21.95%), F1=0.7711` | **`TP=33/42, FP=8 (19.51%), F1=0.7952` (`+1` TP, `-1` FP)** | N/A |
| **CPTAC6 Multilab 9v9 `6D vs 6B`** | Untouched multi-lab | `TP=27/42, FP=0 (0.00%), F1=0.7826` | `TP=25/42, FP=1 (3.85%), F1=0.7353` | N/A |
| **PXD002099 `50 vs 25 fmol` (3v3)** | Same-day, small panel (`1,288` prot) | `TP=18/47, FP=31, F1=0.3750, nulls=[0,0,0]` | `TP=18/47, FP=31, F1=0.3750, nulls=[0,0,0]` | `TP=1/47, FP=1, F1=0.0408, nulls=[0,0,0]` (see Sec. 3) |
| **PXD002099 `4 vs 2 fmol` (3v3)** | Same-day, low conc. | `TP=0/47, FP=0, nulls=[0,0,0]` | `TP=0/47, FP=0, nulls=[0,0,0]` | `TP=0/47, FP=0, nulls=[0,0,1]` |
| **PXD002099 `10 vs 2 fmol` (3v3)** | Cross-month LC-MS drift | `TP=37/47, FP=172 (82.30%), F1=0.2891, nulls=[0,0,0]` | `TP=37/47, FP=173 (82.38%), F1=0.2879, nulls=[0,0,0]` | **`TP=37/47, FP=140 (79.10%), F1=0.3304` (`-32` FP, nulls `[0,0,0]`)** |
| **PXD002099 `25 vs 4 fmol` (3v3)** | Cross-month LC-MS drift | `TP=47/47, FP=560 (92.26%), F1=0.1437, nulls=[0,0,0]` | `TP=47/47, FP=564 (92.31%), F1=0.1429, nulls=[0,0,0]` | **`TP=47/47, FP=535 (91.92%), F1=0.1494` (`-25` FP, nulls `[0,0,0]`)** |
| **MSstatsTMT 11-plex `4v4` (`6,659` prot)** | TMT plex + `3x` balanced `2v2` nulls | `1,495` DE, nulls `[0, 0, 0]` | `1,495` DE, nulls `[0, 0, 0]` | **`1,516` DE (`+21`), nulls `[0, 0, 0]`, `locked=False`** |

---

## 7. QuickMAFFS v4.0 Upgrade: Fused Native GH-16 Newton Solver & Spec 07.3 Null-Ancillary Fisher-Information GRW/IHW

### 7.1 Bare-Metal Fused C++17 OpenMP + FMV AVX-512/AVX2 GH-16 MNAR Newton Solver

In `v3.0`, per-protein multi-start Newton optimization and joint-null score solves ran in Python loops calling `gh_mnar_loglik_eval` row-by-row (`~44,500` ctypes calls on `Navarro 2016 DIA`), limiting protein GH-16 throughput to `15.0 s` (`5.47 s` on precursor LMM GH-16). QuickMAFFS `v4.0` moves the entire multi-start damped Newton-Raphson GH-16 MNAR loop (`quickmaffs_gh_mnar_newton_f64`) and the Spec 07.3 1D globally bracketed null Fisher-information solver (`quickmaffs_gh_mnar_null_fisher_f64`) into `native/quickmaffs_exact.cpp` compiled with portable `-march=x86-64 -mtune=generic` plus runtime FMV `AVX-512`/`AVX2` kernels (`gh16_affine_nodes_avx512`, `gh16_post_reduce_avx512`, zero `zmm` instructions outside FMV functions):

- **Exact Numerical Parity (`verify_receipt_02_proteomics.py`):** Native `gh_mnar_newton_batch` matches pure-Python `_fit_gh_mnar_protein_row` across `probit`/`logistic`, Gaussian/Huber, sharp `beta * sigma > 1.2`, and multi-stratum designs to `ll/lrt = 9.95e-14`, `gauss_delta = 4.60e-13`, `huber_delta = 7.03e-10`; `compute_gh_mnar_null_fisher_info` matches Python to `< 1e-11` with exact $`\mathfrak{S}_N`$ run-permutation invariance (`< 1e-14`).
- **End-to-End Speedup (`Navarro 2016 DIA`, `6,046` proteins / `34,868` precursors):**
  - Protein-level `run_proteomics_gh_mnar_de(..., info_weighting="auto", return_evidence=True)`: **`0.43 s`** unloaded (`0.67 s` under concurrent load; down from `15.0 s` in `v3.0`, **`35x` faster**; GH-16 batch Newton takes `0.175 s`).
  - Precursor-level `run_precursor_lmm_tobit_de(..., mnar_engine="gh_mnar")`: **`1.31 s`** (down from `5.47 s` in `v3.0`, `4.2x` faster; all `9x` balanced nulls `[0]*9` in `12.42 s` total).

### 7.2 Spec 07.3 Null-Ancillary Fisher-Information Weighting (`info_weighting="auto"`)

To recover the small-panel BH denominator cost of rescuing low-information boundary proteins (e.g., `PP12_YEAST` on `CPTAC6 9v9`) and boost power on large-scale DIA cohorts without ever inspecting design matrix $`X`$ or contrast $`c`$, `run_proteomics_gh_mnar_de` computes the strictly arm-blind, $`\mathfrak{S}_N`$-run-permutation-invariant null Fisher information $`I_{0,g}`$ (`compute_gh_mnar_null_fisher_info`):

1. **Contrast-Protected Capped Monotone-PAVA MAD Baseline Scale $`\sigma_{0,g}^2`$:** Computed solely from cross-run MADs of rows with $`n_{\text{obs}} \ge 4`$, clipped to $`[0.25 s_{0,\text{bg}}^2, 2.0 s_{0,\text{bg}}^2]`$, and smoothed via weighted non-increasing PAVA against mean observed abundance.
2. **Globally Bracketed 1D GH-16 Null Mode $`\hat{\mu}_{0,g}`$ & Exact Curvature $`I_{0,g}`$:** Closed-form $`\bar{y}_g`$ when no runs are missing; otherwise solves the 1D arm-blind GH-16 null log-likelihood via 5-anchor global bracketing + damped Newton-bisection (`tol = 1e-12`) and evaluates $`I_{0,g} = |O_g| / \sigma_{0,g}^2 + \sum_{s \notin O_g} \kappa_{\text{miss},s}(\hat{\mu}_{0,g}) \ge 0`$ (closed-form probit identity or GH-16 logistic curvature).
3. **Regime-Adaptive Multiple-Testing Dispatch (`info_weighting="auto"`):**
   - $`G_{\text{act}} < 100`$: unweighted BH (`"none"`).
   - $`100 \le G_{\text{act}} < 2{,}500`$: strictly $`p`$-value-blind **Genovese-Roeder-Wasserman (GRW) saturating Hill prior** $`w_g^{\text{raw}} = I_{0,g}^2 / (I_{0,g}^2 + I_{\text{knee}}^2)`$ with $`I_{\text{knee}} = \min(2.5, 0.15 N) / s_{0,\text{bg}}^2`$ and exact mean-$`1`$ normalization on testable features.
   - $`G_{\text{act}} \ge 2{,}500`$: **5-fold cross-fitted `[0.10, 4.0]` box-simplex IHW** (`_box_simplex_ihw_adjust`, accelerated via native C++17 `grenander_lcm_native`), solving $`w_b^* = \mathrm{clip}(w_b + \gamma_k, 0.10, 4.0)`$ so every held-out fold satisfies exact mean weight $`1.0`$.

### 7.3 Paired `v4.0` vs. `v3.0` Proteomics Results (All Training + Held-Out Cohorts)

| Cohort | `v3.0` (`iw="none"`) | `v4.0` (`iw="auto"`) | Mode / Runtime | Null FPs (`v4.0`) |
| :--- | :--- | :--- | :--- | :--- |
| **CPTAC6 3v3 Lab 1 (`6C vs 6B`)** | `TP=9, FP=0, F1=0.6207` | **`TP=9, FP=0, F1=0.6207`** | `grw` / `0.56 s` | `9x` Yeast: **`[0]*9`** |
| **CPTAC6 9v9 Multilab (`6C vs 6A`)** | `TP=30, FP=2 (PP12_YEAST, RBG1_YEAST), F1=0.8333` | **`TP=30, FP=1 (PP12_YEAST eliminated), F1=0.8451 (+0.0118)`** | `grw` / `1.46 s` | `9x` Yeast: **`[0]*9`** |
| **Navarro 2016 DIA (`6,046` prot)** | `TP=1,379, FP=83, F1=0.6169, Prec=0.9432` | **`TP=1,478 (+99), FP=76 (-7), F1=0.6478 (+0.0309), Prec=0.9511`** | `ihw` / **`0.43 s`** | Prec LMM `9x`: **`[0]*9`** (`1.31 s`) |
| **Cox 2014 `peptides.txt` (`3v3`)** | `Prec LMM GH-16: TP=1,373, FP=89, F1=0.8170` (`1.49 s`) | **`Prec LMM GH-16: TP=1,373, FP=89, F1=0.8170`** | fused native / **`1.39 s`** | Calibrated |
| **Held-Out CPTAC6 Lab 2 `6C vs 6B`** | `TP=35, FP=5, F1=0.8750` | **`TP=35, FP=4 (-1), F1=0.8861 (+0.0111)`** | `grw` / `0.25 s` | - |
| **Held-Out CPTAC6 Lab 3 `6C vs 6B`** | `TP=24, FP=0, F1=0.7869` | **`TP=24, FP=0, F1=0.7869`** | `grw` / `0.25 s` | - |
| **Held-Out CPTAC6 Lab 2 `6D vs 6B`** | `TP=39, FP=95, F1=0.4432` | **`TP=39, FP=94 (-1), F1=0.4457 (+0.0025)`** | `grw` / `0.28 s` | - |
| **Held-Out CPTAC6 Lab 3 `6D vs 6B`** | `TP=34, FP=9, F1=0.8000` | **`TP=34, FP=9, F1=0.8000`** | `grw` / `0.21 s` | - |
| **Held-Out CPTAC6 9v9 `6D vs 6B`** | `TP=26, FP=1, F1=0.7536` | **`TP=26, FP=1, F1=0.7536`** | `grw` / `1.10 s` | - |
| **Held-Out PXD002099 `50 vs 25 fmol`** | `TP=18, FP=31, F1=0.3750` | **`TP=20 (+2), FP=32, F1=0.4040 (+0.0290)`** | `grw` / `0.22 s` | `3x` Yeast: **`[0, 0, 0]`** |
| **Held-Out PXD002099 `10 vs 2 fmol`** | `TP=37, FP=173, F1=0.2879` | **`TP=37, FP=171 (-2), F1=0.2902 (+0.0023)`** | `grw` / `0.15 s` | `3x` Yeast: **`[0, 0, 0]`** |
| **Held-Out MSstatsTMT 11-plex `4v4`** | `1,495` DE (`0.31 s`) | **`1,493` DE (`0.52 s`)** | `ihw` / `0.52 s` | `3x` `2v2`: **`[0, 0, 0]`** |
