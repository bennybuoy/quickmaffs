# Section 5: Clinical TMT-Plex & MNAR Proteomics (and Cross-Modal DML-CR2)

> **Audience: For Biostatisticians & Methodologists.**
> For quickstart wrappers, see [Section 5 of the README](../../README.md#5-clinical-proteomics).
> Navigation: [Prev: Section 4](04_spatial_perturb_multiome_splicing.md) | [Method Notes Index](README.md) | Next: [Section 6 (Exact Randomisation, EL-SPA & Base-R Receipts)](06_exact_randomization_and_base_r_receipts.md)

This note documents the TMT-plex matrix-CR2 engine, the 50%-breakdown tie-floor guard, decoupled working-$`\text{df}_{\text{BM}}`$ `moderated_hc2`, 16-point log-space Gauss-Hermite MNAR quadrature, Dykstra monotone drift QP, $`O(n_d r_0^2)`$ thin-SVD cluster evidence, and our honest boundary against small-$`n`$ precursor-level LFQ/DIA proteomics.

---

## 1. Why Standard Clinical Proteomics Pipelines Break

Clinical mass-spectrometry cohorts (CPTAC TMT-plex cohorts, multi-centre DIA cohorts, paired RNA+protein studies) break standard linear-model pipelines in four specific ways:

1. **TMT-plex correlation under missingness:** Channels sharing a tandem mass tag (TMT) plex share technical noise and block-level dropout. Running unclustered `limma` or unclustered MNAR models across 16 TMT plexes ($`\sigma_{\text{plex}} = 0.70, \sigma_\varepsilon = 0.25`$) drives null FPR above `30%` (`>= 200` BH false positives per 1,000 null proteins).
2. **Missing-not-at-random (MNAR) censoring vs hard-threshold Tobit:** Dropping missing channels discards the strongest signal for loss-of-function proteins (`PMS2`, `PMS1`, `BAP1`), while naive hard-threshold Tobit assumes a cliff-edge detection cutoff and over-rescues noise (`18.0%` rescued Human FPR on Navarro 2016 DIA).
3. **Global loading shifts & intensity-dependent M-A drift:** Uncentred clinical TMT cohorts carry `+0.076` to `+0.395` log2 global tumour-minus-normal mode shifts (e.g., CPTAC GBM discovery `+0.395`, confirmation `+0.202`) that turn unchanged proteins into nominal hits and hide real losses, while cross-run intensity-dependent tilts (M-A drift: log-ratio bias varying with mean intensity) distort low- vs high-abundance proteins.
4. **Exact-50% zero-floor ties breaking Huber MAD:** Passing zero-inflated or floor-clamped log2 matrices into Huber IRLS collapses MAD scale to `0` (or clips the non-floor arm toward zero residuals), collapsing heteroskedastic-consistent MacKinnon-White (`HC3`) standard errors to `1e-7`.

---

## 2. What We Tried First That Broke

1. **Hard-threshold Tobit MNAR:** On Navarro 2016 DIA (`6,046` proteins), hard-threshold Tobit yielded `18.0%` (`11/61`) rescued Human FPR. **Fix:** Replacing the cliff threshold with a smooth 16-point log-space Gauss-Hermite detection curve plus an explicit MCAR mixture floor $`\pi_{0,s}`$ cut rescued Human FPR `6.7x` to `2.67%` (`6/225`), while native C++20 fused GH-16 Newton cut runtime `35x` (`15.0 s -> 0.43 s`).
2. **Unconstrained monotone M-A drift normalisation on small spike-in panels:** While `mode_spline_drift_normalize` cut Cox 2014 M-A Q1-to-Q5 tilt `3.3x` (`+0.2842 -> +0.0858` log2) and eliminated `-32` / `-25` cross-month FPs on PXD002099, applying it without `anchor_mask` on a small `1,288`-protein same-day panel where all 47 Universal Proteomics Standard 1 (`UPS1`) spike-ins sat in the top intensity bin over-corrected true hits (`TP 18 -> 1`). **Fix:** Keep `normalization="none"` as default for spline drift unless intensity drift is established or `anchor_mask` is supplied, and lock intensity bins failing modal-sharpness quality ($`\kappa_{\text{mode}} < 0.15`$).
3. **Exact-50% floor ties and split-subset native EB moderation (caught during blind CPTAC proteomics auditing):**
   - Pre-logged rows with $`\ge 75\%`$ exact zeros collapsed `moderated_hc2` SE to `7.7e-7` (`t` up to `+29,209`).
   - Our *first* MAD-only guard (`mad <= 1e-12 * ptp`) missed **exact 50% floor ties** on even $`N`$ (`[0]*10 + [1]*8 + [5, 6]`, where `median = 0.5` and `MAD = 0.5 != 0`): Huber clipping pulled the `5` and `6` points down toward the `1` arm while leaving all 10 zeros in the floor arm at exact zero residual, collapsing the HC3 leverage block and blowing up `t = 305,372.56` ($`p = 3.50 \times 10^{-84}`$).
   - Worse, refitting tie-floor rows via a separate native call with empirical-Bayes moderation turned on estimated an isolated Smyth EB prior on *just the tie-floor subset*, breaking native-vs-Python SE parity (`0.04054` vs `0.23184`).
   - **Final exact fix:** Explicitly flag `tie_floor = (ptp > 0) & ((mad <= tol) | (2*n_min >= n_fin) | (2*n_max >= n_fin))`, route tie rows to OLS (`c_huber = inf`), obtain unmoderated native log-variance fits for both subsets merged together, and apply `_apply_proteomics_eb` **once** across all valid proteins (`rtol = 1e-10` native/Python parity).
4. **2h 11m (`7,870 s`) `build_proteomics_donor_evidence` bottleneck on METABRIC (`20,603 x 1,980`):** Forming dense $`N \times N`$ hat matrices `H0_mat` and calling per-protein Python SVDs plus $`O(n_d^3)`$ dense `eigh` on 5 large clinical cohorts ($`n_d = 170`$ to $`763`$) took `2h 11m`. **Fix:** Missingness-pattern batching + thin SVD (`full_matrices = (n_obs < r0)`, avoiding $`600 \times 600`$ `U` allocations while preserving the right nullspace on wide underdetermined patterns) + the exact $`O(n_d r_0^2)`$ thin-SVD identity below drops `7,870 s` to **`< 1 s`**.
5. **Untestable protein receipts fabricating finite defaults:** Calling `generate_proteomics_feature_receipt` on an all-`NaN` untestable protein previously converted `NaN` into `None`, activating generic score defaults (`effect = 0, se = 0, df = 58, p = 1`). **Fix:** Preserve explicit `NaN` parametric fields and attach an untestable warning.

---

## 3. The Mathematics That Actually Worked

### 3.1 Matrix-CR2 Across TMT Plexes & $`\text{GL}(F)`$-Invariant Mode-Shift Diagnostic
For each observed protein $`g`$, `run_tmt_plex_proteomics` restricts $`(X, c)`$ to observed rows $`O_g`$, runs Huber IRLS (or OLS on `tie_floor` rows), whitens the bread $`B^{1/2} = H_{\text{sym}}^{+1/2}`$, and forms per-plex leverage matrices $`S_p = B^{1/2} M_p B^{1/2} = Q_p \mathrm{diag}(\lambda_p) Q_p^\top`$ where $`M_p = X_p^\top W_p X_p`$ is plex $`p`$'s weighted design Gram matrix ($`O(P F^3)`$ for the per-plex $`F \times F`$ eigendecompositions). Let $`v_w = B^{1/2} c`$ be the whitened contrast vector and $`v_t = Q_p^\top v_w`$ its projection onto plex $`p`$'s eigenvectors. A strict unit-leverage replication guard neutralises any contrast where a single plex captures $`\sum_{\lambda \ge 1 - 10^{-6}} v_{t,j}^2 > 10^{-8}\|v_w\|_2^2`$ or fewer than 2 plexes are active. Bell-McCaffrey degrees of freedom $`\text{df}_{\text{BM}} = \mathrm{clip}(\mathrm{tr}(K)^2 / \mathrm{tr}(K^2), 1, P_{\text{obs}} - 1)`$ are contracted in $`O(P F^2 + F^3)`$ time and moderated via Smyth empirical Bayes (with optional Winsorised log-$`F`$ EB `_smyth_eb_robust` available via `eb_robust = True`, default `False`).

To catch global baseline shifts (`normalization="none"` vs `"mode"`), `delta_mode_raw_log2` projects per-sample mode shifts onto contrast $`c`$ via an explicit-intercept SVD validated by a 1-step refined Golub-Van Loan backward-error check on every dropped column, remaining strictly $`\text{GL}(F)`$-, shift-, and scale-invariant, and emitting a warning whenever $`|\Delta_{\text{mode,raw}}| > 0.05`$ log2 ($`G \ge 50`$).

On unclustered designs, `variance_estimator="moderated_hc2"` decouples variance shrinkage into two clean stages so heavy-tailed outliers in one arm cannot distort the global prior trend:
- **Stage A (prior variance surface):** Fits a smooth 1D LOWESS (or 2D surface over mean protein intensity $`A_g`$ and log effective coverage $`\log K_g`$) to the DF-debiased log HC2 variances $`\log s_{\text{HC2},g}^2`$.
- **Stage B (arm-partitioned Behrens-Fisher moderation):** Allocates the estimated prior degrees of freedom $`d_0`$ across arms as $`d_{0k} = w_k d_0 a_k`$, where $`w_k`$ is arm $`k`$'s variance weight share and $`a_k`$ is the Phipson et al. (2016) tail-rank outlier attenuation factor, yielding a correlated Behrens-Fisher posterior variance and df.

### 3.2 16-Point Log-Space Gauss-Hermite MNAR + 64-pt GL Anti-Aliasing + 24-pt Clustered Quadrature
With label-blind per-run detection curve $`d_s(y) = (1 - \pi_{0,s}) G_{\text{link}}(\alpha_s + \beta_s y)`$ (MCAR floor $`\pi_{0,s}`$ estimated from the top abundance quartile of high-coverage proteins with EB shrinkage):

```math
I_s(\mu, \sigma) = \int_{-\infty}^{\infty} \big[1 - G_{\text{link}}(\alpha_s + \beta_s y)\big]\,\mathcal{N}(y;\, \mu, \sigma^2)\,dy, \qquad P_{\text{miss},s}(\mu, \sigma) = \pi_{0,s} + (1 - \pi_{0,s}) I_s(\mu, \sigma),
```

```math
w_{\text{MNAR},s} = \frac{(1 - \pi_{0,s}) I_s}{P_{\text{miss},s}}, \qquad \frac{\partial \ln P_{\text{miss},s}}{\partial \mu} = w_{\text{MNAR},s}\,\frac{\partial \ln I_s}{\partial \mu}.
```

Three numerical branches prevent underflow and **quadrature aliasing** (when the logistic detection slope $`\beta_s \sigma > 1.2`$ becomes steep enough to drop across a narrow interval faster than a 16-node Gauss-Hermite grid can resolve):
1. **Probit link (exact closed form for all $`\beta_s \sigma`$):** $`\ln I_s = \ln \Phi(z)`$ with $`d = \sqrt{1 + (\beta_s \sigma)^2}`$, $`z = -(\alpha_s + \beta_s \mu)/d`$, and inverse Mills ratio $`\lambda(z) = \phi(z)/\Phi(z)`$ evaluated via a 24-term Laplace continued fraction for $`z < -8`$.
2. **Smooth logistic link ($`\beta_s \sigma \le 1.2`$):** 16-point physicists' Gauss-Hermite quadrature in log-space (`_GH16_X`, `_GH16_LOG_W` = $`\ln(w_k / \sqrt{\pi})`$) via `logsumexp` over $`-\mathrm{softplus}(z_k)`$, giving exact analytical gradient $`-\beta_s \bar p`$ and curvature $`\kappa_{\text{MNAR}} = \beta_s^2(\bar p - 2\overline{p^2} + \bar p^2)`$.
3. **Sharp logistic link ($`\beta_s \sigma > 1.2`$):** Splits the integral around the inflection point $`y_0 = -\alpha_s/\beta_s`$ into an asymptotic lower Gaussian tail, 64-point Gauss-Legendre on $`[y_0 - 20/\beta_s,\, y_0 + 20/\beta_s]`$, and an asymptotic exponential-Gaussian upper tail.

For TMT-plex-clustered MNAR (`run_proteomics_gh_mnar_de(..., clusters=plex_ids)`), `_fit_hier_gh_mnar_clustered_row` integrates the cluster random effect $`b_p \sim \mathcal{N}(0, \sigma_b^2)`$ via 24-point importance-shifted outer Gauss-Hermite quadrature centred at the **observed-channel Gaussian posterior centre** $`b_c`$ (excluding missing-channel likelihood contributions from the shift centre) with exact moving-node chain-rule gradients. This cuts clustered null FPR on 16-plex MNAR benchmarks from `>= 30%` (`>= 200` BH FPs) to `<= 7%` (`0/1,000` BH FPs) while preserving `>= 70%` power.

### 3.3 Exact $`O(n_d r_0^2)`$ Thin-SVD Identity for CR2 Cluster Evidence
In `build_proteomics_donor_evidence`, let $`Q_d \in \mathbb{R}^{n_d \times r_0}`$ be the rows of the orthonormal nuisance basis $`Q_0`$ (column rank $`r_0`$) belonging to cluster $`d`$, with thin SVD $`Q_d = U_d \mathrm{diag}(s_d) V_d^\top`$. Because $`Q_d Q_d^\top = \sum_{k=1}^{r_0} s_{d,k}^2 u_{d,k} u_{d,k}^\top`$ has rank $`\le r_0`$, applying the inverse square root of the eigenvalue-floored operator $`(I_{n_d} - Q_d Q_d^\top)_{\ge 10^{-4}}`$ to any cluster score vector $`w_d \in \mathbb{R}^{n_d}`$ reduces identically to:

```math
w_d^\top \big((I_{n_d} - Q_d Q_d^\top)_{\ge 10^{-4}}\big)^{-1/2} = w_d^\top + \Big((w_d^\top U_d) \odot \Delta_{\text{ev}}\Big) U_d^\top, \qquad \Delta_{\text{ev},k} = \frac{1}{\sqrt{\max(1 - s_{d,k}^2,\; 10^{-4})}} - 1,
```

replacing $`O(n_d^3)`$ dense `eigh` and $`O(N^2)`$ `H0_mat` formation with exact $`O(n_d r_0^2)`$ algebra (`METABRIC`: `7,870 s -> < 1 s`).

### 3.4 Dykstra Monotone Drift QP, Fisher-Info GRW/IHW & Cross-Modal DML-CR2
- **Dykstra monotone drift QP (`mode_spline_drift_normalize`):** Solves the strictly convex slope-bounded quadratic program ($`1 - \eta_{\max} \le \Delta u_b / \Delta a_b \le 1 + \eta_{\max}`$, $`\eta_{\max} = 0.35`$) via alternating weighted Pool-Adjacent-Violators isotonic regression (PAVA) projections, verifies exact primal/dual cumulative chain KKT multipliers $`\nu_j`$, falls back to exact primal active-set QP if needed, and inverts monotone piecewise cubic Hermite interpolating polynomials (PCHIP) to `7.11e-15` round-trip accuracy.
- **Arm-blind $`\mathfrak{S}_N`$-invariant null Fisher information (`info_weighting="auto"`):** Computes the covariate $`I_{0,g} = |O_g|/\sigma_{0,g}^2 + \sum_{s \notin O_g} \kappa_{\text{miss},s}(\hat\mu_{0,g})`$ strictly from the nuisance-only fit using a contrast-protected monotone-PAVA variance trend. Because $`I_{0,g}`$ ignores the treatment label, permuting treatment assignments leaves this covariate identically unchanged ($`\mathfrak{S}_N`$-invariant), satisfying the null-independence condition required by both $`p`$-blind weighted BH and out-of-fold cross-fitted IHW (where final IHW weights are learned from training-fold p-values and applied strictly out-of-fold). Across eligible active proteins $`G_{\text{act}}`$ (and engaging only when raw weight spread is `>= 1e-3`), QuickMAFFS dispatches across 3 tiers: unweighted BH ($`G_{\text{act}} < 100`$), $`p`$-blind Genovese-Roeder-Wasserman (GRW) Hill weights ($`100 \le G_{\text{act}} < 2500`$), and 5-fold cross-fitted box-simplex Independent Hypothesis Weighting (IHW; $`G_{\text{act}} \ge 2500`$, weights in $`[0.10, 4.0]`$ with exact fold mean $`1.0`$; lifts Navarro DIA `+99` TP while cutting `-7` FP).
- **Cross-modal discordance (`mechanistic_decomposition`, `run_crossmodal_dml_cr2`):** Computes cancellation-free correlated Satterthwaite df for RNA-vs-protein differences (8 mutually exclusive mechanistic classes with a noise-flip guard). Because testing a gene module discovered from the same cohort's expression matrix creates circular double-dipping, `run_crossmodal_dml_cr2` enforces a hard `ValueError` external-provenance gate (`curated`, `external_cohort`, `foundation_frozen`) before running atomic donor-cross-fitted Robinson DML-CR2 (`32x` faster via batched matrix multiplication: `32.72 s -> 1.02 s` on 6,544 paired RNA+splicing genes with `[0, 0, 0]` null FPs).

---

## 4. Honest Boundaries (Including Small-$`n`$ Precursor Proteomics)

- **Clinical protein-level CR2/MNAR vs tiny `3v3`/`4v4` spiked LFQ/DIA sensitivity:** QuickMAFFS v1.0.0's proteomics engine operates at the **protein-abundance / clinical multi-plex level** (where biological-replicate clustering, TMT-plex correlation, and global shifts dominate). On tiny `3v3` or `4v4` spiked-protein LFQ/DIA benchmarks (`HYE124`, `PXD000279`), protein-level models hit a well-known ~55% to 65% recall ceiling driven by protein rollup information loss, precursor-level MNAR censoring, co-eluting ratio compression, and `df = 4` variance uncertainty. Solving that small-$`n`$ precursor/MS1-level problem requires a dedicated precursor-level estimator rather than protein-level CR2.
- **Drift normalisation on small spiked panels:** Keep `normalization="none"` unless genuine intensity-dependent M-A drift is observed or an `anchor_mask` of background proteins is supplied.

---

## 5. Code & Verification Map

- **Core Python & C++20:** [`quickmaffs/plugins/cross_cohort.py`](../../quickmaffs/plugins/cross_cohort.py), [`quickmaffs/plugins/peptide_proteomics.py`](../../quickmaffs/plugins/peptide_proteomics.py), [`quickmaffs/plugins/multiomic.py`](../../quickmaffs/plugins/multiomic.py), [`native/quickmaffs_core.cpp`](../../native/quickmaffs_core.cpp), [`native/quickmaffs_exact.cpp`](../../native/quickmaffs_exact.cpp).
- **Zero-SciPy Verification:** [`audits/verify_receipt_02_proteomics.py`](../../audits/verify_receipt_02_proteomics.py), [`audits/verify_receipt_06_crossmodal.py`](../../audits/verify_receipt_06_crossmodal.py), [`tests/test_v508_proteomics_clusters.py`](../../tests/test_v508_proteomics_clusters.py), [`tests/test_v5_blind_audit_polish.py`](../../tests/test_v5_blind_audit_polish.py).

---
[Prev: Section 4](04_spatial_perturb_multiome_splicing.md) | [Method Notes Index](README.md) | Next: [Section 6 (Exact Randomisation, EL-SPA & Base-R Receipts)](06_exact_randomization_and_base_r_receipts.md)
