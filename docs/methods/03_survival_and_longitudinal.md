# Section 3: Multi-Centre Competing-Risks Survival & Leak-Free Longitudinal Landmarking

> **Audience: For Biostatisticians & Methodologists.**
> For quickstart wrappers, see [Section 3 of the README](../../README.md#3-survival--longitudinal).
> Navigation: [Prev: Section 2](02_single_cell_streaming_and_manifold.md) | [Method Notes Index](README.md) | Next: [Section 4 (Spatial, Perturb-seq, Multiome & Splicing)](04_spatial_perturb_multiome_splicing.md)

---

## 1. Why Standard Survival & Longitudinal Pipelines Break on Real Clinical Cohorts

Clinical biobanks and multi-centre oncology cohorts (METABRIC, TCGA, EHR lab registries) routinely violate four assumptions baked into standard survival workflows:

1. **Competing risks & $`O(N^2)`$ IPCW scaling:** Treating non-cancer deaths as independent right-censoring biases cumulative incidence (Fine & Gray 1999), yet textbook Fine-Gray inverse-probability-of-censoring weighting (IPCW) scales quadratically in $`N`$ across 20,000 genomic features.
2. **Hospital confounding and 0-event sites:** In real TCGA cohorts, `47.5%` (`19/40`) of TCGA-BRCA Tissue Source Site (TSS) hospitals and `24.2%` (`8/33`) of TCGA-LUAD hospitals have **zero** primary deaths. Pooled Cox PH mixes between-hospital batch differences with within-hospital biology, while unstudentised cluster scores collapse in power when 4 sites carry 87% of events.
3. **Crossing hazards:** Classic breast cancer biomarkers (`ESR1`, `BCL2`, `GATA3`) reverse hazard direction between early (0 to 5 yr) and late (5 to 15 yr) follow-up, cancelling out under a 1-df proportional-hazards test.
4. **Immortal-time bias, measurement-error attenuation, and clinical-scale singularities in longitudinal labs:** Feeding post-landmark lab measurements into survival predictors leaks future survival directly into the feature; using noisy last-visit labs attenuates log hazard ratios; and running off-the-shelf Student-$`t`$ mixed models on discrete ordinal clinical scores (`0..3`), binary `{0, 1}` logs, or 2-to-4-visit panels triggers dramatic variance-floor singularities.

---

## 2. What We Tried First That Broke

This module carries some of the sharpest finite-sample scars in the entire codebase:

- **Naive tied-censoring denominator $`n_c`$ in Fine-Gray IPCW:** Dividing the censoring influence term $`Q_s(r)`$ by the at-risk count $`n_c(r)`$ instead of the surviving denominator $`n_c(r) - d_c(r)`$ fails on tied censorings (exact discrete Kaplan-Meier jump derivative). On the minimal counterexample $`X = [1,0,0,0,0]^\top`$, $`t = [1,2,2,2,3]`$, $`\delta = [2,0,0,0,1]`$ at $`\beta = 0`$, the exact derivative is $`\psi^{\text{IPCW}} = [0, +0.04, +0.04, +0.04, -0.12]`$; switching to `rem = n_c - d_c` matches analytic truth to `< 1e-14`.
- **Pre-truncating $`1 / \hat G(T_j^-)`$ via `max_ipcw_weight`:** Because $`\hat G_s`$ is non-increasing, for every $`t_i \ge T_j`$ the true Fine-Gray weight ratio $`w_{ij} = \hat G_s(t_i^-) / \hat G_s(T_j^-)`$ always lies in $`[0, 1]`$. Clipping $`1 / \hat G_s(T_j^-) = 100`$ at `max_ipcw_weight = 50` on a 198-early-censoring cohort biased the exact weight from `1.0` to `0.5`! **Fix:** Never truncate the intermediate inverse factor (`n_ipcw_weights_capped = 0`).
- **Carrying stratified $`\hat G_s > 0`$ past an event-ending stratum's max follow-up:** Diverged from R `survival::finegray(... + strata(h))` on strata ending with an event and zero censorings. Setting $`\hat G_{\text{ev}}[s, m] = 0`$ for $`t_{(m)} > \max_{i \in s} T_i`$ restored `< 1e-9` parity with R.
- **OLS Method-of-Moments (MoM) random-effects warm start:** When 12% of patients had closely spaced visits ($`\Delta t = 0.002`$ yr), unweighted OLS-MoM subtraction produced strongly indefinite covariance ($`\lambda_{\min} < -10.0`$), collapsing straight onto the rank-1 boundary (`|corr| ~ 1`). **Fix:** Always run an interior strictly-SPD diagonal start and allow OLS-MoM only as a strictly well-conditioned second candidate ($`\lambda_2 > 10^{-2}\lambda_1`$).
- **Student-$`t`$ VB-EM singularities on discrete clinical variables and skewed biomarkers:**
  - On discrete ordinal scales (`0..3`, where standardized within-patient variance `> 1e-10` and $`\ge 50\%`$ of multi-visit patients have zero within-patient variance) and change-only binary `{0, 1}` smoking logs (`<= 2` unique values, even with 0% within-patient ties!), Student-$`t`$ VB-EM drove $`\sigma^2 \to \text{floor}`$ and/or shrank `std(alpha_blup) -> 1e-6`, blowing Stage 2 log hazard ratios up to **`+348,134`** and **`-1.60e7`**! **Fix:** Automatic `gaussian_zero_atom_fallback` (bit-identical across `fit()` and `transform()`) plus a post-EM `gaussian_variance_collapse_fallback` whenever the landmark intercept variance $`s_{00,\text{lm}} \le 10^{-4}`$ or BLUP reliability ratio `attenuation_level < 1e-3`.
  - On 55% to 80% limit-of-detection (LOD) floor biomarkers, standard MAD collapsed to `0`; replaced by a scale-invariant LOD-safe ladder (`MAD -> IQR -> Q90 -> nonzero-dev MAD -> SD`).
  - Evaluating $`\ln\Gamma(\nu/2 + 0.5) - \ln\Gamma(\nu/2) - \frac{1}{2}\ln(\nu/2)`$ directly lost precision and overflowed at large $`\nu`$; replaced for $`a_0 = \nu/2 > 10^6`$ by the exact Stirling series $`-\frac{1}{8a_0} + \frac{1}{192a_0^3}`$ (exact up to $`\nu = 10^{307}`$).
- **Three layers of subtlety in the rank-1 landmark-collinearity guard (caught across three rounds of adversarial stress-testing):**
  1. On 2-to-4-visit panels, `Sigma` collapsed to rank-1 while leaving `slope_identifiable = True`, making Stage 2 `level | slope` collinear.
  2. Our *first* fix refitted intercept-only whenever `corr(Sigma_u) >= 0.999`, which degraded `alpha_blup` accuracy on semicontinuous LOD trajectories and overwrote the 2x2 ELBO trace.
  3. Our *second* fix moved the check post-BLUP, but on trajectories $`y_i(t) = b_i t`$ crossing at the landmark ($`dt = 0`$), `b0_lm` collapsed to numerical dust (`SD = 3.54e-16`), causing the collinearity guard to discard the *genuine slope* while keeping numerical dust in the level (`log_hr_level = -3.21e15`)! And checking correlation on centered `Sigma_u` (at $`t_{\text{mean}} = -1.5`$) falsely suppressed genuine slopes on $`y = 0.02 a + b t`$ even though landmark correlation was only `-0.096`!
  - **Final exact fix:** Gate `level_identifiable` ($`s_{00,\text{lm}} > 10^{-8}`$ and $`\text{std}(b_{0,\text{lm}}) > 10^{-6}`$) **independently** of `slope_identifiable`, check rank-1 collinearity strictly on the **landmark-sheared covariance** $`(s_{00,\text{lm}}, s_{01,\text{lm}}, s_{11,\text{lm}})`$ and $`(b_{0,\text{lm}}, b_{1,\text{lm}})`$ *only* when both are non-degenerate, and propagate `DonorEvidence` cleanly during 1-df degradation (`slope|level -> res_slope` when level collapses; `level|slope -> res_level` when slope collapses).
- **Asynchronous EHR lab informed-presence sign flips:** When a lab (`fib4`) was observed in only 10.9% of landmarked patients, shrinking the 89.1% untested patients to the population prior mean flipped the estimated **log hazard ratio** from `+0.154` to `-0.557` ($`p = 6.72 \times 10^{-4}`$). **Fix:** Expose `n_patients_observed` (including on early-exit untestable returns) and emit a `UserWarning` whenever any valid feature is observed in `< 80%` of landmarked patients.
- **Dense frailty REML cliff at $`H > 100`$ hospitals:** Dense $`(M, H)`$ / $`(H, H)`$ Laplace frailty REML matrices ($`M`$ unique event times, $`H`$ hospitals) scale as $`O(M H^2)`$ per Newton step (`0.75 s` at $`H = 50`$, `> 34 min` at $`H = 3,853`$). **Fix:** Emit a `UserWarning` when `tau2_fixed is None and H > 100 and M * H^2 > 2e7` recommending `tau2_fixed = 0.0` (which retains full CR2 cluster variance without dense frailty REML) or `cluster_col = None` (unclustered HC3).

---

## 3. The Mathematics That Actually Worked

### 3.1 Exact $`O(N)`$ Prefix-Sum Fine-Gray Subdistribution Hazard & Tied-Censoring IPCW
Sorting observations with events ($`\delta \in \{1, 2\}`$) strictly ahead of censorings ($`\delta = 0`$) at ties, let $`\hat G_s(t^-)`$ be the left-continuous censoring Kaplan-Meier in stratum $`s`$ (with $`\hat G_{\text{ev}}[s, m] = 0`$ past $`\max_{i \in s} T_i`$ when stratified). For $`k \in \{0, 1, 2\}`$, define reverse at-risk suffix sums $`S_k^{\text{at}}(m) = \sum_{i \ge \text{first}[m]} w_i x_i^{\otimes k}`$ and forward competing-event prefix sums $`C_{k,s}(m) = \sum_{j < \text{first}[m],\, \delta_j = 2,\, s_j = s} w_j \hat G_s(T_j^-)^{-1} x_j^{\otimes k}`$. The exact Fine-Gray risk-set moments assemble in **$`O(N \cdot S_G)`$** time instead of $`O(N^2)`$:

```math
S_k^{\text{FG}}(m) = S_k^{\text{at}}(m) + \sum_{s=0}^{S_G - 1} \hat G_{\text{ev}}[s, m]\, C_{k,s}(m), \qquad \bar x_m = \frac{S_1^{\text{FG}}(m)}{S_0^{\text{FG}}(m)}.
```

With cumulative baseline hazard increments $`\Delta H_0(m) = d_m / S_0^{\text{FG}}(m)`$ and suffix integrals $`H_G[s, m] = \sum_{m' \ge m} \hat G_{\text{ev}}[s, m'] \Delta H_0(m')`$, $`A_G[s, m] = \sum_{m' \ge m} \hat G_{\text{ev}}[s, m'] \Delta H_0(m') \bar x_{m'}`$, the exact discrete tied-censoring IPCW influence is:

```math
Q_s(r) = C_{1,s}(< \text{comp\_end}[r])\,H_G[s, m_{\text{after}}(r)] - C_{0,s}(< \text{comp\_end}[r])\,A_G[s, m_{\text{after}}(r)],
```

```math
V_s(r) = \frac{Q_s(r)}{n_{c,s}(r) - d_{c,s}(r)} \quad \big(n_{c,s}(r) > d_{c,s}(r)\big), \qquad \psi_i^{\text{IPCW}} = \mathbf{1}_{\delta_i = 0}\,V_{s_i}(r_{\text{cens},i}) - \sum_{r < r_{\text{risk},i}} V_{s_i}(r)\frac{d_{c,s_i}(r)}{n_{c,s_i}(r)}.
```

The algebraic payoff of stratifying censoring by hospital (`ipcw_stratify = True`, $`S_G = H`$) is remarkable: because the censoring martingale increments sum identically to zero within every hospital ($`\sum_{i \in h} d\hat M_i^{C,h}(u) \equiv 0`$), the hospital-summed IPCW correction vanishes identically, eliminating cross-hospital censoring leakage. In C++20 (`quickmaffs_finegray_frailty_batch_f64`), `1,000` features $`\times`$ `600` patients $`\times`$ `20` hospitals runs in `158.6 ms` with `7.87e-13` parity vs $`O(N^2)`$ textbook code, and reduces to Cox PH to `< 1e-12` (`1.79e-14`) when competing events are absent.

### 3.2 Constant-Matched Mundlak Laplace Frailty & 2-df Crossing Hazards
For multi-hospital Cox PH, each feature is Mundlak-decomposed into within-hospital Winsorized residuals $`X_{W,g,i}`$ ($`\sum_{i \in h} X_{W,g,i} = 0`$) and between-hospital means $`M_{B,g,h}`$. The null frailty model $`\eta_i = z_i^\top \gamma + u_{h(i)}`$, $`u_h \sim \mathcal{N}(0, \tau^2)`$, is solved in $`\tau`$-scaled coordinates $`v = u / \tau`$ (well-conditioned all the way to $`\tau = 0`$), maximizing the constant-matched Laplace marginal profile log-likelihood using the Schur complement $`\widetilde{\mathcal{I}}_{uu} = \mathcal{I}_{uu} - \mathcal{I}_{uz}\mathcal{I}_{zz}^+\mathcal{I}_{uz}^\top`$:

```math
\ell_{\text{Lap}}(\tau^2) = \ell_{\text{pen}}(\hat\gamma, \hat u; \tau^2) - \frac{1}{2}\ln\det^+(\mathcal{I}_{zz}) - \frac{1}{2}\sum_{h=1}^H \ln\!\big(1 + \tau^2 \max(\lambda_h(\widetilde{\mathcal{I}}_{uu}), 0)\big).
```

To detect crossing hazards without arbitrary follow-up cutpoints, `_compute_km_crossing_basis` builds the event-weighted standardised left-continuous Kaplan-Meier time basis $`g_m = (\hat S_{\text{KM}}(t_{(m)}^-) - \bar s_{\text{KM}}) / \sigma_{\text{KM}}`$, testing $`x_{W,i}(t_{(m)}) = (X_{W,g,i},\; X_{W,g,i} g_m)^\top`$ via a 2-df Hotelling-Tipton-Zou $`F`$-test $`F_{\text{2df}} = \frac{\eta_{\text{post}} - 1}{2\eta_{\text{post}}} \hat\beta_W^\top V_{\text{post}}^{-1} \hat\beta_W \sim F(2, \eta_{\text{post}} - 1)`$ with dominant-hospital separation to avoid cancellation. Reordering the time-by-patient double sum (Fubini) in SIMD cuts TCGA-LGG 2-df runtime `57.1x` (`157.01 s -> 2.75 s`), with `0/120` permutation null FPs across TCGA cohorts and biological crossing rescues (`BCL2 p_2df = 0.00982`, `ESR1 p_2df = 0.0485`, `GATA3 p_cross = 0.0464`).

### 3.3 Leak-Free Longitudinal Landmarking & ELBO-Safeguarded Student-$`t`$ VB-EM
Hard pre-filtering enforces $`t_{\text{obs}} \le t_L < T`$ (`immortal_time_obs_leaked = 0` asserted on every call), shifting time to $`dt = t_{\text{obs}} - t_L \le 0`$.

- **Cancellation-free Cauchy-Binet 2x2 E-step (`_eval_blup_posterior_step`):** With per-patient weighted time-design Gram matrix $`A_i = \sum_{k \in i} w_{ik} (1, u_{ik})^\top (1, u_{ik})`$ and posterior precision factor $`M_i = I_2 + \sigma^{-2} A_i \Sigma_u`$, we evaluate $`\det(M_i) = 1 + \sigma^{-2}\mathrm{tr}(A_i \Sigma_u) + \sigma^{-4}\det(A_i)\det(\Sigma_u)`$ using two-pass weighted variance for $`\det(A_i)`$ and difference-of-squares $`(\sqrt{s_{00}s_{11}} - |s_{01}|)(\sqrt{s_{00}s_{11}} + |s_{01}|)`$ for $`\det(\Sigma_u)`$, never inverting $`\Sigma_u`$.
- **Student-$`t`$ VB-EM + Cholesky Anderson(4) / SQUAREM:** With $`\epsilon_{ik} \mid w_{ik} \sim \mathcal{N}(0, \sigma^2 / w_{ik})`$, $`w_{ik} \sim \text{Gamma}(\nu/2, \nu/2)`$, weights update via $`w_{ik}^{\text{new}} = (1 + 1/\nu) / (1 + \delta_{ik}/\nu)`$ and $`\sigma^2_{\text{new}} = n_{\text{tot}}^{-1}\sum w_{ik}^{\text{new}}((y_{ik} - \hat y_{ik})^2 + v_{\text{pred},ik})`$ (strictly $`n_{\text{tot}}`$ in the denominator to guarantee monotone ELBO ascent). Unconstrained Cholesky-parameterized Anderson(4) acceleration with SQUAREM and plain-VB backtracking accepts an accelerated step only when post-VB ELBO is non-decreasing ($`\ge`$); completed-square Mahalanobis quadratics eliminate $`O(\sigma^{-4})`$ rounding drops.
- **Exact landmark shear & conditional Stage 2:** In standardized time $`u_t = (dt - t_{\text{mean}})/s_t`$ with $`\delta_t = t_{\text{mean}}/s_t`$, shearing from $`u_t = 0`$ to landmark $`dt = 0`$ ($`u_t = -\delta_t`$) via $`J = \begin{pmatrix} 1 & -\delta_t \\ 0 & 1 \end{pmatrix}`$ yields landmark BLUPs $`(\hat\alpha_i, \hat\gamma_i)`$ and landmark covariance $`(s_{00,\text{lm}}, s_{01,\text{lm}}, s_{11,\text{lm}})`$ before rescaling slopes back by $`s_y / s_t`$ to original `(y, t)` units. Because baseline elevation and longitudinal slope correlate across patients, testing marginal slope alone mistakes a high baseline level for rapid change (`>= 45/50` FPs under pure level hazard); Stage 2 therefore fits marginal `level`, marginal `slope`, conditional `slope | level` (`<= 5/50` FPs), conditional `level | slope`, and 2-df joint Cox/Fine-Gray models (clustered CR2 or unclustered MacKinnon-White HC3).
- **Zero-leakage `LongitudinalTrajectoryEncoder`:** `.fit()` freezes all per-feature Stage 1 parameters strictly on pre-landmark training visits; `.transform()` scores held-out patients independently using fixed `transform_irls_iter = 8` IRLS steps (`0.0` single-patient vs batch drift).

---

## 4. Honest Boundaries

- **Sparse asynchronous EHR labs (`< 80%` observed):** Shrinking untested patients to the population prior mean can induce informed-presence bias when lab ordering reflects illness severity. When the `< 80%` warning triggers, fit sparse biomarkers on their observed patient subsets separately.
- **Single-hospital cohorts ($`H = 1`$, e.g. TCGA-LAML):** Hospital-clustered CR2 requires $`H \ge 2`$ unique hospitals (and cleanly raises `ValueError` or switches to unclustered HC3 when all clusters have size 1).
- **Large-$`H`$ frailty REML ($`H > 100`$):** Pass `tau2_fixed = 0.0` to retain exact hospital-clustered CR2 inference without paying $`O(M H^2)`$ dense frailty REML cost.

---

## 5. Code & Verification Map

- **Core Python & C++20:** [`quickmaffs/plugins/survival.py`](../../quickmaffs/plugins/survival.py), [`native/quickmaffs_survival.cpp`](../../native/quickmaffs_survival.cpp).
- **Formal Receipts & Zero-SciPy Tests:** [`docs/math_receipts/04_survival_mundlak_frailty_crossing.md`](../math_receipts/04_survival_mundlak_frailty_crossing.md), [`audits/verify_receipt_04_survival.py`](../../audits/verify_receipt_04_survival.py), [`audits/verify_receipt_11_finegray_v5.py`](../../audits/verify_receipt_11_finegray_v5.py), [`tests/test_v5_longitudinal_v11.py`](../../tests/test_v5_longitudinal_v11.py), [`tests/test_v5_survival_finegray_spec083.py`](../../tests/test_v5_survival_finegray_spec083.py), [`tests/test_v5_blind_audit_polish.py`](../../tests/test_v5_blind_audit_polish.py).

---
[Prev: Section 2](02_single_cell_streaming_and_manifold.md) | [Method Notes Index](README.md) | Next: [Section 4 (Spatial, Perturb-seq, Multiome & Splicing)](04_spatial_perturb_multiome_splicing.md)
