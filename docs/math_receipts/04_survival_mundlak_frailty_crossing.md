# Method Receipt 04: Mundlak Within-Between Penalized Laplace Hospital-Frailty Cox Model, 2-df Crossing-Hazard Engine, Bare-Metal C++17 FMV Backend & Spec 07.4 EL-SPA-CR2

**Components:** `quickmaffs/plugins/survival.py` (`run_survival_mundlak_frailty_cr2`, `el_spa_cr2`, opt-in `mode="mundlak_frailty"` / `"mundlak_frailty_ph"` in `run_survival_cr2`), `quickmaffs/survival_backend.py`, `native/quickmaffs_survival.cpp` (`libquickmaffs_survival.so`)  
**Verification Script:** `audits/verify_receipt_04_survival.py`  
**Unit & Stress Suite:** `tests/test_v5_survival_finegray_spec083.py`, `tests/test_v508_survival_fixes.py`  
**Constraint Standard:** Zero SciPy (`sys.modules["scipy"] = None` enforced), portable C++17 OpenMP + runtime FMV (AVX-512F+FMA / AVX2+FMA / Scalar SSE2) discovered via `quickmaffs._native_loader.find_native_library("libquickmaffs_survival.so")`, deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Multi-center clinical oncology cohorts (such as TCGA, assembled across $`H = 20`$ to $`40`$ Tissue Source Sites `TSS`) confront four simultaneous statistical and computational challenges that defeat standard proportional-hazards survival pipelines:

1. **Catastrophic Risk-Set Fragmentation Under Hard `strata(TSS)`:** Stratifying baseline hazards by hospital eliminates between-hospital referral and batch confounding, achieving `[0, 0, 0, 0, 0]` within-TSS permutation-null false positives in QuickMAFFS `v2.0`. However, Wave 0 primary-data forensics (`audits/v3_wave0_forensics_receipt.md`, Autopsy 3) proved how severe stratum collapse is in real oncology cohorts:
   - In **TCGA-BRCA** ($`N = 1,073`$ primary-tumor patients, $`E = 151`$ deaths, $`H = 40`$ TSS), **47.5% (`19 / 40`)** of hospitals have **0 events** (discarding `81` patients completely from stratified risk sets), **65.0% (`26 / 40`)** have `<= 1` event, and **77.5% (`31 / 40`)** have `<= 3` events (`376` patients, `35.0%` of the cohort; median `1.0` event per TSS). As a result, `v2.0` `strata(TSS)` calls **`0` genes at BH FDR `0.05`** (`3` at $`p \le 10^{-3}`$).
   - In **TCGA-LUAD** ($`N = 502`$, $`E = 182`$ deaths, $`H = 33`$ TSS), **24.2% (`8 / 33`)** of hospitals have 0 events (`37` patients discarded) and **66.7% (`22 / 33`)** have `<= 3` events (`152` patients).
   - Meanwhile, naive unmoderated `survival::coxph` with `strata(tss) + cluster(tss)` (`benchmarks/v2_specialist_results.json`) leaks `[36, 28, 19, 91, 44]` within-TSS null false positives in LUAD and `[391, 101, 120, 310, 68]` in BRCA.
2. **Simultaneous Hospital Expression Confounding and Baseline Hazard Heterogeneity:** Hospital expression batch shifts are substantial across TCGA (`R2_TSS = Var(x_bar_h) / Var(x_ih)` has median `0.0694` / max `0.2695` in BRCA and median `0.1007` / max `0.3314` in LUAD; ANOVA `ICC(1)` median `0.0365` / `0.0422`). Standard Gaussian random-effects frailty (`coxme` `(1 | tss)`) assumes orthogonality $`\mathrm{Cov}(\bar{x}_{h,g}, u_h) = 0`$ (risking case-mix confounding when hospital RNA shifts correlate with hospital mortality frailty) and takes `~192 s` per genome. Conversely, dropping baseline hospital hazards outright in a bare unstratified Mundlak Cox model collapses LUAD discoveries from `425` (`strata(TSS)`) down to `56` because unmodeled hospital baseline hazard heterogeneity inflates residual martingale variance. Both mechanisms must be modeled jointly: **shared-baseline penalized Laplace hospital frailty** pools risk sets across all patients while **Mundlak (1978) within-between decomposition** guarantees 100% immunity to additive hospital case-mix confounding.
3. **Non-Proportional Crossing Hazards in Breast Oncology:** Wave 0 forensics (`audits/v3_wave0_forensics_receipt.md`, Section 3.2) showed that TCGA-BRCA exhibits massive non-proportional hazards under the exact age-adjusted Breslow `cox.zph(transform="log")` score test: **`921` genes at $`p < 0.01`$** vs `162.9` expected (**`5.65x` enrichment**; `2` at BH $`q \le 0.05`$). Canonical luminal/ER+ markers (`ESR1`, `PGR`, `GATA3`, `FOXA1`, `BCL2`) are strongly protective in early follow-up (`< 3 yr`: `log-HR = -0.35` to `-0.54`, `p = 0.0022` to `0.0151`) and flatten or invert late (`>= 3 yr`: `log-HR = +0.035` to `+0.099`), canceling out in 1-df constant-HR models.
4. **Rademacher Support Collapse on Leverage-Skewed Medium-$`H`$ Cohorts (`TCGA-KIRC`) & Dense Stage B Polish Bottleneck (`TCGA-LGG` / `TCGA-KIRC`):**
   - On `TCGA-KIRC` ($`H = 20`$ hospitals, top 4 sites carrying `86.9%` of deaths), unstudentized Rademacher `spa_signflip_cr2` stalled at `143` BH hits (`vs 4,608` for 1-df Mundlak-Frailty) because conditioning on uncentered $`|s_{h,g}|`$ under $`H_1`$ absorbs signal into null variance on 4 dominant coin flips. QuickMAFFS `v4.0` introduces Spec 07.4 **`el_spa_cr2`** (`p_el_spa` / `q_el_spa`, `p_el_spa_ph` / `q_el_spa_ph`), rescuing `TCGA-KIRC` to **`4,604` BH hits (`32.2x` lift)** while keeping `0` null FPs across all 30 TCGA permutation nulls and 20 synthetic censoring nulls.
   - On pan-transcriptomic high-signal cohorts (`TCGA-LGG` `5,008` Stage B polished genes; `TCGA-KIRC` `2,579` Stage B polished genes), pure-Python `(M, N)` dense Newton polish took `157.01s` (`LGG` 2-df) and `83.58s` (`KIRC` 2-df) in `v3.0`. QuickMAFFS `v4.0` ports Mundlak winsorization, `O(N + H^2)` Fubini + CR2/HTZ, Stage A/B exact Breslow Newton polish (zero `(M, N)` heap allocation, L1-cache streaming with AVX-512F+FMA / AVX2+FMA FMV), and Spec 07.4 `EL-SPA-CR2` into `native/quickmaffs_survival.cpp`, cutting `TCGA-LGG` 2-df to **`2.75s` (`57.1x` faster)** and `TCGA-KIRC` 2-df to **`2.68s` (`31.2x` faster)** with `< 1e-12` parity.

---

## 2. Exact Mathematical Specification

### 2.1 Shared-Baseline Penalized Laplace Hospital-Frailty Null Model

Sort patients $`i \in \{1, \dots, N\}`$ by ascending follow-up time $`t_1 \le \dots \le t_N`$ (stable mergesort) with event indicators $`\delta_i \in \{0, 1\}`$, hospital memberships $`h(i) \in \{1, \dots, H\}`$ ($`\mathcal{I}_h = \{i : h(i) = h\}`$, $`n_h = |\mathcal{I}_h|`$), unique event times $`t_{(1)} < \dots < t_{(M)}`$ with tie multiplicities $`d_m = \sum_{i : t_i = t_{(m)}} \delta_i`$ ($`D = \sum_{m=1}^M d_m`$), risk sets $`\mathcal{R}_m = \{i : t_i \ge t_{(m)}\}`$, and right-continuous event-index pointer $`m(i) = \max(\{0\} \cup \{m \ge 1 : t_{(m)} \le t_i\})`$.

Clinical covariates $`Z \in \mathbb{R}^{N \times p}`$ are optionally Mundlak-decomposed into within-hospital deviations and hospital means (dropping near-zero columns and rank-deficient combinations via column-pivoted/SVD orthonormalization) into an orthonormal clinical basis $`Q_z \in \mathbb{R}^{N \times r_z}`$ ($`Q_z^\top Q_z = I_{r_z}`$).

Under the global gene-free null $`H_0`$, patient $`i`$ has hazard

```math
\lambda_i^{(0)}(t \mid Q_{z,i}, u_{h(i)}) = \lambda_0(t) \exp(\eta_i^{(0)}), \qquad \eta_i^{(0)} = q_{z,i}^\top \gamma + u_{h(i)}, \qquad u_h \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2).
```

For a fixed frailty variance $`\tau^2 > 0`$ (snapping subnormal $`\tau^2 \le 10^{-14}`$ to exact $`\tau^2 = 0`$), maximize the penalized Breslow log-likelihood over $`(\gamma, u) \in \mathbb{R}^{r_z + H}`$:

```math
\ell_{\text{pen}}(\gamma, u; \tau^2) = \sum_{i=1}^N \delta_i \left(q_{z,i}^\top \gamma + u_{h(i)}\right) - \sum_{m=1}^M d_m \ln S_0(m; \gamma, u) - \frac{1}{2\tau^2} \sum_{h=1}^H u_h^2, \qquad S_0(m; \gamma, u) = \sum_{i \in \mathcal{R}_m} e^{\eta_i^{(0)}}.
```

To preserve perfect numerical conditioning as $`\tau^2 \to 0^+`$, Newton-Raphson operates in the $`\tau`$-scaled coordinates $`(\gamma, v)`$ where $`u = \tau v`$ ($`\tau = \sqrt{\tau^2}`$). With weights $`w_i = e^{\eta_i^{(0)}}`$, baseline hazard increments $`\Delta H_0(m) = d_m / S_0(m)`$, cumulative hazard $`H_0^{(0)}(m) = \sum_{m'=1}^m \Delta H_0(m')`$, exposure $`\Lambda_i^{(0)} = w_i H_0^{(0)}(m(i))`$, risk-set hospital shares $`\pi_{m,h} = (\sum_{i \in \mathcal{I}_h \cap \mathcal{R}_m} w_i) / S_0(m)`$, and risk-set covariate means $`\bar{Z}_m = (\sum_{i \in \mathcal{R}_m} w_i q_{z,i}) / S_0(m)`$, the unpenalized Fisher information blocks are:

```math
\mathcal{I}_{zz} = \sum_{i=1}^N \Lambda_i^{(0)} q_{z,i} q_{z,i}^\top - \sum_{m=1}^M d_m \bar{Z}_m \bar{Z}_m^\top, \qquad (\mathcal{I}_{uu})_{hh'} = \delta_{hh'} \sum_{i \in \mathcal{I}_h} \Lambda_i^{(0)} - \sum_{m=1}^M d_m \pi_{m,h} \pi_{m,h'},
```

```math
(\mathcal{I}_{uz})_{h,:} = \sum_{i \in \mathcal{I}_h} \Lambda_i^{(0)} q_{z,i}^\top - \sum_{m=1}^M d_m \pi_{m,h} \bar{Z}_m^\top.
```

The scaled joint Hessian is

```math
K_{\text{sc}}(\tau^2) = \begin{pmatrix} \mathcal{I}_{zz} & \tau \, \mathcal{I}_{uz}^\top \\ \tau \, \mathcal{I}_{uz} & I_H + \tau^2 \mathcal{I}_{uu} \end{pmatrix} \succ 0,
```

whose eigenvalues remain $`O(1)`$ even for $`\tau^2 = 10^{-12}`$. At the converged mode $`(\hat{\gamma}(\tau^2), \hat{u}(\tau^2))`$, the **constant-matched Laplace marginal profile log-likelihood** (Therneau, Grambsch, & Pankratz 2003, integrating both $`\gamma`$ and $`u`$ consistently at $`\tau^2 > 0`$ and $`\tau^2 = 0`$) is:

```math
\ell_{\text{Lap}}(\tau^2) = \ell_{\text{pen}}\!\left(\hat{\gamma}(\tau^2), \hat{u}(\tau^2); \tau^2\right) - \frac{1}{2} \ln\det\nolimits^+\!\left(\mathcal{I}_{zz}\right) - \frac{1}{2} \ln\det\!\left(I_H + \tau^2 \widetilde{\mathcal{I}}_{uu}\right),
```

where $`\widetilde{\mathcal{I}}_{uu} = \mathcal{I}_{uu} - \mathcal{I}_{uz} \mathcal{I}_{zz}^+ \mathcal{I}_{uz}^\top \succeq 0`$ (evaluated via `eigvalsh` with $`\sum_h \ln(1 + \tau^2 \max(\lambda_h, 0))`$). As $`\tau^2 \to 0^+`$, $`\hat{u}(\tau^2) = O(\tau^2) \to \mathbf{0}`$, $`\frac{1}{2\tau^2} \|\hat{u}\|^2 = O(\tau^2) \to 0`$, and $`I_H + \tau^2 \widetilde{\mathcal{I}}_{uu} \to I_H`$, matching the boundary value

```math
\ell_{\text{Lap}}(0) = \ell_{\text{Cox}}\!\left(\hat{\gamma}(0), \mathbf{0}\right) - \frac{1}{2} \ln\det\nolimits^+\!\left(\mathcal{I}_{zz}(\hat{\gamma}(0), \mathbf{0})\right)
```

with zero constant mismatch. The optimizer evaluates $`\tau^2 = 0`$, runs a log-spaced coarse grid on $`[10^{-4}, \tau_{\max}^2]`$ (default $`\tau_{\max}^2 = 4.0`$), refines the top brackets via 1D Brent maximization in $`\ln \tau^2`$, and accepts $`\hat{\tau}^2 > 0`$ strictly when $`\ell_{\text{Lap}}(\hat{\tau}^2) > \ell_{\text{Lap}}(0) + 10^{-10}`$.

---

### 2.2 Pre-Winsorization Mundlak Decomposition & Kaplan-Meier Crossing-Hazard Basis

1. **Pre-Winsorization Mundlak (1978) Within-Between Decomposition:**
   Given $`\log_2`$-normalized gene expression $`y_{ih,g}`$ (when `is_counts=True`, computed via outcome-blind `dispersion_unbiased_size_factors` centered on the log scale: $`y_{ih,g} = \log_2(\max(Y_{g,i}, 0) / \tilde{s}_i + 1)`$), first compute each hospital's exact outcome-blind mean $`\bar{y}_{h,g} = \frac{1}{n_h} \sum_{i \in \mathcal{I}_h} y_{ih,g}`$ and raw within-hospital residual $`r_{ih,g} = y_{ih,g} - \bar{y}_{h,g}`$.
   - Features that are constant within every hospital ($`\mathrm{ptp}(r_g) \le 10^{-10} \max(\mathrm{ptp}(y_g), \max|y_g|, 1.0)`$) are immediately neutralized (`fscale = 0`, `testable = False`) to prevent dividing floating-point cancellation noise by $`10^{-16}`$.
   - For finite $`c_{\text{Huber}} > 0`$ (default `1.8`), Huber-Winsorize $`r_{ih,g}`$ symmetrically around its median $`m_g`$ at $`m_g \pm c_{\text{Huber}} \cdot \text{scale}_g`$, where $`\text{scale}_g = 1.4826 \cdot \mathrm{median}|r_{ih,g} - m_g|`$ (falling back to normalized IQR $`(Q_{75} - Q_{25}) / 1.34898`$ when $`\text{MAD}_g = 0`$, and to $`1.4826 \cdot \mathrm{median}\{|r_{ih,g} - m_g| > \epsilon_{\text{rel}}\}`$ when both MAD and IQR are zero on ultra-sparse features so a single extreme spike cannot inflate its own clipping bound), re-center strictly within every hospital $`h`$ so $`\sum_{i \in \mathcal{I}_h} r_{ih,g}^{\text{win}} = 0`$, and scale by sample SD $`s_g = \mathrm{sd}_{\text{ddof}=1}(r_g^{\text{win}})`$ to form unit-SD $`\tilde{x}_{ih,g}^{\text{W}} = r_{ih,g}^{\text{win}} / s_g`$.
   - Because centering precedes Winsorization and scaling, $`\tilde{x}_{ih,g}^{\text{W}}`$ and $`s_g`$ are algebraically invariant to additive hospital offsets $`y_{ih,g} \mapsto y_{ih,g} + \Delta_{h,g}`$ (within IEEE-754 float64 dynamic range where $`\mathrm{ptp}(r_g) > 10^{-10} \max|y_g|`$).
   - The between-hospital nuisance covariate is $`x_{ih,g}^{\text{B}} = \tilde{m}_{h(i),g}`$, where $`\tilde{m}_{h,g} = (\bar{y}_{h,g} - \bar{y}_g) / \max_{h'} |\bar{y}_{h',g} - \bar{y}_g|`$ (zeroed if constant across hospitals).

2. **Prespecified Event-Orthogonal Kaplan-Meier Time Basis $`g_m`$:**
   Using the left-continuous cohort Kaplan-Meier survival estimate $`\hat{S}_{\text{KM}}(t_{(m)}-)`$ at each unique event time $`t_{(m)}`$ ($`\hat{S}_{\text{KM}}(t_{(1)}-) = 1`$, $`\hat{S}_{\text{KM}}(t_{(m+1)}-) = \hat{S}_{\text{KM}}(t_{(m)}-) (1 - d_m / n_m)`$ where $`n_m = |\mathcal{R}_m|`$):

   ```math
   \bar{s}_{\text{KM}} = \frac{1}{D} \sum_{m=1}^M d_m \hat{S}_{\text{KM}}(t_{(m)}-), \qquad \sigma_{\text{KM}} = \sqrt{\frac{1}{D} \sum_{m=1}^M d_m \left(\hat{S}_{\text{KM}}(t_{(m)}-) - \bar{s}_{\text{KM}}\right)^2}, \qquad g_m = \frac{\hat{S}_{\text{KM}}(t_{(m)}-) - \bar{s}_{\text{KM}}}{\sigma_{\text{KM}}}.
   ```

   By construction, $`\sum_{m=1}^M d_m g_m = 0`$, $`\frac{1}{D}\sum_{m=1}^M d_m g_m^2 = 1`$, $`g_m > 0`$ for early events, $`g_m < 0`$ for late events, and $`g_m`$ is **strictly invariant under any strictly increasing time-axis transformation** $`t \mapsto \phi(t)`$. If `crossing_hazards=False`, $`D < 20`$ (`min_crossing_events`), $`M < 2`$, or $`\sigma_{\text{KM}} \le 10^{-12}`$, the engine downgrades automatically to $`q = 1`$ (constant PH).

3. **Full Structural Hazard Model:**

   ```math
   \lambda_{ih,g}(t \mid x_g, Q_z, u_h) = \lambda_0(t) \exp\!\left( \left[\beta_{\text{W},0,g} + \beta_{\text{W},1,g} g(t)\right] \tilde{x}_{ih,g}^{\text{W}} + \beta_{\text{B},g} x_{ih,g}^{\text{B}} + q_{z,ih}^\top \gamma_g + u_h \right).
   ```

   Inference tests strictly the within-hospital vector $`\boldsymbol{\beta}_{\text{W},g} = (\beta_{\text{W},0,g}, \beta_{\text{W},1,g})^\top \in \mathbb{R}^q`$ ($`q \in \{1, 2\}`$), profiling out nuisance vector $`\boldsymbol{\eta}_{\text{nuis},g} = (\beta_{\text{B},g}, \gamma_g^\top, u^\top)^\top`$ (dropping $`u`$ identically when $`\hat{\tau}^2 = 0`$).

---

### 2.3 Exact $`O(N + H^2)`$ Fubini Cached Risk-Set Algebra & Bare-Metal C++17 OpenMP + FMV Newton Polish

Precompute once from the converged gene-free null fit $`(\hat{\gamma}, \hat{u}, \hat{\tau}^2)`$:
- Moment cumulative hazards $`H_0^{(k)}(m) = \sum_{m'=1}^m g_{m'}^k \Delta H_0(m')`$ and patient exposures $`\Lambda_i^{(k)} = w_i H_0^{(k)}(m(i))`$ for $`k \in \{0, 1, 2\}`$ ($`H_0^{(k)}(0) := 0`$);
- Dual martingale residuals $`M_i^{(0)} = \delta_i - \Lambda_i^{(0)}`$ and $`M_i^{(1)} = \delta_i g_{m(i)} - \Lambda_i^{(1)}`$ (with $`g_0 := 0`$);
- Covariate risk-set projections $`D_{z,i}^{(k)} = \Lambda_i^{(k)} q_{z,i} - w_i \sum_{m=1}^{m(i)} g_m^k \Delta H_0(m) \bar{Z}_m \in \mathbb{R}^{N \times r_z}`$;
- Hospital null martingale sums $`M_{\text{hosp},h}^{(0)} = \sum_{i \in \mathcal{I}_h} M_i^{(0)}`$, hospital nuisance Lin-Wei matrices $`U_{\text{hosp},\text{base}} = [U_{\text{hosp},\gamma}, \, U_{\text{hosp},u}^{\text{pen}}]`$ where $`(U_{\text{hosp},u}^{\text{pen}})_{h,h'} = \delta_{hh'}(M_{\text{hosp},h}^{(0)} - \hat{u}_h / \hat{\tau}^2) - \sum_{m=1}^M d_{m,h} \pi_{m,h'} + \sum_{i \in \mathcal{I}_h} w_i \sum_{m=1}^{m(i)} \Delta H_0(m) \pi_{m,h'}`$, and the $`\tau`$-scaled gene-free nuisance pseudoinverse $`K_{\text{base},0}^+`$.

In `v4.0`, the entire per-gene computational pipeline executes in `native/quickmaffs_survival.cpp` (`libquickmaffs_survival.so`) via four OpenMP + runtime-FMV C-ABI kernels (with an exact `< 1e-12`-parity pure-NumPy fallback when `backend="python"`):
1. **`quickmaffs_survival_mundlak_winsorize_f64`:** OpenMP per-gene `std::nth_element` median / MAD / IQR / nonzero-MAD winsorization and exact within-hospital re-centering.
2. **`quickmaffs_survival_fubini_batch_f64`:** Strict $`O(N + H^2)`$ single-pass suffix/prefix risk-set algebra, exact Fubini hospital cross-information, rank-1 bordered nuisance profiling, CR2 covariance, and $`O(H)`$ Cayley-Hamilton HTZ `eta_raw` + 1-df `df_BM` (works identically for all $`H`$, including $`H > 256`$, with zero $`O(MH)`$ dense allocations):

   ```math
   \mathcal{I}_{W_k, u_h, g} = \sum_{i \in \mathcal{I}_h} \left(\Lambda_i^{(k)} \tilde{x}_{ig}^{\text{W}} - w_i A_{m(i),g}^{(k)}\right), \qquad U_{h, \text{W}_k, g}^{(0)} = \sum_{i \in \mathcal{I}_h} \left(\tilde{x}_{ig}^{\text{W}} M_i^{(k)} - \delta_i g_{m(i)}^k \bar{x}_{m(i),g}^{\text{W}} + w_i A_{m(i),g}^{(k)}\right),
   ```

   ```math
   (H_{h, \text{WW}, g})_{ab} = \sum_{i \in \mathcal{I}_h} \left(\Lambda_i^{(a+b)} (\tilde{x}_{ig}^{\text{W}})^2 - 2 w_i \tilde{x}_{ig}^{\text{W}} A_{m(i),g}^{(a+b)} + w_i B_{m(i),g}^{(a+b)}\right).
   ```

3. **`quickmaffs_survival_stage_a_polish_f64` (Stage A Restricted-Null Polish):** Whenever $`|U_{\text{B},g}^{(0)}| / \sqrt{\max(\mathcal{I}_{\text{BB},g}, 10^{-12})} > 1.5`$ and $`s_{\text{B},g} > 10^{-10}\max(\mathcal{I}_{\text{BB},g}, 1.0)`$, solves the exact gene-specific restricted-null penalized Breslow MLE $`(\hat{\beta}_{\text{B},g}^{(0)}, \hat{\gamma}_g^{(0)}, \hat{u}_g^{(0)})`$ at $`\boldsymbol{\beta}_{\text{W},g} = \mathbf{0}`$ in parallel across genes using Cholesky + Householder-QL pseudoinverse.
4. **`quickmaffs_survival_stage_b_polish_f64` (Stage B Full Time-Varying Breslow Polish):** Whenever $`\|\hat{\boldsymbol{\beta}}_{\text{W},g}\|_2 > 0.35`$, solves the exact joint penalized Breslow MLE $`(\hat{\boldsymbol{\beta}}_{\text{W},g}, \hat{\beta}_{\text{B},g}, \hat{\gamma}_g, \hat{u}_g)`$ with time-varying linear predictor $`\eta_{mi} = (\beta_{\text{W},0} + \beta_{\text{W},1} g_m)\tilde{x}_{ig}^{\text{W}} + \beta_{\text{B}} x_{ig}^{\text{B}} + q_{z,i}^\top \gamma + u_{h(i)}`$:
   - For $`q = 1`$, uses an exact $`O(N + M H + H^2)`$ time-invariant backward/forward sweep (zero $`O(M N)`$ exponentials).
   - For $`q = 2`$, streams event rows $`m = 0, \dots, M-1`$ over active risk sets $`i \ge \text{first\_ev\_idx}[m]`$ in L1 cache (zero `(M, N)` heap allocations) using runtime-dispatched AVX-512F+FMA / AVX2+FMA vectorized Cody-Waite degree-12 `exp` (`< 1e-15` rel error on `[-30, 30]`) and FMA accumulation kernels (`stage_b_eval_row_avx512`, `stage_b_accum_lam_q2_avx512`, `stage_b_accum_lw_q2_avx512`, `sym_rank1_sub_avx512`), plus the exact algebraic nuisance identities $`E_{\text{mh}}^\top \Pi = \mathrm{diag}(\Lambda_{\text{hosp}}) - \mathcal{I}_{uu}`$ and $`H_{\text{ind}}^\top (E_{mi}^\top \bar{Z}) = (\Pi^\top \mathrm{diag}(d_m)) \bar{Z}`$.
   - Enforces risk-set-masked overflow and separation convergence guards ($`\max_{\mathcal{R}_m} |\eta_{mi}| < 18.0`$, $`\|\nabla\|_\infty \le 10^{-4}`$, and step convergence $`\|\Delta\theta\|_\infty \le 0.05`$ on non-zero-gradient exit), falling back cleanly to the bounded Stage A / 1-step null-score estimate under complete separation.

---

### 2.4 2-df Approximate Hotelling-HTZ Cluster-CR2, `matrix_eb_cr2`, and Spec 07.4 `EL-SPA-CR2`

Let $`S_{h,g} = \mathcal{I}_{\text{WW},g}^{-1/2} H_{h,\text{WW},g} \mathcal{I}_{\text{WW},g}^{-1/2} \in \mathbb{S}_+^{q \times q}`$ be hospital $`h`$'s symmetric working within-hospital leverage block (eigenvalues clamped strictly below $`1 - 10^{-8}`$). Define $`A_{h,g} = (I_q - S_{h,g})^{-1/2}`$ and $`M_{h,g} = S_{h,g} (I_q - S_{h,g})^{-1/2}`$. The CR2 deleveraged residual and sandwich covariance are:

```math
\mathbf{g}_{h,g}^{\text{fit}} = \begin{cases} \mathcal{I}_{\text{prof},g}^{-1/2} U_{h,\text{prof},g} - S_{h,g} \mathcal{I}_{\text{prof},g}^{1/2} \hat{\boldsymbol{\beta}}_{\text{W},g} & \text{(null-score 1-step)}, \\ \mathcal{I}_{\text{prof},g}^{-1/2} U_{h,\text{prof},g}^{\text{fit}} & \text{(converged full MLE)}, \end{cases}
```

```math
\mathbf{e}_{h,g}^{\text{CR2}} = \mathcal{I}_{\text{prof},g}^{-1/2} A_{h,g} \mathbf{g}_{h,g}^{\text{fit}}, \qquad V_{\text{CR2},g} = \sum_{h=1}^H \mathbf{e}_{h,g}^{\text{CR2}} (\mathbf{e}_{h,g}^{\text{CR2}})^\top.
```

**Exact $`O(H)`$ Cayley-Hamilton HTZ Degrees of Freedom ($`q = 2`$):**
Using $`(\mathrm{tr}(M_h M_{h'}))^2 + \mathrm{tr}((M_h M_{h'})^2) = 2 (\mathrm{tr}(M_h M_{h'}))^2 - 2 \det(M_h) \det(M_{h'})`$, the Pustejovsky-Tipton (2018) Isserlis Frobenius denominator $`F_{\text{Isserlis},g}^2`$ and $`\eta_{\text{raw},g} = q(q + 1) / F_{\text{Isserlis},g}^2`$ evaluate exactly in $`O(H)`$ time. After `matrix_eb_cr2` moderation ($`V_{\text{post},g}, \eta_{\text{post},g}, \text{df}_{\text{PH},g}, \text{df}_{\text{cross},g}`$):
- **2-df Omnibus PH + Crossing-Hazard Test ($`q = 2`$):** $`F_{\text{2df},g} = \frac{\eta_{\text{post},g} - 1}{2 \eta_{\text{post},g}} \hat{\boldsymbol{\beta}}_{\text{W},g}^\top V_{\text{post},g}^{-1} \hat{\boldsymbol{\beta}}_{\text{W},g}`$, $`p_{\text{2df},g} = S_{F(2, \eta_{\text{post},g} - 1)}(F_{\text{2df},g})`$.
- **Marginal 1-df PH and Crossing-Hazard Tests:** $`t_{\text{PH},g} = \hat{\beta}_{\text{W},0,g} / \sqrt{(V_{\text{post},g})_{00}}`$ and $`t_{\text{cross},g} = \hat{\beta}_{\text{W},1,g} / \sqrt{(V_{\text{post},g})_{11}}`$ against two-sided Student-$`t`$.
- **Spec 07.4 CR2-Studentized Double-Saddlepoint `EL-SPA-CR2` (`el_spa_cr2` / `quickmaffs_el_spa_cr2_f64`):**
  On active hospitals $`\mathcal{H}_{+,g} = \{h : d_{h,g} > 10^{-8}\}`$ ($`d_{h,g} = w_{h,g} / \sum_{h'} w_{h',g}`$, normalized via $`w_{\max}`$ scaling to avoid precision overflow/underflow), form $`H_1`$-deleveraged innovations $`\tilde{u}_{h,g}^{\text{raw}} = e_{h,g}^{\text{CR2}} / \sqrt{d_{h,g} V_{\text{CR2},g}}`$ Winsorized at $`\pm c_u`$ ($`c_u = 4.0`$) and normalized to $`\sum_{j \in \mathcal{H}_{+,g}} d_{j,g} \tilde{u}_{j,g}^2 = 1`$, exact 1-df Bell-McCaffrey $`\nu_{\text{BM},g} = \max(1, [\sum d_h^2 + (\sum m_h^2)^2 - \sum m_h^4]^{-1})`$ ($`m_h = d_h / \sqrt{\max(1 - d_h, 10^{-6})}`$), and blend weight $`\lambda_{\text{emp},g} = \mathrm{clip}((\nu_{\text{BM},g} - 2)/(\nu_{\text{BM},g} + 4), 0, 1)`$. Form the exact Gaussian-Rademacher convolution CGF:

  ```math
  K_{0,g}(\zeta) = (1 - \lambda_{\text{emp},g}) \frac{\zeta^2}{2} + \sum_{h \in \mathcal{H}_{+,g}} \ln\!\left(\sum_{j \in \mathcal{H}_{+,g}} d_{j,g} \cosh\!\left(\zeta \sqrt{\lambda_{\text{emp},g} d_{h,g}} |\tilde{u}_{j,g}|\right)\right)
  ```

  (evaluated cancellation-free via $`\mathrm{log1p}(\sum_j d_{j,g} \cdot 2\sinh^2(a_{hj}/2))`$ for $`m_h < 0.5`$ and shifted exponentials for $`m_h \ge 0.5`$). Solving the strictly increasing 1D log-scale ($`\theta_s = \ln s`$) double-saddlepoint equation $`K'_{0,g}(\hat{\zeta}_g) = \tau_g \hat{s}(\hat{\zeta}_g)`$ where $`\hat{s}(\zeta) = 2\nu_g / (\tau_g \zeta + \sqrt{(\tau_g \zeta)^2 + 4\nu_g^2})`$ and applying the sub-Gaussian finite-support cap $`w_{\text{adj},g} = \min(w_{\text{raw},g}, w_{\text{Gauss},g})`$ maps to $`p_{\text{EL-SPA},g} = 2 T_{\nu_g}(-\tau_{\text{eq},g})`$ (`p_el_spa` / `q_el_spa`, aliased to `p_el_spa_ph` / `q_el_spa_ph`, preserving `p_spa_ph` / `q_spa_ph` backwards-compatibly).

---

## 3. Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **Cluster Independence & Non-Degeneracy:** CR2, `SPA-CR2`, and `EL-SPA-CR2` assume independent hospitals/sites $`h = 1, \dots, H`$ after conditioning on baseline frailty $`u_h`$ and covariates $`Q_z`$. If patients are duplicated across clusters or all hospitals are identical copies ($`V_{\text{CR2},g} \le 10^{-12} V_{\text{model},g}`$), QuickMAFFS marks the gene `testable = False` (`p = 1.0`, `log_hr = 0.0`).
2. **Minimum Events, Multi-Patient Hospitals, and Within-Hospital Variance:**
   - Cohorts with $`< 10`$ total events (`min_events`) or $`< 2`$ hospitals containing $`n_h \ge 2`$ patients are neutralized (`insufficient_events=True`, all `testable = False`).
   - Singleton hospitals ($`n_h = 1`$) have $`\tilde{x}_{ih,g}^{\text{W}} = 0`$, contributing zero direct within-hospital martingale score while participating in shared risk-set denominators $`S_0(m)`$.
   - Features that are constant within every hospital (pure between-hospital batch variables) have zero within-hospital identifying variation and are strictly neutralized (`testable = False`).
   - Crossing-hazard 2-df mode requires $`D \ge 20`$ events (`min_crossing_events`) and $`\sigma_{\text{KM}} > 10^{-12}`$ (auto-downgrading to 1-df Mundlak PH otherwise).
3. **Working Within-Hospital Leverage Block & Sparse Dominant Sites:**
   - When a single hospital owns nearly half of late-followup crossing information (e.g. Duke `TSS=B6` in TCGA-BRCA owns `48.6%` of $`\Lambda^{(2)}`$, giving median $`\eta_{\text{raw}} = 3.94`$), the 2-df HTZ test is intentionally conservative (null `FPR@0.05` `~0.012`) to prevent single-site false positives.
   - In `EL-SPA-CR2`, if one hospital carries $`\ge 99.5\%`$ of precision or $`H_{+,g} < 2`$, `el_spa_cr2` returns $`p = 1.0`$; when $`\nu_{\text{BM},g} \le 2`$, $`\lambda_{\text{emp},g} = 0`$ and `el_spa_cr2` reduces smoothly to exact Student-$`t_{\nu_g}`$.
4. **Proportional Hospital Baseline Hazards & Non-Informative Within-Hospital Censoring:**
   - Mundlak centering + shared-baseline frailty absorbs constant hospital expression shifts $`\Delta_{h,g}`$, time-constant hospital hazard multipliers $`\exp(u_h)`$, and hospital-specific differential censoring schedules $`C_{ih} \perp T_{ih} \mid (h, Q_z)`$.
   - If two hospitals have strongly crossing baseline hazard curves $`\lambda_{0,h_1}(t) / \lambda_{0,h_2}(t)`$ *and* distinct within-hospital expression distributions, cross-check against `run_survival_cr2(..., mode="v2", stratify_by_cluster=True)`.
5. **Monotone / Complete Separation Fallback:** During Stage B full Breslow Newton polish, if an extreme gene triggers monotone separation ($`\max_{\mathcal{R}_m} |\eta_{mi}| \ge 18.0`$, $`\|\nabla\|_\infty > 10^{-4}`$, or non-converging step $`\|\Delta\theta\|_\infty > 0.05`$), the polish discards the diverging iterate and reverts to the bounded Stage A / 1-step null-score estimate.

---

## 4. Independent Textbook Reference Script (`audits/verify_receipt_04_survival.py`)

`audits/verify_receipt_04_survival.py` blocks SciPy (`sys.modules["scipy"] = None`) and verifies six independent parity and invariance gates, including full C++17 OpenMP + FMV (`libquickmaffs_survival.so`) vs pure-Python Stage A/B polish and independent textbook Spec 07.4 `EL-SPA-CR2`:

| Verification Check | Observed Discrepancy | Threshold | Status |
|---|---:|---:|:---:|
| 1a. $`O(N + H^2)`$ Fubini vs $`O(MNH)`$ uncached event-loop (`tau^2 > 0`, 9 quantities) | **`8.53e-14`** | `< 1e-12` | PASS |
| 1b. Boundary `tau^2 = 0.0` (`u === 0` removed) parity | **`1.85e-13`** | `< 1e-12` | PASS |
| 1c. No-covariate (`r_z = 0`, `tau^2 = 0.0`) parity | **`7.82e-14`** | `< 1e-12` | PASS |
| 2. Constant-matched Laplace continuity $`\vert \ell_{\text{Lap}}(10^{-10}) - \ell_{\text{Lap}}(0)\vert `$ | **`3.00e-09`** | `< 1e-8` | PASS |
| 3a. Pre-Winsorization additive hospital offset invariance ($`\Delta \in [-500, 500]`$) | **`1.69e-13`** | `< 1e-12` | PASS |
| 3b. Strictly increasing time-axis invariance ($`t \mapsto e^{0.25 t} - 1 + 10^{-4}`$) | **`0.00e+00`** | `< 1e-12` | PASS |
| 4. Isolated Layer 2 `FeatureMathReceipt` replay (`verify_receipt_replay`, blocking `scipy` & `quickmaffs`) | `t_obs = 0.00e+00`, `p_spa = 3.77e-15` | `< 1e-12` | PASS |
| 5. C++17 OpenMP + FMV (`ISA=2`, `objdump` zmm-isolated) Stage A/B polish vs pure-Python (`q in {1,2}`, `tau^2 > 0 & 0`) | **`1.56e-13`** | `< 1e-12` | PASS |
| 6. Spec 07.4 `EL-SPA-CR2` native vs Python (`1.33e-15`), native vs textbook (`6.55e-15`), scale inv (`5.55e-16`), Gaussian limit (`3.47e-18`) | **`6.55e-15`** | `< 1e-12` | PASS |

All unit and regression suites (`tests/test_v4_survival.py`, `tests/test_v3_survival.py`, and `tests/test_v2_survival_and_matrix_eb.py`) pass `100%` (`43 passed`, `0` warnings) including zero-SciPy subprocess isolation and independent Codex `gpt-6.2-astra` QA regression coverage.

---

## 5. Finite-Sample Null Calibration Proof (`v4.0` Native Engine + `EL-SPA-CR2`)

### 5.1 Real-Cohort 5x Within-TSS Outcome Permutation Nulls (Full Genome, Production `polish=True`)

Each permutation independently shuffles `(time, event)` strictly within each TSS hospital using the locked cohort seed (preserving exact hospital censoring/event counts, clinical covariate distribution, and hospital gene-expression covariance structure while breaking true within-hospital gene-survival association):

| Cohort | Genes ($`G`$) | $`N`$ / $`E`$ / $`H`$ | Seed | `v4` 2-df 5x BH FPs (`null FPR@0.05`) | `v4` 1-df PH 5x BH FPs (`null FPR@0.05`) | `v4` SPA-CR2 5x BH FPs | `v4` EL-SPA-CR2 5x BH FPs (`mean FPR@0.05`) |
|---|---:|---|---:|---|---|---|---|
| **TCGA-BRCA** (frozen) | `16,292` | `1,073 / 151 / 40` | `200` | **`[0, 0, 0, 0, 0]`** (`0.006 - 0.027`, mean `0.012`) | **`[0, 0, 0, 0, 0]`** (`0.013 - 0.077`, mean `0.039`) | **`[0, 0, 0, 0, 0]`** | **`[0, 0, 0, 0, 0]`** (`0.0385`) |
| **TCGA-LUAD** (frozen) | `16,391` | `502 / 182 / 33` | `100` | **`[0, 0, 0, 0, 0]`** (`0.012 - 0.035`, mean `0.024`) | **`[0, 0, 0, 0, 0]`** (`0.016 - 0.052`, mean `0.031`) | **`[0, 0, 0, 0, 0]`** | **`[0, 0, 0, 0, 0]`** (`0.0309`) |
| **TCGA-KIRC** (held-out) | `16,192` | `531 / 175 / 20` | `301` | **`[0, 0, 0, 0, 0]`** (`0.002 - 0.008`, mean `0.006`) | **`[0, 0, 0, 0, 0]`** (`0.009 - 0.086`, mean `0.039`) | **`[0, 0, 0, 0, 0]`** | **`[0, 0, 0, 0, 0]`** (`0.0386`) |
| **TCGA-HNSC** (held-out) | `16,149` | `519 / 220 / 28` | `302` | **`[0, 0, 0, 0, 0]`** (`0.001 - 0.010`, mean `0.004`) | **`[0, 0, 0, 0, 0]`** (`0.020 - 0.056`, mean `0.033`) | **`[0, 0, 0, 0, 0]`** | **`[0, 0, 0, 0, 0]`** (`0.0330`) |
| **TCGA-LGG** (held-out) | `16,218` | `511 / 125 / 26` | `303` | **`[0, 0, 0, 0, 0]`** (`0.003 - 0.028`, mean `0.015`) | **`[0, 0, 0, 0, 0]`** (`0.005 - 0.083`, mean `0.026`) | **`[0, 0, 0, 0, 0]`** | **`[0, 0, 0, 0, 0]`** (`0.0258`) |
| **TCGA-LIHC** (held-out) | `15,483` | `364 / 129 / 37` | `304` | **`[0, 0, 0, 0, 0]`** (`0.001 - 0.003`, mean `0.002`) | **`[0, 0, 0, 0, 0]`** (`0.013 - 0.049`, mean `0.028`) | **`[0, 0, 0, 0, 0]`** | **`[0, 0, 0, 0, 0]`** (`0.0278`) |

Across all `6` TCGA cohorts (`30` full-genome within-TSS permutation runs) and all `4` estimators (`1-df PH`, `2-df Crossing`, `SPA-CR2`, `EL-SPA-CR2`), **`120 / 120` genome-wide evaluations yield exact `0` BH FDR `<= 0.05` false positives**.

### 5.2 Synthetic Hospital-Specific Differential Censoring Stress Nulls (10x Replicates Each)

Under severe hospital-varying censoring correlated with both hospital mortality frailty $`u_h \sim \mathcal{N}(0, 0.6^2)`$ and massive hospital RNA batch shifts ($`G = 500`$, $`H = 20`$, $`n_h \sim \mathrm{Unif}\{12, \dots, 35\}`$, seeds `1001..1010` Exponential and `1101..1110` Weibull $`k_h \sim \mathrm{Unif}(0.6, 2.2)`$):

| Censoring Regime (10x Replicates, $`G=500, H=20`$) | `v4` 2-df BH FPs (`mean FPR`) | `v4` 1-df PH BH FPs (`mean FPR`) | `v4` EL-SPA-CR2 BH FPs (`mean FPR`) | `v4` SPA-CR2 BH FPs (`mean FPR`) |
|---|---:|---:|---:|---:|
| Hospital-specific **Exponential** censoring + confounded RNA batch | **`[0] * 10`** (`0.0290`) | **`[0] * 10`** (`0.0418`) | **`[0] * 10`** (`0.0418`) | **`[0] * 10`** (`0.0556`) |
| Hospital-specific **Weibull** ($`k_h \in [0.6, 2.2]`$) censoring + confounded RNA batch | **`[0] * 10`** (`0.0336`) | **`[0] * 10`** (`0.0424`) | **`[0] * 10`** (`0.0424`) | `9/10` zero (`1` single FP; `0.0482`) |

Combining all `30` TCGA permutations + `20` synthetic hospital-censoring nulls (`50 / 50` unique null runs), `v4` 1-df PH, `v4` 2-df Crossing, and `v4` `EL-SPA-CR2` each achieve **`50 / 50` exact `0` BH FPs** (mean null `FPR@0.05` strictly `<= 0.043`).

---

## 6. Paired `v4` vs `v3` & `v2` Empirical Summary (All 6 Full-Genome TCGA Cohorts)

### 6.1 Full-Genome Discovery & Bare-Metal Runtime Speedup (`is_counts=True`, `eb_mode="matrix_eb"`, `polish=True`)

All runs evaluate the full protein-coding genome (`>= 10` counts in `>= 20%` of primary tumors, clinical `age`). `v4` native timings are shown for default OpenMP threads (with 4-thread `n_threads=4` apple-to-apple comparison to `v3`'s `OMP_NUM_THREADS=4` in parentheses):

| Cohort (Split) | $`\hat{\tau}^2`$ ($`\Delta\ell_{\text{Lap}}`$) | `v2` `strata(TSS)` `BH05` | `v3`/`v4` 1-df PH `BH05` (`p<=1e-3` / `1e-4`) | `v3`/`v4` SPA-CR2 `BH05` (`p<=1e-3` / `1e-4`) | `v4` **EL-SPA-CR2** `BH05` (`p<=1e-3` / `1e-4`) | `v3`/`v4` 2-df `BH05` (`p<=1e-3`) | `v3` Runtime `1-df` / `2-df` | `v4` Native Runtime `1-df` / `2-df` (`4t`) | `2-df` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TCGA-BRCA** (frozen) | `0.140` (`+5.76`) | `0` | `0` (`3` / `1`) | `0` (`32` / `2`) | `0` (`3` / `1`) | `0` (`0`) | `5.13s` / `7.96s` | `2.53s` / `2.68s` (`2.06s` / `2.36s`) | **`3.0x`** (`3.4x` at 4t) |
| **TCGA-LUAD** (frozen) | `0.127` (`+2.45`) | `448` | **`709`** (`440` / `66`) | `571` (`351` / `48`) | **`696`** (`433` / `65`) | `0` (`137`) | `2.72s` / `4.86s` | `1.29s` / `1.70s` (`1.54s` / `2.15s`) | **`2.9x`** |
| **TCGA-KIRC** (held-out) | `0.212` (`+4.72`) | `4,101` | **`4,608`** (`1,497` / `208`) | `143` (`253` / `94`) | **`4,604`** (`1,490` / `204`) | `0` (`180`) | `17.99s` / `83.58s` | **`1.20s` / `2.68s`** (`1.36s` / `2.88s`) | **`31.2x`** (`29.0x` at 4t) |
| **TCGA-HNSC** (held-out) | `0.164` (`+6.31`) | `0` | `0` (`11` / `0`) | `0` (`58` / `7`) | `0` (`11` / `0`) | `0` (`0`) | `2.15s` / `3.54s` | `0.99s` / `1.33s` (`1.08s` / `1.44s`) | **`2.7x`** |
| **TCGA-LGG** (held-out) | `0.229` (`+5.77`) | `4,175` | **`5,479`** (`1,811` / `381`) | **`6,911`** (`2,925` / `1,311`) | **`5,472`** (`1,806` / `379`) | **`1,271`** (`254`) | `28.15s` / `157.01s` | **`1.57s` / `2.75s`** (`2.17s` / `4.57s`) | **`57.1x`** (`34.4x` at 4t) |
| **TCGA-LIHC** (held-out) | `0.530` (`+19.99`) | `0` | `0` (`0` / `0`) | **`2`** (`35` / `2`) | `0` (`0` / `0`) | `0` (`0`) | `1.92s` / `3.98s` | `1.96s` / `2.50s` (`1.55s` / `2.63s`) | **`1.6x`** |

**Key `v4.0` Architectural Takeaways:**
1. **`31x` to `57x` Bare-Metal Stage B Speedup at Exact Discovery Parity:** Every single `v3` BH discovery count (`LUAD 709`, `KIRC 4,608`, `LGG 5,479` 1-df & `1,271` 2-df) and polish count (`KIRC 2,579`, `LGG 5,008`) is preserved identically while `TCGA-LGG` 2-df drops from **`157.01s` to `2.75s`** (`57.1x` faster) and `TCGA-KIRC` 2-df drops from **`83.58s` to `2.68s`** (`31.2x` faster). Every full-genome TCGA cohort now completes in **`< 3s`**.
2. **`32.2x` `EL-SPA-CR2` Rescue on Leverage-Skewed `TCGA-KIRC`:** By replacing unstudentized Rademacher magnitude conditioning with Spec 07.4 $`H_1`$-deleveraged Gaussian-Rademacher double-saddlepoint `EL-SPA-CR2`, `TCGA-KIRC` lifts from **`143` (`SPA-CR2`) to `4,604` (`EL-SPA-CR2`)** (`+125` on `TCGA-LUAD`: `571 -> 696`), with exact **`0 / 30`** TCGA permutation FPs and **`0 / 20`** synthetic censoring FPs.
3. **Complementary Roles of `SPA-CR2` vs `EL-SPA-CR2`:** Because `EL-SPA-CR2` applies the sub-Gaussian cap $`w_{\text{adj}} = \min(w_{\text{raw}}, w_{\text{Gauss}})`$, its $`p`$-values are strictly at least as conservative as moderated Student-$`t_{\nu_{\text{ref}}}`$ while providing non-parametric heavy-tail protection; `p_spa_ph` / `q_spa_ph` remains available alongside `p_el_spa` / `q_el_spa` for unmoderated Rademacher sign-flip verification on extreme-frailty cohorts (`LGG`, `LIHC`).

### 6.2 Canonical TCGA-BRCA Crossing-Hazard Genes (`v4` vs `v2`)

On the 11 Wave 0 canonical TCGA-BRCA genes (`audits/v3_wave0_forensics_receipt.md`, Section 3.2), `v4` preserves the exact crossing-hazard recovery (`BCL2` `p_2df = 0.00982`, `ESR1` `p_2df = 0.0485`, `GATA3` `p_cross = 0.0464`) alongside `EL-SPA-CR2`:

| Gene | `v2` `strata` $`p`$ | `v4` 2-df $`p`$ ($`F_{\text{2df}}`$) | `v4` Cross $`p`$ ($`\hat{\beta}_{\text{W},1}`$) | `v4` 1-df PH $`p`$ ($`\hat{\beta}_{\text{W},0}`$) | `v4` SPA-CR2 $`p`$ | `v4` EL-SPA-CR2 $`p`$ | Biological Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| **`BCL2`** | `0.0799` | **`0.00982`** (`6.50`) | **`0.00385`** (`-0.396`) | `0.0743` (`-0.231`) | `0.0448` | `0.0743` | Strong early protective crossing (`8.1x` sharper $`p`$ vs `v2` `strata`) |
| **`ESR1`** | `0.1071` | **`0.0485`** (`3.86`) | **`0.0225`** (`-0.238`) | `0.1190` (`-0.156`) | **`0.0247`** | `0.1190` | Canonical ER+ early protective / late flat crossing recovered |
| **`GATA3`** | `0.2060` | `0.1065` (`2.68`) | **`0.0464`** (`-0.192`) | `0.2262` (`-0.114`) | `0.0873` | `0.2267` | Luminal crossing signature (`p_cross < 0.05`, `1.9x` sharper 2-df) |
| **`FOXA1`** | `0.8051` | `0.2575` (`1.52`) | `0.0951` (`-0.161`) | `0.7436` (`-0.037`) | `0.7485` | `0.7436` | Pure crossing (`v2` `strata` blind at `0.805`, `3.1x` sharper) |
| **`PGR`** | `0.0974` | `0.1194` (`2.52`) | `0.0654` (`-0.186`) | `0.1116` (`-0.170`) | `0.0783` | `0.1117` | Consistent early protective crossing direction (`beta_1 = -0.186`) |
| **`CD8A`** | `0.0561` | `0.0533` (`3.66`) | `0.0917` (`-0.194`) | `0.0595` (`-0.226`) | `0.0967` | `0.0595` | Immune protective across early + mid horizon |
| **`AURKA`** | `0.0436` | `0.1090` (`2.65`) | `0.1605` (`+0.124`) | **`0.0490`** (`+0.185`) | **`0.0472`** | **`0.0490`** | Proliferation deleterious PH + early trend |
| **`MKI67`** | `0.0799` | `0.1902` (`1.91`) | `0.3344` (`+0.078`) | `0.0754` (`+0.166`) | **`0.0198`** | `0.0754` | Proliferation deleterious PH recovered by `SPA-CR2` |
| **`PARP3`** | `1.35e-4` | `1.68e-3` (`10.63`) | `0.3174` (`-0.128`) | **`7.63e-5`** (`-0.455`) | `4.91e-4` | **`7.63e-5`** | Pure PH top BRCA hit (`1.8x` sharper in `v4` 1-df & EL-SPA vs `v2`) |
| **`SERPINA1`** | `3.35e-4` | `5.16e-3` (`8.09`) | `0.9610` (`+0.004`) | `3.85e-4` (`-0.374`) | `1.07e-3` | `4.10e-4` | Pure PH hit (`beta_1 = +0.004`, zero crossing) |
| **`ERBB2`** | `0.7758` | `0.5018` (`0.73`) | `0.2602` (`-0.129`) | `0.8987` (`+0.012`) | `0.8632` | `0.8987` | Null control (HER2-targeted era treatment confounding) |
