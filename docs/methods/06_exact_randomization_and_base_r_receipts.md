# Section 6: Exact Finite-Sample Randomisation, Saddlepoint (`EL-SPA`) & Copy-Paste Base-R Receipts

> **Audience: For Biostatisticians & Methodologists.**
> For quickstart usage, see [Section 6 of the README](../../README.md#6-base-r-math-receipts).
> Navigation: [Prev: Section 5](05_clinical_proteomics.md) | [Method Notes Index](README.md)

This note explains how QuickMAFFS builds exact small-cluster p-values from a unified per-donor score matrix (`DonorEvidence`), why flipping signs on linear cluster sums gives the exact same ordering as studentised $`t`$-statistics (because $`\sum s_d^2`$ stays constant under sign flips), why both standard sign-flips and classical Owen Empirical Likelihood fail on unbalanced hospital clusters (leading to `EL-SPA-CR2`), and how two explicit audit layers replace black-box trust.

---

## 1. Why Asymptotic $`t`$-Tests & Black-Box C++ Engines Fall Short

When an analysis has only $`P = 5`$ to $`20`$ independent clusters (patients, hospitals, CRISPR guides, TMT plexes), three subtle problems appear:

1. **Small-cluster $`t`$-approximation error:** Heavy-tailed or skewed cluster scores break Student-$`t`$ tail assumptions, yet naive Monte Carlo permutations are slow across 20,000 features and non-deterministic if poorly seeded.
2. **Heterogeneous cluster leverage:** Real multi-centre clinical cohorts have wildly imbalanced cluster sizes (e.g. 4 hospitals carrying 87% of deaths and 9 hospitals carrying 0 deaths). Standard sign-flip randomisation loses nearly all power under $`H_1`$ because those 4 large hospitals absorb the true effect into the flip variance and dominate the finite sign-flip grid, whereas classical Owen Empirical Likelihood explodes under $`H_0`$ whenever those same 4 hospitals happen to share a sign and pinch zero against the edge of the convex hull.
3. **Auditability:** No biostatistician should be asked to trust a compiled C++20/SIMD engine on faith. QuickMAFFS therefore replaces black-box trust with two explicit audit layers: **Layer 1** (independent zero-SciPy textbook Python reference scripts auditing the underlying GLM, Fine-Gray, quadrature, and streaming derivations directly on raw matrices, complemented by external R `survival::finegray`, `survival::coxph`, and Base-R CR2 parity benchmarks) and **Layer 2** (per-discovery receipts exporting each feature's orthogonalised cluster scores plus a standalone script that executes in vanilla `Rscript --vanilla` with zero installed packages).

---

## 2. What We Tried First That Broke

1. **Unstudentised Rademacher `SPA-CR2` on `TCGA-KIRC` (`H = 20` hospitals):** On `TCGA-KIRC` (`N = 531`, `175` deaths, `16,192` genes), four hospitals (`B0: 70`, `BP: 39`, `CJ: 26`, `CZ: 17`) hold `86.9%` of all deaths while 9 sites have `0` deaths. Conditioning directly on uncentred $`|s_{h,g}|`$ absorbed $`H_1`$ signal into the null variance ($`H_{\text{eff}} \approx 4.1`$), stalling `spa_signflip_cr2` at **`143` BH genes** vs `4,608` 1-df Mundlak-Frailty hits.
2. **Naive Owen Empirical Likelihood on the same KIRC leverages:** Replacing sign-flips with classical Owen EL solved the $`H_1`$ variance absorption, and immediately exploded under $`H_0`$. Under Gaussian $`H_0`$ with KIRC leverages ($`d_1 = 0.40, d_2 = 0.22, d_3 = 0.15, d_4 = 0.10`$), with probability $`2(1/2)^4 = \mathbf{12.5\%}`$ ($`\approx 2,024`$ null genes), the top 4 sites share the same sign while tiny sites sit near $`-m_-`$, slamming Owen's Lagrange multiplier $`\hat\lambda \uparrow 1/m_-`$ into the convex-hull boundary and producing thousands of false positives. **Fix:** `EL-SPA-CR2` (Section 3.3 below), which recovered **`4,604` BH discoveries** (`32.2x` lift over `143`) with **`[0, 0, 0, 0, 0]`** BH FPs across all 5 within-TSS permutation nulls (`50/50` unique survival runs clean).
3. **Unstudentised two-arm permutations under unequal arm sizes + heteroskedasticity:** Unlike balanced arms ($`n_1 = n_0`$) or sign-flips, when $`n_1 \ne n_0`$ and arm variances differ, the Welch $`t`$-statistic is **not** a monotone function of $`|\sum_{i \in A_1} u_i|`$. **Fix:** `studentized="auto"` engages Chung & Romano (2013) Welch-Satterthwaite studentised permutation whenever $`n_1 \ne n_0`$ and $`\min(n_0, n_1) \ge 3`$, ranking permutations by the exact two-sided Welch-$`t`$ p-value (necessary because Welch degrees of freedom $`\nu_W(\pi)`$ vary across permutations).
4. **Two-arm LOO timeouts and `loo_se` divergence:** On large-donor cohorts (e.g. 80-donor `TCGA-UVM`), `leave_one_donor_out` previously attempted exact permutation enumeration on every jackknife drop, stalling for minutes; and our initial analytical fallback diverged from exact permutation `loo_se` under `studentized=True`. **Fix:** Switch `method="auto"` cleanly to analytical Welch/Student-$`t`$ whenever $`\binom{P-1}{k_{\text{small}}} > \text{max\_flips}`$ while using the exact same power-of-2-scaled Welch variance formula (`rtol = 1e-12` parity between exact and analytical modes), and validate `max_flips`, `seed`, `backend`, and singleton post-LOO arms up front.

---

## 3. The Mathematics That Actually Worked

### 3.1 Exact Gray-Code Sign-Flip ($`P \le 18`$) & the Studentised Monotonicity Theorem
All 10 modalities export a unified Structure-of-Arrays (SoA) `DonorEvidence` tensor `orth_scores` of shape `(P, G)` so consecutive feature lanes within each donor are unit-stride for SIMD (`__m512d` / `__m256d`).

Why does fast $`O(1)`$-update linear Gray-code enumeration give **exact studentised $`t`$-statistic randomisation** for free? For any donor score vector $`s_{\cdot g} \in \mathbb{R}^P`$ and any Rademacher sign flip $`\varepsilon \in \{\pm 1\}^P`$, the sum of squares $`Q_g = \sum_{d=1}^P (\varepsilon_d s_{dg})^2 = \sum_{d=1}^P s_{dg}^2`$ is strictly $`\varepsilon`$-invariant. With $`T_g(\varepsilon) = \sum_{d=1}^P \varepsilon_d s_{dg}`$, the one-sample studentised $`t`$-statistic obeys:

```math
t_{\text{pair},g}^2(\varepsilon) = \frac{(P - 1)\,T_g(\varepsilon)^2}{P\,Q_g - T_g(\varepsilon)^2}.
```

Because $`f(x) = (P-1)x / (P Q_g - x)`$ is strictly increasing on $`[0, P Q_g)`$, $`|t_{\text{pair},g}(\varepsilon)| \ge |t_{\text{pair},g}(\mathbf{1})| \iff |T_g(\varepsilon)| \ge |T_g(\mathbf{1})|`$ identically. Fixing donor 0 at $`+1`$ halves the space to $`2^{P-1}`$; power-of-2 `frexp`/`ldexp` scaling preserves exact IEEE-754 mantissa bits on ties; and a two-level Gray code (unrolled 6-bit inner loop inside an outer exact-recomputation loop across 32-feature L1 tiles) eliminates floating-point drift across all $`2^{17} = 131,072`$ flips, returning exact conservative $`p_{\text{exact}} = (b_{\text{strict}} + b_{\text{tie}})/2^{P-1}`$, Lancaster mid-$`p`$ $`(b_{\text{strict}} + 0.5\,b_{\text{tie}})/2^{P-1}`$, and the active-donor support floor $`2^{1 - P_{\text{eff}}}`$ where $`P_{\text{eff}}`$ counts clusters with non-zero score.

For two-arm designs (`exact_perm_2arm_cr2`), a branchless precomputed **revolving-door** combinatorial Gray code (`RevDoorPlan`, visiting all $`\binom{P}{n_1}`$ subsets by swapping exactly one element per step, with exact checkpoint refresh every 128 swaps and balanced-arm complement halving when $`n_0 = n_1`$) runs exact pooled-$`t`$ enumeration in SIMD, while automatically engaging Welch-Satterthwaite studentised permutation when $`n_0 \ne n_1`$ and $`\min(n_0, n_1) \ge 3`$.

### 3.2 Cancellation-Free Legendre Dual Lugannani-Rice `SPA-CR2`
For larger $`P`$, `spa_signflip_cr2` solves the exact Rademacher cumulant generating function (CGF) saddlepoint equation $`K'(\zeta) = \sum_d x_d \tanh(\zeta x_d) = \tau`$, where $`x_d = |u_d| > 0`$, $`S_1 = \sum_d x_d`$, $`S_+ = \sum_{u_d > 0} u_d`$, $`S_- = \sum_{u_d < 0} |u_d|`$, and $`\tau = |S_+ - S_-|`$. Near the convex-hull boundary ($`\tau > 0.5 S_1`$), subtracting $`S_1 - \tau`$ suffers catastrophic cancellation, so we switch to the **cancellation-free gap equation** $`\Delta(\zeta) = \sum_d \frac{2 x_d e^{-2\zeta x_d}}{1 + e^{-2\zeta x_d}} = \text{gap} = 2\min(S_+, S_-)`$ inside a guaranteed analytic interior bracket $`[\zeta_{\text{lo}}, \zeta_{\text{hi}}]`$.

To avoid cancellation in $`R(\hat\zeta) = \hat\zeta\tau - K(\hat\zeta)`$, we evaluate the non-negative **Legendre dual** $`R(\hat\zeta) = \sum_d g(\hat\zeta x_d) + \hat\zeta\,\text{rem}`$, where $`\text{rem} = \tau - K'(\hat\zeta)`$ keeps the tiny Newton residual explicit and $`g(v) = v\tanh v - \ln\cosh v \ge 0`$ uses an exact **12th-order** Taylor series (through $`v^{12}`$) for $`v < 0.1`$, `log1p(2*sinh^2(v/2))` on $`[0.1, 1.0)`$, and $`\ln 2 - \mathrm{log1p}(e^{-2v}) - 2v e^{-2v}/(1+e^{-2v})`$ on $`[1.0, 350]`$. Defining the standardised normal score $`z_0 = \tau / \sqrt{\sum_d x_d^2}`$ and the Lugannani-Rice signed deviance and Wald roots $`w = \mathrm{sgn}(\hat\zeta)\sqrt{2 R(\hat\zeta)}`$ and $`u = \hat\zeta\sqrt{K''(\hat\zeta)}`$, four smooth tail regimes span the full floating-point range without discontinuity:

1. **Origin 4th-order Edgeworth continuity** ($`z_0 < 10^{-4}`$),
2. **Small-$`w`$ Taylor continuity** ($`w < 10^{-4}`$, avoiding $`1/w - 1/u`$ cancellation),
3. **Standard Lugannani-Rice** ($`10^{-4} \le w \le 25`$): $`p_2 = 2[\Phi(-w) - \phi(w)(1/w - 1/u)]`$,
4. **Deep-tail Mills remainder** ($`w > 25`$): cancels the leading $`1/w`$ term of $`\Phi(-w)`$ analytically, preserving IEEE-754 subnormal tails down to $`2^{-1074} \approx e^{-744.44}`$,

strictly clamped to $`[2^{1 - P_{\text{eff}}}, 1.0]`$, with exact binomial handling on equal-magnitude lattices. Whenever a single dominant cluster score approaches or exceeds the sum of all remaining scores (locking the sign of the total to that one cluster), recursive Knuth-TwoSum **dominant-score peeling** (`spa_peel_dominant`, `_apply_near_dominant_spa_refinement`) strips off the dominant term analytically and applies the smooth saddlepoint to the remaining scores.

### 3.3 `EL-SPA-CR2`: Double-Saddlepoint on $`H_1`$-Free CR2 Innovations
To achieve both high power under $`H_1`$ and strict calibration under unbalanced cluster leverages (avoiding both Rademacher $`H_1`$ collapse and Owen EL convex-hull blowups), `el_spa_cr2` filters active clusters to precision share $`> 10^{-8}`$ before renormalising $`d_{h,g}`$ so $`\sum_{h \in \mathcal{H}_{+,g}} d_{h,g} = 1`$, and constructs **Winsorised $`H_1`$-invariant CR2 innovations** ($`c_u = 4.0`$):

```math
e_{h,g}^{\text{CR2}} = \frac{s_{h,g} - d_{h,g}\hat\theta_g}{\sqrt{\max(1 - d_{h,g},\; 10^{-6})}}, \qquad u_{h,g}^{\text{win}} = \mathrm{clip}\!\left(\frac{e_{h,g}^{\text{CR2}}}{\sqrt{d_{h,g} V_{\text{CR2},g}}},\; -c_u,\; c_u\right), \qquad u_{h,g} = \frac{|u_{h,g}^{\text{win}}|}{\sqrt{\sum_j d_{j,g}(u_{j,g}^{\text{win}})^2}}.
```

Under any pure $`H_1`$ mean shift $`s_{h,g} \mapsto s_{h,g} + d_{h,g}\Delta`$, $`e_{h,g}^{\text{CR2}}`$ and $`u_{h,g}`$ shift by **exactly `0.0`**. Weighting empirical innovations by $`\lambda_{\text{emp},g} = \mathrm{clip}((\nu_{\text{BM},g} - 2)/(\nu_{\text{BM},g} + 4), 0, 1)`$ yields a strictly valid Gaussian-Rademacher convolution CGF:

```math
K_{0,g}(\zeta) = \frac{1}{2}(1 - \lambda_{\text{emp},g})\zeta^2 + \sum_{h \in \mathcal{H}_{+,g}} \ln\!\left(\sum_{j \in \mathcal{H}_{+,g}} d_{j,g}\cosh\!\left(\zeta\sqrt{\lambda_{\text{emp},g} d_{h,g}}\, u_{j,g}\right)\right).
```

Profiling the studentised scale $`s = e^{\theta_s}`$ on the observed studentised statistic $`\tau_g = |\hat\theta_g| / \sqrt{V_{\text{ref},g}}`$ (using moderated reference variance $`V_{\text{ref},g}`$ when supplied, or $`V_{\text{CR2},g}`$ otherwise) yields the strictly monotone 1-D double-saddlepoint equation $`K'_{0,g}(\zeta) = \tau_g \hat s(\zeta)`$ with $`\hat s(\zeta) = 2\nu_g / (\tau_g \zeta + \sqrt{(\tau_g \zeta)^2 + 4\nu_g^2})`$ and signed double-saddlepoint root $`w_g^*`$. Both the C++20 and Python kernels then apply a **$`C^2`$-smooth quintic Hermite blend** ($`\phi(t) = t^3(10 - 15t + 6t^2)`$ on $`w_g^* \in [0.10, 0.30]`$) with upper $`\tanh`$ damping and a **sub-Gaussian cap** $`w_{\text{adj},g} \le w_{\text{Gauss},g}`$ (where $`w_{\text{Gauss},g}`$ is the exact Gaussian-null root mapping to the Student-$`t_{\nu_g}`$ p-value). Because tail probability decreases monotonically in $`w_{\text{adj},g}`$, this cap guarantees $`p_{\text{EL-SPA}} \ge p_t`$: `EL-SPA-CR2` widens tails under heavy-tailed cluster innovations and can never be anti-conservative relative to Student-$`t_{\nu_g}`$ (`0`-ulp Gaussian parity when $`w_{\text{adj}} = w_{\text{Gauss}}`$, `9.99e-16` native/Python parity, `6.33e-15` textbook parity).

### 3.4 Layer 2 Standalone Vanilla Base-R Verification Receipts
Clustered / donor-replicated domain wrappers export a `FeatureMathReceipt` (`quickmaffs/receipts.py`; unclustered longitudinal fits return `donor_evidence = None`, and non-exchangeable stratified splicing designs reject Layer 2 permutation replay explicitly) containing:
- The complete **Per-Unit Evidence Ledger** (`donor_id`, `n_obs`, `beta_d`, `precision_d`, `orth_score`, `loo_stat`, `loo_p`, `influence_pct`),
- Explicit verification scope (`cluster_score_replay` vs parametric summary),
- Standalone **pure-Python (NumPy-only)** and **vanilla Base-R (`render_replay_r`)** scripts requiring zero installed packages (`Rscript --vanilla`) that independently recompute the cluster score sum, exact randomisation / permutation counts (when within the exact enumeration budget), and `SPA-CR2` (including Knuth TwoSum peeling; non-exact sign-flip Base-R scripts replay `SPA-CR2` directly), verified end-to-end by `verify_receipt_replay()`. Leave-one-donor-out (LOO) jackknife influence is recorded in the exported Evidence Ledger rather than recomputed inside the standalone Base-R script.

---

## 4. Honest Boundaries

- **Exact randomisation floor:** With $`P = 5`$ paired donors, the smallest possible two-sided exact sign-flip p-value is $`2^{1-5} = 0.0625`$; with $`3`$ vs $`3`$ two-arm donors, $`\min p_{\text{exact}} = 2 / \binom{6}{3} = 0.10`$. No exact finite-sample test can beat the combinatorial support floor without parametric assumptions.
- **Extreme single-cluster dominance ($`\max_h d_{h,g} \ge 0.995`$ or $`H_{\text{act}} < 2`$):** `EL-SPA-CR2` intentionally neutralises to $`p = 1.0`$ rather than extrapolating from one dominant site.
- **Layer 2 receipt scope:** A Layer 2 Base-R receipt independently verifies the cluster score sum and exact randomisation / `SPA-CR2` p-values from the exported `DonorEvidence` scores (`scope = cluster_score_replay`), while LOO influence is carried in the exported ledger. Full raw-matrix GLM, Fine-Gray, quadrature, and streaming derivations are independently verified at Layer 1 (`audits/verify_receipt_01..12_*.py` and `quickmaffs verify`).

---

## 5. Code & Verification Map

- **Core Python & C++20:** [`quickmaffs/exact_inference.py`](../../quickmaffs/exact_inference.py), [`quickmaffs/survival_backend.py`](../../quickmaffs/survival_backend.py), [`quickmaffs/receipts.py`](../../quickmaffs/receipts.py), [`quickmaffs/_native_loader.py`](../../quickmaffs/_native_loader.py), [`native/quickmaffs_exact.cpp`](../../native/quickmaffs_exact.cpp), [`native/quickmaffs_survival.cpp`](../../native/quickmaffs_survival.cpp).
- **Zero-SciPy Verification:** [`audits/verify_all_receipts.py`](../../audits/verify_all_receipts.py), [`audits/verify_receipt_01_exact.py`](../../audits/verify_receipt_01_exact.py), [`tests/test_v508_receipts_and_exact.py`](../../tests/test_v508_receipts_and_exact.py), [`tests/test_v5_bulk_receipts.py`](../../tests/test_v5_bulk_receipts.py), [`tests/test_v5_blind_audit_polish.py`](../../tests/test_v5_blind_audit_polish.py).

---
[Prev: Section 5](05_clinical_proteomics.md) | [Method Notes Index](README.md)
