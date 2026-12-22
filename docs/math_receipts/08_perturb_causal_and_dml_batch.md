# Method Receipt 08: Hierarchical Guide-Clustered Causal Perturb-seq CR2, Closed-Loop CellGemma Concordance Bridge & Batched BLAS-DGEMM Cross-Modal DML-CR2

**Components:**
- `quickmaffs/plugins/perturb.py` (`run_perturb_v4_cr2`, `generate_perturb_feature_receipt`, backwards-compatible `run_perturb_cr2`)
- `quickmaffs/plugins/cellgemma.py` (`test_cellgemma_concordance_cr2`, also re-exported from `quickmaffs.plugins.perturb`)
- `quickmaffs/plugins/multiomic.py` (`_gcv_ridge_predict_batch`, `_batch_linear_multimask_oof`, `_bell_mccaffrey_df_contrasts_batch`, batched `run_crossmodal_dml_cr2`)

**Verification Scripts:** `audits/verify_receipt_08_perturb_causal.py`, `audits/verify_receipt_06_crossmodal.py`  
**Test Suites:** `tests/test_v4_perturb_and_dml.py`, `tests/test_v3_crossmodal_dml.py`, `tests/test_cellgemma_plugin.py`, `tests/test_multiomic.py`  
**Constraint Standard:** Strict zero SciPy (`sys.modules["scipy"] = None` verified), pure `NumPy`/`math` + native QuickMAFFS `libquickmaffs_exact.so` / `libquickmaffs_core.so`, deterministic IEEE-754 `float64`.

---

## 1. Plain-English Biological Problem

Pooled single-cell CRISPR Perturb-seq screens and closed-loop foundation-model perturbation validation face three unsolved failure modes beyond `v3.0`:

1. **Rogue Off-Target sgRNAs & Dead Guides Under Small $`K_T`$:** In a 4-guide CRISPR screen, one potent seed-sequence off-target guide (`+4.0 log2FC` while 3 sibling guides sit at `0.0`) can forge genome-wide false positives under unweighted guide-cluster inference, whereas one non-cutting dead guide (`0.0` while 3 sibling guides sit at `+0.8`) inflates guide variance and reduces on-target recall. Naively applying M-estimation with target-only MAD scale across $`K_T = 3..4`$ guides collapses the scale estimator toward zero whenever 2 random null guides coincide, inflating false positives under $`H_0`$.
2. **Uncalibrated Foundation-Model (`CellGemma`) Perturbation Audits:** Comparing observed Perturb-seq fold changes against frozen `CellGemma` predictions via gene-level Pearson correlation treats $`G`$ co-regulated genes as independent observations (inflating FPR from `0.05` to `0.74` under rank-10 co-expression!) and confounds generic lentiviral/Cas9 cutting stress with true target-specific trans-regulatory concordance.
3. **Genome-Wide Multi-Omic `DML-CR2` Throughput:** Running `v3.0` `run_crossmodal_dml_cr2` on `6,566` paired genes (`Gill 2014 SRP044668`) looped per feature in Python (`~21s-33s` unloaded, `67.0s` contended).

QuickMAFFS `v4.0.1` resolves all three via Spec 07.5 (`run_perturb_v4_cr2`, `test_cellgemma_concordance_cr2`, `generate_perturb_feature_receipt`) and batched BLAS-DGEMM `run_crossmodal_dml_cr2`, adding a wet-lab-driven `v4.0.1` sparse-arm and burst-cell hardening upgrade (discovered during real essential-gene knockout validation on Papalexi et al. 2021 ECCITE-seq).

---

## 2. Exact Mathematical Specification

### 2.1 Bipartite `(guide, donor)` Topology Classification & Capped-Simplex Arm Weights

Given kept cells (`target_mask | control_mask`) with disjoint target guides $`\mathcal{G}_T^{\text{raw}}`$ and control guides $`\mathcal{G}_C^{\text{raw}}`$ (empty donors dropped so $`D \ge 1`$ counts non-empty donors):
- **Within-Donor Identified Guide Regime (`regime="within_donor_guide"`):** Whenever $`D = 1`$ or at least one donor receives both target and control cells, the independent cluster unit is **guide** $`k \in \{1, \dots, K\}`$. All $`D - 1`$ centered donor fixed-effect indicators enter $`Q_0`$ alongside user covariates $`Z`$. In `v4.0.1`, donor-adjusted guide profiles $`\hat{\delta}_{k,g}`$ on active within-donor connected components (excluding isolated single-arm donor blocks) are constructed by **arm-blind two-way multiplicative Poisson Iterative Proportional Fitting (IPF)** (`_ipf_linear_guide_profiles`, up to `300` sweeps, convergence tolerance `1e-10`) using reliability-shrunk compositional exposures $`L_{k,d} = L_{\text{raw},k,d} \exp(\frac{n_{k,d}^2}{n_{k,d}^2 + 4} \ln(\text{sf}_{\text{unb}}/\text{sf}_{\text{lib}}))`$ (with depth-weighted exact covariate multipliers when $`Z`$ is supplied), followed by exact analytical Poisson Jensen de-biasing $`\hat{\delta}_{k,g} = \log_2((Y_{g,k} + 0.5)/(E_{g,k} + 0.5)) - B(E_{g,k})`$ (exact PMF sum for $`E < 50`$, 6th-order central-moment expansion for $`E \ge 50`$, `< 1e-6` error) and arm-symmetric $`\mathfrak{S}_K`$-equivariant support gating (`all(E_k > 0)`). Aggregating counts linearly across donors before the log-ratio eliminates both `1`-cell donor Jensen collapse and `log2(CP10K+1)` fold-change compression.
- **Strictly Donor-Nested Regime (`regime="donor_nested"`):** Whenever $`D \ge 2`$ and every donor receives exclusively target or exclusively control cells, donor fixed effects are collinear with arm and are excluded from $`Q_0`$; the independent experimental unit is **biological donor** $`k \equiv d \in \{1, \dots, D\}`$ ($`K_T = D_T, K_C = D_C`$).
- **Exact Capped-Simplex Breakdown Guard:** On each arm $`A \in \{T, C\}`$, raw unit cell counts are normalized and $`L_2`$-projected onto $`\{p_k \ge 0, \, p_k \le p_{\max}(K_A), \, \sum_k p_k = 1\}`$ with $`p_{\max}(K_A) = \min(0.45, 2.0 / K_A)`$ for $`K_A \ge 3`$ ($`0.75`$ for $`K_A = 2`$), setting $`\omega_{0,k} = K_A \tilde{p}_k`$ ($`\sum_{k \in \mathcal{G}_A} \omega_{0,k} = K_A`$). Even under `(1, 1, 100)` cell-count skew, no single guide can hold $`\ge 50\%`$ of an arm's weight.

### 2.2 Control-Anchored Heteroscedastic EB Scale, Burst-Cell Guard, Symmetric Tukey/Huber M-Estimation & SCR Floor

Centering $`\hat{\delta}_{k,g}`$ so weighted control-arm mean is `0`, form per-guide Poisson variance $`v_{\text{pois},k,g} = (\ln 2)^{-2} \max(E_{g,k}, 0.1) / (E_{g,k} + 0.5)^2`$, control-arm dispersion $`s^2_{C,g} = \frac{1}{K_C - 1}\sum_{k \in \mathcal{G}_C} \omega_{0,k} \hat{\delta}_{k,g}^2`$, and dimensionless control overdispersion ratio $`r_{C,g} = s^2_{C,g} / \bar{v}_{\text{pois},C,g}`$ (scale-homogeneous across 4 orders of magnitude in scRNA-seq gene depth). Applying upward-safe Smyth (2004) Empirical Bayes (`_smyth_eb_parameters_pure`, prior $`(d_{0,C}, \phi_{0,C})`$ with variance-scale `s0_c_sq` exported alongside `phi0_c`) yields $`\phi_{\text{eff},g} = \max(r_{C,\text{eff},g}, r_{C,\text{post},g}, 1.0)`$. Within each `(guide, donor)` stratum ($`n_{k,d} \ge 2`$), exact Huber-White single-cell sum-of-squares $`V_{\text{cell},g,k} = \sum_d \frac{n_{k,d}}{n_{k,d}-1}(S_{2,g,k,d} - Y_{g,k,d}^2 / n_{k,d})`$ supplies the burst-cell variance guard $`v_{\text{cell},k,g} = (\ln 2)^{-2} V_{\text{cell},g,k} / (\max(Y_{g,k}, E_{g,k}) + 0.5)^2`$, yielding heteroscedastic per-guide scale:

```math
\tilde{\sigma}_{k,g}^2 = \max\!\left(\phi_{\text{eff},g} \, v_{\text{pois},k,g}, \; v_{\text{cell},k,g}, \; 10^{-12}\right), \qquad \text{df}_{\text{bg}} = (K_C - 1) + \min(d_{0,C}, 20.0).
```

Under extreme essential-gene cell depletion (e.g., `48` surviving target cells vs `2,386` control cells), $`\tilde{\sigma}_{k,g}^2`$ automatically scales up by `30x` on sparse target guides so Tukey biweight never mistakes Poisson sampling noise for an outlier and never collapses target SE to the high-depth control floor; simultaneously, $`v_{\text{cell},k,g}`$ neutralizes single-cell transcriptional burst spikes (e.g., `28` UMIs in `1` of `240` cells).

By Proposition 07.5.1, M-estimation engages strictly when $`K_T \ge 3`$ (`robust_guides in {"tukey", "huber"}`; for $`K_T = 2`$ or `"none"`, weights stay $`w_{\psi} \equiv 1`$ using unweighted CR2 + LOGO diagnostics). For each arm $`A \in \{T, C\}`$ independently (initialized at weighted median, up to 25 IRLS steps, reverting smoothly to Huber $`c_H = 2.0`$ if total Tukey weight falls below $`0.25 \, \Omega_A`$ **or** fewer than `2` guides remain in support $`n_{\text{supp}} < 2`$, preventing a single high-weight guide from standing alone under real CRISPR cutting-efficiency heterogeneity):
- Tukey biweight ($`c_T = 4.685`$): exact analytical Gaussian constants $`\bar{\kappa}_1 = 0.757776`$, $`\bar{\kappa}_2 = 0.604448`$, $`\bar{\kappa}_2 / \bar{\kappa}_1^2 = 1.052635`$.
- Huber ($`c_H = 2.0`$): exact analytical Gaussian constants $`\bar{\kappa}_1 = 0.954500`$, $`\bar{\kappa}_2 = 0.920537`$, $`\bar{\kappa}_2 / \bar{\kappa}_1^2 = 1.010391`$.
- Effect $`\hat{\Delta}_{\text{M},g} = \hat{\mu}_{T,g} - \hat{\mu}_{C,g}`$ with surviving-guide support $`\mathcal{S}_A = \{k \in \mathcal{G}_A : w_{\psi,k,g} > 0.01\}`$, effective support count $`K_{\text{eff},A} = \max(|\mathcal{S}_A|, 2)`$, and upward-safe heteroscedastic & surviving-guide Street-Carroll-Ruppert variance floor:

```math
V_{A,g}^{\text{emp}} = \frac{K_A}{K_A - 1} \frac{\sum_{k \in \mathcal{G}_A} \omega_{0,k}^2 \tilde{\sigma}_{k,g}^2 \psi(u_{k,g})^2}{\left[\max\!\left(\sum_{k \in \mathcal{G}_A} \omega_{0,k} \max(\psi'(u_{k,g}), 0), \; 0.5 \, \bar{\kappa}_{1,g} \Omega_A\right)\right]^2}, \qquad V_{A,g}^{\text{floor}} = \frac{\bar{\kappa}_{2,A,g}}{\bar{\kappa}_{1,A,g}^2} \max\!\left(\sum_{k \in \mathcal{G}_A} \tilde{p}_k^2 \tilde{\sigma}_{k,g}^2, \; \frac{\sum_{k \in \mathcal{S}_A} \tilde{p}_k^2 \tilde{\sigma}_{k,g}^2}{\max(\sum_{k \in \mathcal{S}_A} \tilde{p}_k, 0.25)^2}\right),
```

```math
V_{\text{M},g} = \max\!\left(V_{T,g}^{\text{emp}} + V_{C,g}^{\text{emp}}, \; V_{T,g}^{\text{floor}} + V_{C,g}^{\text{floor}}\right) + \gamma_{\text{scale}}^2,
```

with conservative Satterthwaite df $`\nu_{\text{M},g} = \min(K_{\text{eff},T} + K_{\text{eff},C} - 2, \text{df}_{\text{CR2,base},g} + \min(d_{0,C}, 10.0), \text{df}_{\text{bg}})`$ when the floor binds and two-arm Welch-Satterthwaite df $`\ge \max(1, \min(K_T - 1, K_C - 1))`$ otherwise.

Vectorized leave-one-guide-out (LOGO) M-estimates $`\hat{\Delta}_{\text{M},g}^{(-k)}`$ plus raw guide-mean LOGO collapse detect rogue off-target guides (`off_target_outlier_flag`, `rogue_guide_mask`) even after Tukey biweight has neutralized $`\hat{\Delta}_{\text{M},g}`$ to `~0`. Exported `DonorEvidence` stores arm-label-blind pooled-MAD Huber-bounded unit profiles $`\tilde{\delta}_{k,g}`$ (strictly $`\mathfrak{S}_K`$-equivariant) powering `exact_perm_2arm_cr2` and Layer 2 `generate_perturb_feature_receipt` / `verify_receipt_replay`.

### 2.3 Closed-Loop `CellGemma` Concordance Bridge (`test_cellgemma_concordance_cr2`)

Enforcing `prediction_provenance in {"cellgemma_zero_shot", "foundation_frozen", "external_cohort"}` and excluding named `target_gene` by default (`exclude_target_gene=True`), on testable genes $`\mathcal{E}`$ ($`|\mathcal{E}| \ge 10`$):
1. Compute strictly $`\mathfrak{S}_K`$-permutation-invariant pooled-MAD-EB gene scales $`\tilde{\sigma}_{\text{pool},g}`$ across all $`K = K_T + K_C`$ units without accessing `arm_labels`.
2. Form inverse-variance weighted centered predictions $`\tilde{p}_g = p_g^{\text{CG}} - \bar{p}_w`$ ($`\bar{p}_w = \frac{\sum_{g \in \mathcal{E}} p_g^{\text{CG}} / \tilde{\sigma}_{\text{pool},g}^2}{\sum_{g \in \mathcal{E}} 1 / \tilde{\sigma}_{\text{pool},g}^2}`$, guaranteeing exact WLS slope $`\hat{\beta}_{\text{cal}} = +1.0`$ on any perfect prediction under arbitrary heteroscedasticity and exact cancellation of constant gene shifts while preserving `0`-ulp $`\mathfrak{S}_K`$ permutation invariance), unit-norm projection weights $`w_{\text{CG},g} = (\tilde{p}_g / \tilde{\sigma}_{\text{pool},g}) / \|\tilde{\mathbf{p}} / \tilde{\boldsymbol{\sigma}}_{\text{pool}}\|_2`$, and independent unit scores $`S_k = \sum_{g \in \mathcal{E}} w_{\text{CG},g} \hat{\delta}_{k,g} / \tilde{\sigma}_{\text{pool},g}`$.
3. Evaluate linearly commuting contrast $`\hat{\Theta}_{\text{CG}} = \bar{S}_T - \bar{S}_C`$, Welch-Satterthwaite $`p_{\text{CG,cr2}}`$, exact combinatorial permutation $`p_{\text{CG,exact}}`$ (`exact_perm_2arm_cr2`, primary whenever $`\binom{K}{K_T} \le \text{max\_perms}`$), magnitude calibration slope $`\hat{\beta}_{\text{cal}} = \hat{\Theta}_{\text{CG}} / \|\tilde{\mathbf{p}} / \tilde{\boldsymbol{\sigma}}_{\text{pool}}\|_2`$ ($`p_{\text{cal}}`$ testing $`\beta_{\text{cal}} = 1`$), mutually exclusive 5-way classification (`null_unconfirmed`, `discordant_opposite`, `concordant_calibrated`, `concordant_attenuated`, `concordant_amplified`), and Layer 2 `FeatureMathReceipt`.

Because $`\tilde{\boldsymbol{\sigma}}_{\text{pool}}`$ and $`\mathbf{w}_{\text{CG}}`$ are `0`-ulp invariant to all $`K!`$ unit permutations and any shared Cas9/vehicle cutting stress $`\boldsymbol{\mu}_{\text{stress}}`$ cancels identically in $`\bar{S}_T - \bar{S}_C`$, $`p_{\text{CG,exact}}`$ holds exact finite-sample Type I error $`\le \alpha`$ under arbitrary $`G \times G`$ gene covariance $`\Sigma_{\text{gene}} \succeq 0`$ (Theorem 07.5.2).

---

## 3. Explicit Assumptions & Failure Modes ("When NOT to Trust This")

1. **Two-Guide Libraries ($`K_T = 2`$):** One rogue off-target guide out of 2 is observationally unidentifiable from one dead guide (Proposition 07.5.1). `run_perturb_v4_cr2` disables M-downweighting at $`K_T = 2`$; inspect `off_target_outlier_flag` and `guide_concordance == 1.0`.
2. **High-MOI Multi-Guide Cells:** When single cells carry multiple sgRNAs simultaneously, pass co-transduced background guide indicators in `covariates` to prevent bystander leakage.
3. **Self-Target Cis-Knockdown in `CellGemma` Audits:** Always pass `target_gene` (`exclude_target_gene=True`, default) so cis-knockdown of the targeted transcript cannot mask failure of the predicted trans-regulatory network.
4. **External Provenance Required:** Passing in-sample or unsplit prediction vectors breaks exchangeability and is rejected with `ValueError`.
5. **Single-Guide Cap Scope, Paired Donor Permutation & Disconnected Imbalanced Components:** The `<= min(0.45, 2.0 / K_A)` simplex cap prevents any single ultra-deep guide from exceeding 50% of an arm's weight (`K_A >= 3`); simultaneous multi-guide extreme skews (e.g., 2 of 5 guides each 100x deeper) can still combine past 0.50. Likewise, `exact_perm_2arm_cr2` enumerates global two-arm unit assignments (for strictly paired 1-target + 1-control per-donor screens requiring donor-stratified sign-flips, apply `exact_signflip_cr2` to within-donor differences), and disconnected multi-donor guide libraries with imbalanced target:control guide ratios across donors should be designed with shared guides or balanced arm ratios across donors.

---

## 4. Independent Textbook Verification (`audits/verify_receipt_08_perturb_causal.py`)

`audits/verify_receipt_08_perturb_causal.py` enforces `sys.modules["scipy"] = None` and independently verifies capped-simplex projection, Schur two-way WLS donor-shift invariance, exact Tukey/Huber Gaussian constants and SCR variance floor, end-to-end rogue off-target rejection and 3/4 recovery, `test_cellgemma_concordance_cr2` textbook parity, `0`-ulp $`\mathfrak{S}_K`$ invariance, Cas9 stress cancellation, and isolated Layer 2 `verify_receipt_replay`:

```text
$ python audits/verify_receipt_08_perturb_causal.py
[PASS] 1. Capped-simplex (<=0.45, err=5.55e-17) & Schur two-way WLS donor invariance (err=7.77e-15)
[PASS] 2. Tukey/Huber M-estimator & SCR floor textbook parity (mu=0.00e+00, v_emp=0.00e+00, v_floor=1.53e-16, Tukey_ratio=1.0526, Huber_ratio=1.0104)
[PASS] 3. Perturb-seq v4 off-target neutralization (G0 LFC=-0.070, q=0.902, flagged=True) & recovery (3/4: 5/5 BH, 4/4: 5/5 BH, G5 LFC=+0.930, replay=True)
[PASS] 4. CellGemma concordance textbook parity (max_err=5.33e-15, S_K_invariance=0-ulp, Cas9_stress_err=3.20e-14, class=concordant_calibrated, replay=True)
```

---

## 5. Finite-Sample Null Calibration & Empirical Validation

### 5.1 Synthetic Multi-Guide Nulls & Adversarial Off-Target Stress

| Benchmark Regime | Design & Stress Condition | BH FPs (`q<=0.05`) | Nominal FPR (`p<=0.05`) | Key Finding |
| :--- | :--- | ---: | ---: | :--- |
| `10x` Synthetic Non-Targeting Nulls | `G=250`, `D=4` correlated donor batch (`SD=0.8`), `10x` guide cell skew (`4..40`/donor) | `[0]*10` (`0/2,500`) | mean `0.0324` (`max 0.052`) | `0` exact & parametric BH FPs; arm share capped `<= 0.45` |
| Adversarial Rogue Guide (`1/4` at `+4 LFC`) | `G=200`, `10` rogue null genes (`1/4` guides `+4 LFC`) | `0 / 10` | Neutralized (`med LFC = -0.020`) | `10/10` `off_target_outlier_flag`, `10/10` `rogue_guide_mask[:,0]` |
| Consistent `3/4` Target (`+0.8 LFC`, `1` dead) | `10` target genes (`3/4` guides `+0.8`, `1` dead `0.0`) | `7 / 10` recovered | `0/10` off-target flags | `med LFC = +0.693`; `9/10` recovered on `4/4` (`+0.757`) |
| `200`-Rep Rank-10 `G x G` + Cas9 Stress Null | `G=300`, `K_T=4, K_C=8`, rank-10 $`\Sigma_{\text{gene}}`$ + Cas9 stress | `12 / 200` (`p<=0.05`) | `0.060` vs **`0.740` naive Pearson** | `12.3x` reduction in false positives; `5/5` classes + replay PASS |

### 5.2 Real Single-Cell Count Validation: Kang 2018 PBMC `CD14+ Monocytes` (`8` Donors)

Evaluated on real 10x single-cell UMI counts from `$QUICKMAFFS_DATA_ROOT/kang2018_pbmc` (`2,766` expressed genes, `2,785` unstimulated control + `2,532` IFN-beta stimulated singlet `CD14+ Monocytes` across `8` independent human donors, simulating multi-guide assignments on real single-cell counts):

- **Real-Count Strictly Donor-Nested `4v4` Null (`ctrl` only, `regime="donor_nested"`):** **`0 / 2,763` BH FPs**, `FPR@0.05 = 0.0351`.
- **Real-Count Within-Donor Crossed `4v8` Guide Null (`ctrl` only, `regime="within_donor_guide"`):** **`0 / 2,763` BH FPs**, `FPR@0.05 = 0.0239`.
- **Real IFN-beta `4v8` Multi-Guide Screen:** **`1,955 / 2,766` BH calls** (`v4.0.0` pre-IPF donor-filtered run; live `v4.0.1` Poisson-IPF Atlas Receipt #7 on all `5,385` singlet cells / `2,774` genes calls `1,939 / 2,774` BH with `ISG15 +6.946`, `SE=0.1366`, `df=10.00`, `q=7.57e-11`, `p_exact=0.00202`), cleanly recovering canonical ISGs (`ISG15 +6.953 q=3.82e-19`, `IFIT1 +5.259 q=6.06e-23`, `IFIT3 +5.267 q=1.23e-21`, `MX1 +3.987 q=1.23e-21`, `OAS1 +3.493 q=1.07e-15`, `CXCL10 +7.677 q=3.17e-17`, all `p_exact = 0.00202 = 1/495`), with Layer 2 `ISG15` receipt `verify_receipt_replay = True`.
- **Real-Count Adversarial 1-Rogue-IFN + 3-Ctrl Guides (`v4` vs `v3` Delta):** `v3` `run_perturb_cr2` leaked **`15` BH false positives**, whereas `v4` `run_perturb_v4_cr2` achieved **`0` BH false positives** while flagging **`8/8` canonical ISGs** via `off_target_outlier_flag`.
- **Closed-Loop `CellGemma` Concordance Bridge on Real PBMC:** Frozen external ISG signature (`provenance="external_cohort"`) achieves `concordant_amplified` (`theta_cg = +119.16`, `p_exact = 0.00202`, `beta_cal = 1.334`, `replay = True`) on IFN-beta and `null_unconfirmed` (`theta_cg = +0.10`, `p_exact = 0.9434`) on the unstimulated control split.

### 5.3 Batched BLAS-DGEMM Cross-Modal `DML-CR2` on Real Gill 2014 `SRP044668`

On `$QUICKMAFFS_DATA_ROOT/recount3_sra_gbm/SRP044668` (`56` specimens, `6,566` paired RNA + Splicing genes across `1,043` unique splicing masks, `compute_wild_signflip=False`), batched `run_crossmodal_dml_cr2` drops runtime from `32.72 s` (`v3.0` Receipt 06 baseline; `67.02 s` contended) to **`1.02 s`** (`32.0x` faster; `0.95 s` average across 3 synced nulls; `107 ms` for 10 curated modules with wild sign-flips) with `< 1e-12` parity across all statistics (`max |Delta theta| = 6.71e-14`, `max |Delta Sigma_CR2| = 3.78e-14`, `max |Delta p_omni| = 4.15e-14`, `max rel |Delta wald_omni| = 1.49e-13`) and exact **`[0, 0, 0]`** BH FPs across all 3 synchronized null permutations.

### 5.4 External Real Wet-Lab Multi-Guide CRISPR Stress Test: Papalexi et al. 2021 ECCITE-seq (`GSE153056`, *Nature Genetics*)

To stress-test `run_perturb_v4_cr2` on real pooled CRISPR sgRNA libraries (not simulated guides!) with orthogonal wet-lab protein ground truth, we evaluated the complete **Papalexi et al. 2021 ECCITE-seq** THP-1 dataset (`20,729` cells, `18,649` genes, `3` biological replicates across `8` lanes, `25` CRISPR target genes with `3-4` independent sgRNAs each = `98` targeting guides, `9` independent wet-lab non-targeting guides `NTg1..NTg10` spanning an `8x` real cell-count skew `56` to `445` cells, plus matched surface `PD-L1` Antibody-Derived Tag (ADT) protein measured as natural-log `Delta mean log1p(ADT)` vs NT; strictly zero SciPy):

| Papalexi 2021 Wet-Lab Stress Test (`GSE153056`) | QuickMAFFS `v4.0.1` (`run_perturb_v4_cr2`) | QuickMAFFS `v4.0.0` (Pre-Fix) / Comparators | Key Biological & Calibration Verification |
| :--- | :--- | :--- | :--- |
| **`10x` Real Wet-Lab `4v5` NT-Guide Complete Nulls** (`12,871g x 2,386c`, real `8x` guide skew) | **`[0]*10` (`0 / 128,710` gene-tests!)**, mean `FPR@0.05 = 0.0085`, exact `[0]*10` (`6.8-12.7 s`/split) | `v3` `run_perturb_cr2`: `[0]*10` (`FPR=0.0107`); Naive Cell-Welch: `[0,0,0,0,0,0,0,2,0,0]` (`FPR=0.0553`) | Zero false positives across all `10` wet-lab NT splits |
| **Real Wet-Lab Rogue Single Guide** (`1` real `IFNGR1g3` [`416c`] + `3` real NT vs `6` real NT, `13,181g`) | **`0` BH FPs**, automatically flagged **`9 / 10`** IFN markers as single-guide outliers | Naive Cell-Welch: **`964` BH FPs**; `v4.0.0` flagged `6/10` | Real potent wet-lab rogue guide completely neutralized |
| **`48`-Cell `SPI1`-Matched & `109`-Cell `MYC`-Matched Sparse Essential-Gene Real NT Nulls** (`12,039g` / `12,116g`) | **`0` BH FPs** (`FPR@0.05 = 0.0248`) & **`0` BH FPs** (`FPR@0.05 = 0.0162`); exact `[0, 0]` | **`v4.0.0` leaked `5,268` BH FPs** (`FPR=0.5306`, `38x` SE collapse) due to `log2(CP10K+1)` Jensen bias & homoscedastic control floor | **Catch & fix that motivated `v4.0.1`!** Eliminates essential-gene sparse-arm FP explosion |
| **Core IFN-gamma -> PD-L1 Pathway Targets** (`8` BH-active: `IFNGR1`, `IFNGR2`, `JAK2`, `STAT1`, `SMAD4`, `IRF1`, `STAT2`, `CUL3`) | `IFNGR1` `1,582` BH (`CD274 -2.744, q=2.11e-6`), `IFNGR2` `1,851` BH (`CD274 -2.567, q=7.22e-7`), `JAK2` `2,076` BH (`CD274 -2.524, q=4.55e-4`), `STAT1` `866` BH (`self -2.364 q=5.14e-3`, `CD274 -2.125 q=2.46e-2`), `SMAD4` `1,331`, `IRF1` `57` (`self q=4.76e-3`), `STAT2` `46`, `CUL3` `3` BH (`CD274 +0.795` nominal, `p_exact=4.55e-3`, `q=1.00`) | `v4.0.0` compressed `CD274` to `-0.376` (`q=8.98e-3`) via `log2(CP10K+1)` and leaked `5,974`/`1,679` sparse-arm calls on `SPI1` (`48c`) / `MYC` (`109c`) | Uncompressed biological log2FC (`-2.13` to `-2.74`) and `~4,260x` sharper `IFNGR1 -> CD274` `q`-value; honest `0` BH on `48c` `SPI1` & `109c` `MYC` |
| **Remaining `17 / 25` Targets (`CMTM6`, `SPI1`, `MYC`, `BRD4` + `13` Near-Zero-ADT) & Cross-Modality PD-L1 ADT Protein** | `CMTM6`: **`0` mRNA BH** (`CD274 +0.115 q=1.00`) vs surface `Delta mean log1p(ADT) = -0.429`; `SPI1` (`48c`), `MYC` (`109c`), `BRD4` (`341c`, `self -0.590`, `CD274 +0.338`, `ADT +0.289`) & all **`13/13`** near-zero-ADT targets (`|ADT| < 0.09`): **`0` BH**; **Pearson `r(CD274 mRNA log2FC, PD-L1 Delta mean log1p(ADT)) = 0.9165`** | `v4.0.0`: `r = 0.8862` (compressed LFCs) | Captures post-translational membrane stabilization of `CMTM6`, accounts for all `25/25` targets (`8 + 1 + 2 + 1 + 13`), and lifts cross-modality concordance to **`r = 0.9165`** |

Two live Layer 2 receipts on real Papalexi 2021 CRISPR guides passed exact Python + `Rscript --vanilla` character-for-character replay:
- **`IFNGR1 -> CD274`:** `stat=-8.48848341946 diff=-1.62623275927 b=1/715 p_exact=0.0013986013986` (`13` guide clusters: `4` `IFNGR1` + `9` `NT`, PY+R exact PASS).
- **`STAT1 -> GBP1`:** `stat=-15.9853622292 diff=-0.495712116871 b=1/715 p_exact=0.0013986013986` (`13` guide clusters: `4` `STAT1` + `9` `NT`, PY+R exact PASS).
