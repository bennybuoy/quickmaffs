# QuickMAFFS v3.0 Human-Auditable Mathematical Receipts Standard

No biologist or biostatistician should ever be asked to trust a bare-metal C++/SIMD statistical engine as a black box. Every mathematical method and every reported biological discovery in QuickMAFFS `v3.0` is backed by **two layers of human-auditable receipts**.

---

## Layer 1: Method Derivation & Parity Receipts (`docs/math_receipts/`)

Every new statistical estimator or bare-metal kernel added in `v3.0` MUST ship with a self-contained receipt document in `docs/math_receipts/` and a matching zero-magic verification script in `audits/verify_receipt_*.py` before it can merge.

Each Method Receipt contains six mandatory sections:
1. **Plain-English Biological Problem:** What real wet-lab failure mode or signal ceiling this solves (with exact Wave 0 forensic evidence).
2. **Exact Mathematical Specification:** Full likelihood, estimating equation, variance/sandwich estimator, degrees of freedom, and exact finite-sample tail calibration formula written out cleanly without skipped steps.
3. **Explicit Assumptions & Failure Modes ("When NOT to Trust This"):** Exact conditions required for Type I error control (for example, cluster exchangeability for randomization, monotone intensity anchor assumptions for proteomic drift, or donor-count requirements for cross-fitted DML), plus what QuickMAFFS warns or refuses to compute when those conditions fail.
4. **Independent 50-Line Textbook Reference Script (`audits/verify_receipt_*.py`):** A short, readable, plain-NumPy reference implementation with zero calls into QuickMAFFS's C++ kernels, asserting numerical parity (`< 1e-12` on continuous scores/likelihoods, exact integer agreement on randomization tail counts `b/B` and ties) against the compiled native engine.
5. **Finite-Sample Null Calibration Proof:** Empirical null results across all frozen `v2.0` complete nulls plus domain-specific stress nulls (such as hospital-specific censoring nulls for survival and autocorrelation-preserving spatial nulls).
6. **Paired `v3` vs `v2` Empirical Delta (Frozen + Held-Out):** Side-by-side paired recall, realised FDP, and speed on both the `v2.0` benchmark suite and the untouched Wave 0 held-out external validation panel.

### Planned v3.0 Method Receipt Index
- `00_wave0_forensics_and_heldout.md` (linked to `audits/v3_wave0_forensics_receipt.md`): Empirical autopsies and locked held-out panel anchors.
- `01_donor_evidence_graycode_spa.md`: Unified `DonorEvidence` tensor, SoA SIMD kernels, exact Gray-code randomization, and `SPA-CR2` saddlepoint tail calibration.
- `02_proteomics_gh_mnar_drift.md`: Joint Gauss-Hermite MNAR detection likelihood and monotone dynamic-range drift normalization.
- `03_splicing_boundary_profile_lrt.md`: Boundary-permitting Beta-Binomial / Quasi-Multinomial profile LRT and strictly ancillary IHW covariate weighting.
- `04_survival_mundlak_frailty_crossing.md`: Mundlak within-between penalized Laplace hospital-frailty Cox model with 2-df crossing-hazard time basis.
- `05_spatial_gradient_partial_conjunction.md`: Donor-replicated continuous 2D/3D spatial gradients with autocorrelation-preserving nulls and Benjamini-Heller partial conjunction (`r`-of-`P` donors).
- `06_crossmodal_dml_cr2_discordance.md`: Donor-cross-fitted Neyman-orthogonal `DML-CR2` for externally frozen multi-omic modules and signed RNA-protein discordance.

---

## Layer 2: Per-Feature Interactive & Copy-Paste Replay Receipts (`quickmaffs.receipts`)

For any discovered gene, protein, splice junction, spatial gradient, or multi-omic program, `quickmaffs.generate_feature_receipt(...)` emits a human-readable Markdown and JSON receipt containing:
1. **Call Summary & Certificates:** Effect size, standard error, test statistic, effective df, parametric `p`, exact randomization or `SPA-CR2` `p`, adjusted `q`, and `RV_CR2*` confounder immunity bound.
2. **Per-Donor / Per-Cluster Ledger:** Exact table of every biological unit (`donor_id`, `n_obs`, `beta_d`, `precision_d`, `orth_score_d`, `leave_one_out_p`, `influence`) so a human reviewer can see immediately whether a discovery replicates across donors or rests on one outlier sample.
3. **Standalone 15-Line Independent Replay Block (Python & R):** Exact exported donor scores embedded into a tiny copy-pasteable NumPy and base-R snippet so any reviewer can recompute the exact test statistic, saddlepoint root or exact permutation count `b/B`, and `p`-value to 10+ decimal places without trusting a single line of QuickMAFFS's C++ code.
