import QuickMAFFS.Theorem1_NB2Thinning
import QuickMAFFS.Theorem2_SpatialCR2SignFlip

/-!
# Theorem 10. Binomial thinning, block factorial moments and randomisation

Track 21C uses ordinary binomial retention, as in the fixed-probability branch
of `native/quickmaffs_thinning.c`. We condition on fixed pilot inputs and study
the ratio of expectations before the draw filter and the asinh transform.
The finite rank bounds count positions, including ties and repeated values.
-/

namespace QuickMAFFS.BimodalityThinning

noncomputable section
open Finset MeasureTheory ProbabilityTheory
open QuickMAFFS.Thinning (nb2)

/-! ## NB2 closure -/

/-- Closed form of the NB2 probability generating function, extended to all
real s < 1. Its series representation requires the convergence bound below. -/
def pgf (r μ s : ℝ) : ℝ := (r / (r + μ * (1 - s))) ^ r

/-- The rising product divided by n! is the coefficient of q^n in (1-q)^(-a). -/
theorem negative_binomial_series (a q : ℝ) (hq : |q| < 1) :
    HasSum (fun n : ℕ => (∏ j ∈ range n, (a + j)) / n.factorial * q ^ n)
      (1 / (1 - q) ^ a) := by
  have hb : q ∈ Metric.eball (0 : ℝ) 1 := by
    simpa [eNorm_eq_nnNorm] using! hq
  have hs := (Real.one_div_one_sub_rpow_hasFPowerSeriesOnBall_zero a).hasSum hb
  simp only [zero_add, FormalMultilinearSeries.ofScalars_apply_eq, smul_eq_mul] at hs
  refine hs.congr_fun fun n => ?_
  rw [← Ring.multichoose_eq]
  congr 1
  rw [div_eq_iff (by positivity), mul_comm, ← nsmul_eq_mul,
    Ring.factorial_nsmul_multichoose_eq_ascPochhammer, Polynomial.ascPochhammer_smeval_eq_eval]
  induction n with
  | zero => simp
  | succ n ih => rw [prod_range_succ, ascPochhammer_succ_eval, ih]

/-- Relate the closed form to Theorem 1's masses on the open convergence interval. -/
theorem nb2_pgf_series (r μ s : ℝ) (hr : 0 < r) (hμ : 0 < μ)
    (hs : |μ / (r + μ) * s| < 1) :
    HasSum (fun n => nb2 r μ n * s ^ n) (pgf r μ s) := by
  have hq := sub_pos.mpr (lt_of_le_of_lt (le_abs_self _) hs)
  have hd : 0 < r + μ * (1 - s) := by
    have := (div_lt_one (by positivity : 0 < r + μ)).mp
      (show μ * s / (r + μ) < 1 by rw [mul_div_right_comm]; exact sub_pos.mp hq)
    linarith
  have h : pgf r μ s = (r / (r + μ)) ^ r * (1 / (1 - μ / (r + μ) * s) ^ r) := by
    rw [pgf, ← div_eq_mul_one_div, ← Real.div_rpow (by positivity) hq.le]
    congr 1
    rw [eq_div_iff hq.ne']
    field_simp
    ring
  rw [h]
  refine ((negative_binomial_series r _ hs).mul_left _).congr_fun fun n => ?_
  rw [nb2, mul_pow]
  ring

/-- Binomial selection splits both the rising product and the factorial. -/
theorem nb2_thinning_term (r μ p : ℝ) (k y : ℕ) :
    nb2 r μ (k + y) * ((k + y).choose k : ℝ) * p ^ k * (1 - p) ^ y =
      (nb2 r μ k * p ^ k) *
        ((∏ j ∈ range y, (r + k + j)) / y.factorial * ((1 - p) * μ / (r + μ)) ^ y) := by
  have hc : ((k + y).choose k : ℝ) =
      ((k + y).factorial : ℝ) / (k.factorial * (y.factorial : ℝ)) := by
    rw [eq_div_iff (by positivity), ← mul_assoc, Nat.choose_symm_add]
    exact_mod_cast Nat.add_choose_mul_factorial_mul_factorial k y
  unfold nb2
  rw [prod_range_add, hc, pow_add, mul_div_assoc (1 - p) μ, mul_pow]
  simp only [Nat.cast_add, ← add_assoc]
  field_simp

/-- The PGF substitution and the discrete law. The summation index y counts
discarded molecules when k were retained. -/
theorem nb2_binomial_thinning_closure (r μ p s : ℝ) (hr : 0 < r) (hμ : 0 < μ)
    (hp : p ∈ Set.Ioo (0 : ℝ) 1) (_hs : 0 < 1 - s) :
    pgf r μ (1 - p + p * s) = pgf r (p * μ) s ∧
    ∀ k : ℕ, (∑' y : ℕ, nb2 r μ (k + y) * ((k + y).choose k : ℝ) * p ^ k *
      (1 - p) ^ y) = nb2 r (p * μ) k := by
  obtain ⟨hp₀, hp₁⟩ := hp
  constructor
  · unfold pgf
    rw [show μ * (1 - (1 - p + p * s)) = p * μ * (1 - s) by ring]
  intro k
  let q := (1 - p) * μ / (r + μ)
  have hq : q ∈ Set.Ioo (0 : ℝ) 1 := by
    unfold q
    exact ⟨by positivity, (div_lt_one (by positivity)).mpr (by nlinarith)⟩
  have hd := sub_pos.mpr hq.2
  have hsum := (negative_binomial_series (r + k) q (by rw [abs_of_pos hq.1]; exact hq.2))
    |>.mul_left (nb2 r μ k * p ^ k)
  simp_rw [nb2_thinning_term]
  rw [hsum.tsum_eq, Real.rpow_add_natCast hd.ne']
  have hbase : r / (r + p * μ) = r / (r + μ) / (1 - q) := by
    rw [eq_div_iff hd.ne']
    unfold q
    field_simp
    ring
  have hprob : p * μ / (r + p * μ) = (μ / (r + μ) * p) / (1 - q) := by
    rw [eq_div_iff hd.ne']
    unfold q
    field_simp
    ring
  unfold nb2
  rw [hbase, hprob, Real.div_rpow (by positivity) hd.le, div_pow (_ * p), mul_pow]
  ring

/-- For s < 1 inside the convergence interval of the retained series, both PGF
series converge to the same value. The lower bound on s matters for
negative arguments, while the usual PGF range 0 ≤ s < 1 always qualifies. -/
theorem nb2_pgf_thinning_series (r μ p s : ℝ) (hr : 0 < r) (hμ : 0 < μ)
    (hp : p ∈ Set.Ioo (0 : ℝ) 1) (hs : 0 < 1 - s)
    (hl : -(r + p * μ) < p * μ * s) :
    HasSum (fun n => nb2 r μ n * (1 - p + p * s) ^ n) (pgf r (p * μ) s) ∧
    HasSum (fun n => nb2 r (p * μ) n * s ^ n) (pgf r (p * μ) s) := by
  have hpm := mul_pos hp.1 hμ
  have hu : p * μ * s < p * μ := mul_lt_of_lt_one_right hpm (sub_pos.mp hs)
  constructor
  · rw [← (nb2_binomial_thinning_closure r μ p s hr hμ hp hs).1]
    apply nb2_pgf_series r μ _ hr hμ
    rw [← mul_div_right_comm, abs_lt, lt_div_iff₀ (by positivity), div_lt_iff₀ (by positivity)]
    have := mul_lt_of_lt_one_left hμ hp.2
    constructor <;> linarith
  · apply nb2_pgf_series r (p * μ) _ hr hpm
    rw [← mul_div_right_comm, abs_lt, lt_div_iff₀ (by positivity), div_lt_iff₀ (by positivity)]
    constructor <;> linarith

/-! ## Conditional block moments -/

section Blocks

variable {K : ℕ} {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- Ordered pairs of distinct cells, evaluated via the two power sums. -/
def U₂ (Y : Fin K → Ω → ℝ) (ω : Ω) : ℝ :=
  ((∑ i, Y i ω) ^ 2 - ∑ i, (Y i ω) ^ 2) / (K * ((K : ℝ) - 1))

/-- Average second factorial moment. -/
def M₂ (Y : Fin K → Ω → ℝ) (ω : Ω) : ℝ :=
  ((∑ i, (Y i ω) ^ 2) - ∑ i, Y i ω) / K

/-- Expand the two power sums before integrating. Independence is used only
off the diagonal. The positive moments also imply integrability. -/
theorem block_factorial_expectations (hK : 2 ≤ K) {Y : Fin K → Ω → ℝ}
    (hind : iIndepFun Y P) {m F : ℝ} (hm : 0 < m) (hF : 0 < F)
    (hmean : ∀ i, (∫ ω, Y i ω ∂P) = m)
    (hfac : ∀ i, (∫ ω, Y i ω * (Y i ω - 1) ∂P) = F) :
    (∫ ω, U₂ Y ω ∂P) = m ^ 2 ∧
    (∫ ω, M₂ Y ω - U₂ Y ω ∂P) = F - m ^ 2 := by
  have hK' : 1 < (K : ℝ) := by exact_mod_cast hK
  have hK₀ : 0 < (K : ℝ) := by linarith
  have hK₁ : 0 < (K : ℝ) - 1 := by linarith
  have hi (i) : Integrable (Y i) P :=
    Integrable.of_integral_ne_zero (by rw [hmean]; exact hm.ne')
  have hf (i) (_ : i ∈ univ) : Integrable (fun ω => Y i ω * (Y i ω - 1)) P :=
    Integrable.of_integral_ne_zero (by rw [hfac]; exact hF.ne')
  have hp (i) (j) (hj : j ∈ univ.erase i) :
      Integrable (fun ω => Y i ω * Y j ω) P :=
    (hind.indepFun (mem_erase.mp hj).1.symm).integrable_mul (hi i) (hi j)
  have hrow (i) (_ : i ∈ univ) := integrable_finsetSum (univ.erase i) (hp i)
  have hu : U₂ Y = fun ω =>
      (∑ i, ∑ j ∈ univ.erase i, Y i ω * Y j ω) / (K * ((K : ℝ) - 1)) := by
    funext ω
    simp only [U₂, sq, sum_mul_sum, sum_erase_eq_sub (mem_univ _), sum_sub_distrib]
  have hv : M₂ Y = fun ω => (∑ i, Y i ω * (Y i ω - 1)) / K := by
    funext ω
    simp only [M₂, sq, mul_sub, mul_one, sum_sub_distrib]
  have eu : (∫ ω, U₂ Y ω ∂P) = m ^ 2 := by
    rw [hu, integral_div, integral_finsetSum univ hrow]
    have row (i : Fin K) :
        (∫ ω, ∑ j ∈ univ.erase i, Y i ω * Y j ω ∂P) = ((K : ℝ) - 1) * m ^ 2 := by
      rw [integral_finsetSum _ (hp i)]
      have pair (j) (hj : j ∈ univ.erase i) :
          (∫ ω, Y i ω * Y j ω ∂P) = m ^ 2 := by
        rw [(hind.indepFun (mem_erase.mp hj).1.symm).integral_fun_mul_eq_mul_integral
          (hi i).aestronglyMeasurable (hi j).aestronglyMeasurable, hmean, hmean, sq]
      rw [sum_congr rfl pair, sum_const, card_erase_of_mem (mem_univ i), card_univ,
        Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub (by omega), Nat.cast_one]
    simp only [row, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have iu : Integrable (U₂ Y) P := by
    rw [hu]
    exact (integrable_finsetSum univ hrow).div_const _
  have iv : Integrable (M₂ Y) P := by
    rw [hv]
    exact (integrable_finsetSum univ hf).div_const _
  refine ⟨eu, ?_⟩
  rw [integral_sub iv iu, eu, hv, integral_div, integral_finsetSum univ hf]
  simp only [hfac, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Probability of retaining one molecule in a cell of depth L. -/
def retention (L pilot target : ℝ) : ℝ := target / (L * pilot)

/-- Conditional law of retained cells. The two moment assumptions are stated
before cancelling depth. τ₂ is the mixture variance itself. -/
structure Block (Ω : Type*) [MeasurableSpace Ω] (L : Fin K → ℝ) (rate α τ₂ : ℝ) where
  P : Measure Ω
  prob : IsProbabilityMeasure P
  Y : Fin K → Ω → ℝ
  pilot : ℝ
  target : ℝ
  hpilot : 0 < pilot
  htarget : 0 < target
  eligible : ∀ i, target ≤ L i * pilot
  independent : iIndepFun Y P
  mean : ∀ i, (∫ ω, Y i ω ∂P) = L i * rate * retention (L i) pilot target
  factorial : ∀ i, (∫ ω, Y i ω * (Y i ω - 1) ∂P) =
    (1 + α) * (1 + τ₂) * (L i * rate * retention (L i) pilot target) ^ 2

variable {L : Fin K → ℝ} {rate α τ₂ : ℝ}

/-- Ratio of expectations, with no division inside either integral. -/
def Block.ratio (B : Block Ω L rate α τ₂) : ℝ :=
  (∫ ω, M₂ B.Y ω - U₂ B.Y ω ∂B.P) / (∫ ω, U₂ B.Y ω ∂B.P)

/-- Depth cancels in each cell before forming the ordered pairs. -/
theorem thinned_block_moments (B : Block Ω L rate α τ₂) (hK : 2 ≤ K)
    (hL : ∀ i, 0 < L i) (hr : 0 < rate) (ha : 0 ≤ α) (ht : 0 ≤ τ₂) :
    let m := B.target * rate / B.pilot
    (∫ ω, U₂ B.Y ω ∂B.P) = m ^ 2 ∧
    (∫ ω, M₂ B.Y ω - U₂ B.Y ω ∂B.P) = (α + (1 + α) * τ₂) * m ^ 2 ∧
    B.ratio = α + (1 + α) * τ₂ := by
  intro m
  have hm : 0 < m := div_pos (mul_pos B.htarget hr) B.hpilot
  have cancel (i) : L i * rate * retention (L i) B.pilot B.target = m := by
    have hdepth := hL i
    have hpilot := B.hpilot
    unfold retention m
    field_simp
  obtain ⟨hu, hv⟩ := block_factorial_expectations hK B.independent hm
    (show 0 < (1 + α) * (1 + τ₂) * m ^ 2 by positivity)
    (fun i => by rw [B.mean, cancel]) (fun i => by rw [B.factorial, cancel])
  rw [show (1 + α) * (1 + τ₂) * m ^ 2 - m ^ 2 = (α + (1 + α) * τ₂) * m ^ 2 by ring] at hv
  exact ⟨hu, hv, by rw [Block.ratio, hu, hv, mul_div_cancel_right₀ _ (pow_ne_zero _ hm.ne')]⟩

/-- Arbitrary positive changes to the rate and individual depths preserve
the ratio for any resulting eligible block, even with a new pilot and target.
The two blocks can live on different probability spaces. -/
theorem thinned_ustat_mean_and_depth_invariance (B : Block Ω L rate α τ₂)
    (hK : 2 ≤ K) (hL : ∀ i, 0 < L i) (hr : 0 < rate) (ha : 0 ≤ α) (ht : 0 ≤ τ₂) :
    let m := B.target * rate / B.pilot
    (∀ i, retention (L i) B.pilot B.target ∈ Set.Ioc (0 : ℝ) 1) ∧
    (∫ ω, U₂ B.Y ω ∂B.P) = m ^ 2 ∧
    (∫ ω, M₂ B.Y ω - U₂ B.Y ω ∂B.P) = (α + (1 + α) * τ₂) * m ^ 2 ∧
    B.ratio = α + (1 + α) * τ₂ ∧
    (B.ratio = α ↔ τ₂ = 0) ∧ (α < B.ratio ↔ 0 < τ₂) ∧
    ∀ (c : ℝ) (κ : Fin K → ℝ), 0 < c → (∀ i, 0 < κ i) →
      ∀ {Ω' : Type*} [MeasurableSpace Ω']
        (B' : Block Ω' (fun i => κ i * L i) (c * rate) α τ₂), B'.ratio = B.ratio := by
  obtain ⟨hu, hv, he⟩ := thinned_block_moments B hK hL hr ha ht
  have hpos : 0 < 1 + α := by positivity
  refine ⟨?_, hu, hv, he, ?_, ?_, ?_⟩
  · intro i
    have hd := mul_pos (hL i) B.hpilot
    exact ⟨div_pos B.htarget hd, (div_le_one hd).mpr (B.eligible i)⟩
  · rw [he, add_eq_left, mul_eq_zero, or_iff_right hpos.ne']
  · rw [he, lt_add_iff_pos_right, mul_pos_iff_of_pos_left hpos]
  · intro c κ hc hκ Ω' _ B'
    exact (thinned_block_moments B' hK (fun i => mul_pos (hκ i) (hL i))
      (mul_pos hc hr) ha ht).2.2.trans he.symm

end Blocks

/-! ## Exact permutation tails and Monte Carlo ranks -/

variable {M D : ℕ}

/-- A left action on score vectors by permuting their indices. -/
scoped instance scoreAction : MulAction (Equiv.Perm (Fin M)) (Fin M → ℝ) where
  smul g S i := S (g⁻¹ i)
  one_smul _ := rfl
  mul_smul _ _ _ := rfl

/-- Count every transformation in the subgroup, including ties and stabilisers. -/
def twoSidedPermP (G : Subgroup (Equiv.Perm (Fin M))) [Fintype G]
    (T : (Fin M → ℝ) → ℝ) (S : Fin M → ℝ) (tol : ℝ) : ℝ :=
  QuickMAFFS.Spatial.twoSidedP G T S tol

/-- With position r observed, the other D positions are the draws.
The observation is always a hit in the inclusive rank. -/
theorem mc_plus_one_rank (X : Fin (D + 1) → ℝ) (r : Fin (D + 1)) :
    ((univ.filter fun j => X r ≤ X j).card : ℝ) / (D + 1 : ℝ) =
      (1 + (((univ.erase r).filter fun j => X r ≤ X j).card : ℝ)) / (D + 1 : ℝ) := by
  have hr : r ∈ univ.filter (fun j => X r ≤ X j) := mem_filter.mpr ⟨mem_univ r, le_rfl⟩
  rw [filter_erase, add_comm (1 : ℝ)]
  congr 1
  exact_mod_cast (card_erase_add_one hr).symm

/-- Both bounds are deterministic counts. Exchangeability makes the observed
position uniform for inference. The Monte Carlo statement uses zero tolerance
and allows repeated scores, including the case D = 0. -/
theorem block_permutation_and_mc_superUniform
    (G : Subgroup (Equiv.Perm (Fin M))) [Fintype G]
    (T : (Fin M → ℝ) → ℝ) (S : Fin M → ℝ) (tol : ℝ) (htol : 0 ≤ tol)
    (X : Fin (D + 1) → ℝ) :
    (∀ α : ℝ, 0 ≤ α →
      ((univ.filter fun g : G => twoSidedPermP G T (g • S) tol ≤ α).card : ℝ) /
        Fintype.card G ≤ α) ∧
    (∀ α ∈ Set.Icc (0 : ℝ) 1,
      ((univ.filter fun r : Fin (D + 1) =>
        ((univ.filter fun j => X r ≤ X j).card : ℝ) / (D + 1 : ℝ) ≤ α).card : ℝ) /
          (D + 1 : ℝ) ≤ α) := by
  constructor
  · intro α hα
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < Fintype.card G)).mpr
    exact QuickMAFFS.Spatial.orbit_bound G T (fun _ => tol) (fun _ => htol) S α hα
  intro α hα
  let R := univ.filter fun r =>
    ((univ.filter fun j => X r ≤ X j).card : ℝ) / (D + 1 : ℝ) ≤ α
  change (R.card : ℝ) / (D + 1 : ℝ) ≤ α
  by_cases h : R.Nonempty
  · obtain ⟨r, hr, hmin⟩ := R.exists_min_image X h
    have sub : R ⊆ univ.filter (fun j => X r ≤ X j) :=
      fun j hj => mem_filter.mpr ⟨mem_univ j, hmin j hj⟩
    exact (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card sub))
      (by positivity : (0 : ℝ) ≤ D + 1)).trans (mem_filter.mp hr).2
  · rw [not_nonempty_iff_eq_empty.mp h, card_empty, Nat.cast_zero, zero_div]
    exact hα.1

set_option format.width 160
#print axioms negative_binomial_series
#print axioms nb2_pgf_series
#print axioms nb2_thinning_term
#print axioms nb2_binomial_thinning_closure
#print axioms nb2_pgf_thinning_series
#print axioms block_factorial_expectations
#print axioms thinned_block_moments
#print axioms thinned_ustat_mean_and_depth_invariance
#print axioms mc_plus_one_rank
#print axioms block_permutation_and_mc_superUniform

end
end QuickMAFFS.BimodalityThinning
