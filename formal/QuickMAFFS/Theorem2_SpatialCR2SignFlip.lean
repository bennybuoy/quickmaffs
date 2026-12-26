import Mathlib

/-!
# Spatial CR2 traces and exact sign randomisation

Real-arithmetic identities for `native/quickmaffs_spatial.c`. In `qm_spatial_model`,
`Q i k` denotes `Q[k*D+i]` and `a` is the transformed contrast in donor space.
In `flips`, the input is the vector of active donor effects or their sums within
connected donor–slide components. The results concern exhaustive enumeration
(the C branch for at most 20 units), independent of floating-point evaluation.
-/

noncomputable section

open Finset MeasureTheory
open scoped Matrix

namespace QuickMAFFS.Spatial

section CR2

variable {D P : ℕ} (Q : Matrix (Fin D) (Fin P) ℝ) (a : Fin D → ℝ)

def H := Q * Qᵀ

theorem H_symm (i j : Fin D) : H Q j i = H Q i j := by
  simp only [H, Matrix.mul_apply, Matrix.transpose_apply]
  exact sum_congr rfl fun _ _ => mul_comm _ _

def M := 1 - H Q

def u (i : Fin D) := a i / Real.sqrt (1 - H Q i i)

def G_BM : Matrix (Fin D) (Fin D) ℝ :=
  Matrix.of fun i j => u Q a i * M Q i j * u Q a j

-- The trace simplifications only need the leverage bound and symmetry of Q Qᵀ.
theorem bm_diag (h : ∀ i, H Q i i < 1) (i : Fin D) :
    G_BM Q a i i = a i ^ 2 := by
  have hp := sub_pos.mpr (h i)
  simp only [G_BM, Matrix.of_apply, M, Matrix.sub_apply, Matrix.one_apply_eq, u]
  rw [mul_right_comm, ← sq, div_pow, Real.sq_sqrt hp.le, div_mul_cancel₀ _ hp.ne']

theorem bm_trace (_hQ : Qᵀ * Q = 1) (h : ∀ i, H Q i i < 1) :
    Matrix.trace (G_BM Q a) = ∑ i, a i ^ 2 := by
  exact sum_congr rfl fun i _ => bm_diag Q a h i

theorem bm_trace_sq (_hQ : Qᵀ * Q = 1) (h : ∀ i, H Q i i < 1) :
    Matrix.trace (G_BM Q a * G_BM Q a) = (∑ i, a i ^ 4) +
      ∑ i, ∑ j, if i = j then 0 else u Q a i ^ 2 * u Q a j ^ 2 * H Q i j ^ 2 := by
  change (∑ i, (G_BM Q a * G_BM Q a) i i) = _
  rw [← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [Matrix.mul_apply]
  conv_rhs => lhs; rw [← Finset.sum_ite_eq_of_mem (s := univ) i (fun j => a j ^ 4) (mem_univ i)]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  by_cases e : i = j
  · subst j
    rw [bm_diag Q a h, ite_eq_left rfl, ite_eq_left rfl]
    ring
  · simp only [G_BM, Matrix.of_apply, M, Matrix.sub_apply, Matrix.one_apply,
      ite_eq_right e, ite_eq_right (Ne.symm e), H_symm Q i j]
    ring

/-- The triangular loop in `qm_spatial_model` visits each pair just once. -/
theorem bm_trace_pairs (hQ : Qᵀ * Q = 1) (h : ∀ i, H Q i i < 1) :
    Matrix.trace (G_BM Q a * G_BM Q a) = (∑ i, a i ^ 4) +
      ∑ i, ∑ j with j < i, 2 * (u Q a i * u Q a j * (∑ k, Q i k * Q j k)) ^ 2 := by
  let f (i j : Fin D) := if j < i then (u Q a i * u Q a j * H Q i j) ^ 2 else 0
  rw [bm_trace_sq Q a hQ h]
  congr 1
  calc
    _ = ∑ i, ∑ j, (f i j + f j i) := by
      refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
      rcases lt_trichotomy i j with e | e | e
      · simp only [f, ite_eq_right e.ne, ite_eq_right (not_lt.mpr e.le), ite_eq_left e, H_symm Q i j]
        ring
      · subst j
        simp [f]
      · simp only [f, ite_eq_right e.ne', ite_eq_left e, ite_eq_right (not_lt.mpr e.le)]
        ring
    _ = _ := by
      simp only [sum_add_distrib]
      rw [sum_comm (f := fun i j => f j i), ← two_mul, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [mul_sum, sum_filter]
      simp [f, H, Matrix.mul_apply]

end CR2

section Randomisation

variable (K : Type*) [Group K] [Fintype K] {X : Type*} [MulAction K X]

/-- Inclusive absolute tail, counting group elements with multiplicity even
when different transformations give the same observation. -/
def twoSidedP (T : X → ℝ) (x : X) (tol : ℝ := 0) : ℝ :=
  ((univ.filter fun g : K => |T x| - tol ≤ |T (g • x)|).card : ℝ) / Fintype.card K

/-- At the least extreme rejecting transform, every rejection contributes
a distinct hit after right translation. This includes all ties. -/
theorem orbit_bound (T tol : X → ℝ) (htol : ∀ x, 0 ≤ tol x) (x : X)
    (α : ℝ) (hα : 0 ≤ α) :
    ((univ.filter fun g : K => twoSidedP K T (g • x) (tol (g • x)) ≤ α).card : ℝ) ≤
      α * Fintype.card K := by
  classical
  let B := univ.filter fun g : K => twoSidedP K T (g • x) (tol (g • x)) ≤ α
  change (B.card : ℝ) ≤ _
  by_cases hb : B.Nonempty
  · obtain ⟨g, hg, hmin⟩ := B.exists_min_image (fun k => |T (k • x)|) hb
    have hp := (mem_filter.mp hg).2
    unfold twoSidedP at hp
    apply le_trans _ ((div_le_iff₀ (by positivity : (0 : ℝ) < Fintype.card K)).mp hp)
    apply Nat.cast_le.mpr
    refine card_le_card_of_injOn (fun k => k * g⁻¹) ?_ ?_
    · intro k hk
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      rw [← mul_smul, inv_mul_cancel_right]
      exact (sub_le_self _ (htol _)).trans (hmin k hk)
    · exact fun _ _ _ _ e => mul_right_cancel e
  · rw [not_nonempty_iff_eq_empty.mp hb, card_empty, Nat.cast_zero]
    positivity

/-- Super-uniformity for any invariant probability law, including laws with
atoms. Set `tol = fun _ => 0` for the exact inclusive rank. -/
theorem group_super_uniform [MeasurableSpace X] (μ : Measure X) [IsProbabilityMeasure μ]
    (hinv : ∀ g : K, MeasurePreserving (fun x : X => g • x) μ μ)
    (T tol : X → ℝ) (hT : Measurable T) (hm : Measurable tol) (htol : ∀ x, 0 ≤ tol x)
    (α : ℝ) (hα : 0 ≤ α) :
    μ.real {x | twoSidedP K T x (tol x) ≤ α} ≤ α := by
  classical
  let B := {x | twoSidedP K T x (tol x) ≤ α}
  have hB : MeasurableSet B := by
    apply measurableSet_le _ measurable_const
    simp only [twoSidedP, ← Finset.sum_boole]
    exact (univ.measurable_fun_sum fun g _ =>
      Measurable.ite (measurableSet_le (hT.abs.sub hm)
        (hT.comp (hinv g).measurable).abs) measurable_const measurable_const).div_const _
  let R (g : K) := (fun x : X => g • x) ⁻¹' B
  have hR (g : K) : MeasurableSet (R g) := hB.preimage (hinv g).measurable
  let F (g : K) := (R g).indicator (1 : X → ℝ)
  have hi : ∀ g ∈ (univ : Finset K), Integrable (F g) μ :=
    fun g _ => (integrable_const (1 : ℝ)).indicator (hR g)
  have hcount : (fun x => ∑ g, F g x) ≤ fun _ => α * Fintype.card K := by
    intro x
    simp only [F, R, B, Set.indicator_apply, Set.mem_preimage, Set.mem_ofPred_eq, Pi.one_apply,
      Finset.sum_boole]
    exact orbit_bound K T tol htol x α hα
  apply (mul_le_mul_iff_left₀ (by positivity : (0 : ℝ) < Fintype.card K)).mp
  calc
    μ.real B * Fintype.card K = ∑ g : K, μ.real B := by simp [mul_comm]
    _ = ∫ x, ∑ g, F g x ∂μ := by
      rw [integral_finsetSum univ hi]
      refine sum_congr rfl fun g _ => ?_
      unfold F
      rw [integral_indicator_one (hR g)]
      exact ((hinv g).measureReal_preimage hB.nullMeasurableSet).symm
    _ ≤ ∫ _ : X, α * Fintype.card K ∂μ :=
      integral_mono (integrable_finsetSum univ hi) (integrable_const _) hcount
    _ = _ := by simp

end Randomisation

section Slides

/-- The units of ℤ are exactly +1 and -1. Their pointwise action on real
vectors multiplies each component by the corresponding sign. -/
abbrev Signs (G : ℕ) := Fin G → ℤˣ

variable {G : ℕ}

theorem signs_card (G : ℕ) : Fintype.card (Signs G) = 2 ^ G := by
  rw [Fintype.card_fun, Fintype.card_units_int, Fintype.card_fin]

/-- On the sign cube, flip invariance alone makes the mass of every
singleton equal. Thus *any* finite group acting on the cube is valid. -/
theorem sign_super_uniform (K : Type*) [Group K] [Fintype K] [MulAction K (Signs G)]
    (μ : Measure (Signs G)) [IsProbabilityMeasure μ]
    (hinv : ∀ s x : Signs G, μ {s * x} = μ {x}) (T : Signs G → ℝ)
    (α : ℝ) (hα : 0 ≤ α) :
    μ.real {x | twoSidedP K T x ≤ α} ≤ α := by
  have : MeasurableSingletonClass ℤˣ := by
    refine ⟨fun a => ⟨{a.val}, measurableSet_singleton _, ?_⟩⟩
    ext b
    exact Units.val_injective.eq_iff
  refine group_super_uniform K μ ?_ T (fun _ => 0) (measurable_of_countable _)
    measurable_const (fun _ => le_rfl) α hα
  intro g
  refine ⟨measurable_of_countable _, Measure.ext_of_singleton fun x => ?_⟩
  rw [Measure.map_apply (measurable_of_countable _) (measurableSet_singleton x)]
  have pre : (fun y : Signs G => g • y) ⁻¹' {x} = {g⁻¹ • x} := by
    ext y
    exact smul_eq_iff_eq_inv_smul g
  rw [pre]
  simpa using hinv ((g⁻¹ • x) * x⁻¹) x

/-- The C cutoff is `|obs| - allowance eps x` with `eps = LDBL_EPSILON`.
Taking `eps = 0` gives the exact real comparison. -/
def allowance (eps : ℝ) (x : Fin G → ℝ) : ℝ := 8 * G * eps * ∑ i, |x i|

def extremeSigns (eps : ℝ) (x : Fin G → ℝ) : Finset (Signs G) :=
  univ.filter fun s : Signs G => |∑ i, x i| - allowance eps x ≤ |∑ i, (s • x) i|

/-- The ratio `hits / M` from the exact branch of `flips`, fixing sign 0 at +1. -/
def slideP (hG : 1 ≤ G) (eps : ℝ) (x : Fin G → ℝ) : ℝ :=
  (((extremeSigns eps x).filter fun s => s ⟨0, hG⟩ = 1).card : ℝ) / 2 ^ (G - 1)

/-- Global sign reversal pairs the two halves even when some components vanish. -/
theorem slideP_eq (hG : 1 ≤ G) (eps : ℝ) (x : Fin G → ℝ) :
    slideP hG eps x =
      twoSidedP (Signs G) (fun y : Fin G → ℝ => ∑ i, y i) x (allowance eps x) := by
  let S := extremeSigns eps x
  let first (s : Signs G) := s ⟨0, hG⟩ = 1
  have hneg (s : Signs G) : -s ∈ S ↔ s ∈ S := by
    simp [S, extremeSigns, Pi.smul_apply', Units.neg_smul, sum_neg_distrib]
  have hfirst (s : Signs G) : first (-s) ↔ ¬ first s := by
    unfold first
    rw [Pi.neg_apply]
    rcases Int.units_eq_one_or (s ⟨0, hG⟩) with e | e <;> norm_num [e]
  have heq : (S.filter first).card = (S.filter (fun s => ¬ first s)).card := by
    refine card_bij' (fun s _ => -s) (fun s _ => -s) ?_ ?_
      (fun s _ => neg_neg s) (fun s _ => neg_neg s)
    · intro s hs
      simpa only [mem_filter, hneg, hfirst, not_not] using hs
    · intro s hs
      simpa only [mem_filter, hneg, hfirst] using hs
  have hc := card_filter_add_card_filter_not (s := S) first
  rw [← heq, ← two_mul] at hc
  have hd : (2 : ℝ) ^ G = 2 * 2 ^ (G - 1) := by
    rw [← pow_succ', Nat.sub_add_cancel hG]
  change ((S.filter first).card : ℝ) / 2 ^ (G - 1) = (S.card : ℝ) / Fintype.card (Signs G)
  rw [signs_card, ← hc]
  push_cast
  rw [hd, mul_div_mul_left _ _ (by norm_num : (2 : ℝ) ≠ 0)]

/-- The law of the component sums need only be invariant under coordinate flips. -/
theorem slide_super_uniform (hG : 1 ≤ G) (eps : ℝ) (heps : 0 ≤ eps)
    (μ : Measure (Fin G → ℝ)) [IsProbabilityMeasure μ]
    (hinv : ∀ s : Signs G, MeasurePreserving (fun x : Fin G → ℝ => s • x) μ μ)
    (α : ℝ) (hα : 0 ≤ α) :
    μ.real {x | slideP hG eps x ≤ α} ≤ α := by
  simp only [slideP_eq]
  apply group_super_uniform (Signs G) μ hinv _ (allowance eps) _ _ _ α hα
  · fun_prop
  · unfold allowance
    fun_prop
  · intro x
    unfold allowance
    positivity

/-- The all-positive assignment always counts. The C diagnostic `p_min`
can be stronger because it uses only the nonzero component count. -/
theorem slide_lower (hG : 1 ≤ G) (eps : ℝ) (heps : 0 ≤ eps) (x : Fin G → ℝ) :
    1 / (2 : ℝ) ^ (G - 1) ≤ slideP hG eps x := by
  unfold slideP
  apply div_le_div_of_nonneg_right _ (by positivity)
  rw [← Nat.cast_one (R := ℝ), Nat.cast_le]
  refine one_le_card.mpr ⟨1, mem_filter.mpr ⟨?_, rfl⟩⟩
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  rw [one_smul]
  exact sub_le_self _ (by unfold allowance; positivity)

theorem six_components (eps : ℝ) (heps : 0 ≤ eps) (x : Fin 6 → ℝ) :
    1 / 32 ≤ slideP (by decide) eps x ∧ (1 / 32 : ℝ) = 0.03125 := by
  constructor
  · rw [show (1 : ℝ) / 32 = 1 / 2 ^ ((6 : ℕ) - 1) by norm_num]
    exact slide_lower (by decide) eps heps x
  · norm_num

end Slides

end QuickMAFFS.Spatial

#print axioms QuickMAFFS.Spatial.H_symm
#print axioms QuickMAFFS.Spatial.bm_diag
#print axioms QuickMAFFS.Spatial.bm_trace
#print axioms QuickMAFFS.Spatial.bm_trace_sq
#print axioms QuickMAFFS.Spatial.bm_trace_pairs
#print axioms QuickMAFFS.Spatial.orbit_bound
#print axioms QuickMAFFS.Spatial.group_super_uniform
#print axioms QuickMAFFS.Spatial.signs_card
#print axioms QuickMAFFS.Spatial.sign_super_uniform
#print axioms QuickMAFFS.Spatial.slideP_eq
#print axioms QuickMAFFS.Spatial.slide_super_uniform
#print axioms QuickMAFFS.Spatial.slide_lower
#print axioms QuickMAFFS.Spatial.six_components
