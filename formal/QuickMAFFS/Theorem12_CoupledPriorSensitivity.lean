import QuickMAFFS.Theorem4_ModeratedCinelliHazlett
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# Coupled-prior sensitivity

A bounded shift in log variance changes both the fitted location and the
cross-gene spread. We bound these changes separately, then compare the
clipped statistics of Theorem 4 at fixed prior degrees of freedom.
-/

namespace QuickMAFFS.CoupledCH

noncomputable section

open Real

/-- Maximum fraction of the log shift retained by a trimmed mean. -/
def trimWeight (pTrim πZ : ℝ) : ℝ := min 1 (πZ / (1 - pTrim))

/-- A cap on each weight and a budget on the total drop bound scale contraction. -/
theorem coupled_s02_contraction {G : ℕ} (hG : 0 < G) {s02 pTrim πZ ry : ℝ}
    (hs02 : 0 ≤ s02) (hp : pTrim ∈ Set.Ico (0 : ℝ) 1)
    (hπ : πZ ∈ Set.Icc (0 : ℝ) 1) (hry : ry ∈ Set.Ico (0 : ℝ) 1)
    (w δ : Fin G → ℝ) (hw0 : ∀ i, 0 ≤ w i) (hw1 : ∑ i, w i = 1)
    (hwcap : ∀ i, w i ≤ 1 / ((1 - pTrim) * G))
    (hδ : ∀ i, δ i ∈ Set.Icc (0 : ℝ) (-Real.log (1 - ry)))
    (hsum : ∑ i, δ i ≤ πZ * G * (-Real.log (1 - ry))) :
    s02 * (1 - ry) ^ trimWeight pTrim πZ ≤ s02 * Real.exp (-(∑ i, w i * δ i)) ∧
    s02 * Real.exp (-(∑ i, w i * δ i)) ≤ s02 := by
  have hG' : 0 < (G : ℝ) := by exact_mod_cast hG
  have hp' := sub_pos.mpr hp.2
  have hy := sub_pos.mpr hry.2
  let Δ := -Real.log (1 - ry)
  have hΔ : 0 ≤ Δ := neg_nonneg.mpr (Real.log_nonpos hy.le (sub_le_self _ hry.1))
  have hpos : 0 ≤ ∑ i, w i * δ i :=
    Finset.sum_nonneg fun i _ => mul_nonneg (hw0 i) (hδ i).1
  have hbound : ∑ i, w i * δ i ≤ trimWeight pTrim πZ * Δ := by
    rw [trimWeight, min_mul_of_nonneg _ _ hΔ]
    apply le_min
    · rw [← hw1, Finset.sum_mul]
      exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hδ i).2 (hw0 i)
    · calc
        _ ≤ ∑ i, (1 / ((1 - pTrim) * G)) * δ i :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hwcap i) (hδ i).1
        _ ≤ (1 / ((1 - pTrim) * G)) * (πZ * G * Δ) := by
          rw [← Finset.mul_sum]
          exact mul_le_mul_of_nonneg le_rfl hsum (by positivity)
            (mul_nonneg (mul_nonneg hπ.1 hG'.le) hΔ)
        _ = _ := by field_simp
  constructor
  · apply mul_le_mul_of_nonneg_left _ hs02
    rw [Real.rpow_def_of_pos hy, Real.exp_le_exp, mul_comm, ← neg_le_neg_iff]
    simpa [Δ] using hbound
  · exact mul_le_of_le_one_right hs02 (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hpos))

/-- The lower scale bound decreases from the original scale to full contraction. -/
theorem coupled_s02_boundary_and_monotone {s02 pTrim ry : ℝ}
    (hs02 : 0 ≤ s02) (hp : pTrim ∈ Set.Ico (0 : ℝ) 1) (hry : ry ∈ Set.Ico (0 : ℝ) 1) :
    s02 * (1 - ry) ^ trimWeight pTrim 0 = s02 ∧
    s02 * (1 - ry) ^ trimWeight pTrim 1 = s02 * (1 - ry) ∧
    AntitoneOn (fun πZ => s02 * (1 - ry) ^ trimWeight pTrim πZ) (Set.Icc 0 1) := by
  have hd := sub_pos.mpr hp.2
  have hfull : 1 ≤ 1 / (1 - pTrim) := by
    rw [le_div_iff₀ hd, one_mul]
    exact sub_le_self _ hp.1
  refine ⟨by simp [trimWeight], by rw [trimWeight, min_eq_left hfull, Real.rpow_one], ?_⟩
  intro x _ y _ hxy
  apply mul_le_mul_of_nonneg_left _ hs02
  apply Real.rpow_le_rpow_of_exponent_ge (sub_pos.mpr hry.2) (sub_le_self _ hry.1)
  exact min_le_min le_rfl (div_le_div_of_nonneg_right hxy hd.le)

/-- Sample variance across the panel, with Bessel's correction. -/
def sampleVar {G : ℕ} (e : Fin G → ℝ) : ℝ :=
  let mean := (∑ i, e i) / (G : ℝ)
  (∑ i, (e i - mean) ^ 2) / ((G : ℝ) - 1)

private theorem root_sum_sq_sub_le {G : ℕ} (x y : Fin G → ℝ) :
    √(∑ i, (x i - y i) ^ 2) ≤ √(∑ i, x i ^ 2) + √(∑ i, y i ^ 2) := by
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ x (fun i => -y i)
  simp only [mul_neg, Finset.sum_neg_distrib, neg_sq] at hcs
  apply Real.sqrt_le_iff.mpr
  refine ⟨by positivity, ?_⟩
  simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    mul_assoc, ← Finset.mul_sum]
  rw [add_sq, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
  linarith

/-- The support budget limits the mean drop. The variance bound saturates
at half the panel, where the quadratic in the mean reaches its maximum. -/
private theorem drop_variance_le {G : ℕ} (hG : 1 < (G : ℝ)) (δ : Fin G → ℝ)
    {Δ πZ : ℝ} (hΔ : 0 ≤ Δ) (hδ : ∀ i, δ i ∈ Set.Icc (0 : ℝ) Δ)
    (hcnt : ((Finset.univ.filter fun i => 0 < δ i).card : ℝ) ≤ πZ * G) :
    let q := min πZ (1 / 2)
    sampleVar δ ≤ (G : ℝ) / (G - 1 : ℝ) * q * (1 - q) * Δ ^ 2 := by
  intro q
  have hg : 0 < (G : ℝ) := lt_trans zero_lt_one hG
  let μ := (∑ i, δ i) / (G : ℝ)
  have hsum : ∑ i, δ i = G * μ := (mul_div_cancel₀ _ hg.ne').symm
  have hμ : μ ≤ πZ * Δ := by
    apply (div_le_iff₀ hg).mpr
    rw [← Finset.sum_filter_of_ne (p := fun i => 0 < δ i)
      (fun i _ h => lt_of_le_of_ne (hδ i).1 (Ne.symm h))]
    calc
      _ ≤ ((Finset.univ.filter fun i => 0 < δ i).card : ℝ) * Δ := by
        simpa only [nsmul_eq_mul] using
          (Finset.univ.filter fun i => 0 < δ i).sum_le_card_nsmul δ Δ (fun i _ => (hδ i).2)
      _ ≤ πZ * G * Δ := mul_le_mul_of_nonneg_right hcnt hΔ
      _ = _ := by ring
  have hquad : μ * (Δ - μ) ≤ q * (1 - q) * Δ ^ 2 := by
    rcases le_total πZ (1 / 2) with h | h
    · rw [show q = πZ from min_eq_left h]
      have hhalf : πZ * Δ ≤ Δ / 2 := by linarith [mul_le_mul_of_nonneg_right h hΔ]
      linarith [mul_nonneg (sub_nonneg.mpr hμ) (show 0 ≤ Δ - πZ * Δ - μ by linarith)]
    · rw [show q = 1 / 2 from min_eq_right h]
      linarith [sq_nonneg (μ - Δ / 2)]
  have hsq : ∑ i, δ i ^ 2 ≤ Δ * ∑ i, δ i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      rw [sq]
      exact mul_le_mul_of_nonneg_right (hδ i).2 (hδ i).1
  change (∑ i, (δ i - μ) ^ 2) / ((G : ℝ) - 1) ≤ _
  calc
    _ ≤ (G * (μ * (Δ - μ))) / ((G : ℝ) - 1) := by
      apply div_le_div_of_nonneg_right _ (sub_nonneg.mpr hG.le)
      simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, mul_assoc,
        ← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, hsum]
      rw [hsum] at hsq
      linarith
    _ ≤ (G * (q * (1 - q) * Δ ^ 2)) / ((G : ℝ) - 1) :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hquad hg.le) (sub_nonneg.mpr hG.le)
    _ = _ := by ring

/-- A support-limited shift can increase the sample standard deviation
by at most the standard deviation bound for the shift itself. -/
theorem coupled_sampleVar_upper_bound {G : ℕ} (hG : 1 < G) (e δ : Fin G → ℝ)
    {Δ πZ : ℝ} (hΔ : 0 ≤ Δ) (hπ : πZ ∈ Set.Icc (0 : ℝ) 1)
    (hδ : ∀ i, δ i ∈ Set.Icc (0 : ℝ) Δ)
    (hcnt : ((Finset.univ.filter fun i => 0 < δ i).card : ℝ) ≤ πZ * G) :
    let πEff := min πZ (1 / 2)
    √(sampleVar (fun i => e i - δ i)) ≤
      √(sampleVar e) + √((G : ℝ) / ((G : ℝ) - 1) * πEff * (1 - πEff)) * Δ := by
  intro πEff
  have hg : 1 < (G : ℝ) := by exact_mod_cast hG
  have hq : 0 ≤ πEff := le_min hπ.1 (by norm_num)
  have hq' : πEff ≤ 1 := (min_le_left _ _).trans hπ.2
  have hdrop : √(sampleVar δ) ≤
      √((G : ℝ) / ((G : ℝ) - 1) * πEff * (1 - πEff)) * Δ := by
    have hcoef : 0 ≤ (G : ℝ) / ((G : ℝ) - 1) * πEff * (1 - πEff) :=
      mul_nonneg (mul_nonneg (div_nonneg (by positivity) (sub_nonneg.mpr hg.le)) hq)
        (sub_nonneg.mpr hq')
    rw [← Real.sqrt_sq hΔ, ← Real.sqrt_mul hcoef]
    exact Real.sqrt_le_sqrt (drop_variance_le hg δ hΔ hδ hcnt)
  refine le_trans ?_ (add_le_add_right hdrop _)
  let x := fun i => e i - (∑ j, e j) / (G : ℝ)
  let y := fun i => δ i - (∑ j, δ j) / (G : ℝ)
  unfold sampleVar
  simp only [Finset.sum_sub_distrib, sub_div, sub_sub_sub_comm (e _) (δ _),
    Real.sqrt_div (show 0 ≤ ∑ i : Fin G, _ ^ 2 from Finset.sum_nonneg fun _ _ => sq_nonneg _)]
  rw [← add_div]
  exact div_le_div_of_nonneg_right (root_sum_sq_sub_le x y) (Real.sqrt_nonneg _)

/-- Shifting just two of four identical log variances creates dispersion. -/
theorem coupled_partial_pi_inflates_variance :
    ∃ (e δ : Fin 4 → ℝ), (∀ i, δ i ∈ Set.Icc (0 : ℝ) 1) ∧
      sampleVar e < sampleVar (fun i => e i - δ i) := by
  refine ⟨fun _ => 0, fun i => if i.val < 2 then 1 else 0, ?_, ?_⟩
  · intro i
    by_cases hi : i.val < 2 <;> simp [hi]
  · simp only [sampleVar, Fin.sum_univ_succ]
    norm_num

/-- Change the prior while keeping the short-regression inputs fixed. -/
def withPrior (m : QuickMAFFS.CH.Model) (d0' s02' : ℝ)
    (hd : 0 ≤ d0') (hs : 0 ≤ s02') : QuickMAFFS.CH.Model :=
  { m with d₀ := d0', s02 := s02', priorDf := hd, priorVar := hs }

open QuickMAFFS.CH

/-- At fixed prior degrees of freedom the largest scale gives the smallest
clipped statistic, since only its positive denominator changes. -/
theorem tC_conservative_over_prior_box (m : QuickMAFFS.CH.Model)
    {d0' s02_lo s02_hi s02' θ a b : ℝ}
    (hd : 0 ≤ d0') (hlo : 0 ≤ s02_lo) (h1 : s02_lo ≤ s02') (h2 : s02' ≤ s02_hi)
    (ha : a < 1) (hb : b < 1) :
    QuickMAFFS.CH.tC (withPrior m d0' s02_hi hd (hlo.trans (h1.trans h2))) θ a b ≤
      QuickMAFFS.CH.tC (withPrior m d0' s02' hd (hlo.trans h1)) θ a b := by
  let m' := withPrior m d0' s02' hd (hlo.trans h1)
  have hn := (domain m').1
  have hx := mul_pos m.info (sub_pos.mpr ha)
  have hse : 0 < seAdj m' a b := by
    have hnum := add_pos_of_nonneg_of_pos (mul_nonneg hd (hlo.trans h1))
      (mul_pos m.rss (sub_pos.mpr hb))
    exact Real.sqrt_pos.mpr (div_pos (div_pos hnum hn) hx)
  unfold tC
  apply div_le_div_of_nonneg_left (le_max_left _ _) hse
  apply Real.sqrt_le_sqrt
  apply div_le_div_of_nonneg_right _ hx.le
  apply div_le_div_of_nonneg_right _ hn.le
  exact add_le_add_left (mul_le_mul_of_nonneg_left h2 hd) _

#print axioms coupled_s02_contraction
#print axioms coupled_s02_boundary_and_monotone
#print axioms coupled_sampleVar_upper_bound
#print axioms coupled_partial_pi_inflates_variance
#print axioms tC_conservative_over_prior_box

end

end QuickMAFFS.CoupledCH
