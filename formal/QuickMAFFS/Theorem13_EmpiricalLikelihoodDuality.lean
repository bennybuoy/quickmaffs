import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Theorem 13. One-dimensional empirical likelihood

Maximising the product of the affine factors avoids taking logs at the
boundary. A score root then gives explicit primal weights. The same weights
certify the minimum and can be mixed to prove convexity in the target mean.
-/

namespace QuickMAFFS.EmpiricalLikelihood

open Finset
noncomputable section

/-- Multipliers for which every logarithm has a positive argument. -/
def dualDomain {n : ℕ} (x : Fin n → ℝ) (μ : ℝ) : Set ℝ :=
  {t : ℝ | ∀ i : Fin n, 0 < 1 + t * (x i - μ)}

def dualObj {n : ℕ} (x : Fin n → ℝ) (μ t : ℝ) : ℝ :=
  ∑ i : Fin n, Real.log (1 + t * (x i - μ))

def dualScore {n : ℕ} (x : Fin n → ℝ) (μ t : ℝ) : ℝ :=
  ∑ i : Fin n, (x i - μ) / (1 + t * (x i - μ))

section Multiplier

variable {n : ℕ} {x : Fin n → ℝ} {μ t : ℝ}

private lemma zero_mem : 0 ∈ dualDomain x μ := by
  intro i
  simp

private lemma domain_open : IsOpen (dualDomain x μ) := by
  unfold dualDomain
  rw [Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun i => isOpen_lt continuous_const (by fun_prop)

/-- The maximum observation sets the left endpoint and the minimum sets the right. -/
private lemma domain_interval {lo hi : Fin n}
    (hlo : x lo < μ) (hhi : μ < x hi)
    (hmin : ∀ i, x lo ≤ x i) (hmax : ∀ i, x i ≤ x hi) :
    dualDomain x μ = Set.Ioo (-1 / (x hi - μ)) (-1 / (x lo - μ)) := by
  ext s
  rw [Set.mem_Ioo, div_lt_iff₀ (sub_pos.mpr hhi), lt_div_iff_of_neg (sub_neg.mpr hlo)]
  constructor
  · intro hs
    exact ⟨by linarith [hs hi], by linarith [hs lo]⟩
  · rintro ⟨hl, hr⟩ i
    rcases le_total 0 s with h | h
    · linarith [mul_le_mul_of_nonneg_left (hmin i) h]
    · linarith [mul_le_mul_of_nonpos_left (hmax i) h]

private lemma obj_deriv (ht : t ∈ dualDomain x μ) :
    HasDerivAt (dualObj x μ) (dualScore x μ t) t := by
  unfold dualObj dualScore
  refine HasDerivAt.fun_sum fun i _ => ?_
  simpa only [one_mul] using
    (((hasDerivAt_id' t).mul_const (x i - μ)).const_add 1).log (ht i).ne'

private lemma score_strictAnti (hhi : ∃ i, μ < x i) :
    StrictAntiOn (dualScore x μ) (dualDomain x μ) := by
  obtain ⟨j, hj⟩ := hhi
  intro s hs u hu hsu
  unfold dualScore
  apply sum_lt_sum
  · intro i _
    rw [div_le_div_iff₀ (hu i) (hs i)]
    linarith only [mul_le_mul_of_nonneg_right hsu.le (sq_nonneg (x i - μ))]
  · refine ⟨j, mem_univ _, ?_⟩
    rw [div_lt_div_iff₀ (hu j) (hs j)]
    linarith only [mul_lt_mul_of_pos_right hsu (pow_pos (sub_pos.mpr hj) 2)]

/-- The product is one at zero and vanishes at both endpoints, so its
maximum on the closed interval gives an interior maximum of the log sum. -/
private lemma exists_root {lo hi : Fin n} (hlo : x lo < μ) (hhi : μ < x hi)
    (hd : dualDomain x μ = Set.Ioo (-1 / (x hi - μ)) (-1 / (x lo - μ))) :
    ∃ s ∈ dualDomain x μ, dualScore x μ s = 0 := by
  let P (s : ℝ) := ∏ i, (1 + s * (x i - μ))
  have hz := zero_mem (x := x) (μ := μ)
  rw [hd] at hz
  obtain ⟨s, hs, hmax⟩ := isCompact_Icc.exists_isMaxOn
    ⟨0, Set.Ioo_subset_Icc_self hz⟩ (f := P) (by unfold P; fun_prop)
  have hp : 0 < P s := lt_of_lt_of_le (by simp [P]) (hmax (Set.Ioo_subset_Icc_self hz))
  have hboundary (i : Fin n) (h : x i - μ ≠ 0) : s ≠ -1 / (x i - μ) := by
    intro he
    apply hp.ne'
    exact prod_eq_zero (mem_univ i) (by rw [he, div_mul_cancel₀ _ h]; ring)
  have hs' : s ∈ dualDomain x μ := by
    rw [hd]
    exact ⟨hs.1.lt_of_ne (hboundary hi (sub_pos.mpr hhi).ne').symm,
      hs.2.lt_of_ne (hboundary lo (sub_neg.mpr hlo).ne)⟩
  have hlog (u : ℝ) (hu : u ∈ dualDomain x μ) : Real.log (P u) = dualObj x μ u :=
    Real.log_prod fun i _ => (hu i).ne'
  have hm : IsMaxOn (dualObj x μ) (dualDomain x μ) s := by
    intro u hu
    change dualObj x μ u ≤ dualObj x μ s
    rw [← hlog u hu, ← hlog s hs']
    exact Real.log_le_log (prod_pos fun i _ => hu i)
      (hmax (Set.Ioo_subset_Icc_self (hd ▸ hu)))
  exact ⟨s, hs', (hm.isLocalMax (domain_open.mem_nhds hs')).hasDerivAt_eq_zero (obj_deriv hs')⟩

/-- Strict concavity and a unique interior score root when the data straddle the target. -/
theorem existsUnique_el_multiplier {n : ℕ} (x : Fin n → ℝ) (μ : ℝ)
    (hlo : ∃ i, x i < μ) (hhi : ∃ j, μ < x j) :
    StrictConcaveOn ℝ (dualDomain x μ) (dualObj x μ) ∧
    ∃! t : ℝ, t ∈ dualDomain x μ ∧ dualScore x μ t = 0 := by
  have hanti := score_strictAnti hhi
  obtain ⟨i, hi⟩ := hlo
  obtain ⟨j, hj⟩ := hhi
  obtain ⟨a, _, ha⟩ := exists_min_image univ x ⟨i, mem_univ _⟩
  obtain ⟨b, _, hb⟩ := exists_max_image univ x ⟨j, mem_univ _⟩
  have h₁ := (ha i (mem_univ _)).trans_lt hi
  have h₂ := hj.trans_le (hb j (mem_univ _))
  have hd := domain_interval h₁ h₂ (fun k => ha k (mem_univ _)) (fun k => hb k (mem_univ _))
  constructor
  · refine StrictAntiOn.strictConcaveOn_of_deriv (by rw [hd]; exact convex_Ioo _ _)
      (fun _ h => (obj_deriv h).continuousAt.continuousWithinAt) ?_
    rw [domain_open.interior_eq]
    intro s hs u hu hsu
    rw [(obj_deriv hs).deriv, (obj_deriv hu).deriv]
    exact hanti hs hu hsu
  · obtain ⟨s, hs, hr⟩ := exists_root h₁ h₂ hd
    exact ⟨s, ⟨hs, hr⟩, fun _ h => hanti.injOn h.1 hs (h.2.trans hr.symm)⟩

#print axioms existsUnique_el_multiplier

end Multiplier

section Duality

variable {n : ℕ} [NeZero n] {x : Fin n → ℝ} {μ t : ℝ}

/-- Apply log y ≤ y - 1 to yᵢ = n pᵢ (1 + t (xᵢ - μ)).
The two primal constraints make the sum of the upper bounds zero. -/
private lemma weak_duality (ht : t ∈ dualDomain x μ)
    (p : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hs : ∑ i, p i = 1)
    (hm : ∑ i, p i * x i = μ) :
    2 * dualObj x μ t ≤ -2 * ∑ i, Real.log ((n : ℝ) * p i) := by
  have hn : 0 < (n : ℝ) := Nat.cast_pos.mpr (NeZero.pos n)
  let y (i : Fin n) := (n : ℝ) * p i * (1 + t * (x i - μ))
  have hy : ∑ i, y i = (n : ℝ) := by
    calc
      _ = ∑ i, (n : ℝ) * (p i + t * (p i * x i - p i * μ)) := by
        apply sum_congr rfl
        intros
        unfold y
        ring
      _ = _ := by
        rw [← mul_sum, sum_add_distrib, ← mul_sum, sum_sub_distrib, ← sum_mul, hs, hm]
        ring
  have h : (∑ i, Real.log ((n : ℝ) * p i)) + dualObj x μ t ≤ 0 := by
    unfold dualObj
    rw [← sum_add_distrib]
    calc
      _ ≤ ∑ i, (y i - 1) := by
        refine sum_le_sum fun i _ => ?_
        have hnp := mul_pos hn (hp i)
        rw [← Real.log_mul hnp.ne' (ht i).ne']
        exact Real.log_le_sub_one_of_pos (mul_pos hnp (ht i))
      _ = 0 := by simp [sum_sub_distrib, hy]
  linarith only [h]

/-- At a score root the weights 1 / (n (1 + t (xᵢ - μ))) attain the bound. -/
private lemma primal_attainment (ht : t ∈ dualDomain x μ) (hr : dualScore x μ t = 0) :
    ∃ p : Fin n → ℝ, (∀ i, 0 < p i) ∧ ∑ i, p i = 1 ∧ ∑ i, p i * x i = μ ∧
      2 * dualObj x μ t = -2 * ∑ i, Real.log ((n : ℝ) * p i) := by
  have hn : 0 < (n : ℝ) := Nat.cast_pos.mpr (NeZero.pos n)
  let p (i : Fin n) := (1 / (1 + t * (x i - μ))) / (n : ℝ)
  have hs : ∑ i, p i = 1 := by
    calc
      _ = (∑ i, (1 - t * ((x i - μ) / (1 + t * (x i - μ))))) / (n : ℝ) := by
        rw [sum_div]
        refine sum_congr rfl fun i _ => ?_
        unfold p
        have hi := ht i
        field_simp
        ring
      _ = 1 := by
        rw [sum_sub_distrib, ← mul_sum, show (∑ i, (x i - μ) / (1 + t * (x i - μ))) = 0 from hr]
        simp [hn.ne']
  refine ⟨p, fun i => div_pos (one_div_pos.mpr (ht i)) hn, hs, ?_, ?_⟩
  · have h : ∑ i, (p i * x i - p i * μ) = dualScore x μ t / (n : ℝ) := by
      unfold dualScore
      rw [sum_div]
      refine sum_congr rfl fun i _ => ?_
      unfold p
      ring
    rw [sum_sub_distrib, ← sum_mul, hs, hr, zero_div] at h
    linarith
  · have h : ∑ i, Real.log ((n : ℝ) * p i) = -dualObj x μ t := by
      unfold dualObj
      rw [← sum_neg_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold p
      rw [mul_div_cancel₀ _ hn.ne', one_div, Real.log_inv]
    rw [h]
    ring

/-- The likelihood ratio is non-negative, vanishes exactly at the sample
mean and bounds every feasible primal objective from below. -/
theorem owen_el_primal_duality_and_nonneg {n : ℕ} [NeZero n] (x : Fin n → ℝ) (μ : ℝ)
    {t : ℝ} (hdom : t ∈ dualDomain x μ) (hroot : dualScore x μ t = 0) :
    let R := 2 * dualObj x μ t
    0 ≤ R ∧
    (R = 0 ↔ ∑ i : Fin n, x i = (n : ℝ) * μ) ∧
    (∀ p : Fin n → ℝ, (∀ i, 0 < p i) → ∑ i, p i = 1 → ∑ i, p i * x i = μ →
      R ≤ -2 * ∑ i : Fin n, Real.log ((n : ℝ) * p i)) := by
  have hz : (0 : ℝ) ∈ dualDomain x μ := zero_mem
  have hzero : dualObj x μ 0 = 0 := by simp [dualObj]
  have hmax {s u : ℝ} (hs : s ∈ dualDomain x μ) (hu : u ∈ dualDomain x μ)
      (hr : dualScore x μ u = 0) : dualObj x μ s ≤ dualObj x μ u := by
    obtain ⟨p, hp, hsum, hm, heq⟩ := primal_attainment hu hr
    linarith only [heq, weak_duality hs p hp hsum hm]
  have hmean : dualScore x μ 0 = 0 ↔ ∑ i, x i = (n : ℝ) * μ := by
    simp [dualScore, sum_sub_distrib, sub_eq_zero]
  have hnonneg := hmax hz hdom hroot
  dsimp only
  refine ⟨by linarith, ⟨?_, ?_⟩, weak_duality hdom⟩
  · intro heq
    have hm : IsMaxOn (dualObj x μ) (dualDomain x μ) 0 := by
      intro s hs
      change dualObj x μ s ≤ dualObj x μ 0
      linarith only [hmax hs hdom hroot, heq, hzero]
    exact hmean.mp ((hm.isLocalMax (domain_open.mem_nhds hz)).hasDerivAt_eq_zero (obj_deriv hz))
  · intro heq
    linarith only [hmax hdom hz (hmean.mpr heq), hnonneg, hzero]

#print axioms owen_el_primal_duality_and_nonneg

/-- Mix attaining weights at the two means. Their mixture is feasible at
the interpolated mean, where weak duality and concavity of log give the bound. -/
theorem owen_el_ratio_convex {n : ℕ} [NeZero n] (x : Fin n → ℝ)
    {μ₁ μ₂ θ : ℝ} (hθ : θ ∈ Set.Icc (0 : ℝ) 1)
    {t₁ t₂ tθ : ℝ}
    (hd₁ : t₁ ∈ dualDomain x μ₁) (hr₁ : dualScore x μ₁ t₁ = 0)
    (hd₂ : t₂ ∈ dualDomain x μ₂) (hr₂ : dualScore x μ₂ t₂ = 0)
    (hdθ : tθ ∈ dualDomain x ((1 - θ) * μ₁ + θ * μ₂))
    (hrθ : dualScore x ((1 - θ) * μ₁ + θ * μ₂) tθ = 0) :
    2 * dualObj x ((1 - θ) * μ₁ + θ * μ₂) tθ ≤
      (1 - θ) * (2 * dualObj x μ₁ t₁) + θ * (2 * dualObj x μ₂ t₂) := by
  obtain ⟨p, hp, sp, mp, ep⟩ := primal_attainment hd₁ hr₁
  obtain ⟨q, hq, sq, mq, eq⟩ := primal_attainment hd₂ hr₂
  have ha := sub_nonneg.mpr hθ.2
  have hb := hθ.1
  let r (i : Fin n) := (1 - θ) * p i + θ * q i
  have hpos (i : Fin n) : 0 < r i := by
    rcases hb.eq_or_lt with h | h
    · simp [r, ← h, hp i]
    · exact add_pos_of_nonneg_of_pos (mul_nonneg ha (hp i).le) (mul_pos h (hq i))
  have hs : ∑ i, r i = 1 := by
    unfold r
    rw [sum_add_distrib, ← mul_sum, ← mul_sum, sp, sq]
    ring
  have hm : ∑ i, r i * x i = (1 - θ) * μ₁ + θ * μ₂ := by
    simp only [r, add_mul, mul_assoc, sum_add_distrib, ← mul_sum, mp, mq]
  refine ((owen_el_primal_duality_and_nonneg x _ hdθ hrθ).2.2 r hpos hs hm).trans ?_
  have hn : 0 < (n : ℝ) := Nat.cast_pos.mpr (NeZero.pos n)
  have hlog : (1 - θ) * (∑ i, Real.log ((n : ℝ) * p i)) +
      θ * (∑ i, Real.log ((n : ℝ) * q i)) ≤ ∑ i, Real.log ((n : ℝ) * r i) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [show (n : ℝ) * r i = (1 - θ) * (n * p i) + θ * (n * q i) by unfold r; ring]
    exact strictConcaveOn_log_Ioi.concaveOn.2
      (mul_pos hn (hp i)) (mul_pos hn (hq i)) ha hb (sub_add_cancel _ _)
  rw [ep, eq]
  linarith only [hlog]

#print axioms owen_el_ratio_convex

end Duality

/-- The adjusted observation lies on the opposite side of μ from the sample mean. -/
theorem ael_pseudo_obs_straddles {n : ℕ} [NeZero n] (x : Fin n → ℝ) (μ a : ℝ) (ha : 0 < a)
    (hne : (∑ i, x i) / (n : ℝ) ≠ μ) :
    let xBar := (∑ i, x i) / (n : ℝ)
    let xAug : Fin (n + 1) → ℝ := Fin.snoc x (μ - a * (xBar - μ))
    (∃ i, xAug i < μ) ∧ (∃ j, μ < xAug j) := by
  have hn : 0 < (n : ℝ) := Nat.cast_pos.mpr (NeZero.pos n)
  have hc : (∑ _ : Fin n, μ) = (n : ℝ) * μ := by simp
  dsimp only
  rcases hne.lt_or_gt with h | h
  · have hex : ∃ i, x i < μ := by
      by_contra! hall
      have hsum : (∑ _ : Fin n, μ) ≤ ∑ i, x i := sum_le_sum fun i _ => hall i
      rw [hc] at hsum
      linarith only [hsum, (div_lt_iff₀ hn).mp h]
    obtain ⟨i, hi⟩ := hex
    refine ⟨⟨i.castSucc, by simpa only [Fin.snoc_castSucc] using hi⟩, ⟨Fin.last n, ?_⟩⟩
    rw [Fin.snoc_last]
    linarith only [mul_neg_of_pos_of_neg ha (sub_neg.mpr h)]
  · have hex : ∃ i, μ < x i := by
      by_contra! hall
      have hsum : (∑ i, x i) ≤ ∑ _ : Fin n, μ := sum_le_sum fun i _ => hall i
      rw [hc] at hsum
      linarith only [hsum, (lt_div_iff₀ hn).mp h]
    obtain ⟨i, hi⟩ := hex
    refine ⟨⟨Fin.last n, ?_⟩, ⟨i.castSucc, by simpa only [Fin.snoc_castSucc] using hi⟩⟩
    rw [Fin.snoc_last]
    exact sub_lt_self _ (mul_pos ha (sub_pos.mpr h))

#print axioms ael_pseudo_obs_straddles

/-- For centred observations with positive variance the Bartlett factor is
at least one half. The sum of squared residuals gives the sharper moment
inequality m₄ ≥ m₂² + m₃² / m₂. -/
theorem bartlett_dhr_ge_half {n : ℕ} [NeZero n] (z : Fin n → ℝ)
    (hcenter : ∑ i, z i = 0) (hvar : 0 < ∑ i, z i ^ 2) :
    let m2 := (∑ i, z i ^ 2) / (n : ℝ)
    let m3 := (∑ i, z i ^ 3) / (n : ℝ)
    let m4 := (∑ i, z i ^ 4) / (n : ℝ)
    (1 : ℝ) / 2 ≤ (1 / 2) * (m4 / m2 ^ 2) - (1 / 3) * (m3 ^ 2 / m2 ^ 3) := by
  intro m2 m3 m4
  have hn : 0 < (n : ℝ) := Nat.cast_pos.mpr (NeZero.pos n)
  have hp : 0 < m2 := div_pos hvar hn
  have e2 : ∑ i, z i ^ 2 = (n : ℝ) * m2 := (mul_div_cancel₀ _ hn.ne').symm
  have e3 : ∑ i, z i ^ 3 = (n : ℝ) * m3 := (mul_div_cancel₀ _ hn.ne').symm
  have e4 : ∑ i, z i ^ 4 = (n : ℝ) * m4 := (mul_div_cancel₀ _ hn.ne').symm
  have residual (b : ℝ) : 0 ≤ m4 - m2 ^ 2 - 2 * b * m3 + b ^ 2 * m2 := by
    apply nonneg_of_mul_nonneg_right _ hn
    calc
      0 ≤ ∑ i, (z i ^ 2 - m2 - b * z i) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
      _ = ∑ i, (z i ^ 4 - (2 * b) * z i ^ 3 + (b ^ 2 - 2 * m2) * z i ^ 2 +
          (2 * b * m2) * z i + m2 ^ 2) := by
        refine sum_congr rfl fun i _ => ?_
        ring
      _ = _ := by
        simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum, hcenter, e2, e3, e4,
          sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
  have h := residual (m3 / m2)
  field_simp at h ⊢
  linarith only [h, sq_nonneg m3]

#print axioms bartlett_dhr_ge_half

end
end QuickMAFFS.EmpiricalLikelihood
