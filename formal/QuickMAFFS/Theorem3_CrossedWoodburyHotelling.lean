import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals

/-!
Exact real identities used by `native/quickmaffs_joint_multiomic.c`.

In `likelihood` the design is residualised against the fixed effects. In these
coordinates U is the concatenation [Z_A, Z_B], with M indexed by the disjoint
union of the two sets of levels. D contains variance ratios relative to e.
The precision in original units carries a further factor 1/e.

The tail comparison concerns the two reference laws. It does not assume that
the estimated jackknife statistic itself has an exact F distribution.
-/

namespace QuickMAFFS

open Matrix MeasureTheory Filter Set
open scoped Topology

section Crossed

variable {N M : Type*} [Fintype N] [Fintype M] [DecidableEq N] [DecidableEq M]

/-- Both inverse products in residual variance units. Positive definiteness
of D already guarantees invertibility of the compressed system S and of V. -/
theorem compressedWoodbury (U : Matrix N M ℝ) (D : Matrix M M ℝ) (hD : D.PosDef) :
    let V := 1 + U * D * Uᵀ
    let S := D⁻¹ + Uᵀ * U
    let Q := 1 - U * S⁻¹ * Uᵀ
    V * Q = 1 ∧ Q * V = 1 := by
  intro V S Q
  have hS : S.PosDef := by
    apply hD.inv.add_posSemidef
    simpa only [conjTranspose_eq_transpose_of_trivial] using
      posSemidef_conjTranspose_mul_self U
  have hV : V.PosDef := by
    apply PosDef.one.add_posSemidef
    simpa only [conjTranspose_eq_transpose_of_trivial] using
      hD.posSemidef.mul_mul_conjTranspose_same U
  have hinv : V⁻¹ = Q := by
    simpa [V, Q, S] using
      Matrix.add_mul_mul_inv_eq_sub (1 : Matrix N N ℝ) U D Uᵀ isUnit_one hD.isUnit
        (by simpa [S] using hS.isUnit)
  rw [← hinv]
  have hd := (Matrix.isUnit_iff_isUnit_det V).mp hV.isUnit
  exact ⟨V.mul_nonsing_inv hd, V.nonsing_inv_mul hd⟩

/-- The scaled solve in `likelihood` uses R diagonal with entries √(vᵢ/e).
Absorbing R into the design also covers fitted variances equal to zero. -/
theorem scaledWoodbury (U : Matrix N M ℝ) (R : Matrix M M ℝ) (hR : R.IsSymm) :
    let V := 1 + U * (R * R) * Uᵀ
    let T := 1 + R * (Uᵀ * U) * R
    let Q := 1 - U * (R * T⁻¹ * R) * Uᵀ
    V * Q = 1 ∧ Q * V = 1 := by
  have h := compressedWoodbury (U * R) 1 PosDef.one
  simp only [Matrix.transpose_mul, hR.eq, Matrix.mul_one, inv_one, Matrix.mul_assoc] at h ⊢
  exact h

end Crossed

/-- The sum of squares accumulated for twice the cross-block Fisher information.
Symmetry of P makes the second block the transpose of the first. -/
theorem traceContraction {N I J : Type*} [Fintype N] [Fintype I] [Fintype J]
    (A : Matrix N I ℝ) (B : Matrix N J ℝ) (P : Matrix N N ℝ) (hP : P.IsSymm) :
    Matrix.trace ((Aᵀ * P * B) * (Bᵀ * P * A)) =
      ∑ i, ∑ j, (Aᵀ * P * B) i j ^ 2 := by
  have ht : Bᵀ * P * A = (Aᵀ * P * B)ᵀ := by
    rw [transpose_mul, transpose_mul, transpose_transpose, hP.eq, Matrix.mul_assoc]
  rw [ht]
  simp only [Matrix.trace, diag_apply, Matrix.mul_apply, transpose_apply, sq]

/-- In `raw` each complete-pair residual cross-product (including each RSS)
is multiplied by ‖t‖²/(n-p), applying n/(n-p) to the ML contrast covariance. -/
theorem pairedCovarianceCorrection (n p cross tSq : ℝ) (hp : 0 ≤ p) (hn : p < n) :
    cross * (tSq / (n - p)) = n / (n - p) * (cross / n * tSq) := by
  have hn' := hp.trans_lt hn
  have hd := sub_pos.mpr hn
  field_simp

/-- Integrate the F(2,d) density on the positive half-line from the
Hotelling threshold d w/(2ν). At w = 0 the same identity gives mass one. -/
theorem hotellingSurvival (w ν : ℝ) (hw : 0 ≤ w) (hν : 1 < ν) :
    let d := ν - 1
    (∫ x : ℝ in Ioi (d * w / (2 * ν)), (1 + 2 / d * x) ^ (-(d / 2) - 1)) =
      (1 + w / ν) ^ (-(d / 2)) := by
  intro d
  have hd : 0 < d := sub_pos.mpr hν
  have hν0 : 0 < ν := by linarith
  let a := d * w / (2 * ν)
  have ha : 0 ≤ a := by unfold a; positivity
  let g := fun x : ℝ => -((1 + 2 / d * x) ^ (-(d / 2)))
  have hderiv : ∀ x ∈ Ici a, HasDerivAt g ((1 + 2 / d * x) ^ (-(d / 2) - 1)) x := by
    intro x hx
    have hx0 : 0 ≤ x := ha.trans hx
    have hb : 0 < 1 + 2 / d * x := by positivity
    have h := (((hasDerivAt_id' x).const_mul (2 / d)).const_add 1).rpow_const
      (p := -(d / 2)) (Or.inl hb.ne')
    have hc : 2 / d * 1 * -(d / 2) = -1 := by field_simp
    simpa only [hc, neg_one_mul, neg_neg] using! h.neg
  have hlim : Tendsto g atTop (𝓝 0) := by
    have hb : Tendsto (fun x : ℝ => 1 + 2 / d * x) atTop atTop :=
      tendsto_atTop_add_const_left _ _ (tendsto_id.const_mul_atTop (by positivity))
    simpa only [neg_zero] using!
      ((tendsto_rpow_neg_atTop (show 0 < d / 2 by positivity)).comp hb).neg
  have hbase : 1 + 2 / d * a = 1 + w / ν := by
    unfold a
    field_simp
  rw [integral_Ioi_of_hasDerivAt_of_nonneg' hderiv _ hlim]
  · simp only [g, zero_sub, neg_neg, hbase]
  · intro x hx
    have hx0 : 0 < x := ha.trans_lt hx
    positivity

/-- The exp/log1p evaluation in `mix_row` (AT(23)), with real arithmetic. -/
theorem hotellingLogTail (w ν : ℝ) (hw : 0 ≤ w) (hν : 1 < ν) :
    Real.exp (-0.5 * (ν - 1) * Real.log (1 + w / ν)) =
      (1 + w / ν) ^ (-((ν - 1) / 2)) := by
  have hν0 : 0 < ν := by linarith
  rw [Real.rpow_def_of_pos (by positivity)]
  congr 1
  ring

/-- At every positive statistic the χ²₂ reference gives a strictly
smaller p-value than the finite-ν Hotelling reference. -/
theorem chiSquareTailLT (w ν : ℝ) (hw : 0 < w) (hν : 1 < ν) :
    Real.exp (-w / 2) < (1 + w / ν) ^ (-((ν - 1) / 2)) := by
  have hν0 : 0 < ν := by linarith
  have hx : 0 < w / ν := div_pos hw hν0
  have hlog := Real.log_one_add_le_self (x := w / ν) (by linarith)
  have hlt : (ν - 1) * Real.log (1 + w / ν) < w := calc
    _ ≤ (ν - 1) * (w / ν) := mul_le_mul_of_nonneg_left hlog (sub_nonneg.mpr hν.le)
    _ < ν * (w / ν) := mul_lt_mul_of_pos_right (by linarith) hx
    _ = w := mul_div_cancel₀ _ hν0.ne'
  rw [Real.rpow_def_of_pos (by positivity), Real.exp_lt_exp]
  linarith

/-- Squaring reduces the comparison to exact rational arithmetic. -/
theorem hotellingFourBound :
    let s := (1 + (5.99 : ℝ) / 4) ^ (-(((4 : ℝ) - 1) / 2))
    0.25 < s ∧ 0.25 = (5 : ℝ) * 0.05 := by
  intro s
  have hs : 0 < s := by unfold s; positivity
  have hsq : (0.25 : ℝ) ^ 2 < s ^ 2 := by
    unfold s
    rw [← Real.rpow_mul_natCast (by positivity),
      show -(((4 : ℝ) - 1) / 2) * ↑(2 : ℕ) = -↑(3 : ℕ) by norm_num,
      Real.rpow_neg (by positivity), Real.rpow_natCast]
    norm_num
  exact ⟨by nlinarith, by norm_num⟩

#print axioms compressedWoodbury
#print axioms scaledWoodbury
#print axioms traceContraction
#print axioms pairedCovarianceCorrection
#print axioms hotellingSurvival
#print axioms hotellingLogTail
#print axioms chiSquareTailLT
#print axioms hotellingFourBound

end QuickMAFFS
