import Mathlib

/-!
# QuickMAFFS 5 — Kish effective arm leverage

Exact real arithmetic for a single estimable contrast in
`qm_contrast_arm_leverage_c` (native/quickmaffs_robust_eb.c) and
`_contrast_effective_arm_leverage_py` (quickmaffs/huber_nb.py).

On a full-column-rank design the normal equations give the unnormalised dual.
The kernel normalises it before applying the relative cutoff and denominator
guards. We keep the dual unnormalised and multiply the guards by the appropriate
power of its squared norm. On a unit vector these are exactly the kernel guards.
This models neither floating-point rank decisions nor rounding of the SVD.
-/

noncomputable section

open Matrix
open scoped Classical

namespace QuickMAFFS.Kish

variable {N P : ℕ}

/-- Before unit normalisation. The intended domain has invertible Gram matrix
and nonzero contrast. The invariance identities also hold for the total Lean
expressions without imposing these two restrictions. -/
def dual (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ) : Fin N → ℝ :=
  X *ᵥ ((Xᵀ * X)⁻¹ *ᵥ c)

/-- Testing against every row implements the strict cutoff
`v i > 1e-9 * max_j |v j|`. Apply to `-v` for the negative arm. -/
def arm (v : Fin N → ℝ) (i : Fin N) : ℝ :=
  if ∀ j, 1e-9 * |v j| < v i then v i else 0

def moment (v : Fin N → ℝ) (r : ℕ) : ℝ := ∑ i, v i ^ r

def armSize (v : Fin N → ℝ) : ℝ :=
  (moment (arm v) 1) ^ 2 / max (moment (arm v) 2) (moment v 2 * (1 / 10 ^ 300))

/-- Only a one-sided dual uses the fourth-moment fallback. -/
def kish (v : Fin N → ℝ) : ℝ :=
  if arm v ≠ 0 ∧ arm (-v) ≠ 0 then
    1 / max (min (armSize v) (armSize (-v))) 1
  else
    moment v 4 / max ((moment v 2) ^ 2) ((moment v 2) ^ 2 * (1 / 10 ^ 300))

def h_eff (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ) : ℝ :=
  kish (dual X c)

theorem dual_GL (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ)
    (M : Matrix (Fin P) (Fin P) ℝ) (hM : IsUnit M) :
    dual (X * M) (Mᵀ *ᵥ c) = dual X c := by
  have h := (isUnit_iff_isUnit_det M).mp hM
  have ht := (isUnit_iff_isUnit_det Mᵀ).mp ((isUnit_transpose M).mpr hM)
  unfold dual
  rw [transpose_mul, Matrix.mul_assoc Mᵀ, ← Matrix.mul_assoc Xᵀ,
    Matrix.mul_inv_rev, Matrix.mul_inv_rev, mulVec_mulVec c _ Mᵀ,
    Matrix.mul_assoc _ Mᵀ⁻¹,
    nonsing_inv_mul _ ht, Matrix.mul_one, mulVec_mulVec, ← Matrix.mul_assoc,
    mul_nonsing_inv_cancel_right _ _ h, mulVec_mulVec]

theorem h_eff_GL (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ)
    (M : Matrix (Fin P) (Fin P) ℝ) (hM : IsUnit M) :
    h_eff (X * M) (Mᵀ *ᵥ c) = h_eff X c :=
  congrArg kish (dual_GL X c M hM)

private lemma moment_perm (v : Fin N → ℝ) (σ : Equiv.Perm (Fin N)) (r : ℕ) :
    moment (v ∘ σ) r = moment v r :=
  Equiv.sum_comp σ (fun i => v i ^ r)

private lemma arm_perm (v : Fin N → ℝ) (σ : Equiv.Perm (Fin N)) :
    arm (v ∘ σ) = arm v ∘ σ := by
  funext i
  have h : (∀ j, 1e-9 * |v (σ j)| < v (σ i)) ↔ ∀ j, 1e-9 * |v j| < v (σ i) :=
    (σ.surjective.forall (p := fun j => 1e-9 * |v j| < v (σ i))).symm
  simp only [arm, Function.comp_apply, h]

private lemma kish_perm (v : Fin N → ℝ) (σ : Equiv.Perm (Fin N)) :
    kish (v ∘ σ) = kish v := by
  have nz (w : Fin N → ℝ) : w ∘ σ ≠ 0 ↔ w ≠ 0 :=
    not_congr (σ.surjective.injective_comp_right.eq_iff (b := (0 : Fin N → ℝ)))
  have neg : -(v ∘ σ) = (-v) ∘ σ := rfl
  simp only [kish, armSize, neg, arm_perm, nz, moment_perm]

theorem h_eff_perm (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ)
    (σ : Equiv.Perm (Fin N)) :
    h_eff (X.submatrix σ id) c = h_eff X c := by
  unfold h_eff dual
  rw [transpose_submatrix, submatrix_mul_equiv, submatrix_id_id]
  exact kish_perm (dual X c) σ

private lemma moment_smul (v : Fin N → ℝ) (a : ℝ) (r : ℕ) :
    moment (a • v) r = a ^ r * moment v r := by
  simp only [moment, Pi.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]

private lemma arm_smul (v : Fin N → ℝ) {a : ℝ} (ha : 0 < a) :
    arm (a • v) = a • arm v := by
  funext i
  simp only [arm, Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_pos ha,
    mul_left_comm (1e-9 : ℝ) a, mul_lt_mul_iff_right₀ ha, mul_ite, mul_zero]

private lemma armSize_smul (v : Fin N → ℝ) {a : ℝ} (ha : 0 < a) :
    armSize (a • v) = armSize v := by
  simp only [armSize, arm_smul v ha, moment_smul, pow_one, mul_pow]
  rw [mul_assoc, ← mul_max_of_nonneg _ _ (sq_nonneg a),
    mul_div_mul_left _ _ (pow_ne_zero 2 ha.ne')]

private lemma kish_pos_smul (v : Fin N → ℝ) {a : ℝ} (ha : 0 < a) :
    kish (a • v) = kish v := by
  have nz (w : Fin N → ℝ) : a • w ≠ 0 ↔ w ≠ 0 := by simp [ha.ne']
  simp only [kish, ← smul_neg, arm_smul _ ha, nz, armSize_smul _ ha, moment_smul]
  split
  · rfl
  · rw [mul_pow, ← pow_mul, show 2 * 2 = 4 by rfl, mul_assoc,
      ← mul_max_of_nonneg _ _ (by positivity : 0 ≤ a ^ 4),
      mul_div_mul_left _ _ (pow_ne_zero 4 ha.ne')]

private lemma kish_neg (v : Fin N → ℝ) : kish (-v) = kish v := by
  have even2 : moment (-v) 2 = moment v 2 := by simp [moment]
  have even4 : moment (-v) 4 = moment v 4 := by
    simp only [moment, Pi.neg_apply, (show Even 4 from ⟨2, rfl⟩).neg_pow]
  simp only [kish, neg_neg, even2, even4, and_comm, min_comm]

private lemma kish_smul (v : Fin N → ℝ) {a : ℝ} (ha : a ≠ 0) :
    kish (a • v) = kish v := by
  rcases lt_or_gt_of_ne ha with h | h
  · rw [← kish_neg, ← neg_smul, kish_pos_smul _ (neg_pos.mpr h)]
  · exact kish_pos_smul v h

theorem h_eff_scale (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ)
    (lam : ℝ) (hlam : lam ≠ 0) :
    h_eff X (lam • c) = h_eff X c := by
  unfold h_eff dual
  rw [mulVec_smul, mulVec_smul, kish_smul _ hlam]

/-- The single-contrast calculation on the unit dual, including the kernel's
fixed 10⁻³⁰⁰ denominator floors. Sorted sums are ordinary finite sums over ℝ. -/
def kernelLeverage (v : Fin N → ℝ) : ℝ :=
  let u := (Real.sqrt (moment v 2))⁻¹ • v
  let size := fun w : Fin N → ℝ =>
    (moment (arm w) 1) ^ 2 / max (moment (arm w) 2) (1 / 10 ^ 300)
  if arm u ≠ 0 ∧ arm (-u) ≠ 0 then
    1 / max (min (size u) (size (-u))) 1
  else
    moment u 4 / max ((moment u 2) ^ 2) (1 / 10 ^ 300)

/-- The full-rank, nonzero-contrast hypotheses ensure the normalisation is
defined. Both branches coincide with the homogeneous formula. -/
theorem h_eff_eq_kernel (X : Matrix (Fin N) (Fin P) ℝ) (c : Fin P → ℝ)
    (hX : IsUnit (Xᵀ * X)) (hc : c ≠ 0) :
    h_eff X c = kernelLeverage (dual X c) := by
  have normal : Xᵀ *ᵥ dual X c = c := by
    rw [dual, mulVec_mulVec, mulVec_mulVec, mul_nonsing_inv _ (isUnit_iff_isUnit_det _ |>.mp hX),
      one_mulVec]
  let v := dual X c
  have hv : v ≠ 0 := by
    intro h
    apply hc
    rw [← normal, show dual X c = 0 from h, mulVec_zero]
  have hp : 0 < moment v 2 := by
    have hn : 0 ≤ moment v 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    exact hn.lt_of_ne fun he => hv (dotProduct_self_eq_zero.mp
      (by simpa [moment, dotProduct, sq] using he.symm))
  let u := (Real.sqrt (moment v 2))⁻¹ • v
  have hu : moment u 2 = 1 := by
    unfold u
    rw [moment_smul, inv_pow, Real.sq_sqrt hp.le, inv_mul_cancel₀ hp.ne']
  have hneg : moment (-u) 2 = 1 := by simpa [moment] using hu
  change kish v = kernelLeverage v
  rw [← kish_smul v (inv_ne_zero (Real.sqrt_pos.mpr hp).ne')]
  change kish u = _
  unfold kernelLeverage
  dsimp only
  have hu' : (Real.sqrt (moment v 2))⁻¹ • v = u := rfl
  rw [hu']
  simp only [kish, armSize, hu, hneg, one_pow, one_mul]

/-! ### Balanced intercept and indicator design -/

variable {k : ℕ}

/-- Row order with controls on the left and treated observations on the right. -/
def rows (k : ℕ) : Fin k ⊕ Fin k ≃ Fin (2 * k) :=
  finSumFinEquiv.trans (finCongr (two_mul k).symm)

private lemma sum_rows (f : Fin (2 * k) → ℝ) :
    ∑ i, f i = (∑ j, f (rows k (.inl j))) + ∑ j, f (rows k (.inr j)) := by
  rw [← Equiv.sum_comp (rows k) f, Fintype.sum_sum_type]

def indicator (k : ℕ) (i : Fin (2 * k)) : ℝ :=
  Sum.elim (fun _ => 0) (fun _ => 1) ((rows k).symm i)

def balanced (k : ℕ) : Matrix (Fin (2 * k)) (Fin 2) ℝ :=
  Matrix.of fun i => ![1, indicator k i]

def augmented (z : Fin (2 * k) → ℝ) : Matrix (Fin (2 * k)) (Fin 3) ℝ :=
  Matrix.of fun i => ![1, indicator k i, z i]

/-- The common direction of the two duals before scaling by `1/k`. -/
private def signs (k : ℕ) (i : Fin (2 * k)) : ℝ :=
  2 * indicator k i - 1

private lemma signs_abs (i : Fin (2 * k)) : |signs k i| = 1 := by
  obtain ⟨j, rfl⟩ := (rows k).surjective i
  cases j <;> norm_num [signs, indicator]

private lemma arm_unit (v : Fin N → ℝ) (hv : ∀ i, |v i| = 1) (i : Fin N) :
    arm v i = if 1e-9 < v i then v i else 0 := by
  have : Nonempty (Fin N) := ⟨i⟩
  simp [arm, hv]

private lemma kish_signs (hk : 1 ≤ k) : kish (signs k) = 1 / (k : ℝ) := by
  have kp : (0 : ℝ) < k := by exact_mod_cast hk
  have negAbs (i : Fin (2 * k)) : |(-signs k) i| = 1 := by simp [signs_abs]
  have posArm := arm_unit (signs k) signs_abs
  have negArm := arm_unit (-signs k) negAbs
  have p₁ : moment (arm (signs k)) 1 = k := by
    unfold moment
    rw [sum_rows]
    norm_num [posArm, signs, indicator]
  have p₂ : moment (arm (signs k)) 2 = k := by
    unfold moment
    rw [sum_rows]
    norm_num [posArm, signs, indicator]
  have n₁ : moment (arm (-signs k)) 1 = k := by
    unfold moment
    rw [sum_rows]
    norm_num [negArm, signs, indicator]
  have n₂ : moment (arm (-signs k)) 2 = k := by
    unfold moment
    rw [sum_rows]
    norm_num [negArm, signs, indicator]
  have total : moment (signs k) 2 = 2 * k := by
    unfold moment
    rw [sum_rows]
    norm_num [signs, indicator, two_mul]
  have ntotal : moment (-signs k) 2 = 2 * k := by simp [moment] at total ⊢; exact total
  have nz (w : Fin (2 * k) → ℝ) (h : moment w 1 = k) : w ≠ 0 := by
    intro he
    rw [he] at h
    exact kp.ne (by simpa [moment] using h)
  have floor_le : 2 * (k : ℝ) * (1 / 10 ^ 300) ≤ k := by
    rw [mul_right_comm]
    apply mul_le_of_le_one_left kp.le
    rw [← mul_div_assoc, mul_one, div_le_iff₀ (by positivity), one_mul]
    exact le_trans (by norm_num : (2 : ℝ) ≤ 10 ^ 1)
      (pow_le_pow_right₀ (by norm_num) (by decide : 1 ≤ 300))
  have k1 : (1 : ℝ) ≤ k := by exact_mod_cast hk
  rw [kish, ite_eq_left ⟨nz _ p₁, nz _ n₁⟩, armSize, armSize, p₁, p₂, n₁, n₂, total,
    ntotal, max_eq_left floor_le, min_self, sq, mul_div_cancel_right₀ _ kp.ne',
    max_eq_left k1]

private lemma dual_of_solution (X : Matrix (Fin N) (Fin P) ℝ) (c b : Fin P → ℝ)
    (h : (Xᵀ * X).det ≠ 0) (hb : (Xᵀ * X) *ᵥ b = c) : dual X c = X *ᵥ b := by
  rw [dual, ← hb, mulVec_mulVec b, nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr h),
    one_mulVec]

private lemma balanced_gram (k : ℕ) :
    (balanced k)ᵀ * balanced k = !![2 * (k : ℝ), k; k, k] := by
  ext i j
  rw [Matrix.mul_apply, sum_rows]
  fin_cases i <;> fin_cases j <;> simp [balanced, indicator, two_mul]

theorem h_eff_balanced (k : ℕ) (hk : 1 ≤ k) :
    h_eff (balanced k) ![0, 1] = 1 / (k : ℝ) := by
  have kp : (0 : ℝ) < k := by exact_mod_cast hk
  have hd : ((balanced k)ᵀ * balanced k).det ≠ 0 := by
    rw [balanced_gram, det_fin_two]
    simp
    nlinarith
  let b : Fin 2 → ℝ := ![-1 / k, 2 / k]
  have hb : ((balanced k)ᵀ * balanced k) *ᵥ b = ![0, 1] := by
    rw [balanced_gram]
    funext i
    fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_two, b] <;>
      field_simp <;> ring_nf
  have he : balanced k *ᵥ b = (k : ℝ)⁻¹ • signs k := by
    funext i
    simp [balanced, mulVec, dotProduct, Fin.sum_univ_two, b, signs, div_eq_mul_inv]
    ring_nf
  rw [h_eff, dual_of_solution _ _ _ hd hb, he, kish_smul _ (inv_ne_zero kp.ne'),
    kish_signs hk]

private lemma augmented_gram (z : Fin (2 * k) → ℝ)
    (h₀ : ∑ j, z (rows k (.inl j)) = 0) (h₁ : ∑ j, z (rows k (.inr j)) = 0) :
    (augmented z)ᵀ * augmented z =
      !![2 * (k : ℝ), k, 0; k, k, 0; 0, 0, z ⬝ᵥ z] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [Matrix.mul_apply, dotProduct, sum_rows, augmented, Function.swap, indicator, h₀, h₁, two_mul]

/-- A nonzero centred nuisance column gives an invertible three-column design.
Its coefficient in the normal equations is zero. -/
theorem h_eff_augmented (k : ℕ) (hk : 1 ≤ k) (z : Fin (2 * k) → ℝ) (hz : z ≠ 0)
    (h₀ : ∑ j, z (rows k (.inl j)) = 0) (h₁ : ∑ j, z (rows k (.inr j)) = 0) :
    h_eff (augmented z) ![0, 1, 0] = h_eff (balanced k) ![0, 1] := by
  have kp : (0 : ℝ) < k := by exact_mod_cast hk
  have hd : ((augmented z)ᵀ * augmented z).det ≠ 0 := by
    rw [augmented_gram z h₀ h₁, det_fin_three]
    simp
    convert mul_ne_zero (pow_ne_zero 2 kp.ne') (mt dotProduct_self_eq_zero.mp hz) using 1
    ring_nf
  let b : Fin 3 → ℝ := ![-1 / k, 2 / k, 0]
  have hb : ((augmented z)ᵀ * augmented z) *ᵥ b = ![0, 1, 0] := by
    rw [augmented_gram z h₀ h₁]
    funext i
    fin_cases i <;> simp [mulVec, dotProduct, Fin.sum_univ_three, b] <;>
      field_simp <;> ring_nf
  have he : augmented z *ᵥ b = (k : ℝ)⁻¹ • signs k := by
    funext i
    simp [augmented, mulVec, dotProduct, Fin.sum_univ_three, b, signs, div_eq_mul_inv]
    ring_nf
  rw [h_eff_balanced k hk, h_eff, dual_of_solution _ _ _ hd hb, he,
    kish_smul _ (inv_ne_zero kp.ne'), kish_signs hk]

/-- The kernel removes a zero column and its zero contrast component before
solving. In that case the three-column Gram matrix would be singular. -/
def withNuisance (z : Fin (2 * k) → ℝ) : ℝ :=
  if z = 0 then h_eff (balanced k) ![0, 1] else h_eff (augmented z) ![0, 1, 0]

theorem h_eff_balanced_nuisance (k : ℕ) (hk : 1 ≤ k) (z : Fin (2 * k) → ℝ)
    (h₀ : ∑ j, z (rows k (.inl j)) = 0) (h₁ : ∑ j, z (rows k (.inr j)) = 0) :
    withNuisance z = 1 / (k : ℝ) := by
  unfold withNuisance
  split
  · exact h_eff_balanced k hk
  · next hz => exact (h_eff_augmented k hk z hz h₀ h₁).trans (h_eff_balanced k hk)

#check dual_GL
#check h_eff_GL
#check h_eff_perm
#check h_eff_scale
#check h_eff_eq_kernel
#check h_eff_balanced
#check h_eff_augmented
#check h_eff_balanced_nuisance

#print axioms dual_GL
#print axioms h_eff_GL
#print axioms h_eff_perm
#print axioms h_eff_scale
#print axioms h_eff_eq_kernel
#print axioms h_eff_balanced
#print axioms h_eff_augmented
#print axioms h_eff_balanced_nuisance

end QuickMAFFS.Kish
