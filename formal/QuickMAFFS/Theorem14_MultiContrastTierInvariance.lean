import Mathlib

/-!
# QuickMAFFS 14 — Multi-contrast tier invariance

The normal equations determine the loading even on a rank-deficient design.
Leverage here uses exact real arithmetic and splits arms at zero. The tier
model assumes a fixed key function and a fit that depends only on the key.
-/

namespace QuickMAFFS.ContrastTiers

open Matrix

/-- Transport the loading itself through the change of basis. -/
theorem dual_loading_transform {N P : ℕ}
    (X : Matrix (Fin N) (Fin P) ℝ) (A : (Matrix (Fin P) (Fin P) ℝ)ˣ)
    (u : Fin P → ℝ) (α : ℝ) :
    (X * (A : Matrix (Fin P) (Fin P) ℝ)).mulVec
      (α • (↑A⁻¹ : Matrix (Fin P) (Fin P) ℝ).mulVec u) = α • X.mulVec u := by
  rw [mulVec_smul, mulVec_mulVec, Matrix.mul_assoc, A.mul_inv, Matrix.mul_one]

/-- Any two solutions give the same loading. The transported solution
satisfies the normal equations for the scaled, reparameterised contrast. -/
theorem dual_loading_unique_and_gl_equivariant {N P : ℕ}
    (X : Matrix (Fin N) (Fin P) ℝ) (A : (Matrix (Fin P) (Fin P) ℝ)ˣ)
    (u₁ u₂ : Fin P → ℝ) (c : Fin P → ℝ) (α : ℝ)
    (h₁ : X.transpose.mulVec (X.mulVec u₁) = c)
    (h₂ : X.transpose.mulVec (X.mulVec u₂) = c) :
    X.mulVec u₁ = X.mulVec u₂ ∧
    (X * (A : Matrix (Fin P) (Fin P) ℝ)).transpose.mulVec
      ((X * (A : Matrix (Fin P) (Fin P) ℝ)).mulVec (α • (↑A⁻¹ : Matrix (Fin P) (Fin P) ℝ).mulVec u₁)) =
      α • (A : Matrix (Fin P) (Fin P) ℝ).transpose.mulVec c := by
  constructor
  · have h : Xᵀ *ᵥ (X *ᵥ (u₁ - u₂)) = 0 := by
      rw [mulVec_sub, mulVec_sub, h₁, h₂, sub_self]
    have hz := congrArg (dotProduct (u₁ - u₂)) h
    rwa [dotProduct_mulVec, vecMul_transpose, dotProduct_zero, dotProduct_self_eq_zero,
      mulVec_sub, sub_eq_zero] at hz
  · rw [dual_loading_transform, mulVec_smul, transpose_mul, ← mulVec_mulVec, h₁]

noncomputable def posSum {N : ℕ} (d : Fin N → ℝ) : ℝ := ∑ i, max (d i) 0
noncomputable def posSq  {N : ℕ} (d : Fin N → ℝ) : ℝ := ∑ i, max (d i) 0 ^ 2

/-- Reciprocal effective size of the smaller arm, with a fourth-moment
fallback when either arm is empty. -/
noncomputable def kishArmLeverage {N : ℕ} (d : Fin N → ℝ) : ℝ :=
  if 0 < posSq d ∧ 0 < posSq (-d) then
    1 / max 1 (min (posSum d ^ 2 / posSq d) (posSum (-d) ^ 2 / posSq (-d)))
  else
    (∑ i, d i ^ 4) / (∑ i, d i ^ 2) ^ 2

private lemma kish_pos_smul {N : ℕ} (d : Fin N → ℝ) {a : ℝ} (ha : 0 < a) :
    kishArmLeverage (a • d) = kishArmLeverage d := by
  have arm (x : ℝ) : max (a * x) 0 = a * max x 0 := by
    rw [mul_max_of_nonneg _ _ ha.le, mul_zero]
  have hs (v : Fin N → ℝ) : posSum (a • v) = a * posSum v := by
    simp only [posSum, Pi.smul_apply, smul_eq_mul, arm, Finset.mul_sum]
  have hq (v : Fin N → ℝ) : posSq (a • v) = a ^ 2 * posSq v := by
    simp only [posSq, Pi.smul_apply, smul_eq_mul, arm, mul_pow, Finset.mul_sum]
  have hm (r : ℕ) : (∑ i, (a • d) i ^ r) = a ^ r * ∑ i, d i ^ r := by
    simp only [Pi.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]
  have ha₂ := pow_pos ha 2
  simp only [kishArmLeverage, ← smul_neg, hs, hq, hm, mul_pos_iff_of_pos_left ha₂,
    mul_pow, mul_div_mul_left _ _ ha₂.ne']
  rw [← pow_mul, show 2 * 2 = 4 by rfl, mul_div_mul_left _ _ (pow_ne_zero 4 ha.ne')]

private lemma kish_neg {N : ℕ} (d : Fin N → ℝ) :
    kishArmLeverage (-d) = kishArmLeverage d := by
  simp only [kishArmLeverage, neg_neg, and_comm, min_comm, Pi.neg_apply, neg_sq,
    (show Even 4 from ⟨2, rfl⟩).neg_pow]

/-- Nonzero rescaling (including sign reversal) and sample permutations
preserve the leverage in both branches. -/
theorem kishArmLeverage_scale_and_perm_invariant {N : ℕ} (d : Fin N → ℝ)
    {α : ℝ} (hα : α ≠ 0) (σ : Equiv.Perm (Fin N)) :
    kishArmLeverage (α • d) = kishArmLeverage d ∧
    kishArmLeverage (d ∘ σ) = kishArmLeverage d := by
  constructor
  · rcases lt_or_gt_of_ne hα with h | h
    · rw [← kish_neg, ← neg_smul, kish_pos_smul _ (neg_pos.mpr h)]
    · exact kish_pos_smul d h
  · have hs (v : Fin N → ℝ) : posSum (v ∘ σ) = posSum v :=
      Equiv.sum_comp σ (fun i => max (v i) 0)
    have hq (v : Fin N → ℝ) : posSq (v ∘ σ) = posSq v :=
      Equiv.sum_comp σ (fun i => max (v i) 0 ^ 2)
    have hm (r : ℕ) : (∑ i, (d ∘ σ) i ^ r) = ∑ i, d i ^ r :=
      Equiv.sum_comp σ (fun i => d i ^ r)
    simp only [kishArmLeverage, show -(d ∘ σ) = (-d) ∘ σ from rfl, hs, hq, hm]

/-- Equal weights within each arm give leverage `1/k` for `k` samples per
arm. Zero entries are allowed and the two arm magnitudes may differ. -/
theorem kishArmLeverage_balanced {N k : ℕ} (d : Fin N → ℝ) (hk : 1 ≤ k)
    (hp : (Finset.univ.filter fun i => 0 < d i).card = k)
    (hn : (Finset.univ.filter fun i => d i < 0).card = k)
    {a b : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hpos : ∀ i, 0 < d i → d i = a) (hneg : ∀ i, d i < 0 → d i = -b) :
    kishArmLeverage d = 1 / (k : ℝ) := by
  have hk₁ : (1 : ℝ) ≤ k := by exact_mod_cast hk
  have hk₀ : (0 : ℝ) < k := lt_of_lt_of_le zero_lt_one hk₁
  have arm (v : Fin N → ℝ) (w : ℝ) (hw : 0 < w)
      (hc : (Finset.univ.filter fun i => 0 < v i).card = k)
      (hv : ∀ i, 0 < v i → v i = w) :
      0 < posSq v ∧ posSum v ^ 2 / posSq v = k := by
    have he (i : Fin N) : max (v i) 0 = if 0 < v i then w else 0 := by
      split
      · next h => rw [max_eq_left h.le, hv i h]
      · next h => exact max_eq_right (le_of_not_gt h)
    have hs : posSum v = k * w := by
      simp [posSum, he, ← Finset.sum_filter, hc]
    have hq : posSq v = k * w ^ 2 := by
      simp [posSq, he, ite_pow, ← Finset.sum_filter, hc]
    rw [hs, hq, mul_pow, sq (k : ℝ), mul_assoc]
    have h : 0 < (k : ℝ) * w ^ 2 := by positivity
    exact ⟨h, mul_div_cancel_right₀ _ h.ne'⟩
  obtain ⟨p, psize⟩ := arm d a ha hp hpos
  obtain ⟨n, nsize⟩ := arm (-d) b hb (by simpa using hn) (by
    intro i hi
    simp only [Pi.neg_apply, neg_pos] at hi ⊢
    rw [hneg i hi, neg_neg])
  rw [kishArmLeverage, ite_eq_left ⟨p, n⟩, psize, nsize, min_self, max_eq_right hk₁]

/-- Each contrast uses just its own tier's fit. -/
def evalTieredMulti {C T F R : Type*} (τ : C → T) (fitTier : T → F)
    (evalContrast : F → C → R) (cs : List C) : List R :=
  cs.map fun c => evalContrast (fitTier (τ c)) c

/-- Arbitrary neighbours leave the selected result unchanged. Permuting the
input permutes the results and preserves the set of required fits. -/
theorem evalTieredMulti_invariance {C T F R : Type*} [DecidableEq C] [DecidableEq T]
    (τ : C → T) (fitTier : T → F) (evalContrast : F → C → R)
    (pre post : List C) (c : C) (cs₁ cs₂ : List C) (hperm : cs₁.Perm cs₂) :
    (evalTieredMulti τ fitTier evalContrast (pre ++ c :: post))[pre.length]? =
      some (evalContrast (fitTier (τ c)) c) ∧
    (evalTieredMulti τ fitTier evalContrast [c]) = [evalContrast (fitTier (τ c)) c] ∧
    (evalTieredMulti τ fitTier evalContrast cs₁).Perm
      (evalTieredMulti τ fitTier evalContrast cs₂) ∧
    (cs₁.toFinset.image τ) = (cs₂.toFinset.image τ) := by
  refine ⟨?_, rfl, hperm.map _, ?_⟩
  · rw [evalTieredMulti, List.getElem?_map, List.getElem?_append_right le_rfl]
    simp
  · rw [List.toFinset_eq_of_perm _ _ hperm]

/-- A table built by mapping the fit over the distinct keys has no duplicate
keys. Looking up those fits recovers every result in the original order. -/
theorem evalTieredMulti_shared_fits {C T F R : Type*} [DecidableEq C] [DecidableEq T]
    (τ : C → T) (fitTier : T → F) (evalContrast : F → C → R) (cs : List C) :
    let keys := (cs.toFinset.image τ).toList
    let fits := keys.map fun t => (t, fitTier t)
    (fits.map Prod.fst).Nodup ∧
    (cs.map fun c => (fits.lookup (τ c)).map fun f => evalContrast f c) =
      (evalTieredMulti τ fitTier evalContrast cs).map some := by
  have lookup (t : T) (ts : List T) (ht : t ∈ ts) :
      (ts.map fun u => (u, fitTier u)).lookup t = some (fitTier t) := by
    induction ts with
    | nil => simp at ht
    | cons u ts ih =>
      by_cases h : t = u
      · simp [h]
      · have hne : (t == u) = false := by simpa using h
        simp [List.lookup_cons, hne, ih ((List.mem_cons.mp ht).resolve_left h)]
  dsimp only
  constructor
  · simp [List.map_map, Function.comp_def, Finset.nodup_toList]
  · rw [evalTieredMulti, List.map_map]
    apply List.map_congr_left
    intro c hc
    have ht : τ c ∈ (cs.toFinset.image τ).toList :=
      Finset.mem_toList.mpr (Finset.mem_image_of_mem τ (List.mem_toFinset.mpr hc))
    rw [lookup _ _ ht]
    rfl

#print axioms dual_loading_transform
#print axioms dual_loading_unique_and_gl_equivariant
#print axioms kish_pos_smul
#print axioms kish_neg
#print axioms kishArmLeverage_scale_and_perm_invariant
#print axioms kishArmLeverage_balanced
#print axioms evalTieredMulti_invariance
#print axioms evalTieredMulti_shared_fits

end QuickMAFFS.ContrastTiers
