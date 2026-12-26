import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Ring

/-!
# Fine–Gray risk sets and within-hospital centring

Exact real arithmetic for `quickmaffs_finegray_eval_single_f64` and
`quickmaffs_survival_mundlak_winsorize_f64` in `native/quickmaffs_survival.cpp`.
Rows are in time order. The first row at a tied event time belongs to the
ordinary risk set. Only earlier competing events can re-enter via IPCW.
The Hessian convention is observed information (negative log-likelihood).
The identities exclude predictor clamping, denominator floors and floating-point
tests for negligible within-hospital variation.

For a statistical likelihood, take w = exp(η) and positive S0 at contributing
events. Lean's total log and division also give algebraic identities outside
that domain. As in a valid native event table, all primary events must be
active (at or after the first boundary) to identify the event numerator with
the kernel's active-row sum. The scan identity itself needs no such alignment.
-/

namespace QuickMAFFS.FineGray
noncomputable section

open Finset
open scoped Matrix

variable {N M S_G p H : ℕ}

abbrev Rows (N : ℕ) := Fin N → ℝ
abbrev Moment (N M : ℕ) := Fin M → Rows N → ℝ

/-! ## The two event sweeps -/

/-- Each step adds only the rows crossed since the last event boundary.
Equal boundaries add the empty sum. -/
def sweep {A : Type} [AddCommMonoid A] (rows : ℕ → Finset (Fin N)) (z : Fin N → A) : ℕ → A
  | 0 => 0
  | k + 1 => sweep rows z k + ∑ i ∈ rows (k + 1) \ rows k, z i

theorem sweep_eq {A : Type} [AddCommMonoid A] (rows : ℕ → Finset (Fin N))
    (z : Fin N → A) (n : ℕ)
    (h0 : rows 0 = ∅) (hstep : ∀ k < n, rows k ⊆ rows (k + 1)) :
    sweep rows z n = ∑ i ∈ rows n, z i := by
  induction n with
  | zero => simp [sweep, h0]
  | succ n ih =>
    rw [sweep, ih (fun k hk => hstep k (by omega)), add_comm, sum_sdiff (hstep n (by omega))]

variable (st : Fin N → Fin 3) (cs : Fin N → Fin S_G) (f : Fin M → ℕ)
    (w invG : Rows N) (G : Fin S_G → Fin M → ℝ)

/-- Cursor starts at N and visits f[M-1], …, f[0]. -/
def suffixRows (N : ℕ) (f : Fin M → ℕ) (k : ℕ) : Finset (Fin N) :=
  univ.filter fun i => (if h : M - k < M then f ⟨M - k, h⟩ else N) ≤ i.val

/-- Cursor starts at zero and visits f[0], …, f[M-1]. -/
def prefixRows (N : ℕ) (f : Fin M → ℕ) (k : ℕ) : Finset (Fin N) :=
  univ.filter fun i => i.val < (if h : 0 < k ∧ k ≤ M then f ⟨k - 1, by omega⟩ else 0)

theorem suffix_scan (hf : Monotone f) (hN : ∀ m, f m ≤ N) (z : Rows N) (m : Fin M) :
    sweep (suffixRows N f) z (M - m.val) = ∑ i with f m ≤ i.val, z i := by
  rw [sweep_eq]
  · simp [suffixRows, Nat.sub_sub_self m.isLt.le, m.isLt]
  · ext i
    simp [suffixRows, i.isLt]
  · intro k hk
    apply monotone_filter_right
    intro i _ hi
    rw [dite_eq_left (show M - (k + 1) < M by omega)]
    apply le_trans _ hi
    split
    · exact hf (Fin.mk_le_mk.mpr (by omega))
    · exact hN _

theorem prefix_scan {A : Type} [AddCommMonoid A] (hf : Monotone f) (z : Fin N → A) (m : Fin M) :
    sweep (prefixRows N f) z (m.val + 1) = ∑ i with i.val < f m, z i := by
  rw [sweep_eq]
  · simp [prefixRows, show m.val + 1 ≤ M from m.isLt]
  · simp [prefixRows]
  · intro k hk
    apply monotone_filter_right
    intro i _ hi
    rw [dite_eq_left (show 0 < k + 1 ∧ k + 1 ≤ M by omega)]
    apply lt_of_lt_of_le hi
    split
    · exact hf (Fin.mk_le_mk.mpr (by omega))
    · exact Nat.zero_le _

/-- Direct row weight at event m. Status 2 denotes a competing event. -/
def risk (m : Fin M) (i : Fin N) : ℝ :=
  if f m ≤ i.val then w i
  else if st i = 2 then G (cs i) m * (w i * invG i) else 0

def direct (r : Fin M → Rows N) : Moment N M :=
  fun m z => ∑ i, r m i * z i

/-- The same pair of recurrences applies to 1, X[a] and X[a] X[b].
The prefix state has one component for each censoring stratum. -/
def scanned : Moment N M :=
  fun m z =>
    let competing := sweep (prefixRows N f)
      (fun i s => if cs i = s then (if st i = 2 then w i * invG i * z i else 0) else 0)
      (m.val + 1)
    sweep (suffixRows N f) (fun i => w i * z i) (M - m.val) +
      ∑ s, G s m * competing s

theorem scan_eq_direct (hf : Monotone f) (hN : ∀ m, f m ≤ N) :
    scanned st cs f w invG G = direct (risk st cs f w invG G) := by
  funext m z
  dsimp only [scanned, direct]
  rw [suffix_scan f hf hN, prefix_scan f hf]
  simp only [Finset.sum_apply, mul_sum]
  rw [sum_comm (s := (univ : Finset (Fin S_G))), sum_filter, sum_filter, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  simp only [mul_ite, mul_zero, sum_ite_eq, mem_univ, ite_true, risk]
  by_cases hi : f m ≤ i.val
  · simp [hi, Nat.not_lt.mpr hi]
  · simp [hi, Nat.lt_of_not_ge hi, ite_mul, mul_assoc]

/-! ## Breslow partial likelihood, score and observed information -/

variable (d : Fin M → ℝ) (X : Fin N → Fin p → ℝ) (η : Rows N)

def S0 (R : Moment N M) (m : Fin M) := R m (fun _ => 1)
def S1 (R : Moment N M) (m : Fin M) (a : Fin p) := R m (fun i => X i a)
def S2 (R : Moment N M) (m : Fin M) (a b : Fin p) := R m (fun i => X i a * X i b)

def normalised (R : Moment N M) (m : Fin M) (z : Rows N) := R m z / S0 R m

def covariance (R : Moment N M) (m : Fin M) : Matrix (Fin p) (Fin p) ℝ :=
  Matrix.of fun a b =>
    normalised R m (fun i => X i a * X i b) -
    normalised R m (fun i => X i a) * normalised R m (fun i => X i b)

structure Evaluation (p : ℕ) where
  logLik : ℝ
  score : Fin p → ℝ
  hessian : Matrix (Fin p) (Fin p) ℝ

def evaluate (R : Moment N M) : Evaluation p where
  logLik := (∑ i with st i = 1, η i) - ∑ m, d m * Real.log (S0 R m)
  score := fun a => (∑ i with st i = 1, X i a) -
    ∑ m, d m * normalised R m (fun i => X i a)
  hessian := ∑ m, d m • covariance X R m

/-- Equality of every moment table and all three evaluator outputs. -/
theorem finegray_prefix_suffix_equiv (hf : Monotone f) (hN : ∀ m, f m ≤ N) :
    let A := scanned st cs f w invG G
    let B := direct (risk st cs f w invG G)
    S0 A = S0 B ∧ S1 X A = S1 X B ∧ S2 X A = S2 X B ∧
      evaluate st d X η A = evaluate st d X η B := by
  simp only [scan_eq_direct st cs f w invG G hf hN, and_self]

/-- Ordinary Cox risk sums use the entire suffix including ties. -/
def cox (f : Fin M → ℕ) (w : Rows N) : Moment N M :=
  fun m z => ∑ i with f m ≤ i.val, w i * z i

/-- With no competitors, neither censoring table occurs in the Cox result. -/
theorem finegray_cox_ph_reduction (hf : Monotone f) (hN : ∀ m, f m ≤ N)
    (hnone : ∀ i, st i ≠ 2) :
    evaluate st d X η (scanned st cs f w invG G) = evaluate st d X η (cox f w) := by
  rw [scan_eq_direct st cs f w invG G hf hN]
  congr 1
  funext m z
  simp [direct, risk, hnone, cox, sum_filter, ite_mul]

/-! ## Common shifts of the linear predictor -/

/-- A common factor cancels in every normalised moment. The log denominator
needs a nonzero total only at event times with nonzero multiplicity.
Count balance alone would allow one primary event with f = N and no
competitors. Its empty risk set has log 0 = 0 in Lean under every shift,
so the numerator shift would have nothing to cancel it. -/
theorem evaluate_shift (R : Moment N M) (c : ℝ)
    (hcount : (∑ i with st i = 1, (1 : ℝ)) = ∑ m, d m)
    (h0 : ∀ m, d m ≠ 0 → S0 R m ≠ 0) :
    evaluate st d X (fun i => η i - c) (fun m z => Real.exp (-c) * R m z) =
      evaluate st d X η R := by
  have hnorm : normalised (fun m z => Real.exp (-c) * R m z) = normalised R := by
    funext m z
    exact mul_div_mul_left _ _ (Real.exp_ne_zero (-c))
  have hlog (m : Fin M) :
      d m * Real.log (Real.exp (-c) * S0 R m) =
        d m * Real.log (S0 R m) - d m * c := by
    by_cases hd : d m = 0
    · simp [hd]
    rw [Real.log_mul (Real.exp_ne_zero _) (h0 m hd), Real.log_exp]
    ring
  have hev : (∑ i with st i = 1, c) = (∑ m, d m) * c := by
    rw [← hcount, sum_mul]
    simp
  unfold evaluate covariance
  simp only [hnorm]
  congr 1
  change (∑ i with st i = 1, (η i - c)) - ∑ m, d m *
    Real.log (Real.exp (-c) * S0 R m) = _
  simp_rw [hlog, sum_sub_distrib, hev, ← sum_mul]
  ring

/-- The midpoint used in the kernel is one possible c. The statement holds
for any common shift of the unclamped predictors, with weights exp(η). -/
theorem finegray_midpoint_shift_invariance (hf : Monotone f) (hN : ∀ m, f m ≤ N)
    (c : ℝ) (hcount : (∑ i with st i = 1, (1 : ℝ)) = ∑ m, d m)
    (h0 : ∀ m, d m ≠ 0 → S0 (scanned st cs f (fun i => Real.exp (η i)) invG G) m ≠ 0) :
    evaluate st d X (fun i => η i - c)
      (scanned st cs f (fun i => Real.exp (η i - c)) invG G) =
    evaluate st d X η (scanned st cs f (fun i => Real.exp (η i)) invG G) := by
  have hscale : scanned st cs f (fun i => Real.exp (η i - c)) invG G =
      fun m z => Real.exp (-c) * scanned st cs f (fun i => Real.exp (η i)) invG G m z := by
    simp_rw [scan_eq_direct st cs f _ invG G hf hN]
    funext m z
    unfold direct
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    unfold risk
    simp only [sub_eq_add_neg, Real.exp_add]
    split_ifs <;> ring
  rw [hscale]
  exact evaluate_shift st d X η _ c hcount h0

/-! ## Positive semidefiniteness -/

/-- Write the covariance as a sum of centred outer products. -/
theorem covariance_posSemidef (r : Fin M → Rows N) (m : Fin M)
    (hr : ∀ i, 0 ≤ r m i) (h0 : 0 < S0 (direct r) m) :
    (covariance X (direct r) m).PosSemidef := by
  let q := fun i => r m i / S0 (direct r) m
  let μ := fun a => normalised (direct r) m (fun i => X i a)
  let Y := fun i a => X i a - μ a
  have hmean (z : Rows N) : (∑ i, q i * z i) = normalised (direct r) m z := by
    simp only [q, div_mul_eq_mul_div, ← sum_div, normalised, direct]
  have hq : ∑ i, q i = 1 := by
    have h := hmean (fun _ => 1)
    simp only [mul_one] at h
    exact h.trans (div_self h0.ne')
  have hcov : covariance X (direct r) m =
      ∑ i, q i • Matrix.vecMulVec (Y i) (star (Y i)) := by
    ext a b
    simp only [Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul, Matrix.vecMulVec_apply,
      star_trivial, covariance, Matrix.of_apply]
    change _ - μ a * μ b = ∑ i, q i * ((X i a - μ a) * (X i b - μ b))
    have expand (i : Fin N) :
        q i * ((X i a - μ a) * (X i b - μ b)) =
          q i * (X i a * X i b) - q i * X i a * μ b -
          q i * X i b * μ a + q i * (μ a * μ b) := by ring
    simp_rw [expand, sum_add_distrib, sum_sub_distrib, ← sum_mul, hq, hmean]
    unfold μ
    ring
  rw [hcov]
  exact Matrix.posSemidef_sum _ fun i _ =>
    (Matrix.posSemidef_vecMulVec_self_star (Y i)).smul (div_nonneg (hr i) h0.le)

theorem finegray_hessian_posSemidef (hf : Monotone f) (hN : ∀ m, f m ≤ N)
    (hw : ∀ i, 0 ≤ w i) (hi : ∀ i, 0 ≤ invG i) (hG : ∀ s m, 0 ≤ G s m)
    (hd : ∀ m, 0 ≤ d m) (h0 : ∀ m, 0 < S0 (scanned st cs f w invG G) m) :
    let A := (evaluate st d X η (scanned st cs f w invG G)).hessian
    A.PosSemidef ∧ ∀ v : Fin p → ℝ, 0 ≤ v ⬝ᵥ (A *ᵥ v) := by
  rw [scan_eq_direct st cs f w invG G hf hN] at h0 ⊢
  intro A
  have hr (m : Fin M) (i : Fin N) : 0 ≤ risk st cs f w invG G m i := by
    unfold risk
    split_ifs
    · exact hw i
    · exact mul_nonneg (hG _ _) (mul_nonneg (hw i) (hi i))
    · exact le_rfl
  have hA : A.PosSemidef := by
    dsimp only [A, evaluate]
    apply Matrix.posSemidef_sum
    exact fun m _ => (covariance_posSemidef X _ m (hr m) (h0 m)).smul (hd m)
  exact ⟨hA, fun v => by simpa using hA.dotProduct_mulVec_nonneg v⟩

/-! ## Mundlak centring, Winsorisation and sample standardisation -/

variable (h : Fin N → Fin H) (E : Rows N) (δ : Fin H → ℝ)

def members (k : Fin H) := univ.filter fun i => h i = k

def hospitalMean (k : Fin H) : ℝ :=
  (∑ i ∈ members h k, E i) / (members h k).card

def within : Rows N := fun i => E i - hospitalMean h E (h i)

/-- Pool the residuals of patients in hospitals with at least two patients.
Mapping the multiset preserves repeated values, including ties at the median. -/
def multiResiduals (e : Rows N) : List ℝ :=
  let multi := univ.filter fun i => 2 ≤ (members h (h i)).card
  (multi.val.map e).sort

/-- Average the two middle order statistics (the same index for odd n). -/
def sortedMedian (xs : List ℝ) : ℝ :=
  (xs.getD ((xs.length - 1) / 2) 0 + xs.getD (xs.length / 2) 0) / 2

/-- Finite Huber cap. The scale rule receives the sorted pool, so it can use
MAD, the interquartile range or nonzero deviations. For uncapped data use
`id` as the clipping function below. -/
def winsorise (scale : List ℝ → ℝ) (c : ℝ) (e : Rows N) : Rows N :=
  let xs := multiResiduals h e
  let med := sortedMedian xs
  let s := scale xs
  let cap := c * s
  fun i => if 2 ≤ (members h (h i)).card then
    if 0 < s then med + max (-cap) (min cap (e i - med)) else e i
    else 0

variable (clip : Rows N → Rows N)

/-- Subtract each hospital's clipped mean. This also zeros singleton rows. -/
def recentered : Rows N := within h (clip (within h E))

/-- Sample SD over all N rows after recentering, including singleton zeros. -/
def fscale : ℝ :=
  let x := recentered h E clip
  let avg := (∑ i, x i) / N
  Real.sqrt ((∑ i, (x i - avg) ^ 2) / ((N : ℝ) - 1))

def Xw : Rows N :=
  fun i => if 0 < fscale h E clip then recentered h E clip i / fscale h E clip else 0

theorem within_shift (hne : ∀ k, (members h k).Nonempty) :
    within h (fun i => E i + δ (h i)) = within h E := by
  have hmean (k : Fin H) :
      hospitalMean h (fun i => E i + δ (h i)) k = hospitalMean h E k + δ k := by
    have hn : ((members h k).card : ℝ) ≠ 0 := by
      exact_mod_cast (card_pos.mpr (hne k)).ne'
    have hsum : (∑ i ∈ members h k, δ (h i)) = ∑ _i ∈ members h k, δ k :=
      sum_congr rfl fun i hi => congrArg δ (mem_filter.mp hi).2
    unfold hospitalMean
    rw [sum_add_distrib, hsum, sum_const, nsmul_eq_mul, add_div, mul_div_cancel_left₀ _ hn]
  funext i
  simp only [within, hmean, add_sub_add_right_eq_sub]

theorem within_sum_zero (hne : ∀ k, (members h k).Nonempty) (k : Fin H) :
    ∑ i ∈ members h k, within h E i = 0 := by
  have hn : ((members h k).card : ℝ) ≠ 0 := by
    exact_mod_cast (card_pos.mpr (hne k)).ne'
  have hsum : (∑ i ∈ members h k, hospitalMean h E (h i)) =
      ∑ _i ∈ members h k, hospitalMean h E k :=
    sum_congr rfl fun i hi => congrArg (hospitalMean h E) (mem_filter.mp hi).2
  unfold within
  rw [sum_sub_distrib, hsum, sum_const, nsmul_eq_mul, hospitalMean, mul_div_cancel₀ _ hn, sub_self]

/-- Any deterministic map of the residual vector suffices, in particular
`winsorise h scale c`. The final identity applies to both between-hospital
means and hospital frailties. -/
theorem mundlak_within_hospital_shift_invariance
    (hne : ∀ k, (members h k).Nonempty) (hs : 0 < fscale h E clip) :
    let E' := fun i => E i + δ (h i)
    within h E' = within h E ∧ Xw h E' clip = Xw h E clip ∧
    (∀ k, ∑ i ∈ members h k, Xw h E clip i = 0) ∧
    (∀ g : Fin H → ℝ, ∑ i, Xw h E clip i * g (h i) = 0) := by
  intro E'
  have he : within h E' = within h E := within_shift h E δ hne
  have hx : recentered h E' clip = recentered h E clip := by
    unfold recentered
    rw [he]
  have hz (k : Fin H) : ∑ i ∈ members h k, Xw h E clip i = 0 := by
    simp only [Xw, ite_eq_left hs, ← sum_div, recentered, within_sum_zero h _ hne, zero_div]
  refine ⟨he, ?_, hz, ?_⟩
  · unfold Xw fscale
    rw [hx]
  · intro g
    rw [← sum_fiberwise univ h]
    refine sum_eq_zero fun k _ => ?_
    calc
      _ = ∑ i ∈ members h k, Xw h E clip i * g k := by
        exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
      _ = 0 := by rw [← sum_mul, hz, zero_mul]

#print axioms sweep_eq
#print axioms suffix_scan
#print axioms prefix_scan
#print axioms scan_eq_direct
#print axioms finegray_prefix_suffix_equiv
#print axioms finegray_cox_ph_reduction
#print axioms evaluate_shift
#print axioms finegray_midpoint_shift_invariance
#print axioms covariance_posSemidef
#print axioms finegray_hessian_posSemidef
#print axioms within_shift
#print axioms within_sum_zero
#print axioms mundlak_within_hospital_shift_invariance

end
end QuickMAFFS.FineGray
