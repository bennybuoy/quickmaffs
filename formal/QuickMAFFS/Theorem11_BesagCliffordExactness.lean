import Mathlib

/-!
# Theorem 11. Besag–Clifford sequential Monte Carlo calibration

The last draw index L with α L < h reduces rejection to an ordinary rank
test on L + 1 positions. Integrating the Bernoulli weights uses a polynomial
antiderivative. The finite-orbit proof instead swaps the observed position
with each of these positions, retaining ties and repeated draws.

With Lean's order false ≤ true the p-value increases with the hits.
It is the rejection indicator that decreases (see the one-draw example).
-/

namespace QuickMAFFS.BesagClifford

open Finset

def totalHits {M : ℕ} (hits : Fin M → Bool) : ℕ :=
  (univ.filter fun j => hits j = true).card

def prefixHits {M : ℕ} (L : ℕ) (hits : Fin M → Bool) : ℕ :=
  (univ.filter fun j : Fin M => (j : ℕ) < L ∧ hits j = true).card

/-- First positive draw number at which the cumulative count reaches h. -/
def stopStep (h : ℕ) {M : ℕ} (hits : Fin M → Bool) : Option ℕ :=
  let s := (Icc 1 M).filter fun n => h ≤ prefixHits n hits
  if hs : s.Nonempty then some (s.min' hs) else none

/-- Use h/n on reaching the threshold at draw n, and the plus-one
correction over the full sample if the threshold is never reached. -/
noncomputable def besagCliffordP (h M : ℕ) (hits : Fin M → Bool) : ℝ :=
  match stopStep h hits with
  | some n => (h : ℝ) / (n : ℝ)
  | none   => ((totalHits hits + 1 : ℕ) : ℝ) / ((M + 1 : ℕ) : ℝ)

variable {M h : ℕ}

private lemma prefix_full (x : Fin M → Bool) : prefixHits M x = totalHits x := by
  simp [prefixHits, totalHits]

private lemma prefix_le (L : ℕ) (x : Fin M → Bool) : prefixHits L x ≤ L := by
  conv_rhs => rw [← card_range L]
  apply card_le_card_of_injOn Fin.val
  · intro j hj
    exact mem_range.mpr (mem_filter.mp hj).2.1
  · exact Fin.val_injective.injOn

private lemma prefix_mono (x : Fin M → Bool) : Monotone fun n => prefixHits n x := by
  intro n m hnm
  exact card_le_card (monotone_filter_right _ fun _ _ hj => ⟨hj.1.trans_le hnm, hj.2⟩)

private lemma stop_spec (x : Fin M → Bool) (hh : 1 ≤ h) (hM : 1 ≤ M) :
    match stopStep h x with
    | some n => 1 ≤ n ∧ n ≤ M ∧ h ≤ prefixHits n x ∧ ∀ l < n, prefixHits l x < h
    | none => totalHits x < h := by
  unfold stopStep
  dsimp only
  split_ifs with hs
  · obtain ⟨hn, hx⟩ := mem_filter.mp (min'_mem _ hs)
    refine ⟨(mem_Icc.mp hn).1, (mem_Icc.mp hn).2, hx, ?_⟩
    intro l hl
    by_contra! hn'
    exact (not_le.mpr hl) (min'_le _ l (mem_filter.mpr
      ⟨mem_Icc.mpr ⟨hh.trans (hn'.trans (prefix_le l x)), hl.le.trans (mem_Icc.mp hn).2⟩, hn'⟩))
  · exact lt_of_not_ge fun hx => hs ⟨M, mem_filter.mpr
      ⟨mem_Icc.mpr ⟨hM, le_rfl⟩, by rwa [prefix_full]⟩⟩

private lemma p_mem (x : Fin M → Bool) (hh : 1 ≤ h) (hM : 1 ≤ M) :
    besagCliffordP h M x ∈ Set.Icc (0 : ℝ) 1 := by
  have hs := stop_spec x hh hM
  unfold besagCliffordP
  cases e : stopStep h x with
  | some n =>
    rw [e] at hs
    have hn : h ≤ n := hs.2.2.1.trans (prefix_le n x)
    exact ⟨by positivity, div_le_one_of_le₀ (by exact_mod_cast hn) (by positivity)⟩
  | none =>
    have ht := prefix_le M x
    rw [prefix_full] at ht
    exact ⟨by positivity, div_le_one_of_le₀ (by exact_mod_cast Nat.succ_le_succ ht) (by positivity)⟩

/-- A common prefix length and integer cutoff for *all* paths at a fixed level.
If no draw can stop with a small enough p-value, the prefix is the full path. -/
theorem besagClifford_prefix (hh : 1 ≤ h) (hM : 1 ≤ M)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    ∃ L ≤ M, ∃ k : ℕ, (k : ℝ) ≤ α * (L + 1 : ℕ) ∧
      ∀ x : Fin M → Bool, besagCliffordP h M x ≤ α ↔ prefixHits L x < k := by
  -- L is the last index at which stopping would give p > α.
  -- Including index zero handles the case where every stop rejects.
  let s := (range (M + 1)).filter fun n : ℕ => α * n < (h : ℝ)
  have hs : s.Nonempty := ⟨0, by simp [s, show 0 < h by omega]⟩
  let L := s.max' hs
  obtain ⟨hL, hbad⟩ := mem_filter.mp (show L ∈ s from max'_mem _ hs)
  have hLM : L ≤ M := Nat.le_of_lt_succ (mem_range.mp hL)
  have hgood (n : ℕ) (hn : L < n) (hm : n ≤ M) : (h : ℝ) ≤ α * n := by
    exact le_of_not_gt fun he => hn.not_ge (le_max' s n
      (mem_filter.mpr ⟨mem_range.mpr (Nat.lt_succ_of_le hm), he⟩))
  let t : ℝ := α * (L + 1 : ℕ)
  have ht : 0 ≤ t := by unfold t; positivity
  have hcap : t < (h : ℝ) + 1 := by
    unfold t
    rw [Nat.cast_add, Nat.cast_one, mul_add, mul_one]
    exact add_lt_add_of_lt_of_le hbad hα1
  refine ⟨L, hLM, ⌊t⌋₊, Nat.floor_le ht, fun x => ?_⟩
  rw [← Nat.succ_le_iff, Nat.le_floor_iff ht]
  have hx := stop_spec x hh hM
  unfold besagCliffordP
  cases e : stopStep h x with
  | none =>
    rw [e] at hx
    change totalHits x < h at hx
    rw [div_le_iff₀ (by positivity)]
    rcases hLM.eq_or_lt with heq | hlt
    · unfold t; rw [heq, prefix_full]
    · have hg := hgood (L+1) (by omega) hlt
      have hp : prefixHits L x ≤ prefixHits M x := prefix_mono x hLM
      rw [prefix_full] at hp
      exact iff_of_true
        ((show ((totalHits x + 1 : ℕ) : ℝ) ≤ h by exact_mod_cast hx).trans
          (hg.trans (mul_le_mul_of_nonneg_left (by exact_mod_cast Nat.succ_le_succ hLM) hα0)))
        ((show ((prefixHits L x + 1 : ℕ) : ℝ) ≤ h by exact_mod_cast hp.trans_lt hx).trans hg)
  | some n =>
    rw [e] at hx
    obtain ⟨hn, hnm, hhit, hfirst⟩ := hx
    rw [div_le_iff₀ (by positivity)]
    rcases le_or_gt n L with hnl | hnl
    · have hlt := (mul_le_mul_of_nonneg_left (show (n : ℝ) ≤ L by exact_mod_cast hnl) hα0).trans_lt hbad
      have hp := hhit.trans (prefix_mono x hnl)
      exact iff_of_false hlt.not_ge (hcap.trans_le (by exact_mod_cast Nat.succ_le_succ hp)).not_ge
    · exact iff_of_true (hgood n hnl hnm)
        ((show ((prefixHits L x + 1 : ℕ) : ℝ) ≤ h by exact_mod_cast hfirst L hnl).trans
          (hgood (L+1) (by omega) (by omega)))

/-- The rejection event is antitone in the hit vector. -/
theorem besagCliffordP_antitone (hh : 1 ≤ h) (hM : 1 ≤ M)
    {a b : Fin M → Bool} (hab : ∀ j, a j ≤ b j) {α : ℝ}
    (hb : besagCliffordP h M b ≤ α) : besagCliffordP h M a ≤ α := by
  rcases le_total 1 α with ha | ha
  · exact (p_mem a hh hM).2.trans ha
  obtain ⟨L, _, k, _, he⟩ := besagClifford_prefix hh hM ((p_mem b hh hM).1.trans hb) ha
  apply (he a).mpr
  refine lt_of_le_of_lt (card_le_card ?_) ((he b).mp hb)
  intro j hj
  obtain ⟨hj, hL, hj'⟩ := mem_filter.mp hj
  have hle := hab j
  rw [hj'] at hle
  exact mem_filter.mpr ⟨hj, hL, top_le_iff.mp hle⟩

/-- More hits can only increase the numerical p-value. -/
theorem besagCliffordP_monotone (hh : 1 ≤ h) (hM : 1 ≤ M)
    {a b : Fin M → Bool} (hab : ∀ j, a j ≤ b j) :
    besagCliffordP h M a ≤ besagCliffordP h M b :=
  besagCliffordP_antitone hh hM hab le_rfl

/-- The reverse numerical inequality fails even with one draw. -/
theorem besagCliffordP_one_draw :
    (∀ _ : Fin 1, false ≤ true) ∧
    besagCliffordP 1 1 (fun _ => false) = 1 / 2 ∧
    besagCliffordP 1 1 (fun _ => true) = 1 := by
  have e₀ : stopStep 1 (fun _ : Fin 1 => false) = none := by decide
  have e₁ : stopStep 1 (fun _ : Fin 1 => true) = some 1 := by decide
  norm_num [besagCliffordP, e₀, e₁, totalHits]


/-! ## Uniform mixture of Bernoulli paths -/

noncomputable section

/-- Expectation of f applied to the number of successes in n trials. -/
private def bin : ℕ → (ℕ → ℝ) → ℝ → ℝ
  | 0, f, _ => f 0
  | n + 1, f, q => q * bin n (fun i => f (i + 1)) q + (1 - q) * bin n f q

private lemma prefix_cons (L : ℕ) (b : Bool) (x : Fin M → Bool) :
    prefixHits (L + 1) (Fin.cons b x : Fin (M + 1) → Bool) =
      prefixHits L x + if b then 1 else 0 := by
  simp only [prefixHits, card_filter, Fin.sum_univ_succ]
  simp [add_comm]

private lemma sum_prefix {L : ℕ} (hL : L ≤ M) (f : ℕ → ℝ) (q : ℝ) :
    (∑ x : Fin M → Bool, (∏ j, if x j then q else 1 - q) * f (prefixHits L x)) =
      bin L f q := by
  induction M generalizing L f with
  | zero =>
    have : L = 0 := by omega
    simp [this, prefixHits, bin]
  | succ M ih =>
    cases L with
    | zero =>
      have ht : (∑ x : Fin (M + 1) → Bool, ∏ j, if x j then q else 1 - q) = 1 := by
        rw [← Fintype.prod_sum (fun _ : Fin (M + 1) => fun b : Bool => if b then q else 1 - q)]
        simp
      simp only [prefixHits, Nat.not_lt_zero, false_and, filter_false, card_empty,
        ← sum_mul, ht, one_mul, bin]
    | succ L =>
      have hl := Nat.le_of_succ_le_succ hL
      rw [← (Fin.consEquiv (fun _ : Fin (M + 1) => Bool)).sum_comp, Fintype.sum_prod_type,
        Fintype.sum_bool, bin, ← ih hl (fun i => f (i+1)), ← ih hl f, mul_sum, mul_sum]
      simp [Fin.consEquiv, prefix_cons, Fin.prod_univ_succ, mul_assoc]

private lemma bin_cont (n : ℕ) (f : ℕ → ℝ) : Continuous (bin n f) := by
  induction n generalizing f with
  | zero => exact continuous_const
  | succ n ih =>
    exact (continuous_id.mul (ih _)).add ((continuous_const.sub continuous_id).mul (ih _))

private lemma bin_endpoints (n : ℕ) (f : ℕ → ℝ) :
    bin n f 0 = f 0 ∧ bin n f 1 = f n := by
  induction n generalizing f with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih => simp [bin, (ih f).1, (ih (fun i => f (i + 1))).2]

private lemma bin_sub (n : ℕ) (f g : ℕ → ℝ) (q : ℝ) :
    bin n (fun i => f i - g i) q = bin n f q - bin n g q := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    rw [bin, bin, bin, ih (fun i => f (i+1)) (fun i => g (i+1)), ih f g]
    ring

/-- Differentiating the binomial average lowers its degree by one and
replaces the payoff by its forward difference. -/
private lemma bin_deriv (n : ℕ) (f : ℕ → ℝ) (q : ℝ) :
    HasDerivAt (bin (n+1) f)
      (((n : ℝ) + 1) * (bin n (fun i => f (i+1)) q - bin n f q)) q := by
  have d := hasDerivAt_id' q
  induction n generalizing f with
  | zero =>
    convert (d.mul_const (f 1)).fun_add ((d.const_sub 1).mul_const (f 0)) using 1
    · rfl
    simp [bin, sub_eq_add_neg]
  | succ n ih =>
    convert (d.fun_mul (ih (fun i => f (i+1)))).fun_add
      ((d.const_sub 1).fun_mul (ih f)) using 1
    · rfl
    simp only [bin, Nat.cast_add, Nat.cast_one]
    ring

private def below (k i : ℕ) : ℝ := if i < k then 1 else 0

/-- The capped count has forward difference 1 exactly below the cutoff.
This evaluates the integrated binomial tail, including the empty tail. -/
private lemma bin_integral (n k : ℕ) :
    (∫ q in (0 : ℝ)..1, bin n (below k) q) = (min (n + 1) k : ℕ) / ((n : ℝ) + 1) := by
  let f : ℕ → ℝ := fun i => (min i k : ℕ)
  have diff : below k = fun i => f (i+1) - f i := by
    funext i
    by_cases hi : i < k
    · simp [below, f, hi, -Nat.cast_min, min_eq_left hi.le]
    · simp [below, f, hi, -Nat.cast_min, min_eq_right (le_of_not_gt hi), min_eq_right (show k ≤ i+1 by omega)]
  have hd (q : ℝ) : HasDerivAt (bin (n+1) f) (((n : ℝ) + 1) * bin n (below k) q) q := by
    rw [diff, bin_sub n (fun i => f (i+1)) f]
    exact bin_deriv n f q
  rw [eq_div_iff (by positivity), mul_comm, ← intervalIntegral.integral_const_mul,
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun q _ => hd q)
      ((continuous_const.mul (bin_cont n (below k))).intervalIntegrable _ _),
    (bin_endpoints _ _).1, (bin_endpoints _ _).2]
  simp [f]


/-- Conditional rejection probability at Bernoulli parameter q. -/
def rejectionProb (h M : ℕ) (α q : ℝ) : ℝ :=
  ∑ hits : Fin M → Bool,
    (∏ j : Fin M, if hits j then q else 1 - q) *
      if besagCliffordP h M hits ≤ α then (1 : ℝ) else 0

private lemma rejection_eq_bin (hh : 1 ≤ h) (hM : 1 ≤ M)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    ∃ L k : ℕ, (k : ℝ) ≤ α * (L + 1 : ℕ) ∧ rejectionProb h M α = bin L (below k) := by
  obtain ⟨L, hL, k, hk, he⟩ := besagClifford_prefix hh hM hα0 hα1
  refine ⟨L, k, hk, ?_⟩
  funext q
  simp only [rejectionProb, he]
  exact sum_prefix hL (below k) q

/-- Conditional rejection probability decreases as hits become more likely. -/
theorem besagClifford_conditional_antitone (hh : 1 ≤ h) (hM : 1 ≤ M)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    AntitoneOn (rejectionProb h M α) (Set.Icc (0 : ℝ) 1) := by
  obtain ⟨L, k, _, he⟩ := rejection_eq_bin hh hM hα0 hα1
  rw [he]
  cases L with
  | zero => exact fun _ _ _ _ _ => le_rfl
  | succ n =>
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc _ _) (bin_cont _ _).continuousOn
      (fun q _ => (bin_deriv n (below k) q).hasDerivWithinAt) ?_
    intro q hq
    obtain ⟨h₀, h₁⟩ := Set.mem_Icc.mp (interior_subset hq)
    apply mul_nonpos_of_nonneg_of_nonpos (by positivity)
    apply sub_nonpos.mpr
    rw [← sum_prefix (le_refl n), ← sum_prefix (le_refl n)]
    refine sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (prod_nonneg fun j _ => ?_)
    · unfold below
      split_ifs <;> norm_num
      omega
    · split
      · exact h₀
      · exact sub_nonneg.mpr h₁

/-- Super-uniformity under the uniform mixture of i.i.d. Bernoulli indicators. -/
theorem besagClifford_iid_uniform_superuniform (h M : ℕ) (hh : 1 ≤ h) (hM : 1 ≤ M)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    (∫ q in (0 : ℝ)..1,
      ∑ hits : Fin M → Bool,
        (∏ j : Fin M, if hits j then q else 1 - q) *
          if besagCliffordP h M hits ≤ α then (1 : ℝ) else 0) ≤ α := by
  obtain ⟨L, k, hk, he⟩ := rejection_eq_bin hh hM hα0 hα1
  change (∫ q in (0 : ℝ)..1, rejectionProb h M α q) ≤ α
  rw [he, bin_integral, div_le_iff₀ (by positivity)]
  push_cast at hk
  exact le_trans (Nat.cast_le.mpr (min_le_right _ _)) hk

/-! ## Exchangeable positions on a finite orbit -/

variable {ι Ω : Type*}

private def rankCount (S : Finset ι) (T : Ω → ℝ) (tol : ℝ) (x : ι → Ω) (i : ι) : ℕ :=
  (S.filter fun j => T (x i) - tol ≤ T (x j)).card

/-- All qualifying positions are counted by the one with the lowest score. -/
private lemma rank_bound (S : Finset ι) (T : Ω → ℝ) {tol : ℝ} (htol : 0 ≤ tol)
    (x : ι → Ω) (k : ℕ) :
    (S.filter fun i => rankCount S T tol x i ≤ k).card ≤ k := by
  let B := S.filter fun i => rankCount S T tol x i ≤ k
  by_cases hb : B.Nonempty
  · obtain ⟨i, hi, hmin⟩ := exists_min_image B (fun j => T (x j)) hb
    refine le_trans (card_le_card ?_) (mem_filter.mp hi).2
    intro j hj
    exact mem_filter.mpr ⟨(mem_filter.mp hj).1, (sub_le_self _ htol).trans (hmin j hj)⟩
  · rw [show (S.filter fun i => rankCount S T tol x i ≤ k) = ∅ from
      not_nonempty_iff_eq_empty.mp hb]
    simp

private lemma rank_swap [DecidableEq ι] [Fintype ι] [Fintype Ω]
    (S : Finset ι) (T : Ω → ℝ) (tol : ℝ) (k : ℕ) {i j : ι} (hi : i ∈ S) (hj : j ∈ S) :
    (univ.filter fun x : ι → Ω => rankCount S T tol x i ≤ k).card =
    (univ.filter fun x : ι → Ω => rankCount S T tol x j ≤ k).card := by
  let e := Equiv.swap i j
  have hm (a : ι) : a ∈ S ↔ e a ∈ S := by
    by_cases h : a = i
    · simp [h, e, hi, hj]
    by_cases h' : a = j
    · simp [h', e, hi, hj]
    simp [e, Equiv.swap_apply_def, h, h']
  apply card_equiv (e.arrowCongr (Equiv.refl Ω))
  intro x
  simp only [mem_filter, mem_univ, true_and]
  suffices rankCount S T tol x i = rankCount S T tol ((e.arrowCongr (Equiv.refl Ω)) x) j by
    rw [this]
  apply card_equiv e
  intro a
  simp only [mem_filter, ← hm a, Equiv.arrowCongr_apply, Function.comp_apply,
    Equiv.symm_apply_apply, Equiv.refl_apply, show e.symm j = i by simp [e]]


/-- Double count pairs of a sample and a qualifying position. -/
private lemma count_samples [DecidableEq ι] [Fintype ι] [Fintype Ω]
    (S : Finset ι) (T : Ω → ℝ) {tol : ℝ} (htol : 0 ≤ tol) (k : ℕ) {i : ι} (hi : i ∈ S) :
    S.card * (univ.filter fun x : ι → Ω => rankCount S T tol x i ≤ k).card ≤
      Fintype.card (ι → Ω) * k := by
  calc
    _ = ∑ j ∈ S, (univ.filter fun x : ι → Ω => rankCount S T tol x j ≤ k).card := by
      rw [← smul_eq_mul, ← sum_const]
      exact sum_congr rfl fun _ hj => rank_swap S T tol k hi hj
    _ = ∑ x : ι → Ω, (S.filter fun j => rankCount S T tol x j ≤ k).card := by
      simp only [card_filter]
      rw [sum_comm]
    _ ≤ ∑ _ : ι → Ω, k := sum_le_sum fun x _ => rank_bound S T htol x k
    _ = _ := by simp

/-- Position zero contributes one hit in the inclusive rank. -/
private lemma rank_cons (T : Ω → ℝ) {tol : ℝ} (htol : 0 ≤ tol)
    (L : Fin (M+1)) (a : Ω) (x : Fin M → Ω) :
    rankCount (Iic L) T tol (Fin.cons a x) 0 =
      prefixHits L.val (fun j => decide (T a - tol ≤ T (x j))) + 1 := by
  have hs : Iic L = univ.filter (fun j => j ≤ L) := by ext; simp
  unfold rankCount prefixHits
  rw [hs, filter_filter, card_filter, Fin.sum_univ_succ, card_filter]
  simp [Fin.le_def, sub_le_self _ htol, add_comm]

/-- Finite-sample calibration for an arbitrary finite orbit with ties
and a nonnegative tolerance. Draws are counted with replacement. -/
theorem besagClifford_orbit_superuniform {Ω : Type*} [Fintype Ω] [Nonempty Ω]
    (T : Ω → ℝ) {tol : ℝ} (htol : 0 ≤ tol) (h M : ℕ) (hh : 1 ≤ h) (hM : 1 ≤ M)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    let hits (ω₀ : Ω) (ω : Fin M → Ω) : Fin M → Bool :=
      fun j => decide (T ω₀ - tol ≤ T (ω j))
    ((Finset.univ.filter fun p : Ω × (Fin M → Ω) =>
        besagCliffordP h M (hits p.1 p.2) ≤ α).card : ℝ) /
      ((Fintype.card Ω : ℝ) * (Fintype.card Ω : ℝ) ^ M) ≤ α := by
  intro hits
  obtain ⟨L, hL, k, hk, he⟩ := besagClifford_prefix hh hM hα0 hα1
  let b : Fin (M+1) := ⟨L, Nat.lt_succ_of_le hL⟩
  let A := univ.filter fun x : Fin (M+1) → Ω => rankCount (Iic b) T tol x 0 ≤ k
  have ha : (univ.filter fun p : Ω × (Fin M → Ω) =>
      besagCliffordP h M (hits p.1 p.2) ≤ α).card = A.card := by
    apply card_equiv (Fin.consEquiv (fun _ : Fin (M+1) => Ω))
    intro p
    simp only [A, mem_filter, mem_univ, true_and, Fin.consEquiv_apply, rank_cons T htol, he]
    rfl
  have hc := count_samples (Iic b) T htol k (show (0 : Fin (M+1)) ∈ Iic b by simp)
  rw [Fin.card_Iic, Fintype.card_fun, Fintype.card_fin, pow_succ', mul_assoc] at hc
  have hc' : ((L + 1 : ℕ) : ℝ) * A.card ≤
      (Fintype.card Ω : ℝ) * ((Fintype.card Ω : ℝ) ^ M * k) := by
    exact_mod_cast hc
  rw [ha, div_le_iff₀ (by positivity)]
  apply (mul_le_mul_iff_right₀ (show (0 : ℝ) < (L + 1 : ℕ) by positivity)).mp
  refine hc'.trans ?_
  calc
    _ ≤ (Fintype.card Ω : ℝ) * ((Fintype.card Ω : ℝ) ^ M * (α * (L + 1 : ℕ))) := by gcongr
    _ = _ := by ring

end

#print axioms besagClifford_prefix
#print axioms besagCliffordP_antitone
#print axioms besagCliffordP_monotone
#print axioms besagCliffordP_one_draw
#print axioms besagClifford_conditional_antitone
#print axioms besagClifford_iid_uniform_superuniform
#print axioms besagClifford_orbit_superuniform

end QuickMAFFS.BesagClifford
