import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Nat.Choose.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Consecutive-pair thinning in native/quickmaffs_thinning.c

The two independent NB2 cells have size (inverse dispersion) r. Ordinary
binomial splitting uses the same ρ in both cells. Once a total n and a
discovery count i are assigned, the held-out count is fixed at n - i.

There are two different conditionings. At fixed labelled totals the NB2
masses cancel for arbitrary means. The C routine instead keeps discoveries
labelled and reassigns the unordered totals, requiring exchangeability.
The probability calculations model independent uniform bounded draws.
-/

namespace QuickMAFFS.Thinning
noncomputable section
open Finset

structure Model where
  r : ℝ
  s₁ : ℝ
  s₂ : ℝ
  ρ : ℝ
  hr : 0 < r
  hs₁ : 0 < s₁
  hs₂ : 0 < s₂
  hρ : 0 < ρ
  hρ' : ρ < 1

/-- The separately sorted totals and discoveries in one consecutive pair. -/
structure Pair where
  u : ℕ
  v : ℕ
  a : ℕ
  b : ℕ
  huv : u ≤ v
  hab : a ≤ b
  hau : a ≤ u
  hbv : b ≤ v

/-- NB2 mass with mean s, written using the rising factorial. -/
def nb2 (r s : ℝ) (n : ℕ) : ℝ :=
  ((∏ j ∈ range n, (r + j)) / n.factorial) *
    (r / (r + s)) ^ r * (s / (r + s)) ^ n

/-- Joint mass of totals (u,v) and discoveries (a,b). The two binomial
powers are collected across cells. An impossible assignment has zero
binomial coefficient, including when natural subtraction truncates. -/
def Model.mass (M : Model) (u v a b : ℕ) : ℝ :=
  (nb2 M.r M.s₁ u * nb2 M.r M.s₂ v) *
    (M.ρ ^ (a + b) * (1 - M.ρ) ^ (u + v - (a + b))) *
    ((u.choose a : ℝ) * v.choose b)

/-- Success probability of the inner loop in crossed. If b > u the
factor at j = u vanishes, matching the early return. -/
def Pair.odds (p : Pair) : ℝ :=
  ∏ j ∈ Ico p.a p.b, ((p.u - j : ℕ) : ℝ) / ((p.v - j : ℕ) : ℝ)

/-- Telescope consecutive binomial coefficient ratios. -/
theorem choose_cross (u v a b : ℕ) (hab : a ≤ b) (hbv : b ≤ v) :
    (u.choose b : ℝ) * v.choose a = (u.choose a : ℝ) * v.choose b *
      ∏ j ∈ Ico a b, ((u - j : ℕ) : ℝ) / ((v - j : ℕ) : ℝ) := by
  induction b, hab using Nat.le_induction with
  | base => simp
  | succ i hai ih =>
    have hi : 0 < ((v - i : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
    have step (n : ℕ) : (n.choose (i + 1) : ℝ) =
        (n.choose i : ℝ) * ((n - i : ℕ) : ℝ) / ((i + 1 : ℕ) : ℝ) := by
      apply (eq_div_iff (by positivity)).mpr
      exact_mod_cast Nat.choose_succ_right_eq n i
    rw [prod_Ico_succ_top hai, step u, step v]
    calc
      _ = ((u.choose i : ℝ) * v.choose a) * ((u - i : ℕ) : ℝ) /
          ((i + 1 : ℕ) : ℝ) := by ring
      _ = _ := by
        rw [ih (by omega)]
        field_simp

/-- The direct mass is positive, so the ratio is also the conditional
odds given labelled totals and unordered discoveries. Equal discoveries
give the identity assignment with ratio one. -/
theorem nb2_swap_odds (M : Model) (p : Pair) :
    0 < M.mass p.u p.v p.a p.b ∧
    M.mass p.u p.v p.b p.a / M.mass p.u p.v p.a p.b = p.odds := by
  have hn (s : ℝ) (hs : 0 < s) (n : ℕ) : 0 < nb2 M.r s n := by
    have hr := M.hr
    have hp : 0 < ∏ j ∈ range n, (M.r + j) :=
      prod_pos fun j _ => add_pos_of_pos_of_nonneg hr (Nat.cast_nonneg j)
    have hf := Nat.factorial_pos n
    unfold nb2
    positivity
  have hd : 0 < M.mass p.u p.v p.a p.b := by
    have h₁ := hn _ M.hs₁ p.u
    have h₂ := hn _ M.hs₂ p.v
    have h₃ := M.hρ
    have h₄ := sub_pos.mpr M.hρ'
    have h₅ := Nat.choose_pos p.hau
    have h₆ := Nat.choose_pos p.hbv
    unfold Model.mass
    positivity
  refine ⟨hd, (div_eq_iff hd.ne').mpr ?_⟩
  unfold Model.mass Pair.odds
  rw [add_comm p.b p.a, choose_cross _ _ _ _ p.hab p.hbv]
  ring

/-- Exchanging both complete (A,B) records also exchanges their totals.
For this comparison the totals must be unordered. The residual factor
is one for equal means and generally depends on r for unequal means. -/
theorem full_swap_odds (M : Model) (p : Pair) :
    M.mass p.v p.u p.b p.a / M.mass p.u p.v p.a p.b =
      ((M.s₁ / (M.r + M.s₁)) / (M.s₂ / (M.r + M.s₂))) ^ (p.v - p.u) := by
  apply (div_eq_iff (nb2_swap_odds M p).1.ne').mpr
  have hr := M.hr
  have hs₁ := M.hs₁
  have hs₂ := M.hs₂
  have h₁ : 0 < M.s₁ / (M.r + M.s₁) := by positivity
  have h₂ : 0 < M.s₂ / (M.r + M.s₂) := by positivity
  rw [div_pow, pow_sub₀ _ h₁.ne' p.huv, pow_sub₀ _ h₂.ne' p.huv]
  unfold Model.mass nb2
  rw [add_comm p.v p.u, add_comm p.b p.a]
  set q₁ := M.s₁ / (M.r + M.s₁)
  set q₂ := M.s₂ / (M.r + M.s₂)
  field_simp

/-- The sampler never reverses identical totals. If a = b and u < v,
the empty product gives equal probabilities for the two total orders. -/
def Pair.crossProb (p : Pair) : ℝ :=
  if p.u = p.v then 0 else p.odds / (1 + p.odds)

/-- Mass of the distinct reversed order of totals, discoveries fixed. -/
def Model.reversed (M : Model) (p : Pair) : ℝ :=
  if p.u = p.v then 0 else M.mass p.v p.u p.a p.b

/-- Equal means give exchangeable independent NB2 totals. The crossed
conditional mass is the unique solution of the fair-coin retry equation
for distinct totals, also when the crossed assignment is impossible. -/
theorem crossed_conditional (M : Model) (p : Pair) (he : M.s₁ = M.s₂) :
    M.reversed p / (M.mass p.u p.v p.a p.b + M.reversed p) = p.crossProb ∧
    (p.u ≠ p.v → ∀ q : ℝ, q = (p.odds + (1 - p.odds) * q) / 2 ↔ q = p.crossProb) := by
  obtain ⟨hd, ho⟩ := nb2_swap_odds M p
  have h0 : 0 ≤ p.odds := prod_nonneg fun _ _ => by positivity
  by_cases h : p.u = p.v
  · simp [Model.reversed, Pair.crossProb, h]
  have hx : M.mass p.v p.u p.a p.b = M.mass p.u p.v p.b p.a := by
    unfold Model.mass
    rw [he, add_comm p.v p.u, add_comm p.b p.a]
    ring
  rw [Model.reversed, Pair.crossProb, ite_eq_right h, ite_eq_right h, hx, (div_eq_iff hd.ne').mp ho]
  have h1 : 0 < 1 + p.odds := by positivity
  constructor
  · rw [← one_add_mul, mul_div_mul_right _ _ hd.ne']
  · intro _ q
    rw [eq_div_iff h1.ne']
    constructor <;> intro hq <;> linarith

/-- Range of the inner acceptance probability, including the other
early return in crossed. -/
theorem odds_bounds (p : Pair) :
    p.odds ∈ Set.Icc (0 : ℝ) 1 ∧ (p.u < p.b → p.odds = 0) := by
  unfold Pair.odds
  refine ⟨⟨prod_nonneg fun _ _ => by positivity,
    prod_le_one₀ (fun _ _ => by positivity) ?_⟩, ?_⟩
  · intro j hj
    have hjv := lt_of_lt_of_le (mem_Ico.mp hj).2 p.hbv
    have hd : 0 < ((p.v - j : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.sub_pos_of_lt hjv)
    exact (div_le_one hd).mpr (Nat.cast_le.mpr (Nat.sub_le_sub_right p.huv j))
  · intro h
    exact prod_eq_zero (mem_Ico.mpr ⟨p.hau, h⟩) (by simp)

section Tail
variable {Ω : Type*} [Fintype Ω]

/-- Inclusive exact right tail. All ties contribute their entire mass. -/
def tail (w T : Ω → ℝ) (x : Ω) : ℝ := ∑ y with T x ≤ T y, w y

/-- A rejecting point of minimum score has every rejecting point in its
tail. The argument even works without normalisation or an upper cutoff. -/
theorem weighted_superUniform (w T : Ω → ℝ) (hw : ∀ x, 0 ≤ w x)
    (_hn : ∑ x, w x = 1) (α : ℝ) (hα : α ∈ Set.Icc (0 : ℝ) 1) :
    ∑ x with tail w T x ≤ α, w x ≤ α := by
  let R := univ.filter fun x => tail w T x ≤ α
  change ∑ x ∈ R, w x ≤ α
  by_cases h : R.Nonempty
  · obtain ⟨x, hx, hmin⟩ := exists_min_image R T h
    have hsub : R ⊆ univ.filter (fun y => T x ≤ T y) :=
      fun y hy => mem_filter.mpr ⟨mem_univ y, hmin y hy⟩
    exact (sum_le_sum_of_subset_of_nonneg hsub (fun y _ _ => hw y)).trans
      (show tail w T x ≤ α from (mem_filter.mp hx).2)
  · rw [not_nonempty_iff_eq_empty.mp h, sum_empty]
    exact hα.1

end Tail

/-- Joint law of independent orientations of n prespecified pairs.
True means crossed, relative to sorted discovery order. -/
def swapWeight {n : ℕ} (p : Fin n → Pair) (x : Fin n → Bool) : ℝ :=
  ∏ i, if x i then (p i).crossProb else 1 - (p i).crossProb

/-- Apply the finite-space bound to the full weighted swap distribution. -/
theorem pairs_superUniform {n : ℕ} (p : Fin n → Pair) (T : (Fin n → Bool) → ℝ)
    (α : ℝ) (hα : α ∈ Set.Icc (0 : ℝ) 1) :
    ∑ x with tail (swapWeight p) T x ≤ α, swapWeight p x ≤ α := by
  apply weighted_superUniform _ _ _ _ α hα
  · intro x
    apply prod_nonneg
    intro i _
    have h0 := (odds_bounds (p i)).1.1
    have hq : (p i).crossProb ∈ Set.Icc (0 : ℝ) 1 := by
      unfold Pair.crossProb
      split
      · exact ⟨le_rfl, zero_le_one⟩
      · exact ⟨by positivity, (div_le_one (by positivity)).mpr (by linarith)⟩
    split
    · exact hq.1
    · exact sub_nonneg.mpr hq.2
  · let f (i : Fin n) (b : Bool) := if b then (p i).crossProb else 1 - (p i).crossProb
    change ∑ x : Fin n → Bool, ∏ i, f i (x i) = 1
    rw [← Fintype.prod_sum f]
    simp [f]

/-! ## Known-size or plug-in NB branch of qm_thin_csr_u64_v1

Here a/b is the discovery fraction and c/d the supplied NB2 size.
This Pólya split is separate from ordinary binomial splitting above.
-/

def max64 : ℕ := 2 ^ 64 - 1

/-- Arithmetic guards in the C preflight. Reduction to lowest terms is
unnecessary for the bounds. For y = 0 the last guard is vacuous. -/
structure Urn where
  a : ℕ
  b : ℕ
  c : ℕ
  d : ℕ
  y : ℕ
  ha : 0 < a
  hab : a < b
  hc : 0 < c
  hd : 0 < d
  htotal : c ≤ max64 / b
  hstep : d ≤ max64 / b
  hy : y - 1 ≤ (max64 - b * c) / (b * d)

def Urn.num (U : Urn) (m : ℕ) : ℕ := U.a * U.c + U.b * U.d * m
def Urn.den (U : Urn) (k : ℕ) : ℕ := U.b * U.c + U.b * U.d * k

/-- All products and sums used by the threshold comparison fit in
uint64_t. The two counters can also be incremented without wraparound. -/
theorem polya_noOverflow (U : Urn) (k m : ℕ) (hk : k < U.y) (hm : m ≤ k) :
    U.b * U.d ≤ max64 ∧ 0 < U.num m ∧ U.num m < U.den k ∧
    U.den k ≤ max64 ∧ m + 1 ≤ k + 1 ∧ k + 1 ≤ max64 := by
  have hb := U.ha.trans U.hab
  have hs := Nat.mul_pos hb U.hd
  have ht := Nat.mul_pos hb U.hc
  have htotal := (Nat.mul_comm U.c U.b) ▸ (Nat.le_div_iff_mul_le hb).mp U.htotal
  have hstep := (Nat.mul_comm U.d U.b) ▸ (Nat.le_div_iff_mul_le hb).mp U.hstep
  have hlast := (Nat.le_div_iff_mul_le hs).mp U.hy
  have hprod : U.b * U.d * k ≤ max64 - U.b * U.c := by
    rw [Nat.mul_comm]
    exact (Nat.mul_le_mul_right _ (show k ≤ U.y - 1 by omega)).trans hlast
  have hden : U.den k ≤ max64 := Nat.add_le_of_le_sub' htotal hprod
  have hk' : k ≤ U.b * U.d * k := Nat.le_mul_of_pos_left k hs
  refine ⟨hstep, Nat.add_pos_left (Nat.mul_pos U.ha U.hc) _,
    Nat.add_lt_add_of_lt_of_le (Nat.mul_lt_mul_of_pos_right U.hab U.hc)
      (Nat.mul_le_mul_left _ hm), hden, Nat.succ_le_succ hm, ?_⟩
  unfold Urn.den at hden
  omega

/-- Fraction of possible outputs of bounded(r, den) that increment m. -/
def Urn.success (U : Urn) (k m : ℕ) : ℝ :=
  (((range (U.den k)).filter (fun x => x < U.num m)).card : ℝ) / U.den k

def Urn.ρ (U : Urn) : ℝ := (U.a : ℝ) / U.b
def Urn.r (U : Urn) : ℝ := (U.c : ℝ) / U.d

/-- The integer test gives exactly the beta-binomial predictive probability
with initial Pólya masses ρr and (1-ρ)r, after m successes in k draws. -/
theorem polya_transition (U : Urn) (k m : ℕ) (hk : k < U.y) (hm : m ≤ k) :
    U.success k m = (U.num m : ℝ) / U.den k ∧
    U.success k m ∈ Set.Ioo (0 : ℝ) 1 ∧
    U.success k m = (U.ρ * U.r + m) / (U.r + k) := by
  obtain ⟨_, hn, hnd, _⟩ := polya_noOverflow U k m hk hm
  have hcount : (range (U.den k)).filter (fun x => x < U.num m) = range (U.num m) := by
    ext x
    simp only [mem_filter, mem_range]
    exact ⟨And.right, fun hx => ⟨hx.trans hnd, hx⟩⟩
  have hprob : U.success k m = (U.num m : ℝ) / U.den k := by
    rw [Urn.success, hcount, card_range]
  rw [hprob]
  have hd : 0 < (U.den k : ℝ) := Nat.cast_pos.mpr (hn.trans hnd)
  refine ⟨rfl, ⟨div_pos (Nat.cast_pos.mpr hn) hd,
    (div_lt_one hd).mpr (Nat.cast_lt.mpr hnd)⟩, ?_⟩
  have hb := U.ha.trans U.hab
  have hc := U.hc
  have hd' := U.hd
  unfold Urn.num Urn.den Urn.ρ Urn.r
  push_cast
  field_simp

#print axioms choose_cross
#print axioms nb2_swap_odds
#print axioms full_swap_odds
#print axioms crossed_conditional
#print axioms odds_bounds
#print axioms weighted_superUniform
#print axioms pairs_superUniform
#print axioms polya_noOverflow
#print axioms polya_transition

end
end QuickMAFFS.Thinning
