import Mathlib

/-!
# Theorem 6. A disjoint proxy can preserve the slope and inflate the squared t-statistic

Exact real arithmetic for the one-column, one-factor diagnostic replay in
`native/quickmaffs_causal_sens.c` (`regression`, `latent`) and
`quickmaffs/causal_sens.py` (`orthogonal_latent`, `precision_only`).
All vectors are taken after whitening and nuisance projection. In particular,
with unit weights and an intercept they are centred. The null outcomes are
the two error realisations themselves. Separate gene rows need not be independent.

The C code normalises the proxy before projection. Here we divide by its
squared length instead. We model the regression identities, not floating-point
rank tolerances, distributional calibration or permutation rejection rates.
-/

noncomputable section

namespace QuickMAFFS.GeneSplit

abbrev Vec (n : ℕ) := Fin n → ℝ

variable {n : ℕ}

def slope (d y : Vec n) : ℝ := (y ⬝ᵥ d) / (d ⬝ᵥ d)

def residual (d y : Vec n) : Vec n := y - slope d y • d

structure Fit where
  theta : ℝ
  info : ℝ
  rss : ℝ

def fit (d y : Vec n) : Fit :=
  ⟨slope d y, d ⬝ᵥ d, residual d y ⬝ᵥ residual d y⟩

def Fit.se (f : Fit) (df : ℝ) : ℝ := Real.sqrt (f.rss / df / f.info)

def Fit.t (f : Fit) (df : ℝ) : ℝ := f.theta / f.se df

/-- Two null genes, with treatment information equal to the sum of squared entries. -/
structure Split (n : ℕ) where
  x : Vec n
  ε₁ : Vec n
  ε₂ : Vec n
  centred : ∑ i, x i = 0
  info_pos : 0 < x ⬝ᵥ x

variable (s : Split n)

def Split.u := residual s.x s.ε₁
def Split.z := residual s.x s.ε₂

def Split.base := fit s.x s.ε₁

/-- FWL as in the native replay. Project both columns before refitting. -/
def Split.adj := fit (residual s.z s.x) (residual s.z s.ε₁)

def Split.rSq : ℝ := (s.u ⬝ᵥ s.z) ^ 2 / ((s.u ⬝ᵥ s.u) * (s.z ⬝ᵥ s.z))

def Split.Coexpressed : Prop :=
  s.u ⬝ᵥ s.z ≠ 0 ∧ ∀ c : ℝ, s.u ≠ c • s.z

def factor (df rSq : ℝ) : ℝ := ((df - 1) / df) / (1 - rSq)

/-- Orthogonalisation leaves the treatment column, information and estimate intact. -/
theorem treatment_preserved :
    s.x ⬝ᵥ s.z = 0 ∧ residual s.z s.x = s.x ∧
    s.adj.info = s.base.info ∧ s.adj.theta = s.base.theta := by
  have ho : s.x ⬝ᵥ s.z = 0 := by
    rw [Split.z, residual, dotProduct_sub, dotProduct_smul, smul_eq_mul, slope,
      div_mul_cancel₀ _ s.info_pos.ne', dotProduct_comm s.ε₂, sub_self]
  have hd : residual s.z s.x = s.x := by simp [residual, slope, ho]
  refine ⟨ho, hd, ?_, ?_⟩
  · simp only [Split.adj, Split.base, fit, hd]
  · simp only [Split.adj, Split.base, fit, hd]
    simp only [slope, residual, sub_dotProduct,
      smul_dotProduct, dotProduct_comm s.z s.x, ho, smul_zero, sub_zero]

/-- Nonproportional residuals leave positive RSS even after the strict reduction. -/
theorem rss_shrinkage (h : s.Coexpressed) :
    0 < s.rSq ∧ s.rSq < 1 ∧
    s.adj.rss = s.base.rss * (1 - s.rSq) ∧
    0 < s.adj.rss ∧ s.adj.rss < s.base.rss := by
  obtain ⟨ho, hd, _, hb⟩ := treatment_preserved s
  have hp (v : Vec n) (hv : v ≠ 0) : 0 < v ⬝ᵥ v :=
    lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg (v i))
      (Ne.symm (mt dotProduct_self_eq_zero.mp hv))
  have hu : 0 < s.u ⬝ᵥ s.u := hp _ (by simpa using h.2 0)
  have hz : 0 < s.z ⬝ᵥ s.z := hp _ (by
    intro he
    exact h.1 (by rw [he, dotProduct_zero]))
  have hc : slope s.z s.u = slope s.z s.ε₁ := by
    simp only [slope, Split.u, residual, sub_dotProduct, smul_dotProduct, ho, smul_zero, sub_zero]
  have hr : residual (residual s.z s.x) (residual s.z s.ε₁) = residual s.z s.u := by
    change residual s.z s.ε₁ - s.adj.theta • residual s.z s.x = s.u - slope s.z s.u • s.z
    rw [hd, hb, hc]
    exact sub_right_comm _ _ _
  have ha : s.adj.rss = residual s.z s.u ⬝ᵥ residual s.z s.u := by
    simp only [Split.adj, fit, hr]
  have ha_pos : 0 < s.adj.rss := by
    rw [ha]
    exact hp _ (sub_ne_zero.mpr (h.2 _))
  have hb_pos : 0 < s.base.rss := hu
  have heq : s.adj.rss = s.base.rss * (1 - s.rSq) := by
    rw [ha]
    change _ = (s.u ⬝ᵥ s.u) * (1 - s.rSq)
    simp only [residual, slope, sub_dotProduct, dotProduct_sub, dotProduct_smul,
      smul_dotProduct, smul_eq_mul, dotProduct_comm s.z s.u, Split.rSq]
    field_simp
    ring
  have hr_pos : 0 < s.rSq := div_pos (sq_pos_of_ne_zero h.1) (mul_pos hu hz)
  rw [heq] at ha_pos
  have hr_lt := sub_pos.mp ((mul_pos_iff_of_pos_left hb_pos).mp ha_pos)
  refine ⟨hr_pos, hr_lt, heq, heq.symm ▸ ha_pos, ?_⟩
  rw [heq]
  exact mul_lt_of_lt_one_right hb_pos (sub_lt_self _ hr_pos)

variable {df : ℝ}

/-- The df penalty makes the threshold sharp. The multiplicative identity
also holds when the fitted slope happens to vanish under the null. -/
theorem se_and_t_sq (h : s.Coexpressed) (hd : 1 < df) :
    0 < s.base.se df ∧ 0 < s.adj.se (df - 1) ∧
    (s.adj.se (df - 1) < s.base.se df ↔ 1 / df < s.rSq) ∧
    (1 < factor df s.rSq ↔ 1 / df < s.rSq) ∧
    s.adj.t (df - 1) ^ 2 = factor df s.rSq * s.base.t df ^ 2 := by
  obtain ⟨_, _, hi, ht⟩ := treatment_preserved s
  obtain ⟨_, hr, heq, ha, hlt⟩ := rss_shrinkage s h
  have hb := ha.trans hlt
  have hinfo : 0 < s.base.info := s.info_pos
  have hd₀ : 0 < df := lt_trans zero_lt_one hd
  have hd₁ : 0 < df - 1 := sub_pos.mpr hd
  have hrem : 0 < 1 - s.rSq := sub_pos.mpr hr
  have vb := div_pos (div_pos hb hd₀) hinfo
  have va := div_pos (div_pos ha hd₁) (hi.symm ▸ hinfo : 0 < s.adj.info)
  refine ⟨Real.sqrt_pos.mpr vb, Real.sqrt_pos.mpr va, ?_, ?_, ?_⟩
  · rw [Fit.se, Fit.se, Real.sqrt_lt_sqrt_iff va.le, hi,
      div_lt_div_iff_of_pos_right hinfo, heq, div_lt_div_iff₀ hd₁ hd₀,
      mul_assoc, mul_lt_mul_iff_right₀ hb, div_lt_iff₀ hd₀]
    constructor <;> intro hh <;> linarith
  · rw [factor, lt_div_iff₀ hrem, lt_div_iff₀ hd₀, div_lt_iff₀ hd₀]
    constructor <;> intro hh <;> linarith
  · rw [Fit.t, Fit.t, div_pow, div_pow, Fit.se, Fit.se, Real.sq_sqrt va.le,
      Real.sq_sqrt vb.le, ht, hi, heq, factor]
    field_simp

/-- Cancelling the baseline squared statistic requires a nonzero fitted slope.
The true coefficient of both genes is still zero. -/
theorem t_sq_ratio (h : s.Coexpressed) (hd : 1 < df) (hne : s.base.theta ≠ 0) :
    s.adj.t (df - 1) ^ 2 / s.base.t df ^ 2 = factor df s.rSq ∧
    (s.base.t df ^ 2 < s.adj.t (df - 1) ^ 2 ↔ 1 / df < s.rSq) := by
  obtain ⟨hb, _, _, hf, heq⟩ := se_and_t_sq s h hd
  have ht : 0 < s.base.t df ^ 2 := sq_pos_of_ne_zero (div_ne_zero hne hb.ne')
  rw [heq, mul_div_cancel_right₀ _ ht.ne']
  exact ⟨rfl, by simpa only [one_mul] using
    (mul_lt_mul_iff_left₀ ht).trans hf⟩

/-- Exact quantitative corollary for residual r² = 1/2, with ten baseline df. -/
theorem ten_df_half (h : s.Coexpressed) (hne : s.base.theta ≠ 0) (hr : s.rSq = 1 / 2) :
    s.adj.t 9 ^ 2 / s.base.t 10 ^ 2 = 9 / 5 ∧ (9 / 5 : ℝ) = 1.8 ∧ (1 : ℝ) < 1.8 := by
  have heq := (t_sq_ratio s h (df := 10) (by norm_num) hne).1
  norm_num [hr, factor] at heq ⊢
  exact heq

/-- Twelve samples and one nuisance intercept give 12 - 1 - 1 = 10 base df.
The last two nonzero entries of the target are absent from the proxy. -/
def witness : Split 12 where
  x  := ![1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  ε₁ := ![1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 0, 0]
  ε₂ := ![1, -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
  centred := by norm_num [Fin.sum_univ_succ]
  info_pos := by norm_num [dotProduct, Fin.sum_univ_succ]

/-- A concrete pair of distinct, centred null error rows realises the inflation. -/
theorem gene_split_counterexample :
    (∑ i, witness.ε₁ i) = 0 ∧ (∑ i, witness.ε₂ i) = 0 ∧ witness.ε₁ ≠ witness.ε₂ ∧
    witness.Coexpressed ∧ witness.rSq = 1 / 2 ∧
    witness.adj.theta = witness.base.theta ∧ witness.base.theta = 1 ∧
    witness.adj.se 9 < witness.base.se 10 ∧
    witness.adj.t 9 ^ 2 / witness.base.t 10 ^ 2 = 9 / 5 := by
  have hb : slope witness.x witness.ε₁ = 1 := by
    norm_num [slope, witness, dotProduct, Fin.sum_univ_succ]
  have hp : slope witness.x witness.ε₂ = 1 := by
    norm_num [slope, witness, dotProduct, Fin.sum_univ_succ]
  have hu : witness.u = witness.ε₁ - witness.x := by simp [Split.u, residual, hb]
  have hz : witness.z = witness.ε₂ - witness.x := by simp [Split.z, residual, hp]
  have hc : witness.Coexpressed := by
    unfold Split.Coexpressed
    rw [hu, hz]
    constructor
    · norm_num [dotProduct, Fin.sum_univ_succ, witness]
    · intro c he
      have := congrFun he 4
      norm_num [witness] at this
  have hr : witness.rSq = 1 / 2 := by
    rw [Split.rSq, hu, hz]
    norm_num [dotProduct, Fin.sum_univ_succ, witness]
  have ht : witness.base.theta = 1 := hb
  have hse := (se_and_t_sq witness hc (df := 10) (by norm_num)).2.2.1.mpr
    (by rw [hr]; norm_num)
  refine ⟨?_, ?_, ?_, hc, hr, (treatment_preserved witness).2.2.2, ht, ?_,
    (ten_df_half witness hc (by rw [ht]; norm_num) hr).1⟩
  · norm_num [witness, Fin.sum_univ_succ]
  · norm_num [witness, Fin.sum_univ_succ]
  · intro he
    have := congrFun he 4
    norm_num [witness] at this
  · norm_num at hse
    exact hse

#print axioms treatment_preserved
#print axioms rss_shrinkage
#print axioms se_and_t_sq
#print axioms t_sq_ratio
#print axioms ten_df_half
#print axioms gene_split_counterexample

end QuickMAFFS.GeneSplit
