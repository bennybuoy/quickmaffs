import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.GCongr

/-!
# Fixed-weight moderated sensitivity

Real arithmetic for `native/quickmaffs_causal_sens.c` (175–200, 259–263, 406–436).
Here `a` and `b` are the treatment and outcome partial R². The test at zero
uses `θ` as the centre. With an offset and threshold, replace |θ| in the
distance by |θ + μ| − τ_min. The Student test and margin use γ = 0.

Cinelli & Hazlett (2020), doi:10.1111/rssb.12348 [read sections 4.2–4.3].
Equations 14–15 concern relative bias and variance. Equations 16–17 describe
the inputs independently of variance moderation.
-/

namespace QuickMAFFS.CH

noncomputable section

open Real Set

/-- The nondegenerate inputs checked by sensitivity(). X is residual treatment SS. -/
structure Model where
  R : ℝ
  X : ℝ
  ν : ℝ
  d₀ : ℝ
  s02 : ℝ
  rss : 0 < R
  info : 0 < X
  df : 1 < ν
  priorDf : 0 ≤ d₀
  priorVar : 0 ≤ s02

variable (m : Model)

def A₀ := m.d₀ * m.s02
def n := m.ν + m.d₀ - 1
def L := √m.R / √m.X
def c := 1 + A₀ m / m.R
def s2Mod (b : ℝ) := (A₀ m + m.R * (1 - b)) / n m
def bias (a b : ℝ) := L m * √(a * b) / √(1 - a)
def thetaAdj (θ a b : ℝ) := |θ| - bias m a b
def seAdj (a b : ℝ) := √(s2Mod m b / (m.X * (1 - a)))
def tAdj (θ a b : ℝ) := thetaAdj m θ a b / seAdj m a b
/-- The statistic computed from the clipped distance in line 423. -/
def tC (θ a b : ℝ) := max 0 (thetaAdj m θ a b) / seAdj m a b

theorem domain : 0 < n m ∧ 0 < L m ∧ 1 ≤ c m := by
  have h := m.rss
  have i := m.info
  have d := m.priorDf
  have s := m.priorVar
  unfold n L c A₀
  exact ⟨by linarith [m.df], by positivity, le_add_of_nonneg_right (by positivity)⟩

variable {a b w u k v θ : ℝ}

/-- The stable factor in bias() and adjusted(), in real arithmetic. -/
theorem scale (ha : a < 1) :
    Real.exp (-(1/2) * Real.log (1 + -a)) = 1 / √(1 - a) := by
  rw [← sub_eq_add_neg, neg_mul, one_div, inv_mul_eq_div, Real.exp_neg,
    Real.exp_half, Real.exp_log (sub_pos.mpr ha), one_div]

/-- Equality between the moderated FWL formula and adjusted(). -/
theorem se_factor (ha : a < 1) (hb : b < 1) :
    seAdj m a b = L m * √((c m - b) / n m) / √(1 - a) := by
  obtain ⟨hn, _, hc⟩ := domain m
  have hR := m.rss
  have hX := m.info
  have hcb : 0 < c m - b := by linarith
  have e : s2Mod m b = m.R * ((c m - b) / n m) := by
    unfold s2Mod c
    field_simp
    ring
  have h := sub_pos.mpr ha
  unfold seAdj L
  rw [e, Real.sqrt_div (by positivity), Real.sqrt_mul hR.le, Real.sqrt_mul hX.le]
  ring

theorem contraction (hb : 0 < b) (hp : 0 < A₀ m) :
    1 - b < s2Mod m b / s2Mod m 0 := by
  have hn := (domain m).1
  have hr := m.rss
  unfold s2Mod
  rw [sub_zero, mul_one, div_div_div_cancel_right₀ hn.ne', lt_div_iff₀ (by positivity)]
  nlinarith [mul_pos hp hb]

/-- Classical restricted SE, before including the additional regressor. -/
def se₀ := √(m.R / (m.ν * m.X))

theorem classical (hd : m.d₀ = 0) (ha : a ∈ Ico 0 1) (hb : b ∈ Ico 0 1) :
    s2Mod m b = m.R * (1 - b) / (m.ν - 1) ∧
    bias m a b = se₀ m * √m.ν * (√b * √(a / (1 - a))) ∧
    (θ ≠ 0 → bias m a b / |θ| =
      √b * √(a / (1 - a)) / (|θ| / se₀ m / √m.ν)) ∧
    seAdj m a b ^ 2 / se₀ m ^ 2 = (1 - b) * (1 / (1 - a)) * (m.ν / (m.ν - 1)) := by
  have hR := m.rss
  have hX := m.info
  have hv : 0 < m.ν - 1 := sub_pos.mpr m.df
  have hν : 0 < m.ν := by linarith
  have ha' := sub_pos.mpr ha.2
  have hb' := sub_pos.mpr hb.2
  have e : s2Mod m b = m.R * (1 - b) / (m.ν - 1) := by simp [s2Mod, A₀, n, hd]
  have E : bias m a b = se₀ m * √m.ν * (√b * √(a / (1 - a))) := by
    unfold bias L se₀
    rw [Real.sqrt_div hR.le, Real.sqrt_mul hν.le, Real.sqrt_mul ha.1, Real.sqrt_div ha.1]
    field_simp
  refine ⟨e, E, ?_, ?_⟩
  · intro hθ
    rw [E]
    simp only [div_eq_mul_inv, mul_inv_rev, inv_inv]
    ring
  · unfold seAdj se₀
    rw [e, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
    field_simp

/-- Eq. 16. Y, D, Z have already been residualised on X and normalised. -/
theorem partial_corr {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (Y D Z : E) (hy : ‖Y‖ = 1) (hd : ‖D‖ = 1) (hz : ‖Z‖ = 1) :
    let r := inner ℝ Y D
    let s := inner ℝ Z D
    let y := Y - r • D
    let z := Z - s • D
    inner ℝ y z / (‖y‖ * ‖z‖) =
      (inner ℝ Y Z - r * s) / √((1 - r ^ 2) * (1 - s ^ 2)) := by
  intro r s y z
  have ey : 1 - r ^ 2 = ‖y‖ ^ 2 := by
    unfold y r
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      hy, hd, mul_one, sq_abs]
    ring
  have ez : 1 - s ^ 2 = ‖z‖ ^ 2 := by
    unfold z s
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      hz, hd, mul_one, sq_abs]
    ring
  rw [ey, ez, ← mul_pow, Real.sqrt_sq (by positivity)]
  congr 1
  unfold y z r s
  rw [inner_sub_left, inner_sub_right, inner_sub_right, real_inner_smul_right,
    real_inner_smul_left, real_inner_smul_left, real_inner_smul_right,
    real_inner_self_eq_norm_sq, hd, real_inner_comm Z D]
  ring

/-- Eq. 17 for either regression, with total, restricted and full residual SS. -/
theorem partial_r2 {total short long : ℝ} (ht : 0 < total) (hs : 0 < short) :
    1 - long / short =
      ((1 - long / total) - (1 - short / total)) / (1 - (1 - short / total)) := by
  rw [sub_sub_cancel]
  field_simp
  ring

def T (θ a : ℝ) := |θ| * √(1 - a) / L m

/-- The margin test is the clipped Student test at the supplied critical value. -/
theorem crossing (ha : a < 1) (hb : b < 1) (hk : 0 ≤ k) :
    tC m θ a b ≤ k ↔ |θ| ≤ bias m a b + k * seAdj m a b := by
  have hse : 0 < seAdj m a b := by
    obtain ⟨hn, hL, hc⟩ := domain m
    have hcb := sub_pos.mpr (hb.trans_le hc)
    have hp := sub_pos.mpr ha
    rw [se_factor m ha hb]
    positivity
  unfold tC thetaAdj
  rw [div_le_iff₀ hse, max_le_iff, and_iff_right (mul_nonneg hk hse.le),
    sub_le_iff_le_add, add_comm]

theorem t_formula (ha : a ∈ Ico 0 1) (hb : b < 1) :
    tAdj m θ a b = (T m θ a - √a * √b) / √(c m - b) * √(n m) ∧
    tC m θ a b = max 0 (tAdj m θ a b) := by
  obtain ⟨hn, hL, hc⟩ := domain m
  have hcb : 0 < c m - b := by linarith
  have h := sub_pos.mpr ha.2
  constructor
  · unfold tAdj thetaAdj bias T
    rw [se_factor m ha.2 hb, Real.sqrt_mul ha.1, Real.sqrt_div hcb.le]
    field_simp
  · unfold tC tAdj
    rw [← max_div_div_right (show 0 ≤ seAdj m a b from Real.sqrt_nonneg _), zero_div]

/-- Order of the signed statistic, the C statistic, and both branches of |t|. -/
def Ordered (s t clippedS clippedT : ℝ) : Prop :=
  s ≤ t ∧ clippedS ≤ clippedT ∧ (0 ≤ s → |s| ≤ |t|) ∧ (t ≤ 0 → |t| ≤ |s|) ∧
    (|s| ≤ |t| ↔ s = t ∨ 0 ≤ s + t)

theorem ordered {s t p q : ℝ} (hp : p = max 0 s) (hq : q = max 0 t) (h : s ≤ t) :
    Ordered s t p q := by
  refine ⟨h, hp.trans_le ((max_le_max le_rfl h).trans_eq hq.symm), ?_, ?_, ?_⟩
  · intro hs
    rwa [abs_of_nonneg hs, abs_of_nonneg (hs.trans h)]
  · intro ht
    rwa [abs_of_nonpos ht, abs_of_nonpos (h.trans ht), neg_le_neg_iff]
  · rw [← sq_le_sq₀ (abs_nonneg s) (abs_nonneg t), sq_abs, sq_abs]
    constructor
    · intro hsq
      rcases h.eq_or_lt with he | hl
      · exact Or.inl he
      · right
        apply le_of_mul_le_mul_left _ (sub_pos.mpr hl)
        nlinarith
    · rintro (rfl | hp')
      · exact le_rfl
      · nlinarith [mul_nonneg (sub_nonneg.mpr h) hp']

theorem treatment (ha : a ∈ Ico 0 1) (hu : u ∈ Ico 0 1) (hau : a ≤ u) (hb : b < 1) :
    Ordered (tAdj m θ u b) (tAdj m θ a b) (tC m θ u b) (tC m θ a b) := by
  obtain ⟨ea, ca⟩ := t_formula m (θ := θ) ha hb
  obtain ⟨eu, cu⟩ := t_formula m (θ := θ) hu hb
  apply ordered cu ca
  rw [ea, eu]
  have hL := (domain m).2.1
  unfold T
  gcongr

/-- Two points on a quarter circle. The same inequality controls the t slope
and the loss in margin away from the witness. -/
theorem arc {C x y p q : ℝ} (hx : x ^ 2 + p ^ 2 = C) (hy : y ^ 2 + q ^ 2 = C) :
    x * y + p * q ≤ C := by
  nlinarith [sq_nonneg (x - y), sq_nonneg (p - q)]

theorem outcome (ha : a ∈ Ico 0 1) (hb : 0 ≤ b) (hw : w < 1) (hbw : b ≤ w) :
    (T m θ a * √w ≤ √a * c m →
      Ordered (tAdj m θ a w) (tAdj m θ a b) (tC m θ a w) (tC m θ a b)) ∧
    (√a * c m ≤ T m θ a * √b →
      Ordered (tAdj m θ a b) (tAdj m θ a w) (tC m θ a b) (tC m θ a w)) := by
  obtain ⟨_, hL, hc⟩ := domain m
  obtain ⟨eb, cb⟩ := t_formula m (θ := θ) ha (hbw.trans_lt hw)
  obtain ⟨ew, cw⟩ := t_formula m (θ := θ) ha hw
  have hT : 0 ≤ T m θ a := by unfold T; positivity
  have hc' : 0 < c m := by linarith
  have hpb : 0 < c m - b := by linarith
  have hqw : 0 < c m - w := by linarith
  set x := √b
  set y := √w
  set p := √(c m - b)
  set q := √(c m - w)
  have hp : 0 < p := Real.sqrt_pos.2 hpb
  have hq : 0 < q := Real.sqrt_pos.2 hqw
  have ex : x ^ 2 + p ^ 2 = c m := by
    rw [Real.sq_sqrt hb, Real.sq_sqrt hpb.le]; ring
  have ey : y ^ 2 + q ^ 2 = c m := by
    rw [Real.sq_sqrt (hb.trans hbw), Real.sq_sqrt hqw.le]; ring
  have hd : 0 ≤ y * p - x * q := by
    apply sub_nonneg.mpr
    exact mul_le_mul (Real.sqrt_le_sqrt hbw) (Real.sqrt_le_sqrt (sub_le_sub_left hbw _))
      hq.le (Real.sqrt_nonneg _)
  have dot := arc ex ey
  constructor
  · intro h
    apply ordered cw cb
    rw [ew, eb]
    apply mul_le_mul_of_nonneg_right _ (Real.sqrt_nonneg _)
    rw [div_le_div_iff₀ hq hp]
    have lower : c m * (p - q) ≤ y * (y * p - x * q) := by
      nlinarith only [mul_le_mul_of_nonneg_right dot hq.le, congrArg (· * p) ey]
    apply le_of_mul_le_mul_left _ hc'
    linarith only [mul_le_mul_of_nonneg_left lower hT, mul_le_mul_of_nonneg_right h hd]
  · intro h
    apply ordered cb cw
    rw [eb, ew]
    apply mul_le_mul_of_nonneg_right _ (Real.sqrt_nonneg _)
    rw [div_le_div_iff₀ hp hq]
    have upper : x * (y * p - x * q) ≤ c m * (p - q) := by
      nlinarith only [mul_le_mul_of_nonneg_right dot hp.le, congrArg (· * q) ex]
    apply le_of_mul_le_mul_left _ hc'
    linarith only [mul_le_mul_of_nonneg_left upper hT, mul_le_mul_of_nonneg_right h hd]

/-- The C distance and the literal absolute statistic both have a strict
interior dip, even with a positive prior and no sign change. -/
theorem outcome_dip :
    ∃ M : Model, 0 < A₀ M ∧
      let t := tAdj M 4 (1/2)
      let z := tC M 4 (1/2)
      0 < t (1/4) ∧ |t (1/4)| < |t 0| ∧ |t (1/4)| < |t (9/16)| ∧
        z (1/4) < z 0 ∧ z (1/4) < z (9/16) := by
  let M : Model := ⟨1, 1, 2, 1, 1, by norm_num, by norm_num, by norm_num,
    by norm_num, by norm_num⟩
  refine ⟨M, by norm_num [A₀, M], ?_⟩
  have e (r : ℝ) (hr : 0 ≤ r) (hs : r ^ 2 < 1) (hr4 : r < 4) :
      0 < tAdj M 4 (1/2) (r^2) ∧ tAdj M 4 (1/2) (r^2) ^ 2 = (4-r)^2 / (2-r^2) ∧
      tC M 4 (1/2) (r^2) = tAdj M 4 (1/2) (r^2) := by
    obtain ⟨H, C⟩ := t_formula M (θ := 4) (a := 1/2) (by constructor <;> norm_num) hs
    norm_num [T, L, n, c, A₀, M, Real.sqrt_sq hr] at H
    rw [C, H, show 4 * (√(2 : ℝ))⁻¹ - (√(2 : ℝ))⁻¹ * r = (4-r) * (√(2 : ℝ))⁻¹ by ring]
    have hp : 0 < 2 - r ^ 2 := by linarith
    have ht : 0 < 4 - r := by linarith
    refine ⟨by positivity, ?_, max_eq_right (by positivity)⟩
    rw [mul_pow, div_pow, mul_pow, Real.sq_sqrt hp.le, inv_pow, Real.sq_sqrt (by norm_num)]
    ring
  have e₀ := e 0 (by norm_num) (by norm_num) (by norm_num)
  have e₁ := e (1/2) (by norm_num) (by norm_num) (by norm_num)
  have e₂ := e (3/4) (by norm_num) (by norm_num) (by norm_num)
  norm_num at e₀ e₁ e₂
  dsimp only
  rw [e₀.2.2, e₁.2.2, e₂.2.2, abs_of_pos e₀.1, abs_of_pos e₁.1, abs_of_pos e₂.1]
  have h := (sq_lt_sq₀ e₁.1.le e₀.1.le).mp (by rw [e₀.2.1, e₁.2.1]; norm_num)
  have j := (sq_lt_sq₀ e₁.1.le e₂.1.le).mp (by rw [e₂.2.1, e₁.2.1]; norm_num)
  exact ⟨e₁.1, h, j, h, j⟩

/-- The positive factor L / √(1-u) has been removed from margin(). -/
def g (C u k v b : ℝ) := √u * √b + k / √v * √(C - b)
def star (C u k v w : ℝ) := min w (C * u / (u + k ^ 2 / v))
def margin (k a b : ℝ) := bias m a b + k * seAdj m a b

theorem margin_factor (ha : a ∈ Ico 0 1) (hb : b < 1) :
    margin m k a b = L m / √(1 - a) * g (c m) a k (n m) b := by
  have hcb := sub_pos.mpr (hb.trans_le (domain m).2.2)
  unfold margin bias g
  rw [se_factor m ha.2 hb, Real.sqrt_mul ha.1, Real.sqrt_div hcb.le]
  ring

/-- Supporting line at the feasible witness. C ≥ w is automatic in the C model.
The proof also covers u = 0 and the saturated endpoint w = C. -/
theorem global_max {C : ℝ} (hc : 0 < C) (hu : 0 ≤ u) (hk : 0 < k) (hv : 0 < v)
    (hw : 0 ≤ w) (hwc : w ≤ C) :
    star C u k v w ∈ Icc 0 w ∧
      ∀ b ∈ Icc 0 w, g C u k v b ≤ g C u k v (star C u k v w) := by
  let d := u + k ^ 2 / v
  have hd : 0 < d := by unfold d; positivity
  let z := star C u k v w
  have hz : 0 ≤ z := le_min hw (by positivity)
  have hzw : z ≤ w := min_le_left _ _
  have hzC : z < C := by
    apply lt_of_le_of_lt (min_le_right _ _)
    rw [div_lt_iff₀ hd]
    unfold d
    nlinarith [show 0 < C * (k ^ 2 / v) by positivity]
  refine ⟨⟨hz, hzw⟩, ?_⟩
  intro b hb
  have hq := sub_pos.mpr hzC
  have hp := sub_nonneg.mpr (hb.2.trans hwc)
  have eq : (k / √v * √z) ^ 2 - (√u * √(C - z)) ^ 2 = z * d - C * u := by
    rw [mul_pow, div_pow, mul_pow, Real.sq_sqrt hv.le, Real.sq_sqrt hz,
      Real.sq_sqrt hu, Real.sq_sqrt hq.le]
    unfold d
    ring
  have hA : 0 ≤ k / √v * √z := by positivity
  have hB : 0 ≤ √u * √(C - z) := by positivity
  have tangent : √u * √(C - z) * (√b - √z) ≤ k / √v * √z * (√b - √z) := by
    rcases le_total w (C * u / d) with h | h
    · have ez : z = w := min_eq_left h
      have hs : k / √v * √z ≤ √u * √(C - z) := by
        apply (sq_le_sq₀ hA hB).mp
        rw [← sub_nonpos, eq, ez]
        exact sub_nonpos.mpr ((le_div_iff₀ hd).mp h)
      exact mul_le_mul_of_nonpos_right hs (sub_nonpos.mpr (Real.sqrt_le_sqrt (hb.2.trans_eq ez.symm)))
    · have ez : z = C * u / d := min_eq_right h
      have hs : k / √v * √z = √u * √(C - z) := by
        apply (sq_eq_sq₀ hA hB).mp
        rw [← sub_eq_zero, eq, ez, div_mul_cancel₀ _ hd.ne', sub_self]
      rw [hs]
  have ex : √b ^ 2 + √(C - b) ^ 2 = C := by
    rw [Real.sq_sqrt hb.1, Real.sq_sqrt hp]; ring
  have ey : √z ^ 2 + √(C - z) ^ 2 = C := by
    rw [Real.sq_sqrt hz, Real.sq_sqrt hq.le]; ring
  change g C u k v b ≤ g C u k v z
  unfold g
  apply le_of_mul_le_mul_left _ (Real.sqrt_pos.mpr hq)
  linarith only [tangent, mul_le_mul_of_nonneg_left ((arc ex ey).trans_eq ey.symm)
    (show 0 ≤ k / √v by positivity)]

/-- Outside the real square-root domain the proposed extension fails even
with Lean's convention √x = 0 for x < 0. -/
theorem outside_domain :
    g (1/4) 1 1 1 (star (1/4) 1 1 1 (3/4)) < g (1/4) 1 1 1 (3/4) := by
  norm_num [g, star, min_def, Real.sqrt_eq_zero_of_nonpos]
  apply (sq_lt_sq₀ (by positivity) (by positivity)).mp
  rw [← two_mul, mul_pow, inv_pow, div_pow]
  norm_num [Real.sq_sqrt]

/-- The upper treatment edge suffices for the entire box. -/
theorem box_max (hu : u ∈ Ico 0 1) (hw : w ∈ Ico 0 1) (hk : 0 < k) :
    let z := star (c m) u k (n m) w
    z ∈ Icc 0 w ∧ ∀ a ∈ Icc 0 u, ∀ b ∈ Icc 0 w, margin m k a b ≤ margin m k u z := by
  intro z
  obtain ⟨hn, hL, hc⟩ := domain m
  obtain ⟨hz, hg⟩ := global_max (show 0 < c m by linarith) hu.1 hk hn hw.1 (hw.2.le.trans hc)
  refine ⟨hz, ?_⟩
  intro a ha b hb
  have hb' := hb.2.trans_lt hw.2
  have ha' : a ∈ Ico 0 1 := ⟨ha.1, ha.2.trans_lt hu.2⟩
  have hp := sub_pos.mpr hu.2
  have h₁ : L m / √(1-a) ≤ L m / √(1-u) :=
    div_le_div_of_nonneg_left hL.le (Real.sqrt_pos.mpr hp)
      (Real.sqrt_le_sqrt (sub_le_sub_left ha.2 _))
  have h₂ : g (c m) a k (n m) b ≤ g (c m) u k (n m) b := by
    unfold g
    gcongr
    exact ha.2
  rw [margin_factor m ha' hb', margin_factor m hu (show z < 1 from hz.2.trans_lt hw.2)]
  exact mul_le_mul h₁ (h₂.trans (hg b hb)) (by unfold g; positivity) (by positivity)

/-- The exact predicate being inverted by rv(..., box = 1), before rounding. -/
theorem rv_box {target : ℝ} (hu : u ∈ Ico 0 1) (hk : 0 < k) :
    target ≤ margin m k u (star (c m) u k (n m) u) ↔
      ∃ a ∈ Icc 0 u, ∃ b ∈ Icc 0 u, target ≤ margin m k a b := by
  obtain ⟨hz, h⟩ := box_max m hu hu hk
  exact ⟨fun e => ⟨u, ⟨hu.1, le_rfl⟩, _, hz, e⟩,
    fun ⟨a, ha, b, hb, e⟩ => e.trans (h a ha b hb)⟩

/-- Both hypot branches of line 419, with f = q |θ| / L. -/
def rvQ (f : ℝ) :=
  if 1 < f then 2 / (√(1 + (2 / f) ^ 2) + 1) else 2 * f / (√(f ^ 2 + 4) + f)

theorem rv_root {f : ℝ} (hf : 0 ≤ f) :
    rvQ f = (√(f ^ 4 + 4 * f ^ 2) - f ^ 2) / 2 ∧
    rvQ f ∈ Ico 0 1 ∧ (rvQ f) ^ 2 = f ^ 2 * (1 - rvQ f) := by
  have hs : 0 < √(f ^ 2 + 4) := by positivity
  have he := Real.sq_sqrt (show 0 ≤ f ^ 2 + 4 by positivity)
  have h : rvQ f = 2 * f / (√(f ^ 2 + 4) + f) := by
    unfold rvQ
    split
    · rename_i h1
      have hf' : 0 < f := by linarith
      rw [show 1 + (2 / f) ^ 2 = (f ^ 2 + 4) / f ^ 2 by field_simp; ring,
        Real.sqrt_div (by positivity), Real.sqrt_sq hf]
      field_simp
    · rfl
  have hform : rvQ f = (√(f ^ 4 + 4 * f ^ 2) - f ^ 2) / 2 := by
    rw [h, show f ^ 4 + 4 * f ^ 2 = f ^ 2 * (f ^ 2 + 4) by ring,
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hf]
    field_simp
    linarith only [congrArg (f * ·) he]
  refine ⟨hform, ⟨by rw [h]; positivity, ?_⟩, ?_⟩
  · rw [h, div_lt_iff₀ (by positivity)]
    have hj : f < √(f ^ 2 + 4) := (sq_lt_sq₀ hf hs.le).mp (by linarith)
    linarith
  · have hj := Real.sq_sqrt (show 0 ≤ f ^ 4 + 4 * f ^ 2 by positivity)
    rw [hform]
    linarith only [hj]

theorem rv_threshold {f : ℝ} (hf : 0 ≤ f) (hu : u ∈ Ico 0 1) :
    rvQ f ≤ u ↔ f ≤ u / √(1 - u) := by
  obtain ⟨_, hz, he⟩ := rv_root hf
  have hp := sub_pos.mpr hu.2
  have hn := hu.1
  rw [le_div_iff₀ (Real.sqrt_pos.mpr hp), ← sq_le_sq₀ (show 0 ≤ f * √(1-u) by positivity) hn,
    mul_pow, Real.sq_sqrt hp.le]
  constructor
  · intro h
    calc
      _ ≤ f ^ 2 * (1 - rvQ f) := by gcongr
      _ = _ := he.symm
      _ ≤ _ := (sq_le_sq₀ hz.1 hn).mpr h
  · intro h
    by_contra! h'
    have hlt := (sq_lt_sq₀ hn hz.1).mpr h'
    have hle := mul_le_mul_of_nonneg_left (sub_le_sub_left h'.le 1) (sq_nonneg f)
    linarith only [he, h, hlt, hle]

/-- Inverting bias alone works for every prior. Inverting the diagonal
margin with the classical critical value gives Eqs. 19–20 when d₀ = 0. -/
theorem rv_diagonal {q : ℝ} (hq : 0 ≤ q) (hu : u ∈ Ico 0 1) :
    let f := q * |θ| / L m
    (rvQ f ≤ u ↔ q * |θ| ≤ bias m u u) ∧
    (m.d₀ = 0 → (rvQ (max 0 (f - k / √(m.ν - 1))) ≤ u ↔
      q * |θ| ≤ margin m k u u)) := by
  intro f
  obtain ⟨hn, hL, _⟩ := domain m
  have hp := sub_pos.mpr hu.2
  have hz := hu.1
  have hf : 0 ≤ f := by unfold f; positivity
  have eb : bias m u u = L m * (u / √(1 - u)) := by
    unfold bias
    rw [← sq, Real.sqrt_sq hz, mul_div_assoc]
  constructor
  · rw [rv_threshold hf hu, eb]
    unfold f
    rw [div_le_iff₀ hL, mul_comm _ (L m)]
  · intro hd
    have es : seAdj m u u = L m / √(m.ν - 1) := by
      rw [se_factor m hu.2 hu.2, show c m = 1 by simp [c, A₀, hd],
        Real.sqrt_div hp.le, show n m = m.ν - 1 by simp [n, hd]]
      field_simp
    rw [rv_threshold (le_max_left _ _) hu, max_le_iff, and_iff_right (by positivity),
      sub_le_iff_le_add, margin, eb, es]
    unfold f
    rw [div_le_iff₀ hL]
    ring_nf

/-- A sign crossing breaks global treatment monotonicity of the literal
absolute value. Clipping at zero, as in the C code, removes this reversal. -/
theorem treatment_dip :
    ∃ M : Model, 0 < A₀ M ∧
      let t := fun a => tAdj M (1/2) a (1/4)
      |t (1/2)| < |t 0| ∧ |t (1/2)| < |t (3/4)| := by
  let M : Model := ⟨1, 1, 2, 1, 1, by norm_num, by norm_num, by norm_num,
    by norm_num, by norm_num⟩
  refine ⟨M, by norm_num [A₀, M], ?_⟩
  have e (a : ℝ) (ha : a ∈ Ico 0 1) :=
    (t_formula M (θ := 1/2) (b := 1/4) ha (by norm_num)).1
  have h4 : √(1/4 : ℝ) = 1/2 := by
    rw [show (1/4 : ℝ) = (1/2 : ℝ)^2 by norm_num, Real.sqrt_sq (by norm_num)]
  dsimp only
  rw [e (1/2) (by constructor <;> norm_num), e 0 (by constructor <;> norm_num),
    e (3/4) (by constructor <;> norm_num)]
  have h : √(1/4 : ℝ) < √(3/4 : ℝ) := Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  rw [h4] at h
  unfold T
  rw [show L M = 1 by norm_num [L, M], show c M = 2 by norm_num [c, A₀, M],
    show n M = 2 by norm_num [n, M], show (1:ℝ)-1/2 = 1/2 by norm_num,
    show (1:ℝ)-3/4 = 1/4 by norm_num, h4, abs_of_pos (by norm_num : (0:ℝ) < 1/2),
    div_one, mul_comm (1/2 : ℝ) (√(1/2 : ℝ)), sub_self, zero_div, zero_mul, abs_zero]
  rw [abs_pos, abs_pos]
  constructor
  · norm_num
  · have hh : 1 / 2 * (1 / 2 : ℝ) / 1 - √(3/4 : ℝ) * (1/2) < 0 := by linarith
    exact mul_ne_zero (div_ne_zero hh.ne (by positivity)) (by positivity)

/- Standalone statement and dependency audit. -/
#check domain
#print axioms domain
#check scale
#print axioms scale
#check se_factor
#print axioms se_factor
#check contraction
#print axioms contraction
#check classical
#print axioms classical
#check partial_corr
#print axioms partial_corr
#check partial_r2
#print axioms partial_r2
#check crossing
#print axioms crossing
#check t_formula
#print axioms t_formula
#check ordered
#print axioms ordered
#check treatment
#print axioms treatment
#check arc
#print axioms arc
#check outcome
#print axioms outcome
#check outcome_dip
#print axioms outcome_dip
#check margin_factor
#print axioms margin_factor
#check global_max
#print axioms global_max
#check outside_domain
#print axioms outside_domain
#check box_max
#print axioms box_max
#check rv_box
#print axioms rv_box
#check rv_root
#print axioms rv_root
#check rv_threshold
#print axioms rv_threshold
#check rv_diagonal
#print axioms rv_diagonal
#check treatment_dip
#print axioms treatment_dip

end

end QuickMAFFS.CH
