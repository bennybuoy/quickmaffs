import Mathlib

/-!
# Compositional scale uncertainty and TREAT

The two scale models in `native/quickmaffs_joint_multiomic.c` (1873–1888)
use a common two-sided tail. The bounded model reaches a plateau at |d| / a.
For TREAT we use the CDF form of `qm_treat_one` in `native/quickmaffs_robust_eb.c`.

The convolution in `native/quickmaffs_proof_carrier.c` (208–272) is expressed
in the original mixing variable U / ν, before the logarithmic substitution.
The results concern real integrals and roots, independently of quadrature,
rounding and the stopping rule of the numerical search.
-/

noncomputable section

open MeasureTheory Filter Set ProbabilityTheory
open scoped Topology

namespace QuickMAFFS.ScaleMonotonicity

structure IsTail (tail : ℝ → ℝ) : Prop where
  cont : ContinuousOn tail (Ici 0)
  anti : StrictAntiOn tail (Ici 0)
  zero : tail 0 = 1
  limit : Tendsto tail atTop (𝓝 0)

def pScale_sd (tail : ℝ → ℝ) (d v a γ : ℝ) : ℝ :=
  tail (|d| / √(v + a * γ ^ 2))

def pScale_bounded (tail : ℝ → ℝ) (d v a γ : ℝ) : ℝ :=
  tail (max 0 (|d| - a * γ) / √v)

section Scale

variable {tail : ℝ → ℝ} {d v a : ℝ}

theorem IsTail.critical (h : IsTail tail) {x α : ℝ} (hx : 0 < x)
    (hα : α ∈ Ioo (tail x) 1) : ∃ t ∈ Ioo 0 x, tail t = α := by
  exact intermediate_value_Ioo' hx.le (h.cont.mono Icc_subset_Ici_self)
    ⟨hα.1, h.zero.symm ▸ hα.2⟩

/-- The variance model has a unique positive crossing, with the displayed
closed form evaluated at the critical statistic t. -/
theorem pScale_sd_strictMono_unique_gammaStar (h : IsTail tail)
    (hd : 0 < |d|) (hv : 0 < v) (ha : 0 < a) :
    StrictMonoOn (pScale_sd tail d v a) (Ici 0) ∧
    ∀ α ∈ Ioo (pScale_sd tail d v a 0) 1,
      (∃! γ, γ ∈ Ioi 0 ∧ pScale_sd tail d v a γ = α) ∧
      ∃ t ∈ Ioo 0 (|d| / √v), tail t = α ∧
        pScale_sd tail d v a (√(((|d| / t) ^ 2 - v) / a)) = α := by
  have mono : StrictMonoOn (pScale_sd tail d v a) (Ici 0) := by
    intro x hx y hy hxy
    apply h.anti (mem_Ici.mpr (by positivity)) (mem_Ici.mpr (by positivity))
    exact div_lt_div_of_pos_left hd (by positivity)
      (Real.sqrt_lt_sqrt (by positivity)
        (add_lt_add_right (mul_lt_mul_of_pos_left ((sq_lt_sq₀ hx hy).mpr hxy) ha) _))
  refine ⟨mono, fun α hα => ?_⟩
  simp [pScale_sd] at hα
  obtain ⟨t, ht, htα⟩ := h.critical (by positivity) hα
  have ht₀ := ht.1
  have hr : √v < |d| / t := by
    rw [lt_div_iff₀ ht₀, mul_comm]
    exact (lt_div_iff₀ (by positivity : 0 < √v)).mp ht.2
  have hm := sub_pos.mpr ((Real.sqrt_lt' (div_pos hd ht₀)).mp hr)
  let γ := √(((|d| / t) ^ 2 - v) / a)
  have hγ : 0 < γ := by unfold γ; positivity
  have root : pScale_sd tail d v a γ = α := by
    unfold pScale_sd γ
    rw [Real.sq_sqrt (by positivity), mul_div_cancel₀ _ ha.ne', add_sub_cancel,
      Real.sqrt_sq (div_pos hd ht₀).le, div_div_eq_mul_div, mul_div_cancel_left₀ _ hd.ne', htα]
  refine ⟨⟨γ, ⟨hγ, root⟩, ?_⟩, t, ht, htα, root⟩
  rintro y ⟨hy, hyα⟩
  exact mono.injOn (mem_Ici.mpr (mem_Ioi.mp hy).le) hγ.le (hyα.trans root.symm)

/-- Once the numerator is clipped to zero, the bounded model stays at one.
Only the part before this plateau can contain a crossing below one. -/
theorem pScale_bounded_mono_unique_gammaStar (h : IsTail tail)
    (hd : 0 < |d|) (hv : 0 < v) (ha : 0 < a) :
    MonotoneOn (pScale_bounded tail d v a) (Ici 0) ∧
    StrictMonoOn (pScale_bounded tail d v a) (Icc 0 (|d| / a)) ∧
    ∀ α ∈ Ioo (pScale_bounded tail d v a 0) 1,
      (∃! γ, γ ∈ Ici 0 ∧ pScale_bounded tail d v a γ = α) ∧
      ∃ t ∈ Ioo 0 (|d| / √v), tail t = α ∧
        pScale_bounded tail d v a ((|d| - t * √v) / a) = α := by
  have unclipped (x : ℝ) (hx : x ≤ |d| / a) :
      pScale_bounded tail d v a x = tail ((|d| - a * x) / √v) := by
    rw [pScale_bounded, max_eq_right (sub_nonneg.mpr (by
      rw [mul_comm]; exact (le_div_iff₀ ha).mp hx))]
  have strict : StrictMonoOn (pScale_bounded tail d v a) (Icc 0 (|d| / a)) := by
    intro x hx y hy hxy
    rw [unclipped x hx.2, unclipped y hy.2]
    have h₀ : 0 ≤ |d| - a * y := sub_nonneg.mpr (by
      rw [mul_comm]; exact (le_div_iff₀ ha).mp hy.2)
    have hlt := sub_lt_sub_left (mul_lt_mul_of_pos_left hxy ha) |d|
    exact h.anti (div_nonneg h₀ (Real.sqrt_nonneg v))
      (div_nonneg (h₀.trans hlt.le) (Real.sqrt_nonneg v))
      ((div_lt_div_iff_of_pos_right (by positivity : 0 < √v)).mpr hlt)
  refine ⟨?_, strict, fun α hα => ?_⟩
  · intro x _ y _ hxy
    apply h.anti.antitoneOn (mem_Ici.mpr (by positivity)) (mem_Ici.mpr (by positivity))
    gcongr
  rw [unclipped 0 (by positivity), mul_zero, sub_zero] at hα
  obtain ⟨t, ht, htα⟩ := h.critical (by positivity) hα
  have ht₀ := ht.1
  let γ := (|d| - t * √v) / a
  have hγ : γ ∈ Icc 0 (|d| / a) :=
    ⟨div_nonneg (sub_nonneg.mpr ((lt_div_iff₀ (by positivity : 0 < √v)).mp ht.2).le) ha.le,
      div_le_div_of_nonneg_right (sub_le_self _ (by positivity)) ha.le⟩
  have root : pScale_bounded tail d v a γ = α := by
    rw [unclipped γ hγ.2]
    unfold γ
    rw [mul_div_cancel₀ _ ha.ne', sub_sub_cancel, mul_div_cancel_right₀ _ (by positivity), htα]
  refine ⟨⟨γ, ⟨hγ.1, root⟩, ?_⟩, t, ht, htα, root⟩
  rintro y ⟨hy, he⟩
  apply strict.injOn ⟨hy, ?_⟩ hγ (he.trans root.symm)
  by_contra! hlt
  have hneg : |d| - a * y ≤ 0 := sub_nonpos.mpr (by
    rw [mul_comm]; exact ((div_lt_iff₀ ha).mp hlt).le)
  rw [pScale_bounded, max_eq_left hneg, zero_div, h.zero] at he
  exact hα.2.ne he.symm

end Scale

/-- The assumptions on the common reference density for TREAT. -/
structure IsDensity (f : ℝ → ℝ) : Prop where
  cont : Continuous f
  pos : ∀ x, 0 < f x
  even : Function.Even f
  anti : StrictAntiOn f (Ici 0)
  mass : (∫ x, f x) = 1

def F (f : ℝ → ℝ) (x : ℝ) : ℝ := ∫ u in Iic x, f u

variable {f : ℝ → ℝ}

namespace IsDensity

theorem integrable (hf : IsDensity f) : Integrable f := by
  by_contra h
  exact one_ne_zero (hf.mass.symm.trans (integral_undef h))

theorem cdf_deriv (hf : IsDensity f) (x : ℝ) : HasDerivAt (F f) (f x) x := by
  have hF : F f = fun y => F f 0 + ∫ u in (0 : ℝ)..y, f u := by
    ext y
    rw [← intervalIntegral.integral_Iic_sub_Iic hf.integrable.integrableOn
      hf.integrable.integrableOn, F, F, add_sub_cancel]
  rw [hF]
  exact (intervalIntegral.integral_hasDerivAt_right (hf.cont.intervalIntegrable _ _)
    hf.cont.stronglyMeasurable.stronglyMeasurableAtFilter hf.cont.continuousAt).const_add _

theorem cdf_mono (hf : IsDensity f) : StrictMono (F f) :=
  strictMono_of_deriv_pos fun x => (hf.cdf_deriv x).deriv.symm ▸ hf.pos x

theorem cdf_symm (hf : IsDensity f) (x : ℝ) : F f x + F f (-x) = 1 := by
  unfold F
  rw [← integral_comp_neg_Ioi, show (fun u => f (-u)) = f from funext hf.even,
    intervalIntegral.integral_Iic_add_Ioi hf.integrable.integrableOn
      hf.integrable.integrableOn, hf.mass]

theorem cdf_half (hf : IsDensity f) : F f 0 = 1 / 2 := by
  have h := hf.cdf_symm 0
  rw [neg_zero] at h
  linarith

theorem cdf_bounds (hf : IsDensity f) (x : ℝ) : F f x ∈ Ioo 0 1 := by
  have pos (z : ℝ) : 0 < F f z :=
    lt_of_le_of_lt (setIntegral_nonneg measurableSet_Iic (fun u _ => (hf.pos u).le))
      (hf.cdf_mono (show z - 1 < z by linarith))
  exact ⟨pos x, by linarith [hf.cdf_symm x, pos (-x)]⟩

end IsDensity

section Student

def studentKernel (ν u : ℝ) : ℝ := (1 + u ^ 2 / ν) ^ (-(ν + 1) / 2)

/-- Define the Student normalising constant by its integral. -/
def studentDensity (ν u : ℝ) : ℝ := (∫ x, studentKernel ν x)⁻¹ * studentKernel ν u

def studentTail (ν t : ℝ) : ℝ := ∫ u in {u : ℝ | t ≤ |u|}, studentDensity ν u

theorem studentDensity_isDensity {ν : ℝ} (hν : 0 < ν) : IsDensity (studentDensity ν) := by
  have pos (u : ℝ) : 0 < studentKernel ν u := by unfold studentKernel; positivity
  have cont : Continuous (studentKernel ν) := by
    unfold studentKernel
    exact Continuous.rpow_const (by fun_prop) (fun x => Or.inl (by positivity))
  have hint : Integrable (studentKernel ν) := by
    have h := integrable_rpow_neg_one_add_norm_sq (E := ℝ) (μ := volume)
      (r := ν + 1) (by simpa)
    unfold studentKernel
    simpa only [Real.norm_eq_abs, sq_abs, div_pow, Real.sq_sqrt hν.le]
      using h.comp_div (Real.sqrt_pos.mpr hν).ne'
  have hc := integral_pos_of_integrable_nonneg_ne_zero cont hint
    (fun u => (pos u).le) (pos 0).ne'
  refine ⟨continuous_const.mul cont, fun u => mul_pos (inv_pos.mpr hc) (pos u),
    fun u => ?_, ?_, ?_⟩
  · simp [studentDensity, studentKernel]
  · intro x hx y hy hxy
    exact mul_lt_mul_of_pos_left (Real.rpow_lt_rpow_of_neg (by positivity)
      (add_lt_add_right ((div_lt_div_iff_of_pos_right hν).mpr
        ((sq_lt_sq₀ hx hy).mpr hxy)) _) (by linarith)) (inv_pos.mpr hc)
  · unfold studentDensity
    rw [integral_const_mul, inv_mul_cancel₀ hc.ne']

/-- All positive real degrees of freedom are allowed. The equality with
twice the left tail includes the endpoint t = 0. -/
theorem studentTail_isTail {ν : ℝ} (hν : 0 < ν) : IsTail (studentTail ν) := by
  have hf := studentDensity_isDensity hν
  have eqn (t : ℝ) (ht : 0 ≤ t) : studentTail ν t = 2 * F (studentDensity ν) (-t) := by
    have hc : {u : ℝ | t ≤ |u|} = (Ioo (-t) t)ᶜ := by
      ext u
      simp [← abs_lt]
    rw [studentTail, hc, setIntegral_compl measurableSet_Ioo hf.integrable, hf.mass,
      ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le (neg_le_self ht),
      ← intervalIntegral.integral_Iic_sub_Iic hf.integrable.integrableOn hf.integrable.integrableOn]
    change 1 - (F _ t - F _ (-t)) = _
    linarith [hf.cdf_symm t]
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hF : Continuous (F (studentDensity ν)) :=
      continuous_iff_continuousAt.mpr fun x => (hf.cdf_deriv x).continuousAt
    exact (continuous_const.mul (hF.comp continuous_neg)).continuousOn.congr eqn
  · intro x hx y hy hxy
    rw [eqn x hx, eqn y hy]
    exact mul_lt_mul_of_pos_left (hf.cdf_mono (neg_lt_neg hxy)) (by norm_num)
  · rw [eqn 0 le_rfl, neg_zero, hf.cdf_half]
    norm_num
  · have h : Tendsto (fun t => F (studentDensity ν) (-t)) atTop (𝓝 0) :=
      tendsto_integral_Iic_zero tendsto_neg_atTop_atBot
    simpa using (h.const_mul 2).congr' ((eventually_ge_atTop 0).mono
      (fun t ht => (eqn t ht).symm))

end Student

def p_TREAT (f : ℝ → ℝ) (b s τ : ℝ) : ℝ :=
  F f ((τ - |b|) / s) + F f ((-τ - |b|) / s)

variable {b s τ : ℝ}

theorem treat_zero_effect (hf : IsDensity f) (s τ : ℝ) : p_TREAT f 0 s τ = 1 := by
  simpa [p_TREAT, neg_div] using hf.cdf_symm (τ / s)

/-- At a positive threshold and nonzero effect the nearer endpoint
has strictly higher density than the further endpoint. -/
theorem treat_tau_strict (hf : IsDensity f) (hs : 0 < s) (hb : b ≠ 0) :
    StrictMonoOn (p_TREAT f b s) (Ici 0) := by
  have hF : Continuous (F f) :=
    continuous_iff_continuousAt.mpr fun x => (hf.cdf_deriv x).continuousAt
  apply strictMonoOn_of_deriv_pos (convex_Ici _)
  · unfold p_TREAT
    fun_prop (disch := positivity)
  intro t ht
  rw [interior_Ici, mem_Ioi] at ht
  have hb' := abs_pos.mpr hb
  have closer : |(t - |b|) / s| < |(-t - |b|) / s| := by
    rw [abs_div, abs_div, div_lt_div_iff_of_pos_right (abs_pos.mpr hs.ne'),
      abs_of_nonpos (show -t - |b| ≤ 0 by linarith), abs_lt]
    constructor <;> linarith
  have even (u : ℝ) : f |u| = f u := by
    rcases le_total 0 u with hu | hu
    · rw [abs_of_nonneg hu]
    · rw [abs_of_nonpos hu, hf.even u]
  have hd := hf.anti (mem_Ici.mpr (abs_nonneg _)) (mem_Ici.mpr (abs_nonneg _)) closer
  rw [even, even] at hd
  have h₁ := (hf.cdf_deriv _).comp t (((hasDerivAt_id' t).sub_const |b|).div_const s)
  have h₂ := (hf.cdf_deriv _).comp t (((hasDerivAt_id' t).neg.sub_const |b|).div_const s)
  have hder : HasDerivAt (p_TREAT f b s)
      ((f ((t - |b|) / s) - f ((-t - |b|) / s)) / s) t := by
    convert h₁.add h₂ using 1
    · rfl
    · simp only [Pi.neg_apply]
      ring
  rw [hder.deriv]
  exact div_pos (sub_pos.mpr hd) hs

/-- The strict half-bound actually holds throughout the null, including
the remaining case b = τ = 0, where the value is one. -/
theorem treat_reduction_and_tau_monotonicity (hf : IsDensity f) (b : ℝ) (hs : 0 < s) :
    p_TREAT f b s 0 = 2 * F f (-|b| / s) ∧
    MonotoneOn (p_TREAT f b s) (Ici 0) ∧
    (StrictMonoOn (p_TREAT f b s) (Ici 0) ↔ b ≠ 0) ∧
    (∀ τ, p_TREAT f 0 s τ = 1) ∧
    ∀ τ, |b| ≤ τ → 1 / 2 < p_TREAT f b s τ := by
  have strict : StrictMonoOn (p_TREAT f b s) (Ici 0) ↔ b ≠ 0 := by
    refine ⟨fun h hb => ?_, treat_tau_strict hf hs⟩
    subst b
    have hlt := h (mem_Ici.mpr le_rfl) (mem_Ici.mpr zero_le_one) zero_lt_one
    simp only [treat_zero_effect hf, lt_self_iff_false] at hlt
  refine ⟨by simp [p_TREAT, two_mul], ?_, strict, treat_zero_effect hf s, ?_⟩
  · by_cases hb : b = 0
    · subst b
      intro x _ y _ _
      rw [treat_zero_effect hf, treat_zero_effect hf]
    · exact (strict.mpr hb).monotoneOn
  · intro t ht
    have h := hf.cdf_mono.monotone (div_nonneg (sub_nonneg.mpr ht) hs.le)
    rw [hf.cdf_half] at h
    exact h.trans_lt (lt_add_of_pos_right _ (hf.cdf_bounds _).1)

/-- Both CDF arguments increase in scale outside the null interval. -/
theorem treat_scale_strict (hf : IsDensity f) (hτ : 0 ≤ τ) (hb : τ < |b|) :
    StrictMonoOn (fun r => p_TREAT f b r τ) (Ioi 0) := by
  intro x hx y _ hxy
  have increase (z : ℝ) (hz : z < 0) : F f (z / x) < F f (z / y) := by
    apply hf.cdf_mono
    simpa only [neg_div, neg_lt_neg_iff] using
      div_lt_div_of_pos_left (neg_pos.mpr hz) (mem_Ioi.mp hx) hxy
  exact add_lt_add (increase _ (by linarith)) (increase _ (by linarith))

section Convolution

theorem normal_isDensity : IsDensity (gaussianPDFReal 0 1) := by
  refine ⟨?_, fun x => gaussianPDFReal_pos _ _ x one_ne_zero, ?_, ?_,
    integral_gaussianPDFReal_eq_one _ one_ne_zero⟩
  · unfold gaussianPDFReal
    fun_prop
  · intro x
    simp [gaussianPDFReal]
  · intro x hx y hy hxy
    simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
    exact mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr
      ((div_lt_div_iff_of_pos_right (by norm_num : (0 : ℝ) < 2)).mpr
        (neg_lt_neg ((sq_lt_sq₀ hx hy).mpr hxy)))) (by positivity)

/-- Conditional on u = U / ν, the two independent Gaussian variances add.
Here U has the chi-squared law with ν degrees of freedom. -/
def conditionalTreat (b s τ γ u : ℝ) : ℝ :=
  p_TREAT (gaussianPDFReal 0 1) b (√(s ^ 2 / u + γ ^ 2)) τ

def p_conv (b s τ ν γ : ℝ) : ℝ :=
  ∫ u, conditionalTreat b s τ γ u ∂gammaMeasure (ν / 2) (ν / 2)

theorem mixing_positive (k : ℝ) : ∀ᵐ u ∂gammaMeasure k k, 0 < u := by
  rw [ae_iff, show {u : ℝ | ¬0 < u} = Iic 0 by ext; simp,
    gammaMeasure, withDensity_apply _ measurableSet_Iic,
    ← setLIntegral_congr Iio_ae_eq_Iic]
  exact lintegral_gammaPDF_of_nonpos le_rfl

/-- Integrating against the probability law preserves strict inequalities
that hold almost everywhere. Domination by two suffices for both limits. -/
theorem convolution_properties {ν : ℝ} (hν : 0 < ν) (hs : 0 < s)
    (hτ : 0 ≤ τ) (hb : τ < |b|) :
    StrictMonoOn (p_conv b s τ ν) (Ici 0) ∧ Continuous (p_conv b s τ ν) ∧
      Tendsto (p_conv b s τ ν) atTop (𝓝 1) := by
  let μ := gammaMeasure (ν / 2) (ν / 2)
  have : IsProbabilityMeasure μ := isProbabilityMeasure_gammaMeasure (by positivity) (by positivity)
  have hpos : ∀ᵐ u ∂μ, 0 < u := mixing_positive _
  let g := conditionalTreat b s τ
  have hf := normal_isDensity
  have hF : Continuous (F (gaussianPDFReal 0 1)) :=
    continuous_iff_continuousAt.mpr fun x => (hf.cdf_deriv x).continuousAt
  have meas (γ : ℝ) : AEStronglyMeasurable (g γ) μ := by
    unfold g conditionalTreat p_TREAT
    exact Measurable.aestronglyMeasurable (by fun_prop)
  have bound (γ : ℝ) : ∀ᵐ u ∂μ, ‖g γ u‖ ≤ (2 : ℝ) := by
    apply Eventually.of_forall
    intro u
    have h (x : ℝ) : ‖F (gaussianPDFReal 0 1) x‖ ≤ 1 := by
      rw [Real.norm_eq_abs, abs_of_pos (hf.cdf_bounds x).1]
      exact (hf.cdf_bounds x).2.le
    unfold g conditionalTreat p_TREAT
    exact (norm_add_le _ _).trans ((add_le_add (h _) (h _)).trans (by norm_num))
  have int (γ : ℝ) : Integrable (g γ) μ :=
    (integrable_const (2 : ℝ)).mono' (meas γ) (bound γ)
  refine ⟨?_, continuous_of_dominated meas bound (integrable_const _) ?_, ?_⟩
  · intro x hx y hy hxy
    have lt : ∀ᵐ u ∂μ, g x u < g y u := by
      filter_upwards [hpos] with u hu
      apply treat_scale_strict hf hτ hb (mem_Ioi.mpr (by positivity))
        (mem_Ioi.mpr (by positivity))
      exact Real.sqrt_lt_sqrt (by positivity)
        (add_lt_add_right ((sq_lt_sq₀ hx hy).mpr hxy) _)
    have le : g x ≤ᵐ[μ] g y := lt.mono fun _ hu => hu.le
    refine lt_of_le_of_ne (integral_mono_ae (int x) (int y) le) fun he => ?_
    obtain ⟨u, hu, heq⟩ := (lt.and ((integral_eq_iff_of_ae_le (int x) (int y) le).mp he)).exists
    exact hu.ne heq
  · filter_upwards [hpos] with u hu
    have hn (x : ℝ) : √(s ^ 2 / u + x ^ 2) ≠ 0 := by positivity
    unfold conditionalTreat p_TREAT
    fun_prop (disch := exact hn)
  · have lim : ∀ᵐ u ∂μ, Tendsto (fun γ => g γ u) atTop (𝓝 1) := by
      apply Eventually.of_forall
      intro u
      have scale : Tendsto (fun γ : ℝ => √(s ^ 2 / u + γ ^ 2)) atTop atTop :=
        Real.tendsto_sqrt_atTop.comp
          (tendsto_atTop_add_const_left _ _ (tendsto_pow_atTop (by decide : 2 ≠ 0)))
      have term (c : ℝ) := hF.continuousAt.tendsto.comp (scale.const_div_atTop c)
      have sum := (term (τ - |b|)).add (term (-τ - |b|))
      rw [hf.cdf_half, show (1 : ℝ) / 2 + 1 / 2 = 1 by norm_num] at sum
      exact sum
    have h := tendsto_integral_filter_of_dominated_convergence (μ := μ) (F := g)
      (f := fun _ => (1 : ℝ)) (fun _ => 2) (Eventually.of_forall meas)
      (Eventually.of_forall bound) (integrable_const _) lim
    rw [integral_const, probReal_univ, one_smul] at h
    exact h

/-- Outside the composite null, each conditional Gaussian test increases
strictly with γ, giving a unique positive sensitivity breakpoint. -/
theorem treat_scale_convolution_strictMono_unique_gammaStar {ν : ℝ}
    (hf : IsDensity f) (hν : 0 < ν) (hs : 0 < s) (hτ : 0 ≤ τ) (hb : τ < |b|) :
    StrictMonoOn (fun r => p_TREAT f b r τ) (Ioi 0) ∧
    StrictMonoOn (p_conv b s τ ν) (Ici 0) ∧
    ∀ α ∈ Ioo (p_conv b s τ ν 0) 1,
      ∃! γ, γ ∈ Ioi 0 ∧ p_conv b s τ ν γ = α := by
  obtain ⟨mono, cont, lim⟩ := convolution_properties hν hs hτ hb
  refine ⟨treat_scale_strict hf hτ hb, mono, fun α hα => ?_⟩
  obtain ⟨r, hr, hrα⟩ := ((eventually_ge_atTop (0 : ℝ)).and
    (lim.eventually (lt_mem_nhds hα.2))).exists
  obtain ⟨γ, hγ, he⟩ := intermediate_value_Ioo hr cont.continuousOn ⟨hα.1, hrα⟩
  refine ⟨γ, ⟨hγ.1, he⟩, ?_⟩
  rintro y ⟨hy, hyα⟩
  exact mono.injOn (mem_Ici.mpr (mem_Ioi.mp hy).le) hγ.1.le (hyα.trans he.symm)

end Convolution

#print axioms IsTail.critical
#print axioms pScale_sd_strictMono_unique_gammaStar
#print axioms pScale_bounded_mono_unique_gammaStar
#print axioms IsDensity.integrable
#print axioms IsDensity.cdf_deriv
#print axioms IsDensity.cdf_mono
#print axioms IsDensity.cdf_symm
#print axioms IsDensity.cdf_half
#print axioms IsDensity.cdf_bounds
#print axioms studentDensity_isDensity
#print axioms studentTail_isTail
#print axioms treat_zero_effect
#print axioms treat_tau_strict
#print axioms treat_reduction_and_tau_monotonicity
#print axioms treat_scale_strict
#print axioms normal_isDensity
#print axioms mixing_positive
#print axioms convolution_properties
#print axioms treat_scale_convolution_strictMono_unique_gammaStar

end QuickMAFFS.ScaleMonotonicity

end
