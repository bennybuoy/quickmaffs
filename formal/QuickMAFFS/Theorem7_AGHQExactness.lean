import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Analysis.Convex.Continuous
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.MeasureTheory.Group.Integral
import Mathlib.MeasureTheory.Measure.Haar.NormedSpace
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Theorem 7. Curvature and adaptive Gauss–Hermite quadrature

The conditional logistic losses describe one non-detection before Gaussian averaging in
`nondetect` (native/quickmaffs_joint_multiomic.c). The pure case also occurs
in `det_miss_log_and_deriv` (native/quickmaffs_exact.cpp). Constants independent
of the latent coordinate are omitted from the objective.

For pure DPC (pi = 1), `marginalLoss` uses the exact Gaussian average with
predictor u = a + b * mu and scale s = b * sd. The finite rule needs separate
analysis. We give a sufficient bound on node shifts and a two-node counterexample
to unrestricted convexity. These results do not certify every native branch.

All changes of variables and quadrature identities use real arithmetic.
Polynomial exactness concerns the integrand under the moment functional.
Floating-point evaluation of nodes and weights is outside the scope of these proofs.
-/

namespace QuickMAFFS.AGHQ
noncomputable section

open Real Filter MeasureTheory

section Curvature

/-- Negative log probability of a non-detection with no asymptotic floor. -/
def pureLoss (a b x : ℝ) : ℝ := log (1 + exp (a + b * x))

def score (a b x : ℝ) : ℝ := exp (a + b * x) * b / (1 + exp (a + b * x))

theorem pureDerivatives (a b x : ℝ) :
    HasDerivAt (pureLoss a b) (score a b x) x ∧
    HasDerivAt (score a b) (b ^ 2 * exp (a + b * x) / (1 + exp (a + b * x)) ^ 2) x := by
  have he : HasDerivAt (fun t => exp (a + b * t)) (exp (a + b * x) * b) x := by
    simpa using (((hasDerivAt_id' x).const_mul b).const_add a).exp
  have hn : 1 + exp (a + b * x) ≠ 0 := by positivity
  refine ⟨(he.const_add 1).log hn, ?_⟩
  convert (he.mul_const b).fun_div (he.const_add 1) hn using 1
  · rfl
  · ring

/-- A nonzero slope gives strictly positive curvature at every input. -/
theorem pure_dpc_loss_strictConvex (a b : ℝ) (hb : b ≠ 0) :
    (∀ x, 0 < deriv (deriv (pureLoss a b)) x) ∧
    StrictConvexOn ℝ Set.univ (pureLoss a b) := by
  have hd : deriv (pureLoss a b) = score a b :=
    funext fun x => (pureDerivatives a b x).1.deriv
  have hpos : ∀ x, 0 < deriv (deriv (pureLoss a b)) x := by
    intro x
    rw [hd, (pureDerivatives a b x).2.deriv]
    positivity
  exact ⟨hpos, strictConvexOn_univ_of_deriv2_pos
    (continuous_iff_continuousAt.mpr fun x => (pureDerivatives a b x).1.continuousAt) hpos⟩

/-- With a positive floor the curvature changes sign. The stated tail bound
is sufficient since there (1 - p) exp(z)² > 1. -/
theorem dpc_floor_tail_nonconvex {p z : ℝ} (hp : p ∈ Set.Ioo (0 : ℝ) 1)
    (hz : log (1 / (1 - p)) < z) :
    deriv (deriv (fun x : ℝ => -log ((1 - p) + p / (1 + exp x)))) z < 0 := by
  have hc := sub_pos.mpr hp.2
  have hE := exp_pos z
  have ht := (div_lt_iff₀ hc).mp ((log_lt_iff_lt_exp (by positivity)).mp hz)
  have h1 : 1 < exp z := lt_of_lt_of_le ht (mul_le_of_le_one_right hE.le (by linarith [hp.1]))
  have h2 : 1 < (1 - p) * exp z ^ 2 := by
    rw [sq, ← mul_assoc, mul_comm (1 - p)]
    exact one_lt_mul_of_lt_of_le ht h1.le
  have hl : (fun x : ℝ => -log ((1 - p) + p / (1 + exp x))) =
      fun x => pureLoss 0 1 x - pureLoss (log (1 - p)) 1 x := by
    funext x
    simp only [pureLoss, one_mul, zero_add, exp_add, exp_log hc]
    rw [show (1 - p) + p / (1 + exp x) = (1 + (1 - p) * exp x) / (1 + exp x) by
      field_simp
      ring, log_div (by positivity) (by positivity)]
    ring
  have hd : deriv (fun x => pureLoss 0 1 x - pureLoss (log (1 - p)) 1 x) =
      fun x => score 0 1 x - score (log (1 - p)) 1 x :=
    funext fun x => ((pureDerivatives 0 1 x).1.fun_sub
      (pureDerivatives (log (1 - p)) 1 x).1).deriv
  rw [hl, hd, ((pureDerivatives 0 1 z).2.fun_sub
    (pureDerivatives (log (1 - p)) 1 z).2).deriv]
  simp only [one_pow, one_mul, zero_add, exp_add, exp_log hc, sub_neg]
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  linarith only [mul_pos (mul_pos hp.1 hE) (sub_pos.mpr h2)]

#print axioms pureDerivatives
#print axioms pure_dpc_loss_strictConvex
#print axioms dpc_floor_tail_nonconvex

section Mode

variable {n m : ℕ} (σ : ℝ) (μ c y : Fin n → ℝ) (ν d a b : Fin m → ℝ)

/-- Affine predictors for the observed and undetected rows may have
different loadings. The standard normal prior contributes unit curvature. -/
def pureObjective (u : ℝ) : ℝ :=
  u ^ 2 / 2 + (∑ i, (μ i + c i * u - y i) ^ 2 / (2 * σ ^ 2)) +
    ∑ j, pureLoss (a j) (b j) (ν j + d j * u)

/-- The Gaussian scale is positive. No nonzero loading or minimum row count
is needed for existence and uniqueness of the mode. The prior bounds the
integrand by an integrable Gaussian. -/
theorem pure_dpc_objective_mode (hσ : 0 < σ) :
    let f := pureObjective σ μ c y ν d a b
    (∀ u, 1 ≤ deriv (deriv f) u) ∧ StrictConvexOn ℝ Set.univ f ∧
    Tendsto f (cocompact ℝ) atTop ∧ Integrable (fun u => 1 / √(2 * π) * exp (-f u)) ∧
    (∃! v : ℝ, ∀ u : ℝ, f v ≤ f u) ∧
    (∀ v, (∀ u, f v ≤ f u) → deriv f v = 0) := by
  intro f
  let A j := a j + b j * ν j
  let B j := b j * d j
  let g (i : Fin n) (u : ℝ) := (μ i + c i * u - y i) ^ 2 / (2 * σ ^ 2)
  let g' (i : Fin n) (u : ℝ) := (μ i + c i * u - y i) * c i / σ ^ 2
  have hg (i : Fin n) (u : ℝ) : HasDerivAt (g i) (g' i u) u := by
    have h := (((hasDerivAt_id' u).const_mul (c i)).const_add (μ i)).sub_const (y i)
    convert (h.fun_pow 2).div_const (2 * σ ^ 2) using 1
    dsimp [g']
    ring
  have hg' (i : Fin n) (u : ℝ) : HasDerivAt (g' i) (c i ^ 2 / σ ^ 2) u := by
    have h := (((hasDerivAt_id' u).const_mul (c i)).const_add (μ i)).sub_const (y i)
    simpa only [g', sq (c i), mul_one] using (h.mul_const (c i)).div_const (σ ^ 2)
  let f' (u : ℝ) := u + (∑ i, g' i u) + ∑ j, score (A j) (B j) u
  have hf (u : ℝ) : HasDerivAt f (f' u) u := by
    have prior : HasDerivAt (fun x : ℝ => x ^ 2 / 2) u u := by
      convert ((hasDerivAt_id' u).fun_pow 2).div_const 2 using 1
      norm_num
    have hnd (j : Fin m) :
        (fun x => pureLoss (a j) (b j) (ν j + d j * x)) = pureLoss (A j) (B j) := by
      funext x
      simp only [pureLoss, A, B]
      ring_nf
    change HasDerivAt (fun x => x ^ 2 / 2 + (∑ i, g i x) +
      ∑ j, pureLoss (a j) (b j) (ν j + d j * x)) (f' u) u
    exact (prior.fun_add (HasDerivAt.fun_sum fun i _ => hg i u)).fun_add
      (HasDerivAt.fun_sum (A := fun j x => pureLoss (a j) (b j) (ν j + d j * x))
        fun j _ => (hnd j).symm ▸ (pureDerivatives (A j) (B j) u).1)
  have hcurv (u : ℝ) : 1 ≤ deriv (deriv f) u := by
    have h := ((hasDerivAt_id' u).fun_add
      (HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hg' i u)).fun_add
      (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (pureDerivatives (A j) (B j) u).2)
    rw [show deriv f = f' from funext fun x => (hf x).deriv, h.deriv]
    exact le_add_of_le_of_nonneg (le_add_of_nonneg_right
      (Finset.sum_nonneg fun i _ => by positivity)) (Finset.sum_nonneg fun j _ => by positivity)
  have hcont : Continuous f := continuous_iff_continuousAt.mpr fun u => (hf u).continuousAt
  have hconv := strictConvexOn_univ_of_deriv2_pos hcont fun u => zero_lt_one.trans_le (hcurv u)
  have hbound (u : ℝ) : u ^ 2 / 2 ≤ f u := by
    unfold f pureObjective
    exact le_add_of_le_of_nonneg (le_add_of_nonneg_right
      (Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (mul_nonneg
        (by norm_num) (pow_nonneg hσ.le 2))))
      (Finset.sum_nonneg fun j _ => log_nonneg (le_add_of_nonneg_right (exp_pos _).le))
  have hlim : Tendsto f (cocompact ℝ) atTop := by
    have hnorm : Tendsto (fun x : ℝ => ‖x‖ ^ 2 / 2) (cocompact ℝ) atTop :=
      ((tendsto_pow_atTop (by decide : 2 ≠ 0)).comp tendsto_norm_cocompact_atTop).atTop_div_const
        (by norm_num)
    exact tendsto_atTop_mono (fun u => by simpa only [Real.norm_eq_abs, sq_abs] using hbound u)
      hnorm
  have hint : Integrable (fun u => exp (-f u)) := by
    refine (integrable_exp_neg_mul_sq (by norm_num : (0 : ℝ) < 1 / 2)).mono_nonneg
      (Real.continuous_exp.comp hcont.neg).aestronglyMeasurable
      (Eventually.of_forall fun _ => (exp_pos _).le) ?_
    refine Eventually.of_forall fun u => exp_le_exp.mpr ?_
    linarith only [hbound u]
  obtain ⟨v, hv⟩ := hcont.exists_forall_le hlim
  refine ⟨hcurv, hconv, hlim, hint.const_mul _, ⟨v, hv, fun w hw => ?_⟩, fun w hw => ?_⟩
  · exact hconv.eq_of_isMinOn (isMinOn_univ_iff.mpr hw) (isMinOn_univ_iff.mpr hv)
      (Set.mem_univ _) (Set.mem_univ _)
  · exact IsLocalMin.deriv_eq_zero (Eventually.of_forall hw)

#print axioms pure_dpc_objective_mode

end Mode
end Curvature

section Marginal

open ProbabilityTheory

private def kernel (s u z : ℝ) : ℝ :=
  gaussianPDFReal 0 1 z * (1 / (1 + exp (u + s * z)))

/-- Gaussian-averaged probability of a pure DPC non-detection. -/
def marginalProb (s u : ℝ) : ℝ := ∫ z, kernel s u z

/-- Negative log of the averaged non-detection probability. -/
def marginalLoss (s u : ℝ) : ℝ := -log (marginalProb s u)

private def detect (x : ℝ) : ℝ := 1 - 1 / (1 + exp x)

private lemma detect_bounds (x : ℝ) : detect x ∈ Set.Icc (0 : ℝ) 1 := by
  unfold detect
  exact ⟨sub_nonneg.mpr (div_le_self zero_le_one (by simp [(exp_pos x).le])),
    sub_le_self _ (by positivity)⟩

private lemma kernel_continuous (s u : ℝ) : Continuous (kernel s u) := by
  unfold kernel gaussianPDFReal
  fun_prop (disch := intro x; positivity)

private lemma kernel_pos (s u z : ℝ) : 0 < kernel s u z :=
  mul_pos (gaussianPDFReal_pos _ _ _ one_ne_zero) (by positivity)

private lemma kernel_le (s u z : ℝ) : kernel s u z ≤ gaussianPDFReal 0 1 z :=
  mul_le_of_le_one_right (gaussianPDFReal_nonneg _ _ _) (sub_nonneg.mp (detect_bounds _).1)

private lemma kernel_int (s u : ℝ) : Integrable (kernel s u) :=
  (integrable_gaussianPDFReal 0 1).mono_nonneg (kernel_continuous s u).aestronglyMeasurable
    (Eventually.of_forall fun z => (kernel_pos s u z).le) (Eventually.of_forall (kernel_le s u))

/-- Completing the square moves the Gaussian mean to a. The prefactor
is the integral of the tilted density since the shifted density has mass one. -/
private lemma gaussian_exp_tilt (a b z : ℝ) :
    gaussianPDFReal 0 1 z * exp (b + a * z) =
      exp (b + a ^ 2 / 2) * gaussianPDFReal a 1 z := by
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  rw [mul_assoc, mul_left_comm (exp _), ← exp_add, ← exp_add]
  ring_nf

/-- Reflecting and translating by z ↦ -s - z gives the exact exponential
tilt used by `nondetect_impl` in `quickmaffs_joint_multiomic.c`. -/
theorem marginalProb_exp_tilt (s u : ℝ) :
    marginalProb s u = exp (s ^ 2 / 2 - u) * marginalProb s (s ^ 2 - u) := by
  unfold marginalProb
  rw [← integral_sub_left_eq_self (kernel s (s ^ 2 - u)) volume (-s), ← integral_const_mul]
  refine integral_congr_ae (Eventually.of_forall fun z => ?_)
  have hreflect : gaussianPDFReal 0 1 (-s - z) = gaussianPDFReal (-s) 1 z := by
    simp only [gaussianPDFReal, sub_zero, sub_sq_comm (-s) z]
  dsimp only [kernel]
  rw [hreflect, ← mul_assoc, show s ^ 2 / 2 - u = -u + (-s) ^ 2 / 2 by ring,
    ← gaussian_exp_tilt, show s ^ 2 - u + s * (-s - z) = -(u + s * z) by ring,
    show -u + -s * z = -(u + s * z) by ring, exp_neg]
  field_simp
  rw [add_comm (exp _)]

private lemma detect_le_exp (x : ℝ) {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    detect x ≤ exp (t * x) := by
  rcases le_total 0 x with hx | hx
  · exact (detect_bounds x).2.trans (one_le_exp (mul_nonneg ht.1 hx))
  · have he : detect x = exp x / (1 + exp x) := by
      unfold detect
      field_simp
      ring
    rw [he]
    exact (div_le_self (exp_pos x).le (le_add_of_nonneg_right (exp_pos x).le)).trans
      (exp_le_exp.mpr (le_mul_of_le_one_left hx ht.2))

/-- Integrate the exponential bound on detection against the standard normal.
The shifted Gaussian contributes exactly one for every tilt in [0, 1]. -/
theorem one_sub_marginalProb_le_exp_chernoff (s v : ℝ) {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) 1) :
    1 - marginalProb s v ≤ exp (t * v + (t * s) ^ 2 / 2) := by
  calc
    _ = ∫ z, gaussianPDFReal 0 1 z - kernel s v z := by
      rw [integral_sub (integrable_gaussianPDFReal 0 1) (kernel_int s v),
        integral_gaussianPDFReal_eq_one 0 one_ne_zero, marginalProb]
    _ ≤ ∫ z, exp (t * v + (t * s) ^ 2 / 2) * gaussianPDFReal (t * s) 1 z := by
      apply integral_mono ((integrable_gaussianPDFReal 0 1).sub (kernel_int s v))
        ((integrable_gaussianPDFReal (t * s) 1).const_mul _)
      intro z
      simp only [Pi.sub_apply, kernel, ← gaussian_exp_tilt]
      simpa only [detect, mul_sub, mul_one, mul_add, mul_assoc] using
        mul_le_mul_of_nonneg_left (detect_le_exp (v + s * z) ht) (gaussianPDFReal_nonneg 0 1 z)
    _ = _ := by
      rw [integral_const_mul, integral_gaussianPDFReal_eq_one _ one_ne_zero, mul_one]

/-- Use the interior saddle t = -v / s² when -s² < v < 0 and the endpoint
t = 1 when v ≤ -s², matching the two tail branches of `nondetect_impl`. -/
theorem one_sub_marginalProb_saddle_bound (s v : ℝ) :
    (-s ^ 2 < v ∧ v < 0 → 1 - marginalProb s v ≤ exp (-(v ^ 2 / (2 * s ^ 2)))) ∧
    (v ≤ -s ^ 2 → 1 - marginalProb s v ≤ exp (v + s ^ 2 / 2)) := by
  constructor
  · rintro ⟨hlo, hhi⟩
    have hs : 0 < s ^ 2 := by linarith
    have ht : -v / s ^ 2 ∈ Set.Icc (0 : ℝ) 1 :=
      ⟨div_nonneg (neg_nonneg.mpr hhi.le) hs.le, (div_le_one hs).mpr (by linarith)⟩
    have h : -v / s ^ 2 * v + (-v / s ^ 2 * s) ^ 2 / 2 = -(v ^ 2 / (2 * s ^ 2)) := by
      have hs0 : s ≠ 0 := sq_pos_iff.mp hs
      field_simp
      ring
    rw [← h]
    exact one_sub_marginalProb_le_exp_chernoff s v ht
  · intro _
    simpa only [one_mul] using
      one_sub_marginalProb_le_exp_chernoff s v (t := 1) ⟨zero_le_one, le_rfl⟩

#print axioms marginalProb_exp_tilt
#print axioms one_sub_marginalProb_le_exp_chernoff
#print axioms one_sub_marginalProb_saddle_bound

private lemma mass_pos (s u : ℝ) : 0 < ∫ z, kernel s u z :=
  integral_pos_of_integrable_nonneg_ne_zero (kernel_continuous s u) (kernel_int s u)
    (fun z => (kernel_pos s u z).le) (kernel_pos s u 0).ne'

private lemma marginalLoss_nonneg (s u : ℝ) : 0 ≤ marginalLoss s u := by
  apply neg_nonneg.mpr
  refine log_nonpos (mass_pos s u).le ?_
  exact (integral_mono (kernel_int s u) (integrable_gaussianPDFReal 0 1)
    (kernel_le s u)).trans_eq (integral_gaussianPDFReal_eq_one 0 one_ne_zero)

private lemma node_derivs (w v u : ℝ) :
    let t := fun x => w / (1 + exp (x + v))
    let p := fun x => detect (x + v)
    HasDerivAt t (-(t u * p u)) u ∧
    HasDerivAt (fun x => t x * p x) (t u * p u * (1 - 2 * p u)) u := by
  intro t p
  have he := (((hasDerivAt_id' u).add_const v).exp.const_add 1).fun_inv (by positivity)
  have ht : HasDerivAt t (-(t u * p u)) u := by
    simp only [t, p, detect, div_eq_mul_inv]
    convert he.const_mul w using 1
    field_simp
    ring
  have hp : HasDerivAt p (p u * (1 - p u)) u := by
    simp only [p, detect, one_div]
    convert he.const_sub 1 using 1
    field_simp
    ring
  refine ⟨ht, ?_⟩
  convert ht.fun_mul hp using 1
  ring

private lemma kernel_deriv (s u z : ℝ) :
    HasDerivAt (fun x => kernel s x z) (-(kernel s u z * detect (u + s * z))) u := by
  simpa only [kernel, ← mul_div_assoc, mul_one] using
    (node_derivs (gaussianPDFReal 0 1 z) (s * z) u).1

/-- The score is a conditional mean. Both the probability integrand and the
absolute value of its derivative are bounded by the standard normal density. -/
private lemma marginal_deriv (s u : ℝ) :
    Integrable (fun z => kernel s u z * detect (u + s * z)) ∧
    HasDerivAt (marginalLoss s)
      ((∫ z, kernel s u z * detect (u + s * z)) / ∫ z, kernel s u z) u := by
  have hc : Continuous detect := by unfold detect; fun_prop (disch := intro x; positivity)
  obtain ⟨hi, hd⟩ := hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (F := kernel s) (F' := fun x z => -(kernel s x z * detect (x + s * z)))
    (x₀ := u) (s := Set.univ) (Filter.univ_mem)
    (Eventually.of_forall fun x => (kernel_continuous s x).aestronglyMeasurable)
    (kernel_int s u)
    (((kernel_continuous s u).mul (hc.comp (show Continuous (fun z => u + s * z)
      by fun_prop))).neg.aestronglyMeasurable)
    (Eventually.of_forall fun z x _ => by
      rw [norm_neg, Real.norm_eq_abs, abs_of_nonneg
        (mul_nonneg (kernel_pos s x z).le (detect_bounds _).1)]
      exact (mul_le_of_le_one_right (kernel_pos s x z).le
        (detect_bounds _).2).trans (kernel_le s x z))
    (integrable_gaussianPDFReal 0 1)
    (Eventually.of_forall fun z x _ => kernel_deriv s x z)
  rw [integral_neg] at hd
  refine ⟨by simpa using hi.neg, ?_⟩
  simpa only [neg_div, neg_neg] using! (hd.log (mass_pos s u).ne').fun_neg

/-- Comparing two normalised means by integrating the cross-product inequality
twice. Both variables use the same measure, so no change of integration order
or integrability assumption on a quotient is needed. -/
private lemma mean_le_of_cross {f g h : ℝ → ℝ}
    (hf : Integrable f) (hg : Integrable g)
    (hfh : Integrable fun z => f z * h z) (hgh : Integrable fun z => g z * h z)
    (hf0 : 0 < ∫ z, f z) (hg0 : 0 < ∫ z, g z)
    (hh : Monotone h) (hc : ∀ z w, z ≤ w → g z * f w ≤ f z * g w) :
    (∫ z, f z * h z) / (∫ z, f z) ≤ (∫ z, g z * h z) / (∫ z, g z) := by
  have inner (z : ℝ) :
      g z * (∫ w, f w * h w) - g z * h z * (∫ w, f w) ≤
      f z * (∫ w, g w * h w) - f z * h z * (∫ w, g w) := by
    simp only [← integral_const_mul]
    rw [← integral_sub (hfh.const_mul _) (hf.const_mul _),
      ← integral_sub (hgh.const_mul _) (hg.const_mul _)]
    apply integral_mono ((hfh.const_mul _).sub (hf.const_mul _))
      ((hgh.const_mul _).sub (hg.const_mul _))
    intro w
    simp only [Pi.sub_apply]
    rcases le_total z w with hzw | hwz
    · linarith only [mul_nonneg (sub_nonneg.mpr (hc z w hzw)) (sub_nonneg.mpr (hh hzw))]
    · linarith only [mul_nonneg (sub_nonneg.mpr (hc w z hwz)) (sub_nonneg.mpr (hh hwz))]
  have hi := integral_mono
    ((hg.mul_const _).sub (hgh.mul_const _)) ((hf.mul_const _).sub (hfh.mul_const _)) inner
  simp only [Pi.sub_apply] at hi
  rw [integral_sub (hg.mul_const _) (hgh.mul_const _),
    integral_sub (hf.mul_const _) (hfh.mul_const _)] at hi
  simp only [integral_mul_const] at hi
  rw [div_le_div_iff₀ hf0 hg0]
  linarith only [hi]

/-- Centring the logistic factor makes the detection function independent
of the location. The Gaussian likelihood ratio increases with the coordinate. -/
private lemma kernel_shift {s : ℝ} (hs : 0 < s) (u z : ℝ) :
    kernel s u (-(u / s) + z) = gaussianPDFReal (u / s) 1 z * (1 / (1 + exp (s * z))) := by
  unfold kernel
  rw [show u + s * (-(u / s) + z) = s * z by field_simp; ring,
    add_comm (-(u / s)), ← sub_eq_add_neg, gaussianPDFReal_sub, zero_add]

private lemma gaussian_cross {x y z w : ℝ} (hxy : x ≤ y) (hzw : z ≤ w) :
    gaussianPDFReal y 1 z * gaussianPDFReal x 1 w ≤
      gaussianPDFReal x 1 z * gaussianPDFReal y 1 w := by
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one]
  conv_lhs => rw [mul_mul_mul_comm, ← exp_add]
  conv_rhs => rw [mul_mul_mul_comm, ← exp_add]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply exp_le_exp.mpr
  linarith only [mul_nonneg (sub_nonneg.mpr hxy) (sub_nonneg.mpr hzw)]

/-- The exact Gaussian-averaged pure non-detection loss is convex. Translation
by u/s leaves the same increasing score function under both tilted densities. -/
theorem marginal_dpc_loss_convex {s : ℝ} (hs : 0 < s) :
    ConvexOn ℝ Set.univ (marginalLoss s) := by
  apply Monotone.convexOn_univ_of_deriv (fun u => (marginal_deriv s u).2.differentiableAt)
  intro x y hxy
  rw [(marginal_deriv s x).2.deriv, (marginal_deriv s y).2.deriv]
  let f (u z : ℝ) := kernel s u (-(u / s) + z)
  let h (z : ℝ) := detect (s * z)
  have he (u : ℝ) : (fun z => f u z * h z) =
      fun z => kernel s u (-(u / s) + z) * detect (u + s * (-(u / s) + z)) := by
    funext z
    rw [show u + s * (-(u / s) + z) = s * z by field_simp; ring]
  have hi (u : ℝ) : Integrable (fun z => f u z * h z) := by
    rw [he]
    exact (marginal_deriv s u).1.comp_add_left _
  have hp (u : ℝ) : 0 < ∫ z, f u z := by
    unfold f
    rw [integral_add_left_eq_self (kernel s u)]
    exact mass_pos s u
  have hm : Monotone h := by
    intro z w hzw
    apply sub_le_sub_left
    exact one_div_le_one_div_of_le (by positivity)
      (add_le_add_right (exp_le_exp.mpr (mul_le_mul_of_nonneg_left hzw hs.le)) _)
  have hc (z w : ℝ) (hzw : z ≤ w) : f y z * f x w ≤ f x z * f y w := by
    simp only [f, kernel_shift hs]
    rw [mul_mul_mul_comm, mul_mul_mul_comm (gaussianPDFReal (x / s) 1 z)]
    exact mul_le_mul_of_nonneg_right
      (gaussian_cross (div_le_div_of_nonneg_right hxy hs.le) hzw) (by positivity)
  have H := mean_le_of_cross ((kernel_int s x).comp_add_left (-(x / s)))
    ((kernel_int s y).comp_add_left (-(y / s))) (hi x) (hi y) (hp x) (hp y) hm hc
  change (∫ z, f x z * h z) / (∫ z, f x z) ≤ (∫ z, f y z * h z) / (∫ z, f y z) at H
  rw [he, he] at H
  unfold f at H
  simpa only [integral_add_left_eq_self (kernel s _),
    integral_add_left_eq_self (fun z => kernel s x z * detect (x + s * z)),
    integral_add_left_eq_self (fun z => kernel s y z * detect (y + s * z))] using H

#print axioms marginal_dpc_loss_convex

variable {n m : ℕ} {σ : ℝ} (μ c y : Fin n → ℝ) (a b : Fin m → ℝ)

/-- Each non-detection has its own affine predictor and marginal loss.
The first two terms are the prior and the observed Gaussian rows. -/
def marginalObjective (σ : ℝ) (μ c y : Fin n → ℝ) (a b : Fin m → ℝ)
    (loss : Fin m → ℝ → ℝ) (u : ℝ) : ℝ :=
  u ^ 2 / 2 + (∑ i, (μ i + c i * u - y i) ^ 2 / (2 * σ ^ 2)) +
    ∑ j, loss j (a j + b j * u)

private theorem objective_mode_of_convex (hσ : 0 < σ) (loss : Fin m → ℝ → ℝ)
    (hc : ∀ j, ConvexOn ℝ Set.univ (loss j)) (hn : ∀ j u, 0 ≤ loss j u) :
    let f := marginalObjective σ μ c y a b loss
    StrictConvexOn ℝ Set.univ f ∧ Tendsto f (cocompact ℝ) atTop ∧
    (∃! v : ℝ, ∀ u : ℝ, f v ≤ f u) := by
  intro f
  let base (u : ℝ) := u ^ 2 / 2 + ∑ i, (μ i + c i * u - y i) ^ 2 / (2 * σ ^ 2)
  let rows (u : ℝ) := ∑ j, loss j (a j + b j * u)
  -- Reuse the Gaussian-only case of the conditional mode theorem.
  have hb : StrictConvexOn ℝ Set.univ base ∧ Tendsto base (cocompact ℝ) atTop := by
    obtain ⟨_, h, ht, _⟩ := pure_dpc_objective_mode σ μ c y (m := 0) 0 0 0 0 hσ
    have heq : pureObjective σ μ c y (m := 0) 0 0 0 0 = base := by
      funext u
      simp [pureObjective, base]
    rw [← heq]
    exact ⟨h, ht⟩
  have hr : ConvexOn ℝ Set.univ rows := by
    refine ⟨convex_univ, ?_⟩
    intro x _ y _ r t hr ht hrt
    simp only [rows, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    have H := (hc j).2 (Set.mem_univ (a j + b j * x)) (Set.mem_univ (a j + b j * y))
      hr ht hrt
    simp only [smul_eq_mul] at H
    rw [show a j + b j * (r * x + t * y) =
        r * (a j + b j * x) + t * (a j + b j * y) by
      linarith only [congrArg (fun z => z * a j) hrt]]
    exact H
  have hf : StrictConvexOn ℝ Set.univ f := hb.1.add_convexOn hr
  have ht : Tendsto f (cocompact ℝ) atTop :=
    tendsto_atTop_mono (fun u => le_add_of_nonneg_right
      (Finset.sum_nonneg fun j _ => hn j (a j + b j * u))) hb.2
  have hcont : Continuous f := continuousOn_univ.mp (hf.convexOn.continuousOn isOpen_univ)
  obtain ⟨v, hv⟩ := hcont.exists_forall_le ht
  exact ⟨hf, ht, v, hv, fun w hw => hf.eq_of_isMinOn (isMinOn_univ_iff.mpr hw)
    (isMinOn_univ_iff.mpr hv) (Set.mem_univ _) (Set.mem_univ _)⟩

/-- Arbitrarily many Gaussian-averaged pure DPC rows with positive scales
and unrestricted loadings preserve the unique global mode. -/
theorem marginal_dpc_objective_mode (hσ : 0 < σ) (s : Fin m → ℝ) (hs : ∀ j, 0 < s j) :
    let f := marginalObjective σ μ c y a b (fun j => marginalLoss (s j))
    StrictConvexOn ℝ Set.univ f ∧ Tendsto f (cocompact ℝ) atTop ∧
    (∃! v : ℝ, ∀ u : ℝ, f v ≤ f u) :=
  objective_mode_of_convex μ c y a b hσ _ (fun j => marginal_dpc_loss_convex (hs j))
    (fun j => marginalLoss_nonneg (s j))

#print axioms marginal_dpc_objective_mode

section FiniteRule

variable {Q : ℕ} (w z : Fin Q → ℝ)

/-- A discrete rule averages probabilities before taking the negative log. -/
def quadratureLoss (s u : ℝ) : ℝ :=
  -log (∑ q, w q / (1 + exp (u + s * z q)))

/-- Positive weights alone do not suffice. The two-node standard normal
Gauss–Hermite rule at scale log 16 violates convexity between -log 4 and 0. -/
theorem two_node_dpc_not_convex :
    ¬ ConvexOn ℝ Set.univ (quadratureLoss (fun _ : Fin 2 => 1 / 2) ![-1, 1] (log 16)) := by
  intro hc
  have h := hc.2 (Set.mem_univ (-log 2 - log 2)) (Set.mem_univ 0)
    (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
  simp only [smul_eq_mul] at h
  rw [show 1 / 2 * (-log 2 - log 2) + 1 / 2 * 0 = -log 2 by ring] at h
  norm_num [quadratureLoss, Fin.sum_univ_two, sub_eq_add_neg, exp_add, exp_neg,
    exp_log (by norm_num : (0 : ℝ) < 2), exp_log (by norm_num : (0 : ℝ) < 16)] at h
  have hlt : log ((107 : ℝ) / 198 * (107 / 198)) < log (77 / 130 * (1 / 2)) :=
    log_lt_log (by norm_num) (by norm_num)
  rw [log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num)] at hlt
  linarith

#print axioms two_node_dpc_not_convex

/-- A sufficient spread bound. If the odds multiplier at a node is r with
(r - 1)² ≤ 4r, its squared deviation in detection probability from the
central prediction is at most its own Bernoulli variance. -/
private lemma detect_deviation (u v : ℝ) (hv : (exp v - 1) ^ 2 ≤ 4 * exp v) :
    (detect (u + v) - detect u) ^ 2 ≤ detect (u + v) * (1 - detect (u + v)) := by
  have h : exp u * (exp v - 1) ^ 2 ≤ exp v * (1 + exp u) ^ 2 := by
    linarith only [mul_le_mul_of_nonneg_left hv (exp_pos u).le,
      mul_nonneg (exp_pos v).le (sq_nonneg (1 - exp u))]
  unfold detect
  rw [exp_add]
  field_simp
  linarith only [mul_le_mul_of_nonneg_left h (exp_pos u).le]

/-- Complete the square about a common reference probability r. In the
native notation P is the averaged probability, D = -P′ and E = D′. -/
private lemma curvature_bound (t p : Fin Q → ℝ) (r : ℝ)
    (ht : ∀ q, 0 ≤ t q) (hp : ∀ q, (p q - r) ^ 2 ≤ p q * (1 - p q)) :
    let P := ∑ q, t q
    let D := ∑ q, t q * p q
    let E := ∑ q, t q * p q * (1 - 2 * p q)
    0 ≤ E * P - D * (-D) := by
  intro P D E
  have h : 0 ≤ E + 2 * r * D - r ^ 2 * P := by
    simp only [E, P, D, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_nonneg
    intro q _
    linarith only [mul_le_mul_of_nonneg_left (hp q) (ht q)]
  have hP : 0 ≤ P := Finset.sum_nonneg fun q _ => ht q
  linarith only [mul_nonneg h hP, sq_nonneg (D - r * P)]

/-- Convexity for a nonempty positive-weight rule with bounded node shifts.
The bound is sufficient and is independent of the weights and predictor. -/
theorem quadrature_dpc_loss_convex [NeZero Q] (hw : ∀ q, 0 < w q) (s : ℝ)
    (hz : ∀ q, (exp (s * z q) - 1) ^ 2 ≤ 4 * exp (s * z q)) :
    ConvexOn ℝ Set.univ (quadratureLoss w z s) := by
  let t (q : Fin Q) (u : ℝ) := w q / (1 + exp (u + s * z q))
  let p (q : Fin Q) (u : ℝ) := detect (u + s * z q)
  let P (u : ℝ) := ∑ q, t q u
  let D (u : ℝ) := ∑ q, t q u * p q u
  let E (u : ℝ) := ∑ q, t q u * p q u * (1 - 2 * p q u)
  have ht (q : Fin Q) (u : ℝ) : 0 < t q u := div_pos (hw q) (by positivity)
  have hP (u : ℝ) : 0 < P u := Finset.sum_pos (fun q _ => ht q u) Finset.univ_nonempty
  have hP' (u : ℝ) : HasDerivAt P (-D u) u := by
    unfold D
    rw [← Finset.sum_neg_distrib]
    exact HasDerivAt.fun_sum (A := t) fun q _ => (node_derivs (w q) (s * z q) u).1
  have hD' (u : ℝ) : HasDerivAt D (E u) u :=
    HasDerivAt.fun_sum (A := fun q x => t q x * p q x) fun q _ =>
      (node_derivs (w q) (s * z q) u).2
  have hL (u : ℝ) : HasDerivAt (quadratureLoss w z s) (D u / P u) u := by
    simpa only [neg_div, neg_neg] using! ((hP' u).log (hP u).ne').fun_neg
  have hL' : deriv (quadratureLoss w z s) = fun u => D u / P u :=
    funext fun u => (hL u).deriv
  have hL'' (u : ℝ) := (hD' u).fun_div (hP' u) (hP u).ne'
  apply convexOn_univ_of_deriv2_nonneg (fun u => (hL u).differentiableAt)
  · rw [hL']
    exact fun u => (hL'' u).differentiableAt
  · intro u
    change 0 ≤ deriv (deriv (quadratureLoss w z s)) u
    rw [hL', (hL'' u).deriv]
    exact div_nonneg (curvature_bound (fun q => t q u) (fun q => p q u) (detect u)
      (fun q => (ht q u).le) (fun q => detect_deviation u _ (hz q))) (sq_nonneg _)

#print axioms quadrature_dpc_loss_convex

/-- A normalised rule satisfying the spread bound for each row gives a
strictly convex, coercive objective with a unique global minimiser. -/
theorem quadrature_dpc_objective_mode [NeZero Q] (hσ : 0 < σ)
    (hw : ∀ q, 0 < w q) (hw1 : ∑ q, w q = 1) (s : Fin m → ℝ)
    (hz : ∀ j q, (exp (s j * z q) - 1) ^ 2 ≤ 4 * exp (s j * z q)) :
    let f := marginalObjective σ μ c y a b (fun j => quadratureLoss w z (s j))
    StrictConvexOn ℝ Set.univ f ∧ Tendsto f (cocompact ℝ) atTop ∧
    (∃! v : ℝ, ∀ u : ℝ, f v ≤ f u) := by
  refine objective_mode_of_convex μ c y a b hσ _
    (fun j => quadrature_dpc_loss_convex w z hw (s j) (hz j)) ?_
  intro j u
  unfold quadratureLoss
  apply neg_nonneg.mpr
  apply log_nonpos (Finset.sum_nonneg fun q _ => div_nonneg (hw q).le (by positivity))
  exact (Finset.sum_le_sum fun q _ => div_le_self (hw q).le
    (le_add_of_nonneg_right (exp_pos _).le)).trans_eq hw1

#print axioms quadrature_dpc_objective_mode

/-- At the smaller scale log 2 the same two distinct nodes satisfy the bound. -/
theorem two_node_dpc_convex :
    ConvexOn ℝ Set.univ (quadratureLoss (fun _ : Fin 2 => 1 / 2) ![-1, 1] (log 2)) := by
  apply quadrature_dpc_loss_convex _ _ (by intro q; norm_num)
  norm_num [Fin.forall_fin_two, exp_neg, exp_log (by norm_num : (0 : ℝ) < 2)]

#print axioms two_node_dpc_convex

end FiniteRule

end Marginal

section Whiten

/-- Translation followed by scaling, with the Jacobian on the transformed side. -/
theorem integral_affine (g : ℝ → ℝ) (m : ℝ) {s : ℝ} (hs : 0 < s) :
    (∫ x, g x) = s⁻¹ * ∫ z, g (m + s⁻¹ * z) := by
  rw [Measure.integral_comp_mul_left (fun x => g (m + x)) s⁻¹, inv_inv, abs_of_pos hs,
    smul_eq_mul, integral_add_left_eq_self, inv_mul_cancel_left₀ hs.ne']

/-- The Gaussian factor cancels the quadratic part added to the residual. -/
theorem residual_cancel (k m v t : ℝ) {s : ℝ} (hs : 0 < s) :
    exp (-m - log s) * (k * exp (-t) * exp (t - (v - m))) = s⁻¹ * (k * exp (-v)) := by
  rw [show s⁻¹ = exp (-log s) by rw [exp_neg, exp_log hs]]
  calc
    _ = k * (exp (-m - log s) * exp (-t) * exp (t - (v - m))) := by ring
    _ = k * (exp (-log s) * exp (-v)) := by rw [← exp_add, ← exp_add, ← exp_add]; ring_nf
    _ = _ := by ring

/-- Whiten about any centre with positive curvature H. -/
theorem aghq_affine_change_of_variables_1d (f : ℝ → ℝ) (m : ℝ) {H : ℝ} (hH : 0 < H) :
    (∫ u, 1 / √(2 * π) * exp (-f u)) =
      exp (-f m - log H / 2) *
        ∫ z : ℝ, 1 / √(2 * π) * exp (-(z ^ 2 / 2)) *
          exp (z ^ 2 / 2 - (f (m + 1 / √H * z) - f m)) := by
  have hs := sqrt_pos.mpr hH
  rw [integral_affine (fun u => 1 / √(2 * π) * exp (-f u)) m hs,
    ← log_sqrt hH.le, one_div (√H), ← integral_const_mul, ← integral_const_mul]
  exact integral_congr_ae (Eventually.of_forall fun z => (residual_cancel _ _ _ _ hs).symm)

/-- For lower triangular L, back substitution in Lᵀ Δu = z gives
Δu₂ = z₂ / L₂₂ and Δu₁ = (z₁ - L₂₁ Δu₂) / L₁₁. Integrate u₁ first
so its translation may depend on z₂ without interchanging integrals. -/
theorem aghq_affine_change_of_variables_2d (g : ℝ → ℝ → ℝ) (m₁ m₂ : ℝ)
    {l₁₁ : ℝ} (l₂₁ : ℝ) {l₂₂ : ℝ} (h₁ : 0 < l₁₁) (h₂ : 0 < l₂₂) :
    let L : Matrix (Fin 2) (Fin 2) ℝ := !![l₁₁, 0; l₂₁, l₂₂]
    (l₁₁ * l₂₂)⁻¹ = (√((L * L.transpose).det))⁻¹ ∧
    (∫ u₂, ∫ u₁, g u₁ u₂) = (l₁₁ * l₂₂)⁻¹ *
      ∫ z₂ : ℝ, ∫ z₁ : ℝ, g (m₁ + (z₁ - l₂₁ * (z₂ / l₂₂)) / l₁₁) (m₂ + z₂ / l₂₂) := by
  intro L
  constructor
  · rw [Matrix.det_mul, Matrix.det_transpose, ← sq]
    have hdet : L.det = l₁₁ * l₂₂ := by simp [L, Matrix.det_fin_two]
    rw [hdet, sqrt_sq (mul_pos h₁ h₂).le]
  · rw [integral_affine (fun u₂ => ∫ u₁, g u₁ u₂) m₂ h₂, mul_inv_rev, mul_assoc]
    congr 1
    rw [← integral_const_mul]
    refine integral_congr_ae (Eventually.of_forall fun z₂ => ?_)
    dsimp only
    rw [show l₂₂⁻¹ * z₂ = z₂ / l₂₂ by ring,
      integral_affine (fun u₁ => g u₁ (m₂ + z₂ / l₂₂)) (m₁ - l₂₁ * (z₂ / l₂₂) / l₁₁) h₁]
    congr 1
    refine integral_congr_ae (Eventually.of_forall fun z₁ => ?_)
    ring_nf

#print axioms integral_affine
#print axioms residual_cancel
#print axioms aghq_affine_change_of_variables_1d
#print axioms aghq_affine_change_of_variables_2d

end Whiten

section Quadrature

variable {ι : Type*} [Fintype ι]

/-- The shift may in particular be the largest log weight plus residual. -/
theorem aghq_log_sum_exp_shift_invariance [Nonempty ι] (a : ι → ℝ) (c : ℝ) :
    c + log (∑ i, exp (a i - c)) = log (∑ i, exp (a i)) := by
  have hs : 0 < ∑ i, exp (a i) :=
    Finset.sum_pos (fun i _ => exp_pos _) Finset.univ_nonempty
  simp_rw [exp_sub, ← Finset.sum_div]
  rw [log_div hs.ne' (exp_pos c).ne', log_exp]
  ring

/-- When the whitened loss increment is exactly half the squared norm,
every residual δ vanishes. This form also allows zero or signed weights. -/
theorem aghq_exact_on_quadratic (w δ : ι → ℝ) (hw : ∑ i, w i = 1)
    (hδ : ∀ i, δ i = 0) (fMode detH : ℝ) (_hdet : 0 < detH) :
    fMode + log detH / 2 - log (∑ i, w i * exp (δ i)) = fMode + log detH / 2 := by
  simp [hδ, hw]

/-- The shifted implementation uses positive weights to form log w.
For a scalar quadratic the residual vanishes at every node, for any shift. -/
theorem aghq_shifted_quadratic_1d [Nonempty ι] (w z : ι → ℝ)
    (hw : ∑ i, w i = 1) (hpos : ∀ i, 0 < w i) (m v c : ℝ) {H : ℝ} (hH : 0 < H) :
    let f := fun u => v + H * (u - m) ^ 2 / 2
    let δ := fun i => z i ^ 2 / 2 - (f (m + 1 / √H * z i) - f m)
    f m + log H / 2 - (c + log (∑ i, exp (log (w i) + δ i - c))) = f m + log H / 2 := by
  intro f δ
  have hz (i : ι) : δ i = 0 := by
    simp only [δ, f, add_sub_cancel_left, sub_self, div_pow, mul_pow, sq_sqrt hH.le]
    field_simp
    ring
  rw [aghq_log_sum_exp_shift_invariance (fun i => log (w i) + δ i) c]
  simp_rw [exp_add, exp_log (hpos _)]
  exact aghq_exact_on_quadratic w δ hw hz _ _ hH

#print axioms aghq_log_sum_exp_shift_invariance
#print axioms aghq_exact_on_quadratic
#print axioms aghq_shifted_quadratic_1d

end Quadrature

section Moments

open Polynomial

/-- A Q-node Gaussian rule integrates all affine pullbacks through degree
2Q − 1. Positive Q excludes the empty sum, since natural subtraction would
otherwise still allow constant polynomials. No nonzero scale is required. -/
theorem aghq_polynomial_exactness {Q : ℕ} (hQ : 0 < Q) (I : ℝ[X] →ₗ[ℝ] ℝ)
    (ψ : ℝ[X]) (hmonic : ψ.Monic) (hdeg : ψ.natDegree = Q)
    (horth : ∀ R : ℝ[X], R.natDegree < Q → I (ψ * R) = 0)
    (z : Fin Q ↪ ℝ) (hroot : ∀ i, ψ.eval (z i) = 0)
    (w : Fin Q → ℝ) (hw : ∀ i, w i = I (Lagrange.basis Finset.univ z i))
    (P : ℝ[X]) (hP : P.natDegree ≤ 2 * Q - 1) (m s : ℝ) :
    ∑ i, w i * P.eval (m + s * z i) = I (P.comp (C m + C s * X)) := by
  let F := P.comp (C m + C s * X)
  have ha : (C m + C s * X).natDegree ≤ 1 :=
    (natDegree_add_le _ _).trans (max_le (by simp) ((natDegree_C_mul_le _ _).trans (by simp)))
  have hquot : (F /ₘ ψ).natDegree < Q := by
    have hF : F.natDegree ≤ P.natDegree := by
      unfold F
      rw [natDegree_comp]
      exact mul_le_of_le_one_right (Nat.zero_le _) ha
    rw [natDegree_divByMonic F hmonic, hdeg]
    omega
  -- Orthogonality removes the quotient term. At each node the same
  -- term vanishes because ψ has that node as a root.
  have hmoment : I F = I (F %ₘ ψ) := by
    calc
      _ = I (F %ₘ ψ + ψ * (F /ₘ ψ)) := congrArg I (modByMonic_add_div F ψ).symm
      _ = _ := by rw [map_add, horth _ hquot, add_zero]
  have hr : (F %ₘ ψ).degree < ↑(Finset.univ : Finset (Fin Q)).card := by
    simpa only [degree_eq_natDegree hmonic.ne_zero, hdeg, Finset.card_univ, Fintype.card_fin]
      using degree_modByMonic_lt F hmonic
  have heval (i : Fin Q) : (F %ₘ ψ).eval (z i) = P.eval (m + s * z i) := by
    have h := congrArg (eval (z i)) (modByMonic_add_div F ψ)
    simpa only [eval_add, eval_mul, hroot, zero_mul, add_zero, F, eval_comp, eval_C, eval_X]
      using h
  have hi := Lagrange.eq_interpolate_of_eval_eq (fun i => P.eval (m + s * z i))
    z.injective.injOn hr (fun i _ => heval i)
  rw [hmoment, hi, Lagrange.interpolate_apply, map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hw, ← smul_eq_C_mul, map_smul, smul_eq_mul, mul_comm]

#print axioms aghq_polynomial_exactness

end Moments

end
end QuickMAFFS.AGHQ
