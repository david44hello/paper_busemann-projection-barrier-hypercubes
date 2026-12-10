/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.Spline
public import Mathlib.Analysis.Fourier.Convolution
public import Mathlib.Analysis.Fourier.Inversion
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import all Barrier.Spline
import Mathlib.Tactic
/-! # Fourier inversion of the diagonal cube section -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open MeasureTheory Real Set Filter Complex
open scoped FourierTransform Convolution Topology Interval
private def W (n : ℕ) (t : ℝ) : ℂ := window n t

private theorem W_zero : W 0 = (Icc (-1:ℝ) 1).indicator (fun _ => (1:ℂ)) := by
  ext t : 1
  have m : volume.real (box 0)=1 := by simp [box,measureReal_def,Real.volume_Icc_pi]
  simp [W,window,m,bar,Set.indicator]; split <;> simp_all

private theorem W_conv (n : ℕ) : W (n+1) = W 0 ⋆[ContinuousLinearMap.mul ℂ ℂ] W n := by
  funext t
  rw [convolution_mul,W_zero]
  change ((window (n+1) t : ℝ):ℂ) = _
  rw [recurrence,←intervalIntegral.integral_ofReal,intervalIntegral.integral_of_le (by norm_num : (-1:ℝ)≤1),
    ←integral_Icc_eq_integral_Ioc]
  rw [← integral_indicator measurableSet_Icc]
  apply integral_congr_ae
  filter_upwards with x
  by_cases h : x∈Icc (-1:ℝ) 1 <;> simp [h,W]

private theorem W_integrable (n) : Integrable (W n) := by
  have base : Integrable (W 0) := by
    rw [W_zero,integrable_indicator_iff measurableSet_Icc]; exact integrableOn_const isCompact_Icc.measure_lt_top.ne
  induction n with
  | zero => exact base
  | succ n ih => rw [W_conv]; exact base.integrable_convolution _ ih

private theorem bar_fourier (w : ℝ) : 𝓕 (W 0) w = 2*Real.sinc (2*Real.pi*w) := by
  rw [Real.fourier_real_eq_integral_exp_smul,W_zero]
  let r : ℝ := -2*Real.pi*w
  have eq : (fun x : ℝ => Complex.exp (↑(-2*Real.pi*x*w)*I) •
      (Icc (-1:ℝ) 1).indicator (fun _ => (1:ℂ)) x) =
      (Icc (-1:ℝ) 1).indicator (fun x => Complex.exp (↑(r*x)*I)) := by
    ext x : 1
    by_cases hx : x∈Icc (-1:ℝ) 1 <;> simp [hx,r,mul_right_comm]
  rw [eq,integral_indicator measurableSet_Icc,integral_Icc_eq_integral_Ioc,←intervalIntegral.integral_of_le (by norm_num : (-1:ℝ)≤1)]
  by_cases hz : r=0
  · have hw : w=0 := by dsimp [r] at hz; rcases mul_eq_zero.mp hz with h|h <;> simp_all [Real.pi_ne_zero]
    simp [hz,hw]
    norm_num
  have e := intervalIntegral.integral_comp_mul_left (fun t : ℝ => Complex.exp (↑t*I)) (a := -1) (b := 1) hz
  simp only [mul_neg_one,mul_one,integral_exp_mul_I_eq_sinc] at e
  rw [e,Complex.real_smul]
  push_cast
  have sr : Real.sinc r=Real.sinc (2*Real.pi*w) := by dsimp [r]; rw [neg_mul,neg_mul,Real.sinc_neg]
  rw [sr]; field_simp [Complex.ofReal_ne_zero.mpr hz]

private theorem W_fourier (n : ℕ) (w : ℝ) : 𝓕 (W n) w = (2*(Real.sinc (2*Real.pi*w):ℂ))^(n+1) := by
  induction n with
  | zero => simpa using bar_fourier w
  | succ n ih => rw [W_conv,Real.fourier_mul_convolution_eq (W_integrable 0) (W_integrable n),ih,bar_fourier,pow_succ]; ring

private theorem sinc_dom (n : ℕ) (x : ℝ) : |Real.sinc x|^(n+2) ≤ 2*(1+x^2)⁻¹ := by
  have h := abs_sinc_le_one x
  have eq : x*Real.sinc x = Real.sin x := by
    by_cases hx : x=0
    · simp [hx]
    · rw [Real.sinc_of_ne_zero hx]; field_simp
  have h1 : (Real.sinc x)^2 ≤ 1 := by nlinarith [abs_le.mp h,sq_abs (Real.sinc x),abs_nonneg (Real.sinc x)]
  have h2 : (x*Real.sinc x)^2 ≤ 1 := by rw [eq]; nlinarith [Real.sin_sq_add_cos_sq x,sq_nonneg (Real.cos x)]
  rw [←div_eq_mul_inv,le_div_iff₀ (by positivity : 0<1+x^2)]
  have pow := pow_le_pow_of_le_one (abs_nonneg _) h (show 2 ≤ n+2 by omega)
  rw [sq_abs] at pow
  nlinarith [mul_le_mul_of_nonneg_right pow (show 0≤1+x^2 by positivity)]

private theorem sinc_integrable (n : ℕ) : Integrable (fun x : ℝ => Real.sinc x^(n+2)) :=
  (integrable_inv_one_add_sq.const_mul 2).mono' (by fun_prop) (ae_of_all _ fun x => by simpa [Real.norm_eq_abs] using sinc_dom n x)

/-- The integral normalization used for the diagonal projection ceiling. -/
def sincCeiling (m : ℕ) : ℝ := (∫ x : ℝ, Real.sinc x^m)/Real.pi

theorem diagonal_fourier (k : ℕ) (hk : 1 ≤ k) :
    volume.real (diagonalSlice (Fin k)) / 2^k = sincCeiling (k+1) := by
  obtain ⟨n,rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : k≠0)
  have e : 𝓕 (W (n+1)) = fun x : ℝ => (2:ℂ)^(n+2)*(↑(Real.sinc (2*Real.pi*x)^(n+2)):ℂ) := by
    ext x : 1; rw [W_fourier,mul_pow,Complex.ofReal_pow]
  have it := (sinc_integrable n).comp_mul_left' (show 2*Real.pi≠0 by positivity)
  have iw : Integrable (𝓕 (W (n+1))) := by rw [e]; exact it.ofReal.const_mul _
  have con : Continuous (W (n+1)) := by
    have eq : W (n+1)=fun t => (difference (n+2) (positivePrimitive (n+1)) t : ℂ) := by ext t : 1; simp [W,spline _ hk]
    rw [eq]; exact Complex.continuous_ofReal.comp (continuous_diff _ (continuous_primitive _))
  have inv := (W_integrable (n+1)).fourierInv_fourier_eq iw (con.continuousAt (x := 0))
  rw [Real.fourierInv_eq_fourier_neg,neg_zero,Real.fourier_real_eq_integral_exp_smul,e] at inv
  simp only [mul_zero,Complex.ofReal_zero,zero_mul,Complex.exp_zero,one_smul,integral_const_mul,integral_complex_ofReal] at inv
  have scale := Measure.integral_comp_mul_left (fun x : ℝ => Real.sinc x^(n+2)) (2*Real.pi)
  rw [scale] at inv
  have rr : (2:ℝ)^(n+2)*((2*Real.pi)⁻¹*(∫ y : ℝ, Real.sinc y^(n+2)))=window (n+1) 0 := by
    apply Complex.ofReal_injective
    push_cast
    simpa only [abs_of_pos (show 0<(2*Real.pi)⁻¹ by positivity),smul_eq_mul,Complex.ofReal_mul,
      Complex.ofReal_inv,Complex.ofReal_ofNat,W] using inv
  rw [diagonal_spline _ hk,←spline _ hk]
  unfold sincCeiling
  field_simp at rr ⊢
  simp only [pow_succ] at rr ⊢
  nlinarith only [rr]

theorem sinc_ceiling_decay : Tendsto sincCeiling atTop (𝓝 0) := by
  have ae0 : ∀ᵐ x : ℝ, x≠0 := volume.ae_ne 0
  have conv : Tendsto (fun n : ℕ => ∫ x : ℝ, Real.sinc x^(n+2)) atTop (𝓝 (∫ _ : ℝ, (0:ℝ))) := by
    apply tendsto_integral_of_dominated_convergence (fun x : ℝ => 2*(1+x^2)⁻¹)
    · intro n; fun_prop
    · exact integrable_inv_one_add_sq.const_mul 2
    · intro n; filter_upwards with x; simpa [Real.norm_eq_abs] using sinc_dom n x
    · filter_upwards [ae0] with x hx
      have lt : |Real.sinc x|<1 := by rw [Real.sinc_of_ne_zero hx,abs_div,div_lt_one (abs_pos.mpr hx)]; exact Real.abs_sin_lt_abs hx
      exact (tendsto_pow_atTop_nhds_zero_of_abs_lt_one lt).comp (tendsto_add_atTop_nat 2)
  simp only [integral_zero] at conv
  exact (Filter.tendsto_add_atTop_iff_nat 2).mp (by simpa [sincCeiling] using conv.div_const Real.pi)

end Barrier
