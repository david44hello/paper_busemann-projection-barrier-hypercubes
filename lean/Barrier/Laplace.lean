/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.FourierSlice
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.Calculus.DSlope
import Mathlib.Tactic
/-! # Sharp Laplace asymptotics of the cube slice -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open Real Filter MeasureTheory
open scoped Topology

private theorem sinc_times (x : ℝ) : sinc x*x = sin x := by
  by_cases h : x=0 <;> simp [h,sinc_of_ne_zero]

private theorem sinc_global (x : ℝ) : sinc x^2*(1+x^2/16) ≤ 1 := by
  let y := x/2
  by_cases h : |y| ≤ 1
  · have factor : sinc x=sinc y*cos y := by
      by_cases z : x=0
      · simp [y,z]
      have nz : y≠0 := by dsimp [y]; positivity
      rw [sinc_of_ne_zero z,sinc_of_ne_zero nz,show x=2*y by dsimp [y]; ring,sin_two_mul]; field_simp
    have ys : y^2 ≤ 1 := (sq_le_one_iff_abs_le_one _).mpr h
    have y4 : |y|^4 ≤ y^2 := by nlinarith [sq_abs y,mul_nonneg (sq_nonneg y) (sub_nonneg.mpr ys)]
    have cy := (abs_le.mp (cos_bound h)).2
    have cs : cos y ≤ 1-y^2/4 := by nlinarith [sq_nonneg y]
    have bound : |sinc x| ≤ cos y := by rw [factor,abs_mul,abs_of_pos (cos_pos_of_le_one h)]; exact mul_le_of_le_one_left (cos_pos_of_le_one h).le (abs_sinc_le_one y)
    have sq : sinc x^2 ≤ |sinc x| := by nlinarith [sq_abs (sinc x),mul_nonneg (abs_nonneg (sinc x)) (sub_nonneg.mpr (abs_sinc_le_one x))]
    have yx : y^2=x^2/4 := by dsimp [y]; ring
    nlinarith [mul_le_mul_of_nonneg_right (sq.trans (bound.trans cs)) (show 0 ≤ 1+x^2/16 by positivity),sq_nonneg (x^2),yx]
  · have ybig : 1 < y^2 := lt_of_not_ge (fun hh => h ((sq_le_one_iff_abs_le_one _).mp hh))
    have big : 4 ≤ x^2 := by dsimp [y] at ybig; nlinarith
    have s : (sinc x*x)^2 ≤ 1 := by rw [sinc_times]; nlinarith [sin_sq_add_cos_sq x,sq_nonneg (cos x)]
    nlinarith [mul_nonneg (sq_nonneg (sinc x)) (sub_nonneg.mpr big)]

private theorem local_error (x : ℝ) (h : |x|≤1) :
    |sinc x - (1-x^2/6)| ≤ |x|^4/100 := by
  by_cases z : x=0
  · simp [z]
  apply le_of_mul_le_mul_right (a := |x|) _ (abs_pos.mpr z)
  rw [←abs_mul,sub_mul,sinc_times]
  convert sin_bound h using 1 <;> ring

private theorem scaled_limit (x : ℝ) :
    Tendsto (fun n : ℕ => sinc (x/√((n:ℝ)+2))^(n+2)) atTop (𝓝 (exp (-(x^2)/6))) := by
  let m (n : ℕ) := (n:ℝ)+2
  let u (n : ℕ) := x/√(m n)
  have p (n) : 0<m n := by dsimp [m]; positivity
  have mt : Tendsto m atTop atTop := by simpa [m,Function.comp_def] using (tendsto_natCast_atTop_atTop (R := ℝ)).comp (tendsto_add_atTop_nat 2)
  have uz : Tendsto u atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_sqrt_atTop.comp mt)
  have e := (continuous_sinc.continuousAt.tendsto.comp uz)
  have sz : Tendsto (fun n => sinc (u n)) atTop (𝓝 1) := by simpa [Function.comp_def] using e
  have scale (n) : u n^2*m n = x^2 := by simp [u,div_pow,Real.sq_sqrt (p n).le,(p n).ne']
  have approx : Tendsto (fun n => m n*(sinc (u n)-1)) atTop (𝓝 (-(x^2)/6)) := by
    apply tendsto_iff_norm_sub_tendsto_zero.mpr
    apply squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) (g := fun n => x^4/100/m n)
    · filter_upwards [uz.abs.eventually_le_const (by norm_num : |(0:ℝ)|<1)] with n hn
      have h := mul_le_mul_of_nonneg_left (local_error _ hn) (p n).le
      rw [←abs_of_pos (p n)] at h
      rw [←abs_mul,abs_of_pos (p n)] at h
      have e1 : m n*(sinc (u n)-(1-u n^2/6)) = m n*(sinc (u n)-1) - -(x^2)/6 := by nlinarith [scale n]
      rw [Real.norm_eq_abs,←e1]
      apply h.trans_eq
      rw [eq_div_iff (p n).ne',show |u n|^4=(u n^2)^2 by rw [show |u n|^4=(|u n|^2)^2 by ring,sq_abs],show x^4=(x^2)^2 by ring,←scale n]; ring
    · exact tendsto_const_nhds.div_atTop mt
  have slope := (continuousAt_dslope_same.mpr (Real.differentiableAt_log (by norm_num : (1:ℝ)≠0))).tendsto.comp sz
  have sl : Tendsto (fun n => dslope log 1 (sinc (u n))) atTop (𝓝 1) := by simpa [Function.comp_def,dslope_same,Real.deriv_log] using slope
  have lg : Tendsto (fun n => m n*log (sinc (u n))) atTop (𝓝 (-(x^2)/6)) := by
    convert approx.mul sl using 1
    · ext n
      have eq := sub_smul_dslope log 1 (sinc (u n))
      simp only [smul_eq_mul,log_one,sub_zero] at eq
      rw [mul_assoc,eq]
    · simp
  apply (Real.continuous_exp.continuousAt.tendsto.comp lg).congr'
  filter_upwards [sz.eventually_const_lt (by norm_num : (0:ℝ)<1)] with n hn
  change exp (m n*log (sinc (u n))) = _
  rw [show m n=((n+2:ℕ):ℝ) by simp [m],Real.exp_nat_mul,Real.exp_log hn]

/-- Exact leading constant in Theorem 2.3. -/
theorem sharp_slice_asymptotic :
    Tendsto (fun m : ℕ => √(m:ℝ)*sincCeiling m) atTop (𝓝 (√(6/Real.pi))) := by
  let f (n : ℕ) (x : ℝ) := sinc (x/√((n:ℝ)+2))^(n+2)
  have bound (n : ℕ) (x : ℝ) : ‖f n x‖ ≤ (1+x^2/48)⁻¹ := by
    let m : ℝ := (n:ℝ)+2
    let u := x/√m
    let j := (n+2)/2
    have mp : 0<m := by dsimp [m]; positivity
    have ux : u^2*m=x^2 := by simp [u,div_pow,sq_sqrt mp.le,mp.ne']
    have jn : 2*j ≤ n+2 := by dsimp [j]; omega
    have jm : m ≤ 3*(j:ℝ) := by dsimp [m]; exact_mod_cast (show n+2≤3*j by dsimp [j]; omega)
    have b := pow_le_one₀ (n := j) (show 0≤sinc u^2*(1+u^2/16) by positivity) (sinc_global u)
    rw [mul_pow,←pow_mul] at b
    have b' := one_add_mul_le_pow (show -2≤u^2/16 by nlinarith [sq_nonneg u]) j
    have q : 1+x^2/48 ≤ (1+u^2/16)^j := le_trans (by nlinarith [mul_le_mul_of_nonneg_right jm (sq_nonneg u)]) b'
    change ‖sinc u^(n+2)‖ ≤ _
    rw [Real.norm_eq_abs,abs_pow,←one_div,le_div_iff₀ (by positivity)]
    apply le_trans (mul_le_mul (pow_le_pow_of_le_one (abs_nonneg _) (abs_sinc_le_one _) jn) q (by positivity) (by positivity))
    simpa [pow_mul,sq_abs] using b
  have integ : Integrable (fun x : ℝ => (1+x^2/48)⁻¹) := by
    have h := integrable_inv_one_add_sq.comp_mul_left' (show (√(48:ℝ))⁻¹≠0 by positivity)
    convert h using 1
    ext x
    change (1+x^2/48)⁻¹=(1+((√(48:ℝ))⁻¹*x)^2)⁻¹
    rw [mul_pow,inv_pow,sq_sqrt (by norm_num : (0:ℝ)≤48)]; ring
  have conv : Tendsto (fun n => ∫ x, f n x) atTop (𝓝 (∫ x : ℝ, exp (-(x^2)/6))) :=
    tendsto_integral_of_dominated_convergence _ (fun n => by unfold f; fun_prop) integ
      (fun n => ae_of_all _ (bound n)) (ae_of_all _ scaled_limit)
  apply (tendsto_add_atTop_iff_nat 2).mp
  convert conv.div_const Real.pi using 1
  · ext n
    have h := Measure.integral_comp_mul_left (fun x : ℝ => sinc x^(n+2)) (√((n:ℝ)+2))⁻¹
    simp only [inv_inv,abs_of_nonneg (sqrt_nonneg _),smul_eq_mul] at h
    dsimp [f,sincCeiling]; push_cast; simp_rw [div_eq_inv_mul] at *
    rw [h]; ring
  · have g := integral_gaussian (1/6:ℝ)
    have eq : (fun x : ℝ => exp (-(x^2)/6))=fun x => exp (-(1/6)*x^2) := by funext x; congr 1; ring
    rw [eq,g,←sqrt_sq Real.pi_pos.le,←Real.sqrt_div (by positivity)]
    congr 2; field_simp; rw [sq_sqrt (sq_nonneg _)]

end Barrier
