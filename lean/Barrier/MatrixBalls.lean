/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.MeasureTheory.Measure.Lebesgue.VolumeOfBalls
public import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Tactic
/-! # Gamma volumes for row-norm balls in the Schatten bound -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open Finset Real MeasureTheory Module Metric WithLp
universe u v
/-- The exact p-sum volume underlying the p≥2 row bound in Theorem 3.3.
The rows can belong to any one finite-dimensional real normed space with
its Haar measure. -/
theorem row_ball_volume (ι : Type u) [Fintype ι] (E : Type v) [NormedAddCommGroup E]
    [NormedSpace ℝ E] [FiniteDimensional ℝ E] [MeasureSpace E] [BorelSpace E]
    [Measure.IsAddHaarMeasure (volume : Measure E)] (p : ℝ) (hp : 1≤p) :
    volume.real {x : ι → E | (∑ i, ‖x i‖^p)<1} =
      (volume.real (ball (0:E) 1)*Gamma ((finrank ℝ E:ℝ)/p+1))^Fintype.card ι /
        Gamma (((Fintype.card ι:ℝ)*finrank ℝ E)/p+1) := by
  have pos : 0<p := by linarith
  let pp := ENNReal.ofReal p
  haveI : Fact (1≤pp) := ⟨by dsimp [pp]; exact_mod_cast (ENNReal.ofReal_le_ofReal hp : ENNReal.ofReal 1 ≤ ENNReal.ofReal p)⟩
  have rp : pp.toReal=p := ENNReal.toReal_ofReal pos.le
  let N (x : ι → E) := ‖toLp pp x‖
  have Npow (x : ι → E) : (N x)^p=∑ i,‖x i‖^p := by
    unfold N; rw [PiLp.norm_eq_sum (by rw [rp]; exact pos),rp,←rpow_mul (sum_nonneg fun _ _ => rpow_nonneg (norm_nonneg _) _),
      one_div_mul_cancel pos.ne',Real.rpow_one]
  have same : {x : ι → E | (∑ i,‖x i‖^p)<1}={x | N x<1} := by
    ext x; change (∑ i, ‖x i‖^p)<1 ↔ _; rw [←Npow]; exact rpow_lt_one_iff' (norm_nonneg _) pos
  have nneg (x : ι → E) : N (-x)=N x := by change ‖-(toLp pp x)‖=_; rw [norm_neg]
  have nadd (x y : ι → E) : N (x+y) ≤ N x+N y := norm_add_le (toLp pp x) (toLp pp y)
  have nsm (r : ℝ) (x : ι → E) : N (r • x) ≤ |r| *N x := norm_smul_le r (toLp pp x)
  have flat : (∫ x : E, exp (-‖x‖^p)) = volume.real (ball (0:E) 1)*Gamma ((finrank ℝ E:ℝ)/p+1) := by
    have g := measure_unitBall_eq_integral_div_gamma (volume : Measure E) pos
    have gp : 0<Gamma ((finrank ℝ E:ℝ)/p+1) := Gamma_pos_of_pos (by positivity)
    have nn : 0≤∫ x : E,exp (-‖x‖^p) := integral_nonneg fun _ => (exp_pos _).le
    have gr := congrArg ENNReal.toReal g
    rw [ENNReal.toReal_ofReal (div_nonneg nn gp.le)] at gr
    exact ((eq_div_iff gp.ne').mp gr).symm
  rw [same,measureReal_def,measure_lt_one_eq_integral_div_gamma (volume : Measure (ι → E))
    (g := N) (by simp [N]) nneg nadd (fun {x} hx => (toLp_eq_zero _).mp (norm_eq_zero.mp hx)) nsm pos]
  simp_rw [Npow,←sum_neg_distrib,Real.exp_sum]
  rw [integral_fintype_prod_volume_eq_pow (fun x : E => exp (-‖x‖^p)),flat,Module.finrank_pi_fintype]
  simp [ENNReal.toReal_ofReal,Finset.sum_const, mul_comm]
  exact div_nonneg (pow_nonneg (mul_nonneg (Gamma_pos_of_pos (by positivity)).le measureReal_nonneg) _) (Gamma_pos_of_pos (by positivity)).le

end Barrier
