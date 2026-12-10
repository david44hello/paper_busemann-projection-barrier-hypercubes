/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.John
import all Barrier.John
import Mathlib.Tactic
/-! # Comparing the Walsh, polar and Ball coefficients -/
@[expose] public section
noncomputable section
namespace Barrier
open Real

/-- Square of the dual-pair floor divided by the square of the Ball floor,
with omega_k expanded by the Euclidean ball volume formula. -/
def dualRatioSq (k : ℕ) :=
  ((4:ℕ):ℝ)^k * Gamma ((k:ℝ)/((2:ℕ):ℝ)+1)^2 / (Real.pi^k*((k:ℝ)*marginal k)^k)

private theorem rat3 : dualRatioSq 3 = 32/(3*Real.pi^2) := by
  unfold dualRatioSq
  have μ3 : marginal 3=1/2 := by rw [show 3=1+2 by rfl,marginal_step _ (by decide),mone]; norm_num
  rw [μ3]
  norm_num only [Nat.cast_ofNat]
  rw [show (5:ℝ)/2=3/2+1 by norm_num,Gamma_add_one (by norm_num : (3:ℝ)/2≠0),show (3:ℝ)/2=1/2+1 by norm_num,
    Gamma_add_one (by norm_num : (1:ℝ)/2≠0),Gamma_one_half_eq]
  field_simp [Real.pi_ne_zero]; nlinarith [sq_sqrt Real.pi_pos.le]

private theorem rat4 : dualRatioSq 4 = 81/64 := by
  unfold dualRatioSq
  have μ4 : marginal 4=4/(3*Real.pi) := by
    rw [show 4=2+2 by rfl,marginal_step _ (by decide),mtwo]; field_simp; norm_num
  rw [μ4]; norm_num [Real.Gamma_nat_eq_factorial,Real.Gamma_add_one]; field_simp <;> norm_num

/-- Exact low-dimensional comparisons in Theorem 3.2(1). -/
theorem dual_pair_improvement : dualRatioSq 3=32/(3*Real.pi^2) ∧ dualRatioSq 4=81/64 ∧
    1<dualRatioSq 3 ∧ 1<dualRatioSq 4 := by
  rw [rat3,rat4]
  norm_num
  have p := Real.pi_lt_d2
  rw [lt_div_iff₀ (by positivity)]
  nlinarith [mul_pos (sub_pos.mpr p) (add_pos Real.pi_pos (by positivity : (0:ℝ)<3.15))]

/-- In all dimensions k≥2 the sharp cube mean factor gives a strict
improvement on Ball's cube floor, for any positive unit-ball volume. -/
theorem cube_quality_gain (k : ℕ) (hk : 2≤k) (ω : ℝ) (hω : 0<ω) :
    ω/2^k < ω/(2^k*(√(k:ℝ)*marginal k)^k) := by
  have h := john_beats_kadets k hk
  have kp : (0:ℝ)<k := by exact_mod_cast (show 0<k by omega)
  have mp := marginal_pos k (by omega)
  have sp := Real.sqrt_pos.mpr kp
  have sep : (k:ℝ)*marginal k < √(k:ℝ) := by
    by_contra! bad
    exact h.not_ge (pow_le_pow_left₀ (by positivity) (one_div_le_one_div_of_le sp bad) k)
  have small : √(k:ℝ)*marginal k<1 := by
    apply lt_of_mul_lt_mul_left (a := √(k:ℝ)) _ sp.le
    rw [←mul_assoc,Real.mul_self_sqrt kp.le,mul_one]
    exact sep
  apply div_lt_div_of_pos_left hω (by positivity)
  simpa using mul_lt_mul_of_pos_left (pow_lt_one₀ (mul_nonneg sp.le mp.le) small (by omega : k≠0)) (by positivity : (0:ℝ)<2^k)

end Barrier
