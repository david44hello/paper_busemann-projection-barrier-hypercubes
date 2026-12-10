/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.John
public import Mathlib.MeasureTheory.Integral.Pi
public import Mathlib.MeasureTheory.SpecificCodomains.Pi
import Mathlib.Tactic
/-! # Frobenius mean gauge of the cube, Theorem 3.1(3) -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open Finset MeasureTheory Real
open scoped RealInnerProductSpace
universe u v w
variable {ι : Type u} [Fintype ι] [DecidableEq ι] [Nonempty ι]
variable {E : Type v} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem signs_rms (b : ι → E) :
    (∑ s : ι → Bool, ‖∑ i,sign (s i) • b i‖) ≤ (2:ℝ)^Fintype.card ι*√(∑ i,‖b i‖^2) := by
  have parseval : (∑ s : ι → Bool, ‖∑ i,sign (s i) • b i‖^2) =
      (2:ℝ)^Fintype.card ι*(∑ i,‖b i‖^2) := by
    simp_rw [←real_inner_self_eq_norm_sq,sum_inner,inner_sum,real_inner_smul_left,real_inner_smul_right]
    rw [sum_comm]; simp_rw [sum_comm (s := (univ : Finset (ι → Bool))) (t := (univ : Finset ι))]
    simp_rw [←mul_assoc,←sum_mul,sign_orthogonal]
    simp [ite_mul,mul_sum]
  have cs := sum_mul_sq_le_sq_mul_sq (univ : Finset (ι → Bool)) (fun _ => (1:ℝ)) (fun s => ‖∑ i,sign (s i) • b i‖)
  simp only [one_mul,one_pow,sum_const,card_univ,Fintype.card_fun,Fintype.card_bool,nsmul_eq_mul,Nat.cast_pow,Nat.cast_ofNat,mul_one,parseval] at cs
  apply le_of_sq_le_sq _ (by positivity)
  rw [mul_pow,Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg _)]
  nlinarith only [cs]

/-- A law with absolute first marginal c in every unit direction has
an exact cube mean-gauge supremum under the squared Frobenius constraint.
This applies in particular to rotation-invariant spherical probability. -/
theorem cube_mean_gauge {Ω : Type w} [MeasurableSpace Ω] (μ : Measure Ω) (Z : Ω → E)
    (c : ℝ) (hc : 0≤c) (e : E) (he : ‖e‖=1)
    (integr : ∀ b : E, Integrable (fun z => ⟪b,Z z⟫) μ)
    (moment : ∀ b : E, (∫ z, |⟪b,Z z⟫| ∂μ)=c*‖b‖) :
    IsGreatest {m : ℝ | ∃ b : ι → E, (∑ i, ‖b i‖^2) ≤ Fintype.card ι ∧
      m=∫ z, ‖fun i => ⟪b i,Z z⟫‖ ∂μ} (c * √(Fintype.card ι)) := by
  classical
  let k : ℝ := Fintype.card ι
  have kp : 0<k := by dsimp [k]; exact_mod_cast Fintype.card_pos
  constructor
  · let j : ι := Classical.arbitrary ι
    let b : ι → E := Pi.single j (√k • e)
    refine ⟨b,?_,?_⟩
    · simp [b,Pi.single_apply,apply_ite,norm_smul,Real.norm_eq_abs,he,abs_of_nonneg (sqrt_nonneg k),
        Real.sq_sqrt kp.le,k]
    · have eq (z : Ω) : (fun i => ⟪b i,Z z⟫) = Pi.single j ⟪√k • e,Z z⟫ := by
        funext i; by_cases h : i=j <;> simp [b,Pi.single_apply,h]
      simp_rw [eq,Pi.norm_single,Real.norm_eq_abs]
      rw [moment,norm_smul,he,mul_one,Real.norm_eq_abs,abs_of_nonneg (sqrt_nonneg _)]
  · rintro _ ⟨b,trace,rfl⟩
    let T (s : ι → Bool) := ∑ i, sign (s i) • b i
    let Y (z : Ω) (i : ι) := ⟪b i,Z z⟫
    have hY : Integrable Y μ := (integrable_pi_iff).mpr fun i => integr (b i)
    have point (z : Ω) : (2:ℝ)^Fintype.card ι * ‖Y z‖ ≤ ∑ s : ι → Bool, |⟪T s,Z z⟫| := by
      have e (s : ι → Bool) : ⟪T s,Z z⟫=∑ i,sign (s i)*Y z i := by simp [T,Y,sum_inner,real_inner_smul_left]
      simp_rw [e]
      have m := Finset.exists_max_image (univ : Finset ι) (fun i => |Y z i|) univ_nonempty
      obtain ⟨j,_,hj⟩ := m
      have bound : ‖Y z‖ ≤ |Y z j| := (pi_norm_le_iff_of_nonneg (abs_nonneg _)).mpr (fun i => hj _ (mem_univ i))
      exact (mul_le_mul_of_nonneg_left bound (by positivity)).trans (sign_mean_bound (Y z) j)
    have integ := integral_mono (hY.norm.const_mul ((2:ℝ)^Fintype.card ι)) (integrable_finset_sum _ (fun s _ => (integr (T s)).abs)) point
    rw [integral_const_mul,integral_finset_sum _ (fun s _ => (integr (T s)).abs)] at integ
    simp_rw [moment,←mul_sum] at integ
    have upper := (signs_rms b).trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt trace) (by positivity))
    apply le_of_mul_le_mul_left (a := (2:ℝ)^Fintype.card ι) _ (by positivity)
    calc
      _ ≤ _ := integ
      _ ≤ _ := by simpa [T,mul_left_comm] using mul_le_mul_of_nonneg_left upper hc

end Barrier
