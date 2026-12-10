/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
public import Mathlib.LinearAlgebra.Matrix.Notation
public import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Tactic
/-! # The fixed five-body circuit and its balanced boxes -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Set MeasureTheory Matrix

def slopes : Fin 5 → Matrix (Fin 2) (Fin 3) ℝ :=
  ![!![1,0,0;0,-1,1],!![0,1,0;1,-((2:ℕ):ℝ),-1],!![0,0,1;-1,1,((2:ℕ):ℝ)],
    !![((2:ℕ):ℝ),-1,0;((3:ℕ):ℝ),1,-1],!![-((3:ℕ):ℝ),0,-1;-((3:ℕ):ℝ),1,-1]]

/-- The graph slopes cancel in both exterior degrees. -/
theorem five_calibration : (∀ j i, (∑ r, slopes r j i)=0) ∧
    ∀ i l, (∑ r,(slopes r 0 i * slopes r 1 l - slopes r 0 l * slopes r 1 i))=0 := by
  constructor
  · intro j i; fin_cases j <;> fin_cases i <;> norm_num [Fin.sum_univ_succ,slopes,Matrix.cons_val,Matrix.vecHead,Matrix.vecTail]
  · intro i j; fin_cases i <;> fin_cases j <;> norm_num [Fin.sum_univ_succ,slopes,Matrix.cons_val,Matrix.vecHead,Matrix.vecTail]

def boxPoly (d : Fin 5 → Fin 3 → ℝ) : Set (Fin 3 → ℝ) :=
  {x | ∃ v : Fin 5 → Fin 3 → ℝ, (∀ r i, |v r i|≤d r i) ∧
    (∀ j, (∑ r, ∑ i, slopes r j i*v r i)=0) ∧ ∀ i, (∑ r,v r i)=x i}

def axisSum (d : Fin 5 → Fin 3 → ℝ) (i : Fin 3) := ∑ r,d r i

def balanced (d : Fin 5 → Fin 3 → ℝ) : Prop := ∀ j i, (∑ r, slopes r j i*d r i)=0

theorem balanced_box (d : Fin 5 → Fin 3 → ℝ) (pos : ∀ r i, 0<d r i) (bal : balanced d) :
    boxPoly d = Set.Icc (-axisSum d) (axisSum d) := by
  ext x; constructor
  · rintro ⟨v,hv,_,hx⟩
    have h (i) : |x i|≤axisSum d i := by rw [←hx]; exact (abs_sum_le_sum_abs ..).trans (sum_le_sum fun r _ => hv r i)
    exact ⟨fun i => (abs_le.mp (h i)).1,fun i => (abs_le.mp (h i)).2⟩
  · intro hx
    have S (i) : 0<axisSum d i := sum_pos (fun r _ => pos r i) univ_nonempty
    refine ⟨fun r i => (x i/axisSum d i)*d r i,?_,?_,?_⟩
    · intro r i
      have small : |x i|≤axisSum d i := abs_le.mpr ⟨hx.1 i,hx.2 i⟩
      rw [abs_mul,abs_div,abs_of_pos (pos ..),abs_of_pos (S i)]
      exact mul_le_of_le_one_left (pos ..).le ((div_le_one (S i)).mpr small)
    · intro j
      rw [sum_comm]; apply sum_eq_zero; intro i _
      simp_rw [show ∀ r, slopes r j i*((x i/axisSum d i)*d r i)=(x i/axisSum d i)*(slopes r j i*d r i) by intro r; ring,
        ←mul_sum,bal j i,mul_zero]
    · intro i; rw [←mul_sum]; exact div_mul_cancel₀ _ (S i).ne'

/-- The two pairs of off-diagonal shares cancel before the Cauchy estimate. -/
theorem five_cross_identity (d : Fin 5 → Fin 3 → ℝ) (bal : balanced d) :
    4*(5*(∑ r,d r 1*d r 2)-axisSum d 1*axisSum d 2) =
      (5*d 1 1-axisSum d 1)*(5*d 2 2-axisSum d 2) := by
  have a := bal 0 1; have b := bal 1 1; have c := bal 0 2; have e := bal 1 2
  norm_num [Fin.sum_univ_succ,slopes,Matrix.cons_val,Matrix.vecHead,Matrix.vecTail] at a b c e
  simp only [axisSum,Fin.sum_univ_succ]
  
  have hy : d 3 1=d 1 1 := by linarith
  have hz : d 4 2=d 2 2 := by linarith
  have hy0 : d 0 1 = -d 1 1+d 2 1+d 4 1 := by linarith
  have hz0 : d 0 2 = d 1 2-d 2 2+d 3 2 := by linarith
  simp [hy,hz,hy0,hz0]; ring

/-- Proposition 4.1(2a), actual volume of the primal polytope in either
opposite-sign balance quadrant, with all fifteen box widths present. -/
theorem five_box_closure (d : Fin 5 → Fin 3 → ℝ) (pos : ∀ r i, 0<d r i) (bal : balanced d)
    (quadrant : (5*d 1 1-axisSum d 1)*(5*d 2 2-axisSum d 2) ≤ 0) :
    5*(∑ r, Real.sqrt (d r 0*d r 1*d r 2))^2 ≤ volume.real (boxPoly d)/8 := by
  have S (i) : 0<axisSum d i := sum_pos (fun r _ => pos r i) univ_nonempty
  have yz := five_cross_identity d bal
  have b := sum_mul_sq_le_sq_mul_sq univ (fun r => Real.sqrt (d r 0)) (fun r => Real.sqrt (d r 1*d r 2))
  simp only [Real.sq_sqrt (pos _ _).le,Real.sq_sqrt (mul_nonneg (pos _ _).le (pos _ _).le),
    ←Real.sqrt_mul (pos _ _).le,←mul_assoc] at b
  change _ ≤ axisSum d 0 * _ at b
  rw [balanced_box d pos bal,measureReal_def,Real.volume_Icc_pi]
  simp only [ENNReal.toReal_mul,ENNReal.toReal_prod,Pi.neg_apply,sub_neg_eq_add,ENNReal.toReal_ofReal (add_nonneg (S _).le (S _).le),Fin.prod_univ_three]
  nlinarith [mul_le_mul_of_nonneg_left (show 5*(∑ r,d r 1*d r 2) ≤ axisSum d 1*axisSum d 2 by linarith) (S 0).le]

end Barrier
