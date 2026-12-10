/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.Data.Real.Basic
public import Mathlib.LinearAlgebra.Matrix.Nonsingular
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic
/-! # Even Walsh signs for determinant calibration -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Matrix
universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι]

def sign (b : Bool) : ℝ := if b then -1 else 1

def walshDiag (s : ι → Bool) := Matrix.diagonal (fun i => sign (s i))

private theorem det_column_sum {β : Type*} [Fintype β] (f : ι → β → ι → ℝ) :
    (∑ s : ι → β, (Matrix.of (fun i j => f j (s j) i)).det) =
    (Matrix.of (fun i j => ∑ b, f j b i)).det := by
  simp only [det_apply',of_apply]
  rw [sum_comm]
  apply sum_congr rfl
  intro σ _
  rw [←mul_sum]
  congr 1
  simpa only [Fintype.piFinset_univ] using sum_prod_piFinset (ι := ι) (univ : Finset β) (fun j b => f j b (σ j))

private theorem all_signs (M A : Matrix ι ι ℝ) :
    (∑ s : ι → Bool, (M + A * walshDiag s).det) = 2^(Fintype.card ι)*M.det := by
  have e := det_column_sum (fun j b i => M i j + A i j * sign b)
  have eq (s : ι → Bool) : (Matrix.of fun i j => M i j+A i j*sign (s j)) = M+A*walshDiag s := by
    ext; simp [walshDiag]
  simp_rw [eq] at e
  have avg : (Matrix.of fun i j => ∑ b, (M i j+A i j*sign b)) = (2:ℝ) • M := by
    ext; simp [Fintype.sum_bool,sign,two_mul]; ring
  rw [avg,det_smul] at e
  exact e

private theorem prod_sign (s : ι → Bool) : (∏ i, sign (s i))=1 ∨ (∏ i, sign (s i))= -1 := by
  have h : (∏ i, sign (s i))^2=1 := by
    rw [←prod_pow]
    exact prod_eq_one fun i _ => by cases h : s i <;> norm_num [sign]
  simpa using sq_eq_one_iff.mp h

/-- Even signs project the mixed determinant onto its two extreme coefficients. -/
theorem walsh_polarization (M A : Matrix ι ι ℝ) :
    2*(∑ s : ι → Bool with (∏ i, sign (s i))=1, (M+A*walshDiag s).det) =
      2^(Fintype.card ι)*(M.det+A.det) := by
  classical
  have weight (s : ι → Bool) : (M+A*walshDiag s).det * (∏ i, sign (s i))=(A+M*walshDiag s).det := by
    have sq : walshDiag s*walshDiag s=1 := by
      rw [walshDiag,diagonal_mul_diagonal,←diagonal_one]
      congr 1; funext i; cases h : s i <;> norm_num [sign]
    rw [←show (walshDiag s).det=∏ i,sign (s i) from det_diagonal,←det_mul,add_mul,mul_assoc,sq,mul_one,add_comm]
  rw [mul_add,←all_signs M A,←all_signs A M,←sum_add_distrib,sum_filter,mul_sum]
  apply sum_congr rfl
  intro s _
  rw [←weight]
  rcases prod_sign s with h|h <;> norm_num [h,two_mul]

/-- The Walsh-simplex determinant identity in Theorem 3.1(1). -/
theorem walsh_simplex [Nonempty ι] (M : Matrix ι ι ℝ) (hz : ∀ j, ∑ i,M i j=0) :
    (∑ s : ι → Bool with (∏ i, sign (s i))=1, (walshDiag s+M).det) = 2^(Fintype.card ι-1) := by
  have det0 : M.det=0 := by
    by_contra h
    have ve : (fun _ : ι => (1:ℝ)) ᵥ* M = 0 := by ext j; simpa [Matrix.vecMul,dotProduct] using hz j
    have eq := congrArg (fun x => x ᵥ* M⁻¹) ve
    rw [vecMul_vecMul,Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr h),vecMul_one,zero_vecMul] at eq
    exact one_ne_zero (congrFun eq (Classical.arbitrary ι))
  have e := walsh_polarization M (1 : Matrix ι ι ℝ)
  simp only [one_mul,det0,det_one,zero_add,mul_one] at e
  have card := Fintype.card_pos (α := ι)
  rw [show Fintype.card ι=(Fintype.card ι-1)+1 by omega,pow_succ] at e
  simpa only [add_comm M] using (show (∑ s : ι → Bool with (∏ i,sign (s i))=1,(M+walshDiag s).det)=_ by linarith only [e])

end Barrier
