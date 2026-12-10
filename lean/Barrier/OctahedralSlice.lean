/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.Projection
public import Mathlib.MeasureTheory.Measure.Lebesgue.VolumeOfBalls
import Mathlib.Tactic
/-! # The exact three-dimensional diagonal slice of the four-cube -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Set Matrix MeasureTheory

def diagonalSlice (ι : Type*) [Fintype ι] := {z : ι → ℝ | graph z ∈ cube (Option ι)}

private def A : Matrix (Fin 3) (Fin 3) ℝ := !![1,1,-1;1,-1,1;-1,1,1]
private def oct := {z : Fin 3 → ℝ | ∑ i, |z i| ≤ 1}

private theorem oct_image : A.mulVecLin '' oct = diagonalSlice (Fin 3) := by
  have d : LinearMap.det A.mulVecLin ≠ 0 := by
    change LinearMap.det (Matrix.toLin' A) ≠ 0
    rw [LinearMap.det_toLin']; norm_num [A,det_fin_three]
  have mem (z : Fin 3 → ℝ) : A.mulVecLin z ∈ diagonalSlice (Fin 3) ↔ z ∈ oct := by
    have r0 : (A *ᵥ z) 0 = z 0 + z 1 - z 2 := by
      rw [Matrix.mulVec,dotProduct,Fin.sum_univ_three]
      change 1*z 0+1*z 1+(-1)*z 2 = _; ring
    have r1 : (A *ᵥ z) 1 = z 0 - z 1 + z 2 := by
      rw [Matrix.mulVec,dotProduct,Fin.sum_univ_three]
      change 1*z 0+(-1)*z 1+1*z 2 = _; ring
    have r2 : (A *ᵥ z) 2 = -z 0 + z 1 + z 2 := by
      rw [Matrix.mulVec,dotProduct,Fin.sum_univ_three]
      change (-1)*z 0+1*z 1+1*z 2 = _; ring
    change (∀ i, |graph (A *ᵥ z) i| ≤ 1) ↔ _
    rw [Option.forall]
    simp only [graph,Option.elim_none,Option.elim_some,abs_neg,Fin.forall_fin_succ,Fin.forall_fin_zero,
      and_true,oct,Set.mem_setOf_eq,Fin.sum_univ_three,Fin.succ_zero_eq_one,Fin.succ_one_eq_two,Fin.zero_eta,
      r0,r1,r2,abs_le]
    rcases le_total 0 (z 0) with h0|h0 <;> rcases le_total 0 (z 1) with h1|h1 <;>
      rcases le_total 0 (z 2) with h2|h2 <;>
      simp_all only [abs_of_nonneg,abs_of_nonpos] <;>
      constructor <;> intro h <;> (repeat' apply And.intro) <;> linarith
  ext y
  obtain ⟨z,rfl⟩ := (A.mulVecLin.equivOfDetNeZero d).surjective y
  exact ⟨fun ⟨x,hx,eq⟩ => eq ▸ (mem x).mpr hx,fun hz => ⟨z,(mem z).mp hz,rfl⟩⟩

theorem diagonal_three_volume : volume.real (diagonalSlice (Fin 3)) = 16/3 := by
  have o := MeasureTheory.volume_sum_rpow_le (ι := Fin 3) (p := 1) le_rfl 1
  have vo : volume oct = ENNReal.ofReal (4/3) := by
    convert o using 1 <;> norm_num [oct,Real.Gamma_nat_eq_factorial,Real.Gamma_add_one,Real.Gamma_one]
  rw [←oct_image,measureReal_def,Measure.addHaar_image_linearMap,vo]
  change (ENNReal.ofReal |LinearMap.det (Matrix.toLin' A)| * _).toReal=_
  rw [LinearMap.det_toLin']; norm_num [A,det_fin_three,ENNReal.toReal_mul]

/-- The maximum ratio of section volume to projected volume over all linear
retractions onto the diagonal three-plane of the four-cube is exactly 2/3. -/
theorem exact_two_thirds :
    IsGreatest {q : ℝ | ∃ P : (Option (Fin 3) → ℝ) →ₗ[ℝ] (Fin 3 → ℝ),
      (∀ z, P (graph z)=z) ∧ q=volume.real (diagonalSlice (Fin 3)) /
        volume.real (P '' cube (Option (Fin 3)))} (2/3) := by
  obtain ⟨⟨P,hP,eq⟩,floor⟩ := optimal_cube_projection (Fin 3)
  constructor
  · refine ⟨P,hP,?_⟩
    rw [←eq,diagonal_three_volume]; norm_num
  · rintro _ ⟨Q,hQ,rfl⟩
    have b := floor (show volume.real (Q '' cube (Option (Fin 3))) ∈ _ from ⟨Q,hQ,rfl⟩)
    norm_num at b
    rw [diagonal_three_volume,div_le_iff₀ (by linarith)]
    linarith

end Barrier
