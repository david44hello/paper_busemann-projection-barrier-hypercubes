/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.FourierSlice
import Mathlib.Tactic
@[expose] public section
noncomputable section
namespace Barrier
open MeasureTheory Set Finset Filter
open scoped Topology
universe u v

private theorem compactCube (α : Type*) [Fintype α] : IsCompact (cube α) := by
  have eq : cube α=Set.Icc (fun _ => (-1:ℝ)) (fun _ => 1) := by ext x; simp [cube,Set.mem_Icc,Pi.le_def,abs_le,forall_and]
  rw [eq]; exact isCompact_Icc

/-- Arbitrary additional cube coordinates do not lower the minimum. -/
theorem extra_coordinates (ι : Type u) (κ : Type v) [Fintype ι] [DecidableEq ι] [Fintype κ] :
    IsLeast {q : ℝ | ∃ P : ((Option ι → ℝ) × (κ → ℝ)) →ₗ[ℝ] (ι → ℝ),
      (∀ z, P (graph z,0)=z) ∧ q=volume.real (P '' (cube (Option ι) ×ˢ cube κ))}
      (2^(Fintype.card ι)) := by
  classical
  obtain ⟨⟨Q,hQ,volQ⟩,low⟩ := optimal_cube_projection ι
  constructor
  · let P := Q.comp (LinearMap.fst ℝ (Option ι → ℝ) (κ → ℝ))
    have eq : P '' (cube (Option ι) ×ˢ cube κ) = Q '' cube (Option ι) := by
      ext y
      constructor
      · rintro ⟨⟨x,t⟩,hx,rfl⟩; exact ⟨x,hx.1,rfl⟩
      · rintro ⟨x,hx,rfl⟩; exact ⟨(x,0),⟨hx,fun i => by simp⟩,rfl⟩
    exact ⟨P,hQ,eq ▸ volQ⟩
  · rintro _ ⟨P,hP,rfl⟩
    let Q' := P.comp (LinearMap.inl ℝ (Option ι → ℝ) (κ → ℝ))
    have lo := low (show volume.real (Q' '' cube (Option ι)) ∈ _ from ⟨Q',hP,rfl⟩)
    apply lo.trans (measureReal_mono ?_ ?_)
    · rintro _ ⟨x,hx,rfl⟩; exact ⟨(x,0),⟨hx,fun i => by simp⟩,rfl⟩
    · exact ((compactCube (Option ι)).prod (compactCube κ) |>.image P.continuous_of_finiteDimensional).measure_lt_top.ne

/-- The exact ceiling for every positive section dimension and every
number of inactive coordinates, with the integral in its printed normalization. -/
theorem diagonal_projection_ceiling (k m : ℕ) (hk : 0<k) :
    IsGreatest {q : ℝ | ∃ P : ((Option (Fin k) → ℝ) × (Fin m → ℝ)) →ₗ[ℝ] (Fin k → ℝ),
      (∀ z, P (graph z,0)=z) ∧ q=volume.real (diagonalSlice (Fin k)) /
        volume.real (P '' (cube (Option (Fin k)) ×ˢ cube (Fin m)))} (sincCeiling (k+1)) := by
  have ex := extra_coordinates (Fin k) (Fin m)
  rw [Fintype.card_fin] at ex
  rw [←diagonal_fourier k hk]
  obtain ⟨⟨P,hP,volP⟩,low⟩ := ex
  constructor
  · exact ⟨P,hP,by rw [←volP]⟩
  · rintro _ ⟨Q,hQ,rfl⟩
    apply div_le_div_of_nonneg_left measureReal_nonneg (by positivity)
    exact low (show volume.real (Q '' _) ∈ _ from ⟨Q,hQ,rfl⟩)

/-- Integral and geometric normalizations at the first intermediate dimension. -/
theorem sinc_four : sincCeiling 4 = 2/3 := by
  have h := diagonal_fourier 3 (by decide)
  rw [diagonal_three_volume] at h
  norm_num at h; linarith

/-- The exact finite-difference evaluation underlying the ceiling. -/
theorem ceiling_spline (k : ℕ) (hk : 0<k) :
    sincCeiling (k+1)=difference (k+1) (positivePrimitive k) 0 / 2^k := by
  rw [←diagonal_fourier _ hk,diagonal_spline _ hk]

end Barrier
