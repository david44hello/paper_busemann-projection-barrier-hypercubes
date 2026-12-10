/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.Harmonics
public import Barrier.MeanGauge
public import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
import Mathlib.Tactic
/-! # The sharp cube mean gauge for the Euclidean sphere -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open Finset Set Metric MeasureTheory Real
open scoped RealInnerProductSpace Pointwise
universe u
variable {ι : Type u} [Fintype ι] [Nonempty ι] [DecidableEq ι]

private abbrev S (ι : Type*) [Fintype ι] := sphere (0 : Eucl ι) 1
private def angle (ι : Type*) [Fintype ι] := (volume : Measure (Eucl ι)).toSphere
private def turn (U : Eucl ι ≃ₗᵢ[ℝ] Eucl ι) : S ι ≃ₜ S ι :=
  U.toHomeomorph.subtype (fun x => by simp [mem_sphere_zero_iff_norm])

private theorem sphere_turn (U : Eucl ι ≃ₗᵢ[ℝ] Eucl ι) : MeasurePreserving (turn U) (angle ι) (angle ι) := by
  refine ⟨(turn U).continuous.measurable,Measure.ext fun s hs => ?_⟩
  rw [Measure.map_apply (turn U).continuous.measurable hs]
  rw [angle,Measure.toSphere_apply' _ ((turn U).continuous.measurable hs),Measure.toSphere_apply' _ hs]
  congr 1
  let I := Set.Ioo (0:ℝ) 1
  have eq : I • (Subtype.val '' (turn U ⁻¹' s)) = U ⁻¹' (I • (Subtype.val '' s)) := by
    ext x; constructor
    · rintro ⟨r,hr,_,⟨z,hz,rfl⟩,rfl⟩; exact ⟨r,hr,_,⟨turn U z,hz,rfl⟩,(U.map_smul r z.val).symm⟩
    · rintro ⟨r,hr,_,⟨z,hz,rfl⟩,eq⟩
      refine ⟨r,hr,_,⟨(turn U).symm z,?_,rfl⟩,?_⟩
      · simpa using hz
      · apply U.injective; rw [U.map_smul]; change r • U (U.symm z.val) = U x; rwa [U.apply_symm_apply]
  rw [eq]; exact U.measurePreserving.measure_preimage_emb U.toHomeomorph.measurableEmbedding _

private theorem coordinate (j : ι) :
    (∫ z : S ι, |z.val j| ∂angle ι) = (angle ι).real univ*marginal (Fintype.card ι) := by
  classical
  let n := Fintype.card ι
  have np : 0<(n:ℝ) := by dsimp [n]; exact_mod_cast Fintype.card_pos
  let a : ι → ℝ := Pi.single j 1
  have h := sphere_moment a (fun i => by by_cases hi : i=j <;> simp [a,Pi.single_apply,hi])
  have z := sphere_moment (fun _ : ι => (0:ℝ)) (by norm_num)
  have coord : angularMoment a=(∫ z : S ι, |z.val j| ∂angle ι) := by
    unfold angularMoment; apply integral_congr_ae; filter_upwards with z
    rw [←prod_erase_mul _ _ (mem_univ j)]
    have ones : ∏ i∈univ.erase j, |z.val i|^a i = 1 := prod_eq_one fun i hi => by simp [a,Pi.single_apply,(mem_erase.mp hi).1]
    simp [ones,a]
  have gp := Real.Gamma_pos_of_pos (show 0<((n:ℝ)+1)/2 by positivity)
  have sp := Real.sqrt_pos.mpr Real.pi_pos
  have gprod : (∏ i, Gamma ((a i+1)/2)) * √Real.pi = (√Real.pi)^n := by
    rw [←prod_erase_mul _ _ (mem_univ j)]
    have all : ∏ i∈univ.erase j,Gamma ((a i+1)/2)=(√Real.pi)^(n-1) := by
      calc
        _ = ∏ _i∈univ.erase j, √Real.pi := prod_congr rfl fun i hi => by simp [a,Pi.single_apply,(mem_erase.mp hi).1]; simpa only [one_div] using Real.Gamma_one_half_eq
        _ = _ := by simp [n]
    rw [all]; simp [a]
    rw [←pow_succ,Nat.sub_add_cancel (by exact Fintype.card_pos : 1≤n)] 
  rw [coord] at h
  have sumA : (∑ i,a i)=1 := by simp [a,Pi.single_apply]
  rw [sumA] at h
  have az : angularMoment (fun _ : ι => (0:ℝ))=(angle ι).real univ := by simp [angularMoment,angle]
  simp only [az,sum_const_zero,add_zero,zero_add,prod_const,card_univ,Real.Gamma_one_half_eq] at z
  unfold marginal; field_simp [sp.ne',gp.ne'] at *
  nlinarith [congrArg (fun v : ℝ => v*√Real.pi) h]

private theorem marginal_integral (b : Eucl ι) (j : ι) :
    (∫ z : S ι, |⟪b,z.val⟫| ∂angle ι)=(angle ι).real univ*marginal (Fintype.card ι)*‖b‖ := by
  let v := ‖b‖ • EuclideanSpace.single j (1:ℝ)
  have norm : ‖b‖=‖v‖ := by simp [v,norm_smul]
  let U := (ℝ ∙ (b-v))ᗮ.reflection
  have ub : U b=v := Submodule.reflection_sub norm
  have rot := (sphere_turn U).integral_comp (turn U).measurableEmbedding (fun z : S ι => |⟪v,z.val⟫|)
  have point (z : S ι) : |⟪v,(turn U z).val⟫|=|⟪b,z.val⟫| := by change |⟪v,U z.val⟫|=_; rw [←ub,U.inner_map_map]
  simp_rw [point] at rot
  rw [rot]
  simp only [v,real_inner_smul_left,EuclideanSpace.inner_single_left,map_one,one_mul,mul_one,abs_mul,abs_norm,integral_const_mul,coordinate]
  ring

/-- Theorem 3.1(3) on the actual normalized Haar sphere. -/
theorem spherical_cube_mean (ι : Type u) [Fintype ι] [DecidableEq ι] [Nonempty ι] :
    IsGreatest {m : ℝ | ∃ b : ι → Eucl ι, (∑ i,‖b i‖^2) ≤ Fintype.card ι ∧
      m = (∫ z : sphere (0 : Eucl ι) 1, ‖fun i => ⟪b i,z.val⟫‖ ∂(volume : Measure (Eucl ι)).toSphere) /
        (volume : Measure (Eucl ι)).toSphere.real univ} (√(Fintype.card ι:ℝ)*marginal (Fintype.card ι)) := by
  classical
  let j : ι := Classical.arbitrary ι
  let m := (angle ι).real univ
  have mp : 0<m := by
    dsimp [m,angle]; rw [Measure.toSphere_real_apply_univ,finrank_euclideanSpace]
    exact mul_pos (by exact_mod_cast Fintype.card_pos) (ENNReal.toReal_pos (Metric.measure_ball_pos _ _ one_pos).ne' measure_ball_lt_top.ne)
  have cp : 0<marginal (Fintype.card ι) := by
    unfold marginal; positivity [Gamma_pos_of_pos (show 0<(Fintype.card ι:ℝ)/2 by positivity),Gamma_pos_of_pos (show 0<((Fintype.card ι:ℝ)+1)/2 by positivity)]
  letI : IsFiniteMeasure (angle ι) := inferInstanceAs (IsFiniteMeasure (volume : Measure (Eucl ι)).toSphere)
  have integr (b : Eucl ι) : Integrable (fun z : S ι => ⟪b,z.val⟫) (angle ι) :=
    Continuous.integrable_of_hasCompactSupport (by fun_prop) (HasCompactSupport.of_compactSpace _)
  obtain ⟨⟨b,hb,eq⟩,bound⟩ := cube_mean_gauge (ι := ι) (angle ι) (fun z : S ι => z.val) (m*marginal (Fintype.card ι)) (mul_nonneg mp.le cp.le)
    (EuclideanSpace.single j 1) (by simp) integr (fun b => marginal_integral b j)
  constructor
  · exact ⟨b,hb,by change _ = (∫ z : S ι, ‖fun i => ⟪b i,z.val⟫‖ ∂angle ι)/m; rw [eq_div_iff mp.ne',←eq]; ring⟩
  · rintro _ ⟨r,hr,rfl⟩
    change (∫ z : S ι, ‖fun i => ⟪r i,z.val⟫‖ ∂angle ι)/m ≤ _
    rw [div_le_iff₀ mp]
    have le := bound (show (∫ z : S ι, ‖fun i => ⟪r i,z.val⟫‖ ∂angle ι) ∈ _ from ⟨r,hr,rfl⟩)
    nlinarith only [le]

end Barrier
