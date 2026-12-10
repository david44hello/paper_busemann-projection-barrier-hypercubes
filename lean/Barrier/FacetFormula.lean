/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.Projection
import all Barrier.Projection
import Mathlib.Tactic
/-! # Full projected volume and the orthogonal minimizer -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open Finset Set Matrix MeasureTheory
universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι]

private def closedPatch (v : ι → ℝ) (a : Option ι) :=
  (fun z => project v (base a (endpoint (w v a)) z)) '' cube ι

private theorem cover (v : ι → ℝ) :
    project v '' cube (Option ι) ⊆ ⋃ a,closedPatch v a := by
  classical
  rintro _ ⟨x,hx,rfl⟩
  let S := univ.filter fun j => w v j≠0
  have total : (∑ a,w v a)=1 := by simp [Fintype.sum_option,w,sum_neg_distrib]
  have nonempty : S.Nonempty := by
    by_contra! em
    have zz (j) : w v j=0 := by by_contra h; have hh : j∈S := mem_filter.mpr ⟨mem_univ _,h⟩; simp [em] at hh
    simp [zz] at total
  let time (j) := (endpoint (w v j)-x j)/w v j
  obtain ⟨a,ha,minimal⟩ := Finset.exists_min_image S time nonempty
  have nz := (mem_filter.mp ha).2
  have positive (j : Option ι) : 0 ≤ time j := by
    rcases lt_trichotomy (w v j) 0 with hn|hz|hp
    · apply div_nonneg_of_nonpos _ hn.le
      simp only [endpoint,if_neg hn.not_ge]; linarith [(abs_le.mp (hx j)).1]
    · simp [time,hz]
    · apply div_nonneg _ hp.le
      simp only [endpoint,if_pos hp.le]; linarith [(abs_le.mp (hx j)).2]
  let y (j) := x j+time a*w v j
  have sat : y a=endpoint (w v a) := by simp [y,time,nz]
  have mem : y∈cube (Option ι) := by
    intro j
    rw [abs_le]
    by_cases z : w v j=0
    · simpa [y,z] using abs_le.mp (hx j)
    have t := minimal j (mem_filter.mpr ⟨mem_univ _,z⟩)
    rcases lt_or_gt_of_ne z with hn|hp
    · have le := (le_div_iff_of_neg hn).mp t
      simp only [endpoint,if_neg hn.not_ge] at le
      dsimp [y]; constructor <;> linarith [(abs_le.mp (hx j)).2,mul_nonpos_of_nonneg_of_nonpos (positive a) hn.le]
    · have le := (le_div_iff₀ hp).mp t
      simp only [endpoint,if_pos hp.le] at le
      dsimp [y]; constructor <;> linarith [(abs_le.mp (hx j)).1,mul_nonneg (positive a) hp.le]
  have same : project v y=project v x := by
    funext i
    simp only [project,y,sum_add_distrib,←mul_sum,total,mul_one]
    change x (some i)+time a*(-v i)+_= _; ring
  apply mem_iUnion.mpr; use a; rw [←same]
  cases a with
  | none =>
    refine ⟨fun i => y (some i),fun i => mem (some i),?_⟩
    apply congrArg (project v); funext j; cases j <;> simp_all [base]
  | some j =>
    let z := Function.update (fun i => y (some i)) j (y none)
    have hz : z∈cube ι := by intro i; by_cases h : i=j <;> simp [z,h,mem none,mem (some i)]
    refine ⟨z,hz,?_⟩
    apply congrArg (project v); funext q; cases q with
    | none => simp [base,z]
    | some i => by_cases h : i=j <;> simp_all [base,z,Function.update_apply]

/-- The exact zonotope formula for every direction of retraction, including
directions parallel to a cube facet. -/
theorem projected_cube_volume (v : ι → ℝ) :
    volume.real (project v '' cube (Option ι)) = (|1+∑ i,v i| + ∑ i,|v i|)*2^(Fintype.card ι) := by
  classical
  have compact (a) : IsCompact (closedPatch v a) := by
    unfold closedPatch
    apply (show IsCompact (cube ι) by rw [cube_eq_Icc]; exact isCompact_Icc).image
    rw [show (fun z => project v (base a (endpoint (w v a)) z)) = _ from funext (facet_affine v a _)]; exact continuous_const.add (facetMatrix v a).mulVecLin.continuous_of_finiteDimensional
  have eq (a) : volume.real (closedPatch v a)=|w v a| * 2^(Fintype.card ι) := by
    let f := (facetMatrix v a).mulVecLin
    let c := project v (base a (endpoint (w v a)) 0)
    have s : closedPatch v a = (-c+·) ⁻¹' (f '' cube ι) := by
      ext x; constructor
      · rintro ⟨z,hz,rfl⟩; exact ⟨z,hz,by change f z= -c+project v (base a (endpoint (w v a)) z); rw [facet_affine]; change f z= -c+(c+f z); abel⟩
      · rintro ⟨z,hz,eq⟩; refine ⟨z,hz,?_⟩; change project v (base a (endpoint (w v a)) z)=x; rw [facet_affine]; change c+f z=x; change f z= -c+x at eq; rw [eq]; simp
    rw [s,measureReal_def,measure_preimage_add,Measure.addHaar_image_linearMap,ENNReal.toReal_mul,
      ENNReal.toReal_ofReal (abs_nonneg _),←measureReal_def,cube_volume]
    change |LinearMap.det (Matrix.toLin' (facetMatrix v a))| * _=_
    rw [LinearMap.det_toLin',facet_det]
  refine le_antisymm ?_ (projected_cube_floor v)
  have fin : volume (⋃ a,closedPatch v a)≠⊤ := (isCompact_iUnion compact).measure_lt_top.ne
  have h := (measureReal_mono (cover v) fin).trans (measureReal_iUnion_fintype_le (closedPatch v))
  simp_rw [eq] at h
  simpa [←sum_mul,Fintype.sum_option,w] using h

/-- The orthogonal retraction subtracts the same mean from every
coordinate, and attains the optimal projected volume. -/
theorem orthogonal_minimizer (ι : Type u) [Fintype ι] [DecidableEq ι] :
    let n := (Fintype.card ι : ℝ)
    let v := fun _ : ι => -(1/(n+1))
    (∀ x : Option ι → ℝ, ∀ j, graph (project v x) j = x j - (∑ a,x a)/(n+1)) ∧
      volume.real (project v '' cube (Option ι))=2^(Fintype.card ι) := by
  let n := (Fintype.card ι : ℝ)
  have nn : 0≤n := Nat.cast_nonneg _
  have np : 0<n+1 := by linarith
  dsimp only
  constructor
  · intro x j
    cases j with
    | some i => simp [graph,project,div_eq_mul_inv]; ring
    | none =>
      simp only [graph,Option.elim_none,project,sum_add_distrib,sum_const,card_univ,nsmul_eq_mul,Fintype.sum_option]
      field_simp; ring
  · rw [projected_cube_volume]
    simp only [sum_const,card_univ,nsmul_eq_mul,abs_neg,abs_of_pos (one_div_pos.mpr np)]
    change (|1+n* -(1/(n+1))|+n*|1/(n+1)|)*_=_
    rw [abs_of_pos (one_div_pos.mpr np)]
    rw [show 1+n* -(1/(n+1))=1/(n+1) by field_simp; ring, abs_of_pos (one_div_pos.mpr np)]
    field_simp; ring

end Barrier
