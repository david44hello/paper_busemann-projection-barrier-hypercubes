/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
public import Mathlib.MeasureTheory.Measure.Real
public import Mathlib.LinearAlgebra.Matrix.SchurComplement
import Mathlib.Tactic
/-! # Diagonal hyperplane projections in a volume chart -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Set Matrix MeasureTheory
universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι]

def cube (ι : Type*) : Set (ι → ℝ) := {x | ∀ i, |x i| ≤ 1}

def graph (z : ι → ℝ) : Option ι → ℝ := fun i => i.elim (-(∑ j, z j)) z

def project (v : ι → ℝ) (x : Option ι → ℝ) : ι → ℝ :=
  fun i => x (some i) + (∑ j, x j)*v i

def projMap (v : ι → ℝ) : (Option ι → ℝ) →ₗ[ℝ] (ι → ℝ) where
  toFun := project v
  map_add' x y := by ext i; simp [project,sum_add_distrib,add_mul]; ring
  map_smul' r x := by ext i; simp [project,Finset.mul_sum,←Finset.mul_sum]; ring

private def w (v : ι → ℝ) : Option ι → ℝ := fun i => i.elim (1+∑ j,v j) (fun j => -v j)

theorem projection_normal_form (P : (Option ι → ℝ) →ₗ[ℝ] (ι → ℝ))
    (retract : ∀ z, P (graph z)=z) : ∃ v, ∀ x, P x=project v x := by
  let e : Option ι → ℝ := Pi.single none 1
  refine ⟨P e,fun x => ?_⟩
  let z (i : ι) := x (some i)
  have decomp : x = graph z + (∑ j, x j) • e := by
    ext i
    cases i <;> simp [graph,e,z,Fintype.sum_option,Pi.single_apply]
  calc
    P x = P (graph z + (∑ j, x j) • e) := congrArg P decomp
    _ = _ := by rw [map_add,map_smul,retract]; rfl

private def endpoint (x : ℝ) := if 0 ≤ x then (1:ℝ) else -1
private def base (a : Option ι) (s : ℝ) (z : ι → ℝ) : Option ι → ℝ :=
  match a with
  | none => fun i => i.elim s z
  | some j => fun i => i.elim (z j) (Function.update z j s)

private theorem base_sum (j : ι) (s : ℝ) (z : ι → ℝ) :
    ∑ i, base (some j) s z i = s + ∑ i,z i := by
  simp only [base,Fintype.sum_option,Option.elim_none,Option.elim_some]
  rw [←univ.add_sum_erase _ (mem_univ j),←univ.add_sum_erase z (mem_univ j)]
  simp only [Function.update_self]
  have eq : ∑ i ∈ univ.erase j, Function.update z j s i = ∑ i ∈ univ.erase j, z i :=
    sum_congr rfl fun i hi => Function.update_of_ne (mem_erase.mp hi).1 ..
  rw [eq]; ring

private def facetMatrix (v : ι → ℝ) : Option ι → Matrix ι ι ℝ
  | none => 1 + replicateCol Unit v * replicateRow Unit (fun _ : ι => (1:ℝ))
  | some j => (1 : Matrix ι ι ℝ).updateCol j v * (1 : Matrix ι ι ℝ).updateRow j (fun _ => 1)

private theorem facet_det (v : ι → ℝ) (a : Option ι) : |(facetMatrix v a).det|=|w v a| := by
  cases a with
  | none => simp [facetMatrix,w,det_one_add_replicateCol_mul_replicateRow,dotProduct]
  | some j =>
    have col := det_updateCol_sum (1 : Matrix ι ι ℝ) j v
    have row := det_updateRow_sum (1 : Matrix ι ι ℝ) j (fun _ => (1:ℝ))
    simp [Matrix.one_apply,smul_eq_mul] at col
    have er : (∑ i : ι, (1 : ℝ) • (1 : Matrix ι ι ℝ) i) = fun _ => 1 := by
      funext k
      rw [Finset.sum_apply]
      simp [Matrix.one_apply]
    rw [er] at row
    simp [facetMatrix,w,det_mul,col,row]

private theorem facet_affine (v : ι → ℝ) (a : Option ι) (s : ℝ) (z : ι → ℝ) :
    project v (base a s z) = project v (base a s 0) + (facetMatrix v a).mulVec z := by
  ext i
  cases a with
  | none =>
    simp [project,base,Fintype.sum_option,facetMatrix,Matrix.add_mulVec,Matrix.mulVec,mul_apply,
      Matrix.one_apply,dotProduct,mul_add,add_mul,sum_add_distrib,←mul_sum]
    ring
  | some j =>
    have r : ((1 : Matrix ι ι ℝ).updateRow j (fun _ => 1)).mulVec z =
        Function.update z j (∑ l,z l) := by
      ext l
      by_cases h : l=j <;> simp [Matrix.mulVec,dotProduct,Matrix.updateRow_apply,Matrix.one_apply,h]
    rw [facetMatrix,←Matrix.mulVec_mulVec,r]
    simp only [project,base_sum,Pi.zero_apply,sum_const_zero,add_zero,Pi.add_apply]
    change Function.update z j s i + (s+∑ l,z l)*v i =
      Function.update (0 : ι → ℝ) j s i + s*v i + _
    change _ = _ + ∑ l, ((1 : Matrix ι ι ℝ).updateCol j v) i l * Function.update z j (∑ k,z k) l
    rw [←univ.add_sum_erase (fun l => ((1 : Matrix ι ι ℝ).updateCol j v) i l * Function.update z j (∑ k,z k) l) (mem_univ j)]
    simp only [Matrix.updateCol_self,Function.update_self]
    have es : (∑ l ∈ univ.erase j, (1 : Matrix ι ι ℝ).updateCol j v i l *
        Function.update z j (∑ q,z q) l) = ∑ l ∈ univ.erase j, (if i=l then z l else 0) := by
      apply sum_congr rfl; intro l hl
      simp [Matrix.updateCol_ne (mem_erase.mp hl).1,Function.update_of_ne (mem_erase.mp hl).1,Matrix.one_apply,ite_mul]
    rw [es]
    by_cases h : i=j <;> simp [h,Function.update_apply,Finset.sum_ite_eq] <;> ring

private def openCube (ι : Type*) := Set.univ.pi (fun _ : ι => Set.Ioo (-1:ℝ) 1)
private def patch (v : ι → ℝ) (a : Option ι) : Set (ι → ℝ) :=
  if w v a=0 then ∅ else (fun z => project v (base a (endpoint (w v a)) z)) '' openCube ι

private theorem kernel_diff {x y : Option ι → ℝ} {v : ι → ℝ} (h : project v x=project v y) (a : Option ι) :
    x a-y a = ((∑ j,x j)-(∑ j,y j))*w v a := by
  have point (i : ι) : x (some i)-y (some i) = ((∑ j,x j)-(∑ j,y j))*(-v i) := by
    have e := congrFun h i; change _ + _*_ = _ + _*_ at e; linarith
  cases a with
  | some i => exact point i
  | none =>
    have e := Finset.sum_congr (s₁ := univ) rfl (fun i _ => point i)
    rw [sum_sub_distrib,←mul_sum,sum_neg_distrib] at e
    simp only [w,Option.elim_none]
    simp only [Fintype.sum_option] at *
    linarith

private theorem at_base (a : Option ι) (s : ℝ) (z : ι → ℝ) : base a s z a=s := by
  cases a <;> simp [base]

private theorem other_base (a b : Option ι) (h : b≠a) (s : ℝ) (z : ι → ℝ)
    (hz : z ∈ openCube ι) : |base a s z b| < 1 := by
  have zlt (i : ι) := abs_lt.mpr (show -1<z i ∧ z i<1 from hz i (Set.mem_univ _))
  cases a <;> cases b <;> simp_all [base,Function.update_apply]

private theorem side {w t x : ℝ} (non : w≠0) (hx : |x|<1) (h : endpoint w-x=t*w) : 0<t := by
  rcases lt_or_gt_of_ne non with neg | pos
  · have := (abs_lt.mp hx).1
    rw [endpoint,if_neg neg.not_ge] at h
    by_contra! hn; nlinarith [mul_nonneg_of_nonpos_of_nonpos hn neg.le]
  · have := (abs_lt.mp hx).2
    rw [endpoint,if_pos pos.le] at h
    by_contra! hn; nlinarith [mul_nonpos_of_nonpos_of_nonneg hn pos.le]

private theorem disjoint_patch (v : ι → ℝ) : Pairwise (fun i j => Disjoint (patch v i) (patch v j)) := by
  intro a b ne
  by_cases na : w v a=0
  · simp [patch,na]
  by_cases nb : w v b=0
  · simp [patch,nb]
  rw [Set.disjoint_left]; simp only [patch,if_neg na,if_neg nb]
  rintro _ ⟨x,hx,rfl⟩ ⟨y,hy,he⟩
  have l := kernel_diff he.symm a
  have r := kernel_diff he b
  rw [at_base] at l r
  have l' := side na (other_base b a ne _ y hy) l
  have r' := side nb (other_base a b ne.symm _ x hx) r
  linarith

private theorem cube_eq_Icc (ι : Type*) : cube ι = Icc (fun _ => (-1:ℝ)) (fun _ => 1) := by
  ext x; simp only [cube,mem_setOf_eq,Set.mem_Icc,Pi.le_def,abs_le,forall_and]

theorem cube_volume (ι : Type u) [Fintype ι] : volume.real (cube ι) = 2^(Fintype.card ι) := by
  rw [cube_eq_Icc,measureReal_def,Real.volume_Icc_pi]
  norm_num

private theorem patch_volume (v : ι → ℝ) (a : Option ι) :
    MeasurableSet (patch v a) ∧ volume.real (patch v a)=|w v a| *2^(Fintype.card ι) := by
  classical
  by_cases hw : w v a=0
  · simp [patch,hw]
  let A := facetMatrix v a
  let f := A.mulVecLin
  have d : |LinearMap.det f|=|w v a| := by
    change |LinearMap.det (Matrix.toLin' A)|=_
    rw [LinearMap.det_toLin']; exact facet_det _ _
  have nz : LinearMap.det f≠0 := by intro h; rw [h,abs_zero] at d; exact hw (abs_eq_zero.mp d.symm)
  let e := (f.equivOfDetNeZero nz).toContinuousLinearEquiv
  let t := project v (base a (endpoint (w v a)) 0)
  have eq : patch v a = (t+·) '' (f '' openCube ι) := by
    rw [patch,if_neg hw,Set.image_image]
    exact image_congr fun x _ => facet_affine _ _ _ _
  have op : IsOpen (f '' openCube ι) := e.isOpenMap _ (isOpen_set_pi finite_univ fun _ _ => isOpen_Ioo)
  rw [eq]
  refine ⟨((Homeomorph.addLeft t).isOpenMap _ op).measurableSet,?_⟩
  have trans (S : Set (ι → ℝ)) : (t+·) '' S = (-t+·) ⁻¹' S := by
    ext x; constructor
    · rintro ⟨y,hy,rfl⟩; simpa using hy
    · intro hx; exact ⟨-t+x,hx,by simp⟩
  rw [measureReal_def,trans,measure_preimage_add,Measure.addHaar_image_linearMap,d]
  simp only [openCube,volume_pi_pi,Real.volume_Ioo,sub_neg_eq_add]
  norm_num [ENNReal.toReal_mul,abs_nonneg]

/-- Every linear retraction onto the sum-zero hyperplane sends the cube to
a body with chart volume at least 2^k. The sharper lower bound records all
signed projected facet minors. -/
theorem projected_cube_floor (v : ι → ℝ) :
    (|1+∑ i,v i| + ∑ i,|v i|)*2^(Fintype.card ι) ≤ volume.real (project v '' cube (Option ι)) := by
  classical
  have inside (a) : patch v a ⊆ project v '' cube (Option ι) := by
    by_cases h : w v a=0
    · simp [patch,h]
    rw [patch,if_neg h]
    rintro _ ⟨x,hx,rfl⟩
    refine ⟨_,fun b => ?_,rfl⟩
    by_cases e : b=a
    · subst b; simp [at_base,endpoint]; split <;> norm_num
    · exact (other_base _ _ e _ _ hx).le
  have compact : IsCompact (project v '' cube (Option ι)) :=
    (cube_eq_Icc _ ▸ isCompact_Icc).image (projMap v).continuous_of_finiteDimensional
  have fin : volume (project v '' cube (Option ι))≠⊤ := compact.measure_lt_top.ne
  have m := measureReal_mono (iUnion_subset inside) fin
  rw [measureReal_iUnion_fintype (disjoint_patch v) (fun a => (patch_volume v a).1)
    (fun a => (measure_mono (inside a)).trans_lt fin.lt_top |>.ne)] at m
  simp_rw [(patch_volume _ _).2] at m
  simpa only [←sum_mul,Fintype.sum_option,w,Option.elim_none,Option.elim_some,abs_neg] using m

/-- The minimum of the chart volumes for all linear retractions is attained.
The chart drops one coordinate of the diagonal slice. -/
theorem optimal_cube_projection (ι : Type u) [Fintype ι] [DecidableEq ι] :
    IsLeast {q : ℝ | ∃ P : (Option ι → ℝ) →ₗ[ℝ] (ι → ℝ), (∀ z, P (graph z)=z) ∧
      q=volume.real (P '' cube (Option ι))} (2^(Fintype.card ι)) := by
  constructor
  · refine ⟨projMap 0,by intro z; ext i; simp [projMap,project,graph],?_⟩
    rw [←cube_volume ι]
    congr 1
    ext y; constructor
    · intro hy
      refine ⟨fun j => j.elim 0 y,?_,?_⟩
      · intro j; cases j <;> simp_all [cube]
      · ext i; simp [projMap,project]
    · rintro ⟨x,hx,rfl⟩
      exact fun i => by simpa [projMap,project] using hx (some i)
  · rintro _ ⟨P,h,rfl⟩
    obtain ⟨v,hv⟩ := projection_normal_form P h
    have eq : P=projMap v := LinearMap.ext hv
    subst P
    apply le_trans _ (projected_cube_floor v)
    have ab := Finset.abs_sum_le_sum_abs v univ
    have tr := abs_sub (1+∑ i,v i) (∑ i,v i)
    have b : (1:ℝ) ≤ |1+∑ i,v i| + ∑ i,|v i| := by simp only [add_sub_cancel_right,abs_one] at tr; linarith
    simpa using mul_le_mul_of_nonneg_right b (show 0 ≤ (2:ℝ)^(Fintype.card ι) by positivity)

end Barrier
