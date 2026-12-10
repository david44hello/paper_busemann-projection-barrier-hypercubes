/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.OctahedralSlice
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic
/-! # Finite-difference cube section volumes -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open MeasureTheory Set Finset
open scoped Interval

private def box (n : ℕ) := Set.Icc (fun _ : Fin n => (-1:ℝ)) (fun _ => (1:ℝ))
private def bar (x : ℝ) := (Set.Icc (-1:ℝ) 1).indicator (fun _ => (1:ℝ)) x
private def window (n : ℕ) (t : ℝ) := ∫ x in box n, bar (t-∑ i,x i)

private theorem recurrence (n : ℕ) (t : ℝ) :
    window (n+1) t = ∫ s in (-1:ℝ)..1, window n (t-s) := by
  classical
  let e := (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n+1) => ℝ) 0).symm
  have hem : MeasurePreserving e := (volume_preserving_piFinSuccAbove (fun _ : Fin (n+1) => ℝ) 0).symm _
  have he : e ⁻¹' box (n+1) = Set.Icc (-1:ℝ) 1 ×ˢ box n :=
    ((Fin.insertNthOrderIso (fun _ => ℝ) (0 : Fin (n+1))).preimage_Icc _ _).trans (Icc_prod_eq _ _)
  have bi : IntegrableOn (fun x : Fin (n+1) → ℝ => bar (t-∑ i,x i)) (box (n+1)) := by
    have m : Measurable (fun x : Fin (n+1) → ℝ => t-∑ i,x i) := by fun_prop
    have eq : (fun x : Fin (n+1) → ℝ => bar (t-∑ i,x i)) =
        ((fun x : Fin (n+1) → ℝ => t-∑ i,x i) ⁻¹' Set.Icc (-1:ℝ) 1).indicator (fun _ => 1) := by
      ext x; simp [bar,Set.indicator,Set.mem_preimage]
    rw [eq]; exact (integrableOn_const (s := box (n+1)) isCompact_Icc.measure_lt_top.ne).indicator (m measurableSet_Icc)
  unfold window
  rw [←hem.map_eq,setIntegral_map_equiv,he,Measure.volume_eq_prod,setIntegral_prod,
      intervalIntegral.integral_of_le (by norm_num : (-1:ℝ)≤1),←integral_Icc_eq_integral_Ioc]
  · refine setIntegral_congr_fun measurableSet_Icc fun s _ => ?_
    apply setIntegral_congr_fun measurableSet_Icc; intro z _
    change bar (t-∑ i, (0 : Fin (n+1)).insertNth s z i) = _
    rw [Fin.sum_univ_succ]; simp [sub_sub]
  · rwa [←hem.integrableOn_comp_preimage e.measurableEmbedding,he,Measure.volume_eq_prod] at bi

private theorem window_one (t : ℝ) : window 1 t = max (t+2) 0 - 2*max t 0 + max (t-2) 0 := by
  rw [recurrence 0 t]
  have zero (u : ℝ) : window 0 u = bar u := by
    have m : volume.real (box 0)=1 := by simp [box,measureReal_def,Real.volume_Icc_pi]
    simp only [window,Finset.univ_eq_empty,Finset.sum_empty,sub_zero,setIntegral_const,m,one_smul]
  simp_rw [zero]
  rw [intervalIntegral.integral_of_le (by norm_num : (-1:ℝ)≤1),←integral_Icc_eq_integral_Ioc]
  have eq : (fun s : ℝ => bar (t-s)) = (Set.Icc (t-1) (t+1)).indicator (fun _ => 1) := by
    ext s; simp only [bar,Set.indicator,Set.mem_Icc]; split_ifs <;> grind
  rw [eq,setIntegral_indicator measurableSet_Icc, setIntegral_const,smul_eq_mul,mul_one,
      Set.Icc_inter_Icc,measureReal_def,Real.volume_Icc,ENNReal.toReal_ofReal']
  change max (min 1 (t+1) - max (-1) (t-1)) 0 = _
  grind [max_def,min_def]

def difference : ℕ → (ℝ → ℝ) → ℝ → ℝ
  | 0, f, t => f t
  | n+1, f, t => difference n f (t+1) - difference n f (t-1)

def positivePrimitive (n : ℕ) (t : ℝ) : ℝ := (max t 0)^n / n.factorial

private theorem continuous_primitive (n) : Continuous (positivePrimitive n) := by unfold positivePrimitive; fun_prop
private theorem continuous_diff (n) {f : ℝ → ℝ} (hf : Continuous f) : Continuous (difference n f) := by
  induction n with
  | zero => exact hf
  | succ n ih => exact (ih.comp (continuous_id.add_const 1)).sub (ih.comp (continuous_id.sub continuous_const))

private theorem primitive_deriv (n : ℕ) (hn : 0 < n) (t : ℝ) :
    HasDerivAt (positivePrimitive (n+1)) (positivePrimitive n t) t := by
  have poly (t : ℝ) : HasDerivAt (fun t : ℝ => t^(n+1)/(n+1).factorial) (t^n/n.factorial) t := by
    convert ((hasDerivAt_pow (n+1) t).div_const ((n+1).factorial : ℝ)) using 1
    rw [Nat.factorial_succ]; push_cast; field_simp <;> ring
  have right (ht : 0≤t) : HasDerivWithinAt (positivePrimitive (n+1)) (positivePrimitive n t) (Ici 0) t := by
    rw [positivePrimitive,max_eq_left ht]
    exact (poly t).hasDerivWithinAt.congr (fun x hx => by simp [positivePrimitive,max_eq_left hx]) (by simp [positivePrimitive,max_eq_left ht])
  have left (ht : t≤0) : HasDerivWithinAt (positivePrimitive (n+1)) (positivePrimitive n t) (Iic 0) t := by
    simp only [positivePrimitive,max_eq_right ht,zero_pow hn.ne',zero_div]
    exact (hasDerivWithinAt_const t (Iic 0) (0:ℝ)).congr (fun x hx => by simp [positivePrimitive,max_eq_right hx]) (by simp [positivePrimitive,max_eq_right ht])
  rcases lt_trichotomy t 0 with h|rfl|h
  · exact (left h.le).hasDerivAt (Iic_mem_nhds h)
  · have both := (left le_rfl).union (right le_rfl)
    simpa only [Iic_union_Ici,hasDerivWithinAt_univ] using both
  · exact (right h.le).hasDerivAt (Ici_mem_nhds h)

private theorem diff_deriv {f g : ℝ → ℝ} (der : ∀ t, HasDerivAt f (g t) t) (n : ℕ) (t : ℝ) :
    HasDerivAt (difference n f) (difference n g t) t := by
  induction n generalizing t with
  | zero => exact der t
  | succ n ih =>
    simpa only [difference,mul_one,sub_zero,Function.comp_def,Pi.sub_def,id_eq] using
      ((ih (t+1)).comp t ((hasDerivAt_id t).add_const 1)).sub ((ih (t-1)).comp t ((hasDerivAt_id t).sub_const 1))

private theorem spline (n : ℕ) (hn : 1 ≤ n) (t : ℝ) :
    window n t = difference (n+1) (positivePrimitive n) t := by
  induction n,hn using Nat.le_induction generalizing t with
  | base => rw [window_one]; simp [difference,positivePrimitive]; ring_nf
  | succ n hn ih =>
    rw [recurrence]
    simp_rw [ih]
    let F := difference (n+1) (positivePrimitive (n+1))
    let g := difference (n+1) (positivePrimitive n)
    have der (s : ℝ) : HasDerivAt (fun s => -F (t-s)) (g (t-s)) s := by
      simpa only [F,g,Function.comp_def,Pi.neg_def,id_eq,neg_mul,neg_neg,mul_neg,mul_one] using ((diff_deriv (primitive_deriv n hn) (n+1) (t-s)).comp s ((hasDerivAt_id s).const_sub t)).neg
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => der s)
      (((continuous_diff _ (continuous_primitive n)).comp (continuous_const.sub continuous_id)).intervalIntegrable ..)]
    dsimp [F,difference]; ring_nf

theorem diagonal_spline (n : ℕ) (hn : 0<n) :
    volume.real (diagonalSlice (Fin n)) = difference (n+1) (positivePrimitive n) 0 := by
  rw [←spline n hn]
  let S := {x : Fin n → ℝ | -(∑ i,x i) ∈ Set.Icc (-1:ℝ) 1}
  have eq : diagonalSlice (Fin n) = box n ∩ S := by
    ext z
    simp only [diagonalSlice,cube,graph,Set.mem_setOf_eq,Option.forall,Option.elim_none,Option.elim_some,
      box,Set.mem_inter_iff,Set.mem_Icc,S,Pi.le_def,abs_le,forall_and]
    tauto
  have hm : MeasurableSet S := (by fun_prop : Measurable (fun x : Fin n → ℝ => -(∑ i,x i))) measurableSet_Icc
  have h : (fun x : Fin n → ℝ => bar (0-∑ i,x i))= S.indicator (fun _ => 1) := by
    funext x; simp [S,bar,Set.indicator]
  rw [eq,window,h,setIntegral_indicator hm,setIntegral_const,smul_eq_mul,mul_one]

end Barrier
