/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic
/-! # Diagonal hub optimization, Theorem 6.1(3) -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Set Real
universe u
variable {ι : Type u} [Fintype ι] [Nonempty ι] [DecidableEq ι]

def hubCost (a τ b : ι → ℝ) := ∑ i, 1/(a i * √(τ i + a i*b i))

private theorem tangent {x y : ℝ} (hx : 0<x) (hy : 0<y) :
    1/√y - 1/√x ≤ (x-y)/(2*y*√y) := by
  let u := √x
  let v := √y
  have hu : 0<u := Real.sqrt_pos.mpr hx
  have hv : 0<v := Real.sqrt_pos.mpr hy
  have ux : u^2=x := Real.sq_sqrt hx.le
  have vy : v^2=y := Real.sq_sqrt hy.le
  change 1/v-1/u ≤ (x-y)/(2*y*v)
  rw [←ux,←vy]
  field_simp
  nlinarith [mul_nonneg (sq_nonneg (u-v)) (show 0≤u+2*v by linarith)]

/-- The exact water-filling solution in any finite dimension. Coordinates
with threshold below the water level receive all the positive allocations.
The hypotheses correspond to A₄=a³ and τ=Ã/a² in the paper. -/
theorem hub_water_filling (a τ : ι → ℝ) (ha : ∀ i, 0<a i) (ht : ∀ i, 0<τ i) :
    ∃ level : ℝ, 0<level ∧
      let b := fun i => max (level-τ i) 0 / a i
      let S := univ.filter (fun i => τ i < level)
      (∑ i,b i)=1 ∧ (∀ i, 0<b i ↔ i∈S) ∧
      level=(1+∑ i∈S,τ i/a i)/(∑ i∈S,1/a i) ∧
      (∀ y : ι → ℝ, (∀ i, 0≤y i) → (∑ i,y i)=1 → hubCost a τ b ≤ hubCost a τ y) ∧
      hubCost a τ b = (∑ i∈S,1/a i)/√level + ∑ i∈Sᶜ, 1/(a i*√(τ i)) := by
  classical
  let L (t : ℝ) := ∑ i, max (t-τ i) 0/a i
  have cont : Continuous L := by unfold L; fun_prop
  let j : ι := Classical.arbitrary ι
  have l0 : L 0=0 := by unfold L; apply sum_eq_zero; intro i _; simp [max_eq_right (neg_nonpos.mpr (ht i).le)]
  have high : 1 ≤ L (τ j+a j) := by
    have b := single_le_sum (f := fun i => max (τ j+a j-τ i) 0/a i)
      (fun i _ => div_nonneg (le_max_right ..) (ha i).le) (mem_univ j)
    simpa [L,max_eq_left (ha j).le,(ha j).ne'] using b
  obtain ⟨t,_,h⟩ := intermediate_value_Icc (show 0≤τ j+a j by positivity [ht j,ha j]) cont.continuousOn
    (show (1:ℝ) ∈ Set.Icc (L 0) (L (τ j+a j)) from ⟨by rw [l0]; norm_num,high⟩)
  let b (i) := max (t-τ i) 0/a i
  let S := univ.filter fun i => τ i < t
  have b0 (i) : 0≤b i := div_nonneg (le_max_right ..) (ha i).le
  have active (i) : 0<b i ↔ i∈S := by simp [b,S,div_pos_iff_of_pos_right (ha i)]
  have eqsum : ∑ i,b i=1 := h
  have ex : S.Nonempty := by
    by_contra! em
    have zz (i) : b i=0 := by have := active i; rw [em] at this; simp at this; linarith [b0 i]
    simp [zz] at eqsum
  obtain ⟨i,hi⟩ := ex
  have tp : 0<t := (ht i).trans (mem_filter.mp hi).2
  have zero (i) (hn : i∉S) : b i=0 := le_antisymm (not_lt.mp (fun hh => hn ((active i).mp hh))) (b0 i)
  have split : ∑ i∈S,b i=1 := by rw [←eqsum]; exact (sum_subset (subset_univ _) (fun i _ hn => zero i hn)).symm.symm
  have denom : 0 < ∑ i∈S, 1/a i := sum_pos (fun i _ => by positivity [ha i]) ⟨i,hi⟩
  have level : t=(1+∑ i∈S,τ i/a i)/(∑ i∈S,1/a i) := by
    rw [eq_div_iff denom.ne',mul_sum]
    calc
      _ = ∑ i∈S,(b i+τ i/a i) := by
        apply sum_congr rfl; intro i hi
        rw [show b i=(t-τ i)/a i by simp [b,max_eq_left (sub_nonneg.mpr (mem_filter.mp hi).2.le)]]
        ring
      _ = _ := by rw [sum_add_distrib,split]
  have height (i) : τ i + a i*b i = max t (τ i) := by
    dsimp [b]; rw [mul_div_cancel₀ _ (ha i).ne']; rcases le_total (τ i) t with hi|hi <;>
      simp [max_eq_left,max_eq_right,hi,sub_nonneg.mpr,sub_nonpos.mpr] <;> grind [max_def]
  refine ⟨t,tp,eqsum,active,level,?_,?_⟩
  · intro y hy sumY
    have part (i) : 1/(a i*√(τ i+a i*b i)) - 1/(a i*√(τ i+a i*y i)) ≤ (y i-b i)/(2*t*√t) := by
      let m := max t (τ i)
      have hm : 0<m := tp.trans_le (le_max_left ..)
      have hpos : 0<τ i+a i*y i := add_pos_of_pos_of_nonneg (ht i) (mul_nonneg (ha i).le (hy i))
      have lin := div_le_div_of_nonneg_right (tangent hpos hm) (ha i).le
      calc
        _ ≤ (y i-b i)/(2*m*√m) := by
          rw [height]
          convert lin using 1 <;> field_simp [ne_of_gt (ha i),hm.ne',(Real.sqrt_pos.mpr hm).ne',
            (Real.sqrt_pos.mpr hpos).ne'] <;> nlinarith [height i]
        _ ≤ _ := by
          by_cases hi : τ i≤t
          · simp [m,max_eq_left hi]
          · have zz := zero i (by simp [S]; linarith)
            rw [zz,sub_zero]
            apply div_le_div_of_nonneg_left (hy i) (by positivity)
            gcongr <;> exact le_max_left ..
    have e := sum_le_sum (s := univ) fun i _ => part i
    rw [←sum_div,sum_sub_distrib,sum_sub_distrib,eqsum,sumY,sub_self,zero_div,sub_nonpos] at e
    exact e
  · unfold hubCost; rw [←sum_add_sum_compl S]
    congr 1
    · rw [sum_div]; apply sum_congr rfl; intro j hj
      rw [height,max_eq_left (mem_filter.mp hj).2.le]; ring
    · apply sum_congr rfl; intro j hj; change 1/(a j*√(τ j+a j*b j))=_; rw [zero j (mem_compl.mp hj)]; simp

end Barrier
