/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Data.Real.Basic
import Mathlib.Tactic
/-! # Exterior-square cancellations in the cubic-harmonic energy -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Matrix
universe u v w
variable {k : Type u} {c : Type v} {r : Type w} [Fintype k] [Fintype c] [Fintype r]

private theorem pair_sum {α : Type*} [Fintype α] (f g : α → ℝ) :
    (∑ i,f i)*(∑ j,g j)=∑ i,∑ j,f i*g j := by rw [sum_mul]; simp only [mul_sum]

/-- The Plücker condition eliminates the divergence-minus-trace-square
term pointwise for every Jacobian of a vector-valued tilt. -/
theorem hodge_cancellation (B : r → Matrix c k ℝ) (wt : r → ℝ)
    (cal : ∀ a b i j, (∑ p, wt p*(B p a i*B p b j-B p a j*B p b i))=0)
    (J : Matrix c k ℝ) :
    (∑ p, wt p*(((B p)ᵀ * J).trace^2 -
      (∑ i, ∑ j, ((B p)ᵀ * J) i j*((B p)ᵀ * J) j i)))=0 := by
  classical
  let F (p : r) (i j : k) (a b : c) :=
    wt p*(B p a i*B p b j-B p a j*B p b i)*(J a i*J b j)
  have expand (p) : wt p*(((B p)ᵀ * J).trace^2 -
      (∑ i, ∑ j, ((B p)ᵀ * J) i j*((B p)ᵀ * J) j i))=
      ∑ i,∑ j,∑ a,∑ b,F p i j a b := by
    let A := (B p)ᵀ * J
    have tr : A.trace^2=∑ i,∑ j,A i i*A j j := by rw [pow_two,Matrix.trace]; exact pair_sum A.diag A.diag
    change wt p*(A.trace^2 - (∑ i,∑ j,A i j*A j i))=_
    rw [tr]
    simp only [←sum_sub_distrib,mul_sum]
    apply sum_congr rfl; intro i _
    apply sum_congr rfl; intro j _
    dsimp only [A,Matrix.mul_apply,Matrix.transpose_apply]
    rw [pair_sum (fun a => B p a i*J a i) (fun b => B p b j*J b j),pair_sum (fun a => B p a i*J a j) (fun b => B p b j*J b i),sum_comm (f := fun a b => B p a i*J a j*(B p b j*J b i))]
    simp only [←sum_sub_distrib,mul_sum]
    apply sum_congr rfl; intro a _
    apply sum_congr rfl; intro b _
    dsimp [F]; ring
  simp_rw [expand]
  rw [sum_comm]; apply sum_eq_zero; intro i _
  rw [sum_comm]; apply sum_eq_zero; intro j _
  rw [sum_comm]; apply sum_eq_zero; intro a _
  rw [sum_comm]; apply sum_eq_zero; intro b _
  simp [F,←sum_mul,cal]

/-- Elimination of the redundant radial coordinate in the overcomplete
tangent frame, with a positive diagonal metric and the exact optimal shift. -/
theorem tangent_weighted_minimum (u h m : k → ℝ) (hm : ∀ i, 0<m i)
    (unit : (∑ i, u i^2)=1) :
    let A := ∑ i, m i*u i^2
    let C := ∑ i, m i*u i*h i
    let G := fun t : ℝ => ∑ i, m i*(h i+t*u i)^2
    0<A ∧ IsLeast (Set.range G) (G 0-C^2/A) ∧
      ∀ t, G t=(G 0-C^2/A) + A*(t+C/A)^2 := by
  classical
  let A := ∑ i,m i*u i^2
  let C := ∑ i,m i*u i*h i
  let G (t : ℝ) := ∑ i,m i*(h i+t*u i)^2
  have ex : ∃ j,u j≠0 := by by_contra! bad; simp [bad] at unit
  obtain ⟨j,hj⟩ := ex
  have pos : 0<A := sum_pos' (fun i _ => mul_nonneg (hm i).le (sq_nonneg _)) ⟨j,mem_univ _,mul_pos (hm _) (sq_pos_of_ne_zero hj)⟩
  have alg (t : ℝ) : G t=G 0 + 2*t*C + t^2*A := by
    unfold G A C
    simp only [zero_mul,add_zero,mul_sum,←sum_add_distrib]
    exact sum_congr rfl fun _ _ => by ring
  have exactSq (t : ℝ) : G t=(G 0-C^2/A)+A*(t+C/A)^2 := by rw [alg t]; field_simp [pos.ne']; ring
  refine ⟨pos,⟨⟨-C/A,?_⟩,?_⟩,exactSq⟩
  · change G (-C/A)=G 0-C^2/A; rw [exactSq (-C/A)]; ring
  · rintro _ ⟨t,rfl⟩; change G 0-C^2/A ≤ G t; rw [exactSq t]; nlinarith [mul_nonneg pos.le (sq_nonneg (t+C/A))]

end Barrier
