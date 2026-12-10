/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Barrier.AllDimensions
import Mathlib.Tactic
/-! # Exact central-spline coefficients -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset

private theorem diff_binomial (n : ℕ) (f : ℝ → ℝ) (t : ℝ) :
    difference n f t =
      ∑ j ∈ range (n+1), (-1:ℝ)^j * (n.choose j:ℝ) * f (t+n-2*j) := by
  induction n generalizing t with
  | zero => simp [difference]
  | succ n ih =>
    let term (j : ℕ) := (-1:ℝ)^j * f (t+(n+1)-2*j)
    have step : ∑ j∈range (n+2), ((n+1).choose j:ℝ)*term j =
        (∑ j∈range (n+1), (n.choose j:ℝ)*term j) +
        ∑ j∈range (n+1), (n.choose j:ℝ)*term (j+1) := by
      rw [sum_range_succ' (fun j => ((n+1).choose j:ℝ)*term j)]
      simp_rw [Nat.choose_succ_succ,Nat.cast_add,add_mul]
      rw [sum_add_distrib]
      have shift := sum_range_succ' (fun j => (n.choose j:ℝ)*term j) (n+1)
      rw [sum_range_succ (n := n+1),Nat.choose_eq_zero_of_lt (Nat.lt_succ_self _),Nat.cast_zero,zero_mul,add_zero] at shift
      simp only [Nat.choose_zero_right,Nat.cast_one,one_mul] at shift ⊢
      linarith
    simp only [difference,ih,Nat.cast_succ]
    calc
      _ = (∑ j∈range (n+1), (n.choose j:ℝ)*term j) +
          ∑ j∈range (n+1), (n.choose j:ℝ)*term (j+1) := by
        rw [sub_eq_add_neg,←sum_neg_distrib]
        apply congrArg₂ (·+·) <;> apply sum_congr rfl <;> intro j _
        · dsimp [term]; rw [show t+1+n=t+(n+1) by ring]; ring
        · dsimp [term]; push_cast; rw [show t+(n+1)-2*((j:ℝ)+1) = t-1+n-2*j by ring] <;> push_cast <;> ring
      _ = _ := by rw [←step]; apply sum_congr rfl; intro j _; dsimp [term]; ring

/-- The alternating truncated-power formula with all terms beyond the
midpoint suppressed by the positive part. -/
theorem ceiling_binomial (k : ℕ) (hk : 0<k) :
    sincCeiling (k+1) = (∑ j∈range (k+2), (-1:ℝ)^j*((k+1).choose j:ℝ)*
      (max (((k:ℝ)+1)-2*j) 0)^k) / (2^k*(k.factorial:ℝ)) := by
  rw [ceiling_spline _ hk,diff_binomial]
  simp only [positivePrimitive,zero_add,Nat.cast_succ]
  simp_rw [←mul_div_assoc,←sum_div]
  ring

theorem ceiling_values : sincCeiling 5=115/192 ∧ sincCeiling 6=11/20 ∧
    sincCeiling 7=5887/11520 ∧ sincCeiling 8=151/315 ∧ sincCeiling 9=259723/573440 := by
  rw [ceiling_binomial 4 (by decide),ceiling_binomial 5 (by decide),ceiling_binomial 6 (by decide),
    ceiling_binomial 7 (by decide),ceiling_binomial 8 (by decide)]
  norm_num [Finset.sum_range_succ,Nat.choose,Nat.factorial]

end Barrier
