/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.Analysis.SpecialFunctions.Gamma.Beta
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Barrier.Walsh
public import Mathlib.Logic.Equiv.Bool
import Mathlib.Tactic
/-! # Projection-floor constants and the sharp Rademacher mean-gauge mechanism -/
@[expose] public section
noncomputable section
namespace Barrier
open Real Finset MeasureTheory
universe u v

def marginal (k : ℕ) := Gamma ((k:ℝ)/2) / (√Real.pi * Gamma (((k:ℝ)+1)/2))

theorem marginal_step (k : ℕ) (hk : 0<k) : marginal (k+2) = (k:ℝ)/(k+1)*marginal k := by
  have h : (0:ℝ)<k := by exact_mod_cast hk
  unfold marginal; push_cast
  rw [show ((k:ℝ)+2)/2=k/2+1 by ring,show ((k:ℝ)+2+1)/2=(k+1)/2+1 by ring,
    Gamma_add_one (by positivity : (k:ℝ)/2≠0),Gamma_add_one (by positivity : ((k:ℝ)+1)/2≠0)]
  field_simp <;> ring

private theorem marginal_pos (k : ℕ) (hk : 0<k) : 0<marginal k := by
  have h : (0:ℝ)<k := by exact_mod_cast hk
  exact div_pos (Gamma_pos_of_pos (by positivity)) (mul_pos (sqrt_pos.mpr pi_pos) (Gamma_pos_of_pos (by positivity)))

private theorem mone : marginal 1=1 := by norm_num [marginal,Real.Gamma_one_half_eq,Real.pi_pos.ne'] <;> positivity
private theorem mtwo : marginal 2=2/Real.pi := by
  unfold marginal
  norm_num only [Nat.cast_ofNat]
  rw [show (3:ℝ)/2=1/2+1 by norm_num,Gamma_add_one (by norm_num : (1/2:ℝ)≠0),Gamma_one_half_eq]
  norm_num [show √Real.pi*(2⁻¹*√Real.pi)=Real.pi/2 by nlinarith [sq_sqrt pi_pos.le]] <;>
    field_simp <;> nlinarith [sq_sqrt pi_pos.le]

/-- The John–Urysohn coefficient gives a strict improvement over the
Kadets–Snobar volume coefficient in every dimension at least two. -/
theorem john_beats_kadets (k : ℕ) (hk : 2≤k) :
    (1/√(k:ℝ))^k < (1/((k:ℝ)*marginal k))^k := by
  have step (n : ℕ) (hn : 0<n) : ((n:ℝ)+2)*marginal (n+2)^2 < n*marginal n^2 := by
    rw [marginal_step _ hn]
    have pos := marginal_pos _ hn
    have nr : (0:ℝ)<n := by exact_mod_cast hn
    field_simp; nlinarith [sq_pos_of_pos pos,mul_pos nr (sq_pos_of_pos pos)]
  have b (n : ℕ) (le : 2≤n) : (n:ℝ)*marginal n^2 < 1 := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      rcases n with _|n <;> try omega
      rcases n with _|n <;> try omega
      rcases n with _|n
      · rw [mtwo]; have piLo : (3:ℝ)<Real.pi := Real.pi_gt_three
        norm_num; field_simp; nlinarith [sq_nonneg (Real.pi-3)]
      · cases n with
        | zero => norm_num [mone] at *; have hh := step 1 (by decide); norm_num [mone] at hh; exact hh
        | succ n =>
          have s := step (n+2) (by omega)
          have old := ih (n+2) (by omega) (by omega)
          change (↑(n+2+2):ℝ)*marginal (n+2+2)^2<1
          rw [Nat.cast_add,Nat.cast_ofNat]; exact s.trans old
  have pos := marginal_pos k (by omega)
  have kp : (0:ℝ)<k := by exact_mod_cast (show 0<k by omega)
  have small : (k:ℝ)*marginal k < √(k:ℝ) := by
    have hh := mul_lt_mul_of_pos_left (b k hk) kp
    nlinarith [sq_sqrt kp.le,sqrt_nonneg (k:ℝ),mul_pos kp pos]
  exact pow_lt_pow_left₀ (one_div_lt_one_div_of_lt (mul_pos kp pos) small) (by positivity) (by omega)

theorem john_three : (1/(3*marginal 3))^3=8/27 := by
  rw [show 3=1+2 by rfl,marginal_step 1 (by decide),mone]; norm_num

theorem sign_orthogonal {ι : Type u} [Fintype ι] [DecidableEq ι] (i l : ι) :
      (∑ σ : ι → Bool, sign (σ i)*sign (σ l)) =
        if i=l then (2:ℝ)^Fintype.card ι else 0 := by
  classical
  by_cases e : i=l
  · subst l; simp only [ite_true]
    have sq (b) : sign b*sign b=1 := by cases b <;> norm_num [sign]
    simp [sq,Fintype.card_fun]
  · let flip : (ι → Bool) ≃ (ι → Bool) := Equiv.piCongrRight fun a =>
      if a=i then Equiv.boolNot else Equiv.refl _
    have neg (σ : ι → Bool) : sign (flip σ i)*sign (flip σ l)= -(sign (σ i)*sign (σ l)) := by
      have ne : l≠i := Ne.symm e
      cases h : σ i <;> cases q : σ l <;> simp [flip,ne,sign,h,q,Equiv.boolNot]
    have t := flip.sum_comp (fun σ => sign (σ i)*sign (σ l))
    change (∑ σ, sign (flip σ i)*sign (flip σ l))=_ at t
    simp_rw [neg] at t; rw [Finset.sum_neg_distrib] at t
    rw [if_neg e]; linarith

/-- Averaging signed sums dominates each coordinate absolutely. -/
theorem sign_mean_bound {ι : Type u} [Fintype ι] [DecidableEq ι] (x : ι → ℝ) (j : ι) :
    (2:ℝ)^Fintype.card ι * |x j| ≤ ∑ σ : ι → Bool, |∑ i, sign (σ i)*x i| := by
  classical
  have recover : (∑ σ : ι → Bool, sign (σ j)*(∑ i, sign (σ i)*x i)) = (2:ℝ)^Fintype.card ι*x j := by
    simp_rw [mul_sum,←mul_assoc]
    rw [sum_comm]; simp_rw [←sum_mul,sign_orthogonal]; simp [ite_mul]
  have norm1 (b : Bool) : |sign b|=1 := by cases b <;> norm_num [sign]
  have bound := abs_sum_le_sum_abs (fun σ : ι → Bool => sign (σ j)*(∑ i,sign (σ i)*x i)) univ
  simpa only [recover,abs_mul,abs_of_nonneg (by positivity : 0≤(2:ℝ)^Fintype.card ι),norm1,one_mul] using bound

end Barrier
