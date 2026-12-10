/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic
/-! # Axis-radius product for the four-octahedra circuit -/
@[expose] public section
noncomputable section
namespace Barrier
open Finset Real

def positivePair (r : Fin 4) (i : Fin 3) : Prop := r=i.castSucc ∨ r=3

instance (r : Fin 4) (i : Fin 3) : Decidable (positivePair r i) := by unfold positivePair; infer_instance

def pairRoot (a : Fin 4 → Fin 3 → ℝ) (i : Fin 3) (positive : Bool) :=
  √(∑ r, if (decide (positivePair r i))=positive then a r i^3 else 0)

def imbalance (a : Fin 4 → Fin 3 → ℝ) (i : Fin 3) :=
  (pairRoot a i true - pairRoot a i false)/(pairRoot a i true + pairRoot a i false)

def axisRadius (a : Fin 4 → Fin 3 → ℝ) (i : Fin 3) :=
  (((2:ℕ):ℝ)*(pairRoot a i true*pairRoot a i false/(pairRoot a i true+pairRoot a i false))^2)^((1:ℝ)/((3:ℕ):ℝ))

private theorem cubic_AM (x y z : ℝ) (hx : 0≤x) (hy : 0≤y) (hz : 0≤z) :
    x*y*z ≤ (x^3+y^3+z^3)/3 := by
  nlinarith only [mul_nonneg (add_nonneg (add_nonneg hx hy) hz)
    (add_nonneg (add_nonneg (sq_nonneg (x-y)) (sq_nonneg (y-z))) (sq_nonneg (z-x)))]

/-- Four normalized octahedra, with all positive semi-axes supplied directly.
The radius product exceeds one on the nonpositive-imbalance-product region. -/
theorem octahedron_axis_product (a : Fin 4 → Fin 3 → ℝ) (pos : ∀ r i, 0<a r i)
    (norm : ∀ r, (∏ i,a r i)=1) :
    1-(∏ i,imbalance a i) ≤ ∏ i,axisRadius a i := by
  classical
  let P (i) := pairRoot a i true
  let Q (i) := pairRoot a i false
  have raw (i : Fin 3) (b : Bool) : 0<∑ r, if (decide (positivePair r i))=b then a r i^3 else 0 := by
    apply sum_pos' (fun r _ => by split <;> positivity [pos r i])
    fin_cases i <;> cases b <;> first
      | exact ⟨0,mem_univ _,by simpa [positivePair] using pow_pos (pos 0 _) 3⟩
      | exact ⟨1,mem_univ _,by simpa [positivePair] using pow_pos (pos 1 _) 3⟩
      | exact ⟨3,mem_univ _,by simpa [positivePair] using pow_pos (pos 3 _) 3⟩
  have hp (i) : 0<P i := sqrt_pos.mpr (raw i true)
  have hq (i) : 0<Q i := sqrt_pos.mpr (raw i false)
  let d (i) := P i+Q i
  let w (r) (i) := (if positivePair r i then Q i else P i)/d i
  let R := axisRadius a
  have dp (i) : 0<d i := add_pos (hp i) (hq i)
  have rp (i) : 0<R i := Real.rpow_pos_of_pos (by change 0<2*(P i*Q i/d i)^2; positivity [hp i,hq i,dp i]) _
  have rc (i) : R i^3 = 2*(P i*Q i/d i)^2 := by
    rw [show R i=(2*(P i*Q i/d i)^2)^((1:ℝ)/3) from rfl,←Real.rpow_natCast _ 3,←Real.rpow_mul (by positivity)]
    norm_num
  let U (r) (i) := a r i*w r i/R i
  have non (r i) : 0≤U r i := by dsimp [U,w]; split <;> positivity [pos r i,hq i,hp i,dp i,rp i]
  have sum3 (i) : ∑ r,U r i^3 = 1/2 := by
    have sp : (∑ r, if positivePair r i then a r i^3 else 0)=P i^2 := by
      simpa [P,pairRoot] using (sq_sqrt (raw i true).le).symm
    have sq : (∑ r, if positivePair r i then 0 else a r i^3)=Q i^2 := by
      simpa [Q,pairRoot,ite_not] using (sq_sqrt (raw i false).le).symm
    calc
      _ = (∑ r, if positivePair r i then a r i^3 else 0)*(Q i/d i/R i)^3 +
          (∑ r, if positivePair r i then 0 else a r i^3)*(P i/d i/R i)^3 := by
        rw [sum_mul,sum_mul,←sum_add_distrib]
        apply sum_congr rfl; intro r _
        by_cases hr : positivePair r i <;> simp [U,w,hr] <;> ring
      _ = _ := by rw [sp,sq]; field_simp [(rp i).ne',(dp i).ne']; rw [rc]; dsimp [d]; field_simp [(add_pos (hp i) (hq i)).ne']; ring
  have bound := sum_le_sum (s := univ) fun r _ => cubic_AM _ _ _ (non r 0) (non r 1) (non r 2)
  rw [←sum_div,sum_add_distrib,sum_add_distrib,sum3,sum3,sum3] at bound
  have allR : 0<∏ i,R i := prod_pos fun i _ => rp i
  have id (r) : U r 0*U r 1*U r 2=(∏ i,w r i)/(∏ i,R i) := by
    change U r 0*U r 1*U r 2=_
    rw [←Fin.prod_univ_three]
    simp only [U,prod_div_distrib,prod_mul_distrib,norm,one_mul]
  simp_rw [id,←sum_div] at bound
  have wp (r i) : w r i = if positivePair r i then (1-imbalance a i)/2 else (1+imbalance a i)/2 := by
    change (if positivePair r i then Q i else P i)/d i=_
    change _=if positivePair r i then (1-(P i-Q i)/d i)/2 else (1+(P i-Q i)/d i)/2
    split <;> field_simp [(dp i).ne'] <;> dsimp [d] <;> ring
  have signed : (∑ r,∏ i,w r i)=(1-∏ i,imbalance a i)/2 := by
    simp_rw [wp]; norm_num [Fin.sum_univ_succ,Fin.prod_univ_succ,positivePair]; ring
  rw [signed] at bound
  have := (div_le_iff₀ allR).mp bound
  change 1-_ ≤ ∏ i,R i
  linarith

end Barrier
