/-
Copyright (C) Dave Goel 2026--now. Licensed under the Apache License 2.0.
-/
module
public import Mathlib.MeasureTheory.Constructions.HaarToSphere
public import Mathlib.MeasureTheory.Integral.Gamma
public import Mathlib.MeasureTheory.Integral.Pi
public import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
public import Mathlib.Analysis.SpecialFunctions.Gamma.Beta
import Mathlib.Tactic
/-! # Exact angular moments for the anisotropic stability comparison -/
@[expose] public section
noncomputable section
set_option backward.isDefEq.respectTransparency false
namespace Barrier
open Finset Set Real MeasureTheory Metric
open scoped NNReal
universe u
abbrev Eucl (ι : Type*) := EuclideanSpace ℝ ι
variable {ι : Type u} [Fintype ι] [Nonempty ι]
def angularMoment (a : ι → ℝ) :=
  ∫ z : sphere (0 : Eucl ι) 1, ∏ i, |z.val i| ^ a i ∂(volume : Measure (Eucl ι)).toSphere

private theorem one_moment (s : ℝ) (hs : -1<s) :
    (∫ x : ℝ, |x|^s * exp (-x^2))=Gamma ((s+1)/2) := by
  have e := integral_comp_abs (f := fun x : ℝ => x^s * exp (-x^2))
  simp only [sq_abs] at e
  rw [e]
  have g := integral_rpow_mul_exp_neg_rpow (by norm_num : (0:ℝ)<2) hs
  norm_num at g
  rw [g]; norm_num; ring

private theorem flat_moment (a : ι → ℝ) (ha : ∀ i, -1<a i) :
    (∫ x : Eucl ι, (∏ i, |x i|^a i)*exp (-‖x‖^2)) = ∏ i,Gamma ((a i+1)/2) := by
  let e := (MeasurableEquiv.toLp 2 (ι → ℝ)).symm
  have tran := (EuclideanSpace.volume_preserving_symm_measurableEquiv_toLp ι).integral_comp
    e.measurableEmbedding (fun x : ι → ℝ => ∏ i, |x i|^a i*exp (-(x i)^2))
  calc
    _ = ∫ x : Eucl ι, ∏ i, (|x i|^a i*exp (-(x i)^2)) := by
      apply integral_congr_ae; filter_upwards with x
      rw [prod_mul_distrib,←Real.exp_sum,sum_neg_distrib,EuclideanSpace.real_norm_sq_eq]
    _ = ∫ x : ι → ℝ, ∏ i, (|x i|^a i*exp (-(x i)^2)) := tran
    _ = _ := by rw [integral_fintype_prod_volume_eq_prod (fun i (x:ℝ) => |x|^a i*exp (-x^2))]; simp_rw [one_moment _ (ha _)]

private theorem radial (n : ℕ) (hn : 0<n) (s : ℝ) (hs : 0<(n:ℝ)+s) :
    (∫ r : Ioi (0:ℝ), (r.val)^s*exp (-(r.val)^2) ∂Measure.volumeIoiPow (n-1)) =
      (1/2:ℝ)*Gamma (((n:ℝ)+s)/2) := by
  simp only [Measure.volumeIoiPow,ENNReal.ofReal]
  rw [integral_withDensity_eq_integral_smul (measurable_subtype_coe.pow_const _).real_toNNReal,
    integral_subtype_comap measurableSet_Ioi (fun x : ℝ => Real.toNNReal (x^(n-1)) • (x^s*exp (-x^2)))]
  have eq := setIntegral_congr_fun (μ := (volume : Measure ℝ)) (s := Ioi (0:ℝ)) measurableSet_Ioi (f :=
      fun x : ℝ => Real.toNNReal (x^(n-1)) • (x^s*exp (-x^2))) (g := fun x : ℝ => x^(n-1+s)*exp (-(x^(2:ℝ)))) (by
    intro x hx
    dsimp only
    rw [NNReal.smul_def,Real.coe_toNNReal _ (pow_nonneg hx.out.le _),smul_eq_mul,←mul_assoc,←Real.rpow_natCast x (n-1),
      ←Real.rpow_add hx.out,Nat.cast_sub (by omega : 1≤n)]
    norm_num)
  rw [eq,integral_rpow_mul_exp_neg_rpow (by norm_num) (by linarith : -1 < (n:ℝ)-1+s)]
  congr 2; ring

/-- The spherical Dirichlet moment on the true Euclidean Haar sphere.
Evaluating all exponents at minus beta gives the Beta moment in Theorem 5.6. -/
theorem sphere_moment (a : ι → ℝ) (ha : ∀ i,-1<a i) :
    angularMoment a * (Gamma (((Fintype.card ι:ℝ)+∑ i,a i)/2)/2) =
      ∏ i,Gamma ((a i+1)/2) := by
  classical
  let μ := (volume : Measure (Eucl ι))
  let H (x : Eucl ι) := (∏ i,|x i|^a i)*exp (-‖x‖^2)
  let g (p : sphere (0 : Eucl ι) 1 × Ioi (0:ℝ)) :=
    (∏ i, |p.1.val i|^a i) * (p.2.val^(∑ i,a i)*exp (-p.2.val^2))
  let e := (homeomorphUnitSphereProd (Eucl ι)).toMeasurableEquiv
  have hem : MeasurePreserving e (μ.comap Subtype.val) (μ.toSphere.prod (Measure.volumeIoiPow (Module.finrank ℝ (Eucl ι)-1))) := μ.measurePreserving_homeomorphUnitSphereProd
  have tran := (hem.symm e).integral_comp e.symm.measurableEmbedding (fun x : ({0}ᶜ : Set (Eucl ι)) => H x.val)
  have sep (p : sphere (0 : Eucl ι) 1 × Ioi (0:ℝ)) :
      H ((homeomorphUnitSphereProd (Eucl ι)).symm p).val = g p := by
    obtain ⟨z,r⟩ := p
    rw [homeomorphUnitSphereProd_symm_apply_coe]
    simp only [g,H,norm_smul,Real.norm_eq_abs,abs_of_pos r.property,mem_sphere_zero_iff_norm.mp z.property,mul_one,
      PiLp.smul_apply,smul_eq_mul,abs_mul,Real.mul_rpow r.property.le (abs_nonneg _),prod_mul_distrib,
      ←Real.rpow_sum_of_pos r.property]
    ring
  have eq : (∫ x : Eucl ι, H x) = ∫ p, g p ∂μ.toSphere.prod (Measure.volumeIoiPow (Module.finrank ℝ (Eucl ι)-1)) := by
    change (∫ p, H ((homeomorphUnitSphereProd (Eucl ι)).symm p).val ∂_) = _ at tran
    simp_rw [sep] at tran
    rw [integral_subtype_comap (measurableSet_singleton _).compl H,restrict_compl_singleton] at tran
    exact tran.symm
  have hs : 0 < (Fintype.card ι:ℝ)+∑ i,a i := by
    have h := sum_pos (s := (univ : Finset ι)) (f := fun i => 1+a i) (fun i _ => by linarith [ha i]) univ_nonempty
    simpa [sum_add_distrib] using h
  rw [show (∫ x : Eucl ι,H x)=_ from flat_moment a ha] at eq
  dsimp only [g] at eq
  rw [integral_prod_mul (fun z : sphere (0 : Eucl ι) 1 => ∏ i, |z.val i|^a i) (fun r : Ioi (0:ℝ) => r.val^(∑ i,a i)*exp (-r.val^2)),finrank_euclideanSpace,radial _ Fintype.card_pos _ hs] at eq
  unfold angularMoment; convert eq.symm using 1 <;> ring

/-- The normalized inverse-coordinate Beta moment I_k(beta) used on both
sides of p=2 in Theorem 5.6, for every real beta below its integrability wall. -/
theorem spherical_beta (ι : Type u) [Fintype ι] [Nonempty ι] (β : ℝ) (hβ : β<1) :
    angularMoment (fun _ : ι => -β) / angularMoment (fun _ : ι => (0:ℝ)) =
      Gamma ((Fintype.card ι:ℝ)/2) * Gamma ((1-β)/2)^(Fintype.card ι) /
        (Gamma (1/2)^(Fintype.card ι) * Gamma ((Fintype.card ι:ℝ)*(1-β)/2)) := by
  let n := Fintype.card ι
  have hn : (0:ℝ)<n := by dsimp [n]; exact_mod_cast Fintype.card_pos
  have h := sphere_moment (fun _ : ι => -β) (fun _ => by linarith)
  have z := sphere_moment (fun _ : ι => (0:ℝ)) (by norm_num)
  simp only [sum_const,card_univ,nsmul_eq_mul,prod_const,mul_zero,zero_add,add_zero] at h z
  have h1 : (Fintype.card ι:ℝ)+(Fintype.card ι:ℝ)* -β=(Fintype.card ι:ℝ)*(1-β) := by ring
  rw [h1,show -β+1=1-β by ring] at h
  have hp := Gamma_pos_of_pos (show 0<(n:ℝ)*(1-β)/2 by positivity [sub_pos.mpr hβ])
  have hz := Gamma_pos_of_pos (show 0<(n:ℝ)/2 by positivity)
  have hh := Gamma_pos_of_pos (by norm_num : (0:ℝ)<1/2)
  have hA : angularMoment (fun _ : ι => -β) = _ := (eq_div_iff (div_ne_zero hp.ne' two_ne_zero)).mpr h
  have zA : angularMoment (fun _ : ι => (0:ℝ)) = _ := (eq_div_iff (div_ne_zero hz.ne' two_ne_zero)).mpr z
  rw [hA,zA]; dsimp [n] at *; field_simp

end Barrier
