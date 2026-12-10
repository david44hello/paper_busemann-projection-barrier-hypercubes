# Linear-Projection Barrier for Busemann's (1949) Conjecture — Lean 4 Formalization

**Author:** Dave Goel  
**Paper version:** v1.26 (December 10, 2026)  
**Paper:** *Linear Projections Cannot Settle Busemann's (1949) Conjecture: Exact 2/3 Barrier on Hypercubes* (48 pp.)  
**Paper DOI:** https://doi.org/10.5281/zenodo.25061722 (v1.26: https://doi.org/10.5281/zenodo.25061723)  
**Hexagon:** https://hexagonmath.org/2612.01097

## Scope of the Lean 4 Formalization

This branch carries the pure Apache-2.0 Lean 4.35.0 formalization of the exact `2/3` and decaying
all-dimension hypercube linear-projection barrier (**Theorem 2.3 / Theorem A**), the Walsh
determinant polarization and simplex identity (**Theorem 3.1(1) / Theorem B**), and `25`
supporting unconditional convex-geometric, Fourier-analytic, harmonic, and optimization theorems
from *Linear Projections Cannot Settle Busemann's (1949) Conjecture: Exact 2/3 Barrier on
Hypercubes* (`v1.26`), built across `20` unconditional library modules (`lean/Barrier.lean` + `19`
submodules under `lean/Barrier/`) and `lean/RegistrySolution.lean` — **`21` zero-sorry proof
modules total across `23` `.lean` files (`40` public theorems, 100% unconditional, ZERO external
hypotheses)**:

- **Fifteen standalone unconditional Palomar Comparator targets (`lean/RegistryChallenge.lean`, 143
  lines, pure Mathlib, zero external hypotheses, `"definition_names": []`, 15 deliberate
  statement-side `sorry` placeholders):**
  1. **Theorem 2.3(1) — Projection geometry & optimal cube projection:** `projection_normal_form`,
     `cube_volume`, `projected_cube_floor`, `optimal_cube_projection`, `extra_coordinates`.
  2. **Theorem 2.3(1) — Exact `2/3` 3D barrier & all-dimension Fourier/B-spline ceiling:**
     `diagonal_three_volume`, `exact_two_thirds`, `diagonal_spline`, `diagonal_fourier`,
     `sinc_ceiling_decay`, `diagonal_projection_ceiling`, `sinc_four`, `ceiling_spline` — proving
     that for every `k ≥ 1` and `d ≥ k + 1` the optimal linear-projection ratio of the diagonal
     `k`-plane in the `d`-cube is attained and equals `sincCeiling (k + 1) = (∫ sinc(x)^(k+1) dx)/π`,
     equals `2/3` at `k = 3`, and decays to `0` as `k → ∞`.
  3. **Theorem 3.1(1) — Walsh determinant polarization & simplex identity:** `walsh_polarization`,
     `walsh_simplex`.

- **Twenty-five unconditional supporting theorems in `lean/Barrier/` (all compiled, axiom-audited
  in `AUDIT.md` & `PrintAxioms.lean`, and kernel-replayed):**
  - `FacetFormula.lean`, `Binomial.lean`, `Laplace.lean`: exact projected cube volume
    `2^k(|1 + ∑ v| + ∑ |v_i|)`, optimality of the orthogonal mean-subtraction retraction,
    alternating binomial formula + exact rational values for `m = 5..9`, and sharp leading
    asymptotic `√m · I_m → √(6/π)`.
  - `John.lean`, `MeanGauge.lean`, `SphericalGauge.lean`, `Duality.lean`, `MatrixBalls.lean`:
    John–Urysohn vs. Kadets–Snobar floor comparison (`8/27` at `k = 3`), normalized Haar-sphere
    cube mean gauge `√k · μ_k`, dual-pair ratios `32/(3π^2)` and `81/64`, and exact Gamma volume of
    `p`-sum row-norm unit balls (`p ≥ 1`).
  - `FiveBox.lean`, `Hodge.lean`, `Harmonics.lean`, `WaterFilling.lean`, `Octahedra.lean`:
    Proposition 4.1 / Theorem 4.2 opposite-sign five-box closure, Lemma 5.4 Plücker–Hodge
    cancellation, Theorem 5.6 exact spherical Beta moments (`β < 1`), Theorem 5.7(1) radial
    elimination, and Theorem 6.1(3–4) closed-form hub water-filling and nonpositive-product
    four-octahedra radius floor.

All `21` proof modules build with **zero errors, zero `sorry`, zero custom Lean axioms, and zero
`native_decide`**, depending strictly on Lean's three standard axioms (`propext`,
`Classical.choice`, `Quot.sound`). `lean/RegistryChallenge.lean` is statement-side Comparator
scaffolding containing strictly the `15` deliberate `sorry` placeholders.

**Not formalized in Lean:** General convex-body John-projection construction and Urysohn inequality
in **Theorem 2.1**, product-octahedron and exterior-calibration extensions in **Theorem 2.3(2–3)**,
convex-body lifting/optimization in **Theorem 3.1**, general `s`-concave/Lozanovskii and
Schatten/Ky Fan singular-value bounds in **Theorems 3.2–3.3**, remaining five-box and needle/plate
closures (**Theorems 4.3–4.6**, **5.1–5.3**), full cubic-harmonic stability windows (**Theorems
5.5, 5.6, 5.8, 5.10**), and positive-product four-octahedra regimes (**Theorems 6.2–6.16**).

## What is in this repository

- `lean/` — Lean 4.35.0 library (`Barrier/`), standalone Palomar challenge and solution
  (`RegistryChallenge.lean`, `RegistrySolution.lean`), `comparator.json`, `formalization.yaml`,
  `PrintAxioms.lean`, claim maps (`CLAIM_MAP.tsv`, `PROOF_STEPS.tsv`), audit files (`AUDIT.md`,
  `AUDIT_NOTES.md`), proof guide (`WHAT_TO_READ.md`), and verification scripts (`scripts/`).
- `.github/workflows/palomar-preflight.yml` — Palomar mechanical preflight workflow.
- `LICENSE`, `NOTICE` — Apache License, Version 2.0.

## License

Copyright (C) Dave Goel 2026--now. Licensed under the Apache License, Version 2.0. See `LICENSE` and `NOTICE`.
