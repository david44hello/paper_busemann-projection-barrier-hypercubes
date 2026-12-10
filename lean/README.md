# Lean 4 Formalization (`Barrier`)

Lean 4.35.0 (`Mathlib v4.35.0`) formalization for *"Linear Projections Cannot Settle Busemann's
(1949) Conjecture: Exact 2/3 Barrier on Hypercubes"* (Dave Goel, v1.26, 48 pp.; Zenodo Concept DOI
`10.5281/zenodo.25061722`, v1.26 DOI `10.5281/zenodo.25061723`, Hexagon `2612.01097`).

## Scope

- **Fifteen standalone unconditional Palomar Comparator targets** (`RegistryChallenge.lean` /
  `RegistrySolution.lean` / `comparator.json`, 143-line pure Mathlib challenge, zero external
  hypotheses, `"definition_names": []`):
  - **Theorem 2.3(1) (Theorem A exact hypercube projection ceilings):** `projection_normal_form`,
    `cube_volume`, `projected_cube_floor`, `optimal_cube_projection`, `diagonal_three_volume`,
    `exact_two_thirds`, `diagonal_spline`, `diagonal_fourier`, `sinc_ceiling_decay`,
    `extra_coordinates`, `diagonal_projection_ceiling`, `sinc_four`, `ceiling_spline`.
  - **Theorem 3.1(1) (Theorem B Walsh determinant identities):** `walsh_polarization`,
    `walsh_simplex`.
- **Supporting library (`19` submodules under `Barrier/`, root `Barrier.lean`, and
  `RegistrySolution.lean` = `21` zero-sorry proof modules total across `23` `.lean` files, `40/40`
  public theorems, 100% unconditional, `0` errors on `[propext, Classical.choice, Quot.sound]`):**
  - `25` additional unconditional supporting theorems covering exact projected cube volume and
    orthogonal minimizer (`FacetFormula`), alternating binomial formula and values for `m = 5..9`
    (`Binomial`), sharp leading asymptotic `√m · I_m → √(6/π)` (`Laplace`), John–Urysohn vs.
    Kadets–Snobar floors (`John`), Haar-sphere cube mean gauge (`MeanGauge`, `SphericalGauge`),
    dual-pair ratios (`Duality`), `p`-sum row-norm ball volumes (`MatrixBalls`), opposite-sign
    five-box closure (`FiveBox`), Plücker–Hodge cancellation and radial elimination (`Hodge`),
    spherical Beta moments (`Harmonics`), hub water-filling (`WaterFilling`), and nonpositive-product
    four-octahedra radius floor (`Octahedra`).
- **Not formalized in Lean:** Universal convex-body John-projection construction (**Theorem 2.1**),
  product-octahedron and exterior-calibration extensions (**Theorem 2.3(2–3)**), convex-body
  lifting (**Theorem 3.1**), general Lozanovskii / Schatten singular-value bounds (**Theorems
  3.2–3.3**), remaining five-box / needle / plate closures (**Theorems 4.3–4.6**, **5.1–5.3**),
  full cubic-harmonic stability windows (**Theorems 5.5, 5.6, 5.8, 5.10**), and positive-product
  four-octahedra regimes (**Theorems 6.2–6.16**).

## How to Verify

From `lean/`:

```bash
bash scripts/check.sh          # builds Barrier + solution, runs hygiene & 40-theorem CLAIM_MAP audit
lake env lean PrintAxioms.lean # prints types & standard-only axiom reports for all 40 public theorems
bash scripts/kernel_replay.sh  # replays all 20 Barrier olean modules & 6 export checkers
```

See [WHAT_TO_READ.md](WHAT_TO_READ.md), [CLAIM_MAP.tsv](CLAIM_MAP.tsv), [PROOF_STEPS.tsv](PROOF_STEPS.tsv), [AUDIT.md](AUDIT.md), and [AUDIT_NOTES.md](AUDIT_NOTES.md) for full details.
