# What to Read — Proof Guide

This guide explains what `lean/` proves, how its Lean statements relate to the frozen `v1.26`
manuscript (*Linear Projections Cannot Settle Busemann's (1949) Conjecture: Exact 2/3 Barrier on
Hypercubes*, Dave Goel, December 10, 2026, 48 pp.), and how the release is verified.

## 1. Standalone Compared Theorems (`RegistryChallenge.lean` / `RegistrySolution.lean`)

All `15` declarations in `comparator.json` belong to namespace `Barrier`, are **100%
unconditional** (zero external hypotheses), are checked with exact definition matching
(`"definition_names": []`), and depend strictly on Mathlib and Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`). The coordinate chart drops one coordinate from the
sum-zero hyperplane (`graph z`), using ordinary Lebesgue volume on `k` coordinates; intrinsic
Euclidean volume differs by the same constant in numerator and denominator, so every projection
ratio agrees verbatim:

1. **Theorem 2.3(1) (`thm:b5-two-thirds`, TeX lines `448–459`) — Projection geometry & optimal
   projection (`Barrier/Projection.lean`, `Barrier/AllDimensions.lean`):**
   - `Barrier.projection_normal_form`, `Barrier.cube_volume`, `Barrier.projected_cube_floor`,
     `Barrier.optimal_cube_projection`, `Barrier.extra_coordinates` — every retraction in the chart
     has the form `x ↦ x' + (∑ x) v`, outward-facing facet minors give the sharp projected-volume
     floor `(|1 + ∑ v| + ∑ |v_i|) · 2^k`, coordinate deletion attains minimum volume `2^k`, and
     extra cube coordinates preserve the minimum.
2. **Theorem 2.3(1) (`thm:b5-two-thirds`) — Exact `2/3` barrier & all-dimension Fourier/B-spline
   ceiling (`Barrier/OctahedralSlice.lean`, `Barrier/Spline.lean`, `Barrier/FourierSlice.lean`,
   `Barrier/AllDimensions.lean`):**
   - `Barrier.diagonal_three_volume` (`volume.real (diagonalSlice (Fin 3)) = 16/3`),
     `Barrier.exact_two_thirds` (exact supremum `2/3` at `k = 3`),
     `Barrier.diagonal_spline` (B-spline finite-difference volume identity),
     `Barrier.diagonal_fourier` (`volume.real (diagonalSlice (Fin k)) / 2^k = sincCeiling (k + 1)`),
     `Barrier.sinc_ceiling_decay` (`sincCeiling m → 0`),
     `Barrier.diagonal_projection_ceiling` (attained supremum `sincCeiling (k + 1)` for every
     `k ≥ 1` and ambient dimension `d = k + 1 + m`), `Barrier.sinc_four` (`sincCeiling 4 = 2/3`),
     and `Barrier.ceiling_spline`.
3. **Theorem 3.1(1) (`thm:walsh-simplex`, TeX lines `571–590`) — Walsh determinant polarization &
   simplex identity (`Barrier/Walsh.lean`):**
   - `Barrier.walsh_polarization` (`2 ∑_{∏ s = 1} det(M + A D_s) = 2^k (det M + det A)`) and
     `Barrier.walsh_simplex` (`∑_{∏ s = 1} det(D_s + M) = 2^(k - 1)` when column sums of `M`
     vanish).

## 2. Supporting Unconditional Modules (`Barrier/`, `25` Additional Audited Theorems)

All `20` `Barrier` modules (`Barrier.lean` + `19` submodules) plus `RegistrySolution.lean` (`21`
zero-sorry proof modules across `23` `.lean` files total, `40/40` public theorems) compile with `0`
errors strictly on `[propext, Classical.choice, Quot.sound]`:

- **Theorem 2.3(1) sharp volume, values & asymptotic:** `FacetFormula.lean`
  (`projected_cube_volume`, `orthogonal_minimizer`), `Binomial.lean` (`ceiling_binomial`,
  `ceiling_values` for `m = 5..9`: `115/192`, `11/20`, `5887/11520`, `151/315`, `259723/573440`),
  `Laplace.lean` (`sharp_slice_asymptotic`: `√m · I_m → √(6/π)`).
- **Theorems 2.1(2), 3.1(3), 3.2(1), 3.3(1):** `John.lean` (`marginal_step`, `john_beats_kadets`,
  `john_three`, `sign_orthogonal`, `sign_mean_bound`), `MeanGauge.lean` (`cube_mean_gauge`),
  `SphericalGauge.lean` (`spherical_cube_mean`), `Duality.lean` (`cube_quality_gain`,
  `dual_pair_improvement`), `MatrixBalls.lean` (`row_ball_volume`).
- **Theorems C, D & E ingredients:** `FiveBox.lean` (`five_calibration`, `balanced_box`,
  `five_cross_identity`, `five_box_closure`), `Hodge.lean` (`hodge_cancellation`,
  `tangent_weighted_minimum`), `Harmonics.lean` (`sphere_moment`, `spherical_beta`),
  `WaterFilling.lean` (`hub_water_filling`), `Octahedra.lean` (`octahedron_axis_product`).

## 3. Not Formalized

Recorded honestly in `CLAIM_MAP.tsv`:
- **Lemma 1.1** (general norm aggregation-volume reduction);
- Universal convex-body John-projection construction and Urysohn inequality (**Theorem 2.1**),
  product-octahedron and exterior-calibration extensions (**Theorem 2.3(2–3)**);
- Convex-body lifting/optimization (**Theorem 3.1**), general `s`-concave/Lozanovskii and
  Schatten/Ky Fan singular-value bounds (**Theorems 3.2–3.3**);
- Remaining five-box and needle/plate closures (**Theorems 4.3–4.6**, **5.1–5.3**), full
  cubic-harmonic stability windows (**Theorems 5.5, 5.6, 5.8, 5.10**), and positive-product
  four-octahedra regimes (**Theorems 6.2–6.16**).

## 4. Verification

Pending independent statement audit and cold verification receipts (`scripts/check.sh`,
`PrintAxioms.lean`, `scripts/kernel_replay.sh` + standalone `nanoda 0.4.32`, and sandboxed
`bwrap` `lake comparator`).
