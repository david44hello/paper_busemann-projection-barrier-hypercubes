# Kernel axiom audit

Lean reported dependencies for 40 distinct declarations in 8 mapped rows of CLAIM_MAP.tsv. Rows without a declaration: 4.

The permitted kernel axioms are `propext`, `Classical.choice` and `Quot.sound`. CLAIM_MAP.tsv describes the scope of each statement.

| Lean declaration | CLAIM_MAP.tsv lines | Kernel axioms |
| --- | --- | --- |
| `Barrier.balanced_box` | 8 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.ceiling_binomial` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.ceiling_spline` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.ceiling_values` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.cube_mean_gauge` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.cube_quality_gain` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.cube_volume` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.diagonal_fourier` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.diagonal_projection_ceiling` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.diagonal_spline` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.diagonal_three_volume` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.dual_pair_improvement` | 6 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.exact_two_thirds` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.extra_coordinates` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.five_box_closure` | 8 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.five_calibration` | 8 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.five_cross_identity` | 8 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.hodge_cancellation` | 11 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.hub_water_filling` | 12 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.john_beats_kadets` | 3 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.john_three` | 3 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.marginal_step` | 3 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.octahedron_axis_product` | 12 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.optimal_cube_projection` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.orthogonal_minimizer` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.projected_cube_floor` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.projected_cube_volume` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.projection_normal_form` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.row_ball_volume` | 7 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.sharp_slice_asymptotic` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.sign_mean_bound` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.sign_orthogonal` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.sinc_ceiling_decay` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.sinc_four` | 4 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.sphere_moment` | 11 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.spherical_beta` | 11 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.spherical_cube_mean` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.tangent_weighted_minimum` | 11 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.walsh_polarization` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
| `Barrier.walsh_simplex` | 5 | `Classical.choice`, `Quot.sound`, `propext` |
