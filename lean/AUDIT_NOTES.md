# Audit Notes (Paper v1.26)

## Frozen Manuscript Reference

All theorem numbers, labels, and line ranges in `CLAIM_MAP.tsv` refer to the frozen `v1.26`
LaTeX source and 48-page PDF of *Linear Projections Cannot Settle Busemann's (1949) Conjecture:
Exact 2/3 Barrier on Hypercubes* (Dave Goel, December 10, 2026, 48 pp.; Zenodo Concept DOI
`10.5281/zenodo.25061722`, v1.26 DOI `10.5281/zenodo.25061723`, Hexagon `2612.01097`):

| File | MD5 |
| --- | --- |
| `busemann_059B_v1.26.tex` | `bc39ff34bb98db89423bff5d459b9c05` |
| `busemann_059B_v1.26.pdf` | `4a2bbd4a0c99e71433c5ef3ad9ac0f14` |

## External Inputs & Scope Caveats

1. **100% Unconditional Formalization (ZERO external hypotheses, ZERO custom Lean axioms, ZERO companion):**
   All `15` standalone Palomar Comparator targets in `lean/RegistryChallenge.lean` (`143` lines,
   pure Mathlib, `"definition_names": []`) and all `20` modules (`lean/Barrier.lean` + `19`
   submodules under `lean/Barrier/`) plus `lean/RegistrySolution.lean` (`21` zero-sorry proof
   modules, `40/40` public theorems) are **100% unconditional**, depending strictly on Mathlib and
   Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`).
2. **Coordinate Chart Equivalence for Projection Ratios:**
   The Lean coordinate chart drops one coordinate from the sum-zero hyperplane (`graph z`), using
   ordinary Lebesgue volume on `k` coordinates. Intrinsic Euclidean `k`-volume on the diagonal
   hyperplane differs by the same positive factor `√(k + 1)` in both section and projection
   volumes, so the volume ratio agrees verbatim (`(16/3) / 8 = 2/3` at `k = 3`, and
   `sincCeiling (k + 1)` for every `k ≥ 1`, `d ≥ k + 1`).
3. **Honest Partial Scope Boundary:**
   **Lemma 1.1**, universal convex-body John-projection construction and Urysohn inequality
   (**Theorem 2.1**), product-octahedron and exterior-calibration extensions (**Theorem 2.3(2–3)**),
   convex-body lifting/optimization (**Theorem 3.1**), general `s`-concave/Lozanovskii and
   Schatten/Ky Fan singular-value bounds (**Theorems 3.2–3.3**), remaining five-box and
   needle/plate closures (**Theorems 4.3–4.6**, **5.1–5.3**), full cubic-harmonic stability
   windows (**Theorems 5.5, 5.6, 5.8, 5.10**), and positive-product four-octahedra regimes
   (**Theorems 6.2–6.16**) are NOT formalized in Lean and are recorded honestly in `CLAIM_MAP.tsv`.
4. **Kernel & Comparator Hygiene:**
   - All `23` `.lean` files use Lean 4.35 `module` mode (`module` + `public import` + `@[expose] public section`).
   - Zero `sorry`, `admit`, `native_decide`, custom Lean postulates, or bare `import Mathlib` in
     `Barrier/` or `RegistrySolution.lean`.
   - `RegistryChallenge.lean` contains strictly the `15` deliberate statement-side `sorry`
     placeholders (`143` lines).
   - `AUDIT.md` is generated directly by `python3 scripts/audit.py --markdown > AUDIT.md`.
