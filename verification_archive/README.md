# Verification Archive (Sections 2, 4, 5, and 6)

This directory contains standalone IEEE-754 double-precision (`float64`) Python verification scripts
and static box-cover data providing numerical evidence supporting Sections 2, 4, 5, and 6 of the
paper (Appendix A). All `float64` benchmark routines are numerical evidence only and do not enter
any proof; `verify_t5_fiveboxes_14d_15d.py` additionally stores the machine-readable exact rational
and integer tables $(\mathcal{Q}_{22}, \mathcal{Q}_{25}, \mathcal{K}_{77})$ referenced in Section 4 (Remark 4.7).

## Deterministic Files (Checksummed in `SHA256SUMS`, `9` Files)

- `four_octahedra_boundary_boxes.json` — Static 113-box four-quadrant cover data for Subsection 6.2 (Theorem 6.5 and Remark 6.6; all boundary lower endpoints exact to $5 \times 10^{-5} x_0^2$, zero rounding gaps).
- `verify_four_octahedra_boundary_boxes.py` — Independent `float64` re-audit of all 113 boxes, 10,000-box enclosure soundness audit, and $\mathcal{M}_B$ Cavalieri-lift verifier (Subsections 6.2 and 6.4: Theorem 6.5, Remark 6.6, and Theorem 6.10).
- `verify_four_octahedra_global_r12.py` — Soundness and 50,060-instance global test suite for the unified polyhedral + curved-$\ell_{3/2}$ Cavalieri master on $\mathbb{R}_{>0}^{12}$ (Subsections 6.3–6.6: Theorems 6.7–6.12 and Remarks 6.17–6.19).
- `verify_t5_fiveboxes_14d_15d.py` — Exact rational/integer tables $(\mathcal{Q}_{22}, \mathcal{Q}_{25}, \mathcal{K}_{77})$ plus `float64` dual-ray ($K = 295$) convex-hull soundness and coverage verifier for Laws A–D, $\mathcal{K}_{77}$, hybrid one-pivot mixed-volume law, and shadow-price $\lambda$-rebalancing (Section 4: Theorems 4.3–4.6 and Remark 4.7).
- `verify_bp_aniso_schur_3d_4d.py` — Cubic-harmonic $\mathcal{H}_3$ renormalized anisotropic dual Schur verifier for raw $B_p^3$ (discrete sweep on $[1.15, 6.00]$ across 4 circuits) and raw $B_p^4$ (discrete sweep on $[1.75, 3.00]$ plus $p = 1.50$ sector audit) (Subsection 5.3: Theorems 5.7–5.8 and Remark 5.9).
- `verify_bp_cont_p_heuristic.py` — Heuristic IEEE-754 floating-point illustration of the Continuous-$p$ Interval-Certification Theorem in 3D ($[1.75000, 1.816309]$) and 4D ($[1.88000, 1.88572]$) (Subsection 5.3: Theorem 5.10 and Remark 5.11).
- `verify_nonzonoid_5d_stress.py` — Strictly Plücker-irreducible $\mathrm{SO}(3)/\mathrm{SL}_3$-twisted fiber-hull and chiral $E_r^\perp$-polytope stress-test verifier (Section 2: Remark 2.4).
- `verify_john_urysohn_projection.py` — Exact Khachiyan MVEE, Fritz John + Hahn–Banach LP projection $\Pi_J$, and SVD-whitened global $\rho_{\mathrm{proj}}(K; E_0)$ consistency verifier ($B_\infty^5 \cap E_{\mathrm{oct}} = 2/3$ and $\frac{8}{27} \le \rho_{\mathrm{John}} \le \rho_{\mathrm{proj}}$) (Section 2: Theorems 2.1 and 2.3).
- `README.md` — Archive overview and replay instructions.

## Replay Procedure

Requires Python >= 3.10, NumPy, and SciPy.

```bash
sha256sum -c SHA256SUMS
python3 -m py_compile *.py
python3 verify_four_octahedra_boundary_boxes.py
```

Note: `SHA256SUMS` hashes only deterministic source scripts and static data files (never runtime logs or elapsed-time JSON outputs).
