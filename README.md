# Linear Projections Cannot Settle Busemann's (1949) Conjecture: Exact 2/3 Barrier on Hypercubes

**Author:** Dave Goel  
**First version:** December 9, 2026  
**This version:** December 10, 2026 (`v1.26`)  
**Preprints:** [Hexagon](https://hexagonmath.org/2612.01097) | [Zenodo](https://doi.org/10.5281/zenodo.25061722) (v1.26: `10.5281/zenodo.25061723`)  
**Companion paper:** *Busemann's (1949) Convex Extension Conjecture Holds for Three-Dimensional Area in $L_p$, $1.4275 \le p \le 3.6$* — [Hexagon](https://hexagonmath.org/2612.00934) | [Zenodo](https://doi.org/10.5281/zenodo.25012861)

## Abstract

Busemann's convex extension conjecture (1949; Busemann–Petty Problem 10, 1956) asks whether the $k$-dimensional Busemann–Hausdorff area density of every $d$-dimensional normed space extends to a norm on $\Lambda^k\mathbb{R}^d$; settled for lines, two-planes, and hyperplanes, it remains open for $3 \le k \le d-2$. We prove that linear-projection calibrations fail on hypercubes in every intermediate dimension: on diagonal slices, the optimal projection ratio (where $1$ universally settles the conjecture) drops to $2/3$ at $k=3$ and decays to zero with $k$, while our John–Urysohn floor beats Kadets–Snobar exponentially. On Walsh-simplex circuits across codimensions, our quality floors beat Ball's baseline for $L_p$-subspaces ($p \in [1,2]$), $\ell_p^k$-balls, self-dual bodies, matrix balls (outside small real-symmetric exceptions), and coordinate sign-invariant constant-$1$ $s$-concave bodies (high dimensions for $s > 2$). In five dimensions, we prove Busemann's inequality for box and octahedron families on two irreducible circuits and open degeneracy neighborhoods; in all dimensions, we prove two-sided cubic-harmonic stability around $\ell_p$ balls near $p=2$.

## Contents

- `paper/Goel_Busemann_Projection_Barrier_Hypercubes_v1.26.pdf` — Compiled preprint PDF (48 pages, 4 figures, 4 tables).
- `tex/busemann_059B_v1.26.tex` — Complete standalone LaTeX source (`pdflatex`, two passes).
- `verification_archive/` — Standalone numerical verification archive (7 deterministic Python scripts, static 113-box cover JSON, `README.md`, and `SHA256SUMS`) accompanying the numerical remarks in Appendix A (every main theorem in Sections 2–6 has a self-contained analytical proof).

## How to verify

From `verification_archive/`:

```bash
sha256sum -c SHA256SUMS
```

See `verification_archive/README.md` for Python replay instructions (`python3 >= 3.10`, NumPy, SciPy).

## Rights

All rights reserved.
