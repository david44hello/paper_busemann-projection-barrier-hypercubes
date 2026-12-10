#!/usr/bin/env python3
"""
Standalone IEEE-754 float64 adversarial stress-test verifier for Section 2 (Remark 2.4:
Non-Zonoid, Chiral, and SO(3)-Twisted 5D Polytopes and Mixed Norms in (k = 3, d = 5)):
  - Exact Plucker 3-vector and irreducibility checker (excluding codimension-1 factor traps).
  - Independent dual polar ConvexHull + HalfspaceIntersection + 5D LP Fibonacci-sphere evaluators.
  - Runs the 18 Plucker-irreducible SO(3)/SL_3-twisted fiber-hull & chiral E_r^perp stress tests
    (with reusable routines for the full 121-job unrestricted 5D polytope/mixed-norm suite).
"""

import concurrent.futures
import itertools
import json
import math
import os
import time
import warnings
import numpy as np
from scipy.optimize import differential_evolution, linprog, minimize, OptimizeWarning
from scipy.spatial import ConvexHull, HalfspaceIntersection

warnings.filterwarnings("ignore", category=OptimizeWarning)

DIR = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# 0. EXACT PLUCKER 3-VECTOR & (3, 5) CIRCUIT GENERATOR + VERIFIER
# =============================================================================
COMB3_5 = list(itertools.combinations(range(5), 3))  # 10 Plucker coordinates in Lambda^3 R^5


def wedge3_5(U):
    """Exact 10-component Plucker 3-vector u_1 ^ u_2 ^ u_3 for U in R^{5x3}."""
    out = np.empty(10, dtype=np.float64)
    for idx, rows in enumerate(COMB3_5):
        out[idx] = np.linalg.det(U[list(rows), :])
    return out


def verify_circuit(name, U0, Us, cs):
    """Assert exact positive Plucker circuit xi_0 === sum_r c_r xi_r to < 1e-12 & genuine 5D span!"""
    assert all(c > 1e-9 for c in cs)
    w0 = wedge3_5(U0)
    ws = sum(c * wedge3_5(U) for c, U in zip(cs, Us))
    err = float(np.max(np.abs(w0 - ws))) / max(1.0, float(np.max(np.abs(w0))))
    # Verify genuine 5D span (all 5 coords spanned by union of columns):
    all_cols = np.hstack([U0] + Us)
    rk = int(np.linalg.matrix_rank(all_cols, tol=1e-9))
    assert err < 1e-12 and rk == 5, f"Circuit {name} failed: err={err}, rk={rk}"
    return err


def build_all_circuits(seed=9701):
    """Build C_4 (m=4), T_5* (m=5), AND 6 random general positive (3,5) Plucker circuits!"""
    U0 = np.vstack([np.eye(3), np.zeros((2, 3))])
    circuits = []

    # 1. Canonical 4-body (3, 5) Plucker circuit C_4 (Sections 5 and 6):
    B_C4 = [
        np.array([[ 1.0,  0.0,  1.0], [ 0.0,  1.0,  1.0]]),
        np.array([[ 1.0,  0.0, -1.0], [ 0.0, -1.0, -1.0]]),
        np.array([[-1.0,  0.0, -1.0], [ 0.0,  1.0, -1.0]]),
        np.array([[-1.0,  0.0,  1.0], [ 0.0, -1.0,  1.0]]),
    ]
    Us_C4 = [np.vstack([np.eye(3), B]) for B in B_C4]
    cs_C4 = [0.25] * 4
    verify_circuit("C4_canonical", U0, Us_C4, cs_C4)
    circuits.append({"name": "C4_canonical", "U0": U0, "Us": Us_C4, "cs": cs_C4})

    # 2. Canonical irreducible 5-body (3, 5) Plucker circuit (T5*) (Sections 4 and 5):
    # Note: Row 2 of B_T5 is negated relative to Eq. (4.1) of the paper (ambient reflection w_2 -> -w_2; ker(B_T5) and P(lambda) are invariant).
    B_T5 = [
        np.array([[ 1.0,  0.0,  0.0], [ 0.0,  1.0, -1.0]]),
        np.array([[ 0.0,  1.0,  0.0], [-1.0,  2.0,  1.0]]),
        np.array([[ 0.0,  0.0,  1.0], [ 1.0, -1.0, -2.0]]),
        np.array([[ 2.0, -1.0,  0.0], [-3.0, -1.0,  1.0]]),
        np.array([[-3.0,  0.0, -1.0], [ 3.0, -1.0,  1.0]]),
    ]
    Us_T5 = [np.vstack([np.eye(3), B]) for B in B_T5]
    cs_T5 = [0.20] * 5
    verify_circuit("T5star_canonical", U0, Us_T5, cs_T5)
    circuits.append({"name": "T5star_canonical", "U0": U0, "Us": Us_T5, "cs": cs_T5})

    # 3. 6 Random General Irreducible Positive (3, 5) Plucker Circuits via exact LP in Lambda^3 R^5!
    rng = np.random.default_rng(seed)
    got = 0
    while got < 6:
        M_pool = 14
        Bs = [rng.normal(0.0, 1.0, (2, 3)) for _ in range(M_pool)]
        Us_p = [np.vstack([np.eye(3), B]) for B in Bs]
        # Stack 10 x M_pool Plucker matrix W_mat; solve W_mat @ c = w0, c >= 0 with random linear objective for basic vertex!
        W_mat = np.column_stack([wedge3_5(U) for U in Us_p])
        w0 = wedge3_5(U0)
        obj = rng.uniform(0.5, 1.5, M_pool)
        res = linprog(obj, A_eq=W_mat, b_eq=w0, bounds=(0.0, None), method="highs")
        if not res.success:
            continue
        c_sol = res.x
        act = [i for i in range(M_pool) if c_sol[i] > 1e-4]
        if len(act) < 4 or len(act) > 10:
            continue
        Us_a = [Us_p[i] for i in act]
        cs_a = [float(c_sol[i]) for i in act]
        # Verify genuine 5D and exact circuit identity:
        try:
            err = verify_circuit(f"RandCirc_{got+1}_m{len(act)}", U0, Us_a, cs_a)
            if err < 1e-12:
                got += 1
                circuits.append({"name": f"RandCirc_{got}_m{len(act)}", "U0": U0, "Us": Us_a, "cs": cs_a})
        except AssertionError:
            continue
    return circuits


# =============================================================================
# 1. EXACT VOLUME EVALUATORS (PRIMARY + INDEPENDENT SECONDARY CROSS-CHECKERS!)
# =============================================================================
def vol_hpoly_slice_polar(P_r):
    """Exact Vol_3({y in R^3 : |<p_j, y>| <= 1}) via polar duality (ConvexHull of +-P_r -> primal vertices -> ConvexHull)."""
    pts = np.vstack([P_r, -P_r])
    try:
        hp = ConvexHull(pts)
        # Check origin strictly inside polar hull (all offsets d < -1e-11):
        d = hp.equations[:, 3]
        if np.any(d >= -1e-11):
            return 0.0  # degenerate / unbounded slice!
        verts = -hp.equations[:, :3] / d[:, None]
        return float(ConvexHull(verts).volume)
    except Exception:
        return 0.0


def vol_hpoly_slice_halfspace_indep(P_r):
    """INDEPENDENT Solver #2 for Family 1: direct scipy.spatial.HalfspaceIntersection at origin 0!"""
    M = len(P_r)
    hs = np.empty((2 * M, 4), dtype=np.float64)
    hs[:M, :3] = P_r; hs[:M, 3] = -1.0
    hs[M:, :3] = -P_r; hs[M:, 3] = -1.0
    hi = HalfspaceIntersection(hs, np.zeros(3, dtype=np.float64))
    return float(ConvexHull(hi.intersections).volume)


def eval_family1_ratio(A_mat, circ, use_indep=False):
    """Evaluate exact Busemann ratio R(B) for H-polytope B = {|Ax| <= 1} on circuit circ."""
    U0, Us, cs = circ["U0"], circ["Us"], circ["cs"]
    vfn = vol_hpoly_slice_halfspace_indep if use_indep else vol_hpoly_slice_polar
    v0 = vfn(A_mat @ U0)
    if v0 <= 1e-15 or not math.isfinite(v0):
        return 0.0
    denom = 0.0
    for U, c in zip(Us, cs):
        vr = vfn(A_mat @ U)
        if vr <= 1e-15 or not math.isfinite(vr):
            return 0.0
        denom += c / vr
    return (1.0 / v0) / denom


def eval_family2_ratio(V_mat, circ):
    """Evaluate exact Busemann ratio R(B) for V-polytope B = conv{+-v_1..+-v_N} in R^5 via exact 5D polar projection!"""
    pts5 = np.vstack([V_mat, -V_mat])
    try:
        hp5 = ConvexHull(pts5)
        d5 = hp5.equations[:, 5]
        if np.any(d5 >= -1e-11):
            return 0.0
        Z_polar = -hp5.equations[:, :5] / d5[:, None]  # Exact vertices of 5D polar B^circ!
    except Exception:
        return 0.0

    def slice_vol(U):
        W_proj = Z_polar @ U  # Exact vertices of (B_{U})^circ = U^T(B^circ)!
        try:
            hp3 = ConvexHull(W_proj)
            d3 = hp3.equations[:, 3]
            if np.any(d3 >= -1e-11):
                return 0.0
            verts3 = -hp3.equations[:, :3] / d3[:, None]
            return float(ConvexHull(verts3).volume)
        except Exception:
            return 0.0

    v0 = slice_vol(circ["U0"])
    if v0 <= 1e-15 or not math.isfinite(v0):
        return 0.0
    denom = 0.0
    for U, c in zip(circ["Us"], circ["cs"]):
        vr = slice_vol(U)
        if vr <= 1e-15 or not math.isfinite(vr):
            return 0.0
        denom += c / vr
    return (1.0 / v0) / denom


def eval_family2_ratio_lp_indep(V_mat, circ, n_dirs=1500):
    """INDEPENDENT Solver #2 for Family 2: direct 5D LP gauge norm r_B(U u)^{-1} = min{sum |a_j| : sum a_j v_j = U u}
       integrated over Fibonacci sphere S^2!"""
    # Build Fibonacci sphere directions on S^2:
    idx = np.arange(n_dirs, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_dirs)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    S2_pts = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    N = len(V_mat)
    A_eq = np.hstack([V_mat.T, -V_mat.T])  # 5 x 2N
    c_lp = np.ones(2 * N, dtype=np.float64)

    def slice_vol_lp(U):
        X_dirs = S2_pts @ U.T  # (n_dirs, 5)
        inv_r3 = np.empty(n_dirs, dtype=np.float64)
        for i in range(n_dirs):
            res = linprog(c_lp, A_eq=A_eq, b_eq=X_dirs[i], bounds=(0.0, None), method="highs")
            if not res.success or res.fun <= 1e-15:
                return 0.0
            inv_r3[i] = res.fun ** (-3.0)
        return (4.0 * math.pi / 3.0) * float(np.mean(inv_r3))

    v0 = slice_vol_lp(circ["U0"])
    denom = sum(c / slice_vol_lp(U) for U, c in zip(circ["Us"], circ["cs"]))
    return (1.0 / v0) / denom


# Precomputed spherical quadrature grids for Family 3 (fast optimization grid + 2 independent verification grids!):
def make_s2_gl_grid(n_th, n_ph):
    t, wt = np.polynomial.legendre.leggauss(n_th)  # z = cos(theta) in [-1, 1]
    r = np.sqrt(np.maximum(0.0, 1.0 - t * t))
    ph = (np.arange(n_ph) + 0.5) * (2.0 * math.pi / n_ph)
    w_ph = 2.0 * math.pi / n_ph
    Z, PH = np.meshgrid(t, ph, indexing="ij")
    R, _ = np.meshgrid(r, ph, indexing="ij")
    W, _ = np.meshgrid(wt * w_ph, np.ones(n_ph), indexing="ij")
    pts = np.column_stack([(R * np.cos(PH)).reshape(-1), (R * np.sin(PH)).reshape(-1), Z.reshape(-1)])
    return pts, (W.reshape(-1) / 3.0)  # integrates (1/3) int_{S^2} N(u)^{-3} dsigma(u)!


def make_s2_fib_grid(n_pts):
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / n_pts
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    th = math.pi * (1.0 + math.sqrt(5.0)) * idx
    pts = np.column_stack([r * np.cos(th), r * np.sin(th), z])
    return pts, np.full(n_pts, (4.0 * math.pi / 3.0) / n_pts, dtype=np.float64)


S2_FAST_PTS, S2_FAST_W = make_s2_gl_grid(22, 44)      # 968 nodes (~0.25 ms / circuit)
S2_FINE_PTS, S2_FINE_W = make_s2_gl_grid(64, 128)     # 8,192 nodes (Verifier #1)
S2_FIB_PTS, S2_FIB_W = make_s2_fib_grid(20000)        # 20,000 Fibonacci nodes (Independent Verifier #2)


def eval_family3_norm(X, T_list, p_list, q_outer, mode="lp_sum"):
    """Guaranteed-convex chiral mixed norm on X (shape (N, 5)):
       mode='lp_sum': (sum_a ||T_a x||_{p_a}^q)^{1/q} (p_a >= 1, q >= 1)
       mode='max':    max_a ||T_a x||_{p_a} (intersection of arbitrarily tilted asymmetric L_{p_a} balls!)."""
    if mode == "max":
        nrm = np.zeros(len(X), dtype=np.float64)
        for T, pv in zip(T_list, p_list):
            Y = np.abs(X @ T.T)
            if pv >= 50.0:
                nv = np.max(Y, axis=1)
            elif abs(pv - 1.0) < 1e-9:
                nv = np.sum(Y, axis=1)
            else:
                nv = np.sum(Y ** pv, axis=1) ** (1.0 / pv)
            nrm = np.maximum(nrm, nv)
        return nrm
    else:
        acc = np.zeros(len(X), dtype=np.float64)
        for T, pv in zip(T_list, p_list):
            Y = np.abs(X @ T.T)
            if pv >= 50.0:
                nv = np.max(Y, axis=1)
            elif abs(pv - 1.0) < 1e-9:
                nv = np.sum(Y, axis=1)
            else:
                nv = np.sum(Y ** pv, axis=1) ** (1.0 / pv)
            acc += nv ** q_outer
        return acc ** (1.0 / q_outer)


def eval_family3_ratio(T_list, p_list, q_outer, mode, circ, grid="fast"):
    pts, w = (S2_FAST_PTS, S2_FAST_W) if grid == "fast" else ((S2_FINE_PTS, S2_FINE_W) if grid == "fine" else (S2_FIB_PTS, S2_FIB_W))
    def svol(U):
        nv = eval_family3_norm(pts @ U.T, T_list, p_list, q_outer, mode=mode)
        if np.any(nv <= 1e-15):
            return 0.0
        return float(np.dot(w, nv ** (-3.0)))
    v0 = svol(circ["U0"])
    if v0 <= 1e-15 or not math.isfinite(v0):
        return 0.0
    denom = 0.0
    for U, c in zip(circ["Us"], circ["cs"]):
        vr = svol(U)
        if vr <= 1e-15 or not math.isfinite(vr):
            return 0.0
        denom += c / vr
    return (1.0 / v0) / denom


# =============================================================================
# 2. MULTI-START EVOLUTIONARY + POWELL/HILL-CLIMB OPTIMIZER WORKERS
# =============================================================================
def hill_climb_polish(x0, eval_fn, rng, n_steps=350, init_sig=0.25):
    """Fast adaptive evolutionary hill-climber + subspace Nelder-Mead/Powell polish (handles non-smooth polytopes cleanly!)."""
    best_x = x0.copy()
    best_v = eval_fn(best_x)
    sig = init_sig
    dim = len(x0)
    for step in range(n_steps):
        if step % 60 == 0 and step > 0:
            sig *= 0.55
        # Try both dense Gaussian perturbation AND sparse 1-5 coord perturbation!
        if step % 2 == 0:
            dx = rng.normal(0.0, sig, dim)
        else:
            dx = np.zeros(dim)
            k_sp = int(rng.integers(1, min(8, dim + 1)))
            idx = rng.choice(dim, size=k_sp, replace=False)
            dx[idx] = rng.normal(0.0, sig * 1.6, k_sp)
        cand = best_x + dx
        v = eval_fn(cand)
        if v > best_v:
            best_v = v; best_x = cand
            # Line-search extrapolation in winning direction:
            cand2 = best_x + 0.7 * dx
            v2 = eval_fn(cand2)
            if v2 > best_v:
                best_v = v2; best_x = cand2
    # Final Powell/Nelder-Mead local refinement on top (capped evals for speed):
    try:
        res = minimize(lambda z: -eval_fn(z), best_x, method="Nelder-Mead", options={"maxfev": 450, "xatol": 1e-5, "fatol": 1e-6})
        if -float(res.fun) > best_v:
            best_v = -float(res.fun); best_x = res.x.copy()
    except Exception:
        pass
    return best_v, best_x


def run_family1_job(args):
    """Worker for Family 1: Unrestricted 5D H-Polytopes B = {|Ax| <= 1} (M facets) on one circuit."""
    circ, M_facets, seed, n_starts = args
    rng = np.random.default_rng(seed)
    t0 = time.time()

    def obj(x):
        return eval_family1_ratio(x.reshape(M_facets, 5), circ, use_indep=False)

    best_r = 0.0; best_A = None
    # Seed 0..4: Warm-starts (5D cube + chiral facets; (x4,x5)-compressed near-tight regimes eps in {0.1, 0.35}; stretched cube!)
    seeds_A = []
    for eps_w in (0.10, 0.35, 1.0):
        sc_w = np.array([1.0, 1.0, 1.0, eps_w, eps_w])
        A_w = np.vstack([np.eye(5) * sc_w[None, :], rng.normal(0.0, 0.6, (M_facets - 5, 5)) * sc_w[None, :]])
        seeds_A.append(A_w)
    sc = np.exp(rng.uniform(-1.5, 1.5, 5))
    seeds_A.append(np.vstack([np.diag(sc), rng.normal(0.0, 0.8, (M_facets - 5, 5)) * sc[None, :]]))
    A_pl = (np.eye(5) + 0.35 * rng.normal(0.0, 1.0, (5, 5))) * np.array([1.0, 1.0, 1.0, 0.25, 0.25])[None, :]
    seeds_A.append(np.vstack([A_pl, rng.normal(0.0, 0.7, (M_facets - 5, 5)) * np.array([1.0, 1.0, 1.0, 0.25, 0.25])[None, :]]))

    # First screen 140 random unrestricted starts (both isotropic & transverse-scaled!) to pick top n_starts:
    screen = [(obj(A.ravel()), A.ravel()) for A in seeds_A]
    for s_i in range(140):
        eps_r = float(np.exp(rng.uniform(-2.8, 0.5))) if (s_i % 2 == 0) else 1.0
        sc_r = np.array([1.0, 1.0, 1.0, eps_r, eps_r])
        A_r = rng.normal(0.0, 1.0, (M_facets, 5)) * np.exp(rng.uniform(-1.4, 1.4, (M_facets, 1))) * sc_r[None, :]
        screen.append((obj(A_r.ravel()), A_r.ravel()))
    screen.sort(key=lambda t: t[0], reverse=True)

    for r_init, x_init in screen[:n_starts]:
        rv, xv = hill_climb_polish(x_init, obj, rng, n_steps=420, init_sig=0.22)
        if rv > best_r:
            best_r = rv; best_A = xv.reshape(M_facets, 5)

    # Also run a compact Differential Evolution directly on M <= 8 for global exploration:
    if M_facets <= 8:
        de = differential_evolution(lambda z: -obj(z), [(-3.0, 3.0)] * (5 * M_facets), maxiter=35, popsize=5, tol=1e-4, seed=seed + 100, polish=False)
        rv, xv = hill_climb_polish(de.x, obj, rng, n_steps=300, init_sig=0.15)
        if rv > best_r:
            best_r = rv; best_A = xv.reshape(M_facets, 5)

    # INDEPENDENT DOUBLE-VERIFICATION via direct HalfspaceIntersection!
    r_indep = eval_family1_ratio(best_A, circ, use_indep=True)
    diff_indep = abs(best_r - r_indep)
    return {
        "family": "F1_Hpoly", "circuit": circ["name"], "M": M_facets,
        "max_R": best_r, "R_indep_halfspace": r_indep, "indep_diff": diff_indep,
        "alarm": bool(r_indep > 1.0001 and best_r > 1.0001),
        "best_A": np.round(best_A, 8).tolist() if best_r > 0.96 else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_family2_job(args):
    """Worker for Family 2: Unrestricted 5D V-Polytopes B = conv{+-v_1..+-v_N} (N vertex pairs) on one circuit."""
    circ, N_verts, seed, n_starts = args
    rng = np.random.default_rng(seed)
    t0 = time.time()

    def obj(x):
        return eval_family2_ratio(x.reshape(N_verts, 5), circ)

    best_r = 0.0; best_V = None
    # Warm-starts: 5D cross-polytope + transverse-stretched (1/eps_w) near-tight regimes + pure random 5D hulls:
    seeds_V = []
    for eps_w in (0.12, 0.35, 1.0):
        sc_w = np.array([1.0, 1.0, 1.0, 1.0 / eps_w, 1.0 / eps_w])
        seeds_V.append(np.vstack([np.eye(5) * sc_w[None, :], rng.normal(0.0, 0.6, (N_verts - 5, 5)) * sc_w[None, :]]))
    V_ch = (np.eye(5) + 0.30 * rng.normal(0.0, 1.0, (5, 5))) * np.array([1.0, 1.0, 1.0, 4.0, 4.0])[None, :]
    seeds_V.append(np.vstack([V_ch, rng.normal(0.0, 0.8, (N_verts - 5, 5)) * np.array([1.0, 1.0, 1.0, 4.0, 4.0])[None, :]]))

    screen = [(obj(V.ravel()), V.ravel()) for V in seeds_V]
    n_scr = 90 if N_verts <= 8 else 40
    for s_i in range(n_scr):
        eps_r = float(np.exp(rng.uniform(-0.5, 2.8))) if (s_i % 2 == 0) else 1.0
        sc_r = np.array([1.0, 1.0, 1.0, eps_r, eps_r])
        V_r = rng.normal(0.0, 1.0, (N_verts, 5)) * np.exp(rng.uniform(-1.4, 1.4, (N_verts, 1))) * sc_r[None, :]
        screen.append((obj(V_r.ravel()), V_r.ravel()))
    screen.sort(key=lambda t: t[0], reverse=True)

    steps_hc = 300 if N_verts <= 8 else 160
    for _, x_init in screen[:n_starts]:
        rv, xv = hill_climb_polish(x_init, obj, rng, n_steps=steps_hc, init_sig=0.22)
        if rv > best_r:
            best_r = rv; best_V = xv.reshape(N_verts, 5)

    # INDEPENDENT DOUBLE-VERIFICATION via direct 5D LP Fibonacci-sphere radial integration (if high ratio or N <= 8)!
    r_lp = eval_family2_ratio_lp_indep(best_V, circ, n_dirs=1200) if (best_r > 0.93 or N_verts <= 7) else None
    return {
        "family": "F2_Vpoly", "circuit": circ["name"], "N": N_verts,
        "max_R": best_r, "R_indep_LP": r_lp,
        "alarm": bool(best_r > 1.0001 and (r_lp is None or r_lp > 1.0001)),
        "best_V": np.round(best_V, 8).tolist() if best_r > 0.96 else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_family3_job(args):
    """Worker for Family 3: Guaranteed-convex chiral/twisted asymmetric mixed-norm & multi-ball 5D bodies."""
    circ, cfg_name, p_list, q_outer, mode, seed = args
    rng = np.random.default_rng(seed)
    t0 = time.time()
    K = len(p_list)
    dim = 25 * K

    def unpack(x):
        return [x[25 * a:25 * (a + 1)].reshape(5, 5) for a in range(K)]

    def obj(x):
        return eval_family3_ratio(unpack(x), p_list, q_outer, mode, circ, grid="fast")

    # Warm starts: transverse-compressed near-tight regimes + chiral rotations + pure random couplings:
    cands = []
    for s_i in range(55):
        eps_r = float(np.exp(rng.uniform(-3.0, 0.3))) if (s_i % 2 == 0) else 1.0
        sc_r = np.array([1.0, 1.0, 1.0, eps_r, eps_r])
        if s_i < 3:
            Ts = [(np.eye(5) + 0.25 * rng.normal(0.0, 1.0, (5, 5))) * sc_r[None, :] for _ in range(K)]
        elif s_i < 6:
            Ts = [(np.diag(np.exp(rng.uniform(-1.5, 1.5, 5))) + 0.35 * rng.normal(0.0, 1.0, (5, 5))) * sc_r[None, :] for _ in range(K)]
        else:
            Ts = [rng.normal(0.0, 1.0, (5, 5)) * np.exp(rng.uniform(-1.3, 1.3, (5, 1))) * sc_r[None, :] for _ in range(K)]
        x0 = np.concatenate([T.ravel() for T in Ts])
        cands.append((obj(x0), x0))
    cands.sort(key=lambda t: t[0], reverse=True)

    best_r = 0.0; best_x = cands[0][1]
    for _, x0 in cands[:4]:
        rv, xv = hill_climb_polish(x0, obj, rng, n_steps=380, init_sig=0.20)
        if rv > best_r:
            best_r = rv; best_x = xv

    # DOUBLE-VERIFY on BOTH 8,192-node Gauss-Legendre AND 20,000-node Fibonacci sphere!
    Ts_best = unpack(best_x)
    r_fine = eval_family3_ratio(Ts_best, p_list, q_outer, mode, circ, grid="fine")
    r_fib = eval_family3_ratio(Ts_best, p_list, q_outer, mode, circ, grid="fib")
    return {
        "family": "F3_ChiralNorm", "circuit": circ["name"], "config": cfg_name,
        "p_list": p_list, "q_outer": q_outer, "mode": mode,
        "R_fast": best_r, "R_fine_8192": r_fine, "R_fib_20k": r_fib,
        "indep_diff": abs(r_fine - r_fib),
        "alarm": bool(r_fine > 1.0001 and r_fib > 1.0001),
        "best_Ts": [np.round(T, 7).tolist() for T in Ts_best] if max(r_fine, r_fib) > 0.96 else None,
        "elapsed_s": round(time.time() - t0, 2),
    }


# Regular icosahedron 6 antipodal vertex pairs (high Mahler volume M ~ 16.5!)
_PHI = 0.5 * (1.0 + math.sqrt(5.0))
ICO_6 = np.array([
    [0.0,  1.0,  _PHI],
    [0.0,  1.0, -_PHI],
    [1.0,  _PHI, 0.0],
    [1.0, -_PHI, 0.0],
    [_PHI, 0.0,  1.0],
    [_PHI, 0.0, -1.0],
], dtype=np.float64)
ICO_6 /= np.linalg.norm(ICO_6[0])

OCT_3 = np.eye(3, dtype=np.float64)

# Chiral skewed triangular antiprism (6 vertex pairs -> non-zonoid, breaks (Z/2)^3!)
ANTIPRISM_6 = np.array([
    [1.0, 0.0, 0.7],
    [-0.5, 0.8660254, 0.7],
    [-0.5, -0.8660254, 0.7],
    [0.8660254, 0.5, -0.55],
    [-0.8660254, 0.5, -0.55],
    [0.0, -1.0, -0.55],
], dtype=np.float64)


def rodrigues_so3(w):
    """Exact SO(3) rotation matrix from axis-angle vector w in R^3."""
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = w / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def check_plucker_irreducible(circ):
    """
    Verify Section 2 Codimension-1 Factor Trap condition:
    No proper nonempty subset S of {1..m} has partial sum omega_S = sum_{r in S} c_r (*xi_r)
    sharing a common 1D factor with *xi_0 = e_4 ^ e_5 (i.e. omega_S ^ e_4 ^ e_5 == 0? No:
    in Lambda^2(R^5), sharing a 1D factor with e_4 ^ e_5 means there exists nonzero v in span(e_4, e_5)
    such that v ^ omega_S == 0, which holds iff the 3x3 top-left skew block of omega_S is zero AND
    its two mixed rows (e_4, e_5) are linearly dependent -> rank <= 1 on E_0^*!).
    """
    # Map U_r = [I_3; B_r] to *xi_r in Lambda^2(R^5) (antisymmetric 5x5 matrix Omega_r):
    # Specifically, xi_0 = e1^e2^e3 -> *xi_0 = e4^e5 (support on indices {3, 4}).
    # For any 5x3 U, *xi has entry (p, q) = sign(p, q, a, b, c) * det(U[[a,b,c], :]).
    def hodge_star_2form(U):
        M = np.zeros((5, 5), dtype=np.float64)
        for p in range(5):
            for q in range(p + 1, 5):
                rem = [i for i in range(5) if i != p and i != q]
                # Permutation parity of (p, q, rem[0], rem[1], rem[2]):
                perm = [p, q] + rem
                inv = sum(1 for a in range(5) for b in range(a + 1, 5) if perm[a] > perm[b])
                sgn = -1.0 if (inv % 2) else 1.0
                val = sgn * float(np.linalg.det(U[rem, :]))
                M[p, q] = val; M[q, p] = -val
        return M

    Omegas = [c * hodge_star_2form(U) for U, c in zip(circ["Us"], circ["cs"])]
    m = len(Omegas)
    for k_sub in range(2, m - 1):
        for sub in itertools.combinations(range(m), k_sub):
            O_s = sum(Omegas[i] for i in sub)
            # Check if there exists nonzero v = a*e4 + b*e5 with v ^ O_s === 0 in Lambda^3(R^5):
            # v ^ O_s == 0 iff (a*O_s[p,q] on 0..2 == 0 and b*O_s[p,q] on 0..2 == 0 -> top-left 3x3 == 0)
            # AND a*O_s[4, j] - b*O_s[3, j] == 0 for j=0,1,2!
            if float(np.max(np.abs(O_s[:3, :3]))) < 1e-9:
                # Check if rows O_s[3, :3] and O_s[4, :3] are linearly dependent:
                M23 = O_s[3:5, :3]
                sv = np.linalg.svd(M23, compute_uv=False)
                if len(sv) < 2 or sv[1] < 1e-8 * max(1.0, sv[0]):
                    return False  # Codimension-1 factor trap detected!
    return True


def compute_rho_proj_hpoly(A_mat, n_restarts=6):
    """
    Theorem 2.1 Eq.(2.1): Exact linear-projection barrier
      rho_proj(K; E_0) = sup_{M in R^{2x3}} Vol_3(K cap E_0) / Vol_3(Pi_M(K))
    for H-polytope K = {z in R^5 : |<a_j, z>| <= 1}.
    Note: K^circ = conv{+-a_j}, Pi_M(K)^circ = pi_{E_0}(K^circ cap F_M) where F_M = {(y, -M y)}.
    Even more directly: Vol_3(Pi_M(K)) = Vol_3(conv{x_v - M^T z_v : v in vert(K)})!
    Compute exact 5D vertices of K once via HalfspaceIntersection (or polar ConvexHull), then minimize Vol_3(Pi_M(K)) over M!
    """
    pts5 = np.vstack([A_mat, -A_mat])
    try:
        hp5 = ConvexHull(pts5)
        d5 = hp5.equations[:, 5]
        if np.any(d5 >= -1e-11):
            return 1.0
        V5 = -hp5.equations[:, :5] / d5[:, None]  # Exact vertices of K in R^5!
    except Exception:
        return 1.0

    v0 = vol_hpoly_slice_polar(A_mat[:, :3])
    if v0 <= 1e-15:
        return 1.0

    Vx = V5[:, :3]; Vz = V5[:, 3:5]

    def proj_vol(m6):
        M = m6.reshape(2, 3)
        P3 = Vx - Vz @ M
        try:
            return float(ConvexHull(P3).volume)
        except Exception:
            return 1e30

    best_pv = proj_vol(np.zeros(6))
    rng = np.random.default_rng(12345)
    for r in range(n_restarts):
        m0 = np.zeros(6) if r == 0 else rng.normal(0.0, 0.4, 6)
        res = minimize(proj_vol, m0, method="Nelder-Mead", options={"maxfev": 300, "xatol": 1e-4, "fatol": 1e-5})
        if float(res.fun) < best_pv:
            best_pv = float(res.fun)
    return min(1.0, v0 / max(1e-30, best_pv))


def compute_rho_proj_vpoly(V_mat, n_restarts=6):
    """Exact rho_proj(K; E_0) for V-polytope K = conv{+-V_mat} in R^5 (vertices are +-V_mat directly!)."""
    pts5 = np.vstack([V_mat, -V_mat])
    try:
        hp5 = ConvexHull(pts5)
        d5 = hp5.equations[:, 5]
        if np.any(d5 >= -1e-11):
            return 1.0
        Z_pol = -hp5.equations[:, :5] / d5[:, None]
        hp3 = ConvexHull(Z_pol[:, :3])
        d3 = hp3.equations[:, 3]
        if np.any(d3 >= -1e-11):
            return 1.0
        v0 = float(ConvexHull(-hp3.equations[:, :3] / d3[:, None]).volume)
    except Exception:
        return 1.0

    Vx = pts5[:, :3]; Vz = pts5[:, 3:5]
    def proj_vol(m6):
        M = m6.reshape(2, 3)
        try:
            return float(ConvexHull(Vx - Vz @ M).volume)
        except Exception:
            return 1e30

    best_pv = proj_vol(np.zeros(6))
    rng = np.random.default_rng(54321)
    for r in range(n_restarts):
        m0 = np.zeros(6) if r == 0 else rng.normal(0.0, 0.4, 6)
        res = minimize(proj_vol, m0, method="Nelder-Mead", options={"maxfev": 300, "xatol": 1e-4, "fatol": 1e-5})
        if float(res.fun) < best_pv:
            best_pv = float(res.fun)
    return min(1.0, v0 / max(1e-30, best_pv))


# =============================================================================
# FAMILY A: SO(3)-ROTATED / SL_3-SHEARED NON-ZONOID FIBER HULLS K_twist!
# =============================================================================
def run_familyA_job(args):
    circ, shape_name, base_verts, mode, seed = args
    rng = np.random.default_rng(seed)
    t0 = time.time()
    Us = circ["Us"]; m = len(Us)
    # Parameterization per slice r = 0..m-1:
    #   mode == 'so3_diag': 3 axis-angle w_r + 3 log-scales s_r (6 params / slice -> 6*m total)
    #   mode == 'gl3':      full 3x3 matrix G_r (9 params / slice -> 9*m total, includes SO(3) + SL_3 shear + volume!)
    p_per = 6 if mode == "so3_diag" else 9

    def unpack_V5(x):
        rows = []
        for r in range(m):
            xr = x[p_per * r : p_per * (r + 1)]
            if mode == "so3_diag":
                R = rodrigues_so3(xr[:3])
                sc = np.exp(np.clip(xr[3:6], -2.5, 2.5))
                G = R * sc[None, :]
            else:
                G = xr.reshape(3, 3)
            V3 = base_verts @ G.T  # (L, 3)
            V5 = V3 @ Us[r].T      # (L, 5)
            rows.append(V5)
        return np.vstack(rows)

    def obj(x):
        V5 = unpack_V5(x)
        return eval_family2_ratio(V5, circ)

    # Screen 70 chiral random starts (plus asymmetric-octahedron warm-starts!):
    screen = []
    for i in range(70):
        if mode == "so3_diag":
            x0 = np.zeros(6 * m)
            for r in range(m):
                x0[6 * r : 6 * r + 3] = rng.uniform(-math.pi, math.pi, 3)
                x0[6 * r + 3 : 6 * r + 6] = rng.uniform(-1.6, 1.6, 3)
        else:
            x0 = rng.normal(0.0, 1.0, 9 * m)
            for r in range(m):
                R = rodrigues_so3(rng.uniform(-math.pi, math.pi, 3))
                S = np.diag(np.exp(rng.uniform(-1.3, 1.3, 3))) + 0.35 * rng.normal(0.0, 1.0, (3, 3))
                x0[9 * r : 9 * r + 9] = (R @ S).ravel()
        screen.append((obj(x0), x0))
    screen.sort(key=lambda t: t[0], reverse=True)

    best_r = 0.0; best_x = None
    n_hc = 220 if len(base_verts) <= 3 else 110
    for _, x_init in screen[:4]:
        rv, xv = hill_climb_polish(x_init, obj, rng, n_steps=n_hc, init_sig=0.25)
        if rv > best_r:
            best_r = rv; best_x = xv

    best_V5 = unpack_V5(best_x)
    rho_p = compute_rho_proj_vpoly(best_V5, n_restarts=6)
    r_lp = eval_family2_ratio_lp_indep(best_V5, circ, n_dirs=1500) if (best_r > 0.94 or len(base_verts) <= 3) else None
    alarm = bool(best_r > 1.0001 and (r_lp is None or r_lp > 1.0001))
    return {
        "family": f"FA_{shape_name}_{mode}", "circuit": circ["name"], "n_vpairs": int(len(best_V5)),
        "max_R": best_r, "R_indep_LP": r_lp, "rho_proj": rho_p,
        "alarm": alarm, "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# FAMILY B: CHIRAL E_r^perp-NORMAL 5D POLYTOPES FILTERED BY rho_proj(K; E_0) < 1!
# =============================================================================
def run_familyB_job(args):
    circ, q_aux, seed = args
    rng = np.random.default_rng(seed)
    t0 = time.time()
    Us = circ["Us"]; m = len(Us)
    Bs = [U[3:5, :] for U in Us]  # each B_r is 2 x 3; E_r^perp = {(-B_r^T w, w) : w in R^2}
    # 2 chiral normals w_{r, 1}, w_{r, 2} per slice (4*m params) + q_aux auxiliary E_0 normals u_b in R^3 (3*q_aux params)
    dim = 4 * m + 3 * q_aux

    def unpack_A(x):
        rows = []
        for r in range(m):
            w1 = x[4 * r : 4 * r + 2]
            w2 = x[4 * r + 2 : 4 * r + 4]
            B = Bs[r]
            rows.append(np.concatenate([-B.T @ w1, w1]))
            rows.append(np.concatenate([-B.T @ w2, w2]))
        for b in range(q_aux):
            ub = x[4 * m + 3 * b : 4 * m + 3 * b + 3]
            rows.append(np.concatenate([ub, np.zeros(2)]))
        return np.array(rows, dtype=np.float64)

    def obj(x):
        return eval_family1_ratio(unpack_A(x), circ, use_indep=False)

    # Screen 160 chiral non-axis-aligned starts & prioritize BOTH high R AND low rho_proj (< 0.92)!
    screen = []
    for i in range(160):
        x0 = np.zeros(dim)
        for r in range(m):
            # Force chiral angles away from multiples of pi/2!
            phi = float(rng.uniform(0.15, 1.40)) + float(rng.integers(0, 4)) * (0.5 * math.pi)
            psi = float(rng.uniform(0.35, 1.35))
            al_r = float(np.exp(rng.uniform(-1.2, 1.2)))
            be_r = float(np.exp(rng.uniform(-1.2, 1.2)))
            x0[4 * r : 4 * r + 2] = [al_r * math.cos(phi), al_r * math.sin(phi)]
            x0[4 * r + 2 : 4 * r + 4] = [be_r * math.cos(phi + psi), be_r * math.sin(phi + psi)]
        for b in range(q_aux):
            x0[4 * m + 3 * b : 4 * m + 3 * b + 3] = rng.normal(0.0, 0.8, 3) * float(np.exp(rng.uniform(-1.0, 1.0)))
        rv = obj(x0)
        if rv > 0.1:
            screen.append((rv, x0))
    screen.sort(key=lambda t: t[0], reverse=True)

    # Also evaluate rho_proj on top 25 screened candidates to pick BOTH highest-R AND most non-complemented starts!
    picks = [t[1] for t in screen[:4]]
    low_rho_cands = []
    for rv, x0 in screen[:25]:
        rp = compute_rho_proj_hpoly(unpack_A(x0), n_restarts=2)
        low_rho_cands.append((rp, rv, x0))
    low_rho_cands.sort(key=lambda t: t[0])  # smallest rho_proj first!
    for rp, rv, x0 in low_rho_cands[:3]:
        picks.append(x0)

    best_r = 0.0; best_A = None
    best_noncomp_r = 0.0; best_noncomp_rho = 1.0
    for x_init in picks:
        rv, xv = hill_climb_polish(x_init, obj, rng, n_steps=380, init_sig=0.22)
        A_c = unpack_A(xv)
        rp_c = compute_rho_proj_hpoly(A_c, n_restarts=4)
        if rp_c < 0.995 and rv > best_noncomp_r:
            best_noncomp_r = rv; best_noncomp_rho = rp_c
        if rv > best_r:
            best_r = rv; best_A = A_c

    r_indep = eval_family1_ratio(best_A, circ, use_indep=True)
    rho_best = compute_rho_proj_hpoly(best_A, n_restarts=6)
    alarm = bool(best_r > 1.0001 and r_indep > 1.0001)
    return {
        "family": f"FB_ErPerp_q{q_aux}", "circuit": circ["name"], "M_facets": int(len(best_A)),
        "max_R": best_r, "R_indep_halfspace": r_indep, "indep_diff": abs(best_r - r_indep),
        "rho_proj_at_best": rho_best, "max_R_noncomp": best_noncomp_r, "rho_proj_noncomp": best_noncomp_rho,
        "alarm": alarm, "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    t0 = time.time()
    print("=== VERIFICATION SUITE: 31st-CONVERGENCE SO(3)-TWISTED FIBER HULLS & CHIRAL E_r^perp NON-COMPLEMENTED POLYTOPES ===", flush=True)
    all_circs = build_all_circuits(seed=9701)
    c4 = all_circs[0]
    t5 = all_circs[1]
    # Filter general random circuits for STRICT Plucker irreducibility (Codimension-1 Factor Trap guard!):
    irred_rand = [c for c in all_circs[2:] if check_plucker_irreducible(c)]
    assert check_plucker_irreducible(c4) and check_plucker_irreducible(t5)
    print(f"  [Plucker Irreducibility Audit]: C_4=IRRED, (T5*)=IRRED, Random={len(irred_rand)}/{len(all_circs[2:])} IRREDUCIBLE!", flush=True)

    # Build Family A jobs (SO(3)-rotated / SL_3-sheared non-zonoid fiber hulls K_twist):
    jobs_A = [
        (c4, "Octa3",      OCT_3,       "so3_diag", 98401),
        (c4, "Octa3",      OCT_3,       "gl3",      98402),
        (c4, "Icosa6",     ICO_6,       "so3_diag", 98403),
        (c4, "AntiPrism6", ANTIPRISM_6, "so3_diag", 98404),
        (t5, "Octa3",      OCT_3,       "so3_diag", 98405),
        (t5, "Octa3",      OCT_3,       "gl3",      98406),
        (t5, "Icosa6",     ICO_6,       "so3_diag", 98407),
        (t5, "AntiPrism6", ANTIPRISM_6, "so3_diag", 98408),
    ]

    # Build Family B jobs (Chiral E_r^perp-normal 5D polytopes filtered for rho_proj < 1):
    jobs_B = [
        (c4, 0, 98501),
        (c4, 2, 98502),
        (c4, 4, 98503),
        (t5, 0, 98504),
        (t5, 2, 98505),
        (t5, 4, 98506),
    ]
    for idx_r, rc in enumerate(irred_rand[:2]):
        jobs_B.append((rc, 0, 98510 + idx_r))
        jobs_B.append((rc, 2, 98520 + idx_r))

    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        res_A = list(ex.map(run_familyA_job, jobs_A))
        res_B = list(ex.map(run_familyB_job, jobs_B))

    print("\n  [FAMILY A — SO(3)/SL_3-Twisted Non-Zonoid Fiber Hulls K_twist]:", flush=True)
    for r in res_A:
        lp_s = f"{r['R_indep_LP']:.5f}" if r["R_indep_LP"] is not None else "n/a"
        print(f"    {r['family']:24s} on {r['circuit']:16s} (vp={r['n_vpairs']:2d}, {r['elapsed_s']:5.1f}s): max_R={r['max_R']:.6f} (LP={lp_s}) | rho_proj={r['rho_proj']:.4f} | ALARM={r['alarm']}", flush=True)

    print("\n  [FAMILY B — Chiral E_r^perp-Normal 5D Polytopes + rho_proj(K; E_0) Barrier Diagnostic]:", flush=True)
    for r in res_B:
        print(f"    {r['family']:16s} on {r['circuit']:16s} (M={r['M_facets']:2d}, {r['elapsed_s']:5.1f}s): max_R={r['max_R']:.6f} (HS={r['R_indep_halfspace']:.6f}, diff={r['indep_diff']:.1e}) | rho_best={r['rho_proj_at_best']:.4f} | noncomp(R={r['max_R_noncomp']:.5f}, rho={r['rho_proj_noncomp']:.4f}) | ALARM={r['alarm']}", flush=True)

    all_res = res_A + res_B
    any_alarm = any(r["alarm"] for r in all_res)
    top_A = max(res_A, key=lambda r: r["max_R"])
    top_B = max(res_B, key=lambda r: r["max_R"])
    top_all = max(all_res, key=lambda r: r["max_R"])
    print(f"\n>>> VERIFICATION SUITE SUMMARY ({time.time()-t0:.1f}s): ANY ALARM (R > 1.0001) = {any_alarm}!", flush=True)
    print(f"    Sharpest Family A (K_twist)  : max_R = {top_A['max_R']:.6f} ({top_A['family']} on {top_A['circuit']}, rho_proj={top_A['rho_proj']:.4f})", flush=True)
    print(f"    Sharpest Family B (E_r^perp) : max_R = {top_B['max_R']:.6f} ({top_B['family']} on {top_B['circuit']}, rho_proj={top_B['rho_proj_at_best']:.4f})", flush=True)

    summary = {
        "any_alarm": any_alarm,
        "irred_random_count": len(irred_rand),
        "family_A_Ktwist": res_A,
        "family_B_ErPerp": res_B,
        "top_A": top_A, "top_B": top_B, "top_overall": top_all,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(DIR, "nonzonoid_5d_stress_run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
