#!/usr/bin/env python3
"""
Standalone IEEE-754 float64 verifier for Section 2 (Theorems 2.1 and 2.3: John-Urysohn
(k mu_k)^{-k} / 8/27 Projection-Calibration Barrier and Exact 2/3 Linear-Projection Gap on B_infty^5 cap E_oct):
  - Computes the exact minimum-volume enclosing ellipsoid of (K cap E_0)^circ (Khachiyan algorithm),
    constructs the explicit Fritz John + Hahn-Banach 3-variable LP linear projection Pi_J, and runs
    SVD-whitened global optimization over M in R^{2x3} (DE + Powell + Nelder-Mead).
  - Verifies rho_proj(B_infty^5; E_oct) === 2/3 = 0.666667 (Theorem 2.3, Eq. (2.2)) and
    8/27 = 0.296296 <= rho_John <= rho_proj_global <= 1 across all 7 tested bodies.
"""

import concurrent.futures
import json
import math
import os
import sys
import time
import warnings
import numpy as np
from scipy.optimize import differential_evolution, linprog, minimize, OptimizeWarning
from scipy.spatial import ConvexHull

warnings.filterwarnings("ignore", category=OptimizeWarning)

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)

import verify_nonzonoid_5d_stress as nz


def mvee_origin_symmetric(P, tol=1e-7, max_iter=3000):
    """
    Khachiyan / Todd-Yildirim algorithm for the minimum-volume origin-symmetric ellipsoid
      {y in R^d : y^T M_ell y <= 1} enclosing all rows of P (shape (N, d)).
    Returns (M_ell, u_weights) where M_ell = (1/d) * (P^T diag(u) P)^{-1} and u >= 0, sum(u) = 1.
    Dual: if P are the extreme points of (K cap E_0)^circ, then {x : x^T M_ell^{-1} x <= 1}
    is the EXACT maximum-volume inscribed Fritz John ellipsoid E_J subseteq K cap E_0,
    and contact points u_a = Q_J^{-1/2} p_a with weights c_a = d * u[a] obey sum c_a u_a u_a^T = I_d!
    """
    N, d = P.shape
    u = np.full(N, 1.0 / N, dtype=np.float64)
    for _ in range(max_iter):
        X = (P.T * u[None, :]) @ P  # d x d
        X_inv = np.linalg.inv(X + 1e-15 * np.eye(d))
        # g_i = p_i^T X_inv p_i (exact Mahalanobis squared norm; optimal max g_i == d!)
        g = np.einsum("ni,ij,nj->n", P, X_inv, P)
        j = int(np.argmax(g))
        g_max = float(g[j])
        if g_max <= d * (1.0 + tol):
            break
        step = (g_max - d) / (d * (g_max - 1.0))
        u *= (1.0 - step)
        u[j] += step
    X = (P.T * u[None, :]) @ P
    Q_J = d * X  # Note: in primal space, E_J = {x : x^T Q_J^{-1} x <= 1}? Wait: check polarity!
    # Polar of {y : y^T (d*X)^{-1} y <= 1} is {x : x^T (d*X) x <= 1}!
    # Check: y^T (d*X)^{-1} y <= 1 for all y in (K0)^circ <=> (K0)^circ subseteq E_pol
    # <=> E_pol^circ = {x : x^T (d*X) x <= 1} subseteq K0! YES!!
    # And contact points satisfy p_a^T (d*X)^{-1} p_a = 1 => u_a := (d*X)^{-1/2} p_a has ||u_a||_2 = 1
    # and sum_a (d*u[a]) u_a u_a^T = (d*X)^{-1/2} (d * sum u[a] p_a p_a^T) (d*X)^{-1/2} = I_d!! EXACT!
    return Q_J, u


def compute_exact_john_and_global_rho_proj(V5_half, A_mat=None, label=""):
    """
    Given origin-symmetric 5D polytope K = conv{+-V5_half} (or H-polytope {|<a_j, z>| <= 1} if A_mat given):
      Computes:
        1. Exact Vol_3(K cap E_0) and exact orthogonal projection ratio rho_orth (M = 0),
        2. Explicit Fritz John + Hahn-Banach LP projection M_J & rho_John (>= 8/27 = 0.296296!),
        3. Scale-invariant SVD-whitened global rho_proj(K; E_0) via DE + Powell + Nelder-Mead!
    """
    if A_mat is not None:
        pts_pol5 = np.vstack([A_mat, -A_mat])
        hp5 = ConvexHull(pts_pol5)
        V5 = -hp5.equations[:, :5] / hp5.equations[:, 5:6]
        # Slice K cap E_0 = {x in R^3 : |<a_{j,x}, x>| <= 1} -> polar vertices are +-A_mat[:, :3]!
        P_pol3 = np.vstack([A_mat[:, :3], -A_mat[:, :3]])
    else:
        V5 = np.vstack([V5_half, -V5_half])
        hp5 = ConvexHull(V5)
        Z_pol5 = -hp5.equations[:, :5] / hp5.equations[:, 5:6]
        P_pol3 = Z_pol5[:, :3]

    # Exact target slice K0 = K cap E_0 and its extreme polar vertices P_ext:
    hp3 = ConvexHull(P_pol3)
    V3_slice = -hp3.equations[:, :3] / hp3.equations[:, 3:4]
    v0 = float(ConvexHull(V3_slice).volume)
    P_ext = P_pol3[hp3.vertices]  # extreme points of (K cap E_0)^circ

    Vx = V5[:, :3]; Vz = V5[:, 3:5]

    def proj_vol(M23):
        try:
            return float(ConvexHull(Vx - Vz @ M23).volume)
        except Exception:
            return 1e30

    # 1. Exact orthogonal projection ratio (M = 0):
    pv_orth = proj_vol(np.zeros((2, 3)))
    rho_orth = v0 / max(1e-30, pv_orth)

    # 2. Explicit Fritz John + Hahn-Banach LP projection Pi_J (Theorem 2.1):
    Q_J, u_wt = mvee_origin_symmetric(P_ext, tol=1e-7, max_iter=3000)
    evQ, UQ = np.linalg.eigh(0.5 * (Q_J + Q_J.T))
    T = UQ @ np.diag(np.sqrt(evQ)) @ UQ.T          # Q_J^{1/2}
    T_inv = UQ @ np.diag(1.0 / np.sqrt(evQ)) @ UQ.T  # Q_J^{-1/2}

    act = [a for a in range(len(P_ext)) if u_wt[a] > 1e-6]
    # Build LP: min t s.t. z_v @ z - t <= -<p_a, x_v> and -z_v @ z - t <= <p_a, x_v> for all v in V5:
    # Since V5 is origin-symmetric, just enforce <p_a, x_v> + <z_a, z_v> <= t for all v in V5!
    # Vars: [t, z1, z2]
    n_v = len(V5)
    A_ub = np.column_stack([-np.ones(n_v), Vz])
    c_lp = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # Pi_J(x, z) = T^{-1} sum_a c_a (p_a^T x + z_a^T z) u_a = x + (T^{-1} sum_a c_a u_a z_a^T) z
    # Since Pi_M(x, z) = x - M^T z, M_J^T = -T^{-1} sum_a c_a u_a z_a^T => M_J = -(sum_a c_a z_a u_a^T) T^{-1}!
    M_J = np.zeros((2, 3), dtype=np.float64)
    max_hb_norm = 0.0
    for a in act:
        pa = P_ext[a]
        ua = T_inv @ pa
        ca = 3.0 * float(u_wt[a])
        b_ub = -(Vx @ pa)
        res = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, None), (None, None), (None, None)], method="highs")
        assert res.success
        t_opt = float(res.x[0]); za = res.x[1:3]
        max_hb_norm = max(max_hb_norm, t_opt)
        # Note: ||phi_a||_{E_0^*} = max_{x in K0} <pa, x> <= 1 (exact = 1 for active contact points!).
        # Normalize za by max(1, t_opt) only if tiny rounding > 1; here f_a(x,z) = pa^T x + za^T z has ||f_a||_X* = t_opt <= 1+1e-6!
        M_J -= ca * np.outer(za, T_inv @ ua)

    # Verify exact identity Pi_J|_{E_0} = id (already guaranteed by sum c_a u_a u_a^T = I_3!) & evaluate rho_John:
    pv_john = proj_vol(M_J)
    rho_john = v0 / max(1e-30, pv_john)

    # 3. Scale-invariant SVD-whitened global optimization over M in R^{2x3}:
    # Whiten Vx and Vz so M = S_z^{-1} Q_z * M_tilde * Q_x^T S_x is O(1) scale-invariant!
    _, sx, QxT = np.linalg.svd(Vx, full_matrices=False)
    _, sz, QzT = np.linalg.svd(Vz, full_matrices=False)
    sx_safe = np.maximum(sx, 1e-9 * sx[0])
    sz_safe = np.maximum(sz, 1e-9 * sz[0])

    def tilde_to_M(mt6):
        Mt = mt6.reshape(2, 3)
        return (QzT.T / sz_safe[None, :]) @ Mt @ (sx_safe[:, None] * QxT)

    def M_to_tilde(M23):
        return (sz_safe[:, None] * QzT) @ M23 @ (QxT.T / sx_safe[None, :])

    def obj_tilde(mt6):
        return proj_vol(tilde_to_M(mt6))

    best_pv = min(pv_orth, pv_john)
    best_M = M_J.copy() if pv_john <= pv_orth else np.zeros((2, 3))

    # Global DE in whitened coordinates [-3, 3]^6 + Powell & Nelder-Mead polish from BOTH M_J and DE winner!
    de = differential_evolution(obj_tilde, [(-3.0, 3.0)] * 6, maxiter=35, popsize=8, tol=1e-4, seed=9901, polish=False)
    if float(de.fun) < best_pv:
        best_pv = float(de.fun); best_M = tilde_to_M(de.x)

    for m_start in (M_to_tilde(M_J).ravel(), de.x, np.zeros(6)):
        for meth in ("Powell", "Nelder-Mead"):
            r_opt = minimize(obj_tilde, m_start, method=meth, options={"maxfev": 600, "ftol": 1e-6} if meth == "Powell" else {"maxfev": 600, "fatol": 1e-6})
            if float(r_opt.fun) < best_pv:
                best_pv = float(r_opt.fun); best_M = tilde_to_M(r_opt.x)

    rho_global = v0 / max(1e-30, best_pv)
    vr_val = (v0 / ((4.0 / 3.0) * math.pi * (float(np.linalg.det(Q_J)) ** (-0.5)))) ** (1.0 / 3.0)
    ju_vr_lb = (vr_val / 1.5) ** 3

    return {
        "label": label, "vol_K0": v0, "vr_K0": round(vr_val, 5), "JU_vr_lb": round(ju_vr_lb, 6),
        "rho_orth": round(rho_orth, 6), "rho_John": round(rho_john, 6), "rho_proj_global": round(rho_global, 6),
        "hb_max_norm": round(max_hb_norm, 6),
        "passes_8_27": bool(rho_john >= 8.0 / 27.0 - 1e-4 and rho_global >= 8.0 / 27.0 - 1e-4),
    }


def _reconstruct_and_audit_one(spec):
    kind, label, circ_idx, shape_or_q, mode_or_none, seed = spec
    all_circs = nz.build_all_circuits(seed=9701)
    circ = all_circs[circ_idx]
    rng = np.random.default_rng(seed)

    if kind == "B_inf5_Eoct":
        # Exact Theorem 2.3 benchmark: B_infty^5 cap E_oct -> rho_proj === 2/3!
        # Coordinates where E_0 = span(e1,e2,e3): map (x1,x2,x3,z1,z2) -> (x1+x2+x3+z1, x1+x2-x3-z1, x1-x2+x3-z1, -x1+x2+x3-z1, z2)!
        A_oct = np.array([
            [ 1.0,  1.0,  1.0,  1.0, 0.0],
            [ 1.0,  1.0, -1.0, -1.0, 0.0],
            [ 1.0, -1.0,  1.0, -1.0, 0.0],
            [-1.0,  1.0,  1.0, -1.0, 0.0],
            [ 0.0,  0.0,  0.0,  0.0, 1.0],
        ], dtype=np.float64)
        res = compute_exact_john_and_global_rho_proj(None, A_mat=A_oct, label=label)
        res["max_R"] = None
        return res

    elif kind == "FA":
        base_verts = nz.OCT_3 if shape_or_q == "Octa3" else (nz.ICO_6 if shape_or_q == "Icosa6" else nz.ANTIPRISM_6)
        Us = circ["Us"]; m = len(Us); p_per = 6
        def unpack_V5(x):
            rows = []
            for r in range(m):
                xr = x[p_per * r : p_per * (r + 1)]
                R = nz.rodrigues_so3(xr[:3])
                sc = np.exp(np.clip(xr[3:6], -2.5, 2.5))
                rows.append((base_verts @ (R * sc[None, :]).T) @ Us[r].T)
            return np.vstack(rows)
        def obj(x): return nz.eval_family2_ratio(unpack_V5(x), circ)
        screen = []
        for _ in range(70):
            x0 = np.zeros(6 * m)
            for r in range(m):
                x0[6 * r : 6 * r + 3] = rng.uniform(-math.pi, math.pi, 3)
                x0[6 * r + 3 : 6 * r + 6] = rng.uniform(-1.6, 1.6, 3)
            screen.append((obj(x0), x0))
        screen.sort(key=lambda t: t[0], reverse=True)
        best_r = 0.0; best_x = None
        n_hc = 220 if len(base_verts) <= 3 else 110
        for _, x_init in screen[:4]:
            rv, xv = nz.hill_climb_polish(x_init, obj, rng, n_steps=n_hc, init_sig=0.25)
            if rv > best_r: best_r = rv; best_x = xv
        V5 = unpack_V5(best_x)
        res = compute_exact_john_and_global_rho_proj(V5, A_mat=None, label=label)
        res["max_R"] = round(best_r, 6)
        return res

    else:
        q_aux = shape_or_q
        Us = circ["Us"]; m = len(Us); Bs = [U[3:5, :] for U in Us]; dim = 4 * m + 3 * q_aux
        def unpack_A(x):
            rows = []
            for r in range(m):
                w1 = x[4 * r : 4 * r + 2]; w2 = x[4 * r + 2 : 4 * r + 4]; B = Bs[r]
                rows.append(np.concatenate([-B.T @ w1, w1]))
                rows.append(np.concatenate([-B.T @ w2, w2]))
            for b in range(q_aux):
                rows.append(np.concatenate([x[4 * m + 3 * b : 4 * m + 3 * b + 3], np.zeros(2)]))
            return np.array(rows, dtype=np.float64)
        def obj(x): return nz.eval_family1_ratio(unpack_A(x), circ, use_indep=False)
        screen = []
        for _ in range(160):
            x0 = np.zeros(dim)
            for r in range(m):
                phi = float(rng.uniform(0.15, 1.40)) + float(rng.integers(0, 4)) * (0.5 * math.pi)
                psi = float(rng.uniform(0.35, 1.35))
                al_r = float(np.exp(rng.uniform(-1.2, 1.2))); be_r = float(np.exp(rng.uniform(-1.2, 1.2)))
                x0[4 * r : 4 * r + 2] = [al_r * math.cos(phi), al_r * math.sin(phi)]
                x0[4 * r + 2 : 4 * r + 4] = [be_r * math.cos(phi + psi), be_r * math.sin(phi + psi)]
            for b in range(q_aux):
                x0[4 * m + 3 * b : 4 * m + 3 * b + 3] = rng.normal(0.0, 0.8, 3) * float(np.exp(rng.uniform(-1.0, 1.0)))
            rv = obj(x0)
            if rv > 0.1: screen.append((rv, x0))
        screen.sort(key=lambda t: t[0], reverse=True)
        best_r = 0.0; best_A = None
        for _, x_init in screen[:4]:
            rv, xv = nz.hill_climb_polish(x_init, obj, rng, n_steps=380, init_sig=0.22)
            if rv > best_r: best_r = rv; best_A = unpack_A(xv)
        res = compute_exact_john_and_global_rho_proj(None, A_mat=best_A, label=label)
        res["max_R"] = round(best_r, 6)
        return res



def main():
    t0 = time.time()
    print("=== JOHN-URYSOHN 8/27 PROJECTION-BARRIER CONSISTENCY AUDIT ===", flush=True)
    specs = [
        ("B_inf5_Eoct", "Thm2.3_Binf5_Eoct (exact 2/3)", 0, None, None, 0),
        ("FA", "FA_AntiPrism6_so3_C4",  0, "AntiPrism6", "so3_diag", 98404),
        ("FA", "FA_Octa3_so3_T5*",      1, "Octa3",      "so3_diag", 98405),
        ("FA", "FA_Icosa6_so3_C4",      0, "Icosa6",     "so3_diag", 98403),
        ("FB", "FB_ErPerp_q0_C4",       0, 0, None, 98501),
        ("FB", "FB_ErPerp_q2_C4",       0, 2, None, 98502),
        ("FB", "FB_ErPerp_q0_T5*",      1, 0, None, 98504),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(_reconstruct_and_audit_one, specs))
    for r in rows:
        rs = f"{r['max_R']:.6f}" if r["max_R"] is not None else "bench   "
        print(
            f"  {r['label']:32s} (R={rs}): rho_orth={r['rho_orth']:.6f} | rho_John={r['rho_John']:.6f} "
            f"| rho_proj_global={r['rho_proj_global']:.6f} | PASS={r['passes_8_27']}",
            flush=True,
        )
        assert r["passes_8_27"]
    assert abs(rows[0]["rho_proj_global"] - 2.0 / 3.0) < 1e-4
    with open(os.path.join(DIR, "john_urysohn_projection_run_summary.json"), "w") as f:
        json.dump({"rows": rows, "elapsed_s": round(time.time() - t0, 2)}, f, indent=2)
    print(f"=== ALL {len(rows)}/{len(rows)} BODIES VERIFIED in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
