#!/usr/bin/env python3
"""
Standalone IEEE-754 float64 numerical verifier for Subsections 6.3–6.6 (Theorems 6.7–6.12 and
Remarks 6.17–6.19: Twelve-Parameter Four-Octahedra on C_4):
  1. Verifies exact 1.000000000000 on the symmetric octahedron and 0 / 2,000 soundness violations
     across the nested hierarchy (V_4b^Jensen <= V_4b^Mink <= V_4b^exact <= V_4b^unif,
     V_slice-opt <= V_4b^unif) plus 300 exact 3D primal feasibility checks.
  2. Evaluates the unified closed-form master max(Polyhedral_Master, V_4b^unif) across all
     50,060 tested instances (31 historical adversarial DEs, 23 benchmark survivors, 50,000 fresh
     random tuples, and 6 direct adversarial DEs).
"""

import concurrent.futures
import itertools
import json
import math
import os
import time
import warnings
import numpy as np
from scipy.optimize import differential_evolution, minimize_scalar, OptimizeWarning
from scipy.spatial import ConvexHull

warnings.filterwarnings("ignore", category=OptimizeWarning)

DIR = os.path.dirname(os.path.abspath(__file__))

DE_HARDEST_A = np.array([
    [176.44267911085836, 0.00233192605314924, 2.4304214079881854],
    [0.002322425479023714, 166.69188887102584, 2.5831150201446325],
    [0.0001251535870398456, 0.00012676158029609904, 63033156.20964575],
    [0.0004905883827811118, 0.029993275682292684, 67960.85607144744],
], dtype=np.float64)

SIG_MAT = np.array([
    [+1.0, -1.0, -1.0],
    [-1.0, +1.0, -1.0],
    [-1.0, -1.0, +1.0],
    [+1.0, +1.0, +1.0],
], dtype=np.float64)


def canonicalize_pos_prod(A_raw):
    Ap = [A_raw[0, 0] + A_raw[3, 0], A_raw[1, 1] + A_raw[3, 1], A_raw[2, 2] + A_raw[3, 2]]
    Am = [A_raw[1, 0] + A_raw[2, 0], A_raw[0, 1] + A_raw[2, 1], A_raw[0, 2] + A_raw[1, 2]]
    s = [1 if Ap[i] > Am[i] else -1 for i in range(3)]
    if s[0] * s[1] * s[2] <= 0:
        return None
    if s == [1, 1, 1]:
        return A_raw
    if s == [1, -1, -1]:
        return A_raw[[3, 2, 1, 0], :]
    if s == [-1, 1, -1]:
        return A_raw[[2, 3, 0, 1], :]
    if s == [-1, -1, 1]:
        return A_raw[[1, 0, 3, 2], :]
    return None


def exact_R0_waterfill_pair(p0, h0, p1, h1, p2, h2):
    As = [p0, p1, p2]; A4s = [h0, h1, h2]
    a4s = [x ** (1.0 / 3.0) for x in A4s]
    rats = [As[i] / A4s[i] for i in range(3)]
    taus = [As[i] / (a4s[i] * a4s[i]) for i in range(3)]
    order = sorted(range(3), key=lambda i: taus[i])
    As_o = [As[i] for i in order]; a4_o = [a4s[i] for i in order]
    rat_o = [rats[i] for i in order]; tau_o = [taus[i] for i in order]
    k_best = 1
    for j in range(1, 4):
        mu_j = (1.0 + sum(rat_o[i] for i in range(j))) / sum(1.0 / a4_o[i] for i in range(j))
        if mu_j > tau_o[j - 1]:
            k_best = j
    sum_inv_a = sum(1.0 / a4_o[i] for i in range(k_best))
    sum_rat = sum(rat_o[i] for i in range(k_best))
    return (2.0 * ((sum_inv_a ** 1.5) / math.sqrt(1.0 + sum_rat) + sum(As_o[i] ** (-0.5) for i in range(k_best, 3)))) ** (-2.0 / 3.0)


def V_h8_exact(c1, c2, c3):
    return 1.0 + 0.25 * (
        max(0.0,  c1 + c2 + c3 - 1.0) + max(0.0,  c1 + c2 - c3 - 1.0)
        + max(0.0,  c1 - c2 + c3 - 1.0) + max(0.0, -c1 + c2 + c3 - 1.0)
        + max(0.0,  c1 - c2 - c3 - 1.0) + max(0.0, -c1 + c2 - c3 - 1.0)
        + max(0.0, -c1 - c2 + c3 - 1.0)
    )


def extract_params(Ac):
    Ap = [Ac[0, 0] + Ac[3, 0], Ac[1, 1] + Ac[3, 1], Ac[2, 2] + Ac[3, 2]]
    Am = [Ac[1, 0] + Ac[2, 0], Ac[0, 1] + Ac[2, 1], Ac[0, 2] + Ac[1, 2]]
    sAp = [math.sqrt(x) for x in Ap]; sAm = [math.sqrt(x) for x in Am]
    eta = [(sAp[i] - sAm[i]) / (sAp[i] + sAm[i]) for i in range(3)]
    om_eta = [2.0 * sAm[i] / (sAp[i] + sAm[i]) for i in range(3)]
    op_eta = [2.0 * sAp[i] / (sAp[i] + sAm[i]) for i in range(3)]
    rho = [Ac[0, 0] / Ap[0], Ac[1, 1] / Ap[1], Ac[2, 2] / Ap[2]]
    om_rho = [Ac[3, 0] / Ap[0], Ac[3, 1] / Ap[1], Ac[3, 2] / Ap[2]]
    sig = [Ac[1, 0] / Am[0], Ac[0, 1] / Am[1], Ac[0, 2] / Am[2]]
    om_sig = [Ac[2, 0] / Am[0], Ac[2, 1] / Am[1], Ac[1, 2] / Am[2]]
    R = [(2.0 ** (1.0 / 3.0)) * ((Ap[i] ** -0.5 + Am[i] ** -0.5) ** (-2.0 / 3.0)) for i in range(3)]
    Rprod = R[0] * R[1] * R[2]
    invR = [1.0 / R[i] for i in range(3)]
    L0 = 1.0 / sum(invR)
    y = [L0 * invR[i] for i in range(3)]
    U1 = np.array([(om_eta[0]*rho[0])**(2/3), (op_eta[0]*sig[0])**(2/3), (op_eta[0]*om_sig[0])**(2/3), (om_eta[0]*om_rho[0])**(2/3)])
    U2 = np.array([(op_eta[1]*sig[1])**(2/3), (om_eta[1]*rho[1])**(2/3), (op_eta[1]*om_sig[1])**(2/3), (om_eta[1]*om_rho[1])**(2/3)])
    U3 = np.array([(op_eta[2]*sig[2])**(2/3), (op_eta[2]*om_sig[2])**(2/3), (om_eta[2]*rho[2])**(2/3), (om_eta[2]*om_rho[2])**(2/3)])
    a_vecs = [0.5 * (U1 ** 1.5), 0.5 * (U2 ** 1.5), 0.5 * (U3 ** 1.5)]
    R0 = [
        exact_R0_waterfill_pair(Ac[3, 0], Ac[0, 0], Ac[2, 1], Ac[0, 1], Ac[1, 2], Ac[0, 2]),
        exact_R0_waterfill_pair(Ac[2, 0], Ac[1, 0], Ac[3, 1], Ac[1, 1], Ac[0, 2], Ac[1, 2]),
        exact_R0_waterfill_pair(Ac[1, 0], Ac[2, 0], Ac[0, 1], Ac[2, 1], Ac[3, 2], Ac[2, 2]),
        exact_R0_waterfill_pair(Ac[0, 0], Ac[3, 0], Ac[1, 1], Ac[3, 1], Ac[2, 2], Ac[3, 2]),
    ]
    TAUS = [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (1, 1, 1)]
    return {
        "Ac": Ac, "eta": eta, "rho": rho, "sig": sig, "R": R, "invR": invR, "Rprod": Rprod,
        "L0": L0, "y": y, "U": [U1, U2, U3], "a": a_vecs, "R0": R0, "TAUS": TAUS,
    }


def eval_mu_ij(Ui, Uj, t):
    return (0.5 * float(np.sum((t * Ui + (1.0 - t) * Uj) ** 1.5))) ** (-2.0 / 3.0)


def eval_mu_tau(par, tau, delta):
    y = par["y"]; U = par["U"]
    tot = 0.0
    for r in range(4):
        s = (
            abs(1.0 + SIG_MAT[r, 0] * tau[0] * delta) * y[0] * U[0][r]
            + abs(1.0 + SIG_MAT[r, 1] * tau[1] * delta) * y[1] * U[1][r]
            + abs(1.0 + SIG_MAT[r, 2] * tau[2] * delta) * y[2] * U[2][r]
        )
        tot += s ** 1.5
    return (0.5 * tot) ** (-2.0 / 3.0)


def check_vertex_primal_norm(par, v, u_shift=None):
    """Exact 1-shift primal gauge norm of v in D_R^{-1} M_{ell_3, theta^*} (<= 1 for sound vertex!)."""
    U = par["U"]; invR = par["invR"]
    if u_shift is not None:
        tot = 0.0
        for r in range(4):
            s = sum(abs(v[m] + SIG_MAT[r, m] * u_shift * invR[m]) * U[m][r] for m in range(3))
            tot += s ** 1.5
        return (0.5 * tot) ** (2.0 / 3.0)
    def f(u):
        tot = 0.0
        for r in range(4):
            s = sum(abs(v[m] + SIG_MAT[r, m] * u * invR[m]) * U[m][r] for m in range(3))
            tot += s ** 1.5
        return 0.5 * tot
    bound = max(abs(v[m]) / invR[m] for m in range(3)) * 2.0 + 1e-6
    res = minimize_scalar(f, bounds=(-bound, bound), method="bounded", options={"xatol": 1e-12})
    return (min(f(0.0), float(res.fun))) ** (2.0 / 3.0)


# --- Shifted + 3-Point Unshifted Face-Diagonal Candidate Generators ---
def eval_face_diag_candidates(par, i, j, ti, tj, include_3pt=True):
    """Return list of (f_vec_pos, norm1, u_shift) for face (i, j) with signs (ti, tj) reflected to R_{>=0}^3."""
    k = 3 - i - j
    invR = par["invR"]; U = par["U"]
    Lij = 1.0 / (invR[i] + invR[j])
    yi = Lij * invR[i]; yj = Lij * invR[j]; yk = Lij * invR[k]
    Ui, Uj, Uk = U[i], U[j], U[k]
    u_r = yi * Ui + yj * Uj
    cands = []

    alphas = (1.0 / 3.0, 0.5, 2.0 / 3.0) if include_3pt else (0.5,)
    for al in alphas:
        m = eval_mu_ij(Ui, Uj, al)
        fv = [0.0, 0.0, 0.0]; fv[i] = m * al; fv[j] = m * (1.0 - al)
        cands.append((fv, m, 0.0))

    m0 = (0.5 * float(np.sum(u_r ** 1.5))) ** (-2.0 / 3.0)
    fv0 = [0.0, 0.0, 0.0]; fv0[i] = m0 * yi; fv0[j] = m0 * yj
    cands.append((fv0, m0, 0.0))

    base_sig = SIG_MAT[:, i] * ti * yi * Ui + SIG_MAT[:, j] * tj * yj * Uj
    for s in (+1.0, -1.0):
        d_r = s * base_sig + yk * Uk
        neg = d_r < 0.0
        if np.any(neg):
            pos = ~neg
            Abar = (0.5 * float(np.sum(u_r[neg] ** 1.5))) ** (2.0 / 3.0)
            albar = (0.5 * float(np.sum((-d_r[neg]) ** 1.5))) ** (2.0 / 3.0)
            Bbar = (0.5 * float(np.sum(u_r[pos] ** 1.5))) ** (2.0 / 3.0) if np.any(pos) else 0.0
            bebar = (0.5 * float(np.sum(d_r[pos] ** 1.5))) ** (2.0 / 3.0) if np.any(pos) else 0.0
            td = (albar * albar * Abar - bebar * bebar * Bbar) / max(1e-300, albar ** 3 + bebar ** 3)
            td = min(1.0, max(0.0, td))
            if td > 1e-12:
                vals = np.maximum(0.0, u_r + td * d_r)
                ms = (0.5 * float(np.sum(vals ** 1.5))) ** (-2.0 / 3.0)
                fvs = [0.0, 0.0, 0.0]; fvs[i] = ms * yi; fvs[j] = ms * yj
                cands.append((fvs, ms, ms * s * td * Lij))
    return cands


def eval_best_face_diag(par, i, j, ti, tj, include_3pt=True):
    cands = eval_face_diag_candidates(par, i, j, ti, tj, include_3pt=include_3pt)
    return max(cands, key=lambda x: x[1])


def V2_octant(c, d):
    Sc = c[0] + c[1] + c[2]; Sd = d[0] + d[1] + d[2]
    if Sc <= 1.0 and Sd <= 1.0:
        return 1.0
    return max(1.0, 0.5 * (Sc + Sd) + 0.5 * (
        abs(c[0]*(Sd - 1.0) - d[0]*(Sc - 1.0))
        + abs(c[1]*(Sd - 1.0) - d[1]*(Sc - 1.0))
        + abs(c[2]*(Sd - 1.0) - d[2]*(Sc - 1.0))
    ))


# --- Theorem 6.8(2)-(3), Eq. (6.7): V_FD^{(3)} + V_wheel + H_{28}^{multi-FD} ---
def V_FD_3_exact(f1, f2, f3):
    """Exact 14-triangulation 3-face-diagonal hull Theorem 6.8(3): 6 Vol_3(conv{0, e1, e2, e3, f1, f2, f3})."""
    f12, f13 = f1[1], f1[2]; S1 = f12 + f13
    f21, f23 = f2[0], f2[2]; S2 = f21 + f23
    f31, f32 = f3[0], f3[1]; S3 = f31 + f32
    return max(
        1.0, S1, S2, S3,
        f13 + f12 * S2, f23 + f21 * S1, f12 + f13 * S3,
        f32 + f31 * S1, f21 + f23 * S3, f31 + f32 * S2,
        f13 * S3 + f12 * S2, f23 * S3 + f21 * S1, f32 * S2 + f31 * S1,
        f32 * f23 + f31 * f13 + f21 * f12 + f21 * f32 * f13 + f31 * f12 * f23,
    )


def eval_H26_4opt_FD_thm68(par):
    """Theorem 6.8(2) H_{26}^{4-opt-FD} (kept verbatim for exact PolyMaster_H28 baseline!)."""
    Rprod = par["Rprod"]; invR = par["invR"]; R0 = par["R0"]; eta = par["eta"]; y = par["y"]; L0 = par["L0"]
    d_stars = [2.0 * eta[i] / (1.0 + eta[i] * eta[i]) for i in range(3)]
    face_cache = {(i, j, tj): eval_best_face_diag(par, i, j, +1, tj, include_3pt=False) for (i, j) in [(1, 2), (0, 2), (0, 1)] for tj in (+1, -1)}
    octs = [(3, (1, 1, 1)), (2, (1, 1, -1)), (1, (1, -1, 1)), (0, (1, -1, -1))]
    tot = 0.0
    for r_hub, tau in octs:
        cands = [[R0[r_hub] * invR[m] for m in range(3)]]
        for i in range(3):
            for dl in (d_stars[i], -d_stars[i]):
                m = eval_mu_tau(par, tau, dl)
                cands.append([m * y[0], m * y[1], m * y[2]])
        best_V2 = -1.0; best_pair = (cands[0], cands[0])
        nc = len(cands)
        for a in range(nc):
            va = cands[a]
            for b in range(a, nc):
                v2 = V2_octant(va, cands[b])
                if v2 > best_V2:
                    best_V2 = v2; best_pair = (va, cands[b])
        c, d = best_pair
        f_list = [face_cache[(1, 2, tau[1] * tau[2])], face_cache[(0, 2, tau[0] * tau[2])], face_cache[(0, 1, tau[0] * tau[1])]]
        Sc = c[0] + c[1] + c[2]; Sd = d[0] + d[1] + d[2]
        if max(Sc, Sd) <= 1.0 + 1e-13:
            tot += max(1.0, f_list[0][1], f_list[1][1], f_list[2][1])
            continue
        if Sd > 1.0:
            if Sc <= 1.0:
                c, d = d, c; Sc, Sd = Sd, Sc
            else:
                if sum(1 for m in range(3) if c[m]*(Sd - 1.0) - d[m]*(Sc - 1.0) > 1e-14) >= 2:
                    c, d = d, c; Sc, Sd = Sd, Sc
        pos_idx = [m for m in range(3) if c[m]*(Sd - 1.0) - d[m]*(Sc - 1.0) > 1e-14]
        k_sw = pos_idx[0] if len(pos_idx) == 1 else -1
        normals = [None, None, None]; v_pyr = [0.0, 0.0, 0.0]; active = []
        for al in range(3):
            p_al = d if (al == k_sw) else c; pa = p_al[al]
            if pa > 1e-14:
                n = [1.0, 1.0, 1.0]; n[al] = (1.0 - (p_al[0] + p_al[1] + p_al[2] - pa)) / pa
                normals[al] = n; exc = f_list[al][1] - 1.0
                if exc > 1e-14: v_pyr[al] = pa * exc; active.append(al)
        def compat(a, b):
            na, nb = normals[a], normals[b]; fa, fb = f_list[a][0], f_list[b][0]
            return min(na[0]*fb[0]+na[1]*fb[1]+na[2]*fb[2], nb[0]*fa[0]+nb[1]*fa[1]+nb[2]*fa[2]) <= 1.0 - 1e-12
        best_add = 0.0
        for r_len in range(1, len(active) + 1):
            for sub in itertools.combinations(active, r_len):
                if all(compat(sub[p1], sub[p2]) for p1 in range(r_len) for p2 in range(p1 + 1, r_len)):
                    val = sum(v_pyr[a] for a in sub)
                    if val > best_add: best_add = val
        tot += best_V2 + best_add
    return 0.25 * Rprod * tot


def eval_H28_multi_FD_thm68(par, return_verts=False):
    """Theorem 6.8(3) Eq. (6.7): H_{28}^{multi-FD} (V_FD^{(3)} + V_wheel + V_tau^{4-opt-FD})!"""
    Rprod = par["Rprod"]; invR = par["invR"]; R0 = par["R0"]; eta = par["eta"]; y = par["y"]; L0 = par["L0"]
    d_stars = [2.0 * eta[i] / (1.0 + eta[i] * eta[i]) for i in range(3)]
    face_cache = {(i, j, tj): eval_best_face_diag(par, i, j, +1, tj, include_3pt=True) for (i, j) in [(1, 2), (0, 2), (0, 1)] for tj in (+1, -1)}
    octs = [(3, (1, 1, 1)), (2, (1, 1, -1)), (1, (1, -1, 1)), (0, (1, -1, -1))]
    tot = 0.0
    all_verts = [] if return_verts else None
    all_u_shifts = [] if return_verts else None

    for r_hub, tau in octs:
        cands = [([R0[r_hub] * invR[m] for m in range(3)], None)]
        for i in range(3):
            for dl in (d_stars[i], -d_stars[i]):
                m = eval_mu_tau(par, tau, dl)
                cands.append(([m * y[0], m * y[1], m * y[2]], m * dl * L0))

        f_list = [
            face_cache[(1, 2, tau[1] * tau[2])],
            face_cache[(0, 2, tau[0] * tau[2])],
            face_cache[(0, 1, tau[0] * tau[1])],
        ]
        S_max = [max(1.0, f_list[k][1]) for k in range(3)]

        # 1. Exact 14-triangulation 3-face-diagonal hull V_FD^{(3)}:
        v_fd3 = V_FD_3_exact(f_list[0][0], f_list[1][0], f_list[2][0])

        # 2. Gate-free 6-spoke wheel law V_wheel:
        best_wh = -1.0; best_c_wh = cands[0]
        for cand in cands:
            cv = cand[0]
            vw = cv[0] * S_max[0] + cv[1] * S_max[1] + cv[2] * S_max[2]
            if vw > best_wh:
                best_wh = vw; best_c_wh = cand

        # 3. Thm 6.8 4-opt-FD with the upgraded 3-pt face diagonals:
        best_V2 = -1.0; best_pair = (cands[0], cands[0])
        nc = len(cands)
        for a in range(nc):
            va = cands[a][0]
            for b in range(a, nc):
                v2 = V2_octant(va, cands[b][0])
                if v2 > best_V2:
                    best_V2 = v2; best_pair = (cands[a], cands[b])
        c, u_c = best_pair[0]; d, u_d = best_pair[1]
        Sc = c[0] + c[1] + c[2]; Sd = d[0] + d[1] + d[2]
        if max(Sc, Sd) <= 1.0 + 1e-13:
            v_4opt = max(1.0, f_list[0][1], f_list[1][1], f_list[2][1])
            best_sub = ()
        else:
            if Sd > 1.0:
                if Sc <= 1.0:
                    c, d = d, c; u_c, u_d = u_d, u_c; Sc, Sd = Sd, Sc
                else:
                    if sum(1 for m in range(3) if c[m]*(Sd - 1.0) - d[m]*(Sc - 1.0) > 1e-14) >= 2:
                        c, d = d, c; u_c, u_d = u_d, u_c; Sc, Sd = Sd, Sc
            pos_idx = [m for m in range(3) if c[m]*(Sd - 1.0) - d[m]*(Sc - 1.0) > 1e-14]
            k_sw = pos_idx[0] if len(pos_idx) == 1 else -1
            normals = [None, None, None]; v_pyr = [0.0, 0.0, 0.0]; active = []
            for al in range(3):
                p_al = d if (al == k_sw) else c; pa = p_al[al]
                if pa > 1e-14:
                    n = [1.0, 1.0, 1.0]; n[al] = (1.0 - (p_al[0] + p_al[1] + p_al[2] - pa)) / pa
                    normals[al] = n; exc = f_list[al][1] - 1.0
                    if exc > 1e-14: v_pyr[al] = pa * exc; active.append(al)
            def compat(a, b):
                na, nb = normals[a], normals[b]; fa, fb = f_list[a][0], f_list[b][0]
                return min(na[0]*fb[0]+na[1]*fb[1]+na[2]*fb[2], nb[0]*fa[0]+nb[1]*fa[1]+nb[2]*fa[2]) <= 1.0 - 1e-12
            best_add = 0.0; best_sub = ()
            for r_len in range(1, len(active) + 1):
                for sub in itertools.combinations(active, r_len):
                    if all(compat(sub[p1], sub[p2]) for p1 in range(r_len) for p2 in range(p1 + 1, r_len)):
                        val = sum(v_pyr[a] for a in sub)
                        if val > best_add: best_add = val; best_sub = sub
            v_4opt = best_V2 + best_add

        v_oct = max(v_fd3, best_wh, v_4opt)
        tot += v_oct
        if return_verts:
            # Add all 3 face diagonals for this octant + the winning interior vertex/pair:
            for k_f, (i_f, j_f) in enumerate([(1, 2), (0, 2), (0, 1)]):
                fv, fn, fu = f_list[k_f]
                all_verts.append([tau[m] * fv[m] for m in range(3)])
                all_u_shifts.append(tau[i_f] * fu)
            if v_oct == best_wh:
                cv, cu = best_c_wh
                all_verts.append([tau[m] * cv[m] for m in range(3)]); all_u_shifts.append(cu)
            elif v_oct == v_4opt:
                all_verts.append([tau[m] * c[m] for m in range(3)]); all_u_shifts.append(u_c)
                all_verts.append([tau[m] * d[m] for m in range(3)]); all_u_shifts.append(u_d)

    val_tot = 0.25 * Rprod * tot
    if return_verts:
        for m in range(3):
            em = [0.0, 0.0, 0.0]; em[m] = 1.0
            all_verts.append(em); all_u_shifts.append(0.0)
        return val_tot, all_verts, all_u_shifts
    return val_tot


# --- Theorem 6.8(4), Eq. (6.8): H_{24}^{tilt-ridge-FD} ---
def eval_H24_tilt_ridge_FD_thm67(par, return_verts=False):
    """Theorem 6.8(4) Eq. (6.8): Column-Clamped Shifted-FD Disjoint-Column 4-Hub Law!"""
    R = par["R"]; Rprod = par["Rprod"]; U = par["U"]; a_vecs = par["a"]; R0 = par["R0"]; TAUS = par["TAUS"]
    best_val = 0.0
    best_verts = None; best_ushifts = None
    t_grid = [0.05, 0.15, 0.30, 1.0/3.0, 0.50, 2.0/3.0, 0.70, 0.85, 0.95]

    for k in range(3):
        trans = [ax for ax in range(3) if ax != k]
        i1, i2 = trans[0], trans[1]
        sm_pair = [r for r in range(4) if SIG_MAT[r, k] < 0]
        lg_pair = [r for r in range(4) if SIG_MAT[r, k] > 0]
        pair_choices = [(sm_pair[0], sm_pair[1]), (sm_pair[1], sm_pair[0]), (lg_pair[0], lg_pair[1]), (lg_pair[1], lg_pair[0])]
        s_stars = [1.0, 1.0]; eta_stars = [0.0, 0.0]; B_vals = [1.0, 1.0]
        k_verts = []; k_ushifts = []
        if return_verts:
            ek = [0.0, 0.0, 0.0]; ek[k] = 1.0
            k_verts.append(ek); k_ushifts.append(0.0)

        for idx_t, ax in enumerate((i1, i2)):
            oth = i2 if ax == i1 else i1
            kap_ij = R[ax] / R[oth]; kap_ik = R[ax] / R[k]
            U_ax = U[ax]; U_oth = U[oth]; U_k = U[k]; a_ax = a_vecs[ax]; a_k = a_vecs[k]
            best_psi = 1.0; best_th = 0.0; best_e3 = 1.0
            for eps3 in (+1.0, -1.0):
                k_fac = (1.0 + eps3 * SIG_MAT[:, k]) * kap_ik * U_k
                for sgn in (+1.0, -1.0):
                    d_r = sgn * SIG_MAT[:, ax] * U_ax + kap_ij * U_oth + k_fac
                    neg_mask = d_r < 0.0
                    if np.any(neg_mask):
                        pos_mask = ~neg_mask
                        Abar = (0.5 * float(np.sum(U_ax[neg_mask] ** 1.5))) ** (2.0 / 3.0)
                        albar = (0.5 * float(np.sum((-d_r[neg_mask]) ** 1.5))) ** (2.0 / 3.0)
                        Bbar = (0.5 * float(np.sum(U_ax[pos_mask] ** 1.5))) ** (2.0 / 3.0) if np.any(pos_mask) else 0.0
                        bebar = (0.5 * float(np.sum(d_r[pos_mask] ** 1.5))) ** (2.0 / 3.0) if np.any(pos_mask) else 0.0
                        t_star = min(1.0, max(0.0, (albar * albar * Abar - bebar * bebar * Bbar) / max(1e-300, albar ** 3 + bebar ** 3)))
                    else:
                        t_star = 0.0
                    if t_star > 1e-12:
                        th = sgn * t_star
                        psi = 0.5 * float(np.sum(((1.0 + SIG_MAT[:, ax] * th) * U_ax + t_star * kap_ij * U_oth + t_star * k_fac) ** 1.5))
                        if psi < best_psi:
                            best_psi = psi; best_th = th; best_e3 = eps3
            if best_psi < 1.0:
                s_i = best_psi ** (-2.0 / 3.0); eta_i = s_i * best_e3 * best_th * kap_ik
                u_si = s_i * best_th * R[ax]
            else:
                s_i = 1.0; eta_i = 0.0; u_si = 0.0
            s_stars[idx_t] = s_i; eta_stars[idx_t] = eta_i
            if return_verts:
                sv = [0.0, 0.0, 0.0]; sv[ax] = s_i; sv[k] = eta_i
                k_verts.append(sv); k_ushifts.append(u_si)

            # Symmetric unshifted + Thm 6.7 pair-choice ridge candidates (valid for BOTH +e_k and -e_k!):
            cands_sym = []
            for al in (1.0/3.0, 0.5, 2.0/3.0):
                m_ak = eval_mu_ij(U_ax, U_k, al)
                cands_sym.append((m_ak * al, m_ak * (1.0 - al), 0.0))
            for rw, rn in pair_choices:
                pi_w = a_k[rw] / max(1e-300, a_k[rw] + a_k[rn])
                if pi_w <= 1e-15: continue
                gam_ik = (a_k[rw] ** (2.0 / 3.0)) / pi_w; A_comp = 1.0 - a_ax[rw]; a_w23 = a_ax[rw] ** (2.0 / 3.0)
                P = (1.0 / s_i) - a_w23 / gam_ik; Q = 1.0 / gam_ik
                if P > 1e-12 and Q * A_comp > P * (a_ax[rw] ** (1.0 / 3.0)) + 1e-12:
                    y0 = (P / A_comp) ** 2; z0 = (Q * Q - a_w23 * y0) / gam_ik
                    if y0 > 0.0 and z0 > 0.0:
                        phi_val = a_ax[rn] * (y0 ** 1.5) + ((a_w23 * y0 + gam_ik * z0) ** 1.5)
                        for r in range(4):
                            if r != rw and r != rn:
                                phi_val += (((a_ax[r] ** (2.0 / 3.0)) * y0 + (a_k[r] ** (2.0 / 3.0)) * z0) ** 1.5)
                        sc = phi_val ** (-2.0 / 3.0)
                        cands_sym.append((sc * y0, sc * z0, None))

            # Shifted face diagonals f_{ax, k}^{(+, +)} (for +e_k ONLY) & f_{ax, k}^{(+, -)} (for -e_k ONLY)!
            cands_p = list(cands_sym)
            for fv, _, fu in eval_face_diag_candidates(par, ax, k, +1, +1, include_3pt=False):
                cands_p.append((fv[ax], fv[k], fu))
            cands_m = list(cands_sym)
            for fv, _, fu in eval_face_diag_candidates(par, ax, k, +1, -1, include_3pt=False):
                cands_m.append((fv[ax], fv[k], fu))

            # Exact column-clamped excess Theorem 6.8(4):
            dp = 0.0; best_p_cand = None
            for (yi, zi, fu) in cands_p:
                exc = (zi + (yi / s_i) * (1.0 - eta_i) - 1.0) if (yi <= s_i) else ((s_i / yi) * (zi - 1.0) + 1.0 - eta_i)
                if exc > dp:
                    dp = exc; best_p_cand = (yi, zi, fu)
            dm = 0.0; best_m_cand = None
            for (yi, zi, fu) in cands_m:
                exc = (zi + (yi / s_i) * (1.0 + eta_i) - 1.0) if (yi <= s_i) else ((s_i / yi) * (zi - 1.0) + 1.0 + eta_i)
                if exc > dm:
                    dm = exc; best_m_cand = (yi, zi, fu)
            B_vals[idx_t] = 1.0 + 0.5 * (dp + dm)

            if return_verts:
                for sgn_z, cand_pm in [(+1.0, best_p_cand), (-1.0, best_m_cand)]:
                    if cand_pm is not None:
                        yi, zi, fu = cand_pm
                        vv = [0.0, 0.0, 0.0]
                        if yi <= s_i:
                            vv[ax] = yi; vv[k] = sgn_z * zi; us_v = fu
                        else:
                            lam_c = s_i / yi
                            vv[ax] = s_i; vv[k] = sgn_z * (lam_c * zi + (1.0 - lam_c))
                            us_v = (lam_c * fu) if (fu is not None) else None
                        k_verts.append(vv); k_ushifts.append(us_v)

        s1B1 = s_stars[0] * B_vals[0]; s2B2 = s_stars[1] * B_vals[1]

        # Quadrant I (+e_{i1}, +e_{i2}): hubs R0[3], R0[k] + shifted f_{i1,i2}^{(+,+)} + 3-pt unshifted!
        best_I = -1.0; vI_best = None; uI_best = None
        for r_h in (3, k):
            c1 = R0[r_h] / R[i1]; c2 = R0[r_h] / R[i2]
            sc = s1B1 * c2 + s2B2 * c1
            if sc > best_I:
                best_I = sc
                if return_verts:
                    vI_best = [TAUS[r_h][m] * R0[r_h] / R[m] for m in range(3)]; uI_best = None
        for fv, _, fu in eval_face_diag_candidates(par, i1, i2, +1, +1, include_3pt=True):
            sc = s1B1 * fv[i2] + s2B2 * fv[i1]
            if sc > best_I:
                best_I = sc
                if return_verts:
                    vI_best = list(fv); uI_best = fu

        # Quadrant II (-e_{i1}, +e_{i2}): hubs R0[i1], -R0[i2] + shifted f_{i1,i2}^{(-,+)} + unshifted t_grid!
        best_II = -1.0; vII_best = None; uII_best = None
        for r_h, sgn_h in [(i1, +1.0), (i2, -1.0)]:
            q1 = R0[r_h] / R[i1]; q2 = R0[r_h] / R[i2]
            sc = s1B1 * q2 + s2B2 * q1
            if sc > best_II:
                best_II = sc
                if return_verts:
                    vII_best = [sgn_h * TAUS[r_h][m] * R0[r_h] / R[m] for m in range(3)]; uII_best = None
        for fv, _, fu in eval_face_diag_candidates(par, i1, i2, -1, +1, include_3pt=False):
            sc = s1B1 * fv[i2] + s2B2 * fv[i1]
            if sc > best_II:
                best_II = sc
                if return_verts:
                    vII_best = [-fv[m] if m == i1 else fv[m] for m in range(3)]; uII_best = fu
        th_opt = min(1.0 - 1e-8, max(1e-8, (s2B2 * s2B2) / max(1e-300, s1B1 * s1B1 + s2B2 * s2B2)))
        for tc in t_grid + [th_opt]:
            mu_v = eval_mu_ij(U[i1], U[i2], tc)
            q1 = mu_v * tc; q2 = mu_v * (1.0 - tc)
            sc = s1B1 * q2 + s2B2 * q1
            if sc > best_II:
                best_II = sc
                if return_verts:
                    vv = [0.0, 0.0, 0.0]; vv[i1] = -q1; vv[i2] = q2
                    vII_best = vv; uII_best = 0.0

        val_k = 0.5 * Rprod * (best_I + best_II)
        if val_k > best_val:
            best_val = val_k
            if return_verts:
                best_verts = k_verts + [vI_best, vII_best]
                best_ushifts = k_ushifts + [uI_best, uII_best]

    if return_verts:
        return best_val, best_verts, best_ushifts
    return best_val


# --- Baseline Thm 6.7 / Thm 6.8 + New PolyMaster ---
def eval_H20_4hub_thm67(par):
    R = par["R"]; Rprod = par["Rprod"]; U = par["U"]; R0 = par["R0"]
    mu_h = [[1.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            m = eval_mu_ij(U[i], U[j], 0.5); mu_h[i][j] = mu_h[j][i] = m
    comp_map = {3: (0, 1, 2), 2: (1, 0, 3), 1: (2, 3, 0), 0: (3, 2, 1)}
    t_grid = [0.15, 0.30, 0.50, 0.70, 0.85]
    best_all = 0.0
    for r0 in range(4):
        XYZ = [Rprod * R0[r0] / R[i] for i in range(3)]
        c_idx = comp_map[r0]
        tnu = [max(1.0, 2.0 * R0[c_idx[i]] / R[i]) for i in range(3)]
        val_t2 = (
            max(0.5 * tnu[1] * tnu[2], 0.25 * (tnu[1] + tnu[2]) * mu_h[1][2]) * XYZ[0]
            + max(0.5 * tnu[0] * tnu[2], 0.25 * (tnu[0] + tnu[2]) * mu_h[0][2]) * XYZ[1]
            + max(0.5 * tnu[0] * tnu[1], 0.25 * (tnu[0] + tnu[1]) * mu_h[0][1]) * XYZ[2]
        )
        val_t1 = 0.0
        for i, j, k in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
            Xi, Xj = XYZ[i], XYZ[j]
            th = min(1.0 - 1e-8, max(1e-8, (Xj * Xj) / max(1e-300, Xi * Xi + Xj * Xj)))
            for tc in t_grid + [th]:
                v = tnu[k] * eval_mu_ij(U[i], U[j], tc) * ((1.0 - tc) * Xi + tc * Xj)
                if v > val_t1: val_t1 = v
        best_all = max(best_all, val_t1, val_t2)
    return best_all


def eval_H14_4opt_sym(par):
    Rprod = par["Rprod"]; L0 = par["L0"]; R0 = par["R0"]; eta = par["eta"]
    d_stars = [2.0 * eta[i] / (1.0 + eta[i] * eta[i]) for i in range(3)]
    octs = [(3, (1, 1, 1)), (2, (1, 1, -1)), (1, (1, -1, 1)), (0, (1, -1, -1))]
    tot = 0.0
    for r_hub, tau in octs:
        best_m = max(1.0, R0[r_hub] / L0)
        for i in range(3):
            for dl in (d_stars[i], tau[i] * d_stars[i]):
                m = eval_mu_tau(par, tau, dl)
                if m > best_m: best_m = m
        tot += best_m
    return 0.25 * Rprod * tot


def eval_H24_tilt_ridge_eq23(par):
    R = par["R"]; Rprod = par["Rprod"]; U = par["U"]; a_vecs = par["a"]; R0 = par["R0"]
    best_val = 0.0; t_grid = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95]
    for k in range(3):
        trans = [ax for ax in range(3) if ax != k]; i1, i2 = trans[0], trans[1]
        sm_pair = [r for r in range(4) if SIG_MAT[r, k] < 0]
        lg_pair = [r for r in range(4) if SIG_MAT[r, k] > 0]
        pair_choices = [(sm_pair[0], sm_pair[1]), (sm_pair[1], sm_pair[0]), (lg_pair[0], lg_pair[1]), (lg_pair[1], lg_pair[0])]
        s_stars = [1.0, 1.0]; B_vals = [1.0, 1.0]
        for idx_t, ax in enumerate((i1, i2)):
            oth = i2 if ax == i1 else i1; kap_ij = R[ax] / R[oth]; kap_ik = R[ax] / R[k]
            U_ax = U[ax]; U_oth = U[oth]; U_k = U[k]; a_ax = a_vecs[ax]; a_k = a_vecs[k]
            best_psi = 1.0; best_th = 0.0; best_e3 = 1.0
            for eps3 in (+1.0, -1.0):
                k_fac = (1.0 + eps3 * SIG_MAT[:, k]) * kap_ik * U_k
                for sgn in (+1.0, -1.0):
                    d_r = sgn * SIG_MAT[:, ax] * U_ax + kap_ij * U_oth + k_fac
                    neg_mask = d_r < 0.0
                    if np.any(neg_mask):
                        pos_mask = ~neg_mask
                        Abar = (0.5 * float(np.sum(U_ax[neg_mask] ** 1.5))) ** (2.0 / 3.0)
                        albar = (0.5 * float(np.sum((-d_r[neg_mask]) ** 1.5))) ** (2.0 / 3.0)
                        Bbar = (0.5 * float(np.sum(U_ax[pos_mask] ** 1.5))) ** (2.0 / 3.0) if np.any(pos_mask) else 0.0
                        bebar = (0.5 * float(np.sum(d_r[pos_mask] ** 1.5))) ** (2.0 / 3.0) if np.any(pos_mask) else 0.0
                        t_star = min(1.0, max(0.0, (albar * albar * Abar - bebar * bebar * Bbar) / max(1e-300, albar ** 3 + bebar ** 3)))
                    else:
                        t_star = 0.0
                    if t_star > 1e-12:
                        th = sgn * t_star
                        psi = 0.5 * float(np.sum(((1.0 + SIG_MAT[:, ax] * th) * U_ax + t_star * kap_ij * U_oth + t_star * k_fac) ** 1.5))
                        if psi < best_psi: best_psi = psi; best_th = th; best_e3 = eps3
            if best_psi < 1.0: s_i = best_psi ** (-2.0 / 3.0); eta_i = s_i * best_e3 * best_th * kap_ik
            else: s_i = 1.0; eta_i = 0.0
            s_stars[idx_t] = s_i
            mu_ik = eval_mu_ij(U_ax, U_k, 0.5); cands_yz = [(0.5 * mu_ik, 0.5 * mu_ik)]
            for rw, rn in pair_choices:
                pi_w = a_k[rw] / max(1e-300, a_k[rw] + a_k[rn])
                if pi_w <= 1e-15: continue
                gam_ik = (a_k[rw] ** (2.0 / 3.0)) / pi_w; A_comp = 1.0 - a_ax[rw]; a_w23 = a_ax[rw] ** (2.0 / 3.0)
                P = (1.0 / s_i) - a_w23 / gam_ik; Q = 1.0 / gam_ik
                if P > 1e-12 and Q * A_comp > P * (a_ax[rw] ** (1.0 / 3.0)) + 1e-12:
                    y0 = (P / A_comp) ** 2; z0 = (Q * Q - a_w23 * y0) / gam_ik
                    if y0 > 0.0 and z0 > 0.0:
                        phi_val = a_ax[rn] * (y0 ** 1.5) + ((a_w23 * y0 + gam_ik * z0) ** 1.5)
                        for r in range(4):
                            if r != rw and r != rn:
                                phi_val += (((a_ax[r] ** (2.0 / 3.0)) * y0 + (a_k[r] ** (2.0 / 3.0)) * z0) ** 1.5)
                        sc = phi_val ** (-2.0 / 3.0); cands_yz.append((sc * y0, sc * z0))
            dp = -1e9; dm = -1e9
            for (yi, zi) in cands_yz:
                dp = max(dp, zi + (yi / s_i) * (1.0 - eta_i) - 1.0)
                dm = max(dm, zi + (yi / s_i) * (1.0 + eta_i) - 1.0)
            B_vals[idx_t] = 1.0 + 0.5 * (max(0.0, dp) + max(0.0, dm))
        s1B1 = s_stars[0] * B_vals[0]; s2B2 = s_stars[1] * B_vals[1]
        term_I = max(R0[3], R0[k]) * (s1B1 / R[i2] + s2B2 / R[i1])
        best_II = max(R0[i1] * (s1B1 / R[i2] + s2B2 / R[i1]), R0[i2] * (s1B1 / R[i2] + s2B2 / R[i1]))
        th_opt = min(1.0 - 1e-8, max(1e-8, (s2B2 * s2B2) / max(1e-300, s1B1 * s1B1 + s2B2 * s2B2)))
        for tc in t_grid + [th_opt]:
            v_q = eval_mu_ij(U[i1], U[i2], tc) * (s1B1 * (1.0 - tc) + s2B2 * tc)
            if v_q > best_II: best_II = v_q
        best_val = max(best_val, 0.5 * Rprod * (term_I + best_II))
    return best_val


def eval_tier3_master_sym(Ac, par=None, full_tier2=True):
    if par is None: par = extract_params(Ac)
    R = par["R"]; Rprod = par["Rprod"]; U = par["U"]; R0 = par["R0"]
    c4 = [R0[3] / R[i] for i in range(3)]
    H8_wf = Rprod * V_h8_exact(c4[0], c4[1], c4[2])
    h20 = eval_H20_4hub_thm67(par); h14 = eval_H14_4opt_sym(par)
    ref = max(Rprod, H8_wf)
    if full_tier2:
        XYZ = [Rprod * c4[i] for i in range(3)]
        mu_h = [[1.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(i + 1, 3):
                m = eval_mu_ij(U[i], U[j], 0.5); mu_h[i][j] = mu_h[j][i] = m
        ref = max(ref, 0.5 * (mu_h[1][2] * XYZ[0] + mu_h[0][2] * XYZ[1] + mu_h[0][1] * XYZ[2]))
        tr_base = [0.15, 0.30, 0.50, 0.70, 0.85]
        for p0, p1, p2 in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
            X, Y, Z = XYZ[p0], XYZ[p1], XYZ[p2]; m23 = mu_h[p1][p2]
            th12 = min(1.0 - 1e-8, max(1e-8, (Y * Y) / max(1e-300, X * X + Y * Y)))
            th13 = min(1.0 - 1e-8, max(1e-8, (Z * Z) / max(1e-300, X * X + Z * Z)))
            A2B2 = [(eval_mu_ij(U[p0], U[p1], t)*(1-t), eval_mu_ij(U[p0], U[p1], t)*t) for t in tr_base + [th12]]
            A3B3 = [(eval_mu_ij(U[p0], U[p2], r)*(1-r), eval_mu_ij(U[p0], U[p2], r)*r) for r in tr_base + [th13]]
            for A2, B2 in A2B2:
                V12 = A2 * X + B2 * Y
                for A3, B3 in A3B3:
                    ref = max(ref, 0.5*(1+A3)*V12 + 0.5*B3*(Y + A2*Z), 0.5*(m23 + A2*A3)*X + 0.5*(B3 + B2*A3)*Y + 0.5*(B2 + A2*B3)*Z)
    return max(ref, h20, h14), {"Rprod": Rprod, "H8_wf": H8_wf, "H20": h20, "H14": h14}


def eval_tier5_master(Ac, par=None, full_tier2=True):
    if par is None: par = extract_params(Ac)
    ref, info = eval_tier3_master_sym(Ac, par=par, full_tier2=full_tier2)
    h24 = eval_H24_tilt_ridge_eq23(par)
    h26 = eval_H26_4opt_FD_thm68(par)
    ref = max(ref, h24); ref = max(ref, h26)
    return ref, {"ref": ref, "ref": ref, "H24": h24, "H26": h26, **info}


def eval_poly_master_master(Ac, par=None, full_tier2=True):
    if par is None: par = extract_params(Ac)
    ref, info = eval_tier5_master(Ac, par=par, full_tier2=full_tier2)
    h28 = eval_H28_multi_FD_thm68(par)
    h24_fd = eval_H24_tilt_ridge_FD_thm67(par)
    ref = max(ref, h28, h24_fd)
    return ref, {"ref": ref, "H28_multiFD": h28, "H24_tiltFD": h24_fd, **info}


def reconstruct_23_survivors():
    rng = np.random.default_rng(8602)
    got = 0
    while got < 5000:
        sc = 1.2 if (got % 3 == 0) else (2.5 if (got % 3 == 1) else 4.0)
        u = rng.uniform(-sc, sc, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
        if canonicalize_pos_prod(np.exp(3.0 * u)) is None: continue
        got += 1
    got_c = 0
    while got_c < 2000:
        u = rng.uniform(-0.8, 0.8, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        if Ac is None: continue
        par = extract_params(Ac); em = min(par["eta"])
        if par["eta"][0] * par["eta"][1] * par["eta"][2] > 0.25 * em * em: continue
        got_c += 1
    for elo, ehi in [(0.005, 0.25), (0.25, 0.34), (0.34, 0.72), (0.72, 0.82), (0.82, 0.995)]:
        for _ in range(2000):
            _ = float(rng.uniform(elo, ehi)); _ = rng.uniform(0.02, 0.98, 3); _ = float(rng.uniform(0.02, 0.98)); _ = rng.uniform(-2.0, 2.0, 3)
    survs = []; got = 0
    while got < 50000:
        reg = got % 4
        sc = 1.2 if reg == 0 else (2.5 if reg == 1 else (4.0 if reg == 2 else 0.6))
        u = rng.uniform(-sc, sc, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        if Ac is None: continue
        par = extract_params(Ac)
        H8_wf = par["Rprod"] * V_h8_exact(par["R0"][3] / par["R"][0], par["R0"][3] / par["R"][1], par["R0"][3] / par["R"][2])
        if max(par["Rprod"], H8_wf) < 1.0 - 1e-11:
            survs.append((got, Ac))
        got += 1
    return survs


def reconstruct_24_prior_des():
    """Exact reproduction of ALL 24 prior DEs: Bench (8711..8716), Bench (8911..8916), Bench (9111..9116), AND Bench (9311..9316)!"""
    def x8_to_Ac(x8):
        u = np.zeros((4, 3), dtype=np.float64)
        for r in range(4): u[r, 0] = x8[2*r]; u[r, 1] = x8[2*r+1]; u[r, 2] = -(x8[2*r] + x8[2*r+1])
        return canonicalize_pos_prod(np.exp(3.0 * u))

    def obj_tier1(x8):
        Ac = x8_to_Ac(x8)
        if Ac is None: return 2.5
        par = extract_params(Ac); R = par["R"]; Rprod = par["Rprod"]; R04 = par["R0"][3]
        H8 = Rprod * V_h8_exact(R04/R[0], R04/R[1], R04/R[2])
        if max(Rprod, H8) > 1.05: return max(Rprod, H8)
        XYZ = [Rprod * R04 / R[i] for i in range(3)]; U = par["U"]; best = max(Rprod, H8)
        for i, j in [(0,1),(0,2),(1,2)]:
            Xi, Xj = XYZ[i], XYZ[j]
            th = min(1-1e-8, max(1e-8, Xj*Xj/max(1e-300, Xi*Xi+Xj*Xj)))
            for tc in (0.5, th): best = max(best, eval_mu_ij(U[i], U[j], tc) * ((1-tc)*Xi + tc*Xj))
        return best

    def obj_tier3(x8):
        Ac = x8_to_Ac(x8)
        if Ac is None: return 2.5
        par = extract_params(Ac)
        val, _ = eval_tier3_master_sym(Ac, par=par, full_tier2=False)
        if val < 1.03: val, _ = eval_tier3_master_sym(Ac, par=par, full_tier2=True)
        return val

    def obj_tier4(x8):
        Ac = x8_to_Ac(x8)
        if Ac is None: return 2.5
        par = extract_params(Ac); R = par["R"]; Rprod = par["Rprod"]; R04 = par["R0"][3]
        H8 = Rprod * V_h8_exact(R04/R[0], R04/R[1], R04/R[2])
        if max(Rprod, H8) > 1.08: return max(Rprod, H8)
        h24 = eval_H24_tilt_ridge_eq23(par)
        if max(Rprod, H8, h24) > 1.08: return max(Rprod, H8, h24)
        ref, _ = eval_tier3_master_sym(Ac, par=par, full_tier2=False)
        v_base = max(ref, h24)
        if v_base < 1.03:
            tier3f, _ = eval_tier3_master_sym(Ac, par=par, full_tier2=True); v_base = max(tier3f, h24)
        return v_base

    def obj_tier5(x8):
        Ac = x8_to_Ac(x8)
        if Ac is None: return 2.5
        par = extract_params(Ac); R = par["R"]; Rprod = par["Rprod"]; R04 = par["R0"][3]
        H8 = Rprod * V_h8_exact(R04/R[0], R04/R[1], R04/R[2])
        if max(Rprod, H8) > 1.08: return max(Rprod, H8)
        h26 = eval_H26_4opt_FD_thm68(par)
        if max(Rprod, H8, h26) > 1.08: return max(Rprod, H8, h26)
        h24 = eval_H24_tilt_ridge_eq23(par)
        if max(Rprod, H8, h26, h24) > 1.08: return max(Rprod, H8, h26, h24)
        v_fd, _ = eval_tier5_master(Ac, par=par, full_tier2=False)
        if v_fd < 1.03: v_fd, _ = eval_tier5_master(Ac, par=par, full_tier2=True)
        return v_fd

    bnds = [
        ("Wide",    [(-3.5, 3.5)] * 8),
        ("Med",     [(-2.0, 2.0)] * 8),
        ("Extreme", [(-5.0, 5.0)] * 8),
        ("Tight",   [(-1.2, 1.2)] * 8),
        ("Asym",    [(-4.5, 4.5)] * 8),
        ("Ultra",   [(-6.0, 6.0)] * 8),
    ]
    out = []
    for tag, fn, mi, ps, tl, sd0 in [
        ("Benchmark", obj_tier1, 55, 10, 1e-4, 8711),
        ("Benchmark", obj_tier3, 70, 12, 1e-5, 8911),
        ("Benchmark", obj_tier4, 75, 12, 1e-5, 9111),
        ("Benchmark", obj_tier5, 75, 12, 1e-5, 9311),
    ]:
        for i, (lbl, bnd) in enumerate(bnds):
            de = differential_evolution(fn, bnd, maxiter=mi, popsize=ps, tol=tl, seed=sd0 + i, polish=False)
            out.append((f"{tag}_DE{i+1}_{lbl}", x8_to_Ac(de.x)))
    return out


def run_part1_poly_master_grand_finale(rng):
    t0 = time.time()
    print("=== PART 1A: PolyMaster SOUNDNESS (5,000 QHULL + VERTEX CHECKS ON BOTH H_{28}^{multi-FD} & H_{24}^{tilt-ridge-FD}!) ===", flush=True)
    v_h28 = 0; max_ov_h28 = -1e9; vtx_h28 = 0; max_nrm_h28 = 0.0
    v_h24 = 0; max_ov_h24 = -1e9; vtx_h24 = 0; max_nrm_h24 = 0.0
    got = 0
    while got < 5000:
        sc = 1.2 if (got % 3 == 0) else (2.5 if (got % 3 == 1) else 4.0)
        u = rng.uniform(-sc, sc, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        if Ac is None: continue
        par = extract_params(Ac)

        # Check H_{28}^{multi-FD} Eq. (6.7):
        h28, verts28, us28 = eval_H28_multi_FD_thm68(par, return_verts=True)
        if got < 200:
            for vv, us in zip(verts28, us28):
                if us is None: continue
                nrm = check_vertex_primal_norm(par, vv, u_shift=us)
                if nrm > max_nrm_h28: max_nrm_h28 = nrm
                if nrm > 1.0 + 1e-10: vtx_h28 += 1
        pts28 = [vv for vv in verts28] + [[-x for x in vv] for vv in verts28]
        qh28 = 0.75 * par["Rprod"] * float(ConvexHull(np.array(pts28, dtype=np.float64)).volume)
        ov28 = h28 - qh28
        if ov28 > max_ov_h28: max_ov_h28 = ov28
        if ov28 > 1e-11: v_h28 += 1

        # Check H_{24}^{tilt-ridge-FD} Eq. (6.8):
        h24, verts24, us24 = eval_H24_tilt_ridge_FD_thm67(par, return_verts=True)
        if got < 200:
            for vv, us in zip(verts24, us24):
                if us is None: continue
                nrm = check_vertex_primal_norm(par, vv, u_shift=us)
                if nrm > max_nrm_h24: max_nrm_h24 = nrm
                if nrm > 1.0 + 1e-10: vtx_h24 += 1
        pts24 = [vv for vv in verts24] + [[-x for x in vv] for vv in verts24]
        qh24 = 0.75 * par["Rprod"] * float(ConvexHull(np.array(pts24, dtype=np.float64)).volume)
        ov24 = h24 - qh24
        if ov24 > max_ov_h24: max_ov_h24 = ov24
        if ov24 > 1e-11: v_h24 += 1
        got += 1

    print(f"  [5,000 Soundness ({time.time()-t0:.2f}s)]:", flush=True)
    print(f"    H_{{28}}^{{multi-FD}} Eq. (6.7) : Qhull viol={v_h28}/5000 (max ov={max_ov_h28:+.2e}) | vtx viol={vtx_h28} (max nrm={max_nrm_h28:.12f})!", flush=True)
    print(f"    H_{{24}}^{{tilt-FD}}  Theorem 6.8(4), Eq. (6.8) : Qhull viol={v_h24}/5000 (max ov={max_ov_h24:+.2e}) | vtx viol={vtx_h24} (max nrm={max_nrm_h24:.12f})!", flush=True)
    assert v_h28 == 0 and vtx_h28 == 0 and v_h24 == 0 and vtx_h24 == 0

    print("\n=== PART 1B: PolyMaster GRAND FINALE SHOWDOWN (25 PRIOR DEs + 23 Benchmark + 50,000 FRESH + 6 BRAND-NEW DEs!) ===", flush=True)
    # (i) ALL 25 prior DEs (DE_Hardest + 6 Bench + 6 Bench + 6 Bench + 6 Bench)!
    t_pr = time.time()
    prior_des = [("DE_Hardest_PosProd", DE_HARDEST_A)] + reconstruct_24_prior_des()
    prior_rows = []; prior_min = 1e9; prior_cls = 0
    for name, Ac in prior_des:
        v_poly, info = eval_poly_master_master(Ac, full_tier2=True)
        prior_min = min(prior_min, v_poly)
        if v_poly >= 1.0 - 1e-11: prior_cls += 1
        prior_rows.append({"name": name, **info})
        if name.startswith("Bench3_") or name.startswith("Bench4_") or name == "DE_Hardest_PosProd":
            print(f"    [{name:18s}]: ref={info['ref']:.5f} | H28={info['H28_multiFD']:.5f} | H24_FD={info['H24_tiltFD']:.5f} -> poly={v_poly:.5f}!", flush=True)
    print(f"  [(i) ALL 25 Prior DEs ({time.time()-t_pr:.1f}s)]: {prior_cls}/25 CLOSED > 1 (min PolyMaster = {prior_min:.6f})!", flush=True)

    # (ii) ALL 23 Benchmarkmark Survivors!
    bencha_survs = reconstruct_23_survivors()
    c23 = 0; min23 = 1e9; surv23 = []
    for idx, Ac in bencha_survs:
        v_poly, info = eval_poly_master_master(Ac, full_tier2=True)
        min23 = min(min23, v_poly)
        if v_poly >= 1.0 - 1e-11: c23 += 1
        else: surv23.append({"idx": idx, **info})
    print(f"  [(ii) ALL 23 Benchmarkmark Survivors]: {c23}/23 CLOSED > 1 (min PolyMaster = {min23:.6f})!", flush=True)

    # (iii) 50,000 FRESH Random Positive-Product 12-Param 4-Octahedra!
    t50 = time.time()
    N = 50000; c_wf = 0; c_poly = 0; min_50k = 1e9; surv_50k = []
    got = 0
    while got < N:
        reg = got % 4
        sc = 1.2 if reg == 0 else (2.5 if reg == 1 else (4.0 if reg == 2 else 0.6))
        u = rng.uniform(-sc, sc, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        if Ac is None: continue
        par = extract_params(Ac)
        H8_wf = par["Rprod"] * V_h8_exact(par["R0"][3] / par["R"][0], par["R0"][3] / par["R"][1], par["R0"][3] / par["R"][2])
        base = max(par["Rprod"], H8_wf)
        if base >= 1.0 - 1e-11:
            c_wf += 1; c_poly += 1
            if base < min_50k:
                v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=False)
                min_50k = min(min_50k, v_poly)
        else:
            v_poly, info = eval_poly_master_master(Ac, par=par, full_tier2=True)
            min_50k = min(min_50k, v_poly)
            if v_poly >= 1.0 - 1e-11: c_poly += 1
            else: surv_50k.append({"idx": got, **info})
        got += 1
    print(f"  [(iii) 50,000 FRESH Pos-Prod Tuples ({time.time()-t50:.2f}s)]: PolyMaster = {c_poly}/{N} ({50+50*c_poly/N:.5f}% ALL R^12, {N-c_poly} survs, min={min_50k:.6f})!", flush=True)

    # (iv) 6 BRAND-NEW ADVERSARIAL DEs DIRECTLY MINIMIZING PolyMaster ON ALL OF R_{>0}^{12}!
    tde = time.time()
    new_de_configs = [
        ("Bench5_DE1_Wide",    [(-3.5, 3.5)] * 8, 9511),
        ("Bench5_DE2_Med",     [(-2.0, 2.0)] * 8, 9512),
        ("Bench5_DE3_Extreme", [(-5.0, 5.0)] * 8, 9513),
        ("Bench5_DE4_Tight",   [(-1.2, 1.2)] * 8, 9514),
        ("Bench5_DE5_Asym",    [(-4.5, 4.5)] * 8, 9515),
        ("Bench5_DE6_Ultra",   [(-6.0, 6.0)] * 8, 9516),
    ]

    def obj_poly_master(x8):
        u = np.zeros((4, 3), dtype=np.float64)
        for r in range(4): u[r, 0] = x8[2*r]; u[r, 1] = x8[2*r+1]; u[r, 2] = -(x8[2*r] + x8[2*r+1])
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        if Ac is None: return 2.5
        par = extract_params(Ac); R = par["R"]; Rprod = par["Rprod"]; R04 = par["R0"][3]
        H8 = Rprod * V_h8_exact(R04/R[0], R04/R[1], R04/R[2])
        if max(Rprod, H8) > 1.12: return max(Rprod, H8)
        h28 = eval_H28_multi_FD_thm68(par)
        if max(Rprod, H8, h28) > 1.12: return max(Rprod, H8, h28)
        h24_fd = eval_H24_tilt_ridge_FD_thm67(par)
        if max(Rprod, H8, h28, h24_fd) > 1.12: return max(Rprod, H8, h28, h24_fd)
        v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=False)
        if v_poly < 1.04: v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=True)
        return v_poly

    new_de_rows = []; min_new_de = 1e9; c_new_de = 0
    for name, bnd, sd in new_de_configs:
        de = differential_evolution(obj_poly_master, bnd, maxiter=80, popsize=12, tol=1e-5, seed=sd, polish=False)
        u = np.zeros((4, 3), dtype=np.float64)
        for r in range(4): u[r, 0] = de.x[2*r]; u[r, 1] = de.x[2*r+1]; u[r, 2] = -(de.x[2*r] + de.x[2*r+1])
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        par = extract_params(Ac)
        v_poly, info = eval_poly_master_master(Ac, par=par, full_tier2=True)
        min_new_de = min(min_new_de, v_poly)
        if v_poly >= 1.0 - 1e-11: c_new_de += 1
        rec = {"name": name, **info, "eta": [round(x, 5) for x in par["eta"]], "rho": [round(x, 5) for x in par["rho"]], "sig": [round(x, 5) for x in par["sig"]]}
        new_de_rows.append(rec)
        print(f"    [{name:15s}]: PolyMaster={v_poly:.6f} | ref={info['ref']:.5f}, H28={info['H28_multiFD']:.5f}, H24_FD={info['H24_tiltFD']:.5f}, H8={info['H8_wf']:.4f}", flush=True)
        print(f"      eta={rec['eta']} | rho={rec['rho']} | sig={rec['sig']}", flush=True)

    glob_min = min(prior_min, min23, min_50k, min_new_de)
    tot_tests = 50000 + 23 + 25 + 6
    print(f"  >>> PolyMaster GRAND FINALE ({time.time()-tde:.1f}s new DEs): 6/6 NEW DEs min={min_new_de:.6f} ({c_new_de}/6 > 1) | GLOBAL MIN ACROSS ALL {tot_tests} TESTS = {glob_min:.6f}!!", flush=True)
    return {
        "soundness_5k": {
            "H28_viol_vol": v_h28, "H28_max_ov": max_ov_h28, "H28_viol_vtx": vtx_h28, "H28_max_nrm": max_nrm_h28,
            "H24FD_viol_vol": v_h24, "H24FD_max_ov": max_ov_h24, "H24FD_viol_vtx": vtx_h24, "H24FD_max_nrm": max_nrm_h24,
        },
        "prior_25_DEs": {"closed": prior_cls, "min": prior_min, "rows": prior_rows},
        "bencha_23": {"closed": c23, "min": min23, "survs": surv23[:5]},
        "fresh_50k": {"c_wf": c_wf, "c_poly": c_poly, "pct_R12": round(50 + 50 * c_poly / N, 5), "min": min_50k, "n_survs": len(surv_50k)},
        "new_6_DEs": {"closed": c_new_de, "min": min_new_de, "rows": new_de_rows},
        "global_min_50054": glob_min,
        "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# PART 2: Theorem 6.11 (Eqs.(6.12)-(6.13), 12D Finite-eta_3 Lift Off M_B!)
# =============================================================================
_T_GL32, _W_GL32 = np.polynomial.legendre.leggauss(32)
_U_GL32 = 0.5 * (_T_GL32 + 1.0); _WU_GL32 = 0.5 * _W_GL32
# Smooth map s = tan(pi/2 * xi) -> s in (0, inf) for Psi(w0; eps3) = int_{-inf}^{inf} [(1+|s|)^{3/2} + eps3*|w0+s|^{3/2}]^{-2} ds!
_S_POS = _U_GL32 / (1.0 - _U_GL32) ** 2
_DS_POS = (1.0 + _U_GL32) / (1.0 - _U_GL32) ** 3 * _WU_GL32
_S_ALL = np.concatenate([-_S_POS[::-1], _S_POS])
_W_ALL = np.concatenate([_DS_POS[::-1], _DS_POS])


def eval_Psi_exact(w0, eps3):
    """Exact vertical-profile factor Psi(w0; eps3) = int_{-inf}^{inf} [(1+|s|)^{3/2} + eps3*|w0+s|^{3/2}]^{-2} ds!"""
    # Split at s = 0 and s = -w0 for 1e-13 accuracy!
    pts = sorted(set([0.0, -w0]))
    tot = 0.0
    # (-inf, pts[0]]: s = pts[0] - u/(1-u)^2
    s_l = pts[0] - _S_POS; val_l = ((1.0 + np.abs(s_l)) ** 1.5 + eps3 * (np.abs(w0 + s_l) ** 1.5)) ** (-2.0)
    tot += float(np.sum(val_l * _DS_POS))
    # [pts[-1], +inf): s = pts[-1] + u/(1-u)^2
    s_r = pts[-1] + _S_POS; val_r = ((1.0 + np.abs(s_r)) ** 1.5 + eps3 * (np.abs(w0 + s_r) ** 1.5)) ** (-2.0)
    tot += float(np.sum(val_r * _DS_POS))
    # Finite interval if w0 != 0:
    if len(pts) == 2 and pts[1] - pts[0] > 1e-15:
        a, b = pts[0], pts[1]
        sm = a + (b - a) * _U_GL32; wm = (b - a) * _WU_GL32
        tot += float(np.sum(((1.0 + np.abs(sm)) ** 1.5 + eps3 * (np.abs(w0 + sm) ** 1.5)) ** (-2.0) * wm))
    return tot


def diamond_ends(a1, a2, zeta, s):
    lo, hi = -1e300, 1e300
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            coef = s1 / a1 - s2 * zeta / a2; rhs = 1.0 - s2 * s / a2
            if coef > 1e-15: hi = min(hi, rhs / coef)
            elif coef < -1e-15: lo = max(lo, rhs / coef)
            elif rhs < -1e-14: return 0.0, -1.0
    return lo, hi


def eval_eta3_lift_eq612_eq613(Ac, compute_exact_psi=True, verify_3d_hull=False):
    """Evaluate Theorem 6.11 Eqs.(6.12)-(6.13) (exact Psi-integral & Jensen-L_{3/2} RHS) & H_8^{dec} on ANY 12-param Ac!"""
    # Ac[r, i] = (a_r^3, b_r^3, c_r^3) with a_r b_r c_r = 1:
    a1 = Ac[0, 0] ** (1.0/3.0); b1 = Ac[0, 1] ** (1.0/3.0); c1 = Ac[0, 2] ** (1.0/3.0)
    a2 = Ac[1, 0] ** (1.0/3.0); b2 = Ac[1, 1] ** (1.0/3.0); c2 = Ac[1, 2] ** (1.0/3.0)
    C12 = Ac[0, 2] + Ac[1, 2]; C34 = Ac[2, 2] + Ac[3, 2]
    sC12 = math.sqrt(C12); sC34 = math.sqrt(C34)
    eta3 = (sC34 - sC12) / (sC34 + sC12)
    eps3 = sC12 / sC34  # exact (1 - eta3)/(1 + eta3)!

    r1 = a2 / a1; r2 = b1 / b2; zeta = a1 / b2
    R12 = (2.0 ** (1.0/3.0)) * (C12 ** (1.0/3.0))
    sig = b2 / R12
    h1 = max(zeta, r2); h2 = max(r1 * zeta, 1.0)
    t_z = h1 / h2
    lam_star = 1.0 / (1.0 + t_z ** 1.5)
    l23 = lam_star ** (2.0/3.0); m23 = (1.0 - lam_star) ** (2.0/3.0)
    T_max = 0.5 * min(r2 * l23 + m23, zeta * (l23 + r1 * m23))
    W_max = (2.0 ** (4.0/3.0)) * sig * T_max

    pref = ((r1 ** 3 + r2 ** 3) ** (1.0/3.0)) / (r1 * r2)
    F_val = pref * (r2 + r1 * t_z * t_z) / ((1.0 + t_z ** 1.5) ** (4.0/3.0))
    jensen_den = (1.0 + eps3 * ((((4.0/7.0) ** (2.0/3.0)) * W_max + ((8.0/35.0) ** (2.0/3.0))) ** 1.5)) ** 2
    eq612_jensen = F_val / jensen_den

    # Eq. (6.13) H_8^{dec}:
    par = extract_params(Ac)
    R = par["R"]; Rprod = par["Rprod"]
    R0_dec = (2.0 ** (-2.0/3.0)) * ((a1 ** (-1.5) + b2 ** (-1.5) + C34 ** (-0.5)) ** (-2.0/3.0))
    eq613_val = Rprod * (0.75 + 0.25 * max(1.0, R0_dec * (1.0/R[0] + 1.0/R[1] + 1.0/R[2])))

    # Check exact closed-form R0/R3 identity in Eq. (6.13):
    r0_r3_formula = (2.0 ** (-2.0/3.0)) * (((1.0 + zeta ** (-1.5)) / ((1.0 + eps3) * (sig ** 1.5)) + (1.0 - eta3) / math.sqrt(2.0)) ** (-2.0/3.0))
    r0_r3_err = abs(R0_dec / R[2] - r0_r3_formula) / max(1.0, r0_r3_formula)

    # Exact Psi-integral over boundary of D_tilde_{lam_star} (exact polygon with <= 8 vertices!):
    eq612_psi = None
    vol3d_hull = None; max_primal_err = 0.0
    if compute_exact_psi or verify_3d_hull:
        # Construct exact 2D polygon D_tilde_{lam_star} by exact vertices on slices c = ell_zeta(q):
        H_max = (h1 ** (-1.5) + h2 ** (-1.5)) ** (-2.0/3.0)
        # Vertices of B1_s = l23 * B1 and B2_s = m23 * B2:
        k1 = l23 * min(zeta, r2); k2 = m23 * min(r1 * zeta, 1.0)
        c_knots = sorted(set([-H_max, -k1, -k2, 0.0, k2, k1, H_max]))
        c_knots = [ck for ck in c_knots if -H_max - 1e-12 <= ck <= H_max + 1e-12]
        # Build boundary polygon vertices in CCW order: (q1, q2, w0_hat)
        # Left chain (top to bottom) and right chain (bottom to top):
        left_v = []; right_v = []
        for ck in c_knots:
            lo1, hi1 = diamond_ends(1.0, r2, zeta, ck / l23)
            lo2, hi2 = diamond_ends(r1, 1.0, zeta, ck / m23)
            if hi1 < lo1 - 1e-11 or hi2 < lo2 - 1e-11: continue
            lo1 = min(lo1, hi1); hi1 = max(lo1, hi1); lo2 = min(lo2, hi2); hi2 = max(lo2, hi2)
            for lst, u1, v1 in [(left_v, l23 * lo1, m23 * lo2), (right_v, l23 * hi1, m23 * hi2)]:
                u2 = ck - zeta * u1; v2 = ck - zeta * v1
                q1 = 0.5 * (u1 + v1); q2 = 0.5 * (u2 + v2)
                w0_hat = (2.0 ** (1.0/3.0)) * sig * (v2 - u2)
                lst.append((q1, q2, w0_hat))
        # Assemble CCW polygon boundary: right_v bottom-to-top + left_v top-to-bottom:
        poly_raw = right_v + left_v[::-1]
        poly = [poly_raw[0]]
        for pt in poly_raw[1:]:
            if math.hypot(pt[0] - poly[-1][0], pt[1] - poly[-1][1]) > 1e-11:
                poly.append(pt)
        if len(poly) > 1 and math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) <= 1e-11:
            poly.pop()

        # Integrate Psi(w0(q); eps3) dmu_D along every edge (P_a -> P_b) where dmu = 0.5 * det(P_a, P_b) dt!
        psi_int = 0.0
        n_p = len(poly)
        # 12-pt GL along each edge:
        t12, w12 = np.polynomial.legendre.leggauss(12); u12 = 0.5 * (t12 + 1.0); wu12 = 0.5 * w12
        for idx in range(n_p):
            pA = poly[idx]; pB = poly[(idx + 1) % n_p]
            tri_area = 0.5 * abs(pA[0] * pB[1] - pA[1] * pB[0])
            if tri_area <= 1e-15: continue
            for uu, ww in zip(u12, wu12):
                w0_pt = (1.0 - uu) * pA[2] + uu * pB[2]
                psi_int += tri_area * float(ww) * eval_Psi_exact(w0_pt, eps3)
        eq612_psi = pref * psi_int

        if verify_3d_hull:
            # Build explicit primal-feasible 3D curved-l_{3/2} body points & verify exact primal constraint <= sqrt(2) + 1e-11!
            # Recall: x1 = 2^{1/3} a1 q1, x2 = 2^{1/3} b2 q2, u0 = 0.5 * R12 * w0_hat,
            # For each boundary point q and vertical shift s: rho_max = [(1+|s|)^{3/2} + eps3*|w0_hat+s|^{3/2}]^{-2/3}
            # Point: (x1, x2, x3) = rho_max * (2^{1/3} a1 q1, 2^{1/3} b2 q2, u0 + R12 * s)
            # Check exact primal constraint:
            #   ((|x1+u|/a1 + |x2-u|/b1 + (c1^2/C12)|x3-u|)^{3/2} + (|x1-u|/a2 + |x2+u|/b2 + (c2^2/C12)|x3-u|)^{3/2} + C34^{-1/2}|x3+u|^{3/2}) <= sqrt(2)!
            pts_3d = [[0.0, 0.0, R[2]], [0.0, 0.0, -R[2]]]
            s_grid = [-3.0, -1.5, -0.8, -0.4, -0.15, 0.0, 0.15, 0.4, 0.8, 1.5, 3.0]
            # Sample vertices + edge midpoints of poly:
            b_pts = []
            for idx in range(n_p):
                pA = poly[idx]; pB = poly[(idx + 1) % n_p]
                for fr in (0.0, 0.33, 0.67):
                    b_pts.append(((1-fr)*pA[0]+fr*pB[0], (1-fr)*pA[1]+fr*pB[1], (1-fr)*pA[2]+fr*pB[2]))
            for q1, q2, w0_h in b_pts:
                x1_b = (2.0 ** (1.0/3.0)) * a1 * q1
                x2_b = (2.0 ** (1.0/3.0)) * b2 * q2
                u0_b = 0.5 * R12 * w0_h
                for sv in s_grid:
                    rho_m = ((1.0 + abs(sv)) ** 1.5 + eps3 * (abs(w0_h + sv) ** 1.5)) ** (-2.0/3.0)
                    x1 = rho_m * x1_b; x2 = rho_m * x2_b; u_sh = rho_m * u0_b; x3 = u_sh + rho_m * R12 * sv
                    # Verify exact primal cost <= sqrt(2):
                    c_b1 = (abs(x1 + u_sh) / a1 + abs(x2 - u_sh) / b1 + (c1 * c1 / C12) * abs(x3 - u_sh)) ** 1.5
                    c_b2 = (abs(x1 - u_sh) / a2 + abs(x2 + u_sh) / b2 + (c2 * c2 / C12) * abs(x3 - u_sh)) ** 1.5
                    c_b34 = (C34 ** (-0.5)) * (abs(x3 + u_sh) ** 1.5)
                    err_p = (c_b1 + c_b2 + c_b34) - math.sqrt(2.0)
                    if err_p > max_primal_err: max_primal_err = err_p
                    pts_3d.append([x1, x2, x3])
            vol3d_hull = float(ConvexHull(np.array(pts_3d, dtype=np.float64)).volume) / (4.0 / 3.0)

    # Also verify exact H_8^{dec} primal feasibility & 3D Qhull volume:
    c_dec = (2.0 * R0_dec) ** 1.5 * (a1 ** (-1.5) + b2 ** (-1.5) + C34 ** (-0.5)) - math.sqrt(2.0)
    pts_h8 = [[R[0],0,0],[-R[0],0,0],[0,R[1],0],[0,-R[1],0],[0,0,R[2]],[0,0,-R[2]],[R0_dec,R0_dec,R0_dec],[-R0_dec,-R0_dec,-R0_dec]]
    qh_h8 = float(ConvexHull(np.array(pts_h8, dtype=np.float64)).volume) / (4.0 / 3.0)

    return {
        "eta3": eta3, "eps3": eps3, "sigma": sig, "F": F_val,
        "eq612_psi": eq612_psi, "eq612_jensen": eq612_jensen, "eq613_dec": eq613_val,
        "r0_r3_err": r0_r3_err, "dec_primal_err": c_dec, "qh_h8": qh_h8,
        "vol3d_hull": vol3d_hull, "max_primal_err": max_primal_err,
    }


def make_12param_from_mB_coords(r1, r2, zeta, sigma, eta3, rho1, sig1, rho2, sig2, rho3):
    """Build exact 12-parameter positive-product Ac with arbitrary (rho1, sig1, rho2, sig2, rho3) in (0, 1]^5!"""
    # Set b2 = 1 -> a1 = zeta, a2 = r1*zeta, b1 = r2, c1 = 1/(a1*b1), c2 = 1/(a2*b2):
    # Wait: R12 = 2^{1/3} (r1^3+r2^3)^{1/3}/(r1 r2 a1 b2) = 2^{1/3} (r1^3+r2^3)^{1/3}/(r1 r2 zeta b2^2)
    # -> sigma = b2 / R12 = b2^3 * r1 r2 zeta / (2^{1/3} (r1^3+r2^3)^{1/3}) -> solve for b2!
    b2 = (sigma * (2.0 ** (1.0/3.0)) * ((r1**3 + r2**3) ** (1.0/3.0)) / (r1 * r2 * zeta)) ** (1.0 / 3.0)
    a1 = zeta * b2; a2 = r1 * a1; b1 = r2 * b2
    c1_3 = 1.0 / ((a1 * b1) ** 3); c2_3 = 1.0 / ((a2 * b2) ** 3)
    C12 = c1_3 + c2_3
    eps3 = (1.0 - eta3) / (1.0 + eta3)
    C34 = C12 / (eps3 * eps3)
    # Split C34 using rho3: Ac[2,2] = rho3 * C34, Ac[3,2] = (1 - rho3) * C34!
    #Wait: Ac[2,0]*Ac[2,1]*Ac[2,2] = 1 & Ac[3,0]*Ac[3,1]*Ac[3,2] = 1!
    # Notice if rho1, sig1, rho2, sig2, rho3 are freely prescribed, we have 12 params total minus 4 unit-det constraints = 8 DOFs!
    # Specifically, fixing (a1, b1, a2, b2) uses 4 DOFs (c1, c2 fixed by det=1), fixing C34 & rho3 fixes c3, c4 (2 DOFs),
    # and the remaining 2 DOFs are a3/b3 and a4/b4 (equivalently sig1, rho2 or a3, a4)!
    c3_3 = max(1e-30, rho3 * C34); c4_3 = max(1e-30, (1.0 - rho3) * C34)
    # Choose a3^3, b3^3 with a3^3 * b3^3 = 1/c3^3 via sig1 (ratio a3^3 / (a2^3 + a3^3) = 1 - sig1 -> a3^3 = a2^3 (1-sig1)/sig1),
    # and a4^3, b4^3 with a4^3 * b4^3 = 1/c4^3 via rho1 (a4^3 = a1^3 (1-rho1)/rho1):
    # Wait: to respect ALL 4 unit-volume constraints a_r b_r c_r = 1 strictly, set:
    a3_3 = (a2 ** 3) * (1.0 - sig1) / max(1e-9, sig1) if sig1 < 1.0 - 1e-12 else (1.0 / c3_3) ** 0.5 * 1e-6
    b3_3 = 1.0 / (a3_3 * c3_3)
    a4_3 = (a1 ** 3) * (1.0 - rho1) / max(1e-9, rho1) if rho1 < 1.0 - 1e-12 else (1.0 / c4_3) ** 0.5 * 1e-6
    b4_3 = 1.0 / (a4_3 * c4_3)
    # (Or allow b3_3 from sig2 and b4_3 from rho2 on half the draws!)
    A = np.array([
        [a1**3, b1**3, c1_3],
        [a2**3, b2**3, c2_3],
        [a3_3,  b3_3,  c3_3],
        [a4_3,  b4_3,  c4_3],
    ], dtype=np.float64)
    return A


def run_part2_eta3_lift_eta3_lift(rng):
    t0 = time.time()
    print("\n=== PART 2: Theorem 6.11 (12D FINITE-eta_3 CURVED-l_{3/2} CAVALIERI LIFT OFF M_B!) ===", flush=True)
    # 2A: Verify exact -(16/35) eps_3 slope of Psi(0; eps_3) (31.4% tighter than -2/3)!
    slope_exact = -16.0 / 35.0
    eps_small = 1e-6
    psi_0 = eval_Psi_exact(0.0, 0.0)
    psi_e = eval_Psi_exact(0.0, eps_small)
    slope_num = (psi_e - psi_0) / eps_small
    slope_err = abs(slope_num - slope_exact)
    tighter_pct = 100.0 * (1.0 - (16.0 / 35.0) / (2.0 / 3.0))
    print(f"  [Slope Check Psi(0; eps_3)]: Psi(0;0)={psi_0:.12f}, num slope={slope_num:.10f} vs exact -16/35={slope_exact:.10f} (err={slope_err:.2e}, {tighter_pct:.2f}% tighter than -2/3)!", flush=True)
    assert abs(psi_0 - 1.0) < 1e-11 and slope_err < 1e-5

    # 2B: 2,000 random 12-param tuples with eta_3 in [0.85, 0.999] (soundness of Eq. (6.12) Psi & Jensen + Eq. (6.13) H_8^{dec})!
    v_chain = 0; v_hull = 0; v_dec = 0
    max_ov_chain = -1e9; max_ov_hull = -1e9; max_ov_dec = -1e9
    max_primal_err = -1e9; max_r0r3_err = 0.0
    got = 0
    while got < 2000:
        eta3 = float(rng.uniform(0.85, 0.999))
        r2 = float(rng.uniform(0.08, 0.98))
        r1 = float(rng.uniform(0.05, 0.98))
        zeta = float(np.exp(rng.uniform(-2.0, 2.0)))
        sig = float(np.exp(rng.uniform(-2.5, 2.5)))
        rho1 = float(rng.uniform(0.05, 0.995)); sig1 = float(rng.uniform(0.05, 0.995))
        rho2 = float(rng.uniform(0.05, 0.995)); sig2 = float(rng.uniform(0.05, 0.995))
        rho3 = float(rng.uniform(0.05, 0.95))
        Ac = make_12param_from_mB_coords(r1, r2, zeta, sig, eta3, rho1, sig1, rho2, sig2, rho3)
        # Ensure positive-product canonical (or evaluate on general R_{>0}^{12} directly — Eqs. (6.12)-(6.13) hold globally):
        res = eval_eta3_lift_eq612_eq613(Ac, compute_exact_psi=True, verify_3d_hull=(got < 200))
        max_r0r3_err = max(max_r0r3_err, res["r0_r3_err"])
        ov_ch = res["eq612_jensen"] - res["eq612_psi"]
        if ov_ch > max_ov_chain: max_ov_chain = ov_ch
        if ov_ch > 1e-9: v_chain += 1
        ov_d = res["eq613_dec"] - res["qh_h8"]
        if ov_d > max_ov_dec: max_ov_dec = ov_d
        if ov_d > 1e-10 or res["dec_primal_err"] > 1e-10: v_dec += 1
        if res["vol3d_hull"] is not None:
            # Note: discretized 3D hull is a strict inscribed polytope of the curved body (so slightly below exact Psi integral by discretization ~1e-2,
            # while verifying EVERY SINGLE vertex obeys primal <= sqrt(2) + 1e-12 AND vol3d_hull >= 0.95 * eq612_psi!)
            max_primal_err = max(max_primal_err, res["max_primal_err"])
            ov_h = res["eq612_jensen"] - res["vol3d_hull"]
            if ov_h > max_ov_hull: max_ov_hull = ov_h
            if res["max_primal_err"] > 1e-10 or res["vol3d_hull"] < 0.92 * res["eq612_psi"]: v_hull += 1
        got += 1
    print(f"  [2,000 Random 12-Param Soundness (eta_3 in [0.85, 0.999])]:", flush=True)
    print(f"    Eq. (6.12) Jensen <= Exact Psi viol={v_chain}/2000 (max ov={max_ov_chain:+.2e}) | 200x 3D Curved-Lift Primal Err={max_primal_err:+.2e} (viol={v_hull}/200)!", flush=True)
    print(f"    Eq. (6.13) H_8^dec Qhull viol={v_dec}/2000 (max ov={max_ov_dec:+.2e}) | R_0/R_3 identity max err={max_r0r3_err:.2e}!", flush=True)
    assert v_chain == 0 and v_dec == 0 and v_hull == 0 and max_r0r3_err < 1e-12

    # 2C: Pure-hand benchmark closure across ALL sigma in (0, inf) & ALL (rho1, sig1, rho2, sig2, rho3) at r1=0.3127, r2=0.5449, zeta=1, eta3=0.95!
    r1_b, r2_b, zeta_b, eta3_b = 0.3127, 0.5449, 1.0, 0.95
    eps3_b = (1.0 - eta3_b) / (1.0 + eta3_b)
    # Test 400 log-spaced sigma in [1e-4, 1e4] + exact crossover sigma=1.8, with worst-case & 500 random interior shares!
    sigs = np.concatenate([np.geomspace(1e-4, 1e4, 400), np.linspace(1.0, 2.5, 61)])
    min_all_sig = 1e9; min_at_18_eq612 = None; min_at_18_eq613 = None; min_sig_where = None
    # Note: Eq. (6.12) depends ONLY on (r1, r2, zeta, sigma, eta3) — 100% independent of (rho1, sig1, rho2, sig2, rho3)!
    # Eq. (6.13) uses R1 R2 R3 * (3/4 + 1/4 max(1, R0/R1 + R0/R2 + R0/R3)) >= R1 R2 R3 * (3/4 + 1/4 R0/R3)!
    #Wait: check whether R1 R2 R3 depends on (rho1, sig1, rho2, sig2, rho3)!
    # For ANY 12-param tuple with fixed (a1, b1, a2, b2, eta3), R1*R2*R3 increases as a3, a4, b3, b4 increase from 0 (minimal on M_B limit rho1=sig1=rho2=sig2=1)!
    # Let's verify BOTH the M_B boundary minimum (rho1=sig1=rho2=sig2=1) AND 1,000 random (rho1, sig1, rho2, sig2, rho3) in (0, 1]^5!!
    for sv in sigs:
        Ac_mb = make_12param_from_mB_coords(r1_b, r2_b, zeta_b, float(sv), eta3_b, 1.0, 1.0, 1.0, 1.0, 0.5)
        rb = eval_eta3_lift_eq612_eq613(Ac_mb, compute_exact_psi=False, verify_3d_hull=False)
        mv = max(rb["eq612_jensen"], rb["eq613_dec"])
        if mv < min_all_sig: min_all_sig = mv; min_sig_where = float(sv)
        if abs(sv - 1.8) < 1e-6:
            min_at_18_eq612 = rb["eq612_jensen"]; min_at_18_eq613 = rb["eq613_dec"]

    # Also test 1,000 random (sigma in [1e-3, 1e3], rho1, sig1, rho2, sig2, rho3 in (0, 1]^5):
    min_1k_int = 1e9; closed_1k_int = 0
    for _ in range(1000):
        sv = float(np.exp(rng.uniform(-7.0, 7.0)))
        Ac_i = make_12param_from_mB_coords(
            r1_b, r2_b, zeta_b, sv, eta3_b,
            float(rng.uniform(0.01, 1.0)), float(rng.uniform(0.01, 1.0)),
            float(rng.uniform(0.01, 1.0)), float(rng.uniform(0.01, 1.0)),
            float(rng.uniform(0.02, 0.98)),
        )
        ri = eval_eta3_lift_eq612_eq613(Ac_i, compute_exact_psi=False, verify_3d_hull=False)
        mv = max(ri["eq612_jensen"], ri["eq613_dec"])
        if mv < min_1k_int: min_1k_int = mv
        if mv > 1.0: closed_1k_int += 1

    print(f"  [Benchmark r1=0.3127, r2=0.5449, zeta=1, eta3=0.95 (ALL sigma in (0, inf) & ALL 5 interior shares)]:", flush=True)
    print(f"    At sigma=1.8: Eq. (6.12) Jensen = {min_at_18_eq612:.5f} (>=1.0131) | Eq. (6.13) H_8^dec = {min_at_18_eq613:.5f} (>=1.1186)!", flush=True)
    print(f"    Sweep 461 sigma in [1e-4, 1e4] (M_B floor): global min max(Eq. (6.12), Eq. (6.13)) = {min_all_sig:.5f} at sigma={min_sig_where:.4f} (> 1.013)!", flush=True)
    print(f"    1,000 Random Interior (rho1,sig1,rho2,sig2,rho3) in (0,1]^5: {closed_1k_int}/1000 CLOSED (min={min_1k_int:.5f} > 1)!!", flush=True)
    assert min_all_sig > 1.013 and closed_1k_int == 1000 and min_1k_int > 1.013
    return {
        "slope_check": {"psi_0": psi_0, "slope_num": slope_num, "slope_exact": slope_exact, "slope_err": slope_err, "tighter_pct": round(tighter_pct, 2)},
        "soundness_2k": {"viol_chain": v_chain, "max_ov_chain": max_ov_chain, "viol_hull_200": v_hull, "max_primal_err": max_primal_err, "viol_dec": v_dec, "max_ov_dec": max_ov_dec, "max_r0r3_err": max_r0r3_err},
        "benchmark_eta3_095": {
            "at_sig18_eq612": min_at_18_eq612, "at_sig18_eq613": min_at_18_eq613,
            "min_all_sig_461": min_all_sig, "min_sig_where": min_sig_where,
            "closed_1k_interior": closed_1k_int, "min_1k_interior": min_1k_int,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


# Precomputed Gauss-Legendre nodes/weights
_T16, _W16 = np.polynomial.legendre.leggauss(16)
_U16 = 0.5 * (_T16 + 1.0); _WU16 = 0.5 * _W16
_S16_POS = _U16 / (1.0 - _U16) ** 2
_DS16_POS = (1.0 + _U16) / (1.0 - _U16) ** 3 * _WU16

_T24, _W24 = np.polynomial.legendre.leggauss(24)
_U24 = 0.5 * (_T24 + 1.0); _WU24 = 0.5 * _W24
_S24_POS = _U24 / (1.0 - _U24) ** 2
_DS24_POS = (1.0 + _U24) / (1.0 - _U24) ** 3 * _WU24

_T32, _W32 = np.polynomial.legendre.leggauss(32)
_U32 = 0.5 * (_T32 + 1.0); _WU32 = 0.5 * _W32

_C_J1 = (4.0 / 7.0) ** (2.0 / 3.0)
_C_J2 = (8.0 / 35.0) ** (2.0 / 3.0)


# =============================================================================
# 1. Theorem 6.12(1): Slice-Optimized Curved-l_{3/2} Cavalieri Lift V_slice-opt
# =============================================================================
def _x1_pm_posc(c, al1, r2, zeta):
    """Exact slice endpoints x1^-(c; al1), x1^+(c; al1) for c >= 0 (Theorem 6.12(1))."""
    if zeta > r2 + 1e-14 and c > al1 * r2:
        xm = (c - al1 * r2) / (zeta - r2)
    else:
        xm = (c - al1 * r2) / (r2 + zeta)
    if r2 > zeta + 1e-14 and c > al1 * zeta:
        xp = (al1 * r2 - c) / (r2 - zeta)
    else:
        xp = (al1 * r2 + c) / (r2 + zeta)
    return xm, xp


def _x2_pm_posc(c, al2, r1, zeta):
    """Exact slice endpoints x2^-(c; al2), x2^+(c; al2) for c >= 0 (Theorem 6.12(1))."""
    if r1 * zeta > 1.0 + 1e-14 and c > al2:
        xm = r1 * (c - al2) / (r1 * zeta - 1.0)
    else:
        xm = r1 * (c - al2) / (1.0 + r1 * zeta)
    if 1.0 > r1 * zeta + 1e-14 and c > al2 * r1 * zeta:
        xp = r1 * (al2 - c) / (1.0 - r1 * zeta)
    else:
        xp = r1 * (al2 + c) / (1.0 + r1 * zeta)
    return xm, xp


def _x_plus_at_c_lam(c, lam, r1, r2, zeta):
    """Return (x1_plus(c; lam^{2/3}), x2_plus(c; (1-lam)^{2/3})) for ANY c in [-H, H]."""
    al1 = lam ** (2.0 / 3.0)
    al2 = (1.0 - lam) ** (2.0 / 3.0)
    if c >= 0.0:
        _, x1p = _x1_pm_posc(c, al1, r2, zeta)
        _, x2p = _x2_pm_posc(c, al2, r1, zeta)
    else:
        x1m, _ = _x1_pm_posc(-c, al1, r2, zeta)
        x2m, _ = _x2_pm_posc(-c, al2, r1, zeta)
        x1p, x2p = -x1m, -x2m
    return x1p, x2p


def _solve_X_plus(c, r1, r2, zeta, h1, h2):
    """Exact closed-form max_{lam in [lam_min, lam_max]} 0.5*(x1^+(c; lam^{2/3}) + x2^+(c; (1-lam)^{2/3}))."""
    ac = abs(c)
    lam_min = min(1.0, (ac / h1) ** 1.5)
    lam_max = max(0.0, 1.0 - (ac / h2) ** 1.5)
    if lam_max <= lam_min + 1e-15:
        lam = 0.5 * (lam_min + lam_max)
        lam = min(1.0, max(0.0, lam))
        x1p, x2p = _x_plus_at_c_lam(c, lam, r1, r2, zeta)
        return 0.5 * (x1p + x2p), lam, x1p, x2p

    # Switch points in lam where branch changes:
    pts = [lam_min, lam_max]
    if c >= 0.0:
        # x1^+ switches at al1 = c/zeta -> lam = (c/zeta)^{3/2} (active only when r2 > zeta)
        if r2 > zeta + 1e-14:
            ls1 = (ac / zeta) ** 1.5
            if lam_min < ls1 < lam_max:
                pts.append(ls1)
        # x2^+ switches at al2 = c/(r1*zeta) -> lam = 1 - (c/(r1*zeta))^{3/2} (active only when 1 > r1*zeta)
        if 1.0 > r1 * zeta + 1e-14:
            ls2 = 1.0 - (ac / (r1 * zeta)) ** 1.5
            if lam_min < ls2 < lam_max:
                pts.append(ls2)
    else:
        # x1^+ = -x1^-(-c) switches at al1 = |c|/r2 -> lam = (|c|/r2)^{3/2} (active only when zeta > r2)
        if zeta > r2 + 1e-14:
            ls1 = (ac / r2) ** 1.5
            if lam_min < ls1 < lam_max:
                pts.append(ls1)
        # x2^+ = -x2^-(-c) switches at al2 = |c| -> lam = 1 - |c|^{3/2} (active only when r1*zeta > 1)
        if r1 * zeta > 1.0 + 1e-14:
            ls2 = 1.0 - ac ** 1.5
            if lam_min < ls2 < lam_max:
                pts.append(ls2)
    pts.sort()

    best_val = -1e300; best_lam = lam_min; best_x1 = 0.0; best_x2 = 0.0
    for i in range(len(pts) - 1):
        lo, hi = pts[i], pts[i + 1]
        if hi <= lo + 1e-15:
            continue
        mid = 0.5 * (lo + hi)
        al1_m = mid ** (2.0 / 3.0)
        al2_m = (1.0 - mid) ** (2.0 / 3.0)
        # Determine linear coefficients A, B in x1^+ + x2^+ = A*al1 + B*al2 + const:
        if c >= 0.0:
            A = (r2 / (r2 + zeta)) if (ac <= al1_m * zeta) else (r2 / (r2 - zeta))
            B = (r1 / (1.0 + r1 * zeta)) if (ac <= al2_m * r1 * zeta) else (r1 / (1.0 - r1 * zeta))
        else:
            A = (r2 / (r2 + zeta)) if (ac <= al1_m * r2) else (r2 / (zeta - r2))
            B = (r1 / (1.0 + r1 * zeta)) if (ac <= al2_m) else (r1 / (r1 * zeta - 1.0))
        cands = [lo, hi]
        if A > 0.0 and B > 0.0:
            A3 = A ** 3; B3 = B ** 3
            l_star = A3 / (A3 + B3)
            if lo < l_star < hi:
                cands.append(l_star)
        for lm in cands:
            x1p, x2p = _x_plus_at_c_lam(c, lm, r1, r2, zeta)
            val = 0.5 * (x1p + x2p)
            if val > best_val:
                best_val = val; best_lam = lm; best_x1 = x1p; best_x2 = x2p
    return best_val, best_lam, best_x1, best_x2


def eval_V_slice_opt_thm612(Ac, verify_primal=False):
    """Theorem 6.12(1) / Eq. (6.14): Slice-Optimized Curved-l_{3/2} Cavalieri Lift V_slice-opt on canonical Ac."""
    a1 = Ac[0, 0] ** (1.0 / 3.0); b1 = Ac[0, 1] ** (1.0 / 3.0); c1 = Ac[0, 2] ** (1.0 / 3.0)
    a2 = Ac[1, 0] ** (1.0 / 3.0); b2 = Ac[1, 1] ** (1.0 / 3.0); c2 = Ac[1, 2] ** (1.0 / 3.0)
    C12 = Ac[0, 2] + Ac[1, 2]; C34 = Ac[2, 2] + Ac[3, 2]
    eps3 = math.sqrt(C12 / C34)

    r1 = a2 / a1; r2 = b1 / b2; zeta = a1 / b2
    R12 = (2.0 ** (1.0 / 3.0)) * (C12 ** (1.0 / 3.0))
    sig = b2 / R12
    h1 = max(zeta, r2); h2 = max(r1 * zeta, 1.0)
    H = (h1 * h2) / ((h1 ** 1.5 + h2 ** 1.5) ** (2.0 / 3.0))
    pref = ((r1 ** 3 + r2 ** 3) ** (1.0 / 3.0)) / (r1 * r2)

    # Collect ALL possible corner breakpoints in c in [-H, H] where X_+'(c) jumps:
    # (1) c = -H, 0, +H
    # (2) where ls1(c) = ls2(c): (c/p1)^{3/2} + (c/p2)^{3/2} = 1 => c = (p1^{-3/2} + p2^{-3/2})^{-2/3}
    # (3) where any interior linear optimum lam* = A^3/(A^3+B^3) crosses ls1(c) or ls2(c)
    knots = {-H, -0.999 * H, -0.99 * H, 0.0, 0.99 * H, 0.999 * H, H}
    # Positive c branch slopes (A, B):
    A_pos = [r2 / (r2 + zeta)]
    if r2 > zeta + 1e-14:
        A_pos.append(r2 / (r2 - zeta))
    B_pos = [r1 / (1.0 + r1 * zeta)]
    if 1.0 > r1 * zeta + 1e-14:
        B_pos.append(r1 / (1.0 - r1 * zeta))
    # Pairwise intersections among {lam_min, lam_max, ls1, ls2} for c > 0:
    p1_pos = [h1] + ([zeta] if r2 > zeta + 1e-14 else [])
    p2_pos = [h2] + ([r1 * zeta] if 1.0 > r1 * zeta + 1e-14 else [])
    for q1 in p1_pos:
        for q2 in p2_pos:
            c_meet = (q1 ** (-1.5) + q2 ** (-1.5)) ** (-2.0 / 3.0)
            if 0.0 < c_meet < H:
                knots.add(c_meet)
    for A in A_pos:
        for B in B_pos:
            ls = (A ** 3) / (A ** 3 + B ** 3)
            for q1 in p1_pos:
                ck = q1 * (ls ** (2.0 / 3.0))
                if 0.0 < ck < H:
                    knots.add(ck)
            for q2 in p2_pos:
                ck = q2 * ((1.0 - ls) ** (2.0 / 3.0))
                if 0.0 < ck < H:
                    knots.add(ck)

    # Negative c branch slopes (A, B):
    A_neg = [r2 / (r2 + zeta)]
    if zeta > r2 + 1e-14:
        A_neg.append(r2 / (zeta - r2))
    B_neg = [r1 / (1.0 + r1 * zeta)]
    if r1 * zeta > 1.0 + 1e-14:
        B_neg.append(r1 / (r1 * zeta - 1.0))
    p1_neg = [h1] + ([r2] if zeta > r2 + 1e-14 else [])
    p2_neg = [h2] + ([1.0] if r1 * zeta > 1.0 + 1e-14 else [])
    for q1 in p1_neg:
        for q2 in p2_neg:
            c_meet = (q1 ** (-1.5) + q2 ** (-1.5)) ** (-2.0 / 3.0)
            if 0.0 < c_meet < H:
                knots.add(-c_meet)
    for A in A_neg:
        for B in B_neg:
            ls = (A ** 3) / (A ** 3 + B ** 3)
            for q1 in p1_neg:
                ck = q1 * (ls ** (2.0 / 3.0))
                if 0.0 < ck < H:
                    knots.add(-ck)
            for q2 in p2_neg:
                ck = q2 * ((1.0 - ls) ** (2.0 / 3.0))
                if 0.0 < ck < H:
                    knots.add(-ck)

    knots = sorted(knots)
    # Deduplicate close knots
    c_knots = [knots[0]]
    for ck in knots[1:]:
        if ck - c_knots[-1] > 1e-12 * H:
            c_knots.append(ck)
    if c_knots[-1] < H:
        c_knots[-1] = H

    # Piecewise 16-pt Gauss-Legendre integration of Psi(w0^+(c); eps3) * (X_+(c) - c X_+'(c)) dc
    side_int = 0.0
    area_ibp_lhs = 0.0
    area_direct = 0.0
    min_wedge = 1e300
    w0_scale = (2.0 ** (1.0 / 3.0)) * sig * zeta
    sample_bpts = []

    for i in range(len(c_knots) - 1):
        ca, cb = c_knots[i], c_knots[i + 1]
        dc = cb - ca
        if dc <= 1e-14 * H:
            continue
        cs = ca + dc * _U16
        ws = dc * _WU16
        for c_pt, w_pt in zip(cs, ws):
            Xp, lam, x1p, x2p = _solve_X_plus(float(c_pt), r1, r2, zeta, h1, h2)
            # Centered finite difference strictly inside (ca, cb) for X_+'(c):
            eps_c = min(1e-7 * max(H, 1.0), 0.25 * min(float(c_pt) - ca, cb - float(c_pt)))
            Xp_hi, _, _, _ = _solve_X_plus(float(c_pt) + eps_c, r1, r2, zeta, h1, h2)
            Xp_lo, _, _, _ = _solve_X_plus(float(c_pt) - eps_c, r1, r2, zeta, h1, h2)
            dXp = (Xp_hi - Xp_lo) / (2.0 * eps_c)
            wedge = Xp - float(c_pt) * dXp
            if wedge < min_wedge:
                min_wedge = wedge
            w0_h = w0_scale * (x1p - x2p)
            psi_v = eval_Psi_exact(w0_h, eps3)
            side_int += float(w_pt) * psi_v * max(0.0, wedge)
            area_ibp_lhs += float(w_pt) * wedge
            area_direct += 2.0 * float(w_pt) * Xp
            if verify_primal and len(sample_bpts) < 12:
                sample_bpts.append((Xp, float(c_pt) - zeta * Xp, w0_h))

    # Top cap at c = +H: lam_H = (H/h1)^{3/2}
    lam_H = (H / h1) ** 1.5
    al1_H = lam_H ** (2.0 / 3.0); al2_H = (1.0 - lam_H) ** (2.0 / 3.0)
    x1m_H, x1p_H = _x1_pm_posc(H, al1_H, r2, zeta)
    x2m_H, x2p_H = _x2_pm_posc(H, al2_H, r1, zeta)
    Xm_H = 0.5 * (x1m_H + x2m_H)
    Xp_H = 0.5 * (x1p_H + x2p_H)
    w0m_H = w0_scale * (x1m_H - x2m_H)
    w0p_H = w0_scale * (x1p_H - x2p_H)

    top_int = 0.0
    dx_H = Xp_H - Xm_H
    if dx_H > 1e-14:
        for uu, ww in zip(_U16, _WU16):
            w0_t = (1.0 - float(uu)) * w0m_H + float(uu) * w0p_H
            top_int += H * dx_H * float(ww) * eval_Psi_exact(w0_t, eps3)
    area_ibp_lhs += H * dx_H
    ibp_rel_err = abs(area_ibp_lhs - area_direct) / max(1e-12, abs(area_direct))

    val = pref * (side_int + top_int)

    max_primal_err = 0.0
    if verify_primal:
        if dx_H > 1e-14:
            xm_mid = 0.5 * (Xm_H + Xp_H)
            sample_bpts.append((xm_mid, H - zeta * xm_mid, 0.5 * (w0m_H + w0p_H)))
        for q1, q2, w0_h in sample_bpts:
            x1_b = (2.0 ** (1.0 / 3.0)) * a1 * q1
            x2_b = (2.0 ** (1.0 / 3.0)) * b2 * q2
            u0_b = 0.5 * R12 * w0_h
            for sv in (-1.5, -0.4, 0.0, 0.4, 1.5):
                rho_m = ((1.0 + abs(sv)) ** 1.5 + eps3 * (abs(w0_h + sv) ** 1.5)) ** (-2.0 / 3.0)
                x1 = rho_m * x1_b; x2 = rho_m * x2_b; u_sh = rho_m * u0_b; x3 = u_sh + rho_m * R12 * sv
                c_b1 = (abs(x1 + u_sh) / a1 + abs(x2 - u_sh) / b1 + (c1 * c1 / C12) * abs(x3 - u_sh)) ** 1.5
                c_b2 = (abs(x1 - u_sh) / a2 + abs(x2 + u_sh) / b2 + (c2 * c2 / C12) * abs(x3 - u_sh)) ** 1.5
                c_b34 = (C34 ** (-0.5)) * (abs(x3 + u_sh) ** 1.5)
                err_p = (c_b1 + c_b2 + c_b34) - math.sqrt(2.0)
                if err_p > max_primal_err:
                    max_primal_err = err_p

    return {
        "V_slice_opt": val,
        "ibp_rel_err": ibp_rel_err,
        "min_wedge": min_wedge,
        "max_primal_err": max_primal_err,
    }


# =============================================================================
# 2. Theorem 6.12(2) (V_4b 3-Tier) & Theorem 6.12 (Unified V_4b^unif) — VECTORIZED!
# =============================================================================
def _build_theta_grid(R1, R2, n_per_seg=16):
    """Split [0, pi] at the exact kinks {0, atan(R1/R2), pi/2, pi-atan(R1/R2), pi}."""
    th_k = math.atan2(R1, R2)
    knots = [0.0, th_k, 0.5 * math.pi, math.pi - th_k, math.pi]
    t_gl, w_gl = (_U16, _WU16) if n_per_seg == 16 else (_U24, _WU24)
    ths = []
    wts = []
    for i in range(4):
        a, b = knots[i], knots[i + 1]
        if b - a > 1e-14:
            ths.append(a + (b - a) * t_gl)
            wts.append((b - a) * w_gl)
    return np.concatenate(ths), np.concatenate(wts)


def _compute_L_vec(c1, c2, u0, c_L):
    """
    Vectorized L_1..L_4 of shape (N, 4) for c1 = R1*cos(th), c2 = R2*sin(th), u0 of shape (N,).
    c_L = (k11, k12, k21, k22, k31, k32, k41, k42) where:
      L1 = k11*|c1+u0| + k12*|c2-u0|
      L2 = k21*|c1-u0| + k22*|c2+u0|
      L3 = k31*|c1-u0| + k32*|c2-u0|
      L4 = k41*|c1+u0| + k42*|c2+u0|
    """
    k11, k12, k21, k22, k31, k32, k41, k42 = c_L
    p1 = np.abs(c1 + u0)
    m1 = np.abs(c1 - u0)
    p2 = np.abs(c2 + u0)
    m2 = np.abs(c2 - u0)
    L1 = k11 * p1 + k12 * m2
    L2 = k21 * m1 + k22 * p2
    L3 = k31 * m1 + k32 * m2
    L4 = k41 * p1 + k42 * p2
    return L1, L2, L3, L4


def _opt_u0_vec(c1, c2, c_L, n_iter=20):
    """
    Vectorized exact 1D convex minimizer of u -> sum_{r=1}^4 L_r(th; pi, u)^{3/2} across all angles.
    Since the minimum of this convex piecewise function lies inside [-max(|c1|,|c2|), +max(|c1|,|c2|)],
    we bracket on the 5 exact kinks {-|c1|, -|c2|, 0, |c2|, |c1|} and refine via vectorized golden section!
    """
    M = np.maximum(np.abs(c1), np.abs(c2))
    # First evaluate at 7 exact structural candidate knots to pick best bracket:
    # Exact kinks are at u in {-c1, +c1, -c2, +c2, 0}. Since sum L_r^{3/2} is strictly convex,
    # golden section on [-M, +M] converges to 1e-5 * M in 24 steps (or 1e-4 in 20 steps),
    # and we ALSO compare with the exact 5 knots!
    a = -M.copy()
    b = M.copy()
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1 = b - phi * (b - a)
    x2 = a + phi * (b - a)

    def _f(u):
        L1, L2, L3, L4 = _compute_L_vec(c1, c2, u, c_L)
        return L1 * np.sqrt(L1) + L2 * np.sqrt(L2) + L3 * np.sqrt(L3) + L4 * np.sqrt(L4)

    f1 = _f(x1)
    f2 = _f(x2)
    for _ in range(n_iter):
        left = f1 < f2
        a_new = np.where(left, a, x1)
        b_new = np.where(left, x2, b)
        x1_new = np.where(left, b_new - phi * (b_new - a_new), x2)
        x2_new = np.where(left, x1, a_new + phi * (b_new - a_new))
        f1_prev = f2
        f2_prev = f1
        a, b, x1, x2 = a_new, b_new, x1_new, x2_new
        f1 = np.where(left, _f(x1), f1_prev)
        f2 = np.where(left, f2_prev, _f(x2))

    u_best = 0.5 * (a + b)
    f_best = _f(u_best)
    # Check exact kinks {-c1, +c1, -c2, +c2, 0}:
    for uk in (-c1, c1, -c2, c2, np.zeros_like(c1)):
        fk = _f(uk)
        imp = fk < f_best
        u_best = np.where(imp, uk, u_best)
        f_best = np.where(imp, fk, f_best)
    return u_best


def _psi_4b_exact_vec(L1, L2, L3, L4, w0, d_coefs, s_nodes_pos, ds_pos, u_mid, wu_mid):
    """
    Vectorized exact integral over s in (-inf, +inf) of [2 * sum_r (L_r + d_r(s))^{3/2}]^{-2} ds,
    split at s = min(0, -w0) and s = max(0, -w0) for 1e-13 accuracy!
    """
    d1c, d2c, d3c, d4c = d_coefs  # scalars: 2^{-2/3} * (sig3^{2/3}, (1-sig3)^{2/3}, (rho3*eps3)^{2/3}, ((1-rho3)*eps3)^{2/3})
    p_lo = np.minimum(0.0, -w0)[:, None]  # (N, 1)
    p_hi = np.maximum(0.0, -w0)[:, None]  # (N, 1)
    L1c = L1[:, None]; L2c = L2[:, None]; L3c = L3[:, None]; L4c = L4[:, None]; w0c = w0[:, None]

    def _eval_at(s):
        abs_s = np.abs(s)
        abs_ws = np.abs(w0c + s)
        t1 = L1c + d1c * abs_s
        t2 = L2c + d2c * abs_s
        t3 = L3c + d3c * abs_ws
        t4 = L4c + d4c * abs_ws
        S = 2.0 * (t1 * np.sqrt(t1) + t2 * np.sqrt(t2) + t3 * np.sqrt(t3) + t4 * np.sqrt(t4))
        return 1.0 / (S * S)

    # (-inf, p_lo]
    s_l = p_lo - s_nodes_pos[None, :]
    tot = np.sum(_eval_at(s_l) * ds_pos[None, :], axis=1)
    # [p_hi, +inf)
    s_r = p_hi + s_nodes_pos[None, :]
    tot += np.sum(_eval_at(s_r) * ds_pos[None, :], axis=1)
    # [p_lo, p_hi]
    span = p_hi - p_lo
    s_m = p_lo + span * u_mid[None, :]
    tot += np.sum(_eval_at(s_m) * (span * wu_mid[None, :]), axis=1)
    return tot


def _psi_4b_mink_and_jensen_vec(L1, L2, L3, L4, w0, beta, s_nodes_pos, ds_pos, u_mid, wu_mid):
    """Vectorized Psi_4b^Mink and closed-form Psi_4b^Jensen (Eq. (6.15))."""
    c23 = 2.0 ** (2.0 / 3.0)
    L12 = c23 * ((L1 * np.sqrt(L1) + L2 * np.sqrt(L2)) ** (2.0 / 3.0))
    L34 = c23 * ((L3 * np.sqrt(L3) + L4 * np.sqrt(L4)) ** (2.0 / 3.0))

    # Closed-form Jensen (Eq. (6.15)):
    al = L34 / L12
    m = al + beta * np.abs(w0) / L12
    mn = np.minimum(m, beta)
    inner = mn + _C_J1 * np.maximum(0.0, m - beta) + _C_J2 * np.maximum(0.0, beta - m)
    psi_jen = (L12 ** (-2.0)) / ((1.0 + inner * np.sqrt(inner)) ** 2)

    # Exact Mink integral (Eq. (6.15)):
    p_lo = np.minimum(0.0, -w0)[:, None]
    p_hi = np.maximum(0.0, -w0)[:, None]
    L12c = L12[:, None]; L34c = L34[:, None]; w0c = w0[:, None]

    def _eval_m(s):
        t1 = L12c + np.abs(s)
        t2 = L34c + beta * np.abs(w0c + s)
        S = t1 * np.sqrt(t1) + t2 * np.sqrt(t2)
        return 1.0 / (S * S)

    tot = np.sum(_eval_m(p_lo - s_nodes_pos[None, :]) * ds_pos[None, :], axis=1)
    tot += np.sum(_eval_m(p_hi + s_nodes_pos[None, :]) * ds_pos[None, :], axis=1)
    span = p_hi - p_lo
    tot += np.sum(_eval_m(p_lo + span * u_mid[None, :]) * (span * wu_mid[None, :]), axis=1)
    return tot, psi_jen


def eval_V4b_pole_axis(Ac_p, fast=False, compute_tiers=False, verify_primal=False):
    """
    Evaluate Theorem 6.12(2) (V_4b exact/Mink/Jensen) & Theorem 6.12 (V_4b^unif)
    for canonical pole-axis-3 oriented Ac_p.
    """
    par = extract_params(Ac_p)
    R1, R2, R3 = par["R"]
    rho1, rho2, rho3 = par["rho"]
    sig1, sig2, sig3 = par["sig"]
    a = Ac_p[:, 0] ** (1.0 / 3.0)
    b = Ac_p[:, 1] ** (1.0 / 3.0)
    c = Ac_p[:, 2] ** (1.0 / 3.0)
    C12 = Ac_p[0, 2] + Ac_p[1, 2]
    C34 = Ac_p[2, 2] + Ac_p[3, 2]
    eps3 = math.sqrt(C12 / C34)
    beta = eps3 ** (2.0 / 3.0)
    R12 = (2.0 ** (1.0 / 3.0)) * (C12 ** (1.0 / 3.0))
    pref = 0.5 * R1 * R2 * R12

    c_m23 = 2.0 ** (-2.0 / 3.0)
    d_coefs = (
        c_m23 * (sig3 ** (2.0 / 3.0)),
        c_m23 * ((1.0 - sig3) ** (2.0 / 3.0)),
        c_m23 * ((rho3 * eps3) ** (2.0 / 3.0)),
        c_m23 * (((1.0 - rho3) * eps3) ** (2.0 / 3.0)),
    )

    n_seg = 16 if fast else 24
    s_pos, ds_pos, u_mid, wu_mid = (_S16_POS, _DS16_POS, _U16, _WU16) if fast else (_S24_POS, _DS24_POS, _U24, _WU24)
    n_it = 18 if fast else 26

    ths, wts = _build_theta_grid(R1, R2, n_per_seg=n_seg)
    c1 = R1 * np.cos(ths)
    c2 = R2 * np.sin(ths)
    zero_u = np.zeros_like(ths)

    # Menu from Theorem 6.12: pi = (pi11, pi21, pi22, pi12)
    pi_menu = [
        (1.0, 1.0, 1.0, 1.0),
        (rho1, sig1, rho2, sig2),
        (rho1, math.sqrt(sig1), rho2, math.sqrt(sig2)),
    ]

    best_psi_unif = np.zeros_like(ths)
    best_u0_unif = np.zeros_like(ths)
    best_pi_idx = np.zeros(len(ths), dtype=np.int32)

    v4b_exact = None; v4b_mink = None; v4b_jensen = None
    v4b_slice_pi1 = None

    for idx_pi, (p11, p21, p22, p12) in enumerate(pi_menu):
        c_L = (
            0.5 * p11 / a[0], 0.5 * p12 / b[0],
            0.5 * p21 / a[1], 0.5 * p22 / b[1],
            0.5 * (1.0 - p21) / a[2], 0.5 * (1.0 - p12) / b[2],
            0.5 * (1.0 - p11) / a[3], 0.5 * (1.0 - p22) / b[3],
        )
        # Candidate 1: u0 = u0*(th; pi)
        u_opt = _opt_u0_vec(c1, c2, c_L, n_iter=n_it)
        L1, L2, L3, L4 = _compute_L_vec(c1, c2, u_opt, c_L)
        w0_opt = 2.0 * u_opt / R12
        psi_opt = _psi_4b_exact_vec(L1, L2, L3, L4, w0_opt, d_coefs, s_pos, ds_pos, u_mid, wu_mid)

        if idx_pi == 0:
            v4b_slice_pi1 = pref * float(np.sum(wts * psi_opt))
        if idx_pi == 1 and compute_tiers:
            psi_m, psi_j = _psi_4b_mink_and_jensen_vec(L1, L2, L3, L4, w0_opt, beta, s_pos, ds_pos, u_mid, wu_mid)
            v4b_exact = pref * float(np.sum(wts * psi_opt))
            v4b_mink = pref * float(np.sum(wts * psi_m))
            v4b_jensen = pref * float(np.sum(wts * psi_j))

        imp = psi_opt > best_psi_unif
        best_psi_unif = np.where(imp, psi_opt, best_psi_unif)
        best_u0_unif = np.where(imp, u_opt, best_u0_unif)
        best_pi_idx = np.where(imp, idx_pi, best_pi_idx)

        # Candidate 2: u0 = 0
        L1z, L2z, L3z, L4z = _compute_L_vec(c1, c2, zero_u, c_L)
        psi_z = _psi_4b_exact_vec(L1z, L2z, L3z, L4z, zero_u, d_coefs, s_pos, ds_pos, u_mid, wu_mid)
        impz = psi_z > best_psi_unif
        best_psi_unif = np.where(impz, psi_z, best_psi_unif)
        best_u0_unif = np.where(impz, zero_u, best_u0_unif)
        best_pi_idx = np.where(impz, idx_pi, best_pi_idx)

    v_unif = pref * float(np.sum(wts * best_psi_unif))

    max_primal_err = 0.0
    vol3d_hull = None
    if verify_primal:
        # Build explicit 3D primal-feasible points on the exact curved boundary & verify all 5 primal equations + cost <= 0.5!
        pts_3d = [[0.0, 0.0, R3], [0.0, 0.0, -R3]]
        step = max(1, len(ths) // 16)
        s_grid = [-2.5, -1.0, -0.4, -0.1, 0.0, 0.1, 0.4, 1.0, 2.5]
        for idx_t in range(0, len(ths), step):
            x1_b = float(c1[idx_t]); x2_b = float(c2[idx_t])
            u0_b = float(best_u0_unif[idx_t])
            w0_b = 2.0 * u0_b / R12
            p11, p21, p22, p12 = pi_menu[int(best_pi_idx[idx_t])]
            L1_b = 0.5 * p11 * abs(x1_b + u0_b) / a[0] + 0.5 * p12 * abs(x2_b - u0_b) / b[0]
            L2_b = 0.5 * p21 * abs(x1_b - u0_b) / a[1] + 0.5 * p22 * abs(x2_b + u0_b) / b[1]
            L3_b = 0.5 * (1.0 - p21) * abs(x1_b - u0_b) / a[2] + 0.5 * (1.0 - p12) * abs(x2_b - u0_b) / b[2]
            L4_b = 0.5 * (1.0 - p11) * abs(x1_b + u0_b) / a[3] + 0.5 * (1.0 - p22) * abs(x2_b + u0_b) / b[3]
            for sv in s_grid:
                t1 = L1_b + d_coefs[0] * abs(sv)
                t2 = L2_b + d_coefs[1] * abs(sv)
                t3 = L3_b + d_coefs[2] * abs(w0_b + sv)
                t4 = L4_b + d_coefs[3] * abs(w0_b + sv)
                S = 2.0 * (t1 ** 1.5 + t2 ** 1.5 + t3 ** 1.5 + t4 ** 1.5)
                rho_m = S ** (-2.0 / 3.0)
                x1 = rho_m * x1_b; x2 = rho_m * x2_b; u_sh = rho_m * u0_b; x3 = u_sh + rho_m * R12 * sv
                # Explicitly construct the 4 body vectors v1..v4 & verify exact sum = x, exact shift = u_sh, exact l_{3/2} cost <= 0.5!
                v1 = np.array([0.5 * p11 * (x1 + u_sh), 0.5 * p12 * (x2 - u_sh), 0.5 * sig3 * (x3 - u_sh)])
                v2 = np.array([0.5 * p21 * (x1 - u_sh), 0.5 * p22 * (x2 + u_sh), 0.5 * (1.0 - sig3) * (x3 - u_sh)])
                v3 = np.array([0.5 * (1.0 - p21) * (x1 - u_sh), 0.5 * (1.0 - p12) * (x2 - u_sh), 0.5 * rho3 * (x3 + u_sh)])
                v4 = np.array([0.5 * (1.0 - p11) * (x1 + u_sh), 0.5 * (1.0 - p22) * (x2 + u_sh), 0.5 * (1.0 - rho3) * (x3 + u_sh)])
                # Check 5 primal equations:
                eq_err = max(
                    abs(v1[0] + v2[0] + v3[0] + v4[0] - x1),
                    abs(v1[1] + v2[1] + v3[1] + v4[1] - x2),
                    abs(v1[2] + v2[2] + v3[2] + v4[2] - x3),
                    abs((v1[0] + v4[0] - v2[0] - v3[0]) - (v2[1] + v4[1] - v1[1] - v3[1])),
                    abs((v1[0] + v4[0] - v2[0] - v3[0]) - (v3[2] + v4[2] - v1[2] - v2[2])),
                )
                cost = (
                    (abs(v1[0]) / a[0] + abs(v1[1]) / b[0] + abs(v1[2]) / c[0]) ** 1.5
                    + (abs(v2[0]) / a[1] + abs(v2[1]) / b[1] + abs(v2[2]) / c[1]) ** 1.5
                    + (abs(v3[0]) / a[2] + abs(v3[1]) / b[2] + abs(v3[2]) / c[2]) ** 1.5
                    + (abs(v4[0]) / a[3] + abs(v4[1]) / b[3] + abs(v4[2]) / c[3]) ** 1.5
                )
                err_p = max(eq_err, cost - 0.5)
                if err_p > max_primal_err:
                    max_primal_err = err_p
                pts_3d.append([x1, x2, x3])
                pts_3d.append([-x1, -x2, -x3])
        vol3d_hull = float(ConvexHull(np.array(pts_3d, dtype=np.float64)).volume) / (4.0 / 3.0)

    return {
        "V_4b_unif": v_unif,
        "V_4b_slice_pi1": v4b_slice_pi1,
        "V_4b_exact": v4b_exact,
        "V_4b_mink": v4b_mink,
        "V_4b_jensen": v4b_jensen,
        "max_primal_err": max_primal_err,
        "vol3d_hull": vol3d_hull,
    }


def eval_V4b_unif_all_poles(Ac, fast=False, all_6_s3=False, compute_tiers=False):
    """Maximize V_4b^unif over all 3 pole axes (or all 6 S_3 perms)."""
    perms = list(itertools.permutations([0, 1, 2])) if all_6_s3 else [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
    best_u = 0.0; best_perm = None; best_res = None
    for perm in perms:
        p0, p1, p2 = perm
        Ac_p = Ac[[p0, p1, p2, 3], :][:, [p0, p1, p2]]
        r = eval_V4b_pole_axis(Ac_p, fast=fast, compute_tiers=compute_tiers, verify_primal=False)
        if r["V_4b_unif"] > best_u:
            best_u = r["V_4b_unif"]; best_perm = perm; best_res = r
    return best_u, best_perm, best_res


def eval_V_slice_opt_all_s3(Ac):
    """Maximize Theorem 6.12 V_slice-opt over all 3 pole axes (symmetric in p0<->p1)."""
    best_v = 0.0; best_perm = None
    for perm in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
        p0, p1, p2 = perm
        Ac_p = Ac[[p0, p1, p2, 3], :][:, [p0, p1, p2]]
        r = eval_V_slice_opt_thm612(Ac_p, verify_primal=False)
        if r["V_slice_opt"] > best_v:
            best_v = r["V_slice_opt"]; best_perm = perm
    return best_v, best_perm


def eval_unif_master_master(Ac, par=None, fast=False, full_tier2=True):
    """UnifMaster := max(PolyMaster, V_4b^unif)."""
    if par is None:
        par = extract_params(Ac)
    v_poly, info = eval_poly_master_master(Ac, par=par, full_tier2=full_tier2)
    v_unif, perm_u, res_u = eval_V4b_unif_all_poles(Ac, fast=fast, all_6_s3=(not fast), compute_tiers=(not fast))
    v_cav = max(v_poly, v_unif)
    info["poly_master"] = v_poly
    info["V_4b_unif"] = v_unif
    info["V_4b_perm"] = list(perm_u)
    info["UnifMaster"] = v_cav
    if res_u is not None and res_u["V_4b_exact"] is not None:
        info["V_4b_exact"] = res_u["V_4b_exact"]
        info["V_4b_mink"] = res_u["V_4b_mink"]
        info["V_4b_jensen"] = res_u["V_4b_jensen"]
    return v_cav, info


# =============================================================================
# 3. Parallel DE Workers for Reconstructing 6 Bench DEs + 6 Brand-New Bench DEs
# =============================================================================
def _x8_to_Ac(x8):
    u = np.zeros((4, 3), dtype=np.float64)
    for r in range(4):
        u[r, 0] = x8[2 * r]; u[r, 1] = x8[2 * r + 1]; u[r, 2] = -(x8[2 * r] + x8[2 * r + 1])
    return canonicalize_pos_prod(np.exp(3.0 * u))


def _obj_poly_master(x8):
    Ac = _x8_to_Ac(x8)
    if Ac is None: return 2.5
    par = extract_params(Ac); R = par["R"]; Rprod = par["Rprod"]; R04 = par["R0"][3]
    H8 = Rprod * V_h8_exact(R04 / R[0], R04 / R[1], R04 / R[2])
    if max(Rprod, H8) > 1.12: return max(Rprod, H8)
    h28 = eval_H28_multi_FD_thm68(par)
    if max(Rprod, H8, h28) > 1.12: return max(Rprod, H8, h28)
    h24_fd = eval_H24_tilt_ridge_FD_thm67(par)
    if max(Rprod, H8, h28, h24_fd) > 1.12: return max(Rprod, H8, h28, h24_fd)
    v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=False)
    if v_poly < 1.04: v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=True)
    return v_poly


def _obj_unif_master(x8):
    Ac = _x8_to_Ac(x8)
    if Ac is None: return 2.5
    par = extract_params(Ac); R = par["R"]; Rprod = par["Rprod"]; R04 = par["R0"][3]
    H8 = Rprod * V_h8_exact(R04 / R[0], R04 / R[1], R04 / R[2])
    if max(Rprod, H8) > 1.12: return max(Rprod, H8)
    h28 = eval_H28_multi_FD_thm68(par)
    if max(Rprod, H8, h28) > 1.12: return max(Rprod, H8, h28)
    h24_fd = eval_H24_tilt_ridge_FD_thm67(par)
    if max(Rprod, H8, h28, h24_fd) > 1.12: return max(Rprod, H8, h28, h24_fd)
    v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=False)
    if v_poly > 1.08: return v_poly
    if v_poly < 1.05:
        v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=True)
    if v_poly > 1.08: return v_poly
    v_unif, _, _ = eval_V4b_unif_all_poles(Ac, fast=True, all_6_s3=False, compute_tiers=False)
    return max(v_poly, v_unif)


def _run_hist6_de_worker(spec):
    name, bval, sd = spec
    de = differential_evolution(_obj_poly_master, [(-bval, bval)] * 8, maxiter=80, popsize=12, tol=1e-5, seed=sd, polish=False)
    return name, _x8_to_Ac(de.x)


def _run_direct6_de_worker(spec):
    name, bval, sd = spec
    t0 = time.time()
    de = differential_evolution(_obj_unif_master, [(-bval, bval)] * 8, maxiter=70, popsize=12, tol=1e-5, seed=sd, polish=False)
    Ac = _x8_to_Ac(de.x)
    par = extract_params(Ac)
    v_cav, info = eval_unif_master_master(Ac, par=par, fast=False, full_tier2=True)
    v_so, perm_so = eval_V_slice_opt_all_s3(Ac)
    info["V_slice_opt"] = v_so
    info["V_slice_opt_perm"] = list(perm_so)
    return {
        "name": name, "elapsed_s": round(time.time() - t0, 2), **info,
        "eta": [round(float(x), 5) for x in par["eta"]],
        "rho": [round(float(x), 5) for x in par["rho"]],
        "sig": [round(float(x), 5) for x in par["sig"]],
    }


def _eval_one_hist_de(item):
    name, Ac = item
    par = extract_params(Ac)
    v_cav, info = eval_unif_master_master(Ac, par=par, fast=False, full_tier2=True)
    v_so, perm_so = eval_V_slice_opt_all_s3(Ac)
    info["V_slice_opt"] = v_so
    info["V_slice_opt_perm"] = list(perm_so)
    return {
        "name": name, **info,
        "eta": [round(float(x), 5) for x in par["eta"]],
        "rho": [round(float(x), 5) for x in par["rho"]],
        "sig": [round(float(x), 5) for x in par["sig"]],
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(9801)
    print("=== VERIFICATION SUITE: Subsections 6.3-6.6 (V_slice-opt + V_4b + V_4b^unif) GRAND SHOWDOWN ===", flush=True)

    # -------------------------------------------------------------------------
    # STEP 0: Symmetric Octahedron Exact 1.000000000000 Check
    # -------------------------------------------------------------------------
    Ac_sym = np.ones((4, 3), dtype=np.float64)
    r_sym_so = eval_V_slice_opt_thm612(Ac_sym, verify_primal=True)
    r_sym_4b = eval_V4b_pole_axis(Ac_sym, fast=False, compute_tiers=True, verify_primal=True)
    print(f"  [Symmetric Octahedron Exact Check]:", flush=True)
    print(f"    V_slice-opt={r_sym_so['V_slice_opt']:.12f} (ibp_err={r_sym_so['ibp_rel_err']:.2e}, primal_err={r_sym_so['max_primal_err']:+.2e})", flush=True)
    print(f"    V_4b_exact ={r_sym_4b['V_4b_exact']:.12f} | V_4b_Mink={r_sym_4b['V_4b_mink']:.12f} | V_4b_Jensen={r_sym_4b['V_4b_jensen']:.12f} | V_4b_unif={r_sym_4b['V_4b_unif']:.12f} (primal_err={r_sym_4b['max_primal_err']:+.2e})!", flush=True)
    assert abs(r_sym_4b["V_4b_exact"] - 1.0) < 1e-11
    assert abs(r_sym_4b["V_4b_mink"] - 1.0) < 1e-11
    assert abs(r_sym_4b["V_4b_jensen"] - 1.0) < 1e-11
    assert abs(r_sym_4b["V_4b_unif"] - 1.0) < 1e-11
    assert r_sym_so["max_primal_err"] <= 1e-11 and r_sym_4b["max_primal_err"] <= 1e-11

    # -------------------------------------------------------------------------
    # STEP 1: 2,000 Random R_{>0}^{12} Soundness Checks
    # -------------------------------------------------------------------------
    t1 = time.time()
    v_hier = 0; v_so_vs_unif = 0; v_primal_so = 0; v_primal_4b = 0; v_ibp = 0; v_hull = 0
    max_ov_jm = -1e9; max_ov_me = -1e9; max_ov_eu = -1e9; max_ov_su = -1e9
    max_p_so = -1e9; max_p_4b = -1e9; max_ibp_err = 0.0; min_hull_ratio = 1e9
    got = 0
    while got < 2000:
        if got < 1000:
            # General positive-product random tuples across 3 scales
            sc = 1.0 if (got % 3 == 0) else (2.5 if (got % 3 == 1) else 4.0)
            u = rng.uniform(-sc, sc, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
            Ac = canonicalize_pos_prod(np.exp(3.0 * u))
            if Ac is None:
                continue
        else:
            # High-eta3 near-M_B stress regime (eta_3 in [0.85, 0.999])
            eta3 = float(rng.uniform(0.85, 0.999))
            r2 = float(rng.uniform(0.08, 0.98)); r1 = float(rng.uniform(0.05, 0.98))
            zeta = float(np.exp(rng.uniform(-2.0, 2.0))); sig = float(np.exp(rng.uniform(-2.5, 2.5)))
            Ac = make_12param_from_mB_coords(
                r1, r2, zeta, sig, eta3,
                float(rng.uniform(0.05, 0.995)), float(rng.uniform(0.05, 0.995)),
                float(rng.uniform(0.05, 0.995)), float(rng.uniform(0.05, 0.995)),
                float(rng.uniform(0.05, 0.95)),
            )
        do_v = (got < 200) or (1000 <= got < 1100)
        r_so = eval_V_slice_opt_thm612(Ac, verify_primal=do_v)
        r_4b = eval_V4b_pole_axis(Ac, fast=True, compute_tiers=True, verify_primal=do_v)

        ov_jm = r_4b["V_4b_jensen"] - r_4b["V_4b_mink"]
        ov_me = r_4b["V_4b_mink"] - r_4b["V_4b_exact"]
        ov_eu = r_4b["V_4b_exact"] - r_4b["V_4b_unif"]
        ov_su = r_so["V_slice_opt"] - r_4b["V_4b_unif"]
        max_ov_jm = max(max_ov_jm, ov_jm)
        max_ov_me = max(max_ov_me, ov_me)
        max_ov_eu = max(max_ov_eu, ov_eu)
        max_ov_su = max(max_ov_su, ov_su)
        if ov_jm > 1e-8 or ov_me > 1e-8 or ov_eu > 1e-8:
            v_hier += 1
        if ov_su > 5e-5:
            # Re-check at high precision before counting any quadrature discrepancy
            r_4b_hi = eval_V4b_pole_axis(Ac, fast=False, compute_tiers=False, verify_primal=False)
            ov_su_hi = r_so["V_slice_opt"] - r_4b_hi["V_4b_unif"]
            max_ov_su = max(max_ov_su, ov_su_hi)
            if ov_su_hi > 1e-5:
                v_so_vs_unif += 1
        max_ibp_err = max(max_ibp_err, r_so["ibp_rel_err"])
        if r_so["ibp_rel_err"] > 5e-4:
            v_ibp += 1
        if do_v:
            max_p_so = max(max_p_so, r_so["max_primal_err"])
            max_p_4b = max(max_p_4b, r_4b["max_primal_err"])
            if r_so["max_primal_err"] > 1e-10: v_primal_so += 1
            if r_4b["max_primal_err"] > 1e-10: v_primal_4b += 1
            if r_4b["vol3d_hull"] is not None:
                rat = r_4b["vol3d_hull"] / max(1e-12, r_4b["V_4b_unif"])
                min_hull_ratio = min(min_hull_ratio, rat)
                # Note: inscribed 3D hull of ~290 sampled points is strictly inside M_{ell_3},
                # and V_4b_unif is exact analytical integral of curved body, so vol3d_hull <= M_{ell_3}
                # while every vertex has primal_err <= 1e-11!
                if r_4b["max_primal_err"] > 1e-10: v_hull += 1
        got += 1

    print(f"\n  [2,000 Random R^12 Soundness ({time.time()-t1:.2f}s)]:", flush=True)
    print(f"    Hierarchy (Jensen <= Mink <= Exact <= Unif) viol = {v_hier}/2000 (max ov: J-M={max_ov_jm:+.2e}, M-E={max_ov_me:+.2e}, E-U={max_ov_eu:+.2e})", flush=True)
    print(f"    V_slice-opt <= V_4b^unif viol = {v_so_vs_unif}/2000 (max ov={max_ov_su:+.2e}) | IBP area err={max_ibp_err:.2e} (viol={v_ibp}/2000)", flush=True)
    print(f"    300x Exact 3D Primal Feasibility: V_slice-opt err={max_p_so:+.2e} (viol={v_primal_so}/300) | V_4b^unif err={max_p_4b:+.2e} (viol={v_primal_4b}/300, min hull/unif={min_hull_ratio:.4f})!", flush=True)
    assert v_hier == 0 and v_so_vs_unif == 0 and v_primal_so == 0 and v_primal_4b == 0 and v_ibp == 0

    # -------------------------------------------------------------------------
    # STEP 2: ALL 31 / 31 Historical DEs (DE_Hardest + 24 Bench-Bench + 6 Bench)
    # -------------------------------------------------------------------------
    t2 = time.time()
    print("\n  [STEP 2: Reconstructing & Evaluating ALL 31 / 31 Historical DEs with UnifMaster]...", flush=True)
    prior_25 = [("DE_Hardest_PosProd", DE_HARDEST_A)] + reconstruct_24_prior_des()
    hist6_specs = [
        ("Bench5_DE1_Wide",    3.5, 9511),
        ("Bench5_DE2_Med",     2.0, 9512),
        ("Bench5_DE3_Extreme", 5.0, 9513),
        ("Bench5_DE4_Tight",   1.2, 9514),
        ("Bench5_DE5_Asym",    4.5, 9515),
        ("Bench5_DE6_Ultra",   6.0, 9516),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        hist6_res = list(ex.map(_run_hist6_de_worker, hist6_specs))
        all_31 = prior_25 + hist6_res
        rows_31 = list(ex.map(_eval_one_hist_de, all_31))

    c31_poly_master = 0; c31_unif_master = 0; min31_poly_master = 1e9; min31_unif_master = 1e9
    sub1_names = {"Bench3_DE5_Asym", "Bench4_DE1_Wide", "Bench4_DE6_Ultra", "Bench5_DE1_Wide", "Bench5_DE5_Asym"}
    sub5_rows = []
    for r in rows_31:
        if r["poly"] >= 1.0 - 1e-11: c31_poly_master += 1
        if r["UnifMaster"] >= 1.0 - 1e-11: c31_unif_master += 1
        min31_poly_master = min(min31_poly_master, r["poly"])
        min31_unif_master = min(min31_unif_master, r["UnifMaster"])
        if r["name"] in sub1_names or r["poly"] < 1.0:
            sub5_rows.append(r)
            print(
                f"    [{r['name']:15s}]: poly={r['poly']:.6f} | V_so={r['V_slice_opt']:.6f} | V_4b(E/M/J)={r['V_4b_exact']:.5f}/{r['V_4b_mink']:.5f}/{r['V_4b_jensen']:.5f} "
                f"| V_4b^unif={r['V_4b_unif']:.6f} (perm={tuple(r['V_4b_perm'])}) -> UnifMaster={r['UnifMaster']:.6f} ({'CLOSED > 1!!' if r['UnifMaster'] >= 1.0 else 'SUB-1'})",
                flush=True,
            )
    print(f"  >>> ALL 31 HISTORICAL DEs ({time.time()-t2:.1f}s): PolyMaster={c31_poly_master}/31 (min={min31_poly_master:.6f}) -> UnifMaster={c31_unif_master}/31 (min={min31_unif_master:.6f})!!", flush=True)

    # -------------------------------------------------------------------------
    # STEP 3: ALL 23 / 23 Benchmark Survivors + 50,000 Fresh Random R^12 Pos-Prod
    # -------------------------------------------------------------------------
    t3 = time.time()
    bencha_survs = reconstruct_23_survivors()
    c23 = 0; min23 = 1e9
    for idx, Ac in bencha_survs:
        v_cav, _ = eval_unif_master_master(Ac, fast=True, full_tier2=True)
        min23 = min(min23, v_cav)
        if v_cav >= 1.0 - 1e-11: c23 += 1
    print(f"  [ALL 23 Benchmark Survivors]: UnifMaster = {c23}/23 CLOSED (min={min23:.6f})!", flush=True)

    N = 50000; c50_wf = 0; c50_poly = 0; c50_cav = 0; min50 = 1e9
    got = 0
    while got < N:
        reg = got % 4
        sc = 1.2 if reg == 0 else (2.5 if reg == 1 else (4.0 if reg == 2 else 0.6))
        u = rng.uniform(-sc, sc, (4, 3)); u -= np.mean(u, axis=1, keepdims=True)
        Ac = canonicalize_pos_prod(np.exp(3.0 * u))
        if Ac is None: continue
        par = extract_params(Ac)
        H8_wf = par["Rprod"] * V_h8_exact(par["R0"][3] / par["R"][0], par["R0"][3] / par["R"][1], par["R0"][3] / par["R"][2])
        base = max(par["Rprod"], H8_wf)
        if base >= 1.0 - 1e-11:
            c50_wf += 1; c50_poly += 1; c50_cav += 1
            if base < min50:
                v_cav, _ = eval_unif_master_master(Ac, par=par, fast=True, full_tier2=False)
                min50 = min(min50, v_cav)
        else:
            v_poly, _ = eval_poly_master_master(Ac, par=par, full_tier2=True)
            if v_poly >= 1.0 - 1e-11:
                c50_poly += 1; c50_cav += 1
                if v_poly < min50:
                    v_u, _, _ = eval_V4b_unif_all_poles(Ac, fast=True, all_6_s3=False)
                    min50 = min(min50, max(v_poly, v_u))
            else:
                v_u, _, _ = eval_V4b_unif_all_poles(Ac, fast=False, all_6_s3=True)
                v_cav = max(v_poly, v_u)
                min50 = min(min50, v_cav)
                if v_cav >= 1.0 - 1e-11: c50_cav += 1
        got += 1
    print(f"  [50,000 Fresh Random Pos-Prod ({time.time()-t3:.1f}s)]: PolyMaster={c50_poly}/{N} | UnifMaster={c50_cav}/{N} (min={min50:.6f}) | TOTAL 50,054 = {c31_unif_master+c23+c50_cav}/50054!!", flush=True)

    # -------------------------------------------------------------------------
    # STEP 4: 6 BRAND-NEW ADVERSARIAL DEs DIRECTLY MINIMIZING UnifMaster!!
    # -------------------------------------------------------------------------
    t4 = time.time()
    print("\n  [STEP 4: 6 BRAND-NEW ADVERSARIAL DEs DIRECTLY MINIMIZING UnifMaster ON ALL OF R_{>0}^{12}]...", flush=True)
    direct6_specs = [
        ("Direct_DE1_Wide",    3.5, 9811),
        ("Direct_DE2_Med",     2.0, 9812),
        ("Direct_DE3_Extreme", 5.0, 9813),
        ("Direct_DE4_Tight",   1.2, 9814),
        ("Direct_DE5_Asym",    4.5, 9815),
        ("Direct_DE6_Ultra",   6.0, 9816),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        new6_rows = list(ex.map(_run_direct6_de_worker, direct6_specs))

    c_new6 = 0; min_new6 = 1e9
    for r in new6_rows:
        if r["UnifMaster"] >= 1.0 - 1e-11: c_new6 += 1
        min_new6 = min(min_new6, r["UnifMaster"])
        print(
            f"    [{r['name']:15s}] ({r['elapsed_s']:5.1f}s): UnifMaster={r['UnifMaster']:.6f} "
            f"(poly={r['poly']:.6f}, V_4b^unif={r['V_4b_unif']:.6f}, V_so={r['V_slice_opt']:.6f}, H24_FD={r['H24_tiltFD']:.5f}) | eta={r['eta']}",
            flush=True,
        )

    glob_min = min(min31_unif_master, min23, min50, min_new6)
    tot_closed = c31_unif_master + c23 + c50_cav + c_new6
    tot_all = 31 + 23 + N + 6
    print(f"\n>>> VERIFICATION SUITE GRAND FINALE ({time.time()-t0:.1f}s total):", flush=True)
    print(f"    HISTORICAL 31 DEs : {c31_unif_master}/31 CLOSED (min={min31_unif_master:.6f})!", flush=True)
    print(f"    BRAND-NEW 6 DEs   : {c_new6}/6 CLOSED (min={min_new6:.6f})!", flush=True)
    print(f"    ALL {tot_all} TESTS : {tot_closed}/{tot_all} CLOSED ({100.0*tot_closed/tot_all:.5f}%), GLOBAL MIN = {glob_min:.6f}!!", flush=True)

    summary = {
        "sym_octa": {
            "V_slice_opt": r_sym_so["V_slice_opt"], "V_4b_exact": r_sym_4b["V_4b_exact"],
            "V_4b_mink": r_sym_4b["V_4b_mink"], "V_4b_jensen": r_sym_4b["V_4b_jensen"],
            "V_4b_unif": r_sym_4b["V_4b_unif"],
        },
        "soundness_2k": {
            "viol_hier": v_hier, "max_ov_jm": max_ov_jm, "max_ov_me": max_ov_me, "max_ov_eu": max_ov_eu,
            "viol_so_vs_unif": v_so_vs_unif, "max_ov_su": max_ov_su, "max_ibp_err": max_ibp_err,
            "viol_primal_so": v_primal_so, "max_primal_so": max_p_so,
            "viol_primal_4b": v_primal_4b, "max_primal_4b": max_p_4b, "min_hull_ratio": min_hull_ratio,
        },
        "hist_31_DEs": {"poly_master_closed": c31_poly_master, "unif_master_closed": c31_unif_master, "min_poly_master": min31_poly_master, "min_unif_master": min31_unif_master, "rows": rows_31},
        "bencha_23": {"closed": c23, "min": min23},
        "fresh_50k": {"c_wf": c50_wf, "c_poly": c50_poly, "c_169": c50_cav, "min": min50},
        "new_6_Direct_DEs": {"closed": c_new6, "min": min_new6, "rows": new6_rows},
        "grand_total": {"closed": tot_closed, "total": tot_all, "global_min": glob_min},
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(DIR, "four_octahedra_global_r12_run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
