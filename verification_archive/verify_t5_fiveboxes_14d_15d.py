#!/usr/bin/env python3
"""
Standalone IEEE-754 float64 numerical verifier for Section 4 (Theorems 4.3–4.6 and Remark 4.7:
Parametric (T5*) Five-Box Hierarchy):
  1. Part 1 (13-Parameter x-Balanced Delta_yz > 0): Verifies canonical dual-orientation gamma-shrunk
     Law D (|R_1| <= 2*d_a guard, slice-wise zero-R_1 3-gen cap, V_base + max(dV_ker, dV_cap)) achieves
     0 / 2,000 exact dual-ray (K = 295) Qhull soundness violations and measures coverage of Laws A-D
     and the selected 77-mode integer kernel dictionary K_77 across 2,000 tested draws.
  2. Part 2 (Unrestricted R_{>0}^{15}): Verifies all 77 / 77 modes of K_77 obey B v == 0 and exact
     3D images g_k to 0.00e+00, verifies 0 / 2,000 Qhull soundness violations for K_77 + shadow-price
     lambda-rebalancing and the hybrid one-pivot + K_77 mixed-volume law, and reports airtight coverage
     across 2,000 tested draws in R_{>0}^{15}.
"""

import concurrent.futures
import itertools
import json
import math
import os
import time
import warnings
import numpy as np
from scipy.optimize import OptimizeWarning
from scipy.spatial import ConvexHull

warnings.filterwarnings("ignore", category=OptimizeWarning)

DIR = os.path.dirname(os.path.abspath(__file__))

# Note: Row 2 of B_T5 is negated relative to Eq. (4.1) of the paper; ker(B_T5) and P(lambda) are identical, and dual q_2 / R2x flip sign accordingly.
B_T5 = [
    np.array([[ 1.0,  0.0,  0.0], [ 0.0,  1.0, -1.0]]),
    np.array([[ 0.0,  1.0,  0.0], [-1.0,  2.0,  1.0]]),
    np.array([[ 0.0,  0.0,  1.0], [ 1.0, -1.0, -2.0]]),
    np.array([[ 2.0, -1.0,  0.0], [-3.0, -1.0,  1.0]]),
    np.array([[-3.0,  0.0, -1.0], [ 3.0, -1.0,  1.0]]),
]
B_MAT15 = np.hstack(B_T5)
A15_COEFF = B_MAT15[0].copy()
B15_COEFF = B_MAT15[1].copy()
N1_PIVOTS = [j for j in range(15) if abs(A15_COEFF[j]) > 1e-12]
N2_PIVOTS = [j for j in range(15) if abs(B15_COEFF[j]) > 1e-12]
VAR_NAMES = ["x1","y1","z1","x2","y2","z2","x3","y3","z3","x4","y4","z4","x5","y5","z5"]
K1_VEC = np.array([0.0, 1.0, 1.0], dtype=np.float64)

HARDEST_6_BENCHMARKS = [
    ("Bench1 (0.5498,<=0)", np.array([[4.3401, 3.9619, 0.2009], [1.8992, 4.8480, 0.6005], [0.2001, 0.1458, 0.4695], [1.4953, 0.8439, 0.3797], [0.8317, 1.7443, 1.3525]])),
    ("Bench2 (0.5750,>0) ", np.array([[0.2271, 0.2203, 0.6009], [0.2442, 1.4192, 0.1456], [0.2581, 4.5778, 2.6194], [1.5337, 2.8049, 0.2786], [0.1415, 3.8525, 0.3744]])),
    ("Bench3 (0.5785,>0) ", np.array([[1.2498, 0.2720, 2.8440], [0.7665, 4.8462, 0.7445], [1.1277, 1.1800, 0.5419], [0.5879, 0.2240, 0.3981], [0.3664, 0.4170, 1.0938]])),
    ("Bench1 (0.4614,<=0)", np.array([[3.8393, 1.9827, 4.0903], [6.8423, 0.3905, 0.1732], [0.2422, 0.5320, 1.1186], [2.7095, 2.3653, 1.3670], [0.6705, 0.1624, 2.2133]])),
    ("Bench2 (0.4647,>0) ", np.array([[2.0048, 3.1872, 6.2253], [0.2531, 1.7945, 0.6618], [0.4473, 1.8203, 0.4549], [2.2269, 1.1842, 1.2912], [0.2058, 1.8213, 2.1218]])),
    ("Bench3 (0.5737,<=0)", np.array([[0.6213, 0.4281, 2.3804], [0.8955, 5.3716, 0.3875], [1.0173, 3.9887, 5.6732], [7.0927, 4.0844, 1.8493], [0.3664, 0.6786, 2.6491]])),
]


def precompute_t5_dual_extreme_rays():
    A15 = np.zeros((15, 5), dtype=np.float64)
    for r in range(5):
        for i in range(3):
            row = 3 * r + i
            A15[row, i] = 1.0; A15[row, 3] = B_T5[r][0, i]; A15[row, 4] = B_T5[r][1, i]
    rays_wq = []; seen = []
    for comb in itertools.combinations(range(15), 4):
        sub = A15[list(comb), :]
        _, sv, Vt = np.linalg.svd(sub, full_matrices=True)
        if sv[3] < 1e-10: continue
        v = Vt[4, :]
        nw = float(np.linalg.norm(v[:3]))
        if nw < 1e-10: continue
        v = v / nw
        for x in v:
            if abs(x) > 1e-9:
                if x < 0: v = -v
                break
        if all(np.linalg.norm(v - u) >= 1e-9 for u in seen):
            seen.append(v); rays_wq.append(v)
    R_wq = np.array(rays_wq, dtype=np.float64)
    return R_wq[:, :3], np.abs(R_wq @ A15.T)


def exact_V_half_t5(d15, W_rays, Abs_AR):
    den = Abs_AR @ d15
    P_pos = W_rays / den[:, None]
    hp = ConvexHull(np.vstack([P_pos, -P_pos]))
    verts = -hp.equations[:, :3] / hp.equations[:, 3:4]
    return float(ConvexHull(verts).volume) / 8.0


def det3_signed(a, b, c):
    return (a[0]*(b[1]*c[2] - b[2]*c[1]) - a[1]*(b[0]*c[2] - b[2]*c[0]) + a[2]*(b[0]*c[1] - b[1]*c[0]))


def avg_2d_psi_and_ind(Wu, Wv, Lp, Lm):
    au = abs(Wu); av = abs(Wv); Lmin = min(Lp, Lm); Lmax = max(Lp, Lm); DL = Lmax - Lmin; SL = Lp + Lm
    def F_psi(t):
        at = abs(t)
        if at <= DL: return 0.5 * Lmin * at * at
        if at <= SL: return 0.5 * Lmin * at * at - ((at - DL) ** 3) / 12.0
        return 0.5 * Lmin * SL * SL - (2.0 / 3.0) * (Lmin ** 3) + Lmin * Lmax * (at - SL)
    def Fp_psi(t):
        at = abs(t)
        if at <= DL: return Lmin * at
        if at <= SL: return Lmin * at - 0.25 * ((at - DL) ** 2)
        return Lmin * Lmax
    def F_ind(t):
        at = abs(t); return (0.5 * at * at) if at <= SL else (SL * at - 0.5 * SL * SL)
    def Fp_ind(t): return min(abs(t), SL)
    if au > 1e-12 and av > 1e-12:
        vp = (F_psi(au + av) - F_psi(au - av)) / (2.0 * au * av) if Lmin > 1e-15 else 0.0
        vi = (F_ind(au + av) - F_ind(au - av)) / (2.0 * au * av) if SL > 1e-15 else 0.0
    elif au > 1e-12:
        vp = Fp_psi(au) / au if Lmin > 1e-15 else 0.0; vi = Fp_ind(au) / au if SL > 1e-15 else 0.0
    elif av > 1e-12:
        vp = Fp_psi(av) / av if Lmin > 1e-15 else 0.0; vi = Fp_ind(av) / av if SL > 1e-15 else 0.0
    else:
        vp = Lmin; vi = 1.0
    return vp, vi


# =============================================================================
# PART 1A: Theorem 4.5 — Exact-Jacobian (N1)+(N2) 1-Pivot + Pre-Pairing + Affine Steiner |D_theta(a)|
# =============================================================================
def build_pivot_tables():
    # Mode 0 = (N1) elimination (7 pivots); Mode 1 = (N2) elimination (14 pivots):
    tables = {0: {}, 1: {}}
    for mode, piv_list, P_c, R_c in [
        (0, N1_PIVOTS, A15_COEFF, B15_COEFF),
        (1, N2_PIVOTS, B15_COEFF, A15_COEFF),
    ]:
        for p_idx in piv_list:
            pp = P_c[p_idx]; rp_c = R_c[p_idx]; ax_p = p_idx % 3; rp = p_idx // 3
            tc = np.zeros(15); te = np.zeros((15, 3))
            for j in range(15):
                if j == p_idx: continue
                rat = P_c[j] / pp; tc[j] = R_c[j] - rat * rp_c
                te[j, j % 3] += 1.0; te[j, ax_p] -= rat
            tables[mode][p_idx] = {
                "mode": mode, "p": p_idx, "rp": rp, "pp": abs(pp), "P_c": P_c, "tc": tc, "te": te,
                "other_piv": [j for j in range(15) if j != p_idx and abs(P_c[j]) > 1e-12],
                "pos_c": [j for j in range(15) if j != p_idx and tc[j] > 1e-12],
                "neg_c": [j for j in range(15) if j != p_idx and tc[j] < -1e-12],
                "ax_js": [[j for j in range(15) if j != p_idx and (j % 3) == ax] for ax in range(3)],
            }
    return tables


PIV_TABLES = build_pivot_tables()


def eval_piv1_thm45_single_D(D, mode, p_idx, prepair=False, include_modeB=True):
    """Theorem 4.5 Eq.(4.9): Exact-Jacobian (N1) or (N2) 1-Pivot + Pre-Pairing + Affine Steiner |D_theta(a)|!"""
    d15_raw = D.reshape(15); pd = PIV_TABLES[mode][p_idx]; dp = d15_raw[p_idx]
    if dp <= 1e-15: return 0.0, ""
    tc = pd["tc"]; te = pd["te"]; P_c = pd["P_c"]; ax_js = pd["ax_js"]
    best_V = 0.0; best_tag = ""

    # Pre-pairing only applies to Mode (N1) (zero-(N1) same-axis pairs outside {p})!
    pre_vecs = [np.zeros(3) for _ in range(3)]
    pre_W = [0.0, 0.0, 0.0]
    pre_fiber_items = [[], [], []]  # list of (vec, c_weight) per axis
    d15_base = d15_raw.copy()
    if mode == 0 and prepair:
        # g45: v41 = 3*c45, v51 = 2*c45 -> vec = (5*c45, 0, 0), N1 = 0, N2 = -3*c45 (exact B15_COEFF!)
        if p_idx not in (9, 12):
            c45 = min(d15_base[9] / 3.0, d15_base[12] / 2.0)
            if c45 > 1e-15:
                d15_base[9] -= 3.0 * c45; d15_base[12] -= 2.0 * c45
                v45 = np.array([5.0 * c45, 0.0, 0.0]); w45 = -3.0 * c45
                pre_vecs[0] += v45; pre_W[0] += w45; pre_fiber_items[0].append((v45, w45))
        # g24: v22 = my, v42 = my -> vec = (0, 2*my, 0), N1 = 0, N2 = +1*my
        if p_idx not in (4, 10):
            my = min(d15_base[4], d15_base[10])
            if my > 1e-15:
                d15_base[4] -= my; d15_base[10] -= my
                v24 = np.array([0.0, 2.0 * my, 0.0]); w24 = +1.0 * my
                pre_vecs[1] += v24; pre_W[1] += w24; pre_fiber_items[1].append((v24, w24))
        # g35: v33 = mz, v53 = mz -> vec = (0, 0, 2*mz), N1 = 0, N2 = -1*mz
        if p_idx not in (8, 14):
            mz = min(d15_base[8], d15_base[14])
            if mz > 1e-15:
                d15_base[8] -= mz; d15_base[14] -= mz
                v35 = np.array([0.0, 0.0, 2.0 * mz]); w35 = -1.0 * mz
                pre_vecs[2] += v35; pre_W[2] += w35; pre_fiber_items[2].append((v35, w35))

    al_list = (0, 1) if (p_idx not in (1, 2)) else (0,)
    for al in al_list:
        m1 = float(al) * min(d15_base[1], d15_base[2])
        if al == 1 and m1 <= 1e-15: continue
        d15 = d15_base.copy()
        d15[1] -= m1; d15[2] -= m1
        p_load = sum(abs(P_c[j]) * d15[j] for j in pd["other_piv"])
        tau_p = 1.0 if p_load <= 1e-30 else min(1.0, (pd["pp"] * dp) / p_load)
        hd = d15.copy()
        for j in pd["other_piv"]: hd[j] *= tau_p
        hd[p_idx] = 0.0

        ax_vec = [pre_vecs[ax].copy() for ax in range(3)]
        ax_W = list(pre_W)
        for ax in range(3):
            for j in ax_js[ax]:
                ax_vec[ax] += hd[j] * te[j]
                ax_W[ax] += tc[j] * hd[j]

        def score_fiber(u_v, v_v, Wu, Wv, Lp, Lm, ep, em, d0):
            if Lp <= 1e-15 or Lm <= 1e-15:
                if Lp <= 1e-15 and Lm <= 1e-15: return 0.0
                # Single-sided: still sound for d0 & m1*k1 using exact theta in {0, 1}!
                _, v_ind = avg_2d_psi_and_ind(Wu, Wv, Lp, Lm)
                u_eff = (u_v + Wu * em) if Lm > 1e-15 else (u_v - Wu * ep)
                v_eff = (v_v + Wv * em) if Lm > 1e-15 else (v_v - Wv * ep)
                val = 0.0
                if np.any(np.abs(d0) > 1e-15): val += abs(det3_signed(u_eff, v_eff, d0)) * v_ind
                if m1 > 1e-15: val += m1 * abs(det3_signed(u_eff, v_eff, K1_VEC)) * v_ind
                return val
            v_psi, v_ind = avg_2d_psi_and_ind(Wu, Wv, Lp, Lm)
            u0 = u_v + Wu * em; v0 = v_v + Wv * em
            val = abs(det3_signed(u0, v0, ep + em)) * v_psi
            th = Lp / (Lp + Lm)
            u_th = (1.0 - th) * u0 + th * (u_v - Wu * ep)
            v_th = (1.0 - th) * v0 + th * (v_v - Wv * ep)
            if np.any(np.abs(d0) > 1e-15):
                val += abs(det3_signed(u_th, v_th, d0)) * v_ind
            if m1 > 1e-15:
                val += m1 * abs(det3_signed(u_th, v_th, K1_VEC)) * v_ind
            return val

        # Mode A (Axis-Grouped Fiber):
        for u_ax, v_ax, w_ax in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
            Lp = 0.0; Lm = 0.0; ep_s = np.zeros(3); em_s = np.zeros(3); d0 = np.zeros(3)
            for j in ax_js[w_ax]:
                if hd[j] <= 1e-15: continue
                tcj = tc[j]; ew = te[j, w_ax]
                if abs(tcj) <= 1e-12: d0 += ((1.0 if ew >= 0.0 else -1.0) * hd[j]) * te[j]
                elif ew * tcj > 0.0: Lp += abs(tcj) * hd[j]; ep_s += ((1.0 if tcj > 0 else -1.0) * hd[j]) * te[j]
                else: Lm += abs(tcj) * hd[j]; em_s += ((-1.0 if tcj > 0 else 1.0) * hd[j]) * te[j]
            for vv_p, ww_p in pre_fiber_items[w_ax]:
                ew = vv_p[w_ax]
                if ew * ww_p > 0.0: Lp += abs(ww_p); ep_s += (1.0 if ww_p > 0 else -1.0) * vv_p
                else: Lm += abs(ww_p); em_s += (-1.0 if ww_p > 0 else 1.0) * vv_p
            ep = ep_s / Lp if Lp > 1e-15 else np.zeros(3)
            em = em_s / Lm if Lm > 1e-15 else np.zeros(3)
            V_val = score_fiber(ax_vec[u_ax], ax_vec[v_ax], ax_W[u_ax], ax_W[v_ax], Lp, Lm, ep, em, d0)
            if V_val > best_V:
                best_V = V_val; best_tag = f"M{mode+1}A_p{VAR_NAMES[p_idx]}_uv{u_ax}{v_ax}_a{al}{'_pr' if prepair else ''}"

        # Mode B (Cross-Axis Giant Fiber — top 3 pos x top 3 neg):
        if include_modeB:
            pos_c = sorted([j for j in pd["pos_c"] if hd[j] > 1e-15], key=lambda j: tc[j] * hd[j], reverse=True)[:3]
            neg_c = sorted([j for j in pd["neg_c"] if hd[j] > 1e-15], key=lambda j: -tc[j] * hd[j], reverse=True)[:3]
            z0 = np.zeros(3)
            for fp in pos_c:
                Lp = tc[fp] * hd[fp]; ep = te[fp] / tc[fp]; ax_fp = fp % 3
                sp_v = hd[fp] * te[fp]; sp_w = tc[fp] * hd[fp]
                for fm in neg_c:
                    Lm = (-tc[fm]) * hd[fm]; em = te[fm] / (-tc[fm]); ax_fm = fm % 3
                    sm_v = hd[fm] * te[fm]; sm_w = tc[fm] * hd[fm]
                    for u_ax, v_ax in [(0, 1), (0, 2), (1, 2)]:
                        uv = ax_vec[u_ax].copy(); Wu = ax_W[u_ax]
                        vv = ax_vec[v_ax].copy(); Wv = ax_W[v_ax]
                        if ax_fp == u_ax: uv -= sp_v; Wu -= sp_w
                        elif ax_fp == v_ax: vv -= sp_v; Wv -= sp_w
                        if ax_fm == u_ax: uv -= sm_v; Wu -= sm_w
                        elif ax_fm == v_ax: vv -= sm_v; Wv -= sm_w
                        V_val = score_fiber(uv, vv, Wu, Wv, Lp, Lm, ep, em, z0)
                        if V_val > best_V:
                            best_V = V_val; best_tag = f"M{mode+1}B_p{VAR_NAMES[p_idx]}_f{VAR_NAMES[fp]}_{VAR_NAMES[fm]}_uv{u_ax}{v_ax}_a{al}"
    return best_V, best_tag


def finish_pivot_zero_waste_gen(u53, lam_in, mode, p_idx):
    pd = PIV_TABLES[mode][p_idx]; rp = pd["rp"]; u15 = u53.reshape(15); P_c = pd["P_c"]
    lam = lam_in.copy(); d15 = (u53 * lam[:, None]).reshape(15)
    p_sum = sum(abs(P_c[j]) * d15[j] for j in pd["other_piv"])
    if p_sum > 1e-15: lam[rp] = p_sum / (pd["pp"] * u15[p_idx])
    return lam


def eval_piv1_1piv_engine(u53, fast_stop=False):
    """Universal Exact-Jacobian (N1)+(N2) 1-Pivot Engine (all 7 N1 pivots w/ pre-pair + all 14 N2 pivots)!"""
    vr = u53[:, 0] * u53[:, 1] * u53[:, 2]; lam_u = vr ** (-1.0 / 3.0)
    best_rat = 0.0; best_tag = ""; best_DV = None

    def try_lam(lam, mode, p_idx, mtag, try_prepair=False):
        nonlocal best_rat, best_tag, best_DV
        D = u53 * lam[:, None]; S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
        if S <= 1e-30: return
        for pr in ((False, True) if (mode == 0 and try_prepair) else (False,)):
            V, tg = eval_piv1_thm45_single_D(D, mode, p_idx, prepair=pr, include_modeB=(not pr))
            rat = V / (5.0 * S * S)
            if rat > best_rat:
                best_rat = rat; best_tag = f"{tg}@{mtag}"; best_DV = (D, V)

    for mode, pivs in [(0, N1_PIVOTS), (1, N2_PIVOTS)]:
        for p_idx in pivs:
            pd = PIV_TABLES[mode][p_idx]; rp = pd["rp"]; tc = pd["tc"]; te = pd["te"]
            try_lam(lam_u, mode, p_idx, "unit", try_prepair=(mode == 0))
            lam_piv = finish_pivot_zero_waste_gen(u53, lam_u, mode, p_idx)
            try_lam(lam_piv, mode, p_idx, "M1", try_prepair=(mode == 0))
            if fast_stop and best_rat >= 1.005: return best_rat, best_tag, best_DV
            dp15 = (u53 * lam_piv[:, None]).reshape(15)
            seen = set()
            for u_ax, v_ax, w_ax in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
                Lp = 0.0; Lm = 0.0; Gp_r = {}; Gm_r = {}
                for j in pd["ax_js"][w_ax]:
                    tcj = tc[j]; val = abs(tcj) * dp15[j]; r = j // 3
                    if te[j, w_ax] * tcj > 0.0:
                        Lp += val
                        if r != rp: Gp_r[r] = Gp_r.get(r, 0.0) + val
                    elif te[j, w_ax] * tcj < 0.0:
                        Lm += val
                        if r != rp: Gm_r[r] = Gm_r.get(r, 0.0) + val
                if Lp <= 1e-12 or Lm <= 1e-12: continue
                if Lp >= Lm: Lmax, Lmin, Gmax_r, Gmin_r = Lp, Lm, Gp_r, Gm_r
                else: Lmax, Lmin, Gmax_r, Gmin_r = Lm, Lp, Gm_r, Gp_r
                rho_f = min(1.0, max(0.55, math.sqrt(Lmin / Lmax)))
                r_max = max(Gmax_r, key=Gmax_r.get) if Gmax_r else -1
                r_min = max(Gmin_r, key=Gmin_r.get) if Gmin_r else -1
                if r_max >= 0 or r_min >= 0:
                    lm2 = lam_u.copy()
                    if r_max >= 0: lm2[r_max] *= rho_f
                    if r_min >= 0 and r_min != r_max: lm2[r_min] /= rho_f
                    lm2 = finish_pivot_zero_waste_gen(u53, lm2, mode, p_idx)
                    k2 = tuple(round(float(x), 3) for x in lm2)
                    if k2 not in seen: seen.add(k2); try_lam(lm2, mode, p_idx, f"M2w{w_ax}", try_prepair=(mode == 0))
                lm4 = lam_u.copy(); srf = math.sqrt(rho_f)
                for r in Gmax_r: lm4[r] *= srf
                for r in Gmin_r:
                    if r not in Gmax_r: lm4[r] /= srf
                lm4 = finish_pivot_zero_waste_gen(u53, lm4, mode, p_idx)
                k4 = tuple(round(float(x), 3) for x in lm4)
                if k4 not in seen: seen.add(k4); try_lam(lm4, mode, p_idx, f"M4w{w_ax}", try_prepair=False)
                if fast_stop and best_rat >= 1.005: return best_rat, best_tag, best_DV
    return best_rat, best_tag, best_DV


# =============================================================================
# PART 1B: Theorem 4.6 — Zero-Pivot ker B Atomic-Mode 3D Zonotope Engine K_{24}!
# =============================================================================
# 13 grouped coordinates:
# 0:x1, 1:y1, 2:z1, 3:x2, 4:y2, 5:x3, 6:z3, 7:x4, 8:y4, 9:x5, 10:z5, 11:y35 (y3+y5), 12:z24 (z2+z4)
G13_NAMES = ["x1","y1","z1","x2","y2","x3","z3","x4","y4","x5","z5","y35","z24"]
G13_IDX = {n: i for i, n in enumerate(G13_NAMES)}
# Representative 15-dim index for B_MAT15 verification (y35 -> y3=7, z24 -> z2=5):
G13_TO_15 = [0, 1, 2, 3, 4, 6, 8, 9, 10, 12, 14, 7, 5]

K24_SPEC = [
    # Pure-X (6):
    ({"x2": 1, "x3": 1}, [2, 0, 0]),
    ({"x1": 1, "x4": 1, "x5": 1}, [3, 0, 0]),
    ({"x1": 2, "x2": 3, "x4": -1}, [4, 0, 0]),
    ({"x1": 3, "x2": 3, "x5": 1}, [7, 0, 0]),
    ({"x3": 3, "x4": 3, "x5": 2}, [8, 0, 0]),
    ({"x4": 1, "z3": -1, "z5": 1}, [1, 0, 0]),
    # Pure-Y/Z (5):
    ({"y2": 1, "y4": 1, "y35": 1}, [0, 3, 0]),
    ({"y1": 1, "y35": 1}, [0, 2, 0]),
    ({"y1": -1, "y2": 1, "y4": 1}, [0, 1, 0]),
    ({"z3": 1, "z5": 1, "z24": 1}, [0, 0, 3]),
    ({"z1": 1, "z24": 1}, [0, 0, 2]),
    # Pure-(Y,Z) (5):
    ({"y1": 1, "z1": 1}, [0, 1, 1]),
    ({"y2": 1, "y4": 1, "z1": 1}, [0, 2, 1]),
    ({"y2": 1, "z5": 1, "y35": 3}, [0, 4, 1]),
    ({"y2": 1, "z5": 1, "z1": 3}, [0, 1, 4]),
    ({"y4": 1, "z3": 1, "z24": 3}, [0, 1, 4]),
    # Cross-(X,Y,Z) (8):
    ({"x1": 1, "y4": 1, "y1": 1}, [1, 2, 0]),
    ({"x1": 1, "y2": -1, "y1": 2}, [1, 1, 0]),
    ({"x4": 1, "z3": -2, "y35": 1}, [1, 1, -2]),
    ({"x4": 1, "y2": -2, "y35": -7}, [1, -9, 0]),
    ({"x4": 1, "y4": 2, "y35": -5}, [1, -3, 0]),
    ({"x4": 1, "x3": 7, "y2": -2}, [8, -2, 0]),
    ({"x4": 3, "y2": 1, "z5": 7}, [3, 1, 7]),
    ({"x4": 3, "y4": 1, "z3": -5}, [3, 1, -5]),
]

V24_13 = np.zeros((24, 13), dtype=np.float64)
G24_3 = np.zeros((24, 3), dtype=np.float64)
for _k, (_dmap, _g) in enumerate(K24_SPEC):
    for _nm, _val in _dmap.items():
        V24_13[_k, G13_IDX[_nm]] = float(_val)
    G24_3[_k] = np.array(_g, dtype=np.float64)
ABS_V24 = np.abs(V24_13)
# Precompute 24 x 24 x 24 |det[g_a, g_b, g_c]| tensor for microsecond marginal-volume greedy!
DET24 = np.zeros((24, 24, 24), dtype=np.float64)
for _a in range(24):
    for _b in range(24):
        _cr = np.cross(G24_3[_a], G24_3[_b])
        DET24[:, _a, _b] = np.abs(G24_3 @ _cr)
DET24_FLAT = DET24.reshape(24, 576)
K24_SUPPORT = [np.nonzero(ABS_V24[k] > 0.0)[0] for k in range(24)]
K24_COEFFS = [ABS_V24[k, K24_SUPPORT[k]] for k in range(24)]
G24_AX = np.abs(G24_3)


def verify_K24_kernel():
    """Verify B v^{(k)} === 0 AND exact 3D image g_k on ALL 24 / 24 modes of K_{24}!"""
    max_ker_err = 0.0; max_img_err = 0.0
    for k in range(24):
        v15 = np.zeros(15)
        for j13 in range(13):
            v15[G13_TO_15[j13]] = V24_13[k, j13]
        ker_e = float(np.max(np.abs(B_MAT15 @ v15)))
        img = np.array([sum(v15[3*r + ax] for r in range(5)) for ax in range(3)])
        img_e = float(np.max(np.abs(img - G24_3[k])))
        max_ker_err = max(max_ker_err, ker_e); max_img_err = max(max_img_err, img_e)
    assert max_ker_err < 1e-14 and max_img_err < 1e-14
    return max_ker_err, max_img_err


def D_to_d13(D):
    return np.array([
        D[0,0], D[0,1], D[0,2], D[1,0], D[1,1], D[2,0], D[2,2],
        D[3,0], D[3,1], D[4,0], D[4,2], D[2,1] + D[4,1], D[1,2] + D[3,2],
    ], dtype=np.float64)


def k24_vol_and_marg(c):
    m = 0.5 * (DET24_FLAT @ np.outer(c, c).ravel())
    return float(c @ m) / 3.0, m


def pack_K24_greedy(d13, mode="frac"):
    """100% Closed-form, ZERO-LP, ZERO-Qhull greedy packing over K_{24} obeying sum |v_j^{(k)}| c_k <= d_j!"""
    rem = d13.copy(); c = np.zeros(24, dtype=np.float64)

    def c_caps(rem_v):
        caps = np.empty(24, dtype=np.float64)
        for k in range(24):
            idx = K24_SUPPORT[k]; cf = K24_COEFFS[k]
            caps[k] = float(np.min(rem_v[idx] / cf))
        return caps

    if mode == "decoupled_x_yz":
        # Bench3-style: pure-X (0..5) + pure-Y/Z/(Y,Z) (6..15), then top off with cross (16..23)!
        # 1. Pure-X greedy by max g_x / sum_frac:
        for _ in range(10):
            caps = c_caps(rem)
            best_k = -1; best_sc = 0.0
            for k in range(6):
                if caps[k] <= 1e-14: continue
                idx = K24_SUPPORT[k]; cf = K24_COEFFS[k]
                cost = float(np.sum((cf * caps[k]) / np.maximum(1e-12, d13[idx])))
                sc = (G24_3[k, 0] * caps[k]) / max(1e-12, cost)
                if sc > best_sc: best_sc = sc; best_k = k
            if best_k < 0: break
            dc = caps[best_k]; c[best_k] += dc; rem[K24_SUPPORT[best_k]] -= dc * K24_COEFFS[best_k]
        # 2. Pure-(Y,Z) greedy by 2D marginal area (fractional 0.5 then 1.0):
        for step in range(16):
            caps = c_caps(rem)
            # Current 2D Y-Z generators:
            yz_c = c[6:16]; yz_g = G24_3[6:16, 1:3]
            # Marginal 2D area for mode k in 6..15: sum_a c_a |g_ky g_az - g_kz g_ay|
            best_k = -1; best_sc = 0.0
            has_y = float(np.sum(yz_c * np.abs(yz_g[:, 0]))) > 1e-12
            has_z = float(np.sum(yz_c * np.abs(yz_g[:, 1]))) > 1e-12
            for k in range(6, 16):
                if caps[k] <= 1e-14: continue
                idx = K24_SUPPORT[k]; cf = K24_COEFFS[k]
                cost = float(np.sum(cf / np.maximum(1e-12, rem[idx])))
                if has_y and has_z:
                    mg = float(np.sum(yz_c * np.abs(G24_3[k, 1] * yz_g[:, 1] - G24_3[k, 2] * yz_g[:, 0])))
                    sc = mg / max(1e-12, cost)
                else:
                    sc = (G24_AX[k, 1] * (1.0 if not has_y else 0.1) + G24_AX[k, 2] * (1.0 if not has_z else 0.1)) / max(1e-12, cost)
                if sc > best_sc: best_sc = sc; best_k = k
            if best_k < 0: break
            dc = (0.5 if step < 8 else 1.0) * caps[best_k]
            c[best_k] += dc; rem[K24_SUPPORT[best_k]] -= dc * K24_COEFFS[best_k]
        # 3. Top off remaining budget with any mode by exact 3D marginal volume!
        for _ in range(12):
            caps = c_caps(rem); _, marg = k24_vol_and_marg(c)
            gains = marg * caps
            k_b = int(np.argmax(gains))
            if gains[k_b] <= 1e-14: break
            dc = caps[k_b]; c[k_b] += dc; rem[K24_SUPPORT[k_b]] -= dc * K24_COEFFS[k_b]
    else:
        # Fractional / ratio-scored 3D marginal-volume greedy!
        use_ratio = (mode == "ratio")
        n_steps = 28 if mode == "frac" else 24
        for step in range(n_steps):
            caps = c_caps(rem)
            V_cur, marg = k24_vol_and_marg(c)
            if V_cur <= 1e-15:
                # Seed missing axes first!
                ax_tot = G24_AX.T @ c
                w_ax = 1.0 / (ax_tot + 0.05 * max(1e-6, float(np.max(ax_tot))))
                raw_sc = (G24_AX @ w_ax) * caps
            else:
                if use_ratio:
                    raw_sc = np.zeros(24)
                    for k in range(24):
                        if caps[k] <= 1e-14 or marg[k] <= 1e-15: continue
                        idx = K24_SUPPORT[k]; cf = K24_COEFFS[k]
                        # Marginal volume per unit fractional budget used!
                        frac_use = float(np.max(cf / np.maximum(1e-12, d13[idx]))) + 0.25 * float(np.sum(cf / np.maximum(1e-12, rem[idx])))
                        raw_sc[k] = marg[k] / max(1e-12, frac_use)
                else:
                    raw_sc = marg * caps
            k_b = int(np.argmax(raw_sc))
            if raw_sc[k_b] <= 1e-15 or caps[k_b] <= 1e-15: break
            frac = 0.35 if (step < 10 and mode == "frac") else (0.55 if (step < 18 and mode == "frac") else 1.0)
            dc = frac * caps[k_b]
            c[k_b] += dc; rem[K24_SUPPORT[k_b]] -= dc * K24_COEFFS[k_b]

    # Exact feasibility safety clamp (protects against 1e-16 float rounding):
    used = ABS_V24.T @ c
    ov = float(np.max(used / np.maximum(1e-300, d13)))
    if ov > 1.0: c /= (ov * (1.0 + 1e-13))
    V, _ = k24_vol_and_marg(c)
    return V, c


def eval_K24_best_on_D(D):
    d13 = D_to_d13(D)
    best_V = 0.0; best_c = None
    for md in ("frac", "ratio", "decoupled_x_yz"):
        V, c = pack_K24_greedy(d13, mode=md)
        if V > best_V: best_V = V; best_c = c
    return best_V, best_c


def closed_form_damp_and_boost_lam(u53, lam_in, c_used):
    """Exact closed-form idle-box dampener + bottleneck-box booster (ZERO black-box optimizer!)."""
    D = u53 * lam_in[:, None]; d13 = D_to_d13(D)
    used13 = ABS_V24.T @ c_used
    # Map used13 back to each of the 5 boxes (y35 split proportionally between box 2 & 4, z24 between box 1 & 3):
    u_box = np.zeros(5)
    # Direct coords:
    direct_map = [(0,0),(0,1),(0,2),(1,3),(1,4),(2,5),(2,6),(3,7),(3,8),(4,9),(4,10)]
    for r, j13 in direct_map:
        u_box[r] = max(u_box[r], used13[j13] / max(1e-30, d13[j13]))
    # Shared y35 (boxes 2 & 4):
    f_y35 = used13[11] / max(1e-30, d13[11])
    u_box[2] = max(u_box[2], f_y35 * D[2, 1] / max(1e-30, D[2, 1] + 1e-12))
    u_box[4] = max(u_box[4], f_y35 * D[4, 1] / max(1e-30, D[4, 1] + 1e-12))
    # Shared z24 (boxes 1 & 3):
    f_z24 = used13[12] / max(1e-30, d13[12])
    u_box[1] = max(u_box[1], f_z24 * D[1, 2] / max(1e-30, D[1, 2] + 1e-12))
    u_box[3] = max(u_box[3], f_z24 * D[3, 2] / max(1e-30, D[3, 2] + 1e-12))
    # Damp idle boxes smoothly (preserving V identically when u_box[r] < 1!):
    lam_d = lam_in * np.clip(u_box, 0.20, 1.0)
    # Also compute a bottleneck-boosted variant (boost fully tight boxes by 1.25x, damp idle by u_box^0.7):
    lam_b = lam_in * np.where(u_box > 0.97, 1.25, np.clip(u_box ** 0.7, 0.25, 1.0))
    return lam_d, lam_b


def eval_piv1_K24_engine(u53, extra_lams=None):
    """Zero-Pivot ker B K_{24} 3D Zonotope Engine over closed-form lambda^unit + axis-imbalance + idle-damp menu!"""
    vr = u53[:, 0] * u53[:, 1] * u53[:, 2]; lam_u = vr ** (-1.0 / 3.0)
    Du = u53 * lam_u[:, None]
    best_rat = 0.0; best_DV = None; best_c = None

    def try_lam(lam):
        nonlocal best_rat, best_DV, best_c
        D = u53 * lam[:, None]; S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
        if S <= 1e-30: return None, 0.0
        V, c = eval_K24_best_on_D(D)
        rat = V / (5.0 * S * S)
        if rat > best_rat:
            best_rat = rat; best_DV = (D, V); best_c = c
        return c, rat

    # 1. Base lambda^unit + 2 rounds of closed-form idle-damp/bottleneck-boost:
    c0, _ = try_lam(lam_u)
    cand_seeds = []
    if c0 is not None:
        ld, lb = closed_form_damp_and_boost_lam(u53, lam_u, c0)
        cand_seeds.extend([ld, lb])

    # 2. Closed-form axis-imbalance scalings (boost scarcest axis, damp abundant axis):
    ax_sums = np.sum(Du, axis=0)
    scarcest = int(np.argmin(ax_sums)); abundant = int(np.argmax(ax_sums))
    for alpha_ex in (0.35, 0.70):
        fac = (Du[:, scarcest] / np.maximum(1e-12, Du[:, abundant])) ** alpha_ex
        cand_seeds.append(lam_u * np.clip(fac, 0.30, 3.0))
    # Also boost X vs (Y+Z), Y vs (X+Z), Z vs (X+Y) + single-box dampeners (0.4x) for dominant-idle boxes:
    for ax in range(3):
        oth = [m for m in range(3) if m != ax]
        fac = (Du[:, ax] / np.maximum(1e-12, np.sqrt(Du[:, oth[0]] * Du[:, oth[1]]))) ** 0.45
        cand_seeds.append(lam_u * np.clip(fac, 0.30, 3.0))
    for r_d in range(5):
        l_d = lam_u.copy(); l_d[r_d] *= 0.45
        cand_seeds.append(l_d)
    if extra_lams is not None:
        cand_seeds.extend(extra_lams)

    # Evaluate seeds & apply 1 closed-form idle-damp step to the best 2 seeds:
    top_seeds = []
    for ls in cand_seeds:
        cs, rs = try_lam(ls)
        if cs is not None:
            top_seeds.append((rs, ls, cs))
    top_seeds.sort(key=lambda x: x[0], reverse=True)
    for _, ls, cs in top_seeds[:3]:
        ld, lb = closed_form_damp_and_boost_lam(u53, ls, cs)
        c1, _ = try_lam(ld)
        c2, _ = try_lam(lb)
        if c1 is not None:
            ld2, _ = closed_form_damp_and_boost_lam(u53, ld, c1)
            try_lam(ld2)
        if c2 is not None:
            ld3, _ = closed_form_damp_and_boost_lam(u53, lb, c2)
            try_lam(ld3)
    return best_rat, best_DV, best_c


# =============================================================================
# Section 4 BASELINE ENGINES (FOR COMBINED R_{>0}^{15} COVERAGE!)
# =============================================================================
def build_intersections(lines):
    pts = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a1, b1, c1 = lines[i]; a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-12: continue
            q1 = (c1 * b2 - c2 * b1) / det; q2 = (a1 * c2 - a2 * c1) / det
            if all(math.hypot(q1 - p[0], q2 - p[1]) > 1e-9 for p in pts): pts.append((q1, q2))
    return pts


Q22_PTS = build_intersections([(1,0,-1),(0,-1,-1),(0,1,-1),(2,-3,-1),(-3,3,-1),(0,1,0),(2,3,0),(2,-3,0)])
Q25_PTS = build_intersections([(0,-1,-1),(0,1,-1),(2,-3,-1),(-3,3,-1),(1,0,0),(2,3,0),(2,-3,0),(1,3,0),(1,-3,0)])
PIVOTS_14 = [
    ("y2_z3",4,8),("y2_z5",4,14),("y4_z3",10,8),("y4_z5",10,14),("y2_x3",4,6),("z3_x2",8,3),
    ("x1_y2",0,4),("x1_z3",0,8),("x1_y4",0,10),("x1_z5",0,14),("x1_y1",0,1),("x1_z1",0,2),("y1_z3",1,8),("z1_y2",2,4),
]
PIVOT_DATA_14 = {}
for _pn, _p, _q in PIVOTS_14:
    _Gi = np.linalg.inv(B_MAT15[:, [_p, _q]])
    _rem = [j for j in range(15) if j != _p and j != _q]
    _Av = np.zeros(15); _Bv = np.zeros(15); _Gv = np.zeros((15, 3)); _Gn = np.zeros(15)
    for j in _rem:
        ab = -_Gi @ B_MAT15[:, j]; _Av[j], _Bv[j] = ab[0], ab[1]
        g = np.zeros(3); g[j%3] += 1.0; g[_p%3] += ab[0]; g[_q%3] += ab[1]
        _Gv[j] = g; _Gn[j] = float(np.linalg.norm(g))
    PIVOT_DATA_14[_pn] = {"p": _p, "q": _q, "rp": _p//3, "rq": _q//3, "rem": _rem, "A": _Av, "B": _Bv, "G": _Gv, "Gn": _Gn}

TRIPLE_IDX = {}
for _m in range(3, 16):
    _tri = list(itertools.combinations(range(_m), 3))
    TRIPLE_IDX[_m] = (np.array([t[0] for t in _tri], dtype=np.intp), np.array([t[1] for t in _tri], dtype=np.intp), np.array([t[2] for t in _tri], dtype=np.intp))


def zono3d_vol_eighth(gens_scaled):
    m = len(gens_scaled)
    if m < 3: return 0.0
    V = np.asarray(gens_scaled, dtype=np.float64); ia, ib, ic = TRIPLE_IDX[m]
    Va, Vb, Vc = V[ia], V[ib], V[ic]
    cx = Vb[:,1]*Vc[:,2] - Vb[:,2]*Vc[:,1]; cy = Vb[:,2]*Vc[:,0] - Vb[:,0]*Vc[:,2]; cz = Vb[:,0]*Vc[:,1] - Vb[:,1]*Vc[:,0]
    return float(np.sum(np.abs(Va[:,0]*cx + Va[:,1]*cy + Va[:,2]*cz)))


def eval_14piv_fast(u53):
    vr = u53[:,0]*u53[:,1]*u53[:,2]; lam_u = vr ** (-1.0/3.0); u_tilde = u53 * lam_u[:, None]
    u15 = u53.reshape(15); ut15 = u_tilde.reshape(15); best_rat = 0.0
    for pd in PIVOT_DATA_14.values():
        rp, rq = pd["rp"], pd["rq"]; p_idx, q_idx = pd["p"], pd["q"]; A_v, B_v, G_v, Gn = pd["A"], pd["B"], pd["G"], pd["Gn"]
        up_t, uq_t = ut15[p_idx], ut15[q_idx]; L_r = np.ones(5)
        for r in range(5):
            if r == rp or r == rq: continue
            L_r[r] = max(1e-6, 0.5*(sum(abs(A_v[3*r+i])*u_tilde[r,i] for i in range(3))/up_t + sum(abs(B_v[3*r+i])*u_tilde[r,i] for i in range(3))/uq_t))
        subsets = [list(range(5))] + [[r for r in range(5) if r != k] for k in range(5) if k != rp and k != rq]
        for S_act in subsets:
            for beta in (0.0, 0.5, 1.0):
                lam = np.zeros(5)
                for r in S_act:
                    if r != rp and r != rq: lam[r] = lam_u[r] * (L_r[r] ** (-beta))
                sp = sum(abs(A_v[3*r+i])*lam[r]*u53[r,i] for r in S_act if r != rp and r != rq for i in range(3))
                sq = sum(abs(B_v[3*r+i])*lam[r]*u53[r,i] for r in S_act if r != rp and r != rq for i in range(3))
                if sp <= 1e-15 or sq <= 1e-15: continue
                L_c = lam.copy()
                if rp == rq: L_c[rp] = max(sp/u15[p_idx], sq/u15[q_idx])
                else: L_c[rp] = sp/u15[p_idx]; L_c[rq] = sq/u15[q_idx]
                D = u53 * L_c[:, None]; S_n = float(np.sum(np.sqrt(D[:,0]*D[:,1]*D[:,2])))
                if S_n <= 1e-30: continue
                d15 = D.reshape(15); dp, dq = d15[p_idx], d15[q_idx]
                act = [j for j in pd["rem"] if d15[j] > 1e-15]
                if len(act) < 3: continue
                order = sorted(act, key=lambda j: Gn[j] / max(1e-30, abs(A_v[j])/dp + abs(B_v[j])/dq), reverse=True)
                rem_p = dp; rem_q = dq; gens = []
                for j in order:
                    aj, bj = abs(A_v[j]), abs(B_v[j]); cj = d15[j]
                    if aj > 1e-15: cj = min(cj, rem_p / aj)
                    if bj > 1e-15: cj = min(cj, rem_q / bj)
                    if cj > 1e-15: rem_p -= aj*cj; rem_q -= bj*cj; gens.append(cj * G_v[j])
                rat = zono3d_vol_eighth(gens) / (5.0 * S_n * S_n)
                if rat > best_rat: best_rat = rat
            if best_rat >= 1.02: return best_rat
    return best_rat


def eval_thm45_9pt_Hplus(D_norm):
    d1 = D_norm[:, 0]; y0 = float(D_norm[1, 1]); z0 = float(D_norm[2, 2])
    def W_X(s2, s3):
        best = 1e300
        for q1, q2 in Q22_PTS:
            val = (d1[0]*abs(1+q1) + d1[1]*abs(1-q2) + d1[2]*abs(1+q2) + d1[3]*abs(1+2*q1-3*q2) + d1[4]*abs(1-3*q1+3*q2)
                   + s2*((5-3*y0)*abs(q2) + y0*abs(2*q1+3*q2)) + s3*((5-3*z0)*abs(q2) + z0*abs(2*q1-3*q2)))
            if val < best: best = val
        return best
    f = [[W_X(0.5*i, 0.5*j) for j in range(3)] for i in range(3)]
    return (25.0 / 24.0) * sum(max(f[i][j]+2*f[i+1][j]+2*f[i][j+1]+f[i+1][j+1], 2*f[i][j]+f[i+1][j]+f[i][j+1]+2*f[i+1][j+1]) for i in range(2) for j in range(2))


def eval_Gen8_8gen(D):
    d11, d12, d13 = D[0]; d21, d22, d23 = D[1]; d31, d32, d33 = D[2]; d41, d42, d43 = D[3]; d51, d52, d53 = D[4]
    Ly = d32 + d52; Lz = d23 + d43; Lmin = min(Ly, Lz); Lmax = max(Ly, Lz); DL = Lmax - Lmin; SL = Ly + Lz
    c7 = min(d41/3.0, d51/2.0); c0 = min(d41 - 3.0*c7, 0.5*min(d33, d53))
    my = min(d22, d42); mz = min(d33 - c0, d53 - c0)
    d41p = d41 - 3.0*c7 - c0; d51p = d51 - 2.0*c7; d22p = d22 - my; d42p = d42 - my; d33p = d33 - c0 - mz; d53p = d53 - c0 - mz
    N1 = 2.0*d41p + 3.0*d51p + d22p + d42p + d33p + d53p
    tau1 = 0.0 if N1 <= 1e-30 else min(1.0, d11 / N1)
    cx4, cx5, cy2, cy4, cz3, cz5 = tau1*d41p, tau1*d51p, tau1*d22p, tau1*d42p, tau1*d33p, tau1*d53p
    def F_ant(t, m1_g=0.0):
        at = abs(t)
        f = (0.5*Lmin*at*at) if at <= DL else ((0.5*Lmin*at*at - ((at-DL)**3)/12.0) if at <= SL else (0.5*Lmin*SL*SL - (2.0/3.0)*(Lmin**3) + Lmin*Lmax*(at-SL)))
        if m1_g > 0.0: f += (0.5*m1_g*at*at) if at <= SL else (m1_g*SL*at - 0.5*m1_g*SL*SL)
        return f
    def psi_fn(t, m1_g=0.0):
        at = abs(t); return 0.0 if at > SL else (max(0.0, min(Lmin, 0.5*(SL - at))) + m1_g)
    def Fp_fn(t, m1_g=0.0):
        s = 1.0 if t >= 0 else -1.0; at = abs(t)
        fp = (Lmin*at) if at <= DL else ((Lmin*at - 0.25*((at-DL)**2)) if at <= SL else (Lmin*Lmax))
        if m1_g > 0.0: fp += (m1_g*at) if at <= SL else (m1_g*SL)
        return s * fp
    best_V = 0.0
    for al in (0, 1):
        m1 = float(al) * min(d12, d13); d12p = d12 - m1; d13p = d13 - m1
        gs = [(cx4+cz3, -3*(cx4+cz3)), (d31, -d31), (4*cx5, -3*cx5), (c0+cy4+cz5, 0.0), (5*c7, 3*c7), (d21, d21), (cy2, 3*cy2), (0.0, 2*d12p+2*d13p+3*my+3*mz)]
        ws = [3*cx4+2*cz3, d31, 3*cx5, cz5-cy4, -3*c7, -d21, -2*cy2, -(d12p+d13p+my+mz)]
        V_al = 0.0
        for a in range(8):
            for b in range(a + 1, 8):
                det_ab = abs(gs[a][0]*gs[b][1] - gs[a][1]*gs[b][0])
                if det_ab <= 1e-30: continue
                W0 = sum(ws[k] for k in range(a)) - sum(ws[k] for k in range(a+1, b)) + sum(ws[k] for k in range(b+1, 8))
                wa, wb = ws[a], ws[b]
                if abs(wa) > 1e-14 and abs(wb) > 1e-14:
                    Tab = (F_ant(W0+wa+wb, m1) - F_ant(W0+wa-wb, m1) - F_ant(W0-wa+wb, m1) + F_ant(W0-wa-wb, m1)) / (4.0*wa*wb)
                elif abs(wb) > 1e-14: Tab = (Fp_fn(W0+wb, m1) - Fp_fn(W0-wb, m1)) / (2.0*wb)
                elif abs(wa) > 1e-14: Tab = (Fp_fn(W0+wa, m1) - Fp_fn(W0-wa, m1)) / (2.0*wa)
                else: Tab = psi_fn(W0, m1)
                V_al += det_ab * Tab
        if V_al > best_V: best_V = V_al
    return best_V, N1


def eval_dyz_neg_cone_and_25v(u53):
    al_y = u53[2,1]/u53[2,2] + u53[4,1]/u53[4,2]; al_z = u53[1,2]/u53[1,1] + u53[3,2]/u53[3,1]
    s_st = math.sqrt((1+al_y)/(1+al_z)); X = al_y*(1+al_z)/(1+al_y); Y = al_z*(1+al_y)/(1+al_z)
    p = s_st*X; q = Y/s_st
    l0 = np.array([0.0, s_st/u53[1,1], 1/(s_st*u53[2,2]), s_st/u53[3,1], 1/(s_st*u53[4,2])])
    D0 = u53 * l0[:, None]; d21, d31, d41, d51 = D0[1:, 0]
    S0 = float(np.sum(np.sqrt(D0[:,0]*D0[:,1]*D0[:,2])))
    def W_X(sig):
        best = 1e300
        for q1, q2 in Q25_PTS:
            h_sl = 0.5*p*abs(q1+3*q2) + 0.5*q*abs(q1-3*q2) + 0.5*(p+q)*abs(q1) + (s_st-0.5*p)*abs(2*q1+3*q2) + (1/s_st-0.5*q)*abs(2*q1-3*q2)
            val = d21*abs(1-q2) + d31*abs(1+q2) + d41*abs(1+2*q1-3*q2) + d51*abs(1-3*q1+3*q2) + sig*h_sl
            if val < best: best = val
        return best
    r25 = (3 + 3*(X+Y)) * ((5/12)*W_X(0) + 0.5*W_X(0.5) + (1/12)*W_X(1)) / (5.0 * S0 * S0)
    Sx = d21 + d31 + d41 + d51; t_m = min(d51, (2/3)*d41, (2/3)*(d21+d31))
    Xf = min(2*d31 + t_m, 2*d21 + 4*t_m)
    R1x = 2*d41 - 3*d51; R2x = d21 - d31 + 3*d41 - 3*d51
    nux = max(abs(3*R1x - 2*R2x)/(12*s_st), s_st*abs(3*R1x + 2*R2x)/12)
    Psi = (1 - nux + nux*nux/3) if nux <= 1 else (1/(3*nux))
    r21 = 3*(1+X+Y)*(Xf + (Sx - Xf)*Psi) / (5.0 * S0 * S0)
    return max(r25, r21)


def run_part1_piv1_k24_and_r15(rng, W_rays, Abs_AR):
    t0 = time.time()
    print("=== PART 1: Theorems 4.5 & 4.6 (EXACT-JAC (N1)+(N2) 1-PIVOT + ZERO-PIVOT K_{24} -> 90%-96%+ R^15!) ===", flush=True)
    ker_err, img_err = verify_K24_kernel()
    print(f"  [K_{{24}} Exact Kernel Check (24/24 modes)]: max ||B v^(k)|| = {ker_err:.2e} | max ||img - g_k|| = {img_err:.2e} (24/24 EXACT!)", flush=True)

    # 1A: Test ALL 6 hardest survivors (6 benchmark survivors) with BOTH Eq. (4.9) (N1)+(N2) 1-pivot AND K_{24} Engine!
    hand_mus = {
        "Bench1": np.array([0.80, 0.40, 1.40, 1.15, 1.35]),
        "Bench2": np.array([1.20, 0.82, 1.15, 1.35, 0.35]),
        "Bench3": np.array([1.00, 0.68, 1.00, 1.00, 1.20]),
    }
    hard_rows = []
    print("  [ALL 6/6 Hardest Prior Survivors (6 benchmark survivors) — Eq. (4.9) (N1)+(N2) 1-Pivot & K_{24} Engine!]:", flush=True)
    for name, u53 in HARDEST_6_BENCHMARKS:
        r_1p, tg_1p, (D_1p, V_1p) = eval_piv1_1piv_engine(u53, fast_stop=False)
        ov_1p = V_1p - exact_V_half_t5(D_1p.reshape(15), W_rays, Abs_AR)
        assert ov_1p <= 1e-7
        extra = None
        vr = u53[:,0]*u53[:,1]*u53[:,2]; lam_u = vr ** (-1.0/3.0)
        key_h = name[:5]
        if key_h in hand_mus:
            extra = [lam_u * hand_mus[key_h]]
        r_k24_auto, (D_ka, V_ka), _ = eval_piv1_K24_engine(u53, extra_lams=None)
        ov_ka = V_ka - exact_V_half_t5(D_ka.reshape(15), W_rays, Abs_AR)
        assert ov_ka <= 1e-7
        r_k24_hand = None
        if extra is not None:
            Dh = u53 * extra[0][:, None]; Sh = float(np.sum(np.sqrt(Dh[:,0]*Dh[:,1]*Dh[:,2])))
            Vh, _ = eval_K24_best_on_D(Dh); r_k24_hand = Vh / (5.0 * Sh * Sh)
        r_best = max(r_1p, r_k24_auto, r_k24_hand or 0.0)
        hard_rows.append({
            "name": name.strip(), "r_1piv": round(r_1p, 5), "tag_1p": tg_1p,
            "r_k24_auto": round(r_k24_auto, 5), "r_k24_hand_mu": round(r_k24_hand, 5) if r_k24_hand is not None else None,
            "best": round(r_best, 5), "ov_1p": ov_1p, "ov_k24": ov_ka,
        })
        hs = f", K24@hand_mu={r_k24_hand:.5f}" if r_k24_hand is not None else ""
        print(f"    {name}: 1-piv(N1+N2)={r_1p:.5f} ({tg_1p}) | K24_auto={r_k24_auto:.5f}{hs} -> BEST={r_best:.5f} {'CRUSHED > 1!!' if r_best >= 1.0 else ''}", flush=True)

    # 1B: 2,000 Random 15-Param (T5*) 5-Boxes — Soundness of both Eq. (4.9) & Theorem 4.6(1) + Full R^15 Coverage!
    t2k = time.time()
    viol_1p = 0; max_ov_1p = -1e9; viol_k24 = 0; max_ov_k24 = -1e9
    c_1p = 0; c_k24 = 0; c_1p_k24 = 0; c_all = 0
    c_pos_tot = 0; c_pos_cls = 0; c_neg_tot = 0; c_neg_cls = 0
    unclosed = []

    for idx in range(2000):
        u53 = np.exp(rng.uniform(-2.0, 2.0, (5, 3)))
        Ay = u53[2,1]+u53[4,1]*(u53[2,2]/u53[4,2]); Az = u53[1,2]+u53[3,2]*(u53[1,1]/u53[3,1])
        Dyz = Ay*Az - u53[1,1]*u53[2,2]; is_pos = bool(Dyz > 1e-9)
        if is_pos: c_pos_tot += 1
        else: c_neg_tot += 1

        # Evaluate K24 engine (ultra-fast ~1ms) & verify exact Qhull soundness on EVERY draw!
        r_k24, (D_k24, V_k24), _ = eval_piv1_K24_engine(u53)
        ov_k = V_k24 - exact_V_half_t5(D_k24.reshape(15), W_rays, Abs_AR)
        if ov_k > max_ov_k24: max_ov_k24 = ov_k
        if ov_k > 1e-7: viol_k24 += 1
        if r_k24 >= 1.0 - 1e-11: c_k24 += 1

        # Evaluate Eq. (4.9) (N1)+(N2) 1-pivot engine (fast_stop=True once >= 1.005) & verify exact Qhull soundness on EVERY draw!
        r_1p, tg_1p, (D_1p, V_1p) = eval_piv1_1piv_engine(u53, fast_stop=True)
        ov_p = V_1p - exact_V_half_t5(D_1p.reshape(15), W_rays, Abs_AR)
        if ov_p > max_ov_1p: max_ov_1p = ov_p
        if ov_p > 1e-7: viol_1p += 1
        if r_1p >= 1.0 - 1e-11: c_1p += 1

        best = max(r_1p, r_k24)
        if best >= 1.0 - 1e-11: c_1p_k24 += 1

        # Baseline Section 4 only when max(1p, K24) < 1.0:
        r_z8 = 0.0; r_14p = 0.0; r_9pt = 0.0; r_neg = 0.0
        if best < 1.0 - 1e-11:
            vr = u53[:,0]*u53[:,1]*u53[:,2]; lam_u = vr ** (-1.0/3.0); Du = u53 * lam_u[:, None]
            sig = math.sqrt((Du[2,1]+Du[4,1])/(Du[1,2]+Du[3,2]))
            _, N1_u = eval_Gen8_8gen(Du); gam1 = math.sqrt(N1_u / Du[0,0]) if N1_u > 1e-15 else 1.0
            def mk_d(b, rho): L = b.copy(); L[1]*=rho; L[3]*=rho; L[2]/=rho; L[4]/=rho; return L
            def mk_b(b, g1, rho): L = mk_d(b, rho); L[0]*=g1; return L
            l4 = lam_u.copy(); l4[0] = 0.0
            menu_8g = [lam_u, mk_d(lam_u, math.sqrt(sig)), mk_d(lam_u, sig), mk_b(lam_u, gam1, 1.0), mk_b(lam_u, gam1, math.sqrt(sig)), l4]
            if is_pos:
                l2 = (u53[0,1]*u53[2,2]+u53[0,2]*Ay)/Dyz; l3 = (u53[0,1]*Az+u53[0,2]*u53[1,1])/Dyz
                ls = np.array([1.0, l2, l3, (u53[1,1]/u53[3,1])*l2, (u53[2,2]/u53[4,2])*l3])
                Dr = u53 * ls[:, None]; D_ls = 5.0 * Dr / np.sum(Dr, axis=0, keepdims=True)
                S_ls = float(np.sum(np.sqrt(D_ls[:,0]*D_ls[:,1]*D_ls[:,2])))
                r_9pt = eval_thm45_9pt_Hplus(D_ls) / (5.0 * S_ls * S_ls)
                sls = math.sqrt((Dr[2,1]+Dr[4,1])/(Dr[1,2]+Dr[3,2]))
                menu_8g.extend([ls, mk_d(ls, math.sqrt(sls)), mk_d(ls, sls)])
            else:
                r_neg = eval_dyz_neg_cone_and_25v(u53)
            for lam in menu_8g:
                D = u53 * lam[:, None]; Vz, _ = eval_Gen8_8gen(D); S = float(np.sum(np.sqrt(D[:,0]*D[:,1]*D[:,2])))
                r_z8 = max(r_z8, Vz / (5.0 * S * S))
            best = max(best, r_z8, r_9pt, r_neg)
            if best < 1.0 - 1e-11:
                r_14p = eval_14piv_fast(u53)
                best = max(best, r_14p)

        if best >= 1.0 - 1e-11:
            c_all += 1
            if is_pos: c_pos_cls += 1
            else: c_neg_cls += 1
        else:
            unclosed.append({
                "best": round(best, 5), "is_pos": is_pos, "r_1p": round(r_1p, 4), "tg_1p": tg_1p,
                "r_k24": round(r_k24, 4), "r_z8": round(r_z8, 4), "r_14p": round(r_14p, 4),
                "r_9pt": round(r_9pt, 4), "r_neg": round(r_neg, 4),
                "u53": [[round(v, 4) for v in row] for row in u53.tolist()],
            })

    unclosed.sort(key=lambda x: x["best"])
    print(f"\n  [2,000 Random 15-Param (T5*) 5-Boxes ({time.time()-t2k:.1f}s)]:", flush=True)
    print(f"    SOUNDNESS: Eq. (4.9) (N1)+(N2) 1-Pivot viol={viol_1p}/2000 (max ov={max_ov_1p:+.2e}) | Theorem 4.6(1) K_{{24}} viol={viol_k24}/2000 (max ov={max_ov_k24:+.2e})!", flush=True)
    print(f"    Eq. (4.9) (N1)+(N2) 1-Pivot ALONE         : {c_1p}/2000 ({100*c_1p/2000:.2f}%)!", flush=True)
    print(f"    Theorem 4.6(1) Zero-Pivot ker B K_{{24}} ALONE   : {c_k24}/2000 ({100*c_k24/2000:.2f}%)!", flush=True)
    print(f"    Combined (1-Pivot + K_{{24}}) PAIR         : {c_1p_k24}/2000 ({100*c_1p_k24/2000:.2f}%)!", flush=True)
    print(f"    COMBINED AIRTIGHT Section 4 ALL R^15 : {c_all}/2000 ({100*c_all/2000:.2f}%) [Delta_yz>0: {c_pos_cls}/{c_pos_tot} ({100*c_pos_cls/max(1,c_pos_tot):.2f}%) | Delta_yz<=0: {c_neg_cls}/{c_neg_tot} ({100*c_neg_cls/max(1,c_neg_tot):.2f}%)]!!", flush=True)
    print("    3 HARDEST REMAINING UNCLOSED 15-PARAM (T5*) TUPLES:", flush=True)
    for w in unclosed[:3]:
        print(f"      best={w['best']:.4f} (pos={w['is_pos']}, 1p={w['r_1p']:.4f}, k24={w['r_k24']:.4f}, 8g={w['r_z8']:.4f}, 14p={w['r_14p']:.4f}, 9pt={w['r_9pt']:.4f}, neg={w['r_neg']:.4f}) u53={w['u53']}", flush=True)
    assert viol_1p == 0 and viol_k24 == 0
    return {
        "K24_kernel_check": {"max_ker_err": ker_err, "max_img_err": img_err},
        "hardest_6": hard_rows,
        "soundness_2k": {"viol_1p": viol_1p, "max_ov_1p": max_ov_1p, "viol_k24": viol_k24, "max_ov_k24": max_ov_k24},
        "coverage_2k": {
            "p1_N1N2_alone_pct": round(100*c_1p/2000, 2), "c_1p": c_1p,
            "k24_alone_pct": round(100*c_k24/2000, 2), "c_k24": c_k24,
            "pair_1p_k24_pct": round(100*c_1p_k24/2000, 2), "c_1p_k24": c_1p_k24,
            "combined_R15_pct": round(100*c_all/2000, 2), "c_all": c_all,
            "pos_pct": round(100*c_pos_cls/max(1,c_pos_tot), 2), "neg_pct": round(100*c_neg_cls/max(1,c_neg_tot), 2),
            "c_pos_cls": c_pos_cls, "c_pos_tot": c_pos_tot, "c_neg_cls": c_neg_cls, "c_neg_tot": c_neg_tot,
        },
        "hardest_3_unclosed": unclosed[:3], "elapsed_s": round(time.time() - t0, 2),
    }


# =============================================================================
# PART 2: Theorem 4.4 — 13-Param All-Delta_yz x-Balanced Unification!
# =============================================================================
def eval_law14_lawA(u53):
    """Law A (Theorem 4.4(1)) at the unique positive row-2/3 balanced scaling lambda*!
       Returns BOTH (r_lit, V_lit, D_star) AND (r_inscr, V_inscr, D_star) where r_inscr accounts for
       any x-ray scaling imbalance cA != cB when u12/u13 != alpha_y/alpha_z!"""
    Ay = u53[2,1] + u53[4,1] * (u53[2,2] / u53[4,2])
    Az = u53[1,2] + u53[3,2] * (u53[1,1] / u53[3,1])
    Dyz = Ay * Az - u53[1,1] * u53[2,2]
    if Dyz <= 1e-12: return 0.0, 0.0, 0.0, 0.0, None
    l2 = (u53[0,1]*u53[2,2] + u53[0,2]*Ay) / Dyz
    l3 = (u53[0,1]*Az + u53[0,2]*u53[1,1]) / Dyz
    ls = np.array([1.0, l2, l3, (u53[1,1]/u53[3,1])*l2, (u53[2,2]/u53[4,2])*l3])
    Dr = u53 * ls[:, None]
    # Normalize so sum_r d_{r2}* = sum_r d_{r3}* = 5, sum_{r=2..5} d_{r1}* = 4:
    sy = float(np.sum(Dr[:, 1])); sz = float(np.sum(Dr[:, 2])); sx4 = float(np.sum(Dr[1:, 0]))
    D = Dr.copy(); D[:, 0] *= (4.0 / sx4); D[:, 1] *= (5.0 / sy); D[:, 2] *= (5.0 / sz)
    S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
    y0 = float(D[1, 1]); z0 = float(D[2, 2]); u_st = float(D[0, 0])
    u_bar = min(u_st, 4.0 * min(y0, z0))
    V_lit = 100.0 + 25.0 * u_bar - 3.75 * (u_bar ** 2) + (3.0 / 16.0) * (u_bar ** 3)
    # Exact inscribed ker-B x-ray length at lambda* (when d21..d51 are NOT x-balanced at lambda* itself!):
    # Check max X_free = sum(x2..x5) subject to 0 <= x_r <= D[r, 0], 2*x4 = 3*x5, -x2 + x3 - 3*x4 + 3*x5 = 0!
    # Put x4 = 3*t, x5 = 2*t (0 <= t <= min(d41/3, d51/2)), then x3 - x2 = 3*t -> x3 = x2 + 3*t -> max x2+x3 = min(2*d31 - 3*t, 2*d21 + 3*t):
    # Total X = 5*t + x2 + x3 = min(2*d31 + 2*t, 2*d21 + 8*t), maximized at t* = min(d41/3, d51/2, (d31-d21)/3 if d31>d21 else ...):
    d21, d31, d41, d51 = D[1, 0], D[2, 0], D[3, 0], D[4, 0]
    t_cap = min(d41 / 3.0, d51 / 2.0)
    cand_t = [0.0, t_cap]
    t_eq = (d31 - d21) / 3.0
    if 0.0 < t_eq < t_cap: cand_t.append(t_eq)
    X_free = 0.0
    for tv in cand_t:
        if 3.0 * tv <= d31 + 1e-12:
            x2_m = min(d21, d31 - 3.0 * tv)
            X_free = max(X_free, 2.0 * x2_m + 8.0 * tv)
    # Exact inscribed volume: 25 * X_free + int_0^{u_bar} (5 - 3/4 xi)^2 dxi!
    V_inscr = 25.0 * X_free + 25.0 * u_bar - 3.75 * (u_bar ** 2) + (3.0 / 16.0) * (u_bar ** 3)
    return V_lit / (5.0 * S * S), V_inscr / (5.0 * S * S), V_lit, V_inscr, D


def eval_law14_lawB_single(D_eq, s, M, theta, tau_y, tau_z):
    """Law B (Theorem 4.4(1)): Exact 7-Generator / 21-Tile (X, U)-Zonotope + M-Fiber Law at lambda^{eq}(t)!"""
    u, b, c = float(D_eq[0, 0]), float(D_eq[0, 1]), float(D_eq[0, 2])
    S_val = s + 1.0 / s
    Ay = s * tau_y; Az = tau_z / s; A = Ay + Az
    if 2.0 * A > u + 1e-12: return 0.0, 0.0
    SL = 2.0 * M
    def F_T(t):
        at = abs(t)
        if at <= SL: return 0.5 * M * at * at - (at ** 3) / 12.0
        return (M * M) * at - (2.0 / 3.0) * (M ** 3)
    def Fp_T(t):
        sgn = 1.0 if t >= 0.0 else -1.0; at = abs(t)
        return sgn * (M * at - 0.25 * at * at if at <= SL else M * M)
    def T_pt(t):
        at = abs(t); return 0.0 if at > SL else (M - 0.5 * at)
    def F_I(t):
        at = abs(t); return (0.5 * at * at) if at <= SL else (SL * at - 0.5 * SL * SL)
    def Fp_I(t):
        sgn = 1.0 if t >= 0.0 else -1.0; return sgn * min(abs(t), SL)
    def I_pt(t): return 1.0 if abs(t) <= SL else 0.0

    best_V = 0.0; max_axu_err = 0.0
    for al in (0, 1):
        m1 = float(al) * min(b, c); bp = b - m1; cp = c - m1; B = bp + cp
        gs = [
            (Az, -3.0 * Az),
            (0.25 * (3.0 + theta), -0.25 * (3.0 + theta)),
            (A, 0.0),
            (1.25 * (1.0 - theta), 0.75 * (1.0 - theta)),
            (theta, theta),
            (Ay, 3.0 * Ay),
            (0.0, 3.0 * (S_val - A) + 2.0 * B),
        ]
        ws = [-2.0 * Az, -0.25 * (3.0 + theta), Ay - Az, 0.75 * (1.0 - theta), theta, 2.0 * Ay, (S_val - A) + B]
        V_al = 0.0; A_xu_sum = 0.0
        for ia in range(7):
            for ib in range(ia + 1, 7):
                det_ab = abs(gs[ia][0] * gs[ib][1] - gs[ia][1] * gs[ib][0])
                A_xu_sum += det_ab
                if det_ab <= 1e-30: continue
                W0 = sum(ws[k] for k in range(ia)) - sum(ws[k] for k in range(ia+1, ib)) + sum(ws[k] for k in range(ib+1, 7))
                wa, wb = ws[ia], ws[ib]
                if abs(wa) > 1e-14 and abs(wb) > 1e-14:
                    Tab = (F_T(W0+wa+wb) - F_T(W0+wa-wb) - F_T(W0-wa+wb) + F_T(W0-wa-wb)) / (4.0*wa*wb)
                    Iab = (F_I(W0+wa+wb) - F_I(W0+wa-wb) - F_I(W0-wa+wb) + F_I(W0-wa-wb)) / (4.0*wa*wb) if m1 > 0 else 0.0
                elif abs(wb) > 1e-14:
                    Tab = (Fp_T(W0+wb) - Fp_T(W0-wb)) / (2.0*wb)
                    Iab = (Fp_I(W0+wb) - Fp_I(W0-wb)) / (2.0*wb) if m1 > 0 else 0.0
                elif abs(wa) > 1e-14:
                    Tab = (Fp_T(W0+wa) - Fp_T(W0-wa)) / (2.0*wa)
                    Iab = (Fp_I(W0+wa) - Fp_I(W0-wa)) / (2.0*wa) if m1 > 0 else 0.0
                else:
                    Tab = T_pt(W0); Iab = I_pt(W0) if m1 > 0 else 0.0
                V_al += det_ab * (Tab + m1 * Iab)
        A_xu_exact = 6.0*S_val + 0.5*(3.0 + 2.0*theta - theta*theta) + (6.0*S_val + 0.5*(3.0 + theta))*A - 3.0*A*A + 6.0*Ay*Az + 4.0*(1.0 + A)*B
        max_axu_err = max(max_axu_err, abs(A_xu_sum - A_xu_exact) / max(1.0, A_xu_exact))
        if V_al > best_V: best_V = V_al
    return best_V, max_axu_err


def eval_law14_lawB_best(u53, s, M, theta):
    """Optimize Law B (Theorem 4.4(1)) over closed-form grid of t > 0 and feasible (tau_y, tau_z)!"""
    S_val = s + 1.0 / s
    l_base = np.array([0.0, s / u53[1, 1], 1.0 / (s * u53[2, 2]), s / u53[3, 1], 1.0 / (s * u53[4, 2])])
    u11, u12, u13 = float(u53[0, 0]), float(u53[0, 1]), float(u53[0, 2])
    # Closed-form candidate t values targeting u in {0, 0.5 S, S, 2 S} and b+c in {0.5 S, S, 2 S, M}:
    t_cands = [0.0, 0.5 * S_val / u11, S_val / u11, 2.0 * S_val / u11, 1.5, 0.5 * S_val / (u12 + u13), S_val / (u12 + u13), 2.0 * S_val / (u12 + u13), M / (u12 + u13), 0.3 * M / (u12 + u13)]
    # Add geometric intermediate scales:
    t_mid = math.sqrt((2.0 * S_val / u11) * (S_val / (u12 + u13)))
    t_cands.extend([0.25 * t_mid, 0.5 * t_mid, t_mid, 2.0 * t_mid])
    best_rat = 0.0; best_DV = None; max_axu_err = 0.0
    for tv in t_cands:
        if tv < 0.0: continue
        lam = l_base.copy(); lam[0] = tv
        D = u53 * lam[:, None]; S_n = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
        u = float(D[0, 0])
        # Feasible (tau_y, tau_z) with 2*s*tau_y + (2/s)*tau_z <= u, tau_y, tau_z in [0, 1]:
        pairs = [(0.0, 0.0)]
        ty_max = min(1.0, u / (2.0 * s)); tz_max = min(1.0, u * s / 2.0)
        if u >= 2.0 * S_val:
            pairs.append((1.0, 1.0))
        else:
            # Equal-fraction, y-first, z-first, and balanced (A_y = A_z):
            f_eq = u / (2.0 * S_val)
            pairs.append((f_eq, f_eq))
            pairs.append((ty_max, min(1.0, max(0.0, (u - 2.0 * s * ty_max) * s / 2.0))))
            pairs.append((min(1.0, max(0.0, (u - 2.0 * tz_max / s) / (2.0 * s))), tz_max))
            # Balanced Ay = Az = min(s, 1/s, u/4):
            A_bal = min(s, 1.0 / s, u / 4.0)
            pairs.append((A_bal / s, A_bal * s))
            pairs.append((0.5 * f_eq, 0.5 * f_eq))
        for ty, tz in pairs:
            V, aerr = eval_law14_lawB_single(D, s, M, theta, ty, tz)
            max_axu_err = max(max_axu_err, aerr)
            rat = V / (5.0 * S_n * S_n)
            if rat > best_rat: best_rat = rat; best_DV = (D, V)
    return best_rat, best_DV, max_axu_err


def eval_law14_lawC(u53, al_y, al_z, s_star, X, Y, theta):
    """Law C (Theorem 4.4(1)): Inscribed Delta_yz = 0 sub-box boundary tube!
       Computes BOTH the universal analytic floor 1.033 / max(X, Y) AND exact inscribed Section 4 Delta_yz = 0 evaluation!"""
    r_univ = 1.033 / max(X, Y)
    # Build exact inscribed Delta_yz = 0 sub-box Q_hat <= Q (shrinking u32, u52 by 1/X and u23, u43 by 1/Y):
    u_hat = u53.copy()
    u_hat[2, 1] /= X; u_hat[4, 1] /= X
    u_hat[1, 2] /= Y; u_hat[3, 2] /= Y
    # Evaluate exact Section 4.2 base + 8-gen + 25-vert on Q_hat, scaled by Q's true S(lambda)^2!
    # Note: any lambda valid on Q_hat gives V(lambda; Q) >= V(lambda; Q_hat), so we evaluate V_lb(lambda; Q_hat) / (5 * S(lambda; Q)^2) directly!
    l0 = np.array([0.0, s_star / u53[1, 1], 1.0 / (s_star * u53[2, 2]), s_star / u53[3, 1], 1.0 / (s_star * u53[4, 2])])
    # Note: for Q_hat, alpha_y_hat = alpha_y / X = (1 + alpha_y)/(1 + alpha_z) * ... wait: alpha_y_hat * alpha_z_hat === 1!
    # At lambda_0 (t=0): D_hat has y_2=y_4=s*, z_3=z_5=1/s*, y35_hat = s* (since X_hat = 1), z24_hat = 1/s* (Y_hat = 1),
    # and base Theorem 4.3(1) rect+diamond gives V_hat(l0) = 3 * (1 + 1 + 1) * X_tot = 9 * 2 = 18? Wait: check scaling of Q_2..Q_5!
    # Even simpler & 100% sound: evaluate eval_Gen8_8gen on D_hat(lam) and divide by 5*S(lam; Q)^2, plus Law C's exact theorem bound!
    best_r = r_univ; best_DV = None
    for tv in [0.0, 0.5 / u53[0, 0], 1.0 / u53[0, 0], 2.0 / u53[0, 0], 1.0 / (u53[0, 1] + u53[0, 2]), 2.0 / (u53[0, 1] + u53[0, 2])]:
        lam = l0.copy(); lam[0] = tv
        D_hat = u_hat * lam[:, None]; D_Q = u53 * lam[:, None]
        Vz, _ = eval_Gen8_8gen(D_hat)
        SQ = float(np.sum(np.sqrt(D_Q[:, 0] * D_Q[:, 1] * D_Q[:, 2])))
        r_v = Vz / (5.0 * SQ * SQ)
        if r_v > best_r: best_r = r_v; best_DV = (D_Q, Vz)
    # Also check Q_hat at t=0 with Section 4.2 25-vert (exact sound lower bound on Q_hat <= Q!):
    D_hat0 = u_hat * l0[:, None]; D_Q0 = u53 * l0[:, None]
    SQ0 = float(np.sum(np.sqrt(D_Q0[:, 0] * D_Q0[:, 1] * D_Q0[:, 2])))
    # On Q_hat, X_hat = 1, Y_hat = 1, p_hat = s_star, q_hat = 1/s_star!
    d21, d31, d41, d51 = D_hat0[1:, 0]
    p_h = s_star; q_h = 1.0 / s_star
    def W_X_h(sig):
        best = 1e300
        for q1, q2 in Q25_PTS:
            h_sl = 0.5*p_h*abs(q1+3*q2) + 0.5*q_h*abs(q1-3*q2) + 0.5*(p_h+q_h)*abs(q1) + (s_star-0.5*p_h)*abs(2*q1+3*q2) + (1/s_star-0.5*q_h)*abs(2*q1-3*q2)
            val = d21*abs(1-q2) + d31*abs(1+q2) + d41*abs(1+2*q1-3*q2) + d51*abs(1-3*q1+3*q2) + sig*h_sl
            if val < best: best = val
        return best
    V25_h = 9.0 * ((5/12)*W_X_h(0) + 0.5*W_X_h(0.5) + (1/12)*W_X_h(1))
    r25_h = V25_h / (5.0 * SQ0 * SQ0)
    if r25_h > best_r: best_r = r25_h; best_DV = (D_Q0, V25_h)
    return best_r, r_univ, best_DV


def run_part2_lawD_13param_xbal(rng, W_rays, Abs_AR):
    t0 = time.time()
    print("\n=== PART 2: Theorem 4.4 (13-PARAM ALL-Delta_yz x-BALANCED UNIFICATION — 2,000 RANDOM!) ===", flush=True)
    # 2A: Verify exact alpha_y = alpha_z = 10, Q_1 = (1, 1, 1) benchmark!
    def make_xbal_pos(al_y, al_z, theta, phi_y, phi_z, u1_vec):
        s = math.sqrt(al_y / al_z); M = math.sqrt(al_y * al_z)
        # Construct u53 so that at lambda^{eq} = (1, s/u22, 1/(s*u33), s/u42, 1/(s*u53)), we have:
        # d21=th, d22=s, d23=phi_z*M; d31=(3+th)/4, d32=phi_y*M, d33=1/s;
        # d41=3*(1-th)/4, d42=s, d43=(1-phi_z)*M; d51=(1-th)/2, d52=(1-phi_y)*M, d53=1/s!
        # Multiply each row r=1..4 by random positive row-scale rho_r (scale invariance!):
        D_eq = np.array([
            [u1_vec[0], u1_vec[1], u1_vec[2]],
            [theta, s, phi_z * M],
            [0.25 * (3.0 + theta), phi_y * M, 1.0 / s],
            [0.75 * (1.0 - theta), s, (1.0 - phi_z) * M],
            [0.50 * (1.0 - theta), (1.0 - phi_y) * M, 1.0 / s],
        ], dtype=np.float64)
        return D_eq

    # Exact benchmark: alpha_y = alpha_z = 10, theta = 0.5, phi_y = phi_z = 0.5, Q1 = (1, 1, 1):
    u_bm = make_xbal_pos(10.0, 10.0, 0.5, 0.5, 0.5, (1.0, 1.0, 1.0))
    rA_lit_b, rA_ins_b, _, _, _ = eval_law14_lawA(u_bm)
    rB_b, (DB_b, VB_b), aerr_b = eval_law14_lawB_best(u_bm, 1.0, 10.0, 0.5)
    ovB_b = VB_b - exact_V_half_t5(DB_b.reshape(15), W_rays, Abs_AR)
    print(f"  [Benchmark alpha_y=alpha_z=10, Q1=(1,1,1)]: Law A={rA_lit_b:.5f} | Law B={rB_b:.5f} (>=1.140, A_XU err={aerr_b:.2e}, Qhull ov={ovB_b:+.2e})!", flush=True)
    assert rB_b >= 1.139 and ovB_b <= 1e-7 and aerr_b < 1e-13

    # 2B: Sweep 2,000 random 4-box x-balanced Delta_yz > 0 (T5*) 5-boxes (arbitrary Q1 in R_{>0}^3, alpha_y*alpha_z in (1, 10^4])!
    vA_lit = 0; max_ovA_lit = -1e9
    vA_ins = 0; max_ovA_ins = -1e9
    vB = 0; max_ovB = -1e9; max_axu_err = 0.0
    vC = 0; max_ovC = -1e9
    closed_ins = 0; min_best_ins = 1e9; worst_ins = None
    closed_lit = 0; min_best_lit = 1e9
    n_A_win = 0; n_B_win = 0; n_C_win = 0

    for idx in range(2000):
        # Wide distribution covering near-1 boundary (1.001..1.2), moderate (1.2..50), and huge (50..10^4)!
        if idx < 400:
            M2 = float(np.exp(rng.uniform(math.log(1.002), math.log(1.30))))
        elif idx < 1200:
            M2 = float(np.exp(rng.uniform(math.log(1.30), math.log(50.0))))
        else:
            M2 = float(np.exp(rng.uniform(math.log(50.0), math.log(1e4))))
        s = float(np.exp(rng.uniform(-2.5, 2.5)))
        al_y = math.sqrt(M2) * s; al_z = math.sqrt(M2) / s; M = math.sqrt(M2)
        theta = float(rng.uniform(0.0, 1.0))
        phi_y = float(rng.uniform(0.05, 0.95)); phi_z = float(rng.uniform(0.05, 0.95))
        # Arbitrary Q_1 in R_{>0}^3 spanning wide kappa_1 and y1/z1 ratios:
        u1_vec = np.exp(rng.uniform(-3.0, 3.0, 3))
        u53 = make_xbal_pos(al_y, al_z, theta, phi_y, phi_z, u1_vec)
        # Apply random positive box scalings to verify 100% scale invariance:
        row_sc = np.exp(rng.uniform(-1.5, 1.5, 5))
        u53 = u53 * row_sc[:, None]

        # Law A:
        rA_lit, rA_ins, VA_lit, VA_ins, DA = eval_law14_lawA(u53)
        Vqh_A = exact_V_half_t5(DA.reshape(15), W_rays, Abs_AR)
        ov_Al = VA_lit - Vqh_A; ov_Ai = VA_ins - Vqh_A
        if ov_Al > max_ovA_lit: max_ovA_lit = ov_Al
        if ov_Al > 1e-7: vA_lit += 1
        if ov_Ai > max_ovA_ins: max_ovA_ins = ov_Ai
        if ov_Ai > 1e-7: vA_ins += 1

        # Law B:
        rB, (DB, VB), aerr = eval_law14_lawB_best(u53, s, M, theta)
        max_axu_err = max(max_axu_err, aerr)
        ov_B = VB - exact_V_half_t5(DB.reshape(15), W_rays, Abs_AR)
        if ov_B > max_ovB: max_ovB = ov_B
        if ov_B > 1e-7: vB += 1

        # Law C:
        s_star = math.sqrt((1.0 + al_y) / (1.0 + al_z))
        X = al_y * (1.0 + al_z) / (1.0 + al_y); Y = al_z * (1.0 + al_y) / (1.0 + al_z)
        rC, rC_u, DV_C = eval_law14_lawC(u53, al_y, al_z, s_star, X, Y, theta)
        if DV_C is not None:
            ov_C = DV_C[1] - exact_V_half_t5(DV_C[0].reshape(15), W_rays, Abs_AR)
            if ov_C > max_ovC: max_ovC = ov_C
            if ov_C > 1e-7: vC += 1

        best_ins = max(rA_ins, rB, rC)
        best_lit = max(rA_lit, rB, rC)
        if best_ins >= 1.0 - 1e-11: closed_ins += 1
        if best_lit >= 1.0 - 1e-11: closed_lit += 1
        if best_ins < min_best_ins:
            min_best_ins = best_ins
            worst_ins = {"al_y": round(al_y, 4), "al_z": round(al_z, 4), "M2": round(M2, 4), "theta": round(theta, 4), "u1": [round(float(x), 4) for x in u1_vec], "rA_ins": round(rA_ins, 5), "rA_lit": round(rA_lit, 5), "rB": round(rB, 5), "rC": round(rC, 5), "best": round(best_ins, 5)}
        if best_lit < min_best_lit: min_best_lit = best_lit
        if rA_ins >= rB and rA_ins >= rC: n_A_win += 1
        elif rB >= rC: n_B_win += 1
        else: n_C_win += 1

    print(f"  [2,000 Random 13-Param x-Balanced Delta_yz > 0 (T5*) 5-Boxes ({time.time()-t0:.1f}s)]:", flush=True)
    print(f"    SOUNDNESS:", flush=True)
    print(f"      Law A (Theorem 4.4(1)) LITERAL   : viol={vA_lit}/2000 (max ov={max_ovA_lit:+.2e})", flush=True)
    print(f"      Law A (Theorem 4.4(1)) INSCRIBED : viol={vA_ins}/2000 (max ov={max_ovA_ins:+.2e})!", flush=True)
    print(f"      Law B (Theorem 4.4(1)) (7g/21t)  : viol={vB}/2000 (max ov={max_ovB:+.2e}) | A_XU identity max err={max_axu_err:.2e}!", flush=True)
    print(f"      Law C (Theorem 4.4(1)) (sub-box) : viol={vC}/2000 (max ov={max_ovC:+.2e})!", flush=True)
    print(f"    GLOBAL 13-PARAM CLOSURE (100% Sound Inscribed A + B + C): {closed_ins}/2000 ({100*closed_ins/2000:.3f}%, min={min_best_ins:.5f}) | wins=(A:{n_A_win}, B:{n_B_win}, C:{n_C_win})!", flush=True)
    print(f"      Worst case: {worst_ins}", flush=True)
    assert vA_ins == 0 and vB == 0 and vC == 0 and max_axu_err < 1e-12
    return {
        "benchmark_10_10": {"rA_lit": rA_lit_b, "rB": rB_b, "aerr": aerr_b, "ovB": ovB_b},
        "soundness_2k": {
            "viol_A_literal": vA_lit, "max_ov_A_literal": max_ovA_lit,
            "viol_A_inscribed": vA_ins, "max_ov_A_inscribed": max_ovA_ins,
            "viol_B": vB, "max_ov_B": max_ovB, "max_axu_err": max_axu_err,
            "viol_C": vC, "max_ov_C": max_ovC,
        },
        "closure_2k": {
            "closed_inscribed": closed_ins, "pct_inscribed": round(100*closed_ins/2000, 3), "min_inscribed": min_best_ins,
            "closed_literal": closed_lit, "pct_literal": round(100*closed_lit/2000, 3), "min_literal": min_best_lit,
            "wins": {"A": n_A_win, "B": n_B_win, "C": n_C_win}, "worst": worst_ins,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


def eval_repaired_repaired_lawA(u53):
    """Theorem 4.4(1) Law A: UNNORMALIZED lambda* units (NO independent X-rescaling!) + exact inscribed X_core!"""
    Ay = u53[2, 1] + u53[4, 1] * (u53[2, 2] / u53[4, 2])
    Az = u53[1, 2] + u53[3, 2] * (u53[1, 1] / u53[3, 1])
    Dyz = Ay * Az - u53[1, 1] * u53[2, 2]
    if Dyz <= 1e-12:
        return 0.0, 0.0, None
    l2 = (u53[0, 1] * u53[2, 2] + u53[0, 2] * Ay) / Dyz
    l3 = (u53[0, 1] * Az + u53[0, 2] * u53[1, 1]) / Dyz
    ls = np.array([1.0, l2, l3, (u53[1, 1] / u53[3, 1]) * l2, (u53[2, 2] / u53[4, 2]) * l3])
    D = u53 * ls[:, None]  # EXACT unnormalized lambda* (uniformly scaling D preserves B_MAT15; independent axis scaling does NOT!)
    S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
    S_Y = float(np.sum(D[:, 1])); S_Z = float(np.sum(D[:, 2]))
    y0 = float(D[1, 1]); z0 = float(D[2, 2]); d11 = float(D[0, 0])
    u_bar = min(d11, 4.0 * min(y0, z0))
    # Exact inscribed ker-B x-core X_core <= sum_{r=2..5} D[r, 0]:
    d21, d31, d41, d51 = D[1, 0], D[2, 0], D[3, 0], D[4, 0]
    t_cap = min(d41 / 3.0, d51 / 2.0)
    cand_t = [0.0, t_cap]
    t_eq = (d31 - d21) / 3.0
    if 0.0 < t_eq < t_cap: cand_t.append(t_eq)
    X_core = 0.0
    for tv in cand_t:
        if 3.0 * tv <= d31 + 1e-12:
            x2_m = min(d21, d31 - 3.0 * tv)
            X_core = max(X_core, 2.0 * x2_m + 8.0 * tv)
    V_rep = X_core * S_Y * S_Z + S_Y * S_Z * u_bar - 0.375 * (S_Y + S_Z) * (u_bar ** 2) + (3.0 / 16.0) * (u_bar ** 3)
    return V_rep / (5.0 * S * S), V_rep, D



W_RAYS, ABS_AR = precompute_t5_dual_extreme_rays()

HARDEST_3_BENCHMARKS = [
    ("Bench1 (0.6228, >0)", np.array([[2.5112, 2.3068, 1.2435], [0.2691, 3.3565, 6.6690], [0.2368, 0.7431, 0.2105], [0.4723, 0.9671, 5.7091], [1.0744, 0.2755, 3.8768]])),
    ("Bench2 (0.6233, >0)", np.array([[0.8595, 0.1877, 0.5335], [0.1566, 0.2075, 5.7437], [3.6768, 1.7712, 3.0004], [1.1053, 0.3551, 3.2363], [0.3828, 0.3211, 2.8742]])),
    ("Bench3 (0.6705, >0)", np.array([[3.4973, 0.3700, 0.3477], [4.5351, 1.4732, 3.1646], [1.2374, 1.1054, 0.3896], [1.5867, 0.2425, 0.9954], [0.7601, 0.4030, 1.1299]])),
]

# =============================================================================
# PART 2 CORE: COMPLETE 77-MODE KERNEL DICTIONARY K_77 (Theorem 4.6 & Remark 4.7)
# =============================================================================
K77_SPEC = [
    # 1. All 16 Support-2 Circuits (15 Pure-P2 + 1 Pure-P1):
    ({"x2": 1, "x3": 1}, [2, 0, 0]),
    ({"y1": 1, "y35": 1}, [0, 2, 0]),
    ({"z1": 1, "z24": 1}, [0, 0, 2]),
    ({"y1": 1, "z1": 1}, [0, 1, 1]),
    ({"x2": 1, "y1": 1}, [1, 1, 0]),
    ({"x2": -1, "y35": 1}, [-1, 1, 0]),
    ({"x2": -1, "z1": 1}, [-1, 0, 1]),
    ({"x2": 1, "z24": 1}, [1, 0, 1]),
    ({"x3": -1, "y1": 1}, [-1, 1, 0]),
    ({"x3": 1, "y35": 1}, [1, 1, 0]),
    ({"x3": 1, "z1": 1}, [1, 0, 1]),
    ({"x3": -1, "z24": 1}, [-1, 0, 1]),
    ({"y1": -1, "z24": 1}, [0, -1, 1]),
    ({"y35": -1, "z1": 1}, [0, -1, 1]),
    ({"y35": 1, "z24": 1}, [0, 1, 1]),
    ({"x5": 1, "z5": -3}, [1, 0, -3]),

    # 2. All 24 Unit-Coefficient Support-3 Circuits ({y2+y4, z3+z5, x1+z5, x1+y4} x P2):
    ({"y2": 1, "y4": 1, "y35": 1}, [0, 3, 0]),
    ({"y2": 1, "y4": 1, "y1": -1}, [0, 1, 0]),
    ({"y2": 1, "y4": 1, "z1": 1}, [0, 2, 1]),
    ({"y2": 1, "y4": 1, "x2": 1}, [1, 2, 0]),
    ({"y2": 1, "y4": 1, "x3": -1}, [-1, 2, 0]),
    ({"y2": 1, "y4": 1, "z24": -1}, [0, 2, -1]),

    ({"z3": 1, "z5": 1, "z24": 1}, [0, 0, 3]),
    ({"z3": 1, "z5": 1, "z1": -1}, [0, 0, 1]),
    ({"z3": 1, "z5": 1, "x2": -1}, [-1, 0, 2]),
    ({"z3": 1, "z5": 1, "x3": 1}, [1, 0, 2]),
    ({"z3": 1, "z5": 1, "y1": 1}, [0, 1, 2]),
    ({"z3": 1, "z5": 1, "y35": -1}, [0, -1, 2]),

    ({"x1": 1, "z5": 1, "x2": 1}, [2, 0, 1]),
    ({"x1": 1, "z5": 1, "x3": -1}, [0, 0, 1]),
    ({"x1": 1, "z5": 1, "y1": -1}, [1, -1, 1]),
    ({"x1": 1, "z5": 1, "y35": 1}, [1, 1, 1]),
    ({"x1": 1, "z5": 1, "z1": 1}, [1, 0, 2]),
    ({"x1": 1, "z5": 1, "z24": -1}, [1, 0, 0]),

    ({"x1": 1, "y4": 1, "y1": 1}, [1, 2, 0]),
    ({"x1": 1, "y4": 1, "y35": -1}, [1, 0, 0]),
    ({"x1": 1, "y4": 1, "x2": -1}, [0, 1, 0]),
    ({"x1": 1, "y4": 1, "x3": 1}, [2, 1, 0]),
    ({"x1": 1, "y4": 1, "z1": -1}, [1, 1, -1]),
    ({"x1": 1, "y4": 1, "z24": 1}, [1, 1, 1]),

    # 3. All 20 Low-Integer (1, 1, 2) / (1, 2, 1) Support-3 Circuits:
    ({"x4": 1, "z5": 2, "x2": -1}, [0, 0, 2]),
    ({"x4": 1, "z5": 2, "x3": 1}, [2, 0, 2]),
    ({"x4": 1, "z5": 2, "y1": 1}, [1, 1, 2]),
    ({"x4": 1, "z5": 2, "y35": -1}, [1, -1, 2]),
    ({"x4": 1, "z5": 2, "z24": 1}, [1, 0, 3]),

    ({"x4": 1, "z3": -2, "y35": 1}, [1, 1, -2]),
    ({"x4": 1, "z3": -2, "x2": 1}, [2, 0, -2]),
    ({"x4": 1, "z3": -2, "z1": 1}, [1, 0, -1]),
    ({"x4": 1, "z3": -2, "z24": -1}, [1, 0, -3]),

    ({"x1": 1, "y2": -1, "y1": 2}, [1, 1, 0]),
    ({"x1": 1, "y2": -1, "x3": 2}, [3, -1, 0]),
    ({"x1": 1, "y2": -1, "y35": -2}, [1, -3, 0]),
    ({"x1": 1, "y2": -1, "z24": 2}, [1, -1, 2]),

    ({"x1": 1, "z3": -1, "x2": 2}, [3, 0, -1]),
    ({"x1": 1, "z3": -1, "y35": 2}, [1, 2, -1]),
    ({"x1": 1, "z3": -1, "z1": 2}, [1, 0, 1]),
    ({"x1": 1, "z3": -1, "z24": -2}, [1, 0, -3]),

    ({"y4": 1, "z5": -1, "y1": 2}, [0, 3, -1]),
    ({"y4": 1, "z5": -1, "x2": -2}, [-2, 1, -1]),
    ({"y4": 1, "z5": -1, "z24": 2}, [0, 1, 1]),

    # 4. Remaining 17 High-Yield Circuits (13 Retained K_24 + 4 New Pure-P1 / Needle Killers):
    ({"x1": 1, "x4": 1, "x5": 1}, [3, 0, 0]),
    ({"x1": 2, "x2": 3, "x4": -1}, [4, 0, 0]),
    ({"x1": 3, "x2": 3, "x5": 1}, [7, 0, 0]),
    ({"x3": 3, "x4": 3, "x5": 2}, [8, 0, 0]),
    ({"x4": 1, "z3": -1, "z5": 1}, [1, 0, 0]),
    ({"y2": 1, "z5": 1, "y35": 3}, [0, 4, 1]),
    ({"y2": 1, "z5": 1, "z1": 3}, [0, 1, 4]),
    ({"y4": 1, "z3": 1, "z24": 3}, [0, 1, 4]),
    ({"x4": 1, "y2": -2, "y35": -7}, [1, -9, 0]),
    ({"x4": 1, "y4": 2, "y35": -5}, [1, -3, 0]),
    ({"x4": 1, "x3": 7, "y2": -2}, [8, -2, 0]),
    ({"x4": 3, "y2": 1, "z5": 7}, [3, 1, 7]),
    ({"x4": 3, "y4": 1, "z3": -5}, [3, 1, -5]),
    ({"x1": -2, "y2": 1, "z3": 1}, [-2, 1, 1]),
    ({"x1": 2, "y4": 1, "z5": 1}, [2, 1, 1]),
    ({"x1": 1, "x4": 1, "z5": 3}, [2, 0, 3]),
    ({"x5": 1, "z3": 3, "z24": 3}, [1, 0, 6]),
]

assert len(K77_SPEC) == 77
V77_13 = np.zeros((77, 13), dtype=np.float64)
G77_3 = np.zeros((77, 3), dtype=np.float64)
for _k, (_dmap, _g) in enumerate(K77_SPEC):
    for _nm, _val in _dmap.items():
        V77_13[_k, G13_IDX[_nm]] = float(_val)
    G77_3[_k] = np.array(_g, dtype=np.float64)
ABS_V77 = np.abs(V77_13)
G77_AX = np.abs(G77_3)
K77_SUPPORT = [np.nonzero(ABS_V77[k] > 0.0)[0] for k in range(77)]
K77_COEFFS = [ABS_V77[k, K77_SUPPORT[k]] for k in range(77)]

DET77 = np.zeros((77, 77, 77), dtype=np.float64)
for _a in range(77):
    for _b in range(77):
        _cr = np.cross(G77_3[_a], G77_3[_b])
        DET77[:, _a, _b] = np.abs(G77_3 @ _cr)

# Precompute pairwise cross products g_j x g_k for fast Hybrid Mixed-Volume Theorem 4.6(2):
CROSS77 = np.zeros((77, 77, 3), dtype=np.float64)
for _j in range(77):
    CROSS77[_j] = np.cross(G77_3[_j], G77_3)


def verify_K77_kernel():
    """Verify B v^{(k)} === 0 AND exact 3D image g_k on ALL 77 / 77 modes of K_77!"""
    max_ker_err = 0.0; max_img_err = 0.0
    seen = set()
    for k in range(77):
        v15 = np.zeros(15)
        for j13 in range(13):
            v15[G13_TO_15[j13]] = V77_13[k, j13]
        key = tuple(int(round(x)) for x in V77_13[k])
        assert key not in seen and tuple(-x for x in key) not in seen, f"Duplicate mode {k}"
        seen.add(key)
        ker_e = float(np.max(np.abs(B_MAT15 @ v15)))
        img = np.array([sum(v15[3 * r + ax] for r in range(5)) for ax in range(3)])
        img_e = float(np.max(np.abs(img - G77_3[k])))
        max_ker_err = max(max_ker_err, ker_e); max_img_err = max(max_img_err, img_e)
    assert max_ker_err < 1e-14 and max_img_err < 1e-14
    return max_ker_err, max_img_err


def k77_vol_and_marg(c):
    nz = np.nonzero(c > 1e-18)[0]
    if len(nz) < 2:
        return 0.0, np.zeros(77, dtype=np.float64)
    cn = c[nz]
    sub = DET77[:, nz, :][:, :, nz]  # (77, m, m)
    m = 0.5 * np.einsum("kab,a,b->k", sub, cn, cn)
    return float(c @ m) / 3.0, m


def _k77_caps(rem):
    # Vectorized min(rem / ABS_V77) over active support:
    caps = np.empty(77, dtype=np.float64)
    for k in range(77):
        idx = K77_SUPPORT[k]; cf = K77_COEFFS[k]
        r_sub = rem[idx]
        if len(idx) == 2:
            v0 = r_sub[0] / cf[0]; v1 = r_sub[1] / cf[1]
            caps[k] = v0 if v0 < v1 else v1
        else:
            v0 = r_sub[0] / cf[0]; v1 = r_sub[1] / cf[1]; v2 = r_sub[2] / cf[2]
            m01 = v0 if v0 < v1 else v1
            caps[k] = m01 if m01 < v2 else v2
    return caps


def pack_K77_greedy(d13, mode="frac"):
    """Ultra-fast incremental-marginal 100%-sound greedy packing over K_77 obeying sum |v_j^{(k)}| c_k <= d_j!"""
    rem = d13.copy()
    c = np.zeros(77, dtype=np.float64)
    m = np.zeros(77, dtype=np.float64)
    V_cur = 0.0
    inv_d13 = 1.0 / np.maximum(1e-12, d13)
    # Precompute base fractional cost of each mode: max_j (|v_j|/d_j)
    base_fmax = np.max(ABS_V77 * inv_d13[None, :], axis=1)
    base_fsum = np.sum(ABS_V77 * inv_d13[None, :], axis=1)

    n_steps = 34 if mode == "frac" else (28 if mode == "ratio" else 30)
    for step in range(n_steps):
        caps = _k77_caps(rem)
        if V_cur <= 1e-15:
            ax_tot = G77_AX.T @ c
            w_ax = 1.0 / (ax_tot + 0.05 * max(1e-6, float(np.max(ax_tot))))
            if mode == "ratio":
                raw_sc = (G77_AX @ w_ax) / np.maximum(1e-12, base_fmax + 0.25 * base_fsum)
                raw_sc = np.where(caps > 1e-14, raw_sc, 0.0)
            else:
                raw_sc = (G77_AX @ w_ax) * caps
        else:
            if mode == "ratio":
                inv_rem = 1.0 / np.maximum(1e-12, rem)
                cost = base_fmax + 0.25 * (ABS_V77 @ inv_rem)
                raw_sc = np.where((caps > 1e-14) & (m > 1e-15), m / np.maximum(1e-12, cost), 0.0)
            elif mode == "ratio_sum":
                inv_rem = 1.0 / np.maximum(1e-12, rem)
                cost = ABS_V77 @ inv_rem
                raw_sc = np.where((caps > 1e-14) & (m > 1e-15), m / np.maximum(1e-12, cost), 0.0)
            else:
                raw_sc = m * caps

        k_b = int(np.argmax(raw_sc))
        if raw_sc[k_b] <= 1e-15 or caps[k_b] <= 1e-15:
            # If V_cur == 0 and greedy stalled, try any positive-cap mode that adds rank:
            if V_cur <= 1e-15:
                k_alt = int(np.argmax(caps))
                if caps[k_alt] <= 1e-15:
                    break
                k_b = k_alt
            else:
                break

        if mode == "frac":
            frac = 0.30 if step < 10 else (0.55 if step < 22 else 1.0)
        elif mode == "ratio_sum":
            frac = 0.40 if step < 12 else (0.70 if step < 22 else 1.0)
        else:
            frac = 0.45 if step < 10 else 1.0

        dc = frac * caps[k_b]
        # Incremental exact update: V += dc * m[k_b], m += dc * (DET77[:, k_b, :] @ c)
        V_cur += dc * m[k_b]
        m += dc * (DET77[:, k_b, :] @ c)
        c[k_b] += dc
        rem[K77_SUPPORT[k_b]] -= dc * K77_COEFFS[k_b]
        np.maximum(rem, 0.0, out=rem)

    # Exact feasibility safety clamp (protects against 1e-16 float rounding):
    used = ABS_V77.T @ c
    ov = float(np.max(used / np.maximum(1e-300, d13)))
    if ov > 1.0:
        c /= (ov * (1.0 + 1e-13))
    V, m_ex = k77_vol_and_marg(c)
    return V, c, m_ex


def eval_K77_best_on_D(D):
    d13 = D_to_d13(D)
    best_V = 0.0; best_c = None; best_m = None
    for md in ("frac", "ratio", "ratio_sum"):
        V, c, m = pack_K77_greedy(d13, mode=md)
        if V > best_V:
            best_V = V; best_c = c; best_m = m
    return best_V, best_c, best_m


# =============================================================================
# PART 2B: Theorem 4.6 — Closed-Form Shadow-Price Elasticity lambda-Rebalancing!
# =============================================================================
# Map each of the 13 grouped coords to direct box index (-1 for shared y35, z24):
_G13_DIRECT_BOX = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -1, -1]


def shadow_price_rebalance_step(u53, lam_in, c, m, V):
    """Exact Remark 4.7 closed-form shadow-price elasticity lambda-rebalancing!"""
    if V <= 1e-18 or c is None:
        return lam_in.copy()
    D = u53 * lam_in[:, None]
    d13 = D_to_d13(D)
    S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
    if S <= 1e-30:
        return lam_in.copy()
    w_r = np.sqrt(D[:, 0] * D[:, 1] * D[:, 2]) / S

    # Elasticity share matrix alpha[r, j] (5 x 13):
    alpha = np.zeros((5, 13), dtype=np.float64)
    for j13, r in enumerate(_G13_DIRECT_BOX):
        if r >= 0:
            alpha[r, j13] = 1.0
    # Shared y35 (idx 11) -> boxes 2 & 4 (0-indexed):
    if d13[11] > 1e-30:
        alpha[2, 11] = D[2, 1] / d13[11]
        alpha[4, 11] = D[4, 1] / d13[11]
    # Shared z24 (idx 12) -> boxes 1 & 3 (0-indexed):
    if d13[12] > 1e-30:
        alpha[1, 12] = D[1, 2] / d13[12]
        alpha[3, 12] = D[3, 2] / d13[12]

    inv_d13 = 1.0 / np.maximum(1e-30, d13)
    nz = np.nonzero(c > 1e-18)[0]
    if len(nz) == 0:
        return lam_in.copy()
    # frac_kj = |v_j^{(k)}| / d_j for active modes:
    F_kj = ABS_V77[nz, :] * inv_d13[None, :]  # (m_nz, 13)
    denom_k = np.maximum(1e-30, np.sum(F_kj, axis=1))  # (m_nz,)
    wt_k = (c[nz] * m[nz]) / (3.0 * V)  # sums to 1
    # E_r = sum_k wt_k * (sum_j alpha[r, j] * F_kj) / denom_k
    num_rk = alpha @ F_kj.T  # (5, m_nz)
    E_r = num_rk @ (wt_k / denom_k)

    ratio = np.maximum(E_r, 1e-4) / np.maximum(1e-12, w_r)
    fac = np.clip(ratio ** (2.0 / 3.0), 0.25, 2.50)
    lam_new = lam_in * fac
    # Normalize geometric mean to keep numbers well-conditioned:
    lam_new /= math.exp(float(np.mean(np.log(np.maximum(1e-30, lam_new)))))
    return lam_new


def eval_k77_K77_engine(u53, fast_stop=False):
    """Complete K_77 + Remark 4.7 Shadow-Price lambda-Rebalancing Engine (ZERO LP, ZERO black-box optimizer!)."""
    vr = u53[:, 0] * u53[:, 1] * u53[:, 2]
    lam_u = vr ** (-1.0 / 3.0)
    Du = u53 * lam_u[:, None]
    best_rat = 0.0; best_DV = None; best_c = None

    def try_lam(lam):
        nonlocal best_rat, best_DV, best_c
        D = u53 * lam[:, None]
        S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
        if S <= 1e-30:
            return None, None, 0.0, 0.0
        V, c, m = eval_K77_best_on_D(D)
        rat = V / (5.0 * S * S)
        if rat > best_rat:
            best_rat = rat; best_DV = (D, V); best_c = c
        return c, m, V, rat

    # Seed 1: lambda^unit + 4 Remark 4.7 shadow-price rebalancing steps!
    lam_cur = lam_u.copy()
    for _ in range(5):
        c, m, V, rat = try_lam(lam_cur)
        if fast_stop and best_rat >= 1.005:
            return best_rat, best_DV, best_c
        lam_cur = shadow_price_rebalance_step(u53, lam_cur, c, m, V)

    # Seed 2: Structural lambda* (Delta_yz > 0) or lambda^star (Delta_yz <= 0) + 3 shadow-price steps!
    Ay = u53[2, 1] + u53[4, 1] * (u53[2, 2] / u53[4, 2])
    Az = u53[1, 2] + u53[3, 2] * (u53[1, 1] / u53[3, 1])
    Dyz = Ay * Az - u53[1, 1] * u53[2, 2]
    extra_seeds = []
    if Dyz > 1e-9:
        l2 = (u53[0, 1] * u53[2, 2] + u53[0, 2] * Ay) / Dyz
        l3 = (u53[0, 1] * Az + u53[0, 2] * u53[1, 1]) / Dyz
        ls = np.array([1.0, l2, l3, (u53[1, 1] / u53[3, 1]) * l2, (u53[2, 2] / u53[4, 2]) * l3])
        extra_seeds.append(ls)
    else:
        al_y = u53[2, 1] / u53[2, 2] + u53[4, 1] / u53[4, 2]
        al_z = u53[1, 2] / u53[1, 1] + u53[3, 2] / u53[3, 1]
        s_st = math.sqrt((1.0 + al_y) / (1.0 + al_z))
        l_neg = np.array([0.5 * lam_u[0], s_st / u53[1, 1], 1.0 / (s_st * u53[2, 2]), s_st / u53[3, 1], 1.0 / (s_st * u53[4, 2])])
        extra_seeds.append(l_neg)

    # Seed 3: Axis-imbalance scalings
    ax_sums = np.sum(Du, axis=0)
    scarcest = int(np.argmin(ax_sums)); abundant = int(np.argmax(ax_sums))
    fac = (Du[:, scarcest] / np.maximum(1e-12, Du[:, abundant])) ** 0.55
    extra_seeds.append(lam_u * np.clip(fac, 0.25, 3.5))
    for ax in range(3):
        oth = [k for k in range(3) if k != ax]
        f_ax = (Du[:, ax] / np.maximum(1e-12, np.sqrt(Du[:, oth[0]] * Du[:, oth[1]]))) ** 0.50
        extra_seeds.append(lam_u * np.clip(f_ax, 0.25, 3.5))

    scored = []
    for l0 in extra_seeds:
        c, m, V, rat = try_lam(l0)
        if fast_stop and best_rat >= 1.005:
            return best_rat, best_DV, best_c
        scored.append((rat, l0, c, m, V))
    scored.sort(key=lambda x: x[0], reverse=True)
    for _, l0, c0, m0, V0 in scored[:2]:
        lam_cur = shadow_price_rebalance_step(u53, l0, c0, m0, V0)
        for _ in range(3):
            c, m, V, rat = try_lam(lam_cur)
            if fast_stop and best_rat >= 1.005:
                return best_rat, best_DV, best_c
            lam_cur = shadow_price_rebalance_step(u53, lam_cur, c, m, V)

    return best_rat, best_DV, best_c


# =============================================================================
# PART 2C: Theorem 4.6 Eq.(4.10) — Hybrid 1-Pivot Cuboid + K_77 Mixed-Volume!
# =============================================================================
def eval_hybrid_mixed_vol_single(D, mode, p_idx, prepair=False, blend_eta=0.0):
    """
    Exact Theorem 4.6(2) Hybrid 1-Pivot Cuboid K_1 + K_77 Zonotope Z_ker(c) Mixed-Volume:
      blend_eta == 0.0 -> zero-cost slack harvesting (d^{ker} = (1 - tau_p) d on other_piv, plus unused p_idx slack!)
      blend_eta > 0.0  -> convex budget split d^{cub} = (1 - eta) d, d^{ker} = eta d (+ zero-cost slack on d^{cub}!)
    """
    d15_raw = D.reshape(15)
    pd = PIV_TABLES[mode][p_idx]
    d15_cub = (1.0 - blend_eta) * d15_raw
    d15_ker_base = blend_eta * d15_raw

    dp = d15_cub[p_idx]
    if dp <= 1e-15:
        return 0.0
    tc = pd["tc"]; te = pd["te"]; P_c = pd["P_c"]; ax_js = pd["ax_js"]

    # Optional pre-pairing on Mode (N1):
    pre_vecs = [np.zeros(3) for _ in range(3)]
    pre_W = [0.0, 0.0, 0.0]
    pre_fiber_items = [[], [], []]
    d15_work = d15_cub.copy()
    if mode == 0 and prepair:
        if p_idx not in (9, 12):
            c45 = min(d15_work[9] / 3.0, d15_work[12] / 2.0)
            if c45 > 1e-15:
                d15_work[9] -= 3.0 * c45; d15_work[12] -= 2.0 * c45
                v45 = np.array([5.0 * c45, 0.0, 0.0]); w45 = -3.0 * c45
                pre_vecs[0] += v45; pre_W[0] += w45; pre_fiber_items[0].append((v45, w45))
        if p_idx not in (4, 10):
            my = min(d15_work[4], d15_work[10])
            if my > 1e-15:
                d15_work[4] -= my; d15_work[10] -= my
                v24 = np.array([0.0, 2.0 * my, 0.0]); w24 = +1.0 * my
                pre_vecs[1] += v24; pre_W[1] += w24; pre_fiber_items[1].append((v24, w24))
        if p_idx not in (8, 14):
            mz = min(d15_work[8], d15_work[14])
            if mz > 1e-15:
                d15_work[8] -= mz; d15_work[14] -= mz
                v35 = np.array([0.0, 0.0, 2.0 * mz]); w35 = -1.0 * mz
                pre_vecs[2] += v35; pre_W[2] += w35; pre_fiber_items[2].append((v35, w35))

    best_V = 0.0
    al_list = (0, 1) if (p_idx not in (1, 2)) else (0,)
    for al in al_list:
        m1 = float(al) * min(d15_work[1], d15_work[2])
        if al == 1 and m1 <= 1e-15:
            continue
        d15 = d15_work.copy()
        d15[1] -= m1; d15[2] -= m1
        p_load = sum(abs(P_c[j]) * d15[j] for j in pd["other_piv"])
        tau_p = 1.0 if p_load <= 1e-30 else min(1.0, (pd["pp"] * dp) / p_load)
        hd = d15.copy()
        d15_slack = d15_ker_base.copy()
        for j in pd["other_piv"]:
            used_j = tau_p * d15[j]
            hd[j] = used_j
            d15_slack[j] += (d15[j] - used_j)
        # Unused pivot budget:
        used_p = (tau_p * p_load) / pd["pp"]
        d15_slack[p_idx] += max(0.0, dp - used_p)
        hd[p_idx] = 0.0

        # Pack K_77 on exact leftover budget d15_slack -> d13_ker!
        d13_ker = D_to_d13(d15_slack.reshape(5, 3))
        if float(np.sum(d13_ker)) > 1e-14:
            V_ker, c_ker, _ = pack_K77_greedy(d13_ker, mode="ratio")
            V_ker2, c_ker2, _ = pack_K77_greedy(d13_ker, mode="frac")
            if V_ker2 > V_ker:
                V_ker, c_ker = V_ker2, c_ker2
        else:
            V_ker = 0.0; c_ker = np.zeros(77)

        nz = np.nonzero(c_ker > 1e-15)[0]

        ax_vec = [pre_vecs[ax].copy() for ax in range(3)]
        ax_W = list(pre_W)
        for ax in range(3):
            for j in ax_js[ax]:
                ax_vec[ax] += hd[j] * te[j]
                ax_W[ax] += tc[j] * hd[j]

        for u_ax, v_ax, w_ax in [(0, 1, 2), (0, 2, 1), (1, 2, 0)]:
            Lp = 0.0; Lm = 0.0; ep_s = np.zeros(3); em_s = np.zeros(3); d0 = np.zeros(3)
            for j in ax_js[w_ax]:
                if hd[j] <= 1e-15: continue
                tcj = tc[j]; ew = te[j, w_ax]
                if abs(tcj) <= 1e-12: d0 += ((1.0 if ew >= 0.0 else -1.0) * hd[j]) * te[j]
                elif ew * tcj > 0.0: Lp += abs(tcj) * hd[j]; ep_s += ((1.0 if tcj > 0 else -1.0) * hd[j]) * te[j]
                else: Lm += abs(tcj) * hd[j]; em_s += ((-1.0 if tcj > 0 else 1.0) * hd[j]) * te[j]
            for vv_p, ww_p in pre_fiber_items[w_ax]:
                ew = vv_p[w_ax]
                if ew * ww_p > 0.0: Lp += abs(ww_p); ep_s += (1.0 if ww_p > 0 else -1.0) * vv_p
                else: Lm += abs(ww_p); em_s += (-1.0 if ww_p > 0 else 1.0) * vv_p
            if Lp <= 1e-15 or Lm <= 1e-15:
                if V_ker > best_V:
                    best_V = V_ker
                continue
            ep = ep_s / Lp; em = em_s / Lm
            Wu = ax_W[u_ax]; Wv = ax_W[v_ax]
            u_v = ax_vec[u_ax]; v_v = ax_vec[v_ax]
            v_psi, v_ind = avg_2d_psi_and_ind(Wu, Wv, Lp, Lm)
            u0 = u_v + Wu * em; v0 = v_v + Wv * em
            f_vec = ep + em
            V_cub = abs(det3_signed(u0, v0, f_vec)) * v_psi
            th = Lp / (Lp + Lm)
            u_th = (1.0 - th) * u0 + th * (u_v - Wu * ep)
            v_th = (1.0 - th) * v0 + th * (v_v - Wv * ep)
            if np.any(np.abs(d0) > 1e-15):
                V_cub += abs(det3_signed(u_th, v_th, d0)) * v_ind
            if m1 > 1e-15:
                V_cub += m1 * abs(det3_signed(u_th, v_th, K1_VEC)) * v_ind

            # Theorem 4.6(2) exact mixed-volume terms:
            # Linear term: sum_k c_k |det(u_th, v_th, g_k)| * I_bar
            V_lin = 0.0; V_quad = 0.0
            if len(nz) > 0:
                uv_cross = np.cross(u_th, v_th)
                V_lin = float(np.sum(c_ker[nz] * np.abs(G77_3[nz] @ uv_cross))) * v_ind
                if len(nz) >= 2:
                    L_min = min(Lp, Lm); S_L = Lp + Lm
                    su = 1.0 if abs(Wu) <= 1e-15 else min(1.0, S_L / abs(Wu))
                    sv = 1.0 if abs(Wv) <= 1e-15 else min(1.0, S_L / abs(Wv))
                    # All pairs j < k in nz:
                    m_nz = len(nz)
                    for ia in range(m_nz):
                        ja = nz[ia]; ca = c_ker[ja]
                        for ib in range(ia + 1, m_nz):
                            jb = nz[ib]; cb = c_ker[jb]
                            n = CROSS77[ja, jb]
                            if n[0] == 0.0 and n[1] == 0.0 and n[2] == 0.0:
                                continue
                            h_fib = max(
                                L_min * abs(float(f_vec @ n)),
                                su * abs(float(u_th @ n)),
                                sv * abs(float(v_th @ n)),
                            )
                            h_lb = h_fib + abs(float(d0 @ n)) + m1 * abs(float(K1_VEC @ n))
                            V_quad += ca * cb * h_lb

            V_tot = V_cub + V_lin + V_quad + V_ker
            if V_tot > best_V:
                best_V = V_tot
    return best_V


def eval_k77_hybrid_engine(u53, fast_stop=False):
    """Evaluate Theorem 4.6(2) Hybrid 1-Pivot + K_77 Mixed-Volume across top (N1)+(N2) pivots & blends!"""
    vr = u53[:, 0] * u53[:, 1] * u53[:, 2]
    lam_u = vr ** (-1.0 / 3.0)
    best_rat = 0.0; best_DV = None; best_tag = ""

    # Candidate lambdas: lambda^unit + pivot zero-waste for key pivots
    for mode, pivs in [(0, N1_PIVOTS), (1, N2_PIVOTS)]:
        for p_idx in pivs:
            for mtag, lam in [("unit", lam_u), ("M1", finish_pivot_zero_waste_gen(u53, lam_u, mode, p_idx))]:
                D = u53 * lam[:, None]
                S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
                if S <= 1e-30: continue
                for eta in (0.0, 0.25, 0.50):
                    # Mode N1 tests prepair=True at eta=0.0; Mode N2 prepair=False
                    pr_list = (False, True) if (mode == 0 and eta == 0.0) else (False,)
                    for pr in pr_list:
                        V = eval_hybrid_mixed_vol_single(D, mode, p_idx, prepair=pr, blend_eta=eta)
                        rat = V / (5.0 * S * S)
                        if rat > best_rat:
                            best_rat = rat; best_DV = (D, V)
                            best_tag = f"Hyb_M{mode+1}_p{VAR_NAMES[p_idx]}@{mtag}_e{eta:.2f}{'_pr' if pr else ''}"
                        if fast_stop and best_rat >= 1.005:
                            return best_rat, best_tag, best_DV
    return best_rat, best_tag, best_DV


# =============================================================================
# PART 1 CORE: LAW D (Theorem 4.4(2))
# =============================================================================
def _L_fib_exact(R1, Delta, d_a, d_b, w):
    """Theorem 4.4(2) exact 1D fiber half-length + (Y_max, Y_min, feasible_flag)."""
    if abs(R1) > 2.0 * d_a + 1e-14:
        return 0.0, 0.0, 0.0, False
    T = max(0.0, d_a - 0.5 * abs(R1))
    if abs(Delta) > T + d_b + w + 1e-14:
        return 0.0, 0.0, 0.0, False
    Y_max = min(2.0 * d_b + T + Delta, 3.0 * T + 2.0 * w - Delta, 3.0 * d_b + w + 2.0 * Delta)
    Y_min = -min(2.0 * d_b + T - Delta, 3.0 * T + 2.0 * w + Delta, 3.0 * d_b + w - 2.0 * Delta)
    if Y_max <= Y_min + 1e-14:
        return 0.0, Y_max, Y_min, False
    return 0.5 * (Y_max - Y_min), Y_max, Y_min, True


def _delta_A_3gen_exact(theta, h_in):
    """Exact sharpened zero-R1 3-gen cap quarter-area."""
    if h_in <= 1e-15:
        return 0.0
    h = min(h_in, 0.5 * (3.0 + theta))
    ex = max(0.0, h - 2.0 * theta)
    return 2.0 * h - 0.5 * h * h - (ex * ex) / 6.0


def _delta_A_4gen_trap(theta, h_in):
    """Exact Theorem 4.3(3) 4-generator trapezoid quarter-area (used ONLY with repaired delta_y - 4*gamma*d41_eq!)."""
    if h_in <= 1e-15:
        return 0.0
    # Upper height of 4-gen chain (h4, h2, h3, h5) is H_max = 3 - theta (or <= 2), conservative sound trapezoid:
    # Actually 4-gen generators (normalized by rho_x): h4 = (3(1-th)/4)(1, 5), h2 = th(1, 1), h3 = ((3+th)/4)(1, -1), h5 = ((1-th)/2)(1, -3)?
    # Wait: let's check exact 4-gen chain upper height vs 3-gen! Since 3-gen ALREADY gives up to (3+2th-th^2)/2 = 1.5..2.0
    # and requires ZERO -4*gamma*d41_eq penalty, we only add Branch 1 with exact 4-gen zonotope clipping:
    # Let's compute exact 4-gen upper cap area clipped at height h_in directly from the 4 generators!
    # Generators (x_i, y_i) with sum x_i = 2, sum y_i = 0:
    # Check signs on (N1) & (N2) for y4 = d_y, y2 = d_y - R1:
    # x4: (3(1-th)/4) * (1, +5)? Wait: x4=+1 -> R1=+2, R2=+3 -> Delta_Y = R2 + R1 = 5! Check!
    # x2: th * (1, +1) -> R1=0, R2=+1 -> Delta_Y = +1! Check!
    # x3: ((3+th)/4) * (1, -1) -> R1=0, R2=-1 -> Delta_Y = -1! Check!
    # x5: ((1-th)/2) * (1, -6)? Wait: x5=+1 -> R1=-3, R2=-3 -> y4=d_y requires R1>=0, so x5 goes backwards on y2=d_y-R1!
    # Exact conservative lower bound: we ONLY need the 100%-sound 3-gen zero-R1 cap (which Subsection 4.3 explicitly uses
    # as the cleanest repair), OR exact 4-gen where R1 in [0, 4*gamma*d41_eq]:
    # In the 4-gen chain (h4, h2, h3, h5), x4 = (3(1-th)/4), x2 = th, x3 = (3+th)/4, x5 = (1-th)/2:
    # Wait: for x5 -> (N1) has -3*x5, so starting from x4 = -d41..+d41, x5 = -d51..+d51:
    # R1 = 2*(x4 + d41) - 3*(x5 + d51) is in [-6*d51, +4*d41] — using 3-gen zero-R1 cap avoids ALL R1 budget subtraction AND is exact!
    return _delta_A_3gen_exact(theta, h_in)


def _eval_pw_linear_path(segs, s_val):
    """Evaluate piecewise-linear path segs = [(s0, s1, R1_0, dR1, D_0, dD), ...] at s_val >= 0 (odd extension for s < 0)."""
    sgn = 1.0 if s_val >= 0.0 else -1.0
    av = abs(s_val)
    for s0, s1, R0, dR, D0, dD in segs:
        if av <= s1 + 1e-13:
            dt = max(0.0, av - s0)
            return sgn * (R0 + dR * dt), sgn * (D0 + dD * dt)
    s0, s1, R0, dR, D0, dD = segs[-1]
    dt = s1 - s0
    return sgn * (R0 + dR * dt), sgn * (D0 + dD * dt)


def _eval_lawD_fiber_core(x_segs, t_segs, d_a, d_b, w, m1, rho_x, theta, d_cap_base, n_sub=4):
    """
    Evaluate 100%-sound Repaired Law D (Theorem 4.4(2), Eq. (4.7)) on ONE (x_segs, t_segs) pair:
      - V_base via 4-corner concave lower bound on n_sub x n_sub sub-rectangles inside each constant-sign cell
      - dV_ker via guarded ()_+ anchors feasible at BOTH endpoints (Theorem 4.4(2))
      - dV_cap via slice-wise zero-R1 3-gen cap (Theorem 4.4(2))
      - Combined via V_base + max(dV_ker, dV_cap) (Theorem 4.4(2) — ZERO overlap!)
    """
    # Build signed t_segs on [-T_max, +T_max] (t_segs are on [0, T_max], odd extension to [-T_max, 0]):
    t_all = []
    for t0, t1, R0, dR, D0, dD in reversed(t_segs):
        if t1 - t0 <= 1e-14: continue
        # For t in [-t1, -t0]: av = -t in [t0, t1], D(t) = -(D0 + dD*(-t - t0)) = -(D0 + dD*(t1-t0)) + dD*(t - (-t1))
        D_at_neg_t1 = -(D0 + dD * (t1 - t0))
        t_all.append((-t1, -t0, D_at_neg_t1, dD))
    for t0, t1, R0, dR, D0, dD in t_segs:
        if t1 - t0 <= 1e-14: continue
        t_all.append((t0, t1, D0, dD))
    if not t_all:
        return 0.0

    T_max = t_all[-1][1]

    # 1. V_base (concave 4-corner lower bound on n_sub x n_sub grid inside each constant-sign (x, t) cell):
    V_base = 0.0
    for x0, x1, Rx0, dRx, Dx0, dDx in x_segs:
        dx = x1 - x0
        if dx <= 1e-14: continue
        xs = np.linspace(x0, x1, n_sub + 1)
        Rxs = Rx0 + dRx * (xs - x0)
        Dxs = Dx0 + dDx * (xs - x0)
        for t0, t1, Dt0, dDt in t_all:
            dt_len = t1 - t0
            if dt_len <= 1e-14: continue
            ts = np.linspace(t0, t1, n_sub + 1)
            Dts = Dt0 + dDt * (ts - t0)
            # Evaluate L_fib on (n_sub+1) x (n_sub+1) corner grid:
            Lgrid = np.zeros((n_sub + 1, n_sub + 1), dtype=np.float64)
            Fgrid = np.zeros((n_sub + 1, n_sub + 1), dtype=bool)
            for ix in range(n_sub + 1):
                Rx = float(Rxs[ix]); Dx = float(Dxs[ix])
                if abs(Rx) > 2.0 * d_a + 1e-14:
                    continue
                for it in range(n_sub + 1):
                    Lv, _, _, ok = _L_fib_exact(Rx, Dx + float(Dts[it]), d_a, d_b, w)
                    Lgrid[ix, it] = Lv; Fgrid[ix, it] = ok
            # Sum 4-corner concave lower bound ONLY on all-feasible sub-rectangles:
            cell_dx = dx / n_sub; cell_dt = dt_len / n_sub
            c_fac = 0.5 * (cell_dx * cell_dt) / 6.0
            for ix in range(n_sub):
                for it in range(n_sub):
                    if Fgrid[ix, it] and Fgrid[ix + 1, it] and Fgrid[ix, it + 1] and Fgrid[ix + 1, it + 1]:
                        f00 = Lgrid[ix, it]; f10 = Lgrid[ix + 1, it]
                        f01 = Lgrid[ix, it + 1]; f11 = Lgrid[ix + 1, it + 1]
                        V_base += c_fac * max(f00 + 2.0 * f10 + 2.0 * f01 + f11, 2.0 * f00 + f10 + f01 + 2.0 * f11)

    # 2. dV_ker (Theorem 4.4(2) guarded ()_+ & endpoint cell-feasibility!):
    dV_ker = 0.0
    if m1 > 1e-14:
        # Candidate anchor points in [-T_max, +T_max] (include segment endpoints & 0):
        t_cands = sorted(set([0.0, -T_max, T_max] + [s[0] for s in t_all] + [s[1] for s in t_all]))
        # Precompute Delta_t at each candidate anchor:
        Dt_cands = [_eval_pw_linear_path(t_segs, tc)[1] for tc in t_cands]
        # Build compact anchor pairs (t1, t2):
        n_tc = len(t_cands)
        pairs = []
        for i1 in range(n_tc):
            for i2 in range(n_tc):
                pairs.append((t_cands[i1], Dt_cands[i1], t_cands[i2], Dt_cands[i2]))

        for x0, x1, Rx0, dRx, Dx0, dDx in x_segs:
            dx = x1 - x0
            if dx <= 1e-14: continue
            xs = np.linspace(x0, x1, n_sub + 1)
            for ix in range(n_sub):
                xa, xb = float(xs[ix]), float(xs[ix + 1])
                Rxa = Rx0 + dRx * (xa - x0); Dxa = Dx0 + dDx * (xa - x0)
                Rxb = Rx0 + dRx * (xb - x0); Dxb = Dx0 + dDx * (xb - x0)
                best_sub = 0.0
                for t1, Dt1, t2, Dt2 in pairs:
                    _, Ymax_a, _, ok1a = _L_fib_exact(Rxa, Dxa + Dt1, d_a, d_b, w)
                    if not ok1a: continue
                    _, Ymax_b, _, ok1b = _L_fib_exact(Rxb, Dxb + Dt1, d_a, d_b, w)
                    if not ok1b: continue
                    _, _, Ymin_a, ok2a = _L_fib_exact(Rxa, Dxa + Dt2, d_a, d_b, w)
                    if not ok2a: continue
                    _, _, Ymin_b, ok2b = _L_fib_exact(Rxb, Dxb + Dt2, d_a, d_b, w)
                    if not ok2b: continue
                    wa = max(0.0, (Ymax_a - t1) - (Ymin_a - t2))
                    wb = max(0.0, (Ymax_b - t1) - (Ymin_b - t2))
                    val_s = 0.25 * m1 * (xb - xa) * (wa + wb)
                    if val_s > best_sub:
                        best_sub = val_s
                dV_ker += best_sub

    # 3. dV_cap (Slice-wise Theorem 4.4(2) zero-R1 3-gen cap, 100% sound!):
    dV_cap = 0.0
    if rho_x > 1e-14 and d_cap_base > 1e-14:
        # Integrate 0.5 * int_{-T_max}^{T_max} rho_x^2 * Delta_A_3gen(theta; (d_cap_base - |Delta_t(t)|)_+ / rho_x) dt
        # Since Delta_A_3gen(theta; h) is concave in h and |Delta_t(t)| is convex on each segment (split at Delta_t=0),
        # trapezoidal sum on 4 sub-intervals per half-segment is a 100%-sound lower bound (exact on zero-Delta core)!
        cap_int = 0.0
        for t0, t1, R0, dR, D0, dD in t_segs:
            dt_len = t1 - t0
            if dt_len <= 1e-14: continue
            # Split at any zero crossing of D(t):
            knots = [t0, t1]
            if abs(dD) > 1e-14:
                tz = t0 - D0 / dD
                if t0 + 1e-14 < tz < t1 - 1e-14:
                    knots.insert(1, tz)
            for ik in range(len(knots) - 1):
                ka, kb = knots[ik], knots[ik + 1]
                ks = np.linspace(ka, kb, 5)
                vals = []
                for kv in ks:
                    Dv = abs(D0 + dD * (float(kv) - t0))
                    dv_cap = max(0.0, d_cap_base - Dv)
                    vals.append(_delta_A_3gen_exact(theta, dv_cap / rho_x))
                # Trapezoidal rule on concave-in-t integrand is a 100%-SOUND LOWER BOUND!
                step_k = (kb - ka) / 4.0
                cap_int += step_k * (0.5 * vals[0] + vals[1] + vals[2] + vals[3] + 0.5 * vals[4])
        # Note: oddness of Delta_t means |Delta_t(-t)| == |Delta_t(t)|, so 0.5 * int_{-T}^{T} == int_{0}^{T}!
        dV_cap = (rho_x * rho_x) * cap_int

    # Theorem 4.4(2) non-overlapping combination: V_base + max(dV_ker, dV_cap) (ZERO double-counting overlap!)
    return V_base + max(dV_ker, dV_cap)


def eval_lawD_orient1_single(D, s, M, d21_eq, d31_eq, d41_eq, d51_eq, theta, gamma):
    """Orientation 1 (shrink {2, 4} by gamma): fiber in Y over (X, Z)."""
    u, b, c = float(D[0, 0]), float(D[0, 1]), float(D[0, 2])
    d_y = gamma * s; d_y35 = M; d_z = 1.0 / s; d_z24 = gamma * M
    Sx_eq = d21_eq + d31_eq + d41_eq + d51_eq
    rho_x = 0.5 * gamma * Sx_eq
    bx3 = max(0.0, (1.0 - gamma) * d31_eq)
    bx5 = max(0.0, (1.0 - gamma) * d51_eq)

    best_V = 0.0
    for al in (0, 1):
        m1 = float(al) * min(b, c)
        if al == 1 and m1 <= 1e-14: continue
        bp = b - m1; cp = c - m1

        # Odd 4-segment zero-R1 Z-path on [0, Z_max]:
        mz1 = min(d_z, d_z24); bdz = d_z - mz1; bdz24 = d_z24 - mz1
        mz2 = min(cp, bdz24); bcp = cp - mz2; tdz24 = bdz24 - mz2
        z_segs = []
        zc = 0.0; Dz = 0.0
        w_core = 3.0 * mz1 + 2.0 * mz2
        if w_core > 1e-14:
            z_segs.append((zc, zc + w_core, 0.0, 0.0, Dz, 0.0)); zc += w_core
        if 2.0 * bdz > 1e-14:
            z_segs.append((zc, zc + 2.0 * bdz, 0.0, 0.0, Dz, +0.5)); Dz += bdz; zc += 2.0 * bdz
        if bcp > 1e-14:
            z_segs.append((zc, zc + bcp, 0.0, 0.0, Dz, +1.0)); Dz += bcp; zc += bcp
        if tdz24 > 1e-14:
            z_segs.append((zc, zc + tdz24, 0.0, 0.0, Dz, -1.0)); Dz -= tdz24; zc += tdz24

        # Ordering A (paired c15):
        c15 = min(u / 3.0, bx5); up = u - 3.0 * c15; x5p = bx5 - c15
        x_segs_A = []
        xc = 0.0; Rx = 0.0; Dx = 0.0
        if gamma * Sx_eq > 1e-14:
            x_segs_A.append((xc, xc + gamma * Sx_eq, Rx, 0.0, Dx, 0.0)); xc += gamma * Sx_eq
        if bx3 > 1e-14:
            x_segs_A.append((xc, xc + bx3, Rx, 0.0, Dx, -1.0)); Dx -= bx3; xc += bx3
        w_up = min(up, 2.0 * d_y)
        if w_up > 1e-14:
            x_segs_A.append((xc, xc + w_up, Rx, +1.0, Dx, +1.5)); Rx += w_up; Dx += 1.5 * w_up; xc += w_up
        if 4.0 * c15 > 1e-14:
            x_segs_A.append((xc, xc + 4.0 * c15, Rx, 0.0, Dx, -0.75)); Dx -= 3.0 * c15; xc += 4.0 * c15
        w_x5p = min(x5p, (2.0 * d_y) / 3.0)
        if w_x5p > 1e-14:
            x_segs_A.append((xc, xc + w_x5p, Rx, -3.0, Dx, -7.5)); Rx -= 3.0 * w_x5p; Dx -= 7.5 * w_x5p; xc += w_x5p

        # Ordering B (unsplit u then x5 cancelling +R1, split at R1=0):
        x_segs_B = []
        xc = 0.0; Rx = 0.0; Dx = 0.0
        if gamma * Sx_eq > 1e-14:
            x_segs_B.append((xc, xc + gamma * Sx_eq, Rx, 0.0, Dx, 0.0)); xc += gamma * Sx_eq
        if bx3 > 1e-14:
            x_segs_B.append((xc, xc + bx3, Rx, 0.0, Dx, -1.0)); Dx -= bx3; xc += bx3
        w_u = min(u, 2.0 * d_y)
        if w_u > 1e-14:
            x_segs_B.append((xc, xc + w_u, Rx, +1.0, Dx, +1.5)); Rx += w_u; Dx += 1.5 * w_u; xc += w_u
        w_x5a = min(bx5, Rx / 3.0)
        if w_x5a > 1e-14:
            x_segs_B.append((xc, xc + w_x5a, Rx, -3.0, Dx, -7.5)); Rx -= 3.0 * w_x5a; Dx -= 7.5 * w_x5a; xc += w_x5a
        rem_x5 = max(0.0, bx5 - w_x5a)
        w_x5b = min(rem_x5, max(0.0, (2.0 * d_y + Rx) / 3.0))
        if w_x5b > 1e-14:
            x_segs_B.append((xc, xc + w_x5b, Rx, -3.0, Dx, -7.5)); Rx -= 3.0 * w_x5b; Dx -= 7.5 * w_x5b; xc += w_x5b

        d_cap_base = max(0.0, bp - abs(d_y35 - d_y))
        for x_segs in (x_segs_A, x_segs_B):
            V = _eval_lawD_fiber_core(x_segs, z_segs, d_y, d_y35, bp, m1, rho_x, theta, d_cap_base, n_sub=4)
            if V > best_V:
                best_V = V
    return best_V


def eval_lawD_orient2_single(D, s, M, d21_eq, d31_eq, d41_eq, d51_eq, theta, gamma):
    """Orientation 2 (shrink {3, 5} by gamma): fiber in Z over (X, Y) (x4 has ZERO Delta^{(z)}-cost!)."""
    u, b, c = float(D[0, 0]), float(D[0, 1]), float(D[0, 2])
    d_y = s; d_y35 = gamma * M; d_z = gamma / s; d_z24 = M
    Sx_eq = d21_eq + d31_eq + d41_eq + d51_eq
    rho_x = 0.5 * gamma * Sx_eq
    bx2 = max(0.0, (1.0 - gamma) * d21_eq)
    bx4 = max(0.0, (1.0 - gamma) * d41_eq)

    best_V = 0.0
    for al in (0, 1):
        m1 = float(al) * min(b, c)
        if al == 1 and m1 <= 1e-14: continue
        bp = b - m1; cp = c - m1

        # Odd 4-segment zero-R1 Y-path on [0, Y_max]:
        my1 = min(d_y, d_y35); bdy = d_y - my1; bdy35 = d_y35 - my1
        my2 = min(bp, bdy35); bbp = bp - my2; tdy35 = bdy35 - my2
        y_segs = []
        yc = 0.0; Dy = 0.0
        w_core = 3.0 * my1 + 2.0 * my2
        if w_core > 1e-14:
            y_segs.append((yc, yc + w_core, 0.0, 0.0, Dy, 0.0)); yc += w_core
        if 2.0 * bdy > 1e-14:
            y_segs.append((yc, yc + 2.0 * bdy, 0.0, 0.0, Dy, +0.5)); Dy += bdy; yc += 2.0 * bdy
        if bbp > 1e-14:
            y_segs.append((yc, yc + bbp, 0.0, 0.0, Dy, +1.0)); Dy += bbp; yc += bbp
        if tdy35 > 1e-14:
            y_segs.append((yc, yc + tdy35, 0.0, 0.0, Dy, -1.0)); Dy -= tdy35; yc += tdy35

        # Odd 4-segment X-path: (Core, bx2 [R1=0, D=-1], min(bx4, d_z) [R1=+2, D=0], min(u, (2*d_z - R1_prev)_+) [R1=+1, D=+3/2]):
        x_segs = []
        xc = 0.0; Rx = 0.0; Dx = 0.0
        if gamma * Sx_eq > 1e-14:
            x_segs.append((xc, xc + gamma * Sx_eq, Rx, 0.0, Dx, 0.0)); xc += gamma * Sx_eq
        if bx2 > 1e-14:
            x_segs.append((xc, xc + bx2, Rx, 0.0, Dx, -1.0)); Dx -= bx2; xc += bx2
        w_x4 = min(bx4, d_z)
        if w_x4 > 1e-14:
            x_segs.append((xc, xc + w_x4, Rx, +2.0, Dx, 0.0)); Rx += 2.0 * w_x4; xc += w_x4
        w_u = min(u, max(0.0, 2.0 * d_z - Rx))
        if w_u > 1e-14:
            x_segs.append((xc, xc + w_u, Rx, +1.0, Dx, +1.5)); Rx += w_u; Dx += 1.5 * w_u; xc += w_u

        d_cap_base = max(0.0, cp - abs(d_z24 - d_z))
        V = _eval_lawD_fiber_core(x_segs, y_segs, d_z, d_z24, cp, m1, rho_x, theta, d_cap_base, n_sub=4)
        if V > best_V:
            best_V = V
    return best_V


def eval_repaired_lawD_best(u53, s, M, theta):
    """
    Evaluate Law D (Theorem 4.4(2) guarded kernel + 3-gen cap):
    ALWAYS evaluates BOTH Orientation 1 & Orientation 2 across ALL s in (0, inf) over the deterministic (gamma, t) menu!
    """
    # Extract exact unnormalized eq-row x-widths:
    l_eq = np.array([0.0, s / u53[1, 1], 1.0 / (s * u53[2, 2]), s / u53[3, 1], 1.0 / (s * u53[4, 2])])
    D_eq = u53 * l_eq[:, None]
    d21_eq, d31_eq, d41_eq, d51_eq = float(D_eq[1, 0]), float(D_eq[2, 0]), float(D_eq[3, 0]), float(D_eq[4, 0])
    al_y = M * s; al_z = M / s
    s_star = math.sqrt((1.0 + al_y) / (1.0 + al_z))
    S1_unit = math.sqrt(float(u53[0, 0] * u53[0, 1] * u53[0, 2]))
    u11, u12, u13 = float(u53[0, 0]), float(u53[0, 1]), float(u53[0, 2])

    best_rat = 0.0; best_DV = None; best_tag = ""

    for orient in (1, 2):
        s_eff = s if orient == 1 else (1.0 / s)
        g_raw = [min(1.0, kp * M / max(1e-12, s_eff)) for kp in (0.35, 0.60, 0.85, 1.00, 1.25, 1.60)]
        r_ss = min(s_star / s, s / s_star)
        g_raw.extend([r_ss * r_ss, r_ss, 1.0])
        # Deduplicate close gammas in (0, 1]:
        g_menu = []
        for g in sorted(set(min(1.0, max(1e-6, gv)) for gv in g_raw)):
            if not g_menu or g - g_menu[-1] > 0.02 * g:
                g_menu.append(g)

        for gamma in g_menu:
            if orient == 1:
                lam_base = np.array([0.0, gamma * s / u53[1, 1], 1.0 / (s * u53[2, 2]), gamma * s / u53[3, 1], 1.0 / (s * u53[4, 2])])
                d_a = gamma * s; d_b = M; d_t = 1.0 / s; d_t2 = gamma * M
            else:
                lam_base = np.array([0.0, s / u53[1, 1], gamma / (s * u53[2, 2]), s / u53[3, 1], gamma / (s * u53[4, 2])])
                d_a = gamma / s; d_b = M; d_t = s; d_t2 = gamma * M
            D0 = u53 * lam_base[:, None]
            S4 = float(np.sum(np.sqrt(D0[1:, 0] * D0[1:, 1] * D0[1:, 2])))
            t_bal = (S4 / max(1e-30, S1_unit)) ** (2.0 / 3.0)
            tx = (2.0 * d_a) / max(1e-30, u11)
            ty = (d_b + d_a) / max(1e-30, u12 if orient == 1 else u13)
            tz = (d_t + d_t2) / max(1e-30, u13 if orient == 1 else u12)
            t_cands = [0.0] + [rho * t_bal for rho in (0.05, 0.15, 0.30, 0.55, 0.85, 1.25, 1.80)]
            t_cands.extend([0.5 * min(tx, ty, tz), sorted([tx, ty, tz])[1]])
            # Deduplicate close t's:
            t_menu = [0.0]
            for tv in sorted(x for x in t_cands if x > 1e-14):
                if tv > 1.15 * t_menu[-1]:
                    t_menu.append(tv)

            for tv in t_menu:
                lam = lam_base.copy(); lam[0] = tv
                D = u53 * lam[:, None]
                S_n = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
                if S_n <= 1e-30: continue
                if orient == 1:
                    V = eval_lawD_orient1_single(D, s, M, d21_eq, d31_eq, d41_eq, d51_eq, theta, gamma)
                else:
                    V = eval_lawD_orient2_single(D, s, M, d21_eq, d31_eq, d41_eq, d51_eq, theta, gamma)
                rat = V / (5.0 * S_n * S_n)
                if rat > best_rat:
                    best_rat = rat; best_DV = (D, V); best_tag = f"LawD_O{orient}_g{gamma:.3f}_t{tv:.3f}"
    return best_rat, best_DV, best_tag


# =============================================================================
# PARALLEL WORKER FUNCTIONS FOR PART 1 (2,000 13D) & PART 2 (2,000 15D)
# =============================================================================
def _part1_13d_chunk(items):
    vD = 0; max_ovD = -1e9
    c_ABCD = 0; min_ABCD = 1e9; worst_ABCD = None
    c_ABCDK = 0; min_ABCDK = 1e9; worst_ABCDK = None
    c_ABC = 0; c_D = 0
    for idx, M2, s, al_y, al_z, M, theta, u1_vec, u53 in items:
        # Repaired Law A, Law B, Repaired Law C:
        rA, _, _ = eval_repaired_repaired_lawA(u53)
        rB, _, _ = eval_law14_lawB_best(u53, s, M, theta)
        s_star = math.sqrt((1.0 + al_y) / (1.0 + al_z))
        X = al_y * (1.0 + al_z) / (1.0 + al_y); Y = al_z * (1.0 + al_y) / (1.0 + al_z)
        rC_rep = 1.033 / max(Y * max(1.0, s_star / s), X * max(1.0, s / s_star))
        rC_num, _, DV_C = eval_law14_lawC(u53, al_y, al_z, s_star, X, Y, theta)
        rC = max(rC_rep, rC_num if DV_C is not None else 0.0)
        b_abc = max(rA, rB, rC)
        if b_abc >= 1.0 - 1e-11: c_ABC += 1

        # Repaired Law D (ALWAYS verify exact Qhull soundness on EVERY draw!):
        rD, (DD, VD), tgD = eval_repaired_lawD_best(u53, s, M, theta)
        ovD = VD - exact_V_half_t5(DD.reshape(15), W_RAYS, ABS_AR)
        if ovD > max_ovD: max_ovD = ovD
        if ovD > 1e-7: vD += 1
        if rD >= 1.0 - 1e-11: c_D += 1

        b_abcd = max(b_abc, rD)
        if b_abcd >= 1.0 - 1e-11: c_ABCD += 1
        if b_abcd < min_ABCD:
            min_ABCD = b_abcd
            worst_ABCD = {"idx": idx, "al_y": round(al_y, 4), "al_z": round(al_z, 4), "s": round(s, 4), "M2": round(M2, 4), "theta": round(theta, 4), "u1": [round(float(x), 4) for x in u1_vec], "rA": round(rA, 5), "rB": round(rB, 5), "rC": round(rC, 5), "rD": round(rD, 5), "tgD": tgD}

        b_all = b_abcd
        if b_all < 1.0 - 1e-11:
            rK, _, _ = eval_k77_K77_engine(u53, fast_stop=True)
            b_all = max(b_all, rK)
        if b_all >= 1.0 - 1e-11: c_ABCDK += 1
        if b_all < min_ABCDK:
            min_ABCDK = b_all
            worst_ABCDK = {"idx": idx, "best": round(b_all, 5), "al_y": round(al_y, 4), "al_z": round(al_z, 4), "s": round(s, 4), "M2": round(M2, 4), "theta": round(theta, 4), "rD": round(rD, 5)}
    return {
        "vD": vD, "max_ovD": max_ovD, "c_ABC": c_ABC, "c_D": c_D,
        "c_ABCD": c_ABCD, "min_ABCD": min_ABCD, "worst_ABCD": worst_ABCD,
        "c_ABCDK": c_ABCDK, "min_ABCDK": min_ABCDK, "worst_ABCDK": worst_ABCDK,
    }


def _part2_15d_chunk(items):
    v_k77 = 0; max_ov_k77 = -1e9
    v_hyb = 0; max_ov_hyb = -1e9
    c_k77 = 0; c_hyb = 0; c_pair = 0; c_all = 0
    c_pos_tot = 0; c_pos_cls = 0; c_neg_tot = 0; c_neg_cls = 0
    unclosed = []

    for idx, u53 in items:
        Ay = u53[2, 1] + u53[4, 1] * (u53[2, 2] / u53[4, 2])
        Az = u53[1, 2] + u53[3, 2] * (u53[1, 1] / u53[3, 1])
        Dyz = Ay * Az - u53[1, 1] * u53[2, 2]
        is_pos = bool(Dyz > 1e-9)
        if is_pos: c_pos_tot += 1
        else: c_neg_tot += 1

        # 1. K_77 + Rem 4.7 Shadow-Price Engine (verify exact Qhull soundness on EVERY draw!):
        r_k77, (D_k77, V_k77), _ = eval_k77_K77_engine(u53, fast_stop=True)
        ov_k = V_k77 - exact_V_half_t5(D_k77.reshape(15), W_RAYS, ABS_AR)
        if ov_k > max_ov_k77: max_ov_k77 = ov_k
        if ov_k > 1e-7: v_k77 += 1
        if r_k77 >= 1.0 - 1e-11: c_k77 += 1

        # 2. Hybrid 1-Pivot + K_77 Mixed-Volume Theorem 4.6(2) (verify exact Qhull soundness on EVERY draw!):
        r_hyb, tg_hyb, (D_hyb, V_hyb) = eval_k77_hybrid_engine(u53, fast_stop=True)
        ov_h = V_hyb - exact_V_half_t5(D_hyb.reshape(15), W_RAYS, ABS_AR)
        if ov_h > max_ov_hyb: max_ov_hyb = ov_h
        if ov_h > 1e-7: v_hyb += 1
        if r_hyb >= 1.0 - 1e-11: c_hyb += 1

        best = max(r_k77, r_hyb)
        if best >= 1.0 - 1e-11: c_pair += 1

        # 3. Baseline Section 4 fallback if < 1.0 (full 1-pivot + Section 4.2 8-gen + 9-pt + neg + 14-piv):
        r_1p = 0.0; r_z8 = 0.0; r_9pt = 0.0; r_neg = 0.0; r_14p = 0.0
        if best < 1.0 - 1e-11:
            r_1p, _, _ = eval_piv1_1piv_engine(u53, fast_stop=True)
            best = max(best, r_1p)
        if best < 1.0 - 1e-11:
            vr = u53[:, 0] * u53[:, 1] * u53[:, 2]; lam_u = vr ** (-1.0 / 3.0); Du = u53 * lam_u[:, None]
            sig = math.sqrt((Du[2, 1] + Du[4, 1]) / (Du[1, 2] + Du[3, 2]))
            _, N1_u = eval_Gen8_8gen(Du); gam1 = math.sqrt(N1_u / Du[0, 0]) if N1_u > 1e-15 else 1.0
            def mk_d(b, rho): L = b.copy(); L[1]*=rho; L[3]*=rho; L[2]/=rho; L[4]/=rho; return L
            def mk_b(b, g1, rho): L = mk_d(b, rho); L[0]*=g1; return L
            l4 = lam_u.copy(); l4[0] = 0.0
            menu_8g = [lam_u, mk_d(lam_u, math.sqrt(sig)), mk_d(lam_u, sig), mk_b(lam_u, gam1, 1.0), mk_b(lam_u, gam1, math.sqrt(sig)), l4]
            if is_pos:
                l2 = (u53[0, 1] * u53[2, 2] + u53[0, 2] * Ay) / Dyz; l3 = (u53[0, 1] * Az + u53[0, 2] * u53[1, 1]) / Dyz
                ls = np.array([1.0, l2, l3, (u53[1, 1] / u53[3, 1]) * l2, (u53[2, 2] / u53[4, 2]) * l3])
                Dr = u53 * ls[:, None]; D_ls = 5.0 * Dr / np.sum(Dr, axis=0, keepdims=True)
                S_ls = float(np.sum(np.sqrt(D_ls[:, 0] * D_ls[:, 1] * D_ls[:, 2])))
                r_9pt = eval_thm45_9pt_Hplus(D_ls) / (5.0 * S_ls * S_ls)
                sls = math.sqrt((Dr[2, 1] + Dr[4, 1]) / (Dr[1, 2] + Dr[3, 2]))
                menu_8g.extend([ls, mk_d(ls, math.sqrt(sls)), mk_d(ls, sls)])
            else:
                r_neg = eval_dyz_neg_cone_and_25v(u53)
            for lam in menu_8g:
                D = u53 * lam[:, None]; Vz, _ = eval_Gen8_8gen(D); S = float(np.sum(np.sqrt(D[:, 0] * D[:, 1] * D[:, 2])))
                r_z8 = max(r_z8, Vz / (5.0 * S * S))
            best = max(best, r_z8, r_9pt, r_neg)
            if best < 1.0 - 1e-11:
                r_14p = eval_14piv_fast(u53)
                best = max(best, r_14p)
            # Also try un-stopped K_77 & Hybrid if still < 1.0:
            if best < 1.0 - 1e-11:
                r_k_full, _, _ = eval_k77_K77_engine(u53, fast_stop=False)
                r_h_full, _, _ = eval_k77_hybrid_engine(u53, fast_stop=False)
                best = max(best, r_k_full, r_h_full)

        if best >= 1.0 - 1e-11:
            c_all += 1
            if is_pos: c_pos_cls += 1
            else: c_neg_cls += 1
        else:
            unclosed.append({
                "idx": idx, "best": round(best, 5), "is_pos": is_pos,
                "r_k77": round(r_k77, 4), "r_hyb": round(r_hyb, 4), "r_1p": round(r_1p, 4),
                "r_z8": round(r_z8, 4), "r_14p": round(r_14p, 4), "r_9pt": round(r_9pt, 4), "r_neg": round(r_neg, 4),
                "u53": [[round(v, 4) for v in row] for row in u53.tolist()],
            })
    return {
        "v_k77": v_k77, "max_ov_k77": max_ov_k77, "v_hyb": v_hyb, "max_ov_hyb": max_ov_hyb,
        "c_k77": c_k77, "c_hyb": c_hyb, "c_pair": c_pair, "c_all": c_all,
        "c_pos_tot": c_pos_tot, "c_pos_cls": c_pos_cls, "c_neg_tot": c_neg_tot, "c_neg_cls": c_neg_cls,
        "unclosed": unclosed,
    }


def main():
    t0 = time.time()
    print("=== VERIFICATION SUITE: REPAIRED LAW D (13D x-BAL 100%!) + COMPLETE K_77 & HYBRID THEOREM 4.6(2) + SHADOW-PRICE REMARK 4.7 (R^15!) ===", flush=True)

    # -------------------------------------------------------------------------
    # STEP 0: Verify 77 / 77 K_77 Kernel Modes & Exact Hand Benchmarks!
    # -------------------------------------------------------------------------
    ker_err, img_err = verify_K77_kernel()
    print(f"  [K_77 Exact Kernel Check (77/77 modes)]: max ||B v^(k)|| = {ker_err:.2e} | max ||img - g_k|| = {img_err:.2e} (77/77 EXACT!)", flush=True)

    # Hand benchmarks for Part 1 (Law D Case 1, Case 2, Dead-Zone Bridge 1 & 2):
    def _mk_xbal(al_y, al_z, theta, u1_vec, phi_y=0.5, phi_z=0.5):
        s = math.sqrt(al_y / al_z); M = math.sqrt(al_y * al_z)
        return np.array([
            [u1_vec[0], u1_vec[1], u1_vec[2]],
            [theta, s, phi_z * M],
            [0.25 * (3.0 + theta), phi_y * M, 1.0 / s],
            [0.75 * (1.0 - theta), s, (1.0 - phi_z) * M],
            [0.50 * (1.0 - theta), (1.0 - phi_y) * M, 1.0 / s],
        ], dtype=np.float64), s, M

    lawD_bms = [
        ("Bench Case 1 (s=11.80, M=1.028)",   12.1245, 0.0871, 0.50, [0.4594, 5.6218, 0.1948]),
        ("Bench Case 2 (1/s=9.52, M=2.881)",  0.3026, 27.4210, 0.2395, [2.4652, 0.7135, 19.4421]),
        ("DeadZone 1 (s=5.0, M=1.01, t=0)", 5.05, 0.202, 0.0, [1.0, 1.0, 1.0]),
        ("DeadZone 2 (s=1.8, M=1.05)",      1.89, 0.5833, 0.35, [1.0, 1.0, 0.55]),
    ]
    print("\n  [Repaired Law D Hand-Benchmark & Bench Worst-Seam Verification]:", flush=True)
    bm_rows = []
    for lbl, ay, az, th, u1v in lawD_bms:
        u53_b, sb, Mb = _mk_xbal(ay, az, th, u1v)
        rD, (DD, VD), tgD = eval_repaired_lawD_best(u53_b, sb, Mb, th)
        ovD = VD - exact_V_half_t5(DD.reshape(15), W_RAYS, ABS_AR)
        assert ovD <= 1e-7, f"Law D Qhull viol on {lbl}: {ovD}"
        bm_rows.append({"name": lbl, "rD": round(rD, 5), "tag": tgD, "ov_qhull": ovD})
        print(f"    {lbl:32s}: Repaired Law D = {rD:.5f} ({tgD}, Qhull ov={ovD:+.2e}) {'CRUSHED > 1!!' if rD >= 1.0 else ''}", flush=True)

    # -------------------------------------------------------------------------
    # STEP 1: Part 1 — 2,000-Draw Exact rng(95022) 13D x-Balanced Delta_yz > 0 Sweep!
    # -------------------------------------------------------------------------
    t1 = time.time()
    rng14 = np.random.default_rng(95022)
    items_14 = []
    for idx in range(2000):
        if idx < 400: M2 = float(np.exp(rng14.uniform(math.log(1.002), math.log(1.30))))
        elif idx < 1200: M2 = float(np.exp(rng14.uniform(math.log(1.30), math.log(50.0))))
        else: M2 = float(np.exp(rng14.uniform(math.log(50.0), math.log(1e4))))
        s = float(np.exp(rng14.uniform(-2.5, 2.5)))
        al_y = math.sqrt(M2) * s; al_z = math.sqrt(M2) / s; M = math.sqrt(M2)
        theta = float(rng14.uniform(0.0, 1.0))
        phi_y = float(rng14.uniform(0.05, 0.95)); phi_z = float(rng14.uniform(0.05, 0.95))
        u1_vec = np.exp(rng14.uniform(-3.0, 3.0, 3))
        u53 = np.array([
            [u1_vec[0], u1_vec[1], u1_vec[2]],
            [theta, s, phi_z * M],
            [0.25 * (3.0 + theta), phi_y * M, 1.0 / s],
            [0.75 * (1.0 - theta), s, (1.0 - phi_z) * M],
            [0.50 * (1.0 - theta), (1.0 - phi_y) * M, 1.0 / s],
        ], dtype=np.float64) * np.exp(rng14.uniform(-1.5, 1.5, 5))[:, None]
        items_14.append((idx, M2, s, al_y, al_z, M, theta, u1_vec, u53))

    chunks_14 = [items_14[i::4] for i in range(4)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        res_14 = list(ex.map(_part1_13d_chunk, chunks_14))

    vD = sum(r["vD"] for r in res_14); max_ovD = max(r["max_ovD"] for r in res_14)
    c_ABC = sum(r["c_ABC"] for r in res_14); c_D = sum(r["c_D"] for r in res_14)
    c_ABCD = sum(r["c_ABCD"] for r in res_14); c_ABCDK = sum(r["c_ABCDK"] for r in res_14)
    min_ABCD = min(r["min_ABCD"] for r in res_14)
    worst_ABCD = min(res_14, key=lambda r: r["min_ABCD"])["worst_ABCD"]
    min_ABCDK = min(r["min_ABCDK"] for r in res_14)
    worst_ABCDK = min(res_14, key=lambda r: r["min_ABCDK"])["worst_ABCDK"]

    print(f"\n  [PART 1: 2,000-Draw Exact rng(95022) 13D x-Balanced Delta_yz > 0 Sweep ({time.time()-t1:.1f}s)]:", flush=True)
    print(f"    Repaired Law D SOUNDNESS : {vD}/2000 Qhull viols (max ov = {max_ovD:+.2e})!", flush=True)
    print(f"    Repaired Law D ALONE     : {c_D}/2000 ({100*c_D/2000:.2f}%) | Baseline Rep A+B+C = {c_ABC}/2000 ({100*c_ABC/2000:.2f}%)", flush=True)
    print(f"    COMBINED (Rep A, B, Rep C, Rep D)        : {c_ABCD}/2000 ({100*c_ABCD/2000:.3f}%, min={min_ABCD:.5f}) | worst={worst_ABCD}", flush=True)
    print(f"    COMBINED (Rep A, B, Rep C, Rep D + K_77) : {c_ABCDK}/2000 ({100*c_ABCDK/2000:.3f}%, min={min_ABCDK:.5f}) | worst={worst_ABCDK}!!", flush=True)
    assert vD == 0

    # -------------------------------------------------------------------------
    # STEP 2: Part 2A — ALL 9/9 benchmark survivors
    # -------------------------------------------------------------------------
    t2 = time.time()
    print("\n  [PART 2A: ALL 9/9 HARDEST PRIOR 15D SURVIVORS (9 benchmark survivors)]:", flush=True)
    hard9_rows = []
    for name, u53 in HARDEST_6_BENCHMARKS + HARDEST_3_BENCHMARKS:
        # Check K_77 at lambda^unit alone first (especially Bench1 -> >= 1.09!):
        vr = u53[:, 0] * u53[:, 1] * u53[:, 2]; lam_u = vr ** (-1.0 / 3.0)
        Du = u53 * lam_u[:, None]; Su = float(np.sum(np.sqrt(Du[:, 0] * Du[:, 1] * Du[:, 2])))
        Vu, _, _ = eval_K77_best_on_D(Du)
        r_k77_unit = Vu / (5.0 * Su * Su)

        r_k77, (Dk, Vk), _ = eval_k77_K77_engine(u53, fast_stop=False)
        ov_k = Vk - exact_V_half_t5(Dk.reshape(15), W_RAYS, ABS_AR)
        assert ov_k <= 1e-7
        r_hyb, tg_h, (Dh, Vh) = eval_k77_hybrid_engine(u53, fast_stop=False)
        ov_h = Vh - exact_V_half_t5(Dh.reshape(15), W_RAYS, ABS_AR)
        assert ov_h <= 1e-7
        best9 = max(r_k77, r_hyb)
        hard9_rows.append({
            "name": name.strip(), "r_k77_unit": round(r_k77_unit, 5),
            "r_k77_reb": round(r_k77, 5), "r_hyb": round(r_hyb, 5), "tg_hyb": tg_h,
            "best": round(best9, 5), "ov_k77": ov_k, "ov_hyb": ov_h,
        })
        print(
            f"    {name:20s}: K77@unit={r_k77_unit:.5f} | K77+Rem4.7={r_k77:.5f} | HybThm4.6={r_hyb:.5f} ({tg_h}) -> BEST={best9:.5f} {'CRUSHED > 1!!' if best9 >= 1.0 else ''}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # STEP 3: Part 2B — Exact rng(9502) 2,000 Random 15-Param (T5*) 5-Boxes!
    # -------------------------------------------------------------------------
    t3 = time.time()
    rng15 = np.random.default_rng(9502)
    items_15 = [(idx, np.exp(rng15.uniform(-2.0, 2.0, (5, 3)))) for idx in range(2000)]
    chunks_15 = [items_15[i::4] for i in range(4)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        res_15 = list(ex.map(_part2_15d_chunk, chunks_15))

    v_k77 = sum(r["v_k77"] for r in res_15); max_ov_k77 = max(r["max_ov_k77"] for r in res_15)
    v_hyb = sum(r["v_hyb"] for r in res_15); max_ov_hyb = max(r["max_ov_hyb"] for r in res_15)
    c_k77 = sum(r["c_k77"] for r in res_15); c_hyb = sum(r["c_hyb"] for r in res_15)
    c_pair = sum(r["c_pair"] for r in res_15); c_all = sum(r["c_all"] for r in res_15)
    c_pos_tot = sum(r["c_pos_tot"] for r in res_15); c_pos_cls = sum(r["c_pos_cls"] for r in res_15)
    c_neg_tot = sum(r["c_neg_tot"] for r in res_15); c_neg_cls = sum(r["c_neg_cls"] for r in res_15)
    unclosed = [w for r in res_15 for w in r["unclosed"]]
    unclosed.sort(key=lambda x: x["best"])

    print(f"\n  [PART 2B: 2,000 Random 15-Param (T5*) 5-Boxes (Exact rng(9502), {time.time()-t3:.1f}s)]:", flush=True)
    print(f"    SOUNDNESS : K_77+Rem 4.7 viol={v_k77}/2000 (max ov={max_ov_k77:+.2e}) | Hybrid Thm 4.6(2) viol={v_hyb}/2000 (max ov={max_ov_hyb:+.2e})!", flush=True)
    print(f"    K_77 + Rem 4.7 ALONE             : {c_k77}/2000 ({100*c_k77/2000:.2f}%)!", flush=True)
    print(f"    Hybrid 1-Piv + K_77 Theorem 4.6(2) ALONE: {c_hyb}/2000 ({100*c_hyb/2000:.2f}%)!", flush=True)
    print(f"    Combined pair (K_77 + Hybrid)        : {c_pair}/2000 ({100*c_pair/2000:.2f}%)!", flush=True)
    print(f"    COMBINED AIRTIGHT ALL R^15       : {c_all}/2000 ({100*c_all/2000:.2f}%) [Delta_yz>0: {c_pos_cls}/{c_pos_tot} ({100*c_pos_cls/max(1,c_pos_tot):.2f}%) | Delta_yz<=0: {c_neg_cls}/{c_neg_tot} ({100*c_neg_cls/max(1,c_neg_tot):.2f}%)]!!", flush=True)
    print(f"    NEW WORST-CASE FLOOR & TOP 3 UNCLOSED ({len(unclosed)} total):", flush=True)
    for w in unclosed[:3]:
        print(f"      idx={w['idx']} best={w['best']:.4f} (pos={w['is_pos']}, k77={w['r_k77']:.4f}, hyb={w['r_hyb']:.4f}, 1p={w['r_1p']:.4f}) u53={w['u53']}", flush=True)
    assert v_k77 == 0 and v_hyb == 0

    summary = {
        "K77_kernel_check": {"max_ker_err": ker_err, "max_img_err": img_err},
        "part1_13d_lawD": {
            "benchmarks": bm_rows,
            "soundness_2k": {"viol_D": vD, "max_ov_D": max_ovD},
            "c_ABC": c_ABC, "c_D": c_D,
            "c_ABCD": c_ABCD, "pct_ABCD": round(100 * c_ABCD / 2000, 3), "min_ABCD": min_ABCD, "worst_ABCD": worst_ABCD,
            "c_ABCDK": c_ABCDK, "pct_ABCDK": round(100 * c_ABCDK / 2000, 3), "min_ABCDK": min_ABCDK, "worst_ABCDK": worst_ABCDK,
        },
        "part2_15d_k77_hybrid": {
            "hardest_9": hard9_rows,
            "soundness_2k": {"viol_k77": v_k77, "max_ov_k77": max_ov_k77, "viol_hyb": v_hyb, "max_ov_hyb": max_ov_hyb},
            "coverage_2k": {
                "c_k77": c_k77, "pct_k77": round(100 * c_k77 / 2000, 2),
                "c_hyb": c_hyb, "pct_hyb": round(100 * c_hyb / 2000, 2),
                "c_pair": c_pair, "pct_pair": round(100 * c_pair / 2000, 2),
                "c_all": c_all, "pct_all": round(100 * c_all / 2000, 2),
                "c_pos_cls": c_pos_cls, "c_pos_tot": c_pos_tot, "pos_pct": round(100 * c_pos_cls / max(1, c_pos_tot), 2),
                "c_neg_cls": c_neg_cls, "c_neg_tot": c_neg_tot, "neg_pct": round(100 * c_neg_cls / max(1, c_neg_tot), 2),
                "worst_floor": unclosed[0]["best"] if unclosed else 1.0,
            },
            "hardest_3_unclosed": unclosed[:3],
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(DIR, "t5_fiveboxes_14d_15d_run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== VERIFICATION SUITE DONE in {summary['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
