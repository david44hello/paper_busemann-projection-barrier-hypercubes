#!/usr/bin/env python3
"""
Standalone HEURISTIC IEEE-754 floating-point numerical illustration of the Continuous-p
Interval-Certification Theorem (Subsection 5.3, Theorem 5.10, Eq. (5.10), and Remark 5.11):
  IMPORTANT SCOPE NOTE: While Theorem 5.10 is a rigorous analytic theorem, this script evaluates
  all integrals, Schur complements, and finite-difference p-derivatives in IEEE-754 float64 with a
  heuristic 1.05x supremum safety factor across discrete interval samples (NOT outward-rounded
  interval arithmetic). It serves strictly as a reproducible floating-point numerical illustration
  of the overlapping mesh widths in 3D ([1.75000, 1.816309], 8 steps, all 4 H_3 circuits) and
  4D ([1.88000, 1.88572], 2 steps, E_64).
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.special import gamma as sp_gamma

DIR = os.path.dirname(os.path.abspath(__file__))
if DIR not in sys.path:
    sys.path.insert(0, DIR)

import verify_bp_aniso_schur_3d_4d as bp


def M_G_eq31(k, p0, p):
    """Theorem 5.10: Exact One-Sided Monotone G_p-Domination Factor M_G(p_0, p) for p >= p_0."""
    if p <= p0:
        return 1.0
    t1 = (max(0.0, k - p) / (p - 1.0)) * (1.0 / p0 - 1.0 / p)
    t2 = max(0.0, 1.0 / p0 - 0.5) * ((k - 1.0) * (p - p0)) / ((p - 1.0) * (p0 - 1.0))
    return (((p - 1.0) / (p0 - 1.0)) ** (k - 2)) * (k ** (t1 + t2))


def eq510_lower_bound(k, p0, p, delta0, R0, KM, KQ, KA, KAM):
    """Theorem 5.10 Eq.(5.10): Exact continuous-p lower bound on lambda_min(E_{B_p^k}^{circuit})."""
    Delta = p - p0
    if Delta < 0.0:
        return -1e9
    MG = M_G_eq31(k, p0, p)
    return (
        delta0
        - (MG - 1.0) * (R0 * R0)
        - (KQ + 2.0 * KA + 2.0 * KAM + 2.0 * MG * R0 * KM) * Delta
        - MG * (KM * KM) * (Delta * Delta)
    )


def solve_delta_cert(k, p0, delta0, R0, KM, KQ, KA, KAM, max_step=0.25):
    """Find largest Delta_cert in [0, max_step] where Theorem 5.10 / Eq. (5.10) stays >= 0 via bisection!"""
    if delta0 <= 0.0:
        return 0.0
    lo, hi = 0.0, max_step
    if eq510_lower_bound(k, p0, p0 + hi, delta0, R0, KM, KQ, KA, KAM) > 0.0:
        return hi
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if eq510_lower_bound(k, p0, p0 + mid, delta0, R0, KM, KQ, KA, KAM) > 0.0:
            lo = mid
        else:
            hi = mid
    return lo


def solve_fixed_M0_schur(Q_al, AW_h, M_flat, U, w_sig, alpha, h, Jc):
    """
    Solve Schur complement at p_0 and reconstruct the EXACT fixed optimal field M_0 = M_aniso(p_0) - J_*(p_0)!
    Verifies ||K_dual(M_0) - K_dual_schur|| < 1e-10!
    """
    sqw = np.sqrt(w_sig)
    FM = bp.to_G_frame_k(U, alpha, h, M_flat)
    C_WM = np.einsum("and,bnd,n->ab", AW_h, M_flat, w_sig); C_WM_sym = C_WM + C_WM.T
    G_MM = np.einsum("and,bnd,n->ab", FM, FM, w_sig); G_MM = 0.5 * (G_MM + G_MM.T)

    FJc = bp.to_G_frame_k(U, alpha, h, Jc)
    FJc_w = (FJc * sqw[None, :, None]).reshape(len(Jc), -1)
    H_G = FJc_w @ FJc_w.T; H_G = 0.5 * (H_G + H_G.T)
    AW_w = (AW_h * sqw[None, :, None]).reshape(len(AW_h), -1)
    Jc_w = (Jc * sqw[None, :, None]).reshape(len(Jc), -1)
    FM_w = (FM * sqw[None, :, None]).reshape(len(FM), -1)
    B_til = AW_w @ Jc_w.T + FM_w @ FJc_w.T

    evH, UH = np.linalg.eigh(H_G)
    mH = evH > 1e-11 * evH[-1]
    Hih = (UH[:, mH] / np.sqrt(evH[mH])[None, :]).T
    Bp = B_til @ Hih.T
    K_schur = 0.5 * ((Q_al - C_WM_sym - G_MM + Bp @ Bp.T) + (Q_al - C_WM_sym - G_MM + Bp @ Bp.T).T)

    # Optimal coefficients gamma_star (n_curls x d):
    gamma_star = (UH[:, mH] / evH[mH][None, :]) @ (UH[:, mH].T @ B_til.T)
    # Reconstruct fixed M_0 = M_flat - gamma_star^T @ Jc:
    M0 = M_flat - np.einsum("ca,cnd->and", gamma_star, Jc)
    FM0 = bp.to_G_frame_k(U, alpha, h, M0)
    C_W_M0 = np.einsum("and,bnd,n->ab", AW_h, M0, w_sig); C_W_M0_sym = C_W_M0 + C_W_M0.T
    G_M0 = np.einsum("and,bnd,n->ab", FM0, FM0, w_sig); G_M0 = 0.5 * (G_M0 + G_M0.T)
    K_check = 0.5 * ((Q_al - C_W_M0_sym - G_M0) + (Q_al - C_W_M0_sym - G_M0).T)
    chk_err = float(np.max(np.abs(K_check - K_schur)))
    assert chk_err < 1e-9, f"M_0 Schur reconstruction mismatch: {chk_err}"
    return K_check, M0, G_M0, int(np.sum(mH)), chk_err


# =============================================================================
# 1. 3D CONTINUOUS-p CHAIN (ALL 4/4 CIRCUITS: NS, C.25, C.50, C1.0!)
# =============================================================================
def _eval_3d_primitives(p, U, w_sig, Y3):
    al = (2.0 - p) / (p - 1.0)
    h, detA, X = bp.eval_bpk_geom(U, al)
    A_mat = bp.eval_A_mat_k(U, al, h)
    Q_al = 2.0 * np.einsum("kn,pn,ni,nj,n->kipj", Y3, Y3, X, X, w_sig * detA / h).reshape(21, 21)
    Q_al = 0.5 * (Q_al + Q_al.T)
    AW_h = np.einsum("n,kn,ndi->kind", 1.0 / h, Y3, A_mat).reshape(21, len(U), 3)
    M_aniso, _, M_diffs = bp.build_M_aniso_3d_allp(U, w_sig, al, return_M_diffs=True)
    return al, h, detA, Q_al, AW_h, M_aniso.reshape(21, len(U), 3), M_diffs


def _3d_circuit_mat(Wc, Mat21):
    M4 = Mat21.reshape(7, 3, 7, 3)
    H = np.einsum("aibj,kipj->akbp", Wc, M4).reshape(21, 21)
    return 0.5 * (H + H.T)


def run_3d_cont_p_chain(p_start=1.70, p_end=2.50, time_cap_s=220.0):
    t0 = time.time()
    print(f"\n=== PART 1: 3D RAW B_p^3 FLOAT64 HEURISTIC CONTINUOUS-p CHAIN [{p_start:.2f}, {p_end:.2f}] (ALL 4/4 CIRCUITS!) ===", flush=True)
    circs = bp.build_circuits_36()
    W_circs = {cn: sum(0.25 * np.einsum("ai,bj->aibj", B, B) for B in Bs) for cn, Bs in circs.items()}

    # High-accuracy 8-octant power-4 grid (n_oct=24 -> 4,608 nodes, vol_err ~ 1e-10!):
    U, w_sig = bp.make_8octant_s2_grid_pow(n_oct=24, p_pow=4)
    Y3 = bp.eval_H3_pure_3d(U)
    Yo_13, Go_13 = bp.sph_harm_at_normals([1, 3, 5, 7, 9, 11, 13], U)
    J_u105 = np.cross(U[None, :, :], Go_13)
    Yo_9, Go_9 = bp.sph_harm_at_normals([1, 3, 5, 7, 9], U)
    au = np.abs(U)

    def build_3d_curls(p0, al0, M_diffs):
        J_mon = bp.build_monomial_diff_curls_k(U, al0, max_deg=3)  # 60
        J_md = np.array(M_diffs, dtype=np.float64)                    # 15
        parts = [J_mon, J_md]
        if p0 >= 1.95:
            parts.append(J_u105)
            if p0 > 2.05:
                parts.append(bp.build_singular_pgt2_curls_k(U, -al0, max_deg=2))  # 90 singular curls!
        else:
            # Weighted curls beta_w = 0.5*(1+al0) + 0.15 (strictly G-finite for p0 < 2!):
            bw = 0.5 * (1.0 + al0) + 0.15
            wb = np.prod(au, axis=1) ** bw
            g_wb = (bw * wb)[:, None] * (1.0 / U - 3.0 * U)
            g_wY = wb[None, :, None] * Go_9 + Yo_9[:, :, None] * g_wb[None, :, :]
            parts.append(np.cross(U[None, :, :], g_wY))
            if al0 < 0.90:
                parts.append(J_u105)
        return np.vstack(parts)

    def eval_3d_derivs(s, h_fd=2e-4):
        al_s, h_s, _, _, AW_s, _, _ = _eval_3d_primitives(s, U, w_sig, Y3)
        _, _, _, Q_p, AW_p, M_p, _ = _eval_3d_primitives(s + h_fd, U, w_sig, Y3)
        _, _, _, Q_m, AW_m, M_m, _ = _eval_3d_primitives(s - h_fd, U, w_sig, Y3)
        dQ = (Q_p - Q_m) / (2.0 * h_fd)
        dAW = (AW_p - AW_m) / (2.0 * h_fd)
        dM = (M_p - M_m) / (2.0 * h_fd)
        FdM = bp.to_G_frame_k(U, al_s, h_s, dM)
        G_dM = np.einsum("and,bnd,n->ab", FdM, FdM, w_sig); G_dM = 0.5 * (G_dM + G_dM.T)
        return AW_s, dQ, dAW, dM, G_dM

    nodes = []
    p_cur = p_start
    step_idx = 0
    while p_cur < p_end - 1e-9 and (time.time() - t0) < time_cap_s:
        ts = time.time()
        al0, h0, detA0, Q0, AW0, M0_raw, M_diffs = _eval_3d_primitives(p_cur, U, w_sig, Y3)
        vol_num = float(np.sum(w_sig * detA0 * h0))
        vol_ex = 6.0 * (sp_gamma(1.0 + 1.0 / p_cur) ** 3) / (math.pi * sp_gamma(1.0 + 3.0 / p_cur))
        vol_err = abs(vol_num - vol_ex) / vol_ex

        Jc = build_3d_curls(p_cur, al0, M_diffs)
        K_dual0, M0_fix, G_M0, rnk, chk_err = solve_fixed_M0_schur(Q0, AW0, M0_raw, U, w_sig, al0, h0, Jc)

        # Estimate initial bracket [p_cur, p_hi] using derivatives at p_cur:
        AW_0, dQ_0, dAW_0, dM_0, G_dM_0 = eval_3d_derivs(p_cur)
        # Compute preliminary constants at p_cur to size bracket p_hi:
        def compute_circuit_consts(samples_deriv):
            # samples_deriv = list of (AW_s, dQ_s, dAW_s, dM_s, G_dM_s)
            per_c = {}
            for cn, Wc in W_circs.items():
                Kc = _3d_circuit_mat(Wc, K_dual0)
                delta0 = float(np.linalg.eigvalsh(Kc)[0])
                R0_sq = float(np.linalg.eigvalsh(_3d_circuit_mat(Wc, G_M0))[-1])
                R0 = math.sqrt(max(0.0, R0_sq))
                KM_sq = 0.0; KQ = 0.0; KA = 0.0; KAM = 0.0
                for AW_s, dQ_s, dAW_s, dM_s, G_dM_s in samples_deriv:
                    KM_sq = max(KM_sq, float(np.linalg.eigvalsh(_3d_circuit_mat(Wc, G_dM_s))[-1]))
                    KQ = max(KQ, float(np.max(np.abs(np.linalg.eigvalsh(_3d_circuit_mat(Wc, dQ_s))))))
                    C_dA_M0 = np.einsum("and,bnd,n->ab", dAW_s, M0_fix, w_sig)
                    C_dA_M0 = 0.5 * (C_dA_M0 + C_dA_M0.T)
                    KA = max(KA, float(np.max(np.abs(np.linalg.eigvalsh(_3d_circuit_mat(Wc, C_dA_M0))))))
                # K_AM over all (p_samp, s_samp) pairs:
                for AW_p, _, _, _, _ in samples_deriv:
                    for _, _, _, dM_s, _ in samples_deriv:
                        C_A_dM = np.einsum("and,bnd,n->ab", AW_p, dM_s, w_sig)
                        C_A_dM = 0.5 * (C_A_dM + C_A_dM.T)
                        KAM = max(KAM, float(np.max(np.abs(np.linalg.eigvalsh(_3d_circuit_mat(Wc, C_A_dM))))))
                # Apply 1.05 conservative sup safety factor across interval samples:
                KM = 1.05 * math.sqrt(max(0.0, KM_sq))
                KQ *= 1.05; KA *= 1.05; KAM *= 1.05
                dc = solve_delta_cert(3, p_cur, delta0, R0, KM, KQ, KA, KAM, max_step=0.25)
                per_c[cn] = {"delta0": delta0, "R0": R0, "KM": KM, "KQ": KQ, "KA": KA, "KAM": KAM, "Delta_cert": dc}
            return per_c

        pre = compute_circuit_consts([(AW_0, dQ_0, dAW_0, dM_0, G_dM_0)])
        dc_pre = min(v["Delta_cert"] for v in pre.values())
        if dc_pre <= 1e-5:
            print(f"    [STOP at p={p_cur:.5f}]: Delta_cert collapsed ({dc_pre:.2e})!", flush=True)
            break

        # Evaluate derivatives at 3 points across [p_cur, p_hi] where p_hi = min(p_end, p_cur + 0.92 * dc_pre):
        p_hi = min(p_end + 0.002, p_cur + 0.92 * dc_pre)
        p_mid = 0.5 * (p_cur + p_hi)
        s_mid = eval_3d_derivs(p_mid)
        s_hi = eval_3d_derivs(p_hi)
        fin = compute_circuit_consts([(AW_0, dQ_0, dAW_0, dM_0, G_dM_0), s_mid, s_hi])
        dc_min = min(v["Delta_cert"] for v in fin.values())
        bottleneck = min(fin, key=lambda cn: fin[cn]["Delta_cert"])
        step = min(p_hi - p_cur, 0.85 * dc_min)
        if step <= 1e-5:
            print(f"    [STOP at p={p_cur:.5f}]: verified step collapsed ({step:.2e})!", flush=True)
            break
        p_next = min(p_end, p_cur + step)
        # Verify strictly positive Theorem 5.10 / Eq. (5.10) margin at p_next for ALL 4 circuits!
        min_end_lb = min(eq510_lower_bound(3, p_cur, p_next, v["delta0"], v["R0"], v["KM"], v["KQ"], v["KA"], v["KAM"]) for v in fin.values())
        assert min_end_lb > 0.0 and dc_min > (p_next - p_cur)

        bn = fin[bottleneck]
        nodes.append({
            "j": step_idx, "p0": round(p_cur, 6), "p_next": round(p_next, 6), "Delta_cert": round(dc_min, 6),
            "overlap": round(dc_min - (p_next - p_cur), 6), "bottleneck": bottleneck,
            "min_end_lb": round(min_end_lb, 6), "vol_err": vol_err, "chk_err": chk_err, "rank": rnk,
            "bn_consts": {k: round(v, 5) for k, v in bn.items()},
        })
        print(
            f"    [3D j={step_idx:2d}] [{p_cur:.5f}, {p_next:.5f}] (Delta_cert={dc_min:.5f}, ovlp={dc_min-(p_next-p_cur):.5f}) "
            f"| bn={bottleneck:12s} (d0={bn['delta0']:.4f}, R0={bn['R0']:.3f}, KM={bn['KM']:.3f}, KQ={bn['KQ']:.3f}, KA={bn['KA']:.3f}, KAM={bn['KAM']:.3f}) "
            f"| end_lb={min_end_lb:+.4f} ({time.time()-ts:.1f}s)",
            flush=True,
        )
        p_cur = p_next
        step_idx += 1

    print(f"  >>> 3D CONTINUOUS-p HEURISTIC FLOAT64 CONTINUOUS-p CHAIN: [{p_start:.4f}, {p_cur:.4f}] in {len(nodes)} overlapping steps ({time.time()-t0:.1f}s)!!", flush=True)
    return {"p_start": p_start, "p_certified_end": round(p_cur, 6), "n_steps": len(nodes), "nodes": nodes, "elapsed_s": round(time.time() - t0, 2)}


# =============================================================================
# 2. 4D CONTINUOUS-p CHAIN (E_64!)
# =============================================================================
def run_4d_cont_p_chain(p_start=1.85, p_end=2.35, time_cap_s=260.0):
    t0 = time.time()
    print(f"\n=== PART 2: 4D RAW B_p^4 FLOAT64 HEURISTIC CONTINUOUS-p CHAIN [{p_start:.2f}, {p_end:.2f}] (E_64!) ===", flush=True)
    U, w_sig = bp.make_16orthant_s3_grid_pow(n_1d=9, p_pow=2)
    s3_bas = bp.build_pure_s3_poly_bases(U, w_sig)
    Y3 = bp.eval_s3_poly_and_grad(U, s3_bas["C_h3"], s3_bas["exps_13"], need_grad=False)
    Ye_chk, Ge_chk = bp.eval_s3_poly_and_grad(U, s3_bas["C_ev24"], s3_bas["exps_024"], need_grad=True)
    Y0 = np.ones((1, len(U)), dtype=np.float64); G0 = np.zeros((1, len(U), 4), dtype=np.float64)
    Phi_024 = np.vstack([Y0, Ye_chk]); G_024 = np.vstack([G0, Ge_chk])
    J_210 = bp.build_s3_curls_JB(U, Phi_024, G_024)
    au = np.abs(U)

    def _eval_4d_prim(p):
        al = (2.0 - p) / (p - 1.0)
        h, detA, X = bp.eval_bpk_geom(U, al)
        A_mat = bp.eval_A_mat_k(U, al, h)
        Q_al = 3.0 * np.einsum("kn,pn,ni,nj,n->kipj", Y3, Y3, X, X, w_sig * detA / h).reshape(64, 64)
        Q_al = 0.5 * (Q_al + Q_al.T)
        AW_h = np.einsum("n,kn,ndi->kind", 1.0 / h, Y3, A_mat).reshape(64, len(U), 4)
        M_aniso, _, M_diffs = bp.build_M_aniso_4d_allp(U, w_sig, al, s3_bas, return_diff_curls=True)
        return al, h, detA, Q_al, AW_h, M_aniso.reshape(64, len(U), 4), M_diffs

    def _build_4d_curls(p0, al0, M_diffs):
        J_md = np.array(M_diffs, dtype=np.float64)  # 60
        parts = [J_210, J_md]
        if p0 < 1.98:
            bw = 0.5 * (1.0 + al0) + 0.15
            wb = np.prod(au, axis=1) ** bw
            g_wb = (bw * wb)[:, None] * (1.0 / U - 4.0 * U)
            parts.append(bp.build_s3_curls_JB(U, wb[None, :] * Phi_024, wb[None, :, None] * G_024 + Phi_024[:, :, None] * g_wb[None, :, :]))
        elif p0 > 2.05:
            parts.append(bp.build_singular_pgt2_curls_k(U, -al0, max_deg=1))  # 90 singular curls!
        return np.vstack(parts)

    def _eval_4d_derivs(s, h_fd=3e-4):
        al_s, h_s, _, _, AW_s, _, _ = _eval_4d_prim(s)
        _, _, _, Q_p, AW_p, M_p, _ = _eval_4d_prim(s + h_fd)
        _, _, _, Q_m, AW_m, M_m, _ = _eval_4d_prim(s - h_fd)
        dQ = (Q_p - Q_m) / (2.0 * h_fd)
        dAW = (AW_p - AW_m) / (2.0 * h_fd)
        dM = (M_p - M_m) / (2.0 * h_fd)
        FdM = bp.to_G_frame_k(U, al_s, h_s, dM)
        G_dM = np.einsum("and,bnd,n->ab", FdM, FdM, w_sig); G_dM = 0.5 * (G_dM + G_dM.T)
        return AW_s, dQ, dAW, dM, G_dM

    nodes = []
    p_cur = p_start
    step_idx = 0
    while p_cur < p_end - 1e-9 and (time.time() - t0) < time_cap_s:
        ts = time.time()
        al0, h0, detA0, Q0, AW0, M0_raw, M_diffs = _eval_4d_prim(p_cur)
        vol_num = float(np.sum(w_sig * detA0 * h0))
        vol_ex = 4.0 * (16.0 * (sp_gamma(1.0 + 1.0 / p_cur) ** 4) / sp_gamma(1.0 + 4.0 / p_cur)) / (2.0 * math.pi * math.pi)
        vol_err = abs(vol_num - vol_ex) / vol_ex

        Jc = _build_4d_curls(p_cur, al0, M_diffs)
        K_dual0, M0_fix, G_M0, rnk, chk_err = solve_fixed_M0_schur(Q0, AW0, M0_raw, U, w_sig, al0, h0, Jc)

        delta0 = float(np.linalg.eigvalsh(K_dual0)[0])
        R0 = math.sqrt(max(0.0, float(np.linalg.eigvalsh(G_M0)[-1])))

        def compute_4d_consts(samples):
            KM_sq = 0.0; KQ = 0.0; KA = 0.0; KAM = 0.0
            for AW_s, dQ_s, dAW_s, dM_s, G_dM_s in samples:
                KM_sq = max(KM_sq, float(np.linalg.eigvalsh(G_dM_s)[-1]))
                KQ = max(KQ, float(np.max(np.abs(np.linalg.eigvalsh(dQ_s)))))
                C_dA = np.einsum("and,bnd,n->ab", dAW_s, M0_fix, w_sig); C_dA = 0.5 * (C_dA + C_dA.T)
                KA = max(KA, float(np.max(np.abs(np.linalg.eigvalsh(C_dA)))))
            for AW_p, _, _, _, _ in samples:
                for _, _, _, dM_s, _ in samples:
                    C_AdM = np.einsum("and,bnd,n->ab", AW_p, dM_s, w_sig); C_AdM = 0.5 * (C_AdM + C_AdM.T)
                    KAM = max(KAM, float(np.max(np.abs(np.linalg.eigvalsh(C_AdM)))))
            KM = 1.05 * math.sqrt(max(0.0, KM_sq))
            KQ *= 1.05; KA *= 1.05; KAM *= 1.05
            dc = solve_delta_cert(4, p_cur, delta0, R0, KM, KQ, KA, KAM, max_step=0.20)
            return {"delta0": delta0, "R0": R0, "KM": KM, "KQ": KQ, "KA": KA, "KAM": KAM, "Delta_cert": dc}

        s0 = _eval_4d_derivs(p_cur)
        pre = compute_4d_consts([s0])
        if pre["Delta_cert"] <= 1e-5:
            print(f"    [STOP 4D at p={p_cur:.5f}]: Delta_cert collapsed ({pre['Delta_cert']:.2e})!", flush=True)
            break
        p_hi = min(p_end + 0.002, p_cur + 0.90 * pre["Delta_cert"])
        s_hi = _eval_4d_derivs(p_hi)
        fin = compute_4d_consts([s0, s_hi])
        dc = fin["Delta_cert"]
        step = min(p_hi - p_cur, 0.85 * dc)
        if step <= 1e-5:
            print(f"    [STOP 4D at p={p_cur:.5f}]: verified step collapsed ({step:.2e})!", flush=True)
            break
        p_next = min(p_end, p_cur + step)
        end_lb = eq510_lower_bound(4, p_cur, p_next, fin["delta0"], fin["R0"], fin["KM"], fin["KQ"], fin["KA"], fin["KAM"])
        assert end_lb > 0.0 and dc > (p_next - p_cur)

        nodes.append({
            "j": step_idx, "p0": round(p_cur, 6), "p_next": round(p_next, 6), "Delta_cert": round(dc, 6),
            "overlap": round(dc - (p_next - p_cur), 6), "end_lb": round(end_lb, 6),
            "vol_err": vol_err, "chk_err": chk_err, "rank": rnk,
            "consts": {k: round(v, 5) for k, v in fin.items()},
        })
        print(
            f"    [4D j={step_idx:2d}] [{p_cur:.5f}, {p_next:.5f}] (Delta_cert={dc:.5f}, ovlp={dc-(p_next-p_cur):.5f}) "
            f"| d0={fin['delta0']:.4f}, R0={fin['R0']:.3f}, KM={fin['KM']:.3f}, KQ={fin['KQ']:.3f}, KA={fin['KA']:.3f}, KAM={fin['KAM']:.3f} "
            f"| end_lb={end_lb:+.4f} ({time.time()-ts:.1f}s)",
            flush=True,
        )
        p_cur = p_next
        step_idx += 1

    print(f"  >>> 4D CONTINUOUS-p HEURISTIC FLOAT64 CONTINUOUS-p CHAIN: [{p_start:.4f}, {p_cur:.4f}] in {len(nodes)} overlapping steps ({time.time()-t0:.1f}s)!!", flush=True)
    return {"p_start": p_start, "p_certified_end": round(p_cur, 6), "n_steps": len(nodes), "nodes": nodes, "elapsed_s": round(time.time() - t0, 2)}


def main():
    t0 = time.time()
    print("=== VERIFICATION SUITE: UNCOUNTABLE CONTINUOUS-p INTERVAL CERTIFICATION (Theorem 5.10, Eq.(5.10), Remark 5.11) ===", flush=True)
    # Exact Theorem 5.10 benchmark self-check:
    mg_chk = M_G_eq31(3, 2.0, 2.01)
    print(f"  [Theorem 5.10 M_G(k=3, 2.0, 2.01) Check]: {mg_chk:.6f} (exact theory 1.01271 <= 1.0128)!", flush=True)
    assert abs(mg_chk - 1.01271) < 1e-4

    r3 = run_3d_cont_p_chain(p_start=1.75, p_end=2.50, time_cap_s=210.0)
    r4 = run_4d_cont_p_chain(p_start=1.88, p_end=2.25, time_cap_s=260.0)
    summary = {
        "M_G_check_3_2_201": mg_chk,
        "chain_3d": r3,
        "chain_4d": r4,
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(DIR, "bp_cont_p_heuristic_run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== VERIFICATION SUITE DONE in {summary['total_elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
