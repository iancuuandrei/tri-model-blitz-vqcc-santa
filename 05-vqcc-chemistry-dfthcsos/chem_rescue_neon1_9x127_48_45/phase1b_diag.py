# SPDX-License-Identifier: Apache-2.0
"""Phase 1b: Low-RAM (<250 MB) Deep Diagnostic on 9/127/48 and 9/127/45.
1. Exact coupled (W, o) floor at fixed q (sweeping eta -> 0 and AIM -> 3.914900).
2. Full 85,725-angle 1-opt scan (properly ranked by Newton step, NO canonical clamp).
3. Single-row continuous relaxation headroom + 7-bit re-quantization test on top rows.
"""
import os
import sys
import math
import time
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np
from scipy.optimize import minimize, linear_sum_assignment

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from dfthcsos.scoreinfra import dfthc_math as dm
from table import gauge

N = 76
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0


def pack(h):
    return h[..., I, J] * SCALE


def unpack(z):
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., I, J] = h[..., J, I] = z / SCALE
    return h


def decode_u(q, edges):
    v = np.zeros((len(q), N), dtype=np.float64)
    v[:, 0] = 1.0
    for k, (p, c) in enumerate(edges):
        t = q[:, k].astype(np.float64) * STEP
        vp = v[:, p].copy()
        v[:, c] = vp * np.sin(t)
        v[:, p] = vp * np.cos(t)
    v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)
    return v


def angles_from_u(u, edges):
    v = u.copy()
    th = np.empty((len(v), N - 1), dtype=np.float64)
    for k in reversed(range(N - 1)):
        a, b = edges[k]
        th[:, k] = np.arctan2(v[:, b], v[:, a])
        v[:, a] = np.hypot(v[:, a], v[:, b])
    return th


def proj_u(u):
    return u[..., I] * u[..., J] * SCALE


def jacobian_row(q_row, edges):
    """Return J (75, 76) = du/dtheta for one row, and u (76,)."""
    th = q_row.astype(np.float64) * STEP
    c, s = np.cos(th), np.sin(th)
    r = np.zeros(N, dtype=np.float64)
    r[0] = 1.0
    Jmat = np.zeros((75, N), dtype=np.float64)
    for k, (a, b) in enumerate(edges):
        Jmat[:k, b] = s[k] * Jmat[:k, a]
        Jmat[:k, a] *= c[k]
        Jmat[k, a] = -s[k] * r[a]
        Jmat[k, b] = c[k] * r[a]
        r[a], r[b] = c[k] * r[a], s[k] * r[a]
    return Jmat, r


def run_diag(label, path, M, base, g0):
    print(f"\n================ {label} ({path.name}) ================", flush=True)
    with np.load(path, allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        H2_I = z["H2_I"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    r, b, c = w.shape
    o = H2_I - w.sum(axis=1)
    all_u = decode_u(q, edges)
    one = all_u[:N]
    u = all_u[N:].reshape(r, b, N)
    P = proj_u(u)
    Y = (w.transpose(0, 2, 1) @ P).reshape(-1, D)
    E = Y.T @ Y - M
    e2_0 = float(np.linalg.norm(E))
    print(f"START: e2={1000*e2_0:.6f} mHa (e2^2={e2_0**2*1e6:.4f} mHa^2), RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # 1. Compute EXACT 1st-order gradient & GN Hessian diag for ALL 85,725 angles
    # and rank by predicted quadratic improvement -gt^2 / (2*H_kk) AND exact delta at ±1!
    K = (u @ u.transpose(0, 2, 1)) ** 2
    invK = np.linalg.inv(K)
    gY = (Y @ E).reshape(r, c, D)
    gP = w @ gY
    gP_comp = gP - (gP @ P.transpose(0, 2, 1)) @ invK @ P
    a_all = w @ Y.reshape(r, c, D)
    mu_all = np.sum(w * w, axis=-1)
    h_all = np.sum(a_all * a_all, axis=-1)

    # Compute exact Newton-ranked score for all 85,725 angles (both raw and comp)
    q2 = q[N:]
    signed_q2 = ((q2.astype(int) + 64) % 128) - 64
    cand_list = []
    for ri in range(r):
        U_r = u[ri]
        K_r = U_r @ U_r.T
        inv_r = invK[ri]
        for bi in range(b):
            row = ri * b + bi
            Jmat, u_vec = jacobian_row(q2[row], edges)
            # gu_comp = 2 * unpack(gP_comp[ri, bi]) @ u_vec
            Hmat = unpack(gP_comp[ri, bi])
            gu = 2.0 * (Hmat @ u_vec)
            gt = (Jmat @ gu) * (4.0 * STEP)  # linear coeff for d(e2^2) per integer step
            # Exact Gauss-Newton diag for compensated step:
            # ||dp_k||^2 = 2 * ||J_k||^2; compensated removes ||inv_r^{1/2} (P_r dp_k)||^2
            # P_r dp_k = 2 * K_r[bi, :] * (U_r @ J_k)
            cross = 2.0 * (Jmat @ U_r.T) * K_r[bi][None, :]  # (75, b)
            sub = np.sum((cross @ inv_r) * cross, axis=1)
            j2 = np.sum(Jmat * Jmat, axis=1)
            # d(e2^2) ~ gt * s + Hdiag * s^2
            Hdiag = np.maximum(2.0 * j2 - sub, 1e-12) * (2.0 * h_all[ri, bi] * STEP * STEP)
            for s in (-1, 1):
                pred = gt * s + Hdiag * (s * s)
                best_k = np.flatnonzero(pred < -1e-10)
                for col in best_k:
                    cand_list.append((float(pred[col]), row, int(col), s))
    cand_list.sort()
    print(f"GN_SHORTLIST (all 85,725 angles, no clamp): {len(cand_list)} predicted-improving (row,col,step) moves", flush=True)

    # Evaluate EXACT compensated delta on top candidates (batched GEMM!)
    seen = []
    seen_set = set()
    for pred, row, col, step in cand_list:
        if (row, col) not in seen_set:
            seen_set.add((row, col))
            seen.append((row, col))
            if len(seen) >= 600:
                break
    exact_imp = []
    exact_imp_blk = []
    # Batch 600 * 4 = 2400 candidates in chunks of 256 to stay under 350 MB RSS
    all_cands = []
    for row, col in seen:
        for stp in (-2, -1, 1, 2):
            all_cands.append((row, col, stp))
    best_per_rc = {}
    for ch in range(0, len(all_cands), 256):
        chunk = all_cands[ch : ch + 256]
        qt = np.empty((len(chunk), 75), dtype=np.uint8)
        for idx_c, (row, col, stp) in enumerate(chunk):
            qt[idx_c] = q2[row]
            qt[idx_c, col] = (int(q2[row, col]) + stp) % 128
        u1 = decode_u(qt, edges)
        p1 = proj_u(u1)
        d_eff_mat = np.zeros((len(chunk), D), dtype=np.float64)
        valid = np.zeros(len(chunk), dtype=bool)
        for idx_c, (row, col, stp) in enumerate(chunk):
            ri, bi = divmod(row, b)
            d = p1[idx_c] - P[ri, bi]
            v = (d @ P[ri].T) @ invK[ri]
            den = 1.0 + v[bi]
            if den >= 0.05:
                d_eff_mat[idx_c] = (d - v @ P[ri]) / den
                valid[idx_c] = True
        Ed_mat = d_eff_mat @ E  # single fast GEMM!
        for idx_c, (row, col, stp) in enumerate(chunk):
            if not valid[idx_c]:
                continue
            ri, bi = divmod(row, b)
            d_eff = d_eff_mat[idx_c]
            Ed = Ed_mat[idx_c]
            a_vec = a_all[ri, bi]
            mu = mu_all[ri, bi]
            h_val = h_all[ri, bi]
            lin = float(Ed @ a_vec)
            dd = float(d_eff @ d_eff)
            ab = float(d_eff @ a_vec)
            dEd = float(Ed @ d_eff)
            df = 4.0 * lin + 2.0 * mu * dEd + 2.0 * h_val * dd + 2.0 * (ab + mu * dd) ** 2 - (mu * dd) ** 2
            prev = best_per_rc.get((row, col))
            if prev is None or df < prev[0]:
                best_per_rc[(row, col)] = (df, stp)
    for (row, col), (best_df, best_stp) in best_per_rc.items():
        if best_df < -1e-11:
            gm = -best_df * 1e6
            sq = int(signed_q2[row, col])
            is_blk = (sq == -32 and best_stp < 0) or (sq == 31 and best_stp > 0)
            exact_imp.append((gm, row, col, sq, best_stp, is_blk))
            if is_blk:
                exact_imp_blk.append((gm, row, col, sq, best_stp))
    exact_imp.sort(reverse=True)
    print(
        f"EXACT_1OPT_HITS (from top {len(seen)} GN pairs): total={len(exact_imp)}, "
        f"sum_gain={sum(x[0] for x in exact_imp):.4f} mHa^2; "
        f"boundary_blocked={len(exact_imp_blk)}, sum_blocked={sum(x[0] for x in exact_imp_blk):.4f} mHa^2",
        flush=True,
    )
    for x in exact_imp[:12]:
        print(f"  1-opt hit: row={x[1]:4d} col={x[2]:2d} q={x[3]:+3d} step={x[4]:+d} blk={x[5]} gain={x[0]:.5f} mHa^2", flush=True)

    # 2. Single-row CONTINUOUS relaxation headroom on sample of 12 rows (top 8 + 4 mid)
    row_lev = np.sum(gP_comp * gP_comp, axis=-1).ravel()
    top_rows = np.argsort(-row_lev)
    sample_rows = list(top_rows[:8]) + list(top_rows[50:54])
    cont_gains_top = []
    req_gains_top = []
    for idx_pos, row in enumerate(sample_rows):
        ri, bi = divmod(int(row), b)
        p0 = P[ri, bi]
        a_vec = a_all[ri, bi]
        mu = mu_all[ri, bi]
        h_val = h_all[ri, bi]
        inv_r = invK[ri]
        P_r = P[ri]
        Ea = E @ a_vec

        def row_obj_grad(u_raw):
            nrm = np.linalg.norm(u_raw)
            uu = u_raw / nrm
            p1 = proj_u(uu)
            d = p1 - p0
            v = (d @ P_r.T) @ inv_r
            den = 1.0 + v[bi]
            if den < 0.05:
                return 1e6, np.zeros_like(u_raw)
            d_eff = (d - v @ P_r) / den
            Ed = E @ d_eff
            lin = float(Ed @ a_vec)
            dd = float(d_eff @ d_eff)
            ab = float(d_eff @ a_vec)
            dEd = float(Ed @ d_eff)
            df = 4.0 * lin + 2.0 * mu * dEd + 2.0 * h_val * dd + 2.0 * (ab + mu * dd) ** 2 - (mu * dd) ** 2
            g_deff = (
                4.0 * Ea
                + 4.0 * mu * Ed
                + 4.0 * h_val * d_eff
                + 4.0 * (ab + mu * dd) * (a_vec + 2.0 * mu * d_eff)
                - 4.0 * (mu * mu * dd) * d_eff
            )
            g_d = (g_deff - ((g_deff @ P_r.T) @ inv_r) @ P_r - float(g_deff @ d_eff) * (inv_r[:, bi] @ P_r)) / den
            gu = 2.0 * (unpack(g_d) @ uu)
            gu = (gu - float(gu @ uu) * uu) / nrm
            return float(df * 1e6), gu * 1e6

        u0 = u[ri, bi].copy()
        res = minimize(row_obj_grad, u0, jac=True, method="L-BFGS-B", options=dict(maxiter=25, ftol=1e-12))
        u_opt = res.x / np.linalg.norm(res.x)
        gain_cont = -float(res.fun)
        th_opt = angles_from_u(u_opt[None], edges)[0]
        q_opt = (np.rint(th_opt / STEP).astype(int) % 128).astype(np.uint8)
        u_q = decode_u(q_opt[None], edges)[0]
        df_q, _ = row_obj_grad(u_q)
        gain_q = -df_q
        if idx_pos < 8:
            cont_gains_top.append(gain_cont)
            req_gains_top.append(gain_q)
        deg = math.degrees(math.acos(min(1.0, abs(float(u0 @ u_opt)))))
        hamm = int(np.sum((q_opt != q2[row])))
        print(
            f"  row={row:4d} (rank {idx_pos if idx_pos<8 else idx_pos+42:3d}): "
            f"cont_gain={gain_cont:+.4f} mHa^2, shift={deg:.2f} deg, direct_round_gain={gain_q:+.4f} mHa^2 (diff_cols={hamm})",
            flush=True,
        )
    print(
        f"TOP8_ROWS_CONT_SUMMARY: sum_cont_gain={sum(cont_gains_top):.3f} mHa^2, "
        f"mean={np.mean(cont_gains_top):.3f} mHa^2, max_direct_round={max(req_gains_top):+.4f} mHa^2",
        flush=True,
    )

    # 3. Fixed-q Coupled (W, o) floor check: eta -> 0 and AIM=3.914900
    import coupled as co
    from chemistry import Chemistry
    raw = Chemistry()
    raw.M = M
    raw.e = edges
    z_dict = dict(U=u.reshape(-1, N), W=w, H2_I=H2_I, tree_edges=edges, angle_words=q)
    for aim_val, eta_val, cut_val in ((3.914912, 0.0, 0.01995), (3.914900, 0.0, 0.01998)):
        co.AIM = aim_val
        model = co.Coupled(raw, z_dict)
        model.metric(18.0, 0.0004)
        def fg(x):
            return model.evaluate(x, 18.0, cut_val, eta_val, 8e-6)
        sol = minimize(fg, model.x0, jac=True, method="L-BFGS-B", options=dict(maxiter=160, maxls=20, maxcor=14, ftol=1e-14))
        wh, oh, info = model.evaluate(sol.x, output=True)
        print(
            f"  COUPLED_FIXED_Q (AIM={aim_val:.6f}, eta={eta_val:.0e}, cut={cut_val:.5f}): "
            f"e1={info['e1']:.6f}, e2={info['e2']:.6f}, leff={info['lam']:.6f}, nit={sol.nit}",
            flush=True,
        )


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(UPSTREAM / "context.npz") as z:
        base = z["base"].astype(np.float64)
        g0 = float(z["g0"])
    run_diag("9_127_48", UPSTREAM / "exports" / "9_127_48_fit2.npz", M, base, g0)
    run_diag("9_127_45", UPSTREAM / "exports" / "9_127_45_fit2.npz", M, base, g0)
    print(f"\nDONE in {time.perf_counter()-t0:.2f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
