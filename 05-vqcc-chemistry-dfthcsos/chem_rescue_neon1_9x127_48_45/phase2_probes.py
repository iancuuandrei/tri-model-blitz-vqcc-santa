# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Fast Probes (<300 MB RSS, CPU-only) on 9_127_48_fit2:
Probe A: Cross-row paired moves (exact 2-row cancellation across all 9 groups).
Probe B: Row removal cost + dead-row teleportation into top negative eigenmode of E.
Probe C: 1-group continuous unlock headroom (unlock group r=0, 127 rows, freeze groups 1..8).
Probe D: Top-edges continuous unlock headroom (unlock edges k=0..6 across all 1143 rows).
"""
import os
import sys
import math
import time
import gc
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np
from scipy.optimize import minimize

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss

N = 76
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0


def unpack(z):
    h = np.empty(z.shape[:-1] + (N, N), dtype=np.float64)
    h[..., I, J] = h[..., J, I] = z / SCALE
    return h


def decode_th(th, edges):
    v = np.zeros((len(th), N), dtype=np.float64)
    v[:, 0] = 1.0
    for k, (p, c) in enumerate(edges):
        t = th[:, k]
        vp = v[:, p].copy()
        v[:, c] = vp * np.sin(t)
        v[:, p] = vp * np.cos(t)
    return v


def proj_u(u):
    return u[..., I] * u[..., J] * SCALE


def chart_fwd_bwd(th, edges, gu):
    c, s = np.cos(th), np.sin(th)
    u = np.zeros((len(th), N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th)
    for k, (a, b) in enumerate(edges):
        amp[:, k] = u[:, a]
        u[:, a], u[:, b] = c[:, k] * amp[:, k], s[:, k] * amp[:, k]
    v = gu.copy()
    g = np.empty_like(th)
    for k in reversed(range(N - 1)):
        a, b = edges[k]
        g[:, k] = amp[:, k] * (c[:, k] * v[:, b] - s[:, k] * v[:, a])
        v[:, a] = c[:, k] * v[:, a] + s[:, k] * v[:, b]
    return g


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    path = UPSTREAM / "exports" / "9_127_48_fit2.npz"
    with np.load(path, allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    r, b, c = w.shape
    q2 = q[N:]
    th0 = q2.astype(np.float64) * STEP
    u = decode_th(th0, edges).reshape(r, b, N)
    P = proj_u(u)
    Y = (w.transpose(0, 2, 1) @ P).reshape(-1, D)
    E = Y.T @ Y - M
    e2_0 = float(np.linalg.norm(E))
    e2_sq0 = e2_0 * e2_0
    print(f"START 9_127_48_fit2: e2={1000*e2_0:.6f} mHa (e2^2={e2_sq0*1e6:.4f} mHa^2), RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # ==========================================================
    # PROBE A: Cross-Row Paired Moves (Exact 2-Row Cancellation)
    # ==========================================================
    # Pick top 800 high-gradient single moves (with NO compensation first, exact rank-2 delta_i + delta_j)
    a_all = (w @ Y.reshape(r, c, D)).reshape(-1, D)  # (1143, D)
    mu_all = np.sum(w * w, axis=-1).ravel()          # (1143,)
    h_all = np.sum(a_all * a_all, axis=-1)           # (1143,)

    gY = (Y @ E).reshape(r, c, D)
    gP = (w @ gY).reshape(-1, D)
    gu = np.empty((r * b, N), dtype=np.float64)
    uf = u.reshape(-1, N)
    for idx in range(r * b):
        gu[idx] = 2.0 * (unpack(gP[idx]) @ uf[idx])
    gt = chart_fwd_bwd(th0, edges, gu) * (4.0 * STEP)  # linear d(e2^2) per +1 step

    # Pick top 700 (row, col, sign) by |gt| (the stiffest moves whose self-energy blocked 1-opt!)
    abs_gt = np.abs(gt).ravel()
    top_flat = np.argsort(-abs_gt)[:700]
    m_rows = (top_flat // 75).astype(int)
    m_cols = (top_flat % 75).astype(int)
    m_steps = np.where(gt.ravel()[top_flat] > 0, -1, 1)

    # Build d_m = p'_m - p_m for all 700 moves
    th_m = th0[m_rows].copy()
    th_m[np.arange(len(top_flat)), m_cols] += m_steps * STEP
    u_m = decode_th(th_m, edges)
    p_m = proj_u(u_m)
    Pf = P.reshape(-1, D)
    d_mat = p_m - Pf[m_rows]  # (700, D)
    a_m = a_all[m_rows]       # (700, D)
    mu_m = mu_all[m_rows]
    h_m = h_all[m_rows]

    # Exact single-move delta_f for each of the 700 moves
    Ed_mat = d_mat @ E  # (700, D)
    lin = np.sum(Ed_mat * a_m, axis=1)
    dEd = np.sum(Ed_mat * d_mat, axis=1)
    dd = np.sum(d_mat * d_mat, axis=1)
    ab = np.sum(d_mat * a_m, axis=1)
    df1 = 4.0 * lin + 2.0 * mu_m * dEd + 2.0 * h_m * dd + 2.0 * (ab + mu_m * dd) ** 2 - (mu_m * dd) ** 2

    # Exact cross-term between move i and move j (for DIFFERENT rows, AND different groups first;
    # for same group r, Y_r also has cross term w_i.w_j * d_i d_j^T, let's check both!)
    # Cross-group exact: Delta_i = a_i d_i^T + d_i a_i^T + mu_i d_i d_i^T
    # 2 <Delta_i, Delta_j> = 4 (a_i.a_j)(d_i.d_j) + 4 (a_i.d_j)(d_i.a_j)
    #                      + 4 mu_i (d_i.a_j)(d_i.d_j) + 4 mu_j (a_i.d_j)(d_i.d_j)
    #                      + 2 mu_i mu_j (d_i.d_j)^2
    AA = a_m @ a_m.T
    DD = d_mat @ d_mat.T
    AD = a_m @ d_mat.T  # AD[i,j] = a_i . d_j
    cross = (
        4.0 * AA * DD
        + 4.0 * AD * AD.T
        + 4.0 * mu_m[:, None] * AD.T * DD
        + 4.0 * mu_m[None, :] * AD * DD
        + 2.0 * (mu_m[:, None] * mu_m[None, :]) * (DD * DD)
    )
    pair_df = df1[:, None] + df1[None, :] + cross
    # Mask out same-group pairs so formula is 100% EXACT (different groups have zero Y_r cross-term!)
    grp = m_rows // b
    same_grp = grp[:, None] == grp[None, :]
    pair_df[same_grp] = 1e9
    pair_df[np.tril_indices(len(top_flat))] = 1e9
    n_imp_pairs = int(np.sum(pair_df < -1e-11))
    min_idx = np.unravel_index(int(np.argmin(pair_df)), pair_df.shape)
    min_val = float(pair_df[min_idx]) * 1e6
    print(
        f"PROBE_A (700 stiffest moves, cross-group exact pairs): "
        f"single_min={df1.min()*1e6:+.5f} mHa^2, improving_cross_pairs={n_imp_pairs}, "
        f"best_pair_df={min_val:+.5f} mHa^2 "
        f"(rows {m_rows[min_idx[0]]}[k={m_cols[min_idx[0]]}] + {m_rows[min_idx[1]]}[k={m_cols[min_idx[1]]}], "
        f"singles={df1[min_idx[0]]*1e6:+.4f}, {df1[min_idx[1]]*1e6:+.4f}, cross={cross[min_idx]*1e6:+.4f})",
        flush=True,
    )
    if n_imp_pairs > 0:
        flat_best = np.argsort(pair_df.ravel())[:10]
        for fi in flat_best:
            ii, jj = divmod(int(fi), len(top_flat))
            if pair_df[ii, jj] >= -1e-11:
                break
            print(
                f"  cross-pair: r{m_rows[ii]}[k={m_cols[ii]},s={m_steps[ii]:+d}] + "
                f"r{m_rows[jj]}[k={m_cols[jj]},s={m_steps[jj]:+d}] -> "
                f"df={pair_df[ii,jj]*1e6:+.5f} (s1={df1[ii]*1e6:+.4f}, s2={df1[jj]*1e6:+.4f}, x={cross[ii,jj]*1e6:+.4f})",
                flush=True,
            )
    del AA, DD, AD, cross, pair_df, d_mat, Ed_mat, a_m
    gc.collect()

    # ==========================================================
    # PROBE B: Row Removal Cost (Are there dead/cheap rows?)
    # ==========================================================
    K = (u @ u.transpose(0, 2, 1)) ** 2
    invK = np.linalg.inv(K)
    # Wait: minimum perturbation to Y_r when row b is dropped = ||w_b||^2 / (invK[r, b, b]) ...
    # More precisely, Y_r' = Y_r - w_b * e_b^T where e_b = (invK_r P_r)_b / sqrt(invK_{bb}) has ||e_b||=1!
    # Wait: actually projecting Y_r onto span(P_{r,-b}) removes component (w_b / invK_{bb}) * (invK_r P_r)_b,
    # whose norm^2 is ||w_b||^2 / invK_{bb}!
    rem_norm2 = np.empty((r, b), dtype=np.float64)
    for ri in range(r):
        rem_norm2[ri] = np.sum(w[ri] ** 2, axis=1) / np.diag(invK[ri])
    # Exact increase in ||E||_F^2 if we remove the 5 cheapest rows (setting their orthogonal component to 0)
    flat_rem = np.argsort(rem_norm2.ravel())
    print(
        f"PROBE_B (Row removal norm^2 ||w_b||^2 / invK_bb): "
        f"min={rem_norm2.min():.3e}, p5={np.percentile(rem_norm2,5):.3e}, "
        f"median={np.median(rem_norm2):.3e}, max={rem_norm2.max():.3e}",
        flush=True,
    )
    for idx_r in flat_rem[:5]:
        ri, bi = divmod(int(idx_r), b)
        # Compute exact delta ||E||_F^2 when removing row bi (with optimal compensation on remaining 126 rows)
        e_vec = (invK[ri, bi] @ P[ri]) / math.sqrt(invK[ri, bi, bi])
        c_vec = w[ri, bi] / math.sqrt(invK[ri, bi, bi])  # Y_r -> Y_r - c_vec e_vec^T
        # Delta = -(a_rem e^T + e a_rem^T) + ||c||^2 e e^T where a_rem = c^T Y_r
        a_rem = c_vec @ Y.reshape(r, c, D)[ri]
        mu_rem = float(c_vec @ c_vec)
        Ee = E @ e_vec
        df_rem = (
            -4.0 * float(Ee @ a_rem)
            + 2.0 * mu_rem * float(Ee @ e_vec)
            + 2.0 * float(a_rem @ a_rem)
            + 2.0 * (float(e_vec @ a_rem) - mu_rem) ** 2
            - mu_rem * mu_rem
        )
        print(f"  cheapest row ({ri},{bi}): ||w||^2={np.sum(w[ri,bi]**2):.3e}, invK_bb={invK[ri,bi,bi]:.2f}, exact_drop_df={df_rem*1e6:+.5f} mHa^2", flush=True)

    # ==========================================================
    # PROBE C: 1-Group Continuous Unlock Headroom (Group r=0)
    # ==========================================================
    # Freeze groups 1..8, optimize (th_0, W_0) continuously!
    Y0 = Y.reshape(r, c, D)[0].copy()
    E_rest = E - Y0.T @ Y0  # Wait: avoid allocating another 68MB if possible -> use E in-place!
    # E_rest = E - Y0^T Y0 (done in-place on E_rest? Let's keep E intact, only 1 extra 68 MB -> still <350 MB)
    del E
    gc.collect()
    E_rest = Y.T @ Y - M - Y0.T @ Y0
    base_norm2 = float(np.sum(E_rest * E_rest))

    def grp_fg(x):
        th_g = x[: b * 75].reshape(b, 75)
        w_g = x[b * 75 :].reshape(b, c)
        ug = decode_th(th_g, edges)
        Pg = proj_u(ug)
        Yg = w_g.T @ Pg  # (c, D)
        GY = Yg @ E_rest  # (c, D)
        Gram = Yg @ Yg.T  # (c, c)
        f = base_norm2 + 2.0 * float(np.sum(GY * Yg)) + float(np.sum(Gram * Gram))
        dY = 4.0 * (GY + Gram @ Yg)  # (c, D)
        dw = Pg @ dY.T
        dP = w_g @ dY  # (b, D)
        du = np.empty((b, N), dtype=np.float64)
        for bi in range(b):
            du[bi] = 2.0 * (unpack(dP[bi]) @ ug[bi])
        dth = chart_fwd_bwd(th_g, edges, du)
        return f * 1e6, np.concatenate([dth.ravel(), dw.ravel()]) * 1e6

    x0 = np.concatenate([th0[:b].ravel(), w[0].ravel()])
    f_start, _ = grp_fg(x0)
    t_c = time.perf_counter()
    res_c = minimize(grp_fg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=80, maxcor=15, ftol=1e-13))
    print(
        f"PROBE_C (1-group r=0 continuous unlock, 80 L-BFGS iters in {time.perf_counter()-t_c:.1f}s): "
        f"e2^2 {f_start:.4f} -> {res_c.fun:.4f} mHa^2 (gain={f_start-res_c.fun:+.4f} mHa^2; "
        f"e2 {math.sqrt(f_start):.5f} -> {math.sqrt(res_c.fun):.5f} mHa)",
        flush=True,
    )
    # Also test: ONLY W_0 fixed, ONLY th_0 unlocked vs BOTH unlocked!
    del E_rest
    gc.collect()

    # ==========================================================
    # PROBE D: Top-7 Edges (k=0..6) Continuous Unlock Across ALL 1143 Rows!
    # ==========================================================
    # Only 1143 * 7 = 8,001 variables (freezing k=7..74 and W)!
    def topedges_fg(x):
        th_all = th0.copy()
        th_all[:, :7] = x.reshape(r * b, 7)
        u_all = decode_th(th_all, edges).reshape(r, b, N)
        P_all = proj_u(u_all)
        Y_all = (w.transpose(0, 2, 1) @ P_all).reshape(-1, D)
        E_cur = Y_all.T @ Y_all - M
        f = float(np.sum(E_cur * E_cur))
        gY_c = (Y_all @ E_cur).reshape(r, c, D)
        gP_c = (w @ gY_c).reshape(-1, D)
        gu_c = np.empty((r * b, N), dtype=np.float64)
        uf_c = u_all.reshape(-1, N)
        for idx in range(r * b):
            gu_c[idx] = 2.0 * (unpack(gP_c[idx]) @ uf_c[idx])
        gt_c = 4.0 * chart_fwd_bwd(th_all, edges, gu_c)[:, :7]
        return f * 1e6, gt_c.ravel() * 1e6

    t_d = time.perf_counter()
    res_d = minimize(topedges_fg, th0[:, :7].ravel().copy(), jac=True, method="L-BFGS-B", options=dict(maxiter=40, maxcor=10))
    print(
        f"PROBE_D (Top-7 edges k=0..6 continuous unlock across ALL 1143 rows, W fixed, 40 iters in {time.perf_counter()-t_d:.1f}s): "
        f"e2^2 {e2_sq0*1e6:.4f} -> {res_d.fun:.4f} mHa^2 (gain={e2_sq0*1e6-res_d.fun:+.4f} mHa^2; "
        f"e2 {1000*e2_0:.5f} -> {math.sqrt(res_d.fun):.5f} mHa)",
        flush=True,
    )
    print(f"DONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
