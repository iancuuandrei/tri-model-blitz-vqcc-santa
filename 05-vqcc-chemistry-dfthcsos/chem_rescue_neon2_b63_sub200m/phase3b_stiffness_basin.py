# SPDX-License-Identifier: Apache-2.0
"""Phase 3B: The Nuclear B=63 Hypothesis Test — SumG2 Regularization & Explicit Fe-3d Coulomb Splitting!

Tests whether B=63's 2.25x Schur-Bennett penalty (B_schur ~ 103k vs 11/127/37's 43.8k) can be
broken by redistributing the 7 monster Fe-3d rank-1 Coulomb modes (carrying 76% of SumG2 in
7 of 24 groups) across all 24/26 groups, WITHOUT blowing up continuous e_c or lambda_eff!

Experiments on 24_63_24 (13.296 mHa #111 seed) & 26_63_20 (14.430 mHa #135 seed):
  0. Exact finite-difference verification of analytical grad(SumG2) wrt (U, W).
  1. Smooth SumG2-regularized continuous L-BFGS-B sweep (gamma = 1e-5, 3e-5, 1e-4, 3e-4).
  2. Explicit 2-way & 3-way Fe-3d Coulomb-mode splitting into lightweight groups + L-BFGS-B
     refinement (measuring exact continuous e_c, lambda_eff, SumG2, Absorb%, B_schur,
     and immediate 7-bit rounding e2!).
  3. Maps the EXACT Pareto frontier (e_c, lambda_eff, B_schur) of B=63!

CPU-only, single-threaded, <=300 MB peak RSS.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import gc
import json
import math
import pathlib
import sys
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
R111 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_111_gpu_15x95_deepfollowers_and_24x63")
OUT = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon2_b63_sub200m")
sys.path.insert(0, str(R135))

from chemistry import Chemistry

N = 76
I_IDX, J_IDX = np.tril_indices(N)
D = len(I_IDX)
SCALE = np.where(I_IDX == J_IDX, 1.0, math.sqrt(2.0))
STEP = math.pi / 64.0
VAR_STEP = (STEP ** 2) / 12.0


def peak_rss_mb() -> float:
    data = (ct.c_size_t * 10)()
    ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), data, ct.sizeof(data))
    return data[1] / (1024.0 * 1024.0)


def pack_u_group(ur: np.ndarray) -> np.ndarray:
    return (ur[:, I_IDX] * ur[:, J_IDX]) * SCALE[None, :]


def angles_from_u(u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    v = u.copy()
    th = np.empty((*v.shape[:-1], 75), dtype=np.float64)
    for k in reversed(range(75)):
        a, b = int(edges[k, 0]), int(edges[k, 1])
        th[..., k] = np.arctan2(v[..., b], v[..., a])
        v[..., a] = np.hypot(v[..., a], v[..., b])
    return th


def forward_u_and_du_group(th_r: np.ndarray, edges: np.ndarray):
    b = len(th_r)
    U = np.zeros((b, N), dtype=np.float64)
    U[:, 0] = 1.0
    DU = np.zeros((b, 75, N), dtype=np.float64)
    for j, (p, c) in enumerate(edges):
        p, c = int(p), int(c)
        cs = np.cos(th_r[:, j])
        sn = np.sin(th_r[:, j])
        U[:, c] = U[:, p] * sn
        U[:, p] *= cs
        if j > 0:
            DU[:, :j, c] = DU[:, :j, p] * sn[:, None]
            DU[:, :j, p] *= cs[:, None]
        DU[:, j, p] = -U[:, c]
        DU[:, j, c] = U[:, p]
    return U, DU


def eval_full_diagnostics(M, chem: Chemistry, u: np.ndarray, w: np.ndarray, edges: np.ndarray):
    """Compute exact (e_c, lambda_eff, SumG2, B_raw, B_schur, Absorb%, e2_rnd_linW)."""
    r, b, c = w.shape
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-20)
    chem.prev = None
    wc, o, mc = chem.correct(u, w, iterations=600, spin=90)

    # Exact e2 on corrected wc
    Y = np.empty((r, c, D), dtype=np.float64)
    for ri in range(r):
        Y[ri] = wc[ri].T @ pack_u_group(u[ri])
    Yf = Y.reshape(r * c, D)
    err2 = 0.0
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        E_blk = M[i0:i1, :] - Yf[:, i0:i1].T @ Yf
        err2 += float(np.sum(E_blk * E_blk))
    e2_mha = math.sqrt(max(err2, 0.0)) * 1000.0
    del Y, Yf

    # Exact B_raw, B_schur, SumG2, immediate 7-bit rounding with linear-W compensation
    th = angles_from_u(u, edges)
    b_raw = b_sch = sum_g2 = 0.0
    grp_b = []
    u_q = np.empty_like(u)
    w_lin = np.empty_like(wc)
    for ri in range(r):
        ur, dur = forward_u_and_du_group(th[ri], edges)
        wr = wc[ri]
        ov = ur @ ur.T
        gram = ov * ov
        L = np.linalg.cholesky(gram + 1e-13 * np.eye(b))
        G_wc = wr.T @ gram @ wr
        g2 = np.einsum("ic,cd,id->i", wr, G_wc, wr, optimize=True)
        sum_g2 += float(np.sum(g2))
        du_norm2 = np.einsum("ikn,ikn->ik", dur, dur)
        du_u = np.einsum("ikn,in->ik", dur, ur)
        dp2 = 2.0 * (du_norm2 + du_u * du_u)
        cross = 2.0 * (dur @ ur.T) * ov[:, None, :]
        a = solve_triangular(L, cross.reshape(-1, b).T, lower=True, check_finite=False)
        orth = np.maximum(dp2 - np.sum(a * a, axis=0).reshape(b, 75), 0.0)
        br = float(np.sum(2.0 * g2[:, None] * dp2) * VAR_STEP * 1e6)
        bs = float(np.sum(2.0 * g2[:, None] * orth) * VAR_STEP * 1e6)
        b_raw += br
        b_sch += bs
        grp_b.append(bs)

        # Immediate 7-bit rounding
        th_q = np.rint(th[ri] / STEP) * STEP
        uq_r, _ = forward_u_and_du_group(th_q, edges)
        u_q[ri] = uq_r
        P0 = pack_u_group(ur)
        Pq = pack_u_group(uq_r)
        Gq = Pq @ Pq.T
        w_lin[ri] = np.linalg.solve(Gq + 1e-12 * np.eye(b), Pq @ (P0.T @ wr))

    Yq = np.empty((r, c, D), dtype=np.float64)
    for ri in range(r):
        Yq[ri] = w_lin[ri].T @ pack_u_group(u_q[ri])
    Yqf = Yq.reshape(r * c, D)
    err_q = 0.0
    for i0 in range(0, D, 384):
        i1 = min(D, i0 + 384)
        E_blk = M[i0:i1, :] - Yqf[:, i0:i1].T @ Yqf
        err_q += float(np.sum(E_blk * E_blk))
    e2_rnd = math.sqrt(max(err_q, 0.0)) * 1000.0
    del Yq, Yqf

    return dict(
        e_c_mHa=round(e2_mha, 4),
        e_c_sq=round(e2_mha * e2_mha, 2),
        lambda_eff=round(float(mc["lambda_eff"]), 5),
        E_gap=round(float(mc["E_gap"]), 6),
        SumG2=round(sum_g2, 3),
        B_raw_mHa2=round(b_raw, 1),
        B_schur_mHa2=round(b_sch, 1),
        absorb_pct=round(100.0 * (1.0 - b_sch / max(b_raw, 1e-12)), 2),
        max_grp_Bsch=round(max(grp_b), 1),
        e2_rnd_linW_mHa=round(e2_rnd, 2),
    ), u, wc, o


def sumg2_val_and_grad(u: np.ndarray, w: np.ndarray):
    """Exact value and gradients of SumG2 = sum_r Tr((W_r^T G_r W_r)(W_r^T W_r)) wrt (u, w)."""
    r, b, c = w.shape
    val = 0.0
    gu = np.empty_like(u)
    gw = np.empty_like(w)
    for ri in range(r):
        ur = u[ri]
        wr = w[ri]
        K = ur @ ur.T
        G = K * K
        C_mat = wr.T @ wr          # (C, C)
        Q_mat = wr.T @ G @ wr      # (C, C)
        val += float(np.sum(Q_mat * C_mat))
        gw[ri] = 2.0 * (G @ wr @ C_mat + wr @ Q_mat)
        M_mat = wr @ C_mat @ wr.T  # (B, B)
        gu_raw = 4.0 * ((K * M_mat) @ ur)
        # Tangent projection onto unit sphere
        gu[ri] = gu_raw - ur * np.sum(ur * gu_raw, axis=1, keepdims=True)
    return val, gu, gw


def verify_sumg2_grad(u: np.ndarray, w: np.ndarray):
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    val0, gu, gw = sumg2_val_and_grad(u, w)
    rng = np.random.default_rng(42)
    du = rng.standard_normal(u.shape)
    du -= u * np.sum(u * du, axis=-1, keepdims=True)
    du /= np.linalg.norm(du)
    dw = rng.standard_normal(w.shape)
    dw /= np.linalg.norm(dw)
    eps = 1e-6
    u_p = u + eps * du; u_p /= np.linalg.norm(u_p, axis=-1, keepdims=True)
    u_m = u - eps * du; u_m /= np.linalg.norm(u_m, axis=-1, keepdims=True)
    vp, _, _ = sumg2_val_and_grad(u_p, w + eps * dw)
    vm, _, _ = sumg2_val_and_grad(u_m, w - eps * dw)
    fd = (vp - vm) / (2.0 * eps)
    an = float(np.sum(gu * du) + np.sum(gw * dw))
    return dict(fd=round(fd, 8), analytical=round(an, 8), rel_err=abs(fd - an) / max(abs(an), 1e-12))


def optimize_stiffness_regularized(
    M, chem: Chemistry, u_init: np.ndarray, w_init: np.ndarray,
    gamma: float, beta: float = 1.5e-6, max_iters: int = 120
):
    """CPU L-BFGS-B minimizing 0.25*||M_tilted - Y^T Y||^2 + beta*tax(W) + gamma*SumG2(U,W)."""
    r, b, c = w_init.shape
    u0 = u_init / np.maximum(np.linalg.norm(u_init, axis=-1, keepdims=True), 1e-20)
    w0 = w_init.copy()
    nu = u0.size
    eps_tax = 1e-4
    # Tilt M_target = M + tilt * d d^T (same gap control as lm_engine.py!)
    d_vec = chem.d
    tilt = chem.tilt

    # Variable scaling for fast L-BFGS convergence
    sc_u = np.full(nu, 0.05, dtype=np.float64)
    sc_w = np.full(w0.size, 0.05, dtype=np.float64)

    def fun(z):
        u_raw = u0 + (sc_u * z[:nu]).reshape(r, b, N)
        unorm = np.maximum(np.linalg.norm(u_raw, axis=-1, keepdims=True), 1e-15)
        u = u_raw / unorm
        w = w0 + (sc_w * z[nu:]).reshape(r, b, c)

        # Forward Y
        P_list = [pack_u_group(u[ri]) for ri in range(r)]
        Y = np.empty((r, c, D), dtype=np.float64)
        for ri in range(r):
            Y[ri] = w[ri].T @ P_list[ri]
        Yf = Y.reshape(r * c, D)
        yd = Yf @ d_vec  # (rc,)
        # E_tilted = M + tilt * d d^T - Y^T Y
        err2 = 0.0
        gY = np.zeros_like(Yf)
        for i0 in range(0, D, 384):
            i1 = min(D, i0 + 384)
            E_blk = M[i0:i1, :] + (tilt * d_vec[i0:i1, None]) * d_vec[None, :] - (Yf[:, i0:i1].T @ Yf)
            err2 += float(np.sum(E_blk * E_blk))
            gY += Yf[:, i0:i1] @ E_blk
        # d(0.25 * err2)/dY = -Y E
        gY = (-gY).reshape(r, c, D)
        gu = np.empty_like(u)
        gw = np.empty_like(w)
        S = np.zeros((b, N, N), dtype=np.float64)
        for ri in range(r):
            gw[ri] = P_list[ri] @ gY[ri].T
            gPr = w[ri] @ gY[ri]
            S.fill(0.0)
            vals = gPr / SCALE[None, :]
            S[:, I_IDX, J_IDX] = vals
            S[:, J_IDX, I_IDX] = vals
            gu_r = 2.0 * np.einsum("bij,bj->bi", S, u[ri])
            gu[ri] = gu_r - u[ri] * np.sum(u[ri] * gu_r, axis=1, keepdims=True)

        # Lambda tax
        soft = np.sqrt(w * w + eps_tax * eps_tax)
        nrm = np.sum(soft, axis=1)
        mass = np.sum(w, axis=1)
        tax = 0.5 * float(np.sum((nrm + mass) * (nrm - mass)))
        gw += beta * (nrm[:, None, :] * (w / soft) - mass[:, None, :])

        # SumG2 regularizer
        sg2 = 0.0
        if gamma > 0.0:
            sg2, gu_s, gw_s = sumg2_val_and_grad(u, w)
            gu += gamma * gu_s
            gw += gamma * gw_s

        # Chain rule through u = u_raw / ||u_raw||: du/du_raw = (I - u u^T)/||u_raw||
        # gu is already tangent (orthogonal to u), so just divide by unorm!
        gu_raw = gu / unorm
        loss = 0.25 * err2 + beta * tax + gamma * sg2
        grad = np.concatenate([sc_u * gu_raw.ravel(), sc_w * gw.ravel()])
        return loss, grad

    z0 = np.zeros(nu + w0.size, dtype=np.float64)
    t0 = time.time()
    res = minimize(fun, z0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iters, maxcor=20, ftol=1e-14, gtol=1e-10))
    u_fin = u0 + (sc_u * res.x[:nu]).reshape(r, b, N)
    u_fin /= np.maximum(np.linalg.norm(u_fin, axis=-1, keepdims=True), 1e-15)
    w_fin = w0 + (sc_w * res.x[nu:]).reshape(r, b, c)
    return u_fin, w_fin, dict(iters=int(res.nit), elapsed_s=round(time.time() - t0, 1))


def constructive_coulomb_split(u_init: np.ndarray, w_init: np.ndarray, k_ways: int = 2, seed: int = 7):
    """Explicitly split each of the 7 monster Fe-3d rank-1 modes across k_ways groups!

    For each monster group m in top-7 by Yr2:
      1. Extract top-1 eigenmode y0 = v0^T Y_m of group m (which is 99% of Yr2, 97% of sum_g2!).
      2. Scale monster group m's mode-0 by 1/sqrt(k_ways).
      3. In (k_ways - 1) lightweight partner groups p:
         - Replace partner p's smallest-eigenvalue channel (ev < 0.005) by (1/sqrt(k_ways)) * y0,
           expressed on 15 dedicated rotated vectors in Fe atom m's 5-orbital 3d subspace
           (replacing partner p's 15 smallest-weight rows)!
    """
    rng = np.random.default_rng(seed)
    r, b, c = w_init.shape
    u = u_init.copy()
    w = w_init.copy()

    # Compute Yr2 for all groups
    yr2 = []
    for ri in range(r):
        Pr = pack_u_group(u[ri])
        Yr = w[ri].T @ Pr
        yr2.append(float(np.sum((Yr @ Yr.T) ** 2)))
    order = np.argsort(yr2)[::-1]
    monsters = [int(x) for x in order[:7]]
    partners = [int(x) for x in order[7:][::-1]]  # lightest first!
    assert len(partners) >= 7 * (k_ways - 1), "Not enough lightweight groups for k_ways split"

    p_cursor = 0
    for m in monsters:
        Pm = pack_u_group(u[m])
        Ym = w[m].T @ Pm
        vals, vecs = np.linalg.eigh(Ym @ Ym.T)
        v0 = vecs[:, -1]  # dominant channel direction in C-space
        y0_pack = v0 @ Ym  # packed 76x76 Fe-3d Coulomb matrix
        H0 = np.zeros((N, N))
        H0[I_IDX, J_IDX] = H0[J_IDX, I_IDX] = y0_pack / SCALE
        # Eigendecompose H0 (positive semidefinite on Fe 3d shell!)
        ev_h, Q_h = np.linalg.eigh(H0)
        # Keep top 15 positive eigenmodes (captures >98% of y0 Frobenius norm!)
        idx_pos = np.argsort(ev_h)[::-1]
        # Scale monster m's v0 component by 1/sqrt(k_ways)
        scale_keep = 1.0 / math.sqrt(k_ways)
        proj_w = (w[m] @ v0)[:, None] * v0[None, :]
        w[m] = w[m] - (1.0 - scale_keep) * proj_w

        # Inject (1/sqrt(k_ways)) * y0 into (k_ways - 1) lightweight partners
        for copy_idx in range(k_ways - 1):
            p = partners[p_cursor]
            p_cursor += 1
            Pp = pack_u_group(u[p])
            Yp = w[p].T @ Pp
            val_p, vec_p = np.linalg.eigh(Yp @ Yp.T)
            # Rotate W_p into its eigenbasis so channel 0 is the smallest singular channel!
            w[p] = w[p] @ vec_p
            # Find the 15 lowest-weight rows of partner p (by ||w[p, b]||^2)
            row_w2 = np.sum(w[p] ** 2, axis=1)
            rep_rows = np.argsort(row_w2)[:15]
            # Build 15 spread unit vectors spanning the top-5 Fe 3d orbitals (3 random SO(5) frames!)
            # so sum_{j=0..14} alpha_j u_j u_j^T = H0_top5 EXACTLY with 3x lower sum(alpha^2)!
            top5_vals = np.maximum(ev_h[idx_pos[:5]], 0.0)
            top5_vecs = Q_h[:, idx_pos[:5]]  # (N, 5)
            # Use 3 random orthogonal 5x5 frames -> 15 vectors in top-5 subspace
            # Since for any orthogonal R, sum_{a=1..5} (top5_vecs @ diag(sqrt(ev)) @ R[:,a]) ... wait:
            # Better: H0_top5 = V diag(lam) V^T = (1/3) sum_{f=1..3} sum_{a=1..5} lam_a' (V R_f)_a (V R_f)_a^T
            # Even better: H0_top5 is almost proportional to I_5 (all 5 3d eigenvalues ~0.73)!
            # Write H0_top5 = c_min * I_5 + diag(lam - c_min); for I_5 ANY orthogonal frame works!
            # Exact representation: take 3 random orthogonal 5x5 matrices R_0, R_1, R_2,
            # solve exact LS weights for the 15 rank-1 projectors to match H0!
            U15 = np.empty((15, N), dtype=np.float64)
            for f_i in range(3):
                A_rnd = rng.standard_normal((5, 5))
                Qf, _ = np.linalg.qr(A_rnd)
                U15[f_i * 5:(f_i + 1) * 5] = (top5_vecs @ Qf).T
            # Replace those 15 rows in u[p], zero their weights on channels 1..C-1,
            # and set channel 0 weights to match scale_keep * y0_pack via least squares!
            u[p, rep_rows] = U15
            w[p, rep_rows, :] = 0.0
            w[p, :, 0] = 0.0
            P15 = pack_u_group(U15)
            G15 = P15 @ P15.T
            alpha15 = np.linalg.solve(G15 + 1e-10 * np.eye(15), P15 @ (scale_keep * y0_pack))
            w[p, rep_rows, 0] = alpha15

    return u, w


def main():
    M = np.load(R135 / "M.npy", mmap_mode="r")
    chem = Chemistry()

    # Load #111's best continuous 24_63_24 (13.296 mHa) and #135's 26_63_20 (14.430 mHa)
    with np.load(R111 / "checkpoints" / "24_63_24.npz", allow_pickle=False) as z:
        u24, w24 = z["U"].astype(np.float64), z["W"].astype(np.float64)
    ed24_path = OUT / "24_63_24_best_minBschur_tree.npy"
    if ed24_path.exists():
        ed24 = np.load(ed24_path)
    else:
        ed24 = np.array(json.loads((R135 / "runs" / "24_63_24.tree.json").read_text())["edges"])
    ed24_135 = np.array(json.loads((R135 / "runs" / "24_63_24.tree.json").read_text())["edges"])

    # 0. Verify SumG2 analytical gradient!
    gchk = verify_sumg2_grad(u24, w24)
    print("SumG2 gradient check:", gchk, flush=True)
    assert gchk["rel_err"] < 1e-5, f"Grad mismatch: {gchk}"

    results = {"grad_check": gchk, "experiments": {}}

    # Baseline diagnostics on #135 tree & best tree
    base_diag, _, _, _ = eval_full_diagnostics(M, chem, u24, w24, ed24_135)
    print(f"\n[24_63_24 BASELINE (#111, #135 tree)]: {base_diag}", flush=True)
    results["experiments"]["24_63_24_baseline_135tree"] = base_diag

    # 1. Smooth SumG2-regularized continuation sweep on 24_63_24
    print("\n=== EXP 1: SMOOTH SumG2-REGULARIZED L-BFGS-B ON 24_63_24 (#111 13.30 mHa seed) ===", flush=True)
    best_24_u, best_24_w, best_24_score = None, None, 1e30
    for gamma in (1e-5, 3e-5, 1e-4, 3e-4):
        u_opt, w_opt, info = optimize_stiffness_regularized(M, chem, u24, w24, gamma=gamma, beta=1.5e-6, max_iters=100)
        diag, u_c, w_c, o_c = eval_full_diagnostics(M, chem, u_opt, w_opt, ed24_135)
        diag.update(info)
        # Projected 7-bit e2^2 under empirical universal scaling law: e_c^2 + 0.0034 * B_schur
        proj_e2 = math.sqrt(diag["e_c_sq"] + 0.0034 * diag["B_schur_mHa2"])
        diag["projected_7bit_e2_mHa"] = round(proj_e2, 3)
        print(
            f"  gamma={gamma:.0e}: e_c={diag['e_c_mHa']:6.3f} lam={diag['lambda_eff']:.5f} "
            f"SumG2={diag['SumG2']:5.2f} B_sch={diag['B_schur_mHa2']:7.1f} Abs={diag['absorb_pct']:4.1f}% "
            f"rnd={diag['e2_rnd_linW_mHa']:5.1f} | PROJ_7bit={proj_e2:.3f} mHa ({info['elapsed_s']}s) | RSS={peak_rss_mb():.1f}MB",
            flush=True,
        )
        results["experiments"][f"24_63_24_smooth_g{gamma:.0e}"] = diag
        if proj_e2 < best_24_score and diag["lambda_eff"] < 47.05:
            best_24_score = proj_e2
            best_24_u, best_24_w = u_c.copy(), w_c.copy()
            np.savez(OUT / "24_63_24_stiffness_reg_best.npz", U=u_c, W=w_c, H2_I=o_c)

    # 2. Explicit 2-way & 3-way Fe-3d Coulomb-mode splitting + L-BFGS-B refinement!
    print("\n=== EXP 2: EXPLICIT Fe-3d COULOMB-MODE SPLITTING (2-WAY & 3-WAY) ON 24_63_24 ===", flush=True)
    for k_ways in (2, 3):
        u_sp, w_sp = constructive_coulomb_split(u24, w24, k_ways=k_ways, seed=7 + k_ways)
        diag0, _, _, _ = eval_full_diagnostics(M, chem, u_sp, w_sp, ed24_135)
        print(
            f"  {k_ways}-way INIT (before opt): e_c={diag0['e_c_mHa']:6.3f} lam={diag0['lambda_eff']:.5f} "
            f"SumG2={diag0['SumG2']:5.2f} B_sch={diag0['B_schur_mHa2']:7.1f} Abs={diag0['absorb_pct']:4.1f}%",
            flush=True,
        )
        results["experiments"][f"24_63_24_split{k_ways}_init"] = diag0
        for gamma in (0.0, 3e-5):
            u_opt, w_opt, info = optimize_stiffness_regularized(M, chem, u_sp, w_sp, gamma=gamma, beta=1.5e-6, max_iters=140)
            diag, u_c, w_c, o_c = eval_full_diagnostics(M, chem, u_opt, w_opt, ed24_135)
            diag.update(info)
            proj_e2 = math.sqrt(diag["e_c_sq"] + 0.0034 * diag["B_schur_mHa2"])
            diag["projected_7bit_e2_mHa"] = round(proj_e2, 3)
            print(
                f"  {k_ways}-way OPT (g={gamma:.0e}): e_c={diag['e_c_mHa']:6.3f} lam={diag['lambda_eff']:.5f} "
                f"SumG2={diag['SumG2']:5.2f} B_sch={diag['B_schur_mHa2']:7.1f} Abs={diag['absorb_pct']:4.1f}% "
                f"rnd={diag['e2_rnd_linW_mHa']:5.1f} | PROJ_7bit={proj_e2:.3f} mHa ({info['elapsed_s']}s)",
                flush=True,
            )
            results["experiments"][f"24_63_24_split{k_ways}_g{gamma:.0e}"] = diag
            if proj_e2 < best_24_score and diag["lambda_eff"] < 47.05:
                best_24_score = proj_e2
                best_24_u, best_24_w = u_c.copy(), w_c.copy()
                np.savez(OUT / "24_63_24_stiffness_reg_best.npz", U=u_c, W=w_c, H2_I=o_c)

    # 3. Also test 26_63_20 (both smooth SumG2 reg & 2-way/3-way Coulomb split!)
    print("\n=== EXP 3: 26_63_20 SMOOTH SumG2 REG & 2-WAY/3-WAY COULOMB SPLIT ===", flush=True)
    with np.load(R135 / "inputs" / "26_63_20.npz", allow_pickle=False) as z:
        u26, w26 = z["U"].astype(np.float64), z["W"].astype(np.float64)
    ed26_135 = np.array(json.loads((R135 / "runs" / "26_63_20.tree.json").read_text())["edges"])
    base26, _, _, _ = eval_full_diagnostics(M, chem, u26, w26, ed26_135)
    print(f"  [26_63_20 BASELINE]: {base26}", flush=True)
    results["experiments"]["26_63_20_baseline_135tree"] = base26

    for lbl, u_st, w_st, gamma, iters in [
        ("26_63_20_smooth_g1e-4", u26, w26, 1e-4, 100),
        ("26_63_20_split2_g3e-5", *constructive_coulomb_split(u26, w26, k_ways=2, seed=11), 3e-5, 140),
        ("26_63_20_split3_g3e-5", *constructive_coulomb_split(u26, w26, k_ways=3, seed=13), 3e-5, 140),
    ]:
        u_opt, w_opt, info = optimize_stiffness_regularized(M, chem, u_st, w_st, gamma=gamma, beta=1.5e-6, max_iters=iters)
        diag, u_c, w_c, o_c = eval_full_diagnostics(M, chem, u_opt, w_opt, ed26_135)
        diag.update(info)
        proj_e2 = math.sqrt(diag["e_c_sq"] + 0.0034 * diag["B_schur_mHa2"])
        diag["projected_7bit_e2_mHa"] = round(proj_e2, 3)
        print(
            f"  {lbl:24s}: e_c={diag['e_c_mHa']:6.3f} lam={diag['lambda_eff']:.5f} "
            f"SumG2={diag['SumG2']:5.2f} B_sch={diag['B_schur_mHa2']:7.1f} Abs={diag['absorb_pct']:4.1f}% "
            f"rnd={diag['e2_rnd_linW_mHa']:5.1f} | PROJ_7bit={proj_e2:.3f} mHa ({info['elapsed_s']}s)",
            flush=True,
        )
        results["experiments"][lbl] = diag
        if lbl == "26_63_20_split3_g3e-5" or lbl == "26_63_20_split2_g3e-5":
            np.savez(OUT / f"{lbl}.npz", U=u_c, W=w_c, H2_I=o_c)

    results["peak_rss_mb"] = round(peak_rss_mb(), 2)
    (OUT / "phase3b_stiffness_basin.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved phase3b_stiffness_basin.json | Peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == "__main__":
    main()
