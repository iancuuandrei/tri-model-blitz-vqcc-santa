# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Key Hypothesis Tests (<300 MB RSS, CPU-only) on 9_127_48_fit2:
Test 1: Preconditioned 1-Group Continuous Unlock + Progressive Re-Locking (Group r=0).
Test 2: Local Givens Tree Rotation Probe on top high-leverage internal splits.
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


def unpack_single(z):
    h = np.empty((N, N), dtype=np.float64)
    h[I, J] = h[J, I] = z / SCALE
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


def chart_fwd_amp_bwd(th, edges, gu):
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
    return g, amp


def build_E_inplace(E_buf, M, Y, skip_group=None, r=9, c=48):
    """Fill E_buf = sum_{g != skip_group} Y_g^T Y_g - M without allocating extra D x D buffers."""
    np.negative(M, out=E_buf)
    Yr = Y.reshape(r, c, D)
    for g in range(r):
        if g == skip_group:
            continue
        # E_buf += Yr[g].T @ Yr[g] using chunked outer update? Even simpler:
        # Use scipy.linalg.blas.dsyrk to add Yr[g].T @ Yr[g] IN-PLACE (only upper/lower, then mirror)!
        # Or chunked rows: (c x D) -> split D into 4 blocks of 732! Zero 68MB temp!
        Yg = Yr[g]
        for s0 in range(0, D, 512):
            s1 = min(D, s0 + 512)
            E_buf[s0:s1] += Yg[:, s0:s1].T @ Yg


def exact_refit_group_W(ug, w_old, E_rest):
    """Exact rank-C PSD optimal W_g minimizing ||Y_g^T Y_g + E_rest||_F^2 for fixed ug!
    Wait: min ||P_g^T W_g W_g^T P_g + E_rest||_F^2 = min ||P_g^T S P_g - (-E_rest)||_F^2!
    Solved EXACTLY in 1 eigensolve of size 127 x 127!!
    """
    b, c = w_old.shape
    Pg = proj_u(ug)  # (b, D)
    K = (ug @ ug.T) ** 2
    a, V = np.linalg.eigh(K)
    live = a > max(a) * 1e-11
    B = V[:, live] / np.sqrt(a[live])
    # Target projected onto span(Pg): -Pg @ E_rest @ Pg.T
    proj_T = -(Pg @ E_rest) @ Pg.T
    L = B.T @ proj_T @ B
    d, Z = np.linalg.eigh(0.5 * (L + L.T))
    new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
    if new.shape[1] < c:
        new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
    l, _, rt = np.linalg.svd(new.T @ K @ w_old)
    return new @ (l @ rt)


def test_group_lns(M, q, w, edges, E_buf, r_idx=0):
    print(f"\n=== TEST 1: Group r={r_idx} Continuous Unlock + Progressive Re-Lock ===", flush=True)
    r, b, c = w.shape
    q2 = q[N:].copy()
    th_all = q2.astype(np.float64) * STEP
    u_all = decode_th(th_all, edges).reshape(r, b, N)
    P_all = proj_u(u_all)
    Y_all = (w.transpose(0, 2, 1) @ P_all).reshape(-1, D)

    # Build E_rest = sum_{g != r_idx} Y_g^T Y_g - M in E_buf (ZERO extra 68 MB alloc!)
    build_E_inplace(E_buf, M, Y_all, skip_group=r_idx, r=r, c=c)
    base_norm2 = float(np.sum(E_buf * E_buf))

    def eval_group(th_g, w_g):
        ug = decode_th(th_g, edges)
        Pg = proj_u(ug)
        Yg = w_g.T @ Pg
        GY = Yg @ E_buf
        Gram = Yg @ Yg.T
        f = base_norm2 + 2.0 * float(np.sum(GY * Yg)) + float(np.sum(Gram * Gram))
        return f, ug, Pg, Yg, GY, Gram

    th_g = th_all[r_idx * b : (r_idx + 1) * b].copy()
    w_g = w[r_idx].copy()
    f0, _, _, _, _, _ = eval_group(th_g, w_g)
    print(f"  Start group {r_idx}: e2={1000*math.sqrt(f0):.6f} mHa (e2^2={f0*1e6:.4f} mHa^2), RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # Step 1a: Exact W_g refit on current q
    w_g = exact_refit_group_W(decode_th(th_g, edges), w_g, E_buf)
    f_w0, _, _, _, _, _ = eval_group(th_g, w_g)
    print(f"  After exact W_{r_idx} refit: e2={1000*math.sqrt(f_w0):.6f} mHa (e2^2={f_w0*1e6:.4f} mHa^2)", flush=True)

    # Step 1b: Preconditioned alternating continuous optimization of (th_g, W_g)!
    t_s = time.perf_counter()
    for outer in range(4):
        # Compute diagonal stiffness preconditioner for th_g
        ug = decode_th(th_g, edges)
        _, amp = chart_fwd_amp_bwd(th_g, edges, np.zeros_like(ug))
        K = (ug @ ug.T) ** 2
        G = w_g.T @ K @ w_g
        mass = np.sum((w_g @ G) * w_g, axis=-1)[:, None]
        stiff = mass * (amp ** 2)
        scale = 1.0 / np.sqrt(np.maximum(stiff, 1e-7 * stiff.max()))
        th_base = th_g.copy()

        def fg_th(z):
            th_cur = th_base + (z.reshape(b, 75) * scale)
            f, ug_c, Pg_c, Yg_c, GY_c, Gram_c = eval_group(th_cur, w_g)
            dY = 4.0 * (GY_c + Gram_c @ Yg_c)
            dP = w_g @ dY
            du = np.empty((b, N), dtype=np.float64)
            for bi in range(b):
                du[bi] = 2.0 * (unpack_single(dP[bi]) @ ug_c[bi])
            dth, _ = chart_fwd_amp_bwd(th_cur, edges, du)
            return f * 1e6, (dth * scale).ravel() * 1e6

        res = minimize(fg_th, np.zeros(b * 75), jac=True, method="L-BFGS-B", options=dict(maxiter=45, maxcor=15, ftol=1e-13))
        th_g = th_base + res.x.reshape(b, 75) * scale
        w_g = exact_refit_group_W(decode_th(th_g, edges), w_g, E_buf)
        f_cur, _, _, _, _, _ = eval_group(th_g, w_g)
        print(f"  Cont outer {outer+1}: e2={1000*math.sqrt(f_cur):.6f} mHa (e2^2={f_cur*1e6:.4f} mHa^2, gain={(f0-f_cur)*1e6:+.3f} mHa^2) [{time.perf_counter()-t_s:.1f}s]", flush=True)

    # Step 1c: Progressive sinusoidal locking of group r_idx (60 stages on 9,525 angles!)
    print(f"  --- Starting 60-stage progressive re-lock of group {r_idx} (9,525 angles) ---", flush=True)
    active = np.ones((b, 75), dtype=bool)
    nu = b * 75
    stages = 60
    counts = np.rint(np.geomspace(15, nu, stages)).astype(int)
    for i in range(1, stages):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = nu
    t_l = time.perf_counter()
    for st in range(1, stages + 1):
        ug = decode_th(th_g, edges)
        _, amp = chart_fwd_amp_bwd(th_g, edges, np.zeros_like(ug))
        K = (ug @ ug.T) ** 2
        G = w_g.T @ K @ w_g
        mass = np.sum((w_g @ G) * w_g, axis=-1)[:, None]
        h_stiff = mass * (amp ** 2)

        v = th_g / STEP
        qv = np.rint(v)
        priority = np.where(active, h_stiff * np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67, -1.0)
        target = int(counts[st - 1])
        already = nu - int(active.sum())
        more = target - already
        if more > 0:
            ix = np.argpartition(-priority.ravel(), more - 1)[:more]
            active.ravel()[ix] = False
            th_g.ravel()[ix] = qv.ravel()[ix] * STEP
        if not active.any():
            w_g = exact_refit_group_W(decode_th(th_g, edges), w_g, E_buf)
            break
        # Sinusoidal guide weight
        cut_val = float(np.min(priority.ravel()[ix])) if more > 0 else 1e-20
        rate = min(0.078, max(0.00045, 0.004 * (target / nu / 0.02) ** 0.74))
        guide = rate * h_stiff * (h_stiff / np.maximum(h_stiff + cut_val, 1e-20)) ** 3 * active
        scale = np.where(active, 1.0 / np.sqrt(np.maximum(h_stiff, 1e-7 * h_stiff.max())), 0.0)
        th_base = th_g.copy()

        def fg_lock(z):
            th_cur = th_base + z.reshape(b, 75) * scale
            f, ug_c, Pg_c, Yg_c, GY_c, Gram_c = eval_group(th_cur, w_g)
            dY = 4.0 * (GY_c + Gram_c @ Yg_c)
            dP = w_g @ dY
            du = np.empty((b, N), dtype=np.float64)
            for bi in range(b):
                du[bi] = 2.0 * (unpack_single(dP[bi]) @ ug_c[bi])
            dth, _ = chart_fwd_amp_bwd(th_cur, edges, du)
            # f is ||E||^2; guide uses 0.25*f scaling -> multiply guide by 4
            sin_pen = 4.0 * float(np.sum(guide * (np.sin(64.0 * th_cur) ** 2))) / 4096.0
            dth += 4.0 * guide * np.sin(128.0 * th_cur) / 64.0
            return (f + sin_pen) * 1e6, (dth * scale).ravel() * 1e6

        maxit = 18 if st < 45 else 12
        res = minimize(fg_lock, np.zeros(b * 75), jac=True, method="L-BFGS-B", options=dict(maxiter=maxit, maxcor=10))
        th_g = th_base + res.x.reshape(b, 75) * scale
        if st % 5 == 0 or st == stages:
            w_g = exact_refit_group_W(decode_th(th_g, edges), w_g, E_buf)
        if st % 10 == 0 or st == stages:
            f_st, _, _, _, _, _ = eval_group(th_g, w_g)
            print(f"    stage {st:2d}/{stages} locked={target:4d}: e2={1000*math.sqrt(f_st):.6f} mHa (e2^2={f_st*1e6:.4f} mHa^2, vs_start={(f0-f_st)*1e6:+.4f} mHa^2) [{time.perf_counter()-t_l:.1f}s]", flush=True)

    f_final, _, _, _, _, _ = eval_group(th_g, w_g)
    q_new = (np.rint(th_g / STEP).astype(int) % 128).astype(np.uint8)
    n_diff = int(np.sum(q_new != q2[r_idx * b : (r_idx + 1) * b]))
    print(
        f"  RESULT TEST 1 (group {r_idx}): e2 {1000*math.sqrt(f0):.6f} -> {1000*math.sqrt(f_final):.6f} mHa "
        f"(gain={(f0-f_final)*1e6:+.4f} mHa^2, changed_angles={n_diff}/{nu}), RSS={peak_rss()/1e6:.1f} MB",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(UPSTREAM / "exports" / "9_127_48_fit2.npz", allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    E_buf = np.empty((D, D), dtype=np.float64)
    test_group_lns(M, q, w, edges, E_buf, r_idx=0)
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
