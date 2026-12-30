# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Fast Decision Benchmark (<320 MB RSS, CPU-only):
A) Inspect #146 partial checkpoints (200, 250, 300) for 9_127_48 and 9_127_45 directly against M.
B) Test Joint (th_g, W_g) Preconditioned + Exact Schur Stiffness Group-0 LNS on 9_127_48_fit2.
C) Test Local Givens Tree Rotations on 9_127_48_fit2 (top 12 internal nodes).
"""
import os
import sys
import math
import time
import gc
import ctypes as ct
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np
from scipy.optimize import minimize

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from shared_residue import validate

N = 76
K = 75
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0

dll = ct.CDLL(str(OUT_DIR / "rescue_core.dll"))
dll.fast_grad_u.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_decode_proj.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]


def decode_proj(th, edges_i32):
    m = len(th)
    u = np.empty((m, N), dtype=np.float64)
    P = np.empty((m, D), dtype=np.float64)
    th_c = np.ascontiguousarray(th, dtype=np.float64)
    dll.fast_decode_proj(m, th_c.ctypes.data, edges_i32.ctypes.data, u.ctypes.data, P.ctypes.data)
    return u, P


def grad_u(dP, u):
    m = len(u)
    du = np.empty((m, N), dtype=np.float64)
    dP_c = np.ascontiguousarray(dP, dtype=np.float64)
    u_c = np.ascontiguousarray(u, dtype=np.float64)
    dll.fast_grad_u(m, dP_c.ctypes.data, u_c.ctypes.data, du.ctypes.data)
    return du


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
    for k in reversed(range(K)):
        a, b = edges[k]
        g[:, k] = amp[:, k] * (c[:, k] * v[:, b] - s[:, k] * v[:, a])
        v[:, a] = c[:, k] * v[:, a] + s[:, k] * v[:, b]
    return g, amp


def schur_stiffness_group(th_g, w_g, edges):
    """Exact W-eliminated Schur stiffness for 1 group (b, 75), matching v9_lock.py!"""
    b = len(th_g)
    c, s = np.cos(th_g), np.sin(th_g)
    u = np.zeros((b, N), dtype=np.float64)
    u[:, 0] = 1.0
    amp = np.empty_like(th_g)
    for k, (a, bb) in enumerate(edges):
        amp[:, k] = u[:, a]
        u[:, a], u[:, bb] = c[:, k] * amp[:, k], s[:, k] * amp[:, k]
    # Basis J (b, 75, N) = du/dtheta (already multiplied by amp)
    a_eye = np.broadcast_to(np.eye(N), (b, N, N)).copy()
    Jmat = np.empty((b, K, N), dtype=np.float64)
    for k in range(K - 1, -1, -1):
        p, ch = edges[k]
        aa, bb = a_eye[:, p].copy(), a_eye[:, ch].copy()
        Jmat[:, k] = (c[:, k, None] * bb - s[:, k, None] * aa) * amp[:, k, None]
        a_eye[:, p] = c[:, k, None] * aa + s[:, k, None] * bb
    Kmat = u @ u.T
    G = Kmat * Kmat
    invG = np.linalg.inv(G)
    G_w = w_g.T @ G @ w_g
    mass = 4.0 * np.sum((w_g @ G_w) * w_g, axis=-1)  # (b,)
    # cross[i, k, j] = 2 * (Jmat[i, k] . u[j]) * Kmat[i, j]
    cross = 2.0 * np.einsum("ikm,jm->ikj", Jmat, u) * Kmat[:, None, :]
    sub = np.einsum("ikj,jl,ikl->ik", cross, invG, cross)
    j2 = np.sum(Jmat * Jmat, axis=-1)
    return np.maximum(0.0, (2.0 * j2 - sub) * mass[:, None]) * 0.25


def build_E_inplace(E_buf, M, Y, skip_group=None, r=9, c=48):
    np.negative(M, out=E_buf)
    Yr = Y.reshape(r, c, D)
    for g in range(r):
        if g == skip_group:
            continue
        Yg = Yr[g]
        for s0 in range(0, D, 512):
            s1 = min(D, s0 + 512)
            E_buf[s0:s1] += Yg[:, s0:s1].T @ Yg


def exact_refit_group_W(ug, w_old, E_rest):
    b, c = w_old.shape
    Pg = ug[:, I] * ug[:, J] * SCALE
    Kmat = (ug @ ug.T) ** 2
    a, V = np.linalg.eigh(Kmat)
    live = a > max(a) * 1e-11
    B = V[:, live] / np.sqrt(a[live])
    proj_T = -(Pg @ E_rest) @ Pg.T
    L = B.T @ proj_T @ B
    d, Z = np.linalg.eigh(0.5 * (L + L.T))
    new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
    if new.shape[1] < c:
        new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
    l, _, rt = np.linalg.svd(new.T @ Kmat @ w_old)
    return new @ (l @ rt)


def test_checkpoints(M, E_buf):
    print("\n=== TEST A: #146 Partial Checkpoints (Direct vs M) ===", flush=True)
    for tag in ("9_127_48", "9_127_45"):
        for st in (150, 200, 250, 300):
            p = UPSTREAM / "runs" / f"{tag}_{st}.npz"
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as z:
                th = z["theta"].astype(np.float64)
                w = z["w"].astype(np.float64)
                act = z["active"]
                ed = np.ascontiguousarray(z["edges"], dtype=np.int32)
            r, b, c = w.shape
            u, P = decode_proj(th, ed)
            Y = (w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D)
            build_E_inplace(E_buf, M, Y, r=r, c=c)
            e2_raw = 1000.0 * math.sqrt(float(np.sum(E_buf * E_buf)))
            # Also check naive snap of remaining active angles!
            th_snap = np.where(act, np.rint(th / STEP) * STEP, th)
            u_s, P_s = decode_proj(th_snap, ed)
            Y_s = (w.transpose(0, 2, 1) @ P_s.reshape(r, b, D)).reshape(-1, D)
            build_E_inplace(E_buf, M, Y_s, r=r, c=c)
            e2_snap = 1000.0 * math.sqrt(float(np.sum(E_buf * E_buf)))
            print(
                f"  {tag}_{st:3d}: locked={int((~act).sum()):5d}, free={int(act.sum()):5d}, "
                f"raw_e2={e2_raw:.6f} mHa, naive_snap_e2={e2_snap:.6f} mHa",
                flush=True,
            )


def test_joint_group_lns(M, E_buf, r_idx=0):
    print(f"\n=== TEST B: Joint (th_g, W_g) + Schur Stiffness Group-{r_idx} LNS on 9_127_48_fit2 ===", flush=True)
    with np.load(UPSTREAM / "exports" / "9_127_48_fit2.npz", allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
    r, b, c = w.shape
    th_all = q[N:].astype(np.float64) * STEP
    u_all, P_all = decode_proj(th_all, edges_i32)
    Y_all = (w.transpose(0, 2, 1) @ P_all.reshape(r, b, D)).reshape(-1, D)
    build_E_inplace(E_buf, M, Y_all, skip_group=r_idx, r=r, c=c)
    base_norm2 = float(np.sum(E_buf * E_buf))

    def eval_group(th_g, w_g):
        ug, Pg = decode_proj(th_g, edges_i32)
        Yg = w_g.T @ Pg
        GY = Yg @ E_buf
        Gram = Yg @ Yg.T
        f = base_norm2 + 2.0 * float(np.sum(GY * Yg)) + float(np.sum(Gram * Gram))
        return f, ug, Pg, Yg, GY, Gram

    th_g = th_all[r_idx * b : (r_idx + 1) * b].copy()
    w_g = w[r_idx].copy()
    f0, _, _, _, _, _ = eval_group(th_g, w_g)
    w_g = exact_refit_group_W(decode_proj(th_g, edges_i32)[0], w_g, E_buf)
    f_w0, _, _, _, _, _ = eval_group(th_g, w_g)
    print(f"  Start: e2={1000*math.sqrt(f0):.6f} mHa (W-refit={1000*math.sqrt(f_w0):.6f}, e2^2={f_w0*1e6:.4f} mHa^2)", flush=True)

    # Joint preconditioned L-BFGS solver on (th_g, w_g) with exact spectral W preconditioner!
    def solve_joint(th_g, w_g, active, guide, maxiter=40):
        ug, _ = decode_proj(th_g, edges_i32)
        h_s = schur_stiffness_group(th_g, w_g, edges)
        th_scale = np.where(active, 1.0 / np.sqrt(np.maximum(h_s, 1e-8 * h_s.max())), 0.0)
        Kmat = (ug @ ug.T) ** 2
        Gmat = w_g.T @ Kmat @ w_g
        l_ev, Vl = np.linalg.eigh(Kmat)
        g_ev, Vg = np.linalg.eigh(Gmat)
        w_scale = 1.0 / np.sqrt(np.maximum(l_ev, 0.0)[:, None] * np.maximum(g_ev, 0.0)[None, :] + 0.0005)
        th_0 = th_g.copy()
        w_0 = w_g.copy()
        n_th = b * K

        def fg(z):
            dth_s = z[:n_th].reshape(b, K) * th_scale
            dw_s = Vl @ ((z[n_th:].reshape(b, c) * w_scale) @ Vg.T)
            th_c = th_0 + dth_s
            w_c = w_0 + dw_s
            f, ug_c, Pg_c, Yg_c, GY_c, Gram_c = eval_group(th_c, w_c)
            dY = 4.0 * (GY_c + Gram_c @ Yg_c)
            gw = Pg_c @ dY.T
            dP = w_c @ dY
            du = grad_u(dP, ug_c)
            gt, _ = chart_fwd_amp_bwd(th_c, edges, du)
            pen = 0.0
            if guide is not None:
                pen = 4.0 * float(np.sum(guide * (np.sin(64.0 * th_c) ** 2))) / 4096.0
                gt += 4.0 * guide * np.sin(128.0 * th_c) / 64.0
            gt_p = (gt * th_scale).ravel()
            gw_p = ((Vl.T @ gw @ Vg) * w_scale).ravel()
            return (f + pen) * 1e6, np.concatenate([gt_p, gw_p]) * 1e6

        res = minimize(fg, np.zeros(n_th + b * c), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=14, ftol=1e-14))
        th_out = th_0 + res.x[:n_th].reshape(b, K) * th_scale
        w_out = w_0 + Vl @ ((res.x[n_th:].reshape(b, c) * w_scale) @ Vg.T)
        return th_out, w_out

    # 1. Continuous converge (joint!)
    t_s = time.perf_counter()
    active = np.ones((b, K), dtype=bool)
    for it in range(3):
        th_g, w_g = solve_joint(th_g, w_g, active, None, maxiter=50)
        w_g = exact_refit_group_W(decode_proj(th_g, edges_i32)[0], w_g, E_buf)
        fc, _, _, _, _, _ = eval_group(th_g, w_g)
        print(f"  Cont joint {it+1}: e2={1000*math.sqrt(fc):.6f} mHa (e2^2={fc*1e6:.4f} mHa^2) [{time.perf_counter()-t_s:.1f}s]", flush=True)

    # 2. 100-stage progressive re-lock with exact Schur stiffness + joint (th_g, W_g)!
    stages = 100
    nu = b * K
    counts = np.rint(np.geomspace(10, nu, stages)).astype(int)
    for i in range(1, stages):
        counts[i] = max(counts[i - 1] + 1, counts[i])
    counts[-1] = nu
    t_l = time.perf_counter()
    h_cached = None
    for st in range(1, stages + 1):
        if h_cached is None or st % 4 == 1:
            h_cached = schur_stiffness_group(th_g, w_g, edges)
        v = th_g / STEP
        qv = np.rint(v)
        priority = np.where(active, h_cached * np.maximum(0.005, 1.025 - 2.0 * np.abs(v - qv)) ** 0.67, -1.0)
        target = int(counts[st - 1])
        more = target - (nu - int(active.sum()))
        if more > 0:
            ix = np.argpartition(-priority.ravel(), more - 1)[:more]
            active.ravel()[ix] = False
            th_g.ravel()[ix] = qv.ravel()[ix] * STEP
        if not active.any():
            w_g = exact_refit_group_W(decode_proj(th_g, edges_i32)[0], w_g, E_buf)
            break
        cut_val = float(np.min(priority.ravel()[ix])) if more > 0 else 1e-20
        rate = min(0.078, max(0.00045, 0.004 * (target / nu / 0.02) ** 0.74))
        guide = rate * h_cached * (h_cached / np.maximum(h_cached + cut_val, 1e-20)) ** 3 * active
        maxit = 22 if target < nu * 0.25 else 15
        th_g, w_g = solve_joint(th_g, w_g, active, guide, maxiter=maxit)
        if st % 10 == 0 or st == stages:
            w_g = exact_refit_group_W(decode_proj(th_g, edges_i32)[0], w_g, E_buf)
            fs, _, _, _, _, _ = eval_group(th_g, w_g)
            print(f"    stage {st:3d}/{stages} locked={target:4d}: e2={1000*math.sqrt(fs):.6f} mHa (e2^2={fs*1e6:.4f}, vs_W0={(f_w0-fs)*1e6:+.4f}, vs_fit2={(f0-fs)*1e6:+.4f} mHa^2) [{time.perf_counter()-t_l:.1f}s]", flush=True)

    f_end, _, _, _, _, _ = eval_group(th_g, w_g)
    print(f"  RESULT TEST B (group {r_idx}): e2 {1000*math.sqrt(f0):.6f} -> {1000*math.sqrt(f_end):.6f} mHa (vs_fit2={(f0-f_end)*1e6:+.4f}, vs_W0={(f_w0-f_end)*1e6:+.4f} mHa^2)", flush=True)


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    E_buf = np.empty((D, D), dtype=np.float64)
    test_checkpoints(M, E_buf)
    test_joint_group_lns(M, E_buf, r_idx=0)
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
