# SPDX-License-Identifier: Apache-2.0
"""Phase 2 Breakthrough Tests (<330 MB RSS, CPU-only):
Part 1: Exact Local Givens Tree Rotation + 2-edge Global Continuous Relax & Re-Quantize on 9_127_48_fit2.
Part 2: Inspect how far 9_127_48_250.npz (19.834 mHa, 72,881 free) and 9_127_45_250.npz (20.477 mHa)
        drop immediately when removing #146's beta=1.3e-6 tax & tilt directly against M!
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


def chart_bwd(th, edges, gu):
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


def angles_from_u(u, edges):
    v = u.copy()
    th = np.empty((len(v), K), dtype=np.float64)
    for k in reversed(range(K)):
        a, b = edges[k]
        th[:, k] = np.arctan2(v[:, b], v[:, a])
        v[:, a] = np.hypot(v[:, a], v[:, b])
    return th


def build_E_inplace(E_buf, M, Y, r=9, c=48):
    np.negative(M, out=E_buf)
    Yr = Y.reshape(r, c, D)
    for g in range(r):
        Yg = Yr[g]
        for s0 in range(0, D, 512):
            s1 = min(D, s0 + 512)
            E_buf[s0:s1] += Yg[:, s0:s1].T @ Yg


def exact_refit_all_W(u, w, M, sweeps=4):
    r, b, c = w.shape
    w = w.copy()
    uf = u.reshape(-1, N)
    Kmat = (uf @ uf.T) ** 2
    Kmat = Kmat.reshape(r, b, r, b).transpose(0, 2, 1, 3)
    P = (u[:, :, I] * u[:, :, J] * SCALE).copy(order="C")
    proj_M = np.empty((r, b, b), dtype=np.float64)
    for h in range(r):
        proj_M[h] = (P[h] @ M) @ P[h].T
    del P
    for _ in range(sweeps):
        for h in range(r):
            a, V = np.linalg.eigh(Kmat[h, h])
            live = a > max(a) * 1e-11
            B = V[:, live] / np.sqrt(a[live])
            cross = np.einsum("gij,gjc->igc", Kmat[h], w)
            cross[:, h, :] = 0.0
            X = cross.reshape(b, -1)
            L = B.T @ (proj_M[h] - X @ X.T) @ B
            d, Z = np.linalg.eigh(0.5 * (L + L.T))
            new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
            if new.shape[1] < c:
                new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
            l, _, rt = np.linalg.svd(new.T @ Kmat[h, h] @ w[h])
            w[h] = new @ (l @ rt)
    return w


# Tree manipulation utilities (clean-room from shared_residue.validate)
def edges_to_tree(edges):
    nodes = [1 << k for k in range(N)]
    for p, ch in validate(edges)[::-1]:
        nodes[p] = (nodes[p], nodes[ch])
    return nodes[0]


def tree_to_edges(node):
    out = []
    def visit(t, d):
        if isinstance(t, int):
            return t.bit_length() - 1
        a, b = sorted(visit(z, d + 1) for z in t)
        out.append((d, a, b))
        return a
    assert visit(node, 0) == 0
    return validate(np.array(sorted(out))[:, 1:].copy())


def list_rotations(node, max_depth=3):
    """Yield (desc, new_tree) for all single-node rotations up to depth max_depth."""
    results = []
    def replace_at(root, path, new_sub):
        if not path:
            return new_sub
        l, r = root
        if path[0] == 0:
            return (replace_at(l, path[1:], new_sub), r)
        return (l, replace_at(r, path[1:], new_sub))

    def walk(sub, path):
        if isinstance(sub, int) or len(path) > max_depth:
            return
        a, b = sub
        # Rotate ((l, r), b) -> ((l, b), r) and ((r, b), l)
        if isinstance(a, tuple):
            l, r = a
            results.append((f"d{len(path)}L1:{path}", replace_at(node, path, ((l, b), r))))
            results.append((f"d{len(path)}L2:{path}", replace_at(node, path, ((r, b), l))))
        if isinstance(b, tuple):
            l, r = b
            results.append((f"d{len(path)}R1:{path}", replace_at(node, path, (a, l),)))
            # fix: ((a, l), r) and ((a, r), l)
            results[-1] = (f"d{len(path)}R1:{path}", replace_at(node, path, ((a, l), r)))
            results.append((f"d{len(path)}R2:{path}", replace_at(node, path, ((a, r), l))))
        if isinstance(a, tuple) and isinstance(b, tuple):
            results.append((f"d{len(path)}S1:{path}", replace_at(node, path, ((a[0], b[0]), (a[1], b[1])))))
            results.append((f"d{len(path)}S2:{path}", replace_at(node, path, ((a[1], b[0]), (a[0], b[1])))))
        walk(a, path + (0,))
        walk(b, path + (1,))

    walk(node, ())
    return results


def test_tree_rotations(M, E_buf):
    print("\n=== PART 1: Local Givens Tree Rotations on 9_127_48_fit2 ===", flush=True)
    with np.load(UPSTREAM / "exports" / "9_127_48_fit2.npz", allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    r, b, c = w.shape
    edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
    th0 = q[N:].astype(np.float64) * STEP
    u0, P0 = decode_proj(th0, edges_i32)
    w0 = exact_refit_all_W(u0.reshape(r, b, N), w, M, sweeps=5)
    Y0 = (w0.transpose(0, 2, 1) @ P0.reshape(r, b, D)).reshape(-1, D)
    build_E_inplace(E_buf, M, Y0, r=r, c=c)
    f0 = float(np.sum(E_buf * E_buf))
    print(f"  Base 9_127_48_fit2 (W-refit): e2={1000*math.sqrt(f0):.6f} mHa (e2^2={f0*1e6:.4f} mHa^2)", flush=True)

    # First relax ALL top-15 edges (k=0..14) continuously for 25 L-BFGS steps to get u_rel!
    # Wait: even cleaner — compare direct re-quantization of u_rel onto orig vs each top-depth rotation!
    def fg_top(x):
        th_c = th0.copy()
        th_c[:, :15] = x.reshape(r * b, 15)
        u_c, P_c = decode_proj(th_c, edges_i32)
        Y_c = (w0.transpose(0, 2, 1) @ P_c.reshape(r, b, D)).reshape(-1, D)
        build_E_inplace(E_buf, M, Y_c, r=r, c=c)
        f = float(np.sum(E_buf * E_buf))
        gY = (Y_c @ E_buf).reshape(r, c, D)
        gP = (w0 @ gY).reshape(-1, D)
        du = grad_u(gP, u_c)
        gt, _ = chart_bwd(th_c, edges, du)
        return f * 1e6, (4.0 * gt[:, :15]).ravel() * 1e6

    t1 = time.perf_counter()
    res = minimize(fg_top, th0[:, :15].ravel().copy(), jac=True, method="L-BFGS-B", options=dict(maxiter=25, maxcor=10))
    th_rel = th0.copy()
    th_rel[:, :15] = res.x.reshape(r * b, 15)
    u_rel, _ = decode_proj(th_rel, edges_i32)
    print(f"  Continuous relax of k=0..14 ({time.perf_counter()-t1:.1f}s): e2={math.sqrt(res.fun):.6f} mHa (e2^2={res.fun:.4f} mHa^2)", flush=True)

    # Evaluate re-quantizing u_rel onto original tree vs ALL depth<=2 rotations!
    root = edges_to_tree(edges)
    rots = [("orig", root)] + list_rotations(root, max_depth=2)
    print(f"  Testing {len(rots)} local tree topologies (direct re-encode of u_rel)...", flush=True)
    best_e2 = 1e9
    best_desc = ""
    for desc, tr in rots:
        ed_t = tree_to_edges(tr)
        ed_t32 = np.ascontiguousarray(ed_t, dtype=np.int32)
        th_t = angles_from_u(u_rel, ed_t)
        q_t = np.rint(th_t / STEP) * STEP
        u_t, P_t = decode_proj(q_t, ed_t32)
        # Note: if edges inside depth>2 match, their angles are already exact integers!
        Y_t = (w0.transpose(0, 2, 1) @ P_t.reshape(r, b, D)).reshape(-1, D)
        build_E_inplace(E_buf, M, Y_t, r=r, c=c)
        f_t = float(np.sum(E_buf * E_buf))
        e2_t = 1000.0 * math.sqrt(f_t)
        if e2_t < best_e2:
            best_e2 = e2_t
            best_desc = desc
        if desc == "orig" or e2_t < 1000.0 * math.sqrt(f0) + 0.5:
            print(f"    tree {desc:18s}: e2={e2_t:.6f} mHa (vs base={(f0-f_t)*1e6:+.4f} mHa^2)", flush=True)
    print(f"  BEST local rotation (direct round): {best_desc} -> e2={best_e2:.6f} mHa", flush=True)


def test_partial_250_boost(M, E_buf):
    print("\n=== PART 2: Partial Checkpoint 250.npz (beta=0, direct on M, NO tilt) ===", flush=True)
    for tag in ("9_127_48", "9_127_45"):
        p = UPSTREAM / "runs" / f"{tag}_250.npz"
        with np.load(p, allow_pickle=False) as z:
            th = z["theta"].astype(np.float64).copy()
            w = z["w"].astype(np.float64).copy()
            act = z["active"].copy()
            edges = z["edges"].copy()
        edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
        r, b, c = w.shape
        u, P = decode_proj(th, edges_i32)
        Y = (w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D)
        build_E_inplace(E_buf, M, Y, r=r, c=c)
        f_start = float(np.sum(E_buf * E_buf))
        # Step 1: exact W refit directly on M (beta=0, tilt=0)
        w = exact_refit_all_W(u.reshape(r, b, N), w, M, sweeps=6)
        Y = (w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D)
        build_E_inplace(E_buf, M, Y, r=r, c=c)
        f_w = float(np.sum(E_buf * E_buf))

        # Step 2: 40 preconditioned L-BFGS steps on the 72,881 FREE angles directly on M!
        _, amp = chart_bwd(th, edges, np.zeros_like(u))
        # Approximate stiffness for preconditioner
        Kmat = (u.reshape(r, b, N) @ u.reshape(r, b, N).transpose(0, 2, 1)) ** 2
        Gmat = w.transpose(0, 2, 1) @ Kmat @ w
        mass = np.sum((w @ Gmat) * w, axis=-1).reshape(-1, 1)
        stiff = mass * (amp ** 2)
        scale = np.where(act, 1.0 / np.sqrt(np.maximum(stiff, 1e-8 * stiff.max())), 0.0)
        th_base = th.copy()
        free_idx = np.flatnonzero(act)
        sc_free = scale.ravel()[free_idx]

        def fg_free(z_free):
            th_c = th_base.copy()
            th_c.ravel()[free_idx] += z_free * sc_free
            u_c, P_c = decode_proj(th_c, edges_i32)
            Y_c = (w.transpose(0, 2, 1) @ P_c.reshape(r, b, D)).reshape(-1, D)
            build_E_inplace(E_buf, M, Y_c, r=r, c=c)
            f = float(np.sum(E_buf * E_buf))
            gY = (Y_c @ E_buf).reshape(r, c, D)
            gP = (w @ gY).reshape(-1, D)
            du = grad_u(gP, u_c)
            gt, _ = chart_bwd(th_c, edges, du)
            return f * 1e6, (4.0 * gt.ravel()[free_idx] * sc_free) * 1e6

        t2 = time.perf_counter()
        res = minimize(fg_free, np.zeros(len(free_idx)), jac=True, method="L-BFGS-B", options=dict(maxiter=35, maxcor=12))
        th.ravel()[free_idx] += res.x * sc_free
        u, P = decode_proj(th, edges_i32)
        w = exact_refit_all_W(u.reshape(r, b, N), w, M, sweeps=4)
        Y = (w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D)
        build_E_inplace(E_buf, M, Y, r=r, c=c)
        f_end = float(np.sum(E_buf * E_buf))
        print(
            f"  {tag}_250 ({time.perf_counter()-t2:.1f}s): "
            f"start={1000*math.sqrt(f_start):.6f} -> W_refit={1000*math.sqrt(f_w):.6f} -> "
            f"35_LBFGS+W={1000*math.sqrt(f_end):.6f} mHa (gain={(f_start-f_end)*1e6:+.4f} mHa^2!)",
            flush=True,
        )


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    E_buf = np.empty((D, D), dtype=np.float64)
    test_tree_rotations(M, E_buf)
    gc.collect()
    test_partial_250_boost(M, E_buf)
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
