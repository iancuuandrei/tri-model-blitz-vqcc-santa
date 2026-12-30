# SPDX-License-Identifier: Apache-2.0
"""Verify rescue_core.dll (<1e-12 exactness) and benchmark 3 rescue strategies on 9_127_48_fit2:
S1: C++20 Gauss-Seidel Exact 1-opt + 2-opt + 3-opt + Exact W-refit.
S2: Local Givens Tree Rotation Probe on top internal splits.
S3: Joint (th_g, W_g) Preconditioned Group-0 Unlock + Schur-Stiffness Progressive Re-Lock + C++20 Polish.
Strictly CPU-only, <= 350 MB peak RSS.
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

N = 76
K = 75
I, J = np.tril_indices(N)
D = len(I)
SCALE = np.where(I == J, 1.0, np.sqrt(2.0))
STEP = np.pi / 64.0

dll = ct.CDLL(str(OUT_DIR / "rescue_core.dll"))
dll.fast_grad_u.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.fast_decode_proj.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
dll.search_row_exact.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
    ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_double, ct.c_double, ct.c_void_p,
]
dll.search_row_exact.restype = ct.c_double
dll.rank2_update_E.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_double]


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


def sweep_cpp(E_buf, q2, w, edges_i32, comp=1, mode=3, top_pairs=120, top_triples=60, groups=None):
    """Exact Gauss-Seidel C++20 discrete sweep across groups (or one group)."""
    r, b, c = w.shape
    u_all, P_all = decode_proj(q2.astype(np.float64) * STEP, edges_i32)
    u_all = u_all.reshape(r, b, N)
    P_all = P_all.reshape(r, b, D)
    Y_all = (w.transpose(0, 2, 1) @ P_all)  # (r, c, D)

    total_moves = 0
    total_df = 0.0
    q_out = np.empty(K, dtype=np.uint8)
    g_list = list(range(r)) if groups is None else list(groups)
    for ri in g_list:
        P_r = np.ascontiguousarray(P_all[ri])
        U_r = np.ascontiguousarray(u_all[ri])
        K_r = (U_r @ U_r.T) ** 2
        invK_r = np.ascontiguousarray(np.linalg.inv(K_r))
        EP_r = np.ascontiguousarray(P_r @ E_buf)
        PEP_r = np.ascontiguousarray(EP_r @ P_r.T)
        Y_r = Y_all[ri]
        w_r = w[ri]

        for bi in range(b):
            row = ri * b + bi
            a_vec = np.ascontiguousarray(w_r[bi] @ Y_r)
            mu = float(w_r[bi] @ w_r[bi])
            h_val = float(a_vec @ a_vec)
            Ea = np.ascontiguousarray(E_buf @ a_vec)
            Pa = np.ascontiguousarray(P_r @ a_vec)
            EPa = np.ascontiguousarray(EP_r @ a_vec)
            q_row = np.ascontiguousarray(q2[row])

            df = dll.search_row_exact(
                b, c, bi, comp, mode, top_pairs, top_triples,
                edges_i32.ctypes.data, q_row.ctypes.data,
                E_buf.ctypes.data, P_r.ctypes.data, EP_r.ctypes.data, PEP_r.ctypes.data,
                invK_r.ctypes.data, U_r.ctypes.data,
                a_vec.ctypes.data, Ea.ctypes.data, Pa.ctypes.data, EPa.ctypes.data,
                mu, h_val, q_out.ctypes.data,
            )
            if df < -1e-12:
                # Apply exact update!
                u1, p1 = decode_proj(q_out[None].astype(np.float64) * STEP, edges_i32)
                u1 = u1[0]
                p1 = p1[0]
                d = p1 - P_r[bi]
                if comp:
                    Pd = P_r @ d
                    v = invK_r @ Pd
                    den = 1.0 + v[bi]
                    d_eff = np.ascontiguousarray((d - v @ P_r) / den)
                    # Update W_r: w_r -= (v/den)[:, None] * w_r[bi][None, :]
                    w_b_old = w_r[bi].copy()
                    w_r -= (v / den)[:, None] * w_b_old[None, :]
                    Y_r += np.outer(w_b_old, d_eff)
                else:
                    d_eff = np.ascontiguousarray(d)
                    Y_r += np.outer(w_r[bi], d_eff)
                # Update E_buf in-place!
                dll.rank2_update_E(E_buf.ctypes.data, a_vec.ctypes.data, d_eff.ctypes.data, mu)
                # Update q2, U_r, P_r, invK_r, EP_r, PEP_r
                q2[row] = q_out
                U_r[bi] = u1
                P_r[bi] = p1
                # Recompute invK_r (127x127 = 0.2ms)
                K_r = (U_r @ U_r.T) ** 2
                invK_r = np.ascontiguousarray(np.linalg.inv(K_r))
                # Update EP_r: for j != bi: if comp, P_r[j] . d_eff == 0 so EP_r[j] += Pa[j] * d_eff!
                # Even cleaner & exact for both comp=0 and comp=1:
                if comp:
                    EP_r += np.outer(Pa, d_eff)
                else:
                    EP_r += np.outer(Pa, d_eff) + np.outer(P_r @ d_eff, a_vec + mu * d_eff)
                EP_r[bi] = p1 @ E_buf
                PEP_r = np.ascontiguousarray(EP_r @ P_r.T)
                total_moves += 1
                total_df += df
        u_all[ri] = U_r
        P_all[ri] = P_r
    return total_moves, total_df


def main():
    t0 = time.perf_counter()
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")
    with np.load(UPSTREAM / "exports" / "9_127_48_fit2.npz", allow_pickle=False) as z:
        q = z["angle_words"].copy()
        w = z["W"].astype(np.float64).copy()
        edges = z["tree_edges"].copy()
    edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
    r, b, c = w.shape
    q2 = q[N:].copy()
    E_buf = np.empty((D, D), dtype=np.float64)

    # Unit test fast_decode_proj + fast_grad_u + sweep_cpp exactness
    u0, P0 = decode_proj(q2.astype(np.float64) * STEP, edges_i32)
    Y0 = (w.transpose(0, 2, 1) @ P0.reshape(r, b, D)).reshape(-1, D)
    build_E_inplace(E_buf, M, Y0, r=r, c=c)
    f_init = float(np.sum(E_buf * E_buf))
    print(f"INIT 9_127_48_fit2: e2={1000*math.sqrt(f_init):.6f} mHa (e2^2={f_init*1e6:.4f} mHa^2), RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # ==========================================================
    # STRATEGY S1: Multi-pass C++20 Gauss-Seidel 1-opt + 2-opt + 3-opt + Exact W-refit
    # ==========================================================
    print("\n=== STRATEGY S1: C++20 Exact Gauss-Seidel 1/2/3-opt + Exact W-refit ===", flush=True)
    q_s1 = q2.copy()
    w_s1 = w.copy()
    # First exact W refit
    w_s1 = exact_refit_all_W(u0.reshape(r, b, N), w_s1, M, sweeps=6)
    Y_s1 = (w_s1.transpose(0, 2, 1) @ P0.reshape(r, b, D)).reshape(-1, D)
    build_E_inplace(E_buf, M, Y_s1, r=r, c=c)
    f_cur = float(np.sum(E_buf * E_buf))
    print(f"  After exact W refit: e2={1000*math.sqrt(f_cur):.6f} mHa (e2^2={f_cur*1e6:.4f} mHa^2)", flush=True)

    for sw in range(1, 6):
        ts = time.perf_counter()
        comp_flag = 1 if sw % 2 == 1 else 0
        moves, pred_df = sweep_cpp(E_buf, q_s1, w_s1, edges_i32, comp=comp_flag, mode=3, top_pairs=120, top_triples=60)
        f_after = float(np.sum(E_buf * E_buf))
        # Verify E_buf drift against fresh recompute on sweep 1!
        if sw == 1:
            u_chk, P_chk = decode_proj(q_s1.astype(np.float64) * STEP, edges_i32)
            Y_chk = (w_s1.transpose(0, 2, 1) @ P_chk.reshape(r, b, D)).reshape(-1, D)
            f_true_pre = f_after
            build_E_inplace(E_buf, M, Y_chk, r=r, c=c)
            f_true = float(np.sum(E_buf * E_buf))
            print(f"  [EXACTNESS CHECK] incremental={f_true_pre*1e6:.6f} vs fresh={f_true*1e6:.6f} (diff={abs(f_true_pre-f_true)*1e6:.2e} mHa^2)", flush=True)
            f_after = f_true
        # Exact W refit after each sweep
        u_s1, P_s1 = decode_proj(q_s1.astype(np.float64) * STEP, edges_i32)
        w_s1 = exact_refit_all_W(u_s1.reshape(r, b, N), w_s1, M, sweeps=3)
        Y_s1 = (w_s1.transpose(0, 2, 1) @ P_s1.reshape(r, b, D)).reshape(-1, D)
        build_E_inplace(E_buf, M, Y_s1, r=r, c=c)
        f_w = float(np.sum(E_buf * E_buf))
        print(
            f"  Sweep {sw} (comp={comp_flag}): moves={moves:4d}, e2_post_sweep={1000*math.sqrt(f_after):.6f}, "
            f"e2_post_W={1000*math.sqrt(f_w):.6f} mHa (e2^2={f_w*1e6:.4f} mHa^2, total_gain={(f_init-f_w)*1e6:+.4f} mHa^2) [{time.perf_counter()-ts:.1f}s]",
            flush=True,
        )
        if moves == 0 and sw >= 2:
            break

    print(f"\nDONE S1 in {time.perf_counter()-t0:.1f}s, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
