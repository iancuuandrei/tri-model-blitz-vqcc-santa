# SPDX-License-Identifier: Apache-2.0
"""Fast C++20 Exact Gauss-Seidel 1/2/3-opt Polish + Coupled (W, o) Refinement (<350 MB RSS, CPU-only).
Polishes fresh mf_9_127_48_from250_ckpt.npz (post-lock, before any discrete grid sweep!) and 9_127_45_fit2.npz.
"""
import os
import sys
import gc
import math
import time
import ctypes as ct
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU-only"

import numpy as np
from scipy.linalg import blas

UPSTREAM = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_146_rtx5050_r9_r8_lowA_sub243m")
VERIFIER = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_rescue_neon1_9x127_48_45")
sys.path.insert(0, str(VERIFIER))
sys.path.insert(0, str(UPSTREAM))

from working_set import peak_rss
from chemistry import Chemistry
from table import gauge
from shared_residue import parity
from cpu_relock import decode_proj, build_E_dsyrk, finalize_and_export, STEP, N, K, D, I, J, SCALE

dll = ct.CDLL(str(OUT_DIR / "rescue_core.dll"))
dll.search_row_exact.argtypes = [
    ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
    ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ct.c_double, ct.c_double, ct.c_void_p,
]
dll.search_row_exact.restype = ct.c_double
dll.rank2_update_E.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_double]


def exact_refit_target_W(u, w, M, tilt_alpha, d_vec, sweeps=4):
    """Exact rank-C PSD W refit against target = M + tilt_alpha * d d^T."""
    r, b, c = w.shape
    w = w.copy()
    uf = u.reshape(-1, N)
    Kmat = (uf @ uf.T) ** 2
    Kmat = Kmat.reshape(r, b, r, b).transpose(0, 2, 1, 3)
    P = (u[:, :, I] * u[:, :, J] * SCALE).copy(order="C")
    proj_T = np.empty((r, b, b), dtype=np.float64)
    for h in range(r):
        PM = P[h] @ M
        pt = PM @ P[h].T
        if tilt_alpha > 0.0:
            pd = P[h] @ d_vec
            pt += tilt_alpha * np.outer(pd, pd)
        proj_T[h] = pt
    del P
    for _ in range(sweeps):
        for h in range(r):
            a, V = np.linalg.eigh(Kmat[h, h])
            live = a > max(a) * 1e-11
            B = V[:, live] / np.sqrt(a[live])
            cross = np.einsum("gij,gjc->igc", Kmat[h], w)
            cross[:, h, :] = 0.0
            X = cross.reshape(b, -1)
            L = B.T @ (proj_T[h] - X @ X.T) @ B
            d, Z = np.linalg.eigh(0.5 * (L + L.T))
            new = B @ (Z[:, -c:] * np.sqrt(d[-c:].clip(0.0)))
            if new.shape[1] < c:
                new = np.pad(new, ((0, 0), (0, c - new.shape[1])))
            l, _, rt = np.linalg.svd(new.T @ Kmat[h, h] @ w[h])
            w[h] = new @ (l @ rt)
    return w


def sweep_cpp_fast(E_buf, q2, w, edges_i32, comp=1, top_pairs=40, top_triples=15):
    r, b, c = w.shape
    u_all, P_all = decode_proj(q2.astype(np.float64) * STEP, edges_i32)
    u_all = u_all.reshape(r, b, N)
    P_all = P_all.reshape(r, b, D)
    Y_all = (w.transpose(0, 2, 1) @ P_all)

    total_moves = 0
    total_df = 0.0
    q_out = np.empty(K, dtype=np.uint8)
    for ri in range(r):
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
                b, c, bi, comp, 3, top_pairs, top_triples,
                edges_i32.ctypes.data, q_row.ctypes.data,
                E_buf.ctypes.data, P_r.ctypes.data, EP_r.ctypes.data, PEP_r.ctypes.data,
                invK_r.ctypes.data, U_r.ctypes.data,
                a_vec.ctypes.data, Ea.ctypes.data, Pa.ctypes.data, EPa.ctypes.data,
                mu, h_val, q_out.ctypes.data,
            )
            if df < -1e-12:
                u1, p1 = decode_proj(q_out[None].astype(np.float64) * STEP, edges_i32)
                u1, p1 = u1[0], p1[0]
                d = p1 - P_r[bi]
                if comp:
                    Pd = P_r @ d
                    v = invK_r @ Pd
                    den = 1.0 + v[bi]
                    d_eff = np.ascontiguousarray((d - v @ P_r) / den)
                    w_b_old = w_r[bi].copy()
                    w_r -= (v / den)[:, None] * w_b_old[None, :]
                    Y_r += np.outer(w_b_old, d_eff)
                else:
                    d_eff = np.ascontiguousarray(d)
                    Y_r += np.outer(w_r[bi], d_eff)
                dll.rank2_update_E(E_buf.ctypes.data, a_vec.ctypes.data, d_eff.ctypes.data, mu)
                q2[row] = q_out
                U_r[bi] = u1
                P_r[bi] = p1
                K_r = (U_r @ U_r.T) ** 2
                invK_r = np.ascontiguousarray(np.linalg.inv(K_r))
                if comp:
                    EP_r += np.outer(Pa, d_eff)
                else:
                    EP_r += np.outer(Pa, d_eff) + np.outer(P_r @ d_eff, a_vec + mu * d_eff)
                EP_r[bi] = p1 @ E_buf
                PEP_r = np.ascontiguousarray(EP_r @ P_r.T)
                total_moves += 1
                total_df += df
    return total_moves, total_df


def polish_table(tag, q2, w, edges, M, out_prefix, n_sweeps=4):
    print(f"\n=== POLISHING {tag} -> {out_prefix} ({n_sweeps} C++20 1/2/3-opt sweeps) ===", flush=True)
    t0 = time.perf_counter()
    chem = Chemistry()
    edges_i32 = np.ascontiguousarray(edges, dtype=np.int32)
    r, b, c = w.shape
    E_buf = np.empty((D, D), dtype=np.float64, order="F")

    u, P = decode_proj(q2.astype(np.float64) * STEP, edges_i32)
    Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D))
    build_E_dsyrk(E_buf, M, Y, tilt_alpha=chem.tilt, d_vec=chem.d)
    f0 = float(np.sum(E_buf * E_buf))
    build_E_dsyrk(E_buf, M, Y, tilt_alpha=0.0)
    r0 = float(np.sum(E_buf * E_buf))
    print(f"  Start: raw={1000*math.sqrt(r0):.6f}, tilted={1000*math.sqrt(f0):.6f} mHa, RSS={peak_rss()/1e6:.1f} MB", flush=True)

    # First gentle W blend toward exact target W refit (0.5 blend like fit146.py!)
    w_ex = exact_refit_target_W(u.reshape(r, b, N), w, M, chem.tilt, chem.d, sweeps=5)
    w = 0.5 * w + 0.5 * w_ex
    Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D))
    build_E_dsyrk(E_buf, M, Y, tilt_alpha=chem.tilt, d_vec=chem.d)
    fw = float(np.sum(E_buf * E_buf))
    print(f"  After 0.5-blend W refit: tilted={1000*math.sqrt(fw):.6f} mHa", flush=True)

    for sw in range(1, n_sweeps + 1):
        ts = time.perf_counter()
        comp = 1 if sw % 2 == 1 else 0
        # Ensure E_buf is C-contiguous? Wait: E_buf is symmetric so C and Fortran are IDENTICAL!
        moves, df = sweep_cpp_fast(E_buf, q2, w, edges_i32, comp=comp, top_pairs=45, top_triples=15)
        u, P = decode_proj(q2.astype(np.float64) * STEP, edges_i32)
        w_ex = exact_refit_target_W(u.reshape(r, b, N), w, M, chem.tilt, chem.d, sweeps=4)
        w = 0.15 * w + 0.85 * w_ex
        Y = np.ascontiguousarray((w.transpose(0, 2, 1) @ P.reshape(r, b, D)).reshape(-1, D))
        build_E_dsyrk(E_buf, M, Y, tilt_alpha=chem.tilt, d_vec=chem.d)
        ft = float(np.sum(E_buf * E_buf))
        build_E_dsyrk(E_buf, M, Y, tilt_alpha=0.0)
        fr = float(np.sum(E_buf * E_buf))
        build_E_dsyrk(E_buf, M, Y, tilt_alpha=chem.tilt, d_vec=chem.d)
        print(
            f"  Sweep {sw} (comp={comp}, {time.perf_counter()-ts:.1f}s): moves={moves:4d}, "
            f"raw={1000*math.sqrt(fr):.6f}, tilted={1000*math.sqrt(ft):.6f} mHa (gain={(f0-ft)*1e6:+.4f} mHa^2), RSS={peak_rss()/1e6:.1f} MB",
            flush=True,
        )
        if moves < 5 and sw >= 2:
            break

    del E_buf, u, P, Y
    gc.collect()
    finalize_and_export(tag, q2, w, edges, M, out_prefix, aim=3.914904)


def main():
    M = np.load(UPSTREAM / "M.npy", mmap_mode="r")

    # 1. Polish our fresh mf_9_127_48_from250_ckpt.npz!
    with np.load(OUT_DIR / "mf_9_127_48_from250_ckpt.npz", allow_pickle=False) as z:
        th48 = z["theta"].astype(np.float64)
        w48 = z["w"].astype(np.float64).copy()
        ed48 = z["edges"].copy()
    q2_48 = (np.rint(th48 / STEP).astype(int) % 128).astype(np.uint8)
    polish_table("9_127_48", q2_48, w48, ed48, M, "polished_9_127_48", n_sweeps=4)
    gc.collect()

    # 2. Also polish 9_127_45_fit2.npz with C++20 1/2/3-opt + AIM=3.914904!
    with np.load(UPSTREAM / "exports" / "9_127_45_fit2.npz", allow_pickle=False) as z:
        q2_45 = z["angle_words"][N:].copy()
        w45 = z["W"].astype(np.float64).copy()
        ed45 = z["tree_edges"].copy()
    polish_table("9_127_45", q2_45, w45, ed45, M, "polished_9_127_45", n_sweeps=2)
    print(f"\nALL POLISH DONE, Peak RSS = {peak_rss()/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
