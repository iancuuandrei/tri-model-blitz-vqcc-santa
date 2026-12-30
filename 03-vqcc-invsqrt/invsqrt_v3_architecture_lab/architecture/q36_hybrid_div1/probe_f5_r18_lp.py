# SPDX-License-Identifier: Apache-2.0
"""Run exact converged 3.13M LP on ALL F1=5 r=18 (ZERO physical r[-5] wire!) + D2_F22 variants
that were previously skipped by the naive unweighted `span < 16.2` filter!
Also test K4/K5 F1=6 r=18 + D2_f0_s and early-drop r[-5]!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_phase1_3m as S
import router_lin
from scipy.optimize import linprog

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()


def div1_f5_r18(Q, delta, K=4, cm="1ms", bu=0):
    F1 = 5
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2}
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        else: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        ext = (((1 ^ s[4] ^ s[3]) << 4) + 8) if j == 5 else 0
        U = S.M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    if K == 4: U = U + ((1 ^ s[4] ^ s[3]) << 4) + 14 + bu
    else: U = U + ((1 ^ s[5] ^ s[4]) << 2) + 3 + bu
    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    for j in range(K + 1, 19):
        t = 5 - K - j
        if t >= -5: T = D_int << (t + 5); cin = 0
        elif t == -6: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
        else: sh = (-5) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = S.M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D = (1 - s[1]) << 18
    for j in range(2, 20): D = D + (s[j] << (19 - j))
    return S.M._wrap(D, 19)


def div2_d19(Q, D19, mode="dm1_s"):
    F2 = 0 if mode.startswith("f0") else 1
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    for j in range(1, 19):
        t = 10 - j
        if F2 == 0:
            p = t if t >= 0 else 0
            cin = 0 if t >= 0 else ((1 - z[j]) if (t == -1 and mode == "f0_1ms") else (z[j] if t == -1 else ((d >> (-1 - t)) & 1)))
            ext = 0
        else:
            if j <= 10: p = t; cin = 0; ext = 0
            elif j == 11: p = 0; cin = (1 - z[11]) if mode == "dm1_1ms" else z[11]; ext = 0
            elif j == 12: p = 0; cin = (d >> 1) & 1; ext = 0
            else:
                p = -1
                if mode == "mux": cin = np.where(z[j] == 1, (d >> (j - 12)) & 1, (d >> (j - 13)) & 1)
                else: cin = (d >> (j - 12)) & 1
                ext = (z[12] ^ (Q & 1)) if j == 13 else 0
        T = (d >> (p - t)) << (p + F2)
        V = S.M._wrap(V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2))), (20 - j) + F2)
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P


def quick_lp_3m(q, U, k_route, target, tol, off_arr, start_ix=3):
    q_s = q[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = k_route[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off_arr[start_ix:]
    N = len(q_s)
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = router_lin.observable_lin(y0, k_s[sl], fmask=3, drop_bit0=False)
        w1[sl] = router_lin.observable_lin(y1, k_s[sl], fmask=3, drop_bit0=False)
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    rand_idx = np.random.default_rng(777).integers(min(512, N - 1), N, 2500)
    S_sc = float(1 << 28); bits = np.arange(33)
    c_obj = np.zeros(35); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64); d_pad = np.zeros(40, dtype=np.int64)
    for outer in range(4):
        wb = np.where(pick1, w1, w0); eb = np.where(pick1, e1, e0)
        raw_sl = tol_s - np.abs(eb - int(np.median(eb)))
        idx = np.unique(np.concatenate([np.arange(min(512, N)), np.argpartition(raw_sl, 2500)[:2500], rand_idx]))
        lm_best = -10**18; d_best = np.zeros(33, dtype=np.int64); b_best = 0; wx_best = -1; lp_last = 0.0
        for it in range(20):
            A = ((wb[idx, None] >> bits) & 1).astype(np.float64)
            Ab = np.column_stack([A, np.ones(len(idx))])
            A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
            b_ub = np.concatenate([(tol_s[idx] - eb[idx]) / S_sc, (tol_s[idx] + eb[idx]) / S_sc])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
            if not res.success: return -10**18, -1
            lp_last = float(res.x[-1] * S_sc)
            d_new = np.rint(res.x[:33] * S_sc).astype(np.int64)
            b_new = int(round(res.x[33] * S_sc))
            d_pad[:] = 0; d_pad[:33] = d_new
            M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
            z = eb + b_new
            for j in range(5): z += M_lut[j, (wb >> (8 * j)) & 255]
            sl = tol_s - np.abs(z); lm = int(sl.min())
            if lm > lm_best:
                lm_best = lm; wx_best = int(np.argmin(sl)) + 1 + start_ix; d_best = d_new; b_best = b_new
            if lp_last - lm < 5000.0: break
            w_idx = np.argpartition(sl, 800)[:800]
            new_idx = np.union1d(idx, w_idx)
            if len(new_idx) == len(idx): break
            idx = new_idx
        d_pad[:] = 0; d_pad[:33] = d_best
        M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z0 = e0 + b_best; z1 = e1 + b_best
        for j in range(5):
            z0 += M_lut[j, (w0 >> (8 * j)) & 255]
            z1 += M_lut[j, (w1 >> (8 * j)) & 255]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1): break
        pick1 = np1
    return lm_best, wx_best


print("=== Exact 3.13M Converged LP on F1=5 r=18 (ZERO physical r[-5] wire!) + D2_F22 ===", flush=True)
for K, cm, bu in [(5, "1ms", 0), (5, "s", 0), (4, "1ms", -1), (4, "1ms", 0)]:
    D19 = div1_f5_r18(qi, dri, K=K, cm=cm, bu=bu) ^ cx
    for d2m in ("dm1_s", "mux", "f0_s"):
        P = div2_d19(qi, D19, mode=d2m)
        U = 2 * P + h[(P >> 7) + 2048]
        m, wx = quick_lp_3m(qi, U, kr, target, tol, off, start_ix=3)
        print(f"  K={K} F1=5 r18 {cm:3s} bu={bu:+d} + D2_{d2m:5s} | R33(x>=4)={m:+12,d} (ph={S.phase_charge(m):7.4f} T, wx={wx:7d})", flush=True)
