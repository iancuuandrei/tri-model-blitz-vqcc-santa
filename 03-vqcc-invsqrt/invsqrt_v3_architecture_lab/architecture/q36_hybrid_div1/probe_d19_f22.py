# SPDX-License-Identifier: Apache-2.0
"""Test the HUGE breakthrough:
  1. DIV1_hyb(K=4, 5, F1=5, rows=18 -> 19-bit D19, ZERO r[-5] wire, ZERO restore_bundle -> ~250 T!)
     + DIV2_D19_F22 (V = D19 << 1, t0 = 10 -> F2=2 effective precision, ZERO sign copy! ~228 T dm1 / ~240 T mux!)
  2. Tapered DIV1_hyb(K=4, 5, F1=6 for j<=cut, F1=5 for j>cut) + skip / D19_F22!
  3. Exact converged 3.13M LP on all sub-16 U winners!
"""
from __future__ import annotations

import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_phase1_3m as S
import router_lin, endpoint_opt

x, kr, qi, dri, target, tol = S.load_domain_and_ref()
off = S.offset(x).astype(np.uint64) << 61
cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, kr - 7)]
h = S.correction()
n_in = (8 * qi + 4) ** 2 + dri
U_ideal = (1 << 27) * (4.0 * (2 * qi + 1) / np.sqrt(n_in.astype(np.float64)) - 1.0)
k7 = x >= 256


def div1_hyb_rows(Q, delta, K=4, F1=5, rows=18, cut_mode="1ms", bias_uK=0, drop_f6_at=0):
    """Exact hardware DIV1_hyb(K, F1, rows).
    If F1==6 and drop_f6_at > 0 (e.g. 11, 12, 13): runs F1=6 virtual r[-6] dm1 through j=drop_f6_at,
    then drops r[-5] (floor/round to F1=5) and runs F1=5 virtual r[-5] dm1 for j > drop_f6_at!
    """
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    b_acc = np.zeros_like(Q)
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    ovfs = []
    for j in range(1, K + 1):
        bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
        lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
        T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
        if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
        else: cin = s[6]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U, ov = S._check_wrap(U, 15 - j + F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    if K == 4:
        U = U + ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (7 << (F1 - 4)) + bias_uK
    elif K == 5:
        if F1 == 5: U = U + ((1 ^ s[5] ^ s[4]) << 2) + 3 + bias_uK
        else: U = U + ((1 ^ s[5] ^ s[4]) << (F1 - 3)) + (7 << (F1 - 6)) + bias_uK

    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    cur_F1 = F1
    for j in range(K + 1, rows + 1):
        if drop_f6_at and j == drop_f6_at + 1 and cur_F1 == 6:
            # Drop bit -6 (and bit -5 becomes virtual dm1): shift U right by 1 (truncate bit -6)
            U = U >> 1
            cur_F1 = 5
        t = 5 - K - j
        if t >= -cur_F1:
            T = D_int << (t + cur_F1); cin = 0
        elif t == -cur_F1 - 1:
            T = D_int >> 1; cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
        else:
            sh = (-cur_F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 15 - j + cur_F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1): D = D + (s[j] << (D_bits - j))
    D = S.M._wrap(D, D_bits)
    return s, D, ovfs


def div2_d19_f22(Q, D19, mode="dm1_s", F2=1):
    """Exact DIV2 taking 19-bit D19 (= 2*D18 + s19) with V = D19 << F2 (F2=1 -> effective F2=2 on D18!).
    t0 = 10 -> j=1..10 exact (p = 10-j >= 0)!
      j=11 (t=-1): p=0, cin = z11 (or 1-z11)
      j=12 (t=-2): p=0, cin = v[0]
      j=13..18 (t=-3..-8): p=-1 (F2=1), virtual dm1 or mux!
    """
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    ovfs = []
    for j in range(1, 19):
        t = 10 - j
        if F2 == 0:
            p = t if t >= 0 else 0
            if t >= 0: cin = 0; ext = 0
            elif t == -1: cin = (1 - z[j]) if mode == "dm1_1ms" else z[j]; ext = 0
            else:
                if mode == "mux":
                    cin = np.where(z[j] == 1, (d >> (-1 - t)) & 1, (d >> (-2 - t)) & 1)
                else:
                    cin = (d >> (-1 - t)) & 1
                ext = 0
        else:
            # F2 == 1 (1 fractional bit u[-1] below D19[0], i.e. 2^-2 of D18!)
            if j <= 10:
                p = t; cin = 0; ext = 0
            elif j == 11:
                p = 0; cin = (1 - z[11]) if mode == "dm1_1ms" else z[11]; ext = 0
            elif j == 12:
                p = 0; cin = (d >> 1) & 1; ext = 0
            else:
                p = -1
                if mode == "mux":
                    cin = np.where(z[j] == 1, (d >> (j - 12)) & 1, (d >> (j - 13)) & 1)
                else:
                    cin = (d >> (j - 12)) & 1
                ext = (z[12] ^ (Q & 1)) if j == 13 else 0
        sh = p - t
        T = (d >> sh) << (p + F2)
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + F2)))
        # Wait: check V width! D19 is 19b signed ([-2^18, 2^18)), V starts 20b!
        # After j=1: |V1| < 2^18 * 2^F2 -> width = 19 + F2 (no sign copy needed if 0 wraps!)
        wbits = (20 - j) + F2
        V, ov = S._check_wrap(V, wbits)
        if ov: ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20):
        P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


def quick_lp(q, U, k_route, target, tol, off_arr, use_clean=False, start_ix=63, label=""):
    q_s = q[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = k_route[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off_arr[start_ix:]
    N = len(q_s)
    obs_fn = router_lin.observable_lin if use_clean else endpoint_opt.observable
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = obs_fn(y0, k_s[sl])
        w1[sl] = obs_fn(y1, k_s[sl])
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
    print(f"    -> LP [{label:36s}]: R33={lm_best:+11,d} (ph={S.phase_charge(lm_best):7.4f} T, wx={wx_best})", flush=True)
    return lm_best, wx_best


print("=== Testing D19 + DIV2_D19_F22 (F2=1 on D19 = F2=2 on D18!) AND Tapered F1=6->5 on ALL 3.13M ===", flush=True)
cands = [
    # (label, K, F1, rows, cm, bu, drop_f6_at, d2_type, d2_mode, d2_f2)
    ("K4 F1=5 r18 1ms + D2_F22_dm1_s",   4, 5, 18, "1ms",  0, 0, "f22", "dm1_s",   1),
    ("K4 F1=5 r18 1ms + D2_F22_mux",     4, 5, 18, "1ms",  0, 0, "f22", "mux",     1),
    ("K4 F1=5 r18 1ms b-1 + D2_F22_dm1", 4, 5, 18, "1ms", -1, 0, "f22", "dm1_s",   1),
    ("K4 F1=5 r18 1ms b-1 + D2_F22_mux", 4, 5, 18, "1ms", -1, 0, "f22", "mux",     1),
    ("K5 F1=5 r18 s   + D2_F22_dm1_s",   5, 5, 18, "s",    0, 0, "f22", "dm1_s",   1),
    ("K5 F1=5 r18 s   + D2_F22_dm1_1ms", 5, 5, 18, "s",    0, 0, "f22", "dm1_1ms", 1),
    ("K5 F1=5 r18 s   + D2_F22_mux",     5, 5, 18, "s",    0, 0, "f22", "mux",     1),
    ("K5 F1=5 r18 1ms + D2_F22_dm1_s",   5, 5, 18, "1ms",  0, 0, "f22", "dm1_s",   1),
    ("K5 F1=5 r18 1ms + D2_F22_mux",     5, 5, 18, "1ms",  0, 0, "f22", "mux",     1),
    ("K4 F1=6->5@11 r18 + D2_F22_dm1_s", 4, 6, 18, "1ms", -1, 11, "f22", "dm1_s",  1),
    ("K4 F1=6->5@12 r18 + D2_F22_dm1_s", 4, 6, 18, "1ms", -1, 12, "f22", "dm1_s",  1),
    ("K4 F1=6->5@13 r18 + D2_F22_dm1_s", 4, 6, 18, "1ms", -1, 13, "f22", "dm1_s",  1),
    ("K5 F1=6->5@11 r18 + D2_F22_dm1_s", 5, 6, 18, "s",    0, 11, "f22", "dm1_s",  1),
    ("K5 F1=6->5@12 r18 + D2_F22_dm1_s", 5, 6, 18, "s",    0, 12, "f22", "dm1_s",  1),
    ("K5 F1=6->5@13 r18 + D2_F22_dm1_s", 5, 6, 18, "s",    0, 13, "f22", "dm1_s",  1),
    ("K5 F1=6->5@12 r17 + skip D2",      5, 6, 17, "s",    0, 12, "skip", "skip",  1),
    ("K5 F1=6->5@13 r17 + skip D2",      5, 6, 17, "s",    0, 13, "skip", "skip",  1),
    ("K5 F1=6 r18 s + D2_F22_dm1_s",     5, 6, 18, "s",    0,  0, "f22", "dm1_s",  1),
    ("K4 F1=6 r18 1ms b-1 + D2_F22_dm1", 4, 6, 18, "1ms", -1,  0, "f22", "dm1_s",  1),
    ("K4 F1=6 r18 s   b0  + D2_F22_dm1", 4, 6, 18, "s",    0,  0, "f22", "dm1_s",  1),
]

for lbl, K, F1, rows, cm, bu, df6, d2t, d2m, d2f2 in cands:
    _, D, ov1 = div1_hyb_rows(qi, dri, K=K, F1=F1, rows=rows, cut_mode=cm, bias_uK=bu, drop_f6_at=df6)
    if d2t == "f22":
        # CODE XOR on D19[0..1] (half the perturbation of D18[0..1]!)
        P, ov2 = div2_d19_f22(qi, D ^ cx, mode=d2m, F2=d2f2)
    else:
        P, ov2 = S.div2_hw(qi, D ^ cx, mode=d2m)
    p_ovf = int(np.count_nonzero((P < -(1 << 18)) | (P >= (1 << 18))))
    U = 2 * P + h[np.clip((P >> 7) + 2048, 0, len(h) - 1)]
    u_ovf = int(np.count_nonzero((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)))
    eU = U[k7] - U_ideal[k7]
    sp = float(eU.max() - eU.min())
    print(f"  {lbl:34s} | ov={len(ov1)}/{len(ov2)}/{p_ovf}/{u_ovf} | eU(k<=7)=[{eU.min():+6.2f},{eU.max():+6.2f}] span={sp:5.2f} U", flush=True)
    if len(ov1) == 0 and len(ov2) == 0 and p_ovf == 0 and u_ovf == 0 and sp < 16.2:
        quick_lp(qi, U, kr, target, tol, off, use_clean=True, start_ix=63, label=lbl + " (x>=64)")
        quick_lp(qi, U, kr, target, tol, off, use_clean=True, start_ix=3, label=lbl + " (x>=4 clean)")
