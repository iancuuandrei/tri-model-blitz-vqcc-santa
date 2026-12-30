# SPDX-License-Identifier: Apache-2.0
"""Test the ULTRA-CHEAP Goldmine Tricks on ALL 3,133,452 inputs:
  Trick 1: Early-free r[-5] in DIV1_hyb(K=4/5, F1=6, r=18) after j = J_drop (j > J_drop uses p=-4, cin=dig(-5) -> 0 T cin, C_rev=6!)
  Trick 2: DIV2_D19 at F2=0 (p=0, cin=v[j-12] directly into u[0] -> ZERO u[-1], ZERO dm1 ANDs, j=18 is 0 T CNOT! ~216 T DIV2!)
  Trick 3: DIV2_D19 at F2=1 dm1 (~228 T DIV2!) & partial dm1 (dm1 on j=13..J2, then p=0 direct cin on j>J2!)
  Trick 4: Check K4/K5 F1=6 r=18 + DIV2_D19 combinations on ALL 3,133,452 inputs (zero wraps, zero 255-coll, R33 clean x>=4 & all 3.13M, plus true 32-rot w & ~1!)
"""
from __future__ import annotations

import os, sys, time, json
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


def div1_hyb_f6_early_drop(Q, delta, K=4, rows=18, cut_mode="1ms", bias_uK=-1, drop_r5_after=18):
    """Exact hardware-legal DIV1_hyb(K, F1=6, rows=18) with optional early free of physical r[-5] after j = drop_r5_after!
    - For j <= drop_r5_after: exact F1=6 with virtual r[-6] dm1 (r[-5] is physical wire).
    - After j == drop_r5_after (if < 18): physical r[-5] is measured & freed!
      Hardware drops bits -5 and -6 (U >>= 2 -> units 2^-4, p_cut = -4).
    - For j = drop_r5_after + 1 .. 18: pure p = -4 with cin = D_int[sh - 1] DIRECTLY into r[-4] (0 T cin! 0 wires below D19[0]!).
      At j = 18: tgt = [r[-4]], src = [None], cin = D_int[sh - 1] -> 1 CNOT = 0.00 T!
    """
    F1 = 6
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
        U = U + ((1 ^ s[4] ^ s[3]) << 5) + (7 << 2) + bias_uK
    elif K == 5:
        U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7 + bias_uK

    D_int = (Q << (K + 1)) | (b_acc << 1) | 1
    cur_F1 = 6
    for j in range(K + 1, rows + 1):
        if drop_r5_after < rows and j == drop_r5_after + 1:
            # Physically measure & free r[-5] (and virtual r[-6] is dropped) -> U >>= 2 (now in 2^-4 units, p = -4!)
            U = U >> 2
            cur_F1 = 4
        t = 5 - K - j
        if cur_F1 == 6:
            if t >= -6:
                T = D_int << (t + 6); cin = 0
            elif t == -7:
                T = D_int >> 1; cin = (1 - s[j]) if cut_mode == "1ms" else s[j]
            else:
                sh = (-6) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
        else:
            # cur_F1 == 4 (p = -4): direct 0-T cin = D_int[sh - 1] into r[-4]!
            sh = (-4) - t
            T = D_int >> sh
            cin = (D_int >> (sh - 1)) & 1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U, ov = S._check_wrap(U, 15 - j + cur_F1)
        if ov: ovfs.append((j, ov))
        s[j + 1] = (U < 0).astype(np.int64)

    D_bits = rows + 1
    D = (1 - s[1]) << (D_bits - 1)
    for j in range(2, D_bits + 1): D = D + (s[j] << (D_bits - j))
    D = S.M._wrap(D, D_bits)
    return s, D, ovfs


def div2_d19_variants(Q, D19, mode="f1_dm1_s"):
    """Exact hardware DIV2 on 19-bit D19 (t0 = 10, NO sign copy!).
    Modes:
      'f0_s'      : F2=0 (ZERO u[-1] wire, ZERO dm1 ANDs! j=1..10 exact, j=11 cin=z11, j=12..18 cin=d[j-11] directly into u[0]! ~216 T!)
      'f0_1ms'    : F2=0 centered (j=11 cin=1-z11, j=12..18 cin=d[j-11]! ~216 T!)
      'f1_dm1_s'  : F2=1 virtual u[-1] dm1 (j=1..10 exact, j=11 cin=z11, j=12 cin=v0, j=13..18 virtual u[-1] dm1! ~228 T!)
      'f1_dm1_1ms': F2=1 virtual u[-1] dm1 centered (j=11 cin=1-z11! ~228 T!)
      'f1_dm1_j15': F2=1 virtual u[-1] on j=13..15, then F2=0 direct cin on j=16..18!
    """
    F2 = 0 if mode.startswith("f0") else 1
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    d = 2 * Q + 1
    ovfs = []
    cur_F2 = F2
    for j in range(1, 19):
        if mode == "f1_dm1_j15" and j == 16:
            V = V >> 1
            cur_F2 = 0
        t = 10 - j
        if cur_F2 == 0:
            if t >= 0:
                p = t; cin = 0; ext = 0
            elif t == -1:
                p = 0; cin = (1 - z[j]) if mode == "f0_1ms" else z[j]; ext = 0
            else:
                p = 0; cin = (d >> (-1 - t)) & 1; ext = 0
        else:
            if j <= 10:
                p = t; cin = 0; ext = 0
            elif j == 11:
                p = 0; cin = (1 - z[11]) if mode == "f1_dm1_1ms" else z[11]; ext = 0
            elif j == 12:
                p = 0; cin = (d >> 1) & 1; ext = 0
            else:
                p = -1; cin = (d >> (j - 12)) & 1
                ext = (z[12] ^ (Q & 1)) if j == 13 else 0
        sh = p - t
        T = (d >> sh) << (p + cur_F2)
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + cur_F2)))
        wbits = (20 - j) + cur_F2
        V, ov = S._check_wrap(V, wbits)
        if ov: ovfs.append((j, ov))
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << 18)
    for j in range(2, 20): P = P + ((1 - z[j]) << (19 - j))
    return P, ovfs


def quick_lp_3m(q, U, k_route, target, tol, off_arr, start_ix=3, drop_bit0=False):
    n_rot = 32 if drop_bit0 else 33
    j_start = 1 if drop_bit0 else 0
    bits = np.arange(j_start, 33)
    q_s = q[start_ix:]; u_ev = U[start_ix:] & ~1; k_s = k_route[start_ix:]
    t_s = target[start_ix:]; tol_s = tol[start_ix:]; off_s = off_arr[start_ix:]
    N = len(q_s)
    w0 = np.empty(N, dtype=np.int64); w1 = np.empty(N, dtype=np.int64)
    for lo in range(0, N, 524288):
        hi = min(lo + 524288, N); sl = slice(lo, hi)
        y0, _ = S.skip_main(q_s[sl], u_ev[sl])
        y1, _ = S.skip_main(q_s[sl], u_ev[sl] | 1)
        w0[sl] = router_lin.observable_lin(y0, k_s[sl], fmask=3, drop_bit0=drop_bit0)
        w1[sl] = router_lin.observable_lin(y1, k_s[sl], fmask=3, drop_bit0=drop_bit0)
    e0 = ((w0.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) + off_s - t_s).view(np.int64)
    med = int(np.median(e0))
    pick1 = np.abs(e1 - med) < np.abs(e0 - med)
    rand_idx = np.random.default_rng(777).integers(min(512, N - 1), N, 2500)
    S_sc = float(1 << 28)
    c_obj = np.zeros(n_rot + 2); c_obj[-1] = -1.0
    vals = np.arange(256, dtype=np.int64); d_pad = np.zeros(40, dtype=np.int64)
    for outer in range(4):
        wb = np.where(pick1, w1, w0); eb = np.where(pick1, e1, e0)
        raw_sl = tol_s - np.abs(eb - int(np.median(eb)))
        idx = np.unique(np.concatenate([np.arange(min(512, N)), np.argpartition(raw_sl, 2500)[:2500], rand_idx]))
        lm_best = -10**18; d_best = np.zeros(n_rot, dtype=np.int64); b_best = 0; wx_best = -1; lp_last = 0.0
        for it in range(20):
            A = ((wb[idx, None] >> bits) & 1).astype(np.float64)
            Ab = np.column_stack([A, np.ones(len(idx))])
            A_ub = np.vstack([np.column_stack([Ab, np.ones(len(idx))]), np.column_stack([-Ab, np.ones(len(idx))])])
            b_ub = np.concatenate([(tol_s[idx] - eb[idx]) / S_sc, (tol_s[idx] + eb[idx]) / S_sc])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
            if not res.success: return -10**18, -1
            lp_last = float(res.x[-1] * S_sc)
            d_new = np.rint(res.x[:n_rot] * S_sc).astype(np.int64)
            b_new = int(round(res.x[n_rot] * S_sc))
            d_pad[:] = 0; d_pad[j_start:33] = d_new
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
        d_pad[:] = 0; d_pad[j_start:33] = d_best
        M_lut = (((vals[:, None] >> np.arange(8)) & 1) @ d_pad.reshape(5, 8).T).T
        z0 = e0 + b_best; z1 = e1 + b_best
        for j in range(5):
            z0 += M_lut[j, (w0 >> (8 * j)) & 255]
            z1 += M_lut[j, (w1 >> (8 * j)) & 255]
        np1 = np.abs(z1) < np.abs(z0)
        if np.array_equal(np1, pick1): break
        pick1 = np1
    return lm_best, wx_best


print("=== Goldmine 3.13M Screen: Early-drop r[-5] + F2=0 DIV2_D19 (~216 T!) ===", flush=True)
configs = [
    # 1. K4/K5 F1=6 full r=18 + F2=0 DIV2_D19 (~216 T DIV2 -> -27 T in DIV2!!)
    ("K4 F6 r18 1ms b-1 + D2_f0_s",      4, "1ms", -1, 18, "f0_s"),
    ("K4 F6 r18 1ms b-1 + D2_f0_1ms",    4, "1ms", -1, 18, "f0_1ms"),
    ("K4 F6 r18 1ms b0  + D2_f0_s",      4, "1ms",  0, 18, "f0_s"),
    ("K4 F6 r18 1ms b0  + D2_f0_1ms",    4, "1ms",  0, 18, "f0_1ms"),
    ("K5 F6 r18 s   b0  + D2_f0_s",      5, "s",    0, 18, "f0_s"),
    ("K5 F6 r18 s   b0  + D2_f0_1ms",    5, "s",    0, 18, "f0_1ms"),
    ("K5 F6 r18 1ms b0  + D2_f0_s",      5, "1ms",  0, 18, "f0_s"),
    ("K5 F6 r18 1ms b0  + D2_f0_1ms",    5, "1ms",  0, 18, "f0_1ms"),
    # 2. Early-drop r[-5] in DIV1 (after j=12, 13, 14, 15) + F2=1 dm1 (~228 T) AND F2=0 (~216 T)!
    ("K4 F6 drop@12 + D2_f1_dm1_s",      4, "1ms", -1, 12, "f1_dm1_s"),
    ("K4 F6 drop@13 + D2_f1_dm1_s",      4, "1ms", -1, 13, "f1_dm1_s"),
    ("K4 F6 drop@14 + D2_f1_dm1_s",      4, "1ms", -1, 14, "f1_dm1_s"),
    ("K4 F6 drop@15 + D2_f1_dm1_s",      4, "1ms", -1, 15, "f1_dm1_s"),
    ("K4 F6 drop@13 + D2_f0_s",          4, "1ms", -1, 13, "f0_s"),
    ("K4 F6 drop@14 + D2_f0_s",          4, "1ms", -1, 14, "f0_s"),
    ("K5 F6 drop@12 + D2_f1_dm1_s",      5, "s",    0, 12, "f1_dm1_s"),
    ("K5 F6 drop@13 + D2_f1_dm1_s",      5, "s",    0, 13, "f1_dm1_s"),
    ("K5 F6 drop@14 + D2_f1_dm1_s",      5, "s",    0, 14, "f1_dm1_s"),
    ("K5 F6 drop@15 + D2_f1_dm1_s",      5, "s",    0, 15, "f1_dm1_s"),
    ("K5 F6 drop@13 + D2_f0_s",          5, "s",    0, 13, "f0_s"),
    ("K5 F6 drop@14 + D2_f0_s",          5, "s",    0, 14, "f0_s"),
    ("K5 F6 drop@14 + D2_f0_1ms",        5, "s",    0, 14, "f0_1ms"),
    ("K5 F6 drop@15 + D2_f0_s",          5, "s",    0, 15, "f0_s"),
    ("K5 F6 r18 1ms b0 + D2_f1_dm1_s",   5, "1ms",  0, 18, "f1_dm1_s"),
    ("K4 F6 r18 1ms b-1 + D2_f1_dm1_1ms",4, "1ms", -1, 18, "f1_dm1_1ms"),
    ("K4 F6 r18 1ms b0 + D2_f1_dm1_s",   4, "1ms",  0, 18, "f1_dm1_s"),
]

results = []
for lbl, K, cm, bu, dr5, d2m in configs:
    _, D, ov1 = div1_hyb_f6_early_drop(qi, dri, K=K, rows=18, cut_mode=cm, bias_uK=bu, drop_r5_after=dr5)
    D_in = D ^ cx
    keys_255 = ((D_in[:255] & ((1 << 19) - 1)) << 7) | (qi[:255] - 128)
    n_coll = 255 - len(np.unique(keys_255))
    P, ov2 = div2_d19_variants(qi, D_in, mode=d2m)
    p_ovf = int(np.count_nonzero((P < -(1 << 18)) | (P >= (1 << 18))))
    U = 2 * P + h[np.clip((P >> 7) + 2048, 0, len(h) - 1)]
    u_ovf = int(np.count_nonzero((U < -(1 << 19)) | (U >= (1 << 19)) | ((U ^ P) < 0)))
    eU = U[k7] - U_ideal[k7]
    sp = float(eU.max() - eU.min())
    ok = (len(ov1) == 0 and len(ov2) == 0 and p_ovf == 0 and u_ovf == 0 and n_coll == 0)
    if not ok:
        print(f"  FAIL {lbl:34s} | ov={len(ov1)}/{len(ov2)}/{p_ovf}/{u_ovf} coll={n_coll}", flush=True)
        continue
    m33 = -1; wx33 = -1; m32 = -1
    if sp < 16.8:
        m33, wx33 = quick_lp_3m(qi, U, kr, target, tol, off, start_ix=3, drop_bit0=False)
        if m33 > 105_000_000:
            m32, _ = quick_lp_3m(qi, U, kr, target, tol, off, start_ix=3, drop_bit0=True)
    ch = S.phase_charge(m33, 33)
    s32 = f" | R32={m32:+,d}" if m32 != -1 else ""
    print(
        f"  {lbl:34s} | sp={sp:5.2f} [{eU.min():+6.2f},{eU.max():+6.2f}] | "
        f"R33(x>=4)={m33:+11,d} ({ch:7.4f} T, wx={wx33:7d}){s32}",
        flush=True,
    )
    results.append(dict(label=lbl, K=K, cm=cm, bu=bu, drop_r5=dr5, d2m=d2m, spanU=round(sp, 3), R33=int(m33), wx=int(wx33), ph=round(ch, 4), R32=int(m32)))

(HERE / "goldmine_3m_results.json").write_text(json.dumps(results, indent=2) + "\n")
print("\n=== TOP GOLDMINE WINNERS ===", flush=True)
for r in sorted(results, key=lambda z: z["R33"], reverse=True):
    if r["R33"] > 0:
        print(f"  {r['label']:34s} | span={r['spanU']:5.2f} | R33={r['R33']:+11,d} ({r['ph']:.4f} T, wx={r['wx']})", flush=True)
