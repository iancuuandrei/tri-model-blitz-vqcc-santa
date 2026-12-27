#!/usr/bin/env python3
"""bench_v3_frontends.py — Fast, self-contained 3.13M-input comparison of Q=36 V3 front-ends:
  1. DIV1=delta/d (F1=4 & F1=5, r1=18) + DIV2 (d<<8, F2=1, r2=18) + T12 Parity-Slot HO
  2. DIV1_CR (F1=5, r1=17) + DIV2_CR (F2=1, r2=18) + Bit-7 H5 HO (off=0, +1, +2)
  3. DIV1_CR + T12 Parity-Slot HO (S=13/14, H5)
Evaluates exact wr==0, coll==0, 32r & 33r Astra free-offset HiGHS LP margin & C_rot!
"""
import gc
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
sys.path.insert(0, str(WORK / "v155_src/srcM"))
import imodel
import invsqrt_fc_g8 as F8

MAX_X = 3133452
M64 = float(1 << 64)


def load_base():
    zc = np.load(WORK / "m6_full_cache.npz")
    tgt = zc["tgt"].astype(np.uint64)
    tol = zc["tol"].astype(np.float64)
    zcr = np.load(WORK / "m7_cr_cache.npz")
    Q = zcr["Q"].astype(np.int64)
    k = zcr["k"].astype(np.int64)
    P19_cr = zcr["P19"].astype(np.int64)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    n = xs << (2 * k)
    d = 2 * Q + 1
    delta = n - 16 * d * d
    return xs, k, Q, d, delta, P19_cr, tgt, tol


def div1_dd_s5(Q, delta, F1=4, rows=18):
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    def digit(pos, j):
        i = pos - (6 - j)
        if i == 0 or i == 8: return np.ones_like(Q)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)
    for j in range(1, rows + 1):
        p = max(6 - j, -F1)
        hi_pos = 15 - j
        T = np.zeros_like(U)
        for pos in range(p, hi_pos):
            T += digit(pos, j) << (pos + F1)
        if 6 - j >= -F1: cin = 0
        elif 6 - j == -F1 - 1: cin = s[j]
        else: cin = np.where(s[j] == 1, digit(p - 1, j), digit(p - 2, j))
        U = imodel._wrap(U - (1 - 2 * s[j]) * (T + (cin << (p + F1))), hi_pos + F1 + 1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s


def div2_19b_s8(Q, D19, F2=1, rows=18):
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    def digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(Q)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)
    for j in range(1, rows + 1):
        p = max(9 - j, -F2)
        hi_pos = 18 - j
        T = np.zeros_like(V)
        for pos in range(p, hi_pos):
            T += digit(pos, j) << (pos + F2)
        if 9 - j >= -F2: cin = 0
        elif 9 - j == -F2 - 1: cin = z[j]
        else: cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
        V = imodel._wrap(V - (1 - 2 * z[j]) * (T + (cin << (p + F2))), hi_pos + F2 + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return z


def signed_z(P, hi=19):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, hi + 1):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_t12_dd(P, Sm, Sh, cb, off):
    z = signed_z(P, 12)
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc4 = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            pij = 1 - (z[i] ^ z[j])
            if i + j <= Sm: acc4 += pij << (15 - i - j)
            if i + j <= Sh: acc4 += pij << (14 - i - j)
    sh = 19 - cb
    Bc = ((P >> sh) << sh) + (1 << (sh - 1))
    tc = -Bc.astype(np.float64) / (1 << 25)
    c34_4 = np.floor((1 << 29) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    C_raw = (acc4 + c34_4 + 2) >> 2
    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    mb = int(round(float(np.mean(C_id - C_raw))))
    C = C_raw + mb + off
    return (C & ~1) | T0, mb


def eval_bit7_cr(P, cb=5, off=0):
    z = signed_z(P, 13)
    def p(i, j): return 1 - (z[i] ^ z[j])
    wa1 = p(4, 9) + (p(3, 9) << 1) + (p(2, 9) << 2) + (p(1, 9) << 3)
    wa2 = p(3, 10) + (p(2, 10) << 1) + (p(1, 10) << 2)
    wa3 = p(2, 11) + (p(1, 11) << 1) + p(1, 12)
    h5 = p(5, 9) + p(4, 10) + p(3, 11) + p(2, 12) + p(1, 13)
    D_za = wa1 + wa2 + wa3 + ((h5 + 1) >> 1)
    zb_pairs = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 8):
        for j in range(i + 1, 9):
            if i + j <= 13:
                zb_pairs += p(i, j) << (13 - i - j)
    sh = 19 - cb
    Pc = ((P >> sh) << sh) + (1 << (sh - 1))
    cube_v = np.floor((Pc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5 * p(6, 8) + 0.5).astype(np.int64)
    tcr = -P.astype(np.float64) / (1 << 26)
    C_id = (1 << 27) * (tcr**2 - tcr**3)
    sum_w = sum(1 << (13 - i - j) for i in range(1, 14) for j in range(i + 1, 14) if i + j <= 13)
    D_zb0 = zb_pairs + cube_v + (2048 - sum_w - 3)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb0)))))
    return D_za + D_zb0 + mb + off, mb


def solve_lp_astra(W, tgt, tol, drop_lsb=True, free_offset=True):
    n_rot = 32 if drop_lsb else 33
    bit_shifts = [32 - j for j in range(n_rot)]
    # Exact phase error mod 1/8 turn (2^61 units) on x >= 16 (indices 15:):
    # Top 3 bits (w=1..3) are exact Clifford+T; fine bits are bit 32..1 (32r) or 32..0 (33r) of W!
    # Nominal fine contribution = -sum_{j} bit_j(W) * 2^(28 + shift_j) (mod 2^61).
    M8 = np.uint64(1 << 61)
    MASK8 = np.uint64((1 << 61) - 1)
    Wm = W[15:]
    tgtm = tgt[15:]
    tolm = tol[15:]
    fine_mask = (1 << 33) - 1
    W_fine = (Wm & fine_mask) if not drop_lsb else ((Wm & fine_mask) & ~1)
    nom_fine_u = (-W_fine).astype(np.uint64) << np.uint64(28)
    diff = (nom_fine_u - tgtm) & MASK8
    e0 = np.where(diff >= np.uint64(1 << 60), diff.astype(np.int64) - (1 << 61), diff.astype(np.int64)).astype(np.float64)
    n_vars = n_rot + (1 if free_offset else 0) + 1
    slack0 = tolm - np.abs(e0)
    active = np.unique(np.concatenate([
        np.arange(0, 256, dtype=np.int64),
        np.argpartition(slack0, 1500)[:1500],
        np.arange(0, len(Wm), 8192, dtype=np.int64),
    ]))
    def build_A(idxs):
        ws = Wm[idxs]
        A = np.empty((len(idxs), n_rot + (1 if free_offset else 0)), dtype=np.float64)
        for j, sh in enumerate(bit_shifts):
            A[:, j] = ((ws >> sh) & 1).astype(np.float64)
        if free_offset: A[:, n_rot] = 1.0
        return A
    worst_val = -1e18
    for it in range(12):
        A_act = build_A(active)
        nr = len(active)
        c_obj = np.zeros(n_vars); c_obj[-1] = -1.0
        A_ub = np.empty((2 * nr, n_vars), dtype=np.float64)
        A_ub[:nr, :-1] = A_act; A_ub[:nr, -1] = 1.0
        A_ub[nr:, :-1] = -A_act; A_ub[nr:, -1] = 1.0
        b_ub = np.concatenate([tolm[active] - e0[active], tolm[active] + e0[active]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=(-1e12, 1e12), method="highs")
        if res.status != 0: return -1e18, 999.0
        delta = res.x[:-1]; m_lp = float(res.x[-1])
        worst_val = 1e30; bad_vals = []; bad_idxs = []
        chunk = 524288
        for s in range(0, len(Wm), chunk):
            e_s = min(s + chunk, len(Wm))
            wc = Wm[s:e_s]
            pred = np.full(e_s - s, delta[n_rot] if free_offset else 0.0, dtype=np.float64)
            for j, sh in enumerate(bit_shifts):
                if delta[j] != 0.0: pred += delta[j] * ((wc >> sh) & 1)
            sl = tolm[s:e_s] - np.abs(e0[s:e_s] + pred)
            mn = float(sl.min())
            if mn < worst_val: worst_val = mn
            viol = np.nonzero(sl < m_lp - 64.0)[0]
            if len(viol):
                if len(viol) > 250: viol = viol[np.argpartition(sl[viol], 250)[:250]]
                bad_idxs.append(s + viol)
                bad_vals.append(sl[viol])
        if not bad_idxs:
            if worst_val > 0:
                eps = math.pi * (worst_val / M64) / n_rot
                c_rot = n_rot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
            else:
                c_rot = 999.0
            return worst_val, c_rot
        bi = np.concatenate(bad_idxs); bv = np.concatenate(bad_vals)
        if len(bi) > 600:
            bi = bi[np.argpartition(bv, 600)[:600]]
        active = np.unique(np.concatenate([active, bi]))
    return worst_val, 999.0


def test_cfg(tag, Q, k, P19, C_all, tgt, tol, f9):
    raw = 2 * P19 + C_all
    wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
    uP, uidx = np.unique(P19, return_index=True)
    coll = len(uP) - len(np.unique(raw[uidx]))
    if wr > 0 or coll > 0:
        print(f"  {tag:36s}: wr={wr} coll={coll} SKIP", flush=True)
        return
    N20 = imodel._wrap(raw ^ f9, 20)
    y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
    W = imodel.end_word(k, y_m, digits=26, junk=True)
    del N20, y_m; gc.collect()
    t1 = time.time()
    m32, c32 = solve_lp_astra(W, tgt, tol, drop_lsb=True, free_offset=True)
    m33, c33 = (0.0, 0.0)
    if m32 < 20e6:
        m33, c33 = solve_lp_astra(W, tgt, tol, drop_lsb=False, free_offset=True)
    del W; gc.collect()
    print(f"  {tag:36s}: 32r(free)={m32:10.0f} (C={c32:6.2f}) | 33r={m33:10.0f} (C={c33:6.2f}) [{time.time()-t1:.1f}s]", flush=True)


def main():
    t0 = time.time()
    xs, k, Q, d, delta, P19_cr, tgt, tol = load_base()
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    print(f"Loaded all 3,133,452 inputs in {time.time()-t0:.2f}s", flush=True)

    # 1. CR + Bit-7 H5 (note: P19_cr in cache had NO f8 fold; recompute WITH f8 fold!)
    print("\n=== 1. DIV1_CR + DIV2_CR (with f8 fold) + Bit-7 H5 ===", flush=True)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_cr = (1 - s1[1]) << 17
    for j in range(2, 18): D_cr += s1[j] << (18 - j)
    D_cr = imodel._wrap(D_cr + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_cr, rows=18)
    _, P19_crf = imodel.quotient(z2)
    del s1, D_cr, z2; gc.collect()
    for off in (0, 1, 2):
        C, mb = eval_bit7_cr(P19_crf, cb=5, off=off)
        test_cfg(f"CR + Bit7_H5 off={off:+d} (Cmin={C.min()})", Q, k, P19_crf, C, tgt, tol, f9)
    del P19_crf; gc.collect()

    # 2. DIV1=delta/d (F1=4 & F1=5, r1=18) + DIV2 (d<<8, F2=1, r2=18) + T12 Parity-Slot HO!
    for F1 in (4, 5):
        print(f"\n=== 2. DIV1=delta/d F1={F1} r1=18 + DIV2 d<<8 F2=1 + T12 Parity-Slot HO ===", flush=True)
        s1 = div1_dd_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19): D19 += s1[j] << (19 - j)
        D19 = imodel._wrap(D19 + (s1[19] ^ f8), 19)
        del s1; gc.collect()
        z2 = div2_19b_s8(Q, D19, F2=1, rows=18)
        _, P19_dd = imodel.quotient(z2)
        del D19, z2; gc.collect()
        for Sm, Sh, cb, off in [(13, 13, 5, -2), (14, 13, 5, -2), (14, 14, 5, -2), (14, 14, 5, -4), (15, 14, 5, -2)]:
            C, mb = eval_t12_dd(P19_dd, Sm, Sh, cb, off)
            test_cfg(f"DD F1={F1} T12 S=({Sm},{Sh}) H{cb} off={off:+d}", Q, k, P19_dd, C, tgt, tol, f9)
        del P19_dd; gc.collect()
    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
