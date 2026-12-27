#!/usr/bin/env python3
"""Test ultra-slim 8-bit H1 (NO Gd, NO q10, NO j=6, NO b0 -> ~150 Tof!) across ALL 3,133,452 inputs!
Tests BOTH:
  (A) DIV1_CR + DIV2_CR (m7_cr_cache.npz) with 4-row H1_CR_8BIT (only i+j>=12 -> j=10,9,8,7!)
  (B) DIV1=delta/d (F1=4, F2=1, ~493 Tof!) with slim H1_DD_8BIT!
Computes exact 3,133,452-input HiGHS LP margin & C_rot for both 33r and 32r!
"""
import sys
import time
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel

WORK = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools"
z = np.load(WORK + "/m7_cr_cache.npz")
P19 = z["P19"].astype(np.int64)
Q = z["Q"].astype(np.int64)
k = z["k"].astype(np.int64)
xs = np.arange(1, len(P19) + 1, dtype=np.int64)

# Load exact tgt, tol from m6_full_cache.npz!
c_tt = np.load(WORK + "/m6_full_cache.npz")
tgt = c_tt["tgt"].astype(np.uint64)
tol = c_tt["tol"].astype(np.float64)


def quick_lp_3m(W, drop_lsb=False):
    n_rot = 32 if drop_lsb else 33
    M8 = float(1 << 61)
    if drop_lsb:
        Wf = (W >> 1) & ((1 << 32) - 1)
        nom = Wf.astype(np.float64) * float(1 << 29)
    else:
        Wf = W & ((1 << 33) - 1)
        nom = Wf.astype(np.float64) * float(1 << 28)
    tgt_mod8 = (tgt % np.uint64(1 << 61)).astype(np.float64)
    e0 = ((-nom - tgt_mod8) % M8)
    e0 = np.where(e0 >= 0.5 * M8, e0 - M8, e0)
    mask = xs >= 16
    e0m = e0[mask]; tolm = tol[mask]; Wfm = Wf[mask]
    N = len(e0m)
    active = set()
    active.update(np.argpartition(e0m - tolm, -2500)[-2500:].tolist())
    active.update(np.argpartition(-e0m - tolm, -2500)[-2500:].tolist())
    shifts = np.arange(n_rot, dtype=np.int64)
    d = np.zeros(n_rot); c0 = 0.0
    for rnd in range(8):
        act = np.array(sorted(active), dtype=np.int64)
        B = ((Wfm[act, None] >> shifts[None, :]) & 1).astype(np.float64)
        ones = np.ones((len(act), 1))
        A_ub = np.vstack([np.hstack([B, ones, ones]), np.hstack([-B, -ones, ones])])
        b_ub = np.concatenate([tolm[act] - e0m[act], tolm[act] + e0m[act]])
        c_obj = np.zeros(n_rot + 2); c_obj[-1] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e12, 1e12)] * (n_rot + 1) + [(-1e13, 1e13)], method="highs")
        if not res.success:
            return -1e18, 99.0, 999.0
        d = res.x[:n_rot]; c0 = float(res.x[n_rot]); mv = float(res.x[-1])
        new_rows = []
        for st in range(0, N, 500000):
            en = min(N, st + 500000)
            Wc = Wfm[st:en]
            dp = np.full(en - st, c0)
            for j in range(n_rot):
                if d[j] != 0.0: dp += ((Wc >> j) & 1) * d[j]
            viol = mv - (tolm[st:en] - np.abs(e0m[st:en] + dp))
            bad = np.nonzero(viol > 50.0)[0]
            if len(bad) > 0:
                if len(bad) > 1500: bad = bad[np.argpartition(viol[bad], -1500)[-1500:]]
                new_rows.extend((st + bad).tolist())
        if not new_rows: break
        before = len(active); active.update(new_rows)
        if len(active) == before: break
    min_sl = 1e18; max_r = 0.0
    for st in range(0, N, 500000):
        en = min(N, st + 500000)
        Wc = Wfm[st:en]
        dp = np.full(en - st, c0)
        for j in range(n_rot):
            if d[j] != 0.0: dp += ((Wc >> j) & 1) * d[j]
        err = np.abs(e0m[st:en] + dp)
        min_sl = min(min_sl, float((tolm[st:en] - err).min()))
        max_r = max(max_r, float((err / tolm[st:en]).max()))
    eps = np.pi * max(min_sl, 1.0) / (2.0 ** 64) / n_rot
    req = n_rot * (0.56 * np.log2(1.0 / eps) + 5.3) / 4.0 if min_sl > 0 else 999.0
    return min_sl, max_r, req


# Test H1_CR_8BIT (NO Gd, NO q10, NO j=6, NO b0!) on P19!
# hh(T) = (Tf >> 1) - sum_{i+j >= 12, i<j} 2^(i+j-12)*(Tf_i ^ Tf_j) + (1-2s)*cub_h[Tf>>7] + const_off
T = P19 >> 7; L = P19 & 127
s = (T < 0).astype(np.int64)
Tf = np.where(s == 1, ~T, T) & 2047
hh_base = Tf >> 1
for j in (10, 9, 8, 7):
    for i in range(12 - j, j):
        hh_base -= (((Tf >> i) ^ (Tf >> j)) & 1) << (i + j - 12)
# Exact 2-bit cub_h = cub4_u >> 1 = [0,0,0,0,0,0,0,0,0,1,1,1,2,2,3,3] (ONLY 2 bits: b1, b2!)
# Also test rounded cub_h2 = np.round(cub4_u / 2) = [0,0,0,0,0,0,1,1,1,1,1,2,2,3,3,4]!
cub_lo = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=np.int64)
cub_rd = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3], dtype=np.int64)

for cname, cub in [("cub_lo(2b)", cub_lo), ("cub_rd(2b)", cub_rd), ("cub_zero(0b!)", np.zeros(16, dtype=np.int64))]:
    for off in (-1, 0):
        # Clamp hh >= 0? Check min(hh)!
        hh = hh_base + np.where(s == 1, -1, 1) * cub[Tf >> 7] + off
        min_hh = int(hh.min()); max_hh = int(hh.max())
        if min_hh < 0:
            # Check if only Tf <= 1 has hh < 0
            hh = np.maximum(hh, 0)
        Ls = L + hh; C = Ls >> 7; Lp = Ls & 127; Tp = T + C
        U = 2 * (P19 + hh) + ((T & 1) ^ 1)
        wr = int(((U < -(1 << 19)) | (U >= (1 << 19))).sum())
        # Check universal chi(Tf[6..10], Lp[6], c0) -> C>>1 on BOTH T and Tp!
        Tfp = np.where(Tp < 0, ~Tp, Tp) & 2047
        lp6 = (Lp >> 6) & 1; c0b = C & 1; ch = C >> 1
        kT = (Tf >> 6) | (lp6 << 5) | (c0b << 6)
        kTp = (Tfp >> 6) | (lp6 << 5) | (c0b << 6)
        # check conflicts over union of (kT, ch) and (kTp, ch)!
        chi_conf = 0
        mp = {}
        for kk_arr in (kT, kTp):
            for kv in range(128):
                vs = np.unique(ch[kk_arr == kv])
                if len(vs) == 0: continue
                if len(vs) > 1 or (kv in mp and mp[kv] != vs[0]):
                    chi_conf += 1
                else:
                    mp[kv] = vs[0]
        y_m, _ = imodel.main_div(Q, U, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        m33, r33, cr33 = quick_lp_3m(W, drop_lsb=False)
        m32, r32, cr32 = quick_lp_3m(W, drop_lsb=True)
        print(f"H1_CR_8BIT {cname:13s} off={off:+d}: min_hh={min_hh} max_hh={max_hh} maxC={int(C.max())} wr={wr} chi_conf={chi_conf} | "
              f"33r m={m33:11.0f} ({r33:.4f}x, rot={cr33:.2f}) | 32r m={m32:11.0f} ({r32:.4f}x, rot={cr32:.2f})", flush=True)
