#!/usr/bin/env python3
"""Quick 8s check of:
1) Folding F[3] (k>=8) into U[0] (1 CNOT before MAIN!): collisions with k<8 AND 3.13M error on x=1..63!
2) Slim H1_CR (drop_b0, drop_j6, drop_q10_const2) exact 3.13M LP margins!
"""
import sys
import time
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel

WORK = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools"
z = np.load(WORK + "/m7_cr_cache.npz")
P19 = z["P19"].astype(np.int64); Q = z["Q"].astype(np.int64); k = z["k"].astype(np.int64)
xs = np.arange(1, len(P19) + 1, dtype=np.int64)
c_tt = np.load(WORK + "/m6_full_cache.npz")
tgt = c_tt["tgt"].astype(np.uint64); tol = c_tt["tol"].astype(np.float64)


def quick_lp_3m(W, drop_lsb=False):
    n_rot = 32 if drop_lsb else 33
    M8 = float(1 << 61)
    Wf = ((W >> 1) & ((1 << 32) - 1)) if drop_lsb else (W & ((1 << 33) - 1))
    nom = Wf.astype(np.float64) * float(1 << (29 if drop_lsb else 28))
    tgt_mod8 = (tgt % np.uint64(1 << 61)).astype(np.float64)
    e0 = ((-nom - tgt_mod8) % M8)
    e0 = np.where(e0 >= 0.5 * M8, e0 - M8, e0)
    mask = xs >= 16
    e0m = e0[mask]; tolm = tol[mask]; Wfm = Wf[mask]; N = len(e0m)
    active = set(np.argpartition(e0m - tolm, -2500)[-2500:].tolist())
    active.update(np.argpartition(-e0m - tolm, -2500)[-2500:].tolist())
    shifts = np.arange(n_rot, dtype=np.int64)
    d = np.zeros(n_rot); c0 = 0.0
    for _ in range(8):
        act = np.array(sorted(active), dtype=np.int64)
        B = ((Wfm[act, None] >> shifts[None, :]) & 1).astype(np.float64)
        ones = np.ones((len(act), 1))
        res = linprog(np.r_[np.zeros(n_rot + 1), -1.0],
                      A_ub=np.vstack([np.hstack([B, ones, ones]), np.hstack([-B, -ones, ones])]),
                      b_ub=np.concatenate([tolm[act] - e0m[act], tolm[act] + e0m[act]]),
                      bounds=[(-1e12, 1e12)] * (n_rot + 1) + [(-1e13, 1e13)], method="highs")
        if not res.success: return -1e18, 99.0, 999.0
        d = res.x[:n_rot]; c0 = float(res.x[n_rot]); mv = float(res.x[-1])
        new_rows = []
        for st in range(0, N, 500000):
            en = min(N, st + 500000); Wc = Wfm[st:en]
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
        en = min(N, st + 500000); Wc = Wfm[st:en]
        dp = np.full(en - st, c0)
        for j in range(n_rot):
            if d[j] != 0.0: dp += ((Wc >> j) & 1) * d[j]
        err = np.abs(e0m[st:en] + dp)
        min_sl = min(min_sl, float((tolm[st:en] - err).min()))
        max_r = max(max_r, float((err / tolm[st:en]).max()))
    eps = np.pi * max(min_sl, 1.0) / (2.0 ** 64) / n_rot
    req = n_rot * (0.56 * np.log2(1.0 / eps) + 5.3) / 4.0 if min_sl > 0 else 999.0
    return min_sl, max_r, req


T = P19 >> 7; L = P19 & 127; s = (T < 0).astype(np.int64); Tf = np.where(s == 1, ~T, T) & 2047
A_u = Tf.copy(); P10 = np.zeros_like(Tf)
for j in range(11):
    for i in range(j):
        xij = ((Tf >> i) ^ (Tf >> j)) & 1
        if i + j >= 11: A_u -= xij << (i + j - 11)
        elif i + j == 10: P10 += xij
cub4_u = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7], dtype=np.int64)
x56 = ((Tf >> 5) ^ (Tf >> 6)) & 1
sl = (Tf & 1) ^ s
cb_all = np.where(s == 1, -1, 1) * cub4_u[Tf >> 7]
cb_hi = np.where(s == 1, -1, 1) * ((cub4_u[Tf >> 7] >> 1) << 1)
q10 = (P10 + 1) >> 1

# 1. Check F[3] fold onto U[0] (1 CNOT before MAIN!)!
U_ref = 2 * (P19 + ((A_u - q10 + sl + cb_all) >> 1)) + ((T & 1) ^ 1)
k3 = (k >= 8).astype(np.int64)
U_fold = imodel._wrap(U_ref ^ k3, 20)
y_f, V_f = imodel.main_div(Q, U_fold, tail=7, top=18)
# Check collisions on (F[0..2], Q, y[3..27], V_f&3) between k>=8 and k<8!
m_hi = k >= 8
m_lo = (k < 8) & ((k & 4) == 0)  # only k=0,1,2,3 have F[2]==0!
# Pack (F0..1, Q, y3..27, rem0..1) into 64-bit key!
def pack_key(mask):
    kk = (k[mask] & 3) | ((Q[mask] - 128) << 2) | ((V_f[mask] & 3) << 9)
    for idx_j, j in enumerate(range(3, 28)):
        kk |= (y_f[j][mask] << (11 + idx_j))
    return kk
kh = set(pack_key(m_hi).tolist())
kl = pack_key(m_lo)
coll = int(np.isin(kl, list(kh)).sum())
print(f"F[3]->U[0] fold: collisions between k>=8 (63 inputs) and k<4 (F2==0): {coll}", flush=True)
# Also check exact error on x=1..63 after F[3]->U[0] fold!
W_f = imodel.end_word(k, y_f, digits=26, junk=True)
m33_f, r33_f, cr33_f = quick_lp_3m(W_f, drop_lsb=False)
print(f"F[3]->U[0] fold 3.13M LP (33r): margin={m33_f:.0f} ({r33_f:.4f}x, rot={cr33_f:.2f})", flush=True)

# 2. Check slim H1_CR variants!
for name, tot in [
    ("drop_b0",           A_u - q10 + sl + cb_hi),
    ("drop_b0_j6",        A_u + x56 - q10 + sl + cb_hi),
    ("drop_b0_q10_c2",    A_u - 2 + sl + cb_hi),
    ("drop_b0_j6_q10_c2", A_u + x56 - 2 + sl + cb_hi),
]:
    hh = tot >> 1
    U = 2 * (P19 + hh) + ((T & 1) ^ 1)
    wr = int(((U < -(1 << 19)) | (U >= (1 << 19))).sum())
    if wr > 0:
        print(f"  {name:20s}: wr={wr} (skip)", flush=True); continue
    y_m, _ = imodel.main_div(Q, U, tail=7, top=18)
    W = imodel.end_word(k, y_m, digits=26, junk=True)
    m33, r33, cr33 = quick_lp_3m(W, drop_lsb=False)
    print(f"  {name:20s}: wr={wr} | 33r m={m33:11.0f} ({r33:.4f}x, rot={cr33:.2f})", flush=True)
