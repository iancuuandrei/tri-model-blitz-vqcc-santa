"""Scratch Exp 8:
  1. Test ULTRA-CHEAP W10 (`3*w12`, ZERO s12 popcount!) WITH `sh = +0.6..+1.0` & `lut[0]-=2`:
     - W10_f5_s13 (ONLY 3 ANDs for s13>>1! NO s14, NO s15, NO z6!!)
     - W10_f5_s13_z6 (ONLY 4 ANDs!)
     - W10_f5_s13_r14h_z6 (ONLY 6 ANDs!)
     - W10_f6_s13 (f6 + 3 ANDs for s13!)
  2. Test AGGRESSIVE DD7 FRONT COMPRESSION (`rows_1=17`, `f1=4`, `f2=1`, `r1=5,6,7`, `r2=2,3,9`)
     with high-accuracy `W9H_f6_15` (and optimal shift `sh`) on ALL 3,133,452 inputs!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
w11 = np.full(len(T), 512, dtype=np.int64)
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s12, s13, s14, s15 = sum(p_l), sum(q_l), sum(r_l), sum(t15)
z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))
t0 = T & 1

def make_w10_sh(base_C, kbits=(1,2,3,4,5), sh=0.6):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    resid = ideal_C + sh - base_C - t0 + 0.5
    lut = np.array([int(round(float(np.mean(resid[idx == k])))) for k in range(1 << len(kbits))], dtype=np.int64)
    C = ((base_C + lut[idx]) & ~1) + t0
    if C[2036 + 2048] >= 3058:
        lut[0] -= 2
        C = ((base_C + lut[idx]) & ~1) + t0
    return C

def make_w9_half(tail_real, kbits=(1,2,3,4,5,6), sh=0.6):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + sh - 6*w11 - 2*tail_real)[idx == k])) for k in range(1 << len(kbits))])
    fc = np.rint(lut).astype(np.int64)
    def build(fc_):
        v = 3*w11 + (fc_[idx] >> 1) + np.rint(tail_real + 0.5*(fc_[idx] & 1) - 0.5*t0).astype(np.int64)
        return 2 * v + t0
    C = build(fc)
    if C[2036 + 2048] >= 3058:
        fc[0] -= 2
        C = build(fc)
    return C

# Precompute norm_root + reference once
k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); dr_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    k_all[sl] = k; q_all[sl] = q; dr_all[sl] = dr
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

def run_lp(nm, p_all, C_tab, code=CODE):
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
        p = p_all[sl].astype(np.int64) ^ code[np.maximum(0, k - 7)]
        u = 2 * p + C_tab[(p >> 7) + 2048]
        ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
        u = np.clip(u, -524288, 524287)
        y, _ = num44.main(q, u)
        w = observable(y, np.where(x <= 3, 8, k))
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
    err[:3] = 0
    fitres = solve(mask, err, tr_tol, 33, bound=1e13)
    m = int(fitres['fit']['margin'])
    crot = price_rot(33, m, baseT=2)
    print(f"{nm:34s} | ov={ov:2d} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
    return m

def make_P(rows1, f1, r1, rows2, f2, r2, off2=0):
    p_all = np.empty(N, np.int32)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        d = 2 * q_all[sl].astype(np.int64) + 1
        a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, rows1, f1, 0, r1)
        # Note: if rows1 == 17, `a` has 18 bits (`start - floor + 1 = 15 - (-2) + 1 = 18` -> `top2 = 7`!)
        top2 = rows1 - 7 - 3  # for rows1=18: 8; for rows1=17: 7!
        p, _ = a38.div(d, 7, ~a, top2, rows2, f2, off2, r2)
        p_all[sl] = p
    return p_all

print("=== PART 1: ULTRA-CHEAP W10 TABLES WITH sh=+0.6 (r1=0,7, r2=3) ===", flush=True)
p_0_3 = make_P(18, 5, 0, 18, 2, 3)
p_7_3 = make_P(18, 5, 7, 18, 2, 3)
w10_tabs = {
    "W10_f5_s13_ONLY (3 ANDs!)":      make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1), (1,2,3,4,5), 0.6),
    "W10_f5_s13_z6 (4 ANDs!)":        make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - z6_edge, (1,2,3,4,5), 0.6),
    "W10_f6_s13 (3 ANDs!)":           make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1), (1,2,3,4,5,6), 0.6),
    "W10_f5_s13_r14h (5 ANDs!)":      make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*(s14 >> 1), (1,2,3,4,5), 0.6),
    "W10_f5_s13_r14h_z6 (6 ANDs!)":   make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*(s14 >> 1) - z6_edge, (1,2,3,4,5), 0.6),
    "W10_f5_s13_r14_2b (5 ANDs!)":    make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - (s14 >> 1) - (s14 >= 3).astype(np.int64), (1,2,3,4,5), 0.6),
    "W10_f5_s13_s14ex_z6":            make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - np.rint(0.75*s14).astype(np.int64) - z6_edge, (1,2,3,4,5), 0.6),
    "W10_f6_s13_r14h (5 ANDs!)":      make_w10_sh(3*w12 - 3*(s13 >> 1) - 2*(s13 & 1) - 2*(s14 >> 1), (1,2,3,4,5,6), 0.6),
}
for nm, ct in w10_tabs.items():
    e = ct - ideal_C
    print(f"  {nm:32s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f}", flush=True)
    m0 = run_lp(nm + " r1=0", p_0_3, ct)
    if m0 > 0:
        run_lp(nm + " r1=7", p_7_3, ct)

print("\n=== PART 2: AGGRESSIVE DD7 FRONT COMPRESSION (with W9H_f6_15!) ===", flush=True)
C_best = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15), (1,2,3,4,5,6), 0.6)
C_best_s0 = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15), (1,2,3,4,5,6), 0.0)
C_best_s2 = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15), (1,2,3,4,5,6), 2.0)

front_cfgs = [
    ("r18 f1=4 r1=0 | r18 f2=2 r2=3", 18, 4, 0, 18, 2, 3, 0),
    ("r18 f1=4 r1=0 | r18 f2=2 r2=0", 18, 4, 0, 18, 2, 0, 0),
    ("r18 f1=5 r1=0 | r18 f2=1 r2=0", 18, 5, 0, 18, 1, 0, 0),
    ("r18 f1=5 r1=0 | r18 f2=1 r2=3", 18, 5, 0, 18, 1, 3, 0),
    ("r18 f1=5 r1=0 | r18 f2=2 r2=2", 18, 5, 0, 18, 2, 2, 0),
    ("r18 f1=5 r1=7 | r18 f2=2 r2=2", 18, 5, 7, 18, 2, 2, 0),
    ("r18 f1=5 r1=5 | r18 f2=2 r2=3", 18, 5, 5, 18, 2, 3, 0),
    ("r17 f1=4 r1=0 | r18 f2=3 r2=3", 17, 4, 0, 18, 3, 3, 0),
    ("r17 f1=5 r1=0 | r18 f2=3 r2=3", 17, 5, 0, 18, 3, 3, 0),
    ("r17 f1=4 r1=0 | r18 f2=3 r2=0", 17, 4, 0, 18, 3, 0, 0),
    ("r18 f1=5 r1=0 | r18 f2=1 r2=0 o1", 18, 5, 0, 18, 1, 0, 1),
    ("r18 f1=5 r1=0 | r18 f2=1 r2=3 o1", 18, 5, 0, 18, 1, 3, 1),
]
for label, r1n, f1, rl1, r2n, f2, rl2, o2 in front_cfgs:
    pp = make_P(r1n, f1, rl1, r2n, f2, rl2, o2)
    m = run_lp(label + " sh+0.6", pp, C_best)
    if m <= 0:
        m2 = run_lp(label + " sh+2.0", pp, C_best_s2)
        if m2 <= 0:
            run_lp(label + " sh+0.0", pp, C_best_s0)
