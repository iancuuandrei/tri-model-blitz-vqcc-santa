"""Scratch Exp 11b: Fix the -1.5 truncation bias in `mk_3x_w10` and `mk_3x_w11` AND include
the exact 5-bit `f5` cubic+linear term (ZERO extra rows!)!
Test on ALL 3,133,452 inputs (r1=7, f2=2, r2=3, CODE=0123):
  - `3x_ideal_W10` & `3x_ideal_W11_ghost` (with proper sh=+0.6..+2.0!)
  - `3x_W10_w12_f5_s13h` (10-bit W10, ONLY 3 ANDs for s13>>1, NO s14, NO s15 -> ~172 T HO!!)
  - `3x_W11_w13_f5_NOs14` (ZERO popcount at all!!)
  - `3x_W11_w13_f5_s14h` (ONLY 2 ANDs for s14>>1! ZERO s12/s13/s15 popcount!!)
  - `3x_W11_w13_f5_s14h_z6` (2 ANDs + 1 AND z6!)
  - `3x_W11_w13_f6_s14h` (ONLY 2 ANDs for s14>>1 + f6!)
"""
import sys, math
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
t0 = T & 1

w12 = np.full(len(T), 1024, dtype=np.int64)
w13 = np.full(len(T), 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
        if i + j <= 13: w13 -= (Z[i] ^ Z[j]) << (13 - i - j)

q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s13, s14, s15 = sum(q_l), sum(r_l), sum(t15)

def mk_3x_w10_f(base_H, kbits=(1,2,3,4,5), sh=0.8):
    # W10: computes `3 * (base_H + f_H)` -> C = ((3*(base_H + f_H)) & ~1) + t0!
    # Notice `((val & ~1) + t0)` has average `val - 0.5 + 0.5 = val`!
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    target_H = (ideal_C + sh) / 3.0 - base_H
    lut = np.array([int(round(float(np.mean(target_H[idx == k])))) for k in range(1 << len(kbits))], dtype=np.int64)
    def mk(l_):
        val = 3 * (base_H + l_[idx])
        return (val & ~1) + t0
    C = mk(lut)
    while C[2036 + 2048] >= 3058:
        lut[0] -= 1; C = mk(lut)
    return C

def mk_3x_w11_f(base_H2x, kbits=(1,2,3,4,5), sh=0.8):
    # W11 ([GHOST, slot] + W9): computes `3 * (base_H2x + f_H2x)` -> drops bits 0,1 ->
    # `C = ((val >> 2) << 1) + t0`!
    # Note `((val >> 2) << 1) + t0` has average `val/2 - 0.75 + 0.5 = val/2 - 0.25`, so target `val = 2*(ideal_C + sh + 0.25)`!
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    target_H2 = (2.0 * (ideal_C + sh + 0.25)) / 3.0 - base_H2x
    lut = np.array([int(round(float(np.mean(target_H2[idx == k])))) for k in range(1 << len(kbits))], dtype=np.int64)
    def mk(l_):
        val = 3 * (base_H2x + l_[idx])
        return ((val >> 2) << 1) + t0
    C = mk(lut)
    while C[2036 + 2048] >= 3058:
        lut[0] -= 1; C = mk(lut)
    return C

tabs = {}
# Ideal baselines first!
val10 = 3 * np.rint((ideal_C + 1.0) / 3.0).astype(np.int64)
C10 = (val10 & ~1) + t0; C10[2036+2048] = min(C10[2036+2048], 3056)
tabs["3x_ideal_W10_sh1.0"] = C10
val11 = 3 * np.rint(2.0 * (ideal_C + 1.0 + 0.25) / 3.0).astype(np.int64)
C11 = ((val11 >> 2) << 1) + t0; C11[2036+2048] = min(C11[2036+2048], 3056)
tabs["3x_ideal_W11_sh1.0"] = C11

for sh in (0.8, 1.2):
    tabs[f"W10_w12_f5_s13h_s{sh}"]       = mk_3x_w10_f(w12 - (s13 >> 1), (1,2,3,4,5), sh)
    tabs[f"W10_w12_f6_s13h_s{sh}"]       = mk_3x_w10_f(w12 - (s13 >> 1), (1,2,3,4,5,6), sh)
    tabs[f"W11_w13_f5_NOs14_s{sh}"]      = mk_3x_w11_f(w13, (1,2,3,4,5), sh)
    tabs[f"W11_w13_f6_NOs14_s{sh}"]      = mk_3x_w11_f(w13, (1,2,3,4,5,6), sh)
    tabs[f"W11_w13_f5_s14h_s{sh}"]       = mk_3x_w11_f(w13 - (s14 >> 1), (1,2,3,4,5), sh)
    tabs[f"W11_w13_f6_s14h_s{sh}"]       = mk_3x_w11_f(w13 - (s14 >> 1), (1,2,3,4,5,6), sh)
    tabs[f"W11_w13_f5_s14_s15_s{sh}"]    = mk_3x_w11_f(w13 - np.rint(0.5*s14 + 0.25*s15).astype(np.int64), (1,2,3,4,5), sh)
    tabs[f"W11_w13_f6_s14_s15_s{sh}"]    = mk_3x_w11_f(w13 - np.rint(0.5*s14 + 0.25*s15).astype(np.int64), (1,2,3,4,5,6), sh)

for nm, C in tabs.items():
    e = C - ideal_C
    print(f"  {nm:26s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} C2036={C[2036+2048]}", flush=True)

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32); p_r0 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a0, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0); p0, _ = a38.div(d, 7, ~a0, 8, 18, 2, 0, 3)
    a7, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7); p7, _ = a38.div(d, 7, ~a7, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r0[sl] = p0; p_r7[sl] = p7
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP (DD7 r1=0 & r1=7, f2=2, r2=3, CODE=0123) ===", flush=True)
for nm, C_tab in tabs.items():
    for r1, p_all in [(0, p_r0), (7, p_r7)]:
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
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
        print(f"  {nm:26s} r1={r1} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
        if r1 == 0 and m <= 0:
            break
