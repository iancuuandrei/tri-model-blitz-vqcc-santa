"""Scratch Exp 7:
  1. Fix the single ov=1 at x=16 (T=2036) by capping lut[0] by -2 (ZERO gates!!).
  2. Test ALL ultra-cheap hardware-realizable W9H (and SEPARATED W9!) tables with sh=+0.6..+1.0
     across r1 = 0, 7, 6 (r2 = 3) with fold = P, CODE = (0, 1, 2, 3)!
  3. Find the MINIMUM-GATE W9H table that passes all 3,133,452 inputs with ov=0 and high margin!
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
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s12, s13, s14, s15 = sum(p_l), sum(q_l), sum(r_l), sum(t15)
z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))
t0 = T & 1

def make_w9_half(tail_real, kbits=(1,2,3,4,5), shift=0.6, cap_b0=True):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + shift - 6*w11 - 2*tail_real)[idx == k])) for k in range(1 << len(kbits))])
    f_int_C = np.rint(lut).astype(np.int64)
    # Cap bucket 0 (Z[1..k]=0 -> T in top bucket including T=2036!) if C(2036) >= 3058!
    def build(fc):
        v = 3*w11 + (fc[idx] >> 1) + np.rint(tail_real + 0.5*(fc[idx] & 1) - 0.5*t0).astype(np.int64)
        return 2 * v + t0
    C = build(f_int_C)
    if cap_b0 and C[2036 + 2048] >= 3058:
        f_int_C[0] -= 2
        C = build(f_int_C)
    return C

def make_w9_sep(tail_int, kbits=(1,2,3,4,5), shift=0.6, cap_b0=True):
    """PURE SEPARATED W9: V = 3*w11 + f_V_int(Z[1..k]) + tail_int (NO f_half mixing with tail!!)."""
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    resid_V = (ideal_C + shift - t0) / 2.0 - 3*w11 - tail_int
    lut_V = np.array([int(round(float(np.mean(resid_V[idx == k])))) for k in range(1 << len(kbits))], dtype=np.int64)
    C = 2 * (3*w11 + lut_V[idx] + tail_int) + t0
    if cap_b0 and C[2036 + 2048] >= 3058:
        lut_V[0] -= 1
        C = 2 * (3*w11 + lut_V[idx] + tail_int) + t0
    return C

# Build candidate tables!
tabs = {}
# A) Half-bit joint-rounded W9H (ultra-low rms!):
tabs["W9H_f5_no15_noz6"]    = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14), (1,2,3,4,5), 0.6)
tabs["W9H_f5_no15_z6"]      = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge), (1,2,3,4,5), 0.6)
tabs["W9H_f5_15b1_z6"]      = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*(s15 >= 3) + 0.5*z6_edge), (1,2,3,4,5), 0.6)
tabs["W9H_f5_15_z6"]        = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge), (1,2,3,4,5), 0.6)
tabs["W9H_f6_15"]           = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15), (1,2,3,4,5,6), 0.6)
tabs["W9H_f5_s12_s13_z6"]   = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.5*z6_edge), (1,2,3,4,5), 0.6)
tabs["W9H_f5_s12_s13_r14h"] = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.75*(s14 >> 1) + 0.5*z6_edge), (1,2,3,4,5), 0.6)
tabs["W9H_f4_15_z6"]        = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge), (1,2,3,4), 0.6)
tabs["W9H_f4_no15_z6"]      = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge), (1,2,3,4), 0.6)
# B) PURE SEPARATED W9 (NO f_half mixing! Even simpler hardware!):
tabs["W9S_f5_s12_13_14"]    = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*t0).astype(np.int64), (1,2,3,4,5), 0.6)
tabs["W9S_f5_s12_13_14_z6"] = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge + 0.5*t0).astype(np.int64), (1,2,3,4,5), 0.6)
tabs["W9S_f5_s12_13_14_15"] = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge + 0.5*t0).astype(np.int64), (1,2,3,4,5), 0.6)
tabs["W9S_f6_s12_13_14"]    = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*t0).astype(np.int64), (1,2,3,4,5,6), 0.6)
# C) ULTRA-CLEAN HARDWARE W9S: `-3*(s12>>1)` inside mul3 + SEPARATE `-(s12&1) - (s13>>1)` etc. (ZERO big popcount!!):
#    Check `tail = -3*(s12>>1) - (2*(s12&1) + s13 - (s13>>2)) - (s14>>1)` (NO rounding table at all!)
#    Wait: `-(1.5*(s12&1) + 0.75*s13) = -0.75*(2*(s12&1) + s13)`. Let M = 2*(s12&1) + s13 (0..8).
#    `M = 4*(M>>2) + (M&3)` -> `-3*(M>>2)` INSIDE mul3, and `-round(0.75*(M&3))` = `0, -1, -2, -2` = `-((M&3) + 1) >> 1`? No: `0->0, 1->1, 2->2, 3->2` = `b0 | b1` + `b1` = `b1 + (b0|b1)`!
#    AND `s14`: `-round(0.375*s14)` = `0,0,-1,-1,-2,-2` = `-(s14 >> 1)`!
M = 2*(s12 & 1) + s13
M_tail = (M & 2) // 2 + (((M & 1) | ((M & 2) >> 1)))  # 0->0, 1->1, 2->2, 3->2!! (ONLY 1 OR gate!!)
tabs["W9S_hw_M_r14h"]       = make_w9_sep(-3*(s12 >> 1) - 3*(M >> 2) - M_tail - (s14 >> 1), (1,2,3,4,5), 0.6)
tabs["W9S_hw_M_r14h_z6"]    = make_w9_sep(-3*(s12 >> 1) - 3*(M >> 2) - M_tail - (s14 >> 1) - z6_edge, (1,2,3,4,5), 0.6)
# Even simpler: shift +0.8 on W9S_f5_s12_13_14 and W9S_hw_M_r14h!
tabs["W9S_f5_s12_13_14_s1"] = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*t0).astype(np.int64), (1,2,3,4,5), 1.0)
tabs["W9S_f5_no_t0"]        = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.375*s14).astype(np.int64), (1,2,3,4,5), 0.6)
tabs["W9S_f5_s12_s13_s1"]   = make_w9_sep(-np.rint(1.5*s12 + 0.75*s13 + 0.5*t0).astype(np.int64), (1,2,3,4,5), 0.8)

for nm, C in tabs.items():
    e = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    print(f"  {nm:22s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} C2036={C[2036+2048]} coll={coll}")

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16)
P_by_r1 = {}
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    k_all[sl] = k; q_all[sl] = q
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt
    d = 2 * q + 1
    for r1 in (0, 7, 6):
        if r1 not in P_by_r1: P_by_r1[r1] = np.empty(N, np.int32)
        a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, r1)
        p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
        P_by_r1[r1][sl] = p

print("\n=== FULL 3.13M LP OF ZERO-OVERFLOW W9H & W9S (fold=P, CODE=0123!) ===", flush=True)
for nm, C_tab in tabs.items():
    for r1 in (0, 7, 6):
        p_all = P_by_r1[r1]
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
        print(f"{nm:22s} r1={r1} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
        if r1 == 0 and m <= 0:
            break
