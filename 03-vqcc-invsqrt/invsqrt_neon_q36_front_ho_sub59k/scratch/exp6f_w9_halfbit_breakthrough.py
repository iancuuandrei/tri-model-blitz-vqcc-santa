"""Scratch Exp 6f: Test the W9 NO-SLOT Half-Bit Joint-Rounding Breakthrough!
Realization:
  In W9 NO-SLOT (`C = 2*V + (T & 1)`), all 4 quad rows + mul3_fwd run on 9-bit W9 with C=5 clean wires:
    mul3_inv_zt(12) + QUAD4(68) + mul3_fwd(17) + TAIL(17) = 114.00 T (vs 129.00 T for W10 -> -15.00 T!!).
  Earlier W9 failed ONLY because we rounded `s12+s13+s14+s15` and `f5` and `(T&1)` SEPARATELY (doubling rounding error to +-2 in C!).
  When we include `+0.5*(T&1)` and `-0.5*f5_half` INSIDE the joint rounding of V, the rounding error drops in HALF!
  Even better: check how `V_tail` splits into `-3*(s12>>1)` inside mul3 + 1 cheap tail row!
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

N = 3133452
BS = 65536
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

p = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s12, s13, s14, s15 = sum(p), sum(q), sum(r), sum(t15)
z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))
t0 = T & 1

def best_kbit_real(resid, bits):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in bits: idx = (idx << 1) | Z[b]
    lut = np.zeros(1 << len(bits), dtype=np.float64)
    for k in range(1 << len(bits)):
        lut[k] = float(np.mean(resid[idx == k]))
    return lut[idx], lut

def make_w9_half(tail_real, kbits=(1,2,3,4,5)):
    # ideal_V = (ideal_C - t0) / 2
    # We decompose ideal_V - 3*w11 - tail_real into F_kbit_int + 0.5*F_kbit_half (exact half-integer!)
    # Then round(tail_real + 0.5*F_kbit_half - 0.5*t0) JOINTLY!
    f_real, _ = best_kbit_real(ideal_C - 6*w11 - 2*tail_real, kbits)
    f_int_C = np.rint(f_real).astype(np.int64)  # integer in C-units = 2*f_V_int + f_half!
    f_V_int = f_int_C >> 1
    f_half = f_int_C & 1
    # Now V = 3*w11 + f_V_int + round(tail_real + 0.5*f_half - 0.5*t0)
    V = 3*w11 + f_V_int + np.rint(tail_real + 0.5*f_half - 0.5*t0).astype(np.int64)
    return 2 * V + t0

tabs = {}
# 1. Exact joint W9 with s12 + s13 + s14 + z6 (NO s15!)
tabs["W9H_f5_s12_13_14_z6"]    = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*z6_edge), (1,2,3,4,5))
# 2. + s15!
tabs["W9H_f5_s12_13_14_15_z6"] = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge), (1,2,3,4,5))
tabs["W9H_f6_s12_13_14_15"]    = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15), (1,2,3,4,5,6))
# 3. With ONLY 1-bit s15 (s15>=3 -> weight -0.5 in V? Or -0.1875*s15 ≈ -0.5*(s15>=3))!
tabs["W9H_f5_s12_13_14_r15b1_z6"] = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.5*(s15 >= 3) + 0.5*z6_edge), (1,2,3,4,5))
# 4. With ONLY s12 + s13 + (s14>>1) + z6!
tabs["W9H_f5_s12_13_r14h_z6"]  = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.75*(s14 >> 1) + 0.5*z6_edge), (1,2,3,4,5))
# 5. Hardware-exact split: `-3*(s12>>1)` inside mul3, remainder = `-(1.5*(s12&1) + 0.75*s13 + 0.375*s14 + 0.5*z6_edge + 0.5*t0 - 0.5*f_half)`!
#    Notice `1.5*s12 = 3*(s12>>1) + 1.5*(s12&1)` IS EXACT (integer multiple of 3!), so `W9H_f5_s12_13_14_z6` ALREADY splits cleanly into `-3*(s12>>1)` inside mul3 + tail!!
#    Wait: what if `f5` is ONLY 4 bits (`f4`)?
tabs["W9H_f4_s12_13_14_15_z6"] = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge), (1,2,3,4))
# 6. Check adding `-0.5*Z[7]` (1 bit) too!
tabs["W9H_f5_s12_13_14_15_z67"] = make_w9_half(-(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15 + 0.5*z6_edge + 0.156*Z[7]), (1,2,3,4,5))

for nm, C in tabs.items():
    e = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    print(f"  {nm:28s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} coll={coll}")

k_all = np.empty(N, np.int8)
q_all = np.empty(N, np.int16)
dr_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64)
tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
    k, n, q, dr = num44.M.norm_root(x)
    k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
    tv, tt = num44.reference(x)
    tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt

P_map = {}
for r1, r2 in [(0, 3), (7, 3), (0, 4)]:
    p_all = np.empty(N, np.int32)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        d = 2 * q_all[sl].astype(np.int64) + 1
        a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, r1)
        p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, r2)
        p_all[sl] = p
    P_map[(r1, r2)] = p_all

print("\n=== FULL 3.13M LP OF W9H (NO-SLOT W9 WITH HALF-BIT JOINT ROUNDING!) ===", flush=True)
for nm, C_tab in tabs.items():
    for r1, r2 in [(0, 3), (7, 3), (0, 4)]:
        p_all = P_map[(r1, r2)]
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
            u = 2 * p + C_tab[(p >> 7) + 2048]
            u_over += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        print(f"{nm:28s} r1={r1} r2={r2} | ov={u_over} bad={fitres['fit']['bad']:6d} "
              f"margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
