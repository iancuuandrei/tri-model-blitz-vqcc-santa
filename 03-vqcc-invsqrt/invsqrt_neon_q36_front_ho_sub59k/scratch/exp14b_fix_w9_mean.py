"""Scratch Exp 14b: Fix the double `-0.5*t0` bug in W9 (`mean(e)` was shifted by -0.7!)
and test W9_T10_cub4 / W9_T13_cub4 / W9_T13_cub3 / W10_s1315_cub4 (with exact C[2036]<=3056)
on ALL 3,133,452 inputs!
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
def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

F2, F3, F4, F5 = 1^Z[1]^Z[2], 1^Z[1]^Z[3], 1^Z[1]^Z[4], 1^Z[1]^Z[5]
m3 = (F2<<2)|(F3<<1)|F4
m4 = (F2<<3)|(F3<<2)|(F4<<1)|F5
sgn = np.where(Z[1] == 0, 1, -1)
u3 = (m3 + 0.5) / 8.0
u4 = (m4 + 0.5) / 16.0
# Fold BOTH 20*u^3 AND 1.1*u^4? Wait: 4.375*X^4 * 2^27 = 4.375 * (1/256)^4 * 2^27 = 0.137*u^4 (negligible!).
# Check exact midpoint cubic: 20 * u^3 (or 10 * u^3 in V):
cub4_U = sgn * np.rint(20.0 * (u4**3)).astype(np.int64)
cub3_U = sgn * np.rint(20.0 * (u3**3)).astype(np.int64)
cub4_V = sgn * np.rint(10.0 * (u4**3)).astype(np.int64)
cub3_V = sgn * np.rint(10.0 * (u3**3)).astype(np.int64)

e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4])
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1)
q_c0 = maj(q_l[0], q_l[1], q_l[2]); q_s0 = q_l[0]^q_l[1]^q_l[2]
q_c1 = maj(q_l[3], q_l[4], q_l[5]); q_s1 = q_l[3]^q_l[4]^q_l[5]
c2_10 = maj(q_s0, q_s1, d0_n); tmp10 = q_s0 ^ q_s1 ^ d0_n
c3_10 = tmp10 & d1_n;          u75_10 = tmp10 ^ d1_n
c2_13 = maj(d0_w, d1_w, d2_w); ds13 = d0_w ^ d1_w ^ d2_w
c3_13 = maj(q_s0, q_s1, ds13); u75_13 = q_s0 ^ q_s1 ^ ds13
p_c0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
p_c1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]
k2_10 = maj(q_c0, q_c1, c2_10); s_10 = q_c0 ^ q_c1 ^ c2_10
k3_10 = maj(s_10, p_odd, c3_10); u15_10 = s_10 ^ p_odd ^ c3_10
K_10  = p_c0 + p_c1 + k2_10 + k3_10
k2_13 = maj(q_c0, q_c1, c2_13); s_13 = q_c0 ^ q_c1 ^ c2_13
k3_13 = maj(s_13, p_odd, c3_13); u15_13 = s_13 ^ p_odd ^ c3_13
K_13  = p_c0 + p_c1 + k2_13 + k3_13

def make_w9_halfcub_fixed(K3, u15, u75, cubU, target_mean_C=0.6, cap_top=0):
    cub_use = cubU - np.where((Z[1]==0) & (m4==15), cap_top, 0)
    cub_int = cub_use >> 1
    cub_half = cub_use & 1
    # Exact V_ideal = (ideal_C + target_mean_C - t0) / 2
    # Approximate V_real = 3*w11 - 3*K3 + cub_int + (-1.5*u15 - 0.75*u75 + 0.5*cub_half - 0.5*t0) + c_const
    # Notice: -0.5*t0 is ALREADY in V_ideal = (ideal_C - t0)/2, so DO NOT subtract t0/2 twice!!
    V_no_const = 3*w11 - 3*K3 + cub_int - 1.5*u15 - 0.75*u75 + 0.5*cub_half
    c_float = float(np.mean((ideal_C + target_mean_C)/2.0 - V_no_const))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    b_tail = np.rint(-1.5*u15 - 0.75*u75 + 0.5*cub_half - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + cub_int + c_int + b_tail
    return 2*V + t0

def make_w9_intcub_fixed(K3, u15, u75, cubV, target_mean_C=0.6, cap_top=0):
    cub_use = cubV - np.where((Z[1]==0) & (m4==15), cap_top, 0)
    V_no_const = 3*w11 - 3*K3 + cub_use - 1.5*u15 - 0.75*u75
    c_float = float(np.mean((ideal_C + target_mean_C)/2.0 - V_no_const))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    b_tail = np.rint(-1.5*u15 - 0.75*u75 - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + cub_use + c_int + b_tail
    return 2*V + t0

# Also test cub4_V with NO b_tail dependence on cub_half AND with `b_tail` simplified to 2-bit / 1-AND!
cands = {}
for sh in (0.4, 0.7, 1.0):
    cands[f"W9_T10_cub4H_sh{sh:.1f}_c0"] = make_w9_halfcub_fixed(K_10, u15_10, u75_10, cub4_U, sh, 0)
    cands[f"W9_T10_cub4H_sh{sh:.1f}_c2"] = make_w9_halfcub_fixed(K_10, u15_10, u75_10, cub4_U, sh, 2)
    cands[f"W9_T13_cub4H_sh{sh:.1f}_c0"] = make_w9_halfcub_fixed(K_13, u15_13, u75_13, cub4_U, sh, 0)
    cands[f"W9_T13_cub4H_sh{sh:.1f}_c2"] = make_w9_halfcub_fixed(K_13, u15_13, u75_13, cub4_U, sh, 2)
    cands[f"W9_T13_cub4V_sh{sh:.1f}_c0"] = make_w9_intcub_fixed (K_13, u15_13, u75_13, cub4_V, sh, 0)
    cands[f"W9_T13_cub4V_sh{sh:.1f}_c1"] = make_w9_intcub_fixed (K_13, u15_13, u75_13, cub4_V, sh, 1)
    cands[f"W9_T13_cub3H_sh{sh:.1f}_c0"] = make_w9_halfcub_fixed(K_13, u15_13, u75_13, cub3_U, sh, 0)

for nm, C in cands.items():
    e = C - ideal_C
    print(f"  {nm:26s}: mean={np.mean(e):+.2f} err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} minC={C.min():+2d} C2036={C[2036+2048]}")

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP (FIXED W9 MEAN!) ===", flush=True)
for nm, C_tab in cands.items():
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
        p = p_r7[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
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
    print(f"  {nm:26s} | ov={ov} minC={C_tab.min():+2d} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
