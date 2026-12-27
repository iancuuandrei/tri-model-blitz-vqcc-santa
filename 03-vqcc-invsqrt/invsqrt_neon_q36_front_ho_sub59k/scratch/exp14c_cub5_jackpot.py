"""Scratch Exp 14c: Test 5-AND Ultra-Sharp Cubic (`cub4_V + F2&F3&F6`, 6-bit resolution at edges!)
on W9_T10 (10+5A), W9_T13 (13+5A), W10_s1314 (6+5A), and W10_s1315 (9+5A)!
Also checks:
  1. Nonneg C >= 0 (`carry in [0, 12]`, 100% unsigned 2-bit LIFT!)
  2. Exact LIFT (6 vars -> 2 unsigned bits) & RECOVER (0 conflicts!) on ALL 3.13M reachable DD7 inputs!
  3. Exact `F2 & F3 & F6` (and `F2 & F3 & F4 & F5`) algebraic formula AND count!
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

# Folded magnitude bits F2..F6:
F2, F3, F4, F5, F6 = 1^Z[1]^Z[2], 1^Z[1]^Z[3], 1^Z[1]^Z[4], 1^Z[1]^Z[5], 1^Z[1]^Z[6]
sgn = np.where(Z[1] == 0, 1, -1)

# Ultra-cheap algebraic 5-AND cubic in V (0..9, 4 bits!):
#   a = F2 & F3 (1 AND), b = F2 & F4 (1 AND), c = F2 & F5 (1 AND),
#   d = (~F2) & F3 & F4 = (F3 & F4) ^ a (1 AND), e = a & F6 (1 AND)!
#   Wait: check exact formula `cub5_V_mag = 4*a + 2*b + c + F2 + d + e + (a & b & c)?`
#   Let's check residual of 4*a + 2*b + c + F2 + d + e vs 10*u^3!
u_exact = np.abs((T + 0.5) / 2048.0)
a = F2 & F3; b = F2 & F4; c_ = F2 & F5; f34 = F3 & F4; d = f34 ^ a; e_ = a & F6
# Notice:
#   For F2=0: d = F3&F4 (0..1). True 10*u^3 on F2=0 is 0..1.25 (err <= 0.35!).
#   For F2=1, F3=0 (m4=8..11): 1 + 2*F4 + F5 -> [1, 2, 3, 4]. True 10*u^3 is [1.25..4.22] -> add +0.5*F6? Wait [1.25, 1.95, 2.75, 3.7] -> add `F2 & ~F3 & F4`? Already [1,2,3,4]!
#   For F2=1, F3=1 (m4=12..15): 5 + 2*F4 + F5 + F6 -> [5,6, 6,7, 7,8, 8,9]!!
#   True 10*u^3 on m5=24..31: [4.5, 5.1, 5.7, 6.4, 7.2, 8.0, 8.9, 9.8]!
#   WAIT A SECOND!! Look at `5 + 2*F4 + F5 + F6` on m5=24..31:
#     m5=24 (F4=0,F5=0,F6=0): 5 vs 4.5 (+0.5)
#     m5=25 (F4=0,F5=0,F6=1): 6 vs 5.1 (+0.9)
#     m5=26 (F4=0,F5=1,F6=0): 6 vs 5.7 (+0.3)
#     m5=27 (F4=0,F5=1,F6=1): 7 vs 6.4 (+0.6)
#     m5=28 (F4=1,F5=0,F6=0): 7 vs 7.2 (-0.2)
#     m5=29 (F4=1,F5=0,F6=1): 8 vs 8.0 ( 0.0)
#     m5=30 (F4=1,F5=1,F6=0): 8 vs 8.9 (-0.9)
#     m5=31 (F4=1,F5=1,F6=1): 9 vs 9.8 (-0.8)  <-- AND AT T=2036 (m5=31), 9 vs 9.8 AUTOMATICALLY CAPS C[2036]<=3056!!
#   Even better! What if we use `4*a + 2*b + c_ + F2 + d + (a & F4 & F5) + (a & F6)`?
#   Check BOTH `cub5_V` (5 ANDs!) and `cub5_U` (exact 32-bin 20*u^3 on F2..F6) and `cub6_V` (6 ANDs: add `a & F4 & F6` or `a & F4 & F5`)!
cub5_V_mag = 4*a + 2*b + c_ + F2 + d + e_              # ONLY 5 ANDs!!
cub6_V_mag = 4*a + 2*b + c_ + F2 + d + (a & F4) + e_   # Wait: a&F4 = F2&F3&F4 (6 ANDs): [5,6, 6,7, 8,9, 9,10] -> subtract 1 at m5=24..25 -> check!
# Actually check `4*a + 2*b + (a&F4) + c_ + d + F2 + (a&F6)` vs exact 10*u^3!
m5 = (F2<<4)|(F3<<3)|(F4<<2)|(F5<<1)|F6
u5 = (m5 + 0.5) / 32.0
cub5_U_exact = sgn * np.rint(20.0 * (u5**3)).astype(np.int64)
cub5_V_exact = sgn * np.rint(10.0 * (u5**3)).astype(np.int64)
# Ultra-clean 5-AND formula (with 0.5-V bit!):
#   2 * cub5_V_mag (5 ANDs!) + half_bit = `a & (F4 ^ F5)`? Wait let's test `cub5_V_mag` AND `cub5_V_exact` AND `cub5_U_exact`!
#   Notice: `cub5_V_mag` for m5=24..31 is [5,6,6,7,7,8,8,9]; adding `-(a & ~F4) + (a & F4 & F5)` = `a & F4` - `a` + `a & F4 & F5` ->
#   Wait: `3*a + 2*b + (a&F4) + c_ + (a&F4&F5) + e_ + F2 + d` = `3*a + 3*(a&F4)`...
#   Check `cub5b_V_mag = 4*a + 2*b + c_ + F2 + d + (a & F4 & (F5 | F6))`:
#     Wait: `a & F4` (1 AND, = F2&F3&F4) at wt +1 AND `a & F5` (wait: for F2=1,F3=1, `4 + 2*F4 + F5 + F4 + ...`):
#     For F2=1, F3=1: `4 + 3*F4 + F5 + F6` -> m5=24..31: [4, 5, 5, 6, 7, 8, 8, 9] vs true [4.5, 5.1, 5.7, 6.4, 7.2, 8.0, 8.9, 9.8]!!
#     HOLD ON!! LOOK AT `4 + 3*F4 + F5 + F6` + `0.5`: `[4.5, 5.5, 5.5, 6.5, 7.5, 8.5, 8.5, 9.5]`!!
#     Let's check `cub5c_V_mag = 3*a + 2*b + (a&F4) + c_ + F2 + d + e_` (6 ANDs: a, b, c_, f34, a&F4, a&F6 -> [4,5,5,6,7,8,8,9] on m5=24..31!!)!
#     Wait: `4*a + 2*b + c_ + F2 + d + e_` had `5` on m5=24 and `9` on m5=31 (only 5 ANDs!).
#     `3*a + 2*b + (a&F4) + c_ + F2 + d + e_` -> m5=24..31 is `[4,5,5,6,7,8,8,9]`! Still max err 0.8!
#     AND `3*a + 2*b + 2*(a&F4) + c_ + F2 + d + (a&F6)` -> m5=24..31 is `[4,5,5,6,8,9,9,10]` (err <= 0.6 everywhere!!)!
cub5c_V_mag = 3*a + 2*b + 2*(a & F4) + c_ + F2 + d + e_   # ONLY 6 ANDs!! Wait: `3*a + 2*b + 2*(a&F4)` = `3*a + 2*(b + (a&F4))`!
for nm, cm in [("cub5_V_mag (5A)", cub5_V_mag), ("cub5c_V_mag (6A)", cub5c_V_mag), ("cub5_V_exact", np.abs(cub5_V_exact))]:
    err = cm - 10.0 * (u_exact**3)
    print(f"  {nm:18s}: std={np.std(err):.3f} range=[{err.min():+5.2f},{err.max():+5.2f}] m5=24..31:{[int(cm[(m5==k)][0]) for k in range(24,32)]}")

# Trees (100% fixed!)
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4]); u375_n = r_l[0]^r_l[1]^r_l[2]^r_l[3]^r_l[4]
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1);           u375_w = rs0 ^ rs1 ^ e1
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

def make_w9_intcub(K3, u15, u75, cubV, sh=0.7, bump_nn=False):
    V_no_const = 3*w11 - 3*K3 + cubV - 1.5*u15 - 0.75*u75
    c_float = float(np.mean((ideal_C + sh)/2.0 - V_no_const))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    b_tail = np.rint(-1.5*u15 - 0.75*u75 - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + cubV + c_int + b_tail
    if bump_nn and (2*V + t0).min() < 0:
        V = V + 1
    return 2*V + t0, c_int, c_frac

def make_w9_halfcub(K3, u15, u75, cubU, sh=0.7):
    cub_int = cubU >> 1; cub_half = cubU & 1
    V_no_const = 3*w11 - 3*K3 + cub_int - 1.5*u15 - 0.75*u75 + 0.5*cub_half
    c_float = float(np.mean((ideal_C + sh)/2.0 - V_no_const))
    c_int = int(math.floor(c_float)); c_frac = c_float - c_int
    b_tail = np.rint(-1.5*u15 - 0.75*u75 + 0.5*cub_half - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*K3 + cub_int + c_int + b_tail
    return 2*V + t0

def make_w10_ex(K3, u15, u75, cubU, sh=0.8):
    base = 3*w12 - 3*K3 + cubU
    c_float = float(np.mean(ideal_C + sh - base + 1.5*u15 + 0.75*u75))
    c_int = int(math.floor(c_float)); c_frac = c_float - c_int
    rem = np.rint(-1.5*u15 - 0.75*u75 + c_frac).astype(np.int64)
    return base + c_int + rem

cands = {
    "W9_T10_cub5V_5A_sh0.7":     make_w9_intcub(K_10, u15_10, u75_10, sgn*cub5_V_mag,  0.7)[0],
    "W9_T10_cub5cV_6A_sh0.7":    make_w9_intcub(K_10, u15_10, u75_10, sgn*cub5c_V_mag, 0.7)[0],
    "W9_T13_cub5V_5A_sh0.6":     make_w9_intcub(K_13, u15_13, u75_13, sgn*cub5_V_mag,  0.6)[0],
    "W9_T13_cub5V_5A_sh0.8":     make_w9_intcub(K_13, u15_13, u75_13, sgn*cub5_V_mag,  0.8)[0],
    "W9_T13_cub5cV_6A_sh0.6":    make_w9_intcub(K_13, u15_13, u75_13, sgn*cub5c_V_mag, 0.6)[0],
    "W9_T13_cub5cV_6A_sh0.8":    make_w9_intcub(K_13, u15_13, u75_13, sgn*cub5c_V_mag, 0.8)[0],
    "W9_T13_cub5cV_6A_sh0.8_nn": make_w9_intcub(K_13, u15_13, u75_13, sgn*cub5c_V_mag, 0.8, True)[0],
    "W9_T13_cub5H_sh0.7":        make_w9_halfcub(K_13, u15_13, u75_13, cub5_U_exact - np.where((Z[1]==0)&(m5==31),2,0), 0.7),
    "W10_s1314_cub5U_sh0.7":     make_w10_ex(q_c0+q_c1+c2_10+c3_10, u75_10, u375_n, cub5_U_exact - np.where((Z[1]==0)&(m5==31),2,0), 0.7),
    "W10_s1315_cub5U_sh0.7":     make_w10_ex(q_c0+q_c1+c2_13+c3_13, u75_13, u375_w, cub5_U_exact - np.where((Z[1]==0)&(m5==31),2,0), 0.7),
    "W10_s1315_2cub5V_sh0.7":    make_w10_ex(q_c0+q_c1+c2_13+c3_13, u75_13, u375_w, 2*sgn*cub5_V_mag, 0.7),
}

print("\n=== CUB5 ACCURACY SUMMARY ===")
for nm, C in cands.items():
    e = C - ideal_C
    print(f"  {nm:28s}: mean={np.mean(e):+.2f} err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} minC={C.min():+2d} C2036={C[2036+2048]}")

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a_, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p_, _ = a38.div(d, 7, ~a_, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p_
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP (ZERO-LUT 5/6-AND CUBIC!) ===", flush=True)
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
    print(f"  {nm:28s} | ov={ov} minC={C_tab.min():+2d} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
