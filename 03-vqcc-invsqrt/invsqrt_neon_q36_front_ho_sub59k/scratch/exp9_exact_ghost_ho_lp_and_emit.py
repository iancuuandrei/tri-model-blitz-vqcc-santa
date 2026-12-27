"""Scratch Exp 9: Test the EXACT hardware-realizable `[GHOST] + W9` DD7 HO formula on ALL 3,133,452 inputs!
Hardware computation:
  1. `mul3_inv_zero_top(W9, C=5)` -> 12.00 T
  2. `QUAD4` on `[GHOST] + W9` (`C=5`): computes `2*(3^{-1}*P_lo) + w12 - (s13>>1) - extra_cin`
     where:
       - `w12` has ALL i+j <= 12 (including Z5^Z6 via 2-AND pre-fusion with row 4, Z5^Z7 in row 4 cin!)
       - `s13 >> 1` = `q_c0 + q_c1 + q_c2` (ONLY 3 ANDs, put in row 3, 2, 1 cin!)
     (Wait: check ALSO putting `s14 >> 1` combined with `s13 & 1` via 1 MAJ into cin -> ONLY 6 ANDs total!)
  3. `MUL3_FWD(W9, cin=GHOST, C=5)` -> `2*W9 + g = 2*P_lo + 3*w12 - 3*(s13>>1)` -> 17.00 T
  4. `TAIL` (1 row on `W9`, `C=5`!): adds `V_tail` -> `U = 2*W9 + (T & 1)`!
Test exact simple hardware `V_tail` expressions on all 3,133,452 inputs (r1=7, f2=2, r2=3, CODE=0123)!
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
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s13, s14, s15 = sum(q_l), sum(r_l), sum(t15)
z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))

# Exact 3-bit folded cubic `cub3(u3, u2, u1)` + sign Z[1]:
# u3 = Z[1]^Z[2], u2 = Z[1]^Z[3], u1 = Z[1]^Z[4], u0 = Z[1]^Z[5]!
# Wait: for T >= 0 (Z[1]=0): X is LARGER when Z[2]=0 (so magnitude bits are `m_k = 1 - (Z[1] ^ Z[k+1])`!)
m3 = 1 - (Z[1] ^ Z[2])
m2 = 1 - (Z[1] ^ Z[3])
m1 = 1 - (Z[1] ^ Z[4])
m0 = 1 - (Z[1] ^ Z[5])
a_c = m3 & m2
c_c = a_c & m1
maj_c = (m3 & m2) ^ (m3 & m1) ^ (m2 & m1)
cub3_mag = 2*m3 + 2*a_c + 4*c_c + maj_c            # 0,0,0,1,2,3,5,9 (3 ANDs!)
cub4_mag = cub3_mag + (m3 & (m2 | m1) & m0)         # +1 for u=11,13,15 (4 ANDs!)
# Signed cubic in V-units: +cub if Z[1]==0 else -cub (i.e. `(1 - 2*Z[1]) * cub_mag`)!
# Note: in two's complement, `sgn * cub = (cub ^ -Z[1]) + Z[1]` (complement + cin = Z[1]!! ZERO extra ANDs!)
cub3_V = (1 - 2*Z[1]) * cub3_mag
cub4_V = (1 - 2*Z[1]) * cub4_mag
# Also exact 5-bit V-LUT for reference:
idx5 = (Z[1]<<4)|(Z[2]<<3)|(Z[3]<<2)|(Z[4]<<1)|Z[5]
def best5_V(rem_C, sh=0.6):
    # Best integer in V-units for each of 32 buckets!
    lut = np.array([int(round(float(np.mean((ideal_C + sh - rem_C - t0)[idx5 == k])) / 2.0)) for k in range(32)], dtype=np.int64)
    return lut[idx5], lut

# Hardware base after `QUAD4([GHOST]+W9)` + `MUL3_FWD(W9, cin=GHOST)`:
# Exact value in `2*W9` = `(3*w12 - 3*(s13>>1)) & ~1`!
# Wait: check `((3*w12 - 3*(s13>>1) + bias_g) >> 1)`!
# Because GHOST starts at `0` (or `1` -> bias_g = 1 -> +3 in C!),
# `W9_after_mul3 = (3*w12 - 3*(s13>>1) + bias_g) >> 1`!
# WAIT A SECOND!! CHECK `bias_g` = `t0` (initializing `GHOST` to `t0 = T & 1` or `~t0`!! ZERO GATES!!):
# If `GHOST` is initialized to `g_init` (ANY linear bit of T, e.g. `t0` or `Z[12]`, ZERO GATES!!),
# then `3 * (2*W + g_init)` adds `3 * g_init`! No, `GHOST` is bit -1 of `w12`, so `g_init` shifts `W9` by `0` or `+1` when `GHOST` carries!
# Even better: check `GHOST` with `s13 & 1` AND `s14 >> 1`!
lsb13 = s13 & 1
d0 = (r_l[0] & r_l[1]) ^ (r_l[0] & r_l[2]) ^ (r_l[1] & r_l[2])
rs = r_l[0] ^ r_l[1] ^ r_l[2]
d1 = (rs & r_l[3]) ^ (rs & r_l[4]) ^ (r_l[3] & r_l[4])
# Note: d0 + d1 == s14 >> 1 EXACTLY (ONLY 2 ANDs!!)!
assert np.array_equal(d0 + d1, s14 >> 1)
# Combine (lsb13, d0, d1) -> m1314 = MAJ(lsb13, d0, d1) (1 AND, weight -1.5 in V = -3 in C!!)
# + u1314 = lsb13 ^ d0 ^ d1 (0 ANDs, weight -0.75 in V = -1.5 in C!!)!
m1314 = (lsb13 & d0) ^ (lsb13 & d1) ^ (d0 & d1)
u1314 = lsb13 ^ d0 ^ d1
assert np.array_equal(2*m1314 + u1314, lsb13 + (s14 >> 1))

# WAIT A SECOND!! Look at `3*w12 - 3*(s13>>1) - 3*m1314`!!
# ALL THREE ARE MULTIPLES OF 3 -> `m1314` GOES INSIDE `mul3` (wait: `4` cin slots: Z5^Z7, q_c0, q_c1, q_c2;
# and `m1314` has weight -3 in C = -1.5 in V -> or add `-2*m1314 - u1314`? Wait: `3*m1314 + 1.5*u1314 = 1.5*(lsb13 + s14>>1)`!
# In V-units: `-1.5*m1314 - 0.75*u1314`, OR simply in V-units: `-(lsb13 + d0 + d1)` has weight -1 per bit -> `0.75*(lsb13 + (s14>>1))`!)
# WAIT A SECOND!! CHECK `C_base = 3*w12 - 3*(s13>>1)` + `2 * V_tail` + `t0`:
# Notice `3*w12 - 3*(s13>>1)` ALREADY has parity `g_out = (w12 ^ (s13>>1)) & 1`,
# so `W9_val = (3*w12 - 3*(s13>>1) + g_bias) >> 1` -> `2*W9_val + t0`!
# Look at the residue `3*w12 - 3*(s13>>1) + g_bias` mod 2:
# If `g_bias` is `0`, `floor(X/2)` drops `0.5*(X & 1)`.
# Wait: `X & 1` IS `(w12 ^ (s13>>1)) & 1`, which is ALREADY known!
# Even simpler: check BOTH exact `((3*w12 - 3*(s13>>1) - 3*m1314) >> 1)` AND `((3*w12 - 3*(s13>>1)) >> 1)`!

def mk_ghost(inside_mul3_C, tail_V, sh=0.6):
    # `inside_mul3_C` is `3 * (...)` inside `[GHOST]+W9` -> after `MUL3_FWD(W9, cin=GHOST)`, `W9` gets `inside_mul3_C >> 1`!
    # Wait: check exact shift: `2 * W9_after = (inside_mul3_C & ~1)`!
    # Plus `2 * tail_V` + `t0`!
    # Add constant `const_V` (free!) to center mean to `ideal_C + sh`:
    base = (inside_mul3_C & ~1) + 2 * tail_V + t0
    const_V = int(round(float(np.mean(ideal_C + sh - base)) / 2.0))
    C = base + 2 * const_V
    return C

# Test 8 super-clean ZERO-POPCOUNT-COMBINER hardware tables!
tabs = {}
# 1. `cub3_V` (3 ANDs!) + `-(lsb13 + (s14>>1))` (5 ANDs total for s13+s14!) -> NO s15, NO z6, NO f5 LUT!!
#    WAIT A SECOND! Check `-0.75*(lsb13 + s14>>1)` ≈ `-1 * (m1314 + u1314)` (= `-1` for 1, `-2` for 2, `-2` for 3! Actually `m1314` is weight `-1.5`, `u1314` is weight `-0.75`, so `-(2*m1314 + u1314)` = `-(lsb13 + d0 + d1)`!)
#    Or `-3*m1314` inside mul3 (`-1.5` in V) + `-u1314` in tail (`-1` in V)!!
tabs["G_cub3_m1314_u1314"]       = mk_ghost(3*w12 - 3*(s13>>1) - 3*m1314, cub3_V - u1314)
tabs["G_cub4_m1314_u1314"]       = mk_ghost(3*w12 - 3*(s13>>1) - 3*m1314, cub4_V - u1314)
tabs["G_cub4_m1314_u1314_z6"]    = mk_ghost(3*w12 - 3*(s13>>1) - 3*m1314, cub4_V - u1314 - z6_edge)
tabs["G_cub4_m1314_u1314_15b1"]  = mk_ghost(3*w12 - 3*(s13>>1) - 3*m1314, cub4_V - u1314 - (s15 >= 3).astype(np.int64))
# Wait: what if `m1314` is NOT inside mul3 (so ZERO extra cin needed!), just `-round(0.75*(lsb13 + d0 + d1))` = `-(m1314 + (m1314 | u1314))` (`0->0, 1->1, 2->2, 3->2`)!
t_1314 = m1314 + (m1314 | u1314)  # 0->0, 1->1, 2->2, 3->2!!
tabs["G_cub4_t1314"]             = mk_ghost(3*w12 - 3*(s13>>1), cub4_V - t_1314)
tabs["G_cub4_t1314_15b1"]        = mk_ghost(3*w12 - 3*(s13>>1), cub4_V - t_1314 - (s15 >= 3).astype(np.int64))
tabs["G_cub4_t1314_z6_15b1"]     = mk_ghost(3*w12 - 3*(s13>>1), cub4_V - t_1314 - z6_edge - (s15 >= 3).astype(np.int64))
# AND test with exact `best5_V` instead of `cub4_V` (same 5-bit Z[1..5] LUT, optimal rounding!):
b5_1, _ = best5_V(((3*w12 - 3*(s13>>1) - 3*m1314) & ~1) - 2*u1314)
tabs["G_f5_m1314_u1314"]         = mk_ghost(3*w12 - 3*(s13>>1) - 3*m1314, b5_1 - u1314)
b5_2, _ = best5_V(((3*w12 - 3*(s13>>1) - 3*m1314) & ~1) - 2*u1314 - 2*(s15 >= 3).astype(np.int64))
tabs["G_f5_m1314_u1314_15b1"]    = mk_ghost(3*w12 - 3*(s13>>1) - 3*m1314, b5_2 - u1314 - (s15 >= 3).astype(np.int64))
# ALSO test adding `r_rem = s14 & 1` (`0` ANDs!) + `s15 >= 3` into `GHOST` init (`g_init = r_rem` or `t0` -> FREE!!):
# WAIT A SECOND!! WHAT HAPPENS WHEN WE INITIALIZE `GHOST` TO `g_init = (s14 & 1)` OR `t0`?!
# Check: `floor((3*X + g_init)/2)` shifts by `0` or `+1`!
# Better: put `3 * w12 - 3*(s13>>1) - 3*m1314` + `(-1 * u1314)` + `(-1 * (s15>>1)?)`:
# Wait: check `s15` weight in C is `-0.375`, so `-(s15 >> 1)` has weight `-0.75` in C (`-0.375` in V)!
# Combine `(r_rem, s15>>1)` -> `m1415 = MAJ(r_rem, e0, e1)` (`weight -0.75` in V!!)!
e0 = (t15[0]&t15[1])^(t15[0]&t15[2])^(t15[1]&t15[2])
es = t15[0]^t15[1]^t15[2]
e1 = (es&t15[3])^(es&t15[4])^(t15[3]&t15[4])
m1415 = ((s14&1)&e0)^((s14&1)&e1)^(e0&e1)
# Now (lsb13, d0, d1, m1415) are 4 bits of weight -0.75 in V!
# Compress 4 bits -> 2 bits of weight -1.5 in V (`m_a = lsb13 & d0`, `m_b = d1 & m1415`, `m_c = (lsb13^d0)&(d1^m1415)`) + 1 bit `u_4` of weight -0.75 in V!
ma = lsb13 & d0; mb = d1 & m1415; mc = (lsb13 ^ d0) & (d1 ^ m1415); u4 = lsb13 ^ d0 ^ d1 ^ m1415
b5_3, _ = best5_V(((3*w12 - 3*(s13>>1) - 3*(ma+mb+mc)) & ~1) - 2*u4)
tabs["G_f5_full15_tree"]         = mk_ghost(3*w12 - 3*(s13>>1) - 3*(ma+mb+mc), b5_3 - u4)
tabs["G_cub4_full15_tree"]       = mk_ghost(3*w12 - 3*(s13>>1) - 3*(ma+mb+mc), cub4_V - u4)

# Cap C[2036] <= 3056 if needed!
for nm, C in list(tabs.items()):
    if C[2036 + 2048] >= 3058:
        C = C.copy(); C[idx5 == 0] -= 2; tabs[nm] = C
    e = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    print(f"  {nm:26s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} C2036={C[2036+2048]} coll={coll}", flush=True)

# Full 3.13M LP on r1=7, f2=2, r2=3!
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

print("\n=== FULL 3.13M LP OF HARDWARE-EXACT `[GHOST]+W9` TABLES (r1=7, f2=2, r2=3, CODE=0123) ===", flush=True)
for nm, C_tab in tabs.items():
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
    print(f"  {nm:26s} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
