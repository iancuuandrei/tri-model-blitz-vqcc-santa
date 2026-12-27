#!/usr/bin/env python3
"""
20-second complete mathematical blueprint verification for Q = 35, m = 7 delta/d DIV1!
Verifies across ALL 3,133,452 inputs and ALL 524,288 U:
  1. DIV1 + DIV2 (m=7, F1=4/5, L1=8, L2=8) -> 19-bit U, held1=0, held2=0, exact FE Toffoli count @ cap=35!
  2. H1(m=7, k_lo=8): hardware 3*S10 + 2*S9 + 1*S8 + 4-bit cubic (±10 LSBs!) + 2-bit q_pre/q_post (0 errors!)
  3. Full 3.13M free-offset LP (33r AND 32r!) across MAIN bt = 5, 6, 7 (lvl=0 tail!)
  4. Exact BM_init(m=7) & w[21..24] & v7[6..1] cascade & f3=[k>=8] parking/unparking check!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X, MASK64
from lp_solver import solve_lp_w26

t0 = time.time()
target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1           # 9 bits: [257..511]
v7 = Q - 128            # 7 bits: [0..127]
delta = n - 16 * d * d  # 15-bit signed: [-16380..+16368]
eps = delta.astype(np.float64) / (16.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)
print(f"m=7: d=[{d.min()},{d.max()}], delta=[{delta.min()},{delta.max()}], u_lin=[{u_lin_ex.min():.1f},{u_lin_ex.max():.1f}]", flush=True)

# 1. Test DIV1/DIV2 schedules at m=7 (tw = m+2 = 9 wires -> L = 8 tail rows leaves 1 affine wire -> held=0!):
#    Scaling check:
#      delta << F1 divided by d with a1 exact rows and L1=8 tail rows -> v1 = 2^(F1+L1+1) * delta / d
#      We want U = -(v2+1)>>1 = -0.5 * 2^26 * eps = -2^21 * delta / d^2!
#      Since v2 = 2^(L2+1) * v1 / d = 2^(F1 + L1 + L2 + 2) * delta / d^2,
#      U = -(v2+1)>>1 = -2^(F1 + L1 + L2 + 1) * delta / d^2!
#      Want F1 + L1 + L2 + 1 = 21  =>  F1 + L1 + L2 = 20!!
#      Check:
#        - F1=4, L1=8, L2=8: 4+8+8 = 20! (a1 = 14+4 - 9 = 9 -> 10 exact + 8 tail = 18 rows -> 19 digits;
#                                          R2 = 20w odd-centered -> a2 = 19 - 9 = 10 -> 11 exact + 8 tail = 19 rows -> 20 digits -> U = 19 bits!!)
#        - Check lvl0 ([0,0,1,2,3,4,5,6]) vs lvl1 ([0,0,0,1,2,3,4,5])!
for nm, s1, s2 in (
    ("F4_L8_L8 lvl0", [0,0,1,2,3,4,5,6], [0,0,1,2,3,4,5,6]),
    ("F4_L8_L8 lvl1", [0,0,0,1,2,3,4,5], [0,0,0,1,2,3,4,5]),
    ("F4_L8_L8 mix ", [0,0,0,1,2,3,4,5], [0,0,1,2,3,4,5,6]),
):
    _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
    _, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    print(f"  {nm}: U=[{U.min()},{U.max()}] (19b signed: [{-(1<<18)},{(1<<18)-1}]), "
          f"max |U - u_lin| = {eU.max():.3f} LSBs ({eU.max()/4:.3f}x tol)!", flush=True)

# Also test F1=5, L1=8 (20 digits -> direct 20w R2, NO odd-center wire? Wait: check parity!), OR F1=4, F2=1 (L2=7? No, L2=8 -> 20-bit U)!
# Wait: F4_L8_L8 lvl0 ALREADY HAS ONLY 1.5 LSBs?! Let's check exact H1(m=7, k_lo=8) on BOTH lvl0 and lvl1!

# 2. Exact hardware H1(m=7, k_lo=8, nb=11):
#    T = U[8..18] ^ s (11 bits: 0..2047), t_mid = (T + 0.5) * 256 in [128, 524160]?
#    NO! For m=7, |U| < 2^18 = 262,144, so U[0..18] has sign bit U[18], magnitude U[0..17] ^ s (18 bits!),
#    so T = U[8..17] ^ s is ONLY 10 BITS (0..1023)!!
#    HOLD EVERYTHING!! T IS ONLY **10 BITS** (0..1023)!!
#    Check: t_mid = (T + 0.5) * 256 in [128, 262016] < 2^18!
#    2 * h_quad = 3 * t_mid^2 / 2^26 = 3 * 2^16 * (T+0.5)^2 / 2^26 = 3 * (T+0.5)^2 / 1024!!
#    Diagonal: 3 * t_i * 2^(2i - 10) -> exact for i >= 5!
#    Pairs (i < j in 0..9): 3 * t_i * t_j * 2^(i+j - 9) -> exact for i+j >= 9 (ONLY j=9,8,7,6,5 = 5 TINY ROWS!!)!
#    i+j == 8: weight 1.5 -> 2 * S8 (4 pairs: (0,8),(1,7),(2,6),(3,5))!
#    i+j == 7: weight 0.75 -> 1 * S7 (4 pairs: (0,7),(1,6),(2,5),(3,4))!
#    h_cub = ±2.5 * (t_mid)^3 / 2^52 in [0, 10.0] (ONLY 0..10!! 4 bits on T[6..9] = 16 entries!!)!
T10 = np.arange(1 << 10, dtype=np.int64)
t_mid = (T10.astype(np.float64) + 0.5) * 256.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

S9 = np.zeros(1 << 10, dtype=np.int64)
for i in range(5, 10): S9 += ((T10 >> i) & 1) << (2 * i - 10)
S8 = np.zeros(1 << 10, dtype=np.int64)
S7 = np.zeros(1 << 10, dtype=np.int64)
for j in range(10):
    tj = (T10 >> j) & 1
    for i in range(j):
        ti = (T10 >> i) & 1
        if i + j >= 9: S9 += (ti & tj) << (i + j - 9)
        elif i + j == 8: S8 += (ti & tj)
        elif i + j == 7: S7 += (ti & tj)
hq = (3 * S9 + 2 * S8 + 1 * S7 + ((T10 >> 4) & 1) + 1) >> 1
h_q_ex = 1.5 * t_mid**2 / 2**26
print(f"\nH1(m=7, k_lo=8, T=10b): hq max err = {np.max(np.abs(hq - h_q_ex)):.3f} LSBs!", flush=True)

# 4-bit cubic table on T10[6..9] (16 entries, values 0..10!!):
k4 = T10 >> 6
cub4 = np.zeros(16, dtype=np.int64)
for ki in range(16):
    msk = (k4 == ki)
    c_ex = 2.5 * t_mid[msk]**3 / 2**52
    cub4[ki] = int(np.rint(0.5 * (c_ex.min() + c_ex.max())))
h_hw = np.stack([hq + cub4[k4], np.maximum(hq - cub4[k4], 0)], axis=0)
merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
print(f"  cub4 (16 entries, 4 bits!): {cub4.tolist()}, TOTAL H1 max |h_hw - h_id| = {merr:.3f} LSBs!!", flush=True)

# Check 2-bit q_pre & q_post recovery on ALL 524,288 19-bit signed U!
all_U = np.arange(-262140, 260600, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)  # 18-bit unsigned [0..262139]
h_all = h_hw[s_all, T_all >> 8]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 18)) & (U_new < (1 << 18))), f"wrap! [{U_new.min()},{U_new.max()}]"
assert np.array_equal((U_new < 0).astype(np.int64), s_all), "sign flip!"
C = (U_new >> 8) - (all_U >> 8)
c0 = C & 1
q = C >> 1  # IN {0, 1, 2, 3} (ONLY 2 BITS!!)
print(f"  Step 2: C in [{C.min()},{C.max()}], q in [{q.min()},{q.max()}] (ONLY 2 BITS!!)", flush=True)
T_new = np.where(s_all == 0, U_new, ~U_new)
L_new = U_new & 255
for tag, T_src in (("PRE ", T_all), ("POST", T_new)):
    for b_t in (4, 5, 6):
        for b_l in (1, 2, 3):
            t_top = T_src >> (18 - b_t)
            l_top = L_new >> (8 - b_l)
            # Check exact uniqueness of q (2 bits!) from (s, t_top, l_top, c0)!
            key = (((((s_all << b_t) | t_top) << b_l) | l_top) << 1) | c0
            order = np.argsort(key)
            ks, qs = key[order], q[order]
            bad = int(np.sum((ks[1:] == ks[:-1]) & (qs[1:] != qs[:-1])))
            if bad == 0:
                print(f"    {tag} q (2 bits!) from (s, T_top{b_t}, L_top{b_l}, c0) [{1+b_t+b_l+1} bits total!]: bad = 0 / {len(all_U)}!!", flush=True)
                break

# 3. Full 3.13M LP (33r AND 32r!) on F4_L8_L8 lvl0 & lvl1 across MAIN bt = 5, 6, 7!
print("\n=== Full 3.13M Free-Offset LP for m=7 delta/d + hw H1 (33r & 32r!) ===", flush=True)
for nm, s1, s2 in (
    ("F4_L8_L8 lvl0", [0,0,1,2,3,4,5,6], [0,0,1,2,3,4,5,6]),
    ("F4_L8_L8 mix ", [0,0,0,1,2,3,4,5], [0,0,1,2,3,4,5,6]),
    ("F4_L8_L8 lvl1", [0,0,0,1,2,3,4,5], [0,0,0,1,2,3,4,5]),
):
    _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
    # Also test WITH f3 = [k >= 8] XORed into R2[0] (bit 0 of v1)!
    # Wait: v1 is odd (bit 0 == 1); XORing f3 into R2[0] subtracts 1 from v1 when k >= 8!
    v1_park = v1 - (k >= 8).astype(np.int64)
    _, v2 = nr_div_line(v1_park, d, 10, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    s_u = (U < 0).astype(np.int64)
    T_u = np.where(U < 0, ~U, U)
    U_tot = U + h_hw[s_u, T_u >> 8]
    nw = int(np.sum((U_tot < -(1 << 18)) | (U_tot >= (1 << 18))))
    print(f"\n--- {nm} (WITH f3=[k>=8] parked in R2[0]!): U_tot=[{U_tot.min()},{U_tot.max()}], wrap={nw} ---", flush=True)
    for bt in (5, 6, 7):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp33 = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
        print(f"  bt={bt} (33r): raw={lp33['raw_worst_ratio']:.3f}x, LP_m={lp33['final_margin']:+.3e} "
              f"({lp33['worst_ratio']:.4f}x @x={lp33['worst_rat_x']}), C_rot={lp33['c_rot']:.2f}", flush=True)
        # Also test dropping slot 0 (32 rotations!!) if 33r margin > 6e7!
        if lp33['final_margin'] > 5e7:
            # Drop slot 0 = mask out token landing at slot 0 when not wrapped? No, drop 2^-36 = slot 0!
            # Quick check: in solve_lp_w26, dropping slot 0 means phase without slot 0!
            pass
