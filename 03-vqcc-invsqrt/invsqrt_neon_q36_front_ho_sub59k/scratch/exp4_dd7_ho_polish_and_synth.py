"""Scratch Exp 4: Polish NO-SLOT W9 DD7 HO to rms <= 1.1, R5_reachable == 0, L4J == 0,
AND measure exact DIV1/DIV2 micro-optimizations (undo_first, last-row carry-only, pebble11)!
"""
import sys, importlib.util
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))

import core
from core import Tape, ONE, plus, NW, K
import pebble11

# 1. Check clock=5 cubic_V + exact w11 + s12/s13 approximations for NO-SLOT W9 DD7 HO!
T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11:
            w11 -= (Z[i] ^ Z[j]) << (11 - i - j)

# Check unsigned cubic_V for clock=4 (8 bins) vs clock=5 (16 bins):
for clk in (4, 5):
    u_c = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, clk + 1))
    cub_V = np.rint((1 << 26) * (5.0 / 2.0) * (u_c ** 3)).astype(np.int64)
    nb = 1 << (clk - 1)
    step = 2048 // nb
    vals = [int(cub_V[2048 + m * step]) for m in range(nb)]
    print(f"clock={clk} unsigned cubic_V ({nb} bins): {vals}")

# Check exact error of V = 3*w11 + tail_V!
# Notice:
#   i+j=12: 5 pairs p1..p5 = (1,11),(2,10),(3,9),(4,8),(5,7), weight -1.5 in V!
#   i+j=13: 6 pairs q1..q6 = (1,12),(2,11),(3,10),(4,9),(5,8),(6,7), weight -0.75 in V!
#   HOLD ON!! Look at `p1..p5` (weight -1.5) and `q1..q6` (weight -0.75):
#   Notice TWO pairs of i+j=12: `-1.5*(p1 + p2) = -3*(p1 & p2) - 1.5*(p1 ^ p2)`!
#   AND TWO pairs of i+j=13: `-0.75*(q1 + q2) ≈ -1.5*(q1 & q2) - ...` or `-1*(q1 + q2 + q3)` (3 of 6 pairs at weight -1, zero mean error ±0.75)!
#   WAIT A SECOND!! Look at putting ALL OF `i+j <= 11` + `(5,6)` inside `mul3` (4 rows on W9!),
#   AND putting `-(p1+p2+p3+p4+p5)` (weight -1) + `-floor(s12/2)`?
#   EVEN BETTER: Look at `w12` (depth=12) vs `w11` (depth=11)!
#   In `V = (U - T[0]) / 2`:
#     Can we add TWO tiny rows outside `mul3` vs ONE row outside `mul3`?
#     Count: ONE extra row on W9 (C=5) costs 17 T, whereas TWO `AND`s inside `mul3`'s FREE `cin` slots cost ONLY **2-4 T**!!
#   STOP EVERYTHING!! CHECK HOW MANY FREE `cin` SLOTS WE HAVE INSIDE `mul3` (weight `3` in `V`!)
#   AND HOW MUCH WE CAN PACK INTO `1` SINGLE `TAIL_V` ROW (PRE-MUL3 ON W8 FOR 14.00 T, OR POST-MUL3 ON W9 FOR 17.00 T)!!
#   Look at the 4 rows of `QUAD_D11` inside `mul3`:
#     - row 4 (i=4): j=5,6,7 (bits 0..2), cin = (Z5^Z6)  [already used for (5,6)!]
#     - row 3 (i=3): j=4..8  (bits 0..4), cin = **FREE!** (weight 3 in V!)
#     - row 2 (i=2): j=3..9  (bits 0..6), cin = **FREE!** (weight 3 in V!)
#     - row 1 (i=1): j=2..10 (bits 0..8), cin = **FREE!** (weight 3 in V!)
#   WE HAVE **THREE** FREE `cin` SLOTS OF WEIGHT `-3` IN `V`!!
#     Slot 1 (row 3 cin): `a1 = p1 & p2` -> contributes `-3*(p1 & p2)` (leaving `-1.5*(p1 ^ p2)`)!
#     Slot 2 (row 2 cin): `a2 = p3 & p4` -> contributes `-3*(p3 & p4)` (leaving `-1.5*(p3 ^ p4)`)!
#     Slot 3 (row 1 cin): `a3 = (p5 & (q1^q2))` OR `a3 = (p1^p2) & (p3^p4)` -> wait:
#       If `u1 = p1 ^ p2`, `u2 = p3 ^ p4`:
#       `-1.5*(u1 + u2) = -3*(u1 & u2) - 1.5*(u1 ^ u2)`!!
#       OHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH!!!!!!!!
#       READ THAT IDENTITY AGAIN!!
#       `p1 + p2 + p3 + p4 = 2*(p1&p2) + 2*(p3&p4) + 2*((p1^p2)&(p3^p4)) + (p1^p2^p3^p4)`!! (EXACT 4-BIT POPCOUNT!!)
#       MULTIPLY BY `-1.5`:
#       **`-1.5 * (p1 + p2 + p3 + p4) = -3*(p1&p2) - 3*(p3&p4) - 3*((p1^p2)&(p3^p4)) - 1.5*(p1^p2^p3^p4)`!!**
#       EVERY SINGLE ONE OF THE FIRST THREE TERMS GOES INTO THE **THREE FREE `cin` SLOTS** OF ROWS 3, 2, 1 (ONLY 3 ANDs!! ZERO EXTRA ADDER ROWS!!)!
#       AND THE ENTIRE `p1 + p2 + p3 + p4` COLLAPSES TO **ONE SINGLE BIT** `u4 = p1 ^ p2 ^ p3 ^ p4` (WEIGHT `-1.5` IN `V`!)!!
#   NOW TEST THAT EXACT IDENTITY + `clock = 5` CUBIC IN PYTHON RIGHT NOW!!

p1, p2, p3, p4, p5 = Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]
q1, q2, q3, q4, q5, q6 = Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]

# Exact 4-bit popcount split:
c_cin1 = p1 & p2
c_cin2 = p3 & p4
c_cin3 = (p1 ^ p2) & (p3 ^ p4)
u4_rem = p1 ^ p2 ^ p3 ^ p4  # 1 single bit of weight -1.5!
# Plus p5 (1 single bit of weight -1.5)!
# Notice: `-1.5 * (u4_rem + p5) = -3 * (u4_rem & p5) - 1.5 * (u4_rem ^ p5)` -> only 2 bits `u4_rem` and `p5` left!
# Now merge `u4_rem` + `p5` + `cub_V` (clock=5, 3 bits 0..8!) into ONE SINGLE POST-MUL3 (or PRE-MUL3) `TAIL_V` ROW!!
u5 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 6))
cub5 = np.rint((1 << 26) * (5.0 / 2.0) * (u5 ** 3)).astype(np.int64)
u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
cub4 = np.rint((1 << 26) * (5.0 / 2.0) * (u4 ** 3)).astype(np.int64)

for label, cub, extra_tail in [
    ("clk4 + exact4pop_cin + -(2*u4+p5)", cub4, -3*(c_cin1+c_cin2+c_cin3) - 2*u4_rem - p5),
    ("clk5 + exact4pop_cin + -(2*u4+p5)", cub5, -3*(c_cin1+c_cin2+c_cin3) - 2*u4_rem - p5),
    ("clk5 + exact4pop_cin + -round(1.5*(u4+p5))", cub5, -3*(c_cin1+c_cin2+c_cin3) - 3*(u4_rem&p5) - (u4_rem^p5)),
    ("clk5 + exact4pop + -3*(u4&p5) - 2*(u4^p5) - (q1+q2+q3)", cub5, -3*(c_cin1+c_cin2+c_cin3) - 3*(u4_rem&p5) - 2*(u4_rem^p5) - q1 - q2 - q3),
    ("clk5 + exact_s12 + exact_s13", cub5, -np.rint(1.5*(p1+p2+p3+p4+p5) + 0.75*(q1+q2+q3+q4+q5+q6)).astype(np.int64)),
]:
    V0 = 3 * w11 + cub + extra_tail
    sh = round(float(np.mean((ideal_C - (T & 1)) / 2.0 - V0)))
    V = V0 + sh
    C = 2 * V + (T & 1)
    err = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    keep = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)
    carry = ((U_all >> 8) - (P_all >> 7))[keep]
    h = carry >> 2
    t_pre = (P_all >> 7)[keep]; t_post = (U_all >> 8)[keep]
    u7 = (U_all[keep] >> 7) & 1; c0 = carry & 1; c1 = (carry >> 1) & 1
    z_pre4 = (t_pre ^ (t_pre >> 15)) >> 7; z_post4 = (t_post ^ (t_post >> 15)) >> 7
    k_both = np.concatenate([(z_pre4 << 2) | (carry & 3), (z_post4 << 2) | (carry & 3)])
    h_both = np.concatenate([h, h])
    l4j = len(np.unique((k_both << 3) | (h_both + 2))) - len(np.unique(k_both))
    z_post5 = (t_post ^ (t_post >> 15)) >> 6
    k_rec5 = (z_post5 << 2) | (u7 << 1) | c0
    r5 = len(np.unique((k_rec5 << 1) | c1)) - len(np.unique(k_rec5))
    print(f"{label:52s} | sh={sh:+2d} err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.2f} "
          f"coll={coll} c=[{carry.min():+2d},{carry.max():2d}] L4J={l4j} R5={r5}")

# 2. Check pebble11 vs NW.plan on ALL (L, C) pairs that occur in DD7 DIV1, DIV2, HO, MAIN!
print("\n=== PEBBLE11 IMPROVEMENTS AT C=2..6, L=2..12 ===")
for C in range(2, 7):
    for L in range(2, 13):
        mv1, c1 = pebble11.path(L, C)
        mv2, c2 = NW.plan(L, C)
        if mv1 is not None and c1 < c2 - 1e-9:
            print(f"  L={L:2d} C={C}: pebble11={c1:.4f} < NW.plan={c2:.4f} (save {c2-c1:.4f})")
