# SPDX-License-Identifier: Apache-2.0
"""Continue top-down ultra-low-AND single-word synthesis: b5, b4, b3 -> b2, b1, b0!
Check exact AND count, exact error vs 64*u^3, exact L6_h3 & L7_h5 residual spans!"""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(CURVE))
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h

t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
f_ideal = (1 << 27) * (tf ** 2 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m_arr = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
M_bin = sum(m_arr[k] << (7 - k) for k in range(1, 8))
sq_L6h3, _, _, _ = folded_square_partial_h(Zg, 14, 15, 3, max_i=7)

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
u128 = (2.0 * idx + 1.0) / 256.0
tgt64 = 64.0 * (u128 ** 3)
t_lo = idx / 128.0; t_hi = np.minimum((idx + 1) / 128.0, 8128.5 / 8192.0)
mag_lo = 64.0 * (t_lo ** 3)
mag_hi = 64.0 * (t_hi ** 3)

p12 = m1 & m2; p13 = m1 & m3; p23 = m2 & m3; p123 = p12 & m3
e7 = p123; e6 = p12 ^ p123; e5 = p13 ^ p123; e4 = m1 ^ p12 ^ p13 ^ p123
e3 = p23 ^ p123; e2 = m2 ^ p12 ^ p23 ^ p123; e1 = m3 ^ p13 ^ p23 ^ p123
p45 = m4 & m5; n45 = 1 ^ m4 ^ m5 ^ p45
a6 = e6 & n45; a7 = e7 & n45
b5 = p12 ^ a6
b4 = e5 ^ e7 ^ a6 ^ a7

def show_bit(bit, hi_val, tol=1.9, label=""):
    W = 1 << bit
    can0 = (hi_val + (W - 1) >= mag_hi - tol)
    can1 = (hi_val + W <= mag_lo + tol)
    f0 = can0 & (~can1); f1 = can1 & (~can0); bad = (~can0) & (~can1)
    unav = np.maximum(0.0, np.maximum(hi_val - mag_lo, mag_hi - (hi_val + 2*W - 1))).max()
    print(f"\n=== {label} bit {bit} (wt {W}, tol={tol}): f0={f0.sum()} f1={f1.sum()} DC={128-f0.sum()-f1.sum()} bad={bad.sum()} unav_err={unav:.2f} ===")
    for h in range(8):
        sl = slice(16*h, 16*h+16)
        pat = "".join("?" if bad[16*h+j] else ("0" if f0[16*h+j] else ("1" if f1[16*h+j] else ".")) for j in range(16))
        print(f"  H={h}: [{pat}]")
    return f0, f1, bad

# Compare TWO choices for b3:
# (A) 8 ANDs total: b3 = e4 ^ a6 ^ a7 ^ ((e5 ^ p12) & p45)
#     Wait: at H=7, R=11 (1011, 64*(123.5/128)^3 = 57.5), b5=1,b4=1,b3=0 -> max is 32+16+7 = 55! Err = 2.5!
# (B) 9 ANDs total: add m4&m6 (or m4&(m5|m6) = m4&~(~m5&~m6)) on H=7!
#     Check H=7 R=0..15: target is [43,44,45,47, 48,50,51,52, 54,55,56,57, 58,60,61,62]
#     With b5=1, b4=~n45:
#       R=0..3:  hi=32 -> rem = [11,12,13,15] -> b3=1!
#       R=4..7:  hi=48 -> rem = [ 0, 2, 3, 4] -> b3=0!
#       R=8..11: hi=48 -> rem = [ 6, 7, 8, 9] -> R=8,9: rem<=7 (b3=0), R=10,11: rem=8,9 (b3=1 if R>=10, i.e., m4&(m5|m6)!!)!
#       R=12..15:hi=48 -> rem = [10,12,13,14] -> b3=1!
#     WAIT A SECOND!! ON H=7, b3 IS: `n45 ^ (m4 & (m5 | m6))`!!
#     CHECK H=5 TOO!! On H=5: target is [16,17,17,18, 19,20,20,21, 22,23,23,24, 25,26,26,27], hi=16 ->
#       rem = [0,1,1,2, 3,4,4,5, 6,7,7,8, 9,10,10,11] -> R=11..15 has rem>=8!!
#       AND `m4 & (m5 | m6)` IS `1` ON R = 10..15 (at R=10: rem=7 -> b3=1 gives min=8, error ONLY 1.0!!)!
#     CHECK H=6 TOO!! On H=6: target is [27,28,29,30, 31,32,33,34, 35,36,37,38, 39,40,41,42]
#       R=0..3:  hi=16 -> rem = [11,12,13,14] -> b3=1!
#       R=4..11: hi=32 -> rem = [-1,0,1,2, 3,4,5,6] -> b3=0!
#       R=12..15:hi=32 -> rem = [7,8,9,10] -> R=12..15: b3=1 (`m4 & m5`!)!
#       Wait: at R=10,11 on H=6: rem = 5, 6 -> if b3=1 on R=10,11, min=8 -> err = 3.0 (too big on H=6)!
#     SO:
#       q456 = m4 & (m5 | m6) = m4 ^ (m4 & ~m5 & ~m6)  [2 ANDs: n56 = ~m5&~m6, m4_n56 = m4&n56 -> q456 = m4^m4_n56!]
#       On H=5, 7: `q456`! On H=6: `p45`!
#     WAIT A SECOND!! CHECK `b3_A` (8 ANDs) AND `b3_B` (10 ANDs: using q456 on H=5,7 and p45 on H=6)!
b3_A = e4 ^ a6 ^ a7 ^ ((e5 ^ p12) & p45)
show_bit(2, 32*b5 + 16*b4 + 8*b3_A, tol=2.6, label="b3_A (8 ANDs)")

q456 = m4 & (m5 | m6)
b3_B = e4 ^ a6 ^ a7 ^ ((e5 ^ e7) & q456) ^ (e6 & p45)
# Wait: count ANDs of b3_B!
#   1-4: p12, p13, p23, p123
#   5: p45 = m4 & m5 (gives n45 FREE!)
#   6: a6 = e6 & n45
#   7: a7 = e7 & n45
#   8: n56 = ~m5 & ~m6 -> Wait: q456 = m4 & (m5 | m6) = p45 ^ (m4 & ~m5 & m6)!!
#      NO! m5 | m6 = m5 ^ m6 ^ (m5 & m6) -> EVEN BETTER: p46 = m4 & m6, q456 = p45 | p46 = p45 ^ p46 ^ (p45 & m6)? That's 2 ANDs.
#      Better: c56 = ~m5 & ~m6 (1), m4_c56 = m4 & c56 (1) -> q456 = m4 ^ m4_c56 (2 ANDs!).
#   10: (e5 ^ e7) & q456 (1)
#   11: e6 & p45 (1)
#   WAIT: `e5 ^ e7 = p13`!! OH!! MY!! GOD!! `e5 ^ e7` IS LITERALLY **`p13` (`m1 & m3`)**!!
#   CHECK THAT!! `e5 = m1 & ~m2 & m3`, `e7 = m1 & m2 & m3` -> `e5 ^ e7 = m1 & m3 = p13`!!
#   SO `b3_B` ONLY USES `p13 & q456`!
#   AND WAIT: CAN WE AVOID `n56` BY USING `p13 & m4 & (m5 | m6)`?
#     1. `p134 = p13 & m4` (1 AND!)
#     2. `p134_n5 = p134 & ~m5` (1 AND!)
#     3. `p134_n56 = p134_n5 & ~m6` (1 AND!) -> `p13 & q456 = p134 ^ p134_n56` (ONLY 3 ANDs, AND WE ALSO GET `p134 = p13 & m4` FREE FOR b2!!)!
show_bit(2, 32*b5 + 16*b4 + 8*b3_B, tol=1.9, label="b3_B (11 ANDs)")

# NOW LOOK AT `b3_B` WITH `tol=1.9` FOR `b2`!!
# Let's ALSO check: WHAT IF `b3` ON H=6 ALSO USES `m4 & m5` AND `H=5,7` USES `q456`, HOW MANY EXTRA ANDs DO `b2, b1, b0` NEED?!
# Print exact remainder `tgt64 - (32*b5 + 16*b4 + 8*b3_B)` for EVERY H=0..7, R=0..15!
rem_B = tgt64 - (32*b5 + 16*b4 + 8*b3_B)
print("\n=== EXACT REMAINDER (tgt64 - [32*b5 + 16*b4 + 8*b3_B]) BY H=0..7 ===")
for h in range(8):
    vals = " ".join(f"{rem_B[16*h+j]:4.1f}" for j in range(16))
    print(f"  H={h}: {vals}")

# CHECK `b2` (wt 4) ON THAT REMAINDER!!
# Look at where rem_B >= 4 (i.e. b2 = 1)!
# Let's also check `b3_C`: what if on H=5 we just use `p45` (so ONLY H=7 uses q456, OR H=5,6,7 all use `p45` -> b3_A!)?
# Wait: on b3_A, ONLY ONE point (H=7, R=11) had rem = 9.0 (err 2.0 vs max 7)!
# CHECK `rem_A = tgt64 - (32*b5 + 16*b4 + 8*b3_A)`!!
rem_A = tgt64 - (32*b5 + 16*b4 + 8*b3_A)
print("\n=== EXACT REMAINDER (tgt64 - [32*b5 + 16*b4 + 8*b3_A]) BY H=0..7 [8 ANDs!] ===")
for h in range(8):
    vals = " ".join(f"{rem_A[16*h+j]:4.1f}" for j in range(16))
    print(f"  H={h}: {vals}")
