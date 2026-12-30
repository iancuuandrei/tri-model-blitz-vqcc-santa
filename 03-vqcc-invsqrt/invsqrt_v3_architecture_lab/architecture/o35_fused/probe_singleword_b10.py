# SPDX-License-Identifier: Apache-2.0
"""Complete the 11..15 AND single-word 6-bit cubic synthesis (b5..b0) and test ALL of them
against exact L6_h3 & L7_h5 residuals AND check exact minimum-AND of 4q_2and_nocap62!"""
import os, sys, json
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

p12 = m1 & m2; p13 = m1 & m3; p23 = m2 & m3; p123 = p12 & m3
e7 = p123; e6 = p12 ^ p123; e5 = p13 ^ p123; e4 = m1 ^ p12 ^ p13 ^ p123
e3 = p23 ^ p123; e2 = m2 ^ p12 ^ p23 ^ p123; e1 = m3 ^ p13 ^ p23 ^ p123
q3 = p12; q2 = m1 ^ p12
p45 = m4 & m5; n45 = 1 ^ m4 ^ m5 ^ p45
a6 = e6 & n45; a7 = e7 & n45
b5 = p12 ^ a6
b4 = e5 ^ e7 ^ a6 ^ a7
a3_13 = p13 & p45
a3_6 = e6 & p45
b3_A = e4 ^ a6 ^ a7 ^ a3_13 ^ a3_6
q24 = q2 & m4
q35 = q3 & m5
b2_A = e3 ^ p12 ^ q24 ^ q35 ^ a3_13

hi_A = 32 * b5 + 16 * b4 + 8 * b3_A + 4 * b2_A
rem2_A = tgt64 - hi_A

print("=== rem2_A (tgt64 - [32*b5+16*b4+8*b3_A+4*b2_A]) [11 ANDs so far!] ===")
for h in range(8):
    vals = " ".join(f"{rem2_A[16*h+j]:4.1f}" for j in range(16))
    print(f"  H={h}: {vals}")

# CHECK b1 (wt 2) AND b0 (wt 1) ON rem2_A!!
# Look at rem2_A on each H:
#   H=0: 0..0.1   -> b1=0, b0=0
#   H=1: 0.1..1.0 -> b1=0, b0=0 (or m4 -> 0.5)
#   H=2: 1.0..3.3 -> b1=m4 (or 1), b0=...
#   H=3: -0.5..3.8 -> b1=m4! (R=0..7: -0.5..1.2 -> 0; R=8..15: 1.5..3.8 -> 1!)
#   H=4: 0.2..3.6 (R=0..7), 0.1..3.3 (R=8..15) -> b1=m5!! (R=0..3: 0.2..1.4, R=4..7: 1.8..3.2, R=8..11: 0.1..1.1, R=12..15: 1.7..3.3 -> LITERALLY m5!!)
#   H=5: -0.1..3.8 (R=0..7), 1.2..3.4 (R=8..11), 0.2..2.6 (R=12..15) -> b1=m5 on R=0..7, 1 on R=8..11, 1 on R=14..15!
#   H=6: -0.6..2.1 (R=0..3), -1.0..1.8 (R=4..7), -1.2..1.9 (R=8..11), -1.0..2.3 (R=12..15) -> LITERALLY m6!! (0011 0011 0011 0011)!!
#   H=7: -0.5..3.0 (R=0..3), 0.3..4.1 (R=4..7), 1.4..5.5 (R=8..11), -1.1..3.3 (R=12..15) -> LITERALLY m6 (or m6 | (m4&~m5))!!
#
# OH!! MY!! GOD!! STOP EVERYTHING!!
# LOOK AT `b1` ON `H = 2, 3, 4, 5, 6, 7`:
#   H=2, 3 (`q1` = m2^q3): `m4` (on H=2: 1.0..1.9 vs 2.0..3.3 -> EXACTLY m4! on H=3: -0.5..1.2 vs 1.5..3.8 -> EXACTLY m4!!)
#   H=4, 5 (`q2` = m1^q3): `m5` (on H=4: EXACTLY m5! on H=5: almost m5 ^ (m4&~m5) -> let's check!)
#   H=6, 7 (`q3` = p12):   `m6` (on H=6: EXACTLY m6! on H=7: almost m6!)
#
# CHECK **`b1 = (q1 & m4) ^ (q2 & m5) ^ (q3 & m6)`** (ONLY **+3 ANDs**, OR EVEN **+2 ANDs**: `(m2 & m4) ^ (m1 & m5) ^ (q3 & (m4 ^ m5 ^ m6))` -> wait: `q24` ALREADY COMPUTED! `q35` ALREADY COMPUTED!
#   If we use `m14, m24`? No, check: `q1&m4`, `q2&m5`, `q3&m6` = 3 ANDs -> total **14 ANDs**, OR check 2-AND / 1-AND `b1`!)
q1 = m2 ^ p12
for b1_name, b1, k_b1 in [
    ("0 (0 ANDs)",                             np.zeros_like(m1), 0),
    ("e2^e3^(q2&m5)^(q3&m6) (+2)",             e2 ^ e3 ^ (q2 & m5) ^ (q3 & m6), 2),
    ("(q1&m4)^(q2&m5)^(q3&m6) (+3)",           (q1 & m4) ^ (q2 & m5) ^ (q3 & m6), 3),
    ("(q1&m4)^(e4&m5)^(e5&(m5^m4^p45))^(q3&m6) (+4)",
                                               (q1 & m4) ^ (e4 & m5) ^ (e5 & (m5 ^ m4 ^ p45)) ^ (q3 & m6), 4),
    ("e2^(e3&m4)^(q2&m5)^(e5&(m4^p45))^(q3&m6) (+4)",
                                               e2 ^ (e3 & m4) ^ (q2 & m5) ^ (e5 & (m4 ^ p45)) ^ (q3 & m6), 4),
    ("(q1&m4)^(q2&m5)^(q3&m6)^(e7&m4&~m5) (+4)",
                                               (q1 & m4) ^ (q2 & m5) ^ (q3 & m6) ^ (e7 & (m4 ^ p45)), 4),
    ("(q1&m4)^(q2&m5)^(q3&m6)^((e5^e7)&(m4^p45)) (+4)",
                                               (q1 & m4) ^ (q2 & m5) ^ (q3 & m6) ^ (p13 & (m4 ^ p45)), 4),
]:
    # Notice `p13 & (m4 ^ p45)` = `(p13 & m4) ^ a3_13` -> ONLY 1 EXTRA AND (`p13 & m4`)!
    # Check optimal 0-AND and 1-AND b0 on top!
    for b0_name, b0, k_b0 in [
        ("0 (+0)", np.zeros_like(m1), 0),
        ("e1^e2^(m1&m7) (+1)", e1 ^ e2 ^ (m1 & m7), 1),
        ("e1^(q1&m5)^(q2&m6)^(q3&m7) (+3)", e1 ^ (q1 & m5) ^ (q2 & m6) ^ (q3 & m7), 3),
        ("m1^e2^e1 (+0)", (e1 ^ e2 ^ e3 ^ e4 ^ e5 ^ e6 ^ e7), 0),
        ("e2^e3^e5^e7 (+0)", e2 ^ e3 ^ e5 ^ e7, 0),
        ("(m1&m6)^e2 (+1)", (m1 & m6) ^ e2, 1),
        ("(q3&m7)^e2^e5 (+1)", (q3 & m7) ^ e2 ^ e5, 1),
    ]:
        mag = hi_A + 2 * b1 + b0
        c3 = sgn * mag[M_bin]
        r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
        sp = float(r.max() - r.min())
        me = float(np.max(np.abs(mag - tgt64)))
        tot_a = 11 + k_b1 + k_b0
        if sp < 9.2:
            print(f"  ANDs={tot_a:2d} | max={mag.max():2d} | err={me:4.2f} | span={sp:5.2f} | est~{87.5+2*tot_a:5.1f}T | b1={b1_name} | b0={b0_name}")

# WAIT A SECOND!! CHECK IF `b3_A` WITH `H=7, R=10..11` FIXED BY `+1 AND` (`e7 & m4 & ~m5 & m6` -> no, just `p13 & m4 & (m5|m6)`):
# Check `b3_C = b3_A ^ (e7 & (m4 ^ p45) & m6)` (fixes ONLY H=7 R=10,11 -> +2 ANDs? Wait: `m4^p45` is `m4&~m5`!)
# Better: check `b3_B` (where H=5,7 both use `q456 = m4&(m5|m6)`, +2 ANDs over b3_A!)!
q456 = m4 & (m5 | m6)
b3_B = e4 ^ a6 ^ a7 ^ (p13 & q456) ^ a3_6
# For b3_B, check optimal b2:
#   H=0,1,2: 0
#   H=3: 1 (e3)
#   H=4: m4 (e4 & m4)
#   H=5: 0000 0000 1100 0000 = m4 & ~m5 & ~m6 = m4 ^ q456!! (ZERO NEW R-ANDs!!)
#   H=6: 1111 0000 1111 0000 = ~m5
#   H=7: 1111 0000 1100 1111 = ~m5 ^ (m4 & m6) ... wait: on H=7: R=0..3:1, R=4..7:0, R=8..9:1, R=10..11:0, R=12..15:1 -> `1 ^ m5 ^ q456 ^ (m4 & m5)`!
#   CHECK THAT!! On H=7:
#     R=0..3  (m4=0,m5=0): 1^0^0^0 = 1!
#     R=4..7  (m4=0,m5=1): 1^1^0^0 = 0!
#     R=8..9  (m4=1,m5=0,m6=0): 1^0^0^0 = 1!
#     R=10..11(m4=1,m5=0,m6=1): 1^0^1^0 = 0!
#     R=12..15(m4=1,m5=1): 1^1^1^1 = 1!
#   **OH!! MY!! GOD!! `b2_B` REUSES `p13 & q456` FOR *BOTH* `H = 5` AND `H = 7`!! ZERO EXTRA ANDs FOR `q456`!!**
#   CHECK `b2_B = e3 ^ p12 ^ (e4 & m4) ^ (e5 & (m4 ^ q456)) ^ (q3 & m5) ^ (e7 & (q456 ^ p45))`
#               = `e3 ^ p12 ^ (q2 & m4) ^ (q3 & m5) ^ (p13 & q456) ^ (e7 & p45)`!!
#   Wait: `e7 & p45` = 1 AND (or `(e6^e7)&p45 = p12&p45`, replacing `e6&p45` -> +1 AND)!
#   Total ANDs for `b5, b4, b3_B, b2_B`:
#     1-4: p12, p13, p23, p123
#     5: p45; 6: a6=e6&n45; 7: a7=e7&n45
#     8: n56=~m5&~m6; 9: m4_n56=m4&n56 (q456=m4^m4_n56)
#     10: p13_q = p13 & q456
#     11: e6_p45 = e6 & p45
#     12: e7_p45 = e7 & p45
#     13: q24 = q2 & m4
#     14: q35 = q3 & m5
#   Let's check `b2_B` + cheap `b1, b0`!
b2_B = e3 ^ p12 ^ (q2 & m4) ^ (q3 & m5) ^ (p13 & q456) ^ (e7 & p45)
hi_B = 32 * b5 + 16 * b4 + 8 * b3_B + 4 * b2_B
rem2_B = tgt64 - hi_B
print("\n=== rem2_B (tgt64 - [32*b5+16*b4+8*b3_B+4*b2_B]) [14 ANDs so far!] ===")
for h in range(8):
    vals = " ".join(f"{rem2_B[16*h+j]:4.1f}" for j in range(16))
    print(f"  H={h}: {vals}")
for b1_name, b1, k_b1 in [
    ("0 (+0)", np.zeros_like(m1), 0),
    ("(q1&m4)^(q2&m5)^(q3&m6) (+3)", (q1 & m4) ^ (q2 & m5) ^ (q3 & m6), 3),
    ("e2^(e3&m4)^(e4&m5)^(e5&(m5^q456))^(e6&m6)^(e7&(m6^m4))",
     e2 ^ (e3 & m4) ^ (e4 & m5) ^ (e5 & (m5 ^ q456)) ^ (e6 & m6) ^ (e7 & (m6 ^ m4)), 5),
    ("e2^e3^(q2&m5)^(q3&m6) (+2)", e2 ^ e3 ^ (q2 & m5) ^ (q3 & m6), 2),
]:
    # Try optimal 0-AND H3 constant for b0:
    best_b0 = (1e9, 0)
    for mask8 in range(256):
        b0 = np.zeros(128, dtype=np.int64)
        for hh in range(8):
            if (mask8 >> hh) & 1: b0[16*hh:16*hh+16] = 1
        mag = hi_B + 2 * b1 + b0
        c3 = sgn * mag[M_bin]
        r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
        sp = float(r.max() - r.min())
        if sp < best_b0[0]: best_b0 = (sp, mask8, float(np.max(np.abs(mag - tgt64))), int(mag.max()))
    tot_a = 14 + k_b1
    print(f"  b3_B ANDs={tot_a:2d} | max={best_b0[3]:2d} | err={best_b0[2]:4.2f} | span={best_b0[0]:5.2f} | est~{87.5+2*tot_a:5.1f}T | b1={b1_name} | b0_H={best_b0[1]:08b}")
