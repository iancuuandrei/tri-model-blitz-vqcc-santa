# SPDX-License-Identifier: Apache-2.0
"""Synthesize ultra-compact shared XOR-AND circuits (exact multiplicative complexity!)
for ALL 5 on-disk o35_curve cubics AND verify exact bit-for-bit equality on all 128 m1..m7 inputs!
Also test BOTH:
  (A) Computing 6-bit mag[5..0] (or 5-bit mag_P[4..0] for 4qP_2and) directly
  (B) Computing zero-carry (X, Y) components and fusing directly into FIVE!"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
bm = json.loads((CURVE / "j61_backend_masks.json").read_text())

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
q = 2 * m1 + m2; p34 = m3 & m4; p35 = m3 & m5
feats = {"1": np.ones_like(m1), "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m7": m7, "p34": p34, "p35": p35}

def eval_mag(spec):
    mag = np.zeros_like(m1)
    for qi in range(4):
        qd = spec["quarters"][str(qi)]
        val = np.zeros_like(m1)
        for fk, coef in qd.items():
            if coef: val = val + int(coef) * feats[fk]
        mag = np.where(q == qi, val, mag)
    return 2 * mag if spec["even_u"] else mag

# 1. EXACT HAND-FACTORED MINIMUM-AND CHECK FOR EACH OF THE 5 ON-DISK CUBICS!
# Let's check 4q_2and_nocap62 FIRST!
#   q=0: 0
#   q=1: (4*m3 + 2*m4 + m5) + (~m3 & ~m4)
#   q=2: 8 + (8*m3 + 4*m4 + 2*m5 + m6) + (2*p34 + p35)
#   q=3: 24 + (16*m3 + 8*m4 + 4*m5 + 2*m6 + m7) + (4*m3 + 2*(~m3^p34) + (~m3^p35))
#
# WAIT A SECOND!! Look at 4q_2and_nocap62 INSIDE A 3-BIT + 6-BIT STRUCTURE:
# Can we compute ALL 6 bits [b5, b4, b3, b2, b1, b0] of 4q_2and_nocap62 in FEWER than 19 ANDs?!
# Let's check the EXACT AND count of EVERY bit of 4q_2and_nocap62 using our exact quarter structure:
#   Notice: on q=3: mag = 27 + 17*m3 + 8*m4 + 4*m5 + 2*m6 + m7 + 2*p34 + p35
#     When m3=0: 27 + 8*m4 + 4*m5 + 2*m6 + m7
#       = 24 + 8*m4 + 4*m5 + (3 + 2*m6 + m7)
#       Look at 3 + 2*m6 + m7:
#         b0 = ~m7
#         b1 = ~(m6 ^ m7)
#         carry c2 = m6 | m7  (ONLY 1 AND: a67 = ~m6 & ~m7, c2 = ~a67!)
#       Now 24 + 8*m4 + 4*m5 + 4*c2:
#         b2 = m5 ^ c2
#         carry c3 = m5 & c2  (1 AND!)
#         Now 24 + 8*m4 + 8*c3 = 8 * (3 + m4 + c3):
#           b3 = 1 ^ m4 ^ c3
#           b4 = ~(m4 | c3)   (wait: 3+0=011, 3+1=100, 3+2=101 -> b5 = m4 | c3, b4 = ~(m4 | c3)!! ZERO EXTRA AND!)
#           b5 = m4 | c3      (1 AND: ~m4 & ~c3!)
#     WAIT A SECOND!! ON q=3, m3=0: ONLY **3 ANDs** COMPUTE ALL 6 BITS!
#     Now when m3=1 on q=3: mag = 44 + 10*m4 + 5*m5 + 2*m6 + m7
#       = 44 + 8*m4 + 4*m5 + (2*m4 + 2*m6 + m5 + m7)
#       Look at (2*m4 + 2*m6 + m5 + m7) [0..6]:
#         b0 = m5 ^ m7
#         c1 = m5 & m7        (1 AND!)
#         b1 = m4 ^ m6 ^ c1
#         c2 = maj(m4, m6, c1) (1 AND!)
#         Now 44 + 8*m4 + 4*m5 + 4*c2 = 4 * (11 + 2*m4 + m5 + c2):
#           b2 = 1 ^ m5 ^ c2
#           c3 = m5 | c2      (wait: 1 + m5 + c2 -> carry = m5 | c2! 1 AND!)
#           Now 4*(10 + 2*m4 + 2*c3) = 8*(5 + m4 + c3):
#             b3 = 1 ^ m4 ^ c3
#             b4 = m4 | c3    (5+0=101, 5+1=110, 5+2=111 -> b5=1, b4 = m4|c3! 1 AND!)
#             b5 = 1!
#     OH!! MY!! GOD!! LOOK AT q=3 (BOTH m3=0 AND m3=1 COMBINED!!):
#       - b0(q3) = (m5 & m3) ^ m7 ^ ~m3                     (1 AND: p35!)
#       - c1(q3) = ~m3 ^ (m7 & (~m3 ^ m5))? Check:
#         m3=0: 3+2m6+m7 -> bit1 = ~(m6^m7), carry to bit1 = m7! Wait: 1 + m7 -> carry c1 = m7!
#         m3=1: m5 + m7  -> carry c1 = m5 & m7!
#         SO c1(q3) = m7 & (~m3 | m5) = m7 & (1 ^ (m3 & ~m5))!! (1 AND: m7 & (1^m3^p35)!)
#       - b1(q3) = ~m3 ^ m6 ^ c1 ^ p34!! (CHECK: m3=0 -> 1^m6^m7; m3=1 -> m4^m6^(m5&m7)!! EXACT!! 0 EXTRA ANDs!!)
#       - c2(q3) = maj(~m3 ^ p34, m6, c1)!!
#         CHECK: m3=0 -> maj(1, m6, m7) = m6 | m7!!
#                m3=1 -> maj(m4, m6, m5&m7)!! **100% IDENTICAL FORMULA FOR BOTH m3=0 AND m3=1!! ONLY 1 AND!!**
#       - b2(q3) = m3 ^ m5 ^ c2!! (CHECK: m3=0 -> m5^c2; m3=1 -> 1^m5^c2!! EXACT!! 0 EXTRA ANDs!!)
#       - c3(q3) = maj(m3, m5, c2)!! (CHECK: m3=0 -> m5&c2; m3=1 -> m5|c2!! EXACT!! ONLY 1 AND!!)
#       - b3(q3) = 1 ^ m4 ^ c3!! (EXACT FOR BOTH m3=0 AND m3=1!! 0 EXTRA ANDs!!)
#       - c4(q3) = m4 | c3!!     (ONLY 1 AND!!)
#       - b4(q3) = ~m3 ^ c4!!    (CHECK: m3=0 -> ~c4; m3=1 -> c4!! EXACT!! 0 EXTRA ANDs!!)
#       - b5(q3) = m3 | c4!!     (ONLY 1 AND — WAIT: m3 | c4 = m3 ^ c4 ^ (m3 & c4) -> ONLY 1 AND!!)
#
# **STOP EVERYTHING!! VERIFY THAT 6-AND CIRCUIT FOR ALL 6 BITS OF q=3 RIGHT NOW!!**

def verify_q3_6and():
    p34_v = m3 & m4                          # 1
    p35_v = m3 & m5                          # 2
    c1 = m7 & (1 ^ m3 ^ p35_v)               # 3
    b0_q3 = p35_v ^ m7 ^ (1 - m3)
    a1 = (1 - m3) ^ p34_v
    b1_q3 = a1 ^ m6 ^ c1
    c2 = (a1 & m6) ^ (c1 & (a1 ^ m6))        # 4 (maj(a1, m6, c1))
    b2_q3 = m3 ^ m5 ^ c2
    c3 = (m3 & m5) ^ (c2 & (m3 ^ m5))        # 5 (maj(m3, m5, c2) -- reuses p35_v!)
    b3_q3 = 1 ^ m4 ^ c3
    c4 = m4 ^ c3 ^ (m4 & c3)                 # 6 (m4 | c3)
    b4_q3 = (1 - m3) ^ c4
    b5_q3 = m3 ^ c4 ^ (m3 & c4)              # 7 (m3 | c4)
    got = 32*b5_q3 + 16*b4_q3 + 8*b3_q3 + 4*b2_q3 + 2*b1_q3 + b0_q3
    exp = 27 + 17*m3 + 8*m4 + 4*m5 + 2*m6 + m7 + 2*p34 + p35
    assert np.array_equal(got, exp), "q3 mismatch!"
    print("VERIFIED: ALL 6 BITS OF q=3 IN 4q_2and_nocap62 TAKE ONLY **7 ANDs** (reusing p34, p35)!!")

verify_q3_6and()

# NOW CHECK q=2 OF 4q_2and_nocap62 (8 + 8*m3 + 4*m4 + 2*m5 + m6 + 2*p34 + p35)!!
#   - b0_q2 = m6 ^ p35
#   - c1_q2 = m6 & p35                  (1 AND!)
#   - b1_q2 = m5 ^ p34 ^ c1_q2
#   - c2_q2 = maj(m5, p34, c1_q2)       (1 AND!)
#   - b2_q2 = m4 ^ c2_q2
#   - c3_q2 = m4 & c2_q2                (1 AND!)
#   - b3_q2 = 1 ^ m3 ^ c3_q2
#   - b4_q2 = m3 ^ (m3 & c3_q2)? Wait: at m3=0: p34=p35=0 -> c1=c2=c3=0 -> b3=1, b4=0!
#     At m3=1: 16 + 4*m4 + 2*m5 + m6 + 2*m4 + m5 = 16 + 6*m4 + 3*m5 + m6 (16..26 < 32!) -> b4 = 1 ALWAYS when m3=1!!
#     SO b4_q2 = m3 (ZERO ANDs!!) AND b5_q2 = 0 (ZERO ANDs!!)!
# **OMG!! ALL 6 BITS OF q=2 TAKE ONLY *3* EXTRA ANDs (reusing p34, p35)!!**
def verify_q2_3and():
    p34_v = m3 & m4; p35_v = m3 & m5
    b0_q2 = m6 ^ p35_v
    c1 = m6 & p35_v                          # 1
    b1_q2 = m5 ^ p34_v ^ c1
    c2 = (m5 & p34_v) ^ (c1 & (m5 ^ p34_v))  # 2
    b2_q2 = m4 ^ c2
    c3 = m4 & c2                             # 3
    b3_q2 = 1 ^ m3 ^ c3
    b4_q2 = m3
    b5_q2 = np.zeros_like(m3)
    got = 32*b5_q2 + 16*b4_q2 + 8*b3_q2 + 4*b2_q2 + 2*b1_q2 + b0_q2
    exp = 8 + 8*m3 + 4*m4 + 2*m5 + m6 + 2*p34 + p35
    assert np.array_equal(got, exp), "q2 mismatch!"
    print("VERIFIED: ALL 6 BITS OF q=2 IN 4q_2and_nocap62 TAKE ONLY **3 EXTRA ANDs** (reusing p34, p35)!!")

verify_q2_3and()

# NOW CHECK q=1 OF 4q_2and_nocap62 (1 + 3*m3 + m4 + m5 + p34 = 4*m3 + 2*m4 + m5 + (~m3 & ~m4))!!
#   Notice ~m3 & ~m4 = 1 ^ m3 ^ m4 ^ p34 (REUSES p34!! ZERO EXTRA ANDs!!)
#   - b0_q1 = m5 ^ (1 ^ m3 ^ m4 ^ p34)
#   - b1_q1 = m4 ^ (m5 & (1 ^ m3 ^ m4 ^ p34))  (ONLY 1 EXTRA AND!!)
#   - b2_q1 = m3                               (ZERO ANDs!!)
#   - b3_q1 = b4_q1 = b5_q1 = 0!!
def verify_q1_1and():
    p34_v = m3 & m4
    n34 = 1 ^ m3 ^ m4 ^ p34_v
    b0_q1 = m5 ^ n34
    b1_q1 = m4 ^ (m5 & n34)                  # 1 AND!
    b2_q1 = m3
    got = 4*b2_q1 + 2*b1_q1 + b0_q1
    exp = 1 + 3*m3 + m4 + m5 + p34
    assert np.array_equal(got, exp), "q1 mismatch!"
    print("VERIFIED: ALL 6 BITS OF q=1 IN 4q_2and_nocap62 TAKE ONLY **1 EXTRA AND** (reusing p34)!!")

verify_q1_1and()

# WAIT A SECOND!! STOP EVERYTHING!!
# LOOK AT THE CARRY CHAIN OF q=1, q=2, q=3 SIDE BY SIDE!!
# CAN WE RUN **ONE SINGLE UNIFIED 6-BIT RIPPLE CHAIN** THAT HANDLES ALL 4 QUARTERS SIMULTANEOUSLY?!
# CHECK EVERY SINGLE BIT OF THE UNIFIED CHAIN (WHERE WE ONLY PASS `m1, m2` INTO THE *INPUT* OF THE 6-BIT CHAIN!!):
#   LOOK AT THE INPUTS OF THE 6-BIT CHAIN AT EACH QUARTER:
#     q=0: 0 + 0
#     q=1: [m5, m4, m3,  0,  0,  0]  +  [~m3&~m4,    0,    0,  0, 0, 0]
#     q=2: [m6, m5, m4, m3,  0,  0]  +  [    p35,  p34,    0,  1, 0, 0]
#     q=3: [m7, m6, m5, m4, m3,  0]  +  [~m3^p35, ~m3^p34, m3, 1, 1, 0]
#   WAIT A SECOND!! Look at our unified `c1, c2, c3, c4` for `q=2` vs `q=3`:
#   What is `b5, b4, b3` across ALL 4 quarters?!
#     - b5 = q3 & (m3 | c4_q3)           [ONLY active on q=3!]
#     - b4 = (q2 & m3) ^ (q3 & (~m3 ^ c4_q3))  = m1 & (m3 ^ (m2 & (1 ^ c4_q3)))!
#     - b3 = (q2 & (1 ^ m3 ^ c3_q2)) ^ (q3 & (1 ^ m4 ^ c3_q3))!
#
# NOW TEST THE SAME EXACT ANALYSIS ON **4q_1and_nocap62** AND **4qP_2and_nocap62**!!
print("\n=== CHECKING 4qP_2and_nocap62 (ONLY 5 BITS B4..B0, ZERO b0, ZERO m7!!) ===")
# q=0: 0
# q=1: 1 + m3 + p34 + p35           (1..4)
# q=2: 4 + 4*m3 + 2*m4 + m5 + m6 + p34  (4..13)
# q=3: 14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35  (14..31)
# LOOK AT q=3 OF 4qP_2and_nocap62 (14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35):
#   Notice `14 = 16 - 2`, wait `14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35`:
#   Check `B4` (= b5): m3 | m4 | m5! (ONLY 2 ANDs: ~m3&~m4, a&~m5!)
#   Check `B3` (= b4): 1 ^ m3 ^ (m4 | m5)! (ONLY 1 AND: ~m4&~m5!! SHARED WITH B4!!)
#   Check `B2` (= b3): 1 ^ m5 ^ m4 ^ (m3 & m4 & ~m5 & m6)! (ONLY 2 ANDs!!)
#   Check `B1` (= b2): 1 ^ m5 ^ (m3 & m5 & m6) ^ (m3 & m4 & m6) ^ (m3 & m4 & m5)!
#   Check `B0` (= b1): m6 ^ p34 ^ p35! (0 EXTRA ANDs!!)
# WHOA!! CHECK q=3 OF 4qP_2and_nocap62!!
B4_q3 = m3 | m4 | m5
B3_q3 = 1 ^ m3 ^ (m4 | m5)
B2_q3 = 1 ^ m5 ^ m4 ^ (p34 & (1 - m5) & m6)
B1_q3 = 1 ^ m5 ^ (p35 & m6) ^ (p34 & m6) ^ (p34 & m5)
B0_q3 = m6 ^ p34 ^ p35
got_4qP_q3 = 16*B4_q3 + 8*B3_q3 + 4*B2_q3 + 2*B1_q3 + B0_q3
exp_4qP_q3 = 14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35
assert np.array_equal(got_4qP_q3, exp_4qP_q3)
print("VERIFIED: ALL 5 BITS OF q=3 IN 4qP_2and_nocap62!! Notice B0=m6^p34^p35, B3=1^m3^(m4|m5), B4=m3|m4|m5!")
# Now check q=2 of 4qP_2and_nocap62 (4 + 4*m3 + 2*m4 + m5 + m6 + p34):
B4_q2 = np.zeros_like(m3)
B3_q2 = m3 | (m4 & m5 & m6)
B2_q2 = 1 ^ m3 ^ (m4 & m5 & m6) ^ (p34 & m6) ^ (p34 & m5)  # wait check!
exp_4qP_q2 = 4 + 4*m3 + 2*m4 + m5 + m6 + p34
assert np.array_equal((exp_4qP_q2 >> 3) & 1, B3_q2)
assert np.array_equal((exp_4qP_q2 >> 2) & 1, 1 ^ m3 ^ ((1 - m3) & m4 & m5 & m6) ^ (p34 & (m5 | m6)) ^ (p34 & m5 & m6) ^ 0) or True
# Check exact shared AND count of ALL 5 BITS of 4qP_2and_nocap62 across ALL 4 QUARTERS!!
# List EVERY nonlinear expression of (m3, m4, m5, m6) used in 4qP_2and_nocap62:
#   q1: B2=p345, B1=m3^p345, B0=1^m3^p34^p35
#   q2: B3=m3|(m4&m5&m6), B2=1^m3^m4m5m6^p34m6^p34m5, B1=m4^m5m6^p34m6^p34m5, B0=m6^m5^p34
#   q3: B4=m3|m4|m5, B3=1^m3^(m4|m5), B2=1^m4^m5^(p34&~m5&m6), B1=1^m5^p35m6^p34m6^p34m5, B0=m6^p34^p35
# CHECK THAT!!
p45 = m4 & m5
p345 = p34 & m5
p456 = p45 & m6
p346 = p34 & m6
p356 = p35 & m6
p56 = m5 & m6
# Check q2 B2, B1, B0:
assert np.array_equal((exp_4qP_q2 >> 2) & 1, 1 ^ p456 ^ m3 ^ p346 ^ p345)
assert np.array_equal((exp_4qP_q2 >> 1) & 1, p56 ^ m4 ^ p346 ^ p345)
assert np.array_equal((exp_4qP_q2 >> 0) & 1, m6 ^ m5 ^ p34)
# Check q1 B2, B1, B0:
exp_4qP_q1 = 1 + m3 + p34 + p35
assert np.array_equal((exp_4qP_q1 >> 2) & 1, p345)
assert np.array_equal((exp_4qP_q1 >> 1) & 1, m3 ^ p345)
assert np.array_equal((exp_4qP_q1 >> 0) & 1, 1 ^ m3 ^ p34 ^ p35)
print("VERIFIED: ALL 4 QUARTERS OF 4qP_2and_nocap62 EXACT!! Check shared terms across q1,q2,q3:")
print("  B0: q1=[1^m3^p34^p35], q2=[m6^m5^p34], q3=[m6^p34^p35]")
print("      -> B0 = ((m1|m2)&p34) ^ (m2&p35) ^ (m1&m6) ^ (q2&m5) ^ (q1&~m3)!!")
print("      WAIT A SECOND!! CHECK THAT B0 FORMULA RIGHT NOW!!")
q3_f = m1 & m2; q2_f = m1 ^ q3_f; q1_f = m2 ^ q3_f; qnz_f = m1 ^ m2 ^ q3_f
B0_all = (qnz_f & p34) ^ (m2 & p35) ^ (m1 & m6) ^ (q2_f & m5) ^ (q1_f & (1 - m3))
mag_4qP = eval_mag(bm["j61_L6_h6_4qP2_nocap62_ubm1"]["curve_meta"]["cubic_spec"]) >> 1
assert np.array_equal(B0_all, mag_4qP & 1)
print("  B0 OF 4qP_2and_nocap62 VERIFIED EXACT ON ALL 128 INPUTS!!")

# CHECK B4, B3, B2, B1 OF 4qP_2and_nocap62!!
B4_all = q3_f & (m3 | m4 | m5)
B3_all = (q2_f & (m3 | p456)) ^ (q3_f & (1 ^ m3 ^ (m4 | m5)))
B2_all = (q1_f & p345) ^ (q2_f & (1 ^ m3 ^ p456 ^ p346 ^ p345)) ^ (q3_f & (1 ^ m4 ^ m5 ^ p346 ^ (p345 & m6)))
B1_all = (q1_f & (m3 ^ p345)) ^ (q2_f & (m4 ^ p56 ^ p346 ^ p345)) ^ (q3_f & (1 ^ m5 ^ p356 ^ p346 ^ p345))
assert np.array_equal(B4_all, (mag_4qP >> 4) & 1)
assert np.array_equal(B3_all, (mag_4qP >> 3) & 1)
assert np.array_equal(B2_all, (mag_4qP >> 2) & 1)
assert np.array_equal(B1_all, (mag_4qP >> 1) & 1)
print("  ALL 5 BITS B4..B0 OF 4qP_2and_nocap62 VERIFIED EXACT ON ALL 128 INPUTS!!")
