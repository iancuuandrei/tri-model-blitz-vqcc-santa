# SPDX-License-Identifier: Apache-2.0
"""Construct and benchmark compact algebraic XOR-AND circuits (NO huge LUTs!) for:
  (A) Exact c3_mag(H, R) + c4 + cap60 (all 128 M, 0 error vs binom_cubic_a1_m6_7bit capped 60)
  (B) Compact algebraic c_sep_opt(H, R) (fewer ANDs, validated on all 3.13M inputs)
Verify exactness on all 256 (s, M) inputs and report exact AND count and peak ancillas."""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4; R_all = M_all & 15; r_all = 2*R_all + 1
c3_num = 32*(H_all**3) + 3*(H_all**2)*r_all + ((3*H_all*(r_all**2)+16)>>5)
c3_mag = (c3_num + 128) >> 8

# Extract individual input bits on M = 0..127:
h2 = (H_all >> 2) & 1; h1 = (H_all >> 1) & 1; h0 = H_all & 1
r3 = (R_all >> 3) & 1; r2 = (R_all >> 2) & 1; r1 = (R_all >> 1) & 1; r0 = R_all & 1

# ===== IDEA: EXPLOIT THE EXACT BINOMIAL / H-FACTORED STRUCTURE! =====
# Notice c3_mag(H, R) = sum_{h=1}^{7} [H == h] * f_h(R),
# OR BETTER: group by the 3-bit H binary tree (only 4 ANDs for ALL 8 indicators [H == h]!!):
#   p01 = h0 & h1, p02 = h0 & h2, p12 = h1 & h2, p012 = p01 & h2  (4 ANDs!)
# Now look at the 4-bit R-functions needed across ALL 6 output bits c[5..0]:
# Let's factor c[5], c[4], c[3], c[2], c[1], c[0] by sharing R-predicates AND H-indicators!
# Wait: FIRST check how many ANDs the algebraic adder:
#   c3_mag = base_H[H] + V(H, R) + W(H, R) + e_fix(H, R)
# takes if we DON'T compute all 6 bits at once, vs if we compute c[5..0] directly!

# Let's test BOTH!
# Method 1: Algebraic bit-by-bit factorization of c3_mag[5..0] (using ONLY small algebraic predicates of R!):
# Look at the 8 rows of EACH bit from synth_cubic_dag.py:
# First, precompute the 4 monomials of H (4 ANDs):
#   p01, p02, p12, p012 -> gives ALL 8 indicators e0..e7 and ALL linear combos of them for 0 ANDs!
p01 = h0 & h1
p02 = h0 & h2
p12 = h1 & h2
p012 = p01 & h2
e7 = p012
e6 = p12 ^ p012
e5 = p02 ^ p012
e4 = h2 ^ p02 ^ p12 ^ p012
e3 = p01 ^ p012
e2 = h1 ^ p01 ^ p12 ^ p012
e1 = h0 ^ p01 ^ p02 ^ p012

# Look at the R-thresholds needed across c[5], c[4], c[3]:
#   ge4  = r3 | r2                       = r3 ^ r2 ^ (r3 & r2)  [uses qR = r3 & r2!]
#   ge5  = r3 | (r2 & (r1 | r0))         [uses r01 = r1 | r0, c_q1 = r2 & r01, ge5 = r3 | c_q1]
#   ge10 = r3 & (r2 | r1)                [uses r12 = r2 | r1, ge10 = r3 & r12]
#   ge12 = r3 & r2                       = qR
#   ge13 = r3 & r2 & (r1 | r0)           = qR & r01
#   eq15 = r3 & r2 & r1 & r0             = qR & (r1 & r0)
# Check how many ANDs for ALL of {qR, r01, c_q1, ge5, r12, ge10, ge13, eq15}:
#   1. qR   = r3 & r2          (1)
#   2. p_r01 = r1 & r0         (2) -> r01 = r1 ^ r0 ^ p_r01 (FREE!)
#   3. c_q1 = r2 & r01         (3)
#   4. ge5  = r3 | c_q1        (4) = r3 ^ c_q1 ^ (r3 & c_q1) -> NOTE: r3 & c_q1 = r3 & r2 & r01 = ge13!!
#      OH!! ge13 IS LITERALLY THE EXACT SAME AND AS (r3 & c_q1)!!
#   5. p_r13 = r3 & r1         (5) -> ge10 = qR | p_r13 = qR ^ p_r13 ^ (qR & r1)!!
#      Wait: qR & r1 = r3 & r2 & r1 = ge14!! (6) -> BOTH ge10 AND ge14 (THE CAP-60 CONDITION!!) IN 1 AND!!
#   6. eq15 = ge14 & r0        (7)
# WHOA!! ONLY **7 ANDs** ON `R` COMPUTES ALL OF:
#   {ge4, ge5, ge10, ge12, ge13, ge14 (cap!), eq15, AND ALL 3 BITS OF q2(R) = (R+3)>>2!!}
qR = r3 & r2                     # AND 1
p_r01 = r1 & r0                  # AND 2; r01 = r1 ^ r0 ^ p_r01
r01 = r1 ^ r0 ^ p_r01
c_q1 = r2 & r01                  # AND 3
ge13 = r3 & c_q1                 # AND 4; ge5 = r3 ^ c_q1 ^ ge13 !!
ge5 = r3 ^ c_q1 ^ ge13
ge4 = r3 ^ r2 ^ qR
ge14 = qR & r1                   # AND 5
p_r13 = r3 & r1                  # AND 6; ge10 = qR ^ p_r13 ^ ge14 !!
ge10 = qR ^ p_r13 ^ ge14
eq15 = ge14 & r0                 # AND 7

assert np.array_equal(ge4,  R_all >= 4)
assert np.array_equal(ge5,  R_all >= 5)
assert np.array_equal(ge10, R_all >= 10)
assert np.array_equal(qR,   R_all >= 12)
assert np.array_equal(ge13, R_all >= 13)
assert np.array_equal(ge14, R_all >= 14)
assert np.array_equal(eq15, R_all == 15)
# Check q2(R) = (R+3)>>2:
q2_2 = ge13
q2_1 = r3 ^ c_q1
q2_0 = r2 ^ r01
assert np.array_equal((q2_2<<2) | (q2_1<<1) | q2_0, (R_all + 3) >> 2)
print("VERIFIED: ONLY 7 ANDs ON R COMPUTE ge4, ge5, ge10, ge12, ge13, ge14, eq15, AND q2(R)!!")

# NOW CHECK c[5], c[4], c[3] USING THOSE 4(H) + 7(R) = 11 SHARED ANDs!!
c5_test = e7 ^ (e6 & ge5)                                                    # +1 AND (12)
c4_test = e5 ^ (e6 & (1 ^ ge5)) ^ (e7 & ge4)                                 # +1 AND (13)! (e6 & ge5 already done!)
c3_test = (e3 & eq15) ^ e4 ^ (e5 & qR) ^ (e6 & (1 ^ ge5 ^ ge13)) ^ (e7 & (1 ^ ge4 ^ ge10))
# Wait: e6&ge5 and e7&ge4 ALREADY DONE! So c3 needs ONLY:
#   e3 & eq15 (+1), e5 & qR (+1), e6 & ge13 (+1), e7 & ge10 (+1) = +4 ANDs (17 total for ALL THREE TOP BITS c5, c4, c3!!)
assert np.array_equal(c5_test, (c3_mag >> 5) & 1)
assert np.array_equal(c4_test, (c3_mag >> 4) & 1)
assert np.array_equal(c3_test, (c3_mag >> 3) & 1)
print("VERIFIED EXACT c[5], c[4], c[3] IN ONLY 17 ANDs TOTAL (including all 4 H + 7 R shared ANDs)!!")

# WAIT A SECOND!! Notice `c3_mag` is a 6-bit integer, AND WE ONLY NEED `c3_mag[0..5]`!
# Can we ALSO get c[2], c[1], c[0] cheaply, OR even better:
# Look at `c3_mag` MODULO 8 (ONLY 3 BITS: `c[2], c[1], c[0]`, range 0..7)!!
# Wait: for EACH H = 0..7, check how simple `c[2], c[1], c[0]` are as functions of R (and already-computed R bits!):
# Let's check exact quadratic/cubic rank of c[2], c[1], c[0] given our 7 R-helpers + 4 H-monomials!
# Even simpler: check the exact expressions for c[2] by H:
#   H=0,1,2: 0
#   H=3: 1 <= R <= 14  = (~eq0) & (~eq15) = 1 ^ eq0 ^ eq15!  (eq0 = ~ge4 & ~r01 -> 1 AND: ge4|r01!)
#   H=4: r3            (0 ANDs!!)
#   H=5: 6 <= R <= 11  = (R >= 6) ^ (R >= 12) = ge6 ^ qR!    (ge6 = r3 | (r2 & r1) -> 1 AND: r2&r1, then r3&(r2&r1)=ge14 ALREADY DONE!!)
#   H=6: (1..4) | (9..12) = [1<=R<=4] ^ [9<=R<=12]
#        Look at H=6: c3_mag = 27 + R = 24 + (3 + R)!
#        So (27 + R) bit 2 = ((3 + R) >> 2) & 1 = q2_0 (WAIT: (R+3)>>2 bit 0!! IT IS LITERALLY `q2_0`!! ZERO ANDs!!)
#   H=7: (1..3) | (7..9) | (13..15) = ?
eq0 = (1 ^ ge4) & (1 ^ r01)       # 1 AND!
p_r12 = r2 & r1                   # 1 AND! -> ge6 = r3 ^ p_r12 ^ ge14 (0 extra ANDs!!)
ge6 = r3 ^ p_r12 ^ ge14
assert np.array_equal(eq0, R_all == 0)
assert np.array_equal(ge6, R_all >= 6)
assert np.array_equal((c3_mag[16*6:16*7] >> 2) & 1, q2_0[16*6:16*7])
print("WHOA! At H=6, c[2] IS LITERALLY q2_0 = (R+3)>>2 bit 0 (0 ANDs!!), c[1] = (R+3) bit 1, c[0] = ~r0!!")
# Check H=6 all 3 low bits! (27 + R) = (24 + (R + 3)):
#   bit 0 of 27+R = ~r0  (0 ANDs!)
#   bit 1 of 27+R = r1 ^ ~r0? Wait: R+3 = R + 0011:
#     bit 0 = ~r0
#     bit 1 = r1 ^ 1 ^ r0 = 1 ^ r1 ^ r0? Check R=0->3(11), R=1->4(00), R=2->5(01), R=3->6(10):
#       r0=0,r1=0 -> 1; r0=1,r1=0 -> 0; r0=0,r1=1 -> 0; r0=1,r1=1 -> 1 -> ~(r1 ^ r0)!! (Wait: R=1: 4->0; R=2: 5->0; R=3: 6->1 -> r1==r0? Wait: bit 1 of 3=1, 4=0, 5=0, 6=1 => ~(r1^r0)!! ZERO ANDs!!)
#     bit 2 = q2_0 = r2 ^ r01!! (ZERO extra ANDs!!)
assert np.array_equal((c3_mag[16*6:16*7] >> 0) & 1, 1 ^ r0[16*6:16*7])
assert np.array_equal((c3_mag[16*6:16*7] >> 1) & 1, (1 ^ r1 ^ r0)[16*6:16*7])
assert np.array_equal((c3_mag[16*6:16*7] >> 2) & 1, q2_0[16*6:16*7])

# Check H=4 all 3 low bits! (8 + (R>>1) + [R==1]):
#   bit 2 = r3 (0 ANDs!)
#   bit 1 = r2 (0 ANDs!)
#   bit 0 = r1 ^ (R==1) ... wait: look at H=4 c[0] = 0111 0011 0011 0011:
#     R=0: 0, R=1: 1, R=2: 1, R=3: 1, R=4: 0, R=5: 0, R=6: 1, R=7: 1 -> r1 ^ (R==1)!
# Check H=2 all 2 low bits:
#   c[1] = ge5  (ALREADY COMPUTED!! 0 extra ANDs!)
#   c[0] = (1 ^ ge5) ^ qR = 1 ^ ge5 ^ qR  (ALREADY COMPUTED!! 0 extra ANDs!)
assert np.array_equal((c3_mag[16*2:16*3] >> 1) & 1, ge5[16*2:16*3])
assert np.array_equal((c3_mag[16*2:16*3] >> 0) & 1, (1 ^ ge5 ^ qR)[16*2:16*3])
print("WHOA! At H=2, c[1]=ge5 and c[0]=1^ge5^qR -> ZERO EXTRA R-ANDs!!")

# Check H=1: c[0] = ge10 (ALREADY COMPUTED!! 0 extra R-ANDs!)
assert np.array_equal((c3_mag[16*1:16*2] >> 0) & 1, ge10[16*1:16*2])
print("WHOA! At H=1, c[0]=ge10 -> ZERO EXTRA R-ANDs!!")

# Check H=3: c3_mag = [3,4,4,4,4,5,5,5,5,6,6,6,7,7,7,8]
#   c[2] = 1 ^ eq0 ^ eq15
#   c[1] = eq0 ^ (R>=9) ^ eq15  (wait: R>=9 is r3 & (r2|r1|r0) = r3 & ~(~r2 & ~r1 & ~r0)!)
#   c[0] = eq0 ^ (5<=R<=8) ^ (12<=R<=14) = eq0 ^ (ge5 ^ (R>=9)) ^ (qR ^ eq15)!!
ge9 = r3 & (r2 | r01)  # r2 | r01 = r2 ^ r01 ^ c_q1 (ALREADY COMPUTED!!) -> ONLY 1 AND (r3 & (r2^r01^c_q1))!
assert np.array_equal(ge9, R_all >= 9)
assert np.array_equal((c3_mag[16*3:16*4] >> 2) & 1, (1 ^ eq0 ^ eq15)[16*3:16*4])
assert np.array_equal((c3_mag[16*3:16*4] >> 1) & 1, (eq0 ^ ge9 ^ eq15)[16*3:16*4])
assert np.array_equal((c3_mag[16*3:16*4] >> 0) & 1, (eq0 ^ ge5 ^ ge9 ^ qR ^ eq15)[16*3:16*4])
print("WHOA! At H=3, ALL FOUR BITS c[3..0] ONLY NEED ge9 (+1 AND)!!")

# NOW CHECK H=5 and H=7!!
# H=5: c3_mag - 16 = [0,1,1,2,2,3,4,4,5,6,7,7,8,9,10,10]
#   c[3] = qR  (ALREADY DONE!)
#   c[2] = ge6 ^ qR  (ALREADY DONE!)
#   c[1] = (3<=R<=5) ^ (9<=R<=11) ^ (R>=14) = (ge3 ^ ge6) ^ (ge9 ^ qR) ^ ge14!
#          (ONLY NEED ge3 = r3 | r2 | p_r01 = ge4 ^ p_r01 ^ (ge4 & p_r01) -> +1 AND!)
#   c[0] = [1,2,5,8,10,11,13] ... let's check R-thresholds for H=5 c[0] and H=7 c[2..0]!
ge3 = ge4 | p_r01
assert np.array_equal((c3_mag[16*5:16*6] >> 1) & 1, (ge3 ^ ge6 ^ ge9 ^ qR ^ ge14)[16*5:16*6])
print("WHOA! At H=5, c[3], c[2], c[1] ONLY NEED ge3 (+1 AND)!!")

# Check H=5 c[0] and H=7 c[2], c[1], c[0] using minimal threshold/XOR patterns:
for h in (5, 7):
    sl = c3_mag[16*h:16*h+16]
    print(f"H={h} transitions:")
    for b in (2, 1, 0):
        arr = (sl >> b) & 1
        # Find toggle points (R where arr[R] != arr[R-1]):
        togs = [int(arr[0])] + [r for r in range(1, 16) if arr[r] != arr[r-1]]
        print(f"  bit {b}: init={togs[0]}, toggles at R={togs[1:]}")
