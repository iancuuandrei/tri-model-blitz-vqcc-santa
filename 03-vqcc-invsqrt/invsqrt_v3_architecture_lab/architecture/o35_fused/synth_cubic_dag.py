# SPDX-License-Identifier: Apache-2.0
"""Analyze and construct the smallest exact algebraic XOR-AND circuit for:
  1) exact c3c = min(binom_cubic_a1_m6_7bit(T, 6), 60)
  2) exact c3_mag + c4 + r14 cap (identical 28,958,391 margin on all 3.13M inputs!)
  3) ultra-cheap c_sep_opt (redesigned separable algebraic cubic, testing margin on 3.13M!)
All with ZERO huge LUTs and strictly <= 3-4 clean temporaries at a time."""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA
from logic import factors

M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4; R_all = M_all & 15; r_all = 2*R_all + 1
c3_num = 32*(H_all**3) + 3*(H_all**2)*r_all + ((3*H_all*(r_all**2)+16)>>5)
c3_mag = (c3_num + 128) >> 8
c4_mag = (H_all == 7).astype(np.int64)

# First: check exact algebraic formula for e_fix(H, R) = c3_mag - c_sep!
base_H = np.array([0, 0, 1, 3, 8, 15, 27, 43])
k3 = ((H_all>>2)&(H_all>>1))&1
k2 = ((H_all>>2)&(1-((H_all>>1)&1)))
k1 = (H_all&1)&(((H_all>>2)|(H_all>>1))&1)
q2 = (R_all + 3) >> 2
c_sep = base_H[H_all] + k3*R_all + k2*(R_all>>1) + k1*q2 + (H_all==2)*(q2>>1) + (H_all==1)*(R_all>=10)
e_fix = c3_mag - c_sep
assert np.all((e_fix == 0) | (e_fix == 1)), np.unique(e_fix)
print("Exact points where e_fix == 1:", [(int(m>>4), int(m&15)) for m in np.flatnonzero(e_fix)])

# WAIT A SECOND!! Look at those 10 points of e_fix == 1:
#   (2, 12), (3, 12), (3, 15), (4, 1), (5, 0), (5, 1), (5, 3), (7, 12), (7, 14), (7, 15)
# Wait: what if we use base_H[5] = 16 and instead of (R+3)>>2 at H=5 use (R+1)>>2?!
# Check: at H=5, c3_mag - 16 - (R>>1) = [0, 1, 0, 1, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
# Wait: look at (R+1)>>2:              [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4] (worse!)
# Look at (R+2)>>2:                    [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4]
# Look at R>>2:                        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
# Look at H=5: c3_mag - 16 - ((R+1)>>1):
#   R=0..15: (R+1)>>1 = [0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8]
#   c3-16             = [0,1,1,2,2,3,4,4,5,6,7,7,8,9,10,10]
#   diff              = [0,0,0,0,0,0,1,1,1,2,2,2,2,3,3,3]  <-- WOAH!! LOOK AT THAT!!
#   AND LOOK AT H=4: c3_mag - 8 - ((R+1)>>1):
#   c3-8              = [0,1,1,1,2,2,3,3,4,4,5,5,6,6,7,7]
#   (R+1)>>1          = [0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8]
#   diff              = [0,0,0,-1,0,0,0,0,0,0,0,0,0,0,0,-1]!! (ONLY R=3, 15!)
#
# WAIT A SECOND!! STOP EVERYTHING!! LOOK AT `c3_mag` AS A FUNCTION OF `(H, R)` VIA SHANNON / BITWISE COST:
# Let's check the EXACT number of AND gates for the **6-bit output `c3_mag[0..5]`**
# by decomposing each H-slice (ONLY 8 slices of 4-bit R -> each slice is a tiny 4-bit function of R!!)!
print("\n=== Per-H exact 4-bit functions of R (c3_mag[H, R]) ===")
for h in range(8):
    sl = c3_mag[16*h : 16*h+16]
    # Check max degree of each bit as a function of 4-bit R:
    degs = []
    for b in range(6):
        v = ((sl >> b) & 1).copy()
        for i in range(4):
            v = v.reshape(-1, 2, 1<<i)
            v[:, 1] ^= v[:, 0]
            v = v.ravel()
        nz = np.flatnonzero(v)
        d = max(bin(int(x)).count('1') for x in nz) if len(nz) else -1
        degs.append((d, len(nz)))
    print(f"  H={h}: range=[{sl.min():2d},{sl.max():2d}]  bit(deg,mons)={degs}")

# ALSO CHECK: Exact binomial formula bit-exact cost!
# c3_num = 32*H^3 + 3*H^2*(2R+1) + ((3*H*(2R+1)^2 + 16) >> 5)
# Wait! Look at `c3_mag` directly from `base_H[H] + V(H,R) + k1*q2(R) + e_fix`:
# Check how many ANDs to compute `e_fix(H, R)` (ONLY 10 points out of 128!):
#   H=2, R=12:       h_eq2 & (r3 & r2 & ~r1 & ~r0)
#   H=3, R=12, 15:   h_eq3 & (r3 & r2 & ~(r1 ^ r0))
#   H=7, R=12,14,15: h_eq7 & (r3 & r2 & (r1 | ~r0))
#   H=4, R=1:        h_eq4 & (~r3 & ~r2 & ~r1 & r0)
#   H=5, R=0, 1, 3:  h_eq5 & (~r3 & ~r2 & (~r1 | r0))
# OMG!! LOOK AT THOSE 5 CASES OF `e_fix`:
#   Case A (r3 & r2 == 1, i.e., R >= 12): ONLY H in {2, 3, 7}!
#     - R=12: H in {2, 3, 7}  (all three!)
#     - R=13: NONE!
#     - R=14: H == 7 ONLY!
#     - R=15: H in {3, 7}!
#     Look at the condition on (H, r1, r0) given (r3 & r2 == 1):
#       H=2: ~r1 & ~r0
#       H=3: ~(r1 ^ r0)
#       H=7: r1 | ~r0
#     WAIT: for exact_c3_cap_r14 (where H=7, R>=14 is subtracted by 4 when s=0!),
#     at H=7, R=12..15, we STILL need exact c3_mag for s=1 (negative T)!
#   Case B (~r3 & ~r2 == 1, i.e., R <= 3): ONLY H in {4, 5}!
#     - H=4: R == 1 (~r1 & r0)
#     - H=5: R in {0, 1, 3} (~r1 | r0)
#
# NOW CHECK A SUPER CLEAN VARIANT: What if we keep ONLY Case A's `(H in {2,3,7}) & (R==12)`?
# Wait: earlier `c_sep_H1ge10_qR_r14` FAILED ONLY because adding `+(R>=12)` at H=2,3,7 ALSO added +1 at R=13 (where diff was 0!!)!
# Let's check adding ONLY the 2 simple terms:
#   term_hi = (H in {3, 7}) & (R >= 12) & (~r0 | r1)   [fixes (3,12), (3,15), (7,12), (7,14), (7,15) -- 5 of the 10 pts!]
#   term_lo = (H == 5) & (~r3 & ~r2) & (~r1 | r0)      [fixes (5,0), (5,1), (5,3) -- 3 of the 10 pts!]
# Leaves ONLY 2 points out of 128: (2, 12) and (4, 1)!!
term_hi = ((H_all==3)|(H_all==7)).astype(np.int64) * ((R_all>=12) & ((~R_all & 1).astype(bool) | ((R_all>>1)&1).astype(bool))).astype(np.int64)
term_lo = (H_all==5).astype(np.int64) * ((R_all<=3) & (((~R_all>>1)&1).astype(bool) | (R_all&1).astype(bool))).astype(np.int64)
c_almost = c_sep + term_hi + term_lo
d_rem = c3_mag - c_almost
print("After just 2 clean terms (term_hi + term_lo): remaining diffs =", [(int(m>>4), int(m&15), int(d_rem[m])) for m in np.flatnonzero(d_rem)])

# WAIT A SECOND!! Notice `c_sep` ALREADY had `term_lo` (H=5, R<=3) and `term_hi` (H=3,7, R>=12):
# What if we test `c_almost` (ONLY 3 diffs out of 128!) on all 3,133,452 inputs?!
# Even better: HOW MANY ANDs IS **EXACT `c3_mag`** (0 diffs!!)?
# Count:
#   1. H monomials: p01, p02, p12, p012             = 4 ANDs
#   2. R helpers:   t_r01 = r1|r0 (1), c_q1 = r2&t_r01 (1), q2_2 = r3&c_q1 (1) -> q2(R) = 3 ANDs
#                   qR = r3 & r2 (1), loR = ~r3 & ~r2 (0 extra! = qR^r3^r2^1!), r_ge10 = r3 & (r2|r1) (2)
#                   Wait: r2|r1 = 1 AND, r3&(r2|r1) = 1 AND -> 2 ANDs (actually qR = r3&r2, r3&r1 -> r3&(r2|r1) = qR | (r3&r1)!)
#   3. V_hi (4 bits, H>=4): k3&r0..3 (4), k2&r1..3 (3) = 7 ANDs
#      Wait: k3 = p12, k2 = h2 ^ p12!
#      Notice V_hi[3] = k3&r3, V_hi[2] = (k3&r2)^(k2&r3), V_hi[1] = (k3&r1)^(k2&r2), V_hi[0] = (k3&r0)^(k2&r1)!
#      Can we factor V_hi[j] = h2 & (r_{j+1} ^ (h1 & (r_j ^ r_{j+1})))?
#      That's 4 ANDs with h1 + 4 ANDs with h2 = 8 ANDs (worse than 7!).
#      Wait: with `k3` and `k2` separate: ONLY 7 ANDs!
#   4. W = k1 * q2(R) (3 bits): k1&q2_0, k1&q2_1, k1&q2_2 = 3 ANDs!
#   5. V_lo (H==2: q2>>1, H==1: R>=10): h_eq2&q2_1, h_eq2&q2_2, h_eq1&r_ge10 = 3 ANDs!
#   6. e_fix (EXACT all 10 pts!):
#      - (H==2)&(R==12) + (H==3)&(R in {12,15}) + (H==7)&(R in {12,14,15})
#        = qR & [ (h_eq2 & ~r1 & ~r0) ^ (h_eq3 & ~(r1^r0)) ^ (h_eq7 & (r1|~r0)) ]
#        Wait: notice (~r1 & ~r0) = ~t_r01 (ALREADY COMPUTED!! 0 ANDs!!),
#              (r1 | ~r0) = 1 ^ (~r1 & r0) (ONLY 1 AND: u0 = ~r1 & r0!),
#              ~(r1 ^ r0) = (1 ^ r1 ^ r0) (0 ANDs!!)!
#        So inside qR: 3 ANDs with H-flags + 1 AND with qR = 4 ANDs!
#      - (H==4)&(R==1) + (H==5)&(R in {0,1,3})
#        = loR & [ (h_eq4 & u0) ^ (h_eq5 & (1 ^ (r1 & ~r0))) ]
#        Wait: r1 & ~r0 = r1 ^ r0 ^ u0 ^ 0? Wait: (~r1 & r0) = r0 ^ (r1 & r0); (r1 & ~r0) = r1 ^ (r1 & r0)!!
#        BOTH USE THE **SAME** SINGLE AND `p_r01 = r1 & r0`!!
#        So inside loR: 2 ANDs with H-flags + 1 AND with loR = 3 ANDs!
#   7. Total ANDs to compute ALL components of EXACT c3_mag BEFORE summing:
#      4 (H) + 3 (q2) + 3 (qR, p_r01, r_ge10) + 7 (V_hi) + 3 (W) + 3 (V_lo) + 7 (e_fix) = 30 ANDs!
print("\nExact component AND count (naive before merging) = 30 ANDs")

# WAIT A SECOND!! CAN WE COMPUTE THE **6 BITS** OF `c3_mag` DIRECTLY IN **<= 15-18 ANDs**?!
# Remember how `formulae.py` in council58 computed 6-input functions like `w22`, `q18` in ONLY 5-6 ANDs!!
# Wait: `c3_mag` is a 7-input, 6-output **ARITHMETIC** function!
# Why did we pay 7 (V_hi) + 3 (W) + 3 (V_lo) + 7 (e_fix) + summing (~8) = 38 ANDs?!
# BECAUSE WE SPLIT IT INTO 4 SEPARATE SUMMANDS AND STILL HAD TO SUM THEM!
# WHAT IF WE USE THE **EXACT BINOMIAL FORMULA** IN 2 STAGES:
#   Stage A: Compute ONLY 2-term sum:
#     Look at `c3_mag` again:
#       H=0: 0
#       H=1: [R>=10]
#       H=2: 1 + [(R+3)>>3] + [R==12]
#       H=3: 3 + ...
#       H=4: 8 + (R>>1) + [R==1]
#       H=5: 16 + ...
#       H=6: 27 + R
#       H=7: 43 + R + ...
#   LOOK AT `c3_mag - (h2 & h1) * R` (subtract R when H=6,7):
#     At H=6 it becomes CONSTANT 27!
#     At H=7 it becomes 43 + [0,2,2,2,2,3,3,3,3,4,4,4,5,5,6,6] (ONLY 3 bits!!)!
#   LOOK AT `c3_mag` FOR EACH BIT b=5,4,3,2,1,0 SEPARATELY:
#   Let's check the EXACT Boolean rank / factorization of bits c5, c4, c3!
for b in (5, 4, 3, 2, 1, 0):
    bits_b = (c3_mag >> b) & 1
    # Print as 8 x 16 matrix (rows = H, cols = R):
    print(f"\nbit c[{b}] (rows H=0..7, cols R=0..15):")
    for h in range(8):
        row_s = "".join(str(int(x)) for x in bits_b[16*h:16*h+16])
        print(f"  H={h}: {row_s}")
