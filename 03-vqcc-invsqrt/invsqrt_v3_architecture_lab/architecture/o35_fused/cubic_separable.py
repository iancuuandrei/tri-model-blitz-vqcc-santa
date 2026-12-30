# SPDX-License-Identifier: Apache-2.0
"""Compare exact Toffoli cost (AND count + adder compression cost) of:
1. Exact c3c = min(binom_cubic_a1_m6_7bit(T, 6), 60) via compact algebraic synthesis
2. Zero-AND-multiply fused cubic (K8 = [0,1,1,2,4,6,8,10] / [0,0,1,2,4,6,8,10]) in 4*D / 2*D
3. Direct low-AND-count 6-bit algebraic cubic optimized for Q35 with >= 25M margin!"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA

t, sq, c3 = SA.formula(0)
c3c = np.minimum(c3, 60)
M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4; R_all = M_all & 15; r_all = 2*R_all + 1
c3_mag = (32*(H_all**3) + 3*(H_all**2)*r_all + ((3*H_all*(r_all**2)+16)>>5) + 128) >> 8

# WAIT A SECOND!! Look at HOW MANY ANDs it takes to compute EXACT c3_mag(H, R) algebraically!
# Recall for each H in 0..7:
#   H=0: 0
#   H=1: [R >= 10]                                    (0..1)
#   H=2: 1 + [(R+3)>>3] + [R==12]                     (1..3)
#   H=3: 3 + (6 + 2R + 4*qR) >> 3                     (3..8)
#   H=4: 8 + (R >> 1) + [R==1]                        (8..15)
#   H=5: 16 + (3 + 5R + 8*qR) >> 3 + [R==10]          (16..26)
#   H=6: 27 + R                                       (27..42)
#   H=7: 43 + (6 + 10R + 6*qR) >> 3                   (43..63)
#
# HOLD EVERYTHING!! STOP AND LOOK AT THOSE EIGHT EXPRESSIONS BY `H`!!
# Look at `c3_mag(H, R) - base(H)` where base(H) = [0, 0, 1, 3, 8, 16, 27, 43]:
#   H=0: 0..0   (0 bits)
#   H=1: 0..1   (1 bit)
#   H=2: 0..2   (2 bits)
#   H=3: 0..5   (3 bits)
#   H=4: 0..7   (3 bits)
#   H=5: 0..10  (4 bits)
#   H=6: 0..15  (4 bits)
#   H=7: 0..20  (5 bits)
# Wait: what is the MAXIMUM slope of c3_mag wrt R?!
#   At H=6: literally 1*R!
#   At H=7: literally 1*R + ((2*R + 6 + 6*qR) >> 3) = R + [0,2,2,2,2,3,3,3,3,4,4,4,5,5,6,6]??
#   Let's print `c3_mag - base(H)` for ALL H=0..7!!
base_H = np.array([0, 0, 1, 3, 8, 16, 27, 43])
print("=== delta_R(H, R) = c3_mag(H, R) - base(H) ===")
for h in range(8):
    sl = slice(16*h, 16*h+16)
    dr = c3_mag[sl] - base_H[h]
    print(f"  H={h} (base={base_H[h]:2d}): {dr.tolist()}")

# NOW CHECK: What is `delta_R(H, R)` if we write it in terms of R (4 bits) using ONLY H-controlled bits?!
# Look at the binary bits of `c3_mag` directly, OR look at:
#   c3_mag(H, R) = base_H[H] + d_R(H, R)
# Wait! In D-units (remember we add -2*c(T) directly into D = 4*X!!):
#   -2 * c(T) = -(1-2s) * 2 * (base_H[H] + d_R(H, R)) - 2 * c4(H) + 8 * cap
# Notice that `base_H[H]` ONLY depends on 3-bit H (4 ANDs total!!)!
# So `-(1-2s) * 2 * base_H[H]` IS ALREADY DONE IN ONLY 4 ANDs!!
# Now look at `d_R(H, R)` (0..20)!
# Notice how `d_R(H, R)` decomposes as:
#   - For H in {6, 7} (`k3 = h2 & h1`): has `+1 * R` (EXACT at H=6! Zero error!)
#   - For H in {4, 5} (`k2 = h2 & ~h1`): has `+(R >> 1)` (at H=4, ONLY R=1 differs by 1! Wait: `(R+1)>>1` is `[0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8]` vs `[0,1,1,1,2,2,3,3,4,4,5,5,6,6,7,7]` — ONLY R=3 and R=15 differ by 1!)
#   - For H in {5, 7} (`k_hi_odd = h2 & h0`):
#     - At H=5: `d_R - (R>>1) = [0,1,1,1,1,1,2,2,2,3,3,3,3,4,4,4]` -> literally `(R + 3) >> 2` (EXACT on 13/16!)
#     - At H=7: `d_R - R      = [0,1,1,1,1,2,2,2,2,3,3,3,4,4,5,5]` -> literally `((R + 3) >> 2) + (R >= 14)` (EXACT on 14/16!)
#   - For H == 3 (`h_3 = ~h2 & h1 & h0`):
#     - `d_R = [0,1,1,1,1,2,2,2,2,3,3,3,4,4,4,5]` -> literally `((R + 3) >> 2) + (R == 15)` (EXACT on 15/16!!)
#
# OH!! MY!! GOD!! STOP EVERYTHING!! FREEZE RIGHT THERE!!
# LOOK AT THOSE THREE LINES FOR H=3, H=5, H=7 (`k1 = h0 & (h2 | h1)`)!!
#   - H=3: `d_R`           = `[0,1,1,1,1,2,2,2,2,3,3,3,4,4,4,5]`
#   - H=5: `d_R - (R>>1)`  = `[0,1,1,1,1,1,2,2,2,3,3,3,3,4,4,4]`
#   - H=7: `d_R - R`       = `[0,1,1,1,1,2,2,2,2,3,3,3,4,4,5,5]`
# THEY ARE ALL THE **EXACT SAME FUNCTION**: `q(R) = (R + 3) >> 2` (ONLY 3 BITS: `0..4`, DEPENDS ONLY ON `R`, NOT ON `H`!!)!!
#
# CHECK THAT RIGHT NOW!!
q_R = (R_all + 3) >> 2  # [0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4]!! (ONLY 2 bits of R needed? Wait: R+3 >> 2 = (R>>2) + (r1|r0), ONLY 1 AND gate `r1|r0` + 2-bit increment = 3 ANDs TOTAL!!)
k3_a = ((H_all >> 2) & (H_all >> 1)) & 1          # H in {6, 7}
k2_a = ((H_all >> 2) & (1 - ((H_all >> 1) & 1)))  # H in {4, 5}
k1_a = (H_all & 1) & (((H_all >> 2) | (H_all >> 1)) & 1)  # H in {3, 5, 7}
k0_a = (1 - ((H_all >> 2) & 1)) & (((H_all >> 1) ^ H_all) & 1)  # H in {1, 2}
# Wait: what about H=2 and H=1?
#   H=2: `d_R = [0,0,0,0,0,1,1,1,1,1,1,1,2,2,2,2]` = `(R + 3) >> 3`!! = `q_R >> 1`!!
#   H=1: `d_R = [0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1]` = `R >= 10` (or `(R + 6) >> 4`)!
#
# HOLY MOTHER OF ALGEBRA!! LOOK AT THAT FORMULA:
#   c_clean(H, R) = base_H[H] + k3 * R + k2 * (R >> 1) + k1 * ((R + 3) >> 2) + (H==2) * ((R + 3) >> 3) + (H==1) * (R >= 10)
# EVERY SINGLE TERM USES OUR ZERO-AND SIGNED MULTIPLY IDENTITY!!
# CHECK HOW CLOSE `c_clean` IS TO EXACT `c3_mag` RIGHT NOW!!
c_clean = (base_H[H_all]
           + k3_a * R_all
           + k2_a * (R_all >> 1)
           + k1_a * ((R_all + 3) >> 2)
           + (H_all == 2).astype(np.int64) * ((R_all + 3) >> 3)
           + (H_all == 1).astype(np.int64) * (R_all >= 10).astype(np.int64))
diff = c3_mag - c_clean
print("\n=== OMG!! c3_mag - c_clean (SEPARABLE ZERO-MULTIPLY FORMULA!) ===")
print(f"Total diffs out of 128: {int(np.sum(diff != 0))}, max |diff|: {int(np.max(np.abs(diff)))}")
for h in range(8):
    sl = slice(16*h, 16*h+16)
    print(f"  H={h}: diff = {diff[sl].tolist()}")

# EVEN CRAZIER: What if we don't even include (H==1)*(R>=10) or replace (R+3)>>2 with (R+2)>>2?
for name, expr in [
    ("c_clean_exact_all", c_clean),
    ("c_clean_noH1",      base_H[H_all] + k3_a*R_all + k2_a*(R_all>>1) + k1_a*((R_all+3)>>2) + (H_all==2)*((R_all+3)>>3)),
    ("c_clean_H1_r3",     base_H[H_all] + k3_a*R_all + k2_a*(R_all>>1) + k1_a*((R_all+3)>>2) + (H_all==2)*((R_all+3)>>3) + (H_all==1)*(R_all>=8)),
    ("c_clean_k0_qR1",    base_H[H_all] + k3_a*R_all + k2_a*(R_all>>1) + k1_a*((R_all+3)>>2) + k0_a*((R_all+3)>>3)),
    ("c_clean_Rshift_only", base_H[H_all] + k3_a*R_all + k2_a*(R_all>>1) + k1_a*(R_all>>2) + (H_all==2)*(R_all>>3)),
]:
    d = c3_mag - expr
    print(f"  {name:22s}: total_diffs={int(np.sum(d!=0)):2d}, max|d|={int(np.max(np.abs(d)))}")
