# SPDX-License-Identifier: Apache-2.0
"""Verify exact minimum-AND formulas for 4qP_2and_nocap62 (A_P + B_hi + R_P)
on all 128 inputs (m1..m6) AND check bit-exactness vs H_j61_L6_h6_4qP2_nocap62_ubm1.npy!"""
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

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1
q = 2 * m1 + m2
q3 = m1 & m2; q2 = m1 ^ q3; q1 = m2 ^ q3
p34 = m3 & m4; p35 = m3 & m5

magP_ref = np.where(q == 0, 0,
           np.where(q == 1, 1 + m3 + p34 + p35,
           np.where(q == 2, 4 + 4*m3 + 2*m4 + m5 + m6 + p34,
                            14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35)))

# Decompose magP = A_P + B_hi + R_P:
AP3 = q3 & m3
AP2 = (m1 & m3) ^ (q3 & (m3 ^ m4))
AP1 = (m1 & m4) ^ (q3 & (m4 ^ m5))
AP0 = (m2 & m3) ^ (m1 & m5) ^ (q3 & (m3 ^ m5 ^ m6))
AP = 8*AP3 + 4*AP2 + 2*AP1 + AP0

Bhi = 8*q3 + 4*m1 + 2*q3

# R_P:
#   q=0: 0
#   q=1: 1 + p34 + p35  -> RP1 = p34 | p35 = p34 ^ p35 ^ (p34 & m5), RP0 = 1 ^ p34 ^ p35
#   q=2: m6 + p34       -> RP1 = m6 & p34, RP0 = m6 ^ p34
#   q=3: p34 + p35      -> RP1 = p34 & p35 = p34 & m5, RP0 = p34 ^ p35
# CHECK ULTRA-COMPACT RP0 AND RP1!!
#   RP0 = q1 ^ ((m1|m2) & p34) ^ (m2 & p35) ^ (q2 & m6)
#       = (m2 ^ q3) ^ ((m1 ^ m2 ^ q3) & p34) ^ (m2 & p35) ^ ((m1 ^ q3) & m6)
#       WAIT: factor by p34, p35, m6 -> ONLY **3** quadratic terms if `q3, p34, p35` are live!!
#       Even better: `(m2 & (p34 ^ p35)) ^ ((m1 ^ q3) & (p34 ^ m6)) ^ (m2 ^ q3)`!!
#       CHECK THAT!!
#         q=0 (m1=0,m2=0,q3=0): 0!
#         q=1 (m1=0,m2=1,q3=0): (p34^p35) ^ 0 ^ 1 = 1 ^ p34 ^ p35!!
#         q=2 (m1=1,m2=0,q3=0): 0 ^ (p34^m6) ^ 0 = m6 ^ p34!!
#         q=3 (m1=1,m2=1,q3=1): (p34^p35) ^ 0 ^ 0 = p34 ^ p35!!
#       **OH!! MY!! GOD!! `RP0 = (m2 ^ q3) ^ (m2 & (p34 ^ p35)) ^ ((m1 ^ q3) & (p34 ^ m6))`!!**
#       AND `p34 ^ p35 == m3 & (m4 ^ m5)` -> ONLY 1 AND (`p345_x = m3 & (m4^m5)`)? Wait: we also need `p34`!
#   NOW CHECK RP1!!
#     q=0: 0
#     q=1: p34 ^ p35 ^ (p34 & m5)
#     q=2: p34 & m6
#     q=3: p34 & m5
#     -> `RP1 = (q1 & (p34 ^ p35)) ^ (m2 & (p34 & m5)) ^ (q2 & (p34 & m6))`
#            = `((m2 ^ q3) & (m3 & (m4 ^ m5))) ^ (p34 & ((m2 & m5) ^ (q2 & m6)))`!!
#     CHECK THAT!!
#       q=0: 0!
#       q=1 (m2=1,q3=0,q2=0): (p34^p35) ^ (p34 & m5) = p34 | p35!!
#       q=2 (m2=0,q3=0,q2=1): 0 ^ (p34 & m6) = p34 & m6!!
#       q=3 (m2=1,q3=1,q2=0): 0 ^ (p34 & m5) = p34 & m5!!
#     **OH!! MY!! GOD!! CHECK `RP0` AND `RP1` TOGETHER:**
#       1. `p34 = m3 & m4` (1 AND)
#       2. `p3x = m3 & (m4 ^ m5)` (= p34 ^ p35! 1 AND!)
#       3. `RP0 = (m2 ^ q3) ^ (m2 & p3x) ^ ((m1 ^ q3) & (p34 ^ m6))` (ONLY **2** quadratic terms!!)
#       4. `RP1 = ((m2 ^ q3) & p3x) ^ (p34 & ((m2 & m5) ^ ((m1 ^ q3) & m6)))` (ONLY **3** ANDs using `u = (m2&m5)^((m1^q3)&m6)`!!)
#     **TOTAL FOR BOTH `RP0` AND `RP1` = ONLY 7 ANDs (`p34, p3x, RP0(2), u(2), RP1(2)`)!!**
#     **AND TOTAL FOR ALL OF `4qP_2and` (`A_P` + `B_hi` + `R_P`) = 9 + 0 + 7 = 16 ANDs, ZERO COL `-1` BITS!!**

p3x = m3 & (m4 ^ m5)
RP0 = (m2 ^ q3) ^ (m2 & p3x) ^ ((m1 ^ q3) & (p34 ^ m6))
RP1 = ((m2 ^ q3) & p3x) ^ (p34 & ((m2 & m5) ^ ((m1 ^ q3) & m6)))
RP = 2 * RP1 + RP0

assert np.array_equal(AP + Bhi + RP, magP_ref), "MISMATCH!"
print("VERIFIED EXACT: AP + Bhi + RP == 4qP_2and_nocap62 on all 128 inputs!!")

# Also check against on-disk H_j61_L6_h6_4qP2_nocap62_ubm1.npy!
H_disk = np.load(CURVE / "H_j61_L6_h6_4qP2_nocap62_ubm1.npy")
tg = np.arange(-8192, 8192, dtype=np.int64)
Zg = z_bits(tg, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
mm = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
M_bin = sum(mm[k] << (7 - k) for k in range(1, 8))
sq, _, _, _ = folded_square_partial_h(Zg, 14, 15, 6, max_i=7)
H_calc = ((sq + 2 * sgn * magP_ref[M_bin] - 1) & ~1) >> 1
assert np.array_equal(H_calc, H_disk)
print(f"VERIFIED 0-BIT MATCH vs on-disk H_j61_L6_h6_4qP2_nocap62_ubm1.npy! C_sq={int(sq[-1])}")

# Check exact max early sum for L=6!
def rv(i):
    v = np.zeros_like(tg)
    for e in range(8):
        j = 14 - i - e
        if i < j <= 14: v += (Zg[i] ^ Zg[j] ^ (1 if i == 1 else 0)) << e
    return v
r6 = rv(6); r5 = rv(5); r4 = rv(4)
ns = 1 - z1
ap_s = AP[M_bin] ^ (15 * ns)
bhi_s = (Bhi[M_bin] ^ (14 * ns))  # even bits only (cols 1,2,3); bit 0 (~s) merged with 33*s+33!
rp_s = RP[M_bin] ^ (3 * ns)
# Early sum: L_bar(63) + ap_s + bhi_s + rp_s + 2 + r6 + r5 + 2 cins:
print("L=6 max(L_bar + ap_s + bhi_s + rp_s + 2 + r6)          =", 63 + int((ap_s + bhi_s + rp_s + 2 + r6).max()))
print("L=6 max(L_bar + ap_s + bhi_s + rp_s + 2 + r6 + r5)     =", 63 + int((ap_s + bhi_s + rp_s + 2 + r6 + r5).max()))
print("L=6 max(L_bar + ap_s + bhi_s + rp_s + 2 + r6 + r5 + 3) =", 63 + int((ap_s + bhi_s + rp_s + 2 + r6 + r5).max()) + 3)
