# SPDX-License-Identifier: Apache-2.0
"""Verify exact algebraic identities for oct8_12and and oct8_13and AND design the
MINIMUM-TOFFOLI (<= 115-125 T!!) Q35 FIVE schedule with ZERO cond=m bloat!"""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
H3 = 4*m1 + 2*m2 + m3; R4 = 8*m4+4*m5+2*m6+m7; R3 = 4*m4+2*m5+m6; R2 = 2*m4+m5
q3 = m1 & m2; q2 = m1 ^ q3; p13 = m1 & m3; p23 = m2 & m3; p123 = q3 & m3
e6 = q3 ^ p123; k2 = m3 & (m1 | m2)
base8 = np.array([0,1,2,4,8,16,27,44])[H3]

mag_12 = base8 + q3*(2*R3) + q2*(4*m4+2*m5) + (m1 & m6) + k2*R2
mag_13 = base8 + q3*R4 + q2*R3 + k2*R2

# Check W_B + W_V decomposition of oct8_12and and oct8_13and!
WB5 = p123
WB4 = q3 ^ p13
WB3 = m1 ^ p13 ^ p123
WB2 = p23
WB1 = m2 ^ p23 ^ (k2 & m4)
WB0 = q3 ^ (m3 & (1 ^ m1 ^ m2)) ^ (k2 & m5)
WB = 32*WB5 + 16*WB4 + 8*WB3 + 4*WB2 + 2*WB1 + WB0
assert np.array_equal(WB, base8 + k2 * R2)

WV3 = q3 & m4
WV2 = (m1 & m4) ^ (q3 & (m4 ^ m5))
WV1 = (m1 & m5) ^ (q3 & (m5 ^ m6))
WV0_12 = m1 & m6
WV0_13 = (m1 & m6) ^ (q3 & (m6 ^ m7))
WV_12 = 8*WV3 + 4*WV2 + 2*WV1 + WV0_12
WV_13 = 8*WV3 + 4*WV2 + 2*WV1 + WV0_13
assert np.array_equal(WB + WV_12, mag_12)
assert np.array_equal(WB + WV_13, mag_13)

# Verify super-compact WB0 & WV0_12 identity!!
p_ab12 = m6 & ((p13 & m5) ^ e6)
assert np.array_equal(p_ab12, WB0 & WV0_12)
# Verify super-compact WB0 & WV0_13 identity!!
# On H=6: WB0=1, WV0_13=m7 -> m7! On H=7: WB0=m5, WV0_13=m7 -> m5&m7! On H=5: m5&m6!
p_ab13 = ((p13 ^ p123) & m5 & m6) ^ (e6 & m7) ^ (p123 & m5 & m7)
# Factor: e5 & m5 & m6 ^ e7 & m5 & m7 ^ e6 & m7 = (e5 & m5 & m6) ^ (q3 & m7 & (~m3 ^ m5))!
assert np.array_equal(p_ab13, WB0 & WV0_13)
print("VERIFIED: WB + WV exact for oct8_12and & oct8_13and AND p_ab12 = m6 & ((p13&m5)^e6)!!")

# NOW CHECK: CAN WE MERGE WB[5..2] AND 40*s + 2*~s + const_add INTO ZERO EXTRA ROWS?!
# Check exact sign equation for BOTH s=0 and s=1!
for s in (0, 1):
    sgn = 1 - 2 * s
    ns = 1 - s
    # 80 - sgn*(WB + WV) = 80*s + 2*~s + (WB ^ ~s) + (WV ^ ~s)!
    # Check: WB is 6-bit (0..63 -> complement is 63 - WB), WV is 4-bit (0..15 -> complement is 15 - WV)
    # s=0: 0 + 2 + (63-WB) + (15-WV) = 80 - WB - WV!
    # s=1: 80 + 0 + WB + WV = 80 + WB + WV!
    lhs = 80 - sgn * (WB + WV_12)
    rhs = 80 * s + 2 * ns + (WB ^ (63 * ns)) + (WV_12 ^ (15 * ns))
    assert np.array_equal(lhs, rhs)
print("VERIFIED: 80 - sgn*(WB + WV) == 80*s + 2*~s + (WB ^ ~s) + (WV ^ ~s) EXACTLY!!")

# Check exact `const_add` + `40*s + ~s` for L=6 (nh=5, 6, 3) and L=7 (nh=5)!!
# Recall:
#   sq + c3 + ub = C_sq + ub + 80 - 2*I - B - (h>>1) - (80*s + 2*~s + (WB^~s) + (WV^~s))
#   = (C_sq + ub + 80) - 2*(I + 40*s + ~s + WB_hi + WV_hi) - (B + (h>>1) + wb0s + wv0s)
# Let K = C_sq + ub + 80!
#   If K even: M = K // 2, need_half_one = True  (carries = (X + 1) >> 1)
#   If K odd:  M = K // 2, need_half_one = False (carries = X >> 1)
for L, nh, C_sq, ub in [(6, 6, 8190, -1), (6, 5, 8190, -1), (6, 3, 8189, -1), (7, 5, 8189, -1), (7, 5, 8189, +1)]:
    K = C_sq + ub + 80
    M = K // 2
    nh1 = (K % 2 == 0)
    ca = (-M) % (1 << L)
    # Combine `40*s + ~s + ca`:
    v0 = (1 + ca) % (1 << (L + 2))
    v1 = (40 + ca) % (1 << (L + 2))
    print(f"  L={L} nh={nh} C_sq={C_sq} ub={ub:+d} -> K={K} (nh1={int(nh1)}) M={M} ca={ca:3d} | 40*s+~s+ca: s=0->{v0:3d} ({v0:09b}), s=1->{v1:3d} ({v1:09b})")
