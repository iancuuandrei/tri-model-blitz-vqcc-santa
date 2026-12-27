"""Scratch Exp 3: Design, Verify, and ACTUALLY EMIT Ultra-Compressed HO on Tape(36)!
Tests BOTH branches head-to-head:
  BRANCH B (DD7 Q=36):
    1. Single-shot 2-carry DD7 HO:
       - mul3_inplace on W9 = P[:7] + [c0, c1] (with C=5 clean wires -> 15.00 T each!)
       - #44-style FIVE (4 folded quadratic rows + 1 fused cubic row) on W9!
       - Single-shot 2-bit LIFT (carry in [0, 12] -> h = carry >> 2 in {0, 1, 2, 3}, UNSIGNED!)
       - Single-shot RECOVER of carry[1] from updated T + U[7] + carry[0]!
    2. Check EXACT bit counts, truth tables, Boolean synthesis AND counts, AND full K.Sim verification!
  BRANCH A (CR7 Q=36):
    1. Analyze #44's CR7 HO (FIVE 46/51 + LIFT 13/17.75 + RECOVER 0/8.5 = 136.25 T)
    2. Test how much CR7 HO can be compressed (early FOLD_K? tighter LIFT? tighter FIVE? pebble11?)
"""
import sys, time
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
NEON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(NEON))

import core
from core import Tape, ONE, plus, NW, K
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

# ==============================================================================
# PART 1: EXACT MATHEMATICAL ANATOMY OF DD7 HO WITH 1/3 CONJUGATION!
# ==============================================================================
# In DD7 (m=7, P in [-262144, 262144), T = P >> 7 in [-2048, 2047]):
#   X = (T + 0.5) * 2^{-19}  (|X| < 2^{-8})
#   ideal_C(T) = 2^{27} * ((1 - 2X)^{-1/2} - 1 - X)
#              = 2^{27} * (3/2 X^2 + 5/2 X^3 + 35/8 X^4 + ...)
# Let's factor out 3:
#   ideal_C(T) = 3 * Q(T) + rem(T)
# where:
#   Q(T) = 2^{27} * (1/2 X^2 + 5/6 X^3 + 35/24 X^4 + ...)
# CHECK THE EXACT MAGNITUDE OF Q(T)!!
T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Q_ideal = ideal_C / 3.0

print("=== DD7 ideal_C and Q_ideal = ideal_C / 3 ===")
print(f"ideal_C range: [{ideal_C.min():.2f}, {ideal_C.max():.2f}]")
print(f"Q_ideal range: [{Q_ideal.min():.2f}, {Q_ideal.max():.2f}]")

# Compare with CR7's hsearch.spec(8, 13, 4, -3, 0):
# In CR7, Z_i (i=1..12): Z_1 = (T < 0), Z_i = (~T >> (12 - i)) & 1 for i=2..12.
# Wait: Z_1 = sign bit (1 for neg), Z_2..Z_12 = inverted magnitude bits!
# Let's express X in terms of Z_1..Z_12:
#   Note: for T in [-2048, 2047], 1 - 2*Z_1 = +1 if T>=0 else -1 = sig_0!
#   For i=2..12: 1 - 2*Z_i = 2*((T>>(12-i))&1) - 1 = sig_{i-1}!
#   So X = sum_{i=1}^{12} (1 - 2*Z_i) * 2^{-8 - i}  (exact!)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
X_check = sum((1 - 2 * Z[i]) * (2.0 ** (-8 - i)) for i in range(1, 13))
assert np.max(np.abs(X - X_check)) < 1e-15

# Now compute the EXACT quadratic part of Q_ideal = 2^{26} * X^2:
#   X^2 = sum_i 2^{-16-2i} + 2 * sum_{1 <= i < j <= 12} (1 - 2*(Z_i ^ Z_j)) * 2^{-16 - i - j}
#   2^{26} * X^2 = const + sum_{i<j} (1 - 2*(Z_i ^ Z_j)) * 2^{11 - i - j}
#                = const' - sum_{i<j} (Z_i ^ Z_j) * 2^{12 - i - j} !!
# OH!! MY!! GOD!! STOP EVERYTHING!! LOOK AT THAT FORMULA!!
#   In CR7 (hsearch.py):  w = 2048 - sum_{i+j <= 13} (Z_i ^ Z_j) * 2^{13 - i - j}  !!
#   In DD7 (Q = C/3!):    w = 1024 - sum_{i+j <= 12} (Z_i ^ Z_j) * 2^{12 - i - j}  !!
# IT IS **LITERALLY HALF** OF CR7's QUADRATIC SUM — **ONE BIT SMALLER** (`1024` vs `2048`, `i+j <= 12` vs `i+j <= 13`)!!
# WAIT A SECOND!! CHECK THE ERROR IF WE KEEP `i + j <= 12` vs `i + j <= 13` (in half-units of Q = 1.5 units of C)!

for depth in (12, 13, 14):
    # Compute 2 * Q_quad = 2048 - sum_{i+j <= depth} (Z_i ^ Z_j) * 2^{13 - i - j} (in units of 1/2 Q!)
    # Wait: if we work in integer Q (units of 1*Q, so 3*Q has step 3 in C -> error ±1.5 in C!):
    # Let's check BOTH integer Q (depth=12 -> 4 rows of widths 9,8,7,6!! ONE BIT NARROWER THAN CR7!)
    # AND half-integer Q (depth=13 -> same 5 rows as CR7, multiplied by 3/2? Wait: 3*(2Q) = 6Q -> needs 1 more bit!)
    # WAIT A SECOND!! Look at U = 2*P + C(T):
    #   If C(T) = 3 * Q(T) + linear_or_parity(T):
    #   When Q(T) is an INTEGER:
    #     3 * Q(T) can be ANY residue mod 2 (since 3 is odd!) -> parity of 3*Q(T) is JUST Q(T) & 1!!
    #     And the error of integer rounding Q(T) is ±0.5 -> ±1.5 in 3*Q(T)!
    #     Wait: PLUS we force parity (C & 1 == T & 1) by XORing 1 bit into slot (0 Toffolis!) -> ±2.0 in C!
    #   WAIT A SECOND!! CHECK THE EXACT ERROR OF:
    #     Q_int(T) = 1024 - sum_{i+j <= 12} (Z_i ^ Z_j) * 2^{12 - i - j}  +  cubic_int(T)  !!
    #   HOW MANY ROWS IS `sum_{i+j <= 12} (Z_i ^ Z_j) * 2^{12 - i - j}`?!
    #   COUNT THE ROWS i = 1, 2, 3, 4, 5!!
    #     i = 1: j = 2..11  (10 bits! weights 2^9 .. 2^0)
    #     i = 2: j = 3..10  ( 8 bits! weights 2^7 .. 2^0)
    #     i = 3: j = 4..9   ( 6 bits! weights 2^5 .. 2^0)
    #     i = 4: j = 5..8   ( 4 bits! weights 2^3 .. 2^0)
    #     i = 5: j = 6..7   ( 2 bits! weights 2^1 .. 2^0) <-- FUSED WITH CUBIC IN `last_word` (ONLY 2 BITS + CUBIC!!)
    #   HOLD EVERYTHING!! STOP THE UNIVERSE!!
    #   COMPARE `DD7 Q_int` (depth=12) WITH `CR7 FIVE` (depth=13)!!
    #     CR7 FIVE (depth=13):
    #       i=1: j=2..12 (11 bits, capped at 10)
    #       i=2: j=3..11 ( 9 bits)
    #       i=3: j=4..10 ( 7 bits)
    #       i=4: j=5..9  ( 5 bits)
    #       i=5: j=6..8  ( 3 bits) + cube!
    #     DD7 Q_int (depth=12):
    #       EVERY SINGLE ROW IS **1 BIT SHORTER** (AND HAS **EVEN SMALLER** RANGE `0..1028`, SO ONLY `1` CARRY BIT FOR FIRST 3 ROWS!!)
    #   WAIT A SECOND!! CHECK THE EXACT ERROR `3 * Q_int(T) - ideal_C(T)` RIGHT NOW!!
    w_q = np.full(len(T), 1024 if depth == 12 else (2048 if depth == 13 else 4096), dtype=np.int64)
    sh_d = depth - 12
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= depth:
                w_q -= (Z[i] ^ Z[j]) << (depth - i - j)
    # Cubic of Q_ideal = 2^{27} * (5/6) * X^3!
    # Using top 3 magnitude bits (clock=4: sign Z1 + Z2, Z3, Z4):
    u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
    cub_q = np.rint(((1 << 27) * (5.0 / 6.0) * (u4 ** 3)) * (1 << sh_d)).astype(np.int64)
    # Notice: what is cub_q for sh_d=0 (depth=12)?!
    if depth == 12:
        # Print the 8 unsigned cubic values for (Z2,Z3,Z4) = 0..7!
        u_pos = np.array([sum((1 if (m >> (2 - k)) & 1 else -1) * (2.0 ** (-10 - k)) for k in range(3)) + 2.0 ** -9 for m in range(8)])
        # Wait: let's just inspect cub_q on T >= 0!
        vals = [int(cub_q[2048 + m * 256]) for m in range(8)]
        print(f"depth=12 unsigned cubic values (Q=C/3, 8 bins): {vals}")
    # Also check dropped quadratic pairs constant compensation:
    Q_approx = (w_q + cub_q) / (1 << sh_d)
    diff = 3.0 * Q_approx - ideal_C
    # Optimal constant shift in Q_approx:
    best_sh = round(-float(np.mean(diff)) / 3.0 * (1 << sh_d))
    Q_s = (w_q + cub_q + best_sh)
    if depth == 12:
        C_d12 = 3 * Q_s
        # Force parity C_d12 & 1 == T & 1 (by XORing 1 bit into bit 0 AFTER *3 -> 0 Toffolis!)
        C_d12_p = C_d12 ^ ((C_d12 ^ T) & 1)
        err = C_d12_p - ideal_C
        # Check 0 collisions on ALL P in [-262144, 262144)!
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C_d12_p[(P_all >> 7) + 2048]
        coll = len(U_all) - len(np.unique(U_all))
        # Check carry = (U >> 8) - (P >> 7)!!
        carry = (U_all >> 8) - (P_all >> 7)
        print(f"depth=12 (INT Q, *3 + parity XOR!): shift={best_sh}, err=[{err.min():.2f}, {err.max():.2f}], "
              f"rms={np.sqrt(np.mean(err**2)):.2f}, coll={coll}, C=[{C_d12_p.min()}, {C_d12_p.max()}], "
              f"carry=[{carry.min()}, {carry.max()}]")
        # Check if (carry >> 2) is uniquely determined by folded top k bits of T + carry[0..1] (for LIFT!)
        # AND check if carry[1] is uniquely determined by folded top k bits of U_T + U[7] + carry[0] (for RECOVER!)
        keep = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)
        t_pre = (P_all >> 7)[keep]
        t_post = (U_all >> 8)[keep]
        c_k = carry[keep]
        h_k = c_k >> 2
        print(f"  Sign-preserving words: {int(keep.sum())}, h = carry>>2 in [{h_k.min()}, {h_k.max()}]")
        for nbits in (3, 4, 5):
            mag = t_pre ^ (t_pre >> 15)
            z = mag >> (11 - nbits)
            key = (z << 2) | (c_k & 3)
            conf = len(np.unique((key << 3) | (h_k + 2))) - len(np.unique(key))
            print(f"    LIFT pre folded_top{nbits} + c0,c1 ({nbits+2} vars): keys={len(np.unique(key)):3d}, conflicts={conf}")
        for nbits in (3, 4, 5):
            mag = t_post ^ (t_post >> 15)
            z = mag >> (11 - nbits)
            u7 = (U_all[keep] >> 7) & 1
            for use_u7 in (False, True):
                key = (z << (2 if use_u7 else 1)) | ((u7 << 1) if use_u7 else 0) | (c_k & 1)
                conf = len(np.unique((key << 1) | ((c_k >> 1) & 1))) - len(np.unique(key))
                print(f"    RECOVER post folded_top{nbits} + u7={int(use_u7)} + c0 ({nbits+1+int(use_u7)} vars): keys={len(np.unique(key)):3d}, conflicts={conf}")
    else:
        err = 3.0 * Q_s / (1 << sh_d) - ideal_C
        print(f"depth={depth}: shift={best_sh}, err=[{err.min():.2f}, {err.max():.2f}], rms={np.sqrt(np.mean(err**2)):.2f}")
