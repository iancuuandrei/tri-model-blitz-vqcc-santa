"""Scratch Exp 3d: Test 1-Carry Single-Shot LIFT (0.00 T RECOVER!) on BOTH DD7 and CR7!
Checks:
  1. Exact conflict counts for `h = carry >> 1` (3 bits!) given folded top k bits of T + c0 (and sign bit if needed)
     on BOTH pre-LIFT T and post-LIFT U_T (for exact release/recompute!).
  2. Exact Boolean ANF / multiplicative complexity of `h[0], h[1], h[2]` (3 outputs from 5 or 6 vars!).
  3. Exact Tape(36) emitted cost of 1-carry DD7 HO and 1-carry CR7 HO!
"""
import sys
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
from folded import correction as cr7_corr
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

def check_1carry(name, C_tab):
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    T_all = P_all >> 7
    U_all = 2 * P_all + C_tab[T_all + 2048]
    keep = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)
    P = P_all[keep]; T = T_all[keep]; U = U_all[keep]
    U_T = U >> 8
    carry = U_T - T
    c0 = carry & 1
    h = carry >> 1
    # Verify c0 == (U[0] ^ U[8]) == (T[0] ^ U_T[0])!
    assert np.array_equal(c0, (U ^ U_T) & 1), "Parity mismatch!"
    print(f"\n=== {name} (1-carry single-shot LIFT, 0.00 T RECOVER!) ===")
    print(f"  sign-preserving={len(P)}, carry=[{carry.min()}, {carry.max()}], h=carry>>1 in [{h.min()}, {h.max()}]")
    for mode, Z_src in [("PRE (T)", T), ("POST (U>>8)", U_T)]:
        mag = Z_src ^ (Z_src >> 15)  # 11-bit folded magnitude!
        for nbits in (4, 5, 6):
            z = mag >> (11 - nbits)
            for use_sgn in (False, True):
                if use_sgn:
                    sgn = (Z_src < 0).astype(np.int64)
                    key = (z << 2) | (sgn << 1) | c0
                else:
                    key = (z << 1) | c0
                u_keys = np.unique(key)
                # Shift h by +4 so nonnegative for packing
                u_pairs = np.unique((key << 4) | (h + 4))
                conf = len(u_pairs) - len(u_keys)
                if conf == 0 or (nbits == 5 and not use_sgn):
                    print(f"  {mode:11s} top{nbits} sgn={int(use_sgn)} + c0 ({nbits+1+int(use_sgn)} vars): keys={len(u_keys):3d}, conflicts={conf}")
    # CRITICAL CHECK: Can the SAME Boolean function f(z, c0) work on BOTH PRE (T) AND POST (U>>8)??
    # (Remember in #44 LIFT, populate() computes high from PRE T, adds carry+high into T -> U_T,
    #  and then `undo` recomputes high from POST U_T to pay the HMR phases of high!!
    #  WAIT: If PRE and POST agree on the SAME truth table (no conflict across UNION of PRE and POST!),
    #  then ONE SINGLE `populate()` function works in BOTH directions, JUST LIKE #44 `lift_neg`!!)
    for nbits in (4, 5, 6):
        z_pre = (T ^ (T >> 15)) >> (11 - nbits)
        z_post = (U_T ^ (U_T >> 15)) >> (11 - nbits)
        for use_sgn in (False, True):
            if use_sgn:
                s_pre = (T < 0).astype(np.int64); s_post = (U_T < 0).astype(np.int64)
                k_pre = (z_pre << 2) | (s_pre << 1) | c0
                k_post = (z_post << 2) | (s_post << 1) | c0
            else:
                k_pre = (z_pre << 1) | c0
                k_post = (z_post << 1) | c0
            k_both = np.concatenate([k_pre, k_post])
            h_both = np.concatenate([h, h])
            conf_both = len(np.unique((k_both << 4) | (h_both + 4))) - len(np.unique(k_both))
            if conf_both <= 5:
                print(f"  JOINT PRE+POST top{nbits} sgn={int(use_sgn)} + c0 ({nbits+1+int(use_sgn)} vars): "
                      f"keys={len(np.unique(k_both)):3d}, JOINT conflicts={conf_both}")

# Build CR7 C_tab
C_cr7 = cr7_corr()
check_1carry("CR7 (#44 exact)", C_cr7)

# Build DD7 C_tab (exact depth-12 quad * 3 + post-mul3 cubic+half13!)
T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12:
            w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
# Post-mul3 residual = ideal_C - 3 * w12!
# Notice: ideal_C - 3*w12 is cubic + 1.5*sum_{i+j=13} + 0.75*sum_{i+j=14} + const!
# Build exact hardware-realizable DD7 C_tab (q2_cut=14, q3_cut=6 from r3_exp13):
u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
cub_C = np.rint((1 << 27) * (5.0 / 2.0) * (u4 ** 3)).astype(np.int64)
# Sum of i+j==13 (6 pairs, weight -1.5 -> approx -2*(3 pairs) or -(all 6 pairs) - 0.5*(all 6 pairs)):
s13 = sum(Z[i] ^ Z[13 - i] for i in range(1, 7))
# Best constant shift:
C_dd7_raw = 3 * w12 + cub_C - ((3 * s13 + 1) >> 1)
sh = round(float(np.mean(ideal_C - C_dd7_raw)))
C_dd7 = (C_dd7_raw + sh)
C_dd7 = C_dd7 ^ ((C_dd7 ^ T) & 1)
err = C_dd7 - ideal_C
print(f"\nDD7 (3*w12 + cub_C - round(1.5*s13) + {sh}): err=[{err.min():.2f}, {err.max():.2f}], rms={np.sqrt(np.mean(err**2)):.2f}")
check_1carry("DD7 (3*w12 + post-mul3 tail, shift=opt)", C_dd7)

# Also check DD7 shifted by +2 so carry >= 0 (UNSIGNED h in [0, 6]!!)!
C_dd7_pos = C_dd7 + 4
check_1carry("DD7 (shift +4, nonneg carry)", C_dd7_pos)
