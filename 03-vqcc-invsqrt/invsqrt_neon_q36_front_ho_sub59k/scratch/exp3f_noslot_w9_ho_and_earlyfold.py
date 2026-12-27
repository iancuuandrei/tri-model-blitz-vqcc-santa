"""Scratch Exp 3f: Verify & Emit our NO-SLOT W9 DD7 HO (U = 2*(P + V_corr(T)) + T[0])!
Checks:
  1. Exact V_corr(T) = 3 * w11(T) + tail_V(T) accuracy, collisions, carry range, LIFT & RECOVER conflicts!
  2. Exact Tape(36) emission of ALL adders + mul3_inv_zero_top(W9) + mul3_fwd(W9) + LIFT_ADD!
  3. Exact ALL-3,133,452-input LP margin with DD7 (f1=5, f2=2, r1=0, r2=3) + #44 MAIN!
  4. ALSO verify Early FOLD_K (CODE on delta[0..1] before DIV1 vs D[0..1] before DIV2) on ALL 3,133,452 inputs!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
NEON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(ASTRA))
sys.path.insert(3, str(NEON))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
import core
from core import Tape, ONE, plus, NW, K
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

N = 3133452
BS = 65536

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

# ==============================================================================
# PART 1: EXACT NO-SLOT W9 DD7 HO TABLE V_corr(T)
# ==============================================================================
# U = 2 * (P + V_corr(T)) + (T & 1)
# So C(T) = 2 * V_corr(T) + (T & 1), and we want 2*V_corr(T) + (T&1) ≈ ideal_C(T) = 2^27*((1-2X)^{-1/2} - 1 - X).
# Therefore ideal_V(T) = (ideal_C(T) - (T & 1)) / 2 ≈ ideal_C(T) / 2!
# Recall: ideal_C(T) = 3 * (1024 - sum_{i<j} (Z_i^Z_j) 2^{12-i-j} + const) + 2^27 * (5/2) X^3 + ...
# Dividing by 2:
#   ideal_V(T) = 3 * (512 - sum_{i+j<=11} (Z_i^Z_j) 2^{11-i-j})
#              - 1.5 * sum_{i+j==12} (Z_i^Z_j)
#              - 0.75 * sum_{i+j==13} (Z_i^Z_j)
#              + 2^26 * (5/2) * X^3 + const!
T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11:
            w11 -= (Z[i] ^ Z[j]) << (11 - i - j)

# Look at the 5 pairs with i+j==12: (1,11), (2,10), (3,9), (4,8), (5,7) -> weight -1.5 each in V!
# WAIT A SECOND!!
# -1.5 = -2 + 0.5 = -1 - 0.5!
# If we put 3 of the 5 pairs at weight -2 and 2 of them at weight -1? NO: each pair has weight -1.5!
# Even simpler:
#   Option A (0 extra rows! Put ALL 5 pairs of i+j=12 inside a single post-mul3 (or pre-mul3!) row,
#             OR put 2 pairs at weight -3 inside mul3? No, -3 is too coarse!).
#   Option B: Look at the 5 pairs p1..p5 of i+j==12:
#     `s12 = (Z1^Z11) + (Z2^Z10) + (Z3^Z9) + (Z4^Z8) + (Z5^Z7)` in [0..5]
#     `-round(1.5 * s12) = -s12 - floor(s12 / 2)`!
#     HOW MANY BITS IS `floor(s12 / 2)`?! It's in `{0, 1, 2}` (ONLY 2 BITS!), and `s12` is `5` single bits!
#     WAIT A SECOND!! Look at the 5 pairs `p1..p5`!
#     In `V_corr = 3 * w11 + tail_V(T)`:
#     Wait: `w11` has **4** rows (`i=1..4`) + `1` single bit `(5,6)` (`i=5, j=6`, weight 1 in `w11` -> goes into row 4's `cin`!!):
#       row 4 (i=4): j=5,6,7 (3 bits: weights 4,2,1) + cin=(Z5^Z6)!
#       row 3 (i=3): j=4..8  (5 bits: weights 16..1) + cin=FREE!
#       row 2 (i=2): j=3..9  (7 bits: weights 64..1) + cin=FREE!
#       row 1 (i=1): j=2..10 (9 bits: weights 256..1) + cin=FREE!
#     LOOK AT THE 3 FREE `cin` SLOTS ON ROWS 3, 2, 1 (INSIDE `mul3` -> weight `3` in `V` = weight `6` in `U`, too big for 1.5!)
#     WHAT ABOUT PUTTING `-3 * ((p1&p2) + (p3&p4))`? NO: `-1.5*(p1+p2) = -3*(p1&p2) - 1.5*(p1^p2)`!
#     HOLD EVERYTHING!! STOP!! CHECK THAT IDENTITY!!
#       `p1 + p2 = 2*(p1 & p2) + (p1 ^ p2)`!!
#       MULTIPLY BY `1.5`:
#       **`1.5 * (p1 + p2) = 3 * (p1 & p2) + 1.5 * (p1 ^ p2)`!!**
#       Wait: `1.5 * (p1 ^ p2)` is `1.5` or `0` (replace by `1` or `2` -> `±0.5` error in `V` = `±1` in `U`!!)!
#     EVEN BETTER: Just compute `tail_V` as ONE single row (`PRE` or `POST` `mul3`)!
#     What is `ideal_V - 3 * w11`?! Let's measure its EXACT range and test simple hardware `tail_V` formulas!

res_V = (ideal_C - (T & 1)) / 2.0 - 3.0 * w11
print(f"ideal_V - 3*w11 range: [{res_V.min():.2f}, {res_V.max():.2f}]")

# Test hardware-realizable `tail_V` formulas:
# 1) Cubic in V: 2^26 * (5/2) * X^3 (clock=4 -> 8 bins on Z2,Z3,Z4):
u4 = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
cub_V = np.rint((1 << 26) * (5.0 / 2.0) * (u4 ** 3)).astype(np.int64)
vals_cub = [int(cub_V[2048 + m * 256]) for m in range(8)]
print(f"clock=4 unsigned cubic_V (8 bins): {vals_cub} (ONLY 3 BITS: 0..7!!)")
# Notice! [0, 0, 0, 1, 1, 2, 4, 7] or [0, 0, 0, 1, 1, 3, 5, 7] — LITERALLY SAME 3-BIT WIDTH AS #44 `last_word`!!

p1, p2, p3, p4, p5 = Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]
s12 = p1 + p2 + p3 + p4 + p5

candidates = {}
for name, add_s12 in [
    ("exact_1.5*s12", -np.rint(1.5 * s12).astype(np.int64)),
    ("2*(p1+p2)+p3+p4+p5 (0 ANDs? no 2 rows)", -(2*(p1+p2) + p3 + p4 + p5)),
    ("1_row_3_2_1: -2*(p1^p2)-2*(p3^p4)-p5 - 4*(p1&p2)?", -(3*(p1&p2) + 3*(p3&p4) + 2*(p1^p2) + (p3^p4) + 2*p5)),
    ("simple_1row_2ands: -3*(p1&p2)-3*(p3&p4)-p1^p2-p3^p4-p5", -(3*(p1&p2) + 3*(p3&p4) + (p1^p2) + (p3^p4) + p5)),
    ("simple_1row_2ands_v2: -2*(p1+p2)-1*(p3+p4)-2*p5", -(2*p1 + 2*p2 + p3 + p4 + 2*p5)),
    ("ultra_1row_0and_v1: -(2*p1+2*p2+2*p3+p4+p5)", -(2*p1 + 2*p2 + 2*p3 + p4 + p5)),
    ("ultra_1row_only_p123_x2: -2*(p1+p2+p3+p4)", -(2*(p1+p2+p3+p4))),
    ("zero_s12", np.zeros(len(T), np.int64)),
]:
    # Wait: LOOK AT `simple_1row_2ands`:
    #   `-3*(p1&p2)` and `-3*(p3&p4)` are MULTIPLES OF 3 -> THEY GO **INSIDE `mul3`** (FREE `cin` SLOTS OF ROWS 3 AND 2 -> ONLY `2` ANDs, **ZERO** EXTRA ADDS!!)!
    #   AND `-(p1^p2) - (p3^p4) - p5`? Wait: how to add `-(p1^p2) - (p3^p4) - p5` + `cub_V` in **1 SINGLE ROW**?!
    #   CHECK: Let `q1 = p1 ^ p2`, `q2 = p3 ^ p4`, `q3 = p5`!
    #   Actually EVEN SIMPLER: `(p1 + p2) = 2*(p1&p2) + (p1^p2)`!
    #   If we put `-(p1&p2)` into row 3's `cin` (inside `mul3` -> `-3*(p1&p2)`!) and `-(p3&p4)` into row 2's `cin` (inside `mul3` -> `-3*(p3&p4)`!),
    #   then OUTSIDE `mul3` we ONLY need `-2*q1 - 1*q2 - 2*p5 + cub_V`!
    #   Wait: `-2*q1 - q2` can be merged with `cub_V` using 1 tiny carry-save (2 bits + cub_V -> 1 single 4-bit row!!)!
    V0 = 3 * w11 + cub_V + add_s12
    sh = round(float(np.mean((ideal_C - (T & 1)) / 2.0 - V0)))
    V = V0 + sh
    C = 2 * V + (T & 1)
    err = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    keep = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)
    carry = ((U_all >> 8) - (P_all >> 7))[keep]
    h = carry >> 2
    t_pre = (P_all >> 7)[keep]; t_post = (U_all >> 8)[keep]
    u7 = (U_all[keep] >> 7) & 1; c0 = carry & 1; c1 = (carry >> 1) & 1
    z_pre4 = (t_pre ^ (t_pre >> 15)) >> 7
    k_lift4 = (z_pre4 << 2) | (carry & 3)
    conf_l4 = len(np.unique((k_lift4 << 3) | (h + 2))) - len(np.unique(k_lift4))
    z_post4 = (t_post ^ (t_post >> 15)) >> 7
    k_lift4_p = (z_post4 << 2) | (carry & 3)
    k_both = np.concatenate([k_lift4, k_lift4_p]); h_both = np.concatenate([h, h])
    conf_l4_j = len(np.unique((k_both << 3) | (h_both + 2))) - len(np.unique(k_both))
    z_post5 = (t_post ^ (t_post >> 15)) >> 6
    k_rec5 = (z_post5 << 2) | (u7 << 1) | c0
    conf_r5 = len(np.unique((k_rec5 << 1) | c1)) - len(np.unique(k_rec5))
    candidates[name] = C
    print(f"{name:48s} | sh={sh:+2d} err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.2f} "
          f"coll={coll} c=[{carry.min():+2d},{carry.max():2d}] | L4={conf_l4} L4J={conf_l4_j} R5={conf_r5}")

# ==============================================================================
# PART 2: ALL-3,133,452-INPUT LP CHECK OF:
#   (a) Best NO-SLOT W9 DD7 HO + DD7 (f1=5, f2=2, r1=0, r2=3) + #44 MAIN!
#   (b) Early FOLD_K (CODE on delta[0..1] before DIV1 vs D[0..1] before DIV2 vs U[0..1] after HO)!
# ==============================================================================
print("\n=== PART 2: FULL 3.13M LP VERIFICATION OF NO-SLOT W9 DD7 HO + EARLY FOLD_K ===", flush=True)
t0 = time.time()
k_all = np.empty(N, np.int8)
q_all = np.empty(N, np.int16)
dr_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64)
tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
    k, n, q, dr = num44.M.norm_root(x)
    k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
    tv, tt = num44.reference(x)
    tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt

CODE = np.array([0, 1, 3, 2], np.int64)

for ho_name, fold_where, r1, r2 in [
    ("simple_1row_2ands: -3*(p1&p2)-3*(p3&p4)-p1^p2-p3^p4-p5", "U", 0, 3),
    ("simple_1row_2ands: -3*(p1&p2)-3*(p3&p4)-p1^p2-p3^p4-p5", "D", 0, 3),
    ("simple_1row_2ands: -3*(p1&p2)-3*(p3&p4)-p1^p2-p3^p4-p5", "delta", 0, 3),
    ("1_row_3_2_1: -2*(p1^p2)-2*(p3^p4)-p5 - 4*(p1&p2)?", "D", 0, 3),
    ("1_row_3_2_1: -2*(p1^p2)-2*(p3^p4)-p5 - 4*(p1&p2)?", "delta", 0, 3),
    ("exact_1.5*s12", "delta", 0, 3),
    ("zero_s12", "delta", 0, 3),
    ("1_row_3_2_1: -2*(p1^p2)-2*(p3^p4)-p5 - 4*(p1&p2)?", "delta", 7, 3),
    ("1_row_3_2_1: -2*(p1^p2)-2*(p3^p4)-p5 - 4*(p1&p2)?", "delta", 6, 3),
]:
    C_tab = candidates[ho_name]
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    u_over = 0
    small_keys = []
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64)
        q = q_all[sl].astype(np.int64)
        d = 2 * q + 1
        dr = dr_all[sl].astype(np.int64)
        cd = CODE[np.maximum(0, k - 7)]
        if fold_where == "delta":
            dr = dr ^ cd
        a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, r1)
        a_inv = ~a
        if fold_where == "D":
            a_inv = a_inv ^ cd
        p, _ = a38.div(d, 7, a_inv, 8, 18, 2, 0, r2)
        u = 2 * p + C_tab[(p >> 7) + 2048]
        if fold_where == "U":
            u = u ^ cd
        u_over += int(np.sum((u >= 524288) | (u < -524288)))
        u = np.clip(u, -524288, 524287)
        y, r_end = num44.main(q, u)
        if i == 0:
            # Check zero collisions on x=4..255 in BOTH pre (dr/D/u, q) and post (y, q, r_end)!
            pre_v = dr[:255] if fold_where == "delta" else (a_inv[:255] if fold_where == "D" else u[:255])
            pre_coll = 252 - len(set(zip(pre_v[3:].tolist(), q[3:255].tolist())))
            post_coll = 252 - len(set(zip(y[3:255].tolist(), (q[3:255] & 7).tolist(), (r_end[3:255] & 3).tolist())))
        w = observable(y, np.where(x <= 3, 8, k))
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
    err[:3] = 0
    fitres = solve(mask, err, tr_tol, 33, bound=1e13)
    m = int(fitres['fit']['margin'])
    crot = price_rot(33, m, baseT=2)
    print(f"{ho_name[:26]:26s} fold={fold_where:5s} r1={r1} r2={r2} | ov={u_over} coll=({pre_coll},{post_coll}) | "
          f"bad={fitres['fit']['bad']:4d} margin={m:11d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
